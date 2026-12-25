// runtime/mem/tests/overheads_test.cpp - the p2-overheads CPU unit test (MEM-3, D-007, PLAN-migration P2
// item 2, ref/ARCH-saguaro.md 14): the named overheads measured at load - the OverheadMeter's
// begin/end free-memory-delta windows, their clamping and failure paths, the owner tags, the Ledger's
// named rows and the log table at load - all against a fake backend whose mem_get_info the test drives
// (the kv_ctx_guarantee_test / ledger_test pattern; no GPU, no CUDA, no engine).
#include "saguaro/mem/load_overheads.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

using namespace saguaro::mem;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

constexpr uint64_t MIB = 1ull << 20;
constexpr uint64_t GIB = 1ull << 30;

// The fake backend for the meter: the alloc paths are the ledger_test's shape (the meter never calls
// them, but the Ledger holds the backend), and mem_get_info answers from a per-device table the test
// sets, with a failure switch for the broken-source paths.
class FakeInfoBackend : public Backend {
public:
    BackendError alloc_device(int dev, size_t bytes, void** ptr) override {
        (void)dev;
        *ptr = std::malloc(bytes == 0 ? 1 : bytes);
        return *ptr != nullptr ? BackendError::ok : BackendError::out_of_memory;
    }
    BackendError free_device(void* ptr) override { std::free(ptr); return BackendError::ok; }
    BackendError alloc_host(size_t bytes, bool pinned, void** ptr) override {
        (void)pinned;
        *ptr = std::malloc(bytes == 0 ? 1 : bytes);
        return *ptr != nullptr ? BackendError::ok : BackendError::out_of_memory;
    }
    BackendError free_host(void* ptr) override { std::free(ptr); return BackendError::ok; }
    BackendError register_host(void*, size_t) override { return BackendError::unsupported; }
    BackendError unregister_host(void*) override { return BackendError::unsupported; }
    BackendError mem_get_info(int dev, size_t* free_bytes, size_t* total_bytes) override {
        if (fail_) return BackendError::unknown;
        auto it = free_.find(dev);
        if (it == free_.end()) return BackendError::invalid_argument;
        *free_bytes = it->second;
        *total_bytes = it->second + GIB;
        return BackendError::ok;
    }
    const char* name() const override { return "fake-info"; }

    // Test hooks.
    void set_free(int dev, uint64_t bytes) { free_[dev] = bytes; }
    void fail(bool on) { fail_ = on; }

private:
    std::map<int, uint64_t> free_;
    bool fail_ = false;
};

// The overhead rows of one device view of a ledger table, as (name, bytes).
std::vector<std::pair<std::string, uint64_t>> overheads_of(const Table& t, int dev) {
    for (const auto& v : t.views) {
        if (v.where == Where::device && v.dev == dev) return v.overhead_rows;
    }
    return {};
}

uint64_t overheads_sum(const Table& t, int dev) {
    uint64_t n = 0;
    for (const auto& [name, bytes] : overheads_of(t, dev)) n += bytes;
    return n;
}

// The ledger's OWN computed overheads field for one device view - the sum it accumulates into
// DeviceTable.overheads at table() time (ledger.hpp, the `v.overheads += bytes` loop), read directly so
// that field's arithmetic is pinned rather than recomputed from the rows (nits-g4-141 B9).
uint64_t overheads_field(const Table& t, int dev) {
    for (const auto& v : t.views) {
        if (v.where == Where::device && v.dev == dev) return v.overheads;
    }
    return 0;
}

bool has_row(const Table& t, int dev, const char* name, uint64_t bytes) {
    for (const auto& [n, b] : overheads_of(t, dev)) {
        if (n == name && b == bytes) return true;
    }
    return false;
}

}  // namespace

int main() {
    {   // the kind vocabulary: names, owner tags, validity (MEM-1's fixed set; D-007's named list)
        check(overhead_kind_valid(OverheadKind::driver_context), "driver_context is valid");
        check(overhead_kind_valid(OverheadKind::drafter), "drafter is valid");
        check(!overhead_kind_valid(static_cast<OverheadKind>(999)), "999 is not a kind");
        check(std::string(overhead_name(OverheadKind::driver_context)) == "driver_context", "the driver name");
        check(std::string(overhead_name(OverheadKind::blas_ws)) == "blas_ws", "the blas name");
        check(std::string(overhead_name(OverheadKind::graph_pool)) == "graph_pool", "the graph name");
        check(std::string(overhead_name(OverheadKind::comm)) == "comm", "the comm name");
        check(std::string(overhead_name(OverheadKind::vision_tower)) == "vision_tower", "the vision name");
        check(std::string(overhead_name(OverheadKind::drafter)) == "drafter", "the drafter name");
        check(std::string(overhead_name(static_cast<OverheadKind>(999))) == "??", "an invalid kind has no name");
        check(overhead_owner(OverheadKind::driver_context) == Owner::driver, "the context is the driver's");
        check(overhead_owner(OverheadKind::blas_ws) == Owner::blas_ws, "the workspace is blas_ws's");
        check(overhead_owner(OverheadKind::graph_pool) == Owner::graph_pool, "the pool is graph_pool's");
        check(overhead_owner(OverheadKind::comm) == Owner::comm, "the buffers are comm's");
        check(overhead_owner(OverheadKind::vision_tower) == Owner::vision, "the tower is vision's (MEM-12)");
        check(overhead_owner(OverheadKind::drafter) == Owner::other, "the drafter is other's, by its name");
        check(overhead_owner(static_cast<OverheadKind>(999)) == Owner::other, "an invalid kind falls back");
    }

    FakeInfoBackend fake;
    Ledger led(fake);
    {   // an empty meter renders its header and a zero total, and holds no samples
        OverheadMeter meter(led, fake);
        check(meter.samples().empty(), "no samples yet");
        std::string table = meter.load_table();
        check(table.find("mem overheads at load:") == 0, "the table starts with its header");
        check(table.find("total  0.0 MiB") != std::string::npos, "an empty meter totals zero");
    }

    {   // one window, one step: the context's delta is recorded under its name with its owner
        fake.set_free(0, 8 * GIB);
        OverheadMeter meter(led, fake);
        check(meter.begin(0), "begin snapshots the free bytes");
        fake.set_free(0, 8 * GIB - 256 * MIB);
        check(meter.end(0, OverheadKind::driver_context), "end records the step");
        check(meter.samples().size() == 1, "one sample");
        check(meter.samples()[0].kind == OverheadKind::driver_context && meter.samples()[0].dev == 0 &&
              meter.samples()[0].bytes == 256 * MIB, "the sample carries the delta");
        Table t1 = led.table();
        check(has_row(t1, 0, "driver_context", 256 * MIB), "the ledger keeps the named row");
        check(overheads_sum(t1, 0) == 256 * MIB, "the view's overheads sum");
        check(overheads_field(t1, 0) == overheads_sum(t1, 0),
              "the ledger's own overheads total is the rows' sum (p2-overheads N2)");
    }

    {   // the engine's whole load, in order, across two devices: every kind measured, per-device sums
        // (its own ledger: the shared one above already carries the first block's row)
        Ledger led2(fake);
        fake.set_free(0, 8 * GIB);
        fake.set_free(1, 8 * GIB);
        OverheadMeter meter(led2, fake);
        check(meter.begin(0), "begin dev 0");
        fake.set_free(0, 8 * GIB - 300 * MIB);
        check(meter.end(0, OverheadKind::driver_context), "the context on dev 0");
        check(meter.begin(0), "begin dev 0 again");
        fake.set_free(0, 8 * GIB - 300 * MIB - 64 * MIB);
        check(meter.end(0, OverheadKind::blas_ws), "the blas workspace on dev 0");
        check(meter.begin(1), "begin dev 1");
        fake.set_free(1, 8 * GIB - 300 * MIB);
        check(meter.end(1, OverheadKind::driver_context), "the context on dev 1");
        check(meter.begin(0), "begin dev 0 again");
        fake.set_free(0, 8 * GIB - 300 * MIB - 64 * MIB - 32 * MIB);
        check(meter.end(0, OverheadKind::graph_pool), "the graph pool on dev 0");
        check(meter.begin(1), "begin dev 1 again");
        fake.set_free(1, 8 * GIB - 300 * MIB - 128 * MIB);
        check(meter.end(1, OverheadKind::comm), "the NCCL buffers on dev 1");
        check(meter.begin(0), "begin dev 0 once more");
        fake.set_free(0, 8 * GIB - 300 * MIB - 64 * MIB - 32 * MIB - 16 * MIB);
        check(meter.end(0, OverheadKind::vision_tower), "the vision tower on dev 0");
        check(meter.begin(1), "begin dev 1 once more");
        fake.set_free(1, 8 * GIB - 300 * MIB - 128 * MIB - 8 * MIB);
        check(meter.end(1, OverheadKind::drafter), "the drafter on dev 1");
        check(meter.samples().size() == 7, "seven steps measured");
        Table t = led2.table();
        check(overheads_sum(t, 0) == (300 + 64 + 32 + 16) * MIB, "dev 0's overheads sum");
        check(overheads_sum(t, 1) == (300 + 128 + 8) * MIB, "dev 1's overheads sum");
        check(overheads_field(t, 0) == overheads_sum(t, 0) && overheads_field(t, 1) == overheads_sum(t, 1),
              "the ledger's own overheads total is the rows' sum on both devices (p2-overheads N2)");
        check(has_row(t, 0, "blas_ws", 64 * MIB) && has_row(t, 0, "graph_pool", 32 * MIB) &&
              has_row(t, 0, "vision_tower", 16 * MIB), "dev 0 keeps its names");
        check(has_row(t, 1, "comm", 128 * MIB) && has_row(t, 1, "drafter", 8 * MIB), "dev 1 keeps its names");
        check(overheads_of(t, 0).size() == 4 && overheads_of(t, 1).size() == 3, "the rows are per device");
        std::string table = meter.load_table();
        check(table.find("dev 0  driver_context  owner=driver") != std::string::npos, "the table's dev-0 context line");
        check(table.find("dev 1  drafter  owner=other") != std::string::npos, "the table's dev-1 drafter line");
        check(table.find("total  848.0 MiB") != std::string::npos, "the table totals both devices");
    }

    {   // end without a window: refused, nothing recorded
        OverheadMeter meter(led, fake);
        check(!meter.end(2, OverheadKind::blas_ws), "end without begin is refused");
        check(meter.samples().size() == 0, "nothing measured");
    }

    {   // the source breaks at begin: no window opens, the stale one is spent, nothing is recorded
        fake.set_free(2, 4 * GIB);
        OverheadMeter meter(led, fake);
        check(meter.begin(2), "a window opens on dev 2");
        fake.fail(true);
        check(!meter.begin(2), "begin fails when mem_get_info fails");
        check(!meter.end(2, OverheadKind::blas_ws), "the spent window records nothing");
        fake.fail(false);
        check(!meter.end(2, OverheadKind::blas_ws), "and stays spent: no measure across two steps");
        check(meter.samples().empty(), "the failed source measured nothing");
        check(overheads_of(led.table(), 2).empty(), "dev 2 has no overhead rows");
    }

    {   // the source breaks at end: the window is spent, the step unmeasured - never a wrong number
        fake.set_free(3, 4 * GIB);
        OverheadMeter meter(led, fake);
        check(meter.begin(3), "begin on dev 3");
        fake.fail(true);
        check(!meter.end(3, OverheadKind::blas_ws), "end fails when mem_get_info fails");
        check(meter.samples().empty(), "the failed end measured nothing");
        fake.fail(false);
        check(!meter.end(3, OverheadKind::blas_ws), "the window is spent either way");
    }

    {   // free bytes that GREW inside the step are a foreign release, not our overhead: clamped to zero,
        // the named row still kept (MEM-3: this process's own use, never the card's free memory)
        fake.set_free(4, 4 * GIB);
        OverheadMeter meter(led, fake);
        check(meter.begin(4), "begin on dev 4");
        fake.set_free(4, 5 * GIB);
        check(meter.end(4, OverheadKind::comm), "the step ends");
        check(meter.samples().size() == 1 && meter.samples()[0].bytes == 0, "the delta clamps at zero");
        check(has_row(led.table(), 4, "comm", 0), "the named row is kept, measured nothing");
    }

    {   // a second begin replaces the snapshot: the delta is this step's, not the abandoned window's
        fake.set_free(5, 8 * GIB);
        OverheadMeter meter(led, fake);
        check(meter.begin(5), "begin at 8 GiB");
        check(meter.begin(5), "begin again at 8 GiB (the first window never ended)");
        fake.set_free(5, 8 * GIB - 64 * MIB);
        check(meter.end(5, OverheadKind::blas_ws), "end");
        check(meter.samples().size() == 1 && meter.samples()[0].bytes == 64 * MIB, "only the last window counts");
    }

    {   // an invalid kind is a programming error: refused, the window kept for the corrected call
        fake.set_free(6, 4 * GIB);
        OverheadMeter meter(led, fake);
        check(meter.begin(6), "begin on dev 6");
        check(!meter.end(6, static_cast<OverheadKind>(99)), "an invalid kind is refused");
        check(meter.samples().empty(), "nothing recorded");
        check(meter.end(6, OverheadKind::drafter), "the window survives the refusal");
        check(meter.samples().size() == 1, "the corrected end measures");
    }

    {   // windows on different devices are independent: each end reads its own device's snapshot
        fake.set_free(7, 8 * GIB);
        fake.set_free(8, 6 * GIB);
        OverheadMeter meter(led, fake);
        check(meter.begin(7), "begin dev 7");
        check(meter.begin(8), "begin dev 8");
        fake.set_free(7, 8 * GIB - 16 * MIB);
        fake.set_free(8, 6 * GIB - 32 * MIB);
        check(meter.end(7, OverheadKind::blas_ws), "end dev 7");
        check(meter.end(8, OverheadKind::blas_ws), "end dev 8");
        check(meter.samples()[0].bytes == 16 * MIB && meter.samples()[0].dev == 7, "dev 7's delta");
        check(meter.samples()[1].bytes == 32 * MIB && meter.samples()[1].dev == 8, "dev 8's delta");
    }

    {   // the ledger's view carries the meter's figures: capacity registered around it, the rows and the
        // sum agree with the samples (the reconcile - P2 item 3 - reads exactly these)
        fake.set_free(9, 8 * GIB);
        led.register_capacity(Where::device, 9, kNoNode, 16 * GIB);
        OverheadMeter meter(led, fake);
        check(meter.begin(9), "begin on dev 9");
        fake.set_free(9, 8 * GIB - 512 * MIB);
        check(meter.end(9, OverheadKind::driver_context), "the context step");
        Table t = led.table();
        uint64_t sample_sum = 0;
        for (const auto& s : meter.samples()) sample_sum += s.bytes;
        check(overheads_sum(t, 9) == sample_sum && sample_sum == 512 * MIB, "the view and the samples agree");
        // the ledger's OWN overheads field (its `v.overheads += bytes` accumulation) carries the same sum:
        // without this the field's arithmetic is untested - the check above re-sums the rows itself
        check(overheads_field(t, 9) == sample_sum && sample_sum == 512 * MIB,
              "the ledger's computed overheads field carries the sum, not just the rows");
    }

    std::printf("mem_overheads_test: %d checks OK\n", checks);
    return 0;
}