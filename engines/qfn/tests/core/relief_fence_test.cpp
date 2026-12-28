// PLAN-relief-reader-fence-142 step 4: the reader fence of the expert RAM tier's give-way, on the CPU, against
// the gpu::fake (the gpu_fake_expert_cache pattern: expert_source.cpp + expert_cache.cpp + vmm.cpp compiled
// unmodified, src/gpu/fake/compat first on the include path - no GPU, no CUDA toolkit, no engine).
//
// The fault this pins (ref/SECOND-LOOKS-142B.md section 1 fault 1): the relief flipped its offsets, slept
// SAGUARO_KV_RELIEF_GRACE_MS and discarded anyway - a CPU-lane reader that latched a blob pointer before the
// flip and was slower than the window read zero pages (silent wrong weights) or, with the range locked on AMD,
// ended the process.  The three cases the plan names:
//   1) a reader held open across the relief - the RAM stays until it ends (and the discard really lands after
//      it does).  Against the old sleep this FAILS with SAGUARO_KV_RELIEF_GRACE_MS=0: the discard lands under
//      the held reader and its bytes read zero (the negative control: expert_source.cpp from the base commit,
//      the test kept).
//   2) many readers and reliefs together - no reader ever reads a discarded page (also run under
//      ThreadSanitizer: the fence's marks and the give-way's wait are the synchronization under test).
//   3) a reader that never ends - the relief gives up: nothing comes back this time (the pages stay populated,
//      the read still finds its bytes), and a later relief after the reader ends gives the RAM back.
// PLAN-relief-fence-fix-142 adds the SECOND kind of place - a latch whose copy runs later on a stream and is
// landed by an event or a stream sync (the adaptive tier's stored cp_src, fill_slot_queued + sync_queued, the
// take-back's cudaMemcpyAsync, RemoteExpertOpt::adapt's fills): cases 5-7 below pin the AsyncHold that covers
// it, and case 6 is the negative control that shows the fault is real without one.
// The card reads stay out of this module: the relief path device-syncs before it discards (P125z2), and a fake
// card's copies are immediate - the fence's job is the CPU lanes, which is what runs here.
#include "saguaro_qfn/core/expert_source.hpp"
#include "saguaro_qfn/core/foresight_swap.hpp"
#include "saguaro_qfn/kernels/cpu/expert.hpp"
#include "saguaro_qfn/kernels/cpu/expert_layout.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/resource.h>
#endif

namespace fs = std::filesystem;

namespace {

int checks = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        std::exit(1);
    }
}

using strata::core::ExpertCache;
using strata::core::FileExpertSource;
using strata::core::reader_fence::AsyncHold;
using strata::core::reader_fence::Mark;

constexpr int64_t kLayers = 1;
constexpr int64_t kExperts = 5;
const size_t kBlob = (size_t) strata::kernels::cpu::BLOB;

struct TempDirectory {
    fs::path path;
    explicit TempDirectory(const fs::path& base = fs::current_path() / "scratch") {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = base / ("relief-fence-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

// The fixture: one layer of kExperts experts, a synthetic experts.bin, an empty GPU cache (every expert is
// complement material) and a resident complement the give-way can trim: pin=true with SAGUARO_PIN_GUARD=2
// (the paced path: posix_memalign, page-aligned as relief's rule needs - the plain malloc fallback is not, by
// design relief declines it) and SAGUARO_PARTIAL_PIN=1 with SAGUARO_PARTIAL_PIN_GIB=0 (nothing registered:
// the whole copy is trimmable, the shape a RAM-pressed host's tier_register_cap builds).  The env is set in
// main() before the first fixture: the guard and the cap are read once per process.
struct Fixture {
    TempDirectory dir;
    FileExpertSource src;
    ExpertCache cache;
    std::vector<std::vector<uint8_t>> truth;

    bool open(const std::string& label) {
        std::string err;
        if (!strata::kernels::cpu::expert_layout_load(dir.path.string(), kLayers, kExperts, err)) {
            std::fprintf(stderr, "FAIL: %s: expert_layout_load: %s\n", label.c_str(), err.c_str());
            return false;
        }
        truth.resize((size_t) kExperts);
        std::ofstream out(dir.path / "experts.bin", std::ios::binary | std::ios::trunc);
        if (!out) {
            std::fprintf(stderr, "FAIL: %s: cannot write the synthetic experts.bin\n", label.c_str());
            return false;
        }
        for (int64_t e = 0; e < kExperts; ++e) {
            truth[(size_t) e].resize(kBlob);
            for (size_t i = 0; i < kBlob; ++i)
                truth[(size_t) e][i] = (uint8_t) ((i * 131u + (size_t) e * 37u) ^ (i >> 8));
            out.write((const char*) truth[(size_t) e].data(), (std::streamsize) kBlob);
        }
        out.close();
        if (!src.open(dir.path.string(), kLayers, kExperts, err)) {
            std::fprintf(stderr, "FAIL: %s: open: %s\n", label.c_str(), err.c_str());
            return false;
        }
        if (!cache.open(2, kLayers, kExperts, (int64_t) kBlob, err)) {
            std::fprintf(stderr, "FAIL: %s: cache.open: %s\n", label.c_str(), err.c_str());
            return false;
        }
        if (!src.pin_cache_complement(cache, err, /*pin=*/true, {}, /*lend_from_slot=*/-1,
                                      /*headroom_bytes=*/0, /*budget_bytes=*/0, /*rank=*/nullptr)) {
            std::fprintf(stderr, "FAIL: %s: pin_cache_complement: %s\n", label.c_str(), err.c_str());
            return false;
        }
        return true;
    }
};

bool reads_as(const uint8_t* b, const std::vector<uint8_t>& want) {
    return b != nullptr && std::memcmp(b, want.data(), want.size()) == 0;
}

bool reads_all_zero(const uint8_t* b, size_t n) {
    if (b == nullptr) return false;
    for (size_t i = 0; i < n; ++i)
        if (b[i] != 0) return false;
    return true;
}

// A trimmed expert's give-back covers its page-interior run (a shared boundary page stays for the neighbour):
// the zeros land in [0, floor(bytes/page)*page) of a page-aligned blob, as expert 0's is here.
const size_t kInterior = (kBlob / 4096) * 4096;
bool reads_zeroed(const uint8_t* b) { return reads_all_zero(b, kInterior); }

// 1) A reader held open across the relief: the RAM stays until the reader's mark ends, and the discard lands
// after it.  The reader marks before it latches (the latch..hold window is the fence's whole point), holds
// while the relief runs, reads once more while still marked (must find its bytes), and only then lets the
// mark end.  The main thread reads the latched pointer after both threads are done: the discard must have
// landed by then (the RAM really went back).
void test_held_reader() {
    Fixture f;
    if (!f.open("held-reader")) return;
    std::atomic<bool> latched{false};
    std::atomic<int> held_state{0};   // 0: its bytes, 1: zeroed (the fault), 2: wrong other bytes
    const uint8_t* latched_ptr = nullptr;
    std::thread reader([&] {
        const Mark mark = f.src.mark_reads();
        const uint8_t* b = f.src.blob(0, 0);
        latched_ptr = b;
        if (b == nullptr) { held_state.store(2); latched.store(true); return; }
        latched.store(true);
        // held across the relief's start: the fence waits for this mark (the give-way answers nothing back
        // until the mark ends - or gives up after its cap, which also keeps the RAM)
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        if (reads_as(b, f.truth[0])) held_state.store(0);
        else if (reads_zeroed(b)) held_state.store(1);
        else held_state.store(2);
        // the mark ends here (the reader's scope); a relief waiting on it may now discard
    });
    while (!latched.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    std::atomic<uint64_t> got{0};
    std::thread relief([&] {
        int64_t cut = 0;
        got.store(f.src.relieve_ram_floor(~0ull >> 1, 0, &cut, /*allow_unpin=*/false));
    });
    // the reader holds 60 ms from its latch; the relief started 10 ms in, so it waits inside its cap
    reader.join();
    relief.join();
    check(got.load() > 0, "held-reader: the relief gave bytes back once the reader's mark ended");
    check(held_state.load() == 0,
          "held-reader: the RAM stayed while the reader was in it (a zeroed read here is fault 1: the old "
          "sleep set to 0 discards under the held reader)");
    // the discard landed after the mark ended: the latched pointer reads the zeros now
    check(reads_zeroed(latched_ptr), "held-reader: the pages were given back after the reader left");
    // the trim took: the slot reads from the files now, with its bytes
    check(!f.src.has_resident(0, 0), "held-reader: the trimmed expert is not resident any more");
    check(reads_as(f.src.blob(0, 0), f.truth[0]), "held-reader: the trimmed expert reads its bytes from the files");
    f.src.close();
    std::printf("relief_fence_test: the held reader kept its bytes across the relief; the discard landed after "
                "its mark ended\n");
}

// 2) Many readers and reliefs together: four readers latch and read in a loop while a relief trims and a
// take-back restores beside them, so the RAM path stays hot for the whole storm.  Every read must find its
// bytes - a zeroed page is a reader the give-way discarded under (the fault), any other mismatch a trim or
// restore that lost bytes.  (Under ThreadSanitizer this is the fence's synchronization itself: the marks, the
// epoch and the wait are what the reads are ordered against.)
void test_many_readers_reliefs() {
    Fixture f;
    if (!f.open("many-readers")) return;
    std::atomic<bool> stop{false};
    std::atomic<int> zero_reads{0}, wrong_reads{0}, null_blobs{0}, reads{0};
    constexpr int kReaders = 4, kRounds = 60;
    std::vector<std::thread> readers;
    readers.reserve(kReaders);
    for (int r = 0; r < kReaders; ++r) {
        readers.emplace_back([&, r] {
            for (int round = 0; round < kRounds; ++round) {
                const int64_t e = (round + r) % kExperts;
                const Mark mark = f.src.mark_reads();
                const uint8_t* b = f.src.blob(0, e);
                if (b == nullptr) { ++null_blobs; continue; }
                // widen the latch..read window: a relief flipping and discarding beside this reader is the race
                std::this_thread::sleep_for(std::chrono::microseconds(200));
                ++reads;
                if (!reads_as(b, f.truth[(size_t) e])) {
                    if (reads_zeroed(b)) ++zero_reads;
                    else ++wrong_reads;
                }
            }
        });
    }
    std::thread relief([&] {
        // let the readers latch from the RAM copy first, then trim and restore in a loop beside them
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        while (!stop.load(std::memory_order_acquire)) {
            (void) f.src.relieve_ram_floor(~0ull >> 1, 0, nullptr, /*allow_unpin=*/false);
            int64_t taken = 0;
            (void) f.src.restore_resident(~0ull >> 1, &taken, nullptr);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });
    for (std::thread& t : readers) t.join();
    stop.store(true, std::memory_order_release);
    relief.join();
    check(zero_reads.load() == 0, "many-readers: no reader read a discarded (zeroed) page");
    check(wrong_reads.load() == 0, "many-readers: no reader read wrong bytes");
    check(null_blobs.load() == 0, "many-readers: every blob lookup answered");
    check(reads.load() > 0, "many-readers: the readers really read");
    // after the storm every expert reads its bytes (from the copy or the files - the trim's own answer)
    for (int64_t e = 0; e < kExperts; ++e)
        check(reads_as(f.src.blob(0, e), f.truth[(size_t) e]), "many-readers: every expert still reads its bytes");
    f.src.close();
    std::printf("relief_fence_test: %d reads beside the trim/restore reliefs, none of them zeroed or wrong\n",
                reads.load());
}

// 3) A reader that never ends: the relief gives up - nothing comes back this time (the pages stay populated,
// the read still finds its bytes) - and once the reader ends, a later give-way gives the RAM back.
void test_never_ending_reader() {
    Fixture f;
    if (!f.open("never-ending")) return;
    std::atomic<bool> latched{false}, quit{false};
    std::thread reader([&] {
        const Mark mark = f.src.mark_reads();
        const uint8_t* b = f.src.blob(0, 1);
        if (b == nullptr) { latched.store(true); return; }
        latched.store(true);
        // the reader that never ends: it holds its mark until the test lets it go (at the very end)
        while (!quit.load(std::memory_order_acquire))
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
    });
    while (!latched.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    // the relief runs against the held reader: it must wait out its cap and give nothing back
    int64_t cut = 0;
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t got = f.src.relieve_ram_floor(~0ull >> 1, 0, &cut, /*allow_unpin=*/false);
    const long waited_ms =
        (long) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    check(got == 0, "never-ending: the relief gave nothing back while a reader was still in the copy");
    check(waited_ms >= 200, "never-ending: the relief waited its cap before giving up (not an instant refusal)");
    check(cut > 0, "never-ending: the trims ran (phase 1); the give-up is phase 2's");
    // the pages stayed populated: the trimmed expert reads its bytes from the files (the trim took)
    check(reads_as(f.src.blob(0, 1), f.truth[1]), "never-ending: the trimmed expert reads its bytes from the files");
    // the take-back path: once the reader ends, the trims restore and a later relief gives the RAM back
    quit.store(true, std::memory_order_release);
    reader.join();
    int64_t taken = 0;
    const uint64_t back = f.src.restore_resident(~0ull >> 1, &taken, nullptr);
    check(back > 0 && taken > 0, "never-ending: the take-back restores what the give-up left trimmed");
    check(f.src.has_resident(0, 1), "never-ending: the restored expert is resident again");
    int64_t cut2 = 0;
    const uint64_t gave2 = f.src.relieve_ram_floor(~0ull >> 1, 0, &cut2, /*allow_unpin=*/false);
    check(gave2 > 0, "never-ending: the later relief gives the RAM back once no reader is in it");
    f.src.close();
    std::printf("relief_fence_test: the never-ending reader made the relief give up (%ld ms wait); the take-back "
                "and a later relief gave the RAM back\n", waited_ms);
}

// 4) The production path: copy_blob() itself (the mark-before-latch fix, e4071e2a7b), not a manual
// mark_reads() around blob().  A reader copies blobs through copy_blob while a relief trims and a
// take-back restores beside it; every destination must hold the expert's bytes - a discard under a
// copy_blob memcpy reads zeroed pages, the same fault through the path that actually ships it.
void test_copy_blob_storm() {
    Fixture f;
    if (!f.open("copy-blob-storm")) return;
    std::atomic<bool> stop{false};
    std::atomic<int> bad{0}, copies{0};
    std::vector<std::uint8_t> dst(kBlob);
    std::thread reader([&] {
        for (int round = 0; round < 200; ++round) {
            const int64_t e = round % kExperts;
            if (!f.src.copy_blob(0, e, dst.data())) { ++bad; continue; }
            ++copies;
            if (std::memcmp(dst.data(), f.truth[(size_t) e].data(), kBlob) != 0) ++bad;
        }
    });
    std::thread relief([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        while (!stop.load(std::memory_order_acquire)) {
            (void) f.src.relieve_ram_floor(~0ull >> 1, 0, nullptr, /*allow_unpin=*/false);
            int64_t taken = 0;
            (void) f.src.restore_resident(~0ull >> 1, &taken, nullptr);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });
    reader.join();
    stop.store(true, std::memory_order_release);
    relief.join();
    check(bad.load() == 0, "copy-blob-storm: every copy_blob destination held its expert's bytes");
    check(copies.load() > 0, "copy-blob-storm: the reader really copied");
    f.src.close();
    std::printf("relief_fence_test: %d copy_blob copies beside the trim/restore reliefs, none of them wrong\n",
                copies.load());
}

// PLAN-relief-fence-fix-142, step 2: the SECOND kind of place the fence has to cover - a latch whose copy runs
// LATER, on a stream, and is landed by an event or a stream sync (the adaptive tier's stored cp_src issued by
// copy_blobs, fill_slot_queued waited by sync_queued, the take-back's cudaMemcpyAsync waited by plumbing's
// sync, RemoteExpertOpt::adapt's fills waited by its stream sync).  Such a reader cannot take a Mark: the mark
// would have to outlive the issuing call, and the bytes are touched by the device, not by the thread.  It takes
// an AsyncHold instead - epoch-tagged, released by whoever lands the copy.  The fake's streams are immediate, so
// the device read is stood in for by a memcpy of the same bytes on the same window; what is under test is the
// hold's lifetime, which is the part the call sites own.
//
// 5) The hold covers the window: the relief runs between the latch and the copy, waits for the hold, and the
//    copy still finds its bytes.  The give-way gives the RAM back once the hold drops.
void test_async_hold_latch_to_copy() {
    Fixture f;
    if (!f.open("async-hold")) return;
    std::atomic<bool> latched{false};
    std::atomic<int> state{0};   // 0: the copy held its bytes, 1: it read zeroed pages, 2: no blob
    std::vector<uint8_t> dst(kBlob);
    const uint8_t* latched_ptr = nullptr;
    std::thread filler([&] {
        // the site's shape: hold BEFORE the latch, the copy issued later, the hold dropped once it has landed
        const AsyncHold hold = f.src.mark_reads_async();
        const uint8_t* b = f.src.blob(0, 0);
        latched_ptr = b;
        if (b == nullptr) { state.store(2); latched.store(true); return; }
        latched.store(true);
        // the round's other work: the relief starts inside this window (the adaptive tier's latch..copy gap)
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        std::memcpy(dst.data(), b, kBlob);   // stands in for the stream's H2D read of the same bytes
        if (reads_as(b, f.truth[0])) state.store(0);
        else if (reads_zeroed(b)) state.store(1);
        else state.store(2);
        // the hold drops here, as the site's does once its sync has landed the copy
    });
    while (!latched.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    std::atomic<uint64_t> got{0};
    std::thread relief([&] {
        int64_t cut = 0;
        got.store(f.src.relieve_ram_floor(~0ull >> 1, 0, &cut, /*allow_unpin=*/false));
    });
    filler.join();
    relief.join();
    check(state.load() == 0,
          "async-hold: the copy issued after the latch still found its bytes (the relief waited for the hold)");
    check(got.load() > 0, "async-hold: the relief gave the RAM back once the hold dropped");
    check(reads_zeroed(latched_ptr), "async-hold: the pages were given back after the hold dropped");
    f.src.close();
    std::printf("relief_fence_test: the async hold covered a latch..copy window a relief ran through\n");
}

// 6) The same window WITHOUT the hold - the negative control for the seven sites this branch fences.  A latch
// with no hold is invisible to wait_quiet, so the relief gives the RAM back at once and the copy issued after
// the flip reads the pages it discarded: fault 1 through the async lane.  This test asserts the fault is real,
// which is what makes the hold load-bearing rather than a formality.
void test_unheld_latch_reads_zeroed() {
    Fixture f;
    if (!f.open("unheld-latch")) return;
    std::atomic<bool> latched{false};
    std::atomic<int> state{0};   // 0: the copy found its bytes, 1: zeroed, 2: no blob
    std::vector<uint8_t> dst(kBlob);
    std::thread filler([&] {
        const uint8_t* b = f.src.blob(0, 0);   // no hold: the latch alone
        if (b == nullptr) { state.store(2); latched.store(true); return; }
        latched.store(true);
        // the relief runs and finishes inside this window (it waits for no one: the latch is not marked)
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        std::memcpy(dst.data(), b, kBlob);
        if (reads_as(b, f.truth[0])) state.store(0);
        else if (reads_zeroed(b)) state.store(1);
        else state.store(2);
    });
    while (!latched.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    int64_t cut = 0;
    const uint64_t got = f.src.relieve_ram_floor(~0ull >> 1, 0, &cut, /*allow_unpin=*/false);
    filler.join();
    check(got > 0, "unheld-latch: the give-way gave the RAM back at once (an unheld latch waits for nothing)");
    check(state.load() == 1,
          "unheld-latch: the copy issued after the flip read the pages the give-way discarded - the fault the "
          "AsyncHold closes (test 5 is the same window held)");
    f.src.close();
    std::printf("relief_fence_test: the unheld latch of the same window read zeroed pages (the fault is real)\n");
}

// 7) A hold parked past the relief's cap: the relief waits out its 250 ms and gives nothing back (the trims
// stay trimmed), and once the hold drops a later relief gives the RAM back.  The AsyncHold counterpart of case
// 3, and the shape the re-review's F3 note is about: a hold nothing releases until later stalls every relief
// that runs meanwhile - a stall, not a wrong result.
void test_async_hold_parked_past_the_cap() {
    Fixture f;
    if (!f.open("async-hold-parked")) return;
    std::atomic<bool> latched{false}, quit{false};
    std::thread holder([&] {
        const AsyncHold hold = f.src.mark_reads_async();
        (void) hold;
        latched.store(true);
        while (!quit.load(std::memory_order_acquire))
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        // the hold drops as this thread's local dies, as a parked fill's does when its event is finally polled
    });
    while (!latched.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    int64_t cut = 0;
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t got = f.src.relieve_ram_floor(~0ull >> 1, 0, &cut, /*allow_unpin=*/false);
    const long waited_ms =
        (long) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    check(got == 0, "async-hold-parked: the relief gave nothing back while a hold was still up");
    check(waited_ms >= 200, "async-hold-parked: the relief waited its cap before giving up");
    check(cut > 0, "async-hold-parked: the trims ran (phase 1); the give-up is phase 2's");
    check(reads_as(f.src.blob(0, 0), f.truth[0]),
          "async-hold-parked: the trimmed expert reads its bytes from the files");
    quit.store(true, std::memory_order_release);
    holder.join();
    int64_t taken = 0;
    const uint64_t back = f.src.restore_resident(~0ull >> 1, &taken, nullptr);
    check(back > 0 && taken > 0, "async-hold-parked: the take-back restores what the give-up left trimmed");
    int64_t cut2 = 0;
    const uint64_t gave2 = f.src.relieve_ram_floor(~0ull >> 1, 0, &cut2, /*allow_unpin=*/false);
    check(gave2 > 0, "async-hold-parked: the later relief gives the RAM back once the hold dropped");
    f.src.close();
    std::printf("relief_fence_test: a parked hold made the relief give up (%ld ms wait); a later one gave back\n",
                waited_ms);
}

// ---- a relief whose wait ran out (bughunt-143 finding 2) ----

constexpr uint64_t kAll = ~0ull >> 1;

// A hold as a stream's owner has it, on this thread: up until reset.
struct Hold {
    AsyncHold h;
    explicit Hold(FileExpertSource& s) : h(s.mark_reads_async()) {}
    void drop() { h = AsyncHold(); }
};

// The pages of [p, p + n) in RAM, by the kernel's count.
size_t pages_in_ram(const uint8_t* p, size_t n) {
#if defined(__linux__)
    const uintptr_t a = ((uintptr_t) p + 4095) / 4096 * 4096, b = ((uintptr_t) p + n) / 4096 * 4096;
    std::vector<unsigned char> v((b - a) / 4096);
    check(::mincore((void*) a, b - a, v.data()) == 0, "mincore answers");
    size_t in = 0;
    for (const unsigned char x : v) in += x & 1;
    return in;
#else
    return reads_all_zero(p, n / 4096 * 4096) ? 0 : n / 4096;
#endif
}

// 8) The next relief frees what the timed-out one trimmed, with no take-back between them, and the counts are the
// kernel's.
void test_next_relief_frees_the_held_pages() {
    Fixture f;
    if (!f.open("held-pages")) return;
    std::vector<const uint8_t*> at;
    for (int64_t e = 0; e < kExperts; ++e) at.push_back(f.src.blob(0, e));
    const uint64_t can = f.src.relievable_ram_bytes();
    auto in_ram = [&] {
        uint64_t n = 0;
        for (const uint8_t* p : at) n += pages_in_ram(p, kBlob) * 4096;
        return n;
    };
    check(can > 0 && in_ram() == can, "held-pages: the copy is in RAM");
    Hold hold(f.src);
    int64_t cut = 0, cut2 = -1;
    check(f.src.relieve_ram_floor(kAll, 0, &cut) == 0 && cut == kExperts, "held-pages: cut, nothing given back");
    check(in_ram() == can, "held-pages: a held page stays");
    check(f.src.relievable_ram_bytes() == can, "held-pages: the held pages still count as relievable");
    hold.drop();
    check(f.src.relieve_ram_floor(kAll, 0, &cut2) == can, "held-pages: the next relief gives all of them back");
    check(cut2 == 0 && in_ram() == 0, "held-pages: nothing more was cut and the RAM is gone");
    check(f.src.relievable_ram_bytes() == 0 && f.src.relieve_ram_floor(kAll, 0) == 0, "held-pages: counted once");
    int64_t taken = 0;
    check(f.src.restore_resident(kAll, &taken) > 0 && taken == kExperts, "held-pages: the take-back restores all");
    for (int64_t e = 0; e < kExperts; ++e)
        check(f.src.blob(0, e) == at[(size_t) e] && reads_as(at[(size_t) e], f.truth[(size_t) e]),
              "held-pages: every expert is back in its place");
    f.src.close();
    std::printf("relief_fence_test: the relief after a timed-out one gave its pages back\n");
}

// 9) Reliefs that time out again and again trim one ask's worth, not one each; a new reader does not hold off the
// pages of the old ones.
void test_timeouts_do_not_pile_up() {
    Fixture f;
    if (!f.open("pile-up")) return;
    const uint64_t can = f.src.relievable_ram_bytes(), one = can / (uint64_t) kExperts;
    Hold hold(f.src);
    int64_t cut = 0, total = 0;
    for (int i = 0; i < 3; ++i) {
        check(f.src.relieve_ram_floor(one / 2, 0, &cut) == 0, "pile-up: the held reader keeps the pages");
        total += cut;
    }
    check(total == 1, "pile-up: three reliefs for the same bytes cut one expert");
    Hold later(f.src);
    hold.drop();
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t got = f.src.relieve_ram_floor(one / 2, 0, &cut);
    check(got >= one / 2 && cut == 0, "pile-up: freed once the readers before the cut are done");
    check(std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(200),
          "pile-up: a reader that came after the cut is not waited for");
    later.drop();
    check(f.src.relievable_ram_bytes() == can - got, "pile-up: the rest is still there to give");
    f.src.close();
    std::printf("relief_fence_test: repeated time-outs cut no more than one ask\n");
}

// 10) The take-back after a timed-out relief: the reader keeps its bytes, the places are live again as they are, and
// the next relief takes only what it trims itself.
void test_take_back_after_a_timeout() {
    Fixture f;
    if (!f.open("take-back")) return;
    const uint64_t can = f.src.relievable_ram_bytes();
    const uint8_t* const at = f.src.blob(0, 0);
    Hold hold(f.src);
    check(f.src.relieve_ram_floor(kAll, 0) == 0, "take-back: the relief timed out");
    // the files are gone from under it: what comes back must be the pages that never left
    std::error_code ec;
    fs::resize_file(f.dir.path / "experts.bin", 0, ec);
    check(!ec, "take-back: the file is emptied");
    int64_t taken = 0;
    check(f.src.restore_resident(kAll, &taken) > 0 && taken == kExperts, "take-back: re-published without a read");
    check(f.src.blob(0, 0) == at && reads_as(at, f.truth[0]), "take-back: the place is live with its bytes");
    hold.drop();
    check(f.src.relieve_ram_floor(1, 0) == can / (uint64_t) kExperts, "take-back: the next relief trims one expert");
    for (int64_t e = 0; e < kExperts; ++e)
        if (f.src.has_resident(0, e))
            check(reads_as(f.src.blob(0, e), f.truth[(size_t) e]), "take-back: no live place was discarded");
    check(f.src.relievable_ram_bytes() == can - can / (uint64_t) kExperts, "take-back: the counts agree");
    f.src.close();
    std::printf("relief_fence_test: the take-back after a timed-out relief kept the pages\n");
}

// The ring copies only from the registered share, which this fixture has none of: the same source, said to be pinned.
struct PinnedView : FileExpertSource {
    FileExpertSource& s;
    explicit PinnedView(FileExpertSource& src) : s(src) {}
    bool pinned(int64_t, int64_t) const override { return true; }
    const uint8_t* blob(int64_t l, int64_t e) override { return s.blob(l, e); }
};

// 10b) An idle prefetch ring: its copy has landed and nobody asked for the slot, so its hold still stands. The relief
// drops it instead of waiting for it.
void test_landed_ring_copy_is_no_reader() {
    Fixture f;
    if (!f.open("ring")) return;
    std::string err;
    strata::core::ForesightSwap ring;
    check(ring.init(1, kLayers, kExperts, {0}, {0}, err), "ring: init " + err);
    f.src.set_foresight_swap(&ring);
    PinnedView view(f.src);
    ring.note_miss(&view, 0, 0);
    check(ring.copies == 1, "ring: a copy was queued");
    while (!ring.slot[0].issued.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    check(f.src.relieve_ram_floor(kAll, 0) > 0, "ring: the relief gave the RAM back");
    unsigned long long ptr = 0;
    check(ring.take(0, 0, ptr) && reads_as((const uint8_t*) (uintptr_t) ptr, f.truth[0]), "ring: the slot still serves");
    f.src.set_foresight_swap(nullptr);
    f.src.close();
    std::printf("relief_fence_test: a landed ring copy did not hold off the relief\n");
}

// From here on no page can be locked (a user without the ulimit): the OS refuses to discard a locked page, which hides
// a discard under a live place.
void no_page_locks() {
#if defined(__linux__)
    const rlimit none{0, 0};
    check(::setrlimit(RLIMIT_MEMLOCK, &none) == 0, "the lock limit is lowered");
#endif
}

// 11) A take-back while a relief waits for a reader: a place it made live again is not discarded under.
void test_take_back_beside_a_waiting_relief() {
    Fixture f;
    if (!f.open("take-back-beside")) return;
    Hold hold(f.src);
    std::thread relief([&] { (void) f.src.relieve_ram_floor(kAll, 0); });
    while (f.src.has_resident(0, 0)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    int64_t taken = 0;
    (void) f.src.restore_resident(kAll, &taken);
    hold.drop();
    relief.join();
    check(taken == kExperts, "take-back-beside: every place is live again");
    for (int64_t e = 0; e < kExperts; ++e)
        check(f.src.has_resident(0, e) && reads_as(f.src.blob(0, e), f.truth[(size_t) e]),
              "take-back-beside: a live place holds its expert");
    f.src.close();
    std::printf("relief_fence_test: a take-back beside a waiting relief lost no expert\n");
}

// 12) Readers slower than the wait, two threads of reliefs and two of take-backs: no wrong byte, and in the end every
// page comes back.
void test_slow_reader_storm() {
    Fixture f;
    if (!f.open("slow-storm")) return;
    const uint64_t can = f.src.relievable_ram_bytes();
    std::atomic<bool> stop{false};
    std::atomic<int> bad{0}, reads{0};
    std::vector<std::thread> t;
    for (int r = 0; r < 3; ++r)
        t.emplace_back([&, r] {
            for (int round = 0; !stop.load(); ++round) {
                const int64_t e = (round + r) % kExperts;
                const Mark mark = f.src.mark_reads();
                const uint8_t* b = f.src.blob(0, e);
                std::this_thread::sleep_for(std::chrono::milliseconds(r == 0 ? 270 : 3));   // (0: past the wait)
                if (!reads_as(b, f.truth[(size_t) e])) ++bad;
                ++reads;
            }
        });
    for (int k = 0; k < 2; ++k) {
        t.emplace_back([&] {
            while (!stop.load()) {
                (void) f.src.relieve_ram_floor((uint64_t) 2 * kBlob, 0);
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });
        t.emplace_back([&] {
            while (!stop.load()) {
                (void) f.src.restore_resident((uint64_t) kBlob);
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        });
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(3000));
    stop.store(true);
    for (std::thread& x : t) x.join();
    check(bad.load() == 0 && reads.load() > 0, "slow-storm: every read found its bytes");
    (void) f.src.restore_resident(kAll);
    check(f.src.relievable_ram_bytes() == can, "slow-storm: the tier is whole again");
    check(f.src.relieve_ram_floor(kAll, 0) == can, "slow-storm: every page comes back");
    f.src.close();
    std::printf("relief_fence_test: %d reads beside timed-out reliefs and take-backs, none wrong\n", reads.load());
}

}  // namespace

int main() {
    // The fixture's shape (see Fixture): the paced, page-aligned, register-nothing complement - the guard takes
    // the paced path (posix_memalign), PARTIAL_PIN=1 with the cap at 0 registers nothing (the default registers
    // the whole touched arena, which the give-way then cannot trim)
    setenv("SAGUARO_PIN_GUARD", "2", 1);
    setenv("SAGUARO_PARTIAL_PIN", "1", 1);
    setenv("SAGUARO_PARTIAL_PIN_GIB", "0", 1);
    test_held_reader();
    test_many_readers_reliefs();
    test_never_ending_reader();
    test_copy_blob_storm();
    test_async_hold_latch_to_copy();
    test_unheld_latch_reads_zeroed();
    test_async_hold_parked_past_the_cap();
    test_next_relief_frees_the_held_pages();
    test_timeouts_do_not_pile_up();
    test_take_back_after_a_timeout();
    test_landed_ring_copy_is_no_reader();
    no_page_locks();
    test_take_back_beside_a_waiting_relief();
    test_slow_reader_storm();
    std::printf("relief_fence_test: %d checks passed\n", checks);
    return 0;
}
