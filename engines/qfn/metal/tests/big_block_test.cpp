// A freed block of conversation storage goes back to macOS at once (conversation_buffer.hpp's big_block_alloc): the
// process's footprint falls by it.  Through malloc it did not.
#include "saguaro_qfn/core/idle_host_ram.hpp"

#include <cstdio>
#include <cstring>
#include <mach/mach.h>
#include <memory>
#include <vector>

static double footprint_mb() {
    task_vm_info_data_t i{};
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    return task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &i, &n) == KERN_SUCCESS ? (double) i.phys_footprint / 1e6 : -1.0;
}
static int bad = 0;
static void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++bad;
}

int main() {
    using namespace strata::core;
    const double before = footprint_mb();
    std::vector<void*> v;
    for (int i = 0; i < 16; ++i) {
        v.push_back(big_block_alloc((size_t) 16 << 20));
        std::memset(v.back(), i + 1, (size_t) 16 << 20);
    }
    check(before > 0 && footprint_mb() > before + 200, "256 MiB filled are in the footprint");
    for (void* p : v) big_block_free(p, (size_t) 16 << 20);
    check(footprint_mb() < before + 30, "freed, they are out of it");

    // a capture kept for a park, whose save has landed: the hook brings its bytes back
    const size_t n = (size_t) 128 << 20;
    auto cap = std::make_shared<StateBytes>(n);
    std::memset(cap->data(), 7, n);
    TurnCaptures& t = turn_captures();
    const uint64_t id = t.put(cap, n);
    check(id != 0 && drop_landed_captures() == 0, "its writer still holds it: kept");
    cap.reset();
    check(footprint_mb() > before + 100, "held, it is in the footprint");
    check(drop_landed_captures() == n && t.take(id) == nullptr, "landed: given back, and a park finds none");
    check(footprint_mb() < before + 30, "and macOS has its bytes");
    std::printf("big_block_test: %d failed\n", bad);
    return bad == 0 ? 0 : 1;
}
