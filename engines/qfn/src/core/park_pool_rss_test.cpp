// paul-oom-140b6 round 2: the park pool's trim must hand its pages back to the kernel.  The Paul gate of 12-18
// (ref-run2/server.log) trimmed "3.75 GiB of idle blocks" at 23:59:22 and `available` stayed 3.89 GiB: the 16 MiB
// segments came from malloc, and once glibc's dynamic mmap threshold has risen past 16 MiB (a freed mmapped chunk
// of up to 32 MiB raises it) they live in its heaps, where free() keeps them.  Reproduced here with RSS
// (/proc/self/statm): the old allocator path keeps the bytes after the free, the buffer's blocks now do not.
#include "saguaro_qfn/core/conversation_buffer.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unistd.h>
#include <vector>

using namespace strata::core;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
constexpr size_t MI = 1u << 20;
size_t rss() {
    FILE* f = std::fopen("/proc/self/statm", "r");
    if (f == nullptr) return 0;
    unsigned long size = 0, res = 0;
    const int n = std::fscanf(f, "%lu %lu", &size, &res);
    std::fclose(f);
    return n == 2 ? (size_t) res * (size_t) sysconf(_SC_PAGESIZE) : 0;
}
}  // namespace

int main() {
    if (rss() == 0) { std::printf("park_pool_rss_test: no /proc/self/statm - skipped\n"); return 0; }
    constexpr size_t kBlocks = 32, kBlock = 16 * MI;   // 512 MiB in the pool's own block size
    // the engine's state: a 24 MiB mmapped chunk freed raises glibc's mmap threshold to 24 MiB
    { void* big = std::malloc(24 * MI); std::memset(big, 1, 24 * MI); std::free(big); }

    {   // the old path (std::allocator, i.e. malloc) - what the pool's trim freed through before round 2
        const size_t r0 = rss();
        std::vector<uint8_t*> v;
        std::vector<void*> live;   // the engine's other small allocations, interleaved: the heap top cannot shrink
        for (size_t i = 0; i < kBlocks; ++i) {
            v.push_back(std::allocator<uint8_t>().allocate(kBlock));
            std::memset(v.back(), 2, kBlock);
            live.push_back(std::malloc(4096));
        }
        const size_t r1 = rss();
        for (uint8_t* p : v) std::allocator<uint8_t>().deallocate(p, kBlock);
        const size_t r2 = rss();
        for (void* p : live) std::free(p);
        std::printf("old path: +%zu MiB touched, %zu MiB still resident after the free\n", (r1 - r0) / MI,
                    (r2 > r0 ? r2 - r0 : 0) / MI);
    }
    {   // round 2: a parked image's blocks, dropped into the pool, then trimmed by a growing K/V
        const size_t r0 = rss();
        {
            ConversationBuffer b;
            b.resize_for_overwrite(kBlocks * kBlock);
            b.visit(0, kBlocks * kBlock, [&](uint8_t* p, size_t n, size_t) { std::memset(p, 3, n); return true; });
            check(rss() >= r0 + kBlocks * kBlock * 9 / 10, "the image is resident");
        }
        const size_t held = parked_block_pool_held();
        check(held > 0, "the dropped image's blocks wait in the pool");
        const size_t r1 = rss();
        const size_t trimmed = parked_block_pool_trim(0);
        const size_t r2 = rss();
        check(trimmed == held && parked_block_pool_held() == 0, "the trim empties the pool");
        check(r1 > r2 && r1 - r2 >= trimmed * 9 / 10, "the trimmed bytes leave the process (munmap)");
        std::printf("pool: %zu MiB trimmed, RSS %zu -> %zu MiB\n", trimmed / MI, r1 / MI, r2 / MI);
    }
    {   // a buffer that never reaches the pool (not the segment size) goes back at its free too
        const size_t r0 = rss();
        {
            ConversationBuffer b;
            b.resize_for_overwrite(3 * MI + 4096);
            b.visit(0, 3 * MI + 4096, [&](uint8_t* p, size_t n, size_t) { std::memset(p, 4, n); return true; });
        }
        parked_block_pool_trim(0);
        check(rss() <= r0 + MI, "a non-segment block is unmapped at its free");
    }
    std::printf("park_pool_rss_test: %d checks passed\n", checks);
    return 0;
}
