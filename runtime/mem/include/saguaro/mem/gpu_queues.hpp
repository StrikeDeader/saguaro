// runtime/mem/include/saguaro/mem/gpu_queues.hpp - which of a card's hardware queues a stream gets.
// ROCm lays every stream of one priority on GPU_MAX_HW_QUEUES (4) hardware queues, the null stream and the runtime's own
// map / unmap commands among them.  A step's graph can wait on the card for the host thread (QFN's expert doorbells), so
// what the host thread waits for beside one must not lie behind it on the same queue: it goes to the high-priority
// queues, where no step runs.
#pragma once

#include <cuda_runtime.h>

#include <map>
#include <mutex>
#if (defined(SAGUARO_USE_HIP) || defined(MAYA_USE_HIP)) && !defined(SAGUARO_HIP_GFX906)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>
#endif

namespace saguaro::mem {

// The current card's stream for what the host thread waits for beside a step.  AMD: one a card, high priority, for every
// user of it; else a new stream each.  `mine`: the caller destroys it.  Null: refused (the runtime's last error says why).
inline cudaStream_t host_wait_stream(int dev, bool& mine) {
    cudaStream_t s = nullptr;
    mine = true;
#if (defined(SAGUARO_USE_HIP) || defined(MAYA_USE_HIP)) && !defined(SAGUARO_HIP_GFX906)
    static std::mutex mu;
    static std::map<int, cudaStream_t> of;   // (kept to the end of the process)
    std::lock_guard<std::mutex> lk(mu);
    cudaStream_t& kept = of[dev];
    int lo = 0, hi = 0;
    if (kept == nullptr && hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess &&
        hipStreamCreateWithPriority(&kept, hipStreamNonBlocking, hi) != hipSuccess)
        kept = nullptr;
    if (kept != nullptr) return mine = false, kept;
    (void) cudaGetLastError();
#else
    (void) dev;
#endif
    return cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess ? s : nullptr;
}

#if (defined(SAGUARO_USE_HIP) || defined(MAYA_USE_HIP)) && !defined(SAGUARO_HIP_GFX906)
// The R9700 / RX 9000 "bimodal prompt speed" (0.2.0 known limit).  The runtime opens the process's hardware queues
// lazily, as the first stream of each kind is used, and the kernel's scheduler (MES) puts a queue on one of the
// card's compute pipes when the queue first gets work.  The loader threads reach their streams in a different order
// every start, so in about half of the starts the prompt path's two busy queues (the compute stream and the expert
// staging stream) landed on the SAME pipe: every one of the ~30,000 hand-offs of a prompt then waits for the pipe to
// switch queues, and a 4K prompt reads 13% slower (p620, 1,980 vs 2,290 tok/s).  Opening the queues here, one after
// the other on the main thread and before any other thread exists, makes the placement the same in every start (and
// it is the fast one).  Streams are destroyed again; the runtime keeps the queues.
//   Two queues are enough (R9700, "nn": 0 slow of 32 fresh starts, unprimed 10 of 32); five (nnnnh) fixed the starts too but cost
//   decode 2 to 3.6% and two expert slots, four normal ones did not even fix the starts.
//   SAGUARO_HIP_QUEUE_PRIME unset: gfx1200 / gfx1201 on Linux only, "nn" (not when GPU_MAX_HW_QUEUES is 1 or 2, #3480); "0": off; any other string is a spec
//   ('n' = a stream at the default priority, 'h' = at the highest) for experiments on other cards.
// Once a card and process: the first caller's.  `alloc` / `release`: the caller's device memory.
template <class Alloc, class Release>
void prime_hw_queues(int dev, const Alloc& alloc, const Release& release) {
    static std::mutex mu;
    static std::set<int> primed;
    std::lock_guard<std::mutex> lk(mu);
    if (!primed.insert(dev).second) return;
    const char* env = std::getenv("SAGUARO_HIP_QUEUE_PRIME");
    if (env != nullptr && std::strcmp(env, "0") == 0) return;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || dev < 0 || dev >= n_dev) { (void) cudaGetLastError(); return; }
    const char* spec = env != nullptr && env[0] != 0 ? env : nullptr;
    if (spec == nullptr) {
#if defined(_WIN32)
        return;
#else
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || std::strncmp(prop.gcnArchName, "gfx120", 6) != 0) {
            (void) cudaGetLastError();
            return;
        }
        // #3480: with the runtime capped to two hardware queues (GPU_MAX_HW_QUEUES=1 or 2, the user's own setting) the two
        // primed queues are all of them: the high-priority draft stream and the side stream share them and a 4K prompt
        // reads 39% slower (RX 9060 XT, 681-753 against 1188-1238 tok/s).  Not primed then; a spec in
        // SAGUARO_HIP_QUEUE_PRIME still is.
        const char* cap = std::getenv("GPU_MAX_HW_QUEUES");
        if (cap != nullptr && std::atoi(cap) >= 1 && std::atoi(cap) <= 2) {
            std::fprintf(stderr, "saguaro generate: GPU queues not primed: GPU_MAX_HW_QUEUES=%s leaves none for the draft stream "
                                 "(SAGUARO_HIP_QUEUE_PRIME=nn primes them anyway)\n", cap);
            return;
        }
        spec = "nn";
#endif
    }
    int was = 0;
    (void) cudaGetDevice(&was);
    if (was != dev && cudaSetDevice(dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    void* buf = alloc(256);
    int lo = 0, hi = 0;
    const bool have_prio = hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess;
    std::vector<cudaStream_t> ss;
    for (const char* c = spec; buf != nullptr && *c != 0; ++c) {
        cudaStream_t s = nullptr;
        const bool ok = (*c == 'h' && have_prio) ? hipStreamCreateWithPriority(&s, hipStreamNonBlocking, hi) == hipSuccess
                                                 : cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess;
        if (!ok) continue;
        (void) cudaMemsetAsync(buf, 0, 256, s);
        (void) cudaStreamSynchronize(s);
        ss.push_back(s);
    }
    for (cudaStream_t s : ss) (void) cudaStreamDestroy(s);
    if (buf != nullptr) release(buf);
    if (was != dev) (void) cudaSetDevice(was);
    (void) cudaGetLastError();
    std::fprintf(stderr, "saguaro generate: opened %zu GPU queues in a fixed order (SAGUARO_HIP_QUEUE_PRIME=0 turns it off)\n", ss.size());
}
#endif

}  // namespace saguaro::mem
