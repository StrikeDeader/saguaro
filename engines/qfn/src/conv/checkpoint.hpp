// src/conv/checkpoint.hpp - P4 item 1's tenth unit (PLAN-p4-unit-10; the map's M7 first slice,
// R22): --serve's conversation checkpoint machinery, moved verbatim out of engines/qfn/src/program/generate.cpp's
// file-local block (the region the second map carries as R22: JobThread through CheckpointPool) into
// strata::conv, the plan's engines/qfn/src/conv/ - the engine-private home beside the src/<dir>/*.hpp headers
// generate.cpp already carries (src/program/overrides.hpp, slot_binding.hpp, ...).  generate.cpp includes this
// and re-exports every name with a using-declaration where the block stood, so every call site in main() is
// unchanged (the plan's "call sites unchanged").
//
// What is here, in the block's order:
//   * JobThread - --adapt-async's one background job at a time (the asynchronous adaptive tier's copies and
//     memcpys), with the moved loop's placement: the spare SMT sibling (Windows), SAGUARO_ADAPT_JOB_CPU, or the
//     --aux-cpus threads;
//   * the conversation cache's documentation block and the three aliases - ImgKey, ConvCheckpoint,
//     ConvStateSizes;
//   * fnv1a - the region's own hash (strata::core::fnv1a64 is a different function and stays where it is);
//   * conv_state_sizes - one session's layer carve's state sizes (the library's conversation_session_sizes);
//   * ConvStreams + ConvSyncScope - the narrowed device_sync hook: while a scope stands, this thread's
//     device_sync() waits for these streams and events (those of the device it is on) and its own copies, not
//     for the whole device and without the capture lock;
//   * checkpoint_save / checkpoint_failure_is_survivable / checkpoint_restore - the library's
//     conversation_checkpoint_save/restore with the serve's sayings (#3350's survivable-failure arm;
//     SAGUARO_KV_VERIFY's verify arm);
//   * CheckpointPool - SAGUARO_CKPT_POOL's storage of dropped checkpoints for the next save or slot copy.
//
// The bundle is CUDA-typed (ConvStreams' streams and events; the sync scope's cudaError_t table), so the header
// is compiled only where generate.cpp is - the strata target: the CUDA and HIP builds behind the engine's compat
// guards (capture_lock.hpp's <cuda_runtime.h> shape) and the Metal build (metal_compat providing the names).
// That is why the move needs no CMake seat of its own and the Metal file list is unchanged: no new source file.
// narrow_sync - ConvStreams::run's wait - comes from src/core/conversation_copy.hpp (PLAN-p125k's narrowed
// park/restore wait, the device_sync_override hook's function): the "../core/" shape below is the engine's
// established one - generate.cpp itself reaches that same header through "../core/conversation_copy.hpp"
// beside its other ../ includes - and a forward declaration instead would leave a link trap for any TU that
// forgot it.
//
// Behaviour identical by construction: the bodies are the moved ones, verbatim - the only rewrites are the five
// free functions' `inline` (header-defined now; in generate.cpp they sat in the file's anonymous namespace)
// and the namespace wrapper (REPORT-p4-unit-10.md lists every rewritten line).  The two env reads
// (SAGUARO_ADAPT_JOB_CPU in JobThread's loop, SAGUARO_KV_VERIFY in checkpoint_restore) moved with the code,
// as the map's R22 row (env=2) says.
#pragma once

#include <cuda_runtime.h>

// (the relative path: this header lives in src/conv/, conversation_copy.hpp in src/core/ - the same ../ shape
// generate.cpp uses for it; see the note above)
#include "saguaro_qfn/core/idle_host_ram.hpp"
#include "../core/conversation_copy.hpp"   // strata::core::conversation_detail::narrow_sync (ConvStreams::run's wait)

#include "saguaro_qfn/core/capture_lock.hpp"          // strata::core::device_sync / device_sync_override / device_sync_override_arg
#include "saguaro_qfn/core/conversation_cache.hpp"    // strata::core::ConversationCheckpoint / ConversationImageKey
#include "saguaro_qfn/core/conversation_snapshot.hpp" // strata::core::ConversationStateSizes / conversation_session_sizes / conversation_checkpoint_save / conversation_checkpoint_restore
#include "saguaro_qfn/kernels/cpu/pool.hpp"           // strata::kernels::cpu::pin_current_thread (JobThread's placement)
#include "saguaro_qfn/platform/aux_cpus.hpp"          // strata::aux_cpus::note_owned_thread / pin_current_thread
#include "saguaro_qfn/platform/thread_name.hpp"       // strata::platform::name_this_thread

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX   // (generate.cpp's own pattern above its <windows.h>: the min/max macros would break the TUs below)
#endif
#include <windows.h>   // JobThread::smt_spare_cpu's GetLogicalProcessorInformationEx and its structs
#endif

#include <atomic>             // std::atomic (JobThread's done_)
#include <condition_variable> // std::condition_variable (JobThread)
#include <cstddef>            // size_t, std::ptrdiff_t
#include <cstdint>            // uint8_t / uint64_t (fnv1a)
#include <cstdio>             // std::fprintf / stderr (the save/restore sayings)
#include <cstdlib>            // std::getenv / std::atoi (the two env reads)
#include <functional>         // std::function (JobThread's job)
#include <mutex>              // std::mutex (JobThread, CheckpointPool)
#include <string>             // std::string (the error outs)
#include <thread>             // std::thread (JobThread)
#include <utility>            // std::move (CheckpointPool)
#include <vector>             // std::vector (ConvStreams, CheckpointPool)

namespace strata::conv {

/// --adapt-async: one background job at a time (the asynchronous adaptive tier's copies and memcpys).  `post` hands
/// it over, `idle` says whether it has finished; the owner never posts while a job runs.
class JobThread {
public:
    JobThread() : th_([this] { loop(); }) {}
    ~JobThread() {
        { std::lock_guard<std::mutex> lk(mu_); quit_ = true; }
        cv_.notify_one();
        th_.join();
    }
    JobThread(const JobThread&) = delete;
    JobThread& operator=(const JobThread&) = delete;
    void post(std::function<void()> f) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_ = std::move(f);
            has_ = true;
            done_.store(false, std::memory_order_release);
        }
        cv_.notify_one();
    }
    bool idle() const { return done_.load(std::memory_order_acquire); }
    void wait() const { while (!idle()) std::this_thread::yield(); }
private:
    // The second logical processor of the last physical core that has two: an SMT sibling no pool worker or host loop
    // is pinned to (the pool takes the first of every core but the first, the host the first core), or -1.
    static int smt_spare_cpu() {
#if defined(_WIN32)
        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
        if (len == 0) return -1;
        std::vector<char> buf(len);
        if (!GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(),
                                              &len))
            return -1;
        int best = -1, core = 0;
        for (const char* p = buf.data(); p < buf.data() + len;
             p += ((const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) p)->Size, ++core) {
            const auto* e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) p;
            const GROUP_AFFINITY& ga = e->Processor.GroupMask[0];
            int seen = 0;
            for (int bit = 0; bit < 64; ++bit)
                if ((ga.Mask & (1ull << bit)) && ++seen == 2 && core > 0) best = ga.Group * 64 + bit;
        }
        return best;
#else
        return -1;
#endif
    }
    void loop() {
        // the job's memcpys stay off the host's core and the pool's: by default the spare SMT sibling of the last
        // two-thread core (Windows); SAGUARO_ADAPT_JOB_CPU=<logical cpu>, or -1 for no pinning.  Without either, --aux-cpus
        // (off by default) puts the thread on the spare CPUs; an explicit SAGUARO_ADAPT_JOB_CPU is the user's word over it.
        strata::platform::name_this_thread("saguaro-adjob");
        const char* c = std::getenv("SAGUARO_ADAPT_JOB_CPU");
        const int cpu = c != nullptr ? std::atoi(c) : smt_spare_cpu();
        if (cpu >= 0) (void) strata::kernels::cpu::pin_current_thread(cpu);
        if (c != nullptr) strata::aux_cpus::note_owned_thread();
        else if (cpu < 0) strata::aux_cpus::pin_current_thread();
        for (;;) {
            std::function<void()> f;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return has_ || quit_; });
                if (!has_) return;
                f = std::move(job_);
                has_ = false;
            }
            f();
            done_.store(true, std::memory_order_release);
        }
    }
    std::mutex mu_;
    std::condition_variable cv_;
    std::function<void()> job_;
    bool has_ = false, quit_ = false;
    std::atomic<bool> done_{true};
    std::thread th_;   // last: started once the members above exist
};

// ---- --serve's conversation cache.  A chat or an agent sends the whole conversation again with every request, and
// reading it again is what made a long session wait minutes for every turn.  What a sequence leaves behind splits in
// two, and only one half needs copying:
//   * POSITIONAL state - the KV cache of the 12 QSA layers and their pooled indexer keys, the draft layer's KV.  A
//     cell is written once for its position and read only by later positions (the block scores take `dead` for the
//     block being filled, never its pooled row), so rewinding to a position just means writing from there again.
//   * RUNNING state - the 36 GDN recurrences and conv histories, each QSA layer's indexer tail (the unfinished
//     block's raw keys) and the PLE's normalized history.  Each describes "everything so far" and cannot be
//     rewound, so a checkpoint is a copy of exactly these: ~118 MB, the same set the verifier snapshots to roll
//     back rejected drafts.
// A checkpoint is only valid while the positional cells below it still hold ITS tokens, so the serve loop keeps
// just the checkpoints that are prefixes of the tokens the session holds now.
using ImgKey = strata::core::ConversationImageKey;
using ConvCheckpoint = strata::core::ConversationCheckpoint;

inline uint64_t fnv1a(const void* data, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* p = (const uint8_t*) data;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

using ConvStateSizes = strata::core::ConversationStateSizes;

inline ConvStateSizes conv_state_sizes(const strata::core::ModelGeometry& g, const strata::core::SessionState& ss) {
    ConvStateSizes z;
    std::string error;
    // a split stage's session owns only its layer range's state (see SessionState's carve note); the geometry
    // and the carve have already passed engine validation
    strata::core::conversation_session_sizes(g, ss, z, error);
    return z;
}

/// While a ConvSyncScope stands, this thread's device_sync() waits for these streams and events (those of the device it
/// is on) and its own copies, not for the whole device and without the capture lock.
struct ConvStreams {
    std::vector<std::pair<int, cudaStream_t>> streams;   // (device, stream)
    std::vector<std::pair<int, cudaEvent_t>> events;     // after commits queued on a stage's window stream
    static cudaError_t run(void* self) {
        const ConvStreams& c = *static_cast<ConvStreams*>(self);
        if (const cudaError_t e = strata::core::conversation_detail::narrow_sync(c.streams); e != cudaSuccess) return e;
        int dev = 0;
        if (const cudaError_t e = cudaGetDevice(&dev); e != cudaSuccess) return e;
        for (const auto& [d, ev] : c.events)
            if (d == dev)
                if (const cudaError_t e = cudaEventSynchronize(ev); e != cudaSuccess) return e;
        return cudaSuccess;
    }
};
struct ConvSyncScope {   // (this thread only)
    bool on;
    cudaError_t (*was)(void*) = nullptr;   // (scopes nest)
    void* was_arg = nullptr;
    ConvSyncScope(bool o_, ConvStreams* s) : on(o_) {
        if (!on) return;
        was = strata::core::device_sync_override();
        was_arg = strata::core::device_sync_override_arg();
        strata::core::device_sync_override() = &ConvStreams::run;
        strata::core::device_sync_override_arg() = s;
    }
    ~ConvSyncScope() {
        if (!on) return;
        strata::core::device_sync_override() = was;
        strata::core::device_sync_override_arg() = was_arg;
    }
};

/// Copies the running state out (this session's carve only).  The caller has synchronized the device.
inline bool checkpoint_save(ConvCheckpoint& c, const strata::core::SessionState& ss, const strata::core::ModelGeometry& g) {
    std::string error;
    if (strata::core::conversation_checkpoint_save(c, ss, g, error)) return true;
    std::fprintf(stderr, "saguaro serve: checkpoint save: %s\n", error.c_str());   // the caller's ERR has no reason
    return false;
}

/// #3350: a conversation checkpoint is an optimization, like parking.  After a failed save: true when the failure was
/// only the copy's memory (a host or driver allocation, which does not stick), so the caller goes on without that
/// checkpoint; false when the GPU itself is unwell (a sticky error comes back from the synchronize), which still ends
/// the request as before.
inline bool checkpoint_failure_is_survivable() {
    (void) cudaGetLastError();   // clears a failed allocation; a sticky error is not cleared and is returned again below
    // (our capture lock: the device sync waits for graph captures on other threads instead of breaking them)
    return strata::core::device_sync() == cudaSuccess;
}

/// Puts a checkpoint's running state back; the positional cells below it are the caller's to guarantee.
inline bool checkpoint_restore(const ConvCheckpoint& c, strata::core::SessionState& ss, const strata::core::ModelGeometry& g) {
    std::string error;
    if (strata::core::conversation_checkpoint_restore(c, ss, g, error)) {
        static const bool verify = [] { const char* v = std::getenv("SAGUARO_KV_VERIFY"); return v != nullptr && std::atoi(v) != 0; }();
        if (verify) {
            ConvCheckpoint back;
            back.ids = c.ids;
            const bool ok = strata::core::conversation_checkpoint_save(back, ss, g, error);   // (no device sync: a window in flight may need this thread)
            const bool same = ok && back.gdn == c.gdn && back.ple == c.ple && back.tails == c.tails && back.dead == c.dead &&
                              back.block_pos == c.block_pos;
            std::fprintf(stderr, "saguaro state check: a checkpoint of %zu tokens mounted: %s\n", c.ids.size(),
                         same ? "equal" : "DIFFERS from the checkpoint");
        }
        return true;
    }
    std::fprintf(stderr, "saguaro serve: checkpoint restore: %s\n", error.c_str());
    return false;
}

/// SAGUARO_CKPT_POOL: the storage of dropped checkpoints, for the next save or slot copy to reuse.  `give` keeps a
/// checkpoint's vectors (its tokens, pictures and marks cleared), `take` hands one back (an empty checkpoint when none
/// is kept).  At most `cap` are kept (a batch admission drops and takes about two), the rest are freed as before.
class CheckpointPool {
public:
    explicit CheckpointPool(bool on, size_t cap = 2) : on_(on), cap_(cap) {
        if (on_) strata::core::idle_ram_givers().add(this, [this] { return clear(); });
    }
    ~CheckpointPool() { strata::core::idle_ram_givers().remove(this); }
    bool on() const { return on_; }
    void give(ConvCheckpoint&& c) {
        if (!on_ || c.gdn.empty()) return;
        clear_marks(c);
        std::lock_guard<std::mutex> lk(mu_);
        if (free_.size() < cap_) free_.push_back(std::move(c));
    }
    ConvCheckpoint take() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!on_ || free_.empty()) return ConvCheckpoint{};
        ConvCheckpoint c = std::move(free_.back());
        free_.pop_back();
        return c;
    }
    /// v.erase(remove_if(v, drop)) with the dropped ones given to the pool (the kept ones keep their order)
    template <class Drop> void erase_if(std::vector<ConvCheckpoint>& v, Drop drop) {
        size_t w = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            if (drop(static_cast<const ConvCheckpoint&>(v[i]))) { give(std::move(v[i])); continue; }
            if (w != i) v[w] = std::move(v[i]);
            ++w;
        }
        v.erase(v.begin() + (std::ptrdiff_t) w, v.end());
    }
    size_t clear() {   // (RAM is short: the next save allocates afresh)
        const size_t n = bytes();
        std::lock_guard<std::mutex> lk(mu_);
        free_.clear();
        return n;
    }
    size_t bytes() {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const ConvCheckpoint& c : free_) n += c.bytes();
        return n;
    }
private:
    static void clear_marks(ConvCheckpoint& c) {
        c.ids.clear(); c.imgs.clear(); c.used = 0; c.pinned = c.root = false;
        for (ConvCheckpoint& part : c.stage_parts) clear_marks(part);
    }
    bool on_;
    size_t cap_;
    std::mutex mu_;
    std::vector<ConvCheckpoint> free_;
};

}  // namespace strata::conv
