// runtime/mem/include/saguaro/mem/pregrow_wiring.hpp - the engine's wiring of the `mem` thread:
// ONE MemWorker whose handler dispatches on JobKind, the HostArena, and the engine's VMM acts
// (p3-mem-thread-pregrow PLAN item 3's engine half - "HostArena's ensure_ahead() and the VMM maps
// of growth move onto this thread"; ref/ARCH-saguaro.md 2.1's `mem` row + 2.3 + 5.6;
// ref/SPEC-saguaro.md PERF-9).
//
// WHY THIS FILE EXISTS.  Item 3's delivered mechanism (mem_worker.hpp) had the job kinds, the
// builders and the proof that ensure_ahead runs on the worker's thread - but no handler: the
// engine had nothing to instantiate that turns a posted job into the arena's ensure or the VMM
// map.  This is that handler, as a reusable runtime component (the header-only ledger.hpp /
// host_arena.hpp / mem_worker.hpp pattern), so the engine's remaining work is pure instantiation:
//
//   * build ONE PregrowWiring beside the serve loop (main()/session state), with the engine's
//     HostArena and its VMM map hook;
//   * attach the step's gate to its worker - GrowPath::pregrow().set_worker(&wiring.worker())
//     (grow_path.hpp) - and the step's growth check then posts back jobs through it (ARCH 2.2);
//   * bracket each step with StepHostClock and print its info_facts at the step boundary;
//   * drain completions at the step boundary (worker().drain), where the serve loop already is.
//
// WHAT THE HANDLER RUNS, AND THE ONE THING IT REFUSES (mem_worker.hpp's rule, ARCH 2.3):
//   * arena_ensure, the range shape (ptr != null, grain > 0, PIECES): HostArena::ensure_ahead(ptr,
//     bytes, grain) - piece by piece, no standing registration touched, no alias moves.  Safe here.
//   * arena_ensure, the range shape with grain == 0 (PREFIX): REFUSED (ok=false).  The PREFIX shape
//     CYCLES a standing registration to a superset, which can MOVE the device aliases the kernels
//     hold - it needs the device quiet and the pool's gate, so it stays on the caller's thread (the
//     engine's qsa_host_arena_ensure runs it).  The builders already document that a grain-0 range
//     job is asking for the cycle; the handler refuses it as well, so a mis-posted PREFIX job can
//     never race the kernels' aliases even if a caller forgets the rule.
//   * arena_ensure, the chunk shape (ptr == null): HostArena::ensure_ahead(node, bytes) - keep one
//     node registered a chunk past its watermark (ARCH 5.6).  Safe here: the arena's own mutex
//     guards its chunk table, so the worker may run it while the step sub-allocates.
//   * back / unback / remap: the engine's injected VMM hook - the growth's maps (ARCH 2.3:
//     "Mapping new memory (pre-grow, VMM map into unused VA) needs no quiet point").  No hook:
//     refused (the step's growth then waits at the next compare, counted - PregrowGate's stall).
//
// Threading is MemWorker's and is not re-derived here: the serve loop is the only poster, this
// worker the only runner (the handler runs on IT, never on the caller's thread), the serve loop
// the only drainer.  The wiring adds no lock, no thread and no stream of its own - a Job carries
// no stream, so the handler structurally cannot touch one (ARCH 2.1).
#pragma once

#include "saguaro/mem/host_arena.hpp"
#include "saguaro/mem/mem_worker.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>

namespace saguaro::mem {

class PregrowWiring {
public:
    // The engine's VMM acts for back / unback / remap: map more behind a window (back), give a
    // window's memory back (unback), move a range's mapping (remap).  Returns the cells (back /
    // unback) or bytes (remap) the job actually moved, or a negative figure when the act was
    // refused.  Runs ON THE WORKER THREAD, and only ever on it - the engine's hook must do the
    // VMM work and nothing that touches a stream the step is using.  Null = every such job is
    // refused (the wiring is arena-only until the engine hands it its maps).
    using VmmHook = std::function<int64_t(const Job&)>;

    // `depth` is the job queue's bound (MemWorker's: small on purpose - the step re-posts at the
    // next step).  `arena` must outlive the wiring (it is the engine's, e.g. layer.cpp's
    // host_arena()); the hook may be set late only by rebuilding - the handler captures both.
    PregrowWiring(HostArena& arena, VmmHook vmm, size_t depth = 64)
        : arena_(arena), vmm_(std::move(vmm)),
          worker_([this](const Job& j) { return dispatch(j); }, depth) {}

    PregrowWiring(const PregrowWiring&) = delete;
    PregrowWiring& operator=(const PregrowWiring&) = delete;

    ~PregrowWiring() { worker_.stop(); }   // drains, then joins (MemWorker's contract)

    // The worker: the serve loop posts the gate's back jobs through it and drains its completions
    // at the step boundary.
    MemWorker& worker() { return worker_; }
    const MemWorker& worker() const { return worker_; }
    HostArena& arena() { return arena_; }

    // The two safe arena-ensure shapes, posted.  Both return false when the queue is full or the
    // worker is stopped - the caller's growth then waits at the next step (PregrowGate counts it),
    // exactly as a refused post from the gate itself behaves.
    bool post_arena_ensure_chunk(int node, size_t backed_bytes, ConvId conv = kNoConv) {
        return worker_.post(arena_ensure_chunk_job(node, backed_bytes, conv));
    }
    bool post_arena_ensure_range(void* ptr, size_t bytes, size_t grain, ConvId conv = kNoConv) {
        return worker_.post(arena_ensure_range_job(ptr, bytes, grain, conv));
    }

    // The serve loop's step-boundary drain (MemWorker::drain): take up to `max` completions.
    size_t drain(Completion* out, size_t max) { return worker_.drain(out, max); }
    void stop() { worker_.stop(); }

private:
    // The dispatch: the JobKind decides the act, the shapes decide what is safe here.  Runs on the
    // WORKER thread only (MemWorker::run calls the handler outside its mutex).
    Completion dispatch(const Job& j) {
        switch (j.kind) {
            case JobKind::arena_ensure: {
                if (j.ptr != nullptr) {
                    // The range shape.  grain == 0 is the PREFIX shape - it cycles a standing
                    // registration and can move device aliases, so it must NEVER run here: refuse.
                    if (j.grain == 0) return Completion{j.kind, j.conv, false, 0, j.seq};
                    const HostArena::RangeEnsure r = arena_.ensure_ahead(j.ptr, j.bytes, j.grain);
                    const bool ok = r == HostArena::RangeEnsure::registered ||
                                    r == HostArena::RangeEnsure::already;
                    return Completion{j.kind, j.conv, ok, ok ? (int64_t) j.bytes : 0, j.seq};
                }
                // The chunk shape: keep `node` registered one chunk past its watermark.  Added > 0
                // is the fresh-registration success; 0 (already a chunk past the watermark, or
                // dedicated mode) moves nothing and reports ok=false - the step's growth check
                // reads the arena's state, never this figure (the handler shape mem_worker_test
                // pinned when the mechanism landed).
                const int added = arena_.ensure_ahead(j.node, j.bytes);
                return Completion{j.kind, j.conv, added > 0, added, j.seq};
            }
            case JobKind::back:
            case JobKind::unback:
            case JobKind::remap: {
                if (!vmm_) return Completion{j.kind, j.conv, false, 0, j.seq};
                const int64_t moved = vmm_(j);
                return Completion{j.kind, j.conv, moved >= 0, moved, j.seq};
            }
        }
        return Completion{j.kind, j.conv, false, 0, j.seq};
    }

    HostArena& arena_;
    VmmHook vmm_;
    // Declared last: destroyed first, so the worker is stopped and joined before the hook and the
    // arena reference it captured die.
    MemWorker worker_;
};

}  // namespace saguaro::mem