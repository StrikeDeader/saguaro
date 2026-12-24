#pragma once
// PLAN-pa10 (parity item 10): the live read-progress beat inside a chunk for the non-QFN engines.
// QFN prints an RHB beat several times a second during a prompt read (read_progress.hpp's figure + generate.cpp's
// rhb_print) and serve/server.py turns them into the live per-second read rate and the turn record's read_ms.
// The other six engines (GLM, DS4/ERNIE, MM3, Hy4, IK2, Ling) printed progress only per chunk (or not at all),
// so the web graph showed bursts for them.  This is the same line from inside their chunk loops - one host
// point per chunk (or per progress-callback call) - in the format the server parses for QFN:
//
//   RHB rid=<rid|0> stage=read done=<new tokens done> new=<new tokens total> reused=<n>
//       pass=<i>/<n> ms=<read ms> stage_ms=<ms> pos0=<unit's first token> chunk=<unit's tokens>
//
// Cheap by construction: host counters only - no device syncs, no readbacks, no allocation on the beat path
// (one protocol_write - PLAN-p1-stdout-swap: the beat is a protocol line, it goes to the protocol fd, never
// through stdio).  Rate limit: at most one line per 230 ms per rid (QFN's cadence; a different rid's
// beat is never held back by it).  done= is belted per rid and read - never decreasing, a new read of a rid (another
// `new`) starts its belt over - so a progress callback repeating its last figure never walks the server's figure
// back, also with several rids' reads interleaved.  At most 64 rids are remembered (the oldest beaten goes).  The mutex is taken only on the beat path (a GLM / DS4 / Ling progress callback can
// run on a pipeline thread); nothing else synchronises with it.
#include <chrono>
#include <cstdio>
#include <map>
#include <mutex>

#include "saguaro/platform/protocol_out.hpp"   // (PLAN-p1-stdout-swap: the beat is a protocol line - the protocol fd's writer)

namespace maya::program {

class ReadBeat {
  public:
    /// A beat of the read in flight.  rid: the request's id on the wire (0 solo); done: the new tokens whose
    /// reading is complete (the reused base out); newn: the read's new tokens in total; reused: the base;
    /// ms: the read's own running time so far; stage_ms: the part of it spent staging (0: none said - these
    /// engines stage before their read clock starts); pos0 / chunk: the unit just finished (its first token /
    /// its tokens; 0 / 0: none named - a mid-run progress point - and the line then carries pos0=-1 chunk=0,
    /// QFN's piece-boundary shape).
    void beat(long long rid, long long done, long long newn, long long reused, double ms, double stage_ms = 0.0,
              long long pos0 = 0, long long chunk = 0, const char* stage = "read") {
        if (newn <= 0 || done < 0) return;   // nothing of this read is being read (a warm run)
        std::lock_guard<std::mutex> lk(mu_);
        const auto now = std::chrono::steady_clock::now();
        auto it = reads_.find(rid);
        if (it == reads_.end()) {
            if (reads_.size() >= kKeep) {   // (bounded: the rid not beaten longest goes - QFN prunes past 64 too)
                auto old = reads_.begin();
                for (auto j = reads_.begin(); j != reads_.end(); ++j)
                    if (j->second.t < old->second.t) old = j;
                reads_.erase(old);
            }
            it = reads_.emplace(rid, Read{}).first;
            it->second.t = now - std::chrono::seconds(1);   // (a new rid's first beat is never held back)
        }
        Read& r = it->second;
        if (r.newn != newn || ms < r.ms) {   // a new read of this rid (another `new`, or its clock started over - a
            r.newn = newn;                   //  solo engine's next request is rid 0 again): its belt starts over
            r.done = 0;
        }
        r.ms = ms;
        if (done > r.done) r.done = done;
        if (std::chrono::duration<double, std::milli>(now - r.t).count() < 230.0) return;
        r.t = now;
        const long long belted = r.done;
        const long long pi = chunk > 0 ? 1 : 0, pn = chunk > 0 ? 1 : 0;   // the unit just finished: its passes stand
        maya::platform::protocol_printf("RHB rid=%lld stage=%s done=%lld new=%lld reused=%lld pass=%lld/%lld ms=%.0f stage_ms=%.0f"
                    " pos0=%lld chunk=%lld\n",
                    rid, stage, belted, newn, reused, pi, pn, ms, stage_ms, chunk > 0 ? pos0 : -1LL, chunk);
    }

  private:
    struct Read {
        std::chrono::steady_clock::time_point t;   // its last line's time
        long long newn = -1, done = 0;             // the read's new tokens, and its belted done=
        double ms = 0.0;                           // its last beat's read time (it only grows within one read)
    };
    static constexpr size_t kKeep = 64;
    std::mutex mu_;
    std::map<long long, Read> reads_;   // rid -> its read (a belt per rid: interleaved --parallel reads never
                                        //  reset each other's)
};

}  // namespace maya::program
