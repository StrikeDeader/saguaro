// engines/qfn/tests/core/commit_watch_test.cpp - ckpt-commit-event: the deferred commit's completion event rides
// a stream no capture ever claims.  The 1.3.7 RX 9070 XT crash: an admission's checkpoint restore cudaEventSynchronize's
// a slot's deferred commit event (ConvStreams::run, generate.cpp) while the serving thread holds that event's stream
// cs_ open in a window capture; HIP rejects the wait ("operation not permitted on an event last recorded in a
// capturing stream"), the failed wait poisons the open capture, and the next launch inside it ends the engine -
// both in-flight requests lost.  The fix (verify.cpp's commit_deferred) records the commit's end on an intermediate
// event on cs_ (outside any capture - every capture of cs_ is a begin/end pair on the serving thread, closed before
// commit_deferred runs), has a watch stream no capture ever claims wait it stream-ordered, and records the dcommit
// event on the watch stream behind the wait: the same completion order, same bytes, and a wait legal under both
// readings of HIP's rule (the recording stream never captures, and no record of the event ever happens in one).
//
// This is a model of the runtime semantics the fix rests on - streams as ordered queues of operations, events as
// records on a stream, capture as a per-stream mode, the host's event wait rejected under reading A (the event's
// recording stream is capturing at the wait - the log's order, and the one that reproduces the crash) or reading B
// (the event's last record was enqueued inside a capture; the report's open question 2) - replaying the exact
// operation sequence commit_deferred issues, old and new.  It pins the ordering, not the runtime calls: the real
// event/stream behaviour is the manager's card test (REPORT-ckpt-commit-event.md).  CPU, no device, no threads.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "commit_watch_test: FAIL: %s\n", label); std::exit(1); }
}

constexpr int64_t kCommit = 10;   // a commit graph's duration, ticks

enum { OpGraph = 0, OpRecord = 1, OpWait = 2 };

struct Op {
    int kind = OpGraph;
    int64_t ticks = 0;
    int ev = -1;                          // record: the event recorded;  wait: the event waited on
    int stream = -1;                      // record: the stream the event is recorded on
    int rec_stream = -1, rec_op = -1;     // wait: the record it snapshotted when it was queued (cudaStreamWaitEvent)
    int64_t start = -1, end = -1;
};

struct Event {
    int stream = -1;                      // the stream of its last record
    int rec_stream = -1, rec_op = -1;     // that record's op
    bool captured = false;                // the last record was enqueued inside a capture (reading B's trigger)
    int64_t fires = -1;                   // the tick the last record completes
};

struct Device {
    std::vector<std::vector<Op>> streams;
    std::vector<bool> capturing;
    std::vector<bool> poisoned;   // a rejected wait ended the capture that was open on the stream (the crash)
    std::vector<Event> events;
    int cs = 0;                   // the verifier's window/commit stream: every capture of the scenario is on it
    int watch = 0;                // the fix's watch stream: no capture ever claims it

    int new_stream() {
        streams.emplace_back();
        capturing.push_back(false);
        poisoned.push_back(false);
        return (int) streams.size() - 1;
    }
    int new_event() {
        events.push_back(Event());
        return (int) events.size() - 1;
    }
    void launch(int s, int64_t ticks) { streams[s].push_back(Op{OpGraph, ticks}); }
    void record(int ev, int s) {
        // the serving thread's captures are begin/end pairs closed before the record: none is open here
        check(!capturing[s], "a record happens outside a capture");
        Event& e = events[ev];
        e.stream = s;
        e.captured = capturing[s];
        streams[s].push_back(Op{OpRecord, 0, ev, s});
        e.rec_stream = s;
        e.rec_op = (int) streams[s].size() - 1;
        e.fires = -1;
    }
    void wait(int s, int ev) {   // cudaStreamWaitEvent: the event's last record as of this call, stream-ordered
        const Event& e = events[ev];
        streams[s].push_back(Op{OpWait, 0, ev, -1, e.rec_stream, e.rec_op});
    }
    void begin_capture(int s) { capturing[s] = true; }
    void end_capture(int s) { capturing[s] = false; }
    // a launch inside the open capture (the serve loop's next kernel): a rejected wait ended that capture
    bool launch_in_capture(int s) { return !poisoned[s]; }
    // Run every stream to its end.  An op starts when its stream reached it and, for a wait, when the record it
    // snapshotted completes - a later re-record of the event cannot move an earlier wait.  Fixed point: a wait
    // unblocks only once the stream holding its record drained that far.
    void drain() {
        for (;;) {
            bool moved = false;
            for (size_t s = 0; s < streams.size(); ++s) {
                std::vector<Op>& q = streams[s];
                for (size_t i = 0; i < q.size(); ++i) {
                    Op& op = q[i];
                    if (op.end >= 0) continue;
                    const int64_t after = (i == 0) ? 0 : q[i - 1].end;
                    if (after < 0) break;   // the stream's head has not completed
                    int64_t start = after;
                    if (op.kind == OpWait) {
                        if (op.rec_op < 0 || streams[op.rec_stream][op.rec_op].end < 0) break;
                        start = std::max(start, streams[op.rec_stream][op.rec_op].end);
                    }
                    op.start = start;
                    op.end = start + op.ticks;
                    if (op.kind == OpRecord) events[op.ev].fires = op.end;
                    moved = true;
                }
            }
            if (!moved) break;
        }
    }
    // The host's cudaEventSynchronize of an event: 0 ok; 1 rejected under reading A (the event's recording stream
    // is capturing at the wait - the 1.3.7 crash's rejection, and the one that poisons the open capture); 2
    // rejected under reading B (the event's last record was enqueued inside a capture).
    int sync(int ev, int reading) {
        const Event& e = events[ev];
        if (reading == 1 && e.stream >= 0 && capturing[e.stream]) {
            poisoned[e.stream] = true;
            return 1;
        }
        if (reading == 2 && e.captured) return 2;
        return 0;
    }
};

// The pre-fix shape: the dcommit event is recorded on cs_ itself.  The admission's wait meets the window capture
// the serve thread opened on cs_: reading A rejects it and the capture dies with the wait - the crash's two log
// lines, one race.
void crash_reading_a() {
    Device d;
    d.cs = d.new_stream();
    d.new_stream();   // (the fix's watch stream: untouched by the old shape)
    const int ev = d.new_event();
    d.launch(d.cs, kCommit);   // the commit graph, on cs_
    d.record(ev, d.cs);        // the dcommit event, on cs_ itself
    check(d.events[ev].stream == d.cs, "the old shape records the dcommit event on cs_");
    d.begin_capture(d.cs);     // the serve thread opens the other slot's window capture on cs_
    check(d.sync(ev, 1) == 1, "reading A: the wait of an event whose stream is capturing is rejected");
    check(!d.launch_in_capture(d.cs), "the rejected wait poisoned the open capture: the next launch inside it fails");
    d.end_capture(d.cs);
    d.drain();
    check(d.events[ev].fires == kCommit, "the old shape's event fired at the commit's end");
}

// Reading B (the report's open question 2): the old shape's record was enqueued outside the capture, so B alone
// would have allowed the wait.  Reading A is ROCm's rule (clr rocm-6.2 .. rocm-7.1 hipEventSynchronize/hipEventQuery:
// the event's last-record stream capturing -> hipErrorCapturedEvent + that capture invalidated); reading B is CUDA's
// (and clr develop's, which added IsEventCaptured) - why the T4/P40 hosts never crash.  Recorded here so the fix's legality under both readings is pinned against the question.
void crash_reading_b_note() {
    Device d;
    d.cs = d.new_stream();
    d.new_stream();
    const int ev = d.new_event();
    d.launch(d.cs, kCommit);
    d.record(ev, d.cs);
    d.begin_capture(d.cs);
    check(d.sync(ev, 2) == 0, "reading B alone: the old shape's wait would have been allowed");
    check(d.launch_in_capture(d.cs), "and the capture would have survived it");
    d.end_capture(d.cs);
}

// The fix: the same interleaving, the event on the watch stream.  Both readings allow the wait, the capture
// survives, and the event still fires exactly at the commit's end - same completion order, same bytes.
void fix_shape() {
    Device d;
    d.cs = d.new_stream();
    d.watch = d.new_stream();
    const int wev = d.new_event();
    const int ev = d.new_event();
    d.launch(d.cs, kCommit);    // the commit graph, on cs_
    d.record(wev, d.cs);        // the commit's end on cs_ - outside any capture (record's check)
    d.wait(d.watch, wev);       // the watch stream waits it, stream-ordered (no host wait)
    d.record(ev, d.watch);      // the dcommit event, on the watch stream, behind the wait
    check(d.events[ev].stream == d.watch, "the fix records the dcommit event on the watch stream");
    check(!d.capturing[d.watch], "no capture ever claims the watch stream");
    d.begin_capture(d.cs);      // the serve thread opens the window capture on cs_
    check(d.sync(ev, 1) == 0, "reading A: the wait is legal - the recording stream never captures");
    check(d.sync(ev, 2) == 0, "reading B: the wait is legal - no record of the event happened inside a capture");
    check(d.launch_in_capture(d.cs), "the capture survives the admission's wait");
    d.end_capture(d.cs);
    d.drain();
    check(d.events[ev].fires == kCommit, "the dcommit event fires exactly at the commit's end");
}

// Two deferred commits (two slot groups) beside one another: the intermediate event is re-recorded per commit, and
// each group's dcommit event still fires at its own commit's end - the wait snapshots the record it was queued
// behind, so a later re-record cannot move an earlier event.
void two_commits() {
    Device d;
    d.cs = d.new_stream();
    d.watch = d.new_stream();
    const int wev = d.new_event();
    const int ev0 = d.new_event(), ev1 = d.new_event();
    d.launch(d.cs, kCommit);    // group 0's commit graph
    d.record(wev, d.cs);
    d.wait(d.watch, wev);
    d.record(ev0, d.watch);
    d.launch(d.cs, kCommit);    // group 1's commit graph, behind group 0's on cs_
    d.record(wev, d.cs);        // the intermediate event re-recorded
    d.wait(d.watch, wev);
    d.record(ev1, d.watch);
    d.drain();
    check(d.events[ev0].fires == kCommit, "the first group's event fires at its commit's end");
    check(d.events[ev1].fires == 2 * kCommit, "the second group's event fires at its commit's end");
    check(d.events[ev0].fires < d.events[ev1].fires, "the completion order follows the commits' order");
}

// The fallback (the watch stream could not be made): the commit is waited out on the host (cudaStreamSynchronize of
// cs_, on the serving thread, outside any capture) and the dcommit event is NOT recorded on cs_ and not live.  An
// admission's wait of it - never recorded, or last recorded on the watch stream by an earlier commit - stays legal
// while a capture is open on cs_: the fallback never brings the crash's shape back.
void fallback() {
    for (int earlier = 0; earlier < 2; ++earlier) {
        Device d;
        d.cs = d.new_stream();
        d.watch = d.new_stream();
        const int wev = d.new_event();
        const int ev = d.new_event();
        if (earlier) {   // an earlier commit went the watch way
            d.launch(d.cs, kCommit);
            d.record(wev, d.cs);
            d.wait(d.watch, wev);
            d.record(ev, d.watch);
        }
        d.launch(d.cs, kCommit);   // this commit: no watch path, so no record at all
        d.drain();                 // the host waits cs_ out
        check(d.streams[d.cs].back().end == (earlier ? 2 : 1) * kCommit, "the fallback waited the commit out");
        check(d.events[ev].stream != d.cs, "the fallback never records the dcommit event on cs_");
        d.begin_capture(d.cs);
        check(d.sync(ev, 1) == 0 && d.sync(ev, 2) == 0, "the admission's wait stays legal under the fallback");
        check(d.launch_in_capture(d.cs), "and the capture survives it");
        d.end_capture(d.cs);
    }
}

}  // namespace

int main() {
    crash_reading_a();
    crash_reading_b_note();
    fix_shape();
    two_commits();
    fallback();
    std::printf("commit_watch_test: OK (%d checks)\n", checks);
    return 0;
}