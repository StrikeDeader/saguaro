// models/glimmer/glm_graphs.hpp - the Glimmer decode step's graph route (PLAN-gl-speed-graphs.md, the
// speed track's technique 1): pure decisions - no CUDA, no env, no device - so the CPU test that pins
// them (models/glimmer/tests/glm_graphs_test.cpp) and the model's graph path (glm_model.cpp's do_decode)
// are the same functions.  The shape of the lane is glm_mmvq.hpp's (the mmvq route's pure decision half):
// the switch is read in the model, the decisions live here, and the card A/B compares the two arms.
//
// The technique.  ref/UPSTREAM-glimmer.md's technique 1: today's decode walk issues every op as its own
// launch on a null stream, and the CUDA / HIP backend turns a null stream into a cudaDeviceSynchronize
// after every entry (src/kernels/cuda/glimmer_linear.cu:66-72's sync, models/glimmer/kernels/glm_attn.cu:52-57)
// - ~1,190 sync'd launches per decode step (the count at UPSTREAM-glimmer.md:63-71), the per-launch round
// trip paid ~1,190 times per token.  Upstream's answer (ggml/src/ggml-cuda/ggml-cuda.cu:4420-4477) captures
// the step's graph once per shape and replays it with one launch; this tree's own answer is QFN's: capture
// per shape, replay, and re-capture when the baked facts move (engines/qfn/src/core/mtp.cpp:1586-1604's
// finish_capture - begin / end / instantiate / upload - and engines/qfn/src/program/generate.cpp:9498-9522's
// graphs_stale: "the captured graphs bake the host bases; ... they are stale - refuse to replay them").
// Glimmer's walk takes the same shape, over its tp-stages layout (glm_place.hpp): the step's device work
// is split into SEGMENTS at the points the host must drive - the TP groups' two all-reduces a layer
// (GlmTpComm's push / complete: legacy-stream copies, a stream sync, a bounded flag poll - glm_tp_comm.hpp),
// a stage boundary's hand-off (GlmHandoff's push / complete - glm_handoff.hpp), embd_norm's host embedding
// read (the library's by-design host read, glimmer_linear.hpp:185-192) and the drafter's own work - and
// every run between two of those is one graph per (member, segment, shape key).  A single-member,
// single-stage placement's whole step (walk + head) is ONE graph, the plan's "the whole decode step as one
// graph per (batch rows, stage) shape".
//
// What stays graph-stable (the reference's port note, UPSTREAM-glimmer.md:118-122): the views memcpy
// (glm_attn.cu:512-514) and the append plan's H2D read PINNED staging the host re-fills every step
// (glm_store.hpp's glm_ring_plan / glm_global_plan / glm_ring_views / glm_global_views - the same inline
// resolution the entries run), the positions are already pinned (glm_model.cpp's Work::pos), and the
// split count - the one per-step host pick that shapes a launch (glimmer_splitk.hpp:37-41, "the order is
// the contract": the chunk ranges and the merge's add order both read it) - rides in the shape key, so a
// graph only replays at the split count it was captured with (the device-side pick that would drop the
// re-capture cadence is a follow-up; see REPORT-gl-speed-graphs.md).
//
// The switch.  SAGUARO_GLM_GRAPHS (read in glm_model.cpp under models/ - outside both env tools' scan
// trees, tools/gen_env_switch_table.py's TREES and tools/check_env_ban.py's C++ half being src/ +
// engines/, so there is nothing to register in serve/env_switches.py / config/env_reads_allow.txt;
// check_env_ban and gen_env_switch_table --check are both rc 0 with the read present, the same profile
// as the nemochonk model's direct env reads - a model reading its own knob; REPORT-gl-speed-graphs.md's
// "Where the read lives"): 0 keeps the direct walk (the arm the A/B compares against); 1, the default, takes
// graphs where the card allows them; 2 forces graphs even pre-Volta (the P40
// experiment - ref/UPSTREAM-glimmer.md:477-480's open question 2: whether Pascal graph replay measures
// worse than the async-stream-only arm is a card question).  The pre-Volta arm is the reference's own
// split: upstream refuses graphs below Volta (ggml-cuda.cu:4404-4417) "so on the P40 the win is the
// async-stream half only" - SAGUARO_GLM_GRAPHS=1 on a pre-Volta card runs the walk on per-card streams
// with no capture (the per-entry device syncs gone, the launches still one per op); the HIP build
// takes the same arm (measured faster than capture on an RX 9070 XT), 2 captures there too.
//
// The refusals.  A CPU-slice placement (glm_place.hpp:94-97) keeps the direct walk: its FFN runs a host
// round trip inside the step (glm_model.cpp's ffn_with_cpu - d2h, the host's rows, h2d, the join), which
// a captured graph cannot carry; QFN's answer for the same shape is its session's host loop around the
// captured pre / post graphs (engines/qfn/src/core/session.cpp's session_capture) - a follow-up, not
// this lane.  A capture that the card refuses falls back to the direct walk for the step (QFN's
// graphs_stale's company-not-an-engine-end rule, generate.cpp:9500-9505), logged.
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

namespace saguaro::model::glimmer::graphs {

/// The route's answer for one model binding (glm_graph_mode's inputs are the facts glm_model.cpp reads:
/// the switch's value, the backend, the placement's CPU slice, the card class).
enum GraphMode : int {
    kGraphsOff = 0,     ///< today's walk: null streams, every entry device-syncs (the A/B's old arm)
    kGraphsStreams = 1, ///< per-card streams, no capture: the async-stream half (pre-Volta, switch 1)
    kGraphsCapture = 2, ///< the segments captured and replayed (the plan's technique)
};

/// The switch's value: 0 keeps the direct walk; 1 (or a null env) graphs where the card allows; 2 forces
/// graphs even pre-Volta; 3 the streams alone (tests: the stages launched, not prepared).  Only these turn the route on - an unknown value keeps the direct walk
/// (the dark-launch rule: a typo must not change a serving path's behaviour).
inline int graph_switch_value(const char* env) {
    if (env == nullptr) return 1;
    if (env[0] == '1' && (env[1] == '\0')) return 1;
    if (env[0] == '2' && (env[1] == '\0')) return 2;
    if (env[0] == '3' && (env[1] == '\0')) return 3;
    return 0;
}

/// The route's answer.  `sw` is graph_switch_value's; `device_backend` the backend's (glm_mem.hpp's);
/// `cpu_slice` the placement's (a CPU-slice step cannot be captured - the header note); `graphs_native`
/// the backend's graphs are native (the HIP build: no pre-Volta class to guard); `min_cc` the smallest
/// member card's compute capability (major * 10 + minor; 0 where the backend has no such notion).
inline GraphMode graph_mode(int sw, bool device_backend, bool cpu_slice, bool graphs_native, int min_cc) {
    if (sw == 0 || !device_backend || cpu_slice) return kGraphsOff;
    if (sw == 3) return kGraphsStreams;
    if (graphs_native || min_cc >= 70 || sw == 2) return kGraphsCapture;
    return kGraphsStreams;
}

/// One segment of the step's device work (the header note's split).  `kind` picks what the runner records
/// or launches; `stage` the stage index; `layer` the layer a TP segment covers (-1 elsewhere).
enum SegKind : int {
    kSegWhole = 0,       ///< the whole step - walk + head - one member (one stage, tp 1, no CPU slice)
    kSegStage = 1,       ///< one tp-1 stage's layers, its boundary staging included (a multi-stage placement)
    kSegTpAttn = 2,      ///< a TP stage's layer: the taps' copy, the projections, the attention step, o_proj
    kSegTpFfn = 3,       ///< a TP stage's layer: the first sandwich + the card's FFN rows
    kSegTpSandwich = 4,  ///< a TP stage's layer: the closing sandwich (the next layer's pre-norm)
    kSegHead = 5,        ///< the head over the last stage's members (a multi-segment placement's last one)
};

struct SegSpec {
    int kind = kSegWhole;
    int stage = 0;
    int64_t layer = -1;
};

/// The step's segment plan for a placement: `n_stages` stages, `stage_tp[si]` each stage's TP width,
/// `stage_layers[si]` each stage's layer count.  Empty: the CPU slice refuses the route (graph_mode
/// already answered kGraphsOff - an empty plan here is the same refusal stated once).  One stage of
/// tp 1: the whole step as one segment.  Else: one segment per tp-1 stage, three per layer of each TP
/// stage (the taps + projections + attention, the sandwich + FFN, the closing sandwich - `layer` the
/// stage-relative index), and the head last.
inline std::vector<SegSpec> segment_plan(int n_stages, const int* stage_tp, const int64_t* stage_layers,
                                         bool cpu_slice) {
    std::vector<SegSpec> out;
    if (cpu_slice || n_stages < 1 || stage_tp == nullptr || stage_layers == nullptr) return out;
    bool all_tp1 = true;
    for (int i = 0; i < n_stages; ++i)
        if (stage_tp[i] != 1) all_tp1 = false;
    if (all_tp1 && n_stages == 1) {
        out.push_back(SegSpec{kSegWhole, 0, -1});
        return out;
    }
    for (int si = 0; si < n_stages; ++si) {
        if (stage_tp[si] == 1) {
            out.push_back(SegSpec{kSegStage, si, -1});
            continue;
        }
        for (int64_t l = 0; l < stage_layers[si]; ++l) {
            out.push_back(SegSpec{kSegTpAttn, si, l});
            out.push_back(SegSpec{kSegTpFfn, si, l});
            out.push_back(SegSpec{kSegTpSandwich, si, l});
        }
    }
    out.push_back(SegSpec{kSegHead, n_stages - 1, -1});
    return out;
}

/// The host protocol a segment's replay is followed by (the runner's wiring, pure - glm_model.cpp's replay
/// loop and the test take this one function): the TP stage's two all-reduces (kSegTpAttn -> B_Y, kSegTpFfn
/// -> B_DOWN, the walk's :1095/:1105) and a stage boundary's hand-off.  The boundary is carried by
/// kSegStage AND by a TP stage's LAST kSegTpSandwich - its seg_handoff_out stages the payload into the
/// source's B_HAND, and the push / complete is this event.  Without the TP-stage trigger a TP source
/// stage's payload is staged on the source card and consumed by the next stage, but never pushed: the
/// destination runs on a stale B_HAND and greedy output diverges from the walk (REVIEW-RESULT's F1, the
/// TP2 x 2 layout the card A/B's parity arm runs).  `stage_layers` is the segment's own stage's layer
/// count (the plan's fact for seg.stage); a segment whose kind carries no protocol answers kProtoNone.
enum HostProto : int {
    kProtoNone = 0,          ///< nothing on the host follows the segment
    kProtoAllReduceY = 1,    ///< the TP group's all-reduce of B_Y (after the attention segment)
    kProtoAllReduceDown = 2, ///< the TP group's all-reduce of B_DOWN (after the FFN segment)
    kProtoHandoff = 3,       ///< the stage hand-off's push / complete (after a boundary-carrying segment)
};

inline HostProto seg_protocol(const SegSpec& seg, int n_stages, int64_t stage_layers) {
    switch (seg.kind) {
        case kSegTpAttn:
            return kProtoAllReduceY;
        case kSegTpFfn:
            return kProtoAllReduceDown;
        case kSegStage:
            return seg.stage + 1 < n_stages ? kProtoHandoff : kProtoNone;
        case kSegTpSandwich:
            // the boundary rides the stage's last layer's closing sandwich (its seg_handoff_out), and
            // only when another stage follows (the last stage has no hand-off)
            return (seg.layer + 1 == stage_layers && seg.stage + 1 < n_stages) ? kProtoHandoff : kProtoNone;
        default:
            return kProtoNone;   // kSegWhole (the head is inside) / kSegHead (the tail launches it)
    }
}

/// The plan's whole protocol sequence, in plan order - the host points the runner's replay loop drives,
/// pinned per plan family by the test (REVIEW-RESULT's F1 / N5: the runner's protocol wiring made a
/// CPU-visible shape).  `stage_layers[si]` each stage's layer count (the segment_plan's input).
inline std::vector<HostProto> plan_protocols(const std::vector<SegSpec>& segs, int n_stages,
                                             const int64_t* stage_layers) {
    std::vector<HostProto> out;
    out.reserve(segs.size());
    for (const SegSpec& s : segs)
        out.push_back(seg_protocol(s, n_stages, stage_layers != nullptr ? stage_layers[s.stage] : 0));
    return out;
}

/// One captured graph's baked facts (QFN's host_epoch's shape, generate.cpp:9498-9509: the captured graph
/// bakes the buffers' bases, the split counts and the step's shape; when any moves the graph is stale and
/// is re-captured, never replayed).  `splits` is the segment's layers' split-count vector (the policy's
/// answer per layer, glimmer_splitk.hpp) - compared exactly, never hashed: a collision would replay a
/// graph at the wrong split count, and the split count is the bits (the policy header's "the order is
/// the contract").
struct GraphKey {
    int64_t m = -1;              ///< the step's cells (rows x width)
    const int64_t* splits = nullptr;
    int n_splits = 0;            ///< the segment's layers' split counts (0: the segment has none)
    uint64_t gen = 0;            ///< the workspace generation (bumped when a buffer re-bases)
    const void* logits = nullptr; ///< the logits window's base the head writes (null: the segment has none)
};

inline bool graph_key_match(const GraphKey& a, const GraphKey& b) {
    if (a.m != b.m || a.gen != b.gen || a.logits != b.logits || a.n_splits != b.n_splits) return false;
    if (a.n_splits == 0) return true;
    if (a.splits == nullptr || b.splits == nullptr) return a.splits == b.splits;
    return std::memcmp(a.splits, b.splits, (size_t) a.n_splits * sizeof(int64_t)) == 0;
}

/// The residual buffer's state at each segment's entry, per member (the model's B_X / B_X2 as 0 / 1):
/// the walk's bookkeeping simulated over the plan - 0 at a step's start (which is also a hand-off's
/// landing state: a stage's first segment starts at B_X, the hand-off's destination reset), flipping at
/// every closing sandwich (the model's sandwich2, which the TP plan carries as its own segment).  The
/// capture pass sets the state before each segment's body, so a segment captured alone still reads the
/// residual buffer the walk would have it read (the taps' copy reads it; the first sandwich adds to
/// it).  `member_stage[mi]` is the member's stage; a segment's members are its stage's (the head: the
/// last stage's - the plan's seg.stage), so membership is `member_stage[mi] == seg.stage`.
inline std::vector<std::vector<int>> segment_entry_xin(const std::vector<SegSpec>& segs,
                                                       const std::vector<int>& member_stage) {
    std::vector<std::vector<int>> out(member_stage.size());
    for (size_t mi = 0; mi < member_stage.size(); ++mi) out[mi].assign(segs.size(), 0);
    for (size_t mi = 0; mi < member_stage.size(); ++mi) {
        int xin = 0;
        for (size_t i = 0; i < segs.size(); ++i) {
            if (member_stage[mi] != segs[i].stage) continue;
            out[mi][i] = xin;
            if (segs[i].kind == kSegTpSandwich) xin ^= 1;   // the closing sandwich flips it
        }
    }
    return out;
}

}  // namespace saguaro::model::glimmer::graphs