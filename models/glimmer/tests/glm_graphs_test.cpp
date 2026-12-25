// The Glimmer decode step's graph route's decision (PLAN-gl-speed-graphs.md, the CPU-testable half): the
// pure functions models/glimmer/glm_model.cpp's graph path takes - glm_graphs.hpp's graph_switch_value()
// / graph_mode() / segment_plan() / seg_protocol() / plan_protocols() / graph_key_match() /
// segment_entry_xin() - pinned here with no card and no device.  The device half of the route (the
// captured graphs' own replay on a card) is the manager's card A/B, REPORT-gl-speed-graphs.md's; the
// lane's shape is glm_mmvq_route_test's (the decision pinned on CPU, the kernels on a card).
//
// What is pinned, and why it is the whole decision:
//   * the switch - SAGUARO_GLM_GRAPHS: 0 keeps the direct walk, unset takes the route (the A/B's byte-identical arm);
//     only an exact "1" / "2" turns the route on (a typo must not change a serving path's behaviour);
//   * the mode - graphs where the card allows (Volta+ on CUDA, any card on the HIP build whose graphs are
//     native), the async-stream half pre-Volta (upstream refuses graphs below Volta, ggml-cuda.cu:4404-
//     4417; the reference's P40 split), "2" forcing graphs even pre-Volta (the P40 experiment), and the
//     refusals - no device backend, a CPU-slice placement;
//   * the segment plan - one stage of tp 1: the whole step as one segment (the plan's phrase); else one
//     segment per tp-1 stage, three per layer of each TP stage, the head last; the CPU slice empty;
//   * the protocol sequence - the host points the runner's replay loop drives (the runner and the test
//     take the same seg_protocol): the TP stage's two all-reduces a layer, and the stage boundary's
//     hand-off - carried by kSegStage AND by a TP stage's LAST kSegTpSandwich (REVIEW-RESULT's F1:
//     without the TP trigger a TP source stage's payload is staged and consumed but never pushed, and
//     the next stage reads a stale B_HAND - the plan's byte-identical bar fails on the TP2 x 2 layouts);
//   * the key - the step's cells, the segment's split counts (compared exactly, never hashed: the split
//     count is the bits), the workspace generation and the logits window all in the match;
//   * the entry-state simulation - the residual buffer's state (B_X / B_X2) at each segment's entry:
//     0 at a step's start, flipping at every closing sandwich, so a segment captured alone reads the
//     buffer the walk would have it read.
//
// No fixtures, no device: this runs wherever the library does (the CPU ctest's glimmer label includes it).
#include "glimmer/glm_graphs.hpp"

#include <cstdio>
#include <cstdint>
#include <vector>

using namespace saguaro::model::glimmer::graphs;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        ++g_checks;                                                   \
        if (!(c)) {                                                   \
            ++g_fail;                                                 \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                                \
        }                                                              \
    } while (0)

// ---- 1. the switch: only an exact "1" / "2" turns the route on
static void test_switch() {
    CHECK(graph_switch_value(nullptr) == 1, "unset takes the route");
    CHECK(graph_switch_value("") == 0, "empty keeps the direct walk");
    CHECK(graph_switch_value("0") == 0, "0 keeps the direct walk");
    CHECK(graph_switch_value("1") == 1, "1 takes the route");
    CHECK(graph_switch_value("2") == 2, "2 forces graphs even pre-Volta");
    // a typo must not change a serving path's behaviour (the dark-launch rule)
    CHECK(graph_switch_value("x") == 0, "an unknown value keeps the direct walk");
    CHECK(graph_switch_value("01") == 0, "01 is not 1");
    CHECK(graph_switch_value("11") == 0, "11 is not 1");
    CHECK(graph_switch_value("1 ") == 0, "a trailing space is not 1");
    CHECK(graph_switch_value("3") == 3, "3 launches the stages unprepared");
    CHECK(graph_switch_value("4") == 0, "4 is not a route value");
    CHECK(graph_mode(3, true, false, false, 75) == kGraphsStreams, "3 takes the streams where graphs would go");
}

// ---- 2. the mode: the card class, the backend, the placement
static void test_mode() {
    // the switch off: the direct walk, whatever the facts
    CHECK(graph_mode(0, true, false, false, 75) == kGraphsOff, "the switch off is the direct walk");
    // no device backend (the CPU): never the route
    CHECK(graph_mode(1, false, false, false, 75) == kGraphsOff, "the CPU backend is never the route");
    CHECK(graph_mode(2, false, false, true, 0) == kGraphsOff, "even a forced route refuses the CPU backend");
    // a CPU-slice placement refuses (the step's host round trip cannot be captured)
    CHECK(graph_mode(1, true, true, false, 75) == kGraphsOff, "the CPU slice refuses the route");
    CHECK(graph_mode(2, true, true, true, 75) == kGraphsOff, "even a forced route refuses the CPU slice");
    // a native backend captures at any arch, switch 1
    CHECK(graph_mode(1, true, false, true, 0) == kGraphsCapture, "a native backend captures");
    CHECK(graph_mode(1, true, false, true, 61) == kGraphsCapture, "native beats the Volta guard");
    // CUDA: Volta+ captures, pre-Volta takes the async-stream half (the reference's P40 split)
    CHECK(graph_mode(1, true, false, false, 75) == kGraphsCapture, "sm_75 captures");
    CHECK(graph_mode(1, true, false, false, 70) == kGraphsCapture, "sm_70 (Volta) captures");
    CHECK(graph_mode(1, true, false, false, 86) == kGraphsCapture, "sm_86 captures");
    CHECK(graph_mode(1, true, false, false, 61) == kGraphsStreams, "sm_61 (Pascal) takes the streams half");
    CHECK(graph_mode(1, true, false, false, 60) == kGraphsStreams, "sm_60 takes the streams half");
    CHECK(graph_mode(1, true, false, false, 0) == kGraphsStreams, "an unknown card takes the streams half");
    // the streams alone, on any card
    CHECK(graph_mode(3, true, false, true, 0) == kGraphsStreams, "3 takes the streams on HIP");
    CHECK(graph_mode(3, true, false, false, 75) == kGraphsStreams, "3 takes the streams on sm_75");
    CHECK(graph_mode(3, true, true, true, 0) == kGraphsOff, "the CPU slice refuses 3 too");
    // the forced route: graphs even pre-Volta (the P40 experiment)
    CHECK(graph_mode(2, true, false, false, 61) == kGraphsCapture, "2 forces graphs on Pascal");
    CHECK(graph_mode(2, true, false, false, 0) == kGraphsCapture, "2 forces graphs off a known card");
}

// ---- 3. the segment plan
static void test_segment_plan() {
    // the refusals and the degenerate shapes
    const int tp1[] = {1};
    const int64_t one[] = {52};
    CHECK(segment_plan(1, tp1, one, true).empty(), "the CPU slice's plan is empty");
    CHECK(segment_plan(0, tp1, one, false).empty(), "no stages: no plan");
    CHECK(segment_plan(1, nullptr, one, false).empty(), "no tp facts: no plan");
    CHECK(segment_plan(1, tp1, nullptr, false).empty(), "no layer facts: no plan");
    // one stage of tp 1: the whole step as one segment (the plan's "the whole decode step as one graph")
    {
        const std::vector<SegSpec> p = segment_plan(1, tp1, one, false);
        CHECK(p.size() == 1, "one tp-1 stage is one segment");
        CHECK(p[0].kind == kSegWhole && p[0].stage == 0 && p[0].layer == -1, "the one segment is the whole step");
    }
    // one TP stage of 3 layers: three per layer, the head last (the head on the same stage)
    {
        const int tp2[] = {2};
        const int64_t l3[] = {3};
        const std::vector<SegSpec> p = segment_plan(1, tp2, l3, false);
        CHECK(p.size() == 10, "a TP stage: 3 per layer + the head");
        const int expect_kind[9] = {kSegTpAttn, kSegTpFfn, kSegTpSandwich, kSegTpAttn, kSegTpFfn,
                                    kSegTpSandwich, kSegTpAttn, kSegTpFfn, kSegTpSandwich};
        for (int i = 0; i < 9; ++i) {
            CHECK(p[(size_t) i].kind == expect_kind[i], "segment %d's kind", i);
            CHECK(p[(size_t) i].stage == 0, "segment %d's stage", i);
            CHECK(p[(size_t) i].layer == i / 3, "segment %d's layer", i);
        }
        CHECK(p[9].kind == kSegHead && p[9].stage == 0, "the head is last, on the last stage");
    }
    // two tp-1 stages (the layer split): one segment per stage + the head on the last
    {
        const int tp12[] = {1, 1};
        const int64_t l[2] = {26, 26};
        const std::vector<SegSpec> p = segment_plan(2, tp12, l, false);
        CHECK(p.size() == 3, "two tp-1 stages: two stage segments + the head");
        CHECK(p[0].kind == kSegStage && p[0].stage == 0, "the first stage's segment");
        CHECK(p[1].kind == kSegStage && p[1].stage == 1, "the second stage's segment");
        CHECK(p[2].kind == kSegHead && p[2].stage == 1, "the head on the last stage");
    }
    // a mixed placement (the tp-stages layout's shape): the tp-1 stage whole, the TP stage per layer
    {
        const int mix[] = {1, 2};
        const int64_t l[2] = {13, 13};
        const std::vector<SegSpec> p = segment_plan(2, mix, l, false);
        CHECK(p.size() == 1 + 3 * 13 + 1, "a mixed placement: stage + TP per layer + head");
        CHECK(p[0].kind == kSegStage && p[0].stage == 0, "the tp-1 stage is one segment");
        CHECK(p[1].kind == kSegTpAttn && p[1].stage == 1 && p[1].layer == 0, "the TP stage starts per layer");
        CHECK(p[p.size() - 1].kind == kSegHead && p[p.size() - 1].stage == 1, "the head on the last stage");
    }
}

// ---- 4. the key: every baked fact in the match, the split counts compared exactly
static void test_key() {
    const int64_t s1[2] = {1, 2};
    const int64_t s2[2] = {1, 2};
    const int64_t s3[2] = {1, 3};
    GraphKey base;
    base.m = 4;
    base.splits = s1;
    base.n_splits = 2;
    base.gen = 7;
    base.logits = (const void*) 0x1000;
    GraphKey same = base;
    CHECK(graph_key_match(base, same), "an identical key matches");
    same.m = 5;
    CHECK(!graph_key_match(base, same), "a different m does not match");
    same = base;
    same.gen = 8;
    CHECK(!graph_key_match(base, same), "a bumped generation does not match");
    same = base;
    same.logits = (const void*) 0x2000;
    CHECK(!graph_key_match(base, same), "a moved logits window does not match");
    same = base;
    same.splits = s3;
    CHECK(!graph_key_match(base, same), "a changed split count does not match");
    same = base;
    same.splits = s2;
    CHECK(graph_key_match(base, same), "equal split contents match even from another array");
    // the count is in the match even when the contents would compare equal
    same = base;
    same.n_splits = 1;
    CHECK(!graph_key_match(base, same), "a shorter split vector does not match");
    // the segments with no split counts (the FFN / sandwich / head): the rest still decides
    GraphKey noS1;
    noS1.m = 2;
    noS1.gen = 1;
    noS1.logits = nullptr;
    GraphKey noS2 = noS1;
    CHECK(graph_key_match(noS1, noS2), "two split-less keys with equal facts match");
    noS2.m = 3;
    CHECK(!graph_key_match(noS1, noS2), "the m still decides a split-less key");
    // a null splits pointer with a zero count is the empty vector
    GraphKey nullS = noS1;
    nullS.splits = nullptr;
    nullS.n_splits = 0;
    CHECK(graph_key_match(noS1, nullS), "a null splits pointer with count 0 is the empty vector");
}

// ---- 5. the entry-state simulation: the residual buffer's state at each segment's entry
static void test_entry_xin() {
    // the whole step: one member, one segment, entry B_X
    {
        const int tp1[] = {1};
        const int64_t one[] = {52};
        const std::vector<SegSpec> p = segment_plan(1, tp1, one, false);
        const std::vector<int> ms = {0};
        const std::vector<std::vector<int>> x = segment_entry_xin(p, ms);
        CHECK(x.size() == 1 && x[0].size() == 1 && x[0][0] == 0, "the whole step starts at B_X");
    }
    // a TP stage of 3 layers, 2 members: the closing sandwich flips per layer; the head reads the last
    {
        const int tp2[] = {2};
        const int64_t l3[] = {3};
        const std::vector<SegSpec> p = segment_plan(1, tp2, l3, false);
        const std::vector<int> ms = {0, 0};   // both members of the one stage
        const std::vector<std::vector<int>> x = segment_entry_xin(p, ms);
        const int expect[10] = {0, 0, 0, 1, 1, 1, 0, 0, 0, 1};
        for (size_t mi = 0; mi < 2; ++mi) {
            CHECK(x[mi].size() == 10, "member %zu: one entry per segment", mi);
            for (int i = 0; i < 10; ++i)
                CHECK(x[mi][(size_t) i] == expect[i], "member %zu segment %d's entry state", mi, i);
        }
    }
    // two tp-1 stages: each stage's segment starts at B_X (the hand-off's landing state)
    {
        const int tp12[] = {1, 1};
        const int64_t l[2] = {4, 4};
        const std::vector<SegSpec> p = segment_plan(2, tp12, l, false);
        const std::vector<int> ms = {0, 1};   // one member per stage
        const std::vector<std::vector<int>> x = segment_entry_xin(p, ms);
        // member 0 (stage 0): the stage-0 segment; member 1 (stage 1): its segment + the head
        CHECK(x[0][0] == 0, "stage 0's segment starts at B_X");
        CHECK(x[1][1] == 0, "stage 1's segment starts at B_X (the hand-off's landing)");
        CHECK(x[1][2] == 0, "the head's entry is recorded (it reads the residual, not the plan)");
        // a member never sees another stage's segments
        CHECK(x[0][1] == 0 && x[0][2] == 0, "a member's other-stage entries are unset (0)");
    }
    // the TP plan's flips never leak across a stage boundary: stage 1's first segment starts at B_X
    // even after an odd number of sandwiches in stage 0
    {
        const int tp22[] = {2, 2};
        const int64_t l[2] = {3, 3};
        const std::vector<SegSpec> p = segment_plan(2, tp22, l, false);
        const std::vector<int> ms = {0, 0, 1, 1};   // two members per stage
        const std::vector<std::vector<int>> x = segment_entry_xin(p, ms);
        // stage 0's last sandwich (segment 8) flips to 1; stage 1's members start their own segments at 0
        const size_t stage1_first = 9;   // 3 per layer x 3 layers + ... stage 0: 9 segments, then stage 1's
        CHECK(x[2][stage1_first] == 0, "stage 1's first segment starts at B_X after stage 0's flips");
        // and within stage 1 the flips run on from 0: layer 1's attention reads 1
        CHECK(x[2][stage1_first + 3] == 1, "stage 1's layer 1 attention reads the flipped residual");
    }
}

// ---- 6. the protocol sequence: the host points the runner's replay loop drives (REVIEW-RESULT's F1)
static void test_protocols() {
    // the whole step: the one graph carries it - no host protocol between segments
    {
        const int tp1[] = {1};
        const int64_t one[] = {52};
        const std::vector<SegSpec> p = segment_plan(1, tp1, one, false);
        const std::vector<HostProto> proto = plan_protocols(p, 1, one);
        CHECK(proto.size() == 1 && proto[0] == kProtoNone, "the whole step's segment carries no protocol");
    }
    // two tp-1 stages: the boundary's hand-off after the first stage's segment, none after the last
    {
        const int tp12[] = {1, 1};
        const int64_t l[2] = {4, 4};
        const std::vector<SegSpec> p = segment_plan(2, tp12, l, false);
        const std::vector<HostProto> proto = plan_protocols(p, 2, l);
        const HostProto expect[3] = {kProtoHandoff, kProtoNone, kProtoNone};
        CHECK(proto.size() == 3, "two tp-1 stages: three segments");
        for (size_t i = 0; i < proto.size(); ++i)
            CHECK(proto[i] == expect[i], "tp-1 stages: segment %zu's protocol", i);
    }
    // one TP stage: the two all-reduces per layer, the sandwich none (the stage is last - no boundary)
    {
        const int tp2[] = {2};
        const int64_t l3[] = {3};
        const std::vector<SegSpec> p = segment_plan(1, tp2, l3, false);
        const std::vector<HostProto> proto = plan_protocols(p, 1, l3);
        CHECK(proto.size() == 10, "one TP stage: 3 per layer + the head");
        for (int layer = 0; layer < 3; ++layer) {
            CHECK(proto[(size_t) (layer * 3)] == kProtoAllReduceY, "TP layer %d: the attention's all-reduce", layer);
            CHECK(proto[(size_t) (layer * 3 + 1)] == kProtoAllReduceDown, "TP layer %d: the FFN's all-reduce",
                  layer);
            CHECK(proto[(size_t) (layer * 3 + 2)] == kProtoNone, "TP layer %d: the closing sandwich", layer);
        }
        CHECK(proto[9] == kProtoNone, "the single TP stage's head carries no protocol");
    }
    // F1's shape: a TP stage followed by another stage (the tp lane's TP2 x 2) - the boundary's hand-off
    // rides the TP stage's LAST kSegTpSandwich (its seg_handoff_out stages the payload into B_HAND; the
    // push is this event).  A middle layer's sandwich carries none: the boundary is the stage's last.
    {
        const int tp22[] = {2, 2};
        const int64_t l[2] = {3, 3};
        const std::vector<SegSpec> p = segment_plan(2, tp22, l, false);
        const std::vector<HostProto> proto = plan_protocols(p, 2, l);
        const HostProto expect[19] = {
            kProtoAllReduceY, kProtoAllReduceDown, kProtoNone,     // stage 0, layer 0
            kProtoAllReduceY, kProtoAllReduceDown, kProtoNone,     // stage 0, layer 1
            kProtoAllReduceY, kProtoAllReduceDown, kProtoHandoff,  // stage 0, layer 2 - the boundary
            kProtoAllReduceY, kProtoAllReduceDown, kProtoNone,     // stage 1, layer 0
            kProtoAllReduceY, kProtoAllReduceDown, kProtoNone,     // stage 1, layer 1
            kProtoAllReduceY, kProtoAllReduceDown, kProtoNone,     // stage 1, layer 2 (last: no boundary)
            kProtoNone,                                            // the head
        };
        CHECK(proto.size() == 19, "TP2 x 2: 9 + 9 + the head");
        for (size_t i = 0; i < proto.size(); ++i)
            CHECK(proto[i] == expect[i], "TP2 x 2: segment %zu's protocol", i);
        // the boundary-carrying segment is the source stage's last sandwich: handoff_phase(seg.stage)
        // pushes from it (stage 0's front member's B_HAND to stage 1's members)
        CHECK(p[8].kind == kSegTpSandwich && p[8].stage == 0 && p[8].layer == 2,
              "the TP2 x 2 boundary rides stage 0's last sandwich");
    }
    // the mixed placement (tp-1 stage then TP stage): the tp-1 source's boundary still fires, and the
    // TP last stage's sandwich carries none (no stage follows it)
    {
        const int mix[] = {1, 2};
        const int64_t l[2] = {2, 2};
        const std::vector<SegSpec> p = segment_plan(2, mix, l, false);
        const std::vector<HostProto> proto = plan_protocols(p, 2, l);
        const HostProto expect[8] = {
            kProtoHandoff,                                         // stage 0 (tp-1): the boundary
            kProtoAllReduceY, kProtoAllReduceDown, kProtoNone,     // stage 1, layer 0
            kProtoAllReduceY, kProtoAllReduceDown, kProtoNone,     // stage 1, layer 1 (last: no boundary)
            kProtoNone,                                            // the head
        };
        CHECK(proto.size() == 8, "the mixed placement: stage + TP per layer + the head");
        for (size_t i = 0; i < proto.size(); ++i)
            CHECK(proto[i] == expect[i], "mixed: segment %zu's protocol", i);
    }
}

int main() {
    test_switch();
    test_mode();
    test_segment_plan();
    test_protocols();
    test_key();
    test_entry_xin();
    std::printf("glm_graphs_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}