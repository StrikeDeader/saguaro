// tests/ling_capture_test.cpp - ling's first-capture failure path (src/ling/ling_capture.hpp),
// through a fake of the capture calls.  A fake stream that stays in capture mode when the
// body throws is exactly the pre-fix ling_model.cu shape (CK at :3936-3940 / :6262-6266);
// the helper must end the capture, destroy the half graph, run the segment again without
// recording, and leave the stream out of capture.  CPU only: no GPU, no CUDA.
#include "ling_capture.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static int g_fail = 0;
#define EXPECT(cond, ...)                                                                                           \
    do {                                                                                                            \
        if (!(cond)) {                                                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);                                         \
            std::fprintf(stderr, __VA_ARGS__);                                                                      \
            std::fprintf(stderr, "\n");                                                                             \
            ++g_fail;                                                                                               \
        }                                                                                                           \
    } while (0)

struct FakeOps {
    bool capturing = false;
    bool fail_begin = false;
    bool fail_end = false;
    bool fail_instantiate = false;
    int begins = 0, ends = 0, instantiates = 0, graph_destroys = 0, exec_destroys = 0, clears = 0;
    std::vector<std::string> log;

    bool begin_capture() {
        ++begins;
        log.push_back("begin");
        if (fail_begin || capturing) return false;   // (a second begin on a capturing stream fails)
        capturing = true;
        return true;
    }
    bool end_capture(void*& graph) {
        ++ends;
        log.push_back("end");
        if (!capturing) return false;
        capturing = false;
        graph = new int(1);   // (even a failed end may hand back a half graph to destroy)
        return !fail_end;
    }
    bool instantiate(void*& exec, void* graph) {
        ++instantiates;
        log.push_back("instantiate");
        (void) graph;
        if (fail_instantiate) return false;
        exec = new int(2);
        return true;
    }
    void destroy_graph(void* graph) {
        ++graph_destroys;
        log.push_back("destroy_graph");
        delete static_cast<int*>(graph);
    }
    void destroy_exec(void* exec) {
        ++exec_destroys;
        log.push_back("destroy_exec");
        delete static_cast<int*>(exec);
    }
    void clear_error() {
        ++clears;
        log.push_back("clear");
    }
};

struct Counts {
    int captured = 0, direct = 0;
};

static void run_case(const char* name, FakeOps& ops, bool body_throws, bool direct_throws, bool& ok, bool& ready, bool& broken,
                     Counts& c) {
    ling::capture::State state;
    broken = false;
    ok = ling::capture::capture_or_fallback(
        ops, state, broken,
        [&] {
            ++c.captured;
            ops.log.push_back("capture_body");
            if (body_throws) throw std::runtime_error("capture body");
        },
        [&] {
            ++c.direct;
            ops.log.push_back("direct_body");
            if (direct_throws) throw std::runtime_error("direct body");
        });
    ready = state.ready;
    if (state.graph != nullptr) delete static_cast<int*>(state.graph);
    if (state.exec != nullptr) delete static_cast<int*>(state.exec);
    std::fprintf(stderr, "case %s: ok=%d ready=%d broken=%d capturing=%d\n", name, (int) ok, (int) ready, (int) broken,
                 (int) ops.capturing);
}

int main() {
    // success: captured once, no fallback, stream out of capture
    {
        FakeOps ops;
        bool ok = false, ready = false, broken = false;
        Counts c;
        run_case("success", ops, false, false, ok, ready, broken, c);
        EXPECT(ok && ready && !broken, "success: ok/ready, not broken");
        EXPECT(c.captured == 1 && c.direct == 0, "success: one capture, no direct run");
        EXPECT(!ops.capturing && ops.begins == 1 && ops.ends == 1 && ops.instantiates == 1, "success: begin/end/instantiate once");
        EXPECT(ops.graph_destroys == 0 && ops.exec_destroys == 0, "success: nothing destroyed");
    }
    // body throws: end still runs, half graph destroyed, direct run once, stream out of capture
    {
        FakeOps ops;
        bool ok = true, ready = true, broken = false;
        Counts c;
        run_case("body-throws", ops, true, false, ok, ready, broken, c);
        EXPECT(!ok && !ready && broken, "body-throws: fallback, broken, not ready");
        EXPECT(c.captured == 1 && c.direct == 1, "body-throws: capture attempted, direct run once");
        EXPECT(!ops.capturing, "body-throws: stream not capturing after");
        EXPECT(ops.ends == 1 && ops.graph_destroys == 1 && ops.instantiates == 0, "body-throws: end + destroy, no instantiate");
        bool end_before_direct = false;
        for (size_t i = 0; i < ops.log.size(); ++i)
            for (size_t j = i + 1; j < ops.log.size(); ++j)
                if (ops.log[i] == "end" && ops.log[j] == "direct_body") end_before_direct = true;
        EXPECT(end_before_direct, "body-throws: end runs before the direct run");
        // the next step's begin must succeed on a stream that is not capturing
        EXPECT(ops.begin_capture(), "body-throws: a later begin succeeds");
        void* g = nullptr;
        EXPECT(ops.end_capture(g), "body-throws: a later end succeeds");
        delete static_cast<int*>(g);
    }
    // end fails: half graph destroyed, direct run
    {
        FakeOps ops;
        ops.fail_end = true;
        bool ok = true, ready = true, broken = false;
        Counts c;
        run_case("end-fails", ops, false, false, ok, ready, broken, c);
        EXPECT(!ok && !ready && broken && !ops.capturing, "end-fails: fallback, broken, out of capture");
        EXPECT(ops.graph_destroys == 1 && ops.instantiates == 0 && c.direct == 1, "end-fails: destroy + direct, no instantiate");
    }
    // instantiate fails: graph destroyed, direct run
    {
        FakeOps ops;
        ops.fail_instantiate = true;
        bool ok = true, ready = true, broken = false;
        Counts c;
        run_case("instantiate-fails", ops, false, false, ok, ready, broken, c);
        EXPECT(!ok && !ready && broken && !ops.capturing, "instantiate-fails: fallback, broken, out of capture");
        EXPECT(ops.graph_destroys == 1 && c.direct == 1, "instantiate-fails: destroy + direct");
    }
    // begin fails: no body, no end, direct run
    {
        FakeOps ops;
        ops.fail_begin = true;
        bool ok = true, ready = true, broken = false;
        Counts c;
        run_case("begin-fails", ops, false, false, ok, ready, broken, c);
        EXPECT(!ok && !ready && broken && !ops.capturing, "begin-fails: fallback, broken");
        EXPECT(ops.ends == 0 && c.captured == 0 && c.direct == 1, "begin-fails: no body/end, direct once");
    }
    // direct run throws: propagates, stream still out of capture, broken set
    {
        FakeOps ops;
        ling::capture::State state;
        bool broken = false;
        bool threw = false;
        try {
            (void) ling::capture::capture_or_fallback(
                ops, state, broken,
                [] { throw std::runtime_error("capture body"); }, [] { throw std::runtime_error("direct body"); });
        } catch (const std::runtime_error&) {
            threw = true;
        }
        EXPECT(threw, "direct-throws: the direct run's error propagates");
        EXPECT(broken && !state.ready && !ops.capturing, "direct-throws: broken, out of capture");
    }
    if (g_fail != 0) {
        std::fprintf(stderr, "ling_capture_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ALL ling_capture_test PASSED\n");
    return 0;
}
