// tests/mm3_serve_wire_test.cpp - the maya-mm3 serve loop's control lines (the a2 parity audit's MiniMax gap 1: the
// wired PAUSE): what the stdin reader classifies through src/mm3/mm3_serve_wire.hpp - STOP / STOP <rid> / PAUSE /
// PAUSE keep / PAUSE <rid> / PAUSE <rid> keep / WRAP as serve/server.py sends them (pause() solo, and tagged with
// the rid when READY said multi=), and every ordinary line (GEN, QUIT, junk) staying ordinary.  No GPU, no model.
#include "../src/mm3/mm3_serve_wire.hpp"

#include <cstdio>

using mm3::wire::classify_control_line;
using mm3::wire::Control;
using mm3::wire::ControlHit;

static int g_fail = 0;
#define EXPECT(cond, msg, ...)                                                                    \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            ++g_fail;                                                                             \
        }                                                                                         \
    } while (0)

static void test_stop_lines() {
    const ControlHit s0 = classify_control_line("STOP");
    EXPECT(s0.kind == Control::Stop && !s0.keep && s0.all, "a bare STOP stops every request");
    const ControlHit s1 = classify_control_line("STOP 7");
    EXPECT(s1.kind == Control::Stop && s1.all == false && s1.rid == 7, "STOP <rid> stops that one (multi's form)");
    // (a `STOP <rest>` has always stopped the one atoll reads out of it, digits or not: unchanged wire)
    const ControlHit s2 = classify_control_line("STOP x");
    EXPECT(s2.kind == Control::Stop && s2.all == false && s2.rid == 0, "STOP <text> keeps the reader's old atoll rule");
    const ControlHit s3 = classify_control_line("STOP keep");
    EXPECT(s3.kind == Control::Stop && !s3.keep && s3.rid == 0, "a STOP never takes the keep flag");
}

static void test_pause_lines() {
    const ControlHit p0 = classify_control_line("PAUSE");
    EXPECT(p0.kind == Control::Pause && !p0.keep && p0.all, "PAUSE: the solo fair slice ends at the next boundary");
    const ControlHit p1 = classify_control_line("PAUSE keep");
    EXPECT(p1.kind == Control::Pause && p1.keep && p1.all, "PAUSE keep: the first slice's set-the-prompt-aside form");
    const ControlHit p2 = classify_control_line("PAUSE 12");
    EXPECT(p2.kind == Control::Pause && !p2.keep && p2.all == false && p2.rid == 12, "PAUSE <rid>: multi's tagged form");
    const ControlHit p3 = classify_control_line("PAUSE 12 keep");
    EXPECT(p3.kind == Control::Pause && p3.keep && p3.all == false && p3.rid == 12, "PAUSE <rid> keep: both, tagged");
}

static void test_wrap_stands_alone() {
    const ControlHit w = classify_control_line("WRAP");
    EXPECT(w.kind == Control::Wrap && !w.keep && w.all, "WRAP: the server is stopping, unchanged");
    // (WRAP is not a pause: it arms nothing - mm3_main.cpp's thinking-block close takes its own flag)
    EXPECT(!(w.kind == Control::Pause), "WRAP never reads as a PAUSE");
}

static void test_ordinary_lines_stay_ordinary() {
    const char* const plain[] = {"", "QUIT", "GEN 16 rid=3 1,2,3", "GENI 8 p.bin 1,2", "PAUSEME",
                                 "PAUSE x", "PAUSE keep keep", "PAUSE keep x", "pause", "stop", "wrap", "WRAP x"};
    for (const char* l : plain) {
        const ControlHit h = classify_control_line(l);
        EXPECT(h.kind == Control::None && !h.keep, "ordinary line is no control: '%s'", l);
    }
    // (trailing junk behind the words is not ours: a wrong line goes to the queue, the loop answers ERR as before)
    EXPECT(classify_control_line("PAUSE ").kind == Control::None, "PAUSE with an empty tail is no control");
    EXPECT(classify_control_line("PAUSE 12  keep").kind == Control::None, "a doubled space is not the server's wire");
    EXPECT(classify_control_line("STOPX").kind == Control::None, "STOP glued to something is no control");
}

int main() {
    test_stop_lines();
    test_pause_lines();
    test_wrap_stands_alone();
    test_ordinary_lines_stay_ordinary();
    if (g_fail != 0) {
        std::fprintf(stderr, "mm3_serve_wire_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ALL mm3_serve_wire_test PASSED\n");
    return 0;
}
