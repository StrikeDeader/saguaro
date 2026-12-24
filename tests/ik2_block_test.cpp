// tests/ik2_block_test.cpp - the Pascal block path's keep-or-off decision (src/ik2/ik2_block.hpp), no GPU: the
// verify window stays on a machine of real Pascals only - every GPU's compute capability major 6 (not an
// SAGUARO_IK2_ARCH lower), the exact window's arithmetic (SAGUARO_IK2_BLOCK_EXACT), and SAGUARO_IK2_PASCAL_BLOCK
// on - and goes off with its NOTE elsewhere (a P40 beside a newer card is not a machine of Pascals; Volta's
// SAGUARO_IK2_BLOCK_EXACT=0 tiles need Turing's mma).  The engine's init (src/ik2/ik2_main.cu) is the simulation
// below; tools/ik2_fit.py's plan() mirrors the helpers for the setup and the Models page.
#include "../src/ik2/ik2_block.hpp"

#include <cstdio>

namespace {

int fails = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        ++fails;
        std::printf("FAIL %s\n", what);
    }
}

// the engine's init decision (src/ik2/ik2_main.cu): the window's block path stays unless the class has no
// kernels of its own for it, and drafting goes off with its NOTE when the class's window is not the token path's
struct Decision {
    bool block;   // g_block: the verify window runs
    bool note;    // the "drafting off" NOTE (and, with it, the draft path's clearing)
};

Decision engine(int cls, bool all_pascal, bool exact, bool env_on) {
    const bool keep = ik2block::keep_block_pascal(cls, all_pascal, exact, env_on);
    Decision d;
    d.note = ik2block::window_off(cls, all_pascal, exact, env_on);
    d.block = !(cls < 70 && !keep) && !d.note;   // the NOTE's clearing (draft_path.clear(), g_block = false)
    return d;
}

}  // namespace

int main() {
    // the keep: a machine of real Pascals, the exact window, the switch on - the defaults on a P40 box
    expect(ik2block::keep_block_pascal(60, true, true, true), "a P40 machine keeps the block path");
    expect(!ik2block::keep_block_pascal(60, true, true, false), "SAGUARO_IK2_PASCAL_BLOCK=0: off, as before the kernels");
    expect(!ik2block::keep_block_pascal(60, true, false, true), "SAGUARO_IK2_BLOCK_EXACT=0: the tiles need Turing's mma");
    expect(!ik2block::keep_block_pascal(60, false, true, true), "a newer GPU beside the P40: not a machine of Pascals");
    expect(!ik2block::keep_block_pascal(70, true, true, true), "Volta is not Pascal");
    expect(!ik2block::keep_block_pascal(75, true, true, true), "Turing is not Pascal");
    expect(!ik2block::keep_block_pascal(80, true, true, true), "Ampere is not Pascal");

    // the NOTE: exactly the classes whose window is not the token path's
    expect(!ik2block::window_off(60, true, true, true), "a P40 machine drafts: no NOTE");
    expect(ik2block::window_off(60, true, true, false), "the switch off: the NOTE");
    expect(ik2block::window_off(60, true, false, true), "the exact window off: the NOTE");
    expect(ik2block::window_off(60, false, true, true), "a newer GPU beside: the NOTE");
    expect(!ik2block::window_off(70, true, true, true), "Volta's exact window drafts: no NOTE");
    expect(ik2block::window_off(70, true, false, true), "Volta's SAGUARO_IK2_BLOCK_EXACT=0: the NOTE");
    expect(!ik2block::window_off(75, true, false, true), "Turing's tiles take its mma: no NOTE, exact or not");
    expect(!ik2block::window_off(80, true, false, true), "Ampere is unaffected");

    // the engine's decision over the classes: the window stays on Turing and above whatever the exact flag, on
    // Volta only exact, on Pascal only with the block path kept - and the NOTE fires exactly where it goes off
    const Decision p40 = engine(60, true, true, true);
    expect(p40.block && !p40.note, "a P40 machine: the window runs, no NOTE");
    const Decision p40_off = engine(60, true, true, false);
    expect(!p40_off.block && p40_off.note, "SAGUARO_IK2_PASCAL_BLOCK=0: the window off, the NOTE");
    const Decision mixed = engine(60, false, true, true);
    expect(!mixed.block && mixed.note, "a P40 beside a newer card: the window off, the NOTE");
    const Decision volta = engine(70, true, true, true);
    expect(volta.block && !volta.note, "Volta's exact window: the window runs, no NOTE");
    const Decision volta_off = engine(70, true, false, true);
    expect(!volta_off.block && volta_off.note, "Volta without the exact window: the window off, the NOTE");
    const Decision turing = engine(75, true, false, true);
    expect(turing.block && !turing.note, "Turing: the window runs whatever the exact flag");
    const Decision ampere = engine(80, false, true, true);
    expect(ampere.block && !ampere.note, "Ampere: the window runs, the machine's Pascals irrelevant");

    std::printf("ik2_block_test: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}