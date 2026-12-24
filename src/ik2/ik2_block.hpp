// src/ik2/ik2_block.hpp - the engine's decision to keep drafting on Pascal as pure functions (bl23).  Pascal has no
// tensor cores, so a token's attention and experts run on the scalar kernels (k::arch_class 60) and the verify
// window used to be off entirely: the window's own kernels were not the token path's, so drafting would have
// changed the answers (src/ik2/ik2_main.cu, "NOTE saguaro ik2: drafting off - on this GPU ...").  bl23 gives the
// window its own kernels - k::pascal60::*_block: a group's rows with the one-token kernels' sums in their order, a
// group's weights read once for its members - and the window stays on only where every GPU is a real Pascal:
// SAGUARO_IK2_PASCAL_BLOCK's machine, the exact window's arithmetic (SAGUARO_IK2_BLOCK_EXACT), and a P40 beside a
// newer card is not one (the newer card's window kernels are not Pascal's).  tools/ik2_fit.py's plan() mirrors
// these for the setup and the Models page.  tests/ik2_block_test.cpp (no GPU) holds them to their arithmetic.
#pragma once

namespace ik2block {

// The verify window's block path stays on: the class is Pascal's (60), every GPU on the machine is a real Pascal
// (k::pascal60::gpu_here - compute capability major 6, not an SAGUARO_IK2_ARCH lower), the exact window's arithmetic
// is on (SAGUARO_IK2_BLOCK_EXACT=1, the default) and SAGUARO_IK2_PASCAL_BLOCK is on (the default).
inline bool keep_block_pascal(int cls, bool all_pascal, bool exact, bool env_on) {
    return cls == 60 && all_pascal && exact && env_on;
}

// Drafting goes off with its NOTE: the window's kernels are not the token path's on this class - Pascal without the
// block path kept above, or Volta's (70's) tiles that need Turing's mma under SAGUARO_IK2_BLOCK_EXACT=0.
inline bool window_off(int cls, bool all_pascal, bool exact, bool env_on) {
    return (cls < 70 && !keep_block_pascal(cls, all_pascal, exact, env_on)) || (cls == 70 && !exact);
}

}  // namespace ik2block