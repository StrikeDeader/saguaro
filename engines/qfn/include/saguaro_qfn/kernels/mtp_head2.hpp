// include/saguaro_qfn/kernels/mtp_head2.hpp - SAGUARO_MTP_HEAD2: the MTP drafter's guesses from a 2-bit copy of the
// whole output matrix (the kernels in src/kernels/cuda/mtp_head2.cu; the wiring in src/core/mtp.cpp's bind() and
// record_rest()).
//
// Ported from PolyStrata's engine/src/poly/qwen4.cu - the q4_head2_* kernels of their opt-in
// STRATA_QWEN4_DRAFT_HEAD2=1 (commit ef3f90eab; MIT License, Copyright (c) the PolyStrata contributors -
// https://github.com/simplexai-labs/PolyStrata).  Our names for the pieces: their Likeliest is MtpHead2Guess,
// their q4_head2_* are mtp_head2_*, and mtp_head2_write() is ours (their pick writes one Likeliest per call; the
// drafter's step writes T rows' ids and probabilities into the arrays mtp_select reads).
//
// The draft block's head was the output matrix's product over its first rows - our drafter: the first 65536 token
// ids, or a --mtp-draft-vocab subset - so a token past them could not be guessed (their matrix: 248,320 rows, of
// which about half the tokens of Russian text and 40-80% of Korean, Arabic or Japanese are).  The copy holds each
// Q6_K row as 2-bit levels (l - 1.5) * s with an FP16 scale s a 32 values, 640 bytes a row of 2,048 where the row
// has 1,680: every row is scored from it (a warp a row, the input in registers, four rows' loads at once) and each
// block keeps its 4 best and its softmax partials; the rows within 5 of the best copy score (at most 64) are
// scored again from the Q6_K rows, and the best of those is the guess, its probability the softmax's with the
// other rows at their copy scores.  Only the guesses change; a wrong guess costs a window place.  Other guesses
// make other verify windows, and their sums can differ in the last bits, so a greedy answer can turn where two
// tokens are close - off by default: the copy costs 152 MiB of VRAM for 248,320 rows, which English text, nearly
// all below 65536, gets little for.
//
// CUDA and HIP only (the declarations and the wiring are behind !SAGUARO_GPU_METAL, as upstream's are): the copy's
// FP16 scales are read and written as unsigned short through __ushort_as_half() / __half_as_ushort(), which both
// backends have.  tests/cuda/mtp_head2_test.cpp checks the pick against a host reference - ggml's Q6_K decode
// times the input, in double - leaning and random, as upstream's test_head2_pick does.
#pragma once

#if !defined(SAGUARO_GPU_METAL)

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// The guess and its probability (PolyStrata's Likeliest: their kernels.hpp's struct of the same two fields).
struct MtpHead2Guess {
    int32_t token;
    float prob;
};

/// Bytes of the 2-bit copy of n_rows rows of 2,048 (640 a row).
size_t mtp_head2_bytes(int64_t n_rows);
/// Bytes of the scratch mtp_head2_pick() takes.
size_t mtp_head2_scratch_bytes(int64_t n_rows);
/// The copy of n_rows Q6_K rows of n_in (2,048) values: 2-bit levels, an FP16 scale a 32 values.
void mtp_head2_pack(const void* head_q6k, int n_in, int64_t n_rows, void* copy, void* stream);
/// The guess for the head's input x (2,048 floats): every row scored from the copy, the ones within 5 of the best
/// (64 at most) from the Q6_K rows, the best of those into *out with its softmax probability, the other rows at
/// their copy's scores.  *out may be mapped host memory.
void mtp_head2_pick(const void* copy, const void* head_q6k, const float* x, int64_t n_rows, void* scratch,
                    MtpHead2Guess* out, void* stream);
/// guesses[i] into ids[i] and probs[i], n of them (the drafter's step writes its T picks where mtp_select reads).
void mtp_head2_write(const MtpHead2Guess* guesses, int32_t* ids, float* probs, int n, void* stream);

}  // namespace strata::kernels

#endif