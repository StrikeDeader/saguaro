// include/saguaro_qfn/kernels/packed_byte.hpp - byte and halfword reads out of register values by shift, ported from
// Basalt's include/basalt/kernels/packed_byte.hpp (commit ed2dc00b, PR #2392; MIT License, Copyright (c) 2026
// Jesús Gulfo - https://github.com/jesdga95/basalt); the helpers are theirs as-is, minus pack_scale_min, which no
// site here uses.
//
// Why: CUDA 13.2's cicc miscompiles `(const uint8_t *) &word` after `get_int_b2(...)` - its SROA pass emits
// cvt.u32.u16 WITHOUT the `& 0xFF` on the even bytes - so a table index built from the cast's bytes reaches past
// the table (upstream: every batched prefill of 56+ tokens turned to gibberish on their sm_120 / CUDA 13.2 box,
// PR #2392).  Taking the bytes of a register value by shift is the same bits (little-endian: byte 0 is the least
// significant byte, which is what the pointer cast read on every card this engine runs on), keeps the value in
// registers - the cast forced spills - and was +22.1% on upstream's IQ1_S MMQ prefill (293 -> 240 us).
//
// Include AFTER <cuda_runtime.h> (the HIP build's shimmed one): the int2/uint2 overloads name their vector types.
#pragma once

#include <cstdint>

/// Byte `index` of a packed word by shift: bytes of a register value are taken this way, not through a byte pointer.
__device__ __forceinline__ uint32_t packed_byte(uint32_t word, int index) { return (word >> (8 * index)) & 0xffu; }
__device__ __forceinline__ uint32_t packed_byte(int2 words, int index) {
    return packed_byte(index < 4 ? (uint32_t) words.x : (uint32_t) words.y, index & 3);
}
__device__ __forceinline__ uint32_t packed_byte(uint2 words, int index) {
    return packed_byte(index < 4 ? words.x : words.y, index & 3);
}
/// Byte `index` of a packed word as a signed 8-bit value.
__device__ __forceinline__ int packed_s8(uint32_t word, int index) { return (int) (int8_t) packed_byte(word, index); }
/// Halfword `index` (16-bit) of a packed word or pair by shift, avoiding narrower pointer casts on register values.
__device__ __forceinline__ uint32_t packed_u16(uint32_t word, int index) { return (word >> (16 * index)) & 0xffffu; }
__device__ __forceinline__ uint32_t packed_u16(int2 words, int index) {
    return packed_u16(index < 2 ? (uint32_t) words.x : (uint32_t) words.y, index & 1);
}
