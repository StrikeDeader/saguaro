// src/ling/ds4_iq.cuh - the header this folder puts in front of src/ds4's for the engine's own files (their quoted
// #include "ds4_iq.cuh" finds this folder first, so saguaro-ling reads this and src/ds4/ds4_iq.cu, the file it links,
// keeps reading its own): this tree's flat ds4_iq lane - the copy whose mixed gate / up of two types works with
// kActSwiglu (src/hy4/ds4's copy splits those only for kActOai, which is why ling builds this one) and which already
// carries the MAYA_LING_SWIGLU post-SiLU clamp - plus the one symbol upstream's engine calls and this copy lacks:
// iq::mv_heads, defined on top of mv() in src/ling/ling_ds4_compat.cu.
#pragma once
#include "../ds4/ds4_iq.cuh"

namespace maya::ds4::gguf::iq {

/// H jobs alike but for their offsets, in one launch (a 3D matrix's heads): job h = b with w + h w_stride and
/// xq + h xq_stride (bytes: the weight rows, the int8 activations) and xd + h xd_stride and y + h y_stride (float
/// elements: the F32 scales, the F32 output) - the units the heads kernel's own `b.y += blockIdx.y * y_st` and friends
/// give them (src/ling/ling_mv_heads.hpp); each row's sums as mv's.  false: a type or size mv refuses.
/// (Here, in this tree's copy, "one launch" is mv's own: mv() takes the H jobs and launches them kMaxJobs a grid, so
/// the heads of one call come out in H/8 launches with the same bits - see src/ling/ling_ds4_compat.cu.)
bool mv_heads(const MvJob& b, int H, size_t w_stride, size_t xq_stride, size_t xd_stride, size_t y_stride,
              cudaStream_t s);

}  // namespace maya::ds4::gguf::iq
