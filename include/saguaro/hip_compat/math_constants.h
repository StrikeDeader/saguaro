#pragma once
#if defined(SAGUARO_HIP_GFX906)
// engines/qfn's gfx906 set (its copy's math_constants.h, deleted by the merge - PLAN-p1-hip-compat item 2),
// verbatim: the two constants the engine's kernels use, spelled with the compiler's own builtins.
#define CUDART_INF_F __builtin_huge_valf()
#define CUDART_NAN_F __builtin_nanf("")
#else
// CUDA spelling used by the attention kernels; included only in HIP builds.
#include <hip/hip_math_constants.h>
#define CUDART_INF_F HIP_INF_F
#endif
