#pragma once
#if defined(SAGUARO_HIP_GFX906)
// (engines/qfn's gfx906 copy's cuda_fp16.h included its strata_hip.h - the whole map came along with the
// fp16 types; the merged cuda_runtime.h's SAGUARO_HIP_GFX906 branch gives exactly that, hip_fp16.h inside)
#include "cuda_runtime.h"
#else
#include <hip/hip_fp16.h>
#endif
