// third_party/ggml-tq/iq1m-mmq-tiles.cuh - an MMQ tile loader for IQ1_M (llama.cpp has none), appended to ggml-cuda's
// mmq-load-tiles.cuh by cmake/strata_ggml_tq_overlay.cmake in the Qwen4 build (UD-IQ1_S / UD-IQ1_M gate/up prompts).
// An IQ1_M weight is d * (2 s + 1) * (g + delta), g in {0, 1, 2} from the grid nibbles, delta = -1 +- 1/8 per 8 values,
// s a 3-bit scale per 16 values: d (2 s + 1) / 8 * (8 g - 8 +- 1) - an int8 in -9..9 times one float per 16 values,
// exactly the Q8_0_16 tile layout IQ2_XS uses (the same dot kernels and configs).  Every value is ggml's dequantized one.
#pragma once

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq1_m(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ2_XS, I);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    constexpr int threads_per_row = MMQ_ITER_K / 32;   // a thread: one 32-value sub-block of the 256-value block
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq1_m * bxi = (const block_iq1_m *) x + kbx0 + i*stride;
        const uint16_t * sc = (const uint16_t *) bxi->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        const float d = __half2float(scale.f16);

#pragma unroll
        for (int l = 0; l < 4; ++l) {   // 8 values each
            const int qhl  = bxi->qh[2*kqsx + l/2] >> (4*(l%2));
            const int grid = iq1s_grid_gpu[bxi->qs[4*kqsx + l] | ((qhl & 0x07) << 8)];
            const int off  = (qhl & 0x08) ? -9 : -7;   // 8 delta: -8 - 1 or -8 + 1
            int lo = 0, hi = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                lo |= ((8*((grid >> (8*b    )) & 0x0F) + off) & 0xFF) << (8*b);
                hi |= ((8*((grid >> (8*b + 4)) & 0x0F) + off) & 0xFF) << (8*b);
            }
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            x_qs[i*sram_stride + 8*kqsx + (2*l + 0)] = lo;
            x_qs[i*sram_stride + 8*kqsx + (2*l + 1)] = hi;
#else
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx + (2*l + 0)] = lo;
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx + (2*l + 1)] = hi;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        }

        const int tmp = sc[kqsx/2] >> (6*(kqsx%2));
        const float d0 = d * (float) (2*((tmp >> 0) & 0x07) + 1) * 0.125f;
        const float d1 = d * (float) (2*((tmp >> 3) & 0x07) + 1) * 0.125f;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride                             + 2*kqsx+0] = d0;
        x_df[i*sram_stride                             + 2*kqsx+1] = d1;
#else
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + 2*kqsx+0] = d0;
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + 2*kqsx+1] = d1;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }
}

// IQ1_S in the same layout: d (2 s + 1) / 8 * (8 g - 8 +- 1), s and the delta sign per 32 values (qh[ib] bits 12-14, 15)
template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq1_s_q8(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ2_XS, I);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    constexpr int threads_per_row = MMQ_ITER_K / 32;
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq1_s * bxi = (const block_iq1_s *) x + kbx0 + i*stride;
        const int qh = bxi->qh[kqsx];
        const int off = (qh & 0x8000) ? -9 : -7;

#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int grid = iq1s_grid_gpu[bxi->qs[4*kqsx + l] | (((qh >> (3*l)) & 0x07) << 8)];
            int lo = 0, hi = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                lo |= ((8*((grid >> (8*b    )) & 0x0F) + off) & 0xFF) << (8*b);
                hi |= ((8*((grid >> (8*b + 4)) & 0x0F) + off) & 0xFF) << (8*b);
            }
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            x_qs[i*sram_stride + 8*kqsx + (2*l + 0)] = lo;
            x_qs[i*sram_stride + 8*kqsx + (2*l + 1)] = hi;
#else
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx + (2*l + 0)] = lo;
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx + (2*l + 1)] = hi;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        }

        const float ds = __half2float(bxi->d) * (float) (2*((qh >> 12) & 0x07) + 1) * 0.125f;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride                             + 2*kqsx+0] = ds;
        x_df[i*sram_stride                             + 2*kqsx+1] = ds;
#else
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + 2*kqsx+0] = ds;
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + 2*kqsx+1] = ds;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }
}
