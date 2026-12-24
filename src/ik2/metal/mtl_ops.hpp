// src/ik2/metal/mtl_ops.hpp - the engine's op face on Metal (kernels/ik2.metal over engines/qfn/metal's mtl_rt).
//
// Every Buf the engine hands in is found by its CPU address: buffers from alloc() and the wrapped GGUF mapping are
// registered with their range, so the host's pointer arithmetic (an expert's rows, a cache slot) is a byte offset
// here.  Dispatches queue up and run as one serial command buffer at sync(): a token is one or two commits.
#pragma once

#include "ik2_metal_engine.hpp"
#include "mtl_rt.h"
#include "resource_path.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <sys/stat.h>
#include <vector>

#ifndef IK2_METAL_KERNELS_DEFAULT
#define IK2_METAL_KERNELS_DEFAULT ""
#endif

namespace ik2 {
namespace metal {

class MetalOps : public Ops {
public:
    explicit MetalOps(mtl::Context& ctx) : ctx_(ctx) {
        const int lib = ctx_.compile({kernel_path()}, "#define NO_GGML_COMMON 1\n");
        auto P = [&](const char* n) { return ctx_.pipeline(lib, n); };
        mv_blocks_ = P("ik2_mv_blocks"), mv1_blocks_ = P("ik2_mv1_blocks"), mv_f16_ = P("ik2_mv_f16"), mv1_f16_ = P("ik2_mv1_f16"), mv_f16_rows_ = P("ik2_mv_f16_rows"),
        mv1_blocks_t_ = P("ik2_mv1_blocks_t"), mv1_f16_t_ = P("ik2_mv1_f16_t"), emb_ = P("ik2_emb_rows"), rms_ = P("ik2_rms");
        softcap_ = P("ik2_softcap"), gate_mul_ = P("ik2_gate_mul"), copy_ = P("ik2_copy"), argmax_ = P("ik2_argmax");
        l2clip_ = P("ik2_l2clip"), kv_write_ = P("ik2_kv_write"), kv_write8_ = P("ik2_kv_write_8");
        attn_split_ = P("ik2_attn_split"), attn_split8_ = P("ik2_attn_split_8"), attn_comb_ = P("ik2_attn_combine"), conv4_ = P("ik2_conv4");
        attn_res_ = P("ik2_attn_res"), lg_g_ = P("ik2_loop_gate_g"), lg_y_ = P("ik2_loop_gate_y");
        route_ = P("ik2_route"), gate_up_ = P("ik2_experts_gate_up"), down_ = P("ik2_experts_down");
        gate_up_grp_ = P("ik2_experts_gate_up_grp"), down_grp_ = P("ik2_experts_down_grp");
        mm64_ = P("ik2_mm64"), map_ = P("ik2_moe_map"), gu64_ = P("ik2_mm64_gate_up"), dn64_ = P("ik2_mm64_down");
        gu64nv_ = P("ik2_mm64_gate_up_nv"), dn64nv_ = P("ik2_mm64_down_nv");
        attn_mma_ = P("ik2_attn_mma"), attn_mma8_ = P("ik2_attn_mma_8"), conv4p_ = P("ik2_conv4p"), conv4h_ = P("ik2_conv4_hist"), moe_sum_ = P("ik2_moe_sum");
        lg_n_ = P("ik2_loop_gate_n"), lg_g8_ = P("ik2_loop_gate_g8"), lg_y8_ = P("ik2_loop_gate_y8");
        tiles_ = !std::getenv("SAGUARO_IK2_METAL_NO_TILES");
        combine_ = P("ik2_moe_combine_conv");
        d_add_ = P("ik2d_add"), d_silu_ = P("ik2d_silu_mul"), d_rope_ = P("ik2d_rope"), d_mix_ = P("ik2d_mix_rms");
        d_store_ = P("ik2d_store_f16"), d_attn_ = P("ik2d_attn"), d_comb_ = P("ik2d_attn_comb");
        d_rnn_in_ = P("ik2d_rnn_inputs"), d_rnn_g_ = P("ik2d_rnn_gates"), d_fold_ = P("ik2d_fold_part"),
        d_fold_fin_ = P("ik2d_fold_final");
        argmax_out_ = alloc(16);
        dummy_ = alloc(256);
    }
    ~MetalOps() override {
        if (prof_) {
            double tot = 0;
            for (auto& kv : prof_t_) tot += kv.second.first;
            for (auto& kv : prof_t_)
                std::fprintf(stderr, "prof %-26s %8.1f ms %5.1f%% %8ld calls\n", kv.first.c_str(), kv.second.first * 1e3,
                             100 * kv.second.first / tot, kv.second.second);
        }
        for (auto& kv : reg_) ctx_.free(*kv.second.buf);
    }

    // where kernels/ik2.metal is: SAGUARO_IK2_METAL_KERNELS, <exe dir>/metal/ik2.metal (an install), the source tree
    static std::string kernel_path() {
        if (const char* e = std::getenv("SAGUARO_IK2_METAL_KERNELS")) return e;
        struct stat st;
        const std::string inst = strata_metal::exe_dir() + "/metal/ik2.metal";
        if (stat(inst.c_str(), &st) == 0) return inst;
        return std::string(IK2_METAL_KERNELS_DEFAULT) + "/ik2.metal";
    }

    // the GGUF mapping wrapped without a copy (max_span: the largest tensor, for the chunks past maxBufferLength)
    void wrap_mapping(const void* p, size_t bytes, size_t max_span) {
        const size_t pg = 16384, len = (bytes + pg - 1) / pg * pg;
        auto b = std::make_unique<mtl::Buffer>(ctx_.wrap(const_cast<void*>(p), len, max_span));
        add(p, len, std::move(b));
    }

    Buf alloc(size_t bytes) override {
        auto b = std::make_unique<mtl::Buffer>(ctx_.alloc(bytes ? bytes : 16));
        Buf r;
        r.p = b->as<uint8_t>();
        r.bytes = bytes;
        r.dev = b->handle;
        add(r.p, bytes ? bytes : 16, std::move(b));
        return r;
    }

    bool kv8_ok() const override { return true; }
    Buf alloc_lazy(size_t bytes) override {
        auto b = std::make_unique<mtl::Buffer>(ctx_.alloc_lazy(bytes ? bytes : 16));
        Buf r;
        r.p = b->as<uint8_t>();
        r.bytes = bytes;
        r.dev = b->handle;
        add(r.p, bytes ? bytes : 16, std::move(b));
        return r;
    }

    void free_lazy(const Buf& b) override {
        auto it = reg_.find((uintptr_t) b.p);
        if (it == reg_.end()) die("free_lazy: a buffer that was not registered");
        ctx_.free_lazy(*it->second.buf);
        reg_.erase(it);
    }

    void emb_rows(int ty, const Buf& embd, const int* ids, int T, int K, const Buf& y) override {
        for (int t0 = 0; t0 < T; t0 += 1000) {   // (the ids ride inline: at most 4 KB a dispatch)
            const int n = std::min(1000, T - t0);
            struct { int K, ty; } a{K, ty};
            mtl::Arg ia;
            ia.bytes.assign((const uint8_t*) (ids + t0), (const uint8_t*) (ids + t0 + n));
            go(emb_, 0x8, {V(a), B(embd), ia, B(Buf::sub(y, (size_t) t0 * K * 4))}, (K + 255) / 256, 256, (uint32_t) n);
        }
    }
    void rms(const Buf& x, const Buf& w, int rows, int D, float eps, const Buf& y) override {
        struct { int D; float eps; int has_w; } a{D, eps, w.nil() ? 0 : 1};
        go(rms_, 0x8, {V(a), B(x), B(w.nil() ? dummy_ : w), B(y)}, rows, 256);
    }
    void mv_blocks(int ty, const Buf& W, int N, int K, const Buf& x, const Buf& y, int T) override {
        if (dbg_rows1_ && T > 1 && T <= kFew) {   // (debug: a window's rows one at a time)
            for (int t = 0; t < T; ++t) mv_blocks(ty, W, N, K, Buf::sub(x, (size_t) t * K * 4), Buf::sub(y, (size_t) t * N * 4), 1);
            return;
        }
        struct { int N, K, ty, T; } a{N, K, ty, T};
        if (T == 1) go(mv1_blocks_, 0x8, {V(a), B(W), B(x), B(y)}, (N + 15) / 16, 256);
        else if (T <= kFew && !few_rows_) go(mv1_blocks_t_, 0x8, {V(a), B(W), B(x), B(y)}, (uint32_t) T, 256, (N + 15) / 16);
        else if (tiled(ty, K, T)) go(mm64_, 0x8, {V(a), B(W), B(x), B(y)}, (N + 63) / 64, 128, (T + 31) / 32);
        else go(mv_blocks_, 0x8, {V(a), B(W), B(x), B(y)}, (N + 7) / 8, 256);
    }
    void mv_blocks_fast(int ty, const Buf& W, int N, int K, const Buf& x, const Buf& y, int T) override {
        struct { int N, K, ty, T; } a{N, K, ty, T};
        if (fast_tiles_ && tiles_ && T >= 2 && K % 32 == 0 && (ty == 40 || ty == 8))
            go(mm64_, 0x8, {V(a), B(W), B(x), B(y)}, (N + 63) / 64, 128, (T + 31) / 32);
        else mv_blocks(ty, W, N, K, x, y, T);
    }
    void mv_f16(const Buf& W, int N, int K, const Buf& x, const Buf& y, int T) override {
        if (dbg_rows1_ && T > 1 && T <= kFew) {
            for (int t = 0; t < T; ++t) mv_f16(W, N, K, Buf::sub(x, (size_t) t * K * 4), Buf::sub(y, (size_t) t * N * 4), 1);
            return;
        }
        struct { int N, K, ty, T; } a{N, K, 0, T};
        if (T == 1 && K % 4 == 0) go(mv1_f16_, 0x8, {V(a), B(W), B(x), B(y)}, (N + 3) / 4, 128);
        else if (T <= kFew && K % 4 == 0 && !few_rows_) go(mv1_f16_t_, 0x8, {V(a), B(W), B(x), B(y)}, (uint32_t) T, 128, (N + 3) / 4);
        else if (T <= kFew && K % 4 == 0) go(mv_f16_rows_, 0x8, {V(a), B(W), B(x), B(y)}, (N + 3) / 4, 128);
        else if (tiles_ && T >= 8 && K % 32 == 0) {   // (a chunk: the tiles, the F16 rows as type 1)
            struct { int N, K, ty, T; } b{N, K, 1, T};
            go(mm64_, 0x8, {V(b), B(W), B(x), B(y)}, (N + 63) / 64, 128, (T + 31) / 32);
        }
        else go(mv_f16_, 0x8, {V(a), B(W), B(x), B(y)}, (N + 7) / 8, 256);
    }
    void attn_res(const Buf& st, size_t st_stride, int n, const Buf& q, int nq, int C, float eps, const Buf& out,
                  int T) override {
        if (n > 16) die("attn_res: more than 16 states");
        struct { int n, C, st_stride, T; float eps; } a{n, C, (int) (st_stride / 4), T, eps};
        go(attn_res_, 0x8, {V(a), B(st), B(q), B(out)}, (uint32_t) nq, 256, (uint32_t) T);
    }
    void loop_gate(const Buf& x, const Buf& m, const Buf& D, const Buf& F, const Buf& G, int C, int R, float eps,
                   const Buf& g_scratch, const Buf& y, int T) override {
        struct { int C, R; float eps; } a{C, R, eps};
        if (C % 4) die("loop_gate: C not a multiple of 4");
        if (T >= 16 && R <= 128) {   // (a chunk: 8 tokens a threadgroup)
            if (nr_.nil() || nr_.bytes < (size_t) T * 8) nr_ = alloc((size_t) T * 8);
            go(lg_n_, 0x8, {V(a), B(x), B(m), B(nr_)}, (uint32_t) T, 128);
            go(lg_g8_, 0x20, {V(a), B(x), B(m), B(D), B(nr_), B(g_scratch), V(T)}, (uint32_t) (R + 3) / 4, 128,
               (uint32_t) (T + 7) / 8);
            go(lg_y8_, 0x40, {V(a), B(x), B(m), B(F), B(G), B(g_scratch), B(y), V(T)}, (C + 255) / 256, 256,
               (uint32_t) (T + 7) / 8);
            return;
        }
        go(lg_g_, 0x10, {V(a), B(x), B(m), B(D), B(g_scratch)}, (uint32_t) (R + 3) / 4, 128, (uint32_t) T);
        go(lg_y_, 0x40, {V(a), B(x), B(m), B(F), B(G), B(g_scratch), B(y)}, (C + 255) / 256, 256, (uint32_t) T);
    }
    void prep_qkv_r(const Buf& x, const Buf& q, const Buf& q_clip, const Buf& k_in, const Buf& kc, const Buf& v_in,
                    const Buf& vc, const Buf& r, const Buf& r_clip, int pos0, int T, int H, int KV, int D, int d_rel,
                    float qk_clip, float rel_clip, float eps, bool log_scale, float alpha, float n_floor, int kv_cap,
                    const Buf& sink_w, int sink_k, const Buf& sink_y) override {
        struct ClipA { int n, G, D; float th, alpha, n_floor; int pos0, log_scale, has_sc; };
        const ClipA aq{T * H, H, D, qk_clip, alpha, n_floor, pos0, log_scale ? 1 : 0, q_clip.nil() ? 0 : 1};
        go(l2clip_, 0x2, {V(aq), B(q), B(q_clip.nil() ? dummy_ : q_clip)}, (uint32_t) (T * H + 7) / 8, 256);
        if (!sink_w.nil()) mv_f16(sink_w, H, sink_k, x, sink_y, T);
        const ClipA ar{T * H, H, d_rel, rel_clip, alpha, n_floor, pos0, log_scale ? 1 : 0, r_clip.nil() ? 0 : 1};
        go(l2clip_, 0x2, {V(ar), B(r), B(r_clip.nil() ? dummy_ : r_clip)}, (uint32_t) (T * H + 7) / 8, 256);
        if (KV > 32) die("kv_write: more than 32 K/V heads");
        struct { int KV, D, pos0, ring; float th, eps, ksc, vsc; } ak{KV, D, pos0, kv_cap, qk_clip, eps, kv8_k, kv8_v};
        go(kv8_k > 0 ? kv_write8_ : kv_write_, 0x18, {V(ak), B(k_in), B(v_in), B(kc), B(vc)}, (uint32_t) T, (uint32_t) KV * 32);
    }
    void attention(const Buf& q, const Buf& r, const Buf& proj, const Buf& sink, const Buf& kc, const Buf& vc,
                   int kv_cap, int H, int Hkv, int D, int d_rel, int pos0, int T, float qk_scale, int extent,
                   int window, const Buf& out) override {
        if (D > 128 || D % 4 || d_rel > 128 || d_rel % 4)
            die("attention: the head and relative widths must be multiples of 4, at most 128");
        if (T >= 16 && D == 128 && d_rel == 16) {   // (a chunk: 32 queries a threadgroup on the matrices)
            struct { int H, Hkv, D, d_rel, pos0, T, kv_cap, extent, window, chunk, nsplit; float qk_scale, kinv, vinv; } a{
                H, Hkv, D, d_rel, pos0, T, kv_cap, extent, window, 0, 1, qk_scale, kv8_k > 0 ? 1 / kv8_k : 1, kv8_v > 0 ? 1 / kv8_v : 1};
            go(kv8_k > 0 ? attn_mma8_ : attn_mma_, 0x80, {V(a), B(q), B(r), B(proj), B(kc), B(vc), B(sink), B(out)}, (uint32_t) (T + 31) / 32, 128,
               (uint32_t) H);
            return;
        }
        // (each query its own splits, as one token's pass at its position: ik2_attn_split; the grid the most of them)
        const int nk_max = std::min(pos0 + T, window);
        const int nsplit = std::max(1, std::min(kMaxSplit, 2048 / std::max(1, H)));
        const int nz = std::max(1, std::min(nsplit, (nk_max + 63) / 64)), chunk = 0;
        const size_t need = (size_t) T * H * nsplit * (D + 2) * 4;
        if (part_.nil() || part_.bytes < need) part_ = alloc(std::max(need, (size_t) H * kMaxSplit * (D + 2) * 4));
        struct { int H, Hkv, D, d_rel, pos0, T, kv_cap, extent, window, chunk, nsplit; float qk_scale, kinv, vinv; } a{
            H, Hkv, D, d_rel, pos0, T, kv_cap, extent, window, chunk, nsplit, qk_scale, kv8_k > 0 ? 1 / kv8_k : 1,
            kv8_v > 0 ? 1 / kv8_v : 1};
        go(kv8_k > 0 ? attn_split8_ : attn_split_, 0x40, {V(a), B(q), B(r), B(proj), B(kc), B(vc), B(part_)}, (uint32_t) H, 128, (uint32_t) T,
           (uint32_t) nz);
        go(attn_comb_, 0x8, {V(a), B(part_), B(sink), B(out)}, (uint32_t) H, (uint32_t) D, (uint32_t) T);
    }
    void gate_mul(const Buf& o, const Buf& g, size_t n) override {
        struct { uint32_t n; float cap; } a{(uint32_t) n, 0};
        go(gate_mul_, 0x2, {V(a), B(o), B(g)}, (uint32_t) ((n + 255) / 256), 256);
    }
    void conv4(const Buf& x, const Buf& hist, const Buf& w, const Buf& dyn, int heads, int T, int C, const Buf& res,
               const Buf& y, const Buf& rec = Buf{}) override {
        struct { int C, T, heads, has_dyn, has_res, has_rec; } a{C, T, heads, dyn.nil() ? 0 : 1, res.nil() ? 0 : 1,
                                                                 rec.nil() ? 0 : 1};
        if (T >= 16 && !rec.nil()) die("conv4: a record of more than 15 tokens");
        if (T >= 16) {   // (a chunk: a thread a channel and token, then the history)
            go(conv4p_, 0x40, {V(a), B(x), B(hist), B(w), B(dyn.nil() ? dummy_ : dyn), B(res.nil() ? dummy_ : res), B(y)},
               (C + 255) / 256, 256, (uint32_t) T);
            go(conv4h_, 0x4, {V(a), B(x), B(hist)}, (C + 255) / 256, 256);
            return;
        }
        go(conv4_, rec.nil() ? 0x44u : 0xc4u, {V(a), B(x), B(hist), B(w), B(dyn.nil() ? dummy_ : dyn),
                                               B(res.nil() ? dummy_ : res), B(y), B(rec.nil() ? dummy_ : rec)},
           (C + 255) / 256, 256);
    }
    void moe(const MoeArgs& m) override {
        if (m.E > 256 || m.K > 64) die("route: more than 256 experts or 64 picks");
        if (m.T > 1024) die("moe: more than 1024 tokens in a chunk");
        struct { int E, K, T; float scale; } ar{m.E, m.K, m.T, m.route_scale};
        go(route_, 0x1e0, {V(ar), B(m.logits), B(m.probs_b), B(m.gu_scale), B(m.dn_scale), B(m.top), B(m.wgt), B(m.wt),
                    B(m.sgu)}, (uint32_t) m.T, 256);
        struct { int C, F, ty, T, K; uint64_t per, rb; float gcap, ucap; } ag{m.C, m.F, m.tygu, m.T, m.K, m.gu_per,
                                                                             m.gu_rb, m.gcap, m.ucap};
        struct { int C, F, ty, T, K; uint64_t per, rb; float gcap, ucap; } ad{m.C, m.F, m.tydn, m.T, m.K, m.dn_per,
                                                                             mref::row_bytes(m.tydn, m.F), 0, 0};
        const Buf gu{nullptr, (uint8_t*) m.gu, 0}, dn{nullptr, (uint8_t*) m.dn, 0};
        if (m.T <= kFew) {   // (a token or a verify window: each pick's rows as one token's, a threadgroup row-block a pick)
            go(gate_up_, 0x20, {V(ag), B(gu), B(m.top), B(m.sgu), B(m.x), B(m.h16)}, (uint32_t) (m.F + 7) / 8, 256,
               (uint32_t) (m.T * m.K));
            go(down_, 0x10, {V(ad), B(dn), B(m.top), B(m.h16), B(m.y32)}, (uint32_t) (m.C + 15) / 16, 256,
               (uint32_t) (m.T * m.K));
        } else if (tiled(m.tygu, m.C, m.T) && tiled(m.tydn, m.F, m.T) && m.F % 32 == 0 && m.C % 64 == 0 &&
                   m.T * m.K <= 65536) {
            // (a chunk on 64 x 32 tiles: the picks sorted by expert once, then a threadgroup a tile of 32 picks)
            const int TK = m.T * m.K, nt_max = TK / 32 + std::min(m.E, TK);
            if (map_tiles_.nil() || map_tiles_.bytes < (size_t) (1 + 3 * nt_max) * 4) {
                map_tiles_ = alloc((size_t) (1 + 3 * nt_max) * 4);
                map_list_ = alloc((size_t) TK * 2);
            }
            struct { int TK, E; } am{TK, m.E};
            go(map_, 0xc, {V(am), B(m.top), B(map_tiles_), B(map_list_)}, 1, 256);
            go(m.tygu == 40 ? gu64nv_ : gu64_, 0x40, {V(ag), B(gu), B(map_tiles_), B(map_list_), B(m.sgu), B(m.x),
               B(m.h16)}, (uint32_t) m.F / 32, 128, (uint32_t) nt_max);
            go(m.tydn == 40 ? dn64nv_ : dn64_, 0x20, {V(ad), B(dn), B(map_tiles_), B(map_list_), B(m.h16), B(m.y32)},
               (uint32_t) m.C / 64, 128, (uint32_t) nt_max);
        } else {          // (a chunk: by expert, each row read once for its tokens)
            go(gate_up_grp_, 0x20, {V(ag), B(gu), B(m.top), B(m.sgu), B(m.x), B(m.h16)}, (uint32_t) (m.F + 7) / 8, 256,
               (uint32_t) m.E);
            go(down_grp_, 0x10, {V(ad), B(dn), B(m.top), B(m.h16), B(m.y32)}, (uint32_t) (m.C + 7) / 8, 256,
               (uint32_t) m.E);
        }
        struct { int K, C, has_res, T, has_rec; } ac{m.K, m.C, m.res.nil() ? 0 : 1, m.T, m.rec.nil() ? 0 : 1};
        if (m.T >= 16 && !m.rec.nil()) die("moe: a record of more than 15 tokens");
        if (m.T >= 16) {   // (a chunk: the sums, then the conv a thread a channel and token)
            if (sum_.nil() || sum_.bytes < (size_t) m.T * m.C * 4) sum_ = alloc((size_t) m.T * m.C * 4);
            go(moe_sum_, 0x8, {V(ac), B(m.y32), B(m.wt), B(sum_)}, (m.C + 255) / 256, 256, (uint32_t) m.T);
            conv4(sum_, m.hist, m.conv_w, Buf{}, 1, m.T, m.C, m.res, m.out, Buf{});
            return;
        }
        go(combine_, m.rec.nil() ? 0x48u : 0xc8u, {V(ac), B(m.y32), B(m.wt), B(m.hist), B(m.conv_w), B(m.res.nil() ? dummy_ : m.res), B(m.out),
                            B(m.rec.nil() ? dummy_ : m.rec)}, (m.C + 255) / 256, 256);
    }
    void softcap(const Buf& x, size_t n, float cap) override {
        struct { uint32_t n; float cap; } a{(uint32_t) n, cap};
        go(softcap_, 0x2, {V(a), B(x)}, (uint32_t) ((n + 255) / 256), 256);
    }
    void copy_f32(const Buf& src, size_t so, const Buf& dst, size_t dof, size_t n) override {
        struct { uint32_t n; float cap; } a{(uint32_t) n, 0};
        go(copy_, 0x4, {V(a), B(Buf::sub(src, so)), B(Buf::sub(dst, dof))}, (uint32_t) ((n + 255) / 256), 256);
    }
    int argmax(const Buf& x, size_t n) override {
        struct { uint32_t n; float cap; } a{(uint32_t) n, 0};
        go(argmax_, 0x4, {V(a), B(x), B(argmax_out_)}, 1, 1024);
        sync();
        return argmax_out_.as<int>()[0];
    }
    void argmax_to(const Buf& x, size_t n, const Buf& out) override {
        struct { uint32_t n; float cap; } a{(uint32_t) n, 0};
        go(argmax_, 0x4, {V(a), B(x), B(out)}, 1, 1024);
    }
    // ---- the drafter's
    void add(const Buf& a, const Buf& b, const Buf& y, size_t n) override {
        const uint32_t nn = (uint32_t) n;
        go(d_add_, 0x8, {V(nn), B(a), B(b), B(y)}, (nn + 255) / 256, 256);
    }
    void silu_mul(const Buf& g, const Buf& u, const Buf& y, size_t n) override {
        const uint32_t nn = (uint32_t) n;
        go(d_silu_, 0x8, {V(nn), B(g), B(u), B(y)}, (nn + 255) / 256, 256);
    }
    void rope_neox(const Buf& x, int rows, int heads, int pos0, float theta) override {
        struct { int heads, pos0; float theta; } a{heads, pos0, theta};
        go(d_rope_, 0x2, {V(a), B(x)}, (uint32_t) (rows * heads), 64);
    }
    void mix_rms(const Buf& x, int n_tap, size_t tap_stride, int rows, int C, const Buf& alpha, const Buf& w, float eps,
                 const Buf& y) override {
        struct { int n_tap, C; uint32_t tap_stride; float eps; } a{n_tap, C, (uint32_t) tap_stride, eps};
        go(d_mix_, 0x10, {V(a), B(x), B(alpha), B(w), B(y)}, (uint32_t) rows, 256);
    }
    void store_f16(const Buf& src, int n, int row, int cap, int pos0, const Buf& dst) override {
        struct { int row, cap, pos0; } a{row, cap, pos0};
        go(d_store_, 0x4, {V(a), B(src), B(dst)}, (uint32_t) (row + 255) / 256, 256, (uint32_t) n);
    }
    void draft_attn(const Buf& q, const Buf& kc, const Buf& vc, int cap, int k_lo, int k_hi, const Buf& kb,
                    const Buf& vb, int nq, int H, int Hkv, float scale, const Buf& out) override {
        if (nq > 8) die("draft_attn: more than 8 queries");
        const int nc = k_hi - k_lo, nk = nc + nq;
        const int ns = std::max(1, std::min(32, (nk + 255) / 256)), chunk = (nk + ns - 1) / ns;
        const size_t need = (size_t) ns * H * 8 * 130 * 4;
        if (dpart_.nil() || dpart_.bytes < need) dpart_ = alloc(std::max(need, (size_t) 32 * H * 8 * 130 * 4));
        struct { int cap, k_lo, nc, nq, H, Hkv, chunk, nsplit; float scale; } a{cap, k_lo, nc, nq, H, Hkv, chunk, ns, scale};
        go(d_attn_, 0x40, {V(a), B(q), B(kc), B(vc), B(kb), B(vb), B(dpart_)}, (uint32_t) H, 128, (uint32_t) ns);
        go(d_comb_, 0x4, {V(a), B(dpart_), B(out)}, (uint32_t) H, 128, (uint32_t) nq);
    }
    void rnn_inputs(const Buf& state, const Buf& w1, const Buf& toks, int it, const Buf& hidden, const Buf& f, int R,
                    int C, const Buf& out) override {
        struct { int R, C, it; } a{R, C, it};
        go(d_rnn_in_, 0x40, {V(a), B(state), B(w1), B(toks), B(hidden), B(f), B(out)},
           (uint32_t) (2 * R + 2 * C + 255) / 256, 256);
    }
    void rnn_gates(const Buf& proj, const Buf& bias, int R, const Buf& state, const Buf& latent) override {
        struct { int R, C, it; } a{R, 0, 0};
        go(d_rnn_g_, 0x18, {V(a), B(proj), B(bias), B(state), B(latent)}, (uint32_t) (R + 255) / 256, 256);
    }
    void fold_argmax(const Buf& Wq, int ld, const Buf& sc, const Buf& x, const Buf& base, const Buf& bias, int R, int n,
                     const Buf& toks, int out_i, const Noise& nz) override {
        if (R > 512 || ld % 4) die("fold_argmax: rank past 512 or a row stride not a multiple of 4");
        constexpr uint32_t kParts = 512;
        if (fpart_.nil()) fpart_ = alloc(kParts * 8);
        struct { int ld, R, n, pos; float inv_t, cap; uint32_t s0, s1; int out_i; } a{
            ld, R, n, nz.pos, nz.inv_t, nz.cap, (uint32_t) nz.salt, (uint32_t) (nz.salt >> 32), out_i};
        go(d_fold_, 0x40, {V(a), B(Wq), B(sc), B(x), B(base), B(bias), B(fpart_)}, kParts, 256);
        go(d_fold_fin_, 0x4, {V(a), B(fpart_), B(toks), V(kParts)}, 1, 256);
    }
    void sync() override {
        if (q_.empty()) return;
        gpu_s_ += serial_ ? ctx_.run(q_, 1, false, false) : ctx_.run_graph(q_);
        q_.clear();
        wr_.clear(), rd_.clear();
    }

    double gpu_seconds() const { return gpu_s_; }

private:
    static constexpr int kMaxSplit = 32;
    // (up to kFew tokens - a verify window - take the one-token kernels' sums: the window's rows are a one-token pass's bits)
    static constexpr int kFew = 8;
    struct Entry { size_t bytes; std::unique_ptr<mtl::Buffer> buf; };

    void add(const void* p, size_t bytes, std::unique_ptr<mtl::Buffer> b) {
        reg_[(uintptr_t) p] = Entry{bytes, std::move(b)};
    }
    [[noreturn]] static void die(const char* m) {
        std::fprintf(stderr, "ik2-metal: %s\n", m);
        std::exit(6);
    }
    // a Buf's registered buffer and the offset of its address in it
    mtl::Arg B(const Buf& b) {
        auto it = reg_.upper_bound((uintptr_t) b.p);
        if (it == reg_.begin()) die("a buffer outside every registered range");
        --it;
        const size_t off = (uintptr_t) b.p - it->first;
        if (off >= it->second.bytes) die("a buffer past its registered range");
        return mtl::Arg::B(*it->second.buf, off);
    }
    template <class T> static mtl::Arg V(const T& v) { return mtl::Arg::V(v); }
    // a dispatch; `writes` the bit of each argument it writes (the others it reads).  It waits behind a barrier only
    // when it touches a buffer written since the last one, or writes one read since then: the rest overlap.
    void go(const mtl::Pipeline& p, uint32_t writes, std::vector<mtl::Arg> args, uint32_t gx, uint32_t tx,
            uint32_t gy = 1, uint32_t gz = 1) {
        mtl::Dispatch d;
        d.p = &p;
        d.args = std::move(args);
        d.grid[0] = gx, d.grid[1] = gy, d.grid[2] = gz;
        d.tg[0] = tx;
        mtl::require_fit(d, p.name.c_str());
        bool dep = serial_;
        for (size_t i = 0; i < d.args.size() && !dep; ++i) {
            const mtl::Buffer* b = d.args[i].buf;
            if (!b) continue;
            dep = wr_.count(b) || ((writes >> i) & 1 ? rd_.count(b) != 0 : false);
        }
        if (dep) wr_.clear(), rd_.clear();
        d.barrier = dep;
        for (size_t i = 0; i < d.args.size(); ++i)
            if (const mtl::Buffer* b = d.args[i].buf) ((writes >> i) & 1 ? wr_ : rd_).insert(b);
        if (prof_) {   // (SAGUARO_IK2_METAL_PROF=1: each dispatch alone, its GPU time by kernel)
            sync();
            auto& e = prof_t_[p.name];
            e.first += ctx_.run({d}, 1, false, false);
            e.second += 1;
            return;
        }
        q_.push_back(std::move(d));
    }
    mtl::Context& ctx_;
    std::map<uintptr_t, Entry> reg_;
    std::vector<mtl::Dispatch> q_;
    std::set<const mtl::Buffer*> wr_, rd_;   // (written / read since the last barrier)
    const bool dbg_rows1_ = std::getenv("SAGUARO_IK2_METAL_ROWS1") != nullptr;
    // (SAGUARO_IK2_METAL_FEW_ROWS=1: a window's dense rows read once for its tokens - not the one-token sums' bits)
    const bool few_rows_ = std::getenv("SAGUARO_IK2_METAL_FEW_ROWS") != nullptr;
    const bool fast_tiles_ = !std::getenv("SAGUARO_IK2_DRAFT_TILES") || std::atoi(std::getenv("SAGUARO_IK2_DRAFT_TILES"));
    const bool serial_ = std::getenv("SAGUARO_IK2_METAL_SERIAL") != nullptr;   // (debug: every dispatch in order)
    mtl::Pipeline mv_blocks_, mv_f16_, mv1_f16_, mv_f16_rows_, mv1_blocks_t_, mv1_f16_t_, emb_, rms_, softcap_, gate_mul_, copy_, argmax_, l2clip_, kv_write_, kv_write8_, attn_split8_, attn_mma8_;
    mtl::Pipeline attn_split_, attn_comb_, conv4_, attn_res_, lg_g_, lg_y_, route_, gate_up_, down_, combine_;
    mtl::Pipeline gate_up_grp_, down_grp_, mv1_blocks_, mm64_, map_, gu64_, dn64_, gu64nv_, dn64nv_, attn_mma_;
    mtl::Pipeline conv4p_, conv4h_, moe_sum_, lg_n_, lg_g8_, lg_y8_;
    mtl::Pipeline d_add_, d_silu_, d_rope_, d_mix_, d_store_, d_attn_, d_comb_, d_rnn_in_, d_rnn_g_, d_fold_, d_fold_fin_;
    Buf dpart_, fpart_;
    Buf sum_, nr_;
    Buf map_tiles_, map_list_;
    bool tiles_ = true;
    // the tiled kernels: chunks of 8+ tokens, K a multiple of 32, units the tile decodes whole (NVFP4 / Q8_0)
    bool tiled(int ty, int K, int T) const { return tiles_ && T > kFew && K % 32 == 0 && (ty == 40 || ty == 8); }
    Buf argmax_out_, dummy_, part_;
    const bool prof_ = std::getenv("SAGUARO_IK2_METAL_PROF") != nullptr;
    std::map<std::string, std::pair<double, long>> prof_t_;
    double gpu_s_ = 0;
};

}  // namespace metal
}  // namespace ik2
