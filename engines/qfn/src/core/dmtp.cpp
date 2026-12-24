// src/core/dmtp.cpp - see include/saguaro_qfn/core/dmtp.hpp.  The loader's JSON / safetensors reading and the BF16 -> Q8_0 rounding come from
// the parked q36 port (saguaro/opus-qwen4-dflash q36_dflash_load.cpp); the round's structure is QFN's Dflash2Drafter.
#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/core/dmtp.hpp"
#include "saguaro_qfn/core/devnotes.hpp"

#include "saguaro_qfn/core/native_head.hpp"
#include "saguaro_qfn/core/on_device.hpp"
#include "saguaro_qfn/core/weights.hpp"
#include "saguaro_qfn/kernels/dflash2.hpp"
#include "saguaro_qfn/kernels/dmtp.hpp"
#include "saguaro_qfn/kernels/native_mmvq.hpp"
#include "saguaro_qfn/kernels/rdna_mall.hpp"   // SAGUARO_RDNA_MALL: the draft head is the hot set (mark_hot)
#include "saguaro_qfn/kernels/elementwise.hpp"
#include "saguaro_qfn/kernels/verify_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <stdexcept>
#include <thread>

namespace strata::core {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

bool mapped(size_t bytes, void** h, void** d) {
    if (strata::mem_route::routed_cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

// ---- a small JSON reader (config.json and the safetensors header)
struct J {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } k = Null;
    double n = 0;
    bool b = false;
    std::string s;
    std::vector<J> a;
    std::vector<std::pair<std::string, J>> o;
    const J* get(const std::string& key) const {
        for (const auto& kv : o)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
};

struct Parser {
    const char* p;
    const char* e;
    bool ok = true;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
    bool lit(const char* w) {
        const size_t n = std::strlen(w);
        if ((size_t) (e - p) >= n && std::memcmp(p, w, n) == 0) { p += n; return true; }
        return false;
    }
    std::string str() {
        std::string out;
        ++p;
        while (p < e && *p != '"') {
            if (*p == '\\' && p + 1 < e) {
                ++p;
                switch (*p) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'u': out += '?'; p += std::min<ptrdiff_t>(4, e - p - 1); break;
                    default: out += *p;
                }
                ++p;
            } else {
                out += *p++;
            }
        }
        if (p >= e) ok = false;
        else ++p;
        return out;
    }
    J val() {
        J v;
        ws();
        if (p >= e) { ok = false; return v; }
        if (*p == '{') {
            v.k = J::Obj;
            ++p;
            ws();
            if (p < e && *p == '}') { ++p; return v; }
            while (ok) {
                ws();
                if (p >= e || *p != '"') { ok = false; break; }
                std::string key = str();
                ws();
                if (p >= e || *p != ':') { ok = false; break; }
                ++p;
                v.o.emplace_back(std::move(key), val());
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == '}') { ++p; break; }
                ok = false;
            }
        } else if (*p == '[') {
            v.k = J::Arr;
            ++p;
            ws();
            if (p < e && *p == ']') { ++p; return v; }
            while (ok) {
                v.a.push_back(val());
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == ']') { ++p; break; }
                ok = false;
            }
        } else if (*p == '"') {
            v.k = J::Str;
            v.s = str();
        } else if (lit("true")) {
            v.k = J::Bool;
            v.b = true;
        } else if (lit("false")) {
            v.k = J::Bool;
        } else if (lit("null")) {
        } else {
            char* end = nullptr;
            v.n = std::strtod(p, &end);
            if (end == p) ok = false;
            v.k = J::Num;
            p = end;
        }
        return v;
    }
};

bool parse(const std::string& text, J& out) {
    Parser ps{text.data(), text.data() + text.size()};
    out = ps.val();
    return ps.ok;
}

bool slurp(const std::string& path, std::string& out) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char buf[65536];
    size_t k;
    while ((k = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, k);
    std::fclose(f);
    return true;
}

uint16_t f32_f16(float f) {   // round to nearest even, as the hardware conversion
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) return (uint16_t) (sign | 0x7c00u | (man ? 0x200u : 0));
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        man |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t h = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) ++h;
        return (uint16_t) (sign | h);
    }
    uint32_t h = ((uint32_t) exp << 10) | (man >> 13);
    const uint32_t rem = man & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
    return (uint16_t) (sign | h);
}

float bf16_f32(uint16_t h) {
    const uint32_t x = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

/// GGUF Q8_0 blocks (fp16 d, 32 int8) of rows x cols floats (cols a multiple of 32), ggml's rounding.
void quantize_q8_0(const float* src, int64_t rows, int64_t cols, uint8_t* out) {
    const int64_t nb = cols / 32;
    auto work = [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r)
            for (int64_t b = 0; b < nb; ++b) {
                const float* v = src + r * cols + b * 32;
                uint8_t* o = out + (r * nb + b) * 34;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
                const float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
                const uint16_t dh = f32_f16(d);
                o[0] = (uint8_t) (dh & 0xff);
                o[1] = (uint8_t) (dh >> 8);
                for (int i = 0; i < 32; ++i) o[2 + i] = (uint8_t) (int8_t) std::lround(v[i] * id);
            }
    };
    const int threads = (int) std::max<int64_t>(1, std::min<int64_t>(16, rows / 64));
    if (threads <= 1) { work(0, rows); return; }
    std::vector<std::thread> th;
    const int64_t per = (rows + threads - 1) / threads;
    for (int t = 0; t < threads; ++t) {
        const int64_t a = t * per, b = std::min(rows, a + per);
        if (a < b) th.emplace_back(work, a, b);
    }
    for (auto& t : th) t.join();
}

// the checkpoint on the host: BF16 tensors by name
struct Ckpt {
    struct T { std::vector<int64_t> shape; uint64_t off = 0, bytes = 0; };
    std::map<std::string, T> t;
    std::vector<uint8_t> data;
    const T* find(const std::string& n) const { auto it = t.find(n); return it == t.end() ? nullptr : &it->second; }
    std::vector<float> f32(const std::string& n) const {
        const T& x = t.at(n);
        std::vector<float> out(x.bytes / 2);
        const uint16_t* s = reinterpret_cast<const uint16_t*>(data.data() + x.off);
        for (size_t i = 0; i < out.size(); ++i) out[i] = bf16_f32(s[i]);
        return out;
    }
};

std::string lname(int l, const char* rest) { return "layers." + std::to_string(l) + "." + rest; }

// SAGUARO_DMTP_TRACE=<file> (checks only): every context push and every round with its inputs and outputs, for
// tools/qwen4_dmtp/dmtp_check.py (the numpy reference replays them: GPU proposals == reference per round).  Records, int32 words then floats:
//   1, pos0, n, taps[n][ntap * N]                                                    a context push
//   2, pos0, n_new, anchor, t1, taps[n_new][ntap * N], h_mtp[N], embeds[8][N], drafts[6], probs[6], rows[6][N]   a round
std::FILE* trace_file() {
    static std::FILE* f = [] {
        const char* e = std::getenv("SAGUARO_DMTP_TRACE");
        std::FILE* t = e != nullptr && e[0] != '\0' ? std::fopen(e, "wb") : nullptr;
        if (t != nullptr) { const int32_t hdr[2] = {0x54504d44 /* 'DMPT' */, 1}; std::fwrite(hdr, 4, 2, t); }
        return t;
    }();
    return f;
}

void trace_dev(std::FILE* f, const float* dev, size_t n) {
    std::vector<float> h(n);
    cudaMemcpy(h.data(), dev, n * 4, cudaMemcpyDeviceToHost);
    std::fwrite(h.data(), 4, n, f);
}

int env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' ? std::atoi(v) : dflt;
}

}  // namespace

DmtpDrafter::~DmtpDrafter() {
    if (device_ < 0) return;
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    for (cudaGraphExec_t& e : exec_)
        if (e) cudaGraphExecDestroy(e);
    auto fr = [](void* p) { if (p) strata::mem_route::routed_cudaFree(p); };
    fr(blob_); fr(d_meta_); fr(xq_); fr(xqp_); fr(xdp_); fr(rt_ctx_); fr(rt_blk_);
    for (int l = 0; l < kMaxLayers; ++l) { fr(kring_[l]); fr(vring_[l]); }
    float* fs[] = {fcy_, kc_, vc_, hmtp_, rlo_, res_, e_, x_, xn_, lo_, up_, mixed_, dyn_, q_, k_, v_, gate_, qn_, kblk_, ao_, o_, mg_, mu_, part_, fn_,
                   logits_, topval_, hsel_};
    for (float* p : fs) fr(p);
    fr(toptok_); fr(topscratch_);
    if (h_meta_) strata::mem_route::routed_cudaFreeHost(h_meta_);
    if (h_out_) strata::mem_route::routed_cudaFreeHost(h_out_);
    if (cs_) cudaStreamDestroy(cs_);
    if (ev_a_) cudaEventDestroy(ev_a_);
    if (ev_b_) cudaEventDestroy(ev_b_);
}

const DmtpDrafter::Tensor& DmtpDrafter::find(const std::string& name) const {
    for (const Tensor& t : tensors_)
        if (t.name == name) return t;
    throw std::runtime_error("dmtp: tensor " + name + " is missing");
}

const float* DmtpDrafter::f32(const std::string& name) const { return reinterpret_cast<const float*>(blob_ + find(name).off); }

int DmtpDrafter::window_rows() const {
    int w = 0;
    for (int l = 0; l < L_; ++l) w = std::max(w, window_[l]);
    return w;
}

int DmtpDrafter::chunks(int l) const { return (window_[l] + kRows + kernels::kDmChunk - 1) / kernels::kDmChunk; }

bool DmtpDrafter::load(const std::string& dir, int device, int full_window, std::string& err) {
    device_ = device;
    const OnDevice on_device(device_);
    // ---- config.json
    std::string text;
    if (!slurp(dir + "/config.json", text)) { err = "dmtp: cannot read " + dir + "/config.json"; return false; }
    J j;
    if (!parse(text, j) || j.k != J::Obj) { err = "dmtp: config.json does not parse"; return false; }
    const J* dc = j.get("dflash_config");
    if (!dc) { err = "dmtp: config.json has no dflash_config"; return false; }
    auto num = [](const J* o, const char* k, double dflt) { const J* v = o ? o->get(k) : nullptr; return v && v->k == J::Num ? v->n : dflt; };
    auto flag = [](const J* o, const char* k) { const J* v = o ? o->get(k) : nullptr; return v && v->k == J::Bool && v->b; };
    N_ = (int) num(&j, "hidden_size", 0);
    L_ = (int) num(&j, "num_hidden_layers", 0);
    NH_ = (int) num(&j, "num_attention_heads", 0);
    NKV_ = (int) num(&j, "num_key_value_heads", 0);
    HD_ = (int) num(&j, "head_dim", 0);
    I_ = (int) num(&j, "intermediate_size", 0);
    vocab_ = (int64_t) num(&j, "vocab_size", 0);
    eps_ = (float) num(&j, "rms_norm_eps", 1e-6);
    theta_ = (float) num(&j, "rope_theta", 1e7);
    const int sliding = (int) num(&j, "sliding_window", 0) - 1;   // HF's window counts the query itself
    HC_ = (int) num(dc, "hc_count", 0);
    LR_ = (int) num(dc, "hc_lowrank", 0);
    group_ = (int) num(dc, "conv_group_size", 0);
    rank_ = (int) num(dc, "selector_rank", 0);
    mask_token_ = (int) num(dc, "mask_token_id", -1);
    clip_mlp_ = (float) num(dc, "clip_mlp_output", 0.0);
    clip_attn_ = (float) num(dc, "clip_attn_output", 0.0);
    res_rank_ = (int) num(dc, "mtp_t1_residual_rank", 0);
    res_eps_ = (float) num(dc, "mtp_t1_residual_eps", eps_);
    consecutive_ = [&] { const J* m = dc->get("mask_mode"); return m && m->k == J::Str && m->s == "consecutive"; }();
    score_start_ = 1;
    if (const J* sq = dc->get("scored_query_slots"); sq && sq->k == J::Arr && !sq->a.empty()) score_start_ = (int) sq->a[0].n;
    score_start_ = env_int("SAGUARO_DMTP_SCORE_START", score_start_);   // research: which block rows the drafts are read from
    taps_.clear();
    if (const J* t = dc->get("target_layer_ids"); t && t->k == J::Arr)
        for (const J& v : t->a) taps_.push_back((int) v.n);
    std::vector<bool> full((size_t) std::max(L_, 0), false);
    if (const J* lt = j.get("layer_types"); lt && lt->k == J::Arr)
        for (size_t i = 0; i < lt->a.size() && i < full.size(); ++i) full[i] = lt->a[i].s == "full_attention";
    const J* zc = dc->get("zero_centered_gamma");
    const bool shape_ok = N_ == 2048 && HD_ == kernels::kDmHd && NKV_ == kernels::kDmKv && NH_ == kernels::kDmKv * kernels::kDmGqa && HC_ >= 1 &&
                          LR_ == 256 && I_ % 512 == 0 && rank_ == 256 && (int) num(dc, "selector_top_k", 0) == kernels::kDf2TopK &&
                          (int) num(dc, "block_size", 0) == kRows && (int) num(dc, "conv_kernel_size", 0) == 2 && group_ > 0 && N_ % group_ == 0 &&
                          L_ >= 1 && L_ <= kMaxLayers && taps_.size() == 5 && sliding > 0 && mask_token_ >= 0 && res_rank_ == 256 &&
                          (int) (num(&j, "partial_rotary_factor", 0) * HD_ + 0.5) == kernels::kDmRot && flag(dc, "use_hc") &&
                          flag(dc, "use_final_hc_mixer") && flag(dc, "use_attn_output_gate") && flag(zc, "block_norms") && flag(zc, "hidden_norm") &&
                          !flag(dc, "mtp_t1_residual_norm_zero_centered_gamma") && (int) num(dc, "dflash_proposal_token_count", 0) == kTail &&
                          score_start_ >= 0 && score_start_ + kTail <= kRows;
    if (!shape_ok) {
        err = "dmtp: " + dir + "/config.json is not the Qwen4-35B-A3B DMTP drafter this engine was written for (hidden 2048, head 256, "
              "2 K/V heads of 8, hc streams, rank-256 selector, block 8)";
        return false;
    }
    if (full_window <= 0) full_window = 8192;
    for (int l = 0; l < L_; ++l) {
        window_[l] = full[(size_t) l] ? full_window : sliding;
        slots_[l] = window_[l] + 2 * kRows;
    }
    // ---- model.safetensors
    Ckpt ck;
    {
        const std::string path = dir + "/model.safetensors";
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { err = "dmtp: cannot open " + path; return false; }
        std::unique_ptr<std::FILE, int (*)(std::FILE*)> fc(f, std::fclose);
        uint64_t hn = 0;
        if (std::fread(&hn, 8, 1, f) != 1 || hn > (64u << 20)) { err = "dmtp: " + path + " is not a safetensors file"; return false; }
        std::string hdr(hn, ' ');
        if (std::fread(hdr.data(), 1, hn, f) != hn) { err = "dmtp: the safetensors header is cut short"; return false; }
        J h;
        if (!parse(hdr, h) || h.k != J::Obj) { err = "dmtp: the safetensors header does not parse"; return false; }
        uint64_t end = 0;
        for (const auto& kv : h.o) {
            if (kv.first == "__metadata__") continue;
            const J* dt = kv.second.get("dtype");
            const J* sh = kv.second.get("shape");
            const J* of = kv.second.get("data_offsets");
            if (!dt || !sh || !of || of->a.size() != 2) { err = "dmtp: tensor " + kv.first + ": bad header entry"; return false; }
            if (dt->s != "BF16") { err = "dmtp: tensor " + kv.first + " is " + dt->s + " (BF16 expected)"; return false; }
            Ckpt::T t;
            int64_t cnt = 1;
            for (const J& d : sh->a) { t.shape.push_back((int64_t) d.n); cnt *= (int64_t) d.n; }
            t.off = (uint64_t) of->a[0].n;
            t.bytes = (uint64_t) of->a[1].n - t.off;
            if ((uint64_t) cnt * 2 != t.bytes) { err = "dmtp: tensor " + kv.first + ": size does not match its shape"; return false; }
            end = std::max(end, t.off + t.bytes);
            ck.t[kv.first] = t;
        }
        ck.data.resize(end);
        if (std::fread(ck.data.data(), 1, end, f) != end) { err = "dmtp: " + path + " is shorter than its header says"; return false; }
    }
    // ---- what the GPU holds: Q8_0 matrices (some padded / merged), folded f32 vectors, the BF16 codebooks
    struct Prep { std::string name, kind; int64_t rows, cols; std::vector<float> f; const uint8_t* raw = nullptr; uint64_t raw_bytes = 0; };
    std::vector<Prep> prep;
    std::string missing;
    auto has = [&](const std::string& n, std::vector<int64_t> shape) {
        const Ckpt::T* t = ck.find(n);
        if (!t || t->shape != shape) { if (missing.empty()) missing = n; return false; }
        return true;
    };
    // a matrix [rows][cols] -> Q8_0, with zero rows appended up to `rows_to` and zero columns up to `cols_to` (the GEMM's multiples)
    auto mat = [&](const std::string& name, const std::vector<std::string>& srcs, int64_t cols, int64_t rows_to, int64_t cols_to) {
        Prep p{name, "q8", rows_to, cols_to, {}};
        p.f.assign((size_t) (rows_to * cols_to), 0.0f);
        int64_t r0 = 0;
        for (const std::string& s : srcs) {
            const std::vector<float> v = ck.f32(s);
            const int64_t rows = (int64_t) v.size() / cols;
            for (int64_t r = 0; r < rows; ++r) std::memcpy(p.f.data() + (size_t) ((r0 + r) * cols_to), v.data() + (size_t) (r * cols), (size_t) cols * 4);
            r0 += rows;
        }
        prep.push_back(std::move(p));
    };
    auto vec = [&](const std::string& name, const std::string& src, float add) {
        Prep p{name, "f32", 1, 0, ck.f32(src)};
        for (float& x : p.f) x += add;
        p.cols = (int64_t) p.f.size();
        prep.push_back(std::move(p));
    };
    const int64_t G = N_ / group_, HCN = (int64_t) HC_ * N_, NT = (int64_t) taps_.size() * N_;
    const int64_t inj_rows = ((int64_t) LR_ + HC_ + 15) / 16 * 16;
    auto hc = [&](const std::string& pre, bool inject) {
        bool ok = has(pre + "hc_norm.weight", {HCN}) && has(pre + "input_mix_weight_down.weight", {LR_, HCN}) &&
                  has(pre + "input_mix_weight_up.weight", {HCN, LR_}) && (!inject || has(pre + "block_inject_weight.weight", {HC_, HCN}));
        if (!ok) return false;
        vec(pre + "hc_norm.weight", pre + "hc_norm.weight", 1.0f);   // zero-centred (GroupedGemmaRMSNorm)
        if (inject) mat(pre + "down_inject", {pre + "input_mix_weight_down.weight", pre + "block_inject_weight.weight"}, HCN, inj_rows, HCN);
        else mat(pre + "down_inject", {pre + "input_mix_weight_down.weight"}, HCN, LR_, HCN);
        mat(pre + "up", {pre + "input_mix_weight_up.weight"}, LR_, HCN, 512);
        return true;
    };
    bool ok = has("fc.weight", {N_, NT}) && has("hidden_norm.weight", {N_}) && has("candidate_selector.hidden_projection.weight", {rank_, N_}) &&
              has("candidate_selector.predecessor_codebook", {vocab_, rank_}) && has("candidate_selector.successor_codebook", {vocab_, rank_}) &&
              has("mtp_prefix_conditioner.norm.weight", {N_}) && has("mtp_prefix_conditioner.down_proj.weight", {res_rank_, N_}) &&
              has("mtp_prefix_conditioner.proj.weight", {N_, res_rank_});
    if (ok) {
        mat("fc.weight", {"fc.weight"}, NT, N_, NT);
        vec("hidden_norm.weight", "hidden_norm.weight", 1.0f);
        mat("candidate_selector.hidden_projection.weight", {"candidate_selector.hidden_projection.weight"}, N_, rank_, N_);
        vec("mtp_prefix_conditioner.norm.weight", "mtp_prefix_conditioner.norm.weight", 0.0f);
        mat("mtp_prefix_conditioner.down_proj.weight", {"mtp_prefix_conditioner.down_proj.weight"}, N_, res_rank_, N_);
        mat("mtp_prefix_conditioner.proj.weight", {"mtp_prefix_conditioner.proj.weight"}, res_rank_, N_, 512);
        for (const char* cb : {"candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"}) {
            const Ckpt::T& t = ck.t.at(cb);
            Prep p{cb, "bf16", vocab_, rank_, {}};
            p.raw = ck.data.data() + t.off;
            p.raw_bytes = t.bytes;
            prep.push_back(std::move(p));
        }
        ok = hc("hc_mixer.", false);
    }
    for (int l = 0; ok && l < L_; ++l) {
        const std::string sa = lname(l, "self_attn.");
        ok = hc(lname(l, "attn_hc."), true) && hc(lname(l, "mlp_hc."), true) &&
             has(lname(l, "attention_conv.base_kernel"), {2, 2, N_}) && has(lname(l, "mlp_conv.base_kernel"), {2, 2, N_}) &&
             has(lname(l, "attention_conv.kernel_projection.weight"), {4 * G, N_}) && has(lname(l, "mlp_conv.kernel_projection.weight"), {4 * G, N_}) &&
             has(sa + "q_proj.weight", {(int64_t) NH_ * HD_, N_}) && has(sa + "k_proj.weight", {(int64_t) NKV_ * HD_, N_}) &&
             has(sa + "v_proj.weight", {(int64_t) NKV_ * HD_, N_}) && has(sa + "output_gate_proj.weight", {(int64_t) NH_ * HD_, N_}) &&
             has(sa + "o_proj.weight", {N_, (int64_t) NH_ * HD_}) && has(sa + "q_norm.weight", {HD_}) && has(sa + "k_norm.weight", {HD_}) &&
             has(lname(l, "mlp.gate_proj.weight"), {I_, N_}) && has(lname(l, "mlp.up_proj.weight"), {I_, N_}) && has(lname(l, "mlp.down_proj.weight"), {N_, I_});
        if (!ok) break;
        for (const char* m : {"attention_conv.kernel_projection.weight", "mlp_conv.kernel_projection.weight", "self_attn.q_proj.weight",
                              "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.output_gate_proj.weight", "mlp.gate_proj.weight",
                              "mlp.up_proj.weight"})
            mat(lname(l, m), {lname(l, m)}, N_, ck.t.at(lname(l, m)).shape[0], N_);
        mat(lname(l, "self_attn.o_proj.weight"), {lname(l, "self_attn.o_proj.weight")}, (int64_t) NH_ * HD_, N_, (int64_t) NH_ * HD_);
        mat(lname(l, "mlp.down_proj.weight"), {lname(l, "mlp.down_proj.weight")}, I_, N_, I_);
        vec(lname(l, "attention_conv.base_kernel"), lname(l, "attention_conv.base_kernel"), 0.0f);
        vec(lname(l, "mlp_conv.base_kernel"), lname(l, "mlp_conv.base_kernel"), 0.0f);
        vec(sa + "q_norm.weight", sa + "q_norm.weight", 1.0f);   // Gemma norms (block_norms zero-centred)
        vec(sa + "k_norm.weight", sa + "k_norm.weight", 1.0f);
    }
    if (!ok) { err = "dmtp: " + dir + "/model.safetensors: tensor " + missing + " is missing or has another shape"; return false; }
    // ---- to the GPU
    uint64_t total = 0;
    for (Prep& p : prep) {
        Tensor t;
        t.name = p.name; t.kind = p.kind; t.rows = p.rows; t.cols = p.cols; t.off = total;
        t.bytes = p.kind == "q8" ? (uint64_t) (p.rows * p.cols) / 32 * 34 : p.kind == "f32" ? (uint64_t) p.cols * 4 : p.raw_bytes;
        total += (t.bytes + 255) & ~(uint64_t) 255;
        tensors_.push_back(t);
    }
    cudaError_t blob_alloc;
    {
        const strata::core::DeviceNote blob_note("the DMTP drafter's weights", total);
        blob_alloc = strata::mem_route::routed_cudaMalloc((void**) &blob_, total);
    }
    if (blob_alloc != cudaSuccess) { err = "dmtp: the drafter's weights do not fit in VRAM (" + std::to_string(total >> 20) + " MiB)"; return false; }
    vram_ += total;
    uint64_t max_bytes = 0;
    for (const Tensor& t : tensors_) max_bytes = std::max(max_bytes, t.bytes);
    uint8_t* tmp = nullptr;
    if (strata::mem_route::routed_cudaMalloc((void**) &tmp, max_bytes) != cudaSuccess) { err = "dmtp: upload scratch"; return false; }
    struct TmpFree { uint8_t* p; ~TmpFree() { strata::mem_route::routed_cudaFree(p); } } tmp_free{tmp};
    std::vector<uint8_t> blocks;
    for (size_t i = 0; i < prep.size(); ++i) {
        const Prep& p = prep[i];
        const Tensor& t = tensors_[i];
        cudaError_t ce;
        if (p.kind == "q8") {   // GGUF blocks -> the tiled qs plane at the tensor's offset, then the d plane (same total bytes)
            blocks.resize(t.bytes);
            quantize_q8_0(p.f.data(), p.rows, p.cols, blocks.data());
            ce = cudaMemcpy(tmp, blocks.data(), t.bytes, cudaMemcpyHostToDevice);
            if (ce == cudaSuccess) {
                kernels::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols, (int) t.cols, t.rows * t.cols / 32, nullptr);
                ce = cudaDeviceSynchronize();
            }
        } else if (p.kind == "f32") {
            ce = cudaMemcpy(blob_ + t.off, p.f.data(), t.bytes, cudaMemcpyHostToDevice);
        } else {
            ce = cudaMemcpy(blob_ + t.off, p.raw, t.bytes, cudaMemcpyHostToDevice);
        }
        if (ce != cudaSuccess) { err = std::string("dmtp: weight upload failed: ") + cudaGetErrorString(ce); return false; }
    }
    int prio_lo = 0, prio_hi = 0;
    cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    if (cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, prio_hi) != cudaSuccess) { err = "dmtp: stream"; return false; }
    if (const char* e = std::getenv("SAGUARO_DMTP_TIMING"); e && e[0] == '1') {
        timing_ = true;
        cudaEventCreate(&ev_a_);
        cudaEventCreate(&ev_b_);
    }
    return alloc(err);
}

bool DmtpDrafter::alloc(std::string& err) {
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        if (strata::mem_route::routed_cudaMalloc((void**) p, n * sizeof(T)) != cudaSuccess) return false;
        vram_ += n * sizeof(T);
        cudaMemset(*p, 0, n * sizeof(T));
        return true;
    };
    const size_t B = kRows, HCN = (size_t) HC_ * N_, QW = (size_t) NH_ * HD_, KW = (size_t) NKV_ * HD_, NT = taps_.size() * (size_t) N_;
    max_chunks_ = 0;
    for (int l = 0; l < L_; ++l) max_chunks_ = std::max(max_chunks_, chunks(l));
    const size_t kmax = std::max<size_t>(NT, HCN);
    bool ok = dev(&d_meta_, 32) && dev(&xq_, kernels::native_q8_1_bytes(N_, kRows) + 4096) && dev(&xqp_, kmax * B + 4096) && dev(&xdp_, kmax / 32 * B + 64) &&
              dev(&rt_ctx_, B * 64) && dev(&rt_blk_, B * 64) && dev(&fcy_, B * N_) && dev(&kc_, B * KW) && dev(&vc_, B * KW) && dev(&hmtp_, (size_t) N_) &&
              dev(&rlo_, (size_t) 256) && dev(&res_, (size_t) N_) && dev(&e_, B * N_) && dev(&x_, B * HCN) && dev(&xn_, B * HCN) && dev(&lo_, B * 512) &&
              dev(&up_, B * HCN) && dev(&mixed_, B * N_) && dev(&dyn_, B * 4 * (N_ / group_)) && dev(&q_, B * QW) && dev(&k_, B * KW) && dev(&v_, B * KW) &&
              dev(&gate_, B * QW) && dev(&qn_, B * QW) && dev(&kblk_, B * KW) && dev(&ao_, B * QW) && dev(&o_, B * N_) && dev(&mg_, B * I_) && dev(&mu_, B * I_) &&
              dev(&part_, (size_t) max_chunks_ * NH_ * kRows * (HD_ + 2)) && dev(&fn_, (size_t) kTail * N_) && dev(&topval_, (size_t) kTail * 16) &&
              dev(&toptok_, (size_t) kTail * 16) && dev(&hsel_, (size_t) kTail * rank_) &&
              dev(&topscratch_, (size_t) kTail * kernels::kDf2TopBlocks * kernels::kDf2TopK * 2);
    for (int l = 0; ok && l < L_; ++l) ok = dev(&kring_[l], (size_t) slots_[l] * KW) && dev(&vring_[l], (size_t) slots_[l] * KW);
    if (!ok) { err = "dmtp: the drafter's buffers do not fit in VRAM"; return false; }
    void* hd = nullptr;
    void* dd = nullptr;
    if (!mapped(32 * 4, &hd, &dd)) { err = "dmtp: mapped staging"; return false; }
    h_meta_ = (int32_t*) hd;
    m_meta_ = (int32_t*) dd;
    if (!mapped(64 * 4, &hd, &dd)) { err = "dmtp: mapped output"; return false; }
    h_out_ = (int32_t*) hd;
    out_tok_ = (int32_t*) dd;
    out_prob_ = (float*) dd + 16;
    return cudaDeviceSynchronize() == cudaSuccess;
}

bool DmtpDrafter::bind(EmbedFn embed, const void* head_w, int head_type, int64_t head_rows, const int32_t* vocab_dev, std::string& err) {
    const OnDevice on_device(device_);
    embed_ = std::move(embed);
    head_w_ = head_w;
    // SAGUARO_RDNA_MALL: the draft head is the hot set - its loads stay normal (rdna_mall.hpp)
    strata::kernels::rdna_mall::mark_hot(head_w);
    head_type_ = head_type;
    n_dvocab_ = head_rows;
    dvocab_ = vocab_dev;
    if ((n_dvocab_ + kernels::kDf2TopBlocks - 1) / kernels::kDf2TopBlocks > 4096) { err = "dmtp: the head has too many rows for the top-k"; return false; }
    if (logits_) { strata::mem_route::routed_cudaFree(logits_); logits_ = nullptr; }
    if (strata::mem_route::routed_cudaMalloc((void**) &logits_, (size_t) kTail * (size_t) n_dvocab_ * 4) != cudaSuccess) { err = "dmtp: the draft logits do not fit"; return false; }
    vram_ += (uint64_t) kTail * (uint64_t) n_dvocab_ * 4;
    bound_ = true;
    return true;
}

bool DmtpDrafter::bind(const WeightTable& wt, const void* head_w, int head_type, int64_t head_rows, const int32_t* vocab_dev, std::string& err) {
    const WeightRef* we = wt.find("token_embd.weight");
    if (we == nullptr) { err = "dmtp: token_embd.weight is missing"; return false; }
    EmbedFn embed = [we](const int32_t* tok, int n, float* out, cudaStream_t cs) {
        if (const NativeEmbed* ne = native_embed()) {
            ne->gather_dev(tok, n, out, cs);
        } else {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            kernels::embedding_gather_dev(codes, scales, offsets, tok, n, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                          (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), out, cs);
        }
    };
    if (!bind(embed, head_w, head_type, head_rows, vocab_dev, err)) return false;
    std::fprintf(stderr, "saguaro dmtp: candidates from a %lld-token head, drafter %.0f MiB of VRAM (context windows", (long long) n_dvocab_,
                 (double) vram_ / 1048576.0);
    for (int l = 0; l < L_; ++l) std::fprintf(stderr, " %d", window_[l]);
    std::fprintf(stderr, ")\n");
    return true;
}

void DmtpDrafter::gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols, cudaStream_t cs, const uint8_t* xq, const float* xd) {
    kernels::Df2Mat mats[3];
    int n = 0, n_in = 0;
    auto o = outs.begin();
    for (const char* name : names) {
        const Tensor& t = find(name);
        mats[n] = kernels::Df2Mat{blob_ + t.off, *o++, (int) t.rows};
        if (n == 0) n_in = (int) t.cols;
        ++n;
    }
    kernels::df2_gemm(mats, n, xq, xd, n_in, ncols, cs);
}

bool DmtpDrafter::record_context(const float* taps, int n, cudaStream_t cs, std::string& err) {
    using namespace kernels;
    try {
        const int tap_n = (int) taps_.size() * N_;
        dm_rope_table(d_meta_ + 0, n, theta_, rt_ctx_, cs);
        df2_quant_rows(taps, tap_n, n, xqp_, xdp_, cs);
        gemm({"fc.weight"}, {fcy_}, n, cs, xqp_, xdp_);
        df2_rms_quant(fcy_, f32("hidden_norm.weight"), nullptr, n, N_, eps_, xqp_, xdp_, cs);
        for (int l = 0; l < L_; ++l) {
            const std::string kp = lname(l, "self_attn.k_proj.weight"), vp = lname(l, "self_attn.v_proj.weight");
            gemm({kp.c_str(), vp.c_str()}, {kc_, vc_}, n, cs, xqp_, xdp_);
            dm_kv_ring(kc_, vc_, f32(lname(l, "self_attn.k_norm.weight")), d_meta_ + 0, rt_ctx_, kring_[l], vring_[l], slots_[l], n, eps_, cs);
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

// the hyper-connection read of `pre` over the block's x_: xn_ (normed streams), lo_ (the low-rank rows, the inject logits at +LR_), up_, and
// mixed_ with its planar quantization in xqp_ / xdp_
bool DmtpDrafter::hc_read(const std::string& pre, cudaStream_t cs) {
    using namespace kernels;
    const int B = kRows, HCN = HC_ * N_;
    const Tensor& di = find(pre + "down_inject");
    dm_hc_norm_quant(x_, f32(pre + "hc_norm.weight"), B, HC_, N_, eps_, xn_, xqp_, xdp_, cs);
    gemm({(pre + "down_inject").c_str()}, {lo_}, B, cs, xqp_, xdp_);
    dm_pad_quant(lo_, (int) di.rows, LR_, 512, 1, 1.0f / (float) HC_, B, xqp_, xdp_, cs);
    gemm({(pre + "up").c_str()}, {up_}, B, cs, xqp_, xdp_);
    dm_hc_mix(up_, xn_, 0, B, HC_, N_, mixed_, xqp_, xdp_, cs);
    (void) HCN;
    return true;
}

bool DmtpDrafter::record_block(cudaStream_t cs, std::string& err) {
    using namespace kernels;
    try {
        const int B = kRows, G4 = 4 * (N_ / group_), QW = NH_ * HD_, KW = NKV_ * HD_;
        dm_rope_table(d_meta_ + 8, B, theta_, rt_blk_, cs);
        embed_(d_meta_ + 24, B, e_, cs);
        // T1's residual: proj(down(RMSNorm(h_MTP)))
        df2_rms_quant(hmtp_, f32("mtp_prefix_conditioner.norm.weight"), nullptr, 1, N_, res_eps_, xqp_, xdp_, cs);
        gemm({"mtp_prefix_conditioner.down_proj.weight"}, {rlo_}, 1, cs, xqp_, xdp_);
        dm_pad_quant(rlo_, res_rank_, res_rank_, 512, 0, 1.0f, 1, xqp_, xdp_, cs);
        gemm({"mtp_prefix_conditioner.proj.weight"}, {res_}, 1, cs, xqp_, xdp_);
        dm_streams(e_, res_, x_, B, HC_, N_, cs);
        for (int l = 0; l < L_; ++l) {
            const std::string p = lname(l, "");
            const float* base_a = f32(p + "attention_conv.base_kernel");
            const float* base_m = f32(p + "mlp_conv.base_kernel");
            const int inj_ld = (int) find(p + "attn_hc.down_inject").rows;
            // ---- attention
            hc_read(p + "attn_hc.", cs);
            gemm({(p + "attention_conv.kernel_projection.weight").c_str()}, {dyn_}, B, cs, xqp_, xdp_);
            df2_conv_quant(mixed_, dyn_, G4, base_a, B, N_, group_, xqp_, xdp_, cs);
            gemm({(p + "self_attn.q_proj.weight").c_str(), (p + "self_attn.k_proj.weight").c_str(), (p + "self_attn.v_proj.weight").c_str()},
                 {q_, k_, v_}, B, cs, xqp_, xdp_);
            gemm({(p + "self_attn.output_gate_proj.weight").c_str()}, {gate_}, B, cs, xqp_, xdp_);
            dm_norm_rope(q_, QW, NH_, f32(p + "self_attn.q_norm.weight"), rt_blk_, qn_, B, eps_, cs);
            dm_norm_rope(k_, KW, NKV_, f32(p + "self_attn.k_norm.weight"), rt_blk_, kblk_, B, eps_, cs);
            dm_attention(qn_, kring_[l], vring_[l], kblk_, v_, KW, d_meta_ + 16, slots_[l], window_[l], chunks(l), part_, ao_, cs);
            dm_gate_quant(ao_, gate_, B, QW, xqp_, xdp_, cs);
            gemm({(p + "self_attn.o_proj.weight").c_str()}, {o_}, B, cs, xqp_, xdp_);
            // the attention read's inject logits are still in lo_ + LR_ (the projections above wrote other buffers)
            dm_conv_combine(o_, dyn_ + G4 / 2, G4, base_a + 2 * N_, group_, clip_attn_, lo_ + LR_, inj_ld, x_, B, HC_, N_, cs);
            // ---- MLP
            hc_read(p + "mlp_hc.", cs);
            gemm({(p + "mlp_conv.kernel_projection.weight").c_str()}, {dyn_}, B, cs, xqp_, xdp_);
            df2_conv_quant(mixed_, dyn_, G4, base_m, B, N_, group_, xqp_, xdp_, cs);
            gemm({(p + "mlp.gate_proj.weight").c_str(), (p + "mlp.up_proj.weight").c_str()}, {mg_, mu_}, B, cs, xqp_, xdp_);
            df2_swiglu_quant(mg_, mu_, B, I_, xqp_, xdp_, cs);
            gemm({(p + "mlp.down_proj.weight").c_str()}, {o_}, B, cs, xqp_, xdp_);
            dm_conv_combine(o_, dyn_ + G4 / 2, G4, base_m + 2 * N_, group_, clip_mlp_, lo_ + LR_, inj_ld, x_, B, HC_, N_, cs);
        }
        // ---- the final mixer (no inject), rows score_start .. + kTail -> fn_ and its planar quantization
        dm_hc_norm_quant(x_, f32("hc_mixer.hc_norm.weight"), B, HC_, N_, eps_, xn_, xqp_, xdp_, cs);
        gemm({"hc_mixer.down_inject"}, {lo_}, B, cs, xqp_, xdp_);
        dm_pad_quant(lo_, LR_, LR_, 512, 1, 1.0f / (float) HC_, B, xqp_, xdp_, cs);
        gemm({"hc_mixer.up"}, {up_}, B, cs, xqp_, xdp_);
        dm_hc_mix(up_, xn_, score_start_, kTail, HC_, N_, fn_, xqp_, xdp_, cs);
        native_quantize_q8_1(fn_, xq_, N_, kTail, cs);
        native_mmvq(head_type_, head_w_, xq_, logits_, N_, (int) n_dvocab_, kTail, cs);
        df2_topk(logits_, (int) n_dvocab_, dvocab_, kTail, topscratch_, topval_, toptok_, cs);
        gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, kTail, cs, xqp_, xdp_);
        df2_select(hsel_, topval_, toptok_, reinterpret_cast<const uint16_t*>(blob_ + find("candidate_selector.predecessor_codebook").off),
                   reinterpret_cast<const uint16_t*>(blob_ + find("candidate_selector.successor_codebook").off), rank_, kTail, d_meta_ + 18, out_tok_,
                   out_prob_, cs);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool DmtpDrafter::capture(int n, const float* taps, std::string& err) {
    if (exec_[n]) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "dmtp: begin capture"; return false; }
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
    bool ok = record_context(taps, n, cs_, err);
    if (ok) ok = record_block(cs_, err);
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) { if (graph) cudaGraphDestroy(graph); return false; }
    if (ce != cudaSuccess || cudaGraphInstantiate(&exec_[n], graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("dmtp: capture: ") + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphDestroy(graph);
    cudaGraphUpload(exec_[n], cs_);
    cudaStreamSynchronize(cs_);
    return true;
}

bool DmtpDrafter::prepare(const float* taps, std::string& err) {
    if (!bound_) { err = "dmtp: not bound"; return false; }
    if (std::getenv("SAGUARO_DMTP_NOGRAPH") != nullptr) return true;
    const OnDevice on_device(device_);
    for (int i = 0; i < 32; ++i) h_meta_[i] = 0;
    for (int i = 0; i < 8; ++i) h_meta_[i] = i;
    for (int n = 1; n <= kRows; ++n)
        if (!capture(n, taps, err)) return false;
    graph_taps_ = taps;
    return true;
}

bool DmtpDrafter::context(const float* taps, int64_t n, int64_t pos0, std::string& err) {
    const OnDevice on_device(device_);
    const int tap_n = (int) taps_.size() * N_;
    if (ring_hi_ != pos0) ring_lo_ = pos0;   // a gap (or a new conversation): the ring starts over here
    for (int64_t r0 = 0; r0 < n; r0 += kRows) {
        const int m = (int) std::min<int64_t>(kRows, n - r0);
        for (int i = 0; i < m; ++i) h_meta_[i] = (int32_t) (pos0 + r0 + i);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        if (!record_context(taps + (size_t) r0 * (size_t) tap_n, m, cs_, err)) return false;
        if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dmtp: ") + cudaGetErrorString(cudaGetLastError()); return false; }
        if (std::FILE* f = trace_file()) {
            const int32_t rec[3] = {1, (int32_t) (pos0 + r0), m};
            std::fwrite(rec, 4, 3, f);
            trace_dev(f, taps + (size_t) r0 * (size_t) tap_n, (size_t) m * (size_t) tap_n);
        }
    }
    ring_hi_ = pos0 + n;
    return true;
}

bool DmtpDrafter::draft(const float* taps, int n_new, int64_t pos0, int32_t anchor, int32_t t1, const float* h_mtp, int32_t* drafts, float* probs,
                        std::string& err) {
    if (!bound_) { err = "dmtp: not bound"; return false; }
    if (n_new < 1 || n_new > kRows) { err = "dmtp: draft rows out of range"; return false; }
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    static const bool nograph = std::getenv("SAGUARO_DMTP_NOGRAPH") != nullptr;
    if (graph_taps_ != nullptr && graph_taps_ != taps) { err = "dmtp: the taps buffer moved after capture"; return false; }
    if (!nograph && !exec_[n_new]) {
        for (int i = 0; i < 8; ++i) h_meta_[i] = (int32_t) (pos0 + i);
        if (!capture(n_new, taps, err)) return false;
        graph_taps_ = taps;
    }
    if (ring_hi_ != pos0) ring_lo_ = pos0;   // a gap: the ring starts over
    const int64_t s = pos0 + n_new;
    for (int i = 0; i < 8; ++i) { h_meta_[i] = (int32_t) (pos0 + std::min(i, n_new - 1)); h_meta_[8 + i] = (int32_t) (s + i); }
    h_meta_[16] = (int32_t) s;
    h_meta_[17] = (int32_t) std::max<int64_t>(ring_lo_, 0);
    h_meta_[18] = t1;
    h_meta_[24] = anchor;
    for (int i = 1; i < 8; ++i) h_meta_[24 + i] = mask_token_ + (consecutive_ ? i - 1 : 0);
    h_meta_[25] = t1;
    for (int i = 0; i < kTail; ++i) ((volatile int32_t*) h_out_)[i] = -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (cudaMemcpyAsync(hmtp_, h_mtp, (size_t) N_ * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) { err = "dmtp: the MTP hidden's copy"; return false; }
    if (timing_) cudaEventRecord(ev_a_, cs_);
    if (nograph) {
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        if (!record_context(taps, n_new, cs_, err) || !record_block(cs_, err)) return false;
    } else if (cudaGraphLaunch(exec_[n_new], cs_) != cudaSuccess) {
        err = std::string("dmtp draft: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (timing_) cudaEventRecord(ev_b_, cs_);
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dmtp draft: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    for (int i = 0; i < kTail; ++i) {
        drafts[i] = ((volatile int32_t*) h_out_)[i];
        if (probs) probs[i] = ((volatile float*) h_out_)[16 + i];
    }
    if (std::FILE* f = trace_file()) {
        const int tap_n = (int) taps_.size() * N_;
        const int32_t rec[5] = {2, (int32_t) pos0, n_new, anchor, t1};
        std::fwrite(rec, 4, 5, f);
        trace_dev(f, taps, (size_t) n_new * (size_t) tap_n);
        trace_dev(f, hmtp_, (size_t) N_);
        trace_dev(f, e_, (size_t) kRows * (size_t) N_);
        int32_t dd[kTail];
        float pp[kTail];
        for (int i = 0; i < kTail; ++i) { dd[i] = ((volatile int32_t*) h_out_)[i]; pp[i] = ((volatile float*) h_out_)[16 + i]; }
        std::fwrite(dd, 4, kTail, f);
        std::fwrite(pp, 4, kTail, f);
        trace_dev(f, fn_, (size_t) kTail * (size_t) N_);
        std::fflush(f);
    }
    if (timing_) {
        float ms = 0;
        if (cudaEventElapsedTime(&ms, ev_a_, ev_b_) == cudaSuccess) ms_gpu += ms;
    }
    ring_hi_ = s;
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

bool DmtpDrafter::debug_rows(std::vector<float>& rows, std::string& err) {
    rows.resize((size_t) kTail * (size_t) N_);
    if (cudaMemcpy(rows.data(), fn_, rows.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "dmtp: debug copy"; return false; }
    return true;
}

}  // namespace strata::core
