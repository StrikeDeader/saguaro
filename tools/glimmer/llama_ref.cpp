// llama.cpp CPU reference for the Muse Glimmer goldens (GL0.1, llama.cpp 3cf03257, MIT): decode explicit token
// ids, write the logits, the head chain (raw head output, scaled logits, softcapped output) and every named graph
// seam to one GLD1 file. Built by tools/glimmer/goldens.py against a CPU-only llama.cpp build.
//
//   llama_ref <model.gguf> <out.gld> --tokens 1,2,3 [--threads N] [--ubatch N]
//   llama_ref --check-dflash <target.gguf> <drafter.gguf> [--threads N]
//   llama_ref --dflash-golden <target.gguf> <drafter.gguf> <out.gld> --tokens 1,2,3 --mask M [--threads N]
//
// Single sequence, positions 0..T-1 (llama_batch_get_one), flash attention off, F32 KV: the graph runs the plain
// CPU path the numpy reference mirrors. Seams come from the cb dump; the head chain is walked from result_output's
// src pointers (scale(cap) -> tanh -> scale(1/cap) -> scale(logit_scale) -> head mm).
//
// --dflash-golden (GL0.7): the trunk prefills with its target layers' input embeddings extracted (the taps),
// the drafter's context injects them at the committed positions, then decodes the noise block [anchor, mask *
// (block - 1)] and the walk over the selector lattice runs - speculative.cpp's dflash2 path transcribed. The
// drafter's cb-named seams (result_norm, result_output, dflash2_lattice) are captured under a "dflash." prefix.
#include "llama.h"
#include "llama-ext.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct Rec {
    uint32_t dtype;                 // 0 f32, 1 i32
    std::vector<uint64_t> dims;     // numpy order
    std::vector<char> data;
};
static std::map<std::string, Rec> g_out;

static void put_f32(const std::string& name, const float* p, std::vector<uint64_t> dims) {
    size_t n = 1;
    for (auto d : dims) n *= d;
    Rec r{0, dims, std::vector<char>(n * 4)};
    memcpy(r.data.data(), p, n * 4);
    g_out[name] = std::move(r);
}

static void put_tensor(const std::string& name, const struct ggml_tensor* t) {
    if (!t->data || t->type != GGML_TYPE_F32) return;
    std::vector<uint64_t> dims;
    for (int i = 3; i >= 0; --i)
        if (t->ne[i] > 1 || dims.empty() || i == 0) dims.push_back((uint64_t)t->ne[i]);
    size_t n = (size_t)(t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]);
    Rec r{0, dims, std::vector<char>(n * 4)};
    char* dst = r.data.data();
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                const char* row = (const char*)t->data + i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1];
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0, dst += 4) memcpy(dst, row + i0 * t->nb[0], 4);
            }
    g_out[name] = std::move(r);
}

static void put_i32(const std::string& name, const int32_t* p, std::vector<uint64_t> dims) {
    size_t n = 1;
    for (auto d : dims) n *= d;
    Rec r{1, dims, std::vector<char>(n * 4)};
    memcpy(r.data.data(), p, n * 4);
    g_out[name] = std::move(r);
}

// The dflash-golden mode prefixes every captured seam with "dflash." (the trunk's and the drafter's graphs
// name their final norms alike) and captures only the drafter's three named output nodes.
static std::string g_prefix;

static bool keep_dflash_node(const char* name) {
    // the drafter's whole cb surface (the injection path's and the block's), so a parity mismatch can be
    // localized seam by seam; make() commits the focused subset
    static const char* prefixes[] = {"result_norm", "result_output", "dflash2_lattice", "inp_noise_embd",
                                     "inp_g_embeddings", "noise_norm", "attn_conv_in", "attn_conv_out",
                                     "ffn_inp", "ffn_norm", "ffn_conv_in", "ffn_out", "ffn_conv_out",
                                     "l_out", "Kcur_injected", "Vcur_injected", "Qcur", "Kcur", "Vcur"};
    for (const char* p : prefixes)
        if (strncmp(name, p, strlen(p)) == 0) return true;
    return false;
}

static bool keep_node(const char* name) {
    static const char* prefixes[] = {"embd_norm", "attn_norm-", "attn_gate_proj-", "Qcur_normed-", "Kcur_normed-",
                                     "Qcur_rope-", "Kcur_rope-", "attn_out-", "attn_gate_sig-", "attn_gated-",
                                     "attn_o_proj-", "attn_post_norm-", "ffn_inp-", "ffn_norm-", "ffn_out-",
                                     "ffn_post_norm-", "l_out-", "result_norm", "result_output"};
    for (const char* p : prefixes)
        if (strncmp(name, p, strlen(p)) == 0) return true;
    return false;
}

// The head chain (head mm -> scale(logit_scale) -> scale(1/cap) -> tanh -> scale(cap) = result_output) is a dead
// linear chain: the graph allocator gives its nodes one shared buffer, so the intermediate values exist only while
// the chain computes. With a callback set the scheduler computes in ranges that end at "need" nodes and calls the
// answer callback at each range end, so the ask phase marks the two wanted nodes (the head mm is the only MUL_MAT
// whose src[0] is output.weight; the next anonymous node is scale(logit_scale)) and the answer phase picks them
// out by pointer.
static const struct ggml_tensor* g_head_mm = nullptr;
static const struct ggml_tensor* g_head_scaled = nullptr;
static bool g_want_scaled = false;

static bool is_anon(const struct ggml_tensor* t) { return strncmp(t->name, "node_", 5) == 0; }

static bool eval_cb(struct ggml_tensor* t, bool ask, void*) {
    if (ask) {
        if (is_anon(t)) {
            if (!g_prefix.empty()) return false;   // the dflash mode captures named nodes only
            if (t->op == GGML_OP_MUL_MAT && t->src[0] && t->src[0]->name[0] &&
                strcmp(t->src[0]->name, "output.weight") == 0) {
                g_head_mm = t;
                g_want_scaled = true;
                return true;
            }
            if (g_want_scaled) {
                g_head_scaled = t;
                g_want_scaled = false;
                return true;
            }
            return false;
        }
        return g_prefix.empty() ? keep_node(t->name) : keep_dflash_node(t->name);
    }
    if (!g_prefix.empty()) {
        if (!is_anon(t)) {
            std::string n = t->name;
            if (n == "dflash2_lattice") n = "lattice";   // the golden's seam name for the packed rows
            put_tensor(g_prefix + n, t);
        }
        return true;
    }
    if (t == g_head_mm) { put_tensor("logits_head", t); return true; }
    if (t == g_head_scaled) { put_tensor("logits_scaled", t); return true; }
    if (!is_anon(t)) put_tensor(t->name, t);
    return true;
}

static void write_gld(const char* path) {
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
    fwrite("GLD1", 1, 4, f);
    uint32_t n = (uint32_t)g_out.size();
    fwrite(&n, 4, 1, f);
    for (auto& [name, r] : g_out) {
        uint32_t l = (uint32_t)name.size(), nd = (uint32_t)r.dims.size();
        fwrite(&l, 4, 1, f);
        fwrite(name.data(), 1, l, f);
        fwrite(&r.dtype, 4, 1, f);
        fwrite(&nd, 4, 1, f);
        fwrite(r.dims.data(), 8, nd, f);
        fwrite(r.data.data(), 1, r.data.size(), f);
    }
    fclose(f);
}

static llama_context_params base_cparams(int n_tok, int ubatch, int threads, bool with_cb = true) {
    auto cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)std::max(4096, n_tok);
    cp.n_batch = (uint32_t)n_tok;
    cp.n_ubatch = (uint32_t)(ubatch > 0 ? std::min(ubatch, n_tok) : n_tok);
    cp.n_seq_max = 1;
    cp.n_threads = (uint32_t)threads;
    cp.n_threads_batch = (uint32_t)threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.rope_freq_scale = 1.0f;
    cp.yarn_ext_factor = 0.0f;
    cp.yarn_attn_factor = 1.0f;
    if (with_cb) cp.cb_eval = eval_cb;
    return cp;
}

static int run_trunk(const char* model_path, const char* out_path, std::vector<llama_token>& toks,
                     int ubatch, int threads) {
    const int T = (int)toks.size();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model* model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const int V = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_context* ctx = llama_init_from_model(model, base_cparams(T, ubatch, threads));
    if (!ctx) { fprintf(stderr, "context creation failed\n"); return 1; }
    llama_batch b = llama_batch_get_one(toks.data(), T);
    std::vector<int8_t> want_logits((size_t)T, 1);   // this llama.cpp outputs only the last token when logits is NULL
    b.logits = want_logits.data();
    if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
    std::vector<float> logits((size_t)T * V);
    for (int i = 0; i < T; ++i) memcpy(&logits[(size_t)i * V], llama_get_logits_ith(ctx, i), (size_t)V * 4);
    put_f32("logits", logits.data(), {(uint64_t)T, (uint64_t)V});
    write_gld(out_path);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}

static int check_dflash(const char* target_path, const char* dflash_path, int threads) {
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model* tm = llama_model_load_from_file(target_path, mp);
    if (!tm) { fprintf(stderr, "target model load failed\n"); return 1; }
    llama_context* tc = llama_init_from_model(tm, base_cparams(16, 0, threads));
    if (!tc) { fprintf(stderr, "target context creation failed\n"); return 1; }
    llama_model* dm = llama_model_load_from_file(dflash_path, mp);
    if (!dm) { fprintf(stderr, "dflash model load failed\n"); return 1; }
    auto cp = base_cparams(16, 0, threads);
    cp.ctx_other = tc;
    try {
        llama_context* dc = llama_init_from_model(dm, cp);
        if (!dc) { fprintf(stderr, "dflash context creation failed\n"); return 1; }
        printf("dflash context ok\n");
        llama_free(dc);
    } catch (const std::exception& e) {
        fprintf(stderr, "dflash context creation threw: %s\n", e.what());
        return 1;
    }
    llama_model_free(dm);
    llama_free(tc);
    llama_model_free(tm);
    return 0;
}

// The DFlash-2 golden (GL0.7): the trunk prefills with its target layers' input embeddings extracted (the
// taps - muse-glimmer.cpp registers t_layer_inp[il] = inpL, the residual stream entering the layer), the
// drafter's context injects them at the committed positions, then decodes the noise block [anchor, mask *
// (block - 1)] at positions T .. T + block - 1.  The walk over the selector lattice is speculative.cpp's
// dflash2 path transcribed: the predecessor of position i is the token position i - 1 picked, position 1
// reads the anchor's degenerate column, ties to the first max.  Records: the trunk tokens, the drafter's
// result_norm / result_output / lattice seams (cb-dumped under "dflash."), the proposals and the round's
// parameters (the mask token included - the tiny vocab has no <mask>, so the caller names one).
static int dflash_golden(const char* target_path, const char* dflash_path, const char* out_path,
                         const std::vector<llama_token>& toks, int mask_tok, int threads) {
    const int T = (int)toks.size();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model* tm = llama_model_load_from_file(target_path, mp);
    if (!tm) { fprintf(stderr, "target model load failed\n"); return 1; }
    llama_context* tc = llama_init_from_model(tm, base_cparams(T + 32, 0, threads, false));
    if (!tc) { fprintf(stderr, "target context creation failed\n"); return 1; }
    llama_model* dm = llama_model_load_from_file(dflash_path, mp);
    if (!dm) { fprintf(stderr, "dflash model load failed\n"); return 1; }

    const int32_t* tlayer_ids = llama_model_target_layer_ids(dm);
    const uint32_t n_tlayer = llama_model_target_layer_ids_n(dm);
    const int top_k = llama_model_dflash_selector_top_k(dm);
    const int n_embd_dec = llama_model_n_embd(dm);
    const int n_embd_tgt = llama_model_n_embd(tm);
    if (n_tlayer == 0 || top_k <= 0) { fprintf(stderr, "the drafter names no target layers / selector\n"); return 1; }
    char buf[64] = {};
    int block_size = 16;
    if (llama_model_meta_val_str(dm, "dflash.block_size", buf, sizeof(buf)) >= 0) block_size = std::atoi(buf);
    bool causal = false;
    if (llama_model_meta_val_str(dm, "dflash.attention.causal", buf, sizeof(buf)) >= 0)
        causal = std::strcmp(buf, "true") == 0;
    const int n_embd_enc = (int)n_tlayer * n_embd_tgt;

    for (uint32_t k = 0; k < n_tlayer; ++k) llama_set_embeddings_layer_inp(tc, (uint32_t)tlayer_ids[k], true);

    llama_batch b = llama_batch_get_one((llama_token*)toks.data(), T);
    if (llama_decode(tc, b) != 0) { fprintf(stderr, "trunk decode failed\n"); return 1; }

    std::vector<float> taps((size_t)T * n_embd_enc);
    for (uint32_t k = 0; k < n_tlayer; ++k) {
        const float* src = llama_get_embeddings_layer_inp(tc, (uint32_t)tlayer_ids[k]);
        if (!src) { fprintf(stderr, "target layer %d input not extracted\n", tlayer_ids[k]); return 1; }
        for (int i = 0; i < T; ++i)
            memcpy(&taps[(size_t)i * n_embd_enc + (size_t)k * n_embd_tgt],
                   src + (size_t)i * n_embd_tgt, (size_t)n_embd_tgt * 4);
    }

    g_prefix = "dflash.";
    auto cp = base_cparams(T + block_size + 8, 0, threads, true);
    cp.ctx_other = tc;
    llama_context* dc = llama_init_from_model(dm, cp);
    if (!dc) { fprintf(stderr, "dflash context creation failed\n"); return 1; }
    llama_set_embeddings_nextn(dc, true, /*masked*/ false);
    llama_set_causal_attn(dc, causal);

    // the committed rows' features into the drafter's cache, at the target positions
    {
        llama_batch ib = llama_batch_init(T, n_embd_enc, 1);
        ib.n_tokens = T;
        memcpy(ib.embd, taps.data(), (size_t)T * n_embd_enc * 4);
        for (int i = 0; i < T; ++i) {
            ib.pos[i] = i;
            ib.n_seq_id[i] = 1;
            ib.seq_id[i][0] = 0;
            ib.logits[i] = 0;
        }
        if (llama_decode(dc, ib) != 0) { fprintf(stderr, "inject decode failed\n"); return 1; }
        llama_batch_free(ib);
    }

    // the noise block: the anchor (the last committed token) then the masks
    const int anchor = toks[T - 1];
    const int pos0 = T;
    {
        llama_batch nb = llama_batch_init(block_size, 0, 1);
        nb.n_tokens = block_size;
        for (int i = 0; i < block_size; ++i) {
            nb.token[i] = i == 0 ? (llama_token)anchor : (llama_token)mask_tok;
            nb.pos[i] = pos0 + i;
            nb.n_seq_id[i] = 1;
            nb.seq_id[i][0] = 0;
            nb.logits[i] = 0;
        }
        if (llama_decode(dc, nb) != 0) { fprintf(stderr, "block decode failed\n"); return 1; }
        llama_batch_free(nb);
    }

    const float* lattice = llama_get_embeddings_nextn(dc);
    if (!lattice) { fprintf(stderr, "the selector produced no lattice\n"); return 1; }
    std::vector<int32_t> proposals((size_t)block_size - 1, -1);
    int32_t predecessor = 0;
    for (int i = 1; i < block_size; ++i) {
        const float* row = lattice + (size_t)i * n_embd_dec;
        const float* scores = row + top_k + (size_t)predecessor * top_k;
        int pick = 0;
        for (int k = 1; k < top_k; ++k)
            if (scores[k] > scores[pick]) pick = k;
        predecessor = pick;
        proposals[(size_t)i - 1] = row[pick];
    }

    put_i32("dflash.tokens", (const int32_t*)toks.data(), {(uint64_t)T});
    put_i32("dflash.proposals", proposals.data(), {(uint64_t)(block_size - 1)});
    put_i32("dflash.mask", &mask_tok, {1});
    put_i32("dflash.anchor", &anchor, {1});
    put_i32("dflash.pos0", &pos0, {1});
    put_i32("dflash.block_size", &block_size, {1});
    put_i32("dflash.top_k", &top_k, {1});
    const int causal_i = causal ? 1 : 0;
    put_i32("dflash.causal", &causal_i, {1});
    put_i32("dflash.target_layers", tlayer_ids, {n_tlayer});
    write_gld(out_path);

    llama_free(dc);
    llama_model_free(dm);
    llama_free(tc);
    llama_model_free(tm);
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && strcmp(argv[1], "--dflash-golden") == 0) {
        if (argc < 6) {
            fprintf(stderr,
                    "usage: %s --dflash-golden target.gguf drafter.gguf out.gld --tokens a,b,c --mask M [--threads N]\n",
                    argv[0]);
            return 2;
        }
        std::vector<llama_token> toks;
        int mask = -1, threads = 1;
        for (int i = 5; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--tokens" && i + 1 < argc) {
                for (char* s = strtok(argv[++i], ","); s; s = strtok(nullptr, ",")) toks.push_back((llama_token)atoi(s));
            } else if (a == "--mask" && i + 1 < argc) mask = atoi(argv[++i]);
            else if (a == "--threads" && i + 1 < argc) threads = atoi(argv[++i]);
            else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
        }
        if ((int)toks.size() < 2 || mask < 0) { fprintf(stderr, "need at least 2 tokens and --mask M\n"); return 2; }
        return dflash_golden(argv[2], argv[3], argv[4], toks, mask, threads);
    }
    if (argc >= 2 && strcmp(argv[1], "--check-dflash") == 0) {
        if (argc < 4) { fprintf(stderr, "usage: %s --check-dflash target.gguf drafter.gguf [--threads N]\n", argv[0]); return 2; }
        int threads = 1;
        for (int i = 3; i < argc; ++i)
            if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        return check_dflash(argv[2], argv[3], threads);
    }
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.gguf out.gld --tokens a,b,c [--threads N] [--ubatch N]\n", argv[0]);
        return 2;
    }
    std::vector<llama_token> toks;
    int ubatch = 0, threads = 1;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--tokens" && i + 1 < argc) {
            for (char* s = strtok(argv[++i], ","); s; s = strtok(nullptr, ",")) toks.push_back((llama_token)atoi(s));
        } else if (a == "--threads" && i + 1 < argc) threads = atoi(argv[++i]);
        else if (a == "--ubatch" && i + 1 < argc) ubatch = atoi(argv[++i]);
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if ((int)toks.size() < 2) { fprintf(stderr, "need at least 2 tokens\n"); return 2; }
    return run_trunk(argv[1], argv[2], toks, ubatch, threads);
}