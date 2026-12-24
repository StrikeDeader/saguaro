// llama.cpp CPU reference for the NemoChonk goldens (llama.cpp 3ea58b12, MIT): decode explicit token ids, write
// the logits, the trunk's nextn rows, the named graph nodes and (with --mtp) the MTP head's logits and rows to
// one NCG1 file. Built by tools/nemochonk/goldens.py against a CPU-only llama.cpp build.
//
//   llama_ref <model.gguf> <out.ncg> --tokens 1,2,3 [--ubatch N] [--threads N] [--mtp] [--dump]
#include "llama.h"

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
static bool g_dump = false;
static std::string g_prefix = "";

static void put_f32(const std::string& name, const float* p, std::vector<uint64_t> dims) {
    size_t n = 1;
    for (auto d : dims) n *= d;
    Rec r{0, dims, std::vector<char>(n * 4)};
    memcpy(r.data.data(), p, n * 4);
    g_out[name] = std::move(r);
}

static bool keep_node(const char* name) {
    static const char* prefixes[] = {"attn_norm-", "l_out-", "result_norm", "result_output", "indexer_score-",
                                     "indexer_top_k-", "attn_output-", "kqv_out-", "ffn_moe_topk-",
                                     "ffn_moe_weights_scaled-", "conv_input-", "new_state-", "ffn_moe_probs-"};
    for (const char* p : prefixes)
        if (strncmp(name, p, strlen(p)) == 0) return true;
    return false;
}

static bool eval_cb(struct ggml_tensor* t, bool ask, void*) {
    if (ask) return g_dump && t->name[0] && keep_node(t->name);
    if (!t->data || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32)) return true;
    std::vector<uint64_t> dims;
    for (int i = 3; i >= 0; --i)
        if (t->ne[i] > 1 || !dims.empty() || i == 0) dims.push_back((uint64_t)t->ne[i]);
    size_t n = (size_t)(t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]);
    Rec r{t->type == GGML_TYPE_I32 ? 1u : 0u, dims, std::vector<char>(n * 4)};
    char* dst = r.data.data();
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                const char* row = (const char*)t->data + i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1];
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0, dst += 4) memcpy(dst, row + i0 * t->nb[0], 4);
            }
    g_out[g_prefix + t->name] = std::move(r);
    return true;
}

static void write_ncg(const char* path) {
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
    fwrite("NCG1", 1, 4, f);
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

static llama_context* make_ctx(llama_model* m, int n_tok, int ubatch, int threads, llama_context_type type,
                               llama_context* other) {
    auto cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)std::max(4096, (n_tok + 255) / 256 * 256);
    cp.n_batch = (uint32_t)n_tok;
    cp.n_ubatch = (uint32_t)ubatch;
    cp.n_seq_max = 1;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.ctx_type = type;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.cb_eval = eval_cb;
    cp.ctx_other = other;
    llama_context* c = llama_init_from_model(m, cp);
    if (!c) { fprintf(stderr, "context creation failed\n"); exit(1); }
    return c;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.gguf out.ncg --tokens a,b,c [--ubatch N] [--threads N] [--mtp] [--dump]\n", argv[0]);
        return 2;
    }
    std::vector<llama_token> toks;
    int ubatch = 0, threads = 16;
    bool mtp = false;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--tokens" && i + 1 < argc) {
            for (char* s = strtok(argv[++i], ","); s; s = strtok(nullptr, ",")) toks.push_back(atoi(s));
        } else if (a == "--ubatch" && i + 1 < argc) ubatch = atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = atoi(argv[++i]);
        else if (a == "--mtp") mtp = true;
        else if (a == "--dump") g_dump = true;
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    const int T = (int)toks.size();
    if (T < 2) { fprintf(stderr, "need at least 2 tokens\n"); return 2; }
    if (ubatch <= 0) ubatch = T;

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mtp = mtp;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const int V = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int E = llama_model_n_embd(model);

    llama_context* ctx = make_ctx(model, T, ubatch, threads, LLAMA_CONTEXT_TYPE_DEFAULT, nullptr);
    llama_set_embeddings_nextn(ctx, true, false);
    llama_batch_ext* b = llama_batch_ext_init(ctx);
    for (int i = 0; i < T; ++i) {
        int32_t idx = llama_batch_ext_add_token(b, 0, toks[i]);
        llama_pos p = i;
        llama_batch_ext_set_pos(b, idx, &p);
        llama_batch_ext_set_output_logits(b, idx, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
    std::vector<float> logits((size_t)T * V), h((size_t)T * E);
    for (int i = 0; i < T; ++i) memcpy(&logits[(size_t)i * V], llama_get_logits_ith(ctx, i), V * 4);
    memcpy(h.data(), llama_get_embeddings_nextn(ctx), h.size() * 4);
    put_f32("logits", logits.data(), {(uint64_t)T, (uint64_t)V});
    put_f32("h_nextn", h.data(), {(uint64_t)T, (uint64_t)E});
    llama_batch_ext_free(b);

    if (mtp) {
        // entry k: token k+1 with the trunk row of token k, at position k (predicts token k+2)
        g_prefix = "mtp.";
        llama_context* dc = make_ctx(model, T - 1, T - 1, threads, LLAMA_CONTEXT_TYPE_MTP, ctx);
        llama_set_embeddings_nextn(dc, true, false);
        llama_batch_ext* db = llama_batch_ext_init(dc);
        for (int k = 0; k + 1 < T; ++k) {
            int32_t idx = llama_batch_ext_add_token(db, 0, toks[k + 1]);
            llama_pos p = k;
            llama_batch_ext_set_pos(db, idx, &p);
            llama_batch_ext_set_embd_state(db, idx, {&h[(size_t)k * E], 1, (size_t)E});
            llama_batch_ext_set_output_logits(db, idx, true);
        }
        if (llama_process(dc, LLAMA_PROCESS_TYPE_DECODE, db) != 0) { fprintf(stderr, "mtp decode failed\n"); return 1; }
        std::vector<float> ml((size_t)(T - 1) * V), mh((size_t)(T - 1) * E);
        for (int k = 0; k + 1 < T; ++k) memcpy(&ml[(size_t)k * V], llama_get_logits_ith(dc, k), V * 4);
        memcpy(mh.data(), llama_get_embeddings_nextn(dc), mh.size() * 4);
        put_f32("mtp.logits", ml.data(), {(uint64_t)(T - 1), (uint64_t)V});
        put_f32("mtp.h_nextn", mh.data(), {(uint64_t)(T - 1), (uint64_t)E});
        llama_batch_ext_free(db);
        llama_free(dc);
    }
    write_ncg(argv[2]);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
