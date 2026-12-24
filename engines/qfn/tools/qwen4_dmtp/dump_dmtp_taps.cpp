// dump_dmtp_taps.cpp - CPU-only dump of the DMTP drafter's context taps of Qwen4-35B-A3B (qwen4exp) plus the native MTP
// head's hidden and greedy pick, for a prompt and its greedy answer. Reference data for a numpy DMTP drafter.
//
// Taps (SGLang DMTP, feature_source "post_next_hc_mix", target_layer_ids [0,10,20,30,39]):
//   L in {0,10,20,30}: the attention hyper-connection mix output (attn_mix.cur, after PLE) of layer L+1
//   L = 39           : the final mixer output "result_norm" (head_mix.cur), the LM head's input
// Needs llama-taps.patch (qwen4exp layer_inp[il] = attn_mix.cur of layer il, layer_inp[n_layer] = result_norm, and
// in the MTP graph layer_inp[n_layer] = the MTP result_norm).
// MTP: the MTP GGUF is loaded as its own model (it carries token_embd/output) in an LLAMA_CONTEXT_TYPE_MTP context, fed
// like common/speculative.cpp draft-mtp process(): entry p = token x_p at pos p with state h_nextn of target row p-1
// (zeros for p = 0). Row p's h_MTP / argmax is the MTP prediction of x_{p+1}.
//
// Output (little endian):
//   int32 magic 0x444d5450, n, n_prompt, n_embd (2048), ntap (5), has_mtp
//   int32 tokens[n]                       prompt tokens, then n - n_prompt greedy answer tokens
//   f32   taps[n][5][n_embd]              every position 0..n-1 has taps (the target ran one more greedy step
//                                         after the last dumped token; that extra pick is NOT in the file)
//   if has_mtp: f32 hmtp[n][n_embd], int32 mtp_argmax[n]   row 0 = zeros / -1; row p predicts tokens[p+1]
//                                         (row n-1 predicts the undumped extra token)
//
// Build (CPU only, against the patched llama.cpp copy built with cmake -DGGML_CUDA=OFF -DGGML_NATIVE=ON in build-cpu):
//   L=/data/llm/saguaro-dm1-dmtp-llama; g++ -O2 -std=c++17 -I$L/include -I$L/ggml/include dump_dmtp_taps.cpp \
//     -L$L/build-cpu/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build-cpu/bin -o dump_dmtp_taps
// Run: dump_dmtp_taps TARGET.gguf MTP.gguf|- PROMPT.txt N_GEN OUT.dmtp [threads]
// (on a busy host use 1-2 threads: ggml's per-node barriers make 8+ threads 10x slower when cores are oversubscribed)
#include "llama.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int argmax(const float * v, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i) if (v[i] > v[b]) b = i;
    return b;
}

int main(int argc, char ** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: dump_dmtp_taps TARGET.gguf MTP.gguf|- PROMPT.txt N_GEN OUT.dmtp [threads]\n");
        return 2;
    }
    const char * mtp_path = std::strcmp(argv[2], "-") == 0 ? nullptr : argv[2];
    const int n_gen   = std::atoi(argv[4]);
    const int threads = argc > 6 ? std::atoi(argv[6]) : 40;
    const int NB      = 512;
    const int NTAP    = 5;

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mtp     = false;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab);
    const int N  = llama_model_n_embd(model);
    const int NH = llama_model_n_embd_out(model);   // h_nextn width (n_embd * hc)
    const int n_layer = llama_model_n_layer(model);
    const uint32_t tap_layers[NTAP] = {1, 11, 21, 31, (uint32_t) n_layer};

    std::string text;
    {
        FILE * f = std::fopen(argv[3], "rb");
        if (!f) return 1;
        char buf[4096];
        size_t k;
        while ((k = std::fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, k);
        std::fclose(f);
    }
    std::vector<llama_token> toks(text.size() + 16);
    const int np = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), (int) toks.size(), false, true);
    if (np <= 0) return 1;
    toks.resize((size_t) np);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 8192;
    cp.n_batch = NB;
    cp.n_ubatch = NB;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    for (uint32_t t : tap_layers) llama_set_embeddings_layer_inp(ctx, t, true);
    llama_set_embeddings_nextn(ctx, true, /*masked*/ false);

    std::vector<llama_token> seq = toks;
    std::vector<float> taps;   // [n][5][N]
    std::vector<float> hrows;  // [n][NH]
    llama_batch_ext * b = llama_batch_ext_init(ctx);

    // every row is an output so result_norm (cropped to output rows) has one row per token
    auto run = [&](const llama_token * p, int n, int pos0) {
        llama_batch_ext_clear(b);
        for (int i = 0; i < n; ++i) {
            const int32_t idx = llama_batch_ext_add_token(b, 0, p[i]);
            const llama_pos pos = pos0 + i;
            llama_batch_ext_set_pos(b, idx, &pos);
            llama_batch_ext_set_output_logits(b, idx, true);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { std::fprintf(stderr, "decode failed\n"); std::exit(1); }
        const float * h = llama_get_embeddings_nextn(ctx);
        for (int i = 0; i < n; ++i) {
            for (uint32_t t : tap_layers) {
                const float * r = llama_get_embeddings_layer_inp(ctx, t) + (size_t) i * N;
                taps.insert(taps.end(), r, r + N);
            }
            hrows.insert(hrows.end(), h + (size_t) i * NH, h + (size_t) (i + 1) * NH);
        }
        return argmax(llama_get_logits_ith(ctx, n - 1), nv);
    };

    int nx = -1;
    for (int at = 0; at < np; at += NB) nx = run(toks.data() + at, std::min(NB, np - at), at);
    for (int i = 0; i < n_gen; ++i) {
        seq.push_back(nx);
        const auto t0 = std::chrono::steady_clock::now();
        nx = run(&seq.back(), 1, (int) seq.size() - 1);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "%d(%.0fms) ", seq.back(), ms);
    }
    std::fprintf(stderr, "\n(extra pick %d not dumped)\n", nx);
    const int n = (int) seq.size();

    std::string answer;
    for (int i = np; i < n; ++i) {
        char buf[256];
        const int k = llama_token_to_piece(vocab, seq[i], buf, sizeof buf, 0, true);
        if (k > 0) answer.append(buf, k);
    }
    std::printf("=== answer ===\n%s\n=== end ===\n", answer.c_str());

    double bad = 0, nmin = 1e30, nmax = 0;
    for (int p = 0; p < n; ++p)
        for (int t = 0; t < NTAP; ++t) {
            double s = 0;
            const float * r = taps.data() + ((size_t) p * NTAP + t) * N;
            for (int j = 0; j < N; ++j) s += (double) r[j] * r[j];
            s = std::sqrt(s);
            if (!std::isfinite(s)) bad++; else { nmin = std::min(nmin, s); nmax = std::max(nmax, s); }
        }
    std::printf("tap rows: %d x %d, non-finite norms %.0f, norm range [%.3f, %.3f]\n", n, NTAP, bad, nmin, nmax);

    // MTP pass
    int has_mtp = 0;
    std::vector<float> hmtp((size_t) n * N, 0.0f);
    std::vector<int32_t> mtp_arg(n, -1);
    if (mtp_path) {
        llama_model_params mpm = llama_model_default_params();
        mpm.n_gpu_layers = 0;
        mpm.load_mtp     = true;
        llama_model * mmodel = llama_model_load_from_file(mtp_path, mpm);
        if (!mmodel) { std::fprintf(stderr, "MTP model load failed\n"); return 1; }
        llama_context_params cm = cp;
        cm.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cm.n_rs_seq = 0;
        llama_context * mctx = llama_init_from_model(mmodel, cm);
        if (!mctx) { std::fprintf(stderr, "MTP context failed\n"); return 1; }
        const uint32_t mtp_slot = (uint32_t) llama_model_n_layer(mmodel);
        llama_set_embeddings_layer_inp(mctx, mtp_slot, true);
        const int mnv = llama_vocab_n_tokens(llama_model_get_vocab(mmodel));
        if (llama_model_n_embd_out(mmodel) != NH) { std::fprintf(stderr, "MTP state width mismatch\n"); return 1; }

        llama_batch_ext * mb = llama_batch_ext_init(mctx);
        const std::vector<float> zeros(NH, 0.0f);
        int agree = 0, total = 0;
        for (int at = 0; at < n; at += NB) {
            const int m = std::min(NB, n - at);
            llama_batch_ext_clear(mb);
            for (int i = 0; i < m; ++i) {
                const int p = at + i;
                const int32_t idx = llama_batch_ext_add_token(mb, 0, seq[p]);
                const llama_pos pos = p;
                llama_batch_ext_set_pos(mb, idx, &pos);
                llama_batch_ext_set_output_logits(mb, idx, true);
                const float * h = p == 0 ? zeros.data() : hrows.data() + (size_t) (p - 1) * NH;
                if (!llama_batch_ext_set_embd_state(mb, idx, {h, 1, (size_t) NH})) { std::fprintf(stderr, "set_embd_state failed\n"); return 1; }
            }
            if (llama_process(mctx, LLAMA_PROCESS_TYPE_DECODE, mb) != 0) { std::fprintf(stderr, "MTP decode failed\n"); return 1; }
            const float * hm = llama_get_embeddings_layer_inp(mctx, mtp_slot);
            for (int i = 0; i < m; ++i) {
                const int p = at + i;
                if (p == 0) continue;
                std::memcpy(hmtp.data() + (size_t) p * N, hm + (size_t) i * N, (size_t) N * sizeof(float));
                mtp_arg[p] = argmax(llama_get_logits_ith(mctx, i), mnv);
                const int next = p + 1 < n ? seq[p + 1] : nx;
                agree += mtp_arg[p] == next;
                total++;
            }
        }
        int agree_ans = 0, total_ans = 0;
        for (int p = np - 1; p < n; ++p) {
            const int next = p + 1 < n ? seq[p + 1] : nx;
            agree_ans += mtp_arg[p] == next;
            total_ans++;
        }
        std::printf("MTP argmax == next token: all rows %d/%d (%.1f %%), answer rows (p >= n_prompt-1) %d/%d (%.1f %%)\n",
                    agree, total, 100.0 * agree / total, agree_ans, total_ans, 100.0 * agree_ans / total_ans);
        has_mtp = 1;
        llama_batch_ext_free(mb);
        llama_free(mctx);
        llama_model_free(mmodel);
    }

    FILE * o = std::fopen(argv[5], "wb");
    if (!o) return 1;
    const int32_t hdr[6] = {0x444d5450, n, np, N, NTAP, has_mtp};
    std::fwrite(hdr, 4, 6, o);
    std::fwrite(seq.data(), 4, seq.size(), o);
    std::fwrite(taps.data(), 4, taps.size(), o);
    if (has_mtp) {
        std::fwrite(hmtp.data(), 4, hmtp.size(), o);
        std::fwrite(mtp_arg.data(), 4, mtp_arg.size(), o);
    }
    std::fclose(o);
    std::printf("wrote %s: n=%d n_prompt=%d n_embd=%d ntap=%d has_mtp=%d\n", argv[5], n, np, N, NTAP, has_mtp);

    llama_batch_ext_free(b);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
