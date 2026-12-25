// tools/glimmer/vision/glimmer_vision.cpp - vision-glimmer: Glimmer's picture reader (gl-pictures-141 step 1).
//
// Turns the pictures in an IMG1 blob (serve/img1.py - the one picture ABI) into the SVE1 embeddings the model
// host splices into the read, with llama.cpp's mtmd library at the pin setup.py names (LLAMA_CPP_COMMIT, which
// carries PROJECTOR_TYPE_MUSE_GLIMMER and mtmd_image_preprocessor_muse_glimmer) and the model's mmproj file.
// The shape is QFN's reader (engines/qfn/tools/vision/strata_vision.cpp - the reference RULES names): a
// resident process, one command at a time, READY first, the answer in a file the caller names.
//
//   vision-glimmer --mmproj <mmproj.gguf> [--model <text model .gguf, first split>] [--gpu] [--threads N]
//                  [--max-tokens N]
// (--model optional: the marker is the reader's own text, mtmd_default_marker(); the text model is opened
//  vocab-only when given, strata_vision.cpp's rule, for models whose marker needs the pack's vocabulary.)
//
// Resident: prints "READY <n_embd>", then per stdin line
//   ENC "<img1 blob>" "<output path>"  ->  "OK <n_pictures> <total_tokens> <ms>"  or  "ERR <message>"
//   QUIT
// The paths are quoted (the blob's path is the server's, and a space in a path broke QFN's reader once -
// #480, serve/qfn_engine.py's work_dir): an unquoted line falls back to strata_vision.cpp's last-space rule,
// so the tool still answers a hand call.  The output file is the family's SVE1 (models/glimmer/vision's
// sve1_write): int32 {0x31455653 'SVE1', n_tokens, nx, ny, n_embd} then float32 [n_tokens][n_embd], one
// record per picture in prompt order - the host's picture step reads it back (runtime/sched's sve1_read) and
// splices the rows at each picture's `start`.
//
// The family's numbers live in one place: models/glimmer/vision/glm_vision.hpp (Limits - the 4,096-token cap,
// the grid rule) is compiled into this program, so the cap, the IMG1 reader and the SVE1 writer are the same
// code the host side runs.  Video is not here: a video's frames are pictures (the server extracts them -
// serve/families/glimmer.py's video policy), and every frame arrives as an IMG1 picture.
#include "glimmer/vision/glm_vision.hpp"

#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

void quiet_log(ggml_log_level level, const char* text, void*) {
    if (level >= GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
}

// One quoted path: "..." -> the between-quotes text (a quote inside is not expected; the writer never makes
// one).  False when the text does not start and end with a quote.
bool quoted(const std::string& s, std::string& out) {
    if (s.size() < 2 || s.front() != '"' || s.back() != '"') return false;
    out = s.substr(1, s.size() - 2);
    return !out.empty();
}

// "ENC <blob> <out>": the quoted form first (the tower's); else strata_vision.cpp's rule - the media path ends
// at the last " " before the output path (the server writes paths without spaces; a hand call might not).
bool parse_enc(const std::string& line, std::string& blob, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    std::string a = rest.substr(0, sp), b = rest.substr(sp + 1);
    if (quoted(a, blob)) {
        if (!quoted(b, out)) return false;
        return true;
    }
    blob = a;
    out = b;
    return !blob.empty() && !out.empty();
}

}  // namespace

int main(int argc, char** argv) {
    std::string mmproj, model;
    bool gpu = false;
    int threads = 0, max_tokens = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj = next();
        else if (a == "--model") model = next();
        else if (a == "--gpu") gpu = true;
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--max-tokens") max_tokens = std::atoi(next().c_str());
        else if (a == "--version") { std::printf("vision-glimmer\n"); return 0; }
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    // the family's cap is the default (Limits::tokens_per_picture - the plan's "4,096 tokens at most each");
    // --max-tokens overrides it for a hand call, as strata_vision.cpp's does
    if (max_tokens <= 0) max_tokens = glimmer::vision::Limits::tokens_per_picture;
    if (mmproj.empty()) {
        std::fprintf(stderr, "usage: vision-glimmer --mmproj <mmproj.gguf> [--model <model.gguf>] [--gpu] "
                             "[--threads N] [--max-tokens N]\n");
        return 2;
    }
    // On the CPU the GPU stays unseen (strata_vision.cpp's rule): a CUDA/HIP build otherwise opens a context
    // there, and the loan the plan counts (glm_vision.hpp's loan_for) is then not the loan that runs.
    if (!gpu) {
#ifdef _WIN32
        _putenv_s("CUDA_VISIBLE_DEVICES", "-1");
        _putenv_s("HIP_VISIBLE_DEVICES", "-1");
#else
        setenv("CUDA_VISIBLE_DEVICES", "-1", 1);
        setenv("HIP_VISIBLE_DEVICES", "-1", 1);
#endif
    }
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    // the vocabulary and header only when a text model is given (strata_vision.cpp:214's rule; the marker is
    // the reader's own text, so the model host's path needs none)
    llama_model* text = nullptr;
    if (!model.empty()) {
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        text = llama_model_load_from_file(model.c_str(), mp);
        if (!text) {
            std::printf("ERR cannot open the text model %s\n", model.c_str());
            std::fflush(stdout);
            return 1;
        }
    }
    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = gpu;
    cp.print_timings = false;
    cp.warmup = false;
    if (threads > 0) cp.n_threads = threads;
    cp.image_max_tokens = max_tokens;   // the family's cap: a picture over it is refused, never silently big
    mtmd_context* ctx = mtmd_init_from_file(mmproj.c_str(), text, cp);
    if (!ctx || !mtmd_support_vision(ctx)) {
        std::printf("ERR cannot load the vision encoder %s\n", mmproj.c_str());
        std::fflush(stdout);
        return 1;
    }
    // a vocab-only model reports no hparams, so the width comes from the projector: its output is the model's
    // input (strata_vision.cpp:245's rule) - the tower checks it against the model's embedding width at READY
    int n_embd = 0;
    {
        gguf_init_params gp{true, nullptr};
        gguf_context* gg = gguf_init_from_file(mmproj.c_str(), gp);
        const int64_t k = gg ? gguf_find_key(gg, "clip.vision.projection_dim") : -1;
        if (k >= 0) n_embd = (int) gguf_get_val_u32(gg, k);
        if (gg) gguf_free(gg);
    }
    if (n_embd <= 0) {
        std::printf("ERR the vision encoder has no projection_dim\n");
        std::fflush(stdout);
        return 1;
    }
    std::printf("READY %d\n", n_embd);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        std::string blob, out;
        if (!parse_enc(line, blob, out)) {
            std::printf("ERR expected: ENC \"<img1 blob>\" \"<output>\"\n");
            std::fflush(stdout);
            continue;
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::string err;
        // the family's own IMG1 reader (models/glimmer/vision): the blob's pictures in prompt order, pixels
        std::vector<glimmer::vision::Img1Picture> pics;
        if (!glimmer::vision::img1_read(blob, pics, true, err)) {
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
        if (pics.empty()) {
            std::printf("ERR the picture blob carries no pictures\n");
            std::fflush(stdout);
            continue;
        }
        // one SVE1 record per picture, prompt order: the bitmap is the blob's RGB888 as it is (mtmd takes
        // nx x ny x 3 RGB - IMG1's own format), the grid and the cap are the family's (the pin's
        // PROJECTOR_TYPE_MUSE_GLIMMER hparams and the post-encode check, strata_vision.cpp's I7 rule)
        std::vector<glimmer::vision::Sve1Record> records;
        records.reserve(pics.size());
        int64_t total = 0;
        for (const glimmer::vision::Img1Picture& p : pics) {
            if (!err.empty()) break;
            mtmd_bitmap* bm = mtmd_bitmap_init((uint32_t) p.width, (uint32_t) p.height, p.rgb.data());
            if (!bm) { err = "the picture could not be read as pixels"; break; }
            mtmd_input_chunks* chunks = mtmd_input_chunks_init();
            const std::string marker = mtmd_default_marker();
            mtmd_input_text txt{marker.c_str(), marker.size(), false, true};
            const mtmd_bitmap* bms[1] = {bm};
            const mtmd_input_chunk* ichunk = nullptr;
            if (mtmd_tokenize(ctx, chunks, &txt, bms, 1) != 0) err = "the picture could not be preprocessed";
            for (size_t c = 0; err.empty() && c < mtmd_input_chunks_size(chunks); ++c) {
                const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, c);
                if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) ichunk = ch;
            }
            if (err.empty() && !ichunk) err = "no image chunk";
            if (err.empty() && mtmd_encode_chunk(ctx, ichunk) != 0) err = "the vision encoder failed";
            if (err.empty()) {
                const mtmd_image_tokens* it = mtmd_input_chunk_get_tokens_image(ichunk);
                const int n = (int) mtmd_input_chunk_get_n_tokens(ichunk);
                // the grid from the decoder positions (strata_vision.cpp:322's rule)
                const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(it, 0, (size_t) n - 1);
                const int nx = (int) last.x + 1, ny = (int) last.y + 1;
                if (nx * ny != n) err = "the image grid is not rectangular (" + std::to_string(n) + " tokens)";
                // never silently produce many times the budget (strata_vision.cpp's I7 rule, at the family's cap)
                if (err.empty() && n > max_tokens + max_tokens / 8)
                    err = "the picture became " + std::to_string(n) + " image tokens, over the limit of " +
                          std::to_string(max_tokens) + "; send a smaller picture";
                const float* embd = mtmd_get_output_embd(ctx);
                glimmer::vision::Sve1Record r;
                r.n_tokens = n;
                r.nx = nx;
                r.ny = ny;
                r.n_embd = n_embd;
                r.rows.assign((size_t) n * (size_t) n_embd, 0.0f);
                if (err.empty() && embd)
                    std::memcpy(r.rows.data(), embd, sizeof(float) * (size_t) n * (size_t) n_embd);
                else if (err.empty())
                    err = "the vision encoder returned no embeddings";
                if (err.empty()) {
                    records.push_back(std::move(r));
                    total += n;
                }
            }
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bm);
        }
        if (err.empty()) {
            if (!glimmer::vision::sve1_write(out, records, err)) {
                std::printf("ERR %s\n", err.c_str());
            } else {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::printf("OK %d %lld %.0f\n", (int) records.size(), (long long) total, ms);
            }
        } else {
            std::printf("ERR %s\n", err.c_str());
        }
        std::fflush(stdout);
    }
    mtmd_free(ctx);
    if (text) llama_model_free(text);
    llama_backend_free();
    return 0;
}