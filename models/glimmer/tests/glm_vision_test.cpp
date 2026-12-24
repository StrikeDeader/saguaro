// GL1.5's vision test: the family's host side on a synthetic tower (the plan's "CPU tests on a synthetic
// tower") - the accumulation's width per arch (GR5), the picture's grid under the 4,096-token cap and the
// graph's host inputs (the two ports of the pinned mtmd), the video's frame plan (2 fps, 600 frames, 256
// tokens a frame), the loan (Q9 / D-031: activations + stream + context, nothing resident), the per-encode
// place (R1's order), the IMG1 / SVE1 files, and the encode itself: the weights streamed one layer at a
// time, one record per picture, and the rows deterministic.
//
// The figures are re-derived here, not transcribed from the implementation: the grid's candidates come
// from the aspect rule's own arithmetic, the mask's zero count from the window lengths, and the loan's
// terms from Limits' own numbers.
#include "glimmer/vision/glm_vision.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace glimmer::vision;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                   \
    do {                                                                \
        ++g_checks;                                                     \
        if (!(c)) {                                                     \
            ++g_fail;                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);   \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
        }                                                               \
    } while (0)

namespace {

constexpr int32_t SVE1_MAGIC_TEST = 0x31455653;      // 'SVE1', the answer file's magic

// a file under the build directory (the test's working directory), removed at the end
std::vector<std::string> g_paths;

std::string tmp_path(const char* what) {
    static int n = 0;
    const std::string p = std::string("glm_vision_test-") + what + "-" + std::to_string(++n) + ".bin";
    g_paths.push_back(p);
    return p;
}

void write_file(const std::string& path, const void* data, size_t bytes) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    CHECK(f != nullptr, "cannot open %s", path.c_str());
    if (f == nullptr) return;
    if (bytes && std::fwrite(data, 1, bytes, f) != bytes) CHECK(false, "short write to %s", path.c_str());
    std::fclose(f);
}

// an IMG1 blob of `n` pictures of the same size (serve/img1.py's layout, written by hand here)
std::string make_blob(int n, int w, int h, int seed) {
    const std::string path = tmp_path("img1");
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return path;
    const char magic[4] = {'I', 'M', 'G', '1'};
    std::fwrite(magic, 1, 4, f);
    const int32_t count = n;
    std::fwrite(&count, sizeof(count), 1, f);
    std::vector<uint8_t> px(static_cast<size_t>(w) * h * 3);
    for (size_t i = 0; i < px.size(); ++i) px[i] = static_cast<uint8_t>((i * 37 + seed * 11) & 0xFF);
    for (int i = 0; i < n; ++i) {
        const int64_t start = (i == 0) ? 5 : -1;
        std::fwrite(&start, sizeof(start), 1, f);
        const int32_t ww = w, hh = h;
        std::fwrite(&ww, sizeof(ww), 1, f);
        std::fwrite(&hh, sizeof(hh), 1, f);
        std::fwrite(px.data(), 1, px.size(), f);
    }
    std::fclose(f);
    return path;
}

}  // namespace

int main() {
    // ---- the accumulation's width (GR5: #35195's FP16 overflow on the cards without BF16) ----------------
    CHECK(accum_for(60, 0) == Accum::F32, "P100 (sm_60) accumulates in F32");
    CHECK(accum_for(61, 0) == Accum::F32, "P40 (sm_61) accumulates in F32");
    CHECK(accum_for(70, 0) == Accum::F32, "V100 (sm_70) accumulates in F32");
    CHECK(accum_for(75, 0) == Accum::F32, "T4 (sm_75) accumulates in F32");
    CHECK(accum_for(0, 1030) == Accum::F32, "RDNA2 (gfx1030) accumulates in F32");
    CHECK(accum_for(80, 0) == Accum::F16, "A100 (sm_80) has BF16");
    CHECK(accum_for(89, 0) == Accum::F16, "Ada (sm_89) has BF16");
    CHECK(accum_for(120, 0) == Accum::F16, "Blackwell (sm_120) has BF16");
    CHECK(accum_for(0, 1100) == Accum::F16, "RDNA3 has BF16");
    CHECK(accum_for(0, 1201) == Accum::F16, "mortar (gfx1201) has BF16");
    CHECK(accum_bytes(Accum::F32) == 4 && accum_bytes(Accum::F16) == 2, "the accumulation's widths");

    // ---- the family's picture facts -----------------------------------------------------------------------
    CHECK(Limits::patch_hw == 28, "the grid unit is patch x merge = 28 px");
    CHECK(Limits::vit_tokens() == 16384, "a 4,096-token picture is 16,384 ViT tokens (2 x 2 patches a token)");
    CHECK(Limits::max_pixels() == 4096 * 14 * 14 * 2 * 2, "the token cap's pixel budget");

    // ---- the picture's grid (mtmd's aspect-preserving rule) ------------------------------------------------
    {
        const Grid g = grid_for(1792, 1792);                 // exactly at the cap: 64 x 64
        CHECK(g.rows == 64 && g.cols == 64, "1792 x 1792 is a 64 x 64 grid (%d x %d)", g.rows, g.cols);
        CHECK(g.tokens() == 4096, "a 64 x 64 grid carries 4,096 tokens (%d)", g.tokens());
        CHECK(g.width == 1792 && g.height == 1792, "the grid's picture is 1792 x 1792");
    }
    {
        const Grid g = grid_for(28, 28);                     // one grid unit
        CHECK(g.rows == 1 && g.cols == 1 && g.tokens() == 1, "28 x 28 is a 1 x 1 grid");
        CHECK(g.width == 28 && g.height == 28, "a 1 x 1 grid's picture is 28 x 28");
    }
    {
        // above the cap: the sides shrink so the product fits, the aspect held as close as whole units allow
        // 4000 x 3000 -> i_npw 142.857, i_nph 107.143, ratio 4/3, i_nph = sqrt(4096 / (4/3)) = 55.4256
        // candidates (55,73) d 0.00342 | (55,74) d 0.00676 | (56,73) d 0.01712 | (56,74) 4144 > the cap
        const Grid g = grid_for(4000, 3000);
        CHECK(g.rows == 55 && g.cols == 73, "4000 x 3000 scales to 55 x 73 (%d x %d)", g.rows, g.cols);
        CHECK(g.tokens() == 4015, "55 x 73 carries 4,015 tokens (%d)", g.tokens());
        CHECK(g.tokens() <= Limits::tokens_per_picture, "the grid never passes the cap (%d)", g.tokens());
        CHECK(g.width == 73 * 28 && g.height == 55 * 28, "the scaled picture is 2044 x 1540");
    }
    {
        // a portrait picture: the same rule the other way round (2000 x 4000 -> 90 x 45, aspect exactly 2)
        const Grid g = grid_for(2000, 4000);
        CHECK(g.rows == 90 && g.cols == 45, "2000 x 4000 scales to 90 x 45 (%d x %d)", g.rows, g.cols);
        CHECK(g.tokens() == 4050, "90 x 45 carries 4,050 tokens (%d)", g.tokens());
    }
    {
        // a picture below the cap is scaled UP to the nearest whole grid, never down
        const Grid g = grid_for(100, 100);                   // 100/28 = 3.57 -> 4 x 4
        CHECK(g.rows == 4 && g.cols == 4, "100 x 100 rounds up to 4 x 4 (%d x %d)", g.rows, g.cols);
        CHECK(g.tokens() == 16, "4 x 4 carries 16 tokens (%d)", g.tokens());
    }
    for (int w : {28, 56, 100, 333, 1792, 4000}) {
        for (int h : {28, 56, 100, 333, 1792, 3000}) {
            const Grid g = grid_for(w, h);
            CHECK(g.tokens() >= 1 && g.tokens() <= Limits::tokens_per_picture,
                  "%d x %d gives %d tokens, outside 1 .. 4096", w, h, g.tokens());
            CHECK(g.width % Limits::patch_hw == 0 && g.height % Limits::patch_hw == 0,
                  "%d x %d's grid is not whole units", w, h);
        }
    }

    // ---- the graph's host inputs (clip.cpp's set_input block) ----------------------------------------------
    {
        const Grid g{2, 2, 56, 56};                          // a 2 x 2 grid: 4 x 4 patches, one window
        const Sparse s = sparse_for(g);
        CHECK(s.tokens == 16, "a 2 x 2 grid is 16 ViT tokens (%d)", s.tokens);
        CHECK(s.perm.size() == 16 && s.inv_perm.size() == 16, "the permutation covers every patch");
        bool identity = true;
        for (int i = 0; i < 16; ++i) if (s.perm[i] != i) identity = false;
        CHECK(identity, "one window keeps the grid's order");
        CHECK(s.pos_w[0] == 1 && s.pos_h[0] == 1, "the RoPE positions are 1-indexed");
        CHECK(s.pos_w[15] == 4 && s.pos_h[15] == 4, "the last position is 4, 4");
        // the pixel-shuffle gather: the 2 x 2 neighbours of every output token, grouped
        const int expect[16] = {0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15};
        bool ds_ok = true;
        for (int i = 0; i < 16; ++i) if (s.ds_perm[i] != expect[i]) ds_ok = false;
        CHECK(ds_ok, "the downsample gather groups the 2 x 2 neighbours");
        // one window: the whole mask is on the block
        int zeros = 0;
        for (float v : s.mask) if (v == 0.0f) ++zeros;
        CHECK(zeros == 256, "one window's mask is entirely on (%d of 256)", zeros);
        CHECK(s.mask.size() == 256, "the mask is n_tok x n_tok (%zu)", s.mask.size());
    }
    {
        // 20 x 20 grid units -> a 40 x 40 patch grid, four 32-wide windows: 1024 + 256 + 256 + 64
        const Grid g{20, 20, 560, 560};
        const Sparse s = sparse_for(g);
        CHECK(s.tokens == 1600, "a 20 x 20 grid is 1,600 ViT tokens (%d)", s.tokens);
        long long zeros = 0;
        for (float v : s.mask) if (v == 0.0f) ++zeros;
        const long long want = 1024LL * 1024 + 256 * 256 + 256 * 256 + 64 * 64;
        CHECK(zeros == want, "the mask's on-blocks are the window lengths (%lld of %lld)", zeros, want);
        long long offs = 0;
        for (float v : s.mask) if (std::isinf(v) && v < 0) ++offs;
        CHECK(offs == static_cast<long long>(s.mask.size()) - want, "everywhere else the mask is -inf");
        // the permutation is a permutation, and inv_perm undoes it
        std::vector<char> seen(s.tokens, 0);
        bool perm_ok = seen.size() == s.perm.size();
        for (size_t i = 0; i < s.perm.size() && perm_ok; ++i) {
            const int p = s.perm[i];
            if (p < 0 || p >= s.tokens || seen[p]) perm_ok = false;
            else seen[p] = 1;
        }
        CHECK(perm_ok, "sp_perm is a permutation of the patches");
        bool inv_ok = true;
        for (int i = 0; i < s.tokens; ++i) if (s.inv_perm[s.perm[i]] != i) inv_ok = false;
        CHECK(inv_ok, "inv_perm inverts sp_perm");
        CHECK(s.ds_perm.size() == static_cast<size_t>(s.tokens), "the gather covers every patch");
        // the positions follow the permutation, 1-indexed and in range
        bool pos_ok = true;
        for (int i = 0; i < s.tokens; ++i) {
            const int w = s.pos_w[i], h = s.pos_h[i];
            if (w < 1 || w > 40 || h < 1 || h > 40) pos_ok = false;
            const int orig = s.perm[i];
            if (w != orig % 40 + 1 || h != orig / 40 + 1) pos_ok = false;
        }
        CHECK(pos_ok, "the RoPE positions are the permutation's, 1-indexed");
    }

    // ---- the video's frame plan (2 fps, at most 600 frames, 256 tokens a frame) ----------------------------
    {
        const Video v = video_for(10.0);
        CHECK(v.frames == 20, "10 s at 2 fps is 20 frames (%d)", v.frames);
        CHECK(v.tokens == 20 * 256, "20 frames carry 5,120 tokens (%d)", v.tokens);
        CHECK(!v.truncated, "10 s is inside the cap");
    }
    {
        const Video v = video_for(300.0);
        CHECK(v.frames == 600, "300 s is exactly the 600-frame cap (%d)", v.frames);
        CHECK(!v.truncated, "300 s is not truncated");
        CHECK(v.tokens == 600 * 256, "600 frames carry 153,600 tokens (%d)", v.tokens);
    }
    {
        const Video v = video_for(400.0);
        CHECK(v.frames == 600, "400 s is read to its 600th frame (%d)", v.frames);
        CHECK(v.truncated, "400 s is truncated");
    }
    {
        const Video v = video_for(0.0);
        CHECK(v.frames == 0 && v.tokens == 0, "no duration, no frames");
        const Video neg = video_for(-1.0);
        CHECK(neg.frames == 0, "a negative duration gives no frames");
    }
    for (double s : {0.1, 0.25, 0.5, 1.0, 7.3, 60.0, 299.9, 300.0, 300.1, 1000.0}) {
        const Video v = video_for(s);
        CHECK(v.frames >= 0 && v.frames <= Limits::video_max_frames, "%g s gives %d frames", s, v.frames);
        CHECK(v.tokens == v.frames * Limits::video_tokens_per_frame, "%g s: the tokens follow the frames", s);
    }

    // ---- the loan (Q9 / D-031; the plan's section 6 figures) ------------------------------------------------
    {
        const Loan f32 = loan_for(Accum::F32, true);
        const uint64_t n_tok = Limits::vit_tokens();
        CHECK(f32.activations == n_tok * n_tok * 4 + n_tok * 3 * Limits::n_embd * 4,
              "the F32 activations are the mask plus the live tensors (%llu)",
              (unsigned long long) f32.activations);
        CHECK(f32.stream == (LoanParts::tower_bytes_estimate / Limits::n_layer) * LoanParts::stream_layers,
              "the stream is the tower's layers x the buffer's depth (%llu)", (unsigned long long) f32.stream);
        CHECK(f32.context == LoanParts::context_bytes, "the context is the process's own (%llu)",
              (unsigned long long) f32.context);
        // the plan's band: ~1.0-1.5 GiB of activations, ~0.2 GiB of stream, ~0.3 GiB of context, ~1.8 GiB whole
        const double gib = 1024.0 * 1024.0 * 1024.0;
        const double act = f32.activations / gib, str = f32.stream / gib, ctx = f32.context / gib;
        const double all = f32.bytes() / gib;
        CHECK(act >= 1.0 && act <= 1.5, "the activations are %f GiB, outside the plan's 1.0-1.5", act);
        CHECK(str >= 0.15 && str <= 0.25, "the stream is %f GiB, outside the plan's ~0.2", str);
        CHECK(ctx > 0.25 && ctx < 0.35, "the context is %f GiB, outside the plan's ~0.3", ctx);
        CHECK(all >= 1.7 && all <= 1.9, "the whole loan is %f GiB, outside the plan's ~1.8", all);
    }
    {
        const Loan f16 = loan_for(Accum::F16, true);
        const Loan f32 = loan_for(Accum::F32, true);
        CHECK(f16.activations < f32.activations, "F16's live tensors are half of F32's");
        CHECK(f16.stream == f32.stream && f16.context == f32.context, "only the activations move with the width");
        const Loan cold = loan_for(Accum::F32, false);
        CHECK(cold.context == 0, "an encode that does not start the process pays no context");
        CHECK(cold.activations == f32.activations, "the activations do not depend on the context");
        const Loan cpu = loan_for(Accum::F32, true);
        CHECK(cpu.host_bytes() == cpu.activations + cpu.stream, "the CPU's loan is the activations + the stream");
        CHECK(cpu.host_bytes() < cpu.bytes(), "the CPU pays no context");
    }

    // ---- the per-encode place (R1's order) -------------------------------------------------------------------
    {
        const Loan l = loan_for(Accum::F32, true);
        CHECK(choose_place(l.bytes(), l, 0, 0) == Place::Gpu, "the free VRAM covers the loan: the GPU");
        CHECK(choose_place(l.bytes() - 1, l, 0, 0) == Place::Cpu, "one byte short and nothing to park: the CPU");
        CHECK(choose_place(0, l, l.bytes(), l.bytes()) == Place::GpuAfterPark,
              "the whole loan parkable and the RAM there: the GPU after the park");
        CHECK(choose_place(0, l, l.bytes(), l.bytes() - 1) == Place::Cpu,
              "the park does not fit in the host RAM: the CPU");
        const uint64_t half = l.bytes() - l.bytes() / 2;   // what is missing when half the VRAM is free
        CHECK(choose_place(l.bytes() - half, l, half, l.bytes()) == Place::GpuAfterPark,
              "half the loan free and the rest parkable: the GPU after the park");
        CHECK(choose_place(l.bytes() - half, l, half - 1, l.bytes()) == Place::Cpu,
              "half free and a byte of the park missing: the CPU");
    }

    // ---- the streamed weights --------------------------------------------------------------------------------
    {
        std::vector<uint8_t> data(1024 * 7);
        for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>(i & 0xFF);
        MemoryWeights w(data.data(), data.size(), 7);
        CHECK(w.layer_bytes() == 1024, "seven layers of 7,168 B are 1,024 B each (%zu)", w.layer_bytes());
        std::vector<uint8_t> buf(w.layer_bytes());
        CHECK(w.read_layer(0, buf.data(), buf.size()), "layer 0 reads");
        CHECK(buf[0] == 0 && buf[1023] == static_cast<uint8_t>(1023 & 0xFF), "layer 0 is the first 1,024 B");
        CHECK(!w.read_layer(7, buf.data(), buf.size()), "layer 7 is past the end");
        CHECK(!w.read_layer(-1, buf.data(), buf.size()), "a negative layer is refused");
        CHECK(!w.read_layer(0, buf.data(), buf.size() - 1), "a short buffer is refused");
        CHECK(w.bytes_read() == 1024 && w.layers_read() == 1, "one layer read, 1,024 B");
        CHECK(w.largest_read() == 1024, "the largest read is one layer");
    }

    // ---- the two files ---------------------------------------------------------------------------------------
    {
        const std::string blob = make_blob(2, 56, 56, 3);
        std::vector<Img1Picture> pics;
        std::string err;
        CHECK(img1_headers(blob, pics, err), "the blob reads: %s", err.c_str());
        CHECK(pics.size() == 2, "two pictures (%zu)", pics.size());
        CHECK(pics[0].width == 56 && pics[0].height == 56, "the picture is 56 x 56");
        CHECK(pics[0].start == 5 && pics[1].start == -1, "the starts are kept");
        CHECK(pics[0].rgb.empty(), "the headers alone skip the pixels");

        std::vector<uint8_t> px;
        CHECK(img1_pixels(blob, 1, px, err), "picture 1's pixels read: %s", err.c_str());
        CHECK(px.size() == 56 * 56 * 3, "56 x 56 x 3 bytes (%zu)", px.size());
        CHECK(!img1_pixels(blob, 2, px, err), "picture 2 is not there");

        // a bad blob says so, it does not throw
        const std::string bad = tmp_path("bad");
        write_file(bad, "NOPE", 4);
        std::vector<Img1Picture> none;
        CHECK(!img1_headers(bad, none, err), "a non-IMG1 file is refused");
        CHECK(none.empty(), "and gives nothing back");
        CHECK(!img1_headers(tmp_path("missing"), none, err), "a missing file is refused");

        // SVE1: written, read back, and the server's own reader agrees on the shape
        std::vector<Sve1Record> recs(2);
        recs[0] = Sve1Record{4, 2, 2, Limits::n_embd, std::vector<float>(4 * Limits::n_embd, 0.25f)};
        recs[1] = Sve1Record{1, 1, 1, Limits::n_embd, std::vector<float>(Limits::n_embd, -1.0f)};
        const std::string sve = tmp_path("sve");
        CHECK(sve1_write(sve, recs, err), "the embeddings file writes: %s", err.c_str());
        std::vector<Sve1Record> back;
        CHECK(sve1_read(sve, back, err), "and reads back: %s", err.c_str());
        CHECK(back.size() == 2, "two records (%zu)", back.size());
        CHECK(back[0].n_tokens == 4 && back[0].nx == 2 && back[0].ny == 2, "the first record's shape");
        CHECK(back[0].n_embd == Limits::n_embd, "the first record's width");
        CHECK(back[0].rows.size() == 4 * static_cast<size_t>(Limits::n_embd), "its rows");
        CHECK(back[0].rows[0] == 0.25f && back[1].rows.back() == -1.0f, "its values");
        CHECK(!sve1_read(tmp_path("missing"), back, err), "a missing embeddings file is refused");
        // a trailing partial record is refused, not silently dropped (serve/img1.py's sve1_headers agrees)
        const std::string cut = tmp_path("cut");
        {
            std::FILE* f = std::fopen(cut.c_str(), "ab");
            CHECK(f != nullptr, "cannot append");
            const int32_t partial[3] = {SVE1_MAGIC_TEST, 1, 1};
            std::fwrite(partial, sizeof(int32_t), 3, f);
            std::fclose(f);
        }
        std::vector<Sve1Record> dropped;
        CHECK(!sve1_read(cut, dropped, err), "a trailing partial record is refused");
    }

    // ---- the encode, on a synthetic tower ---------------------------------------------------------------------
    {
        SyntheticTower tower(50 * 1024);                     // a small tower: 1,024 B a layer
        CHECK(tower.tokens_per_picture() == Limits::tokens_per_picture, "the seat's token rule");
        CHECK(tower.peak_bytes() == tower.loan().bytes(), "the seat's peak is the loan");
        CHECK(tower.peak_bytes() > 0, "a tower with pictures never answers 0");
        CHECK(!tower.on_gpu(), "no encode yet: nothing to report");

        const std::string blob = make_blob(2, 56, 56, 5);
        const std::string out = tmp_path("out");
        std::string err;
        tower.set_free_vram(tower.peak_bytes());
        CHECK(tower.encode(blob, out, err), "the encode runs: %s", err.c_str());
        CHECK(tower.on_gpu(), "the free VRAM covered the loan: the GPU");
        CHECK(tower.place() == Place::Gpu, "and the place is the GPU");
        CHECK(tower.layers_streamed() == Limits::n_layer, "all 50 layers streamed (%d)", tower.layers_streamed());
        CHECK(tower.stream_high_water() == 1024, "one layer at a time in the buffer (%zu)",
              tower.stream_high_water());

        std::vector<Sve1Record> recs;
        CHECK(sve1_read(out, recs, err), "the answer reads: %s", err.c_str());
        CHECK(recs.size() == 2, "one record per picture (%zu)", recs.size());
        for (const Sve1Record& r : recs) {
            CHECK(r.n_tokens == 4, "a 56 x 56 picture is a 2 x 2 grid: 4 tokens (%d)", r.n_tokens);
            CHECK(r.nx == 2 && r.ny == 2, "its grid is 2 x 2");
            CHECK(r.n_embd == Limits::n_embd, "its width is the tower's");
            CHECK(r.rows.size() == static_cast<size_t>(r.n_tokens) * Limits::n_embd, "its rows");
            bool finite = true;
            for (float v : r.rows) if (!std::isfinite(v)) finite = false;
            CHECK(finite, "every row is finite");
        }

        // the same input twice gives the same rows
        const std::string out2 = tmp_path("out2");
        CHECK(tower.encode(blob, out2, err), "the second encode runs: %s", err.c_str());
        std::vector<Sve1Record> again;
        CHECK(sve1_read(out2, again, err), "and reads");
        CHECK(again.size() == recs.size(), "the same number of records");
        bool same = again.size() == recs.size();
        for (size_t i = 0; i < recs.size() && same; ++i) {
            if (recs[i].n_tokens != again[i].n_tokens || recs[i].rows != again[i].rows) same = false;
        }
        CHECK(same, "the same picture twice gives the same rows");

        // a different picture gives different rows
        const std::string blob_b = make_blob(2, 56, 56, 9);
        const std::string out3 = tmp_path("out3");
        CHECK(tower.encode(blob_b, out3, err), "another picture encodes: %s", err.c_str());
        std::vector<Sve1Record> other;
        CHECK(sve1_read(out3, other, err), "and reads");
        bool differs = other.size() == recs.size();
        for (size_t i = 0; i < recs.size() && differs; ++i) {
            if (recs[i].rows == other[i].rows) differs = false;
        }
        CHECK(differs, "a different picture gives different rows");

        // the place is chosen per encode, from the free VRAM at that moment (Q9)
        tower.set_free_vram(0);
        tower.set_parkable(0);
        tower.set_host_ram(0);
        CHECK(tower.encode(blob, out, err), "the CPU encode runs: %s", err.c_str());
        CHECK(!tower.on_gpu() && tower.place() == Place::Cpu, "nothing free and nothing to park: the CPU");
        tower.set_parkable(tower.peak_bytes());
        tower.set_host_ram(tower.peak_bytes());
        CHECK(tower.encode(blob, out, err), "the parked encode runs: %s", err.c_str());
        CHECK(tower.on_gpu() && tower.place() == Place::GpuAfterPark, "the park covers it: the GPU after the park");

        // a picture above the cap is scaled to it, and the record still comes back
        const std::string big = make_blob(1, 1792, 1792, 1);
        const std::string out4 = tmp_path("out4");
        CHECK(tower.encode(big, out4, err), "a maximum picture encodes: %s", err.c_str());
        std::vector<Sve1Record> bigrecs;
        CHECK(sve1_read(out4, bigrecs, err), "and reads");
        CHECK(bigrecs.size() == 1 && bigrecs[0].n_tokens == 4096, "a maximum picture is 4,096 tokens (%d)",
              bigrecs.empty() ? -1 : bigrecs[0].n_tokens);
        CHECK(bigrecs.size() == 1 && bigrecs[0].nx == 64 && bigrecs[0].ny == 64, "on a 64 x 64 grid");

        // a blob that is not IMG1 is refused, with words
        const std::string bad = tmp_path("bad2");
        write_file(bad, "NOPE", 4);
        std::string err2;
        CHECK(!tower.encode(bad, out, err2), "a non-IMG1 blob is refused");
        CHECK(!err2.empty(), "and says why");
    }

    for (const std::string& p : g_paths) std::remove(p.c_str());
    std::fprintf(stderr, "%d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}