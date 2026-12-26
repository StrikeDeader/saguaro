// models/glimmer/vision/glm_vision.cpp - Glimmer's vision process side (GL1.5).  See glm_vision.hpp.
//
// The ports are transcriptions of the pinned llama.cpp's mtmd (MIT), each naming its source:
//   grid_for()   <- tools/mtmd/mtmd-image.cpp's muse_glimmer_grid_size() and
//                   mtmd_image_preprocessor_muse_glimmer::preprocess()
//   sparse_for() <- tools/mtmd/clip.cpp's clip_ctx::set_input(), case PROJECTOR_TYPE_MUSE_GLIMMER
//   video_for()  <- tools/mtmd/mtmd-helper.cpp's video probe (duration x fps_target, rounded), at the
//                   plan's fps and frame cap rather than mtmd's 4.0 defaults
// Nothing else here is upstream's: the loan, the place choice, the two files and the synthetic tower are
// this family's.
#include "glimmer/vision/glm_vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

namespace glimmer::vision {
namespace {

constexpr int32_t SVE1_MAGIC = 0x31455653;      // 'SVE1', serve/img1.py's SVE1_MAGIC
constexpr char IMG1_MAGIC[4] = {'I', 'M', 'G', '1'};

// the synthetic tower's own weight block: bytes to stream, not the tower (the loan's stream term is the
// plan's figure; this is only something to move through the buffer)
constexpr size_t kSynthLayerBytes = 1024;

}  // namespace

// ---- the picture's grid ------------------------------------------------------------------------------------

Grid grid_for(int width, int height, int max_tokens) {
    // mtmd's get_aspect_ratio_preserving_size, in units of patch_hw pixels.
    const int patch_hw = Limits::patch_hw;
    if (width <= 0 || height <= 0 || max_tokens <= 0) return {};

    double i_nph = static_cast<double>(height) / patch_hw;
    double i_npw = static_cast<double>(width) / patch_hw;
    const double ratio = i_nph > 0.0 ? i_npw / i_nph : 1.0;
    if (i_nph * i_npw > static_cast<double>(max_tokens)) {
        i_nph = std::sqrt(static_cast<double>(max_tokens) / ratio);
        i_npw = i_nph * ratio;
    }
    const int hs[2] = {static_cast<int>(std::floor(i_nph)), static_cast<int>(std::ceil(i_nph))};
    const int ws[2] = {static_cast<int>(std::floor(i_npw)), static_cast<int>(std::ceil(i_npw))};
    const double target_ar = static_cast<double>(height) / static_cast<double>(width);

    int best_nph = -1, best_npw = -1;
    double best_d = 0.0;
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            const int nph = hs[a], npw = ws[b];
            if (nph < 1 || npw < 1 || nph * npw > max_tokens) continue;
            const double d = std::fabs(static_cast<double>(nph) / npw - target_ar);
            const int n_tokens = nph * npw;
            const int best_n_tokens = best_nph * best_npw;
            if (best_nph < 0 || d < best_d || (d == best_d && n_tokens > best_n_tokens)) {
                best_nph = nph;
                best_npw = npw;
                best_d = d;
            }
        }
    }
    if (best_nph < 0) {   // no candidate fit under the cap: round and clamp (mtmd's fallback)
        best_nph = std::max(1, static_cast<int>(std::lround(i_nph)));
        best_npw = std::max(1, static_cast<int>(std::lround(i_npw)));
    }

    Grid g;
    g.rows = best_nph;
    g.cols = best_npw;
    g.height = best_nph * patch_hw;
    g.width = best_npw * patch_hw;
    return g;
}

// ---- the graph's host inputs -------------------------------------------------------------------------------

Sparse sparse_for(const Grid& g, bool with_mask) {
    // clip.cpp reads the grid as image_size / patch_size, so a picture's grid unit (patch x merge pixels)
    // is merge x merge patches in the graph's eyes.
    const int grid_w = g.cols * Limits::merge;
    const int grid_h = g.rows * Limits::merge;
    const int n_tok = grid_w * grid_h;
    const int f = Limits::merge;

    Sparse s;
    s.tokens = n_tok;
    if (n_tok <= 0) return s;

    // the sparse window grouping: pgrid x pgrid windows, row-major inside each
    const int win = Limits::pgrid;
    const int nwin_h = (grid_h + win - 1) / win;
    const int nwin_w = (grid_w + win - 1) / win;
    std::vector<int> slens;
    s.perm.reserve(static_cast<size_t>(n_tok));
    for (int wy = 0; wy < nwin_h; ++wy) {
        for (int wx = 0; wx < nwin_w; ++wx) {
            int cnt = 0;
            for (int hh = 0; hh < win; ++hh) {
                for (int ww = 0; ww < win; ++ww) {
                    const int gy = wy * win + hh;
                    const int gx = wx * win + ww;
                    if (gy < grid_h && gx < grid_w) {
                        s.perm.push_back(static_cast<int32_t>(gy * grid_w + gx));
                        ++cnt;
                    }
                }
            }
            if (cnt > 0) slens.push_back(cnt);
        }
    }

    s.pos_w.resize(static_cast<size_t>(n_tok));
    s.pos_h.resize(static_cast<size_t>(n_tok));
    s.inv_perm.assign(static_cast<size_t>(n_tok), 0);
    for (int i = 0; i < n_tok; ++i) {
        const int orig = s.perm[static_cast<size_t>(i)];
        s.pos_w[static_cast<size_t>(i)] = static_cast<int32_t>(orig % grid_w) + 1;   // 1-indexed
        s.pos_h[static_cast<size_t>(i)] = static_cast<int32_t>(orig / grid_w) + 1;
        s.inv_perm[static_cast<size_t>(orig)] = static_cast<int32_t>(i);
    }

    // the block-diagonal window mask, in the permuted order
    if (with_mask) {
        const float neg = -std::numeric_limits<float>::infinity();
        s.mask.assign(static_cast<size_t>(n_tok) * n_tok, neg);
        int off = 0;
        for (int len : slens) {
            for (int a = 0; a < len; ++a) {
                for (int b = 0; b < len; ++b) {
                    s.mask[static_cast<size_t>(off + a) * n_tok + (off + b)] = 0.0f;
                }
            }
            off += len;
        }
    }

    // the pixel-shuffle gather: the 2 x 2 spatial neighbours of every output token, grouped
    s.ds_perm.reserve(static_cast<size_t>(n_tok));
    for (int oy = 0; oy < grid_h / f; ++oy) {
        for (int ox = 0; ox < grid_w / f; ++ox) {
            for (int ry = 0; ry < f; ++ry) {
                for (int rx = 0; rx < f; ++rx) {
                    s.ds_perm.push_back(static_cast<int32_t>((oy * f + ry) * grid_w + (ox * f + rx)));
                }
            }
        }
    }
    return s;
}

// ---- the video's frames ------------------------------------------------------------------------------------

Video video_for(double seconds) {
    Video v;
    v.seconds = seconds;
    if (!(seconds > 0.0)) return v;
    // mtmd-helper: n_frames = duration * fps_target + 0.5, at the fps the model is set to
    int frames = static_cast<int>(seconds * Limits::video_fps + 0.5);
    if (frames > Limits::video_max_frames) {
        frames = Limits::video_max_frames;
        v.truncated = true;
    }
    v.frames = frames;
    v.tokens = frames * Limits::video_tokens_per_frame;
    return v;
}

// ---- the loan -----------------------------------------------------------------------------------------------

Loan loan_for(Accum accum, bool started, uint64_t tower_bytes) {
    const uint64_t n_tok = static_cast<uint64_t>(Limits::vit_tokens());
    Loan l;
    // the sparse-window mask: one F32 per (ViT token, ViT token) - every sparse layer reads it
    l.activations += n_tok * n_tok * 4;
    // the residual stream and the layer's live tensors, at the accumulation's width
    l.activations += n_tok * static_cast<uint64_t>(LoanParts::live) * Limits::n_embd * accum_bytes(accum);
    // the streaming buffer: the tower's weights passing through, `stream_layers` deep
    const uint64_t tower = tower_bytes ? tower_bytes : LoanParts::tower_bytes_estimate;
    l.stream += (tower / Limits::n_layer) * static_cast<uint64_t>(LoanParts::stream_layers);
    if (started) l.context += LoanParts::context_bytes;
    return l;
}

// ---- the per-encode place -----------------------------------------------------------------------------------

Place choose_place(uint64_t free_vram, const Loan& gpu_loan, uint64_t parkable, uint64_t host_ram) {
    const uint64_t loan = gpu_loan.bytes();
    if (free_vram >= loan) return Place::Gpu;
    const uint64_t need = loan - free_vram;
    if (parkable >= need && host_ram >= need) return Place::GpuAfterPark;
    return Place::Cpu;
}

// ---- the two files -----------------------------------------------------------------------------------------

bool img1_read(const std::string& path, std::vector<Img1Picture>& out, bool with_pixels, std::string& err) {
    out.clear();
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "the picture blob cannot be opened: " + path;
        return false;
    }
    auto fail = [&](const char* why) {
        err = std::string("not an IMG1 picture blob (") + why + "): " + path;
        std::fclose(f);
        return false;
    };
    char magic[4];
    int32_t count = 0;
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, IMG1_MAGIC, 4) != 0) return fail("magic");
    if (std::fread(&count, sizeof(count), 1, f) != 1 || count < 1) return fail("count");
    for (int32_t i = 0; i < count; ++i) {
        int64_t start = 0;
        int32_t w = 0, h = 0;
        if (std::fread(&start, sizeof(start), 1, f) != 1) return fail("start");
        if (std::fread(&w, sizeof(w), 1, f) != 1) return fail("width");
        if (std::fread(&h, sizeof(h), 1, f) != 1) return fail("height");
        if (w < 1 || h < 1) return fail("a side is not positive");
        Img1Picture p;
        p.start = start;
        p.width = w;
        p.height = h;
        const size_t n = static_cast<size_t>(w) * h * 3;
        if (with_pixels) {
            p.rgb.resize(n);
            if (std::fread(p.rgb.data(), 1, n, f) != n) return fail("pixels");
        } else if (std::fseek(f, static_cast<long>(n), SEEK_CUR) != 0) {
            return fail("pixels");
        }
        out.push_back(std::move(p));
    }
    std::fclose(f);
    return true;
}

bool img1_headers(const std::string& path, std::vector<Img1Picture>& out, std::string& err) {
    return img1_read(path, out, false, err);
}

bool img1_pixels(const std::string& path, int index, std::vector<uint8_t>& rgb, std::string& err) {
    std::vector<Img1Picture> pics;
    if (!img1_read(path, pics, true, err)) return false;
    if (index < 0 || index >= static_cast<int>(pics.size())) {
        err = "the picture blob has no picture " + std::to_string(index);
        return false;
    }
    rgb = std::move(pics[static_cast<size_t>(index)].rgb);
    return true;
}

bool sve1_write(const std::string& path, const std::vector<Sve1Record>& records, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        err = "the embeddings file cannot be written: " + path;
        return false;
    }
    for (const Sve1Record& r : records) {
        const int32_t hdr[5] = {SVE1_MAGIC, r.n_tokens, r.nx, r.ny, r.n_embd};
        if (std::fwrite(hdr, sizeof(int32_t), 5, f) != 5 ||
            (!r.rows.empty() && std::fwrite(r.rows.data(), sizeof(float), r.rows.size(), f) != r.rows.size())) {
            err = "the embeddings file is short: " + path;
            std::fclose(f);
            std::remove(path.c_str());
            return false;
        }
    }
    if (std::fclose(f) != 0) {
        err = "the embeddings file cannot be flushed: " + path;
        return false;
    }
    return true;
}

bool sve1_read(const std::string& path, std::vector<Sve1Record>& out, std::string& err) {
    out.clear();
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "the embeddings file cannot be opened: " + path;
        return false;
    }
    for (;;) {
        int32_t hdr[5];
        const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
        if (got == 0) break;                       // a clean end
        if (got != 5) {
            err = "not an SVE1 embeddings file (trailing bytes): " + path;
            std::fclose(f);
            return false;
        }
        Sve1Record r;
        r.n_tokens = hdr[1];
        r.nx = hdr[2];
        r.ny = hdr[3];
        r.n_embd = hdr[4];
        if (hdr[0] != SVE1_MAGIC || r.n_tokens < 1 || r.n_embd < 1) {
            err = "not an SVE1 embeddings file: " + path;
            std::fclose(f);
            return false;
        }
        r.rows.assign(static_cast<size_t>(r.n_tokens) * r.n_embd, 0.0f);
        if (std::fread(r.rows.data(), sizeof(float), r.rows.size(), f) != r.rows.size()) {
            err = "not an SVE1 embeddings file (short record): " + path;
            std::fclose(f);
            return false;
        }
        out.push_back(std::move(r));
    }
    std::fclose(f);
    return true;
}

// ---- the streamed weights ----------------------------------------------------------------------------------

MemoryWeights::MemoryWeights(const uint8_t* data, size_t bytes, size_t layers)
        : data_(data), n_bytes_(bytes), n_layers_(layers ? layers : 1) {}

bool MemoryWeights::read_layer(int layer, void* buf, size_t bytes) {
    if (layer < 0 || static_cast<size_t>(layer) >= n_layers_) return false;
    if (bytes != layer_bytes()) return false;
    const size_t off = static_cast<size_t>(layer) * n_bytes_ / n_layers_;
    std::memcpy(buf, data_ + off, bytes);
    bytes_read_ += bytes;
    ++layers_read_;
    largest_read_ = std::max(largest_read_, bytes);
    return true;
}

// ---- the synthetic tower -----------------------------------------------------------------------------------

SyntheticTower::SyntheticTower(uint64_t tower_bytes, Accum accum)
        : accum_(accum), tower_bytes_(tower_bytes ? tower_bytes : LoanParts::tower_bytes_estimate) {
    loan_ = loan_for(accum, true, tower_bytes_);
    weights_.resize(kSynthLayerBytes * Limits::n_layer);
    for (size_t i = 0; i < weights_.size(); ++i) {
        weights_[i] = static_cast<uint8_t>((i * 131 + 7) & 0xFF);
    }
}

bool SyntheticTower::encode(const std::string& blob, const std::string& out, std::string& err,
                            const std::atomic<bool>* abandon) {
    if (abandon && abandon->load()) {
        err = "the encode was abandoned";
        return false;
    }
    std::vector<Img1Picture> pics;
    if (!img1_read(blob, pics, true, err)) return false;

    // where this encode runs (Q9: per encode, from the free VRAM at this moment)
    const Loan gpu_loan = loan_for(accum_, true, tower_bytes_);
    place_ = choose_place(free_vram_, gpu_loan, parkable_, host_ram_);
    on_gpu_ = place_ != Place::Cpu;

    // the weights, streamed: one layer's share at a time, into one buffer, and gone
    MemoryWeights src(weights_.data(), weights_.size(), Limits::n_layer);
    std::vector<uint8_t> buf(src.layer_bytes());
    layers_streamed_ = 0;
    stream_high_water_ = 0;
    for (int layer = 0; layer < Limits::n_layer; ++layer) {
        if (abandon && abandon->load()) {
            err = "the encode was abandoned";
            return false;
        }
        if (!src.read_layer(layer, buf.data(), buf.size())) {
            err = "the tower's weights could not be streamed (layer " + std::to_string(layer) + ")";
            return false;
        }
        stream_high_water_ = std::max(stream_high_water_, buf.size());
        ++layers_streamed_;
    }

    // one record per picture: the grid under the cap, the graph's inputs checked, and the rows folded
    // from the picture's pixels and the streamed weights (deterministic: the same input twice gives the
    // same rows, and a change in either changes them)
    std::vector<Sve1Record> records;
    records.reserve(pics.size());
    for (const Img1Picture& p : pics) {
        if (abandon && abandon->load()) {
            err = "the encode was abandoned";
            return false;
        }
        const Grid g = grid_for(p.width, p.height);
        if (g.tokens() < 1) {
            err = "the picture's grid is empty: " + std::to_string(p.width) + " x " + std::to_string(p.height);
            return false;
        }
        const Sparse s = sparse_for(g, false);
        if (s.tokens != g.tokens() * Limits::merge * Limits::merge ||
                s.ds_perm.size() != static_cast<size_t>(s.tokens)) {
            err = "the picture's graph inputs do not match its grid";
            return false;
        }
        Sve1Record r;
        r.n_tokens = g.tokens();
        r.nx = g.cols;
        r.ny = g.rows;
        r.n_embd = Limits::n_embd;
        r.rows.assign(static_cast<size_t>(r.n_tokens) * Limits::n_embd, 0.0f);
        for (int t = 0; t < g.tokens(); ++t) {
            // the token's patch block's mean per channel - the pixel-shuffle's input.  The server scales
            // the picture to the grid before encoding (serve/preprocess.py), so a picture that arrives
            // smaller than its grid is averaged over what it has.
            float base[3] = {0.0f, 0.0f, 0.0f};
            const int x0 = (t % g.cols) * Limits::patch_hw;
            const int y0 = (t / g.cols) * Limits::patch_hw;
            long n = 0;
            for (int y = y0; y < y0 + Limits::patch_hw; ++y) {
                if (y >= p.height) continue;
                for (int x = x0; x < x0 + Limits::patch_hw; ++x) {
                    if (x >= p.width) continue;
                    const uint8_t* px = p.rgb.data() + (static_cast<size_t>(y) * p.width + x) * 3;
                    for (int c = 0; c < 3; ++c) base[c] += px[c] / 255.0f;
                    ++n;
                }
            }
            const float inv = n > 0 ? 1.0f / static_cast<float>(n) : 0.0f;
            for (int c = 0; c < 3; ++c) base[c] *= inv;
            float* row = r.rows.data() + static_cast<size_t>(t) * Limits::n_embd;
            for (int j = 0; j < Limits::n_embd; ++j) {
                const uint8_t w = buf[static_cast<size_t>(j) % buf.size()];
                row[j] = base[j % 3] + (static_cast<float>(w) - 128.0f) / 128.0f;
            }
        }
        records.push_back(std::move(r));
    }

    return sve1_write(out, records, err);
}

}  // namespace glimmer::vision