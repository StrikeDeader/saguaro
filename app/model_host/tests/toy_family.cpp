// app/model_host/tests/toy_family.cpp - the toy family (toy_family.hpp has the contract it checks).
#include "toy_family.hpp"

#include "saguaro/sched/img1.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

namespace toy {

namespace sm = saguaro::model;
namespace sv = saguaro::sched;

uint64_t mix(uint64_t h, int32_t tok) {
    h ^= (uint64_t) (uint32_t) tok + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    h *= 0xff51afd7ed558ccdull;
    return h ^ (h >> 33);
}

int32_t next_token(uint64_t h) { return (int32_t) ((h >> 17) % (uint64_t) kVocab); }

// The row the model writes at the state `h` (host-logprobs-142: the tests' own known logits - a floor of
// hash-derived steps of 0.125 and a +10 peak on next_token(h), so greedy decoding is toy_greedy() exactly).
void write_logits(float* row, uint64_t h) {
    const int32_t t = next_token(h);
    for (int v = 0; v < kVocab; ++v) row[v] = (float) ((h >> (v % 48)) & 7) * 0.125f;
    row[t] = 10.0f;
}

std::vector<int32_t> toy_greedy(const std::vector<int32_t>& prompt, int n, int32_t stop) {
    uint64_t h = 0;
    for (int32_t t : prompt) h = mix(h, t);
    std::vector<int32_t> out;
    for (int i = 0; i < n; ++i) {
        const int32_t t = next_token(h);
        out.push_back(t);
        if (t == stop) break;
        h = mix(h, t);
    }
    return out;
}

// ---- the synthetic tower (host-pictures-141) ---------------------------------------------------------------------

SyntheticTower::SyntheticTower(int n_embd, int tokens_per_picture, uint64_t loan)
    : n_embd_(n_embd), tokens_(tokens_per_picture), loan_(loan) {}

// (gl-pictures-141 step 5) the place seam's answers: mode 1 the tests' fixed plan, mode 2 the GPU with
// everything parkable parked, mode 0 the GPU when the free VRAM covers the loan and the CPU otherwise -
// never a park (the fake card's free figure is not the tests' to set; the parking cases are modes 1 and 2)
saguaro::model::vision::PlacePlan SyntheticTower::place(const saguaro::model::vision::PlaceFacts& f) const {
    facts = f;
    ++places;
    if (!plans.empty()) {
        const auto p = plans.front();
        plans.pop_front();
        return p;
    }
    if (place_mode == 1) return saguaro::model::vision::PlacePlan{place_gpu, place_park};
    if (place_mode == 2) return saguaro::model::vision::PlacePlan{place_gpu, f.parkable};
    saguaro::model::vision::PlacePlan plan;
    plan.gpu = f.free_vram >= f.loan;
    return plan;
}

namespace {
// The blob's picture i's pixels (the tower reads them; the host reads the headers alone).
bool read_pixels(const std::string& path, int index, std::vector<uint8_t>& rgb, std::string& err) {
    std::vector<sv::Img1Header> heads;
    if (!sv::img1_headers(path, heads, err)) return false;
    if (index < 0 || index >= (int) heads.size()) {
        err = "toy: no picture " + std::to_string(index);
        return false;
    }
    long off = 8;   // magic + count
    for (int i = 0; i < index; ++i) off += 16 + (long) heads[i].width * heads[i].height * 3;
    off += 16;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "toy: the picture file cannot be opened: " + path;
        return false;
    }
    struct Close {
        FILE* f;
        ~Close() { std::fclose(f); }
    } close{f};
    std::fseek(f, off, SEEK_SET);
    rgb.resize((size_t) heads[index].width * heads[index].height * 3);
    if (!rgb.empty() && std::fread(rgb.data(), 1, rgb.size(), f) != rgb.size()) {
        err = "toy: the picture's pixels are short";
        return false;
    }
    return true;
}

void write_sve1(FILE* f, int n_tokens, int n_embd, const std::vector<uint8_t>& rgb, int which) {
    // the rows: a deterministic fold of the picture's pixels (FNV-1a) - the answer changes when a picture
    // does, and the same picture twice gives the same rows
    uint64_t h = 1469598103934665603ull;
    for (uint8_t b : rgb) {
        h ^= b;
        h *= 1099511628211ull;
    }
    const int32_t head[5] = {sv::kSve1Magic, n_tokens, n_tokens, 1, n_embd};
    std::fwrite(head, 4, 5, f);
    std::vector<float> rows((size_t) n_tokens * n_embd);
    for (int r = 0; r < n_tokens; ++r)
        for (int e = 0; e < n_embd; ++e) {
            const int k = r * n_embd + e;
            rows[k] = (float) (((h >> (k % 56)) ^ (uint64_t) (which * 131 + r * 17 + e)) & 0xFF) / 255.0f;
        }
    std::fwrite(rows.data(), 4, rows.size(), f);
}
}  // namespace

bool SyntheticTower::encode(const std::string& blob, const std::string& out, std::string& err,
                            const std::atomic<bool>* abandon) {
    {
        std::lock_guard lk(mu_);
        ran_.push_back(last_gpu_);
    }
    ++encodes_;
    if (fail_on_gpu && last_gpu_) {
        err = "toy: no room on the card";
        return false;
    }
    if (abandon && abandon->load()) {
        err = "toy: the encode was abandoned";
        return false;
    }
    if (!fail_msg.empty()) {
        err = fail_msg;
        return false;
    }
    for (int slept = 0; hold_ms > 0 && slept < hold_ms; slept += 10) {
        if (abandon && abandon->load()) {
            err = "toy: the encode was abandoned";
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (gate.load() && !gate_open.load()) {   // the test holds the encode until it releases it
        for (int i = 0; i < 3000 && gate.load() && !gate_open.load(); ++i) {
            if (abandon && abandon->load()) {
                err = "toy: the encode was abandoned";
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (abandon && abandon->load()) {
            err = "toy: the encode was abandoned";
            return false;
        }
        if (gate.load() && !gate_open.load()) {
            err = "toy: the encode's gate never opened";
            return false;
        }
    }
    std::vector<sv::Img1Header> heads;
    if (!sv::img1_headers(blob, heads, err)) return false;
    FILE* f = std::fopen(out.c_str(), "wb");
    if (!f) {
        err = "toy: the answer file cannot be written: " + out;
        return false;
    }
    struct Close {
        FILE* f;
        ~Close() { std::fclose(f); }
    } close{f};
    const int write_n = (int) heads.size() - drop_records;
    for (int i = 0; i < write_n; ++i) {
        if (abandon && abandon->load()) {
            err = "toy: the encode was abandoned";
            return false;
        }
        std::vector<uint8_t> rgb;
        if (!read_pixels(blob, i, rgb, err)) return false;
        write_sve1(f, tokens_, n_embd_, rgb, i);
    }
    return true;
}

SyntheticTower* synth_tower(sm::Model& m) {
    return static_cast<SyntheticTower*>(m.tower());
}

namespace {

enum Part { kCells = 0, kAcc = 1, kWin = 2, kMeta = 3 };

struct Acc {
    uint64_t h;
    int64_t len;
};
struct Win {
    int64_t base;    // the window's first position
    int64_t n;       // its cells
    uint64_t h[kMaxWin];   // the hash after cell c
};
struct Meta {
    uint64_t calls;
    uint64_t magic;
};
constexpr uint64_t kMagic = 0x746f792d6d657461ull;

class ToyModel;

class ToyDrafter final : public sm::spec::ModelDrafter {
public:
    explicit ToyDrafter(ToyModel& m) : m_(m) {}
    sm::DraftKind kind() const override { return sm::DraftKind::mtp; }
    int max_drafts() const override { return 3; }
    sm::Status propose(std::span<const sm::spec::DraftReq> reqs, sm::spec::DraftOut& out) override;

private:
    ToyModel& m_;
};

class ToyModel final : public sm::Model {
public:
    // pack "toy-slow": every decode step takes 3 ms (a row the tests can catch while it decodes);
    // pack "toy-pic" (or "toy-slow-pic"): the family's synthetic tower (host-pictures-141)
    explicit ToyModel(const sm::ModelConfig& cfg)
        : drafter_(*this),
          tower_(cfg.pack.find("pic") != std::string::npos ? std::make_unique<SyntheticTower>() : nullptr),
          slow_(cfg.pack.find("slow") != std::string::npos) {}
    sm::Status bind(const BindInput&) override {
        bound_ = true;
        return {};
    }

    // The row's state at `pos`, checked: the hash through positions [0, pos), or a failure.
    sm::Status seek(const sm::SeqView& row, uint64_t& h) const {
        if (row.kv.parts.size() != 4) return sm::Status::fail("toy: the row carries " + std::to_string(row.kv.parts.size()) + " parts, not 4");
        const auto& cells = row.kv.parts[kCells].vram;
        Acc* acc = static_cast<Acc*>(row.kv.parts[kAcc].vram.base);
        const Win* win = static_cast<const Win*>(row.kv.parts[kWin].vram.base);
        const Meta* meta = static_cast<const Meta*>(row.kv.parts[kMeta].host.base);
        if (!cells.base || !acc || !win || !meta) return sm::Status::fail("toy: a part has no region");
        if (row.kv.parts[kMeta].host.dev != -1) return sm::Status::fail("toy: the meta part is not on the host");
        if (meta->magic != 0 && meta->magic != kMagic) return sm::Status::fail("toy: the meta part is corrupt");
        if (row.pos < 0 || row.pos > cells.cells) return sm::Status::fail("toy: pos past the cells");
        if (row.pos == 0) {
            h = 0;
            return {};
        }
        if (row.pos == acc->len) {
            h = acc->h;
        } else if (win->n > 0 && row.pos > win->base && row.pos <= win->base + win->n) {
            h = win->h[row.pos - win->base - 1];   // roll back into the last decode window
        } else {
            return sm::Status::fail("toy: pos " + std::to_string(row.pos) + " is neither 0, the state's length " +
                                    std::to_string(acc->len) + " nor inside its last window");
        }
        // the check: the hash re-derived from the cells
        const int32_t* t = static_cast<const int32_t*>(cells.base);
        uint64_t r = 0;
        for (int64_t p = 0; p < row.pos; ++p) r = mix(r, t[p]);
        if (r != h) return sm::Status::fail("toy: the state disagrees with its cells at pos " + std::to_string(row.pos));
        return {};
    }

    sm::Status run(const sm::SeqView& row, std::span<const int32_t> toks, float* logits, bool every_cell, bool window) {
        uint64_t h = 0;
        sm::Status st = seek(row, h);
        if (!st.ok) return st;
        const auto& cells = row.kv.parts[kCells].vram;
        if (row.pos + (int64_t) toks.size() > cells.cells) return sm::Status::fail("toy: the chunk runs past the cells");
        int32_t* t = static_cast<int32_t*>(cells.base);
        Acc* acc = static_cast<Acc*>(row.kv.parts[kAcc].vram.base);
        Win* win = static_cast<Win*>(row.kv.parts[kWin].vram.base);
        Meta* meta = static_cast<Meta*>(row.kv.parts[kMeta].host.base);
        if (window && (int) toks.size() > kMaxWin) return sm::Status::fail("toy: the window is wider than 8");
        Win w{row.pos, window ? (int64_t) toks.size() : 0, {}};
        for (size_t c = 0; c < toks.size(); ++c) {
            if (toks[c] < 0 || toks[c] >= kVocab) return sm::Status::fail("toy: token outside the vocabulary");
            t[row.pos + (int64_t) c] = toks[c];
            h = mix(h, toks[c]);
            if (window) w.h[c] = h;
            if (logits && (every_cell || c + 1 == toks.size()))
                write_logits(logits + (every_cell ? c : 0) * (size_t) kVocab, h);
        }
        acc->h = h;
        acc->len = row.pos + (int64_t) toks.size();
        *win = w;
        meta->calls++;
        meta->magic = kMagic;
        return {};
    }

    sm::Status prefill(const sm::SeqView& row, std::span<const int32_t> chunk, sm::ReadCtx& ctx) override {
        if (!bound_) return sm::Status::fail("toy: not bound");
        float* out = ctx.logits ? const_cast<float*>(ctx.logits->rows) : nullptr;
        ++prefills;
        if (faults().read) {
            faults().read = false;
            faults().lost = faults().lose;
            return sm::Status::fail("toy: the injected failure");
        }
        // (host-pictures-141: the read's pictures' rows, as the host handed them - the test checks the
        //  places, the counts and the bits; the toy's own math never reads them, exactly as a family's
        //  embedding lookup is the part the rows replace)
        if (!ctx.pictures.empty()) {
            PicSeen s;
            s.count = (int) ctx.pictures.size();
            for (const sm::PictureRows& p : ctx.pictures) {
                s.spans.push_back({p.pos, p.n});
                s.n_embd = p.n_embd;
                for (int64_t i = 0; i < p.n * p.n_embd; ++i) s.row_sum += p.rows[i];
            }
            pic_log.push_back(std::move(s));
        }
        return run(row, chunk, out, false, false);
    }

    sm::Status decode(const sm::Step& s, sm::StepOut& out) override {
        if (!bound_) return sm::Status::fail("toy: not bound");
        const int R = s.shape.rows, W = s.shape.width;
        if ((int) s.rows.size() != R || (int) s.tokens.size() != R * W) return sm::Status::fail("toy: the step's shape disagrees");
        if (out.logits.width != W || out.logits.n_rows != R || out.logits.vocab != kVocab)
            return sm::Status::fail("toy: the window's shape disagrees with the step");
        // rows never see each other: distinct conversations only
        for (int i = 0; i < R; ++i)
            for (int j = i + 1; j < R; ++j)
                if (s.rows[(size_t) i].conv == s.rows[(size_t) j].conv) return sm::Status::fail("toy: one conversation in two rows");
        if (slow_) std::this_thread::sleep_for(std::chrono::milliseconds(3));
        if (faults().fail_at > 0 && ++calls_ == faults().fail_at) {
            faults().lost = faults().lose;
            return sm::Status::fail("toy: the injected failure");
        }
        float* base = const_cast<float*>(out.logits.rows);
        for (int r = 0; r < R; ++r) {
            sm::Status st = run(s.rows[(size_t) r], s.tokens.subspan((size_t) r * W, (size_t) W),
                                base + (size_t) r * W * kVocab, true, true);
            if (!st.ok) return st;
        }
        ++steps;
        max_rows = std::max(max_rows, R);
        return {};
    }

    sm::spec::ModelDrafter* drafter() override { return &drafter_; }
    // (host-pictures-141: null without "pic"; gl-pictures-141 review F1: the test's tower when it swapped one in)
    sm::vision::Tower* tower() override { return tower_override_ ? tower_override_ : tower_.get(); }

    int prefills = 0, steps = 0, max_rows = 0;
    std::vector<PicSeen> pic_log;   // every prefill that carried pictures (host-pictures-141)
    sm::vision::Tower* tower_override_ = nullptr;   // (review F1) the test's tower (not owned): set_tower()

private:
    ToyDrafter drafter_;
    std::unique_ptr<SyntheticTower> tower_;
    bool slow_ = false;
    int calls_ = 0;
    bool bound_ = false;
};

}  // namespace

std::vector<PicSeen>& pic_log_of(sm::Model& m) {
    return dynamic_cast<ToyModel&>(m).pic_log;
}

void set_tower(sm::Model& m, sm::vision::Tower* t) {
    dynamic_cast<ToyModel&>(m).tower_override_ = t;
}

namespace {

sm::Status ToyDrafter::propose(std::span<const sm::spec::DraftReq> reqs, sm::spec::DraftOut& out) {
    for (size_t i = 0; i < reqs.size(); ++i) {
        uint64_t h = 0;
        sm::Status st = m_.seek(reqs[i].row, h);
        if (!st.ok) return st;
        h = mix(h, reqs[i].anchor);
        const int n = std::min(reqs[i].max_drafts, std::min(out.stride, max_drafts()));
        for (int c = 0; c < n; ++c) {
            int32_t t = next_token(h);
            const uint64_t at = (uint64_t) reqs[i].row.pos + (uint64_t) c;
            if (at % 3 == 2) t = (t + 1) % kVocab;   // a wrong guess now and then
            out.tokens[i * (size_t) out.stride + (size_t) c] = t;
            if (!out.q.empty()) out.q[i * (size_t) out.stride + (size_t) c] = 1.0f;
            h = mix(h, t);
        }
        out.n[i] = n;
    }
    return {};
}

}  // namespace

sm::ModelSpec describe(const sm::ModelConfig& cfg) {
    sm::ModelSpec s;
    s.info.family = "toy";
    s.info.architecture = "toy";
    s.info.name = "toy-64";
    s.info.trained_context = cfg.max_context > 0 ? cfg.max_context : kContext;
    s.info.vocab = kVocab;
    s.info.layers = 1;
    s.caps.drafts = {sm::DraftKind::mtp};
    // (host-pictures-141: the "pic" pack's family declares its tower - the loan the planner counts and
    //  the tokens-per-picture rule; the same numbers the SyntheticTower answers)
    if (cfg.pack.find("pic") != std::string::npos) {
        s.caps.images = true;
        sm::VisionSpec v;
        v.peak_bytes = 1u << 20;
        v.tokens_per_picture = 4;
        v.served = true;
        v.on_card = cfg.pack.find("card") != std::string::npos;
        s.vision = v;
    }
    s.must.push_back(sm::WeightGroup{"none", 0, "f32", {0, 1}});
    sm::StatePart cells;
    cells.name = "cells";
    cells.bytes_per_cell = 4;
    cells.layers = {0, 1};
    sm::StatePart acc;
    acc.name = "acc";
    acc.fixed_bytes = sizeof(Acc);
    sm::StatePart win;
    win.name = "win";
    win.fixed_bytes = sizeof(Win);
    sm::StatePart meta;
    meta.name = "meta";
    meta.tiers = sm::Tier::host;
    meta.fixed_bytes = sizeof(Meta);
    s.state = {cells, acc, win, meta};
    s.det = sm::DeterminismClass::E0;
    s.answer_reserve = 64;
    return s;
}

std::unique_ptr<sm::Model> make(const sm::ModelConfig& cfg) { return std::make_unique<ToyModel>(cfg); }

void register_toy() { sm::register_family("toy", &describe, &make); }

Faults& faults() {
    static Faults f;
    return f;
}

}  // namespace toy
