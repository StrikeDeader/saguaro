// models/qfn/qfn_state.cpp - see qfn_state.hpp.
#include "qfn_state.hpp"

#include "qfn_spec.hpp"

#include "saguaro/mem/gpu_queues.hpp"
#include "saguaro_qfn/core/layer.hpp"
#include "saguaro_qfn/core/on_device.hpp"
#include "saguaro_qfn/core/session.hpp"
#include "saguaro_qfn/kernels/kv_stream.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>

namespace saguaro::model::qfn {

using strata::core::OnDevice;
using strata::core::QsaState;
using strata::core::SessionState;

namespace {
enum : size_t { kKv = 0, kScale, kPooled, kGdn, kPle, kTail, kPerStage };
const char* const kNames[kPerStage] = {"kv_q8", "kv_scale", "pooled", "gdn", "ple_hist", "indexer_tail"};
}  // namespace

struct StateBinding::Impl {
    struct Seat {
        std::vector<std::unique_ptr<SessionState>> ses;   // a stage each
        std::vector<SessionState*> view;
        std::vector<const void*> at;                      // the parts' addresses the sessions point at
        SeqState* seq = nullptr;
        uint64_t conv = 0;
        uint64_t stamp = 0;                               // the state's stamp the seat last saw
        int64_t pos = -1;                                 // ... and where it stood
        int64_t cells = 0, fitted = 0;                    // fitted: the cells its own arrays were last grown to
        uint64_t version = 0, used = 0;
        bool busy = false;
    };

    strata::core::ModelGeometry g;
    std::vector<StateStage> stages;
    std::vector<cudaStream_t> own;   // a stage each: this thread waits on it while other chats' windows run
    std::vector<char> own_mine;
    std::vector<uint64_t> bytes;
    std::vector<void*> carves;
    std::vector<int> carve_dev;
    std::vector<Seat> seats;
    int64_t max_cells = 0;
    size_t seq_part = 0;
    uint64_t tick = 0, versions = 0, stamps = 0;

    ~Impl() {
        for (size_t k = 0; k < own.size(); ++k) {
            const OnDevice on(stages[k].dev);
            if (own_mine[k] && own[k] != nullptr) (void) cudaStreamDestroy(own[k]);
        }
        for (Seat& s : seats)
            for (auto& u : s.ses)
                if (u != nullptr && u->qsa_states != nullptr) strata::core::session_release(*u);
        for (size_t i = 0; i < carves.size(); ++i) {
            const OnDevice on(carve_dev[i]);
            (void) cudaFree(carves[i]);
        }
    }

    // The conversation's seat, else the idle one over the same memory (a chat that left it: what was captured there goes
    // on), else the one used longest ago.
    int take(const SeqView& row) {
        int best = -1;
        bool same = false;
        for (size_t i = 0; i < seats.size(); ++i) {
            if (seats[i].conv == row.conv) return (int) i;
            if (seats[i].busy) continue;
            const bool here = over(seats[i], row);
            if (best < 0 || (here && !same) || (here == same && seats[i].used < seats[(size_t) best].used)) best = (int) i, same = here;
        }
        return best;
    }
    bool over(const Seat& s, const SeqView& row) const {
        for (size_t k = 0; k < stages.size() * kPerStage; ++k)
            if (s.at.size() <= 2 * k + 1 || s.at[2 * k] != region(s, row, k).base) return false;
        return true;
    }
    const PartRegion& region(const Seat& s, const SeqView& row, size_t part) const {
        const SessionState& ss = *s.ses[part / kPerStage];
        const bool host = part % kPerStage <= kScale && ss.qsa_alloc > 0 && ss.qsa_states[ss.qsa_ord0].kv_mode == 1;
        const PartView& v = row.kv.parts[part];
        return host ? v.host : v.vram;
    }

    // The arrays of `s` at the row's parts; true when an address moved.
    bool point(Seat& s, const SeqView& row, std::string& err, bool& moved) {
        std::vector<const void*> at;
        int64_t cells = max_cells;
        for (size_t k = 0; k < stages.size(); ++k)
            for (size_t q = 0; q < kPerStage; ++q) {
                const SessionState& ss = *s.ses[k];
                const PartRegion& r = region(s, row, k * kPerStage + q);
                if (r.base == nullptr && !(q == kGdn && ss.gdn_alloc == 0) && !(q != kGdn && q != kPle && ss.qsa_alloc == 0)) {
                    err = std::string("the state part ") + kNames[q] + " of stage " + std::to_string(k) + " has no memory (card " +
                          std::to_string(row.kv.parts[k * kPerStage + q].vram.cells) + " cells, host " +
                          std::to_string(row.kv.parts[k * kPerStage + q].host.cells) + ", the seat's K/V mode " +
                          std::to_string(ss.qsa_alloc > 0 ? ss.qsa_states[ss.qsa_ord0].kv_mode : -1) + ")";
                    return false;
                }
                if (q <= kPooled) cells = std::min(cells, r.cells);
                at.push_back(r.base);
                at.push_back((const void*) (uintptr_t) r.stride());   // (where the runs start)
            }
        s.cells = cells;
        for (size_t k = 0; k < stages.size(); ++k)   // (what a cleared state zeroes: the cells with memory)
            for (int64_t j = 0; j < s.ses[k]->qsa_alloc; ++j) {
                QsaState& q = s.ses[k]->qsa_states[s.ses[k]->qsa_ord0 + j];
                if (q.kv_mode != 1) q.n_slots = region(s, row, k * kPerStage + kKv).cells / g.idx_block;
                q.idx_pooled_rows = region(s, row, k * kPerStage + kPooled).cells / g.idx_block;
            }
        moved = at != s.at;
        if (!moved) return true;
        s.at = std::move(at);
        const uint64_t cell_q = (uint64_t) (g.n_head_kv * g.head_dim), cell_s = (uint64_t) (g.n_head_kv * (g.head_dim / 64) * 2);
        const uint64_t cell_p = (uint64_t) g.idx_key_dim * 4 / (uint64_t) g.idx_block, row_p = (uint64_t) g.idx_key_dim;
        for (size_t k = 0; k < stages.size(); ++k) {
            SessionState& ss = *s.ses[k];
            const PartView* v = &row.kv.parts[k * kPerStage];
            ss.gdn_state = (float*) v[kGdn].vram.base;
            ss.ple_hist = (float*) v[kPle].vram.base;
            for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
                QsaState& q = ss.qsa_states[ss.qsa_ord0 + j];
                const bool host = q.kv_mode == 1;
                const PartRegion &c = host ? v[kKv].host : v[kKv].vram, &sc = host ? v[kScale].host : v[kScale].vram;
                uint8_t *cb = (uint8_t*) c.base, *sb = (uint8_t*) sc.base;
                if (host) {   // (the kernels write through the address the card sees)
                    const OnDevice on(stages[k].dev);
                    void *cd = nullptr, *sd = nullptr;
                    if (cudaHostGetDevicePointer(&cd, cb, 0) != cudaSuccess || cudaHostGetDevicePointer(&sd, sb, 0) != cudaSuccess) {
                        (void) cudaGetLastError();
                        err = "the conversation's K/V in RAM is not pinned for the card";
                        return false;
                    }
                    cb = (uint8_t*) cd;
                    sb = (uint8_t*) sd;
                }
                int8_t* kq = (int8_t*) (cb + (uint64_t) (2 * j * c.stride()) * cell_q);
                int8_t* vq = (int8_t*) (cb + (uint64_t) ((2 * j + 1) * c.stride()) * cell_q);
                uint16_t* ks = (uint16_t*) (sb + (uint64_t) (2 * j * sc.stride()) * cell_s);
                uint16_t* vs = (uint16_t*) (sb + (uint64_t) ((2 * j + 1) * sc.stride()) * cell_s);
                if (host) {
                    q.host.k_q = kq, q.host.v_q = vq, q.host.k_scale = ks, q.host.v_scale = vs;
                } else {
                    q.k_q = kq, q.v_q = vq, q.k_scale = ks, q.v_scale = vs;
                }
                q.idx_pooled = (float*) ((uint8_t*) v[kPooled].vram.base + (uint64_t) (j * v[kPooled].vram.stride()) * cell_p);
                q.idx_tail = (float*) v[kTail].vram.base + (uint64_t) j * (uint64_t) g.idx_block * row_p;
                q.idx_dead = q.idx_tail + (uint64_t) (g.idx_block - 1) * row_p;
            }
        }
        return true;
    }

    // The pooled row of the open block holds the dead key (a completed one of the replies since dropped stands there).
    bool open_row(Seat& s, int64_t pos) {
        for (size_t k = 0; k < stages.size(); ++k) {
            const OnDevice on(stages[k].dev);
            SessionState& ss = *s.ses[k];
            for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
                const QsaState& q = ss.qsa_states[ss.qsa_ord0 + j];
                if (cudaMemcpyAsync(q.idx_pooled + pos / g.idx_block * g.idx_key_dim, q.idx_dead, (size_t) g.idx_key_dim * 4,
                                    cudaMemcpyDeviceToDevice, own[k]) != cudaSuccess)
                    return false;
            }
            if (cudaStreamSynchronize(own[k]) != cudaSuccess) return false;
        }
        return true;
    }

    // No page of an older state may be read from the card's cache.
    void forget_pages(Seat& s) {
        for (size_t k = 0; k < stages.size(); ++k) {
            const OnDevice on(stages[k].dev);
            SessionState& ss = *s.ses[k];
            for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
                const QsaState& q = ss.qsa_states[ss.qsa_ord0 + j];
                if (q.kv_mode == 1)
                    strata::kernels::kv_stream_reset(q.map, own[k], std::min(q.n_pages, strata::core::qsa_follow_backed_cells(q) / g.idx_block));
            }
            (void) cudaStreamSynchronize(own[k]);
        }
    }
};

StateBinding::StateBinding() = default;
StateBinding::~StateBinding() = default;

bool StateBinding::init(const strata::core::ModelGeometry& g, std::span<const StateStage> stages,
                        std::span<const StatePart> parts, int seats, int64_t max_cells, std::string& err) {
    auto m = std::make_unique<Impl>();
    m->g = g;
    m->stages.assign(stages.begin(), stages.end());
    m->max_cells = max_cells;
    m->seq_part = stages.size() * kPerStage;
    bool named = parts.size() > m->seq_part && parts[m->seq_part].name == "seq";
    for (size_t i = 0; named && i < m->seq_part; ++i) named = parts[i].name == kNames[i % kPerStage];
    if (!named) {
        err = "the declared state parts are not those of " + std::to_string(stages.size()) + " stages";
        return false;
    }
    m->seats.resize((size_t) std::max(1, seats));
    m->bytes.assign(stages.size(), 0);
    m->own.assign(stages.size(), nullptr);
    m->own_mine.assign(stages.size(), 0);
    for (size_t k = 0; k < stages.size(); ++k) {
        const StateStage& st = stages[k];
        const OnDevice on(st.dev);
        bool mine = false;
        if ((m->own[k] = saguaro::mem::host_wait_stream(st.dev, mine)) == nullptr) {
            (void) cudaGetLastError();
            err = "no stream for the seats on card " + std::to_string(st.dev);
            return false;
        }
        m->own_mine[k] = mine;
        const uint64_t bytes = strata::core::session_bytes(g, max_cells, st.own->k, st.layer_begin, st.layer_end, 3);
        const QsaState* rope = g.n_qsa_layers() > 0 ? &st.own->qsa_states[st.own->qsa_primary()] : nullptr;
        for (Impl::Seat& s : m->seats) {
            void* buf = nullptr;
            if (cudaMalloc(&buf, bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "the seats' sessions do not fit on card " + std::to_string(st.dev) + " (" + std::to_string(bytes >> 20) + " MiB each)";
                return false;
            }
            m->carves.push_back(buf);
            m->carve_dev.push_back(st.dev);
            m->bytes[k] += bytes;
            auto u = std::make_unique<SessionState>();
            if (strata::core::session_init(g, max_cells, st.own->k, buf, *u, st.layer_begin, st.layer_end, 3, rope) == 0) {
                err = "a seat's session could not be set up on card " + std::to_string(st.dev);
                return false;
            }
            for (int64_t j = 0; j < u->qsa_alloc; ++j) {
                const QsaState& q = u->qsa_states[u->qsa_ord0 + j];
                const bool host = parts[k * kPerStage].tiers == saguaro::model::Tier::host;
                if (!q.kv_int8 || q.idx_fp16 || (q.kv_mode == 1) != host) {
                    err = !q.kv_int8 ? "the model host serves QFN with --kv int8 alone"
                          : q.idx_fp16 ? "the model host does not serve SAGUARO_IDX_FP16"
                                       : "the load streams the K/V and the declared parts do not (or the reverse)";
                    return false;
                }
            }
            s.view.push_back(u.get());
            s.ses.push_back(std::move(u));
        }
    }
    p_ = std::move(m);
    return true;
}

static int64_t window_cells(int64_t end) {
    constexpr int64_t kStep = 4096;
    return (end + 64 + kStep - 1) / kStep * kStep;
}

bool StateBinding::window_holds(const RowState& row, int64_t end) const {
    for (size_t k = 0; k < row.stages.size(); ++k) {
        const OnDevice on(p_->stages[k].dev);
        const SessionState& ss = *row.stages[k];
        for (int64_t j = 0; j < ss.qsa_alloc; ++j)
            if (strata::core::qsa_window_short(ss.qsa_states[ss.qsa_ord0 + j], window_cells(end)) > 0) return false;
    }
    return true;
}

bool StateBinding::fit_window(const RowState& row, int64_t end, int& dev, const std::function<void(int, uint64_t)>& room) {
    const int64_t cells = window_cells(end);
    for (size_t k = 0; k < row.stages.size(); ++k) {
        const OnDevice on(dev = p_->stages[k].dev);
        const SessionState& ss = *row.stages[k];
        uint64_t more = 0;
        for (int64_t j = 0; (room || grows) && j < ss.qsa_alloc; ++j) more += strata::core::qsa_window_short(ss.qsa_states[ss.qsa_ord0 + j], cells);
        if (more > 0 && grows) grows();
        if (more > 0 && room) room(dev, more);
        for (int64_t j = 0; j < ss.qsa_alloc; ++j)
            if (!strata::core::qsa_window_back(ss.qsa_states[ss.qsa_ord0 + j], cells)) return false;
    }
    return true;
}

int StateBinding::seats() const { return p_ ? (int) p_->seats.size() : 0; }
SessionState& StateBinding::session(size_t stage, int seat) const { return *p_->seats[(size_t) seat].ses[stage]; }
uint64_t StateBinding::device_bytes(size_t stage) const { return p_->bytes[stage]; }

bool StateBinding::bind(const SeqView& row, RowState& out, std::string& err) {
    Impl& m = *p_;
    if (row.kv.parts.size() <= m.seq_part) {
        err = "conversation " + std::to_string(row.conv) + " came without its state parts";
        return false;
    }
    const int i = m.take(row);
    if (i < 0) {
        err = "every seat has work under way";
        return false;
    }
    Impl::Seat& s = m.seats[(size_t) i];
    const bool other = s.conv != row.conv;
    s.conv = 0;   // (an error on the way leaves the seat to nobody)
    s.used = ++m.tick;
    bool moved = false;
    if (!m.point(s, row, err, moved)) {
        s.at.clear();
        return false;
    }
    s.seq = (SeqState*) row.kv.parts[m.seq_part].host.base;
    if (s.seq == nullptr) {
        err = "the state part seq has no memory";
        return false;
    }
    // the arrays the seat keeps itself (a streamed state's page table, the shared RoPE rows) as far as the parts go
    if (grows && (moved || s.cells > s.fitted)) grows();
    for (size_t k = 0; k < m.stages.size(); ++k) {
        const OnDevice on(m.stages[k].dev);
        if (!strata::core::session_host_fit(*s.ses[k], s.cells)) {
            err = "no VRAM is left for " + std::to_string(s.cells) + " cells of context (out of memory)";
            return false;
        }
    }
    s.fitted = s.cells;
    if (row.pos == 0) {
        for (size_t k = 0; k < m.stages.size(); ++k) {
            const OnDevice on(m.stages[k].dev);
            strata::core::session_zero(*s.ses[k], m.g, nullptr, m.own[k]);
            if (cudaStreamSynchronize(m.own[k]) != cudaSuccess) {
                err = "the conversation's state could not be cleared";
                return false;
            }
        }
        *s.seq = SeqState{};
        s.seq->bound = 1;
        s.seq->stamp = ++m.stamps;
    } else {
        if (s.seq->bound == 0 || s.seq->pos != row.pos) {
            err = "conversation " + std::to_string(row.conv) + " asks for position " + std::to_string(row.pos) +
                  ", its state stands at " + std::to_string(s.seq->bound == 0 ? 0 : s.seq->pos);
            return false;
        }
        m.stamps = std::max(m.stamps, s.seq->stamp);   // (one read back from disk)
        if (other || moved || s.stamp != s.seq->stamp) {   // set back, restored or moved since
            m.forget_pages(s);
            if (!m.open_row(s, row.pos)) {
                err = "the conversation's indexer could not be set back";
                return false;
            }
        }
        for (auto& u : s.ses) {
            u->ple_prev[0] = s.seq->prev[0];
            u->ple_prev[1] = s.seq->prev[1];
            u->rope_level = s.seq->rope_level;
        }
    }
    s.stamp = s.seq->stamp;
    s.pos = row.pos;
    s.conv = row.conv;
    if (moved || s.version == 0) s.version = ++m.versions;
    out.seat = i;
    out.stages = s.view;
    out.version = s.version;
    return true;
}

void StateBinding::stand(const RowState& row, int64_t pos, std::span<const int32_t> tail) {
    Impl::Seat& s = p_->seats[(size_t) row.seat];
    SeqState& q = *s.seq;
    const size_t n = tail.size();
    if (n >= 2) q.prev[0] = tail[n - 2], q.prev[1] = tail[n - 1];
    else if (n == 1) q.prev[0] = q.prev[1], q.prev[1] = tail[0];
    q.pos = pos;
    q.rope_level = (int32_t) s.ses[0]->rope_level;
    q.stamp = ++p_->stamps;
    for (auto& u : s.ses) u->ple_prev[0] = q.prev[0], u->ple_prev[1] = q.prev[1];
    s.stamp = q.stamp;
    s.pos = pos;
}

SeqState StateBinding::seq_at(const RowState& row, int64_t pos, std::span<const int32_t> tail) {
    const Impl::Seat& s = p_->seats[(size_t) row.seat];
    SeqState q = *s.seq;
    if (const size_t n = tail.size(); n >= 2) q.prev[0] = tail[n - 2], q.prev[1] = tail[n - 1];
    q.pos = pos;
    q.rope_level = (int32_t) s.ses[0]->rope_level;
    while (q.n_pictures > 0 && q.pictures[q.n_pictures - 1].at >= pos) q.pictures[--q.n_pictures] = {};
    q.stamp = ++p_->stamps;
    return q;
}

int64_t StateBinding::standing(const RowState& row) const { return p_->seats[(size_t) row.seat].pos; }

void StateBinding::set_level(const RowState& row, int level) {
    Impl::Seat& s = p_->seats[(size_t) row.seat];
    for (auto& u : s.ses) u->rope_level = level;
    s.seq->rope_level = level;
}

int StateBinding::level(const RowState& row) const { return (int) p_->seats[(size_t) row.seat].seq->rope_level; }

bool StateBinding::any_long() const {
    for (const Impl::Seat& s : p_->seats)
        if (s.conv != 0 && !s.ses.empty() && s.ses[0]->rope_level != 0) return true;
    return false;
}

bool StateBinding::turn_dead_key(const RowState& row, float k, std::string& err) {
    Impl& m = *p_;
    Impl::Seat& s = m.seats[(size_t) row.seat];
    std::vector<float> f((size_t) m.g.n_rot);
    for (size_t i = 0; i < m.stages.size(); ++i) {
        const OnDevice on(m.stages[i].dev);
        SessionState& ss = *s.ses[i];
        for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
            float* dead = ss.qsa_states[ss.qsa_ord0 + j].idx_dead;
            bool ok = cudaMemcpy(f.data(), dead, f.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
            for (float& x : f) x *= k;
            ok = ok && cudaMemcpy(dead, f.data(), f.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess;
            if (!ok) {
                err = "the conversation's indexer could not be moved to YaRN";
                return false;
            }
        }
    }
    if (m.open_row(s, s.pos)) return true;
    err = "the conversation's indexer could not be moved to YaRN";
    return false;
}

void StateBinding::drop_pictures(const RowState& row, int64_t from) {
    SeqState& q = *p_->seats[(size_t) row.seat].seq;
    while (q.n_pictures > 0 && q.pictures[q.n_pictures - 1].at >= from) --q.n_pictures;
}

bool StateBinding::add_pictures(const RowState& row, std::span<const PictureRows> pictures, std::string& err) {
    SeqState& q = *p_->seats[(size_t) row.seat].seq;
    for (const PictureRows& p : pictures) {
        if (p.nx < 1 || p.ny < 1 || (int64_t) p.nx * p.ny != p.n) {
            err = "the picture at position " + std::to_string(p.pos) + " has no grid of " + std::to_string(p.n) + " tokens";
            return false;
        }
        if (q.n_pictures > 0 && p.pos <= q.pictures[q.n_pictures - 1].at) continue;   // (it is there already)
        if (q.n_pictures >= kMaxPictures) {
            err = "a conversation holds at most " + std::to_string(kMaxPictures) + " pictures";
            return false;
        }
        q.pictures[q.n_pictures++] = {(int32_t) p.pos, (int32_t) p.nx, (int32_t) p.ny};
    }
    return true;
}

int StateBinding::pictures(const RowState& row) const { return p_->seats[(size_t) row.seat].seq->n_pictures; }

int64_t StateBinding::pictures_end(const RowState& row) const {
    const SeqState& q = *p_->seats[(size_t) row.seat].seq;
    if (q.n_pictures == 0) return 0;
    const PictureRun& p = q.pictures[q.n_pictures - 1];
    return (int64_t) p.at + (int64_t) p.nx * p.ny;
}

uint64_t StateBinding::pictures_key(const RowState& row) const {
    const SeqState& q = *p_->seats[(size_t) row.seat].seq;
    if (q.n_pictures == 0) return 0;
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < q.n_pictures; ++i)
        for (const int32_t x : {q.pictures[i].at, q.pictures[i].nx, q.pictures[i].ny}) h = (h ^ (uint32_t) x) * 1099511628211ull;
    return h | 1;
}

// generate.cpp's rule: text counts on in all three; a picture's cells share t, h and w follow its grid, and the text
// after it goes on at t + max(nx, ny).
int32_t StateBinding::positions(const RowState& row, int64_t n, std::vector<int32_t>& thw) const {
    const SeqState& q = *p_->seats[(size_t) row.seat].seq;
    thw.resize((size_t) n * 3);
    auto put = [&](int64_t c, int32_t t, int32_t h, int32_t w) {
        if (c < n) thw[(size_t) c * 3] = t, thw[(size_t) c * 3 + 1] = h, thw[(size_t) c * 3 + 2] = w;
    };
    int64_t c = 0;
    int32_t p = 0;
    for (int i = 0; i < q.n_pictures; ++i) {
        const PictureRun& r = q.pictures[i];
        for (; c < r.at; ++c, ++p) put(c, p, p, p);
        for (int32_t j = 0; j < r.nx * r.ny; ++j, ++c) put(c, p, p + j / r.nx, p + j % r.nx);
        p += std::max(r.nx, r.ny);
    }
    const int32_t delta = p - (int32_t) c;
    for (; c < n; ++c, ++p) put(c, p, p, p);
    return delta;
}

void StateBinding::busy(const RowState& row, bool on) { p_->seats[(size_t) row.seat].busy = on; }

}  // namespace saguaro::model::qfn
