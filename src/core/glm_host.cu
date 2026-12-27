// src/core/glm_host.cu - the engine under the shared model host (models/glm): the conversations' state is memory the
// host allocated, handed in for one call.
//
// Every state pointer of a part is `state_` plus an offset (glm_multi.cu's seq_bind swaps the same members), so a call
// binds a conversation by pointing them at the host's regions: the fixed part (seq_layout's arena without the latent
// rows) is `state_`, the latent rows and the pooled indexer keys are regions of their own, reached by the distance from
// it - as the elastic layout reaches its caches inside one reservation, pool_x_ null.
#include "glm_rows_state.hpp"

#include <cstdint>
#include <cstring>

namespace maya::core {

namespace {
// the fixed part's last bytes: which position the recurrent states stand at
struct HostMark {
    uint64_t magic = 0;
    int64_t pos = -1;
};
constexpr uint64_t kHostMagic = 0x31484d4c47ull;   // "GLMH1"

int64_t floats_from(const float* base, const void* p) {
    return ((int64_t) (intptr_t) p - (int64_t) (intptr_t) base) / (int64_t) sizeof(float);
}
bool stands_at(const HostMark& m, int64_t pos, std::string& err) {   // (the KDA states serve the one position they stand at)
    if (m.magic == kHostMagic && m.pos == pos) return true;
    err = "the conversation's recurrent state stands at " +
          (m.magic == kHostMagic ? std::to_string(m.pos) : std::string("no position")) + ", not at " + std::to_string(pos);
    return false;
}
}  // namespace

Glm5Model::HostPart Glm5Model::host_part() const {
    HostPart h;
    h.dev = dev_;
    h.l0 = l0_;
    h.l1 = l1_;
    int64_t floats = (int64_t) 2 * g_.hc * g_.n_embd;
    for (int il = l0_; il < l1_; ++il) {
        if (g_.is_recr(il)) {
            floats += (int64_t) g_.d_inner() * g_.kda_head_dim + (int64_t) 3 * g_.d_inner() * (g_.d_conv - 1);
        } else {
            floats += (int64_t) 2 * g_.idx_key * ik_ring_;
            ++h.runs;
        }
    }
    h.fixed_bytes = (uint64_t) floats * sizeof(float) + kHostMarkBytes;
    h.lat_row = lat_q8_ ? (uint64_t) maya::kernels::glmf::lat8_rec_bytes(g_.kv_lora) : (uint64_t) g_.kv_lora * 2;
    h.pool_row = (uint64_t) g_.idx_key * sizeof(float) / (uint64_t) g_.idx_kpool;
    return h;
}

std::vector<Glm5Model::HostPart> Glm5Model::host_parts() const {
    std::vector<HostPart> r;
    for (const Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) r.push_back(m->host_part());
    return r;
}

// One conversation's regions on one part, as the engine's offsets from its fixed part.
struct Glm5Model::HostConv {
    float* state = nullptr;
    int64_t pos = 0, cells = 0;
    std::vector<int64_t> kda_S, kda_conv, dsa_lat, dsa_ik, dsa_ig, dsa_pool;
    std::array<const void*, 3> caches{};   // what a captured graph depends on beside `state`
};

// A step under way: its rows on every part, each part's pinned buffers and its last event.
struct Glm5Model::HostLane {
    struct Part {
        std::vector<HostConv> row;
        HostMark *was = nullptr, *now = nullptr;   // pinned, one a row: the mark found, the mark left
        float *emb_h = nullptr, *hop_h = nullptr;  // pinned, one a row
        std::vector<cudaEvent_t> ev_hop;
        cudaEvent_t done = nullptr;
        bool sent = false;
    };
    std::vector<Part> part;
    int cap = 0, n = 0;
    bool busy = false, settled = false;   // begun and not finished; its events waited for already
    std::string failed;
};

bool Glm5Model::host_open(const HostState& s, int64_t pos, HostConv& c, std::string& err) {
    const HostPart h = host_part();
    if (s.fixed == nullptr || s.fixed_bytes < h.fixed_bytes ||
        (h.runs > 0 && (s.lat == nullptr || s.pool == nullptr || s.cells <= 0 || s.cells % g_.idx_kpool != 0))) {
        err = "glm host: CUDA" + std::to_string(dev_) + ": the conversation's regions do not fit the layout (fixed " +
              std::to_string(s.fixed_bytes) + " of " + std::to_string(h.fixed_bytes) + " bytes, " +
              std::to_string(s.cells) + " cells)";
        return false;
    }
    c.state = (float*) s.fixed;
    c.pos = pos;
    c.cells = h.runs > 0 ? s.cells : max_ctx_;
    c.caches = {s.lat, s.pool, (const void*) (intptr_t) s.cells};
    c.kda_S = kda_S_;   // (the sizes)
    c.kda_conv = kda_conv_;
    c.dsa_lat = dsa_lat_;
    c.dsa_ik = dsa_ik_;
    c.dsa_ig = dsa_ig_;
    c.dsa_pool = dsa_pool_;
    int64_t at = (int64_t) 2 * g_.hc * g_.n_embd;
    int64_t run = 0;
    for (int il = l0_; il < l1_; ++il) {
        if (g_.is_recr(il)) {
            c.kda_S[(size_t) il] = at;
            at += (int64_t) g_.d_inner() * g_.kda_head_dim;
            c.kda_conv[(size_t) il] = at;
            at += (int64_t) 3 * g_.d_inner() * (g_.d_conv - 1);
        } else {
            c.dsa_ik[(size_t) il] = at;
            at += (int64_t) g_.idx_key * ik_ring_;
            c.dsa_ig[(size_t) il] = at;
            at += (int64_t) g_.idx_key * ik_ring_;
            c.dsa_lat[(size_t) il] = floats_from(c.state, (const char*) s.lat + run * s.cells * (int64_t) h.lat_row);
            c.dsa_pool[(size_t) il] = floats_from(c.state, (const char*) s.pool + run * s.cells * (int64_t) h.pool_row);
            ++run;
        }
    }
    return true;
}

void Glm5Model::host_use(const HostConv& c) {
    state_ = c.state;
    state_bytes_ = host_part().fixed_bytes;
    pos_ = c.pos;
    kda_S_ = c.kda_S;
    kda_conv_ = c.kda_conv;
    dsa_lat_ = c.dsa_lat;
    dsa_ik_ = c.dsa_ik;
    dsa_ig_ = c.dsa_ig;
    dsa_pool_ = c.dsa_pool;
    host_cells_ = c.cells;
    mtp_hx_pos_ = -1;
    // a captured layer graph holds the caches' addresses and is found again by the residual's alone (LayerGraphs::Key):
    // a conversation whose caches moved (the host grew or parked them) drops them
    auto [it, fresh] = host_seen_.try_emplace(c.state, c.caches);
    if (fresh || it->second == c.caches) return;
    it->second = c.caches;
    if (fast_->kda_graphs.captures == 0) return;
    cudaDeviceSynchronize();   // (another conversation's step may still run one)
    fast_->kda_graphs.clear();
    ++fast_->kda_graphs.invalidations;
    host_seen_.clear();
    host_seen_.emplace(c.state, c.caches);
}

void Glm5Model::host_route_clear() {
    if (fast_->md.route_err_d == nullptr) return;
    cudaMemsetAsync(fast_->md.route_err_d, 0, sizeof(int), fast_->cs);
    if (cudaStreamSynchronize(fast_->cs) == cudaSuccess && fast_->route_error_h) *fast_->route_error_h = 0;
}

bool Glm5Model::host_bind_part(const HostState& s, int64_t pos, std::string& err) {
    const std::string who = "glm host: CUDA" + std::to_string(dev_) + ": ";
    HostConv c;
    if (!host_open(s, pos, c, err)) return false;
    cudaSetDevice(dev_);
    const uint64_t fixed = host_part().fixed_bytes;
    if (pos > 0) {
        HostMark m;
        if (cudaMemcpy(&m, (char*) s.fixed + fixed - kHostMarkBytes, sizeof m, cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            err = who + "the conversation's position could not be read";
            return false;
        }
        if (!stands_at(m, pos, err)) {
            err = who + err;
            return false;
        }
    }
    host_use(c);
    if (pos == 0) cudaMemsetAsync(s.fixed, 0, (size_t) fixed, fast_->cs);
    if (pos == 0 || host_failed_) host_route_clear();
    host_failed_ = false;
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        err = who + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool Glm5Model::host_bind(const std::vector<HostState>& parts, int64_t pos, std::string& err) {
    if (!host_quiet(err)) return false;   // (a read lends the pool's slots and takes the parts' scratch)
    size_t i = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get(), ++i) {
        if (!m->host_state_ || m->fast_ == nullptr || !m->el_.empty() || !m->seq_.empty() || m->kv_ != nullptr ||
            m->mtp_il_ >= 0 || i >= parts.size()) {
            err = "glm host: the engine was not loaded for the host's state";
        } else if (m->host_bind_part(parts[i], pos, err)) {
            continue;
        }
        std::string ignored;
        (void) host_unbind(false, ignored);
        return false;
    }
    cudaSetDevice(dev_);
    return true;
}

bool Glm5Model::host_unbind(bool ok, std::string& err) {
    const int64_t pos = pos_;
    bool good = true;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (m->state_ == nullptr) continue;
        cudaSetDevice(m->dev_);
        // the host may move or free the regions once this returns, and a prompt read also works on its helpers' streams
        cudaError_t e = cudaDeviceSynchronize();
        HostMark k;
        k.magic = kHostMagic;
        k.pos = ok ? pos : -1;   // (a call that failed left the recurrent states anywhere)
        if (e == cudaSuccess)
            e = cudaMemcpy((char*) m->state_ + m->state_bytes_ - kHostMarkBytes, &k, sizeof k, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            cudaGetLastError();
            if (good && ok) err = "glm host: CUDA" + std::to_string(m->dev_) + ": " + cudaGetErrorString(e);
            good = false;
        }
        m->host_drop();
        m->host_failed_ = !ok || e != cudaSuccess;
    }
    cudaSetDevice(dev_);
    return good;
}

bool Glm5Model::host_logits(float* dst, bool on_device, std::string& err) {
    Glm5Model* tail = this;
    while (tail->split_next_) tail = tail->split_next_.get();
    cudaSetDevice(tail->dev_);
    cudaError_t e = cudaMemcpyAsync(dst, tail->sc_ + tail->sc_logits, (size_t) g_.n_vocab * sizeof(float),
                                    on_device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost, tail->fast_->cs);
    if (e == cudaSuccess) e = cudaStreamSynchronize(tail->fast_->cs);
    if (e != cudaSuccess) {
        cudaGetLastError();
        err = std::string("glm host: the logits: ") + cudaGetErrorString(e);
    }
    cudaSetDevice(dev_);
    return e == cudaSuccess;
}

// ---- the step

// Rows [at, at + n) of the lane's step through every part.  One row goes through the token path's layers, several
// through the batched ones; the rest is the same for both.
bool Glm5Model::host_issue(HostLane& L, const std::vector<HostRow>& rows, int at, int n, bool on_device, std::string& err) {
    const int64_t hop = (int64_t) g_.hc * g_.n_embd;
    int32_t tokens[gf::kMaxMvNt];
    for (int i = 0; i < n; ++i) tokens[i] = rows[(size_t) (at + i)].token;
    const auto bind = [&](Glm5Model& m, RowSeq* rw) {
        HostLane::Part& P = L.part[(size_t) m.part_];
        for (int i = 0; i < n; ++i) {
            const HostConv& c = P.row[(size_t) (at + i)];
            RowSeq r;
            r.seq = at + i;
            r.state = c.state;
            r.p = c.pos;
            r.ring = m.ik_ring_;
            r.kda_S = &c.kda_S;
            r.kda_conv = &c.kda_conv;
            r.dsa_lat = &c.dsa_lat;
            r.dsa_ik = &c.dsa_ik;
            r.dsa_ig = &c.dsa_ig;
            r.dsa_pool = &c.dsa_pool;
            r.pool = c.state;
            r.Rc = r.res = c.state;
            r.Ro = c.state + hop;
            r.emb_h = P.emb_h + (int64_t) (at + i) * g_.n_embd;
            r.hop_h = P.hop_h + (int64_t) (at + i) * hop;
            r.ev_hop = P.ev_hop[(size_t) (at + i)];
            rw[i] = r;
        }
        return true;
    };
    const auto layers = [&](Glm5Model& m, RowSeq* rw) {
        if (n > 1) return m.rows_layers(rw, n, err);
        m.host_use(L.part[(size_t) m.part_].row[(size_t) at]);
        m.pos_ = rw[0].p + 1;   // (as multi_issue: past the token the layers write)
        return m.fast_layers(rw[0].p, m.part_ > 0, err);
    };
    RowSeq rw[gf::kMaxMvNt];
    Glm5Model* tail = nullptr;
    if (!rows_pass(bind, layers, tokens, n, rw, tail, err)) return false;
    cudaSetDevice(tail->dev_);
    if (!(n > 1 ? tail->rows_head(rw, nullptr, n, err) : tail->token_head(err))) return false;
    // (the next group's head writes the same rows: the copies go right behind this one's)
    const float* const from = n > 1 ? tail->rows_->logits : tail->sc_ + tail->sc_logits;
    for (int i = 0; i < n; ++i)
        cudaMemcpyAsync(rows[(size_t) (at + i)].logits, from + (size_t) i * (size_t) g_.n_vocab,
                        (size_t) g_.n_vocab * sizeof(float),
                        on_device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost, tail->fast_->cs);
    return true;
}

bool Glm5Model::host_begin(int lane, const std::vector<HostRow>& rows, bool on_device, std::string& err) {
    const int n = (int) rows.size();
    if (!host_state_ || fast_ == nullptr || lane < 0 || lane >= host_lanes() || n < 1) {
        err = "glm host: a step of " + std::to_string(n) + " rows in lane " + std::to_string(lane) + " of " +
              std::to_string(host_lanes());
        return false;
    }
    if ((int) host_lane_.size() < host_lanes()) host_lane_.resize((size_t) host_lanes(), nullptr);
    if (host_lane_[(size_t) lane] == nullptr) host_lane_[(size_t) lane] = new HostLane();
    HostLane& L = *host_lane_[(size_t) lane];
    if (L.busy) {
        err = "glm host: lane " + std::to_string(lane) + " still has a step under way";
        return false;
    }
    if (!host_reserve(L, n, err)) return false;
    bool idle = true;
    for (const HostLane* o : host_lane_) idle = idle && (o == nullptr || !o->busy || o->settled);
    // between steps, the devices idle: finished promotions go live, as the token path does before every token; with
    // steps always under way, every 32 rounds of them
    if (!idle && ++host_steps_ >= 32 * host_lanes()) {
        if (!host_quiet(err)) return false;
        idle = true;
    }
    if (idle) {
        host_steps_ = 0;
        for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
            cudaSetDevice(m->dev_);
            if (m->host_failed_) m->host_route_clear();
            m->host_failed_ = false;
        }
        if (!multi_boundary(err)) return false;
    }
    L.n = n;
    L.settled = false;
    L.failed.clear();
    size_t k = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get(), ++k) {
        L.part[k].sent = false;
        for (int i = 0; i < n; ++i) {
            const HostRow& r = rows[(size_t) i];
            if (k >= r.parts.size() || !m->host_open(r.parts[k], r.pos, L.part[k].row[(size_t) i], err)) {
                if (err.empty()) err = "glm host: a row without its regions on every card";
                return false;
            }
            if (!host_step_fits(r.pos, L.part[k].row[(size_t) i].cells, m->max_ctx_)) {
                err = "glm host: a step at " + std::to_string(r.pos) + " passes the conversation's cells";
                return false;
            }
        }
    }
    // from here on the rows' states are written: a failure marks them (host_settle)
    const uint64_t mark_at = kHostMarkBytes;
    k = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get(), ++k) {
        HostLane::Part& P = L.part[k];
        P.sent = true;
        cudaSetDevice(m->dev_);
        const uint64_t fixed = m->host_part().fixed_bytes;
        for (int i = 0; i < n; ++i) {
            char* const S = (char*) P.row[(size_t) i].state;
            P.now[i].magic = kHostMagic;
            P.now[i].pos = rows[(size_t) i].pos + 1;
            if (rows[(size_t) i].pos > 0) {
                cudaMemcpyAsync(P.was + i, S + fixed - mark_at, sizeof(HostMark), cudaMemcpyDeviceToHost, m->fast_->cs);
            } else {
                P.was[i] = HostMark{kHostMagic, 0};
                cudaMemsetAsync(S, 0, (size_t) fixed, m->fast_->cs);
            }
        }
    }
    struct ProfOff {   // (the token path's profiler collects one token's marks at a time)
        std::vector<std::pair<FastState*, bool>> was;
        ~ProfOff() { for (auto& w : was) w.first->prof_on = w.second; }
    } prof_off;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        prof_off.was.emplace_back(m->fast_, m->fast_->prof_on);
        m->fast_->prof_on = false;
    }
    bool ok = true;
    for (int at = 0; ok && at < n; at += host_rows_) ok = host_issue(L, rows, at, std::min(host_rows_, n - at), on_device, err);
    k = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get(), ++k) {
        HostLane::Part& P = L.part[k];
        cudaSetDevice(m->dev_);
        const uint64_t fixed = m->host_part().fixed_bytes;
        for (int i = 0; ok && i < n; ++i)
            cudaMemcpyAsync((char*) P.row[(size_t) i].state + fixed - mark_at, P.now + i, sizeof(HostMark),
                            cudaMemcpyHostToDevice, m->fast_->cs);
        cudaEventRecord(P.done, m->fast_->cs);
        m->host_drop();   // (what is queued holds its own addresses)
    }
    cudaSetDevice(dev_);
    if (const cudaError_t e = cudaGetLastError(); ok && e != cudaSuccess) {
        err = std::string("glm host: a step: ") + cudaGetErrorString(e);
        ok = false;
    }
    if (!ok) {
        L.failed = err;
        host_settle(L);
        return false;
    }
    L.busy = true;
    return true;
}

// Waits for the lane's step on every part and checks it; a failed one leaves states that serve nothing but position 0.
void Glm5Model::host_settle(HostLane& L) {
    std::string& err = L.failed;
    size_t k = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get(), ++k) {
        cudaSetDevice(m->dev_);
        std::string e;
        if (!glmfast::wait_event(L.part[k].done, "glm host step", e) && err.empty()) err = e;
        if (err.empty()) (void) m->fast_->route_ok(err);
    }
    if (err.empty() && gf::launch_errors() > 0)
        err = "glm host: " + std::to_string(gf::launch_errors()) + " kernel launch(es) failed (see stderr)";
    for (size_t p = 0; err.empty() && p < L.part.size(); ++p)
        for (int i = 0; err.empty() && i < L.n; ++i)
            if (!stands_at(L.part[p].was[i], L.part[p].row[(size_t) i].pos, err)) err = "glm host: " + err;
    L.settled = true;
    if (!err.empty()) {
        k = 0;
        for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get(), ++k) {
            m->host_failed_ = true;
            if (!L.part[k].sent) continue;
            cudaSetDevice(m->dev_);
            const uint64_t fixed = m->host_part().fixed_bytes;
            const HostMark none{kHostMagic, -1};
            for (int i = 0; i < L.n; ++i)
                cudaMemcpy((char*) L.part[k].row[(size_t) i].state + fixed - kHostMarkBytes, &none, sizeof none,
                           cudaMemcpyHostToDevice);
        }
        cudaGetLastError();
    }
    cudaSetDevice(dev_);
}

bool Glm5Model::host_landed(int lane) const {
    if (lane < 0 || lane >= (int) host_lane_.size() || host_lane_[(size_t) lane] == nullptr) return true;
    const HostLane& L = *host_lane_[(size_t) lane];
    if (!L.busy || L.settled) return true;
    for (const HostLane::Part& P : L.part)
        if (cudaEventQuery(P.done) == cudaErrorNotReady) return false;
    return true;
}

bool Glm5Model::host_finish(int lane, std::string& err) {
    if (lane < 0 || lane >= (int) host_lane_.size() || host_lane_[(size_t) lane] == nullptr) return true;
    HostLane& L = *host_lane_[(size_t) lane];
    if (!L.busy) return true;
    if (!L.settled) host_settle(L);
    L.busy = false;
    if (L.failed.empty()) return true;
    err = L.failed;
    return false;
}

bool Glm5Model::host_quiet(std::string& err) {
    (void) err;   // (a failed step is reported by its own host_finish)
    for (HostLane* L : host_lane_)
        if (L != nullptr && L->busy && !L->settled) host_settle(*L);
    return true;
}

// Pinned buffers for n rows of a lane, on every part.
bool Glm5Model::host_reserve(HostLane& L, int n, std::string& err) {
    if (n <= L.cap) return true;
    host_lane_free(L);
    L.part.resize((size_t) n_parts_);
    size_t k = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get(), ++k) {
        HostLane::Part& P = L.part[k];
        cudaSetDevice(m->dev_);
        P.row.resize((size_t) n);
        P.ev_hop.assign((size_t) n, nullptr);
        bool ok = cudaHostAlloc((void**) &P.was, (size_t) n * sizeof(HostMark), cudaHostAllocPortable) == cudaSuccess &&
                  cudaHostAlloc((void**) &P.now, (size_t) n * sizeof(HostMark), cudaHostAllocPortable) == cudaSuccess &&
                  cudaHostAlloc((void**) &P.emb_h, (size_t) n * (size_t) g_.n_embd * sizeof(float), cudaHostAllocPortable) ==
                      cudaSuccess &&
                  cudaHostAlloc((void**) &P.hop_h, (size_t) n * (size_t) g_.hc * (size_t) g_.n_embd * sizeof(float),
                                cudaHostAllocPortable) == cudaSuccess &&
                  cudaEventCreateWithFlags(&P.done, cudaEventDisableTiming) == cudaSuccess;
        for (auto& e : P.ev_hop) ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
            host_lane_free(L);
            err = "glm host: a step's pinned buffers did not allocate";
            return false;
        }
    }
    cudaSetDevice(dev_);
    L.cap = n;
    return true;
}

void Glm5Model::host_lane_free(HostLane& L) {
    size_t k = 0;
    for (Glm5Model* m = this; m != nullptr && k < L.part.size(); m = m->split_next_.get(), ++k) {
        HostLane::Part& P = L.part[k];
        cudaSetDevice(m->dev_);
        for (void* p : {(void*) P.was, (void*) P.now, (void*) P.emb_h, (void*) P.hop_h})
            if (p != nullptr) cudaFreeHost(p);
        for (cudaEvent_t e : P.ev_hop)
            if (e != nullptr) cudaEventDestroy(e);
        if (P.done != nullptr) cudaEventDestroy(P.done);
    }
    cudaSetDevice(dev_);
    L.part.clear();
    L.cap = 0;
}

void Glm5Model::host_free() {
    std::string ignored;
    (void) host_quiet(ignored);
    for (HostLane* L : host_lane_)
        if (L != nullptr) {
            host_lane_free(*L);
            delete L;
        }
    host_lane_.clear();
}

void Glm5Model::host_drop() {
    state_ = nullptr;
    state_bytes_ = 0;
    host_cells_ = 0;
}

uint64_t Glm5Model::host_give(int dev, uint64_t bytes) {
    std::string ignored;
    (void) host_quiet(ignored);   // (the pool moves with nothing in flight)
    uint64_t got = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (m->dev_ != dev) continue;
        if (m->elp_ == nullptr) {   // (free since the load)
            const uint64_t n = std::min(bytes, m->host_spare_ - m->host_lent_);
            m->host_lent_ += n;
            got += n;
            continue;
        }
        const size_t was = m->el_budget_;
        std::string why;
        if (!m->pool_give((size_t) bytes, why)) std::fprintf(stderr, "%s\n", why.c_str());
        got += m->el_budget_ - was;
    }
    cudaSetDevice(dev_);
    return got;
}

uint64_t Glm5Model::host_take(int dev, uint64_t bytes) {
    std::string ignored;
    (void) host_quiet(ignored);   // (the pool moves with nothing in flight)
    uint64_t got = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (m->dev_ != dev) continue;
        if (m->elp_ == nullptr) {
            const uint64_t n = std::min(bytes, m->host_lent_);
            m->host_lent_ -= n;
            got += n;
            continue;
        }
        // (pool_take_back takes the budget past what the contexts hold: all but `bytes` of what the pool gave is held)
        const size_t gave = m->el_budget_;
        m->el_backed_ = gave - (size_t) std::min<uint64_t>(gave, bytes);
        m->pool_take_back();
        m->el_backed_ = 0;
        got += gave - m->el_budget_;
    }
    cudaSetDevice(dev_);
    return got;
}

}  // namespace maya::core
