// src/core/glm_host.cu - the engine under the shared model host (models/glm): the conversations' state is memory the
// host allocated, handed in for one call.
//
// Every state pointer of a part is `state_` plus an offset (glm_multi.cu's seq_bind swaps the same members), so a call
// binds a conversation by pointing them at the host's regions: the fixed part (seq_layout's arena without the latent
// rows) is `state_`, the latent rows and the pooled indexer keys are regions of their own, reached by the distance from
// it - as the elastic layout reaches its caches inside one reservation, pool_x_ null.
#include "glm_fast_state.hpp"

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

bool Glm5Model::host_bind_part(const HostState& s, int64_t pos, std::string& err) {
    const HostPart h = host_part();
    const std::string who = "glm host: CUDA" + std::to_string(dev_) + ": ";
    if (s.fixed == nullptr || s.fixed_bytes < h.fixed_bytes ||
        (h.runs > 0 && (s.lat == nullptr || s.pool == nullptr || s.cells <= 0 || s.cells % g_.idx_kpool != 0))) {
        err = who + "the conversation's regions do not fit the layout (fixed " + std::to_string(s.fixed_bytes) + " of " +
              std::to_string(h.fixed_bytes) + " bytes, " + std::to_string(s.cells) + " cells)";
        return false;
    }
    cudaSetDevice(dev_);
    char* const mark = (char*) s.fixed + h.fixed_bytes - kHostMarkBytes;
    if (pos > 0) {
        HostMark m;
        if (cudaMemcpy(&m, mark, sizeof m, cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            err = who + "the conversation's position could not be read";
            return false;
        }
        if (m.magic != kHostMagic || m.pos != pos) {   // (the KDA states serve the one position they stand at)
            err = who + "the conversation's recurrent state stands at " +
                  (m.magic == kHostMagic ? std::to_string(m.pos) : std::string("no position")) + ", not at " +
                  std::to_string(pos);
            return false;
        }
    }
    float* const S = (float*) s.fixed;
    int64_t at = (int64_t) 2 * g_.hc * g_.n_embd;
    int64_t run = 0;
    for (int il = l0_; il < l1_; ++il) {
        if (g_.is_recr(il)) {
            kda_S_[(size_t) il] = at;
            at += (int64_t) g_.d_inner() * g_.kda_head_dim;
            kda_conv_[(size_t) il] = at;
            at += (int64_t) 3 * g_.d_inner() * (g_.d_conv - 1);
        } else {
            dsa_ik_[(size_t) il] = at;
            at += (int64_t) g_.idx_key * ik_ring_;
            dsa_ig_[(size_t) il] = at;
            at += (int64_t) g_.idx_key * ik_ring_;
            dsa_lat_[(size_t) il] = floats_from(S, (const char*) s.lat + run * s.cells * (int64_t) h.lat_row);
            dsa_pool_[(size_t) il] = floats_from(S, (const char*) s.pool + run * s.cells * (int64_t) h.pool_row);
            ++run;
        }
    }
    state_ = S;
    state_bytes_ = h.fixed_bytes;
    pos_ = pos;
    mtp_hx_pos_ = -1;
    host_cells_ = h.runs > 0 ? s.cells : max_ctx_;
    // a captured layer graph holds the caches' addresses and is found again by the residual's alone (LayerGraphs::Key):
    // a conversation whose caches moved (the host grew or parked them) drops them
    const std::array<const void*, 3> now = {s.lat, s.pool, (const void*) (intptr_t) s.cells};
    auto [it, fresh] = host_seen_.try_emplace(s.fixed, now);
    if (!fresh && it->second != now) {
        it->second = now;
        if (fast_->kda_graphs.captures > 0) {
            fast_->kda_graphs.clear();
            ++fast_->kda_graphs.invalidations;
            host_seen_.clear();
            host_seen_.emplace(s.fixed, now);
        }
    }
    if (pos == 0) cudaMemsetAsync(s.fixed, 0, (size_t) h.fixed_bytes, fast_->cs);
    if ((pos == 0 || host_failed_) && fast_->md.route_err_d != nullptr) {   // (as reset(): a failed route was another request's)
        cudaMemsetAsync(fast_->md.route_err_d, 0, sizeof(int), fast_->cs);
        if (cudaStreamSynchronize(fast_->cs) == cudaSuccess && fast_->route_error_h) *fast_->route_error_h = 0;
    }
    host_failed_ = false;
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        err = who + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool Glm5Model::host_bind(const std::vector<HostState>& parts, int64_t pos, std::string& err) {
    size_t i = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get(), ++i) {
        if (!m->host_state_ || m->fast_ == nullptr || !m->el_.empty() || !m->seq_.empty() || m->kv_ != nullptr ||
            m->mtp_il_ >= 0 || i >= parts.size()) {
            err = "glm host: the engine was not loaded for the host's state";
        } else if (m->host_bind_part(parts[i], pos, err)) {
            continue;
        }
        std::string ignored;
        (void) host_unbind(false, false, ignored);
        return false;
    }
    cudaSetDevice(dev_);
    return true;
}

bool Glm5Model::host_unbind(bool ok, bool read, std::string& err) {
    const int64_t pos = pos_;
    bool good = true;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (m->state_ == nullptr) continue;
        cudaSetDevice(m->dev_);
        // the host may move or free the regions once this returns.  A step works on the part's one stream; a prompt
        // read also on its helpers'
        cudaError_t e = read || !ok ? cudaDeviceSynchronize() : cudaStreamSynchronize(m->fast_->cs);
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
        m->state_ = nullptr;
        m->state_bytes_ = 0;
        m->host_cells_ = 0;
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

uint64_t Glm5Model::host_give(int dev, uint64_t bytes) {
    uint64_t got = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (m->dev_ != dev || m->elp_ == nullptr) continue;
        const size_t was = m->el_budget_;
        std::string why;
        if (!m->pool_give((size_t) bytes, why)) std::fprintf(stderr, "%s\n", why.c_str());
        got += m->el_budget_ - was;
    }
    cudaSetDevice(dev_);
    return got;
}

uint64_t Glm5Model::host_take(int dev, uint64_t bytes) {
    uint64_t got = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (m->dev_ != dev || m->elp_ == nullptr) continue;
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
