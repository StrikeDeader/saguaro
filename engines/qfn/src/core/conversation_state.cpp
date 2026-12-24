#include "saguaro_qfn/core/capture_lock.hpp"
#include "saguaro_qfn/core/conversation_snapshot.hpp"
#include "saguaro_qfn/kernels/f16_bits.hpp"
#include "conversation_checked.hpp"
#include "conversation_copy.hpp"
#include "saguaro_qfn/kernels/loop_adapter.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <saguaro_qfn/core/guarded_waits.hpp>   // last: from here on a whole-device wait is checked

#if defined(SAGUARO_GPU_METAL)
#include "saguaro_qfn/core/step.hpp"   // MU-6a: the Step interface (model_step) the rewired seam calls through
#endif

namespace strata::core {
namespace {
using conversation_detail::add;
using conversation_detail::product;

std::array<int64_t, 18> geometry_key(const ModelGeometry& g) {
    return {g.n_embd, g.n_layers, g.qsa_interval, g.ssm_state_size, g.ssm_k_heads,
            g.ssm_v_heads, g.ssm_d_conv, g.ssm_conv_channels, g.ssm_value_dim,
            g.n_head, g.n_head_kv, g.head_dim, g.idx_q_heads, g.idx_key_dim,
            g.hc, g.hc_lr, g.n_expert, g.n_ff};
}

bool fail(std::string& error, const char* message) {
    error = std::string("conversation snapshot: ") + message;
    return false;
}

// (the park/restore split: what the thread blocks on - output only)
struct SyncRec {
    std::chrono::steady_clock::time_point t0;
    ~SyncRec() { conversation_detail::snapshot_split().sync_ms +=
                      conversation_detail::split_ms(t0, std::chrono::steady_clock::now()); }
};

bool sync(std::string& error) {
    const SyncRec sync_rec{std::chrono::steady_clock::now()};
    if (strata::core::device_sync_override()) {   // (the narrowed sync: this thread's queued copies are not in it)
        cudaStream_t s = nullptr;
        if (conversation_detail::private_stream(s) == cudaSuccess && cudaStreamSynchronize(s) != cudaSuccess)
            return fail(error, "the copy stream failed");
    }
    const auto status = strata::core::device_sync();
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot synchronize: ") + cudaGetErrorString(status);
    return false;
}

bool copy_done(std::string& error) {
    // PLAN-p125k: the POST-copy wait of a restore, narrowed to its own bytes. Every copy above a restore
    // runs on this thread's private copy stream and lands before its copy call returns
    // (`copy` -> `copy_nonblocking`), and the residency refresh kernels a restore queues ride that stream
    // too (conversation_snapshot.cpp), so the copy stream is all there is still to wait for. The
    // whole-device sync this site used is what cost a 281-token restore 1066 ms with a 1 ms split
    // (ref/REPORT-p124a2 §1): it waited for every other conversation's queued work, not for a byte.
    // The guarantee is unchanged: when this returns, this restore's bytes are on the device.
    const SyncRec rec{std::chrono::steady_clock::now()};
    if (conversation_detail::copy_stream_done() == cudaSuccess) return true;
    return fail(error, "the restore copy stream failed");
}

bool copy(void* dst, const void* src, size_t bytes, std::string& error, bool queued = false) {
    if (!bytes) return true;
    if (!dst || !src) return fail(error, "missing running-state buffer");
    const auto status = conversation_detail::copy_nonblocking(dst, src, bytes, queued);
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot running-state copy: ") + cudaGetErrorString(status);
    return false;
}

// The session's carve (#216): `qsa_states` keeps global ordinals and holds the owned ones
// [qsa_ord0, qsa_ord0 + qsa_alloc); `gdn_state` holds `gdn_alloc` rows. A whole-model session owns every layer.
size_t owned_qsa(const SessionState& ss) { return (size_t) std::max<int64_t>(ss.qsa_alloc, 0); }
const QsaState& owned(const SessionState& ss, size_t j) { return ss.qsa_states[(size_t) ss.qsa_ord0 + j]; }

bool image_keys(const std::vector<ConversationImageKey>& images, size_t tokens) {
    int64_t previous = -1;
    for (const auto& image : images) {
        if (image.start <= previous || image.start < 0 || (uint64_t) image.start >= tokens) return false;
        previous = image.start;
    }
    return true;
}

bool checkpoint_targets(const SessionState& ss, const ModelGeometry& g, size_t tokens,
                        ConversationStateSizes& z, std::string& error) {
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    if (ss.max_cells < 0 || tokens > (uint64_t) ss.max_cells || (z.gdn && !ss.gdn_state) ||
        (owned_qsa(ss) && !ss.qsa_states)) return fail(error, "invalid session running-state targets");
    for (size_t j = 0; j < owned_qsa(ss); ++j) {
        const auto& st = owned(ss, j);
        const auto block = strata::kernels::qsa_real_shapes().idx_block;
        size_t pooled_bytes = 0;
        if (!st.idx_tail || !st.idx_dead || !st.idx_block_pos || !st.idx_pooled ||
            st.max_cells < 0 || tokens > (uint64_t) st.max_cells ||
            (tokens && tokens / (uint64_t) block >= (uint64_t) std::max<int64_t>(0, st.idx_pooled_rows)) ||
            !product(pooled_bytes, {tokens / (uint64_t) block + 1, (uint64_t) g.idx_key_dim, sizeof(float)}))
            return fail(error, "invalid indexer running-state target");
    }
    return true;
}

bool view_validate(const ConversationView& view, const SessionState& ss,
                   const ModelGeometry& g, std::string& error) {
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, view.ids.size(), z, error)) return false;
    if (view.ids.empty() || !image_keys(view.images, view.ids.size()) ||
        std::any_of(view.ids.begin(), view.ids.end(), [](int32_t id) { return id < 0; }))
        return fail(error, "invalid live token/image metadata");
    for (const auto& c : view.checkpoints) {
        if (!c.stage_parts.empty() || c.ids.empty() || c.ids.size() > view.ids.size() ||
            !std::equal(c.ids.begin(), c.ids.end(), view.ids.begin()))
            return fail(error, "checkpoint is not a live token prefix");
        if (!conversation_checkpoint_validate(c, ss, g, error)) return false;
        size_t image = 0;
        for (const auto& key : view.images) {
            if ((uint64_t) key.start >= c.ids.size()) break;
            if (image >= c.imgs.size() || !(c.imgs[image++] == key))
                return fail(error, "checkpoint image identity differs");
        }
        if (image != c.imgs.size()) return fail(error, "checkpoint image prefix differs");
    }
    return true;
}

bool metadata_bytes(const ConversationCheckpoint& c, size_t& total) {
    size_t ids = 0, images = 0;
    if (!product(ids, {c.ids.size(), sizeof(int32_t)}) ||
        !product(images, {c.imgs.size(), sizeof(ConversationImageKey)})) return false;
    for (size_t n : {ids, images, c.gdn.size(), c.ple.size(), c.tails.size(), c.dead.size(), c.block_pos.size()})
        if (!add(total, n)) return false;
    return true;
}
} // namespace

bool conversation_state_sizes(const ModelGeometry& g, ConversationStateSizes& z, std::string& error) {
    z = {};
    const auto key = geometry_key(g);
    for (size_t i = 0; i < key.size(); ++i)
        if (key[i] < 0 || (i != 1 && key[i] == 0)) return fail(error, "invalid model geometry");
    size_t recurrence = 0, convolution = 0;
    if (!product(recurrence, {(uint64_t) g.ssm_state_size, (uint64_t) g.ssm_v_heads, (uint64_t) g.ssm_state_size}) ||
        !product(convolution, {(uint64_t) g.ssm_conv_channels, (uint64_t) (g.ssm_d_conv - 1)}) ||
        !add(recurrence, convolution) ||
        !product(z.gdn, {(uint64_t) g.n_gdn_layers(), recurrence, sizeof(float)}) ||
        !product(z.ple, {strata::kernels::NG_HIST, (uint64_t) strata::kernels::NG_HC_DIM, sizeof(float)}) ||
        !product(z.tail, {(uint64_t) (strata::kernels::qsa_real_shapes().idx_block - 1),
                          (uint64_t) g.idx_key_dim, sizeof(float)}) ||
        !product(z.dead, {(uint64_t) g.idx_key_dim, sizeof(float)}))
        return fail(error, "running-state byte count overflow");
    z.block_pos = sizeof(int32_t);
    size_t total = 0;
    if (!product(total, {(uint64_t) g.n_qsa_layers(), z.tail}) ||
        !product(total, {(uint64_t) g.n_qsa_layers(), z.dead}) ||
        !product(total, {(uint64_t) g.n_qsa_layers(), z.block_pos}))
        return fail(error, "indexer byte count overflow");
    return true;
}

bool conversation_session_sizes(const ModelGeometry& g, const SessionState& ss, ConversationStateSizes& z,
                                std::string& error) {
    if (!conversation_state_sizes(g, z, error)) return false;
    const int64_t n_gdn = g.n_gdn_layers(), n_qsa = g.n_qsa_layers();
    // a looped adapter's extra passes carve their own rows after the stage's base range
    const int64_t x_gdn = strata::kernels::loop_extra_gdn_slots(0, g.n_layers, g.qsa_interval);
    const int64_t x_qsa = strata::kernels::loop_extra_qsa_slots(0, g.n_layers, g.qsa_interval);
    if (ss.gdn_alloc < 0 || ss.gdn_alloc > n_gdn + x_gdn || ss.qsa_ord0 < 0 || ss.qsa_alloc < 0 ||
        ss.qsa_ord0 > n_qsa || ss.qsa_alloc > n_qsa + x_qsa - ss.qsa_ord0)
        return fail(error, "invalid session layer carve");
    // z.gdn is n_gdn whole rows; the session holds gdn_alloc of them (all of them for the default full range)
    z.gdn = n_gdn > 0 ? z.gdn / (size_t) n_gdn * (size_t) ss.gdn_alloc : 0;
    return true;
}

#if defined(SAGUARO_GPU_METAL)
}  // namespace strata::core
namespace strata::metal_engine {
// the Metal decode window's own payload layout (window.cpp): no per-layer block positions, and its own row sizes
bool window_checkpoint_check(const strata::core::ConversationCheckpoint& c, std::string& error);
// the byte counts that checkpoint's arrays have: gdn, ple, tails, dead, block_pos (false: the window is not up)
bool window_checkpoint_sizes(std::array<uint64_t, 5>& sizes);
}  // namespace strata::metal_engine
namespace strata::core {
#endif

bool conversation_checkpoint_validate(const ConversationCheckpoint& c, const SessionState& ss,
                                      const ModelGeometry& g, std::string& error) {
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
#if defined(SAGUARO_GPU_METAL)
    // the running state is the window's (conversation_checkpoint_save below), not the session buffers' layout
    if (!image_keys(c.imgs, c.ids.size())) return fail(error, "invalid checkpoint running-state payload");
    return strata::core::model_step().window_checkpoint_check(c, error);
#endif
    const size_t layers = owned_qsa(ss);
    if (c.gdn.size() != z.gdn || c.ple.size() != (ss.ple_hist ? z.ple : 0) ||
        c.tails.size() != layers * z.tail || c.dead.size() != layers * z.dead ||
        c.block_pos.size() != layers * z.block_pos || !image_keys(c.imgs, c.ids.size()))
        return fail(error, "invalid checkpoint running-state payload");
    return true;
}

#if defined(SAGUARO_GPU_METAL)
}  // namespace strata::core
namespace strata::metal_engine {
// the running state lives in the Metal decode window (metal/src/engine/window.cpp), not in the session's buffers
// (of the window slot holding `ss`: slot 0 the main conversation, one per --batch slot)
bool window_checkpoint_save(strata::core::ConversationCheckpoint& c, const strata::core::SessionState* ss, std::string& error);
bool window_checkpoint_restore(const strata::core::ConversationCheckpoint& c, const strata::core::SessionState* ss,
                               std::string& error);
}  // namespace strata::metal_engine
namespace strata::core {
#endif

bool conversation_checkpoint_save(ConversationCheckpoint& c, const SessionState& ss,
                                  const ModelGeometry& g, std::string& error) {
#if defined(SAGUARO_GPU_METAL)
    (void) g;
    return strata::core::model_step().window_checkpoint_save(c, &ss, error);
#endif
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    const size_t layers = owned_qsa(ss);
    c.gdn.resize(z.gdn); c.ple.resize(ss.ple_hist ? z.ple : 0);
    c.tails.resize(layers * z.tail); c.dead.resize(layers * z.dead); c.block_pos.resize(layers * z.block_pos);
    c.rope_level = ss.rope_level;
    // PLAN-p124a: every copy is queued on this thread's private stream and waited for once at the end.  They used
    // to synchronize one by one - about three driver round-trips per QSA layer for a 62-layer model's running
    // state - and no clock covered the wait, which is where the parks logged right after a cut request lost
    // seconds the split could not see.  The one wait happens before returning on the failure paths too: the
    // queued copies write into `c`, and the caller may free it the moment save reports failure.
    std::string first;   // the loop keeps going after a failure (the stream must still be waited for), so it names
                         // the FIRST failing copy, not the last one to overwrite the message (review F5)
    bool ok = copy(c.gdn.data(), ss.gdn_state, c.gdn.size(), first, true);
    ok = copy(c.ple.data(), ss.ple_hist, c.ple.size(), first, true) && ok;
    for (size_t j = 0; j < layers; ++j) {
        const auto& st = owned(ss, j);
        ok = copy(c.tails.data() + j * z.tail, st.idx_tail, z.tail, first, true) && ok;
        ok = copy(c.dead.data() + j * z.dead, st.idx_dead, z.dead, first, true) && ok;
        ok = copy(c.block_pos.data() + j * z.block_pos, st.idx_block_pos, z.block_pos, first, true) && ok;
    }
    const cudaError_t done = conversation_detail::copy_stream_done();
    if (!ok) {
        if (error.empty()) error = first;
        return false;
    }
    if (done != cudaSuccess) return fail(error, "running-state copy");
    return true;
}

bool conversation_checkpoint_restore(const ConversationCheckpoint& c, SessionState& ss,
                                     const ModelGeometry& g, std::string& error) {
#if defined(SAGUARO_GPU_METAL)
    (void) g;
    if (!strata::core::model_step().window_checkpoint_restore(c, &ss, error)) return false;
    ss.ple_prev[0] = c.ids.size() >= 2 ? c.ids[c.ids.size() - 2] : -1;
    ss.ple_prev[1] = c.ids.size() >= 1 ? c.ids[c.ids.size() - 1] : -1;
    return true;
#endif
    if (!conversation_checkpoint_validate(c, ss, g, error)) return false;
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    if (!sync(error)) return false;   // the copies below no longer ride the legacy stream's implicit ordering
    ss.rope_level = c.rope_level;
    if (!copy(ss.gdn_state, c.gdn.data(), c.gdn.size(), error) ||
        !copy(ss.ple_hist, c.ple.data(), c.ple.size(), error)) return false;
    for (size_t j = 0; j < owned_qsa(ss); ++j) {
        const auto& st = owned(ss, j);
        if (!copy(st.idx_tail, c.tails.data() + j * z.tail, z.tail, error) ||
            !copy(st.idx_dead, c.dead.data() + j * z.dead, z.dead, error) ||
            !copy(st.idx_block_pos, c.block_pos.data() + j * z.block_pos, z.block_pos, error)) return false;
        if (!c.ids.empty()) {
            const size_t row = c.ids.size() / strata::kernels::qsa_real_shapes().idx_block;
            if (!st.idx_fp16) {
                if (!copy(st.idx_pooled + row * g.idx_key_dim, c.dead.data() + j * z.dead, z.dead, error)) return false;
            } else {
                const std::vector<uint8_t> spare = conversation_spare_row(st, g, c.dead.data() + j * z.dead);
                if (!copy(reinterpret_cast<uint8_t*>(st.idx_pooled) + row * spare.size(), spare.data(), spare.size(), error))
                    return false;
            }
        }
    }
    const size_t tokens = c.ids.size();
    ss.ple_prev[0] = tokens >= 2 ? c.ids[tokens - 2] : -1;
    ss.ple_prev[1] = tokens >= 1 ? c.ids[tokens - 1] : -1;
    return copy_done(error);   // (PLAN-p125k: only its own copies wait here - see `copy_done`)
}

std::vector<uint8_t> conversation_spare_row(const QsaState& state, const ModelGeometry& g, const void* dead) {
    const size_t n = (size_t) g.idx_key_dim;
    std::vector<uint8_t> row(n * strata::kernels::qsa_idx_key_bytes(state.idx_fp16));
    if (!state.idx_fp16) {
        std::memcpy(row.data(), dead, row.size());
        return row;
    }
    for (size_t d = 0; d < n; ++d) {
        float v;
        std::memcpy(&v, static_cast<const uint8_t*>(dead) + d * sizeof(float), sizeof(float));
        const uint16_t h = strata::kernels::f16_from_f32(v);
        std::memcpy(row.data() + d * sizeof(uint16_t), &h, sizeof(uint16_t));
    }
    return row;
}

bool conversation_checkpoint_copy(const SessionState& from, SessionState& to, const std::vector<int32_t>& ids,
                                  const ModelGeometry& g, std::string& error, bool queued) {
    // conversation_checkpoint_save(from) + conversation_checkpoint_restore(to) without the host image, for two
    // sessions carved alike on the same device (a stage's own session and its batch slots): the same bytes into
    // the same places, through copy() like the restore (the private non-blocking stream, complete on return unless
    // `queued`: then the caller synchronizes the device).
    ConversationStateSizes zf, zt;
    if (!checkpoint_targets(from, g, ids.size(), zf, error) || !checkpoint_targets(to, g, ids.size(), zt, error))
        return false;
    if (zf.gdn != zt.gdn || zf.tail != zt.tail || zf.dead != zt.dead || zf.block_pos != zt.block_pos ||
        owned_qsa(from) != owned_qsa(to) || (from.ple_hist != nullptr) != (to.ple_hist != nullptr))
        return fail(error, "direct copy between differently carved sessions");
    auto acopy = [&](void* dst, const void* src, size_t bytes) { return copy(dst, src, bytes, error, queued); };
    to.rope_level = from.rope_level;   // (as save + restore carry it: a conversation past 262K is at the YaRN level)
    if (!acopy(to.gdn_state, from.gdn_state, zf.gdn) ||
        !acopy(to.ple_hist, from.ple_hist, from.ple_hist ? zf.ple : 0)) return false;
    for (size_t j = 0; j < owned_qsa(from); ++j) {
        const auto& a = owned(from, j);
        const auto& b = owned(to, j);
        if (!acopy(b.idx_tail, a.idx_tail, zf.tail) || !acopy(b.idx_dead, a.idx_dead, zf.dead) ||
            !acopy(b.idx_block_pos, a.idx_block_pos, zf.block_pos)) return false;
        if (!ids.empty()) {   // restore writes the saved `dead` row into the pooled row the next token fills
            const size_t row = ids.size() / strata::kernels::qsa_real_shapes().idx_block;
            if (a.idx_fp16 != b.idx_fp16) return fail(error, "direct copy between different indexer key layouts");
            if (!b.idx_fp16) {
                if (!acopy(b.idx_pooled + row * g.idx_key_dim, a.idx_dead, zf.dead)) return false;
            } else {   // the f32 key read back and rounded as the indexer rounds it (a plain copy would overrun the row)
                std::vector<uint8_t> dead(zf.dead);
                if (!copy(dead.data(), a.idx_dead, zf.dead, error)) return false;
                const std::vector<uint8_t> spare = conversation_spare_row(b, g, dead.data());
                if (!copy(reinterpret_cast<uint8_t*>(b.idx_pooled) + row * spare.size(), spare.data(), spare.size(), error))
                    return false;
            }
        }
    }
    const size_t tokens = ids.size();
    to.ple_prev[0] = tokens >= 2 ? ids[tokens - 2] : -1;
    to.ple_prev[1] = tokens >= 1 ? ids[tokens - 1] : -1;
    return true;
}

bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& ss,
                                 const ModelGeometry& g, const QsaState* draft, size_t& bytes, std::string& error) {
    bytes = 0;
    if (!view_validate(view, ss, g, error)) return false;
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    size_t ids = 0, images = 0, checkpoints = 0, layers = 0, tails = 0, dead = 0, positions = 0;
    const auto qsa = (uint64_t) owned_qsa(ss);
    if (!product(ids, {view.ids.size(), sizeof(int32_t)}) ||
        !product(images, {view.images.size(), sizeof(ConversationImageKey)}) ||
        !product(checkpoints, {view.checkpoints.size(), sizeof(ConversationCheckpoint)}) ||
        !product(layers, {qsa + (draft ? 1 : 0), sizeof(ConversationKv)}) ||
        !product(tails, {qsa, z.tail}) || !product(dead, {qsa, z.dead}) ||
        !product(positions, {qsa, z.block_pos})) return fail(error, "snapshot metadata byte count overflow");
    for (size_t n : {ids, images, checkpoints, layers, tails, dead, positions, z.gdn, ss.ple_hist ? z.ple : 0})
        if (!add(bytes, n)) return fail(error, "snapshot byte count overflow");
    for (const auto& c : view.checkpoints)
        if (!metadata_bytes(c, bytes)) return fail(error, "checkpoint byte count overflow");
    const int64_t upto = (int64_t) view.ids.size(); // view_validate bounds this by signed max_cells
    for (uint64_t i = 0; i < qsa + (draft ? 1 : 0); ++i) {
        const auto& st = i == qsa ? *draft : owned(ss, (size_t) i);
        const size_t n = conversation_kv_bytes(st, g, upto, i != qsa);
        if (!n || !add(bytes, n)) return fail(error, "invalid or overflowing K/V byte estimate");
    }
    return true;
}

bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& ss, const ModelGeometry& g,
                                         const QsaState* draft, size_t& bytes, std::string& error) {
    if (!conversation_snapshot_bytes(view, ss, g, draft, bytes, error)) return false;
    if (reuse.kv.empty()) return true;
    const size_t layers = owned_qsa(ss) + (draft ? 1 : 0);
    if (reuse.kv.size() != layers || reuse.unchanged_tokens < 0 ||
        reuse.unchanged_tokens > reuse.captured_tokens || reuse.unchanged_tokens > int64_t(view.ids.size()))
        return fail(error, "invalid retained K/V prefix");
    for (size_t i = 0; i < layers; ++i) {
        const bool index = i < owned_qsa(ss);
        const auto& st = index ? owned(ss, i) : *draft;
        if (!conversation_kv_validate(reuse.kv[i], st, g, reuse.captured_tokens, index, error)) return false;
        const size_t fresh = conversation_kv_bytes(st, g, int64_t(view.ids.size()), index);
        size_t retained = 0;
        if (!conversation_kv_capture_bytes(reuse.kv[i], st, g, int64_t(view.ids.size()), index, retained, error)) return false;
        bytes -= fresh;
        if (!add(bytes, retained)) return fail(error, "retained K/V allocation overflow");
    }
    size_t directory = 0;
    if (!product(directory, {reuse.kv.capacity() - layers, sizeof(ConversationKv)}) || !add(bytes, directory))
        return fail(error, "retained K/V directory overflow");
    return true;
}

bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view,
                                const SessionState& ss, const ModelGeometry& g,
                                const QsaState* draft, std::string& error,
                                ConversationKvReuse reuse, size_t* reused_bytes,
                                const ConversationCheckpoint* live_from) {
    size_t estimate = 0;
    if (!conversation_snapshot_capture_bytes(reuse, view, ss, g, draft, estimate, error) || !sync(error)) return false;
    // Build into a new object so a failure cannot publish a partial snapshot.
    SavedConversation captured;
    captured.geometry = geometry_key(g);
    captured.layer_lo = ss.layer_lo; captured.layer_hi = ss.layer_hi;
    captured.live.ids = view.ids; captured.live.imgs = view.images;
    captured.cvec = view.cvec; captured.loop_key = view.loop_key;
    {   // (the park/restore split: the checkpoint tree's host copies, output only)
        const auto t_ck = std::chrono::steady_clock::now();
        captured.checkpoints = conversation_detail::copy_checkpoints_beating(view.checkpoints);
        conversation_detail::snapshot_split().ckpt_ms +=
            conversation_detail::split_ms(t_ck, std::chrono::steady_clock::now());
    }
    const int64_t unchanged = reuse.kv.empty() ? 0 : reuse.unchanged_tokens;
    captured.kv = std::move(reuse.kv);
    const size_t layers = owned_qsa(ss);
    captured.kv.resize(layers + (draft ? 1 : 0));
    {   // (the park/restore split: the live session's running state - the park's largest copy, and until
        //  PLAN-p124a the only part of it no clock measured: a 62-layer model carries ~237 MB here)
        const auto t_state = std::chrono::steady_clock::now();
        bool state_ok;
        if (live_from != nullptr) {
            // (PLAN-p124a2, manager review 2026-11-26: a park right after its conversation's turn save takes the
            //  running state from the capture's host copy - the same bytes, nothing ran since - instead of
            //  reading ~237 MB off the device while that save's file is still being written out)
            captured.live.gdn = conversation_detail::copy_beating(live_from->gdn);
            captured.live.ple = conversation_detail::copy_beating(live_from->ple);
            captured.live.tails = conversation_detail::copy_beating(live_from->tails);
            captured.live.dead = conversation_detail::copy_beating(live_from->dead);
            captured.live.block_pos = conversation_detail::copy_beating(live_from->block_pos);
            captured.live.rope_level = live_from->rope_level;
            state_ok = conversation_checkpoint_validate(captured.live, ss, g, error);
        } else {
            state_ok = conversation_checkpoint_save(captured.live, ss, g, error);
        }
        conversation_detail::snapshot_split().ckpt_ms +=
            conversation_detail::split_ms(t_state, std::chrono::steady_clock::now());
        if (!state_ok) return false;
    }
    const int64_t upto = (int64_t) view.ids.size();
    for (size_t j = 0; j < layers; ++j)
        if (!conversation_kv_save(captured.kv[j], owned(ss, j), g, upto, true, error,
                                  unchanged, reused_bytes)) return false;
    // The draft's final cell may not have been computed when the output cap was
    // reached. Refresh that page even when the main prefix continued unchanged.
    if (draft && !conversation_kv_save(captured.kv.back(), *draft, g, upto, false, error,
                                       std::max<int64_t>(0, unchanged - 1), reused_bytes)) return false;
    image = std::move(captured);
    return true;
}

bool conversation_snapshot_sources(SavedConversation& meta, std::vector<SessionKvSource>& sources,
                                   const ConversationView& view, const SessionState& ss, const ModelGeometry& g,
                                   const QsaState& draft, std::string& error) {
    return conversation_snapshot_sources(meta, sources, view, ss, g, &draft, error);
}

bool conversation_snapshot_sources(SavedConversation& meta, std::vector<SessionKvSource>& sources,
                                   const ConversationView& view, const SessionState& ss, const ModelGeometry& g,
                                   const QsaState* draft, std::string& error) {
    if (!view_validate(view, ss, g, error) || !sync(error)) return false;
    SavedConversation captured;
    captured.geometry = geometry_key(g);
    captured.layer_lo = ss.layer_lo; captured.layer_hi = ss.layer_hi;
    captured.live.ids = view.ids; captured.live.imgs = view.images;
    captured.cvec = view.cvec; captured.loop_key = view.loop_key;
    captured.checkpoints = conversation_detail::copy_checkpoints_beating(view.checkpoints);
    if (!conversation_checkpoint_save(captured.live, ss, g, error)) return false;
    const int64_t upto = (int64_t) view.ids.size();
    const size_t layers = owned_qsa(ss);
    std::vector<SessionKvSource> out(layers + (draft ? 1 : 0));
    for (size_t j = 0; j < layers; ++j)
        if (!conversation_kv_source(out[j], owned(ss, j), g, upto, true, error)) return false;
    if (draft && !conversation_kv_source(out.back(), *draft, g, upto, false, error)) return false;
    meta = std::move(captured);
    sources = std::move(out);
    return true;
}

size_t conversation_snapshot_kv_bytes(const SessionState& ss, const ModelGeometry& g, const QsaState* draft,
                                      int64_t upto) {
    const size_t layers = owned_qsa(ss);
    size_t bytes = 0;
    std::string error;
    for (size_t j = 0; j < layers + (draft ? 1 : 0); ++j) {
        std::array<uint64_t, 5> sizes{};
        if (!conversation_kv_part_sizes(j < layers ? owned(ss, j) : *draft, g, upto, j < layers, sizes, error)) return 0;
        for (uint64_t n : sizes) bytes += (size_t) n;
    }
    return bytes;
}

bool conversation_snapshot_from_capture(SavedConversation& image, const ConversationView& view,
                                        const SessionState& ss, const ModelGeometry& g, const QsaState* draft,
                                        std::shared_ptr<const SessionLogTurn> turn, std::string& error,
                                        size_t* aliased_bytes) {
    if (aliased_bytes) *aliased_bytes = 0;
    if (!turn) return fail(error, "no turn capture to adopt");
    if (!view_validate(view, ss, g, error)) return false;
    if (turn->kv.size() != 1) return fail(error, "a split-stage capture cannot stand in for this park");
    if (!turn->meta.stage_images.empty()) return fail(error, "a split-stage capture cannot stand in for this park");
    const size_t layers = owned_qsa(ss);
    const size_t want = layers + (draft ? 1 : 0);
    if (turn->kv[0].size() != want) return fail(error, "the capture's K/V layers do not line up with this session");
    for (const SessionLogKvTail& t : turn->kv[0])
        for (uint64_t f : t.from)
            if (f != 0) return fail(error, "the capture is a delta, not the whole K/V");
    size_t aliased = 0;
    SavedConversation captured;
    captured.geometry = geometry_key(g);
    captured.layer_lo = ss.layer_lo; captured.layer_hi = ss.layer_hi;
    captured.live.ids = view.ids; captured.live.imgs = view.images;
    captured.cvec = view.cvec; captured.loop_key = view.loop_key;
    {   // (the park/restore split, as in conversation_snapshot_save: host copies of the tree and the running state,
        //  output only - and here the running state is not read off the device at all: the capture's host copy of
        //  it is byte-identical to what the session holds, because the caller established nothing ran since)
        const auto t_state = std::chrono::steady_clock::now();
        captured.checkpoints = conversation_detail::copy_checkpoints_beating(view.checkpoints);
        captured.live.gdn = conversation_detail::copy_beating(turn->meta.live.gdn);
        captured.live.ple = conversation_detail::copy_beating(turn->meta.live.ple);
        captured.live.tails = conversation_detail::copy_beating(turn->meta.live.tails);
        captured.live.dead = conversation_detail::copy_beating(turn->meta.live.dead);
        captured.live.block_pos = conversation_detail::copy_beating(turn->meta.live.block_pos);
        captured.live.rope_level = turn->meta.live.rope_level;
        conversation_detail::snapshot_split().ckpt_ms +=
            conversation_detail::split_ms(t_state, std::chrono::steady_clock::now());
    }
    if (!conversation_checkpoint_validate(captured.live, ss, g, error)) return false;
    const int64_t upto = (int64_t) view.ids.size();
    captured.kv.resize(want);
    for (size_t j = 0; j < want; ++j) {
        const bool index = j < layers;
        const QsaState& st = index ? owned(ss, j) : *draft;
        const SessionLogKvTail& t = turn->kv[0][j];
        std::array<uint64_t, 5> sizes{};
        if (!conversation_kv_part_sizes(st, g, upto, index, sizes, error)) return false;
        ConversationKv& img = captured.kv[j];
        img.format = t.format; img.cells = t.cells; img.heads = t.heads; img.head_dim = t.head_dim;
        img.page_size = t.page_size; img.pooled_rows = t.pooled_rows; img.idx_dim = t.idx_dim;
        const std::array<ConversationBuffer*, 5> dst = {&img.k, &img.v, &img.k_scale, &img.v_scale, &img.pooled};
        for (size_t p = 0; p < dst.size(); ++p) {
            const uint64_t n = sizes[p];
            if (t.size[p] != n) return fail(error, "the captured part is not the extent this park needs");
            if (n == 0) continue;
            const uint8_t* base = t.bytes[p].contiguous();
            if (!base || t.bytes[p].size() != n) return fail(error, "the captured part is not one block to alias");
            *dst[p] = ConversationBuffer::alias(base, (size_t) n, turn);
            aliased += (size_t) n;
        }
        if (!conversation_kv_validate(img, st, g, upto, index, error)) return false;
    }
    image = std::move(captured);
    if (aliased_bytes) *aliased_bytes = aliased;
    return true;
}

bool conversation_session_read_limits(SessionReadLimits& limits, const SessionState& ss, const ModelGeometry& g,
                                      const QsaState& draft, uint64_t max_tokens, uint64_t max_checkpoints,
                                      std::string& error) {
    return conversation_session_read_limits(limits, ss, g, &draft, max_tokens, max_checkpoints, error);
}

bool conversation_session_read_limits(SessionReadLimits& limits, const SessionState& ss, const ModelGeometry& g,
                                      const QsaState* draft, uint64_t max_tokens, uint64_t max_checkpoints,
                                      std::string& error) {
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    if (ss.max_cells < 0) return fail(error, "invalid session cells");
    const uint64_t tokens = std::min<uint64_t>(max_tokens, (uint64_t) ss.max_cells);
    const size_t layers = owned_qsa(ss);
    if ((owned_qsa(ss) && !ss.qsa_states)) return fail(error, "invalid session running-state targets");
    size_t tails = 0, dead = 0, block_pos = 0;
    if (!product(tails, {layers, z.tail}) || !product(dead, {layers, z.dead}) ||
        !product(block_pos, {layers, z.block_pos})) return fail(error, "indexer byte count overflow");
    SessionReadLimits l = limits;   // keeps the caller's admit / progress / max_file_bytes
    l.max_tokens = tokens;
    l.max_checkpoints = max_checkpoints;
    l.max_kv_layers = layers + (draft ? 1 : 0);
    l.geometry = geometry_key(g);
    l.layer_range = std::make_pair(ss.layer_lo, ss.layer_hi);
    l.max_state_bytes = {z.gdn, ss.ple_hist ? z.ple : 0, tails, dead, block_pos};
#if defined(SAGUARO_GPU_METAL)
    // a Metal checkpoint is the decode window's running state (conversation_checkpoint_save), not the session's
    if (std::array<uint64_t, 5> w{}; strata::core::model_step().window_checkpoint_sizes(w)) l.max_state_bytes = w;
#endif
    l.max_kv_bytes.assign(layers + (draft ? 1 : 0), {});
    for (size_t j = 0; j < layers; ++j) {
        const auto& st = owned(ss, j);
        const int64_t upto = (int64_t) std::min<uint64_t>(tokens, (uint64_t) std::max<int64_t>(st.max_cells, 0));
        if (!conversation_kv_part_sizes(st, g, upto, true, l.max_kv_bytes[j], error)) return false;
    }
    if (draft) {
        const int64_t dupto = (int64_t) std::min<uint64_t>(tokens, (uint64_t) std::max<int64_t>(draft->max_cells, 0));
        if (!conversation_kv_part_sizes(*draft, g, dupto, false, l.max_kv_bytes.back(), error)) return false;
    }
    limits = std::move(l);
    return true;
}

bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& ss,
                                    const ModelGeometry& g, const QsaState* draft, std::string& error) {
    if (!image.live.stage_parts.empty())
        return fail(error, "a running checkpoint's stage parts belong in the stage images, not in live.stage_parts");
    if (image.geometry != geometry_key(g)) return fail(error, "incompatible runtime geometry");
    // an image holds exactly one carve's running state and K/V: same layer range or nothing
    if (image.layer_lo != ss.layer_lo || image.layer_hi != ss.layer_hi)
        return fail(error, "snapshot from another session layer range");
    const ConversationView view{image.live.ids, image.live.imgs, image.checkpoints, image.cvec, image.loop_key};
    if (!view_validate(view, ss, g, error) || !conversation_checkpoint_validate(image.live, ss, g, error)) return false;
    const size_t layers = owned_qsa(ss);
    if (image.kv.size() != layers + (draft ? 1 : 0)) return fail(error, "invalid K/V layer count");
    const int64_t upto = (int64_t) image.live.ids.size();
    for (size_t j = 0; j < layers; ++j)
        if (!conversation_kv_validate(image.kv[j], owned(ss, j), g, upto, true, error)) return false;
    return !draft || conversation_kv_validate(image.kv.back(), *draft, g, upto, false, error);
}

bool conversation_copy_stream_ready(int device) { return conversation_detail::copy_stream_ready(device); }

ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& ss,
                                                   const ModelGeometry& g, const QsaState* draft, std::string& error) {
    if (!conversation_snapshot_validate(image, ss, g, draft, error)) return ConversationRestore::invalid;
    if (!sync(error)) return ConversationRestore::transfer_failed;
    const int64_t upto = (int64_t) image.live.ids.size();
    for (size_t j = 0; j < owned_qsa(ss); ++j)
        if (!conversation_kv_restore(image.kv[j], owned(ss, j), g, upto, true, error))
            return ConversationRestore::transfer_failed;
    if ((draft && !conversation_kv_restore(image.kv.back(), *draft, g, upto, false, error)) ||
        !conversation_checkpoint_restore(image.live, ss, g, error)) return ConversationRestore::transfer_failed;
    return ConversationRestore::restored;
}

// the draft layer's K/V included (the stage that owns the draft head, or no layer split)
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& ss, const ModelGeometry& g,
                                 const QsaState& draft, size_t& bytes, std::string& error) {
    return conversation_snapshot_bytes(view, ss, g, &draft, bytes, error);
}
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& ss, const ModelGeometry& g, const QsaState& draft,
                                         size_t& bytes, std::string& error) {
    return conversation_snapshot_capture_bytes(reuse, view, ss, g, &draft, bytes, error);
}
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view, const SessionState& ss,
                                const ModelGeometry& g, const QsaState& draft, std::string& error,
                                ConversationKvReuse reuse, size_t* reused_bytes,
                                const ConversationCheckpoint* live_from) {
    return conversation_snapshot_save(image, view, ss, g, &draft, error, std::move(reuse), reused_bytes, live_from);
}
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& ss, const ModelGeometry& g,
                                    const QsaState& draft, std::string& error) {
    // the whole-session form: a layer split's image (stage images) is restored stage by stage, never through here
    if (!image.stage_images.empty()) return fail(error, "a layer split's image restored as a single session");
    return conversation_snapshot_validate(image, ss, g, &draft, error);
}
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& ss,
                                                   const ModelGeometry& g, const QsaState& draft, std::string& error) {
    return conversation_snapshot_restore(image, ss, g, &draft, error);
}
ConversationRestore conversation_snapshot_restore_prefix(const SavedConversation& image, int64_t upto,
                                                          SessionState& ss, const ModelGeometry& g,
                                                          const QsaState& draft, std::string& error) {
    return conversation_snapshot_restore_prefix(image, upto, ss, g, &draft, error);
}
ConversationRestore conversation_snapshot_restore_prefix(const SavedConversation& image, int64_t upto,
                                                          SessionState& ss, const ModelGeometry& g,
                                                          const QsaState* draft, std::string& error) {
    // a layer split's image: this restores the first stage's layers (`image.kv`) only, as conversation_snapshot_restore
    // does; the caller restores each of `image.stage_images` into its stage's session with the same `upto`
    if (!conversation_snapshot_validate(image, ss, g, draft, error)) return ConversationRestore::invalid;
    const int64_t captured = (int64_t) image.live.ids.size();
    if (upto < 1 || upto > captured) {
        fail(error, "the borrowed prefix is not inside the parked conversation");
        return ConversationRestore::invalid;
    }
    if (!sync(error)) return ConversationRestore::transfer_failed;
    for (size_t j = 0; j < owned_qsa(ss); ++j)
        if (!conversation_kv_restore_prefix(image.kv[j], owned(ss, j), g, captured, upto, true, error))
            return ConversationRestore::transfer_failed;
    if (draft && !conversation_kv_restore_prefix(image.kv.back(), *draft, g, captured, upto, false, error))
        return ConversationRestore::transfer_failed;
    return ConversationRestore::restored;
}
} // namespace strata::core
