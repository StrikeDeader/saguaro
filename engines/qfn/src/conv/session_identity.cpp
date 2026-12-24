// src/conv/session_identity.cpp - the session identity, the ckpt-usage counters and the park/spill preflight
// (P4 item 1's fourteenth unit, PLAN-p4-unit-14; the map's R41 - conv/'s second slice, M7's): generate.cpp's main()
// moved here (include/saguaro_qfn/conv/session_identity.hpp).  Not CPU-only: disk_checks_of's state_of reads
// SessionState's qsa_alloc through conversation_snapshot.hpp, which reaches <cuda_runtime.h> via session.hpp (the
// unit-12 coupling), so this TU joins the GPU gate beside strata_mem and the Metal build compiles it under
// metal_compat (engines/qfn/metal/CMakeLists.txt's host list).  The bodies are the moved ones with the capture reads
// going through the explicit state struct (REPORT-p4-unit-14.md lists every rewritten line); the region's one env
// read (SAGUARO_KV_ROT, the config fingerprint's kv_rot) moved with the code, as the map's C5 rule says.

#include "saguaro_qfn/conv/session_identity.hpp"

#include "saguaro_qfn/core/conversation_file.hpp"      // strata::core::SessionFileIdentity / SessionInputs / SessionModelFile / session_model_inputs / session_model_fingerprint / SessionConfig / session_config_fingerprint / SessionSaveLive / session_checkpoint_indexes / session_save_checkpoints
#include "saguaro_qfn/core/conversation_memory.hpp"    // strata::core::sample_host_memory / conversation_memory_admit (the SAVE preflight's RAM question)
#include "saguaro_qfn/core/conversation_snapshot.hpp"  // strata::core::ConversationStateSizes / conversation_session_sizes (state_of's size prices; reaches session.hpp's complete SessionState - the CUDA-typed coupling)
#include "saguaro_qfn/core/expert_source.hpp"          // strata::core::ExpertSource (srcp->model_inputs(), the expert source's own file list)
#include "saguaro_qfn/core/mtp.hpp"                    // strata::core::MtpDrafter (park_draft's kv_state())
#include "saguaro_qfn/kernels/loop_adapter.hpp"        // strata::kernels::loop_adapter() (the config fingerprint's loop switches)
#include "saguaro_qfn/kernels/qsa.hpp"                 // strata::kernels::qsa_idx_fp16() (the config fingerprint's opt-in switch)
#include "saguaro_qfn/kernels/rope.hpp"                // strata::kernels::rope_scaling() (the config fingerprint's rope)
#include "saguaro_qfn/platform/host_telemetry.hpp"     // strata::platform::ram_note (the preflight's refusal line)

#include <algorithm>     // std::max (state_of's qsa_alloc floor)
#include <cstdint>       // int64_t / uint64_t, UINT64_MAX (the signatures' figures, state_of's overflow guards)
#include <cstdio>        // std::fprintf/stderr (ckpt_use's line, disk_checks_of's fallback line)
#include <cstdlib>       // std::getenv (SAGUARO_KV_ROT - the C5 read that moved with the code)
#include <cstring>       // std::strcmp (ckpt_use's sub comparisons)
#include <filesystem>    // std::filesystem::is_regular_file (session_identity's --mtp check)
#include <functional>    // std::function (session_identity's next_file parameter)
#include <optional>      // std::optional / std::nullopt (admit's available read)
#include <string>        // std::string / std::to_string (the error outs, the refusal line's figure)
#include <system_error>  // std::error_code (session_identity's mtp_ec)
#include <vector>        // std::vector (disk_checks_of's return, state_of's sums)

namespace strata::conv {

// The session's model/config fingerprints: filled once each (the state's cache), then the identity's two fields.
// `next_file` announces each blocking fingerprint read as it starts.  The moved body, verbatim modulo the capture reads.
bool session_identity(SessionIdentityState& st, strata::core::SessionFileIdentity& id, std::string& e,
                      const std::function<void()>& next_file) {
    if (!st.model_fp) {
        // what the loaders actually resolved: the CLI inputs, the pack's files and - from the expert source
        // itself - every file its experts were read from (native_experts.txt can name GGUFs per layer/role)
        strata::core::SessionInputs in;
        in.native_shards = st.native_shards;
        in.native_dense = st.native_dense_gguf;
        in.native_head = st.native_head_shards;
        in.embedding = st.embd_gguf;
        in.ple = st.ple_gguf;
        in.pack = st.pack;
        std::error_code mtp_ec;   // --mtp <GGUF> (Qwen4 on Metal: its NextN block) is the one file
        const bool mtp_file = !st.o_mtp.empty() && std::filesystem::is_regular_file(st.o_mtp, mtp_ec);
        in.mtp = st.o_mtp.empty() ? std::string() : mtp_file ? st.o_mtp : st.o_mtp + "/dense.bin";
        if (st.srcp != nullptr) in.experts = st.srcp->model_inputs();
        std::vector<strata::core::SessionModelFile> files = strata::core::session_model_inputs(in);
        // the pack's other files the loader reads (weights.cpp, expert_layout.cpp)
        if (!st.pack.empty()) {
            for (const char* n : {"index.txt", "dense.bin"}) files.push_back({std::string("pack ") + n, st.pack + "/" + n});
            for (const char* n : {"embd.bin", "extra.bin", "manifest.json"})
                files.push_back({std::string("pack ") + n, st.pack + "/" + n, true});
            if (st.srcp == nullptr) files.push_back({"pack experts.bin", st.pack + "/experts.bin", true});
        }
        if (!st.o_mtp.empty() && !mtp_file) {
            for (const char* n : {"dense.txt", "experts.bin"}) files.push_back({std::string("mtp ") + n, st.o_mtp + "/" + n});
            files.push_back({"mtp draft_vocab.bin", st.o_mtp + "/draft_vocab.bin", true});
        }
        uint64_t fp = 0;
        // each file is one blocking read of at most 2 MiB (head and tail): announced before it starts
        if (next_file) next_file();
        if (!strata::core::session_model_fingerprint(files, fp, e, next_file))
            return false;
        st.model_fp = fp;
    }
    if (!st.config_fp) {
        strata::core::SessionConfig c;
        c.engine_version = STRATA_VERSION;
#if defined(SAGUARO_USE_HIP)
        c.backend = "hip";
#else
        c.backend = "cuda";
#endif
        c.kv = st.kv;
        c.max_context = st.max_context;
        c.kv_resident = st.kv_resident;
        c.mtp_window = st.o_mtp.empty() ? -1 : st.mtp_window;
        const char* rot = std::getenv("SAGUARO_KV_ROT");
        c.kv_rot = rot != nullptr && rot[0] == '1';
        const strata::kernels::RopeScaling& rc = strata::kernels::rope_scaling();
        c.rope = {(int64_t) rc.type, rc.freq_base, rc.factor, rc.freq_scale(), rc.orig_ctx, rc.ext_factor,
                  rc.attn_factor, rc.beta_fast, rc.beta_slow};
        c.cvec = st.cvec_digest;
        c.switches = {
            {"no_ple", st.no_ple}, {"native_bf16", st.native_bf16}, {"native_bf16_extra", st.native_bf16_extra},
            {"native_ple_key", st.native_ple_key}, {"native_moe_combine", st.native_moe_combine},
            {"native_gdn", st.native_gdn}, {"native_flash_attn_short", st.native_flash_attn_short},
            {"native_qsa_indexer", st.native_qsa_indexer}, {"native_qsa", st.native_qsa},
            {"native_rope", st.native_rope}, {"native_ple_postops", st.native_ple_postops},
            {"native_router", st.native_router}, {"cpu_oracle_q8_0", st.cpu_oracle_q8_0},
            {"gr_fp32_activations", st.gr_fp32_activations}, {"gr_native_mmvf", st.gr_native_mmvf},
            {"native_preset", !st.native_preset.empty()}, {"shared_late", st.shared_late},
            {"keep_canonical", st.keep_canonical}, {"no_fused_gr", st.no_fused_gr},
            {"no_fast_attn", st.no_fast_attn}, {"no_fused_gdn", st.no_fused_gdn},
            {"no_fast_select", st.no_fast_select}, {"vision", st.vision}};
        // only when on, so the default's fingerprint (and its persisted files) stay as they were
        if (strata::kernels::qsa_idx_fp16()) c.switches.push_back({"idx_fp16", 1});
        if (strata::kernels::loop_adapter().loaded()) {
            const auto& lad = strata::kernels::loop_adapter();
            c.switches.push_back({"loop_passes", (int64_t) lad.num_passes});
            c.switches.push_back({"loop_core_start", (int64_t) lad.core_start});
            c.switches.push_back({"loop_core_end", (int64_t) lad.core_end});
        }
        st.config_fp = strata::core::session_config_fingerprint(c);
#if defined(SAGUARO_GPU_METAL)
        // saves from before the position fix hold K/V with wrong rotations: this build's have their own
        // identity, the old one is retired (left on disk, never continued)
        st.retired_fp = *st.config_fp;
        c.switches.push_back({"metal_rope_epoch", 1});
        st.config_fp = strata::core::session_config_fingerprint(c);
#endif
    }
    id.model = *st.model_fp;
    id.config = *st.config_fp;
    id.retired = st.retired_fp;
    return true;
}

// One line per checkpoint use (stderr, like the conversation cache's own lines): the kind, the sub, the resume
// position, the source conversation's end, the gap, the checkpoint's age, the source, the entry's serial (the RAM
// parks) and whether this request rewound its own reply.  The counters ride the line.  The moved body, verbatim
// modulo the capture reads.
void ckpt_use(SessionIdentityState& st, int kind, const char* sub, int64_t tokens, int64_t end, double age_s,
              const char* src, uint64_t serial, bool rewind) {
    std::fprintf(stderr, "saguaro serve: ckpt_use kind=%s sub=%s tokens=%lld end=%lld gap=%lld age_s=%.1f "
                         "src=%s serial=%llu rewind=%d\n",
                 kind == CK_RAM ? "ram" : kind == CK_DISK ? "disk" : kind == CK_SLOT ? "slot"
                                                           : kind == CK_BORROW ? "borrow"
                                                           : kind == CK_PIN ? "pin" : "chain",
                 sub, (long long) tokens, (long long) end, (long long) (end - tokens), age_s, src,
                 (unsigned long long) serial, (int) rewind);
    switch (kind) {
        case CK_RAM:
            st.ckpt_usage.use_ram++;
            if (!std::strcmp(sub, "live")) st.ckpt_usage.use_ram_live++;
            else if (!std::strcmp(sub, "first")) st.ckpt_usage.use_ram_first++;
            else st.ckpt_usage.use_ram_deep++;
            break;
        case CK_DISK:
            st.ckpt_usage.use_disk++;
            if (!std::strcmp(sub, "live")) st.ckpt_usage.use_disk_live++;
            else if (!std::strcmp(sub, "first")) st.ckpt_usage.use_disk_first++;
            else st.ckpt_usage.use_disk_deep++;
            break;
        case CK_SLOT: st.ckpt_usage.use_slot++; break;
        case CK_BORROW: st.ckpt_usage.use_borrow++; break;
        case CK_PIN: st.ckpt_usage.use_pin++; break;
        default: st.ckpt_usage.use_chain++; break;
    }
}

// The conversation a park or a spill images: the main sessions' (slot -1) or a --batch slot's (its sessions on
// every stage, bslot_ss).  The moved body, verbatim modulo the capture reads and the stage_ss seam (GpuStage is
// generate.cpp's file-local, cuda-typed type - the unit-13 pattern).
strata::core::SessionState& park_ss(const SessionIdentityState& st, const ParkFrom& f, size_t k) {   // k 0: stage 0, else stages[k - 1]
    if (f.slot >= 0) return *st.bslot_ss[k][(size_t) f.slot];
    return k == 0 ? st.ss : st.stage_ss(k - 1);
}

// A slot without its own drafter (no --batch-mtp) saves the main drafter's K/V in its place.  The moved body,
// verbatim modulo the capture reads.
const strata::core::QsaState* park_draft(const SessionIdentityState& st, const ParkFrom& f) {
    return f.slot >= 0 && st.batch_mtp ? &st.slot_mtp[(size_t) f.slot]->kv_state() : &st.mtp.kv_state();
}

// The checkpoints a session-dir write of `f` carries: the spread set under SAGUARO_CKPT_SPREAD, asked for through
// the same RAM preflight a SAVE runs, or the knob-off deepest-plus-floor pair.  The moved body, verbatim modulo the
// capture reads (the nested one / state_of / admit lambdas stay nested, as they were).
std::vector<ConvCheckpoint> disk_checks_of(const SessionIdentityState& st, const ParkFrom& f, const char* who) {
    std::vector<ConvCheckpoint> out;
    const auto one = [&] {
        for (const size_t i : strata::core::session_checkpoint_indexes(f.checks, 0)) out.push_back(f.checks[i]);
        return out;
    };
    if (f.checks.empty() || strata::core::checkpoint_spread_tokens() <= 0) return one();
    // what the write copies besides the checkpoints, as the SAVE's preflight counts it
    strata::core::SessionSaveLive sl;
    {
        strata::core::ConversationStateSizes z;
        std::string why;
        auto state_of = [&](const strata::core::SessionState& s_) -> uint64_t {
            if (!strata::core::conversation_session_sizes(st.g, s_, z, why)) return UINT64_MAX;
            const uint64_t q = (uint64_t) std::max<int64_t>(s_.qsa_alloc, 0);
            const uint64_t per = (uint64_t) z.tail + z.dead + z.block_pos;
            if (q != 0 && per > (UINT64_MAX - z.gdn - z.ple) / q) return UINT64_MAX;
            return z.gdn + z.ple + q * per;
        };
        uint64_t state = state_of(park_ss(st, f, 0)), kv_layers = (uint64_t) std::max<int64_t>(park_ss(st, f, 0).qsa_alloc, 0) + 1;
        for (size_t k = 0; k < st.n_stages; ++k) {   // every stage's running state is copied too
            const uint64_t b = state_of(park_ss(st, f, k + 1));
            state = b == UINT64_MAX || state > UINT64_MAX - b ? UINT64_MAX : state + b;
            kv_layers += (uint64_t) std::max<int64_t>(park_ss(st, f, k + 1).qsa_alloc, 0);
        }
        sl.state_bytes = state;
        sl.tokens = f.ids.size();
        sl.images = f.imgs.size();
        sl.kv_layers = kv_layers;
    }
    const uint64_t floor = (uint64_t) st.conversation_cache_min_free_mib << 20;
    auto admit = [&](uint64_t need, std::string& why) {
        const auto mem = strata::core::sample_host_memory();
        const std::optional<uint64_t> avail = mem ? std::optional<uint64_t>(mem->available) : std::nullopt;
        if (strata::core::conversation_memory_admit(avail, need, floor)) return true;
        why = "not enough RAM for the spread set (" +
              (need == UINT64_MAX ? std::string("unknown") : std::to_string(need >> 20)) + " MiB plus a floor of " +
              std::to_string((long long) st.conversation_cache_min_free_mib) + " MiB needed, " + strata::platform::ram_note(mem) + ")";
        return false;
    };
    std::string why;
    if (!strata::core::session_save_checkpoints(f.checks, sl, admit, out, why)) {
        std::fprintf(stderr, "saguaro serve: session dir: %s carries the deepest checkpoint and its floor of %zu (%s)\n",
                     who, f.checks.size(), why.c_str());
        out.clear();
        return one();
    }
    return out;
}

}  // namespace strata::conv