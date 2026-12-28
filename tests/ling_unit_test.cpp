// tests/ling_unit_test.cpp - Model-free, GPU-free C++ unit tests for maya-ling:
//   1. 3/4-GPU expert slot-order regression test (n_res == n_expert preserves identity mapping under non-identity profile)
//   2. .lingrp v2 restore-point strict validation (magic, version, truncation, oversized counts, overflow, OOB tokens)
//   3. .lingrp v2 model-key enforcement (model, quant, fingerprint, context, KV format, engine version)
//   4. .lingrp folder size cap eviction & default-off check
//   5. Linux NUMA topology / cpuset builder helper
//   6. DirectGgufReader O_DIRECT + buffered + deterministic fallback + /dev/shm tmpfs
//   7. GGUF fingerprint: same size + same first 64 KiB but different quant bytes / tensor table never collide
//   8. Full-precision (F32 / F16 / BF16) dense matrices -> Q8_0 at load (ling_dense.hpp)
//   9. serve control lines STOP / STOP <rid> / PAUSE / PAUSE keep / PAUSE <rid> [keep] / WRAP - what the stdin
//     reader sets its flags from (ling_serve_wire.hpp, the pause and the multi routing the READY words announce)
//  10. the one deepest-prefix restore rule: reuse and a cut read's keep point alike (ling_restore.hpp)
//  11. default_restore_dir: the folder a serve run keeps its points in when nothing named --restore-dir
//  12. the prefix rule's tie and pictures filter again + restore_snapshot_ram_bytes (the byte-budgeted cache)
//  13. the --parallel conversation pick: which idle conversation a waiting prompt binds, and whether its state
//      continues the prompt or stands set aside (ling_conv_pick.hpp, the multi serve loop's admit)
//  14. bl14's push-then-evict-while-writing: the cache + BgWriter pattern at the header level (a fake write
//      fn) - eviction while the write runs frees the cache's hold only, the over-budget point's job holds the
//      only reference, a failed write drains ok=false (saguaro/program/bg_writer.hpp)
//  15. evict-skip-saved's decision at the restore folder: the point's path is its identity (model key mixed
//      with the tokens and the pictures' hashes), save_restore_file writes exactly it (ling_restore.hpp)
//  16. the restore of lent expert slots (ling_slot_restore.hpp): a fake file whose read fails once leaves
//      its slot free and says so - the old mark-before-read bookkeeping would leave it resident over the
//      prompt's rows (PLAN-ling-prompt-slot-143)
#include "ling_conv_pick.hpp"
#include "ling_dense.hpp"
#include "ling_drafting.hpp"
#include "ling_elastic.hpp"
#include "ling_host_seam.hpp"
#include "ling_kv_reuse.hpp"
#include "ling_moe_plan.hpp"
#include "ling_restore.hpp"
#include "ling_slot_restore.hpp"
#include "ling_serve_wire.hpp"
#include "ling_sys.hpp"

#include "saguaro/program/bg_writer.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

static int g_fail = 0;
#define EXPECT(cond, msg, ...)                                                                    \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            ++g_fail;                                                                             \
        }                                                                                         \
    } while (0)

static void test_expert_slot_order_regression() {
    constexpr int NE = 512;
    std::vector<uint32_t> prof(NE);
    for (int e = 0; e < NE; ++e) prof[(size_t) e] = (uint32_t) (e * 17 + 5);

    std::vector<int> h_slot, h_owner, ranked;
    std::vector<float> h_score;

    // Case A: All experts resident in VRAM (3-4 GPUs: n_res == n_expert == 512)
    ling::sys::plan_expert_slots(NE, NE, prof.data(), h_slot, h_owner, h_score, ranked);
    EXPECT((int) h_slot.size() == NE && (int) h_owner.size() == NE, "resident sizes");
    for (int e = 0; e < NE; ++e) {
        EXPECT(h_slot[(size_t) e] == e, "n_res==NE must preserve identity slot[%d]==%d (got %d)", e, e, h_slot[(size_t) e]);
        EXPECT(h_owner[(size_t) e] == e, "n_res==NE must preserve identity owner[%d]==%d (got %d)", e, e, h_owner[(size_t) e]);
        EXPECT(ranked[(size_t) e] == e, "n_res==NE must keep identity ranked[%d]==%d (got %d)", e, e, ranked[(size_t) e]);
    }
    EXPECT(h_score[NE - 1] > h_score[0], "scores still initialized from profile");

    // Case B: Partial VRAM offload (1-2 GPUs: n_res = 160 < 512)
    constexpr int NRES = 160;
    ling::sys::plan_expert_slots(NE, NRES, prof.data(), h_slot, h_owner, h_score, ranked);
    EXPECT((int) h_slot.size() == NE && (int) h_owner.size() == NRES, "partial sizes");
    int resident_cnt = 0;
    for (int e = 0; e < NE; ++e) {
        const bool should_res = (e >= NE - NRES);
        if (should_res) {
            EXPECT(h_slot[(size_t) e] >= 0 && h_slot[(size_t) e] < NRES, "hot expert %d must be resident", e);
            EXPECT(h_owner[(size_t) h_slot[(size_t) e]] == e, "owner bijection for expert %d", e);
            ++resident_cnt;
        } else {
            EXPECT(h_slot[(size_t) e] == -1, "cold expert %d must be non-resident (got %d)", e, h_slot[(size_t) e]);
        }
    }
    EXPECT(resident_cnt == NRES, "resident count == %d (got %d)", NRES, resident_cnt);

    // Case C: Zero-expert VRAM pool (emulated 8 GB card: n_res == 0)
    ling::sys::plan_expert_slots(NE, 0, prof.data(), h_slot, h_owner, h_score, ranked);
    for (int e = 0; e < NE; ++e) EXPECT(h_slot[(size_t) e] == -1, "n_res==0 must leave slot[%d]==-1", e);
    EXPECT(h_owner.size() == 1 && h_owner[0] == -1, "n_res==0 sentinel owner");

    // Case D: No profile (--no-profile, partial VRAM): identity prefix [0, NRES)
    ling::sys::plan_expert_slots(NE, NRES, nullptr, h_slot, h_owner, h_score, ranked);
    for (int e = 0; e < NRES; ++e) EXPECT(h_slot[(size_t) e] == e && h_owner[(size_t) e] == e, "no-profile prefix");
    for (int e = NRES; e < NE; ++e) EXPECT(h_slot[(size_t) e] == -1, "no-profile tail");

    std::printf("PASS test_expert_slot_order_regression (NE=%d, resident & partial & zero & no-profile)\n", NE);
}

static ling::sys::RestoreExpect make_test_expect(uint32_t ctx = 8192, uint32_t kv_q8 = 0) {
    ling::sys::RestoreExpect ex;
    ex.key.model_id = "Ling-3.2-air-test.gguf";
    ex.key.quant_tag = "etg=12,etd=12,emb=8,out=8";
    ex.key.engine_version = ling::sys::kRestoreEngineVersion;
    ex.key.gguf_fingerprint = 0x123456789ABCDEF0ULL;
    ex.key.ctx = ctx;
    ex.key.kv_q8 = kv_q8;
    ex.n_kda_layers = 3;
    ex.n_mla_layers = 2;
    ex.vocab = 1000;
    ex.kda_state_bytes = 64 * sizeof(float);
    ex.kda_conv_bytes = 24 * sizeof(float);
    ex.mla_lat_row_bytes = kv_q8 ? 36 : 64;
    ex.mla_kpe_row_bytes = 8 * sizeof(uint16_t);
    return ex;
}

static ling::sys::RestoreSnapshotData make_test_snap(const ling::sys::RestoreExpect& ex, const std::vector<int>& toks) {
    ling::sys::RestoreSnapshotData sp;
    sp.tokens = toks;
    sp.rope_delta = 3;
    sp.kv_q8 = (ex.key.kv_q8 != 0);
    sp.pics.push_back({1, 0xCAFEBABEULL});
    sp.states.resize(ex.n_kda_layers);
    sp.convs.resize(ex.n_kda_layers);
    for (uint32_t i = 0; i < ex.n_kda_layers; ++i) {
        sp.states[i].assign((size_t) (ex.kda_state_bytes / sizeof(float)), 0.25f * (float) (i + 1));
        sp.convs[i].assign((size_t) (ex.kda_conv_bytes / sizeof(float)), -0.5f * (float) (i + 1));
    }
    sp.mla_lat.resize(ex.n_mla_layers);
    sp.mla_kpe.resize(ex.n_mla_layers);
    for (uint32_t i = 0; i < ex.n_mla_layers; ++i) {
        sp.mla_lat[i].assign(toks.size() * (size_t) ex.mla_lat_row_bytes, (uint8_t) (0x10 + i));
        sp.mla_kpe[i].assign(toks.size() * (size_t) (ex.mla_kpe_row_bytes / sizeof(uint16_t)), (uint16_t) (0x200 + i));
    }
    return sp;
}

static void test_restore_validation_and_model_keys() {
    namespace fs = std::filesystem;
    const fs::path td = fs::temp_directory_path() / ("ling_rp_test_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(td, ec);
    fs::create_directories(td, ec);

    const auto ex = make_test_expect(8192, 0);
    const auto sp = make_test_snap(ex, {10, 20, 30, 40, 50, 60, 70, 80});

    std::string err;
    EXPECT(ling::sys::save_restore_file(sp, ex, td.string(), 64ULL << 20, err), "save valid .lingrp: %s", err.c_str());

    fs::path saved_p;
    for (const auto& de : fs::directory_iterator(td)) {
        if (de.path().extension() == ".lingrp") saved_p = de.path();
    }
    EXPECT(!saved_p.empty(), "saved .lingrp exists");

    ling::sys::RestoreSnapshotData loaded;
    std::string reason;
    EXPECT(ling::sys::load_restore_file(saved_p, ex, loaded, reason), "load valid .lingrp: %s", reason.c_str());
    EXPECT(loaded.tokens == sp.tokens && loaded.pics == sp.pics && loaded.rope_delta == sp.rope_delta, "round-trip metadata");
    EXPECT(loaded.states == sp.states && loaded.convs == sp.convs && loaded.mla_lat == sp.mla_lat && loaded.mla_kpe == sp.mla_kpe,
           "round-trip tensor payloads");

    std::ifstream rf(saved_p, std::ios::binary);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());
    auto write_mut = [&](const std::string& name, const std::vector<uint8_t>& bytes) {
        fs::path p = td / name;
        std::ofstream of(p, std::ios::binary);
        of.write((const char*) bytes.data(), (std::streamsize) bytes.size());
        return p;
    };

    // Bad magic (old LRP1)
    {
        auto b = raw;
        b[3] = '1';
        EXPECT(!ling::sys::load_restore_file(write_mut("bad_magic.lingrp", b), ex, loaded, reason), "reject old LRP1 magic");
    }
    // Truncated header & truncated payload
    {
        std::vector<uint8_t> b(raw.begin(), raw.begin() + 20);
        EXPECT(!ling::sys::load_restore_file(write_mut("trunc_hdr.lingrp", b), ex, loaded, reason), "reject truncated header");
    }
    {
        std::vector<uint8_t> b(raw.begin(), raw.end() - 17);
        EXPECT(!ling::sys::load_restore_file(write_mut("trunc_body.lingrp", b), ex, loaded, reason), "reject truncated payload");
    }
    // Trailing extra bytes
    {
        auto b = raw;
        b.push_back(0xAA);
        EXPECT(!ling::sys::load_restore_file(write_mut("extra_byte.lingrp", b), ex, loaded, reason), "reject trailing bytes");
    }
    // Oversized nt (refused BEFORE allocating)
    {
        auto b = raw;
        uint32_t huge = 0x7FFFFFFFu;
        std::memcpy(b.data() + 28, &huge, 4);
        EXPECT(!ling::sys::load_restore_file(write_mut("huge_nt.lingrp", b), ex, loaded, reason), "reject huge nt without OOM");
    }
    // Oversized nk (layer count mismatch)
    {
        auto b = raw;
        uint32_t bad_nk = 999999u;
        std::memcpy(b.data() + 36, &bad_nk, 4);
        EXPECT(!ling::sys::load_restore_file(write_mut("bad_nk.lingrp", b), ex, loaded, reason), "reject mismatched nk");
    }
    // Oversized KDA per-layer byte count inside body
    {
        auto b = raw;
        const size_t key_len = ex.key.model_id.size() + ex.key.quant_tag.size() + ex.key.engine_version.size();
        const size_t sb_off = 56 + key_len + sp.tokens.size() * 4 + sp.pics.size() * 16;
        uint64_t bad_sb = 1ULL << 40;
        std::memcpy(b.data() + sb_off, &bad_sb, 8);
        EXPECT(!ling::sys::load_restore_file(write_mut("huge_sb.lingrp", b), ex, loaded, reason), "reject huge layer sb");
    }
    // Out-of-range token ID inside file
    {
        auto b = raw;
        const size_t key_len = ex.key.model_id.size() + ex.key.quant_tag.size() + ex.key.engine_version.size();
        int32_t bad_tok = (int32_t) ex.vocab + 5;
        std::memcpy(b.data() + 56 + key_len, &bad_tok, 4);
        EXPECT(!ling::sys::load_restore_file(write_mut("oob_tok.lingrp", b), ex, loaded, reason), "reject OOB token id");
    }

    // Model-key mismatches: quant, KV format, context, fingerprint, model_id, engine_version
    {
        auto ex_q = ex;
        ex_q.key.quant_tag = "etg=20,etd=20,emb=8,out=8";
        EXPECT(!ling::sys::load_restore_file(saved_p, ex_q, loaded, reason), "reject quant mismatch");
    }
    {
        auto ex_kv = make_test_expect(8192, 1);
        EXPECT(!ling::sys::load_restore_file(saved_p, ex_kv, loaded, reason), "reject KV format mismatch");
    }
    {
        auto ex_ctx = make_test_expect(32768, 0);
        EXPECT(!ling::sys::load_restore_file(saved_p, ex_ctx, loaded, reason), "reject context mismatch");
    }
    {
        auto ex_fp = ex;
        ex_fp.key.gguf_fingerprint ^= 1ULL;
        EXPECT(!ling::sys::load_restore_file(saved_p, ex_fp, loaded, reason), "reject GGUF fingerprint mismatch");
        EXPECT(reason.find("fingerprint") != std::string::npos, "fingerprint mismatch says so (got '%s')", reason.c_str());
    }
    {   // a restore file written under the old fingerprint (size + first 64 KiB) carries a value the deeper one never
        // equals for the same model, so it is skipped with the usual one line
        namespace fsx = std::filesystem;
        const fsx::path probe = td / "old_fp_probe.bin";
        {
            std::ofstream pf(probe, std::ios::binary);
            const std::string blob(3u << 20, 'a');
            pf << blob;
        }
        uint64_t old_style = 1469598103934665603ULL;   // FNV-1a of (1 file, its size, its first 64 KiB): the old formula
        auto mix_old = [&](const void* p, size_t n) {
            const auto* bp = (const uint8_t*) p;
            for (size_t i = 0; i < n; ++i) old_style = (old_style ^ bp[i]) * 1099511628211ULL;
        };
        const uint64_t one = 1, sz = 3u << 20;
        mix_old(&one, 8);
        mix_old(&sz, 8);
        const std::string head(65536, 'a');
        mix_old(head.data(), head.size());
        EXPECT(old_style != ling::sys::compute_gguf_fingerprint(probe.string()), "the deeper fingerprint is not the old one");
        auto ex_old = ex;
        ex_old.key.gguf_fingerprint = old_style;
        EXPECT(!ling::sys::load_restore_file(saved_p, ex_old, loaded, reason), "reject a file with the old-style fingerprint");
        std::error_code ec_old;
        fsx::remove(probe, ec_old);
    }
    {
        auto ex_ver = ex;
        ex_ver.key.engine_version = "maya-ling-v99";
        EXPECT(!ling::sys::load_restore_file(saved_p, ex_ver, loaded, reason), "reject engine version mismatch");
    }
    {
        auto ex_mod = ex;
        ex_mod.key.model_id = "other-model.gguf";
        EXPECT(!ling::sys::load_restore_file(saved_p, ex_mod, loaded, reason), "reject model_id mismatch");
    }

    std::vector<ling::sys::RestoreSnapshotData> dir_loaded;
    std::vector<std::string> skipped;
    const size_t n_ok = ling::sys::load_restore_dir(td.string(), ex, 64ULL << 20, dir_loaded, &skipped);
    EXPECT(n_ok == 1 && dir_loaded.size() == 1, "load_restore_dir loads exactly 1 valid file (got %zu)", n_ok);
    EXPECT(skipped.size() == 8, "load_restore_dir reports 8 skipped damaged files (got %zu)", skipped.size());

    fs::remove_all(td, ec);
    std::printf("PASS test_restore_validation_and_model_keys (8 corruption cases + 7 key mismatches)\n");
}

static void test_restore_dir_cap_eviction() {
    namespace fs = std::filesystem;
    const fs::path td = fs::temp_directory_path() / ("ling_rp_cap_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(td, ec);

    const auto ex = make_test_expect(8192, 0);
    const auto sp1 = make_test_snap(ex, {1, 2, 3, 4, 5, 6, 7, 8});
    const auto sp2 = make_test_snap(ex, {11, 12, 13, 14, 15, 16, 17, 18});
    const auto sp3 = make_test_snap(ex, {21, 22, 23, 24, 25, 26, 27, 28});

    uint64_t one_sz = 0;
    const uint64_t ks = ex.key.model_id.size() + ex.key.quant_tag.size() + ex.key.engine_version.size();
    EXPECT(ling::sys::compute_restore_file_bytes(ex, 8, 1, ks, one_sz), "compute_restore_file_bytes");
    const uint64_t cap = one_sz * 2 + 128;
    // (the cap counts real disk use; measured here through the seams - each file's size as written, a roomy disk -
    //  so the figures hold on tmpfs's page-rounded blocks and on ZFS's late, compressed ones alike)
    ling::sys::RestoreCapSeams seams;
    seams.stat_bytes = [](const std::string& p) {
        std::error_code sec;
        const uint64_t n = (uint64_t) fs::file_size(p, sec);
        return sec ? 0 : n;
    };
    seams.disk_space = [](uint64_t& f, uint64_t& t) { f = 1ull << 40, t = 2ull << 40; return true; };
    std::vector<std::string> cap_lines;
    seams.log = [&cap_lines](const std::string& m) { cap_lines.push_back(m); };

    std::string err;
    EXPECT(ling::sys::save_restore_file(sp1, ex, td.string(), cap, err, seams), "save sp1: %s", err.c_str());
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT(ling::sys::save_restore_file(sp2, ex, td.string(), cap, err, seams), "save sp2: %s", err.c_str());
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT(ling::sys::save_restore_file(sp3, ex, td.string(), cap, err, seams), "save sp3 evicts sp1: %s", err.c_str());

    uint64_t total_b = 0;
    size_t count = 0;
    for (const auto& de : fs::directory_iterator(td)) {
        if (de.path().extension() == ".lingrp") {
            total_b += de.file_size();
            ++count;
        }
    }
    EXPECT(count == 2 && total_b <= cap, "cap enforced: count=%zu total_b=%llu cap=%llu",
           count, (unsigned long long) total_b, (unsigned long long) cap);
    bool named = false;
    for (const std::string& m : cap_lines)
        named |= m.find("size cap") != std::string::npos && m.find("GB at most") != std::string::npos &&
                 m.find("GB in the folder") != std::string::npos && m.find("the 1 oldest go") != std::string::npos;
    EXPECT(named, "the eviction line names the size cap with its value and the present figure");

    std::vector<ling::sys::RestoreSnapshotData> loaded;
    EXPECT(ling::sys::load_restore_dir(td.string(), ex, cap, loaded, nullptr, seams) == 2, "2 newest snapshots kept");
    bool saw1 = false, saw2 = false, saw3 = false;
    for (const auto& s : loaded) {
        if (s.tokens == sp1.tokens) saw1 = true;
        if (s.tokens == sp2.tokens) saw2 = true;
        if (s.tokens == sp3.tokens) saw3 = true;
    }
    EXPECT(!saw1 && saw2 && saw3, "oldest evicted, sp2 & sp3 retained");
    EXPECT(!ling::sys::save_restore_file(sp1, ex, td.string(), one_sz / 2, err), "refuse snapshot larger than cap");
    EXPECT(!ling::sys::save_restore_file(sp1, ex, td.string(), ling::sys::kRestoreCapNone, err, seams),
           "--restore-dir-max-mb 0: nothing written");
    // the disk's floor: a disk with less free than the 16 GB kept free takes no new point (the set cap is roomy)
    ling::sys::RestoreCapSeams full = seams;
    full.disk_space = [](uint64_t& f, uint64_t& t) { f = 1ull << 30, t = 2ull << 40; return true; };
    EXPECT(!ling::sys::save_restore_file(sp1, ex, td.string(), 64ULL << 20, err, full), "a disk under the floor refuses");
    // a .tmp an interrupted write left is gone after the next start's load
    { std::ofstream(td / "x.lingrp.tmp") << "partial"; }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    loaded.clear();
    (void) ling::sys::load_restore_dir(td.string(), ex, cap, loaded, nullptr, seams);
    EXPECT(!fs::exists(td / "x.lingrp.tmp"), "stale .tmp deleted at start");

    fs::remove_all(td, ec);
    std::printf("PASS test_restore_dir_cap_eviction (oldest evicted, total<=cap, oversized refused)\n");
}

// Where a serve run keeps its restore points when nothing named --restore-dir: <gguf folder>/saguaro-ling/
// restore-points, the folder write_config_ling names in the config too (saguaro.py: d / LING_DIR /
// "restore-points", LING_DIR = "saguaro-ling"), so a setup and a hand-run engine fall back to the same place.
static void test_default_restore_dir() {
    namespace fs = std::filesystem;
    EXPECT(ling::sys::default_restore_dir("/models/Ling-3.2-air-Maya-S.gguf") ==
               fs::path("/models/saguaro-ling/restore-points"), "the default folder sits beside the model");
    EXPECT(ling::sys::default_restore_dir("/m/a/b/Ling.gguf") == fs::path("/m/a/b/saguaro-ling/restore-points"),
           "the gguf's own folder, however deep");
    EXPECT(ling::sys::default_restore_dir("Ling.gguf") == fs::path("saguaro-ling/restore-points"),
           "a bare gguf name keeps its points beside it (relative to the cwd)");
    const auto d = ling::sys::default_restore_dir("/m/L.gguf");
    EXPECT(d.parent_path().filename() == "saguaro-ling" && d.filename() == "restore-points",
           "engine default == <model folder>/saguaro-ling/restore-points, the folder the setup writes");
    EXPECT(d.parent_path().parent_path() == fs::path("/m"), "the model's folder is the parent of the engine's");
    std::printf("PASS test_default_restore_dir\n");
}

// The serve loop's one prefix rule (ling_restore.hpp): the deepest restore point that strictly prefix-matches
// the prompt (pictures matching over the kept part too), a tie of equal depth going to the newest entry; and
// the byte count the RAM budget runs on, which has to hold every buffer a snapshot really carries.
static void test_prefix_snap_rule_and_ram_bytes() {
    namespace S = ling::sys;
    const std::vector<int> ids{1, 2, 3, 4, 5, 6, 7, 8};
    // the serve loop's cache shape (bl14): shared_ptr<const ...>, so a background write job can share the
    // snapshot it writes while the cache evicts its own hold
    auto snap_of = [](std::vector<int> toks, std::vector<std::pair<int64_t, uint64_t>> pics = {}) {
        auto sp = std::make_shared<S::RestoreSnapshotData>();
        sp->tokens = std::move(toks);
        sp->pics = std::move(pics);
        return sp;
    };
    std::deque<std::shared_ptr<const S::RestoreSnapshotData>> snaps;
    EXPECT(S::deepest_prefix_snap(snaps, ids, {}) == -1, "empty cache: nothing to stand on");
    snaps.push_back(snap_of({1, 2, 3}));
    snaps.push_back(snap_of({1, 2, 3, 4, 5}));
    EXPECT(S::deepest_prefix_snap(snaps, ids, {}) == 1, "deepest of two prefixes wins");
    snaps.push_back(snap_of({1, 2, 3}));
    EXPECT(S::deepest_prefix_snap(snaps, ids, {}) == 1, "a newer shallow entry does not beat the deeper one");
    snaps.push_back(snap_of({9, 9, 9}));
    EXPECT(S::deepest_prefix_snap(snaps, ids, {}) == 1, "a non-matching entry never wins");
    snaps.push_back(snap_of(ids));
    EXPECT(S::deepest_prefix_snap(snaps, ids, {}) == 1, "the whole prompt is not a strict prefix");
    {   // a shallower entry with mismatching pictures loses even as the newest (the review's pics-filter tie)
        std::deque<std::shared_ptr<const S::RestoreSnapshotData>> tie;
        tie.push_back(snap_of({1, 2, 3, 4, 5}, {{0, 7}}));
        tie.push_back(snap_of({1, 2, 3, 4, 5}, {{0, 7}, {7, 8}}));
        const std::vector<std::pair<int64_t, uint64_t>> req{{0, 7}, {7, 8}};
        EXPECT(S::deepest_prefix_snap(tie, ids, req) == 1, "tie: the newer state (later picture) stands");
        std::deque<std::shared_ptr<const S::RestoreSnapshotData>> bad;
        bad.push_back(snap_of({1, 2, 3, 4, 5}, {{0, 7}}));
        bad.push_back(snap_of({1, 2, 3, 4, 5}, {{0, 6}}));   // a different picture inside the kept part
        EXPECT(S::deepest_prefix_snap(bad, ids, req) == 0, "the newest with wrong pictures loses to the match");
    }
    {   // the pictures rule: only pictures starting inside the kept part decide
        EXPECT(S::pics_match_prefix({{5, 7}}, {}, 5), "a picture at the cut itself is out of the kept part");
        EXPECT(!S::pics_match_prefix({{4, 7}}, {}, 5), "a picture inside the kept part must be known");
        EXPECT(S::pics_match_prefix({{0, 7}, {6, 8}}, {{0, 7}, {7, 9}}, 6), "later pictures do not break a match");
    }
    {   // the RAM byte count: KDA state + convs, the MLA rows of every token, and the index
        const auto ex = make_test_expect(8192, 0);
        const std::vector<int> toks{1, 2, 3, 4, 5, 6, 7, 8};
        const auto sp = make_test_snap(ex, toks);
        const uint64_t want = toks.size() * sizeof(int) + sizeof(std::pair<int64_t, uint64_t>) +
                              (uint64_t) ex.n_kda_layers * (ex.kda_state_bytes + ex.kda_conv_bytes) +
                              (uint64_t) ex.n_mla_layers * toks.size() * (ex.mla_lat_row_bytes + ex.mla_kpe_row_bytes);
        EXPECT(S::restore_snapshot_ram_bytes(sp) == want, "ram bytes: kda + mla rows + index (got %llu want %llu)",
               (unsigned long long) S::restore_snapshot_ram_bytes(sp), (unsigned long long) want);
        auto kda_only = sp;
        kda_only.mla_lat.clear();
        kda_only.mla_kpe.clear();
        EXPECT(S::restore_snapshot_ram_bytes(kda_only) < S::restore_snapshot_ram_bytes(sp),
               "without the MLA rows the count drops to the KDA part (what kda_snapshot_bytes sizes on)");
        const auto longer = make_test_snap(ex, std::vector<int>(toks.size() * 2, 3));
        const uint64_t d = S::restore_snapshot_ram_bytes(longer) - S::restore_snapshot_ram_bytes(sp);
        EXPECT(d == toks.size() * sizeof(int) +
                        (uint64_t) ex.n_mla_layers * toks.size() * (ex.mla_lat_row_bytes + ex.mla_kpe_row_bytes),
               "double tokens: the MLA rows and the index grow, the KDA state does not");
    }
    std::printf("PASS test_prefix_snap_rule_and_ram_bytes\n");
}

static void test_numa_helpers() {
    const auto live = ling::sys::detect_cpu_topology();
    EXPECT(live.physical_cores >= 1 && live.numa_nodes >= 1, "live topology valid");
    EXPECT(!live.node_ids.empty() && !live.node_cpus.empty(), "live node_cpus populated");

    ling::sys::CpuTopology one;
    one.numa_nodes = 1;
    one.node_ids = {0};
    one.node_cpus[0] = {0, 1, 2, 3};
    std::vector<int> out;
    EXPECT(!ling::sys::build_numa_cpuset(one, 0, out), "1-node build_numa_cpuset returns false (no-op)");

    ling::sys::CpuTopology two;
    two.numa_nodes = 2;
    two.node_ids = {0, 1};
    two.node_cpus[0] = {0, 1, 2, 3};
    two.node_cpus[1] = {4, 5, 6, 7};
    EXPECT(ling::sys::build_numa_cpuset(two, 1, out) && out == std::vector<int>({4, 5, 6, 7}),
           "2-node build_numa_cpuset selects node 1 CPUs");
    EXPECT(!ling::sys::build_numa_cpuset(two, 5, out), "unknown node returns false");

    std::printf("PASS test_numa_helpers (live: %s)\n", live.summary.c_str());
}

static void test_direct_reader() {
    namespace fs = std::filesystem;
    const fs::path p = fs::temp_directory_path() / ("ling_direct_test_" + std::to_string(::getpid()) + ".bin");
    constexpr size_t N = 1u << 20;
    std::vector<uint8_t> data(N);
    for (size_t i = 0; i < N; ++i) data[i] = (uint8_t) ((i * 131 + 7) & 0xFF);
    {
        std::ofstream of(p, std::ios::binary);
        of.write((const char*) data.data(), (std::streamsize) data.size());
    }

    const std::vector<std::pair<uint64_t, size_t>> spans{
        {0, 4096}, {13, 5000}, {4095, 131073}, {500003, 300000}, {N - 19, 19}};

    auto verify_spans = [&](const ling::sys::DirectGgufReader& r, const char* tag) {
        for (const auto& sp : spans) {
            std::vector<uint8_t> dst(sp.second);
            EXPECT(r.read_span(sp.first, sp.second, dst.data()), "%s read_span off=%llu len=%zu",
                   tag, (unsigned long long) sp.first, sp.second);
            EXPECT(std::memcmp(dst.data(), data.data() + sp.first, sp.second) == 0,
                   "%s exact byte match off=%llu len=%zu", tag, (unsigned long long) sp.first, sp.second);
        }
    };

    auto verify_reader = [&](const std::string& path, bool want_direct) {
        ling::sys::DirectGgufReader r;
        std::string err;
        EXPECT(r.open(path, want_direct, err), "open %s (direct=%d): %s", path.c_str(), (int) want_direct, err.c_str());
        verify_spans(r, want_direct ? "direct" : "buffered");
        return r.direct_active();
    };
    const bool dir_tmp = verify_reader(p.string(), true);
    const bool buf_tmp = verify_reader(p.string(), false);
    EXPECT(!buf_tmp, "want_direct=false keeps direct_active=false");

    // Deterministic open-time O_DIRECT -> buffered fallback (simulates EINVAL on older tmpfs / unsupported FS).
    {
        ling::sys::DirectGgufReader r_open_refused;
        std::string err;
        EXPECT(r_open_refused.open_direct_refused_for_test(p.string(), EINVAL, err),
               "open_direct_refused_for_test: %s", err.c_str());
        EXPECT(!r_open_refused.direct_active(), "simulated O_DIRECT open EINVAL falls back to buffered");
        verify_spans(r_open_refused, "open_einval_fallback");
    }

#if !defined(_WIN32)
    // Deterministic read-time O_DIRECT -> buffered fallback (pread_direct failure marks fd refused and uses pread_full).
    {
        ling::sys::DirectGgufReader r_read_refused;
        std::string err;
        EXPECT(r_read_refused.open(p.string(), true, err), "open for read refusal test: %s", err.c_str());
        EXPECT(r_read_refused.force_direct_read_refusal_for_test(), "arm O_DIRECT read refusal");
        EXPECT(r_read_refused.direct_active(), "direct_active before refused O_DIRECT read");
        for (size_t i = 0; i < spans.size(); ++i) {
            const auto& sp = spans[i];
            std::vector<uint8_t> dst(sp.second);
            EXPECT(r_read_refused.read_span(sp.first, sp.second, dst.data()),
                   "read_refused fallback read_span off=%llu len=%zu",
                   (unsigned long long) sp.first, sp.second);
            EXPECT(std::memcmp(dst.data(), data.data() + sp.first, sp.second) == 0,
                   "read_refused fallback exact byte match");
            if (i == 0) {
                EXPECT(!r_read_refused.direct_active(),
                       "refused O_DIRECT read disables direct_active and falls back to buffered");
            }
        }
    }
#endif

    std::error_code ec;
    fs::remove(p, ec);

    bool shm_dir = false;
    if (fs::is_directory("/dev/shm", ec)) {
        const fs::path sp = fs::path("/dev/shm") / ("ling_direct_shm_" + std::to_string(::getpid()) + ".bin");
        {
            std::ofstream of(sp, std::ios::binary);
            of.write((const char*) data.data(), (std::streamsize) data.size());
        }
        // Linux >= 6.8 natively supports O_DIRECT on tmpfs while older kernels return EINVAL and fall back;
        // accept either mode as long as aligned and unaligned reads match byte-for-byte.
        shm_dir = verify_reader(sp.string(), true);
        const bool shm_buf = verify_reader(sp.string(), false);
        EXPECT(!shm_buf, "/dev/shm want_direct=false keeps direct_active=false");
        fs::remove(sp, ec);
    }

    std::printf("PASS test_direct_reader (tmp_direct=%d, shm_direct=%d, buffered & fallback verified)\n",
                (int) dir_tmp, (int) shm_dir);
}

// The OS layer's Windows paths (and Linux's, the same checks): the working set, the core count, the host arena,
// dropping copied pages of a mapped file, the PC's name, the disk check, and buffered reads from several threads.
static void test_os_layer() {
    namespace fs = std::filesystem;
    namespace os = maya::ds4::os;
#if defined(_WIN32) || defined(__linux__)
    EXPECT(ling::sys::process_rss_bytes() > 0, "process_rss_bytes() reads this process's resident bytes");
#endif
    const auto top = ling::sys::detect_cpu_topology();
    const int logical = std::max(1, (int) std::thread::hardware_concurrency());
    EXPECT(top.physical_cores >= 1 && top.physical_cores <= logical, "physical cores %d within 1..%d",
           top.physical_cores, logical);
    EXPECT(ling::sys::default_cpu_threads(top) >= 1, "default_cpu_threads >= 1");
#if defined(_WIN32)
    EXPECT(top.numa_nodes == 1 && top.node_cpus.count(0) == 1 && !top.node_cpus.at(0).empty(),
           "Windows: one node with its logical CPUs listed");
#endif
    EXPECT(!ling::sys::host_name().empty(), "host_name() not empty");

    {   // the host arena: page-aligned (cudaHostRegister pins whole pages), writable, freed
        const size_t bytes = (size_t) 3 << 20;
        auto* a = (uint8_t*) ling::sys::alloc_nohuge(bytes);
        EXPECT(a != nullptr, "alloc_nohuge(3 MiB)");
        if (a != nullptr) {
            EXPECT(((uintptr_t) a & 4095u) == 0, "alloc_nohuge is page-aligned");
            std::memset(a, 0x5a, bytes);
            EXPECT(a[0] == 0x5a && a[bytes - 1] == 0x5a, "alloc_nohuge writable end to end");
            ling::sys::free_nohuge(a, bytes);
        }
        EXPECT(ling::sys::alloc_nohuge(0) == nullptr, "alloc_nohuge(0) is nullptr");
    }

    const fs::path p = fs::temp_directory_path() / ("ling_os_test_" + std::to_string(::getpid()) + ".bin");
    constexpr size_t N = 4u << 20;
    std::vector<uint8_t> data(N);
    for (size_t i = 0; i < N; ++i) data[i] = (uint8_t) ((i * 167 + 11) & 0xFF);
    {
        std::ofstream of(p, std::ios::binary);
        of.write((const char*) data.data(), (std::streamsize) data.size());
    }
    {   // the copied pages of a mapped file dropped: the hint taken, the bytes still the file's afterwards
        const os::fd_t fd = os::open_ro(p.string());
        EXPECT(fd != os::kBadFd, "open_ro %s", p.string().c_str());
        const auto* m = fd != os::kBadFd ? (const uint8_t*) os::map_ro(fd, N) : nullptr;
        EXPECT(m != nullptr, "map_ro the test file");
        if (m != nullptr) {
            EXPECT(std::memcmp(m, data.data(), N) == 0, "mapped bytes match before the drop");
            const size_t dropped = ling::sys::drop_copied_pages(m + 13, N - 26);
#if defined(_WIN32) || defined(__linux__)
            EXPECT(dropped > 0 && dropped <= N - 26, "drop_copied_pages took the interior pages (%zu bytes)", dropped);
#endif
            EXPECT(ling::sys::drop_copied_pages(m, 100) == 0, "a range under two pages is left alone");
            EXPECT(ling::sys::drop_copied_pages(nullptr, N) == 0, "nullptr is left alone");
            EXPECT(std::memcmp(m, data.data(), N) == 0, "mapped bytes still the file's after the drop");
            os::unmap((void*) m, N);
        }
        if (fd != os::kBadFd) os::close_fd(fd);
    }
    {   // the disk check answers (an SSD, a hard drive or "cannot tell") without failing
        std::string dev;
        const bool rot = ling::sys::is_rotational_disk(p.string(), dev);
        EXPECT(!rot || !dev.empty(), "a rotational answer names its device");
#if defined(_WIN32)
        std::string mount;
        const int sp = ling::sys::seek_penalty(p.string(), mount);
        EXPECT(sp >= -1 && sp <= 1 && rot == (sp == 1), "seek_penalty %d agrees with is_rotational_disk", sp);
        std::printf("  (temp dir disk %s: %s)\n", mount.c_str(),
                    sp == 1 ? "hard drive" : sp == 0 ? "no seek penalty (SSD)" : "cannot tell");
#else
        std::printf("  (temp dir disk: %s %s)\n", rot ? "rotational" : "not rotational / unknown", dev.c_str());
#endif
    }
    {   // buffered reads from four threads at once: each span exact (Windows: ReadFile at an offset)
        ling::sys::DirectGgufReader r;
        std::string err;
        EXPECT(r.open(p.string(), true, err), "open for threaded reads: %s", err.c_str());
#if defined(_WIN32)
        EXPECT(!r.direct_active(), "Windows: buffered reads (direct_active false)");
#endif
        std::atomic<int> bad{0};
        std::vector<std::thread> th;
        for (int t = 0; t < 4; ++t)
            th.emplace_back([&, t] {
                std::vector<uint8_t> dst;
                for (int k = 0; k < 64; ++k) {
                    const uint64_t off = ((uint64_t) (t * 977 + k * 65537) * 31) % (N - 70000);
                    const size_t len = 1 + (size_t) ((t * 7919 + k * 104729) % 69999);
                    dst.assign(len, 0);
                    if (!r.read_span(off, len, dst.data()) || std::memcmp(dst.data(), data.data() + off, len) != 0)
                        bad.fetch_add(1);
                }
            });
        for (auto& x : th) x.join();
        EXPECT(bad.load() == 0, "threaded read_span: %d bad span(s)", bad.load());
    }
    std::error_code ec;
    fs::remove(p, ec);
    std::printf("PASS test_os_layer (%s; rss %.1f MiB)\n", top.summary.c_str(),
                (double) ling::sys::process_rss_bytes() / (1024.0 * 1024.0));
}

static void test_split_gguf_fingerprint() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("ling_split_fp_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const fs::path s1 = dir / "m-00001-of-00002.gguf";
    const fs::path s2 = dir / "m-00002-of-00002.gguf";
    {
        std::ofstream f1(s1, std::ios::binary);
        f1 << "GGUF-shard-one-payload";
        std::ofstream f2(s2, std::ios::binary);
        f2 << "GGUF-shard-two-payload";
    }
    const std::vector<std::string> set_a{s1.string(), s2.string()};
    const uint64_t fp_a1 = ling::sys::compute_gguf_set_fingerprint(set_a);
    const uint64_t fp_a2 = ling::sys::compute_gguf_set_fingerprint(set_a);
    EXPECT(fp_a1 == fp_a2, "split fingerprint is deterministic");
    const uint64_t fp_one = ling::sys::compute_gguf_fingerprint(s1.string());
    EXPECT(fp_one != fp_a1, "2-shard set fingerprint differs from 1-shard fingerprint");
    {
        std::ofstream f2(s2, std::ios::binary);
        f2 << "GGUF-shard-TWO-changed";
    }
    const uint64_t fp_b = ling::sys::compute_gguf_set_fingerprint(set_a);
    EXPECT(fp_b != fp_a1, "modifying shard 2 changes split GGUF fingerprint");
    fs::remove_all(dir, ec);
    std::printf("PASS test_split_gguf_fingerprint\n");
}

// Two different quants of one model have the same size and often the same first 64 KiB: the fingerprint must tell
// them apart from bytes elsewhere in the file and from the tensor table.
static void test_gguf_fingerprint_depth() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("ling_fp_depth_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const size_t N = 6u << 20;
    std::vector<uint8_t> a(N);
    for (size_t i = 0; i < N; ++i) a[i] = (uint8_t) ((i * 2654435761u) >> 24);
    auto write = [&](const char* name, const std::vector<uint8_t>& b) {
        const fs::path p = dir / name;
        std::ofstream f(p, std::ios::binary);
        f.write((const char*) b.data(), (std::streamsize) b.size());
        return p.string();
    };
    const std::string pa = write("a.gguf", a);
    const std::string pa2 = write("a_copy.gguf", a);
    EXPECT(ling::sys::compute_gguf_fingerprint(pa) == ling::sys::compute_gguf_fingerprint(pa2), "equal files, equal fingerprint");

    // "another quant": same size, same first 64 KiB, every later byte different
    std::vector<uint8_t> q = a;
    for (size_t i = 65536; i < N; ++i) q[i] = (uint8_t) (q[i] ^ 0x5Au);
    EXPECT(ling::sys::compute_gguf_fingerprint(write("q.gguf", q)) != ling::sys::compute_gguf_fingerprint(pa),
           "same size + same first 64 KiB, other bytes after: other fingerprint");

    // the end of the file alone differs
    std::vector<uint8_t> t = a;
    t[N - 100] ^= 1;
    EXPECT(ling::sys::compute_gguf_fingerprint(write("t.gguf", t)) != ling::sys::compute_gguf_fingerprint(pa),
           "a change in the last 64 KiB: other fingerprint");

    // one sampled window changes (the middle of the file)
    std::vector<uint8_t> m = a;
    const uint64_t step = (N - ling::sys::kFpSample) / (ling::sys::kFpSamples - 1);
    m[(size_t) (step * 64 + 10)] ^= 0x80;
    EXPECT(ling::sys::compute_gguf_fingerprint(write("m.gguf", m)) != ling::sys::compute_gguf_fingerprint(pa),
           "a change inside a sampled window: other fingerprint");

    // a small file is read whole
    std::vector<uint8_t> s1(300000, 7), s2 = s1;
    s2[299999] = 8;
    EXPECT(ling::sys::compute_gguf_fingerprint(write("s1.gguf", s1)) != ling::sys::compute_gguf_fingerprint(write("s2.gguf", s2)),
           "a small file's last byte counts");

    // the tensor table
    using FT = ling::sys::FingerprintTensor;
    const uint64_t base = ling::sys::compute_gguf_fingerprint(pa);
    const std::vector<FT> tab{{"blk.0.attn_q.weight", 8, 0, 4096, 0}, {"output.weight", 14, 4096, 8192, 0},
                              {"token_embd.weight", 30, 9000, 100, 1}};
    const uint64_t f0 = ling::sys::mix_tensor_table(base, tab);
    EXPECT(f0 == ling::sys::mix_tensor_table(base, tab), "tensor-table fingerprint is deterministic");
    EXPECT(f0 != base, "the tensor table changes the fingerprint");
    auto shuffled = tab;
    std::swap(shuffled[0], shuffled[2]);
    EXPECT(f0 == ling::sys::mix_tensor_table(base, shuffled), "the order the tensors were read in does not matter");
    auto other_type = tab;
    other_type[1].type = 8;   // (the output head Q6_K -> Q8_0 at the same place)
    EXPECT(f0 != ling::sys::mix_tensor_table(base, other_type), "another tensor type: other fingerprint");
    auto other_off = tab;
    other_off[2].offset += 32;
    EXPECT(f0 != ling::sys::mix_tensor_table(base, other_off), "another tensor offset: other fingerprint");
    auto other_size = tab;
    other_size[0].elements += 32;
    EXPECT(f0 != ling::sys::mix_tensor_table(base, other_size), "another tensor size: other fingerprint");
    auto other_name = tab;
    other_name[0].name = "blk.0.attn_k.weight";
    EXPECT(f0 != ling::sys::mix_tensor_table(base, other_name), "another tensor name: other fingerprint");
    auto other_shard = tab;
    other_shard[2].shard = 0;
    EXPECT(f0 != ling::sys::mix_tensor_table(base, other_shard), "another shard: other fingerprint");
    auto fewer = tab;
    fewer.pop_back();
    EXPECT(f0 != ling::sys::mix_tensor_table(base, fewer), "a tensor fewer: other fingerprint");

    fs::remove_all(dir, ec);
    std::printf("PASS test_gguf_fingerprint_depth\n");
}

// F32 / F16 / BF16 dense matrices become Q8_0 rows (ggml's quantize_row_q8_0_ref) while the model loads.
static void test_dense_to_q8_0() {
    namespace D = ling::dense;
    bool half_ok = true;
    for (uint32_t h = 0; h < 65536; ++h) {
        if ((h & 0x7c00u) == 0x7c00u && (h & 0x3ffu) != 0) continue;   // NaN
        if (D::f32_to_f16(D::f16_to_f32((uint16_t) h)) != (uint16_t) h) { half_ok = false; break; }
    }
    EXPECT(half_ok, "every F16 value survives F16 -> F32 -> F16");
    EXPECT(D::f16_to_f32(0x3c00) == 1.0f && D::f16_to_f32(0xc000) == -2.0f && D::f16_to_f32(0x0001) == std::ldexp(1.0f, -24),
           "F16 one, minus two, smallest subnormal");
    EXPECT(D::f32_to_f16(65519.0f) == 0x7bff && D::f32_to_f16(65520.0f) == 0x7c00, "F16 rounding at the top of the range");
    EXPECT(D::f32_to_f16(1.0f + std::ldexp(1.0f, -11)) == 0x3c00, "F16 ties go to even");
    EXPECT(D::bf16_to_f32(0x3f80) == 1.0f && D::bf16_to_f32(0xc040) == -3.0f, "BF16 one and minus three");

    // two rows of 64 values (2 blocks a row); small integers are exact in all three types
    const uint64_t rows = 2, k = 64;
    std::vector<float> v((size_t) (rows * k));
    for (size_t i = 0; i < v.size(); ++i) v[i] = (float) ((int) (i % 37) - 18);
    for (size_t i = 32; i < 64; ++i) v[i] = 0.0f;   // an all-zero block
    std::vector<uint8_t> f32b(v.size() * 4), f16b(v.size() * 2), bf16b(v.size() * 2);
    for (size_t i = 0; i < v.size(); ++i) {
        std::memcpy(&f32b[i * 4], &v[i], 4);
        const uint16_t h = D::f32_to_f16(v[i]);
        std::memcpy(&f16b[i * 2], &h, 2);
        uint32_t bits;
        std::memcpy(&bits, &v[i], 4);
        const uint16_t b = (uint16_t) (bits >> 16);
        std::memcpy(&bf16b[i * 2], &b, 2);
    }
    const std::vector<uint8_t> q32 = D::to_q8_0(D::kF32, f32b.data(), rows * k, k, "t");
    const std::vector<uint8_t> q16 = D::to_q8_0(D::kF16, f16b.data(), rows * k, k, "t");
    const std::vector<uint8_t> qbf = D::to_q8_0(D::kBF16, bf16b.data(), rows * k, k, "t");
    EXPECT(q32.size() == D::q8_0_bytes(rows, k) && q32.size() == 2 * 2 * 34, "Q8_0 size: 2 rows x 2 blocks x 34 bytes");
    EXPECT(q32 == q16 && q32 == qbf, "F32, F16 and BF16 of the same values give the same Q8_0 bytes");

    bool layout_ok = true;
    for (size_t b = 0; b < 4; ++b) {                 // block b = row b / 2, block b % 2
        const uint8_t* blk = &q32[b * 34];
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        float amax = 0;
        for (size_t j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(v[b * 32 + j]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        if (dh != D::f32_to_f16(d)) layout_ok = false;
        for (size_t j = 0; j < 32; ++j)
            if ((int8_t) blk[2 + j] != (int8_t) std::lround(v[b * 32 + j] * id)) layout_ok = false;
    }
    EXPECT(layout_ok, "scale (F16) and int8 values as ggml's quantize_row_q8_0_ref");
    const std::vector<uint8_t> zero34(34, 0);
    EXPECT(std::memcmp(&q32[34], zero34.data(), 34) == 0, "an all-zero block is all zero bytes");
    EXPECT((int8_t) q32[2 + 0] == (int8_t) std::lround(v[0] / (18.0f / 127.0f)), "the first value, quantised as expected");

    {   // dequantised values within half a step of the originals (plus the F16 scale's rounding: 127 x 2^-11 steps)
        std::vector<float> w(32 * 4);
        for (size_t i = 0; i < w.size(); ++i) w[i] = std::sin((float) i * 0.37f) * (1.0f + (float) (i / 32));
        std::vector<uint8_t> wb(w.size() * 4);
        std::memcpy(wb.data(), w.data(), wb.size());
        const auto q = D::to_q8_0(D::kF32, wb.data(), w.size(), 64, "w");
        bool close = true;
        for (size_t i = 0; i < w.size(); ++i) {
            const uint8_t* blk = &q[(i / 32) * 34];
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float d = D::f16_to_f32(dh);
            if (std::fabs(d * (float) (int8_t) blk[2 + i % 32] - w[i]) > 0.57f * d + 1e-6f) close = false;   // half a step + 127 x the F16 scale's rounding
        }
        EXPECT(close, "dequantised values within half a quantisation step (plus the F16 scale's rounding)");
    }

    auto throws = [&](auto&& fn) {
        try { fn(); } catch (const std::exception&) { return true; }
        return false;
    };
    EXPECT(throws([&] { D::to_q8_0(D::kF32, f32b.data(), 40, 40, "bad_k"); }), "rows that are not a multiple of 32 values are refused");
    EXPECT(throws([&] { D::to_q8_0(8, f32b.data(), 64, 64, "not_float"); }), "a block type is not a full-precision one");
    {
        std::vector<float> bad(32, 1.0f);
        bad[5] = std::numeric_limits<float>::infinity();
        std::vector<uint8_t> bb(32 * 4);
        std::memcpy(bb.data(), bad.data(), bb.size());
        EXPECT(throws([&] { D::to_q8_0(D::kF32, bb.data(), 32, 32, "inf"); }), "a value that is not finite is refused");
    }
    EXPECT(D::to_f32(D::kF16, f16b.data(), rows * k) == v, "F16 -> F32 (the router's weights) is exact");
    EXPECT(D::is_float_type(0) && D::is_float_type(1) && D::is_float_type(30) && !D::is_float_type(8) && !D::is_float_type(14),
           "which types count as full precision");
    std::printf("PASS test_dense_to_q8_0\n");
}

// A staged expert set of a long prompt block: one hot expert can have more rows than the set scratch holds
// (P x n_used); the tiles must cover every token once and never hold more than that (5000-token prompt crash)
static void test_moe_tiles_bound_rows() {
    namespace M = ling::moe_plan;
    constexpr int NU = 8, NE = 256;
    for (int P : {64, 256}) {
        const int max_set_rows = P * NU;
        for (int B : {P, 3 * P + 17, 4096, 8192}) {
            std::vector<int> ids((size_t) B * NU);
            for (int t = 0; t < B; ++t)
                for (int j = 0; j < NU; ++j) ids[(size_t) t * NU + j] = j == 0 ? 7 : 8 + (t * 31 + j * 13) % (NE - 8);   // 7: every token, once
            std::vector<int> in_set((size_t) NE, -1);
            in_set[7] = 0;   // the set: expert 7 alone (B rows)
            in_set[200] = 1;
            long long rows = 0, seen_tokens = 0;
            int next_t0 = 0;
            for (const auto& tl : M::tiles(ids.data(), B, NU, in_set, P)) {
                EXPECT(tl.t0 == next_t0 && tl.T > 0 && tl.T <= P, "P=%d B=%d: tiles cover the block in order", P, B);
                EXPECT(tl.rows <= max_set_rows && tl.max_rows <= tl.rows, "P=%d B=%d: a tile's rows fit the scratch", P, B);
                EXPECT(tl.max_rows == tl.T, "P=%d B=%d: expert 7's rows in the tile = its tokens", P, B);
                next_t0 = tl.t0 + tl.T;
                rows += tl.rows;
                seen_tokens += tl.T;
            }
            long long want = 0;
            for (int v : ids) want += (v == 7 || v == 200) ? 1 : 0;
            EXPECT(seen_tokens == B && rows == want, "P=%d B=%d: every row once (%lld of %lld)", P, B, rows, want);
            if (B > max_set_rows) EXPECT(!M::one_pass(want, max_set_rows), "P=%d B=%d: expert 7 alone needs tiles", P, B);
        }
    }
    // the sizes that broke: one expert with more rows than P x n_used needs tiles
    EXPECT(!M::one_pass(4096, 256 * 8) && !M::one_pass(1024, 64 * 8) && M::one_pass(2048, 256 * 8),
           "B=4096 at P=256 and B=1024 at P=64 do not fit one pass; 2048 at 256 does");
    std::vector<int> none((size_t) NE, -1);
    std::vector<int> ids((size_t) 100 * NU, 3);
    for (const auto& tl : M::tiles(ids.data(), 100, NU, none, 64))
        EXPECT(tl.rows == 0 && tl.max_rows == 0, "a tile with no row of the set says so (the caller zeroes it)");
    std::printf("PASS test_moe_tiles_bound_rows\n");
}

// --drafting: auto measures at the first start; on (the setup writes mtp) drafts without measuring; off does not draft
static void test_kv_reuse_plan() {
    namespace K = ling::kv_reuse;
    const size_t GiB = 1ull << 30, tb = K::tile_bytes(32, 128, 128);
    EXPECT(tb == 16ull << 20, "tile bytes %zu", tb);
    // one chunk: nothing is read twice
    EXPECT(K::plan(4, 32, 128, 128, 0, 2048, 2048, 20 * GiB, 0, 32 * GiB).tiles_per_layer == 0, "one chunk kept tiles");
    // 64K prompt from 0 in 2048 chunks: the last chunk starts at 63488 -> 62 tiles are read again; plenty of room
    K::Plan p = K::plan(4, 32, 128, 128, 0, 65536, 2048, 20 * GiB, 1 * GiB, 32 * GiB);
    EXPECT(p.tiles_per_layer == 62 && p.bytes == 62 * tb * 4, "64K plan %d", p.tiles_per_layer);
    // a follow-up prompt that starts deep in the context: its earlier positions' tiles count too
    p = K::plan(4, 32, 128, 128, 100000, 4096, 2048, 20 * GiB, 0, 32 * GiB);
    EXPECT(p.tiles_per_layer == 99, "follow-up plan %d", p.tiles_per_layer);   // (100000 + 2048) / 1024
    // room for part: free less reserve less 1/32 of the card, split over the layers
    p = K::plan(4, 32, 128, 128, 0, 200000, 2048, 3 * GiB, 1 * GiB, 32 * GiB);
    EXPECT(p.tiles_per_layer == (int) ((2 * GiB - GiB) / 4 / tb) && p.bytes <= 3 * GiB - 2 * GiB, "partial plan %d",
           p.tiles_per_layer);
    // too little free VRAM (or none beyond the reserve): nothing kept, today's path
    EXPECT(K::plan(4, 32, 128, 128, 0, 200000, 2048, 2 * GiB, 1 * GiB, 32 * GiB).tiles_per_layer == 0, "no room");
    EXPECT(K::plan(4, 32, 128, 128, 0, 200000, 2048, (2 * GiB) + 4 * tb - 1, 1 * GiB, 32 * GiB).tiles_per_layer == 0,
           "less than a tile a layer");
    EXPECT(K::plan(0, 32, 128, 128, 0, 200000, 2048, 20 * GiB, 0, 32 * GiB).tiles_per_layer == 0, "no MLA layer");
    std::printf("PASS test_kv_reuse_plan\n");
}

static void test_drafting_values() {
    namespace D = ling::drafting;
    for (const char* v : {"on", "mtp", "1"}) {
        const D::Choice c = D::parse(v);
        EXPECT(c.known && c.spec_k == -1 && c.load_mtp && !c.measure, "--drafting %s: drafting on, no measurement", v);
    }
    const D::Choice a = D::parse("auto");
    EXPECT(a.known && a.spec_k == -1 && a.load_mtp && a.measure, "--drafting auto: measured once, the faster kept");
    for (const char* v : {"off", "none", "0"}) {
        const D::Choice c = D::parse(v);
        EXPECT(c.known && c.spec_k == 0 && !c.load_mtp && !c.measure, "--drafting %s: no drafting", v);
    }
    EXPECT(!D::parse("sometimes").known, "an unknown value changes nothing");
    std::printf("PASS test_drafting_values\n");
}

static void test_serve_wire_control_lines() {
    namespace W = ling::wire;
    // the words serve/server.py sends: stop() writes STOP, pause() writes PAUSE / PAUSE keep (its first slice), WRAP
    // closes the thinking when the server is stopping; the reader sets the flags classify_control_line names.
    const W::ControlHit stop0 = W::classify_control_line("STOP");
    EXPECT(stop0.kind == W::Control::Stop && !stop0.keep && stop0.rid == 0, "STOP is a stop of every request");
    const W::ControlHit stop1 = W::classify_control_line("STOP 7");
    EXPECT(stop1.kind == W::Control::Stop && !stop1.keep && stop1.rid == 7, "STOP <rid> stops that request alone");
    const W::ControlHit stop2 = W::classify_control_line("STOP x");
    EXPECT(stop2.kind == W::Control::Stop && stop2.rid == 0, "STOP <other text> still stops every one (the old form)");
    const W::ControlHit pause0 = W::classify_control_line("PAUSE");
    EXPECT(pause0.kind == W::Control::Pause && !pause0.keep && pause0.rid == 0, "PAUSE is a pause");
    const W::ControlHit pause1 = W::classify_control_line("PAUSE keep");
    EXPECT(pause1.kind == W::Control::Pause && pause1.keep && pause1.rid == 0, "PAUSE keep is the first slice's pause");
    const W::ControlHit wrap0 = W::classify_control_line("WRAP");
    EXPECT(wrap0.kind == W::Control::Wrap && !wrap0.keep, "WRAP is the wrap");
    // --parallel (L9, the multi wire serve/server.py routes per request, :2628 / :2744): `PAUSE <rid>` and
    // `PAUSE <rid> keep` pause that one request; rid 0 never arrives (the server numbers requests from 1), and
    // where it appears (a bare form) it means every request, as solo means the one in flight.
    const W::ControlHit pause2 = W::classify_control_line("PAUSE 3");
    EXPECT(pause2.kind == W::Control::Pause && !pause2.keep && pause2.rid == 3, "PAUSE <rid> pauses that request");
    const W::ControlHit pause3 = W::classify_control_line("PAUSE 3 keep");
    EXPECT(pause3.kind == W::Control::Pause && pause3.keep && pause3.rid == 3, "PAUSE <rid> keep is its first slice");
    // anything else is an ordinary line: it goes to the request queue, where an unknown word answers ERR.
    for (const char* l : {"", "quit", "QUIT", "pause", "Pause", "PAUSE keep ", "PAUSE 3 keep ", "PAUSE x",
                          "PAUSE 3 keep x", "PAUSEkeep", "PAUSEX", "WRAP x", "STOPX", "GEN 8 1,2", "VLEND"}) {
        const W::ControlHit h = W::classify_control_line(l);
        EXPECT(h.kind == W::Control::None && !h.keep && h.rid == 0, "not a control line: '%s'", l);
    }
    std::printf("PASS test_serve_wire_control_lines\n");
}

static void test_conv_pick_rule() {
    namespace P = ling::pick;
    using Pics = std::vector<std::pair<int64_t, uint64_t>>;
    const std::vector<int> ids{1, 2, 3, 4, 5, 6, 7};   // (the waiting prompt)
    const std::vector<int> none;                       // (an idle conversation holding nothing)
    const Pics no_pics;
    std::vector<int> s1a{1, 2}, s1b{1, 2, 3, 4}, s2{9, 9}, whole(ids);
    const Pics pic_a{{0, 7}}, pic_b{{0, 8}};
    // every conversation holds a live request: no slot to bind, the caller queues the GEN a turn
    std::vector<P::Slot> busy_all{P::Slot{true, &s1a, &no_pics, 1}, P::Slot{true, &none, &no_pics, 2}};
    const P::Choice nb = P::pick_conv(busy_all, ids, no_pics);
    EXPECT(nb.slot == -1 && !nb.reuse, "all busy: nothing to bind, no reuse either");
    // the deepest strict prefix wins - and the choice says REUSE: that state STAYS (the caller's set-aside gate
    // clears an idle non-empty slot on every other pick; clearing a reuse pick is what killed live reuse)
    std::vector<P::Slot> two{P::Slot{false, &s1a, &no_pics, 1}, P::Slot{false, &s1b, &no_pics, 2}};
    const P::Choice c = P::pick_conv(two, ids, no_pics);
    EXPECT(c.slot == 1 && c.reuse, "the idle conversation whose state the prompt reuses the most, said as a reuse");
    std::vector<P::Slot> same{P::Slot{false, &s1a, &no_pics, 5}, P::Slot{false, &s1a, &no_pics, 4}};
    const P::Choice tie = P::pick_conv(same, ids, no_pics);
    EXPECT(tie.slot == 0 && tie.reuse, "an equal-depth tie goes to the first slot, reuse too");
    // a state covering the WHOLE prompt is no strict prefix: there is nothing to continue, and the slot's own
    // turns go set aside for it (the LRU rule, reuse off)
    std::vector<P::Slot> full{P::Slot{false, &whole, &no_pics, 1}};
    const P::Choice wf = P::pick_conv(full, ids, no_pics);
    EXPECT(wf.slot == 0 && !wf.reuse, "the whole prompt is no reuse: that slot is set aside instead");
    // the pictures must agree over the kept part or the state is a different chat's
    std::vector<P::Slot> pics{P::Slot{false, &s1a, &pic_a, 1}, P::Slot{false, &s1a, &pic_b, 2}};
    const P::Choice pc = P::pick_conv(pics, ids, pic_b);
    EXPECT(pc.slot == 1 && pc.reuse, "the slot whose pictures match over the kept part");
    const P::Choice pm = P::pick_conv(pics, ids, Pics{{0, 6}});
    EXPECT(pm.slot == 0 && !pm.reuse, "under other pictures no state continues: the LRU slot goes instead");
    // a prefix match beats the LRU rule however fresh the other slot is
    std::vector<P::Slot> pre{P::Slot{false, &s1b, &no_pics, 50}, P::Slot{false, &s2, &no_pics, 1}};
    EXPECT(P::pick_conv(pre, ids, no_pics).slot == 0, "the prefix match wins over the fresher empty-of-prefix slot");
    // no prefix anywhere: an empty idle conversation goes first (busy ones skipped), and the choice is NO reuse -
    // its held turns (none here) would stand set aside for the new prompt
    std::vector<P::Slot> mix{P::Slot{true, &none, &no_pics, 1}, P::Slot{false, &s2, &no_pics, 2},
                             P::Slot{false, &none, &no_pics, 3}};
    const P::Choice e = P::pick_conv(mix, ids, no_pics);
    EXPECT(e.slot == 2 && !e.reuse, "the empty idle conversation (the busy one skipped), not a reuse");
    // and with every idle slot full and none matching, the least recently used goes, set aside by the caller
    std::vector<P::Slot> full2{P::Slot{true, &s2, &no_pics, 1}, P::Slot{false, &s2, &no_pics, 9},
                               P::Slot{false, &s2, &no_pics, 3}};
    const P::Choice l = P::pick_conv(full2, ids, no_pics);
    EXPECT(l.slot == 2 && !l.reuse, "all full: the least recently used idle slot (the busy one skipped), not a reuse");
    std::printf("PASS test_conv_pick_rule\n");
}

static void test_deepest_prefix_snap_rule() {
    namespace R = ling::sys;
    using Snap = R::RestoreSnapshotData;
    auto snap = [](std::vector<int> toks, std::vector<std::pair<int64_t, uint64_t>> pics = {}) {
        auto s = std::make_shared<Snap>();
        s->tokens = std::move(toks);
        s->pics = std::move(pics);
        return s;
    };
    const std::vector<int> ids{1, 2, 3, 4, 5, 6};
    std::deque<std::shared_ptr<const Snap>> snaps;
    EXPECT(R::deepest_prefix_snap(snaps, ids, {}) == -1, "no restore points: nothing to stand at");
    snaps.push_back(snap({1, 2}));
    snaps.push_back(snap({1, 2, 3}));
    snaps.push_back(snap({9, 9, 9}));                      // (a different conversation)
    EXPECT(R::deepest_prefix_snap(snaps, ids, {}) == 1, "the deepest matching prefix wins");
    // the whole prompt is not a strict prefix of itself: a kept point must leave something to re-read
    snaps.push_back(snap(ids));
    EXPECT(R::deepest_prefix_snap(snaps, ids, {}) == 1, "the whole prompt never wins");
    // pictures must agree over the kept part; a picture starting at or past the cut is not in it
    std::deque<std::shared_ptr<const Snap>> sp;
    sp.push_back(snap({1, 2}, {{0, 7}}));
    EXPECT(R::deepest_prefix_snap(sp, {1, 2, 3}, {{0, 7}}) == 0, "same picture over the kept part matches");
    EXPECT(R::deepest_prefix_snap(sp, {1, 2, 3}, {{0, 8}}) == -1, "a different picture does not");
    EXPECT(R::deepest_prefix_snap(sp, {1, 2, 3, 4}, {{0, 7}, {3, 5}}) == 0,
           "a picture starting at or past the cut is no part of the match");
    sp.push_back(snap({1, 2}, {{2, 6}}));
    EXPECT(R::deepest_prefix_snap(sp, {1, 2, 3}, {{0, 7}}) == 0, "a snapshot's picture past the cut is no part either");
    // the tie between two same-depth prefixes goes to the LAST (newest) entry: the fresher state to stand at
    std::deque<std::shared_ptr<const Snap>> tie;
    tie.push_back(snap({1, 2}, {{0, 7}}));
    tie.push_back(snap({1, 2}, {{0, 7}}));
    EXPECT(R::deepest_prefix_snap(tie, ids, {{0, 7}}) == 1, "newest wins an equal-length tie");
    // and the serve loop's own call shape: pics lists filtered exactly as pics_match_prefix agrees them
    EXPECT(R::pics_match_prefix({{0, 7}, {40, 1}}, {{0, 7}}, 10), "pics_match_prefix ignores pictures past the cut");
    EXPECT(!R::pics_match_prefix({{0, 7}}, {{0, 7}, {40, 1}}, 50), "pics_match_prefix sees the missing one at 50");
    std::printf("PASS test_deepest_prefix_snap_rule\n");
}

// bl14: the serve loop's push-then-evict-while-writing, at the header level - a fake write fn (no model, no
// disk), the real BgWriter and the real hash / RAM-byte helpers: a point pushed to the cache and handed to
// the writer's queue, then evicted WHILE its write runs - the job shares the snapshot (the cache's eviction
// frees the cache's hold only), the write reads its data intact, and the drained Result reports how it went.
// Then the over-budget shape: a point over the RAM budget is written then not kept - the job holds the only
// reference until written (the weak_ptr is alive while the write runs, expires once the writer is gone).
// And a failed write drains ok=false - what the serve thread's "ling restore: skipping save" message keys on.
static void test_push_evict_while_writing() {
    namespace S = ling::sys;
    using Snap = S::RestoreSnapshotData;
    using maya::program::BgWriter;
    const auto ex = make_test_expect(8192, 0);
    const std::vector<int> toks{1, 2, 3, 4};
    auto make_snap = [&toks] {
        auto sp = std::make_shared<Snap>();
        sp->tokens = toks;
        sp->pics = {{0, 7}};
        return sp;
    };
    // each phase's own gate: its write fn waits on it, the test opens it once the check it guards is done
    std::mutex gmu1, gmu2;
    std::condition_variable gcv1, gcv2;
    bool go1 = false, go2 = false;
    std::atomic<bool> started{false};
    std::atomic<bool> data_ok{false};
    auto wait_started = [](std::atomic<bool>& f) {
        const auto t0 = std::chrono::steady_clock::now();
        while (!f.load() && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10))
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return f.load();
    };

    std::weak_ptr<const Snap> wk1, wk2;
    {
        BgWriter::Options bo;
        bo.delay_s = 0.0;   // written as soon as the writer gets to it (the test's own timing drives the rest)
        BgWriter w(std::move(bo));

        // 1. push, then evict while the write runs: the job shares the snapshot, the cache's eviction frees
        //    the cache's hold only - snap_ram comes back with the entry, the write reads its data intact
        auto sp1 = make_snap();
        wk1 = sp1;
        const uint64_t nb1 = S::restore_snapshot_ram_bytes(*sp1);
        const uint64_t key1 = S::restore_snapshot_hash(*sp1, ex.key);
        std::deque<std::shared_ptr<const Snap>> snaps;
        uint64_t snap_ram = 0;
        snaps.push_back(sp1);
        snap_ram += nb1;
        BgWriter::Job job1;
        job1.key = key1;
        job1.bytes = nb1;
        job1.write = [sp1, &gmu1, &gcv1, &go1, &started, &data_ok, toks](const std::atomic<bool>& cancel) -> bool {
            if (cancel.load(std::memory_order_relaxed)) return false;
            started.store(true);
            std::unique_lock<std::mutex> lk(gmu1);
            gcv1.wait(lk, [&] { return go1; });
            data_ok.store(sp1->tokens == toks && sp1->pics.size() == 1);
            return true;
        };
        EXPECT(w.submit(std::move(job1)), "the pushed point's write queues");
        EXPECT(wait_started(started), "the write started (the queue ran)");
        EXPECT(w.held_bytes() == nb1, "the writer holds the point's bytes while it writes");
        EXPECT(!snaps.empty() && snap_ram == nb1, "the cache holds the point, its bytes accounted");
        snap_ram -= S::restore_snapshot_ram_bytes(*snaps.front());
        snaps.pop_front();
        EXPECT(snaps.empty() && snap_ram == 0, "the eviction: the cache is empty, its RAM accounted back");
        sp1.reset();   // (the cache's hold is gone and the local goes: the job's capture is the only one left)
        EXPECT(!wk1.expired(), "the evicted point lives on: the job holds it (the write's own reference)");
        {   // open the gate: the write finishes, reading its data intact
            std::lock_guard<std::mutex> lk(gmu1);
            go1 = true;
        }
        gcv1.notify_all();
        w.wait(key1);
        std::vector<BgWriter::Result> rs;
        w.drain_done(rs);
        EXPECT(rs.size() == 1 && rs[0].key == key1 && rs[0].ok, "the write drained ok under its key");
        EXPECT(data_ok.load(), "the write read the snapshot intact after the cache evicted it");
        EXPECT(w.held_bytes() == 0, "the writer's hold ended with the write");

        // 2. over the RAM budget: written then not kept - never pushed to the cache, the job holds the only
        //    reference until written (the weak_ptr is alive while the write runs)
        auto sp2 = make_snap();
        wk2 = sp2;
        const uint64_t key2 = key1 + 1;
        std::atomic<bool> started2{false}, data_ok2{false};
        BgWriter::Job job2;
        job2.key = key2;
        job2.bytes = S::restore_snapshot_ram_bytes(*sp2);
        job2.write = [sp2, &gmu2, &gcv2, &go2, &started2, &data_ok2, toks](const std::atomic<bool>& cancel) -> bool {
            if (cancel.load(std::memory_order_relaxed)) return false;
            started2.store(true);
            std::unique_lock<std::mutex> lk(gmu2);
            gcv2.wait(lk, [&] { return go2; });
            data_ok2.store(sp2->tokens == toks);
            return true;
        };
        EXPECT(w.submit(std::move(job2)), "the over-budget point's write queues");
        EXPECT(wait_started(started2), "the over-budget write started");
        sp2.reset();   // (the local goes: the job's capture is the only strong reference now)
        EXPECT(!wk2.expired(), "the over-budget point's only reference is the job's");
        {
            std::lock_guard<std::mutex> lk(gmu2);
            go2 = true;
        }
        gcv2.notify_all();
        w.wait(key2);
        rs.clear();   // (drain_done appends: each phase reads only its own result)
        w.drain_done(rs);
        EXPECT(rs.size() == 1 && rs[0].key == key2 && rs[0].ok, "the over-budget write drained ok");
        EXPECT(data_ok2.load(), "the over-budget write read its snapshot intact (nothing else held it)");

        // 3. a failed write reports ok=false: the serve thread's "skipping save" message keys on it
        const uint64_t key3 = key1 + 2;
        BgWriter::Job job3;
        job3.key = key3;
        job3.write = [](const std::atomic<bool>&) -> bool { return false; };
        EXPECT(w.submit(std::move(job3)), "the failing write queues");
        w.wait(key3);
        rs.clear();   // (drain_done appends: each phase reads only its own result)
        w.drain_done(rs);
        EXPECT(rs.size() == 1 && rs[0].key == key3 && !rs[0].ok, "the failed write drains with ok=false");
    }   // (the writer is gone - its destructor flushed (nothing left) and joined: its holds went with it)
    EXPECT(wk1.expired() && wk2.expired(), "the job's holds ended with the writer: the snapshots are gone");
    std::printf("PASS test_push_evict_while_writing\n");
}

static void test_elastic_kv_reservation_covers_drafter() {
    namespace X = ling::elastic;
    // The 12-02 T4 smoke (LF1) and its card rerun at 03:35: Ling-3.2-air Maya-S IQ2_XXS on 4x T4, 42L = 35 KDA +
    // 7 MLA split 12/10/10/10 - the MLA layers (every 6th: 5,11,17,23,29,35,41) land 2,1,2,2 per GPU - at 131072
    // ctx, fp16 rows 1024 B (lat, kv_lora 512) + 128 B (k_pe, n_rot 64) on 2 MiB granules.  GPU3's trunk span ends
    // at exactly 288 MiB and the drafter (the MTP block, always the split's last stage) rides at its end.  The
    // reservation is elastic::reserve_span - the ONE layout Model::kv_reserve_gpu runs, regions and all, with the
    // drafter's pair registered inside it.  Two load failures pinned here:
    //   before the fix:      trunk-only reservation, the MTP block's pair at its end
    //                        -> "could not map a context-cache granule at +301989888"
    //   the fix's card rerun: reservation grown through the pair, but the pair laid out AGAIN off the grown va
    //                        -> "could not map a context-cache granule at +452984832" (the reservation's own end);
    //     unrepeatable now: kv_reserve_gpu registers these very regions and the MTP block picks them up by index.
    const size_t gran = (size_t) 2 << 20, ctx = 131072, lat = 1024, kpe = 128;
    const int mla_per_gpu[4] = {2, 1, 2, 2};   // (the smoke's 4-way split; CUDA3 hosts the drafter)
    for (int gi = 0; gi < 4; ++gi) {
        const X::Span sp = X::reserve_span(ctx, lat, kpe, gran, mla_per_gpu[gi], gi == 3);
        EXPECT((sp.drafter >= 0) == (gi == 3), "CUDA%d: the drafter is %s", gi, gi == 3 ? "here" : "elsewhere");
        EXPECT(sp.regions.size() == 2 * (size_t) mla_per_gpu[gi] + (gi == 3 ? 2u : 0u),
               "CUDA%d: two regions per MLA layer, the drafter's pair last", gi);
        EXPECT(sp.va % gran == 0, "CUDA%d: the reservation is a granule multiple", gi);
        for (size_t r = 0; r < sp.regions.size(); ++r) {
            EXPECT(sp.regions[r].off % gran == 0 && sp.regions[r].cap % gran == 0,
                   "CUDA%d region %zu: granule-bounded", gi, r);
            EXPECT(r == 0 || sp.regions[r].off == sp.regions[r - 1].off + sp.regions[r - 1].cap,
                   "CUDA%d region %zu: no gap behind its neighbour", gi, r);
            for (uint64_t o = sp.regions[r].off; o < sp.regions[r].off + sp.regions[r].cap; o += gran)
                if (o + gran > sp.va) EXPECT(false, "CUDA%d region %zu: a granule at +%llu stands outside the reservation",
                                             gi, r, (unsigned long long) o);
        }
        if (gi == 3) continue;
        EXPECT(sp.va == (uint64_t) mla_per_gpu[gi] * (((uint64_t) 128 << 20) + ((uint64_t) 16 << 20)),
               "CUDA%d: the trunk-only reservation is %d x one 144 MiB pair", gi, mla_per_gpu[gi]);
    }
    const X::Span g3 = X::reserve_span(ctx, lat, kpe, gran, 2, true);
    EXPECT(g3.drafter == 4, "GPU3: the drafter's lat region is kv_reg index 4, after the trunk's four");
    EXPECT(g3.regions[(size_t) g3.drafter].off == (uint64_t) 288 << 20,
           "the drafter begins at GPU3's trunk end: +%llu (the smoke's +301989888)",
           (unsigned long long) g3.regions[(size_t) g3.drafter].off);
    EXPECT(g3.va == (uint64_t) 452984832, "GPU3's reservation reaches 432 MiB = 452984832 B, not the trunk's 288 (got %llu B)",
           (unsigned long long) g3.va);
    EXPECT(g3.regions[(size_t) g3.drafter + 1].off + g3.regions[(size_t) g3.drafter + 1].cap == g3.va,
           "the last drafter granule ends exactly at the reservation's end");
    // failure #1 as an invariant: with the trunk-only reservation the drafter's FIRST granule was the one refused
    const uint64_t res_trunk = (uint64_t) 288 << 20;   // 301989888 B
    EXPECT(g3.regions[(size_t) g3.drafter].off == res_trunk && g3.regions[(size_t) g3.drafter].off + gran > res_trunk,
           "a trunk-sized reservation cannot map the drafter's first granule (the smoke's +301989888)");
    // failure #2 as an invariant: mla_pair run a SECOND time off the grown reservation parks the pair's first
    // granule at exactly +452984832 - the card rerun's message - one pair past the reserved bytes
    X::Region bad[2];
    uint64_t bad_end = 0;
    X::mla_pair(g3.va, ctx, lat, kpe, gran, bad, &bad_end);
    EXPECT(bad[0].off == g3.va && bad[0].off + gran > g3.va,
           "a pair based on the grown reservation begins at its end (+452984832) - the base is the trunk's end, never the reservation");
    EXPECT(bad_end == (uint64_t) 576 << 20, "that pair reaches 576 MiB: 144 MiB outside the reservation");
    // a trunk end off the granule grid still puts every region on bounds, gap-free, inside the reservation
    const X::Span m = X::reserve_span(4096, lat, kpe, gran, 2, true);
    for (const auto& r : m.regions)
        EXPECT(r.off % gran == 0 && r.cap % gran == 0 && r.off + r.cap <= m.va,
               "a non-aligned span still puts the regions on the granule grid, inside the reservation");
    // a one-token ctx still costs a granule per region (the h vectors size by cap / gran: never zero)
    const X::Span t = X::reserve_span(1, 10, 10, gran, 1, true);
    EXPECT(t.regions.size() == 4 && t.va == 4 * gran && t.drafter == 2,
           "a one-token ctx still reserves a granule pair for the trunk and one for the drafter");
    // the grow loops' backing arithmetic on the drafter's regions: rows * row bytes rounded up, never past the cap
    const X::Region& dlat = g3.regions[(size_t) g3.drafter];
    const uint64_t back = std::min<uint64_t>(dlat.cap, (uint64_t) X::align_up(ctx / 2 * dlat.row, gran));
    EXPECT(back == (uint64_t) X::align_up(ctx / 2 * dlat.row, gran) && dlat.off + back <= g3.va,
           "half the ctx of drafter lat rows backs inside the reservation");
    std::printf("PASS test_elastic_kv_reservation_covers_drafter\n");
}

static void test_hip_alloc_step() {
    // (L11) the HIP grow's allocation step, the hy4 G15 / GLM G20 rule: at least 2 MiB, a whole number of the
    // driver's MINIMUM granule.  The RX 9070 XT (gfx1201) reports 4 KiB and refused the tens-of-KiB grows that
    // minimum produced (the 12-01 hy4 sweep died at position 6144); every AMD run since asks 2 MiB or coarser.
    namespace X = ling::elastic;
    EXPECT(X::hip_alloc_step(0) == (2ull << 20), "no reported minimum: the 2 MiB step itself");
    EXPECT(X::hip_alloc_step(4096) == (2ull << 20), "gfx1201's 4 KiB minimum grows in 2 MiB steps");
    EXPECT(X::hip_alloc_step(65536) == (2ull << 20), "a 64 KiB minimum still grows in 2 MiB steps");
    EXPECT(X::hip_alloc_step(2ull << 20) == (2ull << 20), "a 2 MiB minimum is the step exactly");
    EXPECT(X::hip_alloc_step(8ull << 20) == (8ull << 20), "a coarser minimum wins: 8 MiB stays 8 MiB");
    EXPECT(X::hip_alloc_step(3ull << 20) == (3ull << 20), "a 3 MiB minimum stays a whole granule of it");
    EXPECT(X::hip_alloc_step(1536) > (2ull << 20) && X::hip_alloc_step(1536) % 1536 == 0,
           "an odd 1.5 KiB minimum: the step rounds up past 2 MiB to a whole number of it");
    for (const uint64_t min : {4096ull, 65536ull, 1536ull, 3ull << 20, 8ull << 20})
        EXPECT(X::hip_alloc_step(min) >= (2ull << 20) && X::hip_alloc_step(min) % min == 0,
               "every answer is at least 2 MiB and a whole number of the minimum (min %llu)",
               (unsigned long long) min);
    std::printf("PASS test_hip_alloc_step\n");
}

static void test_elastic_kv_reservation_per_conversation() {
    namespace X = ling::elastic;
    // L9 (--parallel): one span a conversation inside one reservation - its two ctx-row regions a MLA layer and
    // its OWN drafter pair (two drafting conversations must never share rows).  Same figures as the T4 test:
    // 131072 ctx, fp16 rows 1024 + 128 B, 2 MiB granules, 2 MLA layers a GPU, the drafter on GPU3.
    const size_t gran = (size_t) 2 << 20, ctx = 131072, lat = 1024, kpe = 128;
    const X::Span one = X::reserve_span(ctx, lat, kpe, gran, 2, true);
    const X::MultiSpan m1 = X::reserve_span_multi(ctx, lat, kpe, gran, 2, true, 1);
    EXPECT(m1.regions == one.regions && m1.va == one.va, "one conversation: exactly the single-span layout");
    EXPECT(m1.drafter_of(0) == one.drafter, "one conversation: the drafter keeps its region index");

    const int nc = 3;
    const X::MultiSpan m = X::reserve_span_multi(ctx, lat, kpe, gran, 2, true, nc);
    EXPECT(m.regions_per_conv == 6 && m.regions.size() == (size_t) nc * 6,
           "three conversations: six regions each (two MLA pairs + the drafter's pair)");
    EXPECT(m.va == one.va * (uint64_t) nc, "the reservation is three single-span reservations concatenated");
    for (int c = 0; c < nc; ++c) {
        const X::Span s = X::reserve_span(ctx, lat, kpe, gran, 2, true);
        EXPECT(m.drafter_of(c) == (int) (m.base(c) + 4), "conv %d: its own drafter pair at its span's end", c);
        for (size_t r = 0; r < m.regions_per_conv; ++r) {
            const X::Region& got = m.regions[m.base((size_t) c) + r];
            const X::Region& want = s.regions[r];
            EXPECT(got.cap == want.cap && got.row == want.row, "conv %d region %zu: the single span's sizes", c, r);
            EXPECT(got.off % gran == 0 && got.cap % gran == 0, "conv %d region %zu: granule-bounded", c, r);
            EXPECT(got.off + got.cap <= m.va, "conv %d region %zu: inside the reservation", c, r);
            const size_t gi = m.base(c) + r;
            EXPECT(gi == 0 || m.regions[gi].off == m.regions[gi - 1].off + m.regions[gi - 1].cap,
                   "conv %d region %zu: no gap behind its neighbour", c, r);
        }
        // the per-conversation backing: rows [0, n) of conv c's lat region i stand inside its region
        const X::Region& l0 = m.regions[m.lat_of(c, 0)];
        const uint64_t back = std::min<uint64_t>(l0.cap, (uint64_t) X::align_up(ctx / 4 * l0.row, gran));
        EXPECT(l0.off + back <= l0.off + l0.cap && l0.off + back <= m.va,
               "conv %d: a quarter-ctx of lat rows backs inside its own region", c);
    }
    // the conversations' spans do not overlap: conv c+1 begins where conv c ends, the drafter's pair between
    for (int c = 1; c < nc; ++c)
        EXPECT(m.regions[m.base(c)].off == m.regions[m.base(c) - 1].off + m.regions[m.base(c) - 1].cap,
               "conv %d begins where conv %d ends (no overlap)", c, c - 1);
    // no drafter on this GPU: -1 a conversation and the spans are the trunk pairs alone
    const X::MultiSpan nd = X::reserve_span_multi(ctx, lat, kpe, gran, 2, false, 2);
    EXPECT(nd.drafter_of(0) < 0 && nd.drafter_of(1) < 0, "no drafter here: no conversation has one");
    EXPECT(nd.regions.size() == 8 && nd.regions_per_conv == 4 && nd.va == 2 * (one.va - 144ull * (1 << 20)),
           "no drafter here: two MLA pairs a conversation (four regions), each span a trunk span");
    // a one-token ctx still costs a granule per region, times every conversation (h vectors never size to zero)
    const X::MultiSpan t = X::reserve_span_multi(1, 10, 10, gran, 1, true, 2);
    EXPECT(t.regions.size() == 8 && t.va == 8 * gran, "a one-token ctx: a granule per region per conversation");
    std::printf("PASS test_elastic_kv_reservation_per_conversation\n");
}

// evict-skip-saved at Ling's restore folder: the point's file name is its identity - the model key mixed
// with the tokens and the pictures' hashes - so restore_point_path is what push_snap and the exit save
// check for "already saved at its length" (QFN's SessionDir::already_saved's shape): the same tokens,
// the same pictures and the same key are the same path (the file stands, no second write), and a longer
// / shorter / different token list, different pictures or a different model key are another path (the
// write proceeds).  And save_restore_file writes exactly that path, so the file the check finds is the
// point's own.
static void test_restore_point_saved_decision() {
    namespace fs = std::filesystem;
    const fs::path td = fs::temp_directory_path() / ("ling_rp_skip_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(td, ec);
    fs::create_directories(td, ec);

    const auto ex = make_test_expect(8192, 0);
    const std::vector<int> toks{10, 20, 30, 40, 50, 60, 70, 80};
    const auto sp = make_test_snap(ex, toks);
    const uint64_t key = ling::sys::restore_snapshot_hash(sp, ex.key);
    const std::string here = ling::sys::restore_point_path(td.string(), key);

    // the same identity at the same length: the same path - a file there is the point, no second write
    EXPECT(ling::sys::restore_point_path(td.string(), ling::sys::restore_snapshot_hash(sp, ex.key)) == here,
           "the same point hashes to the same path");
    // the conversation grew, was rewound, is another one's, carries other pictures, or runs under another
    // model key: another path - the write proceeds
    auto grew = sp;
    grew.tokens.push_back(90);
    EXPECT(ling::sys::restore_point_path(td.string(), ling::sys::restore_snapshot_hash(grew, ex.key)) != here,
           "a longer point is another file");
    auto shorter = sp;
    shorter.tokens.resize(4);
    EXPECT(ling::sys::restore_point_path(td.string(), ling::sys::restore_snapshot_hash(shorter, ex.key)) != here,
           "a shorter point is another file");
    auto other = sp;
    other.tokens[3] = 41;
    EXPECT(ling::sys::restore_point_path(td.string(), ling::sys::restore_snapshot_hash(other, ex.key)) != here,
           "another conversation's tokens are another file");
    auto pics = sp;
    pics.pics[0].second = 0xDEADBEEF;
    EXPECT(ling::sys::restore_point_path(td.string(), ling::sys::restore_snapshot_hash(pics, ex.key)) != here,
           "other pictures are another file");
    auto ex2 = ex;
    ex2.key.model_id = "another-model.gguf";
    EXPECT(ling::sys::restore_point_path(td.string(), ling::sys::restore_snapshot_hash(sp, ex2.key)) != here,
           "another model's key is another file");

    // save_restore_file writes exactly the path: the point on disk is found by the check, and reads back
    std::string err;
    EXPECT(ling::sys::save_restore_file(sp, ex, td.string(), 64ULL << 20, err), "save valid .lingrp: %s", err.c_str());
    EXPECT(fs::exists(here), "the saved point stands at its path");
    ling::sys::RestoreSnapshotData loaded;
    std::string reason;
    EXPECT(ling::sys::load_restore_file(fs::path(here), ex, loaded, reason), "the point reads back: %s", reason.c_str());
    EXPECT(loaded.tokens == sp.tokens && loaded.pics == sp.pics, "the file is the point's own");

    fs::remove_all(td, ec);
    std::printf("PASS test_restore_point_saved_decision\n");
}

// 16. the restore of lent expert slots (ling_slot_restore.hpp, PLAN-ling-prompt-slot-143): a fake
//     file whose read fails once leaves its slot free - the expert the next request reads again -
//     and the restore says so, while the old mark-before-read bookkeeping would leave the slot
//     resident over the prompt's bytes and compute with them
static void test_slot_restore_fake_file() {
    constexpr int NE = 4, NRES = 3, BLOB = 16, FROM = 1;   // slot 0 sits below the lent run (FROM)
    // the fake file: expert e's bytes are e+1 everywhere; the fake slots hold the prompt's rows (0xAA)
    std::vector<uint8_t> file((size_t) NE * BLOB, 0);
    for (int e = 0; e < NE; ++e) std::fill(file.begin() + (size_t) e * BLOB, file.begin() + (size_t) (e + 1) * BLOB, (uint8_t) (e + 1));
    std::vector<uint8_t> vram((size_t) NRES * BLOB, 0xAA);
    std::vector<int> owner = {0, 1, 2};                       // what each slot held before the lend
    std::vector<int> slot(NE, -1), out_owner(NRES, -1);       // the maps the restore decides
    slot[0] = 0;                                               // slot 0 was resident before and is not lent
    out_owner[0] = 0;
    int fail_left = 1;                                         // (the fake file fails once)
    int put_failed = 0, reads = 0;
    auto read = [&](int, int) {
        ++reads;
        if (fail_left > 0) {
            --fail_left;
            return false;
        }
        return true;
    };
    auto put = [&](int sl, int e) {
        if (e == 1) ++put_failed;
        std::memcpy(vram.data() + (size_t) sl * BLOB, file.data() + (size_t) e * BLOB, BLOB);
    };

    // run 1: the read of expert 1 (the first read the run issues, slot 1) fails once
    const ling::slot_restore::Result r1 = ling::slot_restore::restore(NRES, FROM, owner, slot, out_owner, read, put);
    EXPECT(r1.failed == 1, "the failed read is reported (got %d)", r1.failed);
    EXPECT(r1.first_sl == 1 && r1.first_e == 1, "the failure names its slot and expert (got %d/%d)", r1.first_sl,
           r1.first_e);
    EXPECT(slot[1] == -1, "a failed read leaves the slot free (got %d)", slot[1]);
    EXPECT(out_owner[1] == -1, "the failed slot's owner is cleared (got %d)", out_owner[1]);
    EXPECT(slot[2] == 2 && out_owner[2] == 2, "the slots after the failure are still decided (got %d/%d)", slot[2],
           out_owner[2]);
    EXPECT(slot[0] == 0 && out_owner[0] == 0, "the slot below the lent run is untouched (got %d/%d)", slot[0],
           out_owner[0]);
    EXPECT(reads == 2, "every lent slot was read (got %d)", reads);
    EXPECT(put_failed == 0, "nothing is copied for the failed read (got %d)", put_failed);
    bool still_prompt = true;
    for (int i = 0; i < BLOB; ++i) still_prompt = still_prompt && vram[(size_t) 1 * BLOB + i] == 0xAA;
    EXPECT(still_prompt, "the failed slot still holds the prompt's rows - the old rule would compute with them");

    // the old bookkeeping, on the same fake: the slot entered as resident before the read, so the
    // failed read leaves it resident over the prompt's bytes (the defect PLAN-ling-prompt-slot-143 fixes)
    std::vector<int> old_slot(NE, -1), old_owner(NRES, -1);
    old_slot[0] = 0;
    old_owner[0] = 0;
    int fail2 = 1;
    auto old_read = [&](int, int) { return fail2-- <= 0; };   // (the first read fails, as in run 1)
    auto old_put = [&](int sl, int e) {
        std::memcpy(vram.data() + (size_t) sl * BLOB, file.data() + (size_t) e * BLOB, BLOB);
    };
    for (int sl = FROM; sl < NRES; ++sl) {   // (mark first, read after: the released code's order)
        const int e = owner[(size_t) sl];
        old_slot[(size_t) e] = sl;
        old_owner[(size_t) sl] = e;
        if (!old_read(sl, e)) continue;
        old_put(sl, e);
    }
    EXPECT(old_slot[1] == 1, "the old rule leaves the failed slot resident - the defect the fix removes");
    EXPECT(old_slot[1] != slot[1], "the fixed rule differs from the old one exactly where the read failed");

    // run 2: the next request reads the expert again - the same restore on a healthy file decides all
    vram.assign((size_t) NRES * BLOB, 0xAA);
    slot.assign(NE, -1);
    out_owner.assign(NRES, -1);
    slot[0] = 0;
    out_owner[0] = 0;
    const ling::slot_restore::Result r2 = ling::slot_restore::restore(NRES, FROM, owner, slot, out_owner, read, put);
    EXPECT(r2.failed == 0, "the re-read decides every slot (got %d)", r2.failed);
    EXPECT(slot[1] == 1 && out_owner[1] == 1 && slot[2] == 2 && out_owner[2] == 2, "the re-read's maps");
    EXPECT(vram[(size_t) 1 * BLOB] == 2, "the re-read put the expert's bytes into the slot");

    // an owner the lend never touched (-1) is skipped, never read, never marked
    std::vector<int> sp = {0, -1, 2};
    std::vector<int> s2(NE, -1), o2(NRES, -1);
    int reads2 = 0;
    const ling::slot_restore::Result r3 =
        ling::slot_restore::restore(NRES, 0, sp, s2, o2, [&](int, int) { ++reads2; return true; },
                                    [&](int, int) {});
    EXPECT(r3.failed == 0 && reads2 == 2, "the -1 owner is skipped (reads %d)", reads2);
    EXPECT(s2[1] == -1 && o2[1] == -1, "the skipped slot stays free");

    std::printf("PASS test_slot_restore_fake_file (a fake file that fails once; NE=%d NRES=%d FROM=%d)\n", NE, NRES,
                FROM);
}

// 17. the model host's seat: a drive that fails leaves no slot counted without an expert; a stop ends a read of several
//     cards at one block on all of them; the options the seat cannot serve are refused
static void test_host_seam() {
    using namespace ling;
    {
        std::vector<int> slot(8, -1), owner = {5, 6};
        slot[5] = 0, slot[6] = 1;
        const std::vector<int> order = {0, 1, 2, 3, 4, 7};
        const auto bad = [](int e) { return e != 1 && e != 4; };   // (only these two can be read)
        const int n = seam::refill(2, 7, order, slot, owner, [&](int e, int) { return !bad(e); });
        EXPECT(n == 4 && (int) owner.size() == n, "the slots end where the experts do (%d)", n);
        for (int sl = 0; sl < (int) owner.size(); ++sl)
            EXPECT(owner[(size_t) sl] >= 0 && slot[(size_t) owner[(size_t) sl]] == sl, "slot %d holds its expert", sl);
        EXPECT(slot[0] == -1 && slot[7] == -1, "an unread expert has no slot");
        int asked = 0;
        std::vector<int> many(100), s2(100, -1), o2;
        std::iota(many.begin(), many.end(), 0);
        EXPECT(seam::refill(0, 50, many, s2, o2, [&](int, int) { return ++asked, false; }) == 0 && asked == seam::kBadReads,
               "a dead drive is asked %d times", asked);
        slot.assign(8, -1), owner.clear();
        EXPECT(seam::refill(0, 3, order, slot, owner, [](int, int) { return true; }) == 3 && owner == (std::vector<int>{0, 1, 2}),
               "a good drive fills every slot in order");
    }
    for (const int stop_at : {-1, 0, 1, 5, 11}) {   // three cards, twelve blocks, the stop set while card 0 reads block stop_at
        std::atomic<bool> stop{false};
        seam::ReadFeed feed(12, &stop);
        std::atomic<int> stands[3] = {{0}, {0}, {0}};
        std::vector<std::thread> t;
        for (int g = 0; g < 3; ++g)
            t.emplace_back([&, g] {
                for (int b = 0; b < 12; ++b) {
                    if (g == 0 && !feed.feed(b)) break;
                    while (g > 0 && stands[g - 1].load() <= b && !feed.over(b)) std::this_thread::yield();
                    if (feed.over(b)) break;
                    if (g == 0 && b == stop_at) stop = true;
                    if (g == 2) std::this_thread::sleep_for(std::chrono::microseconds(200));   // (the last card is behind)
                    stands[g] = b + 1;
                }
            });
        for (auto& x : t) x.join();
        const int want = stop_at < 0 ? 12 : stop_at + 1;
        EXPECT(feed.end() == want, "stop at %d: the read ends at %d", stop_at, feed.end());
        for (int g = 0; g < 3; ++g) EXPECT(stands[g].load() == want, "stop at %d: card %d stands at %d", stop_at, g, stands[g].load());
    }
    EXPECT(seam::refusal(1, false, false).empty(), "the family's own options start");
    EXPECT(!seam::refusal(2, false, false).empty() && !seam::refusal(1, true, false).empty() && !seam::refusal(1, false, true).empty(),
           "parallel, tensor parallel and the drafter are refused");
    std::printf("PASS test_host_seam\n");
}

int main() {
    test_host_seam();
    test_expert_slot_order_regression();
    test_restore_validation_and_model_keys();
    test_restore_dir_cap_eviction();
    test_default_restore_dir();
    test_prefix_snap_rule_and_ram_bytes();
    test_split_gguf_fingerprint();
    test_gguf_fingerprint_depth();
    test_dense_to_q8_0();
    test_moe_tiles_bound_rows();
    test_drafting_values();
    test_kv_reuse_plan();
    test_serve_wire_control_lines();
    test_conv_pick_rule();
    test_deepest_prefix_snap_rule();
    test_restore_point_saved_decision();
    test_push_evict_while_writing();
    test_elastic_kv_reservation_covers_drafter();
    test_hip_alloc_step();
    test_elastic_kv_reservation_per_conversation();
    test_numa_helpers();
    test_direct_reader();
    test_os_layer();
    test_slot_restore_fake_file();
    if (g_fail != 0) {
        std::fprintf(stderr, "ling_unit_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ALL ling_unit_test PASSED\n");
    return 0;
}
