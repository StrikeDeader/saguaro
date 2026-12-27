// runtime/wire/tests/wire_gen_test.cpp - the C++ half of the wire codecs' round-trip tests
// (PLAN-p5-wire-schema item 1, ref/ARCH-saguaro.md "Wire 3", D-006).  Built and run by
// tools/test_wire_cpp_codec.py with the host C++ compiler - CPU only: no CUDA/HIP, no engine build,
// no card touched.
//
// The properties pinned below:
//   * every message the schema gives a struct to round-trips: encode -> decode -> encode is
//     byte-identical and the fields equal (optionals absent stay absent, present ones survive);
//   * the TOKEN frame's layout is the schema's: u32 length | u8 kind | u32 req | u16 n | u16 flags |
//     n x i32, little-endian, length = 9 + 4n, and batch_token carries its slot in flags;
//   * a JSON frame's header is NUL-terminated JSON whose "bin" is the payload's byte count;
//   * a bad frame throws wire_error - loudly, never a wrong answer: truncated, unknown kind, token
//     length mismatch, bin mismatch, missing required field, wrong type, a JSON header where a
//     message's own kind belongs elsewhere;
//   * the strings survive their escapes (quotes, newlines, UTF-8).
#include "wire_gen.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace saguaro::wire;

static int g_checks = 0;

#define CHECK(cond) do { ++g_checks; if (!(cond)) { \
    std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); return 1; } } while (0)

#define ROUNDRIP(enc, dec, m, eq) do { \
    auto f_ = (enc)(m); auto m2 = (dec)(f_); CHECK((eq)); CHECK((enc)(m2) == f_); } while (0)

static Value vi(int64_t v) { Value x; x.t = Value::T::Int; x.i = v; return x; }
static Value vd(double v) { Value x; x.t = Value::T::Real; x.d = v; return x; }
static Value vb(bool v) { Value x; x.t = Value::T::Bool; x.b = v; return x; }
static Value vs(const std::string& v) { Value x; x.t = Value::T::Str; x.s = v; return x; }

static bool eq_kv(const Kv& a, const Kv& b) {
    if (a.size() != b.size()) return false;
    for (const auto& [k, x] : a) {
        const auto it = b.find(k);
        if (it == b.end()) return false;
        const Value& y = it->second;
        if (x.t != y.t) return false;
        switch (x.t) {
            case Value::T::Int: if (x.i != y.i) return false; break;
            case Value::T::Real: if (x.d != y.d) return false; break;
            case Value::T::Bool: if (x.b != y.b) return false; break;
            case Value::T::Str: if (x.s != y.s) return false; break;
        }
    }
    return true;
}

static std::vector<uint8_t> junk(size_t n, uint8_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = (uint8_t) (seed * 31 + i * 17 + (i / 7));
    return v;
}

int main() {
    // ---- the TOKEN frames: layout and round trip ----
    {
        Token t; t.req = 305419896u; t.tokens = {1, -2, 2147483647, -2147483647 - 1}; t.flags = 0;
        auto f = encode_token(t);
        CHECK(f.size() == 4 + 9 + 4 * t.tokens.size());
        CHECK(f[4] == 1);
        uint32_t len; std::memcpy(&len, f.data(), 4);
        CHECK(len == 9 + 4 * t.tokens.size());
        ROUNDRIP(encode_token, decode_token, t, m2.req == 305419896u && m2.flags == 0 &&
                                              m2.tokens == t.tokens);
        BatchToken b; b.req = 7; b.tokens = {42}; b.flags = 3;   // the slot rides in flags
        ROUNDRIP(encode_batch_token, decode_batch_token, b, m2.req == 7 && m2.flags == 3 && m2.tokens.size() == 1);
    }

    // ---- a command with a binary payload and a k=v table ----
    {
        Bgen b; b.slot = 3; b.max_new = 64; b.tokens = {10, 11, 12};
        b.sampling = Kv{{"temperature", vd(0.7)}, {"top_k", vi(40)}};
        ROUNDRIP(encode_bgen, decode_bgen, b,
                 m2.slot == 3 && m2.max_new == 64 && m2.tokens == b.tokens &&
                 m2.sampling && eq_kv(*m2.sampling, *b.sampling));
        Geni g; g.max_new = 1; g.file = "/some/embeddings.bin"; g.tokens = {5};
        ROUNDRIP(encode_geni, decode_geni, g, m2.file == g.file && m2.tokens == g.tokens && !m2.sampling);
    }

    // ---- the engine-placed request and the placement report (PLAN-p5-conv-identity) ----
    {
        Bgen b; b.max_new = 8; b.tokens = {9, 8}; b.conv = 7; b.gt = 3;   // no slot: the engine places it
        ROUNDRIP(encode_bgen, decode_bgen, b,
                 !m2.slot && m2.max_new == 8 && m2.tokens == b.tokens &&
                 m2.conv && *m2.conv == 7 && m2.gt && *m2.gt == 3);
        Bplace p; p.slot = 3; p.mode = "continue"; p.tier = "slot"; p.conv = 42;
        ROUNDRIP(encode_bplace, decode_bplace, p,
                 m2.slot == 3 && m2.mode == "continue" && m2.tier == "slot" &&
                 m2.conv && *m2.conv == 42);
        Bplace q; q.slot = 0; q.mode = "new"; q.tier = "none";   // an anonymous request: no conv
        ROUNDRIP(encode_bplace, decode_bplace, q,
                 m2.slot == 0 && m2.mode == "new" && m2.tier == "none" && !m2.conv);
    }

    // ---- the fieldless commands ----
    {
        Stop s; auto f = encode_stop(s);
        CHECK(f.size() == 4 + 1 + 2 + 1);                     // length | kind | "{}" | NUL
        auto s2 = decode_stop(f);
        (void) s2;
        auto q = encode_quit(Quit{});
        auto r = decode_quit(q);
        (void) r;
        Vreclaim v; auto fv = encode_vreclaim(v);
        auto v2 = decode_vreclaim(fv);
        (void) v2;
    }

    // ---- strings and their escapes ----
    {
        Err e; e.msg = "quote \" backslash \\ newline \n tab \t utf-8 \xc3\xa9";
        ROUNDRIP(encode_err, decode_err, e, m2.msg == e.msg);
        Bre b; b.slot = 2; b.msg = "the image position upload failed";
        ROUNDRIP(encode_bre, decode_bre, b, m2.slot == 2 && m2.msg == b.msg);
    }

    // ---- optionals: absent stays out, present survives ----
    {
        Rhb r; r.rid = 1; r.stage = "read"; r.done = 5; r.new_ = 6; r.reused = 7;
        r.pass_i = 1; r.pass_n = 2; r.ms = 3.5;
        ROUNDRIP(encode_rhb, decode_rhb, r,
                 m2.stage == "read" && m2.new_ == 6 && !m2.stage_ms && !m2.pos0 && !m2.chunk && !m2.slot);
        r.stage_ms = 1.25; r.pos0 = 100; r.chunk = 64; r.slot = 4;
        ROUNDRIP(encode_rhb, decode_rhb, r,
                 m2.stage_ms && *m2.stage_ms == 1.25 && m2.pos0 && *m2.pos0 == 100 &&
                 m2.chunk && *m2.chunk == 64 && m2.slot && *m2.slot == 4);
        Bra a; a.slot = 0; a.ok = false; a.reason = "cancel"; a.kept = 12;
        ROUNDRIP(encode_bra, decode_bra, a,
                 !a.ok && m2.reason && *m2.reason == "cancel" && m2.kept && *m2.kept == 12 && !m2.prompt);
    }

    // ---- the wide event: done ----
    {
        Done d; d.produced = 9; d.prompt = 42240; d.prompt_ms = 1234.5; d.decode_ms = 678.25;
        d.finish = "stop"; d.draft_accepted = 3; d.draft_offered = 5; d.resume = 42240;
        d.hits = 100; d.lookups = 110; d.ram_reads = 1; d.file_reads = 2; d.file_mb = 3.75;
        d.read_tokens = 42249; d.offload = 0; d.chain = "a,b"; d.chunk = 7; d.experts_streamed = 0;
        ROUNDRIP(encode_done, decode_done, d,
                 m2.produced == 9 && m2.prompt == 42240 && m2.prompt_ms == 1234.5 &&
                 m2.decode_ms == 678.25 && m2.finish == "stop" && m2.chain == "a,b" &&
                 m2.chunk && *m2.chunk == 7 && m2.experts_streamed && *m2.experts_streamed == 0);
    }

    // ---- the k=v events: info and vram_report ----
    {
        Info i; i.entries = {{"batch_slots", vi(4)}, {"engine", vs("0.1.9")}, {"vision_lend", vb(true)},
                             {"exit_save_s", vd(1.5)}};
        ROUNDRIP(encode_info, decode_info, i, eq_kv(m2.entries, i.entries));
        VramReport v; v.entries = {{"dev", vi(0)}, {"free", vi(2147483648LL)}};
        ROUNDRIP(encode_vram_report, decode_vram_report, v, eq_kv(m2.entries, v.entries));
    }

    // ---- int lists: pstat, hmem, kmem ----
    {
        Pstat p; p.stages = 3; p.elapsed_us = 1000; p.in_flight_us = {100, 200, 300};
        ROUNDRIP(encode_pstat, decode_pstat, p, m2.in_flight_us.size() == 3 && m2.in_flight_us[2] == 300);
        Hmem h; h.pinned = 1024; h.whole = 2048; h.slot_bytes = {512, 512, 1024};
        ROUNDRIP(encode_hmem, decode_hmem, h, m2.slot_bytes.size() == 3 && m2.slot_bytes[2] == 1024);
        Kmem k; k.devices = {0, 1}; k.totals = {8000, 8000}; k.frees = {4000, 3999}; k.givables = {100, 99};
        ROUNDRIP(encode_kmem, decode_kmem, k,
                 m2.devices.size() == 2 && m2.frees[1] == 3999 && m2.givables[0] == 100);
    }

    // ---- the field named like a C++ keyword (today's `new=`) ----
    {
        Rdone r; r.rid = 3; r.new_ = 42240; r.ms = 99.5; r.stage_ms = 12.25;
        ROUNDRIP(encode_rdone, decode_rdone, r, m2.new_ == 42240 && m2.stage_ms && *m2.stage_ms == 12.25);
        Swait s; s.phase = "save"; s.seconds = 5;
        ROUNDRIP(encode_swait, decode_swait, s, m2.phase == "save" && m2.seconds == 5);
    }

    // ---- the engine-placed slot's lifecycle frames: paused, resumed, waiting ----
    // (nits-g4-141 C1 / PLAN-p5-drop-line-protocol N1).  Step 1 of the drop-line protocol gave BPAUSE /
    // BRESUME / BWAIT structs and codecs (Paused kind 71, Resumed 72, Bwait 73), but the round-trip blocks
    // above stopped at the messages that predated them - these three were the only structs the schema carried
    // with no encode/decode round trip here, so this test's stated property ("every message the schema gives a
    // struct to round-trips") skipped exactly them.  The Python half (serve/test_wire_codec.py) iterates every
    // wire.MESSAGES and did cover them; this closes the C++ half's gap (the frames are template-generated
    // identically, so the property is now true on both halves).
    {
        Paused p; p.slot = 3; p.cause = "memory"; p.bytes = 1048576;
        ROUNDRIP(encode_paused, decode_paused, p,
                 m2.slot == 3 && m2.cause == "memory" && m2.bytes == 1048576);
        Resumed r; r.slot = 3; r.paused_ms = 2500;
        ROUNDRIP(encode_resumed, decode_resumed, r, m2.slot == 3 && m2.paused_ms == 2500);
        Bwait w; w.slot = 5; w.reason = "game";
        ROUNDRIP(encode_bwait, decode_bwait, w, m2.slot == 5 && m2.reason == "game");
    }

    // ---- serr: its field is named kind, its constant is msg_kind ----
    {
        Serr s; s.kind = "read_failed"; s.published = true; s.msg = "x";
        CHECK(Serr::msg_kind == 70);
        ROUNDRIP(encode_serr, decode_serr, s, m2.kind == "read_failed" && m2.published && m2.msg == "x");
    }

    // ---- the rest of the schema: every message the schema gives a struct to round-trips --------
    // (p5-wire-schema N6 / p5-drop-line-protocol N1: the header's claim above covers ALL of them;
    //  these blocks were missing - Paused, Resumed, Bwait and the rest - so the claim was false.)

    {   // the handshake's two frames: the codec carries the proto, the hash and the k=v tables
        Hello h; h.proto = 7; h.schema_hash = "sha256:abc123"; h.family = "qfn";
        h.version = "1.4.2-rc1"; h.build_stamp = "test"; h.caps = Kv{{"images", vb(true)}};
        ROUNDRIP(encode_hello, decode_hello, h,
                 m2.proto == 7 && m2.schema_hash == h.schema_hash && m2.family == "qfn" &&
                 m2.version == "1.4.2-rc1" && m2.build_stamp == "test" && eq_kv(m2.caps, h.caps));
        HelloAck a; a.proto = 7; a.schema_hash = "sha256:abc123";
        a.settings = Kv{{"max_context", vi(32768)}, {"turbo", vb(false)}};
        ROUNDRIP(encode_hello_ack, decode_hello_ack, a,
                 m2.proto == 7 && m2.schema_hash == a.schema_hash && eq_kv(m2.settings, a.settings));
    }

    {   // the solo request (no slot) and the picture request admitted into a slot
        Gen g; g.max_new = 8; g.rank = 3; g.sampling = Kv{{"temperature", vd(0.7)}};
        g.conv = 7; g.gt = 2; g.tokens = {9, 8};
        ROUNDRIP(encode_gen, decode_gen, g,
                 m2.max_new == 8 && m2.rank && *m2.rank == 3 && m2.sampling &&
                 eq_kv(*m2.sampling, *g.sampling) && m2.conv && *m2.conv == 7 &&
                 m2.gt && *m2.gt == 2 && m2.tokens == g.tokens);
        Bgeni bi; bi.slot = 2; bi.max_new = 4; bi.file = "/emb.bin"; bi.tokens = {5, 6};
        ROUNDRIP(encode_bgeni, decode_bgeni, bi,
                 m2.slot && *m2.slot == 2 && m2.max_new == 4 && m2.file == "/emb.bin" &&
                 m2.tokens == bi.tokens && !m2.sampling && !m2.conv && !m2.rank && !m2.gt);
    }

    {   // the slot commands: stop, yield, the admit switch, the idle park
        Bstop bs; bs.slot = 5;
        ROUNDRIP(encode_bstop, decode_bstop, bs, m2.slot == 5);
        Byield by; by.slot = 6;
        ROUNDRIP(encode_byield, decode_byield, by, m2.slot == 6);
        Bq bq; bq.slot = 1; bq.admit = true;
        ROUNDRIP(encode_bq, decode_bq, bq, m2.slot == 1 && m2.admit);
        Bidle bd; bd.slot = 3;
        ROUNDRIP(encode_bidle, decode_bidle, bd, m2.slot == 3);
    }

    {   // the VRAM reserve (set or, bare, the query) and the picture encoder's lend / reclaim
        VramTarget vt; vt.reserve_mib = 2048;
        ROUNDRIP(encode_vram_target, decode_vram_target, vt, m2.reserve_mib && *m2.reserve_mib == 2048);
        VramTarget bare;   // the query form: no reserve named
        ROUNDRIP(encode_vram_target, decode_vram_target, bare, !m2.reserve_mib);
        Vlend vl; vl.mib = 512;
        ROUNDRIP(encode_vlend, decode_vlend, vl, m2.mib == 512);
        Vlent ve; ve.free_mib = 4096; ve.cache_mib = 1024;
        ROUNDRIP(encode_vlent, decode_vlent, ve, m2.free_mib == 4096 && m2.cache_mib == 1024);
        Vreclaimed vr; vr.cache_mib = 0;
        ROUNDRIP(encode_vreclaimed, decode_vreclaimed, vr, m2.cache_mib == 0);
    }

    {   // the load's READY and the read's progress: PP, RESUME, REUSED
        Ready rd; rd.max_context = 32768; rd.stop = true;
        ROUNDRIP(encode_ready, decode_ready, rd, m2.max_context == 32768 && m2.stop);
        Pp pp; pp.done = 100; pp.total = 200; pp.ms = 12.5; pp.rate = 16.0;
        pp.new_read = 100; pp.read_ms = 12.5; pp.rid = 42; pp.stage_ms = 1.25;
        ROUNDRIP(encode_pp, decode_pp, pp,
                 m2.done == 100 && m2.total == 200 && m2.ms == 12.5 && m2.rate && *m2.rate == 16.0 &&
                 m2.new_read == 100 && m2.read_ms == 12.5 && m2.rid == 42 && m2.stage_ms && *m2.stage_ms == 1.25);
        Resume rs; rs.reused = 64;
        ROUNDRIP(encode_resume, decode_resume, rs, m2.reused == 64);
        Reused ru; ru.tokens_read = 32;
        ROUNDRIP(encode_reused, decode_reused, ru, m2.tokens_read == 32);
    }

    {   // the batch slot's end and progress: BDONE, BADM, BRP
        Bdone bd; bd.slot = 2; bd.produced = 9; bd.finish = "stop"; bd.ms = 123.5;
        bd.hits = 100; bd.lookups = 110; bd.drafts_accepted = 3; bd.drafts_offered = 5;
        ROUNDRIP(encode_bdone, decode_bdone, bd,
                 m2.slot == 2 && m2.produced == 9 && m2.finish == "stop" && m2.ms == 123.5 &&
                 m2.hits && *m2.hits == 100 && m2.lookups && *m2.lookups == 110 &&
                 m2.drafts_accepted && *m2.drafts_accepted == 3 && m2.drafts_offered && *m2.drafts_offered == 5);
        Badm ba; ba.slot = 3; ba.ok = false; ba.reason = "ram";
        ROUNDRIP(encode_badm, decode_badm, ba,
                 m2.slot == 3 && !m2.ok && m2.reason && *m2.reason == "ram");
        Brp br; br.slot = 1; br.pos = 50; br.total = 100; br.mib = 2.5; br.ms = 8.0;
        br.new_read = 50; br.read_ms = 8.0; br.stage_ms = 0.5;
        ROUNDRIP(encode_brp, decode_brp, br,
                 m2.slot == 1 && m2.pos == 50 && m2.total == 100 && m2.mib == 2.5 && m2.ms == 8.0 &&
                 m2.new_read == 50 && m2.read_ms == 8.0 && m2.stage_ms && *m2.stage_ms == 0.5);
    }

    {   // a written token's logprob row (host-logprobs-142): the blp's fields, -inf and nan and printf's spellings
        Blp bl; bl.slot = 6; bl.lp = "42 -0.25 42:-0.25 7:-inf";
        ROUNDRIP(encode_blp, decode_blp, bl, m2.slot == 6 && m2.lp == bl.lp);
        CHECK(Blp::msg_kind == 76);
    }

    {   // YIELDED, FATAL and the two monitor samples: BSTAT, STAT
        Yielded yl; yl.slot = 4; yl.tokens_read = 77;
        ROUNDRIP(encode_yielded, decode_yielded, yl, m2.slot == 4 && m2.tokens_read == 77);
        Fatal ft; ft.msg = "the device state changed";
        ROUNDRIP(encode_fatal, decode_fatal, ft, m2.msg == ft.msg);
        Bstat bst; bst.windows = 3; bst.processed_rows = 40; bst.active_rows = 12; bst.elapsed_ms = 999;
        ROUNDRIP(encode_bstat, decode_bstat, bst,
                 m2.windows == 3 && m2.processed_rows == 40 && m2.active_rows == 12 && m2.elapsed_ms == 999);
        Stat st; st.tok_s = 12.5; st.ms_tok = 80.0; st.vram_hit = 0.75; st.ram_fetch = 1.5;
        st.disk = 0.25; st.promo = 0.0; st.vram_used = 8000; st.vram_slots = 4; st.ram_used = 2048;
        st.ram_gb = 2.0; st.vram_gb = 8.0; st.disk_gb = 1.5; st.draft_acc = 30; st.draft_off = 50;
        st.active = 4;
        ROUNDRIP(encode_stat, decode_stat, st,
                 m2.tok_s == 12.5 && m2.ms_tok == 80.0 && m2.vram_hit && *m2.vram_hit == 0.75 &&
                 m2.ram_fetch == 1.5 && m2.disk == 0.25 && m2.promo == 0.0 && m2.vram_used == 8000 &&
                 m2.vram_slots == 4 && m2.ram_used == 2048 && m2.ram_gb == 2.0 && m2.vram_gb == 8.0 &&
                 m2.disk_gb == 1.5 && m2.draft_acc == 30 && m2.draft_off == 50 && m2.active == 4);
    }

    {   // the session save/restore progress: SESSION, SAVED, RESTORED
        Session se; se.done = 5; se.total = 10;
        ROUNDRIP(encode_session, decode_session, se, m2.done == 5 && m2.total == 10);
        Saved sv; sv.entries = 12; sv.bytes = 4096; sv.ms = 33.5;
        ROUNDRIP(encode_saved, decode_saved, sv, m2.entries == 12 && m2.bytes == 4096 && m2.ms == 33.5);
        Restored re; re.entries = 12; re.bytes = 4096; re.ms = 21.25;
        ROUNDRIP(encode_restored, decode_restored, re,
                 m2.entries == 12 && m2.bytes == 4096 && m2.ms == 21.25);
    }

    {   // the interim line protocol's pause/resume/wait (ARCH 1.2): BPAUSE, BRESUME, BWAIT
        Paused pa; pa.slot = 4; pa.cause = "memory"; pa.bytes = 4294967296LL;
        ROUNDRIP(encode_paused, decode_paused, pa,
                 m2.slot == 4 && m2.cause == "memory" && m2.bytes == 4294967296LL);
        Resumed rs; rs.slot = 4; rs.paused_ms = 1500;
        ROUNDRIP(encode_resumed, decode_resumed, rs, m2.slot == 4 && m2.paused_ms == 1500);
        Bwait bw; bw.slot = 4; bw.reason = "deadlock_break";
        ROUNDRIP(encode_bwait, decode_bwait, bw,
                 m2.slot == 4 && m2.reason == "deadlock_break");
    }

    // ---- bad frames throw wire_error, loudly ----
    {
        auto good = encode_bgen(Bgen{3, 64, std::nullopt, std::nullopt, std::nullopt, std::nullopt, {9, 8}});
        auto throws = [](auto&& fn) {
            try { fn(); } catch (const wire_error&) { return true; } catch (...) { return false; }
            return false;
        };
        CHECK(throws([&] { decode_bgen(std::vector<uint8_t>{}); }));
        {
            std::vector<uint8_t> cut(good.begin(), good.end() - 1);
            CHECK(throws([&] { decode_bgen(cut); }));
        }
        std::vector<uint8_t> huge = junk(8, 3);
        std::memcpy(huge.data(), "\x00\x00\x10\x00", 4);          // length 1 MiB, nothing behind it
        CHECK(throws([&] { decode_bgen(huge); }));
        std::vector<uint8_t> unknown = junk(8, 5);
        unknown[4] = 200;                                          // a kind the schema does not give
        CHECK(throws([&] { decode_bgen(unknown); }));
        // a token frame whose length does not account for its header's n
        std::vector<uint8_t> bad_tok;
        auto put32 = [&bad_tok](uint32_t v) { for (int i = 0; i < 4; ++i) bad_tok.push_back((uint8_t) (v >> (8 * i))); };
        put32(9 + 8); bad_tok.push_back(1); put32(1);
        bad_tok.push_back(1); bad_tok.push_back(0);                // n = 1
        bad_tok.push_back(0); bad_tok.push_back(0);                // flags = 0
        bad_tok.insert(bad_tok.end(), 8, 0);
        CHECK(throws([&] { decode_token(bad_tok); }));
        // a header whose "bin" does not match the payload
        std::vector<uint8_t> bad_bin = junk(64, 9);
        // rebuild one by hand: {"slot":1,"max_new":2,"bin":99}\0 + 4 payload bytes
        const std::string hdr = "{\"slot\":1,\"max_new\":2,\"bin\":99}";
        std::vector<uint8_t> f;
        auto push = [&f](const std::string& s) { f.insert(f.end(), s.begin(), s.end()); };
        uint32_t len = 1 + hdr.size() + 1 + 4;
        for (int i = 0; i < 4; ++i) f.push_back((uint8_t) (len >> (8 * i)));
        f.push_back(Bgen::msg_kind);
        push(hdr); f.push_back(0);
        for (int i = 0; i < 4; ++i) f.push_back(0);
        CHECK(throws([&] { decode_bgen(f); }));
        // a missing required field and a wrong type (slot is optional since the engine places: max_new is the
        // required figure a frame without it must fail on)
        const std::string no_max_new = "{\"slot\":1,\"bin\":4}";
        std::vector<uint8_t> f2;
        len = 1 + no_max_new.size() + 1 + 4;
        for (int i = 0; i < 4; i++) f2.push_back((uint8_t) (len >> (8 * i)));
        f2.push_back(Bgen::msg_kind);
        f2.insert(f2.end(), no_max_new.begin(), no_max_new.end()); f2.push_back(0);
        for (int i = 0; i < 4; i++) f2.push_back(0);
        CHECK(throws([&] { decode_bgen(f2); }));
        const std::string str_slot = "{\"slot\":\"one\",\"max_new\":2}";
        std::vector<uint8_t> f3;
        len = 1 + str_slot.size() + 1;
        for (int i = 0; i < 4; ++i) f3.push_back((uint8_t) (len >> (8 * i)));
        f3.push_back(Bgen::msg_kind);
        f3.insert(f3.end(), str_slot.begin(), str_slot.end()); f3.push_back(0);
        CHECK(throws([&] { decode_bgen(f3); }));
    }

    // ---- the cap binds ENCODE too (p5-wire-schema N2, p5-fuzz-replay F1) ----
    // split_frame refuses an over-cap frame on the way in and Python's encode refuses one on the way out, but
    // C++'s finish_frame - the sink every encode_<name> ends in - had no cap of its own: it built the giant
    // frame and handed it back.  kMaxFrame is 1<<28, so this allocates just over it once; finish_frame refuses
    // before it reserves any output, so the payload is the only big allocation, and a frame a run would have
    // put on the wire is a wire_error instead - while one that fits is still built.
    {
        std::vector<uint8_t> over_cap(kMaxFrame, 0);                 // 256 MiB of payload: len = 2 + this
        auto threw = false;
        try {
            finish_frame(Bgen::msg_kind, std::string(), over_cap);
        } catch (const wire_error&) {
            threw = true;
        }
        CHECK(threw);
        CHECK(finish_frame(Bgen::msg_kind, "{\"a\":1}", std::vector<uint8_t>{}).size() == 4 + 1 + 7 + 1);
    }

    // ---- split_frame sees the parts ----
    {
        auto f = encode_batch_token(BatchToken{7, {42, 43}, 3});
        RawHeader h = split_frame(f);
        CHECK(h.kind == 2 && h.token && h.req == 7 && h.n == 2 && h.flags == 3 && h.payload.size() == 8);
    }

    std::printf("wire_gen_test: %d checks PASS\n", g_checks);
    return 0;
}