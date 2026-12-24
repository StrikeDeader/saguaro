// The turn save's hash cost (PLAN-session-hash-cost): a fixture conversation of production-like shape - a long
// token list, a running state and a message-start checkpoint beside it, K/V that grows with the tokens - saved
// whole once and then turn by turn the way the engine saves a conversation that stays where it is:
//   - an append turn (the keep mask at the last capture: only the new cells are captured),
//   - a re-read turn (the conversation resumed from a checkpoint kReread tokens behind the last capture: the
//     mask stops there, so the cells between the resume point and the last capture are recaptured - the same
//     tokens read again, the same bytes the file already holds - and the new cells come after them),
//   - a turn that changes nothing.
// Each save is timed and its accounting (written / reused / hashed / compared-with-the-file MiB, mirroring the
// engine's turn-save line) printed, and the file is read back byte-identical after every save.  The accounting
// pins PLAN-session-hash-cost's fix: a chunk the file already holds at the same key and chunk length is
// compared against the file's bytes instead of hashed - equal, it keeps the file's hash and stays where it is -
// so a re-read turn hashes only what is new or moved (not the recaptured cells the file holds) and an unchanged
// turn hashes nothing.  CPU only.
#include "saguaro_qfn/core/session_log.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <unistd.h>

using namespace strata::core;
namespace fs = std::filesystem;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

// The fixture's shape: 65536 tokens to start, 2048 a turn, the re-read region 32768 tokens behind, 6 KiB of
// K/V a token (k 4 KiB, v 2 KiB), a 16 MiB running state, 256 KiB chunks (the engine's default chunk size).
// Scaled down from the production geometry (a ~287K-token conversation, ~118 MB of state, ~13 KB of K/V a
// token); the per-turn accounting scales with it.
constexpr size_t kTok = 65536;
constexpr size_t kGrow = 2048;
constexpr size_t kReread = 32768;
constexpr size_t kPerK = 4096, kPerV = 2048;
constexpr size_t kState = 16u << 20;
constexpr size_t kMaxTok = kTok + 3 * kGrow;
constexpr uint64_t kChunk = 256u << 10;

uint8_t byte_at(size_t i, uint8_t seed) { return uint8_t((i * 2654435761u >> 9) + seed * 37u); }
std::vector<uint8_t> state(size_t n, uint8_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = byte_at(i, seed);
    return v;
}

bool same_state(const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
    return a.ids == b.ids && a.imgs == b.imgs && a.gdn == b.gdn && a.ple == b.ple && a.tails == b.tails &&
           a.dead == b.dead && a.block_pos == b.block_pos && a.used == b.used;
}
}  // namespace

int main() {
#ifdef _WIN32
    _putenv_s("SAGUARO_CKPT_SPREAD", "0");
#else
    setenv("SAGUARO_CKPT_SPREAD", "0", 1);
#endif
    if (!session_log_supported()) {
        std::printf("session_log_hash_test: not built here\n");
        return 0;
    }
    const fs::path dir =
        fs::temp_directory_path() / ("saguaro-sessionlog-hash-test-" + std::to_string((long) ::getpid()));
    fs::remove_all(dir);
    fs::create_directories(dir);
    const std::string path = (dir / "conv.sessionlog").string();
    const SessionFileIdentity id{0x4841, 0x5348};
    SessionLogOptions lo;
    lo.chunk_bytes = kChunk;
    lo.garbage_min = 1ull << 30;   // (the fixture's turns must not compact: the accounting is per turn)
    SessionWriteOptions wo;
    wo.deepest_checkpoint_only = true;

    // the conversation as it stands: the K/V of every token in two positional buffers (the re-read region's
    // cells are never rewritten - the bytes the file holds are the bytes a deterministic re-read produces),
    // the ids, the running state and the message-start checkpoint.
    std::vector<uint8_t> k(kMaxTok * kPerK), v(kMaxTok * kPerV);
    std::vector<int32_t> ids(kMaxTok);
    for (size_t i = 0; i < kMaxTok; ++i) ids[i] = int32_t(1000 + i);
    const std::vector<uint8_t> ple = state(170, 2), tails = state(5000, 3), dead = state(64, 4),
                                block_pos = state(64, 5);
    size_t n = 0;
    auto fill = [&](std::vector<uint8_t>& b, size_t per, size_t from, size_t to, uint8_t seed) {
        for (size_t at = from * per; at < to * per; ++at) b[at] = byte_at(at, seed);
    };
    auto live_of = [&](size_t tokens, uint8_t seed) {
        ConversationCheckpoint c;
        c.ids.assign(ids.begin(), ids.begin() + tokens);
        c.imgs = {{3, 0xabcdef}};
        c.gdn = state(kState, seed);
        c.ple = ple;
        c.tails = tails;
        c.dead = dead;
        c.block_pos = block_pos;
        return c;
    };
    auto ck_of = [&](size_t tokens, uint8_t seed) {
        ConversationCheckpoint c;
        c.ids.assign(ids.begin(), ids.begin() + tokens);
        c.gdn = state(kState, seed);
        return c;
    };
    auto sources = [&]() {
        std::vector<SessionKvSource> out(1);
        SessionKvSource& s = out[0];
        s.format = 2;
        s.cells = int64_t(n);
        s.heads = 1;
        s.head_dim = 8;
        s.page_size = 4;
        s.sizes = {n * kPerK, n * kPerV, 0, 0, 0};
        s.read = [&k, &v](size_t part, size_t at, void* dst, size_t c) {
            if (part > 1) return false;
            const std::vector<uint8_t>& b = part == 0 ? k : v;
            if (at + c > b.size()) return false;
            std::memcpy(dst, b.data() + at, c);
            return true;
        };
        return out;
    };
    // a turn's capture: the state at `tokens` (the running state's seed), the keep mask at `keep` tokens,
    // the message-start checkpoint `ck`
    auto capture = [&](size_t tokens, size_t keep, uint8_t seed, const ConversationCheckpoint& ck) {
        SavedConversation m;
        for (size_t i = 0; i < m.geometry.size(); ++i) m.geometry[i] = int64_t(7 + i);
        m.layer_hi = 48;
        m.cvec = false;
        m.live = live_of(tokens, seed);
        m.checkpoints = {ck};
        const std::vector<std::vector<std::array<uint64_t, 5>>>
            keepm{{{keep * kPerK, keep * kPerV, 0, 0, 0}}};
        SessionLogTurn t;
        t.chunk_bytes = kChunk;
        std::string e;
        check(session_log_capture(t, std::move(m), sources(), {}, &keepm, false, e), "the turn is captured");
        return t;
    };

    SessionLogStats st;
    uint64_t base = 0;
    auto line = [&](const char* what, size_t tokens, double ms) {
        std::printf("  %-10s %6zu tokens, %6llu MiB written, %6llu MiB already in its file, %6llu MiB hashed, "
                    "%6llu MiB compared with its file, %.0f ms\n",
                    what, tokens, (unsigned long long) (st.written_bytes >> 20),
                    (unsigned long long) (st.reused_bytes >> 20), (unsigned long long) (st.hashed_bytes >> 20),
                    (unsigned long long) (st.compared_bytes >> 20), ms);
    };
    auto save_turn = [&](const SessionLogTurn& turn, const char* what, size_t tokens) {
        const auto t0 = std::chrono::steady_clock::now();
        std::string e;
        SessionStatus ss;
        const bool ok = session_log_save_turn(path, turn, base, id, st, e, wo, &ss, lo);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!ok) { std::fprintf(stderr, "FAIL: %s: %s\n", what, e.c_str()); std::exit(1); }
        line(what, tokens, ms);
        base = st.commit;
    };
    auto reads_as = [&](const ConversationCheckpoint& want_live, const ConversationCheckpoint& want_ck,
                        size_t tokens, const char* what) {
        SavedConversation got;
        std::string e;
        size_t bytes = 0;
        if (!session_log_read(path, id, got, bytes, e, {}, nullptr, lo)) {
            std::fprintf(stderr, "FAIL: %s: the file does not read: %s\n", what, e.c_str());
            std::exit(1);
        }
        check(same_state(want_live, got.live) && got.checkpoints.size() == 1 &&
                  same_state(want_ck, got.checkpoints[0]) && got.kv.size() == 1 &&
                  got.kv[0].cells == int64_t(tokens) && got.kv[0].k.size() == tokens * kPerK &&
                  got.kv[0].v.size() == tokens * kPerV,
              what);
        bool same_kv = true;
        got.kv[0].k.visit(0, tokens * kPerK,
                          [&](const uint8_t* p, size_t c, size_t at) {
                              if (std::memcmp(p, k.data() + at, c) != 0) same_kv = false;
                              return true;
                          });
        got.kv[0].v.visit(0, tokens * kPerV,
                          [&](const uint8_t* p, size_t c, size_t at) {
                              if (std::memcmp(p, v.data() + at, c) != 0) same_kv = false;
                              return true;
                          });
        if (!same_kv) {
            std::fprintf(stderr, "FAIL: %s: the K/V differs from the conversation's\n", what);
            std::exit(1);
        }
    };

    std::printf("session_log_hash_test: %zu tokens, %zu a turn, the re-read region %zu tokens behind, "
                "%zu KiB of K/V a token, %zu MiB of state, %llu KiB chunks\n",
                kTok, kGrow, kReread, (kPerK + kPerV) / 1024, kState >> 20, (unsigned long long) (kChunk >> 10));

    // turn 1: the whole conversation, saved whole (the file is born)
    {
        n = kTok;
        fill(k, kPerK, 0, n, 1);
        fill(v, kPerV, 0, n, 1);
        const ConversationCheckpoint ck = ck_of(kTok - 2, 11);
        SavedConversation m;
        for (size_t i = 0; i < m.geometry.size(); ++i) m.geometry[i] = int64_t(7 + i);
        m.layer_hi = 48;
        m.cvec = false;
        m.live = live_of(n, 1);
        m.checkpoints = {ck};
        ConversationKv& kv = m.kv.emplace_back();
        kv.format = 2;
        kv.cells = int64_t(n);
        kv.heads = 1;
        kv.head_dim = 8;
        kv.page_size = 4;
        kv.k.resize(n * kPerK);
        kv.v.resize(n * kPerV);
        kv.k.visit(0, n * kPerK, [&](uint8_t* p, size_t c, size_t at) {
            std::memcpy(p, k.data() + at, c);
            return true;
        });
        kv.v.visit(0, n * kPerV, [&](uint8_t* p, size_t c, size_t at) {
            std::memcpy(p, v.data() + at, c);
            return true;
        });
        const auto t0 = std::chrono::steady_clock::now();
        std::string e;
        SessionStatus ss;
        check(session_log_save(path, m, id, st, e, wo, &ss, lo), "the whole save lands");
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        line("whole", n, ms);
        base = st.commit;
        check(!st.appended && !st.compacted, "the file is written whole");
        reads_as(m.live, ck, n, "the whole save reads back");
    }

    // turn 2: an append - the keep mask at the last capture, only the new cells are captured
    {
        const size_t t2 = kTok + kGrow;
        fill(k, kPerK, kTok, t2, 2);
        fill(v, kPerV, kTok, t2, 2);
        n = t2;
        const ConversationCheckpoint ck = ck_of(t2, 1);   // (the message start IS the previous turn's end state)
        const auto turn = capture(t2, kTok, 2, ck);
        check(turn.delta(), "the append is a delta");
        save_turn(turn, "append", t2);
        check(st.appended && !st.compacted, "the append extends its file");
        check(st.reused_bytes >= kTok * (kPerK + kPerV), "the cells under the keep mask stay in the file");
        check(st.compared_bytes >= kChunk, "the append compares the ids chunk the file already holds");
        reads_as(live_of(t2, 2), ck, t2, "the append reads back");
    }

    // turn 3: a re-read - resumed from a checkpoint kReread tokens behind the last capture, so the cells
    // between the resume point and the last capture are recaptured (the same bytes the file holds) and the
    // new cells come after them
    {
        const size_t t3 = kTok + 2 * kGrow;
        fill(k, kPerK, t3 - kGrow, t3, 3);
        fill(v, kPerV, t3 - kGrow, t3, 3);
        n = t3;
        const ConversationCheckpoint ck = ck_of(t3 - kGrow, 2);
        const auto turn = capture(t3, t3 - kGrow - kReread, 3, ck);
        check(turn.delta(), "the re-read is a delta");
        save_turn(turn, "reread", t3);
        check(st.appended && !st.compacted, "the re-read extends its file");
        check(st.compared_bytes >= kReread * (kPerK + kPerV),
              "the re-read region is compared against the file, not hashed again");
        check(st.hashed_bytes <= st.written_bytes + (8u << 20),
              "a re-read turn hashes only what is new or moved, not what the file already holds");
        reads_as(live_of(t3, 3), ck, t3, "the re-read reads back");
    }

    // turn 4: a turn that changes nothing - the same state captured again
    {
        const size_t t3 = kTok + 2 * kGrow;
        const ConversationCheckpoint ck = ck_of(t3 - kGrow, 2);
        const auto turn = capture(t3, t3, 3, ck);
        save_turn(turn, "same", t3);
        check(st.appended && !st.compacted, "the unchanged turn extends its file");
        check(st.hashed_bytes == 0, "an unchanged turn hashes nothing: every chunk it captures the file already holds");
        check(st.written_bytes < (1u << 20), "an unchanged turn writes only its commit record");
        reads_as(live_of(t3, 3), ck, t3, "the unchanged turn reads back");
    }

    fs::remove_all(dir);
    std::printf("session_log_hash_test: %d checks passed\n", checks);
    return 0;
}