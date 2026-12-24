// tests/mm3_state_gate_test.cpp - which loaded engine may save conversations, what it says when it may
// not, and the byte sizes the .bin and a park's image are sized by (mm3_state_gate.hpp) - no GPU.
//
// The rule's point (M2, the a2 audit's MiniMax gap): saving does NOT depend on the cache layout any
// more - the streamed layout takes its rows from the host copy, the resident one (no KV streaming, and
// every conversation under --parallel) from the VRAM caches - so neither `streamed` nor `seqs` is an
// argument here, and the byte sizes are one rule for both.  bl4: a loaded DSpark drafter stays in
// (its ring rows ride the file's trailing "dspark" section).  bl5: --tp stays in too - TpEngine carries
// state_save / state_load of its own, the members' head shards gathered into these same rows.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "mm3_state_gate.hpp"

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    using mm3::state_ok_rule;
    using mm3::state_refusal_note;
    using mm3::StateRows;
    using mm3::state_layer_bytes;
    using mm3::state_file_bytes;

    // the rule: the layouts are not asked - streamed and resident, solo and --parallel, all save; so is
    // a run with the drafter loaded (bl4: its ring rows ride the file's trailing section); and so is the
    // tensor-parallel path (bl5: TpEngine carries state_save / state_load of its own, the members'
    // head shards gathered into these same rows) - no engine refuses now
    CHECK(state_ok_rule());

    // the notes: no word where saves stand - no engine refuses now (bl5), so the note is empty
    CHECK(state_refusal_note().empty());

    // the sizes: one layer's rows are kcb + ksb + vcb + vsb + icb a position (a BF16 format has no
    // scales), the conversation n positions of it, the file every layer's - the streamed and the
    // resident cache write THESE bytes either way, so one layout's file restores on the other
    const StateRows i8{128 * 8, 4 * 8, 128 * 8, 4 * 8, 128 * 2};   // INT8 K and V, 8 heads, 128-wide keys
    CHECK(i8.per_pos() == 1024 + 32 + 1024 + 32 + 256);
    CHECK(state_layer_bytes(i8, 1000) == 1000 * i8.per_pos());
    CHECK(state_file_bytes(i8, 1000, 4) == 1000 * i8.per_pos() * 4);
    const StateRows bf{256 * 8, 0, 256 * 8, 0, 128 * 2};   // BF16: no scale arrays in the file
    CHECK(bf.per_pos() == 2048 + 2048 + 256);
    CHECK(state_layer_bytes(bf, 0) == 0);
    CHECK(state_file_bytes(bf, 1, 0) == 0);
    const StateRows fp4{64 * 8, 8 * 8, 128 * 8, 4 * 8, 128 * 2};   // FP4 K, INT8 V
    CHECK(fp4.per_pos() == 512 + 64 + 1024 + 32 + 256);

    // the walk: a layer's arrays in the file's order - K's codes, K's scales, V's codes, V's scales,
    // the index rows - each written for n positions, the inline path in position chunks, the park
    // worker in one fwrite of its staged image.  Whatever the chunk, the bytes walked are exactly the
    // image's and the file's, or a park would end with a file of the wrong size.
    const size_t ns[3] = {1, 1024, 262144};
    const StateRows fmts[3] = {i8, bf, fp4};
    for (const size_t n : ns)
        for (const StateRows& r : fmts)
            for (const size_t layers : {1u, 4u}) {
                const size_t rbs[5] = {r.kcb, r.ksb, r.vcb, r.vsb, r.icb};
                size_t walk = 0;
                for (size_t l = 0; l < layers; ++l)
                    for (const size_t rb : rbs)
                        for (size_t a = 0; a < n; a += 4096)
                            walk += std::min<size_t>(4096, n - a) * rb;
                CHECK(walk == state_file_bytes(r, n, layers));
            }

    // (bl5) the tensor-parallel head order: the .bin's full rows (every KV head, the members' shards back
    // to back in member order) and the members' shards of them - member m holds the global heads
    // [m*mkv, (m+1)*mkv).  A gather after a scatter is the identity, and head h's bytes land in member
    // h/mkv at local head h%mkv - the one rule mm3_tp.cu's save and load share, so a file written under
    // --tp restores on a layer-split start and the reverse.
    {
        using mm3::tp_gather_row;
        using mm3::tp_scatter_row;
        using mm3::tp_shard_at;
        using mm3::tp_shard_bytes;
        CHECK(tp_shard_bytes(4, 128) == 512);
        CHECK(tp_shard_at(3, 4, 128) == 3 * 512);
        for (int t : {1, 2, 4})
            for (int mkv : {1, 4})
                for (size_t cb : {8u, 128u, 256u}) {
                    const size_t rb = (size_t) t * mkv * cb;
                    std::vector<std::uint8_t> row(rb), back(rb);
                    std::vector<std::vector<std::uint8_t>> shards(
                        (size_t) t, std::vector<std::uint8_t>(tp_shard_bytes(mkv, cb)));
                    for (size_t i = 0; i < rb; ++i) row[i] = (std::uint8_t) (i * 31 + 7);
                    std::vector<std::uint8_t*> ptrs((size_t) t);
                    for (int m = 0; m < t; ++m) ptrs[m] = shards[m].data();
                    tp_scatter_row(ptrs.data(), row.data(), t, mkv, cb);
                    // head h's cb bytes at h*cb of the full row sit in member h/mkv at local head h%mkv
                    for (int h = 0; h < t * mkv; ++h)
                        for (size_t b = 0; b < cb; ++b)
                            CHECK(shards[h / mkv][(size_t) (h % mkv) * cb + b] == row[(size_t) h * cb + b]);
                    // and the gather puts the row back, whole: scatter then gather is the identity
                    for (int m = 0; m < t; ++m) ptrs[m] = shards[m].data();
                    tp_gather_row(back.data(), ptrs.data(), t, mkv, cb);
                    CHECK(back == row);
                }
    }

    // the trailing "dspark" section (bl4): the header round-trips through its 40 bytes, and the
    // section's size is the header plus every draft layer's K and V rows - a row is kv = n_kv * hd
    // BF16 values, rows in position order.  `rows` is what the save actually wrote (min(n, window)
    // in the ordinary case, less when the drafter's valid run is shorter), so the size follows the
    // header, not the window
    using mm3::DsparkSection;
    using mm3::kDsparkMagic;
    using mm3::kDsparkHeaderBytes;
    DsparkSection s{kDsparkMagic, 4096, 8 * 128, 3, 4096};
    std::uint8_t hb[kDsparkHeaderBytes];
    mm3::dspark_header_put(s, hb);
    DsparkSection r{};
    mm3::dspark_header_get(hb, r);
    CHECK(r.magic == s.magic && r.window == s.window && r.kv == s.kv && r.layers == s.layers && r.rows == s.rows);
    CHECK(mm3::dspark_header_ok(r));
    CHECK(mm3::dspark_section_bytes(r) == kDsparkHeaderBytes + 3ull * 2 * 4096ull * (8ull * 128) * 2);
    s.rows = 100;   // a shorter valid run: the same header, fewer rows
    mm3::dspark_header_put(s, hb);
    mm3::dspark_header_get(hb, r);
    CHECK(mm3::dspark_header_ok(r));
    CHECK(mm3::dspark_section_bytes(r) == kDsparkHeaderBytes + 3ull * 2 * 100ull * (8ull * 128) * 2);

    // refusals: not a section this codec wrote (an old file's bytes, a short read), or numbers no
    // draft's geometry and no conversation can hold - the restore then marks the window empty
    const DsparkSection good{kDsparkMagic, 4096, 1024, 3, 4096};
    CHECK(mm3::dspark_header_ok(good));
    DsparkSection bad{};   // all zeroes
    CHECK(!mm3::dspark_header_ok(bad));
    bad = good; bad.magic = kDsparkMagic + 1;       CHECK(!mm3::dspark_header_ok(bad));
    bad = good; bad.window = 0;                     CHECK(!mm3::dspark_header_ok(bad));
    bad = good; bad.window = (1ull << 24) + 1;      CHECK(!mm3::dspark_header_ok(bad));
    bad = good; bad.kv = 0;                         CHECK(!mm3::dspark_header_ok(bad));
    bad = good; bad.kv = (1ull << 20) + 1;          CHECK(!mm3::dspark_header_ok(bad));
    bad = good; bad.layers = 0;                     CHECK(!mm3::dspark_header_ok(bad));
    bad = good; bad.layers = (1ull << 16) + 1;      CHECK(!mm3::dspark_header_ok(bad));
    bad = good; bad.rows = 4097;                    CHECK(!mm3::dspark_header_ok(bad));   // rows > window

    std::printf("mm3_state_gate_test: ok\n");
    return 0;
}
