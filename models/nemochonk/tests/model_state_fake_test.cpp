// models/nemochonk/tests/model_state_fake_test.cpp - N1.1: the Model's state parts on gpu::fake (no card): the
// layout's parts and sizes against PLAN-nemochonk section 3's arithmetic (Nano: K/V 528 B a cell, indexer keys
// 128 + 4 B), the stand-in runtime's arena in device memory, every part's bytes out and back (the runtime's
// save / restore is a byte copy of the regions - ARCH 3), and bind_view's rules (the host tier: the int8 kv
// rows only, in host memory - N1.4; nc_meta in host memory, a short or undersized part refused, a fresh meta read as an empty conversation).
#include "nemochonk/model/nc_state.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

using namespace nemochonk::model;
namespace sm = saguaro::model;
namespace loader = nemochonk::loader;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                   \
    do {                                                                \
        ++g_checks;                                                     \
        if (!(c)) {                                                     \
            ++g_fail;                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);   \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
        }                                                               \
    } while (0)

// a geometry with the family's shape: pattern M-M*EMEM*EM- style blocks, the MTP block last
static loader::Geometry geometry(bool nano) {
    loader::Geometry g;
    g.dim = nano ? 3072 : 128;
    g.head_dim = nano ? 256 : 64;
    g.idx_dim = nano ? 128 : 32;
    g.gdp_qk_heads = nano ? 24 : 2;
    g.gdp_v_heads = g.gdp_qk_heads;
    g.gdp_qk_dim = 128;
    g.gdp_v_dim = 64;
    g.conv_kernel = 4;
    g.num_householder = 3;
    g.has_mtp = true;
    const char mix[] = {'g', 'g', 'd', 'g', 'g', 'd', 'g'};
    for (int i = 0; i < 7; ++i) {
        loader::Block b;
        b.index = i;
        b.mixer = mix[i];
        b.ffn = 'm';
        g.blocks.push_back(b);
    }
    loader::Block m;
    m.index = 7;
    m.mixer = 'd';
    m.ffn = 'm';
    m.mtp = true;
    g.blocks.push_back(m);
    return g;
}

static void layout_sizes() {
    const StateLayout L = make_layout(geometry(true), false, false, true, true, 4);
    CHECK(L.kv_row() == 528, "Nano kv row %zu", L.kv_row());
    CHECK(L.key_row() + 4 == 132, "Nano key row %zu", L.key_row());
    CHECK(L.n_attn == 3 && L.n_gdp == 5, "slots %d / %d", L.n_attn, L.n_gdp);
    CHECK(L.attn_blocks.back() == 7, "the MTP slot last");
    uint64_t kv = 0, keys = 0, gdp = 0;
    int metas = 0;
    for (const PartDesc& d : L.parts) {
        CHECK(!(d.per_cell && d.fixed), "%s both per cell and fixed", d.name.c_str());
        if (d.kind == PartKind::kv) kv += d.per_cell;
        if (d.kind == PartKind::index_keys || d.kind == PartKind::index_scales) keys += d.per_cell;
        if (d.kind == PartKind::gdp) gdp += d.fixed;
        if (d.kind == PartKind::meta) {
            ++metas;
            CHECK(d.tier == sm::Tier::host && d.fixed == 64, "nc_meta host 64 B");
        }
        if (d.kind == PartKind::index_keys) CHECK(d.tier == sm::Tier::vram, "index keys VRAM (Q7)");
        if (d.kind == PartKind::kv) CHECK(d.tier == sm::Tier::both, "K/V both tiers (Q7)");
    }
    CHECK(kv == 3 * 528 && keys == 3 * 132, "per-cell sums %llu / %llu", (unsigned long long) kv,
          (unsigned long long) keys);
    // section 3: h x d x v f32 + (K - 1) x C f32 a GDP layer, C = h (d (1 + r) + r v)
    const uint64_t C = 24 * (128 * 4 + 3 * 64);
    CHECK(gdp == 5 * (24ull * 128 * 64 * 4 + 3 * C * 4), "gdp fixed %llu", (unsigned long long) gdp);
    CHECK(metas == 1, "one nc_meta");
    const StateLayout off = make_layout(geometry(true), false, false, false, false, 1);
    for (const PartDesc& d : off.parts)
        CHECK(d.kind != PartKind::mtp_h && d.kind != PartKind::gdp_window && d.block != 7,
              "drafter / windows off: %s declared", d.name.c_str());
}

static void round_trip() {
    const StateLayout L = make_layout(geometry(false), false, false, true, true, 4);
    PartArena a, b;
    a.alloc(L, 48);
    CHECK(dev::on_device(), "the fake backend reports device memory");
    CHECK(a.device_bytes() > 0, "arena device bytes");
    // a fresh meta binds as an empty conversation
    ConvView v;
    sm::Status st = bind_view(L, a.kv(), v);
    CHECK(st.ok, "bind: %s", st.message.c_str());
    CHECK(v.meta && v.meta->magic == kMetaMagic && v.meta->len == 0 && v.meta->win_n == 0, "fresh meta");
    CHECK((int) v.attn.size() == L.n_attn && v.attn[0].cells == 48 && v.attn[0].kv && v.attn[0].keys &&
              v.attn[0].scales,
          "attention slots bound");
    CHECK((int) v.gdp.size() == L.n_gdp && v.gdp[0].state && v.gdp[0].win && v.mtp_h, "fixed parts bound");
    CHECK(reinterpret_cast<char*>(v.gdp[0].conv) - reinterpret_cast<char*>(v.gdp[0].state) == L.gdp_elems * 4,
          "conv after the state");
    // a pattern into every region (device memory through the fake's copies)
    const sm::KvView kv = a.kv();
    for (size_t i = 0; i < kv.parts.size(); ++i) {
        const sm::PartView& p = kv.parts[i];
        const sm::PartRegion& r = L.parts[i].tier == sm::Tier::host ? p.host : p.vram;
        std::vector<uint8_t> pat(r.bytes);
        for (size_t k = 0; k < pat.size(); ++k) pat[k] = (uint8_t) (k * 31 + i * 7 + 1);
        if (L.parts[i].kind == PartKind::meta) {
            Meta m;
            m.magic = kMetaMagic;
            m.len = 33;
            m.win_base = 31;
            m.win_n = 2;
            m.has_pend = 1;
            std::memcpy(pat.data(), &m, sizeof m);
            std::memcpy(r.base, pat.data(), pat.size());
        } else {
            dev::h2d(r.base, pat.data(), pat.size());
        }
    }
    const auto bytes = a.save();
    b.alloc(L, 48);
    b.load(bytes);
    CHECK(b.save() == bytes, "every part's bytes back");
    ConvView w;
    st = bind_view(L, b.kv(), w);
    CHECK(st.ok && w.meta->len == 33 && w.meta->win_base == 31 && w.meta->win_n == 2 && w.meta->has_pend == 1,
          "the restored meta");
    // the regions are distinct device memory (the restore copied, it did not alias)
    CHECK(w.attn[0].kv != v.attn[0].kv, "restored regions are their own");
    bool size_refused = false;
    try {
        PartArena c;
        c.alloc(L, 16);
        c.load(bytes);
    } catch (const std::exception&) {
        size_refused = true;
    }
    CHECK(size_refused, "a restore into parts of another size refused");

    // the binding's refusals
    std::vector<sm::PartView> parts(kv.parts.begin(), kv.parts.end());
    {
        std::vector<sm::PartView> p = parts;
        p.pop_back();
        st = bind_view(L, sm::KvView{p}, w);
        CHECK(!st.ok, "a short part list accepted");
    }
    {
        std::vector<sm::PartView> p = parts;
        p[0].split = 8;
        p[0].host = p[0].vram;
        p[0].host.cells = 8;
        st = bind_view(L, sm::KvView{p}, w);
        CHECK(!st.ok && st.message.find("host tier") != std::string::npos,
              "N1.4: a host tier in device memory refused by name: %s", st.message.c_str());
        std::vector<uint8_t> hm((size_t) 8 * L.parts[0].per_cell);
        p[0].host.base = hm.data();
        p[0].host.dev = -1;
        p[0].host.bytes = hm.size();
        st = bind_view(L, sm::KvView{p}, w);
        CHECK(st.ok == (L.parts[0].kind == PartKind::kv && !L.f32_kv), "N1.4: the int8 kv rows' host tier binds: %s",
              st.message.c_str());
    }
    {
        std::vector<sm::PartView> p = parts;
        p[0].vram.bytes = 10;
        st = bind_view(L, sm::KvView{p}, w);
        CHECK(!st.ok, "an undersized part accepted");
    }
    {
        std::vector<sm::PartView> p = parts;
        p.back().host.dev = 0;
        st = bind_view(L, sm::KvView{p}, w);
        CHECK(!st.ok, "a device-side nc_meta accepted");
    }
    {   // F7: the f32 reference K/V offers no part to the host's window (bind_view refuses a split on it)
        const StateLayout F = make_layout(geometry(false), true, true, true, true, 4);
        int both = 0;
        for (const PartDesc& d : F.parts) both += d.per_cell > 0 && d.tier == sm::Tier::both;
        CHECK(both == 0, "f32 K/V: %d per-cell parts the window would split", both);
    }
    {   // the other store format's parts are refused
        const StateLayout F = make_layout(geometry(false), true, true, true, true, 4);
        PartArena c;
        c.alloc(F, 48);
        std::vector<sm::PartView> p(c.kv().parts.begin(), c.kv().parts.end());
        static_cast<Meta*>(p.back().host.base)->magic = kMetaMagic;
        static_cast<Meta*>(p.back().host.base)->format = 0;
        st = bind_view(F, c.kv(), w);
        CHECK(!st.ok, "a meta of the other store format accepted");
    }
}

int main() {
    try {
        layout_sizes();
        round_trip();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception %s\n", e.what());
        ++g_fail;
    }
    std::printf("nemochonk_model_state_fake_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
