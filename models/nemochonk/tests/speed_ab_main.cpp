// models/nemochonk/tests/speed_ab_main.cpp - nemochonk_speed_ab: one load, the family's speed switches one against the
// other: the reads' and the steps' logits (KL, top-1) against the general paths, and their times.
//   nemochonk_speed_ab --pack F [--mtp F] --tokens F [--devices 0,1,2,3 --numa 0,0,1,1 --p2p 0-1,2-3] [--keep 400] [--steps 48]
#include "nemochonk/kernels/nc_fuse.hpp"
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#else
static void nvtxMarkA(const char*) {}   // (the AMD build: no marks)
#endif
#include "nemochonk/model/nc_model.hpp"
#include "nemochonk/model/nc_ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using namespace nemochonk::model;
namespace sm = saguaro::model;
namespace loader = nemochonk::loader;
namespace ex = saguaro::exec;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Cmp {
    double kl = 0, worst = 0;
    int same = 0, n = 0;
    void add(const float* p, const float* q, int V) {   // KL(p || q)
        double mp = -1e30, mq = -1e30;
        int ap = 0, aq = 0;
        for (int i = 0; i < V; ++i) {
            if (p[i] > mp) mp = p[i], ap = i;
            if (q[i] > mq) mq = q[i], aq = i;
        }
        double zp = 0, zq = 0;
        for (int i = 0; i < V; ++i) zp += std::exp(p[i] - mp), zq += std::exp(q[i] - mq);
        const double lp = std::log(zp) + mp, lq = std::log(zq) + mq;
        double k = 0;
        for (int i = 0; i < V; ++i) {
            const double a = p[i] - lp;
            if (a > -40) k += std::exp(a) * (a - (q[i] - lq));
        }
        kl += k, worst = std::max(worst, k), same += ap == aq, ++n;
    }
    void say(const char* what, double ms, const char* unit) const {
        std::printf("%-34s KL %.5f worst %.4f top-1 %d/%d   %.2f %s\n", what, kl / std::max(1, n), worst, same, n, ms, unit);
        std::fflush(stdout);
    }
};

int main(int argc, char** argv) {
    std::string pack, mtp, tokens;
    std::vector<int> devices{0}, numa;
    std::vector<std::pair<int, int>> p2p;
    int keep_n = 400, steps = 48;
    bool fuse_ab = false, acct = false;
    bool tails = false;   // recorded steps with short reads of another chat between them, against eager steps without
    int64_t window_cells = 0;   // the K/V window's logits (older rows in host RAM) against the all-VRAM ones
    std::string ref_out, ref_in;   // this file's kept rows written, or read as another file's reference
    auto ints = [](const std::string& s) {
        std::vector<int> v;
        std::stringstream ss(s);
        for (std::string x; std::getline(ss, x, ',');) v.push_back(std::stoi(x));
        return v;
    };
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--pack") pack = v;
        else if (a == "--mtp") mtp = v;
        else if (a == "--tokens") tokens = v;
        else if (a == "--devices") devices = ints(v);
        else if (a == "--numa") numa = ints(v);
        else if (a == "--keep") keep_n = std::stoi(v);
        else if (a == "--ref-out") ref_out = v;
        else if (a == "--ref-in") ref_in = v;
        else if (a == "--acct") acct = v == "1";
        else if (a == "--tails") tails = v == "1";
        else if (a == "--fuse") fuse_ab = v == "1";
        else if (a == "--window") window_cells = std::stoll(v);
        else if (a == "--steps") steps = std::stoi(v);
        else if (a == "--p2p") {
            std::stringstream ss(v);
            for (std::string x; std::getline(ss, x, ',');) p2p.push_back({std::stoi(x), std::stoi(x.substr(x.find('-') + 1))});
        }
    }
    std::vector<int32_t> tok;
    {
        std::ifstream in(tokens);
        for (long long v; in >> v;) tok.push_back((int32_t) v);
    }
    NcOptions opt;
    opt.residency = true;
    opt.res.vram_experts = -1;
    opt.max_rows = 4;
    const int64_t N = (int64_t) tok.size();
    opt.max_context = N + 64;
    opt.residency = devices.size() > 1;
    sm::ModelConfig cfg;
    cfg.pack = pack, cfg.mtp_pack = mtp, cfg.drafter = true;
    ex::TopologyFacts topo;
    const int nd = *std::max_element(devices.begin(), devices.end()) + 1;
    topo.links.p2p_gbs.assign((size_t) nd, std::vector<double>((size_t) nd, 0.0));
    for (auto [x, y] : p2p) topo.links.p2p_gbs[(size_t) x][(size_t) y] = topo.links.p2p_gbs[(size_t) y][(size_t) x] = 10.0;
    NcPlaceOpts po;
    for (size_t i = 0; i < devices.size(); ++i) {
        ex::DeviceFact f;
        f.id = devices[i];
        f.numa_node = i < numa.size() ? numa[i] : 0;
        size_t fr = 0, tot = 0;
        dev::mem_info(devices[i], &fr, &tot);
        f.vram_bytes = tot;
        topo.devices.push_back(f);
        po.rooms.push_back(fr);
    }
    NcPlacement pl;
    {
        loader::Loaded L = loader::load(pack, "", "", "");
        std::optional<loader::MtpLoaded> M;
        if (!L.geo.has_mtp && !mtp.empty()) M = loader::load_mtp(mtp, L.geo), L.geo = loader::with_mtp_block(L.geo);
        NcCosts c = price(L, M ? &*M : nullptr);
        c.head_split = NcModel::head_split_on(c.head_type, c.head_in);
        c.pair_split = NcModel::pair_split_on(), c.ep = NcModel::ep_on();
        po.balance.assign((size_t) c.n_trunk + 1, 0);   // (the cut the server makes: by need, a pair's experts shared)
        const std::string why = place(c, row_plan(devices.size() > 1 ? NcLayout::layer_split : NcLayout::single, devices), topo, po, &pl);
        if (!why.empty()) return std::fprintf(stderr, "placement: %s\n", why.c_str()), 1;
        ep_parts(c, topo, po.balance, &pl);
        std::printf("%s\n", to_string(pl).c_str());
    }
    NcModel m(cfg, opt, &pl);
    double t0 = now();
    sm::Status st = m.bind({});
    if (!st.ok) return std::fprintf(stderr, "bind: %s\n", st.message.c_str()), 1;
    std::printf("bind %.0f s, %s\n", now() - t0, m.experts() ? m.experts()->summary().c_str() : "");
    for (int d : devices) {
        size_t fr = 0, tot = 0;
        dev::mem_info(d, &fr, &tot);
        std::printf("card %d: %zu MiB free after the load\n", d, fr >> 20);
    }
    const int V = (int) m.geo().V;
    dev::Switches& sw = dev::switches();
    const dev::Switches all = sw, none{0, 0, 0, 1, 0, all.mmvq};
    std::vector<std::unique_ptr<PartArena>> ar;
    auto view = [&](int c, int64_t pos) {
        while ((int) ar.size() <= c) {
            ar.push_back(std::make_unique<PartArena>());
            ar.back()->alloc(m.layout(), N + 32, m.part_devs());
        }
        sm::SeqView sv;
        sv.conv = (uint64_t) c + 1, sv.kv = ar[(size_t) c]->kv(), sv.pos = pos;
        return sv;
    };
    std::vector<int64_t> keep;
    for (int i = 0; i < keep_n; ++i) keep.push_back(N - keep_n + i);   // the last positions: the steps' too
    auto bad = [&](const char* w) { std::fprintf(stderr, "%s: %s\n", w, st.message.c_str()); return 1; };
    auto sync_all = [&] {
        for (int d : devices) {
            dev::OnDevice on(d);
            dev::sync();
        }
    };

    // ---- the reads
    std::vector<float> base, lg;
    if (!ref_out.empty() || !ref_in.empty()) {
        st = m.prefill_logits(view(0, 0), tok, lg, nullptr, &keep);
        if (!st.ok) return bad("read");
        if (!ref_out.empty()) {
            std::ofstream(ref_out, std::ios::binary).write(reinterpret_cast<const char*>(lg.data()), (std::streamsize) (lg.size() * 4));
        }
        double nll = 0;   // of the text's own next tokens
        for (int i = 0; i + 1 < keep_n; ++i) {
            const float* r = lg.data() + (size_t) i * V;
            double mx = -1e30, z = 0;
            for (int j = 0; j < V; ++j) mx = std::max(mx, (double) r[j]);
            for (int j = 0; j < V; ++j) z += std::exp(r[j] - mx);
            nll += std::log(z) + mx - r[tok[(size_t) (N - keep_n + i + 1)]];
        }
        std::printf("nll %.4f a token over %d\n", nll / (keep_n - 1), keep_n - 1);
        if (!ref_in.empty()) {
            std::ifstream f(ref_in, std::ios::binary);
            base.resize(V);
            Cmp all_c, part;
            int top5 = 0;
            for (int i = 0; i < keep_n; ++i) {
                if (!f.read(reinterpret_cast<char*>(base.data()), (std::streamsize) V * 4)) return std::fprintf(stderr, "the reference is short\n"), 1;
                const float* r = lg.data() + (size_t) i * V;
                all_c.add(base.data(), r, V), part.add(base.data(), r, V);
                const int want = (int) (std::max_element(base.begin(), base.end()) - base.begin());
                int above = 0;
                for (int j = 0; j < V; ++j) above += r[j] > r[want];
                top5 += above < 5;
                if ((i + 1) % 250 == 0) part.say(("rows to " + std::to_string(i + 1)).c_str(), 0, ""), part = Cmp{};
            }
            all_c.say("against the reference", 100.0 * top5 / keep_n, "% with its first choice in the top 5");
        }
        return 0;
    }
    struct Arm { const char* name; dev::Switches s; };
    auto only = [&](int i) {
        dev::Switches s = none;
        (i == 0 ? s.moe_read : i == 1 ? s.gdp_scan : s.read_tc) = true;
        return s;
    };
    const Arm arms[] = {{"read: general", none},        {"read: experts grouped", only(0)}, {"read: recurrence scan", only(1)},
                        {"read: attention on tc", only(2)}, {"read: all", all},              {"read: all again", all}};
    for (const Arm& a : arms) {
        if (tails || window_cells) break;   // (the general long read would size every scratch first)
        sw = a.s;
        sync_all();
        t0 = now();
        st = m.prefill_logits(view(0, 0), tok, lg, nullptr, &keep);
        if (!st.ok) return bad(a.name);
        sync_all();
        const double t = now() - t0;
        if (base.empty()) base = lg;
        Cmp c;
        for (int i = 0; i < keep_n; ++i) c.add(base.data() + (size_t) i * V, lg.data() + (size_t) i * V, V);
        c.say(a.name, N / t, "tok/s (with the kept rows' head)");
    }
    dev::Buf lb(16);
    {
        dev::OnDevice on(pl.head_dev());
        lb = dev::Buf((size_t) 16 * V * 4);
    }
    auto window = [&](int R, int w) {
        saguaro::sample::LogitsWindow lw;
        lw.rows = lb.as<float>(), lw.n_rows = R, lw.width = w, lw.vocab = V;
        return lw;
    };
    auto read_to = [&](int c, int64_t n) {
        saguaro::sample::LogitsWindow lw = window(1, 1);
        sm::ReadCtx rc;
        rc.logits = &lw;
        sync_all();
        const double t = now();
        st = m.prefill(view(c, 0), std::span<const int32_t>(tok.data(), (size_t) n), rc);
        sync_all();
        return now() - t;
    };
    const int64_t P = N - keep_n;
    sw = all;
    for (int i = 0; i < 2; ++i) {
        const double t = read_to(0, P);
        if (!st.ok) return bad("read");
        std::printf("read %lld tokens, no kept rows: %.1f tok/s\n", (long long) P, P / t);
    }

    if (window_cells) {
        // the text in chunks (their last rows' logits), then fed steps 1 and 3 wide; all in VRAM twice, then with
        // unprepared steps (what a windowed chat gets), then windowed: held against the first and the third
        std::vector<std::vector<float>> ref, ref2;
        for (int arm = 0; arm < 4; ++arm) {
            const char* const name[] = {"all in VRAM", "all in VRAM again", "all in VRAM, unprepared steps", "windowed"};
            sw = all;
            if (arm == 2) sw.step = 0;
            PartArena a;
            if (arm == 3) a.alloc_tiered(m.layout(), window_cells, N + 64, 4096, m.part_devs());
            else a.alloc(m.layout(), N + 32, m.part_devs());
            size_t at = 0;
            std::vector<float> h((size_t) 3 * V);
            Cmp c;
            int differ = 0, differ2 = 0, rows_n = 0;
            double ms = 0;
            int64_t p = 0;
            auto one = [&](int w, bool step) {   // w tokens at p; the kept rows held against arm 0's
                if (arm == 3) a.ensure(m.layout(), p + w);
                sm::SeqView sv;
                sv.conv = 100 + arm, sv.kv = a.kv(), sv.pos = p;
                const int rows = step ? w : 1;
                saguaro::sample::LogitsWindow lw = window(1, rows);
                sync_all();
                const double t = now();
                if (step) {
                    std::vector<sm::SeqView> one_row{sv};
                    sm::HandleSet hs;
                    sm::Step s1{one_row, std::span<const int32_t>(tok.data() + p, (size_t) w), sm::StepShape{1, w}, sm::ScratchView{}, hs};
                    sm::StepOut o;
                    o.logits = lw;
                    st = m.decode(s1, o);
                } else {
                    sm::ReadCtx rc;
                    rc.logits = &lw;
                    st = m.prefill(sv, std::span<const int32_t>(tok.data() + p, (size_t) w), rc);
                }
                if (!st.ok) return false;
                sync_all();
                ms += (now() - t) * 1e3;
                dev::d2h(h.data(), lb.get(), (size_t) rows * V * 4);
                if (!arm) ref.emplace_back(h.begin(), h.begin() + (size_t) rows * V);
                if (arm == 2) ref2.emplace_back(h.begin(), h.begin() + (size_t) rows * V);
                if (arm == 3) differ2 += std::memcmp(ref2[at].data(), h.data(), (size_t) rows * V * 4) != 0;
                const std::vector<float>& b = ref[at++];
                for (int i = 0; i < rows; ++i, ++rows_n) {
                    c.add(b.data() + (size_t) i * V, h.data() + (size_t) i * V, V);
                    differ += std::memcmp(b.data() + (size_t) i * V, h.data() + (size_t) i * V, (size_t) V * 4) != 0;
                }
                p += w;
                return true;
            };
            auto say = [&](const char* what) {
                std::printf("%s, %s: %d of %d rows differ, %.1f ms a call; ", name[arm], what, differ, rows_n, ms / std::max<int>(1, (int) at));
                c.say("", 0, "");
                if (arm == 3) std::printf("  calls that differ from the unprepared steps in VRAM: %d\n", differ2);
                c = Cmp{}, differ = differ2 = rows_n = 0, ms = 0;
            };
            while (p + 2000 <= N - 240)
                if (!one(2000, false)) return bad("windowed read");
            say("reads of 2000");
            for (int w : {1, 3}) {
                for (int i = 0; i < 40; ++i)
                    if (!one(w, true)) return bad("windowed step");
                say(w == 1 ? "steps 1 wide" : "steps 3 wide");
            }
        }
        return 0;
    }

    if (acct) {   // a profile (nsys --trace cuda,nvtx): eager steps of one chat, marked by launch group
        dev::mark_hook = [](const char* n) { nvtxMarkA(n); };
        for (int w : {1, 2, 3, 4}) {
            sw = all;
            nvtxMarkA("read");
            read_to(0, P);
            if (!st.ok) return bad("read");
            sw.step = 1;
            int n = 0;
            for (int64_t p = P; p + w <= N && n < 12; p += w, ++n) {
                std::vector<sm::SeqView> rows{view(0, p)};
                sm::HandleSet hs;
                sm::Step s{rows, std::span<const int32_t>(tok.data() + p, (size_t) w), sm::StepShape{1, w}, sm::ScratchView{}, hs};
                sm::StepOut o;
                o.logits = window(1, w);
                nvtxMarkA(("step " + std::to_string(w)).c_str());
                st = m.decode(s, o);
                if (!st.ok) return bad("step");
                sync_all();
                nvtxMarkA("end");
            }
        }
        sw = all;
        read_to(0, P);
        std::vector<int32_t> d(3);
        std::vector<float> q(3);
        std::vector<int> n(1);
        std::vector<sm::spec::DraftReq> rq(1);
        rq[0].row = view(0, P), rq[0].anchor = tok[(size_t) P], rq[0].max_drafts = 3;
        for (int i = 0; i < 12; ++i) {
            nvtxMarkA("step draft");
            nvtxMarkA("draft");
            st = m.draft_rows(rq, 3, 3, d, q, n);
            nvtxMarkA("end");
        }
        return 0;
    }

    if (tails) {   // a short read must leave a recorded step alone (its scratch moved once: <unk> text, a fault)
        std::vector<float> ref, h((size_t) 2 * V);
        int fails = 0;
        for (int arm = 0; arm < 2; ++arm) {   // 0: eager, nothing between; 1: recorded, a read between every two steps
            sw = all;
            read_to(0, P);
            if (!st.ok) return bad("read");
            sw.step = arm ? 2 : 1;
            const int len[] = {12, 24, 40, 63, 9, 50};
            Cmp c;
            size_t at = 0;
            int n = 0;
            for (int64_t p = P; p + 2 <= N && n < 36; p += 2, ++n) {
                if (arm && n >= 6 && n % 3 == 0) {
                    read_to(1, len[(n / 3) % 6]);
                    if (!st.ok) return bad("short read");
                }
                std::vector<sm::SeqView> rows{view(0, p)};
                sm::HandleSet hs;
                sm::Step s{rows, std::span<const int32_t>(tok.data() + p, 2), sm::StepShape{1, 2}, sm::ScratchView{}, hs};
                sm::StepOut o;
                o.logits = window(1, 2);
                st = m.decode(s, o);
                if (!st.ok) return bad("step after a short read");
                sync_all();
                dev::d2h(h.data(), lb.get(), h.size() * 4);
                if (!arm) ref.insert(ref.end(), h.begin(), h.end());
                else
                    for (int j = 0; j < 2; ++j, at += (size_t) V) {
                        Cmp one;
                        one.add(ref.data() + at, h.data() + (size_t) j * V, V), c.add(ref.data() + at, h.data() + (size_t) j * V, V);
                        bool fin = true;
                        for (int x = 0; x < V; ++x) fin = fin && std::isfinite(h[(size_t) j * V + (size_t) x]);
                        if (!fin || std::memcmp(ref.data() + at, h.data() + (size_t) j * V, (size_t) V * 4)) ++fails;
                    }
            }
            if (arm) c.say("recorded steps, short reads between", fails, "rows differ from eager steps alone");
        }
        std::printf("tails: %s\n", fails ? "FAILED" : "ok");
        return fails ? 1 : 0;
    }

    // ---- the folded launches (kernels/nc_fuse.hpp), the arms turn about in one load; output against the first arm's
    if (fuse_ab) {
        struct F { const char* name; bool quant, norm; };
        const F fa[] = {{"apart", false, false}, {"quant", true, false}, {"norm", false, true}, {"both", true, true}};
        for (int mode : {2, 1})
            for (auto [R, w] : std::vector<std::pair<int, int>>{{1, 1}, {1, 4}, {4, 1}, {4, 2}}) {
                if (mode == 1 && R > 1) continue;
                std::vector<float> ref, h((size_t) (R * w) * V);
                double ms[4] = {};
                int ns[4] = {};
                Cmp c[4];
                size_t differ[4] = {};
                for (int rep = 0; rep < 4; ++rep)
                    for (int q = 0; q < 4; ++q) {
                        const int x = (rep & 1) ? 3 - q : q;
                        nemochonk::kernels::fuse_quant() = fa[x].quant, nemochonk::kernels::fuse_norm() = fa[x].norm;
                        sw = all;
                        for (int r = 0; r < R; ++r) read_to(r, P);
                        if (!st.ok) return bad("read");
                        sw.step = mode;
                        size_t at = 0;
                        const bool first = ref.empty();
                        int n = 0;
                        for (int64_t p = P; p + w <= N && n < steps; p += w, ++n) {
                            std::vector<int32_t> tk;
                            std::vector<sm::SeqView> rows;
                            for (int r = 0; r < R; ++r) {
                                tk.insert(tk.end(), tok.begin() + p, tok.begin() + p + w);
                                rows.push_back(view(r, p));
                            }
                            sm::HandleSet hs;
                            sm::Step s{rows, tk, sm::StepShape{R, w}, sm::ScratchView{}, hs};
                            sm::StepOut o;
                            o.logits = window(R, w);
                            const double t1 = now();
                            st = m.decode(s, o);
                            if (!st.ok) return bad(fa[x].name);
                            sync_all();
                            if (n >= 4) ms[x] += now() - t1, ++ns[x];
                            dev::d2h(h.data(), lb.get(), h.size() * 4);
                            if (first) ref.insert(ref.end(), h.begin(), h.end());
                            else {
                                differ[x] += std::memcmp(ref.data() + at, h.data(), h.size() * 4) != 0;
                                for (int j = 0; j < R * w; ++j) c[x].add(ref.data() + at + (size_t) j * V, h.data() + (size_t) j * V, V);
                            }
                            at += h.size();
                        }
                    }
                for (int x = 0; x < 4; ++x) {
                    char nm[96];
                    std::snprintf(nm, sizeof nm, "fuse %s, %d x %d, %s (%zu steps differ)", fa[x].name, R, w, mode == 2 ? "recorded" : "eager", differ[x]);
                    c[x].say(nm, 1e3 * ms[x] / std::max(1, ns[x]), "ms a step");
                }
            }
        for (int R : {1, 4})   // the drafter
            for (int rep = 0; rep < 2; ++rep)
                for (int q = 0; q < 4; ++q) {
                    const int x = rep ? 3 - q : q;
                    sw = all;
                    nemochonk::kernels::fuse_quant() = fa[x].quant, nemochonk::kernels::fuse_norm() = fa[x].norm;
                    std::vector<int32_t> d((size_t) R * 3);
                    std::vector<float> pq((size_t) R * 3);
                    std::vector<int> n((size_t) R);
                    std::vector<sm::spec::DraftReq> rq((size_t) R);
                    for (int r = 0; r < R; ++r) read_to(r, P);
                    for (int r = 0; r < R; ++r) rq[(size_t) r].row = view(r, P), rq[(size_t) r].anchor = tok[(size_t) P], rq[(size_t) r].max_drafts = 3;
                    double t1 = 0;
                    for (int i = 0; i < 24; ++i) {
                        if (i == 4) t1 = now();
                        st = m.draft_rows(rq, 3, 3, d, pq, n);
                        if (!st.ok) return bad("draft");
                    }
                    std::printf("fuse %s, draft %d chats: %.2f ms  %d %d %d (%.6f %.6f %.6f)\n", fa[x].name, R, (now() - t1) * 50, d[0], d[1], d[2], pq[0], pq[1], pq[2]);
                }
        return 0;
    }

    // ---- the steps over known tokens: width w, `take` of them kept a step
    auto force = [&](const char* name, int mode, int w, int take) {
        sw = all;
        read_to(0, P);
        sw.step = mode;
        std::vector<float> h((size_t) w * V);
        Cmp c;
        double t = 0;
        int n = 0;
        for (int64_t p = P; p + w <= N && n < steps; p += take, ++n) {
            std::vector<sm::SeqView> rows{view(0, p)};
            sm::HandleSet hs;
            sm::Step s{rows, std::span<const int32_t>(tok.data() + p, (size_t) w), sm::StepShape{1, w}, sm::ScratchView{}, hs};
            sm::StepOut o;
            o.logits = window(1, w);
            const double t1 = now();
            st = m.decode(s, o);
            if (!st.ok) return bad(name);
            sync_all();
            if (n >= 4) t += now() - t1;
            dev::d2h(h.data(), lb.get(), h.size() * 4);
            for (int j = 0; j < w; ++j) c.add(base.data() + (size_t) (p - P + j) * V, h.data() + (size_t) j * V, V);
        }
        c.say(name, 1e3 * t / std::max(1, n - 4), "ms a step");
        return 0;
    };
    if (force("step w 1: general", 0, 1, 1) || force("step w 1: tables, eager", 1, 1, 1) || force("step w 1: recorded", 2, 1, 1) ||
        force("step w 4: general", 0, 4, 4) || force("step w 4: recorded", 2, 4, 4) ||
        force("step w 4 keep 2: general", 0, 4, 2) || force("step w 4 keep 2: recorded", 2, 4, 2))
        return 1;

    // ---- several conversations a step, the same text in each: every row must answer as the lone one
    sw = all;
    for (int c = 0; c < 4; ++c) read_to(c, P);
    for (int R : {2, 4})
        for (int w : {1, 3}) {
            for (int c = 0; c < R; ++c) read_to(c, P);
            Cmp c;
            double t = 0;
            int n = 0;
            std::vector<float> h((size_t) (R * w) * V);
            for (int64_t p = P; p + w <= N && n < steps; p += w, ++n) {
                std::vector<int32_t> tk;
                std::vector<sm::SeqView> rows;
                for (int r = 0; r < R; ++r) {
                    tk.insert(tk.end(), tok.begin() + p, tok.begin() + p + w);
                    rows.push_back(view(r, p));
                }
                sm::HandleSet hs;
                sm::Step s{rows, tk, sm::StepShape{R, w}, sm::ScratchView{}, hs};
                sm::StepOut o;
                o.logits = window(R, w);
                const double t1 = now();
                st = m.decode(s, o);
                if (!st.ok) return bad("rows");
                sync_all();
                if (n >= 4) t += now() - t1;
                dev::d2h(h.data(), lb.get(), h.size() * 4);
                for (int r = 0; r < R; ++r)
                    for (int j = 0; j < w; ++j)
                        c.add(base.data() + (size_t) (p - P + j) * V, h.data() + (size_t) (r * w + j) * V, V);
            }
            char nm[64];
            std::snprintf(nm, sizeof nm, "step %d chats w %d: recorded", R, w);
            c.say(nm, 1e3 * t / std::max(1, n - 4), "ms a step");
        }
    if (m.lanes() > 1) {   // two groups under way: chats 0 1 in lane 0, chats 2 3 in lane 1
        for (int w : {1, 3}) {
            for (int c = 0; c < 4; ++c) read_to(c, P);
            std::vector<dev::Buf> win;
            {
                dev::OnDevice on(pl.head_dev());
                for (int l = 0; l < 2; ++l) win.push_back(dev::Buf((size_t) 2 * w * V * 4));
            }
            struct Under {
                std::vector<sm::SeqView> rows;
                std::vector<int32_t> tk;
                sm::HandleSet hs;
                sm::StepOut o;
            } u[2];
            int64_t at[2] = {P, P};
            Cmp c;
            std::vector<float> h((size_t) (2 * w) * V);
            auto go = [&](int l) {
                u[l].rows = {view(2 * l, at[l]), view(2 * l + 1, at[l])};
                u[l].tk.clear();
                for (int r = 0; r < 2; ++r) u[l].tk.insert(u[l].tk.end(), tok.begin() + at[l], tok.begin() + at[l] + w);
                saguaro::sample::LogitsWindow lw = window(2, w);
                lw.rows = win[(size_t) l].as<float>();
                u[l].o.logits = lw;
                sm::Step s{u[l].rows, u[l].tk, sm::StepShape{2, w}, sm::ScratchView{}, u[l].hs};
                return m.begin(l, s, u[l].o);
            };
            double t = 0;
            int n = 0;
            st = go(0);
            if (st.ok) st = go(1);
            for (int i = 0; st.ok && i < 2 * steps && at[i & 1] + 2 * w <= N; ++i) {
                const int l = i & 1;
                const double t1 = now();
                st = m.finish(l);
                if (!st.ok) break;
                if (i >= 8) t += now() - t1, ++n;
                dev::d2h(h.data(), win[(size_t) l].get(), h.size() * 4);
                for (int r = 0; r < 2; ++r)
                    for (int j = 0; j < w; ++j)
                        c.add(base.data() + (size_t) (at[l] - P + j) * V, h.data() + (size_t) (r * w + j) * V, V);
                at[l] += w;
                const double t2 = now();
                st = go(l);
                if (i >= 8) t += now() - t2;
            }
            if (!st.ok) return bad("lanes");
            m.finish(0), m.finish(1);
            char nm[64];
            std::snprintf(nm, sizeof nm, "2 lanes of 2 chats w %d", w);
            c.say(nm, 1e3 * t / std::max(1, n), "ms a step (host waits; comparisons beside it hide work)");
            // the same without comparisons: wall time a step
            at[0] = at[1] = P;
            for (int q = 0; q < 4; ++q) read_to(q, P);
            st = go(0), st = go(1);
            const double t3 = now();
            int k = 0;
            for (; k < 2 * steps && at[k & 1] + 2 * w <= N; ++k) {
                m.finish(k & 1);
                at[k & 1] += w;
                go(k & 1);
            }
            m.finish(k & 1), m.finish((k & 1) ^ 1);
            std::printf("2 lanes of 2 chats w %d: %.2f ms a step\n", w, 1e3 * (now() - t3) / std::max(1, k + 1));
        }
    }
    {   // the drafter: three a turn
        for (int R : {1, 4}) {
            std::vector<int32_t> d((size_t) R * 3), one;
            std::vector<float> q((size_t) R * 3), q1;
            std::vector<int> n((size_t) R);
            std::vector<sm::spec::DraftReq> rq((size_t) R);
            for (int r = 0; r < R; ++r) read_to(r, P);
            for (int r = 0; r < R; ++r) rq[(size_t) r].row = view(r, P), rq[(size_t) r].anchor = tok[(size_t) P], rq[(size_t) r].max_drafts = 3;
            for (int i = 0; i < 20; ++i) {
                if (i == 4) t0 = now();
                st = m.draft_rows(rq, 3, 3, d, q, n);
                if (!st.ok) return bad("draft");
            }
            const double ms = (now() - t0) * 1e3 / 16;
            m.draft(view(0, P), tok[(size_t) P], 3, one, &q1);
            std::printf("draft %d chats: %.2f ms", R, ms);
            for (int r = 0; r < R; ++r) std::printf("  %d %d %d (%.3f %.3f %.3f)", d[r * 3], d[r * 3 + 1], d[r * 3 + 2], q[r * 3], q[r * 3 + 1], q[r * 3 + 2]);
            std::printf("  one by one %d %d %d (%.3f %.3f %.3f)\n", one[0], one[1], one[2], q1[0], q1[1], q1[2]);
        }
    }
    return 0;
}
