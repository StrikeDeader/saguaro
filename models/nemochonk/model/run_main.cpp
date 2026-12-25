// models/nemochonk/model/run_main.cpp - nemochonk_model_run: the Model alone on one conversation, the card checks'
// entry (N1.1's owed G1 / G2 / 32K smoke; N1.8's harness grows from it).  Not an engine: no server, no runtime -
// the parts live in nc_state.hpp's stand-in arena.
//
//   nemochonk_model_run --pack <gguf> --tokens <file> [--mtp <gguf>] [--cells N] [--chunk N] [--logits <out.f32>]
//                       [--decode N] [--draft D] [--draft-trace <file>] [--f32-ref]
//
//   --tokens    whitespace-separated token ids (the prompt)
//   --mtp       the MTP block's own GGUF (the release's two-file layout), when the pack carries none
//   --logits    every prompt position's f32 logits, row-major (positions x vocab) - G2's KL input
//   --dump-positions <file>  only the listed positions' rows (whitespace-separated, in the listed order) into the
//               --logits / --dump-logits file, after an int32 vocab, int32 rows header (nc_g2.py's / p100_kl's bin);
//               only those rows are held in memory and the head runs on them alone
//   --decode    N greedy tokens after the prompt; --draft D drafts D tokens a step with the MTP head and verifies
//               them in one decode step (greedy acceptance), printing the acceptance
//   --draft-trace <file>  with --draft, one DT1 line per decode step (pos anchor w acc drafts picks [q]) - the
//               drafter's pick against the trunk's own per position; tools/nemochonk/draft_picks.py reads it
//               (PLAN-nc-draft-accept-141).  Requesting it also asks the drafter for each draft's confidence
//   --f32-ref   the f32 reference store (tests only; never a serving format)
//
// N1.2-N1.4 (the layout and the tiers the 32K smoke, G2 and the 1M growth smoke run):
//   --devices 0,1,2,3      the cards in stage order (default: card 0)
//   --layout single|layer-split|exec   one card / a layer split over --devices / exec::choose on the facts below
//   --numa 0,0,1,1 --p2p 0-1,2-3      the cards' NUMA nodes and the P2P pairs (the facts; default node 0, no P2P)
//   --split 10,20,30       explicit cuts (first block of stages 1..); default: by priced bytes over the cards' free VRAM
//   --vram-experts N       the residency on: N VRAM expert slots per card (-1: all), --ram-experts N (-1 all, 0 file
//                          tier only), --expert-profile <in>, --save-profile <out>, --refill N (swaps a decode step),
//                          --no-overlap (the lane after the mixer)
//   --kv-window N          the DSA K/V host tier on: N kv cells a part in VRAM, the rest in a host reserve of
//                          --max-context cells (default --cells); --key-step N the index keys' growth step
//   --park                 park the conversation after the read and restore it into a fresh arena
//   --chats N              after the solo decode: N conversations (the prompt read into each) decoding together,
//                          one row each a step (greedy, no drafts), --decode N steps
#include "nemochonk/model/nc_model.hpp"
#include "nemochonk/model/nc_ops.hpp"

#include <algorithm>
#include <chrono>
#include <memory>
#include <sstream>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

using namespace nemochonk::model;
namespace sm = saguaro::model;
namespace loader = nemochonk::loader;

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::vector<int> ints(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, ',')) v.push_back(std::stoi(x));
    return v;
}

int main(int argc, char** argv) {
    std::string pack, mtp_pack, tokens_path, logits_path, layout = "single", save_profile, positions_path,
        draft_trace_path;
    int64_t cells = 0, kv_window = 0, max_context = 0, key_step = 4096;
    int decode_n = 0, draft = 0, refill = 0, chats = 1;
    bool park = false;
    std::vector<int> devices{0}, numa, cuts;
    std::vector<std::pair<int, int>> p2p;
    NcOptions opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--pack") pack = next();
        else if (a == "--mtp") mtp_pack = next();
        else if (a == "--tokens") tokens_path = next();
        else if (a == "--logits" || a == "--dump-logits") logits_path = next();
        else if (a == "--dump-positions") positions_path = next();
        else if (a == "--cells") cells = std::stoll(next());
        else if (a == "--chunk") opt.max_chunk = std::stoi(next());
        else if (a == "--decode") decode_n = std::stoi(next());
        else if (a == "--draft") draft = std::stoi(next());
        else if (a == "--draft-trace") draft_trace_path = next();
        else if (a == "--f32-ref") opt.kv_f32_ref = true;
        else if (a == "--devices") devices = ints(next());
        else if (a == "--layout") layout = next();
        else if (a == "--numa") numa = ints(next());
        else if (a == "--p2p") {
            std::stringstream ss(next());
            std::string x;
            while (std::getline(ss, x, ','))
                p2p.push_back({std::stoi(x.substr(0, x.find('-'))), std::stoi(x.substr(x.find('-') + 1))});
        } else if (a == "--split") cuts = ints(next());
        else if (a == "--vram-experts") opt.residency = true, opt.res.vram_experts = std::stoll(next());
        else if (a == "--ram-experts") opt.residency = true, opt.res.ram_experts = std::stoll(next());
        else if (a == "--expert-profile") opt.residency = true, opt.res.profile = next();
        else if (a == "--save-profile") save_profile = next();
        else if (a == "--refill") refill = std::stoi(next()), opt.res.refill_swaps = refill;
        else if (a == "--no-overlap") opt.overlap = false;
        else if (a == "--kv-window") kv_window = std::stoll(next());
        else if (a == "--max-context") max_context = std::stoll(next());
        else if (a == "--key-step") key_step = std::stoll(next());
        else if (a == "--park") park = true;
        else if (a == "--chats") chats = std::stoi(next());
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (pack.empty() || tokens_path.empty()) {
        std::fprintf(stderr, "usage: nemochonk_model_run --pack <gguf> --tokens <file> [--mtp <gguf>] [--cells N] "
                             "[--chunk N] [--logits <out.f32>] [--decode N] [--draft D] [--draft-trace <file>] "
                             "[--f32-ref]\n");
        return 2;
    }
    std::vector<int32_t> prompt;
    {
        std::ifstream in(tokens_path);
        long long v;
        while (in >> v) prompt.push_back((int32_t) v);
    }
    if (prompt.empty()) {
        std::fprintf(stderr, "no tokens in %s\n", tokens_path.c_str());
        return 2;
    }
    opt.max_width = 1 + std::max(draft, 3);
    sm::ModelConfig cfg;
    cfg.pack = pack;
    cfg.mtp_pack = mtp_pack;
    cfg.drafter = true;
    // the placement: the facts from the flags and the cards' free VRAM (the rooms the cut prices against)
    namespace ex = saguaro::exec;
    ex::TopologyFacts topo;
    int maxd = 0;
    for (int d : devices) maxd = std::max(maxd, d);
    topo.links.p2p_gbs.assign((size_t) maxd + 1, std::vector<double>((size_t) maxd + 1, 0.0));
    for (auto [x, y] : p2p)
        if (x <= maxd && y <= maxd) topo.links.p2p_gbs[(size_t) x][(size_t) y] = topo.links.p2p_gbs[(size_t) y][(size_t) x] = 10.0;
    NcPlaceOpts po;
    po.cuts = cuts;
    for (size_t i = 0; i < devices.size(); ++i) {
        ex::DeviceFact f;
        f.id = devices[i];
        f.numa_node = i < numa.size() ? numa[i] : 0;
        size_t fr = 0, tot = 0;
        dev::mem_info(devices[i], &fr, &tot);
        f.vram_bytes = tot ? tot : (16ull << 30);
        topo.devices.push_back(f);
        po.rooms.push_back(fr ? fr : f.vram_bytes);
    }
    NcPlacement place_out;
    {
        loader::Loaded L = loader::load(pack, "", "", "");
        std::optional<loader::MtpLoaded> M;
        if (!L.geo.has_mtp && !mtp_pack.empty()) {
            M = loader::load_mtp(mtp_pack, L.geo);
            L.geo = loader::with_mtp_block(L.geo);
        }
        NcCosts costs = price(L, M ? &*M : nullptr);
        costs.head_split = NcModel::head_split_on(costs.head_type, costs.head_in);
        costs.pair_split = NcModel::pair_split_on();
        costs.ep = NcModel::ep_on();
        ex::Plan plan;
        if (layout == "exec") plan = choose_plan(costs, L.geo, topo);
        else if (layout == "layer-split") plan = row_plan(NcLayout::layer_split, devices);
        else plan = row_plan(NcLayout::single, {devices[0]});
        const std::string why = place(costs, plan, topo, po, &place_out);
        if (!why.empty()) {
            std::fprintf(stderr, "placement: %s\n", why.c_str());
            return 1;
        }
        std::printf("%s\n", to_string(place_out).c_str());
        for (int s = 0; s < place_out.n(); ++s) {
            const NcStageNeed n = stage_need(place_out, costs, s);
            std::printf("  stage %d (card %d): dense %.2f GB, experts %.2f GB, room %.2f GB\n", s,
                        place_out.stages[(size_t) s].dev, n.dense / 1e9, n.experts / 1e9,
                        s < (int) po.rooms.size() ? po.rooms[(size_t) s] / 1e9 : 0.0);
        }
    }
    if (max_context > 0) opt.max_context = max_context;
    NcModel m(cfg, opt, &place_out);
    double t0 = now();
    sm::Status st = m.bind({});
    if (!st.ok) {
        std::fprintf(stderr, "bind: %s\n", st.message.c_str());
        return 1;
    }
    std::printf("bind %.1f s, weights on the device %.2f GB\n", now() - t0, m.weight_device_bytes() / 1e9);
    if (m.experts()) std::printf("experts: %s\n", m.experts()->summary().c_str());
    const int V = (int) m.geo().V;
    if (cells <= 0) cells = (int64_t) prompt.size() + decode_n + opt.max_width + 8;
    const int64_t reserve = max_context > 0 ? max_context : cells;
    auto arena = std::make_unique<PartArena>();
    auto make_arena = [&](PartArena& a) {
        if (kv_window > 0) a.alloc_tiered(m.layout(), kv_window, reserve, key_step, m.part_devs());
        else a.alloc(m.layout(), cells, m.part_devs());
    };
    make_arena(*arena);
    std::printf("parts for %lld cells%s: %.2f GB on the device\n", (long long) (kv_window > 0 ? reserve : cells),
                kv_window > 0 ? " (host tier)" : "", arena->device_bytes() / 1e9);
    sm::SeqView sv;
    sv.conv = 1;
    sv.kv = arena->kv();

    std::vector<float> last((size_t) V);
    t0 = now();
    // the host tier: the read in pieces within half the window (the arena spills between them); the chunks of a
    // piece go out with no host wait, so the stages' cards pipeline them
    const int64_t piece = kv_window > 0 ? std::max<int64_t>(1, kv_window / 2 - 1)
                                        : (int64_t) prompt.size();
    std::ofstream lout;
    if (!logits_path.empty()) lout.open(logits_path, std::ios::binary);
    std::vector<int64_t> listed, keep;   // --dump-positions: the listed order; the kept rows ascending (+ the last)
    std::vector<float> kept;             // the kept rows' logits, in keep's order
    if (!positions_path.empty()) {
        if (logits_path.empty()) {
            std::fprintf(stderr, "--dump-positions needs --logits / --dump-logits <out>\n");
            return 2;
        }
        std::ifstream in(positions_path);
        long long v;
        while (in >> v) {
            if (v < 0 || v >= (long long) prompt.size()) {
                std::fprintf(stderr, "--dump-positions: position %lld outside the %zu-token prompt\n", v,
                             prompt.size());
                return 2;
            }
            listed.push_back((int64_t) v);
        }
        keep = listed;
        keep.push_back((int64_t) prompt.size() - 1);
        std::sort(keep.begin(), keep.end());
        keep.erase(std::unique(keep.begin(), keep.end()), keep.end());
    }
    dev::Buf lb((size_t) V * 4);
    for (int64_t p0 = 0; p0 < (int64_t) prompt.size() && st.ok; p0 += piece) {
        const int64_t n = std::min<int64_t>(piece, (int64_t) prompt.size() - p0);
        arena->ensure(m.layout(), p0 + n);
        sv.kv = arena->kv();
        sv.pos = p0;
        const std::span<const int32_t> ch(prompt.data() + p0, (size_t) n);
        if (!keep.empty()) {
            std::vector<float> lg;
            st = m.prefill_logits(sv, ch, lg, nullptr, &keep);
            if (st.ok) kept.insert(kept.end(), lg.begin(), lg.end());
            if (st.ok && p0 + n == (int64_t) prompt.size())
                std::memcpy(last.data(), kept.data() + kept.size() - (size_t) V, (size_t) V * 4);
        } else if (!logits_path.empty()) {
            std::vector<float> lg;
            st = m.prefill_logits(sv, ch, lg);
            if (st.ok) {
                lout.write(reinterpret_cast<const char*>(lg.data()), (std::streamsize) (lg.size() * sizeof(float)));
                std::memcpy(last.data(), lg.data() + lg.size() - (size_t) V, (size_t) V * 4);
            }
        } else {
            saguaro::sample::LogitsWindow lw;
            lw.rows = lb.as<float>();
            lw.n_rows = 1;
            lw.vocab = V;
            sm::ReadCtx ctx;
            ctx.logits = &lw;
            st = m.prefill(sv, ch, ctx);
            dev::d2h(last.data(), lb.get(), (size_t) V * 4);
        }
    }
    if (st.ok && !keep.empty()) {   // the listed rows in the listed order
        if (kept.size() != keep.size() * (size_t) V) {
            std::fprintf(stderr, "--dump-positions: %zu rows made, %zu kept\n", kept.size() / (size_t) V, keep.size());
            return 1;
        }
        const int32_t hdr[2] = {(int32_t) V, (int32_t) listed.size()};
        lout.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
        for (int64_t q : listed) {
            const size_t r = (size_t) (std::lower_bound(keep.begin(), keep.end(), q) - keep.begin());
            lout.write(reinterpret_cast<const char*>(kept.data() + r * (size_t) V), (std::streamsize) V * 4);
        }
        lout.close();
        std::printf("dumped %zu listed positions' logits (%zu rows kept)\n", listed.size(), keep.size());
    }
    if (st.ok && park) {
        const double tp = now();
        const auto bytes = arena->park(m.layout(), (int64_t) prompt.size());
        size_t nb = 0;
        for (const auto& b : bytes) nb += b.size();
        arena = std::make_unique<PartArena>();
        make_arena(*arena);
        arena->restore(m.layout(), bytes, (int64_t) prompt.size());
        std::printf("parked and restored %.2f GB in %.2f s\n", nb / 1e9, now() - tp);
    }
    dev::sync();
    const double tr = now() - t0;
    if (!st.ok) {
        std::fprintf(stderr, "prefill: %s\n", st.message.c_str());
        return 1;
    }
    std::printf("read %zu tokens in %.2f s (%.1f tok/s)\n", prompt.size(), tr, prompt.size() / tr);

    auto argmax = [&](const float* x) {
        int b = 0;
        for (int i = 1; i < V; ++i)
            if (x[i] > x[b]) b = i;
        return b;
    };
    int64_t pos = (int64_t) prompt.size();
    int32_t next = argmax(last.data());
    std::vector<int32_t> out_tokens;
    size_t drafted = 0, accepted = 0, steps = 0;
    dev::Buf wb((size_t) opt.max_width * V * 4);
    dev::Buf pick_d((size_t) std::max(opt.max_width, chats) * 4 + 256);
    std::vector<int32_t> picks((size_t) std::max(opt.max_width, chats));
    // --draft-trace: one DT1 line per decode step (pos anchor w acc drafts picks [q]), the trace
    // tools/nemochonk/draft_picks.py reads - the drafter's pick against the trunk's own per position
    std::ofstream dtout;
    if (!draft_trace_path.empty()) {
        dtout.open(draft_trace_path);
        if (!dtout.is_open()) {
            std::fprintf(stderr, "cannot open --draft-trace %s\n", draft_trace_path.c_str());
            return 1;
        }
        dtout << "# nemochonk draft-trace v1: DT1 <pos> <anchor> <w> <acc> <drafts csv> <picks csv> [<q csv>]\n";
    }
    t0 = now();
    while ((int) out_tokens.size() < decode_n) {
        std::vector<int32_t> toks{next}, d;
        std::vector<float> dq;   // the drafts' own confidence, filled only when the trace is open
        arena->ensure(m.layout(), pos + opt.max_width + 1);
        sv.kv = arena->kv();
        if (draft > 0 && m.drafter()) {
            sv.pos = pos;
            st = m.draft(sv, next, draft, d, dtout.is_open() ? &dq : nullptr);
            if (!st.ok) {
                std::fprintf(stderr, "draft: %s\n", st.message.c_str());
                return 1;
            }
            toks.insert(toks.end(), d.begin(), d.end());
        }
        const int w = (int) toks.size();
        sv.pos = pos;
        std::vector<sm::SeqView> rows{sv};
        sm::HandleSet hs;
        sm::Step s{rows, toks, sm::StepShape{1, w}, sm::ScratchView{}, hs};
        sm::StepOut so;
        so.logits.rows = wb.as<float>();
        so.logits.n_rows = 1;
        so.logits.width = w;
        so.logits.vocab = V;
        so.logits.where = dev::on_device() ? saguaro::sample::Where::kDevice : saguaro::sample::Where::kHost;
        st = m.decode(s, so);
        if (!st.ok) {
            std::fprintf(stderr, "decode: %s\n", st.message.c_str());
            return 1;
        }
        // the cells' picks on the card (w ints back, not w x 1 MB of logits)
        {
            dev::OnDevice on(std::max(0, dev::ptr_device(wb.get())));   // on the window's card
            ops::argmax_rows(wb.as<float>(), V, w, pick_d.as<int32_t>());
        }
        dev::d2h(picks.data(), pick_d.get(), (size_t) w * 4);
        ++steps;
        // greedy acceptance: cell c's argmax is the token after toks[c]
        out_tokens.push_back(next);
        int c = 0;
        while (c + 1 < w && picks[(size_t) c] == toks[(size_t) c + 1]) {
            ++c;
            out_tokens.push_back(toks[(size_t) c]);
        }
        drafted += (size_t) (w - 1);
        accepted += (size_t) c;
        if (dtout.is_open() && w > 1) {   // pos and next are still the anchor's here (updated below)
            dtout << "DT1 " << pos << " " << next << " " << w << " " << c;
            for (int i = 1; i < w; ++i) dtout << (i == 1 ? " " : ",") << toks[(size_t) i];   // drafts
            for (int i = 0; i < w; ++i) dtout << (i == 0 ? " " : ",") << picks[(size_t) i];  // picks
            for (size_t i = 0; i < dq.size(); ++i) dtout << (i == 0 ? " " : ",") << dq[i];   // q (empty: omitted)
            dtout << "\n";
        }
        pos += c + 1;
        next = picks[(size_t) c];
        if (refill > 0 && m.experts()) m.refill_experts();   // the step end: the residency's quiet point
    }
    dev::sync();
    const double td = now() - t0;
    std::printf("decoded %zu tokens in %zu steps, %.2f s (%.1f tok/s)", out_tokens.size(), steps, td,
                out_tokens.size() / std::max(td, 1e-9));
    if (draft > 0) std::printf(", drafts accepted %zu / %zu", accepted, drafted);
    if (m.experts()) {
        const ExpertStats& es = m.experts()->stats();
        std::printf("\nexperts: %s; VRAM hits %llu, lane RAM %llu, lane file %llu, refills %llu",
                    m.experts()->summary().c_str(), (unsigned long long) es.vram_hits, (unsigned long long) es.lane_ram,
                    (unsigned long long) es.lane_file, (unsigned long long) es.refills);
        if (!save_profile.empty()) m.experts()->save_profile(save_profile);
    }
    if (kv_window > 0)
        std::printf("\nhost tier: %.3f GB of the host reserve resident, %.2f GB on the device",
                    arena->host_bytes_touched() / 1e9, arena->device_bytes() / 1e9);
    std::printf("\ntokens:");
    for (int32_t t : out_tokens) std::printf(" %d", t);
    std::printf("\n");
    if (chats > 1 && decode_n > 0) {   // N conversations a step
        std::vector<std::unique_ptr<PartArena>> ar;
        std::vector<sm::SeqView> svs;
        std::vector<int32_t> nx;
        std::vector<int64_t> ps;
        dev::Buf lb1((size_t) V * 4);
        for (int c = 0; c < chats; ++c) {
            ar.push_back(std::make_unique<PartArena>());
            make_arena(*ar.back());
            sm::SeqView v;
            v.conv = (uint64_t) (100 + c);
            for (int64_t p0 = 0; p0 < (int64_t) prompt.size(); p0 += piece) {
                const int64_t n = std::min<int64_t>(piece, (int64_t) prompt.size() - p0);
                ar.back()->ensure(m.layout(), p0 + n);
                v.kv = ar.back()->kv();
                v.pos = p0;
                saguaro::sample::LogitsWindow lw;
                lw.rows = lb1.as<float>();
                lw.n_rows = 1;
                lw.vocab = V;
                sm::ReadCtx ctx;
                ctx.logits = &lw;
                st = m.prefill(v, std::span<const int32_t>(prompt.data() + p0, (size_t) n), ctx);
                if (!st.ok) {
                    std::fprintf(stderr, "chat %d read: %s\n", c, st.message.c_str());
                    return 1;
                }
            }
            std::vector<float> l1((size_t) V);
            dev::d2h(l1.data(), lb1.get(), (size_t) V * 4);
            svs.push_back(v);
            nx.push_back(argmax(l1.data()));
            ps.push_back((int64_t) prompt.size());
        }
        dev::Buf wbn((size_t) chats * V * 4);
        dev::Buf pick_n((size_t) chats * 4 + 256);   // beside the window (the same card)
        dev::sync();
        const double tc = now();
        for (int step = 0; step < decode_n; ++step) {
            std::vector<sm::SeqView> rows;
            for (int c = 0; c < chats; ++c) {
                ar[(size_t) c]->ensure(m.layout(), ps[(size_t) c] + 2);
                svs[(size_t) c].kv = ar[(size_t) c]->kv();
                svs[(size_t) c].pos = ps[(size_t) c];
                rows.push_back(svs[(size_t) c]);
            }
            sm::HandleSet hs;
            sm::Step s{rows, nx, sm::StepShape{chats, 1}, sm::ScratchView{}, hs};
            sm::StepOut so;
            so.logits.rows = wbn.as<float>();
            so.logits.n_rows = chats;
            so.logits.width = 1;
            so.logits.vocab = V;
            so.logits.where = dev::on_device() ? saguaro::sample::Where::kDevice : saguaro::sample::Where::kHost;
            st = m.decode(s, so);
            if (!st.ok) {
                std::fprintf(stderr, "chats decode: %s\n", st.message.c_str());
                return 1;
            }
            {
                dev::OnDevice on(std::max(0, dev::ptr_device(wbn.get())));
                ops::argmax_rows(wbn.as<float>(), V, chats, pick_n.as<int32_t>());
            }
            dev::d2h(picks.data(), pick_n.get(), (size_t) chats * 4);
            for (int c = 0; c < chats; ++c) {
                nx[(size_t) c] = picks[(size_t) c];
                ++ps[(size_t) c];
            }
        }
        dev::sync();
        const double tdc = now() - tc;
        std::printf("%d chats: %d steps in %.2f s: %.1f tok/s together, %.1f a chat\n", chats, decode_n, tdc,
                    chats * decode_n / std::max(tdc, 1e-9), decode_n / std::max(tdc, 1e-9));
    }
    return 0;
}
