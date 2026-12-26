// models/nemochonk/model/nc_step.inc - the prepared decode step (part of nc_model.cpp).
//
// The general walk's arithmetic for a layer split with every expert in VRAM, any number of conversations, the
// conversation-bound addresses and positions read from a table on each card (kernels/step_tab.hpp).  The launches of a
// shape are then the same every step: each group of cards joined by P2P records its own once and replays it.  The
// token rows go up before, the crossing between the groups goes by the host's hand-off between two replays.
// NEMOCHONK_STEP=0: the general walk; NEMOCHONK_STEP=eager: this walk, nothing recorded.

static int step_mode() { return dev::switches().count_use ? 0 : dev::switches().step < 0 ? 2 : dev::switches().step; }

struct NcModel::StepRt {
    struct Group {
        int s0 = 0, s1 = 0;        // stages [s0, s1)
        std::vector<int> devs;     // their cards, the first stage's first
        const float* out = nullptr;   // the streams it leaves for the next group
    };
    struct Card {
        int dev = 0;
        dev::Buf tab;
    };
    struct Key {
        int R = 0, w = 0;
        const float* logits = nullptr;
        uint64_t places = 0;
        int fuse = 0;   // the launches folded (kernels/nc_fuse.hpp)
        bool operator==(const Key& o) const {
            return R == o.R && w == o.w && logits == o.logits && places == o.places && fuse == o.fuse;
        }
    };
    struct Rec {
        Key key;
        std::vector<dev::Prepared*> g;
        int runs = 0;
        bool never = false;
        uint64_t used = 0;
    };
    static constexpr size_t kRecs = kStepRecs;
    std::vector<Group> groups;
    std::vector<Card> cards;
    std::vector<std::unique_ptr<Rec>> recs;
    // A step under way.  Its first group is launched as it begins; the rest waits for finish() (or for the next step's
    // begin) when another step is still on the later cards, so that chat's drafter gets those cards first.
    struct Lane : LaneState {
        int R = 0, w = 0;
        float* logits = nullptr;
        Rec* rec = nullptr;
        std::vector<int32_t> tokens;
        std::vector<std::vector<char>> tab;   // a card's table
        void* done = nullptr;                 // on the last card
    };
    std::vector<Lane> lanes;
    uint64_t clock = 0;
    int max_rows = 0;
    size_t bytes = 0, attn_off = 0, pend_off = 0;
    ~StepRt() {
        for (auto& r : recs) drop(*r);
        for (Lane& l : lanes) dev::event_free(l.done);
    }
    static void drop(Rec& r) {
        for (dev::Prepared* p : r.g) dev::forget(p);
        r.g.clear();
    }
    char* tab(int d) {
        for (Card& c : cards)
            if (c.dev == d) return c.tab.as<char>();
        throw std::runtime_error("nemochonk step: no table on card " + std::to_string(d));
    }
};

uint64_t NcModel::step_places() const {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
    for (const StageRt& s : stages_) mix((uint64_t) (uintptr_t) s.base);
    for (const Weights::Blk& B : w_->blk)
        if (B.expert_li >= 0) mix((uint64_t) (experts_->layer(B.expert_li).far_dev + 2));
    mix(k::scratch_moves().load());   // a scratch that moved: the recorded launches point at freed memory
    return h;
}

bool NcModel::step_begin(const sm::Step& step, std::vector<Row>& rows) {
    const int R = step.shape.rows, w = step.shape.width;
    const StateLayout& L = layout_;
    if (!step_mode() || !dev::on_device() || tap_ || tp_w_ != 1 || L.f32_kv || L.f32_keys || replay_on() || mtp_on_ != L.mtp ||
        (w > 1 && !L.windows) || R > opt_.max_rows)
        return false;
    if (!k::step::supported(geo_.gs, (int) geo_.nh, (int) geo_.hd, (int) geo_.ih, (int) geo_.idim)) return false;
    for (const Weights::Blk& B : w_->blk) {
        if (!B.moe) continue;
        if (B.expert_li >= 0 ? !(experts_->layer(B.expert_li).cache && experts_->layer_resident(B.expert_li))
                             : !B.mtp) {
            if (!std::exchange(step_off_said_, true))
                std::fprintf(stderr, "[nemochonk] prepared steps are off while block %d %s (decoding is slower)\n", B.index,
                             B.expert_li >= 0 ? "has experts in host RAM" : "keeps its experts outside the expert cache");
            return false;
        }
    }
    const int64_t stride = (int64_t) (stages_.back().plan.cap[A_SCORE] / 4) / (R * w);
    if ((int64_t) R * w * k::step::kSplits * geo_.nh * 258 > (int64_t) (stages_.back().plan.cap[A_SCORE] / 4)) return false;
    for (int r = 0; r < R; ++r) {
        const sm::SeqView& sv = step.rows[(size_t) r];
        Row& row = rows[(size_t) r];
        if (!bind_view(L, sv.kv, row.v, &part_devs_).ok) return false;
        const Meta& m = *row.v.meta;
        row.pos = sv.pos, row.off = r * w, row.n = w, row.back = -1;
        if (sv.pos < 1) return false;
        bool pend = m.has_pend != 0;
        if (sv.pos != m.len) {
            if (!(m.win_n > 0 && sv.pos >= m.win_base && sv.pos < m.win_base + m.win_n && m.win_base + m.win_n == m.len) ||
                m.rollback)
                return false;
            row.back = (int) (sv.pos - m.win_base);
            pend = row.back > 0 || m.has_pend_win0;
        }
        if (L.mtp && !pend) return false;
        if (sv.pos + w > geo_.topk && sv.pos + w > stride) {
            if (!std::exchange(step_long_said_, true))
                std::fprintf(stderr, "[nemochonk] a chat past %lld tokens: a step of %d chats x %d tokens runs unprepared (slower)\n",
                             (long long) stride, R, w);
            return false;
        }
        for (const AttnSlot& a : row.v.attn)
            if (a.split != 0 || sv.pos + w > a.cells) return false;
    }
    if (!step_) {   // the groups of stages P2P joins, a table a card
        step_ = std::make_unique<StepRt>();
        StepRt& S = *step_;
        auto card = [&](int d) {
            for (const StepRt::Card& c : S.cards)
                if (c.dev == d) return;
            S.cards.push_back({d, {}});
        };
        for (int s = 0; s < (int) place_.stages.size(); ++s) {
            if (!s || place_.stages[(size_t) s - 1].handoff == saguaro::exec::CommKind::HostBounce) S.groups.push_back({s, s, {}, nullptr});
            StepRt::Group& g = S.groups.back();
            g.s1 = s + 1;
            g.devs.push_back(place_.stages[(size_t) s].dev);
            card(place_.stages[(size_t) s].dev);
        }
        S.max_rows = opt_.max_rows;
        S.attn_off = (size_t) (L.n_gdp * S.max_rows) * sizeof(k::step::GdpRow);
        S.pend_off = S.attn_off + (size_t) (L.n_attn * S.max_rows) * sizeof(k::step::AttnRow);
        S.bytes = S.pend_off + (size_t) S.max_rows * 2 * sizeof(void*);
        for (StepRt::Card& c : S.cards) {
            dev::OnDevice on(c.dev);
            c.tab = dev::Buf(S.bytes);
        }
        S.lanes.resize(S.groups.size());
        std::fprintf(stderr, "[nemochonk] prepared steps: %zu group(s) of cards, %s\n", S.groups.size(),
                     step_mode() == 2 ? "recorded" : "eager");
    }
    return true;
}

void NcModel::step_gdp(int blk, const float* cur, float* y, int R, int w) {
    const Weights::Blk& B = w_->blk[(size_t) blk];
    const Weights::MW& M = B.mem[0];
    const k::GdpShapes& s = geo_.gs;
    const int T = R * w;
    const int64_t C = M.Cl, h = s.h, hd = h * s.d, rhd = s.r * hd, rhv = s.r * h * s.v, hv = h * s.v;
    const auto* tab = reinterpret_cast<const k::step::GdpRow*>(step_->tab(stages_[(size_t) cur_].dev)) +
                      (size_t) B.slot * step_->max_rows;
    float *qkv = f(G_QKV, (size_t) (T * C)), *beta = f(G_BETA, (size_t) (T * s.r * h)), *alpha = f(G_ALPHA, (size_t) (T * h));
    float *gate = f(G_GATE, (size_t) (T * hv)), *q = f(G_Q, (size_t) (T * hd)), *kk = f(G_K, (size_t) (T * rhd));
    float *vv = f(G_V, (size_t) (T * rhv)), *gg = f(G_GG, (size_t) (T * h)), *o = f(G_O, (size_t) (T * hv));
    float* normed = f(G_NORMED, (size_t) (T * hv));
    if (B.sp_in) {
        float* const ys[6] = {qkv, qkv + hd, qkv + hd + rhd, beta, alpha, gate};
        const int64_t ld[6] = {C, C, C, 0, 0, 0};
        B.sp_in->run(cur, ys, ld, T);
    } else {
        const ops::MatOut outs[6] = {{&M.q, qkv, C},     {&M.kk, qkv + hd, C}, {&M.v, qkv + hd + rhd, C},
                                     {&M.beta, beta, 0}, {&M.alpha, alpha, 0}, {&M.gate, gate, 0}};
        ops::matmul_multi(outs, 6, cur, T);
    }
    const int64_t slot = layout_.gdp_elems_m + layout_.conv_elems_m;
    k::step::gdp_prep(tab, qkv, M.conv_w, q, kk, vv, beta, alpha, M.dt_bias, M.ssm_a, gg, s, R, w, (float) geo_.decay_lo,
                      geo_.decay_floor, slot, dev::stream());
    k::step::gdp_scan(tab, q, kk, vv, gg, beta, o, s, R, w, slot, dev::stream());
    k::gdp_out_norm_silu(o, gate, M.ssm_norm, normed, T, s, geo_.eps, nullptr);
    if (B.sp_o) {
        float* const ys[1] = {y};
        const int64_t ld[1] = {0};
        B.sp_o->run(normed, ys, ld, T);
    } else {
        ops::matmul(M.o, normed, y, T);
    }
}

// y null: the stores only (the MTP head's entries behind a trunk step)
void NcModel::step_attn(int blk, const float* cur, float* y, int R, int w) {
    const Weights::Blk& B = w_->blk[(size_t) blk];
    const Weights::MW& M = B.mem[0];
    const int T = R * w, nh = (int) M.hl, topk = (int) geo_.topk;
    const int64_t E = geo_.E, hd = geo_.hd, ih = geo_.ih, idim = geo_.idim;
    const auto* tab = reinterpret_cast<const k::step::AttnRow*>(step_->tab(stages_[(size_t) cur_].dev) + step_->attn_off) +
                      (size_t) B.slot * step_->max_rows;
    float *q = f(A_Q, (size_t) (T * nh * hd)), *kk = f(A_K, (size_t) (T * hd)), *vv = f(A_V, (size_t) (T * hd));
    float *ik0 = f(A_IK0, (size_t) (T * idim)), *xq = f(A_XQ, (size_t) (T * E)), *iq = f(A_IQ, (size_t) (T * ih * idim));
    float *iw = f(A_IW, (size_t) (T * ih)), *o = f(A_O, (size_t) (T * nh * hd));
    if (B.sp_in) {
        float* const ys[5] = {q, kk, vv, ik0, iw};
        const int64_t ld[5] = {0, 0, 0, 0, 0};
        B.sp_in->run(cur, ys, ld, T);
    } else if (y) {
        const ops::MatOut outs[5] = {{&M.q, q, 0}, {&M.kk, kk, 0}, {&M.v, vv, 0}, {&M.ik, ik0, 0}, {&M.iw, iw, 0}};
        ops::matmul_multi(outs, 5, cur, T);
    } else {
        const ops::MatOut outs[3] = {{&M.kk, kk, 0}, {&M.v, vv, 0}, {&M.ik, ik0, 0}};
        ops::matmul_multi(outs, 3, cur, T);
    }
    k::step::attn_store(tab, ik0, M.kn_w, M.kn_b, (float) geo_.dsa_eps, kk, vv, R, w, dev::stream());
    if (!y) return;
    dev::mark("indexer");
    ops::layer_norm_rows(cur, M.qn_w, M.qn_b, xq, T, E, geo_.dsa_eps);
    ops::matmul(M.iq, xq, iq, T);
    const size_t cap = stages_[(size_t) cur_].plan.cap[A_SCORE];
    float* score = static_cast<float*>(raw(A_SCORE, cap));
    int* picks = static_cast<int*>(raw(A_PICKS, (size_t) T * topk * sizeof(int)));
    k::step::attn_picks(tab, iq, iw, (float) (1.0 / std::sqrt((double) idim * (double) ih)), R, w, topk, score,
                        (int64_t) (cap / 4) / T, picks, f(A_MARGIN, (size_t) T), dev::stream());
    if ((size_t) T * k::step::kSplits * (size_t) nh * 258 * 4 > cap)
        throw std::runtime_error("nemochonk step: the attention's parts do not fit");
    dev::mark("attention");
    k::step::attn(tab, q, picks, R, w, topk, nh, (float) (1.0 / std::sqrt((double) hd)), score, o, dev::stream());
    if (B.sp_o) {
        float* const ys[1] = {y};
        const int64_t ld[1] = {0};
        B.sp_o->run(o, ys, ld, T);
    } else {
        ops::matmul(M.o, o, y, T);
    }
}

// The head's entries behind the step: token j of a row with h[j - 1] (the pending row before its first), into the
// head's stores; then the pending row and its window move on.
void NcModel::step_mtp(const float* h, int R, int w) {
    const Weights::Blk& B = w_->blk[(size_t) w_->mtp_blk];
    const Weights::MW& M0 = B.mem[0];
    const int64_t E = geo_.E;
    const int T = R * w;
    const size_t n = (size_t) T * E;
    float *emb = f(MT_EMB, n), *hin = f(MT_HIN, n), *e = f(MT_E, n), *hh = f(MT_HH, n), *cat = f(MT_CAT, 2 * n);
    float *x = f(MT_X, n), *cur = f(MT_CUR, n);
    void* const pt = step_->tab(stages_[(size_t) cur_].dev) + step_->pend_off;
    ops::step_pend_in(pt, h, hin, R, w, E);
    ops::step_pend_out(pt, h, hin, R, w, E);
    if (k::fuse_norm_on()) {
        ops::mtp_entry_norms(emb, hin, B.enorm, B.hnorm, geo_.eps, cat, T, E);
    } else {
        ops::rms_norm_rows(emb, B.enorm, e, T, E, geo_.eps);
        ops::rms_norm_rows(hin, B.hnorm, hh, T, E, geo_.eps);
        dev::copy2d(cat, 2 * E * 4, e, E * 4, E * 4, T);
        dev::copy2d(cat + E, 2 * E * 4, hh, E * 4, E * 4, T);
    }
    ops::matmul(B.eh, cat, x, T);
    ops::rms_norm_rows(x, M0.attn_norm, cur, T, E, geo_.eps);
    step_attn(B.index, cur, nullptr, R, w);
}

void NcModel::step_group(int gi, int R, int w, float* logits) {
    StepRt::Group& G = step_->groups[(size_t) gi];
    const int T = R * w;
    const int64_t E = geo_.E, S = geo_.S;
    const float eps = geo_.eps;
    float *st = nullptr, *mid = nullptr, *cur = nullptr, *sh = nullptr, *fin = nullptr, *y = nullptr;
    auto at = [&](int s) {
        to_stage(s);
        st = f(S_STREAMS, (size_t) (T * S * E)), mid = f(S_MID, (size_t) (T * S * E));
        cur = f(S_CUR, (size_t) (T * E)), sh = f(S_SHORT, (size_t) (T * E));
        fin = f(S_FIN, (size_t) (T * E)), y = f(S_Y, (size_t) (T * E));
    };
    at(G.s0);
    if (!gi) {
        dev::zero(mid, (size_t) (T * S * E) * 4);
        const StageRt& c = stages_[(size_t) cur_];
        k::hc_write(mid, c.zero_mix, c.ones, f(S_EMB, (size_t) (T * E)), st, T, S, E, nullptr);
    }
    int sb = G.s0;
    for (const Weights::Blk& B : w_->blk) {
        const int bs = B.mtp ? -1 : place_.stage_of_block(B.index);
        if (bs < G.s0 || bs >= G.s1) continue;
        if (bs != sb) {
            const float* src = st;
            const int sd = stages_[(size_t) cur_].dev;
            at(bs);
            dev::mark("hand-off");
            dev::peer_after(st, stages_[(size_t) cur_].dev, src, sd, (size_t) (T * S * E) * 4);
            sb = bs;
        }
        const Weights::MW& M = B.mem[0];
        dev::mark("streams + norms");
        k::hc_read_norm(st, M.attn_read, M.attn_norm, cur, T, S, E, eps, k::MmAct::None, nullptr);
        MoeJob job;
        if (B.ffn == 'm') {
            k::hc_read_norm(st, M.moe_read, M.pre_exp_norm, sh, T, S, E, eps, k::MmAct::None, nullptr);
            dev::mark("router + latent");
            moe_start(B.index, sh, T, job);
        }
        dev::mark(B.mixer == 'g' ? "recurrence" : "attention");
        if (B.mixer == 'g') step_gdp(B.index, cur, y, R, w);
        else step_attn(B.index, cur, y, R, w);
        dev::mark("streams + norms");
        k::hc_write(st, M.attn_mix, M.attn_write, y, mid, T, S, E, nullptr);
        if (B.ffn == 'n') {
            std::swap(st, mid);
            continue;
        }
        k::hc_read_norm(mid, M.ffn_read, M.ffn_norm, fin, T, S, E, eps, k::MmAct::None, nullptr);
        if (B.ffn == 'm') {
            moe_finish(B.index, fin, T, y, job);
        } else {
            dev::mark("dense ffn");
            float* up = f(S_UP, (size_t) (T * M.up.out));
            const int64_t ld0[1] = {0};
            float *const y1[1] = {up}, *const y2[1] = {y};
            if (B.sp_up) B.sp_up->run(fin, y1, ld0, T);
            else ops::matmul(M.up, fin, up, T);
            k::ffn_relu2_clamp(up, (size_t) (T * M.up.out), geo_.clamp, nullptr);
            if (B.sp_down) B.sp_down->run(up, y2, ld0, T);
            else ops::matmul(M.down, up, y, T);
        }
        dev::mark("streams + norms");
        k::hc_write(mid, M.ffn_mix, M.ffn_write, y, st, T, S, E, nullptr);
    }
    G.out = st;
    if (gi + 1 < (int) step_->groups.size()) return;
    float* h = f(S_H, (size_t) (T * E));
    k::hc_read_norm(st, w_->head_read, w_->out_norm, h, T, S, E, eps, k::MmAct::None, nullptr);
    dev::mark("head");
    head_into(h, logits, T);
    dev::mark("draft state");
    if (mtp_on_) step_mtp(h, R, w);
}

// the tables and the first group's launches
void NcModel::step_head(int lane, std::vector<Row>& rows, const int32_t* tokens, int R, int w, float* logits) {
    reserve_kernel_scratch();
    StepRt& S = *step_;
    StepRt::Lane& L = S.lanes.at((size_t) lane);
    const StateLayout& Y = layout_;
    const int64_t E = geo_.E, slot = Y.gdp_elems_m + Y.conv_elems_m;
    L.start(S.groups.size() > 1);
    L.R = R, L.w = w, L.logits = logits, L.rec = nullptr;
    L.tokens.assign(tokens, tokens + (size_t) R * w);
    L.tab.resize(S.cards.size());
    for (size_t ci = 0; ci < S.cards.size(); ++ci) {   // (addresses only: the same bytes serve every card)
        if (ci) {
            L.tab[ci] = L.tab[0];
            continue;
        }
        L.tab[0].assign(S.bytes, 0);
        char* b = L.tab[0].data();
        auto* g = reinterpret_cast<k::step::GdpRow*>(b);
        auto* a = reinterpret_cast<k::step::AttnRow*>(b + S.attn_off);
        auto** p = reinterpret_cast<float**>(b + S.pend_off);
        for (int r = 0; r < R; ++r) {
            const Row& row = rows[(size_t) r];
            for (size_t i = 0; i < row.v.gdp.size(); ++i) {
                const GdpSlot& s = row.v.gdp[i];
                const float* from = row.back >= 0 ? s.win + row.back * slot : nullptr;
                g[i * (size_t) S.max_rows + (size_t) r] = {s.state, from ? from : s.state, s.conv,
                                                           from ? from + Y.gdp_elems_m : s.conv, w > 1 ? s.win : nullptr};
            }
            for (size_t i = 0; i < row.v.attn.size(); ++i) {
                const AttnSlot& s = row.v.attn[i];
                const bool mtp = Y.mtp && i + 1 == row.v.attn.size();
                a[i * (size_t) S.max_rows + (size_t) r] = {static_cast<std::int8_t*>(s.kv), static_cast<std::int8_t*>(s.keys),
                                                           s.scales, (int) (mtp ? row.pos - 1 : row.pos), 0};
            }
            if (!Y.mtp) continue;
            p[2 * r] = row.v.mtp_h;
            p[2 * r + 1] = row.back >= 0 ? row.v.mtp_h + (size_t) (1 + row.back) * E : row.v.mtp_h;
        }
    }
    for (Row& r : rows) {
        Meta& m = *r.v.meta;
        m.win_base = w > 1 ? r.pos : -1;
        m.win_n = w > 1 ? w : 0;
        m.has_pend_win0 = m.has_pend = Y.mtp ? 1 : 0, m.rollback = 0;
        m.len = r.pos + w;
    }
    if (step_mode() == 2) {
        const StepRt::Key key{R, w, logits, step_places(), (int) k::fuse_quant_on() + 2 * (int) k::fuse_norm_on()};
        for (auto& r : S.recs)
            if (r->key == key) L.rec = r.get();
        if (!L.rec) {
            // the ones of buffers that moved go, and the one unused longest where the places are full; their replays over
            auto stale = [&](const std::unique_ptr<StepRt::Rec>& r) { return r->key.places != key.places; };
            const bool any = std::any_of(S.recs.begin(), S.recs.end(), stale);
            if (any || S.recs.size() >= StepRt::kRecs) {
                for (const StepRt::Card& c : S.cards) {
                    dev::OnDevice on(c.dev);
                    dev::sync();
                }
                if (!any) (*std::min_element(S.recs.begin(), S.recs.end(), [](const auto& x, const auto& y) { return x->used < y->used; }))->key.places = ~key.places;
                for (auto& r : S.recs)
                    if (stale(r)) {
                        for (StepRt::Lane& l : S.lanes)
                            if (l.rec == r.get()) l.rec = nullptr;
                        StepRt::drop(*r);
                    }
                std::erase_if(S.recs, stale);
            }
            S.recs.push_back(std::make_unique<StepRt::Rec>());
            L.rec = S.recs.back().get();
            L.rec->key = key;
        }
        StepRt::Rec& rec = *L.rec;
        rec.used = ++S.clock;
        if (rec.g.empty() && !rec.never) {   // (refused twice: this shape stays as it is)
            bool ok = true;
            auto room = [&] {
                std::vector<int64_t> v;
                for (const StepRt::Card& c : S.cards) {
                    size_t fr = 0, tot = 0;
                    dev::mem_info(c.dev, &fr, &tot);
                    v.push_back((int64_t) fr);
                }
                return v;
            };
            const std::vector<int64_t> before = room();
            for (size_t g = 0; g < S.groups.size() && ok; ++g) {
                dev::Prepared* p = dev::record(S.groups[g].devs, [&] { step_group((int) g, R, w, logits); });
                if (p) rec.g.push_back(p);
                else ok = false;
            }
            if (ok) {
                int n = 0;
                for (dev::Prepared* p : rec.g) n += dev::launches(p);
                std::string mb;
                const std::vector<int64_t> now = room();
                for (size_t c = 0; c < now.size(); ++c) mb += (c ? " + " : "") + std::to_string((before[c] - now[c]) >> 10);
                std::fprintf(stderr, "[nemochonk] recorded a step of %d x %d: %d launches, %s KiB on the cards (%zu kept)\n", R, w, n,
                             mb.c_str(), S.recs.size());
            }
            if (!ok) {
                StepRt::drop(rec);
                rec.never = rec.runs > 0;
            }
        }
        ++rec.runs;
    }
    step_launch(lane, 0);
}

// group g of a lane's step: its cards' tables and token rows, the crossing from the group before, the launches
void NcModel::step_launch(int lane, int gi) {
    StepRt& S = *step_;
    StepRt::Lane& L = S.lanes[(size_t) lane];
    const StepRt::Group& G = S.groups[(size_t) gi];
    const int T = L.R * L.w, last = (int) place_.stages.size() - 1;
    const int64_t E = geo_.E;
    for (size_t ci = 0; ci < S.cards.size(); ++ci) {
        if (std::find(G.devs.begin(), G.devs.end(), S.cards[ci].dev) == G.devs.end()) continue;
        dev::OnDevice on(S.cards[ci].dev);
        EmbSlot& sl = pin_slot(S.bytes);
        std::memcpy(sl.pin, L.tab[ci].data(), S.bytes);
        pin_send(sl, S.cards[ci].tab.get(), S.bytes);
    }
    if (mtp_on_ && gi + 1 == (int) S.groups.size()) {
        to_stage(last);
        embed(L.tokens.data(), T, f(MT_EMB, (size_t) (T * E)));
    }
    to_stage(G.s0);
    if (!gi) embed(L.tokens.data(), T, f(S_EMB, (size_t) (T * E)));
    else   // over the sockets
        handoffs_[(size_t) G.s0 - 1][0]->move(f(S_STREAMS, (size_t) (T * geo_.S * E)), S.groups[(size_t) gi - 1].out,
                                              (size_t) (T * geo_.S * E) * 4);
    if (L.rec && !L.rec->g.empty() && L.rec->key.places == step_places()) dev::replay(L.rec->g[(size_t) gi]);
    else step_group(gi, L.R, L.w, L.logits);
    if (gi + 1 == (int) S.groups.size()) {
        to_stage(last);
        if (!L.done) L.done = dev::event_new(dev::current_device());
        dev::event_record(L.done);
    }
}

void NcModel::step_tails() {   // whatever a step under way still has to launch
    if (!step_) return;
    lanes_tails(step_->lanes, [&](size_t l) {
        for (int g = 1; g < (int) step_->groups.size(); ++g) step_launch((int) l, g);
    });
}

int NcModel::lanes() const {
    if (!step_mode() || !dev::on_device() || tp_w_ != 1) return 1;
    int n = 1;
    for (size_t s = 1; s < place_.stages.size(); ++s) n += place_.stages[s - 1].handoff == saguaro::exec::CommKind::HostBounce;
    return n;
}

sm::Status NcModel::begin(int lane, const sm::Step& step, sm::StepOut& out) {
    const int R = step.shape.rows, w = step.shape.width;
    if (!bound_ || R <= 0 || w <= 0 || (int) step.rows.size() != R || step.tokens.size() != (size_t) R * w ||
        out.logits.width != w || out.logits.n_rows < R || !out.logits.rows || out.logits.vocab != geo_.V ||
        (layout_.windows && w > layout_.max_window))
        return decode(step, out);   // (names what is wrong)
    try {
        stepped_ = true;
        step_tails();
        stage_scratch(&step.scratch);
        std::vector<Row> rows((size_t) R);
        for (int r = 0; r < R; ++r)
            for (int q = 0; q < r; ++q)
                if (step.rows[(size_t) r].conv == step.rows[(size_t) q].conv)
                    return sm::Status::fail("nemochonk: one conversation twice in a step");
        if (!step_begin(step, rows) || lane >= (int) step_->lanes.size()) return decode(step, out);
        bool alone = true;
        for (const StepRt::Lane& l : step_->lanes) alone &= !l.active;
        step_head(lane, rows, step.tokens.data(), R, w, const_cast<float*>(out.logits.rows));
        if (alone) step_tails();
        return {};
    } catch (const std::exception& e) {
        if (step_ && lane < (int) step_->lanes.size()) step_->lanes[(size_t) lane].drop();
        return sm::Status::fail(std::string("nemochonk step: ") + e.what());
    }
}

bool NcModel::landed(int lane) {
    if (!step_ || lane >= (int) step_->lanes.size()) return true;
    const StepRt::Lane& L = step_->lanes[(size_t) lane];
    return lane_landed(L, [&] { return dev::event_done(L.done); });
}

sm::Status NcModel::finish(int lane) {
    try {
        if (!step_ || lane >= (int) step_->lanes.size() || !step_->lanes[(size_t) lane].active) {
            if (dev::on_device()) {   // the general walk's step: its last card's launches
                dev::OnDevice on(place_.head_dev());
                dev::sync();
            }
            return {};
        }
        StepRt::Lane& L = step_->lanes[(size_t) lane];
        if (L.tail) step_tails();
        const std::string err = lane_finish(L, [&] { dev::event_host_wait(L.done); });
        return err.empty() ? sm::Status{} : sm::Status::fail("nemochonk step: " + err);
    } catch (const std::exception& e) {
        return sm::Status::fail(std::string("nemochonk step: ") + e.what());
    }
}
