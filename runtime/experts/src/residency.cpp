// runtime/experts/src/residency.cpp - experts::Residency's implementation (the header's contract).  Pure
// host policy: no device call, no engine, no threading of its own (the engine calls it from its residency
// thread, ARCH 2.1).  Every decision is a total order over (heat, saved rank, layer, expert), so the same
// input gives the same placement; every mover failure changes nothing and the policy moves on.
#include "saguaro/experts/residency.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace saguaro::experts {

namespace {

// One candidate pair in a decision's order: heat first (the engines' rule), then the saved rank (the
// profile fill's tie-break), then the pair's flat index - a total order, so std::sort's stability is
// not load-bearing and the result never depends on the input's order beyond its values.
struct Cand {
    int64_t k = 0;
    int64_t layer = 0, expert = 0;
    double heat = 0;
    int64_t rank = 0;
};

bool hotter(const Cand& a, const Cand& b) {   // hottest first
    if (a.heat != b.heat) return a.heat > b.heat;
    if (a.rank != b.rank) return a.rank < b.rank;
    return a.k < b.k;
}

bool colder(const Cand& a, const Cand& b) {   // coldest first
    if (a.heat != b.heat) return a.heat < b.heat;
    return a.k < b.k;
}

}  // namespace

Residency::Residency(const Facts& facts, Usage usage) : facts_(facts), usage_(std::move(usage)) {
    // Refuse malformed input rather than run on it: home_of() indexes layer_card and heat() indexes
    // saved/live unchecked, so a wrong-sized layer_card or a wrong-length count vector is UB, and the
    // usage's dimensions must be the geometry's (the engines' counts are the model's).
    if (!facts_.valid() || !usage_.valid() || usage_.n_layers != facts_.geo.n_layers ||
        usage_.n_expert != facts_.geo.n_expert)
        throw std::invalid_argument("Residency: malformed Facts or Usage (Facts::valid / Usage::valid must "
                                    "hold, and the usage's dimensions must be the geometry's)");
    const int64_t n = facts_.geo.valid() ? facts_.geo.n() : 0;
    tier_.assign((size_t) n, Tier::File);
    card_.assign((size_t) n, -1);
    slot_.assign((size_t) n, -1);
    pin_.assign((size_t) n, 0);
    resv_of_.assign((size_t) n, -1);
    used_.assign(facts_.cards.size(), 0);
    slot_free_.resize(facts_.cards.size());
    slot_owner_.resize(facts_.cards.size());
    for (size_t c = 0; c < facts_.cards.size(); ++c) {
        slot_free_[c].assign(facts_.cards[c].slots(), 1);
        slot_owner_[c].assign(facts_.cards[c].slots(), -1);
    }
    for (const PairShare& p : facts_.pairs) {
        Resv r;
        r.owner = p.owner;
        r.partner = p.partner;
        const double room = (double) facts_.cards[(size_t) p.partner].room();
        r.cap = (uint64_t) std::floor(p.share * room);
        r.used = 0;
        resv_.push_back(r);
    }
    given_.resize(facts_.cards.size());
    rank_pos_.assign((size_t) n, std::numeric_limits<int64_t>::max());
    if (usage_.n_layers == facts_.geo.n_layers && usage_.n_expert == facts_.geo.n_expert) {
        for (size_t i = 0; i < usage_.ranked.size(); ++i) {
            const auto [l, e] = usage_.ranked[i];
            if (l < 0 || l >= facts_.geo.n_layers || e < 0 || e >= facts_.geo.n_expert) continue;
            int64_t& pos = rank_pos_[(size_t) (l * facts_.geo.n_expert + e)];
            if (pos == std::numeric_limits<int64_t>::max()) pos = (int64_t) i;
        }
    }
}

int Residency::card_index_of(int dev) const {
    for (size_t c = 0; c < facts_.cards.size(); ++c)
        if (facts_.cards[c].dev == dev) return (int) c;
    return -1;
}

uint64_t Residency::bytes_of(int64_t layer) const {
    const uint64_t b = facts_.geo.bytes(layer);
    return b ? b : 1;   // an unnamed geometry accounts at one byte a pair (the placement is still decided)
}

bool Residency::eligible(int card, int64_t layer) const {
    const int home = facts_.home_of(layer);
    if (home < 0) return true;   // no layer split: any card may hold it
    if (card == home) return true;
    for (const Resv& r : resv_)
        if (r.owner == home && r.partner == card) return true;
    return false;
}

int Residency::find_slot(int card, uint64_t bytes) const {
    if (card < 0 || card >= (int) facts_.cards.size()) return -1;
    const auto& sizes = facts_.cards[(size_t) card].slot_bytes;
    int best = -1;
    for (size_t s = 0; s < sizes.size(); ++s) {
        if (!slot_free_[(size_t) card][s] || sizes[s] < bytes) continue;
        if (best < 0 || sizes[s] < sizes[(size_t) best] || (sizes[s] == sizes[(size_t) best] && s < (size_t) best))
            best = (int) s;
    }
    return best;
}

bool Residency::try_card(int64_t l, int64_t e, int card, Mover& mover) {
    const int64_t k = l * facts_.geo.n_expert + e;
    const uint64_t bytes = bytes_of(l);
    const int s = find_slot(card, bytes);
    if (s < 0) return false;
    // A reservation's cap: a partner card holds the owner's experts only inside its share.
    int used_resv = -1;
    const int home = facts_.home_of(l);
    if (home >= 0 && card != home) {
        for (size_t i = 0; i < resv_.size(); ++i)
            if (resv_[i].owner == home && resv_[i].partner == card) {
                if (resv_[i].used + bytes > resv_[i].cap) return false;
                used_resv = (int) i;
                break;
            }
        if (used_resv < 0) return false;
    }
    if (!mover.upload(l, e, card)) return false;   // a failed move changes nothing
    slot_free_[(size_t) card][(size_t) s] = 0;
    slot_owner_[(size_t) card][(size_t) s] = k;
    slot_[(size_t) k] = s;
    card_[(size_t) k] = card;
    tier_[(size_t) k] = Tier::Vram;
    used_[(size_t) card] += bytes;
    resv_of_[(size_t) k] = used_resv;
    if (used_resv >= 0) resv_[(size_t) used_resv].used += bytes;
    ++st_.uploads;
    return true;
}

bool Residency::place(int64_t l, int64_t e, Mover& mover) {
    const int64_t k = l * facts_.geo.n_expert + e;
    const uint64_t bytes = bytes_of(l);
    const int home = facts_.home_of(l);
    // The home card first, then the pair partners in card order (deterministic): the first card with a
    // fitting free slot (and, for a partner, reservation room) takes it.
    if (home >= 0 && try_card(l, e, home, mover)) return true;
    for (size_t c = 0; c < facts_.cards.size(); ++c) {
        if ((int) c == home) continue;
        if (!eligible((int) c, l)) continue;
        if (try_card(l, e, (int) c, mover)) return true;
    }
    // No card: the RAM tier within its budget, else the file tier.
    if (facts_.ram_budget && ram_used_ + bytes <= facts_.ram_budget) {
        if (mover.upload(l, e, kRamTier)) {
            tier_[(size_t) k] = Tier::Ram;
            card_[(size_t) k] = -1;
            ram_used_ += bytes;
            ++st_.uploads;
            return true;
        }
    }
    tier_[(size_t) k] = Tier::File;
    card_[(size_t) k] = -1;
    return false;
}

void Residency::release(int64_t l, int64_t e) {
    const int64_t k = l * facts_.geo.n_expert + e;
    const uint64_t bytes = bytes_of(l);
    if (tier_[(size_t) k] == Tier::Vram) {
        const int c = card_[(size_t) k];
        const int s = slot_[(size_t) k];
        if (c >= 0 && s >= 0) {
            slot_free_[(size_t) c][(size_t) s] = 1;
            slot_owner_[(size_t) c][(size_t) s] = -1;
        }
        used_[(size_t) c] = used_[(size_t) c] > bytes ? used_[(size_t) c] - bytes : 0;
        if (resv_of_[(size_t) k] >= 0) {
            Resv& r = resv_[(size_t) resv_of_[(size_t) k]];
            r.used = r.used > bytes ? r.used - bytes : 0;
        }
        resv_of_[(size_t) k] = -1;
        ++st_.drops;
    } else if (tier_[(size_t) k] == Tier::Ram) {
        ram_used_ = ram_used_ > bytes ? ram_used_ - bytes : 0;
    }
    tier_[(size_t) k] = Tier::File;
    card_[(size_t) k] = -1;
    slot_[(size_t) k] = -1;
}

void Residency::note_routing(int64_t layer, const int32_t* experts, int64_t n) {
    if (layer < 0 || layer >= facts_.geo.n_layers || experts == nullptr) return;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = experts[i];
        if (e < 0 || e >= facts_.geo.n_expert) continue;
        usage_.note(layer, e);
    }
}

void Residency::place_at_load(Mover& mover) {
    const int64_t n = facts_.geo.n();
    std::vector<Cand> cands;
    cands.reserve((size_t) n);
    for (int64_t l = 0; l < facts_.geo.n_layers; ++l)
        for (int64_t e = 0; e < facts_.geo.n_expert; ++e) {
            const int64_t k = l * facts_.geo.n_expert + e;
            cands.push_back({k, l, e, usage_.heat(l, e), rank_pos_[(size_t) k]});
        }
    std::sort(cands.begin(), cands.end(), hotter);
    for (const Cand& c : cands) place(c.layer, c.expert, mover);
}

void Residency::pin_step(const std::pair<int32_t, int32_t>* pairs, int64_t n) {
    std::fill(pin_.begin(), pin_.end(), 0);
    if (pairs == nullptr) return;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t l = pairs[i].first, e = pairs[i].second;
        if (l < 0 || l >= facts_.geo.n_layers || e < 0 || e >= facts_.geo.n_expert) continue;
        pin_[(size_t) (l * facts_.geo.n_expert + e)] = 1;
    }
}

void Residency::unpin_step() { std::fill(pin_.begin(), pin_.end(), 0); }

bool Residency::pinned(int64_t l, int64_t e) const {
    if (l < 0 || l >= facts_.geo.n_layers || e < 0 || e >= facts_.geo.n_expert) return false;
    return pin_[(size_t) (l * facts_.geo.n_expert + e)] != 0;
}

Plan Residency::step_plan(Mover& mover, uint64_t budget) {
    Plan plan;
    std::vector<Cand> misses;
    for (int64_t l = 0; l < facts_.geo.n_layers; ++l)
        for (int64_t e = 0; e < facts_.geo.n_expert; ++e) {
            const int64_t k = l * facts_.geo.n_expert + e;
            if (tier_[(size_t) k] == Tier::Vram || pin_[(size_t) k]) continue;
            const double h = usage_.heat(l, e);
            if (h <= 0) continue;   // the engines' adaptive rounds swap the ROUTED misses; a cold pair waits for the fill
            misses.push_back({k, l, e, h, rank_pos_[(size_t) k]});
        }
    std::sort(misses.begin(), misses.end(), hotter);
    uint64_t spent = 0;
    for (const Cand& m : misses) {
        const uint64_t bytes = bytes_of(m.layer);
        if (spent + bytes > budget) continue;   // one too big for what is left does not stop the scan (ep_select_pool's shape)
        // A free slot on an eligible card: the home first, then the partners in card order.
        bool done = false;
        const int home = facts_.home_of(m.layer);
        if (home >= 0) done = try_card(m.layer, m.expert, home, mover);
        if (!done)
            for (size_t c = 0; c < facts_.cards.size() && !done; ++c) {
                if ((int) c == home || !eligible((int) c, m.layer)) continue;
                done = try_card(m.layer, m.expert, (int) c, mover);
            }
        if (done) {
            plan.bring_in.push_back({(int32_t) m.layer, (int32_t) m.expert});
            spent += bytes;
            continue;
        }
        // No free slot: swap with the coldest unpinned resident on an eligible card, behind the gain
        // guard (QFN's --adapt-min-gain shape; strictly hotter at swap_gain 1.0 - nemochonk's rule).
        int64_t coldest_k = -1;
        int coldest_card = -1;
        double coldest_heat = 0;
        for (size_t c = 0; c < facts_.cards.size(); ++c) {
            if (!eligible((int) c, m.layer)) continue;
            for (int64_t s = 0; s < (int64_t) slot_owner_[c].size(); ++s) {
                const int64_t k = slot_owner_[c][(size_t) s];
                if (k < 0 || pin_[(size_t) k]) continue;
                const int64_t l = k / facts_.geo.n_expert, e = k % facts_.geo.n_expert;
                const double h = usage_.heat(l, e);
                if (coldest_k < 0 || h < coldest_heat || (h == coldest_heat && k < coldest_k)) {
                    coldest_k = k;
                    coldest_card = (int) c;
                    coldest_heat = h;
                }
            }
        }
        if (coldest_k < 0) continue;
        if (!(m.heat > swap_gain * coldest_heat)) continue;
        const int64_t cl = coldest_k / facts_.geo.n_expert, ce = coldest_k % facts_.geo.n_expert;
        if (!mover.drop(cl, ce)) continue;
        release(cl, ce);
        if (!try_card(m.layer, m.expert, coldest_card, mover)) {   // the freed slot did not fit: put the drop back's cost on us
            // The coldest is already dropped and released; re-place it where it was only if it still fits,
            // else it falls to the file tier - the mover's drop already ran, so the table follows.
            place(cl, ce, mover);
            continue;
        }
        plan.bring_in.push_back({(int32_t) m.layer, (int32_t) m.expert});
        plan.drop.push_back({(int32_t) cl, (int32_t) ce});
        spent += bytes;
        ++st_.swaps;
    }
    plan.bring_bytes = spent;
    return plan;
}

GiveResult Residency::give_up(int card, uint64_t want, Mover& mover) {
    GiveResult res;
    res.wanted = want;
    if (card < 0 || card >= (int) facts_.cards.size() || want == 0) return res;
    std::vector<Cand> residents;
    for (int64_t l = 0; l < facts_.geo.n_layers; ++l)
        for (int64_t e = 0; e < facts_.geo.n_expert; ++e) {
            const int64_t k = l * facts_.geo.n_expert + e;
            if (tier_[(size_t) k] != Tier::Vram || card_[(size_t) k] != card || pin_[(size_t) k]) continue;
            residents.push_back({k, l, e, usage_.heat(l, e), rank_pos_[(size_t) k]});
        }
    std::sort(residents.begin(), residents.end(), colder);
    for (const Cand& c : residents) {
        if (res.freed >= want) break;
        if (!mover.drop(c.layer, c.expert)) continue;   // a failed drop changes nothing; the next coldest goes
        const uint64_t bytes = bytes_of(c.layer);
        release(c.layer, c.expert);
        res.freed += bytes;
        res.given.push_back({(int32_t) c.layer, (int32_t) c.expert});
        given_[(size_t) card].push_back({(int32_t) c.layer, (int32_t) c.expert});
    }
    st_.gave_bytes += res.freed;
    return res;
}

std::vector<std::pair<int32_t, int32_t>> Residency::take_back_order(int card) const {
    std::vector<Cand> order;
    if (card < 0 || card >= (int) facts_.cards.size()) return {};
    for (const auto& [l32, e32] : given_[(size_t) card]) {
        const int64_t l = l32, e = e32;
        if (l < 0 || l >= facts_.geo.n_layers || e < 0 || e >= facts_.geo.n_expert) continue;
        order.push_back({l * facts_.geo.n_expert + e, l, e, usage_.heat(l, e), rank_pos_[(size_t) (l * facts_.geo.n_expert + e)]});
    }
    std::sort(order.begin(), order.end(), hotter);
    std::vector<std::pair<int32_t, int32_t>> out;
    out.reserve(order.size());
    for (const Cand& c : order) out.push_back({(int32_t) c.layer, (int32_t) c.expert});
    return out;
}

uint64_t Residency::take_back(int card, uint64_t want, Mover& mover) {
    if (card < 0 || card >= (int) facts_.cards.size() || want == 0) return 0;
    const std::vector<std::pair<int32_t, int32_t>> order = take_back_order(card);
    uint64_t taken = 0;
    std::vector<std::pair<int32_t, int32_t>> still;
    for (const auto& [l32, e32] : order) {
        const int64_t l = l32, e = e32;
        const uint64_t bytes = bytes_of(l);
        if (taken + bytes > want || tier_[(size_t) (l * facts_.geo.n_expert + e)] == Tier::Vram) {
            still.push_back({l32, e32});
            continue;
        }
        if (!try_card(l, e, card, mover)) {
            still.push_back({l32, e32});
            continue;
        }
        taken += bytes;
    }
    given_[(size_t) card] = std::move(still);
    st_.took_bytes += taken;
    return taken;
}

Tier Residency::serve(int64_t layer, int64_t expert, Mover& mover) {
    if (layer < 0 || layer >= facts_.geo.n_layers || expert < 0 || expert >= facts_.geo.n_expert) return Tier::File;
    const int64_t k = layer * facts_.geo.n_expert + expert;
    if (tier_[(size_t) k] == Tier::Vram) {
        ++st_.vram_hits;
        return Tier::Vram;
    }
    mover.compute_on_cpu(layer, expert);
    if (tier_[(size_t) k] == Tier::Ram) ++st_.ram_hits;
    else ++st_.file_reads;
    return tier_[(size_t) k];
}

Tier Residency::tier(int64_t l, int64_t e) const {
    if (l < 0 || l >= facts_.geo.n_layers || e < 0 || e >= facts_.geo.n_expert) return Tier::File;
    return tier_[(size_t) (l * facts_.geo.n_expert + e)];
}

int Residency::card_of(int64_t l, int64_t e) const {
    if (l < 0 || l >= facts_.geo.n_layers || e < 0 || e >= facts_.geo.n_expert) return -1;
    return card_[(size_t) (l * facts_.geo.n_expert + e)];
}

uint64_t Residency::vram_bytes(int card) const {
    if (card < 0 || card >= (int) used_.size()) return 0;
    return used_[(size_t) card];
}

uint64_t Residency::ram_bytes() const { return ram_used_; }

// ---- the engines' profile file formats (the plan's rule 5) ------------------------------------------

bool read_strp_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                       std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "read_strp_profile: cannot open " + path;
        return false;
    }
    char magic[4] = {0, 0, 0, 0};
    uint32_t hdr[5] = {0, 0, 0, 0, 0};
    if (std::fread(magic, 1, 4, f) != 4 || std::fread(hdr, 4, 5, f) != 5) {
        std::fclose(f);
        err = "read_strp_profile: " + path + " is too short to hold a header";
        return false;
    }
    if (std::memcmp(magic, "STRP", 4) != 0) {
        std::fclose(f);
        err = "read_strp_profile: " + path + " does not start with STRP";
        return false;
    }
    const uint32_t version = hdr[0], nl = hdr[1], ne = hdr[2], want = hdr[3], n_ranked = hdr[4];
    if (version != 1) {
        std::fclose(f);
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "read_strp_profile: %s is a version %u profile but this reader reads version 1 - it was "
                      "written by a different release's tools/make_profile.py or --expert-profile-save",
                      path.c_str(), version);
        err = buf;
        return false;
    }
    if ((int64_t) nl != n_layers || (int64_t) ne != n_expert) {
        std::fclose(f);
        char buf[256];
        std::snprintf(buf, sizeof buf, "read_strp_profile: %s is %ux%u but this model is %lldx%lld - it is a "
                                       "profile for a different artifact",
                      path.c_str(), nl, ne, (long long) n_layers, (long long) n_expert);
        err = buf;
        return false;
    }
    if (n_ranked > want) {
        std::fclose(f);
        err = "read_strp_profile: the header claims more ranked pairs than slots";
        return false;
    }
    ranked.assign(n_ranked, {0, 0});
    std::vector<uint16_t> raw((size_t) n_ranked * 2);
    if (n_ranked > 0 && std::fread(raw.data(), 2, (size_t) n_ranked * 2, f) != (size_t) n_ranked * 2) {
        std::fclose(f);
        err = "read_strp_profile: the ranked list is truncated";
        return false;
    }
    std::fclose(f);
    for (uint32_t i = 0; i < n_ranked; ++i) {
        const int32_t l = (int32_t) raw[(size_t) i * 2], e = (int32_t) raw[(size_t) i * 2 + 1];
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "read_strp_profile: pair %u is (layer %d, expert %d), out of range", i, l, e);
            err = buf;
            return false;
        }
        ranked[(size_t) i] = {l, e};
    }
    slots = (int64_t) want;
    return true;
}

bool read_raw_counts(const std::string& path, int64_t n_layers, int64_t n_expert,
                     std::vector<double>& counts, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "read_raw_counts: cannot open " + path;
        return false;
    }
    const size_t n = (size_t) (n_layers * n_expert);
    std::vector<uint32_t> raw(n);
    f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) (n * sizeof(uint32_t)));
    if ((size_t) f.gcount() != n * sizeof(uint32_t)) {
        err = "read_raw_counts: " + path + " holds " + std::to_string(f.gcount() / sizeof(uint32_t)) +
              " counts, this model takes " + std::to_string(n);
        return false;
    }
    counts.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) counts[i] = (double) raw[i];
    return true;
}

bool read_nc_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                     std::vector<double>& counts, std::string& err) {
    std::ifstream f(path);
    if (!f) {
        err = "read_nc_profile: cannot open " + path;
        return false;
    }
    std::string head;
    if (!std::getline(f, head) || head != "nemochonk-expert-profile 1") {
        err = "read_nc_profile: " + path + " does not start with \"nemochonk-expert-profile 1\"";
        return false;
    }
    counts.assign((size_t) (n_layers * n_expert), 0.0);
    int64_t l;
    int64_t e;
    double c;
    while (f >> l >> e >> c) {   // the engine's reader stops at the first malformed line and keeps what it parsed
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) continue;
        counts[(size_t) (l * n_expert + e)] += c;
    }
    return true;
}

bool read_glm_counts(const std::string& path, int64_t n_layers, int64_t n_expert,
                     std::vector<double>& counts, std::string& err) {
    std::ifstream f(path);
    if (!f) {
        err = "read_glm_counts: cannot open " + path;
        return false;
    }
    counts.assign((size_t) (n_layers * n_expert), 0.0);
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        int64_t layer;
        if (!(is >> layer)) continue;
        if (line[0] == '#') continue;
        if (layer < 0 || layer >= n_layers) continue;
        std::vector<std::string> toks;
        std::string t;
        while (is >> t) toks.push_back(t);
        bool colon = false;
        for (const std::string& x : toks)
            if (x.find(':') != std::string::npos) colon = true;
        if (colon) {   // "layer e:count ..." (a usage file)
            for (const std::string& x : toks) {
                const size_t c = x.find(':');
                if (c == std::string::npos) continue;
                const int64_t e = std::atoll(x.substr(0, c).c_str());
                const double v = std::atof(x.c_str() + c + 1);
                if (e >= 0 && e < n_expert && v > 0) counts[(size_t) (layer * n_expert + e)] += v;
            }
        } else if (toks.size() == 1) {   // "layer expert" (one route a line)
            const int64_t e = std::atoll(toks[0].c_str());
            if (e >= 0 && e < n_expert) counts[(size_t) (layer * n_expert + e)] += 1.0;
        } else {   // "layer c0 c1 ... cN" (a pack's expert_counts.txt)
            size_t i = 0;
            for (const std::string& x : toks) {
                if ((int64_t) i >= n_expert) break;
                const double v = std::atof(x.c_str());
                counts[(size_t) (layer * n_expert + i)] += v > 0 ? v : 0.0;
                ++i;
            }
        }
    }
    return true;
}

bool read_routing_trace(const std::string& path, int64_t n_layers, int64_t n_expert,
                        std::vector<double>& counts, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "read_routing_trace: cannot open " + path;
        return false;
    }
    counts.assign((size_t) (n_layers * n_expert), 0.0);
    std::vector<uint8_t> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t off = 0;
    auto i32 = [&](size_t at) {
        int32_t v;
        std::memcpy(&v, blob.data() + at, 4);
        return v;
    };
    while (off + 8 <= blob.size()) {
        const int32_t layer = i32(off);
        const int32_t k = i32(off + 4);
        off += 8;
        if (k < 0 || off + (size_t) 8 * (size_t) k > blob.size()) break;   // a record cut short: the engine was stopped mid-write
        for (int32_t i = 0; i < k; ++i) {
            // The k ids are consecutive int32 (generate.cpp:1617, glm_fast_path.cu:5257), then the k float
            // weights follow and are passed over - the record is 8 + 8k bytes, not k interleaved pairs.
            const int32_t e = i32(off + (size_t) 4 * (size_t) i);
            if (layer >= 0 && layer < n_layers && e >= 0 && e < n_expert) counts[(size_t) (layer * n_expert + e)] += 1.0;
        }
        off += (size_t) 8 * (size_t) k;
    }
    return true;
}

}  // namespace saguaro::experts