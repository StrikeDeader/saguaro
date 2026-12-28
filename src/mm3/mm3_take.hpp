// mm3_take.hpp - which resident experts leave a GPU for the bytes asked of it (Impl::ctx_take), and the checks of a caller's
// caches (Model::set_host_kv).  No GPU header.
#pragma once

#include "mm3_model.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace mm3 {

struct ColdExpert {
    uint32_t n;   // its routings
    int li, e;
};
struct TakeLayer {
    size_t blob = 0, mapped = 0;   // an expert's bytes, its region's mapped bytes
    size_t held = 0, keep = 1;     // its resident experts, and those that stay
};
struct Take {
    std::map<int, std::vector<int>> pick;   // a layer's experts that leave
    size_t freed = 0;                       // the bytes their regions' tails give
    bool go = false;                        // whether they leave: enough was found, or (partial) anything was
};

/// The coldest of c, each layer keeping its `keep`, until the regions' tails give `bytes` (or no expert may leave).
/// round(li, b): b in the region's granules.  partial: less than `bytes` is given too, and the experts whose leaving
/// frees nothing stay.
template <class Round>
Take pick_cold(std::vector<ColdExpert> c, const std::map<int, TakeLayer>& layers, size_t bytes, bool partial, Round round) {
    std::stable_sort(c.begin(), c.end(), [](const ColdExpert& a, const ColdExpert& b) { return a.n < b.n; });
    const auto freed_of = [&](int li, size_t k) {
        const TakeLayer& l = layers.at(li);
        return l.mapped - std::min(l.mapped, round(li, (l.held - k) * l.blob));
    };
    Take t;
    for (const ColdExpert& x : c) {
        if (t.freed >= bytes) break;
        const TakeLayer& l = layers.at(x.li);
        std::vector<int>& v = t.pick[x.li];
        if (l.held - v.size() <= l.keep) continue;
        const size_t before = freed_of(x.li, v.size());
        v.push_back(x.e);
        t.freed += freed_of(x.li, v.size()) - before;
    }
    t.go = partial ? t.freed > 0 : t.freed >= bytes;
    if (partial)
        for (auto& kv : t.pick)
            while (!kv.second.empty() && freed_of(kv.first, kv.second.size()) == freed_of(kv.first, kv.second.size() - 1))
                kv.second.pop_back();
    return t;
}

/// Why the n layers' caches cannot be a sequence's (empty: they can).  k16 / v16: a BF16 K / V cache.
inline std::string host_kv_fault(const HostKv* layers, size_t n, bool k16, bool v16) {
    for (size_t li = 0; li < n; ++li) {
        const HostKv& h = layers[li];
        if (h.split > 0 && (k16 || v16 || !h.hkc || !h.hks || !h.hvc || !h.hvs))
            return "layer " + std::to_string(li) + " has no host rows below position " + std::to_string(h.split);
        if (h.kc == nullptr || h.vc == nullptr || h.ic == nullptr || (!k16 && h.ks == nullptr) || (!v16 && h.vs == nullptr))
            return "layer " + std::to_string(li) + " has no memory for its caches";
    }
    return {};
}

}  // namespace mm3
