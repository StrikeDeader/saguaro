// src/spec/draft_glue.cpp - see include/saguaro_qfn/spec/draft_glue.hpp (P4 item 1's first unit: the spec/ slice moved
// verbatim out of engines/qfn/src/program/generate.cpp's file scope).
#include "saguaro_qfn/spec/draft_glue.hpp"

#include "saguaro_qfn/core/compiled_geo.hpp"   // geo::kQwen4, set at load (select_geometry_for_file)
#include "saguaro_qfn/spec/draft_source.hpp"   // extra_draft_sources()'s registry

#include <algorithm>
#include <vector>

namespace strata::spec {

std::string df2_vram_note(const std::string& e) {
    return "saguaro generate: --draft dflash2: " + e + ". " +
        (strata::geo::kQwen4
            ? "The Qwen4 DFlash2 drafter is smaller than Flash-Next's (the pack 0.4 GiB as Q4_0 or 0.22 GiB with the Q4_0 "
              "selector, its K/V ring 0.02 GiB, and the block buffers scale with the smaller widths); the Flash-Next "
              "--vram-reserve-mib 1900 advice is conservative here - a smaller reserve, or a smaller --max-context, usually keeps it. "
              "The MTP drafts instead.\n"
            : "It needs about 1.2 GiB of VRAM in all (the pack 0.76 GiB, buffers and K/V ring 0.25 GiB, a draft head 0.2 GiB); "
              "--vram-reserve-mib 1900 keeps it (the expert cache gives up about 2.5% of its experts to the CPU), or a smaller "
              "--max-context. The MTP drafts instead.\n");
}

int chain_tail(const SuffixDrafter& sfx, const int32_t* pending, int n_pending, std::vector<int32_t>& tail) {
    const std::vector<int32_t>& h = sfx.history();
    const int keep = std::max(0, std::min((int) h.size(), 64 - n_pending));
    tail.assign(h.end() - keep, h.end());
    tail.insert(tail.end(), pending, pending + n_pending);
    return (int) tail.size();
}

void extra_sources_reset() {
    for (auto& src : strata::spec::extra_draft_sources()) src->reset();
}
void extra_sources_append(const int32_t* t, size_t n) {
    for (auto& src : strata::spec::extra_draft_sources()) src->append(t, n);
}

}  // namespace strata::spec