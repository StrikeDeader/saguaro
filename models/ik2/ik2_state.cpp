// models/ik2/ik2_state.cpp - the conversation's parts as the engine's visits (ik2_spec.hpp's layout). No device.
#include "ik2/ik2_model.hpp"

namespace saguaro::model::ik2 {

std::vector<::ik2::host::VisitState> visit_states(const Geometry& g, int tp, int64_t ctx, const KvView& kv, int64_t need,
                                                  std::string& err) {
    std::vector<::ik2::host::VisitState> out;
    const auto& c = g.c;
    const uint64_t KD = (uint64_t) (c.KV / tp) * c.D, C = c.C, row = KD * (uint64_t) kv_value_bytes();
    const int64_t ring = ring_rows(g, ctx);
    auto fail = [&](const std::string& m) {
        err = "ik2: " + m;
        out.clear();
        return out;
    };
    if (kv.parts.size() != (size_t) (tp * kPartsPerMember)) return fail("the conversation does not have this layout's state parts");
    for (int m = 0; m < tp; ++m) {
        const PartView& kg = kv.parts[(size_t) (m * kPartsPerMember)];
        const PartView& kr = kv.parts[(size_t) (m * kPartsPerMember + 1)];
        const PartView& ch = kv.parts[(size_t) (m * kPartsPerMember + 2)];
        if (kg.split != 0) return fail("K/V rows in host memory are not read on the host path yet");
        for (const PartView* p : {&kg, &kr, &ch})
            if (p->vram.dev != m) return fail("a state part of member " + std::to_string(m) + " is not on its card");
        if (need > kg.vram.cells || kg.vram.bytes < 2 * (uint64_t) g.n_full * (uint64_t) kg.vram.cells * row)
            return fail("the K/V holds " + std::to_string(kg.vram.cells) + " positions, " + std::to_string(need) + " needed");
        if (kr.vram.bytes < 2 * (uint64_t) g.n_slide * (uint64_t) ring * row || ch.vram.bytes < (uint64_t) c.n_visit * 24 * (KD + C))
            return fail("a fixed state part is smaller than declared");
        uint8_t* full = (uint8_t*) kg.vram.base;
        uint8_t* slide = (uint8_t*) kr.vram.base;
        float* hist = (float*) ch.vram.base;
        for (int v = 0; v < c.n_visit; ++v) {
            ::ik2::host::VisitState s;
            uint8_t*& at = g.sliding(v) ? slide : full;
            s.cap = (int) (g.sliding(v) ? ring : kg.vram.cells);
            s.k = at, at += (uint64_t) s.cap * row;
            s.v = at, at += (uint64_t) s.cap * row;
            s.h_k = hist, hist += 3 * KD;
            s.h_v = hist, hist += 3 * KD;
            s.h_attn = hist, hist += 3 * C;
            s.h_mlp = hist, hist += 3 * C;
            out.push_back(s);
        }
    }
    return out;
}

}  // namespace saguaro::model::ik2
