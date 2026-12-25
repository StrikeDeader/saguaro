// models/glimmer/register.cpp - the Muse Glimmer family's registration (ARCH 3: "models/<family>/
// register.cpp"; PLAN-glimmer GL1.1): the family's describe() and factory in the registry.  The engine
// path calls it: the model host routes the "muse-glimmer" architecture here (app/model_host/
// host_main.cpp's kArchFamily), and the placement is GL1.2's (place_config below, over the config's
// device set - glm_place.hpp).
#include "saguaro/model/model.hpp"

#include "glm_model.hpp"
#include "glm_spec.hpp"

namespace saguaro::model::glimmer {

// describe() is total (ARCH 3: pure, no failure path of its own): a pack that will not load declares
// the family's shape with zeros (the empty spec); bind() names the error.
ModelSpec describe_config(const ModelConfig& cfg) {
    try {
        ::glimmer::loader::Pack p = ::glimmer::loader::load_pack(cfg.pack, cfg.mtp_pack, "");   // (the drafter: the config's second file, else dflash-* beside the pack)
        // the placement over the config's device set (bind() places with the same place_config): the parts per
        // member on their cards, the per-card report; a set the family cannot place on reports a placement with
        // no card and the reason
        GlmPlacement pl;
        const bool with_drafter = cfg.drafter && p.has_drafter;
        const std::string why = place_config(cfg, p, with_drafter, &pl);
        if (!why.empty()) {
            ModelSpec s = describe(p);
            if (!cfg.drafter && s.state.size() > (size_t) kPartDrafter) {
                s.caps.drafts.clear();
                s.state.resize((size_t) kPartDrafter);
            }
            s.placement = Placement{};
            s.placement->layout = "none";
            s.placement->notes.push_back("glimmer: " + why);
            return s;
        }
        ModelSpec s = describe_placed(p, pl, {}, cfg.drafter);
        place_parts(s, pl);
        const uint64_t unit = host_unit(p, pl);
        int window_rows = 0;
        const std::vector<GlmMemberBytes> bytes = bind_bytes(cfg, std::move(p), pl, &window_rows);
        s.placement = placement_report(pl, bytes, unit, window_rows);
        return s;
    } catch (...) {
        return empty_spec();
    }
}

std::unique_ptr<Model> make_model(const ModelConfig& cfg) { return std::make_unique<GlimmerModel>(cfg); }

// The registration, called once per binary (the engine's start, or a test).  An explicit call rather
// than a static registrar: a static object in an archive member nothing references is never linked.
void register_glimmer() { register_family("glimmer", &describe_config, &make_model); }

}  // namespace saguaro::model::glimmer
