// app/model_host/families.hpp - the engines moved onto the model host, one row each: `saguaro-model` carries a row when
// it is built with -DSAGUARO_HOST_<NAME>=ON (the root CMakeLists' SAGUARO_HOST_FAMILIES; all OFF by default). A new
// family is a row here, its name there, in tools/build_stamp.py's HOST_FAMILIES and in setup.py's ENGINE_SOURCES.
#pragma once

#include "saguaro/model/model.hpp"

namespace saguaro::model {
namespace ik2 { void register_ik2(); }
namespace ling { void register_ling(); }
namespace ds4 { void register_ds4(); }
namespace mm3 { void register_mm3(); }
namespace glm { void register_glm(); }
namespace hy4fam { void register_hy4(); }
}  // namespace saguaro::model

namespace saguaro::app {

struct HostedFamily {
    const char* family;
    void (*add)();
    const char* archs[2];   // the GGUF's general.architecture values it serves (null: its pack is a folder, --family names it)
};

inline constexpr HostedFamily kHostedFamilies[] = {
#if defined(SAGUARO_HOST_IK2)
    {"ik2", &model::ik2::register_ik2, {"inkling2", "inkling2_loop"}},
#endif
#if defined(SAGUARO_HOST_LING)
    {"ling", &model::ling::register_ling, {"bailingmoe3", nullptr}},
#endif
#if defined(SAGUARO_HOST_DS4)
    {"ds4", &model::ds4::register_ds4, {nullptr, nullptr}},
#endif
#if defined(SAGUARO_HOST_MM3)
    {"mm3", &model::mm3::register_mm3, {nullptr, nullptr}},
#endif
#if defined(SAGUARO_HOST_GLM)
    {"glm", &model::glm::register_glm, {"glm5-next", "glm5next"}},
#endif
#if defined(SAGUARO_HOST_HY4)
    {"hy4", &model::hy4fam::register_hy4, {"hy_v4_flash", nullptr}},
#endif
    {nullptr, nullptr, {nullptr, nullptr}},
};

inline void register_hosted_families() {
    for (const HostedFamily& f : kHostedFamilies) {
        if (!f.add) continue;
        f.add();
        for (const char* a : f.archs)
            if (a) model::register_arch(a, f.family);
    }
}

}  // namespace saguaro::app
