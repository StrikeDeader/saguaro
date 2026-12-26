// app/model_host/main.cpp - `saguaro-model`'s entry: the families this build carries, the part memory it binds.
#include "host_main.hpp"

#include "glimmer/glm_model.hpp"
#include "ik2/ik2_model.hpp"
#include "nemochonk/model/nc_model.hpp"
#include "qfn/qfn_model.hpp"

#if defined(SAGUARO_HOST_DEVICE) && !defined(SAGUARO_GPU_METAL)   // (Metal: the host picks, from the same memory)
#include "saguaro_qfn/kernels/sampler.hpp"

static std::unique_ptr<saguaro::sample::WindowPicker> make_picker(saguaro::mem::PartMemory& memory, int head_dev) {
    // QFN's sampler kernels: one source with the reference engine
    return saguaro::sample::make_device_picker(
        memory, head_dev, {&strata::kernels::sample_tokens, &strata::kernels::sample_tokens_spec});
}
#endif

int main(int argc, char** argv) {
#if !defined(SAGUARO_GPU_METAL)   // (no Metal kernels: its CPU ones cannot read the GPU's addresses)
    nemochonk::model::register_nemochonk();
#endif
    saguaro::model::glimmer::register_glimmer();
    // (PLAN-p4-qfn-model-1 part 1: QFN's declaration + seat; its bind() refuses by name until MU-6's
    // routing unit - the LegacyDriver path serves QFN until then)
    saguaro::model::qfn::register_qfn();
    saguaro::model::ik2::register_ik2();   // (one card or a pair, one chat, every expert in VRAM; else refuses by name)
#if defined(SAGUARO_HOST_DEVICE) && defined(SAGUARO_HOST_HIP)
    saguaro::app::HostSeat seat;
    seat.make_picker = &make_picker;
    seat.rocm = true;   // (hipHostMalloc's pinned host tier, within TTM's pages_limit: F11)
    return saguaro::app::host_main(argc, argv, &saguaro::mem::make_device_part_memory, seat);
#elif defined(SAGUARO_HOST_DEVICE)
    saguaro::app::HostSeat seat;
#if !defined(SAGUARO_GPU_METAL)
    seat.make_picker = &make_picker;
#endif
    return saguaro::app::host_main(argc, argv, &saguaro::mem::make_device_part_memory, seat);
#else
    return saguaro::app::host_main(argc, argv, &saguaro::mem::make_host_part_memory);
#endif
}
