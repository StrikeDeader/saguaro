// app/model_host/main.cpp - `saguaro-model`'s entry: the families this build carries, the part memory it binds.
#include "host_main.hpp"

#include "glimmer/glm_model.hpp"
#include "nemochonk/model/nc_model.hpp"
#include "qfn/qfn_model.hpp"

int main(int argc, char** argv) {
    nemochonk::model::register_nemochonk();
    saguaro::model::glimmer::register_glimmer();
    // (PLAN-p4-qfn-model-1 part 1: QFN's declaration + seat; its bind() refuses by name until MU-6's
    // routing unit - the LegacyDriver path serves QFN until then)
    saguaro::model::qfn::register_qfn();
#if defined(SAGUARO_HOST_DEVICE) && defined(SAGUARO_HOST_HIP)
    saguaro::app::HostSeat seat;
    seat.rocm = true;   // (hipHostMalloc's pinned host tier, within TTM's pages_limit: F11)
    return saguaro::app::host_main(argc, argv, &saguaro::mem::make_device_part_memory, seat);
#elif defined(SAGUARO_HOST_DEVICE)
    return saguaro::app::host_main(argc, argv, &saguaro::mem::make_device_part_memory);
#else
    return saguaro::app::host_main(argc, argv, &saguaro::mem::make_host_part_memory);
#endif
}
