// app/model_host/tests/fake_main.cpp - `saguaro-model-fake`: the model host over NemoChonk on gpu::fake's cards (the
// family's sources compiled against the fake - nemochonk_model_place_fake_test's build - and the device seat of the
// part memory over the same fake; Glimmer's CPU build beside it for --describe / --plan), the CPU build's multi-card end-to-end engine (serve/test_model_host.py).
//   MODEL_HOST_TEST_FAKE_CARDS  the fake cards (default 2)
//   MODEL_HOST_TEST_FAKE_MIB    each card's VRAM in MiB (default 1024)
//   MODEL_HOST_TEST_FAKE_KIB    each card's VRAM in KiB (wins over _MIB: a test that sizes a card to a plan's bytes)
//   MODEL_HOST_TEST_FAKE_CC     the cards' compute capability times ten (default 75, a T4)
//   MODEL_HOST_TEST_FAKE_TTM_MIB  a ROCm seat with this TTM pages_limit (the pinned total's check, F11)
#include "../families.hpp"
#include "../host_main.hpp"
#include "gpu_fake.hpp"
#include "glimmer/glm_model.hpp"
#include "nemochonk/model/nc_model.hpp"

#include <cstdlib>

int main(int argc, char** argv) {
    maya::gpu::fake::Config fc;
    const char* cards = std::getenv("MODEL_HOST_TEST_FAKE_CARDS");
    const char* mib = std::getenv("MODEL_HOST_TEST_FAKE_MIB");
    fc.device_count = cards ? std::atoi(cards) : 2;
    fc.vram_bytes = (size_t) (mib ? std::atoll(mib) : 1024) << 20;
    if (const char* kib = std::getenv("MODEL_HOST_TEST_FAKE_KIB")) fc.vram_bytes = (size_t) std::atoll(kib) << 10;
    fc.numa_nodes = 2;
    const char* cc = std::getenv("MODEL_HOST_TEST_FAKE_CC");
    fc.major = (cc ? std::atoi(cc) : 75) / 10, fc.minor = (cc ? std::atoi(cc) : 75) % 10;
    maya::gpu::fake::configure(fc);
    nemochonk::model::register_nemochonk();
    saguaro::model::glimmer::register_glimmer();   // its CPU build: --describe / --plan on the fake cards
    saguaro::app::register_hosted_families();      // all of them, without their engines: --describe / --plan
    saguaro::app::HostSeat seat;
    if (const char* ttm = std::getenv("MODEL_HOST_TEST_FAKE_TTM_MIB"))
        seat.rocm = true, seat.ttm_limit_bytes = (uint64_t) std::atoll(ttm) << 20;
    return saguaro::app::host_main(argc, argv, &saguaro::mem::make_device_part_memory, seat);
}
