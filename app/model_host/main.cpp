// app/model_host/main.cpp - `saguaro-model`'s entry: the families this build carries, the part memory it binds.
#include "families.hpp"
#include "host_main.hpp"

#include "glimmer/glm_model.hpp"
#include "nemochonk/model/nc_model.hpp"
#include "qfn/qfn_model.hpp"
#if defined(SAGUARO_QFN_HOST_ENGINE)
#include "qfn/qfn_host_engine.hpp"
#endif

#if defined(SAGUARO_HOST_DEVICE) && !defined(SAGUARO_GPU_METAL)   // (Metal: the host picks, from the same memory)
#include "saguaro_qfn/kernels/sampler.hpp"

static std::unique_ptr<saguaro::sample::WindowPicker> make_picker(saguaro::mem::PartMemory& memory, int head_dev) {
    // QFN's sampler kernels: one source with the reference engine
    return saguaro::sample::make_device_picker(
        memory, head_dev, {&strata::kernels::sample_tokens, &strata::kernels::sample_tokens_spec});
}
#endif

#if defined(SAGUARO_HOST_DEVICE) && defined(SAGUARO_HOST_HIP) && !defined(SAGUARO_HIP_GFX906)
#include "saguaro/mem/backend.hpp"
#include "saguaro/mem/gpu_queues.hpp"

static void open_queues(int dev) {
    setenv("SAGUARO_MTP_HIP_PRIO", "1", 0);   // (on every AMD card: the host waits for a drafter while other chats' windows run)
    saguaro::mem::Backend* be = saguaro::mem::make_cuda_backend();
    saguaro::mem::prime_hw_queues(dev, [&](size_t n) { void* p = nullptr; return be->alloc_device(dev, n, &p) == saguaro::mem::BackendError::ok ? p : nullptr; },
                                  [&](void* p) { be->free_device(p); });
}
#endif

#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char** argv) {
#if defined(SAGUARO_QFN_HOST_ENGINE)   // (serve/qfn_host.py looks for this line in the program: it serves Qwen's configs)
    if (argc == 2 && std::string(argv[1]) == "--engines") return std::puts("saguaro-model: carries the QFN engine") < 0;
#endif
#if !defined(SAGUARO_GPU_METAL)   // (no Metal kernels: its CPU ones cannot read the GPU's addresses)
    nemochonk::model::register_nemochonk();
#endif
    saguaro::model::glimmer::register_glimmer();
    saguaro::model::qfn::register_qfn();   // (its bind() serves with SAGUARO_QFN_HOST=1 only)
#if defined(SAGUARO_QFN_HOST_ENGINE)
    saguaro::model::qfn::set_host_engine(&saguaro::model::qfn::make_host_engine);
#endif
    saguaro::app::register_hosted_families();
#if defined(SAGUARO_HOST_DEVICE) && defined(SAGUARO_HOST_HIP)
    saguaro::app::HostSeat seat;
    seat.make_picker = &make_picker;
#if !defined(SAGUARO_HIP_GFX906)
    seat.open_queues = &open_queues;
#endif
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
