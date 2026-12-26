// src/ds4/ds4_module_warm.cpp - DS4_MODULE_WARM=1 (ds4_model.hpp's module_warm_on / module_warm_current): moved out of
// ds4_main.cpp as it was, so that a program without that main (the model host) links the engine.
#include "ds4_model.hpp"

#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>
#if !defined(MAYA_USE_HIP) && defined(__linux__)
#include <cuda_runtime_api.h>
#include <dlfcn.h>
// DS4_MODULE_WARM: the runtime's kernel registrations recorded on their way to libcudart (host stub + device name)
namespace {
struct RegKernel {
    const void* stub;
    const char* name;
};
std::vector<RegKernel>& reg_kernels() {
    static std::vector<RegKernel> v;   // (static init order: built on the first registration)
    return v;
}
}  // namespace
extern "C" void __cudaRegisterFunction(void** h, const char* host_fun, char* device_fun, const char* device_name,
                                       int thread_limit, uint3* tid, uint3* bid, dim3* b_dim, dim3* g_dim, int* w_size) {
    using Fn = void (*)(void**, const char*, char*, const char*, int, uint3*, uint3*, dim3*, dim3*, int*);
    static const Fn real = (Fn) dlsym(RTLD_NEXT, "__cudaRegisterFunction");
    reg_kernels().push_back({host_fun, device_name});
    real(h, host_fun, device_fun, device_name, thread_limit, tid, bid, b_dim, g_dim, w_size);
}
#endif

namespace maya::ds4 {
bool module_warm_on() {
    static const bool on = [] {
        const char* v = std::getenv("SAGUARO_DS4_MODULE_WARM");
        const char* ep = std::getenv("SAGUARO_DS4_EP");
        const char* ml = std::getenv("CUDA_MODULE_LOADING");
        // (DS4_EP=1 always: a kernel's first load waits for the device's running work, and EP's spinning takes and
        //  hand-off waits are that work - CUDA's lazy-loading deadlock)
        const bool want = (v != nullptr && std::atoi(v) != 0) || (ep != nullptr && std::strcmp(ep, "1") == 0);
        return want && (ml == nullptr || std::strcmp(ml, "EAGER") != 0);
    }();
    return on;
}
std::pair<int, int> module_warm_current() {
    int n = 0, bad = 0;
#if !defined(MAYA_USE_HIP) && defined(__linux__)
    std::vector<std::string> skip;
    if (const char* v = std::getenv("SAGUARO_DS4_MODULE_WARM_SKIP"))
        for (const char *p = v, *e; *p != '\0'; p = *e != '\0' ? e + 1 : e) {
            e = std::strchr(p, ',');
            if (e == nullptr) e = p + std::strlen(p);
            if (e > p) skip.emplace_back(p, (size_t) (e - p));
        }
    for (const RegKernel& k : reg_kernels()) {
        bool skipped = false;
        for (const std::string& s : skip) skipped = skipped || std::strstr(k.name, s.c_str()) != nullptr;
        if (skipped) continue;
        cudaFuncAttributes a{};
        if (cudaFuncGetAttributes(&a, k.stub) == cudaSuccess) ++n;
        else (void) cudaGetLastError(), ++bad;
    }
#endif
    return {n, bad};
}
}  // namespace maya::ds4
