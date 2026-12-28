// metal/tests/runtime_hello.cpp - the Metal runtime end to end, with the shared src/core/graph.cpp built unchanged:
//   1. gpu::malloc_device / host_alloc (mapped) / memcpy_async / a kernel through metal::dispatch / events / D2H
//   2. the SHARED host file src/core/graph.cpp (CapturedGraph / GraphRegistry), compiled unchanged for Metal:
//      capture a 3-kernel "window", replay it 5 times, wait with wait_ms (event query polling), check the data path
//      is live (each replay reads the buffers' current contents, as a CUDA graph does)
//   3. host_device_pointer: a kernel writes a mapped host buffer that the host reads without a copy
//   4. the cost of replaying a 1,000-dispatch window
//   5. `runtime_hello fault` / `runtime_hello fault silent`: a command buffer that counts as failed (with `silent` it never
//      signals, either).  Every wait must return the error, on every stream, and none may hang
#include "saguaro_qfn/core/graph.hpp"
#include "saguaro_qfn/gpu/metal.hpp"
#include "saguaro_qfn/gpu/runtime.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace gpu = strata::gpu;

static const char* kSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Axpy { device const float* x; device float* y; float a; uint n; };
kernel void axpy(constant Axpy& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) p.y[i] = p.a * p.x[i] + p.y[i];
}
struct Scale { device float* y; device const float* s; uint n; };   // the factor is DATA (a device buffer), not an argument
kernel void scale(constant Scale& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) p.y[i] *= p.s[0];
}
)MSL";
struct Axpy { uint64_t x, y; float a; uint32_t n; };
struct Scale { uint64_t y, s; uint32_t n; };

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static int fault_test(bool silent) {
    std::string err;
    MTL::ComputePipelineState* p = gpu::metal::pipeline("hello", kSrc, "axpy", err);
    CHECK(p, "pipeline: %s", err.c_str());
    if (!p) return 1;
    const uint32_t N = 1 << 16;
    const gpu::metal::Grid groups{N / 256, 1, 1}, threads{256, 1, 1};
    gpu::Stream s = nullptr, s2 = nullptr;
    gpu::Event e = nullptr;
    float *x = nullptr, *y = nullptr;
    CHECK(gpu::stream_create(&s, 0) == gpu::kSuccess && gpu::stream_create(&s2, 0) == gpu::kSuccess, "streams");
    CHECK(gpu::event_create(&e, 0) == gpu::kSuccess, "event");
    CHECK(gpu::malloc_device((void**) &x, N * 4) == gpu::kSuccess && gpu::malloc_device((void**) &y, N * 4) == gpu::kSuccess, "malloc");
    CHECK(gpu::memset_device(x, 0, N * 4) == gpu::kSuccess, "a good fill");
    gpu::metal::fail_next_submit(silent);
    const Axpy a{(uint64_t) (uintptr_t) x, (uint64_t) (uintptr_t) y, 2.0f, N};
    CHECK(gpu::metal::dispatch(s, p, &a, sizeof a, groups, threads) == gpu::kSuccess, "dispatch");
    CHECK(gpu::event_record(e, s) == gpu::kSuccess, "record");
    CHECK(gpu::stream_wait_event(s2, e, 0) == gpu::kSuccess, "wait on the other stream");
    const double t0 = now_ms();
    gpu::Error q = gpu::kNotReady;
    while (q == gpu::kNotReady && now_ms() - t0 < 10000) q = gpu::event_query(e);
    CHECK(q == gpu::kErrorLaunchFailure, "event_query: %s", gpu::error_string(q));
    CHECK(gpu::event_synchronize(e) == gpu::kErrorLaunchFailure, "event_synchronize");
    CHECK(gpu::stream_synchronize(s) == gpu::kErrorLaunchFailure, "stream_synchronize");
    CHECK(gpu::stream_synchronize(s2) == gpu::kErrorLaunchFailure, "the waiting stream");
    CHECK(gpu::device_synchronize() == gpu::kErrorLaunchFailure, "device_synchronize");
    float h[4];
    CHECK(gpu::memcpy_sync(h, y, sizeof h, gpu::kDeviceToHost) == gpu::kErrorLaunchFailure, "memcpy_sync");
    CHECK(gpu::memset_async(y, 0, 16, s2) == gpu::kErrorLaunchFailure, "new work");
    std::printf("5. a failed command buffer: %s after %.1f ms\n", g_fail ? "FAIL" : "every wait returned the error", now_ms() - t0);
    return g_fail ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && !std::strcmp(argv[1], "fault")) return fault_test(argc > 2);
    std::string err;
    MTL::ComputePipelineState* p_axpy = gpu::metal::pipeline("hello", kSrc, "axpy", err);
    MTL::ComputePipelineState* p_scale = gpu::metal::pipeline("hello", kSrc, "scale", err);
    CHECK(p_axpy && p_scale, "pipelines: %s", err.c_str());
    if (!p_axpy || !p_scale) return 1;
    const uint32_t N = 1 << 16;
    const gpu::metal::Grid groups{(N + 255) / 256, 1, 1}, threads{256, 1, 1};

    gpu::Stream s = nullptr, s2 = nullptr;
    CHECK(gpu::stream_create(&s, gpu::kStreamNonBlocking) == gpu::kSuccess, "stream");
    CHECK(gpu::stream_create(&s2, gpu::kStreamNonBlocking) == gpu::kSuccess, "stream 2");
    float *dx = nullptr, *dy = nullptr, *ds = nullptr, *hx = nullptr;
    CHECK(gpu::malloc_device((void**) &dx, N * 4) == gpu::kSuccess, "malloc x");
    CHECK(gpu::malloc_device((void**) &dy, N * 4) == gpu::kSuccess, "malloc y");
    CHECK(gpu::malloc_device((void**) &ds, 4) == gpu::kSuccess, "malloc s");
    CHECK(gpu::host_alloc((void**) &hx, N * 4, gpu::kHostAllocMapped) == gpu::kSuccess, "host_alloc");
    CHECK(gpu::host_view(dx) != nullptr && gpu::host_view(dx) != (void*) dx, "a device pointer is a GPU address, not the CPU view");

    // ---- 1. copies, a kernel, an event across two streams, D2H
    std::vector<float> x(N), y(N, 1.0f), got(N);
    for (uint32_t i = 0; i < N; ++i) x[i] = (float) (i % 1000);
    std::memcpy(hx, x.data(), N * 4);
    gpu::memcpy_async(dx, hx, N * 4, gpu::kHostToDevice, s);   // mapped host buffer -> device: a blit
    gpu::memcpy_async(dy, y.data(), N * 4, gpu::kHostToDevice, s);   // pageable -> device
    Axpy a{(uint64_t) dx, (uint64_t) dy, 2.0f, N};
    gpu::metal::dispatch(s, p_axpy, &a, sizeof a, groups, threads);
    gpu::Event ev = nullptr;
    gpu::event_create(&ev, gpu::kEventDisableTiming);
    gpu::event_record(ev, s);
    gpu::stream_wait_event(s2, ev);   // s2's kernel runs after s's
    Axpy a2{(uint64_t) dx, (uint64_t) dy, 1.0f, N};
    gpu::metal::dispatch(s2, p_axpy, &a2, sizeof a2, groups, threads);
    gpu::memcpy_async(got.data(), dy, N * 4, gpu::kDeviceToHost, s2);
    gpu::stream_synchronize(s2);
    int bad = 0;
    for (uint32_t i = 0; i < N; ++i) bad += got[i] != 3.0f * x[i] + 1.0f;
    CHECK(bad == 0, "step 1: %d wrong values", bad);
    std::printf("1. copies + kernel + cross-stream event + D2H: %s\n", bad ? "FAIL" : "OK");

    // ---- 2. the shared CapturedGraph from src/core/graph.cpp
    {
        float one = 1.0f;
        gpu::memcpy_sync(ds, &one, 4, gpu::kHostToDevice);
        strata::core::CapturedGraph g;
        CHECK(g.begin(s, err), "begin: %s", err.c_str());
        Axpy w{(uint64_t) dx, (uint64_t) dy, 1.0f, N};
        Scale sc{(uint64_t) dy, (uint64_t) ds, N};
        gpu::metal::dispatch(s, p_axpy, &w, sizeof w, groups, threads);
        gpu::metal::dispatch(s, p_scale, &sc, sizeof sc, groups, threads);
        gpu::metal::dispatch(s, p_axpy, &w, sizeof w, groups, threads);
        CHECK(g.end(s, err), "end: %s", err.c_str());
        CHECK(g.nodes() == 3, "nodes %zu", g.nodes());
        // host model of y
        std::vector<float> m(N);
        for (uint32_t i = 0; i < N; ++i) m[i] = got[i];
        bool all = true;
        for (int rep = 0; rep < 5; ++rep) {
            const float f = rep % 2 ? 0.5f : 2.0f;   // the per-step value changes as DATA between replays
            float* sv = (float*) gpu::host_view(ds);
            gpu::stream_synchronize(s);
            *sv = f;
            CHECK(g.launch(s, err), "launch: %s", err.c_str());
            CHECK(g.wait_ms(2000), "wait_ms timed out");
            for (uint32_t i = 0; i < N; ++i) m[i] = ((m[i] + x[i]) * f) + x[i];
        }
        gpu::memcpy_sync(got.data(), dy, N * 4, gpu::kDeviceToHost);
        int wrong = 0;
        for (uint32_t i = 0; i < N; ++i) wrong += got[i] != m[i];
        all = wrong == 0;
        CHECK(all, "graph replays: %d wrong values", wrong);
        std::printf("2. shared CapturedGraph (src/core/graph.cpp): 3-kernel window, 5 replays with live data: %s\n", all ? "OK" : "FAIL");

        strata::core::GraphRegistry reg(s);
        int bodies = 0;
        for (int k = 0; k < 4; ++k)
            CHECK(reg.record(strata::core::LayerType::GDN, 1, [&] { ++bodies; gpu::metal::dispatch(s, p_axpy, &w, sizeof w, groups, threads); }, err),
                  "record: %s", err.c_str());
        CHECK(bodies == 1 && reg.size() == 1, "registry captured %d bodies", bodies);
        CHECK(reg.launch(strata::core::LayerType::GDN, 1, 2000, err), "registry launch: %s", err.c_str());
        std::printf("   GraphRegistry: body captured once over 4 records, launch+wait: %s\n", bodies == 1 ? "OK" : "FAIL");
    }

    // ---- 3. a mapped host buffer written by a kernel, read by the host with no copy
    {
        float* dview = nullptr;
        CHECK(gpu::host_device_pointer((void**) &dview, hx) == gpu::kSuccess, "host_device_pointer");
        std::memset(hx, 0, N * 4);
        Axpy w{(uint64_t) dx, (uint64_t) dview, 1.0f, N};
        gpu::metal::dispatch(s, p_axpy, &w, sizeof w, groups, threads);
        gpu::stream_synchronize(s);
        int wrong = 0;
        for (uint32_t i = 0; i < N; ++i) wrong += hx[i] != x[i];
        CHECK(wrong == 0, "mapped: %d wrong", wrong);
        std::printf("3. kernel -> mapped host buffer, host reads it in place: %s\n", wrong ? "FAIL" : "OK");
    }

    // ---- 3a. a 2D copy: whole 16 bytes a row (one launch) and odd widths (a copy a row), to device and to host memory
    {
        const size_t H = 7, dp = 8192, sp = 6144;
        uint8_t *a = nullptr, *b = nullptr, *hb = nullptr;
        CHECK(gpu::malloc_device((void**) &a, H * sp) == gpu::kSuccess && gpu::malloc_device((void**) &b, H * dp + 64) == gpu::kSuccess &&
              gpu::host_alloc((void**) &hb, H * dp + 64, gpu::kHostAllocMapped) == gpu::kSuccess, "2d buffers");
        uint8_t *ha = (uint8_t*) gpu::host_view(a), *vb = (uint8_t*) gpu::host_view(b);
        for (size_t i = 0; i < H * sp; ++i) ha[i] = (uint8_t) (i * 7 + i / 251);
        int wrong = 0;
        for (const size_t w : {(size_t) 4096, (size_t) 4112, (size_t) 6144, (size_t) 16, (size_t) 1000, (size_t) 5})
            for (int host = 0; host < 2; ++host) {
                uint8_t* got = host ? hb : vb;
                std::memset(got, 0xEE, H * dp + 64);
                CHECK(gpu::memcpy_2d_async(host ? hb + 32 : b + 32, dp, a, sp, w, H, host ? gpu::kDeviceToHost : gpu::kDeviceToDevice, s) == gpu::kSuccess, "2d copy");
                CHECK(gpu::stream_synchronize(s) == gpu::kSuccess, "2d sync");
                for (size_t i = 0; i < H * dp + 64; ++i) {
                    const bool in = i >= 32 && (i - 32) / dp < H && (i - 32) % dp < w;
                    wrong += got[i] != (in ? ha[(i - 32) / dp * sp + (i - 32) % dp] : 0xEE);
                }
            }
        CHECK(wrong == 0, "2d copy: %d wrong bytes", wrong);
        std::printf("3a. 2D copies: %s\n", wrong ? "FAIL" : "OK");
        gpu::free_device(a);
        gpu::free_device(b);
        gpu::free_host(hb);
    }

    // ---- 3b. a stream's kernels, copies and fills in order (the buffers are untracked: only the stream's fence orders them)
    {
        const std::vector<float> zero(N, 0.0f);
        float* dz = nullptr;
        CHECK(gpu::malloc_device((void**) &dz, N * 4) == gpu::kSuccess, "malloc z");
        int wrong = 0;
        for (int rep = 0; rep < 20; ++rep) {
            gpu::memset_async(dy, 0, N * 4, s);
            Axpy w{(uint64_t) dx, (uint64_t) dy, 1.0f, N};
            for (int k = 0; k < 40; ++k) gpu::metal::dispatch(s, p_axpy, &w, sizeof w, groups, threads);   // y = 40 x
            gpu::memcpy_async(dz, dy, N * 4, gpu::kDeviceToDevice, s);
            Axpy b{(uint64_t) dz, (uint64_t) dz, 1.0f, N};
            gpu::metal::dispatch(s, p_axpy, &b, sizeof b, groups, threads);   // z = 80 x
            gpu::stream_synchronize(s);
            const float* z = (const float*) gpu::host_view(dz);
            for (uint32_t i = 0; i < N; ++i) wrong += z[i] != 80.0f * x[i];
        }
        CHECK(wrong == 0, "stream order: %d wrong", wrong);
        std::printf("3b. fill, kernels, copy, kernel in stream order: %s\n", wrong ? "FAIL" : "OK");

        // device_synchronize(): the work of every stream, submitted or not
        wrong = 0;
        for (int rep = 0; rep < 20; ++rep) {
            gpu::memset_async(dy, 0, N * 4, s);
            gpu::memset_async(dz, 0, N * 4, s2);
            Axpy w{(uint64_t) dx, (uint64_t) dy, 1.0f, N}, v{(uint64_t) dx, (uint64_t) dz, 2.0f, N};
            for (int k = 0; k < 40; ++k) {
                gpu::metal::dispatch(s, p_axpy, &w, sizeof w, groups, threads);
                gpu::metal::dispatch(s2, p_axpy, &v, sizeof v, groups, threads);
            }
            CHECK(gpu::device_synchronize() == gpu::kSuccess, "device_synchronize");
            const float *yy = (const float*) gpu::host_view(dy), *z = (const float*) gpu::host_view(dz);
            for (uint32_t i = 0; i < N; ++i) wrong += yy[i] != 40.0f * x[i] || z[i] != 80.0f * x[i];
        }
        CHECK(wrong == 0, "device_synchronize: %d wrong", wrong);
        std::printf("3c. device_synchronize waits for two streams: %s\n", wrong ? "FAIL" : "OK");
        gpu::free_device(dz);
    }

    // ---- 3d. an open encoder outlives the thread that made it (a read's worker that stops on an error)
    {
        gpu::memset_async(dy, 0, N * 4, s);
        Axpy w{(uint64_t) dx, (uint64_t) dy, 1.0f, N};
        std::thread([&] { gpu::metal::dispatch(s, p_axpy, &w, sizeof w, groups, threads); }).join();
        gpu::metal::dispatch(s, p_axpy, &w, sizeof w, groups, threads);
        gpu::stream_synchronize(s);
        const float* yy = (const float*) gpu::host_view(dy);
        int wrong = 0;
        for (uint32_t i = 0; i < N; ++i) wrong += yy[i] != 2.0f * x[i];
        CHECK(wrong == 0, "encoder across threads: %d wrong", wrong);
        std::printf("3d. an encoder goes on after its thread: %s\n", wrong ? "FAIL" : "OK");
    }

    // ---- 4. replay cost of a 1,000-dispatch window
    {
        strata::core::CapturedGraph g;
        Axpy w{(uint64_t) dx, (uint64_t) dy, 0.0f, 256};
        g.begin(s, err);
        for (int k = 0; k < 1000; ++k) gpu::metal::dispatch(s, p_axpy, &w, sizeof w, gpu::metal::Grid{1, 1, 1}, threads);
        g.end(s, err);
        for (int rep = 0; rep < 5; ++rep) {
            const double t0 = now_ms();
            g.launch(s, err);
            const double t1 = now_ms();
            g.wait_ms(5000);
            std::printf("4. 1000-dispatch window: replay (encode+commit) %.3f ms, until complete %.3f ms\n", t1 - t0, now_ms() - t0);
        }
    }
    const auto st = gpu::metal::stats();
    std::printf("stats: %llu dispatches, %llu command buffers, %llu blits, %llu host syncs\n", (unsigned long long) st.dispatches,
                (unsigned long long) st.command_buffers, (unsigned long long) st.blits, (unsigned long long) st.host_syncs);
    gpu::free_device(dx); gpu::free_device(dy); gpu::free_device(ds); gpu::free_host(hx);
    gpu::event_destroy(ev);
    gpu::stream_destroy(s); gpu::stream_destroy(s2);
    std::printf(g_fail ? "RESULT: %d FAILED\n" : "RESULT: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
