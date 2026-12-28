// tests/cuda/pattn_int/capture.cpp - the whole engine with ONE call watched: PATTN_CAPTURE=DIR writes a batch of 99 queries per
// sparse layer at 8K, 32K and 128K tokens of a prompt read (real queries, keys, values and selections for pattn_int_test),
// then the engine's own kernels run as usual.  Linked only into the test binary strata_pattn_capture (ld --wrap, CMakeLists.txt).
#include "inputs.hpp"

#include <mutex>
#include <set>

#define PATTN "_ZN6strata7kernels15qsa_pattn_batchEPKfRKNS0_12QsaAttnPoolsEPKiS7_lRKNS0_9QsaShapesEPfmSB_lPv"
using strata::kernels::QsaAttnPools, strata::kernels::QsaShapes, strata::kernels::kStepCount, strata::kernels::kStepPos;
bool real_batch(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*, uint64_t,
                float*, int64_t, void*) asm("__real_" PATTN);
bool hooked_batch(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*, uint64_t,
                  float*, int64_t, void*) asm("__wrap_" PATTN);

namespace {
using namespace pattn_int;

template <class T> std::vector<T> get(const T* p, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "capture");
    return h;
}
template <class T> std::vector<T> get_rows(const T* pool, const std::vector<int64_t>& rows, int per_row) {
    std::vector<T> h(rows.size() * per_row);
    runs(rows, [&](size_t i, size_t n) {
        ck(cudaMemcpy(&h[i * per_row], pool + rows[i] * per_row, n * per_row * sizeof(T), cudaMemcpyDeviceToHost), "capture");
    });
    return h;
}

void capture(const std::string& dir, const float* q, const QsaAttnPools& p, const int32_t* ids, const int32_t* steps, int cap,
             int n_q, void* stream) {
    constexpr int N = 99;   // the engine's own batch in the trace
    static std::mutex one;  // (each card's layers run on their own thread)
    static int last[64], layer[64];
    const std::lock_guard<std::mutex> lock(one);
    int gpu = 0;
    ck(cudaGetDevice(&gpu), "device");
    ck(cudaStreamSynchronize((cudaStream_t) stream), "capture");
    const int first = get(steps + kStepPos, 1)[0];
    layer[gpu] = first + 1 == last[gpu] ? layer[gpu] + 1 : 0;   // a card's calls for one chunk are its sparse layers in order
    last[gpu] = first + 1;
    for (const int depth : {8192, 32768, 131072}) {
        if (n_q < N || depth < first || depth >= first + n_q) continue;
        const size_t z = (size_t) std::min(depth - first, n_q - N);
        Inputs in;
        in.head = {N, cap, gpu, layer[gpu], first + (int) z};
        in.q = get(q + z * G * KV * HD, (size_t) N * G * KV * HD);
        in.ids = get(ids + z * cap, (size_t) N * cap);
        in.steps = get(steps + z * kStepCount, (size_t) N * kStepCount);
        for (size_t i = 0; i < in.ids.size(); ++i) if ((int) (i % cap) >= in.width((int) (i / cap))) in.ids[i] = 0;   // unused
        in.table = get(p.page_table, (size_t) *std::max_element(in.ids.begin(), in.ids.end()) / 4 + 1);
        std::set<int64_t> rows;
        for (const int32_t id : in.ids)
            for (int kv = 0; kv < KV; ++kv)
                if (in.table[id / 4] >= 0) rows.insert(((int64_t) in.table[id / 4] * KV + kv) * 4 + id % 4);
        in.rows.assign(rows.begin(), rows.end());
        in.k = get_rows(p.k_q, in.rows, HD); in.ks = get_rows(p.k_scale, in.rows, SCALES);
        in.v = get_rows(p.v_q, in.rows, HD); in.vs = get_rows(p.v_scale, in.rows, SCALES);
        const std::string path = dir + "/gpu" + std::to_string(gpu) + "-layer" + std::to_string(layer[gpu]) + "-" + std::to_string(depth) + ".bin";
        const bool ok = in.file(path.c_str(), true);
        std::fprintf(stderr, "pattn_int: %s %s (%zu rows)\n", ok ? "captured" : "CANNOT WRITE", path.c_str(), in.rows.size());
    }
}
}  // namespace

bool hooked_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                  const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn, int64_t n_q, void* stream) {
    static const char* const dir = std::getenv("PATTN_CAPTURE");
    if (dir) capture(dir, q, pools, ids, steps, (int) cap, (int) n_q, stream);
    return real_batch(q, pools, ids, steps, cap, s, scratch, scratch_floats, attn, n_q, stream);
}
