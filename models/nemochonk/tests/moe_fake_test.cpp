// The N0.7 MoE library's device buffer plan on gpu::fake (ctest `nemochonk_moe_fake`): the plan's sizes, the
// upload's copies (every weight tensor, the two 1-D vectors, the two inputs - read back byte for byte), the
// download's seams and the free.  No kernel runs off card (the fake has no launch); what this proves is the
// plan and the copies the launcher's kernels read - the card checks prove the kernels (REPORT).
// The compat shim comes first on the include path (CMake), as gpu_fake_test's does.
#include <cuda_runtime.h>   // the fake's compat shim

#include "nemochonk/moe/moe_buffers.hpp"
#include "nemochonk/moe/moe_types.hpp"
#include "nemochonk/ref/fixture.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace nemochonk::moe;
using namespace nemochonk::ref;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                  \
    do {                                                               \
        ++g_checks;                                                    \
        if (!(c)) {                                                    \
            ++g_fail;                                                  \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);  \
            std::fprintf(stderr, __VA_ARGS__);                         \
            std::fprintf(stderr, "\n");                                \
        }                                                              \
    } while (0)

struct Weights {
    Layer L;
    std::vector<float> bias, norm;
};
static Weights bundle(const Model& m, int il, const LayerParams& p) {
    Weights w;
    w.L.p = p;
    const std::string pre = "blk." + std::to_string(il) + ".";
    auto set = [&](const char* n, uint32_t& t, const uint8_t*& ptr) {
        const std::string full = pre + n;
        t = m.type(full);
        ptr = m.raw(full);
        CHECK(type_supported(t), "%s: unsupported ggml type %u", full.c_str(), t);
    };
    set("ffn_gate_inp.weight", w.L.t_gate, w.L.gate);
    set("ffn_latent_down.weight", w.L.t_lat_down, w.L.lat_down);
    set("ffn_latent_up.weight", w.L.t_lat_up, w.L.lat_up);
    set("ffn_up_shexp.weight", w.L.t_sh_up, w.L.sh_up);
    set("ffn_down_shexp.weight", w.L.t_sh_down, w.L.sh_down);
    set("ffn_up_exps.weight", w.L.t_up, w.L.up);
    set("ffn_down_exps.weight", w.L.t_down, w.L.down);
    w.bias = m.f32(pre + "exp_probs_b.bias");
    w.norm = m.f32(pre + "ffn_routed_norm.weight");
    w.L.bias = w.bias.data();
    w.L.routed_norm = w.norm.data();
    return w;
}

int main() {
    if (fixture_dir().empty()) {
        std::fprintf(stderr, "built without NEMOCHONK_FIXTURE_DIR (link nemochonk_ref)\n");
        return 1;
    }
    try {
        const Model m(fixture("tiny-mx.blk.gguf"));
        LayerParams p;
        p.dim = (uint32_t)m.u("nemochonk.embedding_length");
        p.experts = (uint32_t)m.u("nemochonk.expert_count");
        p.top_k = (uint32_t)m.u("nemochonk.expert_used_count");
        p.latent = (uint32_t)m.u("nemochonk.moe_latent_size");
        p.routed_scale = (float)m.f("nemochonk.expert_weights_scale");
        p.renorm = m.u("nemochonk.expert_weights_norm") != 0;
        p.eps = (float)m.f("nemochonk.attention.layer_norm_rms_epsilon");
        p.clamp = 16.0f;
        p.bias_in_score_space = true;
        maya::MetaValue fv;
        CHECK(m.gguf().get_full("nemochonk.expert_feed_forward_length", fv), "no ffn array");
        p.ffn = (uint32_t)fv.items[2].u;
        CHECK(p.dim == 128 && p.experts == 16 && p.top_k == 4 && p.latent == 64 && p.ffn == 96, "tiny geometry");
        Weights w = bundle(m, 2, p);
        const size_t T = 4, ne = p.experts, k = p.top_k, dim = p.dim, lat = p.latent, fexp = p.ffn;

        // the plan's sizes, recomputed here independently of moe_plan
        const Plan P = moe_plan(w.L, T);
        CHECK(P.n_rows == T && P.n_experts == ne && P.n_picks == k && P.n_dim == dim && P.n_latent == lat &&
                  P.n_ffn == fexp,
              "plan geometry");
        CHECK(P.w_gate == nemochonk::moe::row_bytes(w.L.t_gate, dim) * ne, "plan gate");
        CHECK(P.w_lat_down == nemochonk::moe::row_bytes(w.L.t_lat_down, dim) * lat, "plan lat_down");
        CHECK(P.w_lat_up == nemochonk::moe::row_bytes(w.L.t_lat_up, lat) * dim, "plan lat_up");
        CHECK(P.w_sh_up == nemochonk::moe::row_bytes(w.L.t_sh_up, dim) * fexp, "plan sh_up");
        CHECK(P.w_sh_down == nemochonk::moe::row_bytes(w.L.t_sh_down, fexp) * dim, "plan sh_down");
        CHECK(P.w_up == nemochonk::moe::row_bytes(w.L.t_up, lat) * fexp * ne, "plan up");
        CHECK(P.w_down == nemochonk::moe::row_bytes(w.L.t_down, fexp) * lat * ne, "plan down");
        CHECK(P.x == T * dim * 4 && P.routed_in == P.x, "plan inputs");
        CHECK(P.logits == T * ne * 4 && P.probs == P.logits && P.sel == P.logits, "plan router seams");
        CHECK(P.ids == T * k * 4 && P.weights == P.ids, "plan picks");
        CHECK(P.latent == T * lat * 4 && P.acc == P.latent && P.routed == P.latent, "plan latent seams");
        CHECK(P.a == T * k * fexp * 4 && P.slots == T * k * lat * 4, "plan expert seams");
        CHECK(P.shared_inter == T * fexp * 4 && P.shared == T * dim * 4 && P.y == P.shared, "plan shared / y");
        size_t sum = 0;
        for (const size_t v : {P.w_gate, P.w_lat_down, P.w_lat_up, P.w_sh_up, P.w_sh_down, P.w_up, P.w_down,
                               P.bias, P.routed_norm, P.x, P.routed_in, P.logits, P.probs, P.sel, P.ids, P.weights,
                               P.latent, P.acc, P.routed, P.a, P.slots, P.shared_inter, P.shared, P.y, P.counts,
                               P.offsets, P.items_t, P.items_j})
            sum += v;
        CHECK(P.total == sum, "plan total");
        CHECK(P.bias == ne * 4 && P.routed_norm == lat * 4, "plan 1-D");
        CHECK(P.counts == ne * 4 && P.offsets == (ne + 1) * 4 && P.items_t == T * k * 4, "plan work list");

        // alloc, upload, and every copy read back byte for byte
        Buffers B;
        moe_buffers_alloc(B, P, nullptr);
        CHECK(B.gate && B.up && B.down && B.bias && B.x && B.y && B.items_j, "alloc");
        std::vector<float> x(T * dim), routed(T * dim);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = 0.01f * (float)((int)i % 13 - 6);
            routed[i] = 0.02f * (float)((int)i % 7 - 3);
        }
        moe_buffers_upload(B, w.L, x.data(), routed.data(), P, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "sync after upload");
        auto read_back = [&](const void* dev, void* host, size_t n) {
            CHECK(cudaMemcpy(host, dev, n, cudaMemcpyDeviceToHost) == cudaSuccess, "read back");
        };
        struct {
            const void* dev;
            const uint8_t* host;
            size_t n;
            const char* what;
        } copies[] = {
            {B.gate, w.L.gate, P.w_gate, "gate"},          {B.lat_down, w.L.lat_down, P.w_lat_down, "lat_down"},
            {B.lat_up, w.L.lat_up, P.w_lat_up, "lat_up"},  {B.sh_up, w.L.sh_up, P.w_sh_up, "sh_up"},
            {B.sh_down, w.L.sh_down, P.w_sh_down, "sh_down"}, {B.up, w.L.up, P.w_up, "up"},
            {B.down, w.L.down, P.w_down, "down"},
        };
        for (auto& c : copies) {
            std::vector<uint8_t> hb(c.n);
            read_back(c.dev, hb.data(), c.n);
            CHECK(std::memcmp(hb.data(), c.host, c.n) == 0, "%s copy", c.what);
        }
        {
            std::vector<float> hb(ne);
            read_back(B.bias, hb.data(), ne * 4);
            CHECK(hb == w.bias, "bias copy");
            std::vector<float> hn(lat);
            read_back(B.routed_norm, hn.data(), lat * 4);
            CHECK(hn == w.norm, "routed_norm copy");
            std::vector<float> hx(T * dim), hr(T * dim);
            read_back(B.x, hx.data(), T * dim * 4);
            read_back(B.routed_in, hr.data(), T * dim * 4);
            CHECK(hx == x, "x copy");
            CHECK(hr == routed, "routed copy");
        }

        // the download: known patterns in the device seams, out into a MoeResult
        MoeResult R;
        auto fill = [&](float* dev, size_t n, float base) {
            std::vector<float> hv(n);
            for (size_t i = 0; i < n; ++i) hv[i] = base + 0.001f * (float)i;
            CHECK(cudaMemcpy(dev, hv.data(), n * 4, cudaMemcpyHostToDevice) == cudaSuccess, "fill");
        };
        fill(B.logits, T * ne, 1.0f);
        fill(B.probs, T * ne, 2.0f);
        fill(B.sel, T * ne, 3.0f);
        fill(B.latent, T * lat, 4.0f);
        fill(B.acc, T * lat, 5.0f);
        fill(B.routed, T * lat, 6.0f);
        fill(B.shared, T * dim, 7.0f);
        fill(B.y, T * dim, 8.0f);
        {
            std::vector<int32_t> hi(T * k);
            for (size_t i = 0; i < hi.size(); ++i) hi[i] = (int32_t)(i % (int)ne);
            CHECK(cudaMemcpy(B.ids, hi.data(), T * k * 4, cudaMemcpyHostToDevice) == cudaSuccess, "fill ids");
            std::vector<float> hw(T * k);
            for (size_t i = 0; i < hw.size(); ++i) hw[i] = 0.1f * (float)i;
            CHECK(cudaMemcpy(B.weights, hw.data(), T * k * 4, cudaMemcpyHostToDevice) == cudaSuccess, "fill w");
        }
        moe_buffers_download(B, R, T, P, nullptr);
        CHECK(R.logits.size() == T * ne && R.probs.size() == T * ne && R.sel.size() == T * ne, "download sizes");
        CHECK(R.ids.size() == T * k && R.weights.size() == T * k, "download pick sizes");
        CHECK(R.latent.size() == T * lat && R.acc.size() == T * lat && R.routed.size() == T * lat,
              "download latent sizes");
        CHECK(R.shared.size() == T * dim && R.y.size() == T * dim, "download y sizes");
        CHECK(R.logits[0] == 1.0f && R.logits[T * ne - 1] == 1.0f + 0.001f * (float)(T * ne - 1), "download logits");
        CHECK(R.probs[3] == 2.003f, "download probs");
        CHECK(R.sel[0] == 3.0f, "download sel");
        CHECK(R.ids[0] == 0 && R.ids[T * k - 1] == (int32_t)((T * k - 1) % (int)ne), "download ids");
        CHECK(R.weights[2] == 0.2f, "download weights");
        CHECK(R.latent[1] == 4.001f && R.acc[1] == 5.001f && R.routed[1] == 6.001f, "download latent seams");
        CHECK(R.shared[5] == 7.005f && R.y[5] == 8.005f, "download shared / y");
        CHECK(R.margin.size() == T, "download margin");

        moe_buffers_free(B, nullptr);
        CHECK(!B.gate && !B.y && !B.items_j, "free clears");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("nemochonk_moe_fake_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}