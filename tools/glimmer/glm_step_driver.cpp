// tools/glimmer/glm_step_driver.cpp - the gl0-3a attention decode step's driver for
// tools/glimmer/slice_parity.py (the real-slice parity runner): it reads the per-layer attention
// projections the runner wrote - q / k / v / gate through ref.py's mm() on the golden's attn_norm,
// the Q4_K weights dequantised and the activations through the Q8_K path mm() uses - and runs the
// family's fused decode step (glimmer::kernels::glm_attn_decode_step, the CPU twin: the engine's
// per-step entry) over them TOKEN BY TOKEN (rows = 1, the decode loop's shape, so the ring's wrap
// and the global store's host/VRAM tiers behave exactly as they do on the card), then writes the
// step's seams back as raw f32 files for the runner to grade against the goldens.
//
// The seams, per layer (all [T][...] f32, row-major, the runner reshapes them to the golden's):
//   out-<il>-qnorm / knorm   Qcur_normed / Kcur_normed - the step's first stage, the shared QK RMS-norm
//                            (for a local layer this is the pre-rope value: the step's own scratch is
//                            rotated in place by the RoPE stage, so the driver makes the same
//                            glimmer_qk_rms_norm call the step's stage 1 makes - the same kernel on the
//                            same inputs, the same bits, the pattern glm_attn_ref_test grades on)
//   out-<il>-qrope / krope   Qcur_rope / Kcur_rope (local layers only) - copied out of the step's own
//                            scratch after the step (its post-RoPE q / k, the decode's actual input)
//   out-<il>-attn            attn_out - the step's decode output, pre-gate
//   out-<il>-sig / gated     attn_gate_sig / attn_gated - the step's output-gate stage
//
// I/O: <workdir>/config.txt (key=value; T, n_layer, n_heads, n_kv, head_dim, eps, freq_base, window,
// split, fmt, local = the per-layer is_local flags) + in-<il>-{q,k,v,gate,qnw,knw}.f32; the outputs
// above. The K/V store is the caller's choice of format (fmt: 0 F32 - the goldens' path, 1 FP16,
// 2 INT8-g32, 3 the family's INT4-g32); the local layers' ring carries glm_ring_capacity(window)
// slots (the plan's window + 16) and the global layer's store splits at `split` (host tier [0, split),
// VRAM window [split, T) - the runner's T/2, the tiny test's 20-at-40 rule). No GGUF, no GLD, no
// goldens here: the runner owns all of that; this is the kernels' side only.
#include "glimmer/kernels/glm_attn.hpp"

#include "saguaro/kernels/glimmer_attn.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using maya::kernels::GlmAttnShapes;
using glimmer::kernels::GlmGlobalStore;
using glimmer::kernels::GlmRingStore;
using glimmer::kernels::GlmStepBufs;

std::map<std::string, std::string> read_config(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("glm_step_driver: cannot open " + path);
    std::map<std::string, std::string> cfg;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) throw std::runtime_error("glm_step_driver: bad config line: " + line);
        cfg[line.substr(0, eq)] = line.substr(eq + 1);
    }
    return cfg;
}

double cfg_f(const std::map<std::string, std::string>& cfg, const std::string& key) {
    const auto it = cfg.find(key);
    if (it == cfg.end()) throw std::runtime_error("glm_step_driver: config has no " + key);
    return std::strtod(it->second.c_str(), nullptr);
}

long long cfg_i(const std::map<std::string, std::string>& cfg, const std::string& key) {
    return (long long) std::llround(cfg_f(cfg, key));
}

std::vector<int> cfg_local(const std::map<std::string, std::string>& cfg, long long n_layer) {
    const auto it = cfg.find("local");
    if (it == cfg.end()) throw std::runtime_error("glm_step_driver: config has no local");
    std::vector<int> out;
    size_t start = 0;
    while (start <= it->second.size()) {
        const size_t comma = it->second.find(',', start);
        const std::string tok = it->second.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    if ((long long) out.size() != n_layer)
        throw std::runtime_error("glm_step_driver: local has " + std::to_string(out.size()) + " entries, expected " +
                                 std::to_string(n_layer));
    return out;
}

std::vector<float> read_f32(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("glm_step_driver: cannot open " + path);
    const std::streamoff n = in.tellg();
    in.seekg(0);
    if (n < 0 || (size_t) n % 4 != 0) throw std::runtime_error(path + ": not a whole number of f32");
    std::vector<float> v((size_t) n / 4);
    if (!v.empty()) in.read((char*) v.data(), n);
    return v;
}

void write_f32(const std::string& path, const float* p, size_t n) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("glm_step_driver: cannot write " + path);
    out.write((const char*) p, (std::streamsize) n * 4);
    if (!out) throw std::runtime_error("glm_step_driver: short write " + path);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <workdir>\n", argv[0]);
        return 2;
    }
    try {
        const std::string work = argv[1];
        const auto cfg = read_config(work + "/config.txt");
        const long long T = cfg_i(cfg, "T"), n_layer = cfg_i(cfg, "n_layer"), n_heads = cfg_i(cfg, "n_heads"),
                        n_kv = cfg_i(cfg, "n_kv"), head_dim = cfg_i(cfg, "head_dim"),
                        window = cfg_i(cfg, "window"), split = cfg_i(cfg, "split");
        const int fmt = (int) cfg_i(cfg, "fmt");
        const float eps = (float) cfg_f(cfg, "eps");
        const float freq_base = (float) cfg_f(cfg, "freq_base");
        const std::vector<int> local = cfg_local(cfg, n_layer);
        if (T < 1 || n_layer < 1 || n_heads < 1 || n_kv < 1 || head_dim < 32 || split < 0 || split > T)
            throw std::runtime_error("glm_step_driver: bad geometry (T, n_layer, heads, n_kv, head_dim, split)");
        const long long qdim = n_heads * head_dim, kdim = n_kv * head_dim;
        const GlmAttnShapes s{1, n_heads, n_kv, head_dim};
        // the step picks its split count by the policy over the resolved views (rows = 1: one view,
        // len <= T), so the partials are sized for the policy's worst case
        const long long splits_max = maya::kernels::glimmer_attn_splits_for(T);
        std::vector<float> partials(
            (size_t) maya::kernels::glimmer_attn_partials_elems(1, n_kv, splits_max, s.gqa(), head_dim));
        std::vector<float> q_normed((size_t) qdim), k_normed((size_t) kdim);
        std::vector<maya::kernels::GlmKvView> views((size_t) n_kv), views_host((size_t) n_kv);
        std::vector<glimmer::kernels::GlmAppendPlan> plan(1), plan_host(1);
        const long long ring_cap = glimmer::kernels::glm_ring_capacity(window);
        for (long long il = 0; il < n_layer; ++il) {
            const std::string p = std::to_string(il);
            const bool is_local = local[(size_t) il] != 0;
            std::vector<float> q = read_f32(work + "/in-" + p + "-q.f32"), k = read_f32(work + "/in-" + p + "-k.f32"),
                              v = read_f32(work + "/in-" + p + "-v.f32"),
                              gate = read_f32(work + "/in-" + p + "-gate.f32"),
                              qnw = read_f32(work + "/in-" + p + "-qnw.f32"),
                              knw = read_f32(work + "/in-" + p + "-knw.f32");
            if (q.size() != (size_t) T * qdim || k.size() != (size_t) T * kdim || v.size() != (size_t) T * kdim ||
                gate.size() != (size_t) T * qdim || qnw.size() != (size_t) head_dim || knw.size() != (size_t) head_dim)
                throw std::runtime_error("glm_step_driver: layer " + p + ": an input's size is off");
            std::vector<float> qnorm((size_t) T * qdim), knorm((size_t) T * kdim), attn((size_t) T * qdim),
                sig((size_t) T * qdim), gated((size_t) T * qdim);
            std::vector<float> qrope, krope;
            if (is_local) {
                qrope.resize((size_t) T * qdim);
                krope.resize((size_t) T * kdim);
            }
            GlmRingStore ring;
            GlmGlobalStore global;
            std::vector<float> store_bufs;
            if (is_local) {
                store_bufs.resize((size_t) ring_cap * n_kv * head_dim * 2);
                const size_t half = (size_t) ring_cap * n_kv * head_dim;
                ring.k = store_bufs.data();
                ring.v = store_bufs.data() + half;
                ring.capacity = ring_cap;
                ring.window = window;
                ring.fmt = fmt;
            } else {
                // [host_k][host_v][vram_k][vram_v]: the host tier [0, split), the VRAM window [split, T)
                const size_t hrec = (size_t) split * n_kv * head_dim, vrec = (size_t) (T - split) * n_kv * head_dim;
                store_bufs.resize(2 * (hrec + vrec));
                float* b = store_bufs.data();
                global.host_k = b;
                global.host_v = b + hrec;
                global.vram_k = b + 2 * hrec;
                global.vram_v = b + 2 * hrec + vrec;
                global.host_cap = split;
                global.vram_cap = T - split;
                global.split = split;
                global.n = 0;
                global.fmt = fmt;
            }
            GlmStepBufs bufs;
            bufs.q_normed = q_normed.data();
            bufs.k_normed = k_normed.data();
            bufs.views = views.data();
            bufs.views_host = views_host.data();
            bufs.plan = plan.data();
            bufs.plan_host = plan_host.data();
            bufs.partials = partials.data();
            for (long long t = 0; t < T; ++t) {
                const int64_t pos = t;
                const float* qt = q.data() + (size_t) t * qdim;
                const float* kt = k.data() + (size_t) t * kdim;
                const float* vt = v.data() + (size_t) t * kdim;
                const float* gt = gate.data() + (size_t) t * qdim;
                float* an = attn.data() + (size_t) t * qdim;
                float* gn = gated.data() + (size_t) t * qdim;
                float* sg = sig.data() + (size_t) t * qdim;
                if (is_local) {
                    // the local layers' pre-rope norm seam: the shared kernel call the step's stage 1
                    // makes (the step's own scratch is rotated in place by its RoPE stage)
                    maya::kernels::glimmer_qk_rms_norm(qt, qnw.data(), qnorm.data() + (size_t) t * qdim, n_heads,
                                                       head_dim, eps, nullptr);
                    maya::kernels::glimmer_qk_rms_norm(kt, knw.data(), knorm.data() + (size_t) t * kdim, n_kv,
                                                       head_dim, eps, nullptr);
                }
                glimmer::kernels::glm_attn_decode_step(
                    qt, kt, vt, gt, qnw.data(), knw.data(), &pos, is_local, freq_base, eps,
                    is_local ? &ring : nullptr, is_local ? nullptr : &global, s, fmt, 0, bufs, an, gn, sg, nullptr);
                if (is_local) {
                    // the step's scratch after the step: the post-RoPE q / k the decode read
                    std::memcpy(qrope.data() + (size_t) t * qdim, q_normed.data(), (size_t) qdim * sizeof(float));
                    std::memcpy(krope.data() + (size_t) t * kdim, k_normed.data(), (size_t) kdim * sizeof(float));
                } else {
                    std::memcpy(qnorm.data() + (size_t) t * qdim, q_normed.data(), (size_t) qdim * sizeof(float));
                    std::memcpy(knorm.data() + (size_t) t * kdim, k_normed.data(), (size_t) kdim * sizeof(float));
                }
            }
            write_f32(work + "/out-" + p + "-qnorm.f32", qnorm.data(), qnorm.size());
            write_f32(work + "/out-" + p + "-knorm.f32", knorm.data(), knorm.size());
            if (is_local) {
                write_f32(work + "/out-" + p + "-qrope.f32", qrope.data(), qrope.size());
                write_f32(work + "/out-" + p + "-krope.f32", krope.data(), krope.size());
            }
            write_f32(work + "/out-" + p + "-attn.f32", attn.data(), attn.size());
            write_f32(work + "/out-" + p + "-sig.f32", sig.data(), sig.size());
            write_f32(work + "/out-" + p + "-gated.f32", gated.data(), gated.size());
        }
        std::printf("glm_step_driver: %lld layers x %lld tokens, ring %lld (window %lld), global split %lld, fmt %d\n",
                    n_layer, T, ring_cap, window, split, fmt);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "glm_step_driver: %s\n", e.what());
        return 1;
    }
    return 0;
}