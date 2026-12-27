// src/core/mtp.cpp - see include/saguaro_qfn/core/mtp.hpp.
#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/core/capture_lock.hpp"
#include "saguaro_qfn/core/devnotes.hpp"
#include "saguaro_qfn/core/emulate.hpp"
#include "saguaro_qfn/core/mtp.hpp"
#include "saguaro_qfn/core/mtp_gguf.hpp"
#include "saguaro_qfn/core/mtp_prefill_elision.hpp"
#include "saguaro_qfn/program/window_plan.hpp"   // drafter_end_cell: the one figure the pump's need shares
#include "saguaro_qfn/core/pin_budget.hpp"
#include "saguaro_qfn/kernels/qsa_prompt_attn.hpp"
#include "saguaro_qfn/core/coupled_draft.hpp"
#include "saguaro_qfn/core/spec_prob.hpp"
#include "saguaro_qfn/core/verify_method.hpp"   // the temperature table set_draft_sampling reads (the header it used without including)
#include "saguaro_qfn/core/on_device.hpp"
#include "saguaro_qfn/core/progress.hpp"

#include "saguaro_qfn/core/native_head.hpp"
#include "saguaro_qfn/core/peer_experts.hpp"
#include "saguaro_qfn/platform/memory.hpp"
#include "saguaro_qfn/kernels/bf16_gemv.hpp"
#include "saguaro_qfn/kernels/cpu/expert.hpp"
#include "saguaro_qfn/kernels/elementwise.hpp"
#include "saguaro_qfn/kernels/fused_gr.hpp"
#include "saguaro_qfn/kernels/gr.hpp"
#include "saguaro_qfn/kernels/kv_q4.hpp"
#include "saguaro_qfn/kernels/kv_q8.hpp"
#include "saguaro_qfn/kernels/native_moe.hpp"
#include "saguaro_qfn/kernels/native_mmvq.hpp"
#include "saguaro_qfn/kernels/rdna_mall.hpp"   // SAGUARO_RDNA_MALL: the drafter's weights are the hot set (mark_hot)
#include "saguaro_qfn/kernels/native_qsa.hpp"
#include "saguaro_qfn/kernels/native_rope.hpp"
#include "saguaro_qfn/kernels/mrope.hpp"
#include "saguaro_qfn/kernels/mtp_head2.hpp"
#include "saguaro_qfn/kernels/native_router.hpp"
#include "saguaro_qfn/kernels/qsa.hpp"
#include "saguaro_qfn/kernels/qsa_decode_attn.hpp"
#include "saguaro_qfn/kernels/quantize_act.hpp"
#include "saguaro_qfn/kernels/rope.hpp"
#include "saguaro_qfn/kernels/router_top10.hpp"
#include "saguaro_qfn/kernels/s2_expert_grouped.hpp"
#include "saguaro_qfn/kernels/sampler.hpp"
#include "saguaro_qfn/kernels/shared_expert.hpp"
#include "saguaro_qfn/kernels/verify_kernels.hpp"
#include "saguaro_qfn/kernels/ngram.hpp"
#include "saguaro_qfn/kernels/gfx_arch.hpp"

#include <algorithm>
#include <optional>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>
#if defined(_WIN32)
#include <intrin.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

#ifdef SAGUARO_NATIVE_EXPERTS
#include "ggml.h"   // --mtp-q4: the head rows' and projections' formats, dequantized and requantized at load
#endif
#include <saguaro_qfn/core/guarded_waits.hpp>   // last: from here on a whole-device wait is checked

#if defined(SAGUARO_GPU_METAL)
#include "saguaro_qfn/core/step.hpp"   // MU-6a: the Step interface (model_step) the rewired seam calls through
// The Metal backend's MTP drafter (metal/src/engine/window.cpp, beside the decode window it reads): load, prefill and
// draft hand over to it; bind has nothing to bind there.
namespace strata::metal_engine {
bool mtp_load(const std::string& rt_dir, int max_t, std::string& err);
void mtp_kv_register(const strata::core::QsaState* st, const strata::core::SessionState* owner);   // the drafter's K/V
                                                          // state and the session that owns it: the window binds `st`
                                                          // to the slot that holds `owner` (one set per slot)
bool mtp_prefill(const strata::core::QsaState* kv, const int32_t* next_tokens, int64_t n, int64_t cell0,
                 std::string& err);
bool mtp_draft(const strata::core::QsaState* kv, int T, const int32_t* tokens, int64_t p, int a, int max_steps,
               int32_t* drafts, float* probs, float min_p, int* n_drafts, std::string& err);
}  // namespace strata::metal_engine
#endif

namespace strata::core {
namespace {

constexpr float EPS = 1e-6f;

// #783 PR-i: SAGUARO_MTP_CATCHUP_ALL=1 catches the drafter's K/V up for the whole verified window, rejected rows included
bool mtp_catchup_all() {
    static const bool on = [] {
        const char* v = std::getenv("SAGUARO_MTP_CATCHUP_ALL");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}
// SAGUARO_MTP_Q8_SM60 (with SAGUARO_Q8_SM60): the drafter's own Q8_0 matrices (the draft head's subset,
// the projections) run on the Pascal GEMV too (the drafts differ in rounding only: the Pascal kernel sums in another
// order; the replies do not depend on the drafts).  ON by default on a Pascal (cc 6.x) card since PA9, as
// SAGUARO_Q8_SM60 is; =0 turns it off, =1 forces it on any card for tests.  The packing asks
// native_q8_0_sm60_pack*, which declines (the GGUF layout stays) when SAGUARO_Q8_SM60=0 turned the main kernel off.
bool mtp_q8_sm60() {
#if defined(__HIPCC__)
    return false;   // (as q8_sm60_on: a CUDA kernel for one NVIDIA chip, HIP builds never run it)
#else
    static const int env = [] {
        const char* v = std::getenv("SAGUARO_MTP_Q8_SM60");
        return v != nullptr && v[0] != '\0' ? (std::atoi(v) == 0 ? 0 : 1) : -1;
    }();
    if (env > 0) return true;
    if (env == 0) return false;
    static int ok[16] = {};   // per device: 1 a Pascal card (cc 6.x), -1 not, 0 not asked yet
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaGetLastError();
        ok[dev] = strata::cc_major_of(major) == 6 ? 1 : -1;
    }
    return ok[dev] > 0;
#endif
}
constexpr int GGML_Q8_0 = 8;
constexpr int GGML_Q4_0 = 2;
constexpr int GGML_Q6_K = 14;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

bool mapped(size_t bytes, void** h, void** d) {
    if (strata::core::host_alloc_guarded(h, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

strata::kernels::QsaShapes shapes_of(const ModelGeometry& g) { return qsa_shapes(g); }

// 64-bit seek/tell on a `FILE*`: `fseek`/`ftell` take a 32-bit `long` on Windows and would wrap past 2 GiB.
#if defined(_WIN32)
#define STRATA_FILE_SEEK64(f, o, w) _fseeki64((f), (long long) (o), (w))
#define STRATA_FILE_TELL64(f) _ftelli64(f)
#else
#define STRATA_FILE_SEEK64(f, o, w) fseeko((f), (off_t) (o), (w))
#define STRATA_FILE_TELL64(f) ftello(f)
#endif

bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    // Loader fix (0.1.15+loaderfix.2): `ifstream::read` reaches the disk as 4095-byte reads on MSVC - the same
    // split `load_experts_ranges` had - so the drafter's 111 MiB dense blob paid 4 KiB per operation on a cold
    // start.  `fread` passes a request bigger than the stream buffer straight to `ReadFile()`.
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    // A `FILE*` has no destructor and the short-read path below returns early: the guard closes on every path.
    struct Closer {
        FILE* f;
        ~Closer() { if (f != nullptr) std::fclose(f); }
    } closer{f};
    if (STRATA_FILE_SEEK64(f, 0, SEEK_END) != 0) return false;
    const long long n = (long long) STRATA_FILE_TELL64(f);
    if (n < 0 || STRATA_FILE_SEEK64(f, 0, SEEK_SET) != 0) return false;
#if !defined(_WIN32)
    strata::platform::advise_willneed(fileno(f), 0, (uint64_t) n);
#endif
    out.resize((size_t) n);
    return n == 0 || std::fread(out.data(), 1, (size_t) n, f) == (size_t) n;
}

}  // namespace

MtpDrafter::~MtpDrafter() {
    if (cs_) cudaStreamSynchronize(cs_);
    for (auto& e : prefill_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : prefill_dev_exec_) if (e) cudaGraphExecDestroy(e);
    if (pf_dev_) cudaFree(pf_dev_);
    if (dense4_) cudaFree(dense4_);
    for (auto& e : round_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : step_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : round_exec_c_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : step_exec_c_) if (e) cudaGraphExecDestroy(e);
    // SAGUARO_MTP_DRAFT_PASSES: the front graphs and the pass drafter's attention scratch
    for (auto& e : roundf_exec_) if (e) cudaGraphExecDestroy(e);
    if (pass_attn_scratch_) cudaFree(pass_attn_scratch_);
    if (cparams_) cudaFree(cparams_);
    if (cring_) cudaFree(cring_);
    if (dinv_) cudaFree(dinv_);
    if (cscratch_) cudaFree(cscratch_);
    if (h_cparams_) strata::core::host_free_guarded(h_cparams_);
    if (h_chist_) strata::core::host_free_guarded(h_chist_);
    if (h_q_) strata::core::host_free_guarded(h_q_);
    if (cs_) cudaStreamDestroy(cs_);
    if (side_) cudaStreamDestroy(side_);
    if (sh_fork_) cudaEventDestroy(sh_fork_);
    if (sh_join_) cudaEventDestroy(sh_join_);
    if (owns_weights_ && dense_) {
        for (const auto& t : tensors_)   // the SAGUARO_MTP_Q8_SM60 registrations first (a no-op for the rest)
            if (t.kind == "q8_0") strata::kernels::native_q8_0_sm60_release(dense_ + t.off);
        cudaFree(dense_);
    }
    if (owns_weights_ && experts_) cudaFree(experts_);
    if (state_arena_) cudaFree(state_arena_);
    if (arena_) cudaFree(arena_);
    if (head_logits_) cudaFree(head_logits_);
    if (owns_draft_head_ && dhead_) {
        strata::kernels::native_q6_k_unpack(dhead_);
        strata::kernels::native_q8_0_sm60_release(dhead_);
        cudaFree(dhead_);
    }
    if (owns_draft_head_ && dvocab_) cudaFree(dvocab_);
#if !defined(SAGUARO_GPU_METAL)
    if (owns_head2_ && head2_) cudaFree(head2_);   // the copy: this drafter's own, or the shared one's (not freed here)
    if (head2_scratch_) cudaFree(head2_scratch_);
    if (head2_guess_) cudaFree(head2_guess_);
#endif
    if (ev_chain_) cudaEventDestroy(ev_chain_);
    for (cudaEvent_t e : ev_step_) if (e) cudaEventDestroy(e);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_row_, h_out_, h_prob_, h_force_};
    for (void* h : hosts) if (h) strata::core::host_free_guarded(h);
}

const float* MtpDrafter::f32(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "f32") return (const float*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::bf16(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "bf16") return (const uint16_t*) (dense_ + t.off);
    return nullptr;
}
const void* MtpDrafter::q8(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "q8_0") return dense_ + t.off;
    return nullptr;
}
const void* MtpDrafter::wq(const char* name, int& type) const {
    if (dense4_ != nullptr)
        for (const auto& e : q4_off_)
            if (e.first == name) { type = GGML_Q4_0; return dense4_ + e.second; }
    type = GGML_Q8_0;
    return q8(name);
}

// --mtp-q4: every Q8_0 tensor of dense.bin as Q4_0 (ggml's reference quantizer), in one device buffer
bool MtpDrafter::make_q4_dense(const std::vector<uint8_t>& blob, std::string& err) {
    strata::mem_route::Scope weights_scope{strata::mem_route::Owner::weights};   // p2-route-allocs (MEM-1)
#ifdef SAGUARO_NATIVE_EXPERTS
    uint64_t total = 0;
    std::vector<std::pair<const Tensor*, uint64_t>> plan;
    for (const auto& t : tensors_) {
        if (t.kind != "q8_0" || t.cols % 32 != 0) continue;
        plan.push_back({&t, total});
        total += ((uint64_t) t.rows * (uint64_t) (t.cols / 32) * 18 + 255) & ~255ull;
    }
    std::vector<uint8_t> host((size_t) total);
    std::vector<float> row;
    const auto* q8t = ggml_get_type_traits(GGML_TYPE_Q8_0);
    for (const auto& [t, off] : plan) {
        row.resize((size_t) t->cols);
        const uint64_t in_row = (uint64_t) (t->cols / 32) * 34, out_row = (uint64_t) (t->cols / 32) * 18;
        for (int64_t r = 0; r < t->rows; ++r) {
            q8t->to_float(blob.data() + t->off + (uint64_t) r * in_row, row.data(), t->cols);
            ggml_quantize_chunk(GGML_TYPE_Q4_0, row.data(), host.data() + off + (uint64_t) r * out_row, 0, 1, t->cols,
                                nullptr);
        }
        q4_off_.push_back({t->name, off});
    }
    if (strata::mem_route::routed_cudaMalloc((void**) &dense4_, (size_t) total) != cudaSuccess) { err = "mtp: the Q4_0 projections do not fit"; return false; }
    cudaMemcpy(dense4_, host.data(), (size_t) total, cudaMemcpyHostToDevice);
    vram_ += total;
    std::fprintf(stderr, "saguaro mtp: --mtp-q4: %zu projections as Q4_0 (%.1f MiB)\n", plan.size(), (double) total / 1048576.0);
    return true;
#else
    (void) blob;
    err = "mtp: --mtp-q4 needs a build with native experts (ggml)";
    return false;
#endif
}

// --mtp-q4: the draft head's subset rows as Q4_0 (dequantized from the main head's format)
bool MtpDrafter::make_q4_head(std::string& err) {
#ifdef SAGUARO_NATIVE_EXPERTS
    const int64_t N = g_->n_embd;
    const auto* tt = ggml_get_type_traits((ggml_type) head_->type());
    if (tt == nullptr || tt->to_float == nullptr || N % 32 != 0) { err = "mtp: --mtp-q4 cannot read the head's format"; return false; }
    const size_t in_row = head_->row_bytes(), out_row = (size_t) (N / 32) * 18;
    std::vector<uint8_t> src((size_t) n_dvocab_ * in_row), dst((size_t) n_dvocab_ * out_row);
    if (cudaMemcpy(src.data(), dhead_, src.size(), cudaMemcpyDeviceToHost) != cudaSuccess) { err = "mtp: reading the draft head"; return false; }
    std::vector<float> row((size_t) N);
    for (int64_t r = 0; r < n_dvocab_; ++r) {
        tt->to_float(src.data() + (size_t) r * in_row, row.data(), N);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, row.data(), dst.data() + (size_t) r * out_row, 0, 1, N, nullptr);
    }
    // the Q4_0 rows replace the subset in place (they are smaller)
    if (cudaMemcpy(dhead_, dst.data(), dst.size(), cudaMemcpyHostToDevice) != cudaSuccess) { err = "mtp: writing the draft head"; return false; }
    dhead_type_ = GGML_Q4_0;
    std::fprintf(stderr, "saguaro mtp: --mtp-q4: draft head over %lld tokens as Q4_0 (%.1f MiB read per step, was %.1f)\n",
                 (long long) n_dvocab_, (double) dst.size() / 1048576.0, (double) src.size() / 1048576.0);
    return true;
#else
    err = "mtp: --mtp-q4 needs a build with native experts (ggml)";
    return false;
#endif
}

bool MtpDrafter::draft_vocab_raw(std::vector<uint8_t>& raw, int64_t n_vocab) const {
    if (!gguf_src_ || !dvocab_path_.empty()) {
        if (!read_file(vocab_file(), raw)) return false;
        // PolyStrata's loader's validation (9fb8d0ce0's load_draft_vocab_file: strict alignment, bounds and
        // duplicates), on the file's own ids: a whole number of int32s, every id inside the vocabulary, none
        // twice.  A file that fails any of it is skipped, as an unreadable one is - the draft head is the whole
        // head.  The synthesized prefix below is ours (ids 0..nv-1) and needs no check.
        if (raw.size() < 4 || raw.size() % 4 != 0) {
            std::fprintf(stderr, "saguaro mtp: %s is not a whole number of int32 token ids; the subset is skipped\n",
                         vocab_file().c_str());
            raw.clear();
            return false;
        }
        const int64_t n = (int64_t) (raw.size() / 4);
        std::vector<bool> seen((size_t) n_vocab, false);
        for (int64_t i = 0; i < n; ++i) {
            int32_t id;
            std::memcpy(&id, raw.data() + (size_t) i * 4, 4);
            if (id < 0 || id >= n_vocab) {
                std::fprintf(stderr, "saguaro mtp: %s has token id %d outside 0..%lld; the subset is skipped\n",
                             vocab_file().c_str(), id, (long long) n_vocab);
                raw.clear();
                return false;
            }
            if (seen[(size_t) id]) {
                std::fprintf(stderr, "saguaro mtp: %s repeats token id %d; the subset is skipped\n",
                             vocab_file().c_str(), id);
                raw.clear();
                return false;
            }
            seen[(size_t) id] = true;
        }
        return true;
    }
    const int64_t nv = std::min<int64_t>(kGgufDraftVocab, n_vocab);
    raw.resize((size_t) nv * 4);
    for (int32_t i = 0; i < (int32_t) nv; ++i) std::memcpy(raw.data() + (size_t) i * 4, &i, 4);
    return true;
}

bool MtpDrafter::load(const std::string& rt_dir, const ModelGeometry& g, SessionState& ss, int max_t, std::string& err,
                      int64_t window, const MtpDrafter* shared) {
    strata::mem_route::Scope weights_scope{strata::mem_route::Owner::weights};   // p2-route-allocs (MEM-1): draft-model weights
#if defined(SAGUARO_GPU_METAL)
    (void) window; (void) shared;
    g_ = &g;
    ss_ = &ss;
    max_t_ = max_t;
    // the drafter's K/V lives in the window (window_kv_pools); its extent is the trunk's, so snapshots carry it
    st_.max_cells = ss.qsa_states != nullptr ? ss.qsa_states[0].max_cells : 0;
    strata::core::model_step().mtp_kv_register(&st_, &ss);
    return strata::core::model_step().mtp_load(rt_dir, max_t, err);
#endif
    cudaGetDevice(&device_);   // a layer split's last stage on another GPU: the drafter lives there
    g_ = &g;
    ss_ = &ss;
    if (ple_ss_ == nullptr) ple_ss_ = &ss;
    max_t_ = max_t;
    rt_dir_ = rt_dir;
    if (max_t < 1 || max_t > strata::kernels::kVerifyMaxT) { err = "mtp: max_t out of range"; return false; }
    if (shared != nullptr) {
        if (shared->device_ != device_ || shared->g_ != &g || shared->dense_ == nullptr ||
            shared->experts_ == nullptr || shared->rt_dir_ != rt_dir) {
            err = "mtp: incompatible shared weights";
            return false;
        }
        dense_ = shared->dense_;
        experts_ = shared->experts_;
        tensors_ = shared->tensors_;
        owns_weights_ = false;
        owns_draft_head_ = false;
        hnorm_stream_ = shared->hnorm_stream_;   // (a --batch slot's drafter: the solo drafter's --mtp-hnorm)
    }
    // Loader fix (0.1.15+loaderfix.2): the two reads below are the whole “drafter files” cost; reporting
    // them apart from the rest of the stage is what makes the next regression visible.
    const auto t_files = std::chrono::steady_clock::now();
    // --mtp <GGUF>: the runtime files built here from the file's NextN block (core/mtp_gguf.hpp), not read from a folder
    std::error_code fs_ec;
    gguf_src_ = shared != nullptr ? shared->gguf_src_ : std::filesystem::is_regular_file(rt_dir, fs_ec);
    MtpGgufRt grt;
#if !defined(SAGUARO_GPU_METAL)   // (Metal's drafter reads the GGUF itself: metal/src/engine/window.cpp)
    if (gguf_src_ && shared == nullptr) {
        const auto t_build = std::chrono::steady_clock::now();
        if (!mtp_rt_from_gguf(rt_dir, {g.n_embd, g.n_ff, g.n_expert, g.hc, g.hc_lr}, grt, err)) return false;
        std::fprintf(stderr, "saguaro mtp: draft layer built from blk.%d of %s in %.1f s (its experts as Q2_0)\n", grt.block,
                     rt_dir.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t_build).count());
    }
#endif
    // ---- the index and the dense weights
    if (shared == nullptr && gguf_src_) {
        for (const auto& e : grt.index) tensors_.push_back({e.name, e.kind, e.rows, e.cols, e.off, e.bytes});
        cudaError_t alloc;
        {
            const strata::core::DeviceNote dense_note("the MTP drafter's dense weights (from the GGUF)", (uint64_t) grt.dense.size());
            alloc = strata::mem_route::routed_cudaMalloc((void**) &dense_, grt.dense.size());
        }
        if (alloc != cudaSuccess) { err = "mtp: dense weights allocation failed (" + std::string(cudaGetErrorString(alloc)) + ")"; return false; }
        cudaMemcpy(dense_, grt.dense.data(), grt.dense.size(), cudaMemcpyHostToDevice);
        vram_ += grt.dense.size();
        if (q4_ && !make_q4_dense(grt.dense, err)) return false;
        // SAGUARO_RDNA_MALL: the drafter's dense tensors are the hot set - their loads stay normal (rdna_mall.hpp)
        for (const auto& t : tensors_) strata::kernels::rdna_mall::mark_hot((const uint8_t*) dense_ + t.off);
        for (const auto& q : q4_off_) strata::kernels::rdna_mall::mark_hot((const uint8_t*) dense4_ + q.second);
        grt.dense = {};
    } else if (shared == nullptr) {
        std::ifstream idx(rt_dir + "/dense.txt");
        if (!idx) { err = "mtp: cannot open " + rt_dir + "/dense.txt (run tools/mtp_rt.py)"; return false; }
        std::string line;
        while (std::getline(idx, line)) {
            if (line.empty()) continue;
            std::istringstream is(line);
            Tensor t;
            is >> t.name >> t.kind >> t.rows >> t.cols >> t.off >> t.bytes;
            if (!is) { err = "mtp: malformed dense.txt line: " + line; return false; }
            tensors_.push_back(t);
        }
        // a drafter of another shape (Flash-Next's 2560 wide beside a Qwen4 model, or the reverse) is refused here
        for (const auto& t : tensors_)
            if (t.name == "fc_embedding.weight" && (t.rows != g.n_embd || t.cols != g.n_embd)) {
                err = "mtp: " + rt_dir + " is a drafter " + std::to_string(t.cols) + " wide, this engine's model is " +
                      std::to_string(g.n_embd) + " (a drafter of another model)";
                return false;
            }
        std::vector<uint8_t> blob;
        if (!read_file(rt_dir + "/dense.bin", blob)) { err = "mtp: cannot read dense.bin"; return false; }
        // P124e (round 5, manager card): the drafter's VRAM is accounted by name too (the load's table).
        cudaError_t alloc;
        {
            const strata::core::DeviceNote dense_note("the MTP drafter's dense weights (dense.bin)", (uint64_t) blob.size());
            alloc = strata::mem_route::routed_cudaMalloc((void**) &dense_, blob.size());
        }
        if (alloc != cudaSuccess) {
            size_t free_bytes = 0, total_bytes = 0;
            const cudaError_t info = cudaMemGetInfo(&free_bytes, &total_bytes);
            err = "mtp: dense weights allocation failed (" + std::string(cudaGetErrorString(alloc)) +
                  "), requested " + std::to_string(blob.size() >> 20) + " MiB, CUDA0 free " +
                  (info == cudaSuccess ? std::to_string(free_bytes >> 20) + " MiB" : "unknown");
            return false;
        }
        cudaMemcpy(dense_, blob.data(), blob.size(), cudaMemcpyHostToDevice);
        vram_ += blob.size();
        if (q4_ && !make_q4_dense(blob, err)) return false;
        // SAGUARO_RDNA_MALL: the drafter's dense tensors are the hot set - their loads stay normal (rdna_mall.hpp)
        for (const auto& t : tensors_) strata::kernels::rdna_mall::mark_hot((const uint8_t*) dense_ + t.off);
        for (const auto& q : q4_off_) strata::kernels::rdna_mall::mark_hot((const uint8_t*) dense4_ + q.second);
    }
    // ---- the 512 routed experts, one blob each
    if (shared == nullptr && gguf_src_) {
        const uint64_t bytes = (uint64_t) g.n_expert * strata::kernels::cpu::BLOB;
        if (grt.experts.size() != bytes) { err = "mtp: the GGUF block's experts are not this engine's shape"; return false; }
        cudaError_t experts_alloc;
        {
            const strata::core::DeviceNote experts_note("the MTP drafter's expert blobs (from the GGUF)", bytes);
            experts_alloc = strata::mem_route::routed_cudaMalloc((void**) &experts_, bytes);
        }
        if (experts_alloc != cudaSuccess) { err = "mtp: the drafter's experts do not fit in VRAM"; return false; }
        cudaMemcpy(experts_, grt.experts.data(), bytes, cudaMemcpyHostToDevice);
        vram_ += bytes;
    } else if (shared == nullptr) {
        const uint64_t bytes = (uint64_t) g.n_expert * strata::kernels::cpu::BLOB;
        // Loader fix (0.1.15+loaderfix.2): each 64 MiB read below reached the disk as ~16k 4095-byte reads under
        // MSVC's `basic_filebuf::xsgetn`, which is what made 675 MiB of drafter experts take minutes.
        FILE* f = std::fopen((rt_dir + "/experts.bin").c_str(), "rb");
        if (f == nullptr) { err = "mtp: cannot open experts.bin"; return false; }
        struct Closer {
            FILE* f;
            ~Closer() { if (f != nullptr) std::fclose(f); }
        } closer{f};
        if (STRATA_FILE_SEEK64(f, 0, SEEK_END) != 0 || (uint64_t) STRATA_FILE_TELL64(f) != bytes ||
            STRATA_FILE_SEEK64(f, 0, SEEK_SET) != 0) {
            err = "mtp: experts.bin is not " + std::to_string(g.n_expert) + " experts of this engine's shape";
            return false;
        }
        cudaError_t experts_alloc;
        {   // P124e (round 5, manager card): accounted by name
            const strata::core::DeviceNote experts_note("the MTP drafter's 512 expert blobs (experts.bin)", bytes);
            experts_alloc = strata::mem_route::routed_cudaMalloc((void**) &experts_, bytes);
        }
        if (experts_alloc != cudaSuccess) { err = "mtp: the 512 experts do not fit in VRAM"; return false; }
#if !defined(_WIN32)
        strata::platform::advise_willneed(fileno(f), 0, bytes);
#endif
        std::vector<uint8_t> chunk(64u << 20);
        for (uint64_t off = 0; off < bytes;) {
            const uint64_t n = std::min<uint64_t>(chunk.size(), bytes - off);
            if (std::fread(chunk.data(), 1, (size_t) n, f) != (size_t) n) { err = "mtp: experts.bin is truncated"; return false; }
            cudaMemcpy(experts_ + off, chunk.data(), n, cudaMemcpyHostToDevice);
            off += n;
        }
        vram_ += bytes;
    }
    const char* required[] = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
                              "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.shared_expert.gate_proj.weight",
                              "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"};
    for (const char* n : required) if (!q8(n)) { err = std::string("mtp: ") + n + " is missing (q8_0)"; return false; }
    // SAGUARO_MTP_Q8_SM60 (Pascal default): the projections on the Pascal GEMV (--batch's shared drafters read the
    // same pointers), as packed copies like the main model's: the prompt path's draft_kv reads four of them in the
    // GGUF layout (MMQ); --mtp-q4 reads its Q4_0 copies instead
    if (shared == nullptr && dense4_ == nullptr && mtp_q8_sm60()) {
        int packed = 0;
        uint64_t packed_bytes = 0;
        for (const char* n : required)
            for (const auto& t : tensors_)
                if (t.name == n && t.kind == "q8_0" &&
                    strata::kernels::native_q8_0_sm60_pack_quiet(dense_ + t.off, (int) t.cols, (int) t.rows,
                                                                 ("MTP " + t.name).c_str())) {
                    ++packed;
                    packed_bytes += t.bytes;   // a copy is the same 34 bytes per 32 values
                }
        vram_ += packed_bytes;
        if (packed > 0)
            std::fprintf(stderr, "saguaro mtp: %d of %zu projections on the Pascal Q8_0 GEMV (SAGUARO_MTP_Q8_SM60, %.1f "
                                 "MiB more VRAM)\n", packed, sizeof(required) / sizeof(required[0]),
                         (double) packed_bytes / 1048576.0);
    }

    // ---- the layer's own K/V (dense attention: no indexer state is read)
    const strata::kernels::QsaShapes s = shapes_of(g);
    const int64_t max_cells = ss.qsa_states[ss.qsa_primary()].max_cells;
    // SAGUARO_MTP_DRAFT_PASSES: the pass drafter (set_no_kv) allocates no K/V state of its own - it never
    // appends or attends through its own (the participants' rings carry the drafts' K/V); its window_/cap_
    // and the arena below are still its own, and its front's non-native rope reads the tables
    // pass_borrow_rope took from a slot drafter.
    if (!no_kv_) {
    // KV streaming: the drafter only reads its last `window` cells, so with streaming on its K/V is a ring of the
    // window (plus the cells a round writes ahead of its queries) over a host copy, refilled on a resume. The host copy
    // is pinned after the expert arena has pinned what it could: if it does not fit, the K/V stays whole in VRAM.
    int64_t ring = (window > 0 && window < max_cells) ? window + 4 * (int64_t) max_t + 64 : 0;
    // K8V4 never applies to the drafter: its own attention paths (below, and verify.cpp) handle whole formats
    // only, whatever ring shape it takes (0, a window, or the -1 fully-resident fallback).
    const bool kv_hybrid_was = qsa_kv_hybrid();
    const bool kv_int8_was = qsa_kv_int8();
    qsa_set_kv_hybrid(false);
    if (kv_hybrid_was) qsa_set_kv_int8(true);   // the drafter under --kv k8v4: plain INT8
    // P124e (round 4): the drafter's own context-scaled array (its ring's page table, 1 B per cell) follows its
    // slot the same way - it gets a follow pool when its session's primary state did.
    const bool dfollow = !ext_kv_ && qsa_state_follow(ss.qsa_states[ss.qsa_primary()]);
    struct ExternalKv {   // (the arrays bind_kv() points at are not made)
        explicit ExternalKv(bool on) : on_(on) { if (on_) qsa_set_state_external(true); }
        ~ExternalKv() { if (on_) qsa_set_state_external(false); }
        bool on_;
    } external_kv(ext_kv_);
    uint64_t sb = qsa_state_bytes(g, max_cells, false, ring, false, dfollow);
    cudaError_t dstate_alloc;
    {   // P124e (round 5, manager card): accounted by name (its follow pool, if any, notes itself in qsa_state_init)
        const strata::core::DeviceNote dstate_note("the MTP drafter's K/V state (one carve)", sb);
        dstate_alloc = strata::mem_route::routed_cudaMalloc(&state_arena_, sb);
    }
    if (dstate_alloc != cudaSuccess) { err = "mtp: the K/V state does not fit"; return false; }
    // (its session's host copy grows: so does its own, through the session's host_follow)
    if (qsa_state_init(g, max_cells, state_arena_, st_, &ss.qsa_states[ss.qsa_primary()], ring, false,
                       ss.qsa_states[ss.qsa_primary()].host_elastic >= 0, dfollow) == 0) {
        if (st_.kv_mode == 0) { err = "mtp: state init failed"; return false; }
        std::fprintf(stderr, "saguaro mtp: no pinned RAM left for the draft layer's K/V copy; keeping it in VRAM\n");
        cudaGetLastError();
        cudaFree(state_arena_);
        st_ = QsaState{};
        ring = -1;   // fully resident
        sb = qsa_state_bytes(g, max_cells, false, ring);
        cudaError_t dstate_alloc2;
        {
            const strata::core::DeviceNote dstate_note2("the MTP drafter's K/V state (one carve)", sb);
            dstate_alloc2 = strata::mem_route::routed_cudaMalloc(&state_arena_, sb);
        }
        if (dstate_alloc2 != cudaSuccess) { err = "mtp: the K/V state does not fit"; return false; }
        if (qsa_state_init(g, max_cells, state_arena_, st_, &ss.qsa_states[ss.qsa_primary()], ring) == 0) { err = "mtp: state init failed"; return false; }
    }
    qsa_set_kv_int8(kv_int8_was);
    qsa_set_kv_hybrid(kv_hybrid_was);
    if (!ext_kv_) qsa_state_zero(st_, g, nullptr);
    strata::core::device_sync();
    vram_ += sb;
    }   // (SAGUARO_MTP_DRAFT_PASSES: the no-KV pass drafter skips the state's carve)

    // ---- buffers
    window_ = (window > 0 && window < max_cells) ? window : 0;
    cap_ = (((window_ > 0 ? window_ : max_cells) + 63) / 64) * 64;
    attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, s);
    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t R2 = 2 * T;   // step/pos rows: T catch-up rows + up to T-2 chain steps
    bool ok = mapped(T * 4 + 64, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(R2 * 4 * 4 + 64, (void**) &h_step_, (void**) &m_step_) &&
              mapped(R2 * NH * 4 + 64, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped(64, (void**) &h_row_, (void**) &m_row_) &&
              mapped(T * 4 + 64, (void**) &h_out_, (void**) &m_out_) &&
              mapped(T * 4 + 64, (void**) &h_prob_, (void**) &m_prob_) &&
              (!force_on_ || mapped(64, (void**) &h_force_, (void**) &m_force_));
    if (!ok) { err = "mtp: mapped staging failed"; return false; }
    if (h_force_ != nullptr) for (int j = 0; j < 16; ++j) h_force_[j] = -1;
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(R2 * 4); pos_ = b.take<int32_t>(R2 * NH); row_ = b.take<int32_t>(4);
        ident_ = b.take<int32_t>(T * (uint64_t) cap_);
        Rin_ = b.take<float>(T * HC * N); R_ = b.take<float>(T * HC * N);
        emb_ = b.take<float>(T * N); en_ = b.take<float>(T * N); e2_ = b.take<float>(T * N);
        hn_ = b.take<float>(T * HC * N); h2_ = b.take<float>(T * HC * N);
        mixed_ = b.take<float>(T * N); inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); bo_ = b.take<float>(T * N);
        xn_ = b.take<float>(T * HC * N);
        xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes((int) (NH * HD), 8));
        qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>((uint64_t) attn_scratch_floats_);   // the full layer runs one row at a time
        logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); y_ = b.take<float>(T * N);
        sample_ = b.take<float>(T * N);
        {
            const strata::kernels::GrShapes gsh{g.n_embd, g.hc, g.hc_lr};
            uint8_t* gr_mem = b.take<uint8_t>(strata::kernels::gr_workspace_bytes(gsh));
            if (gr_mem != nullptr) strata::kernels::gr_workspace_init(gsh, gr_mem, own_gr_);
        }
        hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
        grp_ptr_ = b.take<unsigned long long>(T * K); grp_start_ = b.take<int32_t>(T * K + 1);
        grp_counts_ = b.take<int32_t>(4);
        hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
        hit_scratch_ = b.take<uint8_t>(strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff));
        sh_scratch_ = (float*) b.take<uint8_t>(strata::kernels::shared_expert_scratch_bytes(g.n_ff));
        x_bf16_ = b.take<uint16_t>(N);
        out_ids_ = b.take<int32_t>(T + 4);
        probs_ = b.take<float>(T + 4);
        arg_scratch_ = b.take<uint8_t>(strata::kernels::argmax_rows_scratch_bytes((int) T));
        top_scratch_ = b.take<uint8_t>(strata::kernels::row_top_prob_scratch_bytes((int) T));
        dummy_inj_ = b.take<float>(HC);
    };
    Bump count;
    carve(count);
    if (strata::mem_route::routed_cudaMalloc(&arena_, count.used) != cudaSuccess) { err = "mtp: buffers do not fit"; return false; }
    cudaMemset(arena_, 0, count.used);
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    vram_ += count.used;
    {
        std::vector<int32_t> id((size_t) (T * (uint64_t) cap_));
        for (uint64_t t = 0; t < T; ++t)
            for (int64_t i = 0; i < cap_; ++i) id[(size_t) (t * (uint64_t) cap_ + (uint64_t) i)] = (int32_t) i;
        cudaMemcpy(ident_, id.data(), id.size() * 4, cudaMemcpyHostToDevice);
    }
    // --pipeline-windows 2 (the forcing graphs): the chain shares its card with stage 1's windows and the next launch
    // on stage 0 waits for it, so its stream gets the highest priority there (SAGUARO_MTP_PRIORITY=0: the default)
    bool prio = false;
#if !defined(SAGUARO_USE_HIP) && !defined(SAGUARO_HIP_GFX906) && !defined(SAGUARO_GPU_METAL)   // (HIP, Metal: the default priority)
    static const bool hi_prio = [] { const char* v = std::getenv("SAGUARO_MTP_PRIORITY"); return v == nullptr || std::atoi(v) != 0; }();
    int prio_lo = 0, prio_hi = 0;
    // (SAGUARO_SLOT_ADMIT: the slot drafters share their card with prompt reads too)
    static const bool beside_reads = [] {
        const char* v = std::getenv("SAGUARO_SLOT_ADMIT");
        const char* p = std::getenv("SAGUARO_PIPED_CONCURRENT_PRIO");
        return v != nullptr && std::atoi(v) != 0 && (p == nullptr || std::atoi(p) != 0);
    }();
    if ((force_on_ || beside_reads) && hi_prio && cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi) == cudaSuccess)
        prio = cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, prio_hi) == cudaSuccess;
    cudaGetLastError();
#endif
#if defined(SAGUARO_USE_HIP) && !defined(SAGUARO_HIP_GFX906)
    // engine-latency, SAGUARO_MTP_HIP_PRIO (default on gfx1200/gfx1201, =1 elsewhere opt-in, =0 off): the draft stream at the
    // highest priority.  ROCm hands out hardware queues per priority (GPU_MAX_HW_QUEUES per level), so the drafter gets a
    // queue of its own: its round no longer waits behind the commit graph that the verifier's stream launched just before
    // it (the commit is only needed by the next window, and now runs beside the draft).  R9700, UD-Q4_K_XL: draft wall
    // 5.8 -> 3.5 ms a window (notes-latency.md).
    {
        static const bool hip_prio = [] {
            if (const char* v = std::getenv("SAGUARO_MTP_HIP_PRIO"); v != nullptr && *v != 0) return std::atoi(v) != 0;
            int dev = 0;
            cudaDeviceProp prop{};
            return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                   strata::kernels::gfx_arch_is_gfx12(prop.gcnArchName);
        }();
        int lo = 0, hi = 0;
        if (hip_prio && hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess)
            prio = hipStreamCreateWithPriority(&cs_, hipStreamNonBlocking, hi) == hipSuccess;
        (void) cudaGetLastError();
    }
#endif
    if (!prio && cudaStreamCreateWithFlags(&cs_, cudaStreamNonBlocking) != cudaSuccess) { err = "mtp: stream"; return false; }
#if !defined(SAGUARO_USE_HIP)
    if (cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&sh_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&sh_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "mtp: streams";
        return false;
    }
#else
    // HIP keeps the shared expert on cs_, so nothing uses this branch stream, and #1240 stopped creating it and its two
    // events (an R9700 lost prompt speed with them after the first request).  On gfx103x the stream's existence alone
    // makes prompts read faster: RX 6800, Windows, SAGUARO_HIP_PROMPT_F16=1, a 7.9K-token prompt at 798-808 tok/s
    // with it and 584-596 without, all of it in the prompt path's "wait copy" phase (3,081 -> 75 ms); the two events
    // change nothing.  So gfx103x creates the stream and no other HIP card does.  SAGUARO_MTP_SIDE_STREAM=1 / =0 forces
    // either.
    {
        int dev = 0;
        cudaDeviceProp prop{};
        bool on = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                  std::strncmp(prop.gcnArchName, "gfx103", 6) == 0;
        if (const char* v = std::getenv("SAGUARO_MTP_SIDE_STREAM"); v != nullptr && *v != 0) on = std::atoi(v) != 0;
        if (on && cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking) != cudaSuccess) {
            err = "mtp: streams";
            return false;
        }
    }
#endif
    const double files_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_files).count();
    if (shared != nullptr) {
        std::fprintf(stderr, "saguaro mtp: shared draft weights, %.0f MiB of private state and buffers\n",
                     (double) vram_ / 1048576.0);
    } else {
        std::fprintf(stderr, "saguaro mtp: draft layer loaded, %.0f MiB of VRAM (experts %.0f, dense %.0f), files read in %.2f s (%.0f MiB/s)\n",
                     (double) vram_ / 1048576.0, (double) g.n_expert * strata::kernels::cpu::BLOB / 1048576.0,
                     (double) tensors_.back().off / 1048576.0, files_s,
                     files_s > 0 ? ((double) g.n_expert * strata::kernels::cpu::BLOB + (double) tensors_.back().off) /
                                       1048576.0 / files_s : 0.0);
    }
    return true;
}

namespace {
// SAGUARO_MTP_FULL_HEAD=1 (a diagnostic): draft over the whole vocabulary (the main head itself) instead of
// rt/draft_vocab.bin's subset - the reference head, to measure what the subset costs in acceptance
bool full_head_env() {
    static const bool on = [] { const char* v = std::getenv("SAGUARO_MTP_FULL_HEAD"); return v && v[0] == '1'; }();
    return on;
}
#if !defined(SAGUARO_GPU_METAL)
// SAGUARO_MTP_HEAD2=1 (opt-in; PolyStrata's STRATA_QWEN4_DRAFT_HEAD2): the draft's guesses from a 2-bit copy of
// the whole output matrix (kernels/mtp_head2.hpp) instead of the head product over the subset's rows - every token
// of the vocabulary guessable, for the copy's 152 MiB.  Off: the head is as it was.  The Metal engine keeps its
// own drafter, so the switch and the kernels are CUDA and HIP only.
bool head2_env() {
    static const bool on = [] { const char* v = std::getenv("SAGUARO_MTP_HEAD2"); return v && v[0] == '1'; }();
    return on;
}
#endif
}  // namespace

bool MtpDrafter::top2_env() {
    static const bool on = [] { const char* v = std::getenv("SAGUARO_MTP_TOP2"); return v && v[0] == '1'; }();
    return on;
}

// SAGUARO_MTP_TOP2=1 (a diagnostic for tree drafts): draft j's runner-up under the draft layer, from the head logits
// the step just wrote (row 0), on the host.  Slow; only for measuring what a second branch would have caught.
void MtpDrafter::record_top2(int j) {
    const int64_t nv = dhead_ != nullptr ? n_dvocab_ : n_vocab_;
    if ((int64_t) lg_host_.size() < nv) lg_host_.resize((size_t) nv);
    if ((int) top2_.size() < max_t_) top2_.assign((size_t) max_t_, -1);
    if (j < 0 || j >= max_t_) return;
    if (cudaMemcpy(lg_host_.data(), head_logits_, (size_t) nv * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        top2_[(size_t) j] = -1;
        return;
    }
    int64_t b1 = -1, b2 = -1;
    for (int64_t i = 0; i < nv; ++i) {
        const float v = lg_host_[(size_t) i];
        if (b1 < 0 || v > lg_host_[(size_t) b1]) { b2 = b1; b1 = i; }
        else if (b2 < 0 || v > lg_host_[(size_t) b2]) b2 = i;
    }
    top2_[(size_t) j] = b2 < 0 ? -1 : dhead_ != nullptr ? dvocab_host_[(size_t) b2] : (int32_t) b2;
}

uint64_t MtpDrafter::bind_bytes(uint64_t head_row_bytes, int64_t n_vocab) const {
    uint64_t bytes = head_logits_ ? 0 : (uint64_t) max_t_ * (uint64_t) n_vocab * sizeof(float);
    if (dhead_ == nullptr && owns_draft_head_ && !full_head_env()) {
        if (gguf_src_ && dvocab_path_.empty()) {
            const uint64_t nv = (uint64_t) std::min<int64_t>(kGgufDraftVocab, n_vocab);
            bytes += nv * head_row_bytes + nv * 4;
        } else if (FILE* f = std::fopen(vocab_file().c_str(), "rb")) {
            std::fseek(f, 0, SEEK_END);
            const long size = std::ftell(f);
            std::fclose(f);
            if (size >= 4 && size % 4 == 0) bytes += (uint64_t) (size / 4) * head_row_bytes + (uint64_t) size;
        }
    }
#if !defined(SAGUARO_GPU_METAL)
    if (head2_env()) {
        // SAGUARO_MTP_HEAD2: the 2-bit copy, its scratch and the guess array reserve on top of the subset's -
        // bind() has not run, so whether its guards refuse is not known here, and over-reserving is the safe
        // direction (the expert cache is sized before bind)
        bytes += strata::kernels::mtp_head2_bytes(n_vocab) + strata::kernels::mtp_head2_scratch_bytes(n_vocab) +
                 (uint64_t) max_t_ * sizeof(strata::kernels::MtpHead2Guess);
    }
#endif
    // coupled draft sampling (SAGUARO_SPEC_COUPLED=1 only): an upper bound - the id -> subset map, the penalty ring,
    // the split scratch (64 lists of 64 entries at most) and the parameters
    if (coupled_draft_env() && cparams_ == nullptr)
        bytes += (uint64_t) n_vocab * 4 + (uint64_t) (kCoupledHistCap + max_t_) * 4 + 64ull * 64ull * 8ull + 4096;
    return bytes;
}

bool MtpDrafter::setup_coupled(std::string& err) {
    const int64_t nv = dhead_ != nullptr ? n_dvocab_ : n_vocab_;
    const size_t scratch = strata::kernels::coupled_draft_scratch_bytes((int) nv);
    if (scratch == 0) {
        std::fprintf(stderr, "saguaro mtp: SAGUARO_SPEC_COUPLED: %lld draft logits are too wide for the coupled sampler; "
                             "argmax drafts\n", (long long) nv);
        return true;
    }
    const size_t ring = (size_t) (kCoupledHistCap + max_t_) * sizeof(int32_t);
    if (strata::mem_route::routed_cudaMalloc((void**) &cparams_, sizeof(strata::kernels::SamplerParams)) != cudaSuccess ||
        strata::mem_route::routed_cudaMalloc((void**) &cring_, ring) != cudaSuccess || strata::mem_route::routed_cudaMalloc(&cscratch_, scratch) != cudaSuccess ||
        !mapped(sizeof(strata::kernels::SamplerParams), (void**) &h_cparams_, (void**) &m_cparams_) ||
        !mapped((size_t) kCoupledHistCap * sizeof(int32_t), (void**) &h_chist_, (void**) &m_chist_)) {
        err = "mtp: the coupled draft sampler's buffers do not fit";
        return false;
    }
    // the drafts' q lists: the temperature table (core/verify_method.hpp) picks rejection sampling for EVERY
    // sampled request, and setup cannot know the next request's temperature, so the buffer goes with the machinery
    if (!mapped((size_t) max_t_ * (size_t) kSpecQStride * sizeof(int32_t), (void**) &h_q_, (void**) &m_q_)) {
        err = "mtp: the draft distributions' buffer does not fit";
        return false;
    }
    cudaMemset(cring_, 0xff, ring);   // -1: no token
    std::fill(h_chist_, h_chist_ + kCoupledHistCap, -1);
    vram_ += sizeof(strata::kernels::SamplerParams) + ring + scratch;
    if (dhead_ != nullptr) {   // token id -> subset index (-1: not in the draft head), for the penalties
        std::vector<int32_t> sub((size_t) n_dvocab_), inv((size_t) n_vocab_, -1);
        cudaMemcpy(sub.data(), dvocab_, sub.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < sub.size(); ++i)
            if (sub[i] >= 0 && sub[i] < n_vocab_ && inv[(size_t) sub[i]] < 0) inv[(size_t) sub[i]] = (int32_t) i;
        if (strata::mem_route::routed_cudaMalloc((void**) &dinv_, inv.size() * sizeof(int32_t)) != cudaSuccess) {
            err = "mtp: the coupled draft sampler's token map does not fit";
            return false;
        }
        cudaMemcpy(dinv_, inv.data(), inv.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        vram_ += inv.size() * sizeof(int32_t);
    }
    if (strata::core::device_sync() != cudaSuccess) {
        err = std::string("mtp: coupled setup: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    coupled_ok_ = true;
    std::fprintf(stderr, "saguaro mtp: coupled draft sampling on (SAGUARO_SPEC_COUPLED): sampled requests draft by "
                         "sampling the draft head's distribution over %lld tokens; the temperature table "
                         "(core/verify_method.hpp) verifies them by rejection sampling - the verifier accepts with "
                         "min(1, p/q) and resamples the residual - and greedy requests by greedy match\n", (long long) nv);
    return true;
}

void MtpDrafter::set_draft_sampling(const strata::kernels::SamplerParams& sp) {
    // THE one method decision per request: the temperature table (core/verify_method.hpp, SPEC DRAFT-1 - no
    // per-engine switch).  The greedy band keeps the argmax drafts and the exact-match rule; the sampled band
    // drafts by sampling and verifies by rejection sampling (core/spec_prob.hpp).
    coupled_active_ = coupled_ok_ && strata::core::verify_method_for_request(sp) == strata::core::VerifyMethod::kRejection;
    if (!coupled_active_) return;
    *h_cparams_ = sp;   // read by the next round graph (after the previous one has synced)
    std::fill(h_chist_, h_chist_ + kCoupledHistCap, -1);
}

void MtpDrafter::set_draft_history(const int32_t* tail, int64_t n_tail, int32_t next) {
    if (!coupled_active_) return;
    const int h = coupled_hist_len(h_cparams_->penalty_last_n, kCoupledHistCap);
    coupled_hist_base(tail, n_tail, next, h, h_chist_ + (kCoupledHistCap - h));
}

namespace {
// #474: what to change when the draft head's token subset does not fit the VRAM left - a smaller subset that setup
// ships (data/draft_vocab_*.bin; their token counts below), and how to pick it.  The start used to stop at "the draft
// head does not fit" with no hint.  Text only, after the failure: nothing changes for a start that fits.
void draft_head_hint(int64_t n_tokens, int64_t row_bytes) {
    size_t free_b = 0, total_b = 0;
    const bool have_free = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
    auto mib = [&](int64_t n) { return (double) (n * row_bytes) / 1048576.0; };
    std::string free_s;
    if (have_free) {
        char b[64];
        std::snprintf(b, sizeof(b), " and %.0f MiB is free", (double) free_b / 1048576.0);
        free_s = b;
    }
    std::fprintf(stderr, "saguaro mtp: the draft head over %lld tokens needs %.0f MiB of VRAM%s.\n",
                 (long long) n_tokens, mib(n_tokens), free_s.c_str());
    struct Subset { const char* name; int64_t tokens; const char* what; };
    static const Subset smaller[] = {{"cyrillic", 58963, "English, code and the Cyrillic script"},
                                     {"en", 40525, "English and code"}};
    std::string opts;
    for (const Subset& s : smaller)
        if (s.tokens < n_tokens) {
            char b[160];
            std::snprintf(b, sizeof(b), "%s--draft-vocab %s (%s, ~%.0f MiB)", opts.empty() ? "" : " or ", s.name,
                          s.what, mib(s.tokens));
            opts += b;
        }
    if (!opts.empty())
        std::fprintf(stderr, "saguaro mtp: hint: a smaller draft vocabulary needs less VRAM: %s. Start once with it - "
                             "START-HERE.bat --draft-vocab en (Windows) or ./setup.sh --draft-vocab en - and the model "
                             "keeps it (\"draft_vocab\" in its strata-*.json config); or a smaller --context in "
                             "setup.\n",
                     opts.c_str());
    else
        std::fprintf(stderr, "saguaro mtp: hint: this is already the smallest shipped draft vocabulary: a smaller "
                             "--context (or closing what else uses the GPU) leaves it room.\n");
}
}  // namespace

bool MtpDrafter::bind(const WeightTable& wt, const NativeHead* head, const float* window_R, std::string& err,
                      const MtpDrafter* shared) {
    strata::mem_route::Scope weights_scope{strata::mem_route::Owner::weights};   // p2-route-allocs (MEM-1): draft-model head weights
#if defined(SAGUARO_GPU_METAL)
    (void) wt; (void) head; (void) window_R; (void) err; (void) shared;
    return true;
#endif
    const OnDevice on_device(device_);
    wt_ = &wt;
    head_ = head;
    window_R_ = window_R;
    const WeightRef* wo = wt.find("output.weight");
    if (!wo) { err = "mtp: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;
    if (head == nullptr || !head->loaded()) { err = "mtp: the draft layer needs the native head (--native)"; return false; }
    if (head_logits_ == nullptr &&
        strata::mem_route::routed_cudaMalloc((void**) &head_logits_, (size_t) max_t_ * (size_t) n_vocab_ * sizeof(float)) != cudaSuccess) {
        err = "mtp: the draft logits do not fit";
        return false;
    }
    if (shared != nullptr) {
        if (shared->head_ != head || shared->device_ != device_ ||
            shared->n_vocab_ != n_vocab_) {
            err = "mtp: incompatible shared draft head";
            return false;
        }
        dhead_ = shared->dhead_;
        dhead_type_ = shared->dhead_type_;   // the subset's type (the main head's, or Q4_0): -1 failed every --batch-mtp step
        dvocab_ = shared->dvocab_;
        n_dvocab_ = shared->n_dvocab_;
        owns_draft_head_ = false;
        head2_ = shared->head2_;   // the 2-bit copy is the shared drafter's (read-only); the scratch and the guess array are this slot's
        head2_rows_ = shared->head2_rows_;
        owns_head2_ = false;
    }
#if !defined(SAGUARO_GPU_METAL)
    // SAGUARO_MTP_HEAD2=1 (opt-in; PolyStrata's STRATA_QWEN4_DRAFT_HEAD2): the guesses from a 2-bit copy of the
    // whole output matrix (record_rest's head2 branch scores them).  Upstream's mutual exclusions, in our
    // spellings: not with a one-token window (the block does not guess then - upstream's window != 1), not with
    // a draft vocabulary subset (the subset is the user's choice of what the head covers), not with --mtp-q4
    // head (it re-quantizes the subset head this replaces), not with the coupled / spec-prob samplers (they read
    // the head's logits, which the copy leaves unwritten), and not with the head on another card (the pack reads
    // the head's rows where they are).  Each refusal prints and leaves the head as it was.
    if (head2_env() && head2_ == nullptr && shared == nullptr) {
        const bool subset_file = !dvocab_path_.empty() || (!gguf_src_ && std::filesystem::exists(vocab_file()));
        if (max_t_ <= 1) {
            std::fprintf(stderr, "saguaro mtp: SAGUARO_MTP_HEAD2=1 refused: the draft window is one token (--mtp-max-t 1, --no-draft); the block does not guess (the head is left as it is)\n");
        } else if (head->type() != GGML_Q6_K) {
            std::fprintf(stderr, "saguaro mtp: SAGUARO_MTP_HEAD2=1 refused: output.weight is not Q6_K (type %d); the 2-bit copy packs Q6_K rows (the head is left as it is)\n",
                         head->type());
        } else if (g_->n_embd != 2048) {
            std::fprintf(stderr, "saguaro mtp: SAGUARO_MTP_HEAD2=1 refused: the head's rows are not 2,048 wide (the head is left as it is)\n");
        } else if (head->device() >= 0 && head->device() != device_) {
            std::fprintf(stderr, "saguaro mtp: SAGUARO_MTP_HEAD2=1 refused: the head is on another card (a layer split's stage); the 2-bit copy packs the head's rows where they are (the head is left as it is)\n");
        } else if (q4_head_) {
            std::fprintf(stderr, "saguaro mtp: SAGUARO_MTP_HEAD2=1 refused: --mtp-q4 head re-quantizes the subset head this replaces (drop one)\n");
        } else if (subset_file) {
            std::fprintf(stderr, "saguaro mtp: SAGUARO_MTP_HEAD2=1 refused: the draft vocabulary subset (%s) names what the head covers; the copy would scan the whole vocabulary (drop the subset)\n",
                         vocab_file().c_str());
        } else if (coupled_draft_env()) {
            std::fprintf(stderr, "saguaro mtp: SAGUARO_MTP_HEAD2=1 refused: the coupled draft sampler (SAGUARO_SPEC_COUPLED) reads the head's logits, which the 2-bit copy leaves unwritten (drop one)\n");
        } else {
            head2_rows_ = n_vocab_;
            const size_t copy_b = strata::kernels::mtp_head2_bytes(head2_rows_);
            const size_t scr_b = strata::kernels::mtp_head2_scratch_bytes(head2_rows_);
            const size_t guess_b = (size_t) max_t_ * sizeof(strata::kernels::MtpHead2Guess);
            if (strata::mem_route::routed_cudaMalloc((void**) &head2_, copy_b) != cudaSuccess ||
                strata::mem_route::routed_cudaMalloc((void**) &head2_scratch_, scr_b) != cudaSuccess ||
                strata::mem_route::routed_cudaMalloc((void**) &head2_guess_, guess_b) != cudaSuccess) {
                std::fprintf(stderr, "saguaro mtp: SAGUARO_MTP_HEAD2=1 refused: the 2-bit copy (%.0f MiB) does not fit (the head is left as it is)\n",
                             (double) copy_b / 1048576.0);
                if (head2_) cudaFree(head2_);
                if (head2_scratch_) cudaFree(head2_scratch_);
                if (head2_guess_) cudaFree(head2_guess_);
                head2_ = head2_scratch_ = head2_guess_ = nullptr;
                head2_rows_ = 0;
            } else {
                std::string why;
                try {
                    strata::kernels::mtp_head2_pack(head_->weights(), (int) g_->n_embd, head2_rows_, head2_, cs_);
                    const cudaError_t se = strata::core::device_sync();
                    if (se != cudaSuccess) why = cudaGetErrorString(se);
                } catch (const std::exception& ex) {
                    why = ex.what();
                }
                if (why.empty()) {
                    owns_head2_ = true;
                    vram_ += (uint64_t) copy_b + scr_b + guess_b;
                    std::fprintf(stderr, "saguaro mtp: the draft's guesses from a 2-bit copy of the output matrix (%lld rows, %.0f MiB)\n",
                                 (long long) head2_rows_, (double) copy_b / 1048576.0);
                } else {
                    std::fprintf(stderr, "saguaro mtp: SAGUARO_MTP_HEAD2=1 refused: %s (the head is left as it is)\n", why.c_str());
                    if (head2_) cudaFree(head2_);
                    if (head2_scratch_) cudaFree(head2_scratch_);
                    if (head2_guess_) cudaFree(head2_guess_);
                    head2_ = head2_scratch_ = head2_guess_ = nullptr;
                    head2_rows_ = 0;
                }
            }
        }
    }
    if (head2_ != nullptr && shared != nullptr && head2_scratch_ == nullptr) {
        // a --batch-mtp slot: the copy is the shared drafter's (read-only); the scratch and the guess array are its own
        const size_t scr_b = strata::kernels::mtp_head2_scratch_bytes(head2_rows_);
        const size_t guess_b = (size_t) max_t_ * sizeof(strata::kernels::MtpHead2Guess);
        if (strata::mem_route::routed_cudaMalloc((void**) &head2_scratch_, scr_b) != cudaSuccess ||
            strata::mem_route::routed_cudaMalloc((void**) &head2_guess_, guess_b) != cudaSuccess) {
            err = "mtp: the shared 2-bit draft head's scratch does not fit";
            return false;
        }
        vram_ += (uint64_t) scr_b + guess_b;
    }
#endif
    // the draft head's token subset, when tools/draft_vocab.py wrote one
    if (dhead_ == nullptr && shared == nullptr && !full_head_env() && head2_ == nullptr) {
        std::vector<uint8_t> raw;
        if (draft_vocab_raw(raw, n_vocab_) && raw.size() >= 4 && raw.size() % 4 == 0) {
            n_dvocab_ = (int64_t) (raw.size() / 4);
            const int64_t row_bytes = (int64_t) head->row_bytes();   // a vocabulary row of the native head
            if (strata::mem_route::routed_cudaMalloc((void**) &dvocab_, raw.size()) != cudaSuccess ||
                strata::mem_route::routed_cudaMalloc((void**) &dhead_, (size_t) (n_dvocab_ * row_bytes)) != cudaSuccess) {
                err = "mtp: the draft head does not fit";
                draft_head_hint(n_dvocab_, row_bytes);
                return false;
            }
            cudaMemcpy(dvocab_, raw.data(), raw.size(), cudaMemcpyHostToDevice);
            dvocab_host_.resize((size_t) n_dvocab_);
            std::memcpy(dvocab_host_.data(), raw.data(), raw.size());
            const int head_dev = head->device();
            if (head_dev >= 0 && head_dev != device_) {
                // the main head is on another card (the drafter on the first stage of a layer split, 0.1.44): the rows are
                // gathered where the head is and the subset copied over once
                void* tmp = nullptr;
                int32_t* dv = nullptr;
                bool ok_x = true;
                {
                    const OnDevice on_head(head_dev);
                    ok_x = strata::mem_route::routed_cudaMalloc((void**) &tmp, (size_t) (n_dvocab_ * row_bytes)) == cudaSuccess &&
                           strata::mem_route::routed_cudaMalloc((void**) &dv, raw.size()) == cudaSuccess &&
                           cudaMemcpy(dv, raw.data(), raw.size(), cudaMemcpyHostToDevice) == cudaSuccess;
                    if (ok_x) {
                        strata::kernels::gather_rows((const uint8_t*) head->weights(), row_bytes, dv, n_dvocab_,
                                                     (uint8_t*) tmp, nullptr);
                        ok_x = strata::core::device_sync() == cudaSuccess;
                    }
                }
                ok_x = ok_x && cudaMemcpy(dhead_, tmp, (size_t) (n_dvocab_ * row_bytes), cudaMemcpyDeviceToDevice) == cudaSuccess;
                {
                    const OnDevice on_head(head_dev);
                    if (tmp) cudaFree(tmp);
                    if (dv) cudaFree(dv);
                }
                if (!ok_x) { err = "mtp: the draft head's rows could not be copied from the head's card"; return false; }
            } else {
                strata::kernels::gather_rows((const uint8_t*) head->weights(), row_bytes, dvocab_, n_dvocab_, dhead_, nullptr);
            }
            strata::core::device_sync();
            vram_ += (uint64_t) (n_dvocab_ * row_bytes) + raw.size();
            std::fprintf(stderr, "saguaro mtp: draft head over %lld tokens (%.1f MiB)\n", (long long) n_dvocab_,
                         (double) (n_dvocab_ * row_bytes) / 1048576.0);
            dhead_type_ = head->type();
            if (q4_head_ && !make_q4_head(err)) return false;
            if (dhead_type_ == 14 && strata::kernels::native_q6_k_packed_enabled())   // SAGUARO_Q6_PACKED=1
                strata::kernels::native_q6_k_pack(dhead_, (int) (row_bytes / 210) * 256, (int) n_dvocab_,
                                                  "MTP draft head");
            // SAGUARO_MTP_Q8_SM60 (Pascal default): the subset on the Pascal GEMV like the main head, but packed in
            // place - nothing but record_rest's native_mmvq reads it (the prompt path never does), and a copy would
            // cost its size again
            if (dhead_type_ == GGML_Q8_0 && owns_draft_head_ && mtp_q8_sm60() && row_bytes == g_->n_embd / 32 * 34 &&
                strata::kernels::native_q8_0_sm60_pack_in_place(dhead_, (int) g_->n_embd, (int) n_dvocab_,
                                                                "MTP draft head"))
                std::fprintf(stderr, "saguaro mtp: the draft head on the Pascal Q8_0 GEMV (SAGUARO_MTP_Q8_SM60)\n");
        }
    }
    if (coupled_draft_env() && cparams_ == nullptr && !setup_coupled(err)) return false;
    return true;
}

// SAGUARO_MTP_PROFILE=1 (measurement only): GPU stamps between the draft layer's stages in the round graph and in every
// step graph (each stamp is one more node, so the totals run a little high); the per-stage averages are printed every
// 300 rounds with SAGUARO_DRAFT_TIMING's line.  Off: no stamp is recorded and nothing changes.
namespace {
constexpr int kMpSlots = 24;
constexpr int kMpGraphs = 17;   // the round graph (0) and the steps 1..16
const char* const kMpNames[kMpSlots] = {"-", "embed+fc_emb", "hnorm+fc_hidden+add", "hc-read attn", "k/v+append",
                                        "q+norm-rope", "attention", "gate+o_proj", "hc-read mlp", "router",
                                        "experts", "shared", "combine+write", "hc-read mixer", "head gemv",
                                        "argmax+prob", "select", "", "", "", "", "", "", ""};
struct MtpProf {
    bool on = false;
    unsigned long long* d = nullptr;
    std::vector<unsigned long long> h;
    int base = -1;   // the graph being captured (-1: none, no stamps)
    double sum[2][kMpSlots] = {};
    int64_t n[2] = {0, 0};
    MtpProf() {
        const char* e = std::getenv("SAGUARO_MTP_PROFILE");
        on = e != nullptr && e[0] == '1';
    }
    void init() {
        if (!on || d != nullptr) return;
        if (strata::mem_route::routed_cudaMalloc((void**) &d, (size_t) kMpSlots * kMpGraphs * 8) != cudaSuccess) { on = false; d = nullptr; (void) cudaGetLastError(); return; }
        cudaMemset(d, 0, (size_t) kMpSlots * kMpGraphs * 8);
        h.assign((size_t) kMpSlots * kMpGraphs, 0);
    }
    void stamp(int i, cudaStream_t cs) const {
        if (on && d != nullptr && base >= 0) strata::kernels::gpu_stamp(d, base * kMpSlots + i, cs);
    }
    void collect(int n_steps_run) {   // after the round's sync: the round graph and steps 1..n_steps_run-1
        if (!on || d == nullptr) return;
        cudaMemcpy(h.data(), d, h.size() * 8, cudaMemcpyDeviceToHost);
        for (int gi = 0; gi < n_steps_run && gi < kMpGraphs; ++gi) {
            const unsigned long long* s = h.data() + (size_t) gi * kMpSlots;
            const int k = gi == 0 ? 0 : 1;
            unsigned long long prev = s[0];
            if (prev == 0) continue;
            for (int i = 1; i < kMpSlots; ++i) {
                if (s[i] == 0 || s[i] < prev) continue;
                sum[k][i] += (double) (s[i] - prev);
                prev = s[i];
            }
            ++n[k];
        }
    }
    void report() {
        for (int k = 0; k < 2; ++k) {
            if (n[k] == 0) continue;
            std::string out;
            char b[96];
            double tot = 0;
            for (int i = 1; i < kMpSlots; ++i) {
                if (sum[k][i] <= 0) continue;
                tot += sum[k][i];
                std::snprintf(b, sizeof b, " %s %.3f", kMpNames[i], sum[k][i] / 1e6 / (double) n[k]);
                out += b;
            }
            std::fprintf(stderr, "saguaro mtp profile (%s, ms per graph over %lld):%s | total %.3f\n", k == 0 ? "round" : "step",
                         (long long) n[k], out.c_str(), tot / 1e6 / (double) n[k]);
            for (double& x : sum[k]) x = 0;
            n[k] = 0;
        }
    }
};
MtpProf g_mp;

// SAGUARO_VERIFY_NODES=1 also lists the draft graphs' nodes (kernel names on HIP; counts on CUDA)
void mtp_list_nodes(cudaGraph_t graph, const char* what) {
    if (std::getenv("SAGUARO_VERIFY_NODES") == nullptr || graph == nullptr) return;
#if defined(SAGUARO_GPU_METAL)
    (void) what;    // Metal has no graph nodes to list
#else
#if defined(SAGUARO_USE_HIP)
    using NodeT = hipGraphNode_t;
    using NodeTypeT = hipGraphNodeType;
#define MTP_GET_NODES hipGraphGetNodes
#define MTP_NODE_TYPE hipGraphNodeGetType
#else
    using NodeT = cudaGraphNode_t;
    using NodeTypeT = cudaGraphNodeType;
#define MTP_GET_NODES cudaGraphGetNodes
#define MTP_NODE_TYPE cudaGraphNodeGetType
#endif
    size_t nn = 0;
    MTP_GET_NODES(graph, nullptr, &nn);
    std::vector<NodeT> nodes(nn);
    MTP_GET_NODES(graph, nodes.data(), &nn);
    std::vector<std::pair<std::string, int>> kinds;
    for (NodeT nd : nodes) {
        NodeTypeT ty;
        MTP_NODE_TYPE(nd, &ty);
        std::string name = "type" + std::to_string((int) ty);
#if defined(SAGUARO_USE_HIP)
        if (ty == hipGraphNodeTypeKernel) {
            hipKernelNodeParams kp{};
            if (hipGraphKernelNodeGetParams(nd, &kp) == hipSuccess && kp.func != nullptr) {
                const char* fn = hipKernelNameRefByPtr(kp.func, nullptr);
                if (fn != nullptr) name = fn;
            }
        }
#else
        if (ty == cudaGraphNodeTypeKernel) name = "kernel";
#endif
        bool found = false;
        for (auto& k : kinds)
            if (k.first == name) { ++k.second; found = true; break; }
        if (!found) kinds.push_back({name, 1});
    }
#undef MTP_GET_NODES
#undef MTP_NODE_TYPE
    std::fprintf(stderr, "saguaro mtp: the %s graph has %zu nodes:", what, nn);
    for (auto& k : kinds) std::fprintf(stderr, "\n %4d x %.110s", k.second, k.first.c_str());
    std::fprintf(stderr, "\n");
#endif
}
}  // namespace

// The layer for T rows.  full = false stops after the K/V append (the prompt only needs the cache).
bool MtpDrafter::record_forward(int T, int step_row0, cudaStream_t cs, std::string& err) {
    // step_row0 >= 0: the full layer on step rows [step_row0, +T); step_row0 < 0: K/V only on rows [-1 - step_row0, +T)
    const bool full = step_row0 >= 0;
    if (full && T != 1) { err = "mtp: the full layer runs one row at a time (its attention scratch is sized for one)"; return false; }
    if (!record_front(T, full ? step_row0 : -1 - step_row0, cs, err)) return false;
    return !full || record_rest(step_row0, cs, err);
}

bool MtpDrafter::record_front(int T, int row0, cudaStream_t cs, std::string& err, bool append) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const QsaShapes s = shapes_of(g);
    const int32_t* step = step_ + row0 * 4;
    const int32_t* pos = pos_ + row0 * NH;
    // --mtp-q4: each projection's format and weights for this pass (Q8_0 unless the Q4_0 copies exist)
    int wt_fc_embedding, wt_fc_hidden, wt_k_proj, wt_v_proj;
    const void* wp_fc_embedding = wq("fc_embedding.weight", wt_fc_embedding);
    const void* wp_fc_hidden = wq("fc_hidden.weight", wt_fc_hidden);
    const void* wp_k_proj = wq("self_attn.k_proj.weight", wt_k_proj);
    const void* wp_v_proj = wq("self_attn.v_proj.weight", wt_v_proj);
    try {
        // ---- the two input branches
        const WeightRef* we = wt_->find("token_embd.weight");
        if (!we) { err = "mtp: token_embd.weight is missing"; return false; }
        g_mp.stamp(0, cs);
        if (const NativeEmbed* ne = native_embed()) {   // plan v0.3 P6: the GGUF-form table
            ne->gather_dev(tok_, T, emb_, cs);
        } else {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            embedding_gather_dev(codes, scales, offsets, tok_, T, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                 (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), emb_, cs);
        }
        native_qsa_rms_norm_weighted(emb_, f32("pre_fc_norm_embedding.weight"), en_, (int) N, T, EPS, cs);
        native_quantize_q8_1(en_, xq_, (int) N, T, cs);
        native_mmvq(wt_fc_embedding, wp_fc_embedding, xq_, e2_, (int) N, (int) N, T, cs);
        g_mp.stamp(1, cs);
        if (hnorm_stream_)   // --mtp-hnorm stream: one RMS per stream, each scaled by its slice of the weight
            native_qsa_rms_norm_grouped(Rin_, f32("pre_fc_norm_hidden.weight"), hn_, (int) N, (int) HC, (int) (T * HC), EPS, cs);
        else
            native_qsa_rms_norm_weighted(Rin_, f32("pre_fc_norm_hidden.weight"), hn_, (int) (HC * N), T, EPS, cs);
        for (int c0 = 0; c0 < T * HC; c0 += 8) {
            const int nc = (int) std::min<int64_t>(8, T * HC - c0);
            native_quantize_q8_1(hn_ + (size_t) c0 * N, xq_, (int) N, nc, cs);
            native_mmvq(wt_fc_hidden, wp_fc_hidden, xq_, h2_ + (size_t) c0 * N, (int) N, (int) N, nc, cs);
        }
        add_streams_broadcast(h2_, e2_, R_, N, (int) HC, T, cs);
        g_mp.stamp(2, cs);
        // ---- the attention hyper-connection
        {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("attn_hyper_connection.hc_norm.weight");
                fa[t].w_down = bf16("attn_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = bf16("attn_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("attn_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj_ + t * HC; fa[t].mixed = mixed_ + t * N;
            }
            fused_gr_read_multi(fa, T, xn_, cs);
        }
        g_mp.stamp(3, cs);
        // ---- attention: K/V into the layer's own cache
        native_quantize_q8_1(mixed_, xq_, (int) N, T, cs);
        native_mmvq(wt_k_proj, wp_k_proj, xq_, kcur_, (int) N, (int) (NKV * HD), T, cs);
        native_mmvq(wt_v_proj, wp_v_proj, xq_, vcur_, (int) N, (int) (NKV * HD), T, cs);
        // #783 PR-d (stuchapin909): the T tokens' K norm, K/V rotation and K/V append each run once over all T rows
        // (every row is independent; the rope keeps its per-token positions). SAGUARO_NO_BATCH_KV_STEP=1 appends per token.
        static const bool no_batch_kv = [] {
            const char* v = std::getenv("SAGUARO_NO_BATCH_KV_STEP");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        // #783 PR-f (stuchapin909): the per-head RMSNorm and the rope fused (bit-identical to the pair, rope_parity
        // check 6; SAGUARO_NO_NORM_ROPE=1 keeps the two; off on HIP until its parity check passes). K rows of one token
        // are consecutive in `pos`, tokens are NH apart, so a one-token window is the fusable case.
        const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);
        if (T == 1 && fuse_nr) {
            native_qsa_rms_norm_rope(kcur_, (int) HD, f32("self_attn.k_norm.weight"), kcur_, (int) NKV, (int) HD,
                                     (int) s.n_rot, EPS, rope_scaling(), pos, cs);
        } else {
            native_qsa_rms_norm_weighted(kcur_, f32("self_attn.k_norm.weight"), kcur_, (int) HD, (int) (T * NKV), EPS, cs);
            for (int t = 0; t < T; ++t) {
                float* kc = kcur_ + t * NKV * HD;
                if (native_rope_enabled()) native_rope_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, rope_scaling(), pos + t * NH, cs);
                else rope_neox_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, st_.cos_tab, st_.sin_tab, pos + t * NH, cs);
            }
        }
        if (st_.kv_rot) {   // rotated K and V (kv_q4.hpp): Q4_0, and INT8 with SAGUARO_KV_ROT=1
            fwht256_inplace_cuda(kcur_, (int64_t) T * NKV, cs);
            fwht256_inplace_cuda(vcur_, (int64_t) T * NKV, cs);
        }
        // stored in the state's own format (#293 appended rotated INT8 K/V as Q4_0, into pools INT8 never has)
        // (SAGUARO_MTP_DRAFT_PASSES: the pass front's `append` false - the appends go into the participants'
        // own rings, one per participant, after the front; the rotation above stays with the state's own
        // format, and the pass graph redoes it on the participants' format before its appends)
        if (!append) {
            g_mp.stamp(4, cs);
            return true;
        }
        if (!no_batch_kv && st_.kv_q4)
            kv_append_q4_steps(st_.k_q4, st_.v_q4, st_.page_table, step, 4, T, kcur_, vcur_, s, cs, &st_.host);
        else if (!no_batch_kv && st_.kv_int8)
            kv_append_q8_steps(st_.k_q, st_.v_q, st_.k_scale, st_.v_scale, st_.page_table, step, 4, kcur_, vcur_,
                               (int) (NKV * HD), T, s, cs, &st_.host);
        else
            for (int t = 0; t < T; ++t) {
                if (st_.kv_q4)
                    kv_append_q4_step(st_.k_q4, st_.v_q4, st_.page_table, step + t * 4, kcur_ + t * NKV * HD,
                                      vcur_ + t * NKV * HD, s, cs, &st_.host);
                else if (st_.kv_int8)
                    kv_append_q8_step(st_.k_q, st_.v_q, st_.k_scale, st_.v_scale, st_.page_table, step + t * 4,
                                      kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st_.host);
                else
                    kv_append_step(st_.k_pool, st_.v_pool, st_.page_table, step + t * 4, kcur_ + t * NKV * HD,
                                   vcur_ + t * NKV * HD, s, cs, &st_.host);
            }
        g_mp.stamp(4, cs);
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

void MtpDrafter::norm_rope(float* data, const float* gamma, int rows, int cols, const int32_t* p, cudaStream_t cs) {
    using namespace strata::kernels;
    const QsaShapes s = shapes_of(*g_);
    native_qsa_rms_norm_weighted(data, gamma, data, cols, rows, EPS, cs);
    if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), p, cs);
    else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st_.cos_tab, st_.sin_tab, p, cs);
}

bool MtpDrafter::record_rest(int step_row, cudaStream_t cs, std::string& err) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = 1;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, NH = g.n_head, HD = g.head_dim;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const int32_t* step = step_ + step_row * 4;
    const int32_t* pos = pos_ + step_row * NH;
    // --mtp-q4: the q and o projections' format and weights (Q8_0 unless the Q4_0 copies exist)
    int wt_q_proj, wt_o_proj;
    const void* wp_q_proj = wq("self_attn.q_proj.weight", wt_q_proj);
    const void* wp_o_proj = wq("self_attn.o_proj.weight", wt_o_proj);
    const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);   // #783 PR-f
    try {
        // ---- dense attention over every cell
        native_mmvq(wt_q_proj, wp_q_proj, xq_, qfull_, (int) N, (int) (NH * 2 * HD), T, cs);
        // all T tokens' q rows at once (the rows of token t sit at pos[t * NH ..], so row r reads pos[r])
        if (fuse_nr) {
            native_qsa_rms_norm_rope(qfull_, (int) (2 * HD), f32("self_attn.q_norm.weight"), qcur_, (int) (T * NH),
                                     (int) HD, (int) s.n_rot, EPS, rope_scaling(), pos, cs);
        } else {
            if (cudaMemcpy2DAsync(qcur_, (size_t) HD * 4, qfull_, (size_t) HD * 2 * 4, (size_t) HD * 4,
                                  (size_t) (T * NH), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "mtp: q split failed";
                return false;
            }
            norm_rope(qcur_, f32("self_attn.q_norm.weight"), (int) (T * NH), (int) HD, pos, cs);
        }
        if (st_.kv_rot) fwht256_inplace_cuda(qcur_, (int64_t) T * NH, cs);
        g_mp.stamp(5, cs);
        const QsaAttnPools pools = qsa_attn_pools(st_);
        if (window_ > 0) window_ids(const_cast<int32_t*>(step), T, (int) window_, ident_, cap_, cs);
        // SAGUARO_QSA_SPLIT_ATTN=1: the draft layer's attention over its window, split the same way
        static const bool split_attn = [] { const char* v = std::getenv("SAGUARO_QSA_SPLIT_ATTN"); return v != nullptr && std::atoi(v) != 0; }();
        if (!(split_attn && qsa_decode_attn_split(qcur_, pools, ident_, step, cap_, s, attn_scratch_, (uint64_t) attn_scratch_floats_, attn_, T, cs)))
        qsa_decode_attn_batch(qcur_, pools, ident_, step, cap_, s, attn_scratch_, attn_, T, cs);
        if (st_.kv_rot) fwht256_inplace_cuda(attn_, (int64_t) T * NH, cs);
        g_mp.stamp(6, cs);
        native_qsa_gate_apply(attn_, qfull_, attn32_, (int) (T * NH), (int) HD, cs);
        native_quantize_q8_1(attn32_, xq_, (int) (NH * HD), T, cs);
        native_mmvq(wt_o_proj, wp_o_proj, xq_, bo_, (int) (NH * HD), (int) N, T, cs);
        g_mp.stamp(7, cs);
        // ---- the MLP hyper-connection (the attention write folded in)
        {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = bo_ + t * N; fa[t].inj_prev = inj_ + t * HC;
                fa[t].w_norm = f32("mlp_hyper_connection.hc_norm.weight");
                fa[t].w_down = bf16("mlp_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = bf16("mlp_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("mlp_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj2_ + t * HC; fa[t].mixed = mixed_ + t * N;
            }
            fused_gr_read_multi(fa, T, xn_, cs);
        }
        g_mp.stamp(8, cs);
        // ---- MoE: router, the 512 resident experts, the shared expert (on a branch beside them on CUDA), the
        // combine, the write
        NativeSharedWeights nsw;
        nsw.gate_data = wq("mlp.shared_expert.gate_proj.weight", nsw.gate_type);
        nsw.up_data = wq("mlp.shared_expert.up_proj.weight", nsw.up_type);
        nsw.down_data = wq("mlp.shared_expert.down_proj.weight", nsw.down_type);
        nsw.q8_1 = xq_;   // the routed experts read hit_xq_
        const SForm none{};
        const bool need_bf16_x = !shared_expert_native_bf16_enabled();
        static const bool fuse_head_gr = [] {
            const char* v = std::getenv("SAGUARO_FUSE_HEAD_GR");
            return v != nullptr && std::atoi(v) != 0;
        }();
        static const bool head_mix_multi_on = [] {
#if defined(SAGUARO_USE_HIP)
            const char* v = std::getenv("SAGUARO_HEAD_MIX_MULTI");   // HIP: opt-in (=1)
            return v != nullptr && std::atoi(v) != 0;
#else
            const char* v = std::getenv("SAGUARO_HEAD_MIX_MULTI");
            return v == nullptr || std::atoi(v) != 0;
#endif
        }();
        // the shared expert only reads mixed_ / xq_ and writes shared_: a branch beside the router and the routed
        // experts, joined before the combine (CUDA; HIP keeps one stream: SAGUARO_MTP_SHARED_BRANCH=0 does too)
        static const bool branch_on = [] {
#if defined(SAGUARO_USE_HIP)
            return false;
#else
            const char* v = std::getenv("SAGUARO_MTP_SHARED_BRANCH");
            return v == nullptr || std::atoi(v) != 0;
#endif
        }();
        cudaStream_t sh_cs = cs;
        if (branch_on) {
            if (cudaEventRecord(sh_fork_, cs) != cudaSuccess || cudaStreamWaitEvent(side_, sh_fork_, 0) != cudaSuccess) {
                err = "mtp: the shared expert's branch";
                return false;
            }
            sh_cs = side_;
        }
        auto shared_rows = [&]() {
            for (int t = 0; t < T; ++t) {
                if (need_bf16_x) f32_to_bf16_bulk(mixed_ + t * N, x_bf16_, N, sh_cs);
                shared_expert(nullptr, nullptr, x_bf16_, none, nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr,
                              none, nullptr, nullptr, nullptr, bf16("mlp.shared_expert_gate.weight"), sh_scratch_,
                              shared_ + t * N, N, g.n_ff, 32, sh_cs, mixed_ + t * N, &nsw);
            }
        };
        if (branch_on) {
            shared_rows();
            if (cudaEventRecord(sh_join_, side_) != cudaSuccess) { err = "mtp: the shared expert's branch"; return false; }
        }
        // #783 PR-c (stuchapin909): a multi-token window routes in two launches (one router GEMV reading the weight once,
        // one top-10 over all rows - each row bitwise the single-token call) and combines in one
        if (T > 1 && native_router_enabled() && native_router_geo_fits(g.n_expert, K)) {
            bf16_gemv_fp32_mmvf_multi(mixed_, N, bf16("mlp.gate.weight"), logits_, g.n_expert, (int) N, (int) g.n_expert, T, cs);
            native_router_geo_multi(logits_, ids_, w_, T, cs);
        } else {
        for (int t = 0; t < T; ++t) {
            bf16_gemv_fp32_mmvf(mixed_ + t * N, bf16("mlp.gate.weight"), logits_ + t * g.n_expert, (int) N, (int) g.n_expert, cs);
            if (native_router_enabled() && native_router_geo_fits(g.n_expert, K)) native_router_geo(logits_ + t * g.n_expert, ids_ + t * K, w_ + t * K, cs);
            else router_top10(logits_ + t * g.n_expert, 1, (int) g.n_expert, (int) K, ids_ + t * K, w_ + t * K, cs);
        }
        }
        if (rr_res_ != nullptr && rr_margin_ > 0.0f && g.n_expert == 512 && K == 10) {
            try {
                native_route_resident(logits_, ids_, w_, rr_res_, T, rr_margin_, rr_lo_, rr_hi_, nullptr, cs);
            } catch (const std::exception& e) { err = std::string("mtp route-resident: ") + e.what(); return false; }
        }
        g_mp.stamp(9, cs);
        moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) strata::kernels::cpu::BLOB, grp_ptr_,
                           grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
        quantize_q8_0_scaled(mixed_, hit_xq_, hit_xs_, (int64_t) T * N, cs);
        moe_grouped_s2(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) T * K, (int64_t) T * K, hit_xq_,
                       hit_xs_, hit_scratch_, parts_, cs);
        g_mp.stamp(10, cs);
        if (branch_on) {
            if (cudaStreamWaitEvent(cs, sh_join_, 0) != cudaSuccess) { err = "mtp: the shared expert's join"; return false; }
        } else {
            shared_rows();
        }
        g_mp.stamp(11, cs);
        static const bool no_multi_gr = [] {   // #783 PR-g: SAGUARO_NO_MULTI_GR=1 keeps the per-token GR calls
            const char* v = std::getenv("SAGUARO_NO_MULTI_GR");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        for (int t = 0; t < T; ++t) {
            if (!(T > 1 && native_moe_combine_enabled())) {
                if (native_moe_combine_enabled())
                    native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
                else
                    moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
            }
            if (!fuse_head_gr && no_multi_gr)
                gr_write(R_ + (size_t) t * HC * N, y_ + t * N, inj2_ + t * HC, gs, R_ + (size_t) t * HC * N, cs);
        }
        if (T > 1 && native_moe_combine_enabled())
            native_moe_combine_multi(parts_, w_, shared_, y_, N, K, T, cs);
        // #783 PR-g (stuchapin909): the T residual writes in one launch (each token's R, block output and injection are
        // its own, so doing them after the loop changes nothing)
        if (!fuse_head_gr && !no_multi_gr)
            gr_write_multi(R_, y_, inj2_, gs, R_, T, cs);
        g_mp.stamp(12, cs);
        // ---- the final mixer and the main model's head
        if (fuse_head_gr) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = y_ + t * N; fa[t].inj_prev = inj2_ + t * HC;
                fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].w_inject = nullptr;
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = dummy_inj_; fa[t].mixed = sample_ + t * N;
            }
            fused_gr_read_multi(fa, T, xn_, cs);
        } else if (head_mix_multi_on) {
            // the window's rows in one read (CUDA; HIP keeps gr_read per row): bitwise the same sums
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC; fa[t].mixed = sample_ + t * N;
            }
            fused_gr_read_multi(fa, T, xn_, cs);
        } else {
            for (int t = 0; t < T; ++t)
                gr_read(R_ + (size_t) t * HC * N, f32("hyper_connection_mixer.hc_norm.weight"),
                        bf16("hyper_connection_mixer.input_mix_weight_down.weight"),
                        bf16("hyper_connection_mixer.input_mix_weight_up.weight"), nullptr, EPS, gs, own_gr_,
                        sample_ + t * N, dummy_inj_, cs);
        }
        g_mp.stamp(13, cs);
#if !defined(SAGUARO_GPU_METAL)
        if (head2_ != nullptr) {
            // SAGUARO_MTP_HEAD2: the guess and its probability from the 2-bit copy of the whole output matrix -
            // the head's product over the subset's rows and the logits' samplers are replaced (bind() refused the
            // coupled sampler, which reads the logits), and the ids need no subset remap (the copy's rows are the
            // whole vocabulary's).  mtp_head2_write lands the picks where mtp_select reads them.
            for (int t = 0; t < T; ++t)
                strata::kernels::mtp_head2_pick(head2_, head_->weights(), sample_ + (size_t) t * N, head2_rows_,
                                                head2_scratch_,
                                                (strata::kernels::MtpHead2Guess*) head2_guess_ + t, cs);
            g_mp.stamp(14, cs);
            strata::kernels::mtp_head2_write((const strata::kernels::MtpHead2Guess*) head2_guess_, out_ids_, probs_, T, cs);
            g_mp.stamp(15, cs);
        } else {
#endif
        native_quantize_q8_1(sample_, xq_, (int) N, T, cs);
        const bool sub = dhead_ != nullptr;
        const int64_t nv = sub ? n_dvocab_ : n_vocab_;
        native_mmvq(sub ? dhead_type_ : head_->type(), sub ? dhead_ : head_->weights(), xq_, head_logits_, (int) N,
                    (int) nv, T, cs);
        g_mp.stamp(14, cs);
        if (coupled_rec_) {
            // coupled draft sampling: the target's chain and Philox draw for the row that will verify this draft
            // (counter = this cell + 1, from its step record), penalties over the ring; T == 1 (full layer)
            if (m_q_ != nullptr)   // the table's rejection band (core/verify_method.hpp): a draw from q with its own stream, and q's list for the verifier
                spec_draft_sample(head_logits_, (int) nv, sub ? dvocab_ : nullptr, sub ? dinv_ : nullptr, (int) n_vocab_,
                                  cparams_, cring_, kCoupledHistCap, coupled_j_, step, cscratch_, out_ids_, probs_, m_q_,
                                  spec_gate_pick(), spec_draft_temp_scale(), cs);
            else
                coupled_draft_sample(head_logits_, (int) nv, sub ? dvocab_ : nullptr, sub ? dinv_ : nullptr, (int) n_vocab_,
                                     cparams_, cring_, kCoupledHistCap, coupled_j_, step, cscratch_, out_ids_, probs_, cs);
            return true;
        }
        if (argmax_rows_wanted()) {
            argmax_rows(head_logits_, T, (int) nv, arg_scratch_, out_ids_, cs);
        } else {
            SamplerParams sp;
            sp.greedy = true;
            sp.temperature = 0.0f;
            sample_tokens(head_logits_, T, (int) nv, nullptr, 0, sp, out_ids_, cs);
        }
        if (multi_block_head_ops()) row_top_prob_split(head_logits_, T, (int) nv, out_ids_, probs_, top_scratch_, cs);
        else row_top_prob(head_logits_, T, (int) nv, out_ids_, probs_, cs);
        if (sub) map_ids(out_ids_, dvocab_, T, cs);
        g_mp.stamp(15, cs);
#if !defined(SAGUARO_GPU_METAL)
        }
#endif
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

namespace {
bool finish_capture(cudaStream_t cs, bool ok, cudaGraphExec_t& exec, const char* what, std::string& err) {
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = strata::core::end_capture(cs, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    const auto made = [&] { return strata::core::raw_wait::graph_instantiate(&exec, graph, 0); };
    if (ce != cudaSuccess || strata::core::raw_wait::in_the_gap("cudaGraphInstantiate", made) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("mtp: ") + what + " capture: " + cudaGetErrorString(ce);
        return false;
    }
    mtp_list_nodes(graph, what);
    cudaGraphDestroy(graph);
    // an explicit upload: the first launch's implicit one blocked behind a device-side spin (verify.cpp)
    cudaGraphUpload(exec, cs);
    cudaStreamSynchronize(cs);
    return true;
}
}  // namespace

bool MtpDrafter::capture_prefill(int T, std::string& err) {
    if (prefill_exec_[T]) return true;
    host_epoch_stamp();   // P125z2: the body below bakes st_.host as it records
    using namespace strata::kernels;
    if (strata::core::begin_capture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    copy_i32_from_mapped(tok_, m_tok_, T, cs_);
    copy_i32_from_mapped(step_, m_step_, (int64_t) T * 4, cs_);
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) T * g_->n_head, cs_);
    const bool ok = record_forward(T, -1, cs_, err);   // K/V only, rows [0, T)
    return finish_capture(cs_, ok, prefill_exec_[T], "prefill", err);
}

bool MtpDrafter::capture_prefill_dev(int T, std::string& err) {
    if (prefill_dev_exec_[T]) return true;
    host_epoch_stamp();   // P125z2: the body below bakes st_.host as it records
    if (strata::core::begin_capture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    const bool ok = record_forward(T, -1, cs_, err);   // K/V only, rows [0, T); tok_/step_/pos_ filled before launch
    return finish_capture(cs_, ok, prefill_dev_exec_[T], "prefill (device inputs)", err);
}

bool MtpDrafter::capture_round(int T, bool coupled, std::string& err) {
    cudaGraphExec_t& exec = coupled ? round_exec_c_[T] : round_exec_[T];
    if (exec) return true;
    host_epoch_stamp();   // P125z2: the body below bakes st_.host as it records
    std::optional<strata::kernels::MropeScope> no_table;   // a slot's rounds: positions staged resolved
    if (rope_slot_ >= 0 && strata::kernels::slot_rope_enabled()) no_table.emplace(nullptr);
    using namespace strata::kernels;
    const int64_t HCN = g_->hc * g_->n_embd;
    g_mp.init();   // (its allocation before the capture)
    if (strata::core::begin_capture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    g_mp.base = 0;
    bool ok = true;
    // coupled: the request's chain and the penalty history's base, for this round's drafts
    if (coupled) coupled_draft_stage(m_cparams_, m_chist_, cparams_, cring_, kCoupledHistCap, cs_);
    // the catch-up: the layer's front for the window's T cells (their K/V), then its rest for row a only, on row
    // a's intermediates copied to row 0, at the cell the host staged in step row 2*max_t - 1; the draft chain is
    // one graph per step (`capture_step`) so the host can stop it when a draft is unlikely
    const int ra = 2 * max_t_ - 1;
    const int64_t N = g_->n_embd, NH = g_->n_head;
#if defined(SAGUARO_USE_HIP) || defined(SAGUARO_GPU_METAL)   // AMD and Metal keep their separate copies
    copy_i32_from_mapped(tok_, m_tok_, T, cs_);
    copy_i32_from_mapped(step_, m_step_, (int64_t) 2 * T * 4, cs_);
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) 2 * T * NH, cs_);
    copy_i32_from_mapped(row_, m_row_, 2, cs_);
    copy_from_mapped(Rin_, window_R_, (int64_t) T * HCN, cs_);
    copy_i32_from_mapped(step_ + ra * 4, m_step_ + ra * 4, 4, cs_);
    copy_i32_from_mapped(pos_ + ra * NH, m_pos_ + ra * NH, NH, cs_);
#else   // the draft round's seven inputs in one launch
    const MappedCopy in[7] = {{tok_, m_tok_, T}, {step_, m_step_, (int64_t) 2 * T * 4}, {pos_, m_pos_, 2 * T * NH},
                              {row_, m_row_, 2}, {Rin_, window_R_, T * HCN}, {step_ + ra * 4, m_step_ + ra * 4, 4},
                              {pos_ + ra * NH, m_pos_ + ra * NH, NH}};
    copy_from_mapped_multi(in, 7, cs_);
#endif
    ok = record_front(T, 0, cs_, err);
    if (ok) {
        if (T > 1) {
            copy_row_to_first(row_, R_, HCN, inj_, g_->hc, mixed_, N, cs_);
            native_quantize_q8_1(mixed_, xq_, (int) N, 1, cs_);
        }
        coupled_rec_ = coupled;
        coupled_j_ = 0;
        ok = record_rest(ra, cs_, err);
        coupled_rec_ = false;
    }
    if (ok) mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, m_out_, 0, cs_, probs_, m_prob_);
    if (ok) g_mp.stamp(16, cs_);
    g_mp.base = -1;
    if (ok && force_on_ && !coupled) force_token(tok_, m_force_, 0, cs_);   // chain_launch: step 1's input
    return finish_capture(cs_, ok, exec, coupled ? "round (coupled)" : "round", err);
}

// Chain step j (1..max_t-2): one row at the cell staged in step row `max_t + j - 1`, from the previous step's
// residual and token (left in Rin_[0] / tok_[0] by mtp_select); draft j and its probability to the mapped outputs.
bool MtpDrafter::capture_step(int j, bool coupled, std::string& err) {
    cudaGraphExec_t& exec = coupled ? step_exec_c_[j] : step_exec_[j];
    if (exec) return true;
    host_epoch_stamp();   // P125z2: the body below bakes st_.host as it records
    std::optional<strata::kernels::MropeScope> no_table;   // a slot's rounds: positions staged resolved
    if (rope_slot_ >= 0 && strata::kernels::slot_rope_enabled()) no_table.emplace(nullptr);
    using namespace strata::kernels;
    const int64_t HCN = g_->hc * g_->n_embd;
    const int row = max_t_ + j - 1;
    g_mp.init();
    if (strata::core::begin_capture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
#if defined(SAGUARO_USE_HIP) || defined(SAGUARO_GPU_METAL)
    copy_i32_from_mapped(step_ + row * 4, m_step_ + row * 4, 4, cs_);
    copy_i32_from_mapped(pos_ + row * g_->n_head, m_pos_ + row * g_->n_head, g_->n_head, cs_);
#else
    const MappedCopy in[2] = {{step_ + row * 4, m_step_ + row * 4, 4},
                              {pos_ + row * g_->n_head, m_pos_ + row * g_->n_head, g_->n_head}};
    copy_from_mapped_multi(in, 2, cs_);
#endif
    coupled_rec_ = coupled;
    coupled_j_ = j;
    g_mp.base = j < kMpGraphs ? j : -1;
    bool ok = record_forward(1, row, cs_, err);
    coupled_rec_ = false;
    if (ok) mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, m_out_, j, cs_, probs_, m_prob_);
    if (ok) g_mp.stamp(16, cs_);
    g_mp.base = -1;
    if (ok && force_on_ && !coupled) force_token(tok_, m_force_, j, cs_);   // chain_launch: step j+1's input
    return finish_capture(cs_, ok, exec, coupled ? "step (coupled)" : "step", err);
}

// ---- SAGUARO_MTP_DRAFT_PASSES (default off): the MtpDrafter half of a pass round (the runner is mtp_pass.cpp).
// The per-slot path above is untouched - these are the pass drafter's own methods, reproducing record_rest's
// one-row arithmetic for S rows at once over the participants' pools.

// stage_round's put() rope resolution: the slot's (t, h, w) for a cell (c[0] the position every head reads).
void MtpDrafter::pass_resolve(int64_t cell, int32_t* c) const {
    c[0] = (int32_t) cell;
    c[1] = (int32_t) cell;
    c[2] = (int32_t) cell;
    const auto rr = rope_slot_ >= 0 && strata::kernels::slot_rope_enabled() ? strata::kernels::slot_rope_get(rope_slot_)
                                                                           : nullptr;
    if (rr != nullptr) rr->at(cell, c);
}

// The pass drafter's front reads no K/V state of its own (set_no_kv), so its non-native rope's tables come from
// a slot drafter's state: the same read-only device tables for every slot of the geometry (a shared rope table,
// a grown VMM table whose address never moves, or null on the native rope path - all fine to borrow).
void MtpDrafter::pass_borrow_rope(const MtpDrafter& from) {
    st_.cos_tab = from.st_.cos_tab;
    st_.sin_tab = from.st_.sin_tab;
}

// The attention's S-row scratch: load sizes attn_scratch_ for one row (the full layer runs one row at a time),
// and qsa_decode_attn_batch_rows takes n_q times the single-query size.  max_t_ rows cover every pass (S <= max_t_).
bool MtpDrafter::pass_setup(std::string& err) {
    const OnDevice on_device(device_);
    if (pass_attn_scratch_ != nullptr) return true;
    const int64_t floats = (int64_t) max_t_ * attn_scratch_floats_;
    if (strata::mem_route::routed_cudaMalloc((void**) &pass_attn_scratch_, (size_t) floats * sizeof(float)) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "mtp: the pass attention scratch does not fit";
        return false;
    }
    return true;
}

// The pass round's compatibility with another drafter (the runner's round_drafts): the same card, K/V format and
// attention window (the pool indexing qsa_decode_attn_batch_rows reads), and no mode the passes do not carry.
bool MtpDrafter::pass_compatible_with(const MtpDrafter& o, std::string& why) const {
    if (device_ != o.device_) { why = "different cards"; return false; }
    if (st_.kv_q4 != o.st_.kv_q4 || st_.kv_int8 != o.st_.kv_int8 || st_.kv_rot != o.st_.kv_rot ||
        st_.kv_mode != o.st_.kv_mode || st_.kv_hybrid != o.st_.kv_hybrid) {
        why = "different K/V formats";
        return false;
    }
    if (window_ != o.window_ || cap_ != o.cap_) { why = "different attention windows"; return false; }
    if (coupled_active_) { why = "coupled draft sampling"; return false; }
    if (chain_rule_ != nullptr) { why = "a chain rule"; return false; }
    if (force_on_) { why = "the forcing graphs"; return false; }
    if (rr_res_ != nullptr) { why = "the route-resident bias"; return false; }
    return true;
}

// The accepted row's intermediates into this drafter's arena row `row`: the three buffers the rest reads that the
// front wrote (R_, xq_, inj_).  mixed_ is overwritten by the rest's gr read before any reads it, and lo_/rs_ are
// the gr kernels' workspace (fused_gr.hpp: "workspace") - the rest's own gr read writes them before anything
// reads them - so the per-slot path seeds neither (copy_row_to_first takes R_/inj_/mixed_ and re-quantizes).  On
// `cs`, ordered behind the slot's front (the row it reads is the one the front left).  A device copy per buffer
// (the arenas are this drafter's and the participant's own; the participant's row a is fixed for the round).
void MtpDrafter::pass_seed(int row, const MtpDrafter& from, int64_t a, cudaStream_t cs) {
    const int64_t N = g_->n_embd, HC = g_->hc, HCN = HC * N;
    const int64_t xq_row = (int64_t) strata::kernels::native_q8_1_bytes((int) N, 1);
    cudaMemcpyAsync(R_ + (size_t) row * HCN, from.R_ + (size_t) a * HCN, (size_t) HCN * sizeof(float),
                    cudaMemcpyDeviceToDevice, cs);
    cudaMemcpyAsync(xq_ + (size_t) row * xq_row, from.xq_ + (size_t) a * xq_row, (size_t) xq_row,
                    cudaMemcpyDeviceToDevice, cs);
    cudaMemcpyAsync(inj_ + (size_t) row * HC, from.inj_ + (size_t) a * HC, (size_t) HC * sizeof(float),
                    cudaMemcpyDeviceToDevice, cs);
}

// One participant's K/V append: this drafter's front K/V row `row` (kcur_/vcur_, rotated by capture_pass on the
// participant's format) into the participant's own ring at the arena's step record of the row.  The participant's
// state holds the format and the pools; the pass drafter holds no K/V of its own.
void MtpDrafter::pass_append(const MtpDrafter& part, int row, cudaStream_t cs) {
    using namespace strata::kernels;
    const int64_t NKV = g_->n_head_kv, HD = g_->head_dim;
    const QsaShapes s = shapes_of(*g_);
    const int32_t* step = step_ + (int64_t) row * 4;
    const float* kc = kcur_ + (size_t) row * NKV * HD;
    const float* vc = vcur_ + (size_t) row * NKV * HD;
    if (part.st_.kv_q4)
        kv_append_q4_step(part.st_.k_q4, part.st_.v_q4, part.st_.page_table, step, kc, vc, s, cs, &part.st_.host);
    else if (part.st_.kv_int8)
        kv_append_q8_step(part.st_.k_q, part.st_.v_q, part.st_.k_scale, part.st_.v_scale, part.st_.page_table, step, kc,
                          vc, s, cs, &part.st_.host);
    else
        kv_append_step(part.st_.k_pool, part.st_.v_pool, part.st_.page_table, step, kc, vc, s, cs, &part.st_.host);
}

// The window catch-up alone (the round's front, the appends in it): capture_round's front for T rows, with the
// round's mapped staging copied in at launch (the records stage_round put there).  One graph per width, beside
// the round graphs, dropped with them on a pool bump.  The slot's chain is not captured or launched here.
bool MtpDrafter::capture_round_front(int T, std::string& err) {
    cudaGraphExec_t& exec = roundf_exec_[T];
    if (exec != nullptr) return true;
    host_epoch_stamp();   // P125z2: the body bakes st_.host as it records
    std::optional<strata::kernels::MropeScope> no_table;
    if (rope_slot_ >= 0 && strata::kernels::slot_rope_enabled()) no_table.emplace(nullptr);
    using namespace strata::kernels;
    const int64_t NH = g_->n_head, HCN = g_->hc * g_->n_embd;
    g_mp.init();
    if (strata::core::begin_capture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "mtp: begin capture";
        return false;
    }
    g_mp.base = 0;
#if defined(SAGUARO_USE_HIP)
    copy_i32_from_mapped(tok_, m_tok_, T, cs_);
    copy_i32_from_mapped(step_, m_step_, (int64_t) T * 4, cs_);
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) T * NH, cs_);
    copy_from_mapped(Rin_, window_R_, (int64_t) T * HCN, cs_);
#else
    const MappedCopy in[4] = {{tok_, m_tok_, T},           {step_, m_step_, (int64_t) T * 4},
                              {pos_, m_pos_, (int64_t) T * NH}, {Rin_, window_R_, (int64_t) T * HCN}};
    copy_from_mapped_multi(in, 4, cs_);
#endif
    const bool ok = record_front(T, 0, cs_, err, true);
    if (ok) g_mp.stamp(16, cs_);
    g_mp.base = -1;
    return finish_capture(cs_, ok, exec, "round front", err);
}

// draft() without the wait, the front only: the window catch-up over T cells (the round's front, the appends in
// it) on this drafter's stream, staged as draft_launch stages them, with the slot's own graphs and host gates.
// The chain is NOT started - the runner's pass runs the rest.  `ev` (optional): an event recorded after the
// launch (the runner orders the pass stream behind the fronts' events).  Returns false on an error; a graph the
// gate refuses is not an error here (the front has nothing to gate but its own appends - it always launches).
bool MtpDrafter::draft_front(int T, const int32_t* tokens, int64_t p, int a, std::string& err, cudaEvent_t* ev) {
    const OnDevice on_device(device_);
    if (T < 1 || T > max_t_ || a < 0 || a >= T) { err = "mtp: draft_front arguments out of range"; return false; }
    if (live_ || chain_live_) { err = "mtp: a draft is still in flight"; return false; }
    // stage the round's records (the front's inputs) exactly as draft_launch does; the round/step graphs it
    // captures beside them are cached no-ops once prepare_rounds ran, and a pass round never launches them
    int max_steps = 0;
    int Ts = T;
    if (!stage_round(Ts, tokens, p, a, coupled_active_, max_steps, err)) return false;
    if (!capture_round_front(Ts, err)) return false;
    const strata::core::HostLaunch hl =
        strata::core::host_gated_launch(kHostRecaptureTries,
                                        [&](auto&& f) {
                                            strata::core::HostGateGuard hg(st_.host_gate);
                                            f();
                                        },
                                        [&] { return host_graphs_stale(); },
                                        [&] {
                                            drop_host_graphs();
                                            return capture_round_front(Ts, err);
                                        },
                                        [&] {
                                            if (cudaGraphLaunch(roundf_exec_[Ts], cs_) != cudaSuccess) {
                                                err = std::string("mtp draft front: ") + cudaGetErrorString(cudaGetLastError());
                                                return false;
                                            }
                                            return true;
                                        });
    if (hl == strata::core::HostLaunch::kFailed) return false;
    if (ev != nullptr && cudaEventRecord(*ev, cs_) != cudaSuccess) {
        err = "mtp: the draft front's event failed";
        return false;
    }
    return true;
}

// Capture the front graphs for T = 1..max_T now (the runner's setup, beside the slots' prepare_rounds): a
// pass round's first front launch never captures one.
bool MtpDrafter::prepare_fronts(int max_T, std::string& err) {
    const OnDevice on_device(device_);
    for (int T = 1; T <= std::min(max_T, max_t_); ++T)
        if (!capture_round_front(T, err)) return false;
    return true;
}

// The pass graph for S rows over `parts` into `exec` (the runner caches it by the participants' order).  `seed`
// true: the first draft's graph - the rest over the seeded rows and each row's select.  `seed` false: a chain
// draft's graph - the front (no appends), each participant's K/V append, the rest, and each row's select.  The
// step/pos records (the draft cells) are copied from the mapped staging at launch, so one graph serves every
// pass of a round: the runner stages the next pass's records between launches.  The selects land each row's
// draft and probability in this drafter's mapped words (row_ stays 0: the select's zero source index).
bool MtpDrafter::capture_pass(int S, const std::vector<MtpDrafter*>& parts, bool seed, cudaGraphExec_t& exec,
                              std::string& err) {
    if (S < 1 || S > max_t_ || S > strata::kernels::kAttnRowsMax || (int) parts.size() != S) {
        err = "mtp: pass rows out of range";
        return false;
    }
    const OnDevice on_device(device_);
    // NIT-3 (the branch review's, decided at the wiring): the pass graphs stay UNPROFILLED under
    // SAGUARO_MTP_PROFILE - kMpGraphs' 17 slots are all taken (the round graph 0, the steps 1..16), and giving
    // the seed/chain passes slots of their own needs MtpProf's collect/report to grow with them and a collect
    // hook in the runner's round lifecycle: a debug-only follow-up if the passes are ever profiled.  The
    // g_mp.stamp calls record_pass_rest makes are no-ops here - g_mp.base is -1 outside a capture.
    host_epoch_stamp();   // the appends bake the participants' elastic host copies as they record
    std::optional<strata::kernels::MropeScope> no_table;
    if (strata::kernels::slot_rope_enabled()) no_table.emplace(nullptr);   // the positions are staged resolved
    using namespace strata::kernels;
    const int64_t NH = g_->n_head, NKV = g_->n_head_kv, HCN = g_->hc * g_->n_embd;
    if (strata::core::begin_capture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "mtp: begin capture";
        return false;
    }
#if defined(SAGUARO_USE_HIP)
    copy_i32_from_mapped(step_, m_step_, (int64_t) S * 4, cs_);
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) S * NH, cs_);
#else
    const MappedCopy in[2] = {{step_, m_step_, (int64_t) S * 4}, {pos_, m_pos_, (int64_t) S * NH}};
    copy_from_mapped_multi(in, 2, cs_);
#endif
    bool ok = true;
    if (!seed) {
        // the chain draft's front over the arena's rows (the previous pass's picks), no appends - the
        // participants' own follow; then the rotation on the first participant's format and the appends
        ok = record_front(S, 0, cs_, err, false);
        const bool kv_rot = parts[0]->st_.kv_rot;
        if (ok && kv_rot) {
            fwht256_inplace_cuda(kcur_, (int64_t) S * NKV, cs_);
            fwht256_inplace_cuda(vcur_, (int64_t) S * NKV, cs_);
        }
        if (ok)
            for (int z = 0; z < S; ++z) pass_append(*parts[z], z, cs_);
    }
    if (ok) ok = record_pass_rest(S, parts, cs_, err);
    if (ok)   // each row's select into this drafter's mapped draft and probability words
        for (int z = 0; z < S; ++z)
            mtp_select(R_ + (size_t) z * HCN, HCN, out_ids_ + z, row_, Rin_ + (size_t) z * HCN, tok_ + z, m_out_, z,
                       cs_, probs_ + z, m_prob_);
    return finish_capture(cs_, ok, exec, seed ? "pass (seed)" : "pass (chain)", err);
}

// record_rest's own kernels at S rows over `parts`: a deliberate copy of record_rest's body (its T = 1 is the
// exactness the passes reproduce, not a limit to lift there), with the multi-row forms live (T > 1), the
// attention over the participants' own pools (qsa_decode_attn_batch_rows, bit-identical per query) and the
// rotation on the first participant's format.  The coupled branch is left out (the passes refuse a coupled
// drafter).  The selects are capture_pass's (after this).
bool MtpDrafter::record_pass_rest(int S, const std::vector<MtpDrafter*>& parts, cudaStream_t cs, std::string& err) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = S;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, NH = g.n_head, HD = g.head_dim;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const int32_t* step = step_;
    const int32_t* pos = pos_;
    const bool kv_rot = !parts.empty() && parts[0]->st_.kv_rot;
    int wt_q_proj, wt_o_proj;
    const void* wp_q_proj = wq("self_attn.q_proj.weight", wt_q_proj);
    const void* wp_o_proj = wq("self_attn.o_proj.weight", wt_o_proj);
    const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);
    try {
        // ---- dense attention over every cell
        native_mmvq(wt_q_proj, wp_q_proj, xq_, qfull_, (int) N, (int) (NH * 2 * HD), T, cs);
        if (fuse_nr) {
            native_qsa_rms_norm_rope(qfull_, (int) (2 * HD), f32("self_attn.q_norm.weight"), qcur_, (int) (T * NH),
                                     (int) HD, (int) s.n_rot, EPS, rope_scaling(), pos, cs);
        } else {
            if (cudaMemcpy2DAsync(qcur_, (size_t) HD * 4, qfull_, (size_t) HD * 2 * 4, (size_t) HD * 4,
                                  (size_t) (T * NH), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "mtp: q split failed";
                return false;
            }
            norm_rope(qcur_, f32("self_attn.q_norm.weight"), (int) (T * NH), (int) HD, pos, cs);
        }
        if (kv_rot) fwht256_inplace_cuda(qcur_, (int64_t) T * NH, cs);
        g_mp.stamp(5, cs);
        QsaAttnPoolsRows rows;
        rows.n = T;
        for (int z = 0; z < T; ++z) rows.p[z] = qsa_attn_pools(parts[z]->kv_state_rw());
        if (window_ > 0) window_ids(const_cast<int32_t*>(step), T, (int) window_, ident_, cap_, cs);
        qsa_decode_attn_batch_rows(qcur_, rows, ident_, step, cap_, s, pass_attn_scratch_, attn_, T, cs);
        if (kv_rot) fwht256_inplace_cuda(attn_, (int64_t) T * NH, cs);
        g_mp.stamp(6, cs);
        native_qsa_gate_apply(attn_, qfull_, attn32_, (int) (T * NH), (int) HD, cs);
        native_quantize_q8_1(attn32_, xq_, (int) (NH * HD), T, cs);
        native_mmvq(wt_o_proj, wp_o_proj, xq_, bo_, (int) (NH * HD), (int) N, T, cs);
        g_mp.stamp(7, cs);
        // ---- the MLP hyper-connection (the attention write folded in)
        {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = bo_ + t * N; fa[t].inj_prev = inj_ + t * HC;
                fa[t].w_norm = f32("mlp_hyper_connection.hc_norm.weight");
                fa[t].w_down = bf16("mlp_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = bf16("mlp_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("mlp_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj2_ + t * HC; fa[t].mixed = mixed_ + t * N;
            }
            fused_gr_read_multi(fa, T, xn_, cs);
        }
        g_mp.stamp(8, cs);
        // ---- MoE: router, the resident experts, the shared expert (a branch beside them on CUDA), the combine,
        // the write - the multi-row forms, each row bitwise the single-row call's
        NativeSharedWeights nsw;
        nsw.gate_data = wq("mlp.shared_expert.gate_proj.weight", nsw.gate_type);
        nsw.up_data = wq("mlp.shared_expert.up_proj.weight", nsw.up_type);
        nsw.down_data = wq("mlp.shared_expert.down_proj.weight", nsw.down_type);
        nsw.q8_1 = xq_;
        const SForm none{};
        const bool need_bf16_x = !shared_expert_native_bf16_enabled();
        static const bool fuse_head_gr = [] {
            const char* v = std::getenv("SAGUARO_FUSE_HEAD_GR");
            return v != nullptr && std::atoi(v) != 0;
        }();
        static const bool head_mix_multi_on = [] {
#if defined(SAGUARO_USE_HIP)
            const char* v = std::getenv("SAGUARO_HEAD_MIX_MULTI");   // HIP: opt-in (=1)
            return v != nullptr && std::atoi(v) != 0;
#else
            const char* v = std::getenv("SAGUARO_HEAD_MIX_MULTI");
            return v == nullptr || std::atoi(v) != 0;
#endif
        }();
        static const bool branch_on = [] {
#if defined(SAGUARO_USE_HIP)
            return false;
#else
            const char* v = std::getenv("SAGUARO_MTP_SHARED_BRANCH");
            return v == nullptr || std::atoi(v) != 0;
#endif
        }();
        cudaStream_t sh_cs = cs;
        if (branch_on) {
            if (cudaEventRecord(sh_fork_, cs) != cudaSuccess || cudaStreamWaitEvent(side_, sh_fork_, 0) != cudaSuccess) {
                err = "mtp: the shared expert's branch";
                return false;
            }
            sh_cs = side_;
        }
        auto shared_rows = [&]() {
            for (int t = 0; t < T; ++t) {
                if (need_bf16_x) f32_to_bf16_bulk(mixed_ + t * N, x_bf16_, N, sh_cs);
                shared_expert(nullptr, nullptr, x_bf16_, none, nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr,
                              none, nullptr, nullptr, nullptr, bf16("mlp.shared_expert_gate.weight"), sh_scratch_,
                              shared_ + t * N, N, g.n_ff, 32, sh_cs, mixed_ + t * N, &nsw);
            }
        };
        if (branch_on) {
            shared_rows();
            if (cudaEventRecord(sh_join_, side_) != cudaSuccess) { err = "mtp: the shared expert's branch"; return false; }
        }
        if (T > 1 && native_router_enabled() && native_router_geo_fits(g.n_expert, K)) {
            bf16_gemv_fp32_mmvf_multi(mixed_, N, bf16("mlp.gate.weight"), logits_, g.n_expert, (int) N, (int) g.n_expert, T, cs);
            native_router_geo_multi(logits_, ids_, w_, T, cs);
        } else {
            for (int t = 0; t < T; ++t) {
                bf16_gemv_fp32_mmvf(mixed_ + t * N, bf16("mlp.gate.weight"), logits_ + t * g.n_expert, (int) N, (int) g.n_expert, cs);
                if (native_router_enabled() && native_router_geo_fits(g.n_expert, K)) native_router_geo(logits_ + t * g.n_expert, ids_ + t * K, w_ + t * K, cs);
                else router_top10(logits_ + t * g.n_expert, 1, (int) g.n_expert, (int) K, ids_ + t * K, w_ + t * K, cs);
            }
        }
        g_mp.stamp(9, cs);
        moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) strata::kernels::cpu::BLOB, grp_ptr_,
                           grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
        quantize_q8_0_scaled(mixed_, hit_xq_, hit_xs_, (int64_t) T * N, cs);
        moe_grouped_s2(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) T * K, (int64_t) T * K, hit_xq_,
                       hit_xs_, hit_scratch_, parts_, cs);
        g_mp.stamp(10, cs);
        if (branch_on) {
            if (cudaStreamWaitEvent(cs, sh_join_, 0) != cudaSuccess) { err = "mtp: the shared expert's join"; return false; }
        } else {
            shared_rows();
        }
        g_mp.stamp(11, cs);
        static const bool no_multi_gr = [] {
            const char* v = std::getenv("SAGUARO_NO_MULTI_GR");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        // the combine lands y_ BEFORE any write reads it: the multi combine is hoisted above the loop (record_rest
        // keeps its order only because its T = 1 is hard-wired - there the loop's per-row combine runs first); at
        // T > 1 with native combine on and SAGUARO_NO_MULTI_GR=1 the loop's gr_write would otherwise consume the
        // uncombined y_.  The loop's per-row combine runs only when the multi combine did not (its own guard).
        if (T > 1 && native_moe_combine_enabled())
            native_moe_combine_multi(parts_, w_, shared_, y_, N, K, T, cs);
        for (int t = 0; t < T; ++t) {
            if (!(T > 1 && native_moe_combine_enabled())) {
                if (native_moe_combine_enabled())
                    native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
                else
                    moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
            }
            if (!fuse_head_gr && no_multi_gr)
                gr_write(R_ + (size_t) t * HC * N, y_ + t * N, inj2_ + t * HC, gs, R_ + (size_t) t * HC * N, cs);
        }
        if (!fuse_head_gr && !no_multi_gr)
            gr_write_multi(R_, y_, inj2_, gs, R_, T, cs);
        g_mp.stamp(12, cs);
        // ---- the final mixer and the head
        if (fuse_head_gr) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = y_ + t * N; fa[t].inj_prev = inj2_ + t * HC;
                fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].w_inject = nullptr;
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                // inject_out null: the gr read writes inject_out only when w_inject is set (fused_gr.hpp:
                // "hc floats (when w_inject)", and every multi-row form guards on it), so the S rows share no
                // dummy buffer (the per-slot T = 1 used one it never shared)
                fa[t].inject_out = nullptr; fa[t].mixed = sample_ + t * N;
            }
            fused_gr_read_multi(fa, T, xn_, cs);
        } else if (head_mix_multi_on) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC; fa[t].mixed = sample_ + t * N;
            }
            fused_gr_read_multi(fa, T, xn_, cs);
        } else {
            for (int t = 0; t < T; ++t)
                gr_read(R_ + (size_t) t * HC * N, f32("hyper_connection_mixer.hc_norm.weight"),
                        bf16("hyper_connection_mixer.input_mix_weight_down.weight"),
                        bf16("hyper_connection_mixer.input_mix_weight_up.weight"), nullptr, EPS, gs, own_gr_,
                        sample_ + t * N, dummy_inj_, cs);
        }
        g_mp.stamp(13, cs);
#if !defined(SAGUARO_GPU_METAL)
        if (head2_ != nullptr) {
            for (int t = 0; t < T; ++t)
                strata::kernels::mtp_head2_pick(head2_, head_->weights(), sample_ + (size_t) t * N, head2_rows_,
                                                head2_scratch_, (strata::kernels::MtpHead2Guess*) head2_guess_ + t, cs);
            g_mp.stamp(14, cs);
            strata::kernels::mtp_head2_write((const strata::kernels::MtpHead2Guess*) head2_guess_, out_ids_, probs_, T, cs);
            g_mp.stamp(15, cs);
        } else {
#endif
        native_quantize_q8_1(sample_, xq_, (int) N, T, cs);
        const bool sub = dhead_ != nullptr;
        const int64_t nv = sub ? n_dvocab_ : n_vocab_;
        native_mmvq(sub ? dhead_type_ : head_->type(), sub ? dhead_ : head_->weights(), xq_, head_logits_, (int) N,
                    (int) nv, T, cs);
        g_mp.stamp(14, cs);
        if (argmax_rows_wanted()) {
            argmax_rows(head_logits_, T, (int) nv, arg_scratch_, out_ids_, cs);
        } else {
            SamplerParams sp;
            sp.greedy = true;
            sp.temperature = 0.0f;
            sample_tokens(head_logits_, T, (int) nv, nullptr, 0, sp, out_ids_, cs);
        }
        if (multi_block_head_ops()) row_top_prob_split(head_logits_, T, (int) nv, out_ids_, probs_, top_scratch_, cs);
        else row_top_prob(head_logits_, T, (int) nv, out_ids_, probs_, cs);
        if (sub) map_ids(out_ids_, dvocab_, T, cs);
        g_mp.stamp(15, cs);
#if !defined(SAGUARO_GPU_METAL)
        }
#endif
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

bool MtpDrafter::bind_kv(void* kv, void* scale, int64_t cells, int64_t kv_run, int64_t scale_run, bool host, std::string& err) {
    if (!ext_kv_) { err = "mtp: bind_kv needs set_external_kv before load"; return false; }
    if (kv == nullptr || scale == nullptr) { err = "mtp: the draft layer's K/V has no memory"; return false; }
    if (host != (st_.kv_mode == 2)) {
        err = host ? "mtp: the draft layer's K/V lies in RAM, but its window is not a ring"
                   : "mtp: the draft layer's K/V is a ring and needs its copy in RAM";
        return false;
    }
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    ext_cells_ = cells;
    if (!host) st_.n_slots = cells / s.page_size;
    if (kv == ext_at_[0] && scale == ext_at_[1] && kv_run == ext_run_[0] && scale_run == ext_run_[1]) return true;
    const OnDevice on_device(device_);
    uint8_t *k = (uint8_t*) kv, *sc = (uint8_t*) scale;
    if (host) {
        void *kd = nullptr, *sd = nullptr;
        if (cudaHostGetDevicePointer(&kd, k, 0) != cudaSuccess || cudaHostGetDevicePointer(&sd, sc, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "mtp: the draft layer's K/V in RAM is not pinned for the card";
            return false;
        }
        k = (uint8_t*) kd;
        sc = (uint8_t*) sd;
    }
    drop_host_graphs();   // (they hold the old addresses)
    int8_t *kq = (int8_t*) k, *vq = kq + (uint64_t) (kv_run * s.n_head_kv) * (uint64_t) s.head_dim;
    uint16_t *ks = (uint16_t*) sc, *vs = ks + (uint64_t) (scale_run * s.n_head_kv) * (uint64_t) (s.head_dim / strata::kernels::KV_Q8_GROUP);
    if (host) st_.host.k_q = kq, st_.host.v_q = vq, st_.host.k_scale = ks, st_.host.v_scale = vs;
    else st_.k_q = kq, st_.v_q = vq, st_.k_scale = ks, st_.v_scale = vs;
    ext_at_[0] = kv;
    ext_at_[1] = scale;
    ext_run_[0] = kv_run;
    ext_run_[1] = scale_run;
    return true;
}

void MtpDrafter::kv_restore(int64_t upto) {
    const OnDevice on_device(device_);
    if (st_.kv_mode != 2 || upto <= 0) return;
    // the ring's blocks below `upto`, from the host copy: a checkpoint resume may have left later cells in them
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t b1 = (upto + s.page_size - 1) / s.page_size, b0 = std::max<int64_t>(0, b1 - st_.n_slots);
    {   // P125z2 Part 1: the drafter's ring refill READS its host copy; the enqueue crosses the pool gate.
        strata::core::HostGateGuard host_guard(st_.host_gate);
        strata::kernels::kv_ring_restore(qsa_attn_pools(st_), st_.host, qsa_kv_format(st_), b0, b1, st_.n_slots, s, cs_);
    }
    cudaStreamSynchronize(cs_);
}

// the prompt records' device buffer: a failed allocation asks for VRAM once (vram_relief) and tries again
static bool records_alloc(int32_t** p, size_t bytes, int dev) {
    if (strata::mem_route::routed_cudaMalloc((void**) p, bytes) == cudaSuccess) return true;
    (void) cudaGetLastError();
    if (vram_relief(dev, bytes + (2ull << 20)) == 0) return false;
    if (strata::mem_route::routed_cudaMalloc((void**) p, bytes) == cudaSuccess) return true;
    (void) cudaGetLastError();
    return false;
}

bool MtpDrafter::prepare_prefill(std::string& err) {
    const OnDevice on_device(device_);
    const int64_t per_row = 1 + 4 + g_->n_head;
    if (pf_cap_ < (int64_t) max_t_ * per_row) {
        if (pf_dev_) cudaFree(pf_dev_);
        pf_dev_ = nullptr;
        pf_cap_ = 0;
        if (!records_alloc(&pf_dev_, (size_t) (max_t_ * per_row) * sizeof(int32_t), device_)) {
            err = "mtp prefill: the input records do not fit";
            return false;
        }
        pf_cap_ = max_t_ * per_row;
    }
    for (int T = 1; T <= max_t_; ++T)
        if (!capture_prefill_dev(T, err)) return false;   // (SAGUARO_MTP_PREFILL_SYNC's loop syncs anyway)
    return true;
}

// SAGUARO_MTP_PREFILL_SYNC: the prompt pass's per-group loop (see MtpDrafter::prefill); HIP's default
static bool prefill_per_group_sync() {
    static const bool v = [] {
        if (const char* e = std::getenv("SAGUARO_MTP_PREFILL_SYNC")) return std::atoi(e) != 0;
#if defined(SAGUARO_USE_HIP)
        return true;
#else
        return false;
#endif
    }();
    return v;
}

bool MtpDrafter::reserve_prefill(int64_t n, std::string& err) {
#if defined(SAGUARO_GPU_METAL)
    (void) n; (void) err;
    return true;   // (Metal's drafter reads its prompt through metal_engine: no prefill graphs to reserve)
#endif
    const OnDevice on_device(device_);
    if (prefill_per_group_sync()) {
        for (int T = 1; T <= max_t_; ++T)
            if (!capture_prefill(T, err)) return false;
        return true;
    }
    if (!prepare_prefill(err)) return false;
    const int64_t per_row = 1 + 4 + g_->n_head;
    if (n <= 0) return true;
    // the records' pinned upload slots too (#1996's ring grows a slot at its first larger upload: a pinned free and
    // allocation, which take the driver's lock)
    if (!pf_ring_.reserve((size_t) (n * per_row) * sizeof(int32_t)))
        std::fprintf(stderr, "saguaro mtp: the prompt records' pinned upload slots could not be reserved (they grow at "
                             "first use)\n");
    if (pf_cap_ >= n * per_row) return true;
    if (pf_dev_) cudaFree(pf_dev_);
    pf_dev_ = nullptr;
    pf_cap_ = 0;
    if (!records_alloc(&pf_dev_, (size_t) (n * per_row) * sizeof(int32_t), device_)) {
        err = "mtp prefill: the input records do not fit";
        return false;
    }
    pf_cap_ = n * per_row;
    return true;
}

bool MtpDrafter::prefill(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err,
                         bool sync) {
#if defined(SAGUARO_GPU_METAL)
    (void) R_rows; (void) sync;   // the rows are the decode window's own (the Metal drafter reads them in place)
    return strata::core::model_step().mtp_prefill(&st_, next_tokens, n, cell0, err);
#endif
    const OnDevice on_device(device_);
    const strata::core::GateHere gate;   // (on a read's thread: its captures and frees wait for the gap between two windows)
    const Clock::time_point t0 = Clock::now();
    const int64_t HCN = g_->hc * g_->n_embd;
    // cells the window can never reach again need no K/V
    const int64_t first_needed = mtp_elision::first_needed(window_, prompt_len_);
    // E-4: every group's token / step / position records uploaded at once; each group is then device copies and a
    // graph on the one stream, with a single sync at the end (a group of <= max_t rows used to be staged in mapped
    // memory and synced before the next: ~5,500 host round trips on a 32K prompt).  The same work in the same
    // order.  SAGUARO_MTP_PREFILL_SYNC=1 keeps the old loop, =0 forces E-4.
    // HIP defaults to the old loop.  This pass runs whenever E-9 (Prefill::draft_kv) declines, which it does for the
    // drafter's ring (KV streaming, --kv-resident), and on gfx1201 / ROCm 7.2.4 the E-4 queue (a graph launch and four
    // device copies per group, ~2,000 groups per 8192-token chunk, no sync) sometimes never completes: the prompt hangs
    // in hipGraphLaunch or the final sync until the watchdog ends the engine.  R9700, full IQ3_XXS, --kv-resident
    // 32768, mixed load (chats, 32K and 7K prompts, deep follow-ups): E-4 hung in the first round on 2 of 2 tries,
    // the old loop ran 30 of 30 rounds clean, prompt speed unchanged.
    const bool per_group_sync = prefill_per_group_sync();
    const int64_t NHp = g_->n_head, per_row = 1 + 4 + NHp;
    // #31: the prefill graphs bake st_.host like the rounds do.  Grow the registration over the chunk's cells and
    // drop graphs a prefix remap staled BEFORE the first replay, then launch each group inside the pool's gate
    // (mtp_prefill_pass.hpp); an unchecked replay wrote through a dead alias on a card in prefix mode.
    const auto prepare = [&](int64_t end_cell) {
        return strata::core::host_graphs_prepare([&] { return host_backed_grow(end_cell, err); },
                                                 [&] { return host_graphs_stale(); },
                                                 [&] {
                                                     std::fprintf(stderr, "saguaro mtp: the drafter's host K/V copy moved "
                                                                          "(a prefix remap): its graphs are captured again "
                                                                          "before the prompt pass at cell %lld\n",
                                                                  (long long) cell0);
                                                     drop_host_graphs();
                                                 });
    };
    const auto hold = [&](auto&& f) {
        strata::core::HostGateGuard hg(st_.host_gate);
        f();
    };
    const auto stale = [&] { return host_graphs_stale(); };
    // #31 review S1: a pass the drafter's copy cannot back, or that lost every gate race, is skipped (the drafter
    // misses those cells: fewer accepted drafts) and the request goes on; only a CUDA failure ends it
    const auto refused = [&](mtp_prefill_pass::Result r) {
        if (!mtp_prefill_pass::request_continues(r)) return false;
        if (!pass_skip_said_)
            std::fprintf(stderr, "saguaro mtp: the drafter's prompt pass from cell %lld was skipped (%s); the answer is "
                                 "unchanged, drafts there are fewer (said once)\n", (long long) cell0,
                         err.empty() ? "its host K/V copy kept moving" : err.c_str());
        pass_skip_said_ = true;
        err.clear();
        return true;
    };
    if (!per_group_sync && n > 0) {
        if (pf_cap_ < n * per_row) {
            if (pf_dev_) cudaFree(pf_dev_);
            pf_dev_ = nullptr;
            pf_cap_ = 0;
            if (!records_alloc(&pf_dev_, (size_t) (n * per_row) * sizeof(int32_t), device_)) {
                err = "mtp prefill: the input records do not fit";
                return false;
            }
            pf_cap_ = n * per_row;
        }
        std::vector<int32_t> rec((size_t) (n * per_row));
        int32_t* tk = rec.data();
        int32_t* stp = tk + n;
        int32_t* ps = stp + 4 * n;
        mtp_prefill_pass::fill_records(tk, stp, ps, n, cell0, next_tokens, NHp, rope_off());   // (#31 review: + rope_off)
        if (pf_ring_.h2d(pf_dev_, rec.data(), rec.size() * sizeof(int32_t), cs_) != cudaSuccess) {
            err = "mtp prefill: the input records upload failed";
            return false;
        }
        const int32_t* d_tk = pf_dev_;
        const int32_t* d_stp = d_tk + n;
        const int32_t* d_ps = d_stp + 4 * n;
        const mtp_prefill_pass::Result pr = mtp_prefill_pass::run(
            n, cell0, max_t_, first_needed, kHostRecaptureTries, prepare, [&](int T) { return capture_prefill_dev(T, err); },
            hold, stale, [&](int T) { drop_host_graphs(); return capture_prefill_dev(T, err); },
            [&](int64_t c, int T) {
                if (cudaMemcpyAsync(tok_, d_tk + c, (size_t) T * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                    cudaMemcpyAsync(step_, d_stp + c * 4, (size_t) T * 16, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                    cudaMemcpyAsync(pos_, d_ps + c * NHp, (size_t) (T * NHp) * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                    cudaMemcpyAsync(Rin_, R_rows + (size_t) c * HCN, (size_t) T * HCN * sizeof(float),
                                    cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                    cudaGraphLaunch(prefill_dev_exec_[T], cs_) != cudaSuccess) {
                    err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                return true;
            },
            [](int64_t, int) { return true; });
        if (pr != mtp_prefill_pass::Result::kOk && !refused(pr)) return false;
        if (!sync) {   // the caller orders on stream(); the records are staged (a pageable copy returns once taken)
            (void) cudaStreamQuery(cs_);
            ms_prefill += ms_since(t0);
            return true;
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        ms_prefill += ms_since(t0);
        return true;
    }
    const mtp_prefill_pass::Result pr = mtp_prefill_pass::run(
        n, cell0, max_t_, first_needed, kHostRecaptureTries, prepare, [&](int T) { return capture_prefill(T, err); },
        hold, stale, [&](int T) { drop_host_graphs(); return capture_prefill(T, err); },
        [&](int64_t c, int T) {
            // (the previous group's sync has run: the mapped staging is free)
            mtp_prefill_pass::fill_records(h_tok_, h_step_, h_pos_, T, cell0 + c, next_tokens + c, g_->n_head, rope_off());
            if (cudaMemcpyAsync(Rin_, R_rows + (size_t) c * HCN, (size_t) T * HCN * sizeof(float),
                                cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaGraphLaunch(prefill_exec_[T], cs_) != cudaSuccess) {
                err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            return true;
        },
        [&](int64_t, int) {   // (outside the gate: a guard never spans a synchronize)
            if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            return true;
        });
    if (pr != mtp_prefill_pass::Result::kOk && !refused(pr)) return false;
    ms_prefill += ms_since(t0);
    return true;
}

// SAGUARO_DRAFT_TIMING=1: where a draft round's time goes, from cudaEvent pairs around each graph launch (GPU time of the round
// graph and of each step, and the idle gap the host's decision leaves between two steps) and the host's own wall time.
namespace {
struct DraftTiming {
    bool on = false;
    cudaEvent_t eb[16] = {}, ea[16] = {};
    double round_ms = 0, step_ms = 0, gap_ms = 0, wall_ms = 0, tail_ms = 0;
    double pre_ms = 0, launch_ms = 0, ple_ms = 0, wait0_ms = 0, waitj_ms = 0;   // host: staging, graph launch calls, PLE prefetch, spins
    int64_t rounds = 0, steps = 0;
    DraftTiming() {
        const char* e = std::getenv("SAGUARO_DRAFT_TIMING");
        on = e != nullptr && e[0] == '1';
    }
    void init() {
        if (!on || eb[0] != nullptr) return;
        for (int i = 0; i < 16; ++i)
            if (cudaEventCreate(&eb[i]) != cudaSuccess || cudaEventCreate(&ea[i]) != cudaSuccess) { on = false; (void) cudaGetLastError(); return; }
    }
    void report() const {
        if (rounds == 0) return;
        const double r = (double) rounds;
        std::fprintf(stderr, "saguaro mtp draft timing: %lld rounds, %.2f steps/round: wall %.3f ms = round graph %.3f + steps %.3f GPU "
                             "(%.3f per step) + host gaps between graphs %.3f + tail %.3f (per round)\n",
                     (long long) rounds, (double) steps / r, wall_ms / r, round_ms / r, step_ms / r,
                     steps > 0 ? step_ms / (double) steps : 0.0, gap_ms / r, tail_ms / r);
        std::fprintf(stderr, "saguaro mtp draft timing (host, per round): staging %.3f, graph launch calls %.3f, PLE prefetch %.3f, "
                             "wait for draft 0 %.3f, waits for the steps %.3f\n",
                     pre_ms / r, launch_ms / r, ple_ms / r, wait0_ms / r, waitj_ms / r);
    }
};
DraftTiming g_dt;
}  // namespace

// P125z2 Part 2: the round writes host rows up to `end_cell`; grow the registration under them first (the
// shared give takes the pool gate exclusive) and refuse the round if the copy still cannot cover them.
bool MtpDrafter::host_backed_grow(int64_t end_cell, std::string& err) {
    if (st_.host_gate == nullptr) return true;   // pinned whole: always covered
    // qfn-ask-cap-142 (B6, B7): the one cap (window_plan.hpp's cap_host_grow_ask) at this state's max_cells -
    // nothing is written past the K/V's end; the same rule the verifier's asks use.
    end_cell = strata::program::window_plan::cap_host_grow_ask(end_cell, st_.max_cells);
    if (st_.host_gate->backed.load(std::memory_order_relaxed) >= end_cell) return true;
    qsa_host_grow(st_, end_cell);
    if (st_.host_gate->backed.load(std::memory_order_relaxed) < end_cell) {
        err = "mtp: the drafter host copy cannot cover the cells it writes (to cell " + std::to_string(end_cell) + ")";
        return false;
    }
    return true;
}

// P125z2: a pool bump invalidated the captured graphs' host bases: free them; the next capture (and the
// stamp it takes) rebuilds them at the current bases.
void MtpDrafter::drop_host_graphs() {
    const OnDevice on_device(device_);
    const strata::core::GateHere gate;   // (a destroy beside a decode window holds the driver's lock until the window ends)
    (void) cudaStreamSynchronize(cs_);
    (void) cudaGetLastError();
    for (int t = 0; t < 9; ++t) {
        if (prefill_exec_[t] != nullptr) cudaGraphExecDestroy(prefill_exec_[t]);
        if (prefill_dev_exec_[t] != nullptr) cudaGraphExecDestroy(prefill_dev_exec_[t]);
        if (round_exec_[t] != nullptr) cudaGraphExecDestroy(round_exec_[t]);
        if (round_exec_c_[t] != nullptr) cudaGraphExecDestroy(round_exec_c_[t]);
        if (step_exec_[t] != nullptr) cudaGraphExecDestroy(step_exec_[t]);
        if (step_exec_c_[t] != nullptr) cudaGraphExecDestroy(step_exec_c_[t]);
        // SAGUARO_MTP_DRAFT_PASSES: the front graphs go with them (a pool bump staled them too)
        if (roundf_exec_[t] != nullptr) cudaGraphExecDestroy(roundf_exec_[t]);
        prefill_exec_[t] = prefill_dev_exec_[t] = round_exec_[t] = nullptr;
        round_exec_c_[t] = step_exec_[t] = step_exec_c_[t] = nullptr;
        roundf_exec_[t] = nullptr;
    }
    host_epoch_ = host_epoch_now();   // (nothing captured is left: the fresh fold, not stamp_on_capture's keep)
}

bool MtpDrafter::host_graphs_current(int64_t end_cell, std::string& err) {
    return strata::core::host_graphs_prepare([&] { return host_backed_grow(end_cell, err); },
                                             [&] { return host_graphs_stale(); }, [&] { drop_host_graphs(); });
}

// Review #12 F1: the drafter's gated replay (host_gated_launch): enter the pool gate, check, launch; a give-back
// that raced the capture re-captures the round + steps outside the gate and tries again.
template <class Launch>
strata::core::HostLaunch MtpDrafter::host_launch(int T, bool coupled, int n_steps, Launch&& launch, std::string& err) {
    const strata::core::HostLaunch r = strata::core::host_gated_launch(
        kHostRecaptureTries,
        [&](auto&& f) {
            strata::core::HostGateGuard hg(st_.host_gate);   // P125z2: host rows enqueue under the pool gate
            f();
        },
        [&] { return host_graphs_stale(); },
        [&] {
            drop_host_graphs();
            return capture_set(T, coupled, n_steps, err);
        },
        launch);
    if (r == strata::core::HostLaunch::kRefused)
        err = "mtp: the drafter host copy was re-registered under every recapture";
    return r;
}

bool MtpDrafter::capture_set(int T, bool coupled, int n_steps, std::string& err) {
    if (!capture_round(T, coupled, err)) return false;
    for (int j = 1; j < n_steps; ++j)
        if (!capture_step(j, coupled, err)) return false;
    return true;
}

bool MtpDrafter::launch_round_steps(int T, bool coupled, int n_steps, std::string& err) {
    if (cudaGraphLaunch(coupled ? round_exec_c_[T] : round_exec_[T], cs_) != cudaSuccess) {
        err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    for (int j = 1; j < n_steps; ++j)
        if (cudaGraphLaunch(coupled ? step_exec_c_[j] : step_exec_[j], cs_) != cudaSuccess) {
            err = std::string("mtp draft step: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    return true;
}

bool MtpDrafter::stage_round(int& T, const int32_t* tokens, int64_t p, int a, bool cp, int& max_steps,
                             std::string& err) {
    // P125z2: rows the round + drafts write are grown under first, and the graphs re-capture at the current host
    // bases (review #12 F1: the grow before the stale check - it can bump, and a graph it left stale would
    // otherwise survive to the gated launch and be refused there)
    round_refused_ = false;
    if (!host_graphs_current(program::window_plan::drafter_end_cell(p + a, max_t_), err)) {
        round_refused_ = true;
        return false;
    }
    // #783 PR-i (stuchapin909): the round runs for the cells up to the accepted row a (T = a + 1): the K/V of the rejected
    // rows is not caught up - no later read reaches a cell past the one being drafted and the next round writes it first
    if (!mtp_catchup_all()) T = a + 1;
    if (!capture_round(T, cp, err)) return false;
    // Draft j writes its K/V at cell p + a + j, and the K/V ends at max_cells (its page table has no page past it):
    // near the context's end the round drafts only the cells that exist
    max_steps = (int) std::min<int64_t>(std::min(max_t_ - 1, max_drafts_),
                                        (ext_kv_ ? std::min(ext_cells_, st_.max_cells) : st_.max_cells) - (p + a));
    for (int j = 1; j < max_steps; ++j)
        if (!capture_step(j, cp, err)) return false;
    const int64_t NH = g_->n_head;
    const auto rr = rope_slot_ >= 0 && strata::kernels::slot_rope_enabled() ? strata::kernels::slot_rope_get(rope_slot_)
                                                                             : nullptr;
    auto put = [&](int row, int64_t cell) {
        h_step_[row * 4 + 0] = (int32_t) cell;
        h_step_[row * 4 + 1] = (int32_t) (cell + 1);
        h_step_[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
        h_step_[row * 4 + 3] = (int32_t) (cell + 1);
        int32_t c[3] = {(int32_t) cell, (int32_t) cell, (int32_t) cell};
        if (rr) rr->at(cell, c);
        for (int64_t h = 0; h < NH; ++h) h_pos_[row * NH + h] = c[0] + rope_off();
    };
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        put(t, p + t);
    }
    put(2 * max_t_ - 1, coupled_draft_cell(p, a, 0));   // p + a: draft 0's cell
    for (int j = 1; j < max_steps; ++j)
        put(max_t_ + j - 1, coupled_draft_cell(p, a, j));
    for (int j = 0; j < max_steps; ++j) ((volatile int32_t*) h_out_)[j] = -1;
    h_row_[0] = a;
    h_row_[1] = 0;
    if (h_force_ != nullptr) for (int j = 0; j < 16; ++j) h_force_[j] = -1;   // the forcing kernels: no-ops here
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!stage_source_R(T, err)) return false;
    return true;
}

bool MtpDrafter::prepare_rounds(int max_T, std::string& err) {
#if defined(SAGUARO_GPU_METAL)
    (void) max_T; (void) err;
    return true;   // (Metal drafts through metal_engine::mtp_draft: no rounds to capture)
#endif
    const OnDevice on_device(device_);
    for (int T = 1; T <= std::min(max_T, max_t_); ++T)
        if (!capture_round(T, false, err)) return false;
    for (int j = 1; j < std::min(max_t_ - 1, max_drafts_); ++j)
        if (!capture_step(j, false, err)) return false;
    return true;
}

// draft() without the wait: the launch stages the round and launches it, with every step behind it when no draft is
// gated; the poll takes each draft as it lands, launches the next step while the gate holds, and returns 1 with the last
// draft in.  The chain's last K/V write may still be landing then: idle() comes before the next round.
#if !defined(SAGUARO_GPU_METAL)
bool MtpDrafter::draft_launch(int T, const int32_t* tokens, int64_t p, int a, int n_drafts, float min_p, std::string& err) {
    const OnDevice on_device(device_);
    if (T < 1 || T > max_t_ || a < 0 || a >= T) { err = "mtp: draft arguments out of range"; return false; }
    if (chain_live_ || live_) { err = "mtp: a draft is still in flight"; return false; }
    const bool cp = coupled_active_;
    int max_steps = 0;
    live_t0_ = Clock::now();
    if (!stage_round(T, tokens, p, a, cp, max_steps, err)) {
        if (!round_refused_) return false;
        err.clear();   // no RAM for the drafter's copy: a round without drafts, the answer goes on
        live_min_p_ = min_p;
        live_max_ = live_launched_ = live_n_ = live_polls_ = 0;
        live_p_ = 1.0f;
        live_ended_ = live_ = true;
        return true;
    }
    live_pss_ = ple_ss_ ? ple_ss_ : ss_;
    live_ple_ = live_pss_ != nullptr && live_pss_->ple.ready() && live_pss_->ple.table != nullptr;
    live_ple_prev_[0] = live_ple_ ? live_pss_->ple_prev[0] : 0;
    live_ple_prev_[1] = live_ple_ ? live_pss_->ple_prev[1] : 0;
    live_min_p_ = min_p;
    live_max_ = std::min(max_steps, n_drafts);
    live_launched_ = min_p > 0.0f || chain_rule_ ? 1 : live_max_;
    live_n_ = 0;
    live_p_ = 1.0f;
    live_polls_ = 0;
    live_ended_ = live_max_ <= 0;
    live_ = true;
    if (live_ended_) return true;
    const strata::core::HostLaunch hl =
        host_launch(T, cp, max_steps, [&] { return launch_round_steps(T, cp, live_launched_, err); }, err);
    if (hl == strata::core::HostLaunch::kFailed) { live_ = false; return false; }
    if (hl == strata::core::HostLaunch::kRefused) { live_ended_ = true; return true; }   // (no drafts this round)
    (void) cudaStreamQuery(cs_);
    live_prefetch_ple(tokens[a]);
    return true;
}

int MtpDrafter::draft_poll(int32_t* drafts, int* n_drafts, std::string& err) {
    if (!live_) return 1;
    const OnDevice on_device(device_);
    while (!live_ended_ && ((volatile int32_t*) h_out_)[live_n_] >= 0) {
        drafts[live_n_] = ((volatile int32_t*) h_out_)[live_n_];
        live_p_ = ((volatile float*) h_prob_)[live_n_];
        live_prefetch_ple(drafts[live_n_]);
        ++live_n_;
        if (live_n_ >= live_max_) {
            if (chain_rule_) (void) chain_rule_(live_n_ - 1, live_p_);   // (the rule sees a full chain's last draft)
            live_ended_ = true;
        } else if (program::window_plan::round_ends(live_n_, need_after_, need_most_, need_sure_,
                                                    [this](int j) { return draft_prob(j); })) {
            live_ended_ = true;
        } else if (live_n_ >= live_launched_) {
            if (!(chain_rule_ ? chain_rule_(live_n_ - 1, live_p_) : live_p_ >= live_min_p_)) { live_ended_ = true; break; }
            strata::core::HostGateGuard hg(st_.host_gate);
            if (host_graphs_stale()) { live_ended_ = true; break; }   // the host copies moved: the drafts so far
            if (cudaGraphLaunch(coupled_active_ ? step_exec_c_[live_n_] : step_exec_[live_n_], cs_) != cudaSuccess) {
                err = std::string("mtp draft step: ") + cudaGetErrorString(cudaGetLastError());
                live_ = false;
                return -1;
            }
            ++live_launched_;
            (void) cudaStreamQuery(cs_);
        }
    }
    if (!live_ended_) {
        if ((++live_polls_ & 1023u) != 0) return 0;   // (a stream query costs more than a look at the mapped word)
        const cudaError_t q = cudaStreamQuery(cs_);
        if (q == cudaErrorNotReady || (q == cudaSuccess && ((volatile int32_t*) h_out_)[live_n_] >= 0)) return 0;
        err = std::string("mtp draft: ") + (q == cudaSuccess ? "the round ended without its draft" : cudaGetErrorString(q));
        live_ = false;
        return -1;
    }
    for (int j = live_n_; j < max_t_ - 1; ++j) drafts[j] = 0;
    *n_drafts = live_n_;
    sure_ = live_n_ > 0 && !chain_rule_ && live_p_ < live_min_p_ ? live_n_ - 1 : live_n_;
    ms_draft += ms_since(live_t0_);
    ++rounds;
    live_ = false;
    return 1;
}

void MtpDrafter::live_prefetch_ple(int32_t tok) {
    if (!live_ple_ || tok < 0) return;
    uint32_t rows16[strata::kernels::PLE_N_HEADS];
    strata::kernels::ngram_rows(&tok, live_ple_prev_, 1, live_pss_->ple.consts, rows16);
    live_ple_prev_[0] = live_ple_prev_[1];
    live_ple_prev_[1] = tok;
    live_pss_->ple.table->prefetch_rows(rows16);
}
#else
// The Mac's draft is one synchronous round: the window reads its rows in place - the slot's own group in R_ (its
// mtp_row0) and its own K/V (the window's sets are the slots', one each) - so there is nothing to wait for.  The
// launch does the work and the poll reports it done, which is the two-part contract the pipelined slot groups ask
// for.  A round longer than the caller asked for is truncated here: the cells past it are overwritten by the next
// round, as draft()'s own rows are
bool MtpDrafter::draft_launch(int T, const int32_t* tokens, int64_t p, int a, int n_drafts, float min_p,
                              std::string& err) {
    if (T < 1 || T > max_t_ || a < 0 || a >= T) { err = "mtp: draft arguments out of range"; return false; }
    if (live_) { err = "mtp: a draft is still in flight"; return false; }
    live_tok_.assign((size_t) std::max(max_t_ - 1, 1), 0);
    live_prob_.assign((size_t) std::max(max_t_ - 1, 1), 0.0f);
    live_min_p_ = min_p;
    live_t0_ = Clock::now();
    int n = 0;
    if (!draft(T, tokens, p, a, live_tok_.data(), err, live_prob_.data(), min_p, &n)) return false;
    live_n_ = std::min(n, std::max(n_drafts, 0));
    live_max_ = live_n_;
    live_p_ = live_n_ > 0 ? live_prob_[(size_t) (live_n_ - 1)] : 1.0f;
    live_ended_ = true;
    live_ = true;
    return true;
}

int MtpDrafter::draft_poll(int32_t* drafts, int* n_drafts, std::string& err) {
    if (!live_) return 1;
    for (int j = 0; j < live_n_; ++j) drafts[j] = live_tok_[(size_t) j];
    for (int j = live_n_; j < max_t_ - 1; ++j) drafts[j] = 0;
    *n_drafts = live_n_;
    sure_ = live_n_ > 0 && !chain_rule_ && live_p_ < live_min_p_ ? live_n_ - 1 : live_n_;
    live_ = false;
    return 1;
}
void MtpDrafter::live_prefetch_ple(int32_t) {}
#endif

bool MtpDrafter::draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
                       float* probs, float min_p, int* n_drafts) {
#if defined(SAGUARO_GPU_METAL)
    {
        if (T < 1 || T > max_t_ || a < 0 || a >= T) { err = "mtp: draft arguments out of range"; return false; }
        const int max_steps = (int) std::min<int64_t>(std::min(max_t_ - 1, max_drafts_), (int64_t) 1 << 30);
        const Clock::time_point t0 = Clock::now();
        int n = 0;
        std::vector<float> own((size_t) max_t_, 0.0f);   // (sure_drafts() needs the last step's probability)
        float* const pr = probs ? probs : own.data();
        if (!strata::core::model_step().mtp_draft(&st_, T, tokens, p, a, max_steps, drafts, pr, min_p, &n, err)) return false;
        sure_ = n > 0 && min_p > 0.0f && pr[n - 1] < min_p ? n - 1 : n;
        for (int j = n; j < max_t_ - 1; ++j) { drafts[j] = 0; if (probs) probs[j] = 0.0f; }
        if (n_drafts) *n_drafts = n;
        ms_draft += ms_since(t0);
        ++rounds;
        return true;
    }
#endif
    const OnDevice on_device(device_);
    if (T < 1 || T > max_t_ || a < 0 || a >= T) { err = "mtp: draft arguments out of range"; return false; }
    if (chain_live_ || live_) { err = "mtp: a pipelined chain is still in flight"; return false; }
    const bool cp = coupled_active_;   // coupled draft sampling for this request: its own graphs
    int max_steps = 0;
    const Clock::time_point t0 = Clock::now();
    if (!stage_round(T, tokens, p, a, cp, max_steps, err)) {
        if (!round_refused_) return false;
        err.clear();   // (as draft_launch: no drafts this round)
        for (int j = 0; j < max_t_ - 1; ++j) { drafts[j] = 0; if (probs) probs[j] = 0.0f; }
        if (n_drafts) *n_drafts = 0;
        sure_ = 0;
        return true;
    }

    SessionState* const pss = ple_ss_ ? ple_ss_ : ss_;
    const bool do_ple = pss != nullptr && pss->ple.ready() && pss->ple.table != nullptr;
    int32_t ple_prev[2] = {do_ple ? pss->ple_prev[0] : 0, do_ple ? pss->ple_prev[1] : 0};
    const bool dth = g_dt.on;
    auto hms = [](Clock::time_point a0) { return std::chrono::duration<double, std::milli>(Clock::now() - a0).count(); };
    auto prefetch_ple = [&](int32_t tok) {
        if (!do_ple || tok < 0) return;
        const Clock::time_point tp = Clock::now();
        struct PleT { bool on; double& acc; Clock::time_point t; ~PleT() { if (on) acc += std::chrono::duration<double, std::milli>(Clock::now() - t).count(); } } ple_t{dth, g_dt.ple_ms, tp};
        uint32_t rows16[strata::kernels::PLE_N_HEADS];
        strata::kernels::ngram_rows(&tok, ple_prev, 1, pss->ple.consts, rows16);
        ple_prev[0] = ple_prev[1];
        ple_prev[1] = tok;
        pss->ple.table->prefetch_rows(rows16);
    };

    int n = 0;
    float last_p = 1.0f;   // the last gated step's probability
    // FIX-FIRST 3 + review #12 F1 (host_launch). Refused (every try lost the race): no drafts this round - the
    // caller verifies a draftless window, exactly as when the drafter has nothing to offer.
    auto no_drafts = [&] {
        for (int j = 0; j < max_t_ - 1; ++j) { drafts[j] = 0; if (probs) probs[j] = 0.0f; }
        if (n_drafts) *n_drafts = 0;
        sure_ = 0;
        ms_draft += ms_since(t0);
        ++rounds;
        return true;
    };
    if (min_p <= 0.0f && !chain_rule_ && max_steps > 0) {
        const strata::core::HostLaunch hl =
            host_launch(T, cp, max_steps, [&] { return launch_round_steps(T, cp, max_steps, err); }, err);
        if (hl == strata::core::HostLaunch::kFailed) return false;
        if (hl == strata::core::HostLaunch::kRefused) return no_drafts();
    }
    if (min_p <= 0.0f && !chain_rule_ && max_steps > 0) {
        (void) cudaStreamQuery(cs_);
        prefetch_ple(tokens[a]);
        progress_at("mtp draft: waiting for the GPU");   // #2065
        for (int j = 0; j + 1 < max_steps; ++j) {
            uint32_t spins = 0;
            while (((volatile int32_t*) h_out_)[j] < 0) {
#if defined(_WIN32) || defined(__x86_64__)
                _mm_pause();
#endif
                if ((++spins & 1023u) == 0 && cudaStreamQuery(cs_) != cudaErrorNotReady) break;
            }
            drafts[j] = ((volatile int32_t*) h_out_)[j];
            if (probs) probs[j] = ((volatile float*) h_prob_)[j];
            prefetch_ple(drafts[j]);
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        const int last = max_steps - 1;
        drafts[last] = ((volatile int32_t*) h_out_)[last];
        if (probs) probs[last] = ((volatile float*) h_prob_)[last];
        prefetch_ple(drafts[last]);
        n = max_steps;
    } else if (max_steps > 0) {
        g_dt.init();
        const bool dt = g_dt.on;
        if (dt) g_dt.pre_ms += hms(t0);
        if (dt) cudaEventRecord(g_dt.eb[0], cs_);
        Clock::time_point tl = Clock::now();
        // FIX-FIRST 3 + review #12 F1 (host_launch): the round alone here; the steps follow one by one below
        const strata::core::HostLaunch hl =
            host_launch(T, cp, max_steps, [&] { return launch_round_steps(T, cp, 1, err); }, err);
        if (hl == strata::core::HostLaunch::kFailed) return false;
        if (hl == strata::core::HostLaunch::kRefused) return no_drafts();
        if (dt) g_dt.launch_ms += hms(tl);
        if (dt) cudaEventRecord(g_dt.ea[0], cs_);
        (void) cudaStreamQuery(cs_);
        prefetch_ple(tokens[a]);
        progress_at("mtp draft: waiting for the GPU");   // #2065: a stall here read as "decode", the verify window before it
        auto wait_step = [&](int j) {
            uint32_t spins = 0;
            while (((volatile int32_t*) h_out_)[j] < 0) {
#if defined(_WIN32) || defined(__x86_64__)
                _mm_pause();
#endif
                if ((++spins & 1023u) == 0 && cudaStreamQuery(cs_) != cudaErrorNotReady) break;
            }
        };
        tl = Clock::now();
        wait_step(0);
        if (dt) g_dt.wait0_ms += hms(tl);
        drafts[0] = ((volatile int32_t*) h_out_)[0];
        float pj = ((volatile float*) h_prob_)[0];
        if (probs) probs[0] = pj;
        n = 1;
        for (int j = 1; j < max_steps && (chain_rule_ ? chain_rule_(j - 1, pj) : pj >= min_p); ++j) {
            if (dt) cudaEventRecord(g_dt.eb[j], cs_);
            tl = Clock::now();
            {
                strata::core::HostGateGuard hg(st_.host_gate);
                if (host_graphs_stale()) break;   // P125z2 FIX-FIRST 3: checked INSIDE the gate - the host copies
                // moved since the last launch: stop with what we have (the guard leaves, no dead base is replayed)
                if (cudaGraphLaunch(cp ? step_exec_c_[j] : step_exec_[j], cs_) != cudaSuccess) {
                    err = std::string("mtp draft step: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
            if (dt) g_dt.launch_ms += hms(tl);
            if (dt) cudaEventRecord(g_dt.ea[j], cs_);
            (void) cudaStreamQuery(cs_);
            prefetch_ple(drafts[j - 1]);
            tl = Clock::now();
            wait_step(j);
            if (dt) g_dt.waitj_ms += hms(tl);
            drafts[j] = ((volatile int32_t*) h_out_)[j];
            pj = ((volatile float*) h_prob_)[j];
            if (probs) probs[j] = pj;
            ++n;
        }
        if (!chain_rule_) last_p = pj;
        if (chain_rule_ && n >= max_steps) (void) chain_rule_(n - 1, pj);   // the last step of a full chain
        prefetch_ple(drafts[n - 1]);
        const Clock::time_point t_pre_sync = Clock::now();
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (dt) {
            float ms = 0;
            double r = 0, s = 0, gp = 0;
            if (cudaEventElapsedTime(&ms, g_dt.eb[0], g_dt.ea[0]) == cudaSuccess) r = ms;
            for (int j = 1; j < n; ++j) {
                if (cudaEventElapsedTime(&ms, g_dt.eb[j], g_dt.ea[j]) == cudaSuccess) s += ms;
                if (cudaEventElapsedTime(&ms, g_dt.ea[j - 1], g_dt.eb[j]) == cudaSuccess) gp += ms;
            }
            g_dt.round_ms += r; g_dt.step_ms += s; g_dt.gap_ms += gp;
            g_dt.steps += n - 1; ++g_dt.rounds;
            g_dt.wall_ms += ms_since(t0);
            g_dt.tail_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_pre_sync).count();
            if (g_dt.rounds % 300 == 0) g_dt.report();
        }
        if (g_mp.on) {
            g_mp.collect(n);
            if (g_mp.n[0] % 300 == 0) g_mp.report();
        }
    }
    for (int j = n; j < max_t_ - 1; ++j) { drafts[j] = 0; if (probs) probs[j] = 0.0f; }
    if (n_drafts) *n_drafts = n;
    sure_ = n > 0 && min_p > 0.0f && last_p < min_p ? n - 1 : n;
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

bool MtpDrafter::stage_source_R(int T, std::string& err) {
    if (src_R_ == nullptr || src_R_ == window_R_) return true;
    const Clock::time_point t_src = Clock::now();
    struct SrcTime { MtpDrafter& d; Clock::time_point t; ~SrcTime() { d.ms_src += ms_since(t); ++d.n_src; } } src_time{*this, t_src};
    if (cudaMemcpyAsync((void*) window_R_, src_R_, (size_t) T * (size_t) (g_->hc * g_->n_embd) * sizeof(float),
                        cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
        err = "mtp: staging the window's residual rows failed";
        return false;
    }
    return true;
}

bool MtpDrafter::prepare_chain(std::string& err) {
    const OnDevice on_device(device_);
    if (!force_on_ || h_force_ == nullptr) { err = "mtp: chains need set_force_capture before load"; return false; }
    for (int T = 1; T <= max_t_; ++T)
        if (!capture_round(T, false, err)) return false;
    for (int j = 1; j <= max_t_ - 2; ++j)
        if (!capture_step(j, false, err)) return false;
    if (ev_chain_ == nullptr && cudaEventCreateWithFlags(&ev_chain_, cudaEventDisableTiming) != cudaSuccess) {
        err = "mtp: event creation failed";
        return false;
    }
    for (cudaEvent_t& e : ev_step_)
        if (e == nullptr && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "mtp: event creation failed";
            return false;
        }
    return true;
}

bool MtpDrafter::chain_launch(int T, const int32_t* tokens, int64_t p, int a, const int32_t* force, int n_force,
                              int n_out, int n_early, std::string& err) {
    const OnDevice on_device(device_);
    chain_refused_ = false;
    if (chain_live_) { err = "mtp: a chain is already in flight"; return false; }
    if (!force_on_ || ev_chain_ == nullptr) { err = "mtp: chains need prepare_chain"; return false; }
    if (T < 1 || T > max_t_ || a < 0 || a >= T || n_out < 1 || n_out > max_t_ - 1 || n_force < 0 || n_force > n_out ||
        n_force > 16) {
        err = "mtp: chain arguments out of range";
        return false;
    }
    // P125z2 review #12 F1: stage_round's shape. The chain graphs were captured once (prepare_chain) and an
    // ordinary bump (an alias-moving grow - this call's own included - or any trim) leaves them stale: grow the
    // rows this chain writes first, drop what is stale after it, re-capture what is missing (a no-op while
    // current), and only then enter the gate, check and launch. A copy that cannot be grown is a refusal the
    // caller serves through (chain_refused), not an engine exit.
    if (!host_graphs_current(program::window_plan::drafter_end_cell(p + a, max_t_), err)) { chain_refused_ = true; return false; }
    if (!capture_set(T, false, n_out, err)) return false;
    const Clock::time_point t0 = Clock::now();
    const int64_t NH = g_->n_head;
    const auto rr = rope_slot_ >= 0 && strata::kernels::slot_rope_enabled() ? strata::kernels::slot_rope_get(rope_slot_)
                                                                             : nullptr;
    auto put = [&](int row, int64_t cell) {
        h_step_[row * 4 + 0] = (int32_t) cell;
        h_step_[row * 4 + 1] = (int32_t) (cell + 1);
        h_step_[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
        h_step_[row * 4 + 3] = (int32_t) (cell + 1);
        int32_t c[3] = {(int32_t) cell, (int32_t) cell, (int32_t) cell};
        if (rr) rr->at(cell, c);
        for (int64_t h = 0; h < NH; ++h) h_pos_[row * NH + h] = c[0] + rope_off();
    };
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        put(t, p + t);
    }
    put(2 * max_t_ - 1, p + a);                                      // output 0's cell
    for (int j = 1; j < n_out; ++j) put(max_t_ + j - 1, p + a + j);  // every step's cell, staged at once
    for (int j = 0; j < 16; ++j) h_force_[j] = j < n_force ? force[j] : -1;
    h_row_[0] = a;
    h_row_[1] = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!stage_source_R(T, err)) return false;
    chain_early_ = std::max(0, std::min(n_early, n_out));
    // P125z2 FIX-FIRST 3: the epoch is checked INSIDE the gate, so no graph a give-back moved is replayed; review
    // #12 F1: a give-back that raced the capture re-captures outside the gate and tries again (host_launch)
    bool ok = false;
    const strata::core::HostLaunch hl = host_launch(T, false, n_out, [&] {
        ok = cudaGraphLaunch(round_exec_[T], cs_) == cudaSuccess;
        if (ok && chain_early_ >= 1) ok = cudaEventRecord(ev_step_[0], cs_) == cudaSuccess;
        for (int j = 1; ok && j < n_out; ++j) {
            ok = cudaGraphLaunch(step_exec_[j], cs_) == cudaSuccess;
            if (ok && j < chain_early_) ok = cudaEventRecord(ev_step_[j], cs_) == cudaSuccess;
        }
        return true;   // (a launch error is reported below with the event record's)
    }, err);
    if (hl == strata::core::HostLaunch::kRefused) { chain_refused_ = true; return false; }   // nothing launched
    if (hl == strata::core::HostLaunch::kFailed) return false;
    if (!ok || cudaEventRecord(ev_chain_, cs_) != cudaSuccess) {
        err = std::string("mtp chain: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    (void) cudaStreamQuery(cs_);   // WDDM: submit now
    steps_seen_ = 0;
    chain_live_ = true;
    chain_n_ = n_out;
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

int MtpDrafter::chain_outputs_ready(std::string& err) {
    if (!chain_live_) return chain_n_;
    const OnDevice on_device(device_);
    while (steps_seen_ < chain_early_) {
        const cudaError_t q = cudaEventQuery(ev_step_[steps_seen_]);
        if (q == cudaErrorNotReady) break;
        if (q != cudaSuccess) { err = std::string("mtp chain: ") + cudaGetErrorString(q); return -1; }
        chain_tok_[steps_seen_] = ((volatile int32_t*) h_out_)[steps_seen_];
        chain_prob_[steps_seen_] = ((volatile float*) h_prob_)[steps_seen_];
        ++steps_seen_;
    }
    return steps_seen_;
}

int MtpDrafter::chain_poll(std::string& err) {
    if (!chain_live_) return 1;
    const OnDevice on_device(device_);
    const cudaError_t q = cudaEventQuery(ev_chain_);
    if (q == cudaErrorNotReady) return 0;
    chain_live_ = false;
    if (q != cudaSuccess) { err = std::string("mtp chain: ") + cudaGetErrorString(q); return -1; }
    for (int j = 0; j < chain_n_; ++j) {
        chain_tok_[j] = ((volatile int32_t*) h_out_)[j];
        chain_prob_[j] = ((volatile float*) h_prob_)[j];
    }
    for (int j = chain_n_; j < 8; ++j) { chain_tok_[j] = 0; chain_prob_[j] = 0.0f; }
    return 1;
}

bool MtpDrafter::draft_first(int T, const float* R_row, int32_t token, int64_t cell, int32_t* drafts, std::string& err,
                             float* probs, float min_p, int* n_drafts) {
#if defined(SAGUARO_GPU_METAL)
    {   // the decode window's row 0 is the residual (the window that just ran)
        (void) R_row;
        std::vector<int32_t> toks((size_t) T, token);
        return draft(1, toks.data(), cell, 0, drafts, err, probs, min_p, n_drafts);
    }
#endif
    const OnDevice on_device(device_);
    // row 0 is the real pair; rows 1.. repeat it and only write cells the next round overwrites
    const int64_t HCN = g_->hc * g_->n_embd;
    for (int t = 0; t < T; ++t)
        if (cudaMemcpy((void*) (window_R_ + (size_t) t * HCN), R_row, (size_t) HCN * sizeof(float),
                       cudaMemcpyDeviceToDevice) != cudaSuccess) {
            err = "mtp: staging the first residual failed";
            return false;
        }
    std::vector<int32_t> toks((size_t) T, token);
    return draft(T, toks.data(), cell, 0, drafts, err, probs, min_p, n_drafts);
}

const void* MtpDrafter::draft_head_weights() const { return dhead_ != nullptr ? (const void*) dhead_ : head_ != nullptr ? head_->weights() : nullptr; }
int MtpDrafter::draft_head_type() const { return dhead_ != nullptr ? dhead_type_ : head_ != nullptr ? head_->type() : -1; }
int64_t MtpDrafter::draft_head_rows() const { return dhead_ != nullptr ? n_dvocab_ : n_vocab_; }

}  // namespace strata::core
