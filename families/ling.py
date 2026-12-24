"""families/ling.py - Ling-3.2-air (the "ling" family): its descriptor.

inclusionAI's 128B MoE (42 trunk layers = 35 KDA + 7 MLA, 40 MoE layers x 512 experts top-8, optional MTP
blk.42) on its own engine (saguaro-ling; program and CMake target share the Saguaro name), a GGUF of the user's
own or the published sizes once tools/ling/download.json lists their files.  Its engine answers several
conversations at once as many as the card's memory backs (no fixed count of its own).  No --plan: a P7 job.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

FAMILY = "ling"
NAME = "Ling-3.2-air"                      # the --model id (the installer record's model; maya_quants.MODEL)
SHOWN = "Ling-3.2-air"                     # the model question's row (maya_quants.SHOWN["ling"])
IDS = ("Ling-3.2-air",)

ENGINE = {"target": "saguaro-ling", "exe": "saguaro-ling", "planner": False}

QUANTS = {"manifest": "tools/ling/download.json",
          "catalog": None,
          "shown": None,                   # (maya_quants.QUANTS' ling rows: "maya-s" -> Ling-3.2-air-Maya-S ...)
          "keys": ("maya-s", "maya-m", "maya-l"),
          "default": "local"}              # a GGUF of the user's own (--model-dir): no table entry

VISION = None

DRAFTER = {"mtp": "the optional MTP blk.42 (the catalog's models name their own)"}

CONTEXTS = [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]   # the trained reach is 262,144 (CTX_TRAINED);
                                                                           #  524288 and 1048576 ride the engine's
                                                                           #  elastic YaRN past it - extrapolation,
                                                                           #  said the way ERNIE's menu says it
                                                                           #  (saguaro.py set_up_ling, docs/LING.md)
DEFAULT_CONTEXT = None                     # (the fit planner's recommendation, until the engine plans)

PARALLEL = {"supported": True, "max": None,
            "why": None}                   # (no fixed count of its own: the card's memory backs as many as it can)

BACKENDS = ("cuda", "hip")
MIN_CC = 61          # 1.2.8 (l5): Pascal on again - saguaro-ling builds for sm_61 now: L3's kernels gate
                     # wmma / mma per device (ds4_iq.cu tc_ok, ling_kernels.cu mla_dec_wmma_tile_ok) and the Hy4 wmma
                     # kernels it links trap in a pre-Volta device pass (src/hy4/hy4_kernels.cu, its TP wait spins
                     # without __nanosleep) - sm_61 takes the FP32 / DP4A kernels and the portable decode attention;
                     # 6.0 (no DP4A) stays refused. tools/check_pre75.py reads the sources as the build gate


# ------------------------------------------------------------------------------------------------ the fit rules
# (moved here from tools/ling_fit.py verbatim - PLAN-p11-family-descriptors item 2: the fit models dissolve
#  into the descriptors; the setup and the Models page read them from here.  The engine's own `--plan --json`
#  is this family's planner once it has one - P7; until then max_parallel below is the fit, and the setup's
#  fit check (saguaro.py setup_plan_check) asks a planner where there is one.)

import json
import math
from pathlib import Path

GIB = 1 << 30
MIB = 1 << 20

CTX_TRAINED = 262144       # the model's trained context (its GGUF's bailingmoe.context_length; the engine reads it
                           #  as ctx_train, src/ling/ling_model.cu:202, default 262,144)
KV_START = 4096            # the positions a start backs when the K/V is elastic (src/ling/ling_model.cu:1352
                           #  std::min(o_.ctx, 4096), halved only where the card has no room): a 1M ceiling costs a
                           #  short chat nothing more at the load than a 32K one - deeper rows arrive with the
                           #  conversation and take the expert pool's room as they do
DEFAULT_KV = "f16"
KV_FORMATS = ("f16", "q8")

# Exact bytes per token across the 7 trunk MLA layers
KV_BYTES = {
    "f16": 7 * (512 * 2 + 64 * 2),         # 8,064 B/tok (default, bit-faithful to FP16)
    "q8":  7 * (512 + (512 // 32) * 2 + 64 * 2),  # 4,704 B/tok (opt-in INT8 latent)
}
# Extra KV bytes per token for optional MTP blk.42 (1 MLA layer)
MTP_KV_BYTES = {
    "f16": 512 * 2 + 64 * 2,               # 1,152 B/tok
    "q8":  512 + (512 // 32) * 2 + 64 * 2, # 672 B/tok
}

N_LAYERS = 42
N_KDA_LAYERS = 35
N_MLA_LAYERS = 7
N_MOE_LAYERS = 40
N_EXPERTS = 512
N_ACTIVE = 8
TOTAL_TRUNK_EXPERTS = N_MOE_LAYERS * N_EXPERTS  # 20,480

EMB_GIB = 0.398
OUT_GIB = 0.398
TRUNK_BODY_DENSE_GIB = 2.933
DENSE_GIB = EMB_GIB + OUT_GIB + TRUNK_BODY_DENSE_GIB  # 3.729 GiB
KDA_STATE_GIB = (N_KDA_LAYERS * (32 * 128 * 128 + 3 * 4096 * 3) * 4) / GIB  # 0.0732 GiB
MTP_DENSE_GIB = 0.055
VISION_TRANSIENT_GIB = 1.21
CUDA_CTX_GIB = 0.40
HEADROOM_GIB = 1.25  # matches Model::Model headroom (absorbs optional MTP dense+KV so trunk plan is MTP-invariant)
RAM_SPARE_GIB = 8.0
MIN_VRAM_GIB = 7.5   # 8 GB class card minimum (zero-expert VRAM pool works)
AMD_ARCHS = ("gfx11", "gfx12")

# Neutral fallback sizing when no local GGUF file size is supplied (maintainers add official quants in download.json).
DEFAULT_EXPERTS_GIB = 52.0
DEFAULT_QUANT = "local"


def download_manifest() -> dict:
    p = Path(__file__).resolve().parents[1] / "tools" / "ling" / "download.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"name": "Ling-3.2-air", "default_kv": DEFAULT_KV, "quants": {}}


def quant_files(quant: str | None, manifest: dict | None = None) -> dict:
    """A size's files as the table lists them ({name: [bytes, sha256]}); {} for a size not made yet or not listed."""
    q = ((manifest or download_manifest()).get("quants") or {}).get(quant or "") or {}
    return dict(q.get("files") or {})


def listed(manifest: dict | None = None) -> list:
    """The sizes whose files the table lists (their sizes and sha256 known), in the table's order."""
    m = manifest or download_manifest()
    return [q for q in (m.get("quants") or {}) if quant_files(q, m)]


def published(quant: str | None, manifest: dict | None = None) -> bool:
    """Whether the setup may download a size: its files are listed and the table names the repo and its commit."""
    m = manifest or download_manifest()
    return bool(quant_files(quant, m) and m.get("repo") and m.get("revision"))


def quant_spec(quant: str | None = None, gguf_gib: float | None = None,
               experts_gib: float | None = None) -> dict:
    """What a size takes: the table's own figures where it gives them, else from its files' bytes (a listed size) or
    the GGUF on the disk (gguf_gib); a size with no file yet has no figure of its own (the neutral fallback)."""
    manifest = download_manifest()
    q = (manifest.get("quants") or {}).get(quant or "") or {}
    if q.get("experts_gib"):
        return {
            "dense_gib": float(q.get("dense_gib", DENSE_GIB)),
            "experts_gib": float(q["experts_gib"]),
            "memory_gb": float(q.get("memory_gb", DENSE_GIB + float(q["experts_gib"]) + 4.0)),
        }
    files = quant_files(quant, manifest)
    if files and not (gguf_gib and gguf_gib > 0) and not (experts_gib and experts_gib > 0):
        gguf_gib = sum(int(v[0]) for v in files.values()) / GIB
    if experts_gib is not None and experts_gib > 0:
        eg = float(experts_gib)
    elif gguf_gib is not None and gguf_gib > 0:
        eg = max(1.0, float(gguf_gib) - DENSE_GIB)
    else:
        eg = DEFAULT_EXPERTS_GIB
    return {
        "dense_gib": round(DENSE_GIB, 2),
        "experts_gib": round(eg, 2),
        "memory_gb": round(DENSE_GIB + eg + 4.0, 1),
    }


def normalize_kv(kv: str | None) -> str:
    k = str(kv or DEFAULT_KV).strip().lower()
    if k in ("q8", "int8"):
        return "q8"
    return "f16"


def kv_gib(ctx: int, kv: str = DEFAULT_KV, include_mtp: bool = False) -> float:
    """GiB of trunk KV a conversation written to `ctx` ends with - the worst case, not the load: elastic, the start
    backs kv_committed(ctx) positions and the rest arrives with the conversation (the expert pool gives way)."""
    k = normalize_kv(kv)
    b = int(ctx) * (KV_BYTES[k] + (MTP_KV_BYTES[k] if include_mtp else 0))
    return b / GIB


def kv_committed(ctx: int, kv_start: int = KV_START) -> int:
    """The positions of K/V the engine backs at the load when the K/V is elastic (SAGUARO_LING_ELASTIC_KV,
    src/ling/ling_model.cu:1352): the start span, not the --max-context ceiling.  A kv_start of 0 would mean
    "no elastic": every position the ceiling names."""
    return ctx if kv_start <= 0 or kv_start >= ctx else kv_start


def _prefill_chunk_for_free(free_after_weights_gib: float) -> tuple[int, float]:
    """Mirror Model::Model adaptive prefill chunk P and its scratch footprint per GPU."""
    if free_after_weights_gib < 3.0:
        return 128, 0.35
    if free_after_weights_gib < 6.0:
        return 256, 0.50
    if free_after_weights_gib < 10.0:
        return 512, 0.72
    if free_after_weights_gib < 14.0:
        return 1024, 1.05
    return 2048, 1.55


def _layer_split(n_gpu: int) -> list[tuple[int, int]]:
    """Mirror Model::Model layer split across GPUs (matches ling_model.cu)."""
    n_gpu = max(1, int(n_gpu))
    out = []
    for gi in range(n_gpu):
        l0 = (gi * N_LAYERS) // n_gpu
        l1 = ((gi + 1) * N_LAYERS) // n_gpu
        out.append((l0, l1))
    return out


def plan(vram_gbs: list[float] | float, ctx: int, kv: str = DEFAULT_KV, quant: str | None = None,
         ram_gb: float = 0.0, reserve_gb: float = 0.0, gguf_gib: float | None = None,
         experts_gib: float | None = None, elastic: bool = True) -> dict:
    """Compute exact per-GPU & host placement plan matching maya-ling's runtime planner.

    Invariant: trunk KV format and trunk_vram_slots do NOT depend on whether MTP drafting is loaded.
    elastic (the engine's default where its cards have VMM - CUDA's, or ROCm's on a L11 HIP build): the load
    charges the KV of kv_committed(ctx) positions and the expert pool keeps the rest (a conversation takes it
    back as it writes past the span); elastic=False (SAGUARO_LING_ELASTIC_KV=0, an APU, or a ROCm without the
    virtual-memory API) charges the whole ceiling at the load, as the static caches do.
    """
    kv = normalize_kv(kv)
    qs = quant_spec(quant, gguf_gib=gguf_gib, experts_gib=experts_gib)
    gbs = [float(vram_gbs)] if isinstance(vram_gbs, (int, float)) else [float(x) for x in vram_gbs]
    if not gbs:
        gbs = [0.0]
    ngpu = len(gbs)
    splits = _layer_split(ngpu)
    kv_ctx = kv_committed(int(ctx)) if elastic else int(ctx)
    kv_per_mla_gib = (kv_ctx * (KV_BYTES[kv] / N_MLA_LAYERS)) / GIB
    kda_per_layer_gib = KDA_STATE_GIB / N_KDA_LAYERS
    exp_per_layer_gib = qs["experts_gib"] / N_MOE_LAYERS
    exp_blob_gib = exp_per_layer_gib / N_EXPERTS
    # MLA layer indices in Ling-3.2-air: layers 5, 11, 17, 23, 29, 35, 41 (1-based every 6th -> 0-based 5,11,17,23,29,35,41)
    mla_layers = {5, 11, 17, 23, 29, 35, 41}

    per_gpu = []
    total_vram_slots = 0
    total_vram_exp_gib = 0.0
    total_non_exp_gib = 0.0
    fits_trunk = True

    for gi, (vram_gb, (l0, l1)) in enumerate(zip(gbs, splits)):
        n_l = l1 - l0
        n_mla = sum(1 for il in range(l0, l1) if il in mla_layers)
        n_kda = n_l - n_mla
        n_moe = max(0, l1 - max(l0, 2))
        dense_g = (EMB_GIB if gi == 0 else 0.0) + (OUT_GIB if gi == ngpu - 1 else 0.0) + \
            TRUNK_BODY_DENSE_GIB * (n_l / N_LAYERS)
        state_kv_g = n_mla * kv_per_mla_gib + n_kda * kda_per_layer_gib
        eff_vram = max(0.0, vram_gb - float(reserve_gb))
        free_before_scratch = eff_vram - CUDA_CTX_GIB - dense_g - state_kv_g
        p_chunk, scratch_g = _prefill_chunk_for_free(max(0.0, free_before_scratch))
        need_non_exp = CUDA_CTX_GIB + dense_g + state_kv_g + scratch_g
        free_before_pool = eff_vram - need_non_exp
        if free_before_pool < 0.25:
            fits_trunk = False
        budget = max(0.0, free_before_pool - HEADROOM_GIB)
        gpu_moe_gib = n_moe * exp_per_layer_gib
        frac = min(1.0, budget / gpu_moe_gib) if gpu_moe_gib > 0 else 0.0
        slots_per_layer = min(N_EXPERTS, int(math.floor(frac * N_EXPERTS)))
        gpu_slots = slots_per_layer * n_moe
        gpu_exp_gib = gpu_slots * exp_blob_gib
        total_vram_slots += gpu_slots
        total_vram_exp_gib += gpu_exp_gib
        total_non_exp_gib += need_non_exp
        per_gpu.append({
            "gpu": gi,
            "layers": [l0, l1],
            "vram_gb": round(vram_gb, 2),
            "dense_gib": round(dense_g, 2),
            "kv_gib": round(state_kv_g, 2),
            "scratch_gib": round(scratch_g, 2),
            "prefill_chunk": p_chunk,
            "free_before_pool_gib": round(max(0.0, free_before_pool), 2),
            "vram_slots": gpu_slots,
            "moe_experts": n_moe * N_EXPERTS,
            "vram_exp_gib": round(gpu_exp_gib, 2),
        })

    # Host RAM vs SSD split (matching Model::Model 8 GiB RAM spare)
    offload_layers = [g for g in per_gpu if g["vram_slots"] < g["moe_experts"]]
    all_resident = len(offload_layers) == 0 and fits_trunk
    ram_budget = max(0.0, float(ram_gb) - RAM_SPARE_GIB) if ram_gb > 0 else qs["experts_gib"]
    ram_used_gib = 0.0
    ssd_used_gib = 0.0
    ram_slots = 0
    ssd_slots = 0
    for g in per_gpu:
        n_moe = g["moe_experts"] // N_EXPERTS
        n_res_l = (g["vram_slots"] // n_moe) if n_moe > 0 else N_EXPERTS
        if n_res_l >= N_EXPERTS:
            continue
        non_vram = N_EXPERTS - n_res_l
        for _ in range(n_moe):
            if ram_used_gib + exp_per_layer_gib <= ram_budget:
                ram_used_gib += exp_per_layer_gib
                ram_slots += non_vram
            else:
                ssd_used_gib += non_vram * exp_blob_gib
                ssd_slots += non_vram

    vram_pct = 100.0 * total_vram_slots / TOTAL_TRUNK_EXPERTS
    active_tok_gib = (qs["experts_gib"] / N_EXPERTS) * N_ACTIVE + qs["dense_gib"]
    return {
        "fits_trunk": fits_trunk,
        "resident": all_resident,
        "kv": kv,
        "ctx": int(ctx),
        "kv_bytes_per_tok": KV_BYTES[kv],
        "kv_gib": round(kv_gib(ctx, kv), 3),          # the ceiling written full: what a long conversation costs
        "kv_start_gib": round(kv_gib(kv_ctx, kv), 3),  # what the load really allocates (the elastic start span,
                                                       #  or the whole ceiling when the caches are static)
        "kv_committed": kv_ctx,
        "elastic": bool(elastic),
        "kda_state_gib": round(KDA_STATE_GIB, 3),
        "dense_gib": round(qs["dense_gib"], 2),
        "experts_gib": round(qs["experts_gib"], 2),
        "active_per_tok_gib": round(active_tok_gib, 2),
        "mtp_gib": round(MTP_DENSE_GIB + kv_gib(ctx, kv, include_mtp=True) - kv_gib(ctx, kv), 3),
        "vision_permanent_gib": 0.0,
        "vision_transient_gib": VISION_TRANSIENT_GIB,
        "vram_slots": total_vram_slots,
        "total_experts": TOTAL_TRUNK_EXPERTS,
        "vram_pct": round(vram_pct, 1),
        "vram_exp_gib": round(total_vram_exp_gib, 2),
        "ram_slots": ram_slots,
        "ram_gib": round(ram_used_gib, 2),
        "ssd_slots": ssd_slots,
        "ssd_gib": round(ssd_used_gib, 2),
        "need_non_exp_gib": round(total_non_exp_gib, 2),
        "gpus": ngpu,
        "per_gpu": per_gpu,
    }


# --parallel N (L9): maya-ling binds every conversation to its own span of the elastic context cache - backed
# rows and all - on ONE GPU (the engine refuses --tp and the layer split for it).  What a conversation costs the
# card at its full context is its MLA rows + the drafter's pair + its KDA state.  Those rows come out of the SAME
# VRAM the single-conversation plan gave the expert pool, and a 128B MoE needs that pool resident to answer fast -
# so the running conversations' caches are bounded to a share of it (MiniMax's rule, MM3_PARALLEL_VRAM_SHARE),
# the rest kept for experts; the elastic cache backs a conversation deeper only as far as it is read, and what is
# not read costs nothing, so this worst-case (full-context) bound is the honest one the menu offers.
PARALLEL_MAX = 32           # (the menu's ceiling, as the command line's 1-32 (p2-concurrency-above-8): Ling's
                             #  engine has no fixed conversation count of its own - it answers as many as the
                             #  card's memory backs, and max_parallel's fit below is what says how many; the
                             #  other engines' menus stop at their engines' own caps - 8 for GLM's, DeepSeek's,
                             #  MiniMax's and Inkling 2's, 32 for Qwen3.8-Flash-Next's layer split)
PARALLEL_CONV_SHARE = 1 / 3
PARALLEL_POOL_MIN_GIB = 0.5   # (never leave the expert pool under this: the card says so and the menu offers 1)


def conv_gib(ctx: int, kv: str = DEFAULT_KV) -> float:
    """What ONE MORE conversation costs the card at full context: its MLA + drafter KV rows and its KDA state."""
    return kv_gib(ctx, kv, include_mtp=True) + KDA_STATE_GIB


def max_parallel(vram_gbs: list[float] | float, ctx: int, kv: str = DEFAULT_KV, quant: str | None = None,
                 reserve_gb: float = 0.0, gguf_gib: float | None = None,
                 experts_gib: float | None = None) -> int:
    """The conversations --parallel may offer at this context (L9): 1 where the trunk does not fit or the machine
    is not the engine's one-GPU shape (it refuses --tp / a layer split at --parallel), else as many full-context
    conversations as fit in PARALLEL_CONV_SHARE of the single plan's expert-pool budget - the first one is already
    counted in the trunk, so the share buys the EXTRA ones - keeping at least PARALLEL_POOL_MIN_GIB for experts,
    capped at PARALLEL_MAX."""
    gbs = [float(vram_gbs)] if isinstance(vram_gbs, (int, float)) else [float(x) for x in vram_gbs]
    if len(gbs) != 1:
        return 1   # (maya-ling --parallel runs on one GPU for now: the layer split is not bound per conversation)
    p = plan(gbs, ctx, kv, quant, reserve_gb=reserve_gb, gguf_gib=gguf_gib, experts_gib=experts_gib)
    if not p["fits_trunk"]:
        return 1
    budget = p["per_gpu"][0]["free_before_pool_gib"] - HEADROOM_GIB   # (what the pool got for one conversation)
    extra = conv_gib(ctx, kv)
    if extra <= 0.0 or budget <= PARALLEL_POOL_MIN_GIB:
        return 1
    room = min(budget * PARALLEL_CONV_SHARE, budget - PARALLEL_POOL_MIN_GIB) / extra   # (conversations the share backs)
    return max(1, min(PARALLEL_MAX, 1 + int(room)))


def recommended_context(vram_gbs: list[float] | float, kv: str = DEFAULT_KV, quant: str | None = None) -> int:
    """Choose default context that leaves healthy VRAM room for experts (524,288 and 1,048,576 - the elastic
    ceiling, past the trained reach - stay available as options: with the K/V elastic none of them costs a start
    more than a short one does, so this recommends room for experts, a ceiling a chat can grow into)."""
    gbs = [float(vram_gbs)] if isinstance(vram_gbs, (int, float)) else [float(x) for x in vram_gbs]
    tot = sum(gbs)
    min_g = min(gbs) if gbs else 0.0
    if min_g < 10.0:
        return 16384
    if min_g < 16.0:
        return 32768
    if tot >= 44.0:
        return 131072
    return 32768  # 1x 24 GB card: 32K FP16 KV = 0.25 GiB, leaving ~17+ GiB for experts


def unsupported(backend: str, win: bool, gpus: list[dict], ram_gb: float = 0.0) -> str | None:
    """Clear refusal message for unsupported machines (None = supported).  AMD (backend "hip"): the setup's amd_gpus
    entries ({"arch": "gfx1151", "vram_gb", "unified_memory": an APU whose memory is the RAM - no VRAM minimum}).
    Windows: NVIDIA, and AMD since 1.3.6 on the same card rules - its engine builds on Windows, not yet run there with a graphics card (the setup warns at its step 1, as it does for saguaro-qfn and saguaro-hy4).  The CPU is
    never a refusal: without AVX2 the CPU lane runs its AVX1 rows (iq_avx1_kern.inc, bit-identical to ggml-cpu's dot)
    for the quants' types (IQ2_XXS / IQ2_S / IQ3_S among them), exactly as saguaro-hy4's lane does - check_pc says
    which lane a CPU gets."""
    if backend == "hip":
        if len(gpus) > 1:
            return "Ling-3.2-air on AMD runs on one GPU for now: pick one (--gpu N)"
        if gpus and not str(gpus[0].get("arch") or "").startswith(AMD_ARCHS):
            return ("Ling-3.2-air on AMD needs a Radeon RX 7000 / 9000, a Radeon PRO W7000 / AI PRO R9700 or a Ryzen "
                    "AI Max (Strix / Gorgon Halo) GPU - RDNA 3, 3.5 or 4 (gfx11 / gfx12); other AMD GPUs are not "
                    "supported by its engine yet")
        v = float(gpus[0].get("vram_gb") or 0) if gpus else 0.0
        if gpus and not gpus[0].get("unified_memory") and 0 < v < MIN_VRAM_GIB:
            return (f"GPU {gpus[0].get('name', '?')} has {v:.1f} GB VRAM (minimum {MIN_VRAM_GIB:.1f} GB for "
                    "Ling-3.2-air trunk + KV)")
        return None
    if win and backend != "cuda":
        return "Ling-3.2-air (saguaro-ling) on Windows runs on NVIDIA GPUs only; on an AMD GPU it needs Linux for now"
    if backend == "metal":
        return "Ling-3.2-air (saguaro-ling) requires an NVIDIA CUDA GPU (compute capability >= 6.1); Metal is not supported yet"
    if not gpus:
        return "Ling-3.2-air requires at least one NVIDIA CUDA GPU with >= 8 GB VRAM"
    for g in gpus:
        cc = g.get("cc") or g.get("compute_cap")
        if cc is not None:
            try:
                cc_num = int(str(cc).replace(".", ""))
                if cc_num < 10:
                    cc_num *= 10
                if cc_num < MIN_CC:
                    return (f"GPU {g.get('name', '?')} has compute capability {cc} (< {MIN_CC / 10:.1f}); Ling-3.2-air runs "
                            "on a Tesla P40 / GTX 10 (Pascal 6.1: no tensor cores - its FP32 / DP4A "
                            "kernels) or newer, older cards are not supported by its engine")
            except ValueError:
                pass
        v = float(g.get("vram_gb") or 0)
        if v > 0 and v < MIN_VRAM_GIB:
            return f"GPU {g.get('name', '?')} has {v:.1f} GB VRAM (minimum {MIN_VRAM_GIB:.1f} GB for Ling-3.2-air trunk + KV)"
    return None


def smaller_quant_hint(vram_gbs: list[float] | float, ram_gb: float, ctx: int, kv: str,
                       current_quant: str | None = None, gguf_gib: float | None = None,
                       elastic: bool = True) -> str:
    """Suggest a smaller published quant (when download.json lists any), shorter context, or --kv q8."""
    sizes = {q: quant_spec(q)["memory_gb"] for q in listed()}   # (only the sizes that exist)
    if sizes:
        cur_p = plan(vram_gbs, ctx, kv, current_quant, ram_gb=ram_gb, gguf_gib=gguf_gib, elastic=elastic)
        cur_mem = quant_spec(current_quant, gguf_gib=gguf_gib)["memory_gb"]
        for q, mem in sorted(sizes.items(), key=lambda kvp: kvp[1]):
            if mem < cur_mem:
                p = plan(vram_gbs, ctx, kv, q, ram_gb=ram_gb, elastic=elastic)
                if p["fits_trunk"] and (p["ssd_slots"] == 0 or p["ssd_slots"] < cur_p["ssd_slots"]):
                    note = "fits RAM without SSD streaming" if p["ssd_slots"] == 0 else f"cuts SSD spill to {p['ssd_gib']:.1f} GiB"
                    return f"try {q} (~{mem:.0f} GB total, {note})"
    if elastic and ctx > KV_START:
        # (the K/V is elastic: a shorter --context costs the load nothing - the trunk is what does not fit here)
        return "try a smaller quant or use --force-fit to proceed anyway"
    if ctx > 16384:
        return "try a smaller quant, a shorter context (--context 16384 or 32768), or --kv q8"
    return "try a smaller quant or use --force-fit to proceed anyway"


def verdict(vram_gbs: list[float] | float, ram_gb: float, ctx: int, kv: str = DEFAULT_KV,
            quant: str | None = None, reserve_gb: float = 0.0, gguf_gib: float | None = None,
            elastic: bool = True) -> tuple[str, str]:
    """Return (verdict, human_line): verdict in {'fits', 'runs slowly', 'does not fit'}.  elastic: the K/V of
    plan() - a ceiling past the start span costs a start only its span, so the fit is the load's fit."""
    p = plan(vram_gbs, ctx, kv, quant, ram_gb=ram_gb, reserve_gb=reserve_gb, gguf_gib=gguf_gib, elastic=elastic)
    kv_word = (f"{kv.upper()} KV {p['kv_gib']:.2f} GiB" if not elastic or ctx <= KV_START else
               f"{kv.upper()} KV {p['kv_gib']:.2f} GiB written full - {p['kv_start_gib']:.2f} GiB of it at the "
               "load, the rest taken from the experts' room as a conversation writes")
    if not p["fits_trunk"]:
        hint = smaller_quant_hint(vram_gbs, ram_gb, ctx, kv, quant, gguf_gib=gguf_gib, elastic=elastic)
        return "does not fit", (
            f"trunk + KV ({p['need_non_exp_gib']:.1f} GiB non-expert) does not fit available VRAM at {ctx} ctx ({kv}); {hint}"
        )
    if p["resident"]:
        return "fits", (
            f"all {p['total_experts']} routed experts fit in VRAM ({p['vram_exp_gib']:.1f} GiB) at {ctx} ctx ({kv_word})"
        )
    if p["vram_slots"] == 0:
        hint = smaller_quant_hint(vram_gbs, ram_gb, ctx, kv, quant, gguf_gib=gguf_gib, elastic=elastic)
        where = f"RAM + SSD ({p['ssd_gib']:.1f} GiB on NVMe)" if p["ssd_slots"] > 0 else f"host RAM ({p['ram_gib']:.1f} GiB)"
        return "runs slowly", (
            f"zero-expert VRAM pool (trunk + KV leave no room for expert slots); all routed experts run from {where}; {hint}"
        )
    if p["ssd_slots"] > 0:
        hint = smaller_quant_hint(vram_gbs, ram_gb, ctx, kv, quant, gguf_gib=gguf_gib, elastic=elastic)
        return "runs slowly", (
            f"{p['vram_pct']:.1f}% of experts in VRAM ({p['vram_exp_gib']:.1f} GiB), "
            f"{p['ram_gib']:.1f} GiB in RAM, {p['ssd_gib']:.1f} GiB streamed from NVMe SSD; {hint}"
        )
    return "fits", (
        f"{p['vram_pct']:.1f}% of experts in VRAM ({p['vram_slots']}/{p['total_experts']}, {p['vram_exp_gib']:.1f} GiB), "
        f"rest in host RAM ({p['ram_gib']:.1f} GiB), {kv_word}"
    )
