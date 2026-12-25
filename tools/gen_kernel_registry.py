#!/usr/bin/env python3
"""tools/gen_kernel_registry.py - generate the kernel registry (1.4 P6 item 3; ref/PLAN-migration.md
P6 item 3: "A registry: each kernel variant declares the capabilities it needs ...; the engine picks
per card from the card's capability class (tuning/*.toml), never from an exact-cc match"; ARCH 4.1;
SPEC CFG-5; D-005: "Support every NVIDIA sm_60..current and other AMD/Apple parts via
capability-class inheritance ... untested cards must work").

Emits include/saguaro/config/kernel_registry_generated.hpp:

  * the 25 CFG-5 capability classes (tuning_schema.load(<family>)'s class tree - the same data
    tools/test_tuning_tomls.py pins - --family picks the tuning file, the seven trees being
    pinned identical to each other; the GLM merge's ops read tuning/glm.toml's,
    DESIGN-p7-glm-kernels §5 unit 1), each with its OWN declared capabilities (never inherited,
    CFG-5), its backend and its targets (the class tree's match string, expanded per class);
  * the kernel-variant table below: each variant declares the capabilities it needs (the CFG-5
    vocabulary), the backend it serves and the class its kernels are exact for ("" = any class
    declaring the needs);
  * classify (compute capability / gcnArchName / Metal chip -> class id, "" when unknown), pick
    (the best registered variant whose needs the device's OWN class declares and whose targets
    include the device - ARCH 4.1: "It never picks from a list of tested cards") and the fallback
    line (PLAN item 3: "Unknown capability = the portable kernel + one log line, never an abort").

The variant table is this file's data (the house pattern of tools/gen_tuning_table.py holding the
class metadata): one entry per kernel family today's selection answers - the interleaved decode
kernels (mmvq_il_table.hpp / arch_kernel_map_test), the AMD matrix-core prompt kernels
(gfx_arch.hpp's WMMA lists), the FP16 / int8 tensor-core prompt kernels (DESIGN's per-arch map),
the Metal simdgroup kernels (engines/qfn/metal/kernels/mma.metal), the GL0.4 shared linear rows
(glimmer_linear - the embedding read, the fused [q, gate, k, v] projection, the sandwich, SwiGLU,
the q8_1 activation quantise; portable-only today, the reads' MMQ being QFN's kernels as they are)
and the GLM merge's two prompt ops (glm_prompt_attn /
glm_prompt_experts, DESIGN-p7-glm-kernels §3.2: the mla_attn_* family and the MMQ / RDNA4-fused /
PF_WMMA / dp4a expert paths), inert until the GLM port wires pick() (R7: the env switches they
replace stay) - each with the portable variant its class falls back to.  The engines do not read the
header yet (wiring the launch paths is card work); the pick table is pinned by
tools/test_kernel_registry.py and the engine's own kernel_registry_test, CPU only.

    python3 tools/gen_kernel_registry.py           (writes the header)
    python3 tools/gen_kernel_registry.py --check   (exit 1 while it is not what this file gives)
    python3 tools/gen_kernel_registry.py --family glm   (the class tree from tuning/glm.toml)

CPU only, no engine, no GPU.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import tuning_schema as TS  # noqa: E402

OUT = ROOT / "include" / "saguaro" / "config" / "kernel_registry_generated.hpp"
OUT_CMAKE = ROOT / "cmake" / "kernel_targets_generated.cmake"

# The 12 CFG-5 capabilities, in tools/tuning_schema.py's order - the vocabulary a variant's `needs`
# draws from and a class declares from.
CAPS = TS.CAPS

# The backend a class's kernels are compiled for: the class id's vendor prefix.
BACKEND_OF_PREFIX = (("nv.", "cuda"), ("amd.", "hip"), ("apple", "metal"), ("x86.", "cpu"), ("arm.", "cpu"))


def backend_of(class_id: str) -> str:
    for prefix, backend in BACKEND_OF_PREFIX:
        if class_id.startswith(prefix):
            return backend
    raise ValueError(f"class {class_id!r} carries no known vendor prefix")


# ---- the class tree's match strings, expanded per class ----
#
# The NVIDIA matches enumerate compute capabilities ("sm_61/62" -> sm_61, sm_62; bare numbers take
# the first token's prefix).  The AMD matches are exact targets or one-digit families ("gfx103x" =
# the gfx103N parts).  Apple's are chip generations.  A target the expansion does not name is an
# unknown card: classify returns "" and pick falls back to the portable kernel with one log line
# (PLAN item 3) - today's behaviour for every part the tree does not name (no row, no WMMA kernel).

def cc_targets(match: str) -> tuple:
    """The compute capabilities a class's match names ("sm_61/62" -> ("sm_61", "sm_62")); no other
    backend's match is a compute capability."""
    if not match.startswith("sm_"):
        return ()
    out = []
    prefix = ""
    for token in match.split("/"):
        if token.startswith("sm_"):
            prefix = token[:3]
            out.append(token)
        else:
            out.append(prefix + token)
    return tuple(out)


def gfx_targets(match: str) -> tuple:
    """The gcnArchName targets / families a class's match names ("gfx908/90a/94x" -> the three)."""
    if not match.startswith("gfx"):
        return ()
    out = []
    prefix = ""
    for token in match.split("/"):
        if token.startswith("gfx"):
            prefix = token[:3]   # the bare tokens take the "gfx" prefix ("90a" -> "gfx90a")
            out.append(token)
        else:
            out.append(prefix + token)
    return tuple(out)


def metal_tokens(class_id: str, match: str) -> tuple:
    """The chip generations an Apple class's match names ("M3/M4" -> ("M3", "M4")); no other
    backend's match is a chip name."""
    if not class_id.startswith("apple") or not match:
        return ()
    return tuple(match.split("/"))


# ---- the kernel-variant table (PLAN item 3: "each kernel variant declares the capabilities it needs") ----
#
# One entry per kernel family today's selection answers, portable variant included (pick falls
# back to it; never an abort).  `needs` draws from the 12 CFG-5 capabilities; `exact_class` "" is
# "any class declaring the needs", a class id is the CFG-5 `a`-class rule (a variant runs only on
# its exact class).  Registration order is the tie-break pick pins.

KERNEL_VARIANTS = (
    dict(op="decode_mmvq_il", quant="", needs=(), exact_class="", backend="cuda", portable=False,
         note="the interleaved decode kernels (native_mmvq.cu's IL family, mmvq_il_table.hpp's "
              "tables) - compiled for every CUDA class; the per-class table switches "
              "(SAGUARO_SM60_TABLE and friends) are tuning, not capability"),
    dict(op="decode_mmvq_il", quant="", needs=(), exact_class="", backend="", portable=True,
         note="native_mmvq's per-row kernels - the portable decode path"),
    dict(op="prompt_wmma", quant="", needs=("wmma_gfx11",), exact_class="", backend="hip",
         portable=False,
         note="the gfx11 matrix-core prompt kernels (gfx_arch.hpp's gfx11 WMMA list: gfx1100-1103, "
              "gfx1150, gfx1151)"),
    dict(op="prompt_wmma", quant="", needs=("wmma_gfx12",), exact_class="", backend="hip",
         portable=False,
         note="the gfx12 (RDNA4) matrix-core prompt kernels (gfx_arch.hpp's gfx12 WMMA list: "
              "gfx1200, gfx1201)"),
    dict(op="prompt_wmma", quant="", needs=(), exact_class="", backend="", portable=True,
         note="hipBLASLt / the portable kernels - the fallback gfx_arch.hpp's comment names for a "
              "part outside the WMMA lists"),
    dict(op="prompt_mma_f16", quant="", needs=("mma_f16",), exact_class="", backend="cuda",
         portable=False,
         note="the FP16 tensor-core prompt kernels (wmma on sm_70+, mma on sm_75+; DESIGN's "
              "per-arch map)"),
    dict(op="prompt_mma_f16", quant="", needs=(), exact_class="", backend="", portable=True,
         note="the FP32 / cuBLAS prompt path - a class that declares no FP16 tensor cores "
              "(sm_61 runs FP16 at 1/64 rate: CFG-5's own example)"),
    dict(op="prompt_mma_i8", quant="", needs=("mma_i8",), exact_class="", backend="cuda",
         portable=False,
         note="the int8 tensor-core prompt kernels (sm_75+; DESIGN's per-arch map)"),
    dict(op="prompt_mma_i8", quant="", needs=(), exact_class="", backend="", portable=True,
         note="the dp4a MMQ tiles (dp4a_mmq.cu - the sm_61 path today)"),
    dict(op="attn_qk_norm", quant="", needs=(), exact_class="", backend="", portable=True,
         note="the gated-attention families' QK RMS-norm (src/kernels/cuda/glimmer_attn.cu and its CPU "
              "twin; DESIGN-glimmer-shared.md's shared row) - one warp reduction per head_dim vector, "
              "memory-bound at every class: no tensor-core variant exists to declare"),
    dict(op="attn_out_gate", quant="", needs=(), exact_class="", backend="", portable=True,
         note="the sigmoid output gate before o_proj (the same source) - element-wise, the portable "
              "kernel is the only variant"),
    dict(op="attn_decode_splitk", quant="", needs=("mma_f16",), exact_class="", backend="cuda",
         portable=False,
         note="the FP16 tensor-core split-K decode (sm_70+: nvcuda::wmma, the GQA group as the M = 16 "
              "tile, two passes over the range - glimmer_decode_body.cuh)"),
    dict(op="attn_decode_splitk", quant="", needs=("wmma_gfx11",), exact_class="", backend="hip",
         portable=False,
         note="the gfx11 WMMA path of the same split-K decode (rdna_wmma.hpp's builtins, the hy4 "
              "operand conventions)"),
    dict(op="attn_decode_splitk", quant="", needs=("wmma_gfx12",), exact_class="", backend="hip",
         portable=False,
         note="the gfx12 (RDNA4) WMMA path of the same split-K decode"),
    dict(op="attn_decode_splitk", quant="", needs=(), exact_class="", backend="", portable=True,
         note="the FP32 warp-shuffle path - sm_60/61 (FP16 is 1/64 rate there), RDNA2 and every class "
              "declaring no matrix cores (D-005: the portable kernel, one log line, never an abort)"),
    dict(op="attn_prefill", quant="", needs=("mma_f16",), exact_class="", backend="cuda",
         portable=False,
         note="the FP16 tensor-core prefill tile (sm_70+: nvcuda::wmma, the GQA group as the M = 16 tile, "
              "two passes over the causal + window key range - glimmer_prefill_body.cuh)"),
    dict(op="attn_prefill", quant="", needs=("wmma_gfx11",), exact_class="", backend="hip",
         portable=False,
         note="the gfx11 WMMA path of the same prefill tile (rdna_wmma.hpp's builtins, the hy4 operand "
              "conventions)"),
    dict(op="attn_prefill", quant="", needs=("wmma_gfx12",), exact_class="", backend="hip",
         portable=False,
         note="the gfx12 (RDNA4) WMMA path of the same prefill tile (the #35129 chunk / ubatch > 64 "
              "hazard class: the per-tile loop is the on-card gfx1201 batch's to confirm)"),
    dict(op="attn_prefill", quant="", needs=(), exact_class="", backend="", portable=True,
         note="the FP32 warp-shuffle prefill path - sm_60/61 (FP16 is 1/64 rate there), RDNA2 and every "
              "class declaring no matrix cores (D-005: the portable kernel, one log line, never an abort)"),
    dict(op="decode_simdgroup", quant="", needs=("simdgroup_mm",), exact_class="", backend="metal",
         portable=False,
         note="the Metal simdgroup matrix kernels (engines/qfn/metal/kernels/mma.metal)"),
    dict(op="decode_simdgroup", quant="", needs=(), exact_class="", backend="", portable=True,
         note="the scalar decode path - a Metal part that declares no simdgroup matrix"),
    # GL0.4-shared's five shared rows (DESIGN-glimmer-shared.md :27-28,34-36; Q15 "what both need goes
    # in the shared registry, not the family"): the kernels live in include/saguaro/kernels/
    # glimmer_linear.hpp + src/kernels/{cpu,cuda}/glimmer_linear.*, and models/glimmer links them
    # through its own target.  Portable-only today - the capability-specific variants of the reads'
    # products are QFN's kernels as they are (prompt_mma_i8's dp4a tile and the sm_75+ int8
    # tensor-core path above), registered once there and not re-registered here; the per-shape fit
    # assessment is REPORT-gl0-4-shared.md.
    dict(op="embd_norm", quant="", needs=(), exact_class="", backend="", portable=True,
         note="GL0.4's embedding rows + weightless RMS-norm (maya::kernels::embd_norm) - the row is "
              "dequantized on the host by design on every backend and no kernel runs, so there is no "
              "capability-specific variant: the portable path is the only form"),
    dict(op="qkv_gate", quant="", needs=(), exact_class="", backend="", portable=True,
         note="GL0.4's fused [q, gate, k, v] GEMV/GEMM (maya::kernels::qkv_gate over gemv_q - one "
              "quantise, four projections) - the portable row-wise path on every backend; the prompt "
              "reads' MMQ is QFN's registry kernels as they are where the shape fits (prompt_mma_i8's "
              "variants; the per-shape assessment is REPORT-gl0-4-shared.md)"),
    dict(op="sandwich", quant="", needs=(), exact_class="", backend="", portable=True,
         note="GL0.4's fused norm + residual + quantise (maya::kernels::sandwich - the post-norm, the "
              "residual, the next pre-norm and the q8_1 quantise in one pass, the weights nullable) - "
              "the portable path on every backend; no capability a card must declare"),
    dict(op="swiglu", quant="", needs=(), exact_class="", backend="", portable=True,
         note="GL0.4's SwiGLU FFN (maya::kernels::swiglu / silu_mul - silu(gate) * up with the "
              "optional q8_1 of the act) - the portable path on every backend; the MMQ SWIGLU_Q8 "
              "epilogue is the engine's prompt path's, not this kernel's"),
    dict(op="quantize_q8_1", quant="", needs=(), exact_class="", backend="", portable=True,
         note="GL0.4's q8_1 activation quantise (maya::kernels::quantize_q8_1 - llama.cpp's "
              "quantize_q8_1: one 36-byte block per 32 values, the warp butterfly's add order "
              "reproduced) - the portable path on every backend; the trained per-token INT8 "
              "activation path is GL0.10's"),
    dict(op="act_mmq_i8", quant="", needs=("dp4a",), exact_class="", backend="cuda", portable=False,
         note="the per-token INT8 activation MMQ's int8 dp4a path (src/kernels/cuda/glimmer_linear.cu's "
              "mmv_q_i8_kernel, __dp4a on sm_61+); the kernel is in the shared lane since gl0-4-shared, "
              "and this entry is the selection table the GL0.10 "
              "plan names for the 27B (the second family the design promotes a path for); the sm_75 IMMA "
              "and the iu8 WMMA accelerated variants land with their kernels after a card check"),
    dict(op="act_mmq_i8", quant="", needs=(), exact_class="", backend="", portable=True,
         note="the q8_1 activation path (gl0-4's linear kernels) - the fallback a class declaring no "
              "int8 dot gets (sm_60, Metal, and the HIP classes until the iu8 WMMA / dot4 variants "
              "land), per the plan's sm_60 and Metal keep q8_1"),
    # ---- the GLM merge's two prompt ops (P7 GLM kernels merge, A9 2.1; DESIGN-p7-glm-kernels
    # §3.2).  pick()'s needs are an AND over the twelve, so a variant that today serves "gfx11 or
    # gfx12" cannot be one entry; the table registers each path under the capability its DEFAULT
    # class declares (f16q <- wmma_gfx11: today's default on the other gfx11 parts; wmma2 <-
    # wmma_gfx12: today's default on RDNA4), which answers the same pick on every class the
    # selection code names (glm_prefill.cu's mla_attn_path / moe_wmma_on, glm_batch.cu's tc_ok and
    # mla_wmma2_arch probes, moe_fused_rdna4.cu's gfx12 gate).  The env A/Bs they replace
    # (SAGUARO_GLM_MLA_WMMA / SAGUARO_GLM_MLA_F16 / SAGUARO_GLM_PREFILL_ATTN / SAGUARO_PF_WMMA)
    # stay until the GLM port wires pick() (R7); the registration is additive and inert.
    dict(op="glm_prompt_attn", quant="", needs=("wmma_gfx11",), exact_class="", backend="hip",
         portable=False,
         note="rocWMMA attention on FP16 q_abs (mla_attn_f16q, glm_batch.cu) - today's default on the "
              "gfx11 parts other than gfx1151 (glm_prefill.cu's mla_attn_path); "
              "SAGUARO_GLM_PREFILL_ATTN=f16q forces it, and it stays reachable there until the port "
              "wires pick()"),
    dict(op="glm_prompt_attn", quant="", needs=("wmma_gfx12",), exact_class="", backend="hip",
         portable=False,
         note="wave32 WMMA F32 attention (mla_attn_wmma2, glm_batch.cu) - today's default on gfx12 "
              "(RDNA4) and on gfx1151; a class-level pick cannot split gfx1150 (f16q today) from "
              "gfx1151 (wmma2 today) inside amd.rdna35, which declares wmma_gfx11 only - the env "
              "switch keeps that A/B until the port wires pick()"),
    dict(op="glm_prompt_attn", quant="", needs=("mfma",), exact_class="", backend="hip",
         portable=False,
         note="the MFMA twin of mla_attn_wmma2 on CDNA3/4 (gfx942 / gfx950) - today an opt-in "
              "(SAGUARO_GLM_PREFILL_ATTN=mfma; the default there is the F32 kernel)"),
    dict(op="glm_prompt_attn", quant="", needs=("mma_f16",), exact_class="", backend="cuda",
         portable=False,
         note="FP16 tensor-core prompt attention (mla_attn_tc_kernel, glm_batch.cu's tc_ok probe) - "
              "today's default on sm_70+ (the T4 runs it); the tcreg / wmma / v70 A/Bs stay until "
              "the port wires pick()"),
    dict(op="glm_prompt_attn", quant="", needs=(), exact_class="", backend="", portable=True,
         note="the F32 kernel - the portable path: sm_60 / sm_61 (Pascal, no tensor cores) and every "
              "part with neither WMMA nor tensor cores (RDNA2 takes the F32 kernel whatever is "
              "asked, glm_prefill.cu)"),
    dict(op="glm_prompt_experts", quant="", needs=("wmma_gfx12",), exact_class="", backend="hip",
         portable=False,
         note="the RDNA4 int8-WMMA fused MoE (moe_fused_rdna4.cu) - today's choice on gfx12 at GLM's "
              "geometry (E=4096, FF=2048; rdna4::available()); other compiled architectures retain "
              "MMQ until validated separately (moe_fused_rdna4.cu:705)"),
    dict(op="glm_prompt_experts", quant="", needs=("mma_f16",), exact_class="nv.c70", backend="cuda",
         portable=False,
         note="the Volta grouped-WMMA FP16-tensor-core prompt experts (iq_kernels.cu's PF_WMMA "
              "section) - today's probe is Volta-only (major==7 and minor==0, glm_prefill.cu's "
              "moe_wmma_on: Turing and newer run MMQ on the int8 tensor cores, where the FP16 tiles "
              "are not measured) and opt-in via SAGUARO_PF_WMMA (the default is MMQ), so the variant "
              "runs only on its exact class"),
    dict(op="glm_prompt_experts", quant="", needs=("dp4a",), exact_class="", backend="cuda",
         portable=False,
         note="the dp4a product path (iq_kernels.cu's dp4a dequant/GEMV products + glm_fast.cu's "
              "dp4a path) - MMQ's products on sm_61+ are dp4a-based; PF_WMMA replaces them on Volta "
              "only"),
    dict(op="glm_prompt_experts", quant="", needs=(), exact_class="", backend="", portable=True,
         note="the llama.cpp MMQ wrapper (moe_mmq.cu, CUDA+HIP) - today's base/default everywhere: "
              "the fallback on sm_60 (no dp4a: the vmad path), the base on HIP, and the base whenever "
              "PF_WMMA is off"),
)

# The ops the registry carries, in the table's order (the test pins every one answers a pick).
OPS = tuple(dict.fromkeys(v["op"] for v in KERNEL_VARIANTS))


# ---- classify / fallback, the header's inline functions mirrored in Python ----
#
# The same answers over the same data (the C++ header carries the compiled ones; the engine's
# kernel_registry_test pins the compiled side against today's selection, tools/test_kernel_registry.py
# this side).  A card no class names: classify returns "" and pick falls back to the portable
# kernel with one log line (PLAN item 3), never an abort.
#
# The class tree comes from --family's tuning file (the GLM merge's ops read tuning/glm.toml's -
# DESIGN-p7-glm-kernels §5 unit 1; the seven family trees are pinned identical to each other by
# tools/test_tuning_tomls.py, so the answer is the same under any family).

_FAMILY = "qfn"
_CLASSES_CACHE = None


def set_family(family: str) -> None:
    """Point the registry at a tuning family's class tree (--family; the trees are pinned
    identical, so this changes the cited provenance, not the answers)."""
    global _FAMILY, _CLASSES_CACHE
    _FAMILY = family
    _CLASSES_CACHE = None


def _classes() -> list:
    global _CLASSES_CACHE
    if _CLASSES_CACHE is None:
        _CLASSES_CACHE = TS.load(_FAMILY)["class"]
    return _CLASSES_CACHE


def classify_cc(major: int, minor: int) -> str:
    """The compute capability's class, "" when unknown (exact targets; the `a` variants are
    compile targets, so sm_90 does not name nv.c90a)."""
    return classify_cc_target(f"sm_{major}{minor}")


def classify_cc_target(target: str) -> str:
    """An exact cc target string ("sm_61", "sm_100a") -> the class that names it, "" when none
    does (the build-target lists classify back through this)."""
    for cls in _classes():
        if target in cc_targets(cls["match"]):
            return cls["id"]
    return ""


def classify_gfx(gcn: str) -> str:
    """The gcnArchName's class, "" when unknown: exact targets, then the one-digit families
    ("gfx103x" names the gfx103N parts)."""
    if not gcn:
        return ""
    base = gcn.split(":", 1)[0]
    for cls in _classes():
        for t in gfx_targets(cls["match"]):
            if t == base:
                return cls["id"]
            if (t.endswith("x") and len(base) == len(t) and base[:-1] == t[:-1]
                    and base[-1].isdigit()):
                return cls["id"]
    return ""


def _metal_token_whole(name: str, token: str) -> bool:
    """The token occurs in the chip name as a whole token - no letter or digit on either side -
    so a hypothetical future "M10"-generation part does not hit "M1" (the review's N2; the C++
    side matches the same way)."""
    start = 0
    while True:
        pos = name.find(token, start)
        if pos < 0:
            return False
        end = pos + len(token)
        if (pos == 0 or not name[pos - 1].isalnum()) and (end >= len(name)
                                                          or not name[end].isalnum()):
            return True
        start = end


def classify_metal(chip: str) -> str:
    """The Metal chip's class, "" when unknown (the chip generation in its name); the generation
    token matches whole (the review's N2)."""
    if not chip:
        return ""
    for cls in _classes():
        for token in metal_tokens(cls["id"], cls["match"]):
            if token and _metal_token_whole(chip, token):
                return cls["id"]
    return ""


def fallback_line(op: str, class_id: str) -> str:
    """The one log line a fallback names (PLAN item 3): single line, no abort.  A null or empty
    op reads "unknown" the way a null or empty class does (the C++ side guards both - the
    line never concatenates a null)."""
    cls = class_id if class_id else "unknown"
    o = op if op else "unknown"
    return (f"saguaro: {o}: class '{cls}' declares none of the capabilities the registered "
            f"variants need - the portable kernel runs (one line; nothing is aborted)")


# ---- the fat-binary target list (PLAN item 2) ----
#
# "Fat-binary targets: the build's CUDA/HIP target list comes from the registry's capability
# classes (sm_60..current, gfx11/12), so an untested card in a supported class gets the class's
# kernels" (D-005: "untested cards must work").  Per class, the targets the fat binary compiles
# the class's kernels for: every NVIDIA class contributes its compute capabilities (sm_60 .. the
# current one); AMD contributes the gfx11/12 parts the matrix-core kernels are compiled for today
# (gfx_arch.hpp's WMMA lists - the same parts the runtime gates match).  Outside the list: gfx906's
# wave64 compat build, CDNA, RDNA2 and the CPU/Metal backends (their builds name their own
# targets).  A target in the list classifies back to a class (the test pins the round trip): an
# untested card in a supported class is a target of its class, and pick never consults a list of
# tested cards - the class's kernels are in the binary because the class's targets are.

BUILD_TARGETS = {
    "amd.rdna3": ("gfx1100", "gfx1101", "gfx1102", "gfx1103"),   # gfx_arch.hpp's gfx11 WMMA list
    "amd.rdna35": ("gfx1150", "gfx1151"),                          #   (the Strix Halo parts)
    "amd.rdna4": ("gfx1200", "gfx1201"),                           # gfx_arch.hpp's gfx12 WMMA list
}


def build_targets(cls: dict) -> tuple:
    """(backend, targets) for a class, or () - the targets the class's kernels are built for."""
    cid = cls["id"]
    if cid in BUILD_TARGETS:
        return ("hip", BUILD_TARGETS[cid])
    if cid.startswith("nv."):
        cc = cc_targets(cls["match"])
        return ("cuda", cc) if cc else ()
    return ()


def fat_targets(backend: str) -> tuple:
    """The build's fat-binary target list for a backend - the union over the classes, in the
    class tree's order."""
    out = []
    for cls in _classes():
        bt = build_targets(cls)
        if bt and bt[0] == backend:
            out.extend(bt[1])
    return tuple(out)


def cap_bits(needs) -> int:
    bits = 0
    for cap in needs:
        if cap not in CAPS:
            raise ValueError(f"needs names {cap!r}, which is not one of CFG-5's {CAPS}")
        bits |= 1 << CAPS.index(cap)
    return bits


def _cstr(text: str) -> str:
    assert '"' not in text and "\\" not in text, text
    return f'"{text}"'


def render(classes: list) -> str:
    """include/saguaro/config/kernel_registry_generated.hpp."""
    out = []
    a = out.append
    a("// include/saguaro/config/kernel_registry_generated.hpp - the kernel registry (1.4 P6 item 3;")
    a("// ARCH 4.1; SPEC CFG-5; D-005).")
    a("//")
    a("// GENERATED - do not edit by hand:  python3 tools/gen_kernel_registry.py   (writes this file;")
    a("// --check verifies it).  The source data is tools/gen_kernel_registry.py: the CFG-5 class")
    a("// tree (the --family tuning file, read through tools/tuning_schema.py - the seven family")
    a("// trees are pinned identical to each other, so the answers are the same under any of them;")
    a("// the GLM merge's ops read tuning/glm.toml's, DESIGN-p7-glm-kernels 5 unit 1) and the")
    a("// kernel-variant table.  The engines do not read this header yet (wiring the launch paths")
    a("// is card work); the pick table is pinned by")
    a("// tools/test_kernel_registry.py and engines/qfn's kernel_registry_test, CPU only.")
    a("//")
    a("// Each kernel variant declares the capabilities it needs (the 12 of CFG-5, below); pick")
    a("// takes the best registered variant whose needs the device's OWN class declares - never an")
    a("// exact-cc match, never inherited (CFG-5) - and whose backend and exact class fit.  A card")
    a("// no class names (or a class declaring none of the needs) gets the op's portable variant")
    a("// with one log line, never an abort (PLAN item 3; today's behaviour for every part the")
    a("// class tree does not name: no row, no WMMA kernel).")
    a("#pragma once")
    a("")
    a("#include <cstdint>")
    a("#include <cstdio>")
    a("#include <cstring>")
    a("#include <mutex>")
    a("#include <set>")
    a("#include <string>")
    a("")
    a("namespace saguaro::config {")
    a("")
    a("// ---- the 12 CFG-5 capabilities as one bit set (tools/tuning_schema.py's CAPS order) ----")
    a("")
    for i, cap in enumerate(CAPS):
        name = "kCap" + "".join(w.capitalize() for w in cap.split("_"))
        a(f"constexpr std::uint32_t {name} = 1u << {i};   // {cap}")
    a("")
    a("// ---- the capability classes (the class tree; capabilities DECLARED, never inherited) ----")
    a("")
    a("struct KernelClass {")
    a("  const char* id;          // the CFG-5 class id (\"nv.c61\")")
    a("  const char* backend;     // the kernels' backend: cuda | hip | metal | cpu")
    a("  const char* match;       // the class tree's match string, verbatim (\"sm_61/62\", \"gfx103x\", \"M1\")")
    a("  std::uint32_t caps;      // the class's OWN declaration (CFG-5): every bit it declares true")
    a("  bool arch_specific;      // the CFG-5 `a` class: its arch-specific kernels run only here")
    a("  const char* const* cc;   // the compute capabilities the match names (\"sm_61\", \"sm_90a\")")
    a("  std::size_t ncc;")
    a("  const char* const* gfx;  // the gcnArchName targets / one-digit families (\"gfx1201\", \"gfx103x\")")
    a("  std::size_t ngfx;")
    a("  const char* const* metal;  // the chip generations (\"M1\", \"M4\")")
    a("  std::size_t nmetal;")
    a("};")
    a("")
    a("// The class's cc targets, per class (the match expanded; classify's exact-match list).")
    for cls in classes:
        backend = backend_of(cls["id"])
        cc = cc_targets(cls["match"])
        gfx = gfx_targets(cls["match"])
        metal = metal_tokens(cls["id"], cls["match"])
        # An empty list still names one slot (a zero-length array is not standard C++); the count
        # below says how many of the slots the match names.
        a(f"constexpr const char* kCls_{cls['id'].replace('.', '_')}_cc[] = "
          + ("{" + ", ".join(_cstr(t) for t in cc) + "};" if cc else "{nullptr};"))
        a(f"constexpr const char* kCls_{cls['id'].replace('.', '_')}_gfx[] = "
          + ("{" + ", ".join(_cstr(t) for t in gfx) + "};" if gfx else "{nullptr};"))
        a(f"constexpr const char* kCls_{cls['id'].replace('.', '_')}_metal[] = "
          + ("{" + ", ".join(_cstr(t) for t in metal) + "};" if metal else "{nullptr};"))
        caps_bits = cap_bits([c for c in CAPS if cls["capabilities"][c]])
        a("")
        a(f"constexpr KernelClass kCls_{cls['id'].replace('.', '_')} = {{")
        a(f"  {_cstr(cls['id'])}, {_cstr(backend)}, {_cstr(cls['match'])}, {caps_bits}u, "
          + ("true" if cls["arch_specific"] else "false") + ",")
        # The counts are literals, not sizeof: an empty list still names one {nullptr} slot.
        a(f"  kCls_{cls['id'].replace('.', '_')}_cc, {len(cc)},")
        a(f"  kCls_{cls['id'].replace('.', '_')}_gfx, {len(gfx)},")
        a(f"  kCls_{cls['id'].replace('.', '_')}_metal, {len(metal)},")
        a("};")
    a("")
    a("constexpr KernelClass kKernelClasses[] = {")
    for cls in classes:
        a(f"    kCls_{cls['id'].replace('.', '_')},   // {cls['match']}" if cls["match"]
          else f"    kCls_{cls['id'].replace('.', '_')},")
    a("};")
    a("")
    a("// ---- the kernel variants: each declares the capabilities it needs (CFG-5's 12) ----")
    a("")
    a("struct KernelVariant {")
    a("  const char* op;           // the kernel family's op the variant serves")
    a("  const char* quant;        // the quant type it serves (\"\" = any)")
    a("  std::uint32_t needs;      // the capabilities the variant needs (a subset of a class's OWN")
    a("                            //   declaration is what makes it pickable - ARCH 4.1)")
    a("  const char* exact_class;  // \"\" = any class declaring the needs; else the CFG-5 `a`-class")
    a("                            //   rule: the variant runs only on its exact class")
    a("  const char* backend;      // the backend it serves (\"\" = any)")
    a("  bool portable;            // the portable fallback: needs = 0, picked when nothing else fits")
    a("  const char* note;")
    a("};")
    a("")
    a("constexpr KernelVariant kKernelVariants[] = {")
    for v in KERNEL_VARIANTS:
        needs = cap_bits(v["needs"])
        kind = "portable" if v["portable"] else ("exact " + v["exact_class"] if v["exact_class"]
                                                 else ("needs " + "+".join(v["needs"]) if v["needs"] else "any class"))
        a(f"    {{{_cstr(v['op'])}, {_cstr(v['quant'])}, {needs}u, {_cstr(v['exact_class'])}, "
          f"{_cstr(v['backend'])}, {'true' if v['portable'] else 'false'},")
        a(f"     {_cstr(v['note'])}}},   // {kind}")
    a("};")
    a("")
    a("// ---- the fat-binary target list (PLAN item 2: \"the build's CUDA/HIP target list comes")
    a("// from the registry's capability classes (sm_60..current, gfx11/12), so an untested card in")
    a("// a supported class gets the class's kernels\"; D-005: \"untested cards must work\") ----")
    a("//")
    a("// Per class, the targets the fat binary compiles the class's kernels for: every NVIDIA")
    a("// class's compute capabilities (sm_60 .. the current one); AMD's gfx11/12 parts (the WMMA")
    a("// kernels' compile targets today, gfx_arch.hpp's lists).  Outside the list: gfx906's wave64")
    a("// compat build, CDNA, RDNA2 and the CPU/Metal backends.  Every target in the list")
    a("// classifies back to a class (the tests pin the round trip) - an untested card in a")
    a("// supported class is a target of its class, and pick never consults a list of tested cards.")
    a("")
    a("struct KernelBuildTargets {")
    a("  const char* cls;          // the class the targets are its kernels'")
    a("  const char* backend;      // cuda | hip")
    a("  const char* const* targets;")
    a("  std::size_t n;")
    a("};")
    a("")
    for cls in classes:
        bt = build_targets(cls)
        if not bt:
            continue
        backend, targets = bt
        arr = f"kClsBuild_{cls['id'].replace('.', '_')}"
        a(f"constexpr const char* {arr}[] = {{{', '.join(_cstr(t) for t in targets)}}};")
        a(f"constexpr KernelBuildTargets kBuild_{cls['id'].replace('.', '_')} = "
          + f"{{{_cstr(cls['id'])}, {_cstr(backend)}, {arr}, {len(targets)}}};")
    a("")
    a("constexpr KernelBuildTargets kKernelBuildTargets[] = {")
    for cls in classes:
        if build_targets(cls):
            a(f"    kBuild_{cls['id'].replace('.', '_')},")
    a("};")
    a("")
    cuda = fat_targets("cuda")
    hip = fat_targets("hip")
    a(f"constexpr const char* kKernelBuildTargetsCuda[] = {{{', '.join(_cstr(t) for t in cuda)}}};")
    a(f"constexpr const char* kKernelBuildTargetsHip[] = {{{', '.join(_cstr(t) for t in hip)}}};")
    a("")
    a("// Whether a target is in the build's fat-binary list (the class's kernels are compiled for")
    a("// it; an untested card of a supported class finds them here).")
    a("inline bool in_build_target(const char* const* targets, std::size_t n, const char* target) {")
    a("  for (std::size_t i = 0; i < n; ++i)")
    a("    if (std::strcmp(targets[i], target) == 0) return true;")
    a("  return false;")
    a("}")
    a("")
    a("// ---- classify: the card's capability class, \"\" when unknown ----")
    a("")
    a("inline const KernelClass* class_of(const char* id) {")
    a("  if (id == nullptr) return nullptr;")
    a("  for (const auto& c : kKernelClasses)")
    a("    if (std::strcmp(c.id, id) == 0) return &c;")
    a("  return nullptr;")
    a("}")
    a("")
    a("// A gcnArchName with the feature suffix out (\"gfx1201:sramecc-:xnack-\" -> \"gfx1201\"),")
    a("// gfx_arch.hpp's gfx_arch_is semantics.")
    a("inline std::string gcn_base(const char* gcn) {")
    a("  if (gcn == nullptr) return std::string();")
    a("  const char* colon = std::strchr(gcn, ':');")
    a("  return colon == nullptr ? std::string(gcn) : std::string(gcn, static_cast<std::size_t>(colon - gcn));")
    a("}")
    a("")
    a("// An exact cc target string (\"sm_61\", \"sm_100a\") -> the class that names it, \"\" when")
    a("// none does (the build-target lists classify back through this).")
    a("inline const char* classify_cc_target(const char* target) {")
    a("  if (target == nullptr) return \"\";")
    a("  for (const auto& c : kKernelClasses)")
    a("    for (std::size_t i = 0; i < c.ncc; ++i)")
    a("      if (std::strcmp(c.cc[i], target) == 0) return c.id;")
    a("  return \"\";")
    a("}")
    a("")
    a("// An exact cc (\"sm_61\"; the `a` variants are separate compile targets, so sm_90 does not")
    a("// match sm_90a - an `a` class's card is named by its build, not by its cc).")
    a("inline const char* classify_cc(int major, int minor) {")
    a("  char target[16];")
    a("  std::snprintf(target, sizeof(target), \"sm_%d%d\", major, minor);")
    a("  return classify_cc_target(target);")
    a("}")
    a("")
    a("// A gcnArchName: exact targets, then the one-digit families (\"gfx103x\" names the gfx103N")
    a("// parts; a name the families do not cover is unknown - the portable path + one line).")
    a("inline const char* classify_gfx(const char* gcn) {")
    a("  const std::string base = gcn_base(gcn);")
    a("  if (base.empty()) return \"\";")
    a("  for (const auto& c : kKernelClasses)")
    a("    for (std::size_t i = 0; i < c.ngfx; ++i) {")
    a("      const std::string t(c.gfx[i]);")
    a("      if (t == base) return c.id;")
    a("      if (t.size() > 0 && t[t.size() - 1] == 'x' && base.size() == t.size()")
    a("          && base[t.size() - 1] >= '0' && base[t.size() - 1] <= '9'")
    a("          && base.compare(0, t.size() - 1, t, 0, t.size() - 1) == 0) return c.id;")
    a("    }")
    a("  return \"\";")
    a("}")
    a("")
    a("// A Metal chip: the chip generation in its name (\"Apple M4 Pro\" -> M4 -> apple9).  The")
    a("// generation token matches whole - a letter or digit on either side is no match - so a")
    a("// hypothetical future \"M10\"-generation part does not hit \"M1\" (the review's N2;")
    a("// outside CFG-5's M1..M4 today).")
    a("inline bool metal_token_whole(const std::string& name, const char* token) {")
    a("  const auto alnum = [](char c) {")
    a("    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');")
    a("  };")
    a("  const std::size_t tlen = std::strlen(token);")
    a("  std::size_t pos = 0;")
    a("  while ((pos = name.find(token, pos)) != std::string::npos) {")
    a("    const bool left_ok = (pos == 0 || !alnum(name[pos - 1]));")
    a("    const bool right_ok = (pos + tlen >= name.size() || !alnum(name[pos + tlen]));")
    a("    if (left_ok && right_ok) return true;")
    a("    pos += tlen;")
    a("  }")
    a("  return false;")
    a("}")
    a("")
    a("inline const char* classify_metal(const char* chip) {")
    a("  if (chip == nullptr) return \"\";")
    a("  const std::string name(chip);")
    a("  for (const auto& c : kKernelClasses)")
    a("    for (std::size_t i = 0; i < c.nmetal; ++i)")
    a("      if (c.metal[i][0] != '\\0' && metal_token_whole(name, c.metal[i])) return c.id;")
    a("  return \"\";")
    a("}")
    a("")
    a("// ---- pick: the best registered variant for (op, quant) on the device's OWN class ----")
    a("")
    a("// ARCH 4.1: \"pick(op, quant, device) takes the best registered variant whose `needs` the")
    a("// device's OWN class declares and whose `targets` include the device's fat-binary target. It")
    a("// never picks from a list of tested cards.\"  Here: the class's caps carry every bit the")
    a("// variant needs, the variant's backend serves the class, and its exact class (when it names")
    a("// one) is the class itself.  Registration order is the tie-break.  No variant fits (an")
    a("// unknown class, or a class declaring none of the needs): the op's portable variant - one")
    a("// log line via fallback_line, never an abort (PLAN item 3).")
    a("inline const KernelVariant* pick(const char* op, const char* quant, const char* class_id) {")
    a("  const KernelClass* cls = class_of(class_id);")
    a("  const std::uint32_t caps = cls == nullptr ? 0u : cls->caps;")
    a("  for (const auto& v : kKernelVariants) {")
    a("    if (v.portable || std::strcmp(v.op, op) != 0) continue;")
    a("    if (v.quant[0] != '\\0' && (quant == nullptr || std::strcmp(v.quant, quant) != 0)) continue;")
    a("    if (v.needs & ~caps) continue;   // the class's OWN declaration, never inherited (CFG-5)")
    a("    if (v.backend[0] != '\\0' && (cls == nullptr || std::strcmp(v.backend, cls->backend) != 0)) continue;")
    a("    if (v.exact_class[0] != '\\0' && (cls == nullptr || std::strcmp(v.exact_class, cls->id) != 0)) continue;")
    a("    return &v;")
    a("  }")
    a("  for (const auto& v : kKernelVariants)")
    a("    if (!std::strcmp(v.op, op) && v.portable")
    a("        && (v.backend[0] == '\\0' || (cls != nullptr && std::strcmp(v.backend, cls->backend) == 0)))")
    a("      return &v;")
    a("  return nullptr;   // never for the ops the registry carries: every op has a portable variant")
    a("}")
    a("")
    a("// The one log line a fallback names (PLAN item 3): single line, no abort.  log_fallback_once")
    a("// below prints it, once per (op, class) pair; the engine's wiring is card work.  A null or")
    a("// empty op or class reads \"unknown\": the line never concatenates a null.")
    a("inline std::string fallback_line(const char* op, const char* class_id) {")
    a("  const char* cls = (class_id == nullptr || class_id[0] == '\\0') ? \"unknown\" : class_id;")
    a("  const char* o = (op == nullptr || op[0] == '\\0') ? \"unknown\" : op;")
    a("  return std::string(\"saguaro: \") + o + \": class '\" + cls")
    a("       + \"' declares none of the capabilities the registered variants need - the portable \"")
    a("       + \"kernel runs (one line; nothing is aborted)\";")
    a("}")
    a("")
    a("// PLAN item 3: \"Unknown capability = the portable kernel + one log line, never an abort.\"")
    a("// The line, on stderr, once per (op, class) pair - a card that falls back on every step of")
    a("// every request says so once, not per request (CFG-5's \"says so once\").  Returns whether")
    a("// this call printed it.  Never aborts: the portable kernel runs either way.")
    a("inline bool log_fallback_once(const char* op, const char* class_id) {")
    a("  static std::mutex m;")
    a("  static std::set<std::string> said;")
    a("  const std::string key = std::string(op == nullptr ? \"\" : op) + \"\\n\"")
    a("                        + (class_id == nullptr ? \"\" : class_id);")
    a("  std::lock_guard<std::mutex> g(m);")
    a("  if (!said.insert(key).second) return false;")
    a("  std::fprintf(stderr, \"%s\\n\", fallback_line(op, class_id).c_str());")
    a("  return true;")
    a("}")
    a("")
    a("}  // namespace saguaro::config")
    return "\n".join(out) + "\n"


def render_cmake() -> str:
    """cmake/kernel_targets_generated.cmake: the build's fat-binary target list as CMake variables
    (the seam a fat-binary build names; the default arch list stays the user's)."""
    cuda = fat_targets("cuda")
    hip = fat_targets("hip")
    out = []
    a = out.append
    a("# cmake/kernel_targets_generated.cmake - the build's fat-binary target list (1.4 P6 item 3;")
    a("# ARCH 4.1; SPEC CFG-5; D-005: \"untested cards must work\").")
    a("#")
    a("# GENERATED - do not edit by hand:  python3 tools/gen_kernel_registry.py   (writes this file;")
    a("# --check verifies it).  The list comes from the registry's capability classes: every")
    a("# NVIDIA class's compute capabilities (sm_60..current) and the gfx11/12 parts the")
    a("# matrix-core kernels are compiled for today (gfx_arch.hpp's WMMA lists), so an untested")
    a("# card in a supported class gets the class's kernels.  The variables are available to a")
    a("# fat-binary build to name; the default arch list stays the user's (switching it is a build")
    a("# change for every host - the report lists it as the build's follow-up).  Outside the list:")
    a("# gfx906's wave64 compat build, CDNA, RDNA2 and the CPU/Metal backends.")
    a("#")
    a(f"set(SAGUARO_KERNEL_FAT_TARGETS_CUDA \"{';'.join(cuda)}\")")
    a(f"set(SAGUARO_KERNEL_FAT_TARGETS_HIP \"{';'.join(hip)}\")")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="exit 1 while either generated file is not what this file gives")
    ap.add_argument("--family", default="qfn", choices=TS.FAMILIES,
                    help="the tuning family whose CFG-5 class tree feeds the registry (the seven "
                         "trees are pinned identical to each other; the GLM merge's ops read "
                         "tuning/glm.toml's - DESIGN-p7-glm-kernels §5 unit 1)")
    a = ap.parse_args(argv)
    set_family(a.family)
    try:
        data = TS.load(a.family)
    except TS.TuningError as exc:
        print(f"gen_kernel_registry: {exc}", file=sys.stderr)
        return 2
    text = render(data["class"])
    text_cmake = render_cmake()
    if a.check:
        rc = 0
        for out, want in ((OUT, text), (OUT_CMAKE, text_cmake)):
            now = out.read_text(encoding="utf-8") if out.is_file() else None
            if now != want:
                print(f"{out.relative_to(ROOT)} is not what the generator gives - run: "
                      "python3 tools/gen_kernel_registry.py", file=sys.stderr)
                rc = 1
        return rc
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT_CMAKE.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    OUT_CMAKE.write_text(text_cmake, encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)}: {len(data['class'])} classes, {len(KERNEL_VARIANTS)} variants "
          f"({len(OPS)} ops) written")
    print(f"{OUT_CMAKE.relative_to(ROOT)}: {len(fat_targets('cuda'))} CUDA + "
          f"{len(fat_targets('hip'))} HIP fat-binary targets written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())