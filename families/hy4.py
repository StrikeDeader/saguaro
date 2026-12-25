"""families/hy4.py - Hy4-Flash (the "hy4" family): its descriptor.

Tencent's 512-expert MoE with an n-gram table on its own engine (saguaro-hy4, build target "maya-hy4"; the CMake
target keeps its old name "maya-hy4"), in GGUF quants pinned in tools/hy4/download.json - made
for four cards (the layout measured on 4x Tesla T4), fewer NVIDIA cards run it with most experts on the CPU.  One
conversation at a time (--parallel is not a setup flag for it) and no drafter is packed (no gain measured on T4s).
No --plan: a P7 job.
"""
from __future__ import annotations

import re

FAMILY = "hy4"
NAME = "Hy4-Flash"                         # the --model id (the installer record's model; maya_quants.MODEL)
SHOWN = "Hy4-Flash"                        # the model question's row (maya_quants.SHOWN["hy4"])
IDS = ("Hy4-Flash",)

ENGINE = {"target": "maya-hy4", "exe": "saguaro-hy4", "planner": False}

QUANTS = {"manifest": "tools/hy4/download.json",
          "catalog": None,
          "shown": None,                   # (maya_quants.QUANTS' hy4 rows: "maya-s" -> Hy4-Flash-Maya-S ...)
          "keys": ("maya-xs", "maya-s", "maya-m", "maya-l"),
          "default": "maya-s"}             # the size measured on 4x T4

VISION = None

DRAFTER = None                             # (no drafter is packed: no gain measured on T4s)

CONTEXTS = [8192, 32768, 65536, 131072, 262144, 524288, 1048576]   # 1M: the model's own trained context - the
                                                                       #  GGUF's context_length; G4 offers it, the
                                                                       #  elastic K/V of G3 keeps it free until a
                                                                       #  conversation writes
DEFAULT_CONTEXT = None                     # (the layout's measured context - the fit planner's, until the engine plans)

PARALLEL = {"supported": False, "max": None, "why": None}

BACKENDS = ("cuda", "hip")
MIN_CC = 70                                # the engine's kernels: V100 on (sm_75 is what the measured layout runs)

# ------------------------------------------------------------------------------------------------ the layout
# (the family's fit rules, moved here from tools/hy4_fit.py verbatim - PLAN-p11-family-descriptors item 2:
#  the fit models dissolve into the descriptors; the setup and the Models page read them from here.  The
#  engine's own `--plan --json` is this family's planner once it has one - P7; until then the layout below
#  is the fit, and the setup's fit check (saguaro.py setup_plan_check) asks a planner where there is one.)
AMD_ARCH = "gfx"                                    # AMD cards (the HIP backend's): arch "gfx1201", not a CC number


def is_amd(card: dict) -> bool:
    """This card entry is an AMD GPU (setup's amd_gpus: its arch is a gfx name, not an sm_ number)."""
    return str(card.get("arch") or "").startswith(AMD_ARCH)


T4_GROUP = 4
T4_ARGS = ["--tp", "4", "--chunk", "2048", "--reserve-gb", "0.5"]
T4_ENV = {"SAGUARO_HY4_HOT": "1", "SAGUARO_HY4_VISION_F16": "1"}
T4_CONTEXT = 131072
PLAIN_CONTEXT = 32768                               # (the largest context each size's plan lists)
                                                                   #  context_length; G4 offers it, the elastic K/V
                                                                   #  of G3 keeps it free until a conversation writes)
# the elastic start step (src/hy4/hy4_elastic.hpp's host step, SAGUARO_HY4_KV_HOST_STEP): the positions whose rows and
# indexer pools a start charges; deeper contexts cost what a conversation writes, step by step (G3/G4)
START_STEP = 32768
MARGIN_GIB = 0.5
# (decode tok/s, read tok/s): Maya-S on 4x Tesla T4, GPU clocks locked (bench/hy4/RESULTS.md)
MEASURED = {"maya-s": (32, 590)}


def need_gib(plan: dict, ctx: int) -> float:
    """GiB of VRAM a size takes for all that is not a routed expert at this context: the plan's figure of the nearest
    context listed at or below it, plus the cache's growth from there up to the elastic start step (16.6 KB a
    position).  Past the step the context is elastic - a 1M ceiling loads with the same memory as a 32K one (G4)."""
    table = {int(k): float(v) for k, v in (plan.get("need_gib") or {}).items()}
    if not table:
        return 0.0
    below = [c for c in table if c <= ctx]
    base = max(below) if below else min(table)
    return table[base] + max(0, min(ctx, START_STEP) - base) * 16640 / 2**30


def equal_group(cards: list, n: int = T4_GROUP) -> list:
    """n cards of one kind (the same name and VRAM) among these, or []."""
    kinds: dict = {}
    for g in cards:
        kinds.setdefault((g.get("name"), round(float(g.get("vram_gb") or 0))), []).append(g)
    best = max(kinds.values(), key=len, default=[])
    return best[:n] if len(best) >= n else []


def layout(cards: list, plan: dict, quant: str = "maya-s") -> dict:
    """{"gpus", "args": saguaro-hy4's flags beside --pack and --max-context, "env", "context", "measured", "fits":
    the non-expert parts fit in these cards' VRAM, "need_gib", "said"} for the cards chosen ({"arch", "vram_gb",
    "name"})."""
    cards = [g for g in cards if is_amd(g) or int(g.get("arch") or 0) >= MIN_CC]
    vram = sum(float(g.get("vram_gb") or 0) for g in cards)
    group = equal_group(cards) if len(cards) == T4_GROUP else []
    # (the measured layout is the Tesla T4s': NVIDIA only - four equal AMD cards take the engine's own choices below,
    #  with its own per-card vision switch, until Hy4-Flash has run on a card.  Four equal sm_75 cards of 14 GB and
    #  more (a 24 GB Tesla T40) take the four-card layout and the T4's context too, but "measured" stays the T4s'
    #  own (PLAN-t40-support-141 item 2).  Other generations: the four-card layout at any size the kernels run -
    #  the old rule's under-22-GB upper bound gave a 4x Tesla V100's 16 GB 131K and a 4x RTX 3090's 24 GB 32K,
    #  and a card with more memory must never get a worse layout or context (PLAN-t40-support-141 item 7).)
    four = t4s = False
    if group and not is_amd(group[0]):
        v = float(group[0].get("vram_gb") or 0)
        sm75 = int(group[0].get("arch") or 0) == 75
        four = v >= 14 if sm75 else True
        t4s = bool(re.search(r"\bT4\b", str(group[0].get("name") or "")))
    if four:
        ctx, args, env = T4_CONTEXT, list(T4_ARGS), dict(T4_ENV)
        said = "four equal cards: tensor parallel over them, the experts placed by the learned scores, a 131K context"
    else:
        ctx, args, env = PLAIN_CONTEXT, [], {}
        said = "the engine's own split of these cards (--tp auto, --chunk auto), a 32K context"
    need = need_gib(plan, ctx)
    return {"gpus": cards, "args": args, "env": env, "context": ctx, "measured": four and t4s and quant in MEASURED,
            "fits": bool(cards) and vram - MARGIN_GIB * len(cards) >= need, "need_gib": need, "said": said}


def speeds(lay: dict, quant: str) -> str:
    """What the layout measured on Tesla T4s, as one phrase ("" where it was not measured)."""
    if not lay.get("measured") or quant not in MEASURED:
        return ""
    dec, read = MEASURED[quant]
    return f"about {dec} tok/s writing, {read} tok/s reading a prompt (measured on 4x Tesla T4, GPU clocks locked)"


def recommended(sizes: dict, vram_gb: float, ram_gb: float, default: str = "maya-s") -> str | None:
    """The size the setup recommends: the largest whose files' VRAM + RAM ("memory_gb") this PC has - but never past
    Maya-S on cards that were only measured with it; None when none fits.  sizes: {key: memory_gb}, smallest first."""
    fits = [k for k, gb in sizes.items() if gb and gb <= vram_gb + ram_gb]
    if not fits:
        return None
    return default if default in fits else fits[-1]
