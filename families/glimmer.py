"""families/glimmer.py - Muse Glimmer 1.5 30B (the "glimmer" family): its descriptor.

Meta's dense 27.8B text model with a 1.8B vision tower (meta-models/Muse-Glimmer-1.5-30B), served by Saguaro's
model host (saguaro-model: the family's Model, models/glimmer, registered in it - app/model_host/main.cpp) over
serve/model_host.py's driver.  The catalog is tools/glimmer/models.json (the published files pinned by Hugging
Face revision and sha256, the per-host offer, the licence); tools/glimmer/setup.py reads it and gates it - the
default pack (Meta's INT4 Q4_K + its DFlash-2 drafter + the mmproj) on every host, ggml-org's Q8_0 on mangonel
only as the high-accuracy option (Q5), --import-model matching the community files by size and sha256.  The fit
is the host's `--plan --json` over the family's placement (ENGINE below); the catalog's host figures are the
plan's pre-engine ones (ref/PLAN-glimmer.md sections 3/6).  An extra model (Q17): never any host's, agent's or
Hermes default.  No --plan until the host's answers for it (GL1.1) ship: until then the setup's fit check
(saguaro.py setup_plan_check) asks the engine where there is one, and the catalog's figures say the rest.

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import json
from pathlib import Path

FAMILY = "glimmer"
NAME = "Muse-Glimmer-1.5-30B"              # the --model id (the installer record's model; the config's model_name)
SHOWN = "Muse Glimmer 1.5 30B"             # the model question's row (the spaced name)
IDS = ("Muse-Glimmer-1.5-30B",)

ENGINE = {"target": "saguaro-model", "exe": "saguaro-model", "planner": True}
# (the model host serves the family - "engine": "model-host" in its config, serve/model_host.py; the fit is the
#  host's --plan over the family's placement, the catalog's hosts the plan's pre-engine figures)

QUANTS = {"manifest": None,
          "catalog": "tools/glimmer/models.json",   # the published files and the per-host offer (tools/glimmer/setup.py)
          "shown": None,
          "keys": None,                  # (one default pack on every host - Q5; the Q8_0 pack is mangonel's extra)
          "default": None}

VISION = {"note": "not in this release: the model host serves no pictures (serve/model_host.py refuses them; "
                  "PLAN-nc-gl-quant-menu.md 12-22), so the 1.8B vision tower's mmproj is not downloaded and the "
                  "family is text only - pictures (and the tower's video) come later; the mmproj GGUFs stay "
                  "published and pinned in the catalog's held_types for when the host serves pictures"}

DRAFTER = {"dflash2": "the DFlash-2 drafter (Q4_K), the pack's second file (the host's --mtp / mtp_pack); "
                      "--drafting off / on"}

CONTEXTS = [32768, 65536, 131072, 262144, 524288, 1048576]   # up to the trained 1,048,576 (CONTEXT_MAX)
DEFAULT_CONTEXT = 262144                  # (the documented per-host default - the Tesla P40's 256K; the host's
                                          #  --plan --json is the fit authority once it answers for the family)

PARALLEL = {"supported": True, "max": None,
            "why": None}                  # (no fixed count of its own: the cards' memory backs as many as it can -
                                          #  the catalog's hosts say 4 / 18 / 34 at 1M / 256K / 128K on four T4s)

BACKENDS = ("cuda", "hip", "metal")       # (the Mac's Metal kernels: models/glimmer's MAYA_KERNELS_METAL build,
                                           #  the model host in build-metal - saguaro.py set_up_glimmer)
MIN_CC = 61                               # (NVIDIA from Pascal 6.1 on - the Tesla P40 on the engine's FP32 / DP4A
                                           #  kernels, docs/models/glimmer.md)


# ------------------------------------------------------------------------------------------------ on a Mac (Metal)
# Measured on an M2 Max with 32 GB (INT4 Q4_K + the DFlash-2 drafter, the default 256K context): 17.4 GB of
# the GPU's 17.8 GB of working set used (decimal GB - what macOS's footprint reports), code 44 and prose 19
# tokens/s on 500-660-token prompts (54 on one short code answer), prompts read at 109-112 tokens/s.  The need
# below is computed in GiB, from the plan's own figures (tools/glimmer/setup.py's section-3 constants - the
# single source, no second table here): the resident
# weights + embedding + drafter (unified memory) + the global K/V a filled context holds + a ring per
# conversation - at the measured 256K it is 17.5 GiB.  The contexts offered are those the measurement covers,
# up to 256K, and those whose filled K/V fits the GPU's working set.  A Mac whose GPU gets less than the need
# is warned and asked, never refused (the setup's warning-and-confirm, as for a pack bigger than the PC's
# memory).
METAL_MEASURED_USED_GB = 17.4             # (the peak measured on the M2 Max 32 GB, at 256K - decimal GB)
METAL_MEASURED_WORKING_SET_GB = 17.8      # (the working set the measurement was taken at - decimal GB)
METAL_MAX_CONTEXT = 262144                # (the measured context: the setup offers no larger one on a Mac)
METAL_DEFAULT_PARALLEL = 1                # (one conversation at a time: each holds its own ring + K/V in unified memory)


def _pack_sizes_gb(pack: str) -> tuple:
    """A pack's (main file, drafter) sizes in GB (1e9), from the catalog (tools/glimmer/setup.py's main_gb /
    drafter_gb, read here directly so the descriptor stays importable on its own)."""
    files = catalog()["packs"][pack]["files"]
    main = sum(e["size"] for e in files if e["role"] == "model" and e.get("size")) / 1e9
    drafter = sum(e["size"] for e in files if e["role"] == "drafter" and e.get("size")) / 1e9
    return main, drafter


def _plan_gibs() -> tuple:
    """The plan's own figures (tools/glimmer/setup.py's section-3 constants - the single source, the family keeps
    no second table of them), read at call time so the descriptor stays importable on its own: the resident
    weights, the embedding, the drafter (GiB), the K/V a filled context holds per 1M tokens (GiB), the ring a
    conversation holds (MiB)."""
    from tools.glimmer import setup as GL
    return GL.WEIGHTS_GIB, GL.EMBED_GIB, GL.DRAFTER_GIB, GL.KV_GIB_PER_M, GL.LOCAL_RING_MB


def metal_need_gib(ctx: int, parallel: int = METAL_DEFAULT_PARALLEL, pack: str | None = None) -> float:
    """What a pack + drafter holds in the GPU's working set with a context filled (GiB).  Without `pack` the
    measured INT4 Q4_K figures; with one, the weights and drafter terms scale by the pack's catalog sizes
    against INT4 Q4_K's, the K/V and ring terms unchanged.  The figures are the plan's own
    (tools/glimmer/setup.py's, the single source); GiB, as the Mac's working set is."""
    weights, embed, drafter, kv_gib_per_m, ring_mb = _plan_gibs()
    kv, rings = ctx * kv_gib_per_m / 1_000_000, parallel * ring_mb / 1024
    if pack is None:
        return weights + embed + drafter + kv + rings
    main, drafter_pack = _pack_sizes_gb(pack)
    base_main, base_drafter = _pack_sizes_gb("int4_q4_k")
    if not base_main or not base_drafter:
        return weights + embed + drafter + kv + rings
    return (weights * main / base_main + embed + drafter * drafter_pack / base_drafter + kv + rings)


def metal_fit(ws_gib: float, ctx: int, parallel: int = METAL_DEFAULT_PARALLEL,
              pack: str | None = None) -> dict:
    """{"runs", "why"}: whether `pack` (the default INT4 Q4_K when not given) at `ctx` fits a Mac whose GPU
    gets ws_gib of its memory (GiB - the plan's figures and the working set, kept apart from the measured
    footprint's decimal GB)."""
    need = metal_need_gib(ctx, parallel, pack)
    name = "INT4 Q4_K" if pack is None else pack
    if need > ws_gib:
        return {"runs": False, "why": f"{name} at {ctx} tokens needs about {need:.1f} GiB of Metal's working set; "
                                       f"this Mac's GPU gets about {ws_gib:.0f} GiB"}
    return {"runs": True, "why": f"{need:.1f} of about {ws_gib:.0f} GiB of Metal's working set at {ctx} tokens"}


def metal_contexts(ws_gib: float, parallel: int = METAL_DEFAULT_PARALLEL,
                   pack: str | None = None) -> list:
    """The contexts offered on a Mac: up to the measured one (256K), those whose filled K/V fits the GPU's
    working set for `pack` (the smallest always offered - a smaller Mac is warned and asked, never refused)."""
    fits = [c for c in CONTEXTS if c <= METAL_MAX_CONTEXT and metal_fit(ws_gib, c, parallel, pack)["runs"]]
    return fits or [CONTEXTS[0]]


def metal_context(ws_gib: float, parallel: int = METAL_DEFAULT_PARALLEL,
                  pack: str | None = None) -> int:
    """The context the setup recommends on a Mac: the largest offered."""
    return max(metal_contexts(ws_gib, parallel, pack))


# ------------------------------------------------------------------------------------------------ the catalog
CATALOG = Path(__file__).resolve().parents[1] / "tools" / "glimmer" / "models.json"


def catalog() -> dict:
    """The family's catalog (tools/glimmer/models.json): the published files, the per-host offer, the pins."""
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def context_max() -> int:
    """The model's trained reach (the catalog's / the setup module's CONTEXT_MAX)."""
    return 1048576
