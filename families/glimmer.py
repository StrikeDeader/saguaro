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

BACKENDS = ("cuda", "hip")                # (the Mac's Metal kernels are planned inside metal-unify - not in this
                                          #  tree: the model question marks the Mac off until they are)
MIN_CC = 61                               # (NVIDIA from Pascal 6.1 on - the Tesla P40 on the engine's FP32 / DP4A
                                          #  kernels, docs/models/glimmer.md)


# ------------------------------------------------------------------------------------------------ the catalog
CATALOG = Path(__file__).resolve().parents[1] / "tools" / "glimmer" / "models.json"


def catalog() -> dict:
    """The family's catalog (tools/glimmer/models.json): the published files, the per-host offer, the pins."""
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def context_max() -> int:
    """The model's trained reach (the catalog's / the setup module's CONTEXT_MAX)."""
    return 1048576
