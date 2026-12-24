"""families/nemochonk.py - NemoChonk (the "nemochonk" family): its descriptor.

Mistral 5's mixture-of-experts family in two geometries - Nano (NemoChonk-Nano-95B-A7B: 95.2B total / 6.7B
active) and Flash (NemoChonk-Flash-422B-A24B: 422B total / 24B active) - one family, served by Saguaro's model
host (saguaro-model: the family's Model, models/nemochonk, registered in it - app/model_host/main.cpp) over
serve/model_host.py's driver.  The 12-22 quant menu (PLAN-nc-gl-quant-menu.md): Nano carries the offer (the
catalog's first screen + \"more published files\") and Flash is not offered yet - no REPORT shows Flash ran on
our engine; its files stay pinned in the catalog so it returns as published.  The catalog is
tools/nemochonk/models.json (the published files pinned by Hugging Face revision and sha256, the per-host
offer, the licence); tools/nemochonk/setup.py reads it and gates it - Saguaro makes no quant of its own (Q2/Q11),
nothing here is re-quantized, and the community files (Xylolabs', magnitudedev's, unsloth's other quants) are
importable as published (--import-model matches them by size and sha256).  No mmproj downloads: the model host
serves no pictures in this release, text only.  The fit is the host's `--plan --json`
over the family's placement (ENGINE below); the catalog's host figures are the plan's pre-engine ones
(ref/PLAN-nemochonk.md section 6), and the per-host default packs stay TODO markers until the G3 rows exist.
The licence: the Mistral 5 Ecosystem Open-Weight License (a modified MIT) - LICENSE.mistral5 installs next to
the model and the download notice carries condition 2's MaaS / >$1B clause.

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import json
from pathlib import Path

FAMILY = "nemochonk"
NAME = "NemoChonk"                        # the --model id (the family: the two geometries are asked, Q10 revised)
SHOWN = "NemoChonk"                       # the model question's row
IDS = ("NemoChonk", "NemoChonk-Nano-95B-A7B", "NemoChonk-Flash-422B-A24B")

ENGINE = {"target": "saguaro-model", "exe": "saguaro-model", "planner": True}
# (the model host serves the family - "engine": "model-host" in its config, serve/model_host.py; the fit is the
#  host's --plan over the family's placement, the catalog's hosts the plan's pre-engine figures)

QUANTS = {"manifest": None,
          "catalog": "tools/nemochonk/models.json",   # the two geometries' packs and the per-host offer
          "shown": None,
          "keys": None,                  # (the 12-22 menu's packs: mxfp4 / q2_k / ud_q2_k_xl / ud_q3_k_xl /
                                         #  ud_q8_k_xl on Nano - the first screen q2_k + mxfp4, the rest under
                                         #  \"more published files\"; ud_iq2_xxs held (its IQ4_XS tensors are
                                         #  dense; the card build's dense path does not read them yet -
                                         #  nc-gl-quant-types merged 12-23, the GPU dispatcher wiring is the
                                         #  manager's open decision), ud_iq3_xxs importable as published since
                                         #  12-23 (PLAN-int-14w.md: its Q3_K tensors are expert tensors the MoE
                                         #  path reads on the card); Flash unoffered, its packs on record - the
                                         #  catalog's, every file pinned; the per-host defaults are TODO
                                         #  markers until the G3 rows exist)
          "default": None}

VISION = {"note": "not in this release: the model host serves no pictures (PLAN-nc-gl-quant-menu.md 12-22), so "
                  "no mmproj is downloaded and the family is text only; the Pixtral tower's mmproj GGUF stays "
                  "published and pinned for when the host serves pictures"}

DRAFTER = {"mtp": "the model's own MTP head (1 layer, depth 3), the pack's own mtp file (the host finds it as "
                  "mtp-<the pack's name> beside the pack, or the config names it); every draft is verified"}

CONTEXTS = [32768, 65536, 131072, 262144, 524288, 1048576]   # up to the trained 1,048,576, native (no RoPE, no
                                                              #  scaling switch; the K/V is int8 at every context)
DEFAULT_CONTEXT = 262144                  # (the documented per-host default - the Tesla P40's 256K on the small
                                          #  file; the host's --plan --json is the fit authority once it answers
                                          #  for the family)

PARALLEL = {"supported": True, "max": None,
            "why": None}                  # (no fixed count of its own: the engine decodes the conversations
                                          #  together in one batch, as many as the cards' memory backs)

BACKENDS = ("cuda", "hip")                # (the Mac's Metal kernels are planned inside metal-unify - not in this
                                          #  tree: the model question marks the Mac off until they are)
MIN_CC = 61                               # (NVIDIA from Pascal 6.1 on, docs/models/nemochonk.md)


# ------------------------------------------------------------------------------------------------ the catalog
CATALOG = Path(__file__).resolve().parents[1] / "tools" / "nemochonk" / "models.json"


def catalog() -> dict:
    """The family's catalog (tools/nemochonk/models.json): the two geometries, their packs, the per-host offer."""
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def models() -> dict:
    """{model: section} - the two geometries (nano / flash), both offered, the user picks (Q10 revised)."""
    return {k: v for k, v in catalog()["models"].items() if not k.startswith("_")}


def context_max(model: str = "nano") -> int:
    """A geometry's trained reach (the catalog's context_max; both are 1,048,576)."""
    return int(models()[model]["context_max"])
