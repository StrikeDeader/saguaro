"""families/minimax.py - MiniMax-M3.1-Flash (the "minimax" family): its descriptor.

Its own engine (saguaro-mm3, build target "maya-mm3") reads Mia-AiLab's EXL3 quant at 3.5 bits (EAQ v1) in place
from its safetensors (tools/mm3/download.json pins every file) or GGUF quants
(tools/mm3/download_gguf.json), the routed experts the GPUs do not hold computed on the CPU from RAM.  The GGUFs'
pictures and DSpark drafting come from the EXL3 repo's companion files (MM3_COMPANIONS).  No --plan: a P7 job.
Its compute-capability floor gates dynamically (saguaro.py mm3_min_cc: SAGUARO_MM3_MIN_CC takes a V100 for
testing), so the bl26 table does not carry it.
"""
from __future__ import annotations

FAMILY = "minimax"
NAME = "MiniMax-M3.1-Flash"                # the --model id (the installer record's model)
SHOWN = "MiniMax-M3.1-Flash"               # the model question's row and the refusal lines' name for it
IDS = ("MiniMax-M3.1-Flash",)

ENGINE = {"target": "maya-mm3", "exe": "saguaro-mm3", "planner": False}

QUANTS = {"manifest": "tools/mm3/download.json",
          "gguf_manifest": "tools/mm3/download_gguf.json",
          "shown": {"exl3": "EXL3 3.5 bits", "gguf-xs": "MiniMax-M3.1-Flash-Maya-XS",
                    "gguf-s": "MiniMax-M3.1-Flash-Maya-S"},
          "default": "exl3"}

VISION = {"companions": "MiniMax-M3.1-Flash-companions",
          "files": ("config.json", "preprocessor_config.json", "model-vision-00001-of-00001.safetensors"),
          "note": "the EXL3 repo's vision tower and DSpark draft, the same for any quant"}

DRAFTER = {"dspark": "MiniMax's DSpark draft (the companions folder above)"}

CONTEXTS = [32768, 65536, 131072, 262144, 524288, 1048576]   # the model's own reach is 1M positions
DEFAULT_CONTEXT = 65536                    # the smallest the setup recommends with the memory for it

PARALLEL = {"supported": True, "max": 8,
            "why": "MiniMax-M3.1-Flash's engine clamps --parallel to 8"}

BACKENDS = ("cuda", "hip")
MIN_CC = None                              # (gates dynamically: mm3_min_cc, SAGUARO_MM3_MIN_CC; the static floor
                                           #  is 70 - saguaro.py MM3_MIN_CC - the GGUFs' 70 with it)