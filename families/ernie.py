"""families/ernie.py - ERNIE-5.5-Flash-Preview (the "ernie" family): its descriptor.

Baidu's ~300B model on DeepSeek's engine (saguaro-ds4; upstream PR #1360, docs/ERNIE55.md): a deepseek-family
config of a model of its own (maya_quants.ERNIE: its card and files are not DeepSeek's, saguaro-ds4 and its K/V
machinery are), in peasantsmith's Maya GGUF quants packed by tools/ds4/pack_ernie55.py - the manifest lists the
shards with their sizes and sha256 once they are pinned (tools/ds4/download_ernie55.json); until then
--model-dir takes a folder of them already on this PC.  Its own think blocks and tool calls; no --plan: a P7 job.
"""
from __future__ import annotations

FAMILY = "ernie"
NAME = "ERNIE-5.5-Flash"                   # the --model id (the installer record's model; maya_quants.ERNIE)
SHOWN = "ERNIE-5.5-Flash"                  # the model question's row (maya_quants.ERNIE)
IDS = ("ERNIE-5.5-Flash",)

ENGINE = {"target": "maya-ds4", "exe": "saguaro-ds4", "planner": False}   # DeepSeek's engine (its configs read
                                                                          #  "deepseek"; the setup's family is its own)

QUANTS = {"manifest": "tools/ds4/download_ernie55.json",
          "catalog": None,
          "shown": {"ernie-xs": "Maya-XS", "ernie-s": "Maya-S", "ernie-m": "Maya-M"},   # maya_quants.ERNIE_QUANTS
          "default": None}                # (--ds4-quant ernie: the one this PC's memory holds, else the set-up one)

VISION = None

DRAFTER = None

CONTEXTS = [32768, 65536, 131072, 262144, 524288, 1048576]   # the elastic caches' reach past the trained one
DEFAULT_CONTEXT = 32768

PARALLEL = {"supported": False, "max": None, "why": None}

BACKENDS = ("cuda", "hip")
MIN_CC = 61                                # (DeepSeek's engine's floor: the same FP32 / DP4A kernels)