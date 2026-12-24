"""families/deepseek.py - DeepSeek-V4.1-Flash (the "deepseek" family): its descriptor.

Two checkpoints on one engine (saguaro-ds4, build target "maya-ds4"): DeepSeek-V4.1-Flash-1017 and its 2026-12
successor DeepSeek-V4.1-Flash-1214 (one quant, UD-IQ2_XXS, its own chat template and DSpark drafter).  The files
of every quant are pinned in tools/ds4/download.json (LibertAIDAI's EXL3) and tools/ds4/download_gguf.json
(unsloth's GGUFs, orcarouter's abliterated ones, the published quants); the GGUFs' vision tower and DSpark drafter come
from DeepSeek's own checkpoint (download_gguf.json's "drafter" and "vision" sections).  No --plan: a P7 job.
"""
from __future__ import annotations

FAMILY = "deepseek"
NAME = "DeepSeek-V4.1-Flash-1017"           # the --model id (the installer record's model)
SHOWN = "DeepSeek-V4.1-Flash-1017"          # the model question's row and the refusal lines' name for it
IDS = ("DeepSeek-V4.1-Flash-1017", "DeepSeek-V4.1-Flash-1214")

ENGINE = {"target": "maya-ds4", "exe": "saguaro-ds4", "planner": False}

QUANTS = {"manifest": "tools/ds4/download.json",
          "gguf_manifest": "tools/ds4/download_gguf.json",
          "shown": {"gguf-q8": "UD-Q8_K_XL", "gguf-q4": "UD-Q4_K_XL", "maya-s": "Maya-S", "maya-m": "Maya-M",
                    "maya-xs": "Maya-XS", "exl3": "EXL3 2.9bpw", "exl3-3.5": "EXL3 3.5bpw",
                    "abliterated-128g": "Mix-128G", "abliterated-256g": "Mix-256G", "gguf-iq1_s": "UD-IQ1_S",
                    "gguf-iq1_m": "UD-IQ1_M", "gguf-iq2_xxs": "UD-IQ2_XXS", "gguf-q2_k_xl": "UD-Q2_K_XL",
                    "gguf-iq3_xxs": "UD-IQ3_XXS", "gguf-iq3_s": "UD-IQ3_S", "gguf-q3_k_xl": "UD-Q3_K_XL"},
          "default": "gguf-q8"}

VISION = {"note": "the GGUFs leave the tower out: it comes from DeepSeek's own checkpoint (download_gguf.json's "
                  "\"vision\" section); pictures from RTX 30 / A100 on"}

DRAFTER = {"dspark": "DeepSeek's DSpark drafter (download_gguf.json's \"drafter\" section; the EXL3 quants' own)"}

CONTEXTS = [32768, 65536, 131072, 262144, 524288, 1048576]   # the model's own reach: 1M positions, nothing scaled
DEFAULT_CONTEXT = 65536                    # 256K where the PC's VRAM + RAM hold the files and the caches, else 64K

PARALLEL = {"supported": True, "max": 8,
            "why": "DeepSeek-V4.1-Flash's engine needs a whole number from 1 to 8 for --parallel"}

BACKENDS = ("cuda", "hip")
MIN_CC = 61                                # Pascal 6.1 on (1.2.8 (P3): the FP32 / DP4A kernels; 6.0 stays refused)