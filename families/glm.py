"""families/glm.py - GLM-5.3-Flash (the "glm" family): its descriptor (PLAN-p11-family-descriptors item 1).

The engine is the GLM one (build target "maya", build/saguaro-glm); its quants are GGUFs of Z.ai's
FP8 release plus turboderp's EXL3 quants - the catalogue below (MODELS, moved here from saguaro.py verbatim)
names every file with its sha256, and each entry's "vision" the picture encoder's files.  The drafter is the
model's own MTP block, or DFlash2 (--dflash) below.  No --plan: the GLM engine's planner is a P7 job.
"""
from __future__ import annotations

FAMILY = "glm"
NAME = "GLM-5.3-Flash"                      # the --model id (the installer record's model)
SHOWN = "GLM-5.3-Flash"                     # the model question's row and the refusal lines' name for it
IDS = ()                                    # (every --model name the map does not carry is GLM's: the default)

ENGINE = {"target": "maya", "exe": "saguaro-glm", "planner": False}

# A4 (PLAN-glm-unsloth-prep): the setup's default quant - the ONE constant part B flips.  Rule D-067 moves the
# default and the first screen to unsloth's UD-IQ2_XXS when part B's KL / speed runs pass; until then the default
# stays Maya-S-v2-IQ2_XXS and the four UD entries below stay off the setup's screen (UNLISTED): downloadable by
# --model name and verified by sha256 like every entry, never offered, never recommended.
DEFAULT_QUANT = "Maya-S-v2-IQ2_XXS"
UNLISTED = ("UD-IQ1_S", "UD-IQ2_XXS", "UD-IQ3_XXS", "UD-IQ4_XS")

QUANTS = {"manifest": None,                 # (the files are pinned in MODELS below, not a download.json)
          "catalog": None,
          "shown": None,
          "default": DEFAULT_QUANT}

VISION = {"note": "each MODELS entry's own \"vision\": the mmproj made from the official vision tower and the "
                  "tokenizer it reads its markers with (from the entry's repo / revision when it names them)"}

DRAFTER = {"mtp": "the model's MTP block (the default; --draft mtp)",
           "dflash2": None}                 # (DFLASH below - the pinned repo the setup offers for --dflash2)

CONTEXTS = [8192, 32768, 65536, 131072, 262144, 524288, 1048576]
GLM_METAL_CONTEXTS = [8192, 32768, 65536, 131072]   # the Mac engine (maya-metal, ggml) is measured to 128K
DEFAULT_CONTEXT = 32768

PARALLEL = {"supported": True, "max": 8,
            "why": "the setup's menu stops at 8 (the product's ceiling until p2-concurrency-above-8); the "
                   "engine's own 1..8 cap is gone (PLAN-p7-glm-port-1) - the runtime's admission is the bound"}

BACKENDS = ("cuda", "hip", "metal")
MIN_CC = 60                                 # Pascal and newer (the GLM path; saguaro.py MIN_CC's own note)

# The models the installer can download: quants, made from Z.ai's FP8 release (their model card
# has the measurements against it).
# Another glm5-next GGUF can be used with --gguf-dir.  "folder": the files' folder in the repo ("" =
# its top).  "file": the names on Hugging Face, with the quant label its file list groups (and adds up) them by -
# one label per model; "was": the names they had there before (v1.0.18 and earlier: no label; v1.0.19: Maya-S24 as
# IQ2_XXS, which Hugging Face added to Maya-S's) - a download under them is used as it is.  "sha256" per file name (the
# Hugging Face one): every download is verified; a list holds every version published (v1.0.28: the first shards' header
# names the architecture "glm5-next", as llama.cpp does - the data is the same, so a download of either is good).  "vision": the image encoder's files (the mmproj,
# made from the official vision tower, and the tokenizer it reads its markers with) - from "repo" / "revision" when
# it names them, else the model's own repo.
MODELS = {
    "Maya-S-v2-IQ2_XXS": {
        "about": "Maya-S, a compact quant (96.5 GB): error-feedback-rounded IQ2_XXS gate/up experts, "
                 "IQ2_S/IQ3_XXS down projections, Q6_K attention, the MTP draft block, made from Z.ai's FP8 release",
        "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF", "revision": "main", "folder": "Maya-S-v2-IQ2_XXS",
        "file": "GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-{i:05d}-of-{n:05d}.gguf", "shards": 3, "download_gb": 96.5,
        "sha256": {
            "GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-00001-of-00003.gguf":
                ["e56ef50efd71d81ddf6249e08bd2ef5af96ed348c2b7a004491d46168d0ecaa7",    # "glm5-next" (v1.0.28)
                 "a507f2b7b25e04624ee55c631d3b281caea7cfffc747e5247970cd5a7ea91b3f"],   # "glm5next", before
            "GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-00002-of-00003.gguf":
                "2d65d88a69f8dc124c8d24bd33b33161ddab218918b4253ad4f500aeede84df5",
            "GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-00003-of-00003.gguf":
                "a6a981c4fee7a53d78bdbd97d8f465d48ddf439cf938ff90617f395e0351b5a6"},
        "vision": {
            "folder": "vision", "mmproj": "mmproj-GLM-5.3-Flash-F16.gguf", "vocab": "GLM-5.3-Flash-vocab.gguf",
            "download_gb": 1.14,
            "sha256": {"mmproj-GLM-5.3-Flash-F16.gguf":
                           "3627575df16bd152db0f3fd7e488d270b33f3a9e6c7fa3b1b8ac381faafde882",
                       "GLM-5.3-Flash-vocab.gguf":
                           "8f53cb1bd2e631c14ef413e3284735d9e53f3c508d07a6f609e705b487105912"}}},
    "Maya-S24": {
        "about": "Maya-S24, Maya-S with Q4_K attention and shared experts: about 1.5 GB less that stays on the GPU, so "
                 "24 GB cards hold more experts (decode about 14% faster there, 11% on 32 GB), close to Maya-S in "
                 "quality",
        "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF", "revision": "main", "folder": "Maya-S24",
        "file": "GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-{i:05d}-of-{n:05d}.gguf",
        "was": ["GLM-5.3-Flash-Maya-S24-IQ2_XXS-{i:05d}-of-{n:05d}.gguf",
                "GLM-5.3-Flash-Maya-S24-{i:05d}-of-{n:05d}.gguf"], "shards": 3, "download_gb": 94.7,
        "sha256": {
            "GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-00001-of-00003.gguf":
                ["8ebd5c74bcf65ece2a8699b7b6fd2b8d177f350ed252cee252fdd99b86a0138c",
                 "3dc347757686c1435eae36c4872f5c151191cc5063bc188ce699b97700aae076"],
            "GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-00002-of-00003.gguf":
                "4bd445da3a0128a9c5b32228c924e0a622aa4a132c7a8dc9a2c207a4beea8e34",
            "GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-00003-of-00003.gguf":
                "a6fd4e88007ac49b431c7d02be34e43ab7a09224d53a0c52782327613cb41917"},
        "vision": {
            "folder": "vision", "mmproj": "mmproj-GLM-5.3-Flash-F16.gguf", "vocab": "GLM-5.3-Flash-vocab.gguf",
            "download_gb": 1.14,
            "sha256": {"mmproj-GLM-5.3-Flash-F16.gguf":
                           "3627575df16bd152db0f3fd7e488d270b33f3a9e6c7fa3b1b8ac381faafde882",
                       "GLM-5.3-Flash-vocab.gguf":
                           "8f53cb1bd2e631c14ef413e3284735d9e53f3c508d07a6f609e705b487105912"}}},
    "Maya-XS-IQ1_S": {
        "about": "Maya-XS, the smallest GLM quant (73 GB), for PCs with 64 GB of RAM and a 24 GB "
                 "card at 128K context (KV cache in int8; thinking budget 8192)",
        "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF", "revision": "6728cf78a5b198a6a6f84b7fb88956a17ec56521",
        "folder": "Maya-XS", "file": "GLM-5.3-Flash-Maya-XS-IQ1_S-{i:05d}-of-{n:05d}.gguf", "shards": 2,
        "download_gb": 73.4, "kv": "int8", "context": 131072, "min_ram_gb": 64, "min_vram_gb": 24,
        "sha256": {
            "GLM-5.3-Flash-Maya-XS-IQ1_S-00001-of-00002.gguf": "711b427e55fa6da1cbe28933eb00174424f6201f0210b5e4a216d5e33b6222c7",
            "GLM-5.3-Flash-Maya-XS-IQ1_S-00002-of-00002.gguf": "a9841bc37abef5e3e5bc84e49e753b67f7e249098e8e9bc3dd17415104112885"},
        "vision": {
            "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF", "revision": "main",
            "folder": "vision", "mmproj": "mmproj-GLM-5.3-Flash-F16.gguf", "vocab": "GLM-5.3-Flash-vocab.gguf",
            "download_gb": 1.14,
            "sha256": {"mmproj-GLM-5.3-Flash-F16.gguf":
                           "3627575df16bd152db0f3fd7e488d270b33f3a9e6c7fa3b1b8ac381faafde882",
                       "GLM-5.3-Flash-vocab.gguf":
                           "8f53cb1bd2e631c14ef413e3284735d9e53f3c508d07a6f609e705b487105912"}}},
    "Maya-M": {
        "about": "Maya-M, a larger quant (116 GB): error-feedback-rounded IQ2_S gate/up experts, IQ3_XXS down "
                 "projections (IQ3_S in the most sensitive layers), Q6_K attention, the MTP draft block, made from "
                 "Z.ai's FP8 release",
        "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF", "revision": "main", "folder": "Maya-M",
        "file": "GLM-5.3-Flash-Maya-M-IQ2_S-{i:05d}-of-{n:05d}.gguf",
        "was": ["GLM-5.3-Flash-Maya-M-{i:05d}-of-{n:05d}.gguf"], "shards": 3, "download_gb": 116.0,
        "sha256": {
            "GLM-5.3-Flash-Maya-M-IQ2_S-00001-of-00003.gguf":
                ["3f740d1b1022b4a0ddad50cd861bb071dd415bde94afa1292d0476641186c638",
                 "3ac0f066ec45af3432d59b33de49bdfb29156432b627240b35769c7d02cc6c02"],
            "GLM-5.3-Flash-Maya-M-IQ2_S-00002-of-00003.gguf":
                "285951d2afa0cd98285b03d0dc4aa68d83daf1a6f4a2594fe40b0cdd27ade485",
            "GLM-5.3-Flash-Maya-M-IQ2_S-00003-of-00003.gguf":
                "ebf1ce713f71207747e10eeebed87597969d8b5e1d9dd817420d2c2f7ca51e0e"},
        "vision": {
            "folder": "vision", "mmproj": "mmproj-GLM-5.3-Flash-F16.gguf", "vocab": "GLM-5.3-Flash-vocab.gguf",
            "download_gb": 1.14,
            "sha256": {"mmproj-GLM-5.3-Flash-F16.gguf":
                           "3627575df16bd152db0f3fd7e488d270b33f3a9e6c7fa3b1b8ac381faafde882",
                       "GLM-5.3-Flash-vocab.gguf":
                           "8f53cb1bd2e631c14ef413e3284735d9e53f3c508d07a6f609e705b487105912"}}},
    # Maya-M with Blackfrost_AI's weight edit, in a repo of its own (the same label as Maya-M's: Hugging Face groups by
    # it per repo); the vision files are Saguaro's, from the main repo
    "Maya-M-Derisked": {
        "about": "Maya-M-Derisked, Maya-M with a directional weight edit by Blackfrost_AI that reduces blanket "
                 "refusals: the same IQ2_S quant, files and size, some of its weights changed",
        "repo": "peasantsmith/GLM-5.3-Flash-Maya-M-Derisked-IQ2_S-GGUF", "revision": "main", "folder": "",
        "file": "GLM-5.3-Flash-Maya-M-Derisked-IQ2_S-{i:05d}-of-{n:05d}.gguf", "shards": 3, "download_gb": 116.0,
        "sha256": {
            "GLM-5.3-Flash-Maya-M-Derisked-IQ2_S-00001-of-00003.gguf":
                "da6a9755946f85a68aed34e80e86a7cf942f4ca637e605be81481979c871591e",
            "GLM-5.3-Flash-Maya-M-Derisked-IQ2_S-00002-of-00003.gguf":
                "afc0705798bb293495168889a63186193fcd84e271aea3cde53c4814e9c96449",
            "GLM-5.3-Flash-Maya-M-Derisked-IQ2_S-00003-of-00003.gguf":
                "e397c79669b84e8f54b7c946def0ea94f59771eecd7575766a3f70abfdd12157"},
        "vision": {
            "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF", "revision": "main",
            "folder": "vision", "mmproj": "mmproj-GLM-5.3-Flash-F16.gguf", "vocab": "GLM-5.3-Flash-vocab.gguf",
            "download_gb": 1.14,
            "sha256": {"mmproj-GLM-5.3-Flash-F16.gguf":
                           "3627575df16bd152db0f3fd7e488d270b33f3a9e6c7fa3b1b8ac381faafde882",
                       "GLM-5.3-Flash-vocab.gguf":
                           "8f53cb1bd2e631c14ef413e3284735d9e53f3c508d07a6f609e705b487105912"}}},
    "Maya-L": {
        "about": "Maya-L, the largest of these quants (156 GB): error-feedback-rounded IQ3_S gate/up experts, IQ4_XS down "
                 "projections (Q5_K in the most sensitive layers), Q6_K attention, the MTP draft block, made from "
                 "Z.ai's FP8 release",
        "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF", "revision": "main", "folder": "Maya-L",
        "file": "GLM-5.3-Flash-Maya-L-IQ3_S-{i:05d}-of-{n:05d}.gguf",
        "was": ["GLM-5.3-Flash-Maya-L-{i:05d}-of-{n:05d}.gguf"], "shards": 4, "download_gb": 156.3,
        "context": 1048576,                          # (U2b step 2: the engine's elastic caches make a context not
                                                     #  in use cost nothing at the load - 0 MiB pinned, the latent
                                                     #  cache grows a granule at a time - and Maya-L at 1M is
                                                     #  measured on the 4 x T4 box (docs/BENCHMARKS.md); the Mac's
                                                     #  menu keeps its measured 131072)
        "sha256": {
            "GLM-5.3-Flash-Maya-L-IQ3_S-00001-of-00004.gguf":
                ["c41aeaf3a3e0022150b7c355e7f4df6c92ba68c4794e3e827e02e56b54886b9e",
                 "5fc82a6c9af4c6898e8d45cf32964f9a7b10640caf51e82be735d2d50e9f3d45"],
            "GLM-5.3-Flash-Maya-L-IQ3_S-00002-of-00004.gguf":
                "351d59366afb7be7dfc3fb7af91281f7ccf00760b17dc45f82090325a7b34f64",
            "GLM-5.3-Flash-Maya-L-IQ3_S-00003-of-00004.gguf":
                "3685962fdfeaf130b74f98d3ce703ee33d818aa9991725932cb305b7c48db8af",
            "GLM-5.3-Flash-Maya-L-IQ3_S-00004-of-00004.gguf":
                "1af62cd72de6460c85369d988abbb790d6ec3a97507df51faf9bf32aa2b600d0"},
        "vision": {
            "folder": "vision", "mmproj": "mmproj-GLM-5.3-Flash-F16.gguf", "vocab": "GLM-5.3-Flash-vocab.gguf",
            "download_gb": 1.14,
            "sha256": {"mmproj-GLM-5.3-Flash-F16.gguf":
                           "3627575df16bd152db0f3fd7e488d270b33f3a9e6c7fa3b1b8ac381faafde882",
                       "GLM-5.3-Flash-vocab.gguf":
                           "8f53cb1bd2e631c14ef413e3284735d9e53f3c508d07a6f609e705b487105912"}}},
    # unsloth's Dynamic 3.0 ladder, the four sizes the size match against the Maya tiers names (PLAN-glm-unsloth-prep
    # A1): UD-IQ1_S 93.1 GB (Maya-XS has no unsloth match - their smallest is this), UD-IQ2_XXS 101.8 (Maya-S-v2's),
    # UD-IQ3_XXS 120.4 (Maya-M's), UD-IQ4_XS 156.8 (Maya-L's).  Pinned to the repo's revision a38483c8 (main, last
    # modified 2026-10-05); every shard's bytes and sha256 are the Hugging Face tree's at that revision (metadata
    # only, read 2026-12-23 - scratch/hf/unsloth-glm-tree.json); the headers were read by range request the same day
    # (scratch/hf/unsloth-glm-heads.json): every tensor type is one the loader (tools/gguf_reader.py's GGML_TYPES)
    # and the CUDA and HIP kernels take (src/kernels/cuda/glm_fast.cu's mv_type_ok and moe_supported - one source
    # serves both), and the Metal engine reads these GGUFs through ggml, whose Metal backend carries every type
    # here (verified with the Maya files only; the UD types are the same ggml types).  Each quant's shard 1 is
    # metadata only - the whole tokenizer, no tensors (9,429,984 B; the engine reads it so) - and the MTP draft
    # block (blk.45, its experts Q2_K / Q3_K or Q3_K / Q4_K by quant) is inside the shards: no sidecar, and the
    # default drafter (--draft mtp) reads it from there.  "memory_gb": the resident figure (GLM has no Engram
    # tables - the model is its files; KV and the drafter add to it), the convention DeepSeek's manifest uses;
    # today's GLM fit computes from "download_gb" and the P7 planner is to read this.  Backends: cuda / hip /
    # metal - the family's BACKENDS, the GGUF path every Maya entry above rides.  Vision (A2): unsloth's own
    # mmproj-F16 (F16 / F32 only - the lean maya-vision build takes it), and the tokenizer from the user's own
    # GGUF ("vocab_from": "model" - shard 1 carries it; maya_vision opens it vocab-only): no Maya file for a UD
    # install.  Off the setup's screen until part B passes (UNLISTED above): --model UD-IQ2_XXS & co download them.
    "UD-IQ1_S": {
        "about": "unsloth's UD-IQ1_S (93.1 GB), the bottom of its Dynamic 3.0 ladder: IQ1_S / IQ2_XXS / IQ3_XXS / "
                 "IQ4_XS routed experts, Q5_K / Q6_K / Q8_0 attention and shared experts, Q4_K embedding and output, "
                 "the MTP draft block inside the shards",
        "repo": "unsloth/GLM-5.3-Flash-GGUF", "revision": "a38483c8cd5df544f53d70fb281afe97369d5ab6",
        "folder": "UD-IQ1_S", "file": "GLM-5.3-Flash-UD-IQ1_S-{i:05d}-of-{n:05d}.gguf", "shards": 3,
        "download_gb": 93.1, "memory_gb": 93.1,
        "sha256": {
            "GLM-5.3-Flash-UD-IQ1_S-00001-of-00003.gguf":
                "909a8a2dedb493c5a694facfd1e0e9a3309ac66fbb9d270c024ff5d12e0d565f",
            "GLM-5.3-Flash-UD-IQ1_S-00002-of-00003.gguf":
                "b99c4dd929601884ff95d9ddeb581a5ef93fd281c37c162e48b2981bf23c0830",
            "GLM-5.3-Flash-UD-IQ1_S-00003-of-00003.gguf":
                "9bb0ff754968d588793d795c715cc2a7d5292280ff9d0df46b7e1edd57da34a1"},
        "vision": {
            "repo": "unsloth/GLM-5.3-Flash-GGUF", "revision": "a38483c8cd5df544f53d70fb281afe97369d5ab6",
            "folder": "", "mmproj": "mmproj-F16.gguf", "vocab_from": "model", "download_gb": 1.13,
            "sha256": {"mmproj-F16.gguf":
                           "922b809664d6a89cc1e40bfeaa63618000edc6651baf4082ce0718a784adf947"}}},
    "UD-IQ2_XXS": {
        "about": "unsloth's UD-IQ2_XXS (101.8 GB): IQ2_XXS routed experts (IQ2_S / IQ3_XXS / IQ4_XS in some layers), "
                 "Q5_K / Q6_K / Q8_0 attention and shared experts, Q4_K embedding and output, the MTP draft block "
                 "inside the shards",
        "repo": "unsloth/GLM-5.3-Flash-GGUF", "revision": "a38483c8cd5df544f53d70fb281afe97369d5ab6",
        "folder": "UD-IQ2_XXS", "file": "GLM-5.3-Flash-UD-IQ2_XXS-{i:05d}-of-{n:05d}.gguf", "shards": 4,
        "download_gb": 101.8, "memory_gb": 101.8,
        "sha256": {
            "GLM-5.3-Flash-UD-IQ2_XXS-00001-of-00004.gguf":
                "337870cefce5fb34b2aa3ade54a0fbf61676697f7f9a906670c20edde74561f4",
            "GLM-5.3-Flash-UD-IQ2_XXS-00002-of-00004.gguf":
                "d51a3d9ca05022d53e71753df75ee64ed5fd4e47655650ae023e9717b3ec158d",
            "GLM-5.3-Flash-UD-IQ2_XXS-00003-of-00004.gguf":
                "89180f13784dc1128586b98adf1ca876279881a20bc4f01747703ce352563372",
            "GLM-5.3-Flash-UD-IQ2_XXS-00004-of-00004.gguf":
                "9e0ef47daa1fdffce3cf2ac1594ce4634d176ad018be6e692729757f38d5fbf6"},
        "vision": {
            "repo": "unsloth/GLM-5.3-Flash-GGUF", "revision": "a38483c8cd5df544f53d70fb281afe97369d5ab6",
            "folder": "", "mmproj": "mmproj-F16.gguf", "vocab_from": "model", "download_gb": 1.13,
            "sha256": {"mmproj-F16.gguf":
                           "922b809664d6a89cc1e40bfeaa63618000edc6651baf4082ce0718a784adf947"}}},
    "UD-IQ3_XXS": {
        "about": "unsloth's UD-IQ3_XXS (120.4 GB): IQ2_S / IQ3_S routed experts (IQ4_XS in some layers), "
                 "Q6_K / Q8_0 attention and shared experts, Q6_K embedding and output, the MTP draft block inside "
                 "the shards",
        "repo": "unsloth/GLM-5.3-Flash-GGUF", "revision": "a38483c8cd5df544f53d70fb281afe97369d5ab6",
        "folder": "UD-IQ3_XXS", "file": "GLM-5.3-Flash-UD-IQ3_XXS-{i:05d}-of-{n:05d}.gguf", "shards": 4,
        "download_gb": 120.4, "memory_gb": 120.4,
        "sha256": {
            "GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf":
                "632f4fabe03ea73d20c299c8ef00c4a16e47dd9ab3f1750a8585b92eb70dfa74",
            "GLM-5.3-Flash-UD-IQ3_XXS-00002-of-00004.gguf":
                "a4dba331fe92ffbd71317839cc1452c57f0b5b3f971a9e96ee5107f9a615cdac",
            "GLM-5.3-Flash-UD-IQ3_XXS-00003-of-00004.gguf":
                "5b728b5b263c662201ef4a4a2b12fb509fe230d012418d0ed37c220a8a5aa230",
            "GLM-5.3-Flash-UD-IQ3_XXS-00004-of-00004.gguf":
                "4b6d16e0d1381e1b4b7eeb6c9799671bf98153a995be12e75e3da93cd97981d2"},
        "vision": {
            "repo": "unsloth/GLM-5.3-Flash-GGUF", "revision": "a38483c8cd5df544f53d70fb281afe97369d5ab6",
            "folder": "", "mmproj": "mmproj-F16.gguf", "vocab_from": "model", "download_gb": 1.13,
            "sha256": {"mmproj-F16.gguf":
                           "922b809664d6a89cc1e40bfeaa63618000edc6651baf4082ce0718a784adf947"}}},
    "UD-IQ4_XS": {
        "about": "unsloth's UD-IQ4_XS (156.8 GB): IQ3_S / IQ4_XS routed experts (Q6_K in one layer), Q8_0 attention "
                 "and shared experts, Q6_K / Q8_0 embedding and output, the MTP draft block inside the shards",
        "repo": "unsloth/GLM-5.3-Flash-GGUF", "revision": "a38483c8cd5df544f53d70fb281afe97369d5ab6",
        "folder": "UD-IQ4_XS", "file": "GLM-5.3-Flash-UD-IQ4_XS-{i:05d}-of-{n:05d}.gguf", "shards": 5,
        "download_gb": 156.8, "memory_gb": 156.8,
        "sha256": {
            "GLM-5.3-Flash-UD-IQ4_XS-00001-of-00005.gguf":
                "c2f3b6ab98d3df844f322ea376059202d2eaeedcee1f0eff455345b86a137dbd",
            "GLM-5.3-Flash-UD-IQ4_XS-00002-of-00005.gguf":
                "7d64cf0395672c4322012841abec502ea7e20518299bb5e3069003f06f9e6de9",
            "GLM-5.3-Flash-UD-IQ4_XS-00003-of-00005.gguf":
                "7c2c63c9c30f8060428fdf2ac935dbf2ee9ad8f771d62b6ae47a7f7f2c1520e7",
            "GLM-5.3-Flash-UD-IQ4_XS-00004-of-00005.gguf":
                "06c90f191871317c92dd9d25a353b687aed44c50f3ac6c713e9fe410bc2d26dd",
            "GLM-5.3-Flash-UD-IQ4_XS-00005-of-00005.gguf":
                "66ebf9ec85e04d3f44af674ae4f694acbc89cc53db75e42f2f4d3646bf321c0d"},
        "vision": {
            "repo": "unsloth/GLM-5.3-Flash-GGUF", "revision": "a38483c8cd5df544f53d70fb281afe97369d5ab6",
            "folder": "", "mmproj": "mmproj-F16.gguf", "vocab_from": "model", "download_gb": 1.13,
            "sha256": {"mmproj-F16.gguf":
                           "922b809664d6a89cc1e40bfeaa63618000edc6651baf4082ce0718a784adf947"}}},
    # turboderp's EXL3 (exllamav3) quants, read in place from their safetensors: the pack (tools/exl3_pack.py) puts a
    # small GGUF of the unquantized tensors beside them.  "files": every file of the branch with its size (what is
    # downloaded, and how a download is known whole); "revision": the branch's commit the hashes belong to.
    "EXL3-3.05bpw": {
        "about": "turboderp's EXL3 quant at 3.05 bits per weight (exllamav3's trellis format, which the engine reads "
                 "in place from its safetensors), with the MTP draft block - NVIDIA from V100, and AMD",
        "format": "exl3", "repo": "turboderp/GLM-5.3-Flash-exl3", "branch": "3.05bpw",
        "revision": "332ab457b709b7ba30dd9a448be5de03b80a7ac9", "folder": "", "download_gb": 125.3,
        "files": {
            "config.json": 86509, "LICENSE": 1070, "README.md": 7238, "chat_template.jinja": 8617,
            "generation_config.json": 194, "kpool_aux.safetensors": 11548768,
            "model-00001-of-00015.safetensors": 8589636152, "model-00002-of-00015.safetensors": 8588356452,
            "model-00003-of-00015.safetensors": 8590179904, "model-00004-of-00015.safetensors": 8588365508,
            "model-00005-of-00015.safetensors": 8588365508, "model-00006-of-00015.safetensors": 8588365500,
            "model-00007-of-00015.safetensors": 8590186912, "model-00008-of-00015.safetensors": 8588365508,
            "model-00009-of-00015.safetensors": 8588365508, "model-00010-of-00015.safetensors": 8588365500,
            "model-00011-of-00015.safetensors": 8590186912, "model-00012-of-00015.safetensors": 8588365508,
            "model-00013-of-00015.safetensors": 8588365508, "model-00014-of-00015.safetensors": 8590694168,
            "model-00015-of-00015.safetensors": 2059162376, "model.safetensors.index.json": 15960981,
            "mtp.safetensors": 2862645889, "processor_config.json": 909, "quantization_config.json": 47905678,
            "tokenizer.json": 20217442, "tokenizer_config.json": 761},
        "sha256": {
            "config.json":
                "0bef79e79b28fa9c51d57c49bd53adc59005c916832879ad3f0862e284a7bc06",
            "LICENSE":
                "30b85b6b9659f2e78aa259f8faf5d920a68dee7c9ced3fa6dba1f19f2bc4fca1",
            "README.md":
                "4f46db37e6a7cbe3a494d6d7f616a96f4fffe6d1de68be361199a715c8d928fc",
            "chat_template.jinja":
                "41cff9af7b3a86c96751b107a8444f245fbda0bd5320b636a5bb1f7f4ba1a5c3",
            "generation_config.json":
                "230c30609ecbbb9e6583bedde8e7bdda0c6eb8fe5fad0eaeb3d1b293d751cb4f",
            "kpool_aux.safetensors":
                "39053cd051c75e81b7e608818111a4b4c3c57da540599089419fe11b51ca02d3",
            "model-00001-of-00015.safetensors":
                "6b6b96190a5114a55d058e3f4ae8a4350ac334dfcf804f61c39d5c6e40340ba4",
            "model-00002-of-00015.safetensors":
                "29fda4953918a156758169afa120929fdd35407860eddf5cad0cb747f65475ed",
            "model-00003-of-00015.safetensors":
                "9844130df84df3138706a0a708775c8d010a7ed370539880e327cac6bec7f2b7",
            "model-00004-of-00015.safetensors":
                "4f2a6fb68fb6cceab231d9c4a54b96174b4ec2b1bbf5cf042a6e4be37c739e29",
            "model-00005-of-00015.safetensors":
                "73cd6d0b5ba7f6d0ce23982729c6342d38114dd89d8a884a2fa08133ef52b47a",
            "model-00006-of-00015.safetensors":
                "160fcfc258b61c7aa7cbc27c4d6a33daee8bfe6dbb0e7dd5e73ce901789f391e",
            "model-00007-of-00015.safetensors":
                "a94f480c4256b7e5311b5384574471caff4f4fc0def8c3e1c57c411222cb1ce4",
            "model-00008-of-00015.safetensors":
                "e513ba853f8b8cb7dac8f17ff9f281787a63cc67daea15fc288591f93eec62f5",
            "model-00009-of-00015.safetensors":
                "825928573f534c09dc8e157356359bc525e883933777fa0d09d7a30a3f13d8b0",
            "model-00010-of-00015.safetensors":
                "f82170395c010c1b40b3695bcca439ac54445b268936ee71eb48c28f347d0d0d",
            "model-00011-of-00015.safetensors":
                "240ece46708e5c41aaf365bb2659ed7da2134bc12d9fa9b5393555c103228c6f",
            "model-00012-of-00015.safetensors":
                "2738042b40d05e144e54ed3c1013831d7dc156b694a1d68a49d55b25369ac8d9",
            "model-00013-of-00015.safetensors":
                "cf097956efdf8c307a6e560786445f1715c7bba9b2bddfb300f7346b1e1eb3ba",
            "model-00014-of-00015.safetensors":
                "1add7e6d8f4866e5aeecf77ac9ca2aacce3f071455fa9c167fa9bc678551c923",
            "model-00015-of-00015.safetensors":
                "d14a0087710b04a680f2d2a8769fa26f4e53dd3c1d5ce5391798ba25da1947f4",
            "model.safetensors.index.json":
                "559538d5006f757c809ef0a545062c2f79abb0140667399d590af0da96f26735",
            "mtp.safetensors":
                "7274f06d75842edfa258830c836fd790a19324513134e05cd1e931929c4c384d",
            "processor_config.json":
                "aae38374c94b08cc9b0547c6e64f05b951bd9735cea571c6988f5ed552bed3ed",
            "quantization_config.json":
                "308d9a4b28407e2ada887f512bc8793c608586a73d9e0108ca258220ac714280",
            "tokenizer.json":
                "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d",
            "tokenizer_config.json":
                "98b1271574f41abf89427ae2dda030d94dc9478f0edc5a8bd240db213c6fd5fc"},
        # the pictures: the vision tower and its tokenizer are the same in every GLM-5.3-Flash quant
        "vision": {
            "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF", "revision": "main", "folder": "vision",
            "mmproj": "mmproj-GLM-5.3-Flash-F16.gguf", "vocab": "GLM-5.3-Flash-vocab.gguf", "download_gb": 1.14,
            "sha256": {"mmproj-GLM-5.3-Flash-F16.gguf":
                           "3627575df16bd152db0f3fd7e488d270b33f3a9e6c7fa3b1b8ac381faafde882",
                       "GLM-5.3-Flash-vocab.gguf":
                           "8f53cb1bd2e631c14ef413e3284735d9e53f3c508d07a6f609e705b487105912"}}},
    # the same at 4.05 bits: 4-bit routed experts (3-bit at 3.05), mostly 6-bit dense weights; the indexer's kpool
    # tensors are in its shards (3.05bpw has them in kpool_aux.safetensors)
    "EXL3-4.05bpw": {
        "about": "turboderp's EXL3 quant at 4.05 bits per weight (exllamav3's trellis format, which the engine reads "
                 "in place from its safetensors), with the MTP draft block - NVIDIA from V100, and AMD",
        "format": "exl3", "repo": "turboderp/GLM-5.3-Flash-exl3", "branch": "4.05bpw",
        "revision": "2a30229e67012798ba9f0cd832bb78abf4c363d5", "folder": "", "download_gb": 165.2,
        "files": {
            "config.json": 86509, "LICENSE": 1070, "README.md": 7238, "chat_template.jinja": 8617,
            "generation_config.json": 194, "model-00001-of-00019.safetensors": 8587818716,
            "model-00002-of-00019.safetensors": 8587936824, "model-00003-of-00019.safetensors": 8590375904,
            "model-00004-of-00019.safetensors": 8590340084, "model-00005-of-00019.safetensors": 8590383216,
            "model-00006-of-00019.safetensors": 8587986708, "model-00007-of-00019.safetensors": 8590342372,
            "model-00008-of-00019.safetensors": 8590383800, "model-00009-of-00019.safetensors": 8587944528,
            "model-00010-of-00019.safetensors": 8590383896, "model-00011-of-00019.safetensors": 8590342356,
            "model-00012-of-00019.safetensors": 8590383392, "model-00013-of-00019.safetensors": 8587986540,
            "model-00014-of-00019.safetensors": 8590342372, "model-00015-of-00019.safetensors": 8590383888,
            "model-00016-of-00019.safetensors": 8590341500, "model-00017-of-00019.safetensors": 8587986956,
            "model-00018-of-00019.safetensors": 8590342372, "model-00019-of-00019.safetensors": 6661824340,
            "model.safetensors.index.json": 15963650, "mtp.safetensors": 3793519833, "processor_config.json": 909,
            "quantization_config.json": 47905678, "tokenizer.json": 20217442, "tokenizer_config.json": 761},
        "sha256": {
            "config.json":
                "df80c17a68120aeae4c1eca8a9aa67866603484f0487cd5458c08dfd3c45156d",
            "LICENSE":
                "30b85b6b9659f2e78aa259f8faf5d920a68dee7c9ced3fa6dba1f19f2bc4fca1",
            "README.md":
                "4f46db37e6a7cbe3a494d6d7f616a96f4fffe6d1de68be361199a715c8d928fc",
            "chat_template.jinja":
                "41cff9af7b3a86c96751b107a8444f245fbda0bd5320b636a5bb1f7f4ba1a5c3",
            "generation_config.json":
                "230c30609ecbbb9e6583bedde8e7bdda0c6eb8fe5fad0eaeb3d1b293d751cb4f",
            "model-00001-of-00019.safetensors":
                "1c7a87b0fb108521d0cf3e495ca63c37732a06744131e8933ca12d2df0d8806e",
            "model-00002-of-00019.safetensors":
                "a67cd8e559ac013fc0d1dc58b66bd105e54bee0a31147b295089b2537646d4dc",
            "model-00003-of-00019.safetensors":
                "d069cea25c6082a70b2dbc601725687f8d164a5dd047894acb58476b4175c1af",
            "model-00004-of-00019.safetensors":
                "d222d3137bec069a165219542d49d02defef2df69763464e93463a176e2ba935",
            "model-00005-of-00019.safetensors":
                "6fdd4557f29e1b77248b6bbd6b35c691ef4b1dc63b7305c9f5cb0080e1c82836",
            "model-00006-of-00019.safetensors":
                "3e9c1f39a631dedd5cce7614947d1f3eab71c93dbb4c79bd2eec0ab413236055",
            "model-00007-of-00019.safetensors":
                "62eca4decce10159107948a320083d8e9dcf60f25e058877a1662b80f1412220",
            "model-00008-of-00019.safetensors":
                "e8f8762fa1c6a698fc74d50760b82ec72d6043fb9ef6e05dac4032999f57d7c5",
            "model-00009-of-00019.safetensors":
                "f9d2e2df7fc7a65c33514a584e5a228d5eb4bec72fc516d9c649c94b06e3d00e",
            "model-00010-of-00019.safetensors":
                "5eb19bda8461e44323898172492f9f5c948f5c8ad00816b0e004feaf8b11ccfa",
            "model-00011-of-00019.safetensors":
                "f2e687a3d410af6bd48f90d5770fac1054ad5c337d3cfa2bd56a5600387ba36a",
            "model-00012-of-00019.safetensors":
                "caee2cdd11e781195a3bbb70b53da0c08c4add3485e200a4a28119d238201523",
            "model-00013-of-00019.safetensors":
                "094d5b9341505d25852993e0eef6d137ba75c4179bec2204bd067af264da5dd1",
            "model-00014-of-00019.safetensors":
                "765f21794314da81bccdf6a1c9b3fff3f86711d34d83f7551667455a9775dc1a",
            "model-00015-of-00019.safetensors":
                "f08d208c8ad27b3bb9c75c42c90e33a3e8acd722ccf5f4f74df1638084d46067",
            "model-00016-of-00019.safetensors":
                "e4c0bbf93639fd96eddb9a38505c4de99d650f82d376c0e303a7c3fd38544c3d",
            "model-00017-of-00019.safetensors":
                "8e954f3e1660889a50974f46e66ad75a4e3bcadb0398a91646d58a09d9c2f54c",
            "model-00018-of-00019.safetensors":
                "bad6f1e51e7bd25a4da4fe55efe4f91512bf4e82085db2baa5cce1adea027c58",
            "model-00019-of-00019.safetensors":
                "de2031315b49f89e3d091e92bead8b239ea46e304236f34b5734a68b0b07d547",
            "model.safetensors.index.json":
                "ee1f2dbea800dea0b4225c38193f7ef41180ed42dd51f80a0cee58daf44cf606",
            "mtp.safetensors":
                "1bd09bd4eff4adc568e4ac3e92efb436c2d3aa5f0dceab4c72005d796066822d",
            "processor_config.json":
                "aae38374c94b08cc9b0547c6e64f05b951bd9735cea571c6988f5ed552bed3ed",
            "quantization_config.json":
                "d18c35bf6184a67a3b612b15c216bdfdf9e81505c0e02b646152925b13fafef3",
            "tokenizer.json":
                "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d",
            "tokenizer_config.json":
                "98b1271574f41abf89427ae2dda030d94dc9478f0edc5a8bd240db213c6fd5fc"},
        "vision": {
            "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF", "revision": "main", "folder": "vision",
            "mmproj": "mmproj-GLM-5.3-Flash-F16.gguf", "vocab": "GLM-5.3-Flash-vocab.gguf", "download_gb": 1.14,
            "sha256": {"mmproj-GLM-5.3-Flash-F16.gguf":
                           "3627575df16bd152db0f3fd7e488d270b33f3a9e6c7fa3b1b8ac381faafde882",
                       "GLM-5.3-Flash-vocab.gguf":
                           "8f53cb1bd2e631c14ef413e3284735d9e53f3c508d07a6f609e705b487105912"}}},
    # turboderp's self-calibrated quant at 4.10 bits (exllamav3 1.6): 4-bit routed experts (5-bit in the first MoE
    # layer), 8-bit attention and shared experts, 6-bit dense layers and output; the MTP block is in its shards (layer
    # 45 of the index, no mtp.safetensors)
    "EXL3-sc_4.10bpw": {
        "about": "turboderp's self-calibrated EXL3 quant at 4.10 bits per weight (exllamav3's trellis format, which the "
                 "engine reads in place from its safetensors): 4-bit routed experts like EXL3-4.05bpw, 8-bit "
                 "attention and shared experts, with the MTP draft block - NVIDIA from V100, and AMD",
        "format": "exl3", "repo": "turboderp/GLM-5.3-Flash-exl3", "branch": "sc_4.10bpw",
        "revision": "c6b8ac3f6069173343e253e1cba90536ed2c72dc", "folder": "", "download_gb": 167.8,
        "files": {
            "config.json": 7866, "LICENSE": 1070, "README.md": 8033, "chat_template.jinja": 10950,
            "generation_config.json": 194, "model-00001-of-00023.safetensors": 6756990246,
            "model-00002-of-00023.safetensors": 7614064514, "model-00003-of-00023.safetensors": 7615704591,
            "model-00004-of-00023.safetensors": 7614064514, "model-00005-of-00023.safetensors": 7615711593,
            "model-00006-of-00023.safetensors": 7614071504, "model-00007-of-00023.safetensors": 7615711593,
            "model-00008-of-00023.safetensors": 7614071504, "model-00009-of-00023.safetensors": 7615711593,
            "model-00010-of-00023.safetensors": 7614071504, "model-00011-of-00023.safetensors": 7615711593,
            "model-00012-of-00023.safetensors": 7614071504, "model-00013-of-00023.safetensors": 7615711593,
            "model-00014-of-00023.safetensors": 7614071504, "model-00015-of-00023.safetensors": 7615711593,
            "model-00016-of-00023.safetensors": 7614071504, "model-00017-of-00023.safetensors": 7615711593,
            "model-00018-of-00023.safetensors": 7614071504, "model-00019-of-00023.safetensors": 7615711593,
            "model-00020-of-00023.safetensors": 7614071504, "model-00021-of-00023.safetensors": 7615711593,
            "model-00022-of-00023.safetensors": 8567785824, "model-00023-of-00023.safetensors": 107056658,
            "model.safetensors.index.json": 16343098, "processor_config.json": 909,
            "quantization_config.json": 47833416, "tokenizer.json": 20217442, "tokenizer_config.json": 761},
        "sha256": {
            "config.json":
                "8e27397f93723062062d2a379d9c2a30e338906f5ad838183459ad44242a35aa",
            "LICENSE":
                "30b85b6b9659f2e78aa259f8faf5d920a68dee7c9ced3fa6dba1f19f2bc4fca1",
            "README.md":
                "5c48ce1a84c5901ab96d602333e9201fa385a73e9c298fab3467183b8b95a549",
            "chat_template.jinja":
                "0c4099f3382d6c92700dfb99725025360966fd73032f0ecf32377c0d9e6309c5",
            "generation_config.json":
                "230c30609ecbbb9e6583bedde8e7bdda0c6eb8fe5fad0eaeb3d1b293d751cb4f",
            "model-00001-of-00023.safetensors":
                "d53ec79f27568969924ae5675e47da913f15d2641f5713a5a1821855951b5508",
            "model-00002-of-00023.safetensors":
                "41bec1004e051021fe70b169ebbcca54d2cddb4cb74a256f8fcc4100e7c4e5ac",
            "model-00003-of-00023.safetensors":
                "bb608460adf5844fc022fd26611d6a349875a1a12d57fa215fc4eb105b065e8b",
            "model-00004-of-00023.safetensors":
                "a96a54b70bb9e12212435c1a546927b2fb6499a8681c7f9f8f3801bc2851addb",
            "model-00005-of-00023.safetensors":
                "4d237d5f8fb96662948c863b4887221f8fa84cd313431b0094fd51f78b3a04d2",
            "model-00006-of-00023.safetensors":
                "d2c9f343e5e085c28ec46e8e41362d3944cd6359ec203c2f27eb217e0aac2867",
            "model-00007-of-00023.safetensors":
                "340bf0d4c5947397eb4486bcbcf37c36519d3da9ac6448145aaae78b6f54046f",
            "model-00008-of-00023.safetensors":
                "fc74dfd79a539ec720f046c76858ab76a0e53f5600f5d9313b095e06935e67cd",
            "model-00009-of-00023.safetensors":
                "caf28ef4a95c8bdf4e6ad7d06c570ab729837f635cb2734d55bf51a92627003c",
            "model-00010-of-00023.safetensors":
                "2e0e1e6bd27c54d53115e70e9eb84d396538db4b645cc14b53cc5ace1809707d",
            "model-00011-of-00023.safetensors":
                "19f264dbf6da1876a0b9eea32a1d468e9e938130af6c69a0f2e076ab9736c09d",
            "model-00012-of-00023.safetensors":
                "1306d044b597fed6ea88146c7d08e5b0da55ec736cbd2b4311d319cca9a78dcb",
            "model-00013-of-00023.safetensors":
                "cfda30da128c7f1787a3cf7c60abda6bab15a1d3c693698d4a8fd59f7f1a3966",
            "model-00014-of-00023.safetensors":
                "2fe60640bdf58982d1f39a0e7bfc93a37c54cf8249f31b9feb39098aa99bddb1",
            "model-00015-of-00023.safetensors":
                "eeb92d7822dd2bdd66b8541251d060b10b1c8c26b98455ab727a208f7dfccb76",
            "model-00016-of-00023.safetensors":
                "7ef771a0105c0e33df8335f75336a21f7b5836ab88c068153b5ec8eff38ae105",
            "model-00017-of-00023.safetensors":
                "bcddb8f5ba687ccec306153884a3201b6c15ba01e0a077e797adf3d8dd0e67f3",
            "model-00018-of-00023.safetensors":
                "1df5395e73a10e2bf93427c7bb5c726e2c3a81bc611b0a6c61ef2d9b25d51090",
            "model-00019-of-00023.safetensors":
                "e151f871e76e03ec729f11d41d56f56e85b6308f590853047b1871c7a480ca70",
            "model-00020-of-00023.safetensors":
                "eee4dcc5b46b2ecc206d1836a3b881ad1649dd8f3772451df90f0e4552d73566",
            "model-00021-of-00023.safetensors":
                "7fa6316ec90aa7ce3273fd48a4e7f0826af3b8b28643079cce1239db88a3fdbf",
            "model-00022-of-00023.safetensors":
                "0cd44a37d30d7651ab95474ff97c9b7368b61ff349041b42dc61edddd2608d14",
            "model-00023-of-00023.safetensors":
                "7cce8ab6fd899ccbe40db8cf9952647fe8e50fcdaab2787cac0a5f9cbeaf0d58",
            "model.safetensors.index.json":
                "aaae0dd2761dc33c3d56ddc54a5943877096b25739a963fb2ab83cc931a09f13",
            "processor_config.json":
                "aae38374c94b08cc9b0547c6e64f05b951bd9735cea571c6988f5ed552bed3ed",
            "quantization_config.json":
                "82dc427917ec37c3aebb25950f1a16378d7a2a7175fb37b5cf464a4add1e1b1e",
            "tokenizer.json":
                "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d",
            "tokenizer_config.json":
                "98b1271574f41abf89427ae2dda030d94dc9478f0edc5a8bd240db213c6fd5fc"},
        "vision": {
            "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF", "revision": "main", "folder": "vision",
            "mmproj": "mmproj-GLM-5.3-Flash-F16.gguf", "vocab": "GLM-5.3-Flash-vocab.gguf", "download_gb": 1.14,
            "sha256": {"mmproj-GLM-5.3-Flash-F16.gguf":
                           "3627575df16bd152db0f3fd7e488d270b33f3a9e6c7fa3b1b8ac381faafde882",
                       "GLM-5.3-Flash-vocab.gguf":
                           "8f53cb1bd2e631c14ef413e3284735d9e53f3c508d07a6f609e705b487105912"}}},
}

# The DFlash2 drafter the setup offers instead of drafting with the model's MTP block (--dflash): a small block drafter
# made for GLM-5.3-Flash (any of the quants above), pinned to the revision it was measured with and verified.
DFLASH = {"repo": "Anbeeld/GLM-5.3-Flash-DFlash2-GGUF", "revision": "f3569acb7f9cee95e66d24442d75536eb00ab842",
          "file": "GLM-5.3-Flash-DFlash2-Q4_K_M.gguf", "bytes": 697017248,
          "sha256": "f4158ffb805b26c4fe439669c2009908a80ea89e1576ecea4d03eaded18f017c",
          "license": "CC BY-NC-ND 4.0"}   # (the repo's: non-commercial use only, shown wherever it is offered)
DRAFTER = {**DRAFTER, "dflash2": DFLASH}
