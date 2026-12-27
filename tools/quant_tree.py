"""tools/quant_tree.py - D-068's tree (PLAN-all-quants-setup-141, ref/D-068.md): the offer every family's quant
menu shows, as a tree.

The front list per model: 2-4 curated picks from the table below (one plain reason each), our recommendation for
this PC first and marked; under them one branch per quant maker (unsloth, ISTA-DASLab, the model's own maker,
Maya, others we have) with its number of files.  Opening a branch shows ALL of its files, smallest to largest:
the size, the publisher's score where there is one, the fit in a word (all on the cards / part in RAM / does not
fit); "back" returns.  The same tree is what the text menu, the TUI and the Models page's download list render -
this module builds it once (build()) and every surface reads the same structure.

The curated picks and the recommendation come from the one table per family (TABLES below), the reason beside
each pick, judged on fit + measured speed/quality, never on who made it.  Maya is a maker like the others: no
preference, no warning, no hiding - its files are in the family tables already (the "own" branches).

A file that runs only on the slow path says so (state "slow path only"); one that cannot run on this PC's backend
is listed as "not supported yet", not selectable, never hidden (PLAN item 2).  A file too large is not refused
here - the menu's too-big warning and answer are the flows' own (D-020 / D-041), and fit_word() gives the word.

The recommendation per hardware does not change in this job (PLAN item 3): TABLES' "rec" is the setup's own
default for each family, per hardware class where the setup already has one.  Where a catalog entry suggests a
better file for a PC, that goes in REPORT-all-quants-setup-141.md, not here.

CPU only: no GPU, no engine, no download.  The catalogs are part 1's data (tools/<dir>/all_quants*.json); the
tree reads them and adds nothing of its own but the curated tables.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------------------------------------------ the catalogs
# One catalog per model (DeepSeek's two models get one file each, as the setup serves them as two models).
CATALOGS = {
    "glm": "tools/glm/all_quants.json",
    "qfn": "tools/qfn/all_quants.json",
    "qwen4": "tools/qwen4/all_quants.json",
    "ds4-1017": "tools/ds4/all_quants_1017.json",
    "ds4-1214": "tools/ds4/all_quants_1214.json",
    "mm3": "tools/mm3/all_quants.json",
    "ik2": "tools/ik2/all_quants.json",
    "glimmer": "tools/glimmer/all_quants.json",
    "nemochonk": "tools/nemochonk/all_quants.json",
}

# The family each model rides (the setup's family names), for the flows' own tables.
FAMILY_OF = {"glm": "glm", "qfn": "qfn", "qwen4": "qwen4", "ds4-1017": "deepseek", "ds4-1214": "deepseek",
             "mm3": "minimax", "ik2": "ik2", "glimmer": "glimmer", "nemochonk": "nemochonk"}

# The makers, in the branch order the plan names (Ken 12-24): unsloth, ISTA-DASLab, then the model's own maker,
# Maya and the others the family's own tables carry (TABLES' "own", in its order).
MAKER_ORDER = ("unsloth", "ISTA-DASLab")

_cache: dict = {}


def catalog_path(model_id: str, catalog_dir: str | Path | None = None) -> Path:
    """The model's catalog's path (catalog_dir: a test's fake catalog's folder, for the whole tree)."""
    if catalog_dir is not None:
        return Path(catalog_dir) / f"all_quants_{model_id}.json" if model_id != "glm" else \
            Path(catalog_dir) / "all_quants.json"
    return ROOT / CATALOGS[model_id]


def load(model_id: str, catalog_dir: str | Path | None = None) -> dict:
    """The model's catalog, parsed (None when there is no catalog for it - Hy4, Ling, ERNIE are out of D-068's
    reach: part 1's report, "Scope").  catalog_dir: a fake catalog's folder (the tests')."""
    key = (model_id, str(catalog_dir))
    if key not in _cache:
        p = catalog_path(model_id, catalog_dir)
        try:
            _cache[key] = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _cache[key] = None
    return _cache[key]


def clear_cache() -> None:
    _cache.clear()


# ------------------------------------------------------------------------------------------------ the curated tables
# One table per family (PLAN item 1: "the curated picks and the recommendation come from one table per family
# with the reason beside each pick, judged on fit + measured speed/quality, never on who made it").
#   picks: 2-4 curated picks, (leaf, the plain reason).  A leaf is a catalog key ("unsloth/<repo>:<quant>"), a
#          catalog leaf by "publisher:<quant>" or "<quant>" (resolve() takes any of the three), or one of the
#          family's own quants (its "own" branch's keys - the setup's existing offers, unchanged).
#   rec:   the recommendation per hardware class ("16gb" / "24gb" / "2x24gb" / "4xt4" / "any").  Unchanged in
#          this job (PLAN item 3): each family's setup default - the measured one the setup already recommends.
#          "flow": the family's own recommendation logic marks it (GLM: Maya-S24 on cards of 24 GB or less,
#          else the largest GGUF that fits - choose_model's own rules, unchanged); build() takes the flow's
#          leaf as rec and the tree marks that.
#   own:   the family's own offers as maker branches, in the menu's order: (maker, [(leaf, shown, gb, blurb)]).
#          gb None: the setup tells the size at its start (as the Models page does).  These are the setup's
#          existing quants - Maya's and the others' - offered unchanged; the tree adds nothing to them.
#   companions: the companion roles that come with a catalog pick (PLAN item 4: "the matching mmproj / MTP /
#          Engram files come with the pick"), by the family's own needs: "mmproj" where the family serves
#          pictures, "mtp" where its drafting is the model's MTP block, "table" where the engine reads the
#          n-gram / Engram tables beside the model (an entry whose note says its build needs one).
TABLES = {
    "glm": {
        "name": "GLM-5.3-Flash",
        "picks": [
            ("Maya-S-v2-IQ2_XXS", "the setup's measured default: 96.5 GB holds most of the model in memory, the "
                                  "MTP drafting block comes with it"),
            ("unsloth:UD-Q2_K_XL", "109 GB: the K-build's measured quality, the same reach as the default"),
            # (the UD-IQ ladder stays off the picks like the rest of the tree: families/glm.py's UNLISTED,
            #  PLAN-glm-unsloth-prep A4 - never offered, never recommended until part B passes)
        ],
        "rec": "flow",
        "own": [
            ("Maya", [
                ("Maya-S-v2-IQ2_XXS", "Maya-S v2 (IQ2_XXS)", 96.5, "the compact quant the setup measures with: "
                                                                    "error-feedback-rounded IQ2_XXS gate/up, Q6_K "
                            "attention, the MTP block"),
                ("Maya-S24", "Maya-S24", 94.7, "Maya-S with Q4_K attention: about 1.5 GB less that stays on the "
                                               "card - decode about 14% faster on cards of 24 GB or less"),
                ("Maya-XS-IQ1_S", "Maya-XS (IQ1_S)", 73.4, "the smallest GLM quant, for PCs with 64 GB of RAM and "
                                   "a 24 GB card"),
                ("Maya-M", "Maya-M", 116.0, "the larger quant: IQ2_S gate/up, IQ3_XXS down"),
                ("Maya-M-Derisked", "Maya-M-Derisked", 116.0, "Maya-M with a directional weight edit that reduces "
                                   "blank refusals (Blackfrost_AI's)"),
                ("Maya-L", "Maya-L", 156.3, "the largest of these quants: IQ3_S gate/up"),
            ]),
            ("turboderp", [
                ("EXL3-3.05bpw", "EXL3 3.05 bpw", 125.3, "turboderp's EXL3 quant at 3.05 bits per weight "
                                   "(exllamav3's trellis format)"),
                ("EXL3-4.05bpw", "EXL3 4.05 bpw", 165.2, "turboderp's EXL3 quant at 4.05 bits per weight"),
                ("EXL3-sc_4.10bpw", "EXL3 self-calibrated 4.10 bpw", 167.8, "turboderp's self-calibrated EXL3 "
                                   "quant at 4.10 bits per weight"),
            ]),
        ],
        "alias": {},
        "companions": [],
    },
    "qfn": {
        "name": "Qwen3.8-Flash-Next",
        "picks": [
            ("ud-q4_k_xl", "the setup's measured default on every PC; 111 GB"),
            ("ISTA-DASLab:IQ3_S", "the publisher's own score: task avg 93.26 against the base's 93.12, 84 GB - "
                                  "the most quality per GB in the catalog"),
            ("unsloth:UD-Q4_K_XL", "111 GB: unsloth's K-build at the catalog's pinned revision, the closest "
                                   "runnable file to the original here"),
            ("unsloth:UD-IQ3_XXS", "84 GB, runs on NVIDIA, AMD and the Mac alike"),
        ],
        "rec": {"any": "ud-q4_k_xl"},
        "own": [
            ("Maya", [("ud-q4_k_xl", "UD-Q4_K_XL", 111.3, "the Strata-recommended quant the setup measures with "
                                    "(the setup's own pin; the catalog's UD-Q4_K_XL is the repo's newer publish)")]),
            ("Blackfrost-AI", [("cyber-frost-q5_k_m", "CYBER-FROST-3.8-PS", 112.5,
                                "Blackfrost-AI's fine-tune CYBER-FROST-3.8-PS as one GGUF: the routed experts in "
                                "Q5_K (gate/up) / IQ4_NL (down), the n-gram table IQ4_NL, its MTP (NextN) block "
                                "inside (the drafter is built from it)")]),
        ],
        "alias": {
            "unsloth/Qwen3.8-Flash-Next-GGUF:Q8_0": "q8_0",
            "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S": "gsq-iq3_s",
            "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF:IQ1_M": "gsq-coder-iq1_m",
        },
        "companions": ["mmproj", "mtp"],
    },
    "qwen4": {
        "name": "Qwen4-35B-A3B",
        "picks": [
            ("ud-iq3_xxs", "the setup's measured default: 29 GB, the whole model in a 32 GB PC"),
            ("ISTA-DASLab:IQ3_XXS", "the publisher's own score: 100.2% of base, 15.5 GB - the best score per GB "
                                    "in the catalog"),
            ("unsloth:UD-Q4_K_XL", "36 GB: unsloth's K-build, closer to the original"),
            ("unsloth:Q8_0", "60 GB: the closest runnable file to the original here"),
        ],
        "rec": {"any": "ud-iq3_xxs"},
        "own": [
            ("ggml-org", [("q8_0", "Q8_0 (ggml-org)", 49.0, "ggml-org's Q8_0: the setup's most accurate pack - "
                                "the n-gram table rides inside a shard (read from RAM, never VRAM), the MTP "
                                "drafter is a file of its own")]),
        ],
        "alias": {
            "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ1_M": "ud-iq1_m",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ1_S": "ud-iq1_s",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_M": "ud-iq2_m",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_S": "ud-iq2_s",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XS": "ud-iq2_xs",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS": "ud-iq2_xxs",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_S": "ud-iq3_s",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_XXS": "ud-iq3_xxs",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_NL": "ud-iq4_nl",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS": "ud-iq4_xs",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-Q2_K_XL": "ud-q2_k_xl",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-Q3_K_XL": "ud-q3_k_xl",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M": "ud-q4_k_m",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_S": "ud-q4_k_s",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL": "ud-q4_k_xl",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-Q5_K_M": "ud-q5_k_m",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-Q5_K_S": "ud-q5_k_s",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-Q5_K_XL": "ud-q5_k_xl",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K": "ud-q6_k",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K_XL": "ud-q6_k_xl",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL": "ud-q8_k_xl",
        },
        "companions": ["mmproj", "mtp"],
    },
    "ds4-1017": {
        "name": "DeepSeek-V4.1-Flash-1017",
        "picks": [
            ("gguf-q8", "the setup's measured default: unsloth's GGUF at Q8, KLD 0.047 against the original"),
            ("ISTA-DASLab:IQ2_XXS", "the publisher's own score: 100.0% of base (93.54), 138 GB - a 2-card PC holds "
                                    "it whole"),
            ("ISTA-DASLab:IQ1_M", "121 GB: the publisher's 98.7% of base at the smallest size the engine runs"),
            ("unsloth:UD-Q2_K_XL", "335 GB: unsloth's K-build, the most quality per card of its builds here"),
        ],
        "rec": {"any": "gguf-q8"},
        "own": [
            ("Maya", [
                ("maya-s", "Maya-S", None, "the Maya GGUF quant: experts in 2-3 bits, the most of it in memory"),
                ("maya-m", "Maya-M", None, "the larger Maya GGUF quant: experts in 3.4 bits, closer to the original"),
                ("maya-xs", "Maya-XS", None, "the smallest GGUF quant: experts in ~1.6 bits, the whole model in a "
                                  "128 GB PC's memory"),
            ]),
            ("orcarouter", [
                ("abliterated-128g", "Abliterated 128G", None, "orcarouter's model with its refusals removed: "
                 "experts ~1.6 bits; a gated repo - your Hugging Face token"),
                ("abliterated-256g", "Abliterated 256G", None, "orcarouter's model with its refusals removed: "
                 "experts 2.5-4.25 bits by layer; a gated repo - your Hugging Face token"),
            ]),
            ("LibertAIDAI", [
                ("exl3", "EXL3", None, "LibertAIDAI's quant, with the DSpark drafter and the vision tower"),
            ]),
        ],
        "alias": {
            "unsloth/DeepSeek-V4.1-Flash-1017-GGUF:UD-IQ1_S": "gguf-iq1_s",
            "unsloth/DeepSeek-V4.1-Flash-1017-GGUF:UD-IQ1_M": "gguf-iq1_m",
            "unsloth/DeepSeek-V4.1-Flash-1017-GGUF:UD-IQ2_XXS": "gguf-iq2_xxs",
            "unsloth/DeepSeek-V4.1-Flash-1017-GGUF:UD-Q2_K_XL": "gguf-q2_k_xl",
            "unsloth/DeepSeek-V4.1-Flash-1017-GGUF:UD-IQ3_XXS": "gguf-iq3_xxs",
            "unsloth/DeepSeek-V4.1-Flash-1017-GGUF:UD-IQ3_S": "gguf-iq3_s",
            "unsloth/DeepSeek-V4.1-Flash-1017-GGUF:UD-Q3_K_XL": "gguf-q3_k_xl",
            "unsloth/DeepSeek-V4.1-Flash-1017-GGUF:UD-Q4_K_XL": "gguf-q4",
            "unsloth/DeepSeek-V4.1-Flash-1017-GGUF:UD-Q8_K_XL": "gguf-q8",
        },
        # (the Engram table is per-entry, not a family constant: every ISTA 1017 build's note points at
        #  companions.table - its shards run to -of-00006 and the repo carries five - so fetch_plan's note
        #  detection adds it; 1214's repo is complete (5-of-5, no note) and gets no table)
        "companions": ["mmproj"],
    },
    "ds4-1214": {
        "name": "DeepSeek-V4.1-Flash-1214",
        "picks": [
            ("gguf-iq2_xxs", "the setup's measured default for 1214: unsloth's UD-IQ2_XXS, the one quant its own "
                             "manifest section pins"),
            ("ISTA-DASLab:IQ2_XXS", "the publisher's own score: 99.7% of base (93.52), 139 GB - a 2-card PC holds "
                                    "it whole"),
            ("ISTA-DASLab:IQ1_M", "121 GB: the publisher's 100.2% of base at the smallest size the engine runs"),
            ("unsloth:UD-Q2_K_XL", "335 GB: unsloth's K-build, the most quality per card of its builds here"),
        ],
        "rec": {"any": "gguf-iq2_xxs"},
        "own": [
            ("Maya", [
                ("maya-s", "Maya-S", None, "the Maya GGUF quant: experts in 2-3 bits, the most of it in memory"),
                ("maya-m", "Maya-M", None, "the larger Maya GGUF quant: experts in 3.4 bits, closer to the original"),
                ("maya-xs", "Maya-XS", None, "the smallest GGUF quant: experts in ~1.6 bits, the whole model in a "
                                  "128 GB PC's memory"),
            ]),
            ("orcarouter", [
                ("abliterated-128g", "Abliterated 128G", None, "orcarouter's model with its refusals removed: "
                 "experts ~1.6 bits; a gated repo - your Hugging Face token"),
                ("abliterated-256g", "Abliterated 256G", None, "orcarouter's model with its refusals removed: "
                 "experts 2.5-4.25 bits by layer; a gated repo - your Hugging Face token"),
            ]),
            ("LibertAIDAI", [
                ("exl3", "EXL3", None, "LibertAIDAI's quant, with the DSpark drafter and the vision tower"),
            ]),
        ],
        "alias": {
            "unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-IQ2_XXS": "gguf-iq2_xxs",
        },
        # (1214's ISTA repo is complete - 5-of-5 shards, no note pointing at a shared table - so no table
        #  companion; fetch_plan's note detection would add one only if an entry's note said so)
        "companions": ["mmproj"],
    },
    "mm3": {
        "name": "MiniMax-M3.1-Flash",
        "picks": [
            ("exl3", "the setup's measured default: Mia-AiLab's quant with the vision tower and DSpark drafting"),
            ("unsloth:UD-IQ2_XXS", "135 GB: runs on any NVIDIA or AMD GPU, the smallest runnable file in the "
                                   "catalog"),
            ("unsloth:UD-Q2_K_XL", "144 GB: unsloth's K-build, a step closer to the original"),
            ("unsloth:UD-IQ3_XXS", "160 GB: the catalog's best quality that runs everywhere"),
        ],
        "rec": {"any": "exl3"},
        "own": [
            ("Mia-AiLab", [("exl3", "EXL3 (Mia-AiLab)", None, "the quant the setup measures with: pictures and "
                                                               "DSpark drafting")]),
            ("Maya", [
                ("gguf-xs", "GGUF XS", None, "the Maya GGUF quant: experts in ~1.6 bits, the whole model in a "
                                  "128 GB PC's memory (offered once published)"),
                ("gguf-s", "GGUF S", None, "the Maya GGUF quant: experts in ~2.1 bits (offered once published)"),
            ]),
        ],
        "alias": {},
        "companions": ["mmproj"],
    },
    "ik2": {
        "name": "Inkling-2-Mini",
        "picks": [
            ("ud-q4_k_xl", "the setup's measured default: 18 GB, measured on the 4x T4 layout"),
            ("ISTA-DASLab:IQ3_S", "the publisher's own score: 99.2% of base, 11 GB"),
            ("unsloth:UD-IQ3_XXS", "12 GB: unsloth's measured KLD 0.0269, 94.7% same top token"),
            ("unsloth:UD-Q4_K_XL", "18 GB: unsloth's measured KLD 0.0107, 98.0% same top token"),
        ],
        "rec": {"any": "ud-q4_k_xl"},
        "own": [
            ("Maya", [("ud-q4_k_xl", "UD-Q4_K_XL", 17.6, "the quant the setup measures with (the setup's own pin; "
                                   "the catalog's UD-Q4_K_XL is the repo's newer publish)")]),
            ("Strata", [
                ("strata-sq-20", "Strata SQ 2.0", None, "Strata's pack, the setup's own pin"),
                ("strata-sq-15", "Strata SQ 1.5", None, "Strata's pack, the setup's own pin"),
                ("strata-sq-10", "Strata SQ 1.0", None, "Strata's pack, the setup's own pin"),
            ]),
        ],
        "alias": {},
        "companions": ["mmproj"],
    },
    "glimmer": {
        "name": "Muse-Glimmer-1.5-30B",
        "picks": [
            ("int4_q4_k", "the setup's default: Meta's trained INT4 recipe, 12 GB with the DFlash-2 drafter"),
            ("q8_0", "30 GB: ggml-org's Q8_0, the closest runnable file to the original here"),
            ("unsloth:UD-IQ4_XS", "16 GB: unsloth's build, a step below Q4_K in size"),
            ("unsloth:UD-Q5_K_XL", "22 GB: unsloth's K-build, closer to the original"),
        ],
        "rec": {"any": "int4_q4_k"},
        "own": [
            ("Meta", [("int4_q4_k", "INT4 Q4_K (Meta)", 15.7, "Meta's trained INT4 recipe - the setup's default")]),
            ("ggml-org", [("q8_0", "Q8_0 (ggml-org)", 29.6, "ggml-org's Q8_0"),
                          ("q4_k_m", "Q4_K_M (ggml-org)", 19.2, "ggml-org's Q4_K_M")]),
        ],
        "alias": {
            "unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q5_K_M": "ud_q5_k_m",
            "unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q5_K_XL": "ud_q5_k_xl",
            "unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q6_K_XL": "ud_q6_k_xl",
        },
        "companions": [],
    },
    "nemochonk": {
        "name": "NemoChonk-Nano-95B-A7B-Preview",
        "picks": [
            ("q2_k", "the setup's default: Q2_K with the MXFP4 table, 27 GB with the MTP head"),
            ("unsloth:UD-Q3_K_XL", "50 GB: unsloth's K-build, the closest runnable file to the original here"),
            ("unsloth:UD-Q2_K_XL", "38 GB: unsloth's K-build, a step below"),
            ("ISTA-DASLab:IQ3_S", "the publisher's own score: 99.9% of base, 40 GB"),
        ],
        "rec": {"any": "q2_k"},
        "own": [
            ("ggml-org", [("q2_k", "Q2_K + MXFP4 (ggml-org)", 44.2, "the setup's default pack"),
                          ("mxfp4", "MXFP4 (ggml-org)", 53.4, "ggml-org's MXFP4 pack")]),
        ],
        "alias": {
            "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-Q2_K_XL": "ud_q2_k_xl",
            "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-Q3_K_XL": "ud_q3_k_xl",
            "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-Q8_K_XL": "ud_q8_k_xl",
        },
        "companions": ["mtp"],
    },
}


def table(model_id: str) -> dict | None:
    """The model's curated table, or None when it has no catalog (no tree for it)."""
    return TABLES.get(model_id)


def unlisted(model_id: str) -> frozenset:
    """The quant names the family's descriptor holds off the setup's screen (empty where it holds none).  GLM's is
    families/glm.py's UNLISTED (PLAN-glm-unsloth-prep A4: the four UD quants stay off the setup's screen until part
    B's runs pass - never offered, never recommended; downloadable by --model / --quant name, verified by sha256 like
    every entry).  The flat menu honours the hold (saguaro.py's choose_model filters the same tuple out of its
    candidates); the tree honours it the same way: no pick, no branch file, no recommendation names them.  Read from
    the family descriptor - the one source - never copied here."""
    if model_id != "glm":
        return frozenset()
    try:
        from families.glm import UNLISTED
    except ModuleNotFoundError:                      # (the tree module imported with tools/ only on the path)
        import sys
        if str(ROOT) not in sys.path:
            sys.path.append(str(ROOT))
        from families.glm import UNLISTED
    return frozenset(UNLISTED)


def model_id_of(family: str, quant: str | None = None) -> str | None:
    """The tree's model id for a setup family (and, for DeepSeek, its version): None when the family has no
    catalog (Hy4, Ling, ERNIE)."""
    if family == "deepseek":
        v = str(quant or "")
        if "1017" in v:
            return "ds4-1017"
        if "1214" in v:
            return "ds4-1214"
        return None                       # (the version comes from --ds4-quant / the model question; the tree
    return family if family in TABLES else None    #  is per model, as the setup serves them)


# ------------------------------------------------------------------------------------------------ the hardware
def pc_bytes(pc: dict | None) -> tuple:
    """(VRAM bytes, RAM bytes) of a PC: the setup's pc dict ("gpus" with vram_gb) or the tests' plain one
    ("vram_gb" / "ram_gb").  (0, 0) when the PC is unknown - no fit word then."""
    if not pc:
        return 0.0, 0.0
    if "gpus" in pc:
        vram = sum(float(g.get("vram_gb") or 0.0) for g in pc.get("gpus") or [])
        ram = float(pc.get("ram_gb") or 0.0)
        if not ram:
            try:
                import setup as S
                ram = S.mem_gb()[0]
            except Exception:  # noqa: BLE001 - no reading: the fit word stays out
                ram = 0.0
        return vram * (1 << 30), ram * (1 << 30)
    return float(pc.get("vram_gb") or 0.0) * (1 << 30), float(pc.get("ram_gb") or 0.0) * (1 << 30)


def hardware_class(pc: dict | None) -> str:
    """The plan's four PCs and "other": 1x 16 GB, 1x 24 GB, 2x 24 GB, 4x T4 - by the cards' count and size."""
    if not pc:
        return "other"
    cards = pc.get("gpus")
    if cards is None:
        vram = float(pc.get("vram_gb") or 0.0)
        n = 1
    else:
        cards = [g for g in cards if g.get("vram_gb")]
        n = len(cards)
        vram = sum(float(g.get("vram_gb") or 0.0) for g in cards)
    if n == 0:
        return "other"
    per = vram / n
    if n == 4 and per < 20:
        return "4xt4"
    if n == 2 and per >= 20:
        return "2x24gb"
    if n == 1 and 20 <= per < 28:
        return "24gb"
    if n == 1 and per < 20:
        return "16gb"
    return "other"


def recommend(model_id: str, pc: dict | None, rec: str | None = None) -> str | None:
    """The recommended leaf for this PC: an explicit rec - the family flow's own pick, read by tree_rec (REVIEW-RESULT
    F2's one-source principle, extended to every family: the tree's mark and the model question's answer are one
    computation, they cannot drift) - marks the front list for any table; else the table's per-hardware rec, else
    its "any" (PLAN item 3: unchanged in this job - the setup's own default).  A "flow" table with no rec given marks
    nothing (the caller reads the flow's own)."""
    t = table(model_id)
    if not t:
        return None
    if rec is not None:
        return rec
    rt = t.get("rec")
    if rt == "flow":
        return None
    if not isinstance(rt, dict):
        return None
    return rt.get(hardware_class(pc)) or rt.get("any")


def fit_word(gb: float, pc: dict | None) -> str:
    """The fit in a word (PLAN item 1): all on the cards / part in RAM / does not fit - and "" when the PC is
    unknown (no word then, never a guess)."""
    vram, ram = pc_bytes(pc)
    if not vram and not ram:
        return ""
    need = gb * 1e9
    if need <= vram:
        return "all on the cards"
    if need <= vram + ram:
        return "part in RAM"
    return "does not fit"


# ------------------------------------------------------------------------------------------------ the states
def state_of(entry: dict, backend: str | None) -> tuple:
    """(state, why) for a catalog entry on this PC's backend (PLAN item 2):
      ("", "")                    - it runs (the entry's verdict for the backend is "yes");
      ("slow path only", why)     - the fast path refuses but the engine's second path may take it (GLM's
                                    SAGUARO_GLM_SLOW=1 reference; the catalog's own note says so, unverified);
      ("not supported yet", why)  - a type the engine's gate does not name for this backend: listed, never
                                    hidden, not selectable;
      ("unknown", why)            - the catalog did not read this backend's gate in its run."""
    runs = entry.get("runs") or {}
    verdict = runs.get(backend) if backend else None
    why = ""
    for line in entry.get("runs_why") or []:
        if line.startswith(f"{backend}:"):
            why = line.split(":", 1)[1].strip()
            break
    if verdict == "yes":
        return "", ""
    if verdict == "no":
        note = entry.get("note") or ""
        if "SAGUARO_GLM_SLOW" in note or "reference path" in note:
            return "slow path only", why or ("the fast path refuses it; the engine's reference path "
                                             "(SAGUARO_GLM_SLOW=1) may take it - not verified on hardware")
        return "not supported yet", why
    return "unknown", why or ("this backend's gate was not read in the catalog's run")


# ------------------------------------------------------------------------------------------------ the tree
class File:
    """One file in a branch: a catalog entry (kind "catalog") or the family's own quant (kind "own")."""

    def __init__(self, kind: str, leaf: str, shown: str, gb: float | None, maker: str,
                 score: str | None = None, state: str = "", why: str = "", note: str = ""):
        self.kind, self.leaf, self.shown, self.gb = kind, leaf, shown, gb
        self.maker, self.score, self.state, self.why, self.note = maker, score, state, why, note
        self.rec = False

    @property
    def selectable(self) -> bool:
        return self.state != "not supported yet"

    def row(self, pc: dict | None) -> tuple:
        """The choose() row: (shown, the size note, the about)."""
        size = "" if self.gb is None else f"{self.gb:.1f} GB"
        fit = fit_word(self.gb, pc) if self.gb is not None else ""
        bits = [b for b in (self.score, fit, self.state) if b]
        about = " - ".join(bits) if bits else (self.note or "")
        if self.why and self.state in ("not supported yet", "slow path only"):
            about = (about + " - " if about else "") + self.why
        return (self.shown, size or None, about or self.note)


class Branch:
    """One quant maker's branch: its files, smallest to largest (PLAN item 1)."""

    def __init__(self, maker: str, files: list):
        self.maker = maker
        self.files = sorted(files, key=lambda f: (f.gb is None, f.gb if f.gb is not None else 0.0, f.shown))

    @property
    def count(self) -> int:
        return len(self.files)


class Tree:
    """One model's tree for one PC: the front list (the curated picks, the recommendation marked) and the
    maker branches.  built by build(); the text menu, the TUI and the Models page read it."""

    def __init__(self, model_id: str, pc: dict | None, backend: str | None, catalog: dict, rec: str | None = None):
        self.model_id, self.pc, self.backend = model_id, pc, backend
        self.catalog = catalog
        self.name = (table(model_id) or {}).get("name") or catalog.get("model") or model_id
        t = table(model_id) or {}
        self.rec_leaf = recommend(model_id, pc, rec)
        self.front: list = []
        for leaf, reason in t.get("picks") or []:
            f = self._file_of(leaf, None)
            if f is None:
                continue
            f.note = reason
            self.front.append(f)
        if self.rec_leaf and self.rec_leaf not in {f.leaf for f in self.front}:
            f = self._file_of(self.rec_leaf, None)
            if f is not None:
                f.note = (f.note + " - " if f.note else "") + "the setup's measured default"
                self.front.insert(0, f)
        for f in self.front:                       # (the recommendation first and marked, PLAN item 1)
            f.rec = f.leaf == self.rec_leaf
        self.front.sort(key=lambda f: not f.rec)
        self.branches: list = []
        by_maker: dict = {}
        alias = t.get("alias") or {}
        held = unlisted(model_id)
        for key, entry in (catalog.get("quants") or {}).items():
            if _quant_of_key(key) in held:           # (A4: the family's held quants stay off the tree's screen -
                continue                             #  never offered, never recommended, as in the flat menu)
            maker = entry.get("publisher") or "other"
            if key in alias:                    # (the same file the setup already downloads by its own key -
                f = File("alias", alias[key], _quant_of_key(key), entry.get("gb"),   #  verified: the bytes match
                         maker, entry.get("score"), *state_of(entry, backend))       #  (the tables' "alias"))
            else:
                f = File("catalog", key, _quant_of_key(key), entry.get("gb"),
                         maker, entry.get("score"), *state_of(entry, backend))
            by_maker.setdefault(maker, []).append(f)
        for maker, own in t.get("own") or []:
            by_maker.setdefault(maker, []).extend(
                File("own", leaf, shown, gb, maker, note=blurb) for leaf, shown, gb, blurb in own)
        order = {m: i for i, m in enumerate(MAKER_ORDER)}
        own_order = {m: i for i, (m, _files) in enumerate(t.get("own") or [])}
        self.branches = [Branch(m, fs) for m, fs in sorted(
            by_maker.items(),
            key=lambda kv: (order.get(kv[0], len(order)), own_order.get(kv[0], 0), kv[0])) if fs]

    def _file_of(self, leaf: str, maker: str | None) -> File | None:
        """A curated table's leaf as a File: the family's own quant, a catalog entry the table's alias maps to
        a flow key (the same file the setup already downloads by that key), or a catalog entry of its own."""
        t = table(self.model_id) or {}
        alias = t.get("alias") or {}
        for maker2, own in t.get("own") or []:
            for leaf2, shown, gb, blurb in own:
                if leaf2 == leaf:
                    return File("own", leaf2, shown, gb, maker2, note=blurb)
        for cat_key, flow_key in alias.items():
            if flow_key == leaf:
                entry = (self.catalog.get("quants") or {}).get(cat_key) or {}
                return File("alias", flow_key, _quant_of_key(cat_key), entry.get("gb"),
                            entry.get("publisher") or "other", entry.get("score"),
                            *state_of(entry, self.backend))
        held = unlisted(self.model_id)
        for key, entry in (self.catalog.get("quants") or {}).items():
            if key == leaf or _matches(key, leaf):
                if _quant_of_key(key) in held:       # (A4's hold: a held quant is no file here, pick or rec)
                    return None
                if key in alias:
                    return self._file_of(alias[key], None)
                return File("catalog", key, _quant_of_key(key), entry.get("gb"),
                            entry.get("publisher") or "other", entry.get("score"), *state_of(entry, self.backend))
        return None

    def branch(self, maker: str) -> Branch | None:
        for b in self.branches:
            if b.maker == maker:
                return b
        return None


def _matches(key: str, spec: str) -> bool:
    """Whether a catalog key answers a --quant-style spec: the whole key, "publisher:<quant>" or "<quant>"
    (case-folded, the only folding - quant names keep their case in the leaf)."""
    spec = spec.strip()
    if key.lower() == spec.lower():
        return True
    parts = key.split(":")
    if len(parts) == 2:
        repo, quant = parts
        if spec.lower() == f"{repo.split('/')[0].lower()}:{quant.lower()}":
            return True
        if spec.lower() == quant.lower():
            return True
    return False


def build(model_id: str, pc: dict | None = None, backend: str | None = None,
          catalog_dir: str | Path | None = None, rec: str | None = None) -> Tree | None:
    """The model's tree for this PC, or None when it has no catalog.  backend: the PC's engine backend (the
    catalog's verdicts are per backend); None: the front list only, no state words.  rec: the flow's own
    recommendation, for the tables whose rec is "flow" (GLM)."""
    catalog = load(model_id, catalog_dir)
    if catalog is None:
        return None
    if backend is None and pc and pc.get("backend"):
        backend = pc["backend"]
    return Tree(model_id, pc, backend, catalog, rec)


# ------------------------------------------------------------------------------------------------ the leaves
def resolve(model_id: str, spec: str, catalog_dir: str | Path | None = None) -> str | None:
    """--quant's leaf, as the tree knows it: a catalog key, "publisher:<quant>", "<quant>" or one of the
    family's own quants.  A catalog key the table's alias maps to a flow key answers as that flow key (the
    same file the setup already downloads by it).  None when no file answers it."""
    catalog = load(model_id, catalog_dir)
    t = table(model_id) or {}
    alias = t.get("alias") or {}
    for _maker, own in t.get("own") or []:            # (an exact own key or flow key wins over a fuzzy
        for leaf, _shown, _gb, _blurb in own:         #  catalog match: the setup's own file, not the repo's
            if leaf == spec:                          #  newer publish of a near-named one)
                return leaf
    for flow_key in alias.values():
        if flow_key == spec:
            return flow_key
    if catalog:
        hits = [k for k in (catalog.get("quants") or {}) if _matches(k, spec)]
        if len(hits) == 1:
            return alias.get(hits[0], hits[0])
        if len(hits) > 1:
            resolved = {alias.get(k, k) for k in hits}
            return resolved.pop() if len(resolved) == 1 else None   # (ambiguous: the caller lists what matches)
    return None


def matches(model_id: str, spec: str, catalog_dir: str | Path | None = None) -> list:
    """Every leaf a --quant-style spec could name (for a refusal that lists them): the flow keys the catalog's
    aliases answer as, the catalog keys of their own, and the family's own quants."""
    out = []
    catalog = load(model_id, catalog_dir)
    t = table(model_id) or {}
    alias = t.get("alias") or {}
    if catalog:
        for k in (catalog.get("quants") or {}):
            if _matches(k, spec):
                leaf = alias.get(k, k)
                if leaf not in out:
                    out.append(leaf)
    for flow_key in alias.values():
        if flow_key == spec and flow_key not in out:
            out.append(flow_key)
    for _maker, own in t.get("own") or []:
        for leaf, _shown, _gb, _blurb in own:
            if (leaf == spec or _matches(leaf, spec)) and leaf not in out:
                out.append(leaf)
    return out


# ------------------------------------------------------------------------------------------------ the fetch plan
def fetch_plan(model_id: str, leaf: str, catalog_dir: str | Path | None = None) -> dict | None:
    """What downloading the leaf means (PLAN item 4): {repo, revision, folder, files: [{path, size, sha256,
    role}], companions: [the same, for the roles the family's table says come with the pick], total_gb}.
    The companion files are the catalog's own pins - mmproj / MTP / Engram-table picks by the family's need
    (the table's "companions": mmproj where pictures are served, mtp where drafting is the MTP block, table
    where an entry's build needs the shared table beside the model).  None for an own quant (the family's own
    flow downloads it, unchanged)."""
    catalog = load(model_id, catalog_dir)
    if not catalog:
        return None
    t = table(model_id) or {}
    alias = t.get("alias") or {}
    for _maker, own in t.get("own") or []:            # (an own quant: the family's own flow downloads it - never
        for own_leaf, _shown, _gb, _blurb in own:     #  the catalog's near-named file of a moved repo instead)
            if own_leaf == leaf:
                return None
    key = leaf
    if key not in (catalog.get("quants") or {}):       # (a flow key or a --quant-style spec: the catalog key
        hits = [k for k in (catalog.get("quants") or {}) if _matches(k, key)]   #  behind it, if any)
        if len(hits) == 1:
            key = hits[0]
        else:
            for cat_key, fk in alias.items():
                if fk == key:
                    key = cat_key
                    break
            else:
                return None
    entry = (catalog.get("quants") or {}).get(key)
    if entry is None or key in alias:
        return None                    # (an own quant, or the same file the setup already downloads by its own
    files = [{"path": p, "size": v[0], "sha256": v[1], "role": "model"}   #  key - the family's flow has it)
             for p, v in sorted((entry.get("files") or {}).items())]
    companions = []
    roles = list(t.get("companions") or [])
    note = entry.get("note") or ""
    if "companions" in note and '"table"' in note and "table" not in roles:
        roles.append("table")                 # (the entry's build runs past the repo's shards: its note points
    for role in roles:                        #  at the shared table, published once - companions.table)
        block = (catalog.get("companions") or {}).get(role) or {}
        paths = {"mmproj": _mmproj_paths, "mtp": _mtp_paths,
                 "table": lambda b: _table_paths(b, entry)}.get(role, lambda b: list(b.get("files") or {}))(block)
        for p in sorted(paths):
            v = (block.get("files") or {}).get(p)
            if v is None:
                continue
            companions.append({"path": p, "size": v[0], "sha256": v[1], "role": role})
    total = sum(f["size"] for f in files) + sum(c["size"] for c in companions)
    return {"repo": entry["repo"], "revision": entry["revision"], "folder": entry.get("folder", ""),
            "quant": _quant_of_key(leaf), "files": files, "companions": companions, "total_gb": total / 1e9}


def _pick_one(paths: list, prefer) -> list:
    """One of the catalog's companion files for a role: prefer's first true goes first (a callable per path),
    then the shortest path - the one file a pick carries (mmproj and the MTP block: one each, never the repo's
    whole set)."""
    cands = [p for p in paths if p.endswith((".gguf", ".gguf_file"))]
    if not cands:
        return []
    cands.sort(key=lambda p: (not prefer(p), len(p), p))
    return [cands[0]]


def _mmproj_paths(block: dict) -> list:
    """The one mmproj a pick carries: the F16 where the repo has one (the towers the engines read are F16/BF16
    alike; F16 is the smaller of the two the catalogs carry), top level over a rewrite folder's duplicate."""
    paths = list((block.get("files") or {}).keys())
    return _pick_one(paths, lambda p: "F16" in p and "Shard_Rewrite" not in p)


def _mtp_paths(block: dict) -> list:
    """The one MTP block a pick carries: the Q4_K where the repo has one (the block drafts: its size is the
    drafter's, and Q4_K is the smaller of the two), else the smallest."""
    paths = [p for p in (block.get("files") or {}) if p.endswith(".gguf")]
    return _pick_one(paths, lambda p: "Q4_K" in p or "q4_k" in p)


_ENGRAM_FMTS = ("IQ4_NL", "Q6_K", "Q5_K")     # (the Engram / n-gram table's row formats the engine reads:
                                              #  src/ds4/ds4_q6k.cuh:150-160, the part 1 report's gate)


def _table_paths(block: dict, entry: dict) -> list:
    """The one shared table an ISTA build's shards run to (the entry's note points at companions.table): the
    entry's own table types name it first (the catalog read them from the build's shards), else the
    engine-readable Engram row formats at the repo root (their shards carry no table - src/ds4/ds4_q6k.cuh:150-160;
    the shared table is published once at the root; the engine reads it beside the model under its own shard
    name).  Which of the engine-readable tables an ISTA build's shards actually run to is the card's to say, not
    the catalog's: the fetch takes its best answer and the REPORT says so."""
    paths = [p for p in (block.get("files") or {}) if p.endswith((".gguf", ".gguf_file"))]
    types = [str(x) for x in ((entry.get("types") or {}).get("table") or []) if x not in ("F32", "F16")]
    if types and any(any(t.lower() in p.lower() for t in types) for p in paths):
        return _pick_one(paths, lambda p: any(t.lower() in p.lower() for t in types))
    return _pick_one(paths, lambda p: "/" not in p
                     and any(f.lower() in p.lower() for f in _ENGRAM_FMTS))


def _quant_of_key(key: str) -> str:
    return key.split(":")[-1] if ":" in key else key

# ------------------------------------------------------------------------------------------------ the menus
def front_rows(tree: Tree, pc: dict | None) -> tuple:
    """The front list as choose() rows: (options, keys, default) - the curated picks, the recommendation first
    and marked (PLAN item 1); a pick the catalog holds back for this PC's backend is listed with its state and
    the chooser keeps it out (the caller reads state_of / File.state)."""
    options, keys = [], []
    for i, f in enumerate(tree.front):
        mark = "recommended for this PC" if f.rec else None
        about = f.note or f.row(pc)[2]
        if f.state and f.state not in about:    # (the front row carries the state too: a recommended file the
            about = (about + " - " if about else "") + f.state + (f" ({f.why})" if f.why else "")
        options.append((f.shown + (" *" if f.rec else ""), mark, about))   #  catalog holds back for this
        keys.append(f.leaf)                     #  backend must not read as plainly runnable up here)
    for b in tree.branches:
        options.append((f"{b.maker} ({b.count} file{'s' if b.count != 1 else ''})", None,
                        "all of its files, smallest to largest"))
        keys.append(b.maker)
    default = next((i for i, k in enumerate(keys) if k == tree.rec_leaf), 0)
    return options, keys, default


def branch_rows(tree: Tree, maker: str, pc: dict | None) -> tuple:
    """One branch's files as choose() rows: every file of the maker, smallest to largest - the size, the
    publisher's score where there is one, the fit in a word (PLAN item 1); "back" last."""
    b = tree.branch(maker)
    if b is None:
        return [], [], 0
    options, keys = [], []
    for f in b.files:
        shown, size, about = f.row(pc)
        label = shown + (" *" if f.rec else "")
        if f.state == "not supported yet":
            label += "  [not supported yet]"
        options.append((label, size, about))
        keys.append(f.leaf)
    options.append(("back", None, "the front list again"))
    keys.append(None)
    return options, keys, 0


def menu_text(model_id: str, pc: dict | None = None, backend: str | None = None,
              catalog_dir: str | Path | None = None, rec: str | None = None) -> str:
    """Every family's menu text for one PC - the front list and every branch's files, the way the menus show
    them (PLAN item 3's hold point: written into REPORT-all-quants-setup-141.md for the four PCs; the preview's
    --all-text reads this too)."""
    tree = build(model_id, pc, backend, catalog_dir, rec)
    if tree is None:
        return f"{model_id}: no catalog - the tree has nothing to offer"
    out = [f"== {tree.name} ({model_id}) - the tree ==", ""]
    out.append("front list (the curated picks; * = the recommendation for this PC):")
    options, keys, _default = front_rows(tree, pc)
    for (label, mark, about), key in zip(options, keys):
        branch = tree.branch(key)
        if branch is not None:
            out.append(f"  - {label}: {about}")
            continue
        out.append(f"  - {label}" + (f"  [{mark}]" if mark else ""))
        out.append(f"      {about}")
    out.append("")
    for b in tree.branches:
        out.append(f"branch {b.maker} ({b.count} files, smallest to largest):")
        options, keys, _ = branch_rows(tree, b.maker, pc)
        for (label, size, about), key in zip(options, keys):
            if key is None:
                continue
            out.append(f"  - {label}" + (f"  {size}" if size else "") + (f"  - {about}" if about else ""))
        out.append("")
    return "\n".join(out).rstrip() + "\n"
