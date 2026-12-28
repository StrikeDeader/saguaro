"""tools/maya_quants.py - quants by the names users see: the model first, then the tier by its routed experts'
bits, the same meaning for every model - XS ~1.6-1.7, S ~2-2.5, M ~3-3.5, L ~4+ (a rebuild: -v2, -v3).

    on screen       "MiniMax M3.1 · Maya-XS"                        shown(family, key), config_label(cfg)
    setup ids       --model minimax-maya-xs                         resolve(name)
    files           <Model>-Maya-<Tier>-<maintype>-0000N-of-0000M.gguf, one repo per model (<Model>-Maya-GGUF)
    configs         saguaro-minimax-maya-xs.json                    config_stem(family, key)

Every name a quant had before stays an alias, so nothing installed or typed before breaks: a GLM download's name
(--model Maya-S24, Maya-S-v2-IQ2_XXS, EXL3-3.05bpw ...), --ds4-quant maya-xs, --mm3-quant gguf-xs, and the installer
records of configs written before (their "quant" / "ds4_quant" / "mm3_quant" keys are what the setup still writes).
The files already published keep their names (their manifests list them).
"""
from __future__ import annotations

import re
from pathlib import Path

FAMILIES = ("glm", "deepseek", "minimax", "qfn", "hy4", "ik2", "ling")
# ("qfn": Qwen3.8-Flash-Next on its own engine, saguaro-qfn - its own family since the identity split; CYBER-FROST
#  -3.8-PS, the fine-tune, is a quant of it since the Qwen path went - its old ids are aliases, QWEN_IDS)
# ("ik2": thinkingmachines' Inkling 2 on saguaro-ik2 - Inkling-2-Mini, and the 594B Inkling-2-Small on
#  the same engine: its files are one more file set of the family, IK2_SMALL_QUANT; its name IK2_SMALL / IK2_SMALL_SHOWN)
# ("ling": inclusionAI's Ling-3.2-air on saguaro-ling - the sizes are offered once tools/ling/download.json
#  lists their files, maya.named_quants)
MODEL = {"glm": "GLM-5.3-Flash", "deepseek": "DeepSeek-V4.1-Flash-1017", "minimax": "MiniMax-M3.1-Flash",
         "qfn": "Qwen3.8-Flash-Next", "hy4": "Hy4-Flash", "ik2": "Inkling-2-Mini", "ling": "Ling-3.2-air",
         "mistral5": "NemoChonk", "glimmer": "Muse-Glimmer-1.5-30B"}
SHOWN = {"glm": "GLM-5.3", "deepseek": "DeepSeek V4.1", "minimax": "MiniMax M3.1", "hy4": "Hy4-Flash",
         "ik2": "Inkling 2 Mini", "ling": "Ling-3.2-air", "mistral5": "NemoChonk",
         "glimmer": "Muse Glimmer 1.5 30B"}   # the model's name on screen (the chat header:
                                                     #  serve/web/lib.js's modelName(id, true), "Qwen-3.8-Flash-Next")
SEP = " · "

# Each model's own defaults - what its config gets (the setup, the dashboard's switch to it) and what a config without
# them runs with: its sampling as its developer publishes it (no top-k, min-p or penalties unless they name one) and the
# thinking level a request without one gets.  Every quant of a model the same (Saguaro's, unsloth's, orcarouter's, EXL3).
#   GLM-5.3-Flash: zai-org/GLM-5.3-Flash generation_config.json - temperature 1.0, top_p 0.95; the level its card's
#     default, Max (the owner, 2026-10-27; it was Saguaro's High)
#   DeepSeek-V4.1-Flash-1017: deepseek-ai's card ("Recommended sampling parameters") - temperature 1.0, top_p 1.0;
#     the level its encoder's default, high (a reasoning effort of 75); orcarouter's card names none (its base's)
#   MiniMax-M3.1-Flash: MiniMaxAI's card and generation_config.json (54e4e69) - temperature 1.0, top_p 0.95; no
#     default effort named, so "auto" (the template's own: the model decides whether to think)
MODEL_DEFAULTS = {
    "glm": ({"temperature": 1.0, "top_p": 0.95}, "max"),
    "deepseek": ({"temperature": 1.0, "top_p": 1.0}, "high"),
    "minimax": ({"temperature": 1.0, "top_p": 0.95}, "auto"),
    # Hy4-Flash: Tencent's card / generation_config - temperature 0.9, top_p 1.0; its template's High
    "hy4": ({"temperature": 0.9, "top_p": 1.0}, "high"),
    # Qwen3.8-Flash-Next (saguaro-qfn): unsloth's GGUFs carry the model's generation_config - temperature 1.0,
    # top_p 0.95, top_k 20; thinking on, its template's default effort xhigh (CYBER-FROST's quant too: the
    # fine-tune's generation_config names the same numbers)
    "qfn": ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "xhigh"),
    # Inkling-2-Small (saguaro-ik2, docs/INKLING2.md): thinkingmachines' card and files name no sampling (its
    # generation_config.json, 885d78b: the end and pad tokens only), so plain sampling - temperature 1.0, top_p 1.0;
    # the level its template's own default, 0.9 - "high" by name (the template is Inkling-2-Mini's, the same file and
    # the same levels)
    "ik2": ({"temperature": 1.0, "top_p": 1.0}, "high"),
    # Inkling-2-Mini (the setup's Inkling 2; the "ik2-mini" row of this table), its author's values (PR
    # #1095): thinkingmachines/Inkling-2-Mini's generation_config.json - temperature 1.0, top_p 1.0, no top-k, no
    # penalties; the level its template's own default, 0.9 - "high" by name (the page offers none / low / medium /
    # high / max: its xhigh is max's 0.99; a client's "minimal" reaches its template as its own 0.1, where the server
    # reads it as off for the other models)
    "ik2-mini": ({"temperature": 1.0, "top_p": 1.0}, "high"),
    # Ling-3.2-air (saguaro-ling): inclusionAI/Ling-3.2-air's generation_config.json - do_sample, temperature 1.0,
    # top_p 0.95, top_k 20 (no min-p, no penalties); its chat template has one switch, enable_thinking, on unless a
    # request turns it off ("detailed thinking on" / "off" in the system turn) - "high" by name
    "ling": ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "high"),
    # Muse Glimmer 1.5 30B (saguaro-glimmer): meta-models/Muse-Glimmer-1.5-30B's generation_config.json -
    # do_sample, temperature 1.0, top_p 0.95, top_k 64; the ATEM template's own default reasoning is xhigh
    # (Q13: "thinking off" is low, never off)
    "glimmer": ({"temperature": 1.0, "top_p": 0.95, "top_k": 64}, "xhigh"),
    # NemoChonk Nano 95B-A7B (saguaro-mistral5): the model card's sampling (PLAN-nemochonk's N1.5 row) -
    # temperature 1.0, top_p 1.0, min_p 0.005, no top-k; the template's own default reasoning is high
    # ("thinking off" is low, never off)
    "mistral5": ({"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}, "high"),
}
IK2_MINI = "ik2-mini"


# A quant with its own sampling (the owner validated it on that quant, 2026-11-02): GLM-5.3-Flash Maya-XS - temperature
# 0.7, top_p 0.95, min_p 0.05, no penalties.  Every other quant keeps its model's (MODEL_DEFAULTS).
QUANT_SAMPLING = {("glm", "Maya-XS"): {"temperature": 0.7, "top_p": 0.95, "min_p": 0.05}}


def model_defaults(cfg: dict) -> tuple:
    """(sampling, reasoning_effort): a config's model's own defaults (MODEL_DEFAULTS by its family, the quant's own
    sampling where it has one: QUANT_SAMPLING), copies."""
    if qwen4_key(cfg):                                 # (Qwen4 on saguaro-qfn: the catalog's, not Flash-Next's)
        cat = qwen4_catalog()
        return dict(cat.get("sampling") or MODEL_DEFAULTS["qfn"][0]), cat.get("effort") or "high"
    fam = family_of(cfg)
    key = IK2_MINI if fam == "ik2" and is_ik2_mini(cfg) else fam     # (upstream's model_key: this tree has no GLM-5.3
    sampling, effort = MODEL_DEFAULTS.get(key, MODEL_DEFAULTS["glm"])  #  (744B) beside its Flash, so no "glm53" key;
    return dict(QUANT_SAMPLING.get((fam, tier_of(cfg)), sampling)), effort   #  both ik2 rows are the same numbers)


def is_ik2_mini(cfg: dict) -> bool:
    """An Inkling 2 config that runs Inkling-2-Mini rather than Inkling-2-Small: Mini unless the config says Small -
    its installer record (the setup's own), or a hand-written one naming a Small file set (its quant, one of its ids,
    or its GGUF's name).  The fallback is Mini, not Small: the setup offers only Mini here (the Small entry is
     deferred, REPORT-u85-merge.md), and serve/server.py:11287's hidden thinking and the model's name on screen follow
    this - a hand-made Mini config that says nothing of its size must not be read as Small."""
    inst = cfg.get("installer") or {}
    if inst.get("ik2_quant"):
        return str(inst["ik2_quant"]).lower() not in IK2_SMALL_QUANTS
    args = [str(a) for a in cfg.get("args") or []]
    gguf = args[args.index("--model") + 1] if "--model" in args[:-1] else ""
    name, file = str(cfg.get("model_name") or "").lower(), Path(gguf).name.lower()
    return not any(k in name or k in file for k in (*IK2_SMALL_IDS, *IK2_SMALL_QUANTS))


# The thinking budget (the config's "thinking_budget": tokens, 0 = no limit; the reasoning ends there and the answer
# starts).  No limit by default (Ken 12-05: cutting the reasoning makes for bad answers, and long context is the aim -
# the model's own end, the server's loop guard and the client's max_tokens bound it).  GLM-5.3-Flash Maya-XS thinks
# past 32K on a plain three.js prompt and never answers; 8192 gave complete, valid answers fastest - the quants listed
# here keep a default (the owner, 2026-11-02: Maya-XS only).  OLD_THINK_BUDGET marks the setup's old default (32768,
# 1.3.2 and before): a config still at it, not set by its user, moves to the new default.  Keyed by (family, tier): a quant's catalog entry in QUANTS (and maya.MODELS)
# carries the tier, so adding the GLM Maya-XS entry there is all it needs to pick this up.
OLD_THINK_BUDGET = 32768
GLM_THINK_BUDGET = 8192
QUANT_THINK_BUDGET = {("glm", "Maya-XS"): GLM_THINK_BUDGET}
NO_THINK_BUDGET = 0


def tier_of(cfg: dict) -> str:
    """The tier ("Maya-XS") of the quant a config was set up with (installer.quant: a catalog key or a tier)."""
    fam, quant = family_of(cfg), str((cfg.get("installer") or {}).get("quant") or "")
    for f, key, tier, _ in QUANTS:
        if f == fam and quant in (key, tier):
            return tier
    return quant
THINK_BUDGET_MIN, THINK_BUDGET_MAX = 256, 262144


def default_thinking_budget(cfg: dict) -> int:
    """The thinking budget a config without one runs with: its quant's (QUANT_THINK_BUDGET), else 0 (no limit)."""
    return QUANT_THINK_BUDGET.get((family_of(cfg), tier_of(cfg)), NO_THINK_BUDGET)


def thinking_budget_for(cfg: dict) -> int | None:
    """The "thinking_budget" a setup or a switch writes into `cfg`, or None for 'leave it as it is'.  A value the user
    set (installer.thinking_budget_set, written by the dashboard's field) or any value but the old default stays; a
    config still at the old 32768 gets its default (0 = no limit, or its quant's); a quant with its own default and
    none set gets it."""
    if (cfg.get("installer") or {}).get("thinking_budget_set"):
        return None
    new, value = default_thinking_budget(cfg), cfg.get("thinking_budget")
    if value == OLD_THINK_BUDGET:
        return new
    return new if value is None and new else None


def check_thinking_budget(value) -> int:
    """A thinking budget from the dashboard: 0 (no limit) or 256..262144 tokens; ValueError otherwise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
        raise ValueError("the thinking budget must be a whole number of tokens")
    value = int(value)
    if value != 0 and not THINK_BUDGET_MIN <= value <= THINK_BUDGET_MAX:
        raise ValueError(f"the thinking budget is 0 (no limit) or {THINK_BUDGET_MIN} to {THINK_BUDGET_MAX} tokens")
    return value

# quants: (family, the setup's key for it, its tier, its setup id).  The key is what the setup and the
# configs' installer records use: a GLM download's MODELS key, a --ds4-quant / --mm3-quant value
QUANTS = (
    ("glm", "Maya-S-v2-IQ2_XXS", "Maya-S", "glm-maya-s"),
    ("glm", "Maya-S24", "Maya-S24", "glm-maya-s24"),
    ("glm", "Maya-XS-IQ1_S", "Maya-XS", "glm-maya-xs"),
    ("glm", "Maya-M", "Maya-M", "glm-maya-m"),
    ("glm", "Maya-M-Derisked", "Maya-M-Derisked", "glm-maya-m-derisked"),
    ("glm", "Maya-L", "Maya-L", "glm-maya-l"),
    ("deepseek", "maya-xs", "Maya-XS", "deepseek-maya-xs"),
    ("deepseek", "maya-s", "Maya-S", "deepseek-maya-s"),
    ("deepseek", "maya-m", "Maya-M", "deepseek-maya-m"),
    ("minimax", "gguf-xs", "Maya-XS", "minimax-maya-xs"),
    ("minimax", "gguf-s", "Maya-S", "minimax-maya-s"),
    ("hy4", "maya-xs", "Maya-XS", "hy4-flash-maya-xs"),
    ("hy4", "maya-s", "Maya-S", "hy4-flash-maya-s"),
    ("hy4", "maya-m", "Maya-M", "hy4-flash-maya-m"),
    ("hy4", "maya-l", "Maya-L", "hy4-flash-maya-l"),
    # Ling-3.2-air (saguaro-ling): a size is offered once tools/ling/download.json lists its files (families/ling.py's
    # listed / published) - until then its row is here and nowhere on screen
    ("ling", "maya-s", "Maya-S", "ling-3.2-air-maya-s"),
    ("ling", "maya-m", "Maya-M", "ling-3.2-air-maya-m"),
    ("ling", "maya-l", "Maya-L", "ling-3.2-air-maya-l"),
)
# the other files the setup offers, as shown after the model's name (a GLM download not listed: its own name); also
# the ones an install can still have though the list no longer offers them (DeepSeek's UD-Q4_K_XL: maya.DS4_BY_HAND)
OTHERS = {("deepseek", "gguf-q8"): "UD-Q8_K_XL", ("deepseek", "gguf-q4"): "UD-Q4_K_XL",
          # (unsloth's smaller UD quants: maya.DS4_UD, chosen by hand too)
          ("deepseek", "gguf-iq1_s"): "UD-IQ1_S", ("deepseek", "gguf-iq1_m"): "UD-IQ1_M",
          ("deepseek", "gguf-iq2_xxs"): "UD-IQ2_XXS", ("deepseek", "gguf-q2_k_xl"): "UD-Q2_K_XL",
          ("deepseek", "gguf-iq3_xxs"): "UD-IQ3_XXS", ("deepseek", "gguf-iq3_s"): "UD-IQ3_S",
          ("deepseek", "gguf-q3_k_xl"): "UD-Q3_K_XL",
          ("deepseek", "exl3"): "EXL3 2.9 bpw", ("deepseek", "exl3-3.5"): "EXL3 3.5 bpw",
          ("deepseek", "abliterated-128g"): "orcarouter Abliterated Mix-128G",
          ("deepseek", "abliterated-256g"): "orcarouter Abliterated Mix-256G",
          ("minimax", "exl3"): "EXL3 3.5 bpw",
          ("ik2", "ud-q4_k_xl"): "unsloth UD-Q4_K_XL",   # (unsloth's GGUF of Inkling-2-Mini)
          ("ik2", "strata-sq-20"): "Strata SQ-20", ("ik2", "strata-sq-15"): "Strata SQ-15",
          ("ik2", "strata-sq-10"): "Strata SQ-10",   # (Strata's .strata packs of Inkling-2-Mini)
          ("ik2", "iq2_xxs-mix"): "IQ2_XXS-mix",     # (Inkling-2-Small's GGUF, peasantsmith/Inkling-2-Small-GGUF)
          ("ik2", "iq1_s-mix"): "IQ1_S-mix",         # (its smaller GGUF, the same repo: 129.7 GB)
          # (NemoChonk's packs: the catalog's own keys, tools/nemochonk/models.json - the geometry is the config's
          #  installer "nemochonk_geometry", beside them; NemoChonk's configs read as "mistral5", family_of's.
          #  The 12-22 menu's packs (PLAN-nc-gl-quant-menu.md); ud_q4_k_xl / ud_iq2_xxs stay for configs written
          #  before the menu - ud_q4_k_xl left the packs, ud_iq2_xxs is held (its two IQ4_XS tensors are dense and the
          #  card build's dense path does not read them yet; nc-gl-quant-types merged 12-23, the GPU dense dispatcher
          #  wiring is the manager's open decision - tools/nemochonk/models.json's held_types))
          ("mistral5", "mxfp4"): "MXFP4", ("mistral5", "q2_k"): "Q2_K",
          ("mistral5", "ud_q2_k_xl"): "UD-Q2_K_XL", ("mistral5", "ud_q3_k_xl"): "UD-Q3_K_XL",
          ("mistral5", "ud_q8_k_xl"): "UD-Q8_K_XL",
          ("mistral5", "ud_q4_k_xl"): "UD-Q4_K_XL", ("mistral5", "ud_iq2_xxs"): "UD-IQ2_XXS"}
# installer keys the setup's quant list never names, whose files have a label of their own: DeepSeek's one old
# "abliterated" alias (saguaro.py's DS4_ABL_ALIAS - newer installs record abliterated-128g/-256g, OTHERS' two).
# quant_name and serve/models.py's quant_label read this one map (the model-names review's nit 3: the page's
# model_quant showed the bare key where the row's quant said "Mix-256G")
OTHER_QUANTS = {("deepseek", "abliterated"): "Mix-256G"}
# ERNIE-5.5-Flash-Preview on saguaro-ds4 (upstream PR #1360, docs/ERNIE55.md): baidu's model in peasantsmith's Maya
# GGUF quants.  A deepseek-family config of a model of its own - the engine and its K/V machinery are DeepSeek's, the
# files and the card are not: the config records installer "model": ERNIE, and its ds4_quant names the files.
ERNIE = "ERNIE-5.5-Flash"
ERNIE_QUANTS = {"ernie-xs": "Maya-XS", "ernie-s": "Maya-S", "ernie-m": "Maya-M"}
OTHERS.update({("deepseek", k): f"{ERNIE} {v}" for k, v in ERNIE_QUANTS.items()})
OTHER_QUANTS.update({("deepseek", k): v for k, v in ERNIE_QUANTS.items()})
# DeepSeek-V4.1-Flash-1214 on saguaro-ds4: DeepSeek's 2026-12 checkpoint, the successor of DeepSeek-V4.1-Flash-1017 -
# the same deepseek41 engine and the same UD-IQ2_XXS layout, a new checkpoint's weights, its own chat template (parallel
# tool calls) and its own DSpark drafter.  A deepseek-family config of a model of its own (as ERNIE's): --model
# DeepSeek-V4.1-Flash-1214, its one quant --ds4-quant gguf-iq2_xxs; saguaro.py's DS4_1214 and download_gguf.json's
# "DeepSeek-V4.1-Flash-1214" section carry its files.  resolve() names it deepseek with no quant key; saguaro.py's
# resolve_model reads the name and sets the model (its quant then asked or defaulted to gguf-iq2_xxs).
DS4_1214 = "DeepSeek-V4.1-Flash-1214"
DS4_1214_IDS = ("deepseek-v4.1-flash-1214", "ds4-1214", "deepseek-v4.1-1214", "deepseek-1214")


def ernie_key(cfg_or_inst: dict) -> str | None:
    """The quant key of an ERNIE config (a deepseek-family config whose installer record says its model is
    ERNIE-5.5-Flash), else None; a bare installer record works too.  What makes saguaro.py and the pages treat the
    config as ERNIE's: its own card, name and files, on saguaro-ds4's pack like DeepSeek's."""
    inst = cfg_or_inst.get("installer") if "installer" in cfg_or_inst else cfg_or_inst
    return str(inst.get("ds4_quant") or "") if isinstance(inst, dict) and inst.get("model") == ERNIE else None
# CYBER-FROST-3.8-PS: its one GGUF (peasantsmith/CYBER-FROST-3.8-PS-GUFF) - the setup ids it is asked for by.  Since
# the move onto saguaro-qfn (QFN-first T7) they resolve to its quant there; every id still works
QWEN_IDS = ("cyber-frost", "cyber-frost-3.8", "cyber-frost-3.8-ps", "cyber-frost-3.8-ps-q5_k_m", "cyber-frost-q5_k_m")
# Qwen3.8-Flash-Next itself (unsloth's GGUFs, tools/qfn/download.json) on its own engine, saguaro-qfn (engines/qfn):
# its own family "qfn".  Older configs say "qwen" - CYBER-FROST's own-engine one too - or name the engine only by
# their exe: family_of reads every one of them as "qfn".  Shown by its own name, with the engine's.
QFN_SHOWN = "Qwen3.8-Flash-Next"
SHOWN["qfn"] = QFN_SHOWN                           # (the model's name on screen, as SHOWN names the other families)
# CYBER-FROST-3.8-PS on saguaro-qfn (QFN-first T7): peasantsmith's one GGUF as a quant of the family (its NextN block
# inside is the drafter, tools/mtp_from_gguf.py)
CYBER_FROST_QUANT = "cyber-frost-q5_k_m"
# the GSQ-RCO quants (U8): IST-DASLab's re-quantizations in their own repos (the manifest pins them) - IQ3_S, and the
# Coder repo's IQ1_M, the code-tuned variant (half the experts pruned), shown as such
GSQ_IQ3_S, GSQ_CODER_IQ1_M = "gsq-iq3_s", "gsq-coder-iq1_m"
QFN_QUANTS = {"ud-q4_k_xl": "UD-Q4_K_XL", "q8_0": "Q8_0", CYBER_FROST_QUANT: "CYBER-FROST-3.8 Q5_K_M",
              GSQ_IQ3_S: "GSQ-RCO IQ3_S", GSQ_CODER_IQ1_M: "GSQ-RCO Coder IQ1_M"}
QFN_ENGINE = "saguaro-qfn"
# its setup ids (the first of each: the Models page's); the model's name alone is UD-Q4_K_XL, the default
QFN_IDS = {"qwen3.8-flash-next": "ud-q4_k_xl", "qwen3.8-flash-next-ud-q4_k_xl": "ud-q4_k_xl", "qfn": "ud-q4_k_xl",
           "qfn-ud-q4_k_xl": "ud-q4_k_xl", "qwen3.8-flash-next-q8_0": "q8_0", "qfn-q8_0": "q8_0",
           # (the GSQ quants: the ids they are asked for by - and their files' own names)
           "qwen3.8-flash-next-iq3_s": GSQ_IQ3_S, "qwen3.8-flash-next-gsq-iq3_s": GSQ_IQ3_S,
           "qwen3.8-flash-next-gsq-rco-iq3_s": GSQ_IQ3_S, "qfn-iq3_s": GSQ_IQ3_S, "qfn-gsq-iq3_s": GSQ_IQ3_S,
           "qwen3.8-flash-next-coder-iq1_m": GSQ_CODER_IQ1_M, "qwen3.8-flash-next-gsq-coder-iq1_m": GSQ_CODER_IQ1_M,
           "qwen3.8-flash-next-gsq-rco-iq1_m": GSQ_CODER_IQ1_M, "qfn-coder-iq1_m": GSQ_CODER_IQ1_M,
           "qfn-gsq-coder-iq1_m": GSQ_CODER_IQ1_M}
# the GSQ quants' setup ids name the quant as the repos do (no "gsq-" of the key); the others: key after the model's name
QFN_SETUP_IDS = {GSQ_IQ3_S: "qwen3.8-flash-next-iq3_s", GSQ_CODER_IQ1_M: "qwen3.8-flash-next-coder-iq1_m"}


def qfn_setup_id(key: str) -> str:
    """A Qwen3.8-Flash-Next quant's setup id (qwen3.8-flash-next-ud-q4_k_xl)."""
    return QFN_SETUP_IDS.get(key, "qwen3.8-flash-next-" + key)
# Qwen4 (tools/qwen4/models.json, families/qwen4.py) on saguaro-qfn, the qwen4exp graph: its configs are QFN's
# family (one engine, its settings and pages), the model named by the installer record's "qwen4_model" and
# "qwen4_quant" (as ERNIE's on saguaro-ds4); its key here "<model>-<quant>" ("35b-a3b-q4_k_m")
QWEN4 = "Qwen4"
SHOWN["qwen4"] = QWEN4
QWEN4_IDS = ("qwen4", "qwen-4")


def qwen4_catalog() -> dict:
    import json
    return json.loads((Path(__file__).resolve().parent / "qwen4" / "models.json").read_text(encoding="utf-8"))


def qwen4_split(key: str | None) -> tuple:
    """"35b-a3b-q4_k_m" -> ("35b-a3b", "q4_k_m"); (None, None) for a key the catalog does not have."""
    models = qwen4_catalog()["models"]
    for m in sorted(models, key=len, reverse=True):
        if key and str(key).lower().startswith(m + "-") and str(key)[len(m) + 1:].lower() in models[m]["quants"]:
            return m, str(key)[len(m) + 1:].lower()
    return None, None


def qwen4_key(cfg_or_inst: dict) -> str | None:
    """The "<model>-<quant>" key of a Qwen4 config (its installer record names qwen4_model), else None."""
    inst = cfg_or_inst.get("installer") if "installer" in cfg_or_inst else cfg_or_inst
    if not isinstance(inst, dict) or not inst.get("qwen4_model"):
        return None
    return f"{inst['qwen4_model']}-{inst.get('qwen4_quant') or ''}".lower().rstrip("-")


def qwen4_names(key: str | None) -> tuple:
    """(the model's name, the quant's type) of a Qwen4 key: ("Qwen4-35B-A3B", "Q4_K_M"); (None, None) if unknown."""
    m, q = qwen4_split(key)
    if m is None:
        return None, None
    e = qwen4_catalog()["models"][m]
    return e["name"], e["quants"][q]["type"]


def qwen4_setup_id(model: str, quant: str | None = None) -> str:
    """A Qwen4 file set's setup id: "qwen4-35b-a3b" (its default quant) or "qwen4-35b-a3b-q8_0"."""
    e = qwen4_catalog()["models"][model]
    return f"qwen4-{model}" + ("" if quant in (None, e["default_quant"]) else f"-{quant}")


def qwen4_resolve(low: str) -> tuple | None:
    """("qwen4", key or None) for a Qwen4 name: qwen4 (asked), qwen4-35b-a3b-q8_0, Qwen4-35B-A3B,
    Qwen4-35B-A3B-Q8_0 (any case); None otherwise."""
    if low in QWEN4_IDS:
        return "qwen4", None
    for m, e in qwen4_catalog()["models"].items():
        for head in (f"qwen4-{m}", e["name"].lower()):
            if low == head:
                return "qwen4", f"{m}-{e['default_quant']}"
            for q, qe in e["quants"].items():
                if low in (f"{head}-{q}", f"{head}-{qe['type'].lower()}"):
                    return "qwen4", f"{m}-{q}"
            for al, q in (e.get("aliases") or {}).items():   # (qwen4-35b-a3b-q4, -q8)
                if low == f"{head}-{al}":
                    return "qwen4", f"{m}-{q}"
    return None


# Inkling-2-Small (594B, the same engine and family): its GGUF (peasantsmith/Inkling-2-Small-GGUF, tools/ik2/
# download.json's "small") - one more file set of the family, with its own name, config and defaults (model_key "ik2")
IK2_SMALL = "Inkling-2-Small"
IK2_SMALL_SHOWN = "Inkling 2 Small"
IK2_SMALL_QUANT = "iq2_xxs-mix"
# (its two file sets: IQ2_XXS-mix, ~150 GB - the setup's where it fits - and IQ1_S-mix, 129.7 GB - the setup's where
#  the larger one does not fit; download.json's "small" and its "sizes").  The model's name alone: the setup picks
IK2_SMALL_IQ1S = "iq1_s-mix"
IK2_SMALL_QUANTS = (IK2_SMALL_QUANT, IK2_SMALL_IQ1S)
IK2_SMALL_FILE_IDS = {"inkling-2-small-iq2_xxs-mix": IK2_SMALL_QUANT, "inkling-2-small-iq1_s-mix": IK2_SMALL_IQ1S,
                      "inkling-2-small-iq1s": IK2_SMALL_IQ1S}
IK2_SMALL_IDS = ("inkling-2-small", "inkling2-small", "ik2-small", *IK2_SMALL_FILE_IDS)


def ik2_small_key(key) -> bool:
    """Whether an Inkling 2 file set (the setup's key) is Inkling-2-Small's."""
    return str(key or "").lower() in IK2_SMALL_QUANTS


def ik2_fit_size(key) -> str:
    """families/ik2.py's size of an Inkling 2 file set: "mini", "small" (IQ2_XXS-mix) or "small-iq1s" (IQ1_S-mix)."""
    k = str(key or "").lower()
    return "small-iq1s" if k == IK2_SMALL_IQ1S else "small" if k in IK2_SMALL_QUANTS else "mini"
# files of another model than the family's shown name: its own name on screen.  Read by nothing here yet: shown() takes
# the family's name and saguaro.py's ik2_cfg_shown names a Small install by hand - upstream reads this table there,
# and it comes into play with the Small setup entry (REPORT-u85-merge.md, 1.2.6) that brings the file sets.
SHOWN_KEY = {("ik2", "iq2_xxs-mix"): "Inkling 2 Small",   # (Inkling 2's other size: its own name on screen)
             ("ik2", "iq1_s-mix"): "Inkling 2 Small"}
# --mm3-quant also takes the tier as DeepSeek's --ds4-quant does (maya-xs), beside its first names (gguf-xs)
MM3_QUANT_ALIASES = {"maya-xs": "gguf-xs", "maya-s": "gguf-s"}
# Inkling 2 Mini: unsloth's UD-Q4_K_XL, its one file set - the setup ids it is asked for by (the first: the Models page's)
IK2_IDS = ("inkling-2-mini", "inkling-2-mini-ud-q4_k_xl", "inkling2-mini", "ik2-mini", "ik2")
IK2_QUANT = "ud-q4_k_xl"
# ... and Strata's packs of it (tools/ik2/download.json's "strata"): key -> its setup id (the Models page's)
IK2_STRATA = {"strata-sq-20": "inkling-2-mini-sq-20", "strata-sq-15": "inkling-2-mini-sq-15",
              "strata-sq-10": "inkling-2-mini-sq-10"}
IK2_QUANTS = (IK2_QUANT,) + tuple(IK2_STRATA)


def ik2_setup_id(key: str | None) -> str:
    """An Inkling 2 Mini file set's setup id: unsloth's UD-Q4_K_XL "inkling-2-mini", a Strata pack its own."""
    return IK2_STRATA.get(key or "", IK2_IDS[0])


# Ling-3.2-air: the names it is asked for by beyond its setup ids (QUANTS) and its model name (MODEL); the sizes'
# files arrive with tools/ling/download.json (families.ling.published), the ids resolve either way
LING_IDS = ("ling", "ling-3.2-air", "ling32", "ling32-air")
# Muse Glimmer 1.5 30B and NemoChonk: the model host's two families (saguaro-model; the setup's families are
# "glimmer" and "nemochonk" - NemoChonk's configs read as "mistral5", family_of's, the server's name for the family).
# NemoChonk is one family, two geometries: the family by its name (the geometry then asked, Q10 revised), each
# geometry by its own.  The ids resolve to the setup family; model_option (saguaro.py) takes them from there.
GLIMMER_IDS = ("muse-glimmer-1.5-30b", "glimmer")
NEMOCHONK_IDS = ("nemochonk",)
NEMOCHONK_GEOMETRY_IDS = {"nano": ("nemochonk-nano", "nemochonk-nano-95b-a7b"),
                          "flash": ("nemochonk-flash", "nemochonk-flash-422b-a24b")}


def tier(family: str, key: str | None) -> str | None:
    """A Maya quant's tier ("Maya-XS"), or None for any other files."""
    return next((t for f, k, t, _ in QUANTS if f == family and k == key), None)


def setup_id(family: str, key: str | None) -> str | None:
    """A Maya quant's setup id ("minimax-maya-xs"), or None."""
    return next((i for f, k, _, i in QUANTS if f == family and k == key), None)


def full_name(family: str, key: str | None) -> str | None:
    """A Maya quant's full name, model first ("MiniMax-M3.1-Flash-Maya-XS"), or None."""
    t = tier(family, key)
    return f"{MODEL[family]}-{t}" if t else None


def shown(family: str, key: str | None = None, gb: float | None = None) -> str:
    """The files as users see them, the model's name first: "MiniMax M3.1 · Maya-XS", with gb "... (93 GB)"; never a
    bare tier.  Files that are not a Maya quant by their own name ("DeepSeek V4.1 · UD-Q8_K_XL"); no key: the model."""
    if key in QFN_QUANTS and family == "qfn":        # (the model itself on saguaro-qfn: its own name, not CYBER-FROST)
        return f"{QFN_SHOWN}{SEP}{QFN_QUANTS[key]} ({QFN_ENGINE})" + (f" ({gb:.0f} GB)" if gb else "")
    if family == "qwen4" or (family == "qfn" and qwen4_split(key)[0]):   # (Qwen4: the model's own name, its quant)
        name, quant = qwen4_names(key)
        return (f"{name}{SEP}{quant}" if name else QWEN4) + (f" ({gb:.0f} GB)" if gb else "")
    name = SHOWN.get(family, family)
    what = tier(family, key) or OTHERS.get((family, key)) or key
    return (name + SEP + what if what else name) + (f" ({gb:.0f} GB)" if gb else "")


def config_stem(family: str, key: str | None) -> str | None:
    """A Maya quant's config name under the scheme (maya-minimax-maya-xs), or None where the config keeps the name it
    always had (GLM's maya-<download>.json, DeepSeek's maya-ds4.json, MiniMax's EXL3 maya-mm3.json - installs and
    their run scripts point at them).  MiniMax's GGUFs, new with the scheme, are the first named by it."""
    if family == "qwen4" or (family == "qfn" and qwen4_split(key)[0]):
        return f"maya-qwen4-{key}" if qwen4_split(key)[0] else None
    if family == "qfn":
        # (Qwen3.8-Flash-Next on saguaro-qfn: its own family; CYBER-FROST's config keeps the name it always had -
        #  installs and their run scripts point at maya-cyber-frost[-hip].json)
        if key == CYBER_FROST_QUANT:
            return "maya-cyber-frost"
        return "maya-" + qfn_setup_id(key)
    if family == "ik2":                                # (Inkling 2: Mini keeps UD-Q4_K_XL's name, a Strata pack its
        return "maya-inkling-2-small" if ik2_small_key(key) else "maya-" + ik2_setup_id(key)   #  own; Small its own)
    if family == "ling":                               # (a Maya size: its own config; any other GGUF of the model: one)
        return f"maya-{setup_id(family, key)}" if setup_id(family, key) else "maya-ling-3.2-air"
    return f"maya-{setup_id(family, key)}" if family in ("minimax", "hy4") and setup_id(family, key) else None


def resolve(name: str, glm_downloads=()) -> tuple | None:
    """(family, the setup's key) for a model named on the command line, or None for a name Saguaro does not know:
    a setup id (glm-maya-s, deepseek-maya-xs, minimax-maya-xs ...) or a quant's full name (MiniMax-M3.1-Flash-Maya-XS),
    any case; a GLM download by its name before (glm_downloads: the setup's MODELS keys, Maya-S24 ...); or a model's
    own name (DeepSeek-V4.1-Flash-1017, MiniMax-M3.1-Flash: its files then asked, or --ds4-quant / --mm3-quant) -
    key None."""
    low = (name or "").strip().lower()
    for f, k, _, i in QUANTS:
        if low in (i, full_name(f, k).lower()):
            return f, k
    for k in glm_downloads:
        if low == k.lower():
            return "glm", k
    q4 = qwen4_resolve(low)
    if q4 is not None:
        return q4
    if low in QWEN_IDS:
        return "qfn", CYBER_FROST_QUANT              # (CYBER-FROST on saguaro-qfn now - every old id still taken)
    if low in QFN_IDS:
        return "qfn", QFN_IDS[low]                     # (the family's own ids: Qwen3.8-Flash-Next, qfn, ...)
    for k in QFN_QUANTS:                               # (a quant's own file name: Qwen3.8-Flash-Next-UD-Q4_K_XL)
        if low == f"{QFN_SHOWN}-{QFN_QUANTS[k]}".lower():
            return "qfn", k
    if low in IK2_IDS or low == MODEL["ik2"].lower():
        return "ik2", IK2_QUANT
    for k, i in IK2_STRATA.items():                    # (inkling-2-mini-sq-15, Inkling-2-Mini-SQ-15, strata-sq-15)
        if low in (i, k, i.replace("inkling-2-mini-", "inkling-2-mini-strata-")):
            return "ik2", k
    if low in LING_IDS:                                # (the model by its name or short id: its size then asked,
        return "ling", None                            #  or a GGUF of the user's own with --model-dir)
    if low == "hy4":                                   # (the model by its short name: its size then asked)
        return "hy4", None
    # Inkling-2-Small's ids (IK2_SMALL_IDS, IK2_SMALL_FILE_IDS) resolve with its setup entry - 1.2.6,
    # REPORT-u85-merge.md: the entry needs upstream's ik2_fit sizes and catalog fields our one-server
    # serve/models.py does not have, and the setup's quant list (IK2_QUANTS) never names them.  Until it
    # lands --model inkling-2-small is a name Saguaro does not know (as the Ling wiring stayed before its
    # entry); the data layer stays in and inert: the file sets above (read by is_ik2_mini and serve's
    # naming), download.json's "small", the profile, the kernels.
    if low in ("ernie", ERNIE.lower(), "ernie-5.5-flash-preview"):
        return "deepseek", None                        # (ERNIE on saguaro-ds4: its files then asked, or --ds4-quant)
    for k, v in ERNIE_QUANTS.items():                  # (ernie-xs, ernie-maya-xs, ERNIE-5.5-Flash-Maya-XS ...)
        if low in (k, f"ernie-{v.lower()}", f"ernie-5.5-flash-{v.lower()}"):
            return "deepseek", k
    if low in GLIMMER_IDS or low == MODEL["glimmer"].lower():   # (Muse Glimmer 1.5 30B on the model host)
        return "glimmer", None
    if low in NEMOCHONK_IDS or low == MODEL["mistral5"].lower():   # (NemoChonk: the family - the geometry asked)
        return "nemochonk", None
    for geo, ids in NEMOCHONK_GEOMETRY_IDS.items():    # (one geometry by its own name)
        if low in ids:
            return "nemochonk", geo
    if low in DS4_1214_IDS or low == DS4_1214.lower():
        return "deepseek", None                        # (DeepSeek-V4.1-Flash-1214: its own UD-IQ2_XXS, no quant key)
    for f in ("deepseek", "minimax", "hy4"):
        if low == MODEL[f].lower():
            return f, None
    return None


def is_model_host(cfg: dict) -> bool:
    """A config of the model host (saguaro-model): its files, context and parallel are top-level keys, no "args"."""
    exe = str(cfg.get("exe") or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return cfg.get("engine") == "model-host" or exe.startswith("saguaro-model")


def host_family(cfg: dict) -> str:
    """The family a model-host config serves ("engine": "model-host" or an exe named saguaro-model*): its
    "family" key, "" when it names none (the host reads the pack's architecture) or for any other engine."""
    return str(cfg.get("family") or "") if is_model_host(cfg) else ""


def family_of(cfg: dict) -> str:
    """"ik2" for an Inkling 2 config (saguaro-ik2: Inkling-2-Mini and Inkling-2-Small), "minimax" for a MiniMax-M3.1-Flash config (saguaro-mm3), "qfn" for
    Qwen3.8-Flash-Next on saguaro-qfn (CYBER-FROST's quant too), "deepseek" for a DeepSeek-V4.1-Flash config (the
    engine's --pack: configs written before the programs got their Saguaro names count too), else "glm".

    QFN is its own family: "qfn" when the installer record says so, and read-time migration for the older ones -
    every "qwen" family config (the old engine's CYBER-FROST one included: its model runs on saguaro-qfn since
    T7, and the setup's migrate_cyber_frost rewrites its config; until then it reads as this quant) - and the live
    hand-made configs, whose installer names no quant: the exe name (ending in saguaro-qfn) is all they carry
    (./ref/*.json)."""
    inst = cfg.get("installer") or {}
    exe = Path(str(cfg.get("exe", ""))).name
    if inst.get("family") == "hy4" or exe.startswith(("maya-hy4", "saguaro-hy4")):   # (Hy4-flash: its own --pack)
        return "hy4"
    if inst.get("family") == "ik2" or exe.startswith(("maya-ik2", "saguaro-ik2")):   # (Inkling 2)
        return "ik2"
    if inst.get("family") == "ling" or exe.startswith(("maya-ling", "saguaro-ling")):   # (Ling-3.2-air)
        return "ling"
    if inst.get("family") == "minimax" or exe.startswith(("maya-mm3", "saguaro-mm3")):
        return "minimax"
    if inst.get("family") == "glimmer" or exe.startswith(("maya-glimmer", "saguaro-glimmer")):   # (Muse Glimmer)
        return "glimmer"
    if inst.get("family") == "mistral5" or exe.startswith(("maya-mistral5", "saguaro-mistral5")):   # (NemoChonk)
        return "mistral5"
    if host_family(cfg) in ("glimmer", "nemochonk"):   # (the model host's own "family", no installer record)
        return {"glimmer": "glimmer", "nemochonk": "mistral5"}[host_family(cfg)]
    if inst.get("family") in ("qfn", "qwen"):          # ("qwen": every config of the old path reads as QFN)
        return "qfn"
    args = cfg.get("args") or []
    if exe.endswith("saguaro-qfn"):                    # (no installer family: the live hand-made configs' exe name)
        return "qfn"
    if "--ple-gguf" in args[:-1]:                      # (hand-made old-engine CYBER-FROST config: its model is a QFN one)
        return "qfn"
    return "deepseek" if inst.get("family") == "deepseek" or "--pack" in args[:-1] or \
        exe.startswith(("maya-ds4", "strata-ds4", "saguaro-ds4")) else "glm"   # (the engine's old names)


def config_key(cfg: dict) -> str | None:
    """The setup's key of a config's files, from its installer record (configs of every release: DeepSeek's and
    MiniMax's before their quants were recorded are the EXL3 quant's); None for a config the setup did not write."""
    inst = cfg.get("installer")
    if not isinstance(inst, dict):
        return None
    fam = family_of(cfg)
    if fam == "deepseek":
        return inst.get("ds4_quant") or "exl3"
    if fam == "minimax":
        return inst.get("mm3_quant") or "exl3"
    if fam == "qfn" and qwen4_key(inst):              # (Qwen4 on saguaro-qfn: "<model>-<quant>")
        return qwen4_key(inst)
    if fam == "qfn":
        q = inst.get("qwen_quant")                     # (a not-yet-migrated CYBER-FROST config says "q5_k_m")
        return CYBER_FROST_QUANT if q == "q5_k_m" else q
    if fam == "hy4":
        return str(inst.get("hy4_quant") or "maya-s").lower()
    if fam == "ik2":
        return str(inst.get("ik2_quant") or IK2_QUANT).lower()
    if fam == "ling":                                  # (a Maya size's key, "maya-s"; a GGUF of the user's own: none)
        return str(inst["ling_quant"]).lower() if inst.get("ling_quant") else None
    return inst.get("quant")


def config_label(cfg: dict) -> str | None:
    """What a config runs, as users see it ("GLM-5.3 · Maya-S24"), or None for a config the setup did not write."""
    if not isinstance(cfg.get("installer"), dict):
        return None
    own = cfg["installer"].get("ik2_file") if family_of(cfg) == "ik2" else None
    if own:                                            # (an Inkling GGUF of the user's own: its name, each its config)
        rest = re.sub(r"(?i)^inkling-2-mini-?", "", re.sub(r"(?i)\.gguf$", "", str(own))) or str(own)
        return f"{SHOWN['ik2']} · {rest}"
    ek = ernie_key(cfg)                                # (ERNIE on saguaro-ds4: its own line, not DeepSeek's)
    if ek:
        return f"{ERNIE} · {ERNIE_QUANTS.get(ek, ek)}"
    if qwen4_key(cfg):
        return shown("qwen4", qwen4_key(cfg))
    fam = family_of(cfg)
    if fam == "mistral5" and cfg["installer"].get("nemochonk_geometry"):
        # (NemoChonk: the geometry beside the model's name - "NemoChonk Nano · UD-Q4_K_XL"; the pack is the
        #  installer's "quant", the catalog's own key)
        key = config_key(cfg)
        what = OTHERS.get(("mistral5", key)) or key
        return f"{SHOWN['mistral5']} {str(cfg['installer']['nemochonk_geometry']).capitalize()}" + \
            (f" · {what}" if key else "")
    return shown(fam, config_key(cfg))


# a quant's own name ending a config's model_name ("Qwen3.8-Flash-Next-UD-Q4_K_XL", "GLM-5.3-Flash-Maya-L"): what
# display_names says as the quant, taken whole and never prettified - the page never splits a model id itself.
# llama.cpp's families too: Q4_K_XL, Q2_K_XS, Q5_K_M, Q8_0 (Q<n> with one or more underscored parts), their UD-
# re-publishes (UD-Q4_K_XL) and the IQ names (IQ3_S, IQ2_XXS)
QUANT_SUFFIX = re.compile(r"(?i)-(UD-[A-Z0-9_]+|IQ[0-9]_[A-Z_]+|Q[0-9]_[0-9A-Z]+(?:_[0-9A-Z]+)*"
                          r"|Maya-[A-Za-z0-9-]+|SQ-[0-9]+)$")


def pretty_name(family: str) -> str:
    """The model's name as users see it, dashes as spaces ("Qwen3.8 Flash Next", "GLM 5.3")."""
    return SHOWN.get(family, family).replace("-", " ")


def quant_name(family: str, key: str | None) -> str:
    """The files' name exactly as named - the Maya tier, the other publishers' names, QFN's quant's own, and
    OTHER_QUANTS' label for a key off the list ("Maya-L", "UD-Q4_K_XL", "CYBER-FROST-3.8 Q5_K_M", "Mix-256G");
    never prettified, so "Q8_0" stays "Q8_0"."""
    if family == "qfn" and key in QFN_QUANTS:
        return QFN_QUANTS[key]
    if family in ("qwen4", "qfn") and qwen4_split(key)[0]:
        return qwen4_names(key)[1]
    return str(tier(family, key) or OTHERS.get((family, key))
               or OTHER_QUANTS.get((family, str(key).lower())) or key or "")


def display_names(cfg: dict) -> tuple:
    """(/health's and /metrics' model_name_pretty and model_quant) - what runs, in two parts, so the page names the
    model without ever splitting its id: the setup's names from this file and the config's installer record (the
    family's shown name, the quant exactly as named); for a hand-made config with neither: the model_name with "-"
    as spaces minus a recognised quant suffix, that suffix or "" as the quant; nothing to say: (None, None)."""
    inst = cfg.get("installer")
    if isinstance(inst, dict):
        fam = family_of(cfg)
        own = inst.get("ik2_file") if fam == "ik2" else None
        if own:                                        # (an Inkling GGUF of the user's own: its name as the quant)
            rest = re.sub(r"(?i)^inkling-2-mini-?", "", re.sub(r"(?i)\.gguf$", "", str(own))) or str(own)
            return pretty_name(fam), rest
        ek = ernie_key(cfg)                            # (ERNIE-5.5-Flash on saguaro-ds4: its own card, not DeepSeek's)
        if ek:
            return ERNIE.replace("-", " "), ERNIE_QUANTS.get(ek, ek)
        name, quant = qwen4_names(qwen4_key(cfg))      # (Qwen4 on saguaro-qfn: "Qwen4 35B A3B", "Q4_K_M")
        if name:
            return name.replace("-", " "), quant
        key = config_key(cfg)
        if key is not None:
            return pretty_name(fam), quant_name(fam, key)
    name = str(cfg.get("model_name") or "").strip()
    if not name:
        return None, None
    m = QUANT_SUFFIX.search(name)
    return (name[:m.start()] if m else name).replace("-", " "), m.group(1) if m else ""
