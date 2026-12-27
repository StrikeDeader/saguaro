#!/usr/bin/env python3
"""tools/test_models_doc.py - each model's page in docs/models/ lists what the setup really offers (the R5 audit, 1.2.5).

The setup's model and quant questions are the user's list; the model pages are the pages they read before picking
one, and docs/MODELS.md only points at them.
Two checks, both read out of saguaro.py so the page cannot drift from it:

  * every model, and every quant or file set of it that the setup's question offers, is named on the page (the
    quants the setup only takes by hand - MODELS_BY_HAND, DeepSeek's DS4_BY_HAND / DS4_UD, the file sets of
    Inkling-2-Small - are not asked for, so they are not asked of the page either);
  * the context menu each model's section states is the list the setup really offers (CONTEXTS, DS4_CONTEXTS,
    MM3_CONTEXTS, QFN_CONTEXTS, hy4_fit.CONTEXTS, ik2_fit.CONTEXTS - and the two Mac lists).

CPU only, no engine, no GPU: it reads saguaro.py's tables and the page and matches them.
Run: python tools/test_models_doc.py
"""
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import saguaro as maya  # noqa: E402
import maya_quants as Q  # noqa: E402
from families import ling as LINGF  # noqa: E402

PAGES = {n: (ROOT / "docs" / "models" / n).read_text(encoding="utf-8") for n in (
    "glm-5.3-flash.md", "deepseek-v4.1-flash.md", "minimax-m3.1-flash.md", "hy4-flash.md",
    "ling-3.2-air.md", "inkling-2-mini.md", "qwen3.8-flash-next.md", "qwen4-35b-a3b.md",
    "ernie-5.5-flash.md", "nemochonk.md", "glimmer.md")}
DOC = (ROOT / "docs" / "MODELS.md").read_text(encoding="utf-8")
FLAT = " ".join(DOC.split())                       # (a page's line wraps are not part of a sentence)


PAGES_BY_HEADING = {}


def section(heading):
    """The text of one model's page, by its '## ' heading in docs/MODELS.md (commas dropped, so the context
    menu matches whether the page writes 32768 or 32,768)."""
    try:
        return " ".join(PAGES[PAGES_BY_HEADING[heading]].split()).replace(",", "")
    except KeyError:
        raise AssertionError(f"docs/MODELS.md has no '## {heading}' section pointing at a model page")


def glm_name(key):
    """A GLM download as the page names it: its Maya tier, or 'EXL3 3.05' / 'EXL3 4.05'."""
    return Q.tier("glm", key) or ("EXL3 " + key.split("-")[1].replace("bpw", ""))


def ds4_keys():
    """The files choose_ds4_quant lists on a PC that runs the EXL3 quants (NVIDIA V100 on, or AMD): the first
    screen's unsloth UD sizes, then - under "more published files" - the Maya sizes, the EXL3 quants, the abliterated
    ones and UD-IQ3_S (the 12-22 menu, PLAN-ds4-1017-unsloth)."""
    maya_pub = [k for k in maya.DS4_MAYA if maya.ds4_maya_published(k)]
    return list(maya.DS4_FIRST_SCREEN) + maya_pub + list(maya.DS4_EXL3) + list(maya.DS4_ABL) + \
        list(maya.DS4_MORE_LISTED)


# each offered quant, as its model page names it; a key with no name here fails the test, so a quant added to the
# setup's question has to be written onto the page too (the audit's own mapping, page line by page line)
DOC_NAMES = {
    ("deepseek", "maya-s"): "Maya-S", ("deepseek", "maya-xs"): "Maya-XS",
    ("deepseek", "abliterated-128g"): "Mix-128G", ("deepseek", "abliterated-256g"): "Mix-256G",
    ("deepseek", "gguf-q8"): "UD-Q8_K_XL", ("deepseek", "gguf-iq1_m"): "UD-IQ1_M",
    ("deepseek", "gguf-iq1_s"): "UD-IQ1_S", ("deepseek", "gguf-iq2_xxs"): "UD-IQ2_XXS",
    ("deepseek", "gguf-q2_k_xl"): "UD-Q2_K_XL", ("deepseek", "gguf-iq3_xxs"): "UD-IQ3_XXS",
    ("deepseek", "gguf-iq3_s"): "UD-IQ3_S", ("deepseek", "exl3"): "EXL3 2.9",
    ("deepseek", "exl3-3.5"): "EXL3 3.5",
    ("minimax", "exl3"): "EXL3 3.5", ("minimax", "gguf-xs"): "Maya-XS", ("minimax", "gguf-s"): "Maya-S",
    ("qfn", "ud-q4_k_xl"): "UD-Q4_K_XL", ("qfn", "q8_0"): "Q8_0", ("qfn", "gsq-iq3_s"): "GSQ-RCO IQ3_S",
    ("qfn", "gsq-coder-iq1_m"): "GSQ-RCO Coder IQ1_M", ("qfn", Q.CYBER_FROST_QUANT): "CYBER-FROST-3.8 Q5_K_M",
    ("hy4", "maya-xs"): "Maya-XS", ("hy4", "maya-s"): "Maya-S", ("hy4", "maya-m"): "Maya-M",
    ("hy4", "maya-l"): "Maya-L",
    ("ik2", Q.IK2_QUANT): "UD-Q4_K_XL", ("ik2", "strata-sq-20"): "SQ-20", ("ik2", "strata-sq-15"): "SQ-15",
    ("ik2", "strata-sq-10"): "SQ-10",
    ("ling", "maya-s"): "Maya-S", ("ling", "maya-m"): "Maya-M", ("ling", "maya-l"): "Maya-L",
    ("ernie", "ernie-xs"): "Maya-XS", ("ernie", "ernie-s"): "Maya-S", ("ernie", "ernie-m"): "Maya-M",
    # NemoChonk's offered geometry (the setup's menu picks the pack; the packs are a sub-choice the page names
    # under the geometry, not a (family, key) of its own here).  Flash is not offered in this release
    # (PLAN-nc-gl-quant-menu.md: no measured run on our engine yet) - no (nemochonk, flash) here until one shows.
    ("nemochonk", "nano"): "Nano",
}

# the setup's questions, per family: the (family, key) pairs it offers on a PC that can run everything
OFFERED = {
    # (the unlisted UD quants - unsloth's ladder, PLAN-glm-unsloth-prep - are catalogue entries the setup's screen
    #  does not offer until part B passes, so the page is not asked for them yet)
    "glm": [("glm", k) for k in maya.MODELS if k not in maya.MODELS_BY_HAND and k not in maya.UNLISTED],
    "deepseek": [("deepseek", k) for k in ds4_keys()],
    "minimax": [("minimax", k) for k in ("exl3", "gguf-xs", "gguf-s")
                if k == "exl3" or maya.mm3_gguf_published(k)],
    "qfn": [("qfn", k) for k in Q.QFN_QUANTS],
    "hy4": [("hy4", k) for k in maya.HY4_QUANTS if maya.hy4_published(k)],
    "ik2": [("ik2", k) for k in Q.IK2_QUANTS if maya.ik2_published(k)],
    "ling": [("ling", k) for f, k, _, _ in Q.QUANTS if f == "ling"],
    "ernie": [("ernie", k) for k in maya.ERNIE_QUANTS],
    "qwen4": [("qwen4", f"{m}-{q}") for m in maya.Q4F.released() for q in maya.Q4F.offered(m)],
    # the model host's two families: NemoChonk offers Nano only in this release (Flash is held - PLAN-nc-gl-
    # quant-menu.md, no measured run on our engine yet); Muse Glimmer's menu packs are a sub-choice of the family,
    # no quant key to offer
    "nemochonk": [("nemochonk", "nano")],
    "glimmer": [],
}
DOC_NAMES.update({("qwen4", f"{m}-{q}"): e["quants"][q]["type"] for m, e in maya.Q4F.models().items()
                  for q in e["quants"]})
MODEL_NAMES = {"glm": "GLM-5.3", "deepseek": "DeepSeek-V4.1", "minimax": "MiniMax M3.1", "qfn": "Qwen3.8-Flash-Next",
               "hy4": "Hy4-Flash", "ik2": "Inkling 2 Mini", "ling": "Ling-3.2-air",
               "ernie": "ERNIE-5.5-Flash-Preview", "qwen4": "Qwen4-35B-A3B",
               "nemochonk": "NemoChonk", "glimmer": "Muse Glimmer 1.5 30B"}
HEADINGS = {"glm": "GLM-5.3-Flash", "deepseek": "DeepSeek-V4.1-Flash-1017", "minimax": "MiniMax-M3.1-Flash",
            "qfn": "Qwen3.8-Flash-Next (saguaro-qfn)", "hy4": "Hy4-Flash", "ik2": "Inkling 2 Mini",
            "ling": "Ling-3.2-air", "ernie": "ERNIE-5.5-Flash", "qwen4": "Qwen4 (saguaro-qfn)",
            "nemochonk": "NemoChonk", "glimmer": "Muse Glimmer 1.5 30B"}
PAGE_FILES = {"glm": "glm-5.3-flash.md", "deepseek": "deepseek-v4.1-flash.md", "minimax": "minimax-m3.1-flash.md",
              "qfn": "qwen3.8-flash-next.md", "hy4": "hy4-flash.md", "ik2": "inkling-2-mini.md",
              "ling": "ling-3.2-air.md", "ernie": "ernie-5.5-flash.md", "qwen4": "qwen4-35b-a3b.md",
              "nemochonk": "nemochonk.md", "glimmer": "glimmer.md"}
PAGES_BY_HEADING.update({HEADINGS[f]: PAGE_FILES[f] for f in HEADINGS})
CONTEXTS = {"glm": maya.CONTEXTS, "deepseek": maya.DS4_CONTEXTS, "minimax": maya.MM3_CONTEXTS,
            "qfn": maya.QFN_CONTEXTS, "hy4": maya.HY4F.CONTEXTS, "ik2": maya.IK2F.CONTEXTS,
            "ling": LINGF.CONTEXTS, "ernie": maya.ERNIE_CONTEXTS, "qwen4": maya.Q4F.catalog()["contexts"],
            "nemochonk": maya.NEMOCHONK_CONTEXTS, "glimmer": maya.GLIMMER_CONTEXTS}
MENU = re.compile(r"the menu runs from (\d+) to (\d+) tokens", re.I)


class ModelsDoc(unittest.TestCase):
    def test_models_md_points_at_every_page(self):
        for family, heading in HEADINGS.items():
            self.assertIn(f"## {heading}", DOC, f"docs/MODELS.md has no '## {heading}' section")
            self.assertIn(f"](models/{PAGE_FILES[family]})", DOC,
                          f"docs/MODELS.md does not link {family} to its page")

    def test_every_model_is_on_the_page(self):
        for family, name in MODEL_NAMES.items():
            self.assertIn(name, section(HEADINGS[family]),
                          f"{family} ({name}) is not named under its own '## ' heading")
            self.assertIn(family, maya.FAMILIES, f"{family} is not a model of the setup")
        self.assertEqual(len(MODEL_NAMES), len(maya.FAMILIES),
                         "the setup gained or lost a model family: the model pages and this test both need it")

    def test_every_offered_quant_is_on_the_page(self):
        for family, keys in OFFERED.items():
            text = section(HEADINGS[family])
            for fam, key in keys:
                name = glm_name(key) if family == "glm" else DOC_NAMES.get((fam, key))
                self.assertIsNotNone(name, f"the setup offers {Q.shown(fam, key)} but this test has no page name "
                                           "for it: name it here and on the model page")
                self.assertIn(name, text, f"the setup offers {Q.shown(fam, key)}; the '{HEADINGS[family]}' section "
                                          "of the model page does not name it")

    def test_no_undocumented_quant_slipped_into_a_question(self):
        """The lists this test reads are the setup's own: a quant that left MODELS_BY_HAND (or gained a place in a
        question) has to be written onto the page, not just added to the code."""
        for family, keys in OFFERED.items():
            for fam, key in keys:
                if family == "glm":
                    self.assertNotIn(key, maya.MODELS_BY_HAND, key)
                elif family == "deepseek":
                    self.assertTrue(key in maya.DS4_FIRST_SCREEN + maya.DS4_MAYA + tuple(maya.DS4_EXL3) +
                                    maya.DS4_ABL + maya.DS4_MORE_LISTED, f"{key} is not a listed DeepSeek quant")
        self.assertNotIn("EXL3-sc_4.10bpw", [k for _, k in OFFERED["glm"]])   # (still by hand only)

    def test_context_menus_are_the_setups(self):
        for family, ctx in CONTEXTS.items():
            text = section(HEADINGS[family])
            hits = MENU.findall(text)
            self.assertEqual(len(hits), 1, f"{HEADINGS[family]} page: state its context menu once as "
                                           "'Its context menu: N to M tokens'")
            lo, hi = int(hits[0][0]), int(hits[0][1])
            self.assertEqual((lo, hi), (min(ctx), max(ctx)),
                             f"{HEADINGS[family]} page says {lo} to {hi}, the setup offers "
                             f"{min(ctx)} to {max(ctx)}")

    def test_the_mac_menus_are_the_setups(self):
        self.assertIn(f"stops at {max(maya.GLM_METAL_CONTEXTS)}", section(HEADINGS["glm"]),
                      "the Mac's GLM menu")
        self.assertIn(f"{min(maya.QFN_METAL_CONTEXTS)} to {max(maya.QFN_METAL_CONTEXTS)}", section(HEADINGS["qfn"]),
                      "the Mac's Qwen3.8-Flash-Next menu")
        qfn = section(HEADINGS["qfn"])
        for key in maya.QFN_METAL_QUANTS:            # (the page says which two quants a Mac gets)
            self.assertIn(Q.quant_name("qfn", key), qfn, f"the Mac offers {Q.shown('qfn', key)}")
        for key in Q.QFN_QUANTS:
            if key not in maya.QFN_METAL_QUANTS:
                self.assertIn("not set up on a Mac", section(HEADINGS["qfn"]), key)

    def test_platform_gates_are_said(self):
        """The two gates a user picks a model by: Hy4-Flash is offered on AMD without being the recommendation there,
        and the Mac runs five of the models (GLM-5.3-Flash, Qwen3.8-Flash-Next, Qwen4, Inkling 2 Mini, Muse Glimmer)."""
        self.assertIn("HY4_AMD_RECOMMENDED", section(HEADINGS["hy4"]),
                      "the Hy4-Flash page should say it is offered on AMD and not recommended there")
        self.assertEqual(maya.HY4_AMD_RECOMMENDED, False)
        metal = [f for f in maya.FAMILIES if not maya.family_unavailable(f, "metal")]
        self.assertEqual(sorted(metal), ["glimmer", "glm", "ik2", "qfn", "qwen4"])
        self.assertIn("METAL.md", FLAT)


if __name__ == "__main__":
    unittest.main()
