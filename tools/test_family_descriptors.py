"""tools/test_family_descriptors.py - the family descriptors (PLAN-p11-family-descriptors item 1, PLAN-migration
P11 item 2): one descriptor file per model family carries the family's setup facts - name, engine binary, quants
and their files, vision companion, drafter, default context/parallel rules, supported backends - and saguaro.py
reads them instead of carrying per-family branches of its own.  A new family is a new descriptor file
(families/<family>.py, registered in families.ORDER), documented in docs/SETUP.md.

Pinned here, against the values the branches carried before the descriptors (the setup's golden transcripts -
tools/test_setup_*.py - keep the user-visible outputs identical):

- the family list and its order (the model question's rows), every family's shown name and its --model ids;
- the bl26 CC_FLOORS table and each family's engine floor (the fit models' MIN_CC constants, dissolved into
  the descriptors - item 2);
- family_target / the engine's build target and binary stem, and which families answer --plan --json (the
  engine's planner, p3-plan-at-load: saguaro-qfn's families, qfn and qwen4);
- the supported backends (the Metal engines: GLM-5.3-Flash, Qwen3.8-Flash-Next, Qwen4 and Inkling 2 Mini);
- the default context menus and recommendations, the --parallel rules and the engines' own caps;
- the quants' name tables and their manifests' paths on disk, GLM's catalogue (MODELS, moved verbatim),
  DFLASH and the QFN vision config;
- the descriptors' own shape: every registered family has a file, every file registers, every field the
  loader requires is there.

    python -m unittest tools.test_family_descriptors -v
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import families  # noqa: E402
import maya_quants as Q  # noqa: E402
import saguaro as maya  # noqa: E402


class TestDescriptorFiles(unittest.TestCase):
    def test_every_registered_family_has_a_file_and_every_file_is_registered(self):
        files = {p.stem for p in (ROOT / "families").glob("*.py") if p.stem != "__init__"}
        self.assertEqual(files, set(families.ORDER))
        for family in families.ORDER:
            self.assertEqual(families.describe(family).FAMILY, family)

    def test_every_descriptor_carries_the_fields(self):
        for family in families.FAMILIES:
            d = families.describe(family)
            for key in families._REQUIRED:
                self.assertTrue(hasattr(d, key), f"{family} misses {key}")
            for key in ("target", "exe", "planner"):
                self.assertIn(key, d.ENGINE, f"{family} ENGINE misses {key}")
            for key in ("supported", "max", "why"):
                self.assertIn(key, d.PARALLEL, f"{family} PARALLEL misses {key}")
            self.assertIsInstance(d.BACKENDS, tuple)
            self.assertTrue(d.BACKENDS)

    def test_the_loader_checks_a_bad_descriptor(self):
        class _Bad:
            FAMILY = "glm"
        with self.assertRaises(AttributeError):
            families._check(_Bad, "glm")


class TestFamiliesAndNames(unittest.TestCase):
    def test_family_list_and_order(self):
        # (the model question's rows, in their order - the setup's golden transcripts read it)
        self.assertEqual(families.FAMILIES,
                         ("glm", "deepseek", "minimax", "qfn", "qwen4", "hy4", "ling", "ik2", "ernie",
                          "nemochonk", "glimmer"))
        self.assertEqual(maya.FAMILIES, families.FAMILIES)

    def test_shown_names(self):
        self.assertEqual(maya.FAMILY_SHOWN,
                         {"glm": "GLM-5.3-Flash", "deepseek": "DeepSeek-V4.1-Flash-1017",
                          "minimax": "MiniMax-M3.1-Flash", "qfn": "Qwen3.8-Flash-Next (saguaro-qfn)",
                          "qwen4": "Qwen4 (saguaro-qfn)", "hy4": "Hy4-Flash", "ling": "Ling-3.2-air",
                          "ik2": "Inkling 2 Mini", "ernie": "ERNIE-5.5-Flash", "nemochonk": "NemoChonk",
                          "glimmer": "Muse Glimmer 1.5 30B"})
        # (the shared name table agrees: maya_quants.MODEL / SHOWN / ERNIE are the same names)
        self.assertEqual(families.describe("qfn").NAME, Q.QFN_SHOWN)
        self.assertEqual(families.describe("ernie").NAME, Q.ERNIE)
        for family in ("hy4", "ik2", "ling"):
            self.assertEqual(families.describe(family).NAME, Q.MODEL[family])
            self.assertEqual(families.describe(family).SHOWN, Q.SHOWN[family])

    def test_model_ids_map_to_their_family(self):
        self.assertEqual(families.ids_map(),
                         {"DeepSeek-V4.1-Flash-1017": "deepseek", "DeepSeek-V4.1-Flash-1214": "deepseek",
                          "MiniMax-M3.1-Flash": "minimax", "Qwen3.8-Flash-Next": "qfn", "Qwen4": "qwen4",
                          "Hy4-Flash": "hy4", "Ling-3.2-air": "ling", "Inkling-2-Mini": "ik2",
                          "ERNIE-5.5-Flash": "ernie", "NemoChonk": "nemochonk",
                          "NemoChonk-Nano-95B-A7B": "nemochonk", "NemoChonk-Flash-422B-A24B": "nemochonk",
                          "Muse-Glimmer-1.5-30B": "glimmer"})
        # (choose_family reads it: a name the map does not carry is GLM's, the model question's default)
        self.assertEqual(families.ids_map().get(maya.QWEN4, "glm"), "qwen4")


class TestEngineAndBackends(unittest.TestCase):
    def test_build_targets(self):
        self.assertEqual(maya.family_target("glm"), "maya")
        self.assertEqual(maya.family_target("deepseek"), "maya-ds4")
        self.assertEqual(maya.family_target("minimax"), "maya-mm3")
        self.assertEqual(maya.family_target("qfn"), "saguaro-qfn")
        self.assertEqual(maya.family_target("qwen4"), "saguaro-qfn")
        self.assertEqual(maya.family_target("hy4"), maya.HY4_TARGET)
        self.assertEqual(maya.family_target("ik2"), maya.IK2_TARGET)
        self.assertEqual(maya.family_target("ling"), maya.LING_TARGET)
        self.assertEqual(maya.family_target("ernie"), "maya-ds4")   # (DeepSeek's engine; its configs read
        #  "deepseek" - family_target("ernie") was the .get's "maya" default, a path nothing takes)
        self.assertEqual(maya.family_target("nemochonk"), "saguaro-model")   # (the model host serves the family)
        self.assertEqual(maya.family_target("glimmer"), "saguaro-model")
        self.assertEqual(maya.family_target("no-such-family"), "maya")   # (as the old .get's own default)

    def test_engine_binary_stems(self):
        self.assertEqual(families.engine_exe("glm"), "saguaro-glm")
        self.assertEqual(families.engine_exe("deepseek"), "saguaro-ds4")
        self.assertEqual(families.engine_exe("minimax"), "saguaro-mm3")
        self.assertEqual(families.engine_exe("qfn"), "saguaro-qfn")
        self.assertEqual(families.engine_exe("qwen4"), "saguaro-qfn")
        self.assertEqual(families.engine_exe("hy4"), "saguaro-hy4")
        self.assertEqual(families.engine_exe("ik2"), "saguaro-ik2")
        self.assertEqual(families.engine_exe("ling"), "saguaro-ling")
        self.assertEqual(families.engine_exe("ernie"), "saguaro-ds4")
        self.assertEqual(families.engine_exe("nemochonk"), "saguaro-model")
        self.assertEqual(families.engine_exe("glimmer"), "saguaro-model")

    def test_the_planners(self):
        # (p3-plan-at-load: saguaro-qfn answers --plan --json; the setup's fit check and --update's CTX-8
        #  read it.  The model host answers it for NemoChonk and Muse Glimmer (the families it serves).
        #  The rest answer with their descriptor's rules until their engine's planner lands, P7.)
        self.assertEqual(families.planner_families(), ("qfn", "qwen4", "nemochonk", "glimmer"))
        self.assertTrue(families.planner("qfn"))
        self.assertTrue(families.planner("qwen4"))
        self.assertTrue(families.planner("nemochonk"))
        self.assertTrue(families.planner("glimmer"))
        for family in ("glm", "deepseek", "minimax", "hy4", "ling", "ik2", "ernie"):
            self.assertFalse(families.planner(family))

    def test_supported_backends(self):
        self.assertEqual(families.backend_families("metal"), ("glm", "qfn", "qwen4", "ik2", "glimmer"))
        for family in families.FAMILIES:
            self.assertTrue(families.supports_backend(family, "cuda"))
            self.assertTrue(families.supports_backend(family, "hip"))
        # (the Metal engines are exactly the five the NO_ENGINE line names)
        self.assertEqual(sorted(maya.NO_ENGINE["metal"]),
                         ["deepseek", "ernie", "hy4", "ling", "minimax", "nemochonk"])
        self.assertEqual(maya.NO_ENGINE["metal"]["ernie"],
                          "Saguaro's Mac (Metal) engines run GLM-5.3-Flash, Qwen3.8-Flash-Next, Qwen4, "
                          "Inkling 2 Mini and Muse Glimmer 1.5 30B only")

    def test_compute_capability_floors(self):
        # (the bl26 table: the families' floors, in the alternatives sentence's order - the same numbers the
        #  branches carried before the descriptors, and now the engine floors of their own: the fit models'
        #  MIN_CC constants dissolved into the descriptors, PLAN-p11-family-descriptors item 2)
        self.assertEqual(maya.CC_FLOORS, (("glm", 60), ("deepseek", 61), ("qfn", 60), ("qwen4", 60),
                                          ("ik2", 60), ("ling", 61)))
        self.assertEqual(dict(maya.CC_FLOORS)["glm"], maya.MIN_CC)
        self.assertEqual(dict(maya.CC_FLOORS)["deepseek"], maya.DS4_MIN_CC)
        self.assertEqual(dict(maya.CC_FLOORS)["qfn"], families.min_cc("qfn"))
        self.assertEqual(dict(maya.CC_FLOORS)["qwen4"], families.min_cc("qfn"))
        self.assertEqual(dict(maya.CC_FLOORS)["ik2"], families.min_cc("ik2"))
        self.assertEqual(dict(maya.CC_FLOORS)["ling"], families.min_cc("ling"))
        # (the descriptor's floors are the engine's own: Hy4's and ERNIE's ride their engines' gates)
        self.assertEqual(families.min_cc("hy4"), 70)
        self.assertEqual(families.min_cc("ernie"), maya.DS4_MIN_CC)
        self.assertIsNone(families.min_cc("minimax"))   # (gates dynamically: mm3_min_cc, SAGUARO_MM3_MIN_CC)
        # (the model host's two families: Pascal 6.1 - the Tesla P40 on the engine's FP32 / DP4A kernels)
        self.assertEqual(families.min_cc("nemochonk"), 61)
        self.assertEqual(families.min_cc("glimmer"), 61)


class TestContextsAndParallel(unittest.TestCase):
    def test_default_contexts(self):
        self.assertEqual(maya.CONTEXTS, [8192, 32768, 65536, 131072, 262144, 524288, 1048576])
        self.assertEqual(maya.GLM_METAL_CONTEXTS, [8192, 32768, 65536, 131072])
        self.assertEqual(maya.DEFAULT_CONTEXT, 32768)
        six = [32768, 65536, 131072, 262144, 524288, 1048576]
        self.assertEqual(maya.DS4_CONTEXTS, six)
        self.assertEqual(maya.DS4_DEFAULT_CONTEXT, 65536)
        self.assertEqual(maya.MM3_CONTEXTS, six)
        self.assertEqual(maya.MM3_DEFAULT_CONTEXT, 65536)
        self.assertEqual(maya.QFN_CONTEXTS, six)
        self.assertEqual(maya.QFN_DEFAULT_CONTEXT, 65536)
        self.assertEqual(maya.ERNIE_CONTEXTS, six)
        self.assertEqual(maya.ERNIE_DEFAULT_CONTEXT, 32768)
        # (Hy4's and Ling's menus come from their fit planners until their engines plan; Qwen4's from the
        #  catalog; Inkling's from its layout)
        self.assertIsNone(families.describe("qwen4").CONTEXTS)
        self.assertIsNone(families.describe("qwen4").DEFAULT_CONTEXT)

    def test_parallel_rules(self):
        self.assertEqual(sorted(maya.PARALLEL_FAMILIES),
                         ["deepseek", "glimmer", "glm", "ling", "minimax", "nemochonk", "qfn", "qwen4"])
        self.assertEqual(set(maya.PARALLEL_FAMILIES), set(families.parallel_families()))
        self.assertEqual(maya.PARALLEL_ENGINE_MAX,
                         {"glm": (8, "the setup's menu stops at 8 (the product's ceiling until p2-concurrency-above-8); "
                                     "the engine's own 1..8 cap is gone (PLAN-p7-glm-port-1) - the runtime's admission "
                                     "is the bound"),
                          "deepseek": (8, "DeepSeek-V4.1-Flash's engine needs a whole number from 1 to 8 for --parallel"),
                          "minimax": (8, "MiniMax-M3.1-Flash's engine clamps --parallel to 8"),
                          "qfn": (32, "Qwen3.8-Flash-Next's batch window holds 8 rows; a layer split runs more in "
                                      "pipelined groups and the engine says how many it uses"),
                          "qwen4": (32, "Qwen3.8-Flash-Next's batch window holds 8 rows; a layer split runs more in "
                                        "pipelined groups and the engine says how many it uses")})
        # (Ling's cap is the card's memory, not a number: supported, no cap)
        self.assertIn("ling", maya.PARALLEL_FAMILIES)
        self.assertNotIn("ling", maya.PARALLEL_ENGINE_MAX)
        for family in ("hy4", "ik2", "ernie"):
            self.assertNotIn(family, maya.PARALLEL_FAMILIES)


class TestQuantsAndFiles(unittest.TestCase):
    def test_glm_catalogue(self):
        # (MODELS moved verbatim from saguaro.py into families/glm.py - the family's quants and their files)
        self.assertIs(maya.MODELS, families.describe("glm").MODELS)
        self.assertEqual(list(maya.MODELS),
                         ["Maya-S-v2-IQ2_XXS", "Maya-S24", "Maya-XS-IQ1_S", "Maya-M", "Maya-M-Derisked",
                          "Maya-L", "UD-IQ1_S", "UD-IQ2_XXS", "UD-IQ3_XXS", "UD-IQ4_XS",
                          "EXL3-3.05bpw", "EXL3-4.05bpw", "EXL3-sc_4.10bpw"])
        entry = maya.MODELS["Maya-S-v2-IQ2_XXS"]
        self.assertEqual(entry["shards"], 3)
        self.assertEqual(entry["sha256"]["GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-00001-of-00003.gguf"][0],
                         "e56ef50efd71d81ddf6249e08bd2ef5af96ed348c2b7a004491d46168d0ecaa7")
        self.assertEqual(entry["vision"]["mmproj"], "mmproj-GLM-5.3-Flash-F16.gguf")
        # (PLAN-glm-unsloth-prep A1/A2/A4: unsloth's UD ladder - pinned to the repo's revision, every shard's sha256
        #  from the HF tree; off the setup's screen until part B passes (UNLISTED); the default stays Maya-S-v2
        #  (DEFAULT_QUANT); their vision is unsloth's mmproj-F16 with the tokenizer from the model's own GGUF)
        self.assertEqual(families.describe("glm").UNLISTED, ("UD-IQ1_S", "UD-IQ2_XXS", "UD-IQ3_XXS", "UD-IQ4_XS"))
        self.assertEqual(families.describe("glm").QUANTS["default"], "Maya-S-v2-IQ2_XXS")
        self.assertEqual(families.describe("glm").DEFAULT_QUANT, "Maya-S-v2-IQ2_XXS")
        ud = maya.MODELS["UD-IQ2_XXS"]
        self.assertEqual((ud["repo"], ud["revision"], ud["folder"], ud["shards"]),
                         ("unsloth/GLM-5.3-Flash-GGUF", "a38483c8cd5df544f53d70fb281afe97369d5ab6", "UD-IQ2_XXS", 4))
        self.assertEqual(ud["download_gb"], 101.8)
        self.assertEqual(ud["sha256"]["GLM-5.3-Flash-UD-IQ2_XXS-00001-of-00004.gguf"],
                         "337870cefce5fb34b2aa3ade54a0fbf61676697f7f9a906670c20edde74561f4")
        self.assertEqual(ud["vision"]["mmproj"], "mmproj-F16.gguf")
        self.assertEqual(ud["vision"].get("vocab_from"), "model")   # (the tokenizer from the user's own GGUF)
        self.assertNotIn("vocab", ud["vision"])                     # (no Maya file for a UD install)

    def test_dflash2_drafter(self):
        self.assertEqual(maya.DFLASH,
                         {"repo": "Anbeeld/GLM-5.3-Flash-DFlash2-GGUF",
                          "revision": "f3569acb7f9cee95e66d24442d75536eb00ab842",
                          "file": "GLM-5.3-Flash-DFlash2-Q4_K_M.gguf", "bytes": 697017248,
                          "sha256": "f4158ffb805b26c4fe439669c2009908a80ea89e1576ecea4d03eaded18f017c",
                          "license": "CC BY-NC-ND 4.0"})
        self.assertIs(maya.DFLASH, families.describe("glm").DRAFTER["dflash2"])

    def test_quant_name_tables(self):
        self.assertEqual(maya.DS4_QUANTS, families.describe("deepseek").QUANTS["shown"])
        self.assertEqual(maya.DS4_QUANTS["gguf-q8"], "UD-Q8_K_XL")
        self.assertEqual(maya.DS4_QUANTS["exl3"], "EXL3 2.9bpw")
        self.assertEqual(maya.MM3_QUANTS, families.describe("minimax").QUANTS["shown"])
        self.assertEqual(maya.MM3_QUANTS["exl3"], "EXL3 3.5 bits")
        self.assertEqual(families.describe("ernie").QUANTS["shown"], Q.ERNIE_QUANTS)
        self.assertEqual(maya.HY4_DEFAULT_QUANT, "maya-s")
        self.assertEqual(maya.QFN_DEFAULT_QUANT, "ud-q4_k_xl")
        self.assertEqual(maya.QFN_RECOMMEND, ("ud-q4_k_xl", Q.GSQ_IQ3_S, Q.GSQ_CODER_IQ1_M))

    def test_manifests_are_on_disk(self):
        for family in families.FAMILIES:
            quants = families.describe(family).QUANTS
            for key in ("manifest", "gguf_manifest", "catalog"):
                rel = quants.get(key)
                if rel:
                    self.assertTrue((ROOT / rel).is_file(), f"{family}: {rel} missing")

    def test_qfn_vision_config(self):
        self.assertEqual(maya.QFN_VISION, {"max_tokens": 1024, "elastic": True, "elastic_mib": 1536,
                                           "elastic_idle_s": 30, "elastic_keep_s": 600})
        self.assertEqual(maya.MM3_COMPANIONS, "MiniMax-M3.1-Flash-companions")
        self.assertEqual(maya.MM3_VISION_FILES,
                         ("config.json", "preprocessor_config.json", "model-vision-00001-of-00001.safetensors"))


class TestSharedTableAgrees(unittest.TestCase):
    def test_maya_quants_families_are_a_subset(self):
        # (maya_quants.FAMILIES is the config-reading list - no qwen4 / ernie rows of their own; every name
        #  in it is a setup family)
        for family in Q.FAMILIES:
            self.assertIn(family, families.FAMILIES)

    def test_the_descriptor_is_the_single_source_for_what_it_carries(self):
        # (the aliases saguaro.py kept under their old names read the descriptors, not their own literals)
        self.assertIs(maya.CONTEXTS, families.describe("glm").CONTEXTS)
        self.assertIs(maya.DS4_CONTEXTS, families.describe("deepseek").CONTEXTS)
        self.assertIs(maya.QFN_CONTEXTS, families.describe("qfn").CONTEXTS)
        self.assertIs(maya.ERNIE_CONTEXTS, families.describe("ernie").CONTEXTS)
        self.assertIs(maya.MM3_CONTEXTS, families.describe("minimax").CONTEXTS)


if __name__ == "__main__":
    unittest.main()