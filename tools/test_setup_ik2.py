"""tools/test_setup_ik2.py - Inkling 2 Mini (saguaro-ik2) in the setup: its names and setup ids, the pinned manifest,
the layout for one card or two (ik2_fit.py: the two measured on Tesla T4s, a 24 GB card), the one-line refusals, the
model the setup recommends for a small PC, the tokenizer step, the config it writes (its pictures too) and a start of
it.  No GPU, no network.

    python -m unittest tools.test_setup_ik2 -v
"""
from pathlib import Path
import io
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import saguaro as maya  # noqa: E402
import maya_quants as Q  # noqa: E402
from families import ik2 as F  # noqa: E402
from tools import engine_lines  # noqa: E402


def args(**kw):
    base = dict(model=maya.IK2, hy4_quant=None, mm3_quant=None, ds4_quant=None, model_dir=None, models_dir=None,
                gguf_dir=None, draft=None, backend="cuda", yes=True, check=False, port=None, host=None, api_key=None,
                env=[], no_vision=False, context=None, gpus=None, gpu=None, nvcc=None, repack=False, parallel=None,
                drafting=None)
    base.update(kw)
    return SimpleNamespace(**base)


def t4(index=0, gib=15.0, arch="75", name="Tesla T4"):
    return {"index": index, "name": name, "arch": arch, "vram_gb": float(gib), "driver": "580.0"}


def card(gib, index=0, arch="86", name="NVIDIA GeForce RTX 3090"):
    return {"index": index, "name": name, "arch": arch, "vram_gb": float(gib), "driver": "580.0"}


def amd(arch, gib, index=0, **kw):
    return {"index": index, "name": "AMD Radeon", "arch": arch, "vram_gb": float(gib), **kw}


def refusal(fn):
    """The text a fail() printed, and that it stopped (SystemExit)."""
    out = io.StringIO()
    with patch("sys.stdout", new=out), patch.object(maya.S, "UI", None):
        try:
            fn()
        except SystemExit:
            return out.getvalue()
    raise AssertionError("no refusal: " + out.getvalue()[-400:])


class Names(unittest.TestCase):
    def test_shown_and_ids(self):
        self.assertEqual(Q.shown("ik2", Q.IK2_QUANT, 18.27), "Inkling 2 Mini · unsloth UD-Q4_K_XL (18 GB)")
        self.assertEqual(Q.config_stem("ik2", Q.IK2_QUANT), "maya-inkling-2-mini")
        for name in ("inkling-2-mini", "Inkling-2-Mini", "inkling-2-mini-ud-q4_k_xl", "ik2-mini", "INKLING2-MINI"):
            self.assertEqual(Q.resolve(name), ("ik2", Q.IK2_QUANT), name)
        self.assertIsNone(Q.resolve("inkling-2-small"))
        self.assertEqual((maya.IK2, maya.IK2_SHOWN, maya.IK2_MODEL_NAME),
                         ("Inkling-2-Mini", "Inkling 2 Mini", "inkling-2-mini"))
        self.assertIn("ik2", maya.FAMILIES)
        self.assertEqual(maya.IK2_EXE.name, "saguaro-ik2.exe" if maya.WIN else "saguaro-ik2")

    def test_the_engine_path_derives_exe_on_windows(self):
        """saguaro-ik2 builds as build/saguaro-ik2.exe on Windows (MSVC and the HIP SDK's clang-cl both append it, as
        windows.yml's saguaro-hy4.exe does for the sibling), and set_up_ik2's "the engine was not built" gate checks
        IK2_EXE.exists() - so IK2_EXE, like EXE / DS4_EXE / MM3_EXE / qfn_exe(), has to carry the .exe there, or the
        offered Windows setup stops on an engine it has just compiled, writes a config naming a file that does not
        exist and misses build_step's already-compiled shortcut."""
        saved = {n: getattr(maya, n) for n in ("BUILD", "EXE", "STAMP", "DS4_EXE", "MM3_EXE", "HY4_EXE",
                                               "IK2_EXE", "LING_EXE")}

        def restore():
            for n, v in saved.items():
                setattr(maya, n, v)
        self.addCleanup(restore)              # (select_build_backend writes module globals: nothing leaks onward)
        with tempfile.TemporaryDirectory() as root:
            for win, name in ((True, "saguaro-ik2.exe"), (False, "saguaro-ik2")):
                with patch.object(maya, "ROOT", Path(root)), patch.object(maya, "WIN", win):
                    maya.select_build_backend("cuda")
                    self.assertEqual(maya.IK2_EXE, Path(root) / "build" / name)

    def test_model_option(self):
        a = args(model="inkling-2-mini")
        self.assertIsNone(maya.model_option(a))
        self.assertEqual(a.model, maya.IK2)
        self.assertEqual(maya.choose_family(a, {}), "ik2")

    def test_defaults(self):
        """The setup's config: the model's own sampling, its template's default level by name.  Since u85 a config
        written by hand gets that level too: is_ik2_mini reads its GGUF name and takes the "ik2-mini" row (upstream
        v1.1.86's model_key rule) - the template's own 0.9, named; the family's "ik2" row is Inkling-2-Small's now,
        whose template defaults the same way, and "auto" there would hand the deferred Small a level its template
        names none of (serve/models.py's switch writes these values into a hand config as the setup wrote them)."""
        mini = {"exe": "/b/saguaro-ik2", "installer": {"family": "ik2", "ik2_quant": Q.IK2_QUANT}}
        self.assertEqual(Q.model_defaults(mini), ({"temperature": 1.0, "top_p": 1.0}, "high"))
        by_hand = {"exe": "build/saguaro-ik2", "args": ["--model", "Inkling-2-Mini-UD-Q4_K_XL.gguf"]}
        self.assertEqual(Q.model_defaults(by_hand), ({"temperature": 1.0, "top_p": 1.0}, "high"))
        self.assertEqual(Q.config_label(mini), "Inkling 2 Mini · unsloth UD-Q4_K_XL")
        self.assertEqual(Q.config_key(mini), Q.IK2_QUANT)


class Manifest(unittest.TestCase):
    def test_pinned(self):
        man = json.loads(maya.IK2_MANIFEST.read_text(encoding="utf-8"))
        self.assertRegex(man["revision"], r"^[0-9a-f]{40}$")
        self.assertEqual(man["repo"], "unsloth/Inkling-2-Mini-GGUF")
        self.assertEqual(list(man["files"]), [man["gguf"]])
        for name, (size, sha) in man["files"].items():
            self.assertGreater(size, 100 << 20, name)
            self.assertRegex(sha, r"^[0-9a-f]{64}$", name)

    def test_entry_and_urls(self):
        m = maya.ik2_entry()
        self.assertAlmostEqual(m["download_gb"], 17.63, places=1)
        url = maya.file_url(m, m["gguf"])
        self.assertEqual(url, f"https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/{m['revision']}/"
                              "Inkling-2-Mini-UD-Q4_K_XL.gguf")
        v = maya.ik2_vision_model()
        self.assertEqual(v["files"], {"mmproj-Inkling-2-Mini-BF16.gguf": 641805760})
        self.assertEqual((v["repo"], v["revision"], v["folder"]), ("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1", ""))
        self.assertEqual(maya.file_url(v, "mmproj-Inkling-2-Mini-BF16.gguf"),   # (its name on the Hub: hub_names)
                         "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/"
                         "8078d149286eec7193795413b9e0643da6d11fa1/mmproj-BF16.gguf")

    def test_drafter_pinned(self):
        """Drafting: the model's own drafter at a pinned revision, by size and sha256 (the ones docs/INKLING2.md
        lists) - the GGUF (Q8_0, unsloth's repo, under its name on the Hub) by default, the manifest's "amd" form on
        AMD; each form one file; mtp.safetensors from thinkingmachines' repo."""
        repo, rev = "unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1"
        hub = {"dspark-Inkling-2-Mini-Q8_0.gguf": "dspark-Inkling-2-Mini-Q8_0_Old.gguf"}
        doc = (maya.ROOT / "docs" / "INKLING2.md").read_text(encoding="utf-8")
        man = json.loads(maya.IK2_MANIFEST.read_text(encoding="utf-8"))["drafter"]
        for amd_pc, name in ((False, man["default"]), (True, man["amd"])):
            size, sha = man["files"][name]
            m = maya.ik2_drafter_model(amd_pc)
            self.assertEqual((m["repo"], m["revision"], m["folder"]), (repo, rev, ""))
            self.assertEqual(m["files"], {name: size})
            self.assertEqual(m["sha256"], {name: sha})
            self.assertAlmostEqual(m["download_gb"], size / 1e9)
            self.assertIn(sha, doc)
            self.assertEqual(maya.file_url(m, name), f"https://huggingface.co/{repo}/resolve/{rev}/{hub[name]}")
            self.assertEqual(maya.ik2_drafter_model(not amd_pc, name), m)       # (a form by its name)
        self.assertEqual(man["default"], "dspark-Inkling-2-Mini-Q8_0.gguf")
        self.assertEqual(man["files"]["dspark-Inkling-2-Mini-Q8_0.gguf"][1],
                         "2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773")
        self.assertEqual(maya.ik2_drafter_model(), maya.ik2_drafter_model(False))
        mtp = maya.ik2_drafter_model(False, "mtp.safetensors")
        self.assertEqual(maya.file_url(mtp, "mtp.safetensors"),
                         "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/"
                         "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/mtp.safetensors")

    def test_import_catalog_lists_it(self):
        cat = maya.import_catalog(Path("/models"))
        rels = {c["rel"]: c for c in cat}
        self.assertEqual(rels["Inkling-2-Mini/Inkling-2-Mini-UD-Q4_K_XL.gguf"]["size"], 17629759456)
        self.assertIn("Inkling-2-Mini/mmproj-Inkling-2-Mini-BF16.gguf", rels)


class Fit(unittest.TestCase):
    def test_one_t4(self):
        """One T4: the offload path (UD-Q4_K_XL's 14.7 GiB of experts do not fit beside the rest), a 32K context."""
        lay = F.layout([t4()])
        self.assertEqual([g["index"] for g in lay["gpus"]], [0])
        self.assertEqual(lay["args"], ["--gpus", "1", "--chunk", "2048", "--threads", "8"])
        self.assertEqual((lay["context"], lay["resident"], lay["path"], lay["measured"]), (32768, False, "offload", True))
        self.assertEqual(lay["env"], {"SAGUARO_IK2_ROOM_MB": "1024"})
        self.assertIn("40 tok/s", F.speeds(lay))
        self.assertIn("1x Tesla T4", F.speeds(lay))

    def test_pascal_no_chunk(self):
        """A Tesla P40 (CC 6.1, 24 GB) holds every expert: no --chunk, so the engine's Pascal default (auto: 8192 /
        4096 where every expert stays in VRAM) applies.  Pascal's offload path and other archs keep --chunk 2048."""
        p40 = card(24, arch="61", name="Tesla P40")
        self.assertTrue(F.pascal(p40))
        lay = F.layout([p40])
        self.assertEqual(lay["args"], ["--gpus", "1", "--threads", "8"])
        self.assertEqual((lay["resident"], lay["path"]), (True, "resident"))
        self.assertEqual(F.layout([card(24, arch="86")])["args"], ["--gpus", "1", "--chunk", "2048", "--threads", "8"])
        lay = F.layout([card(8, arch="61", name="NVIDIA GeForce GTX 1080")])
        self.assertEqual((lay["path"], lay["args"]), ("offload", ["--gpus", "1", "--chunk", "2048", "--threads", "8"]))
        self.assertFalse(F.pascal(t4()))
        self.assertFalse(F.pascal(card(16, arch="70")))

    def test_two_t4s(self):
        """Two T4s: the split, every expert in VRAM across them at 131072 (as measured)."""
        lay = F.layout([t4(2), t4(3)])
        self.assertEqual([g["index"] for g in lay["gpus"]], [2, 3])
        self.assertEqual(lay["args"], ["--gpus", "2", "--chunk", "8192", "--threads", "8"])
        self.assertEqual((lay["context"], lay["resident"], lay["path"], lay["measured"]), (131072, True, "split", True))
        self.assertIn("51 tok/s", F.speeds(lay))
        p = F.plan_two(15.0, 15.0, 131072)
        self.assertEqual((p["gpus"], p["layout"]), (2, "split"))

    def test_four_t4s_take_two_and_one_when_asked(self):
        cards = [t4(i) for i in range(4)]
        self.assertEqual(len(F.layout(cards)["gpus"]), 2)
        self.assertEqual(len(F.layout(cards, 1)["gpus"]), 1)

    def test_a_24_gb_card_holds_it_alone(self):
        lay = F.layout([t4(0), t4(1, 24.0, "86", "NVIDIA GeForce RTX 3090")])
        self.assertEqual(([g["index"] for g in lay["gpus"]], lay["resident"], lay["measured"]), ([1], True, False))
        self.assertEqual(lay["context"], 262144)                # (elastic start: 18.3 + the committed 1 GiB of F16
        self.assertEqual(F.big_context(24.0, "fp8"), 262144)    #  cache in 23.5; the ceiling costs ~0 until used)
        self.assertEqual(F.speeds(lay), "")                     # (nothing claimed for a card not measured)
        self.assertNotIn("SAGUARO_IK2_ROOM_MB", lay["env"])

    def test_small_cards_take_the_offload_path(self):
        """8 / 12 GB cards run too: the offload path, a share of the experts on the card growing with it."""
        lay = F.layout([card(8)])
        self.assertEqual((lay["path"], lay["measured"], lay["env"]), ("offload", False, {}))
        tiers = [F.plan(v, 32768) for v in (8.0, 12.0, 16.0)]
        self.assertTrue(all(p["layout"] == "offload" and not p["resident"] for p in tiers))
        self.assertTrue(0 < tiers[0]["tier_gib"] < tiers[1]["tier_gib"] < tiers[2]["tier_gib"] < F.EXPERTS_GIB)
        for p in tiers:
            self.assertAlmostEqual(p["ram_gib"], F.EXPERTS_GIB - p["tier_gib"] + F.OFF_HOST_GIB, places=1)
        self.assertEqual(F.verdict(8.0, 64.0, 32768)[0], "runs")
        self.assertEqual(F.verdict(8.0, 12.0, 32768)[0], "does not fit")

    def test_upstream_figures(self):
        """Upstream's figures (an RTX 3090, the FP8 cache): 262,144 with every expert in VRAM; the trained million
        plans resident too since the elastic start step (P125e a1): the experts stay and the cache is laid out for
        the committed 32768 - on AMD too."""
        self.assertEqual(F.recommended_context(24.0, "fp8"), 262144)
        self.assertTrue(F.plan(24.0, 262144, "fp8")["resident"])
        p = F.plan(24.0, 1048576, "fp8")
        self.assertEqual((p["layout"], p["kv_streamed"]), ("resident", False))
        self.assertEqual(p["kv_committed"], 32768)              # (the ceiling above the commit arrives with step 2)
        self.assertEqual(F.plan(24.0, 1048576, "fp8", hip=True)["layout"], "resident")
        self.assertEqual(F.plan(0, 262144)["resident"], True)          # (VRAM not read: the engine measures)

    def test_plan_two(self):
        self.assertEqual(F.plan_two(24.0, 24.0, 32768, "fp8")["gpus"], 1)
        p = F.plan_two(12.0, 12.0, 32768, "fp8")
        self.assertEqual((p["gpus"], p["layout"]), (2, "split"))
        self.assertEqual(F.plan_two(8.0, 8.0, 32768, "fp8")["layout"], "split+ram")
        self.assertEqual(F.verdict_two(12.0, 12.0, 64.0, 32768, "fp8")[0], "fast")
        self.assertEqual(F.verdict_two(8.0, 8.0, 8.0, 32768, "fp8")[0], "does not fit")

    def test_experts_of_a_file(self):
        """Another file's experts take UD-Q4_K_XL's place: our one-T4 quant (11.45 GiB) is resident on one T4 at 16K
        with the F16 cache by these sums."""
        self.assertIsNone(F.experts_gib_of(ROOT / "no-such.gguf"))
        self.assertFalse(F.plan(15.0, 32768, experts_gib=F.EXPERTS_GIB)["resident"])
        self.assertLess(F.need_gib(32768, "fp8", 11.45), F.need_gib(32768, "fp8"))
        lay = F.layout([card(24.0)], experts_gib=11.45)
        self.assertEqual(lay["path"], "resident")

    def test_drafting(self):
        self.assertIsNone(F.drafting_off_reason("75", 24, 65536, "fp8"))       # (Turing drafts: upstream v1.1.75, Ken 11-23)
        self.assertIsNone(F.drafting_off_reason("70", 32, 65536, "fp8"))       # (Volta: auto measures it)
        self.assertIn("Pascal", F.drafting_off_reason("61", 24, 65536, "fp8"))
        self.assertIsNone(F.drafting_off_reason("75", 15.0, 32768, "f16"))      # (a T4, UD-Q4_K_XL: the offload path)
        self.assertIn("two GPUs", F.drafting_off_reason("75", 15.0, 131072, "f16", gpus2=True))   # (the split: not yet)
        self.assertIn("two GPUs", F.drafting_off_reason("86", 24.0, 32768, "f16", gpus2=True))

    def test_default_drafting(self):
        """Ken's defaults (11-23): --drafting on for a Turing card and an AMD GPU holding every expert; auto (measured
        once on the PC) on Volta, Ampere and newer and on AMD's other layouts."""
        self.assertEqual(F.default_drafting("75"), "on")
        self.assertEqual(F.default_drafting("75", resident=True), "on")
        self.assertEqual(F.default_drafting("75", gpus2=True), "auto")
        for arch in ("70", "80", "86", "89", "120", None):
            self.assertEqual(F.default_drafting(arch), "auto", arch)
        self.assertEqual(F.default_drafting("gfx1201", hip=True, resident=True), "on")
        self.assertEqual(F.default_drafting("gfx1201", hip=True, resident=False), "auto")

    def test_the_setup_writes_drafting_on(self):
        """The setup's --drafting: on for one T4 and an AMD GPU holding every expert, auto on two T4s' split (off there
        anyway) and on Ampere; the user's --drafting on / off wins."""
        on = lambda pc, lay, **kw: maya.ik2_drafting(args(**kw), maya.ik2_default_drafting(pc, lay))   # noqa: E731
        cuda, hip = {"backend": "cuda"}, {"backend": "hip"}
        self.assertEqual(on(cuda, {"gpus": [t4(0)], "resident": False}), "on")
        self.assertEqual(on(cuda, {"gpus": [t4(0), t4(1)], "resident": False}), "auto")
        self.assertEqual(on(cuda, {"gpus": [card(24, arch="86")], "resident": True}), "auto")
        self.assertEqual(on(hip, {"gpus": [amd("gfx1201", 15.9)], "resident": True}), "on")
        self.assertEqual(on(hip, {"gpus": [amd("gfx1201", 15.9)], "resident": False}), "auto")
        self.assertEqual(on(cuda, {"gpus": [t4(0)], "resident": False}, drafting="off"), "off")
        self.assertEqual(on(cuda, {"gpus": [card(24, arch="86")], "resident": True}, drafting="on"), "on")

    def test_drafter_room_gguf(self):
        """The GGUF drafter's room (the engine planned 0.64 GiB at 8K, 0.77 at 32K on a T4): the one-T4 quant on an RX
        9070 XT drafts at 16K (measured there) and, on paper, at 32K (0.14 GiB to spare); mtp.safetensors (BF16) does
        not at 32K."""
        self.assertAlmostEqual(F.draft_gib(32768), 0.775, places=3)
        self.assertAlmostEqual(F.draft_gib(32768, gguf=False) - F.draft_gib(32768), F.DRAFT_BF16_EXTRA_GIB)
        self.assertTrue(F.draft_fits(15.9, 16384, "f16", 11.45, True))
        self.assertTrue(F.draft_fits(15.9, 32768, "f16", 11.45, True))
        self.assertFalse(F.draft_fits(15.9, 32768, "f16", 11.45, True, gguf=False))
        self.assertTrue(F.draft_fits(15.0, 32768, "f16", 14.7))          # (a T4, UD-Q4_K_XL: the tier's room)
        self.assertIsNone(F.drafting_off_reason("86", 8, 65536, "fp8"))          # (the GGUF drafter: the tier's room)
        self.assertIn("no room for the drafter", F.drafting_off_reason("86", 8, 131072, "fp8"))
        self.assertIsNone(F.drafting_off_reason("86", 24, 524288, "fp8"))   # (NVIDIA offload: auto measures it)
        self.assertIn("streams", F.drafting_off_reason("86", 16, 1048576, "fp8"))
        self.assertIsNone(F.drafting_off_reason("86", 24, 65536, "fp8"))
        self.assertIn("offload", F.drafting_off_reason("gfx1201", 16, 32768, "fp8", hip=True))   # (UD-Q4_K_XL)
        self.assertIsNone(F.drafting_off_reason("gfx1100", 24, 32768, "fp8", hip=True))
        self.assertTrue(F.draft_fits(24, 131072, "fp8"))
        self.assertTrue(F.draft_fits(24, 262144, "fp8"))          # (the engine's own sum: FP8 rows - as upstream)
        self.assertTrue(F.draft_fits(24, 524288, "fp8"))          # (the offload path: the tier's room)
        self.assertTrue(F.draft_fits(32, 1048576, "fp8"))         # (... its drafts read the last positions)
        self.assertFalse(F.draft_fits(16, 1048576, "fp8"))        # (the cache streams)

    def test_amd(self):
        """AMD as NVIDIA (checked on an RX 9070 XT): every expert in VRAM where the file fits, else the offload path -
        UD-Q4_K_XL on 16 GB offloads, our one-T4 quant (11.45 GiB) stays resident with 1 GiB kept beside it; RDNA 3 / 4
        with 12 GB or more (upstream v1.1.75), Linux, one GPU; under it the RAM must hold the experts the card does not."""
        self.assertIsNone(F.unsupported("hip", 1, [amd("gfx1100", 24)]))
        self.assertIsNone(F.unsupported("hip", 1, [amd("gfx1201", 15.9)]))
        self.assertIsNone(F.unsupported("hip", 1, [amd("gfx1101", 12)]))
        self.assertIsNone(F.unsupported("hip", 1, [amd("gfx1101", 12)], 32.0))
        self.assertIn("12 GB", F.unsupported("hip", 1, [amd("gfx1102", 8)]))
        self.assertIn("RAM and VRAM together", F.unsupported("hip", 1, [amd("gfx1101", 12)], 8.0))
        self.assertIn("RDNA 3, 3.5 or 4", F.unsupported("hip", 0, [amd("gfx1030", 16)]))
        self.assertIn("one GPU", F.unsupported("hip", 2, []))
        self.assertIsNone(F.unsupported("hip", 0, []))   # (1.3.6: offered on Windows too - unsupported() branches on no platform)
        ud = F.amd_layout(amd("gfx1201", 15.9))
        self.assertEqual((ud["path"], ud["context"], ud["env"]), ("offload", 32768, {"SAGUARO_IK2_RESERVE_MB": "1024"}))
        q = F.amd_layout(amd("gfx1201", 15.9), 11.45)
        self.assertEqual((q["path"], q["args"][3]), ("resident", "1024"))
        self.assertEqual(F.amd_layout(amd("gfx1100", 24))["env"], {})

    def test_amd_one_source(self):
        """amd_layout, verdict and drafting_off_reason agree (all plan()'s): the one-T4 quant on a 16 GB AMD card is
        resident in each - no "84 % on the card" or "offload path" beside "every expert in its memory"; the RX 9070 XT
        layouts are the measured ones; drafting runs where an AMD card holds every expert."""
        for vram, ex in ((15.9, 14.7), (15.9, 11.45), (24.0, 14.7), (24.0, 11.45), (16.0, 13.5)):
            lay = F.amd_layout(amd("gfx1201", vram), ex)
            word, _ = F.verdict(vram, 92, 32768, F.DEFAULT_KV, True, ex)
            off = F.drafting_off_reason(None, vram, 32768, F.DEFAULT_KV, True, ex)
            self.assertEqual(lay["resident"], word == "fast", (vram, ex))
            self.assertEqual(lay["resident"], off is None, (vram, ex))
            self.assertEqual(lay["args"][3], "1024" if lay["resident"] else "2048")
        self.assertIn("RX 9070 XT", F.speeds(F.amd_layout(amd("gfx1201", 15.9))))
        self.assertIn("83 tok/s", F.speeds(F.amd_layout(amd("gfx1201", 15.9), 11.45)))
        self.assertEqual(F.speeds(F.amd_layout(amd("gfx1100", 24))), "")   # (not measured there)
        self.assertIsNone(F.drafting_off_reason(None, 24, 32768, F.DEFAULT_KV, True))
        self.assertTrue(F.draft_fits(24, 32768, F.DEFAULT_KV, F.EXPERTS_GIB, True))
        self.assertTrue(F.draft_fits(15.9, 32768, F.DEFAULT_KV, 11.45, True))      # (the GGUF drafter)

    def test_the_flags_are_the_engines_own(self):
        """saguaro-ik2 stops at a flag it does not know: every flag a layout writes is one its parser reads."""
        src = (ROOT / "src" / "ik2" / "ik2_main.cu").read_text(encoding="utf-8")
        for flag in ("--drafting", "--draft", "--parallel"):
            self.assertIn(f'a == "{flag}"', src, flag)
        for cards in ([t4()], [t4(0), t4(1)], [t4(0, 24.0, "86")]):
            lay = F.layout(cards)
            for flag in lay["args"][::2]:
                self.assertIn(f'a == "{flag}"', src, flag)
            for key in list(lay["env"]) + ["SAGUARO_IK2_WARM", "SAGUARO_IK2_KV"]:
                self.assertIn(f'"{key}"', src, key)

    def test_refusals(self):
        cases = [("cuda", 3, [t4()], "one or two NVIDIA GPUs"),
                 ("cuda", 0, [t4(0, 12, "52", "Tesla M40")], "compute capability 6.0"),
                 ("cuda", 0, [card(6)], "8 GB of VRAM or more"),
                 ("cuda", 2, [card(24), card(6, 1)], "8 GB of VRAM or more on each")]
        for backend, asked, cards, part in cases:
            why = F.unsupported(backend, asked, cards)
            self.assertIn(part, why or "", backend)
            self.assertNotIn("\n", why)
        for cards in ([t4()], [card(8)], [t4(0, 32, "70", "Tesla V100")], [t4(0, 24, "61", "Tesla P40")], [card(12), t4(1)], []):
            self.assertIsNone(F.unsupported("cuda", 1, cards))
        self.assertIn("RAM and VRAM together", F.unsupported("cuda", 1, [card(8)], ram_gb=12.0))
        self.assertIsNone(F.unsupported("cuda", 1, [card(8)], ram_gb=15.4))
        self.assertIsNone(F.layout([card(6)]))


class Picker(unittest.TestCase):
    def rows(self, cards, prev=None, ram=251.0):
        got = {}

        def pick(title, intro, opts, default, yes, *x):
            got.update(rows=opts, default=default)
            return default
        a = args(model=None)
        with patch.object(maya, "choose", pick), patch.object(maya.S, "gpus", return_value=cards), \
                patch.object(maya, "mem_gb", return_value=(ram, ram - 51.0)), patch.object(maya, "WIN", False):
            fam = maya.choose_family(a, prev or {})
        return fam, got

    def test_qfn_wins_on_one_or_two_small_cards_now(self):
        """P124o: on one or two T4s the setup now recommends Qwen3.8-Flash-Next (its UD-Q4_K_XL runs there -
        the measured split); Inkling 2 Mini stays offered, unmarked."""
        for n in (1, 2):
            fam, got = self.rows([t4(i) for i in range(n)])
            self.assertEqual(fam, "qfn", n)
            self.assertEqual(got["rows"][maya.FAMILIES.index("ik2")][1], "new")
            self.assertIn("recommended for this PC", got["rows"][maya.FAMILIES.index("qfn")][1])

    def test_recommended_where_no_qfn_quant_runs(self):
        """... and on a PC under every QFN quant's minimum it is the recommendation again (12 GB card, 8 GB RAM)."""
        fam, got = self.rows([t4(0, 12.0)], ram=8.0)
        self.assertEqual(fam, "ik2")
        label, note, about = got["rows"][maya.FAMILIES.index("ik2")]
        self.assertEqual((label, note), ("Inkling 2 Mini", "recommended for this PC"))
        for part in ("one or two", "16 GB", "8 GB", "AMD", "40 tok/s", "51 tok/s", "Apache 2.0"):
            self.assertIn(part, about)

    def test_qwen4_row_recommended_on_a_small_pc(self):
        fam, got = self.rows([t4(0)], ram=32.0)
        self.assertEqual(fam, "qwen4")
        self.assertEqual(got["rows"][maya.FAMILIES.index("qwen4")][1], "recommended for this PC")

    def test_four_t4s_get_hy4_and_a_setup_before_wins(self):
        fam, got = self.rows([t4(i) for i in range(4)])
        self.assertEqual(fam, "hy4")
        self.assertEqual(got["rows"][maya.FAMILIES.index("hy4")][1], "recommended for this PC")
        self.assertEqual(got["rows"][maya.FAMILIES.index("ik2")][1], "new")
        prev = {"exe": "/b/saguaro-glm", "args": ["--glm-pack", "/p"], "installer": {"quant": "Maya-S24"}}
        self.assertEqual(self.rows([t4()], prev)[0], "glm")

    def test_no_recommendation_elsewhere(self):
        self.assertIsNone(maya.family_fit([], 96))
        self.assertIsNone(maya.family_fit([t4(i) for i in range(3)], 96))
        self.assertIsNone(maya.family_fit([t4(0, 48, "89", "RTX 6000 Ada")], 96))
        self.assertIsNone(maya.family_fit([t4(i) for i in range(4)], 2))      # (no memory for Hy4's Maya-S)

    def test_gpus(self):
        with patch.object(maya, "choose", lambda *a, **k: 0), patch.object(maya, "WIN", False):
            got = maya.choose_gpus(args(), [t4(i) for i in range(4)], F.MIN_CC, "ik2")
            self.assertEqual(len(got), 2)
            self.assertEqual(len(maya.choose_gpus(args(), [t4()], F.MIN_CC, "ik2")), 1)
            self.assertEqual([g["index"] for g in maya.choose_gpus(args(gpu=3), [t4(i) for i in range(4)],
                                                                   F.MIN_CC, "ik2")], [3])
            self.assertIn("one GPU or two", refusal(lambda: maya.choose_gpus(args(gpus="0,1,2"),
                                                                             [t4(i) for i in range(4)], F.MIN_CC, "ik2")))
            self.assertIn("8 GB of VRAM", refusal(lambda: maya.choose_gpus(args(), [t4(0, 6, "86")], F.MIN_CC, "ik2")))
            got = maya.choose_gpus(args(gpus="0,1"), [t4(0, 12, "86"), t4(1, 16, "89")], F.MIN_CC, "ik2")
            self.assertEqual([g["index"] for g in got], [1, 0])   # (the split: the larger card first)

    def test_check_pc_refuses_first(self):
        with patch.object(maya.S, "gpus", side_effect=AssertionError("no GPU read before the refusal")), \
                patch.object(maya, "WIN", False):
            self.assertIn("one or two NVIDIA GPUs", refusal(lambda: maya.check_pc(args(gpus="0,1,2"), "ik2")))
            self.assertIn("on AMD runs on one GPU", refusal(lambda: maya.check_pc(args(backend="hip", gpus="0,1"), "ik2")))
        # (1.3.6: saguaro-ik2 is offered on Windows now - check_pc runs on to the PC check instead of an early
        #  "Linux only" refusal; test_setup_amd's test_unavailable covers family_unavailable returning None there)

    def test_windows_offered_not_yet_built(self):
        # (1.3.6: offered on Windows, with the one-time warning - the shared text, as qfn's and hy4's tests pin;
        #  family_unavailable returning None there is test_setup_amd's test_unavailable)
        with patch.object(maya, "WIN", True):
            self.assertIsNone(maya.family_unavailable("ik2", "cuda"))
            self.assertIsNone(maya.family_unavailable("ik2", "hip"))
            said = []
            with patch.object(maya, "warn", said.append):
                maya.windows_being_tested(maya.IK2_SHOWN, maya.IK2_TARGET)
        self.assertIn("saguaro-ik2, builds and starts on Windows", said[0])

    def test_set_up_ik2_says_the_being_tested_warning(self):
        """set_up_ik2 makes the call right after check_pc, as set_up_qfn and set_up_hy4 do - pinned by stopping the
        flow there (the metal branch's stub returns at once)."""
        said = []
        with patch.object(maya, "check_pc", lambda a, fam: {"backend": "metal"}), \
                patch.object(maya, "set_up_ik2_metal", lambda *a, **k: None), \
                patch.object(maya, "windows_being_tested", lambda *x: said.append(x)), \
                patch.object(maya, "WIN", True):
            self.assertIsNone(maya.set_up_ik2(args(), {}))
        self.assertEqual(said, [(maya.IK2_SHOWN, maya.IK2_TARGET)])


class Steps(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("ok", "say", "step", "warn"):
            p = patch.object(maya, name, lambda *a, **kw: None)
            p.start()
            self.addCleanup(p.stop)

    def files(self):
        d = self.root / "models" / maya.IK2
        d.mkdir(parents=True)
        gguf = d / "Inkling-2-Mini-UD-Q4_K_XL.gguf"
        gguf.write_bytes(b"GGUF" + b"\0" * 60)
        return d, gguf

    def tok(self, d):
        tok = d / maya.IK2_DIR / "tokenizer"
        tok.mkdir(parents=True)
        (tok / "vocab.json").write_text("{}", encoding="utf-8")
        return tok

    def write(self, pc, gguf, tok, ctx, d, vision=None, a=None):
        lay = F.layout(pc["gpus"], len(pc["gpus"]))
        with patch.object(maya, "ROOT", self.root), \
                patch.object(maya, "write_run_script", lambda p, port: p.with_name("run-" + p.stem + ".sh")):
            path = maya.write_config_ik2(a or args(), pc, {}, gguf, tok, ctx, self.root / "models", d, lay, vision)
        return path, json.loads(path.read_text(encoding="utf-8"))

    def test_the_ram_answer_is_the_cap(self):
        """shared-mode-134 S2: one 16 GB card (the offload path), 64 GB of RAM, 60 GiB of experts - a 16 GB answer caps the experts no GPU
        holds at 14 GiB (SAGUARO_IK2_RAM_GB), over the cap the config before had; every expert in VRAM: not asked."""
        d, gguf = self.files()
        tok = self.tok(d)
        pc = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 16.0, "arch": 86, "name": "RTX"}]}
        lay = F.layout(pc["gpus"], 1)
        with patch.object(maya, "WIN", False):
            rb = maya.ik2_ram_question(args(ram_budget_gib=16, yes=True), pc, lay, 60.0, 64.0, {})   # (a Small-sized GGUF)
            big = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 96.0, "arch": 120, "name": "RTX PRO"}]}
            self.assertEqual(maya.ik2_ram_question(args(yes=True), big, F.layout(big["gpus"], 1), F.EXPERTS_GIB, 64.0,
                                                   {}), (None, None, None))
        self.assertEqual(rb[0], 14.0)
        self.assertEqual(rb[1]["recipe"], {"kind": "env", "name": "SAGUARO_IK2_RAM_GB", "held": 2.0})
        p, cfg = self.write(pc, gguf, tok, 32768, d)
        cfg.setdefault("env", {})["SAGUARO_IK2_RAM_GB"] = "30"
        p.write_text(json.dumps(cfg), encoding="utf-8")
        _, cfg = self.write(pc, gguf, tok, 32768, d, a=args(ik2_rb=rb))
        self.assertEqual(cfg["env"]["SAGUARO_IK2_RAM_GB"], "14")
        self.assertEqual(cfg["installer"]["ram_budget_gib"], 16)
        c = maya.RB.apply_to(cfg, cfg["installer"]["ram_budget_menu"]["top"])
        self.assertNotIn("SAGUARO_IK2_RAM_GB", c["env"])

    def test_tokenizer_with_its_own_template(self):
        d, gguf = self.files()
        seen = []

        def run(cmd, check=True, **kw):
            seen.append(cmd)
            out = Path(cmd[cmd.index("--out") + 1]) / "tokenizer"
            out.mkdir(parents=True, exist_ok=True)
            (out / "vocab.json").write_text("{}", encoding="utf-8")
            (out / "chat_template.jinja").write_text("x", encoding="utf-8")
            return SimpleNamespace(returncode=0)
        with patch.object(maya, "run", run):
            tok = maya.ik2_tokenizer_step(args(), d, gguf)
            self.assertEqual(tok, d / "saguaro-ik2" / "tokenizer")
            cmd = seen[0]
            self.assertEqual(cmd[cmd.index("--chat-template") + 1], str(maya.IK2_TEMPLATE))
            self.assertEqual(cmd[cmd.index("--gguf") + 1], str(gguf))
            self.assertIn("--check", cmd)
            rec = json.loads((d / "saguaro-ik2" / "sources.json").read_text(encoding="utf-8"))
            self.assertEqual([f["name"] for f in rec["files"]], [gguf.name])
            maya.ik2_tokenizer_step(args(), d, gguf)              # (the same tools and GGUF: not exported again)
            self.assertEqual(len(seen), 1)
            maya.ik2_tokenizer_step(args(repack=True), d, gguf)
            self.assertEqual(len(seen), 2)

    def test_the_config_on_one_card(self):
        d, gguf = self.files()
        tok = self.tok(d)
        path, cfg = self.write({"gpus": [t4(2)], "backend": "cuda"}, gguf, tok, 32768, d, a=args(drafting="off"))
        self.assertEqual(path.name, "saguaro-inkling-2-mini-gpu2.json")   # (U2b step 3: the cards in the name)
        self.assertEqual(cfg["exe"], str(maya.IK2_EXE))
        self.assertEqual(cfg["args"], ["--model", str(gguf), "--max-context", "32768", "--gpus", "1", "--chunk", "2048",
                                       "--threads", "8", "--drafting", "off"])
        slots = Path(cfg["env"].pop("SAGUARO_IK2_SLOT_DIR"))   # (kept conversations: this install's own, A2 item 1)
        self.assertEqual(slots.parts[-4:-2], ("var", "models"))
        self.assertTrue(slots.is_dir() and slots.name == "slots")
        self.assertEqual(cfg["env"], {"SAGUARO_IK2_ROOM_MB": "1024", "SAGUARO_IK2_WARM": str(maya.IK2_PROFILE)})
        self.assertEqual((cfg["sampling"], cfg["reasoning_effort"]), ({"temperature": 1.0, "top_p": 1.0}, "high"))
        self.assertEqual((cfg["model_name"], cfg["gpu"], cfg["tokenizer"]), ("inkling-2-mini", [2], str(tok)))
        inst = cfg["installer"]
        self.assertEqual((inst["family"], inst["ik2_quant"], inst["cards"], inst["measured"], inst["drafting"]),
                         ("ik2", Q.IK2_QUANT, 1, True, "off"))
        self.assertEqual(Q.family_of(cfg), "ik2")
        self.assertNotIn("vision", cfg)

    def test_the_config_on_a_p40(self):
        """Pascal: the config has no --chunk (the engine's auto); one written by the older setup (--chunk 2048, its
        own choice) loses it on a setup again; one the user set stays."""
        d, gguf = self.files()
        tok = self.tok(d)
        pc = {"gpus": [card(24, index=1, arch="61", name="Tesla P40")], "backend": "cuda"}
        path, cfg = self.write(pc, gguf, tok, 65536, d, a=args(drafting="off"))
        self.assertEqual(cfg["args"], ["--model", str(gguf), "--max-context", "65536", "--gpus", "1", "--threads", "8",
                                       "--drafting", "off"])
        self.assertEqual(cfg["installer"]["setup_args"], ["--gpus", "1", "--threads", "8", "--drafting", "off"])
        old = dict(cfg, args=cfg["args"][:6] + ["--chunk", "2048"] + cfg["args"][6:])   # (the older setup's)
        old["installer"] = dict(cfg["installer"], setup_args=["--gpus", "1", "--chunk", "2048", "--threads", "8",
                                                              "--drafting", "off"])
        path.write_text(json.dumps(old), encoding="utf-8")
        path, cfg = self.write(pc, gguf, tok, 65536, d, a=args(drafting="off"))
        self.assertNotIn("--chunk", cfg["args"])
        cfg["args"][6:6] = ["--chunk", "4096"]                                          # (the user's own)
        path.write_text(json.dumps(cfg), encoding="utf-8")
        path, cfg = self.write(pc, gguf, tok, 65536, d, a=args(drafting="off"))
        self.assertEqual(cfg["args"][cfg["args"].index("--chunk") + 1], "4096")

    def test_the_config_follows_the_cards(self):
        """U2b step 3: each card selection its own config - the two-card pair's setup writes beside the one card's
        (-gpu2 / -gpu23) with the two-card layout's flags (a kept --chunk would be the one card's); within a
        selection the user's own variable and the server's settings stay."""
        d, gguf = self.files()
        tok = self.tok(d)
        one, cfg1 = self.write({"gpus": [t4(2)], "backend": "cuda"}, gguf, tok, 32768, d)
        self.assertEqual(one.name, "saguaro-inkling-2-mini-gpu2.json")
        cfg1["env"]["MY_VAR"] = "1"
        cfg1["env"]["SAGUARO_IK2_PIN"] = "0"                   # (the previous engine's: dropped)
        cfg1["api_key"] = "k"
        one.write_text(json.dumps(cfg1), encoding="utf-8")
        v = {"exe": "/b/vision-glm", "mmproj": str(d / "mmproj-BF16.gguf"), "gpu": True}
        two, cfg = self.write({"gpus": [t4(2), t4(3)], "backend": "cuda"}, gguf, tok, 131072, d, v, args(drafting="off"))
        self.assertEqual(two.name, "saguaro-inkling-2-mini-gpu23.json")   # (the pair's own, beside the one card's)
        self.assertEqual(cfg["args"], ["--model", str(gguf), "--max-context", "131072", "--gpus", "2", "--chunk", "8192",
                                       "--threads", "8", "--drafting", "off"])
        self.assertEqual(Path(cfg["env"].pop("SAGUARO_IK2_SLOT_DIR")).parts[-4:],   # (kept conversations, A2 item 1)
                         ("var", "models", "Inkling-2-Mini", "slots"))
        self.assertEqual(cfg["env"], {"SAGUARO_IK2_ROOM_MB": "1024", "SAGUARO_IK2_WARM": str(maya.IK2_PROFILE)})
        self.assertEqual((cfg["gpu"], cfg.get("api_key"), cfg["vision"]), ([2, 3], None, v))
        # (the one card's config untouched beside it: its own variable stayed with it)
        self.assertEqual(json.loads(one.read_text(encoding="utf-8"))["env"]["MY_VAR"], "1")
        # (the same cards again: a --chunk set by hand stays, and the server's settings with it)
        cfg["args"][cfg["args"].index("--chunk") + 1] = "4096"
        cfg["api_key"] = "k"
        two.write_text(json.dumps(cfg), encoding="utf-8")
        path, cfg = self.write({"gpus": [t4(2), t4(3)], "backend": "cuda"}, gguf, tok, 131072, d)
        self.assertEqual(cfg["args"][cfg["args"].index("--chunk") + 1], "4096")
        self.assertEqual(cfg["api_key"], "k")

    def test_two_pairs_keep_two_configs(self):
        """U2b step 3, the live 4 x T4 box's shape: the [0, 1] pair and the [2, 3] pair each get their own config
        (-gpu01 / -gpu23 - the names the box's hand-edited ones already carry) instead of both pairs overwriting
        one file; a base-named config a setup before U2b wrote is adopted in place by the pair whose cards it
        holds; a suffixed file that is there already is found as it is."""
        d, gguf = self.files()
        tok = self.tok(d)
        p01, c01 = self.write({"gpus": [t4(0), t4(1)], "backend": "cuda"}, gguf, tok, 131072, d)
        p23, c23 = self.write({"gpus": [t4(2), t4(3)], "backend": "cuda"}, gguf, tok, 131072, d)
        self.assertEqual((p01.name, p23.name), ("saguaro-inkling-2-mini-gpu01.json",
                                                "saguaro-inkling-2-mini-gpu23.json"))
        self.assertEqual((c01["gpu"], c23["gpu"]), ([0, 1], [2, 3]))
        # (a setup before U2b wrote one base-named config for the pair that ran last: that pair adopts it in
        #  place - its key with it - and the other pair's suffixed file stays the other pair's)
        base = self.root / "saguaro-inkling-2-mini.json"
        base.write_text(json.dumps({"exe": str(maya.IK2_EXE), "gpu": [2, 3], "api_key": "k",
                                    "args": ["--model", str(gguf), "--max-context", "131072"]}), encoding="utf-8")
        p23.unlink()
        path, cfg = self.write({"gpus": [t4(2), t4(3)], "backend": "cuda"}, gguf, tok, 131072, d)
        self.assertEqual(path, base)                            # (adopted: no -gpu23 file beside it)
        self.assertEqual(cfg["api_key"], "k")
        path, cfg = self.write({"gpus": [t4(0), t4(1)], "backend": "cuda"}, gguf, tok, 131072, d)
        self.assertEqual(path, p01)                             # (its own file, found as it is: the base's key is
        self.assertNotIn("api_key", cfg)                        #  the adopted pair's, not this one's)

    def write_amd(self, gguf, tok, d, ex, a=None):
        pc = {"gpus": [amd("gfx1201", 15.9)], "backend": "hip"}
        with patch.object(maya, "ROOT", self.root), \
                patch.object(maya, "write_run_script", lambda p, port: p.with_name("run-" + p.stem + ".sh")):
            path = maya.write_config_ik2(a or args(backend="hip"), pc, {}, gguf, tok, 32768,
                                         self.root / "models", d, F.amd_layout(pc["gpus"][0], ex))
        return path, json.loads(path.read_text(encoding="utf-8"))

    def test_each_quant_its_own_config_and_layout(self):
        """Switching quants with the setup (the 9070 XT box, 2026-11-22: the one-T4 quant kept UD-Q4's --chunk 2048
        and a 10K prompt ran the card out of memory): each GGUF its own config, so the Models page switches between
        them each
        with its own layout - UD-Q4_K_XL --chunk 2048, the one-T4 quant 1024 - and a setup again recomputes only what
        the setup chose."""
        d, ud = self.files()
        tok = self.tok(d)
        t4q = d / "Inkling-2-Mini-T4-NVFP4-IQ3_XXS.gguf"
        t4q.write_bytes(b"GGUF")
        val = lambda cfg, f: cfg["args"][cfg["args"].index(f) + 1] if f in cfg["args"] else None   # noqa: E731
        p_ud, c_ud = self.write_amd(ud, tok, d, 14.7)
        p_q, c_q = self.write_amd(t4q, tok, d, 11.45)
        self.assertEqual((p_ud.name, p_q.name), ("saguaro-inkling-2-mini-gpu0.json",
                                                 "saguaro-inkling-2-mini-t4-nvfp4-iq3_xxs-gpu0.json"))
        self.assertEqual((val(c_ud, "--chunk"), val(c_q, "--chunk")), ("2048", "1024"))
        self.assertEqual(json.loads(p_ud.read_text(encoding="utf-8"))["args"], c_ud["args"])   # (untouched)
        self.assertNotEqual(Q.config_label(c_ud), Q.config_label(c_q))
        self.assertEqual(c_q["installer"]["setup_args"][:4], ["--gpus", "1", "--chunk", "1024"])
        p_ud, c_ud = self.write_amd(ud, tok, d, 14.7)
        self.assertEqual(val(c_ud, "--chunk"), "2048")

    def test_a_setup_again_keeps_what_the_user_chose(self):
        """What the user set on the Models page (or by hand) stays: CPU threads, drafting, a --chunk that fits,
        --parallel where one GPU holds every expert; the setup's own choices are recomputed.  A kept --chunk past the
        layout's fit is said and the fitting one taken (--yes); --parallel where it cannot run is dropped."""
        d, ud = self.files()
        tok = self.tok(d)
        t4q = d / "Inkling-2-Mini-T4-NVFP4-IQ3_XXS.gguf"
        t4q.write_bytes(b"GGUF")
        val = lambda cfg, f: cfg["args"][cfg["args"].index(f) + 1] if f in cfg["args"] else None   # noqa: E731

        def edit(path, **flags):
            cfg = json.loads(path.read_text(encoding="utf-8"))
            for f, v in flags.items():
                f = "--" + f.replace("_", "-")
                if f in cfg["args"]:
                    cfg["args"][cfg["args"].index(f) + 1] = v
                else:
                    cfg["args"] += [f, v]
            path.write_text(json.dumps(cfg), encoding="utf-8")
        p_q, c_q = self.write_amd(t4q, tok, d, 11.45)
        edit(p_q, threads="6", drafting="off", parallel="2", chunk="512")
        p_q, c_q = self.write_amd(t4q, tok, d, 11.45)
        self.assertEqual([val(c_q, f) for f in ("--threads", "--drafting", "--parallel", "--chunk")],
                         ["6", "off", "2", "512"])
        self.assertEqual(c_q["installer"]["drafting"], "off")
        edit(p_q, chunk="2048")                                      # (past the fit: a 10K prompt ran out of memory)
        said = []
        with patch.object(maya, "warn", lambda m: said.append(m)):
            p_q, c_q = self.write_amd(t4q, tok, d, 11.45)
        self.assertEqual(val(c_q, "--chunk"), "1024")
        self.assertTrue(any("--chunk 2048 does not fit" in m for m in said), said)
        with patch.object(maya, "ok", lambda m: said.append(m)):
            edit(p_q, chunk="2048")
            self.write_amd(t4q, tok, d, 11.45)
        self.assertFalse(any("kept from" in m and "--chunk 2048" in m for m in said), said)
        edit(p_q, chunk="2048")                                      # (asked, and kept on purpose)
        with patch.object(maya, "warn", lambda m: None), patch.object(maya, "choose", lambda *x, **k: 1):
            p_q, c_q = self.write_amd(t4q, tok, d, 11.45, args(backend="hip", yes=False))
        self.assertEqual(val(c_q, "--chunk"), "2048")
        p_ud, c_ud = self.write_amd(ud, tok, d, 14.7)
        edit(p_ud, parallel="2")                                     # (the offload path: no answers at once)
        with patch.object(maya, "warn", lambda m: said.append(m)):
            p_ud, c_ud = self.write_amd(ud, tok, d, 14.7)
        self.assertIsNone(val(c_ud, "--parallel"))
        self.assertTrue(any("--parallel 2 dropped" in m for m in said))
        edit(p_ud, drafting="auto")                                  # (--drafting off from the command line wins)
        p_ud, c_ud = self.write_amd(ud, tok, d, 14.7, args(backend="hip", drafting="off"))
        self.assertEqual(val(c_ud, "--drafting"), "off")

    def test_an_older_config_is_worked_out_again(self):
        d, ud = self.files()
        tok = self.tok(d)
        p, cfg = self.write_amd(ud, tok, d, 14.7)
        cfg["args"][cfg["args"].index("--chunk") + 1] = "1024"      # (an older setup's, no record of what it chose)
        del cfg["installer"]["setup_args"]
        p.write_text(json.dumps(cfg), encoding="utf-8")
        said = []
        with patch.object(maya, "ok", lambda m: said.append(m)):
            p, cfg = self.write_amd(ud, tok, d, 14.7)
        self.assertEqual(cfg["args"][cfg["args"].index("--chunk") + 1], "2048")
        self.assertTrue(any("worked out again" in m for m in said), said)
        cfg["args"][cfg["args"].index("--chunk") + 1] = "4096"      # (the Models page's record of the setup's: kept)
        cfg["installer"] = {"as_set_up": {"prefill_chunk": 2048, "cpu_threads": 8}}
        p.write_text(json.dumps(cfg), encoding="utf-8")
        p, cfg = self.write_amd(ud, tok, d, 14.7)
        self.assertEqual(cfg["args"][cfg["args"].index("--chunk") + 1], "4096")

    def test_vision_step(self):
        d, gguf = self.files()
        va = lambda **kw: args(**dict(dict(rebuild=False, download_model=False, yes=False), **kw))   # noqa: E731
        self.assertIsNone(maya.ik2_vision_step(va(no_vision=True), {}, {}, d, d))
        with patch.object(maya, "offer_download", lambda *a, **k: False):
            self.assertIsNone(maya.ik2_vision_step(va(), {}, {}, d, d))
        sure = [patch.object(maya, "file_incomplete", lambda *a: None), patch.object(maya, "sha256_checked", lambda *a: True)]
        for p in sure:
            p.start()
            self.addCleanup(p.stop)
        with patch.object(maya, "vision_encoder_ready", lambda *a: True):
            v = maya.ik2_vision_step(va(), {}, {}, d, d)
        self.assertEqual(v, {"exe": str(maya.VEXE), "mmproj": str(d / "mmproj-Inkling-2-Mini-BF16.gguf"), "gpu": True})
        with patch.object(maya, "vision_encoder_ready", lambda *a: False):
            self.assertIsNone(maya.ik2_vision_step(va(), {}, {}, d, d))

    def test_vision_fresh_downloads_from_the_manifest_repo(self):
        """Nothing on the disk: the download is the manifest's repo, its pinned revision, the vision/ folder."""
        d, gguf = self.files()
        va = lambda **kw: args(**dict(dict(rebuild=False, download_model=False, yes=False), **kw))   # noqa: E731
        seen = []

        def offer(a, what, dd, files, m):
            seen.append((m["repo"], m["revision"], m["folder"], [f.name for f in files]))
            files[0].write_bytes(b"x")
            return True
        with patch.object(maya, "offer_download", offer), patch.object(maya, "sha256_checked", lambda *a: True), \
                patch.object(maya, "vision_encoder_ready", lambda *a: True):
            v = maya.ik2_vision_step(va(), {}, {}, d, d)
        self.assertEqual(seen, [("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1",
                                 "", ["mmproj-Inkling-2-Mini-BF16.gguf"])])
        self.assertEqual(v["mmproj"], str(d / "mmproj-Inkling-2-Mini-BF16.gguf"))

    def test_vision_old_unsloth_name_not_downloaded_again(self):
        """unsloth's mmproj-BF16.gguf already here (same size and sha256): no download, the config names it; a copy of
        another sha256 is not taken."""
        d, gguf = self.files()
        va = lambda **kw: args(**dict(dict(rebuild=False, download_model=False, yes=False), **kw))   # noqa: E731
        old = d / "mmproj-BF16.gguf"
        with open(old, "wb") as fh:
            fh.truncate(641805760)                     # (a sparse file of the published size)
        calls = []

        def offer(a, what, dd, files, m):
            calls.append([f.name for f in files])
            return False
        for good in (True, False):
            calls.clear()
            with patch.object(maya, "offer_download", offer), patch.object(maya, "sha256_checked", lambda p, w: good), \
                    patch.object(maya, "vision_encoder_ready", lambda *a: True):
                v = maya.ik2_vision_step(va(), {}, {}, d, d)
            if good:
                self.assertEqual(calls, [])
                self.assertEqual(v["mmproj"], str(old))
            else:
                self.assertEqual(calls, [["mmproj-Inkling-2-Mini-BF16.gguf"]])
                self.assertIsNone(v)

    def test_model_step_checks_the_sha256(self):
        d, gguf = self.files()
        a = args(download_model=False)
        with patch.object(maya, "file_incomplete", lambda *x: None), patch.object(maya, "rotational", lambda p: False):
            with patch.object(maya, "sha256_checked", lambda *x: True):
                self.assertEqual(maya.ik2_model_step(a, d), gguf)
            with patch.object(maya, "sha256_checked", lambda *x: False), patch.object(maya, "fail", side_effect=SystemExit):
                self.assertRaises(SystemExit, maya.ik2_model_step, a, d)
        with patch.object(maya, "offer_download", lambda *x, **k: False):       # (a short file, the download declined)
            self.assertIsNone(maya.ik2_model_step(a, d))

    def test_a_setup_again_takes_the_recorded_folder_and_its_own_file(self):
        """P124f: a setup again of an Inkling config that ran a GGUF of its own in a folder of its own (the
        installer records model_dir and ik2_file): the recorded folder and file are found without --model-dir
        named again, and taken as they are - no download."""
        d = self.root / "the-9070-xt-card"
        d.mkdir()
        own = d / "Inkling-2-Mini-T4-NVFP4-IQ3_XXS.gguf"
        own.write_bytes(b"GGUF")
        prev = {"installer": {"family": "ik2", "ik2_quant": Q.IK2_QUANT, "ik2_file": own.name, "model_dir": str(d),
                              "models_dir": str(self.root / "models")}}
        self.assertEqual(maya.ik2_dir(args(), self.root / "models", prev, Q.IK2_QUANT), d)
        a = args(download_model=False)
        a.ik2_prev_file = own.name                       # (what set_up_ik2 hands ik2_local_gguf from the installer)
        self.assertEqual(maya.ik2_local_gguf(a, d), own)
        with patch.object(maya, "offer_download", side_effect=AssertionError("nothing to download here")):
            self.assertEqual(maya.ik2_model_step(a, d), own)

    def test_set_up_ik2_hands_the_recorded_file_to_its_steps(self):
        """P124r (REVIEW-p124f finding 1): the wiring line itself is tested, not only ik2_local_gguf -
        set_up_ik2 puts the installer's ik2_file onto the args (a.ik2_prev_file) BEFORE ik2_local_gguf runs,
        so a setup again finds its own GGUF without --model-dir named again; a config without the record:
        the same line hands it None."""
        class Wired(Exception):
            """Ends set_up_ik2 right after the line under test (its steps 2-8 need a PC and a build)."""
        d = self.root / "own-folder"
        d.mkdir()
        own = d / "Inkling-2-Mini-T4-NVFP4-IQ3_XXS.gguf"
        own.write_bytes(b"GGUF")
        for inst, want in (({"family": "ik2", "ik2_quant": Q.IK2_QUANT, "ik2_file": own.name,
                             "model_dir": str(d), "models_dir": str(self.root / "models")}, own.name),
                           ({"family": "ik2", "ik2_quant": Q.IK2_QUANT,
                             "models_dir": str(self.root / "models")}, None)):   # (the pinned setup: as it was)
            seen = []

            def local(a, dd):
                seen.append((id(a), dd, getattr(a, "ik2_prev_file", "never set")))
                raise Wired("the wiring is what this test drives")
            a = args(download_model=False)
            with patch.object(maya, "check_pc", return_value={"backend": "cuda", "gpus": [card(24)]}), \
                    patch.object(maya, "choose_ik2_quant", return_value=Q.IK2_QUANT), \
                    patch.object(maya, "ik2_dir", return_value=d), \
                    patch.object(maya, "ik2_local_gguf", local):
                with self.assertRaises(Wired):
                    maya.set_up_ik2(a, {"installer": inst})
            self.assertEqual(seen, [(id(a), d, want)])
            self.assertEqual(a.ik2_prev_file, want)

    def test_a_setup_again_offers_only_the_file_that_is_missing(self):
        """P124f the other half: the recorded folder, its published UD-Q4_K_XL gone: the download offered names
        exactly that file."""
        d, gguf = self.files()
        gguf.unlink()
        prev = {"installer": {"family": "ik2", "ik2_quant": Q.IK2_QUANT, "model_dir": str(d),
                              "models_dir": str(self.root / "models")}}
        d2 = maya.ik2_dir(args(), self.root / "models", prev, Q.IK2_QUANT)
        self.assertEqual(d2, d)
        asked = []

        def offer(a, what, dd, files, m):
            asked.append([f.name for f in files])
            return False
        with patch.object(maya, "offer_download", offer):
            self.assertIsNone(maya.ik2_model_step(args(download_model=False), d2))
        self.assertEqual(asked, [[maya.ik2_entry()["gguf"]]])

    def test_a_start_of_it(self):
        d, gguf = self.files()
        exe = self.root / "saguaro-ik2"
        exe.touch()
        tok = self.tok(d)
        cfg = {"exe": str(exe), "tokenizer": str(tok), "gpu": [0], "model_name": "inkling-2-mini",
               "installer": {"family": "ik2", "ik2_quant": Q.IK2_QUANT},
               "args": ["--model", str(gguf), "--max-context", "32768", "--gpus", "1"]}
        path = self.root / "maya-inkling-2-mini.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        a = SimpleNamespace(parallel=None, port=None, host=None, api_key=None, gpus=None, gpu=None, yes=True)
        for n in ("select_build_backend", "refresh_engine", "rename_programs"):
            p = patch.object(maya, n, return_value=None)
            p.start()
            self.addCleanup(p.stop)
        with patch.object(maya, "speed_calibration", side_effect=AssertionError("no calibration")), \
                patch.object(maya, "prefill_calibration", side_effect=AssertionError("no calibration")), \
                patch.object(maya.S, "gpus", return_value=[t4()]), patch.dict(os.environ, {"INVOCATION_ID": "x"}):
            cmd, env, info = maya.server_command(path, a)
            self.assertIn("serve", " ".join(cmd))
            self.assertEqual((info["model"], info["label"]), ("inkling-2-mini", "Inkling 2 Mini · unsloth UD-Q4_K_XL"))
            gguf.unlink()                                          # (its GGUF gone: said, not started)
            with patch.object(maya, "fail", side_effect=lambda what, how="": (_ for _ in ()).throw(SystemExit(what))):
                with self.assertRaises(SystemExit) as e:
                    maya.server_command(path, a)
        self.assertIn("the model's GGUF file is missing", str(e.exception))

    def test_drafter_step(self):
        d, gguf = self.files()
        va = lambda **kw: args(**dict(dict(rebuild=False, download_model=False, yes=False), **kw))   # noqa: E731
        self.assertIsNone(maya.ik2_drafter_step(va(drafting="off"), d, 24, 65536, "fp8"))
        with patch.object(maya, "offer_download", lambda *a, **k: False):
            self.assertIsNone(maya.ik2_drafter_step(va(), d, 24, 65536, "fp8"))
        with patch.object(maya, "file_incomplete", lambda *a: None), patch.object(maya, "sha256_checked", lambda *a: True):
            self.assertEqual(maya.ik2_drafter_step(va(), d, 24, 65536, "fp8"), d / "dspark-Inkling-2-Mini-Q8_0.gguf")
            amd_form = json.loads(maya.IK2_MANIFEST.read_text(encoding="utf-8"))["drafter"]["amd"]
            self.assertEqual(maya.ik2_drafter_step(va(), d, 24, 65536, "fp8", hip=True), d / amd_form)

    def drafter_run(self, d, amd_pc=False, good=True, fetched=True):
        """ik2_drafter_step with the download stubbed: (the file it names, the downloads it asked for as
        (repo, revision, folder, names))."""
        va = args(**dict(rebuild=False, download_model=False, yes=False))
        calls = []

        def offer(a, what, dd, files, m):
            calls.append((m["repo"], m["revision"], m["folder"], [f.name for f in files]))
            for f in files if fetched else []:
                with open(f, "wb") as fh:
                    fh.truncate(m["files"][f.name])    # (a sparse file of the published size)
            return fetched
        with patch.object(maya, "offer_download", offer), patch.object(maya, "sha256_checked", lambda p, w: good), \
                patch.object(maya, "ok", lambda *a: None), patch.object(maya, "warn", lambda *a: None):
            return maya.ik2_drafter_step(va, d, 24, 65536, "fp8", hip=amd_pc), calls

    def test_drafter_fresh_from_the_manifest_repo(self):
        """A model folder without a drafter: one file from the manifest's repo at the pinned revision - the GGUF on
        NVIDIA, the "amd" form on AMD."""
        man = json.loads(maya.IK2_MANIFEST.read_text(encoding="utf-8"))["drafter"]
        ours = ("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1", "")
        d, gguf = self.files()
        for amd_pc, name in ((False, man["default"]), (True, man["amd"])):
            for f in man["files"]:
                (d / f).unlink(missing_ok=True)
            got, calls = self.drafter_run(d, amd_pc)
            self.assertEqual(calls, [ours + ([name],)])
            self.assertEqual(got, d / name)

    def test_drafter_from_an_earlier_setup(self):
        """An earlier setup's mtp.safetensors beside the model: on NVIDIA the setup fetches the GGUF (the engine's
        faster drafting path) and the old file stays on the disk; where the GGUF is not downloaded the engine drafts
        with the old file (the same size and sha256 - another is not taken).  The PC's own form already here: no
        download."""
        d, gguf = self.files()
        old, new = d / "mtp.safetensors", d / "dspark-Inkling-2-Mini-Q8_0.gguf"
        new.unlink(missing_ok=True)
        with open(old, "wb") as fh:
            fh.truncate(635801416)
        got, calls = self.drafter_run(d, fetched=False)                  # (NVIDIA, the download declined: the old file)
        self.assertEqual((got, [c[3] for c in calls]), (old, [[new.name]]))
        got, calls = self.drafter_run(d, good=False, fetched=False)      # (its size, another sha256: not taken)
        self.assertEqual((got, [c[3] for c in calls]), (None, [[new.name]]))
        got, calls = self.drafter_run(d)                                 # (NVIDIA: the GGUF fetched from unsloth's repo)
        self.assertEqual((got, [c[2:] for c in calls]), (new, [("", [new.name])]))
        self.assertEqual(old.stat().st_size, 635801416)                  # (the old file stays)
        self.assertEqual(self.drafter_run(d), (new, []))                 # (again: nothing to download)
        new.unlink()
        with open(old, "wb") as fh:
            fh.truncate(1000)                                            # (another size: not the drafter)
        got, calls = self.drafter_run(d, fetched=False)
        self.assertEqual((got, [c[3] for c in calls]), (None, [[new.name]]))
        self.assertTrue(old.exists())

    def test_a_gguf_of_your_own(self):
        """--model-dir with another GGUF (our one-T4 quant): taken as it is, no download, no sha256."""
        d = self.root / "own"
        d.mkdir()
        own = d / "Inkling-2-Mini-T4-NVFP4-IQ3_XXS.gguf"
        own.write_bytes(b"GGUF")
        (d / "mmproj-BF16.gguf").write_bytes(b"GGUF")
        self.assertIsNone(maya.ik2_local_gguf(args(), d))
        self.assertEqual(maya.ik2_local_gguf(args(model_dir=str(d)), d), own)
        with patch.object(maya, "offer_download", side_effect=AssertionError("no download")):
            self.assertEqual(maya.ik2_model_step(args(model_dir=str(d)), d), own)

    def test_set_up_on_a_16_gb_amd_card(self):
        """An RX 9070 XT (16 GB, gfx1201) with a GGUF of your own whose experts fit (our one-T4 quant): resident with
        1 GiB kept beside the experts and --chunk 1024, as the engine runs it; drafting not turned off (the resident
        path, --drafting on: Ken's default with every expert on an AMD GPU); the GGUF drafter's room fits at 32K on paper
        (0.14 GiB to spare - the engine measures at its start), so it is fetched."""
        d = self.root / "own"
        d.mkdir()
        own = d / "x.gguf"
        own.write_bytes(b"GGUF")
        pc = {"gpus": [amd("gfx1201", 15.9)], "backend": "hip"}
        seen = {}
        stub = lambda name, ret: patch.object(maya, name, lambda *a, **k: ret)   # noqa: E731
        common = [patch.object(maya, "check_pc", lambda a, fam: pc), stub("tools_step", d), stub("build_step", {}),
                  stub("ik2_tokenizer_step", d), stub("ik2_vision_step", None), patch.object(maya, "IK2_EXE", own),
                  patch.object(maya, "mem_gb", return_value=(96.0, 80.0)), patch.object(maya, "WIN", False),
                  patch.object(maya, "choose_context", lambda a, prev, opts, rec: rec),
                  patch.object(maya, "offer_download", lambda a, what, dd, files, m: [f.write_bytes(b"x") for f in files]),
                  patch.object(maya, "sha256_checked", lambda *a: True),
                  patch.object(maya, "write_config_ik2", lambda a, *r, **k: seen.update(drafting=a.drafting, lay=r[7],
                                                                                         drafter=r[9]))]
        for p in common:
            p.start()
            self.addCleanup(p.stop)
        said = []
        with patch.object(F, "experts_gib_of", lambda path: 11.45), \
                patch.object(maya, "ok", lambda m: said.append(m)), patch.object(maya, "warn", lambda m: said.append(m)):
            maya.set_up_ik2(args(backend="hip", model_dir=str(d)), {})
        self.assertEqual((seen["lay"]["env"], seen["lay"]["path"], seen["lay"]["args"][3], seen["drafter"]),
                         ({"SAGUARO_IK2_RESERVE_MB": "1024"}, "resident", "1024", d / "dspark-Inkling-2-Mini-Q8_0.gguf"))
        self.assertNotEqual(seen["drafting"], "off")
        text = "\n".join(said)
        self.assertIn("every expert in its memory", text)
        self.assertIn("measured on an RX 9070 XT", text)
        self.assertIn("dspark-Inkling-2-Mini-Q8_0.gguf", text)
        for wrong in ("offload path", "pinned in RAM", "not measured on this kind of card"):
            self.assertNotIn(wrong, text)

    def test_bench_prompt(self):
        p = maya.bench_chat("ik2", self.root)("Hello?")
        self.assertIn("Thinking effort level: 0<|end_message|>", p)
        self.assertTrue(p.endswith("<|message_user|><|content_text|>Hello?<|end_message|>"
                                   "<|message_model|><|content_text|>"), p[-120:])

    def test_nothing_to_tune_and_its_target(self):
        cfg = {"exe": str(maya.IK2_EXE), "args": ["--model", "/m/x.gguf"], "installer": {"family": "ik2"}}
        self.assertFalse(maya.needs_speed_calibration(cfg))
        path = self.root / "maya-inkling-2-mini.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        self.assertFalse(maya.calibrate_config(path))
        self.assertFalse(maya.speed_calibration(path))
        self.assertEqual(maya.exe_for_target(maya.IK2_TARGET), maya.IK2_EXE)
        self.assertEqual(maya.bench_exe(cfg), maya.IK2_EXE)
        self.assertEqual(maya.family_target("ik2"), "saguaro-ik2")
        self.assertIn("add_executable(saguaro-ik2 ", (ROOT / "CMakeLists.txt").read_text(encoding="utf-8"))

    def test_set_up_runs_its_steps(self):
        """--model inkling-2-mini on two T4s: the two-card layout into the config, in the setup's order."""
        d, gguf = self.files()
        tok = self.tok(d)
        pc = {"gpus": [t4(2), t4(3)], "backend": "cuda", "archs": [75]}
        seen = {}

        def write(a, pc_, meta, gguf_, tok_, ctx, models, d_, lay, vision=None, drafter=None, prev=None, **k):
            seen.update(ctx=ctx, lay=lay, vision=vision, d=d_, drafting=a.drafting, drafter=drafter)
            return self.root / "cfg.json"
        with patch.object(maya, "check_pc", lambda a, fam: pc), patch.object(maya, "tools_step", lambda a: self.root), \
                patch.object(maya, "build_step", lambda a, pc_, llama, target: {"target": target}), \
                patch.object(maya, "IK2_EXE", gguf), patch.object(maya, "ik2_model_step", lambda a, d_, q=None: gguf), \
                patch.object(maya, "ik2_tokenizer_step", lambda a, d_, g: tok), \
                patch.object(maya, "ik2_vision_step", lambda *x: None), patch.object(maya, "write_config_ik2", write), \
                patch.object(maya, "ik2_drafter_step", lambda *x, **k: d / "dspark-Inkling-2-Mini-Q8_0.gguf"):
            got = maya.set_up_ik2(args(models_dir=str(self.root / "models"), ik2_quant="ud-q4_k_xl"), {})
        self.assertEqual(got, self.root / "cfg.json")
        self.assertEqual((seen["ctx"], seen["lay"]["args"][:2], seen["d"]), (131072, ["--gpus", "2"], d))
        self.assertEqual((seen["drafting"], seen["drafter"]), ("off", None))   # (two GPUs: the engine does not draft yet)


class StrataPacks(unittest.TestCase):
    """Strata's packs of Inkling-2-Mini beside UD-Q4_K_XL: names, the table, the pick for the cards, a pack folder."""

    def test_names(self):
        for name, key in (("inkling-2-mini-sq-15", "strata-sq-15"), ("Inkling-2-Mini-Strata-SQ-20", "strata-sq-20"),
                          ("strata-sq-10", "strata-sq-10")):
            self.assertEqual(Q.resolve(name), ("ik2", key), name)
        self.assertEqual(Q.config_stem("ik2", "strata-sq-15"), "maya-inkling-2-mini-sq-15")
        self.assertEqual(maya.ik2_config_path(Path("Inkling-2-Mini-SQ-15.strata")).name,
                         "saguaro-inkling-2-mini-sq-15.json")   # (a pack: its own config, as the Models page names it)
        self.assertEqual(Q.shown("ik2", "strata-sq-15"), "Inkling 2 Mini · Strata SQ-15")

    def test_table(self):
        for k in Q.IK2_QUANTS[1:]:
            m = maya.ik2_entry(k)
            self.assertEqual(m["format"], "ik2-strata")
            self.assertTrue(m["gguf"].endswith(".strata"))
            self.assertIn("tokenizer.json", m["files"])
            self.assertEqual(set(m["files"]), set(m["sha256"]))
            self.assertTrue(all(len(h) == 64 for h in m["sha256"].values()))
        self.assertEqual(maya.ik2_entry("strata-sq-15")["files"]["Inkling-2-Mini-SQ-15.strata"], 14348316672)

    def test_recommended(self):
        rec = lambda v, n=1: maya.ik2_recommend([t4(i, v) for i in range(n)], False)   # noqa: E731
        self.assertEqual(rec(11.0), "strata-sq-10")    # (12 GB: Strata's 12 GB pack)
        self.assertEqual(rec(15.0), "ud-q4_k_xl")      # (a T4: the offload path either way; UD the closest there)
        self.assertEqual(rec(23.5), "strata-sq-20")    # (24 GB: the original weights, every expert on the card)
        self.assertEqual(rec(15.0, 2), "ud-q4_k_xl")    # (two T4s: UD-Q4_K_XL faster than SQ-20 there)

    def test_pack_folder(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "Inkling-2-Mini-SQ-15.strata").write_bytes(b"STRATA\x00\x01")
            a = args(model_dir=str(d))
            self.assertEqual(maya.ik2_pack_in(d), "strata-sq-15")
            self.assertEqual(maya.choose_ik2_quant(a, {}, [t4()], False), "strata-sq-15")
            self.assertIsNone(maya.ik2_local_gguf(a, d))   # (not taken for a GGUF of your own, nor UD offered)

    def test_pieces(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "big.strata"
            self.assertIsNone(maya.piece_paths(f, 10 << 20))
            ps = maya.piece_paths(f, 14348316672)
            self.assertEqual(len(ps), maya.DL_PIECES)
            self.assertEqual((ps[0][1], ps[-1][2]), (0, 14348316672 - 1))
            self.assertTrue(all(ps[i][2] + 1 == ps[i + 1][1] for i in range(len(ps) - 1)))
            f.write_bytes(b"x")                        # (a single stream already started: kept as one)
            self.assertIsNone(maya.piece_paths(f, 14348316672))


class Metal(unittest.TestCase):
    """Inkling 2 Mini on a Mac (saguaro-ik2-metal): the fit, the gate, the config set_up_ik2_metal writes."""
    WS = 0.85 * 32 * 0.9   # (a 32 GB M2 Max's working set, about 24.5 GB)

    def test_fit(self):
        self.assertAlmostEqual(F.metal_need_gib(32768), F.METAL_FILE_GIB + F.METAL_ROOM_GIB + 1.0, places=6)
        self.assertEqual(F.metal_context(self.WS), 131072)
        self.assertTrue(F.metal_fit(self.WS, 131072)["runs"])
        self.assertIsNone(F.metal_context(0.75 * 24))   # (a 24 GB Mac: the 16.4 GiB file and macOS's share do not fit)
        self.assertIn("working set", F.metal_fit(0.75 * 16, 32768)["why"])

    def test_contexts(self):
        # (the cache grows as it fills: offered up to 1M where the filled cache fits the working set)
        self.assertEqual(F.metal_contexts(self.WS)[-1], 131072)
        self.assertEqual(F.metal_contexts(0.75 * 64)[-1], 524288)
        self.assertEqual(F.metal_contexts(0.75 * 96)[-1], 1048576)
        self.assertEqual(F.metal_context(0.75 * 96), 1048576)   # (the recommendation: the largest that fits)
        self.assertEqual(F.metal_contexts(0.75 * 24), [])

    def test_gate(self):
        with patch.object(F, "METAL_READY", False):
            self.assertIn("NVIDIA and AMD GPUs only", F.unsupported("metal", 0, []))
        with patch.object(F, "METAL_READY", True):
            self.assertIsNone(F.unsupported("metal", 0, []))

    DRAFTER = {"files": ["dspark-Inkling-2-Mini-Q8_0.gguf"], "sha256": {"dspark-Inkling-2-Mini-Q8_0.gguf": "0" * 64},
               "download_gb": 0.5}

    def setup(self, t: Path, ws=None, draft="on", drafting=None, have=True, take=True, sha_ok=True):
        """set_up_ik2_metal with every step but the drafting one patched: (config, gguf, the offer_download mock)."""
        gguf = t / maya.ik2_entry()["gguf"]
        pc = {"backend": "metal", "gpus": [{"index": 0, "name": "Apple M2 Max", "vram_gb": ws or self.WS}]}
        with patch.object(maya, "tools_step", return_value=None) as ts, \
                patch.object(maya, "ik2_metal_build_step", return_value=t / "saguaro-ik2-metal"), \
                patch.object(maya, "ik2_model_step", return_value=gguf), \
                patch.object(maya, "ik2_tokenizer_step", return_value=t / "saguaro-ik2" / "tokenizer"), \
                patch.object(maya.CN, "locate", side_effect=lambda root, stem: t / f"{stem}.json"), \
                patch.object(maya, "write_run_script", return_value=t / "run.sh"), \
                patch.object(F, "METAL_DRAFTING", draft), \
                patch.object(maya, "ik2_drafter_model", return_value=self.DRAFTER), \
                patch.object(maya, "file_incomplete", return_value=not have), \
                patch.object(maya, "offer_download", return_value=take) as dl, \
                patch.object(maya, "sha256_checked", return_value=sha_ok), \
                patch("sys.stdout", new=io.StringIO()):
            p = maya.set_up_ik2_metal(args(backend="metal", models_dir=str(t), ik2_quant=None, drafting=drafting),
                                      {}, pc)
            self.assertEqual(ts.call_args.kwargs, {"need_llama": False})     # (own kernels: no llama.cpp source)
            self.assertTrue(p.name.endswith("-metal.json"))
            return json.loads(Path(p).read_text()), gguf, dl

    def test_config(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            cfg, gguf, dl = self.setup(t, have=False)
        self.assertTrue(Path(cfg["exe"]).name.startswith("saguaro-ik2"))   # (the server's family by the exe's name)
        self.assertEqual(maya.Q.family_of(cfg), "ik2")
        self.assertEqual(cfg["args"][:7], ["--model", str(gguf), "--max-context", "131072", "--drafting", "on", "--draft"])
        self.assertEqual(Path(cfg["args"][7]).name, "dspark-Inkling-2-Mini-Q8_0.gguf")
        self.assertEqual((cfg["backend"], cfg["gpu"], cfg["installer"]["drafting"]), ("metal", [0], "on"))
        dl.assert_called_once()                       # (the drafter through the setup's own download path)

    def test_drafting_off_where_it_does_not_pay(self):
        with tempfile.TemporaryDirectory() as t:
            cfg, gguf, dl = self.setup(Path(t), draft="off")
        self.assertEqual(cfg["args"], ["--model", str(gguf), "--max-context", "131072"])
        self.assertEqual(cfg["installer"]["drafting"], "off")
        dl.assert_not_called()                        # (no drafter fetched where drafting is off)

    def test_drafting_flag_wins(self):
        with tempfile.TemporaryDirectory() as t:
            off, _, dl = self.setup(Path(t), drafting="off")
        self.assertNotIn("--drafting", off["args"])
        self.assertEqual(off["installer"]["drafting"], "off")
        dl.assert_not_called()
        with tempfile.TemporaryDirectory() as t:
            on, _, _ = self.setup(Path(t), draft="off", drafting="on")
        self.assertIn("--draft", on["args"])
        self.assertEqual(on["installer"]["drafting"], "on")

    def test_drafter_present_is_not_fetched(self):
        with tempfile.TemporaryDirectory() as t:
            cfg, _, dl = self.setup(Path(t), have=True)
        self.assertIn("--draft", cfg["args"])
        dl.assert_not_called()

    def test_lookup_alone_without_the_drafter(self):
        with tempfile.TemporaryDirectory() as t:      # (declined: drafting stays on with the prompt lookup)
            cfg, _, _ = self.setup(Path(t), have=False, take=False)
        self.assertEqual(cfg["args"][-2:], ["--drafting", "on"])
        self.assertNotIn("--draft", cfg["args"])
        with tempfile.TemporaryDirectory() as t, patch.object(F, "metal_draft_fits", return_value=False):
            cfg, _, dl = self.setup(Path(t), have=False)
        self.assertNotIn("--draft", cfg["args"])
        dl.assert_not_called()                        # (no room for it: not downloaded)

    def test_drafter_sha_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as t, self.assertRaises(SystemExit):
            self.setup(Path(t), have=False, sha_ok=False)

    def test_draft_fit(self):
        self.assertGreater(F.metal_draft_gib(131072), F.metal_draft_gib(65536))
        self.assertTrue(F.metal_draft_fits(self.WS, 65536))

    def test_tools_step_without_llama(self):
        with patch.object(maya.S, "pip_install"), patch.object(maya.S, "get_llama_cpp") as get, \
                patch("sys.stdout", new=io.StringIO()):
            self.assertIsNone(maya.tools_step(args(llama_dir=None, yes=True), [], need_llama=False))
        get.assert_not_called()

    def test_flags_the_engine_reads(self):
        """(was a pin over ik2_metal_main.cpp's flag names; P1 item 7: it runs the engine's own parser.)

        The Metal engine's own argument parser - its declarations and the loop, host-compiled and run (CPU only,
        no engine build, no Metal) - consumes the flags a start writes (--model, --max-context, --serve,
        --drafting, --draft) with no "unknown argument", filling the figures it runs with."""
        if engine_lines.compiler() is None:
            self.skipTest("a host C++ compiler is needed")
        src = (ROOT / "src" / "ik2" / "metal" / "ik2_metal_main.cpp").read_text(encoding="utf-8")
        decls = engine_lines.between(src, 'std::string path, ids_s,', 'bool cpu = false, serve_mode = false;')
        i = src.index("    for (int i = 1; i < argc; ++i) {")
        loop = src[i:src.index("    if (path.empty()) {", i)]
        argv = ["--model", "/m/x.gguf", "--max-context", "8192", "--serve", "--drafting", "off",
                "--draft", "/m/draft.gguf"]
        flags = ", ".join(f'"{x}"' for x in argv)
        fixture = r'''
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
static void usage() { }
int main() {
    const char* argv[] = { "saguaro-ik2-metal", FLAGS };
    const int argc = (int) (sizeof(argv) / sizeof(argv[0]));
DECLS
LOOP
    if (path != "/m/x.gguf" || ctx != 8192 || !serve_mode || drafting != "off" || draft_path != "/m/draft.gguf")
        return 3;
    return 0;
}
'''.replace("DECLS", decls).replace("LOOP", loop).replace("FLAGS", flags)
        # (the loop is the engine's main() prefix: its locals are the figures main() reads on past the parser,
        #  so the fixture - which stops at the loop - sets them without reading them)
        run = engine_lines.run_fixture(fixture, extra_flags=("-Wno-unused-but-set-variable",))
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


if __name__ == "__main__":
    unittest.main()
