"""tools/test_setup_ds4.py - the setup's two models: GLM-5.3-Flash or DeepSeek-V4.1-Flash-1017 (saguaro.py; DeepSeek at 2.9 or
3.5 bits) - which one the options pick, the DeepSeek downloads' manifests and URLs, the Engram tables shared between the
quants, its config (what a setup again keeps) and its start command.
No GPU, no network.

    python -m unittest tools.test_setup_ds4 -v
"""
from pathlib import Path
import argparse
import hashlib
import http.server
import json
import os
import re
import shutil
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import saguaro as maya  # noqa: E402


def args(**kw):
    base = dict(model=None, model_dir=None, gguf_dir=None, draft=None, backend="cuda", yes=True, port=None, host=None,
                api_key=None, env=[], no_vision=False, vram_reserve_mib=None, parallel=None, gpus=None, gpu=None,
                ds4_quant=None)
    base.update(kw)
    return SimpleNamespace(**base)


class Contexts(unittest.TestCase):
    def test_up_to_the_models_own(self):
        """The setup offers DeepSeek's contexts up to the model's own 1M (its max_position_embeddings), the menu in K or M."""
        self.assertEqual(maya.DS4_CONTEXTS, [32768, 65536, 131072, 262144, 524288, 1048576])
        self.assertEqual([maya.context_label(c) for c in (8192, 262144, 524288, 1048576)], ["8K", "256K", "512K", "1M"])
        rows = []
        def pick(title, intro, opts, default, yes, *x):
            rows.extend(o[0] for o in opts)
            return len(opts) - 1
        with patch.object(maya, "choose", pick):
            self.assertEqual(maya.choose_context(args(context=None), None, maya.DS4_CONTEXTS, maya.DS4_DEFAULT_CONTEXT),
                             1048576)
        self.assertEqual(rows[-2:], ["512K tokens", "1M tokens"])
        self.assertEqual(maya.choose_context(args(context=524288), None, maya.DS4_CONTEXTS), 524288)


class Family(unittest.TestCase):
    def test_options_pick_the_model(self):
        self.assertEqual(maya.choose_family(args(model=maya.DS4), {}), "deepseek")
        self.assertEqual(maya.choose_family(args(model="Maya-L"), {}), "glm")
        self.assertEqual(maya.choose_family(args(model_dir="/x"), {}), "deepseek")
        self.assertEqual(maya.choose_family(args(gguf_dir="/x"), {}), "glm")
        self.assertEqual(maya.choose_family(args(draft="dflash2"), {}), "glm")
        self.assertEqual(maya.choose_family(args(backend="hip"), {}), "glm")   # (asked: the default, GLM)

    def test_default_is_the_model_before(self):
        ds4 = {"exe": "/m/build/maya-ds4", "args": ["--pack", "/m/maya-ds4", "--max-context", "65536"]}
        glm = {"exe": "/m/build/maya", "args": ["--glm-pack", "/m/pack"]}
        with patch.object(maya.S, "gpus", return_value=[]), patch.object(maya, "say", lambda *a: None):
            self.assertEqual(maya.choose_family(args(), ds4), "deepseek")
            self.assertEqual(maya.choose_family(args(), glm), "glm")
            self.assertEqual(maya.choose_family(args(), {}), "glm")
        self.assertEqual(maya.config_family(ds4), "deepseek")
        self.assertEqual(maya.config_family(glm), "glm")
        self.assertEqual(maya.config_family({"installer": {"family": "deepseek"}}), "deepseek")


class Manifest(unittest.TestCase):
    def test_every_file_pinned(self):
        m = maya.ds4_model()
        self.assertGreater(len(m["files"]), 45)
        for n in ["config.json", "model.safetensors.index.json", "tokenizer.json"] + \
                 [f"model-{i:05d}-of-00043.safetensors" for i in range(1, 44)] + \
                 ["model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"]:
            self.assertIn(n, m["files"])
        for n, size in m["files"].items():
            self.assertNotIn("/", n)                      # (the downloads are flat: no subfolders)
            self.assertGreater(size, 0)
            self.assertRegex(m["sha256"][n], r"^[0-9a-f]{64}$")
        self.assertAlmostEqual(m["download_gb"], 413.9, delta=0.5)

    def test_urls(self):
        m = maya.ds4_model()
        rev = re.compile(r"/resolve/[0-9a-f]{40}/")
        u = maya.file_url(m, "model-00001-of-00043.safetensors")
        self.assertTrue(u.startswith("https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw/"))
        self.assertRegex(u, rev)
        u = maya.file_url(m, "model-00047-of-00048.safetensors")   # the Engram tables: DeepSeek's own files, from its repo
        self.assertTrue(u.startswith("https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/"))
        self.assertRegex(u, rev)
        self.assertTrue(u.endswith("/model-00047-of-00048.safetensors"))


class Quant35(unittest.TestCase):
    """LibertAIDAI's 3.5-bit quant: its own pinned manifest, the Engram tables linked from the 2.9-bit folder rather
    than downloaded again."""

    def test_every_file_pinned(self):
        m = maya.ds4_model("exl3-3.5")
        for n in ["config.json", "model.safetensors.index.json", "tokenizer.json"] + \
                 [f"model-{i:05d}-of-00044.safetensors" for i in range(1, 45)] + \
                 ["model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"]:
            self.assertIn(n, m["files"])
        for n, size in m["files"].items():
            self.assertNotIn("/", n)
            self.assertGreater(size, 0)
            self.assertRegex(m["sha256"][n], r"^[0-9a-f]{64}$")
        self.assertAlmostEqual(m["download_gb"], 460.7, delta=0.5)
        self.assertIn("3.5 bits", m["about"])
        rev = re.compile(r"/resolve/[0-9a-f]{40}/")
        u = maya.file_url(m, "model-00001-of-00044.safetensors")
        self.assertTrue(u.startswith("https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw/"))
        self.assertRegex(u, rev)
        u = maya.file_url(m, "model-00048-of-00048.safetensors")
        self.assertTrue(u.startswith("https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/"))
        self.assertTrue(u.endswith("/model-00048-of-00048.safetensors"))
        e29 = maya.ds4_model("exl3")   # (the same Engram tables as the 2.9-bit quant's, pinned alike)
        for n in m["sources"]:
            self.assertEqual((m["files"][n], m["sha256"][n], m["sources"][n]),
                             (e29["files"][n], e29["sha256"][n], e29["sources"][n]))

    def test_offered_only_where_exl3_runs(self):
        """--ds4-quant exl3-3.5, or the tree's EXL3 file under LibertAIDAI - taken on NVIDIA compute capability 6.1+
        (the Pascal second-class tier since 1.2.8 P3; not a PC whose GPUs are all older) and on AMD, unmarked there
        (as GLM's EXL3 quants; v1.1.53).  (The tree lists every file - PLAN item 2 - so EXL3 is listed on every PC;
        the flow's gate is a refusal around the tree, REVIEW-RESULT's decision A: taking it where it does not run
        is said with the gate's reason and re-asked once, then ends the setup rather than the file being hidden.)"""
        self.assertIn("exl3-3.5", maya.DS4_QUANTS)
        def take_exl3(gpus, backend="cuda", amd=None):
            calls, reasons = [], []
            def pick(title, intro, opts, default, yes, *x):
                labels = [o[0] for o in opts]
                calls.append(labels)
                if any(l.startswith("LibertAIDAI") for l in labels):     # (a front list: open LibertAIDAI's branch -
                    return next(i for i, l in enumerate(labels) if l.startswith("LibertAIDAI"))   #  the re-ask walks it again)
                return next(i for i, l in enumerate(labels) if l == "EXL3")   # (inside: take the EXL3 file)
            with patch.object(maya.S, "gpus", return_value=gpus), \
                    patch.object(maya.S, "amd_gpus", return_value=amd or []), \
                    patch.object(maya, "choose", pick), patch.object(maya.S, "UI", None), \
                    patch.object(maya, "warn", lambda *a: None), \
                    patch.object(maya, "fail", lambda msg, hint=None, end=None: (reasons.append(msg), sys.exit(1))):
                try:
                    leaf = maya.choose_ds4_quant(args(backend=backend), {})
                except SystemExit:
                    leaf = None
            return leaf, reasons
        self.assertEqual(take_exl3([{"arch": 86}, {"arch": 70}])[0], "exl3")     # (NVIDIA 6.1+ takes it)
        self.assertEqual(take_exl3([{"arch": 70}, {"arch": 70}])[0], "exl3")     # (Volta: since v1.1.20)
        self.assertEqual(take_exl3([{"arch": 61}, {"arch": 61}])[0], "exl3")     # (Pascal: on again since 1.2.8 P3)
        leaf, reasons = take_exl3([{"arch": 60}, {"arch": 60}])                  # (6.0: no DP4A, stays refused)
        self.assertIsNone(leaf)
        self.assertTrue(reasons and "EXL3" in reasons[0], reasons)
        self.assertEqual(take_exl3([], backend="hip", amd=[{"arch": 101, "vram_gb": 24}])[0], "exl3")   # (AMD: since v1.1.30)
        self.assertEqual(maya.choose_ds4_quant(args(ds4_quant="exl3-3.5"), {}), "exl3-3.5")

    def test_exl3_on_amd(self):
        """AMD: neither the EXL3 quants nor the GGUFs is refused (as GLM's and MiniMax's EXL3 there; v1.1.53).
        v1.2.1-D: the EXL3 line no longer says 'experimental' / 'not validated' - it states what was measured
        (the kernels pass their tests on AMD GPUs) and what was not (the whole model, not measured on one yet),
        and points at the GGUF quants that are; the GGUFs go through with no line of their own."""
        def fail(*a, **kw):
            raise AssertionError(f"refused: {a}")
        for gguf in (False, True):
            said, hip = [], []
            with patch.object(maya, "fail", fail), patch.object(maya, "step", lambda *a: None), \
                    patch.object(maya, "warn", said.append), \
                    patch.object(maya, "check_hip_pc", lambda a, **kw: hip.append(kw) or {"backend": "hip"}):
                self.assertEqual(maya.check_pc(args(backend="hip"), "deepseek", gguf=gguf), {"backend": "hip"})
            self.assertEqual(len(hip), 1)                                # (on to the AMD PC check, not refused)
            if gguf:
                self.assertEqual(said, [])                              # (the GGUFs: no line, as GLM's)
            else:
                self.assertEqual(len(said), 1)
                self.assertNotIn("experimental", said[0])               # (no label ...)
                self.assertNotIn("validated", said[0])                  # ( ... and no "not validated")
                self.assertIn("not been measured on one yet", said[0])  # (what is and is not measured, plainly)
                self.assertIn("kernels pass their tests", said[0])
                self.assertIn("deepseek-maya-s", said[0])               # (the GGUFs are the ones measured on AMD)

    def test_own_folder_and_config(self):
        models = Path("/models")
        self.assertEqual(maya.ds4_dir(args(), models, {}, "exl3-3.5"), models / "DeepSeek-V4.1-Flash-1017-3.5bpw")
        self.assertEqual(maya.ds4_dir(args(), models, {}, "exl3"), models / "DeepSeek-V4.1-Flash-1017")
        # P124f: a setup again takes the folder of the setup before - its args' --pack parent, or the folder its
        # installer recorded (model_dir) - when it holds the quant's files; only what is missing comes from the
        # download (ds4_model_step)
        d = Path(tempfile.mkdtemp())
        (d / "config.json").write_text("{}")
        prev = {"args": ["--pack", str(d / "maya-ds4")], "installer": {"ds4_quant": "exl3", "model_dir": str(d)}}
        self.assertEqual(maya.ds4_dir(args(), models, prev, "exl3"), d)
        prev["args"] = []                                                      # (no --pack in the args: the record)
        self.assertEqual(maya.ds4_dir(args(), models, prev, "exl3"), d)
        self.assertEqual(maya.ds4_dir(args(), models, prev, "exl3-3.5"),
                         models / "DeepSeek-V4.1-Flash-1017-3.5bpw")          # (another quant: not its files)
        d = Path(tempfile.mkdtemp())
        quiet = [patch.object(maya, "ROOT", d), patch.object(maya, "say", lambda *a: None),
                 patch.object(maya, "ok", lambda *a: None), patch.object(maya, "step", lambda *a: None)]
        for q in quiet:
            q.start()
        try:
            p = maya.write_config_ds4(args(), {"gpus": [{"index": 0}]}, {}, d / "maya-ds4", 65536, models, d, "exl3-3.5")
        finally:
            for q in quiet:
                q.stop()
        c = json.loads(p.read_text())
        self.assertEqual(c["installer"]["ds4_quant"], "exl3-3.5")
        self.assertNotIn("--vision", c["args"])                # (its own vision tower, as the 2.9-bit quant's)

    def test_engram_linked(self):
        tmp = Path(tempfile.mkdtemp())
        man = json.loads(maya.DS4_EXL3["exl3-3.5"]["manifest"].read_text(encoding="utf-8"))
        for i, k in enumerate(sorted(man["engram"]["files"])):
            man["engram"]["files"][k][0] = 3 + i               # (tiny stand-ins for the 101 GB tables)
        p = tmp / "download-3.5bpw.json"
        p.write_text(json.dumps(man), encoding="utf-8")
        models = tmp / "models"
        with patch.dict(maya.DS4_EXL3, {"exl3-3.5": dict(maya.DS4_EXL3["exl3-3.5"], manifest=p)}):
            m = maya.ds4_model("exl3-3.5")
            have = models / maya.DS4
            have.mkdir(parents=True)
            book = {}
            for n in m["sources"]:
                (have / n).write_bytes(b"x" * m["files"][n])
                book[n] = maya.verified_stamp((have / n).stat())   # (the full stamp: an older record
                                                                   #  would be checked again, not trusted)
            (have / maya.VERIFIED).write_text(json.dumps(book))
            d = models / maya.DS4_35
            with patch.object(maya, "ok", lambda *x: None), patch.object(maya, "configs", return_value=[]):
                maya.ds4_link_engram(d, m, models, {})
            for n in m["sources"]:
                self.assertTrue(Path.samefile(d / n, have / n))   # (a hard link, not a copy)
                self.assertIsNone(maya.file_incomplete(m, d / n))
            dbook = json.loads((d / maya.VERIFIED).read_text())   # (the record restated at the new name: the link moved the inode's ctime)
            for n in m["sources"]:
                self.assertTrue(maya.verified_match(dbook[n], (d / n).stat()), n)


GPUS3 = [{"index": i, "name": "RTX 5060 Ti", "vram_gb": 15.9} for i in range(3)]


def fake_pc(root: Path) -> list:
    """The patches of a PC with GPUS3 and a calibration store of its own (root / calibration.json).  The CPU's facts
    and the RAM are pinned too (one socket, cores unread, 183 GB): the setup's hardware classes (PLAN-ds4-stock-
    config-parity) read them, and the tests' configs stay the same on any host."""
    return [patch.object(maya.S, "gpus", return_value=GPUS3), patch.object(maya.S, "cpu_info", return_value=("Xeon",)),
            patch.object(maya.S, "ram_gb", return_value=183.0), patch.object(maya, "CAL_STORE", root / "cal.json"),
            patch.object(maya, "qfn_cpu_info", return_value={"sockets": 0, "cores": 0}),
            patch.object(maya, "mem_gb", return_value=(183.0, 150.0))]


class Config(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.patches = [patch.object(maya, "ROOT", self.root), patch.object(maya, "say", lambda *a: None),
                        patch.object(maya, "ok", lambda *a: None), patch.object(maya, "step", lambda *a: None)] + \
            fake_pc(self.root)
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def write(self, a, old=None, n_gpus=3):
        if old is not None:
            (self.root / "maya-ds4.json").write_text(json.dumps(old))
        pc = {"gpus": [{"index": i} for i in range(n_gpus)]}
        p = maya.write_config_ds4(a, pc, {"lib_dirs": ["/cuda/lib64"]}, Path("/m/DS/maya-ds4"), 131072,
                                  Path("/models"), Path("/m/DS"))
        return p, json.loads(p.read_text())

    def test_fresh(self):
        p, c = self.write(args())
        self.assertEqual(p.name, "saguaro-ds4.json")
        self.assertEqual(c["args"], ["--pack", str(Path("/m/DS/maya-ds4")), "--max-context", "131072", "--tp", "2",
                                     "--reserve-mib", "3072", "--expert-profile",   # (this install's own profile)
                                     str(self.root / "var" / "models" / "DS" / "expert-profile.bin")])   # (every vendor now: no display facts here, so the
                                                                 #  desktop's room: v1.2.1-A)
        self.assertEqual(c["exe"], str(maya.DS4_EXE))
        self.assertEqual(c["tokenizer"], str(Path("/m/DS/maya-ds4/tokenizer")))
        self.assertEqual((c["sampling"], c["reasoning_effort"]), (maya.DS4_SAMPLING, maya.DS4_EFFORT))
        self.assertEqual(c["gpu"], [0, 1, 2])
        self.assertEqual(c["installer"]["family"], "deepseek")
        self.assertEqual(maya.config_family(c), "deepseek")
        self.assertIn("saguaro.py", (self.root / ("run-saguaro-ds4" + (".bat" if maya.WIN else ".sh"))).read_text())

    def test_the_ram_answer_is_the_copy_size(self):
        """shared-mode-134 S1b: 2 x 24 GB and 256 GB of RAM hold every CPU-lane expert of the 2.9-bit EXL3 (auto copies
        them all) - a 96 GB answer copies the hottest 94 GiB (SAGUARO_DS4_COPY_GB, in GB), over the size the config before had;
        128 GB, where auto copies none and reads in place: not asked."""
        with patch.object(maya, "warn", lambda *a: None):
            rb = maya.ds4_ram_question(args(ram_budget_gib=96, yes=True), 48.0, 230.0, 256.0, "DeepSeek", {})
            self.assertEqual(maya.ds4_ram_question(args(yes=True), 48.0, 230.0, 128.0, "DeepSeek", {}), (None, None, None))
        self.assertEqual(rb[0], round(94 * 1.073741824, 1))
        _, c = self.write(args(ds4_rb=rb), old={"args": [], "env": {"SAGUARO_DS4_COPY_GB": "40"}})
        self.assertEqual(c["env"]["SAGUARO_DS4_COPY_GB"], f"{rb[0]:g}")
        self.assertEqual(c["installer"]["ram_budget_gib"], 96)
        c = maya.RB.apply_to(c, c["installer"]["ram_budget_menu"]["top"])
        self.assertNotIn("SAGUARO_DS4_COPY_GB", c["env"])

    def test_exl3_pictures_on_v100(self):
        """The EXL3 quant's vision tower is the GGUF's (the same BF16 cuBLAS GEMMs): pictures on V100s too, and a setup
        again after a config with --vision off turns them on; --no-vision keeps them off."""
        pc = {"gpus": [{"index": i, "arch": "70"} for i in range(3)]}
        old = {"args": ["--pack", "/old", "--max-context", "65536", "--vision", "off"]}
        (self.root / "maya-ds4.json").write_text(json.dumps(old))
        for no_vision in (False, True):
            p = maya.write_config_ds4(args(no_vision=no_vision), pc, {"lib_dirs": []}, Path("/m/DS/maya-ds4"), 131072,
                                      Path("/models"), Path("/m/DS"), "exl3")
            a = json.loads(p.read_text())["args"]
            self.assertEqual("--vision" in a, no_vision)

    def test_again_keeps_what_it_does_not_ask(self):
        old = {"args": ["--pack", "/old/maya-ds4", "--max-context", "262144", "--tp", "1", "--prefill-chunk", "4096"],
               "gpu": [0, 1, 2], "reasoning_effort": "max", "sampling": {"temperature": 0.6}, "host": "0.0.0.0", "api_key": "k",
               "env": {"SAGUARO_DS4_RING_MB": "800"}}
        _, c = self.write(args(no_vision=True, vram_reserve_mib=900, env=["SAGUARO_DS4_CHUNK_MIN=256"]), old)
        a = c["args"]
        self.assertEqual(a[a.index("--max-context") + 1], "131072")    # (asked now)
        self.assertEqual(a[a.index("--tp") + 1], "1")
        self.assertEqual(a[a.index("--prefill-chunk") + 1], "4096")
        self.assertEqual(a[a.index("--reserve-mib") + 1], "900")
        self.assertEqual(a[a.index("--vision") + 1], "off")
        # (the model's own sampling and level every setup - the owner, 2026-10-27: no exceptions; a user's own are the
        #  page's, per browser)
        self.assertEqual((c["reasoning_effort"], c["sampling"], c["host"], c["api_key"]),
                         (maya.DS4_EFFORT, maya.DS4_SAMPLING, "0.0.0.0", "k"))
        self.assertEqual(c["env"], {"SAGUARO_DS4_RING_MB": "800", "SAGUARO_DS4_CHUNK_MIN": "256",   # (+ this install's own slot folder)
                                    "SAGUARO_DS4_SLOT_DIR": str(self.root / "var" / "models" / "DS" / "slots")})

    def tuned(self, tp=8, threads=33):
        key = maya.hardware_key({"gpu": [0, 1, 2], "args": ["--max-context", "131072"], "installer": {"quant": maya.DS4, "ds4_quant": "exl3"}})
        maya.CAL_STORE.write_text(json.dumps({key: {"args": {"--tp": tp, "--cpu-threads": threads},
                                                    "date": "2026-10-19"}}))

    def test_tuned_before_is_used(self):
        self.tuned()
        _, c = self.write(args())
        a = [x for i, x in enumerate(c["args"]) if "--expert-profile" not in c["args"][max(0, i - 1):i + 1]]
        self.assertEqual(a[-6:], ["--tp", "8", "--reserve-mib", "3072", "--cpu-threads", "33"])
        self.tuned(threads=None)                       # (the engine's own threads: no flag)
        (self.root / "saguaro-ds4.json").unlink()      # (a fresh setup: no config before)
        _, c = self.write(args())
        self.assertNotIn("--cpu-threads", c["args"])

    def test_the_config_befores_own_wins(self):
        self.tuned()
        _, c = self.write(args(), {"args": ["--pack", "/old/maya-ds4", "--max-context", "131072", "--tp", "3"],
                                   "gpu": [0, 1, 2]})   # (its GPUs: as chosen now)
        a = c["args"]
        self.assertEqual((a[a.index("--tp") + 1], a[a.index("--cpu-threads") + 1]), ("3", "33"))

    def test_tp_follows_the_gpus_chosen_now(self):
        """#436: a config for two GPUs set up again for one - --tp 2 kept made the engine fail later"""
        two = {"args": ["--pack", "/old/maya-ds4", "--max-context", "131072", "--tp", "2", "--prefill-chunk", "4096"],
               "gpu": [0, 1]}
        _, c = self.write(args(), two, n_gpus=1)
        a = c["args"]
        self.assertEqual((a[a.index("--tp") + 1], c["gpu"]), ("1", [0]))
        self.assertEqual(a[a.index("--threads") + 1], "on")           # (one GPU: the chunked prompt path)
        self.assertEqual(a[a.index("--prefill-chunk") + 1], "4096")   # (the rest kept as before)
        one = {"args": ["--pack", "/old/maya-ds4", "--max-context", "131072", "--tp", "1", "--threads", "on"],
               "gpu": [0]}
        _, c = self.write(args(), one, n_gpus=3)                       # (one GPU -> three)
        self.assertEqual(c["args"][c["args"].index("--tp") + 1], "2")
        _, c = self.write(args(), {"args": ["--tp", "4"], "gpu": [0, 1]}, n_gpus=3)   # (other GPUs, even as many)
        self.assertEqual(c["args"][c["args"].index("--tp") + 1], "2")
        _, c = self.write(args(), {"args": ["--tp", "4"], "gpu": [0, 1, 2]}, n_gpus=3)   # (more than the GPUs)
        self.assertEqual(c["args"][c["args"].index("--tp") + 1], "2")
        self.assertFalse(maya.tp_keepable({"args": ["--tp", "1"]}, {"gpus": [{"index": 0}]}))   # (no GPU list)
        self.assertTrue(maya.tp_keepable({"args": [], "gpu": [0]}, {"gpus": [{"index": 0}]}))

    def test_a_tuning_for_other_gpus_does_not_hold_the_tp(self):
        self.tuned()                                                    # (tuned for GPUs 0-2: --tp 8)
        _, c = self.write(args(), {"args": ["--tp", "1"], "gpu": [0]})  # (the config before: one GPU)
        self.assertEqual(c["args"][c["args"].index("--tp") + 1], "8")

    def test_gguf_config(self):
        pc = {"gpus": [{"index": 0}]}
        p = maya.write_config_ds4(args(), pc, {}, Path("/m/G/maya-ds4"), 65536, Path("/models"), Path("/m/G"),
                                  "gguf-q8")
        c = json.loads(p.read_text())
        self.assertEqual(c["args"][c["args"].index("--vision") + 1], "off")   # (no vision tower in a GGUF)
        self.assertEqual(c["installer"]["ds4_quant"], "gguf-q8")
        self.assertEqual(maya.config_family(c), "deepseek")

    def test_reserve_mib(self):
        """v1.2.1-A: the VRAM the config keeps free follows the display rule on both vendors - 3072 where the desktop
        may run (a connected or unknown display), 512 on a card no display runs on, 1024 on a Linux AMD APU - and the
        user's --vram-reserve-mib, or the config before's own --reserve-mib, come first."""
        def reserve(gpu, old=None, backend="hip", **kw):
            for name in ("maya-ds4-hip.json", "maya-ds4.json",       # (a fresh setup, or the one before: `old`
                              "saguaro-ds4-hip.json", "saguaro-ds4.json"):   #  - either family may be there)
                (self.root / name).unlink(missing_ok=True)
            if old is not None:
                (self.root / ("maya-ds4-hip.json" if backend == "hip" else "maya-ds4.json")).write_text(
                    json.dumps(old))
            pc = {"backend": backend, "gpus": [dict(gpu, index=0)]}
            p = maya.write_config_ds4(args(**kw), pc, {}, Path("/m/G/maya-ds4"), 65536, Path("/models"), Path("/m/G"),
                                      "maya-s")
            a = json.loads(p.read_text())["args"]
            return a[a.index("--reserve-mib") + 1] if "--reserve-mib" in a else None
        card = {"arch": "gfx1100", "name": "Radeon RX 7900 XTX", "vram_gb": 24}
        apu = {"arch": "gfx1151", "name": "Radeon 8060S", "vram_gb": 96}
        t4 = {"name": "Tesla T4", "vram_gb": 15.0, "arch": "75"}
        self.assertEqual(reserve(card), "3072")                       # (the desktop allocates beside the engine)
        self.assertEqual(reserve({**card, "display": True}), "3072")
        self.assertEqual(reserve({**card, "display": False, "vram_used_gb": 0.1}), "512")
        with patch.object(maya, "WIN", False):
            self.assertEqual(reserve(apu), "1024")
        with patch.object(maya, "WIN", True):
            self.assertEqual(reserve(apu), "3072")
        self.assertEqual(reserve(card, vram_reserve_mib=500), "500")  # (asked for)
        self.assertEqual(reserve(card, {"args": ["--reserve-mib", "2000"]}), "2000")   # (kept)
        # (v1.2.1-A: NVIDIA the same - a GeForce driving the desktop, a headless T4, an unknown display_active)
        self.assertEqual(reserve({**t4, "display": True}, backend="cuda"), "3072")
        self.assertEqual(reserve({**t4, "display": False}, backend="cuda"), "512")
        self.assertEqual(reserve(t4, backend="cuda"), "3072")         # (no fact: [N/A] / an old nvidia-smi)
        with patch.object(maya, "WIN", True):                          # (Windows too: nvidia-smi says it outright)
            self.assertEqual(reserve({**t4, "display": False}, backend="cuda"), "512")
        self.assertEqual(reserve(t4, backend="cuda", vram_reserve_mib=900), "900")
        self.assertEqual(reserve(t4, {"args": ["--reserve-mib", "2000"]}, backend="cuda"), "2000")   # (kept)

    def test_the_kept_reserve_is_said_when_the_cards_now_drive_no_display(self):
        """1.3.11 hotfix item 4: a card that no longer drives the display (the monitor moved to the iGPU) - a setup
        again with --yes keeps the old --reserve-mib (keep_args), no silent change, and the setup line says the
        display state detected now would give a different reserve (3072 desktop vs 512 headless) and how to apply
        it (--vram-reserve-mib N).  An equal rule says nothing."""
        def run(gpu, old, backend="hip"):
            for name in ("maya-ds4-hip.json", "maya-ds4.json", "saguaro-ds4-hip.json", "saguaro-ds4.json"):
                (self.root / name).unlink(missing_ok=True)
            if old is not None:
                (self.root / ("maya-ds4-hip.json" if backend == "hip" else "maya-ds4.json")).write_text(
                    json.dumps(old))
            pc = {"backend": backend, "gpus": [dict(gpu, index=0)]}
            said = []
            with patch.object(maya, "ok", lambda msg: said.append(msg)):
                p = maya.write_config_ds4(args(), pc, {}, Path("/m/G/maya-ds4"), 65536, Path("/models"), Path("/m/G"),
                                          "maya-s")
            a = json.loads(p.read_text())["args"]
            return (a[a.index("--reserve-mib") + 1] if "--reserve-mib" in a else None), said
        card = {"arch": "gfx1100", "name": "Radeon RX 7900 XTX", "vram_gb": 24}
        value, said = run({**card, "display": False, "vram_used_gb": 0.1}, {"args": ["--reserve-mib", "3072"]})
        self.assertEqual(value, "3072")                                    # (kept: no silent change)
        self.assertTrue(any("MiB stands" in s and "512" in s and "--vram-reserve-mib 512" in s for s in said), said)
        value, said = run({**card, "display": True}, {"args": ["--reserve-mib", "3072"]})
        self.assertEqual(value, "3072")
        self.assertFalse(any("MiB stands" in s for s in said), said)       # (the rule agrees: nothing said)
        value, said = run({"name": "Tesla T4", "vram_gb": 15.0, "arch": "75", "display": False},
                          {"args": ["--reserve-mib", "3072"]}, backend="cuda")
        self.assertEqual(value, "3072")                                    # (kept on NVIDIA too)
        self.assertTrue(any("MiB stands" in s and "--vram-reserve-mib 512" in s for s in said), said)

    def test_hip_reserve_marked_as_the_setups(self):   # (#1156: the engine keeps the default rule beside the setup's own)
        def env(old=None, **kw):
            for n in ("maya-ds4-hip.json", "saguaro-ds4-hip.json"):   # (either family: the one before, or fresh)
                (self.root / n).unlink(missing_ok=True)
            if old is not None:
                (self.root / "maya-ds4-hip.json").write_text(json.dumps(old))
            pc = {"backend": "hip", "gpus": [{"arch": "gfx1100", "name": "Radeon RX 7900 XTX", "vram_gb": 24, "index": 0}]}
            p = maya.write_config_ds4(args(**kw), pc, {}, Path("/m/G/maya-ds4"), 65536, Path("/models"), Path("/m/G"),
                                      "maya-s")
            return (json.loads(p.read_text()).get("env") or {}).get("SAGUARO_VRAM_RESERVE_SETUP_MB")
        self.assertEqual(env(), "3072")                                            # (written by the setup: marked)
        self.assertEqual(env(vram_reserve_mib=3072), "0")                          # (the user's, even the same figure)
        self.assertEqual(env({"args": ["--reserve-mib", "3072"]}), "3072")         # (a v1.1.75 config: the setup's)
        self.assertIsNone(env({"args": ["--reserve-mib", "1024"]}))                # (set by hand: the user's)
        self.assertEqual(env({"args": ["--reserve-mib", "3072"], "env": {"SAGUARO_VRAM_RESERVE_SETUP_MB": "0"}}), "0")
        p, c = self.write(args(vram_reserve_mib=900))                              # (NVIDIA: no line)
        self.assertNotIn("SAGUARO_VRAM_RESERVE_SETUP_MB", c.get("env") or {})

    def test_hip_ram_store(self):
        def store(quant, old=None, win=False):
            for name in ("maya-ds4-hip.json", "saguaro-ds4-hip.json"):   # (the one before: either family's name)
                (self.root / name).unlink(missing_ok=True)
            if old is not None:
                (self.root / "maya-ds4-hip.json").write_text(json.dumps(old))
            pc = {"backend": "hip", "gpus": [{"index": 0, "arch": "gfx1201", "name": "RX 9070 XT", "vram_gb": 16}]}
            with patch.object(maya, "WIN", win):
                p = maya.write_config_ds4(args(), pc, {}, Path("/m/G/maya-ds4"), 65536, Path("/models"), Path("/m/G"),
                                          quant)
            a = json.loads(p.read_text())["args"]
            return a[a.index("--ssd-cache") + 1] if "--ssd-cache" in a else None
        self.assertEqual(store("maya-s"), "auto")                     # (AMD, Linux, a GGUF: the RAM store)
        self.assertIsNone(store("maya-s", win=True))                  # (Windows: as before)
        self.assertIsNone(store("exl3"))                              # (the store holds a GGUF's experts only)
        self.assertEqual(store("maya-s", {"args": ["--ssd-cache", "40"]}), "40")   # (the user's own, kept)
        p, c = self.write(args())                                     # (NVIDIA: as before)
        self.assertNotIn("--ssd-cache", c["args"])

    def test_dspark_none_when_the_pack_has_a_drafter(self):
        """write_config_ds4's drafting line (the speed calibration's first half, saguaro.py:9448): a pack whose
        tensors.txt carries the drafter's 't mtp.' lines - the 1214 dflash drafter's pack is one (pack_gguf.py's
        drafter path writes the mtp.* tensors that way, tools/ds4/pack_gguf.py:645-654) - gets --dspark none:
        the stock config runs --dspark none until the speed calibration finds that drafting pays here.  A pack
        with no drafter gets no --dspark at all (the engine's own default).  The 1214 identity (model=
        DS4_1214) rides the same line: the config's model_name / installer.quant are 1214's."""
        pc = {"gpus": [{"index": i} for i in range(3)]}
        pack = self.root / "maya-ds4"
        pack.mkdir()
        (pack / "tensors.txt").write_text("file 0 m-00001-of-00006.gguf\nt mtp.0.attn.wq_a.weight BF16 0 0 2 1\n")
        p = maya.write_config_ds4(args(), pc, {"lib_dirs": []}, pack, 131072, Path("/models"), Path("/m/DS"),
                                  model=maya.DS4_1214)
        c = json.loads(p.read_text())
        a = c["args"]
        self.assertEqual(a.count("--dspark"), 1)
        self.assertEqual(a[a.index("--dspark") + 1], "none")
        self.assertEqual(c["model_name"], maya.DS4_1214_MODEL_NAME)
        self.assertEqual(c["installer"]["quant"], maya.DS4_1214)
        plain = self.root / "maya-ds4-nod"
        plain.mkdir()
        (plain / "tensors.txt").write_text("file 0 m-00001-of-00006.gguf\nt layers.0.attn.wq_a.weight BF16 0 0 2 1\n")
        p.unlink()                                                # (no config before: the second start's own)
        p = maya.write_config_ds4(args(), pc, {"lib_dirs": []}, plain, 131072, Path("/models"), Path("/m/DS"))
        self.assertNotIn("--dspark", json.loads(p.read_text())["args"])


class ExpertParallel(unittest.TestCase):
    """SAGUARO_DS4_EP - the setup writes it (and SAGUARO_DS4_EP_PAIRS for the cards it chooses) where the engine's
    own EP preconditions hold (src/ds4's ep_reserve): a GGUF pack, two or more cards to pair, and none of the
    switches EP refuses at the load on (SAGUARO_DS4_HELPER at any index, SAGUARO_DS4_TP_GGUF_UNEVEN, SAGUARO_DS4_RECENT
    above 0, SAGUARO_DS4_LAND - which defaults the recent slots on a GGUF) in the config's env.  The expert room the
    partner pools take stays the engine's own load-time check - the free VRAM there is the setup's to guess.  AMD: the
    engine's EP path builds for HIP (the HIP-compat check is green on it) but it has never been measured on an AMD
    card - the 12-03 figures are 4x T4 - and the module warm EP forces is a no-op on HIP, its kernel interposer
    CUDA-only - so the setup leaves EP off on AMD, opt-in through the config's env as before."""

    T4 = {"name": "Tesla T4", "vram_gb": 15.0, "arch": "75"}

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.patches = [patch.object(maya, "ROOT", self.root), patch.object(maya, "say", lambda *a: None),
                        patch.object(maya, "ok", lambda *a: None), patch.object(maya, "step", lambda *a: None)] + \
            fake_pc(self.root)
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def write(self, n_gpus=4, quant="gguf-q8", backend="cuda", old=None, env=None, ernie=False):
        for name in ("maya-ds4.json", "maya-ernie55.json", "saguaro-ds4.json", "saguaro-ernie55.json"):
            (self.root / name).unlink(missing_ok=True)   # (each call a fresh setup unless it names the config before)
        if old is not None:
            (self.root / ("maya-ernie55.json" if ernie else "maya-ds4.json")).write_text(json.dumps(old))
        pc = {"backend": backend, "gpus": [dict(self.T4, index=i) for i in range(n_gpus)]}
        if ernie:
            p = maya.write_config_ernie(args(env=env or []), pc, {}, Path("/m/E/maya-ds4"), 65536,
                                        Path("/models"), Path("/m/E"), quant)
        else:
            p = maya.write_config_ds4(args(env=env or []), pc, {}, Path("/m/G/maya-ds4"), 65536,
                                      Path("/models"), Path("/m/G"), quant)
        return json.loads(p.read_text())

    def ep(self, c):
        return (c.get("env") or {}).get("SAGUARO_DS4_EP")

    def test_four_t4(self):
        """4x T4, a GGUF quant: EP on, the cards paired as the engine numbers them (0:1,2:3 - the server's
        CUDA_VISIBLE_DEVICES is the config's gpu list, so the engine's CUDA ids are 0 .. n-1)."""
        c = self.write(n_gpus=4)
        self.assertEqual((self.ep(c), c["env"]["SAGUARO_DS4_EP_PAIRS"]), ("1", "0:1,2:3"))

    def test_two_t4(self):
        """2x T4: EP on, one pair - the engine's default pairs (0:1,2:3) would not fit two cards, so the setup
        writes the pairs of the cards it chooses."""
        c = self.write(n_gpus=2)
        self.assertEqual((self.ep(c), c["env"]["SAGUARO_DS4_EP_PAIRS"]), ("1", "0:1"))

    def test_one_card(self):
        """One card: no partner to pair - no EP (EP's pairs name devices the engine must have)."""
        c = self.write(n_gpus=1)
        self.assertIsNone(self.ep(c))
        self.assertNotIn("SAGUARO_DS4_EP_PAIRS", c.get("env") or {})

    def test_amd(self):
        """AMD: the setup writes no EP.  The engine's EP path builds for HIP (the HIP-compat check is green on it)
        but it has never been measured on an AMD card, and the module warm EP forces is a no-op on HIP (its kernel
        interposer is CUDA-only) - EP stays opt-in there through the config's env."""
        c = self.write(n_gpus=4, backend="hip")
        self.assertIsNone(self.ep(c))
        self.assertNotIn("SAGUARO_DS4_EP_PAIRS", c.get("env") or {})

    def test_the_kept_reserve_notice_ernie(self):
        """1.3.11 hotfix item 4 for ERNIE (the review's LOW): a fresh setup writes the rule's --reserve-mib itself -
        nothing kept from the config before, the notice silent - while a --reserve-mib the config before carried,
        which the setup again keeps, says the line with the flag that applies the rule's figure."""
        said = []
        with patch.object(maya, "ok", lambda msg: said.append(msg)):
            c = self.write(ernie=True)
            self.assertEqual(c["args"][c["args"].index("--reserve-mib") + 1], "3072")
            self.assertFalse(any("MiB stands" in s for s in said), said)   # (a fresh setup keeps nothing)
            c = self.write(ernie=True, old={"args": ["--reserve-mib", "512"]})
            self.assertEqual(c["args"][c["args"].index("--reserve-mib") + 1], "512")   # (kept: no silent change)
            self.assertTrue(any("MiB stands" in s and "--vram-reserve-mib 3072" in s for s in said), said)

    def test_exl3_is_not_a_gguf(self):
        """The EXL3 quants are not GGUF packs: the engine refuses EP beside them, so the setup writes no EP."""
        for q in ("exl3", "exl3-3.5"):
            self.assertIsNone(self.ep(self.write(n_gpus=4, quant=q)), q)

    def test_what_the_engine_refuses(self):
        """A config's env carrying a switch EP refuses at the load - the helper GPU at any index (its 0 is a GPU,
        not off: the engine refuses EP beside any configured helper), uneven tensor parallel, the recent slots above
        0 or the 32 SAGUARO_DS4_LAND defaults them to on a GGUF - from the config before or from --env, gets no EP
        written onto it; an off value (0) does not refuse for the three the engine reads 0 as off."""
        for k, v in (("SAGUARO_DS4_HELPER", "2"), ("SAGUARO_DS4_HELPER", "0"),
                     ("SAGUARO_DS4_TP_GGUF_UNEVEN", "1"), ("SAGUARO_DS4_RECENT", "32"), ("SAGUARO_DS4_LAND", "1")):
            self.assertIsNone(self.ep(self.write(old={"args": [], "env": {k: v}})), (k, v))
            self.assertIsNone(self.ep(self.write(env=[f"{k}={v}"])), (k, v))
        for k in ("SAGUARO_DS4_TP_GGUF_UNEVEN", "SAGUARO_DS4_RECENT", "SAGUARO_DS4_LAND"):
            self.assertEqual(self.ep(self.write(old={"args": [], "env": {k: "0"}})), "1", k)

    def test_the_helper_at_index_0(self):
        """The helper GPU at index 0 with the layer GPUs elsewhere (--gpus 1,2,3 carrying SAGUARO_DS4_HELPER=0 and
        its pool): a legal shape the engine refuses EP beside - it refuses beside any configured helper (helper_id
        >= 0) - so the setup writes no EP; the helper's 0 is a GPU index, not the off value the other two switches
        read."""
        pc = {"gpus": [{"index": i} for i in (1, 2, 3)]}
        env = {"SAGUARO_DS4_HELPER": "0", "SAGUARO_DS4_HELPER_GB": "8", "SAGUARO_DS4_WARM_CAP_GB": "4"}
        self.assertIsNone(maya.ds4_ep_pairs(pc, True, False, env))
        self.assertEqual(maya.ds4_ep_pairs(pc, True, False, {}), "0:1")

    def test_a_hand_edited_config_env_value(self):
        """A hand-edited config carrying a JSON int: the server str()s the config's env into the engine's, so the
        rule reads it the same - 0 for the three the engine reads 0 as off does not refuse (EP written), and the
        helper's 0 is still a GPU index (no EP)."""
        for k in ("SAGUARO_DS4_TP_GGUF_UNEVEN", "SAGUARO_DS4_RECENT", "SAGUARO_DS4_LAND"):
            self.assertEqual(self.ep(self.write(old={"args": [], "env": {k: 0}})), "1", k)
        self.assertIsNone(self.ep(self.write(old={"args": [], "env": {"SAGUARO_DS4_HELPER": 0}})))
        self.assertIsNone(self.ep(self.write(old={"args": [], "env": {"SAGUARO_DS4_RECENT": 32}})))

    def test_setup_again_re_pairs_the_cards_chosen_now(self):
        """A setup again writes the pairs of the cards it chooses now: the config before's 0:1,2:3 (four cards)
        becomes 0:1 on two - the old pairs would not fit - and an EP=0 the config before carried by hand is the
        setup's decision now."""
        old = {"args": ["--pack", "/old/maya-ds4", "--max-context", "65536", "--tp", "2"], "gpu": [0, 1, 2, 3],
               "env": {"SAGUARO_DS4_EP": "1", "SAGUARO_DS4_EP_PAIRS": "0:1,2:3"}}
        c = self.write(n_gpus=2, old=old)
        self.assertEqual((self.ep(c), c["env"]["SAGUARO_DS4_EP_PAIRS"]), ("1", "0:1"))
        old["env"] = {"SAGUARO_DS4_EP": "0"}
        c = self.write(n_gpus=4, old=old)
        self.assertEqual(self.ep(c), "1")

    def test_odd_cards_pair_in_turn(self):
        """An odd card count pairs the cards in turn and leaves the last without a partner (the engine skips a
        device no pair names); the rule itself on the counts the setup reaches."""
        self.assertEqual(maya.ds4_ep_pairs({"gpus": [{"index": i} for i in range(3)]}, True, False, {}), "0:1")
        self.assertEqual(maya.ds4_ep_pairs({"gpus": [{"index": i} for i in range(5)]}, True, False, {}), "0:1,2:3")
        c = self.write(n_gpus=3)
        self.assertEqual(c["env"]["SAGUARO_DS4_EP_PAIRS"], "0:1")

    def test_ernie(self):
        """ERNIE's pack is a GGUF's and its setup forces --tp 1 (one GPU a layer): the same rule writes EP there -
        two or more cards pair, one card does not."""
        c = self.write(n_gpus=2, quant="ernie-s", ernie=True)
        self.assertEqual((self.ep(c), c["env"]["SAGUARO_DS4_EP_PAIRS"]), ("1", "0:1"))
        self.assertIsNone(self.ep(self.write(n_gpus=1, quant="ernie-s", ernie=True)))


class LiveBoxParity(unittest.TestCase):
    """PLAN-ds4-stock-config-parity: a stock --setup on the live 4x Tesla T4 + 2-socket host's profile writes the
    live config's tuning by hardware class (ref/live-1017-mangonel.json against ref/stock-1214-mangonel.json - both
    untracked, the figures pinned here), and boxes of other hardware get neither the T4's, the host's nor the
    split's class.  The profile: 4x Tesla T4 (15 GB, compute capability 7.5), a two-socket 16-core Linux host,
    256 GB of RAM, UD-IQ2_XXS (the live quant's family; its manifest's 166 GB).  No GPU, no engine."""

    T4 = {"name": "Tesla T4", "vram_gb": 15.0, "arch": "75"}
    CPU2 = {"sockets": 2, "cores": 16}

    # ref/live-1017-mangonel.json's env: every SAGUARO_DS4_* key of it (its SLOT_DIR is an install's own folder and
    # its CUDA_DEVICE_ORDER the server's child_env writes - neither is a setting a class carries).
    LIVE = {"SAGUARO_DS4_SETTLE_MS": "0", "SAGUARO_DS4_SLOT_KEEP": "1", "SAGUARO_DS4_SLOT_GB": "64",
            "SAGUARO_DS4_RING_MB": "400", "SAGUARO_DS4_COPY_INTERLEAVE": "1", "SAGUARO_DS4_ATTN_GH": "2",
            "SAGUARO_DS4_ROUTE_FUSE": "2", "SAGUARO_DS4_HC_FUSE": "2", "SAGUARO_DS4_HEAD_COLS": "16",
            "SAGUARO_DS4_DECODE_TRIM": "7", "SAGUARO_DS4_HC_MIX_SPLIT": "2", "SAGUARO_DS4_ROUTER_BF16": "1",
            "SAGUARO_DS4_FLOW_DIRECT": "1", "SAGUARO_DS4_YOCO_FLOW": "1", "SAGUARO_DS4_COMBINE_ROWS": "1",
            "SAGUARO_DS4_ATTN_V7_T4": "1", "SAGUARO_DS4_COPY_DIRECT": "1", "SAGUARO_DS4_COPY_THP": "0",
            "SAGUARO_DS4_DRAFT_VRAM": "32", "SAGUARO_DS4_DRAFT_COST": "1", "SAGUARO_DS4_RESTORE_POINTS": "16",
            "SAGUARO_DS4_REWIND": "1", "SAGUARO_DS4_BORROW": "1", "SAGUARO_DS4_FAT_LENT": "1",
            "SAGUARO_DS4_READ_HELP": "0:2,1:3", "SAGUARO_DS4_READ_HELP_SHARE": "0.5", "SAGUARO_DS4_LEND_SHADOW": "1",
            "SAGUARO_DS4_PIN_OVERLAP": "1", "SAGUARO_DS4_PIN_THREADS": "16", "SAGUARO_DS4_INDEX_TC_SM75": "1",
            "SAGUARO_DS4_ROUTER_T": "16", "SAGUARO_DS4_ROUTER_RW": "2", "SAGUARO_DS4_ELASTIC_CONV": "1",
            "SAGUARO_DS4_PICK_MAX": "128", "SAGUARO_DS4_READER": "1", "SAGUARO_DS4_PREFETCH": "1",
            "SAGUARO_DS4_NUMA_STAGE": "1", "SAGUARO_DS4_EP": "1"}

    # The live config's keys a stock setup does NOT write, and why (REPORT-ds4-stock-config-parity.md's table has
    # each): the engine's own default already (SETTLE_MS 0, SLOT_KEEP, ELASTIC_CONV's auto - the live 1 forces what
    # the auto turns on there), the drafter's (DRAFT_VRAM / DRAFT_COST: the stock config runs --dspark none until
    # the calibration finds drafting pays), the box's own caps and behaviour answers (SLOT_GB, RESTORE_POINTS,
    # REWIND - exact but unmeasured, the manager's), the answer-changing general ones the live box waived for
    # itself alone (PREFETCH, PICK_MAX) and READER - the engine's default since this plan's step 3, so a config
    # need not carry it.
    NOT_WRITTEN = ("SAGUARO_DS4_SETTLE_MS", "SAGUARO_DS4_SLOT_KEEP", "SAGUARO_DS4_SLOT_GB",
                   "SAGUARO_DS4_ELASTIC_CONV", "SAGUARO_DS4_DRAFT_VRAM", "SAGUARO_DS4_DRAFT_COST",
                   "SAGUARO_DS4_RESTORE_POINTS", "SAGUARO_DS4_REWIND", "SAGUARO_DS4_PICK_MAX",
                   "SAGUARO_DS4_READER", "SAGUARO_DS4_PREFETCH")

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.patches = [patch.object(maya, "ROOT", self.root), patch.object(maya, "say", lambda *a: None),
                        patch.object(maya, "ok", lambda *a: None), patch.object(maya, "step", lambda *a: None),
                        patch.object(maya, "warn", lambda *a: None),
                        patch.object(maya, "mem_gb", return_value=(256.0, 220.0))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def write(self, n_gpus=4, quant="gguf-iq2_xxs", cpu=None, backend="cuda", old=None, a=None, card=None):
        for name in ("maya-ds4.json", "saguaro-ds4.json"):
            (self.root / name).unlink(missing_ok=True)   # (each call a fresh setup unless it names the config before)
        if old is not None:
            (self.root / "maya-ds4.json").write_text(json.dumps(old))
        g = dict(card or self.T4)
        pc = {"backend": backend, "gpus": [{**g, "index": i} for i in range(n_gpus)]}
        with patch.object(maya, "qfn_cpu_info", return_value=dict(cpu or self.CPU2)):
            p = maya.write_config_ds4(a or args(), pc, {}, Path("/m/G/maya-ds4"), 131072,
                                      Path("/models"), Path("/m/G"), quant)
        return json.loads(p.read_text())

    def test_the_live_box_gets_the_live_tuning(self):
        """The plan's profile: the config a stock setup writes on the live box's hardware carries every one of the
        live config's tuning keys at its live value - and exactly those (the classes' 26, EP and its pairs, the
        slot folder): nothing the engine defaults, the drafter or the box's own answers sneaks in."""
        c = self.write()
        env = c["env"]
        written = {k: v for k, v in self.LIVE.items() if k not in self.NOT_WRITTEN and k != "SAGUARO_DS4_EP"}
        self.assertEqual(len(written), 26)                        # (12 the T4's, 7 the host's, 7 the split's)
        self.assertEqual(env, {**written,
                               "SAGUARO_DS4_EP": "1", "SAGUARO_DS4_EP_PAIRS": "0:1,2:3",
                               "SAGUARO_DS4_SLOT_DIR": env["SAGUARO_DS4_SLOT_DIR"]})
        for k in self.NOT_WRITTEN:
            self.assertNotIn(k, env, k)
        self.assertNotIn("CUDA_DEVICE_ORDER", env)                # (the server's child_env writes it)
        a = c["args"]
        self.assertEqual(a[a.index("--parallel") + 1], "4")       # (the live box's own: the 4 cards' conversations)
        self.assertNotIn("--prefill-chunk", a)                    # (the engine's own RAM/VRAM rule: 8192 on this class)

    def test_a_single_t4_gets_the_cards_class_alone(self):
        """One T4: the per-card kernels (and the ring) are the card's own; the helper, the borrow and the flow's
        trio are several cards'; and one card answers one at a time (--parallel unwritten)."""
        c = self.write(n_gpus=1)
        env = c["env"]
        self.assertEqual(env.get("SAGUARO_DS4_INDEX_TC_SM75"), "1")
        self.assertEqual(env.get("SAGUARO_DS4_RING_MB"), "400")
        self.assertEqual(env.get("SAGUARO_DS4_NUMA_STAGE"), "1")   # (the host's class is the host's)
        for k in ("SAGUARO_DS4_READ_HELP", "SAGUARO_DS4_BORROW", "SAGUARO_DS4_FLOW_DIRECT"):
            self.assertNotIn(k, env, k)
        self.assertNotIn("--parallel", c["args"])

    def test_other_cards_get_no_t4_class(self):
        """Compute capability 8.0: no sm_75 tuning - the split's and the host's classes are the cards' count and
        the host's sockets, not the model's."""
        env = self.write(card={**self.T4, "arch": "80", "name": "A100"})["env"]
        for k in ("SAGUARO_DS4_INDEX_TC_SM75", "SAGUARO_DS4_ATTN_V7_T4", "SAGUARO_DS4_ATTN_GH", "SAGUARO_DS4_RING_MB"):
            self.assertNotIn(k, env, k)
        self.assertEqual(env.get("SAGUARO_DS4_BORROW"), "1")
        self.assertEqual(env.get("SAGUARO_DS4_NUMA_STAGE"), "1")

    def test_one_socket_gets_no_host_class(self):
        """A one-socket host: no NUMA staging, no interleaved copies, no pin threads - and the T4's own class
        rides regardless."""
        env = self.write(cpu={"sockets": 1, "cores": 16})["env"]
        for k in ("SAGUARO_DS4_NUMA_STAGE", "SAGUARO_DS4_COPY_INTERLEAVE", "SAGUARO_DS4_PIN_OVERLAP",
                  "SAGUARO_DS4_PIN_THREADS", "SAGUARO_DS4_COPY_DIRECT", "SAGUARO_DS4_COPY_THP"):
            self.assertNotIn(k, env, k)
        self.assertEqual(env.get("SAGUARO_DS4_INDEX_TC_SM75"), "1")

    def test_amd_gets_no_cards_or_split_class(self):
        """AMD: the T4 kernels and the flow's/read helper's tuning are the live NVIDIA box's - unwritten there;
        the host's class is the host's own, a vendor aside."""
        env = self.write(backend="hip", card={"name": "RX 9070 XT", "arch": "gfx1201", "vram_gb": 16})["env"]
        for k in ("SAGUARO_DS4_INDEX_TC_SM75", "SAGUARO_DS4_ATTN_V7_T4", "SAGUARO_DS4_BORROW",
                  "SAGUARO_DS4_READ_HELP", "SAGUARO_DS4_FLOW_DIRECT"):
            self.assertNotIn(k, env, k)
        self.assertEqual(env.get("SAGUARO_DS4_NUMA_STAGE"), "1")

    def test_exl3_gets_no_split_class(self):
        """The EXL3 quants are not GGUF packs: the flow and the lent experts are a GGUF's - unwritten; the kernels'
        and the host's classes are the cards' and the host's, a quant aside."""
        env = self.write(quant="exl3")["env"]
        for k in ("SAGUARO_DS4_BORROW", "SAGUARO_DS4_FAT_LENT", "SAGUARO_DS4_READ_HELP", "SAGUARO_DS4_FLOW_DIRECT",
                  "SAGUARO_DS4_YOCO_FLOW", "SAGUARO_DS4_COMBINE_ROWS"):
            self.assertNotIn(k, env, k)
        self.assertEqual(env.get("SAGUARO_DS4_INDEX_TC_SM75"), "1")
        self.assertEqual(env.get("SAGUARO_DS4_NUMA_STAGE"), "1")

    def test_the_config_before_and_env_win_over_the_classes(self):
        """A setting the config before carries (a hand's tweak) or --env gives keeps its value over the class."""
        env = self.write(old={"args": [], "env": {"SAGUARO_DS4_RING_MB": "800", "SAGUARO_DS4_BORROW": "0"}})["env"]
        self.assertEqual((env["SAGUARO_DS4_RING_MB"], env["SAGUARO_DS4_BORROW"]), ("800", "0"))
        env = self.write(a=args(env=["SAGUARO_DS4_PIN_THREADS=4"]))["env"]
        self.assertEqual(env["SAGUARO_DS4_PIN_THREADS"], "4")

    def test_parallel_given_or_kept_wins_over_the_default(self):
        c = self.write(a=args(parallel=2))
        self.assertEqual(c["args"][c["args"].index("--parallel") + 1], "2")
        c = self.write(old={"args": ["--pack", "/old/maya-ds4", "--max-context", "65536", "--parallel", "1"]})
        self.assertEqual(c["args"][c["args"].index("--parallel") + 1], "1")   # (a choice, kept: not the default's)

    def test_parallel_follows_the_memory(self):
        """--parallel 4 stands while the 4 conversations' smallest-context caches fit the VRAM + RAM beyond the
        model's files; 40 GB of RAM beside 4x T4 and UD-IQ2_XXS do not hold them - nothing written.  Eight cards
        still cap at DS4_PAR_MAX (the live box's measurement: 8 no gain over 4)."""
        with patch.object(maya, "mem_gb", return_value=(40.0, 30.0)):
            self.assertNotIn("--parallel", self.write()["args"])
        gpus = [{**self.T4, "index": i} for i in range(8)]
        self.assertEqual(maya.ds4_parallel_default({"gpus": gpus}, "gguf-iq2_xxs"), maya.DS4_PAR_MAX)
        self.assertEqual(maya.ds4_parallel_default({"gpus": gpus[:2]}, "gguf-iq2_xxs"), 2)

    def test_parallel_default_reads_the_checkpoint_footprint(self):
        """NITS-141 int-1310d N1: the --parallel default computed its spare against the hardcoded 1017 footprint -
        ds4_memory_gb(quant) with its default model - while the recommendation beside it (ds4_recommended_context)
        read the model's own, so on a 1214 install the default could name one conversation more than the footprint
        holds.  It reads the checkpoint the setup runs now: ds4_memory_gb(quant, model)."""
        gpus = [{**self.T4, "index": i} for i in range(4)]
        asked = []
        def fake(quant, model=maya.DS4):
            asked.append(model)
            return 1e9 if model == maya.DS4_1214 else 1.0    # (1214's files leave no spare; 1017's leave all of it)
        with patch.object(maya, "ds4_memory_gb", fake), patch.object(maya, "mem_gb", return_value=(40.0, 30.0)):
            n_1017 = maya.ds4_parallel_default({"gpus": gpus, "backend": "cuda"}, "gguf-iq2_xxs", maya.DS4)
            n_1214 = maya.ds4_parallel_default({"gpus": gpus, "backend": "cuda"}, "gguf-iq2_xxs", maya.DS4_1214)
        self.assertEqual(asked, [maya.DS4, maya.DS4_1214])   # (the model reaches the footprint, not the 1017 default)
        self.assertEqual(n_1017, 4)                          # (1 GB of files: the 4 caches fit - the cards' own count)
        self.assertEqual(n_1214, 1)                          # (1214's files leave no spare: down to the engine's own 1)

    def test_pin_threads_follow_the_cores(self):
        """PIN_THREADS is the host's physical cores capped at the engine's 32 (the live box's 16 on 16 cores);
        cores unread: the engine's 8 stands, nothing written."""
        self.assertEqual(self.write(cpu={"sockets": 2, "cores": 24})["env"]["SAGUARO_DS4_PIN_THREADS"], "24")
        self.assertEqual(self.write(cpu={"sockets": 2, "cores": 64})["env"]["SAGUARO_DS4_PIN_THREADS"], "32")
        self.assertNotIn("SAGUARO_DS4_PIN_THREADS", self.write(cpu={"sockets": 2, "cores": 0})["env"])

    def test_read_help_pairs_the_cards_in_turn(self):
        """READ_HELP pairs the cards i:i+n//2 - the live 0:2,1:3's own shape on four, 0:1 on two and three (an
        odd last card without a helper, as EP_PAIRS leaves it)."""
        self.assertEqual(self.write(n_gpus=2)["env"]["SAGUARO_DS4_READ_HELP"], "0:1")
        self.assertEqual(self.write(n_gpus=3)["env"]["SAGUARO_DS4_READ_HELP"], "0:1")
        self.assertEqual(self.write(n_gpus=6)["env"]["SAGUARO_DS4_READ_HELP"], "0:3,1:4,2:5")


class Calibrate(unittest.TestCase):
    """./saguaro.sh --calibrate on a DeepSeek config: tools/calibrate_ds4_tp.py's result into the config and the store."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.cfg = self.root / "maya-ds4.json"
        self.cfg.write_text(json.dumps({"exe": str(maya.DS4_EXE), "gpu": [0, 1, 2], "installer": {"family": "deepseek",
                                        "quant": maya.DS4}, "args": ["--pack", "/m/maya-ds4", "--max-context",
                                                                     "65536", "--tp", "2", "--cpu-threads", "40"]}))
        self.patches = [patch.object(maya, "say", lambda *a: None), patch.object(maya, "ok", lambda *a: None),
                        patch.object(maya, "warn", lambda *a: None)] + fake_pc(self.root)
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_result_saved(self):
        res = {"args": {"--tp": 8, "--cpu-threads": None},
               "report": {"tok_s": 151.0, "own_tok_s": 103.0, "prompt_tok_s": 607}}
        with patch.object(maya, "busy_gpus", return_value=[]), \
                patch.object(maya.CAL4, "run", return_value=res) as run:
            self.assertTrue(maya.calibrate_config(self.cfg))   # (a DeepSeek config: calibrate_ds4_tp's tuning)
        self.assertEqual(run.call_args.args[1], [15.9, 15.9, 15.9])   # (the config's GPUs' memory)
        c = json.loads(self.cfg.read_text())
        self.assertEqual(c["args"], ["--pack", "/m/maya-ds4", "--max-context", "65536", "--tp", "8"])
        self.assertEqual(c["installer"]["calibration"]["tok_s"], 151.0)
        store = json.loads(maya.CAL_STORE.read_text())
        self.assertEqual(store[maya.hardware_key(c)]["args"], {"--tp": 8, "--cpu-threads": None})

    def test_fallback_grouping_saved_and_shown_in_summary(self):
        res = {"args": {"--tp": 2, "--cpu-threads": None},
               "report": {"tok_s": 15.1, "own_tok_s": 15.1, "prompt_tok_s": 502,
                          "effective_tp": [1, 1, 1], "tp_groups": {"2": [1, 1, 1], "3": [1, 1, 1]},
                          "tp_skipped": {"3": "same effective grouping as --tp 2: not compared"}}}
        with patch.object(maya, "busy_gpus", return_value=[]), \
                patch.object(maya.CAL4, "run", return_value=res), patch.object(maya, "ok") as output:
            self.assertTrue(maya.calibrate_config(self.cfg))
        saved = json.loads(self.cfg.read_text())["installer"]["calibration"]
        self.assertEqual(saved["effective_tp"], [1, 1, 1])
        self.assertEqual(saved["tp_skipped"], res["report"]["tp_skipped"])
        self.assertIn("effective TP per GPU: 1/1/1", output.call_args.args[0])

    def test_busy_gpus(self):
        with patch.object(maya, "busy_gpus", return_value=[(0, 15000)]), patch.object(maya.CAL4, "run") as run:
            self.assertFalse(maya.calibrate_config(self.cfg))
        run.assert_not_called()

    def test_failed_keeps_the_config(self):
        before = self.cfg.read_text()
        with patch.object(maya, "busy_gpus", return_value=[]), \
                patch.object(maya.CAL4, "run", side_effect=RuntimeError("engine exited")):
            self.assertFalse(maya.calibrate_config(self.cfg))
        self.assertEqual(self.cfg.read_text(), before)
        self.assertFalse(maya.CAL_STORE.exists())


class Gguf(unittest.TestCase):
    def test_q4_is_chosen_by_hand_not_listed(self):
        """v1.1.34: unsloth's UD-Q4_K_XL is not a curated front pick (maya.DS4_BY_HAND); --ds4-quant gguf-q4 takes it as
        before, and a PC that has it set up takes it as the default inside unsloth's branch (a setup again, --yes included,
        keeps the model).  (The tree lists every file of every maker under its maker - PLAN item 1 - so gguf-q4 is under
        unsloth's branch, not on the front; REVIEW-RESULT's offered carries it past the catalog's MXFP8 hold-back, F1's C.)"""
        self.assertEqual(maya.DS4_BY_HAND, ("gguf-q4",))
        self.assertIn("gguf-q4", maya.DS4_QUANTS)
        rows = []

        def pick(title, intro, opts, default, yes, *x):
            rows.extend(opts)
            return default
        with patch.object(maya.S, "gpus", return_value=[{"arch": 86}]), patch.object(maya, "choose", pick), \
                patch.object(maya.S, "UI", None), patch.object(maya, "mem_gb", return_value=(186.0, 150.0)):
            self.assertNotEqual(maya.choose_ds4_quant(args(), {}), "gguf-q4")
            # (the tree's front: the Q8 pick and the flow's UD default - the tree's rec is the flow's own rule, the
            #  UD size this PC's VRAM + RAM hold, so the row is a tuple and the pick sits beside it)
            self.assertTrue(any(isinstance(r, tuple) and r[0].startswith("UD-Q8_K_XL") for r in rows), rows)
            self.assertTrue(any(isinstance(r, tuple) and r[0].startswith("UD-IQ2_XXS") for r in rows), rows)
            self.assertFalse(any("UD-Q4_K_XL" in str(r) for r in rows), rows)     # (gguf-q4: a branch file, not a front pick)
            self.assertEqual(maya.DS4_DEFAULT_QUANT, "gguf-q8")                  # (the default stays a listed one)
            rows.clear()
            self.assertEqual(maya.choose_ds4_quant(args(), {"installer": {"ds4_quant": "gguf-q4"}}), "gguf-q4")
            self.assertTrue(any(isinstance(r, tuple) and r[0].startswith("UD-Q4_K_XL") for r in rows), rows)   # (the setup before's file: the default inside unsloth's branch)
            rows.clear()
            self.assertEqual(maya.choose_ds4_quant(args(ds4_quant="gguf-q4"), {}), "gguf-q4")   # (by hand: no menu)
            self.assertEqual(rows, [])
        m = maya.ds4_gguf_model("gguf-q4")
        self.assertEqual((m["format"], m["folder"]), ("ds4-gguf", "UD-Q4_K_XL"))   # (it downloads and packs as before)

    def test_manifest_and_urls(self):
        rev = re.compile(r"/resolve/[0-9a-f]{40}/")
        for q, gb in (("gguf-q8", 508.4), ("gguf-q4", 500.7)):
            m = maya.ds4_gguf_model(q)
            self.assertEqual((m["format"], m["folder"]), ("ds4-gguf", maya.DS4_QUANTS[q]))
            self.assertEqual(len(m["files"]), 9)
            for n, size in m["files"].items():
                self.assertNotIn("/", n)
                self.assertTrue(n.endswith(".gguf"))
                self.assertGreater(size, 0)
                self.assertRegex(m["sha256"][n], r"^[0-9a-f]{64}$")
            self.assertAlmostEqual(m["download_gb"], gb, delta=0.5)
            u = maya.file_url(m, sorted(m["files"])[0])
            self.assertTrue(u.startswith("https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/"))
            self.assertRegex(u, rev)
            self.assertIn("/%s/" % maya.DS4_QUANTS[q], u)

    def test_ud_quants(self):
        """unsloth's smaller UD quants (its re-upload of 2026-10-28): each pinned to that revision with every shard's size
        and sha256; the VRAM + RAM that hold one are its files but the last shard (the Engram tables, read from the
        SSD); under the tree they are unsloth's branch's files (PLAN item 1: every file of every maker), shown under
        unsloth's names, and a setup again with one set up takes it as the default inside that branch."""
        want = {"gguf-iq1_s": (5, 233.0, 123), "gguf-iq1_m": (5, 250.4, 140), "gguf-iq2_xxs": (6, 300.5, 166),
                "gguf-q2_k_xl": (7, 334.8, 200), "gguf-iq3_xxs": (7, 394.7, 234), "gguf-iq3_s": (8, 423.6, 263),
                "gguf-q3_k_xl": (8, 485.1, 283)}
        self.assertEqual(sorted(maya.DS4_UD), sorted(want))
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        for q, (n, gb, mem) in want.items():
            m = maya.ds4_gguf_model(q)
            self.assertEqual((m["format"], m["folder"], len(m["files"])), ("ds4-gguf", maya.DS4_QUANTS[q], n))
            self.assertEqual(m["revision"], "8a6ec9cf118e785a362ea94ee123c61c70553be6")
            self.assertTrue(all(re.match(r"^[0-9a-f]{64}$", s) for s in m["sha256"].values()))
            self.assertAlmostEqual(m["download_gb"], gb, delta=0.1)
            e = man["quants"][maya.DS4_QUANTS[q]]
            self.assertEqual(e["bytes"], sum(v[0] for v in e["files"].values()))
            self.assertRegex(e["table"], r"-%05d-of-%05d\.gguf$" % (n, n))   # (the tables: the last shard)
            self.assertEqual(maya.ds4_memory_gb(q), mem)
            self.assertIn("/resolve/8a6ec9cf118e785a362ea94ee123c61c70553be6/%s/" % maya.DS4_QUANTS[q],
                          maya.file_url(m, sorted(m["files"])[0]))
            self.assertEqual(maya.Q.shown("deepseek", q), "DeepSeek V4.1 · " + maya.DS4_QUANTS[q])
        rows = []

        def pick(title, intro, opts, default, yes, *x):
            rows.extend(o[0] for o in opts)
            return default
        # (mem_gb is pinned like its sibling tests' (test_first_screen_and_more_entry): the front's first row is
        #  ds4_default_quant - the UD size THIS PC's VRAM + RAM hold - and left to the real machine the test failed
        #  on a 32 GB Mac, where 32 GB hold neither IQ2_XXS nor IQ1_S and the smallest (IQ1_S) is the default)
        with patch.object(maya.S, "gpus", return_value=[{"arch": 86}]), patch.object(maya, "choose", pick), \
                patch.object(maya.S, "UI", None), patch.object(maya, "warn", lambda *a: None), \
                patch.object(maya, "mem_gb", return_value=(186.0, 150.0)):
            maya.choose_ds4_quant(args(), {})
            # (the tree's front: the recommendation and the curated picks; the UD quants live under unsloth's branch -
            #  the old menu's inline listing is the tree's branches now, PLAN item 1)
            self.assertTrue(rows[0].startswith("UD-IQ2_XXS"), rows)   # (the recommendation: this PC's UD default, first and marked)
            self.assertTrue(any(r.startswith("UD-Q8_K_XL") for r in rows), rows)
            self.assertTrue(any(r.startswith("unsloth") for r in rows), rows)
            rows.clear()
            self.assertEqual(maya.choose_ds4_quant(args(), {"installer": {"ds4_quant": "gguf-iq1_s"}}), "gguf-iq1_s")
            self.assertTrue(any(r.startswith("UD-IQ1_S") for r in rows), rows)   # (the setup before's file: the default inside unsloth's branch)
            rows.clear()
            self.assertEqual(maya.choose_ds4_quant(args(ds4_quant="gguf-iq2_xxs"), {}), "gguf-iq2_xxs")
            self.assertEqual(rows, [])

    def test_iq1_m_listed(self):
        """UD-IQ1_M is in the tree under unsloth's branch with its size and fit (PLAN item 1: a branch shows every file
        smallest to largest, the size and the fit in a word), and taking it routes to the flow's tested path.  (The old
        menu's rich per-quant notes are now the curated front picks' - PLAN item 1; the numbers themselves are pinned by
        test_ud_quants' manifest.)"""
        rows, opened = [], []
        target = "UD-IQ1_M"
        def pick(title, intro, opts, default, yes, *x):
            rows.extend((o[0], o[1], o[2]) for o in opts)
            labels = [o[0] for o in opts]
            if not opened and any(l.startswith("unsloth") for l in labels):
                opened.append(True)                                   # (the front list: open unsloth's branch)
                return next(i for i, l in enumerate(labels) if l.startswith("unsloth"))
            return next((i for i, l in enumerate(labels) if l.startswith(target)), default)
        with patch.object(maya.S, "gpus", return_value=[{"arch": 86}]), patch.object(maya, "choose", pick), \
                patch.object(maya.S, "UI", None), patch.object(maya, "warn", lambda *a: None):
            self.assertEqual(maya.choose_ds4_quant(args(), {}), "gguf-iq1_m")
        i = next(j for j, r in enumerate(rows) if r[0].startswith(target))
        self.assertRegex(rows[i][1], r"[\d.]+ GB")                    # (the branch row carries the size)

    def test_iq3_s_listed(self):
        """UD-IQ3_S is in the tree under unsloth's branch with its size and fit, and taking it routes to the flow's
        tested path.  (The old menu's rich per-quant notes are now the curated front picks' - PLAN item 1; the numbers
        themselves are pinned by test_ud_quants' manifest.)"""
        rows, opened = [], []
        target = "UD-IQ3_S"
        def pick(title, intro, opts, default, yes, *x):
            rows.extend((o[0], o[1], o[2]) for o in opts)
            labels = [o[0] for o in opts]
            if not opened and any(l.startswith("unsloth") for l in labels):
                opened.append(True)
                return next(i for i, l in enumerate(labels) if l.startswith("unsloth"))
            return next((i for i, l in enumerate(labels) if l.startswith(target)), default)
        with patch.object(maya.S, "gpus", return_value=[{"arch": 86}]), patch.object(maya, "choose", pick), \
                patch.object(maya.S, "UI", None), patch.object(maya, "warn", lambda *a: None):
            self.assertEqual(maya.choose_ds4_quant(args(), {}), "gguf-iq3_s")
        i = next(j for j, r in enumerate(rows) if r[0].startswith(target))
        self.assertRegex(rows[i][1], r"[\d.]+ GB")
        self.assertEqual(maya.ds4_memory_gb("gguf-iq3_s"), 263)

    def test_default_big_and_small_pc(self):
        """PLAN-ds4-1017-unsloth step 1: the setup's default DeepSeek quant is unsloth's UD size this PC's VRAM + RAM
        hold (the same fit code as ds4_abl_recommended) - UD-IQ2_XXS (166 GB) on a big PC, where Maya-S (186 GB) was
        the default, and UD-IQ1_S (123 GB) on a small one, where Maya-XS (121 GB) was; too small for either, the
        smallest is still the default (it reads from the SSD, slowly)."""
        with patch.object(maya.S, "gpus", return_value=[]):
            with patch.object(maya, "mem_gb", return_value=(186.0, 150.0)):
                self.assertEqual(maya.ds4_default_quant(), "gguf-iq2_xxs")
            with patch.object(maya, "mem_gb", return_value=(128.0, 100.0)):
                self.assertEqual(maya.ds4_default_quant(), "gguf-iq1_s")
            with patch.object(maya, "mem_gb", return_value=(64.0, 50.0)):
                self.assertEqual(maya.ds4_default_quant(), "gguf-iq1_s")

    def test_first_screen_and_more_entry(self):
        """The tree's front list (D-068 / PLAN-all-quants-setup-141 item 1, the old first screen's place): the
        curated picks - the recommendation for this PC first and marked (the flow's own rule: the UD size this
        PC's VRAM + RAM hold, so -y never downloads a Maya quant) - and under them one row per quant maker with
        its number of files.  Neutral wording: a name, no steering, no warning."""
        screens = []

        def pick(title, intro, opts, default, yes, *x):
            screens.append([(o[0], o[1]) for o in opts])
            return default
        with patch.object(maya.S, "gpus", return_value=[{"arch": 86}]), patch.object(maya, "choose", pick), \
                patch.object(maya.S, "UI", None), patch.object(maya, "mem_gb", return_value=(186.0, 150.0)):
            maya.choose_ds4_quant(args(), {})
        front = [n for n, _ in screens[0]]
        self.assertTrue(front[0].startswith("UD-IQ2_XXS"), front)     # (the recommendation: this PC's UD default, first and marked)
        self.assertTrue(any(n.startswith("UD-Q8_K_XL") for n in front), front)
        self.assertTrue(any(n.startswith("unsloth") for n in front), front)   # (one row per quant maker)
        self.assertTrue(any(n.startswith("orcarouter") for n in front), front)
        self.assertTrue(any(n.startswith("LibertAIDAI") for n in front), front)
        self.assertFalse(any(n.startswith("DeepSeek V4.1 ·") for n in front), front)   # (the old flat menu is the tree's front now)

    def test_unattended_never_picks_a_maya_quant(self):
        """PLAN-ds4-1017-unsloth step 2: an unattended setup (-y) takes the menu's default and never asks - and the
        default is always an unsloth UD size, so -y never downloads a Maya quant (or any other "more published files"
        one) unless it is asked by name."""
        def pick(title, intro, opts, default, yes, *x):
            self.assertTrue(yes)                                      # (-y: choose is told not to ask)
            return default
        with patch.object(maya.S, "gpus", return_value=[{"arch": 86}]), patch.object(maya, "choose", pick), \
                patch.object(maya.S, "UI", None), patch.object(maya, "mem_gb", return_value=(186.0, 150.0)):
            got = maya.choose_ds4_quant(args(yes=True), {})
        self.assertEqual(got, "gguf-iq2_xxs")
        self.assertNotIn(got, maya.DS4_MAYA + maya.DS4_ABL + ("exl3", "exl3-3.5"))

    def test_free_space_per_disk(self):
        """A shard that is a link to another disk is counted against that disk, not the model folder's."""
        m = {"about": "x", "repo": "r", "folder": "f", "revision": "v", "download_gb": 30.0,
             "files": {"a.gguf": int(10e9), "b.gguf": int(20e9)}, "sha256": {"a.gguf": "0", "b.gguf": "0"}}
        root = Path(tempfile.mkdtemp())
        d, other = root / "m", root / "other"
        d.mkdir()
        other.mkdir()
        (d / "b.gguf").symlink_to(other / "b.gguf")
        shards = [d / "a.gguf", d / "b.gguf"]
        disks = {str(d): 1, str(other): 2}
        free = {1: 15e9, 2: 100e9}

        def usage(p):
            return SimpleNamespace(free=free[disks[str(maya.existing(Path(p)))]])
        with patch.object(maya, "disk_of", lambda p: disks[str(Path(p))]), \
                patch.object(maya.shutil, "disk_usage", usage), patch.object(maya, "say", lambda *a: None), \
                patch.object(maya, "hf_token", return_value="t"), patch.object(maya, "ask", return_value="n"), \
                patch.object(maya, "rotational", return_value=False):
            self.assertEqual(maya.linked_downloads(m, d, shards), {str(other): (100.0, 20.0)})
            # 30 GB do not fit the folder's 15 GB free, but only 10 GB land there (20 GB go to the other disk's 100)
            self.assertFalse(maya.offer_download(args(download_model=False), "x", d, shards, m))
            free[2] = 21e9
            with self.assertRaises(SystemExit):            # (20 + 3 GB wanted on the other disk, 21 free)
                maya.offer_download(args(download_model=False), "x", d, shards, m)
            free.update({1: 11e9, 2: 100e9})
            with self.assertRaises(SystemExit):            # (10 + 3 GB wanted in the folder, 11 free)
                maya.offer_download(args(download_model=False), "x", d, shards, m)

    def _tables(self):
        """Small stand-ins for the table files, and the manifest that names them."""
        models = Path(tempfile.mkdtemp()) / "models"
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        pair = man["abliterated"]["engram"]["from"]["Maya-XS"]

        def mk(path, data):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return [len(data), hashlib.sha256(data).hexdigest()]
        return models, man, pair, man["quants"]["UD-IQ3_S"]["table"], mk

    def test_shared_tables_unsloth_after_maya(self):
        """UD-IQ3_S set up where the Q6_K pair is whole (size and sha256): its table shard is left out and the pair is
        read, linked (one copy); a damaged pair, or another UD quant, shares nothing."""
        models, man, pair, table, mk = self._tables()
        src = models / "DeepSeek-V4.1-Flash-1017-Maya-GGUF" / "Maya-XS"
        for n in pair:
            man["maya"]["quants"]["Maya-XS"]["tables"][n] = mk(src / Path(n).name, Path(n).name.encode() * 3)
        d = models / "DeepSeek-V4.1-Flash-1017-GGUF" / "UD-IQ3_S"
        d.mkdir(parents=True)
        real = maya.read_json
        full = maya.ds4_gguf_model("gguf-iq3_s")
        said = []
        with patch.object(maya, "read_json", lambda p: man if Path(p) == maya.DS4_GGUF_MANIFEST else real(p)), \
                patch.object(maya, "say", lambda *a: said.append(" ".join(map(str, a)))), \
                patch.object(maya, "ok", lambda *a: None):
            plan = maya.ds4_shared_tables("gguf-iq3_s", d, models, full)
            self.assertEqual(sum("are the same bytes" in x for x in said), 1)         # (told once, before the sha256 reads)
            self.assertEqual(plan["without"], [Path(table).name])
            self.assertNotIn(Path(table).name, plan["model"]["files"])
            self.assertEqual(len(plan["model"]["files"]), len(full["files"]) - 1)
            self.assertAlmostEqual(plan["model"]["download_gb"], full["download_gb"] - 161.28, delta=0.05)
            e = maya.ds4_share_step(plan)
            self.assertEqual(e, d.parent / "Engram-Q6_K")
            for n in pair:
                self.assertEqual((e / Path(n).name).stat().st_ino, (src / Path(n).name).stat().st_ino)
            self.assertIsNone(maya.ds4_shared_tables("gguf-iq3_xxs", d, models, maya.ds4_gguf_model("gguf-iq3_xxs")))
            (src / Path(pair[0]).name).write_bytes(b"damaged")                    # (the pair no longer matches)
            for x in e.iterdir():
                x.unlink()
            self.assertIsNone(maya.ds4_shared_tables("gguf-iq3_s", d, models, full))

    def test_shared_tables_maya_after_unsloth(self):
        """Maya-S set up where UD-IQ3_S's table shard is whole (size and sha256): its pair of shards is left out and
        unsloth's shard is read; its own pair there already, or unsloth's shard damaged: nothing to share."""
        models, man, _, table, mk = self._tables()
        pair = man["abliterated"]["engram"]["from"]["Maya-S"]
        ud = models / "DeepSeek-V4.1-Flash-1017-GGUF" / "UD-IQ3_S" / Path(table).name
        man["quants"]["UD-IQ3_S"]["files"][table] = mk(ud, b"unsloth table")
        d = models / "DeepSeek-V4.1-Flash-1017-Maya-GGUF" / "Maya-S"
        d.mkdir(parents=True)
        real = maya.read_json
        full = maya.ds4_gguf_model("maya-s")
        with patch.object(maya, "read_json", lambda p: man if Path(p) == maya.DS4_GGUF_MANIFEST else real(p)), \
                patch.object(maya, "say", lambda *a: None), patch.object(maya, "ok", lambda *a: None):
            plan = maya.ds4_shared_tables("maya-s", d, models, full)
            self.assertEqual(plan["without"], [Path(n).name for n in pair])
            self.assertEqual(len(plan["model"]["files"]), len(full["files"]) - 2)
            self.assertEqual(list(plan["src"]), [ud.name])
            e = maya.ds4_share_step(plan)
            self.assertEqual(e, d.parent / "Engram-UD-Q6_K")
            self.assertEqual([x.name for x in e.glob("*.gguf")], [ud.name])
            self.assertEqual((e / ud.name).stat().st_ino, ud.stat().st_ino)
            ud.write_bytes(b"x")
            self.assertIsNone(maya.ds4_shared_tables("maya-s", d, models, full))     # (unsloth's shard damaged)
            ud.write_bytes(b"unsloth table")
            for n in pair:                                                              # (Saguaro's own pair is there)
                man["maya"]["quants"]["Maya-S"]["files"][n] = mk(d / Path(n).name, b"mine" + n.encode())
            self.assertIsNone(maya.ds4_shared_tables("maya-s", d, models, maya.ds4_gguf_model("maya-s")))

    def test_shared_tables_maya_s_after_maya_xs(self):
        """#776: Maya-S set up where Maya-XS's Q6_K pair is whole (or in Engram-Q6_K) does not download its own pair: it is
        left out and the XS pair is read, linked; a damaged XS pair shares nothing."""
        models, man, xs, _, mk = self._tables()
        spair = man["abliterated"]["engram"]["from"]["Maya-S"]
        src = models / "DeepSeek-V4.1-Flash-1017-Maya-GGUF" / "Maya-XS"
        for n in xs:
            man["maya"]["quants"]["Maya-XS"]["tables"][n] = mk(src / Path(n).name, Path(n).name.encode() * 3)
        d = models / "DeepSeek-V4.1-Flash-1017-Maya-GGUF" / "Maya-S"
        d.mkdir(parents=True)
        real = maya.read_json
        full = maya.ds4_gguf_model("maya-s")
        with patch.object(maya, "read_json", lambda p: man if Path(p) == maya.DS4_GGUF_MANIFEST else real(p)), \
                patch.object(maya, "say", lambda *a: None), patch.object(maya, "ok", lambda *a: None):
            plan = maya.ds4_shared_tables("maya-s", d, models, full)
            self.assertEqual(plan["without"], [Path(n).name for n in spair])
            self.assertEqual(len(plan["model"]["files"]), len(full["files"]) - 2)
            e = maya.ds4_share_step(plan)
            self.assertEqual(e, d.parent / "Engram-Q6_K")
            for n in xs:
                self.assertEqual((e / Path(n).name).stat().st_ino, (src / Path(n).name).stat().st_ino)
            shutil.rmtree(src.parent / "Maya-XS")             # (only the shared copy is left: still found)
            self.assertIsNotNone(maya.ds4_shared_tables("maya-s", d, models, full))
            (e / Path(xs[0]).name).write_bytes(b"damaged")
            self.assertIsNone(maya.ds4_shared_tables("maya-s", d, models, full))

    def test_every_quant_takes_maya_tables(self):
        """Every unsloth GGUF names its table-only shard (left out: the Q6_K tables are read), Maya-XS's tables are the
        pair beside its model shards, and its model shards are all the quant downloads itself."""
        for k in ("gguf-q8", "gguf-q4") + maya.DS4_UD:
            t = maya.ds4_own_table(k)
            self.assertTrue(t and t.endswith(".gguf"), k)
            self.assertIn(t, maya.ds4_gguf_model(k)["files"])
            self.assertEqual(maya.ds4_trim_files(maya.ds4_gguf_model(k), [t])["files"].keys() & {t}, set())
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        names = man["abliterated"]["engram"]["from"]["Maya-XS"]
        self.assertTrue(set(names) <= set(maya.ds4_tier_files(man["maya"], "Maya-XS")))
        self.assertFalse(any(Path(n).name in maya.ds4_gguf_model("maya-xs")["files"] for n in names))

    def test_share_file_fallbacks(self):
        """The one copy: a hard link, else a symbolic link, else a copy (with room for it); a file there already stays."""
        root = Path(tempfile.mkdtemp())
        src = root / "s" / "t.gguf"
        src.parent.mkdir()
        src.write_bytes(b"0123456789")
        with patch.object(maya, "fail", side_effect=SystemExit):
            self.assertEqual(maya.share_file(src, root / "a" / "t.gguf"), "hard link")
            self.assertEqual(maya.share_file(src, root / "a" / "t.gguf"), "there")
            with patch.object(maya.os, "link", side_effect=OSError):
                self.assertEqual(maya.share_file(src, root / "b" / "t.gguf"), "symbolic link")
                with patch.object(maya.os, "symlink", side_effect=OSError):
                    self.assertEqual(maya.share_file(src, root / "c" / "t.gguf"), "copy")
                    self.assertEqual((root / "c" / "t.gguf").read_bytes(), b"0123456789")
                    with patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=1e9)), \
                            self.assertRaises(SystemExit):
                        maya.share_file(src, root / "d" / "t.gguf")

    def test_q8_q4_on_the_current_revision_unchanged(self):
        """UD-Q8_K_XL and UD-Q4_K_XL are pinned to the same revision as the other UD quants (8a6ec9cf); every file's
        name, size and sha256 is the one pinned before at c991b28e (checked against the Hub), and a folder that holds
        them whole is valid under either revision - an install made earlier downloads nothing again."""
        want = {"gguf-q8": "530007912f9637438fff4e34791c9a792ae2436b5a16913f5837e6e63e356573",
                "gguf-q4": "f339e525a29bd127db40eddb2d215a7d7d1ce10fdc8793eb90c20d4821b8f299"}
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        for q, digest in want.items():
            m = maya.ds4_gguf_model(q)
            self.assertEqual(m["revision"], "8a6ec9cf118e785a362ea94ee123c61c70553be6")
            files = man["quants"][maya.DS4_QUANTS[q]]["files"]
            self.assertEqual(hashlib.sha256("\n".join("%s %d %s" % (k, v[0], v[1]) for k, v in sorted(files.items()))
                                            .encode()).hexdigest(), digest)
            tmp = Path(tempfile.mkdtemp())
            d = tmp / maya.DS4_QUANTS[q]
            d.mkdir()
            small = json.loads(json.dumps(man))
            for i, k in enumerate(sorted(small["quants"][maya.DS4_QUANTS[q]]["files"])):
                small["quants"][maya.DS4_QUANTS[q]]["files"][k][0] = i + 1
            for rev in ("c991b28e7c109eed10a55075ddb46f830b5b3059", "8a6ec9cf118e785a362ea94ee123c61c70553be6"):
                small["revision"] = rev                       # (the folder was filled under the old revision)
                p = tmp / "download_gguf.json"
                p.write_text(json.dumps(small), encoding="utf-8")
                with patch.object(maya, "DS4_GGUF_MANIFEST", p):
                    mm = maya.ds4_gguf_model(q)
                    self.assertEqual(mm["revision"], rev)
                    for i, n in enumerate(sorted(mm["files"])):
                        (d / n).write_bytes(b"x" * (i + 1))
                    self.assertEqual([n for n in mm["files"] if maya.file_incomplete(mm, d / n)], [])
                    self.assertIsNone(maya.ds4_earlier(mm, d))

    def test_earlier_layout_pinned(self):
        """unsloth's layout before its 2026-10-19 re-shard: 10 shards at dc788bdb, each with its size and sha256."""
        for q, gb in (("gguf-q8", 508.4), ("gguf-q4", 500.7)):
            m = maya.ds4_gguf_model(q)
            (e,) = m["earlier"]
            self.assertEqual(e["revision"], "dc788bdb683b0af7a6e5315a7d98e9d082faf5e5")
            self.assertEqual(sorted(e["files"]), ["DeepSeek-V4.1-Flash-1017-%s-%05d-of-00010.gguf" %
                                                  (maya.DS4_QUANTS[q], i) for i in range(1, 11)])
            self.assertTrue(all(re.match(r"^[0-9a-f]{64}$", s) for s in e["sha256"].values()))
            self.assertAlmostEqual(e["download_gb"], gb, delta=0.5)
            self.assertEqual((e["folder"], e["engram"]), (maya.DS4_QUANTS[q], []))

    def test_earlier_layout_used_when_whole(self):
        """A folder that holds unsloth's earlier layout whole is used as it is (nothing downloaded again); not whole,
        or the current layout whole: the current one."""
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        q8 = man["quants"]["UD-Q8_K_XL"]
        for files in [q8["files"]] + [e["files"] for e in q8["earlier"]]:
            for i, k in enumerate(sorted(files)):
                files[k][0] = i + 1
        tmp = Path(tempfile.mkdtemp())
        p = tmp / "download_gguf.json"
        p.write_text(json.dumps(man), encoding="utf-8")
        d = tmp / "UD-Q8_K_XL"
        d.mkdir()
        with patch.object(maya, "DS4_GGUF_MANIFEST", p):
            m = maya.ds4_gguf_model("gguf-q8")
            self.assertIsNone(maya.ds4_earlier(m, d))  # (nothing there: the current layout is downloaded)
            old = sorted(m["earlier"][0]["files"])
            for i, n in enumerate(old):
                (d / n).write_bytes(b"x" * (i + 1))
            e = maya.ds4_earlier(m, d)
            self.assertEqual((sorted(e["files"]), e["revision"], e["engram"], e["layout"]),
                             (old, "dc788bdb683b0af7a6e5315a7d98e9d082faf5e5", None, "earlier"))
            (d / old[-1]).write_bytes(b"x")            # (one cut short)
            self.assertIsNone(maya.ds4_earlier(m, d))
            (d / old[-1]).write_bytes(b"x" * len(old))
            for i, n in enumerate(sorted(m["files"])):   # (the current layout too, whole: that one)
                (d / n).write_bytes(b"x" * (i + 1))
            self.assertIsNone(maya.ds4_earlier(m, d))
            warned = []
            with patch.object(maya, "warn", warned.append):
                maya.ds4_unused(m, d)
            self.assertIn("10 files of an earlier layout of the model, not used", warned[0])

    def _small_manifest(self):
        """The real manifest with every Maya file's size shrunk to a few bytes (sizes differ per file), patched in."""
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        n = 0
        for q in man["maya"]["quants"].values():
            for files in ([q.get("files") or {}, q.get("tables") or {}] + [e["files"] for e in q.get("earlier") or []]
                          + [s for e in q.get("earlier") or [] for s in e.get("engram") or []]):
                for k in sorted(files):
                    n += 1
                    files[k][0] = n
        tmp = Path(tempfile.mkdtemp())
        p = tmp / "download_gguf.json"
        p.write_text(json.dumps(man), encoding="utf-8")
        d = tmp / "Maya-XS"
        d.mkdir()
        return p, d

    def _fill(self, d, files):
        for n, v in files.items():
            (d / n).write_bytes(b"x" * v)

    def test_maya_xs_v1_is_upgraded_to_v2(self):
        """Maya-XS v1 whole: not used as it is - v2's 3 model shards are the download, the table shards 4-5 are kept
        (not re-downloaded), and the old model shards 1-3 of 00005 go only once v2 is whole."""
        p, d = self._small_manifest()
        with patch.object(maya, "DS4_GGUF_MANIFEST", p):
            m = maya.ds4_gguf_model("maya-xs")
            (e,) = m["earlier"]
            self.assertTrue(e["upgrade"])
            self.assertEqual(len(m["files"]), 3)
            self.assertTrue(all("-v2-" in n and n.endswith("-of-00003.gguf") for n in m["files"]))
            self.assertEqual(sorted(m["tables"]), sorted(n for n in e["files"] if n.endswith(("4-of-00005.gguf", "5-of-00005.gguf"))))
            self._fill(d, e["files"])                          # the old layout, whole
            self.assertIsNone(maya.ds4_earlier(m, d))          # (not "used as it is")
            self.assertIs(maya.ds4_upgrade_from(m, d)["revision"] == e["revision"] and True, True)
            # the user is asked first: --yes keeps the current version (no large download nobody asked for)
            with patch.object(maya, "say", lambda *a: None):
                self.assertFalse(maya.ds4_upgrade_wanted(SimpleNamespace(yes=True), m, d))
            with patch.object(maya, "choose", lambda *a, **k: 0):
                self.assertTrue(maya.ds4_upgrade_wanted(SimpleNamespace(yes=False), m, d))
            said = []
            with patch.object(maya, "say", said.append):
                maya.ds4_upgrade_note(m, d)
            self.assertEqual(len(said), 1)
            self.assertIn("Updating Maya-XS", said[0])
            self.assertIn("3 model files", said[0])
            # the v2 shards are not there yet: nothing is deleted
            self.assertEqual(maya.ds4_upgrade_drop(e, m, d), [])
            self.assertTrue(all((d / n).exists() for n in e["files"]))
            self._fill(d, m["files"])                          # v2 whole
            with patch.object(maya, "ok", lambda *a: None):
                gone = maya.ds4_upgrade_drop(e, m, d)
            self.assertEqual(sorted(gone), sorted(n for n in e["files"] if n not in m["tables"]))
            self.assertEqual(len(gone), 3)
            self.assertTrue(all((d / n).exists() for n in m["tables"] + list(m["files"])))
            self.assertFalse(any((d / n).exists() for n in gone))
            self.assertIsNone(maya.ds4_upgrade_from(m, d))     # (v2 whole: nothing to upgrade)
            self.assertIsNone(maya.ds4_earlier(m, d))

    def test_table_dupes_share_one_copy(self):
        """#777: Maya-XS v1's table shards left in its folder beside the shared Engram-Q6_K copy the v2 pack reads: a
        hard link replaces the old copy when both were checked; an unchecked or different one is left alone."""
        import json, os, tempfile
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            d, e, pack = root / "Maya-XS", root / "Engram-Q6_K", root / "Maya-XS" / "maya-ds4"
            for x in (d, e, pack):
                x.mkdir(parents=True, exist_ok=True)
            names = ["T-00004-of-00005.gguf", "T-00005-of-00005.gguf"]
            for n in names:
                (d / n).write_bytes(b"x" * 64)
                (e / n).write_bytes(b"x" * 64)
            (pack / "tensors.txt").write_text("file 0 V2-00001-of-00003.gguf\n" + "".join(
                f"file {i + 1} ../Engram-Q6_K/{n}\n" for i, n in enumerate(names)), encoding="utf-8")

            def book(where, which):
                (where / maya.VERIFIED).write_text(json.dumps(
                    {n: maya.verified_stamp((where / n).stat()) for n in which}), encoding="utf-8")

            book(e, names)
            book(d, names[:1])                                  # (the second old copy never checked: kept)
            with patch.object(maya, "ok", lambda *a: None), patch.object(maya, "warn", lambda *a: None):
                got = maya.ds4_table_dupes(pack, d)
            self.assertEqual(got, names[:1])
            self.assertTrue(os.path.samefile(d / names[0], e / names[0]))
            self.assertFalse(os.path.samefile(d / names[1], e / names[1]))
            self.assertTrue((e / names[0]).is_file() and (d / names[0]).is_file())
            with patch.object(maya, "ok", lambda *a: None):
                self.assertEqual(maya.ds4_table_dupes(pack, d), [])   # (already one copy: nothing to do)

    def test_maya_xs_interrupted_upgrade_keeps_the_old_shards(self):
        """A v2 download cut short (one shard partial) leaves the old Maya-XS whole and in use; the upgrade resumes."""
        p, d = self._small_manifest()
        with patch.object(maya, "DS4_GGUF_MANIFEST", p):
            m = maya.ds4_gguf_model("maya-xs")
            (e,) = m["earlier"]
            self._fill(d, e["files"])
            names = sorted(m["files"])
            self._fill(d, {n: m["files"][n] for n in names[:2]})
            (d / names[2]).write_bytes(b"x")                   # cut short
            self.assertEqual(maya.ds4_upgrade_drop(e, m, d), [])
            self.assertTrue(all((d / n).exists() for n in e["files"]))
            self.assertIsNotNone(maya.ds4_upgrade_from(m, d))  # (still the old layout: the upgrade goes on)

    def test_other_earlier_layouts_unchanged(self):
        """Layouts without "upgrade" (Maya-S's v1.1.16, unsloth's re-shard) keep ds4_earlier's behaviour: used as they
        are, never an upgrade."""
        p, d = self._small_manifest()
        with patch.object(maya, "DS4_GGUF_MANIFEST", p):
            man = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual([e.get("upgrade") for q, v in man["maya"]["quants"].items() for e in v.get("earlier") or []],
                             [None, True])
            m = maya.ds4_gguf_model("maya-s")
            (e,) = m["earlier"]
            self.assertFalse(e["upgrade"])
            ds = d.parent / "Maya-S"
            ds.mkdir()
            self._fill(ds, e["files"])
            for s in e["engram"][:1]:
                eg = d.parent / "Engram"
                eg.mkdir()
                self._fill(eg, s["files"])
            got = maya.ds4_earlier(m, ds)
            self.assertEqual((sorted(got["files"]), got["layout"]), (sorted(e["files"]), "earlier"))
            self.assertIsNone(maya.ds4_upgrade_from(m, ds))
            for quant in ("gguf-q8", "gguf-q4"):
                um = maya.ds4_gguf_model(quant)
                self.assertFalse(any(x["upgrade"] for x in um["earlier"]))

    def test_gguf_config_with_the_vision_tower(self):
        pc = {"gpus": [{"index": 0}]}
        d = Path(tempfile.mkdtemp())
        (d / "maya-ds4").mkdir()
        (d / "maya-ds4" / "ds4.txt").write_text("hidden_size 4096\nvision.num_hidden_layers 32\nimage_token_id 1\n")
        quiet = [patch.object(maya, "ROOT", d), patch.object(maya, "say", lambda *a: None),
                 patch.object(maya, "ok", lambda *a: None), patch.object(maya, "step", lambda *a: None)]
        for q in quiet:
            q.start()
        try:
            for a, vision, off in ((args(), None, False), (args(), False, True), (args(no_vision=True), True, True)):
                p = maya.write_config_ds4(a, pc, {}, d / "maya-ds4", 65536, Path("/models"), d, "gguf-q8", vision)
                self.assertEqual("--vision" in json.loads(p.read_text())["args"], off, (a, vision))
        finally:
            for q in quiet:
                q.stop()

    def test_choice_and_folder(self):
        with patch.object(maya, "say", lambda *a: None), patch.object(maya.S, "UI", None), \
                patch.object(maya.S, "gpus", return_value=[{"arch": 86}]), \
                patch.object(maya, "mem_gb", return_value=(186.0, 150.0)):   # (EXL3 offered: an RTX 30; a big PC)
            self.assertEqual(maya.choose_ds4_quant(args(ds4_quant="gguf-q4"), {}), "gguf-q4")
            self.assertEqual(maya.choose_ds4_quant(args(ds4_quant=None), {"installer": {"ds4_quant": "exl3"}}), "exl3")
            self.assertEqual(maya.choose_ds4_quant(args(ds4_quant=None), {}), "gguf-iq2_xxs")   # (the default: a UD size)
        self.assertEqual(maya.ds4_dir(args(), Path("/models"), {}, "gguf-q8"),
                         Path("/models") / "DeepSeek-V4.1-Flash-1017-GGUF" / "UD-Q8_K_XL")
        self.assertEqual(maya.ds4_dir(args(), Path("/models"), {}, "exl3"), Path("/models") / maya.DS4)


class Abliterated(unittest.TestCase):
    """orcarouter's abliterated model as GGUFs (--ds4-quant abliterated-128g / abliterated-256g, abliterated: the one this
    PC holds): both versions pinned in download_gguf.json at one revision, each in
    <models>/DeepSeek-V4.1-Flash-1017-abliterated-GGUF/<version>, served under a name of its own; each one's shard 2 (the
    n-gram table alone) listed but never fetched - the Q6_K tables are read instead; the repo is gated, so the
    download sends the user's Hugging Face token (never on a command line)."""
    REPO = "orcarouter/DeepSeek-V4.1-Flash-1017-abliterated-GGUF"

    def test_manifest_and_urls(self):
        rev = maya.read_json(maya.DS4_GGUF_MANIFEST)["abliterated"]["revision"]
        self.assertTrue(rev.startswith("349470a09c1f"))
        for q, n, gb in (("abliterated-128g", 5, 113.98), ("abliterated-256g", 7, 235.78)):
            m = maya.ds4_gguf_model(q)
            v = maya.DS4_QUANTS[q]
            name = "DeepSeek-V4.1-Flash-1017-abliterated-%s-%%05d-of-%05d.gguf" % (v, n)
            self.assertEqual((m["format"], m["folder"], m["repo"], m["revision"], m.get("gated")),
                             ("ds4-gguf", v, self.REPO, rev, True))
            self.assertEqual(m["table"], name % 2)                     # (listed, left out)
            self.assertEqual(sorted(m["files"]), [name % i for i in range(1, n + 1) if i != 2])
            for f in m["files"]:
                self.assertRegex(m["sha256"][f], r"^[0-9a-f]{64}$")
            self.assertAlmostEqual(m["download_gb"], gb, delta=0.01)
            self.assertEqual(maya.file_url(m, name % 1), f"https://huggingface.co/{self.REPO}/resolve/{rev}/{v}/" + name % 1)
        man = maya.read_json(maya.DS4_GGUF_MANIFEST)["abliterated"]
        for v in ("Mix-128G", "Mix-256G"):   # (the table shard keeps its size and sha256 in the manifest)
            q = man["quants"][v]
            self.assertEqual(q["files"][q["table"]][0], 110595290592)
        self.assertNotIn("gated", maya.ds4_gguf_model("gguf-q8"))

    def test_choice_folder_and_name(self):
        rows = []
        def pick(title, intro, opts, default, yes, *x):
            rows.extend(o[0] for o in opts)
            return default
        with patch.object(maya, "say", lambda *a: None), patch.object(maya.S, "UI", None), \
                patch.object(maya.S, "gpus", return_value=[{"arch": 86, "vram_gb": 24}]), \
                patch.object(maya, "choose", pick), patch.object(maya, "warn", lambda *a: None):
            for ram, want in ((128, "abliterated-128g"), (256, "abliterated-256g")):   # (VRAM + RAM: the one that fits)
                with patch.object(maya, "mem_gb", return_value=(ram, ram)):
                    self.assertEqual(maya.choose_ds4_quant(args(ds4_quant="abliterated"), {}), want)
            with patch.object(maya, "mem_gb", return_value=(128, 128)):
                self.assertEqual(maya.choose_ds4_quant(args(ds4_quant=None), {}), "gguf-iq1_s")   # (the recommendation: this PC's UD default)
            # (the tree lists the abliterated quants under orcarouter's branch; a setup again with one set up
            #  takes it as the default inside that branch - PLAN item 1)
            self.assertEqual(maya.choose_ds4_quant(args(ds4_quant=None), {"installer": {"ds4_quant": "abliterated-256g"}}),
                             "abliterated-256g")
            self.assertTrue(any(isinstance(r, str) and r.startswith("orcarouter") for r in rows), rows)
        self.assertEqual(maya.ds4_dir(args(), Path("/models"), {}, "abliterated-256g"),
                         Path("/models") / "DeepSeek-V4.1-Flash-1017-abliterated-GGUF" / "Mix-256G")
        root = Path(tempfile.mkdtemp())
        with patch.object(maya, "ROOT", root), patch.object(maya, "say", lambda *a: None), \
                patch.object(maya, "ok", lambda *a: None), patch.object(maya, "step", lambda *a: None):
            for q, name in (("abliterated-128g", "deepseek-v4.1-flash-abliterated"), ("gguf-q8", maya.DS4_MODEL_NAME)):
                p = maya.write_config_ds4(args(), {"gpus": [{"index": 0}]}, {}, Path("/m/A/maya-ds4"), 65536,
                                          Path("/models"), Path("/m/A"), q)
                c = json.loads(p.read_text())
                self.assertEqual((c["model_name"], c["installer"]["ds4_quant"]), (name, q))

    def test_engram_linked_from_a_maya_quant(self):
        """The Q6_K tables for an orcarouter version: hard-linked from a quant beside it (no second copy), the
        sha256 its own folder checked once taken over; else downloaded."""
        models = Path(tempfile.mkdtemp())
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        pair = man["abliterated"]["engram"]["from"]["Maya-XS"]
        src = models / "DeepSeek-V4.1-Flash-1017-Maya-GGUF" / "Maya-XS"
        src.mkdir(parents=True)
        small = {}
        for n in pair:   # (small files standing in for the 80 GB shards: the manifest's sizes patched to theirs)
            f = src / Path(n).name
            f.write_bytes(Path(n).name.encode() * 3)
            small[n] = [f.stat().st_size, hashlib.sha256(f.read_bytes()).hexdigest()]
        man["maya"]["quants"]["Maya-XS"]["tables"].update(small)
        d = models / "DeepSeek-V4.1-Flash-1017-abliterated-GGUF" / "Mix-128G"
        d.mkdir(parents=True)
        real = maya.read_json
        with patch.object(maya, "read_json", lambda p: man if Path(p) == maya.DS4_GGUF_MANIFEST else real(p)), \
                patch.object(maya, "say", lambda *a: None), patch.object(maya, "ok", lambda *a: None), \
                patch.object(maya, "offer_download") as dl:
            e = maya.ds4_abl_engram_step(args(), d, models)
        dl.assert_not_called()
        self.assertEqual(e, d.parent / "Engram-Q6_K")
        for n in pair:
            self.assertEqual((e / Path(n).name).stat().st_ino, (src / Path(n).name).stat().st_ino)   # (one file)
        with patch.object(maya, "read_json", lambda p: man if Path(p) == maya.DS4_GGUF_MANIFEST else real(p)):
            self.assertTrue(maya.ds4_abl_engram_there(d, models))
            self.assertFalse(maya.ds4_abl_engram_there(Path(tempfile.mkdtemp()) / "A" / "Mix-128G", Path(tempfile.mkdtemp())))

    def test_free_space_counts_the_tables_when_needed(self):
        """The model step's free-space check adds the n-gram tables the setup downloads after it (also_gb) - only when
        no copy is there to use."""
        m = dict(maya.ds4_gguf_model("abliterated-128g"))
        d = Path(tempfile.mkdtemp()) / "Mix-128G"
        shards = [d / n for n in m["files"]]
        free = (m["download_gb"] + 10) * 1e9
        with patch.object(maya, "say", lambda *a: None), patch.object(maya, "hf_token", return_value="t"), \
                patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=free)), \
                patch.object(maya, "ask", return_value="n"):
            self.assertFalse(maya.offer_download(args(download_model=False), "x", d, shards, m))   # (room: asked, no)
            with self.assertRaises(SystemExit):
                maya.offer_download(args(download_model=False), "x", d, shards,
                                    dict(m, also_gb=maya.ds4_abl_engram_gb(), also_what="the tables"))
        self.assertAlmostEqual(maya.ds4_abl_engram_gb(), 161.28, delta=0.01)

    def test_token(self):
        home = Path(tempfile.mkdtemp())
        clean = {k: "" for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
        with patch.dict(maya.os.environ, dict(clean, HF_HOME=str(home))):
            self.assertIsNone(maya.hf_token())
            (home / "token").write_text("hf_saved\n")
            self.assertEqual(maya.hf_token(), "hf_saved")
            with patch.dict(maya.os.environ, {"HF_TOKEN": "hf_env"}):
                self.assertEqual(maya.hf_token(), "hf_env")

    def test_download_sends_the_token(self):
        """curl gets the token as a header read from a file (-H @file) only the user can read, removed after."""
        src, dst = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        (src / "m-00001.gguf").write_bytes(b"x" * 1000)
        m = {"files": {"m-00001.gguf": 1000}, "download_gb": 1e-6, "gated": True}
        s = dst / "m-00001.gguf"
        seen = []
        real = maya.subprocess.Popen
        def popen(cmd, *x, **k):
            h = cmd[cmd.index("-H") + 1]
            self.assertTrue(h.startswith("@"))
            f = Path(h[1:])
            seen.append((f, f.read_text(), f.stat().st_mode & 0o777))
            self.assertNotIn("hf_secret", " ".join(cmd))
            return real(cmd, *x, **k)
        with patch.object(maya, "hf_token", return_value="hf_secret"), patch.object(maya, "hf_name", lambda mm, x: x.name), \
                patch.object(maya.subprocess, "Popen", popen):
            maya.fetch_files(m, [s], [s], {s: (src / s.name).as_uri()})
        self.assertEqual(s.read_bytes(), b"x" * 1000)
        ((f, text, mode),) = seen
        self.assertEqual(text, "Authorization: Bearer hf_secret\n")
        if not maya.WIN:
            self.assertEqual(mode, 0o600)
        self.assertFalse(f.exists() or f.parent.exists())

    def test_no_token_stops_before_downloading(self):
        m = dict(maya.ds4_gguf_model("abliterated-256g"))
        d = Path(tempfile.mkdtemp()) / "Mix-256G"
        shards = [d / n for n in m["files"]]
        said = []
        with patch.object(maya, "hf_token", return_value=None), patch.object(maya, "say", said.append), \
                patch.object(maya, "fetch_files") as fetch, patch.object(maya.shutil, "disk_usage",
                                                                         return_value=SimpleNamespace(free=10 ** 13)), \
                self.assertRaises(SystemExit):
            maya.offer_download(args(download_model=True), "abliterated-256g", d, shards, m)
        fetch.assert_not_called()
        self.assertTrue(any("gated" in str(x) for x in said))
        self.assertTrue(any("Authorization: Bearer $HF_TOKEN" in str(x) or "%HF_TOKEN%" in str(x) for x in said))


class Vision(unittest.TestCase):
    """A GGUF's vision tower (step 7): DeepSeek's shard 1 and config.json pinned in download_gguf.json, the picture
    markers' 30 KB of shard 2 pinned row by row, and the step's paths - skipped, already there, made, failed."""

    def test_manifest(self):
        m = maya.ds4_vision_model()
        self.assertEqual(m["repo"], "deepseek-ai/DeepSeek-V4.1-Flash-1017")
        self.assertEqual(m["files"], {"model-00001-of-00048.safetensors": 970533624, "config.json": 3311})
        self.assertEqual(m["sha256"]["model-00001-of-00048.safetensors"],
                         "13bd121075f0b68cb7e8e8021a1011d42a81a83f557a2602fd9c07d52fddb0ec")
        for n in m["files"]:
            self.assertRegex(m["sha256"][n], r"^[0-9a-f]{64}$")
            u = maya.file_url(m, n)
            self.assertTrue(u.startswith("https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/"
                                         "1bae0e1088993b9b82de08f59de5be5a34e42170/"), u)
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text())
        self.assertEqual(man["vision"]["revision"], man["drafter"]["revision"])   # (one checkpoint)
        mk = man["vision"]["marks"]
        rows = mk["rows"]
        self.assertEqual(sorted(rows), ["image_end", "image_newline", "image_start"])
        spans = sorted((o, o + nb) for o, nb, _ in rows.values())
        self.assertTrue(all(nb == 5120 * 2 for _, nb, _ in rows.values()))
        self.assertEqual([a for a, _ in spans[1:]], [b for _, b in spans[:-1]])   # (back to back: one range)
        self.assertEqual(spans[-1][1], mk["bytes"])                               # (the file's last 30 KB)
        self.assertLess(spans[-1][1] - spans[0][0], 1 << 20)

    def setUp(self):
        self.models = Path(tempfile.mkdtemp())
        self.d = self.models / "DeepSeek-V4.1-Flash-1017-GGUF" / "UD-Q8_K_XL"
        self.d.mkdir(parents=True)
        self.v = maya.ds4_vision_dir(self.d)
        self.quiet = [patch.object(maya, "say", lambda *a: None), patch.object(maya, "ok", lambda *a: None),
                      patch.object(maya, "warn", lambda *a: None), patch.object(maya, "step", lambda *a: None),
                      patch.object(maya, "mem_gb", lambda: (64.0, 50.0))]
        for q in self.quiet:
            q.start()

    def tearDown(self):
        for q in self.quiet:
            q.stop()

    def test_folder_is_shared_by_the_quants(self):
        self.assertEqual(self.v, self.models / "DeepSeek-V4.1-Flash-1017-GGUF" / "vision")
        self.assertEqual(maya.ds4_vision_dir(self.d.parent / "UD-Q4_K_XL"), self.v)

    def test_no_vision_downloads_nothing(self):
        with patch.object(maya, "offer_download", side_effect=AssertionError("asked")):
            self.assertFalse(maya.ds4_vision_step(args(no_vision=True), {}, self.d))
        self.assertFalse(self.v.exists())

    def test_1214_refuses_until_its_own_tower_is_pinned(self):
        """The manifest's vision/mmproj pins are 1017's checkpoint's, and whether 1214's tower is the same is
        unverified - 1214's setup refuses the step (text only) rather than silently pack another model's tower."""
        with patch.object(maya, "offer_download", side_effect=AssertionError("asked")):
            self.assertFalse(maya.ds4_vision_step(args(), {}, self.d, model=maya.DS4_1214))
        self.assertFalse(self.v.exists())

    def test_already_there(self):
        self.v.mkdir()
        (self.v / "vision.bin").write_bytes(b"x")
        (self.v / "vision.json").write_text("{}")
        with patch.object(maya, "offer_download", side_effect=AssertionError("asked")):
            self.assertTrue(maya.ds4_vision_step(args(), {}, self.d))

    def fake_download(self, a, what, d, files, m):
        d.mkdir(parents=True, exist_ok=True)
        for f in files:
            f.write_bytes(b"s" * 8)
        return True

    def test_ud_quants_take_the_mmproj(self):
        """unsloth's UD quants: its mmproj-BF16.gguf (pinned in "vision" / "mmproj"), packed by vision_pack.py --mmproj
        into the same vision.bin, the download removed after; the other GGUFs keep DeepSeek's checkpoint shard."""
        m = maya.ds4_vision_model(True)
        self.assertEqual((m["repo"], m["revision"], list(m["files"])), ("unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
                         "8a6ec9cf118e785a362ea94ee123c61c70553be6", ["mmproj-BF16.gguf"]))
        self.assertEqual(m["files"]["mmproj-BF16.gguf"], 972208288)
        self.assertIn("model-00001-of-00048.safetensors", maya.ds4_vision_model()["files"])

        def fake(mmproj=False):
            return dict(self.fake_model(), files={"mmproj-BF16.gguf": 8}, mmproj=True,
                        sha256={"mmproj-BF16.gguf": hashlib.sha256(b"s" * 8).hexdigest()})

        def pack(cmd, check=True):
            self.assertEqual(cmd[cmd.index("--mmproj") + 1], str(self.v / "mmproj-BF16.gguf"))
            (self.v / "vision.bin").write_bytes(b"v")
            (self.v / "vision.json").write_text("{}")
            return SimpleNamespace(returncode=0)
        with patch.object(maya, "ds4_vision_model", fake), \
                patch.object(maya, "offer_download", self.fake_download), patch.object(maya, "run", pack):
            self.assertTrue(maya.ds4_vision_step(args(), {}, self.d, mmproj=True))
        self.assertFalse((self.v / "mmproj-BF16.gguf").exists())

    def fake_model(self, mmproj=False):
        import hashlib
        return {"files": {"model-00001-of-00048.safetensors": 8, "config.json": 8},
                "sha256": {n: hashlib.sha256(b"s" * 8).hexdigest() for n in ("model-00001-of-00048.safetensors",
                                                                              "config.json")},
                "repo": "r", "revision": "v", "folder": "", "download_gb": 0.0, "about": "x"}

    def test_made_then_the_shard_is_removed(self):
        def pack(cmd, check=True):
            self.assertIn("vision_pack.py", str(cmd[1]))
            self.assertEqual(cmd[cmd.index("--dir") + 1], str(self.v))
            (self.v / "vision.bin").write_bytes(b"v")
            (self.v / "vision.json").write_text("{}")
            return SimpleNamespace(returncode=0)
        with patch.object(maya, "ds4_vision_model", self.fake_model), \
                patch.object(maya, "offer_download", self.fake_download), patch.object(maya, "run", pack):
            self.assertTrue(maya.ds4_vision_step(args(), {}, self.d))
        self.assertFalse((self.v / "model-00001-of-00048.safetensors").exists())
        self.assertTrue((self.v / "vision.bin").exists())

    def test_failed_markers_keep_the_shard_and_read_text(self):
        with patch.object(maya, "ds4_vision_model", self.fake_model), \
                patch.object(maya, "offer_download", self.fake_download), \
                patch.object(maya, "run", lambda cmd, check=True: SimpleNamespace(returncode=1)):
            self.assertFalse(maya.ds4_vision_step(args(), {}, self.d))
        self.assertTrue((self.v / "model-00001-of-00048.safetensors").exists())   # (not downloaded again next time)

    def test_not_downloaded(self):
        with patch.object(maya, "offer_download", lambda *a: False):
            self.assertFalse(maya.ds4_vision_step(args(), {}, self.d))

    def test_pack_rebuilt_when_the_tower_arrives(self):
        pack = self.d / "maya-ds4"
        (pack / "tokenizer").mkdir(parents=True)
        (self.d / "m-00001-of-00001.gguf").write_bytes(b"g")
        for f in ("ds4.txt", "tensors.txt", "engram.bin", "tokenizer/vocab.json", "tokenizer/chat_template.jinja"):
            (pack / f).write_text("hidden_size 4096\n")
        maya.stamp_pack(pack, maya.ds4_shards(self.d))
        rec = json.loads((pack / maya.PACK_SOURCES).read_text())
        rec["tools"] = maya.S.source_hash(maya.DS4_GGUF_PACK_TOOLS)
        (pack / maya.PACK_SOURCES).write_text(json.dumps(rec))
        calls = []
        with patch.object(maya, "run", lambda cmd, **k: calls.append(cmd)):
            maya.ds4_pack_step(args(repack=False), self.d, gguf=True)
        self.assertEqual(calls, [])                    # (built, and no tower to add)
        self.assertFalse(maya.ds4_pack_has_vision(pack))
        self.v.mkdir()
        (self.v / "vision.json").write_text("{}")
        with patch.object(maya, "run", lambda cmd, **k: calls.append(cmd)):
            maya.ds4_pack_step(args(repack=False), self.d, gguf=True, announce=False)
        self.assertEqual(len(calls), 1)                # (built again: the tower arrived after it)
        self.assertEqual(calls[0][calls[0].index("--vision") + 1], str(self.v))


class MayaQuants(unittest.TestCase):
    """Quants of DeepSeek: offered once download_gguf.json lists their files, downloaded into
    <...-GGUF>/Maya-S, their Engram tables in Q6_K from the same repo into <...-GGUF>/Engram-Q6_K - or
    unsloth's MXFP8 shard of them in <...-GGUF>/Engram, kept while it is whole (a setup before v1.1.17 put it there)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.quiet = [patch.object(maya, n, lambda *a, **k: None) for n in ("say", "ok", "warn", "step")]
        for q in self.quiet:
            q.start()

    def tearDown(self):
        for q in self.quiet:
            q.stop()

    def unpublished(self):
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        man["maya"]["revision"] = ""
        for q in man["maya"]["quants"].values():
            q["files"] = {}
        p = self.tmp / "download_gguf_unpublished.json"
        p.write_text(json.dumps(man), encoding="utf-8")
        return patch.object(maya, "DS4_GGUF_MANIFEST", p)

    def test_pinned_maya_s(self):
        m = maya.ds4_gguf_model("maya-s")
        self.assertEqual((m["folder"], len(m["files"])), ("Maya-S", 6))
        self.assertRegex(m["revision"], r"^[0-9a-f]{40}$")
        self.assertAlmostEqual(m["download_gb"], 339.48, delta=0.01)
        for n in m["files"]:
            self.assertRegex(n, r"^DeepSeek-V4\.1-Flash-1017-Maya-S-IQ2_XXS-0000[1-6]-of-00006\.gguf$")
            self.assertRegex(m["sha256"][n], r"^[0-9a-f]{64}$")
        self.assertFalse(maya.ds4_maya_published("maya-m"))
        d = maya.ds4_maya_drafter_model()
        self.assertEqual((d["revision"], sorted(d["files"])), (m["revision"], ["dspark.bin", "dspark.json"]))

    def published(self):
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        man["maya"]["revision"] = "0123456789abcdef0123456789abcdef01234567"
        man["maya"]["quants"]["Maya-S"]["files"] = {
            "Maya-S/DeepSeek-V4.1-Flash-1017-Maya-S-IQ2_XXS-00001-of-00002.gguf": [48_000_000_000, "a" * 64],
            "Maya-S/DeepSeek-V4.1-Flash-1017-Maya-S-IQ2_XXS-00002-of-00002.gguf": [30_000_000_000, "b" * 64]}
        p = self.tmp / "download_gguf.json"
        p.write_text(json.dumps(man), encoding="utf-8")
        return patch.object(maya, "DS4_GGUF_MANIFEST", p)

    def test_not_offered_before_they_are_published(self):
        with self.unpublished(), patch.object(maya.S, "UI", None), \
                patch.object(maya.S, "gpus", return_value=[{"arch": 86}]), \
                patch.object(maya, "mem_gb", return_value=(186.0, 150.0)), \
                patch.object(maya, "choose", lambda title, intro, opts, default, yes, *x: default):
            self.assertFalse(maya.ds4_maya_published("maya-s"))
            # (no Maya quant published: the tree's rec is the flow's own default, gguf-q8, offered through
            #  past the catalog's MXFP8 hold-back - one computation, not a Maya one)
            self.assertEqual(maya.choose_ds4_quant(args(ds4_quant=None), {}), "gguf-q8")
            with self.assertRaises(SystemExit):
                maya.ds4_gguf_model("maya-s")

    def test_published(self):
        with self.published(), patch.object(maya.S, "UI", None), \
                patch.object(maya.S, "gpus", return_value=[{"arch": 86}]), \
                patch.object(maya, "mem_gb", return_value=(186.0, 150.0)), \
                patch.object(maya, "choose", lambda title, intro, opts, default, yes, *x: default):
            self.assertTrue(maya.ds4_maya_published("maya-s"))
            self.assertFalse(maya.ds4_maya_published("maya-m"))
            # (the tree's rec reads the flow's own rule: the UD size this PC's VRAM + RAM hold - Maya-S is a
            #  curated pick beside it, taken by name or through its branch, never as the -y default)
            self.assertEqual(maya.choose_ds4_quant(args(ds4_quant=None), {}), "gguf-iq2_xxs")
            self.assertEqual(maya.choose_ds4_quant(args(ds4_quant=None), {"installer": {"ds4_quant": "gguf-q8"}}),
                             "gguf-q8")
            m = maya.ds4_gguf_model("maya-s")
            self.assertEqual((m["format"], m["folder"], len(m["files"])), ("ds4-gguf", "Maya-S", 2))
            self.assertAlmostEqual(m["download_gb"], 78.0, delta=0.01)
            u = maya.file_url(m, sorted(m["files"])[0])
            self.assertEqual(u, "https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF/resolve/"
                                "0123456789abcdef0123456789abcdef01234567/Maya-S/"
                                "DeepSeek-V4.1-Flash-1017-Maya-S-IQ2_XXS-00001-of-00002.gguf")
        self.assertEqual(maya.ds4_dir(args(), Path("/models"), {}, "maya-s"),
                         Path("/models") / "DeepSeek-V4.1-Flash-1017-GGUF" / "Maya-S")

    def test_maya_s_by_name_and_through_the_submenu(self):
        """--ds4-quant maya-s takes it as before (no menu); and through the tree it is still picked and
        downloaded - Maya-S resolves to its pinned shards, though it is a Maya-branch file, not a front pick."""
        self.assertEqual(maya.choose_ds4_quant(args(ds4_quant="maya-s"), {}), "maya-s")   # (by name: no menu)
        screens = []

        def pick(title, intro, opts, default, yes, *x):
            screens.append([(o[0], o[1]) for o in opts])
            for i, o in enumerate(opts):
                if o[0].startswith("Maya ("):                    # (the front list: open Maya's branch)
                    return i
            for i, o in enumerate(opts):
                if o[0].startswith("Maya-S"):                    # (inside the branch: take Maya-S)
                    return i
            return default
        with patch.object(maya.S, "gpus", return_value=[{"arch": 86}]), patch.object(maya, "choose", pick), \
                patch.object(maya.S, "UI", None), patch.object(maya, "mem_gb", return_value=(186.0, 150.0)):
            self.assertEqual(maya.choose_ds4_quant(args(), {}), "maya-s")   # (through Maya's branch: drill in, pick Maya-S)
        self.assertFalse(any(n.startswith("Maya-S") for n, _ in screens[0]), screens[0])   # (not on the front list)
        m = maya.ds4_gguf_model("maya-s")                                   # (it downloads: its shards resolve)
        self.assertEqual((m["format"], m["folder"]), ("ds4-gguf", "Maya-S"))
        self.assertTrue(m["files"])

    def test_rerun_keeps_a_maya_install(self):
        """PLAN-ds4-1017-unsloth step 4: --update and a re-run of the setup on an existing Maya-S / Maya-XS install
        change nothing - the quant set up before stays the menu's pick and its default, not moved to an unsloth UD
        size (a folder already on disk is used as before: no re-download)."""
        def pick(title, intro, opts, default, yes, *x):
            return default
        with patch.object(maya.S, "gpus", return_value=[{"arch": 86}]), patch.object(maya, "choose", pick), \
                patch.object(maya.S, "UI", None), patch.object(maya, "mem_gb", return_value=(186.0, 150.0)):
            self.assertEqual(maya.choose_ds4_quant(args(), {"installer": {"ds4_quant": "maya-s"}}), "maya-s")
            self.assertEqual(maya.choose_ds4_quant(args(), {"installer": {"ds4_quant": "maya-xs"}}), "maya-xs")

    def test_drafter_from_mayas_repo_once_pinned(self):
        with self.unpublished():
            self.assertIsNone(maya.ds4_maya_drafter_model())   # (no revision pinned: DeepSeek's shards instead)
        with self.published():
            m = maya.ds4_maya_drafter_model()
            self.assertEqual(sorted(m["files"]), ["dspark.bin", "dspark.json"])
            self.assertEqual(m["folder"], "dspark")
            self.assertTrue(maya.file_url(m, "dspark.bin").endswith("/dspark/dspark.bin"))
            d = self.tmp / "dspark"
            with patch.object(maya, "offer_download", return_value=True) as dl, \
                    patch.object(maya, "run", side_effect=AssertionError("converted")):
                self.assertTrue(maya.ds4_drafter_step(args(), d))
            self.assertEqual(dl.call_count, 1)

    def test_alt_drafter_xs2_for_the_card_test(self):
        """SAGUARO_DS4_DRAFTER=xs2 (download_gguf.json's maya / drafters): the 4.3 GB DSpark drafter with its experts
        in IQ2_XXS - Maya-XS's own - set beside any maya quant while the cards measure its acceptance and speed
        against the shared 8 GB one.  Unset: every quant keeps what it ships with; set: a complete local pair is taken
        as it is (nothing downloads on its own), a missing one is asked for, an unknown name stops the setup."""
        self.assertIsNone(maya.ds4_alt_drafter())        # (the setting is opt-in: nothing changes without it)
        with patch.dict(os.environ, {"SAGUARO_DS4_DRAFTER": "xs2"}):
            m = maya.ds4_alt_drafter()
            self.assertEqual(sorted(m["files"]), ["dspark-xs2.bin", "dspark-xs2.json"])
            self.assertEqual(m["json"], "dspark-xs2.json")
            self.assertEqual(m["files"]["dspark-xs2.bin"], 4_251_725_568)   # (4.3 GB, beside the 8 GB dspark.bin)
            self.assertRegex(m["sha256"]["dspark-xs2.bin"], r"^[0-9a-f]{64}$")
            self.assertAlmostEqual(m["download_gb"], 4.25, delta=0.01)
            self.assertEqual(m["folder"], "dspark")
            d = self.tmp / "dspark"
            d.mkdir()
            for n, size in m["files"].items():           # (whole files, sparse: the step only weighs them)
                with (d / n).open("wb") as f:
                    f.truncate(size)
            with patch.object(maya, "offer_download", side_effect=AssertionError("downloaded on its own")):
                self.assertTrue(maya.ds4_drafter_step(args(), d, "maya-s"))   # (even Maya-S drafts with it)
            (d / "dspark-xs2.bin").unlink()              # (a half drafter: the setup asks, and obeys a no)
            with patch.object(maya, "offer_download", return_value=False), \
                    patch.object(maya, "warn"):
                self.assertFalse(maya.ds4_drafter_step(args(), d, "maya-s"))
        with patch.dict(os.environ, {"SAGUARO_DS4_DRAFTER": "xs3"}):
            with self.assertRaises(SystemExit):
                maya.ds4_alt_drafter()                   # (a typo must not quietly draft with the 8 GB one)

    def test_maya_s_one_split(self):
        """Maya-S is one GGUF split of 6 shards with its Engram tables (Q6_K, shards 5 and 6), from the repo."""
        m = maya.ds4_gguf_model("maya-s")
        self.assertEqual(sorted(m["files"]), ["DeepSeek-V4.1-Flash-1017-Maya-S-IQ2_XXS-%05d-of-00006.gguf" % i
                                              for i in range(1, 7)])
        self.assertAlmostEqual(m["download_gb"], 339.5, delta=0.1)
        self.assertEqual(m["repo"], "peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF")
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        self.assertNotIn("engram", man["maya"])        # (nothing apart: the tables are in the quant's own shards)

    def test_v1116_layout_pinned(self):
        """v1.1.16's Maya-S (4 shards at 26c6aea) and unsloth's MXFP8 Engram shard beside it, in either of its
        layouts, are the earlier layout the setup keeps."""
        (e,) = maya.ds4_gguf_model("maya-s")["earlier"]
        self.assertEqual(e["revision"], "26c6aeaf5ecce88fe47103f780279bcc6f1f0d9b")
        self.assertEqual(sorted(e["files"]), ["DeepSeek-V4.1-Flash-1017-Maya-S-IQ2_XXS-%05d-of-00004.gguf" % i
                                              for i in range(1, 5)])
        self.assertAlmostEqual(e["download_gb"], 178.19, delta=0.01)
        self.assertEqual([sorted(s["files"]) for s in e["engram"]],
                         [["DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00008-of-00009.gguf"],
                          ["DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00008-of-00010.gguf",
                           "DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00009-of-00010.gguf"]])
        self.assertEqual([round(s["download_gb"], 1) for s in e["engram"]], [202.8, 202.8])

    def tiny(self):
        """download_gguf.json with tiny files (a file's size: its place in its list + 1)."""
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        q = man["maya"]["quants"]["Maya-S"]
        e = q["earlier"][0]
        for files in [q["files"], e["files"]] + e["engram"]:
            for i, k in enumerate(sorted(files)):
                files[k][0] = i + 1
        p = self.tmp / "download_gguf_tiny.json"
        p.write_text(json.dumps(man), encoding="utf-8")
        self.base = self.tmp / "DeepSeek-V4.1-Flash-1017-GGUF"
        self.d = self.base / "Maya-S"
        self.d.mkdir(parents=True)
        return patch.object(maya, "DS4_GGUF_MANIFEST", p)

    def put(self, d: Path, names):
        d.mkdir(parents=True, exist_ok=True)
        for i, n in enumerate(sorted(names)):
            (d / n).write_bytes(b"x" * (i + 1))

    def test_v1116_install_kept(self):
        """v1.1.16's Maya-S with its Engram shard whole: used as it is, nothing downloaded again - whichever layout of
        unsloth's shard it has."""
        with self.tiny():
            m = maya.ds4_gguf_model("maya-s")
            e = m["earlier"][0]
            self.put(self.d, e["files"])
            self.assertIsNone(maya.ds4_earlier(m, self.d))   # (no Engram tables beside it: the 6-shard set)
            for s in e["engram"]:
                eg = self.base / "Engram"
                if eg.exists():
                    for f in eg.iterdir():
                        f.unlink()
                self.put(eg, s["files"])
                old = maya.ds4_earlier(m, self.d)
                self.assertEqual((sorted(old["files"]), old["engram"], old["revision"]),
                                 (sorted(e["files"]), eg, "26c6aeaf5ecce88fe47103f780279bcc6f1f0d9b"))
            first = sorted(e["engram"][1]["files"])[0]
            (eg / first).write_bytes(b"")              # (the Engram shard cut short: the 6-shard set)
            self.assertIsNone(maya.ds4_earlier(m, self.d))
            (eg / first).write_bytes(b"x")
            self.put(self.d, m["files"])               # (the 6-shard set whole too: that one)
            self.assertIsNone(maya.ds4_earlier(m, self.d))
            warned = []
            with patch.object(maya, "warn", warned.append):
                maya.ds4_unused(m, self.d)             # (the earlier files: the user's to delete)
            self.assertEqual(len(warned), 2)
            self.assertTrue(warned[0].startswith("%s: 4 files of an earlier layout" % self.d))
            self.assertTrue(warned[1].startswith("%s: 2 files of an earlier layout" % eg))

    def test_v1116_install_kept_by_the_setup(self):
        """set_up_ds4 with v1.1.16's Maya-S whole: no download, the pack indexes its 4 shards and Engram/ (--shards,
        --engram)."""
        with self.tiny():
            m = maya.ds4_gguf_model("maya-s")
            e = m["earlier"][0]
            self.put(self.d, e["files"])
            self.put(self.base / "Engram", e["engram"][0]["files"])
            packs = []
            with patch.object(maya, "check_pc", return_value={"gpus": [{"index": 0}]}), \
                    patch.object(maya, "choose_context", return_value=65536), \
                    patch.object(maya, "tools_step", return_value=None), patch.object(maya, "build_step", return_value={}), \
                    patch.object(maya, "offer_download", side_effect=AssertionError("asked to download")), \
                    patch.object(maya, "ds4_drafter_step", return_value=False), \
                    patch.object(maya, "ds4_vision_step", return_value=False), \
                    patch.object(maya, "ds4_pack_step", lambda *a, **k: packs.append((a, k)) or self.d / "maya-ds4"), \
                    patch.object(maya, "write_config_ds4", return_value=self.tmp / "maya-ds4.json"), \
                    patch.object(maya.CDS, "has_drafter", return_value=False):
                maya.set_up_ds4(args(ds4_quant="maya-s", model_dir=str(self.d), models_dir=str(self.tmp)), {})
            (a, k), = packs
            self.assertEqual(sorted(f.name for f in k["files"]), sorted(e["files"]))
            self.assertEqual(k["engram"], self.base / "Engram")

    def test_pack_follows_the_engram_folder(self):
        """The pack indexes the files and the Engram folder the setup picked (--shards, --engram), and is built again
        when they change (v1.1.16's 4 shards + Engram/ -> the 6-shard set)."""
        old = ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"]
        new = ["m-00001-of-00001.gguf"]
        base = self.tmp / "DeepSeek-V4.1-Flash-1017-GGUF"
        d = base / "Maya-S"
        for n in old + new:
            self.put(d, [n])
        self.put(base / "Engram", ["u-00008-of-00009.gguf"])
        pack = d / "maya-ds4"
        (pack / "tokenizer").mkdir(parents=True)
        for f in ("ds4.txt", "tensors.txt", "engram.bin", "tokenizer/vocab.json", "tokenizer/chat_template.jinja"):
            (pack / f).write_text("hidden_size 4096\n")
        maya.stamp_pack(pack, [d / n for n in old] + sorted((base / "Engram").glob("*.gguf")))
        rec = json.loads((pack / maya.PACK_SOURCES).read_text())
        rec["tools"] = maya.S.source_hash(maya.DS4_GGUF_PACK_TOOLS)
        (pack / maya.PACK_SOURCES).write_text(json.dumps(rec))
        calls = []
        with patch.object(maya, "run", lambda cmd, **k: calls.append(cmd)):
            maya.ds4_pack_step(args(repack=False), d, gguf=True, engram=base / "Engram", files=[d / n for n in old])
            self.assertEqual(calls, [])                # (built with these files)
            maya.ds4_pack_step(args(repack=False), d, gguf=True, files=[d / n for n in new])
        self.assertEqual(len(calls), 1)                # (built again: the 6-shard set now)
        self.assertNotIn("--engram", calls[0])
        self.assertEqual(calls[0][calls[0].index("--shards") + 1:], new)


class Rename(unittest.TestCase):
    """The programs' names: an earlier version's programs renamed in place, the stamps and configs follow (v1.1.16's
    target names stay what the stamps name; the program files move to the Saguaro names in one step from either age)."""

    def test_programs_and_stamp(self):
        root = Path(tempfile.mkdtemp())
        ext = ".exe" if maya.WIN else ""
        (root / "build").mkdir()
        (root / "build-vision" / "bin").mkdir(parents=True)
        (root / "build" / ("strata" + ext)).write_text("glm")
        (root / "build" / ("strata-ds4" + ext)).write_text("ds4")
        (root / "build" / ("maya-mm3" + ext)).write_text("mm3")
        (root / "build-vision" / "bin" / ("strata-vision" + ext)).write_text("vision")
        (root / "build" / "MAYA-BUILD.json").write_text(json.dumps({"src": "s", "targets": ["strata", "strata-ds4"]}))
        with patch.object(maya, "ROOT", root), patch.object(maya, "VBUILD", root / "build-vision"):
            maya.rename_programs()
            maya.rename_programs()   # (again: nothing left to do)
        self.assertEqual((root / "build" / ("saguaro-glm" + ext)).read_text(), "glm")
        self.assertEqual((root / "build" / ("saguaro-ds4" + ext)).read_text(), "ds4")
        self.assertEqual((root / "build" / ("saguaro-mm3" + ext)).read_text(), "mm3")
        self.assertEqual((root / "build-vision" / "bin" / ("vision-glm" + ext)).read_text(), "vision")
        self.assertFalse((root / "build" / ("strata" + ext)).exists())
        self.assertEqual(json.loads((root / "build" / "MAYA-BUILD.json").read_text())["targets"], ["maya", "maya-ds4"])

    def test_programs_from_the_maya_age(self):
        root = Path(tempfile.mkdtemp())
        ext = ".exe" if maya.WIN else ""
        (root / "build").mkdir()
        (root / "build" / ("maya" + ext)).write_text("glm")
        (root / "build" / ("strata" + ext)).write_text("older")   # (both ages: `maya` takes the name, `strata` stays)
        with patch.object(maya, "ROOT", root), patch.object(maya, "VBUILD", root / "build-vision"):
            maya.rename_programs()
        self.assertEqual((root / "build" / ("saguaro-glm" + ext)).read_text(), "glm")
        self.assertTrue((root / "build" / ("strata" + ext)).exists())

    def test_config(self):
        m = Path(tempfile.mkdtemp())
        (m / "build").mkdir()
        (m / "build-vision" / "bin").mkdir(parents=True)
        for p in ("build/saguaro-glm.exe", "build/saguaro-ds4", "build-vision/bin/vision-glm"):
            (m / p).write_text("")
        cfg = {"exe": str(m / "build" / "strata.exe"), "vision": {"exe": str(m / "build-vision/bin/strata-vision")}}
        self.assertTrue(maya.fix_config_names(cfg))
        self.assertEqual(Path(cfg["exe"]).name, "saguaro-glm.exe")
        self.assertEqual(Path(cfg["vision"]["exe"]).name, "vision-glm")
        self.assertFalse(maya.fix_config_names(cfg))
        ds4 = {"exe": str(m / "build" / "maya-ds4")}
        self.assertEqual(maya.config_family(ds4), "deepseek")   # (read before it is fixed too)
        self.assertTrue(maya.fix_config_names(ds4))
        self.assertEqual(Path(ds4["exe"]).name, "saguaro-ds4")
        other = {"exe": str(m / "elsewhere" / "strata")}   # (no program under the new name there: kept)
        self.assertFalse(maya.fix_config_names(other))
        self.assertEqual(Path(other["exe"]).name, "strata")


@unittest.skipUnless(maya.shutil.which("curl"), "no curl")
class Download(unittest.TestCase):
    """The model download (fetch_files): files fetched side by side, each resumed from its size on disk, and a file
    that keeps stopping without progress ends the setup (it continues on the next run)."""

    def files(self, n=3, size=300_000):
        src, dst = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        data = {f"m-{i:05d}.gguf": bytes((i * 7 + k) % 251 for k in range(size + i)) for i in range(n)}
        for name, b in data.items():
            (src / name).write_bytes(b)
        m = {"files": {name: len(b) for name, b in data.items()}, "download_gb": 0.001}
        return src, dst, data, m

    def test_resumes_each_file_from_its_size(self):
        src, dst, data, m = self.files()
        first = sorted(data)[0]
        (dst / first).write_bytes(data[first][:100_000])   # (half way: an earlier run stopped there)
        shards = [dst / name for name in sorted(data)]
        urls = {s: (src / s.name).as_uri() for s in shards}
        with patch.object(maya, "hf_name", lambda mm, s: s.name):
            maya.fetch_files(m, shards, shards, urls)
        for s in shards:
            self.assertEqual(s.read_bytes(), data[s.name])

    def test_a_file_that_never_arrives_stops_the_setup(self):
        src, dst, data, m = self.files(n=1)
        s = dst / sorted(data)[0]
        with patch.object(maya, "hf_name", lambda mm, x: x.name), patch.object(maya, "DL_STUCK", 1), \
                self.assertRaises(SystemExit):
            maya.fetch_files(m, [s], [s], {s: (src / "nothing-here.gguf").as_uri()})

    def test_a_refused_download_stops_at_once(self):
        hits = []

        class Refused(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                hits.append(self.path)
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Refused)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            src, dst, data, m = self.files(n=1)
            s = dst / sorted(data)[0]
            url = f"http://127.0.0.1:{srv.server_address[1]}/dead-pin.gguf"
            messages = []

            def boom(msg, hint=None, end=None):
                messages.append(msg)
                raise SystemExit(1)

            with patch.object(maya, "hf_name", lambda mm, x: x.name), patch.object(maya, "fail", boom), \
                    self.assertRaises(SystemExit):
                maya.fetch_files(m, [s], [s], {s: url}, what="the model")
            self.assertEqual(len(messages), 1)
            for word in ("404", url, "the model"):
                self.assertIn(word, messages[0])
            self.assertEqual(hits, ["/dead-pin.gguf"])   # (one ask: the refusal stops it at once)
        finally:
            srv.shutdown()
            srv.server_close()


class Start(unittest.TestCase):
    def test_server_command(self):
        d = Path(tempfile.mkdtemp())
        pack = d / "maya-ds4"
        (pack / "tokenizer").mkdir(parents=True)
        (pack / "tokenizer" / "vocab.json").write_text("{}")
        exe = d / "build" / "maya-ds4"
        exe.parent.mkdir()
        exe.write_text("")
        cfg = {"exe": str(exe), "args": ["--pack", str(pack), "--max-context", "65536", "--tp", "2"],
               "tokenizer": str(pack / "tokenizer"), "model_name": maya.DS4_MODEL_NAME, "gpu": [0, 1], "port": 8099}
        p = d / "maya-ds4.json"
        p.write_text(json.dumps(cfg))
        quiet = [patch.object(maya, "say", lambda *a: None), patch.object(maya, "ok", lambda *a: None),
                 patch.object(maya, "refresh_engine", lambda c: None), patch.object(maya.S, "UI", None)]
        for q in quiet:
            q.start()
        try:
            cmd, env, info = maya.server_command(p, args())
        finally:
            for q in quiet:
                q.stop()
        self.assertIn("--config", cmd)
        self.assertEqual(cmd[cmd.index("--port") + 1], "8099")
        self.assertEqual(info["context"], "65536")
        self.assertNotIn("--expert-profile", json.loads(p.read_text())["args"])   # (GLM's profile is not DeepSeek's)


class StartingProfile(unittest.TestCase):
    """DeepSeek's shipped expert profile: copied into a pack that has none (maya.ds4_seed_profile), and how
    tools/ds4/profile.py makes it."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.pack = self.root / "maya-ds4"
        self.pack.mkdir()
        (self.pack / "ds4.txt").write_text("num_hidden_layers 2\nn_routed_experts 4\nnum_experts_per_tok 2\n")
        self.shipped = self.root / "expert-profile-ds4.bin"
        self.shipped.write_bytes(bytes(range(32)))
        self.p = patch.object(maya, "DS4_PROFILE", self.shipped)
        self.p.start()

    def tearDown(self):
        self.p.stop()
        self.tmp.cleanup()

    def cfg(self, *extra):
        return {"args": ["--pack", str(self.pack), "--max-context", "65536", *extra]}

    def test_seeds_a_pack_without_one(self):
        self.assertEqual(maya.ds4_seed_profile(self.cfg()), self.pack / "expert-profile.bin")
        self.assertEqual((self.pack / "expert-profile.bin").read_bytes(), bytes(range(32)))

    def test_leaves_a_learned_one_and_an_explicit_one(self):
        (self.pack / "expert-profile.bin").write_bytes(b"\1" * 32)
        self.assertIsNone(maya.ds4_seed_profile(self.cfg()))           # (what this PC learned stays)
        self.assertEqual((self.pack / "expert-profile.bin").read_bytes(), b"\1" * 32)
        (self.pack / "expert-profile.bin").unlink()
        self.assertIsNone(maya.ds4_seed_profile(self.cfg("--expert-profile", "none")))
        self.assertFalse((self.pack / "expert-profile.bin").exists())

    def test_only_the_packs_geometry(self):
        self.shipped.write_bytes(bytes(40))
        self.assertIsNone(maya.ds4_seed_profile(self.cfg()))
        self.assertFalse((self.pack / "expert-profile.bin").exists())

    def test_make_and_compare(self):
        import importlib
        prof = importlib.import_module("ds4.profile")
        a = [[10, 0, 30, 60], [1, 1, 1, 1]]
        b = [[1, 0, 3, 6], [0, 0, 0, 4]]
        out = prof.make([a, b], 2, 4, 2, tokens=100)
        self.assertEqual(out[0], [20, 0, 60, 120])                     # (equal weights: the same shares; k x tokens)
        self.assertEqual(sum(out[1]), 200)
        self.assertEqual(out[1].index(max(out[1])), 3)
        self.assertEqual(prof.agree(a, b, 2), [1.0, 0.5])


class Drafting(unittest.TestCase):
    """The drafter chosen by the user instead of the speed calibration: --drafting, the question, and the config."""
    def setUp(self):
        self.quiet = [patch.object(maya, n, lambda *a, **k: None) for n in ("say", "ok")]
        for p in self.quiet:
            p.start()
        self.dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        for p in self.quiet:
            p.stop()

    def test_choice(self):
        choice = lambda **kw: maya.drafting_choice(args(**kw), "The DSpark drafter", "10-30")   # noqa: E731
        self.assertEqual(choice(drafting="off"), "off")
        self.assertEqual(choice(drafting="on", no_speed_calibration=False), "on")
        self.assertEqual(choice(no_speed_calibration=True), "on")
        self.assertEqual(choice(), "measure")                             # (--yes: measured)
        for answer, how in (("m", "measure"), ("y", "on"), ("n", "off")):
            with patch.object(maya, "ask", return_value=answer) as asked:
                self.assertEqual(choice(yes=False), how)
            self.assertEqual(asked.call_args[0][2], "m")                  # (measuring is the default answer)

    def write(self, cfg: dict) -> Path:
        p = self.dir / "c.json"
        p.write_text(json.dumps(cfg), encoding="utf-8")
        return p

    def test_deepseek_kept_as_chosen(self):
        pack = self.dir / "maya-ds4"
        pack.mkdir()
        (pack / "tensors.txt").write_text("t mtp.0.attn.wq_a.weight BF16 0 0 2 1\n")
        for on, mode in ((True, "on"), (False, "none")):
            p = self.write({"exe": "/m/build/maya-ds4", "args": ["--pack", str(pack), "--dspark", "none"],
                            "installer": {"family": "deepseek"}})
            self.assertTrue(maya.needs_speed_calibration(json.loads(p.read_text())))
            maya.keep_drafting(p, on)
            c = json.loads(p.read_text())
            self.assertEqual(c["args"][-2:], ["--dspark", mode])
            self.assertEqual(c["args"].count("--dspark"), 1)
            self.assertEqual(c["installer"]["speed_calibration"]["kept"], "dspark" if on else "none")
            self.assertFalse(maya.needs_speed_calibration(c))             # (a start does not measure by itself)

    def test_glm_kept_as_chosen(self):
        cfg = {"exe": "/m/build/maya", "args": ["--glm-pack", "/m/pack", "--dflash", "/m/d.bin"], "gpu": [0, 1]}
        p = self.write(cfg)
        maya.keep_drafting(p, False)
        c = json.loads(p.read_text())
        self.assertNotIn("--dflash", c["args"])
        self.assertEqual((c["installer"]["draft"], c["installer"]["speed_calibration"]["kept"]), ("mtp", "mtp"))
        p = self.write(cfg)
        maya.keep_drafting(p, True)
        c = json.loads(p.read_text())
        self.assertEqual(c["args"][-2:], ["--dflash", "/m/d.bin"])
        self.assertEqual(c["installer"]["draft"], "dflash2")
        self.assertFalse(maya.needs_speed_calibration(c))

    def test_1214_config_enters_the_speed_calibration(self):
        """The measure path is family-based and model-blind (PLAN-ds4-dspark-1214-cal's item 2 - whether
        write_config_ds4's --drafting measure path handles the 1214 drafter): a 1214 config - installer.quant
        DeepSeek-V4.1-Flash-1214, its pack's 't mtp.' lines, the live box's --parallel 4 - needs the speed
        calibration like any DeepSeek's (the --parallel gate is MiniMax's alone, needs_speed_calibration), and
        speed_calibration() dispatches it to speed_calibration_ds4, which measures --dspark none vs on through
        CDS.run and keeps the faster (CDS.with_dspark)."""
        pack = self.dir / "maya-ds4"
        pack.mkdir()
        (pack / "tensors.txt").write_text("file 0 m-00001-of-00006.gguf\nt mtp.0.attn.wq_a.weight BF16 0 0 2 1\n")
        cfg = {"exe": "/m/build/saguaro-ds4",
               "args": ["--pack", str(pack), "--dspark", "none", "--parallel", "4"],
               "installer": {"family": "deepseek", "quant": maya.DS4_1214}}
        p = self.write(cfg)
        self.assertTrue(maya.needs_speed_calibration(json.loads(p.read_text())))
        with patch.object(maya, "speed_calibration_ds4", return_value=True) as sc:
            self.assertTrue(maya.speed_calibration(p))
        self.assertTrue(sc.called)
        self.assertEqual(sc.call_args[0][0], p)
        # (once a calibration is recorded - the faster kept - a start does not measure by itself)
        c = json.loads(p.read_text())
        c["installer"]["speed_calibration"] = {"kept": "dspark"}
        self.assertFalse(maya.needs_speed_calibration(c))


# DeepSeek-V4.1-Flash-1214's verified shard sizes + sha256 (ref/ds4-1214-shards-sha256.txt, checked on mangonel
# 2026-12-14) - the manifest entry and the --import-model catalog are pinned to these.
DS4_1214_SHARDS = {
    "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf": (5782365, "a8c9b1b8f47f2fbc3075988a8018fc18a65bb927c86aad9315143db7c36544d0"),
    "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00002-of-00006.gguf": (49955898528, "65de4f0f898ee8068f0817e8114f999dea63f4e06d51438632f0251a0f5627b0"),
    "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00003-of-00006.gguf": (49950677152, "bc677326ac1815424a424648bba16b00c9af13b1282c3ba9f45067f1265dd993"),
    "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00004-of-00006.gguf": (48971472032, "0ecbbb359fd4a513054055601ecd1b10b45d4fd8919960495f9aadeb7aafedb0"),
    "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00005-of-00006.gguf": (16419623840, "0ad37bcc349a6b025b689431a88cf6c90e60b2e7aa1649ba186225444c588773"),
    "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00006-of-00006.gguf": (135172021792, "f3bc6fdadc2a644899973fe3360753b521cf709faf2cf3b3d6ab8aea2efdc78e"),
}
DS4_1214_DRAFTER = ("dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf", 7976914912,
                    "adb95a4eaf057dfbf5b7431e6479e56eaa83ca83af2587675de6d2f0d974c887")


class Model1214(unittest.TestCase):
    """DeepSeek-V4.1-Flash-1214: its own model id (--model DeepSeek-V4.1-Flash-1214), its own UD-IQ2_XXS pins in
    download_gguf.json's "DeepSeek-V4.1-Flash-1214" section (the 6 shards' verified sizes + sha256, the table pin =
    shard 6, memory_gb, its dflash drafter GGUF), found by --import-model, on saguaro-ds4 like 1017's - a new
    checkpoint, not a new engine.  1017's pins and folder are untouched."""

    def test_manifest_section(self):
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        s = man[maya.DS4_1214_SECTION]
        self.assertEqual((s["name"], s["repo"]), (maya.DS4_1214, "unsloth/DeepSeek-V4.1-Flash-1214-GGUF"))
        q = s["quants"]["UD-IQ2_XXS"]
        self.assertEqual(len(q["files"]), 6)
        self.assertEqual(q["bytes"], sum(v[0] for v in q["files"].values()))
        self.assertAlmostEqual(q["bytes"], 300475475709)
        # the table pin: shard 6, the last one
        self.assertRegex(q["table"], r"-%05d-of-%05d\.gguf$" % (6, 6))
        self.assertEqual(q["memory_gb"], 166)
        # the drafter file is listed
        self.assertIn(DS4_1214_DRAFTER[0], s["drafter"]["files"])
        self.assertEqual(tuple(s["drafter"]["files"][DS4_1214_DRAFTER[0]]), DS4_1214_DRAFTER[1:])

    def test_every_shard_pinned_to_the_verified_values(self):
        m = maya.ds4_gguf_model(maya.DS4_1214_QUANT, maya.DS4_1214)
        self.assertEqual((m["format"], m["folder"], len(m["files"])), ("ds4-gguf", "UD-IQ2_XXS", 6))
        self.assertEqual(m["repo"], "unsloth/DeepSeek-V4.1-Flash-1214-GGUF")
        self.assertAlmostEqual(m["download_gb"], 300.5, delta=0.1)
        for name, (size, sha) in DS4_1214_SHARDS.items():
            self.assertEqual(m["files"][name], size, name)
            self.assertEqual(m["sha256"][name], sha, name)
        self.assertEqual(maya.ds4_memory_gb(maya.DS4_1214_QUANT, maya.DS4_1214), 166)
        self.assertEqual(maya.ds4_own_table(maya.DS4_1214_QUANT, maya.DS4_1214),
                         "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00006-of-00006.gguf")

    def test_model_id_resolves(self):
        self.assertEqual(maya.Q.resolve("DeepSeek-V4.1-Flash-1214"), ("deepseek", None))
        self.assertEqual(maya.Q.resolve("ds4-1214"), ("deepseek", None))
        self.assertEqual(maya.choose_family(args(model=maya.DS4_1214), {}), "deepseek")
        # model_option sets the model and its one quant
        a = args(model="DeepSeek-V4.1-Flash-1214")
        self.assertIsNone(maya.model_option(a))
        self.assertEqual(a.model, maya.DS4_1214)
        self.assertEqual(a.ds4_quant, maya.DS4_1214_QUANT)
        # a contradictory --ds4-quant is refused
        a = args(model="DeepSeek-V4.1-Flash-1214", ds4_quant="gguf-q8")
        self.assertIsNotNone(maya.model_option(a))

    def test_the_quant_menu_names_the_checkpoint_a_re_run_is_on(self):
        """NITS-141 ds4-1214-pack n1: the quant menu's prompt named the hardcoded 1017 ("Which files of
        DeepSeek-V4.1-Flash-1017?") even on a bare --setup re-run of a 1214 install (no --model), where
        ds4_model_for reads 1214 from the config before (its docstring: a bare re-run "must not silently revert
        to 1017's").  The prompt names the checkpoint the setup runs - the tree's front question does the same
        ("Which DeepSeek-V4.1-Flash-1214 file?"), the catalog's own name for it."""
        titles = []

        def pick(title, intro, opts, default, yes, *x):
            titles.append(title)
            return default

        def prompt_for(prev):
            with patch.object(maya.S, "gpus", return_value=[{"arch": 86}]), \
                    patch.object(maya, "choose", pick), patch.object(maya.S, "UI", None), \
                    patch.object(maya, "mem_gb", return_value=(186.0, 150.0)), \
                    patch.object(maya, "menu_budget_bytes", lambda p: 1e13), \
                    patch.object(maya, "warn", lambda *a: None):
                maya.choose_ds4_quant(args(model=None, yes=False, check=False), prev)
            return titles[-1]

        # (the tree's front is the menu now: the tree's name comes from the catalog the flow's model id reads,
        #  and a 1214 install's re-run reads 1214 through ds4_model_for -> the tree's own id)
        self.assertIn("1214", prompt_for({"installer": {"quant": maya.DS4_1214}}))
        self.assertNotIn("1017", prompt_for({"installer": {"quant": maya.DS4_1214}}))
        self.assertIn("1017", prompt_for({}))                       # (a 1017 install: unchanged)

    def test_folder_and_the_1017_one_is_not_reused(self):
        models = Path("/m")
        nsa = argparse.Namespace(model_dir=None)
        self.assertEqual(maya.ds4_dir(nsa, models, {}, maya.DS4_1214_QUANT, maya.DS4_1214),
                         models / "DeepSeek-V4.1-Flash-1214-GGUF" / "UD-IQ2_XXS")
        self.assertEqual(maya.ds4_dir(nsa, models, {}, maya.DS4_1214_QUANT),
                         models / "DeepSeek-V4.1-Flash-1017-GGUF" / "UD-IQ2_XXS")
        # a setup before of 1017 (the same quant key) is not 1214's folder
        prev = {"installer": {"ds4_quant": "gguf-iq2_xxs", "quant": maya.DS4, "model_dir": "/m/1017"}, "args": []}
        self.assertNotEqual(maya.ds4_dir(nsa, models, prev, maya.DS4_1214_QUANT, maya.DS4_1214),
                            Path("/m/1017"))

    def test_import_model_finds_them(self):
        """--import-model matches by size + sha256 (tools/maya_import.find): the catalog carries 1214's 6 shards and
        its drafter at the places the setup uses, with the verified sizes and sha256, so the manager's files are found
        whatever the downloader named them.  (The matcher reads the real files' sha256; this pins what it matches
        against - the catalog - which is the part this change adds.)"""
        models = Path(tempfile.mkdtemp())
        try:
            cat = maya.import_catalog(models)
            by_rel = {e["rel"]: e for e in cat}
            folder = "DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS"
            for name, (size, sha) in DS4_1214_SHARDS.items():
                e = by_rel.get(f"{folder}/{name}")
                self.assertIsNotNone(e, name)
                self.assertEqual(e["size"], size)
                self.assertIn(sha, e["sha"])
            drafter_rel = folder + "/dspark/" + DS4_1214_DRAFTER[0]   # (the model folder's own dspark/ - where
            #  ds4_1214_drafter_step looks for the dflash GGUF, so --import-model's copy is the one the setup reads)
            e = by_rel.get(drafter_rel)
            self.assertIsNotNone(e)
            self.assertEqual(e["size"], DS4_1214_DRAFTER[1])
            self.assertIn(DS4_1214_DRAFTER[2], e["sha"])
        finally:
            shutil.rmtree(models, ignore_errors=True)

    def test_import_matcher_takes_the_catalog_entries(self):
        """The catalog entries feed maya_import.find's size + sha256 matcher: a file of a matching size is a candidate
        and its sha256 decides (MI.find).  Driven here with a synthetic file over a one-entry catalog built the same
        way import_catalog builds 1214's, so the matching path itself is exercised without the 300 GB files."""
        import maya_import as MI
        root = Path(tempfile.mkdtemp())
        try:
            src = root / "dl"
            src.mkdir()
            f = src / "whatever-the-downloader-named-it.gguf"
            f.write_bytes(b"GGUF" + b"\0" * 64)          # (a GGUF by its magic; the size is what makes it a candidate)
            size = f.stat().st_size
            sha = MI.sha256_of(f)
            cat = [{"label": "DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS",
                    "rel": "DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf",
                    "size": size, "sha": [sha]}]
            got = MI.find(src, cat)
            self.assertEqual(len(got["found"]), 1)
            self.assertEqual(got["found"][0][2], size)
            self.assertEqual([e["rel"] for e in got["found"][0][3]], [cat[0]["rel"]])
            # a different sha256 does not match
            cat[0]["sha"] = ["0" * 64]
            self.assertEqual(MI.find(src, cat)["found"], [])
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_bare_rerun_keeps_the_models_identity(self):
        """A bare --setup re-run (no --model) on a 1214 install: the model comes from the config before's installer
        "quant" (ds4_model_for - ERNIE's setup restores its key the same way), so the run neither reverts to 1017's
        folder nor overwrites the config with 1017's model_name / installer.quant."""
        a = args()
        self.assertIsNone(a.model)
        self.assertEqual(maya.ds4_model_for(a, {}), maya.DS4)
        self.assertEqual(maya.ds4_model_for(a, {"installer": {"quant": maya.DS4_1214}}), maya.DS4_1214)
        self.assertEqual(maya.ds4_model_for(args(model=maya.DS4_1214), {"installer": {"quant": maya.DS4}}),
                         maya.DS4_1214)
        root = Path(tempfile.mkdtemp())
        patches = [patch.object(maya, "ROOT", root), patch.object(maya, "say", lambda *a: None),
                   patch.object(maya, "ok", lambda *a: None), patch.object(maya, "step", lambda *a: None),
                   patch.object(maya, "warn", lambda *a: None)]
        for p in patches:
            p.start()
        try:
            pc = {"gpus": [{"index": 0}]}
            p = maya.write_config_ds4(args(model=maya.DS4_1214), pc, {}, Path("/m/pack"), 65536,
                                      Path("/models"), Path("/m/DS"), maya.DS4_1214_QUANT, False, maya.DS4_1214)
            c = json.loads(p.read_text())
            self.assertEqual((c["model_name"], c["installer"]["quant"]), (maya.DS4_1214_MODEL_NAME, maya.DS4_1214))
            # the bare re-run: no --model, no model parameter - the config before's identity is kept
            p2 = maya.write_config_ds4(args(), pc, {}, Path("/m/pack"), 65536, Path("/models"), Path("/m/DS"),
                                       maya.DS4_1214_QUANT, False)
            c2 = json.loads(p2.read_text())
            self.assertEqual((c2["model_name"], c2["installer"]["quant"]), (maya.DS4_1214_MODEL_NAME, maya.DS4_1214))
        finally:
            for p in patches:
                p.stop()

    def test_1017_untouched(self):
        m = maya.ds4_gguf_model("gguf-iq2_xxs")
        self.assertEqual(m["repo"], "unsloth/DeepSeek-V4.1-Flash-1017-GGUF")
        self.assertEqual(m["revision"], "8a6ec9cf118e785a362ea94ee123c61c70553be6")
        self.assertEqual(maya.ds4_memory_gb("gguf-iq2_xxs"), 166)
        self.assertEqual(maya.ds4_own_table("gguf-iq2_xxs"),
                         "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00006-of-00006.gguf")


class PackTemplate(unittest.TestCase):
    """Step 2: for 1214 - which changed tool calling - the pack writes the model's own chat template, taken from the
    GGUF; every other DeepSeek keeps the repo's chat_template.jinja so a GGUF and a safetensors pack chat alike.
    choose_chat_template (tools/ds4/pack_gguf.py) picks the text; ds4_pack_command (saguaro.py) passes
    --gguf-template only for 1214's GGUF."""

    @classmethod
    def setUpClass(cls):
        import importlib.util
        path = Path(__file__).resolve().parent / "ds4" / "pack_gguf.py"
        spec = importlib.util.spec_from_file_location("ds4_pack_gguf_under_test", path)
        cls.pg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.pg)

    def test_the_flag_takes_the_ggufs_own_template(self):
        """--gguf-template: the GGUF's tokenizer.chat_template, not the repo's - 1214's own tool-call template."""
        with tempfile.TemporaryDirectory() as t:
            repo = Path(t) / "chat_template.jinja"
            repo.write_text("1017's template", encoding="utf-8")
            self.assertEqual(self.pg.choose_chat_template(repo, {"tokenizer.chat_template": "1214's own"}, True),
                             "1214's own")

    def test_without_the_flag_the_repo_template_wins(self):
        """No --gguf-template (1017 and every other DeepSeek): the repo's chat_template.jinja."""
        with tempfile.TemporaryDirectory() as t:
            repo = Path(t) / "chat_template.jinja"
            repo.write_text("1017's template", encoding="utf-8")
            self.assertEqual(self.pg.choose_chat_template(repo, {"tokenizer.chat_template": "the GGUF's own"}, False),
                             "1017's template")

    def test_the_ggufs_own_when_the_repo_file_is_absent(self):
        """The repo's chat_template.jinja missing: the GGUF's own - the fallback the pack always had."""
        with tempfile.TemporaryDirectory() as t:
            repo = Path(t) / "absent.jinja"                      # (never written: does not exist)
            self.assertEqual(self.pg.choose_chat_template(repo, {"tokenizer.chat_template": "the GGUF's own"}, False),
                             "the GGUF's own")

    def test_the_flag_needs_a_template_in_the_gguf(self):
        """--gguf-template on a GGUF with no tokenizer.chat_template: a clear error, not an empty template."""
        with tempfile.TemporaryDirectory() as t:
            repo = Path(t) / "chat_template.jinja"
            repo.write_text("1017's template", encoding="utf-8")
            with self.assertRaises(SystemExit):
                self.pg.choose_chat_template(repo, {}, True)

    def test_pack_command_asks_for_the_models_own_template_for_1214(self):
        """ds4_pack_command: --gguf-template only for 1214's GGUF; 1017's GGUF and the safetensors pack keep
        chat_template.jinja (and the builder is pack_gguf.py for a GGUF, pack.py for safetensors)."""
        d, pack = Path("/m"), Path("/m/maya-ds4")
        cmd = maya.ds4_pack_command(d, pack, True, model=maya.DS4_1214)
        self.assertIn("--gguf-template", cmd)
        self.assertTrue(cmd[1].endswith("pack_gguf.py"))
        self.assertNotIn("--gguf-template", maya.ds4_pack_command(d, pack, True, model=maya.DS4))
        safetensors = maya.ds4_pack_command(d, pack, False, model=maya.DS4_1214)
        self.assertNotIn("--gguf-template", safetensors)
        self.assertTrue(safetensors[1].endswith("pack.py"))


class Drafter1214(unittest.TestCase):
    """Step 3: 1214's DSpark drafter - unsloth's dflash GGUF (download_gguf.json's 1214 / drafter), downloaded then
    converted by tools/ds4/drafter_pack_gguf.py into the model folder's own dspark/ (ds4_drafter_step's 1214 branch)."""
    DFLASH = "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.quiet = [patch.object(maya, n, lambda *a, **k: None) for n in ("say", "ok", "warn")]
        for p in self.quiet:
            p.start()

    def tearDown(self):
        for p in self.quiet:
            p.stop()
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_the_manifest_pins_the_dflash_gguf(self):
        m = maya.ds4_1214_drafter_model()
        self.assertEqual(m["format"], "ds4-drafter")
        self.assertEqual(m["repo"], "unsloth/DeepSeek-V4.1-Flash-1214-GGUF")
        self.assertEqual(m["files"], {self.DFLASH: 7976914912})
        self.assertEqual(m["sha256"][self.DFLASH],
                         "adb95a4eaf057dfbf5b7431e6479e56eaa83ca83af2587675de6d2f0d974c887")

    def test_the_step_converts_the_dflash_gguf(self):
        d = self.dir / "dspark"
        d.mkdir()
        cmds = []

        def fake_run(cmd, *a, **k):
            cmds.append(cmd)
            (d / "dspark.bin").write_bytes(b"\0" * 16)          # (what drafter_pack_gguf.py writes)
            (d / "dspark.json").write_text("{}", encoding="utf-8")

        with patch.object(maya, "file_incomplete", lambda m, f: False), \
                patch.object(maya, "run", fake_run), \
                patch.object(maya, "offer_download", lambda *a, **k: True):
            self.assertTrue(maya.ds4_drafter_step(args(), d, maya.DS4_1214_QUANT, maya.DS4_1214))
        self.assertEqual(len(cmds), 1)
        self.assertTrue(cmds[0][1].endswith("drafter_pack_gguf.py"))
        self.assertIn("--dflash", cmds[0])
        self.assertEqual(cmds[0][cmds[0].index("--dflash") + 1], str(d / self.DFLASH))
        self.assertEqual(cmds[0][cmds[0].index("--out") + 1], str(d))

    def test_the_step_does_not_convert_twice(self):
        d = self.dir / "dspark"
        d.mkdir()
        (d / "dspark.bin").write_bytes(b"\0")
        (d / "dspark.json").write_text("{}", encoding="utf-8")
        with patch.object(maya, "run", lambda *a, **k: self.fail("an already-converted drafter is not rebuilt")):
            self.assertTrue(maya.ds4_drafter_step(args(), d, maya.DS4_1214_QUANT, maya.DS4_1214))

    def test_1017_does_not_take_the_dflash_branch(self):
        """model defaults to 1017: ds4_drafter_step routes nowhere near the 1214 dflash converter (the wiring's only
        new branch is taken for DS4_1214 alone), so 1017's own drafter path is untouched."""
        d = self.dir / "dspark"
        d.mkdir()
        (d / "dspark.bin").write_bytes(b"\0")
        (d / "dspark.json").write_text("{}", encoding="utf-8")
        with patch.object(maya, "ds4_1214_drafter_step",
                          lambda *a, **k: self.fail("1017 must not take the 1214 dflash branch")):
            self.assertTrue(maya.ds4_drafter_step(args(), d))


if __name__ == "__main__":
    unittest.main()
