"""serve/test_qwen4_ui.py - a Qwen4 model in the server's naming and the web app: its config read as QFN's engine
(the batch driver) with its own name on /health and the Monitor (model_name_pretty / model_quant), the page's model
words ("Qwen4 35B A3B") and its thinking levels (Off / Low / High / XHigh, High the default) - not Qwen3.8's.

    python -m unittest serve.test_qwen4_ui
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from serve import models as M
from serve import server
from serve.test_new_engines_ui import NODE_STUBS

import maya_quants

ROOT = Path(__file__).resolve().parents[1]
CFG = {"exe": "/s/build/qfn/saguaro-qfn", "model_name": "Qwen4-35B-A3B-UD-Q4_K_XL", "args": ["--pack", "/m/pack"],
       "installer": {"family": "qfn", "engine": "saguaro-qfn", "qwen4_model": "35b-a3b", "qwen4_quant": "ud-q4_k_xl",
                     "quant": "UD-Q4_K_XL"}}


class Naming(unittest.TestCase):
    def test_config(self):
        self.assertEqual(server.engine_kind(CFG), "batch")
        self.assertEqual(maya_quants.family_of(CFG), "qfn")
        self.assertEqual(maya_quants.display_names(CFG), ("Qwen4 35B A3B", "UD-Q4_K_XL"))
        self.assertEqual(maya_quants.config_label(CFG), "Qwen4-35B-A3B · UD-Q4_K_XL")
        self.assertEqual(M.quant_label(CFG, Path("saguaro-qwen4-35b-a3b-ud-q4_k_xl.json")), "UD-Q4_K_XL")
        self.assertEqual(maya_quants.model_defaults(CFG)[1], "high")
        self.assertIn("qfn", server.LOAD_MILESTONES)                   # (its engine's load lines)

    def test_qwen4_configs_take_the_batch_driver(self):
        # saguaro-qfn and a 1.3.x config's saguaro-qfn-qwen4 speak QFN's batch lines (the latter by its arch)
        mac = {**CFG, "exe": "/s/build-metal/qfn/saguaro-qfn", "arch": "qwen4exp", "backend": "metal"}
        self.assertEqual(server.engine_kind(mac), "batch")
        cuda = {**CFG, "exe": "/s/build/qfn-qwen4/saguaro-qfn-qwen4", "arch": "qwen4exp"}
        self.assertEqual(server.engine_kind(cuda), "batch")
        self.assertEqual(server.engine_kind({**cuda, "arch": "glm5"}), "line")
        self.assertEqual(server.engine_kind({"exe": "C:/s/saguaro-qfn.exe"}), "batch")
        self.assertIsNone(server.engine_kind({"arch": "qwen4exp"}))

    def test_no_live_turbo_when_the_engine_says_turbo_0(self):
        tok = server.ByteTokenizer()
        from serve.frontend import ChatTemplate
        svc = server.Service(server.MockEngine(tok, "x", max_context=4096), tok,
                             ChatTemplate(server.ROOT / "serve/chat_template.jinja"))
        svc.engine_kind, svc.model_name_pretty, svc.turbo_path = "qfn", "Qwen4 35B A3B", None
        self.assertIsNone(svc.no_live_turbo())                       # (QFN's engine: Turbo as before)
        svc.engine.info = {"turbo": 0, "mtp": 3}                     # an INFO line with turbo=0 (the Mac's engine)
        self.assertEqual(svc.no_live_turbo(), "Qwen4 35B A3B")
        with self.assertRaises(ValueError) as e:
            svc.set_turbo_default({"drop": 2})
        self.assertIn("Qwen4 35B A3B's engine has none", str(e.exception))
        self.assertEqual(server.speculation_modes(svc.engine.info), ["MTP"])

    def test_keeps_a_cut_read_only_when_the_engine_says_so(self):
        cls = server._qfn_engine_class()
        e = object.__new__(cls)
        e.spawn, e.ready_words = ("/s/saguaro-qfn", []), ("stop",)   # QFN keeps it without the word
        self.assertTrue(e.keeps_stopped_read)
        e.spawn, e.ready_words = ("/s/saguaro-qfn-qwen4", []), ("stop",)   # (a 1.3.x config's name before its start moves it)
        self.assertTrue(e.keeps_stopped_read)
        e.spawn, e.ready_words = ("/s/another-engine", []), ("stop", "pause", "keepread")
        self.assertTrue(e.keeps_stopped_read)
        e.ready_words = ("stop",)                                     # another engine that does not say it: the read runs on
        self.assertFalse(e.keeps_stopped_read)


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class Page(unittest.TestCase):
    def node(self, body):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.mjs"
            p.write_text(NODE_STUBS + body, encoding="utf-8")
            r = subprocess.run(["node", str(p), (ROOT / "serve" / "web").resolve().as_uri()], capture_output=True,
                               encoding="utf-8", timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_levels_and_names(self):
        got = self.node("""
const st = await import(web + "/state.js"), lib = await import(web + "/lib.js");
const out = {};
for (const model of ["Qwen4-35B-A3B-UD-Q4_K_XL", "qwen4-27b", "qwen3.8-flash-next", "Qwen3.8-Flash-Next-UD-Q4_K_XL"]) {
  st.setFamily(model);
  out[model] = {family: st.familyOf(model), levels: st.LEVELS.map((l) => l.id), dflt: st.DEFAULTS.thinking,
                logo: (lib.modelLogo(model) || {}).src || null, name: lib.modelName(model)};
}
console.log(JSON.stringify(out));""")
        q4 = got["Qwen4-35B-A3B-UD-Q4_K_XL"]
        self.assertEqual((q4["family"], q4["levels"], q4["dflt"]), ("qwen4", ["none", "low", "high", "xhigh"], "high"))
        self.assertEqual(q4["logo"], "web/logo-qwen.svg")
        self.assertEqual(got["qwen4-27b"]["name"], "Qwen4 27B")
        self.assertEqual(got["qwen4-27b"]["family"], "qwen4")
        self.assertEqual(got["qwen3.8-flash-next"]["family"], "qfn")   # (Qwen3.8 keeps its three efforts)
        self.assertEqual(got["qwen3.8-flash-next"]["levels"], ["low", "medium", "xhigh"])
        self.assertEqual(got["qwen3.8-flash-next"]["name"], "Qwen3.8 Flash Next")


if __name__ == "__main__":
    unittest.main()
