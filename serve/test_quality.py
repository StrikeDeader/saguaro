"""serve/test_quality.py - the "Speed and accuracy" page (PLAN-settings-quality-page-1 item 3;
PLAN-settings-quality-page-2 item 4: the numbers come from data/setting-measurements.json): what
GET /api/quality answers against the mock engine (the catalog's rows, the measurements joined by setting,
this server's values from the run config's "settings" block, the schema's defaults where the block leaves
a key out, the card class the telemetry reads, and the two ways a file can fail to load), serve/quality.py's
card-class mapping, and the page's own module in Node the way serve.test_dashboard runs them - skipped
without it.  The temp config lives under scratch/ (the worktree's own task space), never outside it.

    python3 -m unittest serve.test_quality -v
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import quality  # noqa: E402
import setting_measurements as SM  # noqa: E402  (the measurements file's schema - the rows' fields)
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402
from serve.test_conv_titles_ui import RENDER  # noqa: E402
from serve.test_dashboard import PAGE_STUBS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# every string a rendered tree carries (a vnode's text sits in its props; functions and refs are passed
# over) - the same walk serve/test_dashboard.py's WALK runs
STRS = """
const strs = (v, out = []) => {
  if (typeof v === "string") out.push(v);
  else if (Array.isArray(v)) v.forEach((x) => strs(x, out));
  else if (v && typeof v === "object") {
    if ("type" in v && "props" in v) strs(v.props, out);
    else for (const k in v) strs(v[k], out);
  }
  return out;
};
"""

# the page's answer for a P40 box, as GET /api/quality shapes it: p40_expert set off in the config's
# block, turbo.level.drop set to 3, the rest at the schema's defaults; p40_expert's measurements in the
# file's order (a T4 row before the P40 row - the page must put this server's card class first), and
# turbo.level.drop's measured on a class this server does not have (the page must say so)
PAYLOAD = """
const payload = {card_class: "sm_61", table_error: null, measurements_error: null, settings: [
  {key: "p40_expert", kind: "rounding", doc: "The register expert kernels add the same terms in another order.",
   default: true, value: false, set: true, where: 'the config\\'s "settings" block ("p40_expert")',
   measured: [
     {setting: "p40_expert", value: "on", model: "Qwen4", quant: "not measured", card_class: "sm_75",
      label: "Tesla T4 (sm_75)", speed: "+4 %", workload: "decode", kl: "not measured",
      kl_floor: "not measured", top1: "not measured", date: "not measured", who: "us",
      source: "docs/X.md, a row"},
     {setting: "p40_expert", value: "off", model: "Qwen4 (Q5_K / Q6_K experts)", quant: "not measured",
      card_class: "sm_61", label: "Tesla P40 (sm_61)", speed: "off costs 14-22 % of decode",
      workload: "decode", kl: "not measured", kl_floor: "not measured", top1: "not measured",
      date: "not measured", who: "us (issue #34)", source: "CHANGELOG.md, Saguaro 1.4.0 section"}]},
  {key: "sm61_dense_mmq_skip", kind: "rounding", doc: "Tensor classes that stay on the FP16 route.",
   default: "", value: "", set: false, where: 'the config\\'s "settings" block ("sm61_dense_mmq_skip")',
   measured: []},
  {key: "turbo.available", kind: "turbo", doc: "The model config makes Turbo available.",
   default: false, value: false, set: false, where: 'the config\\'s "settings" block ("turbo.available")',
   measured: []},
  {key: "turbo.level.drop", kind: "turbo", doc: "Drop the N lowest router weights per token.",
   default: 0, value: 3, set: true, where: 'the config\\'s "settings" block ("turbo.level.drop")',
   measured: [{setting: "turbo.level.drop", value: "3", model: "GLM-5.3-Flash Maya-L",
                quant: "not measured", card_class: "gfx1201", label: "RX 9070 XT (gfx1201)",
                speed: "+66 %", workload: "decode", kl: "0.192 on Maya-L", kl_floor: "not measured",
                top1: "not measured", date: "not measured", who: "us",
                source: "docs/DIVERGENCE.md, GLM entry 1", note: "measured at drop 3-of-8"}]},
]};
"""


class QualityAPI(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "</think>\n\nhello", max_context=32768)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.scratch = ROOT / "scratch" / "test_quality"
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.cfg = self.scratch / "maya-test.json"
        self.write_cfg({"exe": "strata", "args": ["--glm-pack", "/x/pack", "--max-context", "32768"],
                        "settings": {"p40_expert": False, "turbo": {"level": {"drop": 3}}}})
        self.svc.config_path = str(self.cfg)
        self.httpd = serve(self.svc, port=0)
        # (serve() starts the telemetry sampler; the mock server must not read this host's cards - the
        # endpoint stays deterministic and CPU-only.  The telemetry tests below set their own reader.)
        self.svc.telemetry = None
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        shutil.rmtree(self.scratch, ignore_errors=True)

    def write_cfg(self, cfg):
        self.cfg.write_text(json.dumps(cfg, indent=1))

    def get(self, path):
        r = urllib.request.Request(self.base + path)
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read()

    def test_the_answer_carries_the_table_and_this_server_s_values(self):
        code, j = self.get("/api/quality")
        self.assertEqual(code, 200)
        self.assertIsNone(j["card_class"])              # (the mock service has no telemetry to read)
        self.assertIsNone(j["table_error"])
        self.assertIsNone(j["measurements_error"])
        rows = {s["key"]: s for s in j["settings"]}
        self.assertEqual(sorted(rows), sorted(r["key"] for r in quality.load_table()))
        p40 = rows["p40_expert"]                        # (the config's block names it: off)
        self.assertEqual((p40["value"], p40["set"], p40["default"]), (False, True, True))
        self.assertIn('settings" block', p40["where"])
        self.assertEqual((rows["turbo.level.drop"]["value"], rows["turbo.level.drop"]["set"]), (3, True))
        self.assertEqual((rows["turbo.available"]["value"], rows["turbo.available"]["set"]), (False, False))
        self.assertEqual(rows["turbo.level.skip"]["value"], "off")     # (the block leaves them out)
        draft = rows["drafting"]
        self.assertEqual((draft["value"], draft["set"]), ("auto", False))
        self.assertIn("--drafting", draft["where"])     # (the schema's old forms ride the answer)
        self.assertEqual(rows["mtp"]["value"], True)
        self.assertIn('"mtp" at the top level', rows["mtp"]["where"])
        self.assertEqual(rows["sm61_dense_mmq_skip"]["value"], "")
        for s in j["settings"]:
            self.assertIn(s["kind"], ("rounding", "turbo"))
            self.assertTrue(s["doc"].strip())
            for m in s["measured"]:
                for field in SM.FIELDS:
                    self.assertTrue(str(m.get(field, "")).strip(), (s["key"], field))
                self.assertEqual(m["setting"], s["key"])
                self.assertIn(m["card_class"], SM.CARD_CLASSES)

    def test_a_config_without_a_settings_block_shows_every_default(self):
        self.write_cfg({"exe": "strata", "args": []})
        code, j = self.get("/api/quality")
        self.assertEqual(code, 200)
        self.assertTrue(j["settings"])
        for s in j["settings"]:
            self.assertFalse(s["set"], s["key"])
            self.assertEqual(s["value"], s["default"], s["key"])

    def test_the_measurements_are_joined_by_setting(self):
        code, j = self.get("/api/quality")
        self.assertEqual(code, 200)
        ship = quality.by_setting(quality.load_measurements())
        rows = {s["key"]: s for s in j["settings"]}
        for key, want in ship.items():
            self.assertEqual(len(rows[key]["measured"]), len(want), key)
        self.assertTrue(ship["p40_expert"])
        self.assertTrue(ship["turbo.level.drop"])
        for s in j["settings"]:                        # (a row a key has no measurement for is empty)
            for m in s["measured"]:
                self.assertEqual(m["setting"], s["key"])

    def test_a_table_that_cannot_be_read_answers_with_table_error(self):
        def broken(path=None):
            raise ValueError("broken on purpose")
        orig = quality.load_table
        quality.load_table = broken
        try:
            code, j = self.get("/api/quality")
        finally:
            quality.load_table = orig
        self.assertEqual(code, 200)
        self.assertEqual(j["table_error"], "broken on purpose")
        self.assertEqual(j["settings"], [])

    def test_a_measurements_file_that_cannot_be_read_leaves_the_settings_standing(self):
        def broken(path=None):
            raise ValueError("broken on purpose")
        orig = quality.load_measurements
        quality.load_measurements = broken
        try:
            code, j = self.get("/api/quality")
        finally:
            quality.load_measurements = orig
        self.assertEqual(code, 200)
        self.assertIsNone(j["table_error"])
        self.assertEqual(j["measurements_error"], "broken on purpose")
        self.assertTrue(j["settings"])
        for s in j["settings"]:
            self.assertEqual(s["measured"], [])

    def test_the_telemetry_s_card_names_become_the_card_class(self):
        self.svc.telemetry = type("Tel", (), {"snapshot": lambda self: {"static": {"gpu_name": "Tesla P40"}}})()
        code, j = self.get("/api/quality")
        self.assertEqual(code, 200)
        self.assertEqual(j["card_class"], "sm_61")

    def test_a_telemetry_that_cannot_be_read_leaves_the_card_class_null(self):
        def boom():
            raise OSError("no cards here")
        self.svc.telemetry = type("Tel", (), {"snapshot": boom})()
        code, j = self.get("/api/quality")
        self.assertEqual(code, 200)
        self.assertIsNone(j["card_class"])


class CardClass(unittest.TestCase):
    def test_the_classes_the_table_measures(self):
        self.assertEqual(quality.card_class_of("Tesla P40"), "sm_61")
        self.assertEqual(quality.card_class_of("NVIDIA Tesla P40 24GB"), "sm_61")
        self.assertEqual(quality.card_class_of("AMD Radeon RX 9070 XT"), "gfx1201")
        self.assertEqual(quality.card_class_of("Radeon AI PRO R9700"), "gfx1201")
        self.assertEqual(quality.card_class_of("Tesla T4"), "sm_75")
        self.assertEqual(quality.card_class_of("Tesla V100"), "sm_70")          # (Volta, not Ampere)
        self.assertEqual(quality.card_class_of("NVIDIA A100"), "sm_80")
        self.assertEqual(quality.card_class_of("NVIDIA H100"), "sm_90")
        self.assertEqual(quality.card_class_of("AMD Radeon RX 6800"), "gfx1030")  # (RDNA 2, not RDNA 3)
        self.assertEqual(quality.card_class_of("AMD Radeon RX 6900 XT"), "gfx1030")
        self.assertEqual(quality.card_class_of("AMD Radeon 780M"), "gfx1103")     # (not Strix Halo)
        self.assertEqual(quality.card_class_of("Apple M3 Max"), "metal")
        self.assertEqual(quality.card_class_of("Tesla P40 + Tesla T4"), "sm_61")  # (first card)
        self.assertIsNone(quality.card_class_of("NVIDIA RTX 4090"))
        self.assertIsNone(quality.card_class_of(None))
        self.assertIsNone(quality.card_class_of(""))

    def test_every_class_a_card_name_can_say_is_a_class_the_table_knows(self):
        for _pattern, label in quality.CLASS_PATTERNS:
            self.assertIn(label, SM.CARD_CLASSES)
        self.assertEqual(quality.card_label("sm_61"), "Tesla P40 (sm_61)")
        self.assertEqual(quality.card_label(None), "")


@unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
class QualityPage(unittest.TestCase):
    def node(self, body):
        (ROOT / "scratch").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "scratch") as d:
            p = Path(d) / "t.mjs"
            p.write_text(PAGE_STUBS + STRS + RENDER + PAYLOAD + body, encoding="utf-8")
            r = subprocess.run(["node", str(p), (ROOT / "serve" / "web").resolve().as_uri()],
                               capture_output=True, encoding="utf-8", timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_measured_first_puts_this_server_s_card_class_first(self):
        got = self.node("""
const qo = await import(web + "/quality.js");
const ms = payload.settings[0].measured;
console.log(JSON.stringify({
  here: qo.measuredFirst(ms, "sm_61").map((m) => m.card_class),
  elsewhere: qo.measuredFirst(ms, "gfx1201").map((m) => m.card_class),
  unknown: qo.measuredFirst(ms, null).map((m) => m.card_class),
  none: qo.measuredFirst([], "sm_61")}));""")
        self.assertEqual(got["here"], ["sm_61", "sm_75"])   # (the P40 row first)
        self.assertEqual(got["elsewhere"], ["sm_75", "sm_61"])  # (the file's order)
        self.assertEqual(got["unknown"], ["sm_75", "sm_61"])
        self.assertEqual(got["none"], [])

    def test_fmt_value_is_the_page_s_words(self):
        got = self.node("""
const qo = await import(web + "/quality.js");
console.log(JSON.stringify([qo.fmtValue(true), qo.fmtValue(false), qo.fmtValue("auto"), qo.fmtValue(""),
                            qo.fmtValue(0), qo.fmtValue(3), qo.fmtValue([1, 2]), qo.fmtValue(null)]));""")
        self.assertEqual(got, ["true", "false", '"auto"', '""', "0", "3", "1, 2", "not set"])

    def test_the_page_shows_the_table_values_and_measurements(self):
        got = self.node("""
const qo = await import(web + "/quality.js");
const {html, render} = await import(web + "/preact.js");
document.createElementNS = (ns, t) => el;
document.createTextNode = (s) => ({nodeType: 3, nodeValue: s, data: s});
globalThis.fetch = async () => ({ok: true, status: 200, json: async () => payload});
let tree;
const cap = () => { tree = qo.Quality(); return null; };
render(html`<${cap}/>`, el);
await new Promise((ok) => setTimeout(ok, 80));
const shown = renderAll(tree);                       // (the rows are function components: renderAll expands
console.log(JSON.stringify({shown, badges: (shown.match(/badge--warn/g) || []).length}));""")   #  their output)
        shown = got["shown"]
        self.assertIn("Speed and accuracy", shown)
        self.assertIn("This server's card class: sm_61", shown)
        self.assertIn("this server:", shown)                       # (the value the config's block holds)
        self.assertIn("<b>false</b>", shown)
        self.assertIn("(default)", shown)                          # (a key the block leaves out says so)
        self.assertIn("Default true.", shown)
        self.assertIn("the config's &quot;settings&quot; block (&quot;p40_expert&quot;)", shown)  # (where to set it)
        self.assertIn("not measured", shown)                       # (shown as such, in the KL field and the empty list)
        self.assertIn("not measured on your card (sm_61)", shown)  # (a setting measured on no P40 says so)
        self.assertIn("0.192 on Maya-L", shown)                    # (the measured KL)
        self.assertIn("measured at drop 3-of-8", shown)            # (the row's note)
        self.assertIn("Turbo (lossy)", shown)                      # (Turbo stands apart)
        self.assertLess(shown.index("Tesla P40 (sm_61) (this server)"), shown.index("Tesla T4 (sm_75) ·"))
        self.assertEqual(got["badges"], 1)                         # (the lossy mark rides turbo.level.drop
                                                                   #  alone - available is the mode's gate)

    def test_the_page_says_what_stands_in_when_the_ask_fails(self):
        got = self.node("""
const qo = await import(web + "/quality.js");
const {html, render} = await import(web + "/preact.js");
document.createElementNS = (ns, t) => el;
document.createTextNode = (s) => ({nodeType: 3, nodeValue: s, data: s});
globalThis.fetch = async () => { throw new Error("no"); };
let tree;
const cap = () => { tree = qo.Quality(); return null; };
render(html`<${cap}/>`, el);
await new Promise((ok) => setTimeout(ok, 80));
console.log(JSON.stringify({shown: strs(tree).join(" ")}));""")
        self.assertIn("unloaded - the next message loads it", got["shown"])


if __name__ == "__main__":
    unittest.main()