"""serve/test_savings.py - the sidebar's "Saved": each request's tokens counted per model (new prompt, prompt reused
from the cache, output), kept across starts, and priced at the model's own API (DeepSeek's peak hours at twice its
price) - against the mock engine, no GPU.  And the prices themselves: the shipped table of data/api-prices.json, the
OpenRouter list fetched once a day on a background thread when the user turns live_prices on (off by default: a
default install dials nothing, ever), and the precedence the page's own prices > OpenRouter > shipped > built-ins.
urllib is mocked throughout: nothing here touches the network; the OpenRouter answer is
serve/testdata/openrouter-models-sample.json, a real response cut to our models.  And P1: a release refresh of
data/api-prices.json (tools/refresh_prices.py) changes no test here - the shipped table is read as a table (which
families, which ids, which regexes), its figures are only ever looked up from the one source or counted from the
fixed figures of serve/testdata/api-prices-fixture.json.

    python -m unittest serve.test_savings -v
"""
from __future__ import annotations

import calendar
import json
import os
import re
import shutil
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import savings as SV  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
UTC = lambda *a: calendar.timegm((*a, 0, 0, 0))   # noqa: E731  (year, month, day, hour, minute, second)
TUE_OFF, TUE_PEAK, SAT = UTC(2026, 10, 27, 12, 0, 0), UTC(2026, 10, 27, 2, 30, 0), UTC(2026, 10, 31, 2, 30, 0)
SAMPLE_TEXT = (ROOT / "serve" / "testdata" / "openrouter-models-sample.json").read_text(encoding="utf-8")   # a real OpenRouter answer
FIXTURE = ROOT / "serve" / "testdata" / "api-prices-fixture.json"    # (fixed figures: refresh never touches this file)
REAL_OPEN = urllib.request.urlopen    # (the test's own client, kept out of the way of tests that patch urlopen)


def answered(text=None):
    r = mock.MagicMock()
    r.__enter__.return_value.read.return_value = (SAMPLE_TEXT if text is None else text).encode()
    return r


class Prices(unittest.TestCase):
    def test_references(self):
        """What no refresh of the shipped figures may change (P1: the figures are looked up from the one source,
        never re-told here): which family a model name resolves to - every quant of it - and the regexes' play
        around the family set, plus the shape of it: the two flat APIs carry no peak factor, DeepSeek's carries one."""
        for name, api in (("deepseek-v4.1-flash", "DeepSeek"), ("glm-5.3-flash", "Z.ai"),
                          ("minimax-m3.1-flash", "MiniMax"), ("MiniMax-M3.1-Flash", "MiniMax"),
                          ("hy4-flash", "Tencent"), ("Hy4-Flash", "Tencent"), ("tencent/Hy4-flash", "Tencent"),
                          ("hy4_flash", "Tencent"), ("Hy4-Flash-Maya-GGUF", "Tencent"),
                          ("Qwen3.8-Flash-Next-UD-Q4_K_XL", "Qwen"),          # (every quant: the family's API)
                          ("Inkling-2-Mini-UD-Q4_K_XL", "Thinking Machines"),
                          ("NemoChonk-Nano-95B-A7B", "Mistral"),              # (one family, two geometries: both
                          ("NemoChonk-Flash-422B-A24B", "Mistral")):          #  priced (PLAN-nc-n1-7-setup.md)
            self.assertEqual((SV.reference(name) or {}).get("api"), api, name)
        for flat in ("minimax-m3.1-flash", "hy4-flash"):              # (MiniMax's and Tencent's: flat, no peak hours)
            self.assertIsNone(SV.reference(flat).get("peak"), flat)
        self.assertEqual(SV.reference("deepseek-v4.1-flash").get("peak"), 2.0)   # (the one API with peak hours)
        for name in ("why4-flash", "hy4", "hy4-pro", "qwen3.9-flash", "inkling-3-mini", "nemochonk"):
            self.assertIsNone(SV.reference(name), name)

    def test_openrouter_ids(self):
        """One source (P1): the built-ins ARE data/api-prices.json (serve/savings.py reads it at import), so there is
        no second copy to keep in step; what a refresh must not change is the family set.  The shipped file checks
        out, no family is listed twice, and ids stay as written (the live fetch and tools/refresh_prices.py map
        by these)."""
        doc = SV.load_price_file(SV.ROOT / "data" / SV.PRICE_FILE)
        self.assertIsNotNone(doc)
        by_id = {p["openrouter"]: (name, p) for name, p in doc["prices"].items()}
        self.assertEqual(len(by_id), len(doc["prices"]))                # (no family listed twice)
        self.assertEqual(SV.REFERENCES, list(doc["prices"].values()))   # (the built-ins: that file, read at import)
        self.assertEqual({p["openrouter"] for p in SV.REFERENCES},
                         {"deepseek/deepseek-v4.1-flash-1017", "z-ai/glm-5.3-flash", "minimax/minimax-m3.1-flash",
                          "tencent/hy4-flash", "qwen/qwen3.8-flash", "thinkingmachines/inkling-2-mini",
                          "qwen/qwen4-35b-a3b", "inclusionai/ling-3.2-air", "baidu/ernie-5.5-flash-preview",
                          "mistralai/mistral-5-nano", "mistralai/mistral-5-flash"})

    def test_peak_hours(self):
        self.assertTrue(SV.deepseek_peak(TUE_PEAK))
        self.assertFalse(SV.deepseek_peak(TUE_OFF))
        self.assertFalse(SV.deepseek_peak(SAT))                       # (weekends: off-peak all day)
        self.assertTrue(SV.deepseek_peak(UTC(2026, 10, 27, 9, 59, 0)))
        self.assertFalse(SV.deepseek_peak(UTC(2026, 10, 27, 10, 0, 0)))

    def test_cost(self):
        # FreeToken's "This launch": 2.8M in + 118K out at V4 Flash's $0.14 / $0.28 = $0.43; here the cached part is
        # priced as an API bills it, and DeepSeek's peak hours at its entry's factor.  The expectation is the entry's
        # own figures (the one source, P1): the arithmetic is what is tested, not the November 2026 numbers.
        b = SV.zero()
        b["base"].update(input=1_000_000, cached=10_000_000, output=1_000_000)
        ds = SV.reference("deepseek-v4.1-flash")
        want = ds["input"] + 10 * ds["cached"] + ds["output"]
        self.assertAlmostEqual(SV.cost(b, ds), want)
        b["peak"].update(input=1_000_000)
        self.assertAlmostEqual(SV.cost(b, ds), want + ds["peak"] * ds["input"])
        self.assertIsNone(SV.cost(b, None))


class OfferedFamilies(unittest.TestCase):
    """P1: every family the setup offers (saguaro.py's FAMILIES) serves model names that resolve - through
    PriceBook.reference, the path the Saved line takes - to exactly one entry of data/api-prices.json, its
    own and no other's, so the Saved line is right out of the box.  The names are read from the setup's own
    constants, the qfn catalog (tools/qfn/download.json) and the two model-host families' catalogs
    (tools/nemochonk/models.json, tools/glimmer/models.json): a rename there fails here until the price file
    follows.  Qwen4-35B-A3B is not in FAMILIES (an agent model the manager runs) but the plan prices it too;
    CYBER-FROST-3.8-PS, the qfn family's third-party fine-tune quant, is pinned unpriced on purpose - no
    source lists an API price for it and a price is never invented (REPORT-p1-pricing-defaults.md) - and so
    is Muse Glimmer (the price table has no source for it; it counts tokens only)."""

    def served(self):
        """(family -> the model names the setup's configs serve it under), from the setup's own constants."""
        import saguaro as maya                          # (importing the setup script is clean: no side effects)
        qfn = json.loads((ROOT / "tools" / "qfn" / "download.json").read_text(encoding="utf-8"))
        nc = json.loads((ROOT / "tools" / "nemochonk" / "models.json").read_text(encoding="utf-8"))
        gl = json.loads((ROOT / "tools" / "glimmer" / "models.json").read_text(encoding="utf-8"))
        names = {"glm": [maya.MODEL_NAME],
                 "deepseek": [maya.DS4_MODEL_NAME, maya.DS4_ABL_MODEL_NAME],
                 "minimax": [maya.MM3_MODEL_NAME],
                 "qfn": [q["name"] for k, q in qfn["quants"].items() if k != "cyber-frost-q5_k_m"],
                 "hy4": [maya.HY4_MODEL_NAME],
                 "ling": [maya.LING_MODEL_NAME],
                 "ik2": [maya.IK2_MODEL_NAME],
                 "ernie": [maya.ERNIE_MODEL_NAME],
                 "qwen4": [maya.Q4F.model(k)["name"] for k in maya.Q4F.released()],  # (a setup family since 1.2.9)
                 # (the two model-host families, registered in FAMILIES by setup-nc-gl-offer: NemoChonk serves
                 #  its two geometries' catalog names - each resolves to its own price entry below; Muse Glimmer
                 #  serves its catalog name, unpriced on purpose)
                 "nemochonk": [nc["models"]["nano"]["name"], nc["models"]["flash"]["name"]],
                 "glimmer": [gl["name"]]}
        return maya, qfn, names

    def test_every_offered_family_resolves_to_exactly_its_own_entry(self):
        doc = SV.load_price_file(ROOT / "data" / SV.PRICE_FILE)
        self.assertIsNotNone(doc)
        book = SV.PriceBook(None, ROOT / "data" / SV.PRICE_FILE)    # (no folder: no live cache; live off: no fetch)
        maya, qfn, names = self.served()
        self.assertEqual(set(names), set(maya.FAMILIES))            # (every offered family is in the table)
        # (family -> the price file's entry its names resolve to: every offered family has one - P1 gave ling
        #  and ernie theirs a source behind it, the REPORT's table has each figure's URL and date.  NemoChonk's
        #  two geometries have two entries each - the block below resolves them from the family's own catalog;
        #  Muse Glimmer has no entry - no source lists an API price for it, and a price is never invented:
        #  the assertion below pins it unpriced, as CYBER-FROST-3.8-PS is)
        own = {"glm": "glm-5.3-flash", "deepseek": "deepseek-v4.1-flash", "minimax": "minimax-m3.1-flash",
               "qfn": "qwen3.8-flash", "hy4": "hy4-flash", "ik2": "inkling-2-mini",
               "ling": "ling-3.2-air", "ernie": "ernie-5.5-flash-preview", "qwen4": "qwen4-35b-a3b"}
        for fam, entry in own.items():
            for name in names[fam]:
                fits = [n for n, p in doc["prices"].items() if re.search(p["match"], name, re.I)]
                self.assertEqual(fits, [entry], f"{fam}: {name}")   # (exactly one entry's match fits it)
                ref = book.reference(name)
                self.assertIsNotNone(ref, name)
                self.assertEqual(ref["openrouter"], doc["prices"][entry]["openrouter"], name)
        # (Qwen4-35B-A3B: the agent model, not in FAMILIES - the plan prices it too; the match fits the bare
        #  name in either case)
        for name in ("Qwen4-35B-A3B", "qwen4-35b-a3b"):
            self.assertEqual([n for n, p in doc["prices"].items() if re.search(p["match"], name, re.I)],
                             ["qwen4-35b-a3b"], name)
            self.assertEqual((book.reference(name) or {}).get("openrouter"), "qwen/qwen4-35b-a3b", name)
        # (Muse Glimmer: unpriced on purpose - no source lists an API price for it, and a price is never
        #  invented; its served name fits no entry's match and resolves to nothing, so the Saved line counts
        #  its tokens only, as it does CYBER-FROST-3.8-PS's)
        gl_name = names["glimmer"][0]
        self.assertEqual([n for n, p in doc["prices"].items() if re.search(p["match"], gl_name, re.I)], [],
                         gl_name)
        self.assertIsNone(book.reference(gl_name), gl_name)
        # (NemoChonk Nano / Flash: one family, two geometries - the plan prices both (PLAN-nc-n1-7-setup.md;
        #  OpenRouter's list of 2026-12-20 prices mistral-5-nano at 0.042/0.005/0.12 and mistral-5-flash at
        #  0.084/0.01/0.24 per 1M).  setup-nc-gl-offer registered the family in FAMILIES, and the names the
        #  configs serve are the family's own catalog's: each geometry's name - the catalog's, the published
        #  name with "-Preview", and a quant-suffixed one - resolves to exactly its own entry and no other's)
        nc = json.loads((ROOT / "tools" / "nemochonk" / "models.json").read_text(encoding="utf-8"))
        for mkey, entry in (("nano", "nemochonk-nano"), ("flash", "nemochonk-flash")):
            name = nc["models"][mkey]["name"]
            for n in (name, name + "-Preview", name + "-UD-Q4_K_XL"):
                fits = [n2 for n2, p in doc["prices"].items() if re.search(p["match"], n, re.I)]
                self.assertEqual(fits, [entry], f"nemochonk/{mkey}: {n}")
                self.assertEqual((book.reference(n) or {}).get("openrouter"),
                                 doc["prices"][entry]["openrouter"], n)
        # (CYBER-FROST-3.8-PS: Blackfrost-AI's fine-tune of Qwen3.8-Flash-Next, served under its own name -
        #  no source lists an API price for it, so it counts tokens only; widening the qwen regex to fit it
        #  must be a deliberate change here)
        cyber = qfn["quants"]["cyber-frost-q5_k_m"]["name"]
        self.assertEqual(cyber, "CYBER-FROST-3.8-PS")
        self.assertIsNone(book.reference(cyber), cyber)


class Counting(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / SV.FILE
        # (P1: these ledgers price with the fixed fixture, not the file a release refreshes - the arithmetic below
        # stays true whichever figures data/api-prices.json carries on the day the release cuts)
        self.book = SV.PriceBook(self.path.parent, FIXTURE)

    def tearDown(self):
        self.tmp.cleanup()

    def test_kept_across_starts_and_per_model(self):
        a = SV.Ledger(self.path, "maya-gguf-q8.json", "deepseek-v4.1-flash", "UD-Q8_K_XL", prices=self.book)
        a.add(1_000_000, 900_000, 500_000, now=TUE_OFF)
        a.add(1_000_000, 0, 0, now=TUE_PEAK)
        a.flush()                                             # (PLAN-disk-stall-writes: the count's file write is the
        self.assertAlmostEqual(a.summary()["usd"], 0.1 * 0.15 + 0.9 * 0.003 + 0.5 * 0.60 + 0.30, places=6)
        b = SV.Ledger(self.path, "maya-maya-m.json", "glm-5.3-flash", "Maya-M", prices=self.book)  # (another starts)
        self.assertEqual(b.summary()["start_usd"], 0.0)
        b.add(2_000_000, 1_000_000, 100_000, now=TUE_PEAK)                         # (no peak price for GLM)
        b.flush()
        glm = 0.15 + 0.03 + 0.05
        r = b.report()
        self.assertAlmostEqual(r["usd"], a.summary()["usd"] + glm, places=6)
        self.assertEqual([m["key"] for m in r["models"]], ["maya-maya-m.json", "maya-gguf-q8.json"])  # (running first)
        self.assertEqual(r["models"][1]["tokens"], {"input": 1_100_000, "cached": 900_000, "output": 500_000, "requests": 2})
        self.assertAlmostEqual(r["start"]["usd"], glm, places=6)
        self.assertEqual({p["model"] for p in r["prices"]}, {"deepseek-v4.1-flash", "glm-5.3-flash"})
        a.close()
        b.close()

    def test_hy4_flash_is_priced(self):
        # (the sidebar shows Saved only for a priced model: Hy4-flash had none, so its line never showed)
        h = SV.Ledger(self.path, "maya-hy4.json", "hy4-flash", "hy4", prices=self.book)
        h.add(1_000_000, 400_000, 100_000, now=TUE_PEAK)              # (Tencent has no peak hours: the base price)
        s = h.summary()
        self.assertTrue(s["priced"])
        self.assertAlmostEqual(s["start_usd"], 0.6 * 0.035 + 0.4 * 0.0015 + 0.1 * 0.1405, places=6)
        self.assertEqual(h.report()["prices"][0]["api"], "Tencent")
        h.close()

    def test_reused_never_above_the_prompt_and_unknown_models(self):
        q = SV.Ledger(self.path, "x.json", "no-such-model-9000", prices=self.book)
        q.add(100, 500, 10)
        self.assertEqual(q.report()["models"][0]["tokens"]["cached"], 100)
        self.assertEqual(q.summary(), {"usd": 0.0, "start_usd": 0.0, "priced": False})
        q.close()

    def test_reset(self):
        a = SV.Ledger(self.path, "maya-maya-m.json", "glm-5.3-flash", prices=self.book)
        a.add(1_000_000, 0, 0)
        a.set_price("glm-5.3-flash", {"input": 1, "cached": 0.1, "output": 2})
        a.reset()
        b = SV.Ledger(self.path, "maya-maya-m.json", "glm-5.3-flash", prices=self.book)
        self.assertEqual(b.summary()["usd"], 0.0)
        self.assertEqual(b.ref["input"], 1.0)                          # (the page's prices stay)

    def test_own_prices_count_every_total_again(self):
        a = SV.Ledger(self.path, "maya-gguf-q8.json", "deepseek-v4.1-flash", prices=self.book)
        a.add(1_000_000, 0, 1_000_000, now=TUE_OFF)
        self.assertAlmostEqual(a.summary()["usd"], 0.75, places=6)
        a.set_price("deepseek-v4.1-flash", {"input": 0.30, "cached": 0.006, "output": 1.20})
        self.assertAlmostEqual(a.summary()["usd"], 1.50, places=6)
        p = SV.Ledger(self.path, "maya-gguf-q8.json", "deepseek-v4.1-flash", prices=self.book).price_list()[0]  # (file)
        self.assertEqual((p["custom"], p["input"], p["peak"], p["default"]["input"]), (True, 0.30, 2.0, 0.15))
        a.set_price("deepseek-v4.1-flash", None)                        # (back to the built-in ones)
        self.assertAlmostEqual(a.summary()["usd"], 0.75, places=6)
        # a model without a built-in price can get one; nonsense is refused with nothing changed
        q = SV.Ledger(self.path, "maya-q.json", "no-such-model-9000", prices=self.book)
        q.add(2_000_000, 0, 0)
        self.assertIsNone(q.price("no-such-model-9000"))               # (unpriced until the page gives it one)
        q.set_price("no-such-model-9000", {"input": 0.5, "cached": 0.05, "output": 1})
        self.assertAlmostEqual(q.report()["start"]["usd"], 1.0, places=6)
        for bad in ({"input": -1, "cached": 0, "output": 0}, {"input": "1", "cached": 0, "output": 0}, {"input": 1},
                    {"input": 1, "cached": 0, "output": 0, "peak": 0.5}):
            with self.assertRaises(ValueError, msg=bad):
                a.set_price("deepseek-v4.1-flash", bad)
        self.assertFalse(a.price_list()[0]["custom"])


class LedgerPath(unittest.TestCase):
    def test_default_is_the_install_state_file(self):
        # (U2: one fixed state file per install - var/state/, the folder install_state keeps the models' own state
        # under - not beside the config: a model set up twice keeps one total, and migrate() folds the old places)
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(SV, "ROOT", Path(d)):
                self.assertEqual(SV.ledger_path(Path("/a/b/run.json"), {}), Path(d) / "var" / "state" / SV.FILE)
                self.assertEqual(SV.state_path(), Path(d) / "var" / "state" / SV.FILE)
        self.assertEqual(SV.state_path(Path("/x")), Path("/x") / "var" / "state" / SV.FILE)

    def test_entry_key_is_the_model_and_quant(self):
        self.assertEqual(SV.entry_key("glm-5.3-flash", "Maya-M"), "glm-5.3-flash|Maya-M")
        self.assertEqual(SV.entry_key("glm-5.3-flash"), "glm-5.3-flash")     # (a model without a quant: its name)

    def test_env_names_the_file_and_off_keeps_none(self):
        self.assertEqual(SV.ledger_path(Path("/a/b/run.json"), {"SAGUARO_SAVINGS_PATH": "/w/s.json"}), Path("/w/s.json"))
        for v in ("off", "OFF", "none"):
            self.assertIsNone(SV.ledger_path(Path("/a/b/run.json"), {"SAGUARO_SAVINGS_PATH": v}))

    def test_a_failed_save_is_logged_once(self):
        import io
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "afile").write_text("x")          # (_save makes the state folder itself: a folder that cannot
            led = SV.Ledger(Path(d) / "afile" / "no-such-folder" / SV.FILE, "k.json", "m")   #  be made is a file)
            out = io.StringIO()
            with redirect_stdout(out):
                for _ in range(3):
                    led.add(10, 0, 5)
                led.close()          # (PLAN-disk-stall-writes: the count's write is the writer thread's - the stop's)
            self.assertEqual(out.getvalue().count("could not save"), 1)


class OneLedgerPerInstall(unittest.TestCase):
    """U2: the install's ONE ledger (var/state/token-savings.json), its entries keyed by model + quant, and the start's
    migration of the ledgers in the older places (beside the running config, configs/, the install root) - the owner's
    "store that file outside the path ... so we don't lose it anymore", done in the tool."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.book = SV.PriceBook(self.root / "var" / "state", FIXTURE)
        self.state = self.root / "var" / "state" / SV.FILE

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def bands(**kw):
        b = SV.zero()
        for name, counts in kw.items():
            b[name].update({"input": counts[0], "cached": counts[1], "output": counts[2],
                            "requests": 1 if any(counts) else 0})
        return b

    def old_file(self, path, models, **top):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"since": 1.0, "models": models, **top}), encoding="utf-8")
        return path

    def test_a_renamed_config_keeps_its_totals(self):
        # (the owner's split: a hand config in configs/ and the setup's config at the install root - one model +
        # quant between them, the old entry keyed by the old config's file name)
        old = self.old_file(self.root / "configs" / SV.FILE, {
            "qwen4-hand.json": {"since": 1.0, "model": "qwen4-35b-a3b", "quant": "UD-Q4_K_XL",
                                "bands": self.bands(base=(1000, 0, 500))}})
        with mock.patch.object(SV, "ROOT", self.root):
            moved = SV.migrate(self.state, self.root / "saguaro-qwen4.json", "qwen4-35b-a3b", "UD-Q4_K_XL")
        self.assertEqual(moved, [old])
        self.assertFalse(old.exists())
        self.assertTrue(Path(str(old) + ".migrated").is_file())        # (kept, never folded twice)
        key = SV.entry_key("qwen4-35b-a3b", "UD-Q4_K_XL")
        led = SV.Ledger(self.state, key, "qwen4-35b-a3b", "UD-Q4_K_XL", prices=self.book)
        me = led.doc["models"][key]
        self.assertEqual(SV.tokens(me["bands"]), {"input": 1000, "cached": 0, "output": 500, "requests": 1})
        self.assertEqual(me["since"], 1.0)

    def test_migrated_entries_keep_their_model_so_they_stay_priced(self):
        # (1.3.3's migrate() copied only the name fields: every entry but the running model's lost "model", priced None -
        # a Mac's $5.90 of saved value read $0.00004; 12-06)
        self.old_file(self.root / "configs" / SV.FILE, {
            "glm.json": {"since": 1.0, "model": "glm-5.3-flash", "quant": "Maya-M", "bands": self.bands(base=(1000, 0, 500))},
            "ds4.json": {"since": 1.0, "model": "deepseek-v4.1-flash", "quant": "UD-Q8_K_XL",
                         "bands": self.bands(base=(2000, 0, 0))}})
        with mock.patch.object(SV, "ROOT", self.root):
            SV.migrate(self.state, self.root / "saguaro-qwen4.json", "qwen4-35b-a3b", "UD-Q4_K_XL")
        led = SV.Ledger(self.state, SV.entry_key("qwen4-35b-a3b", "UD-Q4_K_XL"), "qwen4-35b-a3b", "UD-Q4_K_XL",
                        prices=self.book)
        for key, model in ((SV.entry_key("glm-5.3-flash", "Maya-M"), "glm-5.3-flash"),
                           (SV.entry_key("deepseek-v4.1-flash", "UD-Q8_K_XL"), "deepseek-v4.1-flash")):
            self.assertEqual(led.doc["models"][key]["model"], model)

    def test_an_already_migrated_entry_without_model_is_priced_by_its_key(self):
        self.assertEqual(SV.entry_model("glm-5.3-flash|Maya-M", {}), "glm-5.3-flash")
        self.assertEqual(SV.entry_model("qwen4-35b-a3b", {}), "qwen4-35b-a3b")
        self.assertEqual(SV.entry_model("x|y", {"model": "glm-5.3-flash"}), "glm-5.3-flash")

    def test_two_configs_share_one_ledger(self):
        a = SV.Ledger(self.state, SV.entry_key("glm-5.3-flash", "Maya-M"), "glm-5.3-flash", "Maya-M", prices=self.book)
        a.add(1000, 0, 500, now=TUE_OFF)
        a.flush()                     # (the count's file write is the writer thread's; the next start reads the file)
        b = SV.Ledger(self.state, SV.entry_key("deepseek-v4.1-flash", "UD-Q8_K_XL"),
                      "deepseek-v4.1-flash", "UD-Q8_K_XL", prices=self.book)
        b.add(2000, 0, 0, now=TUE_OFF)
        b.flush()
        c = SV.Ledger(self.state, SV.entry_key("glm-5.3-flash", "Maya-M"), "glm-5.3-flash", "Maya-M", prices=self.book)
        self.assertEqual(set(c.doc["models"]), {SV.entry_key("glm-5.3-flash", "Maya-M"),
                                                SV.entry_key("deepseek-v4.1-flash", "UD-Q8_K_XL")})
        self.assertEqual(SV.tokens(c.doc["models"][SV.entry_key("glm-5.3-flash", "Maya-M")]["bands"])["output"], 500)
        self.assertEqual(SV.tokens(c.doc["models"][SV.entry_key("deepseek-v4.1-flash", "UD-Q8_K_XL")]["bands"])["input"], 2000)

    def test_migration_from_both_old_places(self):
        # (beside the running config, configs/ and the install root: all folded into the one state file, all kept
        # as *.migrated; the same model in two of them sums, another model's entry keeps its own key)
        beside = self.old_file(self.root / "run-dir" / SV.FILE, {
            "maya-old.json": {"since": 1.0, "model": "glm-5.3-flash", "quant": "Maya-M",
                              "bands": self.bands(base=(10, 0, 5))}})
        cfgs = self.old_file(self.root / "configs" / SV.FILE, {
            "maya-x.json": {"since": 0.5, "model": "glm-5.3-flash", "quant": "Maya-M",
                            "bands": self.bands(base=(20, 0, 0))}})
        rootf = self.old_file(self.root / SV.FILE, {
            "maya-other.json": {"since": 2.0, "model": "deepseek-v4.1-flash", "quant": "UD-Q8_K_XL",
                                "bands": self.bands(base=(30, 0, 0))}})
        with mock.patch.object(SV, "ROOT", self.root):
            moved = SV.migrate(self.state, self.root / "run-dir" / "saguaro-glm.json", "glm-5.3-flash", "Maya-M")
        self.assertEqual(sorted(map(str, moved)), sorted(map(str, (beside, cfgs, rootf))))
        for p in (beside, cfgs, rootf):
            self.assertFalse(p.exists())
            self.assertTrue(Path(str(p) + ".migrated").is_file())
        led = SV.Ledger(self.state, SV.entry_key("glm-5.3-flash", "Maya-M"), "glm-5.3-flash", "Maya-M", prices=self.book)
        glm = led.doc["models"][SV.entry_key("glm-5.3-flash", "Maya-M")]
        self.assertEqual(SV.tokens(glm["bands"]), {"input": 30, "cached": 0, "output": 5, "requests": 2})
        self.assertEqual(glm["since"], 0.5)                              # (the earliest `since` kept)
        ds = led.doc["models"][SV.entry_key("deepseek-v4.1-flash", "UD-Q8_K_XL")]
        self.assertEqual(SV.tokens(ds["bands"])["input"], 30)

    def test_a_second_install_keeps_its_own(self):
        # (production and its beta: the state file is per install - var/state/, as var/models/ is - so neither
        # install's counts are the other's)
        beta = self.root / "saguaro-beta"
        self.assertEqual(SV.state_path(self.root), self.state)
        self.assertEqual(SV.state_path(beta), beta / "var" / "state" / SV.FILE)
        a = SV.Ledger(SV.state_path(self.root), SV.entry_key("glm-5.3-flash", "Maya-M"), "glm-5.3-flash",
                      "Maya-M", prices=self.book)
        a.add(1000, 0, 0, now=TUE_OFF)
        a.flush()                     # (the count's file write is the writer thread's; a2's start reads the file)
        b = SV.Ledger(SV.state_path(beta), SV.entry_key("glm-5.3-flash", "Maya-M"), "glm-5.3-flash",
                      "Maya-M", prices=self.book)
        self.assertEqual(SV.tokens(b.doc["models"][SV.entry_key("glm-5.3-flash", "Maya-M")]["bands"])["input"], 0)
        a2 = SV.Ledger(SV.state_path(self.root), SV.entry_key("glm-5.3-flash", "Maya-M"), "glm-5.3-flash",
                       "Maya-M", prices=self.book)
        self.assertEqual(SV.tokens(a2.doc["models"][SV.entry_key("glm-5.3-flash", "Maya-M")]["bands"])["input"], 1000)

    def test_the_live_prices_cache_and_the_saved_switch_move(self):
        old = self.old_file(self.root / "configs" / SV.FILE, {}, live_prices=True,
                            prices={"glm-5.3-flash": {"input": 1.0, "cached": 0.5, "output": 2.0}})
        (self.root / "configs" / SV.LIVE_FILE).write_text('{"fetched": 1}', encoding="utf-8")
        with mock.patch.object(SV, "ROOT", self.root):
            moved = SV.migrate(self.state, self.root / "configs" / "saguaro-glm.json", "glm-5.3-flash", "Maya-M")
        self.assertEqual(moved, [old])
        self.assertTrue((self.root / "var" / "state" / SV.LIVE_FILE).is_file())     # (the cache moved beside the file)
        self.assertFalse((self.root / "configs" / SV.LIVE_FILE).exists())
        self.assertIs(SV.saved_live(self.state), True)               # (the supervised switch: the start reads it back)
        led = SV.Ledger(self.state, SV.entry_key("glm-5.3-flash", "Maya-M"), "glm-5.3-flash", "Maya-M", prices=self.book)
        self.assertEqual(led.doc["prices"]["glm-5.3-flash"]["input"], 1.0)   # (the page's prices came too)
        with mock.patch.object(SV, "ROOT", self.root):
            self.assertEqual(SV.migrate(self.state, self.root / "configs" / "saguaro-glm.json",
                                        "glm-5.3-flash", "Maya-M"), [])   # (nothing left to fold: the old files are
                                                                          #  *.migrated now, and a second start is a no-op)

    def test_the_starts_wiring_migrates_then_reads(self):
        """The start's own block (serve/server.py's main calls savings.open_ledger - the review's LOW 2): the
        install's one state file (ledger_path), the older places folded in BEFORE the Ledger reads them (migrate),
        the entry keyed by model + quant (entry_key), and the moved cache and saved switch what the start gets
        (F7: env > config > the ledger)."""
        old = self.old_file(self.root / "configs" / SV.FILE, {
            "qwen4-hand.json": {"since": 1.0, "model": "qwen4-35b-a3b", "quant": "UD-Q4_K_XL",
                                "bands": self.bands(base=(1000, 0, 500))}}, live_prices=True)
        (self.root / "configs" / SV.LIVE_FILE).write_text('{"fetched": 1}', encoding="utf-8")
        with mock.patch.object(SV, "ROOT", self.root), \
                mock.patch.dict(os.environ, {"SAGUARO_SAVINGS_PATH": ""}):
            led = SV.open_ledger(self.root / "saguaro-qwen4.json", "qwen4-35b-a3b", "UD-Q4_K_XL",
                                 names=("Qwen4 35B A3B", "UD-Q4_K_XL"), supervised=True)
        self.assertFalse(old.exists())                               # (folded in, kept as *.migrated)
        self.assertTrue(Path(str(old) + ".migrated").is_file())
        key = SV.entry_key("qwen4-35b-a3b", "UD-Q4_K_XL")
        self.assertEqual((led.path, led.key), (self.state, key))     # (the one state file, the model + quant's key)
        me = led.doc["models"][key]
        self.assertEqual(SV.tokens(me["bands"]), {"input": 1000, "cached": 0, "output": 500, "requests": 1})
        self.assertEqual(me["since"], 1.0)                           # (the earliest `since` kept)
        self.assertEqual((me["name_pretty"], me["name_quant"]), ("Qwen4 35B A3B", "UD-Q4_K_XL"))
        self.assertTrue(led.book.live)                               # (the saved switch: the start reads it back)
        self.assertEqual(led.book.live_file, self.root / "var" / "state" / SV.LIVE_FILE)
        self.assertTrue(led.book.live_file.is_file())                # (the moved cache is the one the Ledger reads)
        self.assertIsNone(led.book.thread)                           # (the cache is fresh: no fetch thread, no network)

    def test_a_colliding_live_cache_is_kept_as_migrated(self):
        """NIT 3: the new location already has its own openrouter-prices.json: the old cache is kept as *.migrated
        instead of left beside the migrated ledger - the plan's "live-prices files move the same way" holds on the
        collision path too, and the new file's own cache is untouched."""
        old = self.old_file(self.root / "configs" / SV.FILE, {})
        (self.root / "configs" / SV.LIVE_FILE).write_text('{"old": 1}', encoding="utf-8")
        (self.root / "var" / "state").mkdir(parents=True, exist_ok=True)
        (self.root / "var" / "state" / SV.LIVE_FILE).write_text('{"new": 1}', encoding="utf-8")
        with mock.patch.object(SV, "ROOT", self.root):
            moved = SV.migrate(self.state, self.root / "configs" / "saguaro-glm.json", "glm-5.3-flash", "Maya-M")
        self.assertEqual(moved, [old])
        self.assertFalse((self.root / "configs" / SV.LIVE_FILE).exists())
        kept = self.root / "configs" / (SV.LIVE_FILE + ".migrated")
        self.assertTrue(kept.is_file())                              # (the old cache: kept, not left behind)
        self.assertEqual(kept.read_text(), '{"old": 1}')
        self.assertEqual((self.root / "var" / "state" / SV.LIVE_FILE).read_text(), '{"new": 1}')   # (untouched)
        self.assertTrue(Path(str(old) + ".migrated").is_file())      # (the ledger itself migrates as always)

    def test_an_existing_archive_survives(self):
        """NIT 4: a token-savings.json reappearing at a path already migrated (restored from a backup, re-created
        by an older server): the earlier *.migrated archive survives - the reappearing file's copy is kept under a
        numbered suffix instead of silently replacing it (the counts were always safe in the state file)."""
        old = self.old_file(self.root / "configs" / SV.FILE, {
            "maya-old.json": {"since": 1.0, "model": "glm-5.3-flash", "quant": "Maya-M",
                              "bands": self.bands(base=(7, 0, 0))}})
        earlier = Path(str(old) + ".migrated")
        earlier.write_text('{"earlier": 1}', encoding="utf-8")
        with mock.patch.object(SV, "ROOT", self.root):
            moved = SV.migrate(self.state, self.root / "configs" / "saguaro-glm.json", "glm-5.3-flash", "Maya-M")
        self.assertEqual(moved, [old])
        self.assertEqual(earlier.read_text(), '{"earlier": 1}')      # (the earlier archive: untouched)
        numbered = Path(str(old) + ".migrated.1")
        self.assertTrue(numbered.is_file())                          # (the reappearing ledger: kept beside it)
        self.assertEqual(json.loads(numbered.read_text())["models"]["maya-old.json"]["bands"]["base"]["input"], 7)
        key = SV.entry_key("glm-5.3-flash", "Maya-M")                # (and the fold still happened)
        self.assertEqual(SV.tokens(json.loads(self.state.read_text())["models"][key]["bands"])["input"], 7)

    def test_off_migrates_nothing(self):
        old = self.old_file(self.root / SV.FILE, {"maya-x.json": {"since": 1.0, "bands": self.bands(base=(5, 0, 0))}})
        with mock.patch.object(SV, "ROOT", self.root):
            self.assertEqual(SV.migrate(None, self.root / "saguaro-glm.json", "glm-5.3-flash", "Maya-M"), [])
        self.assertTrue(old.is_file())                               # (SAGUARO_SAVINGS_PATH "off": no file, no moving)


class Page(unittest.TestCase):
    """A request through the server is counted; /metrics carries the sidebar's line, /api/savings the breakdown."""

    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "</think>\n\nhello", max_context=32768), tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="glm-5.3-flash")
        self.tmp = tempfile.TemporaryDirectory()
        self.svc.savings = SV.Ledger(Path(self.tmp.name) / SV.FILE, "maya-maya-m.json", "glm-5.3-flash", "Maya-M",
                                     prices=SV.PriceBook(Path(self.tmp.name), FIXTURE))   # (fixed figures: P1)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.svc.savings.close()      # (PLAN-disk-stall-writes: the count's writer thread ends with the test)
        self.tmp.cleanup()

    def req(self, method, path, body=None, headers=None):
        h = {"Content-Type": "application/json"} if body is not None else {}
        h.update(headers or {})
        r = urllib.request.Request(self.base + path, method=method, headers=h,
                                   data=json.dumps(body).encode() if body is not None else None)
        try:
            with REAL_OPEN(r, timeout=30) as resp:      # (REAL_OPEN: a test may patch urlopen to fake OpenRouter)
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_a_request_is_counted(self):
        s, b = self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(s, 200)
        s, r = self.req("GET", "/api/savings")
        t = r["models"][0]["tokens"]
        self.assertEqual((t["requests"], t["input"], t["output"]),
                         (1, b["usage"]["prompt_tokens"], b["usage"]["completion_tokens"]))
        self.assertGreater(r["usd"], 0)
        s, m = self.req("GET", "/metrics")
        self.assertEqual((m["savings"]["usd"], m["savings"]["priced"]), (r["usd"], True))
        self.assertIsNone(m["live"]["prompt_reused"])                     # (the Monitor's Context bar: idle now)
        self.svc.savings.flush()                                          # (the count's file write is the writer's)
        self.assertTrue(json.loads((Path(self.tmp.name) / SV.FILE).read_text())["models"]["maya-maya-m.json"])

    def test_prices_from_the_page(self):
        self.svc.savings.add(1_000_000, 0, 0)
        s, r = self.req("POST", "/api/savings/prices", {"model": "glm-5.3-flash",
                                                        "price": {"input": 1, "cached": 0.1, "output": 2}})
        self.assertEqual((s, r["usd"], r["price_list"][0]["custom"]), (200, 1.0, True))
        s, _ = self.req("POST", "/api/savings/prices", {"model": "glm-5.3-flash", "price": {"input": "x"}})
        self.assertEqual(s, 400)
        s, _ = self.req("POST", "/api/savings/prices", {"model": "glm-5.3-flash", "price": None},
                        {"Origin": "http://elsewhere.example"})
        self.assertEqual(s, 403)
        s, r = self.req("POST", "/api/savings/prices", {"model": "glm-5.3-flash", "price": None})
        self.assertEqual((s, r["usd"]), (200, 0.15))

    def test_reset_only_from_the_page(self):
        self.svc.savings.add(1_000_000, 0, 0)
        s, _ = self.req("POST", "/api/savings/reset", {}, {"Origin": "http://elsewhere.example"})
        self.assertEqual(s, 403)
        s, r = self.req("POST", "/api/savings/reset", {})
        self.assertEqual((s, r["usd"]), (200, 0.0))

    def test_the_live_switch_from_the_page(self):
        """POST /api/savings/live: the Settings switch (its own page only); the report answers with the new state;
        on starts the daily path - a mock answer here, never the network."""
        self.assertFalse(self.req("GET", "/api/savings")[1]["live"])            # (off by default)
        with mock.patch.object(SV.urllib.request, "urlopen", return_value=answered()) as net:
            s, r = self.req("POST", "/api/savings/live", {"live": True})
            self.assertEqual((s, r["live"]), (200, True))
            self.svc.savings.book.thread.join(10)
            net.assert_called_once()
            s, r = self.req("POST", "/api/savings/live", {"live": False})
            self.assertEqual((s, r["live"]), (200, False))
        s, _ = self.req("POST", "/api/savings/live", {"live": "yes"})
        self.assertEqual(s, 400)
        s, _ = self.req("POST", "/api/savings/live", {"live": True}, {"Origin": "http://elsewhere.example"})
        self.assertEqual(s, 403)

    def test_the_live_switch_refused_while_the_environment_says_no(self):
        """An explicit SAGUARO_LIVE_PRICES=0 wins at runtime too: the endpoint answers 400 with the reason, the
        setting stays off and the daily path never starts."""
        with mock.patch.dict(os.environ, {"SAGUARO_LIVE_PRICES": "0"}):
            s, b = self.req("POST", "/api/savings/live", {"live": True})
        self.assertEqual(s, 400)
        self.assertIn("SAGUARO_LIVE_PRICES", b["error"]["message"])
        self.assertFalse(self.req("GET", "/api/savings")[1]["live"])

    def test_the_live_switch_under_a_supervisor(self):
        """F7: under llama-swap POST /api/savings/live is no longer refused: it applies at once, the choice is kept
        in the savings ledger file (the run config stays the supervisor's), and a start reading it back keeps it.
        A config-owning ask is still refused, naming what it is and why."""
        cfg = Path(self.tmp.name) / "saguaro-glm.json"
        cfg.write_text(json.dumps({"model_name": "glm-5.3-flash"}))
        self.svc.savings = SV.Ledger(Path(self.tmp.name) / SV.FILE, "saguaro-glm.json", "glm-5.3-flash",
                                     prices=SV.PriceBook(Path(self.tmp.name), FIXTURE), config=cfg, supervised=True)
        self.svc.supervisor = "llama-swap"
        with mock.patch.object(SV.urllib.request, "urlopen", return_value=answered()) as net:
            s, r = self.req("POST", "/api/savings/live", {"live": True})
            self.assertEqual((s, r["live"]), (200, True))               # (no longer a 409: applied at once)
            self.svc.savings.book.thread.join(10)
            net.assert_called_once()                                    # (on starts the daily fetch right away)
        self.assertIs(json.loads((Path(self.tmp.name) / SV.FILE).read_text())["live_prices"], True)
        self.assertNotIn("live_prices", json.loads(cfg.read_text()))    # (the run config is the supervisor's)
        s, b = self.req("POST", "/api/port", {"port": 9999})
        self.assertEqual(s, 409)
        self.assertIn("/api/port", b["error"]["message"])               # (the refusal names what is refused)
        self.assertIn("llama-swap", b["error"]["message"])              # (and why: the supervisor owns it)


class PriceFiles(unittest.TestCase):
    """The shipped table: the page's own prices > data/api-prices.json > the built-ins.  A file that does not check
    out is ignored with one log line; nothing here fetches anything."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.repo_file = self.tmp / "api-prices.json"                # (in place of the checkout's data/api-prices.json)
        self.save = self.tmp / "savings"                             # (the ledger's folder)
        self.save.mkdir()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def text(as_of="2026-11", inp=0.99):
        return json.dumps({"as_of": as_of, "prices":
                           {"glm-5.3-flash": {"api": "Z.ai", "input": inp, "cached": 0.03, "output": 0.5}}})

    def ledger(self):
        return SV.Ledger(self.save / SV.FILE, "maya-maya-m.json", "glm-5.3-flash",
                         prices=SV.PriceBook(self.save, self.repo_file))

    def test_precedence_page_file_builtins(self):
        led = self.ledger()
        built_in = SV.reference("glm-5.3-flash")["input"]                       # (the one source's figure: P1)
        self.assertEqual(led.price("glm-5.3-flash")["input"], built_in)         # (no file yet: the built-ins count)
        self.repo_file.write_text(self.text())
        led = self.ledger()
        self.assertEqual(led.price("glm-5.3-flash")["input"], 0.99)             # (the file on disk beats the built-ins)
        self.assertEqual(led.report()["prices_as_of"], "2026-11")
        led.set_price("glm-5.3-flash", {"input": 0.5, "cached": 0.05, "output": 1})
        self.assertEqual(led.price("glm-5.3-flash")["input"], 0.5)              # (the page beats the file)
        led.set_price("glm-5.3-flash", None)
        self.assertEqual(led.price("glm-5.3-flash")["input"], 0.99)             # (back to the file's)

    def test_a_bad_price_file_is_ignored_with_one_log_line(self):
        import io
        from contextlib import redirect_stdout
        bad = ["{not json",
               json.dumps({"prices": {}}),                                        # (no as_of month)
               json.dumps({"as_of": "2026-11", "prices": {"glm-5.3-flash": {"input": 1, "cached": 0}}}),   # (no output)
               json.dumps({"as_of": "2026-11", "prices":
                          {"glm-5.3-flash": {"api": "Z.ai", "input": 1, "cached": 0, "output": 1, "match": "([("}}})]
        out = io.StringIO()
        for text in bad:
            self.repo_file.write_text(text)
            with redirect_stdout(out):
                led = self.ledger()
            self.assertEqual(led.price("glm-5.3-flash")["input"],
                             SV.reference("glm-5.3-flash")["input"], text)      # (the built-ins count: the one source)
        self.assertEqual(out.getvalue().count("ignored"), len(bad))


class OpenRouterPrices(unittest.TestCase):
    """The live prices: OpenRouter's public model list (no key; nothing about the user in the request), fetched at
    most once a day on a background thread when live_prices is on - off by default, so a default install dials
    nothing, ever.  The cache lies beside the count, with its fetch time; on any failure the cache or the shipped
    table counts, with one log line.  The answer here is the sample, never the network."""

    SAMPLE = json.loads(SAMPLE_TEXT)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.repo_file = self.tmp / "api-prices.json"                # (the shipped fallback, with prices of its own)
        self.save = self.tmp / "savings"                             # (the ledger's folder: the cache lives here too)
        self.save.mkdir()
        self.env = mock.patch.dict(os.environ, {"SAGUARO_LIVE_PRICES": ""})     # (nothing ambient: the config decides)
        self.env.start()

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def text(as_of="2026-11", inp=0.99):
        return json.dumps({"as_of": as_of, "prices":
                           {"glm-5.3-flash": {"api": "Z.ai", "input": inp, "cached": 0.03, "output": 0.5}}})

    def ledger(self, live=False, config=None):
        return SV.Ledger(self.save / SV.FILE, "maya-maya-m.json", "glm-5.3-flash",
                         prices=SV.PriceBook(self.save, self.repo_file, live=live), config=config, live=live)

    def write_cache(self, doc, fetched):
        (self.save / SV.LIVE_FILE).write_text(json.dumps({"fetched": fetched, "as_of": doc["as_of"],
                                                          "prices": doc["prices"]}))
        os.utime(self.save / SV.LIVE_FILE, (fetched, fetched))

    def test_per_million_converts_the_per_token_string_exactly(self):
        self.assertEqual(SV.per_million("0.000000075"), 0.075)        # (float(...) * 1e6 would give 0.07500000000000001)
        self.assertEqual(SV.per_million("0.0000001405"), 0.1405)
        self.assertEqual(SV.per_million(" 0.0000000015 "), 0.0015)
        self.assertEqual(SV.per_million("0"), 0.0)
        for bad in ("-", "free", "", None, "0.0000001x"):
            with self.assertRaises(ValueError, msg=str(bad)):
                SV.per_million(bad)

    def test_the_sample_parses_and_maps_every_family(self):
        doc, why = SV.parse_openrouter(json.dumps(self.SAMPLE), SV.price_families(None))   # (the built-in families)
        self.assertIsNone(why)
        self.assertEqual({k: (v["input"], v["cached"], v["output"]) for k, v in doc["prices"].items()},
                         {"DeepSeek": (0.15, 0.003, 0.6), "Z.ai": (0.15, 0.03, 0.5),
                          "MiniMax": (0.075, 0.0075, 0.3), "Tencent": (0.035, 0.0015, 0.1405),
                          "Qwen": (0.15, 0.016, 0.47), "Thinking Machines": (0.075, 0.015, 0.3)})
        # (a family the shipped file does not name is keyed by the built-in's api name, which its match regex does
        # not fit: the peak factor still has to come through - the price shown is the one the shipped table gives)
        self.assertEqual(doc["prices"]["DeepSeek"]["peak"], 2.0)
        self.assertIsNone(doc["prices"]["Z.ai"].get("peak"))
        # with the shipped file read, the families carry the file's names (and its DeepSeek peak factor stays)
        fam = SV.price_families(SV.parse_price_file((ROOT / "data" / SV.PRICE_FILE).read_text(encoding="utf-8"))[0])
        doc, why = SV.parse_openrouter(json.dumps(self.SAMPLE), fam)
        self.assertIsNone(why)
        self.assertEqual({k: (v["input"], v["cached"], v["output"]) for k, v in doc["prices"].items()},
                         {"deepseek-v4.1-flash": (0.15, 0.003, 0.6), "glm-5.3-flash": (0.15, 0.03, 0.5),
                          "minimax-m3.1-flash": (0.075, 0.0075, 0.3), "hy4-flash": (0.035, 0.0015, 0.1405),
                          "qwen3.8-flash": (0.15, 0.016, 0.47), "inkling-2-mini": (0.075, 0.015, 0.3)})
        self.assertEqual(doc["prices"]["deepseek-v4.1-flash"]["peak"], 2.0)   # (peak hours stay ours: the list shows the base)
        listed = {m["id"] for m in self.SAMPLE["data"]}               # (a family OpenRouter does not list yet keeps
        self.assertEqual({v["openrouter"] for v in doc["prices"].values()},   #  its shipped figures: Qwen4-35B-A3B)
                         {r["openrouter"] for r in SV.REFERENCES if r["openrouter"] in listed})   # (the mapping, end to end)
        self.assertNotIn("qwen4-35b-a3b", doc["prices"])
        self.assertEqual(doc["as_of"], time.strftime("%Y-%m-%d", time.gmtime()))

    def test_deepseeks_peak_survives_a_shipped_file_that_cannot_be_read(self):
        """Live on with data/api-prices.json gone: the DeepSeek family is keyed by the built-in's api name, and the
        price counted is still the one the shipped table gives - peak hours and all."""
        import io
        from contextlib import redirect_stdout
        self.repo_file.write_text("{not json")                            # (the shipped file cannot be read)
        out = io.StringIO()
        with mock.patch.object(SV.urllib.request, "urlopen",
                               return_value=answered(json.dumps(self.SAMPLE))), redirect_stdout(out):
            led = SV.Ledger(self.save / SV.FILE, "maya-ds.json", "deepseek-v4.1-flash",
                            prices=SV.PriceBook(self.save, self.repo_file, live=True))
            led.book.thread.join(10)
        self.assertEqual(out.getvalue().count("ignored"), 1)               # (the one line for the broken file)
        ref = led.price("deepseek-v4.1-flash")
        self.assertEqual((ref["input"], ref["output"]), (0.15, 0.60))      # (OpenRouter's, from the sample)
        self.assertEqual(ref["peak"], 2.0)                                 # (the shipped table's peak factor stays)
        led.add(1_000_000, 0, 0, now=TUE_PEAK)
        self.assertAlmostEqual(led.summary()["start_usd"], 2 * 0.15, places=6)   # (peak hours: counted twice)
        led.close()

    def test_a_list_that_holds_none_of_ours_is_refused(self):
        doc, why = SV.parse_openrouter(json.dumps({"data": [{"id": "other/thing", "pricing": {}}]}),
                                       SV.price_families(None))
        self.assertIsNone(doc)
        self.assertIn("none of our models", why)

    def test_off_by_default_nothing_is_ever_fetched(self):
        self.repo_file.write_text(self.text())
        led = self.ledger()                                            # (the default: no live_prices anywhere)
        with mock.patch.object(SV.urllib.request, "urlopen") as net:
            led.add(1_000_000, 0, 0)
            rep = led.report()
            led.report()
        net.assert_not_called()
        self.assertFalse(rep["live"])
        self.assertEqual(rep["prices_source"]["from"], "built-in")     # (the Savings line: built-in prices, <release>)
        self.assertEqual(rep["prices_source"]["release"], (ROOT / "VERSION").read_text().strip())
        self.assertEqual(led.price("glm-5.3-flash")["input"], 0.99)    # (the shipped table counts)
        led.close()

    def test_on_fetches_once_a_day_on_a_thread_and_caches_with_its_time(self):
        self.repo_file.write_text(self.text("2026-10", 0.10))
        with mock.patch.object(SV.urllib.request, "urlopen",
                               return_value=answered(json.dumps(self.SAMPLE))) as net:
            led = self.ledger(live=True)                               # (the start: the cache is older, so fetch)
            self.assertIsNotNone(led.book.thread)                      # ... on a thread: the start did not wait
            led.book.thread.join(10)
            self.assertEqual(led.price("glm-5.3-flash")["input"], 0.15)    # (OpenRouter's beat the shipped table)
            self.assertEqual(led.price("Qwen3.8-Flash-Next-UD-Q4_K_XL")["output"], 0.47)
            self.assertEqual(led.price("Inkling-2-Mini-UD-Q4_K_XL")["input"], 0.075)
            rep = led.report()                                         # (the page asks again: not a second fetch)
        net.assert_called_once()
        self.assertRegex(net.call_args[0][0].full_url, r"^https://openrouter\.ai/api/v1/models$")
        self.assertTrue(rep["live"])
        self.assertEqual(rep["prices_source"]["from"], "openrouter")   # (the Savings line: OpenRouter, <date>)
        today = time.strftime("%Y-%m-%d", time.gmtime())
        self.assertEqual(rep["prices_source"]["date"], today)
        self.assertEqual(rep["prices_as_of"], today)
        cached = json.loads((self.save / SV.LIVE_FILE).read_text())    # (cached beside the count, with its fetch time)
        self.assertAlmostEqual(cached["fetched"], time.time(), delta=30)
        self.assertEqual(cached["as_of"], today)
        led2 = SV.Ledger(self.save / SV.FILE, "maya-maya-m.json", "glm-5.3-flash",
                         prices=SV.PriceBook(self.save, self.repo_file, live=True))
        self.assertIsNone(led2.book.thread)                            # (a start with a fresh cache dials nothing)
        self.assertEqual(led2.price("glm-5.3-flash")["input"], 0.15)   # ... and counts from the cache

    def test_a_day_old_cache_is_refetched_at_the_start(self):
        old = time.time() - 2 * 86400
        doc, _ = SV.parse_openrouter(json.dumps(self.SAMPLE), SV.price_families(None), old)
        self.write_cache(doc, old)
        self.repo_file.write_text(self.text())
        with mock.patch.object(SV.urllib.request, "urlopen",
                               return_value=answered(json.dumps(self.SAMPLE))) as net:
            led = self.ledger(live=True)
            self.assertIsNotNone(led.book.thread)
            led.book.thread.join(10)
        net.assert_called_once()

    def test_a_network_failure_keeps_the_cache_and_logs_one_line(self):
        import io
        from contextlib import redirect_stdout
        doc, _ = SV.parse_openrouter(json.dumps(self.SAMPLE), SV.price_families(None), time.time() - 86400)
        self.write_cache(doc, time.time() - 86400)                     # (yesterday's fetch; a new day: fetch again)
        self.repo_file.write_text(self.text())
        out = io.StringIO()
        with mock.patch.object(SV.urllib.request, "urlopen", side_effect=OSError("offline")), redirect_stdout(out):
            led = self.ledger(live=True)
            led.book.thread.join(10)
        self.assertEqual(out.getvalue().count("the OpenRouter prices did not come"), 1)
        self.assertEqual(led.price("glm-5.3-flash")["input"], 0.15)    # (yesterday's cache goes on counting)
        self.assertEqual(led.report()["prices_source"]["from"], "openrouter")
        self.assertIn("offline", led.book.error)

    def test_a_failure_without_a_cache_keeps_the_shipped_table(self):
        import io
        from contextlib import redirect_stdout
        self.repo_file.write_text(self.text())
        out = io.StringIO()
        with mock.patch.object(SV.urllib.request, "urlopen", side_effect=urllib.error.URLError("no route")), \
                redirect_stdout(out):
            led = self.ledger(live=True)
            led.book.thread.join(10)
        self.assertEqual(out.getvalue().count("the OpenRouter prices did not come"), 1)
        self.assertEqual(led.price("glm-5.3-flash")["input"], 0.99)    # (the shipped table)
        self.assertEqual(led.report()["prices_source"]["from"], "built-in")
        self.assertFalse((self.save / SV.LIVE_FILE).exists())          # (nothing was cached)

    def test_a_junk_answer_is_refused_with_one_log_line_and_not_cached(self):
        import io
        from contextlib import redirect_stdout
        self.repo_file.write_text(self.text())
        out = io.StringIO()
        with mock.patch.object(SV.urllib.request, "urlopen",
                               return_value=answered("<html>not the model list</html>")), redirect_stdout(out):
            led = self.ledger(live=True)
            led.book.thread.join(10)
            rep = led.report()
        self.assertEqual(out.getvalue().count("the OpenRouter prices did not come"), 1)
        self.assertEqual(led.price("glm-5.3-flash")["input"], 0.99)    # (the shipped table still counts)
        self.assertEqual(rep["prices_source"]["from"], "built-in")
        self.assertFalse((self.save / SV.LIVE_FILE).exists())

    def test_turning_it_off_leaves_only_the_shipped_table(self):
        doc, _ = SV.parse_openrouter(json.dumps(self.SAMPLE), SV.price_families(None))
        self.write_cache(doc, time.time())                             # (a fresh cache from an on spell)
        self.repo_file.write_text(self.text())
        with mock.patch.object(SV.urllib.request, "urlopen") as net:
            led = self.ledger(live=True)
            self.assertEqual(led.price("glm-5.3-flash")["input"], 0.15)
            led.set_live(False)
            self.assertEqual(led.price("glm-5.3-flash")["input"], 0.99)    # (shipped table only)
            rep = led.report()
        net.assert_not_called()
        self.assertEqual(rep["prices_source"]["from"], "built-in")

    def test_the_setting_and_its_priority(self):
        self.assertFalse(SV.live_enabled(None, {}))                            # (off by default: nothing leaves the box)
        self.assertIsNone(SV.env_live({}))                                     # (says nothing: the config decides)
        self.assertIs(SV.env_live({"SAGUARO_LIVE_PRICES": "0"}), False)
        self.assertIs(SV.env_live({"SAGUARO_LIVE_PRICES": "on"}), True)
        self.assertFalse(SV.live_enabled(True, {"SAGUARO_LIVE_PRICES": "0"}))  # (the env beats the run config)
        self.assertTrue(SV.live_enabled(False, {"SAGUARO_LIVE_PRICES": "1"}))
        self.assertTrue(SV.live_enabled(True, {"SAGUARO_LIVE_PRICES": ""}))    # (empty: the config decides)
        self.assertTrue(SV.live_enabled(True, {}))
        cfg = self.tmp / "maya-maya-m.json"
        cfg.write_text(json.dumps({"model_name": "glm-5.3-flash"}))
        led = self.ledger(config=cfg)
        self.assertFalse(led.book.live)
        with mock.patch.object(SV.urllib.request, "urlopen",
                               return_value=answered(json.dumps(self.SAMPLE))) as net:
            led.set_live(True)                                                 # (the Settings switch)
            self.assertTrue(led.book.live)
            self.assertEqual(json.loads(cfg.read_text())["live_prices"], True) # (saved: the next start keeps it)
            self.assertIsNotNone(led.book.thread)                              # (and the daily path starts at once)
            led.book.thread.join(10)
            led.set_live(False)
            self.assertEqual(json.loads(cfg.read_text())["live_prices"], False)
            led.book.start()
        net.assert_called_once()                                               # (the off spell dials nothing after)

    def test_the_off_start_touches_nothing_of_the_live_cache(self):
        """A default (off) start does not read the live cache at all: a corrupt leftover says nothing, and the
        page turning the setting on reads it back - a fresh one counts at once, with no fetch."""
        import io
        from contextlib import redirect_stdout
        (self.save / SV.LIVE_FILE).write_text("{not the cache")             # (a corrupt leftover from an on spell)
        out = io.StringIO()
        with redirect_stdout(out):
            led = self.ledger()                                             # (off, the default)
        self.assertEqual(out.getvalue(), "")                                 # (no "price cache ... ignored" line)
        self.assertIsNone(led.book.live_doc)
        self.write_cache({"as_of": "2026-11-25", "prices":
                          {"glm-5.3-flash": {"input": 0.2, "cached": 0.02, "output": 0.6}}}, time.time())
        with mock.patch.object(SV.urllib.request, "urlopen") as net:
            led.set_live(True)                                               # (the page's switch: the cache reads back)
            led.report()
            self.assertEqual(led.price("glm-5.3-flash")["input"], 0.2)       # (the on spell's fetch counts again)
        net.assert_not_called()                                              # (a fresh cache: nothing dialled yet)
        self.assertEqual(led.report()["prices_source"]["from"], "openrouter")

    def test_the_environment_beats_the_switch_while_running(self):
        """SAGUARO_LIVE_PRICES=0 is not only the start's answer: the page's switch cannot override it either, and a
        refused request starts no fetch and writes nothing; an env that agrees with the page works as before."""
        cfg = self.tmp / "maya-maya-m.json"
        cfg.write_text(json.dumps({"model_name": "glm-5.3-flash"}))
        led = self.ledger(config=cfg)
        with mock.patch.dict(os.environ, {"SAGUARO_LIVE_PRICES": "0"}), \
                mock.patch.object(SV.urllib.request, "urlopen") as net:
            with self.assertRaises(ValueError, msg="the env says no, the switch says yes"):
                led.set_live(True)                                             # (the explicit env "no" wins at runtime)
            self.assertFalse(led.book.live)
            self.assertNotIn("live_prices", json.loads(cfg.read_text()))       # (the run config untouched)
            net.assert_not_called()
        with mock.patch.dict(os.environ, {"SAGUARO_LIVE_PRICES": "1"}), \
                mock.patch.object(SV.urllib.request, "urlopen", return_value=answered()) as net:
            led.set_live(True)                                                 # (env and page agree: it works)
            led.book.thread.join(10)
            with self.assertRaises(ValueError, msg="the env says yes, the switch says no"):
                led.set_live(False)                                            # (and the same the other way)
            self.assertTrue(led.book.live)
        self.assertTrue(json.loads(cfg.read_text())["live_prices"])            # (saved while they agreed)
        net.assert_called_once()                                               # (one fetch; the refused one dialled nothing)

    def test_a_page_turns_it_on_through_the_server(self):
        """POST /api/savings/live: the Settings switch, its own page only; the report answers with the new state."""
        cfg = self.tmp / "maya-maya-m.json"
        cfg.write_text(json.dumps({"model_name": "glm-5.3-flash"}))
        led = self.ledger(config=cfg)
        self.assertFalse(led.report()["live"])
        with mock.patch.object(SV.urllib.request, "urlopen",
                               return_value=answered(json.dumps(self.SAMPLE))):
            led.set_live(True)
            led.book.thread.join(10)
            rep = led.report()
        self.assertTrue(rep["live"])
        self.assertEqual(rep["prices_source"]["from"], "openrouter")


class SupervisedLive(unittest.TestCase):
    """F7: under a supervisor (llama-swap) the run configs are its own, so the Settings switch's choice is kept in
    the savings ledger file - the server's own - and read back at the start behind the environment and the config.
    Without a supervisor the run config keeps the choice, as before (test_the_setting_and_its_priority).  The
    OpenRouter answer is the sample, never the network."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.repo_file = self.tmp / "api-prices.json"                # (the shipped fallback, with prices of its own)
        self.save = self.tmp / "savings"                             # (the ledger's folder: the cache lives here too)
        self.save.mkdir()
        self.cfg = self.tmp / "saguaro-glm.json"
        self.cfg.write_text(json.dumps({"model_name": "glm-5.3-flash"}))
        self.env = mock.patch.dict(os.environ, {"SAGUARO_LIVE_PRICES": ""})   # (nothing ambient: the start decides)
        self.env.start()

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def ledger(self, supervised=True, live=False):
        return SV.Ledger(self.save / SV.FILE, "saguaro-glm.json", "glm-5.3-flash",
                         prices=SV.PriceBook(self.save, self.repo_file, live=live), config=self.cfg,
                         live=live, supervised=supervised)

    def test_supervised_the_choice_goes_to_the_ledger_file_not_the_config(self):
        led = self.ledger()
        with mock.patch.object(SV.urllib.request, "urlopen", return_value=answered()) as net:
            led.set_live(True)                                       # (the page's switch)
            self.assertTrue(led.book.live)
            self.assertIsNotNone(led.book.thread)                    # (on starts the daily fetch right away)
            led.book.thread.join(10)
            net.assert_called_once()
            doc = json.loads((self.save / SV.FILE).read_text())
            self.assertIs(doc["live_prices"], True)                  # (kept in the count file the server writes)
            self.assertIn("saguaro-glm.json", doc["models"])
        self.assertNotIn("live_prices", json.loads(self.cfg.read_text()))   # (the run config is the supervisor's)

    def test_the_choice_survives_a_restart(self):
        led = self.ledger()
        with mock.patch.object(SV.urllib.request, "urlopen", return_value=answered()):
            led.set_live(True)
            led.book.thread.join(10)                                 # (the fetch cached itself beside the count)
        # (the next start: live = the environment > the run config > the ledger's saved choice)
        led2 = self.ledger(live=SV.live_enabled(None, saved=SV.saved_live(self.save / SV.FILE)))
        self.assertTrue(led2.book.live)
        self.assertIsNone(led2.book.thread)                          # (the fresh cache: nothing dialled at the start)
        self.assertNotIn("live_prices", json.loads(self.cfg.read_text()))
        with mock.patch.object(SV.urllib.request, "urlopen") as net:
            led2.set_live(False)
            self.assertIs(json.loads((self.save / SV.FILE).read_text())["live_prices"], False)
            self.assertNotIn("live_prices", json.loads(self.cfg.read_text()))
        net.assert_not_called()                                      # (the off spell dials nothing)

    def test_the_environment_and_the_config_still_beat_the_saved_choice(self):
        (self.save / SV.FILE).write_text(json.dumps({"live_prices": True, "models": {}}))
        self.assertIs(SV.saved_live(self.save / SV.FILE), True)
        self.assertTrue(SV.live_enabled(None, saved=True))                                # (the saved choice answers)
        self.assertFalse(SV.live_enabled(False, saved=True))                              # (the config's "no" beats it)
        self.assertFalse(SV.live_enabled(None, {"SAGUARO_LIVE_PRICES": "0"}, saved=True)) # (the env beats all)
        self.assertTrue(SV.live_enabled(None, {"SAGUARO_LIVE_PRICES": "1"}, saved=False))
        (self.save / SV.FILE).write_text("{not json")
        self.assertIsNone(SV.saved_live(self.save / SV.FILE))                             # (unreadable: says nothing)
        (self.save / SV.FILE).write_text(json.dumps({"live_prices": "yes"}))
        self.assertIsNone(SV.saved_live(self.save / SV.FILE))                             # (not a bool: says nothing)
        self.assertIsNone(SV.saved_live(self.tmp / "no-such.json"))
        self.assertIsNone(SV.saved_live(None))                                            # (SAGUARO_SAVINGS_PATH off)

    def test_reset_keeps_the_saved_choice(self):
        led = self.ledger()
        with mock.patch.object(SV.urllib.request, "urlopen", return_value=answered()):
            led.set_live(True)
            led.book.thread.join(10)
            led.reset()
        doc = json.loads((self.save / SV.FILE).read_text())
        self.assertIs(doc["live_prices"], True)                          # (a setting, not a count: it stays)
        self.assertEqual(doc["models"]["saguaro-glm.json"]["bands"]["base"]["requests"], 0)


if __name__ == "__main__":
    unittest.main()


class RenamedConfigs(unittest.TestCase):
    """C122 renamed maya-<x>.json to saguaro-<x>.json without moving the ledger's entry (and an older rename had left
    maya-maya-<x>.json): a start under the new name folds the older names' counts into it, once."""

    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / SV.FILE

    def tearDown(self):
        self.tmp.cleanup()

    def test_older_names_fold_into_the_new_one(self):
        band = lambda i, o, n: {"base": {"input": i, "cached": 0, "output": o, "requests": n},
                                "peak": {"input": 0, "cached": 0, "output": 0, "requests": 0}}
        doc = {"since": 100.0, "prices": {}, "models": {
            "maya-maya-l-hip.json": {"since": 100.0, "model": "glm-5.3-flash", "bands": band(10, 1, 1)},
            "maya-l-hip.json": {"since": 200.0, "model": "glm-5.3-flash", "bands": band(29328, 1204, 13)},
            "saguaro-l-hip.json": {"since": 300.0, "model": "glm-5.3-flash", "bands": band(21512, 320, 8)},
            "maya-s-v2-iq2_xxs-hip.json": {"since": 150.0, "model": "glm-5.3-flash", "bands": band(5, 5, 1)},
            "maya-other.json": {"since": 120.0, "model": "another-model", "bands": band(7, 7, 1)}}}
        self.path.write_text(json.dumps(doc), encoding="utf-8")
        SV.Ledger(self.path, "saguaro-l-hip.json", "glm-5.3-flash", "Maya-L")
        m = json.loads(self.path.read_text(encoding="utf-8"))["models"]
        self.assertNotIn("maya-l-hip.json", m)
        self.assertNotIn("maya-maya-l-hip.json", m)
        self.assertEqual(m["saguaro-l-hip.json"]["bands"]["base"],
                         {"input": 10 + 29328 + 21512, "cached": 0, "output": 1 + 1204 + 320, "requests": 22})
        self.assertEqual(m["saguaro-l-hip.json"]["since"], 100.0)          # (the earliest)
        self.assertIn("maya-s-v2-iq2_xxs-hip.json", m)                    # (another config of the same model: kept)
        self.assertIn("maya-other.json", m)

    def test_a_second_start_changes_nothing(self):
        self.path.write_text(json.dumps({"since": 1.0, "prices": {}, "models": {
            "maya-l-hip.json": {"since": 1.0, "model": "glm-5.3-flash", "bands": {"base": {"input": 5}}}}}), encoding="utf-8")
        SV.Ledger(self.path, "saguaro-l-hip.json", "glm-5.3-flash")
        first = self.path.read_text(encoding="utf-8")
        SV.Ledger(self.path, "saguaro-l-hip.json", "glm-5.3-flash")
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["models"]["saguaro-l-hip.json"]["bands"]["base"]["input"], 5)
        self.assertEqual(json.loads(first)["models"].keys(), json.loads(self.path.read_text(encoding="utf-8"))["models"].keys())
