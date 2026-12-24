"""CPU-only checks of the release step's sanity guard (P1): tools/refresh_prices.py refuses a fetch - printing,
writing nothing - when the list prices a model's output below its input (never shipped, --force or not) or moves a
figure by more than 5x unless --force says a human checked the list.  Nothing here touches the network: the model
list is an inline stand-in for OpenRouter's answer, in the shape serve/savings.py's parse_openrouter reads.

    python -m unittest discover -s tools -p test_refresh_prices.py
"""
import calendar
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                                   # (the tool sits beside this test: importable both ways)
import refresh_prices  # noqa: E402  (its own path insert puts the repo root, where serve lives, on the path)

# the shipped file as the guard sees it: two families, November 2026 figures (fixed here: the test's own fixture)
CUR = json.dumps({"as_of": "2026-11", "prices": {
    "glm-5.3-flash": {"api": "Z.ai", "openrouter": "z-ai/glm-5.3-flash", "match": "glm[-_.]?5\\.3[-_.]?flash",
                      "input": 0.15, "cached": 0.03, "output": 0.5},
    "deepseek-v4.1-flash": {"api": "DeepSeek", "openrouter": "deepseek/deepseek-v4.1-flash-1017",
                            "match": "deepseek[-_.]?v?4\\.1[-_.]?flash",
                            "input": 0.15, "cached": 0.003, "output": 0.6, "peak": 2.0}}}, indent=1)
DEC = calendar.timegm((2026, 12, 1, 12, 0, 0))                  # (a fixed fetch time: as_of becomes 2026-12)


def listed(prices):
    """OpenRouter's model list holding the families `prices` maps id -> (in, cached, out) per 1M tokens, as its
    per-token strings."""
    return json.dumps({"data": [{"id": oid, "pricing":
                                 {"prompt": f"{p[0] / 1e6:.12f}", "completion": f"{p[2] / 1e6:.12f}",
                                  "input_cache_read": f"{p[1] / 1e6:.12f}"}}
                                for oid, p in prices.items()]})


GLM_2026_12 = {"z-ai/glm-5.3-flash": (0.0356, 0.0035, 0.0815)}  # the December 2026 GLM entry: 6x down, a human look


class Guard(unittest.TestCase):
    def test_output_below_input_is_refused_force_or_not(self):
        lst = listed({"z-ai/glm-5.3-flash": (0.30, 0.01, 0.20)})          # out 0.20 below in 0.30
        for force in (False, True):
            with self.assertRaises(ValueError, msg=f"force={force}") as e:
                refresh_prices.refresh(CUR, lst, DEC, force)
            self.assertIn("the fetch is refused", str(e.exception))
            self.assertIn("output 0.2 below its input 0.3", str(e.exception))

    def test_a_move_over_5x_is_refused_without_force(self):
        lst = listed({"z-ai/glm-5.3-flash": (0.15, 0.03, 3.0)})           # output 0.5 -> 3.0: x6
        with self.assertRaises(ValueError) as e:
            refresh_prices.refresh(CUR, lst, DEC)
        self.assertIn("glm-5.3-flash output 0.5 -> 3.0 (x6.0): moved more than 5x", str(e.exception))
        self.assertIn("--force ships it", str(e.exception))

    def test_the_2026_12_glm_entry_is_refused_by_the_moves(self):
        """The figure that started this: GLM-5.3-Flash at 0.0356 in / 0.0815 out - output above input, so that
        guard passes, but cached and output fell more than 6x: the release has to look before it ships."""
        with self.assertRaises(ValueError) as e:
            refresh_prices.refresh(CUR, listed(GLM_2026_12), DEC)
        self.assertIn("glm-5.3-flash output 0.5 -> 0.0815 (x6.1): moved more than 5x", str(e.exception))
        self.assertIn("glm-5.3-flash cached 0.03 -> 0.0035", str(e.exception))

    def test_force_ships_the_moves(self):
        new, lines = refresh_prices.refresh(CUR, listed(GLM_2026_12), DEC, force=True)
        doc = json.loads(new)
        self.assertEqual((doc["as_of"], doc["prices"]["glm-5.3-flash"]["input"],
                          doc["prices"]["glm-5.3-flash"]["output"]), ("2026-12", 0.0356, 0.0815))
        self.assertEqual(doc["prices"]["glm-5.3-flash"]["api"], "Z.ai")    # (api/match/ids stay as written)
        self.assertEqual(doc["prices"]["deepseek-v4.1-flash"], json.loads(CUR)["prices"]["deepseek-v4.1-flash"])
        self.assertTrue(any("as_of: 2026-11 -> 2026-12" in ln for ln in lines))

    def test_a_move_of_exactly_5x_ships(self):
        new, _ = refresh_prices.refresh(CUR, listed({"z-ai/glm-5.3-flash": (0.15, 0.03, 2.5)}), DEC)  # x5.0
        self.assertEqual(json.loads(new)["prices"]["glm-5.3-flash"]["output"], 2.5)

    def test_the_refused_fetch_writes_nothing_and_says_so(self):
        """The tool, run end to end: the guard prints to stderr, exits non-zero, and leaves the file byte for byte."""
        with tempfile.TemporaryDirectory() as d:
            lst, out = Path(d) / "list.json", Path(d) / "api-prices.json"
            lst.write_text(listed(GLM_2026_12), encoding="utf-8")
            out.write_text(CUR, encoding="utf-8")
            run = subprocess.run([sys.executable, str(HERE / "refresh_prices.py"),
                                  "--in", str(lst), "--out", str(out)], capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("the fetch is refused", run.stderr)
            self.assertEqual(out.read_text(encoding="utf-8"), CUR)          # (nothing written)
            self.assertFalse((Path(d) / "api-prices.json.tmp").exists())    # (not even the temp file)
            # --force through the same CLI ships it
            run = subprocess.run([sys.executable, str(HERE / "refresh_prices.py"),
                                  "--in", str(lst), "--out", str(out), "--force"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            shipped = json.loads(out.read_text(encoding="utf-8"))
            self.assertNotEqual(shipped["as_of"], "2026-11")               # (the CLI stamps today's month on it)
            self.assertEqual(shipped["prices"]["glm-5.3-flash"]["output"], 0.0815)

    def test_check_of_a_clean_fetch_prints_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            lst, out = Path(d) / "list.json", Path(d) / "api-prices.json"
            lst.write_text(listed({"z-ai/glm-5.3-flash": (0.15, 0.01, 0.45),
                                   "deepseek/deepseek-v4.1-flash-1017": (0.15, 0.003, 0.6)}), encoding="utf-8")
            out.write_text(CUR, encoding="utf-8")
            run = subprocess.run([sys.executable, str(HERE / "refresh_prices.py"),
                                  "--in", str(lst), "--out", str(out), "--check"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("glm-5.3-flash: 0.15/0.03/0.5 -> 0.15/0.01/0.45", run.stdout)
            self.assertEqual(out.read_text(encoding="utf-8"), CUR)


if __name__ == "__main__":
    unittest.main()
