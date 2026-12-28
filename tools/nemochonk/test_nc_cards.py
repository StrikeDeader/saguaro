#!/usr/bin/env python3
"""tools/nemochonk/test_nc_cards.py - the NemoChonk card harness's parsing and verdicts on canned outputs,
no card, no ssh, no server, no GPU (the plan: "unit-test the parsing on canned outputs").

What is pinned (the rules stated once live in tools/nemochonk/nc_cards.py and the gates it calls):
  perf3       the PERF3 / PERF3-NOTMEASURED grammar, and the verdict: nothing measured FAILs, a zero or a
              negative figure FAILs, the family's first rows PASS on having been measured with the
              not-measured arms named, and against a baseline PERF-1's rule (gate/g3.py's own pass_rule)
              applies - a baseline arm this run did not measure fails by name;
  parity      the PARITY / PARITY-STALL grammar, and the verdict: a stall FAILs, a missing required arm
              FAILs, no baseline FAILs (the comparison IS the gate), with one every shared arm must match
              or beat (seconds arms lower-better, busy-pct never compared);
  needle      the NEEDLE rows and their rule (a needle never run is a needle that failed);
  kl          the G2 rows and gate/g2.py's own pass_rule through kl_verdict;
  g4          gate/g4.py's own step rule through g4_verdict (0 PASS, 77 SKIP, other FAIL);
  bench       nc_g3.parse_bench_output on the bench's own result line and several-at-once section;
  guard       timing_guard's refusals on canned host facts (a foreign CLAIM line, the clock lock on
              mangonel's 4x T4, Paul's GPU 1) and its silences when every rule is met;
  scripts     the generated check scripts carry this run's claim line, the exact command and the protocol
              blocks, and checks_for's NOT-RUN entries name their missing input.

Run: /opt/llm/saguaro/.venv/bin/python tools/nemochonk/test_nc_cards.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "gate"))
sys.path.insert(0, str(ROOT / "tools" / "card_tests"))
sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))

import nc_cards as NC                   # noqa: E402
import nc_g3                            # noqa: E402
import nc_parity as NCP                 # noqa: E402  (pick_read - the 64K read's own log line)
import g4 as G4MOD                      # noqa: E402

# (The tools suite's discover imports this module into a longer-lived process: the :37 entry and the
#  nc_* modules' own inserts put tools/nemochonk on sys.path, where the family helper gguf.py shadows
#  the real gguf package for every test module imported afterwards - test_iq_pack's probe takes it for
#  the real thing and errors the module, and test_maya_own_quants' guard passes on it and then fails
#  the packer subprocess. The nc modules never import siblings lazily (checked: nc_cards, nc_g3,
#  nc_parity, nc_g4), so the entry is dropped here, once the imports above are done; the modules
#  themselves stay cached and the generated scripts run in fresh interpreters either way.)
_HERE = str(Path(__file__).resolve().parent)
sys.path[:] = [p for p in sys.path if p != _HERE]


def a_obj(**over):
    """The harness's argument shape with defaults the generated scripts read."""
    a = SimpleNamespace(
        beta="/opt/llm/saguaro-beta", note="", config="/opt/llm/saguaro-beta/saguaro-nemochonk.json",
        port_base=8091,
        g2_golden=None, g2_prompts=NC.PROMPT_LENGTHS, g2_bar_ratio=1.5, g2_needles=NC.NEEDLE_SIZES,
        g2_timeout=7200.0,
        g3_layouts=None, g3_rounds=0, g3_tolerance=0.0,
        g4_steps="smoke,pictures,pictures-saves,1m", g4_timeout=7200.0,
        longctx_tokens=200000, longctx_timeout=3600.0,
        parity_minutes=10, parity_sizes=NC.PARITY_SIZES, parity_convs=4, parity_read_tokens=65536,
        parity_baseline=None, parity_tolerance=0.05,
        metrics_url=None, key_file=None, only=None)
    for k, v in over.items():
        setattr(a, k, v)
    return a


# ------------------------------------------------------------------------------------------------ perf3
class Perf3Parse(unittest.TestCase):
    def test_rows_and_notmeasured(self):
        text = ("PERF3 decode1 24.1 tok/s\n"
                "PERF3 decode2 41.2 tok/s\n"
                "PERF3-NOTMEASURED read32k - no tool measures it\n"
                "garbage line\n"
                "PERF3 read8k 850 tok/s\n")
        rows, nom = NC.perf3_parse(text)
        self.assertEqual([r["arm"] for r in rows], ["decode1", "decode2", "read8k"])
        self.assertEqual(rows[0]["value"], 24.1)
        self.assertEqual(rows[0]["unit"], "tok/s")
        self.assertEqual(nom, {"read32k": "no tool measures it"})

    def test_empty(self):
        rows, nom = NC.perf3_parse("")
        self.assertEqual((rows, nom), ([], {}))


class Perf3Verdict(unittest.TestCase):
    ROWS = [{"arm": "decode1", "value": 24.1, "unit": "tok/s"},
            {"arm": "read8k", "value": 850.0, "unit": "tok/s"}]

    def test_nothing_measured_fails(self):
        ok, detail = NC.perf3_verdict([], {})
        self.assertFalse(ok)
        self.assertIn("nothing measured", detail)

    def test_zero_or_negative_fails(self):
        ok, _ = NC.perf3_verdict([{"arm": "decode1", "value": 0.0, "unit": "tok/s"}], {})
        self.assertFalse(ok)
        ok, _ = NC.perf3_verdict([{"arm": "decode1", "value": -3.0, "unit": "tok/s"}], {})
        self.assertFalse(ok)

    def test_first_rows_pass_and_name_the_gaps(self):
        ok, detail = NC.perf3_verdict(self.ROWS, {"read32k": "no tool"})
        self.assertTrue(ok)
        self.assertIn("read32k", detail)          # reported, never passed silently
        self.assertIn("D-011", detail)            # the first rows are the floors

    def test_baseline_rule(self):
        base = [{"arm": "decode1", "value": 24.0, "unit": "tok/s"},
                {"arm": "read8k", "value": 850.0, "unit": "tok/s"}]
        ok, detail = NC.perf3_verdict(self.ROWS, {}, base, 0.05)
        self.assertTrue(ok, detail)
        worse = [{"arm": "decode1", "value": 20.0, "unit": "tok/s"},
                 {"arm": "read8k", "value": 850.0, "unit": "tok/s"}]
        ok, detail = NC.perf3_verdict(worse, {}, base, 0.05)
        self.assertFalse(ok)
        self.assertIn("decode1", detail)

    def test_baseline_arm_missing_here_fails(self):
        base = [{"arm": "decode1", "value": 24.0, "unit": "tok/s"},
                {"arm": "decode2", "value": 40.0, "unit": "tok/s"}]
        ok, detail = NC.perf3_verdict(self.ROWS, {}, base, 0.05)
        self.assertFalse(ok)
        self.assertIn("decode2", detail)


# ------------------------------------------------------------------------------------------------ parity
def parity_rows():
    return ({"arm": "read-30000", "value": 900.0, "unit": "tok/s"},
            {"arm": "decode-30000", "value": 24.0, "unit": "tok/s"},
            {"arm": "decode-during-read", "value": 20.0, "unit": "tok/s"},
            {"arm": "restore-ram", "value": 3.0, "unit": "s"},
            {"arm": "restore-disk", "value": 12.0, "unit": "s"},
            {"arm": "tokens-per-min", "value": 1200.0, "unit": "tok/min"},
            {"arm": "busy-pct", "value": 88.0, "unit": "%"})


class ParityParse(unittest.TestCase):
    def test_rows_and_stalls(self):
        text = ("PARITY read-30000 900.0 tok/s\n"
                "PARITY-STALL 12.0 14.5\n"
                "PARITY decode-during-read 20.0 tok/s\n"
                "not a row\n")
        rows, stalls = NC.parity_parse(text)
        self.assertEqual([r["arm"] for r in rows], ["read-30000", "decode-during-read"])
        self.assertEqual(stalls, [(12.0, 14.5)])


class ParityVerdict(unittest.TestCase):
    def rows(self):
        return list(parity_rows())

    def test_stall_fails(self):
        ok, detail = NC.parity_verdict(self.rows(), [(5.0, 12.0)])
        self.assertFalse(ok)
        self.assertIn("12.0", detail)

    def test_missing_arm_fails(self):
        rows = [r for r in self.rows() if r["arm"] != "restore-disk"]
        ok, detail = NC.parity_verdict(rows, [])
        self.assertFalse(ok)
        self.assertIn("restore-disk", detail)

    def test_missing_read_arm_fails(self):
        rows = [r for r in self.rows() if not r["arm"].startswith("read-")]
        ok, _ = NC.parity_verdict(rows, [])
        self.assertFalse(ok)

    def test_no_baseline_fails(self):
        ok, detail = NC.parity_verdict(self.rows(), [])
        self.assertFalse(ok)
        self.assertIn("no baseline", detail)

    def test_match_or_beat(self):
        base = [dict(r) for r in self.rows()]
        ok, detail = NC.parity_verdict(self.rows(), [], base, 0.05)
        self.assertTrue(ok, detail)
        # a read 10% slower than production fails; a restore 10% slower (seconds: lower is better) fails too
        slower = [dict(r) for r in self.rows()]
        for r in slower:
            if r["arm"] == "read-30000":
                r["value"] = 810.0
        ok, detail = NC.parity_verdict(slower, [], base, 0.05)
        self.assertFalse(ok)
        self.assertIn("read-30000", detail)
        slower = [dict(r) for r in self.rows()]
        for r in slower:
            if r["arm"] == "restore-disk":
                r["value"] = 13.5
        ok, detail = NC.parity_verdict(slower, [], base, 0.05)
        self.assertFalse(ok)
        self.assertIn("restore-disk", detail)

    def test_busy_pct_is_never_compared(self):
        base = [dict(r) for r in self.rows()]
        base = [dict(r, value=r["value"] * 2) if r["arm"] == "busy-pct" else r for r in base]
        ok, detail = NC.parity_verdict(self.rows(), [], base, 0.05)
        self.assertTrue(ok, detail)


# ------------------------------------------------------------------------------------------------ needle / kl / g4
class Needle(unittest.TestCase):
    def test_parse_and_verdict(self):
        rows = NC.needle_parse("NEEDLE 250000 PASS - reference number recalled\nNEEDLE 1000000 MISS - truncated\n")
        self.assertEqual(rows, [(250000, True, "reference number recalled"), (1000000, False, "truncated")])
        ok, _ = NC.needle_verdict(rows)
        self.assertFalse(ok)
        ok, detail = NC.needle_verdict([(250000, True, "ok"), (1000000, True, "ok")])
        self.assertTrue(ok)
        self.assertIn("250000", detail)

    def test_no_needle_is_a_fail(self):
        ok, detail = NC.needle_verdict([])
        self.assertFalse(ok)
        self.assertIn("did not run", detail)


class Kl(unittest.TestCase):
    def test_parse(self):
        rows = NC.kl_parse("G2 2048 kl=0.0012 floor=0.0008 bar=0.0012 PASS\nG2 32768 kl=0.02 floor=0.001 bar=0.0015 FAIL\n")
        self.assertEqual([r["len"] for r in rows], [2048, 32768])
        self.assertTrue(rows[0]["ok"])
        self.assertFalse(rows[1]["ok"])

    def test_verdict_uses_gates_own_rule(self):
        ok, detail = NC.kl_verdict([{"len": 2048, "kl": 0.0012, "floor": 0.0008, "bar": 0.0, "ok": True}])
        self.assertTrue(ok, detail)
        ok, detail = NC.kl_verdict([{"len": 2048, "kl": 0.005, "floor": 0.0008, "bar": 0.0, "ok": True}])
        self.assertFalse(ok)                      # 0.005 > 1.5 x 0.0008 and above the 1e-3 nat floor
        self.assertIn("2048", detail)
        ok, _ = NC.kl_verdict([])
        self.assertFalse(ok)

    def test_verdict_respects_the_bar_ratio(self):
        # the bar the caller names is THE bar: a tightened one must fail what the default 1.5x passes
        # (nc_g2 passes --bar-ratio through, so a run's printed FAIL rows and its exit code agree)
        row = [{"len": 2048, "kl": 0.0012, "floor": 0.0010, "bar": 0.0, "ok": True}]
        ok, _ = NC.kl_verdict(row, 1.5)           # bar max(1.5*0.001, 1e-3)=0.0015 >= 0.0012 -> PASS
        self.assertTrue(ok)
        ok, detail = NC.kl_verdict(row, 1.0)      # bar max(1.0*0.001, 1e-3)=0.001 < 0.0012 -> FAIL
        self.assertFalse(ok)
        self.assertIn("2048", detail)


class G4Rule(unittest.TestCase):
    def test_step_rule(self):
        ok, _ = NC.g4_verdict([{"name": "smoke", "rc": 0, "rule": "BEHAV"}])
        self.assertTrue(ok)
        ok, detail = NC.g4_verdict([{"name": "smoke", "rc": 0, "rule": "BEHAV"},
                                    {"name": "1m", "rc": 1, "rule": "CTX"}])
        self.assertFalse(ok)
        self.assertIn("1m", detail)
        ok, detail = NC.g4_verdict([{"name": "pictures", "rc": G4MOD.SKIP_RC, "rule": "VISION"}])
        self.assertFalse(ok)                      # a run where every step was skipped ran nothing
        self.assertIn("skipped", detail)
        ok, detail = NC.g4_verdict([{"name": "pictures", "rc": G4MOD.SKIP_RC, "rule": "VISION"},
                                    {"name": "smoke", "rc": 0, "rule": "BEHAV"}])
        self.assertTrue(ok)
        self.assertIn("SKIP", detail)


# ------------------------------------------------------------------------------------------------ bench parsing
class BenchOutput(unittest.TestCase):
    LINE = ("mangonel | 4x T4 | 570.172.08 | NemoChonk-Nano | saguaro-nemochonk.json | abc123 | v1.4.0 | "
            "decode 24.1 (23.0-25.0) | prompt 2K 900 / 8K 850 | 2026-12-20 |")

    def test_result_line_and_at_once(self):
        rows = nc_g3.parse_bench_output(
            self.LINE + "\n  2 at once: total 41.2 tok/s, each 20.1, 21.1\n"
                        "  4 at once: total 70.0 tok/s (17.0, 17.5, 17.5, 18.0)\n")
        self.assertEqual([r["arm"] for r in rows], ["decode1", "decode2", "decode4", "read8k"])
        self.assertEqual(rows[0]["value"], 24.1)
        self.assertEqual(rows[3]["value"], 850.0)

    def test_nothing(self):
        self.assertEqual(nc_g3.parse_bench_output("nothing here"), [])


# ------------------------------------------------------------------------------------------------ the read attribution
class PickRead(unittest.TestCase):
    """F4: the read-<size> arm is the 64K+ read's OWN engine log line.  pick_read takes the READ_LINE match
    closest to the read's size, so a decoder continuation that prints after the read (parse_read would take it
    as the last line) cannot become the arm."""

    def test_picks_the_read_not_a_late_decoder(self):
        # the read (65536) is followed by a 250K decoder's line; parse_read's "last line" rule would take the 250K
        log = ("some startup noise\n"
               "prompt 65536 tokens = 0 reused + 65536 read in 5000 ms (13107.2 tok/s)\n"
               "prompt 250000 tokens = 250000 reused + 0 read in 50 ms (5000.0 tok/s)\n")
        read = NCP.pick_read(log, 65536)
        self.assertEqual(read["tokens"], 65536)
        self.assertEqual(read["read_tok_s"], 13107.2)

    def test_a_small_decoder_line_does_not_win_either(self):
        log = ("prompt 30000 tokens = 30000 reused + 0 read in 10 ms (3000.0 tok/s)\n"
               "prompt 65536 tokens = 0 reused + 65536 read in 5000 ms (13107.2 tok/s)\n"
               "prompt 100000 tokens = 100000 reused + 0 read in 20 ms (5000.0 tok/s)\n")
        read = NCP.pick_read(log, 65536)
        self.assertEqual(read["tokens"], 65536)          # closest to 65536, not 30000 or 100000

    def test_the_read_restate_is_the_same_arm(self):
        # the engine's second line of the shape is the same request's re-state - same token count, same arm
        line = "prompt 65536 tokens = 0 reused + 65536 read in 5000 ms (13107.2 tok/s)\n"
        read = NCP.pick_read(line + line, 65536)
        self.assertEqual(read["tokens"], 65536)
        self.assertEqual(read["read_tok_s"], 13107.2)

    def test_no_read_line_is_empty(self):
        self.assertEqual(NCP.pick_read("nothing here", 65536), {})
        self.assertEqual(NCP.pick_read("", 65536), {})


# ------------------------------------------------------------------------------------------------ the busy sampler
class BusySample(unittest.TestCase):
    """F6: busy_sample reads each card's busy % - on AMD it must take the use (%) figure, not the GPU index
    inside "GPU[0] use (%): 42".  busy-pct is recorded, never compared, but a wrong figure is a wrong figure."""

    def test_amd_reads_use_percent_not_the_gpu_index(self):
        out = "GPU[0] use (%): 42\nGPU[1] use (%): 0\nGPU[2] use (%): 55\n"
        with mock.patch.object(NCP.subprocess, "run") as run:
            run.return_value = mock.Mock(returncode=0, stdout=out)
            vals = NCP.busy_sample("amd")
        self.assertEqual(vals, [42, 0, 55])       # the old generic scan also caught the 0/1/2 indices

    def test_nvidia_reads_one_figure_per_line(self):
        with mock.patch.object(NCP.subprocess, "run") as run:
            run.return_value = mock.Mock(returncode=0, stdout="42\n55\n")
            vals = NCP.busy_sample("nvidia")
        self.assertEqual(vals, [42, 55])

    def test_tool_failure_is_none(self):
        with mock.patch.object(NCP.subprocess, "run") as run:
            run.return_value = mock.Mock(returncode=1, stdout="")
            self.assertIsNone(NCP.busy_sample("amd"))

    def test_unmatched_amd_output_is_none(self):
        # rocm-smi answered but no use (%) line: None -> the busy-pct arm is missing -> the verdict reads it
        with mock.patch.object(NCP.subprocess, "run") as run:
            run.return_value = mock.Mock(returncode=0, stdout="some other output\n")
            self.assertIsNone(NCP.busy_sample("amd"))


# ------------------------------------------------------------------------------------------------ the guard
def clocks_text(n, mhz=1590):
    return "\n".join(f"{i}, {mhz} MHz, 42.51 W, 44.50" for i in range(n))


class TimingGuard(unittest.TestCase):
    def test_mangonel_quiet(self):
        facts = {"status": "CLAIM nc-cards-mangonel: my run 2026-12-20",
                 "clocks": (0, clocks_text(4)), "gpu1_used_mib": None}
        self.assertEqual(NC.timing_guard("mangonel", facts), [])

    def test_foreign_claim_refuses(self):
        facts = {"status": "CLAIM nc-cards-mangonel: mine\nCLAIM release-gate: v1.4.0 rc1",
                 "clocks": (0, clocks_text(4)), "gpu1_used_mib": None}
        r = NC.timing_guard("mangonel", facts)
        self.assertTrue(r)
        self.assertIn("another run", r[0])

    def test_unlocked_clocks_refuse(self):
        facts = {"status": "", "clocks": (0, "unlocked"), "gpu1_used_mib": None}
        r = NC.timing_guard("mangonel", facts)
        self.assertTrue(r)
        self.assertIn("unlocked", r[0])

    def test_unreadable_clocks_refuse(self):
        facts = {"status": "", "clocks": (1, ""), "gpu1_used_mib": None}
        r = NC.timing_guard("mangonel", facts)
        self.assertTrue(r)
        self.assertIn("unreadable", r[0])

    def test_single_card_hosts_skip_the_clock_clause(self):
        facts = {"status": "", "clocks": None, "gpu1_used_mib": None}
        self.assertEqual(NC.timing_guard("mortar", facts), [])
        # Paul's box: the clock clause does not apply, but GPU 1's read does (None refuses - below)
        facts["gpu1_used_mib"] = 0
        self.assertEqual(NC.timing_guard("paul", facts), [])

    def test_paul_gpu1(self):
        facts = {"status": "", "clocks": None, "gpu1_used_mib": 20000}
        r = NC.timing_guard("paul", facts)
        self.assertTrue(r)
        self.assertIn("idle only", r[0])
        facts["gpu1_used_mib"] = None
        r = NC.timing_guard("paul", facts)
        self.assertTrue(r)
        self.assertIn("cannot be read", r[0])
        facts["gpu1_used_mib"] = 0
        self.assertEqual(NC.timing_guard("paul", facts), [])


# ------------------------------------------------------------------------------------------------ the scripts
class ScriptGeneration(unittest.TestCase):
    def test_g2_script_carries_claim_command_and_protocol(self):
        a = a_obj(g2_golden="/opt/llm/saguaro-beta/scratch/nc-goldens/mx")
        s = NC._g2_script("mangonel", a)
        self.assertIn("CLAIM nc-cards-mangonel:", s)          # this run's claim line
        self.assertIn("the command:", s)                       # the exact command, echoed
        self.assertIn("tools/nemochonk/nc_g2.py", s)
        self.assertIn("gate_restore", s)                       # the always-restore trap
        self.assertIn("/tmp/mangonel.hold", s)                 # the agents' hold
        self.assertIn("--golden", s)

    def test_g3_script_loops_the_layouts(self):
        a = a_obj(g3_layouts="split4=/h/cfg4.json,split2=/h/cfg2.json")
        s = NC._g3_script("mangonel", a)
        self.assertIn("nc_g3.py --config /h/cfg4.json", s)
        self.assertIn("nc_g3.py --config /h/cfg2.json", s)
        self.assertEqual(s.count("CLAIM nc-cards-mangonel:"), 1)   # one claim for the whole loop
        self.assertIn("LAYOUT split4", s)
        self.assertIn("LAYOUT split2", s)

    def test_gm_script_runs_the_long_ctx_step(self):
        s = NC._gm_script("mortar", a_obj())
        self.assertIn("long_ctx_check.py", s)
        self.assertIn("--long-tokens 200000", s)
        self.assertIn("CLAIM nc-cards-mortar:", s)

    def test_parity_script_names_the_vendor_and_baseline(self):
        a = a_obj(parity_baseline="/h/parity-qwen4.txt")
        s = NC._parity_script("mortar", a)
        self.assertIn("--vendor amd", s)                       # mortar is the AMD box (gate/run.py's table)
        self.assertIn("--baseline /h/parity-qwen4.txt", s)
        s = NC._parity_script("mangonel", a)
        self.assertIn("--vendor nvidia", s)

    def test_g4_script(self):
        s = NC._g4_script("paul", a_obj())
        self.assertIn("nc_g4.py", s)
        self.assertIn("CLAIM nc-cards-paul:", s)
        self.assertIn("GPU 1", s)                              # Paul's recheck rides the wrap

    def test_checks_for_notrun_names_the_missing_input(self):
        a = a_obj()                                            # no golden, no layouts
        checks = {c["name"]: c for c in NC.checks_for("mangonel", a)}
        self.assertIn("--g2-golden", checks["g2"]["notrun"])
        self.assertIn("--g3-layouts", checks["g3"]["notrun"])
        self.assertIsNone(checks["g4"]["notrun"])
        self.assertTrue(checks["g3"]["timing"])
        self.assertTrue(checks["parity"]["timing"])

    def test_checks_for_with_inputs(self):
        a = a_obj(g2_golden="/h/goldens", g3_layouts="split4=/h/cfg4.json")
        checks = {c["name"]: c for c in NC.checks_for("mangonel", a)}
        self.assertIn("script", checks["g2"])
        self.assertIn("script", checks["g3"])

    def test_only_filters_and_rejects_unknown(self):
        a = a_obj(g2_golden="/h/g", g3_layouts="split4=/h/c.json", only="g2")
        names = [c["name"] for c in NC.checks_for("mangonel", a)]
        self.assertEqual(names, ["g2"])
        a = a_obj(only="nope")
        with self.assertRaises(ValueError):
            NC.checks_for("mangonel", a)

    def test_g3_layouts_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            NC._g3_layouts(a_obj(g3_layouts="split4"))
        with self.assertRaises(ValueError):
            NC._g3_layouts(a_obj(g3_layouts="split4=/a,split4=/b"))


# ------------------------------------------------------------------------------------------------ --config is enforced
class ConfigEnforcement(unittest.TestCase):
    """F2: --config is required whenever a config-using check (g2/g4/gm/parity) is in scope - without it
    those scripts' _config_pick falls back to the beta's most-recently-used config, another family's at
    best.  Only --only g3 (its --g3-layouts name their own configs) may run config-less."""

    def test_no_config_is_refused(self):
        with self.assertRaises(SystemExit) as cm:
            NC.main(["mangonel", "--dry-run"])
        self.assertEqual(cm.exception.code, 2)

    def test_layouts_alone_do_not_excuse_it(self):
        # g3 would run, but g4/gm/parity still would - and they fall back to the most-recently-used config
        with self.assertRaises(SystemExit) as cm:
            NC.main(["mangonel", "--g3-layouts", "split4=/h/cfg4.json", "--dry-run"])
        self.assertEqual(cm.exception.code, 2)

    def test_only_g3_runs_configless(self):
        rc = NC.main(["mangonel", "--only", "g3", "--g3-layouts", "split4=/h/cfg4.json", "--dry-run"])
        self.assertEqual(rc, 0)

    def test_config_satisfies_it(self):
        rc = NC.main(["mangonel", "--config", "/h/cfg.json", "--dry-run"])
        self.assertEqual(rc, 0)


# ------------------------------------------------------------------------------------------------ the record
class Record(unittest.TestCase):
    def test_host_verdict(self):
        self.assertEqual(NC.host_verdict([{"verdict": "PASS"}, {"verdict": "PASS"}]), "PASS")
        self.assertEqual(NC.host_verdict([{"verdict": "PASS"}, {"verdict": "FAIL"}]), "FAIL")
        self.assertEqual(NC.host_verdict([{"verdict": "PASS"}, {"verdict": "NOT-RUN"}]), "INCOMPLETE")
        self.assertEqual(NC.host_verdict([]), "INCOMPLETE")

    def test_table_text(self):
        doc = {"host": "mangonel", "ts": "2026-12-20", "verdict": "PASS", "beta": "/opt/llm/saguaro-beta",
               "config": None, "checks": [{"name": "g2", "verdict": "PASS", "detail": "ok"}]}
        text = NC.table_text([doc])
        self.assertIn("mangonel", text)
        self.assertIn("PASS", text)
        self.assertIn("no NemoChonk card-harness results", NC.table_text([]))


if __name__ == "__main__":
    unittest.main(verbosity=2)