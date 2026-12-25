"""tools/test_gate_plan_precheck.py - the pre-tag plan precheck's pins (gate-plan-precheck, Ken 12-19).

  * the three verdict lines from fixture verdicts (the plan's own test): valid / over-allocated (the
    beta.8 gate's case - every card ok, the context's full depth short of host RAM; D-041: warns, the
    update goes on) / invalid (a card that cannot hold its share: the update would stop), each with the
    numbers;
  * classify's D-041 rule (an invalid verdict that is over-allocation only goes on; anything else stops)
    and the verdict's parse from the candidate's --plan --json answer;
  * the collector on a fake install (a stub engine's --dump-facts, the sidecars and the non-configs out,
    the old name shadowed by the new) and its probe fallback (a PATH without nvidia-smi: the host's
    /proc figures, the engine's refusal noted) - no GPU, no ssh;
  * the end-to-end run: the stub candidate answers each config, the three lines print, and the exit code
    follows the verdicts (1 on an invalid, 2 on an unchecked, 0 otherwise).

CPU only, no engine build, no GPU, no ssh: python -m unittest tools.test_gate_plan_precheck -v
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import gate_plan_precheck as GP  # noqa: E402

SCRATCH = ROOT / "scratch" / "test_gate_plan_precheck"
TOOL = ROOT / "tools" / "gate_plan_precheck.py"

# The fixture verdicts: the engine's --plan --json shapes (saguaro::mem::to_json), the over-allocated one
# the beta.8 gate's case (tools/test_update_check.py's D-041 fixture: every card ok, only the pinned
# total short of host RAM) and an invalid one (a card that cannot hold its share).
VERDICT_VALID = {"valid": True, "guarantee": {"conversations": 16, "context": 1048576},
                 "devices": [{"id": 0, "ok": True}], "shortfall_bytes": 0, "largest_term": ""}
VERDICT_OVER = {"valid": False, "overallocated": True, "shortfall_bytes": 100216714035,
                "largest_term": "pinned total", "devices": [{"id": 0, "ok": True}, {"id": 1, "ok": True}],
                "configured": {"g": 16, "context": 1048576}, "guaranteed": {"g": 16, "context": 742351},
                "short_by": [{"where": "host", "bytes": 100216714035}]}
VERDICT_INVALID = {"valid": False, "overallocated": True, "shortfall_bytes": 1 << 30,
                   "largest_term": "device 0", "devices": [{"id": 0, "ok": False}]}

# The recorded facts' fixture (tests/fixtures/mem_planner/mangonel.txt's machine: 4x T4, 251 GiB, 2+2)
FACTS_MANGONEL = {"schema": 1,
                  "devices": [{"vram_bytes": 16106127360, "usable_bytes": 15000000000, "arch": "sm_75",
                               "numa_node": n} for n in (0, 0, 1, 1)],
                  "ram_bytes": 269509197824, "mem_available_bytes": 240000000000, "cgroup_limit_bytes": 0,
                  "node_bytes": [134754598912, 134754598912], "ttm_pinned_limit_bytes": 0,
                  "ttm_margin_bytes": 0, "unified": False}


def run_main(argv) -> tuple:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = GP.main(argv)
    return rc, out.getvalue() + err.getvalue()


def write_exe(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def stub_engine(facts: dict, verdicts: dict) -> Path:
    """A stub engine: --dump-facts prints `facts`; --plan --settings-file <cfg> prints the verdict its
    config's "marker" names (the fixture verdicts, not a computed plan - the plan's tool test feeds the
    lines fixture verdicts).  Windows: the .cmd beside the .py it runs - a #!/bin/sh script is not a valid
    Win32 application there, and the configs name whatever this returns as their engine."""
    script = SCRATCH / "stub-engine.py"
    script.write_text(f"""import json, sys
args = sys.argv[1:]
if args and args[0] == "--dump-facts":
    print(r'''{json.dumps(facts)}''')
    sys.exit(0)
cfg = args[args.index("--settings-file") + 1]
marker = json.load(open(cfg, encoding="utf-8")).get("marker", "valid")
verdicts = json.loads(r'''{json.dumps(verdicts)}''')
print(json.dumps(verdicts[marker]))
""", encoding="utf-8")
    if os.name == "nt":
        exe = SCRATCH / "stub-engine.cmd"
        exe.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
        return exe
    return write_exe(SCRATCH / "stub-engine",
                     f'#!/bin/sh\nexec {json.dumps(sys.executable)} {json.dumps(str(script))} "$@"\n')


def fake_install(directory: Path, engine: Path, markers: list) -> Path:
    """A production install's shape: one config per marker (saguaro-<marker>.json), a sidecar beside one,
    a non-config json with a config's name, and the old family's name of one model shadowed by the new."""
    directory.mkdir(parents=True, exist_ok=True)
    for marker in markers:
        (directory / f"saguaro-{marker}.json").write_text(json.dumps(
            {"exe": str(engine), "args": ["--max-context", "1048576"], "marker": marker}), encoding="utf-8")
    (directory / "saguaro-over.shared-settings.json").write_text("{}", encoding="utf-8")
    (directory / "saguaro-labels.json").write_text(json.dumps({"labels": {}}), encoding="utf-8")
    if "valid" in markers:
        (directory / "maya-valid.json").write_text(json.dumps(
            {"exe": str(engine), "args": [], "marker": "valid"}), encoding="utf-8")
    return directory


class TheVerdictLines(unittest.TestCase):
    """The plan's test: the tool's three verdict lines from fixture verdicts."""

    def test_the_valid_line(self):
        line = GP.verdict_line("mangonel", "saguaro-qwen4.json", VERDICT_VALID)
        self.assertIn("mangonel/saguaro-qwen4.json: valid", line)
        self.assertIn("guaranteed 16 x 1048576", line)

    def test_the_over_allocated_line_warns_and_goes_on(self):
        line = GP.verdict_line("mangonel", "saguaro-qwen4-1m-x16.json", VERDICT_OVER)
        self.assertIn("over-allocated", line)
        self.assertIn("configured 16 x 1048576, guaranteed 16 x 742351", line)
        self.assertIn("short 93.33 GiB (pinned total)", line)
        self.assertIn("the update goes on with the warning (D-041)", line)

    def test_the_invalid_line_stops(self):
        line = GP.verdict_line("paul", "saguaro-qwen4.json", VERDICT_INVALID)
        self.assertIn("invalid", line)
        self.assertIn("short 1.00 GiB (device 0)", line)
        self.assertIn("the update would stop", line)

    def test_classify_is_the_updates_rule(self):
        # (D-041 / saguaro.py's plan_only_overallocated: over-allocation only goes on; a card that cannot
        # hold its share still stops)
        self.assertEqual(GP.classify(VERDICT_VALID), "valid")
        self.assertEqual(GP.classify(VERDICT_OVER), "over-allocated")
        self.assertEqual(GP.classify(VERDICT_INVALID), "invalid")
        self.assertEqual(GP.classify(None), "unchecked")
        card_short = {"valid": False, "overallocated": True, "devices": [{"id": 0, "ok": False}]}
        self.assertEqual(GP.classify(card_short), "invalid")

    def test_the_verdict_parses_from_the_candidates_answer(self):
        self.assertEqual(GP.plan_verdict(json.dumps(VERDICT_OVER)), VERDICT_OVER)
        mixed = "some INFO line\n" + json.dumps(VERDICT_VALID) + "\n"
        self.assertEqual(GP.plan_verdict(mixed), VERDICT_VALID)
        self.assertIsNone(GP.plan_verdict("no verdict here"))

    def test_the_plan_command(self):
        cfg, facts = Path("/w/cfg.json"), Path("/w/facts.json")     # (rendered as the platform writes them)
        cmd = GP.plan_command("build/qfn/saguaro-qfn", cfg, facts)
        self.assertEqual(cmd, ["build/qfn/saguaro-qfn", "--plan", "--settings-file", str(cfg),
                               "--json", "--facts", str(facts)])


class TheCollector(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(SCRATCH, ignore_errors=True)
        SCRATCH.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(SCRATCH, ignore_errors=True)

    def run_collect(self, install: Path, env=None) -> dict:
        run = subprocess.run([sys.executable, str(TOOL), "--collect", "--install", str(install)],
                             capture_output=True, text=True, timeout=120, env=env)
        self.assertEqual(run.returncode, 0, run.stderr)
        return json.loads(run.stdout)

    def test_the_collector_reads_the_install_and_the_engine(self):
        engine = stub_engine(FACTS_MANGONEL, {"valid": VERDICT_VALID})
        install = fake_install(SCRATCH / "prod", engine, ["valid", "over"])
        doc = self.run_collect(install)
        names = [c["name"] for c in doc["configs"]]
        # the sidecar, the non-config and the shadowed old name are out (config_names' rules)
        self.assertIn("saguaro-valid.json", names)
        self.assertIn("saguaro-over.json", names)
        self.assertNotIn("saguaro-valid.shared-settings.json", names)
        self.assertNotIn("saguaro-labels.json", names)
        self.assertNotIn("maya-valid.json", names)
        self.assertEqual(doc["facts"], FACTS_MANGONEL)
        self.assertEqual(doc["facts_source"], f"engine:{engine}")

    @unittest.skipIf(os.name == "nt", "the probe reads /proc/meminfo or sysctl - the product's probe has no "
                     "Windows figures, so the collector reports facts_source none on Windows")
    def test_the_probe_fallback_when_the_engine_cannot_dump(self):
        install = fake_install(SCRATCH / "prod", SCRATCH / "missing-engine", ["valid"])
        (install / "saguaro-valid.json").write_text(json.dumps(
            {"exe": str(SCRATCH / "missing-engine"), "args": []}), encoding="utf-8")
        # a PATH without nvidia-smi / rocm-smi: the probe reads the host's own figures only (no GPU query)
        empty = SCRATCH / "empty-bin"
        empty.mkdir()
        if sys.platform == "darwin":                      # (the Mac's own figure comes from sysctl, not /proc)
            (empty / "sysctl").symlink_to("/usr/sbin/sysctl")
        env = dict(os.environ, PATH=str(empty))
        doc = self.run_collect(install, env=env)
        self.assertEqual(doc["facts_source"], "probe")
        self.assertTrue(any("cannot dump facts" in n for n in doc["notes"]), doc["notes"])
        self.assertGreater(doc["facts"]["ram_bytes"], 0)   # /proc/meminfo was read

    def test_a_missing_install_is_clean(self):
        doc = self.run_collect(SCRATCH / "no-such-install")
        self.assertEqual(doc["configs"], [])
        self.assertTrue(any("no production install" in n for n in doc["notes"]))

    def test_facts_error_is_the_engine_readers_rule(self):
        self.assertEqual(GP.facts_error(FACTS_MANGONEL), "")
        self.assertNotEqual(GP.facts_error({"ram_bytes": 1}), "")            # no devices list
        self.assertNotEqual(GP.facts_error({"devices": [], "ram_bytes": 1}), "")   # nothing to plan against
        self.assertNotEqual(GP.facts_error({"devices": [{"vram_bytes": 1}], "ram_bytes": 0}), "")
        nodes_over = dict(FACTS_MANGONEL, node_bytes=[FACTS_MANGONEL["ram_bytes"] + 1])
        self.assertNotEqual(GP.facts_error(nodes_over), "")
        self.assertNotEqual(GP.facts_error({"unified": True, "ram_bytes": 1}), "")   # no metal block

    def test_the_host_commands(self):
        local, stdin = GP.collect_cmd("mangonel", "/opt/llm/saguaro")
        self.assertIn("--collect", local)
        self.assertNotIn("ssh", local)
        self.assertIsNone(stdin)
        remote, stdin = GP.collect_cmd("mortar", "/opt/llm/saguaro")
        self.assertEqual(remote[:3], ["ssh", "mortar", "python3"])
        self.assertIn("--collect", remote)
        self.assertIn("--collect", stdin or "")   # the tool's own text rides ssh's stdin


class TheEndToEnd(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(SCRATCH, ignore_errors=True)
        SCRATCH.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(SCRATCH, ignore_errors=True)

    def run_check(self, markers: list) -> tuple:
        engine = stub_engine(FACTS_MANGONEL, {"valid": VERDICT_VALID, "over": VERDICT_OVER,
                                              "invalid": VERDICT_INVALID})
        install = fake_install(SCRATCH / "prod", engine, markers)
        rc, out = run_main([str(engine), "--install", str(install), "--hosts", "mangonel",
                            "--work", str(SCRATCH / "work")])
        return rc, out

    def test_the_three_lines_and_the_exit_codes(self):
        rc, out = self.run_check(["valid", "over"])
        self.assertEqual(rc, 0)   # over-allocated is a warning, never a stop (D-041)
        self.assertIn("mangonel/saguaro-valid.json: valid - guaranteed 16 x 1048576", out)
        self.assertIn("over-allocated", out)
        self.assertIn("the update goes on with the warning (D-041)", out)
        self.assertIn("1 over-allocated", out)

        rc, out = self.run_check(["valid", "over", "invalid"])
        self.assertEqual(rc, 1)   # an invalid config would stop the update
        self.assertIn("mangonel/saguaro-invalid.json: invalid", out)
        self.assertIn("the update would stop", out)
        self.assertIn("an update would STOP", out)

    def test_a_missing_engine_is_refused(self):
        rc, out = run_main([str(SCRATCH / "no-engine"), "--hosts", "mangonel"])
        self.assertEqual(rc, 2)
        self.assertIn("not an executable file", out)


if __name__ == "__main__":
    unittest.main()