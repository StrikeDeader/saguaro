"""tools/test_release_gate.py - the deployment gate's pure parts: the steps' command generation (the stock commands
only, inside the beta install, on the gate's own ports - production and its ports never named), the prod-clear
around the model steps (the claim, the per-host production stop, the always-restore trap, the VRAM check - the plan
gate-prod-stop - and the in-flight wait on the server's own /metrics, live.active / live.queued, the log quiet
check only its fallback - the plan gate-inflight-check), the record (the newest run per host wins), the table's
verdicts (a host with no recorded run is NOT RUN; a reachable host that was not run is a FAIL, not an AWAY), the
release plan (the release commands and the notes' check line ONLY for an rc whose table passed; the refusal for
every other case) and run_host's own logic with ssh_run mocked.  No ssh and no systemctl is ever really called and
no GPU is touched: the generated scripts are asserted as text and syntax-checked with `bash -n` where bash is
there - the win host's steps are PowerShell (the VM's shell over ssh), not bash, and are pinned as text instead -
and run_host is tested with a fake ssh_run; nothing is written outside the temp dirs.

    python -m unittest tools.test_release_gate -v
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import config_names as CN     # noqa: E402  (the GM step's per-engine plan - the plan p0-gm-per-engine item 1)
import release_gate as RG  # noqa: E402

BETA = "/opt/llm/saguaro-beta"
GGUF = "/opt/llm/models/qwen4/shard1.gguf"
# Windows' bash is the WSL stub - with no distribution installed, every call ends in its store message, so it
# is not a bash these tests can run against (the same reason the sweep tools' bash tests skip on nt).
HAS_BASH = os.name != "nt" and shutil.which("bash") is not None
BASH_SKIP = ("Windows' bash is the WSL stub - with no distribution installed, every call ends in its "
             "store message")
WIN_BETA = r"C:\llm\saguaro-beta"
STEP_NAMES = ("update", "stock-start", "build-log", "report", "prod-configs", "served-smoke", "monitor", "page",
              "restart-saves", "long-answer", "long-ctx", "ram-growth")
# the win host's steps, in order: the cardless-VM steps the plan names (update, check, setup, build-log, probe,
# update-running), then the model steps, which SKIP while nvidia-smi does not answer
WIN_STEP_NAMES = ("update", "stock-start", "check", "setup", "build-log", "probe", "update-running",
                  "served-smoke", "monitor", "page", "restart-saves", "long-answer", "long-ctx", "ram-growth")
# the production install as a path component (the beta install's name contains it as a substring, so the
# lookahead keeps /opt/llm/saguaro-beta out of the match)
PROD_RE = re.compile(re.escape(RG.PRODUCTION) + r"(?![\w-])")


def knobs(**kw) -> argparse.Namespace:
    d = dict(beta=BETA, gguf=GGUF, exe=None, port=8091, gpu="0", mtp="3", split_gpus=0, engine_args="",
             ctx=16384, config=None, load=False, steady_s=120, saves_items="disk", start_timeout=600,
             metrics_url=None, prod_key="", cuda_arch="86", long_tokens=6000,
             soak=False, no_soak=False, soak_min=20, longctx_tokens=200000, longctx_timeout=3600,
             keep_work=False, ram_answers=300)
    d.update(kw)
    return argparse.Namespace(**d)


def steps(host: str = "mangonel", **kw) -> dict:
    a = knobs(**kw)
    return dict(RG.steps_for(host, "v1.3.0-rc8", a))


def win_steps(**kw) -> dict:
    d = dict(kw)
    d.setdefault("beta", WIN_BETA)
    a = knobs(**d)
    return dict(RG.steps_for("win", "v1.3.0-rc8", a))


def without_cleanup(calls: list) -> list:
    """run_host's calls without the post-run scratch cleanup (the plan tools-tmp-cleanup): its script carries
    the mark, so a test that counts the steps' own calls filters it out."""
    return [c for c in calls if not c[1].startswith(RG.SCRATCH_CLEANUP_MARK)]


def row(ref, host, verdict, reason="", steps=None, ts="2026-12-05T01:00:00+00:00"):
    # (a full gate run's recorded rows carry the soak step too: an rc's release-ready check - --release, and the
    #  table's release-ready line - requires it; the dedicated beta/rc and soak tests are the plan's step 3)
    return {"ts": ts, "ref": ref, "host": host, "verdict": verdict, "reason": reason,
            "steps": steps if steps is not None else {k: "PASS" for k in STEP_NAMES + ("soak",)}}


def run_main(*argv) -> tuple:
    """main() with its stdout captured (the modes tested here never reach ssh_run)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = RG.main(list(argv))
    return rc, out.getvalue()


def config_file(d, name, family="qwen", exe="build/qfn/saguaro-qfn") -> Path:
    """An installed model's config, the way the install's own tools/config_names.py lists it (a json carrying the
    engine); the sidecars beside a config are not configs there either."""
    p = Path(d) / name
    p.write_text(json.dumps({"exe": exe, "args": ["--max-context", "262144"],
                             "installer": {"family": family}}), encoding="utf-8")
    return p


def engine_plan_cmd(cwd, config, root=".") -> tuple:
    """(rc, stdout, stderr) of the plan command the long-ctx step's script runs - `cd "$BETA"` first, then the
    install's own config_names.py with --root left at "." and the config as it was given (the install is a
    checkout of this tree, so this tree's tools/ and python stand in for it).  CPU only: no ssh, no engine."""
    p = subprocess.run([sys.executable, str(ROOT / "tools" / "config_names.py"), "--root", root,
                        "--engine-plan", "--config", config],
                       cwd=str(cwd), capture_output=True, text=True)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


class Hosts(unittest.TestCase):
    def test_the_five_test_hosts(self):
        self.assertEqual(list(RG.HOSTS), ["mangonel", "mortar", "paul", "mac", "win"])
        for host, info in RG.HOSTS.items():
            self.assertTrue(info["desc"], host)
            self.assertTrue(info["note"], host)
            self.assertTrue(info["said"], host)

    def test_the_notes_line_names_each_host_as_the_changelog_does(self):
        self.assertEqual(" ".join(info["note"] for info in RG.HOSTS.values()),
                         "mangonel 4x T4 (CUDA 13) mortar RX 9070 XT (HIP) Paul's Tesla P40 (CUDA 12) "
                         "Mac M2 Max (Metal) mortar win11 VM (Windows source build)")


class HostAlias(unittest.TestCase):
    """The here-check (the plan gate-host-alias): a gate started ON a box runs its steps locally when the box's
    hostname differs from the tools' name (Paul's box is hostname "paulish", the tools call it "paul" - the
    12-22 gate ssh'd to a name that does not resolve there).  The host table's aliases are the one source;
    no ssh and no GPU is touched: socket.gethostname and subprocess.run are faked."""

    def _fake_hostname(self, name):
        import socket
        orig = socket.gethostname
        socket.gethostname = lambda: name
        self.addCleanup(setattr, socket, "gethostname", orig)

    def test_every_host_carries_its_own_name_as_an_alias(self):
        for host, info in RG.HOSTS.items():
            self.assertIn(host, info["aliases"], host)

    def test_pauls_box_answers_to_paulish(self):
        self.assertIn("paulish", RG.HOSTS["paul"]["aliases"])

    def test_a_box_is_here_under_its_tools_name(self):
        self._fake_hostname("paul")
        self.assertTrue(RG.host_is_here("paul"))

    def test_a_box_is_here_under_an_alias_and_no_host_is_here_by_accident(self):
        self._fake_hostname("paulish")
        self.assertTrue(RG.host_is_here("paul"))
        self.assertFalse(RG.host_is_here("mangonel"))
        self.assertFalse(RG.host_is_here("mortar"))

    def test_the_domain_part_is_not_the_hostname(self):
        self._fake_hostname("paulish.example.com")
        self.assertTrue(RG.host_is_here("paul"))

    def test_a_case_difference_still_matches(self):
        self._fake_hostname("PAULISH")
        self.assertTrue(RG.host_is_here("paul"))

    def _fake_run(self, calls):
        """RG.subprocess.run faked: the command and the script it was given recorded, a clean exit returned."""
        import subprocess

        class Done:
            returncode, stdout, stderr = 0, "", ""

        def fake(cmd, **kw):
            calls.append((list(cmd), kw.get("input")))
            return Done()

        orig = RG.subprocess.run
        RG.subprocess.run = fake
        self.addCleanup(setattr, RG.subprocess, "run", orig)

    def test_ssh_run_runs_a_local_host_without_ssh(self):
        self._fake_hostname("paulish")
        calls = []
        self._fake_run(calls)
        rc, out = RG.ssh_run("paul", "echo hi\n")
        self.assertEqual((rc, out), (0, ""))
        self.assertEqual(calls, [(RG.remote_shell("paul"), "echo hi\n")])   # (as the run_as user, no ssh)
        self.assertNotIn("ssh", calls[0][0])

    def test_ssh_run_still_sshes_to_another_host(self):
        self._fake_hostname("paulish")
        calls = []
        self._fake_run(calls)
        RG.ssh_run("mortar", "echo hi\n")
        self.assertEqual(calls[0][0][:4], ["ssh", "-o", "ConnectTimeout=10", "mortar"])
        self.assertEqual(calls[0][0][4:], RG.remote_shell("mortar"))


class StepOrder(unittest.TestCase):
    def test_the_default_steps_in_order(self):
        # (an rc tag gets the soak step by default - the plan gate-soak-betas: every RC that looks ready to go
        #  gets the 15-30 minute load test)
        self.assertEqual([name for name, _ in RG.steps_for("mangonel", "v1.3.0-rc8", knobs())],
                         list(STEP_NAMES) + ["soak"])

    def test_load_is_the_extra_step_and_only_with_load(self):
        self.assertNotIn("load", steps())
        self.assertEqual([name for name, _ in RG.steps_for("mangonel", "v1.3.0-rc8", knobs(load=True))],
                         list(STEP_NAMES) + ["load", "soak"])

    def test_the_win_steps_in_order(self):
        self.assertEqual([name for name, _ in RG.steps_for("win", "v1.3.0-rc8", knobs())],
                         list(WIN_STEP_NAMES) + ["soak"])
        self.assertEqual([name for name, _ in RG.steps_for("win", "v1.3.0-rc8", knobs(load=True))],
                         list(WIN_STEP_NAMES) + ["load", "soak"])


class UpdateStep(unittest.TestCase):
    def test_the_stock_install_and_update_commands(self):
        s = steps()["update"]
        self.assertIn(f"git clone {RG.REPO_URL}", s)                 # (the README's stock clone line)
        self.assertIn("git fetch origin --tags", s)
        self.assertIn("git checkout v1.3.0-rc8", s)
        self.assertIn("./saguaro.sh --yes --no-start", s)             # (a new install: the stock installer)
        self.assertIn("./saguaro.sh --update --ref v1.3.0-rc8", s)    # (an existing one: the stock update, every config)
        self.assertIn(f'BETA={BETA}', s)
        self.assertTrue(s.startswith("set -e"))                       # (a failed clone/checkout fails the step)

    def test_the_ref_is_quoted(self):
        a = knobs()
        s = dict(RG.steps_for("mangonel", "v1.0; rm -rf /", a))["update"]
        self.assertIn("'v1.0; rm -rf /'", s)
        self.assertNotIn(" rm -rf /", s.replace("'v1.0; rm -rf /'", ""))

    def test_the_beta_dir_is_quoted_too(self):
        s = dict(RG.steps_for("mangonel", "v1.3.0-rc8", knobs(beta="/opt/llm/my beta")))["update"]
        self.assertIn("BETA='/opt/llm/my beta'", s)


class StockStartStep(unittest.TestCase):
    def test_a_fresh_stock_start_one_chat_and_stop(self):
        s = dict(RG.steps_for("mortar", "v1.3.0-rc8", knobs()))["stock-start"]
        self.assertIn('./saguaro.sh --config "$CFG" --port 8091', s)   # the stock start, on the gate's port
        self.assertNotIn("serve/server.py", s)                          # never the server directly
        self.assertNotIn('if ! curl', s)                                # never reuses an already-up server
        self.assertIn("/health", s)
        self.assertIn("/v1/chat/completions", s)
        self.assertIn('kill -- -"$started"', s)
        self.assertEqual(s.count('setsid nohup ./saguaro.sh --config "$CFG" --port 8091'), 1)
        self.assertEqual(s.count("/v1/chat/completions"), 1)
        self.assertLess(s.index("PORT=8091"), s.index('setsid nohup ./saguaro.sh'))
        self.assertNotIn("second-card", s)                              # mortar has one card

    def test_a_second_card_start_on_a_multi_card_host(self):
        s = dict(RG.steps_for("mangonel", "v1.3.0-rc8", knobs()))["stock-start"]
        self.assertIn('c["gpu"]=[1]', s)
        self.assertIn("stock-start-second-card.json", s)
        self.assertTrue(RG.host_has_second_card("mangonel"))
        self.assertFalse(RG.host_has_second_card("paul"))
        self.assertFalse(RG.host_has_second_card("mac"))
        # both starts run: the picked config first, as picked, then the card-1 copy -
        # two full start/chat/stop cycles, not the second replacing the first
        self.assertEqual(s.count('setsid nohup ./saguaro.sh --config "$CFG" --port 8091'), 2)
        self.assertEqual(s.count("/v1/chat/completions"), 2)
        self.assertEqual(s.count('kill -- -"$started"'), 4)   # a timeout kill and a stop kill per cycle
        first = s.index('echo "the stock start: ./saguaro.sh --config $CFG --port 8091')
        second_card = s.index("stock-start-second-card.json")
        second = s.index('echo "the stock start on the second card (gpu [1]):')
        self.assertLess(first, second_card)
        self.assertLess(second_card, second)
        # $PORT is set before the first start, so _port_free() in a timeout branch can expand it
        self.assertLess(s.index("PORT=8091"), s.index('setsid nohup ./saguaro.sh'))
        self.assertLess(s.index("PORT=8091"), s.index('lsof -ti ":$PORT"'))

    def test_the_win_stock_start_skips_without_a_card(self):
        s = dict(RG.steps_for("win", "v1.3.0-rc8", knobs()))["stock-start"]
        self.assertIn("SKIP stock-start", s)
        self.assertIn("saguaro.py --config", s)
        self.assertIn("/v1/chat/completions", s)


class BuildLogStep(unittest.TestCase):
    def test_the_stop_and_error_markers(self):
        s = steps()["build-log"]
        self.assertIn("saguaro-setup.log", s)
        self.assertIn(r"\[X\]", s)                                     # (the setup's stop marker)
        self.assertIn("build-engine.log", s)
        self.assertIn("build-vision.log", s)
        self.assertIn("error:", s)
        self.assertIn("ninja: build stopped", s)
        self.assertIn("exit $rc", s)

    def test_a_clean_run_and_a_stopped_one(self):
        """The generated script's logic, run here (bash only, no ssh): clean logs pass, a [X] or an error line
        fails, and a missing log (nothing compiled this run) passes."""
        if not HAS_BASH:
            self.skipTest("no bash")
        with tempfile.TemporaryDirectory() as t:
            script = RG._step_build_log("'" + t + "'")

            def run(files):
                for f in Path(t).glob("*"):
                    f.unlink()
                for name, text in files.items():
                    (Path(t) / name).write_text(text)
                p = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
                return p.returncode, p.stdout

            rc, _ = run({"saguaro-setup.log": "  [ok] built\n",
                         "build-engine.log": "[12/208] Building\nwarning: unused variable\n"})
            self.assertEqual(rc, 0)
            rc, out = run({"saguaro-setup.log": "  [X]  command failed (exit 1): cmake\n"})
            self.assertEqual(rc, 1)
            self.assertIn("the setup stopped", out)
            rc, out = run({"build-engine.log": "/x.cpp:1:1: error: no such kernel\n"})
            self.assertEqual(rc, 1)
            self.assertIn("the compile stopped", out)
            rc, _ = run({})
            self.assertEqual(rc, 0)


class ReportStep(unittest.TestCase):
    def test_the_report_command_and_its_file(self):
        s = steps()["report"]
        self.assertIn("./saguaro.sh --report", s)
        self.assertIn("saguaro-report.txt", s)
        self.assertIn(f'BETA={BETA}', s)


class ServedSmokeStep(unittest.TestCase):
    def test_the_install_config_and_root(self):
        s = steps()["served-smoke"]
        self.assertIn("tools/qwen4/served_smoke.py", s)
        self.assertIn('--config "$CFG"', s)                           # (the install's own run config)
        self.assertIn('--root "$BETA"', s)                            # (the install's own server.py, not a dev tree's)
        self.assertIn("--port 8091", s)
        self.assertIn(f"BETA={BETA}", s)
        self.assertNotIn("--gguf", s)

    def test_a_named_config_is_used(self):
        s = steps(config="/b/c.json")["served-smoke"]
        self.assertIn("CFG=/b/c.json", s)

    def test_the_port_knob(self):
        self.assertIn("--port 8123", steps(port=8123)["served-smoke"])

    def test_a_failed_load_ends_the_wait_with_the_engine_reason(self):
        sys.path.insert(0, str(ROOT / "tools" / "qwen4"))
        import served_smoke as SS   # noqa: E402
        self.assertEqual(SS.load_failure("[saguaro] still starting (119 s) - please wait ..."), "")
        why = SS.load_failure("x CUDA1 prompt path: prefill: device buffers for a chunk of 512 tokens do not fit (3 of 15944 MiB)\n"
                              "[saguaro] the model failed to load: the engine exited before it was ready\n")
        self.assertIn("do not fit", why)
        self.assertIn("failed to load", why)

class MonitorStep(unittest.TestCase):
    def test_the_cli_and_the_config_resolution(self):
        s = steps()["monitor"]
        self.assertIn("./saguaro.sh monitor --once --config \"$CFG\"", s)
        self.assertIn('CFG=$("$BETA/.venv/bin/python" -c \'import sys; sys.path.insert(0, "tools"); import config_names; '
                      'ps = config_names.list_configs("."); '
                      'print(max(ps, key=lambda p: p.stat().st_mtime) if ps else "")\' 2>/dev/null)', s)   # (the most recently used, by the install's own list: the sidecars beside a config are not configs)
        self.assertIn("/health", s)

    def test_an_explicit_config_is_used_as_given_and_must_exist(self):
        s = steps(config="/opt/llm/saguaro-beta/saguaro-qwen4.json")["monitor"]
        self.assertIn('CFG=/opt/llm/saguaro-beta/saguaro-qwen4.json', s)
        self.assertIn("is not on the host", s)
        self.assertNotIn("ls -t", s)

    def test_the_start_guard_and_the_stop(self):
        s = steps()["monitor"]
        self.assertIn('setsid nohup ./saguaro.sh --config "$CFG" > saguaro-gate-server.log 2>&1 &', s)
        self.assertIn("command -v setsid", s)                        # (Linux keeps setsid; the choice is made on the host)
        self.assertIn("os.setsid(); os.execvp", s)                   # (macOS has no setsid(1): the install's python leads its own group - 1.3.5-rc4's Mac gate left its server on :8091)
        self.assertIn('nohup ./saguaro.sh --config "$CFG" > saguaro-gate-server.log 2>&1 &', s)
        self.assertIn("started=$!", s)
        self.assertIn("kill -- -\"$started\"", s)                        # (the stock start's stop: SIGTERM, then -9)
        self.assertIn("kill -9", s)
        self.assertIn("seq 1 300", s)                                  # (600 s / 2 s: the default start timeout)
        self.assertIn("seq 1 60", steps(start_timeout=120)["monitor"])

    def test_the_stop_verifies_the_port_is_free_and_names_what_holds_it(self):
        s = steps()["monitor"]
        self.assertIn('lsof -ti ":$PORT"', s)                        # (the port check after the group stop)
        self.assertIn("still held after the stop", s)
        self.assertIn("ps -p", s)                                    # (the holder is named, not just killed)
        self.assertIn("kill $holders", s)
        self.assertIn("kill -9 $holders", s)
        self.assertGreater(s.rindex('lsof -ti ":$PORT"'), s.rindex('kill -9 -- -"$started"'))   # (the stop's check runs after the group stop)

    def test_the_port_comes_from_the_config(self):
        s = steps()["monitor"]
        self.assertIn('json.load(open(sys.argv[1])).get("port", 8080)', s)


class PageStep(unittest.TestCase):
    """t3: the gate's smoke loads the web page headless - tools/page_check.py against the install's own server,
    the browser check before any start (a host with no browser, the Mac, never pays for a model load), the
    server started and stopped as the monitor step does."""

    def test_the_page_check_runs_against_the_install_own_port(self):
        s = steps()["page"]
        self.assertIn('"$BETA/.venv/bin/python" tools/page_check.py "http://127.0.0.1:$PORT"', s)
        self.assertIn(f'BETA={BETA}', s)
        self.assertIn(f"BETA={BETA}\ncd \"$BETA\" || exit 1\n", s)   # (after the prod-clear block: page starts a server)

    def test_the_browser_gate_skips_cleanly_before_any_start(self):
        s = steps()["page"]
        self.assertIn("page_check.find_browser()", s)               # (the tool's own browser pick: one source)
        self.assertIn("SKIP page:", s)
        self.assertIn("by hand", s)                                 # (the clear message where no browser exists)
        self.assertLess(s.index("SKIP page:"), s.index("nohup ./saguaro.sh"))   # (the gate runs first: no start)
        self.assertIn('exit 0\nfi', s)                              # (a SKIP is a pass, not a failed release)

    def test_the_server_is_started_and_stopped_as_the_monitor_step_does(self):
        s = steps()["page"]
        self.assertIn('setsid nohup ./saguaro.sh --config "$CFG" > saguaro-gate-server.log 2>&1 &', s)
        self.assertIn("command -v setsid", s)
        self.assertIn("os.setsid(); os.execvp", s)                   # (the Mac path: no setsid(1) on macOS)
        self.assertIn('nohup ./saguaro.sh --config "$CFG" > saguaro-gate-server.log 2>&1 &', s)
        self.assertIn("started=$!", s)
        self.assertIn("/health", s)
        self.assertIn('kill -- -"$started"', s)
        self.assertIn("kill -9", s)
        self.assertIn('lsof -ti ":$PORT"', s)                        # (the port verified free after the stop)
        self.assertIn("ps -p", s)                                    # (whatever holds it is named)
        self.assertIn('json.load(open(sys.argv[1])).get("port", 8080)', s)      # (the port from the config)

    def test_the_config_resolution_is_the_monitor_step_s(self):
        self.assertIn('CFG=$("$BETA/.venv/bin/python" -c \'import sys; sys.path.insert(0, "tools"); import config_names; '
                      'ps = config_names.list_configs("."); '
                      'print(max(ps, key=lambda p: p.stat().st_mtime) if ps else "")\' 2>/dev/null)', steps()["page"])
        s = steps(config="/opt/llm/saguaro-beta/saguaro-qwen4.json")["page"]
        self.assertIn('CFG=/opt/llm/saguaro-beta/saguaro-qwen4.json', s)
        self.assertIn("is not on the host", s)
        self.assertNotIn("ls -t", s)

    def test_the_step_verdict_is_the_page_check_s(self):
        s = steps()["page"]
        self.assertIn("rc=$?", s)
        self.assertIn("exit $rc", s)                                # (the stop block runs between them)
        self.assertLess(s.index("rc=$?"), s.index("exit $rc"))


class RestartSavesStep(unittest.TestCase):
    def test_the_vision_smoke_saves_on_the_install_config(self):
        s = steps()["restart-saves"]
        self.assertIn("tools/qwen4/vision_smoke.py", s)
        self.assertIn('--config "$CFG"', s)
        self.assertIn("--saves", s)
        self.assertIn("--port 8091", s)
        self.assertNotIn("saves_check.py", s)

class LongAnswerStep(unittest.TestCase):
    """PLAN-metal-slot-watchdog's gate step: one long answer (thinking on, the token budget from --long-tokens)
    through tools/qwen4/long_answer_check.py on the install's own config, the tool's server on the gate's own
    port - the engine log scanned for the watchdog's "no progress for" line after it."""

    def test_the_long_answer_check_on_the_install_config(self):
        s = steps()["long-answer"]
        self.assertIn("tools/qwen4/long_answer_check.py", s)
        self.assertIn('--config "$CFG"', s)
        self.assertIn("--root", s)
        self.assertIn("--port 8091", s)
        self.assertIn("--max-tokens 6000", s)                             # (the plan: ~6000)
        self.assertIn("--max-tokens 3000", steps(long_tokens=3000)["long-answer"])

    def test_the_port_knob_reaches_it(self):
        self.assertIn("--port 8123", steps(port=8123)["long-answer"])

class LongCtxStep(unittest.TestCase):
    """The long-ctx step (PLAN-gate-longctx, the 12-15 RCA's item D; per engine since the plan
    p0-gm-per-engine item 1): tools/qwen4/long_ctx_check.py once per production engine the install carries
    (QFN/Qwen4, DS4, GLM - tools/config_names.py's engine_plan, each named in the output) on the install's own
    config - the configured context proved (one conversation to 200K, one to the configured --max-context, a
    restart with it restored from the engine's saved-conversation folder, two >=128K at once) - the tool's
    server on the gate's own port, prod-clear around it like every model step."""

    def test_the_long_ctx_check_on_the_install_config(self):
        s = steps()["long-ctx"]
        self.assertIn("tools/qwen4/long_ctx_check.py", s)
        self.assertIn('--config "$LONGCTX_CFG"', s)   # (the given config, or the derived VALID one - see DerivedConfig)
        self.assertIn('--root "$BETA"', s)
        self.assertIn("--port 8091", s)
        self.assertIn("--long-tokens 200000", s)                             # (the plan: 200K)
        self.assertIn("--long-tokens 262144", steps(longctx_tokens=262144)["long-ctx"])
        self.assertIn("--timeout 3600", s)
        self.assertIn("--timeout 600", steps(longctx_timeout=600)["long-ctx"])

    def test_the_step_runs_every_production_engine_named(self):
        """The plan p0-gm-per-engine item 1: the step's list comes from the install's own configs (one per
        production engine family), and each engine is named in the output."""
        s = steps()["long-ctx"]
        self.assertIn("tools/config_names.py --engine-plan", s)              # (the install's per-engine plan)
        self.assertIn("long-ctx [$ENGINE]", s)                               # (each engine named in the output)
        self.assertIn("while IFS=$'\\t' read -r ENGINE CFG", s)
        self.assertIn('done <<< "$PLAN"', s)
        self.assertIn("exit $RC", s)                                         # (one engine's FAIL fails the step)
        self.assertIn("no production engine config", s)                      # (an install without one says so)

    def test_the_prepared_session_is_used_when_the_install_carries_one(self):
        """The plan p0-gm-per-engine item 2: the max_context conversation comes from the per-release saved file
        (<beta>/longctx-session-<engine>, prepare_long_session.py's artifact) when it is there - restored, not
        grown again - and the step says so when it is not."""
        s = steps()["long-ctx"]
        self.assertIn('SESS="$BETA/longctx-session-$ENGINE"', s)
        self.assertIn('--prepared-session "$SESS"', s)
        self.assertIn("[ -d \"$SESS\" ]", s)
        self.assertIn("prepare_long_session.py", s)                          # (the NOTE names the builder)
        self.assertIn("grown live", s)                                       # (without the artifact: live, said)

    def test_a_named_config_covers_its_engine_alone(self):
        s = steps(config="saguaro-qwen4-35b-a3b.json")["long-ctx"]
        self.assertIn("tools/config_names.py --engine-plan --config \"$CFG\"", s)

    def test_a_config_given_as_a_full_path_is_the_install_config(self):
        """1.4.0-beta.1's gate failure on mangonel and Paul: `--config /opt/llm/saguaro-beta/<stem>.json` left
        the step's plan empty - "no production engine config in /opt/llm/saguaro-beta" - although the config is
        there, because the install's own list carries bare names and the plan compared the whole path to them.
        The step still passes the path through as $CFG, and the plan command it runs - here, for real, on a temp
        install (the step's own shape: the cwd is the install, --root is left at ".") - plans that config's
        engine; a config of another folder is no match and the command says why on stderr."""
        full = str(Path(BETA) / "saguaro-qwen4-gate-p8.json")
        s = steps(config=full)["long-ctx"]
        self.assertIn("tools/config_names.py --engine-plan --config \"$CFG\"", s)
        self.assertIn("CFG=" + full, s)                                      # (the path reaches the plan as $CFG)
        with tempfile.TemporaryDirectory() as here, tempfile.TemporaryDirectory() as elsewhere:
            p = config_file(here, "saguaro-qwen4-gate-p8.json")
            twin = config_file(elsewhere, "saguaro-qwen4-gate-p8.json")
            rc, out, err = engine_plan_cmd(here, str(p))
            # (the config the gate named: its engine, the config as the install lists it - under --root ".")
            self.assertEqual((rc, out, err), (0, "qfn\tsaguaro-qwen4-gate-p8.json", ""))
            rc, out, err = engine_plan_cmd(here, str(twin))
            self.assertEqual((rc, out), (0, ""))                             # (another folder's config: no match)
            self.assertIn("is under", err)                                   #  and the command says where it looked
            self.assertIn(str(elsewhere), err)
            self.assertIn(str(Path(here).resolve()), err)
            rc, out, err = engine_plan_cmd(here, "saguaro-qwen4-gate-p8.json")   # (the bare name still works)
            self.assertEqual((rc, out, err), (0, "qfn\tsaguaro-qwen4-gate-p8.json", ""))

    def test_the_step_follows_long_answer_and_is_a_model_step(self):
        names = [name for name, _ in RG.steps_for("mangonel", "v1.3.0-rc8", knobs())]
        self.assertIn("long-ctx", names)
        self.assertGreater(names.index("long-ctx"), names.index("long-answer"))
        self.assertIn("long-ctx", RG.MODEL_STEPS)                            # (prod-clear around it, the holds, the win card gate)

    def test_the_win_step_skips_without_a_card_and_runs_the_tool(self):
        s = win_steps()["long-ctx"]
        self.assertIn("SKIP long-ctx:", s)
        self.assertIn('tools\\qwen4\\long_ctx_check.py --config "$CFG" --root "$BETA" --port 8091 '
                      '--long-tokens 200000 --timeout 3600', s)
        self.assertLess(s.index("SKIP long-ctx:"), s.index("saguaro-*.json"))   # (the SKIP precedes the work)


class EnginePlan(unittest.TestCase):
    """tools/config_names.py's engine_plan (the plan p0-gm-per-engine item 1): the GM step's per-engine list -
    one config per production engine family (qfn / deepseek / glm), the most recently used per family, the
    non-production families out, --config narrowing to one."""

    def _install(self, d, name, family, exe, mtime):
        p = Path(d) / name
        p.write_text(json.dumps({"exe": exe, "args": ["--max-context", "262144"],
                                 "installer": {"family": family}}), encoding="utf-8")
        import os
        os.utime(p, (mtime, mtime))
        return p

    def test_one_per_production_family_newest_wins(self):
        with tempfile.TemporaryDirectory() as d:
            old = self._install(d, "saguaro-deepseek-v41.json", "deepseek", "build/ds4/saguaro-ds4", 100)
            self._install(d, "saguaro-ds4.json", "deepseek", "build/ds4/saguaro-ds4", 300)
            self._install(d, "saguaro-qwen4-35b.json", "qwen", "build/qfn/saguaro-qfn", 200)
            self._install(d, "saguaro-glm-53.json", "glm", "build/glm/saguaro-glm", 150)
            self._install(d, "saguaro-ik2-mini.json", "ik2", "build/ik2/saguaro-ik2", 400)
            plan = CN.engine_plan(d)
            self.assertEqual([(fam, p.name) for fam, p in plan],
                             [("qfn", "saguaro-qwen4-35b.json"),
                              ("deepseek", "saguaro-ds4.json"),      # (the newer of the two DS4 configs)
                              ("glm", "saguaro-glm-53.json")])       # (ik2 is not a production engine here)

    def test_the_production_order_is_fixed(self):
        with tempfile.TemporaryDirectory() as d:
            self._install(d, "saguaro-glm-53.json", "glm", "build/glm/saguaro-glm", 100)
            self._install(d, "saguaro-qwen4-35b.json", "qwen", "build/qfn/saguaro-qfn", 200)
            plan = CN.engine_plan(d)
            self.assertEqual([fam for fam, _ in plan], ["qfn", "glm"])

    def test_only_narrows_to_one_config(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._install(d, "saguaro-qwen4-35b.json", "qwen", "build/qfn/saguaro-qfn", 100)
            self._install(d, "saguaro-glm-53.json", "glm", "build/glm/saguaro-glm", 200)
            cn = CN
            self.assertEqual(cn.engine_plan(d, only=p.name), [("qfn", p)])
            self.assertEqual(cn.engine_plan(d, only="qwen4-35b"), [("qfn", p)])   # (the display name)
            self.assertEqual(cn.engine_plan(d, only="saguaro-ik2-none.json"), [])

    def test_an_install_without_configs_is_empty(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(CN.engine_plan(d), [])
            self.assertEqual(CN.engine_plan(Path(d) / "nope"), [])


class ImpossibleConfigSkip(unittest.TestCase):
    """The impossible-config check (the plan p0-gm-per-engine item 1): a model that physically cannot run must
    be refused at load with numbers; the check is not wired into this step yet, so the step's skip line names
    it - and force_config's withdrawn status (Ken 12-17, p3-force UPDATE 1, D-041)."""

    def test_the_skip_line_names_the_planner_and_the_withdrawn_force_config(self):
        line = RG.longctx_impossible_skip()
        self.assertTrue(line.startswith("SKIP impossible-config:"))
        self.assertIn("force_config", line)
        self.assertIn("withdrawn", line)
        self.assertIn("FORCED", line)
        self.assertIn("refused at load with the numbers", line)

class LoadStep(unittest.TestCase):
    def test_the_parity_load_command(self):
        s = steps(load=True)["load"]
        self.assertIn("tools/parity_load.py", s)
        self.assertIn("SKIP load", s)                                  # (a tree without the tool skips, not fails)
        self.assertIn("--steady-s 120", s)
        self.assertIn("--steady-s 300", steps(load=True, steady_s=300)["load"])


class ProdConfigsStep(unittest.TestCase):
    """The P6 item 10 gate check (ref/PLAN-migration.md P6: "no overrides in production configs (gate
    check)"): the beta install's tools/check_production_configs.py over the PRODUCTION install's configs -
    read-only, between the report step and the model steps, and never prod-clear wrapped (it loads nothing)."""

    def test_the_step_runs_the_check_over_the_production_install(self):
        s = steps()["prod-configs"]
        self.assertIn("tools/check_production_configs.py", s)
        self.assertIn(f"--install {RG.PRODUCTION}", s)
        self.assertIn("--after-update", s)                 # (the copies, migrated as the update will)
        self.assertIn(".venv/bin/python", s)               # (the install's own venv python, the house idiom)
        self.assertIn(f"BETA={BETA}", s)

    def test_the_step_passes_the_host_s_cards_as_arch(self):
        # (rc2c-nits-141 C5: the check reads the host's own cards' rows instead of probing the machine once per
        #  config - a probe that fails (nvidia-smi not answering) left config_archs None and every key passing.
        #  A host with no arch - mac, Metal, where config_archs is frozenset() with no probe - passes none.)
        self.assertIn("--arch sm_75", steps("mangonel")["prod-configs"])     # (4x Tesla T4)
        self.assertIn("--arch gfx1201", steps("mortar")["prod-configs"])     # (RX 9070 XT, HIP)
        self.assertIn("--arch sm_61", steps("paul")["prod-configs"])         # (Tesla P40)
        self.assertNotIn("--arch", steps("mac")["prod-configs"])             # (Metal: no arch, probes as before)

    def test_the_step_sits_between_report_and_the_model_steps_and_is_not_wrapped(self):
        names = [name for name, _ in RG.steps_for("mangonel", "v1.3.0-rc8", knobs())]
        self.assertGreater(names.index("prod-configs"), names.index("report"))
        self.assertLess(names.index("prod-configs"), names.index("served-smoke"))
        self.assertNotIn("prod-configs", RG.MODEL_STEPS)
        self.assertNotIn("CLAIM release-gate", steps()["prod-configs"])

    def test_the_win_host_has_no_prod_configs_step(self):
        # (the Windows VM carries no production install)
        self.assertNotIn("prod-configs", [name for name, _ in RG.steps_for("win", "v1.3.0-rc8", knobs())])


class KeepWorkPropagation(unittest.TestCase):
    """The plan tools-tmp-cleanup: the gate's --keep-work keeps the run's work folders too - it propagates to
    the step tools' invocations (the tools' own --keep-work, their paths print then); without it the steps run
    as before and their folders go when they end."""

    def test_the_step_tools_get_the_keep_flag_only_when_asked(self):
        for name in ("prod-configs", "served-smoke", "restart-saves", "long-answer", "long-ctx"):
            with self.subTest(step=name):
                self.assertNotIn("--keep-work", steps()[name])
                self.assertIn("--keep-work", steps(keep_work=True)[name])

    def test_the_win_steps_get_the_keep_flag_too(self):
        for name in ("served-smoke", "restart-saves", "long-answer", "long-ctx"):
            with self.subTest(step=name):
                self.assertNotIn("--keep-work", win_steps()[name])
                self.assertIn("--keep-work", win_steps(keep_work=True)[name])


class ProdClear(unittest.TestCase):
    """The plans gate-prod-stop and gate-inflight-check: around the steps that load a model (served-smoke,
    monitor, page, restart-saves, long-answer, load) the gate claims the cards, waits on the server's own
    /metrics for nothing to be in flight (InflightWait), stops production and ALWAYS restores it (a trap EXIT -
    the script's try/finally).  No ssh and no systemctl is ever really called: the scripts are asserted as text
    and syntax-checked (SyntaxOfTheGeneratedScripts); run_host's own logic is tested with ssh_run mocked
    (RunHost)."""

    def test_only_the_model_steps_are_wrapped(self):
        for host in ("mangonel", "mortar", "paul"):
            for name, script in RG.steps_for(host, "v1.3.0-rc8", knobs()):
                self.assertEqual("CLAIM release-gate" in script,
                                 name in ("stock-start", "served-smoke", "monitor", "page", "restart-saves",
                                          "long-answer", "long-ctx", "ram-growth", "soak"),
                                 (host, name))
            d = dict(RG.steps_for(host, "v1.3.0-rc8", knobs(load=True)))
            self.assertIn("CLAIM release-gate", d["load"])

    def test_the_mac_is_unchanged(self):
        for name, script in RG.steps_for("mac", "v1.3.0-rc8", knobs(load=True)):
            self.assertNotIn("CLAIM release-gate", script)
            self.assertNotIn("systemctl", script)
            self.assertNotIn("gpu-status", script)

    def test_the_claim_line_and_its_removal(self):
        s = steps()["served-smoke"]
        self.assertIn("GATE_REF=v1.3.0-rc8", s)
        self.assertIn('GATE_CLAIM="CLAIM release-gate: $GATE_REF $(date', s)
        self.assertIn("touch /tmp/gpu-status", s)
        self.assertIn('echo "$GATE_CLAIM" >> /tmp/gpu-status', s)
        self.assertIn('grep -vxF "$GATE_CLAIM" /tmp/gpu-status', s)     # (the claim.sh pattern: the exact line out)
        self.assertIn("trap gate_restore EXIT", s)                      # (the try/finally: restored however it ends)

    def test_the_ref_is_quoted_where_the_claim_builds(self):
        s = dict(RG.steps_for("mangonel", "v1.0; rm -rf /", knobs()))["served-smoke"]
        self.assertIn("GATE_REF='v1.0; rm -rf /'", s)                   # (a plain assignment: never re-parsed)
        self.assertNotIn('GATE_CLAIM="CLAIM release-gate: v1.0', s)     # (the claim reads $GATE_REF, never the text)

    def test_mangonel_unloads_its_model_and_holds_its_agent(self):
        s = steps()["served-smoke"]
        self.assertIn(RG.MANGONEL_UNLOAD, s)
        self.assertNotIn("systemctl stop llama-swap", s)                # (it carries live sessions to the other hosts)
        self.assertIn("touch /tmp/mangonel.hold", s)
        self.assertIn("rm -f /tmp/mangonel.hold", s)
        self.assertLess(s.index(RG.MANGONEL_UNLOAD), s.index("served_smoke.py"))
        self.assertLess(s.index("trap gate_restore EXIT"), s.index("served_smoke.py"))

    def test_a_preexisting_hold_is_left_alone(self):
        """PLAN-gate-only-142: the hold is removed only when this run created it - a hold another run
        already had (its agents still held) survives the step's trap."""
        for host in ("mangonel", "mortar"):
            s = steps(host=host)["served-smoke"]
            self.assertIn(f"[ -e /tmp/{host}.hold ]", s)
            self.assertLess(s.index(f"[ -e /tmp/{host}.hold ]"), s.index(f"touch /tmp/{host}.hold"))
            self.assertIn("GATE_HOLD_OWNED=1", s)
            # the trap removes it only under GATE_HOLD_OWNED=1 (set only on the create branch)
            self.assertIn('if [ "${GATE_HOLD_OWNED:-}" = 1 ]; then', s)
            self.assertLess(s.index('if [ "${GATE_HOLD_OWNED:-}" = 1 ]; then'),
                            s.index(f"rm -f /tmp/{host}.hold"))
        self.assertEqual(RG._hold_take_script("/tmp/paul.hold"),
                         "if [ -e /tmp/paul.hold ]; then echo preexisting; "
                         "else touch /tmp/paul.hold && echo created; fi")
        self.assertTrue(RG._hold_owned(0, "created\n"))
        self.assertFalse(RG._hold_owned(0, "preexisting\n"))
        self.assertFalse(RG._hold_owned(1, "created\n"))

    def test_every_host_takes_the_card_hold_before_production_stops_and_gives_it_back(self):
        for host in ("mangonel", "mortar", "paul"):
            s = steps(host=host)["served-smoke"]
            take = s.index("card_hold.py")
            self.assertIn("take --who release-gate", s, host)
            self.assertIn('export SAGUARO_HOLD_TOKEN="$GATE_HOLD_TOKEN"', s, host)
            self.assertIn('release --token "$GATE_HOLD_TOKEN"', s, host)       # (gate_restore: ours only)
            self.assertLess(s.index("trap gate_restore EXIT"), take, host)
            self.assertLess(take, s.index("served_smoke.py"), host)
            self.assertIn("--pid $$", s, host)                                 # (a killed step ends it)
        self.assertLess(steps()["served-smoke"].index("card_hold.py"), steps()["served-smoke"].index(RG.MANGONEL_UNLOAD))
        self.assertIn("--cards 1 ", steps(host="paul")["served-smoke"])          # (GPU 0 is Paul's own)
        self.assertIn("--cards all ", steps(host="mortar")["served-smoke"])

    @unittest.skipIf(not HAS_BASH, BASH_SKIP)
    def test_the_card_hold_block_runs(self):
        """The block and gate_restore's part under bash, against this tree's tools/card_hold.py in a fake beta: the
        hold is written with the step's pid, the token exported, a second holder refused, the restore ends it."""
        import shutil
        import subprocess
        import tempfile
        d = Path(tempfile.mkdtemp(prefix="rg-card-hold-"))
        self.addCleanup(shutil.rmtree, d, True)
        (d / "beta" / ".venv" / "bin").mkdir(parents=True)
        (d / "beta" / "tools").mkdir()
        (d / "beta" / ".venv" / "bin" / "python").symlink_to(sys.executable)
        (d / "beta" / "tools" / "card_hold.py").symlink_to(Path(RG.__file__).resolve().parent / "card_hold.py")
        a = knobs()
        a.beta = str(d / "beta")
        hold = d / "cards.hold.d"
        script = ("set -u\n" + RG._card_hold_block("mangonel", a, "served-smoke")
                  + 'echo "token=$SAGUARO_HOLD_TOKEN"\n'
                  + 'echo "<<"; cat "$SAGUARO_HOLD_DIR"/*.json; echo; echo ">>"\n'
                  + "gate_restore() {\n" + RG._card_hold_release() + "}\n"
                  + "gate_restore\n"
                  + 'ls "$SAGUARO_HOLD_DIR"/*.json >/dev/null 2>&1 && echo STILL || echo GONE\n')
        env = dict(os.environ, SAGUARO_HOLD_DIR=str(hold))
        env.pop("SAGUARO_HOLD_TOKEN", None)
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        tok = r.stdout.split("token=", 1)[1].split()[0]
        h = json.loads(r.stdout.split("<<", 1)[1].split(">>", 1)[0])
        self.assertEqual((h["who"], h["token"], h["cards"]), ("release-gate", tok, "all"))
        self.assertIn("served-smoke", h["reason"])
        self.assertTrue(r.stdout.rstrip().endswith("GONE"))
        # someone else holds the cards: the step fails at the block, before production is touched
        sys.path.insert(0, str(Path(RG.__file__).resolve().parent))
        import card_hold as CH
        CH.take("another test", who="someone", pid=os.getpid(), env={"SAGUARO_HOLD_DIR": str(hold)})
        r = subprocess.run(["bash", "-c", "set -u\n" + RG._card_hold_block("mangonel", a) + "echo PAST\n"],
                           capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(r.returncode, 1)
        self.assertIn("FAIL: the cards are held for other work", r.stdout)
        self.assertIn("cards held for testing by someone", r.stderr)
        self.assertNotIn("PAST", r.stdout)

    def test_mortar_stops_saguaro_only_if_it_was_active(self):
        s = steps(host="mortar")["served-smoke"]
        self.assertIn("sudo -n systemctl is-active --quiet saguaro", s)
        self.assertIn("sudo -n systemctl stop saguaro", s)
        self.assertIn('if [ "$GATE_WAS_ACTIVE" = 1 ]; then', s)
        self.assertIn("sudo -n systemctl start saguaro", s)
        self.assertNotIn("mangonel.hold", s)                            # (mortar's hold is /tmp/mortar.hold, never mangonel's)

    def test_paul_stops_only_its_qwen4_process_never_llama_swap(self):
        s = steps(host="paul")["served-smoke"]
        self.assertNotIn("systemctl", s)                                # (never the service, never the unload API)
        self.assertNotIn("api/models/unload", s)
        self.assertIn('pgrep -f "serve/server.py.*$P40_CFG"', s)
        self.assertIn("P40_CFG=saguaro-qwen4-35b-a3b-ud-q4_k_xl.json", s)
        self.assertIn("kill $pids", s)                                  # (SIGTERM, wait, then -9)
        self.assertIn("kill -9", s)
        self.assertIn("grep -q saguaro-beta && continue", s)            # (never the gate's own beta install)

    def test_paul_waits_for_a_quiet_log_as_the_fallback(self):
        s = steps(host="paul")["served-smoke"]
        self.assertIn(f"P40_LOG={RG.P40_LOG}", s)
        self.assertIn('-ge 300 ]; then gate_inflight=1', s)                # (no REQUEST line in its log for 5 min)
        self.assertIn(f"exit {RG.AWAY_RC}", s)                             # (still busy: AWAY, never cut a request off)

    def test_paul_rechecks_gpu1_right_before_the_step(self):
        s = steps(host="paul")["served-smoke"]
        self.assertIn("-i 1", s)                                        # (GPU 1: production's card)
        self.assertIn("p40_stop || true", s)                            # (back: stop once more)
        self.assertIn("AWAY: GPU 1 still shows", s)
        self.assertLess(s.index("p40_gpu1_used"), s.index("tools/qwen4/served_smoke.py"))
        self.assertLess(s.index("p40_gpu1_used"), s.index("gate_vram_held"))
        # (PLAN-gate-wait-cards-empty: the recheck waits for the cards to empty between the stop and the
        # re-read - an immediate re-read AWAYs on the tail of the VRAM the stop is still freeing)
        self.assertIn(f"{BETA}/.venv/bin/python {BETA}/tools/gate/cards.py wait --gpus 1"
                      " --below-mib 1024 --timeout-s 180 || true", s)
        self.assertLess(s.index("p40_stop || true"),
                        s.index("tools/gate/cards.py wait --gpus 1"))
        self.assertLess(s.index("tools/gate/cards.py wait --gpus 1"),
                        s.index("AWAY: GPU 1 still shows"))

    def test_the_cards_empty_wait_runs_before_the_step_loads(self):
        # (PLAN-gate-wait-cards-empty: the engine the wrap just stopped may still be releasing VRAM, and a load
        # started then OOMs at init - mangonel g4-saves, ref/mangonel-6-saves-oom.out.  The wait is the shared
        # helper tools/gate/cards.py, run with the install's own venv python, before the step's command and
        # before the VRAM fail-fast; a timeout fails the step; a beta without the helper is a NOTE, not a fail)
        for host in ("mangonel", "mortar", "paul"):
            s = steps(host=host)["served-smoke"]
            self.assertIn(f"{BETA}/.venv/bin/python {BETA}/tools/gate/cards.py wait"
                          + (" --gpus 1" if host == "paul" else "")
                          + " --below-mib 1024 --timeout-s 180 || exit 1", s, host)
            self.assertIn("NOTE: no tools/gate/cards.py in the beta install", s, host)
            self.assertLess(s.index("tools/gate/cards.py wait"),
                            s.index("tools/qwen4/served_smoke.py"), host)
            self.assertLess(s.index("tools/gate/cards.py wait"),
                            s.index("held=$(gate_vram_held)"), host)

    def test_the_vram_check_fails_fast_naming_the_holder(self):
        for host in ("mangonel", "mortar", "paul"):
            s = steps(host=host)["served-smoke"]
            self.assertIn("nvidia-smi --query-gpu=index,memory.used,memory.total", s)
            self.assertIn("rocm-smi --showmeminfo vram", s)
            self.assertIn("another process holds most of a card", s)
            self.assertIn("--query-compute-apps=pid,process_name,used_memory", s)   # (the holder is named)
            self.assertLess(s.index("held=$(gate_vram_held)"),                  # (before the step's command)
                            s.index("tools/qwen4/served_smoke.py"))


class InflightWait(unittest.TestCase):
    """The plan gate-inflight-check: the prod-clear stop waits on the server's OWN /metrics - live.active == 0
    and live.queued == 0 - up to 10 min after the agents' hold, then AWAY (never stop with answers running), and
    the log quiet check is only the fallback when /metrics does not answer.  The 12-10 cuts (4 + 3 production
    answers under --batch) are why: the engine writes no per-second progress then, so the log is quiet while
    answers run.  Asserted as text like every other generated script; the loop's own logic was exercised off-card
    (a fake /metrics, every outside line stubbed) - this module stays pure."""

    def test_every_wrapped_host_waits_on_metrics_before_its_stop(self):
        for host, stop in (("mangonel", RG.MANGONEL_UNLOAD),
                           ("mortar", "sudo -n systemctl stop saguaro"),
                           ("paul", "p40_stop ||")):
            s = steps(host=host)["served-smoke"]
            self.assertIn("gate_metrics_idle", s, host)
            self.assertIn('live.get("active")', s, host)                   # (the server's own state: what the
            self.assertIn('live.get("queued")', s, host)                   #  plan reads, not the log's silence)
            self.assertLess(s.index("gate_metrics_idle() {"), s.index(stop), host)
        d = dict(RG.steps_for("mangonel", "v1.3.0-rc8", knobs()))
        for name in ("served-smoke", "monitor", "page", "restart-saves", "long-answer", "long-ctx", "ram-growth",
                     "soak"):   # (every model step, not only the smoke)
            self.assertIn("gate_metrics_idle", d[name], name)

    def test_the_wait_is_ten_minutes_then_away_never_a_stop(self):
        s = steps()["served-smoke"]
        self.assertIn(f"seq 1 {RG.INFLIGHT_MIN * 60 // RG.INFLIGHT_EVERY}", s)   # (10 min: 120 x 5 s)
        self.assertIn(f"exit {RG.AWAY_RC}", s)
        self.assertIn("AWAY: production still had answers running", s)
        self.assertLess(s.index("AWAY: production still had answers running"),
                        s.index(RG.MANGONEL_UNLOAD))      # (the stop runs only past the wait)

    def test_the_log_check_is_only_the_fallback(self):
        s = steps()["served-smoke"]
        self.assertIn('find "$PLOG" -newermt "-20 seconds"', s)            # (mangonel's log check, kept)
        self.assertLess(s.index("down)"), s.index('find "$PLOG"'))         # (it runs only when /metrics is down)
        p = steps(host="paul")["served-smoke"]
        self.assertIn("saguaro serve: prompt", p)                          # (Paul's REQUEST-line regex, kept)
        self.assertIn("-ge 300", p)
        self.assertLess(p.index("down)"), p.index("saguaro serve: prompt"))
        m = steps(host="mortar")["served-smoke"]
        self.assertNotIn(RG.MANGONEL_LOG, m)                               # (mortar's plan names no log)
        self.assertIn("NOTE: /metrics did not answer", m)                  # (a dead /metrics proceeds, the stop
        self.assertIn("SAGUARO_ENGINE_WRAP_S", m)                          #  is graceful: an answer is wrapped)

    def test_the_endpoints_are_the_hosts_facts(self):
        s = steps()["served-smoke"]
        self.assertIn(f"GATE_METRICS_URL={RG.MANGONEL_METRICS}", s)        # (llama-swap's /upstream/<id>/metrics)
        m = steps(host="mortar")["served-smoke"]
        self.assertIn(f"GATE_METRICS_URL={RG.MORTAR_METRICS}", m)
        p = steps(host="paul")["served-smoke"]
        self.assertIn(f'"{RG.PRODUCTION}/$P40_CFG"', p)                    # (the port from the production config)
        self.assertIn("http://127.0.0.1:$P40_PORT/metrics", p)             # (his server's own port, read-only)

    def test_the_metrics_url_knob_beats_the_default(self):
        s = steps(metrics_url="http://10.0.0.9:9/metrics")["served-smoke"]
        self.assertIn("GATE_METRICS_URL=http://10.0.0.9:9/metrics", s)
        self.assertNotIn(RG.MANGONEL_METRICS, s)
        p = steps(host="paul", metrics_url="http://10.0.0.9:9/metrics")["served-smoke"]
        self.assertIn("GATE_METRICS_URL=http://10.0.0.9:9/metrics", p)
        self.assertNotIn("P40_PORT", p)                                    # (the knob replaces the config read)

    def test_the_key_goes_out_as_x_api_key_and_never_into_a_message(self):
        self.assertIn("GATE_KEY=''", steps()["served-smoke"])              # (no --key-file: no key, no header)
        k = steps(prod_key="sekret")["served-smoke"]
        self.assertIn("-H \"x-api-key: $GATE_KEY\"", k)                    # (the header reads the variable)
        self.assertIn("GATE_KEY=sekret", k)
        self.assertIn('GATE_KEY=\'se kr\'', steps(prod_key="se kr")["served-smoke"])   # (quoted like any text)
        for host in ("mangonel", "mortar", "paul"):                        # (the key is never in an echo/exit)
            s = steps(host=host, prod_key="sekret")["served-smoke"]
            for line in s.splitlines():
                if line.lstrip().startswith(("#", "echo", "exit")):
                    self.assertNotIn("sekret", line)

    def test_the_mac_is_never_wrapped(self):
        for name, script in RG.steps_for("mac", "v1.3.0-rc8", knobs(prod_key="sekret")):
            self.assertNotIn("gate_metrics_idle", script)
            self.assertNotIn("GATE_KEY", script)


class AgentStop(unittest.TestCase):
    """PLAN-gate-tool-fixes-1311 item 2: 12-17 mangonel - the gate unloaded production while the host's
    agents still had open sessions; their retried requests reloaded the model through llama-swap 2 min later
    and the gate's own server found 15 MiB free (the monitor step FAIL).  The hold file alone stopped no
    one: after the hold the gate stops the supervisor's agent runs on that host (the opencode run processes
    whose -m is the host's provider) and waits until none remain, THEN unloads.  The selection is pinned
    here against fake ps output; the generated blocks are asserted as text."""

    PS = ("  4711 opencode run -m mangonel-x --dir /srv\n"
          "  4712 opencode run -m mortar-x --dir /srv\n"
          "  4713 opencode run -m paul-x\n"
          "  5000 bash -s\n"
          "  5001 saguaro-qfn --config /opt/llm/saguaro/saguaro-qwen4.json\n"
          "  5002 opencode run -m mangonel-y extra\n")

    def test_the_selection_takes_the_opencode_runs_whose_m_names_the_host(self):
        pids = RG.agent_stop_pids(self.PS, "mangonel")
        self.assertEqual([p for p, _ in pids], [4711, 5002])
        self.assertIn("opencode run -m mangonel-x", pids[0][1])

    def test_the_selection_takes_the_equals_form_and_ignores_other_providers(self):
        ps = "  9 opencode run -m=mortar-1 x\n  10 opencode run -m mangonel-1 y\n  11 opencode x\n"
        self.assertEqual([p for p, _ in RG.agent_stop_pids(ps, "mortar")], [9])
        self.assertEqual([p for p, _ in RG.agent_stop_pids(ps, "mangonel")], [10])

    def test_the_gate_s_own_processes_never_match(self):
        # (the ssh bash and the ps/python pipeline: no "opencode", no -m)
        ps = "  77 bash -s\n  78 ps -eo pid=,args=\n  79 /opt/llm/saguaro-beta/.venv/bin/python -c import sys\n"
        self.assertEqual(RG.agent_stop_pids(ps, "mangonel"), [])

    def test_the_generated_block_stops_and_waits_before_the_unload(self):
        s = steps()["served-smoke"]
        self.assertIn("touch /tmp/mangonel.hold", s)
        self.assertIn("gate_stop_agents", s)
        self.assertIn("kill $pids", s)
        self.assertIn("agent_stop_pids", s)          # (the selection is release_gate's own, one source)
        self.assertIn("still run after 2 min", s)
        self.assertIn("SIGTERM", s)
        self.assertLess(s.index("gate_stop_agents\n"), s.index(RG.MANGONEL_UNLOAD))
        # (gate-tool-fixes-1311 M1: the selection's exit status is kept - a broken selection (missing beta
        #  python, or an older ref without agent_stop_pids) fails loudly instead of printing nothing and
        #  proceeding to the unload, the 12-17 race reopened silently)
        self.assertIn("pids=$(gate_agent_pids) || gate_agent_selection_failed", s)
        self.assertIn("gate_agent_selection_failed()", s)
        self.assertEqual(s.count("gate_agent_selection_failed"), 3)   # (the definition + both call sites)

    def test_mortar_holds_and_stops_its_agents_too_and_removes_the_hold_after(self):
        s = steps(host="mortar")["served-smoke"]
        self.assertIn("touch /tmp/mortar.hold", s)
        self.assertIn("gate_stop_agents", s)
        self.assertIn("agent_stop_pids", s)
        self.assertIn("rm -f /tmp/mortar.hold", s)   # (the trap's restore removes it)
        self.assertIn("sudo -n systemctl stop saguaro", s)
        self.assertLess(s.index("gate_stop_agents\n"), s.index("sudo -n systemctl stop saguaro"))

    def test_paul_s_script_carries_no_local_hold(self):
        s = steps(host="paul")["served-smoke"]
        self.assertNotIn("gate_stop_agents", s)      # (his agents run on mangonel, held by /tmp/paul.hold there)
        self.assertNotIn("touch /tmp/paul.hold", s)

    def test_the_vram_check_names_who_loaded_the_cards(self):
        for host in ("mangonel", "mortar", "paul"):
            s = steps(host=host)["served-smoke"]
            self.assertIn("ps -o pid=,user=,args=", s, host)
            self.assertLess(s.index("held=$(gate_vram_held)"),          # (in the fail branch, after the hold is found)
                            s.index("ps -o pid=,user=,args="), host)


class DerivedConfig(unittest.TestCase):
    """PLAN-gate-tool-fixes-1311 item 3 (Ken 12-17): the config the gate is given can be over-allocated for
    the box - Paul's 2 x 512K on one P40 is the case to test - and the engine's load-time context check
    warns.  The long-ctx step then runs with a derived VALID config: the same file with --max-context
    reduced to what the box backs, written into the gate's out dir; the gate log names both configs.  The
    warning's words are generate.cpp's own (the RAM check's and the per-card check's)."""

    WARN_RAM = ("saguaro generate: WARNING: the configured --max-context 524288 is not guaranteed at load: "
                "the room is short - the box may not hold every conversation at the full context at once: "
                "it holds 700000 or less for all of them together; the load goes on (a conversation that "
                "grows past what the RAM can pin then may be refused); lower --max-context or the "
                "conversations at once --batch/--parallel allows to make it guaranteed\n")
    WARN_CARD = ("saguaro generate: WARNING: CUDA0: the configured --max-context 524288 cannot be reached on "
                 "this card even after the expert cache gives all it can (the guaranteed context is 400000 "
                 "cells): lower --max-context to 400000 at setup - the box decides at setup, a conversation "
                 "is never refused or truncated mid-answer (RULE: the context wins over the caches)\n")

    def test_the_advice_reads_the_engine_s_own_words(self):
        adv = RG.overalloc_advice(self.WARN_RAM + self.WARN_CARD)
        self.assertEqual(adv, {"total": 700000, "card": 400000, "lower_to": 400000})
        self.assertEqual(RG.overalloc_advice("the model loaded\n"),
                         {"total": None, "card": None, "lower_to": None})

    def test_paul_s_2x512k_derives_to_what_the_box_backs(self):
        args = ["--max-context", "524288", "--session-dir", "/srv/sessions"]
        adv = RG.overalloc_advice(self.WARN_RAM + self.WARN_CARD)
        d = RG.derive_overalloc(args, 2, adv)
        self.assertIsNotNone(d)
        # (the box's 700000 cells for all conversations together, split over the 2 at once - below the
        #  card's 400000 and the engine's own advice, both per-conversation figures)
        self.assertEqual(d["ctx"], 350000)
        self.assertEqual(d["args"][d["args"].index("--max-context") + 1], "350000")
        self.assertEqual(d["args"][:2], ["--max-context", "350000"])
        self.assertEqual(d["parallel"], 2)          # (unchanged: the split already counts them)
        self.assertEqual(d["configured"], 524288)
        self.assertIn("the box holds 700000 cells", d["why"])

    def test_a_config_that_fits_is_not_derived(self):
        args = ["--max-context", "131072"]
        adv = RG.overalloc_advice("the guaranteed context is 262144 of the configured 131072 cells")
        self.assertIsNone(RG.derive_overalloc(args, 1, adv))    # (the guaranteed context covers it)
        self.assertIsNone(RG.derive_overalloc(args, 2, {"total": None, "card": None, "lower_to": None}))
        self.assertIsNone(RG.derive_overalloc(["--session-dir", "/s"], 2, RG.overalloc_advice(self.WARN_RAM)))

    def test_derive_longctx_config_writes_the_derived_file(self):
        (ROOT / "scratch").mkdir(exist_ok=True)
        t = tempfile.TemporaryDirectory(dir=str(ROOT / "scratch"))
        self.addCleanup(t.cleanup)
        tmp = Path(t.name)
        cfg = tmp / "cfg.json"
        cfg.write_text(json.dumps({"args": ["--max-context", "524288", "--session-dir", "/s"],
                                   "parallel": 2, "port": 8080}), encoding="utf-8")
        log = tmp / "engine.log"
        log.write_text(self.WARN_RAM + self.WARN_CARD, encoding="utf-8")
        out = tmp / "out" / "longctx-derived.json"
        self.assertEqual(RG.derive_longctx_config(cfg, log, out), str(out))
        derived = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(derived["args"][derived["args"].index("--max-context") + 1], "350000")
        self.assertEqual(derived["args"][derived["args"].index("--session-dir") + 1], "/s")
        self.assertEqual(derived["parallel"], 2)
        self.assertEqual(derived["port"], 8080)                 # (the same file, only --max-context reduced)
        # (no warning in the log: no derived file, None; an unreadable log too)
        quiet = tmp / "quiet.log"
        quiet.write_text("the model loaded\n", encoding="utf-8")
        self.assertIsNone(RG.derive_longctx_config(cfg, quiet, tmp / "out2" / "x.json"))
        self.assertFalse((tmp / "out2").exists())
        self.assertIsNone(RG.derive_longctx_config(cfg, tmp / "nope.log", tmp / "out3" / "x.json"))

    def test_the_generated_step_runs_the_derived_config_and_names_both(self):
        s = steps()["long-ctx"]
        self.assertIn("derive_longctx_config", s)               # (the derivation is release_gate's own, one source)
        self.assertIn('LONGCTX_CFG="$CFG"', s)
        self.assertIn("--config \"$LONGCTX_CFG\"", s)
        self.assertIn("longctx-derived-$ENGINE.json", s)   # (int-14l: one derived config per engine - 1.4's per-engine long-ctx loop)
        self.assertIn("over-allocated for this box", s)
        self.assertIn("the gate log names both configs", s)
        # (gate-tool-fixes-1311 #5: a config with no "log" key says so instead of silently deriving nothing,
        #  and the derived echo names that the warning read is the install log's newest)
        self.assertIn("the config names no", s)
        self.assertIn("newest such warning", s)
        self.assertLess(s.index('LONGCTX_CFG="$DERIVED"'), s.index("tools/qwen4/long_ctx_check.py"))
        self.assertLess(s.index("LONGCTX_LOG="), s.index("LONGCTXDERIVE"))


class TmpLeftovers(unittest.TestCase):
    """PLAN-gate-tool-fixes-1311 item 1: the 12-17 aborted rc1 gates left 63 GB (mangonel tmpfs) and 25 GB
    (mortar tmpfs) of session saves in /tmp/qwen4-*/ and /tmp/longctx-*/.  The leftover scan on a fake /tmp:
    the previous gate's dirs (the gate's prefixes, carrying sessions/) are listed, the ones a process holds
    open are left alone, and cleaning removes the sessions/ and keeps the logs."""

    def setUp(self):
        (ROOT / "scratch").mkdir(exist_ok=True)
        self.t = tempfile.TemporaryDirectory(dir=str(ROOT / "scratch"))
        self.addCleanup(self.t.cleanup)
        self.tmp = Path(self.t.name)

    def _mk(self, name, sessions=True, log=True):
        d = self.tmp / name
        d.mkdir(parents=True, exist_ok=True)
        if sessions:
            (d / "sessions").mkdir(exist_ok=True)
        if log:
            (d / "server.log").write_text("log of " + name)
        return d

    def test_the_scan_finds_the_previous_gates_dirs_and_only_those(self):
        a = self._mk("qwen4-served-1")
        b = self._mk("longctx-2")
        self._mk("qwen4-no-sessions", sessions=False)   # (no sessions/: nothing to clean, not listed)
        self._mk("other-dir")                           # (not the gate's)
        self.assertEqual(RG.leftover_session_dirs(self.tmp), [b, a])   # (sorted: longctx-2 before qwen4-served-1)

    def test_a_dir_a_process_holds_open_is_left_alone(self):
        a = self._mk("qwen4-served-1")
        busy = {a}
        self.assertEqual(RG.leftover_session_dirs(self.tmp, busy=lambda d: d in busy), [])

    def test_cleaning_removes_the_sessions_and_keeps_the_logs(self):
        a = self._mk("qwen4-served-1")
        b = self._mk("longctx-2")
        self.assertEqual(RG.clean_leftovers(self.tmp), [b, a])   # (sorted, as the scan)
        self.assertFalse((a / "sessions").exists())
        self.assertFalse((b / "sessions").exists())
        self.assertEqual((a / "server.log").read_text(), "log of qwen4-served-1")
        self.assertTrue(a.is_dir())                     # (the folder itself stays - the logs live there)

    def test_the_generated_block_scans_tmp_says_so_and_runs_before_the_first_model_step(self):
        s = steps()["stock-start"]                      # (the first model step now: the scan rides on it)
        self.assertIn("gate_tmp_leftovers", s)
        self.assertIn("for d in /tmp/qwen4-* /tmp/longctx-*", s)
        self.assertIn('rm -rf "$d/sessions"', s)
        self.assertIn("logs kept", s)
        self.assertIn("/proc/", s)                      # (the in-use check: no process has it open)
        self.assertLess(s.index("gate_tmp_leftovers"), s.index('./saguaro.sh --config "$CFG"'))
        for name in ("served-smoke", "monitor", "page", "restart-saves", "long-answer", "long-ctx", "soak"):
            self.assertNotIn("gate_tmp_leftovers", steps()[name], name)
        # (gate-tool-fixes-1311 #2: the delete is checked and announced after - the old line announced
        #  "deleted" before rm -rf and never checked it)
        self.assertIn('if rm -rf "$d/sessions"; then', s)
        self.assertIn("could not be removed", s)
        # (gate-tool-fixes-1311 #3: one find pass per probe instead of a readlink fork per /proc fd per
        #  dir - the old shape was O(dirs x procs x fds) and could stall minutes on a busy host)
        self.assertIn('-lname "$d/*"', s)
        self.assertNotIn('for l in "$p/cwd" "$p/fd"/*', s)   # (the fork-per-fd loop is gone)

    def test_the_mac_and_the_win_never_get_the_scan(self):
        for name, script in RG.steps_for("mac", "v1.3.0-rc8", knobs()):
            self.assertNotIn("gate_tmp_leftovers", script, name)
        for name, script in RG.steps_for("win", "v1.3.0-rc8", knobs()):
            self.assertNotIn("gate_tmp_leftovers", script, name)


class SaveRoom(unittest.TestCase):
    """PLAN-gate-tool-fixes-1311 item 1's room check: before a saving model step loads anything, the session
    folder's filesystem must hold the step's largest save plus the engine's keep-free reserve - FAIL with the
    numbers if not (12-17: a tmpfs /tmp filled by earlier steps left ~0 free and the session saves were
    refused)."""

    def test_the_arithmetic_is_the_plan_s(self):
        ok, free, need = RG.room_for_saves(20 * 1024 * 1024, 512, 16)
        self.assertTrue(ok)
        self.assertEqual(need, (512 + 16 * 1024) * 1024)
        ok, free, need = RG.room_for_saves(1024, 4096, 16)   # (a tmpfs filled by earlier steps: ~0 free)
        self.assertFalse(ok)
        self.assertEqual(free, 1024)

    def test_every_saving_step_checks_room_before_it_loads(self):
        for name, save in RG.STEP_SAVE_MIB.items():
            s = steps()[name]
            self.assertIn("df -Pk", s, name)
            self.assertIn("SAGUARO_SESSION_KEEP_FREE_GB", s, name)
            self.assertIn(f"({save} + GATE_KEEP_FREE_GB * 1024) * 1024", s, name)
            self.assertIn("the session saves would be refused", s, name)
            self.assertIn("disk full at $GATE_SAVE_DIR", s, name)   # (point 3: named as disk full, with the path)
            self.assertLess(s.index("GATE_FREE_KB"), s.index("tools/qwen4/"), name)
            # the room check runs BEFORE the card hold, so a full disk never reaches its "cards are held"
            self.assertLess(s.index("GATE_FREE_KB"), s.index("GATE_HOLD_TOKEN=$("), name)   # (the take, not the trap's release)

    def test_disk_full_message_and_detection(self):
        self.assertEqual(RG.disk_full_message("/beta", 12, 34), "disk full at /beta: 12 MiB free (34 MiB needed)")
        self.assertEqual(RG.disk_full_message("/beta", 12), "disk full at /beta: 12 MiB free")
        self.assertTrue(RG.disk_full_in("No space left on device"))
        self.assertTrue(RG.disk_full_in("ENOSPC"))
        self.assertFalse(RG.disk_full_in("the cards are held"))

    def test_the_steps_without_a_tmp_session_folder_do_not_check(self):
        for name in ("monitor", "page", "load", "soak"):
            self.assertNotIn("GATE_KEEP_FREE_GB", steps(load=True)[name], name)

    def test_the_keep_free_default_is_the_engine_s_own(self):
        self.assertEqual(RG.KEEP_FREE_GB, 16)             # (session_dir.hpp's kDirKeepFree)
        self.assertIn('${SAGUARO_SESSION_KEEP_FREE_GB:-16}', steps()["long-ctx"])


class SaveRoomPrecheck(unittest.TestCase):
    """PLAN-g4-pressure-cleanup's disk-space pre-check: the checks that run a saving step (p3_exit's
    gm/g4-saves/g4-smoke - their _wrap carries no _save_room_block) are refused BEFORE anything is claimed,
    stopped or loaded when the filesystem holding the step's session saves has less than (the expected saves +
    SAVE_CHECK_MARGIN_GB) free, instead of a misleading FAIL mid-run when the saves refuse on a full disk
    (12-22: a full disk failed g4-saves, "auto session cap 0 MiB")."""

    def test_the_margin_is_the_plan_s(self):
        self.assertEqual(RG.SAVE_CHECK_MARGIN_GB, 20)

    @unittest.skipIf(not HAS_BASH, BASH_SKIP)
    def test_the_need_arithmetic_is_room_for_saves_with_the_plan_s_margin(self):
        save = 1024
        block = RG.save_room_precheck(save, "/tmp", "g4-saves")
        line = re.search(r"^GATE_NEED_KB=\$\(\(.*\)\)$", block, re.M)
        self.assertIsNotNone(line, block)
        r = subprocess.run(["bash", "-c", line.group(0) + "; echo $GATE_NEED_KB"],
                           capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        _ok, _free, need = RG.room_for_saves(0, save, RG.SAVE_CHECK_MARGIN_GB)
        self.assertEqual(int(r.stdout.strip()), need)

    def test_the_block_reads_the_install_s_filesystem_and_names_the_check(self):
        block = RG.save_room_precheck(512, "/opt/my install", "g4-smoke")
        self.assertIn("df -Pk", block)
        self.assertIn("REFUSED:", block)
        self.assertIn("disk full at $GATE_SAVE_DIR", block)   # (point 3: disk full, with the path)
        self.assertIn("exit 1", block)
        self.assertIn("GATE_FREE_KB", block)
        self.assertIn("512 MiB", block)                        # (the expected saves)
        self.assertIn("g4-smoke", block)                       # (the check's name)
        self.assertIn(f"{RG.SAVE_CHECK_MARGIN_GB} GiB", block)  # (the plan's margin)
        self.assertIn(shlex.quote("/opt/my install"), block)   # (beta quoted inside - a path with a space too)

    @unittest.skipIf(not HAS_BASH, BASH_SKIP)
    def test_the_real_bash_refusal_before_anything_runs(self):
        # (a save bigger than any disk: refuse with the numbers, and nothing after the block runs)
        block = RG.save_room_precheck(10 * 1024 * 1024, "/", "g4-saves")
        r = subprocess.run(["bash", "-c", "set -u\n" + block + "echo PAST"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("REFUSED:", r.stdout)
        self.assertIn("disk full at /", r.stdout)   # (the path is printed, not just "full")
        self.assertIn("g4-saves", r.stdout)
        self.assertIn("MiB free", r.stdout)
        self.assertNotIn("PAST", r.stdout)

    @unittest.skipIf(not HAS_BASH, BASH_SKIP)
    def test_the_real_bash_passes_when_there_is_room(self):
        if shutil.disk_usage("/").free < (RG.SAVE_CHECK_MARGIN_GB + 2) * 1024 ** 3:
            self.skipTest("this box has under ~22 GiB free - the pass path needs the plan's 20 GiB margin")
        block = RG.save_room_precheck(0, "/", "test")
        r = subprocess.run(["bash", "-c", "set -u\n" + block + "echo PAST"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("PAST", r.stdout)
        self.assertNotIn("REFUSED", r.stdout)


class OutDir(unittest.TestCase):
    """PLAN-gate-tool-fixes-1311 item 1's --out: the gate's own out dir on the host - the step tools copy
    their logs there and remove their temp work dirs (the session saves with them) on exit."""

    def test_the_four_tools_get_the_out_dir(self):
        for name in ("served-smoke", "restart-saves", "long-answer", "long-ctx"):
            s = steps()[name]
            self.assertIn('GATE_OUT="$BETA/scratch/gate-out"', s, name)
            self.assertIn('mkdir -p "$GATE_OUT"', s, name)
            self.assertIn('--out "$GATE_OUT"', s, name)

    def test_the_out_knob_is_quoted_where_it_goes(self):
        s = steps(out="/o d")["served-smoke"]
        self.assertIn("GATE_OUT='/o d'", s)

    def test_the_win_steps_make_and_pass_the_out_dir(self):
        for name in ("served-smoke", "restart-saves", "long-answer", "long-ctx"):
            s = win_steps()[name]
            self.assertIn('$GATE_OUT = Join-Path $BETA "scratch\\gate-out"', s, name)
            self.assertIn('--out "$GATE_OUT"', s, name)


class RunHost(unittest.TestCase):
    """run_host with ssh_run mocked (the plan: the tests mock the ssh/systemctl calls): around Paul's box's
    model steps the agents are held over ssh to mangonel (touch before, rm after - also when the step fails or
    the host is unreachable), a step's exit 254 is an AWAY with the script's reason, an unreachable host is
    still an AWAY, and after a run that passed the host's own gate scratch dirs are removed (the plan
    tools-tmp-cleanup), unless --keep-work kept them, the host is unreachable, or the run FAILED (gate-tools-141
    item 1: the failed step's logs stay).  The restoration itself is the script's own trap
    (asserted in ProdClear)."""

    def setUp(self):
        self.calls = []
        self.replies = {}                       # host -> a list of (rc, out) consumed in order
        self.paul_hold_preexisting = False

        def fake_ssh_run(host, script):
            self.calls.append((host, script))
            if script.startswith("if [ -e /tmp/paul.hold ]"):
                return 0, ("preexisting\n" if self.paul_hold_preexisting else "created\n")
            seq = self.replies.get(host)
            if seq:
                return seq.pop(0)
            return 0, ""

        self._orig = RG.ssh_run
        RG.ssh_run = fake_ssh_run
        self.addCleanup(setattr, RG, "ssh_run", self._orig)

    def run_host(self, host, **kw) -> tuple:
        with tempfile.TemporaryDirectory() as t:
            j = Path(t) / "gate.jsonl"
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = RG.run_host(host, "v1.3.0-rc8", knobs(**kw), j)
            return rc, RG.load_rows(j), out.getvalue()

    def test_paul_holds_its_agents_around_every_model_step(self):
        rc, rows, _ = self.run_host("paul", load=True)
        self.assertEqual(rc, 0)
        self.assertEqual(rows[-1]["verdict"], "PASS")
        calls = without_cleanup(self.calls)
        holds = [s for h, s in calls if h == "mangonel"]
        self.assertEqual(holds, [RG._hold_take_script("/tmp/paul.hold"), "rm -f /tmp/paul.hold"] * 10)   # (10 model steps: stock-start, smoke, monitor, page, saves, long-answer, long-ctx, ram-growth, load, soak)
        # (the hold pairs around each model step, in order)
        for tool in ("served_smoke.py", "vision_smoke.py", "long_answer_check.py", "long_ctx_check.py",
                     "ram_growth.py run", "parity_load.py", "ckpt_reuse_bench.py"):
            i = next(i for i, (h, s) in enumerate(calls) if h == "paul" and tool in s)
            self.assertEqual(calls[i - 1], ("mangonel", RG._hold_take_script("/tmp/paul.hold")), tool)
            self.assertEqual(calls[i + 1], ("mangonel", "rm -f /tmp/paul.hold"), tool)

    def test_a_preexisting_paul_hold_is_not_removed(self):
        self.paul_hold_preexisting = True
        rc, rows, _ = self.run_host("paul")
        self.assertEqual(rc, 0)
        self.assertEqual(rows[-1]["verdict"], "PASS")
        holds = [s for h, s in self.calls if h == "mangonel"]
        self.assertEqual(holds, [RG._hold_take_script("/tmp/paul.hold")] * 9)   # (stock-start too; no rm: not ours)

    def test_the_other_hosts_need_no_hold_over_ssh(self):
        for host in ("mangonel", "mortar", "mac"):
            self.calls.clear()
            rc, rows, _ = self.run_host(host)
            self.assertEqual(rc, 0, host)
            self.assertEqual(rows[-1]["verdict"], "PASS", host)
            self.assertFalse([s for h, s in self.calls if h == "mangonel" and "paul.hold" in s], host)

    def test_a_step_exit_254_is_an_away_with_its_reason(self):
        # (the four cheap steps pass - update, build-log, report, prod-configs - then served-smoke, a model
        #  step, says AWAY)
        self.replies["paul"] = [(0, ""), (0, ""), (0, ""), (0, ""),
                                (RG.AWAY_RC, "the step refused\nAWAY: GPU 1 still shows 20000 MiB")]
        rc, rows, out = self.run_host("paul")
        self.assertEqual(rc, 2)
        self.assertEqual(rows[-1]["verdict"], "AWAY")
        self.assertEqual(rows[-1]["reason"], "AWAY: GPU 1 still shows 20000 MiB")
        self.assertEqual([s for h, s in self.calls if h == "mangonel"],
                         [RG._hold_take_script("/tmp/paul.hold"), "rm -f /tmp/paul.hold"])   # (the hold is removed again)
        self.assertIn("AWAY paul:", out)

    def test_the_hold_is_removed_even_when_the_host_is_unreachable(self):
        self.replies["paul"] = [(0, ""), (0, ""), (0, ""), (0, ""),
                                (255, "ssh: connect to host paul port 22: Connection refused")]
        rc, rows, _ = self.run_host("paul")
        self.assertEqual(rc, 2)
        self.assertEqual([s for h, s in self.calls if h == "mangonel"],
                         [RG._hold_take_script("/tmp/paul.hold"), "rm -f /tmp/paul.hold"])
        self.assertEqual(rows[-1]["verdict"], "AWAY")
        self.assertIn("unreachable", rows[-1]["reason"])

    def test_a_failed_step_stops_the_run_and_is_recorded(self):
        self.replies["mangonel"] = [(0, ""), (0, ""), (1, "the compile stopped\nbuild-engine.log: error: no such kernel")]
        rc, rows, out = self.run_host("mangonel")
        self.assertEqual(rc, 1)
        self.assertEqual(rows[-1]["verdict"], "FAIL")
        self.assertIn("build-log", rows[-1]["reason"])
        self.assertIn("FAIL build-log", out)

    def test_the_hosts_scratch_dirs_are_removed_after_the_run(self):
        """The plan tools-tmp-cleanup: the gate's own scratch dirs on the host (var/gate-work/, scratch/gate-out/,
        scratch/gate-soak/) are removed after the run - the step tools remove their own work folders when they
        end, so this is the backstop for the base and whatever a hard-killed step left in it."""
        rc, rows, _ = self.run_host("mangonel")
        self.assertEqual(rc, 0)
        cleanups = [s for h, s in self.calls if h == "mangonel" and s.startswith(RG.SCRATCH_CLEANUP_MARK)]
        self.assertEqual(len(cleanups), 1)
        for d in ("var/gate-work", "scratch/gate-out", "scratch/gate-soak"):
            self.assertIn(d, cleanups[0])

    def test_keep_work_leaves_the_hosts_scratch_dirs(self):
        rc, rows, _ = self.run_host("mangonel", keep_work=True)
        self.assertEqual(rc, 0)
        self.assertFalse([s for h, s in self.calls if s.startswith(RG.SCRATCH_CLEANUP_MARK)])

    def test_an_unreachable_host_gets_no_cleanup(self):
        self.replies["mangonel"] = [(255, "ssh: connect to host mangonel port 22: Connection refused")]
        rc, rows, _ = self.run_host("mangonel")
        self.assertEqual(rc, 2)
        self.assertEqual(rows[-1]["verdict"], "AWAY")
        self.assertFalse([s for h, s in self.calls if s.startswith(RG.SCRATCH_CLEANUP_MARK)])

    def test_a_failed_run_keeps_its_logs(self):
        """gate-keeps-failed-logs: a failed run keeps the host's scratch dirs (the cleanup is skipped) so the
        failed step's copied logs survive for debugging - the verdict is already made, but the logs are the
        evidence."""
        self.replies["mangonel"] = [(0, ""), (1, "the compile stopped")]
        rc, rows, out = self.run_host("mangonel")
        self.assertEqual(rc, 1)
        self.assertEqual(rows[-1]["verdict"], "FAIL")
        self.assertFalse([s for h, s in self.calls if s.startswith(RG.SCRATCH_CLEANUP_MARK)])
        self.assertIn("the gate's scratch on mangonel is kept", out)

    def test_a_failed_step_prints_every_line_not_just_a_tail(self):
        """gate-keeps-failed-logs: the failed step's whole output is printed, so a FAIL line (and the reason
        under it) is never hidden by an 8-line tail - here the FAIL sits above a long run of later lines."""
        many = "FAIL: the cards are held for other work\n" + "".join(f"later line {i}\n" for i in range(40))
        self.replies["mangonel"] = [(0, ""), (1, many)]
        rc, rows, out = self.run_host("mangonel")
        self.assertEqual(rc, 1)
        self.assertIn("FAIL: the cards are held for other work", out)
        self.assertIn("later line 39", out)

    def test_the_win_hosts_cleanup_is_powershell_and_names_the_same_dirs(self):
        rc, rows, _ = self.run_host("win")
        self.assertEqual(rc, 0)
        cleanups = [s for h, s in self.calls if h == "win" and s.startswith(RG.SCRATCH_CLEANUP_MARK)]
        self.assertEqual(len(cleanups), 1)
        self.assertIn("Remove-Item", cleanups[0])
        for d in (r"var\gate-work", r"scratch\gate-out", r"scratch\gate-soak"):
            self.assertIn(d, cleanups[0])


class WinQuoting(unittest.TestCase):
    """The win host's steps are PowerShell: _psq is its one quoting rule (a single-quoted string, the escape a
    doubled single quote), and every interpolated ref/beta/arch goes through it."""

    def test_psq_quotes_and_doubles(self):
        self.assertEqual(RG._psq("plain"), "'plain'")
        self.assertEqual(RG._psq("it's"), "'it''s'")
        self.assertEqual(RG._psq("a\\b"), "'a\\b'")                   # (backslashes are literal in PowerShell)

    def test_the_ref_is_quoted(self):
        s = dict(RG.steps_for("win", "v1.0; rm -rf /", knobs()))["update"]
        self.assertIn("'v1.0; rm -rf /'", s)
        self.assertNotIn(" rm -rf /", s.replace("'v1.0; rm -rf /'", ""))

    def test_the_beta_dir_is_quoted_too(self):
        s = dict(RG.steps_for("win", "v1.3.0-rc8", knobs(beta=r"C:\my beta")))["update"]
        self.assertIn(r"$BETA = 'C:\my beta'", s)

    def test_the_cuda_arch_is_quoted(self):
        s = dict(RG.steps_for("win", "v1.3.0-rc8", knobs(cuda_arch="75,86")))["setup"]
        self.assertIn("--cuda-arch '75,86'", s)
        self.assertIn("$env:GATE_CUDA_ARCH = '75,86'", s)


class WinVariables(unittest.TestCase):
    def test_every_script_sets_beta_as_a_powershell_variable(self):
        # "BETA='...'" is the bash form: PowerShell takes it for a command's name, and $BETA stays empty
        scripts = dict(RG.steps_for("win", "v1.3.0-rc8", knobs(load=True)))
        scripts["cleanup"] = RG.scratch_cleanup_script("win", RG.BETA_DEFAULT)
        for name, script in scripts.items():
            if "$BETA" in script:
                with self.subTest(step=name):
                    self.assertRegex(script, r"(?m)^\$BETA = '")
                    self.assertNotRegex(script, r"(?m)^BETA=")
                    # "$exe: text" in a string is a drive reference to PowerShell: the whole script does not parse
                    self.assertNotRegex(script, r"\$(?!env:|script:|global:|using:)[A-Za-z_]\w*:(?!:)")


class WinUpdateStep(unittest.TestCase):
    def test_the_stock_install_and_update_commands(self):
        s = win_steps()["update"]
        self.assertIn(f"git clone {RG.REPO_URL} $BETA", s)             # (the README's stock clone line)
        self.assertIn("git fetch origin --tags", s)
        self.assertIn("git checkout $env:GATE_REF", s)
        self.assertIn("$BETA = '" + WIN_BETA + "'", s)                    # (the beta install as a PS single-quoted string)
        self.assertIn("& \".venv\\Scripts\\python.exe\" saguaro.py --update --ref $env:GATE_REF", s)
        self.assertIn("exit 0", s)                                     # (a fresh clone: the setup step sets it up)
        self.assertNotIn("saguaro.sh", s)                              # (the Linux installer is not the Windows one)

    def test_the_fresh_clone_takes_no_update(self):
        s = win_steps()["update"]
        self.assertIn('if (Test-Path ".venv\\Scripts\\python.exe") {', s)   # (only an existing install updates)
        self.assertLess(s.index('git clone'), s.index("--update --ref"))


class WinVenvBootstrap(unittest.TestCase):
    """START-SAGUARO.bat's own bootstrap, in PowerShell: the repair of a half-way .venv, the :findpy picks with
    the version probe, the per-user folders, and the :venv create - no pip install (saguaro.py does that)."""

    def test_the_bootstrap_is_the_bats(self):
        for name in ("check", "setup"):
            s = win_steps()[name]
            self.assertIn('Remove-Item -Recurse -Force ".venv"', s)    # (a .venv with a python but no pip: again)
            self.assertIn("import sys, venv, ensurepip", s)            # (the bat's probe: 3.10+, 64-bit, venv)
            self.assertIn("sys.version_info >= (3, 10)", s)
            self.assertIn("sys.maxsize > 2**32", s)
            self.assertIn('Join-Path $env:LOCALAPPDATA "Programs\\Python\\Python$v\\python.exe"', s)
            self.assertIn('& $pyExe @($pyPre + @("-m", "venv", ".venv"))', s)
            self.assertIn("the .venv was not created", s)
            self.assertNotIn("pip install", s)                         # (nothing is pip-installed before a run)


class WinFakeCard(unittest.TestCase):
    """The card rules faked: a stand-in nvidia-smi.exe - the tester's RTX 3070 - compiled with the .NET
    Framework's own csc.exe (in-box on Windows 11) and put at the front of PATH.  A .bat shim cannot work: a
    bare-name spawn on Windows only ever finds .exe on PATH."""

    def test_the_stand_in_is_compiled_and_on_path(self):
        for name in ("check", "setup"):
            s = win_steps()[name]
            self.assertIn('Join-Path $env:WINDIR "Microsoft.NET\\Framework64\\v4.0.30319\\csc.exe"', s)
            self.assertIn("Microsoft.NET\\Framework\\v4.0.30319\\csc.exe", s)   # (the 32-bit fallback)
            self.assertIn("nvidia-smi.exe", s)                         # (an .exe, never a script)
            self.assertIn("$env:PATH = $fake + \";\" + $env:PATH", s)  # (the stand-in wins over a real one)
            self.assertLess(s.index("nvidia-smi.exe"), s.index("saguaro.py"))

    def test_the_stand_in_says_the_testers_card(self):
        s = win_steps()["check"]
        self.assertIn("NVIDIA GeForce RTX 3070", s)
        self.assertIn("8192", s)                                       # (8 GB: what drives the small-card rules)
        self.assertIn("8.6", s)                                        # (the compute capability: the sm_86 arch)
        self.assertIn("581.80", s)                                     # (a CUDA 13-era driver: over the 580 CUDA 13 asks)
        self.assertIn("memory.used", s)                                # (the used-VRAM query answers 0, 0)
        self.assertIn("query-gpu", s)


class WinCheckStep(unittest.TestCase):
    def test_the_stock_pc_check_runs(self):
        s = win_steps()["check"]
        self.assertIn('& ".venv\\Scripts\\python.exe" saguaro.py --check', s)
        self.assertIn("exit $LASTEXITCODE", s)
        self.assertNotIn("START-SAGUARO.bat", s)                       # (its pause hangs an unattended run and
        self.assertNotIn("pause", s)                                   #  masks the exit code behind it)


class WinSetupStep(unittest.TestCase):
    def test_the_stock_setup_up_to_the_engine_build(self):
        s = win_steps()["setup"]
        self.assertIn("--setup --model qwen4 --yes --no-start --cuda-arch '86'", s)
        self.assertIn("exit $rc", s)                                   # (a failed setup fails the step)
        self.assertNotIn("--download-model", s)                        # (the download is left: --yes takes its no)

    def test_the_step_holds_the_setup_to_the_build(self):
        s = win_steps()["setup"]
        self.assertIn('$exe = "build\\qfn\\saguaro-qfn.exe"', s)
        self.assertIn("build\\MAYA-BUILD.json", s)                     # (the build's own word on what it built)
        self.assertIn("$stamp.archs", s)
        self.assertIn("$env:GATE_CUDA_ARCH", s)                        # (every architecture asked for is in the stamp)
        self.assertIn("the engine is built", s)
        self.assertTrue(s.rstrip().endswith("exit 0"))

    def test_a_multi_arch_cuda_arch_names_every_one(self):
        s = win_steps(cuda_arch="75,86")["setup"]
        self.assertIn("-replace ';', ','", s)                          # (the knob accepts either separator)
        self.assertIn("-split ','", s)


class WinBuildLogStep(unittest.TestCase):
    def test_the_stop_error_and_warning_patterns(self):
        s = win_steps()["build-log"]
        self.assertIn("saguaro-setup.log", s)                             # (when the TUI wrote it)
        self.assertIn(r"\[X\]", s)                                     # (the setup's stop marker)
        self.assertIn("build-engine.log", s)
        self.assertIn("build-vision.log", s)
        self.assertIn(r"-CaseSensitive -Pattern '(^| )(fatal )?error:|error C[0-9]|FAILED:|ninja: build stopped", s)
        self.assertIn(r"'warning C[0-9]+|warning: ' -CaseSensitive", s)   # (MSVC's and clang's / nvcc's warnings;
        self.assertIn("the gate fails a build that warns", s)          #  the plan names the build log's warnings)
        self.assertIn("exit $rc", s)
        self.assertNotIn("CMake Warning", s)                           # (CMake's own warning is not a compiler one)


class WinProbeStep(unittest.TestCase):
    def test_the_engine_answers_its_version_with_the_lib_dirs_first(self):
        s = win_steps()["probe"]
        self.assertIn('& "build\\qfn\\saguaro-qfn.exe" --version', s)  # (the engine's own word, before any GPU)
        self.assertIn("$stamp.lib_dirs", s)
        self.assertIn('$env:PATH = $d + ";" + $env:PATH', s)           # (the stamp's lib_dirs first on the search path)
        self.assertIn("exit $rc", s)

    def test_the_ntstatus_exits_are_decoded(self):
        s = win_steps()["probe"]
        self.assertIn("$rc = $rc + 4294967296", s)                     # (NTSTATUS exits come back signed)
        self.assertIn("3221225781", s)                                 # (0xC0000135: the tester's DLL-not-found)
        self.assertIn("0xC0000135", s)
        self.assertIn("3221225785", s)                                 # (0xC0000139: an entry point not found)
        self.assertIn("3221225477", s)                                 # (0xC0000005: an access violation)
        self.assertIn("3221226505", s)                                 # (0xC0000409: a fast-fail)


class WinUpdateRunningStep(unittest.TestCase):
    """The stock update replacing a running engine: the file's lock reproduced with a handle that carries exactly
    what a running .exe's does for the rule (a write-open refused, a rename allowed - win2-update's model), the
    rebuild forced (the stamp staled, an engine source touched) so the link reaches the held file."""

    def test_the_engine_file_is_held_with_the_running_exes_lock(self):
        s = win_steps()["update-running"]
        self.assertIn('[System.IO.File]::Open((Resolve-Path $exe).Path, "Open", "Read", "Read, Delete")', s)
        self.assertIn("$hold.Dispose()", s)                            # (the hold ends whatever the update did)

    def test_the_rebuild_is_forced(self):
        s = win_steps()["update-running"]
        self.assertIn('$stamp.src = "0000000000000000000000000000000000000000"', s)   # (staled: a rebuild is due)
        self.assertIn("engines\\qfn\\src", s)                          # (an engine source touched, so ninja has
        self.assertIn("LastWriteTime", s)                              #  something to do and the link runs)
        self.assertIn("--config $cfg", s)                              # (the gate's own config, not the install's)
        self.assertIn("[System.IO.File]::WriteAllText", s)             # (no BOM: read_json would choke on one)

    def test_the_update_must_replace_the_held_engine_and_exit_zero(self):
        s = win_steps()["update-running"]
        self.assertIn("saguaro.py --update --ref $env:GATE_REF --config $cfg", s)
        self.assertIn("$aside = \"$exe.update-running\"", s)           # (the rule's aside: win2-update's name)
        self.assertIn(".update-running", s)
        self.assertIn("the update replaced the held engine", s)
        self.assertTrue(s.rstrip().endswith("exit 0"))


class WinModelSteps(unittest.TestCase):
    """The model steps: the same steps the Linux hosts run, with the install's own commands - each SKIPs (and
    passes) while nvidia-smi does not answer, so a cardless VM never pays for a model load."""

    def test_the_card_gate_skips_before_anything_else(self):
        for name in ("served-smoke", "monitor", "page", "restart-saves", "long-answer", "long-ctx", "soak"):
            s = win_steps()[name]
            self.assertIn("Get-Command nvidia-smi", s)
            self.assertIn(f"SKIP {name}:", s)
            self.assertIn("the model steps apply once the VM has a GPU", s)
            self.assertLess(s.index(f"SKIP {name}:"), s.index("saguaro-*.json"))   # (the SKIP precedes the work)

    def test_the_load_step_skips_without_the_card_and_without_the_tool(self):
        s = win_steps(load=True)["load"]
        self.assertIn("SKIP load:", s)
        self.assertIn("tools\\parity_load.py", s)
        self.assertIn("--steady-s 120", s)
        self.assertIn("--steady-s 300", win_steps(load=True, steady_s=300)["load"])

    def test_the_served_smoke_runs_against_the_install_own_config(self):
        s = win_steps()["served-smoke"]
        self.assertIn('tools\\qwen4\\served_smoke.py --config "$CFG" --root "$BETA" --port 8091', s)
        self.assertIn("saguaro-*.json", s)                             # (the most recently used run config)
        self.assertIn("saguaro-bench.json", s)                         # (never the bench's)
        self.assertNotIn("--gguf", s)

    def test_an_explicit_config_must_exist(self):
        s = win_steps(config=r"C:\llm\saguaro-beta\saguaro-qwen4.json")["served-smoke"]
        self.assertIn(r"$CFG = 'C:\llm\saguaro-beta\saguaro-qwen4.json'", s)
        self.assertIn("is not on the host", s)
        self.assertNotIn("Get-ChildItem", s)                            # (named as given, never picked)

    def test_the_config_pick_says_how_to_set_the_install_up(self):
        s = win_steps()["served-smoke"]
        self.assertIn("the beta install is not set up", s)
        self.assertIn("--download-model", s)                           # (the setup step stops before it on purpose)

    def test_the_monitor_runs_the_cli_against_the_install_own_server(self):
        s = win_steps()["monitor"]
        self.assertIn('saguaro.py monitor --once --config "$CFG"', s)
        self.assertIn("/health", s)
        self.assertIn("curl.exe", s)                                   # (the health wait)
        self.assertIn("Start-Process", s)                              # (the stock start, when not already up)
        self.assertIn("Stop-Process", s)
        self.assertIn("taskkill /F /T", s)                             # (the started server's tree goes with it)

    def test_the_start_wait_comes_from_the_timeout_knob(self):
        self.assertIn("for ($i = 0; $i -lt 300; $i++)", win_steps()["monitor"])   # (600 s / 2 s by default)
        s = win_steps(start_timeout=120)["monitor"]
        self.assertIn("for ($i = 0; $i -lt 60; $i++)", s)
        self.assertIn("did not come up in 120 s", s)

    def test_the_page_step_checks_the_browser_before_the_start(self):
        s = win_steps()["page"]
        self.assertIn("page_check.find_browser()", s)                  # (the tool's own browser pick: one source)
        self.assertIn("SKIP page:", s)
        self.assertIn("by hand", s)
        self.assertLess(s.index("SKIP page:"), s.index("Start-Process"))   # (no start where no browser exists)
        self.assertIn('tools\\page_check.py "http://127.0.0.1:$PORT"', s)

    def test_the_restart_saves_runs_the_vision_smoke_with_saves(self):
        s = win_steps()["restart-saves"]
        self.assertIn('tools\\qwen4\\vision_smoke.py --config "$CFG" --root "$BETA" --port 8091 --saves', s)

    def test_the_long_answer_runs_the_check_with_the_token_budget(self):
        s = win_steps()["long-answer"]
        self.assertIn('tools\\qwen4\\long_answer_check.py --config "$CFG" --root "$BETA" --port 8091 --max-tokens 6000', s)
        self.assertIn("--max-tokens 3000", win_steps(long_tokens=3000)["long-answer"])

    def test_the_port_knob_reaches_the_smoke_steps(self):
        self.assertIn("--port 8123", win_steps(port=8123)["served-smoke"])
        self.assertIn("--port 8123", win_steps(port=8123)["restart-saves"])


class ProductionIsNeverTouched(unittest.TestCase):
    def test_no_generated_script_names_the_production_install(self):
        """The steps the gate does not clear production around (every step on the Mac, every non-model step
        everywhere) never name the production install.  The one exception is prod-configs, read-only: the
        P6 item 10 gate check (ref/PLAN-migration.md P6: "no overrides in production configs (gate check)")
        names the production install's configs by the plan - the pin's own "the plans give by name" - and
        only reads them (ProdConfigsStep pins what the script runs)."""
        for kw in ({}, {"load": True}, {"config": "/x/c.json"}, {"beta": BETA}):
            for host in RG.HOSTS:
                for name, script in RG.steps_for(host, "v1.3.0-rc8", knobs(**kw)):
                    if host == "mac" or name not in RG.MODEL_STEPS:
                        if name == "prod-configs":
                            self.assertIn("check_production_configs.py", script)
                            continue
                        self.assertIsNone(PROD_RE.search(script), f"{host}/{name} names the production install")

    def test_paul_s_clear_names_only_the_plans_production_paths(self):
        """The production paths the plans give by name for Paul's box: the server's log (the in-flight wait's
        fallback - the requests are its lines, llama-swap's journal does NOT log requests) and the run config
        (the port of his server's own /metrics, read-only - the plan gate-inflight-check).  Nothing else of the
        production install is named, and mangonel's and mortar's clears name no production path but the log.
        (prod-configs is excluded: the P6 item 10 gate check's read-only naming, above.)"""
        s = steps(host="paul")["served-smoke"]
        self.assertIn(RG.P40_LOG, s)
        self.assertEqual(s.count("/opt/llm/saguaro/"), 2)          # (the log and the config's port)
        for name, script in RG.steps_for("mortar", "v1.3.0-rc8", knobs(load=True)):
            if name == "prod-configs":
                continue
            self.assertIsNone(PROD_RE.search(script), f"mortar/{name}")
        for name, script in RG.steps_for("mangonel", "v1.3.0-rc8", knobs(load=True)):   # its log alone, the fallback's
            if name == "prod-configs":
                continue
            self.assertIsNone(PROD_RE.search(script.replace(RG.MANGONEL_LOG, "")), f"mangonel/{name}")

    def test_the_production_dir_is_refused_as_beta(self):
        rc, out = run_main("mangonel", "v1.3.0-rc8", "--dry-run", "--gguf", GGUF, "--beta", RG.PRODUCTION)
        self.assertEqual(rc, 2)
        self.assertIn("production install", out)
        rc, out = run_main("mangonel", "v1.3.0-rc8", "--dry-run", "--gguf", GGUF, "--beta", "/opt/llm/saguaro/")
        self.assertEqual(rc, 2)


class SyntaxOfTheGeneratedScripts(unittest.TestCase):
    def test_every_script_is_valid_bash(self):
        if not HAS_BASH:
            self.skipTest("no bash")
        for kw in ({}, {"load": True}, {"exe": "/b/e", "split_gpus": 2, "engine_args": "--x 1",
                                             "config": "/b/c.json", "mtp": "none", "gpu": "0,1", "port": 8123,
                                             "saves_items": "disk,pause", "gguf": "/m/it's.gguf"},
                                             # (the in-flight wait's knobs: a key and a URL that need quoting)
                                             {"prod_key": "se'kr et", "metrics_url": "http://h:1/m et"}):
            for host in RG.HOSTS:
                if host == "win":
                    continue        # (the win host's steps are PowerShell - the VM's shell over ssh; no pwsh is
                    # assumed here, and the generated scripts are pinned as text in the Win*Step classes above)
                for name, script in RG.steps_for(host, "v1.3.0-rc8", knobs(**kw)):
                    p = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
                    self.assertEqual(p.returncode, 0, f"{host}/{name}: {p.stderr}")
                p = subprocess.run(["bash", "-n"], text=True, capture_output=True,
                                   input=RG.scratch_cleanup_script(host, "/opt/llm/saguaro-beta"))
                self.assertEqual(p.returncode, 0, f"{host}/scratch-cleanup: {p.stderr}")


class Record(unittest.TestCase):
    def test_round_trip_and_a_corrupt_line(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "sub" / "gate.jsonl"
            RG.record(p, row("v1.3.0-rc8", "mangonel", "PASS"))
            RG.record(p, row("v1.3.0-rc8", "mortar", "AWAY", "hardware down"))
            p.write_text(p.read_text() + "not json\n", encoding="utf-8")
            rows = RG.load_rows(p)
            self.assertEqual(len(rows), 2)                             # (the corrupt line is skipped, not fatal)
            self.assertEqual(rows[1]["reason"], "hardware down")
            self.assertEqual(RG.load_rows(Path(t) / "none.jsonl"), [])

    def test_the_newest_run_per_host_wins(self):
        rows = [row("v1.3.0-rc8", "mangonel", "FAIL", "build-log", ts="2026-12-05T01:00:00+00:00"),
                row("v1.3.0-rc8", "mangonel", "PASS", ts="2026-12-05T02:00:00+00:00"),
                row("v1.3.0-rc8", "mortar", "PASS", ts="2026-12-05T01:30:00+00:00"),
                row("v1.3.1-rc1", "mangonel", "FAIL", ts="2026-12-05T03:00:00+00:00")]
        latest = RG.latest_by_host(rows, "v1.3.0-rc8")
        self.assertEqual(latest[("v1.3.0-rc8", "mangonel")]["verdict"], "PASS")
        self.assertEqual(latest[("v1.3.0-rc8", "mortar")]["verdict"], "PASS")
        self.assertNotIn(("v1.3.1-rc1", "mangonel"), latest)           # (the ref filter)
        self.assertEqual(RG.latest_by_host(rows)[("v1.3.1-rc1", "mangonel")]["verdict"], "FAIL")


class Table(unittest.TestCase):
    def test_the_verdict_rule(self):
        all_pass = {h: "PASS" for h in RG.HOSTS}
        self.assertEqual(RG.gate_verdict(all_pass), "PASS")
        away = dict(all_pass, mortar="AWAY")
        self.assertEqual(RG.gate_verdict(away), "PASS")                # (the rc passed on every available host)
        self.assertEqual(RG.gate_verdict(dict(all_pass, mortar="FAIL")), "FAIL")
        self.assertEqual(RG.gate_verdict({h: "AWAY" for h in RG.HOSTS}), "FAIL")   # (nothing ran: no basic check)
        self.assertEqual(RG.gate_verdict({h: "NOT RUN" for h in RG.HOSTS}), "FAIL")
        self.assertEqual(RG.gate_verdict({"mangonel": "PASS"}), "FAIL")            # (a host with no recorded run)

    def test_the_table_lines(self):
        rows = [row("v1.3.0-rc8", "mangonel", "PASS"),
                row("v1.3.0-rc8", "mortar", "AWAY", "hardware down"),
                row("v1.3.0-rc8", "paul", "FAIL", "build-log: the compile stopped",
                    steps={"update": "PASS", "build-log": "FAIL"})]
        text = RG.table_text("v1.3.0-rc8", rows)
        self.assertIn("the release gate: v1.3.0-rc8", text)
        self.assertIn("mangonel  PASS", text)
        self.assertIn("mortar    AWAY    hardware down", text)
        self.assertIn("paul      FAIL    build-log: the compile stopped", text)
        self.assertIn("mac       NOT RUN", text)
        self.assertIn("win       NOT RUN", text)
        self.assertIn("no gate run recorded", text)
        self.assertIn("gate: FAIL (PASS: 1 FAIL: 1 AWAY: 1 NOT RUN: 2)", text)

    def test_the_empty_table(self):
        self.assertEqual(RG.table_text(None, []), "no gate runs recorded yet")


class ReleasePlan(unittest.TestCase):
    def latest(self, rows):
        return RG.latest_by_host(rows)

    def test_a_non_rc_ref_is_refused_with_the_first_rule(self):
        ok, lines = RG.release_plan("v1.3.0", {})
        self.assertFalse(ok)
        text = "\n".join(lines)
        self.assertIn("not a prerelease tag", text)
        self.assertIn("PRERELEASE", text)
        self.assertIn("gh release create --prerelease", text)
        self.assertIn("VERSION bump commit only", text)

    def test_a_missing_host_run_is_refused(self):
        rows = [row("v1.3.0-rc8", h, "PASS") for h in ("mangonel", "mortar", "paul")]
        ok, lines = RG.release_plan("v1.3.0-rc8", self.latest(rows))
        self.assertFalse(ok)
        text = "\n".join(lines)
        self.assertIn("mac: no gate run recorded", text)
        self.assertIn("win: no gate run recorded", text)
        self.assertIn("a reachable host that was not run is a FAIL, not an AWAY", text)

    def test_a_failed_host_is_refused_with_its_reason(self):
        rows = [row("v1.3.0-rc8", h, "PASS") for h in ("mangonel", "paul", "mac")]
        rows.append(row("v1.3.0-rc8", "mortar", "FAIL", "build-log: the compile stopped"))
        ok, lines = RG.release_plan("v1.3.0-rc8", self.latest(rows))
        self.assertFalse(ok)
        self.assertIn("mortar: FAIL (build-log: the compile stopped)", "\n".join(lines))

    def test_an_unreadable_row_is_refused(self):
        rows = [row("v1.3.0-rc8", h, "PASS") for h in ("mangonel", "mortar", "paul", "mac")]
        rows.append({"ts": "2026-12-05T02:00:00+00:00", "ref": "v1.3.0-rc8", "host": "mac",
                     "verdict": "MAYBE", "reason": "", "steps": {}})
        ok, _ = RG.release_plan("v1.3.0-rc8", self.latest(rows))
        self.assertFalse(ok)

    def test_every_host_away_is_refused(self):
        rows = [row("v1.3.0-rc8", h, "AWAY", "on hold") for h in RG.HOSTS]
        ok, lines = RG.release_plan("v1.3.0-rc8", self.latest(rows))
        self.assertFalse(ok)
        self.assertIn("no test host ran the rc", "\n".join(lines))

    def test_a_passing_table_prints_the_release_commands_and_the_check_line(self):
        rows = [row("v1.3.0-rc8", h, "PASS") for h in RG.HOSTS]
        ok, lines = RG.release_plan("v1.3.0-rc8", self.latest(rows))
        self.assertTrue(ok)
        text = "\n".join(lines)
        self.assertIn("git checkout v1.3.0-rc8", text)
        self.assertIn("echo 1.3.0 > VERSION", text)                    # (the VERSION bump commit only)
        self.assertIn('git commit -am "Saguaro 1.3.0"', text)
        self.assertIn("git tag v1.3.0", text)
        self.assertIn("gh release create v1.3.0", text)
        self.assertNotIn("--prerelease", text)                         # (the release itself is not a prerelease)
        self.assertIn("Checked as prerelease v1.3.0-rc8, a stock install on every test host: "
                      "mangonel 4x T4 (CUDA 13), mortar RX 9070 XT (HIP), Paul's Tesla P40 (CUDA 12), "
                      "Mac M2 Max (Metal), mortar win11 VM (Windows source build) - all PASS.", text)
        self.assertIn("update production with the same stock commands", text)

    def test_an_away_host_is_listed_with_its_reason(self):
        rows = [row("v1.3.0-rc8", h, "PASS") for h in ("mangonel", "paul", "mac", "win")]
        rows.append(row("v1.3.0-rc8", "mortar", "AWAY", "hardware down"))
        ok, lines = RG.release_plan("v1.3.0-rc8", self.latest(rows))
        self.assertTrue(ok)
        text = "\n".join(lines)
        self.assertIn("the test hosts that were available: mangonel 4x T4 (CUDA 13), Paul's Tesla P40 (CUDA 12), "
                      "Mac M2 Max (Metal), mortar win11 VM (Windows source build) - all PASS; "
                      "mortar AWAY (hardware down).", text)
        self.assertIn("mortar AWAY", text)

    def test_the_version_comes_from_the_rc_tag(self):
        for ref, want in (("v1.3.0-rc8", "1.3.0"), ("v10.20.30-rc11", "10.20.30"), ("v1.3.1-rc1", "1.3.1")):
            rows = [row(ref, h, "PASS") for h in RG.HOSTS]
            ok, lines = RG.release_plan(ref, self.latest(rows))
            self.assertTrue(ok, ref)
            self.assertIn(f"echo {want} > VERSION", "\n".join(lines))
            self.assertIn(f"git tag v{want}", "\n".join(lines))


class SoakStep(unittest.TestCase):
    """The soak step's command building (the plan gate-soak-betas): the bench's loop with the plan's numbers,
    the long answer beside it, the install's own server started and stopped like the monitor step's, the model
    load waited for, and the verdict wired to release_gate's own parsers (the install is a checkout of this
    tree, so the step imports them the way the other steps import config_names / page_check)."""

    def test_the_bench_runs_with_the_plans_numbers(self):
        s = steps()["soak"]
        self.assertIn("tools/qwen4/ckpt_reuse_bench.py", s)
        self.assertIn('--url "http://127.0.0.1:$PORT"', s)            # (the install's own server, the gate's port)
        self.assertIn("CONVS=$((SLOTS + 2))", s)                      # (the host's slot count + 2: overloaded on purpose)
        self.assertIn('.get("parallel")', s)                          # (the slot count: the config's parallel, the engine's --batch)
        self.assertIn("--convs \"$CONVS\"", s)
        self.assertIn("--turns 8", s)
        self.assertIn("--gap-min 5 --gap-max 40", s)
        self.assertIn("--sys-tokens 12000", s)
        self.assertIn("--turn-tokens 1500", s)
        self.assertIn("--max-tokens 1024", s)

    def test_the_loop_runs_until_the_deadline_from_soak_min(self):
        self.assertIn("END=$(( $(date +%s) + 20 * 60 ))", steps()["soak"])          # (the default 20 min)
        self.assertIn("END=$(( $(date +%s) + 15 * 60 ))", steps(soak_min=15)["soak"])
        self.assertIn("END=$(( $(date +%s) + 30 * 60 ))", steps(soak_min=30)["soak"])
        self.assertIn('while [ "$(date +%s)" -lt "$END" ]', steps()["soak"])         # (a pass at a time until it)
        self.assertIn("--out \"$SOAK_DIR/pass-$pass.json\"", steps()["soak"])        # (each pass's recorded traffic)

    def test_the_long_answer_is_the_long_answer_checks_prompt(self):
        s = steps()["soak"]
        self.assertIn("Think step by step, and be exhaustive: explain the complete history of how mathematics "
                      "developed", s)                            # (long_answer_check.py's LONG_PROMPT, verbatim)
        self.assertIn('"max_tokens": 6000', s)
        self.assertIn('"enable_thinking": True', s)
        self.assertIn('finish in ("stop", "length")', s)          # (the answer's own verdict, long_answer_check's rule)
        self.assertIn("<<'SOAKLONG' &", s)                        # (it decodes under the load: started before the loop)
        self.assertIn('wait "$LONG_PID"', s)

    def test_the_server_is_the_install_own_started_and_stopped_like_the_monitor_step(self):
        s = steps()["soak"]
        self.assertIn('setsid nohup ./saguaro.sh --config "$CFG" > saguaro-gate-server.log 2>&1 &', s)
        self.assertIn("os.setsid(); os.execvp", s)                 # (the macOS path: no setsid(1))
        self.assertIn('kill -- -"$started"', s)
        self.assertIn("lsof -ti \":$PORT\"", s)                    # (the port verified free after the stop)
        self.assertIn("/v1/models", s)                             # (the model load's wait: it lists the model once loaded)
        self.assertIn("SOAK_WAIT_S", s)

    def test_the_verdict_is_the_benches_the_logs_and_the_server(self):
        s = steps()["soak"]
        self.assertIn("import release_gate as RG", s)              # (the parsers are release_gate's own, on the host)
        self.assertIn("soak_pass_verdict", s)                      # (every conversation finished: convs x turns, no error)
        self.assertIn("soak_stop_lines", s)                        # (the engine log's stop lines since the offset)
        self.assertIn("soak_summary", s)                           # (the report: TTFT p50/p90 first-turn vs resume, answers)
        self.assertIn("LOG_OFFSET=$(stat -c %s", s)                # (the log's size before the load: only the soak's lines)
        self.assertIn("f.seek(int(sys.argv[2]))", s)
        self.assertIn("http://127.0.0.1:$PORT/health", s)          # (the server still answering after the load)
        self.assertIn("soak PASS:", s)

    def test_the_key_rides_a_scratch_file_never_a_message(self):
        s = steps()["soak"]
        self.assertIn("KEYFILE_ARGS=\"--api-key-file $KEYFILE\"", s)
        self.assertIn("umask 077", s)                              # (the install's own key: a 0600 file, its own host)
        self.assertIn("rm -f \"$SOAK_DIR/key\"", s)                # (removed by the cleanup, however the step ends)
        self.assertIn("unset KEY", s)
        for line in s.splitlines():
            if line.lstrip().startswith(("#", "echo")):
                self.assertNotIn("$KEY", line)                     # (never in an echo or a comment)

    def test_the_step_runs_for_rc_tags_by_default_and_the_flags_move_it(self):
        self.assertIn("soak", steps())                             # (steps() runs an rc tag: the default)
        self.assertNotIn("soak", dict(RG.steps_for("mangonel", "v1.3.0-beta.1", knobs())))
        self.assertIn("soak", dict(RG.steps_for("mangonel", "v1.3.0-beta.1", knobs(soak=True))))
        self.assertNotIn("soak", dict(RG.steps_for("mangonel", "v1.3.0-rc8", knobs(no_soak=True))))
        self.assertNotIn("soak", dict(RG.steps_for("mangonel", "some/branch", knobs())))
        self.assertIn("soak", dict(RG.steps_for("mangonel", "some/branch", knobs(soak=True))))
        self.assertIn("soak", RG.MODEL_STEPS)                      # (a model step: prod-clear around it, the holds, the win card gate)

    def test_the_win_soak_skips_without_a_card_and_carries_the_flow(self):
        s = win_steps()["soak"]
        self.assertIn("SKIP soak:", s)                             # (the VM has no GPU passthrough yet)
        self.assertIn("tools\\qwen4\\ckpt_reuse_bench.py", s)
        self.assertIn("@bench", s)                                 # (the bench's arguments, splatted)
        self.assertIn("wait.py", s)                                # (the same python as the Linux step, as files)
        self.assertIn("long.py", s)
        self.assertIn("verdict.py", s)
        self.assertIn("logscan.py", s)
        self.assertEqual(s.count("@'"), s.count("'@ |"))           # (every here-string closed)


class SoakParsing(unittest.TestCase):
    """The soak's pass/fail parsing over real engine-log lines (the plan step 3: "copy real engine-log lines" -
    tools/test_soak_report.py's LOG, serve/test_server.py's and serve/test_load_crash.py's fault lines): the
    plan's words - "no progress for" / FATAL / illegal / out of memory / signal - and the engine exit/restart
    lines (serve/server.py's death marks, the house set tools/soak_report.py reads)."""

    def test_the_stop_lines(self):
        bad = RG.soak_stop_lines(
            "2026-12-10 12:08:00.000 saguaro serve: no progress for 30 s during a request (decode) - "
            "stopping the engine so the server starts it again (issue #29)\n"
            "2026-12-10 12:09:00.000 [saguaro] the engine stopped unexpectedly (killed by signal 6 "
            "(SIGABRT, Aborted))\n"
            "2026-12-10 12:11:00.000 saguaro generate: out of memory at the start (some MiB needed)\n"
            "2026-12-10 10:00:00.000 [saguaro] the engine had stopped (exit code 1); starting it again "
            "(a minute or two) ...\n"
            "saguaro ds4: CUDA0: an illegal memory access was encountered - the device's state is unknown\n"
            "saguaro fake: FATAL: could not allocate 61 GB\n")
        self.assertEqual(len(bad), 6)
        joined = "\n".join(bad)
        self.assertIn("no progress for 30 s", joined)              # (the watchdog's line - issue #29's)
        self.assertIn("killed by signal 6", joined)                # (the signal line)
        self.assertIn("out of memory", joined)
        self.assertIn("the engine had stopped", joined)            # (the exit/restart line)
        self.assertIn("illegal memory access", joined)
        self.assertIn("FATAL", joined)

    def test_the_harmless_lines_stay_harmless(self):
        """The plan's list is the plan's: a done line's "error" end reason is the bench's verdict (the request
        error), not a log stop line; the batch stall detector's line is the other detector's; a start-up line
        names neither."""
        bad = RG.soak_stop_lines(
            "2026-12-10 12:06:00.000 [req e conv f slot 1] [saguaro] done: 0 tokens in 1 s (0.0 tok/s) "
            "(error, cancel=False)\n"
            "2026-12-10 12:10:00.000 saguaro batch: stall 6200 ms: elastic-idle park\n"
            "2026-12-10 12:03:00.000 saguaro generate: session is up (engine 0.1.66)\n"
            "2026-12-10 08:01:00.000 saguaro batch: stall detector on: a batch window that has not run for "
            "1500 ms while slots decode is said as 'saguaro batch: stall N ms: <the step>' "
            "(SAGUARO_STALL_WARN_MS)\n")
        self.assertEqual(bad, [])

    def test_the_pass_verdict(self):
        clean = {"convs": 4, "turns": 8, "errors": 0,
                 "requests": [{"err": None, "resume": i % 8 != 0, "ttft_s": 1.0 + i} for i in range(32)]}
        self.assertIsNone(RG.soak_pass_verdict(clean))
        self.assertIn("1 request error", RG.soak_pass_verdict({**clean, "errors": 1}))
        why = RG.soak_pass_verdict({**clean, "requests": clean["requests"][:31]})
        self.assertIn("a conversation did not finish", why)
        self.assertIn("31 of 32", why)
        self.assertEqual(RG.soak_pass_verdict({}), "no recorded traffic")

    def test_the_summary_pools_the_ttfts_first_turn_vs_resume(self):
        replays = [{"requests": [{"err": None, "resume": False, "ttft_s": 1.0},
                                 {"err": None, "resume": True, "ttft_s": 3.0},
                                 {"err": "timeout", "resume": True, "ttft_s": 0.0}]}]
        line = RG.soak_summary(replays)
        self.assertIn("1 pass(es), 3 answer(s)", line)
        self.assertIn("first-turn p50/p90 1.00/1.00 s", line)
        self.assertIn("resume 3.00/3.00 s", line)                  # (the error request is counted, not pooled)


class LongCtxParsing(unittest.TestCase):
    """The long-ctx step's pass/fail parsing over recorded lines (the plan gate-longctx: "unit tests of the
    step's pass/fail parsing against recorded log lines - the Paul 12-15 lines in ref/ must FAIL it"): the
    refusal words the plan names, the engine's own admission-failure lines (generate.cpp:18178's err texts,
    :28836's could-not-hold line, BADM with its ram/solo marker per :29078's rule), the 1.3.4 bug's shape (a
    budget refusal ending a request with its one token and finish length - test_batch_admit_fallback.py's
    words), the needle (truncation's detector), the restore's own evidence, and - the plan p0-gm-per-engine
    item 3, the GM gate on every production engine - the DS4/GLM refusal and restore lines."""

    # ref/RCA-paul-164k-20261215.md's recorded lines, verbatim (the 12-15 16:26-18:14 PST run on Paul's P40):
    PAUL_LINES = [
        "elastic slots: the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no room for 164374 cells in slot 0",
        "BADM 0 0 solo: the solo session still holds it",
        "the GPU had no free memory for this request (the engine goes on); try it again",
    ]

    def test_the_paul_12_15_lines_fail_it(self):
        """The plan's pin: the Paul 12-15 lines FAIL the parser - a build that repeats them fails the gate."""
        for line in self.PAUL_LINES:
            self.assertEqual(RG.longctx_refusal_lines(line), [line.strip()], line)
        self.assertEqual(len(RG.longctx_refusal_lines("\n".join(self.PAUL_LINES))), 3)

    def test_the_engine_own_refusal_lines(self):
        bad = RG.longctx_refusal_lines(
            "saguaro serve: batch admission failed: elastic slots: the slot budget "
            "(SAGUARO_ELASTIC_SLOTS_MIB) has no room for 164374 cells in slot 0\n"
            "saguaro serve: batch admission failed: no RAM is left to pin 164374 cells of context in slot 0\n"
            "saguaro serve: batch admission failed: no VRAM is left for 164374 cells of context in slot 0 "
            "(the card's expert cache gave all it can)\n"
            "saguaro serve: slot 0 could not hold the conversation (the slot budget): the solo session "
            "still holds it (BADM 0 0 solo)\n"
            "BADM 0 0 ram\n"
            "the GPU had no free memory for this request (the engine goes on); try it again")
        self.assertEqual(len(bad), 6)
        joined = "\n".join(bad)
        self.assertIn("has no room for 164374 cells", joined)
        self.assertIn("no RAM is left", joined)
        self.assertIn("no VRAM is left", joined)
        self.assertIn("could not hold the conversation", joined)
        self.assertIn("BADM 0 0 ram", joined)
        self.assertIn("no free memory", joined)

    def test_a_plain_end_is_not_a_refusal(self):
        """A bare BADM 0 is the request ending as the engine said (a device refusal, nonfinite - generate.cpp's
        rule: a memory refusal always says solo or ram), BADM 1 the slot continues in the batch windows, and
        the run's own lines (the context source, a turn save, a start) are not refusals."""
        clean = RG.longctx_refusal_lines(
            "BADM 0 0\n"
            "BADM 3 1\n"
            "DONE 0 164374 1234.5 0.0 stop 0 0 0 0 0 0 0 0.0 0\n"
            "INFO ctx_source=disk ctx_reused=163000 ctx_prompt=164374\n"
            "saguaro serve: session dir: turn save (a): 164374 tokens, 12 MiB written, 0 MiB already in "
            "its file, 1 MiB hashed, 0 MiB compared with its file, 100.0 ms in the background; the capture "
            "took the serve thread 5.0 ms\n"
            "saguaro generate: session is up (engine 0.1.66)\n"
            "saguaro generate: resident budget: this 24.00 GiB host has no room for any tier beside the "
            "weights - parking what it can\n"
            "the experts' VRAM: member 0 of group 0 (CUDA0) has no room for its parts\n"
            "saguaro ds4 slots: the copy tier's slot table has no room reserved for its taken experts - they "
            "compute from the file\n"
            "glm slots: fast save 164374 positions to RAM, 12.00 GB - parts copied at once in 10 ms")
        self.assertEqual(clean, [])

    def test_the_ds4_glm_refusal_lines_fail_it(self):
        """The plan p0-gm-per-engine item 3: any refusal within max_context fails the step on every production
        engine - GLM's elastic refusals (glm_multi.cu:849's budget line and :570's no-slots err, the lines
        that stand after item E too), item E's last-resort refusals on DS4 and GLM (b2c4736473: "the expert
        cache beyond the load's take room gave all it can" / "the expert pool gave all it can" - the 1.3.10
        rc's, named here so the parser catches them the day they land).  The give-down line - the cache
        yielding to its working minimum - is not a refusal and stays clean."""
        bad = RG.longctx_refusal_lines(
            "glm elastic: CUDA0 context budget (16384 MB) has no room for another conversation's state\n"
            "glm elastic: CUDA0 context budget (16384 MB) has no room for another conversation's state "
            "(the expert pool gave all it can)\n"
            "saguaro ds4: elastic: the experts' VRAM is short - the expert cache beyond the load's take room "
            "gave all it can\n"
            "glm elastic: CUDA1 no expert slots left to give a context (164374 MiB asked, 0 MiB given, every "
            "expert slot given - the pool is at its working minimum)")
        self.assertEqual(len(bad), 4)
        joined = "\n".join(bad)
        self.assertIn("has no room for another conversation's state", joined)
        self.assertIn("no expert slots left to give a context", joined)
        self.assertIn("gave all it can", joined)
        clean = RG.longctx_refusal_lines(
            "glm elastic: CUDA0: the contexts' budget is short - the expert cache gives down to its working "
            "minimum: the 4 slots a layer it kept (a route's experts and the spares) compute from the RAM "
            "tier or the file now")
        self.assertEqual(clean, [])

    def test_the_disguised_refusal(self):
        """The 1.3.4 bug's shape (test_batch_admit_fallback.py): a budget refusal ending the request with its
        one token and finish length, which the client reads as max tokens - finish=length below max_tokens."""
        why = RG.longctx_answer_verdict("length", 1, 48)
        self.assertIsNotNone(why)
        self.assertIn("below max_tokens", why)
        self.assertIsNone(RG.longctx_answer_verdict("length", 48, 48))   # (the budget's own end: honest)
        self.assertIsNone(RG.longctx_answer_verdict("stop", 12, 48))
        self.assertIsNotNone(RG.longctx_answer_verdict(None, 12, 48))    # (no finish: not finished)
        self.assertIsNotNone(RG.longctx_answer_verdict("cancel", 12, 48))
        # (gate-longctx #3: a finish=length with the token count absent reads honest at the base - the
        # 1.3.4 shape slips through a growth turn on a server omitting usage; it fails now)
        why = RG.longctx_answer_verdict("length", None, 48)
        self.assertIsNotNone(why)
        self.assertIn("no completion_tokens", why)

    def test_the_needle_verdict(self):
        """The needle checked in the last turn (the plan): the planted fact still there, the answer finished,
        the end honest - and the disguise outranks the needle (a refusal's one token never carries it)."""
        self.assertIsNone(RG.longctx_needle_verdict("stop", 12, 256,
                                                    "The vault code is ZULU-7-4412.", "ZULU-7-4412"))
        why = RG.longctx_needle_verdict("stop", 12, 256, "I do not know.", "ZULU-7-4412")
        self.assertIn("needle is gone", why)                          # (truncation's detector)
        why = RG.longctx_needle_verdict("length", 256, 256, "ZULU-7-4412 and then some rambling ...",
                                        "ZULU-7-4412")
        self.assertIn("truncated", why)                               # (the budget ran out: the needle turn asks for one line)
        why = RG.longctx_needle_verdict("length", 1, 256, "", "ZULU-7-4412")
        self.assertIn("below max_tokens", why)                        # (the 1.3.4 shape, first)

    def test_the_restore_evidence(self):
        """The post-restart turn's own lines: the engine's ctx_source=disk/ram (generate.cpp:26034), the
        session folder's restore event, the cache's line, the server's read-back lines (qfn_engine.py:870,
        vision_smoke's check_disk anchors), and - the plan p0-gm-per-engine item 3 - DS4's slot keep taking a
        conversation back (ds4_main.cpp's note: stderr and the NOTE the server echoes) and GLM's slot take
        from disk (glm_fast_path.cu).  ctx_source=gpu is the live session - not a restore; GLM's take from
        RAM is not a restore of a saved conversation."""
        got = RG.longctx_restore_lines(
            "INFO ctx_source=disk ctx_reused=163000 ctx_prompt=164374\n"
            "INFO sess_event=restored sess_tokens=164374 sess_bytes=1 sess_ms=1234.0 sess_why=request\n"
            "conversation cache: restored 164374 tokens (live) in 1.2 s\n"
            "reading conv 3 back from disk (1.2 s)\n"
            "read back a saved conversation from the session folder\n"
            "saguaro ds4 slots: took back a 164374-token conversation from disk (12.3 s); 512 new tokens to read\n"
            "[saguaro] sessions: took back a 164374-token conversation from disk (12.3 s)\n"
            "glm slots: fast take 164374 positions, 12.00 GB - read and copied at once in 900 ms (cuda)")
        self.assertEqual(len(got), 8)
        self.assertEqual(RG.longctx_restore_lines("INFO ctx_source=gpu ctx_reused=163000 ctx_prompt=164374\n"),
                         [])
        self.assertEqual(RG.longctx_restore_lines(
            "glm slots: fast take 164374 positions from RAM, 12.00 GB - parts copied at once in 10 ms\n"), [])


class TagRules(unittest.TestCase):
    """The beta/rc tag rules (the plan gate-soak-betas): early test builds are betas (vX.Y.Z-beta.N, VERSION
    X.Y.Z-beta.N, gh prerelease); an rc (vX.Y.Z-rcN) is only a build we would ship as-is if it passes.  The
    gate deploys both kinds, records which ran, and only an rc's full gate - the soak step included - is
    release-ready."""

    def test_tag_kind(self):
        self.assertEqual(RG.tag_kind("v1.3.7-rc1"), "rc")
        self.assertEqual(RG.tag_kind("v1.3.7-rc12"), "rc")
        self.assertEqual(RG.tag_kind("v1.3.7-beta.1"), "beta")
        self.assertEqual(RG.tag_kind("v1.3.7-beta.12"), "beta")
        for other in ("v1.3.7", "1.3.7", "main", "some/branch", "cde67168cb", "", None,
                      "v1.3.7-rc", "v1.3.7-beta", "v1.3.7-BETA.1", "v1.3.7-rc1-beta.1", "beta.1"):
            self.assertEqual(RG.tag_kind(other), "", repr(other))

    def test_the_run_records_the_kind(self):
        """run_host with ssh_run mocked: every recorded row carries the kind of prerelease that ran."""
        def fake_ssh_run(host, script):
            return 0, ""
        orig = RG.ssh_run
        RG.ssh_run = fake_ssh_run
        try:
            with tempfile.TemporaryDirectory() as t:
                j = Path(t) / "gate.jsonl"
                for ref in ("v1.3.0-rc8", "v1.3.0-beta.1", "some/branch"):
                    with contextlib.redirect_stdout(io.StringIO()):
                        RG.run_host("mangonel", ref, knobs(), j)
                rows = RG.load_rows(j)
        finally:
            RG.ssh_run = orig
        self.assertEqual([r["ref"] for r in rows], ["v1.3.0-rc8", "v1.3.0-beta.1", "some/branch"])
        self.assertEqual([r["kind"] for r in rows], ["rc", "beta", ""])
        self.assertEqual([r["verdict"] for r in rows], ["PASS"] * 3)

    def test_soak_gaps_names_the_hosts_without_a_passed_soak(self):
        rows = [row("v1.3.7-rc1", h, "PASS") for h in RG.HOSTS]
        self.assertEqual(RG.soak_gaps("v1.3.7-rc1", RG.latest_by_host(rows)), [])
        # (a --no-soak quick re-check's row: PASS but no soak step - the host is in the gaps)
        quick = [{"ts": "t", "ref": "v1.3.7-rc1", "host": h, "verdict": "PASS", "reason": "",
                  "steps": {"update": "PASS"}} for h in ("mangonel", "mortar")]
        self.assertEqual(RG.soak_gaps("v1.3.7-rc1", RG.latest_by_host(quick)), ["mangonel", "mortar"])
        # (an AWAY or a FAIL row ran no soak and is not a gap: the release rule for them is the table's own)
        mixed = [row("v1.3.7-rc1", "mangonel", "PASS", steps={"update": "PASS"}),
                 row("v1.3.7-rc1", "mortar", "AWAY", "hardware down"),
                 row("v1.3.7-rc1", "paul", "FAIL", "build-log")]
        self.assertEqual(RG.soak_gaps("v1.3.7-rc1", RG.latest_by_host(mixed)), ["mangonel"])

    def test_the_release_ready_line(self):
        rows = [row("v1.3.7-rc1", h, "PASS") for h in RG.HOSTS]
        latest = RG.latest_by_host(rows)
        self.assertIn("release-ready: yes", RG.release_ready_line("v1.3.7-rc1", latest, "PASS"))
        self.assertEqual(RG.release_ready_line("v1.3.7-rc1", latest, "FAIL"),
                         "  release-ready: no - the gate is not PASS on every host that ran")
        quick = [{"ts": "t", "ref": "v1.3.7-rc1", "host": h, "verdict": "PASS", "reason": "",
                  "steps": {"update": "PASS"}} for h in RG.HOSTS]
        self.assertIn("the soak step did not pass on: " + ", ".join(RG.HOSTS),
                      RG.release_ready_line("v1.3.7-rc1", RG.latest_by_host(quick), "PASS"))
        self.assertIn("a beta is an early test build",
                      RG.release_ready_line("v1.3.7-beta.1", latest, "PASS"))
        self.assertEqual(RG.release_ready_line("some/branch", latest, "PASS"), "")

    def test_the_table_says_release_ready(self):
        text = RG.table_text("v1.3.7-beta.1", [row("v1.3.7-beta.1", h, "PASS") for h in RG.HOSTS])
        self.assertIn("release-ready: no - a beta is an early test build", text)
        text = RG.table_text("v1.3.7-rc1", [row("v1.3.7-rc1", h, "PASS") for h in RG.HOSTS])
        self.assertIn("release-ready: yes", text)
        quick = [{"ts": "t", "ref": "v1.3.7-rc1", "host": h, "verdict": "PASS", "reason": "",
                  "steps": {"update": "PASS"}} for h in RG.HOSTS]
        text = RG.table_text("v1.3.7-rc1", quick)
        self.assertIn("release-ready: no - the soak step did not pass on", text)


class ReleaseRefusesBeta(unittest.TestCase):
    """--release refuses a beta (it is an early test build, not a release candidate) and an rc whose full gate
    - the soak step included - did not pass on every host that ran."""

    def test_a_beta_is_refused_even_with_a_passing_table(self):
        rows = [row("v1.3.7-beta.1", h, "PASS") for h in RG.HOSTS]   # (row(): a full gate's rows, soak included)
        ok, lines = RG.release_plan("v1.3.7-beta.1", RG.latest_by_host(rows))
        self.assertFalse(ok)
        text = "\n".join(lines)
        self.assertIn("is a beta - an early test build, not a release candidate", text)
        self.assertIn("vX.Y.Z-rcN", text)                           # (the naming rule: cut an rc, run the full gate)
        self.assertIn("the soak step included", text)

    def test_an_rc_whose_soak_did_not_pass_is_refused_by_host(self):
        quick = [{"ts": "t", "ref": "v1.3.7-rc1", "host": h, "verdict": "PASS", "reason": "",
                  "steps": {"update": "PASS"}} for h in RG.HOSTS]
        ok, lines = RG.release_plan("v1.3.7-rc1", RG.latest_by_host(quick))
        self.assertFalse(ok)
        text = "\n".join(lines)
        self.assertIn("the soak step did not pass on", text)
        for h in RG.HOSTS:
            self.assertIn(h, text)

    def test_main_release_refuses_a_beta(self):
        with tempfile.TemporaryDirectory() as t:
            j = str(Path(t) / "gate.jsonl")
            for h in RG.HOSTS:
                RG.record(Path(j), row("v1.3.7-beta.1", h, "PASS"))
            rc, out = run_main("--release", "v1.3.7-beta.1", "--jsonl", j)
            self.assertEqual(rc, 2)
            self.assertIn("refused", out)
            self.assertIn("beta", out)


class RamGrowthStep(unittest.TestCase):
    """The ram-growth step (PLAN-ram-growth-gate): tools/ram_growth.py on the install's own server; the judge itself
    is tested in tools/test_ram_growth.py."""

    def test_the_step_runs_the_tool_on_the_installs_own_server(self):
        s = steps(ram_answers=400)["ram-growth"]
        self.assertIn('tools/ram_growth.py run --config "$CFG" --port "$PORT" --answers 400', s)
        self.assertIn("./saguaro.sh --config", s)
        self.assertLess(s.index("kill -9 -- -"), s.index("cat saguaro-gate-ram.out"))   # (the verdict comes last)
        self.assertTrue(s.rstrip().endswith("exit $rc"))
        names = [n for n, _ in RG.steps_for("mangonel", "v1.3.0-beta.1", knobs())]
        self.assertEqual(names[-1], "ram-growth")                        # (betas run it too)

    def test_no_proc_is_not_run_before_any_load(self):
        s = steps(host="mac")["ram-growth"]
        self.assertLess(s.index("ram-growth NOT-RUN"), s.index("./saguaro.sh --config"))
        s = win_steps()["ram-growth"]
        self.assertIn("ram-growth NOT-RUN", s)
        self.assertNotIn("ram_growth.py run", s)

    def test_the_soak_judges_its_own_lines(self):
        for s in (steps()["soak"], win_steps()["soak"]):
            self.assertRegex(s, r'tools[/\\]ram_growth\.py"? judge')
            self.assertIn('--in-run --label "soak ram-growth"', s)
        self.assertIn('--offset "$LOG_OFFSET"', steps()["soak"])

    def run_host(self, out, step="ram-growth", rc=0):
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()) as said, \
                mock.patch.object(RG, "steps_for", lambda *a: [(step, "x")]), \
                mock.patch.object(RG, "ssh_run", lambda h, s: (rc, out)):
            path = Path(t) / "g.jsonl"
            RG.run_host("mac", "v1.3.0-rc8", knobs(keep_work=True), path)
            return RG.load_rows(path)[0], said.getvalue()

    def test_not_run_is_recorded_as_that_and_the_report_is_shown(self):
        got, said = self.run_host("ram-growth NOT-RUN: no /proc\n")
        self.assertEqual(got["steps"], {"ram-growth": "NOT-RUN"})
        self.assertIn("NOT-RUN ram-growth", said)
        got, said = self.run_host("ram-growth: \"other\" over 300 lines\nram-growth PASS: fine\n")
        self.assertEqual(got["steps"], {"ram-growth": "PASS"})
        self.assertIn('"other" over 300 lines', said)
        got, _ = self.run_host("soak ram-growth NOT-RUN: 60 ledger lines\n", step="soak")
        self.assertEqual(got["steps"], {"soak": "PASS"})
        got, _ = self.run_host("ram-growth FAIL: it grows\n", rc=1)
        self.assertEqual((got["verdict"], got["reason"]), ("FAIL", "ram-growth: ram-growth FAIL: it grows"))

    def test_a_release_needs_the_step(self):
        full = {k: "PASS" for k in STEP_NAMES + ("soak",)}
        old = {k: v for k, v in full.items() if k != "ram-growth"}       # (rc2's rows: recorded before the step)
        for mac, ok in ((dict(full, **{"ram-growth": "NOT-RUN"}), True), (old, False)):
            rows = [row("v1.3.0-rc8", h, "PASS", steps=mac if h == "mac" else full) for h in RG.HOSTS]
            latest = RG.latest_by_host(rows)
            self.assertEqual(RG.release_plan("v1.3.0-rc8", latest)[0], ok)
            self.assertIn("release-ready: " + ("yes" if ok else "no - the ram-growth step did not run on: mac"),
                          RG.release_ready_line("v1.3.0-rc8", latest, "PASS"))

    def test_too_few_answers_are_refused(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            run_main("mangonel", "v1.3.0-rc8", "--dry-run", "--ram-answers", "50")


class SoakFlags(unittest.TestCase):
    """The CLI's soak knobs: --soak-min 15-30 (default 20), --soak forces the step on any ref, --no-soak skips
    it; the two contradict."""

    def test_soak_min_is_15_to_30(self):
        for bad in ("10", "14", "31", "60"):
            with self.assertRaises(SystemExit):
                run_main("mangonel", "v1.3.0-rc8", "--dry-run", "--soak-min", bad)
        for good in ("15", "20", "30"):
            rc, out = run_main("mangonel", "v1.3.0-rc8", "--dry-run", "--soak-min", good)
            self.assertEqual(rc, 0)
            self.assertIn(f"+ {good} * 60", out)                    # (the deadline: soak_min * 60 s)

    def test_soak_and_no_soak_contradict(self):
        with self.assertRaises(SystemExit):
            run_main("mangonel", "v1.3.0-rc8", "--dry-run", "--soak", "--no-soak")

    def test_the_soak_step_follows_the_flags(self):
        rc, out = run_main("mangonel", "v1.3.0-rc8", "--dry-run", "--no-soak")
        self.assertEqual(rc, 0)
        self.assertNotIn("--- soak ---", out)
        rc, out = run_main("mangonel", "v1.3.0-beta.1", "--dry-run", "--soak")
        self.assertEqual(rc, 0)
        self.assertIn("--- soak ---", out)


class OnlySkipSteps(unittest.TestCase):
    """--only / --skip-steps: the soak can be run alone on a commit, a run with --only is recorded partial,
    and passes of the same commit from several runs add up (PLAN-gate-only-142)."""

    def names(self, host, ref, **kw):
        return [name for name, _ in RG.steps_for(host, ref, knobs(**kw))]

    def test_only_keeps_the_gate_order_not_the_input_order(self):
        self.assertEqual(self.names("mangonel", "v1.3.0-rc8", only="ram-growth,update,soak"),
                         ["update", "ram-growth", "soak"])

    def test_only_soak_on_a_commit(self):
        self.assertEqual(self.names("mangonel", "some/branch", only="soak"), ["soak"])
        self.assertEqual(self.names("win", "some/branch", only="soak"), ["soak"])

    def test_only_load_without_the_load_flag(self):
        self.assertEqual(self.names("mangonel", "some/branch", only="load"), ["load"])

    def test_skip_steps_removes_them_keeping_order(self):
        self.assertEqual(self.names("mangonel", "v1.3.0-rc8", skip_steps="soak,page"),
                         [n for n in STEP_NAMES if n != "page"])

    def test_only_then_skip(self):
        self.assertEqual(self.names("mangonel", "v1.3.0-rc8", only="update,build-log,report",
                                    skip_steps="report"),
                         ["update", "build-log"])

    def test_unknown_names_are_refused(self):
        with self.assertRaises(ValueError):
            self.names("mangonel", "v1.3.0-rc8", only="soak,bogus")
        with self.assertRaises(ValueError):
            self.names("mangonel", "v1.3.0-rc8", skip_steps="bogus")

    def test_no_step_left_is_refused(self):
        with self.assertRaises(ValueError):
            self.names("mangonel", "v1.3.0-rc8", only="soak", skip_steps="soak")

    def test_the_cli_dry_run_runs_only_the_named_step(self):
        rc, out = run_main("mangonel", "some/branch", "--dry-run", "--only", "soak")
        self.assertEqual(rc, 0)
        self.assertIn("--- soak ---", out)
        self.assertNotIn("--- update ---", out)
        with self.assertRaises(SystemExit):
            run_main("mangonel", "v1.3.0-rc8", "--dry-run", "--only", "bogus")

    def test_a_partial_run_is_recorded_partial(self):
        with tempfile.TemporaryDirectory() as t:
            j = Path(t) / "gate.jsonl"
            orig = RG.ssh_run
            RG.ssh_run = lambda host, script: (0, "")
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = RG.run_host("mangonel", "some/branch", knobs(only="soak"), j)
            finally:
                RG.ssh_run = orig
            self.assertEqual(rc, 0)
            rows = RG.load_rows(j)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["steps"], {"soak": "PASS"})
            self.assertIs(rows[0]["partial"], True)

    def _partial_row(self, ref, host, steps, ts, partial=True):
        return {"ts": ts, "ref": ref, "host": host, "verdict": "PASS", "reason": "",
                "steps": steps, "partial": partial}

    def test_partial_passes_of_the_same_commit_add_up(self):
        rows = []
        for h in RG.HOSTS:
            rows.append(self._partial_row("v1.3.0-rc8", h, {"soak": "PASS"}, "2026-12-05T01:00:00+00:00"))
            rows.append(self._partial_row("v1.3.0-rc8", h,
                                          {k: "PASS" for k in (WIN_STEP_NAMES if h == "win" else STEP_NAMES)},
                                          "2026-12-05T02:00:00+00:00"))
        latest = RG.latest_by_host(rows)
        self.assertEqual(latest[("v1.3.0-rc8", "mangonel")]["steps"].get("soak"), "PASS")
        self.assertIs(latest[("v1.3.0-rc8", "mangonel")]["partial"], False)
        ok, _ = RG.release_plan("v1.3.0-rc8", latest)
        self.assertTrue(ok)

    def test_a_partial_run_alone_is_never_release_ready(self):
        rows = [self._partial_row("v1.3.0-rc8", h, {"soak": "PASS", "ram-growth": "PASS"},
                                  "2026-12-05T01:00:00+00:00") for h in RG.HOSTS]
        latest = RG.latest_by_host(rows)
        self.assertIs(latest[("v1.3.0-rc8", "mangonel")]["partial"], True)
        ok, lines = RG.release_plan("v1.3.0-rc8", latest)
        self.assertFalse(ok)
        self.assertIn("partial", "\n".join(lines))
        self.assertIn("partial", RG.release_ready_line("v1.3.0-rc8", latest, "PASS"))
        self.assertIn("partial", RG.table_text("v1.3.0-rc8", rows))

    def test_a_full_run_stays_complete_after_a_partial_soak_rerun(self):
        rows = [row("v1.3.0-rc8", h, "PASS", ts="2026-12-05T01:00:00+00:00") for h in RG.HOSTS]
        rows += [self._partial_row("v1.3.0-rc8", h, {"soak": "PASS"}, "2026-12-05T02:00:00+00:00")
                 for h in RG.HOSTS]
        latest = RG.latest_by_host(rows)
        self.assertIs(latest[("v1.3.0-rc8", "mangonel")]["partial"], False)
        self.assertTrue(RG.release_plan("v1.3.0-rc8", latest)[0])


class MainModes(unittest.TestCase):
    """The CLI's pure modes (no ssh, no GPU): the refusals, --dry-run, --away, --table and --release."""

    def test_an_unknown_host_is_refused(self):
        rc, out = run_main("nosuchhost", "v1.3.0-rc8", "--dry-run", "--gguf", GGUF)
        self.assertEqual(rc, 2)
        self.assertIn("unknown host", out)

    def test_no_gguf_is_needed(self):
        rc, out = run_main("mangonel", "v1.3.0-rc8", "--dry-run")
        self.assertEqual(rc, 0)
        self.assertNotIn("--gguf is needed", out)

    def test_dry_run_prints_every_step_and_runs_nothing(self):
        rc, out = run_main("mangonel", "v1.3.0-rc8", "--dry-run", "--gguf", GGUF)
        self.assertEqual(rc, 0)
        for name in STEP_NAMES + ("soak",):
            self.assertIn(f"--- {name} ---", out)
        self.assertIn(f"the gate on mangonel ({RG.HOSTS['mangonel']['desc']}): v1.3.0-rc8", out)
        self.assertIn("the gate never writes into the production install, nor uses its ports", out)
        self.assertIn("./saguaro.sh --yes --no-start", out)

    def test_dry_run_prints_the_prod_clear_actions(self):
        """The plans: --dry-run prints the claim / stop / restore / hold actions and the in-flight wait too."""
        rc, out = run_main("mangonel", "v1.3.0-rc8", "--dry-run")
        self.assertEqual(rc, 0)
        self.assertIn("ALWAYS restored", out)
        self.assertIn(f"a CLAIM line in the host's {RG.STATUS_FILE}", out)
        self.assertIn(RG.MANGONEL_UNLOAD, out)
        self.assertIn("touch /tmp/mangonel.hold", out)
        self.assertIn("live.active / live.queued", out)                # (the plan gate-inflight-check's wait)
        self.assertIn(f"up to {RG.INFLIGHT_MIN} min after the hold, then AWAY", out)
        self.assertIn(RG.MANGONEL_METRICS, out)                        # (the endpoint the read goes through)
        rc, out = run_main("paul", "v1.3.0-rc8", "--dry-run")
        self.assertEqual(rc, 0)
        self.assertIn("/tmp/paul.hold on mangonel", out)
        self.assertIn(RG.P40_LOG, out)
        rc, out = run_main("mac", "v1.3.0-rc8", "--dry-run")
        self.assertEqual(rc, 0)
        self.assertNotIn("ALWAYS restored", out)                    # (the Mac runs its own gate locally)
        self.assertNotIn("CLAIM release-gate", out)

    def test_dry_run_masks_the_key(self):
        """The key file's content is read and embedded in the step's scripts (it travels over ssh's stdin, never
        written to the host) - --dry-run is the one place it could leak, and it prints it masked."""
        with tempfile.TemporaryDirectory() as t:
            kf = Path(t) / "key.txt"
            kf.write_text("sekret-42\n", encoding="utf-8")
            rc, out = run_main("mangonel", "v1.3.0-rc8", "--dry-run", "--key-file", str(kf))
            self.assertEqual(rc, 0)
            self.assertNotIn("sekret-42", out)
            self.assertIn("GATE_KEY='***'", out)

    def test_a_missing_key_file_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = run_main("mangonel", "v1.3.0-rc8", "--dry-run", "--key-file", str(Path(t) / "none.txt"))
            self.assertEqual(rc, 2)
            self.assertIn("cannot read the key file", out)

    def test_win_dry_run_prints_every_step_and_runs_nothing(self):
        rc, out = run_main("win", "v1.3.0-rc8", "--dry-run", "--beta", WIN_BETA)
        self.assertEqual(rc, 0)
        for name in WIN_STEP_NAMES + ("soak",):
            self.assertIn(f"--- {name} ---", out)
        self.assertIn(f"the gate on win ({RG.HOSTS['win']['desc']}): v1.3.0-rc8", out)
        self.assertIn("the gate never writes into the production install, nor uses its ports", out)
        self.assertIn("powershell -NoProfile -ExecutionPolicy Bypass -Command -", out)   # (the VM's shell over ssh)
        self.assertNotIn("saguaro.sh", out)

    def test_away_records_and_the_table_shows_it(self):
        with tempfile.TemporaryDirectory() as t:
            j = str(Path(t) / "gate.jsonl")
            rc, out = run_main("mortar", "v1.3.0-rc8", "--away", "hardware down", "--jsonl", j)
            self.assertEqual(rc, 0)
            self.assertIn("AWAY mortar: hardware down (recorded)", out)
            rows = RG.load_rows(Path(j))
            self.assertEqual(rows[0]["verdict"], "AWAY")
            self.assertEqual(rows[0]["reason"], "hardware down")
            rc, out = run_main("--table", "v1.3.0-rc8", "--jsonl", j)
            self.assertEqual(rc, 0)
            self.assertIn("mortar    AWAY    hardware down", out)
            self.assertIn("gate: FAIL", out)                           # (the other four hosts have no recorded run)

    def test_release_without_a_table_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = run_main("--release", "v1.3.0-rc8", "--jsonl", str(Path(t) / "none.jsonl"))
            self.assertEqual(rc, 2)
            self.assertIn("refused", out)

    def test_release_with_a_passing_table_prints_the_commands(self):
        with tempfile.TemporaryDirectory() as t:
            j = str(Path(t) / "gate.jsonl")
            for h in RG.HOSTS:
                RG.record(Path(j), row("v1.3.0-rc8", h, "PASS"))
            rc, out = run_main("--release", "v1.3.0-rc8", "--jsonl", j)
            self.assertEqual(rc, 0)
            self.assertIn("the rc passed: v1.3.0-rc8", out)
            self.assertIn("gh release create v1.3.0", out)

    def test_table_without_any_record(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = run_main("--table", "--jsonl", str(Path(t) / "none.jsonl"))
            self.assertEqual(rc, 0)
            self.assertIn("no gate runs recorded yet", out)




class RunAs(unittest.TestCase):
    def test_paul_runs_as_the_service_user(self):
        self.assertEqual(RG.remote_shell("paul"), ["sudo", "-n", "-u", "llm", "-H", "bash", "-s"])

    def test_the_others_run_as_the_login(self):
        for h in ("mangonel", "mortar", "mac"):
            self.assertEqual(RG.remote_shell(h), ["bash", "-s"])

    def test_win_runs_powershell_over_ssh(self):
        # (the VM's OpenSSH server with PowerShell as the remote shell: the steps arrive on stdin, and
        # -Command - reads them there; the win2 tasks left no other remote mechanism in the tree)
        self.assertEqual(RG.remote_shell("win"),
                         ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", "-"])

class OldCompilerPrecheck(unittest.TestCase):
    """PLAN-old-compiler-gate item 2: the gate's old-compiler step - tools/old_compiler_check.py on this
    checkout, run before any host - and so before any card step - is touched.  The check's own verdict is the
    step's (a failed target refuses the deployment), and no docker - its exit 3 - is NOT-RUN, never a refusal."""

    def _run(self, rc, skip=False):
        calls = []

        def fake(cmd):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, rc)

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            verdict = RG.old_compiler_precheck(run=fake, skip=skip)
        return verdict, out.getvalue(), calls

    def test_the_command_is_the_tool_with_this_python(self):
        _, _, calls = self._run(0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1:], [str(RG.ROOT / "tools" / "old_compiler_check.py")])
        self.assertEqual(calls[0][0], sys.executable)

    def test_pass(self):
        verdict, out, _ = self._run(0)
        self.assertEqual(verdict, 0)
        self.assertIn("old compiler", out)

    def test_a_failed_target_refuses_the_deployment(self):
        verdict, out, _ = self._run(1)
        self.assertEqual(verdict, 2)
        self.assertIn("refused", out)

    def test_no_docker_is_not_run_not_a_refusal(self):
        verdict, out, _ = self._run(3)
        self.assertEqual(verdict, 0)
        self.assertIn("NOT-RUN", out)

    def test_skip_flag_runs_nothing_and_shows_skipped_not_pass(self):
        verdict, out, calls = self._run(0, skip=True)
        self.assertEqual(verdict, 0)
        self.assertEqual(calls, [])
        self.assertIn("SKIPPED", out)
        self.assertIn("not a PASS", out)   # (shown as skipped, never as a pass)

    def test_low_room_skip_is_skipped_not_a_pass(self):
        verdict, out, _ = self._run(4)
        self.assertEqual(verdict, 0)
        self.assertIn("SKIPPED", out)
        self.assertIn("not a PASS", out)   # (shown as skipped, never as a pass)

    def test_disk_full_is_named_as_disk_full_not_a_build_failure(self):
        verdict, out, _ = self._run(5)
        self.assertEqual(verdict, 2)
        self.assertIn("disk full", out)
        self.assertNotIn("does not build on an old PC", out)

    def test_disk_full_names_both_disks_the_check_uses(self):
        # (gate-disk-full-142 item 2: exit 5 now covers the container's own compile too - the line names
        #  both disks the step needs, docker's data folder and the checkout's filesystem)
        verdict, out, _ = self._run(5)
        self.assertEqual(verdict, 2)
        self.assertIn("docker's data folder", out)
        self.assertIn("checkout's filesystem", out)


if __name__ == "__main__":
    unittest.main()
