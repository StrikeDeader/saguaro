"""tools/test_p3_exit.py - PLAN-p3-exit-gate-kit: the P3 exit kit's pure parts on fakes.  No ssh, no card, no
server, no GPU: every check's script is asserted as text (and syntax-checked with `bash -n` where bash is
there, the test_release_gate.py pattern), the timing guard and the /metrics verdict are the pure decisions
between their inputs and faked facts, run_host is tested with a fake ssh_run that records every call, and the
results files land in a temp dir under scratch/ - nothing is written outside it.

What is pinned, per the plan's asks:
  * the per-host check list (the plan's P3 Exit: GM, G1, G3, G4, step_overhead, the grow-stall read; the Mac's
    MU-1 reconcile + arena-regrow scenarios), in run order, gs first;
  * the missing inputs are NOT-RUN with their pointer, never passed silently (g3 without --g3-baseline);
    the Mac's two scenarios are the tool's own and need no script on the host;
  * the MU-1 quiet-point sampler (tools/mu1_quiet.py) on fake metrics/footprint feeds: a quiet point passes
    (the ledger within 256 MiB of the external footprint, the engine's same-instant gap agreeing with the
    external one within 64 MiB), a point under movement never reaches quiet and FAILs, a disagreeing or a
    missing engine gap FAILs, the movement window's samples are every one within the bar with at least one,
    and the bars and the timing are the manager's ruling's (256 / 64 / 8 s / 240 s / 5 s);
  * the card protocol: the CLAIM line is THIS run's tag (p3-exit-<host>), the trap removes exactly it; the Mac
    is never wrapped with a production stop; mangonel holds its agents and unloads through llama-swap; mortar
    stops the service only if it was active; Paul's box stops ONLY its production Qwen4 server process, with
    the GPU-1 recheck and the VRAM check on GPU 1 only;
  * the timing guard's refusals, one fake per rule: another run's CLAIM, clocks unlocked / unreadable on
    mangonel's 4x T4 (and NOT required on mortar's AMD or Paul's single card), GPU 1 not idle / unreadable on
    Paul's box; a met rule passes;
  * PLAN gs-clock-under-load: the guard reads the driver's lock report first (`nvidia-smi -q -d CLOCK`,
    read-only) and the live-clock CSV only as the fallback - a locked card sags below the pin under a
    production's load and the guard reads the facts before the wrap stops production - and the measured JSON
    rides only from a result file THIS run wrote (the run's own config hash / mtime at/after the script's
    start, never `ls -t` over every run's files): a refused run's REFUSE lines stay in its tail;
  * the /metrics verdict: saguaro_grow_stall_total 0 is the hard rule; the step host seconds are required to
    be reported and recorded; the two counters this tree does not emit yet are notes, not fails;
  * the arena (PLAN-p3-exit-arena-na, D-061): an engine running WITHOUT the host K/V arena - 1.4.0's default -
    emits none of the three step facts, so g3-metrics is N/A with the plan's reason and the run goes on.  The
    four signals are pinned strongest-first (the engine's own /metrics report, the step facts' presence, the
    install config's two arms of host_arena_on, and "nothing to read" keeping today's hard rule), the config
    probe's own source is run against a fake config (a missing or malformed file is an error, never an
    "off"), and the whole check runs against a fake endpoint serving an arena-off body;
  * the host verdict: PASS only when every check PASSed or is N/A; a FAIL stops only the checks that depend
    on it (the graph: gs -> everything, no other edge, so a g1 FAIL leaves g3 / g4 / step-overhead running);
    a REFUSED / NOT-RUN check without any FAIL is INCOMPLETE;
  * run_host's own logic with a fake ssh: the results file per host with the measured numbers, Paul's hold
    touched and removed around its model checks, the g3-metrics verdict applied to the body (a 200 curl is
    not a pass when the stall counter says otherwise);
  * the step-overhead build-dir pick on a fake tree (the plan's ask - "test both picks with a fake tree"):
    the install's own engine build per the config's backend (CUDA build/qfn, HIP build-hip/qfn, Metal
    build-metal), --build-dir overriding, a missing build or a build without the target failing and naming
    --build-dir;
  * the g3-metrics check against a fake metrics endpoint (the plan's ask - "test with a fake metrics
    endpoint"): it reads the BETA's server on the kit's own port - used when it answers, started by the
    check when it does not and stopped again when the check started it - never the config's port (8080,
     production's on the card boxes); --metrics-url still points elsewhere;
  * PLAN-g4-pressure-cleanup: the saving checks (gm/g4-saves/g4-smoke) carry the disk-space pre-check BEFORE
    the card protocol (a refusal before anything is claimed, stopped or loaded), --keep-work rides through to
    the gates' run.py call and the release gate's step tools, and mu1-reconcile's scenario deletes its run's
    own session saves when it ends (--keep-work keeps them);
  * the table and the CLI's refusals (unknown host, the production install as --beta).

    /opt/llm/saguaro/.venv/bin/python -m unittest tools.test_p3_exit -v   (stdlib only)
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import p3_exit as P  # noqa: E402
import release_gate as RG  # noqa: E402
import mu1_quiet as MQ  # noqa: E402  (the MU-1 quiet-point sampler the mu1-reconcile check is built on)

BETA = "/opt/llm/saguaro-beta"
# Windows' bash is the WSL stub - with no distribution installed, every call ends in its store message, so it
# is not a bash these tests can run against (the same reason the sweep tools' bash tests skip on nt).
HAS_BASH = os.name != "nt" and shutil.which("bash") is not None
BASH_SKIP = ("Windows' bash is the WSL stub - with no distribution installed, every call ends in its "
             "store message")


def scratch_dir() -> Path:
    """The temp folders' parent, created if missing: scratch/ is git-ignored, so a FRESH checkout has no
    scratch/ and TemporaryDirectory(dir=...) there errors out before a test runs (p3-exit-gate-kit N1).
    The tests keep writing only under scratch/ - the fix is the mkdir, not a move to the system temp."""
    d = ROOT / "scratch"
    d.mkdir(parents=True, exist_ok=True)
    return d


def knobs(**kw) -> argparse.Namespace:
    d = dict(beta=BETA, config=None, note="P3 exit (1.4.0)", g3_baseline=None,
             metrics_url=None, prod_key="", port=8091, longctx_tokens=200000, longctx_timeout=3600,
             build_dir=None, start_timeout=600, out="scratch/p3-exit", hold_unloaded=None)
    d.update(kw)
    return argparse.Namespace(**d)


FULL = dict(g3_baseline="v1.3.10")
HOLD_SPEC = "http://127.0.0.1:8080,Qwen4-35B-A3B-UD-Q4_K_XL,/home/ken/.config/llama-swap-claude-key"


# `llm-gpu-clocks status`'s real answer: per-card CSV, every card at the T4's 1590 MHz pin (tools/gate/run.py's
# clocks_state reads it since gate-run-preflight; a "locked" word alone is unknown)
LOCKED_CSV = "0, 1590 MHz, 42.51 W, 44.50\n1, 1590 MHz, 40.10 W, 43.80\n2, 1590 MHz, 41.02 W, 44.10\n3, 1590 MHz, 39.77 W, 43.50\n"

# PLAN gs-clock-under-load: the live SM clock sags below the pin under a production's load even on a LOCKED
# card - mangonel's 70 W T4s read 930-1470 MHz while serving (12-22, read-only) - so the live CSV alone cannot
# vouch for the lock on a busy box (and the guard reads the facts before the wrap stops production)
UNDER_LOAD_CSV = ("0, 1050 MHz, 65.00 W, 60.0\n1, 1245 MHz, 68.00 W, 61.0\n"
                  "2, 975 MHz, 69.00 W, 62.0\n3, 1470 MHz, 61.00 W, 59.0\n")

# `nvidia-smi -q -d CLOCK` on a driver that reports the lock (the plan's "Locked" lines): every card's Locked
# Clocks at the 1590 pin while the live clock sags under the load
LOCKED_Q = ("GPU 00000000:03:00.0\n    Clocks\n        Graphics : 1050 MHz\n    Locked Clocks\n"
            "        Graphics : 1590 MHz\n"
            "GPU 00000000:04:00.0\n    Clocks\n        Graphics : 1245 MHz\n    Locked Clocks\n"
            "        Graphics : 1590 MHz\n"
            "GPU 00000000:84:00.0\n    Clocks\n        Graphics : 975 MHz\n    Locked Clocks\n"
            "        Graphics : 1590 MHz\n"
            "GPU 00000000:85:00.0\n    Clocks\n        Graphics : 1470 MHz\n    Locked Clocks\n"
            "        Graphics : 1590 MHz\n")

# The REAL mangonel driver's -q -d CLOCK shape (620.70.06, checked 12-22 read-only): Applications Clocks
# deprecated, NO "Locked" section, Clock Policy only Auto Boost N/A - the -lgc lock is invisible to nvidia-smi
# there, so the lock reading vouches for nothing and the live-clock fallback decides
NO_LOCK_REPORT_Q = ("GPU 00000000:03:00.0\n    Clocks\n        Graphics : 1590 MHz\n"
                    "    Applications Clocks\n        Graphics : Requested functionality has been deprecated\n"
                    "    Clock Policy\n        Auto Boost : N/A\n"
                    "GPU 00000000:04:00.0\n    Clocks\n        Graphics : 1590 MHz\n"
                    "    Applications Clocks\n        Graphics : Requested functionality has been deprecated\n"
                    "    Clock Policy\n        Auto Boost : N/A\n"
                    "GPU 00000000:84:00.0\n    Clocks\n        Graphics : 1590 MHz\n"
                    "    Applications Clocks\n        Graphics : Requested functionality has been deprecated\n"
                    "    Clock Policy\n        Auto Boost : N/A\n"
                    "GPU 00000000:85:00.0\n    Clocks\n        Graphics : 1590 MHz\n"
                    "    Applications Clocks\n        Graphics : Requested functionality has been deprecated\n"
                    "    Clock Policy\n        Auto Boost : N/A\n")

class CheckTable(unittest.TestCase):
    def test_every_host_gets_the_p3_exit_checks(self):
        want = ["gs", "gm", "g1", "g3", "g3-metrics", "g4", "g4-saves", "g4-smoke", "step-overhead"]
        for host in P.HOSTS:
            names = [c["name"] for c in P.checks_for(host, knobs(**FULL))]
            self.assertEqual(names, want + (["mu1-reconcile", "arena-regrow"] if host == "mac" else []),
                             host)

    def test_gs_is_first_and_g3_is_the_only_linux_timing_check(self):
        checks = P.checks_for("mangonel", knobs(**FULL))
        self.assertEqual(checks[0]["name"], "gs")
        timed = [c["name"] for c in checks if c["timing"]]
        self.assertEqual(timed, ["g3"])
        mac_timed = [c["name"] for c in P.checks_for("mac", knobs(**FULL)) if c["timing"]]
        self.assertEqual(mac_timed, ["g3", "arena-regrow"])

    def test_g3_without_a_baseline_is_not_run_with_its_pointer(self):
        g3 = [c for c in P.checks_for("mangonel", knobs()) if c["name"] == "g3"][0]
        self.assertIsNone(g3["script"])
        self.assertIn("--g3-baseline", g3["notrun"])
        self.assertIn("v1.3.10", g3["notrun"])

    def test_g3_with_a_baseline_runs_the_gate_with_it(self):
        g3 = [c for c in P.checks_for("mangonel", knobs(**FULL)) if c["name"] == "g3"][0]
        self.assertIn("--gate G3", g3["script"])
        self.assertIn("--g3-baseline v1.3.10", g3["script"])
        self.assertIn("--claim-tag p3-exit-mangonel", g3["script"])

    def test_the_hold_rides_on_the_g3_check_only(self):
        """PLAN-bench-hold-unloaded: --hold-unloaded URL,MODEL,KEYFILE rides on the g3 timing check - the
        KEYFILE's path on the command line (its content never: the gate reads it on the host and sends it as
        a header from the file), the other checks carry no hold."""
        a = knobs(**FULL, hold_unloaded=HOLD_SPEC)
        by = {c["name"]: c for c in P.checks_for("mangonel", a)}
        self.assertIn(f"--hold-unloaded {HOLD_SPEC}", by["g3"]["script"])
        for name in ("gs", "gm", "g1", "g3-metrics", "g4", "g4-saves", "g4-smoke", "step-overhead"):
            self.assertNotIn("--hold-unloaded", by[name]["script"], name)
        # without the option, no check carries it
        by = {c["name"]: c for c in P.checks_for("mangonel", knobs(**FULL))}
        self.assertNotIn("--hold-unloaded", by["g3"]["script"])

    def test_the_cli_refuses_a_malformed_hold_spec(self):
        for bad in ("bad", "http://x,y"):
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                rc = P.main(["mangonel", "--beta", BETA, "--hold-unloaded", bad, "--dry-run"])
            self.assertEqual(rc, 2)
            self.assertIn("refused:", buf.getvalue())

    def test_mu1_reconcile_is_the_tools_own_and_needs_no_script_on_the_host(self):
        # PLAN-p3-mu1-quiet-point: the generated scenario needs nothing on the host but the install itself
        c = [x for x in P.checks_for("mac", knobs()) if x["name"] == "mu1-reconcile"][0]
        self.assertIsNone(c["notrun"])
        s = c["script"]
        self.assertIn("tools/mu1_quiet.py", s)          # the sampler the scenario is built on
        self.assertIn("CLAIM p3-exit-mac:", s)          # the claim line rides (the gate's claim check)
        for name in ("at-load", "after-100K", "after-give-way", "after-drop"):
            self.assertIn("point " + name, s)           # the four quiet points
        self.assertIn("--tol-mib 256", s)               # the bars, as before
        self.assertIn("--agree-mib 64", s)
        self.assertIn("--quiet-s 8", s)
        self.assertIn("--maxwait 240", s)
        self.assertIn("sleep 5", s)                     # the engine gap watched every 5 s during movement

    def test_arena_regrow_is_the_tools_own_too(self):
        c = [x for x in P.checks_for("mac", knobs()) if x["name"] == "arena-regrow"][0]
        self.assertIsNone(c["notrun"])
        s = c["script"]
        self.assertIn('tools/arena_regrow.py" --config "$CFG"', s)
        self.assertIn("CLAIM p3-exit-mac:", s)
        self.assertIn("run-arena-regrow-", s)
        self.assertIn("SAGUARO_CACHE_CLEAR_API=1", s)   # the drop
        self.assertIn(P.MEASURED_MARK, s)
        self.assertNotIn("moving_verdict", s)           # none of mu1-reconcile's body

    def test_the_mac_scenarios_are_bash_with_every_token_filled(self):
        for c in P.checks_for("mac", knobs()):
            if c["name"] in ("mu1-reconcile", "arena-regrow"):
                self.assertNotRegex(c["script"], r"@[A-Z]+@")
                r = subprocess.run(["bash", "-n"], input=c["script"], text=True, capture_output=True)
                self.assertEqual(r.returncode, 0, r.stderr)

    def test_the_dependency_graph_is_gs_and_nothing_else(self):
        """PLAN-p3-exit-arena-na: a FAIL must not stop the independent checks.  The graph is one edge - gs ->
        every other check (a tree that is not clean or not of this build voids every number under it) - and no
        other: gm, g1, g3, g3-metrics, g4, g4-saves, g4-smoke, step-overhead and the Mac's scenarios depend on
        nothing but gs."""
        for host in P.HOSTS:
            for c in P.checks_for(host, knobs(**FULL)):
                want = () if c["name"] == "gs" else ("gs",)
                self.assertEqual(c["depends"], want, f"{host}/{c['name']}")

    def test_every_script_is_valid_bash(self):
        if not HAS_BASH:
            self.skipTest("no bash on this box")
        for host in P.HOSTS:
            for a in (knobs(), knobs(**FULL), knobs(config="saguaro-q.json", build_dir="build-hip",
                                                    metrics_url="http://127.0.0.1:8080/metrics"),
                      knobs(**FULL, hold_unloaded=HOLD_SPEC), knobs(**FULL, keep_work=True)):
                for c in P.checks_for(host, a):
                    if c.get("notrun"):
                        continue
                    p = subprocess.run(["bash", "-n"], input=RG._mask_key(c["script"], a), text=True,
                                       capture_output=True)
                    self.assertEqual(p.returncode, 0, f"{host}/{c['name']}: {p.stderr[:300]}")


class PressureCleanup(unittest.TestCase):
    """PLAN-g4-pressure-cleanup: the three checks that run a saving step carry the plan's disk-space pre-check
    BEFORE the card protocol (a refusal happens before anything is claimed, stopped or loaded); --keep-work
    rides through to the gates' run.py call and the release gate's step tools; and mu1-reconcile's scenario
    deletes its run's own session saves when it ends."""

    def test_the_saving_checks_carry_the_pre_check_before_the_card_protocol(self):
        by = {c["name"]: c for c in P.checks_for("mangonel", knobs(**FULL))}
        for name, step in (("gm", "long-ctx"), ("g4-saves", "restart-saves"), ("g4-smoke", "served-smoke")):
            s = by[name]["script"]
            self.assertIn("REFUSED:", s, name)                       # the plan's pre-check refusal
            self.assertIn("disk full at $GATE_SAVE_DIR", s, name)     # (point 3: disk full, with the path)
            self.assertIn("df -Pk", s, name)                         # ... reads the filesystem holding the saves
            self.assertIn(f"({RG.STEP_SAVE_MIB[step]} + {RG.SAVE_CHECK_MARGIN_GB} * 1024) * 1024", s, name)
            # the refusal comes before the card protocol's CLAIM line: nothing is claimed, stopped or loaded
            self.assertLess(s.index("REFUSED:"), s.index('GATE_CLAIM="CLAIM p3-exit-mangonel'), name)
        for name in ("gs", "g1", "g3", "g3-metrics", "g4", "step-overhead"):
            self.assertNotIn("PLAN-g4-pressure-cleanup", by[name]["script"], name)

    def test_keep_work_rides_to_the_gates_run_call_and_the_step_tools(self):
        by = {c["name"]: c for c in P.checks_for("mangonel", knobs(**FULL, keep_work=True))}
        self.assertIn('--out "$GATE_OUT" --keep-work', by["g4"]["script"])   # the G4 gate keeps its steps' saves
        for name, tool in (("gm", "long_ctx_check.py"), ("g4-saves", "vision_smoke.py"),
                           ("g4-smoke", "served_smoke.py")):
            self.assertIn(tool, by[name]["script"], name)
            self.assertIn("--keep-work", by[name]["script"], name)           # the step tools keep their folders
        by = {c["name"]: c for c in P.checks_for("mangonel", knobs(**FULL))}   # (no keep_work: none carries it)
        for name in ("g4", "gm", "g4-saves", "g4-smoke"):
            self.assertNotIn("--keep-work", by[name]["script"], name)

    def test_mu1_reconcile_deletes_its_run_s_sessions_unless_keep_work(self):
        s = [c for c in P.checks_for("mac", knobs()) if c["name"] == "mu1-reconcile"][0]["script"]
        self.assertIn("trap 'stop_srv;", s)                       # the EXIT trap ...
        self.assertIn('rm -rf "$RUN/sessions"', s)                # ... deletes the run's saved conversations
        self.assertIn("deletes its own saved conversations", s)   # (the NOTE says what the step ends with)
        s = [c for c in P.checks_for("mac", knobs(keep_work=True)) if c["name"] == "mu1-reconcile"][0]["script"]
        self.assertNotIn('rm -rf "$RUN/sessions"', s)             # --keep-work keeps them
        self.assertIn("trap 'stop_srv;", s)                       # ... the trap still restores production

    def test_keep_work_rides_through_the_cli(self):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = P.main(["mortar", "--dry-run", "--beta", BETA, "--keep-work"])
        self.assertEqual(rc, 0)
        self.assertIn("--keep-work", buf.getvalue())


class CardProtocol(unittest.TestCase):
    def test_the_claim_is_this_runs_tag_and_the_trap_removes_exactly_it(self):
        for host in ("mangonel", "mortar", "paul", "mac"):
            c = [x for x in P.checks_for(host, knobs(**FULL)) if x["name"] == "g1"][0]
            s = c["script"]
            self.assertIn(f'GATE_CLAIM="CLAIM p3-exit-{host}:', s)
            self.assertIn(f"echo \"$GATE_CLAIM\" >> {RG.STATUS_FILE}", s)
            self.assertIn('grep -vxF "$GATE_CLAIM"', s)          # the trap's removal: the exact line
            self.assertIn("trap gate_restore EXIT", s)

    def test_g1_runs_the_gate_with_the_hosts_own_name(self):
        # the batch's card rule is host-aware (GPU 1 only on Paul, the config's gpu elsewhere): the host name
        # that reaches tools/gate/run.py is what picks it
        for host in ("mangonel", "mortar", "paul", "mac"):
            c = [x for x in P.checks_for(host, knobs(**FULL)) if x["name"] == "g1"][0]
            self.assertIn(f"tools/gate/run.py --gate G1 --host {host} ", c["script"])

    def test_g1_runs_fresh_unless_resume_g1_is_asked_for(self):
        """PLAN-g1-no-stale-resume: the 12-22 exit resumed the cache's g1/runs.jsonl holding beta.10's five
        12-19 runs and judged beta.16 FAIL on them.  G1 now starts over by default; --resume-g1 opts in."""
        for host in ("mangonel", "mortar", "paul", "mac"):
            plain = [x for x in P.checks_for(host, knobs(**FULL)) if x["name"] == "g1"][0]["script"]
            self.assertIn("--g1-fresh", plain)
            resumed = [x for x in P.checks_for(host, knobs(resume_g1=True, **FULL))
                       if x["name"] == "g1"][0]["script"]
            self.assertNotIn("--g1-fresh", resumed)
        # no other check picks the flag up: it is G1's batch that resumes runs.jsonl
        for name in ("gs", "gm", "g4", "g4-saves", "g4-smoke"):
            s = [x for x in P.checks_for("mortar", knobs(**FULL)) if x["name"] == name][0]["script"]
            self.assertNotIn("--g1-fresh", s)

    def test_mac_is_never_wrapped_with_a_production_stop(self):
        for name in ("gm", "g1", "g3", "g4", "g4-saves", "g4-smoke"):
            c = [x for x in P.checks_for("mac", knobs(**FULL)) if x["name"] == name][0]
            s = c["script"]
            self.assertNotIn("systemctl", s)
            self.assertNotIn("llama-swap", s)
            self.assertNotIn("p40_stop", s)
            self.assertNotIn("gate_vram_held", s)
            self.assertIn("CLAIM p3-exit-mac:", s)   # the claim line rides anyway (the gate's claim check)

    def test_mangonel_holds_its_agents_and_unloads_through_llama_swap(self):
        c = [x for x in P.checks_for("mangonel", knobs(**FULL)) if x["name"] == "g3"][0]
        s = c["script"]
        self.assertIn("touch /tmp/mangonel.hold", s)
        self.assertIn("rm -f /tmp/mangonel.hold", s)          # the trap restores
        self.assertIn(RG.MANGONEL_UNLOAD, s)                  # llama-swap's unload, llama-swap stays up
        self.assertNotIn("systemctl", s)

    def test_mortar_stops_the_service_only_if_it_was_active(self):
        c = [x for x in P.checks_for("mortar", knobs(**FULL)) if x["name"] == "g3"][0]
        s = c["script"]
        self.assertIn("systemctl is-active --quiet saguaro", s)
        self.assertIn('GATE_WAS_ACTIVE=1', s)
        self.assertIn("if [ \"$GATE_WAS_ACTIVE\" = 1 ]", s)   # the trap starts it only if it was active

    def test_paul_stops_only_his_production_server_with_gpu1_rules(self):
        c = [x for x in P.checks_for("paul", knobs(**FULL)) if x["name"] == "g3"][0]
        s = c["script"]
        self.assertIn("p40_stop", s)                          # ONLY the production Qwen4 server process
        self.assertIn(RG.P40_CFG, s)
        self.assertNotIn(RG.MANGONEL_UNLOAD, s)               # never llama-swap's unload API
        self.assertIn("p40_gpu1_used", s)                     # the GPU-1 recheck right before the step
        self.assertIn("-i 1", s)                              # the VRAM check on GPU 1 only

    def test_the_cards_empty_wait_runs_before_the_model_checks_load(self):
        # (PLAN-gate-wait-cards-empty: the wrap that stops production also waits for the cards to empty before
        # the check loads - the shared helper tools/gate/cards.py with the install's own venv python, a timeout
        # fails the check, a beta without the helper is a NOTE; Paul waits on GPU 1 only)
        for host in ("mangonel", "mortar", "paul"):
            c = [x for x in P.checks_for(host, knobs(**FULL)) if x["name"] == "g3"][0]
            s = c["script"]
            self.assertIn(f"{BETA}/.venv/bin/python {BETA}/tools/gate/cards.py wait"
                          + (" --gpus 1" if host == "paul" else "")
                          + " --below-mib 1024 --timeout-s 180 || exit 1", s, host)
            self.assertLess(s.index("tools/gate/cards.py wait"),
                            s.index("tools/gate/run.py --gate G3"), host)
        c = [x for x in P.checks_for("mac", knobs(**FULL)) if x["name"] == "g3"][0]
        self.assertNotIn("tools/gate/cards.py", c["script"])  # (mac is never wrapped with a production stop)

    def test_gs_carries_the_claim_but_stops_nothing(self):
        c = [x for x in P.checks_for("mangonel", knobs(**FULL)) if x["name"] == "gs"][0]
        s = c["script"]
        self.assertIn("CLAIM p3-exit-mangonel:", s)
        self.assertNotIn(RG.MANGONEL_UNLOAD, s)
        self.assertNotIn("systemctl", s)

    def test_g3_metrics_reads_the_betas_own_server_and_carries_the_model_protocol(self):
        # 12-19/20: the check read the config's port (8080 - production's on the card boxes) and measured the
        # production install; it reads the beta server on the kit's own port (--port), starting it when it is
        # not up - a model load, so the model steps' protocol rides - unless --metrics-url names a server
        # elsewhere (then nothing is loaded: no wrap, as before)
        for host in ("mangonel", "mortar", "paul", "mac"):
            c = [x for x in P.checks_for(host, knobs(**FULL)) if x["name"] == "g3-metrics"][0]
            self.assertEqual(c["wrap"], "full", host)
            s = c["script"]
            self.assertIn("PORT=8091", s)                            # the kit's own port, never production's
            self.assertIn('URL="http://127.0.0.1:$PORT/metrics"', s)
            self.assertIn("serve/server.py", s)                      # the beta server the check starts
            self.assertIn("kill -- -", s)                            # ... and stops only what it started
            self.assertIn(f"CLAIM p3-exit-{host}:", s)
            if host != "paul":
                # the config's port is never read for the URL (Paul's wrap reads the PRODUCTION config's port
                # for the in-flight wait - production's, by design)
                self.assertNotIn('get("port"', s)
        c = [x for x in P.checks_for("mangonel", knobs(**FULL, metrics_url="http://127.0.0.1:9999/metrics"))
             if x["name"] == "g3-metrics"][0]
        self.assertEqual(c["wrap"], "none")
        s = c["script"]
        self.assertNotIn("CLAIM", s)
        self.assertNotIn("serve/server.py", s)
        self.assertIn("URL=http://127.0.0.1:9999/metrics", s)

    def test_step_overhead_is_the_ctest_seat_and_never_wrapped(self):
        c = [x for x in P.checks_for("mangonel", knobs(**FULL)) if x["name"] == "step-overhead"][0]
        s = c["script"]
        self.assertNotIn("CLAIM", s)
        self.assertIn("--build-dir", s)                       # a build without it names the fix
        # the default picks the install's OWN top build folder (the config's backend), where step_overhead
        # is registered - 12-19/20: the default build/ was wrong on mortar, whose HIP install builds into
        # build-hip; p3-exit-kit-defaults 1,2: the engine's <BUILD>/qfn subfolder was wrong too (the test is
        # in the top-level CMakeLists.txt, never in the engine's subfolder)
        self.assertIn('"hip": "build-hip"', s)
        self.assertIn('"build"', s)
        self.assertNotIn("build/qfn", s)
        c2 = [x for x in P.checks_for("mortar", knobs(build_dir="build-hip"))
              if x["name"] == "step-overhead"][0]
        self.assertIn("ctest --test-dir build-hip -R '^step_overhead$'", c2["script"])


@unittest.skipIf(not HAS_BASH, BASH_SKIP)
class StepOverheadBuildDir(unittest.TestCase):
    """The step-overhead check's build-dir pick on a FAKE TREE (the plan: "test both picks with a fake
    tree"): the generated script runs locally (bash) against a fake install - a config, the build folders
    it may pick, a .venv/bin/python that is this test's python, and a fake `ctest` on PATH that
    records the dir it was called with.  No card, no ctest, nothing written outside scratch/."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=str(scratch_dir()))
        self.root = Path(self.tmp.name)
        self.beta = self.root / "beta"
        (self.beta / ".venv" / "bin").mkdir(parents=True)
        py = self.beta / ".venv" / "bin" / "python"
        py.write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')     # the install's python stand-in
        py.chmod(0o755)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        ctest = self.bin / "ctest"
        ctest.write_text('#!/bin/sh\nprintf \'%s\\n\' "$@" >> "$FAKE_CTEST_LOG"\n'
                         'exit "${FAKE_CTEST_RC:-0}"\n')
        ctest.chmod(0o755)
        self.log = self.root / "ctest-args.txt"

    def tearDown(self):
        self.tmp.cleanup()

    def tree(self, config: dict | None = None, build_dirs=()):
        if config is not None:
            (self.beta / "saguaro-test.json").write_text(json.dumps(config))
        for d in build_dirs:
            p = self.beta / d
            p.mkdir(parents=True, exist_ok=True)
            (p / "CTestTestfile.cmake").write_text("")

    def run_script(self, ctest_rc=0, **kw):
        a = knobs(beta=str(self.beta), config="saguaro-test.json", **kw)
        script = P._step_overhead_script(a)
        env = dict(os.environ, PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}",
                   FAKE_CTEST_LOG=str(self.log), FAKE_CTEST_RC=str(ctest_rc))
        p = subprocess.run(["bash", "-c", script], text=True, capture_output=True, env=env,
                           cwd=str(self.root), timeout=60)
        args = self.log.read_text().split() if self.log.exists() else []
        return p, args

    def test_a_hip_install_picks_build_hip(self):
        # mortar's shape (12-19/20): the HIP install's top build is build-hip, not build/; the test is
        # registered there, never in the engine's build-hip/qfn subfolder (p3-exit-kit-defaults 1,2)
        self.tree({"backend": "hip", "exe": "build-hip/saguaro-qfn"}, build_dirs=["build-hip"])
        p, args = self.run_script()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(args, ["--test-dir", "build-hip", "-R", "^step_overhead$",
                                "--output-on-failure"])
        self.assertIn("build-hip (", p.stdout)                # the pick is named in the log

    def test_a_cuda_install_picks_build(self):
        # no backend key: CUDA is the default (saguaro.py's own pick)
        self.tree({"exe": "build/saguaro-qfn"}, build_dirs=["build"])
        p, args = self.run_script()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(args, ["--test-dir", "build", "-R", "^step_overhead$",
                                "--output-on-failure"])

    def test_the_pick_is_the_top_folder_where_step_overhead_lives(self):
        # p3-exit-kit-defaults 1,2 at the shape that caught it: a fake ctest answering the real way (rc 8 -
        # no such test - in the engine's <BUILD>/qfn subfolder, rc 0 in the top folder, where the top-level
        # CMakeLists.txt registers it) sees the check pick the top folder and pass on the correct build.
        ctest = self.bin / "ctest"
        ctest.write_text('#!/bin/sh\nprev=""\ndir=""\nfor a in "$@"; do\n'
                         '  if [ "$prev" = "--test-dir" ]; then dir="$a"; fi\n  prev="$a"\ndone\n'
                         'case "$dir" in\n  */qfn) exit 8 ;;\n  *) exit 0 ;;\nesac\n')
        ctest.chmod(0o755)
        self.tree({"backend": "hip", "exe": "build-hip/saguaro-qfn"},
                  build_dirs=["build-hip", "build-hip/qfn"])
        p, args = self.run_script()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("build-hip (", p.stdout)

    def test_a_metal_install_picks_build_metal(self):
        self.tree({"backend": "metal", "exe": "build-metal/qfn/saguaro-qfn"}, build_dirs=["build-metal"])
        p, args = self.run_script()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(args, ["--test-dir", "build-metal", "-R", "^step_overhead$",
                                "--output-on-failure"])

    def test_build_dir_overrides_the_pick(self):
        # --build-dir names the dir: no config pick runs (no config on the tree at all)
        self.tree(config=None, build_dirs=["custom"])
        p, args = self.run_script(build_dir="custom")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(args, ["--test-dir", "custom", "-R", "^step_overhead$",
                                "--output-on-failure"])
        self.assertIn("--build-dir", p.stdout)

    def test_a_missing_build_fails_naming_build_dir(self):
        self.tree({"backend": "hip"})                        # the pick is build-hip: not there
        p, args = self.run_script()
        self.assertEqual(p.returncode, 1)
        self.assertEqual(args, [])                           # ctest never called
        self.assertIn("--build-dir", p.stdout)
        self.assertIn("build-hip", p.stdout)                 # the missing dir is named

    def test_a_build_without_the_target_fails_rc_8_naming_the_fix(self):
        self.tree({"backend": "hip"}, build_dirs=["build-hip"])
        p, args = self.run_script(ctest_rc=8)
        self.assertEqual(p.returncode, 8)
        self.assertEqual(args, ["--test-dir", "build-hip", "-R", "^step_overhead$",
                                "--output-on-failure"])
        self.assertIn("Release", p.stdout)                   # the fix is named, not a silent pass


class MeasuredDump(unittest.TestCase):
    """PLAN gs-clock-under-load: the measured JSON rides only from a result file THIS run wrote - the run's
    own config hash's file with an mtime at/after the script's start (GATE_START), else any matching file
    with a fresh mtime.  The old `ls -t | head -1` took the newest matching file of ANY run: when the run
    refused (the gate writes no result JSON on a refusal) it carried an older run's and pushed the run's
    REFUSE lines out of the tail.  The dump runs locally (bash) against a fake install in scratch/."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=str(scratch_dir()))
        self.root = Path(self.tmp.name)
        (self.root / "beta" / ".venv" / "bin").mkdir(parents=True)
        py = self.root / "beta" / ".venv" / "bin" / "python"
        py.write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
        py.chmod(0o755)
        self.cfg = self.root / "beta" / "saguaro-test.json"
        self.cfg.write_text(json.dumps({"exe": "x"}))
        self.gh = hashlib.sha256(self.cfg.read_bytes()).hexdigest()[:16]
        self.gate_out = self.root / "gate-out"
        self.gate_out.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def run_dump(self, files, lag=0):
        """The dump snippet with GATE_START `lag` seconds back: the real script starts at 0 (the gate writes
        its result file DURING the run), so a file this run wrote has an mtime >= the start; lag > 0 fakes
        that the start was earlier."""
        for n in os.listdir(self.gate_out):
            (self.gate_out / n).unlink()
        for name, age in files:
            p = self.gate_out / name
            p.write_text(json.dumps({"gate": "GS", "verdict": "PASS", "file": name}))
            t = time.time() - age
            os.utime(p, (t, t))
        script = (f'BETA={self.root / "beta"}\nGATE_START=$(( $(date +%s) - {lag} ))\n'
                  f'CFG={self.cfg}\nGATE_OUT={self.gate_out}\n'
                  + P._measured_dump("GS", "mangonel") + "exit 0\n")
        p = subprocess.run(["bash", "-c", script], text=True, capture_output=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout

    @unittest.skipIf(not HAS_BASH, BASH_SKIP)
    def test_the_dump_takes_only_a_result_file_this_run_wrote(self):
        # the stale file of an older run (the 12-22 bug: `ls -t` took it when this run refused and wrote none)
        self.assertEqual(self.run_dump([("gate-GS-mangonel-deadbeefdeadbeef.json", 3600)]), "")
        # the file this run wrote (its own config hash, mtime after the script's start): it rides along
        out = self.run_dump([(f"gate-GS-mangonel-{self.gh}.json", 5)], lag=60)
        self.assertIn(P.MEASURED_MARK, out)
        self.assertIn('"verdict"', out)
        # a fresh file of another config rides too (the mtime rule), an older run's never does
        out = self.run_dump([("gate-GS-mangonel-0000000000000000.json", 5),
                             ("gate-GS-mangonel-stalestalestal.json", 3600)], lag=60)
        self.assertEqual(out.count(P.MEASURED_MARK), 1)
        self.assertIn("0000000000000000", out)          # the fresh file's own content rides
        self.assertNotIn("stalestalestal", out)         # the older run's file never does
        # the refused run's case: nothing written during the run -> nothing rides, the REFUSE lines stay the tail
        self.assertEqual(self.run_dump([]), "")

    def test_the_gate_script_carries_the_start_and_the_fresh_pick(self):
        s = P._gate_script("mangonel", knobs(**FULL), "GS", "", "claim")
        self.assertIn("GATE_START=$(date +%s)", s)      # the script's start, before the gate runs
        self.assertIn("hashlib.sha256", s)              # the run's own config hash (the result file's name)
        self.assertIn("stat -c %Y", s)                  # the mtime check (GNU stat; BSD's `stat -f %m` rides ||)
        self.assertNotIn("ls -t", s)                    # the old newest-of-ANY-run pick is gone


class TimingGuard(unittest.TestCase):
    def facts(self, **kw):
        d = {"status": "", "clocks": (0, LOCKED_CSV), "clocks_lock": None, "gpu1_used_mib": 0}
        d.update(kw)
        return d

    def test_another_runs_claim_refuses_everywhere(self):
        for host in P.HOSTS:
            refusals = P.timing_guard(host, self.facts(
                status="CLAIM release-gate: v1.4.0-rc1 2026-12-17\n",
                clocks=(0, LOCKED_CSV), gpu1_used_mib=0))
            self.assertTrue(any("another run" in r for r in refusals), host)

    def test_this_runs_claim_and_an_empty_log_pass(self):
        for status in ("", f"CLAIM p3-exit-mangonel: P3 exit 2026-12-18\n"):
            self.assertEqual(P.timing_guard("mangonel", self.facts(status=status)), [])

    def test_mangonel_clocks_unlocked_or_unreadable_refuse(self):
        r = P.timing_guard("mangonel", self.facts(clocks=(0, "clocks: unlocked")))
        self.assertTrue(any("unlocked" in x and "PERF-6" in x for x in r), r)
        for clocks in ((None, ""), (127, "llm-gpu-clocks: command not found"), (0, "garbage")):
            r = P.timing_guard("mangonel", self.facts(clocks=clocks))
            self.assertTrue(any("unreadable" in x for x in r), (clocks, r))

    def test_mangonel_locked_clocks_pass(self):
        self.assertEqual(P.timing_guard("mangonel", self.facts(clocks=(0, LOCKED_CSV))), [])

    def test_the_lock_reading_vouches_under_load_where_the_live_clock_sags(self):
        """PLAN gs-clock-under-load: the guard reads the driver's lock report first - the guard takes the facts
        BEFORE the check's wrap stops production, and under a production's load the live SM clock sags below
        the pin even on a locked card (mangonel's 70 W T4s, 930-1470 MHz), so the sag alone must not refuse."""
        self.assertEqual(P.timing_guard("mangonel", self.facts(clocks=(0, UNDER_LOAD_CSV),
                                                                clocks_lock=(0, LOCKED_Q))), [])
        # a lock off the pin contradicts: refuses unlocked
        r = P.timing_guard("mangonel", self.facts(clocks=(0, UNDER_LOAD_CSV),
                                                  clocks_lock=(0, LOCKED_Q.replace("1590 MHz", "1500 MHz"))))
        self.assertTrue(any("unlocked" in x and "PERF-6" in x for x in r), r)
        # a driver without a lock report (mangonel's today) falls to the live CSV: the idle pin vouches,
        # the under-load sag refuses (unknown), as before
        self.assertEqual(P.timing_guard("mangonel", self.facts(clocks=(0, LOCKED_CSV),
                                                               clocks_lock=(0, NO_LOCK_REPORT_Q))), [])
        r = P.timing_guard("mangonel", self.facts(clocks=(0, UNDER_LOAD_CSV),
                                                  clocks_lock=(0, NO_LOCK_REPORT_Q)))
        self.assertTrue(any("unreadable" in x for x in r), r)

    def test_the_clock_clause_does_not_apply_on_mortar_or_pauls_single_card(self):
        # mortar is AMD (measured unlocked, noted per row - PERF-6's own exception); Paul's box is single-card
        self.assertEqual(P.timing_guard("mortar", self.facts(clocks=None)), [])
        self.assertEqual(P.timing_guard("paul", self.facts(clocks=None, gpu1_used_mib=0)), [])
        self.assertEqual(P.timing_guard("mac", self.facts(clocks=None)), [])

    def test_pauls_gpu1_must_be_idle_and_readable(self):
        r = P.timing_guard("paul", self.facts(gpu1_used_mib=20000))
        self.assertTrue(any("idle only" in x and "GPU 1" in x for x in r), r)
        r = P.timing_guard("paul", self.facts(gpu1_used_mib=None))
        self.assertTrue(any("cannot be read" in x for x in r), r)
        self.assertEqual(P.timing_guard("paul", self.facts(gpu1_used_mib=P.PAUL_GPU1_MIB)), [])

    def test_collect_facts_reads_only_what_the_rules_need(self):
        calls = []

        def ssh(host, script):
            calls.append(script)
            # the fact reads are the collect_facts commands exactly (a wrapped check script also carries
            # nvidia-smi / the card log - the vram block and the claim trap - so the match is the prefix)
            if script.startswith("cat " + RG.STATUS_FILE):
                return 0, "CLAIM x: y\n"
            if script.startswith("sudo -n llm-gpu-clocks status"):
                return 0, LOCKED_CSV
            if script.startswith("nvidia-smi -q -d CLOCK"):
                return 0, LOCKED_Q          # the driver's lock reading (PLAN gs-clock-under-load, read-only)
            if script.startswith("nvidia-smi --query-gpu=memory.used"):
                return 0, "1234\n"
            return 1, ""

        facts = P.collect_facts("mangonel", ssh, knobs())
        self.assertEqual(facts["status"], "CLAIM x: y\n")
        self.assertEqual(facts["clocks"], (0, LOCKED_CSV))
        self.assertEqual(facts["clocks_lock"], (0, LOCKED_Q))     # the lock reading rides along (read-only)
        self.assertFalse(any("--query-gpu=memory.used" in c for c in calls))   # the GPU-USE read is Paul's only
        calls.clear()
        facts = P.collect_facts("paul", ssh, knobs())
        self.assertEqual(facts["gpu1_used_mib"], 1234)
        self.assertFalse(any("llm-gpu-clocks" in c for c in calls))  # single card: the clause does not apply
        self.assertFalse(any("nvidia-smi -q -d CLOCK" in c for c in calls))
        calls.clear()
        facts = P.collect_facts("mortar", ssh, knobs())
        self.assertFalse(any("llm-gpu-clocks" in c or "nvidia-smi" in c for c in calls))


class MetricsVerdict(unittest.TestCase):
    def body(self, **engine):
        base = {"saguaro_grow_stall_total": 0, "saguaro_step_host_seconds_decode": 0.00002,
                "saguaro_step_host_seconds_prefill": 0.004}
        base.update(engine)
        return {"engine": base, "live": {}}

    def test_the_clean_body_passes_and_records_the_numbers(self):
        ok, detail, measured = P.metrics_verdict(self.body())
        self.assertTrue(ok)
        self.assertIn("saguaro_grow_stall_total 0", detail)
        self.assertEqual(measured["saguaro_step_host_seconds_decode"], 0.00002)

    def test_a_counted_stall_fails(self):
        ok, detail, _ = P.metrics_verdict(self.body(saguaro_grow_stall_total=3))
        self.assertFalse(ok)
        self.assertIn("saguaro_grow_stall_total is 3", detail)
        self.assertIn("requires 0 in G3", detail)

    def test_a_missing_required_key_fails(self):
        body = self.body()
        del body["engine"]["saguaro_grow_stall_total"]
        ok, detail, _ = P.metrics_verdict(body)
        self.assertFalse(ok)
        self.assertIn("did not report saguaro_grow_stall_total", detail)

    def test_the_counters_this_tree_does_not_emit_yet_are_notes_not_fails(self):
        ok, detail, measured = P.metrics_verdict(self.body())
        self.assertTrue(ok)
        self.assertIn("not reported by this build", detail)
        self.assertNotIn("saguaro_quiet_wait_seconds", measured)
        ok, detail, measured = P.metrics_verdict(
            self.body(saguaro_quiet_wait_seconds=1.5, saguaro_return_after_give_total=0))
        self.assertTrue(ok)
        self.assertNotIn("not reported", detail)
        self.assertEqual(measured["saguaro_return_after_give_total"], 0)

    def test_a_body_that_is_not_a_metrics_answer_fails(self):
        for body in (None, "not json", [], {"live": {}}):
            ok, detail, _ = P.metrics_verdict(body)
            self.assertFalse(ok, body)


class ArenaNotApplicable(unittest.TestCase):
    """PLAN-p3-exit-arena-na / D-061: the host K/V arena is OFF by default in 1.4.0 and the engine emits the
    three step facts only with it on, so g3-metrics is NOT-APPLICABLE on a default install.  arena_off()'s
    four signals, strongest first, and the config probe the check's script prints."""

    @staticmethod
    def body(**engine):
        return {"engine": dict(engine), "live": {}}

    def test_the_engine_says_so_on_its_own_metrics(self):
        """Signal 1: the serve setup's INFO kv_host_arena= (generate.cpp, beside pregrow_wired), folded into
        /metrics' engine section - the strongest signal, and it wins over any other."""
        off, why = P.arena_off(self.body(**{P.ARENA_KEY: 0}), {"config": "/c.json", "env": "1",
                                                                "memory_mode": "dedicated"})
        self.assertTrue(off)
        self.assertIn(P.ARENA_KEY + "=0", why)
        off, _ = P.arena_off(self.body(**{P.ARENA_KEY: 1}))
        self.assertFalse(off)
        # an engine that reports the arena ON but emits none of the facts is NOT excused: the hard rule stands
        off, _ = P.arena_off(self.body(**{P.ARENA_KEY: 1}), {"config": "/c.json", "env": "",
                                                              "memory_mode": ""})
        self.assertFalse(off)

    def test_a_report_that_is_not_a_zero_or_a_one_is_no_signal(self):
        for said in ("yes", None, True, {}, [0]):
            # with nothing else to read: no signal at all, the hard rule stands
            self.assertFalse(P.arena_off(self.body(**{P.ARENA_KEY: said}), {})[0], said)
            # and with a config whose two arms are both false, the config decides - the report said nothing
            self.assertTrue(P.arena_off(self.body(**{P.ARENA_KEY: said}),
                                        {"config": "/c.json", "env": "", "memory_mode": ""})[0], said)

    def test_the_facts_themselves_prove_the_arena_is_on(self):
        """Signal 2: saguaro_grow_stall_total / the step host seconds exist only inside the engine's
        `if (pregrow_wired)` - their presence says the arena is on whatever the config says."""
        off, _ = P.arena_off(self.body(saguaro_grow_stall_total=0),
                             {"config": "/c.json", "env": "", "memory_mode": ""})
        self.assertFalse(off)
        off, _ = P.arena_off(self.body(saguaro_step_host_seconds_decode=0.001))
        self.assertFalse(off)

    def test_the_configs_two_arms_of_host_arena_on(self):
        """Signal 3: the install's config - host_arena_on() is SAGUARO_KV_HOST_ARENA=1 or the dedicated memory
        mode; both false is the arena off, and the config is named in the reason."""
        off, why = P.arena_off(self.body(), {"config": "/opt/llm/saguaro-beta/saguaro-q.json",
                                             "env": "", "memory_mode": "shared"})
        self.assertTrue(off)
        self.assertIn("/opt/llm/saguaro-beta/saguaro-q.json", why)
        self.assertIn(P.ARENA_SWITCH, why)
        self.assertFalse(P.arena_off(self.body(), {"config": "/c.json", "env": "1", "memory_mode": ""})[0])
        self.assertFalse(P.arena_off(self.body(), {"config": "/c.json", "env": "",
                                                   "memory_mode": "dedicated"})[0])
        self.assertFalse(P.arena_off(self.body(), {"config": "/c.json", "env": 1, "memory_mode": ""})[0])
        # a value that only LOOKS like the switch is not it (host_arena_on: v[0] == '1', nothing else)
        self.assertTrue(P.arena_off(self.body(), {"config": "/c.json", "env": "true", "memory_mode": ""})[0])
        self.assertTrue(P.arena_off(self.body(), {"config": "/c.json", "env": "0", "memory_mode": ""})[0])

    def test_no_signal_at_all_keeps_the_hard_rule(self):
        """Signal 4: nothing to read - no report, no facts, no usable config (the --metrics-url path, a config
        that could not be read, no probe output): today's FAIL, never a silent N/A."""
        for arena in (None, {}, {"error": "the config could not be read: nope"},
                      {"error": "the config is not a JSON object"}, {"env": "", "memory_mode": ""}):
            off, why = P.arena_off(self.body(), arena)
            self.assertFalse(off, arena)
            self.assertEqual(why, "")
        for body in (None, "not json", [], {"live": {}}):
            self.assertFalse(P.arena_off(body, {"config": "/c.json", "env": ""})[0], body)

    def test_parse_arena_reads_the_probes_line(self):
        facts = {"config": "/c.json", "env": "", "memory_mode": ""}
        out = P.parse_arena(f"noise\n{P.ARENA_MARK}\n" + json.dumps(facts) + "\nmore noise")
        self.assertEqual(out, facts)
        self.assertEqual(P.parse_arena("no marker"), {})                 # the --metrics-url path prints none
        self.assertEqual(P.parse_arena(f"{P.ARENA_MARK}\nnot json"), {})  # a probe that said nothing usable
        self.assertEqual(P.parse_arena(f"{P.ARENA_MARK}\n[1, 2]"), {})   # not an object
        self.assertEqual(P.parse_arena(None), {})

    def test_the_probe_reads_the_configs_arms_and_never_says_off_for_a_missing_file(self):
        """The script's own probe: the config's env and settings.memory_mode, and an "error" (never an
        "off") when the config cannot be read - a false signal must not become a false N/A."""
        script = P._arena_probe()
        self.assertIn(P.ARENA_MARK, script)
        self.assertIn(P.ARENA_SWITCH, script)
        self.assertIn("settings", script)
        with tempfile.TemporaryDirectory(dir=str(scratch_dir())) as tmp:
            cfg = Path(tmp) / "c.json"
            cfg.write_text(json.dumps({"env": {P.ARENA_SWITCH: "1"},
                                       "settings": {"memory_mode": "dedicated"}}), encoding="utf-8")
            p = subprocess.run([sys.executable, "-c", P.ARENA_PROBE_PY, str(cfg)], text=True,
                               capture_output=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            got = json.loads(p.stdout)
            self.assertEqual(got["env"], "1")
            self.assertEqual(got["memory_mode"], "dedicated")
            self.assertEqual(got["config"], str(cfg))
            p = subprocess.run([sys.executable, "-c", P.ARENA_PROBE_PY, str(Path(tmp) / "gone.json")],
                               text=True, capture_output=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("error", json.loads(p.stdout))
            self.assertNotIn("env", json.loads(p.stdout))
            # a config that is not an object is an error too, never an "off"
            bad = Path(tmp) / "bad.json"
            bad.write_text("[1, 2]", encoding="utf-8")
            p = subprocess.run([sys.executable, "-c", P.ARENA_PROBE_PY, str(bad)], text=True,
                               capture_output=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("error", json.loads(p.stdout))


class Mu1Quiet(unittest.TestCase):
    """The MU-1 quiet-point sampler (tools/mu1_quiet.py) on fake metrics/footprint feeds: quiet, moving,
    disagreeing engine gap.  No server, no card, no ssh - the kit's own rule - every feed a value the test
    scripts, the clock the test advances."""

    @staticmethod
    def log_text(pairs):
        """-> the engine log's text from (clock time, line) pairs: the movement regex reads the line's head
        timestamp (the engine log's own shape, p3lib's quiet parses it the same way)."""
        return "".join(datetime.datetime.fromtimestamp(t).strftime(MQ.TS_FMT) + " " + ln + "\n"
                       for t, ln in pairs)

    class Clock:
        def __init__(self, t):
            self.t = t

        def now(self):
            return self.t

        def sleep(self, s):
            self.t += s

    def feeds(self, log, footprint=20585.0, ledger=(20566.0, {"experts@unified": 13351.4}), gap=19.7):
        return dict(read_log=lambda: log, read_footprint=lambda: footprint, read_ledger=lambda: ledger,
                    read_gap=lambda: gap)

    def take(self, clock, log, **kw):
        return MQ.take_point("at-load", sleep=clock.sleep, now=clock.now, **self.feeds(log, **kw))

    LM = datetime.datetime(2026, 12, 20, 4, 0, 5).timestamp()   # (the last movement line's instant)

    def test_a_quiet_point_passes_with_the_engine_gap_agreeing(self):
        # 30 s past the last movement, the footprint steady: the point is read, the ledger is within the bar
        # of the external footprint and the engine's gap agrees with the external diff
        log = self.log_text([(self.LM, "mem.unified_coalesce{asks=9,needs=1,want=1500000000}")])
        s = self.take(self.Clock(self.LM + 30), log)
        self.assertTrue(s["ok"], s["detail"])
        self.assertTrue(s["quiet"]["quiet"])
        self.assertAlmostEqual(s["diff_mib"], -19.0, delta=0.2)
        self.assertAlmostEqual(s["agree_mib"], 0.0, delta=1.0)

    def test_a_point_under_movement_never_reaches_quiet_and_fails(self):
        # the movement never stops (a line posted at the clock's every step): the bounded wait ends with no
        # quiet moment and the point FAILs - a point read under movement is void
        clock = self.Clock(self.LM)

        def moving_log():
            return self.log_text([(clock.t, "mem.unified_regrow_done regrown=4504289280")])

        s = MQ.take_point("moving", read_log=moving_log, read_footprint=lambda: 20585.0,
                          read_ledger=lambda: (20566.0, {}), read_gap=lambda: 19.7,
                          sleep=clock.sleep, now=clock.now, quiet_s=8, maxwait_s=60)
        self.assertFalse(s["ok"])
        self.assertIn("quiet moment", s["detail"])
        self.assertFalse(s["quiet"]["quiet"])

    def test_a_warn_storm_of_posted_asks_still_reaches_the_quiet_point(self):
        # the MAC NOTE (PLAN-p3-mu1-quiet-point): macOS can sit in warn for 10 min posting asks every 2 s that
        # the drain declines - a posted ask (mem.pressure_mac_ask) is not movement, so the storm never voids
        # the point: the wait stays bounded and the point passes on the steady footprint (counting posted asks
        # would burn the bound and FAIL every point - a timing failure the method exists to eliminate)
        clock = self.Clock(self.LM)

        def storm_log():
            # the monitor posts an ask at every read (the same-level window is 2 s): the storm never stops
            return self.log_text([(clock.t, "mem.pressure_mac_ask{level=warn,bytes=1500000000,"
                                             "pool_used=14000000000,asked_total=1500000000}")])

        s = MQ.take_point("at-load", read_log=storm_log, read_footprint=lambda: 20585.0,
                          read_ledger=lambda: (20566.0, {}), read_gap=lambda: 19.7,
                          sleep=clock.sleep, now=clock.now, quiet_s=8, maxwait_s=60)
        self.assertTrue(s["ok"], s["detail"])
        self.assertTrue(s["quiet"]["quiet"])

    def test_a_disagreeing_engine_gap_fails_the_point(self):
        # the engine's gap stands far from the external diff: the in-engine figure is not verified -> FAIL
        log = self.log_text([(self.LM, "gave way: 7.20 GB")])
        s = self.take(self.Clock(self.LM + 30), log, gap=-500.0)
        self.assertFalse(s["ok"])
        self.assertIn("disagrees", s["detail"])

    def test_a_missing_engine_gap_fails_the_point(self):
        # a build that reports no saguaro_reconcile_footprint_gap_bytes cannot record the agreement -> FAIL
        log = self.log_text([(self.LM, "gave way: 7.20 GB")])
        s = self.take(self.Clock(self.LM + 30), log, gap=None)
        self.assertFalse(s["ok"])
        self.assertIn("saguaro_reconcile_footprint_gap_bytes", s["detail"])

    def test_a_point_past_the_bar_fails(self):
        log = self.log_text([(self.LM, "gave way: 7.20 GB")])
        s = self.take(self.Clock(self.LM + 30), log, ledger=(24000.0, {}), gap=19.7)
        self.assertFalse(s["ok"])
        self.assertIn("past the 256 MiB bound", s["detail"])

    def test_an_unreadable_footprint_fails_the_point(self):
        # quiet is reached (the footprint reads steady over the window) but the point's own read then fails:
        # the point FAILs on the unreadable external footprint
        log = self.log_text([(self.LM, "gave way: 7.20 GB")])
        clock = self.Clock(self.LM + 30)
        reads = {"n": 0}

        def fp():
            reads["n"] += 1
            return 20585.0 if reads["n"] <= 2 else None     # steady over the window, then the read fails

        s = MQ.take_point("at-load", read_log=lambda: log, read_footprint=fp,
                          read_ledger=lambda: (20566.0, {}), read_gap=lambda: 19.7,
                          sleep=clock.sleep, now=clock.now)
        self.assertFalse(s["ok"])
        self.assertIn("external footprint could not be read", s["detail"])

    def test_the_moving_verdict_every_sample_within_the_bar_and_at_least_one(self):
        ok, detail = MQ.moving_verdict([-67.7, 53.4, -20.0], 256)
        self.assertTrue(ok)
        self.assertIn("worst -67.7 MiB", detail)
        ok, detail = MQ.moving_verdict([-67.7, 300.0], 256)     # one sample past the bar -> FAIL
        self.assertFalse(ok)
        self.assertIn("1 of 2", detail)
        ok, _ = MQ.moving_verdict([], 256)                       # no samples -> the movement was not driven
        self.assertFalse(ok)

    def test_the_bars_and_the_timing_are_the_rulings(self):
        self.assertEqual(MQ.MU1_TOL_MIB, 256)        # the ledger vs footprint bar at the points and during movement
        self.assertEqual(MQ.MU1_AGREE_MIB, 64)       # the engine's gap agrees with the external one within this
        self.assertEqual(MQ.MU1_QUIET_S, 8)          # quiet: two whole report cycles after the last movement
        self.assertEqual(MQ.MU1_MAXWAIT_S, 240)      # the bounded wait
        self.assertEqual(MQ.MU1_MOVE_EVERY_S, 5)     # the engine gap sampled every 5 s during movement
        self.assertEqual(MQ.MU1_STEADY_MIB, 64)      # the footprint steady within this over the window
        self.assertEqual(MQ.MU1_SETTLE_S, 3)         # ... over 3 s, then one more report

    def test_the_movement_regex_is_the_scenarios_own(self):
        # the Mac report's own movement lines match; an ordinary INFO line does not
        for ln in ("mem.unified_give{want=1500000000,freed=1500000000}",
                   "mem.unified_coalesce{asks=9,needs=1,want=1500000000}",
                   "gave back 1520 slots (1.50 GB with the tables)",
                   "the expert arena grew back 2.89 GB (1520 slots)",
                   "the expert arena refills its 1520 revived slots",
                   "gave way: 7.20 GB",
                   "K/V grew to 163840 cells",
                   "mem.unified_regrow_done regrown=4504289280",
                   "mem.unified_kv_yield{freed=1325564960}",
                   "hold a prompt's buffers"):
            self.assertTrue(MQ.MOVE_RE.search(ln), ln)
        for ln in ("INFO saguaro_step_host_seconds_decode=0.0001",
                   "the ledger books 12.0 GB before the arena",
                   "some ordinary line",
                   # the MAC NOTE (PLAN-p3-mu1-quiet-point): the quiet detector counts only gives that RAN,
                   # not asks posted - the drain's ran give is mem.unified_give (above); the monitor's
                   # posted-ask line is NOT movement (a warn storm posts it every 2 s while the drain declines)
                   "mem.pressure_mac_ask{level=warn,bytes=1500000000,pool_used=14000000000,"
                   "asked_total=1500000000}"):
            self.assertFalse(MQ.MOVE_RE.search(ln), ln)

    def test_parse_gap_walks_the_metrics_body(self):
        body = {"engine": {"saguaro_reconcile_footprint_gap_bytes": 20631347,
                           "saguaro_reconcile_gap_bytes{dev=0}": 123}}
        self.assertEqual(MQ.parse_gap(body), 19.7)
        self.assertIsNone(MQ.parse_gap({"engine": {}}))     # no gap: None (the point FAILs on it)
        self.assertIsNone(MQ.parse_gap(None))

    def test_parse_ledger_takes_the_mem_section_then_the_gpu_map_fallback(self):
        body = {"mem": {"unified": {"experts": 14000000000, "kv": 6000000000}}}
        total, rows = MQ.parse_ledger(body)
        # (the total is the sum of the rows as p3lib's ledger prints it: each row rounded to a MiB first)
        self.assertAlmostEqual(total, round(14000000000 / 2**20, 1) + round(6000000000 / 2**20, 1), places=1)
        self.assertEqual(rows["experts@unified"], round(14000000000 / 2**20, 1))
        # the older ride: the gpu_map's engine parts with vision_own
        body = {"gpu_map": [{"dev": 0, "parts": {"weights": 10000000000, "kv": 4000000000}, "vision_own": 500000000}]}
        total, rows = MQ.parse_ledger(body)
        self.assertAlmostEqual(total, round(14500000000 / 2**20, 1))
        self.assertEqual(rows["vision_own@0"], 500000000)
        self.assertEqual(MQ.parse_ledger({}), (None, {}))

    def test_parse_step_facts_reads_the_p3_metrics(self):
        body = {"engine": {"saguaro_grow_stall_total": 0, "saguaro_step_host_seconds_decode": 0.0001,
                           "saguaro_step_host_seconds_prefill": 0.02, "model": "x"}}
        facts = MQ.parse_step_facts(body)
        self.assertEqual(facts[".engine.saguaro_grow_stall_total"], 0)
        self.assertEqual(facts[".engine.saguaro_step_host_seconds_decode"], 0.0001)
        self.assertNotIn(".engine.model", facts)

    def test_arena_now_reads_the_latest_arena_line(self):
        log = self.log_text([(self.LM, "the expert arena 14.40 GB is now"),
                             (self.LM + 1, "expert arena 12.90 GB")])
        self.assertEqual(MQ.arena_now(log), 12.9)
        self.assertIsNone(MQ.arena_now("no arena line here"))


class VerdictsAndRecord(unittest.TestCase):
    def test_the_host_verdict(self):
        self.assertEqual(P.host_verdict([{"verdict": "PASS"}] * 3), "PASS")
        self.assertEqual(P.host_verdict([{"verdict": "PASS"}, {"verdict": "FAIL"}]), "FAIL")
        self.assertEqual(P.host_verdict([{"verdict": "PASS"}, {"verdict": "NOT-RUN"}]), "INCOMPLETE")
        self.assertEqual(P.host_verdict([{"verdict": "REFUSED"}]), "INCOMPLETE")
        self.assertEqual(P.host_verdict([]), "INCOMPLETE")

    def test_an_n_a_check_is_decided_not_skipped(self):
        """PLAN-p3-exit-arena-na: a check the host's own build makes inapplicable (the arena-off g3-metrics)
        is decided WITH its reason, so it does not hold the host's verdict at INCOMPLETE the way a REFUSED /
        NOT-RUN check does - but a FAIL anywhere still wins."""
        self.assertEqual(P.host_verdict([{"verdict": "PASS"}, {"verdict": "N/A"}]), "PASS")
        self.assertEqual(P.host_verdict([{"verdict": "N/A"}]), "PASS")
        self.assertEqual(P.host_verdict([{"verdict": "N/A"}, {"verdict": "FAIL"}]), "FAIL")
        self.assertEqual(P.host_verdict([{"verdict": "N/A"}, {"verdict": "REFUSED"}]), "INCOMPLETE")

    def test_parse_measured(self):
        doc = {"gate": "G3", "verdict": "PASS"}
        out = P.parse_measured(f"x\n{P.MEASURED_MARK}\n" + json.dumps(doc))
        self.assertEqual(out, doc)
        out = P.parse_measured(f"{P.MEASURED_MARK}\n" + json.dumps(doc) + "\nssh stderr noise")
        self.assertEqual(out, doc)                      # trailing noise does not spoil it
        self.assertIsNone(P.parse_measured("no marker here"))
        out = P.parse_measured(f"{P.MEASURED_MARK}\nnot json at all")
        self.assertIn("raw", out)

    def test_mark_disturbed(self):
        """PLAN-bench-hold-unloaded: the row is marked only when the gate's record says the run was
        disturbed; everything else (no record, a quiet hold) carries no mark."""
        for measured in (None, {}, {"gate": "G3"}, {"hold_unloaded": {"disturbed": False}},
                         {"hold_unloaded": "not a record"}):
            self.assertNotIn("disturbed", P.mark_disturbed({"name": "g3"}, measured))
        row = P.mark_disturbed({"name": "g3"}, {"hold_unloaded": {"disturbed": True}})
        self.assertTrue(row["disturbed"])


class RunHost(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=str(scratch_dir()))
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def ssh_factory(self, stall=0, fail_at=None, g3_hold=False, metrics_body=None, arena_facts=None):
        calls = []

        def ssh(host, script):
            calls.append((host, script))
            # the fact reads are the collect_facts commands exactly (a wrapped check script also carries
            # nvidia-smi / the card log - the vram block and the claim trap - so the match is the prefix)
            if script.startswith("cat " + RG.STATUS_FILE):
                return 0, ""
            if script.startswith("sudo -n llm-gpu-clocks status"):
                return 0, LOCKED_CSV
            if script.startswith("nvidia-smi -q -d CLOCK"):
                return 1, ""          # the fake box's driver reports no lock state (PLAN gs-clock-under-load)
            if script.startswith("nvidia-smi --query-gpu=memory.used"):
                return 0, "0\n"
            if script.startswith("if [ -e /tmp/paul.hold ]"):
                return 0, "created\n"
            if "paul.hold" in script:
                return 0, ""
            if fail_at and fail_at in script:
                return 1, "boom\nthe check failed"
            if "--gate G3" in script:
                measured = {"gate": "G3", "rule": "r"}
                if g3_hold:
                    # the gate's own result JSON carries the hold's record (PLAN-bench-hold-unloaded)
                    measured["hold_unloaded"] = {"disturbed": True,
                                                 "events": [{"t": 1.0, "action": "unload[watch]", "ok": True}]}
                return 0, "compare lines\n" + P.MEASURED_MARK + "\n" + json.dumps(measured)
            if "curl" in script:
                body = metrics_body if metrics_body is not None else {
                    "engine": {"saguaro_grow_stall_total": stall,
                               "saguaro_step_host_seconds_decode": 0.001,
                               "saguaro_step_host_seconds_prefill": 0.02}}
                # the g3-metrics script prints the arena's facts (ARENA_MARK) before the body
                head = (P.ARENA_MARK + "\n" + json.dumps(arena_facts) + "\n") if arena_facts is not None else ""
                return 0, head + json.dumps(body) + "\n" + P.MEASURED_MARK + "\n" + json.dumps(body)
            return 0, "the check passed"

        return ssh, calls

    def test_a_clean_run_passes_every_check_and_writes_the_results_file(self):
        ssh, _ = self.ssh_factory()
        rc, doc = P.run_host("mangonel", knobs(**FULL), self.out, ssh=ssh)
        self.assertEqual(rc, 0)
        self.assertEqual(doc["verdict"], "PASS")
        self.assertTrue(all(r["verdict"] == "PASS" for r in doc["checks"]))
        path = self.out / "p3-exit-mangonel.json"
        self.assertTrue(path.is_file())
        recorded = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(recorded["verdict"], "PASS")
        g3 = [r for r in recorded["checks"] if r["name"] == "g3"][0]
        self.assertEqual(g3["measured"]["gate"], "G3")     # the gate's own result JSON rides along
        met = [r for r in recorded["checks"] if r["name"] == "g3-metrics"][0]
        self.assertEqual(met["measured"]["saguaro_grow_stall_total"], 0)

    def test_a_fail_stops_only_the_checks_that_depend_on_it(self):
        """PLAN-p3-exit-arena-na: a FAIL in one check must not stop the independent checks after it.  g1's FAIL
        stops nothing but a gs (the graph: gs -> everything, no other edge), so g3, g3-metrics, g4 and
        step-overhead all still RUN and report their own verdicts."""
        ssh, calls = self.ssh_factory(fail_at="--gate G1")
        rc, doc = P.run_host("mangonel", knobs(**FULL), self.out, ssh=ssh)
        self.assertEqual(rc, 1)
        self.assertEqual(doc["verdict"], "FAIL")
        by = {r["name"]: r["verdict"] for r in doc["checks"]}
        self.assertEqual(by["g1"], "FAIL")
        for name in ("g3", "g3-metrics", "g4", "g4-saves", "g4-smoke", "step-overhead"):
            self.assertEqual(by[name], "PASS", f"{name} did not run after an unrelated FAIL")
        self.assertNotIn("NOT-RUN", list(by.values()))
        self.assertTrue(all("--gate G4" in s for _h, s in calls if "--gate G4" in s))

    def test_a_gs_fail_voids_every_number_below_it(self):
        """The one real edge: GS proves the tree is clean and of this build, so every check under it is
        recorded NOT-RUN naming it - their numbers could not be trusted."""
        ssh, calls = self.ssh_factory(fail_at="--gate GS")
        rc, doc = P.run_host("mangonel", knobs(**FULL), self.out, ssh=ssh)
        by = {r["name"]: r["verdict"] for r in doc["checks"]}
        self.assertEqual(by["gs"], "FAIL")
        self.assertTrue(all(v == "NOT-RUN" for k, v in by.items() if k != "gs"), by)
        rest = [r for r in doc["checks"] if r["name"] != "gs"]
        self.assertTrue(all("gs FAILed" in r["detail"] for r in rest))
        # nothing after gs ran at all: no check script was sent but gs's own
        self.assertEqual(len([1 for h, s in calls if "--gate G" in s]), 1)
        self.assertEqual(rc, 1)

    def test_an_arena_off_engine_makes_g3_metrics_not_applicable(self):
        """PLAN-p3-exit-arena-na / D-061: the engine runs without the host K/V arena (1.4.0's default), so it
        emits none of the three step facts - the row is N/A with the plan's reason, the host's verdict still
        PASSes, and the checks after it still run."""
        body = {"engine": {}, "live": {}}          # (an older engine: no kv_host_arena report of its own)
        ssh, _ = self.ssh_factory(metrics_body=body,
                                  arena_facts={"config": "/opt/llm/saguaro-beta/saguaro-q.json",
                                               "env": "", "memory_mode": "shared"})
        rc, doc = P.run_host("mangonel", knobs(**FULL), self.out, ssh=ssh)
        by = {r["name"]: r for r in doc["checks"]}
        self.assertEqual(by["g3-metrics"]["verdict"], "N/A")
        self.assertIn(P.ARENA_NA, by["g3-metrics"]["detail"])
        self.assertIn("D-061", by["g3-metrics"]["detail"])
        self.assertIn(P.ARENA_SWITCH, by["g3-metrics"]["detail"])   # ... and the reason names its signal
        self.assertEqual(by["g3-metrics"]["arena"]["config"], "/opt/llm/saguaro-beta/saguaro-q.json")
        self.assertEqual(rc, 0)
        self.assertEqual(doc["verdict"], "PASS")
        self.assertEqual(by["g4"]["verdict"], "PASS")          # ... and the run went on
        self.assertEqual(by["step-overhead"]["verdict"], "PASS")

    def test_the_engine_s_own_report_of_an_off_arena_is_enough(self):
        """Signal 1: /metrics' engine.kv_host_arena=0 (the serve setup's INFO line) says it on the engine's
        own word - no config read needed (this is also the --metrics-url path's only signal)."""
        body = {"engine": {"kv_host_arena": 0}, "live": {}}
        ssh, _ = self.ssh_factory(metrics_body=body)          # no ARENA_MARK: no config facts at all
        rc, doc = P.run_host("mangonel", knobs(only="g3-metrics"), self.out, ssh=ssh)
        met = doc["checks"][0]
        self.assertEqual(met["verdict"], "N/A")
        self.assertIn(P.ARENA_KEY + "=0", met["detail"])
        self.assertEqual(rc, 0)

    def test_an_arena_off_engine_with_no_signal_at_all_still_fails(self):
        """Signal 4: an older engine reports no kv_host_arena, emits no facts, and the check read no config
        (--metrics-url): nothing says the arena is off, so today's hard rule stands - a missing report is a
        FAIL, never a silent N/A."""
        ssh, _ = self.ssh_factory(metrics_body={"engine": {}, "live": {}})
        a = knobs(only="g3-metrics", metrics_url="http://127.0.0.1:9/metrics")
        rc, doc = P.run_host("mangonel", a, self.out, ssh=ssh)
        met = doc["checks"][0]
        self.assertEqual(met["verdict"], "FAIL")
        self.assertIn("did not report saguaro_grow_stall_total", met["detail"])
        self.assertEqual(rc, 1)

    def test_a_refused_gate_run_keeps_its_refuse_lines_in_the_tail_and_carries_no_measured(self):
        """PLAN gs-clock-under-load: the gate refused (e.g. the clock lock under a production's load) and wrote
        no result JSON - the row's tail keeps the run's own REFUSE lines and no older run's measured JSON
        rides along (the old `ls -t` dump took the newest matching file of ANY run and pushed the refusals
        out of the tail)."""
        def ssh(host, script):
            if "--gate GS" in script:
                return 1, ("REFUSE [clock lock]: the clock-lock state cannot be read on a multi-card NVIDIA "
                           "host (4 cards)\nfix: run the readings by hand and lock the clocks before measuring\n")
            return 0, "the check passed"

        rc, doc = P.run_host("mangonel", knobs(**FULL, only="gs"), self.out, ssh=ssh)
        row = doc["checks"][0]
        self.assertEqual(row["verdict"], "FAIL")
        self.assertIn("REFUSE", row["tail"])
        self.assertNotIn("measured", row)
        self.assertEqual(rc, 1)
        self.assertEqual(doc["verdict"], "FAIL")

    def test_a_refused_timing_check_does_not_start_and_the_run_continues(self):
        ssh, calls = self.ssh_factory()

        def busy_ssh(host, script):
            # the fact read is the status read exactly (a wrapped check script carries the clock RE-lock line
            # too - g3-metrics' wrap now does - which must not answer as the fact)
            if script.startswith("sudo -n llm-gpu-clocks status"):
                return 0, "clocks: unlocked"
            return ssh(host, script)

        rc, doc = P.run_host("mangonel", knobs(**FULL), self.out, ssh=busy_ssh)
        by = {r["name"]: r["verdict"] for r in doc["checks"]}
        self.assertEqual(by["g3"], "REFUSED")
        self.assertNotEqual(rc, 0)
        self.assertEqual(doc["verdict"], "INCOMPLETE")     # refused without a fail: not proven, not failed
        self.assertEqual(by["g4"], "PASS")                 # the non-card checks still ran
        self.assertFalse(any("--gate G3" in s for _h, s in calls))   # the timing check never started

    def test_pauls_hold_rides_around_its_model_checks(self):
        ssh, calls = self.ssh_factory()
        P.run_host("paul", knobs(**FULL), self.out, ssh=ssh)
        holds = [s for h, s in calls if h == "mangonel" and "paul.hold" in s]
        self.assertTrue(any("touch /tmp/paul.hold" in s for s in holds))
        self.assertTrue(any("rm -f /tmp/paul.hold" in s for s in holds))
        # g3-metrics reads the BETA's server on the kit's own port, started by the check when it is not up -
        # a model check's protocol (12-19/20): the checks that load nothing (gs, step-overhead) carry no
        # hold: 7 model checks x touch+rm
        self.assertEqual(len(holds), 14)
        # --metrics-url naming a server elsewhere loads nothing: g3-metrics carries no hold again (6 x touch+rm)
        ssh, calls = self.ssh_factory()
        P.run_host("paul", knobs(**FULL, metrics_url="http://127.0.0.1:9999/metrics"), self.out, ssh=ssh)
        holds = [s for h, s in calls if h == "mangonel" and "paul.hold" in s]
        self.assertEqual(len(holds), 12)

    def test_a_preexisting_paul_hold_is_not_removed(self):
        """PLAN-gate-only-142: Paul's hold is removed only when this run created it."""
        ssh, calls = self.ssh_factory()

        def preexisting(host, script):
            if script.startswith("if [ -e /tmp/paul.hold ]"):
                calls.append((host, script))
                return 0, "preexisting\n"
            return ssh(host, script)

        rc, doc = P.run_host("paul", knobs(**FULL), self.out, ssh=preexisting)
        self.assertEqual(rc, 0)
        holds = [s for h, s in calls if h == "mangonel" and "paul.hold" in s]
        self.assertEqual(len(holds), 7)   # (7 model checks, take only - no rm: not ours)
        self.assertFalse(any("rm -f /tmp/paul.hold" in s for s in holds))

    def test_the_g3_metrics_verdict_is_applied_to_the_body_not_the_exit_code(self):
        ssh, _ = self.ssh_factory(stall=7)
        rc, doc = P.run_host("mangonel", knobs(**FULL), self.out, ssh=ssh)
        met = [r for r in doc["checks"] if r["name"] == "g3-metrics"][0]
        self.assertEqual(met["verdict"], "FAIL")
        self.assertIn("saguaro_grow_stall_total is 7", met["detail"])
        self.assertEqual(doc["verdict"], "FAIL")

    def test_a_g3_run_the_front_reloaded_midway_comes_back_marked_disturbed(self):
        """PLAN-bench-hold-unloaded: the gate's result JSON carries hold_unloaded.disturbed when the
        fronting swap reloaded the model mid-measurement; the results row is marked so the verdict can drop
        or flag it."""
        ssh, _ = self.ssh_factory(g3_hold=True)
        out = self.out / "held"
        out.mkdir()
        rc, doc = P.run_host("mangonel", knobs(**FULL), out, ssh=ssh)
        g3 = [r for r in doc["checks"] if r["name"] == "g3"][0]
        self.assertEqual(g3["verdict"], "PASS")
        self.assertTrue(g3["disturbed"])
        self.assertTrue(g3["measured"]["hold_unloaded"]["disturbed"])
        # a quiet run carries no mark
        ssh2, _ = self.ssh_factory()
        out2 = self.out / "quiet"
        out2.mkdir()
        P.run_host("mangonel", knobs(**FULL), out2, ssh=ssh2)
        checks2 = json.loads((out2 / "p3-exit-mangonel.json").read_text())["checks"]
        g32 = [r for r in checks2 if r["name"] == "g3"][0]
        self.assertNotIn("disturbed", g32)

    def test_mac_mu1_reconcile_is_the_tools_own_and_its_samples_ride_along(self):
        # (the generated scenario is the check; its samples - the points
        # and the movement windows - ride after the marker into the results file, and its exit code the verdict)
        def ssh(host, script):
            if script.startswith("cat " + RG.STATUS_FILE):
                return 0, ""
            if "tools/arena_regrow.py" in script:
                return 0, ("arena-regrow PASS: back\n" + P.MEASURED_MARK + "\n"
                           + json.dumps({"ok": True, "tps_before": 38.0, "tps_last_after": 36.0}) + "\n")
            if "tools/mu1_quiet.py" in script:      # (the mu1-reconcile scenario: the tool's own)
                return 0, ('POINT at-load: ledger 20566 MiB, phys_footprint 20585 MiB, diff -19 MiB '
                           '(bound 256) -> PASS\n'
                           'SAMPLE {"kind": "point", "name": "at-load", "ok": true, "diff_mib": -19.0}\n'
                           + P.MEASURED_MARK + "\n"
                           + json.dumps({"points": [{"kind": "point", "name": "at-load", "ok": True,
                                                     "diff_mib": -19.0}], "moving": []})
                           + "\nmu1-reconcile PASS\n")
            if "curl" in script:
                body = {"engine": {"saguaro_grow_stall_total": 0, "saguaro_step_host_seconds_decode": 0.001,
                                   "saguaro_step_host_seconds_prefill": 0.02}}
                return 0, json.dumps(body) + "\n" + P.MEASURED_MARK + "\n" + json.dumps(body)
            return 0, "the check passed"

        rc, doc = P.run_host("mac", knobs(**FULL), self.out, ssh=ssh)
        self.assertEqual(rc, 0)
        by = {r["name"]: r for r in doc["checks"]}
        self.assertEqual(by["mu1-reconcile"]["verdict"], "PASS")
        self.assertEqual(by["mu1-reconcile"]["measured"]["points"][0]["name"], "at-load")
        self.assertEqual(by["arena-regrow"]["verdict"], "PASS")
        self.assertEqual(by["arena-regrow"]["measured"]["tps_last_after"], 36.0)

    def test_the_default_runner_is_the_release_gate_ssh_run(self):
        """The P3 exit's checks run through release_gate's ssh_run (run_host's default) - the same runner, so
        its here-check (RG.host_is_here, over the host table's aliases: paul <-> paulish) applies to this tool
        too: a P3 exit started ON a box whose hostname differs from the tools' name runs its checks locally
        instead of ssh'ing to a name the box does not resolve (the plan gate-host-alias).  Pinned without any
        ssh: RG.ssh_run is faked with this class's own ssh factory."""
        seen = []
        ssh, _ = self.ssh_factory()

        def fake(host, script):
            seen.append(host)
            return ssh(host, script)

        orig = RG.ssh_run
        RG.ssh_run = fake
        self.addCleanup(setattr, RG, "ssh_run", orig)
        rc, doc = P.run_host("paul", knobs(**FULL), self.out)      # (no ssh= given: the default is taken)
        self.assertEqual(rc, 0)
        self.assertEqual(doc["verdict"], "PASS")
        # every call went to Paul's box - or to mangonel for the agents' hold (PAUL_HOLD), never to any other host
        self.assertTrue(seen)
        self.assertTrue(all(h in ("paul", "mangonel") for h in seen))
        self.assertIn("paul", seen)


@unittest.skipIf(not HAS_BASH, BASH_SKIP)
class MetricsEndpoint(unittest.TestCase):
    """The g3-metrics check against a FAKE metrics endpoint (the plan: "test with a fake metrics endpoint"):
    the generated script runs locally (bash) against a beta install the test builds in scratch/ - a config on
    production's port (8080, to prove the config's port is never read any more: 12-19/20 the check read it
    and measured the production install), a .venv/bin/python that is this test's python, and (for the start
    path) a serve/server.py stand-in that binds the kit's port and serves /health + /metrics.  The check runs
    through run_host with a local bash ssh, so the verdict is applied to the body the fake endpoint serves.
    No card, no real server, nothing written outside scratch/ - and the claim's card log is this test's own
    file (RG.STATUS_FILE, patched for the script's generation, restored after)."""

    BODY = {"engine": {"saguaro_grow_stall_total": 0, "saguaro_step_host_seconds_decode": 0.001,
                       "saguaro_step_host_seconds_prefill": 0.02},
            "live": {}}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=str(scratch_dir()))
        self.root = Path(self.tmp.name)
        self.beta = self.root / "beta"
        (self.beta / ".venv" / "bin").mkdir(parents=True)
        (self.beta / "serve").mkdir()
        py = self.beta / ".venv" / "bin" / "python"
        py.write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')     # the install's python stand-in
        py.chmod(0o755)
        # the config: production's port (8080) - the check must never read it (12-19/20's bug)
        (self.beta / "saguaro-test.json").write_text(
            json.dumps({"port": 8080, "exe": "build-hip/saguaro-qfn", "args": ["--max-context", "8192"]}))
        self.port = self._free_port()
        self._status = RG.STATUS_FILE
        RG.STATUS_FILE = str(self.root / "gpu-status")       # the claim stays inside scratch

    def tearDown(self):
        RG.STATUS_FILE = self._status
        self.tmp.cleanup()

    @staticmethod
    def _free_port():
        import socket
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        return port

    def local_ssh(self, host, script):
        p = subprocess.run(["bash", "-c", script], text=True, capture_output=True,
                           cwd=str(self.root), timeout=300)
        return p.returncode, p.stdout + p.stderr

    def knobs_for(self, **kw):
        return knobs(beta=str(self.beta), config="saguaro-test.json", port=self.port,
                     only="g3-metrics", **kw)

    def serve(self, body=None):
        """The fake beta server already up on the kit's port: /health answers 200, /metrics the body."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        body = body or self.BODY

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/health":
                    out, code = json.dumps({"status": "ok"}).encode(), 200
                elif self.path == "/metrics":
                    out, code = json.dumps(body).encode(), 200
                else:
                    out, code = b"{}", 404
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *args):
                pass

        httpd = ThreadingHTTPServer(("127.0.0.1", self.port), H)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))

    def write_fake_server(self, body=None):
        """The stand-in the check starts: $BETA/serve/server.py, binding --port and serving /health + /metrics
        (the install's own server's shape the check starts it with)."""
        body = json.dumps(body or self.BODY)
        (self.beta / "serve" / "server.py").write_text(
            "import argparse, json\n"
            "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--config')\n"
            "ap.add_argument('--port', type=int, required=True)\n"
            "ap.add_argument('--host', default='127.0.0.1')\n"
            "a = ap.parse_args()\n"
            f"BODY = {body!r}\n"
            "class H(BaseHTTPRequestHandler):\n"
            "    def do_GET(self):\n"
            "        if self.path == '/health':\n"
            "            out, code = json.dumps({'status': 'ok'}).encode(), 200\n"
            "        elif self.path == '/metrics':\n"
            "            out, code = BODY.encode(), 200\n"
            "        else:\n"
            "            out, code = b'{}', 404\n"
            "        self.send_response(code)\n"
            "        self.send_header('Content-Type', 'application/json')\n"
            "        self.send_header('Content-Length', str(len(out)))\n"
            "        self.end_headers()\n"
            "        self.wfile.write(out)\n"
            "    def log_message(self, *args):\n"
            "        pass\n"
            "ThreadingHTTPServer((a.host, a.port), H).serve_forever()\n")

    def cleanup_port(self):
        # best effort: nothing of the check's server may outlive the test
        try:
            out = subprocess.run(["lsof", "-ti", f":{self.port}"], capture_output=True,
                                 text=True, timeout=20).stdout
        except (OSError, subprocess.SubprocessError):
            return
        for pid in out.split():
            subprocess.run(["kill", "-9", pid], capture_output=True)

    def port_answers(self, port=None):
        import urllib.request
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port or self.port}/health", timeout=3):
                return True
        except Exception:
            return False

    def test_the_check_reads_the_betas_metrics_off_its_own_port(self):
        # the endpoint already up on the kit's port: the check USES it (starts nothing), reads /metrics and
        # the verdict applies to the body - the config's port (8080) is never read
        self.serve()
        rc, doc = P.run_host("mac", self.knobs_for(), self.root, ssh=self.local_ssh)
        met = [r for r in doc["checks"] if r["name"] == "g3-metrics"][0]
        self.assertEqual(met["verdict"], "PASS", met.get("detail"))
        self.assertEqual(met["measured"]["saguaro_grow_stall_total"], 0)
        self.assertEqual(rc, 0)
        # the claim's card log is this test's own file, and the trap took the line out again
        self.assertNotIn("CLAIM", Path(RG.STATUS_FILE).read_text(encoding="utf-8"))

    def test_a_counted_stall_off_the_fake_endpoint_fails_the_check(self):
        # a 200 curl is not a pass when the stall counter says otherwise (the plan's hard rule)
        body = json.loads(json.dumps(self.BODY))
        body["engine"]["saguaro_grow_stall_total"] = 7
        self.serve(body)
        rc, doc = P.run_host("mac", self.knobs_for(), self.root, ssh=self.local_ssh)
        met = [r for r in doc["checks"] if r["name"] == "g3-metrics"][0]
        self.assertEqual(met["verdict"], "FAIL")
        self.assertIn("saguaro_grow_stall_total is 7", met["detail"])
        self.assertEqual(doc["verdict"], "FAIL")
        self.assertEqual(rc, 1)

    def test_the_check_starts_the_beta_server_when_it_is_not_up(self):
        # nothing on the kit's port: the script starts the install's serve/server.py on it, reads /metrics
        # and stops what it started - the port answers nothing after the check
        self.write_fake_server()
        self.addCleanup(self.cleanup_port)
        rc, doc = P.run_host("mac", self.knobs_for(), self.root, ssh=self.local_ssh)
        met = [r for r in doc["checks"] if r["name"] == "g3-metrics"][0]
        self.assertEqual(met["verdict"], "PASS", met.get("detail"))
        self.assertEqual(met["measured"]["saguaro_grow_stall_total"], 0)
        self.assertEqual(rc, 0)
        self.assertFalse(self.port_answers(), "the server the check started outlived it")

    def test_an_arena_off_install_reads_not_applicable_end_to_end(self):
        """PLAN-p3-exit-arena-na: the whole check against a fake endpoint that serves what an arena-off
        engine's /metrics carries - no step facts at all - with the install's config carrying neither arm of
        host_arena_on().  The row is N/A with the reason and the exit is 0."""
        self.serve({"engine": {"kv_host_arena": 0, "max_context": 8192}, "live": {}})
        rc, doc = P.run_host("mac", self.knobs_for(), self.root, ssh=self.local_ssh)
        met = [r for r in doc["checks"] if r["name"] == "g3-metrics"][0]
        self.assertEqual(met["verdict"], "N/A", met.get("detail"))
        self.assertIn(P.ARENA_NA, met["detail"])
        self.assertEqual(met["measured"]["engine"]["kv_host_arena"], 0)
        self.assertEqual(rc, 0)

    def test_the_check_reads_the_configs_arms_when_the_engine_says_nothing(self):
        """An older engine reports no kv_host_arena: the check's own probe off the install's config decides -
        here a config that turns the arena on (env SAGUARO_KV_HOST_ARENA=1), so the hard rule stands and the
        missing facts FAIL the check as they do today."""
        cfg = self.beta / "saguaro-test.json"
        cfg.write_text(json.dumps({"port": 8080, "exe": "build-hip/saguaro-qfn",
                                   "env": {P.ARENA_SWITCH: "1"}}), encoding="utf-8")
        self.serve({"engine": {"max_context": 8192}, "live": {}})
        rc, doc = P.run_host("mac", self.knobs_for(), self.root, ssh=self.local_ssh)
        met = [r for r in doc["checks"] if r["name"] == "g3-metrics"][0]
        self.assertEqual(met["verdict"], "FAIL")
        self.assertIn("did not report saguaro_grow_stall_total", met["detail"])
        self.assertEqual(rc, 1)
        cfg.write_text(json.dumps({"port": 8080, "exe": "build-hip/saguaro-qfn"}), encoding="utf-8")
        rc, doc = P.run_host("mac", self.knobs_for(), self.root, ssh=self.local_ssh)
        met = [r for r in doc["checks"] if r["name"] == "g3-metrics"][0]
        self.assertEqual(met["verdict"], "N/A")            # (the same body, the same check, no switch: N/A)
        self.assertIn(P.ARENA_SWITCH, met["detail"])
        self.assertEqual(rc, 0)

    def test_metrics_url_still_points_elsewhere(self):
        # --metrics-url: the check reads that URL and nothing else - no start, no config pick, no card log
        self.serve()
        other = self._free_port()
        a = knobs(beta=str(self.beta), config="saguaro-test.json", port=other, only="g3-metrics",
                  metrics_url=f"http://127.0.0.1:{self.port}/metrics")
        rc, doc = P.run_host("mac", a, self.root, ssh=self.local_ssh)
        met = [r for r in doc["checks"] if r["name"] == "g3-metrics"][0]
        self.assertEqual(met["verdict"], "PASS", met.get("detail"))   # the body came off the named URL
        self.assertEqual(rc, 0)
        self.assertFalse(self.port_answers(other))    # (the kit's own port was never touched)
        self.assertFalse(Path(RG.STATUS_FILE).exists())   # no claim: the --metrics-url path loads nothing


class TableAndCli(unittest.TestCase):
    def test_the_table_over_recorded_results(self):
        docs = [{"ts": "t", "host": "mangonel", "beta": BETA, "config": None,
                 "checks": [{"name": "gs", "verdict": "PASS", "detail": "ok"},
                            {"name": "g3", "verdict": "REFUSED", "detail": "clocks: unlocked"}],
                 "verdict": "INCOMPLETE"}]
        text = P.table_text(docs)
        self.assertIn("mangonel", text)
        self.assertIn("INCOMPLETE", text)
        self.assertIn("REFUSED", text)
        self.assertIn("no P3 exit results recorded yet", P.table_text([]))

    def test_the_cli_refuses_an_unknown_host_and_the_production_install(self):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = P.main(["win"])
        self.assertEqual(rc, 2)
        self.assertIn("unknown host", buf.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = P.main(["mangonel", "--beta", RG.PRODUCTION])
        self.assertEqual(rc, 2)
        self.assertIn("production install", buf.getvalue())

    def test_dry_run_prints_every_check_and_runs_nothing(self):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = P.main(["mortar", "--dry-run", "--beta", BETA])
        self.assertEqual(rc, 0)
        text = buf.getvalue()
        for name in ("gs", "gm", "g1", "g3", "g3-metrics", "g4", "g4-saves", "g4-smoke", "step-overhead"):
            self.assertIn(f"--- {name} ---", text)
        self.assertIn("NOT-RUN: no --g3-baseline", text)   # the missing input is printed, not hidden


if __name__ == "__main__":
    unittest.main(verbosity=2)