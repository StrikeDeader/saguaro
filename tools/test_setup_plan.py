"""tools/test_setup_plan.py - CTX-3's setup half (P3 item 1, PLAT-5): the setup runs the engine's
`--plan --settings-file <config> --json` on the config it has just written and offers the fix.

The engine here is a fake --plan (P3-BREAKDOWN's "test with a fake --plan"): a script that reads the config the
setup wrote and answers the verdict a box with a fixed room for K/V would give - valid at or under it, invalid
past it with CTX-3's three suggestions (the largest G at this context, the largest context at this G, the nearest
pair), all-zero suggestions in "none" mode (the planner says the model cannot run here at any size - the one
refusal), and an invalid verdict with no suggestions key at all in "bare" mode (the planner offered no fix: not
a refusal, keep or go back).

Covered: a valid config is left alone; an invalid one at --yes takes the nearest valid pair; an invalid one the
user keeps is written exactly as it was and carries no force_config (Ken 12-16, UPDATE 1: over-allocation is
never refused, so "keep" writes nothing - and there is no force flag anywhere to write); "go back" asks the two
questions again and the new config is checked; an engine that is not built yet, or that has no --plan, is a
spoken skip that says where the planner runs; a config still naming force_config gets the ordinary offer
(p3-force UPDATE 1, Ken 12-17, D-041: the key is withdrawn - ignored, not honoured); a model that cannot run at
any size is the one refusal; and the QFN setup's own flow runs the check on the config it writes.

    python -m unittest tools.test_setup_plan -v
"""
# @rule CTX-3   (the setup half: the invalid config offered the planner's suggestions, the one refusal named)
# @rule PLAT-5   (refuse only what physically cannot run; otherwise warn, suggest, confirm)
from pathlib import Path
import io
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import saguaro as maya  # noqa: E402
from tools.test_setup_qfn import SetupFlow, args, pc_hip  # noqa: E402

ROOM = 262144          # (the fake box's room for K/V: one conversation of 262144 tokens, or two of 131072)

# the fake engine: `--plan --settings-file <config> --json`, the format p3-plan-at-load's --plan adds.  It reads
# the config's --max-context and "parallel" and answers the verdict a box with ROOM of K/V room would give.
FAKE_PLAN = '''#!/usr/bin/env python3
import json
import os
import sys

argv = sys.argv[1:]
if "--plan" not in argv or "--json" not in argv:
    sys.stderr.write("unknown argument\\n")
    raise SystemExit(2)
cfg = json.loads(open(argv[argv.index("--settings-file") + 1], encoding="utf-8").read())
args = cfg.get("args") or []
ctx = int(args[args.index("--max-context") + 1]) if "--max-context" in args[:-1] else 0
par = cfg.get("parallel") if isinstance(cfg.get("parallel"), int) else 1
par = max(1, par)
room = int(os.environ.get("FAKE_PLAN_ROOM", "262144"))     # (ROOM: the fake box's room for K/V)
if ctx * par <= room:
    print(json.dumps({"valid": True, "guarantee": {"conversations": par, "context": ctx}}))
elif os.environ.get("FAKE_PLAN_MODE") == "none":
    print(json.dumps({"valid": False, "need": 40, "have": 8, "shortfall": 32, "largest": "K/V at full context",
                      "suggestions": {"max_g": 0, "max_context": 0, "pair_g": 0, "pair_context": 0}}))
elif os.environ.get("FAKE_PLAN_MODE") == "bare":
    # an invalid verdict that carries no suggestions at all (another planner's field names, or none): the planner
    # offered no fix - it has NOT said that no size fits
    print(json.dumps({"valid": False, "need": 40, "have": 8, "shortfall": 32, "largest": "K/V at full context"}))
else:
    print(json.dumps({"valid": False, "need": 40, "have": 8, "shortfall": 32, "largest": "K/V at full context",
                      "suggestions": {"max_g": max(1, room // (ctx * par)), "max_context": room // par,
                                      "pair_g": 1, "pair_context": room}}))
'''

NO_PLAN = '''#!/bin/sh
echo "usage: saguaro-qfn --generate <model> [options]" >&2
echo "saguaro-qfn: unknown argument '--settings-file'" >&2
exit 2
'''

# Windows has no shebangs and will not run an extension-less file ("not a valid Win32 application"), so there
# the fake engine is a .cmd: the same argv the plan check passes, reaching the fake through this interpreter.
# The no-plan fake speaks cmd instead of sh - the same words on stderr, the same exit 2 the plan check reads
# from an engine from before --plan.
NO_PLAN_WIN = "@echo off\r\necho \"saguaro-qfn: unknown argument '--plan'\" 1>&2\r\nexit /b 2\r\n"

# (plan-check-143: the other three answers an engine gives.  CRASH_PLAN prints a valid-looking verdict and
#  then kills itself by a signal: a crash is never read as "fits", however JSON-shaped its stdout looks.
#  REFUSAL_PLAN is the host's --plan refusal: exit 1, no JSON (a planner engine that cannot place the
#  config).  Both are POSIX scripts, so their tests skip on Windows.)
CRASH_PLAN = '''#!/bin/sh
echo '{"valid": true}'
kill -SEGV $$
'''
REFUSAL_PLAN = '''#!/bin/sh
exit 1
'''


def fake_engine(folder: Path, name: str = "saguaro-qfn", source: str = FAKE_PLAN) -> Path:
    """An executable fake engine at `folder`/name: the --plan the setup runs.  On Windows the engine is
    `name.cmd` beside the source it runs - the plan check runs the engine by path, as it runs the real
    saguaro-qfn.exe, and only a .cmd is a file Windows will run from a path."""
    folder.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        exe = folder / (name + ".cmd")
        if source is NO_PLAN:
            exe.write_text(NO_PLAN_WIN)
            return exe
        script = folder / (name + ".py")
        script.write_text(source)
        exe.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n')
        return exe
    exe = folder / name
    exe.write_text(source)
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return exe


def written(folder: Path, ctx: int = 1048576, par=None, **extra) -> Path:
    """A config the setup would have written: --max-context ctx, "parallel" par when it is above 1."""
    cfg = {"exe": str(folder / "saguaro-qfn"), "args": ["--pack", "/pack", "--max-context", str(ctx)],
           "model_name": "Qwen3.8-Flash-Next"}
    if par and par > 1:
        cfg["parallel"] = par
    cfg.update(extra)
    p = folder / "saguaro-qfn.json"
    p.write_text(json.dumps(cfg, indent=1))
    return p


# a fake engine that refuses when it does not see exactly the cards WANT names (the variable's value is its answer)
SEEN_PLAN = '''#!/usr/bin/env python3
import json
import os
print(json.dumps({"valid": True, "seen": {k: os.environ.get(k) for k in
                  ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "HIP_VISIBLE_DEVICES", "SAGUARO_X")}}))
'''


class PlanCards(unittest.TestCase):
    """The plan check's engine sees the config's cards, as the server's start gives them: a second card the config does
    not use is not part of the plan (it made the planner refuse a PC that runs the model)."""

    def seen(self, cfg: dict, **env) -> dict:
        t = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, t, True)
        exe = fake_engine(t / "build" / "qfn", source=SEEN_PLAN)
        p = written(t, **cfg)
        clean = {k: v for k, v in os.environ.items() if not k.endswith("_VISIBLE_DEVICES")}
        with patch.dict(os.environ, {**clean, **env}, clear=True):
            verdict, why = maya.plan_verdict(exe, p)
        self.assertEqual(why, "")
        self.assertEqual(maya.config_family(json.loads(p.read_text())), "qfn")
        return verdict["seen"]

    def test_one_nvidia_card_of_several(self):
        got = self.seen({"gpu": [1]})
        self.assertEqual((got["CUDA_VISIBLE_DEVICES"], got["CUDA_DEVICE_ORDER"]), ("1", "PCI_BUS_ID"))
        self.assertEqual(self.seen({"gpu": [0]})["CUDA_VISIBLE_DEVICES"], "0")    # (card 0 is a card)
        self.assertEqual(self.seen({"gpu": 1})["CUDA_VISIBLE_DEVICES"], "1")      # (a plain number, edited by hand)

    def test_the_configs_cards_win_over_the_shells(self):
        self.assertEqual(self.seen({"gpu": [2]}, CUDA_VISIBLE_DEVICES="0,1")["CUDA_VISIBLE_DEVICES"], "2")

    def test_a_layer_split_sees_all_its_cards_in_the_starts_order(self):
        got = self.seen({"gpu": [0, 2, 3], "gpu_order": "as_given", "layer_split": "auto"})
        self.assertEqual(got["CUDA_VISIBLE_DEVICES"], "0,2,3")
        from serve import qfn_engine as QE
        with patch.object(QE, "ordered_gpus", return_value=[3, 0]):               # (the faster card last, #1352)
            self.assertEqual(self.seen({"gpu": [0, 3]})["CUDA_VISIBLE_DEVICES"], "3,0")

    def test_amd_cards_are_hips(self):
        got = self.seen({"backend": "hip", "gpu": [1]})
        self.assertEqual((got["HIP_VISIBLE_DEVICES"], got["CUDA_VISIBLE_DEVICES"]), ("1", None))
        got = self.seen({"backend": "hip", "gpu": [0, 1], "gpu_order": "as_given"})
        self.assertEqual(got["HIP_VISIBLE_DEVICES"], "0,1")

    def test_the_configs_env_is_the_starts_too(self):
        self.assertEqual(self.seen({"gpu": [0], "env": {"SAGUARO_X": "7"}})["SAGUARO_X"], "7")

    def test_cards_that_cannot_be_read_are_no_refusal(self):
        t = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, t, True)
        exe = fake_engine(t / "build" / "qfn", source=SEEN_PLAN)
        verdict, why = maya.plan_verdict(exe, written(t, gpu=["x"]))
        self.assertIsNone(verdict)
        self.assertIn("cards could not be read", why)


class PlanJsonScan(unittest.TestCase):
    """_plan_json reads the verdict out of an engine's answer without slicing it at every brace: a verbose
    engine's answer made the scan quadratic (p3-update-check L2).  The decoder gets the whole answer, however
    many objects stand before the verdict."""

    def test_the_verdict_is_the_first_object_that_names_it(self):
        text = 'INFO one\n{"note": "x", "deep": {"a": 1}}\nmore\n{"valid": true, "shortfall": 3}'
        self.assertEqual(maya._plan_json(text), {"valid": True, "shortfall": 3})
        self.assertEqual(maya._plan_json('{"valid": true}'), {"valid": True})
        self.assertIsNone(maya._plan_json("no verdict here"))

    def test_the_decoder_gets_the_whole_answer_at_every_brace(self):
        text = 'a {"note": "x"} b {"also": {"deep": 1}} c\n{"valid": true}'
        seen = []
        real = json.JSONDecoder.raw_decode

        def spy(self, s, idx=0):
            seen.append(len(s))
            return real(self, s, idx)

        with patch.object(json.JSONDecoder, "raw_decode", spy):
            maya._plan_json(text)
        self.assertTrue(seen, "the scan runs")
        self.assertEqual(set(seen), {len(text)})   # (the whole answer, not a slice per brace)


class PlanVerdictKinds(unittest.TestCase):
    """plan_verdict's four kinds (plan-check-143): a verdict is read only from exit 0/1, a crash is never
    read as "fits", a planner engine's exit 1 with no verdict is a refusal, a non-planner's exit 1 (Inkling)
    is the ordinary no-planner, and an engine that is not there is named as such."""

    def setUp(self):
        self.t = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.t, True)

    @unittest.skipIf(os.name == "nt", "the crash fake is a POSIX shell script")
    def test_a_crash_is_never_a_verdict_even_with_valid_json_on_stdout(self):
        exe = fake_engine(self.t / "build" / "qfn", source=CRASH_PLAN)
        verdict, why = maya.plan_verdict(exe, written(self.t, ctx=65536))
        self.assertIsNone(verdict)
        self.assertTrue(why.startswith("crash:"), why)
        self.assertIn("SIGSEGV", why)

    @unittest.skipIf(os.name == "nt", "the refusal fake is a POSIX shell script")
    def test_a_planner_exit_1_with_no_verdict_is_a_refusal(self):
        exe = fake_engine(self.t / "build" / "qfn", source=REFUSAL_PLAN)
        verdict, why = maya.plan_verdict(exe, written(self.t, ctx=65536))
        self.assertIsNone(verdict)
        self.assertTrue(why.startswith("refusal:"), why)

    @unittest.skipIf(os.name == "nt", "the exit-1 fake is a POSIX shell script")
    def test_a_non_planner_exit_1_is_the_ordinary_no_planner(self):
        # (Inkling's engine exits 1 on an unknown argument, like the others' 2: no planner, goes on.)
        exe = fake_engine(self.t / "build" / "ik2", name="saguaro-ik2", source=REFUSAL_PLAN)
        cfg = self.t / "saguaro-ik2.json"
        cfg.write_text(json.dumps({"exe": str(exe), "args": [], "model_name": "Inkling-2-Mini"}))
        verdict, why = maya.plan_verdict(exe, cfg)
        self.assertIsNone(verdict)
        self.assertEqual(why, "no plan verdict in its answer (exit 1)")

    def test_an_engine_that_is_not_there_is_named_as_missing(self):
        verdict, why = maya.plan_verdict(self.t / "build" / "qfn" / "saguaro-qfn",
                                         written(self.t, ctx=65536))
        self.assertIsNone(verdict)
        self.assertTrue(why.startswith("missing engine:"), why)


class Check(unittest.TestCase):
    """setup_plan_check against the fake engine: what it says, what it writes and what it asks."""

    def setUp(self):
        self.t = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.t, True)

    def run_check(self, exe: Path, cfg: Path, a=None, answers=None, reask=None, rewrites=None):
        """setup_plan_check with the questions answered from `answers` and the rewrites recorded in `rewrites`.
        The rewrite writes the pair into `cfg` itself, as the setup's own writer does.  Returns (the path it
        returned, the output, the rewrites' (par, ctx) pairs, the asks' questions)."""
        a = a or args(yes=False)
        rewrites = [] if rewrites is None else rewrites
        asks = []

        def rewrite(par, ctx):
            rewrites.append((par, ctx))
            cfg.write_text(json.dumps({**json.loads(cfg.read_text()),
                                       "args": ["--max-context", str(ctx)],
                                       **({"parallel": par} if par > 1 else {})}, indent=1))
            return cfg

        def ask(question, choices, default, yes):
            asks.append(question)
            return answers.pop(0) if answers else default

        out = io.StringIO()
        with patch("sys.stdout", new=out), patch.object(maya.S, "UI", None), \
                patch.object(maya, "unattended_start", side_effect=lambda a: "--yes" if a.yes else None), \
                patch.object(maya, "ask", side_effect=ask):
            got = maya.setup_plan_check(a, cfg, exe, maya.QFN_SHOWN,
                                        reask or (lambda ctx, par: None), rewrite)
        return got, out.getvalue(), rewrites, asks

    def engine(self, source: str = FAKE_PLAN) -> Path:
        return fake_engine(self.t / "build" / "qfn", source=source)

    def test_a_valid_config_is_left_alone(self):
        exe, cfg = self.engine(), written(self.t, ctx=65536)
        before = cfg.read_text()
        got, out, rewrites, asks = self.run_check(exe, cfg, a=args(yes=True))
        self.assertEqual(got, cfg)
        self.assertEqual(cfg.read_text(), before)                 # (nothing written: it fits)
        self.assertEqual(rewrites, [])
        self.assertEqual(asks, [])
        self.assertIn("the planner says this config fits this machine", out)

    def test_an_invalid_config_at_yes_takes_the_nearest_pair(self):
        exe, cfg = self.engine(), written(self.t, ctx=1048576)
        got, out, rewrites, asks = self.run_check(exe, cfg, a=args(yes=True))
        self.assertEqual(rewrites, [(1, ROOM)])                   # (the planner's nearest valid pair)
        self.assertEqual(got, cfg)
        self.assertEqual(json.loads(cfg.read_text())["args"][-2:], ["--max-context", str(ROOM)])
        self.assertEqual(asks, [])                                # (--yes: nobody is asked)
        self.assertIn("need 40, have 8, short 32", out)           # (the numbers)
        self.assertIn("largest term: K/V at full context", out)
        self.assertIn(f"largest context at this G: {ROOM}", out)  # (CTX-3's suggestions)
        self.assertIn(f"nearest pair: 1 x {ROOM}", out)
        self.assertIn(f"1 answers at once x {maya.context_label(ROOM)}", out)

    def test_an_invalid_config_kept_is_written_as_it_was_and_forces_nothing(self):
        """Ken 12-16's CHANGE (and p3-force UPDATE 1, Ken 12-17): over-allocation is never refused and there
        is no force flag anywhere any more, so "keep" accepts the user's config exactly - no rewrite, nothing
        added."""
        exe, cfg = self.engine(), written(self.t, ctx=1048576)
        before = cfg.read_text()
        got, out, rewrites, asks = self.run_check(exe, cfg, answers=["2"])
        self.assertEqual(got, cfg)
        self.assertEqual(cfg.read_text(), before)
        self.assertEqual(rewrites, [])
        self.assertEqual(len(asks), 1)
        for i, choice in enumerate(maya.SETUP_PLAN_CHOICES, 1):   # (the three choices, shown before the question)
            self.assertIn(f"  ({i}) {choice}", out)
        self.assertNotIn("force_config", cfg.read_text())
        self.assertIn("kept as it is", out)
        self.assertIn("The load line warns with the numbers", out)
        self.assertIn("/metrics and /health", out)

    def test_go_back_asks_again_and_the_new_config_is_checked(self):
        exe, cfg = self.engine(), written(self.t, ctx=1048576)
        got, out, rewrites, asks = self.run_check(exe, cfg, answers=["3"], reask=lambda ctx, par: (65536, par))
        self.assertEqual(rewrites, [(1, 65536)])                  # (the pair it went back to)
        self.assertEqual(got, cfg)                                # (the rewritten config, checked again: valid)
        self.assertEqual(json.loads(cfg.read_text())["args"][-1], "65536")
        self.assertIn("the planner says this config fits this machine", out)
        self.assertEqual(len(asks), 1)                            # (the one offer: the new config fits)

    def test_go_back_to_the_same_config_keeps_it(self):
        """--context N on the command line: going back cannot change it, so the config is kept - never a loop."""
        exe, cfg = self.engine(), written(self.t, ctx=1048576)
        got, out, rewrites, asks = self.run_check(exe, cfg, answers=["3", "3"], reask=lambda ctx, par: (ctx, par))
        self.assertEqual(got, cfg)
        self.assertEqual(rewrites, [])
        self.assertIn("kept as it is", out)

    def test_no_engine_yet_says_where_the_planner_runs(self):
        """P3 item 2: the fit tools choose the context in step 2, before the build - so the check runs after the
        build step (step 9), and an engine that is not built there is a spoken skip, never a refusal."""
        cfg = written(self.t, ctx=1048576)
        before = cfg.read_text()
        got, out, rewrites, asks = self.run_check(self.t / "build" / "qfn" / "saguaro-qfn", cfg, a=args(yes=True))
        self.assertEqual(got, cfg)
        self.assertEqual(cfg.read_text(), before)
        self.assertEqual(rewrites, [])
        self.assertIn("the engine is not built yet", out)
        self.assertIn("after the build", out)
        self.assertIn("--setup --rebuild", out)

    def test_an_engine_with_no_plan_goes_on_as_before(self):
        """PLAN-model-host-plan-141 item 2: an engine that cannot answer - one from before --plan, printing
        its usage text and "unknown argument" - gets ONE plain line for the user, never its usage text: the
        engine's own words stay out of the setup's output (the exit code is the only trace of it)."""
        exe, cfg = self.engine(source=NO_PLAN), written(self.t, ctx=1048576)
        got, out, rewrites, asks = self.run_check(exe, cfg, a=args(yes=True))
        self.assertEqual(got, cfg)
        self.assertEqual(rewrites, [])
        self.assertIn("cannot answer the plan check", out)
        self.assertIn("goes on as before", out)
        self.assertNotIn("usage", out)
        self.assertNotIn("unknown argument", out)

    @unittest.skipIf(os.name == "nt", "the crash fake is a POSIX shell script")
    def test_a_crashing_engine_fails_the_setup(self):
        # (plan-check-143: a crash on --plan is not "no planner to ask" - the setup stops, it does not go
        #  on as if the config fit.)
        exe, cfg = self.engine(source=CRASH_PLAN), written(self.t, ctx=1048576)
        before = cfg.read_text()
        with self.assertRaises(SystemExit):
            self.run_check(exe, cfg, a=args(yes=True))
        self.assertEqual(cfg.read_text(), before)

    @unittest.skipIf(os.name == "nt", "the refusal fake is a POSIX shell script")
    def test_a_refusing_engine_fails_the_setup(self):
        # (plan-check-143: a planner engine's exit 1 with no verdict is a refusal, not a skip.)
        exe, cfg = self.engine(source=REFUSAL_PLAN), written(self.t, ctx=1048576)
        before = cfg.read_text()
        with self.assertRaises(SystemExit):
            self.run_check(exe, cfg, a=args(yes=True))
        self.assertEqual(cfg.read_text(), before)

    def test_a_config_naming_force_config_gets_the_ordinary_offer(self):
        """p3-force UPDATE 1 (Ken 12-17, D-041): force_config is withdrawn - a config still naming it is
        ignored (the engine's reader warns about it once at load), so the setup sees an ordinary invalid
        config and offers what it offers any: at --yes, the nearest valid pair."""
        exe, cfg = self.engine(), written(self.t, ctx=1048576, settings={"force_config": True})
        got, out, rewrites, asks = self.run_check(exe, cfg, a=args(yes=True))
        self.assertEqual(rewrites, [(1, ROOM)])                   # (the planner's nearest valid pair)
        self.assertEqual(got, cfg)
        self.assertEqual(json.loads(cfg.read_text())["args"][-2:], ["--max-context", str(ROOM)])
        self.assertEqual(asks, [])                                # (--yes: nobody is asked)

    def test_a_model_that_cannot_run_at_any_size_is_refused(self):
        """PLAT-5's one refusal: the planner offers no size at all - the model cannot run here at any context or
        number of answers at once (support-everyone-viable refuses a box that CAN run the model at some size)."""
        exe, cfg = self.engine(), written(self.t, ctx=1048576)
        os.environ["FAKE_PLAN_MODE"] = "none"
        out, rewrites = io.StringIO(), []
        try:
            with patch("sys.stdout", new=out), patch.object(maya.S, "UI", None), \
                    patch.object(maya, "unattended_start", return_value="--yes"):
                with self.assertRaises(SystemExit):
                    maya.setup_plan_check(args(yes=True), cfg, exe, maya.QFN_SHOWN,
                                          lambda ctx, par: None,
                                          lambda par, ctx: rewrites.append((par, ctx)))
        finally:
            os.environ.pop("FAKE_PLAN_MODE", None)
        said = out.getvalue()
        self.assertEqual(rewrites, [])
        self.assertIn("cannot run on this machine at any context", said)
        self.assertIn("need 40, have 8, short 32", said)

    def test_an_invalid_verdict_with_no_suggestions_is_not_a_refusal(self):
        """An invalid verdict carrying no "suggestions" says the planner offered no fix, not that no size fits
        (another planner's field names, or none): support-everyone-viable forbids refusing the box on that - at
        --yes the config is kept, never fail()'d (the explicit zeros of "none" mode are the refusal)."""
        exe, cfg = self.engine(), written(self.t, ctx=1048576)
        before = cfg.read_text()
        os.environ["FAKE_PLAN_MODE"] = "bare"
        try:
            got, out, rewrites, asks = self.run_check(exe, cfg, a=args(yes=True))
        finally:
            os.environ.pop("FAKE_PLAN_MODE", None)
        self.assertEqual(got, cfg)
        self.assertEqual(cfg.read_text(), before)
        self.assertEqual(rewrites, [])
        self.assertEqual(asks, [])                                # (--yes: nobody is asked)
        self.assertIn("offers no sizes of its own", out)
        self.assertIn("kept as it is", out)

    def test_the_no_suggestions_offer_is_keep_or_go_back(self):
        exe, cfg = self.engine(), written(self.t, ctx=1048576)
        os.environ["FAKE_PLAN_MODE"] = "bare"
        try:
            got, out, rewrites, asks = self.run_check(exe, cfg, answers=["1"])
        finally:
            os.environ.pop("FAKE_PLAN_MODE", None)
        self.assertEqual(got, cfg)
        self.assertEqual(rewrites, [])
        self.assertIn(f"  (1) {maya.SETUP_PLAN_CHOICES[1]}", out)  # (keep, renumbered: no pair to write)
        self.assertIn(f"  (2) {maya.SETUP_PLAN_CHOICES[2]}", out)
        self.assertNotIn("  (3) ", out)
        self.assertIn("kept as it is", out)

    def test_the_room_a_config_asks_for_is_read_back(self):
        self.assertEqual(maya.config_context_parallel(self.t / "none.json"), (None, 1))
        self.assertEqual(maya.config_context_parallel(written(self.t, ctx=32768, par=3)), (32768, 3))
        self.assertEqual(maya.config_context_parallel(written(self.t, ctx=32768)), (32768, 1))
        # (a model host's config - PLAN-model-host-plan-141: the host's flags are the config's top-level
        #  keys, not an args list; "parallel" absent is the server's 1, as it is for the QFN configs)
        host = self.t / "host.json"
        host.write_text(json.dumps({"engine": "model-host", "pack": "/pack", "max_context": 32768}))
        self.assertEqual(maya.config_context_parallel(host), (32768, 1))
        host.write_text(json.dumps({"engine": "model-host", "pack": "/pack", "max_context": 32768, "parallel": 3}))
        self.assertEqual(maya.config_context_parallel(host), (32768, 3))

    def test_the_suggestions_are_the_planners_own_three(self):
        verdict = {"suggestions": {"max_g": 2, "max_context": 524288, "pair_g": 2, "pair_context": 131072}}
        self.assertEqual(maya.plan_suggestion_lines(verdict),
                         ["    largest G at this context: 2", "    largest context at this G: 524288",
                          "    nearest pair: 2 x 131072"])
        self.assertEqual(maya.plan_suggestion_lines({}), [])
        self.assertEqual(maya.plan_suggestion_lines({"suggestions": None}), [])

    def test_the_nearest_pair_follows_the_planner(self):
        v = {"suggestions": {"max_g": 2, "max_context": 524288, "pair_g": 2, "pair_context": 131072}}
        self.assertEqual(maya.plan_nearest_pair(v, 1048576, 1), (2, 131072))
        self.assertEqual(maya.plan_nearest_pair({"suggestions": {"max_g": 2, "max_context": 0,
                                                                 "pair_g": 0, "pair_context": 0}}, 65536, 1),
                         (2, 65536))                              # (no pair: the largest G at this context)
        self.assertEqual(maya.plan_nearest_pair({"suggestions": {"max_g": 0, "max_context": 32768,
                                                                 "pair_g": 0, "pair_context": 0}}, 65536, 2),
                         (2, 32768))                              # (nor one: the largest context at this G)
        self.assertFalse(maya.plan_nearest_pair({"suggestions": {"max_g": 0, "max_context": 0,
                                                                  "pair_g": 0, "pair_context": 0}}, 65536, 1))
        # (explicit zeros: the planner says no size fits - PLAT-5's one refusal)
        self.assertIsNone(maya.plan_nearest_pair({"valid": False}, 65536, 1))
        self.assertIsNone(maya.plan_nearest_pair({"valid": False, "suggestions": {}}, 65536, 1))
        self.assertIsNone(maya.plan_nearest_pair({"valid": False, "suggestions": None}, 65536, 1))
        # (no suggestions at all: the planner offered no fix - not a refusal, keep / go back)


class SetupRunsIt(SetupFlow):
    """The QFN setup's own flow: step 9 writes the config and the engine just built answers for it - the same
    step 2's questions could not, for no engine and no config existed there yet (P3 item 2)."""

    def flow_plan(self, t: Path, ctx: int, **kw):
        eng = t / "build" / "qfn"
        fake = fake_engine(eng)                                # (saguaro-qfn, or saguaro-qfn.cmd on Windows)
        models = t / "models"
        files = [t / "gguf" / n for n in maya.qfn_entry("ud-q4_k_xl")["files"]]
        out = io.StringIO()
        with patch.object(maya, "ROOT", t), patch.object(maya, "qfn_exe", return_value=fake), \
                patch.object(maya, "check_pc", return_value=pc_hip()), \
                patch.object(maya, "mem_gb", return_value=(91.7, 80.0)), \
                patch.object(maya, "tools_step", return_value=t / "llama"), \
                patch.object(maya, "build_step", return_value={"lib_dirs": []}), \
                patch.object(maya, "qfn_files_step", return_value=files), \
                patch.object(maya, "qfn_pack_step", return_value=models / "pack"), \
                patch.object(maya, "qfn_vision_step", return_value=None), \
                patch.object(maya, "qfn_mtp_step", return_value=None), \
                patch.object(maya, "write_run_script", return_value=t / "run.sh"), \
                patch("sys.stdout", new=out), patch.object(maya.S, "UI", None):
            p = maya.set_up_qfn(args(qfn_quant="ud-q4_k_xl", models_dir=t / "models", context=ctx, **kw), {})
        return json.loads(p.read_text()), out.getvalue()

    def test_the_setup_checks_the_config_it_just_wrote(self):
        with tempfile.TemporaryDirectory() as t:
            cfg, out = self.flow_plan(Path(t), 65536, yes=True)
        self.assertIn("--max-context", cfg["args"])
        self.assertEqual(cfg["args"][cfg["args"].index("--max-context") + 1], "65536")
        self.assertIn("the planner says this config fits this machine", out)

    def test_at_yes_an_over_allocated_config_is_written_at_the_pairs_size(self):
        """--yes takes the suggestion (P3 item 1): the config the setup wrote asks for 1M, the planner says the
        box backs 262144, and the setup writes that pair - the context and --kv-resident both following it,
        because the rewrite is the setup's own writer and not a patch of one flag."""
        with tempfile.TemporaryDirectory() as t:
            cfg, out = self.flow_plan(Path(t), 1048576, yes=True)
        a = cfg["args"]
        self.assertEqual(a[a.index("--max-context") + 1], str(ROOM))
        self.assertEqual(a[a.index("--kv-resident") + 1], str(min(ROOM, 32768)))
        self.assertEqual(a[a.index("--yarn-orig-ctx") + 1], str(maya.QF.YARN_ORIG_CTX))
        self.assertIn("the planner's nearest valid pair written", out)

    def test_the_rewrite_follows_the_pairs_answers_at_once(self):
        """The pair's G reaches the config: a box asked for --parallel 4 and a 1M context is answered with the
        planner's 1 x 262144 pair, and --yes writes THAT - the config's "parallel" follows the pair, not the
        step-2 answer (write_config_qfn derives the answers at once from a.parallel, so the rewrite sets it)."""
        with tempfile.TemporaryDirectory() as t:
            cfg, out = self.flow_plan(Path(t), 1048576, yes=True, parallel=4)
        a = cfg["args"]
        self.assertEqual(a[a.index("--max-context") + 1], str(ROOM))
        self.assertNotIn("parallel", cfg)                    # (the pair said 1: write_config_qfn writes
                                                             #  "parallel" only above 1)
        self.assertIn(f"1 answers at once x {maya.context_label(ROOM)}", out)


class ServedByTheModelHost(unittest.TestCase):
    """A Qwen config is planned by the engine that will serve it."""

    def test_the_engine_asked(self):
        from serve import qfn_host
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "qfn").mkdir()
            (d / "saguaro-model").write_bytes(b"x" * 100 + qfn_host.CARRIES)
            cfg = {"exe": str(d / "qfn/saguaro-qfn"), "family": "qfn", "gpu": [0], "parallel": 2, "model_name": "Q",
                   "args": ["--pack", "/m/pack", "--native", "/m/q.gguf", "--max-context", "65536",
                            "--kv", "int8", "--expert-profile", "/m/experts.bin"]}   # (as the setup writes it; the host needs both)
            p = d / "c.json"
            with unittest.mock.patch.object(sys, "platform", "linux"), \
                    unittest.mock.patch.dict(os.environ, {qfn_host.SWITCH: ""}):
                exe, out, file = maya.plan_engine(d / "qfn/saguaro-qfn", cfg, p, d)
                self.assertEqual((exe, out["max_context"], out["parallel"]), (d / "saguaro-model", 65536, 2))
                self.assertEqual(json.loads(file.read_text())["pack"], "/m/q.gguf")
                off = {**cfg, "env": {qfn_host.SWITCH: "0"}}
                self.assertEqual(maya.plan_engine(d / "qfn/saguaro-qfn", off, p, d), (d / "qfn/saguaro-qfn", off, p))


if __name__ == "__main__":
    unittest.main()