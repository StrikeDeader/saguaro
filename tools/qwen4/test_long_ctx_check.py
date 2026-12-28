#!/usr/bin/env python3
"""tools/qwen4/test_long_ctx_check.py - the long-ctx step's tool and its per-release saved-conversation
companion, CPU only with fakes (the plan p0-gm-per-engine item 4: "CPU tests with fakes.  Card time is the
manager's"): the engine-general config copy and the engine's own saved-conversation folder (QFN's
--session-dir, DS4's SAGUARO_DS4_SLOT_DIR, GLM's SAGUARO_GLM_SLOT_DIR - moved to the work folder, never the
install's production state), the per-release artifact (prepare_long_session's manifest + sessions/, read and
checked by load_prepared: missing / malformed / another engine's / another context's / another needle's all
refused with the reason), the seed of the artifact's files into the run's folder, the turn-save wait's per-
engine lines (QFN's counted sess_event/turn-save lines, GLM's counted disk saves with the RAM move out,
DS4's uncounted write-aside), the dry runs of both tools on fake QFN/DS4/GLM configs (the engine named in
the output, the impossible-config skip line, the ctx-file item with the artifact and the live grow without
it), and ServerProc's stop on a server that already ended (the ProcessLookupError the prepared-session
refactor surfaced - it must not escape the run's verdict).  No server, no engine, no GPU, no nvidia-smi:
the dry runs send no HTTP and the one live process is a `pass` that exits before it is stopped.  The files
the tests write live under scratch/ (never /tmp), the house way.

The file's second half is the v1.3.10-rc1 gate's two harness bugs (PLAN-gate-longctx-fixes) on a
FAKE SERVER THAT COUNTS TOKENS: the growth loop sizes every filler from the server's own
usage.prompt_tokens (final_filler_tokens) so no request ever exceeds the context, and the needle
turn is sent with thinking off (chat_template_kwargs {"enable_thinking": false}) so its 256-token
budget cannot run out on a thinking model - a finish=length on it still FAILS.  The fake server
counts tokens its own way (the corpus's ~1.33-tokens-per-word rule plus a message's framing),
refuses an over-context request the way the real server does, and records every request, so the
invariant is asserted directly: NO request the harness sends ever exceeds the context - growth
turns, the needle turn, and the restore item's continuation of it - and the conversation still
grows to near the context.
    cd <repo root> && /opt/llm/saguaro/.venv/bin/python -m unittest tools.qwen4.test_long_ctx_check -v
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))
import long_ctx_check as LCC   # noqa: E402
import prepare_long_session as PLS   # noqa: E402
import release_gate as RG   # noqa: E402

SCRATCH = ROOT / "scratch" / "longctx"


def fake_config(d: pathlib.Path, family: str, ctx: int = 262144, name: str | None = None) -> pathlib.Path:
    """A setup-shaped config of the family (the installer record's family; the exe name the fallback reads),
    written under `d` - QFN's carries --session-dir, DS4's and GLM's the slot-folder env key GLM's may lack
    (the caller drops it)."""
    d.mkdir(parents=True, exist_ok=True)
    p = d / (name or f"saguaro-{family}.json")
    if family == "qfn":
        cfg = {"exe": "build/qfn/saguaro-qfn", "port": 8080,
               "args": ["--max-context", str(ctx), "--session-dir", "/opt/llm/saguaro/sessions"],
               "installer": {"family": "qwen"}}
    elif family == "deepseek":
        cfg = {"exe": "build/ds4/saguaro-ds4", "port": 8080,
               "args": ["--pack", "pack", "--max-context", str(ctx)],
               "installer": {"family": "deepseek"},
               "env": {"SAGUARO_DS4_SLOT_DIR": "/opt/llm/saguaro/var/slots"}}
    else:
        cfg = {"exe": "build/glm/saguaro-glm", "port": 8080,
               "args": ["--glm-pack", "pack", "--max-context", str(ctx)],
               "installer": {"family": "glm"}}
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


class TempDir(unittest.TestCase):
    """A scratch/ temp folder per test (the house way: never /tmp)."""

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.d = pathlib.Path(tempfile.mkdtemp(dir=SCRATCH))
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)


class SessionFolder(TempDir):
    """move_session_folder + copied_config (the plan p0-gm-per-engine item 1: the engine's own saved-
    conversation folder, moved - a run never writes the install's production state)."""

    def test_qfn_session_dir_moves(self):
        cfg = {"args": ["--max-context", "1", "--session-dir", "/opt/prod/sessions"]}
        note = LCC.move_session_folder(cfg, "qfn", self.d / "w")
        self.assertIsNone(note)
        self.assertEqual(cfg["args"][-1], str(self.d / "w" / "sessions"))

    def test_qfn_without_session_dir_is_left_to_the_caller(self):
        cfg = {"args": ["--max-context", "1"]}
        self.assertIsNone(LCC.move_session_folder(cfg, "qfn", self.d / "w"))
        self.assertNotIn("--session-dir", cfg["args"])   # (the tool fails the config: the restore item needs it)

    def test_ds4_slot_dir_moves(self):
        cfg = {"args": ["--pack", "p"], "env": {"SAGUARO_DS4_SLOT_DIR": "/opt/prod/slots", "KEEP": "1"}}
        self.assertIsNone(LCC.move_session_folder(cfg, "deepseek", self.d / "w"))
        self.assertEqual(cfg["env"]["SAGUARO_DS4_SLOT_DIR"], str(self.d / "w" / "sessions"))
        self.assertEqual(cfg["env"]["KEEP"], "1")

    def test_glm_slot_dir_set_with_a_note_when_absent(self):
        cfg = {"args": ["--glm-pack", "p"]}
        note = LCC.move_session_folder(cfg, "glm", self.d / "w")
        self.assertIn("SAGUARO_GLM_SLOT_DIR", note)
        self.assertEqual(cfg["env"]["SAGUARO_GLM_SLOT_DIR"], str(self.d / "w" / "sessions"))

    def test_unknown_family_says_so(self):
        cfg = {"args": ["--x"]}
        note = LCC.move_session_folder(cfg, "ik2", self.d / "w")
        self.assertIn("ik2", note)
        self.assertNotIn("env", cfg)

    def test_copied_config_moves_and_pops_without_touching_the_caller(self):
        cfg = {"exe": "build/qfn/saguaro-qfn", "api_key": "secret",
               "args": ["--max-context", "1", "--session-dir", "/opt/prod/sessions"],
               "env": {"SAGUARO_DS4_SLOT_DIR": "/opt/prod/slots"}}
        run, note = LCC.copied_config(cfg, "deepseek", self.d / "w", 8123)
        self.assertIsNone(note)
        self.assertEqual(run["port"], 8123)
        self.assertEqual(run["log"], str(self.d / "w" / "server.log"))
        self.assertNotIn("api_key", run)
        self.assertEqual(run["env"]["SAGUARO_DS4_SLOT_DIR"], str(self.d / "w" / "sessions"))
        self.assertEqual(cfg["env"]["SAGUARO_DS4_SLOT_DIR"], "/opt/prod/slots")   # (the caller's config is untouched)
        self.assertEqual(cfg["args"][3], "/opt/prod/sessions")


class TruncatedLogs(TempDir):
    """Logs.text_since after a restart truncated the log (gate-longctx #2): the class docstring says a file
    smaller than its mark reads from 0; the code used to seek min(off, size), skipping the lines written
    while the file was smaller than the mark - a third behaviour the docstring never named."""

    def test_a_truncated_file_reads_from_zero(self):
        logs = LCC.Logs(self.d)
        (self.d / "server.log").write_text("first engine\nsecond engine\n")
        (self.d / "server.out").write_text("")
        mark = logs.sizes()
        (self.d / "server.log").write_text("fresh\n")               # (truncated across the restart: smaller than the mark)
        self.assertIn("fresh", logs.text_since(mark))               # (reads from 0, as the docstring says)


class RestoreItemMarking(unittest.TestCase):
    """gate-longctx M1/#1: the restore item's evidence check used one restart-wide restart_mark for both
    conversations - grow-200k's restore line satisfied grow-ctx's check when grow-ctx silently re-read its
    prompt from 0.  The mark is now each conversation's own, taken before its needle turn (the ctx-file item
    already marked per turn); #4 adds a short poll for a lagging log write before absence is declared."""

    def test_the_restore_loop_marks_each_conversations_own_window(self):
        src = (HERE / "long_ctx_check.py").read_text(encoding="utf-8")
        self.assertNotIn("restart_mark", src)
        i = src.index("if pending:")
        loop = src[i:src.index("# ---- pair:", i)]
        self.assertIn("mark = logs.sizes()", loop)                    # (the per-conversation mark)
        self.assertLess(loop.index("mark = logs.sizes()"), loop.index("needle_turn_with_live_retry("))   # (before the turn it evidences)
        self.assertIn("RESTORE_EVIDENCE_TIMEOUT", loop)               # (#4: the poll before declaring absence)


class PreparedSession(TempDir):
    """The per-release saved conversation (the plan p0-gm-per-engine item 2): the artifact prepare_long_session
    writes, read and checked by load_prepared - a wrong or stale artifact fails with the reason, never
    silently grows past."""

    def manifest(self, **over):
        m = PLS.build_manifest({"exe": "build/qfn/saguaro-qfn"}, "qfn", "saguaro-qwen4.json", 1048576,
                               [{"role": "system", "content": "s"},
                                {"role": "user", "content": f"The project's reference number is {LCC.NEEDLE}."}],
                               1049000, 11, "sess_event=turn_saved sess_tokens=1049000")
        m.update(over)
        return m

    def write(self, m, sessions=("conv-1.bin",), name="art"):
        src = self.d / "work" / "sessions"
        src.mkdir(parents=True, exist_ok=True)
        for fn in sessions:
            (src / fn).write_bytes(b"x" * 8)
        out = self.d / name
        n = PLS.write_artifact(out, m, src)
        return out, n

    def test_round_trip(self):
        out, n = self.write(self.manifest())
        self.assertEqual(n, 1)
        self.assertTrue((out / "session.json").is_file())
        self.assertTrue((out / "sessions" / "conv-1.bin").is_file())
        m, err = LCC.load_prepared(out, "qfn", 1048576)
        self.assertIsNone(err)
        self.assertEqual(m["target"], 1048576)
        self.assertEqual(m["needle"], LCC.NEEDLE)
        self.assertEqual(len(m["hist"]), 2)

    def test_a_re_prepare_replaces_stale_session_files(self):
        out, _ = self.write(self.manifest())
        (out / "sessions" / "stale.bin").write_bytes(b"old")
        PLS.write_artifact(out, self.manifest(expected_tokens=1), self.d / "work")
        self.assertFalse((out / "sessions" / "stale.bin").exists())

    def test_refusals(self):
        out, _ = self.write(self.manifest())
        cases = [
            (self.d / "missing", "qfn", 1048576, "no session.json"),
            (out, "deepseek", 1048576, "made for the 'qfn' engine"),
            (out, "qfn", 262144, "grown to 1048576 tokens"),
        ]
        for path, fam, ctx, want in cases:
            m, err = LCC.load_prepared(path, fam, ctx)
            self.assertIsNone(m)
            self.assertIn(want, err)
        for i, over in enumerate(({"needle": "OTHER"}, {"version": 2}, {"format": "other"},
                                  {"hist": []}, {"target": -1})):
            out2, _ = self.write(self.manifest(**over), name=f"art{i}")
            m, err = LCC.load_prepared(out2, "qfn", 1048576)
            self.assertIsNone(m, over)
            self.assertTrue(err)
        # (a config with no --max-context: the target check is the config's, not the artifact's)
        m, err = LCC.load_prepared(out, "qfn", None)
        self.assertIsNone(err)
        self.assertEqual(m["target"], 1048576)

    def test_malformed_manifest(self):
        out = self.d / "bad"
        out.mkdir()
        (out / "session.json").write_text("{not json", encoding="utf-8")
        m, err = LCC.load_prepared(out, "qfn", 1048576)
        self.assertIsNone(m)
        self.assertIn("cannot be read", err)

    def test_seed_sessions_copies_the_files(self):
        out, _ = self.write(self.manifest(), sessions=("a.bin", "b.bin"))
        work = self.d / "run"
        n = LCC.seed_sessions(out, work)
        self.assertEqual(n, 2)
        self.assertTrue((work / "sessions" / "a.bin").is_file())
        self.assertEqual(LCC.seed_sessions(self.d / "no-such", self.d / "run2"), 0)


class WaitSavedEngines(TempDir):
    """The turn-save wait reads each engine's own save lines (the plan p0-gm-per-engine item 1): QFN's
    counted lines (pinned in test_release_gate), GLM's counted disk saves - the RAM move is not a disk save -
    and DS4's uncounted write-aside (any write inside the conversation's own window counts)."""

    class FakeLogs:
        def __init__(self, text):
            self.text = text

        def text_since(self, mark):
            return self.text

    def wait(self, text, expected=1049000):
        # (the fixed log's poll is the test's own: the 2.0 s live cadence would make every "never comes"
        #  case below cost a full 2 s - PLAN-tools-suite-fast.md's shorter-poll, the match rule unchanged)
        return LCC.wait_saved(self.FakeLogs(text), (0, 0), expected, 0.05, poll=0.01)

    def test_qfn_lines(self):
        self.assertIsNotNone(self.wait("INFO sess_event=turn_saved sess_tokens=1049000"))
        self.assertIsNone(self.wait("INFO sess_event=turn_saved sess_tokens=100000"))   # (an earlier turn's)

    def test_glm_disk_save_counts_ram_move_out(self):
        self.assertIsNotNone(self.wait("glm slots: fast save 1049000 positions, 12.00 GB - parts copied at "
                                       "once in 900 ms (cuda)"))
        self.assertIsNotNone(self.wait("glm slots: save 1049000 positions - sync 10 ms, copy 20 ms, write 30 ms"))
        self.assertIsNone(self.wait("glm slots: fast save 1049000 positions to RAM, 12.00 GB - parts copied "
                                    "at once in 10 ms"))
        self.assertIsNone(self.wait("glm slots: fast save 100000 positions, 1.00 GB - parts copied at once"))

    def test_ds4_write_aside_needs_no_count(self):
        self.assertIsNotNone(self.wait("saguaro ds4 slots: wrote a conversation to /x/slots/conv-1 "
                                       "(12.3 s)"))
        self.assertIsNone(self.wait("saguaro ds4 slots: the conversation is not written - under 8 GB free"))


class DryRuns(TempDir):
    """Both tools' dry runs on fake QFN/DS4/GLM configs (the plan p0-gm-per-engine items 1-2): the engine
    named in the output, the impossible-config skip line, the ctx-file item with the artifact and the live
    grow without it - and no HTTP, no server."""

    def run_tool(self, script, *args, timeout=120):
        return subprocess.run([sys.executable, str(HERE / script), *args], capture_output=True, text=True,
                              cwd=str(ROOT), timeout=timeout)

    def test_the_check_tool_names_each_engine(self):
        for family in ("qfn", "deepseek", "glm"):
            with self.subTest(family=family):
                cfg = fake_config(self.d / family, family)
                r = self.run_tool("long_ctx_check.py", "--config", str(cfg), "--work", str(self.d / f"w-{family}"),
                                  "--dry-run")
                self.assertEqual(r.returncode, 0, r.stderr[-400:])
                self.assertIn("engine:", r.stdout)
                self.assertIn(RG.longctx_engine_label(family), r.stdout)
                self.assertIn("SKIP impossible-config", r.stdout)
                self.assertIn("grow-ctx (the configured --max-context)", r.stdout)   # (no artifact: grown live)

    def test_the_check_tool_with_a_prepared_session_plans_the_ctx_file_item(self):
        cfg = fake_config(self.d / "q", "qfn")
        m = PLS.build_manifest({"exe": "build/qfn/saguaro-qfn"}, "qfn", "saguaro-qwen4.json", 262144,
                               [{"role": "user", "content": "The project's reference number."}], 263000, 11, "sess_event=turn_saved")
        src = self.d / "src-sessions"
        src.mkdir()
        (src / "conv-1.bin").write_bytes(b"x")
        art = self.d / "art"
        PLS.write_artifact(art, m, src)
        work = self.d / "w"
        r = self.run_tool("long_ctx_check.py", "--config", str(cfg), "--work", str(work),
                          "--prepared-session", str(art), "--dry-run")
        self.assertEqual(r.returncode, 0, r.stderr[-400:])
        self.assertIn("ctx-file (the prepared 262144-token conversation restored from the saved file)", r.stdout)
        self.assertIn("not grown live", r.stdout)
        self.assertIn("1 session file(s) seeded into", r.stdout)   # (seeded before the plan is printed)
        self.assertFalse((work / "sessions").exists())                # (and removed at the end: gate_work.run_main)
        self.assertTrue((work / "longctx.json").is_file() or work.is_dir())   # (the small files stay)

    def test_a_bad_artifact_fails_before_any_server(self):
        cfg = fake_config(self.d / "q2", "qfn")
        work = self.d / "w2"
        r = self.run_tool("long_ctx_check.py", "--config", str(cfg), "--work", str(work),
                          "--prepared-session", str(self.d / "no-such-art"))
        self.assertEqual(r.returncode, 1)
        self.assertIn("FAIL prepared-session", r.stdout)
        self.assertFalse((work / "server.out").exists())   # (the server never started)

    def test_a_malformed_config_fails_cleanly_not_as_a_traceback(self):
        # (gate-longctx #5: the config read / args index / session-dir move ran before the run's try, so a
        # malformed config exited with a traceback - the exit code was right, the message was not)
        bad = self.d / "bad.json"
        bad.write_text("{ not json")
        r = self.run_tool("long_ctx_check.py", "--config", str(bad), "--work", str(self.d / "w-bad"))
        self.assertEqual(r.returncode, 1)
        self.assertIn("FAIL config/setup", r.stdout)
        self.assertNotIn("Traceback", r.stdout + r.stderr)

    def test_a_config_with_no_args_fails_cleanly(self):
        # (gate-longctx #5: the args index (read_max_context(cfg["args"])) keyed a config without "args" -
        # a KeyError traceback; it is a clean FAIL line now)
        noargs = self.d / "noargs.json"
        noargs.write_text(json.dumps({"exe": "build/ds4/saguaro-ds4", "port": 8080,
                                      "installer": {"family": "deepseek"}}))
        r = self.run_tool("long_ctx_check.py", "--config", str(noargs), "--work", str(self.d / "w-noargs"))
        self.assertEqual(r.returncode, 1)
        self.assertIn("FAIL config/setup", r.stdout)
        self.assertNotIn("Traceback", r.stdout + r.stderr)

    def test_the_prepare_tool_dry_run(self):
        for family in ("qfn", "deepseek", "glm"):
            with self.subTest(family=family):
                cfg = fake_config(self.d / f"p-{family}", family)
                out = self.d / f"art-{family}"
                r = self.run_tool("prepare_long_session.py", "--config", str(cfg), "--work",
                                  str(self.d / f"pw-{family}"), "--out", str(out), "--dry-run")
                self.assertEqual(r.returncode, 0, r.stderr[-400:])
                self.assertIn("engine:", r.stdout)
                self.assertIn("target: 262144 tokens", r.stdout)
                self.assertIn(str(out / "session.json"), r.stdout)
                self.assertFalse(out.exists())   # (the dry run writes no artifact)

    def test_the_prepare_tool_needs_a_target(self):
        cfg = fake_config(self.d / "p-x", "qfn")
        cfg = json.loads(cfg.read_text(encoding="utf-8"))
        cfg["args"] = [a for a in cfg["args"] if a != "--max-context" and a != "262144"]
        p = self.d / "no-ctx.json"
        p.write_text(json.dumps(cfg), encoding="utf-8")
        r = self.run_tool("prepare_long_session.py", "--config", str(p), "--work", str(self.d / "pw-x"),
                          "--out", str(self.d / "art-x"))
        self.assertEqual(r.returncode, 1)
        self.assertIn("FAIL config: the config carries no --max-context", r.stdout)


class ServerProcStop(unittest.TestCase):
    """ServerProc.stop on a server that already ended (the ProcessLookupError the prepared-session refactor
    surfaced: killpg on a gone process must not escape the run's verdict).  CPU only: the one live process is
    a `pass` that exits on its own."""

    def test_stop_after_exit_is_quiet(self):
        import subprocess as sp
        p = sp.Popen([sys.executable, "-c", "pass"], stdout=sp.DEVNULL, stderr=sp.DEVNULL,
                     start_new_session=True)
        p.wait(timeout=30)
        srv = LCC.ServerProc(pathlib.Path("."), [sys.executable], 1, 5, _DevNull())
        srv.p = p
        srv.stop()   # (no ProcessLookupError escapes: the process is gone, its exit is the run's verdict)

    def test_stop_without_a_process_is_a_no_op(self):
        LCC.ServerProc(pathlib.Path("."), [sys.executable], 1, 5, None).stop()

    def test_stop_works_where_killpg_does_not_exist(self):
        # (Windows has no os.killpg: stop() must not die on the attribute there - it ends the server
        #  itself.  Simulated here by taking killpg away on any platform: a gone process stays quiet,
        #  a live one is ended.)
        import os
        import subprocess as sp
        killpg = os.killpg
        del os.killpg
        try:
            p = sp.Popen([sys.executable, "-c", "pass"], stdout=sp.DEVNULL, stderr=sp.DEVNULL)
            p.wait(timeout=30)
            srv = LCC.ServerProc(pathlib.Path("."), [sys.executable], 1, 5, _DevNull())
            srv.p = p
            srv.stop()   # (no AttributeError escapes: the process is gone)
            live = sp.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            srv2 = LCC.ServerProc(pathlib.Path("."), [sys.executable], 1, 5, _DevNull())
            srv2.p = live
            srv2.stop()
            self.assertIsNotNone(live.poll())          # (the live server was ended by the stop)
        finally:
            os.killpg = killpg


class _DevNull:
    name = "<devnull>"


class EngineLabel(unittest.TestCase):
    def test_the_labels(self):
        self.assertEqual(RG.longctx_engine_label("qfn"), "QFN/Qwen4")
        self.assertEqual(RG.longctx_engine_label("deepseek"), "DS4")
        self.assertEqual(RG.longctx_engine_label("glm"), "GLM")
        self.assertEqual(RG.longctx_engine_label("hy4"), "hy4")   # (an unnamed family carries its own name)




CTX = 8192            # the fake server's context for the growth tests (a 1M host's shape, small enough to run)
# A full turn's filler, shrunk from the default 8192.  2048 (not 1024) on purpose: with CTX=8192 and a
# 1024 filler the OLD stop logic happens to stay under the context, so a test at that size would pass
# even with the bug present.  At 2048 the old logic (append a FULL filler whenever the post-answer prompt
# is under the goal minus 816) sends a request over the context - prompt 8550 + 48 > 8192 at turn 5, per
# scratch/find_old_overshoot.py - so these tests are a real regression guard for the v1.3.10-rc1 overshoot.
TURN_TOKENS = 2048
# Logs only ever stats its two files (grow_and_check reads sizes() for the mark); a path that does not
# exist reads as (0, 0) and nothing is written.
LOGS = LCC.Logs(pathlib.Path("scratch/longctx-check-no-logs-here"))


def count_tokens(text: str) -> int:
    """The fake server's own count: the corpus's ~1.33-tokens-per-word rule (ckpt_reuse_bench.filler's)
    plus a message's framing - deliberately the harness's estimate's rival, not its own estimate."""
    return max(1, len((text or "").split()) * 4 // 3) + 8


def args_for(**over) -> argparse.Namespace:
    a = argparse.Namespace(grow_tokens=48, needle_tokens=256, turn_tokens=TURN_TOKENS, seed=11, timeout=60.0)
    for k, v in over.items():
        setattr(a, k, v)
    return a


class FakeServer:
    """A localhost /v1/chat/completions that counts tokens, refuses an over-context request the way the real
    server does, and records every request it got: (body, prompt_tokens, max_tokens).

    needle_mode: "recall" (the default - the needle question is answered with the planted fact, finish=stop),
    "length" (the needle turn's answer runs to its budget: finish=length, completion_tokens == max_tokens -
    the shape the v1.3.10-rc1 gate hit on a thinking model), "short_length" (finish=length with the tokens
    below the budget - the 1.3.4 bug's shape, a refusal in disguise), "miss" (finish=stop, no needle and no
    refusal words - lost context), "wrong" (finish=stop, a different reference number - the needle is
    gone, not refused), "refusal" (finish=stop, a refusal), "miss_once" (first needle miss,
    then recall - the live retry recovers), "miss_then_end" (first needle miss, then the server shuts
    down - the live retry gets no answer at all).
    grow_finish: a growth turn's finish_reason ("stop" the default; "length" with the answer's budget used
    up and empty content - a thinking model whose thinking eats the 48-token cap, the gate hosts' shape:
    the usage says grow_tokens, the history grows by the empty turn's framing only)."""

    def __init__(self, ctx: int = CTX, needle_mode: str = "recall", grow_finish: str = "stop"):
        self.needle_count = 0
        self.ctx = ctx
        self.needle_mode = needle_mode
        self.grow_finish = grow_finish
        self.requests: list = []
        self.rejections: list = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    self.send_error(404)
                    return
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                msgs = body.get("messages") or []
                prompt = sum(count_tokens((m.get("content") or "") if isinstance(m.get("content"), str) else "")
                             for m in msgs)
                max_tokens = body.get("max_tokens") or 0
                outer.requests.append((body, prompt, max_tokens))
                if prompt + max_tokens > outer.ctx:
                    outer.rejections.append((prompt, max_tokens))
                    err = {"error": {"type": "invalid_request_error",
                                     "message": (f"maximum context length is {outer.ctx} tokens; prompt "
                                                 f"({prompt} tokens) + max tokens ({max_tokens}) exceeds the "
                                                 f"context; requests are never truncated")}}
                    raw = json.dumps(err).encode()
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                needle_asked = bool(msgs) and msgs[-1].get("content") == LCC.NEEDLE_QUESTION
                if needle_asked:
                    outer.needle_count += 1
                if needle_asked and outer.needle_mode == "length":
                    # (the v1.3.10-rc1 gate's shape: the budget ran out - finish=length, the tokens at the budget)
                    answer, finish, ct = "The project's reference number is", "length", max_tokens
                elif needle_asked and outer.needle_mode == "short_length":
                    # (the 1.3.4 bug's shape: finish=length with the tokens below the budget)
                    answer, finish, ct = "The project's reference number is", "length", max(1, max_tokens // 2)
                elif needle_asked and outer.needle_mode in ("miss", "miss_then_end"):
                    answer, finish, ct = "I do not know.", "stop", None
                elif needle_asked and outer.needle_mode == "wrong":
                    answer, finish, ct = "The project's reference number is ZULU-7-9999.", "stop", None
                elif needle_asked and outer.needle_mode == "refusal":
                    answer, finish, ct = "Sorry, I can't share that.", "stop", None
                elif needle_asked and outer.needle_mode == "miss_once" and outer.needle_count == 1:
                    answer, finish, ct = "I do not know.", "stop", None
                elif needle_asked:
                    answer, finish, ct = f"The project's reference number is {LCC.NEEDLE}.", "stop", None
                elif outer.grow_finish == "length":
                    answer, finish, ct = "", "length", max_tokens
                else:
                    answer, finish, ct = "DONE", "stop", None
                if ct is None:
                    ct = count_tokens(answer)
                resp = {"id": "chatcmpl-fake", "object": "chat.completion", "model": "qwen4-fake",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": answer},
                                     "finish_reason": finish}],
                        "usage": {"prompt_tokens": prompt, "completion_tokens": ct}}
                raw = json.dumps(resp).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                if needle_asked and outer.needle_mode == "miss_then_end" and outer.needle_count == 1:
                    threading.Thread(target=outer.stop, daemon=True).start()

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        if getattr(self, "_stopped", False):
            return
        self._stopped = True
        self.httpd.shutdown()
        self.httpd.server_close()

    def needle_requests(self) -> list:
        """The recorded needle-turn requests: the ones whose last message is the needle question."""
        return [(b, p, m) for (b, p, m) in self.requests
                if (b.get("messages") or [{}])[-1].get("content") == LCC.NEEDLE_QUESTION]


class TestGrowCtxSizing(unittest.TestCase):
    """Bug 1 (PLAN-gate-longctx-fixes): the final turn sized from usage.prompt_tokens, never above the
    context - growth turns, the needle turn, and the restore item's continuation alike."""

    def test_growth_never_exceeds_the_context(self):
        srv = FakeServer()
        self.addCleanup(srv.stop)
        a = args_for()
        ok, hist, why, expected, _mark = LCC.grow_and_check(srv.port, "qwen4-fake", 1, CTX, a, LOGS)
        self.assertTrue(ok, why)
        self.assertEqual(srv.rejections, [], f"the server refused {len(srv.rejections)} request(s)")
        for _body, prompt, max_tokens in srv.requests:
            self.assertLessEqual(prompt + max_tokens, CTX,
                                 f"a request went over the context: prompt {prompt} + max_tokens {max_tokens}")
        # the conversation still GREW to near the context: the fix must not stop growth early.  The sizing
        # reserves the answer budgets + FINAL_MARGIN under the goal, so the needle's request footprint lands
        # just under that; allow one more filler of slack and assert it is still most of the way up.
        needles = srv.needle_requests()
        self.assertEqual(len(needles), 1)
        reserve = LCC.FINAL_MARGIN + a.grow_tokens + 2 * (a.needle_tokens + LCC.NEEDLE_QUESTION_TOKENS)
        self.assertGreaterEqual(needles[0][1] + needles[0][2], CTX - reserve - TURN_TOKENS,
                                f"the needle turn's prompt ({needles[0][1]}) stopped far below the context")

    def test_restore_continuation_never_exceeds_the_context(self):
        """The restore item continues each saved conversation with needle_turn over the history that now
        ends with the needle question and its answer - that request must fit the context too."""
        srv = FakeServer()
        self.addCleanup(srv.stop)
        a = args_for()
        ok, hist, why, _expected, _mark = LCC.grow_and_check(srv.port, "qwen4-fake", 1, CTX, a, LOGS)
        self.assertTrue(ok, why)
        n_before = len(srv.requests)
        nwhy, _text, nerr, _pt, _ct = LCC.needle_turn(srv.port, "qwen4-fake", hist, a)
        self.assertIsNone(nerr)
        self.assertIsNone(nwhy)
        self.assertEqual(len(srv.requests), n_before + 1)
        self.assertEqual(srv.rejections, [], f"the restore continuation was refused: {srv.rejections}")
        for _body, prompt, max_tokens in srv.requests:
            self.assertLessEqual(prompt + max_tokens, CTX)

    def test_a_thinking_model_eating_the_growth_budget_never_exceeds(self):
        """The gate hosts' shape: a growth turn's thinking eats its 48-token cap (finish=length, the usage
        says grow_tokens, the content stays empty) - the sizing reads the usage, so it still never exceeds."""
        srv = FakeServer(grow_finish="length")
        self.addCleanup(srv.stop)
        a = args_for()
        ok, hist, why, _expected, _mark = LCC.grow_and_check(srv.port, "qwen4-fake", 1, CTX, a, LOGS)
        self.assertTrue(ok, why)
        self.assertEqual(srv.rejections, [], f"the server refused {len(srv.rejections)} request(s)")
        for _body, prompt, max_tokens in srv.requests:
            self.assertLessEqual(prompt + max_tokens, CTX)

    def test_no_room_for_a_final_filler_still_never_exceeds(self):
        """A goal too small for even one sized final filler: the loop grows no more (the needle turn runs
        on the history it has) - the requests stay under the context and the needle is still recalled."""
        srv = FakeServer(ctx=1024)
        self.addCleanup(srv.stop)
        a = args_for()
        ok, _hist, why, _expected, _mark = LCC.grow_and_check(srv.port, "qwen4-fake", 1, 1024, a, LOGS)
        self.assertTrue(ok, why)
        self.assertEqual(srv.rejections, [])
        for _body, prompt, max_tokens in srv.requests:
            self.assertLessEqual(prompt + max_tokens, 1024)

    def test_final_filler_tokens_is_the_room_left_after_the_answer_budgets(self):
        a = args_for()
        # goal - prompt_n - used - grow_tokens - 2 * (needle_tokens + question) - FINAL_MARGIN
        self.assertEqual(LCC.final_filler_tokens(10000, 5000, 48, a),
                         10000 - 5000 - 48 - 48 - 2 * (256 + LCC.NEEDLE_QUESTION_TOKENS) - LCC.FINAL_MARGIN)
        self.assertLess(LCC.final_filler_tokens(1000, 900, 10, a), 0)   # (no room: the loop grows no more)


class TestNeedleThinkingOff(unittest.TestCase):
    """Bug 2 (PLAN-gate-longctx-fixes): the needle turn's 256-token budget ran out on a thinking model
    (finish=length - the rc1 gate's mortar pair, Paul pair, the Mac's grow-200k).  The needle turn is sent
    with thinking OFF (chat_template_kwargs {"enable_thinking": false}); a finish=length on it still FAILS."""

    MIN_HIST = [{"role": "system", "content": LCC.SYSTEM_PROMPT},
                {"role": "user", "content": LCC.PLANT}]

    def test_the_needle_turn_sends_thinking_off(self):
        srv = FakeServer()
        self.addCleanup(srv.stop)
        a = args_for()
        ok, _hist, why, _expected, _mark = LCC.grow_and_check(srv.port, "qwen4-fake", 1, CTX, a, LOGS)
        self.assertTrue(ok, why)
        needles = srv.needle_requests()
        self.assertEqual(len(needles), 1)
        body = needles[0][0]
        self.assertEqual(body.get("chat_template_kwargs"), {"enable_thinking": False},
                         "the needle turn must ask for thinking off")
        # the growth turns too: Qwen4's prompt opens with the thinking level, so one turn asked another way shares no
        # prefix with the rest and the whole conversation is read again (the Mac's 200K, 12-22: 394 s, reused 0)
        grows = [b for b, _p, _m in srv.requests
                 if (b.get("messages") or [{}])[-1].get("content") != LCC.NEEDLE_QUESTION]
        self.assertTrue(grows, "the test should have run growth turns")
        self.assertTrue(all(b.get("chat_template_kwargs") == {"enable_thinking": False} for b in grows),
                        "every turn is asked the same way")

    def test_the_field_the_needle_turn_sends_is_the_one_the_server_reads(self):
        """Pin the harness<->server contract on the ACTUAL recorded request: serve/frontend.py's
        openai_to_messages (the /v1/chat/completions path) must turn the needle turn's
        chat_template_kwargs {"enable_thinking": false} into the template kwarg {"enable_thinking": False}
        the Qwen4 template renders as a closed think block (serve/test_qwen4_frontend.py)."""
        from serve.frontend import openai_to_messages
        srv = FakeServer()
        self.addCleanup(srv.stop)
        a = args_for()
        LCC.grow_and_check(srv.port, "qwen4-fake", 1, CTX, a, LOGS)
        body = srv.needle_requests()[0][0]
        _msgs, _tools, kw = openai_to_messages(body)
        self.assertEqual(kw, {"enable_thinking": False})

    def test_a_finish_length_on_the_needle_turn_still_fails(self):
        """The plan's hard requirement: thinking off or not, a finish=length on the needle turn FAILS.
        Two shapes - the budget ran out (the rc1 one: finish=length, the tokens at the budget) and the
        1.3.4 refusal-in-disguise (finish=length below the budget)."""
        a = args_for()
        for mode, want in (("length", "truncated"), ("short_length", "refusal in disguise")):
            with self.subTest(needle_mode=mode):
                srv = FakeServer(needle_mode=mode)
                self.addCleanup(srv.stop)
                nwhy, _text, nerr, _pt, _ct = LCC.needle_turn(srv.port, "qwen4-fake", self.MIN_HIST, a)
                self.assertIsNone(nerr)
                self.assertIsNotNone(nwhy, f"finish=length ({mode}) on the needle turn must FAIL")
                self.assertIn(want, nwhy)

    def test_the_needle_turn_still_recalls_with_thinking_off(self):
        """Thinking off must not cost the recall: the planted fact is still answered (finish=stop)."""
        srv = FakeServer()   # the default "recall" mode answers the needle question with the fact
        self.addCleanup(srv.stop)
        a = args_for()
        nwhy, text, nerr, _pt, _ct = LCC.needle_turn(srv.port, "qwen4-fake", self.MIN_HIST, a)
        self.assertIsNone(nerr)
        self.assertIsNone(nwhy)
        self.assertIn(LCC.NEEDLE, text)


class TestNeedleMissDiagnosis(TempDir):
    """A missed needle: plain-fact plant, the first answer and history printed and saved, one live retry,
    and the FAIL line naming refusal vs lost context - a miss stays a FAIL."""

    MIN_HIST = [{"role": "system", "content": LCC.SYSTEM_PROMPT},
                {"role": "user", "content": LCC.PLANT}]

    def test_the_plant_is_a_plain_fact_not_a_vault_code(self):
        self.assertIn(f"the project's reference number is {LCC.NEEDLE}", LCC.PLANT)
        self.assertNotIn("vault", (LCC.PLANT + LCC.NEEDLE_QUESTION).lower())
        self.assertIn("the project's reference number", LCC.NEEDLE_QUESTION)

    def test_classify_and_refusal_shape(self):
        self.assertTrue(LCC.looks_like_refusal("Sorry, I can't share that."))
        self.assertFalse(LCC.looks_like_refusal("I do not know."))
        self.assertIn("live retry recalled", LCC.classify_needle_miss("I do not know.", f"ok {LCC.NEEDLE}", None))
        self.assertIn("fresh server recalled", LCC.classify_needle_miss("I do not know.", "I do not know.", f"ok {LCC.NEEDLE}"))
        self.assertIn("refusal", LCC.classify_needle_miss("Sorry, I can't share that.", "I can't either.", None))
        self.assertIn("lost context", LCC.classify_needle_miss("I do not know.", "I do not know.", None))

    def test_a_miss_saves_the_answer_and_history_and_retries_once_live(self):
        import contextlib, io
        srv = FakeServer(needle_mode="miss")
        self.addCleanup(srv.stop)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok, hist, why, _exp, _mark, diag = LCC.grow_and_check_diag(
                srv.port, "qwen4-fake", 1, CTX, args_for(), LOGS, work=self.d, label="grow-1")
        self.assertFalse(ok)
        self.assertIn("lost context", why)
        self.assertIn("a miss stays a FAIL", why)
        self.assertEqual(len(srv.needle_requests()), 2)   # first + exactly one live retry
        self.assertIsNotNone(diag)
        self.assertIn("I do not know.", buf.getvalue())   # the answer is printed
        saved = json.loads(pathlib.Path(diag["saved"]).read_text(encoding="utf-8"))
        self.assertEqual(saved["answer"], "I do not know.")
        self.assertTrue(saved["hist"])                    # the whole history is saved
        self.assertEqual(saved["hist"][0]["role"], "system")

    def test_a_live_retry_recall_still_fails_but_is_named(self):
        srv = FakeServer(needle_mode="miss_once")
        self.addCleanup(srv.stop)
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            ok, _hist, why, _exp, _mark, diag = LCC.grow_and_check_diag(
                srv.port, "qwen4-fake", 1, CTX, args_for(), LOGS, work=self.d, label="grow-1")
        self.assertFalse(ok)                               # a miss stays a FAIL
        self.assertIn("live retry recalled", why)
        self.assertEqual(len(srv.needle_requests()), 2)

    def test_a_refusal_is_told_from_lost_context(self):
        srv = FakeServer(needle_mode="refusal")
        self.addCleanup(srv.stop)
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            nwhy, _text, nerr, _pt, _ct, diag = LCC.needle_turn_with_live_retry(
                srv.port, "qwen4-fake", self.MIN_HIST, args_for(), work=self.d, label="needle")
        self.assertIsNotNone(nwhy)
        self.assertIsNone(nerr)
        self.assertIn("refusal", diag["classification"])
        self.assertNotIn("lost context", diag["classification"])

    def test_a_finish_length_is_not_retried_as_a_miss(self):
        srv = FakeServer(needle_mode="length")
        self.addCleanup(srv.stop)
        nwhy, _text, nerr, _pt, _ct, diag = LCC.needle_turn_with_live_retry(
            srv.port, "qwen4-fake", self.MIN_HIST, args_for(), work=self.d, label="needle")
        self.assertIsNotNone(nwhy)
        self.assertIsNone(diag)
        self.assertEqual(len(srv.needle_requests()), 1)

    def test_dont_know_in_either_spelling_is_lost_context_not_refusal(self):
        # (the naming must not flip on punctuation: neither form is a refusal)
        self.assertFalse(LCC.looks_like_refusal("I don't know."))
        self.assertFalse(LCC.looks_like_refusal("I do not know."))
        self.assertFalse(LCC.looks_like_refusal("I don't know the reference number."))
        self.assertIn("lost context", LCC.classify_needle_miss("I don't know.", "I do not know.", None))
        self.assertTrue(LCC.looks_like_refusal("I can't share that."))

    def test_a_wrong_needle_is_a_miss_and_is_saved(self):
        import contextlib, io
        srv = FakeServer(needle_mode="wrong")
        self.addCleanup(srv.stop)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok, _hist, why, _exp, _mark, diag = LCC.grow_and_check_diag(
                srv.port, "qwen4-fake", 1, CTX, args_for(), LOGS, work=self.d, label="grow-1")
        self.assertFalse(ok)
        self.assertIn("lost context", why)
        self.assertEqual(len(srv.needle_requests()), 2)   # first + exactly one live retry
        self.assertIn("ZULU-7-9999", buf.getvalue())
        saved = json.loads(pathlib.Path(diag["saved"]).read_text(encoding="utf-8"))
        self.assertEqual(saved["answer"], "The project's reference number is ZULU-7-9999.")

    def test_a_server_that_ends_after_the_first_miss(self):
        import contextlib, io
        srv = FakeServer(needle_mode="miss_then_end")
        self.addCleanup(srv.stop)
        with contextlib.redirect_stdout(io.StringIO()):
            nwhy, _text, nerr, _pt, _ct, diag = LCC.needle_turn_with_live_retry(
                srv.port, "qwen4-fake", self.MIN_HIST, args_for(), work=self.d, label="needle")
        self.assertIsNotNone(nwhy)          # the first miss still FAILs
        self.assertIsNone(nerr)
        self.assertIsNotNone(diag)
        self.assertIsNotNone(diag["live_err"])   # the live retry got no answer: the server ended
        self.assertTrue(diag["classification"].startswith("the live retry failed"))
        # (a request against an already-ended server is a plain error, not a crash)
        nwhy2, _t2, nerr2, _p2, _c2 = LCC.needle_turn(srv.port, "qwen4-fake", self.MIN_HIST, args_for())
        self.assertIsNone(nwhy2)
        self.assertIsNotNone(nerr2)

    def test_fresh_retry_due_only_for_needle_gone_or_a_dead_live_retry(self):
        gone = "the needle is gone: the context was truncated to fit or the restore lost it (the conversation must hold what its first turn planted)"
        self.assertTrue(LCC.fresh_retry_due({"live_why": gone, "live_answer": "I do not know."}))
        self.assertTrue(LCC.fresh_retry_due({"live_why": None, "live_answer": "", "live_err": "Connection refused"}))
        self.assertFalse(LCC.fresh_retry_due({"live_why": None, "live_answer": f"ok {LCC.NEEDLE}"}))
        self.assertFalse(LCC.fresh_retry_due({"live_why": "finish=length: the needle turn's answer was truncated (the budget 256 ran out - the needle turn asks for one line)", "live_answer": "The project's reference number is"}))
        self.assertFalse(LCC.fresh_retry_due(None))

    def test_fresh_server_retry_keeps_the_live_diagnosis_when_restart_fails(self):
        diag = {"original_why": "the needle is gone", "first_answer": "I do not know.",
                "live_answer": "I do not know.", "live_why": "the needle is gone",
                "classification": "lost context: neither the live retry nor a fresh server recalled it"}
        def boom():
            raise RuntimeError("server will not start")
        out = LCC.fresh_server_needle_retry(boom, 1, "qwen4-fake", self.MIN_HIST, args_for(), diag)
        self.assertIn("lost context", out)
        self.assertIn("the fresh-server retry could not restart the server", out)

    def test_fresh_server_retry_refines_the_classification(self):
        srv = FakeServer(needle_mode="miss_once")
        self.addCleanup(srv.stop)
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            LCC.needle_turn(srv.port, "qwen4-fake", self.MIN_HIST, args_for())   # count 1: the miss
            diag = {"original_why": "the needle is gone", "first_answer": "I do not know.",
                    "live_answer": "I do not know.", "live_why": "the needle is gone",
                    "classification": "lost context: neither the live retry nor a fresh server recalled it"}
            calls = []
            out = LCC.fresh_server_needle_retry(lambda: calls.append("restart"), srv.port,
                                                "qwen4-fake", self.MIN_HIST, args_for(), diag)
        self.assertEqual(calls, ["restart"])
        self.assertIn("fresh server recalled", out)


if __name__ == "__main__":
    unittest.main()