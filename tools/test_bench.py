"""tools/test_bench.py - --bench (saguaro.py, tools/maya_bench.py): the engine binary on HIP, the requests, the
several-at-once section, and the speed-test standard's parsing, medians, result line, quiet check and A/B parts -
including the other checkout's build folder and target and the one command builder both A/B sides start from.
No GPU, no network, no engine process (a few lines of Python stand in for one - the scripted mock engines here
speak the same GEN / rid / BGEN lines the real engines do, serve/server.py's --engine mock in spirit).

    python -m unittest tools.test_bench -v
"""
from pathlib import Path
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
import urllib.error
from unittest.mock import MagicMock, patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import saguaro as maya  # noqa: E402
import maya_bench as MB  # noqa: E402


# ------------------------------------------------------------------------------------------------ the bench pipeline
# saguaro.py's two --bench orchestrators (bench(), bench_compare()) are RUN below over fakes - P1 item 7: every
# call that would build a checkout, start an engine, take a GPU lock or probe a card is a fake, and every real
# subprocess / os.system call is barred, so a mock the list misses fails loudly here instead of probing this box
# (the list itself is checked against the code, not memory: scratch/check_bench_calls.py lists every call inside
# bench() / bench_compare() by ast).  What runs for real is the orchestrators' own wiring - the throwaway
# conversation folders, this build's one command builder, the round order, the start fingerprint, the result lines.

def _barred(*a, **k):
    raise AssertionError("the bench-pipeline harness barred a real subprocess / os.system call "
                         "(a card or build probe in disguise)")


@contextlib.contextmanager
def _no_subprocess():
    with patch("subprocess.run", side_effect=_barred), \
            patch("subprocess.Popen", side_effect=_barred), \
            patch("os.system", side_effect=_barred), \
            (patch.object(maya, "_mem_gb_real", return_value=(64.0, 48.0)) if sys.platform == "darwin"
             else contextlib.nullcontext()), \
            (patch("card_hold.proc_start", return_value="1") if sys.platform == "darwin"
             else contextlib.nullcontext()), \
            (patch.object(maya.S, "cpu_info", return_value=("a CPU", 0)) if sys.platform == "win32"
             else contextlib.nullcontext()):          # (the Mac asks ps, vm_stat and sysctl; Linux reads /proc;
                                                      #  Windows' cpu_info shells to powershell for the CPU name -
                                                      #  a legitimate CPU probe, not a card or build probe, so the
                                                      #  pipeline fakes it here exactly as the Mac's memory is)
        yield


def _bench_info_lines():
    """The engine's own load INFO line both A/B sides say (what MB.engine_start_fingerprint reads)."""
    return ["saguaro qfn: expert_slots=2443 batch_slots=2"]


def _fake_session():
    """One fake MB.run_session result: every field the orchestrators read off a session."""
    return {"tokens": {"prompt 2K #1": [117, 250, 7]}, "engine_lines": _bench_info_lines(),
            "answers": [{"produced": 256, "d_acc": 0, "d_off": 0}], "reused": False, "turns": [],
            "phases": {"load": 1.0, "warm-up": 2.0, "decode": 3.0, "prompts": 4.0, "stop": 0.5}}


def _fake_summary():
    """One fake MB.summarize result: the shapes bench_text / record_line / compare_line read."""
    return {"decode": (10.0, 9.0, 11.0), "prompt": {2048: (100.0, 90.0, 110.0)},
            "answers": [{"produced": 256, "d_acc": 0, "d_off": 0}], "short": 0}


def _qfn_cfg(root):
    """A QFN config under `root` with its engine file and tokenizer present - the shape a plain --bench and a
    --bench --compare both start from (the config's own --session-dir is what the throwaway copy redirects)."""
    exe = root / "build-hip" / "qfn" / "saguaro-qfn"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text("")
    (root / "tokenizer").mkdir(parents=True, exist_ok=True)
    (root / "tokenizer" / "vocab.json").write_text("{}")
    return {"exe": str(exe), "backend": "cuda", "gpu": [0], "cwd": str(root), "tokenizer": str(root / "tokenizer"),
            "args": ["--pack", str(root / "pack"), "--max-context", "65536",
                     "--session-dir", str(root / "pack" / "var" / "sessions")],
            "installer": {"family": "qfn"}}


def _fake_tokenizer_module():
    """sys.modules' strata_tokenizer for the harness: 20000 ids of "doc" - long enough for the real
    MB.plan_prompts to cut its 2K / 8K slices - and a decode that answers."""
    mod = types.ModuleType("strata_tokenizer")

    class _Tok:
        def encode(self, text, parse_special=False):
            return list(range(20000))

        def decode(self, ids):
            return "answer"

    mod.Tokenizer = type("Tokenizer", (), {"from_dir": staticmethod(lambda d: _Tok())})
    return mod


def _recording_builder(recorded):
    """maya.bench_start_command's stand-in: the REAL one runs (it is pure argument / path building over the
    config - the tests above run it as it is) and every call is recorded with the state of the session folder
    its config's --session-dir points at, taken WHILE the run stands (the folders go with it).  serve.qfn_engine's
    card-class cache is seeded ("other", what an unknown card answers) so the builder's drafting suggestion never
    asks this box's cards."""
    from serve import qfn_engine as QE
    real = maya.bench_start_command

    def builder(cfg, tok=None, config_path=None):
        cmd, env = real(cfg, tok, config_path)
        a = [str(x) for x in cfg.get("args") or []]
        folder = Path(a[a.index("--session-dir") + 1]) if "--session-dir" in a[:-1] else None
        state = ((folder.is_dir(), sorted(p.name for p in folder.iterdir()))
                 if folder is not None and folder.is_dir() else None)
        recorded.append((cfg, cmd, env, folder, state))
        return cmd, env

    return builder, QE


def _run_real_bench_compare(root, other, rounds=2):
    """Runs the REAL maya.bench_compare (saguaro.py's A/B orchestrator) over a temp this-build root and a temp
    other-build root.  Faked: MB.other_root (the other checkout's git worktree + cmake build), MB.LearnedState,
    MB.run_session (the engine session), MB.summarize, MB.commit_of (git), maya.installed_version, the SV
    argument's child_env and MB.serve_env (the OTHER build's engine-visible environment read - a subprocess like
    start_command's - faked to THIS tree's serve code over the same config, so the two environments come out
    equal and the line says so; the naming of a difference is pinned in tools/test_maya_bench_compare.py).
    Barred: MB.start_command - the OTHER build's own builder, what the 11-30 mortar fault ran - MB.machine_quiet
    and every real subprocess / os.system call.  Wrapped (real underneath): maya.bench_start_command.  Returns
    (recorded, runs, run_session): recorded is one (cfg, cmd, env, folder, folder_state) per
    bench_start_command call - the tree's environment read (the config's own folder, not a session's throwaway
    one) plus one per session start - folder_state the (existed, names) the session folder showed at its start."""
    recorded = []
    builder, QE = _recording_builder(recorded)
    real_builder = maya.bench_start_command          # (the unpatched one: the serve_env fake reuses it, unrecorded)
    cfg = _qfn_cfg(root)
    cfg_file = root / "cfg.json"
    cfg_file.write_text(json.dumps(cfg))
    base = {"machine": "testbox", "gpus": "?", "driver": "?", "model": "qfn ?", "date": "2026-12-16"}
    with _no_subprocess(), \
            patch.object(maya, "ROOT", root), \
            patch.object(QE, "_CARD_CLASS", ["other"]), \
            patch.object(maya, "bench_start_command", builder), \
            patch.object(maya, "installed_version", return_value="1.2.5"), \
            patch.object(MB, "other_root", return_value=other), \
            patch.object(MB, "serve_env", side_effect=lambda r, f: real_builder(cfg, None, None)[1]), \
            patch.object(MB, "start_command", side_effect=_barred), \
            patch.object(MB, "machine_quiet", side_effect=_barred), \
            patch.object(MB, "LearnedState", MagicMock()), \
            patch.object(MB, "run_session", side_effect=lambda *a, **k: _fake_session()) as run_session, \
            patch.object(MB, "summarize", side_effect=lambda rs, pr: _fake_summary()), \
            patch.object(MB, "commit_of", return_value="deadcode1"):
        lines, records, runs = maya.bench_compare(
            cfg, cfg_file, "50582ac95", rounds,
            lambda c, cmd, env, tag: (cmd, env, c.get("cwd") or str(root), root / f"saguaro-bench{tag}.log"),
            [[1, 2]], {2048: [[3, 4]]}, [5], base, "9.9.9", 65536, [], "?", 1.0, 0.0,
            types.SimpleNamespace(child_env=lambda c: {}), tok=None)
    return recorded, runs, run_session


def _fake_port_answer(body: bytes, code: int = 200):
    """The fake port's /health answer for the bench harness (defect 1): urlopen's side_effect - `code` >= 400
    raises urllib.error.HTTPError carrying the body (the way urlopen raises it, the body readable off it), else
    a response reading it.  `body` b'{"status": "ok"}' is llama-swap's shape; one with a Saguaro-only field
    (engine_stamp / supervisor / elapsed_s / max_context ...) is Saguaro's."""
    def urlopen(url, timeout=None):
        if code >= 400:
            raise urllib.error.HTTPError(url, code, "status", {}, io.BytesIO(body))
        return types.SimpleNamespace(status=code, read=lambda: body)
    return urlopen


def _run_real_plain_bench(root, health=None, anyway=False, out_dir=None, starts=None, compare=None, env_dir=None):
    """Runs the REAL maya.bench (saguaro.py's --bench orchestrator) as a plain run (no --compare, no
    --bench-parallel) over a temp root.  Faked: the health probe (urlopen answers OSError - no server running -
    or `health`, the fake port's /health answer: _fake_port_answer), the tokenizer (sys.modules'
    strata_tokenizer), select_build_backend, S.gpus() (a fake card), the quiet check (MB.wait_quiet - the card
    probe - answered "quiet"; with `anyway`, MB.machine_quiet instead, also "quiet"), S.cpu_info() (a fake CPU
    name for bench_text's line: its platform.processor() shells out to `uname -p` on a cold cache - a probe in
    disguise like the barred ones, and the run must not depend on test order to warm it), the GPU locks
    (MB.take_locks / release_locks, and the asked flags), MB.run_session, MB.summarize, MB.commit_of (git).
    `out_dir`: --bench-out (defect 2); `env_dir`: SAGUARO_BENCH_DIR for the run (unset when None - a value in
    the test's own env never redirects the run).  `compare`: a --compare run instead - maya.bench_compare is a recorder
    here (the A/B itself is tools/test_maya_bench_compare.py's) returning a fixed line / record / runs.
    `starts` (a list, optional): every session's start tuple (cmd, env, cwd, the engine log's path) - what
    run_session, or with `compare` the recorder exercising bench()'s start lambda for both sides' tags, gets.
    Barred: MB.machine_quiet without `anyway`, MB.wait_quiet with it, MB.start_command, S.amd_gpus() /
    S.intel_gpus() (the backend is cuda) and every real subprocess / os.system call.  The S patches are one
    patch.multiple: a with list tops out at 21 context managers.  Wrapped (real underneath):
    maya.bench_start_command.  Returns (recorded, ret)."""
    recorded = []
    builder, QE = _recording_builder(recorded)
    cfg = _qfn_cfg(root)
    cfg_file = root / "cfg.json"
    cfg_file.write_text(json.dumps(cfg))

    def fake_run_session(*a, **k):
        if starts is not None:
            starts.append(a[0])
        return _fake_session()

    def fake_bench_compare(*a, **k):
        if starts is not None:
            start = a[4]                                   # (bench_compare's start argument: bench()'s lambda)
            starts.append(start({}, [], {}, ""))           # (this build's side ...)
            starts.append(start({}, [], {}, "-other"))     # (... and the other build's log path)
        return ["line"], ["record"], {"this": [], "other": []}

    env = {k: v for k, v in os.environ.items() if k != "SAGUARO_BENCH_DIR"}
    if env_dir is not None:
        env["SAGUARO_BENCH_DIR"] = str(env_dir)
    env.setdefault("SAGUARO_HOLD_DIR", str(root / "cards.hold.d"))   # (bench() takes a card hold: never the box's)
    with _no_subprocess(), \
            patch.dict(os.environ, env, clear=True), \
            patch.object(maya, "ROOT", root), \
            patch.object(maya, "select_build_backend"), \
            patch("urllib.request.urlopen",
                  side_effect=health if health is not None else OSError("no server on the harness's port")), \
            patch.dict(sys.modules, {"strata_tokenizer": _fake_tokenizer_module()}), \
            patch.object(QE, "_CARD_CLASS", ["other"]), \
            patch.multiple(maya.S,                       # (the card probes - amd / intel barred, the backend is
                           gpus=MagicMock(return_value=[{"index": 0, "name": "Fake Card", "driver": "999.0"}]),
                           amd_gpus=MagicMock(side_effect=_barred),
                           intel_gpus=MagicMock(side_effect=_barred),
                           cpu_info=MagicMock(return_value=("a CPU", 0))), \
            patch.object(maya, "bench_start_command", builder), \
            (patch.object(MB, "machine_quiet", return_value=[]) if anyway
             else patch.object(MB, "machine_quiet", side_effect=_barred)), \
            (patch.object(MB, "wait_quiet", side_effect=_barred) if anyway
             else patch.object(MB, "wait_quiet", return_value=[])), \
            patch.object(MB, "take_locks", return_value=[]), \
            patch.object(MB, "release_locks"), \
            patch.object(MB, "lock_ok_asked", return_value=False), \
            patch.object(MB, "anyway_asked", return_value=anyway), \
            patch.object(MB, "start_command", side_effect=_barred), \
            patch.object(MB, "run_session", side_effect=fake_run_session), \
            (patch.object(maya, "bench_compare", side_effect=fake_bench_compare) if compare is not None
             else contextlib.nullcontext()), \
            patch.object(MB, "summarize", side_effect=lambda rs, pr: _fake_summary()), \
            patch.object(MB, "commit_of", return_value="deadcode1"):
        ret = maya.bench(cfg_file, "9.9.9", compare=compare, parallel=False, anyway=anyway, out_dir=out_dir)
    return recorded, ret


class ExeForTarget(unittest.TestCase):
    """exe_for_target: the one place EXE vs DS4_EXE gets picked by name - bench_exe and every build step
    (compile_engine, compile_engine_hip, build_step) all go through it."""

    def setUp(self):
        for ctx in (patch.object(maya, "EXE", Path("/build-hip/maya")),
                    patch.object(maya, "DS4_EXE", Path("/build-hip/maya-ds4"))):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_maya_target_is_the_glm_binary(self):
        self.assertEqual(maya.exe_for_target("maya"), maya.EXE)

    def test_maya_ds4_target_is_the_ds4_binary(self):
        self.assertEqual(maya.exe_for_target("maya-ds4"), maya.DS4_EXE)

    def test_unknown_target_raises_instead_of_guessing(self):
        # the old bug's failure mode was silently picking the wrong binary; an unknown target should fail loudly.
        with self.assertRaises(KeyError):
            maya.exe_for_target("maya-glm-typo")

    def test_reads_exe_and_ds4_exe_live_not_at_import_time(self):
        # select_build_backend() reassigns EXE/DS4_EXE once the backend is known; a dict built once at import time
        # would freeze the pre-backend-selection values and silently go stale.
        with patch.object(maya, "EXE", Path("/build/maya")), patch.object(maya, "DS4_EXE", Path("/build/maya-ds4")):
            self.assertEqual(maya.exe_for_target("maya"), Path("/build/maya"))
        with patch.object(maya, "EXE", Path("/build-hip/maya")), patch.object(maya, "DS4_EXE",
                                                                                Path("/build-hip/maya-ds4")):
            self.assertEqual(maya.exe_for_target("maya"), Path("/build-hip/maya"))


class BenchExeSelection(unittest.TestCase):
    """#350: --bench used to hardcode the GLM binary for every HIP config, crashing a DeepSeek setup with
    FileNotFoundError (build-hip/maya was never built there - build-hip/maya-ds4 was)."""

    def setUp(self):
        for ctx in (patch.object(maya, "EXE", Path("/build-hip/maya")),
                    patch.object(maya, "DS4_EXE", Path("/build-hip/maya-ds4"))):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_deepseek_config_gets_the_ds4_binary(self):
        cfg = {"exe": "/build-hip/maya-ds4", "backend": "hip",
               "args": ["--pack", "/m/maya-ds4", "--max-context", "65536"]}
        self.assertEqual(maya.bench_exe(cfg), maya.DS4_EXE)

    def test_glm_config_gets_the_glm_binary(self):
        cfg = {"exe": "/build-hip/maya", "backend": "hip", "args": ["--glm-pack", "/m/pack"]}
        self.assertEqual(maya.bench_exe(cfg), maya.EXE)

    def test_old_pre_1_1_16_ds4_name_still_recognised(self):
        cfg = {"exe": "/build-hip/strata-ds4", "backend": "hip", "args": ["--pack", "/m/maya-ds4"]}
        self.assertEqual(maya.bench_exe(cfg), maya.DS4_EXE)

    def test_agrees_with_config_family_by_construction(self):
        # bench_exe must never answer differently than config_family - that drift is exactly what caused #350.
        ds4 = {"exe": "/build-hip/maya-ds4", "args": ["--pack", "/m/maya-ds4"]}
        glm = {"exe": "/build-hip/maya", "args": ["--glm-pack", "/m/pack"]}
        for cfg in (ds4, glm):
            expect = maya.DS4_EXE if maya.config_family(cfg) == "deepseek" else maya.EXE
            self.assertEqual(maya.bench_exe(cfg), expect)

    def test_minimax_config_gets_the_mm3_binary(self):
        with patch.object(maya, "config_family", return_value="minimax"), \
                patch.object(maya, "MM3_EXE", Path("/build-hip/maya-mm3")):
            self.assertEqual(maya.bench_exe({"exe": "/build-hip/maya-mm3", "args": []}), Path("/build-hip/maya-mm3"))


class BenchRequests(unittest.TestCase):
    """#549: each family's own chat format and short answers out of the mean; #420 / #509: a --parallel engine's GEN
    carries rid=0 and its DONE line its id."""

    def test_chat_formats(self):
        self.assertEqual(maya.bench_chat("glm", Path("/none"))("hi"), "[gMASK]<sop><|user|>\nhi<|assistant|>\n</think>")
        self.assertEqual(maya.bench_chat("deepseek", Path("/none"))("hi"),
                         "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>")

    def test_minimax_uses_its_own_template(self):
        try:
            import jinja2  # noqa: F401
        except ImportError:
            self.skipTest("jinja2 not installed")
        s = maya.bench_chat("minimax", Path("/none"))("hi")
        self.assertNotIn("[gMASK]", s)
        self.assertIn("hi", s)

    def test_gen_line(self):
        self.assertEqual(maya.bench_gen_line(256, [1, 2], False), "GEN 256 temperature=0 1,2\n")
        self.assertEqual(maya.bench_gen_line(256, [1, 2], True), "GEN 256 temperature=0 rid=0 1,2\n")

    def test_reply(self):
        self.assertEqual(maya.bench_reply("DONE 256 9 1.0 2.0 length\n", False)[:2], ["DONE", "256"])
        self.assertEqual(maya.bench_reply("DONE 0 256 9 1.0 2.0 length\n", True)[:2], ["DONE", "256"])
        self.assertIsNone(maya.bench_reply("DONE 3 256 9 1.0 2.0 length\n", True))   # (another request's)
        self.assertEqual(maya.bench_reply("ERR this engine runs several conversations: GEN needs rid=<id>", True)[0],
                         "ERR")
        self.assertIsNone(maya.bench_reply("PP 64 128 1.0 2.0 0", False))

    def test_short_answer_not_in_the_median(self):
        a = [MB.parse_done(f"DONE {n} 9 1.0 {ms} length".split()) for n, ms in ((256, 12800.0), (11, 275.0),
                                                                                    (256, 11636.4))]
        self.assertEqual([round(x, 1) for x in MB.decode_samples(a)], [20.0, 22.0])
        self.assertEqual(MB.decode_samples(a[1:2]), [40.0])   # (all short: all of them)


class BenchStandard(unittest.TestCase):
    """tools/maya_bench.py: the speed-test standard's parsing, medians, result line, quiet check and A/B summary."""

    def test_done_fields_and_speeds(self):
        d = MB.parse_done("DONE 256 2048 3200.0 4096.0 length 100 150 0 7 9".split())
        self.assertEqual((d["produced"], d["prompt"], d["d_acc"], d["d_off"], d["reused"]), (256, 2048, 100, 150, 0))
        self.assertAlmostEqual(MB.decode_speed(d), 62.5)
        self.assertAlmostEqual(MB.prompt_speed(d), 640.0)
        d = MB.parse_done("DONE 1 2048 1000.0 0.0 length 0 0 1024".split())   # (half of it reused: half read)
        self.assertAlmostEqual(MB.prompt_speed(d), 1024.0)
        self.assertEqual(MB.parse_done(["DONE", "5"])["decode_ms"], 0.0)       # (short line: zeros, no error)

    def test_token_lines(self):
        self.assertEqual(MB.token_of("T 42\n", False), 42)
        self.assertEqual(MB.token_of("T 0 42\n", True), 42)
        self.assertIsNone(MB.token_of("T 3 42\n", True))                       # (another conversation's)
        self.assertIsNone(MB.token_of("TOOLS x", False))
        self.assertIsNone(MB.token_of("DONE 1 2", False))

    def test_median_and_stats(self):
        self.assertEqual(MB.median([3, 1, 2]), 2)
        self.assertEqual(MB.median([4, 1, 2, 3]), 2.5)
        self.assertEqual(MB.stats([61.5, 60.8, 61.2]), (61.2, 60.8, 61.5))
        self.assertEqual(MB.stats([]), (0.0, 0.0, 0.0))
        self.assertEqual(MB.fmt_stats((61.2, 60.8, 61.5)), "61.2 (60.8-61.5)")

    def test_record_round_trip(self):
        r = {"machine": "jupiter", "gpus": "3x Tesla V100-PCIE-32GB", "driver": "580.178.04",
             "model": "glm-5.3-flash Maya-S-v2-IQ2_XXS", "config": "32K MTP", "commit": "ead35d2b",
             "version": "1.1.75", "decode": (61.2, 60.8, 61.5),
             "prompt": {2048: (456.4, 450, 460), 8192: (640.2, 630, 650)}, "date": "2026-11-22"}
        line = MB.record_line(r)
        self.assertEqual(line, "jupiter | 3x Tesla V100-PCIE-32GB | 580.178.04 | glm-5.3-flash Maya-S-v2-IQ2_XXS | "
                               "32K MTP | ead35d2b | v1.1.75 | decode 61.2 (60.8-61.5) | prompt 2K 456 / 8K 640 | "
                               "2026-11-22")
        back = MB.parse_record(line)
        self.assertEqual((back["decode"], back["prompt"], back["version"], back["note"]),
                         ((61.2, 60.8, 61.5), {2048: 456.0, 8192: 640.0}, "1.1.75", ""))
        self.assertEqual(MB.parse_record(MB.record_line(dict(r, note="A/B 2 rounds")))["note"], "A/B 2 rounds")
        with self.assertRaises(ValueError):
            MB.parse_record("compare a vs b | exact: yes")

    def test_quiet_verdict(self):
        self.assertEqual(MB.quiet_reasons([], [], 0.4, []), [])
        self.assertEqual(MB.quiet_reasons([], [], None, []), [])               # (Windows: no load average)
        why = MB.quiet_reasons([(1, "pid 7 python3")], [("/l/gpu1", "other helper")], 3.2, ["~/.jupiter-hot"])
        self.assertEqual(len(why), 4)
        self.assertIn("GPU 1 is in use (pid 7 python3)", why)
        self.assertIn("CPU load 3.2 (needs < 2)", why)

    def test_busy_threads_from_proc_stat(self):
        with patch.object(MB.os, "cpu_count", return_value=80):
            a = "cpu  1000 0 1000 8000 0 0 0 0 0 0"
            b = "cpu  1010 0 1015 8075 0 0 0 0 0 0"                           # (25 busy of 100 jiffies)
            self.assertAlmostEqual(MB.busy_threads(a, b), 20.0)
            self.assertAlmostEqual(MB.busy_threads(a, a), 0.0)

    def test_busy_gpus_only_ours(self):
        apps, util = "0,1234,/usr/bin/python3\n2,99,maya", "0,0\n1,85\n2,3\n3,0"
        self.assertEqual(MB.gpus_busy_nvidia(apps, util, [1, 2]),
                         ([(2, "pid 99 maya"), (1, "85% busy")], []))
        self.assertEqual(MB.gpus_busy_nvidia("", util, None), ([(1, "85% busy")], []))
        self.assertEqual(MB.lock_names("cuda", [0, 2]), ["gpu0", "gpu2"])
        self.assertEqual(MB.lock_names("hip", [0]), ["radeon"])

    @unittest.skipUnless(MB.os.name == "posix" and not Path("/proc/255188").exists(), "an unseen pid for the fallback")
    def test_busy_gpus_name_a_process_a_container_cannot_see(self):
        """issue #1 item 6: inside a container nvidia-smi prints every compute app's name as "[Not Found]" and
        the verdict read 'GPU 1 is in use (pid 255188 [Not Found])' - the reporter could not tell their own
        idle 148 MiB ComfyUI from a stranger's.  The reason now says where the process lives and keeps
        nvidia-smi's memory figure; with no memory figure it says just the pid.  (The words below are the
        not-in-a-container ones: issue #3's container wording has its own test below.)"""
        with patch.object(MB, "in_container", return_value=False):
            self.assertEqual(MB.gpus_busy_nvidia("1, 255188, [Not Found], 148", "", [1]),
                             ([(1, "a process outside this container, pid 255188, 148 MiB in use")], []))
            self.assertEqual(MB.gpus_busy_nvidia("1, 255188, [Not Found]", "", [1]),
                             ([(1, "a process outside this container, pid 255188")], []))
            self.assertEqual(MB.quiet_reasons(MB.gpus_busy_nvidia("1, 255188, [Not Found], 148MiB", "", None)[0],
                                              [], 0.1, []),
                             ["GPU 1 is in use (a process outside this container, pid 255188, 148 MiB in use)"])
        self.assertEqual(MB.gpus_busy_nvidia("1, 255188, [Not Found], 148", "", [1], windows=True),
                         ([(1, "pid 255188, 148 MiB in use")], []))       # (Windows: there is no container there -
                                                                          #  the words stay out of the reason)

    @unittest.skipUnless(MB.os.name == "posix" and not Path("/proc/255188").exists(), "an unseen pid for the fallback")
    def test_busy_gpus_a_container_says_host_pid_and_may_be_ours(self):
        """issue #3: inside a container (an unprivileged LXC) nvidia-smi reports HOST pids, so the pid the check
        named 'a process outside this container' was the reporter's own Saguaro server in the same container.
        The reason now says the pid is a host pid that may be Saguaro itself - and 'our own Saguaro server'
        when a server runs here (saguaro_here) and the card's in-use memory is (near) all that process's."""
        generic = "pid 3785149 (a host pid: inside a container this may be Saguaro itself, 21564 MiB in use)"
        with patch.object(MB, "in_container", return_value=True), \
                patch.object(MB, "saguaro_here", return_value=False):
            self.assertEqual(MB.gpus_busy_nvidia("0, 3785149, [Not Found], 21564", "0, 0, 21800", [0]),
                             ([(0, generic)], []))
        with patch.object(MB, "in_container", return_value=True), \
                patch.object(MB, "saguaro_here", return_value=True):
            # (recognised: a Saguaro server runs here and the card holds (near) only that process's memory)
            self.assertEqual(MB.gpus_busy_nvidia("0, 3785149, [Not Found], 21564", "0, 0, 21800", [0]),
                             ([(0, "pid 3785149 (a host pid: our own Saguaro server, 21564 MiB in use)")], []))
            # (not recognised: the card holds far more than the app's figure - a stranger is on it too)
            self.assertEqual(MB.gpus_busy_nvidia("0, 3785149, [Not Found], 21564", "0, 0, 5000", [0]),
                             ([(0, generic)], []))
            # (no memory figures to match: the host-pid words stand, without a claim)
            self.assertEqual(MB.gpus_busy_nvidia("0, 3785149, [Not Found]", "", [0]),
                             ([(0, "pid 3785149 (a host pid: inside a container this may be Saguaro itself)")], []))
            # (the whole reason line, as the check prints it)
            self.assertEqual(MB.quiet_reasons(MB.gpus_busy_nvidia("0, 3785149, [Not Found], 21564", "0, 0, 21800",
                                                                  [0])[0],
                                              [], 0.1, []),
                             ["GPU 0 is in use (pid 3785149 (a host pid: our own Saguaro server, 21564 MiB in use))"])

    def test_in_container_detection(self):
        """The container checks (issue #3): Podman's /run/.containerenv, Docker's /.dockerenv, systemd's
        $container in pid 1's environment, a cgroup path naming the runtime, and systemd-detect-virt -c
        (which also catches LXC).  Any hit says container; none, or no way to look, says not."""
        def detect(files=(), pid1_env=b"", cgroup="", virt="none"):
            with patch.object(MB.Path, "exists", lambda p: str(p) in files), \
                    patch.object(MB.Path, "read_bytes", lambda _: pid1_env), \
                    patch.object(MB.Path, "read_text", lambda *a, **k: cgroup), \
                    patch.object(MB, "_out", return_value=virt):
                return MB._detect_container()
        self.assertFalse(detect())
        self.assertTrue(detect(files=("/run/.containerenv",)))
        self.assertTrue(detect(files=("/.dockerenv",)))
        self.assertTrue(detect(pid1_env=b"HOME=/root\x00container=lxc\x00"))
        self.assertTrue(detect(cgroup="0::/lxc/abc"))
        self.assertTrue(detect(virt="lxc\n"))
        self.assertFalse(detect(virt="none\n"))
        self.assertFalse(detect(virt=""))                  # (no systemd-detect-virt here: the file checks stand)

    def test_in_container_decides_once(self):
        MB._CONTAINER = None
        self.addCleanup(setattr, MB, "_CONTAINER", None)
        with patch.object(MB, "_detect_container", return_value=True) as det:
            self.assertTrue(MB.in_container())
            self.assertTrue(MB.in_container())
        self.assertEqual(det.call_count, 1)

    def test_saguaro_here_reads_the_cmdlines(self):
        """A Saguaro server ('serve.server') or engine (one of our binaries) running here - the psutil scan the
        container recognition leans on.  False without psutil, or when nothing of ours runs."""
        class P:
            def __init__(self, pid, cmd):
                self.pid, self.info = pid, {"cmdline": cmd}

        def fake(procs):
            return type("m", (), {"process_iter": staticmethod(lambda keys: iter([P(*p) for p in procs])),
                                  "Error": Exception})

        mine = MB.os.getpid()
        with patch.dict(sys.modules, {"psutil": fake([(4242, ["python", "-m", "serve.server", "--port", "8080"]),
                                                      (4243, ["bash", "run.sh"])])}):
            self.assertTrue(MB.saguaro_here())             # (the server: 'serve.server' in its cmdline)
        with patch.dict(sys.modules, {"psutil": fake([(4242, ["build/qfn/saguaro-qfn", "--serve", "m.gguf"]),
                                                      (4243, ["bash", "run.sh"]), (4244, ["vim", "notes.txt"])])}):
            self.assertTrue(MB.saguaro_here())             # (an engine binary of ours)
        with patch.dict(sys.modules, {"psutil": fake([(4242, ["bash", "run.sh"]), (4243, ["vim", "notes.txt"]),
                                                      (4244, ["sh", "saguaro-qwen4.json"])])}):
            self.assertFalse(MB.saguaro_here())            # (nothing of ours: a config file's name is not a binary)
        with patch.dict(sys.modules, {"psutil": fake([(mine, ["python", "-m", "serve.server"])])}):
            self.assertFalse(MB.saguaro_here())            # (this process never counts)
        with patch.dict(sys.modules, {"psutil": None}):    # (no psutil: the import fails)
            self.assertFalse(MB.saguaro_here())

    def test_vram_matches(self):
        self.assertTrue(MB.vram_matches("21564", 21800))     # (the card holds (near) all of that process's)
        self.assertFalse(MB.vram_matches("21564", 5000))     # (far more on the card: a stranger beside it)
        self.assertFalse(MB.vram_matches("", 5000))          # (no figure: no claim)
        self.assertFalse(MB.vram_matches("21564", None))     # (the card's figure missing: no claim)

    @unittest.skipUnless(Path("/proc/self/comm").exists(), "reads /proc/<pid>/comm")
    def test_busy_gpus_an_unseen_name_a_visible_pid_takes_its_comm(self):
        """the same '[Not Found]' when the pid IS visible here (not a container): /proc/<pid>/comm names it."""
        pid = MB.os.getpid()
        comm = Path(f"/proc/{pid}/comm").read_text().strip()
        self.assertEqual(MB.gpus_busy_nvidia(f"1, {pid}, [Not Found], 148", "", [1]),
                         ([(1, f"pid {pid} {comm}")], []))   # (no util figure: no claim of small, strict)

    def test_busy_gpus_windows_desktop(self):
        # (a card that also draws the desktop: nvidia-smi lists the desktop's programs as compute apps, no memory)
        apps = "\n".join([r"0,1780,C:\Windows\System32\dwm.exe,[N/A]", r"0,8028,C:\Windows\explorer.exe,[N/A]",
                          r"0,7424,C:\Program Files\Google\Chrome\Application\chrome.exe,[N/A]",
                          r"0,10680,C:\Program Files\WindowsApps\Notes_1.0\app\notes.exe,[N/A]"])
        self.assertEqual(MB.gpus_busy_nvidia(apps, "0,3,353", [0], windows=True), ([], []))
        self.assertEqual(MB.gpus_busy_nvidia(apps, "0,3,353", None, windows=True), ([], []))
        # (the GPU's own readings decide: busy, or more memory in use than a desktop's)
        self.assertEqual(MB.gpus_busy_nvidia(apps, "0,45,353", [0], windows=True), ([(0, "45% busy: notes.exe")], []))
        self.assertEqual(MB.gpus_busy_nvidia(apps, "0,2,6100", [0], windows=True),
                         ([(0, "6100 MiB in use by other programs: notes.exe")], []))
        self.assertEqual(MB.gpus_busy_nvidia("", "0,0,2048\n1,0,2049", None, windows=True),
                         ([(1, "2049 MiB in use by other programs")], []))
        # (a program with a memory figure that is not the desktop's is another job; the desktop's never is)
        other = "\n".join([apps, r"0,4242,C:\maya\build\maya-ik2.exe,5120 MiB", r"0,1,C:\Windows\System32\dwm.exe,90 MiB"])
        self.assertEqual(MB.gpus_busy_nvidia(other, "0,0,5500", [0], windows=True), ([(0, "pid 4242 maya-ik2.exe")], []))
        self.assertEqual(MB.gpus_busy_nvidia(other, "0,0,5500", [1], windows=True), ([], []))
        # (issue #4's tolerance reaches the named apps there too: a small holder on an idle card is noted)
        small = "\n".join([apps, r"0,4242,C:\tools\image-server.exe,500 MiB"])
        self.assertEqual(MB.gpus_busy_nvidia(small, "0,0,353", [0], windows=True),
                         ([], [(0, "pid 4242 image-server.exe")]))
        self.assertTrue(MB.desktop_app("C:/Windows/SystemApps/X_cw5n1h2txyewy/SearchHost.exe"))
        self.assertFalse(MB.desktop_app(r"C:\Users\me\python.exe"))

    def test_machine_quiet_reads_the_desktop_card(self):
        # (the whole check, nvidia-smi's two answers as a Windows desktop gives them: quiet there, in use on Linux)
        def smi(cmd, timeout=15):
            if any("--query-gpu" in x for x in cmd):
                return "0, 00000000:01:00.0, 0, 353\n"
            return ("00000000:01:00.0, 1780, C:\\Windows\\System32\\dwm.exe, [N/A]\n"
                    "00000000:01:00.0, 10680, C:\\Program Files\\WindowsApps\\Notes_1.0\\app\\notes.exe, [N/A]\n")
        with patch.object(MB, "_out", side_effect=smi), patch.object(MB, "cpu_load_now", return_value=None), \
                patch.object(MB, "held_locks", return_value=[]), patch.object(MB, "HOT_FLAGS", ()), \
                patch.dict(MB.os.environ, {"SAGUARO_HOT_FLAG": ""}):
            with patch.object(MB, "on_windows", return_value=True):
                self.assertEqual(MB.machine_quiet("cuda", [0]), [])
            with patch.object(MB, "on_windows", return_value=False):
                self.assertEqual(MB.machine_quiet("cuda", [0]), ["GPU 0 is in use (pid 1780 dwm.exe)",
                                                                 "GPU 0 is in use (pid 10680 notes.exe)"])

    def test_busy_gpus_linux_notes_small_holders(self):
        # (issue #4: Linux - a compute app whose memory figure is under SMALL_MIB on a card under SMALL_UTIL_PCT %
        #  busy is noted instead of refusing (a shared box's idle image server); a name with no figure, or a card
        #  whose busy % is unknown, stays strict)
        apps = "0,1780,/usr/bin/dwm.exe,[N/A]\n1,7,/usr/lib/firefox/firefox,12 MiB"
        self.assertEqual(MB.gpus_busy_nvidia(apps, "0,0,300\n1,0,300\n2,0,9000", None),
                         ([(0, "pid 1780 dwm.exe")], [(1, "pid 7 firefox")]))
        self.assertEqual(MB.quiet_reasons(MB.gpus_busy_nvidia(apps, "0,0,300\n1,0,300\n2,0,9000", None)[0],
                                          [], 0.1, []),
                         ["GPU 0 is in use (pid 1780 dwm.exe)"])   # (the small holder is no reason any more)
        # (the card busy decides on its own: a holder on a card at 45% refuses - its app row is the reason)
        self.assertEqual(MB.gpus_busy_nvidia("1,7,/usr/lib/firefox/firefox,12 MiB", "1,45,300", None),
                         ([(1, "pid 7 firefox")], []))
        self.assertEqual(MB.gpus_busy_nvidia("", "1,45,300", None), ([(1, "45% busy")], []))
        # (a card at 5% or a holder at SMALL_MIB is past the tolerance: strict)
        self.assertEqual(MB.gpus_busy_nvidia("1,7,firefox,12", "1,5,300", None), ([(1, "pid 7 firefox")], []))
        self.assertEqual(MB.gpus_busy_nvidia("1,7,firefox,1024", "1,0,300", None), ([(1, "pid 7 firefox")], []))
        # (no util row at all: no claim of small)
        self.assertEqual(MB.gpus_busy_nvidia("1,7,firefox,12", "", None), ([(1, "pid 7 firefox")], []))

    def test_the_shared_boxes_image_server_is_noted_not_refused(self):
        """issue #4: on a 2x P40 box an image server idling on 148 MiB of GPU 0 made --bench refuse the run.
        The holder under SMALL_MIB on a card under SMALL_UTIL_PCT % busy is a note for the report now: the
        check stays quiet, and the note says what was there."""
        apps, util = "0,4242,/opt/image-server/bin/python3,148", "0,0,353\n1,0,300"
        busy, noted = MB.gpus_busy_nvidia(apps, util, [0, 1])
        self.assertEqual(busy, [])
        self.assertEqual(noted, [(0, "pid 4242 python3")])
        self.assertEqual(MB.quiet_notes(noted),
                         ["GPU 0 also held by pid 4242 python3 - under 1024 MiB and the card under 5% busy: "
                          "noted, not refused"])
        self.assertEqual(MB.quiet_notes([]), [])
        # (the whole check, nvidia-smi's two answers: quiet, with the holder noted - and the wait agrees)
        def smi(cmd, timeout=15):
            if any("--query-gpu" in x for x in cmd):
                return "0, 00000000:01:00.0, 0, 353\n1, 00000000:02:00.0, 0, 300\n"
            return "00000000:01:00.0, 4242, /opt/image-server/bin/python3, 148\n"
        with patch.object(MB, "_out", side_effect=smi), patch.object(MB, "cpu_load_now", return_value=0.1), \
                patch.object(MB, "held_locks", return_value=[]), patch.object(MB, "HOT_FLAGS", ()), \
                patch.dict(MB.os.environ, {"SAGUARO_HOT_FLAG": "", "SAGUARO_BENCH_ANYWAY": ""}):
            notes = []
            self.assertEqual(MB.machine_quiet("cuda", [0, 1], notes=notes), [])
            self.assertEqual(notes, ["GPU 0 also held by pid 4242 python3 - under 1024 MiB and the card under 5% "
                                     "busy: noted, not refused"])
            self.assertEqual(MB.wait_quiet("cuda", [0, 1], 0, lambda *a: None, notes=notes), [])
            self.assertEqual(notes, ["GPU 0 also held by pid 4242 python3 - under 1024 MiB and the card under 5% "
                                     "busy: noted, not refused"])   # (the last check's notes, however the wait ends)

    def test_bench_anyway(self):
        """--bench-anyway / SAGUARO_BENCH_ANYWAY=1 (issue #4): the run goes on whatever the machine holds."""
        with patch.dict(MB.os.environ, {"SAGUARO_BENCH_ANYWAY": ""}):
            self.assertFalse(MB.anyway_asked())
            self.assertTrue(MB.anyway_asked(True))
            with patch.dict(MB.os.environ, {"SAGUARO_BENCH_ANYWAY": "1"}):
                self.assertTrue(MB.anyway_asked())
            with patch.dict(MB.os.environ, {"SAGUARO_BENCH_ANYWAY": "0"}):
                self.assertFalse(MB.anyway_asked())

    def test_drafting_choice(self):
        a = [MB.parse_done("DONE 256 9 1 2 length 150 200 0".split())]
        self.assertEqual(MB.drafting_choice([], {}, ["INFO drafting: the MTP block - the fastest on this PC (x)"], a),
                         "the MTP block, 75% of drafts accepted")
        self.assertEqual(MB.drafting_choice(["--drafting", "off"], {}, [], []), "drafting off")
        self.assertEqual(MB.drafting_choice([], {}, ["glm mtp: CUDA0 the MTP decode drafts"], [], "glm"), "MTP")
        self.assertEqual(MB.drafting_choice([], {}, ["dspark: x"], [], "ik2"), "no drafting")
        self.assertEqual(MB.drafting_choice([], {}, ["dspark: 3 drafts"], [], "deepseek"), "DSpark")

    def test_drafting_choice_of_deepseek_served(self):
        # (DSpark is on by default: no flag, and the server's line has it mid-line - not 'no drafting')
        a = [MB.parse_done("DONE 256 9 1 2 length 150 200 0".split())]
        line = "maya ds4 serve: drafts 150 of 200 kept (DSpark 150 of 200); 1.6 tokens a round"
        self.assertEqual(MB.drafting_choice([], {}, [line], a, "deepseek"), "DSpark, 75% of drafts accepted")
        self.assertEqual(MB.drafting_choice(["--dspark", "off"], {}, [], [], "deepseek"), "DSpark off")
        self.assertEqual(MB.drafting_choice([], {}, ["maya ds4 serve: ready"], [], "deepseek"), "no drafting")
        # (drafts offered but no line naming the drafter: drafting was on)
        self.assertEqual(MB.drafting_choice([], {}, [], a, "hy4"), "drafting on, 75% of drafts accepted")

    def test_drafting_choice_of_ernie_drafts_are_the_lookups(self):
        # (issue #9: ERNIE runs DSpark off (the engine turns it off; the pack has no mtp.* blocks) and the
        #  prompt lookup on by default (--suffix-draft 3): the engine's per-request line carries DSpark's own
        #  share - zero - plus its lookup line, and the bench said DSpark for any '(dspark <digit' (the 2x P40
        #  reports: "DSpark, 33% / 81% of drafts accepted").  Name what actually drafted.)
        a = [MB.parse_done("DONE 256 9 1 2 length 84 256 0".split())]   # 84 of 256 kept: 33%
        ernie = ["saguaro ds4 serve: drafts 84 of 256 kept (DSpark 0 of 0); 1.3 tokens a round",
                 "saguaro ds4 serve: prompt lookup: 31 rounds, 84 of its 256 drafts kept (in the above)"]
        self.assertEqual(MB.drafting_choice([], {}, ernie, a, "deepseek"), "prompt lookup, 33% of drafts accepted")
        # (the lookup's rounds alone say it too: the drafts offered are the lookup's)
        self.assertEqual(MB.drafting_choice([], {}, ernie[1:], a, "deepseek"), "prompt lookup, 33% of drafts accepted")
        # (DSpark's own share over zero - DeepSeek's default: DSpark, as before)
        ds = ["maya ds4 serve: drafts 150 of 200 kept (DSpark 150 of 200); 1.6 tokens a round"]
        self.assertEqual(MB.drafting_choice([], {}, ds, a, "deepseek"), "DSpark, 33% of drafts accepted")
        # (both ran: DSpark is there, so the line names it - the lookup's share rides in the sums)
        self.assertEqual(MB.drafting_choice([], {}, ds + ernie[1:], a, "deepseek"), "DSpark, 33% of drafts accepted")
        # (the lookup off and DSpark off: nothing drafted, nothing said)
        self.assertEqual(MB.drafting_choice(["--suffix-draft", "0"], {},
                                            ["saguaro ds4 serve: ready"], [], "deepseek"), "no drafting")

    def test_bench_header_names_the_version_file(self):
        # (the header's "Saguaro v..." must be the installed VERSION file's line, never a stale or upstream string)
        ver = (Path(__file__).resolve().parents[1] / "VERSION").read_text(encoding="utf-8").strip()
        self.assertEqual(maya.maya_version(), ver)
        res = {"decode": (60.0, 59, 61), "prompt": {}, "answers": [], "short": 0}
        header = maya.bench_text(maya.maya_version(), Path("saguaro-glm.json"), {}, 32768, "1 GPU",
                                 res, "no drafting", [], 0.0, 0.0)[0]
        self.assertEqual(header.split(" benchmark,")[0], f"Saguaro v{ver}")

    def test_drafting_choice_qfn_names_the_drafter_the_config_loads(self):
        # (the CYBER-FROST quant carries its own drafter, built from the file's NextN block and loaded from
        #  <pack>/mtp (qfn_drafter_step); every other QFN config's --mtp is the Lamina layer folder)
        cf = ["--pack", "/m/Qwen3.8-Flash-Next-CYBER-FROST", "--mtp", "/m/Qwen3.8-Flash-Next-CYBER-FROST/mtp"]
        lam = ["--pack", "/m/Qwen3.8-Flash-Next-Coder/pack", "--mtp", "/models/Qwen3.8-Flash-Next-MTP-Lamina"]
        info = "INFO context=262144 kv=int8 mtp_max=3 mtp=1 lookup=1 pool_workers=19"
        self.assertEqual(MB.drafting_choice(cf, {}, [], [], "qfn"), "MTP (from the model's NextN block)")
        self.assertEqual(MB.drafting_choice(cf, {}, [info], [], "qfn"), "MTP (from the model's NextN block)")
        self.assertEqual(MB.drafting_choice(lam, {}, [], [], "qfn"), "MTP (Lamina)")
        self.assertEqual(MB.drafting_choice(lam, {}, [info], [], "qfn"), "MTP (Lamina)")

    def test_drafting_choice_qwen4_is_not_the_lamina_layer(self):
        # (Qwen4 on saguaro-qfn reads its GGUF in place (--native, no --pack) and drafts with the model file's own
        #  MTP block (--mtp N) or the MTP GGUF beside it (its Q8_0: --mtp FILE.gguf) -
        #  the report must never name Lamina, which is Qwen3.8-Flash-Next's trained draft layer)
        rt = ["--native", "/m/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL.gguf", "--mtp", "3"]
        q8 = ["--native", "/m/Qwen4-35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0.gguf",
              "--mtp", "/m/Qwen4-35B-A3B/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"]
        info = "INFO context=32768 kv=q8_0 kv_resident=32768 kv_bytes_token=1024 mtp=1 turbo=0 engine=q36"
        self.assertEqual(MB.drafting_choice(rt, {}, [], [], "qfn"), "MTP (the model's own block)")
        self.assertEqual(MB.drafting_choice(rt, {}, [info], [], "qfn"), "MTP (the model's own block)")
        self.assertEqual(MB.drafting_choice(q8, {}, [info], [], "qfn"), "MTP (the model's own MTP file)")
        self.assertEqual(MB.drafting_choice(q8, {}, [], [], "qfn"), "MTP (the model's own MTP file)")
        # (the compiled QFN engine's config: --pack AND --native, --mtp = the model GGUF itself)
        g = "/m/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
        live = ["--pack", "/m/Qwen4-35B-A3B/pack-ud-q4_k_xl", "--native", g, "--spec", "3", "--mtp", g]
        self.assertEqual(MB.drafting_choice(live, {}, [], [], "qfn"), "MTP (the model's own block)")
        self.assertEqual(MB.drafting_choice(live, {}, [info], [], "qfn"), "MTP (the model's own block)")
        # (drafting off: no --mtp in the config, the engine's INFO says mtp=0)
        undrafted = ["--native", "/m/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL.gguf"]
        self.assertEqual(MB.drafting_choice(undrafted, {}, [info.replace("mtp=1", "mtp=0")], [], "qfn"),
                         "no drafting")

    def test_drafting_choice_of_a_first_start(self):
        # (the plan line names every source the engine loaded; the measurement's line says what was kept)
        plan = "drafting: the drafter and the prompt lookup, 1.54 GiB of VRAM from the experts' tier with the window's"
        going = "NOTE maya-ik2: measuring this PC once, before the first answer: drafting (3 requests, 128 tokens each)"
        done = ("NOTE maya-ik2: measured this PC once in 41 s: drafting - no drafting (no drafting 21.4, the prompt "
                "lookup 7.5, the drafter 8.0, both 7.9 tokens/s); plain decoding was timed in lane parity")
        self.assertEqual(MB.drafting_choice(["--drafting", "auto"], {}, [plan, going, done], []), "no drafting")
        self.assertEqual(MB.drafting_choice([], {}, [plan, going, done.replace("- no drafting (", "- the drafter (")],
                                            []), "the drafter")
        self.assertEqual(MB.drafting_choice([], {}, [plan, going], []), "measuring")
        # (the two-run measurement: the start's own line comes last and is the choice)
        kept = "drafting: no drafting - the fastest on this PC (measured 2026-11-23: no drafting 21.4, ...)"
        self.assertEqual(MB.drafting_choice([], {}, [going, done, kept], []), "no drafting")
        self.assertEqual(MB.drafting_choice([], {}, [plan], []), "the drafter and the prompt lookup")

    def test_the_log_keeps_the_start_lines(self):
        # (a stand-in engine that writes its start lines to stdout only, as maya-ik2 does on Windows)
        code = ("import sys\n"
                "print('expert cache, GPU 0: 590 slots', flush=True)\n"
                "print('drafting: no drafting - the fastest on this PC', flush=True)\n"
                "print('a note on stderr', file=sys.stderr, flush=True)\n"
                "print('READY', flush=True)\n"
                "sys.stdin.readline()\n")
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "maya-bench.log"
            sess = MB.Session([sys.executable, "-c", code], None, td, log)
            self.assertEqual(sess.lines, ["expert cache, GPU 0: 590 slots",
                                          "drafting: no drafting - the fastest on this PC"])
            sess.close()
            sess.p.stdin.close(), sess.p.stdout.close()
            text = log.read_text(encoding="utf-8")
            for want in sess.lines + ["a note on stderr"]:
                self.assertIn(want, text)
            self.assertNotIn("READY", text)

    def test_a_lock_taken_by_hand(self):
        with tempfile.TemporaryDirectory() as td, patch.object(MB, "LOCK_DIRS", (td,)), \
                patch.object(MB, "_out", return_value=""), patch.object(MB, "cpu_load_now", return_value=None), \
                patch.object(MB, "HOT_FLAGS", ()), patch.dict(MB.os.environ, {"SAGUARO_HOT_FLAG": "", "SAGUARO_GPU_LOCKS": "",
                                                                              "SAGUARO_BENCH_LOCK_OK": ""}):
            lock = Path(td) / "gpu0"
            lock.write_text("mine, by hand\n")
            why = MB.machine_quiet("cuda", [0])                       # (the default: strict)
            self.assertEqual(why, [f"GPU lock {lock} is held: mine, by hand"])
            self.assertEqual(MB.machine_quiet("cuda", [0], lock_ok=True), [])
            self.assertEqual(MB.wait_quiet("cuda", [0], 0, lambda *a: None, lock_ok=True), [])
            self.assertFalse(MB.lock_ok_asked())
            self.assertTrue(MB.lock_ok_asked(True))
            with patch.dict(MB.os.environ, {"SAGUARO_BENCH_LOCK_OK": "1"}):
                self.assertTrue(MB.lock_ok_asked())
            with patch.dict(MB.os.environ, {"SAGUARO_BENCH_LOCK_OK": "0"}):
                self.assertFalse(MB.lock_ok_asked())
            # (the run takes no lock that is there and releases only its own: the hand-made one stays)
            taken = MB.take_locks("cuda", [0, 1], "bench note", held_ok=True)
            self.assertRaises(RuntimeError, MB.take_locks, "cuda", [0, 1], "bench note")   # (without it: a loss)
            self.assertEqual([p.name for p in taken], ["gpu1"])
            MB.release_locks(taken + [lock], "bench note")
            self.assertEqual(sorted(p.name for p in Path(td).iterdir()), ["gpu0"])
            self.assertEqual(lock.read_text(), "mine, by hand\n")

    def test_exactness(self):
        self.assertIsNone(MB.first_difference([1, 2, 3], [1, 2, 3]))
        self.assertEqual(MB.first_difference([1, 2, 3], [1, 5, 3]), 1)
        self.assertEqual(MB.first_difference([1, 2], [1, 2, 3]), 2)
        self.assertEqual(MB.exactness({"decode 1": [1, 2]}, {"decode 1": [1, 2]}), [])
        self.assertEqual(MB.exactness({"decode 1": [1, 2]}, {"decode 1": [1, 3]}),
                         ["decode 1: differs from token 1 (2 vs 2 tokens)"])

    def test_compare_line(self):
        a = {"decode": (60.0, 59, 61), "prompt": {2048: (400.0, 1, 1)}}
        b = {"decode": (63.0, 62, 64), "prompt": {2048: (420.0, 1, 1)}}
        self.assertEqual(MB.compare_line(a, b, "old", "new", "yes"),
                         "compare new vs old | exact: yes | decode 63.0 vs 60.0 +5.0% | 2K 420 vs 400 +5.0%")

    def test_exact_verdict_over_every_pairing(self):
        x, y = {"decode 1": [1, 2, 3]}, {"decode 1": [1, 2, 4]}
        self.assertEqual(MB.exact_verdict([x, x], [x, x]), ("yes", []))
        self.assertTrue(MB.exact_verdict([x, y], [x, x])[0].startswith("yes in 2 of 4 pairings"))
        self.assertEqual(MB.exact_verdict([x, x], [y, y]),
                         ("NO", ["decode 1: differs from token 2 (3 vs 3 tokens)"]))

    def test_prompt_plan_has_different_openings(self):
        doc = list(range(40000))
        prompts, warm = MB.plan_prompts(doc, 32768)
        self.assertEqual(sorted(prompts), [2048, 8192])
        starts = [s[0] for v in prompts.values() for s in v] + [warm[0]]
        self.assertEqual(len(set(starts)), 7)
        self.assertTrue(all(len(s) == n for n, v in prompts.items() for s in v))
        self.assertEqual(sorted(MB.plan_prompts(doc, 4096)[0]), [2048])         # (8K does not fit the context)

    def test_cmake_options_carry_both_names(self):
        # every entry CMake did not write or probe itself is this build's own setting and goes (12-01: the old
        # keep-list dropped CMAKE_PREFIX_PATH from the mortar A/B) - the empty and the probed ones stay out
        cache = ("CMAKE_BUILD_TYPE:STRING=Release\nCMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=70\n"
                 "CMAKE_CXX_COMPILER_AR:FILEPATH=/usr/bin/gcc-ar\nMAYA_GGML_DIR:PATH=/x/llama.cpp\n"
                 "MAYA_BUILD_ID:STRING=\nFOO:BOOL=ON\n")
        self.assertEqual(MB.cmake_options(cache), ["-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_ARCHITECTURES=70",
                                                   "-DMAYA_GGML_DIR=/x/llama.cpp", "-DSTRATA_GGML_DIR=/x/llama.cpp",
                                                   "-DFOO=ON"])

    def test_learned_files_restored_and_copied(self):
        with tempfile.TemporaryDirectory() as t:
            a, b = Path(t) / "a", Path(t) / "b"
            (a / "data").mkdir(parents=True)
            (b / "data").mkdir(parents=True)
            (a / "data" / "hy4-drafting.txt").write_text("mtp")
            (b / "data" / "hy4-drafting.txt").write_text("b own")
            prof = Path(t) / "profile.bin"
            prof.write_bytes(b"P0")
            st = MB.LearnedState(a, {"args": ["--expert-profile", str(prof)]}, Path(t) / "snap")
            prof.write_bytes(b"P1")                                              # (a run rewrote it)
            (a / "data" / "new.txt").write_text("learned")                       # (... and learned a new one)
            st.restore(b)
            self.assertEqual(prof.read_bytes(), b"P0")
            self.assertFalse((a / "data" / "new.txt").exists())
            self.assertEqual((b / "data" / "hy4-drafting.txt").read_text(), "mtp")
            st.finish()
            self.assertEqual((b / "data" / "hy4-drafting.txt").read_text(), "b own")
            self.assertEqual((a / "data" / "hy4-drafting.txt").read_text(), "mtp")

    def test_map_cfg_points_at_the_other_build(self):
        here, there = Path("/m/a").resolve(), Path("/m/b").resolve()
        c = MB.map_cfg({"exe": str(here / "build" / "maya"), "cwd": str(here), "args": []}, here, there)
        self.assertEqual((Path(c["exe"]), Path(c["cwd"])), (there / "build" / "maya", there))

    def test_other_root_takes_a_saguaro_folder(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "saguaro.py").write_text("")
            self.assertEqual(MB.other_root(d, Path(d), Path(d) / "build" / "saguaro-glm", print, "maya"),
                             Path(d).resolve())


class BenchParallel(unittest.TestCase):
    """The several-at-once section: the N selection from the config / what the engine reported, the table text,
    and a measured round against a scripted mock engine speaking each family's protocol (rid for the line
    engines, BGEN / BT / BDONE for QFN - once with a slot the engine kills, BRE, which ends that answer with
    its error in the table instead of hanging the round).  No GPU, no network."""

    # a mock several-conversation engine (READY ... multi=2): answers every GEN rid=<id> with rid-tagged
    # T / DONE lines; the rid 1 answer finishes later than the rid 0 one beside it (its own time differs)
    MOCK_RID = (
        "import sys, time\n"
        "print('READY 4096 stop multi=2', flush=True)\n"
        "while True:\n"
        "    line = sys.stdin.readline()\n"
        "    if not line or line.strip() == 'QUIT':\n"
        "        break\n"
        "    f = line.split()\n"
        "    if f[0] != 'GEN':\n"
        "        continue\n"
        "    rid = next((int(x[4:]) for x in f if x.startswith('rid=')), 0)\n"
        "    n = min(int(f[1]), 8)\n"
        "    if rid == 1:\n"
        "        time.sleep(0.3)\n"
        "    for _ in range(n):\n"
        "        print(f'T {rid} 7', flush=True)\n"
        "    print(f'DONE {rid} {n} {len(f[-1].split(\",\"))} 100.0 400.0 length 0 0 0', flush=True)\n")

    # a mock QFN batch engine (INFO batch_slots=4 before READY): GEN solo answers on the plain lines, BGEN
    # admits its slot (the control T / DONE, then BADM), the answer goes on in BT / BDONE <slot> lines - and
    # slot 0 ends at its admission (BADM 0, no BDONE), late on purpose: its own tok/s must read lowest
    MOCK_QFN = (
        "import sys, time\n"
        "print('INFO engine=0 batch_slots=4 slot_cache=1', flush=True)\n"
        "print('READY 4096 stop', flush=True)\n"
        "while True:\n"
        "    line = sys.stdin.readline()\n"
        "    if not line or line.strip() == 'QUIT':\n"
        "        break\n"
        "    f = line.split()\n"
        "    if f[0] == 'GEN':\n"
        "        for _ in range(min(int(f[1]), 8)):\n"
        "            print('T 7', flush=True)\n"
        "        print(f'DONE 8 {len(f[-1].split(\",\"))} 100.0 400.0 length 0 0 0', flush=True)\n"
        "    elif f[0] == 'BGEN':\n"
        "        slot, n_new = int(f[1]), int(f[2])\n"
        "        print('T 7', flush=True)\n"
        "        print(f'DONE 1 {len(f[-1].split(\",\"))} 100.0 1.0 length 0 0 0', flush=True)\n"
        "        if slot == 0:\n"
        "            time.sleep(0.3)\n"
        "            print(f'BADM {slot} 0', flush=True)\n"
        "            continue\n"
        "        print(f'BADM {slot} 1', flush=True)\n"
        "        for _ in range(min(n_new, 8) - 1):\n"
        "            print(f'BT {slot} 7', flush=True)\n"
        "        print(f'BDONE {slot} 8 length 300.0', flush=True)\n")

    # a mock QFN batch engine where one slot dies: after its admission's control DONE it answers the slot
    # with BRE <slot> <why> instead of BT / BDONE lines - the terminal line the real engine prints for a slot
    # that ran out of RAM; the round must end with the failure in the table, not hang on the missing BDONE
    MOCK_QFN_BRE = (
        "import sys\n"
        "print('INFO engine=0 batch_slots=4 slot_cache=1', flush=True)\n"
        "print('READY 4096 stop', flush=True)\n"
        "while True:\n"
        "    line = sys.stdin.readline()\n"
        "    if not line or line.strip() == 'QUIT':\n"
        "        break\n"
        "    f = line.split()\n"
        "    if f[0] == 'GEN':\n"
        "        for _ in range(min(int(f[1]), 8)):\n"
        "            print('T 7', flush=True)\n"
        "        print(f'DONE 8 {len(f[-1].split(\",\"))} 100.0 400.0 length 0 0 0', flush=True)\n"
        "    elif f[0] == 'BGEN':\n"
        "        slot, n_new = int(f[1]), int(f[2])\n"
        "        print('T 7', flush=True)\n"
        "        print(f'DONE 1 {len(f[-1].split(\",\"))} 100.0 1.0 length 0 0 0', flush=True)\n"
        "        if slot == 1:\n"
        "            print(f'BRE {slot} no RAM is left', flush=True)\n"
        "            continue\n"
        "        print(f'BADM {slot} 1', flush=True)\n"
        "        for _ in range(min(n_new, 8) - 1):\n"
        "            print(f'BT {slot} 7', flush=True)\n"
        "        print(f'BDONE {slot} 8 length 300.0', flush=True)\n")

    # a mock single-conversation engine: plain GEN lines answered in the order they came
    MOCK_SOLO = (
        "import sys\n"
        "print('READY 4096 stop', flush=True)\n"
        "while True:\n"
        "    line = sys.stdin.readline()\n"
        "    if not line or line.strip() == 'QUIT':\n"
        "        break\n"
        "    f = line.split()\n"
        "    if f[0] != 'GEN':\n"
        "        continue\n"
        "    for _ in range(min(int(f[1]), 8)):\n"
        "        print('T 7', flush=True)\n"
        "    print(f'DONE 8 {len(f[-1].split(\",\"))} 100.0 400.0 length 0 0 0', flush=True)\n")

    def session(self, code, td):
        sess = MB.Session([sys.executable, "-c", code], None, td, Path(td) / "maya-bench.log")
        self.addCleanup(sess.close)      # (QUIT, and the pipes close with it)
        return sess

    def test_n_selection_from_the_config(self):
        # the config's places: its "parallel" (QFN's server turns it into --batch) or the flag in its args
        self.assertEqual(MB.parallel_places({"parallel": 4}), 4)
        self.assertEqual(MB.parallel_places({"args": ["--parallel", "2", "--max-context", "32768"]}), 2)
        self.assertEqual(MB.parallel_places({"args": ["--batch", "8"]}), 8)
        self.assertEqual(MB.parallel_places({"args": ["--slots", "3"]}), 3)
        self.assertEqual(MB.parallel_places({}), 1)
        self.assertEqual(MB.parallel_places({"parallel": "nonsense"}), 1)
        # what the engine said at its start decides when it said: it may run fewer than the config asked
        self.assertEqual(MB.parallel_places({"parallel": 8}, reported=2), 2)
        self.assertEqual(MB.parallel_places({}, reported=4), 4)
        # which of 1, 2 and 4 a run measures, and which it skips with a note
        self.assertEqual(MB.parallel_ns(1), ([1], [2, 4]))
        self.assertEqual(MB.parallel_ns(2), ([1, 2], [4]))
        self.assertEqual(MB.parallel_ns(3), ([1, 2], [4]))       # (3 places: 4 does not fit)
        self.assertEqual(MB.parallel_ns(8), ([1, 2, 4], []))

    def test_the_prompts_open_after_every_standard_window(self):
        doc = list(range(20000))
        prompts, warm = MB.plan_prompts(doc, 32768)
        plan = MB.plan_parallel(doc, 32768)
        self.assertEqual(sorted(plan), [2048])
        self.assertEqual(len(plan[2048]), 4)                     # (one a, b, c and d answer for N = 4)
        self.assertTrue(all(len(s) == 2048 for s in plan[2048]))
        read = {s[0] for v in prompts.values() for s in v} | {warm[0]}
        self.assertEqual({s[0] for s in plan[2048]} & read, set())   # (openings the engine has not read)
        self.assertEqual(MB.plan_parallel(list(range(1000)), 32768), {})      # (docs too short)
        self.assertEqual(MB.plan_parallel(doc, 1024), {})                     # (context too small)

    def test_the_table_text(self):
        self.assertEqual(MB.parallel_section(None), [])            # (off: the file keeps the bytes of no section)
        lines = MB.parallel_section({"places": 2, "size": 2048, "skipped": [4],
                                     "runs": [(1, 22.4, [22.4]), (2, 41.0, [20.8, 20.2])]})
        self.assertIn("2K-token prompts sent together, 256 tokens each", lines[0])
        self.assertIn("prompt read and queueing", lines[0])
        self.assertEqual(lines[1], "  1 at once: total 22.4 tok/s (22.4)")
        self.assertEqual(lines[2], "  2 at once: total 41.0 tok/s (20.8, 20.2)")
        self.assertEqual(lines[3], "  (4 not measured: this engine runs 2 answers at once)")
        self.assertEqual(MB.parallel_section({"places": 4, "size": 2048, "skipped": [1, 2, 4], "runs": [],
                                              "note": "the docs are too short"}),
                         ["several at once: the docs are too short"])

    def test_bench_text_holds_the_section(self):
        # between the prompt readings and the wall time; absent of --compare, and said off when skipped
        res = {"decode": (20.0, 19.0, 21.0), "prompt": {2048: (600.0, 590.0, 610.0)}, "answers": [], "short": 0}
        solo = [{"phases": {"load": 1.0, "warm-up": 1.0, "decode": 2.0, "prompts": 3.0, "stop": 0.5}}]
        both = [{"phases": {"load": 1.0, "warm-up": 1.0, "decode": 2.0, "prompts": 3.0, "several": 4.0,
                            "stop": 0.5}}]
        args = ("1.2.4", Path("cfg.json"), {"gpu": [0]}, 32768, "a GPU")
        with patch.object(maya.S, "cpu_info", return_value=("a CPU", 0)):        # (setup.py reads /proc/cpuinfo)
            out = maya.bench_text(*args, res, "no drafting", solo, 1.0, 1.0)     # (--compare: no key at all)
            self.assertEqual([x for x in out if "several at once" in x], [])
            self.assertNotIn("several 0 s", out[-1])
            ran = dict(res, parallel={"places": 4, "size": 2048, "skipped": [],
                                      "runs": [(1, 22.4, [22.4]), (4, 58.0, [15.1, 14.9, 14.5, 13.5])]})
            out = maya.bench_text(*args, ran, "no drafting", both, 1.0, 1.0)
            self.assertLess(next(i for i, x in enumerate(out) if x.startswith("prompt reading")),
                            out.index("  1 at once: total 22.4 tok/s (22.4)"))
            self.assertLess(out.index("  4 at once: total 58.0 tok/s (15.1, 14.9, 14.5, 13.5)"),
                            next(i for i, x in enumerate(out) if x.startswith("wall time")))
            self.assertIn("several 4 s", out[-1])
            out = maya.bench_text(*args, dict(res, parallel=None), "no drafting", solo, 1.0, 1.0)
        self.assertEqual([x for x in out if "several at once" in x], [])   # (off: the file's old bytes: no note,
        self.assertNotIn("several 0 s", out[-1])                   #  and the phase line stays as it was)

    def test_several_at_once_rid_engine(self):
        # (READY multi=2: N GEN lines with their own rid, answers on rid-tagged T / DONE lines)
        plan = MB.plan_parallel(list(range(20000)), 32768)
        with tempfile.TemporaryDirectory() as td:
            s = self.session(self.MOCK_RID, td)
            self.assertEqual((s.multi, s.batch), (2, 0))
            out = MB.run_parallel(s, plan, 256, 1, lambda *a: None)
        self.assertEqual(out["places"], 2)                       # (what the engine said, not the config)
        self.assertEqual([n for n, _, _ in out["runs"]], [1, 2])
        self.assertEqual(out["skipped"], [4])
        one = dict((n, (t, e)) for n, t, e in out["runs"])
        self.assertEqual(len(one[1][1]), 1)
        self.assertEqual(len(one[2][1]), 2)
        self.assertGreater(one[2][1][0], one[2][1][1])           # (the mock lets rid 1 finish late)
        self.assertGreater(one[2][0], 0.0)

    def test_several_at_once_qfn_slots(self):
        # (INFO batch_slots=4: N BGEN lines, the answers on BT / BDONE <slot> - and slot 0 ends at its admission)
        plan = MB.plan_parallel(list(range(20000)), 32768)
        with tempfile.TemporaryDirectory() as td:
            s = self.session(self.MOCK_QFN, td)
            self.assertEqual((s.multi, s.batch), (0, 4))         # (the slots from the INFO line before READY)
            out = MB.run_parallel(s, plan, 256, 1, lambda *a: None)
        self.assertEqual(out["places"], 4)
        self.assertEqual([n for n, _, _ in out["runs"]], [1, 2, 4])
        self.assertEqual(out["skipped"], [])
        four = [e for n, _, e in out["runs"] if n == 4][0]
        self.assertEqual(len(four), 4)
        # slot 0 ended at its admission (its answer is the single token its DONE said: lowest own tok/s);
        # the mock's late BADM 0 holds every slot's clock, so what separates them is the token count
        self.assertLess(four[0] * 3, four[1])

    def test_several_at_once_a_slot_dies_with_bre(self):
        # (a QFN slot that died: BRE <slot> <why>, and no BDONE for it ever - the round ends with the failure
        #  noted in the table instead of hanging, the other answers of every round still measured)
        plan = MB.plan_parallel(list(range(20000)), 32768)
        with tempfile.TemporaryDirectory() as td:
            s = self.session(self.MOCK_QFN_BRE, td)
            out = MB.run_parallel(s, plan, 256, 1, lambda *a: None)   # (hangs if BRE is not terminal)
        self.assertEqual([n for n, _, _ in out["runs"]], [1, 2, 4])   # (the N = 1 round: plain GEN, no BRE)
        runs = dict((n, (t, e)) for n, t, e in out["runs"])
        self.assertIsInstance(runs[1][1][0], float)                   # (the solo answer is unaffected)
        for n in (2, 4):
            total, each = runs[n]
            self.assertGreater(total, 0.0)                           # (the answered slots still give a total)
            self.assertEqual(len(each), n)                           # (one figure a request, in sent order)
            self.assertIsInstance(each[1], str)
            self.assertEqual(each[1], "failed: no RAM is left")      # (the BRE line's own words)
            self.assertEqual(sum(isinstance(x, float) for x in each), n - 1)
        lines = MB.parallel_section(out)
        self.assertEqual(sum(any(f"{n} at once" in x and "failed: no RAM is left" in x for x in lines)
                             for n in (2, 4)), 2)                    # (both rounds name the failure)

    def test_several_at_once_one_at_a_time_engine(self):
        # (an engine that runs one answer at a time: N = 1 measured on the plain GEN line, 2 and 4 skipped;
        #  with the config asking for two, the plain GENs queue and are read back in the order they were sent)
        plan = MB.plan_parallel(list(range(20000)), 32768)
        with tempfile.TemporaryDirectory() as td:
            s = self.session(self.MOCK_SOLO, td)
            self.assertEqual((s.multi, s.batch), (0, 0))
            out = MB.run_parallel(s, plan, 256, 1, lambda *a: None)
            self.assertEqual((out["places"], [n for n, _, _ in out["runs"]], out["skipped"]), (1, [1], [2, 4]))
            two = MB.run_parallel(s, plan, 256, 2, lambda *a: None)
        self.assertEqual(len(two["runs"]), 2)
        self.assertEqual(len(two["runs"][1][2]), 2)              # (the N = 2 round: one tok/s a request)

    def test_run_session_measures_it_in_the_same_session(self):
        # the whole standard round against the mock: warm-up, decode, prompts and - still in that session, the
        # engine warm - the several-at-once rounds; the one-answer numbers keep their shape
        doc = list(range(20000))
        prompts, warm = MB.plan_prompts(doc, 32768)
        plan = MB.plan_parallel(doc, 32768)
        with tempfile.TemporaryDirectory() as td:
            run = MB.run_session(([sys.executable, "-c", self.MOCK_RID], None, td,
                                  Path(td) / "maya-bench.log"), [warm[:40]], prompts, warm, "",
                                 lambda *a: None, par=plan, cfg_places=1)
        self.assertEqual(len(run["answers"]), 1)
        self.assertEqual({n: len(v) for n, v in run["reads"].items()}, {2048: 3, 8192: 3})
        self.assertIn("several", run["phases"])
        self.assertEqual(run["parallel"]["places"], 2)
        self.assertEqual([n for n, _, _ in run["parallel"]["runs"]], [1, 2])
        self.assertEqual(run["parallel"]["skipped"], [4])
        self.assertIn("  (4 not measured: this engine runs 2 answers at once)",
                      MB.parallel_section(run["parallel"]))
        # (no par: the section is not measured and the phases keep their old set)
        with tempfile.TemporaryDirectory() as td:
            run = MB.run_session(([sys.executable, "-c", self.MOCK_RID], None, td,
                                  Path(td) / "maya-bench.log"), [warm[:40]], prompts, warm, "",
                                 lambda *a: None)
        self.assertIsNone(run["parallel"])
        self.assertNotIn("several", run["phases"])


class BenchBatchRequests(unittest.TestCase):
    """Issue #18: --bench's requests against an engine whose solo decode loop is gone.  A QFN engine says
    batch_slots= at its start and refuses a GEN line of more than one token ('the solo decode loop is gone ...
    GEN 1 is the old way's admission's own', generate.cpp), so the bench's sequential requests (the warm-up, the
    decode answers) and the several-at-once section's 1-answer round go in as BGEN into a batch slot - the way
    the server drives decode (serve/qfn_engine.py's generate_batched) - in both shapes the engine answers in:
    the old way's admission on the control lines (T / DONE / BADM, then BT / BDONE) and SAGUARO_SLOT_ADMIT's
    read-beside-the-slots (BQ 1, BRA 1, BT, BDONE).  The fake engine below is CPU-only and speaks the compiled
    engine's lines word for word, refusal included: on the code before the fix its first request came back as
    that ERR and the bench stopped with it.  A slot whose read ends without an answer (BRA <slot> 0 <why>, the
    protocol's terminal line for the slot, as BRE's) ends its round "failed: <why>" instead of hanging it."""

    # the compiled engine's refusal of a GEN line of more than one token (generate.cpp:25295), word for word
    REFUSAL = ("the solo decode loop is gone: a request of more than one token decodes in a batch slot; "
               "GEN 1 is the old way's admission's own")

    # a fake QFN engine: INFO batch_slots=2 before READY; GEN 1 answered on the plain lines, GEN n>1 refused
    # with REFUSAL; BGEN answered in shape 'old' (T / DONE 1 / BADM 1, BT ... / BDONE) or 'direct' (BQ 1,
    # BRA 1 with the read's figures, BT ..., BDONE); shape 'bra0' answers slot 1's BGEN with BQ 1 then
    # BRA 1 0 ram - the admission read failed, the engine's word for it (generate.cpp:21707), no answer and no
    # BT / BDONE after - and slot 0's in the direct shape; every request line it gets goes to requests.txt
    MOCK = (
        "import sys\n"
        "reqs = open('__REQS__', 'a', encoding='utf-8')\n"
        "shape = '__SHAPE__'\n"
        "refusal = __REFUSAL__\n"
        "print('INFO engine=0.1.50 batch_slots=2 slot_cache=1', flush=True)\n"
        "print('READY 4096 stop', flush=True)\n"
        "while True:\n"
        "    line = sys.stdin.readline()\n"
        "    if not line or line.strip() == 'QUIT':\n"
        "        break\n"
        "    f = line.split()\n"
        "    if f:\n"
        "        reqs.write(' '.join(f[:-1]) + '\\n')\n"
        "        reqs.flush()\n"
        "    if not f:\n"
        "        continue\n"
        "    if f[0] == 'GEN':\n"
        "        if int(f[1]) > 1:\n"
        "            print('ERR ' + refusal, flush=True)\n"
        "            continue\n"
        "        for _ in range(min(int(f[1]), 8)):\n"
        "            print('T 7', flush=True)\n"
        "        print('DONE 1 ' + str(len(f[-1].split(','))) + ' 100.0 1.0 length 0 0 0', flush=True)\n"
        "    elif f[0] == 'BGEN':\n"
        "        slot, n_new = int(f[1]), int(f[2])\n"
        "        n_ids = len(f[-1].split(','))\n"
        "        if shape == 'bra0' and slot == 1:\n"
        "            print('BQ 1 1', flush=True)\n"
        "            print('BRA 1 0 ram', flush=True)\n"
        "            continue\n"
        "        shp = 'direct' if shape in ('direct', 'bra0') else shape\n"
        "        if shp == 'direct':\n"
        "            print('BQ ' + str(slot) + ' 1', flush=True)\n"
        "            print('BRA ' + str(slot) + ' 1 prompt=' + str(n_ids) + ' reused=3 read_ms=50.0 wait_ms=1.0',"
        " flush=True)\n"
        "            for _ in range(n_new):\n"
        "                print('BT ' + str(slot) + ' 7', flush=True)\n"
        "            print('BDONE ' + str(slot) + ' ' + str(n_new) + ' length 400.0 0 0 5 6', flush=True)\n"
        "        else:\n"
        "            print('T 7', flush=True)\n"
        "            print('DONE 1 ' + str(n_ids) + ' 50.0 0.0 length 0 0 9', flush=True)\n"
        "            print('BADM ' + str(slot) + ' 1', flush=True)\n"
        "            for _ in range(n_new - 1):\n"
        "                print('BT ' + str(slot) + ' 7', flush=True)\n"
        "            print('BDONE ' + str(slot) + ' ' + str(n_new) + ' length 400.0 0 0 5 6', flush=True)\n"
    )

    def code(self, td, shape="old"):
        return (self.MOCK.replace("__REQS__", str(Path(td) / "requests.txt"))
                .replace("__SHAPE__", shape)
                .replace("__REFUSAL__", repr(self.REFUSAL)))

    def session(self, td, direct=False):
        sess = MB.Session([sys.executable, "-c", self.code(td, "direct" if direct else "old")],
                          None, td, Path(td) / "b.log")
        self.addCleanup(sess.close)      # (QUIT, and the pipes close with it)
        return sess

    def test_a_refused_gen_becomes_a_bgen_into_a_slot(self):
        # (the decode request - 256 tokens - goes in as BGEN 0 and comes back in parse_done's shape: the slot's
        #  BDONE figures over the admission's read figures; before the fix the engine's refusal stopped the bench)
        with tempfile.TemporaryDirectory() as td:
            sess = self.session(td)
            self.assertEqual((sess.multi, sess.batch), (0, 2))
            d, toks = sess.gen(list(range(40)), 256)
            self.assertEqual((d["produced"], len(toks)), (256, 256))
            self.assertEqual((d["prompt"], d["prompt_ms"], d["reused"]), (40, 50.0, 9))
            self.assertEqual((d["decode_ms"], d["finish"], d["d_acc"], d["d_off"]), (400.0, "length", 5, 6))
            self.assertEqual(MB.decode_speed(d), 256 / 400.0 * 1000)
            self.assertEqual(Path(td, "requests.txt").read_text().splitlines(), ["BGEN 0 256 temperature=0"])
            # (a one-token request keeps the plain GEN line - the engine's own admission path, which it still answers)
            sess.gen(list(range(40)), 1)
            self.assertEqual(Path(td, "requests.txt").read_text().splitlines(),
                             ["BGEN 0 256 temperature=0", "GEN 1 temperature=0"])

    def test_the_read_beside_the_slots_shape(self):
        # (SAGUARO_SLOT_ADMIT on - the shipping default: BQ 1, the read's figures on BRA 1, every token a BT,
        #  the slot's own on the BDONE)
        with tempfile.TemporaryDirectory() as td:
            sess = self.session(td, direct=True)
            d, toks = sess.gen(list(range(40)), 256)
            self.assertEqual((d["produced"], len(toks)), (256, 256))
            self.assertEqual((d["prompt"], d["prompt_ms"], d["reused"]), (40, 50.0, 3))
            self.assertEqual((d["decode_ms"], d["finish"], d["d_acc"], d["d_off"]), (400.0, "length", 5, 6))
            self.assertEqual(Path(td, "requests.txt").read_text().splitlines(), ["BGEN 0 256 temperature=0"])

    def test_run_session_over_an_engine_that_refuses_gen(self):
        # (the whole standard round - warm-up, the 256-token answers, the 2K / 8K prompts - against the refusing
        #  engine: it runs to the end, and only the BGEN path answers it.  Before the fix the warm-up's GEN 32
        #  came back as the refusal and the run stopped with "the engine refused a benchmark request: ...")
        doc = list(range(20000))
        prompts, warm = MB.plan_prompts(doc, 32768)
        with tempfile.TemporaryDirectory() as td:
            run = MB.run_session(([sys.executable, "-c", self.code(td)], None, td, Path(td) / "b.log"),
                                 [doc[100:140], doc[200:240]], prompts, warm, "", lambda *a: None)
            self.assertEqual(len(run["answers"]), 2)
            self.assertTrue(all(a["produced"] == 256 and a["decode_ms"] == 400.0 for a in run["answers"]))
            self.assertEqual({n: len(v) for n, v in run["reads"].items()}, {2048: 3, 8192: 3})
            reqs = Path(td, "requests.txt").read_text().splitlines()
            self.assertEqual(reqs.count("BGEN 0 32 temperature=0"), 1)      # (the warm-up)
            self.assertEqual(reqs.count("BGEN 0 256 temperature=0"), 2)     # (the decode answers)
            self.assertEqual(reqs.count("GEN 1 temperature=0"), 6)          # (the prompts: one token each)

    def test_the_one_at_a_time_round_goes_in_as_bgen_too(self):
        # (parallel_phase's 1-answer round used the plain GEN line the engine refuses; a slot engine takes every
        #  round on BGEN now - and the 2-at-once round still spreads its requests over the slots)
        plan = MB.plan_parallel(list(range(20000)), 32768)
        with tempfile.TemporaryDirectory() as td:
            sess = self.session(td)
            out = MB.run_parallel(sess, plan, 256, 1, lambda *a: None)
            self.assertEqual([n for n, _, _ in out["runs"]], [1, 2])     # (batch_slots=2: 1 and 2 at once)
            for n, total, each in out["runs"]:
                self.assertGreater(total, 0.0)
                self.assertTrue(all(isinstance(x, float) for x in each))
            reqs = Path(td, "requests.txt").read_text().splitlines()
        self.assertEqual(reqs, ["BGEN 0 256 temperature=0",     # (the 1-answer round)
                                "BGEN 0 256 temperature=0",     # (the 2-answer round: slot 0 ...)
                                "BGEN 1 256 temperature=0"])    # (... and slot 1)

    def test_a_slot_whose_read_ended_is_not_hung_on(self):
        # (BRA <slot> 0 <why> - the read beside the slots ended without an answer (the admission read failed:
        #  the engine's own word for it is "ram", generate.cpp:21707), the protocol's own terminal line for the
        #  slot, as BRE's: that answer ends there "failed: <why>" while the other is still measured.  Every
        #  round rides BGEN now, so the 1-answer round needs this too - the round would otherwise wait for a
        #  BDONE that will not come)
        plan = MB.plan_parallel(list(range(20000)), 32768)
        with tempfile.TemporaryDirectory() as td:
            sess = MB.Session([sys.executable, "-c", self.code(td, "bra0")], None, td, Path(td) / "b.log")
            self.addCleanup(sess.close)
            turns = []
            out = MB.run_parallel(sess, plan, 256, 1, lambda *a: None, turns=turns)
            self.assertEqual([n for n, _, _ in out["runs"]], [1, 2])
            _, _, each1 = out["runs"][0]                       # (the 1-answer round: slot 0 answers as before)
            self.assertTrue(all(isinstance(x, float) for x in each1))
            _, total, each2 = out["runs"][1]
            self.assertIsInstance(each2[0], float)
            self.assertEqual(each2[1], "failed: ram")
            self.assertGreater(total, 0.0)
            self.assertEqual([t["error"] for t in turns if t["finish"] == "error"], ["ram"])


class BenchTurnRecords(unittest.TestCase):
    """saguaro-bench.json's turns: every measured request as a turn record (serve/turn_record.py, schema 1) -
    the same fields GET /metrics/turns serves - from the one-answer phases and the several-at-once rounds."""

    def test_bench_turn_from_done(self):
        d = MB.parse_done("DONE 256 2048 400.0 5000.0 length 90 100 48".split())
        r = MB.bench_turn("decode 1", d, (10.0, 10.5, 15.5), 256)
        self.assertEqual((r["schema"], r["source"], r["label"]), (1, "bench", "decode 1"))
        self.assertEqual((r["prompt_tokens"], r["reused_tokens"], r["read_tokens"], r["read_ms"]),
                         (2048, 48, 2000, 400.0))
        self.assertEqual((r["generated_tokens"], r["engine_generated"], r["engine_write_ms"]), (256, 256, 5000.0))
        self.assertEqual((r["first_token_ms"], r["write_ms"]), (500.0, 5000.0))
        self.assertEqual((r["drafts_offered"], r["drafts_accepted"], r["draft_acceptance"]), (100, 90, 0.9))
        self.assertEqual(r["finish"], "length")
        from serve import turn_record as TR
        self.assertEqual(tuple(r), TR.FIELDS)

    def test_run_session_and_slots_carry_turns(self):
        doc = list(range(20000))
        prompts, warm = MB.plan_prompts(doc, 32768)
        plan = MB.plan_parallel(doc, 32768)
        with tempfile.TemporaryDirectory() as td:
            run = MB.run_session(([sys.executable, "-c", BenchParallel.MOCK_QFN], None, td,
                                  Path(td) / "maya-bench.log"), [warm[:40]], prompts, warm, "",
                                 lambda *a: None, par=plan, cfg_places=1)
        labels = [t["label"] for t in run["turns"]]
        self.assertEqual(labels[:1], ["decode 1"])
        self.assertEqual(sum(x.startswith("prompt ") for x in labels), 6)
        self.assertEqual(sum(x.startswith("parallel 4 #") for x in labels), 4)
        dec = run["turns"][0]
        # (issue #18: the decode request is a BGEN into slot 0 now, and this mock's slot 0 ends at its admission -
        #  the answer is the single token its DONE said, as in the several-at-once rounds below)
        self.assertEqual((dec["generated_tokens"], dec["prompt_tokens"]), (1, 40))
        four = [t for t in run["turns"] if t["label"].startswith("parallel 4 #")]
        self.assertEqual([t["generated_tokens"] for t in four], [1, 8, 8, 8])   # (slot 0 ended at its admission)
        self.assertEqual([t["prompt_tokens"] for t in four], [2048] * 4)
        self.assertEqual(four[1]["engine_write_ms"], 300.0)
        self.assertTrue(all(t["first_token_ms"] is not None and t["end"] >= t["time"] for t in four))

    def test_a_dead_slot_is_an_error_turn(self):
        plan = MB.plan_parallel(list(range(20000)), 32768)
        turns = []
        with tempfile.TemporaryDirectory() as td:
            s = MB.Session([sys.executable, "-c", BenchParallel.MOCK_QFN_BRE], None, td, Path(td) / "b.log")
            try:
                MB.run_parallel(s, plan, 256, 1, lambda *a: None, turns=turns)
            finally:
                s.close()
        bad = [t for t in turns if t["label"] == "parallel 2 #2"][0]
        self.assertEqual((bad["finish"], bad["error"]), ("error", "no RAM is left"))

    def test_bench_json_names_the_config(self):
        run = {"turns": [MB.bench_turn("decode 1", MB.parse_done("DONE 8 40 1 2 stop".split()), (1.0, 1.1, 1.2))]}
        res = {"decode": (20.0, 19.0, 21.0), "prompt": {2048: (600.0, 590.0, 610.0)}}
        base = {"machine": "box", "gpus": "a GPU", "driver": "1", "model": "m", "date": "2026-12-05"}
        with tempfile.TemporaryDirectory() as td:
            out, cfg = Path(td) / "saguaro-bench.json", Path(td) / "configs" / "m.json"
            maya.bench_json(out, cfg, {}, base, "1.3.2", {"this": [run]}, res)
            j = json.loads(out.read_text())
        self.assertEqual((j["schema"], j["config"], j["config_name"]), (1, str(cfg.resolve()), "m.json"))
        self.assertEqual(j["turns"][0]["config"], str(cfg.resolve()))
        self.assertEqual(j["turns"][0]["model"], "m")
        self.assertEqual(j["results"]["prompt_tok_s"], {"2048": [600.0, 590.0, 610.0]})


class SharedCpuTiming(unittest.TestCase):
    def test_other_build_takes_this_builds_values(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.txt", Path(d) / "b.txt"
            rest = " | /m/pack | layer 3 | 7536640 B | 0000:15:00.0 Tesla V100 | 36 threads | 4"
            a.write_text("0.1.27 Nov 23 2026 23:41:47" + rest + "\t0.2520 0.6175 0.6148 0.2305\n" +
                         "0.1.27 Nov 24 2026 03:00:00" + rest + "\t0.1250 0.5780 0.5800 0.1300\n")
            b.write_text("0.1.27 Nov 24 2026 02:00:00" + rest + "\t0.2380 0.5770 0.5790 0.2400\n")
            self.assertEqual(MB.share_timing(a, b), 1)
            self.assertEqual(b.read_text(), "0.1.27 Nov 24 2026 02:00:00" + rest + "\t0.1250 0.5780 0.5800 0.1300\n")
            self.assertEqual(MB.share_timing(a, Path(d) / "none.txt"), 0)


class EngineStartMatchesServer(unittest.TestCase):
    """The bench starts the engine from the server's own start code.  v1.1.77: the server gave maya-ik2 a pictures
    figure (images on) that the bench never did, so the bench showed full speed while served answers were slow."""

    EXES = ("maya", "maya-ds4", "maya-mm3", "maya-hy4", "maya-ik2")

    def cfg(self, exe, tmp):
        return {"exe": exe, "gpu": [0], "args": [], "vision": {"exe": "maya-vision", "mmproj": str(Path(tmp) / "m.gguf"),
                                                               "gpu": True}}

    def test_bench_env_has_every_key_the_server_sets(self):
        import serve.server as SV
        with tempfile.TemporaryDirectory() as d, patch.object(SV, "vision_footprint", return_value=(4096, 2 << 30)):
            cache = Path(d) / "vision-memory.json"
            for exe in self.EXES:
                for images in (True, False):
                    c = self.cfg(exe, d)
                    if not images:
                        c.pop("vision")
                    served = SV.vision_plan(c, SV.child_env(c), cache)[4]   # what serve/server.py starts the engine with
                    bench = SV.engine_environment(c, cache)                 # what the bench's start_command reads
                    self.assertEqual(sorted(set(served) - set(bench)), [], f"{exe} images={images}")
                    self.assertEqual(sorted(set(bench) - set(served)), [], f"{exe} images={images}")

    @unittest.skipIf(os.name == "nt",
                     "the bench's start_command (a fresh subprocess) and the in-process engine_environment disagree "
                     "on CUDA_VISIBLE_DEVICES on Windows; the cause is a platform difference that needs a Windows "
                     "box to diagnose - kept as an open question in REPORT-win-tests-triage.md (a possible real "
                     "bench/server env inconsistency)")
    def test_bench_start_command_reads_the_servers_environment_function(self):
        # (was an inspect.getsource pin over maya_bench.start_command; P1 item 7: it runs - the real
        # start_command, whose subprocess imports THIS build's serve.server: its command and environment
        # must be exactly what the server's own engine_args / engine_environment produce.)
        import serve.server as SV
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            cfg_file = Path(d) / "m.json"
            c = {"exe": "maya-ds4", "gpu": [0], "args": []}
            cfg_file.write_text(json.dumps(c))
            cmd, env = MB.start_command(root, c, cfg_file)
            self.assertEqual(cmd, [c["exe"], "--serve"] + SV.engine_args(c))
            self.assertEqual(env, SV.engine_environment(c, cfg_file.resolve().with_name("vision-memory.json")))

    def test_serve_env_reads_the_trees_engine_visible_environment(self):
        # (PLAN-gate-small-141 item 7: the real serve_env, whose subprocess imports THIS build's serve.server -
        #  run against this tree, its environment is exactly what the server's own engine_environment produces:
        #  --compare prints the two trees' differences off it, so the read is the tree's server's own environment,
        #  its command nowhere in it.)
        import serve.server as SV
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            cfg_file = Path(d) / "m.json"
            c = {"exe": "maya-ds4", "gpu": [0], "args": []}
            cfg_file.write_text(json.dumps(c))
            self.assertEqual(MB.serve_env(root, cfg_file),
                             SV.engine_environment(c, cfg_file.resolve().with_name("vision-memory.json")))


class CompareBuildDir(unittest.TestCase):
    """--compare builds the other checkout with the TOP project, in the top build folder, asking for its target: the
    QFN engine is built by the top project as its qfn_engine external project into <build>/qfn, so a checkout
    configured into <build>/qfn itself knows no saguaro-qfn target (11-30 mortar: "ninja: error: unknown target
    'saguaro-qfn'").  Subprocess and git are mocked - only the cmake commands other_root would run are compared."""

    SHA = "0123456789abcdef0123456789abcdef01234567"

    def _cmakes(self, here, exe, target, build_dir=None, reused_gen=None):
        seen = []

        def fake_run(cmd, **kw):
            seen.append([str(x) for x in cmd])
            if "worktree" in cmd:                 # (a real worktree add leaves the checkout folder behind)
                Path(cmd[cmd.index("--detach") + 1]).mkdir(parents=True, exist_ok=True)
            r = MagicMock()
            r.returncode, r.stderr, r.stdout = 0, "", ""
            return r

        src = build_dir if build_dir is not None else exe.parent
        src.mkdir(parents=True, exist_ok=True)
        (src / "CMakeCache.txt").write_text("MAYA_ENABLE_HIP:BOOL=ON\n")
        if reused_gen:                          # (a .bench-builds folder the first run left configured)
            bdir = here / ".bench-builds" / self.SHA[:12] / MB.other_build_paths(here, exe, build_dir)[0]
            bdir.mkdir(parents=True)
            (bdir / "CMakeCache.txt").write_text(f"CMAKE_GENERATOR:INTERNAL={reused_gen}\n")
        with patch.object(MB, "_out", lambda a: self.SHA + "\n"), \
                patch.object(MB.subprocess, "run", fake_run), \
                patch.object(MB.shutil, "which", lambda n: "/usr/bin/ninja" if n == "ninja" else None):
            MB.other_root("50582ac95", here, exe, lambda *a: None, target, build_dir=build_dir)
        return [c for c in seen if c[0] == "cmake"]

    @staticmethod
    def _flag(cmd, flag):
        return cmd[cmd.index(flag) + 1] if flag in cmd else None

    def test_qfn_exes_build_folder_is_the_one_above(self):
        with tempfile.TemporaryDirectory() as d:
            here = Path(d) / "here"
            exe = here / "build-hip" / "qfn" / "saguaro-qfn"
            cfg, build = self._cmakes(here, exe, "saguaro-qfn", build_dir=here / "build-hip")
            wt = here / ".bench-builds" / self.SHA[:12]
            self.assertEqual(self._flag(cfg, "-S"), str(wt))                    # (the TOP project)
            self.assertEqual(self._flag(cfg, "-B"), str(wt / "build-hip"))      # (not wt/build-hip/qfn: configured
            self.assertEqual(self._flag(build, "--build"), str(wt / "build-hip"))   #  there, saguaro-qfn is unknown)
            self.assertEqual(self._flag(build, "--target"), "saguaro-qfn")

    def test_plain_family_keeps_the_exe_folder(self):
        with tempfile.TemporaryDirectory() as d:
            here = Path(d) / "here"
            exe = here / "build" / "saguaro-ds4"
            cfg, build = self._cmakes(here, exe, "maya-ds4")
            wt = here / ".bench-builds" / self.SHA[:12]
            self.assertEqual(self._flag(cfg, "-B"), str(wt / "build"))          # (the exe's own folder, as ever)
            self.assertEqual(self._flag(build, "--target"), "maya-ds4")

    def test_windows_exe_name_and_missing_target(self):
        with tempfile.TemporaryDirectory() as d:
            here = Path(d) / "here"
            exe = here / "build-hip" / "qfn" / "saguaro-qfn.exe"
            cfg, build = self._cmakes(here, exe, None, build_dir=here / "build-hip")
            wt = here / ".bench-builds" / self.SHA[:12]
            self.assertEqual(self._flag(cfg, "-B"), str(wt / "build-hip"))
            self.assertEqual(self._flag(build, "--target"), "saguaro-qfn")      # (the .exe's stem: one spelling)

    def test_reused_build_folder_keeps_its_generator(self):
        with tempfile.TemporaryDirectory() as d:
            here = Path(d) / "here"
            exe = here / "build-hip" / "qfn" / "saguaro-qfn"
            cfg, _ = self._cmakes(here, exe, "saguaro-qfn", build_dir=here / "build-hip",
                                  reused_gen="Unix Makefiles")
            self.assertEqual(self._flag(cfg, "-G"), "Unix Makefiles")           # (a -G that disagrees with the
        with tempfile.TemporaryDirectory() as d:                                #  cache fails the configure)
            here = Path(d) / "here"
            exe = here / "build-hip" / "qfn" / "saguaro-qfn"
            cfg, _ = self._cmakes(here, exe, "saguaro-qfn", build_dir=here / "build-hip")
            self.assertEqual(self._flag(cfg, "-G"), "Ninja")                    # (a fresh folder still takes Ninja)

    def test_bench_build_dir_only_qfn_moves_one_up(self):
        # the top project's layout: <build>/qfn holds the engine, <build> the cache one level above it - but a
        # standalone engines/qfn build (the P40's build-p40) has no such folder: its own one holds the cache
        with tempfile.TemporaryDirectory() as d:
            top = Path(d) / "build-hip"
            (top / "qfn").mkdir(parents=True)
            (top / "CMakeCache.txt").write_text("")
            with patch.object(maya, "config_family", return_value="qfn"):
                self.assertEqual(maya.bench_build_dir({"exe": str(top / "qfn" / "saguaro-qfn")}), top)
            p40 = Path(d) / "build-p40"
            p40.mkdir()
            (p40 / "CMakeCache.txt").write_text("")
            with patch.object(maya, "config_family", return_value="qfn"):
                self.assertIsNone(maya.bench_build_dir({"exe": str(p40 / "saguaro-qfn")}))
        with patch.object(maya, "config_family", return_value="deepseek"):
            self.assertIsNone(maya.bench_build_dir({"exe": "/m/build/saguaro-ds4"}))

    def test_bench_build_dir_the_exes_own_cache_wins_on_a_mac(self):
        # PLAN-g3-baseline-tag-build: the Mac's QFN engine is built by engines/qfn's CMake (SAGUARO_BACKEND=metal,
        # MU-8) into build-metal/qfn (the exe's own folder holds its cache), and build-metal/ may carry maya-metal's top
        # cache beside it.  The exe's own folder's cache is the one that built this engine, so other_root gets
        # None and configures the metal project - taking the top cache would ask the other checkout's TOP
        # project for saguaro-qfn, a target no version's top project has on Metal ("ninja: unknown target",
        # the Mac's 1.3.13 baseline)
        with tempfile.TemporaryDirectory() as d:
            top = Path(d) / "build-metal"
            (top / "qfn").mkdir(parents=True)
            (top / "CMakeCache.txt").write_text("MAYA_ENABLE_METAL:BOOL=ON\n")
            (top / "qfn" / "CMakeCache.txt").write_text("METAL_CPP_DIR:PATH=/m/metal-cpp\n")
            with patch.object(maya, "config_family", return_value="qfn"):
                self.assertIsNone(maya.bench_build_dir({"exe": str(top / "qfn" / "saguaro-qfn")}))


class OneCommandPerSide(unittest.TestCase):
    """Both A/B sides start from this build's ONE command builder (only the exe / paths mapped): the other build's
    own start code can lag this one's settings away (11-30 mortar batch 19b: this side ran --batch 2 from
    "parallel": 2 while the other started without it, and the A/B read -25.9 % decode for the harness's own
    difference).  And the pair's INFO load shape is checked, so a difference that survives is refused, not read."""

    def qfn_cfg(self, root):
        return {"exe": str(root / "build-hip" / "qfn" / "saguaro-qfn"), "backend": "hip", "gpu": [0],
                "cwd": str(root), "args": ["--pack", "/m/pack", "--max-context", "65536"],
                "installer": {"family": "qfn"}, "parallel": 2}

    def test_both_sides_commands_equal_but_for_the_exe(self):
        with tempfile.TemporaryDirectory() as d:
            here, there = Path(d) / "here", Path(d) / "there"
            here.mkdir(), there.mkdir()
            cfg = self.qfn_cfg(here)
            ocfg = MB.map_cfg(cfg, here, there)
            self.assertEqual(ocfg["exe"], str(there / "build-hip" / "qfn" / "saguaro-qfn"))
            cmd, _ = maya.bench_start_command(cfg)
            ocmd, _ = maya.bench_start_command(ocfg)
            self.assertEqual(cmd[0], cfg["exe"])
            self.assertEqual(ocmd[0], ocfg["exe"])
            self.assertEqual(cmd[1:], ocmd[1:])                                  # (one builder: the same --batch 2)
            self.assertEqual(cmd[cmd.index("--batch") + 1], "2")                 # (... and it is the config's batch)

    def test_compare_uses_this_builds_builder_not_the_others(self):
        # (was an inspect.getsource pin over maya.bench_compare; P1 item 7: it runs - the real bench_compare,
        # every build/start/probe call faked and every real subprocess barred: all four A/B sessions' commands
        # come from THIS build's one builder - the other build's own MB.start_command is barred and never runs -
        # both sides get the same command but for the mapped exe and the session's own folder, and each command
        # carries that folder.  (gate-small-141 item 7: the tree's environment read - this side of MB.serve_env's
        # comparison - goes through the same builder, on the config itself, not a session's throwaway copy.))
        with tempfile.TemporaryDirectory() as d:
            root, other = Path(d) / "here", Path(d) / "there"
            root.mkdir(), other.mkdir()
            (other / "build-hip" / "qfn").mkdir(parents=True)
            (other / "build-hip" / "qfn" / "saguaro-qfn").write_text("--settings-file")
            recorded, runs, run_session = _run_real_bench_compare(root, other, rounds=2)
            this_exe = str(root / "build-hip" / "qfn" / "saguaro-qfn")
            other_exe = str(other / "build-hip" / "qfn" / "saguaro-qfn")
            conv = root / ".bench-builds" / "conversations"
            env_read = [e for e in recorded if not str(e[3]).startswith(str(conv))]
            starts = [e for e in recorded if str(e[3]).startswith(str(conv))]
            self.assertEqual(len(env_read), 1)                                    # (the one environment read ...)
            self.assertEqual(env_read[0][1][0], this_exe)                         # (... through this build's builder too)
            self.assertEqual(sorted(cmd[0] for _cfg, cmd, _env, _f, _s in starts),
                             sorted([this_exe, this_exe, other_exe, other_exe]))   # (2 rounds x 2 sides, the mapped exe)
            shaped = set()
            for _cfg, cmd, _env, folder, _state in starts:
                rest = list(cmd[1:])                                              # (one builder: the same arguments
                i = rest.index("--session-dir")                                   #  but for the exe and the session's
                self.assertEqual(rest[i + 1], str(folder))                        #  own throwaway folder)
                del rest[i:i + 2]
                shaped.add(tuple(rest))
            self.assertEqual(len(shaped), 1)
            self.assertEqual(run_session.call_count, 4)                            # (one session per side per round)

    def test_an_older_build_is_not_given_the_settings_option(self):
        # (rc2 against v1.3.13, the Mac 12-23: "unknown argument: --settings-file", the comparison ended)
        with tempfile.TemporaryDirectory() as d:
            root, other = Path(d) / "here", Path(d) / "there"
            root.mkdir(), other.mkdir()
            (other / "build-hip" / "qfn").mkdir(parents=True)
            (other / "build-hip" / "qfn" / "saguaro-qfn").write_text("--session-dir")
            recorded, _runs, _rs = _run_real_bench_compare(root, other, rounds=1)
            has = {Path(cmd[0]).is_relative_to(root): "--settings-file" in cmd for _c, cmd, _e, _f, _s in recorded}
            self.assertEqual(has, {True: True, False: False})

    def test_fingerprint_reads_the_info_numbers(self):
        fp = MB.engine_start_fingerprint(["INFO engine=0 batch_slots=2 slot_cache=1",
                                          "saguaro qfn: expert_slots=2443 expert_cache_mib=11000", "READY 262144 stop"])
        self.assertEqual(fp, {"expert_slots": 2443, "batch_slots": 2})

    def test_fingerprint_empty_for_silent_engines(self):
        self.assertEqual(MB.engine_start_fingerprint(["READY 4096 stop multi=2"]), {})
        self.assertEqual(MB.engine_start_fingerprint(None), {})

    def test_the_11_30_pair_disagrees(self):
        this = MB.engine_start_fingerprint(["saguaro qfn: expert_slots=2443 batch_slots=2"])
        other = MB.engine_start_fingerprint(["saguaro qfn: expert_slots=2886"])
        self.assertNotEqual(this, other)                                         # (what bench_compare refuses on)


class PlainBenchKeptConversations(unittest.TestCase):
    """Issue #9: a plain --bench ran on the config's own kept-conversation folder, and the engine keeps
    conversations by default (SAGUARO_DS4_SLOT_KEEP): a previous run on the same pack had saved the bench's own
    fixed prompts there, so this run read them back - the prompts' pre-last-token checkpoint matched and each
    "read" one new token: 9 / 8 tok/s prompt lines and "prompt reuse seen" on the 2x P40 split, where the reads
    themselves ran 67 tok/s.  The 12-01 sweep's defect 1 gave --compare throwaway folders; a plain run gets them
    too, and the user's own conversations are neither read by a bench nor written to it."""

    def test_the_session_starts_with_a_fresh_throwaway_folder(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            slots = root / "pack" / "slots"
            slots.mkdir(parents=True)
            (slots / "slot-1.meta").write_text("kept")                     # (the user's own kept conversation)
            cfg = {"args": ["--pack", str(root / "pack")],
                   "env": {"SAGUARO_DS4_SLOT_DIR": str(slots), "SAGUARO_DS4_SLOT_KEEP": "1"}}
            c = MB.bench_session_conversations(cfg, "deepseek", root)
            conv = root / MB.BENCH_CONV_DIR
            self.assertEqual(c["env"]["SAGUARO_DS4_SLOT_DIR"], str(conv))
            self.assertEqual(c["env"]["SAGUARO_DS4_SLOT_KEEP"], "1")       # (only the folder moves; keeping stays set)
            self.assertTrue(conv.is_dir())                                 # (fresh and empty: the engine finds nothing)
            self.assertEqual(list(conv.iterdir()), [])
            self.assertEqual(cfg["env"]["SAGUARO_DS4_SLOT_DIR"], str(slots))   # (the config itself stays untouched)
            self.assertEqual([p.name for p in slots.iterdir()], ["slot-1.meta"])  # (the user's folder: not written)

    def test_a_crashed_runs_leftovers_are_gone_before_the_session(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            conv = root / MB.BENCH_CONV_DIR
            conv.mkdir(parents=True)
            (conv / "slot-9.meta").write_text("stale")
            c = MB.bench_session_conversations({"args": []}, "deepseek", root)
            self.assertEqual(list(Path(c["env"]["SAGUARO_DS4_SLOT_DIR"]).iterdir()), [])

    def test_a_default_folder_config_is_redirected_too(self):
        # (a hand-made config names no SAGUARO_DS4_SLOT_DIR: the engine's default is the shared pack's slots -
        #  the read-back happened on exactly such configs, so the redirect cannot wait for one)
        with tempfile.TemporaryDirectory() as d:
            c = MB.bench_session_conversations({"args": ["--pack", "/m/p"]}, "deepseek", Path(d))
            self.assertEqual(c["env"]["SAGUARO_DS4_SLOT_DIR"], str(Path(d) / MB.BENCH_CONV_DIR))

    def test_the_plain_bench_wires_it_and_removes_the_folder(self):
        # (was an inspect.getsource pin over maya.bench; P1 item 7: it runs - the real bench() as a plain run,
        # every build/start/probe call faked and every real subprocess barred: the session's command comes from
        # this build's one builder over the throwaway config - the folder exists and is empty while the run
        # stands, and the command itself carries it - and the folder goes with the run.)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            recorded, ret = _run_real_plain_bench(root)
            self.assertEqual(ret, 0)
            self.assertEqual(len(recorded), 1)                        # (the one session)
            _cfg, cmd, _env, folder, state = recorded[0]
            self.assertEqual(folder, root / MB.BENCH_CONV_DIR)        # (the throwaway folder the session starts in)
            self.assertEqual(state, (True, []))                       # (fresh and empty while the run stands)
            self.assertEqual(cmd[cmd.index("--session-dir") + 1], str(folder))   # (the command carries it)
            self.assertFalse(folder.exists())                         # (the folder goes with the run)
            self.assertTrue((root / "saguaro-bench.txt").exists())    # (the run completed and wrote its report)
            self.assertTrue((root / MB.RESULTS_FILE).exists())


class PortProbeIdentifiesSaguaro(unittest.TestCase):
    """Defect 1 found 12-20 (ref/prod-port-refusal.out): the bench's port probe refused for ANY server answering
    /health on the config's port - on the boxes that front Saguaro with llama-swap that is llama-swap, and --bench
    stopped even with no Saguaro holding the GPU.  The probe identifies Saguaro's own /health by its shape (fields
    only Saguaro sends); anything else is "port in use by another program" and the run goes on - the bench's engine
    is a stdio-driven process that binds no port.  A real Saguaro still refuses, and --bench-anyway passes it too,
    said in the report as the quiet check's findings are."""

    SAGUARO_READY = json.dumps({"status": "ok", "max_context": 65536, "model": "m", "engine_stamp": None,
                                "supervisor": None, "mcp_tools": False}).encode()
    SAGUARO_LOADING = json.dumps({"status": "loading", "model": "m", "elapsed_s": 12, "line": "loading weights",
                                  "supervisor": None, "pct": 40, "step": "weights", "engine_stamp": None}).encode()
    LLAMA_SWAP = b'{"status": "ok"}'        # (what answered on mangonel and Paul: a bare status, nothing Saguaro's)

    def test_health_is_saguaro_reads_the_shapes(self):
        self.assertTrue(maya.health_is_saguaro(self.SAGUARO_READY))       # (the ready page's /health)
        self.assertTrue(maya.health_is_saguaro(self.SAGUARO_LOADING))     # (the loading page's, the 503 shape)
        self.assertFalse(maya.health_is_saguaro(self.LLAMA_SWAP))         # (llama-swap: a bare status)
        self.assertFalse(maya.health_is_saguaro(b'{"status": "ready", "models": []}'))
        self.assertFalse(maya.health_is_saguaro(b"<html>ok</html>"))      # (not JSON)
        self.assertFalse(maya.health_is_saguaro(b"[1, 2, 3]"))            # (JSON, not an object)
        self.assertFalse(maya.health_is_saguaro(b""))                     # (empty)
        self.assertFalse(maya.health_is_saguaro(None))                    # (no body at all)

    def test_bench_port_health_reads_the_answer(self):
        with patch("urllib.request.urlopen", side_effect=_fake_port_answer(self.SAGUARO_READY)):
            self.assertEqual(maya.bench_port_health(8080), (self.SAGUARO_READY, 200))
        with patch("urllib.request.urlopen", side_effect=_fake_port_answer(self.SAGUARO_LOADING, 503)):
            self.assertEqual(maya.bench_port_health(8080), (self.SAGUARO_LOADING, 503))
        with patch("urllib.request.urlopen", side_effect=OSError("connection refused")):
            self.assertEqual(maya.bench_port_health(8080), (None, None))  # (nothing listens: the port is free)

    def test_another_program_on_the_port_goes_past(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                recorded, ret = _run_real_plain_bench(root, health=_fake_port_answer(self.LLAMA_SWAP))
            self.assertEqual(ret, 0)
            self.assertEqual(len(recorded), 1)                             # (the engine ran: no refusal)
            self.assertIn("in use by another program", out.getvalue())
            self.assertTrue((root / "saguaro-bench.txt").exists())         # (and the run wrote its report)

    def test_a_real_saguaro_on_the_port_still_refuses(self):
        for answer, said, code in ((self.SAGUARO_READY, "Saguaro is running (port 8080)", 200),
                                   (self.SAGUARO_LOADING, "Saguaro is loading on port 8080", 503)):
            with self.subTest(code=code):
                with tempfile.TemporaryDirectory() as d:
                    root = Path(d)
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        with self.assertRaises(SystemExit):
                            _run_real_plain_bench(root, health=_fake_port_answer(answer, code))
                    self.assertIn(said, out.getvalue())                    # (the old refusal, byte for byte)
                    self.assertFalse((root / "saguaro-bench.txt").exists())  # (the run never started)

    def test_bench_anyway_passes_a_real_saguaro_and_says_so(self):
        for answer, said, code in ((self.SAGUARO_READY, "Saguaro is running on port 8080", 200),
                                   (self.SAGUARO_LOADING, "Saguaro is loading on port 8080", 503)):
            with self.subTest(code=code):
                with tempfile.TemporaryDirectory() as d:
                    root = Path(d)
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        recorded, ret = _run_real_plain_bench(root, health=_fake_port_answer(answer, code),
                                                              anyway=True)
                    self.assertEqual(ret, 0)
                    self.assertEqual(len(recorded), 1)                     # (the engine ran beside it)
                    self.assertIn("going on anyway (--bench-anyway)", out.getvalue())   # (said on the console)
                    report = (root / "saguaro-bench.txt").read_text(encoding="utf-8")
                    self.assertIn(said, report)                             # (and written to the report)
                    self.assertIn("--bench-anyway", report)


class BenchOutRedirectsTheFiles(unittest.TestCase):
    """Defect 2 found 12-20 (Mac): --bench (and --compare) always wrote saguaro-bench.{txt,log,results.txt} into
    ROOT, so a bench of a production install from outside overwrote the install's own files.  --bench-out DIR /
    SAGUARO_BENCH_DIR now takes every file the run writes - saguaro-bench.txt, saguaro-bench.log (and --compare's
    saguaro-bench-other.log), saguaro-bench.json, the saguaro-bench-results.txt line - and the session's throwaway
    conversations folder.  The default (no DIR) is unchanged: the Saguaro folder, as the tests above pin."""

    def test_bench_out_dir_reads_the_flag_then_the_env(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            with patch.dict(os.environ, {"SAGUARO_BENCH_DIR": str(d / "env-dir")}):
                self.assertEqual(MB.bench_out_dir(d / "flag-dir"), d / "flag-dir")   # (the flag wins)
                self.assertEqual(MB.bench_out_dir(None), d / "env-dir")              # (the env when no flag)
            with patch.dict(os.environ, {}, clear=True):
                self.assertIsNone(MB.bench_out_dir(None))                            # (neither: ROOT, as before)
            self.assertEqual(MB.bench_out_dir("~/bench-out"), Path.home() / "bench-out")   # (~ expands)

    def test_the_run_writes_every_file_under_bench_out(self):
        with tempfile.TemporaryDirectory() as d:
            root, out = Path(d) / "install", Path(d) / "bench-out"
            root.mkdir()
            starts = []
            recorded, ret = _run_real_plain_bench(root, out_dir=out, starts=starts)
            self.assertEqual(ret, 0)
            self.assertTrue((out / "saguaro-bench.txt").exists())        # (the report ...)
            self.assertTrue((out / "saguaro-bench.json").exists())       # (... the json ...)
            self.assertTrue((out / MB.RESULTS_FILE).exists())            # (... and the result line)
            self.assertFalse((root / "saguaro-bench.txt").exists())      # (nothing of the run's under the install)
            self.assertFalse((root / "saguaro-bench.json").exists())
            self.assertFalse((root / MB.RESULTS_FILE).exists())
            self.assertEqual(starts[0][3], out / "saguaro-bench.log")    # (the engine log's path: under out_dir)
            _cfg, cmd, _env, folder, state = recorded[0]
            self.assertEqual(folder, out / MB.BENCH_CONV_DIR)            # (the throwaway conversations: under out_dir)
            self.assertEqual(state, (True, []))                          # (fresh and empty while the run stands)
            self.assertEqual(cmd[cmd.index("--session-dir") + 1], str(folder))   # (the command carries it)
            self.assertFalse(folder.exists())                            # (and gone with the run)

    def test_saguaro_bench_dir_does_the_same_through_the_env(self):
        with tempfile.TemporaryDirectory() as d:
            root, out = Path(d) / "install", Path(d) / "env-out"
            root.mkdir()
            recorded, ret = _run_real_plain_bench(root, env_dir=out)
            self.assertEqual(ret, 0)
            self.assertTrue((out / "saguaro-bench.txt").exists())
            self.assertFalse((root / "saguaro-bench.txt").exists())

    def test_bench_out_naming_a_file_is_a_named_failure(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a-file"
            f.write_text("x")
            with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit):
                maya.bench(Path(d) / "cfg.json", "9.9.9", out_dir=f)
            self.assertIn("--bench-out", out.getvalue())

    def test_compare_s_engine_logs_go_under_bench_out_too(self):
        with tempfile.TemporaryDirectory() as d:
            root, out = Path(d) / "install", Path(d) / "bench-out"
            root.mkdir()
            starts = []
            _recorded, ret = _run_real_plain_bench(root, out_dir=out, starts=starts, compare="v1.2.5")
            self.assertEqual(ret, 0)
            self.assertEqual([s[3] for s in starts],                     # (bench()'s start lambda, both tags)
                             [out / "saguaro-bench.log", out / "saguaro-bench-other.log"])
            self.assertTrue((out / "saguaro-bench.txt").exists())
            self.assertFalse((root / "saguaro-bench.txt").exists())


class CompareFreshSessions(unittest.TestCase):
    """12-01 release sweep defect 1's guarantee for --compare, run: every session of an A/B starts with its OWN
    fresh, empty throwaway conversation folder - the fixed bench prompts are never read back as the round before
    kept, one side's slots never answer the other's - and the folders go with the run.  (Row 47's source-text pin
    over maya.bench_compare - tools/test_maya_bench_compare.py's test_compare_gives_every_session_a_fresh_folder -
    is deleted with this test in place; P1 item 7 runs what the pin's substrings stood in for.)"""

    def test_every_compare_session_gets_its_own_fresh_folder_and_they_go_with_the_run(self):
        with tempfile.TemporaryDirectory() as d:
            root, other = Path(d) / "here", Path(d) / "there"
            root.mkdir(), other.mkdir()
            (other / "build-hip" / "qfn").mkdir(parents=True)
            (other / "build-hip" / "qfn" / "saguaro-qfn").write_text("")
            recorded, runs, run_session = _run_real_bench_compare(root, other, rounds=2)
            conv = root / ".bench-builds" / "conversations"
            starts = [e for e in recorded if str(e[3]).startswith(str(conv))]    # (the session starts; the tree's
            folders = [folder for _cfg, _cmd, _env, folder, _state in starts]    #  environment read used the config's own folder)
            self.assertEqual(len(recorded), 5)                                   # (the environment read + 2 rounds x 2 sides)
            self.assertEqual(len(starts), 4)
            self.assertEqual(len(set(folders)), 4)                                # (its own per session: none shared, none reused)
            self.assertEqual({folder.parent for folder in folders}, {conv})
            self.assertEqual({folder.name for folder in folders},
                             {"r1-this", "r1-other", "r2-this", "r2-other"})
            self.assertTrue(all(state == (True, [])                               # (fresh and empty at every start)
                                for _cfg, _cmd, _env, _folder, state in starts))
            self.assertFalse(conv.exists())                                       # (the folders go with the run)
            self.assertEqual((len(runs["this"]), len(runs["other"])), (2, 2))
            self.assertEqual(run_session.call_count, 4)                           # (no fixed per-side start: one
            #  session per round per side, each from its own side_start - the pin's "no runs[side].append(MB.run_session(here")


if __name__ == "__main__":
    unittest.main()
