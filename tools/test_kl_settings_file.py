"""tools/test_kl_settings_file.py - GitHub #33: a key in a config's "settings" block reaches the engine as
--settings-file <the config's absolute path> - the path, never the values - in every tool that starts it, through
the one builder tools/settings_schema.py's qfn_settings_args (serve/server.py's qfn_settings_args keeps its
ConfigInvalid contract as a thin wrapper over it).  One test per fixed tool: tools/qfn/kl.py and speed.py's
engine_cmd, the calibrate driver's start_qfn_engine and the strata family's own default launcher (the documented
CLI 'calibrate_driver.py strata <config>' - QFN's hardware tuning), saguaro.py's bench_start_command and
tools/maya_bench.py's start_command (the A/B builder's real subprocess, the way test_bench's own runs it).  CPU
only: no engine, no GPU, no nvidia-smi - the starts are command builders (the calibrate driver's StrataEngine is
patched, the strata family's serve.server.StrataEngine and tokenizer are stand-ins, the bench builder's card class
is seeded "other" so nothing probes this box's cards), and the temp files stay under scratch/.

    python -m unittest tools.test_kl_settings_file -v
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools" / "qfn")]
import settings_schema as SS  # noqa: E402
import kl  # noqa: E402  (tools/qfn/kl.py: the KL runner's engine_cmd / cmd_run)
import speed  # noqa: E402  (tools/qfn/speed.py: the speed sweep's engine_cmd)
import maya_bench as MB  # noqa: E402
from calibrate_driver import qfn as CQ  # noqa: E402  (the calibrate driver's QFN family)
from calibrate_driver import strata as CST  # noqa: E402  (the calibrate driver's strata family: QFN's hardware tuning)

SCRATCH = ROOT / "scratch"


def workdir() -> tempfile.TemporaryDirectory:
    """A temp folder under scratch/ (this run's temp files stay in the worktree)."""
    SCRATCH.mkdir(exist_ok=True)
    return tempfile.TemporaryDirectory(dir=str(SCRATCH))


def write_cfg(folder, cfg: dict, name: str = "cfg.json") -> Path:
    p = Path(folder) / name
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


def qfn_cfg(settings: dict | None = None) -> dict:
    """A QFN config like the live ones (./ref/*.json): saguaro-qfn's exe, one card, a pack."""
    cfg = {"exe": "/opt/llm/saguaro/bin/saguaro-qfn", "backend": "hip", "gpu": [0],
           "args": ["--pack", "/packs/qwen3.8"], "tokenizer": "/packs/qwen3.8/tokenizer",
           "model_name": "Qwen3.8-Flash-Next-UD-Q4_K_XL", "installer": {"family": "qfn"}, "parallel": 1}
    if settings is not None:
        cfg["settings"] = settings
    return cfg


class SharedHelper(unittest.TestCase):
    """tools/settings_schema.py's qfn_settings_args - the one implementation every start shares."""

    def test_settings_block_carries_the_absolute_path(self):
        with workdir() as d:
            p = write_cfg(d, qfn_cfg({"memory_mode": "dedicated"}))
            argv = SS.qfn_settings_args(qfn_cfg({"memory_mode": "dedicated"}), p)
        self.assertEqual(argv, ["--settings-file", str(p.resolve())])

    def test_a_relative_path_comes_out_absolute(self):
        argv = SS.qfn_settings_args(qfn_cfg({"memory_mode": "dedicated"}), "configs/x.json")
        self.assertEqual(argv[0], "--settings-file")
        self.assertTrue(os.path.isabs(argv[1]), argv)
        self.assertNotIn("dedicated", " ".join(argv))   # the path, never the values

    def test_a_config_without_the_block_still_carries_the_flag(self):
        with workdir() as d:
            p = write_cfg(d, qfn_cfg())
            self.assertEqual(SS.qfn_settings_args(qfn_cfg(), p), ["--settings-file", str(p.resolve())])

    def test_a_bad_block_raises_settings_error_naming_the_key(self):
        with workdir() as d:
            p = write_cfg(d, qfn_cfg({"no_such_setting": 1}))
            with self.assertRaises(SS.SettingsError) as cm:
                SS.qfn_settings_args(qfn_cfg({"no_such_setting": 1}), p)
        self.assertIn("no_such_setting", str(cm.exception))


class ServerWrapper(unittest.TestCase):
    """serve/server.py's qfn_settings_args keeps its contract over the shared builder (serve/test_settings_load's
    import stands; the refactor is pinned here so the tools suite covers it too)."""

    def test_the_wrapper_returns_what_the_shared_builder_returns(self):
        from serve.server import qfn_settings_args
        with workdir() as d:
            p = write_cfg(d, qfn_cfg({"memory_mode": "dedicated"}))
            for cfg in (qfn_cfg({"memory_mode": "dedicated"}), qfn_cfg()):
                self.assertEqual(qfn_settings_args(cfg, p), SS.qfn_settings_args(cfg, p))

    def test_the_wrapper_stops_a_bad_block_as_config_invalid(self):
        from serve.server import ConfigInvalid, qfn_settings_args
        with workdir() as d:
            p = write_cfg(d, qfn_cfg({"no_such_setting": 1}))
            with self.assertRaises(ConfigInvalid) as cm:
                qfn_settings_args(qfn_cfg({"no_such_setting": 1}), p)
        self.assertTrue(str(cm.exception).startswith("config_invalid: "), str(cm.exception))
        self.assertIn("no_such_setting", str(cm.exception))


class KlEngineCmd(unittest.TestCase):
    """tools/qfn/kl.py - the plan's test: a config with a settings block, the run's command carries
    --settings-file <the config's absolute path>."""

    def test_engine_cmd_carries_settings_file(self):
        with workdir() as d:
            p = write_cfg(d, qfn_cfg({"memory_mode": "dedicated"}))
            cmd = kl.engine_cmd(qfn_cfg({"memory_mode": "dedicated"}), 1024, p)
        self.assertIn("--serve", cmd)
        self.assertIn("--settings-file", cmd)
        self.assertEqual(cmd[cmd.index("--settings-file") + 1], str(p.resolve()))
        self.assertEqual(cmd[-2:], ["--settings-file", str(p.resolve())])   # after the run's own args (--short-read)

    def test_engine_cmd_without_a_path_carries_nothing_new(self):
        cmd = kl.engine_cmd(qfn_cfg({"memory_mode": "dedicated"}), 1024)
        self.assertNotIn("--settings-file", cmd)

    def test_cmd_run_prints_the_flag_and_stops_a_bad_block(self):
        with workdir() as d:
            p = write_cfg(d, qfn_cfg({"memory_mode": "dedicated"}))
            s = write_cfg(d, {"short_read": 1024, "im_end": 248046, "prompts": []}, "set.json")
            out = Path(d) / "run"
            a = types.SimpleNamespace(config=str(p), set=str(s), out=str(out), env=[], pid_file=None,
                                      dry_run=True, only=None, arg=[])
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(kl.cmd_run(a), 0)
            self.assertIn("--settings-file " + str(p.resolve()), buf.getvalue())
            bad = write_cfg(d, qfn_cfg({"no_such_setting": 1}), "bad.json")
            a.config = str(bad)
            with self.assertRaises(SystemExit) as cm:
                kl.cmd_run(a)
        self.assertIn("config_invalid", str(cm.exception))
        self.assertIn("no_such_setting", str(cm.exception))


class SpeedEngineCmd(unittest.TestCase):
    """tools/qfn/speed.py - the speed sweep's start carries the block too."""

    def test_engine_cmd_carries_settings_file(self):
        with workdir() as d:
            p = write_cfg(d, qfn_cfg({"memory_mode": "dedicated"}))
            cmd = speed.engine_cmd(qfn_cfg({"memory_mode": "dedicated"}), p, ["--extra", "1"])
        self.assertEqual(cmd[:3], ["/opt/llm/saguaro/bin/saguaro-qfn", "--serve", "--pack"])
        self.assertEqual(cmd[cmd.index("--settings-file") + 1], str(p.resolve()))
        self.assertEqual(cmd[-2:], ["--extra", "1"])   # the run's extra args stay last


class CalibrateStart(unittest.TestCase):
    """The calibrate driver's start_qfn_engine - the drafter A/B's engine starts carry the block.  The card class
    is seeded "other" (the batch driver's drafting suggestion never probes this box's cards)."""

    def setUp(self):
        from serve import qfn_engine as QE
        patcher = patch.object(QE, "_CARD_CLASS", ["other"])
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_start_carries_settings_file_on_either_side(self):
        with workdir() as d:
            p = write_cfg(d, qfn_cfg({"memory_mode": "dedicated"}))
            cfg = qfn_cfg({"memory_mode": "dedicated"})
            with patch("serve.qfn_engine.StrataEngine") as SE:
                CQ.start_qfn_engine(cfg, p)(cfg)                       # the draft family's side: the config dict
                argv = SE.call_args[0][1]
                self.assertIn("--settings-file", argv)
                self.assertEqual(argv[argv.index("--settings-file") + 1], str(p.resolve()))
                SE.reset_mock()
                CQ.start_qfn_engine(cfg, p)(["--pack", "/p"])          # the strata family's side: the args list
                argv = SE.call_args[0][1]
                self.assertIn("--settings-file", argv)
                SE.reset_mock()
                CQ.start_qfn_engine(cfg)(cfg)                          # no config path: as it always was
                self.assertNotIn("--settings-file", SE.call_args[0][1])

    def test_a_bad_block_stops_the_start(self):
        with workdir() as d:
            p = write_cfg(d, qfn_cfg({"no_such_setting": 1}))
            with patch("serve.qfn_engine.StrataEngine") as SE:
                with self.assertRaises(SS.SettingsError):
                    CQ.start_qfn_engine(qfn_cfg({"no_such_setting": 1}), p)(qfn_cfg({"no_such_setting": 1}))
                SE.assert_not_called()


class StrataDefaultStart(unittest.TestCase):
    """The calibrate driver's strata family - QFN's hardware tuning (the documented CLI
    'python tools/calibrate_driver.py strata <config>' that tools/calibrate.py prints, and setup's
    calibrate_config): when the measurement builds its OWN start_engine, the config's "settings" block rides
    --settings-file too (GitHub #33: without it the tuning sweep measures with the block OFF and writes the
    tuned --pcie-frac / --spec-min-p / --pool-workers in from that measurement).  serve.server.StrataEngine is
    patched and the tokenizer is a stand-in (fixtures under scratch/): CPU only, no engine, no card probe."""

    def setUp(self):
        import strata_tokenizer as ST

        class FakeTokenizer:
            def __init__(self, tokens, merges, token_types=None, **kw):
                self.tokens = tokens

            def encode(self, text, parse_special=False):
                return [1, 2, 3]

        patcher = patch.object(ST, "Tokenizer", FakeTokenizer)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tokenizer(self, folder) -> str:
        """The strata_tokenizer's own file shapes (the Tokenizer itself is patched above)."""
        t = Path(folder) / "tok"
        t.mkdir()
        (t / "vocab.json").write_text('{"hello": 0, "world": 1}', encoding="utf-8")
        (t / "merges.txt").write_text("", encoding="utf-8")
        (t / "token_type.json").write_text("{}", encoding="utf-8")
        return str(t)

    def run_default(self, cfg, config_path, starts) -> dict:
        """strata.run through its own default launcher: every engine start recorded as (exe, argv)."""
        starts.clear()

        class FakeEngine:
            info: dict = {}
            last: dict = {"decode_ms": 0.0}
            proc = None

            def generate(self, ids, max_new, sampling, cancel):
                return iter(())

        def factory(exe, argv, **kw):
            starts.append((exe, argv))
            return FakeEngine()

        with patch("serve.server.StrataEngine", factory):
            return CST.run(cfg, say=lambda *a: None, config_path=config_path)

    def test_the_default_start_carries_settings_file(self):
        with workdir() as d:
            p = write_cfg(d, qfn_cfg({"memory_mode": "dedicated"}))
            cfg = qfn_cfg({"memory_mode": "dedicated"})
            cfg["tokenizer"] = self.tokenizer(d)
            starts = []
            res = self.run_default(cfg, p, starts)
        self.assertEqual(len(starts), 1)                    # (the flat rates keep the product defaults: one start, no worker sweep)
        self.assertEqual(starts[0][0], cfg["exe"])
        argv = starts[0][1]
        self.assertIn("--settings-file", argv)
        self.assertEqual(argv[argv.index("--settings-file") + 1], str(p.resolve()))
        self.assertNotIn("dedicated", " ".join(argv))       # the path, never the values
        self.assertEqual(res["settings"], {})

    def test_without_a_config_path_the_start_is_unchanged(self):
        with workdir() as d:
            cfg = qfn_cfg({"memory_mode": "dedicated"})
            cfg["tokenizer"] = self.tokenizer(d)
            starts = []
            self.run_default(cfg, None, starts)
        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0][1], list(cfg["args"]) + ["--spec-min-p", "0.5"])   # the measured args, as always

    def test_a_bad_block_stops_the_start(self):
        with workdir() as d:
            p = write_cfg(d, qfn_cfg({"no_such_setting": 1}))
            starts = []
            with self.assertRaises(SS.SettingsError):
                self.run_default(qfn_cfg({"no_such_setting": 1}), p, starts)   # (no tokenizer fixture: it stops before the run reads one)
        self.assertEqual(starts, [])


class BenchStartCommand(unittest.TestCase):
    """saguaro.py's bench_start_command - --bench and --compare's one builder carries the block for the qfn
    family (the card class is seeded "other": nothing probes this box's cards)."""

    def test_bench_start_command_carries_settings_file(self):
        import saguaro as maya
        from serve import qfn_engine as QE
        with workdir() as d:
            p = write_cfg(d, qfn_cfg({"memory_mode": "dedicated"}))
            cfg = qfn_cfg({"memory_mode": "dedicated"})
            with patch.object(QE, "_CARD_CLASS", ["other"]):
                cmd, env = maya.bench_start_command(cfg, None, p)
                self.assertIn("--settings-file", cmd)
                self.assertEqual(cmd[cmd.index("--settings-file") + 1], str(p.resolve()))
                cmd2, _ = maya.bench_start_command(cfg, None)          # no config path: as it always was
                self.assertNotIn("--settings-file", cmd2)

    def test_a_bad_block_fails_the_bench(self):
        import saguaro as maya
        from serve import qfn_engine as QE
        with workdir() as d:
            p = write_cfg(d, qfn_cfg({"no_such_setting": 1}))
            with patch.object(QE, "_CARD_CLASS", ["other"]), patch.object(maya, "fail") as F:
                maya.bench_start_command(qfn_cfg({"no_such_setting": 1}), None, p)
            F.assert_called_once()
            self.assertIn("config_invalid", F.call_args[0][0])
            self.assertIn("no_such_setting", F.call_args[0][0])


class MayaBenchStartCommand(unittest.TestCase):
    """tools/maya_bench.py's start_command - the A/B builder gives the other build's batch-engine start the
    config's block (the real subprocess, the way test_bench's own runs it)."""

    def test_batch_engine_config_carries_settings_file(self):
        root = ROOT
        with workdir() as d:
            p = write_cfg(d, qfn_cfg({"memory_mode": "dedicated"}))
            cmd, env = MB.start_command(root, qfn_cfg({"memory_mode": "dedicated"}), p)
            self.assertEqual(cmd[0], "/opt/llm/saguaro/bin/saguaro-qfn")
            self.assertIn("--settings-file", cmd)
            self.assertEqual(cmd[cmd.index("--settings-file") + 1], str(p.resolve()))
            line = {"exe": str(root / "build" / "maya-ds4"), "gpu": [0], "args": []}   # a line engine: unchanged
            p2 = write_cfg(d, line, "ds4.json")
            cmd2, _ = MB.start_command(root, line, p2)
            self.assertNotIn("--settings-file", cmd2)


if __name__ == "__main__":
    unittest.main()