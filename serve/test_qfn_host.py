"""serve/test_qfn_host.py - a saguaro-qfn config over the model host (serve/qfn_host.py) and its pictures.  CPU only."""
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import model_host, qfn_host, server  # noqa: E402
from serve.families import qwen4  # noqa: E402

ARGS = ["--pack", "/m/pack", "--native", "/m/q-00001-of-00002.gguf", "--expert-cache", "auto", "--spec", "3", "--spec-min-p", "0.5",
        "--mtp", "/m/q-00001-of-00002.gguf", "--trim-stage-weights", "--prefill", "auto", "--max-context", "1048576", "--kv", "int8",
        "--kv-resident", "32768", "--session-dir", "/v/sessions", "--conversation-cache-mib", "auto", "--prompt-cache", "64",
        "--expert-profile", "/v/p.bin", "--vision", "--layer-split", "11,22,33", "--batch", "16"]


def config(**more):
    return {"exe": "/i/build/qfn/saguaro-qfn", "host_exe": "/i/build/saguaro-model", "args": ARGS, "gpu": [0, 1, 2, 3], "layer_split": "11,22,33",
            "parallel": 16, "model_name": "Q", "env": {"SAGUARO_BATCH_READS_DECODE_SHARE": "0.3", "SAGUARO_SLOT_ADMIT": "1"},
            "vision": {"exe": "/i/vision-qfn", "mmproj": "/m/mmproj.gguf", "gpu": True, "max_tokens": 1024, "no_pad_resize": True}, **more}


class QfnHost(unittest.TestCase):
    def test_main_shadows_no_module(self):
        """A second import of a module inside main() makes its earlier use there fail at the start."""
        mods = {k for k, v in vars(server).items() if isinstance(v, type(server))}
        self.assertEqual(sorted(mods & set(server.main.__code__.co_varnames + server.main.__code__.co_cellvars)), [])

    def convert(self, cfg, args=ARGS):
        with tempfile.TemporaryDirectory() as d:
            out = qfn_host.to_host(cfg, args, d)
            return out, json.loads(Path(out["env"][qfn_host.FILE]).read_text())

    def test_the_production_shape(self):
        out, load = self.convert(config())
        line = model_host.host_args(out)
        for flag, value in (("--family", "qfn"), ("--devices", "0,1,2,3"), ("--layout", "11,22,33"), ("--parallel", "16"),
                            ("--max-context", "1048576"), ("--kv-window", "32768"), ("--draft", "4"), ("--decode-share", "0.3"),
                            ("--session-dir", "/v/sessions/host"), ("--mmproj", "/m/mmproj.gguf"), ("--vision-exe", "/i/vision-qfn")):
            self.assertEqual(line[line.index(flag) + 1], value, flag)
        self.assertNotIn("--session-dir", load["args"])
        self.assertNotIn("--layer-split", load["args"])
        self.assertIn("--mtp", load["args"])
        self.assertEqual(load["vision"]["no_pad"], 1)
        self.assertEqual(out["env"]["SAGUARO_SLOT_ADMIT"], "1")            # (the kernels read some of them too)
        self.assertEqual(out["env"][qfn_host.EXPERTS], "1")
        self.assertTrue(model_host.is_model_host(out))

    def test_the_drafts_copied_from_the_text(self):
        for more, draft in (([], 4), (["--suffix-draft", "0"], 2), (["--suffix-draft", "5"], 4), (["--mtp-max-t", "3"], 2)):
            out, load = self.convert(config(), ARGS + more)
            self.assertEqual(out["draft"], draft, more)
            self.assertEqual("--suffix-draft" in load["args"], "--suffix-draft" in more)

    def test_a_chat_at_rest(self):
        keys = {"SAGUARO_ELASTIC_IDLE": "1", "SAGUARO_ELASTIC_SLOTS": "1", "SAGUARO_ELASTIC_SLOTS_GIVE": "1"}
        for env, want in ((keys | {"SAGUARO_ELASTIC_IDLE_S": "300"}, 300.0), (keys, 120.0), ({}, None),
                          (keys | {"SAGUARO_ELASTIC_IDLE": "0"}, None), ({"SAGUARO_ELASTIC_IDLE": "1"}, None)):
            out, _ = self.convert(config(env=env))
            self.assertEqual(out.get("idle_give_s"), want)
            line = model_host.host_args(out)
            self.assertEqual(line[line.index("--idle-give") + 1] if want else "--idle-give" in line, str(want) if want else False)

    def test_what_it_cannot_do_is_named(self):
        with self.assertRaisesRegex(ValueError, "--peer-device"):
            self.convert(config(), ARGS + ["--peer-device", "1"])
        with self.assertRaisesRegex(ValueError, "SAGUARO_REPEATABLE"):
            self.convert(config(env={"SAGUARO_REPEATABLE": "1"}))

    def install(self, d, carries=True, host=True):
        """A config whose saguaro-model is a file in `d`, with or without the QFN engine's line in it."""
        if host:
            (Path(d) / "saguaro-model").write_bytes(b"x" * 5000 + (qfn_host.CARRIES if carries else b"") + b"\0y")
        return {k: v for k, v in config(exe=str(Path(d) / "qfn/saguaro-qfn")).items() if k != "host_exe"}

    def setUp(self):
        self.shell = os.environ.pop(qfn_host.SWITCH, None)

    def tearDown(self):
        os.environ.pop(qfn_host.SWITCH, None)
        if self.shell is not None:
            os.environ[qfn_host.SWITCH] = self.shell

    def test_the_default(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(sys, "platform", "linux"):
            cfg = self.install(d)
            for backend in ("cuda", "hip"):
                self.assertTrue(qfn_host.wanted({**cfg, "backend": backend}))
            for backend in ("metal", "intel"):
                self.assertFalse(qfn_host.wanted({**cfg, "backend": backend}))
            self.assertFalse(qfn_host.wanted({**cfg, "env": {qfn_host.SWITCH: "0"}}))
            os.environ[qfn_host.SWITCH] = "0"
            self.assertFalse(qfn_host.wanted(cfg))
            self.assertTrue(qfn_host.wanted({**cfg, "env": {qfn_host.SWITCH: "1"}}))       # (the config's own wins)
            del os.environ[qfn_host.SWITCH]
            with mock.patch.object(sys, "platform", "win32"):
                self.assertFalse(qfn_host.wanted(cfg))
                self.assertTrue(qfn_host.wanted({**cfg, "env": {qfn_host.SWITCH: "1"}}))
            with mock.patch.object(sys, "platform", "darwin"):
                for v in ("", "1"):
                    self.assertFalse(qfn_host.wanted({**cfg, "env": {qfn_host.SWITCH: v}}))

    def test_a_saguaro_model_without_qfn(self):
        for kw in ({"carries": False}, {"host": False}):
            with tempfile.TemporaryDirectory() as d, mock.patch.object(sys, "platform", "linux"):
                cfg = self.install(d, **kw)
                self.assertFalse(qfn_host.wanted(cfg))
                self.assertIs(qfn_host.served(cfg, ARGS, d)[0], cfg)
                self.assertTrue(qfn_host.wanted({**cfg, "env": {qfn_host.SWITCH: "1"}}))   # (asked for: it says what is missing)

    def test_a_config_the_host_does_not_serve_still_starts(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(sys, "platform", "linux"):
            cfg = self.install(d)
            out, why = qfn_host.served(cfg, ARGS, d)
            self.assertEqual((out["exe"], out["family"], why), (str(Path(d) / "saguaro-model"), "qfn", ""))
            out, why = qfn_host.served(cfg, ARGS + ["--peer-device", "1"], d)
            self.assertIs(out, cfg)
            self.assertIn("--peer-device", why)
            with self.assertRaisesRegex(ValueError, "--peer-device"):
                qfn_host.served({**cfg, "env": {qfn_host.SWITCH: "1"}}, ARGS + ["--peer-device", "1"], d)

    def test_the_old_engine_s_saved_chats_are_left_alone(self):
        with tempfile.TemporaryDirectory() as d:
            old = Path(d) / "sessions"
            old.mkdir()
            (old / "chat.sess").write_bytes(b"saguaro-qfn's own")
            args = [str(old) if a == "/v/sessions" else a for a in ARGS]
            out, _ = self.convert(config(), args)
            self.assertEqual(out["session_dir"], str(old / "host"))        # (a folder of its own: never misread)
            self.assertEqual((old / "chat.sess").read_bytes(), b"saguaro-qfn's own")

    def test_the_saved_chats_settings(self):
        out, _ = self.convert(config())
        self.assertEqual([out.get(k) for k in ("session_gib", "session_old", "session_old_days", "save_delay", "exit_save")],
                         [64, "/v/sessions", 7, None, None])
        for args, env, want in (
                (["--session-dir-gib", "auto"], {}, {"session_gib": None}),
                (["--session-dir-gib", "20", "--session-dir-days", "3"], {}, {"session_gib": 20, "session_old_days": 3}),
                (["--session-dir-gib", "0"], {}, {"session_dir": None, "session_old": None}),
                ([], {"SAGUARO_TURN_SAVE": "0"}, {"save_delay": -1.0}),
                ([], {"SAGUARO_TURN_SAVE": "1", "SAGUARO_TURN_SAVE_DELAY_S": "30"}, {"save_delay": 30.0}),
                (["--session-dir-delay", "5"], {"SAGUARO_TURN_SAVE_DELAY_S": "30"}, {"save_delay": 5.0}),
                ([], {"SAGUARO_TURN_SAVE_MIN_TOKENS": "4000", "SAGUARO_TURN_SAVE_QUIET": "1", "SAGUARO_EXIT_SAVE": "0",
                      "SAGUARO_WRITE_BUDGET_GIB": "40", "SAGUARO_SESSION_APPEND": "0"},
                 {"save_min_tokens": 4000, "save_quiet": True, "exit_save": False, "write_budget_gib": 40.0, "session_append": 0})):
            out, _ = self.convert(config(env=env), ARGS + args)
            self.assertEqual({k: out.get(k) for k in want}, want)
            self.assertEqual(out["host_ignored"], [])
        line = model_host.host_args(out)
        self.assertEqual(line[line.index("--save-min-tokens") + 1], "4000")
        self.assertTrue({"--save-quiet", "--no-exit-save", "--session-gib", "--session-old", "--write-budget-gib"} <= set(line))

    def test_settings_only_the_old_loop_reads_are_named(self):
        out, _ = self.convert(config(env={"SAGUARO_SLOT_SOLO": "1", "SAGUARO_WATCHDOG_S": "60", "SAGUARO_SLOT_ADMIT": "1"}))
        self.assertEqual(out["host_ignored"], ["SAGUARO_SLOT_SOLO"])
        # every name saguaro-qfn's loop alone reads is on the list, or the host has its own way or its own option for it
        root = Path(__file__).resolve().parents[1]
        lit = re.compile(r'getenv\("(SAGUARO_[A-Z0-9_]+)"\)')
        read = lambda fs: {k for f in fs for k in lit.findall(f.read_text(encoding="utf-8", errors="replace"))}  # noqa: E731
        gen = root / "engines/qfn/src/program/generate.cpp"
        code = [f for d in ("engines/qfn/src", "engines/qfn/include", "models/qfn", "runtime", "app/model_host", "include")
                for f in (root / d).rglob("*") if f.suffix in (".cpp", ".hpp", ".cu", ".cuh", ".inl") and f != gen and "test" not in f.name]
        converter = (root / "serve/qfn_host.py").read_text(encoding="utf-8")
        alone = {k for k in read([gen]) - read(code) if "_TEST_" not in k and "_METAL_" not in k and f'"{k}"' not in converter}
        self.assertEqual(sorted(alone - qfn_host.IGNORED_ENV), [])

    def test_a_config_only_saguaro_qfn_can_load(self):
        def without(k):
            i = ARGS.index(k)
            return ARGS[:i] + ARGS[i + 2:]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(sys, "platform", "linux"):
            cfg = self.install(d)
            for args, env, word in ((ARGS + ["--kv", "fp16"], {}, "--kv"), (without("--kv"), {}, "--kv"),
                                    (without("--expert-profile"), {}, "--expert-profile"), (without("--pack"), {}, "--pack"),
                                    (ARGS, {"SAGUARO_IDX_FP16": "1"}, "SAGUARO_IDX_FP16")):
                mine = {**cfg, "env": env}
                out, why = qfn_host.served(mine, args, d)
                self.assertIs(out, mine)
                self.assertIn(word, why)
            out, why = qfn_host.served(cfg, ARGS + ["--kv-resident", "auto", "--max-context", "auto"], d)
            self.assertEqual((why, out.get("kv_window"), out.get("max_context")), ("", None, None))

    @unittest.skipIf(os.name != "posix", "file modes")
    def test_the_load_s_file_is_private_and_does_not_stay(self):
        with tempfile.TemporaryDirectory() as d:
            gone = subprocess.Popen(["true"])
            gone.wait()
            for name in (f"Q-{gone.pid}.json", "Q-1.json", "other.json"):
                (Path(d) / name).write_text("{}")
            file = Path(qfn_host.to_host(config(settings={"api_key": "x"}), ARGS, d)["env"][qfn_host.FILE])
            self.assertEqual(file.stat().st_mode & 0o777, 0o600)
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), sorted([file.name, "Q-1.json", "other.json"]))

    def test_the_cards(self):
        for gpu, split, want in ((2, "auto", [2]), ("0,2", "auto", [0, 2]), ([1, 3], "9", [1, 3]), (None, "9,18", [0, 1, 2]), (None, None, [0])):
            self.assertEqual(qfn_host.cards({"gpu": gpu, "layer_split": split}), want)


    def test_the_engine_s_cards_are_saguaro_qfn_s_choice(self):
        from serve import qfn_engine as QE
        with mock.patch.object(QE, "gpu_speed_scores", return_value={0: 9.0, 1: 5.0}), \
                mock.patch.object(QE, "gpu_vram_mib", return_value={0: 16000, 1: 16000}):
            out, _ = self.convert(config(args=[], gpu=[0, 1], layer_split="auto"))
            self.assertEqual((out["gpu"], out["devices"]), ([1, 0], [0, 1]))          # (the faster card last)
            out, _ = self.convert(config(args=[], gpu=[0, 1], layer_split="auto", gpu_order="as_given"))
            self.assertEqual(out["gpu"], [0, 1])
        out, _ = self.convert(config(gpu=0, layer_split=None, backend="hip", hip_ordinal=1))
        self.assertEqual((out["gpu"], out["devices"]), ([1], [0]))
        clean = {k: v for k, v in os.environ.items() if not k.endswith("_VISIBLE_DEVICES")}
        with mock.patch.dict(os.environ, clean, clear=True), mock.patch.object(QE, "hip_auto_devices", return_value=[1]):
            out, _ = self.convert(config(gpu=None, layer_split=None, backend="hip"))
            self.assertEqual((out["gpu"], out["devices"]), ([1], [0]))                # (HIP's device 0 cannot run)
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2"}):
            out, _ = self.convert(config(gpu=None, layer_split=None))
            self.assertIsNone(out.get("gpu"))                                         # (the shell's card stands)
            self.assertEqual(server.child_env(out)["CUDA_VISIBLE_DEVICES"], "2")

    def test_amd_folders_that_are_gone_stay_out_of_the_host_s_environment(self):
        with mock.patch.dict(os.environ, {"HIP_PATH": "/no/such/rocm"}):
            out, _ = self.convert(config(gpu=0, layer_split=None, backend="hip"))
            self.assertNotIn("HIP_PATH", server.child_env(out))
        self.assertEqual([qfn_host.nice(c, {"SAGUARO_ENGINE_NICE": "5"}) for c in (out, {"family": "glimmer"})],
                         [5 if sys.platform.startswith("linux") else 0, 0])


class Tok:
    ids = {qwen4.IMAGE_MARK: 9, qwen4.IMAGE_START: 8}

    def encode(self, text, parse_special=False):
        return [self.ids[text]] if parse_special else [1, 2]


class Pictures(unittest.TestCase):
    def test_the_size_is_the_reader_s(self):
        from PIL import Image
        for size, no_pad in (((4000, 3000), True), ((30, 20), True), ((640, 480), False)):
            f = io.BytesIO()
            Image.new("RGB", size, (200, 10, 10)).save(f, "PNG")
            p = qwen4.QfnPictures(max_tokens=1024, no_pad=no_pad).prepare(f.getvalue())
            self.assertEqual((p.width % 32, p.height % 32), (0, 0))
            self.assertEqual(p.n, p.width * p.height // 1024)
            self.assertLessEqual(p.n, 1024)
            self.assertGreaterEqual(p.n, 64 if no_pad else 8)
            self.assertEqual(len(p.rgb), p.width * p.height * 3)

    def test_only_the_template_s_marks_are_pictures(self):
        svc = SimpleNamespace(tok=Tok())
        pics = [SimpleNamespace(n=3), SimpleNamespace(n=2)]
        ids, starts = qwen4.expand_ids(svc, [5, 8, 9, 6, 9, 8, 9, 7], pics)
        self.assertEqual(ids, [5, 8, 9, 9, 9, 6, 1, 2, 8, 9, 9, 7])
        self.assertEqual(starts, [2, 9])
        with self.assertRaises(ValueError):
            qwen4.expand_ids(svc, [5, 6], pics)


if __name__ == "__main__":
    unittest.main()
