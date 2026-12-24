"""tools/test_setup_engine_env.py - the environment the setup runs an engine exe in when it starts it itself (the
--print-path probe, the report's --version), and the Windows NTSTATUS decoder for the exits those starts die with.

Tester report 12-09 (Win11, CUDA 12.8.1 installed in the same session, the console's PATH without CUDA\\v12.8\\bin):
saguaro-qfn.exe imports cudart64_12.dll + cublas64_12.dll at load, so the probe died 3221225781 (0xC0000135) before
it printed a line, and the setup's stop said "tell us the file's dims" - while the build's lib_dirs (which the config
carries) already named the toolkit's bin folder and the probe ignored it.

  * engine_env: the server's start rule (serve/qfn_engine.py's child_env puts the config's lib_dirs first on the
    search path) in one helper - Windows' PATH, Linux's LD_LIBRARY_PATH, folders that are not there left out - and
    the same library path the server's child_env gives the engine for the same lib_dirs;
  * win_exit_note: 0xC0000135 (the DLL note names the folders searched), 0xC0000139, 0xC0000005, 0xC0000409; None
    off Windows, for a code with no note, or without a status;
  * the wiring: the probe runs the engine under engine_env and its stop carries the note instead of the dims hint;
    print_path hands the env to the engine and carries the exit code; the report's engine_version runs under it.

CPU only, no engine run (the engine's starts are mocked): python -m unittest tools.test_setup_engine_env -v
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import saguaro as maya  # noqa: E402
from families import qwen4 as F  # noqa: E402
from serve import qfn_engine as QE  # noqa: E402  the server's own start env: the rule engine_env follows

DLL_NOT_FOUND = 3221225781          # (0xC0000135, the tester's exit: subprocess reports it positive on Windows)


class EngineEnv(unittest.TestCase):
    def test_windows_path_order(self):
        """Windows: the lib_dirs first on PATH, in order; a folder that is not there left out (as child_env leaves
        it out); the console's PATH kept after them; LD_LIBRARY_PATH untouched."""
        with tempfile.TemporaryDirectory() as t:
            here, away = Path(t) / "here", Path(t) / "away"
            here.mkdir()
            with mock.patch.object(maya, "WIN", True), \
                    mock.patch.dict(os.environ, {"PATH": "C:\\Windows", "LD_LIBRARY_PATH": "/old"}, clear=False):
                env = maya.engine_env([str(here), str(away)])
                self.assertEqual(env["PATH"], f"{here}{os.pathsep}C:\\Windows")
                self.assertEqual(env["LD_LIBRARY_PATH"], "/old")

    def test_linux_ld_library_path(self):
        """Linux: the lib_dirs first on LD_LIBRARY_PATH, the PATH untouched (the same rule the server's start uses)."""
        with tempfile.TemporaryDirectory() as t:
            here, away = Path(t) / "here", Path(t) / "away"
            here.mkdir()
            with mock.patch.object(maya, "WIN", False), \
                    mock.patch.dict(os.environ, {"PATH": "/usr/bin", "LD_LIBRARY_PATH": "/old"}, clear=False):
                env = maya.engine_env([str(here), str(away)])
                self.assertEqual(env["LD_LIBRARY_PATH"], f"{here}{os.pathsep}/old")
                self.assertEqual(env["PATH"], "/usr/bin")

    def test_nothing_to_add(self):
        """No lib_dirs (or none that is there): the environment as it is - no empty folder prepended."""
        with mock.patch.object(maya, "WIN", True), mock.patch.dict(os.environ, {"PATH": "C:\\Windows"}, clear=False):
            self.assertEqual(maya.engine_env(None), dict(os.environ))
            self.assertEqual(maya.engine_env([]), dict(os.environ))
            self.assertEqual(maya.engine_env(["C:\\nope"]), dict(os.environ))
        with mock.patch.object(maya, "WIN", False), mock.patch.dict(os.environ, {"PATH": "/usr/bin"}, clear=False):
            self.assertEqual(maya.engine_env(None), dict(os.environ))

    def test_no_old_variable(self):
        """A console with no PATH (Windows) or no LD_LIBRARY_PATH (Linux) at all: the lib_dirs alone."""
        with tempfile.TemporaryDirectory() as t:
            here = Path(t) / "here"
            here.mkdir()
            with mock.patch.object(maya, "WIN", True), \
                    mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(maya.engine_env([str(here)])["PATH"], str(here))
            with mock.patch.object(maya, "WIN", False), \
                    mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(maya.engine_env([str(here)])["LD_LIBRARY_PATH"], str(here))

    def test_same_as_the_server_start(self):
        """The same library path the server gives the engine at start: for the same lib_dirs and environment,
        engine_env's library variable holds what serve/qfn_engine.py's child_env's holds - the dirs that are
        there, first and in order, then the old value.  (child_env picks its variable by os.name, engine_env by
        maya.WIN - S.WIN, the same check; child_env's Windows branch cannot run on this machine - os.name steers
        pathlib's Path class here - so its rule is pinned through its Linux output, the same expression.)"""
        with tempfile.TemporaryDirectory() as t:
            here, away = Path(t) / "here", Path(t) / "away"
            here.mkdir()
            cfg = {"lib_dirs": [str(here), str(away)]}
            var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"        # (child_env's own pick, by os.name)
            with mock.patch.dict(os.environ, {"PATH": "/base", "LD_LIBRARY_PATH": "/base"}, clear=False):
                server = QE.child_env(cfg)
                want = f"{here}{os.pathsep}/base"
                self.assertEqual(server[var], want)
                self.assertEqual(maya.engine_env(cfg["lib_dirs"])[var], server[var])
                with mock.patch.object(maya, "WIN", True):                # (the Windows branch: PATH, the same value)
                    self.assertEqual(maya.engine_env(cfg["lib_dirs"])["PATH"], want)


class WinExitNote(unittest.TestCase):
    def test_dll_not_found(self):
        """0xC0000135 (3221225781, the tester's exit): the note says a DLL was not found, names the folders the
        engine's search covered, and gives the way out (a new console after installing CUDA)."""
        with mock.patch.object(maya, "WIN", True):
            note = maya.win_exit_note(DLL_NOT_FOUND, ["C:\\CUDA\\v12.8\\bin", "C:\\CUDA\\v12.8\\bin\\x64"])
            self.assertIn("a DLL the engine needs was not found", note)
            self.assertIn("C:\\CUDA\\v12.8\\bin, C:\\CUDA\\v12.8\\bin\\x64", note)
            self.assertIn("open a new console after installing CUDA", note)

    def test_dll_not_found_without_dirs(self):
        with mock.patch.object(maya, "WIN", True):
            self.assertIn("only the folders on PATH", maya.win_exit_note(DLL_NOT_FOUND))
            self.assertIn("only the folders on PATH", maya.win_exit_note(DLL_NOT_FOUND, []))

    def test_the_other_codes(self):
        with mock.patch.object(maya, "WIN", True):
            self.assertIn("entry point not found", maya.win_exit_note(0xC0000139))
            self.assertIn("access violation", maya.win_exit_note(0xC0000005))
            self.assertIn("fast-fail", maya.win_exit_note(0xC0000409))

    def test_unknown_and_off_windows(self):
        """A code with no note (the engine's own exit 1, a signal), no status, or off Windows: None - the caller
        keeps its own words."""
        with mock.patch.object(maya, "WIN", True):
            self.assertIsNone(maya.win_exit_note(1))
            self.assertIsNone(maya.win_exit_note(0))
            self.assertIsNone(maya.win_exit_note(None))
            self.assertIsNone(maya.win_exit_note(0xC00000FD))               # (stack overflow: not this fix's four)
        with mock.patch.object(maya, "WIN", False):
            self.assertIsNone(maya.win_exit_note(DLL_NOT_FOUND, ["x"]))


class ProbeStop(unittest.TestCase):
    """The probe's wiring: the engine runs under engine_env, and a Windows DLL death stops the setup with the
    note - not with the dims hint (the tester's wrong direction)."""

    def test_dll_death_says_what_to_do(self):
        """The tester's stop: the engine died 0xC0000135 before printing - the setup says a DLL was not found and
        names the folders searched, not "tell us the file's dims" (the wrong direction)."""
        with tempfile.TemporaryDirectory() as t:
            here = Path(t) / "here"
            here.mkdir()
            with mock.patch.object(maya, "WIN", True), \
                    mock.patch.object(maya.Q4F, "print_path", return_value={
                        "path": None,
                        "reason": f"saguaro-qfn.exe --print-path printed no JSON line (exit {DLL_NOT_FOUND})",
                        "exit": DLL_NOT_FOUND}) as pp, \
                    mock.patch.dict(os.environ, {"PATH": "C:\\Windows"}, clear=False), \
                    mock.patch.object(maya, "fail", side_effect=SystemExit) as f:
                with self.assertRaises(SystemExit):
                    maya.qwen4_engine_path("35b-a3b", [Path("x.gguf")], lib_dirs=[str(here)])
                msg, hint = f.call_args[0]
                self.assertIn("does not run x.gguf on its compiled path", msg)
                self.assertIn(f"exit {DLL_NOT_FOUND}", msg)
                self.assertIn("a DLL the engine needs was not found", hint)
                self.assertIn(str(here), hint)
                self.assertNotIn("tell us the file's dims", hint)
                self.assertEqual(pp.call_args.kwargs["env"]["PATH"], f"{here}{os.pathsep}C:\\Windows")

    def test_env_goes_to_the_engine(self):
        """The probe runs the engine with the build's lib_dirs first on the search path (the lib_dirs the build
        stamp / the config carries)."""
        with tempfile.TemporaryDirectory() as t:
            here = Path(t) / "here"
            here.mkdir()
            with mock.patch.object(maya, "WIN", True), \
                    mock.patch.object(maya.Q4F, "print_path", return_value={"path": "compiled", "row": "r"}) as pp, \
                    mock.patch.dict(os.environ, {"PATH": "C:\\Windows"}, clear=False), \
                    mock.patch.object(maya, "ok"):
                got = maya.qwen4_engine_path("35b-a3b", [Path("x.gguf")], lib_dirs=[str(here)])
                self.assertEqual(got["path"], "compiled")
                env = pp.call_args.kwargs["env"]
                self.assertEqual(env["PATH"], f"{here}{os.pathsep}C:\\Windows")

    def test_dims_hint_stands_without_a_code(self):
        """The engine ran and said no (refused), or died with a code no note covers: the old hint stands."""
        with mock.patch.object(maya.Q4F, "print_path", return_value={"path": "refused", "reason": "dims"}), \
                mock.patch.object(maya, "fail", side_effect=SystemExit) as f:
            with self.assertRaises(SystemExit):
                maya.qwen4_engine_path("35b-a3b", [Path("x.gguf")], lib_dirs=["/x"])
            self.assertEqual(f.call_args[0][1], "tell us the file's dims (--print-path prints them)")


class PrintPathEnv(unittest.TestCase):
    def test_env_goes_to_the_engine_and_exit_is_carried(self):
        """print_path hands the environment to the engine, and when it printed no JSON line the result carries
        the exit code (for the caller's decoder)."""
        with mock.patch.object(subprocess, "run") as run:
            run.return_value = mock.Mock(returncode=DLL_NOT_FOUND, stdout="", stderr="")
            got = F.print_path("saguaro-qfn.exe", "x.gguf", env={"PATH": "p"})
            self.assertIsNone(got["path"])
            self.assertEqual(got["exit"], DLL_NOT_FOUND)
            self.assertIn(f"exit {DLL_NOT_FOUND}", got["reason"])
            self.assertEqual(run.call_args.kwargs["env"], {"PATH": "p"})

    def test_without_env_or_json(self):
        """No env given: none passed (the engine runs on the plain environment, as before); a JSON line answers
        without an "exit" key."""
        with mock.patch.object(subprocess, "run") as run:
            run.return_value = mock.Mock(returncode=0, stdout='{"path": "compiled", "row": "r"}\n', stderr="")
            got = F.print_path("saguaro-qfn", "x.gguf")
            self.assertEqual((got["path"], got["row"]), ("compiled", "r"))
            self.assertNotIn("exit", got)
            self.assertIsNone(run.call_args.kwargs["env"])


class EngineVersionEnv(unittest.TestCase):
    def test_env_goes_to_the_version_call(self):
        """The report's engine_version runs the engine under engine_env (the config's lib_dirs first)."""
        with tempfile.TemporaryDirectory() as t:
            here = Path(t) / "here"
            here.mkdir()
            with mock.patch.object(maya, "WIN", True), \
                    mock.patch.object(subprocess, "run") as run, \
                    mock.patch.dict(os.environ, {"PATH": "C:\\Windows"}, clear=False):
                run.return_value = mock.Mock(returncode=0, stdout="0.1.49.2\n", stderr="")
                self.assertEqual(maya.engine_version(Path(t) / "saguaro-qfn.exe", [str(here)]), "0.1.49.2")
                self.assertEqual(run.call_args.kwargs["env"]["PATH"], f"{here}{os.pathsep}C:\\Windows")

    def test_build_said_passes_the_configs_lib_dirs(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            exe = d / "saguaro-qfn.exe"
            exe.write_bytes(b"x")
            cfg_path = d / "saguaro-qwen4-35b-a3b-ud-q4_k_xl.json"
            cfg_path.write_text(json.dumps({"exe": str(exe), "lib_dirs": ["C:\\CUDA\\v12.8\\bin"]}), encoding="utf-8")
            with mock.patch.object(maya, "engine_version", return_value="0.1.49.2") as ev:
                maya.engine_build_said([cfg_path])
                self.assertEqual(ev.call_args[0], (exe, ["C:\\CUDA\\v12.8\\bin"]))


if __name__ == "__main__":
    unittest.main()