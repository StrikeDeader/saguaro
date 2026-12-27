"""tools/test_crash_trace_page_parity.py - FEATURES.md work-queue items 21 + 22 pinned per engine (no GPU, no build).

Item 21 - a fatal signal prints the engine's stack to its log: QFN's own handler (3b94f71dc,
engines/qfn/src/program/generate.cpp) and the shared maya::platform::install_fatal_trace()
(include/saguaro/platform/fatal_trace.hpp) installed at the top of every engine main - GLM (3b1eea285),
DS4 (f2bed8f91, ERNIE-5.5 rides the same engine), MM3 (3c6bd2002), Hy4 (c8ba315f6), IK2 (d5289f86a),
Ling (8dc04ed26); the compiled Qwen4 runs on the QFN engine.  Linux only, as QFN's is (the header's
non-Linux install is the documented no-op; the Metal engines are out of scope by that design).

Item 22 - the crash page on a failed load (b99538ed5, P125m phase 2) is engine-agnostic: every engine
config routes through serve/server.py's engine_kind to one of two drivers, and both carry the engine's
exit code and last log lines on the start-failure exception - the line driver's EngineStartFailed
(serve/server.py, every non-QFN engine) and the batch driver's EngineDied (serve/qfn_engine.py, QFN and the
compiled Qwen4) - so LoadState.fail, /health's crashed/
exit_code/exit/lines/again, POST /api/load-again and web/starting.js' crash view draw the same page for
every engine.  The end-to-end page tests (a real process dying through StrataEngine, the health and the
page over HTTP, load-again, the crash view on Node) are serve/test_load_crash.py; this module pins the
per-engine parity those rest on.

    python -m unittest tools.test_crash_trace_page_parity -v
"""
from __future__ import annotations

import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = "include/saguaro/platform/fatal_trace.hpp"
QFN_MAIN = "engines/qfn/src/program/generate.cpp"
QFN_LOAD = "models/qfn/qfn_engine.cpp"   # main()'s load half (qfn-host unit 1a)

# Every engine binary and the main that builds it (CMakeLists.txt: maya/saguaro-glm :884, maya-ds4 :901,
# maya-mm3 :1052, maya-hy4 :1072, saguaro-ik2/maya-ik2 :1336/:189, saguaro-ling :1489, saguaro-qfn in
# engines/qfn).  ERNIE-5.5-Flash runs on maya-ds4's engine; the compiled Qwen4 runs on saguaro-qfn's.
LINE_ENGINES = {
    "saguaro-glm": "src/program/generate.cpp",
    "maya-ds4": "src/ds4/ds4_main.cpp",
    "maya-mm3": "src/mm3/mm3_main.cpp",
    "maya-hy4": "src/hy4/hy4_main.cpp",
    "saguaro-ik2": "src/ik2/ik2_main.cu",
    "saguaro-ling": "src/ling/ling_main.cu",
}
BATCH_ENGINES = {"saguaro-qfn": QFN_MAIN}
FATAL_SIGNALS = ("SIGSEGV", "SIGBUS", "SIGABRT", "SIGFPE", "SIGILL")


def text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def main_head(rel: str, limit: int = 12) -> list[str]:
    """The first lines of the file's main() - where the trace install must stand, before the model loads."""
    src = text(rel)
    i = src.index("int main(")
    return src[i:].splitlines()[:limit]


class SharedHeader(unittest.TestCase):
    def test_the_header_is_the_qfn_handler_and_installs_the_five_signals(self):
        """(was a pin over fatal_trace.hpp's text; P1 item 7: it runs the handler for every signal it installs.)

        The shared handler, host-compiled and run (CPU only, no GPU, no engine build): installed, it catches each of
        the five fatal signals - a raised SIGSEGV / SIGBUS / SIGABRT / SIGFPE / SIGILL prints the QFN handler's
        "saguaro: FATAL signal <n> - stack" line to stderr, then the process dies by that signal (the default
        action retaken, so the exit code stands).  The header is Linux only; elsewhere its install is a no-op."""
        if not sys.platform.startswith("linux"):
            self.skipTest("the handler is Linux only (the header's non-Linux install is the documented no-op)")
        compiler = shutil.which("c++") or shutil.which("g++")
        if compiler is None:
            self.skipTest("a host C++ compiler is needed")
        fixture = r"""
#include "saguaro/platform/fatal_trace.hpp"
#include <csignal>
#include <cstdio>
#include <cstdlib>
int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    maya::platform::install_fatal_trace();
    std::raise(argc > 1 ? std::atoi(argv[1]) : SIGSEGV);
    std::printf("REACHED-AFTER-RAISE\n");
    return 0;
}
"""
        scratch = ROOT / "scratch"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            src = Path(d) / "fatal_five.cpp"
            exe = Path(d) / "fatal_five"
            src.write_text(fixture, encoding="utf-8")
            build = subprocess.run([compiler, "-std=c++17", "-I", str(ROOT / "include"), "-o", str(exe), str(src)],
                                   capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            for name in FATAL_SIGNALS:
                num = getattr(signal, name)
                with self.subTest(signal=name):
                    run = subprocess.run([str(exe), str(num)], capture_output=True, text=True)
                    self.assertIn(f"saguaro: FATAL signal {num} - stack", run.stderr)
                    self.assertNotIn("REACHED-AFTER-RAISE", run.stdout)
                    self.assertEqual(run.returncode, -num, "the default action must take the signal after the print")

    def test_the_header_prints_a_stack_and_dies_by_the_signal(self):
        """The handler proved on a host binary (the smoke Ling's install landed with, 8dc04ed26): a raised
        SIGSEGV prints the FATAL line to stderr and the process dies by the signal - no GPU, no engine build."""
        if not sys.platform.startswith("linux"):
            self.skipTest("the handler is Linux only (the header's non-Linux install is the documented no-op)")
        compiler = shutil.which("c++") or shutil.which("g++")
        if compiler is None:
            self.skipTest("a host C++ compiler is needed")
        fixture = r"""
#include "saguaro/platform/fatal_trace.hpp"
#include <csignal>
#include <cstdio>
int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    maya::platform::install_fatal_trace();
    std::raise(SIGSEGV);
    std::printf("REACHED-AFTER-RAISE\n");
    return 0;
}
"""
        scratch = ROOT / "scratch"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            src = Path(d) / "fatal_smoke.cpp"
            exe = Path(d) / "fatal_smoke"
            src.write_text(fixture, encoding="utf-8")
            build = subprocess.run([compiler, "-std=c++17", "-I", str(ROOT / "include"), "-o", str(exe), str(src)],
                                   capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True)
        self.assertIn("saguaro: FATAL signal 11 - stack", run.stderr)
        self.assertNotIn("REACHED-AFTER-RAISE", run.stdout)
        self.assertEqual(run.returncode, -11, "the default action must take the signal after the print")


class LineEngines(unittest.TestCase):
    def test_every_engine_main_installs_the_trace_at_the_top_of_main(self):
        for exe, rel in LINE_ENGINES.items():
            with self.subTest(engine=exe):
                src = text(rel)
                self.assertIn('#include "saguaro/platform/fatal_trace.hpp"', src,
                              f"{rel} must include the shared header")
                head = "\n".join(main_head(rel))
                self.assertIn("maya::platform::install_fatal_trace();", head,
                              f"{rel} must install the trace at the top of main, before the model loads")

    def test_qfn_keeps_its_own_copy_of_the_handler(self):
        src = text(QFN_LOAD)
        self.assertIn("static void saguaro_fatal_trace(int sig)", src)
        # (qe2: the frames go to the fd stderr really is - 2, or the one SAGUARO_LOG_ASYNC kept behind its queue)
        self.assertRegex(src, r"backtrace_symbols_fd\(f, n, (2|fd)\)")
        self.assertIn("std::signal(sig, SIG_DFL);", src)
        install = [ln for ln in src.splitlines() if "std::signal(sig, saguaro_fatal_trace)" in ln]
        self.assertEqual(len(install), 1, "QFN's main installs the handler for its signal list")
        for sig in FATAL_SIGNALS:
            self.assertIn(sig, install[0], f"QFN's install must cover {sig}")
        # the install stands at the head of load_args_impl() (load()'s first call, through load_args()), before the parse
        self.assertIn("std::signal(sig, saguaro_fatal_trace)", src.split("int QfnEngine::load_args_impl(int argc", 1)[1][:2000])
        self.assertIn("load_args_impl(argc, argv)", src.split("int QfnEngine::load_args(int argc", 1)[1][:1500])


class CrashPageRouting(unittest.TestCase):
    """Item 22: every engine config routes to a driver whose start failure carries the exit code and the
    engine's last lines, so the shared standing page draws the crash page for every engine."""

    def engine_kind(self):
        try:
            sys.path.insert(0, str(ROOT))
            from serve.server import engine_kind
        except ImportError as e:                     # (the driver's own deps: the house venv has them)
            self.skipTest(f"serve.server is not importable here: {e}")
        return engine_kind

    def test_every_engine_binary_routes_to_a_driver_that_carries_the_crash(self):
        kind = self.engine_kind()
        for exe in LINE_ENGINES:
            with self.subTest(engine=exe):
                self.assertEqual(kind({"exe": f"build/{exe}"}), "line",
                                 f"{exe} is a line engine: its load failure must reach EngineStartFailed")
        self.assertEqual(kind({"exe": "build/saguaro-qfn"}), "batch")
        self.assertEqual(kind({"exe": "build/saguaro-qfn.exe"}), "batch")
        # the model decides too: a Qwen4 config speaks the batch protocol whatever its engine is called
        # (the Mac's saguaro-qwen4-metal, engine_kind's docstring)
        self.assertEqual(kind({"exe": "build/saguaro-qwen4-metal", "arch": "qwen4exp"}), "batch")

    def test_the_line_driver_raises_the_start_failure_with_the_fields(self):
        """EngineStartFailed - what serve/server.py raises when the line engine dies before READY - carries the
        crash page's two fields.  (The serve/server.py source-text pins this replaced are gone - the source-text
        sweep: StrataEngine's own raise is covered off a real process by serve/test_load_crash.py.)"""
        try:
            sys.path.insert(0, str(ROOT))
            from serve.server import EngineStartFailed, engine_log_tail
        except ImportError as e:                     # (the driver's own deps: the house venv has them)
            self.skipTest(f"serve.server is not importable here: {e}")
        err = EngineStartFailed("the engine exited before it was ready", exit_code=43, lines=["a", "b"])
        self.assertEqual((err.exit_code, err.lines), (43, ["a", "b"]))
        bare = EngineStartFailed("the engine exited before it was ready")
        self.assertIsNone(bare.exit_code)            # (None only when the process would not report one)
        self.assertEqual(bare.lines, [])             # (list(lines or []))
        self.assertTrue(callable(engine_log_tail))

    def test_the_batch_driver_attaches_the_fields_to_engine_died(self):
        """The batch driver's log-tail helper - what serve/qfn_engine.py attaches to EngineDied as .lines - reads
        the engine's last lines off the log.  (The source-text pins this replaced are gone - the source-text
        sweep: the fields' consumer side is serve/test_load_crash.py's EngineDied page test.)"""
        try:
            sys.path.insert(0, str(ROOT))
            from serve.qfn_engine import start_log_tail_lines
        except ImportError as e:
            self.skipTest(f"serve.qfn_engine is not importable here: {e}")
        self.assertEqual(start_log_tail_lines(None, 0), [])
        scratch = ROOT / "scratch"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            log = Path(d) / "engine.log"
            log.write_text("old line\nengine line one\nengine line two\n", encoding="utf-8")
            self.assertEqual(start_log_tail_lines(str(log), 0),
                             ["old line", "engine line one", "engine line two"])

    def test_the_standing_page_reads_the_fields_and_draws_the_crash(self):
        """LoadState.fail reads the two fields off either driver's exception and says crash.  (The /health and
        load-again source pins and the starting.js pins this replaced are gone - the source-text sweep:
        serve/test_load_crash.py covers them over HTTP, through POST /api/load-again and on Node.)"""
        try:
            sys.path.insert(0, str(ROOT))
            from serve.server import EngineDied, EngineStartFailed, LoadState
        except ImportError as e:
            self.skipTest(f"serve.server is not importable here: {e}")
        state = LoadState("glm-5.3-flash")
        state.fail(EngineStartFailed("the engine exited before it was ready", exit_code=43,
                                     lines=["saguaro fake: FATAL: could not allocate 61 GB"]))
        self.assertEqual((state.exit_code, state.crash_lines, state.crashed),
                         (43, ["saguaro fake: FATAL: could not allocate 61 GB"], True))
        died = EngineDied("the engine exited before it was ready")     # (the batch driver attaches them itself)
        died.exit_code, died.lines = -11, ["Segmentation fault"]
        other = LoadState("qwen3.8-flash-next")
        other.fail(died)
        self.assertEqual((other.exit_code, other.crash_lines, other.crashed), (-11, ["Segmentation fault"], True))
        plain = LoadState("glm-5.3-flash")
        plain.fail(RuntimeError("the config is wrong"))                # (a config error: no engine died)
        self.assertFalse(plain.crashed)


if __name__ == "__main__":
    unittest.main()