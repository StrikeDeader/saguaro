"""tools/test_old_compiler_check.py - the old-compiler check's own pins (PLAN-old-compiler-gate item 1), against a
FAKE docker: no image is pulled, no container runs, no GPU is touched.  What is pinned: the engine target list
comes from tools/build_stamp.py's ENGINE_STAMP_INPUTS (not typed again), the no-docker exit 3 is one plain line,
the image is built only when missing, docker run carries no --gpus (the cards serve other work), a failed engine
target and the CPU tests' -k 0 log each print their first error line, a target the configure does not have is a
NOTE and not a failure, --keep keeps the build folders, and the generated container script is valid bash.

    python -m unittest tools.test_old_compiler_check -v
"""
from __future__ import annotations

import contextlib
import io
import os
import shutil
import stat
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import build_stamp as BS   # noqa: E402  (the target list the tool must take from, not retype)
import old_compiler_check as OC  # noqa: E402

SCRATCH = ROOT / "scratch" / "test_old_compiler_check"


def fake_docker(targets: list) -> Path:
    """A fake `docker` on PATH: answers `version`, gates `image inspect` on scratch/fake-image-missing, records
    every call in scratch/fake-docker-calls, and for `run` writes the container's marker lines and logs the way
    the real script would - scratch/fake-engine-fail naming an engine target whose build fails (its log carrying
    an error line), scratch/fake-cpu-fail making the CPU tests' -k 0 log carry FAILED blocks, and
    scratch/fake-engine-absent naming a stamp target the configure does not have (ENGINE-NOT-IN-BUILD)."""
    bin_dir = SCRATCH / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "docker"
    script.write_text(f"""#!/bin/bash
# the fake docker of tools/test_old_compiler_check.py
CALLS="{SCRATCH / 'fake-docker-calls'}"
echo "$@" >> "$CALLS"
case "$1" in
  version) echo "26.1.5"; exit 0 ;;
  image)
    if [ -f "{SCRATCH / 'fake-image-missing'}" ]; then exit 1; fi
    exit 0 ;;
  build) exit 0 ;;
  run)
    LOGS="{OC.OUT / 'logs'}"
    mkdir -p "$LOGS" "{OC.OUT / 'build' / 'cuda'}"
    rc=0
    echo "PHASE configure-cuda"
    echo "CONFIGURE cuda rc=0"
    for t in {' '.join(targets)}; do
      if [ -f "{SCRATCH / 'fake-engine-absent'}" ] && [ "$t" = "$(cat "{SCRATCH / 'fake-engine-absent'}")" ]; then
        echo "ENGINE-NOT-IN-BUILD $t"
        continue
      fi
      echo "PHASE engine $t"
      if [ -f "{SCRATCH / 'fake-engine-fail'}" ] && [ "$t" = "$(cat "{SCRATCH / 'fake-engine-fail'}")" ]; then
        printf 'src/x.cu:12:5: error: "_Float16" does not name a type\\n' > "$LOGS/engine-$t.log"
        echo "ENGINE $t rc=1"
        rc=1
      else
        echo "ENGINE $t rc=0"
      fi
    done
    echo "PHASE configure-cpu"
    echo "CONFIGURE cpu rc=0"
    echo "PHASE cpu-tests"
    if [ -f "{SCRATCH / 'fake-cpu-fail'}" ]; then
      cat > "$LOGS/cpu-tests.log" <<'EOF'
[3/10] Building CXX object CMakeFiles/broken_test.dir/x.cpp.o
FAILED: CMakeFiles/broken_test.dir/x.cpp.o
/usr/bin/c++ -std=c++20 -c x.cpp -o CMakeFiles/broken_test.dir/x.cpp.o
x.cpp:7:18: error: '_Float16' was not declared in this scope
    7 |     _Float16 h = (_Float16)f;
      |     ^~~~~~~~
ninja: build stopped: subcommand failed.
EOF
      echo "CPU-TESTS rc=1"
      rc=1
    else
      echo "CPU-TESTS rc=0"
    fi
    echo "DONE rc=$rc"
    exit $rc ;;
  *) exit 0 ;;
esac
""", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return bin_dir


def run_main(bin_dir: Path | None, argv: list, env_extra: dict | None = None) -> tuple:
    """main()'s (exit code, printed text) with `bin_dir` on PATH's front (None: PATH without any docker)."""
    old_path = os.environ.get("PATH", "")
    env_backup = dict(os.environ)
    # bin_dir None: a PATH with no docker on it at all (the real box HAS docker - the test must not find it)
    os.environ["PATH"] = f"{bin_dir}{os.pathsep}{old_path}" if bin_dir is not None else str(SCRATCH / "empty-bin")
    (SCRATCH / "empty-bin").mkdir(parents=True, exist_ok=True)
    if env_extra:
        os.environ.update(env_extra)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rc = OC.main(argv)
    finally:
        os.environ.clear()
        os.environ.update(env_backup)
    return rc, buf.getvalue()


class OldCompilerCheck(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        for f in SCRATCH.iterdir():
            if f.is_file():
                f.unlink()
        shutil.rmtree(OC.OUT, ignore_errors=True)

    def tearDown(self):
        for f in ("fake-image-missing", "fake-engine-fail", "fake-cpu-fail", "fake-engine-absent",
                  "fake-docker-calls"):
            p = SCRATCH / f
            if p.is_file():
                p.unlink()

    def test_engine_targets_come_from_build_stamp(self):
        self.assertEqual(OC.engine_targets(), sorted(BS.ENGINE_STAMP_INPUTS))

    def test_no_docker_is_one_plain_line_and_exit_3(self):
        rc, out = run_main(None, [])
        self.assertEqual(rc, 3)
        self.assertIn("NOT RUN", out)
        self.assertEqual([ln for ln in out.splitlines() if ln.strip()], [out.strip()])

    def test_image_built_when_missing_and_no_gpus_ever(self):
        (SCRATCH / "fake-image-missing").write_text("")
        bin_dir = fake_docker(OC.engine_targets())
        rc, out = run_main(bin_dir, ["-j", "4"])
        self.assertEqual(rc, 0, out)
        calls = (SCRATCH / "fake-docker-calls").read_text()
        self.assertIn("build -t", calls)
        run_line = [ln for ln in calls.splitlines() if ln.startswith("run ")][0]
        self.assertNotIn("--gpus", run_line)
        self.assertIn("-v", run_line)

    def test_image_not_built_when_there(self):
        bin_dir = fake_docker(OC.engine_targets())
        rc, out = run_main(bin_dir, [])
        self.assertEqual(rc, 0, out)
        self.assertNotIn("build -t", (SCRATCH / "fake-docker-calls").read_text())

    def test_build_folders_cleaned_without_keep_kept_with_it(self):
        bin_dir = fake_docker(OC.engine_targets())
        rc, _ = run_main(bin_dir, [])
        self.assertEqual(rc, 0)
        self.assertFalse((OC.OUT / "build").exists())
        rc, _ = run_main(bin_dir, ["--keep"])
        self.assertEqual(rc, 0)
        self.assertTrue((OC.OUT / "build").exists())

    def test_failed_engine_target_prints_its_first_error_line(self):
        (SCRATCH / "fake-engine-fail").write_text("maya-mm3")
        bin_dir = fake_docker(OC.engine_targets())
        rc, out = run_main(bin_dir, [])
        self.assertEqual(rc, 1)
        self.assertIn("FAILED maya-mm3: src/x.cu:12:5: error: \"_Float16\" does not name a type", out)
        self.assertIn("FAIL - 1 target(s) failed", out)

    def test_cpu_test_failure_names_each_failed_target(self):
        (SCRATCH / "fake-cpu-fail").write_text("")
        bin_dir = fake_docker(OC.engine_targets())
        rc, out = run_main(bin_dir, [])
        self.assertEqual(rc, 1)
        self.assertIn("FAILED cpu-tests broken_test: x.cpp:7:18: error: '_Float16' was not declared in this scope",
                      out)

    def test_target_the_configure_lacks_is_a_note_not_a_failure(self):
        (SCRATCH / "fake-engine-absent").write_text("maya-metal")
        bin_dir = fake_docker(OC.engine_targets())
        rc, out = run_main(bin_dir, [])
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE maya-metal: not a target of this configure", out)

    def test_run_script_is_valid_bash(self):
        if not shutil.which("bash"):
            self.skipTest("no bash")
        bin_dir = fake_docker(OC.engine_targets())
        rc, _ = run_main(bin_dir, [])
        self.assertEqual(rc, 0)
        p = subprocess.run(["bash", "-n", str(OC.OUT / "run.sh")], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_failed_cpu_targets_parse(self):
        text = ("[1/2] Building CXX object CMakeFiles/a_test.dir/x.cpp.o\n"
                "FAILED: CMakeFiles/a_test.dir/x.cpp.o\n"
                "x.cpp:1:1: error: first\n"
                "[2/2] Linking CXX executable b_test\n"
                "FAILED: b_test\n"
                "/usr/bin/c++ ... -o b_test\n"
                "undefined reference to `f'\n"
                "ninja: build stopped: subcommand failed.\n")
        got = OC.failed_cpu_targets(text)
        self.assertEqual(got, [("a_test", "x.cpp:1:1: error: first"), ("b_test", "undefined reference to `f'")])

    def test_first_error_line_falls_back_to_the_first_line(self):
        self.assertEqual(OC.first_error_line("hello\n\nworld"), "hello")
        self.assertEqual(OC.first_error_line("x\nCMake Error at foo.cmake:2 (message):"),
                         "CMake Error at foo.cmake:2 (message):")


if __name__ == "__main__":
    unittest.main()
