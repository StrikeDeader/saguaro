"""tools/test_old_compiler_check.py - the old-compiler check's own pins (PLAN-old-compiler-gate item 1), against a
FAKE docker: no image is pulled, no container runs, no GPU is touched.  What is pinned: the engine target list
comes from tools/build_stamp.py's ENGINE_STAMP_INPUTS (not typed again), the no-docker exit 3 is one plain line,
the image is built only when missing, docker run carries no --gpus (the cards serve other work), a failed engine
target and the CPU tests' -k 0 log each print their first error line, a target the configure does not have is a
NOTE and not a failure, --keep keeps the build folders, and the generated container script is valid bash.
gate-disk-full-142: both room checks (docker's data folder for the image, the checkout's filesystem for the
build folders) skip with the figures before anything is built when a disk is short; a no-space failure says
"disk full at <path>"; and the image this run builds is removed at its end - also after a failure or an
interrupt - unless it was there before.

    python -m unittest tools.test_old_compiler_check -v
"""
from __future__ import annotations

import contextlib
import io
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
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
    an error line), scratch/fake-cpu-fail making the CPU tests' -k 0 log carry FAILED blocks,
    scratch/fake-engine-absent naming a stamp target the configure does not have (ENGINE-NOT-IN-BUILD),
    scratch/fake-run-disk-full making the run itself die with the daemon's no-space wording (no marker at all),
    and scratch/fake-engine-enospc naming an engine target whose log's error line is a no-space one."""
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
  build)
    if [ -f "{SCRATCH / 'fake-build-disk-full'}" ]; then echo "docker: Error response from daemon: no space left on device"; exit 1; fi
    exit 0 ;;
  rmi)
    if [ -f "{SCRATCH / 'fake-rmi-fail'}" ]; then echo "Error: No such image: saguaro-old-compiler-gate" >&2; exit 1; fi
    exit 0 ;;
  run)
    LOGS="{OC.OUT / 'logs'}"
    mkdir -p "$LOGS" "{OC.OUT / 'build' / 'cuda'}"
    if [ -f "{SCRATCH / 'fake-run-disk-full'}" ]; then
      echo "docker: Error response from daemon: no space left on device"
      exit 1
    fi
    rc=0
    echo "PHASE configure-cuda"
    echo "CONFIGURE cuda rc=0"
    for t in {' '.join(targets)}; do
      if [ -f "{SCRATCH / 'fake-engine-absent'}" ] && [ "$t" = "$(cat "{SCRATCH / 'fake-engine-absent'}")" ]; then
        echo "ENGINE-NOT-IN-BUILD $t"
        continue
      fi
      echo "PHASE engine $t"
      if [ -f "{SCRATCH / 'fake-engine-enospc'}" ] && [ "$t" = "$(cat "{SCRATCH / 'fake-engine-enospc'}")" ]; then
        printf 'c++: fatal error: no space left on device\\n' > "$LOGS/engine-$t.log"
        echo "ENGINE $t rc=1"
        rc=1
      elif [ -f "{SCRATCH / 'fake-engine-fail'}" ] && [ "$t" = "$(cat "{SCRATCH / 'fake-engine-fail'}")" ]; then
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


ROOM_OK = (True, "/var/lib/docker", 100 * 1024 ** 3, OC.IMAGE_MIN_FREE_GB * 1024 ** 3)
CHECKOUT_OK = (True, str(OC.ROOT), 100 * 1024 ** 3, OC.BUILD_MIN_FREE_GB * 1024 ** 3)


class _InterruptPopen:
    """A fake Popen for docker run (gate-disk-full-142 item 3's test): the run streams one line, then
    Ctrl-C's shape lands in wait()."""
    def __init__(self, cmd, **kw):
        self.stdout = io.StringIO("PHASE configure-cuda\n")

    def wait(self):
        raise KeyboardInterrupt

    def terminate(self):
        pass


class _TermPopen:
    """A fake Popen for docker run: a service manager's SIGTERM lands in wait() - the tool's own handler
    turns it into KeyboardInterrupt, so main's finally removes the image this run built."""
    def __init__(self, cmd, **kw):
        self.stdout = io.StringIO("PHASE configure-cuda\n")

    def wait(self):
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(0.05)
        return 0

    def terminate(self):
        pass


def run_main(bin_dir: Path | None, argv: list, env_extra: dict | None = None, room=ROOM_OK,
             buildroom=CHECKOUT_OK, popen=None) -> tuple:
    """main()'s (exit code, printed text) with `bin_dir` on PATH's front (None: PATH without any docker).
    The docker data-folder room check is faked with `room` (ROOM_OK by default) and the checkout's own
    filesystem room with `buildroom` (CHECKOUT_OK by default) so the tests never depend on this box's real
    free space; pass a short room to pin the skip.  `popen` replaces docker run's Popen (the interrupt
    tests); every other docker call still goes through the fake on PATH."""
    import types
    old_path = os.environ.get("PATH", "")
    env_backup = dict(os.environ)
    orig_room = OC.docker_data_room
    orig_checkout_room = OC.checkout_room
    orig_subprocess = OC.subprocess
    # bin_dir None: a PATH with no docker on it at all (the real box HAS docker - the test must not find it)
    os.environ["PATH"] = f"{bin_dir}{os.pathsep}{old_path}" if bin_dir is not None else str(SCRATCH / "empty-bin")
    (SCRATCH / "empty-bin").mkdir(parents=True, exist_ok=True)
    if env_extra:
        os.environ.update(env_extra)
    if room is not None:
        OC.docker_data_room = lambda *a, **k: room
    if buildroom is not None:
        OC.checkout_room = lambda *a, **k: buildroom
    if popen is not None:
        OC.subprocess = types.SimpleNamespace(run=subprocess.run, Popen=popen,
                                              PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rc = OC.main(argv)
    finally:
        OC.docker_data_room = orig_room
        OC.checkout_room = orig_checkout_room
        OC.subprocess = orig_subprocess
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
                  "fake-build-disk-full", "fake-docker-calls", "fake-run-disk-full", "fake-engine-enospc",
                  "fake-rmi-fail"):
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

    def test_skip_leaves_the_step_out_as_skipped_not_pass(self):
        rc, out = run_main(None, ["--skip"])
        self.assertEqual(rc, OC.EXIT_SKIPPED)
        self.assertIn("SKIPPED", out)
        self.assertNotIn("PASS", out)
        self.assertEqual([ln for ln in out.splitlines() if ln.strip()], [out.strip()])

    def test_low_room_in_dockers_data_folder_skips_before_any_build(self):
        (SCRATCH / "fake-image-missing").write_text("")
        bin_dir = fake_docker(OC.engine_targets())
        short = (False, "/var/lib/docker", 1024 ** 3, OC.IMAGE_MIN_FREE_GB * 1024 ** 3)
        rc, out = run_main(bin_dir, [], room=short)
        self.assertEqual(rc, OC.EXIT_SKIPPED)
        self.assertIn("SKIPPED", out)
        self.assertIn("/var/lib/docker", out)
        self.assertIn(f"{OC.IMAGE_MIN_FREE_GB} GB", out)
        self.assertNotIn("build -t", (SCRATCH / "fake-docker-calls").read_text())

    def test_docker_data_room_reads_the_root_and_the_20_gb_need(self):
        import types
        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="/var/lib/docker\n", stderr="")

        ok, root, free, need = OC.docker_data_room(run=fake_run,
                                                    usage=lambda p: types.SimpleNamespace(free=21 * 1024 ** 3))
        self.assertEqual((ok, root, need), (True, "/var/lib/docker", 20 * 1024 ** 3))
        ok, _r, _f, _n = OC.docker_data_room(run=fake_run,
                                              usage=lambda p: types.SimpleNamespace(free=19 * 1024 ** 3))
        self.assertFalse(ok)
        ok, root, free, need = OC.docker_data_room(
            run=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr=""))
        self.assertEqual((ok, root, free), (False, None, None))   # (no folder to check: no blind build)

    def test_checkout_room_reads_the_checkout_and_the_20_gb_need(self):
        import types
        ok, path, free, need = OC.checkout_room(
            usage=lambda p: types.SimpleNamespace(free=21 * 1024 ** 3))
        self.assertEqual((ok, path, need), (True, str(OC.ROOT), 20 * 1024 ** 3))   # (the checkout's own disk)
        ok, _p, _f, _n = OC.checkout_room(usage=lambda p: types.SimpleNamespace(free=19 * 1024 ** 3))
        self.assertFalse(ok)

        def boom(_p):
            raise OSError("no statfs")
        ok, path, free, _n = OC.checkout_room(usage=boom)
        self.assertEqual((ok, path, free), (False, str(OC.ROOT), None))   # (undeterminable: no blind build)

    def test_short_checkout_room_skips_before_any_build(self):
        # (gate-disk-full-142 item 1: the container's build folders are written on the checkout's
        #  filesystem, not into docker's data folder - a short figure there skips too, with the numbers)
        (SCRATCH / "fake-image-missing").write_text("")
        bin_dir = fake_docker(OC.engine_targets())
        short = (False, "/data/llm/box", 1024 ** 3, OC.BUILD_MIN_FREE_GB * 1024 ** 3)
        rc, out = run_main(bin_dir, [], buildroom=short)
        self.assertEqual(rc, OC.EXIT_SKIPPED)
        self.assertIn("SKIPPED", out)
        self.assertIn("/data/llm/box", out)
        self.assertIn(f"{OC.BUILD_MIN_FREE_GB} GB", out)
        self.assertNotIn("PASS", out)
        calls = (SCRATCH / "fake-docker-calls").read_text()
        self.assertNotIn("build -t", calls)
        self.assertNotIn("run ", calls)

    def test_disk_full_in_names_no_space_wordings(self):
        self.assertTrue(OC.disk_full_in("Error: no space left on device"))
        self.assertTrue(OC.disk_full_in("ENOSPC: disk full"))
        self.assertFalse(OC.disk_full_in("error: '_Float16' was not declared"))

    def test_a_disk_full_image_build_is_exit_5_not_a_build_failure(self):
        (SCRATCH / "fake-image-missing").write_text("")
        (SCRATCH / "fake-build-disk-full").write_text("")
        bin_dir = fake_docker(OC.engine_targets())
        rc, out = run_main(bin_dir, [])
        self.assertEqual(rc, OC.EXIT_DISK_FULL)
        self.assertIn("disk full", out)
        self.assertIn("/var/lib/docker", out)

    def test_a_container_run_that_dies_with_no_space_is_exit_5_not_a_build_failure(self):
        # (gate-disk-full-142 item 2: the daemon's no-space wording with no verdict marker - the run's own
        #  failure - says "disk full at <path>", never a build failure on an old PC)
        (SCRATCH / "fake-image-missing").write_text("")
        (SCRATCH / "fake-run-disk-full").write_text("")
        bin_dir = fake_docker(OC.engine_targets())
        rc, out = run_main(bin_dir, [])
        self.assertEqual(rc, OC.EXIT_DISK_FULL)
        self.assertIn("disk full at", out)
        self.assertIn(str(OC.OUT), out)
        self.assertNotIn("FAIL -", out)
        self.assertNotIn("FAILED the run itself", out)

    def test_a_compile_failing_with_no_space_is_exit_5_not_a_build_failure(self):
        # (gate-disk-full-142 item 2: an engine target whose first error line is a no-space one - the log's
        #  wording, not a compile error on an old PC)
        (SCRATCH / "fake-image-missing").write_text("")
        (SCRATCH / "fake-engine-enospc").write_text("maya-mm3")
        bin_dir = fake_docker(OC.engine_targets())
        rc, out = run_main(bin_dir, [])
        self.assertEqual(rc, OC.EXIT_DISK_FULL)
        self.assertIn("FAILED maya-mm3: c++: fatal error: no space left on device", out)
        self.assertIn("disk full at", out)
        self.assertNotIn("FAIL -", out)
        self.assertNotIn("does not build on an old PC", out)

    def test_the_image_this_run_built_is_removed_at_its_end(self):
        # (gate-disk-full-142 item 3: the ~11.4 GB image must not linger on a serving machine's disk)
        (SCRATCH / "fake-image-missing").write_text("")
        bin_dir = fake_docker(OC.engine_targets())
        rc, out = run_main(bin_dir, [])
        self.assertEqual(rc, 0, out)
        self.assertIn(f"rmi {OC.IMAGE}", (SCRATCH / "fake-docker-calls").read_text())
        self.assertIn("is removed", out)

    def test_an_image_that_was_there_before_is_never_removed(self):
        bin_dir = fake_docker(OC.engine_targets())
        rc, _ = run_main(bin_dir, [])
        self.assertEqual(rc, 0)
        self.assertNotIn("rmi", (SCRATCH / "fake-docker-calls").read_text())

    def test_the_built_image_goes_too_after_a_failed_run(self):
        (SCRATCH / "fake-image-missing").write_text("")
        (SCRATCH / "fake-engine-fail").write_text("maya-mm3")
        bin_dir = fake_docker(OC.engine_targets())
        rc, _ = run_main(bin_dir, [])
        self.assertEqual(rc, 1)
        self.assertIn(f"rmi {OC.IMAGE}", (SCRATCH / "fake-docker-calls").read_text())

    def test_a_failed_image_build_leaves_no_image_of_this_run_to_remove(self):
        (SCRATCH / "fake-image-missing").write_text("")
        (SCRATCH / "fake-build-disk-full").write_text("")
        bin_dir = fake_docker(OC.engine_targets())
        rc, _ = run_main(bin_dir, [])
        self.assertEqual(rc, OC.EXIT_DISK_FULL)
        self.assertNotIn("rmi", (SCRATCH / "fake-docker-calls").read_text())

    def test_an_interrupted_run_removes_the_built_image(self):
        (SCRATCH / "fake-image-missing").write_text("")
        bin_dir = fake_docker(OC.engine_targets())
        rc, out = run_main(bin_dir, [], popen=_InterruptPopen)
        self.assertEqual(rc, 130)
        self.assertIn("interrupted", out)
        self.assertIn(f"rmi {OC.IMAGE}", (SCRATCH / "fake-docker-calls").read_text())

    def test_a_sigterm_removes_the_built_image(self):
        # (a service manager's stop must not leave the image behind either - the tool's SIGTERM handler
        #  turns it into the interrupt's shape)
        (SCRATCH / "fake-image-missing").write_text("")
        bin_dir = fake_docker(OC.engine_targets())
        rc, out = run_main(bin_dir, [], popen=_TermPopen)
        self.assertEqual(rc, 130, out)
        self.assertIn(f"rmi {OC.IMAGE}", (SCRATCH / "fake-docker-calls").read_text())

    def test_a_removal_that_fails_is_a_note_not_a_silent_leftover(self):
        (SCRATCH / "fake-image-missing").write_text("")
        (SCRATCH / "fake-rmi-fail").write_text("")
        bin_dir = fake_docker(OC.engine_targets())
        rc, out = run_main(bin_dir, [])
        self.assertEqual(rc, 0, out)
        self.assertIn("could not be removed", out)
        self.assertIn(f"docker rmi {OC.IMAGE}", out)


if __name__ == "__main__":
    unittest.main()
