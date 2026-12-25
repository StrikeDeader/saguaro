"""tools/test_qfn_build_sh.py - tools/qfn/build.sh is a THIN WRAPPER over tools/build.py now (U4: one build
entry point for every backend - the setup's own configure lines, tools/build.py's --backend cuda / hip / metal).
What is tested here is the wrapper's own job: its CLI (--cuda / --arch / VISION=1 / QFN_GGML_DIR, the old
option names) mapped onto tools/build.py's, --help, and the usage errors - driven with a fake python3 that
records its arguments, so nothing builds, no compiler, no GPU, no network.  The configure lines themselves are
tools/test_build_py.py's (they are saguaro.py's, the setup's own).  The Pascal / Volta on CUDA 13 refusal moved
into the setup's path (saguaro.cuda_arch_refusal, via toolchain_for) and is tested there and in
tools/test_build_py.py.

    python -m unittest tools.test_qfn_build_sh -v
"""
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / "scratch" / ("test-qfn-build-sh-%d" % os.getpid())
# (a copy, in a tree with no .venv: the wrapper takes its own tree's .venv/bin/python before the fake python3 on PATH,
#  so in a checkout or an install that has one the real tools/build.py ran)
BUILD_SH = SCRATCH / "tree" / "tools" / "qfn" / "build.sh"


def setUpModule():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    BUILD_SH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "tools" / "qfn" / "build.sh", BUILD_SH)
    fake = SCRATCH / "fakebin"
    fake.mkdir(exist_ok=True)
    p = fake / "python3"
    p.write_text('#!/bin/sh\nprintf "%s\\n" "$@" >> "$FAKE_PY_LOG"\nexit 0\n', encoding="utf-8")
    p.chmod(0o755)


def tearDownModule():
    shutil.rmtree(SCRATCH, ignore_errors=True)


def run(*args, env_extra=None):
    """build.sh with a fake python3 on PATH: its argv (the tools/build.py call it execs) in FAKE_PY_LOG."""
    log = SCRATCH / "py-args.txt"
    log.unlink(missing_ok=True)
    env = dict(os.environ, PATH="%s:%s" % (SCRATCH / "fakebin", os.environ.get("PATH", "")),
               FAKE_PY_LOG=str(log), SAGUARO_SH="1")
    if env_extra:
        env.update(env_extra)
    p = subprocess.run(["bash", str(BUILD_SH), *[str(a) for a in args]],
                       capture_output=True, text=True, timeout=60, env=env)
    return p.returncode, p.stdout + p.stderr, (log.read_text(encoding="utf-8").splitlines() if log.exists() else [])


@unittest.skipIf(os.name == "nt", "the tests drive build.sh under bash; Windows' bash is the WSL stub - with "
                 "no distribution installed, every call ends in its store message")
class TheWrapperCallsTheOneRecipe(unittest.TestCase):
    def test_it_execs_tools_build_py_with_the_setup_path(self):
        rc, out, args = run(SCRATCH / "b1", "--cuda", "/usr/local/cuda-12.8", "--arch", "61, 70")
        self.assertEqual(rc, 0, out)
        self.assertTrue(args[0].endswith("tools/build.py"), args)      # (the recipe: tools/build.py)
        self.assertIn("--backend", args)
        self.assertIn("cuda", args)
        self.assertEqual(args[args.index("--backend") + 1], "cuda")
        self.assertEqual(str(SCRATCH / "b1"), args[1])                 # (the build dir, as given)

    def test_cuda_folder_becomes_its_nvcc_and_a_binary_stays(self):
        rc, out, args = run(SCRATCH / "b2", "--cuda", "/usr/local/cuda-12.8", "--arch", "75")
        self.assertEqual(rc, 0, out)
        self.assertEqual(args[args.index("--nvcc") + 1], "/usr/local/cuda-12.8/bin/nvcc")
        rc, out, args = run(SCRATCH / "b3", "--cuda", "/usr/local/cuda-13.1/bin/nvcc")
        self.assertEqual(rc, 0, out)
        self.assertEqual(args[args.index("--nvcc") + 1], "/usr/local/cuda-13.1/bin/nvcc")

    def test_arch_goes_on(self):
        rc, out, args = run(SCRATCH / "b4", "--arch", "61,70")
        self.assertEqual(rc, 0, out)
        self.assertEqual(args[args.index("--arch") + 1], "61,70")

    def test_no_cuda_means_the_probes_default(self):
        """No --cuda: nothing is pinned - tools/build.py's default is the setup's own toolkit probe."""
        rc, out, args = run(SCRATCH / "b5")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("--nvcc", args)

    def test_vision_one_builds_the_picture_reader(self):
        rc, out, args = run(SCRATCH / "b6", env_extra={"VISION": "1"})
        self.assertEqual(rc, 0, out)
        self.assertIn("--vision", args)

    def test_qfn_ggml_dir_still_overrides_the_checkout(self):
        rc, out, args = run(SCRATCH / "b7", env_extra={"QFN_GGML_DIR": str(SCRATCH / "my llama")})
        self.assertEqual(rc, 0, out)
        self.assertEqual(args[args.index("--llama-dir") + 1], str(SCRATCH / "my llama"))

class ItsOwnManners(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "run() drives build.sh under bash; Windows' bash is the WSL stub - with "
                     "no distribution installed, every call ends in its store message")
    def test_help_lists_the_options_and_names_the_recipe(self):
        rc, out, _ = run("--help")
        self.assertEqual(rc, 0)
        self.assertIn("--cuda", out)
        self.assertIn("--arch", out)
        self.assertNotIn("--geo", out)
        self.assertIn("tools/build.py", out)

    @unittest.skipIf(os.name == "nt", "run() drives build.sh under bash; Windows' bash is the WSL stub - with "
                     "no distribution installed, every call ends in its store message")
    def test_build_dir_twice_is_a_usage_error(self):
        rc, out, _ = run(SCRATCH / "b8", SCRATCH / "b9")
        self.assertNotEqual(rc, 0)
        self.assertIn("build dir given twice", out)

    @unittest.skipIf(os.name == "nt", "run() drives build.sh under bash; Windows' bash is the WSL stub - with "
                     "no distribution installed, every call ends in its store message")
    def test_no_build_dir_is_a_usage_error(self):
        rc, out, _ = run()
        self.assertNotEqual(rc, 0)

    def test_the_note_sends_users_to_the_setup(self):
        """issue #1 item 9, still: the script a reporter finds by searching the repo says plainly that users
        build with ./saguaro.sh --setup - and (U4) that there is one recipe now, tools/build.py's."""
        head = "\n".join(BUILD_SH.read_text(encoding="utf-8").splitlines()[:12])
        self.assertIn("USERS build with ./saguaro.sh --setup", head)
        self.assertIn("tools/build.py", head)
        self.assertIn("one build entry point", head)


if __name__ == "__main__":
    unittest.main(verbosity=2)