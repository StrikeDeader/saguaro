"""tools/test_engine_env_names.py - DeepSeek's (and ERNIE's) and Hy4's engines read only SAGUARO_DS4_* / SAGUARO_HY4_*
settings, and saguaro.py's start rewrites a config's bare DS4_* / HY4_* env keys to them.

  * the engine sources: no getenv / setenv / _putenv_s of a bare "DS4_..." / "HY4_..." literal, no bare name built
    inside a getenv( ... ), and no SAGUARO_-then-bare fallback (`v != nullptr ? v : std::getenv(name)`);
  * migrate_engine_env_names on the key shapes of mangonel's live DeepSeek and Hy4 configs.

CPU only: python -m unittest tools.test_engine_env_names -v
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import saguaro as maya  # noqa: E402

TREES = ("src", "include", "tests")
EXT = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".inc", ".mm"}
BAD = [
    re.compile(r'\b(?:getenv|setenv|_putenv_s)\s*\(\s*"(?:DS4|HY4)_'),
    re.compile(r'getenv\s*\(\s*\(\s*(?:std::string\()?\s*"(?:DS4|HY4)_'),
    re.compile(r'\?\s*v\s*:\s*std::getenv\(\s*(?:name|k)\s*\)'),
    re.compile(r'if\s*\(\s*v\s*==\s*nullptr\s*\)\s*v\s*=\s*std::getenv\(\s*name\s*\)'),
]


class EngineSources(unittest.TestCase):
    def test_no_bare_reads(self):
        hits = []
        for tree in TREES:
            for p in sorted((ROOT / tree).rglob("*")):
                if p.suffix not in EXT or not p.is_file():
                    continue
                for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
                    if line.lstrip().startswith("//"):
                        continue
                    if any(b.search(line) for b in BAD):
                        hits.append(f"{p.relative_to(ROOT)}:{i}: {line.strip()[:120]}")
        self.assertEqual(hits, [], "bare DS4_*/HY4_* env reads (use saguaro_env(\"DS4_X\") or \"SAGUARO_DS4_X\"):\n"
                         + "\n".join(hits))

    @unittest.skipIf(os.name == "nt",
                     "the fixture sets the environment with POSIX setenv/unsetenv, which the Windows C++ "
                     "toolchains do not declare - the header itself is portable, and the guarantee is "
                     "tested on every POSIX box")
    def test_helper_has_no_fallback(self):
        # (was a pin over the header's text; P1 item 7: it runs - a TU against the real header, host-compiled,
        # no GPU: the prefixed name answers, the bare one never does, and nothing falls back to it.  The old
        # text pin's "exactly one getenv(" guarded EVERY name; the fixture loops the same guarantee over the
        # DS4_ and HY4_ families and one name outside them - the review's F5: a fallback added for any other
        # name answers here, not only for DS4_READ_HELP.)
        compiler = shutil.which("c++") or shutil.which("g++")
        if compiler is None:
            self.skipTest("a host C++ compiler is needed")
        fixture = r"""
#include "saguaro/platform/saguaro_env.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>
int main() {
    const char* names[] = {"DS4_READ_HELP", "DS4_BORROW", "HY4_HOT", "HY4_SLOT_GB", "GLM_SPLIT"};
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
        const std::string name = names[i], prefixed = "SAGUARO_" + name;
        setenv(prefixed.c_str(), "prefixed", 1);
        setenv(name.c_str(), "bare", 1);
        if (std::string(maya::platform::saguaro_env(name.c_str())) != "prefixed") return (int) (10 + i);
        unsetenv(prefixed.c_str());                      // (the bare name standing: it never answers)
        if (maya::platform::saguaro_env(name.c_str()) != nullptr) return (int) (20 + i);
    }
    if (maya::platform::saguaro_env("DS4_NEVER_SET") != nullptr) return 3;
    std::printf("env helper OK\n");
    return 0;
}
"""
        scratch = ROOT / "scratch"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            src, exe = Path(d) / "env_helper.cpp", Path(d) / "env_helper"
            src.write_text(fixture, encoding="utf-8")
            build = subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                                    "-I", str(ROOT / "include"), str(src), "-o", str(exe)],
                                   capture_output=True, text=True, timeout=120)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("env helper OK", run.stdout)


class Migration(unittest.TestCase):
    def test_live_deepseek_shape(self):
        cfg = {"exe": "/opt/llm/saguaro/bin/saguaro-ds4", "env": {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "DS4_BORROW": "1", "DS4_READ_HELP": "0:2,1:3", "DS4_READER": "1",
            "SAGUARO_DS4_DRAFT_VRAM": "32", "SAGUARO_DS4_SLOT_KEEP": "1"}}
        self.assertTrue(maya.migrate_engine_env_names(cfg))
        self.assertEqual(cfg["env"], {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "SAGUARO_DS4_DRAFT_VRAM": "32",
                                      "SAGUARO_DS4_SLOT_KEEP": "1", "SAGUARO_DS4_BORROW": "1",
                                      "SAGUARO_DS4_READ_HELP": "0:2,1:3", "SAGUARO_DS4_READER": "1"})
        self.assertFalse(maya.migrate_engine_env_names(cfg))   # (idempotent)

    def test_live_hy4_shape(self):
        cfg = {"env": {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "HY4_HOT": "1", "HY4_Q4X": "0", "HY4_SLOT_GB": "16",
                       "HY4_VISION_F16": "1", "HY4_HOT_FILE": "data/x.bin"}}
        self.assertTrue(maya.migrate_engine_env_names(cfg))
        self.assertEqual(sorted(cfg["env"]), ["CUDA_DEVICE_ORDER", "SAGUARO_HY4_HOT", "SAGUARO_HY4_HOT_FILE",
                                              "SAGUARO_HY4_Q4X", "SAGUARO_HY4_SLOT_GB", "SAGUARO_HY4_VISION_F16"])

    def test_saguaro_twin_wins(self):
        cfg = {"env": {"DS4_READ_HELP": "bare", "SAGUARO_DS4_READ_HELP": "prefixed"}}
        self.assertTrue(maya.migrate_engine_env_names(cfg))
        self.assertEqual(cfg["env"], {"SAGUARO_DS4_READ_HELP": "prefixed"})

    def test_setup_again_keeps_one_key(self):
        # (a setup again: the layout's SAGUARO_ name, then the old config's bare one - one key, the config's value)
        env = maya.merge_env({"SAGUARO_HY4_HOT": "1", "SAGUARO_HY4_Q4X": "1"}, {"HY4_Q4X": "0", "HY4_SLOT_GB": "16"})
        self.assertEqual(env, {"SAGUARO_HY4_HOT": "1", "SAGUARO_HY4_Q4X": "0", "SAGUARO_HY4_SLOT_GB": "16"})
        # (--env DS4_X= drops the renamed key too)
        with mock.patch.object(maya, "warn"):
            drop = maya.parse_env(["DS4_BORROW="])
        self.assertEqual(maya.merge_env({"DS4_BORROW": "1"}, drop), {})

    def test_engine_env_flag_renames_and_warns(self):
        with mock.patch.object(maya, "warn") as w:
            self.assertEqual(maya.parse_env(["DS4_READER=1"]), {"SAGUARO_DS4_READER": "1"})
        self.assertTrue(w.called)

    def test_nothing_to_do(self):
        for cfg in ({}, {"env": None}, {"env": {"SAGUARO_GLM_SPLIT": "1", "MM3_X": "1"}}):
            self.assertFalse(maya.migrate_engine_env_names(cfg))


if __name__ == "__main__":
    unittest.main()
