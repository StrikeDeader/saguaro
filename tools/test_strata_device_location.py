"""tools/test_strata_device_location.py - where the HIP build writes strata-device = where serve/ runs it.

serve/qfn_engine.py's hip_auto_devices runs `strata-device --list-devices` from the engine's own folder
(Path(exe).with_name("strata-device")).  Under the one-CMake HIP build the top project's strata-device is
another, older tool in build/ (no --list-devices), so engines/qfn builds its own as strata-device-qfn with the
file name strata-device in its binary dir - the folder the engine (target strata, OUTPUT_NAME saguaro-qfn)
lands in, build/qfn/.  This pins both halves: the CMake that writes it, and the server that reads it.
CPU only: no CMake run, no HIP; the server half runs a fake strata-device script.
"""
from __future__ import annotations

import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]


def _text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


class TheBuildWritesItBesideTheEngine(unittest.TestCase):
    def test_engines_qfn_builds_its_own_device_tool_on_hip_under_the_top_project(self):
        cm = _text("engines/qfn/CMakeLists.txt")
        m = re.search(r"if\(NOT TARGET strata-device\).*?elseif\(SAGUARO_ENABLE_HIP\)(.*?)endif\(\)", cm, re.S)
        self.assertIsNotNone(m, "engines/qfn: the HIP branch for a taken strata-device name")
        block = m.group(1)
        self.assertIn("add_executable(strata-device-qfn src/core/device_main.cpp)", block)
        self.assertRegex(block, r"OUTPUT_NAME strata-device\b")
        self.assertIn("RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}", block)

    def test_the_engine_lands_in_the_same_binary_dir(self):
        cm = _text("engines/qfn/CMakeLists.txt")
        self.assertIn("set_target_properties(strata PROPERTIES OUTPUT_NAME saguaro-qfn)", cm)
        # (no output-directory override on the engine: it is written to engines/qfn's binary dir, as the device tool)
        self.assertNotRegex(cm, r"set_target_properties\(strata\s[^)]*RUNTIME_OUTPUT_DIRECTORY")

    def test_the_top_hip_branch_builds_it_with_saguaro_qfn(self):
        cm = _text("CMakeLists.txt")
        i = cm.index("elseif(SAGUARO_QFN AND MAYA_ENABLE_HIP)")
        hip = cm[i:cm.index("endif()", cm.index("add_custom_target(saguaro-qfn", i))]
        self.assertIn("add_subdirectory(engines/qfn ${CMAKE_CURRENT_BINARY_DIR}/qfn EXCLUDE_FROM_ALL)", hip)
        self.assertRegex(hip, r"add_custom_target\(saguaro-qfn DEPENDS strata strata-device-qfn\)")


@unittest.skipIf(os.name == "nt", "the fake tool is a shell script")
class TheServerRunsItFromTheEnginesFolder(unittest.TestCase):
    def test_hip_auto_devices_runs_the_tool_beside_the_engine(self):
        from serve import qfn_engine as Q
        with tempfile.TemporaryDirectory(dir=ROOT / "scratch" if (ROOT / "scratch").is_dir() else None) as d:
            qfn = Path(d) / "build" / "qfn"                     # (the build dir the HIP setup writes)
            qfn.mkdir(parents=True)
            exe = qfn / "saguaro-qfn"
            exe.write_text("#!/bin/sh\nexit 0\n")
            tool = qfn / "strata-device"
            tool.write_text("#!/bin/sh\n[ \"$1\" = --list-devices ] || exit 2\n"
                            "echo 'device 0: AMD Radeon Graphics'\necho '  arch gfx1036, 2.0 GiB'\n"
                            "echo '  cannot run: no code for gfx1036'\n"
                            "echo 'device 1: AMD Radeon RX 9070 XT'\necho '  arch gfx1201, 15.9 GiB'\n")
            os.chmod(exe, 0o755)
            os.chmod(tool, 0o755)
            visible = Q.hip_auto_devices({"backend": "hip", "exe": str(exe)}, {})
            self.assertEqual(visible, [1])                      # (the tool ran: the chip it cannot run is hidden)
            os.remove(tool)                                     # (in build/ instead - the bug: nothing is asked)
            (Path(d) / "build" / "strata-device").write_text(tool.name)
            self.assertIsNone(Q.hip_auto_devices({"backend": "hip", "exe": str(exe)}, {}))


if __name__ == "__main__":
    unittest.main()
