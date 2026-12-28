"""qfn-u1-fixes-143 F2: built into the host, the moved load half must never end the process.

qfn_engine.cpp is GPU code, so this test pins its shape on the source (and the move proof, which
re-derives the moved span from the base): the two old std::exit(2) sites are guarded on
SAGUARO_QFN_HOST_ENGINE, a flag with no value throws MissingValue and load_args() gives 2 to its
caller with the same line, and only the saguaro_qfn_host target defines the macro - the standalone
strata build still exits 2 at the same line.  No compiler, no card.

    python -m unittest tools.test_qfn_host_load_no_exit -v
"""
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CPP = (REPO / "models/qfn/qfn_engine.cpp").read_text(encoding="utf-8")
HPP = (REPO / "models/qfn/qfn_engine.hpp").read_text(encoding="utf-8")
CMAKE = (REPO / "engines/qfn/CMakeLists.txt").read_text(encoding="utf-8")


def guarded(needle: str) -> str:
    """The text from the first #if defined(SAGUARO_QFN_HOST_ENGINE) before `needle` to its #endif."""
    i = CPP.index(needle)
    start = CPP.rindex("#if defined(SAGUARO_QFN_HOST_ENGINE)", 0, i)
    return CPP[start:CPP.index("#endif", i) + len("#endif")]


class HostNoExitTests(unittest.TestCase):
    def test_no_unguarded_exit_in_the_moved_load(self):
        self.assertEqual(CPP.count("std::exit(2)"), 2,
                         "the moved load's two exit sites, and no new one")
        # every exit sits in the #else half of a SAGUARO_QFN_HOST_ENGINE guard
        for frag in CPP.split("std::exit(2)")[:-1]:
            guard = frag.rsplit("#if defined(SAGUARO_QFN_HOST_ENGINE)", 1)[-1]
            self.assertTrue(guard.startswith("\n") or guard.startswith(" "), guard)
            self.assertIn("\n#else\n", guard, "an exit outside a host guard")

    def test_missing_value_throws_and_the_wrapper_gives_2(self):
        at = CPP.index("throw MissingValue{};")
        self.assertIn('std::fprintf(stderr, "%s needs a value\\n", what);', CPP[at - 120:at])
        seg = guarded("throw MissingValue{};")
        self.assertIn("#else\n                std::exit(2);", seg)   # standalone: same line, exit 2
        self.assertIn("int QfnEngine::load_args_impl(int argc, char** argv)", CPP)
        self.assertIn("int QfnEngine::load_args(int argc, char** argv)", CPP)
        self.assertIn("catch (const MissingValue&) {\n        return 2;", CPP)
        self.assertIn("int load_args_impl(int argc, char** argv);", HPP)

    def test_bad_draft_value_returns_2_in_the_host(self):
        i = CPP.index('--draft takes mtp, dflash2 or dmtp')
        seg = CPP[i:CPP.index("#endif", i) + len("#endif")]
        self.assertIn("#if defined(SAGUARO_QFN_HOST_ENGINE)", seg)
        self.assertIn("return 2;", seg)
        self.assertIn("#else", seg)
        self.assertIn("std::exit(2);", seg)

    def test_only_the_host_library_defines_the_macro(self):
        self.assertEqual(CMAKE.count("SAGUARO_QFN_HOST_ENGINE"), 1)
        self.assertIn("target_compile_definitions(saguaro_qfn_host PRIVATE SAGUARO_QFN_HOST_ENGINE=1)", CMAKE)
        # the macro is a compile-time host marker, not an env read
        self.assertNotIn('getenv("SAGUARO_QFN_HOST_ENGINE")', CPP)

    def test_the_move_proof_still_agrees(self):
        r = subprocess.run([sys.executable, str(REPO / "tools/qfn_host_move_proof.py")],
                           cwd=REPO, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
