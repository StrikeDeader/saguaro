"""The QFN sub-build (engines/qfn) joined the top build with add_subdirectory in PLAN-migration P1.3 (One CMake):
one cmake process, one shared cache - it is no longer an ExternalProject, and the ninja hand-off it used to need
is gone with it.  The old block that found the ninja stays in CMakeLists.txt under SAGUARO_QFN, dead - nothing
reads its _qfn_ninja / _qfn_make now that the ExternalProject's CMAKE_ARGS are gone - pinned here until it is
retired (the make program is never handed down: make handed to a Ninja sub-build failed an update, "Ninja 1.3 or
newer", on a build folder made with make - an install from before 1.2.1).

The sub-build's arch-list block (CMakeLists.txt's SAGUARO_QFN branch: which architectures engines/qfn is
configured for) is checked by running the real block under `cmake -P`: the build's own 75+ archs go to the engine
(the RTX 3070 / sm_86 fix - the engine used to be built for a hardcoded sm_75 on any list naming a 75+ card, and
the card then ran the JIT of that PTX, whose __CUDA_ARCH__ >= 800 kernels are traps), the all-pre-Turing list
keeps the Pascal / Volta tier, and `all` / `all-major` expand to the compiler's list first (REVIEW-RESULT M-1 /
M-2).  No CUDA, no GPU; the probe script is written under scratch/ - the worktree's own gitignored scratch, not a
temp folder outside it.

    python -m unittest tools.test_qfn_cmake -v
"""
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class QfnSubBuild(unittest.TestCase):
    def test_the_sub_build_gets_a_ninja(self):
        text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertNotIn("-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}", text)       # (make's path when this build is make's)
        self.assertIn("find_program(SAGUARO_QFN_NINJA NAMES ninja ninja-build", text)
        self.assertIn('if(CMAKE_GENERATOR MATCHES "Ninja")', text)                 # (its own ninja: the setup's, off the PATH)
        # (the two ExternalProject-mechanism counts that used to stand here - ${_qfn_make_arg} and the HIP
        #  CMAKE_ARGS string - went with 47ab908bcd's add_subdirectory: both count 0 in CMakeLists.txt now,
        #  REVIEW-RESULT F-1)

    def test_the_host_compiler_goes_to_the_sub_build_on_every_arch_list(self):
        """U4: the outer build's pinned host compiler (--host-compiler, or the setup's pick) reaches engines/qfn's
        nvcc on every arch list - before, only the all-pre-Turing branch passed it, so an explicit host compiler
        on a T4 build left the sub-build's nvcc on the default g++ ('unsupported GNU version' mid-compile).  The
        C/C++ compilers stay the Pascal branch's own (it pins them even with no host compiler given)."""
        text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertEqual(text.count("list(APPEND _qfn_extra -DCMAKE_CUDA_HOST_COMPILER=${CMAKE_CUDA_HOST_COMPILER})"), 1)
        self.assertNotIn("set(_qfn_extra -DCMAKE_C_COMPILER", text)                # (the old Pascal-only form)
        self.assertEqual(text.count("list(APPEND _qfn_extra -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}"), 1)
        # (the forwarding stands before the Pascal / Volta branch, so both arch lists get it)
        self.assertLess(text.index("list(APPEND _qfn_extra -DCMAKE_CUDA_HOST_COMPILER"),
                        text.index('message(STATUS "Saguaro: saguaro-qfn for sm_${_qfn_old}'))


class QfnArchList(unittest.TestCase):
    """The engines/qfn arch-list block (CMakeLists.txt's qfn_engine rule: which architectures the sub-build is
    configured for) under `cmake -P` - the house idiom of test_setup_clangcl.py's QfnSubbuildForwarding: the real
    block is sliced out of CMakeLists.txt, so a later edit that changes what engines/qfn is built for fails here
    (REVIEW-RESULT M-2: the root-cause fix had only the gitignored scratch check; the plan's CPU test, engines/qfn
    image_arch_test, covers the selection rule, not this pass-through).  The rules pinned: the build's own 75+ archs
    go to the engine (the RTX 3070 / sm_86 fix - a hardcoded sm_75 engine on an sm_86 card ran the JIT of that PTX,
    whose __CUDA_ARCH__ >= 800 kernels are traps), the all-pre-Turing list keeps the Pascal / Volta tier, and
    `all` / `all-major` expand to the compiler's list first (REVIEW-RESULT M-1).  CPU-only: no CUDA, no GPU; the
    probe script is written under scratch/ - the worktree's own gitignored scratch, not a temp folder outside it."""

    ALL = "50;60;61;70;72;75;80;86;89;90;100;120"     # (a CUDA 12.x toolkit's own CMAKE_CUDA_ARCHITECTURES_ALL)
    ALL_MAJOR = "75;80;86;89;90;100;120"

    def block(self):
        text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("  set(_qfn_gen Ninja)", text)
        self.assertIn('  if(_qfn_gen MATCHES "Makefiles")', text)
        start = text.index("  set(_qfn_gen Ninja)")
        end = text.index('  if(_qfn_gen MATCHES "Makefiles")')
        self.assertLess(start, end)
        return text[start:end]

    def archs(self, arch_list, all_list=None, all_major_list=None):
        """The block over one _maya_archs list; returns (the _qfn_archs it ends with, the branch it took)."""
        cmake = shutil.which("cmake")
        if cmake is None:
            self.skipTest("no cmake on PATH")
        script = (f'set(_maya_archs "{arch_list}")\n'
                  + (f'set(CMAKE_CUDA_ARCHITECTURES_ALL "{all_list}")\n' if all_list is not None else "")
                  + (f'set(CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR "{all_major_list}")\n'
                     if all_major_list is not None else "")
                  + self.block()
                  # (the block joins with the $<SEMICOLON> generator expression, which stays literal under cmake -P
                  #  - there is no generator to expand it; normalise it back to the list the sub-build is given)
                  + 'string(REPLACE "$<SEMICOLON>" ";" _qfn_shown "${_qfn_archs}")\n'
                  + 'message(STATUS "QFN_ARCHS [${_qfn_shown}]")\n')
        scratch = ROOT / "scratch"
        scratch.mkdir(exist_ok=True)
        path = scratch / "qfn_arch_list_probe.cmake"
        try:
            path.write_text(script, encoding="utf-8")
            r = subprocess.run([cmake, "-P", str(path)], capture_output=True, text=True)
        finally:
            path.unlink(missing_ok=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        got = [ln.split("QFN_ARCHS [", 1)[1].split("]", 1)[0]
               for ln in r.stdout.splitlines() if "QFN_ARCHS [" in ln]
        self.assertEqual(len(got), 1, r.stdout)
        if "Pascal / Volta tier" in r.stdout:
            branch = "old"
        elif "(this build's arch list)" in r.stdout:
            branch = "new"
        else:
            branch = "none"
        return got[0], branch

    def test_the_3070_case_builds_the_engine_for_the_cards_own_arch(self):
        """The reported bug: an 86 list (the RTX 3070's own arch) must give engines/qfn 86 - it used to get the
        seeded 75, and the card then ran the JIT of the compute_75 PTX, whose sm_80-gated kernels are traps
        ("unspecified launch failure" before the first token)."""
        self.assertEqual(self.archs("86"), ("86", "new"))

    def test_the_t4_box_and_a_50_90_card_are_their_own_archs(self):
        self.assertEqual(self.archs("75"), ("75", "new"))
        self.assertEqual(self.archs("120"), ("120", "new"))

    def test_the_all_pre_turing_list_keeps_the_pascal_volta_tier(self):
        self.assertEqual(self.archs("61"), ("61", "old"))
        self.assertEqual(self.archs("61;70"), ("61;70", "old"))

    def test_a_mixed_list_keeps_its_pre_turing_cards_out_of_the_engine(self):
        """61;86 gives the engine 86 - the 75+ archs of the list - not the seeded 75 it got before the fix (wrong
        for both cards: the 61 got no image, the 86 the JIT trap).  saguaro.py warns about such a list."""
        self.assertEqual(self.archs("61;86"), ("86", "new"))
        self.assertEqual(self.archs("60;86"), ("86", "new"))
        self.assertEqual(self.archs("70;75"), ("75", "new"))

    def test_a_dual_card_list_and_a_suffixed_entry_go_through_as_given(self):
        self.assertEqual(self.archs("86;89"), ("86;89", "new"))
        self.assertEqual(self.archs("86-real"), ("86-real", "new"))

    def test_an_empty_list_still_falls_through_to_the_seeded_75(self):
        self.assertEqual(self.archs(""), ("75", "none"))

    def test_a_non_numeric_entry_goes_through_as_given(self):
        self.assertEqual(self.archs("default"), ("default", "new"))

    def test_all_and_all_major_expand_to_the_compilers_list(self):
        """REVIEW-RESULT M-1: the words reached engines/qfn verbatim - a build for every arch the toolkit knows,
        where the pre-change block gave it 75.  They now expand as the saguaro-ik2 / saguaro-ling filters do, and
        the expansion's pre-Turing entries still fall to the tier's own filter, so they stay out of the engine as
        a mixed list keeps them out."""
        self.assertEqual(self.archs("all", all_list=self.ALL),
                         ("75;80;86;89;90;100;120", "new"))
        self.assertEqual(self.archs("all-major", all_major_list=self.ALL_MAJOR),
                         ("75;80;86;89;90;100;120", "new"))

    def test_all_with_no_compilers_list_to_expand_to_goes_through(self):
        """The sibling filters' fallback (anything else: as CMake gives it): with CMAKE_CUDA_ARCHITECTURES_ALL
        unset, the word itself goes to engines/qfn, whose own validation loop tolerates it."""
        self.assertEqual(self.archs("all"), ("all", "new"))


if __name__ == "__main__":
    unittest.main()
