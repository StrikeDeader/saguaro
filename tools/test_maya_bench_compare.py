"""tools/test_maya_bench_compare.py - the --bench --compare harness defects the 1.2.5 release sweep found (12-01,
PLAN-h1-compare-harness.md): conversations kept between rounds (the fixed bench prompts read back as a kept
conversation, ~7 tok/s prompt lines from round 2 on), the other checkout built from only part of this build's
CMake cache (a HIP configure without its CMAKE_PREFIX_PATH, a renamed option the old tree never sees, a standalone
engines/qfn build folder that cannot build at all), and the INFO start check refusing a pair whose expert arena
differs by a few slots.

And PLAN-g3-compare-parallel (issue #30, found 12-20): the speed gate's A/B now measures several conversations at
once.  The several-at-once rounds' figures aggregate to a per-answer tok/s (the per-row decode figure) and the
engine total per N (maya_bench.parallel_summary), reach the compare line and the bench table as "1 / 2 / 4 at
once" arms (compare_line, parallel_compare_section), and the gate reads and judges them (gate/g3's parse_lines /
pass_rule) by the same same-build noise band as the solo rows.  bench() plans those rounds for an A/B only when
the config has >= 2 places and --bench-parallel is on, and bench_compare() rides them in every session.  The G3
coverage list marks the multi-chat arm measured.

And PLAN-g3-baseline-tag-build (the Mac's G3 tag form): --compare <tag> builds the baseline through the baseline
version's OWN build entry - on the Mac engines/qfn's one CMake with -DSAGUARO_BACKEND=metal from MU-8 on (the
cache's home is engines/qfn), engines/qfn/metal's own project on a pre-MU-8 baseline (other_root falls back to it
when that checkout carries no backend_metal.cmake hook but does carry metal/CMakeLists.txt - the MU-8 review's
F1) - with the target THAT project names (cmake_target_for_program reads it from the checked-out tree's
CMakeLists), not the top project's saguaro-qfn, which no version's top project has on Metal; and bench_build_dir
hands other_root the exe's own folder whenever it holds the cache, so a Mac install's shared build-metal/ (with
maya-metal's top cache beside the metal engine's own) can no longer send the tag form down the top-project path.

No GPU, no network, no engine process; git and subprocess are mocked where a real one would run (the A/B's
orchestrators run over the fakes tools/test_bench.py's harness provides - a fake session stands in for the
engine, so no card is touched).

    python -m unittest tools.test_maya_bench_compare -v
"""
import contextlib
from pathlib import Path
import io
import json
import os
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent),
                str(Path(__file__).resolve().parent / "gate")]
import maya_bench as MB  # noqa: E402
import saguaro as maya  # noqa: E402
import g3 as G3  # noqa: E402  (tools/gate: the compare-line parser the A/B's several-at-once arms ride)
from test_bench import (_barred, _no_subprocess, _fake_session, _fake_summary,  # noqa: E402
                        _qfn_cfg, _fake_tokenizer_module)

# (tests-ignore-card-hold: --bench takes a card hold (CH.ProcessHold): with a hold live on the machine the tests
#  went red on it (HeldError), and the tests' own holds landed in the machine's real hold folder.  The module's
#  holds go to an empty SAGUARO_HOLD_DIR folder - the pattern tools/test_maya_hip.py already uses.)
_HOLDS = tempfile.TemporaryDirectory()
_HOLD_ENV = patch.dict(os.environ, {"SAGUARO_HOLD_DIR": _HOLDS.name})


def setUpModule():
    _HOLD_ENV.start()   # --bench takes a card hold: never in this machine's real hold folder


def tearDownModule():
    _HOLD_ENV.stop()
    _HOLDS.cleanup()


class KeptConversations(unittest.TestCase):
    """Defect 1: a slot/session folder the engine keeps conversations in is shared between the rounds and between
    the two sides of an A/B (both run on the same pack).  Every --compare session must start with empty ones, in a
    throwaway folder, without touching the user's own conversations."""

    def test_named_slot_dirs_redirect(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "r1-this"
            c = MB.throwaway_conversations({"env": {"SAGUARO_DS4_SLOT_DIR": "/models/x/var/slots",
                                                    "SAGUARO_DS4_SLOT_KEEP": "1"}, "args": []}, f)
            self.assertEqual(c["env"]["SAGUARO_DS4_SLOT_DIR"], str(f))
            self.assertEqual(c["env"]["SAGUARO_DS4_SLOT_KEEP"], "1")      # (only the folder moves; keeping stays set)
            self.assertTrue(f.is_dir())                                   # (fresh: the engine finds it empty)

    def test_default_folders_redirect_when_unnamed(self):
        # GLM and DeepSeek keep conversations without the config naming a folder (their default is the SHARED
        # pack's); the round-2 read-back happened on exactly such configs, so the redirect cannot wait for one
        for fam, key in (("glm", "SAGUARO_GLM_SLOT_DIR"), ("deepseek", "SAGUARO_DS4_SLOT_DIR")):
            with tempfile.TemporaryDirectory() as d:
                c = MB.throwaway_conversations({"args": []}, Path(d) / "r", fam)
                self.assertEqual(c["env"][key], str(Path(d) / "r"))

    def test_engines_that_save_only_when_named_get_nothing_unnamed(self):
        with tempfile.TemporaryDirectory() as d:
            c = MB.throwaway_conversations({"env": {"SAGUARO_MM3_SLOT_DIR": "/x/slots"}, "args": []},
                                           Path(d) / "r", "minimax")
            self.assertEqual(c["env"]["SAGUARO_MM3_SLOT_DIR"], str(Path(d) / "r"))
            c2 = MB.throwaway_conversations({"args": []}, Path(d) / "r2", "minimax")
            self.assertFalse(any(str(k).endswith("_SLOT_DIR") for k in c2.get("env") or {}))

    def test_qfn_session_dir_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "r"
            c = MB.throwaway_conversations({"args": ["--pack", "/m/p", "--session-dir", "/m/p/var/sessions",
                                                     "--batch", "2", "--session-dir", "/m/p/var/sessions-2"],
                                            "user_args": ["--session-dir", "/other/sessions"]}, f, "qfn")
            a = c["args"]
            self.assertEqual(a[a.index("--session-dir") + 1], str(f))     # (the config's own folder, replaced)
            self.assertEqual(a[a.index("--batch") + 1], "2")              # (... the rest of it, left alone)
            self.assertEqual(c["user_args"], ["--session-dir", str(f)])   # (user_args win at the real start)
            # and every occurrence, not only the first: the engine keeps the LAST --session-dir it parses
            self.assertEqual([a[i + 1] for i, x in enumerate(a) if x == "--session-dir"], [str(f), str(f)])

    def test_original_config_untouched(self):
        cfg = {"args": ["--session-dir", "/m/s"], "env": {"SAGUARO_DS4_SLOT_DIR": "/m/slots"}}
        with tempfile.TemporaryDirectory() as d:
            MB.throwaway_conversations(cfg, Path(d) / "r", "qfn")
        self.assertEqual(cfg["args"], ["--session-dir", "/m/s"])          # (a deep copy: the bench's own cfg stays)
        self.assertEqual(cfg["env"]["SAGUARO_DS4_SLOT_DIR"], "/m/slots")

    # (test_compare_gives_every_session_a_fresh_folder - a getsource pin over maya.bench_compare - is deleted
    #  here: its behaviour test exists and runs in tools/test_bench.py (CompareFreshSessions), which drives the
    #  real bench_compare over fakes - every session's own fresh folder, the folders gone with the run.
    #  P1 item 3: deleted only because the behaviour test is there.)


class OtherBuildCmake(unittest.TestCase):
    """Defect 2: --compare <ref> configured the other checkout from only part of this build's cache (the 12-01
    mortar HIP configure lost CMAKE_PREFIX_PATH / MAYA_PREFILL_MMQ's build), the renamed engines/qfn options of a
    pre-S11 ref never arrived (v1.2.4 knows those only as STRATA_), and a standalone engines/qfn build folder
    (the P40's build-p40) could not build the other commit at all."""

    SHA = "0123456789abcdef0123456789abcdef01234567"

    CACHE = ("# This is the CMakeCache file.\n"
             "CMAKE_BUILD_TYPE:STRING=Release\n"
             "CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/c++\n"
             "CMAKE_CXX_COMPILER_ID:STRING=GNU\n"
             "CMAKE_CXX_COMPILER_VERSION:STRING=14.2.0\n"
             "CMAKE_CXX_COMPILER_AR:FILEPATH=/usr/bin/gcc-ar-14\n"
             "CMAKE_AR:FILEPATH=/usr/bin/ar\n"
             "CMAKE_MAKE_PROGRAM:FILEPATH=/usr/bin/ninja\n"
             "CMAKE_PREFIX_PATH:UNINITIALIZED=/opt/rocm/lib/cmake\n"
             "CMAKE_MODULE_PATH:UNINITIALIZED=/m/cmake\n"
             "CMAKE_HIP_COMPILER:FILEPATH=/opt/rocm/lib/llvm/bin/clang++\n"
             "CMAKE_HIP_ARCHITECTURES:STRING=gfx1100\n"
             "MAYA_ENABLE_HIP:BOOL=ON\nMAYA_PREFILL_MMQ:BOOL=ON\nDS4_CUDA_PEER_AR:BOOL=ON\n"
             "SAGUARO_ENABLE_CUDA:BOOL=ON\nSAGUARO_GGML_DIR:PATH=/m/third_party/llama.cpp\n"
             "SAGUARO_QFN:BOOL=ON\nSTRATA_VERSION:STRING=0.1.49.2\n"
             "CMAKE_DLLTOOL:FILEPATH=CMAKE_DLLTOOL-NOTFOUND\n"
             "CMAKE_CACHEFILE_DIR:INTERNAL=/m/build-hip\nCMAKE_GENERATOR:INTERNAL=Ninja\n"
             "CMAKE_HOME_DIRECTORY:INTERNAL=/m/saguaro\nprobe_BINARY_DIR:STATIC=/m/build-hip\n")

    def test_every_own_setting_is_carried(self):
        opts = MB.cmake_options(self.CACHE)
        for want in ("-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER=/usr/bin/c++",
                     "-DCMAKE_PREFIX_PATH=/opt/rocm/lib/cmake",          # (the mortar loss: UNINITIALIZED, was never
                     "-DCMAKE_MODULE_PATH=/m/cmake",                      #  in the old keep-list at all)
                     "-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++",
                     "-DCMAKE_HIP_ARCHITECTURES=gfx1100", "-DMAYA_PREFILL_MMQ=ON", "-DDS4_CUDA_PEER_AR=ON",
                     "-DSAGUARO_ENABLE_CUDA=ON", "-DSTRATA_VERSION=0.1.49.2"):
            self.assertIn(want, opts, want)

    def test_cmakes_own_entries_stay_out(self):
        opts = MB.cmake_options(self.CACHE)
        for off in ("-DCMAKE_CXX_COMPILER_ID=GNU", "-DCMAKE_CXX_COMPILER_VERSION=14.2.0",
                    "-DCMAKE_CXX_COMPILER_AR=/usr/bin/gcc-ar-14", "-DCMAKE_AR=/usr/bin/ar",
                    "-DCMAKE_MAKE_PROGRAM=/usr/bin/ninja", "-DCMAKE_DLLTOOL=CMAKE_DLLTOOL-NOTFOUND",
                    "-DCMAKE_CACHEFILE_DIR=/m/build-hip", "-DCMAKE_GENERATOR=Ninja",
                    "-DCMAKE_HOME_DIRECTORY=/m/saguaro", "-Dprobe_BINARY_DIR=/m/build-hip"):
            self.assertNotIn(off, opts, off)

    def test_bare_notfound_and_advanced_values_stay_out(self):
        # the keep-everything parse carries nothing it cannot read: a bare NOTFOUND (a probe that failed without
        # its own X-NOTFOUND prefix) and a value with an inline ADVANCED: marker - neither spelling is in these
        # boxes' caches today (advancedness rides a skipped <KEY>-ADVANCED:INTERNAL line), so this guards tomorrow's
        opts = MB.cmake_options("KEEP_ME:BOOL=ON\nNOPE:FILEPATH=NOTFOUND\nWEIRD:STRING=ADVANCED:ON\nTWIN:BOOL=ON\n")
        self.assertIn("-DKEEP_ME=ON", opts)
        self.assertIn("-DTWIN=ON", opts)
        self.assertNotIn("-DNOPE=NOTFOUND", opts)
        self.assertNotIn("-DWEIRD=ADVANCED:ON", opts)

    def test_renamed_options_get_their_old_spelling_for_a_pre_s11_ref(self):
        opts = MB.cmake_options(self.CACHE, old_engine_names=True)
        self.assertIn("-DSTRATA_PREFILL_MMQ=ON", opts)            # (MAYA_: the top project's older spelling, as ever)
        self.assertIn("-DSTRATA_ENABLE_CUDA=ON", opts)            # (S11 table: engines/qfn's SAGUARO_ as STRATA_)
        self.assertIn("-DSTRATA_GGML_DIR=/m/third_party/llama.cpp", opts)
        self.assertNotIn("-DSTRATA_QFN=ON", opts)                 # (the top's SAGUARO_QFN switch: never renamed)
        self.assertEqual(opts.count("-DSTRATA_VERSION=0.1.49.2"), 1)   # (a kept name: carried once, as itself)
        modern = MB.cmake_options(self.CACHE)                     # (a post-S11 checkout FATALs on a STRATA_ name:
        self.assertIn("-DSAGUARO_ENABLE_CUDA=ON", modern)         #  saguaro_old_names.cmake - so no old twins)
        self.assertNotIn("-DSTRATA_ENABLE_CUDA=ON", modern)

    # ---- the checkout's build: same project, same target, from the cache's own CMAKE_HOME_DIRECTORY

    # (the baseline's own Metal entry, engines/qfn/metal's CMakeLists as v1.3.13 carries it - the engine target
    #  strata, OUTPUT_NAME the program's name; the second names the target differently on purpose)
    METAL_CMAKELISTS = ('add_executable(strata ${S}/program/generate.cpp)\n'
                        'set_target_properties(strata PROPERTIES OUTPUT_NAME saguaro-qfn)\n')
    METAL_CMAKELISTS_RENAMED = ('add_executable(saguaro-qfn-metal ${S}/program/generate.cpp)\n'
                                'set_target_properties(saguaro-qfn-metal PROPERTIES OUTPUT_NAME saguaro-qfn)\n')

    def _cmakes(self, here, exe, target, build_dir=None, home=None, pre_s11=False, extra_cache="",
                metal_cmakes=None, metal_hook=False):
        seen = []

        def fake_run(cmd, **kw):
            seen.append([str(x) for x in cmd])
            if "worktree" in cmd:                 # (a real worktree add leaves the checkout folder behind)
                wt = Path(cmd[cmd.index("--detach") + 1])
                (wt / "engines" / "qfn").mkdir(parents=True, exist_ok=True)
                if not pre_s11:                   # (a checkout of 1.2.5 or newer refuses STRATA_ names there)
                    old = wt / "engines" / "qfn" / "cmake"
                    old.mkdir(parents=True, exist_ok=True)
                    (old / "saguaro_old_names.cmake").write_text("")
                if metal_hook:                    # (a post-MU-8 baseline: engines/qfn's one CMake carries the Metal
                    cm = wt / "engines" / "qfn" / "cmake"   #  hook, so engines/qfn is its Metal entry, not metal/)
                    cm.mkdir(parents=True, exist_ok=True)
                    (cm / "backend_metal.cmake").write_text("")
                if metal_cmakes is not None:      # (the Mac's baseline: engines/qfn/metal's own project)
                    metal = wt / "engines" / "qfn" / "metal"
                    metal.mkdir(parents=True, exist_ok=True)
                    (metal / "CMakeLists.txt").write_text(metal_cmakes)
            r = MagicMock()
            r.returncode, r.stderr, r.stdout = 0, "", ""
            return r

        src = build_dir if build_dir is not None else exe.parent
        src.mkdir(parents=True, exist_ok=True)
        cache = extra_cache or "MAYA_ENABLE_HIP:BOOL=ON\n"
        if home:
            cache += f"CMAKE_HOME_DIRECTORY:INTERNAL={home}\n"
        (src / "CMakeCache.txt").write_text(cache)
        with patch.object(MB, "_out", lambda a: self.SHA + "\n"), \
                patch.object(MB.subprocess, "run", fake_run), \
                patch.object(MB.shutil, "which", lambda n: "/usr/bin/ninja" if n == "ninja" else None):
            MB.other_root("50582ac95", here, exe, lambda *a: None, target, build_dir=build_dir)
        return [c for c in seen if c[0] == "cmake"]

    @staticmethod
    def _flag(cmd, flag):
        return cmd[cmd.index(flag) + 1] if flag in cmd else None

    def test_standalone_qfn_build_configures_the_engine_project(self):
        with tempfile.TemporaryDirectory() as d:
            here = Path(d) / "here"
            exe = here / "build-p40" / "saguaro-qfn"
            cfg, build = self._cmakes(here, exe, "saguaro-qfn", home=here / "engines" / "qfn")
            wt = here / ".bench-builds" / self.SHA[:12]
            self.assertEqual(self._flag(cfg, "-S"), str(wt / "engines" / "qfn"))    # (not the top project, which
            self.assertEqual(self._flag(cfg, "-B"), str(wt / "build-p40"))          #  has no target for this folder)
            self.assertEqual(self._flag(build, "--target"), "strata")               # (its engine target, as build.sh)

    def test_standalone_qfn_names_follow_the_checked_out_tree(self):
        cache = "SAGUARO_ENABLE_CUDA:BOOL=ON\n"
        with tempfile.TemporaryDirectory() as d:
            here = Path(d) / "here"
            exe = here / "build-p40" / "saguaro-qfn"
            cfg, _ = self._cmakes(here, exe, "saguaro-qfn", home=here / "engines" / "qfn",
                                  pre_s11=True, extra_cache=cache)
            self.assertIn("-DSTRATA_ENABLE_CUDA=ON", cfg)     # (a pre-S11 checkout: only the old names mean
            self.assertIn("-DSAGUARO_ENABLE_CUDA=ON", cfg)    #  anything there, the new ones are warnings at most)
        with tempfile.TemporaryDirectory() as d:
            here = Path(d) / "here"
            exe = here / "build-p40" / "saguaro-qfn"
            cfg, _ = self._cmakes(here, exe, "saguaro-qfn", home=here / "engines" / "qfn", extra_cache=cache)
            self.assertIn("-DSAGUARO_ENABLE_CUDA=ON", cfg)
            self.assertNotIn("-DSTRATA_ENABLE_CUDA=ON", cfg)  # (1.2.5+ refuses STRATA_ names: none are passed)

    def test_top_layout_build_still_configures_the_top_project(self):
        with tempfile.TemporaryDirectory() as d:
            here = Path(d) / "here"
            exe = here / "build-hip" / "qfn" / "saguaro-qfn"
            cfg, build = self._cmakes(here, exe, "saguaro-qfn", build_dir=here / "build-hip",
                                      home=here)             # (the top cache's home is the checkout itself)
            wt = here / ".bench-builds" / self.SHA[:12]
            self.assertEqual(self._flag(cfg, "-S"), str(wt))
            self.assertEqual(self._flag(build, "--target"), "saguaro-qfn")   # (the top's custom target, unchanged)

    # ---- PLAN-g3-baseline-tag-build: the Mac's tag form builds the baseline through ITS own Metal entry

    def test_mac_metal_build_uses_the_baselines_own_metal_project(self):
        # (the Mac: build-metal/qfn holds engines/qfn/metal's cache and the engine, and build-metal/ carries
        #  maya-metal's top cache beside it.  The other checkout is built through engines/qfn/metal's own
        #  project with the target THAT project names - the top project's saguaro-qfn target does not exist on
        #  Metal in any version, and asking the old top for it was "ninja: unknown target 'saguaro-qfn'" on the
        #  Mac's 1.3.13 baseline)
        with tempfile.TemporaryDirectory() as d:
            here = Path(d) / "here"
            exe = here / "build-metal" / "qfn" / "saguaro-qfn"
            (here / "build-metal").mkdir(parents=True)
            (here / "build-metal" / "CMakeCache.txt").write_text("MAYA_ENABLE_METAL:BOOL=ON\n")
            cfg, build = self._cmakes(here, exe, "saguaro-qfn",
                                      home=here / "engines" / "qfn" / "metal",
                                      metal_cmakes=self.METAL_CMAKELISTS)
            wt = here / ".bench-builds" / self.SHA[:12]
            self.assertEqual(self._flag(cfg, "-S"), str(wt / "engines" / "qfn" / "metal"))
            self.assertEqual(self._flag(cfg, "-B"), str(wt / "build-metal" / "qfn"))
            self.assertEqual(self._flag(build, "--target"), "strata")

    def test_mac_metal_target_follows_the_checked_out_tree(self):
        # (the target is read from the checked-out tree's own CMakeLists, not hardcoded: a baseline that names
        #  the engine target differently is built under that name)
        with tempfile.TemporaryDirectory() as d:
            here = Path(d) / "here"
            exe = here / "build-metal" / "qfn" / "saguaro-qfn"
            cfg, build = self._cmakes(here, exe, "saguaro-qfn",
                                      home=here / "engines" / "qfn" / "metal",
                                      metal_cmakes=self.METAL_CMAKELISTS_RENAMED)
            self.assertEqual(self._flag(build, "--target"), "saguaro-qfn-metal")

    # ---- the MU-8 review's F1: this build's cache home is engines/qfn (MU-8), but a pre-MU-8 baseline's Mac
    # ---- engine is engines/qfn/metal's own project, and its engines/qfn has no strata target on a Mac

    def test_mac_metal_a_pre_mu8_baseline_is_built_through_its_metal_project(self):
        # (the git-ref form of the G3 round against a 1.4.0-and-older tag: this cache names engines/qfn (the
        #  home MU-8 moved it to) while the baseline builds its Mac engine through engines/qfn/metal - its
        #  engines/qfn's `strata` sits behind the CUDA / HIP gate a Mac configure leaves off, so other_root
        #  configures the baseline's metal/ project instead when that checkout carries no backend_metal.cmake
        #  hook (the one CMake's is new in MU-8) but does carry metal/CMakeLists.txt)
        with tempfile.TemporaryDirectory() as d:
            here = Path(d) / "here"
            exe = here / "build-metal" / "qfn" / "saguaro-qfn"
            cfg, build = self._cmakes(here, exe, "saguaro-qfn", home=here / "engines" / "qfn",
                                      extra_cache="SAGUARO_BACKEND:STRING=metal\nMETAL_CPP_DIR:PATH=/m/metal-cpp\n",
                                      metal_cmakes=self.METAL_CMAKELISTS)
            wt = here / ".bench-builds" / self.SHA[:12]
            self.assertEqual(self._flag(cfg, "-S"), str(wt / "engines" / "qfn" / "metal"))
            self.assertEqual(self._flag(cfg, "-B"), str(wt / "build-metal" / "qfn"))
            self.assertEqual(self._flag(build, "--target"), "strata")
            self.assertIn("-DSAGUARO_BACKEND=metal", cfg)   # (carried into the old project: a harmless
            self.assertIn("-DMETAL_CPP_DIR=/m/metal-cpp", cfg)   #  unknown cache entry there, its own options ride)

    def test_mac_metal_a_post_mu8_baseline_configures_engines_qfn(self):
        # (the fallback is for pre-MU-8 checkouts only: one that carries the hook builds its Mac engine from
        #  engines/qfn like this build does - the copied -DSAGUARO_BACKEND=metal is honoured by its hook)
        with tempfile.TemporaryDirectory() as d:
            here = Path(d) / "here"
            exe = here / "build-metal" / "qfn" / "saguaro-qfn"
            cfg, build = self._cmakes(here, exe, "saguaro-qfn", home=here / "engines" / "qfn",
                                      extra_cache="SAGUARO_BACKEND:STRING=metal\n", metal_hook=True)
            wt = here / ".bench-builds" / self.SHA[:12]
            self.assertEqual(self._flag(cfg, "-S"), str(wt / "engines" / "qfn"))
            self.assertEqual(self._flag(build, "--target"), "strata")

    def test_a_non_metal_build_keeps_its_pre_mu8_baselines_engines_qfn(self):
        # (the fallback is scoped to a Metal build - this cache carries no SAGUARO_BACKEND=metal: a Linux
        #  standalone compare against a pre-MU-8 baseline - which also carries metal/CMakeLists.txt - builds
        #  the baseline's engines/qfn under the copied SAGUARO_ENABLE_* switches, as ever)
        with tempfile.TemporaryDirectory() as d:
            here = Path(d) / "here"
            exe = here / "build-p40" / "saguaro-qfn"
            cfg, build = self._cmakes(here, exe, "saguaro-qfn", home=here / "engines" / "qfn",
                                      extra_cache="SAGUARO_ENABLE_CUDA:BOOL=ON\n", metal_cmakes=self.METAL_CMAKELISTS)
            wt = here / ".bench-builds" / self.SHA[:12]
            self.assertEqual(self._flag(cfg, "-S"), str(wt / "engines" / "qfn"))
            self.assertEqual(self._flag(build, "--target"), "strata")

    def test_bench_build_dir_mac_layout_hands_other_root_the_own_folder(self):
        # (the wiring: bench_build_dir's answer on the Mac layout - the exe's own folder's cache, even with
        #  maya-metal's top cache beside it - is None, and other_root with that None builds the metal project)
        with tempfile.TemporaryDirectory() as d:
            here = Path(d) / "here"
            top = here / "build-metal"
            (top / "qfn").mkdir(parents=True)
            (top / "CMakeCache.txt").write_text("MAYA_ENABLE_METAL:BOOL=ON\n")
            (top / "qfn" / "CMakeCache.txt").write_text("METAL_CPP_DIR:PATH=/m/metal-cpp\n")
            with patch.object(maya, "config_family", return_value="qfn"):
                self.assertIsNone(maya.bench_build_dir({"exe": str(top / "qfn" / "saguaro-qfn")}))
            exe = top / "qfn" / "saguaro-qfn"
            cfg, build = self._cmakes(here, exe, "saguaro-qfn",
                                      home=here / "engines" / "qfn" / "metal",
                                      metal_cmakes=self.METAL_CMAKELISTS)
            wt = here / ".bench-builds" / self.SHA[:12]
            self.assertEqual(self._flag(cfg, "-S"), str(wt / "engines" / "qfn" / "metal"))
            self.assertEqual(self._flag(build, "--target"), "strata")


class EngineTargetLookup(unittest.TestCase):
    """The baseline's own target name, read from the checked-out tree's CMakeLists (PLAN-g3-baseline-tag-build):
    other_root used to hardcode `strata` for the engines/qfn family of projects - right for every 1.2.x-1.4, but
    the tag form must use the version it checks out has, not this build's."""

    def _write(self, d, text):
        p = Path(d) / "CMakeLists.txt"
        p.write_text(text)
        return p

    def test_the_declared_rename_is_the_target(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, 'add_executable(strata ${S}/program/generate.cpp)\n'
                               'set_target_properties(strata PROPERTIES OUTPUT_NAME saguaro-qfn)\n')
            self.assertEqual(MB.cmake_target_for_program(p, "saguaro-qfn"), "strata")

    def test_a_version_that_names_the_target_differently_is_followed(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, 'add_executable(qfn-metal-engine src/generate.cpp)\n'
                               'set_target_properties(qfn-metal-engine PROPERTIES\n'
                               '    RUNTIME_OUTPUT_DIRECTORY bin\n'
                               '    OUTPUT_NAME saguaro-qfn)\n')
            self.assertEqual(MB.cmake_target_for_program(p, "saguaro-qfn"), "qfn-metal-engine")

    def test_a_target_named_after_the_program_outright(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, 'add_executable(saguaro-qfn src/generate.cpp)\n')
            self.assertEqual(MB.cmake_target_for_program(p, "saguaro-qfn"), "saguaro-qfn")

    def test_another_programs_output_name_is_not_taken(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, 'set_target_properties(strata PROPERTIES OUTPUT_NAME saguaro-ds4)\n'
                               'set_target_properties(strata_m PROPERTIES OUTPUT_NAME saguaro-qfn)\n')
            self.assertEqual(MB.cmake_target_for_program(p, "saguaro-qfn"), "strata_m")

    def test_no_match_and_no_file_are_none(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, 'add_executable(other src/other.cpp)\n'
                               'set_target_properties(other PROPERTIES OUTPUT_NAME something-else)\n')
            self.assertIsNone(MB.cmake_target_for_program(p, "saguaro-qfn"))
            self.assertIsNone(MB.cmake_target_for_program(Path(d) / "absent.txt", "saguaro-qfn"))


class InfoStartTolerance(unittest.TestCase):
    """Defect 3: the INFO start check refused a pair whose expert arena differed by a few slots (12-01: 4417 vs
    4420, 4651 vs 4654, 1949 vs 1931) - the builds size their caches slightly differently.  A small expert_slots
    difference now passes and is said; everything that changes the command stays strict."""

    def test_small_expert_slot_differences_pass_and_are_said(self):
        for x, y in ((4417, 4420), (4654, 4651), (1949, 1931), (4000, 4040)):     # (4040: right on 1 %)
            bad, note = MB.fingerprint_pair({"expert_slots": x, "batch_slots": 2},
                                            {"expert_slots": y, "batch_slots": 2})
            self.assertEqual(bad, [], (x, y))
            self.assertIn(f"expert_slots {x} vs {y}", note)

    def test_big_differences_stay_refused(self):
        bad, note = MB.fingerprint_pair({"expert_slots": 1000}, {"expert_slots": 1200})   # 200 > 1 % / 32 slots
        self.assertEqual(bad, ["expert_slots=1000 vs 1200"])
        self.assertEqual(note, "")
        bad, _ = MB.fingerprint_pair({"expert_slots": 4000}, {"expert_slots": 4041})      # just over the 1 %
        self.assertTrue(bad)

    def test_the_batch_window_and_one_sided_numbers_stay_strict(self):
        bad, _ = MB.fingerprint_pair({"expert_slots": 4000, "batch_slots": 2},
                                     {"expert_slots": 4000, "batch_slots": 1})
        self.assertEqual(bad, ["batch_slots=2 vs 1"])
        bad, _ = MB.fingerprint_pair({"expert_slots": 2443, "batch_slots": 2},
                                     {"expert_slots": 2886})          # (the 11-30 pair, refused as ever)
        self.assertEqual(bad, ["expert_slots=2443 vs 2886", "batch_slots=2 vs not said"])
        bad, _ = MB.fingerprint_pair({"expert_slots": 4417}, {})      # (one side silent: another engine, not a
        self.assertEqual(bad, ["expert_slots=4417 vs not said"])      #  rounding of the same arena)

    def test_silent_engines_still_agree(self):
        self.assertEqual(MB.fingerprint_pair({}, {}), ([], ""))       # (the line engines: no INFO numbers at all)


class ExpertSlotsPastToleranceGoesOn(unittest.TestCase):
    """g3-per-step: an expert_slots difference past the tolerance no longer refuses the A/B although
    both runs are complete by the time the pair is read - the rows print, the difference is named ("engine
    start:"), and the decode rows carry the figures that would show it (ms per step and draft acceptance beside
    tok/s).  Everything else the pair disagrees on still refuses: the batch window, and an expert_slots one side
    never said - a silent side is another engine, not a rounding of the same arena (11-30 mortar batch 19b,
    12-01)."""

    def test_split_takes_only_said_on_sides_expert_slots_out_of_the_refusals(self):
        soft, hard = MB.fingerprint_split(["expert_slots=1000 vs 1200", "batch_slots=2 vs 1",
                                           "expert_slots=2443 vs not said"])
        self.assertEqual(soft, ["expert_slots=1000 vs 1200"])
        self.assertEqual(hard, ["batch_slots=2 vs 1", "expert_slots=2443 vs not said"])

    def test_over_note_names_the_difference(self):
        note = MB.slot_over_note({"expert_slots": 1000}, {"expert_slots": 1200})
        self.assertIn("expert_slots 1000 vs 1200 (+200)", note)
        self.assertIn("past the 1 % / 32-slot tolerance", note)
        self.assertEqual(MB.slot_over_note({"expert_slots": 1000}, {}), "")   # (a silent side: no note, the refusal stands)
        self.assertEqual(MB.slot_over_note({}, {"expert_slots": 1200}), "")

    def test_step_figures(self):
        # (a step writes the answer's first token and every draft it accepts: 256 produced - 30 accepted = 226 steps)
        ms, (acc, off) = MB.decode_step_stats([{"produced": 256, "decode_ms": 2260, "d_acc": 30, "d_off": 50},
                                               {"produced": 128, "decode_ms": 1180, "d_acc": 10, "d_off": 20}])
        self.assertAlmostEqual(ms, 10.0)                  # (median of 2260/226 and 1180/118)
        self.assertEqual((acc, off), (40, 70))
        ms, _ = MB.decode_step_stats([{"produced": 256, "decode_ms": 2048, "d_acc": 0, "d_off": 0}])
        self.assertAlmostEqual(ms, 8.0)                   # (no drafting: every token its own step, ms per token)
        self.assertEqual(MB.decode_step_stats([]), (None, (0, 0)))
        self.assertEqual(MB.decode_step_stats([{"produced": 256}]), (None, (0, 0)))   # (no figures: nothing prints)

    def _roots(self, d):
        root, other = Path(d) / "here", Path(d) / "there"
        root.mkdir(), other.mkdir()
        (other / "build-hip" / "qfn").mkdir(parents=True)
        (other / "build-hip" / "qfn" / "saguaro-qfn").write_text("")
        return root, other

    def _run(self, root, other, info, summary=None):
        cfg = _qfn_cfg(root)
        cfg_file = root / "cfg.json"
        cfg_file.write_text(json.dumps(cfg))
        base = {"machine": "testbox", "gpus": "?", "driver": "?", "model": "qfn ?", "date": "2026-12-16"}

        def fake_run_session(*a, **k):
            run = _fake_session()
            run["engine_lines"] = info("other" if "-other" in str(a[0][3]) else "this")
            return run

        with _no_subprocess(), \
                patch.object(maya, "ROOT", root), \
                patch.object(maya.S, "cpu_info", return_value=("a CPU", 0)), \
                patch.object(maya, "bench_start_command", lambda c, tok=None, config_path=None: (["fake-exe"], {})), \
                patch.object(maya, "installed_version", return_value="1.2.5"), \
                patch.object(MB, "other_root", return_value=other), \
                patch.object(MB, "serve_env", return_value={}), \
                patch.object(MB, "start_command", side_effect=_barred), \
                patch.object(MB, "machine_quiet", side_effect=_barred), \
                patch.object(MB, "LearnedState", MagicMock()), \
                patch.object(MB, "run_session", side_effect=fake_run_session), \
                patch.object(MB, "summarize", side_effect=summary or (lambda rs, pr: _fake_summary())), \
                patch.object(MB, "commit_of", return_value="deadcode1"):
            return maya.bench_compare(
                cfg, cfg_file, "50582ac95", 1,
                lambda c, cmd, env, tag: (cmd, env, c.get("cwd") or str(root), root / f"saguaro-bench{tag}.log"),
                [[1, 2]], {2048: [[3, 4]]}, [5], base, "9.9.9", 65536, [], "?", 1.0, 0.0,
                SimpleNamespace(child_env=lambda c: {}), tok=None, par_plan=None, cfg_places=1)

    def test_past_tolerance_the_rows_print_and_the_difference_is_named(self):
        with tempfile.TemporaryDirectory() as d:
            root, other = self._roots(d)
            lines, records, runs = self._run(root, other,
                                             lambda side: [f"saguaro qfn: expert_slots={1000 if side == 'this' else 1200} batch_slots=2"],
                                             summary=lambda rs, pr: dict(
                                                 _fake_summary(),
                                                 answers=[{"produced": 256, "decode_ms": 2260, "d_acc": 30, "d_off": 50},
                                                          {"produced": 128, "decode_ms": 1180, "d_acc": 10, "d_off": 20}]))
        self.assertTrue(any("engine start:" in x and "expert_slots 1000 vs 1200 (+200)" in x and
                            "past the 1 % / 32-slot tolerance" in x for x in lines))
        self.assertTrue(any("10.0 ms per step" in x and "57% of drafts accepted (40 of 70)" in x
                            for x in lines))                          # (the figures beside tok/s on the decode rows)
        self.assertIn("compare", records[-1])                         # (the compare line rides as before)

    def test_a_batch_window_difference_still_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            root, other = self._roots(d)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                with self.assertRaises(SystemExit):
                    self._run(root, other,
                              lambda side: [f"saguaro qfn: expert_slots=1000 batch_slots={2 if side == 'this' else 1}"])
        self.assertIn("did not start the same engine", out.getvalue())
        self.assertIn("batch_slots=2 vs 1", out.getvalue())

    def test_a_sided_out_expert_slots_still_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            root, other = self._roots(d)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                with self.assertRaises(SystemExit):
                    self._run(root, other,
                              lambda side: [f"saguaro qfn: expert_slots=2443 batch_slots=2"] if side == "this"
                              else ["READY 4096 stop multi=2"])
        self.assertIn("expert_slots=2443 vs not said", out.getvalue())


class ServeEnvPrinted(unittest.TestCase):
    """PLAN-gate-small-141 item 7, run: the serve code sets environment defaults for BOTH arms of an A/B (both
    sides start from this build's one command builder - the 11-30 bar), so a default the other tree's serve code
    sets differently cannot show in the comparison itself.  bench_compare reads the other tree's engine-visible
    environment (MB.serve_env - its serve code, as a separate Python; the real read is pinned in
    tools/test_bench.py) and prints the differences beside this build's, so a changed default is said; equal
    environments say so; a read that fails is a warning and the A/B goes on.  The orchestrator runs over the
    fakes tools/test_bench.py's harness provides - no card, no engine, no subprocess."""

    def _run(self, root, other, oenv, fail_read=False):
        cfg = _qfn_cfg(root)
        cfg_file = root / "cfg.json"
        cfg_file.write_text(json.dumps(cfg))
        base = {"machine": "testbox", "gpus": "?", "driver": "?", "model": "qfn ?", "date": "2026-12-16"}
        with _no_subprocess(), \
                patch.object(maya, "ROOT", root), \
                patch.object(maya.S, "cpu_info", return_value=("a CPU", 0)), \
                patch.object(maya, "bench_start_command", lambda c, tok=None, config_path=None: (["fake-exe"], {})), \
                patch.object(maya, "installed_version", return_value="1.2.5"), \
                patch.object(MB, "other_root", return_value=other), \
                (patch.object(MB, "serve_env", return_value=oenv) if not fail_read else
                 patch.object(MB, "serve_env", side_effect=RuntimeError("no serve code there"))), \
                patch.object(MB, "start_command", side_effect=_barred), \
                patch.object(MB, "machine_quiet", side_effect=_barred), \
                patch.object(MB, "LearnedState", MagicMock()), \
                patch.object(MB, "run_session", side_effect=lambda *a, **k: _fake_session()), \
                patch.object(MB, "summarize", side_effect=lambda rs, pr: _fake_summary()), \
                patch.object(MB, "commit_of", return_value="deadcode1"):
            return maya.bench_compare(
                cfg, cfg_file, "50582ac95", 1,
                lambda c, cmd, env, tag: (cmd, env, c.get("cwd") or str(root), root / f"saguaro-bench{tag}.log"),
                [[1, 2]], {2048: [[3, 4]]}, [5], base, "9.9.9", 65536, [], "?", 1.0, 0.0,
                SimpleNamespace(child_env=lambda c: {}), tok=None, par_plan=None, cfg_places=1)

    def _roots(self, d):
        root, other = Path(d) / "here", Path(d) / "there"
        root.mkdir(), other.mkdir()
        (other / "build-hip" / "qfn").mkdir(parents=True)
        (other / "build-hip" / "qfn" / "saguaro-qfn").write_text("")
        return root, other

    def test_the_diff_names_every_differing_key(self):
        self.assertEqual(MB.serve_env_diff({"A": "1"}, {"A": "1"}), "")            # (equal: nothing to say)
        self.assertEqual(MB.serve_env_diff({"A": "1", "B": "2"}, {"A": "9", "C": "3"}),
                         'A: this "1", other "9"; B only in this build ("2"); '
                         'C only in the other build ("3")')                        # (sorted, every kind named)

    def test_a_difference_between_the_trees_is_named(self):
        with tempfile.TemporaryDirectory() as d:
            root, other = self._roots(d)
            lines, records, runs = self._run(root, other, {"SAGUARO_X": "1", "SAGUARO_Y": "2"})
        # (this side's env is the fake builder's {}: both keys are the other tree's alone)
        self.assertTrue(any(x.startswith("serve env:") and 'SAGUARO_X only in the other build ("1")' in x and
                            'SAGUARO_Y only in the other build ("2")' in x for x in lines))

    def test_equal_environments_say_so(self):
        with tempfile.TemporaryDirectory() as d:
            root, other = self._roots(d)
            lines, records, runs = self._run(root, other, {})
        self.assertTrue(any(x.startswith("serve env:") and
                            "the two builds' serve code sets the same engine-visible environment" in x
                            for x in lines))

    def test_a_read_that_fails_warns_and_the_ab_goes_on(self):
        with tempfile.TemporaryDirectory() as d:
            root, other = self._roots(d)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                lines, records, runs = self._run(root, other, {}, fail_read=True)
        self.assertFalse(any(x.startswith("serve env:") for x in lines))          # (nothing said: the read failed)
        self.assertIn("could not be read", out.getvalue())                        # (... and the warning names it)
        self.assertIn("compare", records[-1])                                     # (the A/B went on)


# PLAN-g3-compare-parallel (issue #30): the several-at-once rounds' figures - one round's (n, engine total, each
# answer's own tok/s) per N, the shape run_parallel returns and parallel_summary reads.
PAR = {"places": 4, "size": 2048, "skipped": [],
       "runs": [(1, 22.0, [22.0]), (2, 41.0, [20.8, 20.2]), (4, 58.0, [15.1, 14.9, 14.5, 13.5])]}


class SeveralAtOnceArms(unittest.TestCase):
    """The A/B's several-at-once arms (PLAN-g3-compare-parallel, issue #30): parallel_summary aggregates a side's
    rounds to a per-answer tok/s (the per-row decode figure) and the engine total per N; compare_line and
    parallel_compare_section report them.  Pure - no GPU, no engine."""

    def test_parallel_summary_takes_the_per_answer_and_the_total(self):
        out = MB.parallel_summary([{"parallel": PAR}, {"parallel": PAR}])
        self.assertEqual(sorted(out), [1, 2, 4])
        self.assertEqual(out[1]["per_answer"], 22.0)
        self.assertEqual(out[1]["total"], 22.0)
        self.assertAlmostEqual(out[2]["per_answer"], 20.5)      # (median of 20.8 / 20.2 over the two rounds)
        self.assertEqual(out[2]["total"], 41.0)
        self.assertAlmostEqual(out[4]["total"], 58.0)

    def test_parallel_summary_takes_no_figure_from_a_failed_answer(self):
        par = {"places": 2, "size": 2048, "skipped": [],
               "runs": [(2, 30.0, [15.0, "failed: no RAM is left"])]}
        out = MB.parallel_summary([{"parallel": par}])
        self.assertEqual(out[2]["per_answer"], 15.0)            # (the dead slot's "failed:" line is no tok/s)
        self.assertEqual(out[2]["total"], 30.0)

    def test_parallel_summary_empty_without_measured_rounds(self):
        self.assertEqual(MB.parallel_summary([{"parallel": None}, {}]), {})
        self.assertEqual(MB.parallel_summary([]), {})

    def test_parallel_size_reads_the_plan(self):
        self.assertEqual(MB.parallel_size([{"parallel": PAR}]), 2048)
        self.assertEqual(MB.parallel_size([{}, {"parallel": None}]), 0)

    def test_compare_line_gains_the_at_once_arms(self):
        a = {"decode": (60.0, 59, 61), "prompt": {2048: (400.0, 1, 1)}}
        b = {"decode": (63.0, 62, 64), "prompt": {2048: (420.0, 1, 1)}}
        par = MB.parallel_summary([{"parallel": PAR}])
        line = MB.compare_line(a, b, "old", "new", "yes", par_a=par, par_b=par)
        for n in (1, 2, 4):
            self.assertIn(f"{n} at once", line)
        self.assertIn("(total", line)                            # (the engine total rides each arm)
        self.assertEqual(MB.compare_line(a, b, "old", "new", "yes"),
                         "compare new vs old | exact: yes | decode 63.0 vs 60.0 +5.0% | 2K 420 vs 400 +5.0%")

    def test_parallel_compare_section(self):
        par = MB.parallel_summary([{"parallel": PAR}])
        section = MB.parallel_compare_section(par, par, 2048)
        self.assertTrue(section[0].startswith("several at once (2K-token prompts"))
        self.assertEqual(len([x for x in section if "at once:" in x]), 3)
        self.assertEqual(MB.parallel_compare_section(None, None, 0), [])
        self.assertEqual(MB.parallel_compare_section({}, {}, 2048), [])


class G3ReadsTheAtOnceArms(unittest.TestCase):
    """The gate's side of PLAN-g3-compare-parallel: the compare line's several-at-once arms parse to rows the
    PERF-1 rule judges (the per-answer figure), carrying the engine total alongside.  Recorded lines stand in for
    the run's output - no card, no engine."""

    LINE = ("compare v1.4 vs v1.3 | exact: yes | decode 55.3 vs 56.0 -1.2% | 8K 850 vs 860 -1.2% | "
            "1 at once 22.4 vs 22.1 +1.4% (total 22.4 vs 22.1 +1.4%) | "
            "2 at once 20.8 vs 20.2 +3.0% (total 41.0 vs 40.4 +1.5%) | "
            "4 at once 15.1 vs 14.9 +1.3% (total 58.0 vs 57.0 +1.8%)")

    def test_the_arms_parse_with_their_engine_total(self):
        rows = G3.parse_lines(self.LINE)
        self.assertEqual([r["arm"] for r in rows],
                         ["decode", "8K read", "1 at once", "2 at once", "4 at once"])
        four = rows[-1]
        self.assertEqual(four["cand"], 15.1)
        self.assertEqual(four["base"], 14.9)
        self.assertAlmostEqual(four["pct"], 1.3)
        self.assertEqual(four["total_cand"], 58.0)
        self.assertEqual(four["total_base"], 57.0)
        self.assertAlmostEqual(four["total_pct"], 1.8)

    def test_the_old_arms_still_parse(self):
        rows = G3.parse_lines("compare B vs A | exact: identical | decode 55.3 vs 56.0 -1.2% | "
                              "2K 900 vs 910 -1.1%")
        self.assertEqual([r["arm"] for r in rows], ["decode", "2K read"])
        self.assertFalse(any("total_cand" in r for r in rows))    # (no engine total on the old arms)

    def test_a_multi_chat_slowdown_beyond_the_noise_fails_the_gate(self):
        # (issue #30: the candidate more than the tolerance slower per-answer at 4 at once - the gate must catch
        #  it now that the A/B measures the round)
        line = self.LINE.replace("4 at once 15.1 vs 14.9 +1.3%", "4 at once 13.0 vs 15.0 -13.3%")
        ok, detail = G3.pass_rule(G3.parse_lines(line))
        self.assertFalse(ok)
        self.assertIn("4 at once", detail)
        self.assertIn("-13.3%", detail)

    def test_the_multi_chat_arm_is_marked_measured(self):
        # (PLAN step 3: the G3 coverage list marks the multi-chat arm measured - by the gate's own A/B now)
        self.assertEqual(G3.COVERAGE["decode 2"], "measured")
        self.assertEqual(G3.COVERAGE["decode 4"], "measured")
        note = G3.uncovered_note()
        self.assertNotIn("decode 2", note)
        self.assertNotIn("decode 4", note)


class CompareRunsTheSeveralAtOnceRounds(unittest.TestCase):
    """PLAN-g3-compare-parallel steps 1-2, run: the real bench_compare over the fakes tools/test_bench.py's
    harness provides (a fake run_session stands in for the engine - no card, no engine process).  With a plan it
    passes the plan into every session's run_session (the several-at-once rounds ride the solo rounds' order and
    their throwaway conversations) and the compare line and the bench table carry the "N at once" arms; without
    one, the sessions run as before and the line keeps the old bytes."""

    def _run(self, root, other, par_plan, cfg_places=4, rounds=2):
        recorded = []
        cfg = _qfn_cfg(root)
        cfg["parallel"] = cfg_places
        cfg_file = root / "cfg.json"
        cfg_file.write_text(json.dumps(cfg))
        base = {"machine": "testbox", "gpus": "?", "driver": "?", "model": "qfn ?", "date": "2026-12-16"}

        def fake_run_session(*a, **k):
            recorded.append(k)
            run = _fake_session()
            if k.get("par") is not None:          # (the rounds measured only when a plan rode the session)
                run["parallel"] = PAR
                run["phases"]["several"] = 5.0    # (as run_session records: the several-at-once phase ran)
            return run

        with _no_subprocess(), \
                patch.object(maya, "ROOT", root), \
                patch.object(maya.S, "cpu_info", return_value=("a CPU", 0)), \
                patch.object(maya, "bench_start_command", lambda c, tok=None, config_path=None: (["fake-exe"], {})), \
                patch.object(maya, "installed_version", return_value="1.2.5"), \
                patch.object(MB, "other_root", return_value=other), \
                patch.object(MB, "serve_env", return_value={}), \
                patch.object(MB, "start_command", side_effect=_barred), \
                patch.object(MB, "machine_quiet", side_effect=_barred), \
                patch.object(MB, "LearnedState", MagicMock()), \
                patch.object(MB, "run_session", side_effect=fake_run_session), \
                patch.object(MB, "summarize", side_effect=lambda rs, pr: _fake_summary()), \
                patch.object(MB, "commit_of", return_value="deadcode1"):
            lines, records, runs = maya.bench_compare(
                cfg, cfg_file, "50582ac95", rounds,
                lambda c, cmd, env, tag: (cmd, env, c.get("cwd") or str(root), root / f"saguaro-bench{tag}.log"),
                [[1, 2]], {2048: [[3, 4]]}, [5], base, "9.9.9", 65536, [], "?", 1.0, 0.0,
                SimpleNamespace(child_env=lambda c: {}), tok=None, par_plan=par_plan, cfg_places=cfg_places)
        return lines, records, runs, recorded

    def _roots(self, d):
        root, other = Path(d) / "here", Path(d) / "there"
        root.mkdir(), other.mkdir()
        (other / "build-hip" / "qfn").mkdir(parents=True)
        (other / "build-hip" / "qfn" / "saguaro-qfn").write_text("")
        return root, other

    def test_with_a_plan_every_session_gets_it_and_the_line_gains_the_arms(self):
        with tempfile.TemporaryDirectory() as d:
            root, other = self._roots(d)
            plan = MB.plan_parallel(list(range(20000)), 65536)
            lines, records, runs, recorded = self._run(root, other, plan)
            self.assertEqual(len(recorded), 4)                            # (2 rounds x 2 sides)
            self.assertTrue(all(k.get("par") is plan for k in recorded))  # (the plan rides every session)
            self.assertTrue(all(k.get("cfg_places") == 4 for k in recorded))
            self.assertIn("1 at once", records[-1])                       # (the compare line carries the arms)
            self.assertIn("4 at once", records[-1])
            self.assertTrue(any("several at once" in x for x in lines))   # (the bench table shows the section)

    def test_without_a_plan_the_sessions_run_as_before_and_the_line_is_the_old_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            root, other = self._roots(d)
            lines, records, runs, recorded = self._run(root, other, None)
            self.assertEqual(len(recorded), 4)
            self.assertTrue(all(k.get("par") is None for k in recorded))
            self.assertNotIn("at once", records[-1])                      # (no arms: the old compare line)
            self.assertFalse(any("several at once" in x for x in lines))


class BenchPlansTheRoundsForAnAofB(unittest.TestCase):
    """PLAN-g3-compare-parallel step 1's gate, run: bench() plans the several-at-once rounds for --compare only
    when the config has >= 2 places and --bench-parallel is on (issue #30), and hands the plan and the config's
    places to bench_compare.  bench_compare is a recorder here (the rounds themselves are tested above); every
    card / build / subprocess probe is barred or faked - no card, no engine."""

    def _bench(self, root, parallel, places):
        cfg = _qfn_cfg(root)
        if places:
            cfg["parallel"] = places
        cfg_file = root / "cfg.json"
        cfg_file.write_text(json.dumps(cfg))
        seen = {}

        def fake_bench_compare(*a, **k):
            seen.update(k)
            return ["line"], ["record"], {"this": [], "other": []}

        with _no_subprocess(), \
                patch.object(maya, "ROOT", root), \
                patch.object(maya, "select_build_backend"), \
                patch.dict(os.environ, {"SAGUARO_HOLD_DIR": str(root / "no-hold")}), \
                patch("urllib.request.urlopen", side_effect=OSError("no server on the harness's port")), \
                patch.dict(sys.modules, {"strata_tokenizer": _fake_tokenizer_module()}), \
                patch.object(maya.S, "gpus", return_value=[{"index": 0, "name": "Fake Card", "driver": "999.0"}]), \
                patch.object(maya.S, "amd_gpus", side_effect=_barred), \
                patch.object(maya.S, "intel_gpus", side_effect=_barred), \
                patch.object(MB, "machine_quiet", side_effect=_barred), \
                patch.object(MB, "wait_quiet", return_value=[]), \
                patch.object(MB, "take_locks", return_value=[]), \
                patch.object(MB, "release_locks"), \
                patch.object(MB, "lock_ok_asked", return_value=False), \
                patch.object(MB, "anyway_asked", return_value=False), \
                patch.object(MB, "start_command", side_effect=_barred), \
                patch.object(MB, "commit_of", return_value="deadcode1"), \
                patch.object(maya, "bench_compare", side_effect=fake_bench_compare):
            ret = maya.bench(cfg_file, "9.9.9", compare="v1.2.5", parallel=parallel)
        return ret, seen

    def test_a_compare_with_two_or_more_places_gets_a_plan(self):
        with tempfile.TemporaryDirectory() as d:
            ret, seen = self._bench(Path(d), parallel=True, places=4)
        self.assertEqual(ret, 0)
        self.assertIsNotNone(seen.get("par_plan"))
        self.assertEqual(seen.get("cfg_places"), 4)

    def test_a_compare_under_two_places_gets_no_plan(self):
        with tempfile.TemporaryDirectory() as d:
            ret, seen = self._bench(Path(d), parallel=True, places=1)
        self.assertEqual(ret, 0)
        self.assertIsNone(seen.get("par_plan"))

    def test_bench_parallel_off_gets_no_plan(self):
        with tempfile.TemporaryDirectory() as d:
            ret, seen = self._bench(Path(d), parallel=False, places=4)
        self.assertEqual(ret, 0)
        self.assertIsNone(seen.get("par_plan"))


if __name__ == "__main__":
    unittest.main()
