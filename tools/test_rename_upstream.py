"""tools/test_rename_upstream.py - the rename layer's one command (tools/saguaro/rename_upstream.py) and its shared
table (rename_rules.py): every family with a positive and a negative example, idempotence over a fixture tree,
the M1 hand-rename cases reproducing from upstream v1.1.78's text to our committed text, and the exception list
untouched.  No GPU, no network, no writes: the tool runs over in-memory files (plan_tree) and its --check over
the real tree.

    python -m unittest tools.test_rename_upstream -v
"""
from pathlib import Path
import os
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools" / "saguaro")]
import rename_rules as T          # noqa: E402
import rename_env as renv         # noqa: E402
import rename_upstream as ru      # noqa: E402


def F(rel, text, explicit=False):
    """one in-memory tree file, in collect()'s shape (the path need not exist: only the suffix is read)"""
    p = Path(rel)
    return rel, [p, renv.family_of(p), text, False, explicit]


def run(*files):
    """plan every family over the given files; returns (texts, changed)"""
    texts, changed, _ = ru.plan_tree(dict(files))
    return texts, changed


def upstream(rel):
    """v1.1.78's own text for a path (the M1 intake's input; the tag is local, git only)"""
    got = subprocess.run(["git", "show", f"v1.1.78:{rel}"], cwd=ROOT, capture_output=True, text=True)
    if got.returncode != 0 and "invalid object name" in got.stderr:   # (a checkout without upstream's tags: CI)
        raise unittest.SkipTest("upstream tag v1.1.78 is not in this checkout")
    assert got.returncode == 0, got.stderr
    return got.stdout


def committed(rel, sha):
    """our committed text for a path at a commit - the text the hand-rename left; a later prose edit in the
    working copy is no fault of the tool, which is only asked to reproduce the rename"""
    got = subprocess.run(["git", "show", f"{sha}:{rel}"], cwd=ROOT, capture_output=True, text=True)
    assert got.returncode == 0, got.stderr
    return got.stdout


def one(text, rel="x/y.md"):
    return run(F(rel, text))[0][rel]


class Settings(unittest.TestCase):
    def test_new_setting_caught_by_pattern(self):
        cpp = 'static const char* v = std::getenv("MAYA_SOMETHING_NEW");   // MAYA_SOMETHING_NEW in the comment\n'
        out = run(F("src/core/n.cu", cpp))[0]["src/core/n.cu"]
        self.assertIn('getenv("SAGUARO_SOMETHING_NEW")', out)
        self.assertIn("// SAGUARO_SOMETHING_NEW in the comment", out)     # the proven mention follows

    def test_strata_prefix_merges_into_the_one_name(self):
        cpp = 'const char* v = std::getenv("STRATA_OLD_THING");  // and STRATA_OLD_THING again\n'
        out = run(F("src/a.cu", cpp))[0]["src/a.cu"]
        self.assertIn('getenv("SAGUARO_OLD_THING")', out)
        self.assertNotIn("STRATA_OLD_THING", out)

    def test_config_key_renamed(self):
        out = run(F("configs/c.json", '{"env": {"MAYA_BENCH_LOCK_OK": "1"}}'))[0]["configs/c.json"]
        self.assertIn('"SAGUARO_BENCH_LOCK_OK"', out)

    def test_words_and_build_options_stay(self):
        cpp = '#define MAYA_EXPORT_API x\nint MAYA_HELPER_FN = 1;   // a bare identifier\n'
        cmake = 'option(MAYA_VISION_FULL "lean or full" OFF)\ntarget_compile_definitions(m PRIVATE MAYA_XOR_BPERMUTE)\n'
        sh = 'cmake --build build -DMAYA_BUILD_TESTS=ON\n'
        out = run(F("src/a.cpp", cpp), F("CMakeLists.txt", cmake), F("build.sh", sh))[0]
        self.assertEqual(out["src/a.cpp"], cpp)
        self.assertEqual(out["CMakeLists.txt"], cmake)      # build options and defines stay MAYA_*
        self.assertEqual(out["build.sh"], sh)               # a -DNAME= build flag stays
        self.assertEqual(one("MAYA_METAL example in prose\n", "docs/d.md"), "MAYA_METAL example in prose\n")


class Internal(unittest.TestCase):
    def test_internal_names_renamed(self):
        cpp = ('#include "strata/core.h"\nnamespace strata {\n'
               'void f() { strata::g(); }\nvoid* p = include/"strata";\n')
        out = run(F("src/a.cpp", cpp))[0]["src/a.cpp"]
        self.assertIn('#include "maya/core.h"', out)
        self.assertIn("namespace maya", out)
        self.assertIn("maya::g()", out)

    def test_pack_format_and_maya_line_kept(self):
        cpp = ('int strata_pack_size(); int strata_fmt();   // the Strata pack format stays\n'
               '#include "strata_fmt/x.h"\n')
        out = run(F("src/a.cpp", cpp))[0]["src/a.cpp"]
        self.assertEqual(out, cpp)

    def test_build_option_not_renamed_beside_the_maya_spelling(self):
        line = '#ifdef STRATA_USE_HIP   // this line also names MAYA_USE_HIP: the old spelling beside the new\n'
        out = run(F("src/a.cu", line))[0]["src/a.cu"]
        self.assertEqual(out, line)


class LogPrefixes(unittest.TestCase):
    def test_engine_prefixes(self):
        cpp = ('fprintf(stderr, "maya generate: hi\\n");\n'
               'fprintf(stderr, "ds4: no expert profile (%s)\\n", p);\n'
               'fprintf(stderr, "maya-vision: encoding\\n");\n'
               'fprintf(stderr, "maya-ds4: the lane\\n");\n')
        out = run(F("src/ds4/m.cu", cpp))[0]["src/ds4/m.cu"]
        self.assertIn('"saguaro generate: hi\\n"', out)
        self.assertIn('"saguaro ds4: no expert profile', out)
        self.assertIn('"saguaro vision: encoding\\n"', out)
        self.assertIn('"saguaro ds4: the lane\\n"', out)

    def test_not_prefixes_stay(self):
        cpp = ('fprintf(stderr, "strata:requests_total %f\\n", v);   // metric: no space after the colon\n'
               'const char* k = "strata.ple.format";\nfprintf(stderr, "ds4.txt: no such file\\n");\n'
               'usage(stderr, "maya generate --pack f ...\\n");\nfprintf(stderr, "bare strata here\\n");\n')
        import rename_log_prefixes as rlp
        self.assertEqual(rlp.rewrite(cpp)[0], cpp)            # the prefix rules alone leave every line
        out = run(F("src/b.cpp", cpp))[0]["src/b.cpp"]        # the other families leave them too
        self.assertEqual(out, cpp)

    def test_own_banner_outside_the_engine_sources_stays(self):
        cpp = 'std::puts("ds4 path policy: passed");\n'      # a test's own line, not an engine log
        out = run(F("tests/ds4_path_policy_test.cpp", cpp))[0]["tests/ds4_path_policy_test.cpp"]
        self.assertEqual(out, cpp)


class Names(unittest.TestCase):
    def test_program_and_launcher_names(self):
        md = ("run `python maya.py --bench` or `./maya.sh --bench`, see START-MAYA.bat;\n"
              "the files are maya-nightly.json, maya-nightly-status.txt and maya-nightly-glm-5.3.tokens.json;\n"
              'temp dirs: prefix="maya-vision-http-", PICTURE_DIR_PREFIXES ("maya-vision-", "maya-ds4-pictures-",'
              ' "maya-hy4-pictures-", "maya-mm3-pictures-")\n')
        out = one(md, "docs/d.md")
        self.assertIn("python saguaro.py", out)
        self.assertIn("./saguaro.sh", out)
        self.assertIn("START-SAGUARO.bat", out)
        self.assertIn("saguaro-nightly.json", out)
        self.assertIn("saguaro-nightly-glm-5.3.tokens.json", out)
        self.assertIn('"saguaro-vision-http-"', out)
        self.assertIn('"saguaro-ds4-pictures-"', out)
        self.assertIn('"saguaro-hy4-pictures-"', out)
        self.assertIn('"saguaro-mm3-pictures-"', out)

    def test_c122_config_name_placeholders(self):
        """C122: the generic config-name placeholder follows the saguaro- family; the concrete maya-*.json file
        names a running install points at stay (config_names finds both families)."""
        md = ("start it with `saguaro.py --config maya-<model>.json`; its run-maya-<model>.sh (run-maya-<model>.bat\n"
              "on Windows) does the same; the configs maya-ds4.json and maya-mm3.json of older installs stay\n")
        out = one(md, "docs/d.md")
        self.assertIn("--config saguaro-<model>.json", out)
        self.assertIn("run-saguaro-<model>.sh", out)
        self.assertIn("run-saguaro-<model>.bat", out)
        self.assertIn("maya-ds4.json", out)
        self.assertIn("maya-mm3.json", out)

    def test_review_and_fix_notes_are_skipped(self):
        """the review's and the fix report's own notes quote both name families to describe them: skipped like
        the PLAN / REPORT notes they are written from"""
        for rel in ("REVIEW-RESULT.md", "REVIEW-RESULT-c122-config-names.md", "FIX-REPORT.md",
                    "PLAN-c122-config-names.md", "REPORT-c122-config-names.md", "LICENSE", "LICENSE.md"):
            self.assertTrue(T.skipped(rel), rel)
        self.assertFalse(T.skipped("docs/SETUP.md"))

    def test_server_log_tag_and_launcher_switch(self):
        out = run(F("serve/s.py", 'print(f"[maya] the GPUs freed")\n'))[0]["serve/s.py"]
        self.assertIn("[saguaro]", out)
        out = run(F("src/g.cu", '// maya --speed-calibration times it again\n'))[0]["src/g.cu"]
        self.assertIn("saguaro.py --speed-calibration", out)

    def test_names_that_stay(self):
        text = ('exe glob "maya-*.json": maya-ds4.json, maya-mm3.json, maya-hy4-flash-maya-s.json, .maya-switch.json;\n'
                "cmake --build build-vision --target maya-vision; targets maya_kernels, maya_mmq; build/MAYA-BUILD.json;\n"
                'localStorage.getItem("maya." + k); serve --engine maya; engine_kind=ds4; maya_vision.cpp;\n'
                "./serve-maya.sh status; tools/maya_nightly.py and maya_golden.py keep their names; `maya.shard`-like"
                " words and myamaya.py too\n")
        self.assertEqual(one(text, "docs/d.md"), text)

    def test_exceptions_are_reported_not_rewritten(self):
        texts, changed = run(F("src/hy4/hy4_main.cpp", "// HY4_FETCH_MEASURE=1 or maya --speed-calibration measures\n"))
        self.assertEqual(texts["src/hy4/hy4_main.cpp"].count("maya --speed-calibration"), 1)
        self.assertEqual(changed, {})


class SharedSkipLists(unittest.TestCase):
    """findings 1: the four tools read ONE skip list and ONE exception list (rename_rules), no private copies"""

    def test_one_skip_list_for_every_tool(self):
        for rel in ("ref/x/y.md", "scratch/notes.md", "tools/test_rename_upstream.py", "docs/UPSTREAM.md",
                    "docs/triage/x.md", "engines/qfn/third_party/a/b.md", "build-today/x.cu", "CHANGELOG.md",
                    "docs/NEXT-step.md", "LICENSE.hy4-flash", "logs/run.log"):
            self.assertTrue(T.skipped(rel), rel)
        for rel in ("src/core/x.cu", "docs/SETTINGS.md", "saguaro.py", "tools/qfn_fit.py",
                    "engines/qfn/src/core/x.cu"):              # engines/qfn stays IN for settings and prefixes
            self.assertFalse(T.skipped(rel), rel)

    def test_internal_scope_adds_qfn_and_the_record_texts(self):
        for rel in ("engines/qfn/src/core/x.cu", "engines/qfn/include/strata/x.h", "tools/qfn/kl.py",
                    "serve/qfn_engine.py", "docs/MI50_VALIDATION.md", "docs/DGX_SPARK.md", "ref/x.md"):
            self.assertTrue(T.internal_skipped(rel), rel)
        for rel in ("src/core/x.cu", "saguaro.py", "docs/SETTINGS.md"):
            self.assertFalse(T.internal_skipped(rel), rel)

    def test_exception_hits_line_up_with_the_file_on_disk(self):
        """finding 5: exception_hits reads the files as they were collected, not the planned texts - a plan
        that shifted a file's text cannot make the reported line drift from the file on disk"""
        rel = "src/hy4/hy4_main.cpp"
        on_disk = '#include "x"\n// HY4_FETCH_MEASURE=1 or maya --speed-calibration measures\n'
        files = {rel: [Path(rel), "cpp", on_disk, False, False]}
        self.assertEqual(ru.exception_hits(files), [rel + ":2: maya"])
        # the pre-fix report came from the planned texts: a file whose text gained a line reported one lower
        shifted = {rel: [Path(rel), "cpp", "\n" + on_disk, False, False]}
        self.assertEqual(ru.exception_hits(shifted), [rel + ":3: maya"])

    def test_exception_mask_round_trip(self):
        t = 'port = getenv("STRATA_PORTABLE");  // start Maya again\n'
        m, hid = T.mask_exceptions(t, "saguaro.py")
        self.assertNotIn("STRATA_PORTABLE", m)
        self.assertNotIn("Maya", m)
        self.assertEqual(T.unmask_exceptions(m, hid), t)
        self.assertEqual(T.mask_exceptions(t, "src/a.cpp")[0], t)     # only the named file's strings are hidden


class Brand(unittest.TestCase):
    def test_user_visible_docs(self):
        out = one("Maya checks the Installer's path. Put the folder on PATH and restart Maya.\n", "docs/SETUP.md")
        self.assertIn("Saguaro checks the Installer", out)
        self.assertIn("restart Saguaro.", out)

    def test_versions_and_quants_stay(self):
        out = one("Project Maya checks the Installer's path; tested on Maya v1.1.78 and stock Maya v1.1.5;\n"
                  "the Maya quant Maya-S24 beside Maya-M, Maya-L.\n", "docs/d.md")
        self.assertIn("Project Saguaro checks the Installer", out)
        self.assertIn("Maya v1.1.78", out)
        self.assertIn("Maya v1.1.5", out)
        self.assertIn("Maya-S24 beside Maya-M, Maya-L", out)

    def test_brand_is_docs_only(self):
        out = run(F("saguaro.py", 'warn("fix it, then start Maya again")\n'))[0]["saguaro.py"]
        self.assertIn("start Maya again", out)          # product strings wait for a product pass (notes.md C)


class FixtureTree(unittest.TestCase):
    def fixture(self):
        return (
            F("src/ds4/model.cu",
              'const char* v = std::getenv("MAYA_DS4_SLOT_KEEP");   // MAYA_DS4_SLOT_KEEP here too\n'
              'fprintf(stderr, "ds4: slot dir %s\\n", v);\n'),
            F("serve/server.py", 'print("[maya] starting the engine")\n'
                                 'P = ("maya-vision-", "maya-ds4-pictures-")   # see maya.py\n'),
            F("docs/R.md", "All three sit on `./maya.sh --bench`; the file is maya-nightly.json.\n"
                           "restart Maya to apply it. Project Maya and Maya v1.1.78 stay; Maya-S too.\n"),
            F("CMakeLists.txt", "option(STRATA_VISION_FULL \"\" OFF)\nadd_executable(maya src/program/generate.cpp)\n"
                                "#include-dir strata comment: strata:: and include/strata/x.h\n"),
            F("src/a.cpp", '#include "strata/core.h"\nnamespace strata { int strata_pack(); }\n'),
            F("configs/maya-x.json", '{"env": {"MAYA_BENCH_LOCK_OK": "1"}}\n'),
            F("serve/web/lib.js", 'localStorage.setItem("maya." + k, v);\nprint("[maya] in js");\n'))

    def test_every_family_fires_where_it_should(self):
        texts, changed = run(*self.fixture())
        self.assertIn('getenv("SAGUARO_DS4_SLOT_KEEP")', texts["src/ds4/model.cu"])
        self.assertIn("// SAGUARO_DS4_SLOT_KEEP here too", texts["src/ds4/model.cu"])
        self.assertIn('"saguaro ds4: slot dir', texts["src/ds4/model.cu"])
        self.assertIn('print("[saguaro] starting the engine")', texts["serve/server.py"])
        self.assertIn('("saguaro-vision-", "saguaro-ds4-pictures-")', texts["serve/server.py"])
        self.assertIn("# see saguaro.py", texts["serve/server.py"])
        self.assertIn("`./saguaro.sh --bench`", texts["docs/R.md"])
        self.assertIn("saguaro-nightly.json", texts["docs/R.md"])
        self.assertIn("restart Saguaro", texts["docs/R.md"])
        self.assertIn("Project Maya and Maya v1.1.78 stay; Maya-S too", texts["docs/R.md"])
        self.assertIn("option(MAYA_VISION_FULL", texts["CMakeLists.txt"])       # STRATA_ build option -> MAYA_
        self.assertIn("add_executable(maya ", texts["CMakeLists.txt"])          # the engine target keeps its name
        self.assertIn('#include "maya/core.h"', texts["src/a.cpp"])
        self.assertIn("namespace maya", texts["src/a.cpp"])
        self.assertIn("int strata_pack()", texts["src/a.cpp"])                  # the pack format keeps its name
        self.assertIn('"SAGUARO_BENCH_LOCK_OK"', texts["configs/maya-x.json"])  # the key renames, the file name stays
        self.assertIn('"maya." + k', texts["serve/web/lib.js"])                 # the browser key stays
        self.assertIn('print("[saguaro] in js")', texts["serve/web/lib.js"])
        for rel in ("src/ds4/model.cu", "serve/server.py", "docs/R.md", "CMakeLists.txt", "src/a.cpp",
                    "configs/maya-x.json", "serve/web/lib.js"):
            self.assertIn(rel, changed)

    def test_idempotent_over_the_fixture_tree(self):
        texts, _ = run(*self.fixture())
        again = {rel: [ent[0], ent[1], texts[rel], False, False] for rel, ent in dict(self.fixture()).items()}
        texts2, changed2, _ = ru.plan_tree(again)
        self.assertEqual(changed2, {})
        self.assertEqual(texts2, texts)


class M1FromV1178(unittest.TestCase):
    """the M1 hand renames, reproduced by the tool alone: upstream v1.1.78's text in, our committed text out"""

    FILES = ["src/core/vram_late.hpp", "serve/test_vision_cache.py", "serve/server.py", "docs/SETUP.md",
             "docs/RELEASE-CHECKS.md", "src/ds4/ds4_model.cu", "src/core/glm_fast_path.cu", "src/core/glm_window.cu",
             "src/kernels/cuda/glm_fast.cu"]     # the last one proves MAYA_GLM_DSA_SCORE2 the setting it is (02c95f94a)

    @classmethod
    def setUpClass(cls):
        texts, _ = run(*(F(rel, upstream(rel)) for rel in cls.FILES))
        cls.texts = texts

    def line(self, rel, needle, text):
        return next((l for l in text.splitlines() if needle in l), None)

    def test_whole_files_that_renamed_cleanly(self):
        for rel in ("src/core/vram_late.hpp",        # b2e85aa52: the settings lines (SAGUARO_VRAM_LATE_* et al.)
                    "serve/test_vision_cache.py"):   # fe22cd559: the maya-vision-http- temp prefix
            with self.subTest(rel):
                self.assertEqual(self.texts[rel], (ROOT / rel).read_text())

    def test_settings_lines_match_our_commit(self):
        for rel, needle in (("src/core/vram_late.hpp", "SAGUARO_VRAM_LATE_MB=0 turns this off"),
                            ("src/ds4/ds4_model.cu", 'std::getenv("SAGUARO_DS4_PROMPT_SKIP")'),
                            # a comment mention, as 02c95f94a's was: that one's sentence was re-indented and re-wrapped
                            # by our tree since (the block moved), so a line of it no longer stands for the rename
                            ("src/core/glm_window.cu", "SAGUARO_GLM_WIN_MLA=0: mla() per token")):
            with self.subTest(rel, needle=needle):
                self.assertEqual(self.line(rel, needle, self.texts[rel]), self.line(rel, needle, (ROOT / rel).read_text()))

    def test_log_prefix_lines_match_our_commit(self):
        for rel, needle in (("src/ds4/ds4_model.cu", "saguaro ds4: expert profile %s ignored"),        # 02c95f94a
                            ("serve/server.py", "[saguaro] starting the engine")):                     # ef27c2650
            with self.subTest(rel, needle=needle):
                self.assertEqual(self.line(rel, needle, self.texts[rel]), self.line(rel, needle, (ROOT / rel).read_text()))

    def test_name_and_brand_lines_match_our_commit(self):
        # the commit column: HEAD where the line still reads as the hand-rename left it, and the commit that
        # made the rename where the prose was edited afterwards - 27f3266e0 (P124n nit 8) turned "All three sit
        # on" into "The first three" and re-wrapped the bench sentence in docs/RELEASE-CHECKS.md; the tool is
        # not asked to undo that edit, only to reproduce the rename onto the text the intake commit left
        for rel, needle, sha in (("docs/RELEASE-CHECKS.md", "sit on `./saguaro.sh --bench`", "b2e85aa52"),
                                 ("docs/RELEASE-CHECKS.md", "`saguaro-nightly.json` in the checkout", "HEAD"),
                                 ("docs/SETUP.md", "Saguaro checks the Installer", "HEAD"),              # 2d4246a26
                                 ("docs/SETUP.md", "restart Saguaro", "HEAD"),
                                 ("src/core/glm_fast_path.cu", "saguaro.py --speed-calibration marks", "HEAD")):  # a4a45bd71
            with self.subTest(rel, needle=needle):
                self.assertEqual(self.line(rel, needle, self.texts[rel]), self.line(rel, needle, committed(rel, sha)))

    def test_idempotent_on_the_upstream_text(self):
        again = {rel: [Path(rel), renv.family_of(Path(rel)), self.texts[rel], False, False] for rel in self.FILES}
        texts2, changed2, _ = ru.plan_tree(again)
        self.assertEqual(changed2, {})
        self.assertEqual(texts2, self.texts)


class EnginesQfn(unittest.TestCase):
    """finding 3: the one command covers engines/qfn as the union of the old scripts did - the settings and
    log-prefix passes sweep its sources; the internal / names / brand families stop before that tree"""

    def test_settings_and_prefixes_fire_in_qfn_sources(self):
        cpp = ('const char* v = std::getenv("MAYA_QFN_NEW_THING");\n'
               'fprintf(stderr, "strata qfn stage: hi\\n");\n')
        texts, changed = run(F("engines/qfn/src/core/n.cu", cpp))
        out = texts["engines/qfn/src/core/n.cu"]
        self.assertIn('getenv("SAGUARO_QFN_NEW_THING")', out)
        self.assertIn('"saguaro qfn stage: hi\\n"', out)
        self.assertEqual(sorted(changed["engines/qfn/src/core/n.cu"]), ["logprefix", "settings"])
        texts, changed = run(F("engines/qfn/tools/vision/e.cpp", 'fprintf(stderr, "ds4: enc\\n");\n'))
        self.assertIn('"saguaro ds4: enc\\n"', texts["engines/qfn/tools/vision/e.cpp"])

    def test_the_qfn_tree_itself_stays(self):
        cpp = ('#include "strata/core.h"\nnamespace strata { void f() { strata::g(); } }\n'
               'static const char* s = "maya-ds4 build";\n')
        cmake = 'option(STRATA_QFN_EXPERIMENT "x" OFF)\ntarget_compile_definitions(q PRIVATE STRATA_QFN_X)\n'
        md = 'run `python maya.py --bench` or `./maya.sh`; restart Maya.\n'
        texts, changed = run(F("engines/qfn/include/strata/core.h", cpp),
                             F("engines/qfn/CMakeLists.txt", cmake),
                             F("engines/qfn/README.md", md),
                             F("tools/qfn/util.py", 'print("run maya.py --bench")\n'),
                             F("serve/qfn_engine.py", 'print("[maya] qfn up")\n'))
        self.assertEqual(changed, {})
        self.assertEqual(texts["engines/qfn/include/strata/core.h"], cpp)
        self.assertEqual(texts["engines/qfn/CMakeLists.txt"], cmake)
        self.assertEqual(texts["engines/qfn/README.md"], md)
        self.assertEqual(texts["tools/qfn/util.py"], 'print("run maya.py --bench")\n')
        self.assertEqual(texts["serve/qfn_engine.py"], 'print("[maya] qfn up")\n')


class Paths(unittest.TestCase):
    """finding 2: --paths applies the skip filter, and the MAYA_* doc prefix counts only under docs/"""

    def test_path_names_and_skips(self):
        for rel, want in (("maya.py", "saguaro.py"), ("tools/maya.sh", "tools/saguaro.sh"),
                          ("START-MAYA.bat", "START-SAGUARO.bat"), ("docs/MAYA_GPU.md", "docs/SAGUARO_GPU.md"),
                          ("docs/deep/MAYA_2.md", "docs/deep/SAGUARO_2.md")):
            self.assertEqual(ru.path_new(rel), want)
        for rel in ("scratch/maya.py", "ref/vendor/maya.sh", "third_party/x/START-MAYA.bat",
                    "build-today/maya.py", "engines/qfn/src/maya.py", "serve/qfn_engine.py", "CHANGELOG.md",
                    "docs/triage/MAYA_X.md", "MAYA_NOT_A_DOC.md", "src/MAYA_NOT_A_DOC.md",
                    "docs/notes.md", "src/core/x.cu"):
            self.assertIsNone(ru.path_new(rel), rel)

    def test_paths_mode_skips_scratch_and_vendored_names(self):
        """a scratch file named maya.py / MAYA_X.md: --paths prints nothing, and the walk prunes build dirs"""
        d = ROOT / "scratch" / "p9_paths"
        d.mkdir(parents=True, exist_ok=True)

        def clean():
            for p in sorted(d.rglob("*"), reverse=True):
                p.unlink() if p.is_file() else p.rmdir()
            d.rmdir()
        self.addCleanup(clean)
        (d / "maya.py").write_text("print(1)\n")
        (d / "MAYA_NOT_A_DOC.md").write_text("x\n")
        (d / "build-today").mkdir()
        (d / "build-today" / "maya.sh").write_text("echo\n")
        got = subprocess.run([sys.executable, "tools/saguaro/rename_upstream.py", "--paths", "scratch/p9_paths"],
                             cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(got.returncode, 0, got.stderr[-2000:])
        self.assertEqual(got.stdout, "")


_CRLF_CHECK_SKIP = ("on a CRLF checkout rename_env.load()'s byte read - no newline normalisation, it must preserve "
                    "the BOM and write back exactly - makes --check compare CRLF text against the LF plan and report "
                    "2 files as changed (app/model_host/host_main.cpp, models/nemochonk/model/nc_state.cpp); whether "
                    "--check should normalise newlines is a product decision - kept as an open question in "
                    "REPORT-win-tests-triage.md")


class RealTree(unittest.TestCase):
    def run_tool(self, script):
        got = subprocess.run([sys.executable, "tools/saguaro/" + script, "--check"],
                             cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(got.returncode, 0, script + "\n" + got.stdout[-2000:] + got.stderr[-2000:])
        return got.stdout

    @unittest.skipIf(os.name == "nt", _CRLF_CHECK_SKIP)
    def test_check_passes_over_the_worktree(self):
        self.assertIn("CHECK OK", self.run_tool("rename_upstream.py"))

    @unittest.skipIf(os.name == "nt", _CRLF_CHECK_SKIP)
    def test_internal_tool_check_passes_over_the_worktree(self):
        """finding 1: rename_internal_maya --check no longer prints the test module, the triage record or the
        exception-list names as strata residue - it reads the shared skip and exception lists"""
        out = self.run_tool("rename_internal_maya.py")
        self.assertNotIn("test_rename_upstream", out)
        self.assertNotIn("TRIAGE-upstream-prs", out)
        self.assertNotIn("docs/SETTINGS.md", out)

    def test_env_check_does_not_see_the_test_module_fixture(self):
        """finding 1 (and nit 4): the fixture settings live in a skipped module, so they are not collisions
        of themselves; rename_env --check is green by design, not by coincidence.  int-136: the assertion
        reads the report's working part - the uses summary, the collisions, the allowlist - because an
        inventory doc that lists the fixture names on purpose (docs/design/arch14/legacy-names.md §4, the
        1.3-era survey of exactly this layer) puts them in the informational "kept as words" list, which
        is the report saying the names stay, not the report treating them as settings"""
        out = self.run_tool("rename_env.py")
        self.assertIn("CHECK OK", out)
        working = out.split("kept as words")[0]
        for fixture in ("MAYA_SOMETHING_NEW", "MAYA_DS4_SLOT_KEEP", "STRATA_OLD_THING", "MAYA_BENCH_LOCK_OK"):
            self.assertNotIn(fixture, working)


if __name__ == "__main__":
    unittest.main()
