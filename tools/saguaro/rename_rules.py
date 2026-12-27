#!/usr/bin/env python3
"""tools/saguaro/rename_rules.py - the rename layer's rule table in ONE place (docs/UPSTREAM.md section 2).

The four rename tools read their patterns from here and hold no duplicated rules:
  rename_env.py             the settings family (MAYA_X / STRATA_X -> SAGUARO_X, context proved)
  rename_internal_maya.py   the internal family (upstream v1.1.75's strata -> maya, kept as ours)
  rename_log_prefixes.py    the engine log prefixes ("strata part:" / "ds4:" -> "saguaro ...")
  rename_upstream.py        ALL of them plus the name families below, as one command - inside engines/qfn only
                            the settings and prefix passes run (INTERNAL_SKIP_PATHS below): its own tree, its
                            CMake project and its STRATA_ options stay, as the two old qfn-sweeping scripts have

Name families (the hand renames the M1 intake needed, scratch/notes.md section B):
  NAMES_RULES      the program's and the launcher's names in text: maya.py / maya.sh -> saguaro.py / saguaro.sh,
                   START-MAYA.bat, maya-nightly*, the saguaro-* temp-dir prefixes, `maya --speed-calibration`
  BRAND_RULES      brand words in user-visible docs: "restart Maya" / "Maya checks ..." -> Saguaro; "Maya v1.1.x"
                   and the Maya quant names (Maya-S/M/L/XS/S24) stay (Q2); the credits are no longer pinned (A1)
  INTERNAL_PATHS   the path renames the families assume (include/strata -> include/maya, maya.py -> saguaro.py ...)

Words are split in the definitions so scanning this folder finds no complete old name to rename (the same trick
the three scripts use).  Everything here is pure data plus the two small sub-functions the internal family needs;
idempotence holds because no rule's replacement is ever a rule's match.
"""
from __future__ import annotations

import re
from pathlib import Path

# ---- the settings family (tools/saguaro/rename_env.py) ---------------------------------------------------------

NEW = "SA" + "GUARO_"                                    # our one setting prefix
OLD_ENV = ("MA" + "YA", "ST" + "RATA")                   # the two old prefixes (one setting behind the alias code)
NAME = re.compile(r"\b(" + "|".join(OLD_ENV) + r")_([A-Z0-9_]+)\b")
HAS_SAGUARO = re.compile(r"\b" + "SAGUARO" + r"_([A-Z0-9_]+)\b")

# not settings, and not recognised as words automatically because a script or a config spells them anyway (a usage
# example's placeholder for the metal engine's binary, and the hip build scripts' CMake variable / C++ macro names)
ALLOW = {"MA" + "YA_METAL", "MAYA_USE_HIP", "STRATA_USE_HIP", "STRATA_HIP_ARCHS", "MAYA_HIP_ARCHS",
         "STRATA_VISION_HIP_ARCHS", "MAYA_VISION_HIP_ARCHS",
         # the CMake option of engines/qfn (its project keeps STRATA_ names): gone since the Pascal / Volta
         # tier landed (S11) - tools/test_setup_qfn.py quotes it to say so and to pin its absence from the build
         "STRATA_EXPERIMENTAL_SM60"}

# ---- the internal family (tools/saguaro/rename_internal_maya.py) ------------------------------------------------

INT_OLD, INT_NEW = "st" + "rata", "ma" + "ya"          # upstream v1.1.75's own internal rename, kept as ours
UP = INT_OLD.upper()

# lowercase words that are code names upstream renamed (cmake targets, a few helpers); others (the Strata pack
# format's strata_fmt / strata_pack / strata_inkling - they name files on users' disks -) stay.  The kq libraries'
# old name was on this list until the kq-lib-rename (1.3.5): the QFN kernel libraries are OUR build artifacts,
# renamed libsaguaro_kq* / saguaro_kq*.dll, so the old name names nothing that stays (the CHANGELOG's history
# line is skipped with the register; a stray old name in a CMake file should not survive a rename pass as it is)
INT_CODE_WORDS = {"mmq", "cpu_pause", "store_fence", "engine", "mmq_pool_slab", "dp4a_sm60", "q2_kernel",
                  "kernels_cpu", "kernels", "hipblas_set_workspace_noop", "profile_version_test",
                  "profile_save_test", "ik_oracle", "ik_oracle_help", "glm_maya_sync_test", "gguf_reader_test",
                  "ds4_ablate", "ds4_ablate_junk", "mm3_ablate_missing", "warnings", "prefill", "platform",
                  "core", "spec", "program", "artifact", "ngram", "plan"}
# engines/qfn's own CMake option names, quoted where they stay STRATA_ (docs/FEATURES.md: the gone Pascal gate)
INT_KEEP_UPPER = {"STRATA_EXPERIMENTAL_SM60"}
INT_KEEP_LOWER = re.compile(r"^(fmt|pack|inkling|fmt_test|fmt_gpu_test|ref|tokenizer)\b")

# engines/qfn keeps its own include/strata tree (INTERNAL_SKIP_PATHS): a path into it named from OUR tree
# (engines/qfn/include/strata/program/x.hpp) says where the file really lives - not residue, never rewritten
R_INC = re.compile(r"(?<!engines/qfn/)\binclude/" + INT_OLD + r"(?=[/\s\"'`)\]>;:,]|$)", re.M)
R_DIR = re.compile(r"(?<![\w.-])(?<!tools/)(?<!docs/)(?<!qfn/)(?<!qfn/include/)" + INT_OLD +
                   r"/(?=(core|kernels|spec|platform|artifact|prefill|program|plan|ngram|hip_compat)/)")
R_HDR = re.compile(r"([\"<])" + INT_OLD + r"/")
R_PYP = re.compile(r"([\"'])include\1 / ([\"'])" + INT_OLD + r"\2")   # Python's "include" / "strata" path pieces
R_NS = re.compile(r"\b" + INT_OLD + r"(?=::)")
R_NSD = re.compile(r"\bnamespace " + INT_OLD + r"\b")
R_UP = re.compile(r"(?:\b|(?<=-D)|(?<=/D))" + UP + r"_([A-Z0-9][A-Z0-9_]*)\b")
R_LOW = re.compile(r"(?<![/\w.])(_?)" + INT_OLD + r"_(\w+)")

INT_TEXT_SUFFIXES = {".c", ".h", ".hpp", ".cpp", ".cc", ".cu", ".cuh", ".hip", ".inc", ".inl", ".metal", ".mm",
                     ".py", ".sh", ".ps1", ".bat", ".cmd", ".cmake", ".txt", ".md", ".yml", ".yaml", ".json", ".in", ""}


def is_cmake(p: Path) -> bool:
    return p.suffix == ".cmake" or p.name == "CMakeLists.txt"


def int_low_sub(cmake: bool):
    def f(m):
        pre, rest = m.group(1), m.group(2)
        if INT_KEEP_LOWER.match(rest):
            return m.group(0)
        if cmake or pre or rest in INT_CODE_WORDS or rest.split("_")[0] in ("ds4", "mm3", "glm", "ik") and "ablate" in rest:
            return pre + INT_NEW + "_" + rest
        if rest.startswith(("ds4_ablate", "mm3_ablate", "glm_dsa_loader")):
            return pre + INT_NEW + "_" + rest
        return m.group(0)
    return f


def int_up_sub(line: str):
    """STRATA_X -> MAYA_X, but not where the line also names MAYA_X (the older spelling beside the new), and never
    an INT_KEEP_UPPER name"""
    def f(m):
        if "MAYA_" + m.group(1) in line or m.group(0) in INT_KEEP_UPPER:
            return m.group(0)
        return "MAYA_" + m.group(1)
    return f


def qfn_block(text: str):
    """the QFN sub-builds' lines of CMakeLists.txt: engines/qfn's own CMake project keeps its STRATA_ options, so
    its -D arguments and option names there stay"""
    a = text.find("if(" + NEW + "QFN AND")
    if a < 0:
        return None
    a = text.find("\n", a)
    b = text.rfind("add_custom_target(saguaro-qfn")
    b = b if b > a else -1
    return (a, b) if b > 0 else None


def rename_internal(text: str, path: Path) -> str:
    cm = is_cmake(path)
    keep = qfn_block(text) if cm else None
    head, mid, tail = (text[:keep[0]], text[keep[0]:keep[1]], text[keep[1]:]) if keep else (text, "", "")

    def one(t, up=True):
        t = R_INC.sub("include/" + INT_NEW, t)
        t = R_HDR.sub(lambda m: m.group(1) + INT_NEW + "/", t)
        t = R_PYP.sub(lambda m: f"{m.group(1)}include{m.group(1)} / {m.group(2)}{INT_NEW}{m.group(2)}", t)
        t = R_NS.sub(INT_NEW, t)
        t = R_NSD.sub("namespace " + INT_NEW, t)
        t = R_DIR.sub(INT_NEW + "/", t)
        if up:
            t = "\n".join(R_UP.sub(int_up_sub(ln), ln) for ln in t.split("\n"))
        t = R_LOW.sub(int_low_sub(cm), t)
        return t

    return one(head) + one(mid, up=False) + one(tail) if keep else one(text)


# ---- the engine log prefixes (tools/saguaro/rename_log_prefixes.py) ---------------------------------------------

LOG_NEW = "sa" + "guaro"
LOG_OLD = ("st" + "rata", "ma" + "ya")                  # the two old engine names
LOG_NAME = "(?:" + "|".join(LOG_OLD) + ")"               # not strata_x / strata-x as a whole word
_P = r"[a-z0-9][a-z0-9 ._()#-]*"                         # the part after the engine name, up to the colon or the (
LOG_RULES = [
    (re.compile(r'(["\'])(' + LOG_NAME + r')(?![A-Za-z0-9_-])(?=: )'), r"\1" + LOG_NEW),                       # "strata: x"
    (re.compile(r'(["\'])(' + LOG_NAME + r')( ' + _P + r')(?=: )'), r"\1" + LOG_NEW + r"\3"),                  # "strata part: x"
    (re.compile(r'(["\'])(' + LOG_NAME + r')( ' + _P + r')(?= \()'), r"\1" + LOG_NEW + r"\3"),                 # "strata part (x"
    (re.compile(r'(["\'])(' + LOG_NAME + r')-([a-z0-9]+)(?=(?:: | [A-Za-z(]))'), r"\1" + LOG_NEW + r" \3"),    # "maya-ds4: x"
    # ... the same with the line's level in front of the name, which is how the ik2 engine prints its notes
    # ("NOTE maya-ik2: the VRAM left beside the model holds ..." v1.1.86): the quote alone is not in front of it there,
    # so the rule above walks past the line and the gate says nothing about the name the user reads.
    (re.compile(r'(["\'])((?:NOTE|WARN|WARNING|ERROR|FATAL|END|INFO|DBG|TRACE) )(' + LOG_NAME + r')-([a-z0-9]+)'
                r'(?=(?:: | [A-Za-z(]))'), r"\1\2" + LOG_NEW + r" \4"),                                        # "NOTE maya-ik2: x"
    (re.compile(r'(["\'])(ds4)(?=[: ])'), r"\1" + LOG_NEW + r" ds4"),                                   # "ds4: x", "ds4 x"
    # "maya (Intel):" (ca6337556: the SYCL compat layer's own prints): the engine name with the backend in
    #  brackets after it - the same shape as our "saguaro ik2:" lines, naming the engine the card runs
    (re.compile(r'(["\'])(' + LOG_NAME + r')( \(Intel\):)'), r"\1" + LOG_NEW + r" ik2\3"),               # "maya (Intel): x"
    (re.compile(r'(["\'])(' + LOG_NAME + r') (batch GPU stages|decode GPU stages|KV prefetch|DMA|DBG|Q2_0)'),
     r"\1" + LOG_NEW + r" \3"),                                                                           # "strata GPU/DBG ... :"
    (re.compile(r'(["\'])(' + LOG_NAME + r')(?=" \+)'), r"\1" + LOG_NEW),                             # "strata " + label
    (re.compile(r'(["\'])strata-dsv41(?= %s build)'), r"\1" + LOG_NEW + " dsv41"),                     # the --version line
]
# In files passed explicitly (a test simulating an engine's log, a docstring showing its lines), a line inside a
# multi-line string starts with the prefix too: the same rules with a line anchor instead of a quote.
LOG_LINE_RULES = [
    (re.compile(r"^(" + LOG_NAME + r")(?![A-Za-z0-9_-])(?=: )", re.M), LOG_NEW),
    (re.compile(r"^(" + LOG_NAME + r")( [a-z0-9][a-z0-9 ._()#-]*)(?=: )", re.M), LOG_NEW + r"\2"),
    (re.compile(r"^(" + LOG_NAME + r")( [a-z0-9][a-z0-9 ._()#-]*)(?= \()", re.M), LOG_NEW + r"\2"),
    (re.compile(r"^(" + LOG_NAME + r")-([a-z0-9]+)(?=(?:: | [A-Za-z(]))", re.M), LOG_NEW + r" \2"),
    (re.compile(r"^(ds4)(?=[: ])", re.M), LOG_NEW + r" ds4"),
    (re.compile(r"^(" + LOG_NAME + r")( \(Intel\):)", re.M), LOG_NEW + r" ik2\2"),                     # "maya (Intel): x"
    (re.compile(r"^(" + LOG_NAME + r")( (?:batch GPU stages|decode GPU stages|KV prefetch|DMA|DBG|Q2_0))", re.M),
     LOG_NEW + r"\2")]
LOG_CPP_SUFFIXES = {".c", ".h", ".hpp", ".cpp", ".cc", ".cxx", ".cu", ".cuh"}
# the whole-tree scope of the prefix rules: the engines' sources, rename_log_prefixes.py's default paths -
# engines/qfn/src and its vision encoder included (inside that tree the prefix and settings passes are all
# rename_upstream.py runs); tests' own banners are not engine logs and are not swept
LOG_SRC_PATHS = ("src/", "tools/vision/", "include/maya/sycl_compat/", "include/saguaro/sycl_compat/", "engines/qfn/src/", "engines/qfn/tools/vision/")


# ---- the program's and the launcher's names (the M1 hand renames: b2e85aa52, ef27c2650, fe22cd559, a4a45bd71) ------

PROG_NEW = "sa" + "guaro"
BRAND_OLD, BRAND_NEW = "Ma" + "ya", "Sa" + "guaro"

# text files (not json/yaml data: the settings family already owns those keys, and the maya-*.json config file
# names stay): doc / py / js / cpp / cmake / shell
NAMES_FAM = ("doc", "py", "js", "cpp", "cmake", "shell")
# the program and launcher names as written in text: `maya.py`, `./maya.sh` (not `serve-maya.sh`, not `maya.py`
# inside a word), the Windows launcher, the nightly run's files, the saguaro-* temp-dir prefixes (upstream:
# PICTURE_DIR_PREFIXES ("maya-vision-", "maya-ds4-pictures-", ...) and a test's "maya-vision-http-"), and the
# server's own log tag.  The CMake target names (maya, maya-ds4, maya-vision, maya_kernels, maya_mmq) and the
# CONCRETE maya-*.json config file names are NOT matched: a running install points at them and they are still
# found (tools/config_names.py).  C122 (1.2.2): the run configs' family is saguaro-<model>.json now, so the
# GENERIC placeholder `maya-<model>.json` and the start script named after it DO rename with the family - the
# rule's replacement is never a rule's match, and the module that explains both families (config_names.py) and
# the texts that quote the old name on purpose are the EXC_TEXT keeps below.
NAMES_RULES = [
    (re.compile(r"(?<![\w-])maya\.py\b"), PROG_NEW + ".py"),
    (re.compile(r"(?<![\w-])maya\.sh\b"), PROG_NEW + ".sh"),
    (re.compile("START-" + BRAND_OLD.upper() + r"\.bat"), "START-SAGUARO.bat"),
    (re.compile(r"(?<![\w-])maya-nightly\b"), PROG_NEW + "-nightly"),
    (re.compile(r"(?<![\w-])maya-vision-"), PROG_NEW + "-vision-"),
    (re.compile(r"(?<![\w-])maya-ds4-pictures-"), PROG_NEW + "-ds4-pictures-"),
    (re.compile(r"(?<![\w-])maya-hy4-pictures-"), PROG_NEW + "-hy4-pictures-"),
    (re.compile(r"(?<![\w-])maya-mm3-pictures-"), PROG_NEW + "-mm3-pictures-"),
    (re.compile(r"(?<![\w./-])maya-<model>\.json"), PROG_NEW + "-<model>.json"),
    (re.compile(r"(?<![\w-])run-maya-<model>\.(sh|bat)"), "run-" + PROG_NEW + r"-<model>.\1"),
    # an upstream setup test importing the launcher by its bare module name (test_setup_intel.py's `import maya`):
    #  ours is saguaro.py, and the test's `maya.X` reads stay - the alias the tree's own setup tests already use
    (re.compile(r"^import ma" + r"ya$", re.M), "import " + PROG_NEW + " as ma" + "ya"),                 # "import maya"
]
# the server's log tag: main has no `[maya]` in any .py / .js / .md (ef27c2650: the merge's two new lines are
# the case); only in those text families, where a bracketed lowercase word is always OUR print prefix
LOGTAG_RULES = [(re.compile(r"\[ma" + r"ya\]"), "[" + PROG_NEW + "]")]
LOGTAG_FAM = ("py", "js", "doc")
# `--speed-calibration` is the launcher's switch, not the engine's (a4a45bd71): "maya --speed-calibration" in a
# comment is the program as it is run, so it says `saguaro.py --speed-calibration`
CMD_RULES = [(re.compile(r"(?<![\w./-])ma" + r"ya(?= --speed-calibration)"), PROG_NEW + ".py")]


# ---- brand words in user-visible docs (2d4246a26; the shape of the whole-project rebrand 289431642) ----------------

BRAND_FAM = ("doc",)
BRAND_RULES = [
    (re.compile(r"\b(restart|start|stop|launch|install|update|upgrade) " + BRAND_OLD + r"\b(?![-\w])(?! v?\d)"),
     r"\1 " + BRAND_NEW),
    (re.compile(r"\b" + BRAND_OLD + r"\b(?= (checks|will|needs|says|supports|writes|refuses|stores|keeps)\b)"),
     BRAND_NEW),
]


# ---- the paths the tool's rules assume (rename_upstream.py --paths prints these for `git mv`) ----------------------

INTERNAL_PATHS = [("include/" + INT_OLD, "include/" + INT_NEW)]
NAME_PATHS = [
    ("maya.py", PROG_NEW + ".py"),
    ("maya.sh", PROG_NEW + ".sh"),
    ("START-" + BRAND_OLD.upper() + ".bat", "START-SAGUARO.bat"),
    ("AMD_" + BRAND_OLD.upper() + ".md", "AMD_SAGUARO.md"),
]
# docs named MAYA_* go by their SAGUARO_* name - under docs/ only: a MAYA_* file anywhere else is a build flag's
# note or a vendored name, not one of our docs
NAME_PATH_PREFIXES = [("docs/", BRAND_OLD.upper() + "_", "SAGUARO_")]


# ---- exceptions: names and files that stay (docs/UPSTREAM.md section 2's "explicit exceptions list") ---------------

# record texts quoting upstream's commands and targets verbatim (credit and history): never rewritten
EXC_PATHS = ("docs/MI50_VALIDATION.md", "docs/DGX_SPARK.md", "docs/triage/")
# stale old-name mentions the rename pass must not rewrite by itself, kept and REPORTED by --check:
#   engines/qfn's own names: the -D options of its CMake project (it keeps STRATA_), their docs and tests
#   tools/test_maya_hip.py    a comment naming the launcher as ./maya.sh (main restarts through ./saguaro.sh)
#   src/hy4/hy4_main.cpp      two comments saying "maya --speed-calibration" (a4a45bd71 fixed glm_fast_path.cu only)
#   saguaro.py                "start Maya again" in three user strings (two tests assert the wording)
EXC_TEXT = [
    ("saguaro.py", re.compile(UP + r"_[A-Z0-9_]+")),
    ("tools/qfn_fit.py", re.compile(UP + r"_[A-Z0-9_]+")),
    ("tools/test_setup_qfn.py", re.compile(UP + r"_[A-Z0-9_]+")),
    # --compare carries the -D options of engines/qfn's own CMake project to a ref from before its S11 rename
    # (cmake/saguaro_old_names.cmake, 1.2.5): these two are those options' docs and tests, kept as the 12-01
    # merge check asked - the exception list, not a reword, the way test_setup_qfn.py above already does it
    ("tools/maya_bench.py", re.compile(UP + r"_[A-Z0-9_]+")),
    ("tools/test_maya_bench_compare.py", re.compile(UP + r"_[A-Z0-9_]+")),
    ("docs/SETTINGS.md", re.compile(UP + r"_MMQ_TAB")),
    ("tools/test_maya_hip.py", re.compile(r"\./maya\.sh\b")),
    ("src/hy4/hy4_model.cu", re.compile(r"(?<![\w-])maya\.py")),
    ("src/hy4/hy4_main.cpp", re.compile(r"(?<![\w./-])ma" + r"ya(?= --speed-calibration)")),
    ("saguaro.py", re.compile(r"start " + BRAND_OLD + r" again")),
    # C122: the family rule renames the generic `maya-<model>.json` placeholder; these texts say the older name
    # on purpose (they are the ones that explain both families are found): kept, and reported by --check
    ("tools/config_names.py", re.compile(r"maya-<model>\.json")),
    ("serve/models.py", re.compile(r"maya-<model>\.json")),
    ("saguaro.py", re.compile(r"maya-<model>\.json")),
    # P1369: a test docstring quoting the QFN engine's real header path - engines/qfn keeps include/strata,
    # so the text is correct as it stands and the internal family must not rewrite it: kept, reported by --check
    ("serve/test_read_rate_true.py", re.compile(r"engines/qfn/include/strata/")),
    # PF1: the shared equal-chunk rule's test checks it against QFN's own (engines/qfn/include/strata/program/
    # prefill_plan.hpp, on the test's include path): the strata header and namespace are QFN's real ones
    ("tests/prompt_chunks_test.cpp", re.compile(r"strata/program/prefill_plan\.hpp|strata::program::prefill_plan")),
    # M126 / PR1243: the W4A8 switch's test asserts the upstream MAYA_DS4_* spellings are GONE and pins the
    # build macros that stay MAYA_* (its own allow list) - every MAYA_ name in the file is quoted on purpose,
    # the way test_setup_qfn.py above does it.  Left unexcused, its string literals read as env uses to the
    # decision pass, the names became known settings and the rename pass rewrote the MAYA_HAS_WMMA /
    # MAYA_DS4_IQ_ONLY build-macro comments in ds4_iq.cu, ds4_pdl.cuh, hy4/ds4/ds4_iq.cu and glm_batch.cu -
    # comments naming defines that are and stay MAYA_.  Kept, reported by --check
    ("tools/test_ds4_w4a8_switch.py", re.compile(BRAND_OLD.upper() + r"_[A-Z0-9_]+")),
    # L5: the Pascal guard check names the build macros a guard may test (MAYA_DS4_IQ_ONLY, MAYA_LING_SWIGLU ...)
    # as string literals - the same trap as above (the names read as settings and the rename pass rewrote the
    # macro comments in ds4_iq.cu, ds4_pdl.cuh, ling's sources).  Kept, reported by --check
    ("tools/check_pre75.py", re.compile(BRAND_OLD.upper() + r"_[A-Z0-9_]+")),
    ("tools/test_check_pre75.py", re.compile(BRAND_OLD.upper() + r"_[A-Z0-9_]+")),
    # INT-136: the integration's own texts name the strata side on purpose, and a strata->maya pass would
    # make them false.  legacy-names.md and the arch14 designs ARE the strata/maya duality inventory - a
    # rewrite pairs "maya:: / maya::" namespaces and "include/maya + include/maya" trees, collapses OQ-6's
    # three-way "(saguaro::? maya::? strata::?)" question and renames the engines/qfn targets (strata_kernels,
    # strata_prefill, strata_mmq, _strata_pre75, STRATA_KQ_ABI_VERSION, -DSTRATA_VERSION) onto the root
    # tree's different maya_* names; the two ROADMAPs quote upstream PolyStrata's own switch and vendored
    # names (their point is those names arrive renamed only when taken); INT-136-LIST.md quotes the branch
    # commit messages verbatim; SETTINGS.md's MTP_HEAD2 row and RELEASE-CHECKS.md's check_non_linux row name
    # the upstream magic and the real strata:: symbol filter; check_non_linux.py and check_pre75.py's test
    # gate the QFN sources and spell their real defines and macros (6strata, STRATA_DP4A, dp4a.hpp's path);
    # test_setup_find_models.py's docstring says the older maya-<model>.json name on purpose (the C122
    # pattern above).  The exception list, not a reword - the way every entry above does it.  Kept,
    # reported by --check
    ("docs/RELEASE-CHECKS.md", re.compile(r"strata::")),
    ("docs/SETTINGS.md", re.compile(r"STRATA_QWEN4_DRAFT_HEAD2")),
    ("docs/design/arch14/D-cpu-dispatch.md", re.compile(r"(?i)strata")),
    ("docs/design/arch14/D-platform.md", re.compile(r"(?i)strata")),
    ("docs/design/arch14/SUMMARY.md", re.compile(r"(?i)strata")),
    ("docs/design/arch14/arch14-kernel-libs.md", re.compile(r"(?i)strata")),
    ("docs/design/arch14/arch14-platform-dup.md", re.compile(r"(?i)strata")),
    ("docs/design/arch14/cpu-simd.md", re.compile(r"(?i)strata")),
    # legacy-names.md lists BOTH old families as its subject - the top-level options line spells the real
    # current MAYA_* CMake options (MAYA_BUILD_TESTS and friends are what a configure passes today).  The
    # pattern covers each old-name token whole, not just its prefix: the settings decision pass keeps an
    # occurrence only when one span covers it entire (rename_env.in_spans)
    ("docs/design/arch14/legacy-names.md", re.compile(r"(?i)(?:strata|maya)[A-Za-z0-9_]*")),
    ("docs/design/arch14/ondisk-formats.md", re.compile(r"(?i)strata")),
    ("docs/design/arch14/ondisk-formats.md", re.compile(r"maya-<model>\.json")),
    ("tools/check_non_linux.py", re.compile(r"(?i)strata")),
    ("tools/check_pre75.py", re.compile(r"STRATA_DP4A|include/strata/")),
    ("tools/test_check_pre75.py", re.compile(r"STRATA_DP4A|strata/kernels/")),
    ("tools/test_setup_find_models.py", re.compile(r"maya-<model>\.json")),
    # INT-136C: the merges' own texts name QFN's strata side from outside its tree, in the short forms the
    # family's engines/qfn/ protections do not cover (a bare strata/... path, a strata:: symbol, the
    # "include" / "strata" path pieces): the two DESIGN docs and the arch14 D-handshake describe the Qwen4/
    # dflash2 port and its STRATA_/MAYA_ magic duality - the arch14 siblings above are kept whole for the
    # same reason - and the D-handshake rewrite would collapse B.4's two-magics contrast; the two headers'
    # comments and host_mem.py name the QFN tree's real strata::core / strata/kernels counterparts they were
    # ported beside; the PCIe card test and its mirror name QFN's real header path - engines/qfn keeps
    # include/strata, so every one of these texts is correct as it stands and a strata->maya pass would make
    # them false (the card test's HEADER would stop resolving).  The exception list, not a reword - the way
    # every entry above does it.  Kept, reported by --check
    ("docs/design/DESIGN-qwen4-dflash2.md", re.compile(r"(?i)strata")),
    ("docs/design/DESIGN-qwen4-dflash2-metal.md", re.compile(r"(?i)strata")),
    ("docs/design/arch14/D-handshake.md", re.compile(r"(?i)strata")),
    ("include/maya/kernels/q8_1_finite.hpp", re.compile(r"strata/kernels/q8_1_finite\.hpp")),
    ("include/maya/platform/host_ram.hpp", re.compile(r"strata::core::host_available_memory")),
    ("tools/card_tests/pcie_fast_link_ab.py", re.compile(r"strata/core/pcie_fast_link\.hpp")),
    ("tools/card_tests/test_pcie_fast_link_ab.py", re.compile(r"strata")),
    ("tools/host_mem.py", re.compile(r"strata::core::host_available_memory")),
    # port-route-win step 2 (d69389cfad): the QFN loader's dual-read test quotes both old tuning magics on
    # purpose - its subject IS the two spellings (the tools/hip tables and the tuner carry the Maya-era
    # MAYA_HIPBLASLT_TUNING_V1, the engine's own STRATA_HIPBLASLT_TUNING_V1, an unknown magic is refused) -
    # and its fixture's quoted strings read as env uses to the settings decision pass (a quoted string in an
    # initializer list is a "key" to string_is_name): STRATA_HIPBLASLT_TUNING_V2 became a renameable
    # setting and failed rename_env --check, with its pin (test_env_check_does_not_see_the_test_module_fixture)
    # red for the same reason.  Not a setting: no code reads it from the environment (the reader is
    # engines/qfn/src/prefill/hipblaslt_tuning.hpp's file magic gate).  The exception list, not a reword -
    # the way every entry above does it.  Kept, reported by --check
    ("engines/qfn/tests/prefill/tuning_header_arch_family_test.cpp",
     re.compile(r"(?:MA" + r"YA|ST" + r"RATA)_HIPBLASLT_TUNING_V[0-9]+")),
    # int-140b2 (MERGE-STATUS's MANAGER NOTE 2 item 3 / NOTE 3 item 2; the reviewer's B1.3): the tree's texts
    # name the QFN engine's real strata side - engines/qfn keeps include/strata, its strata:: namespaces and
    # its STRATA_ options, and the internal family stops before that tree - so each name below must stay: a
    # strata->maya pass would make the text false (the test would stop matching generate.cpp's real lines, the
    # fixture's includes would stop resolving, the quote would misname the engine's macro).  The exception
    # list, not a reword - the way every entry above does it.  Kept, reported by --check.  One-line reason per
    # entry, per NOTE 3.  (tools/test_no_include_source.py is NOT listed: its fixture's include/strata
    # directory names nothing real - that lint scans include/ by root, name-blind - so the family's own rename
    # of the fixture is the fix, applied with the tool itself; no engine code is renamed: engines/qfn stays skipped.)
    # the CI comment names the route every engine raw allocation goes through - the real strata::mem_route
    (".github/workflows/tests.yml", re.compile(r"strata::mem_route")),
    # quotes the upstream Strata PR's own option name and says it is NOT in this tree: a rename would misquote the PR
    ("bench/card-138/ports.py", re.compile(r"STRATA_Q8_V70")),
    # the gating audit quotes the engine's real macros (STRATA_DP4A / STRATA_PA_SM80 / STRATA_SEL_SM80), strata::cc_major_of and its include/strata paths
    ("docs/ARCH-NV-GATING.md", re.compile(r"STRATA_[A-Z0-9_]+|strata::|include/strata/")),
    # quotes the engine's real strata::geo::kQwen4 (engines/qfn/include/strata/core/compiled_geo.hpp)
    ("docs/MMVQ_IL_TABLE.md", re.compile(r"strata::geo|strata::")),
    # the row quotes the engine's real STRATA_ROUTE_WIN option (Strata #3476's, ported as SAGUARO_ROUTE_WIN; engines/qfn keeps its STRATA_ options)
    ("docs/SETTINGS.md", re.compile(r"STRATA_ROUTE_WIN")),
    # quotes the engine's real #if STRATA_F16_DEVICE (engines/qfn/src/prefill/moe_f16_kq.cu:65)
    ("docs/SM61-FP16-AUDIT.md", re.compile(r"STRATA_F16_DEVICE")),
    # the header is the engine's strata_hip.h compat layer verbatim, force-included by engines/qfn's HIP build, and the engine's tree keeps STRATA_ names (mtp_head2.cu names "hip_compat's STRATA_SHFL_W")
    ("include/maya/hip_compat/intrinsics.hpp", re.compile(r"STRATA_SHFL_W\w*")),
    # the comment names the engine's real include/strata/spec/suffix_drafter.hpp
    ("include/maya/spec/suffix_drafter.hpp", re.compile(r"include/strata/")),
    # the comments name the engine's real include/strata/core/mem_route.hpp - the route the Ledger records through
    ("runtime/mem/include/saguaro/mem/ledger.hpp", re.compile(r"include/strata/")),
    # the Metal path forwards to the engine's real strata::gpu (engines/qfn/metal/include/metal_compat/cuda_runtime.h)
    ("runtime/mem/src/backend_cuda.cpp", re.compile(r"strata::gpu")),
    # pins generate.cpp's real strata::platform::protocol_printf("BADM ...) lines, and its compiled stand-in declares the engine's real namespace
    ("serve/test_batch_admit_fallback.py", re.compile(r"strata::|namespace strata")),
    # pins generate.cpp's real strata:: lines and the engine's real include/strata/core/kv_ctx_guarantee.hpp
    ("serve/test_paul_kv_180k.py", re.compile(r"strata(?:::|/)|strata::|strata/|\"strata\"")),
    # pins generate.cpp's real strata::core / strata::program / strata::platform lines
    ("serve/test_paul_kv_180k_2.py", re.compile(r"strata(?:::|/)|strata::|\"strata\"")),
    # both pin generate.cpp's real strata:: lines, and their compiled stand-ins declare the engine's real namespaces
    ("serve/test_slot_cvec.py", re.compile(r"strata::|namespace strata")),
    ("tools/test_pr19_vram_gate.py", re.compile(r"strata::|namespace strata")),
    # pins generate.cpp's real strata::core::qsa_slot_rest line
    ("serve/test_paul_kv_giveway.py", re.compile(r"strata(?:::|/)|strata::|\"strata\"")),
    # pins generate.cpp and the engine's real include/strata/program/vram_park_pick.hpp
    ("serve/test_paul_kv_rc3.py", re.compile(r"strata(?:::|/)|strata::|strata/|\"strata\"")),
    # pins generate.cpp's real strata::platform::protocol_printf lines and the engine's real strata/platform/protocol_out.hpp include
    ("serve/test_qfn_read_beats.py", re.compile(r"strata(?:::|/)")),
    # pins generate.cpp's real YIELDED protocol_printf line and the engine's real protocol_out.hpp include
    ("serve/test_qwen4_yield.py", re.compile(r"strata(?:::|/)")),
    # pins generate.cpp's real protocol_printf lines and the engine's real protocol_out.hpp include
    ("serve/test_read_heartbeat.py", re.compile(r"strata(?:::|/)")),
    # pins generate.cpp's real PP / RDONE protocol_printf lines and the engine's real protocol_out.hpp include
    ("serve/test_read_rate.py", re.compile(r"strata(?:::|/)")),
    # names the engine's real gfx_arch.hpp (the file's own next comment gives the full engines/qfn/include/strata path)
    ("src/ds4/ds4_arch_defaults.cpp", re.compile(r"strata/kernels/gfx_arch\.hpp|strata/kernels/")),
    # names the engine's real Metal runtime the compat shim forwards to (engines/qfn/metal/include/metal_compat/cuda_runtime.h)
    ("src/gpu/fake/gpu_fake.hpp", re.compile(r"strata::gpu")),
    # the violation message names the engine's real route namespace; the lint's exempt paths are the engine's real include/strata files
    ("tools/lint/raw_alloc.py", re.compile(r"strata::mem_route")),
    # the test builds against the engine's real header (-I engines/qfn/include, via tools/test_mem_route_mini.py) and namespace; no maya/core/mem_route.hpp exists
    ("tools/mem_route_mini/route_mini_test.cpp", re.compile(r"strata::mem_route|strata/core/mem_route\.hpp")),
    # cites the engine's real strata::geo::select / geometry constants (compiled_geo.hpp, kernels/ngram.hpp)
    ("tools/qwen4/engram_check.py", re.compile(r"strata::geo|strata::")),
    # the fixture's engine sources include the engine tree's real strata/ prefix; the check resolves them under engines/qfn/include and EXPECTED_VIOLATIONS pins the resolved path
    ("tools/test_layering.py", re.compile(r"strata/core/qc\.hpp")),
    # the docstring's fact (every engine allocation goes through strata::mem_route) and the fixture's routed_* spellings under the real namespace
    ("tools/test_raw_alloc_lint.py", re.compile(r"strata::mem_route")),
    # (the int-14 line's rel-1311-checks entries whose path int-140b2 also lists are folded into its entry above as
    #  one alternation; the others follow)
    # int-p6a: p6-calibrate-driver's test patches the profile module's STRATA_FLAGS constant - the map of
    # the old strata tools' tuning flags (--pcie-frac and friends) the calibration's rows are keyed on -
    # and its quoted attribute name reads as a dict key to the settings decision pass (string_is_name):
    # the name became a renameable setting, failed rename_env --check, and its pin
    # (test_env_check_does_not_see_the_test_module_fixture) went red for the same reason.  Not a setting:
    # no code reads it from the environment, and the bare identifier stays a word everywhere (the
    # constant's own definition in calibrate_driver/profile.py included - a rename of the constant is the
    # rename layer's call, not this pass's).  The exception list, not a reword - the way every entry above
    # does it.  Kept, reported by --check
    ("tools/test_calibrate_driver.py", re.compile(r"ST" + r"RATA_FLAGS")),
    # rel-1311-checks: the tools suite's rename gate (test_rename_upstream's RealTree) was red on these before
    # 1.3.11 too - 13 of the 17 already fail at the v1.3.10 tag; the four others (test_qfn_vram_finish's
    # docstring line, test_dense_f32_thresholds, test_grow_or_wait, test_spec_pipe_rollback) came in with the
    # rc merges (ad8b6a8513, 81818c2481, 0315897e5d).  Every flagged text names the QFN engine's real strata
    # side - its STRATA_ macros (STRATA_DP4A, STRATA_F16_DEVICE, the tuning magics), its include/strata/ paths
    # and strata:: symbols (engines/qfn keeps them: INTERNAL_SKIP_PATHS) - or quotes an upstream / PR name in
    # a record (the PR's STRATA_Q8_V70, Strata #3476's STRATA_ROUTE_WIN).  A rewrite would make the texts
    # false and break the tests that pin the engine's real sources (serve's paul-kv family and the three
    # tools/ pinners read engines/qfn/include/strata/ directly).  The exception list, not a reword - the way
    # every entry above does it.  Kept, reported by --check
    ("serve/test_qfn_vram_finish.py", re.compile(r"strata/")),
    ("tools/test_dense_f32_thresholds.py", re.compile(r"strata::|\"strata\"")),
    ("tools/test_grow_or_wait.py", re.compile(r"strata::|strata/|\"strata\"")),
    ("tools/test_spec_pipe_rollback.py", re.compile(r"strata::|\"strata\"")),
    # rel-1311-checks: the legacy-env migration test's fixture quotes MAYA_GLM_SPLIT on purpose (migrate_env_names
    # renames DS4_* only; the key shows an old-prefix key that is NOT renamed).  The readers: the engine reads
    # SAGUARO_GLM_SPLIT (src/core/glm_model.cu's getenv; serve/env_switches.py lists it), nothing reads the old
    # name - the other in-tree mentions are historical bench records (skipped paths) - so the settings layer's
    # rename would collide with the live SAGUARO_GLM_SPLIT for no reason.  The fixture keeps the old name, masked
    ("serve/test_legacy_env_warn.py", re.compile(r"MAYA_GLM_SPLIT")),
    # rc2-test-leftovers: the Q1 tree's texts name the QFN engine's real strata side from outside its tree - the
    # short forms the family's engines/qfn/ protections do not cover (a bare strata/... path, a strata:: symbol,
    # the "include" / "strata" path pieces, the engine's strata_* CMake targets and its STRATA_ macros, the cancel
    # attribute the QFN driver reads) - or quote the 12-22 untracked include/strata shadow verbatim.  engines/qfn
    # keeps include/strata, its strata:: namespaces and its strata_* targets (until rename_folders.py moves the
    # folder to saguaro_qfn), so every name below must stay: a strata->maya pass would make the texts false - the
    # include would stop resolving, the pin would stop matching the engine's real lines, the incident record would
    # name a folder that never was.  Each pattern holds before AND after rename_folders.py runs: its path rewrites
    # leave the strata:: and word forms (what keeps masking them), and the path forms then match nothing (the entry
    # rests, reporting nothing).  The exception list, not a reword - the way every entry above does it.  Kept,
    # reported by --check.  One-line reason per entry, per NOTE 3
    # the runtime layer wraps the engine's real API: the comments and tests below name its real headers,
    # namespaces and targets from outside engines/qfn (the root CMakeLists' two comments and the QFN build's
    # strata_warnings target the same)
    ("CMakeLists.txt", re.compile(r"strata/artifact/gguf_reader\.hpp|strata/core/host_residency\.hpp|strata/core/metal_state\.hpp|strata_warnings")),
    # int-141d (the merge seam): the QFN model family (models/qfn/, q1-p4-qfn-model-1's seat) reads the
    # engine's own geometry through its real strata/ headers and strata:: symbols, and the root CMakeLists'
    # metal_state comment - the entry above now keeps it - names the engine's real strata/core/metal_state.hpp:
    # the same class as the entries above, a strata->maya pass would make each text false (the include stops
    # resolving, the pin stops matching the engine's real lines).  Kept, reported by --check.  One-line reason
    # per entry, per NOTE 3
    ("models/qfn/qfn_spec.hpp", re.compile(r"strata::|strata/")),               # the family's geometry reader is the engine's real strata/artifact + strata/core headers and symbols
    ("models/qfn/tests/qfn_spec_test.cpp", re.compile(r"strata::|strata/")),   # the pin test includes the engine's real strata/core/geometry.hpp and pins its strata::core figures
    ("runtime/artifact/include/saguaro/artifact/gguf_source.hpp", re.compile(r"strata::")),        # the engine's real strata::GgufModel / GgufFile / gguf_split_paths
    ("runtime/artifact/include/saguaro/artifact/qfn_source.hpp", re.compile(r"strata::")),         # the engine's real reader strata::core::WeightTable
    ("runtime/artifact/include/saguaro/artifact/source.hpp", re.compile(r"strata::")),             # strata::gguf_split_paths' contract
    ("runtime/artifact/src/gguf_source.cpp", re.compile(r"strata::|strata/")),                     # includes the engine's real strata/artifact/gguf_reader.hpp
    ("runtime/artifact/tests/qfn_source_test.cpp", re.compile(r"strata::|strata/")),               # loads a pack with the engine's real strata::core::WeightTable
    ("runtime/conv/include/saguaro/conv/store.hpp", re.compile(r"strata/core/kv_host_growth\.hpp")),   # the engine's real include/strata/core/kv_host_growth.hpp
    ("runtime/exec/include/saguaro/exec/choose.hpp", re.compile(r"strata/core/pcie_fast_link\.hpp")),   # the engine's real pcie_fast_link.hpp's figure
    ("runtime/exec/include/saguaro/exec/facts.hpp", re.compile(r"strata/core/pcie_fast_link\.hpp")),    # the same figure, the facts' own comment
    ("runtime/mem/include/saguaro/mem/binding_selftest_core.hpp", re.compile(r"strata::|strata/")),     # the engine's real strata/core/vmm.hpp and its strata::core::Vmm*
    ("runtime/mem/include/saguaro/mem/pressure.hpp", re.compile(r"strata/core/host_pressure\.hpp")),     # the engine's real storm-line header
    ("app/model_host/main.cpp", re.compile(r"strata::kernels")),          # the picks on the card: the engine's own sampler kernels
    ("runtime/sample/tests/device_picker_test.cpp", re.compile(r"strata::kernels")),   # the same kernels against the host's picks
    ("models/glimmer/kernels/dflash2_metal.cpp", re.compile(r"strata::gpu")),          # the engine's own Metal runtime
    ("models/glimmer/tests/glm_attn_metal_test.cpp", re.compile(r"strata::gpu")),
    ("models/glimmer/tests/glm_dflash2_metal_test.cpp", re.compile(r"strata::gpu")),
    ("models/glimmer/tests/glm_head_metal_test.cpp", re.compile(r"strata::gpu")),
    ("models/glimmer/tests/glm_read_metal_test.cpp", re.compile(r"strata::gpu")),
    ("src/kernels/metal/glimmer_linear_metal_test.cpp", re.compile(r"strata::gpu")),
    ("src/kernels/metal/launch.hpp", re.compile(r"strata::gpu")),
    ("runtime/mem/platform/mac/mac_memory.hpp", re.compile(r"strata/platform/mac_memory\.hpp")),         # records the engine's real (now gone) mac_memory.hpp
    ("runtime/mem/src/binding_selftest.cpp", re.compile(r"strata::|strata/|strata_engine")),             # the engine links it into its real strata_engine target
    ("runtime/platform/include/saguaro/platform/lock.hpp", re.compile(r"strata::")),               # the engine's real strata::mem_route route
    ("runtime/platform/src/lock.cpp", re.compile(r"strata::")),                                    # the same route, the source's comment
    ("runtime/sample/include/saguaro/sample/accept.hpp", re.compile(r"strata::")),                 # transcribed from the engine's real strata::core::spec_prob.hpp
    ("runtime/sample/include/saguaro/sample/chain.hpp", re.compile(r"strata::")),                  # QFN's strata::kernels::penalty_rows, moved here unchanged
    ("runtime/sample/include/saguaro/sample/rng.hpp", re.compile(r"strata::")),                    # the engine's real spec_prob counter spaces
    ("runtime/sample/include/saguaro/sample/sampler.hpp", re.compile(r"strata::")),                # QFN: strata::kernels::sample_tokens
    ("runtime/sample/include/saguaro/sample/types.hpp", re.compile(r"strata::|strata/")),           # the engine's real strata::kernels::SamplerParams / strata/kernels/sampler.hpp
    ("runtime/sample/tests/record_logits_gen.cpp", re.compile(r"strata::|strata/")),               # includes the engine's real strata/kernels/sampler.hpp
    ("runtime/sample/tests/sample_accept_test.cpp", re.compile(r"strata::|strata/")),               # the twin check against the engine's real strata::core::spec_prob
    ("runtime/tests/p3_scenarios_test.cpp", re.compile(r"strata::|strata/")),                      # includes the engine's real memory_modes.hpp / vlen_loan.hpp
    ("runtime/wire/wire_gen.hpp", re.compile(r"strata/core/logit_bias\.hpp")),                     # the generated wire doc names the engine's real logit_bias.hpp
    ("serve/wire/wire_gen.py", re.compile(r"strata/core/logit_bias\.hpp")),                        # the generated wire module's copy of the same sentence
    ("docs/WIRE.md", re.compile(r"strata/core/logit_bias\.hpp")),                                  # the wire doc's copy of the same sentence
    ("docs/dev/P4-SPLIT-MAP.md", re.compile(r"strata::")),                                         # the split map's rows are the engine's real strata::core / strata::metal_engine symbols
    ("include/maya/kernels/glimmer_splitk.hpp", re.compile(r"strata::")),                          # the comment names the engine's real strata::kernels::splitk (the mirror line holds it at include/saguaro/)
    ("serve/logit_bias.py", re.compile(r"strata/core/logit_bias\.hpp")),                           # names the engine's real parse_slot_logit_bias header
    ("serve/server.py", re.compile(r"include/strata|_strata_queue_deadline")),                     # the engine's real priority_reads.hpp; the cancel attribute the QFN driver (serve/qfn_engine.py) reads
    ("serve/host_copies.py", re.compile(r"_strata_queue_deadline")),                               # the same attribute, read as in the server's line
    ("serve/test_line_pause.py", re.compile(r"_strata_queue_deadline")),                           # the pause test's fixture sets the same contract attribute
    ("serve/test_batch_logit_bias.py", re.compile(r"strata::|strata/")),                           # pins the engine's real slot_bias_stage line and its header
    ("serve/test_batch_slot_penalties.py", re.compile(r"strata::")),                               # pins the engine's real penalty_rows / host_sampler / routed_cudaFree lines
    ("serve/test_lone_in_main.py", re.compile(r"strata::|strata/|namespace strata")),              # the fixture declares the engine's real namespace seats and includes its real header
    ("serve/test_qwen4_yield.py", re.compile(r"namespace strata")),                                # the fixture's namespace strata { namespace serve { mirrors the engine's real seat (the entry above covers its strata::/strata/ pins)
    ("serve/test_slot_cvec.py", re.compile(r"strata::")),                                          # the fixture lives in the engine's real strata::kernels namespace
    ("serve/test_server.py", re.compile(r"strata/core/host_grow_room\.hpp")),                      # includes the engine's real host_grow_room.hpp
    ("src/ik2/metal/CMakeLists.txt", re.compile(r"strata/artifact/gguf_reader\.hpp")),             # the comment names the engine's real GGUF reader header
    ("tests/gpu_fake_unified_test.cpp", re.compile(r"strata::|strata/")),                          # includes the engine's real load_plan.hpp and asserts its real strata::core::load_verdict
    ("tests/metal_gguf_lite_parity_test.cpp", re.compile(r"strata::")),                            # uses the engine's real strata::metal_engine::ModelFile / ModelTensor
    ("tests/mu7_host_residency_test.cpp", re.compile(r"strata::|strata/")),                        # runs the engine's real strata/core/host_residency.hpp code
    ("tools/tuning/arch_rows_equiv_driver.cpp", re.compile(r"strata::|strata/")),                  # includes the engine's real nv_defaults.hpp / arch_defaults.hpp
    # the calibrate driver's "strata" family is a live name (tools/calibrate_driver/__init__.py's FAMILIES and
    # its strata.py module): the profile's constant maps the old strata tools' flags and _strata_gain computes
    # the family's gain; the tests pin both names (int-p6a left the constant's own rename to this layer - it stays)
    ("tools/calibrate_driver/profile.py", re.compile(r"STRATA_FLAGS|_strata_gain")),
    ("tools/test_settings_readers.py", re.compile(r'"include" / "strata"|_strata_gain')),          # reads the engine's real settings_file.hpp; pins the profile module's real _strata_gain
    # the engine's real CMake targets and macros, matched or quoted where the tools and their tests read them
    ("tools/gen_region_map.py", re.compile(r"strata::")),                                          # the engine's real strata::metal_engine / strata::turbo
    ("tools/hip_syntax_check.py", re.compile(r"_strata_gpu_runtime_target|strata_mmq")),           # the engine's real runtime target and MMQ library (engines/qfn/CMakeLists.txt)
    ("tools/test_hip_syntax_check.py", re.compile(r"STRATA_VERSION|_strata_gpu_runtime_target|strata_mmq")),   # the fixture command quotes the engine's real -DSTRATA_VERSION (CMakeLists.txt:98) and runtime target
    ("tools/test_planner_metal_lines.py", re.compile(r"strata::")),                                # pins the engine's real load_verdict / metal_ctx_check lines
    ("tools/resolved_settings.py", re.compile(r"strata::|strata/")),                               # the fixture includes the engine's real nv_defaults.hpp / arch_defaults.hpp
    # the Strata pack format's names stay (this tool's and rename_folders.py's docstrings): the magic constant
    # names the old format's real b"STRATA\x00\x01" magic so info/verify can name a mix-up
    ("tools/strata/sgpk_pack.py", re.compile(r"STRATA_" + r"MAGIC")),               # (the name split, the file's own trick: the scanner finds no complete old name here)
    # the tests that read engines/qfn/include/strata directly (the path pieces and the pins below), and the
    # 12-22 incident's own record: the fixture recreates the real untracked include/strata shadow scenario
    ("tools/test_check_non_linux.py", re.compile(r'strata::|strata/|"include" / "strata"')),       # the embedded fixture names the engine's real strata::kernels (int-1312a flagged it; the link check resolves its includes under engines/qfn/include)
    ("tools/test_delete_engine_refusals.py", re.compile(r"strata::|namespace strata")),            # pins generate.cpp's real protocol_printf lines and the engine's real namespace
    ("tools/test_hang_2111_bounded_steps.py", re.compile(r'"include" / "strata"')),                # reads the engine's real kv_host_growth.hpp through the path pieces
    ("tools/test_hang_2111_give_wait.py", re.compile(r'"include" / "strata"|strata::|strata/')),   # reads the engine's real host_give_wait.hpp; pins its include line and strata::program symbols
    ("tools/test_hang_2111_grow_beats.py", re.compile(r'"include" / "strata"|strata::')),          # reads the engine's real batch_stall.hpp / progress.hpp; pins the strata::core::progress_beat lines
    ("tools/test_kernel_registry.py", re.compile(r'"include" / "strata"')),                        # reads the engine's real gfx_arch.hpp through the path pieces
    ("tools/test_update_cli.py", re.compile(r'include/strata|"include" / "strata"')),              # the incident's fixture and docstring name the real untracked include/strata (rename_folders skips test_update_*)
    ("saguaro.py", re.compile(r"include/strata")),                                                 # the 12-22 incident record names the real untracked include/strata folder
    # int-141h (the merges' own files, the rc2-test-leftovers class above): the QFN engine's and the Metal
    # engine's real strata:: names from outside engines/qfn, where the family's protections do not reach -
    # the store test's geometry read, the chain-load test's metal_engine pins (merge 1's new file) and the
    # stdout lint's own fixture lines.  A strata->maya pass would make each text false.  The exception list,
    # not a reword - kept, reported by --check
    ("models/qfn/tests/qfn_store_test.cpp", re.compile(r"strata::")),                              # the store test loads the QFN engine's real strata::core::qwen4_35b_a3b geometry
    ("tests/chain_load_test.cpp", re.compile(r"strata::")),                                        # pins the Metal engine's real strata::metal_engine chain symbols (ChainHcSrc / ModelFile / ModelTensor, chain_span / chain_moe_rebase / chain_chunk_of)
    ("tools/test_stdout_lint.py", re.compile(r"strata::")),                                        # the lint's fixture quotes the engine's real strata::platform::protocol_printf / protocol_write lines
    # ranks-docs-names-141 step 3 (PLAN-ranks-docs-names-141): models/qfn - OUR tree's QFN family seat - compiles
    # against the engine's real headers (models/qfn/CMakeLists.txt's -I engines/qfn/include; the engine keeps
    # namespace strata::, INTERNAL_SKIP_PATHS below), so every strata:: below IS the engine's real declaration
    # (strata::core::ModelGeometry / geometry_from_gguf / qwen4_35b_a3b, strata::GgufFile, strata::model_family,
    # strata::ModelFamily) and no maya::core:: twin exists: a strata->maya pass would name namespaces that are
    # not declared anywhere and break the build.  The exception list, not a reword - the way every entry above
    # does it.  Kept, reported by --check.  One-line reason per entry
    ("models/qfn/qfn_spec.hpp", re.compile(r"strata::")),                # the engine's real strata::core::ModelGeometry / strata::GgufFile / strata::model_family (family_layout.hpp, geometry.hpp, gguf_reader.hpp, model_family.hpp)
    ("models/qfn/tests/qfn_spec_test.cpp", re.compile(r"strata::")),     # checks the engine's real strata::core::qwen4_35b_a3b / ModelGeometry shapes against the declaration
    ("models/nemochonk/moe/moe_cpu_lane.cpp", re.compile(r"strata::|strata_kernels_cpu")),   # QFN's own CPU rows, called by their real names
    ("models/nemochonk/CMakeLists.txt", re.compile(r"strata_kernels_cpu")),   # (the QFN library those rows come from)
    ("CMakeLists.txt", re.compile(r"so strata_core's")),   # (QFN's library, in the relief fence test's comment)
    ("models/qfn/qfn_engine.cpp", re.compile(r"strata::|STRATA_(?:VERSION|APR|ROUTE_WIN)\b")),   # the engine's own load half (main()'s, moved word for word): its namespace, its version macro, two comments
    ("models/qfn/qfn_engine.hpp", re.compile(r"strata::")),              # ... and its state
    ("models/qfn/qfn_host_engine.cpp", re.compile(r"strata::")),         # the engine behind the model host: CudaStep / Verifier / ExpertDispatch
    ("tools/qfn_host_move_proof.py", re.compile(r"strata::")),           # quotes the engine's lines the proof compares
]
# (the header folders' own rename, rename_folders.py: an exception for a header holds at its new place too)
EXC_TEXT += [("include/saguaro/" + p[len("include/maya/"):], rx) for p, rx in EXC_TEXT if p.startswith("include/maya/")]


def exc_path(rel: str) -> bool:
    """rel is one of the record texts EXC_PATHS (never rewritten by any family's in-tree pass)"""
    return rel.startswith(EXC_PATHS)


def mask_exceptions(text: str, rel: str):
    """hide one file's EXC_TEXT occurrences from the rules: (masked text, the hidden strings) - the shared
    masking rename_upstream.py and rename_internal_maya.py both wrap their internal-family run with"""
    spans = []
    for exc_rel, rx in EXC_TEXT:
        if exc_rel == rel:
            spans += [text[m.start():m.end()] for m in rx.finditer(text)]
    for i, s in enumerate(spans):
        text = text.replace(s, f"\x00EXC{i}\x00")
    return text, spans


def unmask_exceptions(text: str, spans: list) -> str:
    """put the strings mask_exceptions hid back"""
    for i, s in enumerate(spans):
        text = text.replace(f"\x00EXC{i}\x00", s)
    return text


# every family skips these (history, vendored, generated, and this folder, which must spell the old names):
SKIP_DIR_NAMES = {".git", "third_party", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".scons"}
SKIP_DIR_RE = re.compile(r"^(build[^/\\]*|.*-build|cmake-build.*)$", re.I)
SKIP_PATHS = ("ref-configs/", "bench/results/", "engines/qfn/bench/results/", "tools/saguaro/", "docs/triage/",
              "ref/", "scratch/", "tools/test_rename_upstream.py",          # the tool's own tests and its manual
              "docs/UPSTREAM.md",                                           # must spell the old names
              "tools/names_scan.py", "tools/test_names_scan.py",
              "config/names.csv")                    # (the names inventory and its tests classify them)
SKIP_NAMES = {"CHANGELOG.md", "NOTICE.md", "DIVERGENCE.md", "UPSTREAM.md"}   # (the register and the intake guide name both sides)
# plans, reports and the review / fix notes written from them quote the old names to describe them: skipped, as
# the register above
SKIP_NAME_RE = re.compile(r"^(PLAN|REPORT|NEXT)-.*\.md$|^REVIEW-RESULT.*\.md$|^FIX-REPORT.*\.md$|^LICENSE(\.|$)")
SKIP_SUFFIXES = {".log", ".jsonl", ".patch", ".orig"}

# the internal family stops before QFN's own tree (its CMake project keeps STRATA_, serve/qfn_engine.py is the
# extracted copy); the settings and log-prefix families still sweep engines/qfn, as rename_env.py and
# rename_log_prefixes.py always did
INTERNAL_SKIP_PATHS = ("engines/qfn/", "tools/qfn/", "serve/qfn_engine.py")


def skipped(rel: str) -> bool:
    """rel: a root-relative posix path - True when no rename family may touch it"""
    if rel.startswith(SKIP_PATHS):
        return True
    *dirs, name = rel.split("/")
    for d in dirs:
        if d in SKIP_DIR_NAMES or SKIP_DIR_RE.match(d):
            return True
    if name in SKIP_NAMES or SKIP_NAME_RE.match(name):
        return True
    return any(name.lower().endswith(s) for s in SKIP_SUFFIXES)


def internal_skipped(rel: str) -> bool:
    """skipped(rel), plus what only the internal family stops before: QFN's own tree and the EXC_PATHS records"""
    return skipped(rel) or rel.startswith(INTERNAL_SKIP_PATHS) or exc_path(rel)
