#!/usr/bin/env python3
"""tools/names_scan.py - the inventory of every SAGUARO_* name the tree reads (PLAN-p6-names-classify item 1).

    python3 tools/names_scan.py            # scan; write scratch/names_inventory.tsv; print the counts
    python3 tools/names_scan.py --csv      # the same, and write config/names.csv (item 2)

One row per name in the inventory: every read site (file:line) and the configs that set it (their "env"
block).  Item 2's config/names.csv (name, where read, default, what it does, class - the rules and the
reviewed ledgers are where write_csv sits below) builds on this inventory.

The trees, wider than tools/check_env_ban.py's C++ half on purpose - the tree carries reads there too:
  C++    src/, engines/, include/, tests/, models/ and runtime/ (the vendored third_party/ out), the same
         extensions plus .metal/.hip and the whole-line-comment rule as tools/gen_env_switch_table.py; block
         comments and trailing // comments stripped first in one string-aware pass (a /* inside a //
         comment, or inside a string, opens no block), so a name only in a comment is not a read.
  Python every .py in the tree (third_party/, scratch/, ref/ and .git/ out), tools/check_env_ban.py's
         read shapes plus the two indirections below.
  MAYA_*/STRATA_* the same shapes with those prefixes: the tree reads none in production (docs/SETTINGS.md:
         "the earlier MAYA_* and STRATA_* spellings no longer count"; tools/saguaro/migrate_configs.py moves
         a config's env to the new names); the only occurrences are the synthetic C++ fixtures inside
         tools/test_rename_upstream.py's test strings, ledgered NONREAD below. cmake/maya_old_names.cmake's
         STRATA_* are build options (-DSTRATA_X=...), not env reads, and out of scope.

Read shapes (C++), per literal occurrence, in this order:
  R1  saguaro_env("X")                       reads SAGUARO_X (include/saguaro/platform/saguaro_env.hpp; a short
                                             name, so it is a name generator, not a literal match)
  R2  (std::)?getenv("SAGUARO_X")
  R3  (std::)?getenv(("SAGUARO_X" + expr).c_str())   a built name: the per-device suffix's base
  R4  <a function whose name contains "env">("SAGUARO_X", ...)   the engines' env helpers, first argument
      (env_on, env_dbl, env_num, env_int, env_f, env_i, envi, env_tri, env_count, env_mib, env_int_or,
       env_flag, env_shape, elastic_slots_env, il_env_on, q8g_env_int, pipe_dbg_env, cpu_list_env,
       hip_scalar_env, a_env, br_env_ms, ling_env_on, basinkv_env_int/string/float, maya::platform::env_switch,
       maya::platform::idle_env, maya::glmenv::env_int, ...)
  R5  the named readers without "env" in the name, verified one by one: off( (nv_defaults.cpp:11), on(
      (verify.cpp:1207), num( (generate.cpp:723, hy4_model.cu:7943, prefill.cpp:6893 - getenv wrappers),
      resource( (engines/qfn/metal/src/resource_path.h:44), sm75_switch( (sm75_series.hpp:42),
      off_by_default_on_amd( / on_by_default_on_amd( (glm_memory.hpp:18/:36), file_of( / fixed_of(
      (vram_late.hpp:85/:93)
  R6  the INDIRECT ledger below: (file, name) pairs verified by hand - for-k loops over getenv(k), a k
      variable read, vram_late.init's name arguments (they reach file_of/fixed_of), the built per-device
      SAGUARO_IK2_VRAM_GB
  R8  the short-name builders: an env helper whose first argument carries no SAGUARO_ prefix, the builder
      prepending the engine's (cs_env, q8_env, store_env, el_env_mb, the envi lambda, ds4_model.cu's
      `const auto env = saguaro_env`, hy4_lane.cpp's injected env parameter) - each definition verified
  R6b the for-k loops over a short-name list, the body reading saguaro_env(k) (the EP validation/Knob
      loops and the EP load-time INFO loop in ds4_model.cu)
  R9  the upper_name builder (engines/qfn/include/saguaro_qfn/core/settings_file.hpp:120-125): "SAGUARO_" +
      the key's upper form, getenv'd through the built name - upper_name("dirty_cap_mb") reads
      SAGUARO_DIRTY_CAP_MB (the six legacy_env_settings keys)
  R10 the generated arch rows (include/saguaro/config/arch_rows_generated.hpp): a kQfnNvRows row's
      second field is its off switch, read by name through off(row->off_switch) in nv_defaults.cpp:40;
      the other generated rows' off_switch fields are descriptive - their literals read in the
      lookups' own getenv calls
Read shapes (Python): tools/check_env_ban.py's five shapes (P1), the constant indirection P2 (NAME =
 "SAGUARO_X" where the same file reads NAME through environ/getenv - a multi-name assignment A, B = "SAGUARO_X",
 "SAGUARO_Y" zips its names to its literals, tools/calibrate_glm.py:84), the INDIRECT ledger (P3:
 private_files.py's user-root loops, sim_gb()'s name argument, restore_point_settings' whole()), the env
 helpers' first argument P4 (as C++'s R4), the run config's env-block read P5 (any other dict's .get:
 the house convention counts env.get("SAGUARO_X") as a read - tools/check_env_ban.py's PY_READS), the
 bare string-seq member P6 (a tuple/list/argument-list member: the name tables code loops over; a lone
 single-member continuation line of such a table counts too), and the built-name table P7 (a dict
 comprehension building SAGUARO_ names from bare keys - {"SAGUARO_" + k.upper(): v for k in KEYS} -
 assigned to a constant and read through a loop that environ.get/env.get/getenv's the loop variable
 over it: tools/settings_schema.py's DEAD_SWITCHES and dead_switch_note's start warning,
 names-union-141 - the kind only the other scanner found).

Skipped files, all of them tools about names rather than consumers of them - their literals are docstring
examples and tables derived from the scanned tree, not reads: serve/env_switches.py (GENERATED by
tools/gen_env_switch_table.py from src/ + engines/, which this scan covers - a superset;
serve/test_legacy_env_warn.py fails while the table is not what the scan gives), tools/gen_env_switch_table.py
(its docstring quotes getenv("SAGUARO_X") as an example), and this scanner's own source plus tools/names_check.py.
A test or bench file's (tests/, bench/, test_*.py, *_test.py) occurrences that match no shape are nonread
"test-data": name tables and fixture strings (a read there is a shape above and stays a read).

Writes and non-reads are classified too, so an occurrence the tool cannot classify fails the scan (a new
read shape cannot slip in unreviewed): the setenv-family shapes (setenv, _putenv_s, unsetenv, put_env,
unset_env, SETENV, test_setenv, and the tree's own set-if-absent/put/unset/setting/def test helpers), the
{"SAGUARO_X", "v"} table pairs the arch-default files build (the engine injects them as env per arch), the
test shapes (has( table checks, .find( substring checks, != / == value comparisons), and the NONREAD
ledger below - message strings, test-table rows and fixtures, each with its reason.  A ledger entry covers
the (file, name) pairs' occurrences that match no read shape; a read at another line of the same file is
still a read (shapes are checked first).

The classes (item 2).  classify() applies them in this order (the rules and the reviewed overrides are the
classification's record; Ken reviews the BEHAVIOUR-CHANGING-DELETE rows):
  BEHAVIOUR-CHANGING-DELETE  the reviewed BCD_NAMES ledger: a near-miss / experiment switch with in-tree
                             evidence it is slated (DIVERGENCE.md cites each); deleting it changes behaviour
                             for anyone who set it - Ken reviews
  KEEP-SETTING              a user/deployment knob: set by a repo config's env (checked before the tokens,
                             so a config's own knob stays a setting even with a debug token in its name),
                             or a path/file/dir/key/template suffix (_FILE, _DIR, _PATH, _TEMPLATE,
                             _API_KEY, _KEY; checked after the DEBUG tokens, so KV_VERIFY_FILE is DEBUG)
                             -> a settings.toml key (CFG-1/2)
  DEBUG                    a dev-only knob: a TRACE/PROF/DUMP/VERBOSE/STATS/CHECK/VERIFY/LOGIT/BENCH/CALIB/
                             GOLDEN/PARITY/TEST/DEBUG/LOG/NSYS token segment, or read only from tools/,
                             bench/ and tests
  TUNING                    the rest: a per-arch/per-model constant -> a tuning/*.toml row (CFG-2)
DEAD is not a classify() step: the DEAD_NAMES ledger's names are documented or set, read nowhere (each
verified), carry no read site, and are written as their own rows.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import check_env_ban as C  # noqa: E402  the Python read shapes: one source

INVENTORY = ROOT / "scratch" / "names_inventory.tsv"
CSV_PATH = ROOT / "config" / "names.csv"

# tools about names, not consumers of them (the docstring says why each is out)
EXCLUDED_SCAN = {"serve/env_switches.py", "tools/gen_env_switch_table.py",
                 "tools/names_scan.py", "tools/names_check.py"}

CPP_TREES = ("src", "engines", "include", "tests", "models", "runtime")
CPP_EXT = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".inc", ".mm", ".metal", ".hip"}

LIT = re.compile(r'"(SAGUARO_[A-Za-z0-9_]+)"')
LIT_PY = re.compile(r'["\'](SAGUARO_[A-Za-z0-9_]+)["\']')
LIT_MS = re.compile(r'"((?:MAYA|STRATA)_[A-Za-z0-9_]+)"')

# --- C++ read shapes (R2..R5; R1 and R3 are below) ---------------------------------------------
CPP_READS = (
    ("getenv", re.compile(r'\bgetenv\s*\(\s*"SAGUARO_([A-Za-z0-9_]+)"')),
    ("getenv-built", re.compile(r'\bgetenv\s*\(\s*\(\s*"SAGUARO_([A-Za-z0-9_]+)"')),
    ("env-helper", re.compile(r'\b[A-Za-z_][A-Za-z0-9_:]*[Ee]nv[A-Za-z0-9_]*\s*\(\s*"SAGUARO_([A-Za-z0-9_]+)"')),
    ("off", re.compile(r'\boff\s*\(\s*"SAGUARO_([A-Za-z0-9_]+)"')),
    ("on", re.compile(r'\bon\s*\(\s*"SAGUARO_([A-Za-z0-9_]+)"')),
    ("num", re.compile(r'(?<![A-Za-z0-9_])num\s*\(\s*"SAGUARO_([A-Za-z0-9_]+)"')),
    ("resource", re.compile(r'\bresource\s*\(\s*"SAGUARO_([A-Za-z0-9_]+)"')),
    ("sm75_switch", re.compile(r'\bsm75_switch\s*\(\s*"SAGUARO_([A-Za-z0-9_]+)"')),
    ("amd-default", re.compile(r'\b(?:off|on)_by_default_on_amd\s*\(\s*"SAGUARO_([A-Za-z0-9_]+)"')),
    ("vramlate", re.compile(r'\b(?:file_of|fixed_of)\s*\([^)]*"SAGUARO_([A-Za-z0-9_]+)"')),
    ("one-gpu-or", re.compile(r'\bone_gpu_or\s*\(\s*"SAGUARO_([A-Za-z0-9_]+)"')),
)
SAGUARO_ENV_SHORT = re.compile(r'\bsaguaro_env\s*\(\s*"([A-Za-z0-9_]+)"')   # R1: reads SAGUARO_<X>
# R8: short-name builders - env helpers whose first argument carries no SAGUARO_ prefix; the builder
# prepends the engine's prefix (each definition verified by hand; the cite is in the Occ's note).  The
# bare-env entries' head guard excludes cs_env/store_env/el_env_mb/envi/q8_env/saguaro_env (an _ or a
# letter before "env"), and an argument that already carries the prefix is the literal scan's.
CPP_SHORT_BUILDERS = (
    ("src/ds4/ds4_model.cu", "cs_env", "SAGUARO_DS4_",
     re.compile(r'(^|[^A-Za-z0-9_])cs_env\s*\(\s*"([A-Za-z0-9_]+)"'),
     "cs_env prepends DS4_ (ds4_model.cu:2649-2651)"),
    ("src/ds4/ds4_model.cu", "env", "SAGUARO_",
     re.compile(r'(^|[^A-Za-z0-9_])env\s*\(\s*"(DS4_[A-Za-z0-9_]+)"'),
     "const auto env = saguaro_env (ds4_model.cu:147)"),
    ("src/ds4/ds4_model.cu", "store_env", "SAGUARO_",
     re.compile(r'\bstore_env\s*\(\s*"(DS4_[A-Za-z0-9_]+)"'),
     "store_env reads saguaro_env; the second argument is the unset default (ds4_model.cu:9802-9805)"),
    ("src/ds4/ds4_model.cu", "el_env_mb", "SAGUARO_",
     re.compile(r'\bel_env_mb\s*\(\s*"(DS4_[A-Za-z0-9_]+)"'),
     "el_env_mb reads saguaro_env; the second argument is the unset default (ds4_model.cu:11348-11351)"),
    ("src/ds4/ds4_model.cu", "envi", "SAGUARO_",
     re.compile(r'\benvi\s*\(\s*"(DS4_[A-Za-z0-9_]+)"'),
     "the envi lambda reads saguaro_env; the second argument is the unset default (ds4_model.cu:15568-15571)"),
    ("src/ds4/ds4_gguf.cu", "q8_env", "SAGUARO_",
     re.compile(r'\bq8_env\s*\(\s*"(DS4_[A-Za-z0-9_]+)"'),
     "q8_env reads saguaro_env; unset is on (ds4_gguf.cu:1458-1461)"),
    ("src/hy4/hy4_lane.cpp", "env", "SAGUARO_",
     re.compile(r'(^|[^A-Za-z0-9_])env\s*\(\s*"(HY4_[A-Za-z0-9_]+)"'),
     "the lane_waits/lane_reserve env parameter: production injects saguaro_env (hy4_lane.cpp:282, :402)"),
)
# R6b: for-k loops over a short-name list: the body reads each name through saguaro_env(k) (the
# loop's first name on the line triggers it; every name the list carries is a read).
SHORT_LOOPS = (
    ("src/ds4/ds4_model.cu", "DS4_HELPER_RECENT",
     ("DS4_HELPER_RECENT", "DS4_HELPER_RECENT_NEED", "DS4_HELPER_RECENT_WIN", "DS4_HELPER_RECENT_FILLS"),
     "for-k loop, saguaro_env(k): the EP validation loop (:17497-17501) and the Knob loop (:17554-17558)"),
    ("src/ds4/ds4_model.cu", "DS4_HELPER",
     ("DS4_HELPER", "DS4_TP_GGUF_UNEVEN"),
     "for-k loop, the on(k) lambda's saguaro_env(k) (:18476-18482): the EP refusal check"),
    ("src/ds4/ds4_model.cu", "DS4_PREFETCH",
     ("DS4_PREFETCH", "DS4_BORROW", "DS4_LEND_SHADOW", "DS4_FAT_LENT", "DS4_READER", "DS4_READ_HELP",
      "DS4_COPY_SWAP"),
     "for-k loop, the on(k) lambda's saguaro_env(k) (:18476-18479): the EP load-time INFO says which "
     "live features run beside it"),
)
# R4's head: the innermost call head (possibly qualified) whose first argument is the literal - a reader
# when its name contains "env" in any case (the tree's convention: elastic_slots_env, br_env_ms, env_on,
# maya::glmenv::env_int, ...).  The write shapes are checked before it, so setenv/_putenv_s/unsetenv/
# put_env/unset_env are writes, not readers, whatever their names contain.
CALL_HEAD_TAIL = re.compile(
    r'((?:[A-Za-z_][A-Za-z0-9_]*::)*[A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^()]*>)?\s*\(\s*(?:[^()]*,\s*)*$')
# R7: mm3::env("X") reads SAGUARO_X (src/mm3/mm3_env.hpp:9-11, the prefix builder); the bare env( form is
# mm3's inside src/mm3/ only.  A short name, so it is a name generator like R1.
MM3_ENV = re.compile(r'\b(?:mm3::)?env\s*\(\s*"([A-Za-z0-9_]+)"')
# R9: settings_file.hpp's upper_name lambda ("SAGUARO_" + the key's upper form, :120-125) - the built
# name is getenv'd through the variable it is stored in (legacy_env_settings, :130-177)
UPPER_NAME = re.compile(r'\bupper_name\s*\(\s*"([a-z][a-z0-9_]*)"\s*\)')
# R10: a generated ArchDefaultRow's second field - {"<target>", "SAGUARO_X", &values / nullptr, count}
ARCH_ROW = re.compile(r'\{\s*"[^"]*"\s*,\s*"SAGUARO_([A-Za-z0-9_]+)"\s*,\s*(?:&|nullptr)')
# a test's string-list: a for-range over a literal list or a name array, unset/put looped over it
LIST_START = re.compile(r'for\s*\(\s*(?:const\s+)?char\s*\*\s*\w+\s*:\s*\{|\w+\s*\[\s*\]\s*=\s*\{')
LIST_END = re.compile(r'\}\)|\};|\}')

# --- C++ write / non-read shapes ----------------------------------------------------------------
CPP_WRITES = re.compile(
    r'\b(?:set|unset|put)[A-Za-z0-9_]*\s*\(\s*"SAGUARO_([A-Za-z0-9_]+)"'
    r'|\b(?:_putenv_s|SETENV|test_setenv|def)\s*\(\s*"SAGUARO_([A-Za-z0-9_]+)"')
CPP_TABLE = re.compile(r'\{\s*"SAGUARO_([A-Za-z0-9_]+)"\s*,\s*"')
CPP_NONREAD = (
    ("table-check", re.compile(r'\bhas\s*\([^)]*"SAGUARO_([A-Za-z0-9_]+)"')),
    ("string-find", re.compile(r'\.find\s*\(\s*"SAGUARO_([A-Za-z0-9_]+)"')),
    ("value-compare", re.compile(r'[!=]=\s*"SAGUARO_([A-Za-z0-9_]+)"')),
    # a bare literal assigned to a variable: a label (why = "SAGUARO_X", fo.setting = ...) naming a
    # switch, not a read - the read shapes above are checked first, and the two constant-indirection
    # cases that feed a getenv(k) are in INDIRECT_READS
    ("string-assign", re.compile(r'=\s*"SAGUARO_([A-Za-z0-9_]+)"')),
)
# the arch-defaults files build {"SAGUARO_X", "v"} tables the engine injects as env per arch: a set, not a read
TABLE_FILES = ("src/ds4/ds4_arch_defaults.cpp", "engines/qfn/src/core/arch_defaults.cpp",
               "engines/qfn/src/core/nv_defaults.cpp")

# --- the ledgers: (file, name) -> reason; every entry reviewed by hand --------------------------
# Reads that match no shape: verified one by one (the reason cites the reading line).
INDIRECT_READS = {
    ("src/ds4/ds4_os.hpp", "SAGUARO_NO_LARGEPAGES"):
        "for-k loop, std::getenv(k) in the body (ds4_os.hpp:569-572)",
    ("src/ds4/ds4_os.hpp", "SAGUARO_DS4_NO_HUGEPAGES"):
        "for-k loop, std::getenv(k) in the body (ds4_os.hpp:569-572)",
    ("src/ik2/ik2_main.cu", "SAGUARO_IK2_EP"):
        "bad[] loop, getenv(b) refuses --tp with it (ik2_main.cu:12288-12291)",
    ("src/ik2/ik2_main.cu", "SAGUARO_IK2_TP"):
        "bad[] loop, getenv(b) refuses --tp with it (ik2_main.cu:12288-12291)",
    ("src/ik2/ik2_main.cu", "SAGUARO_IK2_CPU"):
        "bad[] loop, getenv(b) refuses --tp with it (ik2_main.cu:12288-12291)",
    ("src/ik2/ik2_main.cu", "SAGUARO_IK2_DENSE"):
        "bad[] loop, getenv(b) refuses --tp with it (ik2_main.cu:12288-12291)",
    ("src/ik2/ik2_main.cu", "SAGUARO_IK2_OFF"):
        "bad[] loop, getenv(b) refuses --tp with it (ik2_main.cu:12288-12291)",
    ("src/ik2/ik2_main.cu", "SAGUARO_IK2_TRACE"):
        "bad[] loop, getenv(b) refuses --tp with it (ik2_main.cu:12288-12291)",
    ("src/ik2/ik2_main.cu", "SAGUARO_IK2_POP_OUT"):
        "bad[] loop, getenv(b) refuses --tp with it (ik2_main.cu:12288-12291)",
    ("src/ds4/ds4_main.cpp", "SAGUARO_DS4_SLOT_RAM_GB"):
        "k variable, std::getenv(k) on the same line (ds4_main.cpp:1069)",
    ("src/hy4/hy4_model.cu", "SAGUARO_HY4_LATE_FILE"):
        "vram_late.init's name argument; init passes it to file_of, which getenvs it (hy4_model.cu:2658, vram_late.hpp:85-90)",
    ("src/hy4/hy4_model.cu", "SAGUARO_HY4_LATE_MB"):
        "vram_late.init's name argument; init passes it to fixed_of, which getenvs it (hy4_model.cu:2658, vram_late.hpp:93-97)",
    ("src/mm3/mm3_model.cu", "SAGUARO_MM3_LATE_FILE"):
        "vram_late.init's name argument; init passes it to file_of, which getenvs it (mm3_model.cu:2854, vram_late.hpp:85-90)",
    ("src/mm3/mm3_model.cu", "SAGUARO_MM3_LATE_MB"):
        "vram_late.init's name argument; init passes it to fixed_of, which getenvs it (mm3_model.cu:2854, vram_late.hpp:93-97)",
    ("src/ik2/ik2_main.cu", "SAGUARO_IK2_VRAM_GB"):
        "built per device: SAGUARO_IK2_VRAM_GB<dev> wins for dev >= 1, else the base name (ik2_main.cu:12326-12327)",
    ("src/kernels/cuda/exl3.cu", "SAGUARO_EXL3_HIP_SCALAR_ROWS"):
        "hip_scalar_env's maya fallback argument; the call's head is on line 2702 (hip_scalar_env reads internal, maya, native: exl3.cu:2680-2684)",
    ("src/kernels/cuda/exl3.cu", "SAGUARO_EXL3_HIP_SCALAR_GU_MIN_ROWS"):
        "hip_scalar_env's maya fallback argument; the call's head is on line 2707 (exl3.cu:2680-2684)",
    ("src/kernels/cuda/exl3.cu", "SAGUARO_EXL3_HIP_SCALAR_DOWN_MIN_ROWS"):
        "hip_scalar_env's maya fallback argument; the call's head is on line 2709 (exl3.cu:2680-2684)",
    ("engines/qfn/src/kernels/expdec_bench.cpp", "SAGUARO_NO_SUB16_GU"):
        "for-k loop, std::getenv(name) warns when set - the bench reports a bypassed kernel choice (:426-429)",
    ("engines/qfn/src/kernels/expdec_bench.cpp", "SAGUARO_EXPERT_V2"):
        "for-k loop, std::getenv(name) warns when set - the bench reports a bypassed kernel choice (:426-429)",
    ("engines/qfn/src/kernels/expdec_bench.cpp", "SAGUARO_OLD_IQ_MMVQ"):
        "for-k loop, std::getenv(name) warns when set - the bench reports a bypassed kernel choice (:426-429)",
    ("engines/qfn/src/kernels/expdec_bench.cpp", "SAGUARO_EXP_MODE"):
        "for-k loop, std::getenv(name) warns when set - the bench reports a bypassed kernel choice (:426-429)",
    ("serve/server.py", "SAGUARO_DS4_RESTORE_POINTS"):
        "restore_point_settings' whole() reads os.environ (server.py:1547-1557)",
    ("serve/server.py", "SAGUARO_DS4_RESTORE_TAIL"):
        "restore_point_settings' whole() reads os.environ (server.py:1547-1557)",
    ("saguaro.py", "SAGUARO_SIM_RAM_GB"):
        "sim_gb()'s name argument; sim_gb reads os.environ (saguaro.py:1109, body at :1113-1118)",
    ("saguaro.py", "SAGUARO_SIM_VRAM_GB"):
        "sim_gb()'s name argument; sim_gb reads os.environ (saguaro.py:1130, body at :1113-1118)",
}
# Occurrences that are not reads: message strings, test-table rows, fixtures. Each (file, name) reviewed.
NONREADS = {
    # load-line messages naming an arch table's off switch (the reads are the literal getenvs cited)
    ("src/ds4/ds4_arch_defaults.cpp", "SAGUARO_DS4_SM61_DEFAULTS"):
        "load-line message naming the off switch (:89); the read is the literal getenv at :48",
    ("src/ds4/ds4_arch_defaults.cpp", "SAGUARO_DS4_SM75_DEFAULTS"):
        "load-line message naming the off switch (:89); the read is the literal getenv at :59",
    ("src/ds4/ds4_arch_defaults.cpp", "SAGUARO_DS4_GFX12_DEFAULTS"):
        "load-line message naming the off switch (:107); the read is the literal getenv at :75",
    ("engines/qfn/src/core/arch_defaults.cpp", "SAGUARO_GFX12_DEFAULTS"):
        "load-line message naming the off switch (:146); the reads are the literal getenvs at :23, generate.cpp:3938/:7547, native_dense.cpp:86",
    ("engines/qfn/src/core/arch_defaults.cpp", "SAGUARO_GFX1151_DEFAULTS"):
        "load-line message naming the off switch (:146); the read is the literal getenv at :50, generate.cpp:3904",
    ("engines/qfn/src/core/nv_defaults.cpp", "SAGUARO_SM86_PERF"):
        "load-line message naming the off switch (:128); the read is off() at :22",
    ("engines/qfn/src/core/nv_defaults.cpp", "SAGUARO_SM75_STACK"):
        "load-line message naming the off switch (:128); the read is off() at :42",
    ("engines/qfn/src/core/nv_defaults.cpp", "SAGUARO_SM61_DEFAULTS"):
        "load-line message naming the off switch (:129)",
    ("engines/qfn/src/core/nv_defaults.cpp", "SAGUARO_SM60_PERF"):
        "load-line message naming the off switch (:129); the read is off() at :57",
    # reason strings: the log line names the switch that keeps a mode off
    ("engines/qfn/include/saguaro_qfn/program/batch_read.hpp", "SAGUARO_PREFILL_HELP"):
        "reason string (concurrent_read_off names the switch; the read is generate.cpp:15905's env_on)",
    ("engines/qfn/include/saguaro_qfn/program/batch_read.hpp", "SAGUARO_SPLIT_MTP_BATCH"):
        "reason string (the read is generate.cpp:15906's env_on)",
    ("engines/qfn/include/saguaro_qfn/program/batch_read.hpp", "SAGUARO_FS_SLOTS"):
        "reason string (the read is generate.cpp:15907's env_on)",
    ("engines/qfn/include/saguaro_qfn/program/short_reads.hpp", "SAGUARO_RAM_ADAPT"):
        "reason string (lazy_off names the switch)",
    ("engines/qfn/src/program/generate.cpp", "SAGUARO_SSD_GBPS"):
        "a why-string (:2176), not a read",
    ("engines/qfn/src/program/generate.cpp", "SAGUARO_TEST_YARN_REFUSE"):
        "a why-string (:18841), not a read",
    ("engines/qfn/src/program/generate.cpp", "SAGUARO_CKPT_SPREAD"):
        "a name picked for a message (:29409); the read is the checkpoint code's own",
    ("engines/qfn/src/program/generate.cpp", "SAGUARO_SLOT_GRID"):
        "a name picked for a message (:29410)",
    ("engines/qfn/src/program/generate.cpp", "SAGUARO_ELASTIC_IDLE_S"):
        "a message string naming the idle switch (:24412/:24422); the read is the elastic code's own",
    ("engines/qfn/src/core/expert_source.cpp", "SAGUARO_NUMA_SPLIT"):
        "a name picked for a message (:4343); the read is the NUMA split's own",
    ("src/ik2/ik2_main.cu", "SAGUARO_IK2_HOST_STAGE"):
        "the name passed to gpulink::Links::setup as an error-message label (mm3_link.cuh:96-98); the read is the getenv at :6176",
    # set_store's second argument is the warning's name only (ds4_lt.cu:57/:220); the reads are the getenvs cited
    ("src/ds4/ds4_model.cu", "SAGUARO_DS4_LT_STORE"):
        "set_store's warning-name argument (:4497); the read is the getenv at :4495",
    ("src/hy4/hy4_model.cu", "SAGUARO_HY4_LT_STORE"):
        "set_store's warning-name argument (:5209); the read is the getenv at :5208",
    ("src/ik2/ik2_main.cu", "SAGUARO_IK2_LT_STORE"):
        "set_store's warning-name argument (:12319); the read is the getenv at :12316",
    ("src/mm3/mm3_gguf.cu", "SAGUARO_MM3_LT_STORE"):
        "set_store's warning-name argument (:335); mm3 has no getenv read of it - the store path comes from --lt-store",
    # session_cap::Folder::Options.setting is "the knob's name, for the log" (session_cap.hpp:203); the
    # reads are the getenv/mm3::env calls cited
    ("src/ds4/ds4_main.cpp", "SAGUARO_DS4_SLOT_GB"):
        "Folder Options' log name (:1656); the read is the getenv at :1066",
    ("src/hy4/hy4_main.cpp", "SAGUARO_HY4_SLOT_GB"):
        "Folder Options' log name (:869); the read is the getenv at :851",
    ("src/ik2/ik2_convs.hpp", "SAGUARO_IK2_SLOT_GB"):
        "Folder Options' log name (:258); the read is the getenv at ik2_main.cu:15235",
    ("src/mm3/mm3_main.cpp", "SAGUARO_MM3_SLOT_GB"):
        "Folder Options' log name (:532); the read is mm3::env(\"MM3_SLOT_GB\") at :518",
    ("src/program/generate.cpp", "SAGUARO_GLM_SLOT_GB"):
        "Folder Options' log name (:1600); the read is the getenv at :1453",
    # message strings naming a setting (the reads are the getenvs cited)
    ("include/saguaro/program/exit_save.hpp", "SAGUARO_EXIT_SAVE_S"):
        "a message string naming the override (:100); the read is the getenv at :86",
    ("include/saguaro/program/session_cap.hpp", "SAGUARO_SESSION_KEEP_FREE_GB"):
        "a message string naming the knob (:56); the read is the getenv at :157",
    ("tests/env_report_test.cpp", "SAGUARO_GLM_RAM_GB"):
        "a fixture string in an expect() case (:41); the name is the report's prefix test, not a read here",
    ("tests/env_report_test.cpp", "SAGUARO_GLM"):
        "a prefix-only fixture string (:41) - not a name",
    ("tests/session_cap_test.cpp", "SAGUARO_GLM_SLOT_GB"):
        "a why() log-message test (:62); the read is src/program/generate.cpp:1453",
    # test tables, checks and fixtures
    ("engines/qfn/src/core/nv_defaults_test.cpp", "SAGUARO_KQ_SPLIT"):
        "has() table check (:27)",
    ("engines/qfn/src/core/nv_defaults_test.cpp", "SAGUARO_EXPERT_V2K"):
        "has() table check (:27)",
    ("engines/qfn/src/core/nv_defaults_test.cpp", "SAGUARO_SM75_Q8ROWS1"):
        "has() table check (:27)",
    ("engines/qfn/src/core/nv_defaults_test.cpp", "SAGUARO_MMQ_DIRECT"):
        "has() table check (:28)",
    ("engines/qfn/src/core/nv_defaults_test.cpp", "SAGUARO_PATTN_SM60"):
        "has() table check (:58)",
    ("engines/qfn/src/kernels/expdec_bench.cpp", "SAGUARO_NO_SUB16_GU"):
        "unset loop: the bench resets it (:426)",
    ("engines/qfn/src/kernels/expdec_bench.cpp", "SAGUARO_EXPERT_V2"):
        "unset loop: the bench resets it (:426)",
    ("engines/qfn/src/kernels/expdec_bench.cpp", "SAGUARO_OLD_IQ_MMVQ"):
        "unset loop: the bench resets it (:426)",
    ("engines/qfn/src/kernels/expdec_bench.cpp", "SAGUARO_EXP_MODE"):
        "unset loop: the bench resets it (:426)",
    ("engines/qfn/src/core/conversation_file_test.cpp", "SAGUARO_FAST_GDN"):
        "a switches-map fixture (:622)",
    ("engines/qfn/tests/core/file_expert_source_test.cpp", "SAGUARO_DROP_CACHE_ON_EXIT"):
        "page_cache_hint().find() substring check (:596): the hint must NOT name the switch 1.4 deleted "
        "(the entry's path was engines/qfn/src/core/... - the file lives under tests/; a test file's "
        "shapeless occurrences are test-data either way)",
    ("engines/qfn/tests/program/batch_read_test.cpp", "SAGUARO_PREFILL_HELP"):
        "CHECK on the reason string (:70)",
    # docstrings, log lines, help strings and argument names that are not reads (the reads are cited)
    ("serve/qfn_engine.py", "SAGUARO_REPEATABLE"):
        "docstrings, a print and a message string name the switch (:4113/:4123/:4137/:4149/:4217); the reads are the env.get/os.environ.get at :4130/:4132",
    ("serve/models.py", "SAGUARO_IK2_KV"):
        "a docstring line (:14); the reads are the .get at :463/:519",
    ("tools/qfn/kl.py", "SAGUARO_LOGPOS"):
        "a docstring, a demo prompt and grep patterns (:6/:123/:125-128); the write is the env.update at :243",
    ("tools/ds4/drafter_vram.py", "SAGUARO_DS4_DRAFT_VRAM"):
        "a docstring, log lines and an argparse help string (:12/:88/:96/:107), not a read",
    ("saguaro.py", "SAGUARO_GLM_SLOT_KEEP"):
        "kept_conversations' keep= argument (:6213); the setup's env management (saguaro.py:11357+)",
    ("saguaro.py", "SAGUARO_DS4_"):
        "a removeprefix argument (:9764) - a prefix, not a name",
    ("saguaro.py", "SAGUARO_DS4_SLOT_DIR"):
        "message strings (:9783/:10161); the config env reads are the env.get at :9777/:9779/:10155/:10157",
    ("saguaro.py", "SAGUARO_METAL_ARENA_GB"):
        "the keep-tuple's single-member continuation line (:12961); the config env reads are the env.get at :12968/:13211",
    ("tools/maya_bench.py", "SAGUARO_DS4_SLOT_DIR"):
        "the setdefault's else-branch name (:1465): the setup writes it into the config's env, not a read",
    # SERVER_ENV's multi-line tuple: apply_server_env copies a config's env entries into os.environ and each
    # knob is read at its point of use (the cites below); the tuple rows are the name table
    ("serve/server.py", "SAGUARO_DS4_KEEP_THINKING"):
        "SERVER_ENV's tuple member (:11277); the read is serve/frontend.py:362",
    ("serve/server.py", "SAGUARO_LATE_CLOSE"):
        "SERVER_ENV's tuple member (:11280); the read is server.py:1015",
    ("serve/server.py", "SAGUARO_UPDATE_CHECK"):
        "SERVER_ENV's tuple member (:11282); the read is serve/update.py:151",
}
# tools/test_rename_upstream.py writes synthetic C++ fixture source inside test strings: not reads.
# The two file-format magics below carry the old prefixes but are not env names at all.
MS_NONREADS = {
    ("tools/test_rename_upstream.py", "MAYA_SOMETHING_NEW"): "a synthetic C++ fixture source string",
    ("tools/test_rename_upstream.py", "STRATA_OLD_THING"): "a synthetic C++ fixture source string",
    ("tools/test_rename_upstream.py", "STRATA_PORTABLE"): "a synthetic C++ fixture source string",
    ("tools/test_rename_upstream.py", "MAYA_DS4_SLOT_KEEP"): "a synthetic C++ fixture source string",
    ("tools/test_rename_upstream.py", "MAYA_QFN_NEW_THING"): "a synthetic C++ fixture source string",
    ("src/prefill/hipblaslt_tuning.hpp", "MAYA_HIPBLASLT_TUNING_V1"):
        "a tuning file's format magic (:47), not an env name",
    ("engines/qfn/include/saguaro_qfn/prefill/gemm_autotune.hpp", "STRATA_GEMM_AUTOTUNE_V1"):
        "a tuning table's format magic (:79), not an env name",
    ("engines/qfn/src/prefill/hipblaslt_tuning.hpp", "STRATA_HIPBLASLT_TUNING_V1"):
        "a tuning file's format magic (:53), not an env name",
    ("engines/qfn/src/prefill/hipblaslt_tuning.hpp", "MAYA_HIPBLASLT_TUNING_V1"):
        "a tuning file's format magic (:53), not an env name",
    ("engines/qfn/src/prefill/rocblas_tuning.hpp", "STRATA_ROCBLAS_TUNING_V1"):
        "a tuning file's format magic (:52), not an env name",
    ("engines/qfn/tests/prefill/tuning_header_arch_family_test.cpp", "STRATA_HIPBLASLT_TUNING_V1"):
        "a test's magic constant (:85), not an env name",
    ("engines/qfn/tests/prefill/tuning_header_arch_family_test.cpp", "MAYA_HIPBLASLT_TUNING_V1"):
        "a test's magic constant (:86), not an env name",
    ("engines/qfn/tests/prefill/tuning_header_arch_family_test.cpp", "STRATA_HIPBLASLT_TUNING_V2"):
        "a test case's unknown-magic row (:107), not an env name",
    # the rename tool's own data and the build-definition worlds: old-prefix names as data, not env reads
    ("tools/saguaro/rename_rules.py", "MAYA_USE_HIP"):
        "the ALLOW set's member (:37) - the rename tool's old-name allowlist, not an env read",
    ("tools/saguaro/rename_rules.py", "STRATA_USE_HIP"):
        "the ALLOW set's member (:37); not an env read",
    ("tools/saguaro/rename_rules.py", "STRATA_HIP_ARCHS"):
        "the ALLOW set's member (:37); not an env read",
    ("tools/saguaro/rename_rules.py", "MAYA_HIP_ARCHS"):
        "the ALLOW set's member (:37); not an env read",
    ("tools/saguaro/rename_rules.py", "STRATA_VISION_HIP_ARCHS"):
        "the ALLOW set's member (:38); not an env read",
    ("tools/saguaro/rename_rules.py", "MAYA_VISION_HIP_ARCHS"):
        "the ALLOW set's member (:38); not an env read",
    ("tools/saguaro/rename_rules.py", "STRATA_EXPERIMENTAL_SM60"):
        "the ALLOW/INT_KEEP_UPPER sets' member (:41/:59); not an env read",
    ("tools/saguaro/rename_rules.py", "STRATA_QWEN4_DRAFT_HEAD2"):
        "a rename rule's regex pattern (:309), not an env read",
    ("tools/check_pre75.py", "MAYA_DS4_IQ_ONLY"):
        "WORLD_LING's build-definition value (:56); the tool's worlds are compile definitions, not env",
    ("tools/check_pre75.py", "MAYA_LING_SWIGLU"):
        "WORLD_LING's build-definition value (:57); not env",
    ("tools/check_hip_compat.py", "MAYA_USE_HIP"):
        "a build-definition world table and condition-string checks (:63/:79/:81/:149/:151), not env reads",
    ("tools/vision/ggml_vision_precision.py", "MAYA_VISION_F32_SUMS"):
        "a source marker the tool edits (:25), not an env name",
    ("engines/qfn/strata_control/hipblaslt_tuning.py", "STRATA_HIPBLASLT_TUNING_V1"):
        "a tuning file's format magic (:39), not an env name",
    ("engines/qfn/strata_control/hipblaslt_tuning.py", "MAYA_HIPBLASLT_TUNING_V1"):
        "a tuning file's legacy format magic (:42), not an env name",
}
# Invented names: fixture/assertion text that exists nowhere else in the tree, so no read.  test_rename_upstream.py's
# SAGUARO_* strings name real names read in their own files (the cites below) or invented ones (SOMETHING_NEW,
# OLD_THING, QFN_NEW_THING); the card-table and ban tests build rows and scanner inputs from stand-in names.
SYNTHETIC = {
    # tools/test_names_scan.py's own fixtures: the probe / helper source strings, scanned as if they
    # were the tree - their read shapes look real, but the names exist only inside the test's strings
    ("tools/test_names_scan.py", "SAGUARO_REAL_READ"): "a fixture source string in the scanner's own test",
    ("tools/test_names_scan.py", "SAGUARO_PY_READ"): "a fixture source string in the scanner's own test",
    ("tools/test_names_scan.py", "SAGUARO_CONST_USED"): "a fixture source string in the scanner's own test",
    ("tools/test_names_scan.py", "SAGUARO_AFTER_GLOB_COMMENT"): "a fixture source string in the scanner's own test",
    ("tools/test_names_scan.py", "SAGUARO_AFTER_STRING_GLOB"): "a fixture source string in the scanner's own test",
    ("tools/test_names_scan.py", "SAGUARO_FIXTURE_METAL"): "a fixture source string in the scanner's own test",
    ("tools/test_names_scan.py", "SAGUARO_FIXTURE_MODELS"): "a fixture source string in the scanner's own test",
    ("tools/test_names_scan.py", "SAGUARO_FIXTURE_RUNTIME"): "a fixture source string in the scanner's own test",
    ("tools/test_names_scan.py", "SAGUARO_ALPHA"): "a fixture source string in the scanner's own test (P7's built table)",
    ("tools/test_names_scan.py", "SAGUARO_BETA"): "a fixture source string in the scanner's own test (P7's built table)",
    ("tools/test_names_scan.py", "SAGUARO_GAMMA"): "a fixture source string in the scanner's own test (P7's built table)",
    ("tools/test_rename_upstream.py", "SAGUARO_SOMETHING_NEW"): "an invented name in a fixture string",
    ("tools/test_rename_upstream.py", "SAGUARO_OLD_THING"): "an invented name in a fixture string",
    ("tools/test_rename_upstream.py", "SAGUARO_QFN_NEW_THING"): "an invented name in a fixture string",
    ("tools/test_rename_upstream.py", "SAGUARO_DS4_SLOT_KEEP"):
        "fixture text; the read is src/ds4/ds4_main.cpp:1058",
    ("tools/test_rename_upstream.py", "SAGUARO_DS4_PROMPT_SKIP"):
        "fixture text; the reads are src/ds4/ds4_model.cu:24657, ds4_main.cpp:5509",
    ("tools/test_rename_upstream.py", "SAGUARO_BENCH_LOCK_OK"):
        "an assertion against the real name; the read is tools/maya_bench.py:593",
    ("bench/card-1310/test_card1310.py", "SAGUARO_A"):
        "a stand-in row switch in the card-table tests' fixture rows (:578-604); exists nowhere else",
    ("bench/card-1310/test_card1310.py", "SAGUARO_B"):
        "a stand-in row switch / cross partner in the fixture rows (:578-604); exists nowhere else",
    ("bench/card-1310/test_card1310.py", "SAGUARO_X"):
        "a stand-in no-row cross partner in a fixture row (:600-603); exists nowhere else",
    ("tools/test_check_env_ban.py", "SAGUARO_OTHER_NEW"):
        "the ban tool's own test feeds the scanner a fixture source with it (:118-121); invented",
    ("tools/card_tests/test_port_batch.py", "SAGUARO_ONE"):
        "an invented name in a C++ fixture source string (:143-147); exists nowhere else",
    ("tools/card_tests/test_port_batch.py", "SAGUARO_SLOT_DIR"):
        "an invented name in a C++ fixture source string (:155-160, the test asserts a _DIR setenv is not a "
        "toggle); the real names are family-specific (SAGUARO_DS4_SLOT_DIR etc.)",
    ("tests/env_switch_test.cpp", "SAGUARO_TEST_ENV_SWITCH"):
        "the mechanism test's own name: set() then env_switch() reads it back (:50-60); exists nowhere else",
    ("tests/env_switch_test.cpp", "SAGUARO_TEST_ENV_SWITCH_NEVER_SET"):
        "the mechanism test's never-set name (:61-64); exists nowhere else",
}

# --- Python shapes ------------------------------------------------------------------------------
PY_CONST_ASSIGN = re.compile(r'^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*"(SAGUARO_[A-Za-z0-9_]+)"')
# a constant used in a read: environ.get(NAME) / environ[NAME] / getenv(NAME) / any dict .get(NAME)
# (the last shape is hipblaslt_tuning.py:185's source.get(ENGINE_VAR) - a run config's "env" block read)
PY_CONST_USE = re.compile(r'(?:environ\.get|environ\[|getenv|[A-Za-z_][A-Za-z0-9_]*\.get)\s*\(?\s*([A-Za-z_][A-Za-z0-9_]*)')
# P4: a call whose name contains "env" (the tree's reader convention, as C++'s R4) with the name as its
# first argument: _env_int("SAGUARO_X", d), _env_float(...) - models/fake/saguaro_fake.py and others
PY_ENV_HELPER = re.compile(r'\b[A-Za-z_][A-Za-z0-9_]*[Ee]nv[A-Za-z0-9_]*\s*\(\s*["\'](SAGUARO_[A-Za-z0-9_]+)["\']')
# the setenv family, checked before P4: a C++ fixture source string inside a Python test (setenv is a
# writer whatever its name contains, as on the C++ side)
PY_CPP_WRITE_HELPER = re.compile(
    r'\b(?:setenv|_putenv_s|unsetenv|put_env|unset_env|SETENV|test_setenv)\s*\(\s*["\'](SAGUARO_[A-Za-z0-9_]+)["\']')
# a dict key: "SAGUARO_X":  (the brace may be on a line before - a multi-line dict's entries)
PY_DICT_KEY = re.compile(r'["\'](SAGUARO_[A-Za-z0-9_]+)["\']\s*:')
PY_DICT_VALUE = re.compile(r':\s*["\'](SAGUARO_[A-Za-z0-9_]+)["\']')
PY_ENV_ASSIGN = re.compile(r'\[\s*["\'](SAGUARO_[A-Za-z0-9_]+)["\']\s*\]\s*=(?!=)')
PY_SUBSCRIPT = re.compile(r'\[\s*["\'](SAGUARO_[A-Za-z0-9_]+)["\']\s*\]')
PY_MEMBERSHIP = re.compile(r'["\'](SAGUARO_[A-Za-z0-9_]+)["\']\s+(?:not\s+)?in\s+')
# a config env dict's write/read: the setup sets a key (setdefault/assign/pop) or reads the run config's
# env block (any other dict's .get - os.environ's own .get is a py-shape read, checked first)
PY_ENV_SETDEFAULT = re.compile(r'\.setdefault\s*\(\s*["\'](SAGUARO_[A-Za-z0-9_]+)["\']')
PY_ENV_POP = re.compile(r'\.pop\s*\(\s*["\'](SAGUARO_[A-Za-z0-9_]+)["\']')
PY_CONFIG_GET = re.compile(r'\.\s*get\s*\(\s*["\'](SAGUARO_[A-Za-z0-9_]+)["\']')
PY_VALUE_COMPARE = re.compile(r'(?:==|!=)\s*["\'](SAGUARO_[A-Za-z0-9_]+)["\']')   # as C++'s value-compare
PY_STARTSWITH = re.compile(r'\.startswith\s*\(\s*["\'](SAGUARO_[A-Za-z0-9_]+)["\']')
# a bare member of a tuple/list/argument list: the first after an opening bracket with a comma after it,
# the rest between a comma and a comma or a closing bracket.  A whole line of two-or-more bare members is
# a seq line (a name table's continuation).  A reader call's first argument is checked by the shapes above.
PY_SEQ_A = re.compile(r'[\(\[\{]\s*["\'](SAGUARO_[A-Za-z0-9_]+)["\']\s*,')
PY_SEQ_B = re.compile(r',\s*["\'](SAGUARO_[A-Za-z0-9_]+)["\']\s*(?=[,)\]}])')
PY_SEQ_LINE = re.compile(r'^[\(\[\{]?(?:["\'](SAGUARO_[A-Za-z0-9_]+)["\']\s*,\s*)+'
                         r'["\'](SAGUARO_[A-Za-z0-9_]+)["\']\s*[\)\]}]?,?\s*$')
# a lone single-member continuation line of a multi-line table: `    "SAGUARO_X")` - never a read shape
# (a read needs a call on the line), so a bare literal alone on its line is a table member
PY_SEQ_SINGLE = re.compile(r'^["\'](SAGUARO_[A-Za-z0-9_]+)["\']\s*[,\)\]\}]?\s*$')
# a multi-name constant assignment: A, B = "SAGUARO_X", "SAGUARO_Y" (tools/calibrate_glm.py:84)
PY_MULTI_ASSIGN = re.compile(r'^\s*((?:[A-Za-z_][A-Za-z0-9_]*\s*,\s*)+[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$')
PY_MS_SHAPES = (
    re.compile(r'\bgetenv\s*\(\s*"(MAYA_[A-Za-z0-9_]+|STRATA_[A-Za-z0-9_]+)"'),
    re.compile(r'\benviron\.get\s*\(\s*"(MAYA_[A-Za-z0-9_]+|STRATA_[A-Za-z0-9_]+)"'),
)
# P7, the built-name table: the comprehension builds SAGUARO_<KEY> from the bare keys ({"SAGUARO_" +
# k.upper(): v for k in KEYS} / {"SAGUARO_" + k: v for k in ("A", "B")}); the table constant is the
# assignment whose value carries it (settings_schema.py's DEAD_SWITCHES, multi-line with ** merges)
PY_BUILT_COMP = re.compile(
    r'\{\s*"SAGUARO_"\s*\+\s*(\w+)\s*(\.upper\(\))?\s*:\s*[^{}]*?\bfor\s+\1\s+in\s+(\w+|\()')
PY_ASSIGN_HEAD = re.compile(r'^([A-Za-z_]\w*)\s*=\s*', re.M)


def _is_test_file(rel: str) -> bool:
    parts = rel.split("/")
    return ("tests" in parts or "bench" in parts
            or parts[-1].startswith("test_") or parts[-1].endswith("_test.py"))


def _bracket_body(text: str, open_at: int):
    """The text between the bracket at open_at and its match (string-aware), else None."""
    depth, quote, k, n = 0, None, open_at, len(text)
    while k < n:
        c = text[k]
        if quote:
            if c == "\\":
                k += 2
                continue
            if c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                return text[open_at + 1:k]
        k += 1
    return None


def _bare_key_members(body: str):
    """A tuple/list body's members as bare keys (a name table's keys), else None: no nested bracket and
    every quoted string a plain identifier - a bare-key table, not arbitrary code."""
    if any(c in body for c in "()[]{}"):
        return None
    members = [m.group(1) if m.group(1) is not None else m.group(2)
               for m in re.finditer(r'"([^"]*)"|\'([^\']*)\'', body)]
    if not members or not all(re.fullmatch(r'[A-Za-z_]\w*', m) for m in members):
        return None
    return members


def _built_tables(text: str) -> dict:
    """{table constant: (built SAGUARO_ names, definition line)} - P7: the assignments whose value
    carries a built-name comprehension ({"SAGUARO_" + k[.upper()]: v for k in SRC}, SRC a bare-key
    tuple constant of the file or an inline tuple).  The file's bare-key tuple constants first
    (settings_schema.py's CONVERTED_1311); a comprehension over an unknown constant yields nothing."""
    bare = {}
    for m in PY_ASSIGN_HEAD.finditer(text):
        j = m.end()
        while j < len(text) and text[j] in " \t":
            j += 1
        if j >= len(text) or text[j] not in "([":
            continue
        members = _bare_key_members(_bracket_body(text, j) or "")
        if members:
            bare[m.group(1)] = members
    out = {}
    for m in PY_ASSIGN_HEAD.finditer(text):
        j = m.end()
        while j < len(text) and text[j] in " \t":
            j += 1
        if j >= len(text) or text[j] != "{":
            continue
        body = _bracket_body(text, j)
        if not body:
            continue
        names = set()
        for cm in PY_BUILT_COMP.finditer(body):
            if cm.group(3) == "(":
                members = _bare_key_members(_bracket_body(body, cm.start(3)) or "")
            else:
                members = bare.get(cm.group(3))
            if not members:
                continue
            names |= {"SAGUARO_" + (k.upper() if cm.group(2) else k) for k in members}
        if names:
            out[m.group(1)] = (sorted(names), text.count("\n", 0, m.start()) + 1)
    return out


class Occ:
    """One literal occurrence: file, line, name, kind (read/write/nonread/unclassified), shape, note."""

    __slots__ = ("file", "line", "name", "kind", "shape", "note", "prefix")

    def __init__(self, file, line, name, kind, shape, note=""):
        self.file, self.line, self.name = file, line, name
        self.kind, self.shape, self.note = kind, shape, note
        self.prefix = "SAGUARO_" if name.startswith("SAGUARO_") else name.split("_")[0] + "_"

    def __repr__(self):
        return f"{self.file}:{self.line} {self.name} [{self.kind}/{self.shape}]"


def _strip_comments(line: str, py: bool = False) -> str:
    """The line without its comment (string-aware); a quote state carries across lines for /* */ (C++ only)."""
    out, i, n = [], 0, len(line)
    quote = None
    while i < n:
        ch = line[i]
        if quote:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(line[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in "\"'":
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and line[i + 1] == "/":
            break
        if py and ch == "#":
            break
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_cpp_comments(line: str, in_block: bool):
    """(clean line, in_block_after): /* */ blocks and trailing // comments stripped in one string-aware
    pass, so a /* inside a // comment (a *.metal / *.hpp glob) or inside a string literal opens no block
    - the old two-step pass stripped /* */ first and swallowed every following line of such a file."""
    out, i, n, quote = [], 0, len(line), None
    if in_block:
        end = line.find("*/")
        if end == -1:
            return "", True
        i, in_block = end + 2, False
    while i < n:
        ch = line[i]
        if quote:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(line[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in "\"'":
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and line[i + 1] == "*":
            end = line.find("*/", i + 2)
            if end == -1:
                return "".join(out), True
            out.append(" ")
            i = end + 2
            continue
        if ch == "/" and i + 1 < n and line[i + 1] == "/":
            break
        out.append(ch)
        i += 1
    return "".join(out), False


def _cpp_sites(root: Path):
    """Yield (relpath, lineno, clean_line) for every C++ file of the trees, comments stripped."""
    for tree in CPP_TREES:
        for p in sorted((root / tree).rglob("*")):
            if p.suffix not in CPP_EXT or not p.is_file() or "third_party" in p.relative_to(root).parts:
                continue
            rel = str(p.relative_to(root))
            in_block = False
            for i, raw in enumerate(p.read_text(errors="replace").splitlines(), 1):
                line, in_block = _strip_cpp_comments(raw, in_block)
                if line.strip():
                    yield rel, i, line


def _classify_cpp_line(rel: str, lineno: int, line: str, in_list: bool = False, in_nv_rows: bool = False):
    """Classify every SAGUARO_*/MAYA_*/STRATA_* literal occurrence on one clean C++ line.  Order: the
    indirect-read ledger, the write shapes, then the read shapes, then the non-read shapes, then the
    string-list and the nonread ledger - a read at any line of a file is a read whatever the ledger says
    about its messages.  Returns (occurrences, in_list_after)."""
    occs = []
    list_line = LIST_START.search(line)
    for m in LIT.finditer(line):
        name, pos = m.group(1), m.start()
        kind, shape, note = None, None, ""
        if (rel, name) in SYNTHETIC:
            kind, shape, note = "nonread", "synthetic", SYNTHETIC[(rel, name)]
        elif (rel, name) in INDIRECT_READS:
            kind, shape, note = "read", "indirect", INDIRECT_READS[(rel, name)]
        elif _shape_covers(CPP_WRITES, line, pos):
            kind, shape = "write", "setenv-family"
        else:
            for sname, rx in CPP_READS:
                if _shape_covers(rx, line, pos):
                    kind, shape = "read", sname
                    break
            if kind is None:
                head = CALL_HEAD_TAIL.search(line, 0, pos)
                if head and "env" in head.group(1).lower():
                    kind, shape = "read", "env-helper"
            if kind is None and rel == "include/saguaro/config/arch_rows_generated.hpp" \
                    and _shape_covers(ARCH_ROW, line, pos):
                if in_nv_rows:
                    kind, shape = "read", "arch-row-off-switch"
                    note = ("kQfnNvRows' off_switch: nv_default_env reads it by name through "
                            "off(row->off_switch) (nv_defaults.cpp:40)")
                else:
                    kind, shape = "nonread", "arch-row-off-switch"
                    note = ("a generated row's off_switch field, descriptive only: its literal getenv "
                            "reads in the row's lookup (arch_defaults.cpp / ds4_arch_defaults.cpp)")
            if kind is None:
                for sname, rx in CPP_NONREAD:
                    if _shape_covers(rx, line, pos):
                        kind, shape = "nonread", sname
                        break
            if kind is None and (in_list or list_line):
                kind, shape = "nonread", "string-list"
                note = "a test's name list, looped over unset/put (the ledger or the loop body says which)"
            if kind is None and _shape_covers(CPP_TABLE, line, pos):
                kind, shape = "nonread", "table-pair"
                if rel in TABLE_FILES:
                    note = "an arch-defaults table row: the engine injects it as env per arch"
            if kind is None and (rel, name) in NONREADS:
                kind, shape, note = "nonread", "ledger", NONREADS[(rel, name)]
        occs.append(Occ(rel, lineno, name, kind or "unclassified", shape or "", note))
    for m in LIT_MS.finditer(line):
        name = m.group(1)
        kind, shape, note = None, None, ""
        if (rel, name) in MS_NONREADS:   # the ledger first: a fixture string's getenv is no read
            kind, shape, note = "nonread", "ledger", MS_NONREADS[(rel, name)]
        elif re.search(r'\bgetenv\s*\(\s*"' + re.escape(name) + '"', line):
            kind, shape = "read", "getenv"
        occs.append(Occ(rel, lineno, name, kind or "unclassified", shape or "", note))
    if in_list:
        in_list = not LIST_END.search(line)
    elif LIST_START.search(line) and not LIST_END.search(line):
        in_list = True
    return occs, in_list


def _shape_covers(rx, line: str, lit_pos: int) -> bool:
    """Does this regex match a call whose name literal is at lit_pos (this occurrence, not another on the
    line)?  The C++ shapes capture the name after SAGUARO_ (group(1) is the short name)."""
    for mm in rx.finditer(line):
        short = next((g for g in mm.groups() if g), None)   # CPP_WRITES' two alternatives: group 1 or 2
        if not short:
            continue
        idx = line.find('"' + "SAGUARO_" + short + '"', mm.start())
        if idx != -1 and idx == lit_pos:
            return True
    return False


def scan_cpp(root: Path = ROOT) -> list:
    occs = []
    prev_rel, in_list, in_nv_rows = None, False, False
    for rel, lineno, line in _cpp_sites(root):
        if rel != prev_rel:
            prev_rel, in_list, in_nv_rows = rel, False, False
        if "kQfnNvRows" in line:
            in_nv_rows = True
        occs_line, in_list = _classify_cpp_line(rel, lineno, line, in_list, in_nv_rows)
        if in_nv_rows and line.strip() == "};":
            in_nv_rows = False
        occs.extend(occs_line)
        # R1/R7: the prefix builders - a short name, the read is SAGUARO_<X> (clean line: a commented-out
        # call is not a read).  A match whose name already carries the prefix is the literal scan's.
        for m in SAGUARO_ENV_SHORT.finditer(line):
            if not m.group(1).startswith("SAGUARO_"):
                occs.append(Occ(rel, lineno, "SAGUARO_" + m.group(1), "read", "saguaro_env"))
        mm3_file = rel.startswith("src/mm3/")
        for m in MM3_ENV.finditer(line):
            short = m.group(1)
            if short.startswith("SAGUARO_"):
                continue
            if mm3_file or m.group(0).startswith("mm3::"):
                occs.append(Occ(rel, lineno, "SAGUARO_" + short, "read", "mm3-env"))
        # R8: the short-name builders, and the for-k loops over a short-name list
        for b_rel, _head, prefix, rx, note in CPP_SHORT_BUILDERS:
            if rel != b_rel:
                continue
            for m in rx.finditer(line):
                arg = m.group(m.lastindex)   # the guard group or none, the name is the last group
                if not arg.startswith("SAGUARO_"):
                    occs.append(Occ(rel, lineno, prefix + arg, "read", "short-builder", note))
        for l_rel, trigger, names, note in SHORT_LOOPS:
            if rel == l_rel and "for (" in line and '"' + trigger + '"' in line:
                for n in names:
                    occs.append(Occ(rel, lineno, "SAGUARO_" + n, "read", "short-loop", note))
        # R9: upper_name("dirty_cap_mb") in settings_file.hpp builds and getenv's SAGUARO_DIRTY_CAP_MB
        if rel == "engines/qfn/include/saguaro_qfn/core/settings_file.hpp":
            for m in UPPER_NAME.finditer(line):
                occs.append(Occ(rel, lineno, "SAGUARO_" + m.group(1).upper(), "read", "upper-name",
                                "upper_name builds the SAGUARO_ name (settings_file.hpp:120-125), "
                                "getenv'd through the built name in legacy_env_settings"))
    return occs


def scan_py(root: Path = ROOT):
    """(occurrences, constant-indirection reads). P2: NAME = "SAGUARO_X" read through in the same file."""
    occs = []
    for p in C._py_files(root):
        rel = str(p.relative_to(root))
        if rel in EXCLUDED_SCAN:
            continue
        text = p.read_text(errors="replace")
        lines = text.splitlines()
        consts = {}   # constant name -> SAGUARO name, for the reads-below check
        for i, raw in enumerate(lines, 1):
            clean = _strip_comments(raw, py=True)
            m = PY_CONST_ASSIGN.match(clean)
            if m:
                consts[m.group(1)] = (m.group(2), i)
                continue
            mm = PY_MULTI_ASSIGN.match(clean)
            if mm:   # A, B = "SAGUARO_X", "SAGUARO_Y": zip the names to the literals in order
                lits = [x.group(1) for x in LIT_PY.finditer(mm.group(2))]
                for cn, ln in zip([x.strip() for x in mm.group(1).split(",")], lits):
                    consts[cn] = (ln, i)
        used = set()
        for i, raw in enumerate(lines, 1):
            for m in PY_CONST_USE.finditer(raw):
                used.add(m.group(1))
        # P7: the built-name tables the loops below read through environ.get/env.get/getenv (a name the
        # warning loop reads when set is a name the tree reads); the SYNTHETIC ledger first, as everywhere
        built = _built_tables(text)
        for tbl, (bnames, defline) in built.items():
            for i, raw in enumerate(lines, 1):
                line = _strip_comments(raw, py=True)
                if tbl not in line:
                    continue
                for lm in re.finditer(r'\bfor\s+(\w+)\s+in\s+' + re.escape(tbl) + r'\b', line):
                    var = re.escape(lm.group(1))
                    if not re.search(r'(?:environ|\w*env\w*)\.get\s*\(\s*' + var + r'\b'
                                     r'|\bgetenv\s*\(\s*' + var + r'\b', line):
                        continue
                    for bname in bnames:
                        if (rel, bname) in SYNTHETIC:
                            occs.append(Occ(rel, i, bname, "nonread", "synthetic", SYNTHETIC[(rel, bname)]))
                            continue
                        occs.append(Occ(rel, i, bname, "read", "built-table",
                                        f"{tbl} (built at :{defline})'s loop reads it through "
                                        f"environ/getenv - the comprehension builds SAGUARO_<KEY> from the "
                                        f"table's bare keys, and a name the loop warns about when set is a "
                                        f"name the tree reads"))
        for i, raw in enumerate(lines, 1):
            line = _strip_comments(raw, py=True)
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            multi = {}   # a multi-name constant assignment's literal position -> constant name
            mm2 = PY_MULTI_ASSIGN.match(line)
            if mm2:
                names2 = [x.strip() for x in mm2.group(1).split(",")]
                lits = [(lm.start() + mm2.start(2) + 1, lm.group(1)) for lm in LIT_PY.finditer(mm2.group(2))]
                if len(lits) == len(names2):   # only a clean positional zip; anything else stays unclassified
                    multi = dict(zip([p[0] for p in lits], [n for n in names2[:len(lits)]]))
            for m in LIT_PY.finditer(line):
                name, npos = m.group(1), m.start() + 1
                kind, shape, note = None, None, ""
                if (rel, name) in SYNTHETIC:
                    kind, shape, note = "nonread", "synthetic", SYNTHETIC[(rel, name)]
                elif (rel, name) in INDIRECT_READS:
                    kind, shape, note = "read", "indirect", INDIRECT_READS[(rel, name)]
                elif _py_shape_covers(C.PY_READS, line, m.start(), name):
                    kind, shape = "read", "py-shape"
                elif _covers_full(PY_CPP_WRITE_HELPER, line, npos):
                    kind, shape = "write", "setenv-family"
                    note = "a C++ fixture source string inside a test: setenv sets, it is no read"
                elif _covers_full(PY_ENV_HELPER, line, npos):
                    kind, shape = "read", "py-env-helper"
                elif (rel, name) in (("engines/qfn/strata_control/private_files.py", n)
                                     for n in ("SAGUARO_HOME", "SAGUARO_PROFILE_DIR", "SAGUARO_INSTALL_DIR",
                                               "SAGUARO_RUNTIME_DIR", "SAGUARO_STATE_DIR")):
                    kind, shape = "read", "indirect"
                    note = ("the user-root loop reads it through os.environ.get(key) "
                            "(private_files.py:417-421 and :513-517)")
                else:
                    cm = PY_CONST_ASSIGN.match(line)
                    if cm and cm.group(2) == name:
                        if cm.group(1) in used:
                            kind, shape = "read", "py-constant"
                            note = f"the constant {cm.group(1)} is read through environ/getenv in this file"
                        else:
                            kind, shape = "nonread", "const-unused"
                            note = f"the constant {cm.group(1)} is not read through environ/getenv in this file"
                    elif npos in multi:
                        cn = multi[npos]
                        if cn in used:
                            kind, shape = "read", "py-constant"
                            note = f"the constant {cn} is read through environ/getenv in this file"
                        else:
                            kind, shape = "nonread", "const-unused"
                            note = f"the constant {cn} is not read through environ/getenv in this file"
                    elif _covers_full(PY_ENV_SETDEFAULT, line, npos):
                        kind, shape = "write", "env-dict-setdefault"
                        note = "the setup sets the key in the run config's env block"
                    elif _covers_full(PY_ENV_POP, line, npos):
                        kind, shape = "write", "env-dict-pop"
                        note = "the setup drops the key from the run config's env block"
                    elif _covers_full(PY_ENV_ASSIGN, line, npos):
                        kind, shape = "write", "env-dict-assign"
                    elif _covers_full(PY_MEMBERSHIP, line, npos):
                        mm = next(x for x in PY_MEMBERSHIP.finditer(line) if x.start(1) == npos)
                        if re.match(r"os\.environ\b", line[mm.end():]):
                            kind, shape = "read", "py-membership"
                        else:
                            kind, shape = "nonread", "membership"
                            note = "a membership check on a config's env dict, not on os.environ"
                    elif _covers_full(PY_SUBSCRIPT, line, npos):
                        kind, shape = "nonread", "dict-subscript"
                        note = "a subscript of a dict the code holds (os.environ's would be a py-shape read)"
                    elif _covers_full(PY_CONFIG_GET, line, npos):
                        kind, shape = "read", "config-get"
                        note = ("a read of the run config's env block (the house convention: "
                                "tools/check_env_ban.py's env.get shape)")
                    elif _covers_full(PY_VALUE_COMPARE, line, npos):
                        kind, shape = "nonread", "value-compare"
                        note = "a == / != comparison against the name, not a read (as C++'s value-compare)"
                    elif _covers_full(PY_DICT_KEY, line, npos):
                        kind, shape = "nonread", "dict-key"
                    elif _covers_full(PY_DICT_VALUE, line, npos):
                        kind, shape = "nonread", "dict-value"
                    elif PY_SEQ_LINE.match(line.strip()):
                        kind, shape = "nonread", "string-seq"
                        note = "a name table's continuation line: bare members of a tuple/list literal"
                    elif _covers_full(PY_SEQ_A, line, npos) or _covers_full(PY_SEQ_B, line, npos):
                        kind, shape = "nonread", "string-seq"
                        note = "a bare member of a tuple/list/argument list (a name table the code loops over)"
                    elif PY_SEQ_SINGLE.match(line.strip()):
                        kind, shape = "nonread", "string-seq"
                        note = "a lone single-member continuation line of a tuple/list name table"
                    elif _covers_full(PY_STARTSWITH, line, npos):
                        kind, shape = "nonread", "startswith"
                        note = "a startswith() prefix check, not a read of the name"
                    elif _is_test_file(rel):
                        kind, shape = "nonread", "test-data"
                        note = "a test or bench file's name table or fixture string"
                    elif (rel, name) in NONREADS:
                        kind, shape, note = "nonread", "ledger", NONREADS[(rel, name)]
                occs.append(Occ(rel, i, name, kind or "unclassified", shape or "", note))
            for m in LIT_MS.finditer(line):
                name = m.group(1)
                kind, shape, note = None, None, ""
                if (rel, name) in MS_NONREADS:   # the ledger first: a fixture string's getenv is no read
                    kind, shape, note = "nonread", "ledger", MS_NONREADS[(rel, name)]
                elif any(rx.search(line) for rx in PY_MS_SHAPES):
                    kind, shape = "read", "py-shape"
                elif "re.compile(" in line[:m.start()]:
                    kind, shape = "nonread", "regex-pattern"
                    note = "an old-prefix name inside a re.compile pattern (rename-rule data), not an env read"
                elif re.search(r'\.\s*get\s*\(\s*["\']' + re.escape(name) + r'["\']', line) \
                        and not re.search(r'\benviron\s*\.\s*get\s*\(', line):
                    kind, shape = "nonread", "dict-get"
                    note = "a .get() on a dict other than os.environ (a CMake cache, not env)"
                elif _is_test_file(rel):
                    kind, shape = "nonread", "test-data"
                    note = "a test or bench file's fixture string (a read here would be a shape above)"
                occs.append(Occ(rel, i, name, kind or "unclassified", shape or "", note))
    return occs


def _covers_full(rx, line: str, npos: int) -> bool:
    """Does this regex match with its name group (the full SAGUARO_* name) starting at npos - this
    occurrence's name inside its quotes (this occurrence, not another on the line)?"""
    return any(mm.start(1) == npos for mm in rx.finditer(line))


def _py_shape_covers(py_reads, line: str, pos: int, name: str) -> bool:
    for rx, bracket in py_reads:
        for mm in rx.finditer(line):
            if mm.start(1) != pos + 1:
                continue
            if bracket and C.ASSIGN_TAIL.match(line[mm.end():]):
                continue   # an assignment sets, it is no read
            return True
    return False


def read_names(occs) -> dict:
    """{name: [occurrences classified read]} - the set names.csv must carry."""
    out = {}
    for o in occs:
        if o.kind == "read":
            out.setdefault(o.name, []).append(o)
    return out


def unique_sites(occs):
    """Occurrences sorted by (file, line), each site listed once: a line that reads one name twice (two
    getenv calls on one line) is one site in the lists (NITS-141 p6-names-classify 2)."""
    out, seen = [], set()
    for o in sorted(occs, key=lambda o: (o.file, o.line)):
        if (o.file, o.line) not in seen:
            seen.add((o.file, o.line))
            out.append(o)
    return out


def configs_setting(root: Path = ROOT) -> dict:
    """{name: [config files]} - the repo configs' "env" blocks (item 1's "the configs that set each")."""
    out = {}
    for p in sorted((root / "configs").glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        env = data.get("env") if isinstance(data, dict) else None
        if not isinstance(env, dict):
            continue
        for k in env:
            out.setdefault(str(k), []).append(f"configs/{p.name}")
    return out


def write_inventory(occs, path: Path) -> int:
    """scratch/names_inventory.tsv: one row per read name - every read site (file:line) and the configs that
    set it (their "env" block).  Item 2's config/names.csv builds on this."""
    reads = read_names(occs)
    cfgs = configs_setting()
    lines = ["name\treads\tconfigs"]
    for name in sorted(reads):
        sites = ";".join(f"{o.file}:{o.line}" for o in unique_sites(reads[name]))
        lines.append(f"{name}\t{sites}\t{';'.join(cfgs.get(name, []))}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(reads)


# --- item 2: config/names.csv ------------------------------------------------------------------------------
#
# The columns (PLAN-p6-names-classify item 2): name, where read (file:line per read site), default,
# what it does (one line), class.  Plus the DEAD names, which are read nowhere and so carry no site.
#
#   default   the code's own literal where the read site's call carries one (the second argument of
#             env_num/env_int/store_env/el_env_mb/envi/os.getenv(..., d)/.get(..., d) - extracted from
#             the first read site's line), else docs/SETTINGS.md's documented default, else "unset"
#             (no literal default at the read site; the code's own fallback is in the does text).
#             Never guessed.
#   does      docs/SETTINGS.md's table description when the name is documented, else the read site's
#             own comment (the same-line trailing comment, else the comment block above it), else
#             "undocumented".  Capped at 240 characters, one line.
#   class     DEAD (the reviewed ledger below), BEHAVIOUR-CHANGING-DELETE (the reviewed ledger below),
#             KEEP-SETTING (a repo config's env block sets it, or a path/dir/file/key/template token),
#             DEBUG (a dev-only token segment - TRACE/PROF/DUMP/VERBOSE/STATS/CHECK/VERIFY/LOGIT/BENCH/
#             CALIB/GOLDEN/PARITY/TEST/DEBUG/LOG/LOGS/NSYS - or read only from tools/, bench/ and
#             tests), TUNING (the rest).  The last four in that order (DEAD is a separate ledger: read
#             nowhere, written as its own rows); the config-set check comes before the tokens,
#             so a config's own knob stays a setting even when its name carries a debug token.

DOC_ROW = re.compile(r'^\|\s*`(SAGUARO_[A-Za-z0-9_]+)`\s*\|([^|]*)\|(.*)\|\s*$', re.M)

# DEAD, verified by hand: documented or set, and read nowhere.  1.4 deleted all nine (p6-delete-names, per
# ref/DELETIONS-FOR-KEN.md): the rows whose names died with them are gone from docs/SETTINGS.md and
# serve/server.py's DELETED_ENV_NAMES names each once at load.  SAGUARO_OFFLINE's two writes (offline.py's
# OFFLINE_ENV, serve/qfn_engine.py's ImportError fallback) went with them.  p7-glm-port-1 added
# SAGUARO_GLM_BESIDE_STREAM (the plan's deletion: ref/ARCH-saguaro.md 19, only 'on' remains).  The
# names-scanner-141's pass added more whose reads were removed in later refactors (the verify_method
# table, the solo-session deletion, the takeover deletion, one name gone with no trace - each entry's
# reason cites the evidence).  names-union-141 took two of those out again - SAGUARO_RAM_PRESSURE and
# SAGUARO_VRAM_GIVEWAY are members of settings_schema.py's DEAD_SWITCHES built-name table, which the
# P7 kind reads at the dead-switch warning loop (settings_schema.py:684): "read nowhere" no longer
# holds, and the ledger's own rule is read nowhere.  The ledger stays: a name here the tree reads
# again is a review (tools/names_check.py fails on it), and the CSV carries these rows until then.
DEAD_NAMES = {
    "SAGUARO_ADMIT_MERGE_FIRST":
        "read nowhere - gone with the main context's admission (PLAN-p3-delete-solo-session; "
        "generate.cpp:27283-27285: merge_at is the constant -1); only comment mentions remain",
    "SAGUARO_ALLOWED_HOSTS":
        "read nowhere - deleted in 1.4; the SETTINGS.md row is gone, serve/server.py's DELETED_ENV_NAMES names it",
    "SAGUARO_DROP_CACHE_ON_EXIT":
        "read nowhere - deleted in 1.4; the stale hint (engines/qfn/src/core/expert_source.cpp's page_cache_hint) "
        "and its test's substring check were fixed with it, the SETTINGS.md row is gone",
    "SAGUARO_GLM_BESIDE_STREAM":
        "read nowhere - deleted in p7-glm-port-1 as the plan says (ref/ARCH-saguaro.md 19: only 'on' remains, "
        "read-beside is the host's decision via the ModelSpec's caps.read_beside); the engine's gate "
        "(prefill_beside_ok) admits every part now, the SETTINGS.md row is gone, serve/server.py's "
        "DELETED_ENV_NAMES names it",
    "SAGUARO_KEEP_EMPTY_TURNS":
        "read nowhere - deleted in 1.4; the SETTINGS.md row is gone, serve/server.py's DELETED_ENV_NAMES names it",
    "SAGUARO_NO_PRESET":
        "read nowhere - deleted in 1.4; the SETTINGS.md and TUNING.md rows are gone (no tuning worker in this "
        "tree sets it), serve/server.py's DELETED_ENV_NAMES names it",
    "SAGUARO_OFFLINE":
        "set and read nowhere - deleted in 1.4 as a setting; its SETTINGS.md row is gone, DELETED_ENV_NAMES "
        "names it, and its two writes (offline.py's OFFLINE_ENV, serve/qfn_engine.py's ImportError fallback) "
        "went with it",
    "SAGUARO_SLOT_ADMIT_GAIN":
        "read nowhere - no occurrence of the name or its short form anywhere in the tree; the CSV row "
        "predates its removal",
    "SAGUARO_SLOT_TAKEOVER":
        "read nowhere - the machinery is gone (serve/test_batch_admit_fallback.py:417-431 asserts its "
        "settings are deleted and the engine carries no read); docs/UPGRADING-1.4.md:176",
    "SAGUARO_SLOT_TAKEOVER_BUDGET":
        "read nowhere - no occurrence anywhere in the tree; deleted with SAGUARO_SLOT_TAKEOVER's machinery",
    "SAGUARO_SLOT_TAKEOVER_QUEUE":
        "read nowhere - no occurrence anywhere in the tree; deleted with SAGUARO_SLOT_TAKEOVER's machinery",
    "SAGUARO_SPEC_MIN_TEMP":
        "read nowhere - replaced by the verify_method table (SPEC DRAFT-1: no per-engine switch; "
        "verify_method.hpp:16-17, spec_prob.hpp:13-14); only comment mentions remain",
    "SAGUARO_SPEC_PROB":
        "read nowhere - replaced by the verify_method table (SPEC DRAFT-1); the live switches are "
        "SAGUARO_SPEC_PROB_DT / _GATE (spec_prob.hpp:54/:64); only comment mentions remain",
    "SAGUARO_OWNER_ATTEST_KEY":
        "read nowhere - deleted in 1.4; the SETTINGS.md row is gone, serve/server.py's DELETED_ENV_NAMES names it",
    "SAGUARO_REPLICA_START":
        "read nowhere - deleted in 1.4; the SETTINGS.md and FEATURES.md rows are gone (the \"replicas\" config "
        "key is a separate surface), serve/server.py's DELETED_ENV_NAMES names it",
    "SAGUARO_REPLY_REUSE":
        "read nowhere - deleted in 1.4; the SETTINGS.md and FEATURES.md rows are gone, serve/server.py's "
        "DELETED_ENV_NAMES names it",
    "SAGUARO_TELEMETRY_KEY":
        "read nowhere - deleted in 1.4; the SETTINGS.md row is gone, serve/server.py's DELETED_ENV_NAMES names it",
}

# BEHAVIOUR-CHANGING-DELETE, verified against docs/DIVERGENCE.md: a near-miss the tree itself cites as
# measured-and-not-shipped or pinned-off.  Deleting the read changes behaviour for anyone who sets it -
# Ken reviews each (the REPORT carries the cites).
# 1.4 (p6-delete-names) deleted all four, each pinned as ref/DELETIONS-FOR-KEN.md's after-deletion column
# says: SAGUARO_GLM_KDA_GRAPH (the compiled default: on in CUDA builds unless SAGUARO_GLM_DEFER_CPU, off in
# HIP), SAGUARO_GLM_CPU_PIN (the auto behaviour only, the rest<4 guard stays), SAGUARO_GLM_MULTI_BOUNDARY
# (the literal 32), SAGUARO_SM75_Q8G_ROWS (the literal 2; the g_q8g_rows force path stays).  The ledger is
# empty; a name here whose read is gone fails tools/names_check.py, so a re-added read is a review again.
BCD_NAMES = {}

DEBUG_SEGMENTS = frozenset("TRACE PROF PROFILING DUMP VERBOSE STATS CHECK VERIFY LOGIT BENCH CALIB GOLDEN "
                           "PARITY TEST DEBUG LOG LOGS NSYS".split())
# a user knob's shape: a path, folder, file, key or template name - suffix-based on purpose, so a
# behaviour switch that happens to carry FILE mid-name (MM3_FILE_EVICT) stays a tuning row
KEEP_SUFFIXES = ("_FILE", "_DIR", "_PATH", "_TEMPLATE", "_API_KEY", "_KEY")


def settings_doc(root: Path = ROOT) -> dict:
    """{name: (documented default, description)} - docs/SETTINGS.md's switch-table rows."""
    out = {}
    for m in DOC_ROW.finditer((root / "docs" / "SETTINGS.md").read_text(encoding="utf-8")):
        out.setdefault(m.group(1), (" ".join(m.group(2).split()), " ".join(m.group(3).split())))
    return out


def _tool_site(rel: str) -> bool:
    parts = rel.split("/")
    return ("tools" in parts or "bench" in parts or "tests" in parts
            or parts[-1].startswith("test_") or parts[-1].endswith("_test.py"))


def second_arg_literal(src: str, i: int):
    """The second argument's literal of the call whose opening bracket is the innermost one before the
    name literal at src position i - the code's own default where the helper takes one (env_num("X", 4),
    store_env("X", 1), os.environ.get("X", d), ...).  Same line only; None when there is none or it is
    not a literal.  The bracket scan tracks string literals, so a ) or ( inside one is not a bracket
    (NITS-141 p6-names-classify 6: the old backward count read one and lost the call)."""
    stack, quote, k = [], None, 0
    while k < i:
        c = src[k]
        if quote:
            if c == "\\":
                k += 1
            elif c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c in "([{":
            stack.append(k)
        elif c in ")]}" and stack:
            stack.pop()
        k += 1
    if not stack:
        return None
    j = stack[-1]
    depth, quote, args, start, k, n = 0, None, [], j + 1, j + 1, len(src)
    while k < n:
        c = src[k]
        if quote:
            if c == "\\":
                k += 2
                continue
            if c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            if depth == 0:
                args.append(src[start:k])
                break
            depth -= 1
        elif c == "," and depth == 0:
            args.append(src[start:k])
            start = k + 1
        k += 1
    if len(args) < 2:
        return None
    a2 = args[1].strip()
    if re.fullmatch(r'-?\d+(\.\d+)?([eE][+-]?\d+)?[uUlLfF]*', a2) or re.fullmatch(r'["\'][^"\']*["\']', a2):
        return a2.strip("\"'")
    return None


def one_line(text, cap: int = 240) -> str:
    text = " ".join(str(text).split())
    if len(text) <= cap:
        return text
    cut = text[:cap]
    sp = cut.rfind(" ")
    if sp < cap // 2:
        return cut.rstrip(" ,;") + " ..."
    return cut[:sp].rstrip(" ,;") + " ..."


def _file_lines(rel: str, cache: dict) -> list:
    if rel not in cache:
        cache[rel] = (ROOT / rel).read_text(errors="replace").splitlines()
    return cache[rel]


def _is_comment_line(s: str) -> bool:
    return s.startswith("//") or s.startswith("#") or s.startswith("/*") or s.startswith("*")


def _mentions_name(text: str, name: str) -> bool:
    """Does this comment text talk about the name?  The short name (or the full one), or at least
    max(2, tokens-1) of its distinctive tokens - a comment saying only ADAPT is no ADAPT_LAG's."""
    up = text.upper()
    short = name[len("SAGUARO_"):] if name.startswith("SAGUARO_") else name
    if short in up or name in up:
        return True
    toks = [t for t in short.split("_") if len(t) >= 3]
    return len(toks) >= 2 and sum(1 for t in toks if t in up) >= max(2, len(toks) - 1)


def comment_near(site, cache):
    """The read site's own comment: the same line's trailing // or #, else the nearest comment above it
    (within 20 lines, across code) that mentions the name - the paragraph it starts is what the does
    column carries.  Crude on purpose - it feeds the does column, never a classification."""
    lines = _file_lines(site.file, cache)
    if not 0 < site.line <= len(lines):
        return None
    raw = lines[site.line - 1]
    marker = "#" if site.file.endswith(".py") else "//"
    idx = raw.find(marker)
    if idx != -1:
        t = raw[idx + len(marker):].strip()
        if t:
            return t
    for back in range(1, 21):
        ln = site.line - 1 - back
        if ln < 0:
            break
        s = lines[ln].strip()
        if not _is_comment_line(s):
            continue
        t = s.lstrip("/#* ").strip()
        if t and _mentions_name(t, site.name):
            block = [t]
            up = ln - 1
            count = 0
            while up >= 0 and count < 8:     # the paragraph's start: contiguous comment lines above
                s2 = lines[up].strip()
                if not _is_comment_line(s2):
                    break
                block.append(s2.lstrip("/#* ").strip())
                count += 1
                up -= 1
            return " ".join(reversed(block))
    return None


def extract_default(site, cache):
    """The code's own literal default at the read site: the call's second argument on the site's line,
    else the ternary / null-return the site's variable feeds within the next two lines.  Bounded on
    purpose - a boolean's polarity is not read mechanically, and a wrong default is worse than none:
    everything else stays "unset" and the does text carries the unset behaviour."""
    lines = _file_lines(site.file, cache)
    if not 0 < site.line <= len(lines):
        return None
    raw = lines[site.line - 1]
    src = _strip_comments(raw, py=site.file.endswith(".py"))
    toks = [site.name]
    for p in ("SAGUARO_DS4_", "SAGUARO_"):
        if site.name.startswith(p):
            toks.append(site.name[len(p):])
    for tok in toks:
        for q in ('"', "'"):
            i = src.find(q + tok + q)
            if i != -1:
                a = second_arg_literal(src, i)
                if a:
                    return a
    m = re.search(r'(?:const\s+)?char\s*\*\s*(\w+)\s*=\s*(?:std::)?getenv', src)
    if not m:
        m = re.search(r'if\s*\(\s*(?:const\s+)?char\s*\*\s*(\w+)\s*=\s*(?:std::)?getenv', src)
    if not m:
        return None
    var = re.escape(m.group(1))
    nxt = " ".join(_strip_comments(l, py=site.file.endswith(".py")) for l in lines[site.line:site.line + 2])
    t = re.search(r'\b' + var + r'\b[^;?]*\?[^;]*:\s*(-?\d+(?:\.\d+)?|"[^"]*")', nxt)
    if t:
        return t.group(1).strip('"')
    t = re.search(r'if\s*\(\s*' + var + r'\s*==\s*nullptr\s*\)\s*return\s+(-?\d+(?:\.\d+)?)\s*;', nxt)
    if t:
        return t.group(1)
    return None


def extract_does(name, sites, doc, cache) -> str:
    if name in doc:
        return one_line(doc[name][1])
    for site in sites:
        c = comment_near(site, cache)
        if c:
            return one_line(c)
    return "undocumented"


def classify(name, sites, cfgs) -> str:
    if name in BCD_NAMES:
        return "BEHAVIOUR-CHANGING-DELETE"
    if name in cfgs:
        return "KEEP-SETTING"
    segs = set(name.split("_"))
    if segs & DEBUG_SEGMENTS:
        return "DEBUG"
    if all(_tool_site(o.file) for o in sites):
        return "DEBUG"
    if name.endswith(KEEP_SUFFIXES):
        return "KEEP-SETTING"
    return "TUNING"


def write_csv(occs, path: Path):
    """config/names.csv (item 2): one row per read name, then the DEAD names."""
    reads = read_names(occs)
    cfgs = configs_setting()
    doc = settings_doc()
    cache = {}
    rows = [["name", "where_read", "default", "does", "class"]]
    counts = {}
    for name in sorted(reads):
        sites = unique_sites(reads[name])
        where = ";".join(f"{o.file}:{o.line}" for o in sites)
        documented = doc.get(name)
        # A generated arch-row entry is a table row, not a call: its "second argument" is the
        # name itself, so never extract a default from one - use the documented one.
        dflt = ((None if sites[0].shape == "arch-row-off-switch" else extract_default(sites[0], cache))
                or (documented[0] if documented else None) or "unset")
        does = extract_does(name, sites, doc, cache)
        cls = classify(name, sites, cfgs)
        counts[cls] = counts.get(cls, 0) + 1
        rows.append([name, where, one_line(dflt, 120), does, cls])
    for name in sorted(DEAD_NAMES):
        counts["DEAD"] = counts.get("DEAD", 0) + 1
        rows.append([name, "read nowhere", "-", DEAD_NAMES[name], "DEAD"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    return len(rows) - 1, counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", action="store_true", help="write config/names.csv (item 2)")
    ap.add_argument("--json", default=None, help="write the occurrence ledger here (debugging)")
    a = ap.parse_args(argv)
    occs = scan_cpp(ROOT) + scan_py(ROOT)
    unclassified = [o for o in occs if o.kind == "unclassified"]
    reads = read_names(occs)
    n_names = write_inventory(occs, INVENTORY)
    if a.json:
        Path(a.json).write_text(json.dumps([{"file": o.file, "line": o.line, "name": o.name, "kind": o.kind,
                                             "shape": o.shape, "note": o.note} for o in occs], indent=1))
    print(f"occurrences: {len(occs)}  reads: {sum(1 for o in occs if o.kind == 'read')} sites / "
          f"{n_names} names  writes: {sum(1 for o in occs if o.kind == 'write')}  "
          f"nonreads: {sum(1 for o in occs if o.kind == 'nonread')}  unclassified: {len(unclassified)}")
    print(f"inventory: {n_names} names -> {INVENTORY.relative_to(ROOT)}")
    if a.csv:
        n_rows, counts = write_csv(occs, CSV_PATH)
        print(f"csv: {n_rows} rows -> {CSV_PATH.relative_to(ROOT)}  classes: "
              + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    for o in unclassified:
        print(f"  UNCLASSIFIED {o.file}:{o.line} {o.name} | {o.note}")
    return 1 if unclassified else 0


if __name__ == "__main__":
    raise SystemExit(main())