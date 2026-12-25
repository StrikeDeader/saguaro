"""tools/test_tuning_tomls.py - the tuning/*.toml pins (PLAN-p6-tuning-tomls; ref/PLAN-migration.md
P6 item 2; ARCH 4, 4.1; SPEC CFG-5; DECISIONS D-005, D-001, D-027).

  * the schema check (tools/tuning_schema.py) is clean for all eight families (the plan's list's
    seven plus glimmer, GL0.9's), and tuning/ carries exactly those eight files;
  * the class tree: identical in all eight files (emitted from one data set), the CFG-5 25 classes
    in the spec's order, the documented cut (nv.c61's fp16, CFG-5's own example) and the three
    ARCH 4.1 adjusters - each equal to the compiled generator's data (tools/gen_tuning_table.py);
    and the capability declarations pinned one by one against the sources they cite (dp4a.hpp's
    6.1 note, gfx_arch.hpp's WMMA lists, ARCH 4.1's "sm_100 does not get wgmma_sm90a" and "RDNA4
    does not get wmma_gfx11", ds4's "the indexer's int8 TC needs sm_75+", the tree's Metal and CPU
    kernels);
  * the policy values equal today's compiled defaults: answer_reserve_cells 32768 per family
    (D-001) and recent_s 120.0 (D-027), in every family file AND in the committed compiled header
    (the generator's data and the header's kAnswerReserve / kRecentS);
  * the rows equal today's compiled defaults - RE-DERIVED after PLAN-p6-arch-rows (P6 item 6) moved
    the hand-written tables of engines/qfn/src/core/nv_defaults.cpp, arch_defaults.cpp and
    src/ds4/ds4_arch_defaults.cpp into runtime/tuning/<family>.toml (value for value; the engine's
    lookups now read the generated header, and tools/test_gen_tuning_table.py pins that header
    against tools/gen_tuning_table.py, so runtime rows == compiled defaults is pinned there).
    This test's pin: each family file's [[row]] equals the runtime row(s) its arch names - values
    (ints here, strings there), off switch and class - and the row's `source` citation names the
    family's lookup source file (the cited line ranges are history: the lines the values were moved
    FROM, which the merge replaced).  The one exception the old pin already carried: the gfx1103
    row's off switch (SAGUARO_IGPU_PROMPT_SET) is the enable rule's, still a literal getenv in
    arch_defaults.cpp's igpu_prompt_set_enabled - pinned there.  ds4's three cited tables must be
    empty, as the TOML says, and their off switches are still literal in ds4_arch_defaults.cpp -
    pinned by the branch slices that remain; glm/ik2/hy4/ling/mm3 carry no rows and the tree
    carries no arch-default source for them (their kernel choice is compile-time - nothing to move
    yet);
  * the plan's "No behaviour change": nothing under src/, engines/, serve/ or include/ names a
    tuning/<family>.toml - the engines don't read the files' rows yet - except the kernel
    registry's own two files (PLAN-p6-kernel-registry item 3 wires the class tree on purpose:
    "the engine picks per card from the card's capability class (tuning/*.toml)"; the generated
    header and its test name tuning/qfn.toml as the tree's source, the rows staying unread);

CPU only, no engine, no GPU: python -m unittest tools.test_tuning_tomls -v
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import gen_tuning_table as GT  # noqa: E402
import tuning_schema as TS  # noqa: E402
from test_gen_tuning_table import CFG5_CLASSES, header_pairs, header_scalars  # noqa: E402

# PLAN-p6-tuning-tomls.md's family list - the files that must exist.
PLAN_FAMILIES = ("qfn", "ds4", "glm", "ik2", "hy4", "ling", "mm3")

# GL0.9 (PLAN-gl0-9-tuning.md; DESIGN-glimmer-shared.md's "per-family rows in the registry's
# tuning/*.toml class tree") adds the Muse Glimmer family's file: the same CFG-5 class tree plus
# the pass's rows, keyed by capability class.  Its rows are NOT engine switches (CFG-2: no
# SAGUARO_* knobs) and nothing reads them yet - the same standing as the other families' rows
# until GL1 wires the planner / the registry pick.
GLIMMER_FAMILY = "glimmer"
ALL_TUNING_FILES = PLAN_FAMILIES + (GLIMMER_FAMILY,)

# The families with no arch-default table today (kernel choice is compile-time): no rows, and no
# source for one to have come from.
NO_TABLE_FAMILIES = ("glm", "ik2", "hy4", "ling", "mm3")

PAIR = re.compile(r'\{\s*"(SAGUARO_[A-Z0-9_]+)"\s*,\s*"(-?\d+)"\s*\}')


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def slice_between(text: str, start: str, end: str, what: str) -> str:
    i = text.find(start)
    assert i >= 0, f"the source carries no {what} (marker {start!r}) - it changed shape; re-derive the rows"
    j = text.find(end, i + len(start))
    assert j > i, f"the {what} slice has no end (marker {end!r})"
    return text[i:j]


def pairs_in(text: str) -> dict:
    """The {"SAGUARO_*", "value"} pairs, name -> int (the C++ carries them as strings)."""
    return {m.group(1): int(m.group(2)) for m in PAIR.finditer(text)}


def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def cited_ranges(source: str) -> tuple:
    """("path", [(lo, hi), ...]) from a row's "path:a-b[,c-d]" citation."""
    path, ranges = source.rsplit(":", 1)
    out = []
    for part in ranges.split(","):
        lo, _, hi = part.partition("-")
        out.append((int(lo), int(hi or lo)))
    return path, out


# ---- the rows' compiled home since PLAN-p6-arch-rows (P6 item 6) ----
#
# The hand-written tables the rows cite became rows of runtime/tuning/<family>.toml, value for
# value (arch_rows_equiv.py proved it at the move), and the engine's lookups read the generated
# header instead.  Each family file's arch key maps to the runtime row(s) it equals: one row per
# exact target, the multi-target keys ("gfx1200/gfx1201") one row per target, every one equal to
# the family file's row.

QFN_ROWS = {
    "sm_86": [("nv", ["sm_86"])],
    "sm_75": [("nv", ["sm_75"])],
    "sm_60": [("nv", ["sm_60"])],
    "sm_61": [("nv", ["sm_61"])],
    "gfx1200/gfx1201": [("arch", ["gfx1200"]), ("arch", ["gfx1201"])],
    "gfx1151": [("arch", ["gfx1151"])],
    "gfx1103": [("igpu", ["gfx1103"])],
}

DS4_ROWS = {
    "sm_61": [("cuda", ["sm_61"])],
    "sm_75": [("cuda", ["sm_75"])],
    "gfx1200/gfx1201": [("hip", ["gfx1200"]), ("hip", ["gfx1201"])],
}

# The row's off switch is not always the runtime row's: the integrated prompt set's row carries the
# enable rule's switch (SAGUARO_IGPU_PROMPT_SET, a literal getenv still read in arch_defaults.cpp's
# igpu_prompt_set_enabled), while the runtime igpu rows carry the set's own off switch
# (SAGUARO_IGPU_DEFAULTS).  Pinned in the enable rule, as the old pin had it.
QFN_OFF_SLICES = {
    "gfx1103": ("engines/qfn/src/core/arch_defaults.cpp",
                "bool igpu_prompt_set_enabled", "bool igpu_uma_arena_default",
                "the prompt-set enable rule"),
}

# ds4's off switches are still literal getenvs in the branch slices that remain in
# ds4_arch_defaults.cpp (the rows there are empty), so the old slice pin keeps - re-derived's
# line ranges are the source fields' history, checked as path only below.
DS4_SLICES = {
    "sm_61": ("src/ds4/ds4_arch_defaults.cpp",
              "if (major == 6 && minor == 1)", "major == 7 && minor == 5", "the ds4 sm_61 branch"),
    "sm_75": ("src/ds4/ds4_arch_defaults.cpp",
              "major == 7 && minor == 5", "ds4_default_env(const char* gcn_arch)",
              "the ds4 sm_75 branch"),
    "gfx1200/gfx1201": ("src/ds4/ds4_arch_defaults.cpp",
                        "ds4_default_env(const char* gcn_arch)", "apply_ds4_defaults(int",
                        "the ds4 gfx12 branch"),
}


def runtime_rows(family: str) -> dict:
    """runtime/tuning/<family>.toml's rows as {(lookup, target): row} (one row per exact target)."""
    import tomllib
    data = tomllib.loads((ROOT / "runtime" / "tuning" / f"{family}.toml").read_text(encoding="utf-8"))
    out = {}
    for row in data.get("row", []):
        for target in row["targets"]:
            key = (row["lookup"], target)
            assert key not in out, f"runtime/tuning/{family}.toml carries {key} twice"
            out[key] = row
    return out


def cited_path(row: dict) -> str:
    """The path of a row's "path:lo-hi" source citation."""
    return row["source"].rsplit(":", 1)[0]


class SchemaTests(unittest.TestCase):
    def test_check_all_clean(self):
        for family, problems in TS.check_all().items():
            self.assertEqual(problems, [], f"tuning/{family}.toml: {problems}")

    def test_cli_exit_zero(self):
        self.assertEqual(TS.main([]), 0)

    def test_tuning_dir_holds_the_seven_plus_glimmer(self):
        found = sorted(p.name for p in (ROOT / "tuning").glob("*.toml"))
        self.assertEqual(found, sorted(f"{f}.toml" for f in ALL_TUNING_FILES))

    def test_families_are_a_subset_of_the_compiled_table_s(self):
        # ARCH 17's compiled table carries eight families (ERNIE its own); the plan's item names
        # seven.  The seven must be among the compiled table's (the report flags the eighth).
        # Glimmer is NOT in the compiled table yet - GL1's ModelSpec adds it (ref/PLAN-glimmer.md
        # section 7); its file is the schema + class tree + the tuning pass's rows until then.
        self.assertTrue(set(PLAN_FAMILIES) <= set(GT.FAMILIES))
        self.assertNotIn(GLIMMER_FAMILY, GT.FAMILIES)


class ClassTreeTests(unittest.TestCase):
    def setUp(self):
        self.trees = {f: TS.load(f)["class"] for f in ALL_TUNING_FILES}

    def test_tree_identical_in_all_eight_files(self):
        base = self.trees["qfn"]
        for family, tree in self.trees.items():
            self.assertEqual(tree, base, f"tuning/{family}.toml's class tree drifted from qfn's")

    def test_classes_are_the_cfg5_set_in_order(self):
        ids = [c["id"] for c in self.trees["qfn"]]
        self.assertEqual(ids, list(CFG5_CLASSES))
        self.assertEqual(ids, [cls for cls, _ in GT.ARCH_CLASSES])

    def test_cuts_and_adjusters_match_the_generator(self):
        tree = {c["id"]: c for c in self.trees["qfn"]}
        cuts = tuple((c["id"], f) for c in self.trees["qfn"] for f in c["tuning_cut"])
        self.assertEqual(cuts, GT.ARCH_CUTS)          # (nv.c61, fp16) - CFG-5's example
        adjusters = tuple((c["id"], a) for c in self.trees["qfn"] for a in c["adjusters"])
        self.assertEqual(adjusters, GT.ARCH_ADJUSTERS)  # ARCH 4.1's three

    def test_sm61_cuts_fp16_from_its_parent(self):
        c61 = next(c for c in self.trees["qfn"] if c["id"] == "nv.c61")
        self.assertEqual(c61["tuning_parent"], "nv.c60")
        self.assertEqual(c61["tuning_cut"], ["fp16"])   # CFG-5: sm_61 runs FP16 at 1/64 rate

    def test_arch_specific_only_on_the_a_classes(self):
        spec = sorted(c["id"] for c in self.trees["qfn"] if c["arch_specific"])
        self.assertEqual(spec, ["nv.c100a", "nv.c90a"])  # CFG-5's `a` classes

    def _caps(self, cls_id):
        return next(c for c in self.trees["qfn"] if c["id"] == cls_id)["capabilities"]

    def test_dp4a_from_sm61(self):
        # dp4a.hpp:7 - "__dp4a, a byte-wise dot product, available from 6.1"; sm_60 takes the
        # vmad fallback (dp4a.hpp:11-27), so nv.c60 declares it false and nv.c61 true.
        self.assertFalse(self._caps("nv.c60")["dp4a"])
        self.assertTrue(self._caps("nv.c61")["dp4a"])

    def test_int8_tc_needs_sm75(self):
        # ds4_arch_defaults.cpp:38-40 - "the indexer's int8 TC needs sm_75+ / gfx11+"
        self.assertFalse(self._caps("nv.c70")["mma_i8"])
        self.assertTrue(self._caps("nv.c75")["mma_i8"])

    def test_sm100_gets_no_wgmma(self):
        # ARCH 4.1:417 - "sm_100 does not get wgmma_sm90a" (declared false, never inherited)
        self.assertTrue(self._caps("nv.c90a")["wgmma_sm90a"])
        self.assertFalse(self._caps("nv.c100a")["wgmma_sm90a"])
        self.assertTrue(self._caps("nv.c100a")["tcgen05_sm100a"])

    def test_wmma_lists(self):
        # gfx_arch.hpp:23-26 - the gfx11 WMMA targets (gfx1100..1103, 1150, 1151); :28-31 - the
        # gfx12 targets (gfx1200/1201).  ARCH 4.1:418 - "RDNA4 does not get wmma_gfx11".
        for cls in ("amd.rdna3", "amd.rdna35"):
            self.assertTrue(self._caps(cls)["wmma_gfx11"], cls)
        self.assertTrue(self._caps("amd.rdna4")["wmma_gfx12"])
        self.assertFalse(self._caps("amd.rdna4")["wmma_gfx11"])
        self.assertFalse(self._caps("amd.rdna2")["wmma_gfx11"])
        self.assertFalse(self._caps("amd.gcn5")["wmma_gfx11"])

    def test_mfma_on_cdna_only(self):
        self.assertTrue(self._caps("amd.cdna")["mfma"])
        for cls in ("amd.gcn5", "amd.rdna2", "amd.rdna3", "amd.rdna35", "amd.rdna4"):
            self.assertFalse(self._caps(cls)["mfma"], cls)

    def test_apple_simdgroup(self):
        # The tree's Metal kernels use the simdgroup matrix ops unconditionally
        # (engines/qfn/metal/kernels/mma.metal); the Mac serves QFN's Metal build (ARCH 17.1).
        for cls in ("apple7", "apple8", "apple9"):
            self.assertTrue(self._caps(cls)["simdgroup_mm"], cls)

    def test_cpu_classes(self):
        # VNNI's vpdpbusd is the byte-dot-product role dp4a plays (src/kernels/cpu/expert.cpp:474);
        # ARM's dot product is the byte-dot instruction; i8mm's SMMLA the int8 matrix multiply.
        for cls in ("x86.avx1", "x86.avx2", "x86.avx512"):
            self.assertFalse(self._caps(cls)["dp4a"], cls)
        self.assertTrue(self._caps("x86.avx512vnni")["dp4a"])
        self.assertTrue(self._caps("arm.dotprod")["dp4a"])
        self.assertTrue(self._caps("arm.i8mm")["mma_i8"])
        self.assertFalse(self._caps("arm.neon")["dp4a"])

    def test_every_class_declares_all_twelve(self):
        for cls in self.trees["qfn"]:
            self.assertEqual(sorted(cls["capabilities"]), sorted(TS.CAPS), cls["id"])


class PolicyTests(unittest.TestCase):
    def test_answer_reserve_and_recent_s_equal_the_compiled_defaults(self):
        text = GT.OUT.read_text(encoding="utf-8")
        header_reserve = dict(header_pairs(text, "kAnswerReserve"))
        for family in PLAN_FAMILIES:
            policy = TS.load(family)["policy"]
            self.assertEqual(policy["answer_reserve_cells"], GT.ANSWER_RESERVE_CELLS, family)
            self.assertEqual(policy["answer_reserve_cells"], 32768, family)   # D-001
            self.assertEqual(header_reserve[family], 32768, family)
            self.assertEqual(policy["recent_s"], GT.RECENT_S, family)
            self.assertEqual(policy["recent_s"], 120.0, family)               # D-027
        self.assertEqual(header_scalars(text).get("kRecentS"), 120.0)


class QfnRowTests(unittest.TestCase):
    def setUp(self):
        self.rows = {r["arch"]: r for r in TS.load("qfn")["row"]}
        self.runtime = runtime_rows("qfn")

    def test_seven_rows(self):
        self.assertEqual(sorted(self.rows), sorted(QFN_ROWS))

    def test_values_equal_the_runtime_rows(self):
        # Re-derived after PLAN-p6-arch-rows: the compiled home of the values is
        # runtime/tuning/qfn.toml (the lookups read the generated header it emits;
        # tools/test_gen_tuning_table.py pins that header against the generator).
        for arch, wanted in QFN_ROWS.items():
            row = self.rows[arch]
            values = {k: str(v) for k, v in row["values"].items()}
            for lookup, targets in wanted:
                for target in targets:
                    rr = self.runtime.get((lookup, target))
                    self.assertIsNotNone(rr, f"runtime/tuning/qfn.toml carries no {lookup} row for {target}")
                    self.assertEqual(values, dict(rr["values"]),
                                     f"tuning/qfn.toml's {arch} row does not equal the runtime "
                                     f"{lookup}/{target} row")
                    if arch not in QFN_OFF_SLICES:
                        self.assertEqual(row["off_switch"], rr["off_switch"],
                                         f"{arch}: the off switch differs from the runtime "
                                         f"{lookup}/{target} row")
                    self.assertEqual(row["class"], rr["class"],
                                     f"{arch}: the class differs from the runtime {lookup}/{target} row")

    def test_citation_names_the_lookup_source(self):
        # The cited line ranges are history (the lines the values were moved FROM, replaced by the
        # merge); what stays pinned is that the citation names the family's lookup source.
        for arch, wanted in QFN_ROWS.items():
            row = self.rows[arch]
            path = cited_path(row)
            self.assertTrue((ROOT / path).is_file(), f"{arch}: the citation names {path}, which is absent")
            expected = {GT.LOOKUP_SOURCE[("qfn", lookup)] for lookup, _ in wanted}
            self.assertIn(path, expected,
                          f"{arch}: the citation names {path}, the row's lookups read {sorted(expected)}")

    def test_igpu_row_off_switch_lives_in_the_enable_rule(self):
        row = self.rows["gfx1103"]
        text = read("engines/qfn/src/core/arch_defaults.cpp")
        sl = slice_between(text, "bool igpu_prompt_set_enabled", "bool igpu_uma_arena_default",
                           "the prompt-set enable rule")
        self.assertIn(row["off_switch"], sl)
        self.assertEqual(row["when"], "integrated, not windows")


class Ds4RowTests(unittest.TestCase):
    def setUp(self):
        self.rows = {r["arch"]: r for r in TS.load("ds4")["row"]}
        self.runtime = runtime_rows("ds4")

    def test_three_rows(self):
        self.assertEqual(sorted(self.rows), sorted(DS4_SLICES))

    def test_cited_tables_are_empty_and_the_off_switches_are_cited(self):
        for arch, (rel, start, end, what) in DS4_SLICES.items():
            row = self.rows[arch]
            text = read(rel)
            sl = slice_between(text, start, end, what)
            self.assertEqual(pairs_in(sl), {}, f"{arch}: {what} is not empty - re-derive the row")
            self.assertEqual(row["values"], {})
            self.assertIn(row["off_switch"], sl,
                          f"{arch}: the off switch {row['off_switch']} is not in {what}")
            path, ranges = cited_ranges(row["source"])
            self.assertEqual(path, rel)
            self.assertTrue(any(lo <= line_of(text, text.find(sl)) <= hi for lo, hi in ranges),
                            f"{arch}: the citation {row['source']} does not cover {what}")

    def test_values_equal_the_runtime_rows(self):
        for arch, wanted in DS4_ROWS.items():
            row = self.rows[arch]
            self.assertEqual(row["values"], {})
            for lookup, targets in wanted:
                for target in targets:
                    rr = self.runtime.get((lookup, target))
                    self.assertIsNotNone(rr, f"runtime/tuning/ds4.toml carries no {lookup} row for {target}")
                    self.assertEqual(dict(rr["values"]), {},
                                     f"runtime/tuning/ds4.toml's {lookup}/{target} row is not empty")
                    self.assertEqual(row["off_switch"], rr["off_switch"],
                                     f"{arch}: the off switch differs from the runtime "
                                     f"{lookup}/{target} row")
                    self.assertEqual(row["class"], rr["class"],
                                     f"{arch}: the class differs from the runtime {lookup}/{target} row")


class GlimmerRowTests(unittest.TestCase):
    # GL0.9's rows (PLAN-gl0-9-tuning.md): the tuning pass's initial choices, one row per host,
    # keyed by capability class - never an exact-cc match (the plan's rule; CFG-5).  The values are
    # not engine switches (CFG-2), so every row carries an empty off switch, and nothing reads them
    # yet (the same standing as the other families' rows until GL1 wires them).
    def setUp(self):
        self.rows = {r["arch"]: r for r in TS.load(GLIMMER_FAMILY)["row"]}
        self.class_ids = {c["id"] for c in TS.load(GLIMMER_FAMILY)["class"]}

    def test_three_rows_one_per_host(self):
        self.assertEqual(sorted(self.rows), ["gfx1201", "sm_61", "x86_64"])

    def test_every_row_is_keyed_by_a_class_never_an_exact_cc(self):
        for arch, row in self.rows.items():
            self.assertIn(row["class"], self.class_ids, arch)
            self.assertEqual(row["off_switch"], "",
                             f"{arch}: the row carries an off switch - GL0.9's rows are not env "
                             f"switches (CFG-2)")

    def test_the_plans_three_areas_are_covered(self):
        # gfx1201: the GEMV's rows / tile + the WMMA chunk; sm_61: the dp4a MMVQ's rows / header
        # load + the FP32 attention tiles; the 9800X3D: the CPU slice's share.
        self.assertTrue({"gemv_il_rows", "gemv_rows_per_block", "gemv_tile", "wmma_chunk"}
                        <= set(self.rows["gfx1201"]["values"]))
        self.assertTrue({"mmvq_rows_per_block", "mmvq_header_coalesce", "attn_fp32_splits",
                         "attn_fp32_chunk"} <= set(self.rows["sm_61"]["values"]))
        self.assertIn("cpu_slice_share", self.rows["x86_64"]["values"])
        self.assertEqual(self.rows["gfx1201"]["class"], "amd.rdna4")
        self.assertEqual(self.rows["sm_61"]["class"], "nv.c61")
        self.assertEqual(self.rows["x86_64"]["class"], "x86.avx512vnni")

    def test_citations_name_files_that_exist(self):
        for arch, row in self.rows.items():
            path = cited_path(row)
            self.assertTrue((ROOT / path).is_file(), f"{arch}: the citation names {path}, which is absent")

    def test_the_value_names_are_new_to_the_migration(self):
        # GL0.9's names join migrate_live_config's tuning defaults as kernel tuning parameters,
        # never SAGUARO_* env switches - the two sets must stay disjoint.
        import migrate_live_config as MC
        qfn_names = set()
        for row in TS.load("qfn")["row"]:
            qfn_names.update(row["values"])
        for arch, row in self.rows.items():
            for name in row["values"]:
                self.assertNotIn(name, qfn_names, f"{arch}: {name} collides with a qfn row value")
                self.assertFalse(name.startswith("SAGUARO_"),
                                 f"{arch}: {name} is an env-switch name - CFG-2")
        defaults = MC.tuning_defaults()
        for arch, row in self.rows.items():
            for name in row["values"]:
                self.assertIn(name, defaults, f"{arch}: {name} is not in the migration's defaults")


class NoTableFamilyTests(unittest.TestCase):
    def test_no_rows(self):
        for family in NO_TABLE_FAMILIES:
            self.assertEqual(TS.load(family).get("row", []), [], family)

    def test_no_arch_default_source_exists_for_them(self):
        # Nothing to move: no <family>-specific defaults source in src/ or engines/ (the kernel
        # choice is compile-time).  qfn and ds4's sources are named by their own rows.
        for family in NO_TABLE_FAMILIES:
            hits = [p for p in (ROOT / "src").rglob(f"*{family}*default*")]
            hits += [p for p in (ROOT / "engines").rglob(f"*{family}*default*")]
            self.assertEqual(hits, [], f"an arch-default source for {family} appeared - move its values")


class NoBehaviourChangeTests(unittest.TestCase):
    # P6 item 3 (PLAN-p6-kernel-registry) wires the class tree on purpose: "the engine picks per
    # card from the card's capability class (tuning/*.toml)".  The registry's generated header and
    # its test cite tuning/qfn.toml as the class tree's source - the allowed names below; the rows
    # stay unread (the compiled rows are runtime/tuning/'s, via the generated header).
    WIRED_ON_PURPOSE = {"include/saguaro/config/kernel_registry_generated.hpp",
                        "engines/qfn/src/kernels/kernel_registry_test.cpp"}

    def test_nothing_under_src_engines_serve_include_names_the_files(self):
        # The root tuning/<family>.toml files, named as such - a comment citing
        # runtime/tuning/<family>.toml (PLAN-p6-arch-rows' compiled rows) is not a name of the
        # root file, so the match must not sit behind a path character.
        needle = re.compile((r"(?<![\w/.-])tuning/(?:%s)\.toml" % "|".join(ALL_TUNING_FILES)).encode())
        hits = set()
        for tree in ("src", "engines", "serve", "include"):
            for p in (ROOT / tree).rglob("*"):
                if not p.is_file() or p.suffix not in {".c", ".cc", ".cpp", ".cu", ".cuh", ".h",
                                                       ".hpp", ".py", ".inc", ".mm", ".m",
                                                       ".toml", ".json", ".md"}:
                    continue
                if "third_party" in p.parts:
                    continue
                rel = p.relative_to(ROOT).as_posix()
                if rel in self.WIRED_ON_PURPOSE:
                    continue
                try:
                    blob = p.read_bytes()
                except OSError:
                    continue
                if needle.search(blob):
                    hits.add(rel)
        self.assertEqual(hits, set(),
                         "a file outside tuning/ and tools/ names a tuning family file - the plan's "
                         "'No behaviour change' is broken until P3/P6 wire them on purpose")


if __name__ == "__main__":
    unittest.main(verbosity=2, argv=[sys.argv[0]] + sys.argv[1:])