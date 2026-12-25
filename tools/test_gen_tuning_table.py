"""tools/test_gen_tuning_table.py - the compiled tuning table's pins (PLAN-p2-tuning-gen; 1.4 P2 item 7).

  * the give-way order - SPEC MEM-7's nine steps first to last, D-002: "a test pins the order", MEM-7:
    "The order is pinned by a test; changing it needs Ken".  The test carries its own copy of the order
    (rank, id, wording) so the pin survives a change of the generator's data, and parses the committed
    header's kGiveWayOrder block (adjacent string literals joined) so the artifact is pinned too;
  * the policy constants against the references: answer_reserve 32768 cells per family, ARCH 17's eight
    families (D-001); recent_s 120.0, ONE value for all families (D-027), folded in from DS4's elastic
    hold - pinned against src/ds4/ds4_main.cpp's SAGUARO_DS4_ELASTIC_HOLD_S default, so the fold cannot
    drift silently; the rank weights w(r) = 2^((r-5)/2) with SCHED-6's named values (D-018/r2-Q1); the
    aging policy (SCHED-5, D-032/rv-Q3); the 30 s resume grace (D-032); the old-class map (D-018,
    D-035) - each in the generator's data and in the committed header;
  * the per-arch rows: CFG-5's 25 capability classes, the documented cut (sm_61's FP16) and the three
    named adjusters (ARCH 4.1);
  * the per-arch DEFAULT rows (1.4 P6 item 6, started early: PLAN-p6-arch-rows): runtime/tuning/*.toml
    loads and validates (an unknown or invalid entry stops the load - CFG-1's rule), its rows carry the
    tables' own off switches, classes and value counts, no row targets an Apple part (the equivalence
    proof's Metal half), and the committed arch_rows_generated.hpp is what the generator gives and
    carries every row;
  * the generator's own contract: --check passes, render() is the committed header, the header carries
    the GENERATED banner - and nothing outside the generator, this test and P3's three runtime libraries
    reads the header.  P2's plan said "No behaviour change: the engines don't read it yet" and scheduled
    this change (REPORT-p2-tuning-gen; P3-BREAKDOWN Q19): the first job that includes the header is
    p3-claims-lib, so runtime/{mem,conv,sched} - P3's libraries, the broker over kGiveWayOrder, displace
    over kResumeGraceS/kDefaultRank, claims over kAnswerReserve - are allowed, and the scan now covers
    runtime/ too.  No other check is weakened.

CPU only, no engine, no GPU: python -m unittest tools.test_gen_tuning_table -v
"""
from __future__ import annotations

import copy
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import gen_tuning_table as GT  # noqa: E402

# SPEC MEM-7's give-way order, first to last - the test's own copy (the pin must not live only in the
# generator's data: MEM-7: "The order is pinned by a test; changing it needs Ken").
MEM7_ORDER = (
    (1, "saved_ram_copies", "RAM copies of conversations already saved to disk"),
    (2, "page_cache", "page cache of weight files"),
    (3, "idle_vram_old", "VRAM of conversations idle longer than recent_s, moved to RAM"),
    (4, "ple_rows", "PLE rows"),
    (5, "expert_ram_tier", "expert RAM tier, coldest first"),
    (6, "idle_vram_recent", "VRAM of conversations that finished a turn within recent_s "
                            "(an agent between tool calls), moved to RAM"),
    (7, "expert_vram_cache", "expert VRAM cache, coldest first, down to the staging ring"),
    (8, "lower_rank_pause", "running conversations of lower BASE rank are paused (SCHED-9)"),
    (9, "deadlock_break", "the equal-rank deadlock break (SCHED-9a)"),
)

# CFG-5's capability classes, in the spec's order (the CPU ones carry their vendor prefix throughout;
# CFG-5 writes "x86.avx1, avx2, ..." with the prefix elided).
CFG5_CLASSES = (
    "nv.c60", "nv.c61", "nv.c70", "nv.c75", "nv.c80", "nv.c89", "nv.c90a", "nv.c100a", "nv.c120",
    "amd.gcn5", "amd.cdna", "amd.rdna2", "amd.rdna3", "amd.rdna35", "amd.rdna4",
    "apple7", "apple8", "apple9",
    "x86.avx1", "x86.avx2", "x86.avx512", "x86.avx512vnni",
    "arm.neon", "arm.dotprod", "arm.i8mm",
)

# ARCH 17's families.
ARCH17_FAMILIES = {"qfn", "ds4", "ernie", "glm", "mm3", "hy4", "ik2", "ling"}

# ---- reading the committed header ----

GIVEWAY_BLOCK = re.compile(r"constexpr GiveWayStep kGiveWayOrder\[\] = \{(.*?)^\};", re.S | re.M)
GIVEWAY_ENTRY = re.compile(r'\{\s*(\d+),\s*"([^"]+)",\s*((?:"(?:[^"\\]|\\.)*"\s*)+)\}')
CXX_LITERAL = re.compile(r'"((?:[^"\\]|\\.)*)"')
WEIGHTS_BLOCK = re.compile(r"constexpr double kRankWeight\[kRankCount\] = \{(.*?)^\};", re.S | re.M)
SCALAR = re.compile(r"^constexpr (?:int|double) (k\w+) = ([0-9.]+);", re.M)
PAIR_BLOCK = re.compile(r"constexpr \w+ (\w+)\[\] = \{(.*?)^\};", re.S | re.M)
PAIR = re.compile(r'\{"([^"]+)",\s*(\d+)\}')


def _block(text: str, rx, what: str) -> str:
    m = rx.search(text)
    if not m:
        raise AssertionError(f"the committed header carries no {what} - regenerate it")
    return m.group(1)


def header_giveway(text: str):
    """The kGiveWayOrder entries, (rank, id, what), adjacent string literals joined back together."""
    block = _block(text, GIVEWAY_BLOCK, "kGiveWayOrder block")
    return [(int(em.group(1)), em.group(2), "".join(CXX_LITERAL.findall(em.group(3))))
            for em in GIVEWAY_ENTRY.finditer(block)]


def header_weights(text: str):
    """The kRankWeight array's values, in order."""
    block = _block(text, WEIGHTS_BLOCK, "kRankWeight array")
    vals = []
    for line in block.splitlines():
        line = line.split("//")[0].strip()
        if line.endswith(","):
            vals.append(float(line[:-1]))
    return vals


def header_scalars(text: str):
    """The header's scalar constants, {name: value}."""
    return {m.group(1): float(m.group(2)) for m in SCALAR.finditer(text)}


def header_pairs(text: str, name: str):
    """A `constexpr X name[] = { {"k", v}, ... };` block's entries, [(key, value), ...]."""
    for m in PAIR_BLOCK.finditer(text):
        if m.group(1) == name:
            return [(pm.group(1), int(pm.group(2))) for pm in PAIR.finditer(m.group(2))]
    raise AssertionError(f"the committed header carries no {name} block - regenerate it")


# @rule MEM-7   (the give-way order: SPEC MEM-7's nine steps first to last, pinned - D-002)
class GiveWayOrderTests(unittest.TestCase):
    def test_order_is_mem7_first_to_last(self):
        self.assertEqual(GT.GIVE_WAY_ORDER, MEM7_ORDER)

    def test_ranks_are_one_to_nine_in_order(self):
        self.assertEqual([rank for rank, _, _ in GT.GIVE_WAY_ORDER], list(range(1, 10)))

    def test_a_spaceless_what_splits_without_raising(self):
        # (p2-tuning-gen N-2: the old min(spaces) raised a latent ValueError on a `what` with no space;
        #  the fallback cuts at mid and inserts no space, so the literals still rebuild the wording whole)
        saved = GT.GIVE_WAY_ORDER
        GT.GIVE_WAY_ORDER = ((1, "gid", "x" * 200),)
        try:
            lines = GT._giveway_lines()
        finally:
            GT.GIVE_WAY_ORDER = saved
        self.assertEqual(len(lines), 2)                      # too long for one line: it split
        parts = []
        for ln in lines:
            parts += re.findall(r'"((?:[^"\\]|\\.)*)"', ln)
        self.assertEqual(parts[0], "gid")                    # the id, then the wording in two literals
        self.assertEqual("".join(parts[1:]), "x" * 200)      # rebuilt whole - no space inserted, no character lost

    def test_ids_are_unique(self):
        ids = [gid for _, gid, _ in GT.GIVE_WAY_ORDER]
        self.assertEqual(len(ids), len(set(ids)), f"duplicate give-way id: {ids}")

    def test_committed_header_carries_the_order(self):
        text = GT.OUT.read_text(encoding="utf-8")
        self.assertEqual(header_giveway(text), list(MEM7_ORDER),
                         "the committed header's give-way order is not MEM-7's - the order is pinned; "
                         "changing it needs Ken (D-002)")


class PolicyConstantTests(unittest.TestCase):
    def setUp(self):
        self.text = GT.OUT.read_text(encoding="utf-8")

    def test_answer_reserve_32k_per_family(self):
        self.assertEqual(GT.ANSWER_RESERVE_CELLS, 32768)          # D-001: "answer_reserve 32K"
        self.assertEqual(set(GT.FAMILIES), ARCH17_FAMILIES)       # ARCH 17's table, no extra, none lost
        self.assertEqual(len(GT.FAMILIES), len(ARCH17_FAMILIES))
        self.assertEqual(header_pairs(self.text, "kAnswerReserve"),
                         [(family, 32768) for family in GT.FAMILIES])

    def test_recent_s_one_value_for_all_families(self):
        self.assertEqual(GT.RECENT_S, 120.0)                      # D-027: ONE compiled value
        self.assertIsInstance(GT.RECENT_S, float)                 # a scalar, not a per-family table
        self.assertEqual(header_scalars(self.text).get("kRecentS"), 120.0)

    def test_recent_s_folds_ds4_hold(self):
        # D-027: "DS4's 120 s folds in" - the value's provenance, pinned against the source it folds in
        src = (ROOT / "src" / "ds4" / "ds4_main.cpp").read_text(encoding="utf-8", errors="replace")
        m = re.search(r'SAGUARO_DS4_ELASTIC_HOLD_S"\s*\)\s*;\s*return\s*\(.*?:\s*'
                      r'([0-9]+(?:\.[0-9]+)?)\s*\)\s*\*\s*1000', src, re.S)
        self.assertIsNotNone(m, "DS4's elastic hold changed shape or value - re-derive recent_s (D-027)")
        self.assertEqual(float(m.group(1)), GT.RECENT_S)

    def test_rank_weights_follow_the_formula(self):
        self.assertEqual(len(GT.RANK_WEIGHTS), GT.RANK_COUNT)     # D-004: ranks 0-9
        for r, w in enumerate(GT.RANK_WEIGHTS):
            self.assertEqual(w, 2.0 ** ((r - 5) / 2), f"w({r}) is not 2^((r-5)/2)")
        self.assertEqual(GT.RANK_WEIGHTS[1], 0.25)                # SCHED-6's named values
        self.assertEqual(GT.RANK_WEIGHTS[5], 1.0)
        self.assertEqual(GT.RANK_WEIGHTS[9], 4.0)
        self.assertEqual(header_weights(self.text), list(GT.RANK_WEIGHTS))

    def test_aging_and_rank_constants(self):
        self.assertEqual(GT.AGE_STEP_S, 60.0)                     # SCHED-5, D-018: one rank per 60 s
        self.assertEqual(GT.AGE_CAP, 3)                           # SCHED-5: capped at +3
        self.assertEqual(GT.RANK_CAP, 9)                          # SCHED-5: capped at 9
        self.assertEqual(GT.DEFAULT_RANK, 5)                      # D-018; D-035
        self.assertEqual(GT.RANK_COUNT, 10)
        scalars = header_scalars(self.text)
        for name, want in (("kRankCount", GT.RANK_COUNT), ("kDefaultRank", GT.DEFAULT_RANK),
                           ("kAgeStepS", GT.AGE_STEP_S), ("kAgeCap", GT.AGE_CAP),
                           ("kRankCap", GT.RANK_CAP)):
            self.assertEqual(scalars.get(name), float(want), f"header's {name} drifted")

    def test_resume_grace(self):
        self.assertEqual(GT.RESUME_GRACE_S, 30.0)                 # D-032: ~30 s anti-thrash grace
        self.assertEqual(header_scalars(self.text).get("kResumeGraceS"), 30.0)

    def test_legacy_class_ranks(self):
        self.assertEqual(dict(GT.LEGACY_CLASS_RANKS), {"low": 2, "normal": 5, "high": 8})
        self.assertEqual(header_pairs(self.text, "kLegacyClassRanks"), list(GT.LEGACY_CLASS_RANKS))


class ArchRowTests(unittest.TestCase):
    def test_classes_are_the_cfg5_set(self):
        self.assertEqual([cls for cls, _ in GT.ARCH_CLASSES], list(CFG5_CLASSES))

    def test_cuts_and_adjusters(self):
        self.assertEqual(GT.ARCH_CUTS, (("nv.c61", "fp16"),))     # CFG-5's example: sm_61's FP16 cut
        self.assertEqual(GT.ARCH_ADJUSTERS, (("nv.c60", "pattn_sm60"),
                                             ("nv.c61", "expert_grp"),
                                             ("amd.rdna4", "q8_packed")))
        classes = {cls for cls, _ in GT.ARCH_CLASSES}
        for cls, _ in (*GT.ARCH_CUTS, *GT.ARCH_ADJUSTERS):
            self.assertIn(cls, classes, f"{cls} names no CFG-5 class")


class GeneratorTests(unittest.TestCase):
    def test_check_mode_passes(self):
        self.assertEqual(GT.main(["--check"]), 0)

    def test_render_matches_the_committed_header(self):
        self.assertEqual(GT.render(), GT.OUT.read_text(encoding="utf-8"),
                         "the committed header is not what the generator gives - run: "
                         "python3 tools/gen_tuning_table.py")

    def test_header_is_marked_generated(self):
        text = GT.OUT.read_text(encoding="utf-8")
        self.assertIn("GENERATED - do not edit by hand", text)
        self.assertIn("python3 tools/gen_tuning_table.py", text)
        self.assertIn("#pragma once", text)
        self.assertIn("namespace saguaro::config", text)
        self.assertIn("#include <cstdint>", text)

    def test_nothing_reads_the_header_yet(self):
        # P2's plan: "No behaviour change: the engines don't read it yet" - and REPORT-p2-tuning-gen
        # scheduled this pin's update for the first job that includes the header (P3-BREAKDOWN Q19).
        # P3 wires the table on purpose (ref/PLAN-migration.md P3 items 1-3), so P3's three runtime
        # libraries are allowed: runtime/conv (claims over kAnswerReserve - this branch's
        # claims.hpp), runtime/mem (the broker over kGiveWayOrder) and runtime/sched (displace over
        # kResumeGraceS/kDefaultRank), per P3-BREAKDOWN Q3's ledger-lib pattern.  p3-evict-conversations
        # adds the engine's one header: the conversations' evictables (engines/qfn's
        # evict_conversations.hpp) read the table's give-way ids, ranks and recent_s - the engine's
        # other files still name nothing of the table directly (they go through that header).  The scan
        # covers runtime/ and engines/qfn's one header now; everything else, the generator, this test
        # and the header itself is still pinned - no other check is weakened.
        # The one named exception 1.4 P6 added: calibrate_driver/profile.py's current_tuning_abi seam
        # reads the header for the kTuningAbi constant the generator deliberately mints nothing of today
        # (it answers "pending", pinned by tools/test_calibrate_driver.py's Abi), so no tuning value is
        # read anywhere - the table's values stay unwired until P3 does it on purpose.
        needle = b"tuning_table_generated"
        allowed = {GT.OUT.resolve(), (ROOT / "tools" / "gen_tuning_table.py").resolve(),
                   Path(__file__).resolve(),
                   (ROOT / "tools" / "calibrate_driver" / "profile.py").resolve()}
        p3_runtime_libs = ("runtime/mem", "runtime/conv", "runtime/sched")
        p3_engine_headers = ("engines/qfn/src/program/evict_conversations.hpp",)

        def is_p3_runtime_lib(p: Path) -> bool:
            rel = p.relative_to(ROOT).as_posix()
            return any(rel == lib or rel.startswith(lib + "/") for lib in p3_runtime_libs)

        hits = set()
        for tree in ("src", "engines", "serve", "tools", "include", "runtime"):
            for p in (ROOT / tree).rglob("*"):
                if not p.is_file() or p.suffix not in {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp",
                                                       ".py", ".inc", ".mm", ".m"}:
                    continue
                if "third_party" in p.parts:
                    continue
                try:
                    if needle in p.read_bytes():
                        hits.add(p.resolve())
                except OSError:
                    continue
        offenders = {p for p in hits - allowed
                     if not is_p3_runtime_lib(p)
                     and p.relative_to(ROOT).as_posix() not in p3_engine_headers}
        self.assertEqual(offenders, set(),
                         "a file outside the generator, this test, P3's runtime/{mem,conv,sched} and "
                         "the engine's evict_conversations.hpp names the table - P2's 'No behaviour "
                         "change' is broken until P3 wires it on purpose (Q19)")


class ArchRowsTomlTests(unittest.TestCase):
    """The per-arch default rows (PLAN-p6-arch-rows): runtime/tuning/*.toml is the source data of
    include/saguaro/config/arch_rows_generated.hpp.  The test carries its own copy of the rows' shape
    - family, lookup, target, CFG-5 class, off switch, value count - so the pin survives a change of
    the TOML (the values themselves are proved by tools/tuning/arch_rows_equiv.py, old vs new)."""

    # (family, lookup, target, class, off_switch, value count) - the tables' own off switches, as the
    # lookups read them (the literal getenv stays in the lookup's source: the scan in
    # tools/gen_env_switch_table.py sees a literal getenv only).
    ROWS = (
        ("qfn", "nv", "sm_86", "nv.c80", "SAGUARO_SM86_PERF", 9),
        ("qfn", "nv", "sm_75", "nv.c75", "SAGUARO_SM75_STACK", 9),
        ("qfn", "nv", "sm_60", "nv.c60", "SAGUARO_SM60_PERF", 8),
        ("qfn", "nv", "sm_61", "nv.c61", "SAGUARO_SM61_DEFAULTS", 7),   # (PR #22: SIDE_MIXER=2 joined the P40 row)
        ("qfn", "arch", "gfx1200", "amd.rdna4", "SAGUARO_GFX12_DEFAULTS", 6),
        ("qfn", "arch", "gfx1201", "amd.rdna4", "SAGUARO_GFX12_DEFAULTS", 6),
        ("qfn", "arch", "gfx1151", "amd.rdna35", "SAGUARO_GFX1151_DEFAULTS", 19),
        ("qfn", "igpu", "gfx1103", "amd.rdna3", "SAGUARO_IGPU_DEFAULTS", 5),
        ("qfn", "igpu", "gfx1150", "amd.rdna35", "SAGUARO_IGPU_DEFAULTS", 5),
        ("qfn", "igpu", "gfx1151", "amd.rdna35", "SAGUARO_IGPU_DEFAULTS", 5),
        ("ds4", "cuda", "sm_61", "nv.c61", "SAGUARO_DS4_SM61_DEFAULTS", 0),
        ("ds4", "cuda", "sm_75", "nv.c75", "SAGUARO_DS4_SM75_DEFAULTS", 0),
        ("ds4", "hip", "gfx1200", "amd.rdna4", "SAGUARO_DS4_GFX12_DEFAULTS", 0),
        ("ds4", "hip", "gfx1201", "amd.rdna4", "SAGUARO_DS4_GFX12_DEFAULTS", 0),
    )

    def shape(self, rows):
        return sorted((family, row["lookup"], t, row["class"], row["off_switch"], len(row["values"]))
                      for family, row in rows for t in row["targets"])

    def test_rows_load_with_the_tables_own_shape(self):
        rows = GT.load_rows()
        self.assertEqual(self.shape(rows), sorted(self.ROWS),
                         "the rows' shape drifted - the off switches, classes and value counts are the "
                         "tables' own contract (the lookups read the off switches by these names)")

    def test_every_lookup_the_engine_reads_has_its_rows(self):
        groups = {(family, row["lookup"]) for family, row in GT.load_rows()}
        self.assertEqual(groups, set(GT.LOOKUP_SOURCE))

    def test_no_row_targets_an_apple_part(self):
        # The equivalence proof's Metal half (PLAN-p6-arch-rows enumerates "sm_60..sm_120,
        # gfx906..gfx1201, Metal"): no row carries an Apple target or class - a Metal device resolves
        # no row, as today (the Metal engine reads no per-arch env table).
        for family, row in GT.load_rows():
            for t in row["targets"]:
                self.assertRegex(t, r"^(sm_[0-9]+|gfx[0-9a-z]+)$", f"{family}: {t!r} is not cc/gfx")
            self.assertRegex(row["class"], r"^(nv|amd)\.", f"{family}: {row['class']!r} is not NVIDIA/AMD")

    def test_keys_and_switches_are_saguaro_names(self):
        for family, row in GT.load_rows():
            for k in row["values"]:
                self.assertRegex(k, r"^SAGUARO_[A-Z0-9_]+$")

    def test_invalid_rows_stop_the_load(self):
        # CFG-1's rule on the tables: an unknown or invalid entry stops the load, nothing is dropped.
        good = GT.load_rows()
        cases = {
            "unknown row key": lambda rows: rows[0][1].update(bogus="1"),
            "missing row key": lambda rows: rows[0][1].pop("note"),
            "bad lookup": lambda rows: rows[0][1].update(lookup="nope"),
            "bad class": lambda rows: rows[0][1].update({"class": "nv.c99"}),
            "bad off switch": lambda rows: rows[0][1].update(off_switch="SM86_PERF"),
            "bad value key": lambda rows: rows[0][1]["values"].update({"NO_SAGUARO": "1"}),
        }
        for label, mutate in cases.items():
            rows = copy.deepcopy(good)
            mutate(rows)
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                self._write(tmp, rows)
                old = GT.TUNING_DIR
                GT.TUNING_DIR = tmp
                try:
                    with self.assertRaises(ValueError, msg=label):
                        GT.load_rows()
                finally:
                    GT.TUNING_DIR = old

    def test_a_missing_family_stops_the_load(self):
        rows = [r for r in GT.load_rows() if r[0] != "ds4"]
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            self._write(tmp, rows)
            old = GT.TUNING_DIR
            GT.TUNING_DIR = tmp
            try:
                with self.assertRaises(ValueError):
                    GT.load_rows()
            finally:
                GT.TUNING_DIR = old

    @staticmethod
    def _write(tmp, rows):
        fams = {}
        for family, row in rows:
            fams.setdefault(family, []).append(row)
        for family, rws in fams.items():
            lines = ["schema = 1"]
            for row in rws:
                lines.append("[[row]]")
                for k in ("lookup", "backend", "class", "off_switch", "note"):
                    if k in row:
                        lines.append(f'{k} = "{row[k]}"')
                if "targets" in row:
                    lines.append("targets = [" + ", ".join(f'"{t}"' for t in row["targets"]) + "]")
                if "values" in row:
                    if row["values"]:
                        lines.append("[row.values]")
                        for k, v in row["values"].items():
                            lines.append(f'{k} = "{v}"')
                    else:
                        lines.append("values = {}")
                for k, v in row.items():
                    if k not in ("lookup", "backend", "class", "off_switch", "note", "targets", "values"):
                        lines.append(f'{k} = "{v}"' if isinstance(v, str) else f"{k} = {v}")
            (tmp / f"{family}.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


ROW_LINE = re.compile(r'\{"([^"]+)",\s*"([^"]+)",\s*(?:&(\w+)\[(\d+)\]|nullptr),\s*(\d+)\},')


class ArchRowsHeaderTests(unittest.TestCase):
    def test_render_matches_the_committed_header(self):
        want = GT.render_arch_rows(GT.load_rows())
        self.assertEqual(want, GT.OUT_ROWS.read_text(encoding="utf-8"),
                         "the committed header is not what the generator gives - run: "
                         "python3 tools/gen_tuning_table.py")

    def test_header_is_marked_generated(self):
        text = GT.OUT_ROWS.read_text(encoding="utf-8")
        self.assertIn("GENERATED - do not edit by hand", text)
        self.assertIn("python3 tools/gen_tuning_table.py", text)
        self.assertIn("#pragma once", text)
        self.assertIn("namespace saguaro::config", text)
        self.assertIn("#include <cstddef>", text)

    def test_header_carries_every_row(self):
        text = GT.OUT_ROWS.read_text(encoding="utf-8")
        got = sorted((m.group(1), m.group(2), int(m.group(5))) for m in ROW_LINE.finditer(text))
        want = sorted((t, row["off_switch"], len(row["values"]))
                      for _, row in GT.load_rows() for t in row["targets"])
        self.assertEqual(got, want, "the committed header does not carry the rows - regenerate it")

    def test_header_carries_the_group_names_the_engine_reads(self):
        # The engine's lookups (step 3) reference these arrays by name; a rename here is a build break
        # there, and this pin says so before the compiler does.
        text = GT.OUT_ROWS.read_text(encoding="utf-8")
        for name in ("kQfnNvRows", "kQfnArchRows", "kQfnIgpuRows", "kDs4CudaRows", "kDs4HipRows"):
            self.assertIn(f"constexpr ArchDefaultRow {name}[]", text)


if __name__ == "__main__":
    unittest.main(verbosity=2, argv=[sys.argv[0]] + sys.argv[1:])