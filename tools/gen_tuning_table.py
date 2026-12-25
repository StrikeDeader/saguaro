#!/usr/bin/env python3
"""tools/gen_tuning_table.py - generate the compiled tuning tables (1.4 P2 item 7; 1.4 P6 item 6,
started early; ARCH 4, 4.1; SPEC MEM-7, SCHED-5, SCHED-6, CFG-4, CFG-5; DECISIONS D-001, D-002, D-004,
D-005, D-018, D-027, D-032, D-035):

  * include/saguaro/config/tuning_table_generated.hpp - the policy constants and the per-arch class
    metadata (this file's data, one constant per decision, each citing the rule it carries).  Nothing
    reads that header yet (the P2 plan's own words: "No behaviour change: the engines don't read it
    yet"); P3 wires it (ref/PLAN-migration.md P3 items 1-3: claims with answer_reserve, the broker over
    the give-way table, evictables idle by recent_s).
  * include/saguaro/config/arch_rows_generated.hpp - the per-arch default rows (P6 item 6: "Today's
    arch tables (arch_defaults.cpp, nv_defaults.cpp) become rows").  The source data is NOT here: it is
    runtime/tuning/<family>.toml, the hand-written tables of engines/qfn/src/core/nv_defaults.cpp,
    arch_defaults.cpp and src/ds4/ds4_arch_defaults.cpp moved value for value (PLAN-p6-arch-rows: "Do
    not change any value"); the engine's lookups read the emitted header instead of their hand-written
    switches, and tools/tuning/arch_rows_equiv.py proves every (arch, key) pair resolves the same
    before and after.  tools/test_gen_tuning_table.py pins the give-way order (D-002: "a test pins the
    order"; MEM-7: "The order is pinned by a test; changing it needs Ken"), every constant below and
    the rows' shape.

    python3 tools/gen_tuning_table.py           (writes both headers)
    python3 tools/gen_tuning_table.py --check   (exit 1 while either is not what this file gives)

CPU only, no engine, no GPU.
"""
from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "include" / "saguaro" / "config" / "tuning_table_generated.hpp"
TUNING_DIR = ROOT / "runtime" / "tuning"
OUT_ROWS = ROOT / "include" / "saguaro" / "config" / "arch_rows_generated.hpp"

# ---- the policy constants (compiled, not user settings - D-018: "Weights and aging live in the
# compiled tuning table, not a user setting") ----

# The families, ARCH 17's table: QFN/Qwen4, DeepSeek-V4.1-Flash, ERNIE-5.5 (its own family), GLM-5.3-Flash,
# MiniMax-M3.1, Hy4-Flash, Inkling-2, Ling-3.2.
FAMILIES = ("qfn", "ds4", "ernie", "glm", "mm3", "hy4", "ik2", "ling")

# answer_reserve, cells, per family (D-001: "answer_reserve 32K, compiled per family"; ARCH 3
# ModelSpec.answer_reserve = 32768).  A claim is min(max_context, prompt + min(max_new, answer_reserve))
# cells, grown in answer_reserve steps (ARCH 5.4).
ANSWER_RESERVE_CELLS = 32768

# recent_s, seconds - ONE compiled value for all families (D-027/r2-Q10; SPEC MEM-7): the window that
# splits the give-way table's idle ranks, (3) idle longer than recent_s vs (6) finished a turn within
# recent_s (ARCH 5.3).  120 s is DS4's elastic hold folded in (src/ds4/ds4_main.cpp, the
# SAGUARO_DS4_ELASTIC_HOLD_S default 120.0; D-027: "DS4's 120 s folds in"; D-002's "~60 s" window is
# superseded by D-027) until the P0 agent-gap measurement sets the value (PLAN-migration P0 item 6: the
# rounded p90 of real agent gaps becomes recent_s in a DECISIONS entry; the numbers wait for a
# production build that logs the conversation identity).  tools/test_gen_tuning_table.py pins the value
# against src/ds4/ds4_main.cpp's default, so the fold cannot drift silently.
RECENT_S = 120.0

# Ranks (D-004: 0-9, higher ranks get precedence and a larger share; rank 0 = idle time only).
RANK_COUNT = 10
DEFAULT_RANK = 5          # D-018; D-035: the default rank, and behind llama-swap without auth
# Aging (SCHED-5, D-018/r2-Q1): the effective rank - admission order only (D-032/rv-Q3) - is
# min(RANK_CAP, base + AGE_CAP, base + floor(wait / AGE_STEP_S)); rank 0 never ages.  Once admitted a
# request is at its BASE rank for displacement, shares and expert-cache weighting (D-032/rv-Q3).
AGE_STEP_S = 60.0
AGE_CAP = 3
RANK_CAP = 9
# Anti-thrash (D-032/rv-Q3; SCHED-9): a displaced conversation that resumed gets this much decoding
# before it can be displaced again.
RESUME_GRACE_S = 30.0
# Shares (SCHED-6, D-018/r2-Q1): w(r) = 2^((r-5)/2) - rank 5 = 1, rank 9 = 4, rank 1 = 0.25.  Rank 0 is
# idle-only and its weight is unused (ARCH 7 RankPolicy).  The draft-token budget per step splits by
# w(base rank) times the controller-proposed width; prompt-read slices go to the higher rank first.
RANK_WEIGHTS = tuple(2.0 ** ((r - 5) / 2) for r in range(RANK_COUNT))
# The old FairLock classes map onto ranks (D-018/r2-Q1, D-035/rv-Q6).  A client may request a lower rank
# than its principal's, never higher (D-035).
LEGACY_CLASS_RANKS = (("low", 2), ("normal", 5), ("high", 8))

# The give-way order (SPEC MEM-7, D-002) - first to last.  The test pins it; changing it needs Ken
# (D-002).  Steps (8) and (9) pause rather than give (SCHED-9, SCHED-9a; D-030, D-032).
GIVE_WAY_ORDER = (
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

# ---- the per-arch rows (CFG-5; ARCH 4, 4.1) ----

# The capability classes - the table's row keys (CFG-5).  Capabilities are declared per class and never
# inherited; the parent link carries TUNING values only (CFG-5).  An unknown newer card uses the generic
# PTX/LLVM-IR path of its nearest older class, never an "a" kernel, and says so once (CFG-5).  The CPU
# classes carry their vendor prefix throughout (CFG-5 writes "x86.avx1, avx2, ..." with the prefix elided).
ARCH_CLASSES = (
    ("nv.c60", "sm_60"),
    ("nv.c61", "sm_61/62"),
    ("nv.c70", "sm_70/72"),
    ("nv.c75", "sm_75"),
    ("nv.c80", "sm_80/86/87"),
    ("nv.c89", "sm_89"),
    ("nv.c90a", "sm_90a"),
    ("nv.c100a", "sm_100a/103a"),
    ("nv.c120", "sm_120/121"),
    ("amd.gcn5", "gfx900/906"),
    ("amd.cdna", "gfx908/90a/94x"),
    ("amd.rdna2", "gfx103x"),
    ("amd.rdna3", "gfx110x"),
    ("amd.rdna35", "gfx115x"),
    ("amd.rdna4", "gfx120x"),
    ("apple7", "M1"),
    ("apple8", "M2"),
    ("apple9", "M3/M4"),
    ("x86.avx1", ""),
    ("x86.avx2", ""),
    ("x86.avx512", ""),
    ("x86.avx512vnni", ""),
    ("arm.neon", ""),
    ("arm.dotprod", ""),
    ("arm.i8mm", ""),
)

# Fields a class does not take from its parent (ARCH 4.1 tuning_cut; CFG-5's example): sm_61 runs FP16
# at 1/64 rate, so it cuts the FP16 tuning it would otherwise take from sm_60.
ARCH_CUTS = (("nv.c61", "fp16"),)

# Adjusters registered on a class (ARCH 4.1); inert on every other class, and an override naming one on
# the wrong class is a load error.
ARCH_ADJUSTERS = (
    ("nv.c60", "pattn_sm60"),
    ("nv.c61", "expert_grp"),
    ("amd.rdna4", "q8_packed"),
)

# No tuning values yet: the rows' values arrive by the machine profile's calibration (CFG-6,
# `saguaro calibrate`) and reviewed promotion into this table (CFG-6; D-005: "tuned values must be real
# defaults").  The resolve order - override > machine profile > exact arch row > class > tuning_parent...
# > backend generic > generic (ARCH 4.1) - and the row keys (arch or class, family, quant, topology
# class; ARCH 4) land with the resolver (P3).  tuning_abi (CFG-6: a hash of the kernel-variant ids and
# the exact-choice field definitions, generated with the tuning tables) waits for the kernel registry and
# the field definitions to exist; hashing nothing today would mint a constant that looks real.

# ---- the per-arch default rows (1.4 P6 item 6, started early: PLAN-p6-arch-rows) ----

# The rows' source data is NOT here: it is runtime/tuning/<family>.toml (ARCH 4: "Compiled tuning
# tables tuning/<backend>.toml -> generated struct Tuning") - one row per exact target, the
# measurement evidence as the TOML's comments.  This file holds the contract the rows are checked
# against - which lookups (the engine's functions) a family's rows feed, and the validation that stops
# a malformed row at generation (CFG-1's rule for the settings schema, the tables' own: an unknown or
# invalid key stops the load, nothing is silently dropped).  The emitted header
# (include/saguaro/config/arch_rows_generated.hpp) is what the engine's lookups read; the equivalence
# proof is tools/tuning/arch_rows_equiv.py.
LOOKUPS = {
    # family -> {lookup: backend}; the lookup names the engine's table the group feeds
    "qfn": {"nv": "cuda", "arch": "hip", "igpu": "hip"},
    "ds4": {"cuda": "cuda", "hip": "hip"},
}
LOOKUP_SOURCE = {
    # (family, lookup) -> the engine source whose hand-written switch the rows replace
    ("qfn", "nv"): "engines/qfn/src/core/nv_defaults.cpp",
    ("qfn", "arch"): "engines/qfn/src/core/arch_defaults.cpp",
    ("qfn", "igpu"): "engines/qfn/src/core/arch_defaults.cpp",
    ("ds4", "cuda"): "src/ds4/ds4_arch_defaults.cpp",
    ("ds4", "hip"): "src/ds4/ds4_arch_defaults.cpp",
}
ROW_KEYS = {"lookup", "backend", "targets", "class", "off_switch", "note", "values"}
CUDA_TARGET = re.compile(r"sm_[0-9]+\Z")
GFX_TARGET = re.compile(r"gfx[0-9a-z]+\Z")
SWITCH_NAME = re.compile(r"SAGUARO_[A-Z0-9_]+\Z")


def load_rows() -> list:
    """The rows of runtime/tuning/*.toml - [(family, row), ...] in file order then row order -
    validated; a malformed entry stops the load (CFG-1's rule)."""
    if not TUNING_DIR.is_dir():
        raise ValueError(f"{TUNING_DIR.relative_to(ROOT)} does not exist - the rows' source data is missing")
    rows = []
    seen = set()
    for path in sorted(TUNING_DIR.glob("*.toml")):
        family = path.stem
        if family not in FAMILIES:
            raise ValueError(f"{path.name}: {family!r} is not one of ARCH 17's families {FAMILIES}")
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        unknown_top = set(data) - {"schema", "row"}
        if unknown_top:
            raise ValueError(f"{path.name}: unknown top-level key(s) {sorted(unknown_top)}")
        if data.get("schema") != 1:
            raise ValueError(f"{path.name}: schema must be 1")
        for i, row in enumerate(data.get("row", [])):
            where = f"{path.name} row {i + 1}"
            unknown = set(row) - ROW_KEYS
            if unknown:
                raise ValueError(f"{where}: unknown key(s) {sorted(unknown)}")
            missing = ROW_KEYS - set(row)
            if missing:
                raise ValueError(f"{where}: missing key(s) {sorted(missing)}")
            lookup, backend = row["lookup"], row["backend"]
            if lookup not in LOOKUPS.get(family, {}):
                raise ValueError(f"{where}: lookup {lookup!r} is not one of {family}'s "
                                 f"{sorted(LOOKUPS.get(family, {}))}")
            if backend != LOOKUPS[family][lookup]:
                raise ValueError(f"{where}: backend {backend!r} does not match lookup {lookup!r}'s "
                                 f"{LOOKUPS[family][lookup]!r}")
            targets = row["targets"]
            if not isinstance(targets, list) or not targets or not all(isinstance(t, str) for t in targets):
                raise ValueError(f"{where}: targets must be a non-empty list of strings")
            rx = CUDA_TARGET if backend == "cuda" else GFX_TARGET
            for t in targets:
                if not rx.match(t):
                    raise ValueError(f"{where}: target {t!r} is not a {backend} target")
                if (family, lookup, t) in seen:
                    raise ValueError(f"{where}: target {t!r} appears twice in {family}'s {lookup} rows")
                seen.add((family, lookup, t))
            if row["class"] not in {cls for cls, _ in ARCH_CLASSES}:
                raise ValueError(f"{where}: class {row['class']!r} is not one of CFG-5's classes")
            if not SWITCH_NAME.match(row["off_switch"]):
                raise ValueError(f"{where}: off_switch {row['off_switch']!r} is not a SAGUARO_* name")
            note = row["note"]
            if not isinstance(note, str) or "\n" in note or "\r" in note:
                raise ValueError(f"{where}: note must be a single-line string")
            values = row["values"]
            if not isinstance(values, dict):
                raise ValueError(f"{where}: values must be a table")
            for k, v in values.items():
                if not SWITCH_NAME.match(k):
                    raise ValueError(f"{where}: value key {k!r} is not a SAGUARO_* name")
                if not isinstance(v, str):
                    raise ValueError(f"{where}: value {k!r} must be a string (the env value the engine reads)")
            rows.append((family, row))
    # every lookup the engine reads must have its rows: the emitted arrays are referenced by name
    present = {(family, row["lookup"]) for family, row in rows}
    missing_groups = set(LOOKUP_SOURCE) - present
    if missing_groups:
        raise ValueError(f"runtime/tuning carries no rows for {sorted(missing_groups)} - "
                         f"the engine's lookups need them")
    return rows


def _title(text: str) -> str:
    return text[:1].upper() + text[1:]


def render_arch_rows(rows: list) -> str:
    """include/saguaro/config/arch_rows_generated.hpp: the rows as a compiled C++ table - one group
    per (family, lookup): the values pool the rows point into (one block per row, in row order) and
    the rows themselves, in TOML order."""
    groups = {}
    for family, row in rows:
        groups.setdefault((family, row["lookup"]), []).append(row)
    out = []
    a = out.append
    a("// include/saguaro/config/arch_rows_generated.hpp - the per-arch default rows (1.4 P6 item 6,")
    a("// started early: PLAN-p6-arch-rows; ARCH 4, 4.1; SPEC CFG-4, CFG-5; D-005).")
    a("//")
    a("// GENERATED - do not edit by hand:  python3 tools/gen_tuning_table.py   (writes this file; --check")
    a("// verifies it).  The source data is runtime/tuning/<family>.toml - one row per exact target, the")
    a("// measurement evidence as the TOML's comments.  The rows are today's hand-written tables")
    a("// (engines/qfn/src/core/nv_defaults.cpp, arch_defaults.cpp, src/ds4/ds4_arch_defaults.cpp)")
    a("// moved value for value; the lookups read these arrays instead of their hand-written switches,")
    a("// and tools/tuning/arch_rows_equiv.py proves every (arch, key) pair resolves the same before")
    a("// and after.")
    a("//")
    a("// A row matches its target exactly - today's exact-cc / exact-gfx matching (the compute")
    a("// capability as \"sm_<major><minor>\", the gcnArchName with the feature suffix out); the class")
    a("// tree that replaces it is P6 item 2.  The off switch is read by the lookup - the literal getenv")
    a("// stays in the lookup's source so the name reaches serve/env_switches.py (the scan in")
    a("// tools/gen_env_switch_table.py sees a literal getenv only).")
    a("#pragma once")
    a("")
    a("#include <cstddef>")
    a("")
    a("namespace saguaro::config {")
    a("")
    a("// A row's (key, value) pair, in the row's order: the key is the switch's SAGUARO_* name, the")
    a("// engine reads it by that name; the user's setting always wins (apply skips a key already set,")
    a("// whatever it is).")
    a("struct ArchRowValue { const char* key; const char* value; };")
    a("")
    a("// One row of a family's per-arch defaults: the exact target the row matches, the row's off switch")
    a("// (=0 turns the row off), and the row's ordered values.  count 0 = the row is a key with an empty")
    a("// table (values is then nullptr).  The admission rule of the table the row replaces: a member")
    a("// joins only when it is measured exact AND faster on that architecture.")
    a("struct ArchDefaultRow {")
    a("  const char* target;")
    a("  const char* off_switch;")
    a("  const ArchRowValue* values;")
    a("  std::size_t count;")
    a("};")
    a("")
    for (family, lookup), group_rows in groups.items():
        pool_name = f"k{_title(family)}{_title(lookup)}Values"
        rows_name = f"k{_title(family)}{_title(lookup)}Rows"
        a(f"// ---- {family}: the {lookup} rows (runtime/tuning/{family}.toml;")
        a(f"//      {LOOKUP_SOURCE[(family, lookup)]} reads them) ----")
        a("")
        if any(row["values"] for row in group_rows):
            a("// The values pool: one block per row, in row order; the rows point into it.")
            a(f"constexpr ArchRowValue {pool_name}[] = {{")
            for row in group_rows:
                if not row["values"]:
                    continue
                targets = ", ".join(row["targets"])
                a(f"    // {targets} ({row['class']}, {row['off_switch']}): {row['note']}")
                for k, v in row["values"].items():
                    a(f"    {{{_cstr(k)}, {_cstr(v)}}},")
            a("};")
            a("")
        a(f"constexpr ArchDefaultRow {rows_name}[] = {{")
        offset = 0
        for row in group_rows:
            n = len(row["values"])
            if n:
                ptr = f"&{pool_name}[{offset}]"
                offset += n
            else:
                ptr = "nullptr"
            for t in row["targets"]:
                a(f"    {{{_cstr(t)}, {_cstr(row['off_switch'])}, {ptr}, {n}}},")
        a("};")
        a("")
    a("}  // namespace saguaro::config")
    return "\n".join(out) + "\n"


def _cstr(text: str) -> str:
    """A C++ string literal for text (no escapes occur in this table's data)."""
    assert '"' not in text and "\\" not in text, text
    return f'"{text}"'


def _giveway_lines() -> list:
    """The kGiveWayOrder array's lines; a `what` too long for one line splits into two adjacent
    literals (C++ concatenates them), so the MEM-7 wording stays whole and the line stays short."""
    lines = []
    for rank, gid, what in GIVE_WAY_ORDER:
        head = f"    {{{rank}, {_cstr(gid)}, "
        whole = head + _cstr(what) + "},"
        if len(whole) <= 120:
            lines.append(whole)
            continue
        mid = len(what) // 2
        spaces = [i for i, ch in enumerate(what) if ch == " "]
        if spaces:
            cut = min(spaces, key=lambda i: abs(i - mid))
            # the joining space stays inside the first literal, so C++'s concatenation rebuilds `what` whole
            first, second = what[:cut] + " ", what[cut + 1:]
        else:
            # (p2-tuning-gen N-2: a `what` with no space at all - the old min() on the empty list raised a
            #  latent ValueError; a plain mid cut, with no space inserted, rebuilds it whole too)
            first, second = what[:mid], what[mid:]
        lines.append(head + _cstr(first))
        lines.append(" " * len(head) + _cstr(second) + "},")
    return lines


def render() -> str:
    out = []
    a = out.append
    a("// include/saguaro/config/tuning_table_generated.hpp - the compiled tuning table (ARCH 4, 4.1).")
    a("//")
    a("// GENERATED - do not edit by hand:  python3 tools/gen_tuning_table.py   (writes this file; --check")
    a("// verifies it).  The generator (tools/gen_tuning_table.py) holds the source data - the policy")
    a("// constants and the per-arch rows - and emits this header.")
    a("//")
    a("// Nothing reads it yet: the plan's own words, \"No behaviour change: the engines don't read it")
    a("// yet\".  P3 wires it (ref/PLAN-migration.md P3 items 1-3): claims with answer_reserve, the broker")
    a("// over the give-way table, evictables idle by recent_s.  tools/test_gen_tuning_table.py pins the")
    a("// give-way order (MEM-7: \"The order is pinned by a test; changing it needs Ken\" - D-002) and")
    a("// every constant here.")
    a("#pragma once")
    a("")
    a("#include <cstdint>")
    a("")
    a("namespace saguaro::config {")
    a("")
    a("// ---- policy constants: compiled, not user settings (D-018: \"Weights and aging live in the")
    a("// compiled tuning table, not a user setting\") ----")
    a("")
    a("// Ranks (D-004): 0-9, higher ranks get precedence and a larger share; rank 0 = idle time only.")
    a(f"constexpr int kRankCount = {RANK_COUNT};")
    a(f"constexpr int kDefaultRank = {DEFAULT_RANK};   // D-018; D-035: behind llama-swap without auth")
    a("")
    a("// Aging (SCHED-5, D-018/r2-Q1): the effective rank - admission order only (D-032/rv-Q3) - is")
    a("// min(kRankCap, base + kAgeCap, base + floor(wait / kAgeStepS)); rank 0 never ages.  Once admitted")
    a("// a request is at its BASE rank for displacement, shares and expert-cache weighting (D-032/rv-Q3).")
    age = (
        (f"constexpr double kAgeStepS = {AGE_STEP_S};", "SCHED-5: one effective rank per 60 s of waiting"),
        (f"constexpr int kAgeCap = {AGE_CAP};", "SCHED-5: at most +3"),
        (f"constexpr int kRankCap = {RANK_CAP};", "SCHED-5: capped at 9"),
    )
    pad = max(len(code) for code, _ in age) + 2
    for code, note in age:
        a(f"{code:<{pad}}// {note}")
    a("")
    a("// Anti-thrash (D-032/rv-Q3; SCHED-9): a displaced conversation that resumed gets this much")
    a("// decoding before it can be displaced again.")
    a(f"constexpr double kResumeGraceS = {RESUME_GRACE_S};")
    a("")
    a("// Shares (SCHED-6, D-018/r2-Q1): w(r) = 2^((r-5)/2) - rank 5 = 1, rank 9 = 4, rank 1 = 0.25.")
    a("// Rank 0 is idle-only and its weight is unused (ARCH 7 RankPolicy).  The draft-token budget per")
    a("// step splits by w(base rank) times the controller-proposed width; prompt-read slices go to the")
    a("// higher rank first.")
    a(f"constexpr double kRankWeight[kRankCount] = {{")
    vals = [f"{w!r}," for w in RANK_WEIGHTS]
    vpad = max(len(v) for v in vals) + 3
    for r, (v, w) in enumerate(zip(vals, RANK_WEIGHTS)):
        note = "r=0 (idle only - unused)" if r == 0 else f"r={r}"
        a(f"    {v:<{vpad}}// {note}")
    a("};")
    a("")
    a("// answer_reserve, cells, per family (D-001: \"answer_reserve 32K, compiled per family\"; ARCH 3")
    a("// ModelSpec.answer_reserve).  A claim is min(max_context, prompt + min(max_new, answer_reserve))")
    a("// cells, grown in answer_reserve steps (ARCH 5.4).  The families are ARCH 17's.")
    a("struct FamilyAnswerReserve { const char* family; int64_t cells; };")
    a("constexpr FamilyAnswerReserve kAnswerReserve[] = {")
    for family in FAMILIES:
        a(f"    {{{_cstr(family)}, {ANSWER_RESERVE_CELLS}}},")
    a("};")
    a("")
    a("// recent_s, seconds - ONE compiled value for all families (D-027/r2-Q10; SPEC MEM-7).  It splits")
    a("// the give-way table's idle ranks: (3) idle longer than recent_s, (6) finished a turn within")
    a("// recent_s (an agent between tool calls) (ARCH 5.3).  120 s is DS4's elastic hold folded in")
    a("// (src/ds4/ds4_main.cpp, SAGUARO_DS4_ELASTIC_HOLD_S's default 120.0; D-027: \"DS4's 120 s folds")
    a("// in\"; D-002's \"~60 s\" window is superseded by D-027) until the P0 agent-gap measurement sets")
    a("// the value (PLAN-migration P0 item 6: the rounded p90 of real agent gaps becomes recent_s in a")
    a("// DECISIONS entry).  saguaro_return_after_give_total counts a conversation that returns within")
    a("// 2 x recent_s after its VRAM gave way (MEM-7).")
    a(f"constexpr double kRecentS = {RECENT_S};")
    a("")
    a("// The old FairLock classes map onto ranks (D-018/r2-Q1, D-035/rv-Q6).  A client may request a")
    a("// lower rank than its principal's, never higher (D-035).")
    a("struct LegacyClassRank { const char* legacy; int rank; };")
    a("constexpr LegacyClassRank kLegacyClassRanks[] = {")
    for legacy, rank in LEGACY_CLASS_RANKS:
        a(f"    {{{_cstr(legacy)}, {rank}}},")
    a("};")
    a("")
    a("// The give-way order (SPEC MEM-7, D-002) - the compiled table the broker gives through, first to")
    a("// last.  The order is pinned by tools/test_gen_tuning_table.py; changing it needs Ken (D-002).")
    a("// Ranks 3 and 6 split the idle conversations by recent_s (ARCH 5.3).  Cost only breaks ties")
    a("// inside a rank (MEM-7); one log line per give: mem.give{from_owner, bytes, for_conv, rank}")
    a("// (ARCH 5.3).  Write rule: RAM copies not yet on disk are written first, then count as (1).")
    a("// Between encodes the vision loan's memory is back with its lender and counts in (7); during an")
    a("// encode it is the MEM-5 exception (D-031/rv-Q2).  Steps (8) and (9) pause rather than give")
    a("// (SCHED-9, SCHED-9a; D-030, D-032).")
    a("struct GiveWayStep { int rank; const char* id; const char* what; };")
    a("constexpr GiveWayStep kGiveWayOrder[] = {")
    out.extend(_giveway_lines())
    a("};")
    a("")
    a("// ---- per-arch rows (CFG-5; ARCH 4, 4.1) ----")
    a("")
    a("// The capability classes - the table's row keys.  Capabilities are declared per class and never")
    a("// inherited; the parent link carries TUNING values only (CFG-5).  An unknown newer card uses the")
    a("// generic PTX/LLVM-IR path of its nearest older class, never an \"a\" kernel, and says so once")
    a("// (CFG-5).")
    a("constexpr const char* kArchClasses[] = {")
    for cls, note in ARCH_CLASSES:
        suffix = f"{'':<{18 - len(cls)}}// {note}" if note else ""
        a(f"    {_cstr(cls)},{suffix}")
    a("};")
    a("")
    a("// Fields a class does not take from its parent (ARCH 4.1 tuning_cut): sm_61 runs FP16 at 1/64")
    a("// rate, so it cuts the FP16 tuning it would otherwise take from sm_60 (CFG-5's example).")
    a("struct ArchCut { const char* cls; const char* field; };")
    a("constexpr ArchCut kArchCuts[] = {")
    for cls, field in ARCH_CUTS:
        a(f"    {{{_cstr(cls)}, {_cstr(field)}}},")
    a("};")
    a("")
    a("// Adjusters registered on a class (ARCH 4.1); inert on every other class, and an override naming")
    a("// one on the wrong class is a load error (it would be inert).")
    a("struct ArchAdjuster { const char* cls; const char* name; };")
    a("constexpr ArchAdjuster kArchAdjusters[] = {")
    for cls, name in ARCH_ADJUSTERS:
        a(f"    {{{_cstr(cls)}, {_cstr(name)}}},")
    a("};")
    a("")
    a("// No tuning values yet: the rows' values arrive by the machine profile's calibration (CFG-6,")
    a("// `saguaro calibrate`) and reviewed promotion into this table (CFG-6; D-005: \"tuned values must")
    a("// be real defaults\").  The resolve order - override > machine profile > exact arch row > class >")
    a("// tuning_parent... > backend generic > generic (ARCH 4.1) - and the row keys (arch or class,")
    a("// family, quant, topology class; ARCH 4) land with the resolver (P3).  tuning_abi (CFG-6) waits")
    a("// for the kernel-variant ids and the exact-choice field definitions to exist.")
    a("")
    a("}  // namespace saguaro::config")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="exit 1 while either header is not what this file gives")
    a = ap.parse_args(argv)
    text = render()
    try:
        rows = load_rows()
        text_rows = render_arch_rows(rows)
    except ValueError as exc:
        print(f"gen_tuning_table: {exc}", file=sys.stderr)
        return 2
    if a.check:
        rc = 0
        for out, want in ((OUT, text), (OUT_ROWS, text_rows)):
            now = out.read_text(encoding="utf-8") if out.is_file() else None
            if now != want:
                print(f"{out.relative_to(ROOT)} is not what the generator gives - run: "
                      "python3 tools/gen_tuning_table.py", file=sys.stderr)
                rc = 1
        return rc
    for out in (OUT, OUT_ROWS):
        out.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    OUT_ROWS.write_text(text_rows, encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)}: {len(GIVE_WAY_ORDER)} give-way steps, {len(ARCH_CLASSES)} arch "
          f"classes, {len(FAMILIES)} families written")
    print(f"{OUT_ROWS.relative_to(ROOT)}: {len(rows)} arch rows in "
          f"{len({(f, r['lookup']) for f, r in rows})} groups written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())