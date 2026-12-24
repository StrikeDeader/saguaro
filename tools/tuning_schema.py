"""tools/tuning_schema.py - the tuning/*.toml loader and its schema check (PLAN-p6-tuning-tomls;
ref/PLAN-migration.md P6 item 2: "tuning/*.toml for every family with the class tree; capabilities
declared per class, not inherited; tuning cuts (CFG-5)"; ARCH 4, 4.1; SPEC CFG-5).

tuning/<family>.toml is the family's compiled tuning table source (ARCH 4: "Compiled tuning
tables tuning/<backend>.toml -> generated struct Tuning").  One file per engine family of
PLAN-p6-tuning-tomls.md's list, each carrying:

  * schema = 1 and the family's name;
  * [policy] - the per-family compiled policy constants (answer_reserve_cells, recent_s), each
    citing the decision it carries (D-001, D-027);
  * [[class]] - the CFG-5 class tree: id, match, tuning_parent, arch_specific, tuning_cut,
    adjusters, and [class.capabilities] with ALL TWELVE capabilities of CFG-5 declared - the
    declaration is the class's own, never inherited (CFG-5; ARCH 4.1: "caps DECLARED, never
    inherited");
  * [[row]] - the family's compiled default tables as they are today: the arch the table fires
    on, the CFG-5 class it belongs to, the table's off switch, the condition when one applies,
    the source lines the values were moved from, and the values under their SAGUARO_* names.

This module loads a family file and reports every problem in it - the same contract as
tools/settings_schema.py for the user settings: nothing is silently dropped, and the stop is the
caller's (a resolver that loads these files must refuse on problems, P3/P6).  The equality of the
values with today's compiled defaults is pinned by tools/test_tuning_tomls.py, which compares
each row with the runtime/tuning/<family>.toml row its arch names (PLAN-p6-arch-rows made those
the compiled rows); this module is the shape.

Needs Python 3.11+ (tomllib).  CPU only, no engine, no GPU:

    python3 tools/tuning_schema.py            # every tuning/*.toml; exit 1 on problems
    python3 tools/tuning_schema.py qfn ds4    # named families only

    from tuning_schema import load, check_all, PROBLEMS_FREE
    load("qfn")                               # the parsed, checked tree or TuningError
"""
from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TUNING_DIR = ROOT / "tuning"

# PLAN-p6-tuning-tomls.md's family list, the files that must exist - plus glimmer, the Muse Glimmer
# family's file GL0.9 (PLAN-gl0-9-tuning.md; DESIGN-glimmer-shared.md's "per-family rows in the
# registry's tuning/*.toml class tree") adds; its class tree is the same CFG-5 data set.
FAMILIES = ("qfn", "ds4", "glm", "ik2", "hy4", "ling", "mm3", "glimmer")

# CFG-5's capabilities - the vocabulary a class declares from, in the spec's order.
CAPS = ("dp4a", "mma_f16", "mma_i8", "bf16", "cp_async", "fp8",
        "wgmma_sm90a", "tcgen05_sm100a", "wmma_gfx11", "wmma_gfx12",
        "mfma", "simdgroup_mm")

# CFG-5's capability classes, in the spec's order (the CPU ones carry their vendor prefix
# throughout; ref/DECISIONS.md D-005; the same set tools/gen_tuning_table.py's ARCH_CLASSES and
# tools/test_gen_tuning_table.py's CFG5_CLASSES pin).
CFG5_CLASSES = (
    "nv.c60", "nv.c61", "nv.c70", "nv.c75", "nv.c80", "nv.c89", "nv.c90a", "nv.c100a", "nv.c120",
    "amd.gcn5", "amd.cdna", "amd.rdna2", "amd.rdna3", "amd.rdna35", "amd.rdna4",
    "apple7", "apple8", "apple9",
    "x86.avx1", "x86.avx2", "x86.avx512", "x86.avx512vnni",
    "arm.neon", "arm.dotprod", "arm.i8mm",
)

TOP_KEYS = {"schema", "family", "policy", "class", "row"}
CLASS_KEYS = {"id", "match", "tuning_parent", "arch_specific", "tuning_cut", "adjusters",
              "capabilities"}
ROW_KEYS = {"arch", "class", "off_switch", "when", "source", "note", "values"}
POLICY_KEYS = {"answer_reserve_cells", "recent_s"}


class TuningError(ValueError):
    """load() on a file that does not pass the schema: the problems, every one reported."""

    def __init__(self, where, problems):
        self.problems = list(problems)
        super().__init__(f"{where}: " + "; ".join(self.problems))


def _tn(value) -> str:
    return type(value).__name__


def path_of(family: str) -> Path:
    return TUNING_DIR / f"{family}.toml"


def _is_num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_class(cls, where, problems, seen):
    """One [[class]] entry against CFG-5 / ARCH 4.1."""
    cid = cls.get("id")
    if not isinstance(cid, str) or not cid:
        problems.append(f"{where}: a [[class]] with no id")
        return
    if cid in seen:
        problems.append(f"{where}: class id {cid!r} declared twice")
        return
    seen.add(cid)
    if cid not in CFG5_CLASSES:
        problems.append(f"{where}: class {cid!r} is not one of CFG-5's {len(CFG5_CLASSES)} classes")
    for key in ("match", "tuning_parent"):
        if not isinstance(cls.get(key), str):
            problems.append(f"{where}: class {cid!r}: {key} must be a string")
    if not isinstance(cls.get("arch_specific"), bool):
        problems.append(f"{where}: class {cid!r}: arch_specific must be true or false")
    for key in ("tuning_cut", "adjusters"):
        v = cls.get(key)
        if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v):
            problems.append(f"{where}: class {cid!r}: {key} must be a list of non-empty strings")
    caps = cls.get("capabilities")
    if not isinstance(caps, dict):
        problems.append(f"{where}: class {cid!r}: no [class.capabilities] table")
        return
    # Declared per class, never inherited (CFG-5): all twelve, every class, nothing else.
    missing = [c for c in CAPS if c not in caps]
    extra = sorted(set(caps) - set(CAPS))
    if missing:
        problems.append(f"{where}: class {cid!r}: capabilities missing {missing} "
                        "(declared per class, never inherited - CFG-5)")
    if extra:
        problems.append(f"{where}: class {cid!r}: capabilities outside CFG-5's vocabulary: {extra}")
    for cap in CAPS:
        if cap in caps and not isinstance(caps[cap], bool):
            problems.append(f"{where}: class {cid!r}: capability {cap!r} must be true or false")


def _check_row(row, where, problems, class_ids):
    """One [[row]] entry: the compiled default table as it is today, its source cited."""
    rid = row.get("arch") or row.get("class") or "<row>"
    unknown = sorted(set(row) - ROW_KEYS)
    if unknown:
        problems.append(f"{where}: row {rid!r}: unknown keys {unknown}")
    for key in ("arch", "off_switch", "source", "note"):
        if not isinstance(row.get(key), str):
            problems.append(f"{where}: row {rid!r}: {key} must be a string")
    if isinstance(row.get("arch"), str) and not row["arch"]:
        problems.append(f"{where}: row {rid!r}: arch must not be empty")
    if "when" in row and not isinstance(row["when"], str):
        problems.append(f"{where}: row {rid!r}: when must be a string")
    cls = row.get("class")
    if not isinstance(cls, str) or cls not in class_ids:
        problems.append(f"{where}: row {rid!r}: class {cls!r} is not one of the file's [[class]] ids")
    off = row.get("off_switch")
    if isinstance(off, str) and off and not off.startswith("SAGUARO_"):
        problems.append(f"{where}: row {rid!r}: off_switch {off!r} is not a SAGUARO_* name")
    src = row.get("source")
    if isinstance(src, str) and src and ":" not in src:
        problems.append(f"{where}: row {rid!r}: source must cite file:lines, got {src!r}")
    values = row.get("values")
    if not isinstance(values, dict):
        problems.append(f"{where}: row {rid!r}: no [row.values] table (an empty one when the cited "
                        "table is empty)")
        return
    for name, v in values.items():
        if not isinstance(name, str) or not name:
            problems.append(f"{where}: row {rid!r}: a value with no name")
        elif not _is_num(v) and not isinstance(v, bool):
            problems.append(f"{where}: row {rid!r}: value {name!r} is {_tn(v)} - a tuning value is a "
                            "number or a bool (an exact choice; CFG-6)")


def check(data, family: str, where: str = "tuning") -> list:
    """Every problem in a parsed family file, in order.  An empty list is clean."""
    problems = []
    if data.get("schema") != 1:
        problems.append(f"{where}/{family}.toml: unsupported schema {data.get('schema')!r} "
                        "(this checker reads schema = 1)")
    if data.get("family") != family:
        problems.append(f"{where}/{family}.toml: family {data.get('family')!r} does not match the "
                        f"file name ({family!r})")
    unexpected = sorted(set(data) - TOP_KEYS)
    if unexpected:
        problems.append(f"{where}/{family}.toml: unexpected top-level keys {unexpected}")
    policy = data.get("policy")
    if not isinstance(policy, dict):
        problems.append(f"{where}/{family}.toml: no [policy] table")
    else:
        unknown = sorted(set(policy) - POLICY_KEYS)
        if unknown:
            problems.append(f"{where}/{family}.toml: [policy] keys outside the schema: {unknown}")
        arc = policy.get("answer_reserve_cells")
        if not _is_num(arc) or arc <= 0:
            problems.append(f"{where}/{family}.toml: [policy] answer_reserve_cells must be a positive "
                            f"number (D-001), got {arc!r}")
        recent = policy.get("recent_s")
        if not _is_num(recent) or recent <= 0:
            problems.append(f"{where}/{family}.toml: [policy] recent_s must be a positive number "
                            f"(D-027), got {recent!r}")
    classes = data.get("class")
    if not isinstance(classes, list) or not classes:
        problems.append(f"{where}/{family}.toml: no [[class]] entries - the class tree is the file's "
                        "body (PLAN-p6-tuning-tomls)")
        classes = []
    seen = set()
    for i, cls in enumerate(classes):
        if not isinstance(cls, dict):
            problems.append(f"{where}/{family}.toml: [[class]] #{i} is not a table")
            continue
        _check_class(cls, f"{where}/{family}.toml [[class]] #{i}", problems, seen)
    missing = [c for c in CFG5_CLASSES if c not in seen]
    if missing:
        problems.append(f"{where}/{family}.toml: the class tree is missing CFG-5 classes {missing}")
    # The parent link carries tuning values only and must not cycle (ARCH 4.1's resolve order
    # walks tuning_parent... to the backend generic and stops).
    for cls in classes:
        cid, parent = cls.get("id"), cls.get("tuning_parent")
        if not isinstance(cid, str) or not isinstance(parent, str) or not parent:
            continue
        chain, cur = {cid}, parent
        while cur:
            if cur in chain:
                problems.append(f"{where}/{family}.toml: class {cid!r}'s tuning_parent chain cycles "
                                f"at {cur!r}")
                break
            chain.add(cur)
            nxt = next((c.get("tuning_parent") for c in classes
                        if isinstance(c, dict) and c.get("id") == cur), None)
            cur = nxt if isinstance(nxt, str) else None
    rows = data.get("row", [])
    if not isinstance(rows, list):
        problems.append(f"{where}/{family}.toml: [[row]] must be a list of tables")
        rows = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            problems.append(f"{where}/{family}.toml: [[row]] #{i} is not a table")
            continue
        _check_row(row, f"{where}/{family}.toml [[row]] #{i}", problems, seen)
    return problems


def load(family: str, check_too: bool = True):
    """The parsed family file, or TuningError when it is missing, unreadable or does not pass
    check().  check_too = False skips the schema check (a caller that validates itself)."""
    path = path_of(family)
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise TuningError(str(path), [f"cannot read: {e}"]) from e
    except tomllib.TOMLDecodeError as e:
        raise TuningError(str(path), [f"cannot parse: {e}"]) from e
    if check_too:
        problems = check(data, family)
        if problems:
            raise TuningError(f"tuning/{family}.toml", problems)
    return data


def check_all(families=FAMILIES) -> dict:
    """{family: [problems, ...]} for every named family (a missing file is one problem)."""
    out = {}
    for family in families:
        try:
            data = load(family, check_too=False)
        except TuningError as e:
            out[family] = list(e.problems)
            continue
        out[family] = check(data, family)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("families", nargs="*", help=f"the families to check (default: all of {', '.join(FAMILIES)})")
    a = ap.parse_args(argv)
    families = tuple(a.families) if a.families else FAMILIES
    unknown = [f for f in families if f not in FAMILIES]
    rc = 0
    for family in families:
        where = f"tuning/{family}.toml"
        try:
            data = load(family, check_too=False)
        except TuningError as e:
            print(f"{where}: {e}")
            rc = 1
            continue
        problems = check(data, family)
        if family in unknown:
            problems.append(f"{where}: {family!r} is not one of the plan's families {FAMILIES}")
        for p in problems:
            print(p)
            rc = 1
        if not problems:
            n_rows = len(data.get("row", []))
            print(f"{where}: clean ({len(data['class'])} classes, {n_rows} rows)")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())