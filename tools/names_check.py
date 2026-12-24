#!/usr/bin/env python3
"""tools/names_check.py - config/names.csv stays complete (PLAN-p6-names-classify step 3).

    python3 tools/names_check.py --check    # rc 0 while the CSV carries every read name

The scanner (tools/names_scan.py) classifies every SAGUARO_*/MAYA_*/STRATA_* literal occurrence; this
fails the build's lint when the CSV drifts from what the tree reads:

  - an unclassified occurrence: a new read shape cannot slip in unreviewed (the scanner's own rule),
  - a name the tree reads that the CSV lacks (the CSV stays complete - item 3's rule),
  - a CSV row for a name the tree reads nowhere (stale - the name went away or its reads were deleted),
  - a stale ledger: a DEAD name the tree reads again, or a BEHAVIOUR-CHANGING-DELETE name whose read is
    gone (both ledgers are reviewed by hand; the scan contradicts them).

It never writes anything.  The fix is the house one: re-run `python3 tools/names_scan.py --csv`,
review the diff (a new name's class and does text are generated, the ledgers are reviewed), commit.
No GPU, no engine; the check is pure source reading, like tools/check_env_ban.py.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import names_scan as NS  # noqa: E402  the scanner: one source for the shapes and the ledgers

CLASSES = {"KEEP-SETTING", "TUNING", "DEBUG", "DEAD", "BEHAVIOUR-CHANGING-DELETE"}
HEADER = ["name", "where_read", "default", "does", "class"]


def load_csv(path: Path):
    """(rows, None) or (None, problem) - the header and the field count are part of the contract."""
    try:
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
    except OSError as e:
        return None, f"{path}: {e}"
    if not rows or rows[0] != HEADER:
        return None, f"{path.name}: the header is not {','.join(HEADER)}"
    return rows[1:], None


def check(root: Path = ROOT, csv_path: Path = NS.CSV_PATH):
    """(problems, stats) - problems empty when the CSV carries every read name and no ledger is stale;
    stats: (read names, read sites, CSV rows).  One scan, like the scanner's own."""
    problems = []
    occs = NS.scan_cpp(root) + NS.scan_py(root)
    for o in occs:
        if o.kind == "unclassified":
            problems.append(f"unclassified occurrence {o.file}:{o.line} {o.name} - a new read shape; "
                            f"review it and teach the scanner (tools/names_scan.py)")
    reads = NS.read_names(occs)
    stats = (len(reads), sum(len(v) for v in reads.values()), 0)
    rows, err = load_csv(csv_path)
    if err:
        problems.append(err)
        return problems, stats
    stats = (stats[0], stats[1], len(rows))
    seen = {}
    for r in rows:
        if len(r) != 5:
            problems.append(f"{csv_path.name}: the row for {r[0] if r else '?'} has {len(r)} fields, want 5")
            continue
        if r[4] not in CLASSES:
            problems.append(f"{csv_path.name}: {r[0]} has class {r[4]!r}, not one of {sorted(CLASSES)}")
        seen[r[0]] = r
    for n in sorted(set(reads) - set(seen)):
        sites = ";".join(f"{o.file}:{o.line}"
                         for o in sorted(reads[n], key=lambda o: (o.file, o.line))[:3])
        problems.append(f"the tree reads {n} and the CSV lacks it ({sites}...) - "
                        f"re-run tools/names_scan.py --csv and review the diff")
    for n in sorted(k for k in seen if k not in reads and k not in NS.DEAD_NAMES):
        problems.append(f"the CSV carries {n} (class {seen[n][4]}) but the tree reads it nowhere - "
                        f"re-run tools/names_scan.py --csv and review the diff")
    for n in sorted(set(NS.DEAD_NAMES) & set(reads)):
        problems.append(f"the DEAD ledger carries {n} but the tree reads it - review the ledger")
    for n in sorted(n for n in NS.BCD_NAMES if n not in reads):
        problems.append(f"the BEHAVIOUR-CHANGING-DELETE ledger carries {n} but the tree reads it nowhere - "
                        f"review the ledger")
    return problems, stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="run the completeness check (the tool's only mode; the flag is the plan's interface)")
    a = ap.parse_args(argv)
    if not a.check:
        ap.print_help()
        return 2
    problems, (n_names, n_sites, n_rows) = check()
    if problems:
        print(f"{len(problems)} problem(s) - the tree reads {n_names} names / {n_sites} sites, "
              f"config/names.csv carries {n_rows} rows:")
        for p in problems:
            print(f"  {p}")
        return 1
    print(f"OK - the tree reads {n_names} names / {n_sites} sites and config/names.csv carries all of "
          f"them ({n_rows} rows: the read names plus the DEAD ledger); no unclassified occurrence, no "
          f"stale row, no stale ledger")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())