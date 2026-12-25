#!/usr/bin/env python3
"""tools/setting_measurements.py - data/setting-measurements.json: the table the measuring tools write
(PLAN-settings-quality-page-2 item 1, 1.4.1).

One row per measurement of one setting at one value on one card class: what changed the speed, what it
did to the answers, and where the number came from.  The app's "Speed and accuracy" page reads this file
(serve/quality.py -> GET /api/quality -> serve/web/quality.js); the measuring tools append to it through
the ONE writer below (tools/qfn/kl.py, tools/qfn/speed.py and the card-window runner's
tools/gate/run.py, each with --record).  config/quality.toml keeps the setting catalog - the key, the
sentence, the default, the kind - and no measurement of its own, so a number lives in exactly one place.

The schema (also written into the file's own "fields" map, so the file explains itself):

    schema        1 (this module reads no other version)
    fields        the field names and what each one means (the file's own documentation)
    measurements  the rows, oldest first

A row:

    setting     the key config/settings.toml names (the catalog's key; dotted for a nested one)
    value       the value it was measured at, in the page's words ("off", "3", "on")
    model       the model the run loaded ("Qwen4-35B-A3B", "GLM-5.3-Flash Maya-L")
    quant       the pack's quant ("UD-Q4_K_XL"); "not measured" when the run did not record one
    card_class  the card class the run measured on (CARD_CLASSES) - the page puts this server's first
    speed       the speed figure in words ("+29 % (4 chats)", "8.45 -> 13.85 tok/s")
    workload    what the speed figure is (WORKLOADS): a decode of 1 / 2 / 4 chats, or a prompt read
    kl          the KL against the reference (KL(ref || run) over the reference's top-64, tools/qfn/kl.py)
    kl_floor    the same-setting repeat floor's KL - the bar a change is judged against, not 0
    top1        the top-1 agreement against the reference ("99.5 % of 12015 positions")
    date        when the run happened (the run's own date, or the document's)
    commit      the tree the run measured (a git sha, or the release's)
    who         who ran it: "us", or a contributor with the issue / PR number that carried it
    source      where the number is written down: a file under docs/, bench/results/ or CHANGELOG.md
                for a documented row, the run's own output for a row a tool wrote
    origin      "documented" (read out of a document) or "run" (written by a measuring tool)
    note        optional, one sentence of what the number does and does not say

MISSING IS "not measured", NEVER A GUESS: a field the run or the document does not state carries
NOT_MEASURED, and no number is ever carried from one card class, model or quant to another.  A row is
seeded from a document only when the document writes down its conditions - the card class, the model and
what was measured (PLAN-settings-quality-page-2 item 3).

    python3 tools/setting_measurements.py            print the table's state (rows, per setting)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEASUREMENTS_PATH = ROOT / "data" / "setting-measurements.json"
SCHEMA = 1

NOT_MEASURED = "not measured"

# The row's fields, in the order the page and the file show them.  Every one is a non-empty string;
# the one a run or a document does not state carries NOT_MEASURED.
FIELDS = ("setting", "value", "model", "quant", "card_class", "speed", "workload",
          "kl", "kl_floor", "top1", "date", "commit", "who", "source")
OPTIONAL = ("origin", "note")

FIELD_DOCS = {
    "setting": "the key config/settings.toml names (the catalog's key; dotted for a nested one)",
    "value": "the value it was measured at, in the page's words",
    "model": "the model the run loaded",
    "quant": "the pack's quant, or 'not measured' when the run recorded none",
    "card_class": "the card class the run measured on (one of CARD_CLASSES)",
    "speed": "the speed figure in words, with what it was measured against",
    "workload": "what the speed figure is: a decode of 1 / 2 / 4 chats, a decode whose shape is not "
                "recorded, or a prompt read",
    "kl": "the KL against the reference (tools/qfn/kl.py's KL(ref || run) over the top-64)",
    "kl_floor": "the same-setting repeat floor's KL - the bar a change is judged against",
    "top1": "the top-1 agreement against the reference",
    "date": "when the run happened",
    "commit": "the tree the run measured (a git sha, a git tree hash, or a release - the gate runner "
              "records its checkout's git-tree hash, which names the same checkout but is not a commit sha)",
    "who": "who ran it: 'us', or a contributor with the issue / PR number",
    "source": "where the number is written down (a document, or the run's own output)",
}

# The card classes the table names (PLAN-settings-quality-page-2 item 1: "sm_61, sm_75, ..., gfx1201,
# Metal family").  A row's card_class must be one of them or NOT_MEASURED: a class the page cannot put
# a server on is a class no server's row is ever shown for.
CARD_CLASSES = ("sm_60", "sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90",
                "gfx1030", "gfx1100", "gfx1101", "gfx1103", "gfx1151", "gfx1201", "metal")

# What a speed figure is (the plan: "decode 1 chat / 2 chats / read").  "decode" is a decode whose
# per-chat shape the source does not say (a single-conversation figure and a several-at-once one are
# different numbers, so the shape is never guessed).
WORKLOADS = ("decode 1 chat", "decode 2 chats", "decode 4 chats", "decode", "read", NOT_MEASURED)

# Where a row's number comes from.
ORIGINS = ("documented", "run")

# The three sources a documented row's number may come from (PLAN-settings-quality-page-1 item 2's rule,
# kept: docs/, bench/results/ and CHANGELOG.md - nothing else feeds the page).
SOURCE_FILES = ("CHANGELOG.md",)
SOURCE_DIRS = ("docs/", "bench/results/")


def new_row(setting, value, **kw) -> dict:
    """One row, every field present: the ones the caller does not give (or gives empty) carry
    NOT_MEASURED.  A card_class, workload or origin the caller does give must be one this module knows -
    a typo'd class is a row no page would ever show for a server, so it is refused here, not later."""
    if not isinstance(setting, str) or not setting.strip():
        raise ValueError("a measurement row needs a setting")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{setting}: a measurement row needs the value it was measured at")
    row = {"setting": setting.strip(), "value": value.strip()}
    for field in FIELDS[2:] + ("origin",):
        got = kw.get(field)
        if got is None or (isinstance(got, str) and not got.strip()):
            row[field] = NOT_MEASURED
        else:
            row[field] = str(got).strip()
    if kw.get("note"):
        row["note"] = str(kw["note"]).strip()
    for field, known in (("card_class", CARD_CLASSES), ("workload", WORKLOADS), ("origin", ORIGINS)):
        if row[field] not in known and row[field] != NOT_MEASURED:
            raise ValueError(f"{setting}: {field} {row[field]!r} is not one of {known}")
    if row["origin"] == NOT_MEASURED:
        row["origin"] = "run"          # a tool's row is a run's; a seeded one says "documented"
    return row


def fields_map() -> dict:
    """The file's own "fields" map: every field name and what it means (the schema the file carries)."""
    return dict(FIELD_DOCS, origin="where the number comes from: 'documented' or 'run'",
                note="optional: one sentence of what the number does and does not say")


def empty() -> dict:
    """An empty table: the schema version and the field documentation, no rows."""
    return {"schema": SCHEMA, "fields": fields_map(), "measurements": []}


def load(path=None) -> dict:
    """data/setting-measurements.json as a dict; ValueError on a file that is not one (the message says
    which).  The gate on a row's own shape is problems() / tools/quality_check.py."""
    path = Path(path) if path is not None else MEASUREMENTS_PATH
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"{path}: cannot read the measurements: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the measurements are not an object")
    if data.get("schema") != SCHEMA:
        raise ValueError(f"{path}: unsupported measurements schema version {data.get('schema')!r} "
                         f"(this reader reads schema = {SCHEMA})")
    if not isinstance(data.get("measurements"), list):
        raise ValueError(f"{path}: 'measurements' is not a list")
    return data


def source_problem(source) -> str | None:
    """One problem string when a documented row's source is not one of the three files, else None.  A row
    a tool wrote names its own run's output and is not held to it (its origin says "run")."""
    if not isinstance(source, str) or not source.strip():
        return "the row has no source"
    first = source.split(",", 1)[0].strip()
    if first not in SOURCE_FILES and not any(first.startswith(d) for d in SOURCE_DIRS):
        return (f"the source {first!r} is not one of the plan's sources "
                f"(CHANGELOG.md, docs/..., bench/results/...)")
    return None


def problems(data: dict, root: Path = ROOT) -> list:
    """Every problem in a table, one line each; [] when it is clean.  The rows' shape, the setting keys
    the caller's catalog holds (checked by tools/quality_check.py, which has the schema), and a
    documented row's source."""
    out: list = []
    fields = data.get("fields")
    if not isinstance(fields, dict) or sorted(fields) != sorted(FIELDS + OPTIONAL):
        out.append(f"the file's 'fields' map does not describe the schema's fields {list(FIELDS + OPTIONAL)}")
    for i, row in enumerate(data.get("measurements") or []):
        where = f"measurement #{i + 1}"
        if not isinstance(row, dict):
            out.append(f"{where}: not an object")
            continue
        setting = row.get("setting")
        if isinstance(setting, str) and setting.strip():
            where = f"measurement for {setting.strip()!r}"
        for field in FIELDS:
            value = row.get(field)
            if not isinstance(value, str) or not value.strip():
                out.append(f"{where}: {field} is missing or empty")
        for field, known in (("card_class", CARD_CLASSES), ("workload", WORKLOADS), ("origin", ORIGINS)):
            value = row.get(field)
            if isinstance(value, str) and value.strip() and value.strip() not in known \
                    and value.strip() != NOT_MEASURED:
                out.append(f"{where}: {field} {value.strip()!r} is not one of {known}")
        if "note" in row and not isinstance(row["note"], str):
            out.append(f"{where}: note is not a string")
        if row.get("origin") == "documented":
            source = row.get("source")
            problem = source_problem(source)
            if problem:
                out.append(f"{where}: {problem}")
            elif not (root / str(source).split(",", 1)[0].strip()).is_file():
                out.append(f"{where}: the source names "
                           f"{str(source).split(',', 1)[0].strip()!r}, which does not exist")
    return out


def append_row(row: dict, path=None) -> dict:
    """THE writer: one row into the table - the only function that writes data/setting-measurements.json
    (PLAN-settings-quality-page-2 item 2; tools/qfn/kl.py, tools/qfn/speed.py and the card-window
    runner's tools/gate/run.py all reach the file through here).

    The row is normalised first (new_row: every field present, "not measured" where the run gave
    nothing), the table is read as it stands, the row is appended and the whole table is checked before
    anything is written - a row that would make the file unreadable, or a file that cannot be read at
    all, stops the write and leaves the table as it was.  The write itself is a temp file renamed over
    the table, so a killed run never leaves half a file.  Returns the row that went in."""
    if not isinstance(row, dict):
        raise ValueError("append_row takes a row")
    unknown = sorted(set(row) - set(FIELDS) - set(OPTIONAL))
    if unknown:
        raise ValueError(f"the row carries fields the schema does not have: {unknown}")
    row = new_row(row.get("setting"), row.get("value"),
                  **{k: v for k, v in row.items() if k not in ("setting", "value")})
    path = Path(path) if path is not None else MEASUREMENTS_PATH
    data = load(path) if path.exists() else empty()
    data["measurements"].append(row)
    bad = problems(data)
    if bad:
        raise ValueError("the row would not pass the table's own checks: " + "; ".join(bad))
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)
    return row


def today():
    """Today, as the row's `date` (a run's own date; the ISO shape the file's other dates use)."""
    import datetime
    return datetime.date.today().isoformat()


def tree_commit(root=ROOT) -> str:
    """The checked-out tree's commit - the row's `commit` (which tree the number came from); NOT_MEASURED
    when git cannot say (an export without a .git, a box without git)."""
    import subprocess
    try:
        done = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return NOT_MEASURED
    sha = done.stdout.strip()
    return sha if done.returncode == 0 and sha else NOT_MEASURED


def add_record_args(ap, prog: str = "") -> None:
    """The --record options every measuring tool carries (the plan's "an option that appends a row to
    it"): the table's path, the setting and the value the run measured, and the run's own facts the tool
    cannot know.  The numbers themselves (speed, KL, top-1, date, commit, source) come from the run's
    result, never from the command line - a hand-typed figure is what this table exists to replace."""
    g = ap.add_argument_group("recording a measurement (PLAN-settings-quality-page-2)")
    g.add_argument("--record", metavar="PATH", default=None,
                   help="append this run's row to the measurements table (data/setting-measurements.json "
                        "is the shipped one; a test or another box names its own)")
    g.add_argument("--record-setting", default=None, metavar="KEY",
                   help="the config/settings.toml key this run measures (with --record)")
    g.add_argument("--record-value", default=None, metavar="VALUE",
                   help="the value it was measured at, in the page's words (with --record)")
    g.add_argument("--record-card", default=None, metavar="CLASS",
                   help=f"the card class this run measured on (one of {', '.join(CARD_CLASSES)})")
    g.add_argument("--record-model", default=None, metavar="NAME", help="the model this run loaded")
    g.add_argument("--record-quant", default=None, metavar="QUANT", help="the pack's quant")
    g.add_argument("--record-workload", default=None, metavar="WORKLOAD",
                   help=f"what the speed figure is (one of {', '.join(WORKLOADS)})")
    g.add_argument("--record-who", default=None, metavar="WHO",
                   help="who ran it: 'us', or a contributor with the issue / PR number")
    g.add_argument("--record-note", default=None, metavar="TEXT",
                   help="one sentence of what the number does and does not say")


def record_options(a) -> dict:
    """The row's fields the --record-* options named, as new_row()'s keyword arguments."""
    return {"card_class": getattr(a, "record_card", None), "model": getattr(a, "record_model", None),
            "quant": getattr(a, "record_quant", None), "workload": getattr(a, "record_workload", None),
            "who": getattr(a, "record_who", None), "note": getattr(a, "record_note", None)}


def record_ready(a) -> str | None:
    """Why --record cannot run (None when it can): the option needs the setting and the value."""
    if not getattr(a, "record", None):
        return None
    if not getattr(a, "record_setting", None):
        return "--record needs --record-setting KEY (the config/settings.toml key this run measures)"
    if not getattr(a, "record_value", None):
        return "--record needs --record-value VALUE (the value this run measured)"
    return None


def main(argv=None) -> int:
    data = load()
    rows = data.get("measurements") or []
    print(f"{MEASUREMENTS_PATH.relative_to(ROOT)}: schema {data.get('schema')}, {len(rows)} measurements")
    by: dict = {}
    for row in rows:
        by.setdefault(row.get("setting"), []).append(row)
    for setting in sorted(by, key=lambda s: str(s)):
        print(f"  {setting}: {len(by[setting])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
