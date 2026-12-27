#!/usr/bin/env python3
"""tools/quality_check.py - config/quality.toml and data/setting-measurements.json against
config/settings.toml (PLAN-settings-quality-page-1 item 2; PLAN-settings-quality-page-2 item 3 moved the
measurements into the data file, and this checker gates both).

The speed/accuracy table the app's page reads (serve/quality.py -> GET /api/quality -> serve/web/quality.js)
holds a number per setting per card class; a number without its source, or a key that is not a setting, or
a schema setting that trades answers with no row is how the page would lie.  This checker is the gate:

  * the catalog parses (schema = 1, only the schema and setting tables);
  * every [[setting]] row carries key, kind ("rounding" | "turbo"), doc and default, no key twice, and NO
    `measured` table - a measurement lives in data/setting-measurements.json and only there, so the two
    files cannot give the page two answers;
  * every key exists in config/settings.toml (dotted paths walk the schema's fields);
  * every default equals the schema's own default (the two files cannot drift);
  * every rounding/turbo setting of the schema has a row, with the kind below (REQUIRED);
  * the measurements file parses and every row passes tools/setting_measurements.py's own checks (every
    field a non-empty string, "not measured" where the run or the document stated nothing, a card class /
    workload / origin it knows) - a documented row's source names a file that exists under docs/ or
    bench/results/, or CHANGELOG.md itself (the plan's three sources; nothing else feeds the page), and a
    row a tool wrote names its own run's output;
  * every measurement row's setting is a key of the catalog above (a number under a key the page does not
    show would be a number nobody reads).

    python3 tools/quality_check.py              (exit 0 clean, 1 with problems; each problem one line)
    python3 tools/quality_check.py --quality F --settings F --measurements F   (the tests use this)

CPU only, no engine, no GPU: it reads the files and the source paths they name.
"""
from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import settings_schema  # noqa: E402  (tools/settings_schema.py: the schema's loader and defaults)
import setting_measurements as SM  # noqa: E402  (tools/setting_measurements.py: the measurements file's
#  schema, its rows' checks and the one writer the measuring tools append through)

QUALITY_PATH = ROOT / "config" / "quality.toml"
MEASUREMENTS_PATH = SM.MEASUREMENTS_PATH
KINDS = ("rounding", "turbo")
_MISSING = object()          # (_walk_defaults's answer for a key the schema gives no default for)

# The rounding and Turbo settings of the schema that must carry a row (the plan's third check: "every
# rounding/turbo setting in the schema has a row").  The list is the definition: a setting is here when
# its own schema doc (or the doc it documents) says the answers can differ with it on, or it is one of
# the Turbo mode's keys.  A setting added to config/settings.toml that trades answers means adding it
# here (and its row to config/quality.toml, its measurements to data/setting-measurements.json);
# tools/test_quality_check.py pins every key against the
# schema.  The plan's "sm61_pattn_scores" joined the schema after this list was first written and is in
# it below; the plan's other names (the TC/dp4a and draft-threshold paths) are not
# schema settings - see config/quality.toml's header and REPORT-settings-quality-page-1.md.
REQUIRED = (
    ("p40_expert", "rounding"),           # "not token-identical to SAGUARO_SM61_EXPERT_GRP=0's"
    ("sm61_dense_mmq", "rounding"),       # "Not token-identical: the activations round to q8_1"
    ("sm61_dense_mmq_skip", "rounding"),  # "the review's KL arms" (the sm_61 int8 MMQ)
    ("sm61_pattn_scores", "rounding"),    # "dp2a and dp4a are not token-identical"
    ("prefill_mmq_skip", "rounding"),     # "the review's KL arms" (the HIP prompt MMQ)
    ("drafting", "rounding"),             # docs/USING.md: near-identical, not bit-identical (near-ties flip)
    ("mtp", "rounding"),                  # the QFN draft layer's switch: the same trade as drafting
    ("turbo.available", "turbo"),         # the mode's gate (not a shortcut, but a Turbo key)
    ("turbo.level.drop", "turbo"),        # the knowledge-losing shortcut
    ("turbo.level.skip", "turbo"),        # the knowledge-losing shortcut
)


def load_quality(path=None) -> dict:
    """config/quality.toml as a dict; ValueError on a file that is not one (the message says which)."""
    path = Path(path) if path is not None else QUALITY_PATH
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ValueError(f"{path}: cannot read the quality table: {e}") from e
    where = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    version = data.get("schema")
    if version != 1:
        raise ValueError(f"{where}: unsupported quality schema version {version!r} (this checker reads schema = 1)")
    unexpected = sorted(set(data) - {"schema", "setting"})
    if unexpected:
        raise ValueError(f"{where}: unexpected top-level tables {unexpected} (expected 'setting')")
    rows = data.get("setting")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{where}: no [[setting]] rows")
    return data


def _walk_schema(key: str, schema: dict):
    """The schema entry a dotted key names (turbo.level.drop -> settings.turbo's fields' level's fields'
    drop); None when any part is not in the schema."""
    parts = key.split(".")
    entry = schema.get(parts[0])
    for part in parts[1:]:
        if entry is None or entry.get("type") != "table":
            return None
        entry = (entry.get("fields") or {}).get(part)
    return entry


def _walk_defaults(key: str, defaults: dict):
    """The schema's default a dotted key resolves to (settings_schema.defaults()' shape); _MISSING when
    the schema gives the key no default."""
    cur = defaults
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return _MISSING
        cur = cur[part]
    return cur


def check(quality=None, schema=None, measurements=None, root: Path = ROOT) -> list:
    """Every problem in the two files, as one line each; [] when they are clean.  `quality` is
    load_quality's dict (None: the shipped catalog), `schema` settings_schema.load_schema()'s (None: the
    shipped one), `measurements` SM.load()'s dict (None: the shipped data/setting-measurements.json)."""
    problems: list = []
    if quality is None:
        try:
            quality = load_quality(root / "config" / "quality.toml")
        except ValueError as e:
            return [str(e)]
    try:
        schema = settings_schema.load_schema() if schema is None else schema
    except ValueError as e:
        return [f"the settings schema cannot be read: {e}"]
    defaults = settings_schema.defaults(schema)

    rows = quality.get("setting") or []
    seen: dict = {}
    for i, row in enumerate(rows):
        where = f"setting #{i + 1}"
        key = row.get("key")
        if not isinstance(key, str) or not key.strip():
            problems.append(f"{where}: no key")
            continue
        where = f"setting {key!r}"
        if key in seen:
            problems.append(f"{where}: more than one row")
            continue
        seen[key] = row
        kind = row.get("kind")
        if kind not in KINDS:
            problems.append(f"{where}: kind {kind!r} (one of {KINDS})")
        if not isinstance(row.get("doc"), str) or not row["doc"].strip():
            problems.append(f"{where}: no doc sentence")
        if "default" not in row:
            problems.append(f"{where}: no default")
        if _walk_schema(key, schema) is None:
            problems.append(f"{where}: the key is not in config/settings.toml")
        else:
            want = _walk_defaults(key, defaults)
            if want is _MISSING:
                problems.append(f"{where}: the schema gives no default for the key")
            elif row.get("default") != want:
                problems.append(f"{where}: the default {row.get('default')!r} is not the schema's {want!r}")
        if "measured" in row:
            problems.append(f"{where}: carries a `measured` table - a measurement lives in "
                            f"data/setting-measurements.json and only there, so the page cannot be given "
                            f"two answers to the same question")

    for key, kind in REQUIRED:
        row = seen.get(key)
        if row is None:
            problems.append(f"the schema's {kind} setting {key!r} has no row")
        elif row.get("kind") != kind:
            problems.append(f"the row for {key!r} is kind {row.get('kind')!r}; the schema's {kind} setting wants {kind!r}")

    problems += check_measurements(measurements, seen, root)
    return problems


def check_measurements(data=None, catalog: dict | None = None, root: Path = ROOT) -> list:
    """Every problem in data/setting-measurements.json: the file's own shape (tools/setting_measurements.py's
    problems - every field present, a card class / workload / origin it knows, a documented row's source
    one of the plan's three files and there) and the catalog's (every row's setting is a key config/
    quality.toml shows).  `catalog` is check()'s seen dict (None: the shipped file's keys are not checked)."""
    if data is None:
        try:
            data = SM.load(root / "data" / "setting-measurements.json")
        except ValueError as e:
            return [str(e)]
    problems = [f"the measurements: {p}" for p in SM.problems(data, root)]
    if catalog is None:
        return problems
    for i, row in enumerate(data.get("measurements") or []):
        if not isinstance(row, dict):
            continue
        setting = row.get("setting")
        if isinstance(setting, str) and setting.strip() and setting.strip() not in catalog:
            problems.append(f"measurement #{i + 1}: {setting.strip()!r} is not a setting config/quality.toml "
                            f"shows - a number under a key the page does not draw is a number nobody reads")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="check config/quality.toml and data/setting-measurements.json "
                                             "against config/settings.toml")
    ap.add_argument("--quality", help="the setting catalog to check (default: config/quality.toml)")
    ap.add_argument("--settings", help="the settings schema to check against (default: config/settings.toml)")
    ap.add_argument("--measurements", help="the measurements table to check "
                                           "(default: data/setting-measurements.json)")
    args = ap.parse_args(argv)
    try:
        quality = load_quality(args.quality)
    except ValueError as e:
        print(f"FAIL: {e}")
        return 1
    schema = None
    if args.settings:
        try:
            schema = settings_schema.load_schema(args.settings)
        except ValueError as e:
            print(f"FAIL: the settings schema cannot be read: {e}")
            return 1
    try:
        measurements = SM.load(args.measurements)
    except ValueError as e:
        print(f"FAIL: {e}")
        return 1
    problems = check(quality, schema, measurements)
    for p in problems:
        print(f"FAIL: {p}")
    if problems:
        return 1
    print(f"OK: {args.quality or 'config/quality.toml'} and {args.measurements or 'data/setting-measurements.json'}"
          f" - every row keyed, sourced and complete ({len(quality.get('setting') or [])} settings, "
          f"{len(measurements.get('measurements') or [])} measurements)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())