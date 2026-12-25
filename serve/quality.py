"""serve/quality.py - the "Speed and accuracy" page's data (PLAN-settings-quality-page-1 item 3;
PLAN-settings-quality-page-2 item 4: the numbers come from data/setting-measurements.json).

Two files, joined: config/quality.toml is the setting catalog (the key, the sentence, the default, the
kind) and data/setting-measurements.json is the table the measuring tools write (one row per measurement
of one setting at one value on one card class - tools/setting_measurements.py holds its schema, and
tools/quality_check.py gates both).  Neither file's numbers are re-typed here: this module only reads them,
joins them with this server's facts and answers.

    GET /api/quality  ->  {"card_class": str | None, "settings": [...],
                           "table_error": str | None, "measurements_error": str | None}

Per key: the value the run config's "settings" block holds (the schema's default where the block leaves it
out), where the key is set, and the measurements - this server's own card class's rows first (the page
marks them), the rest in the file's order; a setting with no row for this server's class says "not measured
on your card".  Read-only: changing a value from the page is part 3, and nothing here writes.

Degrades, never a 500: a catalog that cannot be read answers table_error and no settings; a measurements
file that cannot be read answers measurements_error and every setting with no measurement.  The files
themselves are the checker's gate (tools/quality_check.py), not this module's.
"""
from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import settings_schema  # noqa: E402  (tools/settings_schema.py: the schema's defaults and the old forms)
import setting_measurements as SM  # noqa: E402  (tools/setting_measurements.py: the measurements file's schema)
from serve import models  # noqa: E402  (serve/models.py: the one reader of a run config)

QUALITY_PATH = ROOT / "config" / "quality.toml"
MEASUREMENTS_PATH = SM.MEASUREMENTS_PATH

# The card classes a card name says a box has (the telemetry's gpu_name, as the Monitor reads it:
# "Tesla P40", "AMD Radeon RX 9070 XT", "Apple M3 Max", several joined with " + "), onto the classes
# data/setting-measurements.json names.  The first card of the name that matches is this server's class;
# None when none matches (the page then lists every measurement, none first, and says the class is not
# known).
CLASS_PATTERNS = (
    (re.compile(r"\bp40\b"), "sm_61"),
    (re.compile(r"\bp100\b"), "sm_60"),
    (re.compile(r"\bv100\b"), "sm_70"),
    (re.compile(r"\ba100\b"), "sm_80"),
    (re.compile(r"\bh100\b"), "sm_90"),
    (re.compile(r"\bt4\b"), "sm_75"),
    (re.compile(r"\b(?:9070|r9700|gfx1201)\b"), "gfx1201"),
    (re.compile(r"\bgfx1151\b|\b8060s\b"), "gfx1151"),
    (re.compile(r"\bgfx1103\b|\b780m\b"), "gfx1103"),
    (re.compile(r"\bgfx1100\b"), "gfx1100"),
    (re.compile(r"\bgfx1030\b|\b6800\b|\b6900\b"), "gfx1030"),
    (re.compile(r"\bapple\b|\bm\d ?(max|ultra|pro)\b"), "metal"),
)

# The class in the page's words (the row's card_class is the token; the reader wants the card too).
CLASS_LABELS = {"sm_60": "Tesla P100 (sm_60)", "sm_61": "Tesla P40 (sm_61)", "sm_70": "Volta (sm_70)",
                "sm_75": "Tesla T4 (sm_75)", "sm_80": "A100 (sm_80)", "sm_86": "Ampere (sm_86)",
                "sm_89": "Ada (sm_89)", "sm_90": "Hopper (sm_90)", "gfx1030": "RDNA 2 (gfx1030)",
                "gfx1100": "RDNA 3 (gfx1100)", "gfx1101": "RDNA 3 (gfx1101)",
                "gfx1103": "Radeon 780M (gfx1103)",
                "gfx1151": "Strix Halo (gfx1151)", "gfx1201": "RX 9070 XT (gfx1201)",
                "metal": "Apple Silicon (Metal family)"}

_MISSING = object()          # (_walk's answer for a key that is not there)


def load_table(path=None) -> list:
    """config/quality.toml's [[setting]] rows - the catalog, no measurements; ValueError on a table that is
    not one (the endpoint says so in table_error; tools/quality_check.py is the gate on the file itself)."""
    path = Path(path) if path is not None else QUALITY_PATH
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ValueError(f"cannot read the quality table: {e}") from e
    rows = data.get("setting")
    if data.get("schema") != 1 or not isinstance(rows, list):
        raise ValueError("the quality table is not schema = 1 with [[setting]] rows")
    return rows


def load_measurements(path=None) -> list:
    """data/setting-measurements.json's rows, in the file's order; ValueError on a file that is not one
    (the endpoint says so in measurements_error and answers with no measurement - the catalog still shows,
    so a broken numbers file does not take the page's settings with it)."""
    return SM.load(path).get("measurements") or []


def by_setting(rows) -> dict:
    """The measurements keyed by setting, each list in the file's order."""
    out: dict = {}
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("setting"), str):
            out.setdefault(row["setting"], []).append(row)
    return out


def card_class_of(gpu_name) -> str | None:
    """This server's card class from the card name(s) the telemetry reads, or None when no card matches a
    class the table measures (the page then lists every measurement, none first)."""
    if not gpu_name:
        return None
    for card in str(gpu_name).split("+"):
        low = card.strip().lower()
        for pattern, label in CLASS_PATTERNS:
            if pattern.search(low):
                return label
    return None


def card_label(card_class) -> str:
    """A card class in the page's words (the class the row carries, with the card it names)."""
    return CLASS_LABELS.get(card_class, card_class or "")


def _walk(block, key):
    """The value a dotted key names in a settings dict (turbo.level.drop), _MISSING when any part is
    not there - the raw block's shape, no validation (the start's is; this only reads)."""
    cur = block
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return _MISSING
        cur = cur[part]
    return cur


def value_of(block, key, defaults):
    """(value, set): the run config's "settings" block's value for the dotted key and whether the block
    names it; the schema's default (settings_schema.defaults()' shape) where it does not - (None, False)
    when the schema gives the key no default either."""
    got = _walk(block if isinstance(block, dict) else {}, key)
    if got is not _MISSING:
        return got, True
    want = _walk(defaults if isinstance(defaults, dict) else {}, key)
    return (None if want is _MISSING else want), False


def where_to_set(key, schema) -> str:
    """Where the key is set, in words: the config's "settings" block, and the old forms the schema names
    for it (settings_schema.where_to_set) when it names any - the plan's "this part only shows where to
    set it"."""
    where = f'the config\'s "settings" block ("{key}")'
    if schema is not None:
        forms = settings_schema.where_to_set(key.split(".")[0], schema)
        if forms:
            where += f" - or {forms}"
    return where


def info(svc) -> dict:
    """The page's answer for this server: the catalog, each key's value in the run config's "settings"
    block (or the schema's default), where to set it, the measurements for that key, and the card class
    the telemetry reads.  A server with no run config shows every key at its default; nothing here
    writes."""
    out = {"card_class": None, "settings": [], "table_error": None, "measurements_error": None}
    try:
        rows = load_table()
    except ValueError as e:
        out["table_error"] = str(e)
        rows = []
    try:
        measured = by_setting(load_measurements())
    except ValueError as e:
        out["measurements_error"] = str(e)
        measured = {}
    try:
        schema = settings_schema.load_schema()
        defaults = settings_schema.defaults(schema)
    except ValueError:                   # (settings_schema.SettingsError is one; a schema that cannot be
        schema, defaults = None, {}      #  read: the defaults ride the catalog's own)
    cfg = models.read(Path(svc.config_path)) if getattr(svc, "config_path", None) else {}
    block = cfg.get("settings")
    if not isinstance(block, dict):
        block = {}
    for row in rows:
        key = row.get("key")
        if not isinstance(key, str) or not key:
            continue
        value, set_ = value_of(block, key, defaults)
        out["settings"].append({"key": key, "kind": row.get("kind"), "doc": row.get("doc"),
                                "default": row.get("default"), "value": value, "set": set_,
                                "where": where_to_set(key, schema),
                                "measured": [dict(m, label=card_label(m.get("card_class")))
                                             for m in measured.get(key, [])]})
    gpu_name = None
    tel = getattr(svc, "telemetry", None)
    if tel is not None:
        try:
            gpu_name = (tel.snapshot().get("static") or {}).get("gpu_name")
        except Exception:   # noqa: BLE001  - a telemetry hiccup must not decide the page
            gpu_name = None
    out["card_class"] = card_class_of(gpu_name)
    return out