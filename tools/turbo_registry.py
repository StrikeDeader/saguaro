"""tools/turbo_registry.py - the Turbo registry (PLAN-p6-turbo item 1; SPEC DET-6, D-034): the one list of every
lossy speed mode Saguaro knows, each with the config key that sets its level, its level range and the words the
page shows for it.

    from turbo_registry import MODES, available, enabled, resolve, label, mode_of

Turbo is the one lossy mode (DET-6): "fast mode" and Turbo are the same thing, named Turbo.  The rules this
module holds, in one place, so the server, the setup and the page cannot drift:

  * availability - the model's config makes Turbo available and sets its level:
    `settings: {"turbo": {"available": true, "level": {"drop": 3, "skip": "off"}}}` (config/settings.toml's
    turbo keys).  With `available` false or absent the page shows no button and a request asking for Turbo is
    refused (ERR-2).  Allowed on any quant, Q8_0 included (DET-1): nothing here looks at the quant.
  * opt-in - a chat opts in with the page's per-chat Turbo button (chats start off) and an API request with its
    own `turbo` field; the config's level is the CEILING a request runs at, never a floor it is pushed up to
    (resolve()).  Nothing lossy runs unless the request's chat opted in AND the config makes it available.
  * labels - every reply made in Turbo carries what it was made with (label(), features(), fingerprint()): a
    lossy answer is never mistaken for an exact one.
  * caches - a cache entry made under Turbo is tagged with its mode and never reused by an exact chat, and the
    reverse (mode_of(), LIFE-I5).

What is NOT here: the Turbo button's engine settings (serve/models.py's turbo_patch - the context, the drafter,
the SAGUARO_*_MISS_SKIP_* / *_RESIDENT_TOPK rows of docs/SETTINGS.md).  Those are the model's start, written
into the config and undone by switching the button off; they are not a per-request level and they are not
something a chat opts into.  The modes below are the ones that ride on a request.

CPU only, no engine, no GPU:  python -m unittest tools.test_turbo_registry -v
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

EXACT = "exact"                       # a request / cache entry with no lossy part (mode_of's exact half)
TURBO = "turbo"                       # ... its Turbo half
LEVEL_KEYS = ("drop", "skip")         # the level's fields, in the order the label reads them


class Mode(NamedTuple):
    """One lossy feature: what it is called, where its level lives, what it bends and what it costs."""
    name: str                         # "drop", "skip" - the level's key and the registry's own name for it
    config_key: str                   # its key in the config's "settings" block ("turbo.level.drop")
    wire: str                         # the engine request line's key that carries it ("turbo_drop")
    bends: str                        # what it does to the output, in the words a person reads
    cost: str                         # the measured quality cost (docs/SETTINGS.md's rows carry the numbers)
    families: tuple                   # the engine families it applies to; () = every family that has the part
    lo: int | None                    # an integer level's low end (None: not an integer level)
    hi: int | None                    # ... and its high end
    choices: tuple                    # a word level's words (None: not a word level)
    default: object                   # the level with nothing set: the exact one
    words: tuple                      # ((value, the page's words), ...) for a word level; () for an integer one

    def on(self, value) -> bool:
        """Whether this feature is ON at `value` (0 and "off" are the exact one)."""
        if self.choices is not None:
            return isinstance(value, str) and value in self.choices and value != self.default
        return isinstance(value, int) and not isinstance(value, bool) and value > 0

    def clamp(self, value):
        """`value` as a level this mode accepts: out of range or the wrong shape reads as its default (the
        exact one - a bad level never turns a lossy feature on by accident)."""
        if self.choices is not None:
            v = value.strip().lower() if isinstance(value, str) else None
            return v if v in self.choices else self.default
        if isinstance(value, str) and value.strip().lstrip("+-").isdigit():
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int):
            return self.default
        return max(self.lo, min(self.hi, value))

    def label_of(self, value) -> str:
        """The words the page shows for this feature at `value` ("" when it is off: nothing to say)."""
        if not self.on(value):
            return ""
        if self.choices is not None:
            return dict(self.words).get(value, value)
        return f"-{value} experts"

    def feature(self, value) -> str:
        """The feature as one token of the lossy label (`X-Saguaro-Lossy`): "drop=3", "skip=ram"."""
        return f"{self.name}={self.clamp(value)}"


# The registry.  Today's two lossy features, the keys serve/turbo_live.py puts on the engine's request line
# (turbo_drop / turbo_skip) and serve/web/turbo-core.js offers per chat; their ranges are that module's own
# (DROP_MAX, SKIP_LEVELS) and tools/test_turbo_registry.py pins the two together.
MODES = (
    Mode(name="drop", config_key="turbo.level.drop", wire="turbo_drop",
         bends="a token runs its route without its N lightest routed experts, the kept weights renormalised",
         cost="GLM Maya-M-Derisked 4 of 8: 33.2 -> 38.8 tok/s, a three.js page still parsing (docs/SETTINGS.md, "
              "SAGUARO_GLM_RESIDENT_TOPK); 3 of 8 rambled on Maya-XS, which is why the smallest quants keep every "
              "expert (serve/models.py TURBO_NO_TOPK)",
         families=("glm", "deepseek", "minimax", "qfn"), lo=0, hi=9, choices=None, default=0, words=()),
    Mode(name="skip", config_key="turbo.level.skip", wire="turbo_skip",
         bends="an expert the SSD tier would serve (\"ssd\"), or one VRAM does not hold (\"ram\"), is left out",
         cost="the RAM level can break answers - only where almost everything is on the card "
              "(serve/web/turbo-core.js TURBO_SKIPS; docs/SETTINGS.md's *_RAM_SKIP_* / *_MISS_SKIP_* rows)",
         families=("glm", "deepseek", "minimax"), lo=None, hi=None, choices=("off", "ssd", "ram"),
         default="off", words=(("off", ""), ("ssd", "no SSD"), ("ram", "VRAM only"))),
)

BY_NAME = {m.name: m for m in MODES}


def _turbo(cfg) -> dict:
    """A config's `settings.turbo` table, {} where there is none (a config that is not a dict, or whose
    "settings" is not a table, has none: every read below then says "nothing set")."""
    s = cfg.get("settings") if isinstance(cfg, dict) else None
    t = s.get("turbo") if isinstance(s, dict) else None
    return t if isinstance(t, dict) else {}


def mode(name: str) -> Mode | None:
    """The registry's entry called `name`, else None."""
    return BY_NAME.get(name)


def declared(cfg) -> bool:
    """Whether the config's "settings" block carries a "turbo" table at all (its availability and level)."""
    s = cfg.get("settings") if isinstance(cfg, dict) else None
    return isinstance(s, dict) and isinstance(s.get("turbo"), dict)


def available(cfg) -> bool:
    """Whether the model's config makes Turbo available (DET-6): `settings.turbo.available` true.  A config
    that says nothing, is not a dict, or carries a wrong shape reads as NOT available - the button is not
    shown and a request asking for Turbo is refused (ERR-2)."""
    t = _turbo(cfg)
    return t.get("available") is True


def level_of(cfg) -> dict:
    """The model's Turbo level as {"drop": int, "skip": str} - the config's `settings.turbo.level`, every mode
    at its default when the config says nothing, and a value the registry cannot accept read as its default
    (a hand-edited config never turns a lossy feature on by accident)."""
    lvl = _turbo(cfg).get("level")
    lvl = lvl if isinstance(lvl, dict) else {}
    return {m.name: m.clamp(lvl.get(m.name, m.default)) for m in MODES}


def problems(cfg) -> list:
    """The config's `settings.turbo` values the registry cannot carry, as messages ("" list: a config this
    module can read).  The schema (config/settings.toml) is what refuses a bad value at a start; this is the
    registry's own read of the same range, for a config that never went through it."""
    s = cfg.get("settings") if isinstance(cfg, dict) else None
    t = s.get("turbo") if isinstance(s, dict) else None
    if t is None:
        return []
    if not isinstance(t, dict):
        return ["turbo: a JSON object {available, level}"]
    lvl = t.get("level")
    if lvl is None:
        return []
    if not isinstance(lvl, dict):
        return ["turbo.level: a JSON object"]
    out = []
    for m in MODES:
        if m.name not in lvl:
            continue
        v = lvl[m.name]
        if m.choices is not None:
            if not (isinstance(v, str) and v.strip().lower() in m.choices):
                out.append(f"turbo.level.{m.name}: one of {', '.join(m.choices)}")
        elif isinstance(v, bool) or not isinstance(v, int) or not m.lo <= v <= m.hi:
            out.append(f"turbo.level.{m.name}: a whole number {m.lo}..{m.hi}")
    return out


def on(level) -> bool:
    """Whether a level dict has anything lossy in it (the exact one is None, {} or all-default)."""
    if not isinstance(level, dict):
        return False
    return any(m.on(level.get(m.name, m.default)) for m in MODES)


def opt_in(value):
    """What a request's / a chat's `turbo` field asks for, as a level dict or None (off):
    `true` asks for the model's level (the caller fills it in - resolve()), a dict names the parts it wants,
    false / None / an empty dict is off.  A wrong shape is a ValueError naming the field (the handler's 400)."""
    if value is None or value is False:
        return None
    if value is True:
        return {}
    if not isinstance(value, dict):
        raise ValueError('turbo: true, or {"drop": N, "skip": "off"|"ssd"|"ram"}')
    out = {}
    for m in MODES:
        if m.name in value and value[m.name] is not None:
            v = m.clamp(value[m.name])
            if m.on(v):
                out[m.name] = v
    return out or None


def resolve(cfg, request) -> dict | None:
    """The level THIS request runs Turbo at, or None (exact).  `request` is the request's (or the chat's) `turbo`
    field: `true` (the model's level), a level dict naming the parts it wants, or nothing (off).  The answer is
    the ask at the model's config level as its ceiling - and only where the config makes Turbo available at all:
    nothing lossy runs unless the request's chat opted in AND the config makes it available (DET-6).  A config
    that makes Turbo available but sets no level refuses a lossy ask (ValueError, the handler's 400) instead of
    reading the missing level as drop 0 and answering exact, unlabelled (p6-turbo N1)."""
    top = level_of(cfg)
    want = dict(top) if request is True else opt_in(request)
    if want is None or not available(cfg):
        return None
    if not isinstance(_turbo(cfg).get("level"), dict) \
            and any(m.on(want.get(m.name, m.default)) for m in MODES):
        raise ValueError('turbo: this model\'s config makes Turbo available but sets no level '
                         '(settings: {"turbo": {"available": true, "level": {...}}})')
    out = {}
    for m in MODES:
        asked = want.get(m.name)
        if asked is None:
            continue                       # (the request did not ask for this part: it stays off for it)
        # an integer level runs at the config's level as its ceiling (D-034: the level is the config's); a word
        # level has no ordering ("ssd" and "ram" are the same loss), so the request names the part it wants
        v = m.clamp(min(asked, top[m.name])) if m.choices is None else asked
        if m.on(v):
            out[m.name] = v
    return out or None


def enabled(cfg, request) -> bool:
    """Whether lossy compute may run for this request: its chat opted in AND the config makes Turbo available."""
    return resolve(cfg, request) is not None


def features(level) -> list:
    """The level's lossy features as tokens (`X-Saguaro-Lossy`'s value): ["drop=3", "skip=ram"], [] exact."""
    r = resolve_or_level(level)
    return [m.feature(r[m.name]) for m in MODES if m.on(r.get(m.name, m.default))]


def resolve_or_level(level) -> dict:
    """A level as a dict every mode is present in (the registry's own read of a partial one)."""
    lvl = level if isinstance(level, dict) else {}
    return {m.name: m.clamp(lvl.get(m.name, m.default)) for m in MODES}


def label(level) -> str:
    """The words a Turbo reply carries - the page's and the API's, the same: "Turbo · -3 experts · no SSD",
    "" for an exact one (no label: an exact reply says nothing)."""
    r = resolve_or_level(level)
    parts = [m.label_of(r[m.name]) for m in MODES]
    parts = [p for p in parts if p]
    return ("Turbo · " + " · ".join(parts)) if parts else ""


def mode_of(level) -> str:
    """The cache mode a level belongs to: TURBO where anything is lossy, else EXACT (LIFE-I5: a Turbo entry
    and an exact one are never the same cache entry)."""
    return TURBO if on(level) else EXACT


def fingerprint(level) -> str:
    """The response's `system_fingerprint` for a reply made at `level` (DET-6's per-request label): the mode
    and, when lossy, exactly what was bent - so two clients can tell an exact answer from a Turbo one."""
    f = features(level)
    return "saguaro-turbo:" + ",".join(f) if f else "saguaro-exact"


def lossy_header(level) -> str | None:
    """The `X-Saguaro-Lossy` response header's value for a reply made at `level`, else None (an exact reply
    sends no such header: the response is byte for byte what it was)."""
    f = features(level)
    return ",".join(f) if f else None


# ---------------------------------------------------------------- the stock update's migration (PLAN-p6-turbo item 2)
# Today's Turbo level for a model lives in the live sidecar beside its config (<config>.turbo.json,
# serve/server.py's set_turbo_default): {"drop": 3, "skip": "off"}.  The config itself says nothing about
# whether its model may run Turbo, so the stock update folds that sidecar into the config's settings block:
# `turbo: {available: true, level: {...}}`.  The sidecar stays (it is still the page's own default for the
# app's chats); only the config gains the declaration.


def sidecar_path(cfg_path) -> Path | None:
    """The live Turbo sidecar beside a config (<config>.turbo.json; serve/models.py's and config_names.py's
    own rule), else None for a path that is not one."""
    p = Path(str(cfg_path))
    if p.suffix.lower() != ".json":
        return None
    return p.with_name(p.name[: -len(".json")] + ".turbo.json")


def sidecar_level(cfg_path) -> dict | None:
    """The level the sidecar beside `cfg_path` holds, or None (no sidecar, or one that says nothing)."""
    p = sidecar_path(cfg_path)
    if p is None or not p.is_file():
        return None
    try:
        v = json.loads(p.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(v, dict) or not on(v):
        return None
    return resolve_or_level(v)


def migrate_turbo_config(cfg, live=None, cfg_path=None) -> bool:
    """A config's Turbo declaration written into it (PLAN-p6-turbo item 2; the stock update's per-config
    migration, saguaro.py's do_update): `settings.turbo = {available: true, level: {...}}`.  The level is the
    config's own where it already names one, and the model's live Turbo today (`live` - the sidecar's level, or
    the one beside `cfg_path`) for every part it does not.

    Idempotent: a config that already says whether Turbo is available (`available` true or false - a hand
    switched off stays off) is never touched again, and a model with no live Turbo level is left alone
    (nothing says its config makes Turbo available - the button stays hidden).  True when the config changed."""
    if not isinstance(cfg, dict) or _turbo(cfg).get("available") is not None:
        return False
    if "settings" in cfg and not isinstance(cfg["settings"], dict):
        return False                       # (a "settings" that is not a table: not ours to rewrite)
    lvl = live if isinstance(live, dict) else None
    if lvl is None:
        lvl = sidecar_level(cfg_path) if cfg_path is not None else None
    if not on(lvl):
        return False
    settings = cfg.get("settings")
    settings = settings if isinstance(settings, dict) else {}
    turbo = settings.get("turbo")
    turbo = dict(turbo) if isinstance(turbo, dict) else {}
    turbo["available"] = True
    own = turbo.get("level")
    own = own if isinstance(own, dict) else {}
    level = {}
    for m in MODES:                       # (every mode present, in range: the config's own where it says one)
        v = m.clamp(own.get(m.name, m.default))
        level[m.name] = v if m.on(v) else m.clamp(lvl.get(m.name, m.default))
    turbo["level"] = level
    settings["turbo"] = turbo
    cfg["settings"] = settings
    return True