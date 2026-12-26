#!/usr/bin/env python3
"""tools/card_tests/rc2_window/loads.py - the rc2 window's LOAD PLAN (PLAN-rc2-window-faster.md): which
loads the run starts, what each one measures, what each is expected to cost, and the record book that
shares a load between the steps that need it.

The window's wall time is model loads, and the production model is offline for the whole of it, so the
length matters.  Three rules live here:

  * ONE LOAD, SEVERAL MEASUREMENTS - the greedy identity answer, the speed answers and the one-chat and
    two-chat runs of one arm share ONE server.  A load's measure list is the UNION of everything every
    selected step asked of that arm (merge_loads), so a step that runs alone still finds the whole arm.
    The layout matrix is the exception: its arms alternate over --matrix-rounds loads of their own.
  * THE DEFAULT ARM IS MEASURED ONCE PER MODEL - the run's default (the config's own settings, no
    override) is the arm of every switch whose real default IS that setting.  That is READ OFF THE CODE the
    switch table cites (default_side / verify_evidence), never assumed: a citation that does not resolve to
    the switch's own getenv-reading function in the tree makes the switch unshared, so both sides load.  Every
    Glimmer arm whose overrides change nothing is the default arm too (is_default_arm).
  * A SECOND DEFAULT LOAD AT THE END OF EACH MODEL'S BLOCK - the drift pair.  Two default loads of the same
    settings bracket the box's drift; a verdict whose claimed gain is inside that drift is "not decided",
    never "faster" (apply_drift, read by window.py's summary).

Nothing here starts a server or touches a GPU: this is the plan, the cost model --plan prints and the
record book under <out>/shared/.  steps.py runs the loads; window.py prints the plan and writes the
summary.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(ROOT / "tools" / "card_tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools" / "card_tests"))
import cardrun  # noqa: E402

STEP_ORDER = ("device-parity", "files-load", "switches", "layouts", "glimmer")

# ------------------------------------------------------------------------------------------- the cost model
# Expected minutes per load (--plan).  Calibrated on ref/REPORT-rc2-window-scripts.md's per-step minutes
# for mangonel's 4xT4 (its files-load 1.5-3 h over 11 offered GGUFs of ~28 GB, its switches 2-3 h over 30
# loads, its layouts 1-1.5 h, its glimmer 45-75 min); --plan-minutes NAME=SEC overrides any of them on a
# box with better numbers.  They are an estimate, not a measurement: the run's own seconds per load land in
# <out>/shared/*.json and in results.jsonl.
COST = {
    "device_parity_min": 30.0,    # step 1: the four ctest invocations
    "load_nc_min": 4.0,           # one NemoChonk load on the window's cards
    "load_gl_min": 5.0,           # one Glimmer load
    "load_file_min": 12.0,        # one offered GGUF (~28 GB, over a card pair)
    "answer_min_512": 2.0,        # one greedy answer of 512 tokens (prefill included)
    "read_min_1k": 0.2,           # 1,024 tokens of a new prompt read
    "two_chat": 1.5,              # two concurrent chats cost this x one chat, not 2 x
}
COST_KEYS = tuple(COST)

SLUG_RE = re.compile(r"[^a-z0-9._-]+")


def machine_of(a) -> str:
    """The machine this run measures: --machine when named, else the card count's own - one card "single", two
    "pair", three or more "quad".  The layout arms of the other machines are skipped."""
    named = getattr(a, "machine", None) or "auto"
    if named != "auto":
        return named
    n = len([c for c in str(a.cards).split(",") if c.strip()])
    return "single" if n <= 1 else ("pair" if n == 2 else "quad")


def arm_on_machine(arm: dict, machine: str) -> bool:
    """A layout arm belongs to this machine when its "machine" names it (a name or a list of names); an arm with no
    "machine" runs on every machine."""
    want = arm.get("machine")
    return want is None or (want == machine if isinstance(want, str) else machine in want)


def read_sizes(a) -> list:
    """--read-sizes as integers; ValueError when it is not a comma list of them."""
    try:
        return [int(x) for x in str(getattr(a, "read_sizes", "") or "").split(",") if x.strip()]
    except ValueError:
        raise ValueError(f"--read-sizes {a.read_sizes!r} is not a comma list of integers") from None


def slug(text) -> str:
    s = SLUG_RE.sub("-", str(text).strip().lower())
    return s.strip("-") or "x"


def select_steps(spec) -> list:
    """The step names (or numbers) of --steps, in run order; ValueError on an unknown token."""
    out = []
    for token in str(spec).split(","):
        token = token.strip()
        if not token:
            continue
        name = {str(i + 1): n for i, n in enumerate(STEP_ORDER)}.get(token, token)
        if name not in STEP_ORDER:
            raise ValueError(f"unknown step {token!r} (names: {', '.join(STEP_ORDER)}; numbers 1-5)")
        if name not in out:
            out.append(name)
    return [s for s in STEP_ORDER if s in out]


def parse_minutes(specs) -> dict:
    """--plan-minutes NAME=MINUTES,NAME=MINUTES -> the cost model with those entries replaced."""
    cost = dict(COST)
    for spec in specs or []:
        name, _, value = str(spec).partition("=")
        name = name.strip()
        if name not in cost:
            raise ValueError(f"--plan-minutes {name!r} is not one of {', '.join(COST_KEYS)}")
        cost[name] = float(value)
    return cost


# ------------------------------------------------------------------------------------------- measures
def m_id(tokens, done: bool = False) -> dict:
    """One greedy answer of `tokens`: its text (the identity arm) and, when `done`, the engine's done line."""
    return {"kind": "id", "tokens": int(tokens), "done": bool(done)}


def m_speed(tokens, rounds: int) -> dict:
    """`rounds` greedy answers of `tokens`: the speed arm (each answer's text and tokens/s)."""
    return {"kind": "speed", "tokens": int(tokens), "rounds": int(rounds)}


def m_chats(tokens, n: int, busy: bool = False) -> dict:
    """n concurrent greedy answers of `tokens`, the per-card busy % sampled beside them when `busy`."""
    return {"kind": "chats", "tokens": int(tokens), "n": int(n), "busy": bool(busy)}


def m_decode(max_tokens, n: int) -> dict:
    """The matrix's decode of n chats: tokens/s, busy %, the step's ms and the drafter off the done line."""
    return {"kind": "decode", "max_tokens": int(max_tokens), "n": int(n)}


def m_read(size, seed: str) -> dict:
    """The matrix's read of a NEW prompt of `size` tokens."""
    return {"kind": "read", "size": int(size), "seed": seed}


def measure_key(m: dict) -> str:
    """A measure's identity: what it asks for, not how the answer is dressed.  The `done` flag of an
    identity measure is left out on purpose - the engine's done line is read off the same request whether a
    step asked for it or not, so an arm that wants the done line and one that does not SHARE the answer."""
    return json.dumps({k: v for k, v in m.items() if k != "done"}, sort_keys=True)


def covers(have: list, want: list) -> bool:
    """True when every measure of `want` has its own result in `have` (a cached load may serve a step that
    asks for less than it measured; never the other way round)."""
    keys = {measure_key(m) for m in have or []}
    return all(measure_key(m) in keys for m in want or [])


# ------------------------------------------------------------------------------------------- the arms
def _overrides(d: dict | None) -> dict:
    d = d or {}
    return {"args": dict(d.get("args") or {}), "env": {str(k): str(v) for k, v in (d.get("env") or {}).items()},
            "keys": dict(d.get("keys") or {})}


def arm_overrides(arm: dict) -> dict:
    """An arm of switches.json / layouts.json as the Server's override dict."""
    return _overrides(arm)


def effective(cfg: dict, overrides: dict | None) -> dict:
    """The config with an arm's overrides applied (steps.Server's surgery, the same calls) - so an arm that
    sets what the config already says compares equal to the config itself."""
    c = json.loads(json.dumps(cfg))
    o = overrides or {}
    for key, value in (o.get("keys") or {}).items():
        c[key] = value
    if o.get("args"):
        args = list(c.get("args") or [])
        for flag, value in o["args"].items():
            args = cardrun.set_flag(args, flag, value)
        c["args"] = args
    if o.get("env"):
        env = dict(c.get("env") or {})
        env.update(o["env"])
        c["env"] = env
    return c


def is_default_arm(cfg: dict, overrides: dict | None) -> bool:
    """True when an arm's overrides change nothing about the config: the arm IS today's default, so its
    measurements can come from the model's one default load instead of a load of its own."""
    o = overrides or {}
    if not (o.get("keys") or o.get("args") or o.get("env")):
        return True
    try:
        return effective(cfg, o) == cfg
    except (ValueError, TypeError):
        return False


def verify_evidence(cite: str, name: str) -> tuple:
    """(ok, why) for a switch table's default_evidence.  The form is "path:marker": the marker names the
    function that reads the switch (its getenv), e.g. "models/glimmer/glm_model.cpp:fused_tp_switch", and
    the env var must appear within 12 lines of any mention of the marker - a function's name outlives the
    line the file's edits move its getenv to, a line number does not.  A "path:line" cite still resolves
    (the cited line and its +-4 neighbours must name the switch) for the tables' sake.  The table's claim
    about the code is checked, not trusted - an unreadable or unrelated citation makes the switch unshared
    (both sides load), never silently shared."""
    path, _, rest = str(cite or "").partition(":")
    rest = rest.strip()
    if not path or not rest:
        return False, f"the evidence {cite!r} is not a path:marker or path:line"
    p = ROOT / path
    if not p.is_file():
        return False, f"the evidence {path} is not in the tree"
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as e:
        return False, f"the evidence {path} cannot be read: {e}"
    if rest.isdigit():
        at = int(rest)
        window = lines[max(at - 4, 0):at + 3]
        if any(name in ln for ln in window):
            return True, f"{path}:{at} names {name}"
        return False, f"{path}:{at} does not name {name} (nearby lines do not either)"
    hits = [i for i, ln in enumerate(lines) if rest in ln]
    if not hits:
        return False, f"{path} has no {rest!r} - the evidence {cite!r} does not name {name}"
    for i in hits:
        if any(name in ln for ln in lines[i:min(i + 12, len(lines))]):
            return True, f"{path}:{i + 1} ({rest}) names {name}"
    return False, (f"{path}'s {rest!r} does not name {name} within 12 lines of any of its "
                   f"{len(hits)} mention(s)")


def default_side(sw: dict, cfg: dict) -> tuple:
    """(side, why) for a switch entry: which of its arms today's default IS - "off"/"on", or None when the
    table makes no claim, the claim is unverifiable, or the arm is not the config's default in any case.
    None means the switch loads both sides (the safe answer, the one the plan's "do not assume" wants)."""
    claim = str(sw.get("default_arm") or "").strip().lower()
    if claim not in ("off", "on"):
        return None, "the switch table claims no default arm"
    side = claim
    value = str((_overrides(sw.get(side)).get("env") or {}).get(_env_name(sw)) or "").strip()
    if value:
        want = str(sw.get("default_value") or "").strip()
        if want and value != want:
            return None, (f"the {side} arm sets {_env_name(sw)}={value}, the table's own default_value is "
                          f"{want!r} - the claim does not hold")
    ok, why = verify_evidence(sw.get("default_evidence"), _env_name(sw))
    if not ok:
        return None, why
    return side, why


def _env_name(sw: dict) -> str:
    """The env var a switch's arms turn (its one name, whichever side carries it)."""
    for side in ("off", "on"):
        env = _overrides(sw.get(side)).get("env") or {}
        if env:
            return next(iter(env))
    args = _overrides(sw.get("on")).get("args") or {}
    if args:
        return next(iter(args))
    return sw.get("item") or "?"


# ------------------------------------------------------------------------------------------- the plan
def build_loads(a, names, cfgs: dict, switches: list, layouts: list) -> list:
    """The loads the run starts, in run order: every load with its model, its overrides, the UNION of the
    measures every selected step asked of it, the switch sides it supplies, and its expected minutes.
    Pure - no server, no disk write - so --plan and the executor cannot drift apart."""
    names = select_steps(names) if isinstance(names, str) else [n for n in STEP_ORDER if n in names]
    raw = []

    def add(step, model, label, overrides, measures, role, **extra):
        raw.append({"step": step, "model": model, "label": label, "overrides": _overrides(overrides),
                    "measures": list(measures), "role": role, **extra})

    # -- step 2, files-load: one load per offered file (the ones off disk are recorded "not here yet")
    if "files-load" in names:
        for model, paths in (("nc", a.nc_files or []), ("gl", a.gl_files or [])):
            for f in paths:
                p = Path(f)
                here = p.is_file()
                add("files-load", model, f"file-{p.stem}",
                    # (a model-host config names its file in "pack", the other engines take the arg)
                    ({"keys": {"pack": str(p.resolve())}} if (cfgs.get(model) or {}).get("engine") == "model-host"
                     else {"args": {a.model_flag: str(p.resolve())}}) if here else {},
                    [m_id(a.answer_tokens)] if here else [],
                    {"kind": "file", "model": model, "file": str(f)},
                    file=str(f), present=here,
                    nbytes=p.stat().st_size if here else None)

    # -- step 3, switches: the side that IS today's default rides the model's default load; the other one
    #    loads (its --measure-rounds answers of --measure-tokens).  A "reload": false entry keeps today's
    #    shape - both sides' servers up at once, the rounds interleaved between them (one record, two sides).
    if "switches" in names:
        for sw in switches:
            model = sw.get("model", "nc")
            item = sw.get("item") or "?"
            if not cfgs.get(model):
                continue
            cfg = cfgs[model]
            speed = m_speed(a.measure_tokens, a.measure_rounds)
            side, why = default_side(sw, cfg)
            if not sw.get("reload", True):
                add("switches", model, f"{item}-pair", {},
                    [dict(speed, side="off"), dict(speed, side="on")],
                    {"kind": "switch-pair", "model": model, "item": item},
                    pair={"off": _overrides(sw.get("off")), "on": _overrides(sw.get("on"))},
                    supplies=[{"item": item, "side": "off"}, {"item": item, "side": "on"}],
                    default_side=side, default_why=why)
                continue
            if side:
                add("switches", model, "default", {}, [speed],
                    {"kind": "default", "model": model},
                    supplies=[{"item": item, "side": side}], default_side=side, default_why=why)
            for s in ("off", "on"):
                if s == side:
                    continue
                add("switches", model, f"{item}-{s}", sw.get(s), [speed],
                    {"kind": "switch", "model": model, "item": item, "side": s},
                    supplies=[{"item": item, "side": s}])

    # -- step 4, layouts: this machine's arms, --matrix-rounds loads each, the odd rounds reversed.  Never shared with
    #    another arm's load: the rounds alternate so that a drift in the box hits every arm alike
    if "layouts" in names:
        machine = machine_of(a)
        arms = [arm for arm in layouts if arm_on_machine(arm, machine) and cfgs.get(str(arm.get("model", "nc")))]
        try:
            sizes = read_sizes(a)
        except ValueError:
            sizes = []                               # (the step itself refuses it)
        for rnd in range(max(1, int(getattr(a, "matrix_rounds", 2)))):
            for arm in (arms if rnd % 2 == 0 else reversed(arms)):
                model, name = str(arm.get("model", "nc")), arm.get("name") or "arm"
                add("layouts", model, f"layout-{name}-r{rnd + 1}", arm_overrides(arm),
                    [m_decode(a.chat_tokens, int(n)) for n in (arm.get("chats") or [1, 2])]
                    + [m_read(size, f"{model}-{name}-r{rnd}-{size}") for size in sizes],
                    {"kind": "layout", "model": model, "item": f"{model}:{name}", "arm": name, "round": rnd},
                    arm=name, spec=arm)

    # -- step 5, glimmer: one verify load per row width, the undrafted and drafted identity loads, and the
    #    one/two-chat loads.  Arms that land on the same settings (the draft width's verify row and the
    #    drafted/chats arms, say) merge into ONE load by the group below.
    if "glimmer" in names and cfgs.get("gl"):
        cfg = cfgs["gl"]
        try:
            rows_spec = [int(x) for x in str(a.verify_rows).split(",") if x.strip()]
        except ValueError:
            rows_spec = []
        for rows_n in rows_spec:
            draft = max(rows_n - a.rows_offset, 1)
            add("glimmer", "gl", f"verify{rows_n}", {"keys": {"draft": draft}},
                [m_id(a.verify_tokens, done=True)],
                {"kind": "glimmer", "model": "gl", "item": f"gl:verify{rows_n}", "what": f"verify{rows_n}"},
                rows=rows_n, draft=draft)
        add("glimmer", "gl", "undrafted", {"keys": {"draft": 0}}, [m_id(a.verify_tokens)],
            {"kind": "glimmer", "model": "gl", "item": "gl:undrafted", "what": "undrafted"})
        add("glimmer", "gl", "drafted", {"keys": {"draft": a.draft_width}}, [m_id(a.verify_tokens)],
            {"kind": "glimmer", "model": "gl", "item": "gl:drafted", "what": "drafted"})
        for n in (1, 2):
            add("glimmer", "gl", f"chats{n}", {"keys": {"draft": a.draft_width}},
                [m_chats(a.chat_tokens, n, busy=True)],
                {"kind": "glimmer", "model": "gl", "item": f"gl:chats{n}", "what": f"chats{n}"})

    loads = merge_loads(raw, cfgs)
    add_drift(loads, names)
    assign_keys(loads)
    return loads


def load_inputs(a):
    """(cfgs, switches, layouts) as the plan reads them: the run configs (None when the argument is
    missing), the switch table and the layout table."""
    cfgs = {}
    for model, path in (("nc", getattr(a, "nc_config", None)), ("gl", getattr(a, "gl_config", None))):
        cfgs[model] = json.loads(Path(path).read_text(encoding="utf-8")) if path else None
    switches = json.loads(Path(a.switches).read_text(encoding="utf-8")) if getattr(a, "switches", None) else []
    layouts = json.loads(Path(a.layouts).read_text(encoding="utf-8")) if getattr(a, "layouts", None) else []
    return cfgs, switches, layouts


def cost_of(a) -> dict:
    return parse_minutes(getattr(a, "plan_minutes", None))


def plan_for(a) -> list:
    """The run's loads, from the runner's own arguments - the one place --plan and the steps both read."""
    cfgs, switches, layouts = load_inputs(a)
    return build_loads(a, select_steps(a.steps), cfgs, switches, layouts)


def _group_of(load: dict, cfgs: dict) -> tuple:
    """The sharing group: the model's DEFAULT group when the arm changes nothing, else the arm's own
    overrides.  Two loads in one group are one server.  A files-load file and a "reload": false pair are
    never the default group - a file is its own load, and a pair is two servers, not the model's arm."""
    kind = load["role"]["kind"]
    if kind == "default":
        return (load["model"], "default")
    if kind in ("file", "switch-pair"):
        return (load["model"], kind + "-" + hashlib.sha1(
            json.dumps(load["overrides"], sort_keys=True).encode()).hexdigest()[:8])
    if kind == "layout":                             # (every layout load is its own server)
        return (load["model"], f"{slug(load['label'])}-" + hashlib.sha1(
            json.dumps(load["overrides"], sort_keys=True).encode()).hexdigest()[:8])
    if is_default_arm(cfgs.get(load["model"]) or {}, load["overrides"]):
        return (load["model"], "default")
    return (load["model"], hashlib.sha1(json.dumps(load["overrides"], sort_keys=True).encode()).hexdigest()[:8])


def merge_loads(raw: list, cfgs: dict | None = None) -> list:
    """One load per (model, group): the measures UNIONed in order, the supplies merged, the steps and the
    arms it serves merged, the first load's label kept (the default arm's own label when a default load is
    in the group)."""
    cfgs = cfgs or {}
    out, index = [], {}
    for load in raw:
        group = _group_of(load, cfgs)
        key = index.get(group)
        if key is None:
            load = dict(load)
            load["measures"] = list(load["measures"])
            load["supplies"] = list(load.get("supplies") or [])
            load["serves"] = [load["role"]]
            load["steps"] = [load["step"]]
            load["group"] = group
            load["default"] = group[1] == "default"
            out.append(load)
            index[group] = load
            continue
        for m in load["measures"]:
            if not any(measure_key(m) == measure_key(x) for x in key["measures"]):
                key["measures"].append(m)
        for s in load.get("supplies") or []:
            if s not in key["supplies"]:
                key["supplies"].append(s)
        for role in [load["role"]]:
            if role not in key["serves"]:
                key["serves"].append(role)
        if load["step"] not in key["steps"]:
            key["steps"].append(load["step"])
        for field in ("pair", "rows", "draft", "arm", "file", "nbytes", "present", "cards"):
            if field in load and field not in key:
                key[field] = load[field]
    for load in out:
        load["steps"] = [s for s in STEP_ORDER if s in load["steps"]]
        load["group"] = f"{load['model']}-{load['group'][1]}"
    return out


def add_drift(loads: list, names) -> None:
    """The second default load at the END of each model's block (the drift pair): the same settings as the
    model's default arm, asking the same identity and speed answers again, so the pair's difference is the
    drift and nothing else.  A verdict whose gain is inside that difference is "not decided" (apply_drift).
    The block ends at the last SELECTED step that measures the model (NemoChonk: layouts; Glimmer: glimmer,
    or switches when only those ran)."""
    names = select_steps(names) if isinstance(names, str) else [n for n in STEP_ORDER if n in names]
    for model in ("nc", "gl"):
        first = next((l for l in loads if l["model"] == model and l.get("default") and not l.get("drift")),
                     None)
        if first is None:
            continue
        block = [s for s in names if s in ("switches", "layouts", "glimmer")
                 and any(l["model"] == model and s in l["steps"] for l in loads)]
        if not block:
            continue
        last = block[-1]
        keep = [m for m in first["measures"] if m["kind"] in ("id", "speed")]
        if not keep:
            # nothing to compare (the default arm measured no identity and no speed - a narrowed --steps):
            # no pair, no drift rule, and no server started for an empty load
            continue
        loads.append({"step": last, "model": model, "label": "default-drift", "overrides": {},
                      "measures": keep, "drift": True,
                      "role": {"kind": "default", "model": model},
                      "group": f"{model}-default-drift", "default": True, "steps": [last],
                      "supplies": [], "serves": [{"kind": "default", "model": model}]})


def assign_keys(loads: list) -> None:
    """One record name per load: "<model>-<label>", suffixed when two arms of one model share a label.
    Stable across runs (the plan is built from the same arguments), so a restart finds the same records."""
    used = set()
    for load in loads:
        base = f"{load['model']}-{slug(load['label'])}"
        key, n = base, 2
        while key in used:
            key, n = f"{base}-{n}", n + 1
        used.add(key)
        load["key"] = key


# ------------------------------------------------------------------------------------------- the minutes
def measure_min(m: dict, cost: dict) -> float:
    if m["kind"] == "read":
        return m["size"] / 1024.0 * cost["read_min_1k"]
    per = m.get("tokens", m.get("max_tokens")) / 512.0 * cost["answer_min_512"]
    if m["kind"] == "id":
        return per
    if m["kind"] == "speed":
        return per * m["rounds"]
    if m["kind"] in ("chats", "decode"):
        return per * (cost["two_chat"] if m["n"] >= 2 else 1.0)
    return per


def _load_key(load: dict, cost: dict) -> float:
    return cost["load_file_min"] if load["role"]["kind"] == "file" else \
        (cost["load_nc_min"] if load["model"] == "nc" else cost["load_gl_min"])


def load_min(load: dict, cost: dict) -> float:
    """One load's expected minutes: the load itself plus every measure it carries.  A "reload": false pair
    starts two servers, so it costs two loads."""
    if load.get("present") is False:
        return 0.0
    return (2 * _load_key(load, cost) if load.get("pair") else _load_key(load, cost)) \
        + sum(measure_min(m, cost) for m in load["measures"])


def lanes(loads: list, a) -> list:
    """The files-load lanes: EVERY offered file that is on disk lands in exactly one lane - pairing promotes
    files, it never filters them.  The files on disk that are small enough for a card PAIR
    (--card-mem-gb x 2, the box's 4 x T4 at about 15.5 GiB) split round-robin over the two card pairs
    (cards 0+1 on one socket, 2+3 on the other) and run two at a time; everything a pair left unplaced -
    too big for a pair, a box with fewer than four cards, or a fitting file pairing could not place (a
    one-file batch, or fitting indices with no even index) - runs one at a time on all the cards.  Speed
    numbers never pair (a measured run is alone on the box); only this pass/fail-and-answer step pairs."""
    files = [l for l in loads if l["role"]["kind"] == "file" and l.get("present")]
    if not files:
        return []
    cards = [c.strip() for c in str(a.cards).split(",") if c.strip()]
    cap = float(getattr(a, "pair_fit_gb", 0) or 0) or 2 * float(getattr(a, "card_mem_gb", 15.5))
    fits = [i for i, l in enumerate(files) if (l.get("nbytes") or 0) <= cap * (1024 ** 3)]
    out, placed = [], set()
    if len(cards) >= 4:
        lane_a = [dict(files[i], cards=f"{cards[0]},{cards[1]}") for i in fits if i % 2 == 0]
        lane_b = [dict(files[i], cards=f"{cards[2]},{cards[3]}") for i in fits if i % 2 == 1]
        if lane_a and lane_b:
            out += [lane_a, lane_b]
            placed.update(i for i in fits if i % 2 == 0)
            placed.update(i for i in fits if i % 2 == 1)
    out += [[dict(files[i], cards=None)] for i in range(len(files)) if i not in placed]
    return out


# ------------------------------------------------------------------------------------------- the plan text
def render_plan(a, loads: list, cost: dict) -> str:
    names = select_steps(a.steps)
    cards_of = {}
    for ln in lanes(loads, a):
        for l in ln:
            cards_of[l["key"]] = l.get("cards")
    lines = ["# rc2 card window - the plan: what this run loads, and what each load is expected to cost", ""]
    lines.append(f"cards {a.cards}; the cost model " + ", ".join(f"{k}={cost[k]:g}" for k in COST_KEYS)
                 + " (minutes; --plan-minutes NAME=MINUTES overrides)")
    lines.append("")
    total = 0.0
    n_loads = 0
    if "device-parity" in names:
        total += cost["device_parity_min"]
        lines.append(f"## step 1 device-parity - the four ctest invocations, no load: "
                     f"~{cost['device_parity_min']:g} min")
        lines.append("")
    for name in names:
        if name == "device-parity":
            continue
        # a load is listed under the step that RUNS it (the first step that needs it); the steps after it
        # reuse the record, so they only say so - the total counts every load once
        mine = [l for l in loads if name in l["steps"] and l["steps"][0] == name]
        reused = [l for l in loads if name in l["steps"] and l["steps"][0] != name]
        if not mine and not reused:
            continue
        lines.append(f"## step {STEP_ORDER.index(name) + 1} {name} - {len(mine)} "
                     f"{'load' if len(mine) == 1 else 'loads'}"
                     + (f" + {len(reused)} reused" if reused else ""))
        lines.append("")
        lines.append("| # | load | model | cards | measures | min |")
        lines.append("|---|------|-------|-------|----------|-----|")
        subtotal = 0.0
        for i, l in enumerate(mine, 1):
            mins = load_min(l, cost)
            subtotal += mins
            n_loads += 1
            note = ""
            if l.get("drift"):
                note = " (the drift pair - the model's default arm, measured again at the end)"
            elif l.get("present") is False:
                note = " (not here yet - recorded, not loaded)"
            elif l.get("default"):
                note = " (the shared default arm)"
            lines.append(f"| {i} | {l['label']}{note} | {l['model']} | {cards_of.get(l['key']) or 'all'} "
                         f"| {describe_measures(l)} | {mins:.1f} |")
        for l in reused:
            lines.append(f"| | {l['label']} (measured in step {STEP_ORDER.index(l['steps'][0]) + 1}, "
                         f"reused here) | {l['model']} | - | - | 0.0 |")
        total += subtotal
        lines.append(f"| | **subtotal** | | | | **{subtotal:.1f}** |")
        lines.append("")
    lines.append(f"TOTAL ~{total / 60:.2f} h ({total:.0f} min) over {n_loads} "
                 f"{'load' if n_loads == 1 else 'loads'}"
                 + (" + the device-parity ctests" if "device-parity" in names else ""))
    wall = wall_minutes(loads, a, cost)
    if wall is not None and wall < total:
        lines.append(f"the wall is ~{wall / 60:.2f} h ({wall:.0f} min): files-load's card pairs run two at a "
                     "time, so that step's loads overlap (every measured run stays alone on the box)")
    return "\n".join(lines) + "\n"


def wall_minutes(loads: list, a, cost: dict) -> float | None:
    """The expected wall minutes when files-load's lanes run side by side: every step but files-load is
    sequential, and files-load's lanes overlap (the pairable files two at a time, the rest one at a time).
    None when nothing pairs."""
    lane_lists = lanes(loads, a)
    if len(lane_lists) < 2:
        return None
    files = [l for l in loads if l["role"]["kind"] == "file" and l["step"] == "files-load"]
    others = sum(load_min(l, cost) for l in loads
                 if l["role"]["kind"] != "file" or "files-load" not in l["steps"])
    lane_sums = [sum(load_min(l, cost) for l in ln) for ln in lane_lists]
    return others + max(lane_sums)


def describe_measures(load: dict) -> str:
    if load.get("pair"):
        return "2 sides interleaved, " + ", ".join(describe_measure(m) for m in load["measures"])
    return ", ".join(describe_measure(m) for m in load["measures"]) or "-"


def describe_measure(m: dict) -> str:
    if m["kind"] == "id":
        return f"identity {m['tokens']} tok" + (" + done line" if m.get("done") else "")
    if m["kind"] == "speed":
        return f"{m['rounds']} x {m['tokens']} tok" + (f" [{m['side']}]" if m.get("side") else "")
    if m["kind"] == "chats":
        return f"{m['n']} chat{'s' if m['n'] != 1 else ''} x {m['tokens']} tok" + \
               (" + busy" if m.get("busy") else "")
    if m["kind"] == "decode":
        return f"{m['n']} chat{'s' if m['n'] != 1 else ''} x {m['max_tokens']} tok + busy"
    if m["kind"] == "read":
        return f"read {m['size']} tok"
    return m["kind"]


# ------------------------------------------------------------------------------------------- the record book
class Book:
    """The record book under <out>/shared/: one JSON file per load, written when the load finishes.  A
    load whose record already PASSes and already carries every measure a step asks of it is REUSED, not
    reloaded - that is the sharing between the steps and, on a restart, the resume per load (and per file).
    A fail, a timeout and a "not here" record are re-run (the manager fixes, a later batch brings the file)."""

    def __init__(self, out):
        self.dir = Path(out) / "shared"

    def path(self, key: str) -> Path:
        return self.dir / f"{slug(key)}.json"

    def read(self, key: str) -> dict | None:
        p = self.path(key)
        if not p.is_file():
            return None
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return None
        return rec if isinstance(rec, dict) else None

    def write(self, key: str, rec: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path(key).with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.path(key))

    def covering(self, model: str, group: str, measures: list) -> dict | None:
        """The record of a load of the same arm that already PASSed and carries every measure asked (the
        drift records never serve: they bracket the run, they do not measure an arm)."""
        if not self.dir.is_dir():
            return None
        for p in sorted(self.dir.glob("*.json")):
            rec = self.read(p.stem)
            if not rec or rec.get("status") != "pass" or rec.get("drift"):
                continue
            if rec.get("model") != model or rec.get("group") != group:
                continue
            if covers(rec.get("measures"), measures):
                return rec
        return None

    def records(self) -> list:
        if not self.dir.is_dir():
            return []
        out = []
        for p in sorted(self.dir.glob("*.json")):
            rec = self.read(p.stem)
            if rec:
                out.append(rec)
        return out

    def drift(self) -> dict:
        """{model: the drift record} - the second default load of each model's block (drift_report's own
        input; kept public because the manager reads the records by hand)."""
        out = {}
        for rec in self.records():
            if rec.get("drift") and rec.get("model") and rec.get("status") == "pass":
                out[rec["model"]] = rec
        return out


def speed_mean(rec: dict) -> float | None:
    """The mean tokens/s of a record's speed answers (None when it measured none)."""
    toks = []
    for res in rec.get("results") or []:
        for side_res in ([res] if isinstance(res, dict) else []):
            for ans in side_res.get("answers") or []:
                if ans.get("tok_s"):
                    toks.append(ans["tok_s"])
    return round(sum(toks) / len(toks), 2) if toks else None


def id_text(rec: dict) -> str | None:
    """The record's greedy identity answer (None when it measured none)."""
    for res in rec.get("results") or []:
        if isinstance(res, dict) and res.get("kind") == "id":
            return res.get("text")
    return None


def apply_drift(rows: list, drift: dict) -> list:
    """The verdict rule's last clause (PLAN-rc2-window-faster.md item 2): two default loads of the SAME
    settings bracket the box's drift; a row that claims a GAIN the box cannot show - a gain smaller than
    the movement between its own two default loads - ships "not decided", never "faster".  The two are
    compared as FACTORS (a percentage of a slower baseline is bounded at 100 %, a factor is not): the row
    claims on/off, the box moves by max(first/drift, drift/first).  Only a speedup claim is touched: a row
    that measures slower already ships "turn OFF by default" (the safe direction), a row that claims no
    gain claims nothing, and a row that answers DIFFERENTLY already ships "turn OFF by default" too - its
    verdict is never rewritten, so the safe direction is never softened.  A default pair whose identity
    answers differ is drift of the worst kind: every row of that model that claims a gain is "not decided"."""
    out = []
    for row in rows:
        row = dict(row)
        model = row.get("model")
        d = drift.get(model) if model else None
        gain = row.get("change_pct")
        if not d or gain is None or gain <= 0 or row.get("identical") is False:
            out.append(row)
            continue
        factor = d.get("drift_factor")
        text_same = d.get("identity_same")
        if text_same is False:
            row["verdict"] = "not decided"
            row["drift"] = f"{model}'s two default loads answered differently"
        elif factor is not None and factor >= 1.0 + gain / 100.0:
            row["verdict"] = "not decided"
            row["drift"] = (f"the two default loads of {model} differ by a factor of {factor:.2f} "
                            f"({d.get('drift_pct'):+.1f} %), more than the {gain:+.1f} % this row claims")
        else:
            row["drift"] = (f"{model}'s two default loads differ by a factor of "
                            + (f"{factor:.2f}" if factor is not None else "an unknown amount"))
        out.append(row)
    return out


def drift_report(book: Book) -> dict:
    """{model: {"drift_pct", "drift_factor", "identity_same", "first_tok_s", "drift_tok_s", "first",
    "drift"}} from the record book's default pairs: the two default loads of one model, compared.  The
    factor is what apply_drift compares with a row's gain (a percentage of a slower baseline is bounded at
    100 %; a factor is not), the percentage is what the summary shows."""
    recs = book.records()
    out = {}
    for model, rec in book.drift().items():
        first = next((r for r in recs if r.get("model") == model and r.get("default")
                      and not r.get("drift") and r.get("status") == "pass"), None)
        if not first:
            continue
        d1, d2 = speed_mean(first), speed_mean(rec)
        out[model] = {"drift_pct": round((d2 - d1) / d1 * 100.0, 1) if d1 and d2 else None,
                      "drift_factor": round(max(d1 / d2, d2 / d1), 3) if d1 and d2 else None,
                      "identity_same": (id_text(first) == id_text(rec))
                      if id_text(first) is not None and id_text(rec) is not None else None,
                      "first_tok_s": d1, "drift_tok_s": d2, "first": first, "drift": rec}
    return out


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")