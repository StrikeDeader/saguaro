#!/usr/bin/env python3
"""tools/gate/g4.py - the G4 feature gate (ARCH 15.1's G4 row, PLAN-migration P1 item 14): one runner, each of
the behaviour scripts a step with a rule tag; the gate passes when every step it ran passed.

G4 is the behaviour gate (PLAN's G4 row: save -> restart -> restore, exit within budget, 1M smoke, pictures,
drafting, give-way to apps, ranks, Turbo per chat - the steps today's card tests cover).  Built from what exists
(ARCH 15.1's G4 row), called and never copied: tools/card_tests/pause.py, save_restore.py, end_marker.py,
elastic_start.py (the cardrun shape: config + --port + --out, each printing its own PASS/FAIL line and exiting
with it) and layer_pause.sh, park_beside.sh, mortar_pressure.sh (the CFG=/--out shell convention; mortar_pressure
is the mortar box's own - the gate runs it only when asked, --g4-only, because it is the 9070 XT's pressure run).

Each step carries its rule tag (the SPEC rule it stands for), so a failed step says which rule broke:
  pause          SCHED  - a low-priority request cut mid-answer/mid-read does not stop the normal one (same as
                          the pause.py check itself)
  save-restore   PERS   - save -> restart -> restore answers from the saved conversation
  end-marker     LIFE   - answers end at the model's own end, no engine end-marker leaks into the answer
  elastic-start  CTX    - a read that does not fit starts elastic (raises context) and still answers
  layer-pause    SCHED  - a STOP mid-chunk pauses between layers and the read resumes with the engine's reuse
  park-beside    SCHED  - a decoding chat keeps streaming while another conversation is parked beside it (S7/S8)
  mortar-pressure MEM   - the agent-like load keeps the box out of the shape that ended it (mortar only)

Inputs (--gate G4):
  --g4-only        comma-separated step names to run (default: every step that fits - mortar-pressure only on
                   mortar or when named)
  --g4-port-base   the first step's port (default 8190; each step takes base + its index - the gate's own ports,
                   never production's)
  --g4-steps-json  judge mode: a recorded steps file [{"name", "rc", "rule"}], no card, no server
  --keep-work      keep the steps' own session saves (PLAN-g4-pressure-cleanup).  By default a step that points
                   an engine at its own sessions dir deletes that dir when the step ends - PASS or FAIL - the
                   logs, prompts and JSON stay under the step's folder.  The shell steps (layer-pause,
                   park-beside, mortar-pressure) do it themselves in their EXIT trap (health.sh's
                   step_sessions_clean - and mortar-pressure's disk-space pre-check refuses a full disk before
                   it writes); the cardrun steps have no trap of their own, so run() sweeps every step's folder
                   after the step (a no-op backstop for the shell steps, the deletion for the cardrun ones) and
                   records what it removed.  --keep-work keeps them, as for the other work dirs: it rides
                   through to the shell steps and the sweep stands down.  12-22: the mortar-pressure step left
                   124 GB of saves behind and a full disk then failed g4-saves ("auto session cap 0 MiB").

Pass rule (pure, `pass_rule` on recorded steps): every step's rc == 0 (the cardrun verdict convention: a step's
exit code is its verdict) or SKIP_RC (77, the automake "skipped" code: the step does not apply to this config's
engine - park-beside on a qfn config - recorded as SKIP, never a FAIL); at least one step must have run.  Any
other rc fails and names the step, its rule tag and its rc.

    tools/gate/run.py --gate G4 --host mangonel --config <cfg>
    tools/gate/run.py --gate G4 --host mortar --config <cfg> --g4-only pause,save-restore,mortar-pressure
    tools/gate/run.py --gate G4 --host mangonel --config <cfg> --g4-steps-json scratch/g4/steps.json
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

GATE = "G4"
RULE = ("G4 feature: every behaviour step (save->restart->restore, pause, end-marker, elastic start, layer pause, "
        "park beside, mortar pressure) passes - a step's exit code is its verdict (ARCH 15.1, the cardrun convention)")
SKIP_RC = 77                      # a step that does not apply to this engine (it says why and exits 77)
PORT_BASE_DEFAULT = 8190          # the gate's own ports (the card tools default to 809x for their own runs)
CARD_TESTS = Path(__file__).resolve().parents[2] / "tools" / "card_tests"
ROOT = Path(__file__).resolve().parents[2]   # the repo root: the scratch fallback lands here whatever the cwd (p1-gate-fold NIT-4)

# (step name, command builder, rule tag, hosts it belongs to).  python: the cardrun shape (config, --port, --out);
# sh: the CFG=/--out shape.  mortar_pressure is the mortar box's own run: only on mortar, or when --g4-only names it.
STEPS = (
    ("pause",           "py",  "pause.py",           "SCHED"),
    ("save-restore",    "py",  "save_restore.py",    "PERS"),
    ("end-marker",      "py",  "end_marker.py",      "LIFE"),
    ("elastic-start",   "py",  "elastic_start.py",   "CTX"),
    ("layer-pause",     "sh",  "layer_pause.sh",     "SCHED"),
    ("park-beside",     "sh",  "park_beside.sh",     "SCHED"),
    ("mortar-pressure", "sh",  "mortar_pressure.sh", "MEM"),
)
HOME_HOST = {"mortar-pressure": "mortar"}


def add_args(ap):
    g = ap.add_argument_group("G4 (feature)")
    g.add_argument("--g4-only", default="", help="comma-separated step names (default: every step that fits)")
    g.add_argument("--g4-port-base", type=int, default=PORT_BASE_DEFAULT,
                   help="the first step's port (default 8190; the gate's own ports)")
    g.add_argument("--g4-steps-json", default=None, help="judge mode: a recorded steps file, run nothing")
    g.add_argument("--keep-work", action="store_true",
                   help="keep the steps' own session saves (a step deletes them when it ends otherwise - "
                        "PLAN-g4-pressure-cleanup; the logs, prompts and JSON stay either way)")


def steps_for(host: str, only: str) -> list:
    """The steps a run takes, in STEPS order: --g4-only's names when given (unknown names are an error at
    inputs()), else every step - a home-host step (mortar-pressure) only on its host."""
    names = [s.strip() for s in str(only or "").split(",") if s.strip()]
    by_name = {n: (n, kind, script, tag) for n, kind, script, tag in STEPS}
    if names:
        unknown = [n for n in names if n not in by_name]
        if unknown:
            raise ValueError(f"G4: unknown step(s) {', '.join(unknown)} - the gate knows "
                             f"{', '.join(by_name)} (fix: name one of them)")
        return [by_name[n] for n in names]
    return [(n, kind, script, tag) for n, kind, script, tag in STEPS
            if HOME_HOST.get(n, host) == host or n not in HOME_HOST]


def inputs(cfg: dict, host: str, *, engine: str, build_dir: Path, out: Path | None, a) -> dict:
    judge = getattr(a, "g4_steps_json", None)
    if judge:
        p = Path(judge)
        if not p.is_file():
            raise ValueError(f"--g4-steps-json {judge} is not a file - fix: record the steps run first")
        return {"mode": "judge", "steps_json": p}
    only = getattr(a, "g4_only", "") or ""
    steps = steps_for(host, only)          # ValueError on unknown names carries its own fix
    return {"mode": "run", "steps": steps, "host": host,
            "port_base": int(getattr(a, "g4_port_base", PORT_BASE_DEFAULT) or PORT_BASE_DEFAULT),
            "keep_work": bool(getattr(a, "keep_work", False))}


def plan(inp: dict, cfg_path: Path, python: str, out: Path | None = None) -> list:
    """The commands a run would issue (the dry-run prints them; nothing runs in a dry-run)."""
    if inp["mode"] != "run":
        return [f"[judge mode: read {inp['steps_json']}, run nothing]"]
    folder = Path(out) / "g4" if out else ROOT / "scratch" / "gate-g4"
    keep_work = bool(inp.get("keep_work", False))
    cmds = []
    for i, (name, kind, script, _tag) in enumerate(inp["steps"]):
        path = str(CARD_TESTS / script)
        if kind == "py":
            cmds.append({"name": name, "cmd": [python, path, str(cfg_path), "--port",
                                               str(inp["port_base"] + i), "--out", str(folder / name)],
                         "script": script})
        else:
            cmd = ["bash", path, "--out", str(folder / name)]
            if keep_work:                     # the cardrun steps take no --keep-work: the gate's sweep stands
                cmd.append("--keep-work")     # down for them instead (run()); the shell steps keep their saves
            cmds.append({"name": name, "cmd": cmd, "script": script,
                         "env": {"CFG": str(cfg_path)}})
    return cmds


def clean_step_sessions(step_out) -> tuple:
    """Delete the step's own saved conversations (PLAN-g4-pressure-cleanup): every sessions/ dir under the
    step's out folder - the logs, the prompts and the JSON stay.  The cardrun steps have no EXIT trap of their
    own, so run() sweeps them here after the step (a no-op backstop for the shell steps, which clean themselves
    in their trap).  -> (the session dirs actually removed, the ones whose removal FAILED, both relative to
    step_out).  A failed removal (permissions, a mount that will not let go) used to vanish silently: the
    record showed sessions_removed: [], indistinguishable from --keep-work (PLAN-g4-pressure-cleanup N1);
    the failed list is recorded beside it, so the gate log names it."""
    step_out = Path(step_out)
    removed, failed = [], []
    for d in sorted(step_out.rglob("sessions")):
        if not d.is_dir():
            continue
        rel = str(d.relative_to(step_out))
        shutil.rmtree(d, ignore_errors=True)
        (removed if not d.exists() else failed).append(rel)
    return removed, failed


def load_steps(path: Path) -> list:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, list) or not all(isinstance(s, dict) and "rc" in s for s in doc):
        raise ValueError(f"{path}: a recorded steps file is a list of {{name, rc, rule}} objects")
    return doc


def pass_rule(steps: list) -> tuple:
    """The pure rule on recorded steps: every step's rc == 0 (a step's exit code is its verdict).  -> (ok,
    detail) naming the first failure's step, rule tag and rc."""
    if not steps:
        return False, "no steps recorded - nothing ran, so nothing passed"
    skipped = [s for s in steps if s.get("rc") == SKIP_RC]
    bad = [s for s in steps if s.get("rc") not in (0, SKIP_RC)]
    skip_note = (f"; SKIP (not applicable to this engine): {', '.join(str(s.get('name', '?')) for s in skipped)}"
                 if skipped else "")
    if bad:
        s = bad[0]
        return False, (f"{len(bad)} of {len(steps)} step(s) failed - first: {s.get('name', '?')} "
                       f"(rule {s.get('rule', '?')}) rc {s.get('rc')} - a step's exit code is its verdict"
                       + skip_note)
    ran = [s for s in steps if s.get("rc") == 0]
    if not ran:
        return False, "every step was skipped (none applies to this engine) - nothing ran, so nothing passed" + skip_note
    return True, f"{len(ran)} step(s) passed ({', '.join(str(s.get('name', '?')) for s in ran)})" + skip_note


def run(inp: dict, *, runner, out: Path | None = None, cfg_path=None, python=None) -> tuple:
    """Judge a recorded steps file, or run each step (each on the gate's own port / --out folder) and collect
    their verdicts.  -> (ok, detail, measure)."""
    if inp["mode"] == "judge":
        steps = load_steps(inp["steps_json"])
        ok, detail = pass_rule(steps)
        return ok, detail, {"steps_json": str(inp["steps_json"]), "steps": steps}
    python = python or sys.executable
    folder = Path(out) / "g4" if out else ROOT / "scratch" / "gate-g4"
    folder.mkdir(parents=True, exist_ok=True)
    keep_work = bool(inp.get("keep_work", False))
    recorded = []
    for i, (name, kind, script, tag) in enumerate(inp["steps"]):
        path = str(CARD_TESTS / script)
        step_out = folder / name
        step_out.mkdir(parents=True, exist_ok=True)
        if kind == "py":
            cmd = [python, path, str(cfg_path), "--port", str(inp["port_base"] + i), "--out", str(step_out)]
            env = {}
        else:
            cmd = ["bash", path, "--out", str(step_out)]
            env = {"CFG": str(cfg_path)}
            if keep_work:
                cmd.append("--keep-work")
        p = runner(cmd, env=env)
        # The step's own session saves go when the step ends - PASS or FAIL (PLAN-g4-pressure-cleanup).  The
        # shell steps deleted theirs in their EXIT trap (unless --keep-work rode through); this sweep is the
        # cardrun steps' deletion and a no-op backstop for the shell steps.  --keep-work: nothing is removed.
        # A removal that fails is recorded beside the removed list, not silent (N1).
        removed, failed = ([], []) if keep_work else clean_step_sessions(step_out)
        recorded.append({"name": name, "rule": tag, "script": script, "rc": p.returncode,
                         "verdict": "PASS" if p.returncode == 0 else "SKIP" if p.returncode == SKIP_RC else "FAIL",
                         "out": str(step_out), "stdout": (p.stdout or "")[-1000:],
                         # (a shell step's FAIL line goes to stderr - layer_pause.sh's fail(): b10's record had
                         #  only the stdout tail, the verdict cut off)
                         "stderr": (getattr(p, "stderr", None) or "")[-1000:],
                         "sessions_removed": removed, "sessions_failed": failed})
    ok, detail = pass_rule(recorded)
    return ok, detail, {"steps": recorded, "out": str(folder)}