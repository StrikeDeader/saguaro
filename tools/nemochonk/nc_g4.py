#!/usr/bin/env python3
"""tools/nemochonk/nc_g4.py - NemoChonk's G4 feature gate (PLAN-nemochonk row N1.8: "G4 1M smoke + pictures
+ drafting"), driven by tools/nemochonk/nc_cards.py's g4 check.  One runner, each step an existing tool with
a rule tag; a step's exit code is its verdict (the cardrun / tools/gate/g4.py convention), and the whole is
judged by tools/gate/g4.py's own pass_rule - called, never copied.

The steps (the plan's three, on the tools that already do them):
  smoke           answer / stream / thinking / tool / parallel / drafting - tools/qwen4/served_smoke.py's
                  items (the drafting item is the config's --mtp SPEC chain: a longer answer, right, and the
                  engine's acceptance line - the family's MTP head, N0.10/N1.1)
  pictures        the picture items - tools/qwen4/vision_smoke.py (the Pixtral tower through the external
                  vision process, D-012: digits / shape / describe / followup / text)
  pictures-saves  a picture conversation saved and read back - vision_smoke.py --saves
  1m              the 1M smoke: one conversation grown to the model's context and its needle recalled -
                  tools/qwen4/long_ctx_check.py --long-tokens 1048576 (the plan's 1,048,576 trained length;
                  grow-ctx / restore / pair ride the same run)

Every step is echoed as its exact command before it runs.  A step that does not apply to this config exits
77 (the automake "skipped" code, tools/gate/g4.py's SKIP_RC) and is recorded SKIP, never a FAIL.

    nc_g4.py --config CFG --port-base 8092 --out DIR [--steps smoke,pictures,pictures-saves,1m]
             [--timeout 7200]

Prints one PASS:/FAIL: line per step and the house summary line; exits with the whole's verdict.  The
verdict rule is pinned by tools/nemochonk/test_nc_cards.py - no card, no server, no GPU here.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "gate"))
sys.path.insert(0, str(ROOT / "tools" / "card_tests"))
sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))

import nc_cards as NC                   # noqa: E402  (the verdict rule)
import g4 as G4MOD                      # noqa: E402  (tools/gate/g4.py: the step rule, SKIP_RC)
from cardrun import verdict             # noqa: E402  (the house PASS:/FAIL: line)

# (step name, script under tools/, rule tag, extra args builder).  The ports are port_base + the step's
# index (the gate's own ports, never production's - the win4 band 8091-8099).
STEPS = (
    ("smoke",          "qwen4/served_smoke.py",  "BEHAV"),
    ("pictures",       "qwen4/vision_smoke.py",  "VISION"),
    ("pictures-saves", "qwen4/vision_smoke.py",  "VISION"),
    ("1m",             "qwen4/long_ctx_check.py", "CTX"),
)


def step_cmds(config: str, port_base: int, timeout: float) -> list:
    """Every step's command as argv lists (the exact commands the run echoes and runs)."""
    out = []
    for i, (name, script, _tag) in enumerate(STEPS):
        port = port_base + i
        cmd = [sys.executable, str(ROOT / "tools" / script), "--config", config, "--port", str(port)]
        if name == "pictures-saves":
            cmd.append("--saves")
        if name == "1m":
            cmd += ["--long-tokens", "1048576", "--timeout", str(timeout), "--root", str(ROOT)]
        out.append({"name": name, "cmd": cmd})
    return out


def steps_for(only: str) -> list:
    """The steps a run takes, in STEPS order; unknown names raise (the runner names them at it)."""
    names = [s.strip() for s in str(only or "").split(",") if s.strip()]
    if names:
        unknown = [n for n in names if n not in {s[0] for s in STEPS}]
        if unknown:
            raise ValueError(f"nc_g4: unknown step(s) {', '.join(unknown)} - the runner knows "
                             + ", ".join(s[0] for s in STEPS))
        return [s for s in STEPS if s[0] in names]
    return list(STEPS)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="the family's run config on this host")
    ap.add_argument("--port-base", type=int, default=8092, help="the first step's port (default 8092; each "
                                                                "step takes base + its index)")
    ap.add_argument("--out", required=True, help="the run's folder (each step's log lands here)")
    ap.add_argument("--steps", default="", help="comma-separated step names (default: every step)")
    ap.add_argument("--timeout", type=float, default=7200.0, help="the 1M conversation's per-step timeout")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        chosen = {s[0] for s in steps_for(a.steps)}
    except ValueError as e:
        return verdict(False, str(e))
    recorded = []
    for name, script, tag in STEPS:
        if name not in chosen:
            continue
        cmd = next(s["cmd"] for s in step_cmds(a.config, a.port_base, a.timeout) if s["name"] == name)
        print(f"the command: {' '.join(cmd)}", flush=True)
        step_out = out / name
        step_out.mkdir(parents=True, exist_ok=True)
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
        text = (p.stdout or "") + (p.stderr or "")
        (step_out / "run.log").write_text(text, encoding="utf-8")
        row = {"name": name, "rule": tag, "script": script, "rc": p.returncode,
               "verdict": "PASS" if p.returncode == 0 else "SKIP" if p.returncode == G4MOD.SKIP_RC else "FAIL",
               "out": str(step_out), "stdout": text[-1000:]}
        recorded.append(row)
        tail = [ln for ln in text.strip().splitlines() if ln.strip()]
        print(f"{row['verdict']}: {name} ({tag}) - {tail[-1][:200] if tail else f'exit {p.returncode}'}",
              flush=True)

    ok, detail = NC.g4_verdict(recorded)
    return verdict(ok, f"G4: {detail}")


if __name__ == "__main__":
    sys.exit(main())