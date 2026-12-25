#!/usr/bin/env python3
"""tools/gate/g2.py - the G2 KL gate (ARCH 15.1's G2 row, SPEC's E1/DET-2, PLAN-migration P1 item 14): one KL
runner over any family, the base-vs-base floor computed in the same session, KL <= 1.5x that floor.

G2 is the math-change gate: E1 engines, HIP QFN, any change that can move answers' probabilities (PLAN's G2 row;
SPEC's E1).  DET-2's clause rides with it: a summation-order-only kernel that rounds less is judged against the
BF16/FP16 model - the reference arm here IS the engine's own shipping path, so the comparison carries that.

Built from what exists (ARCH 15.1's G2 row), called and never copied:
  * DeepSeek (ds4): tools/card_tests/ds4_w4a8_kl.sh - the card run whose arms are off (the reference),
    floor (the SAME bodies answered a second time from a second load with the switch off: the machine's own
    run-to-run KL - "the only thing a KL means anything against") and on; the gate always asks for all three arms,
    so the floor IS computed in the same session (the script's own bar: BAR_RATIO, default 1.5, docs/DIVERGENCE).
    Its verdict line is the helper's (PASS / CHECK / FAIL); CHECK with two arms is the script's "a KL without a
    floor is a number without a meaning" - the gate treats CHECK as a fail (the rule is <= 1.5x the floor).
  * QFN on a P100: tools/card_tests/p100_kl.py --ref <dump> --test <dump> [--floor <dump>] --bar-ratio 1.5 -
    its verdict applies the same bar (mean KL within bar_ratio x the floor's, or below 1e-3 nats).
  * any other family: refused with where its KL runner lands - the gate will not invent a measurement.

Inputs (--gate G2):
  --g2-ref/--g2-test/--g2-floor   the P100 path's --dump-logits files (qfn on a P100; --floor is the second
                                  reference run - the base-vs-base floor, same session)
  --g2-bar-ratio                  the bar (default 1.5 - SPEC's E1 row; docs/DIVERGENCE's bar)
  --g2-kl-json                    judge mode: recorded numbers instead of a card run,
                                  {"kl_mean": <float>, "floor_mean": <float>} - the CPU tests and any
                                  re-judgement of a finished run read this

Pass rule (pure, `pass_rule`): kl_mean <= max(bar_ratio * floor_mean, 1e-3) - p100_kl.py's own bar, the gate's
rule stated once here so a recorded pair can be re-judged without a card.  A floor below 1e-3 nats makes the
1e-3 nat floor the bar (noise that small cannot justify a tighter one).

    tools/gate/run.py --gate G2 --host mortar --config <ds4 cfg>                 # the .sh, all three arms
    tools/gate/run.py --gate G2 --host p100 --config <qfn cfg> --g2-ref off.bin --g2-test on.bin --g2-floor f.bin
    tools/gate/run.py --gate G2 --host p40 --config <cfg> --g2-kl-json '{"kl_mean":0.001,"floor_mean":0.0008}'
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

GATE = "G2"
RULE = ("G2 KL: the mean KL of the change against the reference arm within 1.5x the same session's base-vs-base "
        "floor (or below 1e-3 nats) - SPEC's E1, DET-2's clause, ARCH 15.1")
BAR_RATIO_DEFAULT = 1.5          # SPEC's E1 row: KL <= 1.5x base-vs-base floor; docs/DIVERGENCE's bar
NAT_FLOOR = 1e-3                 # p100_kl.py's own floor: noise that small cannot justify a tighter bar
DS4_SH = "tools/card_tests/ds4_w4a8_kl.sh"
P100_KL = "tools/card_tests/p100_kl.py"
DS4_ARMS = "off floor on"        # the floor arm IN the same session (ARCH 15.1's G2 row's ask)
ROOT = Path(__file__).resolve().parents[2]   # the repo root: the scratch fallback lands here whatever the cwd (p1-gate-fold NIT-4)


def add_args(ap):
    g = ap.add_argument_group("G2 (KL)")
    g.add_argument("--g2-ref", default=None, help="the qfn/P100 path: the reference --dump-logits file")
    g.add_argument("--g2-test", default=None, help="the qfn/P100 path: the tested --dump-logits file")
    g.add_argument("--g2-floor", default=None, help="the qfn/P100 path: the second reference run (the floor)")
    g.add_argument("--g2-bar-ratio", type=float, default=BAR_RATIO_DEFAULT, help="the bar (default 1.5)")
    g.add_argument("--g2-kl-json", default=None, help='judge mode: recorded numbers {"kl_mean":..,"floor_mean":..}')


def pass_rule(kl_mean: float, floor_mean: float, bar_ratio: float = BAR_RATIO_DEFAULT) -> tuple:
    """The pure bar (p100_kl.py's own rule, stated once): PASS when kl_mean <= max(bar_ratio*floor_mean, 1e-3)."""
    bar = max(bar_ratio * floor_mean, NAT_FLOOR)
    ok = kl_mean <= bar
    return ok, (f"mean KL {kl_mean:.6f} vs bar {bar:.6f} ({bar_ratio:g} x the floor's {floor_mean:.6f}"
                + (f", or the {NAT_FLOOR:g}-nat noise floor)" if bar_ratio * floor_mean < NAT_FLOOR else ")")
                + (" - within" if ok else " - BEYOND the bar (a KL without a floor is CHECK, and CHECK is not "
                   "a pass: the rule is <= the floor x the bar)"))


def load_kl_json(path) -> dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    for k in ("kl_mean", "floor_mean"):
        if k not in doc:
            raise ValueError(f"{path}: the recorded numbers need a {k!r} key")
    return {"kl_mean": float(doc["kl_mean"]), "floor_mean": float(doc["floor_mean"])}


def inputs(cfg: dict, host: str, *, engine: str, build_dir: Path, out: Path | None, a) -> dict:
    judge = getattr(a, "g2_kl_json", None)
    bar = float(getattr(a, "g2_bar_ratio", BAR_RATIO_DEFAULT) or BAR_RATIO_DEFAULT)
    if judge:
        return {"mode": "judge", "numbers": load_kl_json(judge), "bar_ratio": bar}
    if engine == "qfn":
        ref, test = getattr(a, "g2_ref", None), getattr(a, "g2_test", None)
        if not ref or not test:
            raise ValueError("G2 on qfn needs --g2-ref and --g2-test (the --dump-logits files of the same "
                             "command, reference arm and tested arm); fix: dump both from the engine and name "
                             "them, or run the ds4 .sh path on a DeepSeek config")
        return {"mode": "p100", "ref": ref, "test": test, "floor": getattr(a, "g2_floor", None) or "",
                "bar_ratio": bar}
    if engine == "deepseek":
        return {"mode": "ds4", "bar_ratio": bar}
    raise ValueError(f"G2 has no KL runner for the {engine!r} family yet - ARCH 15.1's G2 row names ds4_w4a8_kl.py "
                     f"and p100_kl.py (deepseek/qfn); fix: gate a DeepSeek or QFN config, or land the family's "
                     f"runner first (the gate will not invent a measurement)")


def plan(inp: dict, cfg_path=None, python=None, out=None) -> list:
    """The commands a run would issue (the dry-run prints them; nothing runs in a dry-run)."""
    if inp["mode"] == "judge":
        return [f"[judge mode: apply the bar to {inp['numbers']}, run nothing]"]
    if inp["mode"] == "p100":
        cmd = [python, P100_KL, "--ref", inp["ref"], "--test", inp["test"],
               "--bar-ratio", str(inp["bar_ratio"])]
        return [cmd + (["--floor", inp["floor"]] if inp["floor"] else [])]
    return [["bash", DS4_SH]]        # env CFG= and ARMS, --out carry the rest (the script's own convention)


def verdict_word(text: str) -> str | None:
    """The tool's own verdict word out of its output: the last PASS / CHECK / FAIL line's word (ds4_w4a8_kl's
    helper prints "<word>: <why>"; p100_kl prints "verdict: PASS/CHECK (...)")."""
    word = None
    for ln in (text or "").splitlines():
        s = ln.strip()
        for w in ("PASS", "CHECK", "FAIL"):
            if s.startswith(w + ":") or s.startswith("verdict: " + w):
                word = w
    return word


def run(inp: dict, *, runner, out: Path | None = None, cfg_path=None, python=None) -> tuple:
    """Judge recorded numbers, or run the family's KL tool and read its verdict.  -> (ok, detail, measure)."""
    python = python or sys.executable
    if inp["mode"] == "judge":
        n = inp["numbers"]
        ok, detail = pass_rule(n["kl_mean"], n["floor_mean"], inp["bar_ratio"])
        return ok, detail, {"numbers": n, "bar_ratio": inp["bar_ratio"]}
    if inp["mode"] == "p100":
        cmd = plan(inp, cfg_path, python)[0]
        p = runner(cmd)
        word = verdict_word((p.stdout or "") + (p.stderr or ""))
        ok = word == "PASS" and p.returncode == 0
        return ok, (f"p100_kl: {word or 'no verdict line'} (exit {p.returncode}) - "
                    + ((p.stdout or "").strip().splitlines() or ["(no output)"])[-1]), \
            {"cmd": cmd, "exit": p.returncode, "verdict": word,
             "stdout": (p.stdout or "")[-4000:]}
    # the ds4 .sh: all three arms so the floor is this session's own; CFG= is the script's convention
    folder = Path(out) / "g2" if out else ROOT / "scratch" / "gate-g2"
    folder.mkdir(parents=True, exist_ok=True)
    cmd = plan(inp, cfg_path, python)[0] + ["--out", str(folder)]
    p = runner(cmd, env={"CFG": str(cfg_path), "ARMS": DS4_ARMS})
    word = verdict_word((p.stdout or "") + (p.stderr or ""))
    ok = word == "PASS" and p.returncode == 0
    return ok, (f"ds4_w4a8_kl.sh (arms {DS4_ARMS}): {word or 'no verdict line'} (exit {p.returncode}) - "
                + ((p.stdout or "").strip().splitlines() or ["(no output)"])[-1]), \
        {"cmd": cmd, "exit": p.returncode, "verdict": word, "arms": DS4_ARMS, "out": str(folder),
         "stdout": (p.stdout or "")[-4000:]}