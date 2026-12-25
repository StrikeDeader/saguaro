#!/usr/bin/env python3
"""tools/gate/g1.py - the G1 greedy-identical gate (ARCH 15.1's G1 row, PLAN-migration P1 item 14): a fixed greedy
prompt set (short, 32K, 120K, picture) answered repeatedly, every run's tokens identical.

G1 is E0's bit-stability rule (SPEC: "same binary + config + placement + batch shape -> identical tokens", the
greedy-identical prompt set) - it applies to QFN/Qwen4 on CUDA today (ARCH 15.1/17) and is the gate of the CMake
unification step (PLAN-migration P1 item 3: G1 + G3, not G0, because the flags change).

Built from what exists (ARCH 15.1's G1 row): tools/card_tests/p40_repeatability.py runs the batch - one
runs.jsonl line per (arm, run) with each probe's answer text, its sha256, token count and finish reason - and
tools/card_tests/p40_repeatability_report.py turns those lines into the per-cell table.  Both are CALLED, never
copied: the run mode shells the batch out (CFG= the config, the batch's own --out), and the verdict reads the
batch's runs.jsonl through the report module's own functions (load_runs, cells, cell_verdict) - the identicalness
decision is the report module's, this gate only applies its pass rule to it.

Inputs (--gate G1):
  --g1-runs-jsonl  judge mode: an existing or finished batch's runs.jsonl - no card, no server, the table and the
                   rule only (this is what the CPU tests and any re-judgement read)
  --g1-runs        the run mode's runs per cell (the batch's --runs; default the batch's own 5)
  --g1-maxt        the run mode's max_tokens per prompt (the batch's --maxt; default its own 256)
  --g1-arms        the run mode's arms (the batch's --only; default all five)
  --g1-fresh       the run mode starts over: the batch moves every run recorded in its folder aside (whatever
                   its stamp) and reuses none (PLAN-g1-no-stale-resume).  Without it the batch resumes only the
                   runs of ITS OWN tree, config and engine build - a line of another tree, config or build, or
                   one written before batches stamped themselves, is moved under <out>/stale/<time>/ with its
                   run folder and never reused - because the 12-22 P3 exit judged beta.16 FAIL on arm A's five
                   12-19 runs, recorded by beta.10 before the PSI fix 594668d2b.  tools/p3_exit.py passes this
                   by default and --resume-g1 opts back in.

The fixed prompt set (PROMPTS): short, 32k, 120k, picture - the probe names the batch's set must cover (the
batch's probes carry their name in each line's "p" field).  From P2 on the ledger's per-card table equal is added
(PLAN-migration's G1 row); that lands with the ledger, not here.

The run mode passes the batch --prompt-set g1 (the fixed set above, the same text and picture on every host) and
--host (run.py's): Paul's box keeps the batch's GPU-1-only rule and llama-swap check, every other host runs on
the config's own gpu list.

Pass rule (pure, `pass_rule` on the recorded runs.jsonl lines): every (arm, prompt) cell with runs is identical
across its runs (the report's own verdict), and every prompt of the fixed set is covered by at least one cell.
A cell whose runs differ fails and names the arm, prompt and first differing position; a missing prompt of the
set fails and names it.

    tools/gate/run.py --gate G1 --host p40 --config <cfg>                      # the card batch, then the rule
    tools/gate/run.py --gate G1 --host p40 --config <cfg> --g1-runs-jsonl d/r.jsonl   # judge a recorded batch
    tools/gate/run.py --gate G1 --host p40 --config <cfg> --g1-fresh           # the batch starts over
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

GATE = "G1"
RULE = ("G1 greedy-identical: the fixed prompt set (short, 32K, 120K, picture) answered repeatedly, every run's "
        "tokens identical (E0; ARCH 15.1)")
PROMPTS = ("short", "32k", "120k", "picture")     # the fixed greedy prompt set (ARCH 15.1's G1 row)
BATCH = "tools/card_tests/p40_repeatability.py"   # the batch (called, never copied)
REPORT = "tools/card_tests/p40_repeatability_report.py"
ROOT = Path(__file__).resolve().parents[2]   # the repo root: the scratch fallback lands here whatever the cwd (p1-gate-fold NIT-4)


def add_args(ap):
    g = ap.add_argument_group("G1 (greedy-identical)")
    g.add_argument("--g1-runs-jsonl", default=None, help="judge mode: an existing runs.jsonl, no card no server")
    g.add_argument("--g1-runs", type=int, default=None, help="the batch's --runs (default the batch's own 5)")
    g.add_argument("--g1-maxt", type=int, default=None, help="the batch's --maxt (default its own 256)")
    g.add_argument("--g1-arms", default="", help="the batch's --only (default all arms)")
    g.add_argument("--g1-fresh", action="store_true",
                   help="the batch starts over: every run recorded in its folder is moved under "
                        "<out>/stale/<time>/ and none is reused (PLAN-g1-no-stale-resume)")


def _report_module():
    """The report module, imported from tools/card_tests (called, not copied - ARCH 15.1's G1 row)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "card_tests"))
    import p40_repeatability_report as R
    return R


def inputs(cfg: dict, host: str, *, engine: str, build_dir: Path, out: Path | None, a) -> dict:
    judge = getattr(a, "g1_runs_jsonl", None)
    if judge:
        p = Path(judge)
        if not p.is_file():
            raise ValueError(f"--g1-runs-jsonl {judge} is not a file - fix: point it at the batch's runs.jsonl")
        return {"mode": "judge", "runs_jsonl": p}
    return {"mode": "run",
            "host": host,                            # the batch's card rule: GPU 1 only on Paul's box, else the config's
            "runs": getattr(a, "g1_runs", None), "maxt": getattr(a, "g1_maxt", None),
            "arms": getattr(a, "g1_arms", "") or "",
            "fresh": bool(getattr(a, "g1_fresh", False))}


def judge(runs: list) -> tuple:
    """The pure pass rule on the batch's recorded runs.jsonl lines: every cell identical, every prompt of the
    fixed set covered.  -> (ok, detail)."""
    R = _report_module()
    per, order = R.cells(runs)
    if not per:
        return False, "the runs.jsonl carries no probe lines - the batch wrote nothing to judge"
    bad = []
    for (arm, prompt), recs in sorted(per.items()):
        v = R.cell_verdict(recs)
        if v["n"] and not v["identical"]:
            bad.append(f"arm {arm} prompt {prompt}: {v['distinct']} distinct answers over {v['n']} runs"
                       + (f", first differing position {v['first_diff']}" if v["first_diff"] is not None else ""))
    if bad:
        return False, ("tokens are NOT identical across runs - " + "; ".join(bad[:4])
                       + (" (+%d more cells)" % (len(bad) - 4) if len(bad) > 4 else "")
                       + " (E0: same binary + config + placement + batch shape -> identical tokens)")
    covered = {p for (_a, p) in per}
    missing = [p for p in PROMPTS if p not in covered]
    if missing:
        return False, (f"the fixed prompt set is not covered: no runs for {', '.join(missing)} - a gate number "
                       f"needs the whole set (short, 32K, 120K, picture)")
    cells = sum(1 for (_a, _p), recs in per.items() if R.cell_verdict(recs)["n"])
    return True, (f"{cells} cell(s) identical across their runs, prompt set {', '.join(PROMPTS)} covered "
                  f"(arms: {', '.join(order)})")


def plan(inp: dict, cfg_path=None, python=None, out=None) -> list:
    """The commands a run would issue (the dry-run prints them; nothing runs in a dry-run)."""
    if inp["mode"] != "run":
        return [f"[judge mode: read {inp['runs_jsonl']}, run nothing]"]
    cmd = [sys.executable, BATCH, "--prompt-set", "g1", "--host", str(inp.get("host") or "paul")]
    if inp.get("runs"):
        cmd += ["--runs", str(inp["runs"])]
    if inp.get("maxt"):
        cmd += ["--maxt", str(inp["maxt"])]
    if inp.get("arms"):
        cmd += ["--only", inp["arms"]]
    if inp.get("fresh"):
        cmd += ["--fresh"]
    if out_folder := (inp.get("out") or ""):
        cmd += ["--out", out_folder]
    return [cmd]


def run(inp: dict, *, runner, out: Path | None = None, cfg_path=None, python=None) -> tuple:
    """Judge a recorded runs.jsonl, or run the batch (CFG= the config - the batch's own convention) and judge its
    lines.  -> (ok, detail, measure)."""
    if inp["mode"] == "judge":
        runs = _report_module().load_runs(inp["runs_jsonl"])
        ok, detail = judge(runs)
        return ok, detail, {"runs_jsonl": str(inp["runs_jsonl"]), "lines": len(runs)}
    folder = Path(out) / "g1" if out else ROOT / "scratch" / "gate-g1"
    folder.mkdir(parents=True, exist_ok=True)
    inp = dict(inp, out=str(folder))
    cmd = plan(inp, cfg_path)[0]
    p = runner(cmd, env={"CFG": str(cfg_path)})
    runs_file = folder / "runs.jsonl"
    if not runs_file.is_file():
        return (False, f"the batch produced no {runs_file} (exit {p.returncode}) - its log: {folder}",
                {"exit": p.returncode, "stdout": (p.stdout or "")[-2000:], "stderr": (p.stderr or "")[-2000:]})
    runs = _report_module().load_runs(runs_file)
    ok, detail = judge(runs)
    if ok and p.returncode != 0:
        # the batch stopped before its arms were done: the cells it left out were never judged (beta.10's P3
        # exit PASSED mangonel and mortar on arm A alone while arm B had stopped the batch)
        ok, detail = False, (f"the batch exited {p.returncode} after {len(runs)} run(s): the arms it did not finish "
                             f"were never judged ({detail}) - its log: {folder}")
    return ok, detail, {"runs_jsonl": str(runs_file), "lines": len(runs), "batch_exit": p.returncode,
                        "fresh": bool(inp.get("fresh")),
                        "stdout": (p.stdout or "")[-1500:], "stderr": (p.stderr or "")[-1500:]}