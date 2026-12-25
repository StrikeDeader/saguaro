#!/usr/bin/env python3
"""tools/card_tests/rc2_window/window.py - the rc2 card window's one runner (PLAN-rc2-window-scripts.md):
resumable, one step per child process, a time limit per step, every finished step's result one JSON line,
logs per step, and the summary table at the end.

    python3 tools/card_tests/rc2_window/window.py --nc-config NC.json --gl-config GL.json \
        --build-dir build-speed-a --nc-files f1.gguf ... --gl-files g1.gguf ... [--cards 0,1,2,3] \
        [--out scratch/rc2_window] [--steps 1,3,5] [--force] [--summary-only]

Before anything starts the guard runs (PLAN line "Clocks"): the cards must be held by us - a live
tools/card_hold.py hold covering --cards, either this environment's own SAGUARO_HOLD_TOKEN or one this run
takes itself (a hold by another token is a HeldError and the run refuses to start) - and every measured run
goes under the llm-gpu-clocks lock (--clocks-cmd, default `sudo -n llm-gpu-clocks lock`; a lock that cannot
be taken refuses the run unless --allow-unlocked-clocks).

Resumable: <out>/results.jsonl carries one JSON line per finished step; a step that already PASSed is
skipped on restart (a fail or a timeout runs again - the manager fixes and re-runs).  Each step runs as a
child of its own process group with a time limit (--limit NAME=SECONDS or --limit-all SECONDS, defaults in
DEFAULT_LIMIT_S): on the limit the child's whole group is stopped (SIGTERM, then SIGKILL - only pids the
script itself started; on Windows, which has no process groups and no SIGHUP, the child itself) and the step
is recorded "timeout".  Inside a step every LOAD has a limit of its own
(--file-limit / --arm-limit), so one hung load costs one load and the step goes on.  A step's stdout+stderr
is <out>/logs/<step>.log.  The child writes <out>/results/<step>.json and one record per load under
<out>/shared/ (a PASSed record is reused, never reloaded); this process turns each finished step into one
results.jsonl line and, at the end, the summary table (item | off | on | change % | identical? | verdict -
slower or not identical ships "turn OFF by default", and a gain inside the drift of the model's two default
loads ships "not decided") into <out>/summary.md and on stdout.

--plan prints the run's loads before anything starts - every load with its model, its measures and its
expected minutes, and the total (PLAN-rc2-window-faster.md item 1: the measure of the job) - and runs
nothing, holds no card.  Note: without --nc-config / --gl-config the plan shows only files-load and
device-parity - build_loads skips the switches/layouts/glimmer steps whose model has no config - so pass
the configs to --plan for the real plan.

The steps themselves are steps.py's; the plan and the record book are loads.py's; the fakes that walk the
whole runner on a card-less box are fakes.py's (tools/card_tests/rc2_window/test_window.py pins the walk: a
passing run, a failing step, a timeout, a restart in the middle, the shared default arm, the drift verdict,
the resume per file, the unit limits and the two-at-a-time files that are never timed).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))
import loads as L  # noqa: E402

STEP_ORDER = L.STEP_ORDER
STEP_NUMBERS = {str(i + 1): name for i, name in enumerate(STEP_ORDER)}
DEFAULT_LIMIT_S = {"device-parity": 45 * 60, "files-load": 4 * 3600, "switches": 3 * 3600,
                   "layouts": 4 * 3600, "glimmer": 75 * 60}
DEFAULT_CLOCKS_CMD = "sudo -n llm-gpu-clocks lock"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="tools/card_tests/rc2_window/window.py",
                                 description=__doc__.splitlines()[1] if __doc__ else None)
    ap.add_argument("--nc-config", help="the NemoChonk run config JSON (read only; its test copy goes under --out)")
    ap.add_argument("--gl-config", help="the Glimmer run config JSON")
    ap.add_argument("--build-dir", help="the ctest build tree (step 1: the device tests)")
    ap.add_argument("--nc-files", nargs="*", default=[], help="the offered NemoChonk GGUF paths (step 2)")
    ap.add_argument("--gl-files", nargs="*", default=[], help="the offered Glimmer GGUF paths (step 2)")
    ap.add_argument("--cards", default="0,1,2,3", help="the window's cards (the hold must cover them)")
    ap.add_argument("--machine", default="auto", choices=["auto", "quad", "pair", "single"],
                    help="the machine the arms belong to (auto: quad for 3+ cards, pair for 2, single for 1; "
                         "the layout arms of the other machines are skipped)")
    ap.add_argument("--out", default="scratch/rc2_window", help="the run's folder")
    ap.add_argument("--steps", default=",".join(STEP_ORDER),
                    help="comma list of step names or numbers 1-5 (default: all, in order)")
    ap.add_argument("--force", action="store_true", help="re-run steps that already PASSed")
    ap.add_argument("--summary-only", action="store_true", help="rebuild the summary from results.jsonl, run nothing")
    ap.add_argument("--switches", default=str(HERE / "switches.json"), help="the switch table (step 3)")
    ap.add_argument("--layouts", default=str(HERE / "layouts.json"), help="the layout arms (step 4)")
    ap.add_argument("--ctest-bin", default="ctest", help="the ctest binary (step 1)")
    ap.add_argument("--ctest-timeout", type=int, default=3600, help="one ctest invocation's limit, seconds")
    ap.add_argument("--clocks-cmd", default=DEFAULT_CLOCKS_CMD, help="the clock lock command (mangonel: llm-gpu-clocks)")
    ap.add_argument("--allow-unlocked-clocks", action="store_true",
                    help="go on (loudly) when the clock lock cannot be taken - never on a measured box")
    ap.add_argument("--server-cmd", default=None,
                    help="the server command as one string ({python} {port} {config} {log} {out} {root} "
                         "placeholders, shlex-split); default: python -m serve.server")
    ap.add_argument("--model-flag", default="--model", help="the argument a step-2 file path is set to")
    ap.add_argument("--load-timeout", type=int, default=1800, help="one server's load limit, seconds")
    ap.add_argument("--ask-timeout", type=int, default=1800, help="one request's limit, seconds")
    ap.add_argument("--answer-tokens", type=int, default=64, help="step 2's greedy answer length")
    ap.add_argument("--verify-tokens", type=int, default=256, help="step 5's greedy answer length")
    ap.add_argument("--measure-tokens", type=int, default=512, help="step 3's answer length per side")
    ap.add_argument("--measure-rounds", type=int, default=3, help="step 3's answers per side")
    ap.add_argument("--chat-tokens", type=int, default=256, help="step 4/5 chat answers' length")
    ap.add_argument("--matrix-rounds", type=int, default=2,
                    help="step 4: the layout arms' loads each - the arms alternate per round (the odd rounds "
                         "run in reverse), so drift hits every arm alike (PLAN-speed-matrix-141's step 2)")
    ap.add_argument("--read-sizes", default="2048,8192",
                    help="step 4: the reads' prompt sizes in tokens, a NEW prompt built per read "
                         "(comma list; empty: no reads)")
    ap.add_argument("--verify-rows", default="4,8,16", help="step 5: the verify-pass row widths")
    ap.add_argument("--rows-offset", type=int, default=1, help="step 5: draft width = rows minus this")
    ap.add_argument("--draft-width", type=int, default=15, help="step 5: the shipped draft width to draft at")
    ap.add_argument("--limit", action="append", default=[], metavar="NAME=SECONDS",
                    help="a step's time limit (name or number); repeatable")
    ap.add_argument("--limit-all", type=int, default=None, help="every step's time limit, seconds")
    ap.add_argument("--file-limit", type=int, default=2400,
                    help="one files-load file's limit, seconds: a hung load costs one file, not the step")
    ap.add_argument("--arm-limit", type=int, default=1800,
                    help="one load's (one switch side / one layout arm / one Glimmer arm) limit, seconds")
    ap.add_argument("--card-mem-gb", type=float, default=15.5,
                    help="one card's memory in GiB (mangonel's T4: about 15.5) - a files-load file of at "
                         "most twice this loads on a card PAIR")
    ap.add_argument("--pair-fit-gb", type=float, default=None,
                    help="override the card-pair fit (default: 2 x --card-mem-gb)")
    ap.add_argument("--plan", action="store_true",
                    help="print the run's loads with their expected minutes and the total, and run nothing")
    ap.add_argument("--plan-minutes", action="append", default=[], metavar="NAME=MINUTES",
                    help="override one of the cost model's minutes (see loads.py COST); repeatable")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--step", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    a.out = Path(a.out).resolve()
    return a


def limit_for(a, name: str) -> int:
    for spec in a.limit:
        key, _, sec = spec.partition("=")
        key = STEP_NUMBERS.get(key, key)
        if key == name:
            return int(sec)
    return a.limit_all if a.limit_all is not None else DEFAULT_LIMIT_S[name]


def select_steps(a) -> list:
    try:
        return L.select_steps(a.steps)
    except ValueError as e:
        ap_exit(str(e))


def ap_exit(msg: str) -> None:
    print(f"window.py: {msg}", file=sys.stderr)
    raise SystemExit(2)


# ------------------------------------------------------------------------------------------- the guard
def guard(a) -> int:
    """The PLAN's Clocks line: refuse to start when the cards are not held by us, and put the box's clocks
    under the lock.  Returns a process exit code (0 when the run may start)."""
    import card_hold as CH
    try:
        CH.hold_dirs()[0].mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    try:
        hold = CH.ProcessHold("rc2 window", "rc2 card window", cards=a.cards)
        hold.cover(CH.parse_cards(a.cards))
    except CH.HeldError as e:
        print(f"window.py: refusing to start - the cards are not held by us: {e}", file=sys.stderr)
        return 3
    except OSError as e:
        print(f"window.py: refusing to start - no card hold can be written: {e}", file=sys.stderr)
        return 3
    cmd = shlex.split(a.clocks_cmd)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        rc, err = p.returncode, (p.stderr or "").strip()
    except (OSError, subprocess.SubprocessError) as e:
        rc, err = None, str(e)
    if rc != 0 and not a.allow_unlocked_clocks:
        print(f"window.py: refusing to start - the clock lock {' '.join(cmd)} did not take "
              f"(rc {rc}: {err}); --allow-unlocked-clocks only off a measured box", file=sys.stderr)
        return 3
    if rc != 0:
        print(f"window.py: WARNING the clock lock did not take (rc {rc}: {err}) and --allow-unlocked-clocks "
              "is on: every number this run measures is under unlocked clocks", file=sys.stderr)
    return 0


# ------------------------------------------------------------------------------------------- results
def read_results(out: Path) -> dict:
    """{step: the LAST result line} from <out>/results.jsonl (a torn last line - a kill mid-write - is
    ignored, the step simply runs again)."""
    done = {}
    path = out / "results.jsonl"
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and r.get("step"):
            done[r["step"]] = r
    return done


def append_result(out: Path, result: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(result, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def write_result_file(out: Path, name: str, result: dict) -> None:
    d = out / "results"
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"{name}.json.tmp"
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(d / f"{name}.json")


# ------------------------------------------------------------------------------------------- one step (the child)
def _worker_term(signum, frame):
    raise SystemExit(143)


def _on_term(handler) -> None:
    """The stop signals this process answers: SIGTERM always, SIGHUP where the platform has it (Windows
    does not - signal.SIGHUP is not there to register)."""
    signal.signal(signal.SIGTERM, handler)
    sighup = getattr(signal, "SIGHUP", None)
    if sighup is not None:
        signal.signal(sighup, handler)


def _end_child(proc, hard: bool = False) -> None:
    """End a step's child: its whole group on POSIX (SIGTERM, or SIGKILL when `hard` - only pids this
    script started); on Windows there is no process group and no os.killpg (and no SIGKILL), so the
    child itself is ended - TerminateProcess either way, as hard."""
    if hasattr(os, "killpg"):
        sig = (getattr(signal, "SIGKILL", None) or signal.SIGTERM) if hard else signal.SIGTERM
        try:
            os.killpg(os.getpgid(proc.pid), sig)
        except (OSError, ProcessLookupError):
            pass
    else:
        try:
            proc.terminate()
        except OSError:
            pass


def run_worker(a) -> int:
    import atexit
    import steps as S
    _on_term(_worker_term)
    atexit.register(S.cleanup_started)
    fn = S.STEPS.get(a.step)
    if fn is None:
        print(f"window.py: --worker: unknown step {a.step!r}", file=sys.stderr)
        return 2
    t0 = time.time()
    try:
        result = fn(a)
    except SystemExit:
        raise
    except Exception as e:
        result = {"status": "fail", "error": f"{type(e).__name__}: {e}"}
    result = {"step": a.step, "status": result.get("status", "fail"),
              "seconds": round(time.time() - t0, 1), "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "machine": L.machine_of(a), **result}
    write_result_file(a.out, a.step, result)
    print(f"[window] step {a.step}: {result['status']} in {result['seconds']} s", flush=True)
    return 0 if result["status"] == "pass" else 1


# ------------------------------------------------------------------------------------------- the runs (the parent)
class _ChildKilled(SystemExit):
    pass


_CURRENT: dict = {"proc": None}


def _signal_parent(signum, frame):
    proc = _CURRENT.get("proc")
    if proc is not None and proc.poll() is None:
        _end_child(proc)
    raise _ChildKilled(143)


def run_step(a, name: str) -> dict:
    """One step as a child of its own process group: its log under <out>/logs/, its limit enforced here, its
    result one dict (the child's own <out>/results/<name>.json when it wrote one, else the exit code's)."""
    log_path = a.out / "logs" / f"{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stale = a.out / "results" / f"{name}.json"
    if stale.exists():
        stale.unlink()
    cmd = [sys.executable, str(HERE / "window.py"), "--worker", "--step", name] + sys.argv[1:]
    limit = limit_for(a, name)
    print(f"[window] step {name}: running (limit {limit} s, log {log_path})", flush=True)
    with open(log_path, "a", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, start_new_session=True)
        _CURRENT["proc"] = proc

        def tee():
            # if the join below times out (a grandchild holding the pipe), the `with` block closes the
            # log while this thread may still write - stop teeing then, never crash the daemon thread
            try:
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    sys.stdout.write(line)
            except (ValueError, OSError):
                pass

        reader = threading.Thread(target=tee, daemon=True)
        reader.start()
        t0 = time.monotonic()
        timed_out = False
        while proc.poll() is None and time.monotonic() - t0 < limit:
            time.sleep(0.25)
        if proc.poll() is None:
            timed_out = True
            _end_child(proc)
            t1 = time.monotonic()
            while proc.poll() is None and time.monotonic() - t1 < 10.0:
                time.sleep(0.25)
            if proc.poll() is None:
                _end_child(proc, hard=True)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        reader.join(timeout=30)
        _CURRENT["proc"] = None
    result_path = a.out / "results" / f"{name}.json"
    result = None
    if result_path.is_file():
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except ValueError:
            result = None
    seconds = round(time.monotonic() - t0, 1)
    if timed_out:
        return {"step": name, "status": "timeout", "seconds": seconds, "machine": L.machine_of(a),
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "error": f"the step's {limit} s limit ended it; its process group was stopped"}
    if result is None:
        result = {"step": name, "status": "fail", "seconds": seconds, "machine": L.machine_of(a),
                  "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                  "error": f"the step's process ended (exit {proc.returncode}) without a result; "
                           f"see {log_path}"}
    result["seconds"] = result.get("seconds") or seconds
    return result


# ------------------------------------------------------------------------------------------- the summary
def summary_rows(done: dict, drift: dict | None = None) -> list:
    rows = []
    sw = done.get("switches", {}).get("switches") or []
    for r in sw:
        rows.append(r)
    for r in done.get("layouts", {}).get("layouts") or []:
        rows.append({"item": r.get("item"), "model": r.get("model") or (r.get("item") or "?").split(":")[0],
                     "off": r.get("off"), "on": r.get("on"),
                     "change_pct": r.get("change_pct"), "identical": r.get("identical"),
                     "verdict": r.get("verdict")})
    # the last clause of the plan's rule: a gain inside the drift of the model's two default loads is not
    # a gain the box can show - the verdict is "not decided", never "faster"
    return L.apply_drift(rows, drift or {})


def matrix_section(done: dict) -> list:
    """PLAN-speed-matrix-141's step 4: the table at the end - the best setup on THIS run's machine and what
    each switch is worth there.  One run is one machine (window.py --machine), so the section names it; the
    best is the measured arm with the most tokens/s on one chat (a NOT-RUN arm carries no number and is
    never the best).  The switches' worth is their change % on this machine."""
    lay = done.get("layouts", {}).get("layouts") or []
    machine = done.get("layouts", {}).get("machine") or "?"
    sw = done.get("switches", {}).get("switches") or []
    if not lay and not sw:
        return []                      # neither step ran: nothing to say about the matrix
    lines = ["", f"## the matrix - {machine}", ""]
    measured = [r for r in lay if r.get("status") == "pass" and r.get("tok_s") is not None]
    if measured:
        best = max(measured, key=lambda r: r["tok_s"])
        lines.append(f"best setup on {machine}: {best.get('item', '?')} "
                     f"({best['tok_s']} tok/s on one chat)")
    else:
        lines.append(f"best setup on {machine}: no measured arm")
    if lay:
        sizes = sorted({int(k[len("read_"):-len("_tok_s")]) for r in lay for k in r
                        if k.startswith("read_") and k.endswith("_tok_s")})
        head = ["setup", "status", "tok/s 1 chat", "tok/s 2 chats", "ms a step"]
        head += [f"{s // 1024}K read" if s >= 1024 else f"{s} read" for s in sizes]
        head += ["busy %", "drafter", "why"]
        lines += ["", "| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
        for r in sorted(lay, key=lambda r: (-(r["tok_s"] or 0), r.get("item", ""))):
            busy = r.get("busy_avg")
            busy_s = ",".join(str(b) for b in busy) if busy else "-"
            d = r.get("drafter") or {}
            drafter_s = (f"{d.get('acc_per_step')}/step" if d.get("acc_per_step") is not None else "-")
            row = [str(r.get("item", "?")), str(r.get("status", "?")),
                   str(r.get("tok_s") if r.get("status") != "not-run" else "-"),
                   str(r.get("tok_s_2chat") if r.get("status") != "not-run" else "-"),
                   str(r.get("ms_step") if r.get("status") != "not-run" else "-")]
            for s in sizes:
                row.append(str(r.get(f"read_{s}_tok_s") if r.get("status") != "not-run" else "-"))
            row += [busy_s, drafter_s, str(r.get("why") or "-")]
            lines.append("| " + " | ".join(row) + " |")
        # the manager's ruling (PLAN-speed-matrix-141, 12-24): "launches a step" is not measured by the
        # harness - the column stays null with its reason, and the table names the profiler figure as the
        # source (no launch counter goes into the engine)
        lines += ["", "launches a step: not measured by the harness - the engine reports no launch count; "
                      "the source is the profiler figure in ref/NEXT-nc-speed.md "
                      "(1603 launches/step on the NC path)"]
    if sw:
        lines += ["", f"what each switch is worth on {machine}:", "",
                  "| switch | change % | identical? | verdict |", "|---|---|---|---|"]
        for s in sw:
            ident = "-" if s.get("identical") is None else ("yes" if s["identical"] else "NO")
            lines.append(f"| {s.get('item', '?')} | {s.get('change_pct')} | {ident} "
                         f"| {s.get('verdict', '?')} |")
    return lines


def render_summary(done: dict, drift: dict | None = None, planned_drift=()) -> str:
    lines = ["# rc2 card window - the summary", "",
             "| item | off | on | change % | identical? | verdict |",
             "|---|---|---|---|---|---|"]
    for r in summary_rows(done, drift):
        ident = "-" if r.get("identical") is None else ("yes" if r["identical"] else "NO")
        off, on, change = ("-" if r.get(k) is None else r.get(k) for k in ("off", "on", "change_pct"))
        lines.append(f"| {r.get('item', '?')} | {off} | {on} | {change} | {ident} | {r.get('verdict', '?')} |")
    if drift or planned_drift:
        lines += ["", "## the drift pair (each model's default arm, measured at the front and the end)", ""]
        for model, d in sorted(drift.items()):
            same = d.get("identity_same")
            lines.append(f"- {model}: {d.get('first_tok_s')} -> {d.get('drift_tok_s')} tok/s "
                         f"({d.get('drift_pct')} %), identity answers "
                         + ("the same" if same else ("DIFFERENT" if same is False else "not measured")))
        # a planned pair with no pass record would otherwise vanish from the summary: the step still
        # passes and every gain ships unguarded with nothing saying the pair was never measured
        for model in sorted(m for m in planned_drift if m not in drift):
            lines.append(f"- {model}: the plan carries a drift load but the pair was never measured "
                         f"(no pass record - it failed, timed out or never ran): every gain of {model} "
                         f"ships unguarded")
    lines += matrix_section(done)
    lines += ["", "## the steps", ""]
    for name in STEP_ORDER:
        r = done.get(name)
        if r is None:
            lines.append(f"- {name}: not run")
        else:
            extra = ""
            if name == "files-load":
                files = r.get("files") or []
                extra = (f" ({sum(1 for e in files if e['status'] == 'pass')} loaded, "
                         f"{sum(1 for e in files if e['status'] == 'not-here')} not here yet, "
                         f"{sum(1 for e in files if e['status'] == 'timeout')} timed out, "
                         f"{sum(1 for e in files if e['status'] == 'fail')} failed)")
            elif name == "glimmer":
                vr = r.get("verify_rows") or []
                timing = ", ".join(f"{v['rows']} rows: "
                                   f"{(v.get('done') or {}).get('verify_ms', '?')} ms/step verify" for v in vr)
                d = r.get("drafted_vs_undrafted") or {}
                extra = f" ({timing or 'no verify rows'}; drafted == undrafted: {'yes' if d.get('identical') else 'NO'})"
            lines.append(f"- {name}: {r.get('status')} in {r.get('seconds')} s{extra}")
    return "\n".join(lines) + "\n"


def write_summary(a, done: dict) -> None:
    drift = L.drift_report(L.Book(a.out))
    try:
        planned = sorted({l["model"] for l in L.plan_for(a) if l.get("drift")})
    except (ValueError, OSError):
        planned = []   # no readable plan (configs missing): nothing to say the pair was planned
    text = render_summary(done, drift, planned)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.md").write_text(text, encoding="utf-8")
    print(text)


# ------------------------------------------------------------------------------------------- main
def skippable(prev: dict, a) -> tuple:
    """(skip?, why): a PASSed step is skipped on a restart - unless it is files-load and left a file
    "not here yet", which a later batch is exactly for (its records are kept, the rest loads)."""
    if not prev or prev.get("status") != "pass" or a.force:
        return False, ""
    if prev.get("step") == "files-load":
        left = [e.get("file") for e in (prev.get("files") or []) if e.get("status") == "not-here"]
        if left:
            return False, f"{len(left)} file(s) not here yet"
    return True, ""


def main(argv=None) -> int:
    a = parse_args(argv if argv is not None else sys.argv[1:])
    if a.worker:
        return run_worker(a)
    if a.plan:
        try:
            cost = L.parse_minutes(a.plan_minutes)
            print(L.render_plan(a, L.plan_for(a), cost), end="")
        except (ValueError, OSError) as e:
            ap_exit(str(e))
        return 0
    names = select_steps(a)
    if a.summary_only:
        write_summary(a, read_results(a.out))
        return 0
    missing = [w for w, need in (("--nc-config", ("files-load", "switches", "layouts")),
                                 ("--gl-config", ("files-load", "switches", "glimmer")),
                                 ("--build-dir", ("device-parity",)))
               if any(s in names for s in need) and not getattr(a, w[2:].replace("-", "_"))]
    if missing:
        ap_exit("these steps were selected but their input is missing: " + ", ".join(missing))
    _on_term(_signal_parent)
    rc = guard(a)
    if rc != 0:
        return rc
    done = read_results(a.out)
    failures = 0
    for name in names:
        prev = done.get(name)
        skip, why = skippable(prev, a)
        if skip:
            print(f"[window] step {name}: skip (already pass in {a.out / 'results.jsonl'}; --force re-runs)")
            continue
        if prev and prev.get("status") == "pass" and why:
            print(f"[window] step {name}: re-run ({why} - a later batch loads them; the records are kept)")
        result = run_step(a, name)
        append_result(a.out, result)
        done[name] = result
        if result.get("status") != "pass":
            failures += 1
    write_summary(a, done)
    print(f"[window] done: {len(names) - failures}/{len(names)} steps pass; "
          f"results {a.out / 'results.jsonl'}, summary {a.out / 'summary.md'}")
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except _ChildKilled:
        raise SystemExit(143)
    except KeyboardInterrupt:
        raise SystemExit(130)