#!/usr/bin/env python3
"""tools/gate/cards.py - the one "wait for the cards to empty" (PLAN-gate-wait-cards-empty): no engine load
starts while a previous engine - or the production the gate just stopped - still holds the cards.

The failure it fixes (ref/mangonel-6-saves-oom.out, the mangonel g4-saves FAIL): a load that starts while the
previous engine is still releasing VRAM dies at init - "CUDA2 expert-cache VMM OOM", then "cuBLAS init failed
on CUDA1".  Every caller here stops a server before the next load, but nothing waited for the cards to ACTUALLY
empty; the engine that loads into the tail of the last one OOMs.

The wait: poll nvidia-smi (rocm-smi where there is none) until EVERY named card reads <= below_mib MiB used
AND lists no compute process.  0 when the cards are empty, 1 on timeout - the timeout names each card's used
memory and every holder (pid, name, MiB, card), so the log says WHO kept the cards, and carries the fix.  A
box with neither smi is a NOTE, not a verdict (the _vram_block pattern in tools/release_gate.py).  A read that
fails is "not empty": the wait keeps going, and the timeout says the smi did not answer.

    tools/gate/cards.py wait [--gpus 0,1] [--below-mib 1024] [--timeout-s 180] [--poll-s 2]

The callers - tools/release_gate.py's model steps (the prod-clear wrap), tools/p3_exit.py's model checks,
tools/card_tests/p40_sweep.sh's serve_start and tools/card_tests/p40_repeatability.py's run_one - all run this
CLI, so the wait lives here once.  gpus None means every card the smi lists; a caller that owns only some of
them names them (Paul's box: --gpus 1, GPU 0 is his own).

The VRAM parsing is tools/mem_vs_ctx.py's (the one source for the smi shapes: parse_nvidia_used /
parse_rocm_used).  The process reads are nvidia-smi --query-compute-apps per card (the -i form
tools/card_tests/p40_gpu_state.py uses; the query has no card column, so one query per named card) and
rocm-smi --showpidgpus, both lenient - a process list that cannot be read is a NOTE once and the wait judges
on VRAM alone (an unverified flag combination must not brick every step).

Nothing here touches a card beyond the smi's READS: no engine, no model, no server.

    /opt/llm/saguaro/.venv/bin/python tools/gate/test_cards.py    (or python3; stdlib only, faked smi)
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import mem_vs_ctx as MVC  # noqa: E402  (the smi VRAM parsers: parse_nvidia_used / parse_rocm_used - the one source)

NVIDIA_SMI = "nvidia-smi"
ROCM_SMI = "rocm-smi"


def _first_int(text: str):
    """The first integer in a field that may carry a unit ("24000 MiB" -> 24000), None when there is none."""
    for tok in text.replace(",", " ").split():
        if tok.isdigit():
            return int(tok)
    return None


def read_used(smi: str, runner=None):
    """{card: MiB} from the smi's VRAM table, None when the read fails (the smi did not answer).  The shapes
    are tools/mem_vs_ctx.py's: nvidia-smi's index,memory.used CSV (nounits: already MiB) and rocm-smi's
    "GPU[n] : VRAM Total Used Memory (B)" lines."""
    runner = runner or subprocess.run
    cmd = ([NVIDIA_SMI, "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"] if smi == NVIDIA_SMI
           else [ROCM_SMI, "--showmeminfo", "vram"])
    try:
        proc = runner(cmd, capture_output=True, text=True)
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    text = proc.stdout or ""
    return MVC.parse_nvidia_used(text) if smi == NVIDIA_SMI else MVC.parse_rocm_used(text)


def read_procs(smi: str, cards, runner=None):
    """[(pid, name, mib-or-None, card)] for the named cards, None when the read fails.  nvidia-smi's process
    query carries no card column, so it is one query per card (-i); rocm-smi lists every card's processes in
    one table, read once and filtered to the named cards."""
    runner = runner or subprocess.run
    if smi == NVIDIA_SMI:
        out = []
        for gpu in cards:
            cmd = [NVIDIA_SMI, "--query-compute-apps=pid,process_name,used_memory",
                   "--format=csv,noheader", "-i", str(gpu)]
            try:
                proc = runner(cmd, capture_output=True, text=True)
            except OSError:
                return None
            if proc.returncode != 0:
                return None
            for line in (proc.stdout or "").splitlines():
                parts = [p.strip() for p in line.split(",", 2)]
                if len(parts) != 3 or not parts[0].isdigit():
                    continue
                out.append((int(parts[0]), parts[1], _first_int(parts[2]), gpu))
        return out
    cmd = [ROCM_SMI, "--showpidgpus"]
    try:
        proc = runner(cmd, capture_output=True, text=True)
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    out = []
    for line in (proc.stdout or "").splitlines():
        line = line.strip().strip("|").strip()
        if not line or not any(ch.isdigit() for ch in line):
            continue                                    # separators and empty lines carry no digits
        if "Process" in line or "PID" in line.upper():
            continue                                    # the table's header
        tokens = line.split()
        name = None
        ints = []
        for tok in tokens:
            if tok.isdigit():
                ints.append(int(tok))
            elif name is None:
                name = tok
        if len(ints) < 2:
            continue                                    # not a process row: first int is the pid, second the card
        out.append((ints[0], name or "?", None, ints[1]))
    return [p for p in out if p[3] in cards]


def _state(used, on_card, named):
    """The current state as lines: each named card's used memory (or that it has no reading) and every
    process on the named cards."""
    if used is None:
        return ["the smi did not answer"]
    state = [f"GPU {g}: no reading" if g not in used else f"GPU {g}: {used[g]:.0f} MiB used" for g in named]
    state += [f"pid {p[0]} {p[1]} on GPU {p[3]}" for p in on_card]
    return state


def _timeout_report(out, used, on_card, named, below_mib, timeout_s):
    """The timeout verdict: every named card's figure, every holder by pid, name and MiB, and the fix."""
    out(f"the cards did not empty within {timeout_s:g} s:")
    if used is None:
        out("  the smi did not answer")
    else:
        for g in named:
            out(f"  GPU {g}: no reading" if g not in used
                else f"  GPU {g}: {used[g]:.0f} MiB used (limit {below_mib} MiB)")
    for p in on_card:
        out(f"  pid {p[0]} {p[1]}" + (f" {p[2]} MiB" if p[2] is not None else "") + f" (GPU {p[3]})")
    out("  fix: stop the holder above or wait it out - a load that starts while the cards are not empty "
        "OOMs at init (ref/mangonel-6-saves-oom.out)")


def wait_cards_empty(gpus=None, below_mib=1024, timeout_s=180, poll_s=2,
                     runner=None, sleep=time.sleep, out=print) -> int:
    """Wait until every named card is empty - used <= below_mib MiB and no compute process on it: 0 empty,
    1 timeout.  gpus None: every card the smi lists.  A box with neither smi is a NOTE and 0 (nothing to
    wait for, the _vram_block pattern).  A read that fails is "not empty": the wait keeps going and the
    timeout says the smi did not answer; a process list that cannot be read is a NOTE once and the wait then
    judges on VRAM alone.  A line is printed only when the state changes - the wait is quiet while it waits."""
    runner = runner or subprocess.run
    smi = NVIDIA_SMI if shutil.which(NVIDIA_SMI) else (ROCM_SMI if shutil.which(ROCM_SMI) else None)
    if smi is None:
        out("NOTE: no nvidia-smi/rocm-smi here: the cards-empty wait could not run")
        return 0
    deadline = time.monotonic() + timeout_s
    procs_ok = True
    last = None
    while True:
        used = read_used(smi, runner)
        named = list(gpus) if gpus is not None else sorted(used or {})
        if procs_ok:
            procs = read_procs(smi, named, runner)
            if procs is None:
                procs_ok = False
                procs = []
                out("NOTE: the smi's process list could not be read: judging on VRAM alone")
        else:
            procs = []
        on_card = [p for p in procs if p[3] in named]
        missing = [g for g in named if used is None or g not in used]
        held = [g for g in named if used is not None and g in used and used[g] > below_mib]
        empty = not missing and not held and not on_card
        if gpus is None and used is None:
            empty = False                               # the cards could not be enumerated: not empty
        sig = (None if used is None else tuple((g, used[g]) for g in named),
               tuple((p[0], p[1], p[3]) for p in on_card))
        if sig != last:
            last = sig
            if empty:
                detail = ", ".join(f"GPU {g} at {used[g]:.0f} MiB" for g in named)
                out("the cards are empty" + (f": {detail}" if detail else ""))
            else:
                out("waiting for the cards to empty: " + "; ".join(_state(used, on_card, named)))
        if empty:
            return 0
        if time.monotonic() >= deadline:
            _timeout_report(out, used, on_card, named, below_mib, timeout_s)
            return 1
        sleep(poll_s)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cards.py",
                                 description="the one wait for the cards to empty (PLAN-gate-wait-cards-empty)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("wait", help="wait until every named card is empty (VRAM <= --below-mib, no compute "
                                    "process); 0 empty, 1 timeout")
    w.add_argument("--gpus", default="", help="comma-separated card indexes to wait on "
                                              "(default: every card the smi lists)")
    w.add_argument("--below-mib", type=int, default=1024, help="empty means used <= this many MiB (default 1024)")
    w.add_argument("--timeout-s", type=float, default=180, help="give up after this many seconds (default 180)")
    w.add_argument("--poll-s", type=float, default=2, help="seconds between polls (default 2)")
    a = ap.parse_args(argv)
    gpus = None
    if a.gpus.strip():
        try:
            gpus = [int(x) for x in a.gpus.split(",") if x.strip()]
        except ValueError:
            ap.error("--gpus wants comma-separated card indexes, e.g. 1 or 0,1")
    return wait_cards_empty(gpus=gpus, below_mib=a.below_mib, timeout_s=a.timeout_s, poll_s=a.poll_s)


if __name__ == "__main__":
    sys.exit(main())