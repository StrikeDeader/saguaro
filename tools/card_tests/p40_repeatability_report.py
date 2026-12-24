#!/usr/bin/env python3
"""tools/card_tests/p40_repeatability_report.py - the rp1 table out of p40_repeatability.py's runs.jsonl
(PLAN-rp1-repeatability-p40): per arm and prompt, whether the runs are identical to each other, the first
differing position, and every arm's differences against the plain-greedy reference arm.

    ./tools/card_tests/p40_repeatability_report.py <runs.jsonl> [--ref C] [--arms A,B,C,D,E]
    ./tools/card_tests/p40_repeatability_report.py <runs.jsonl>            # what the batch's table says

Pure reading and comparison - no server, no card, no GPU: the batch (p40_repeatability.py) writes one
runs.jsonl line per (arm, run) with each probe's answer TEXT, its sha256 (first 16), its completion-token
count and its finish_reason, and this module turns those lines into the report the plan asks for.  The
server's API carries no token ids, so a "first differing token position" is the first differing CHARACTER
of the answer text - a proxy, and one that is exact wherever the runs' token counts are equal.

The reference arm (--ref, C by default) is the plain-greedy arm: drafting off, so every other arm's row
also says how many of its runs differ from the reference's majority answer and where the first of those
differences starts.  A cell whose runs are not all identical prints its distinct-answer count and the
first position at which any non-majority answer leaves the majority's; the per-run token counts ride along
because a count that differs between runs is a difference the character scan alone would understate.

A table of RESUMED runs says so (PLAN-g1-no-stale-resume): render()'s optional `resume` text - what the batch
said it did with the runs.jsonl it was handed, "resumed N runs from this tree (...)" or "fresh: ..." - prints
above the table, so a table built on runs another tree, config or build recorded never reads as this batch's
own.  The batch passes it; this module never computes it (it has no config and no tree to compute one from).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def load_runs(path) -> list:
    """The runs.jsonl lines as dicts, in file order; a malformed line stops the table (a half-read batch is
    never vouched for)."""
    out = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError as e:
                raise SystemExit(f"{path}:{n}: not JSON ({e}) - the batch's line is half-written; re-run it")
    return out


def first_difference(a: str, b: str):
    """The first position at which two answers differ: the index of the first differing character, or the
    length of the shorter one when one answer is a prefix of the other (one ran to its max_tokens and the
    other stopped early).  None when they are equal."""
    if a == b:
        return None
    k = 0
    la, lb = len(a), len(b)
    while k < la and k < lb and a[k] == b[k]:
        k += 1
    return k


def majority(records: list):
    """The cell's majority answer: the most common sha256, the first run's sha breaking a tie (the plan's
    "plain" comparison needs one answer per cell to compare against).  Returns (sha, text, n_voters)."""
    counts = Counter(r.get("sha") for r in records)
    top = counts.most_common()
    best = top[0][1]
    tied = [sha for sha, c in top if c == best]
    order = {r.get("sha"): i for i, r in enumerate(records)}
    sha = min(tied, key=lambda s: order.get(s, 1 << 30))
    text = next(r.get("text", "") for r in records if r.get("sha") == sha)
    return sha, text, best


def cell_verdict(records: list):
    """One (arm, prompt) cell: what the runs say about each other.  `records` are the cell's probe lines in
    run order; the answer is the plan's three figures plus the per-run detail the table prints."""
    n = len(records)
    if n == 0:
        return {"n": 0, "identical": None, "distinct": 0, "first_diff": None,
                "shas": [], "tokens": [], "finishes": []}
    maj_sha, maj_text, _voters = majority(records)
    identical = len({r.get("sha") for r in records}) == 1
    distinct = len({r.get("sha") for r in records})
    first = None
    if not identical:
        for r in records:
            if r.get("sha") == maj_sha:
                continue
            d = first_difference(r.get("text", ""), maj_text)
            if d is not None and (first is None or d < first):
                first = d
    return {"n": n, "identical": identical, "distinct": distinct, "first_diff": first,
            "shas": [r.get("sha", "?")[:8] for r in records],
            "tokens": [r.get("tokens") for r in records],
            "finishes": [r.get("finish") for r in records]}


def vs_reference(records: list, ref_text: str):
    """How a cell's runs differ from the reference arm's majority answer: the count that differ and the first
    differing position any of them shows against it."""
    differ, first = 0, None
    for r in records:
        if r.get("sha") == ref_text.get("sha"):
            continue
        differ += 1
        d = first_difference(r.get("text", ""), ref_text.get("text", ""))
        if d is not None and (first is None or d < first):
            first = d
    return differ, first


def cells(runs: list):
    """(arm, prompt) -> the cell's probe records in run order, and the arms in first-seen order."""
    per, order = {}, []
    for r in runs:
        arm, run = str(r.get("arm", "?")), r.get("run")
        for p in r.get("probes") or []:
            key = (arm, p.get("p", "?"))
            if key not in per:
                per[key] = []
                if arm not in order:
                    order.append(arm)
            per[key].append((run, p))
    for key in per:
        per[key] = [p for _run, p in sorted(per[key], key=lambda t: (t[0] is None, t[0]))]
    return per, order


def render(runs: list, ref: str = "C", resume: str = "") -> str:
    """The whole report as text: one row per (arm, prompt), then one summary line per arm.  `resume` is what the
    batch said it did with the runs.jsonl it was given - "resumed N runs from this tree (...)" or "fresh: ..."
    (PLAN-g1-no-stale-resume) - printed above the table so a table of resumed runs never reads as a table of
    this batch's own."""
    per, order = cells(runs)
    prompts = sorted({p for (_a, p) in per}, key=lambda s: (len(s), s))
    ref_cells = {(p): v for (a, p), v in per.items() if a == ref}
    ref_major = {p: majority(v) for p, v in ref_cells.items()}
    lines = []
    if resume:
        lines.append(resume)
        lines.append("")
    head = ("arm   prompt  runs  identical  distinct  first-diff  vs-%s differ  vs-%s first  tokens"
            % (ref, ref))
    lines.append(head)
    lines.append("-" * len(head))
    identical_by_arm = {}
    for arm in order:
        same = total = 0
        for p in prompts:
            recs = per.get((arm, p))
            if recs is None:
                continue
            v = cell_verdict(recs)
            total += 1
            if v["identical"]:
                same += 1
            rm = ref_major.get(p)
            if rm:
                differ, dfirst = vs_reference(recs, {"sha": rm[0], "text": rm[1]})
            else:
                differ = dfirst = "-"
            tok = ",".join(str(t) if t is not None else "?" for t in v["tokens"])
            lines.append("%-5s %-7s %-5d %-10s %-9d %-11s %-12s %-13s %s" % (
                arm, p, v["n"],
                {True: "yes", False: "NO", None: "-"}[v["identical"]],
                v["distinct"],
                v["first_diff"] if v["first_diff"] is not None else "-",
                differ,
                "-" if dfirst is None else dfirst,
                tok))
        identical_by_arm[arm] = (same, total)
    lines.append("")
    for arm in order:
        same, total = identical_by_arm[arm]
        verdict = ("%d/%d prompts identical across all their runs" % (same, total)) if total else "no runs"
        lines.append("arm %s: %s" % (arm, verdict))
    lines.append("")
    lines.append("notes: \"identical\" is every recorded run's answer sha equal; \"first-diff\" is the first")
    lines.append("differing character of the first non-majority answer against the majority's (the API carries no")
    lines.append("token ids, so a character position is the proxy for the token position - exact wherever the")
    lines.append("runs' token counts are equal); \"vs-%s differ\" counts the cell's runs whose answer differs" % ref)
    lines.append("from the reference arm's majority answer, \"vs-%s first\" the first differing character any of" % ref)
    lines.append("them shows against it.  A cell with fewer runs than the batch asked for is a resumed or")
    lines.append("interrupted batch's: its figures cover the runs the line holds.")
    skips = {}
    for r in runs:
        for k in r.get("skipped") or []:
            skips.setdefault((str(r.get("arm", "?")), k.get("p", "?")), k.get("why", ""))
    for (arm, p), why in sorted(skips.items()):
        lines.append("skipped: arm %s prompt %s - %s" % (arm, p, why))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", help="the batch's runs.jsonl")
    ap.add_argument("--ref", default="C", help="the plain-greedy reference arm (default C)")
    ap.add_argument("--arms", default="", help="comma-separated arms to show (default: every arm in the file)")
    args = ap.parse_args(argv)
    path = Path(args.runs)
    if not path.is_file():
        print("no such file: %s" % path, file=sys.stderr)
        return 2
    runs = load_runs(path)
    if args.arms.strip():
        keep = {a.strip() for a in args.arms.split(",") if a.strip()}
        runs = [r for r in runs if str(r.get("arm")) in keep]
    print(render(runs, ref=args.ref))
    return 0


if __name__ == "__main__":
    sys.exit(main())