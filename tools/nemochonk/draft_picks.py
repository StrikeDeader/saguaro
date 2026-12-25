#!/usr/bin/env python3
"""tools/nemochonk/draft_picks.py - the drafter's pick against the main model's own pick, PER POSITION, read off
a saved draft run (PLAN-nc-draft-accept-141; ref/NEXT-nc-speed.md item 4: "compare greedy draft vs trunk top-1
on the same positions").  It reads the trace nemochonk_model_run --draft-trace writes (one line per decode
step), never a card, a server or a GPU: the card run is the manager's, this is the reading of it.

WHAT A STEP IS.  One greedy speculative step: the drafter offers `w - 1` tokens after the anchor (the MTP head's
depth chain), and the trunk verifies them in one pass, an argmax at every cell.  Cell c's argmax is the token the
trunk itself would put after toks[c]; draft position c offered toks[c + 1].  A position MATCHES when the two are
the same id; the greedy acceptance is the longest matching PREFIX (a rejected draft ends the step - the tokens
after it are never emitted), which is the figure that sets the speedup.  The trace carries both the drafts and
the trunk's own picks, so this tool can show the raw per-position agreement AND the prefix acceptance - the
difference between them is exactly what a depth whose early position is wrong costs the positions after it.

THE TRACE (nemochonk_model_run --draft-trace <file>, "DT1" lines; blank lines and #-comments ignored):
    DT1 <pos> <anchor> <w> <acc> <drafts> <picks> [<q>]
      pos      the anchor's position in the conversation
      anchor   the anchor token id (toks[0], the last sampled token)
      w        the step's width: 1 anchor + (w - 1) drafts
      acc      the greedy accepted prefix length (0 .. w - 1) - the step's own count, re-derived and cross-checked
      drafts   the w - 1 drafted ids, comma-separated (toks[1 .. w-1])
      picks    the w trunk argmax ids, comma-separated (picks[0 .. w-1]; picks[c] is the trunk's pick after toks[c])
      q        optional: the w - 1 drafts' own softmax probability (the drafter's confidence), comma-separated

WHAT IT PRINTS.  One row per draft position (1 = the first draft): how many steps offered it, how many that
position matched the trunk's pick (raw agreement, independent of the prefix), how many the prefix reached it
(the acceptance that counts), both rates, and - when q is present - the mean confidence of a matching vs a
mismatching offer at that position (a confident miss is a different fault from an unsure one).  Then the run's
totals: drafts offered, accepted, the acceptance, the mean accepted length (1 + accepted / steps), and the
per-step width histogram.  --verbose adds one line per step with the two pick lists and the first mismatch.

    draft_picks.py TRACE [--verbose] [--json OUT]

Exit 0 on a readable trace (even an empty one - it says so), 2 on a usage / parse error.  The parsing and the
arithmetic are pinned by tools/nemochonk/test_draft_picks.py - no card, no server, no GPU here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


class TraceError(ValueError):
    """A line that is not a DT1 record (the caller turns it into a refusal, never a silent skip)."""


def parse_line(line: str):
    """One DT1 line as a dict, or None for a blank / #-comment line, or TraceError on a malformed record.

    The fields are positional (see the module docstring); q is optional (6 fields, no q; 7 fields, with q).
    """
    s = line.strip()
    if not s or s.startswith("#"):
        return None
    parts = s.split()
    if not parts or parts[0] != "DT1":
        raise TraceError(f"not a DT1 line: {line!r}")
    if len(parts) not in (7, 8):
        raise TraceError(f"DT1 line has {len(parts)} fields, want 7 or 8: {line!r}")
    try:
        pos, anchor, w, acc = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
    except ValueError as e:
        raise TraceError(f"DT1 line's leading figures are not ints ({e}): {line!r}") from e
    drafts = _ints(parts[5], "drafts")
    picks = _ints(parts[6], "picks")
    q = _floats(parts[7], "q") if len(parts) == 8 else None
    if w < 1:
        raise TraceError(f"DT1 line's width {w} is below 1: {line!r}")
    if len(drafts) != w - 1:
        raise TraceError(f"DT1 line carries {len(drafts)} drafts for width {w} (want {w - 1}): {line!r}")
    if len(picks) != w:
        raise TraceError(f"DT1 line carries {len(picks)} picks for width {w} (want {w}): {line!r}")
    if q is not None and len(q) != w - 1:
        raise TraceError(f"DT1 line carries {len(q)} q values for width {w} (want {w - 1}): {line!r}")
    if not (0 <= acc <= w - 1):
        raise TraceError(f"DT1 line's accepted prefix {acc} is outside 0..{w - 1}: {line!r}")
    # the prefix the line claims must be the prefix the picks and drafts actually give
    want = 0
    while want < w - 1 and drafts[want] == picks[want]:
        want += 1
    if want != acc:
        raise TraceError(f"DT1 line claims acc {acc} but its drafts/picks give a prefix of {want}: {line!r}")
    return {"pos": pos, "anchor": anchor, "w": w, "acc": acc, "drafts": drafts, "picks": picks, "q": q}


def _ints(field: str, name: str) -> list[int]:
    out = []
    for tok in field.split(","):
        if tok == "":
            raise TraceError(f"DT1 line's {name} list has an empty element: {field!r}")
        try:
            out.append(int(tok))
        except ValueError as e:
            raise TraceError(f"DT1 line's {name} list is not ints ({e}): {field!r}") from e
    return out


def _floats(field: str, name: str) -> list[float]:
    out = []
    for tok in field.split(","):
        if tok == "":
            raise TraceError(f"DT1 line's {name} list has an empty element: {field!r}")
        try:
            out.append(float(tok))
        except ValueError as e:
            raise TraceError(f"DT1 line's {name} list is not floats ({e}): {field!r}") from e
    return out


def parse_trace(text: str) -> list[dict]:
    """Every DT1 record in a trace's text, in order.  Raises TraceError on the first malformed record."""
    return [rec for rec in (parse_line(ln) for ln in text.splitlines()) if rec is not None]


def summarize(steps: list[dict]) -> dict:
    """The per-position and run-wide figures of a step list.

    Per draft position i (0-based; the report shows it as i + 1):
      offered   steps whose width carried a draft at i (w - 1 > i)
      matched   of those, steps where drafts[i] == picks[i] (raw agreement at i, prefix or not)
      reached   of those, steps whose greedy prefix reached i (acc > i) - the acceptance that counts
      q_match / q_miss  the mean draft confidence at i where it matched / missed (None when the trace has no q)
    Run-wide: offered, accepted (the prefix total), acceptance, mean accepted length, width histogram.
    """
    per_pos: list[dict] = []
    offered = accepted = steps_n = 0
    widths: dict[int, int] = {}
    # every position a step in this trace actually offered, however deep: a fixed cap would silently drop the
    # deeper positions from offered/per_position while `accepted` still counted them, inflating acceptance
    max_drafts = max((st["w"] - 1 for st in steps), default=0)
    for i in range(max_drafts):
        offered_i = matched_i = reached_i = 0
        q_match = []
        q_miss = []
        for st in steps:
            w = st["w"]
            if w - 1 <= i:
                continue
            offered_i += 1
            if st["drafts"][i] == st["picks"][i]:
                matched_i += 1
                if st["q"] is not None:
                    q_match.append(st["q"][i])
            elif st["q"] is not None:
                q_miss.append(st["q"][i])
            if st["acc"] > i:
                reached_i += 1
        if offered_i == 0:
            break
        per_pos.append({
            "position": i + 1,
            "offered": offered_i,
            "matched": matched_i,
            "match_rate": matched_i / offered_i,
            "reached": reached_i,
            "reach_rate": reached_i / offered_i,
            "q_match": (sum(q_match) / len(q_match)) if q_match else None,
            "q_miss": (sum(q_miss) / len(q_miss)) if q_miss else None,
        })
        offered += offered_i
    for st in steps:
        steps_n += 1
        accepted += st["acc"]
        widths[st["w"]] = widths.get(st["w"], 0) + 1
    return {
        "steps": steps_n,
        "offered": offered,
        "accepted": accepted,
        "acceptance": (accepted / offered) if offered else None,
        "mean_accepted_len": (1.0 + accepted / steps_n) if steps_n else None,
        "per_position": per_pos,
        "widths": dict(sorted(widths.items())),
    }


def format_report(summary: dict, verbose: bool = False, steps: list[dict] | None = None) -> str:
    """The human-readable report of a summarize() result (and, with verbose, the per-step lines)."""
    out: list[str] = []
    if summary["steps"] == 0:
        return "draft-picks: the trace holds no decode steps (no drafts were offered - was --draft set?)"
    out.append(f"draft-picks: {summary['steps']} steps, {summary['offered']} drafts offered, "
               f"{summary['accepted']} accepted ({summary['acceptance'] * 100:.1f}%), "
               f"mean accepted length {summary['mean_accepted_len']:.3f}")
    widths = ", ".join(f"w{w}x{n}" for w, n in summary["widths"].items())
    out.append(f"  step widths: {widths}")
    out.append("  pos  offered  matched (rate)      reached-prefix (rate)   q match / q miss")
    for p in summary["per_position"]:
        qm = f"{p['q_match']:.3f}" if p["q_match"] is not None else "  -  "
        qxs = f"{p['q_miss']:.3f}" if p["q_miss"] is not None else "  -  "
        out.append(f"  {p['position']:>3}  {p['offered']:>7}  {p['matched']:>7} ({p['match_rate'] * 100:5.1f}%)   "
                   f"{p['reached']:>7} ({p['reach_rate'] * 100:5.1f}%)        {qm} / {qxs}")
    first = summary["per_position"][0]
    last = summary["per_position"][-1]
    if len(summary["per_position"]) > 1 and last["match_rate"] < first["match_rate"]:
        out.append(f"  note: raw agreement falls from {first['match_rate'] * 100:.1f}% at position 1 to "
                   f"{last['match_rate'] * 100:.1f}% at position {last['position']} - the deeper draft positions "
                   f"(the chain's feedback rows) agree with the trunk less than the first does")
    if verbose and steps:
        out.append("  per step:")
        for st in steps:
            first_bad = next((i for i in range(st["w"] - 1) if st["drafts"][i] != st["picks"][i]), None)
            tail = "all" if first_bad is None else f"first mismatch at draft {first_bad + 1}"
            out.append(f"    pos {st['pos']} anchor {st['anchor']} w {st['w']} acc {st['acc']} ({tail}) "
                       f"drafts {st['drafts']} picks {st['picks']}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="the drafter's pick vs the trunk's, per position, off a saved run")
    ap.add_argument("trace", help="the nemochonk_model_run --draft-trace file (DT1 lines)")
    ap.add_argument("--verbose", action="store_true", help="one line per step with both pick lists")
    ap.add_argument("--json", metavar="OUT", help="also write the summary as JSON to OUT")
    a = ap.parse_args(argv)
    try:
        text = Path(a.trace).read_text(encoding="utf-8")
    except OSError as e:
        print(f"draft-picks: cannot read {a.trace}: {e}", file=sys.stderr)
        return 2
    try:
        steps = parse_trace(text)
    except TraceError as e:
        print(f"draft-picks: {e}", file=sys.stderr)
        return 2
    summary = summarize(steps)
    print(format_report(summary, verbose=a.verbose, steps=steps))
    if a.json:
        Path(a.json).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())