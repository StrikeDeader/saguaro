#!/usr/bin/env python3
"""bench/card-1310/table.py - the 1.3.10 card batch's OUTPUT: one results table per host and a keep/drop line
per port.  Formatting and the verdict rule only - no card, no server, nothing run, so the rule can be read
and checked off-card (and re-checked when a row is added to ports.py).

    python3 bench/card-1310/table.py --host mangonel --demo     # the table's shape with dummy figures
    python3 bench/card-1310/table.py --host mortar --figures F.json

The plan (PLAN-card-prep-1310.md) asks for exactly two outputs: "one results table per host + a keep/drop
line per port".  The table's columns are the plan's arms - the 8K and 32K reads, the solo 512-token decode,
the two chats at once, the resumed turn's TTFT - plus the switch, the exactness gate and the verdict.

The keep/drop rule, and why it is what it is:

  FAIL-LOAD    a load the port rides FAILED (the plan's gap 2: one failed load - a switch that refuses to
               start - no longer aborts the whole batch; that port is recorded FAIL-LOAD with the failure's
               words and the batch goes on with the next load).
  KEEP         the port's on-arm answers byte-for-byte what the off-arm answers (a port that claims exact)
               AND the decode is at least `band` percent faster.  The house rule for a switch that may move
               its default (zerocopy-combine's report: "default on only if exact AND faster"; int-138a's
               table: "every new switch defaults off unless its report proved exact + faster").
  KEEP-WIN     exact, the decode FLAT (inside the band), and a READ wins: the 8K or the 32K read is at
               least 3 percent faster (the plan's gap 3 - the grade reads decode AND the 8K/32K reads AND
               the resumed TTFT, not decode alone; Dense F32 on the P40 - +7 % reads, decode flat - read
               neutral under the decode-only rule).  The win threshold is max(3 %, band): a win inside the
               noise band is noise.
  KEEP-NEUTRAL exact, and every graded figure is inside the band: nothing to change, the port stands as
               shipped.
  KEEP-SLOWER  exact, and the on-arm LOSES beyond the band on ANY graded figure - decode, the 8K read, the
               32K read or the resumed TTFT (a TTFT past the band is a loss): the DROP candidate - the
               switch stays off, the figure is the reason, and the row carries it.
  DROP-DIFFERS the answers differ on a port that claims byte-equal: a bug, not a tuning difference.
  NEEDS-KL     the port does not claim exact: the speed and the agreement are reported, the KL gate
               (tools/qfn/kl.py, printed with the row) decides - the batch never calls this a keep.
   NO-SWITCH    the port has no switch: nothing to A/B, its row rides the baseline load's numbers.

The 1.3.10 rows add four arm kinds (the port's `mode` field; ports.py), each with its own word - the batch
schedules and documents them, the manager runs them on the card:
   NOT-RUNNABLE mode="not_runnable" - cannot run on our hosts (ernie-bench: no ERNIE model); the row names
                who is asked instead (the plan: list it, do not fake a figure).
   TOOL-ARM     mode="tool" - an external tool measures it (ckpt-live-reuse: tools/qwen4/ckpt_reuse_bench.py),
                not the batch's arms; a separate long arm that yields to the timing loads.
   FUNCTIONAL   mode="functional" - a functional check, not a speed arm (cache-clear-api).
   CONFIG-AB    mode="config_ab" - a multi-arm run-config A/B (engram-table: three --ple-gguf arms); the
                batch schedules the config load, the arms are the manager's; speed only.
A crossed port (mode None + a `cross` field: q8-onecopy's negative arm, sfx-skip's and grid-pad's 2x2) grades
by the standard rule: its baseline-vs-on arm is the A/B, and the pon/ and cross/ arms' byte-equal compare is
the manager's multi-arm gate the row's note names.

A figure the run did not produce is "-" and the row says so; an over-budget load is marked in the note
rather than hidden, because an over-budget figure is still a figure but the manager must know.  A metric
neither arm measured grades nothing (None): a reads-only --arms pass still grades its reads.
"""
from __future__ import annotations

import argparse
import json

ROW_HEAD = ("| port | host | switch | decode tok/s off->on (delta) | 8K read | 32K read | 2 chats total "
            "tok/s | TTFT ms off->on | exactness | verdict | note |")
ROW_SEP = "|" + "-" * (len(ROW_HEAD) - 2) + "|"

READ_WIN_PCT = 3.0               # the plan: a port that wins reads by >= 3 % beyond the noise band, decode flat, is KEEP-WIN


def _num(x, fmt="%s"):
    return "-" if x is None else fmt % x


def delta_pct(off, on):
    if not off or on is None:
        return None
    return (on - off) / off * 100.0


def metric_deltas(fig):
    """The four graded deltas, off -> on, percent: the decode, the 8K read, the 32K read and the resumed
    TTFT (the plan's gap 3 grades ALL FOUR, not decode alone).  A metric one side did not measure is None -
    it grades nothing.  The TTFT's sign is the server's: a HIGHER TTFT is a loss."""
    off = fig.get("off") or {}
    on = fig.get("on") or {}
    return {"decode": delta_pct(off.get("decode_tps"), on.get("decode_tps")),
            "read8k": delta_pct(off.get("read8k_tps"), on.get("read8k_tps")),
            "read32k": delta_pct(off.get("read32k_tps"), on.get("read32k_tps")),
            "ttft": delta_pct(off.get("ttft_ms"), on.get("ttft_ms"))}


def lost_metrics(fig, band):
    """The graded metrics the on-arm lost beyond the band (the plan: one that loses ANY of them beyond the
    band is a DROP candidate).  A None delta (unmeasured) is never a loss."""
    lost = []
    for name, v in metric_deltas(fig).items():
        if v is None:
            continue
        if (v >= band) if name == "ttft" else (v <= -band):
            lost.append((name, v))
    return lost


def verdict(fig, port, band=2.0, fail=""):
    """The keep/drop word for one port's figures (see the module docstring).  `fig` is None when the port was
    not measured (a no-switch port, a planned arm, a load that failed); `fail` is the failure's words when a
    load the port rides FAILED (the plan: record that port as FAIL-LOAD and go on with the next load).

    The 1.3.10 rows add four arm kinds, each with its own word (the port's `mode` field; ports.py):
      NOT-RUNNABLE  mode="not_runnable" - cannot run on our hosts (ernie-bench: no ERNIE model); the row
                    names who is asked instead.
      TOOL-ARM      mode="tool" - an external tool measures it (ckpt-live-reuse), not the batch's arms; a
                    separate long arm that yields to the timing loads; the manager runs the tool.
      FUNCTIONAL    mode="functional" - a functional check, not a speed arm (cache-clear-api).
      CONFIG-AB     mode="config_ab" - a multi-arm run-config A/B (engram-table: three --ple-gguf arms);
                    the batch schedules the config load, the arms are the manager's.
    A crossed port (mode None + a `cross` field) grades by the standard rule below: its baseline-vs-on arm is
    the A/B, and the pon/ and cross/ arms' byte-equal compare is the manager's four-arm gate."""
    if fail:
        return "FAIL-LOAD"
    mode = port.get("mode")
    if mode == "not_runnable":
        return "NOT-RUNNABLE"
    if mode == "tool":
        return "TOOL-ARM"
    if mode == "functional":
        return "FUNCTIONAL"
    if mode == "config_ab":
        return "CONFIG-AB"
    if port.get("read_at") == "none":
        return "NO-SWITCH"
    if fig is None:
        return "NOT-MEASURED"
    if port.get("exact") is False:
        return "NEEDS-KL"
    if fig.get("identical") is False:
        return "DROP-DIFFERS"
    d = metric_deltas(fig)
    if all(v is None for v in d.values()):
        return "NOT-MEASURED"
    if lost_metrics(fig, band):                       # a loss on ANY graded figure: the DROP candidate
        return "KEEP-SLOWER"
    if d["decode"] is not None and d["decode"] >= band:
        return "KEEP"
    win = max(READ_WIN_PCT, band)                     # the plan's KEEP-WIN: reads beyond the noise band, decode flat
    if (d["read8k"] is not None and d["read8k"] >= win) or \
       (d["read32k"] is not None and d["read32k"] >= win):
        return "KEEP-WIN"
    return "KEEP-NEUTRAL"


def row(port, host, fig, band=2.0, note="", fail=""):
    """One results row.  `fig` is the port's {off: {...}, on: {...}, identical, decode_delta} or None;
    `fail` is the failure's words when a load the port rides failed (the row then says FAIL-LOAD)."""
    sw = port.get("switch") or ("- " if port.get("read_at") == "config" else "-")
    v = verdict(fig, port, band, fail)
    if fig is None:
        return ("| %s | %s | %s | - | - | - | - | - | %s | %s | %s |"
                % (port["name"], host, sw, "-" if port.get("exact") is not False else "kl-owed", v,
                   note or fail or port.get("note", "-")))
    off, on = fig.get("off") or {}, fig.get("on") or {}
    decode = "-"
    if off.get("decode_tps") is not None and on.get("decode_tps") is not None:
        decode = "%s->%s (%+.1f%%)" % (off["decode_tps"], on["decode_tps"], fig.get("decode_delta") or 0.0)
        # bug 3: the decode arm answers --decode-reps times and the row grades the MEDIAN - the table says
        # so and carries the spread (the single answer is +-47 % on an unlocked card)
        for side in (off, on):
            good = [x for x in (side.get("decode_samples") or []) if x is not None]
            if len(good) > 1:
                decode += " [decode median of %d, spread %.1f-%.1f]" % (len(good), min(good), max(good))
                break
    if port.get("exact") is False:
        exact = "kl-owed"
    elif fig.get("identical") is False:
        exact = "DIFFERS"
    elif fig.get("identical") is True:
        exact = "byte equal"
    else:
        exact = "?"
    return ("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
            % (port["name"], host, sw, decode,
               _num(off.get("read8k_tps")), _num(off.get("read32k_tps")),
               _num(on.get("chats_total_tps")),
               "%s->%s" % (_num(off.get("ttft_ms")), _num(on.get("ttft_ms"))),
               exact, v, note or "-"))


def keep_drop_line(port, host, fig, band=2.0, planned=False, fail=""):
    """The plan's second output: one line per port saying what to do with the switch."""
    v = verdict(fig, port, band, fail)
    sw = port.get("switch")
    if v == "FAIL-LOAD":
        return ("%s/%s: FAIL-LOAD - %s; the batch went on with the next load (the load's record.json and its "
                "serve/engine logs are under --out)" % (host, port["name"], fail))
    if v == "NOT-RUNNABLE":
        return ("%s/%s: NOT RUNNABLE on our hosts - the row names who is asked instead (the plan: list it, do "
                "not fake a figure)" % (host, port["name"]))
    if v == "TOOL-ARM":
        return ("%s/%s: TOOL ARM - a separate long run that yields to the timing loads; the manager runs %s "
                "(its own A/B, not the batch's arms); see the row's gate" %
                (host, port["name"], port.get("tool") or "the external tool"))
    if v == "FUNCTIONAL":
        return ("%s/%s: FUNCTIONAL CHECK - not a speed arm; the manager runs the witness the row's gate names"
                % (host, port["name"]))
    if v == "CONFIG-AB":
        return ("%s/%s: CONFIG A/B - the batch schedules the config load, the arms are the manager's (the row "
                "names them); speed only" % (host, port["name"]))
    if v == "NO-SWITCH":
        return "%s/%s: no switch - nothing to grade; its figures ride the baseline load" % (host, port["name"])
    if v == "NOT-MEASURED":
        if planned:
            return ("%s/%s: PLANNED - the batch has not run; the schedule above is what would produce its "
                    "figures" % (host, port["name"]))
        return "%s/%s: NOT MEASURED - the load did not produce figures; re-run it" % (host, port["name"])
    if v == "NEEDS-KL":
        return ("%s/%s: NEEDS THE KL GATE - the port does not claim byte-equal answers; the speed and the "
                "agreement are in the row, tools/qfn/kl.py decides" % (host, port["name"]))
    if v == "DROP-DIFFERS":
        return ("%s/%s: DROP - the answers differ on a port that claims byte-equal (%s); a bug, not a tuning "
                "difference" % (host, port["name"], fig.get("first_diff") or "see the row"))
    if v == "KEEP":
        return ("%s/%s: KEEP and flip the default - exact and %+.1f%% on decode" %
                (host, port["name"], metric_deltas(fig)["decode"] or 0.0))
    if v == "KEEP-SLOWER":
        lost = ", ".join("%s %+.1f%%" % (name, value) for name, value in lost_metrics(fig, band))
        return ("%s/%s: keep the switch OFF - a DROP candidate: exact but beyond the band on %s (the decode "
                "or a read or the TTFT lost; the figure is the reason, and the row carries it)" %
                (host, port["name"], lost))
    if v == "KEEP-WIN":
        d = metric_deltas(fig)
        return ("%s/%s: KEEP-WIN - exact, decode flat (%+.1f%%), and the reads win: 8K %+.1f%% / 32K %+.1f%% "
                "(the plan's read clause - the decode-only rule graded this neutral)" %
                (host, port["name"], d["decode"] or 0.0, d["read8k"] or 0.0, d["read32k"] or 0.0))
    return ("%s/%s: KEEP-NEUTRAL - exact and inside the band on decode, the reads and the TTFT: nothing to "
            "change, it stands as shipped" % (host, port["name"]))


def render(host, rows, band=2.0, title=None, planned=False, fails=None):
    """The host's table + its keep/drop lines.  `rows` is [(port, fig, note)]; `fails` is {port: the
    failure's words} for the ports a FAILED load carries (the plan: FAIL-LOAD, and the batch goes on)."""
    fails = fails or {}
    out = [title or ("# card-1310 on %s" % host), "", ROW_HEAD, ROW_SEP]
    for port, fig, note in rows:
        out.append(row(port, host, fig, band, note, fails.get(port["name"], "")))
    out.append("")
    out.append("## keep / drop")
    out.append("")
    for port, fig, note in rows:
        out.append("- " + keep_drop_line(port, host, fig, band, planned, fails.get(port["name"], "")))
    return "\n".join(out) + "\n"


def update_results(path, text):
    """The host's table into a results file: the section under '## <host>' is replaced, the file is created
    with a header when absent (the manager's per-host results file; port_batch.py's update_results shape)."""
    from pathlib import Path
    p = Path(path)
    head = "# card-1310 results - one table per host, one keep/drop line per port"
    lines = p.read_text(encoding="utf-8").splitlines() if p.is_file() else [head]
    marker = "## %s" % (text.splitlines()[0].split()[-1] if text else "")
    start = next((i for i, ln in enumerate(lines) if ln.strip() == marker), None)
    block = text.rstrip("\n").splitlines()
    if start is None:
        lines += [""] + block
    else:
        end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
        lines[start:end] = block
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


# ------------------------------------------------------------------------------------------------ demo
def _demoFig(off_dec, on_dec, identical=True, reads=None):
    """A dummy figure: `reads` is (off8k, on8k, off32k, on32k) when the demo wants a read's own delta (the
    plan's KEEP-WIN case: reads up, decode flat)."""
    r8o, r8n, r32o, r32n = reads or (900.0, 905.0, 800.0, 810.0)
    return {"off": {"decode_tps": off_dec, "read8k_tps": r8o, "read32k_tps": r32o, "ttft_ms": 42.0},
            "on": {"decode_tps": on_dec, "read8k_tps": r8n, "read32k_tps": r32n, "ttft_ms": 40.0,
                   "chats_total_tps": 120.0},
            "identical": identical, "decode_delta": delta_pct(off_dec, on_dec),
            "first_diff": "arm decode512: 'the' vs 'then'"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="mangonel", help="the host class (the table's host column)")
    ap.add_argument("--figures", help="a results.json the runner wrote (the figures come from it)")
    ap.add_argument("--demo", action="store_true", help="the table's shape with dummy figures")
    ap.add_argument("--band", type=float, default=2.0, help="the neutral band, percent (default 2.0)")
    ap.add_argument("--results", help="a results file to update (the table also prints)")
    ap.add_argument("--dry-run", action="store_true",
                    help="accepted and meaningless: this script formats, it runs nothing (the plan asks every "
                         "script to take --dry-run; this one has nothing to not-run)")
    a = ap.parse_args(argv)

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ports

    rows = ports.in_scope(a.host)
    figs = {}
    if a.figures:
        data = json.loads(Path(a.figures).read_text(encoding="utf-8"))
        figs = data.get("figures") or {}
    if a.demo:
        # dummy figures: the standard switch A/B rows get a decode win (KEEP) and the first one in scope a
        # read win (KEEP-WIN - the card-138 rule's example case, +7 % reads / decode flat); the second a
        # byte-equal port that differs (DROP-DIFFERS).  The mode rows (tool / functional / config_ab /
        # not_runnable) carry no standard load, so they stay unmeasured and demo as their mode word.
        std = [p["name"] for p in rows if p.get("read_at") != "none" and not p.get("mode")]
        figs = {name: _demoFig(90.0, 95.0) for name in std}
        if std:
            figs[std[0]] = _demoFig(90.0, 90.2, reads=(900.0, 963.0, 800.0, 856.0))
        if len(std) > 1:
            figs[std[1]] = _demoFig(90.0, 90.0, identical=False)

    out = []
    for p in rows:
        out.append((p, figs.get(p["name"]), ""))
    text = render(a.host, out, a.band)
    print(text)
    if a.results:
        print("updated", update_results(a.results, text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())