#!/usr/bin/env python3
"""tools/nemochonk/nc_parity.py - the load-based parity test (docs/NEW-MODEL-CHECKLIST.md section 1; PLAN-
nemochonk row N1.8: "real 100K-250K agent contexts under load"), driven by tools/nemochonk/nc_cards.py's
parity check.  The same agent-style workload on the new engine and on production Qwen4 (the comparison IS the
gate: "the new engine must match or beat the old one before agents, Hermes or a production default move to
it" - so a run without a baseline FAILs, ds4_w4a8_kl's rule).

The workload (the checklist's five, on a test copy of the config - cardrun's rule: its own port, log and
saved-conversation folder, nothing written into the install):
  decode   4 conversations at ~30K / 100K / 250K tokens of context, all decoding (bodies sized by the
           server's own /tokenize through park_build.py - the measured builder, never a character guess);
           each conversation's decode tok/s from its usage's completion tokens over its read-adjusted wall
           time, the engine's own "prompt N tokens = ... (Y tok/s)" line (ds4_w4a8_kl's parse_read) the
           read arm;
  read     a 64K+ read (--read-tokens, the checklist's "64K+") arriving while 3 conversations decode: its
           read tok/s and the others' decode tok/s DURING it (decode-during-read);
  displace a conversation displaced (more conversations than the config's slots) and brought back:
           restore-ram, the bring-back request's time to answer;
  reload   the engine restarted with all of them saved: restore-disk, the median first-answer time after
           the restart;
  soak     --minutes (10 by default) of tokens a minute and per-card busy % (nvidia-smi / rocm-smi sampled
           every second): tokens-per-min and busy-pct, and PARITY-STALL for every stretch where every card
           sat at 0 for --stall-secs or more - the checklist's "look for any stretch where every card and
           the bus sit at 0" (the bus figure is the manager's to read off the box; the cards' 0 is the
           tool's).

Every figure prints as one canonical line - "PARITY <arm> <value> <unit>" - the rows land in --out/rows.txt,
and the verdict is nc_cards.parity_verdict's (stalls FAIL, a missing arm FAILs, no baseline FAILs, with one
every shared arm must match or beat production within the tolerance - seconds arms lower is better, tok/s and
tokens-per-min higher; busy-pct is recorded, never compared).  The baseline is the same script run against
the production Qwen4 config (same --sizes / --minutes), its rows.txt passed with --baseline.

    nc_parity.py --config CFG --port 8097 --out DIR [--minutes 10] [--sizes 30000,100000,250000]
                 [--convs 4] [--read-tokens 65536] [--vendor nvidia|amd] [--baseline ROWS]
                 [--tolerance 0.05] [--decode-secs 120] [--stall-secs 10] [--timeout 1800]

Prints the PARITY lines, the house PASS:/FAIL: line (cardrun's verdict) and exits with it.  The parsing and
the verdicts are pinned by tools/nemochonk/test_nc_cards.py - no card, no server, no GPU here.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "card_tests"))
sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))

import nc_cards as NC                   # noqa: E402  (the row grammar + the verdict)
import cardrun as CR                    # noqa: E402  (the test copy, the requests, the verdict line)
import park_build as PB                 # noqa: E402  (the measured-size body builder)
import ds4_w4a8_kl as KL                # noqa: E402  (the engine log's read line parser - called)

BUSY_NVIDIA = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
BUSY_AMD = ["rocm-smi", "--showuse"]


def busy_sample(vendor: str):
    """Every card's busy % now, or None when the box's tool did not answer (a run that cannot read the cards
    cannot report busy-pct - the arm is then missing and the verdict says so)."""
    cmd = BUSY_NVIDIA if vendor == "nvidia" else BUSY_AMD
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    if vendor == "amd":
        # rocm-smi --showuse prints "GPU[<i>] use (%): <v>" per card: the use (%) figure IS the busy %.  A
        # generic \d{1,3} scan also caught the GPU index (the "0" in "GPU[0] use (%): 42"), biasing the
        # recorded busy-pct downward; anchoring on "use (%)" reads the utilisation and nothing else.
        nums = re.findall(r"use \(%\):\s*(\d{1,3})", p.stdout or "")
    else:
        # nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits: one figure per line
        nums = re.findall(r"\b(\d{1,3})\b", p.stdout or "")
    vals = [int(n) for n in nums if int(n) <= 100]
    return vals or None


def pick_read(log: str, want_tokens: int) -> dict:
    """The engine's read line for the read THIS arm measured: the READ_LINE match whose prompt token count is
    closest to want_tokens.  ds4_w4a8_kl.parse_read takes the LAST matching line, but the decoders run beside
    the 64K+ read and each continuation request prints its own "prompt N tokens = ... (Y tok/s)" line at its
    body's size (30K / 100K / 250K), so the last line in the joined log is not necessarily the read's - a
    decoder completing after the read would otherwise become the read-<tokens//1000>k arm.  The read's own
    prompt is want_tokens and the decoders sit at other sizes, so closest-to-want_tokens attributes the arm to
    the request actually measured (a decoder set to want_tokens itself would tie - the default 65536 does
    not).  {} when the log holds no read line (the arm is then missing, which the verdict reads as a fail)."""
    best, best_d = {}, None
    for m in KL.READ_LINE.finditer(log or ""):
        toks = int(m.group(1))
        d = abs(toks - want_tokens)
        if best_d is None or d < best_d:
            best_d = d
            best = {"tokens": toks, "reused": int(m.group(2)), "read": int(m.group(3)),
                    "read_ms": int(m.group(4)), "read_tok_s": float(m.group(5))}
    return best


class Workload:
    """The five phases over one test copy.  Every figure prints as a PARITY line as it is measured and is
    collected for the verdict; a phase that cannot be measured says so on its line's absence, never as a
    silent skip."""

    def __init__(self, a, rows: list, stalls: list):
        self.a = a
        self.rows = rows
        self.stalls = stalls
        self.server = None
        self.port = a.port

    def emit(self, arm: str, value: float, unit: str):
        self.rows.append({"arm": arm, "value": float(value), "unit": unit})
        print(f"PARITY {arm} {value:.1f} {unit}", flush=True)

    # ---- the bodies
    def measure(self, msgs):
        return CR.tokenize_count(self.port, msgs)

    def build_bodies(self, sizes):
        out = []
        for i, n in enumerate(sizes):
            msgs, count = PB.build(n, f"parity-{i}", "Summarise the conversation so far in one line.",
                                   "Sure.", self.measure)
            body = PB.make_body(msgs)
            body["max_tokens"] = 64
            body["temperature"] = 0.0
            out.append({"size": n, "body": body, "count": count})
        return out

    # ---- one conversation's decode phase
    def decode_one(self, body):
        """One conversation's first request: the engine log's read line is the read arm; the decode figure is
        the completion tokens over the wall time minus the engine's own read.  -> (decode tok/s, read dict).
        read_engine_log() already starts at this run's engine_mark, so the log is read whole - slicing it
        again by the mark would drop a further engine_mark bytes of THIS run's log on a reused --out."""
        t0 = time.monotonic()
        reply = CR.ask(self.port, body, timeout=self.a.timeout)
        elapsed = time.monotonic() - t0
        log = self.server.read_engine_log() if self.server else ""
        read = KL.parse_read(log)
        usage = reply.get("usage") or {}
        completion = int(usage.get("completion_tokens") or 0)
        read_s = (read["read_ms"] / 1000.0) if read else 0.0
        decode_s = completion / max(elapsed - read_s, 0.001) if completion else 0.0
        return decode_s, read

    # ---- phase 1+2: the conversations decode; their first reads are the read arms
    def decode_phase(self, bodies):
        per_size = {}
        marks = {}
        for b in bodies:
            decode_s, read = self.decode_one(b["body"])
            if read:
                marks.setdefault(b["size"], read["read_tok_s"])
            per_size.setdefault(b["size"], []).append(decode_s)
        for size in sorted(per_size):
            vals = [v for v in per_size[size] if v > 0]
            if vals:
                self.emit(f"decode-{size}", statistics.median(vals), "tok/s")
        for size, v in sorted(marks.items()):
            self.emit(f"read-{size}", v, "tok/s")

    # ---- phase 3: the 64K+ read under 3 decoding
    def read_under_load(self, bodies, read_body):
        holders = [{"tokens": 0} for _ in bodies[:3]]
        threads = [threading.Thread(target=self._decode_window, args=(b["body"], self.a.decode_secs, h),
                                    daemon=True)
                   for b, h in zip(bodies[:3], holders)]
        for t in threads:
            t.start()
        time.sleep(2.0)                      # let the decoders settle into their requests
        t0 = time.monotonic()
        try:
            CR.ask(self.port, read_body, timeout=self.a.timeout)
        except (CR.AnswerError, OSError) as e:
            print(f"the read under load failed: {e}", flush=True)
        elapsed = time.monotonic() - t0
        for t in threads:
            t.join(timeout=max(1.0, self.a.decode_secs - elapsed))
        log = self.server.read_engine_log()   # whole, from this run's mark - no second slice (see decode_one)
        read = pick_read(log, self.a.read_tokens)   # the 64K+ read's OWN line, never a decoder's (F4)
        if read:
            self.emit(f"read-{read['tokens'] // 1000}k", read["read_tok_s"], "tok/s")
        # the others' decode DURING the read: their tokens over the read's own wall time
        during = sum(h["tokens"] for h in holders)
        if during and elapsed > 0:
            self.emit("decode-during-read", during / elapsed, "tok/s")
        else:
            print("PARITY decode-during-read 0.0 tok/s   (the decoders answered nothing during the read - "
                  "the read starved them; the verdict reads the zero)", flush=True)
            self.rows.append({"arm": "decode-during-read", "value": 0.0, "unit": "tok/s"})

    def _decode_window(self, body, secs, holder):
        """Decoding for about `secs`: short requests until the window is up; tokens counted on the holder."""
        t_end = time.monotonic() + secs
        b = dict(body, max_tokens=256)
        while time.monotonic() < t_end:
            try:
                reply = CR.ask(self.port, b, timeout=self.a.timeout)
            except (CR.AnswerError, OSError):
                break
            usage = reply.get("usage") or {}
            holder["tokens"] += int(usage.get("completion_tokens") or 0)
            if time.monotonic() >= t_end:
                break

    # ---- phase 4: displaced and brought back (restore-ram)
    def displace_phase(self, bodies):
        extra = dict(bodies[0]["body"], max_tokens=32)
        threads = []
        for i in range(self.a.convs + 2):           # more conversations than the config's slots
            threads.append(threading.Thread(target=self._ask_quiet, args=(dict(extra),), daemon=True))
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=self.a.timeout)
        # the brought-back conversation: the first one's history sent again (its context was displaced while
        # the extra conversations ran), timed - the answer's wall time is the bring-back's
        t0 = time.monotonic()
        try:
            CR.ask(self.port, extra, timeout=self.a.timeout)
            self.emit("restore-ram", time.monotonic() - t0, "s")
        except (CR.AnswerError, OSError) as e:
            print(f"the bring-back request failed: {e}", flush=True)

    def _ask_quiet(self, body):
        try:
            CR.ask(self.port, body, timeout=self.a.timeout)
        except (CR.AnswerError, OSError):
            pass

    # ---- phase 5: the reload with all saved (restore-disk)
    def reload_phase(self, bodies):
        self.server.restart()
        times = []
        for b in bodies:
            t0 = time.monotonic()
            try:
                CR.ask(self.port, dict(b["body"], max_tokens=32), timeout=self.a.timeout)
                times.append(time.monotonic() - t0)
            except (CR.AnswerError, OSError):
                pass
        if times:
            self.emit("restore-disk", statistics.median(times), "s")

    # ---- phase 6: the soak (tokens a minute, per-card busy %, the stall hunt)
    def soak_phase(self, bodies, minutes):
        stop = threading.Event()
        samples = []           # (monotonic t, [busy per card])
        counts = {}

        def sampler():
            while not stop.is_set():
                vals = busy_sample(self.a.vendor)
                if vals is not None:
                    samples.append((time.monotonic(), vals))
                stop.wait(1.0)

        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        t0 = time.monotonic()
        total = 0
        while time.monotonic() - t0 < minutes * 60.0:
            for i, b in enumerate(bodies):
                try:
                    reply = CR.ask(self.port, dict(b["body"], max_tokens=256), timeout=self.a.timeout)
                except (CR.AnswerError, OSError):
                    continue
                usage = reply.get("usage") or {}
                total += int(usage.get("completion_tokens") or 0)
                counts[i] = counts.get(i, 0) + int(usage.get("completion_tokens") or 0)
        elapsed_min = (time.monotonic() - t0) / 60.0
        stop.set()
        th.join(timeout=5.0)
        if elapsed_min > 0:
            self.emit("tokens-per-min", total / elapsed_min, "tok/min")
        if samples:
            per_card = [statistics.mean(s[1][c] for s in samples)
                        for c in range(max(len(s[1]) for s in samples))]
            self.emit("busy-pct", statistics.mean(per_card), "%")
            # the stall hunt: every card at 0 for --stall-secs or more
            run_start = None
            for t, vals in samples:
                if all(v == 0 for v in vals):
                    run_start = t if run_start is None else run_start
                    if t - run_start >= self.a.stall_secs:
                        self.stalls.append((run_start - samples[0][0], t - run_start))
                        print(f"PARITY-STALL {run_start - samples[0][0]:.1f} {t - run_start:.1f}", flush=True)
                        run_start = None
                else:
                    run_start = None

    def run(self):
        a = self.a
        sizes = [int(x) for x in str(a.sizes).split(",") if x.strip()]
        cfg_path = Path(a.config)
        live = json.loads(cfg_path.read_text(encoding="utf-8"))
        out = Path(a.out)
        tc_path, _tc, _exe = CR.write_test_config(cfg_path, out, a.port)
        self.server = CR.CardServer(tc_path, a.port, out)
        self.server.start()
        try:
            self.server.wait_ready(timeout_s=int(a.timeout))
            bodies = self.build_bodies([sizes[i % len(sizes)] for i in range(a.convs)])
            self.decode_phase(bodies)
            read_msgs, _count = PB.build(a.read_tokens, "parity-read", "Continue the conversation.", "Sure.",
                                         self.measure)
            read_body = PB.make_body(read_msgs)
            read_body["max_tokens"] = 32
            read_body["temperature"] = 0.0
            self.read_under_load(bodies, read_body)
            self.displace_phase(bodies)
            self.reload_phase(bodies)
            self.soak_phase(bodies, a.minutes)
        finally:
            self.server.stop()
        (out / "rows.txt").write_text(
            "".join(f"PARITY {r['arm']} {r['value']} {r['unit']}\n" for r in self.rows)
            + "".join(f"PARITY-STALL {s:.1f} {d:.1f}\n" for s, d in self.stalls), encoding="utf-8")
        baseline = NC.parity_parse(Path(a.baseline).read_text(encoding="utf-8"))[0] if a.baseline else None
        ok, detail = NC.parity_verdict(self.rows, self.stalls, baseline, a.tolerance)
        return CR.verdict(ok, f"parity on {cfg_path.name}: {detail}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="the run config on this host (the new engine's for the "
                                                    "run, production Qwen4's for the baseline)")
    ap.add_argument("--port", type=int, default=8097, help="the test copy's port (the win4 band)")
    ap.add_argument("--out", required=True, help="the run's folder (the test copy, rows.txt, the logs)")
    ap.add_argument("--minutes", type=int, default=NC.PARITY_MINUTES, help="the soak's minutes (default 10)")
    ap.add_argument("--sizes", default=NC.PARITY_SIZES, help="the conversations' context sizes")
    ap.add_argument("--convs", type=int, default=4, help="the conversations (default 4)")
    ap.add_argument("--read-tokens", type=int, default=NC.PARITY_READ_TOKENS,
                    help="the read that arrives under 3 decoding (default 65536)")
    ap.add_argument("--vendor", default="nvidia", choices=("nvidia", "amd"),
                    help="the box's card tool for the busy %% (nvidia-smi / rocm-smi)")
    ap.add_argument("--baseline", default=None, metavar="ROWS",
                    help="production Qwen4's recorded rows (its run's rows.txt); without it the run FAILs")
    ap.add_argument("--tolerance", type=float, default=NC.PARITY_TOLERANCE,
                    help="the match-or-beat tolerance (default 0.05)")
    ap.add_argument("--decode-secs", type=int, default=120, help="each decoder's window under the read")
    ap.add_argument("--stall-secs", type=int, default=NC.STALL_SECS,
                    help="a stretch this long with every card at 0 is a stall (default 10)")
    ap.add_argument("--timeout", type=float, default=1800.0, help="one request's timeout")
    a = ap.parse_args(argv)
    return Workload(a, [], []).run()


if __name__ == "__main__":
    sys.exit(main())