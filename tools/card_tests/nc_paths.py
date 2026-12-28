#!/usr/bin/env python3
"""tools/card_tests/nc_paths.py - NemoChonk speed paths on other cards (PLAN-nc-paths-prep-142 step 3).

One load per card per arm: the plain way (every switch off), each path alone, and all together.
Each arm is one server load on its own port (a test copy of the config, via cardrun); the server is
stopped after every arm and once more when the run ends.  Per arm, against the plain way:

  * a decode step of 1 row and of 4 rows (4 chats at once), timed by the gaps between streamed
    tokens (the first token carries the read, so it is left out);
  * a 4,000-token read, timed as one max_tokens=1 ask over a /tokenize-measured prompt
    (park_build.build, the same builder park.sh uses);
  * KL and top-1 against the plain path on one short greedy answer with logprobs (the KL rows and
    compare() are ds4_w4a8_kl's, so the bucketing rule is the one docs/DIVERGENCE.md reads).

Arms (the env the load inherits; every other switch is 0):
  plain      - all eight off
  STEP       - NEMOCHONK_STEP=1 (eager prepared step; the recorded form is the `all` arm's)
  PICKS      - NEMOCHONK_PICKS=1
  MOE_READ   - NEMOCHONK_MOE_READ=1
  GDP_SCAN   - NEMOCHONK_GDP_SCAN=1
  READ_TC    - NEMOCHONK_READ_TC=1
  MMVQ       - NEMOCHONK_MMVQ=1
  FUSE_QUANT - NEMOCHONK_FUSE_QUANT=1
  FUSE_NORM  - NEMOCHONK_FUSE_NORM=1
  all        - STEP=2 (recorded), the other seven =1

GDP_FUSED / GDP_ROLLBACK are not arms: they shape verify windows only, and rc2_window's switches
row measures them; this tool measures steps and reads.  A switch the card cannot run is forced off
by dev::settle with a log line (step 2) - the table then shows the plain numbers for that arm and
the engine log says why; that is a result, not a failure.

Budget: --deadline-minutes (15 by default) is checked before each arm after the first; the run
stops and prints the table with what it has rather than running past it.  Results also go to
<out>/results.json.

Run: /opt/llm/saguaro/.venv/bin/python tools/card_tests/nc_paths.py CONFIG [--port N] [--out DIR]
The pure arithmetic (arm env, step/read math, top-1, table) is unit-tested by
tools/card_tests/test_nc_paths.py - no card, no GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun  # noqa: E402
import ds4_w4a8_kl as KL  # noqa: E402
import park_build  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

SWITCHES = ("NEMOCHONK_STEP", "NEMOCHONK_PICKS", "NEMOCHONK_MOE_READ", "NEMOCHONK_GDP_SCAN",
            "NEMOCHONK_READ_TC", "NEMOCHONK_MMVQ", "NEMOCHONK_FUSE_QUANT", "NEMOCHONK_FUSE_NORM")

SINGLES = {
    "STEP": {"NEMOCHONK_STEP": "1"},
    "PICKS": {"NEMOCHONK_PICKS": "1"},
    "MOE_READ": {"NEMOCHONK_MOE_READ": "1"},
    "GDP_SCAN": {"NEMOCHONK_GDP_SCAN": "1"},
    "READ_TC": {"NEMOCHONK_READ_TC": "1"},
    "MMVQ": {"NEMOCHONK_MMVQ": "1"},
    "FUSE_QUANT": {"NEMOCHONK_FUSE_QUANT": "1"},
    "FUSE_NORM": {"NEMOCHONK_FUSE_NORM": "1"},
}
ALL_ON = {"NEMOCHONK_STEP": "2", "NEMOCHONK_PICKS": "1", "NEMOCHONK_MOE_READ": "1",
          "NEMOCHONK_GDP_SCAN": "1", "NEMOCHONK_READ_TC": "1", "NEMOCHONK_MMVQ": "1",
          "NEMOCHONK_FUSE_QUANT": "1", "NEMOCHONK_FUSE_NORM": "1"}
ARM_ORDER = ["plain"] + list(SINGLES) + ["all"]

STEP_PROMPT = "Count slowly from one to twenty."
KL_PROMPT = "The capital of France is"


def plain_env() -> dict:
    return {k: "0" for k in SWITCHES}


def arm_env(name: str) -> dict:
    """The env a load inherits for `name`; every switch not named in the arm is 0."""
    if name == "plain":
        return plain_env()
    if name == "all":
        return dict(ALL_ON)
    if name in SINGLES:
        env = plain_env()
        env.update(SINGLES[name])
        return env
    raise ValueError(f"unknown arm {name!r} (known: {', '.join(ARM_ORDER)})")


@contextmanager
def apply_env(env: dict):
    """Set the eight switch variables, restoring whatever was there before (the caller unsets the
    rest of the process env).  Only SWITCHES are touched."""
    saved = {k: os.environ.get(k) for k in SWITCHES}
    for k, v in env.items():
        os.environ[k] = v
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def step_ms(times: list[float]) -> float | None:
    """Mean gap between successive streamed-token times, in ms; None with fewer than two tokens.
    The first token is excluded by construction: every gap is a decode step."""
    if len(times) < 2:
        return None
    return 1000.0 * sum(b - a for a, b in zip(times, times[1:])) / (len(times) - 1)


def median(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def read_tok_s(tokens: int, seconds: float) -> float | None:
    return (tokens / seconds) if tokens > 0 and seconds > 0 else None


def top1_agreement(a_rows: list[dict], b_rows: list[dict]) -> float | None:
    """Fraction of positions (over the shorter answer) where both rows' top_logprobs[0] name the
    same token, by key (bytes, as KL.key decides).  None when a position has no top entry."""
    n = min(len(a_rows), len(b_rows))
    if not n:
        return None
    same = 0
    seen = 0
    for i in range(n):
        at = (a_rows[i].get("top") or [None])[0]
        bt = (b_rows[i].get("top") or [None])[0]
        if not at or not bt:
            continue
        seen += 1
        same += at[0] == bt[0]
    return (100.0 * same / seen) if seen else None


def summarize(arm: str, kl_cmp: dict, top1_pct: float | None, step1: float | None, step4: float | None,
              read_ms: float | None, read_tok: int, read_seconds: float) -> dict:
    """One arm's row, ready for format_table / results.json.  `kl_cmp` is KL.compare(arm, plain)
    (for plain itself: KL.compare(plain, plain))."""
    mean_kl = kl_cmp.get("mean_kl")
    return {
        "arm": arm,
        "step1_ms": step1,
        "step4_ms": step4,
        "read_ms": read_ms,
        "read_tokens": read_tok,
        "read_tok_s": read_tok_s(read_tok, read_seconds) if read_ms is not None else None,
        "mean_kl": mean_kl,
        "max_kl": kl_cmp.get("max_kl"),
        "top1_pct": top1_pct,
        "sampled_top1_pct": (100.0 * kl_cmp["same_top1"] / kl_cmp["compared"])
                            if kl_cmp.get("compared") else None,
        "compared": kl_cmp.get("compared", 0),
    }


def fmt(v, places: int = 2) -> str:
    return "—" if v is None else f"{v:.{places}f}"


def format_table(rows: list[dict]) -> str:
    """The one table the run prints: every arm against plain, times in ms, KL in nats."""
    head = ("| arm | step 1 row (ms) | step 4 rows (ms) | read 4,000 (ms) | read (tok/s) "
            "| mean KL | max KL | top-1 % | sampled top-1 % |")
    sep = "|---|---|---|---|---|---|---|---|---|---|"
    lines = [head, sep]
    for r in rows:
        lines.append(
            f"| {r['arm']} | {fmt(r['step1_ms'])} | {fmt(r['step4_ms'])} | {fmt(r['read_ms'])} | "
            f"{fmt(r['read_tok_s'], 1)} | {fmt(r['mean_kl'], 5)} | {fmt(r['max_kl'], 5)} | "
            f"{fmt(r['top1_pct'], 1)} | {fmt(r['sampled_top1_pct'], 1)} |")
    return "\n".join(lines)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stream_times(port: int, body: dict, timeout: int = 1800) -> list[float]:
    """Monotonic times of each streamed token delta for one request (the first token carries the
    read, so callers time the gaps after it, not the first time)."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(dict(body, stream=True)).encode(),
                                 headers={"Content-Type": "application/json"})
    times = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            ln = raw.decode("utf-8", "replace").strip()
            if not ln.startswith("data:") or ln == "data: [DONE]":
                continue
            try:
                d = json.loads(ln[5:])
            except json.JSONDecodeError:
                continue
            ch = (d.get("choices") or [{}])[0].get("delta") or {}
            if ch.get("content") or ch.get("reasoning_content"):
                times.append(time.monotonic())
    return times


def step_body(step_tokens: int) -> dict:
    return {"model": "m", "messages": [{"role": "user", "content": STEP_PROMPT}],
            "max_tokens": step_tokens, "temperature": 0}


def kl_body(top_k: int) -> dict:
    return {"model": "m", "messages": [{"role": "user", "content": KL_PROMPT}],
            "max_tokens": 16, "temperature": 0, "logprobs": True, "top_logprobs": top_k}


def measure_arm(port: int, step_tokens: int, top_k: int, read_msgs: list | None,
                read_count: int) -> dict:
    """One load's measurements: KL rows (the caller compares), step 1 and 4 rows, the read."""
    try:  # warmup: the first step after a load is not the steady one
        cardrun.ask(port, dict(step_body(4)), timeout=600)
    except Exception:
        pass
    reply = cardrun.ask(port, kl_body(top_k), timeout=600)
    kl_rows = KL.rows(reply)
    t1 = stream_times(port, step_body(step_tokens))
    s1 = step_ms(t1)
    with ThreadPoolExecutor(max_workers=4) as ex:
        s4_vals = [step_ms(t) for t in ex.map(lambda _: stream_times(port, step_body(step_tokens)), range(4))]
    s4 = median([v for v in s4_vals if v is not None])
    read_ms = None
    read_seconds = 0.0
    if read_msgs:
        t0 = time.monotonic()
        try:
            cardrun.ask(port, {"model": "m", "messages": read_msgs, "max_tokens": 1,
                               "temperature": 0}, timeout=1800)
            read_seconds = time.monotonic() - t0
            read_ms = 1000.0 * read_seconds
        except Exception:
            read_ms = None
    return {"kl_rows": kl_rows, "step1_ms": s1, "step4_ms": s4,
            "read_ms": read_ms, "read_tokens": read_count, "read_seconds": read_seconds}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="the run config to copy (cardrun.test_config)")
    ap.add_argument("--port", type=int, default=0, help="own port (0: a free one)")
    ap.add_argument("--out", default=str(ROOT / "scratch" / "nc_paths"),
                    help="output folder (test config, logs, results.json)")
    ap.add_argument("--read-tokens", type=int, default=4000)
    ap.add_argument("--step-tokens", type=int, default=32)
    ap.add_argument("--kl-top", type=int, default=20)
    ap.add_argument("--deadline-minutes", type=float, default=15.0)
    ap.add_argument("--arms", default=",".join(ARM_ORDER),
                    help="comma list of arms to measure (plain is always measured first as reference)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    port = args.port or free_port()
    requested = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in requested:
        arm_env(a)  # validate names before any load
    arms = ["plain"] + [a for a in ARM_ORDER if a in requested and a != "plain"]

    cfg_path, _tc, exe = cardrun.write_test_config(Path(args.config), out, port)
    print(f"nc_paths: config {args.config} -> {cfg_path} (exe {exe}), port {port}, out {out}")
    server = cardrun.CardServer(cfg_path, port, out)
    results: list[dict] = []
    plain_rows: list[dict] | None = None
    read_msgs, read_count = None, 0
    t_start = time.monotonic()
    try:
        for arm in arms:
            if arm != "plain" and (time.monotonic() - t_start) > args.deadline_minutes * 60:
                print(f"nc_paths: deadline {args.deadline_minutes:g} min reached before {arm}; "
                      f"printing the table with the arms measured", file=sys.stderr)
                break
            print(f"nc_paths: arm {arm}: {arm_env(arm)}", flush=True)
            with apply_env(arm_env(arm)):
                server.start()
                try:
                    server.wait_ready()
                    if arm == "plain" and read_count == 0:
                        try:
                            read_msgs, read_count = park_build.build(
                                args.read_tokens, "nc-paths", "Repeat the reference back, briefly.",
                                "", park_build.measure_with_server(port))
                        except Exception as e:
                            print(f"nc_paths: 4,000-token prompt build failed ({e}); reads skipped",
                                  file=sys.stderr)
                            read_msgs = None
                    m = measure_arm(port, args.step_tokens, args.kl_top, read_msgs, read_count)
                finally:
                    server.stop()
            if arm == "plain":
                plain_rows = m["kl_rows"]
            if plain_rows is None:
                print(f"nc_paths: arm {arm} has no plain reference rows; KL/top-1 left blank",
                      file=sys.stderr)
                kl_cmp = {"mean_kl": None, "max_kl": None, "same_top1": 0, "compared": 0}
                top1 = None
            else:
                kl_cmp = KL.compare(m["kl_rows"], plain_rows)
                top1 = top1_agreement(m["kl_rows"], plain_rows)
            results.append(summarize(arm, kl_cmp, top1, m["step1_ms"], m["step4_ms"],
                                     m["read_ms"], m["read_tokens"], m["read_seconds"]))
    finally:
        server.stop()
    print(format_table(results))
    (out / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"nc_paths: results.json {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
