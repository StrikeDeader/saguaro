#!/usr/bin/env python3
"""tools/card_tests/stall_gate_run.py - PLAN-no-hard-stalls step 3: the card run behind the stall gate.

This is the GPU half - it needs the cards and a loaded model, so the MANAGER runs it (nothing here runs off-card;
the analysis it ends with is tools/card_tests/stall_gate.py, unit-tested by test_stall_gate.py).  It drives the
agent-like workload the gate is about and then reads the engine's stall detector off the run's log:

  * 8-16 batch slots (SLOTS, else the config's --batch, else 16): each slot holds one agent conversation;
  * every agent runs a few turns with 3-120 s pauses between them (PAUSE_MIN / PAUSE_MAX): the pauses are what make
    slots go idle beside decoding ones, so the elastic-idle park, the turn save and the admission paths all fire
    while other agents decode - the shapes that hard-stalled the batch on mangonel 12-07;
  * one ~90K-token prompt read (BIG_TOKENS): a long conversation rejoining a busy batch (the CASE 12-07 shape, the
    plan's 197K case scaled to the rig's context);
  * one engine restart mid-run (RESTART_AT, a fraction of the turns): every agent comes back in a burst and each
    re-admission blocks the batch in turn - the reload/restart stall the plan names.  An agent whose turn is in
    flight (or due) when the engine stops - connection errors, and the new server's 503 "the model is loading"
    wall for the whole load - retries the same turn until the engine is back, so the burst happens;

The engine's stall detector (SAGUARO_STALL_WARN_MS, set below the gate so the 1.5-2 s gaps a PASS tolerates are seen
too) names every all-slot gap as it happens; this run reads those lines off the engine log and hands them to
stall_gate, which FAILS the run if any gap is over GATE_MS (2 s) and always prints them.  The run's verdict also
weighs the workload's own health (stall_gate.run_verdict): a run that did not run clean - a failed turn, no
completed turn, a failed restart - FAILs whatever the detector said, because a degenerate run proves nothing.

    SAGUARO_TEST_EXE=scratch/build-no-hard-stalls/qfn/saguaro-qfn \\
      python tools/card_tests/stall_gate_run.py saguaro-<model>.json --out scratch/stall-gate-card

What it needs: the model set up (name its saguaro-<model>.json, or the newest one in the repo root is used), the
cards free (the harness's claim), and the port free.  Everything it writes lands under --out; the install's config,
log and sessions are only read.  The workload is deliberately simple and its timings configurable - the manager
tunes it on the card (a conversation that answers in one token gives the pauses nothing to overlap); the verdict is
the detector's, weighed with the workload's own health, not this script's.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun as CR  # noqa: E402
import stall_gate as SG  # noqa: E402
sys.path.insert(0, str(ROOT / "tools"))
import config_names  # noqa: E402  (the configs' name family: the sidecars beside one are not configs)

# The filler a long prompt is built from: repeated, then sized to the target with the server's own /tokenize.
_FILLER = ("The quick brown fox jumps over the lazy dog while the server keeps decoding every slot beside it. "
           "Agent conversations pause between turns and the batch must not hard-stall when one of them returns. ")


def build_prompt(port: int, target_tokens: int) -> list:
    """A chat message list whose prompt is about `target_tokens` tokens, sized with the server's own /tokenize.

    Returns the messages (one user turn of filler).  The size is measured, not guessed (park_build.py's lesson: a
    five-characters-a-token guess overshot the context and the server answered 400 before the engine read anything).
    """
    msgs = [{"role": "user", "content": ""}]
    # start from a generous filler and trim: each _FILLER is ~30 tokens, so grow to target*35 chars first
    need_chars = target_tokens * 4
    msgs[0]["content"] = (_FILLER * (need_chars // len(_FILLER) + 1))[:need_chars]
    n, _ = CR.tokenize_count(port, msgs)
    # scale once by the measured ratio, then accept within ~10% (a second sizing pass)
    if n > 0 and abs(n - target_tokens) > target_tokens * 0.10:
        scale = target_tokens / n
        msgs[0]["content"] = (_FILLER * (int(need_chars * scale) // len(_FILLER) + 1))[: int(need_chars * scale)]
        n2, _ = CR.tokenize_count(port, msgs)
        if n2 > 0:
            n = n2
    return msgs


def ask_turn(port: int, slot_msgs: list, max_tokens: int, timeout: int) -> list:
    """One agent turn: ask, return the new messages (the prompt + the answer)."""
    body = {"messages": slot_msgs, "max_tokens": max_tokens, "stream": False}
    reply = CR.ask(port, body, timeout=timeout)
    text = CR.answer_of(reply)[0]
    return slot_msgs + [{"role": "assistant", "content": text}]


# the restart window: an agent whose turn fails while the engine is down for the mid-run restart retries the same
# turn every _RESTART_RETRY_S seconds for up to _RESTART_RETRIES tries - long enough to cover the restart's stop
# plus a model load (CardServer.wait_ready waits up to 1200 s).  The window includes the server's OWN transient
# answers: the new server binds the port before the engine starts and answers every route 503 "the model is
# loading" (Retry-After: 5) for the whole load (serve/server.py's loading handler, issue #20), so a 5xx retries
# like a no-answer failure (REVIEW-RESULT finding 1: without this the wall kills every agent still running).
_RESTART_RETRIES = 240          # 240 * 5 s = 20 min
_RESTART_RETRY_S = 5.0


def ask_turn_across_restart(port: int, slot_msgs: list, max_tokens: int, timeout: int,
                            stop: threading.Event) -> list:
    """One agent turn, retried while the engine is down for the mid-run restart.

    A turn that fails WITHOUT an HTTP answer (the engine stopped: connection refused / reset, a truncated body)
    retries the same turn until the engine answers again or the budget runs out - that is the re-admission burst
    the plan's item 3 is about (every agent comes back and each re-admission blocks the batch in turn).  Without
    it the restart ends every agent thread and no agent ever returns (REVIEW-RESULT finding 6).  The server's
    OWN transient answers retry the same way: during the restart the new server binds the port before the engine
    starts and answers every route 503 "the model is loading" (Retry-After: 5) for the whole model load
    (serve/server.py's loading handler, issue #20) - a 5xx says ASK AGAIN, so it retries like the no-answer
    failures (REVIEW-RESULT finding 1: without this the wall kills every agent still running at the
    restart and the burst never happens).  A turn the server answered with a 4xx (a 400: the prompt does not
    fit) IS a real workload failure: said once, not retried - the run's verdict fails on it
    (stall_gate.run_verdict).  A timeout is not retried either: the engine is up and silent, which is the stall
    this gate is about, not the restart."""
    for attempt in range(_RESTART_RETRIES + 1):
        try:
            return ask_turn(port, slot_msgs, max_tokens, timeout)
        except CR.AnswerError as e:
            if e.status < 500:
                raise                                   # a 4xx: the request's own fault - a real failure
            if stop.is_set() or attempt == _RESTART_RETRIES:
                raise                                   # the engine is not coming back / the budget ran out
            time.sleep(_RESTART_RETRY_S)                # the server's transient answer: ask again
        except TimeoutError:
            raise                                   # the engine is up and silent: a stall, not the restart
        except RuntimeError:
            raise                                   # (no HTTP answer raises one any more: a stray one stays a
            #                                      #  real failure, not a silent retry)
        except Exception:
            if stop.is_set() or attempt == _RESTART_RETRIES:
                raise
            time.sleep(_RESTART_RETRY_S)


def agent(slot: int, port: int, turns: int, pause_min: float, pause_max: float, big: list | None,
          timeout: int, stop: threading.Event, errors: list, done: list) -> None:
    """One agent's run: `turns` turns with a random 3-120 s pause between them.  `big` (when set for this slot) is
    the ~90K conversation it reads on its first turn - the long conversation rejoining a busy batch.  `done` takes
    one entry per COMPLETED turn (the verdict needs to know the workload actually ran)."""
    try:
        msgs = list(big) if big is not None else [{"role": "user", "content": f"agent {slot}: say hello briefly."}]
        for t in range(turns):
            if stop.is_set():
                return
            msgs = ask_turn_across_restart(port, msgs, 64, timeout, stop)
            done.append(1)
            if t + 1 < turns:
                pause = random.uniform(pause_min, pause_max)
                # sleep in slices so a stop is honoured quickly
                deadline = time.monotonic() + pause
                while time.monotonic() < deadline and not stop.is_set():
                    time.sleep(min(0.5, deadline - time.monotonic()))
    except Exception as e:  # a turn that fails is recorded here and FAILs the run's verdict
        # (stall_gate.run_verdict: a run that did not run clean proves nothing); this thread ends cleanly
        errors.append(f"agent {slot}: {e}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="stall_gate_run.py", description=__doc__.splitlines()[0])
    ap.add_argument("config", nargs="?", default=None,
                    help="the run config JSON (the shape every other card tool takes; default: the newest "
                         "saguaro-<model>.json in the repo root)")
    ap.add_argument("--out", default="scratch/stall-gate-card", help="where this run writes (logs, sessions)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8094")))
    ap.add_argument("--slots", type=int, default=int(os.environ.get("SLOTS", "0")),
                    help="batch slots (0: the config's --batch, else 16)")
    ap.add_argument("--turns", type=int, default=int(os.environ.get("TURNS", "3")), help="turns per agent")
    ap.add_argument("--gate-ms", type=float, default=SG.GATE_MS_DEFAULT)
    ap.add_argument("--warn-ms", type=int, default=int(os.environ.get("STALL_WARN_MS", "1000")),
                    help="the engine detector's bar (set below the gate so the tolerated gaps are seen; "
                         "clamped to the gate's when above it)")
    ap.add_argument("--big-tokens", type=int, default=int(os.environ.get("BIG_TOKENS", "90000")))
    ap.add_argument("--restart-at", type=float, default=float(os.environ.get("RESTART_AT", "0.5")),
                    help="restart the engine once this fraction of the way through the turns (0: never)")
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args(argv)

    # the detector's bar must sit at or below the gate's, or a gap over the gate is one the detector never said and
    # the analysis cannot see (REVIEW-RESULT finding 3 - a run with STALL_WARN_MS over the gate would PASS by
    # blindness): clamp it; the engine parses SAGUARO_STALL_WARN_MS as whole ms
    warn_ms = int(min(a.warn_ms, a.gate_ms))
    if warn_ms != a.warn_ms:
        print(f"stall gate: --warn-ms {a.warn_ms} is above the {a.gate_ms:.0f} ms gate: clamped to {warn_ms} ms "
              "(a gap the gate fails must be one the detector said)")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.config:
        cfg_src = Path(a.config)
        if not cfg_src.is_file():
            print(f"stall gate: no such config: {cfg_src}", file=sys.stderr)
            return 2
    else:
        # no config named: the newest saguaro-<model>.json in the repo root (naming one avoids a stale/newest
        # mix-up running the wrong model silently - REVIEW-RESULT finding 6), by the install's own config list
        # (tools/config_names.py): a sidecar beside a config - the server's conversation labels - is never taken
        # for one (12-09's --update bug: it is not a config, it carries no engine)
        cfgs = config_names.list_configs(ROOT)
        cfg_src = max(cfgs, key=lambda p: p.stat().st_mtime) if cfgs else None
        if cfg_src is None:
            print("no saguaro-<model>.json in the repo root: set the model up first", file=sys.stderr)
            return 2
    cfg = json.loads(cfg_src.read_text(encoding="utf-8"))

    slots = a.slots
    if slots <= 0:   # the config's --batch, else 16
        args = cfg.get("args") or []
        slots = 16
        if "--batch" in args:
            try:
                slots = int(args[args.index("--batch") + 1])
            except (ValueError, IndexError):
                pass
    # the test copy: its own log/session/port/exe, the detector's bar set below the gate, --batch = slots.
    # SAGUARO_TEST_EXE names the candidate engine (the shape p40_repeatability.py / dflash_vs_mtp.py use): without
    # it the run would silently measure the INSTALLED engine, and the gate could never pass or fail this branch.
    exe = CR.test_exe(cfg)
    try:
        test = CR.test_config(cfg, out, a.port, exe=exe)
    except ValueError as e:
        # PLAN gate-read-stall item 5: the test copy writes NOTHING into the standard install - a state
        # path left under the install's var/ (or a folder the live config names its state in) refuses the
        # start here, before the server is started (cardrun.install_state_refusal)
        print(f"stall gate: {e}", file=sys.stderr)
        return 2
    targs = test.setdefault("args", [])
    if "--batch" in targs:
        i = targs.index("--batch") + 1
        if i < len(targs):                # cardrun's --session-dir lesson: a bare --batch at the end gets its
            targs[i] = str(slots)         # value here; it must not IndexError
        else:
            targs.append(str(slots))
    else:
        targs += ["--batch", str(slots)]
    env = test.setdefault("env", {})
    env["SAGUARO_STALL_WARN_MS"] = str(warn_ms)
    cfg_path = out / "config.json"
    cfg_path.write_text(json.dumps(test, indent=2), encoding="utf-8")

    srv = CR.CardServer(cfg_path, a.port, out)
    errors: list[str] = []
    done: list = []                      # one entry per completed turn: the verdict needs the workload to have run
    stop = threading.Event()
    # the config and the exe it started are printed (cardrun's lesson: a PASS must never read as the install's
    # engine passing, nor as a model nobody named)
    print(f"stall gate: config {cfg_src}; starting the test copy on :{a.port} "
          f"(exe {test.get('exe') or '(the config carries none)'}, {slots} slots, detector bar {warn_ms} ms, "
          f"gate {a.gate_ms:.0f} ms); engine log {srv.engine_log}")
    try:
        srv.start()
        srv.wait_ready()
        # the ~90K conversation one agent reads on its first turn (sized on the live server)
        big = None
        if a.big_tokens > 0:
            why = ""
            try:
                big = build_prompt(a.port, a.big_tokens)
                n, max_len = CR.tokenize_count(a.port, big)
                print(f"stall gate: the long conversation is {n} tokens (asked {a.big_tokens})")
                why = CR.context_guard(max_len, n, 64) if max_len else ""
            except Exception as e:
                errors.append(f"big prompt: {e}")
            if why:
                # refuse BEFORE the agents run (cardrun's rule): the big turn would answer a 400 mid-run and
                # fail the verdict on a workload error - and the long read is the plan's CASE 12-07 shape, so
                # the model's context must fit it or --big-tokens must come down to what it fits
                print(f"stall gate: {why} - lower --big-tokens to what the model's context fits", file=sys.stderr)
                return 2
        # the agents: one thread each, the first also carrying the big conversation
        n_agents = min(slots, 16)
        ths = []
        for s in range(n_agents):
            t = threading.Thread(target=agent,
                                 args=(s, a.port, a.turns, 3.0, 120.0, big if s == 0 else None,
                                       a.timeout, stop, errors, done),
                                 daemon=True)
            ths.append(t)
        for t in ths:
            t.start()
        # the restart mid-run: once the turns are this fraction along, bring the engine back (every agent re-admits)
        if 0.0 < a.restart_at < 1.0:
            time.sleep(a.restart_at * a.turns * 30.0)   # a rough mid-run point (the pauses dominate the timing)
            if not stop.is_set():
                print("stall gate: restarting the engine mid-run (the agents come back in a burst)")
                try:
                    srv.restart()
                except Exception as e:
                    errors.append(f"restart: {e}")
                    stop.set()          # the engine is not coming back: let the agents out of their retries
        for t in ths:
            t.join(timeout=a.timeout)
            stop.set()
    finally:
        srv.stop()

    # the verdict: the detector's lines off this run's engine log, weighed with the workload's own health - a run
    # that did not run clean (failed turns, no completed turn, a failed restart) FAILs whatever the detector said,
    # because a degenerate run proves nothing (REVIEW-RESULT finding 2)
    log = srv.read_engine_log()
    stalls = SG.parse_stall_lines(log)
    print(SG.report(stalls, a.gate_ms))
    if errors:
        print("stall gate: run errors:")
        for e in errors[:20]:
            print(f"stall gate:   {e}")
    ok, why = SG.run_verdict(errors, len(done), stalls, a.gate_ms)
    if not ok:
        print(f"stall gate: FAIL - {why}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())