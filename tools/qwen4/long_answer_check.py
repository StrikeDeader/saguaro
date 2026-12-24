#!/usr/bin/env python3
"""tools/qwen4/long_answer_check.py - one long answer through the normal server, and the engine log read after it
(PLAN-metal-slot-watchdog's gate step): thinking on, max_tokens 6000 - an answer that decodes past the serve
watchdog's 60 s limit wherever the engine answers slowly (the 1.3.7-rc5 Mac: ~52 tok/s, so ~115 s of decoding for
the whole budget) - then the engine log is scanned for the watchdog's "no progress for" line, the line issue #29's
watchdog writes when it ends an engine mid-request.

The failure this gates, verbatim from the 1.3.7-rc5 Mac: a lone 99K-token thinking chat was killed 4 times while
decoding fine at 52 tok/s - "saguaro serve: no progress for 60 s during a request ... - stopping the engine" -
because the Metal slot decode never beat the watchdog (PLAN-metal-slot-watchdog: the fix beats once a finished
window where verify.cpp's CUDA tails beat).  Every answer longer than the limit died; the gate's other steps'
answers are all < 25 s and missed it.

    long_answer_check.py --config CONFIG.json [--port 8091] [--root CHECKOUT] [--max-tokens 6000] [--dry-run]

CONFIG.json is a config ./saguaro.sh --setup wrote for Qwen4, copied with only its port, log and saved-conversation
folder moved (served_smoke.py's rule), served by the install's own server.py on a spare port.  The engine's stderr
is appended to the config's log by the server (serve/server.py's spawn), so the log scanned is that file.  The
answer's own finish is part of the verdict too: an engine the watchdog ended fails the request (an error, not a
finished answer), which is a FAIL here even before the log line.  Exit 0 when the answer came back finished and the
log carries no "no progress for" line.

A host that answers a 6000-token answer in well under the watchdog's limit passes trivially (nothing to catch);
the step is for the hosts and engines that answer slowly - the Mac first.  The request's timeout is --timeout
(default 1800 s: 6000 tokens at a few tok/s on a loaded host); the server's load wait is --load-timeout.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # (gate_work beside this file)
import gate_work as GW  # noqa: E402  (tools/qwen4/gate_work.py: the work folder on disk, removed when the run ends)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from workdir import WorkFolder   # noqa: E402  (the gate's step work folder: removed on exit / signal, logs copied to --out)

# the plan's words: a prompt that makes the model think at length (the budget, not the prompt, caps the answer -
# max_tokens 6000 with thinking on is the > 90 s of decoding on the Mac the plan names)
LONG_PROMPT = ("Think step by step, and be exhaustive: explain the complete history of how mathematics developed, "
               "from ancient counting and measurement through Euclid, calculus, and the 19th century's rigor, to "
               "modern set theory and computation - reason through every era and its key ideas carefully before "
               "you answer.")

STALL_MARK = "no progress for"   # the watchdog's own words (generate.cpp's Fire line: "no progress for %d s ...")


def post(port: int, body: dict, timeout: float):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def cards_held() -> str:
    """Other processes' VRAM (nvidia-smi), '' when none or no nvidia-smi (served_smoke.py's: a smoke beside a live
    engine runs short of VRAM)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    return "; ".join(l.strip() for l in out.splitlines() if l.strip())


def load_failure(server_out: str) -> str:
    """The server's 'failed to load' verdict with the engine's reason lines, '' while it is still loading
    (served_smoke.py's)."""
    if "the model failed to load" not in server_out:
        return ""
    why = [l.strip() for l in server_out.splitlines()
           if "do not fit" in l or "too little free VRAM" in l or "failed to load" in l]
    return " | ".join(why[-3:])


def stall_lines(log: pathlib.Path, offset: int) -> list:
    """The watchdog's "no progress for" lines in the engine log from `offset` on (the bytes the answer ran over)."""
    try:
        with open(log, "r", encoding="utf-8", errors="replace") as f:
            f.seek(offset)
            return [l.strip() for l in f if STALL_MARK in l]
    except OSError:
        return []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[2])
    ap.add_argument("--config", type=pathlib.Path, required=True, help="a setup-written Qwen4 config")
    ap.add_argument("--python", default=sys.executable, help="the server's Python (the setup's venv)")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--work", type=pathlib.Path, default=None)
    ap.add_argument("--out", type=pathlib.Path, default=None,
                    help="the gate's own out dir: the run's logs are copied there and the tool's own temp "
                         "work dir (the session saves with it) removed on exit, on SIGINT/SIGTERM and on an "
                         "exception (PLAN-gate-tool-fixes-1311 item 1)")
    ap.add_argument("--keep-work", action="store_true",
                    help="keep the run's work folder for debugging (its path prints); default: the folder is "
                         "removed when the run ends, the saved conversations and logs with it")
    ap.add_argument("--max-tokens", type=int, default=6000, help="the answer's token budget (the plan: ~6000)")
    ap.add_argument("--timeout", type=float, default=1800.0, help="the answer's own timeout, seconds")
    ap.add_argument("--load-timeout", type=float, default=900.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    GW.set_keep(a.keep_work)
    root = a.root.resolve()
    work = a.work or GW.default_work(root, "qwen4-long-")
    GW.register(work)
    work.mkdir(parents=True, exist_ok=True)
    keeper = WorkFolder(work, own=a.work is None and not a.keep_work, out=a.out).install()   # (--keep-work: kept, logs still copied)
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    cfg.update(port=a.port, log=str(work / "server.log"))
    cfg.pop("api_key", None)   # (the test server is local, on its own port: no key to send, none to print)
    if "--session-dir" in cfg["args"][:-1]:
        cfg["args"][cfg["args"].index("--session-dir") + 1] = str(work / "sessions")
    cfg_path = work / "qwen4-long.json"
    server = [a.python, str(root / "serve" / "server.py"), "--config", str(cfg_path), "--port", str(a.port),
              "--host", "127.0.0.1"]
    print(f"work {work}\nconfig: {json.dumps(cfg)}\nserver: {' '.join(server)}")
    if a.dry_run:
        keeper.cleanup()
        return 0
    cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    if held := cards_held():
        print(f"NOTE other processes hold VRAM on the cards (the check wants them free): {held}", flush=True)
    log = open(work / "server.out", "w")
    p = subprocess.Popen(server, cwd=str(root), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    ok = False
    try:
        t0 = time.time()
        while True:
            if p.poll() is not None:
                print(f"FAIL load: the server exited ({p.returncode}); see {work / 'server.out'}")
                return 1
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except (urllib.error.URLError, OSError):
                pass
            if why := load_failure((work / "server.out").read_text(encoding="utf-8", errors="replace")):
                print(f"FAIL load: {why}; see {work / 'server.out'}")
                return 1
            if time.time() - t0 > a.load_timeout:
                print(f"FAIL load: not ready in {a.load_timeout:.0f} s; see {work / 'server.out'}")
                return 1
            time.sleep(2)
        print(f"PASS load: ready in {time.time() - t0:.0f} s")
        # the log's size before the request: the answer's own lines are what is scanned (a fresh work folder's
        # log holds only this run, but the offset keeps an engine restarted mid-run's older lines out)
        log_path = pathlib.Path(cfg["log"])
        offset = log_path.stat().st_size if log_path.exists() else 0
        t0 = time.time()
        body = {"model": "qwen4", "messages": [{"role": "user", "content": LONG_PROMPT}],
                "temperature": 0, "max_tokens": a.max_tokens,
                "chat_template_kwargs": {"enable_thinking": True}}
        try:
            with post(a.port, body, timeout=a.timeout) as r:
                resp = json.loads(r.read())
            c = resp["choices"][0]
            m = c["message"]
            text = m.get("content") or ""
            reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
            finish = c.get("finish_reason")
            toks = (resp.get("usage") or {}).get("completion_tokens")
        except Exception as e:   # noqa: BLE001 - an engine the watchdog ended fails the request: that is a verdict
            print(f"FAIL answer: the request did not finish ({type(e).__name__}: {e}); "
                  f"{time.time() - t0:.0f} s; engine log: {cfg['log']}")
            stalls = stall_lines(log_path, offset)
            for l in stalls[-3:]:
                print(f"  engine log: {l}")
            return 1
        elapsed = time.time() - t0
        stalls = stall_lines(log_path, offset)
        answered = finish in ("stop", "length")
        ok = answered and not stalls
        fig = f"{toks} tokens, " if isinstance(toks, int) else ""
        print(f"{'PASS' if answered else 'FAIL'} answer: finish={finish} {fig}{elapsed:.0f} s "
              f"(thinking {len(reasoning)} chars, answer {len(text)} chars)")
        if stalls:
            print(f"FAIL stall: the engine log carries {len(stalls)} watchdog line(s) - the engine ended a request "
                  f"mid-answer (issue #29); see {cfg['log']}")
            for l in stalls[-3:]:
                print(f"  engine log: {l}")
        print(f"{'PASS' if ok else 'FAIL'} long-answer: "
              f"{'the answer came back and the engine log is clean' if ok else 'see the lines above'} "
              f"({elapsed:.0f} s; logs in {keeper.where()})")
    finally:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=60)
        except Exception:   # noqa: BLE001
            os.killpg(p.pid, signal.SIGKILL)
        log.close()
        keeper.cleanup()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(GW.run_main(main))   # (the run's work folder removed on every exit path; --keep-work keeps it)