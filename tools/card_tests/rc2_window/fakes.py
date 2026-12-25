#!/usr/bin/env python3
"""tools/card_tests/rc2_window/fakes.py - the card-less stand-ins the window runner's own test walks with:
a fake model server (the HTTP shapes cardrun speaks: /health, /v1/models, /tokenize,
/v1/chat/completions streamed and not, the host loop's done line in the engine log) and a fake ctest.

    python3 tools/card_tests/rc2_window/fakes.py fake_server --port 8123 [--engine-log PATH]
        [--answer TEXT] [--answer-from-env VAR] [--completion-tokens N] [--tok-delay SEC]
        [--tok-delay-from-env VAR] [--ready-delay SEC] [--fail-load] [--hang] [--lifetime SEC]
        [--done-offered N] [--done-accepted N] [--done-steps N] [--verify-ms X] [--draft-ms X]
        [--done-delay SEC] [--config PATH] [--layout-line TEXT]
    python3 tools/card_tests/rc2_window/fakes.py fake_ctest [--rc 0] [--names A B ...] [--fail A ...]

The knobs are the test's: --answer-from-env makes the answer follow an environment variable (two switch
arms that answer differently), --tok-delay-from-env makes the simulated decode speed follow one (an arm
that is slower), --hang never answers (the runner's step time limit), --fail-load is the failed-load page
(health.sh's rule), --lifetime ends the process on its own (a test that kills its runner leaves nothing
behind).  The done line is draft_measure.DONE_RE's shape, written to --engine-log per request, so the
Glimmer step's acceptance reading is exercised on the same regex the card run reads.

The layout line (PLAN-speed-matrix-141's step 3) is written once at load: --layout-line TEXT emits TEXT
(an empty string emits nothing - the NOT-RUN arm's engine that stays silent or lies), and with no
--layout-line the line is synthesised from --config's own layout and devices (the fake engine's stand-in
for the real one's: one stage over the engine's cards, the config's layout name).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _done_line(tokens: int, steps: int, offered: int, accepted: int, verify_ms: float, draft_ms: float,
               slot: int = 0) -> str:
    if offered and accepted is not None:
        per = round(accepted / steps, 2) if steps else 0.0
        pos = " ".join(f"{i + 1}:{min(accepted, steps)}/{steps}" for i in range(min(offered, 3))) or "none"
        if accepted == 0:
            pos = "none"
    else:
        per = 0.0
        pos = "none"
    ms = round(steps * (verify_ms + draft_ms), 2)
    return (f"[host] slot {slot} done (stop): {tokens} tokens in {ms} ms, {steps} steps; "
            f"drafts {accepted} of {offered or tokens} accepted ({per} per step); "
            f"accepted by position {pos}; "
            f"{steps} solo steps: verify {verify_ms} ms/step, draft {draft_ms} ms/step")


def _synth_layout_line(cfg_path: str) -> str:
    """A layout line that says what the config asked (PLAN-speed-matrix-141's step 3; the fake engine's
    stand-in for the real one's): the config's layout name and one stage over the engine's cards 0..n-1
    (its "devices", else its --devices, else four)."""
    cfg = {}
    try:
        with open(cfg_path, encoding="utf-8") as fh:
            cfg = json.load(fh)
    except (OSError, ValueError):
        cfg = {}
    devs = cfg.get("devices")
    if devs is None:
        args = [str(x) for x in (cfg.get("args") or [])]
        for i, arg in enumerate(args):
            if arg == "--devices" and i + 1 < len(args):
                devs = [int(x) for x in str(args[i + 1]).split(",") if x.strip()]
                break
            if arg.startswith("--devices="):
                devs = [int(x) for x in arg.split("=", 1)[1].split(",") if x.strip()]
                break
    if not devs:
        devs = [0, 1, 2, 3]
    cards = ",".join(str(i) for i in range(len(devs)))
    lay = str(cfg.get("layout") or "auto")
    return (f"layout: name={lay} (fake) stages=0:[{cards}]b0-32tp{len(devs)} "
            f"head={len(devs) - 1} mtp=on ep=on pair-split=on drafter=none")


class Handler(BaseHTTPRequestHandler):
    server_version = "RC2Fake/1.0"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, obj) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        f = self.server.fakes
        if self.path == "/health":
            if f.hang_out_contains and f.hang_out_contains in f.slow_out:
                self._send(503, {"status": "loading"})
            elif f.ready_until and time.monotonic() < f.ready_until:
                self._send(503, {"status": "loading"})
            elif f.fail_load:
                self._send(500, {"status": "failed", "error": "the fake load failed"})
            else:
                self._send(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self._send(200, {"data": [{"id": "fake-model", "object": "model"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        f = self.server.fakes
        length = int(self.headers.get("Content-Length") or 0)
        try:
            req = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            req = {}
        if self.path == "/tokenize":
            text = json.dumps(req.get("messages") or "")
            self._send(200, {"count": max(len(text) // 4, 1), "max_model_len": 32768})
            return
        if self.path != "/v1/chat/completions":
            self._send(404, {"error": "not found"})
            return
        if f.hang:
            time.sleep(3600)
            return
        # a set-but-empty env var IS an answer (an arm that answers nothing - the identical check's safe
        # direction); only an UNSET one falls back to --answer
        env_answer = os.environ.get(f.answer_from_env) if f.answer_from_env else None
        answer = env_answer if env_answer is not None else f.answer
        tokens = f.completion_tokens
        delay = f.tok_delay
        if f.tok_delay_from_env:
            try:
                delay = float(os.environ.get(f.tok_delay_from_env, 0) or 0)
            except ValueError:
                delay = 0.0
        if f.slow_out_contains and f.slow_out_contains in f.slow_out:
            delay = f.slow_delay
        if delay:
            time.sleep(delay * tokens)
        usage = {"prompt_tokens": 8, "completion_tokens": tokens,
                 "total_tokens": tokens + 8,
                 "prompt_tokens_details": {"cached_tokens": 0}}
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            words = answer.split(" ")
            for i, w in enumerate(words):
                chunk = {"choices": [{"delta": {"content": w + (" " if i < len(words) - 1 else "")},
                                      "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            last = {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage}
            self.wfile.write(f"data: {json.dumps(last)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self._send(200, {"id": "fake", "object": "chat.completion",
                             "choices": [{"message": {"role": "assistant", "content": answer},
                                          "finish_reason": "stop"}],
                             "usage": usage})
        if f.engine_log:
            if f.done_delay:
                time.sleep(f.done_delay)   # the log lags the API's answer (REVIEW-RESULT F2): the reader polls
            offered = min(f.done_offered, tokens)
            accepted = min(f.done_accepted, offered) if f.done_offered else 0
            line = _done_line(tokens, f.done_steps, offered, accepted, f.verify_ms, f.draft_ms)
            try:
                with open(f.engine_log, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError:
                pass


class Fakes:
    def __init__(self, a):
        self.answer = a.answer
        self.answer_from_env = a.answer_from_env
        self.completion_tokens = a.completion_tokens
        self.tok_delay = a.tok_delay
        self.tok_delay_from_env = a.tok_delay_from_env
        self.fail_load = a.fail_load
        self.hang = a.hang
        self.ready_until = time.monotonic() + a.ready_delay if a.ready_delay else 0.0
        self.engine_log = a.engine_log
        self.done_offered = a.done_offered
        self.done_accepted = a.done_accepted if a.done_accepted is not None else a.done_offered
        self.done_steps = a.done_steps
        self.verify_ms = a.verify_ms
        self.draft_ms = a.draft_ms
        # --slow-out-contains: a test's knob for "this one load is slow" (the drift pair's second default
        # load, say - the runner's own out folder names the load, so the fake can tell the loads apart)
        self.slow_out = a.out or ""
        self.slow_out_contains = a.slow_out_contains or ""
        self.slow_delay = a.slow_delay
        # --hang-out-contains: this one load's /health never says ready (a load that hangs: the runner's
        # per-file / per-arm limit is what ends it)
        self.hang_out_contains = a.hang_out_contains or ""
        self.done_delay = a.done_delay


def run_fake_server(a) -> int:
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.fakes = Fakes(a)
    if a.engine_log and (a.layout_line is not None or a.config):
        line = a.layout_line if a.layout_line is not None else (
            _synth_layout_line(a.config) if a.config else "")
        if line:
            with open(a.engine_log, "a", encoding="utf-8") as fh:
                fh.write(f"[host]   note: {line}\n")
    if a.lifetime:
        def bye():
            time.sleep(a.lifetime)
            os._exit(0)
        threading.Thread(target=bye, daemon=True).start()
    srv.serve_forever()
    return 0


def run_fake_ctest(a) -> int:
    names = a.names
    failed = set(a.fail)
    total = len(names)
    for i, name in enumerate(names, 1):
        ok = name not in failed
        print(f"Test #{i}: {name}")
        print(f"{i}/{total} Test #{i}: {name} {'............   Passed' if ok else '............   Failed'}"
              f"    {1.0 + i / 100:.2f} sec")
    n_fail = len(failed & set(names))
    print(f"{100 * (total - n_fail) // max(total, 1)}% tests passed, {n_fail} tests failed out of {total}")
    return a.rc if a.rc else (8 if n_fail else 0)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("fake_server", "fake_ctest"):
        print(__doc__, file=sys.stderr)
        return 2
    mode, rest = argv[0], argv[1:]
    ap = argparse.ArgumentParser(prog=f"fakes.py {mode}")
    if mode == "fake_server":
        ap.add_argument("--port", type=int, required=True)
        ap.add_argument("--engine-log", default=None)
        ap.add_argument("--answer", default="The fake answers the same every time.")
        ap.add_argument("--answer-from-env", default=None)
        ap.add_argument("--completion-tokens", type=int, default=32)
        ap.add_argument("--tok-delay", type=float, default=0.0)
        ap.add_argument("--tok-delay-from-env", default=None)
        ap.add_argument("--ready-delay", type=float, default=0.0)
        ap.add_argument("--fail-load", action="store_true")
        ap.add_argument("--hang", action="store_true")
        ap.add_argument("--lifetime", type=float, default=None)
        ap.add_argument("--done-offered", type=int, default=0)
        ap.add_argument("--done-accepted", type=int, default=None)
        ap.add_argument("--done-steps", type=int, default=8)
        ap.add_argument("--verify-ms", type=float, default=1.5)
        ap.add_argument("--draft-ms", type=float, default=0.4)
        ap.add_argument("--out", default=None, help="the load's own folder (the runner's {out} placeholder)")
        ap.add_argument("--slow-out-contains", default=None,
                        help="every answer of THIS server is --slow-delay slow when its --out folder holds "
                             "this text (a test's knob for one slow load: the drift pair's second one)")
        ap.add_argument("--slow-delay", type=float, default=0.0)
        ap.add_argument("--hang-out-contains", default=None,
                        help="this server's /health never says ready when its --out folder holds this text "
                             "(a load that hangs - the runner's per-file / per-arm limit ends it)")
        ap.add_argument("--done-delay", type=float, default=0.0,
                        help="seconds between the answer and the done line in the engine log (the log lagging "
                             "the API's answer - the reader must poll for the line, not read it once)")
        ap.add_argument("--config", default=None,
                        help="the test config to synthesise the layout line from (its layout and devices)")
        ap.add_argument("--layout-line", default=None,
                        help="the layout note to print at load verbatim (an empty string prints none: "
                             "the engine that stays silent or lies, the NOT-RUN arm's)")
    else:
        ap.add_argument("--rc", type=int, default=0)
        ap.add_argument("--names", nargs="*", default=["glm_model_test", "nemochonk_model_test",
                                                       "nemochonk_dsa_topk_launch_test", "glimmer_kernel_test"])
        ap.add_argument("--fail", nargs="*", default=[])
    a, _unknown = ap.parse_known_args(rest)   # the runner's own flags (--test-dir, -R, -L, ...) ride along
    return run_fake_server(a) if mode == "fake_server" else run_fake_ctest(a)


if __name__ == "__main__":
    raise SystemExit(main())