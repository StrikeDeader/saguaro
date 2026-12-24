#!/usr/bin/env python3
"""tools/qwen4/served_smoke.py - Qwen4 through the normal server, end to end: a setup-written config (the compiled
engine saguaro-qfn with its pack) copied with only its port, log and saved-conversation folder moved,
serve/server.py on a spare port, then OpenAI requests, one PASS / FAIL line each:

  answer      a plain question (thinking off) answers correctly and stops at the end token (finish_reason stop)
  stream      the same streamed: deltas, a stop, [DONE]
  thinking    thinking on: reasoning comes back apart from the answer, the answer is right
  tool        a tool call: get_weather with the city
  parallel    two conversations at once (config "parallel": 2 -> the engine's --batch 2), both right
  drafting    with --mtp SPEC (3: the model file's MTP block; or the MTP GGUF's path): a longer answer, right, and the
              engine's "drafts accepted A of O" line with O > 0 (the acceptance rate printed); it runs alone, after "parallel"
  saves       saved conversations: the QFN engine's own tests (engines/qfn) and vision_smoke.py --saves

    served_smoke.py --config CONFIG.json [--port 8091] [--root CHECKOUT] [--dry-run]

CONFIG.json is a config ./saguaro.sh --setup wrote for Qwen4 (its "parallel" > 1 adds the parallel item, its --mtp the
drafting item); --parallel N overrides its "parallel".
Exit 0 when every item passes.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # (gate_work beside this file)
import gate_work as GW  # noqa: E402  (tools/qwen4/gate_work.py: the work folder on disk, removed when the run ends)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from workdir import WorkFolder   # noqa: E402  (the gate's step work folder: removed on exit / signal, logs copied to --out)

THINK_OFF = {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "off"}


def post(port: int, body: dict, timeout: float = 600.0):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def chat(port: int, messages: list, **kw) -> dict:
    with post(port, {"model": "qwen4", "messages": messages, "temperature": 0, **kw}) as r:
        return json.loads(r.read())


def cards_held() -> str:
    """Other processes' VRAM (nvidia-smi), '' when none or no nvidia-smi: a smoke beside a live engine runs short of VRAM."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    return "; ".join(l.strip() for l in out.splitlines() if l.strip())


def load_failure(server_out: str) -> str:
    """The server's 'failed to load' verdict with the engine's reason lines, '' while it is still loading."""
    if "the model failed to load" not in server_out:
        return ""
    why = [l.strip() for l in server_out.splitlines()
           if "do not fit" in l or "too little free VRAM" in l or "failed to load" in l]
    return " | ".join(why[-3:])


def ask(q: str) -> list:
    return [{"role": "user", "content": q}]


def check_answer(port: int):
    r = chat(port, ask("What is the capital of France? Answer in one short sentence."), max_tokens=128, **THINK_OFF)
    c = r["choices"][0]
    text = c["message"].get("content") or ""
    return "Paris" in text and c.get("finish_reason") == "stop", f"{text!r} finish={c.get('finish_reason')}"


def check_stream(port: int):
    body = {"model": "qwen4", "messages": ask("What is the capital of Germany? Answer in one short sentence."),
            "temperature": 0, "max_tokens": 128, "stream": True, **THINK_OFF}
    text, finish, done, chunks = "", None, False, 0
    with post(port, body) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            ch = json.loads(data)["choices"]
            if ch:
                chunks += 1
                text += (ch[0].get("delta") or {}).get("content") or ""
                finish = ch[0].get("finish_reason") or finish
    return "Berlin" in text and finish == "stop" and done and chunks > 1, f"{chunks} chunks {text!r} finish={finish} done={done}"


def check_thinking(port: int):
    r = chat(port, ask("What is 17 * 23? Reply with the number."), max_tokens=4096,
             chat_template_kwargs={"enable_thinking": True})
    m = r["choices"][0]["message"]
    reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
    text = m.get("content") or ""
    ok = "391" in text and len(reasoning) > 0 and "<think>" not in text and "</think>" not in text
    return ok, f"reasoning {len(reasoning)} chars, answer {text[-80:]!r}"


def check_tool(port: int):
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "The current weather in a city",
                                               "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                              "required": ["city"]}}}]
    r = chat(port, ask("What is the weather in Paris right now? Use the tool."), tools=tools, max_tokens=512, **THINK_OFF)
    c = r["choices"][0]
    calls = c["message"].get("tool_calls") or []
    ok = bool(calls) and calls[0]["function"]["name"] == "get_weather" and \
        "paris" in json.loads(calls[0]["function"].get("arguments") or "{}").get("city", "").lower()
    return ok, f"tool_calls {json.dumps(calls)[:160]} finish={c.get('finish_reason')}"


def check_parallel(port: int):
    qs = [("What is the capital of Japan? Answer in one short sentence.", "Tokyo"),
          ("What is the capital of Italy? Answer in one short sentence.", "Rome")]
    out = [None, None]
    t0 = time.time()

    def run(i):
        try:
            out[i] = chat(port, ask(qs[i][0]), max_tokens=128, **THINK_OFF)["choices"][0]["message"].get("content") or ""
        except Exception as e:   # noqa: BLE001 - reported below
            out[i] = f"ERROR {e}"
    th = [threading.Thread(target=run, args=(i,)) for i in range(2)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    ok = all(want in (got or "") for (_, want), got in zip(qs, out))
    return ok, f"{out[0]!r} | {out[1]!r} in {time.time() - t0:.1f} s"


def _draft_counts(logs: list) -> list:
    import re
    acc = []
    for f in logs:
        try:
            acc += re.findall(r"drafts accepted (\d+) of (\d+)", pathlib.Path(f).read_text(errors="replace"))
        except OSError:
            pass
    return acc


def check_drafting(port: int, logs: list):
    before = len(_draft_counts(logs))
    r = chat(port, ask("List the first ten prime numbers, separated by commas, and nothing else."), max_tokens=256,
             **THINK_OFF)
    text = r["choices"][0]["message"].get("content") or ""
    # (the request's own line: the server writes it just after the answer - waited for, not an earlier request's)
    acc, t_end = _draft_counts(logs), time.time() + 10
    while len(acc) <= before and time.time() < t_end:
        time.sleep(0.2)
        acc = _draft_counts(logs)
    acc = acc[before:]
    a, o = (int(acc[-1][0]), int(acc[-1][1])) if acc else (0, 0)
    ok = "2, 3, 5, 7, 11, 13, 17, 19, 23, 29" in text.replace("\n", " ") and o > 0
    return ok, f"{text[:80]!r}; drafts accepted {a} of {o} ({100.0 * a / o if o else 0:.0f}%)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[2])
    ap.add_argument("--config", type=pathlib.Path, required=True, help="a setup-written Qwen4 config")
    ap.add_argument("--python", default=sys.executable, help="the server's Python (the setup's venv)")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--parallel", type=int, default=None, help="conversations at once (default: the config's)")
    ap.add_argument("--work", type=pathlib.Path, default=None)
    ap.add_argument("--out", type=pathlib.Path, default=None,
                    help="the gate's own out dir: the run's logs are copied there and the tool's own temp "
                         "work dir (the session saves with it) removed on exit, on SIGINT/SIGTERM and on an "
                         "exception (PLAN-gate-tool-fixes-1311 item 1)")
    ap.add_argument("--keep-work", action="store_true",
                    help="keep the run's work folder for debugging (its path prints); default: the folder is "
                         "removed when the run ends, the saved conversations and logs with it")
    ap.add_argument("--load-timeout", type=float, default=900.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    GW.set_keep(a.keep_work)
    root = a.root.resolve()
    work = a.work or GW.default_work(root, "qwen4-served-")
    GW.register(work)
    work.mkdir(parents=True, exist_ok=True)
    keeper = WorkFolder(work, own=a.work is None and not a.keep_work, out=a.out).install()   # (--keep-work: kept, logs still copied)
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    cfg.update(port=a.port, log=str(work / "server.log"))
    cfg.pop("api_key", None)   # (the test server is local, on its own port: no key to send, none to print)
    if "--session-dir" in cfg["args"][:-1]:
        cfg["args"][cfg["args"].index("--session-dir") + 1] = str(work / "sessions")
    if a.parallel is not None:
        cfg["parallel"] = a.parallel
    parallel, mtp = int(cfg.get("parallel") or 1), "--mtp" in cfg["args"]
    cfg_path = work / "qwen4-smoke.json"
    server = [a.python, str(root / "serve" / "server.py"), "--config", str(cfg_path), "--port", str(a.port),
              "--host", "127.0.0.1"]
    print(f"work {work}\nconfig: {json.dumps(cfg)}\nserver: {' '.join(server)}")
    if a.dry_run:
        keeper.cleanup()
        return 0
    cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    if held := cards_held():
        print(f"NOTE other processes hold VRAM on the cards (the smoke wants them free): {held}", flush=True)
    log = open(work / "server.out", "w")
    p = subprocess.Popen(server, cwd=str(root), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    results = []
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
        checks = [("answer", check_answer), ("stream", check_stream), ("thinking", check_thinking), ("tool", check_tool)]
        if parallel > 1:
            checks.append(("parallel", check_parallel))
        if mtp:
            checks.append(("drafting", lambda port: check_drafting(port, [work / "server.out", work / "server.log"])))
        for name, fn in checks:
            try:
                ok, why = fn(a.port)
            except Exception as e:   # noqa: BLE001 - one item's failure must not hide the others
                ok, why = False, f"{type(e).__name__}: {e}"
            results.append(ok)
            print(f"{'PASS' if ok else 'FAIL'} {name}: {why}", flush=True)
    finally:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=60)
        except Exception:   # noqa: BLE001
            os.killpg(p.pid, signal.SIGKILL)
        log.close()
        keeper.cleanup()
    kept = "" if not keeper.kept() else f" (kept: {work} - no --out, or --work named)"
    print(f"served smoke: {'PASS' if all(results) else 'FAIL'} "
          f"({sum(results)}/{len(results)}; logs in {keeper.where()}){kept}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(GW.run_main(main))   # (the run's work folder removed on every exit path; --keep-work keeps it)
