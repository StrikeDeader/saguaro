#!/usr/bin/env python3
"""tools/qwen4/vision_smoke.py - Qwen4 pictures through the normal server, end to end: a setup-written config with
its vision entry (saguaro-qfn with vision-qfn and the mmproj, on any backend) on a
spare port, its log and saved conversations moved to the work folder, then OpenAI requests with synthetic PNGs made
here, one PASS / FAIL line each:

  digits      a picture of a big "42": "what number is written" -> 42
  shape       a red circle: colour and shape asked for separately -> red + circle
  describe    describe the red circle picture freely -> mentions red or circle, a sentence or more
  followup    the "42" conversation continued in text ("add 8 to it") -> 50 (the text position after the picture)
  text        a plain text question beside the pictures still answers (Paris)

and, with --saves (a config with --session-dir), a picture conversation saved and read back:

  disk        a long picture conversation ("42" after a filler system message), the server restarted, the follow-up
              ("add 8"): the log's read-back from disk, nearly all of it reused, 50; the same follow-up with another
              picture ("24") reuses nothing past the picture's start

    vision_smoke.py --config CONFIG.json [--port 8092] [--saves] [--dry-run]
    vision_smoke.py --write-pngs DIR      (the two test pictures, nothing else)

Exit 0 when every item passes.
"""
from __future__ import annotations

import argparse
import base64
import re
import json
import os
import pathlib
import signal
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # (gate_work beside this file)
import gate_work as GW  # noqa: E402  (tools/qwen4/gate_work.py: the work folder on disk, removed when the run ends)

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from workdir import WorkFolder   # noqa: E402  (the gate's step work folder: removed on exit / signal, logs copied to --out)

ROOT = HERE.parents[1]
THINK_OFF = {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "off"}
# ---------------------------------------------------------------------------------------------- synthetic pictures
FONT = {   # 5 x 7 bitmaps
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
}


def png(w: int, h: int, px) -> bytes:
    """A truecolour PNG from px(x, y) -> (r, g, b)."""
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            raw.extend(px(x, y))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)  # noqa: E731
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))


def digits_png(text: str = "42", cell: int = 40) -> bytes:
    """Black blocky digits on white, each 5 x 7 cells of `cell` px, a margin of two cells."""
    m = 2 * cell
    w = m * 2 + len(text) * 5 * cell + (len(text) - 1) * cell
    h = m * 2 + 7 * cell

    def px(x, y):
        gx, gy = (x - m), (y - m)
        if gx < 0 or gy < 0 or gy >= 7 * cell:
            return (255, 255, 255)
        k, r = divmod(gx, 6 * cell)
        if k >= len(text) or r >= 5 * cell:
            return (255, 255, 255)
        return (0, 0, 0) if FONT[text[k]][gy // cell][r // cell] == "1" else (255, 255, 255)
    return png(w, h, px)


def circle_png(size: int = 384) -> bytes:
    c, r2 = size / 2, (size * 0.36) ** 2
    return png(size, size, lambda x, y: (220, 20, 20) if (x - c) ** 2 + (y - c) ** 2 <= r2 else (255, 255, 255))


def data_url(b: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(b).decode()


# ---------------------------------------------------------------------------------------------- requests
def post(port: int, body: dict, timeout: float = 900.0):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def chat(port: int, messages: list, **kw) -> dict:
    with post(port, {"model": "qwen4", "messages": messages, "temperature": 0, **kw}) as r:
        return json.loads(r.read())


def with_picture(img: bytes, q: str) -> dict:
    return {"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(img)}},
                                        {"type": "text", "text": q}]}


def answer(r: dict) -> str:
    return (r["choices"][0]["message"].get("content") or "").strip()


def check_digits(port: int, ctx: dict):
    q = with_picture(digits_png(), "What number is written in this picture? Answer with the number only.")
    a = answer(chat(port, [q], max_tokens=64, **THINK_OFF))
    ctx["digits"] = (q, a)
    return "42" in a, repr(a)


def shape_answer_ok(colour: str, shape: str) -> bool:
    """The shape check's parsing, strict: the colour ask's answer names 'red' and the shape ask's answer names
    'circle' (case-insensitive; a bare word or a sentence both pass, a wrong or missing fact fails)."""
    return "red" in colour.lower() and "circle" in shape.lower()


def check_shape(port: int, ctx: dict):
    # (the two facts in separate one-fact asks: a two-fact greedy answer sits on a near-tie between stopping after
    # the first fact and adding the second - a fresh load answered 'circle' with the colour dropped in 2 of 3 loads,
    # while 10 of 10 answers inside one load said 'circle red'; a one-fact ask has no second fact to drop)
    colour = answer(chat(port, [with_picture(circle_png(), "What colour is in this picture? "
                                                            "Answer with the colour only.")],
                         max_tokens=64, **THINK_OFF))
    shape = answer(chat(port, [with_picture(circle_png(), "What shape is in this picture? "
                                                          "Answer with the shape only.")],
                        max_tokens=64, **THINK_OFF))
    return shape_answer_ok(colour, shape), f"colour {colour!r}; shape {shape!r}"


def check_describe(port: int, ctx: dict):
    a = answer(chat(port, [with_picture(circle_png(), "Describe this picture.")], max_tokens=256, **THINK_OFF))
    low = a.lower()
    return ("red" in low or "circle" in low) and len(a) > 20, repr(a[:200])


def check_followup(port: int, ctx: dict):
    if "digits" not in ctx:
        return False, "no digits answer to continue"
    q, a0 = ctx["digits"]
    msgs = [q, {"role": "assistant", "content": a0}, {"role": "user", "content": "Add 8 to that number. Answer with "
                                                                                 "the number only."}]
    a = answer(chat(port, msgs, max_tokens=64, **THINK_OFF))
    return "50" in a, repr(a)


def check_text(port: int, ctx: dict):
    a = answer(chat(port, [{"role": "user", "content": "What is the capital of France? Answer in one short sentence."}],
                    max_tokens=64, **THINK_OFF))
    return "Paris" in a, repr(a)


# ---------------------------------------------------------------------------------------------- saved picture conversations
FILLER = ("You are a careful assistant who reads pictures closely. " + " ".join(
    f"Note {i}: answers are short, exact and in plain words; numbers are written as digits, never spelled out."
    for i in range(1, 61)))
ASK_NUM = "What number is written in this picture? Answer with the number only."
ASK_ADD = "Add 8 to that number. Answer with the number only."
READS = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read")
# (a picture read straight into its slot, 1.3.7 on: "slot N admitted ...: P prompt tokens (R reused)")
SLOT_READS = re.compile(r"slot \d+ admitted [^:]*: (\d+) prompt tokens \((\d+) reused\)")
# planner-metal-lines item 3 - 1.4's own reuse line (p5-conv-identity, generate.cpp's conv_place): every request
# runs in a slot and the engine says at intake what its state serves -
#   "saguaro conv: slot N takes the request: <mode> (hint H), R of P prompt tokens served by the slot's state,
#    tier <tier>"
# (R of P: the tokens served first, the prompt's total second; <mode> new/continue/branch, <tier> slot/none).
# The old lines above stay parsed: an older engine's log still carries them.
CONV_READS = re.compile(r"slot \d+ takes the request: \S+ \(hint -?\d+\), (\d+) of (\d+) prompt tokens "
                        r"served by the slot's state")


def pic_conv(img: bytes, first: str | None = None) -> list:
    msgs = [{"role": "system", "content": FILLER}, with_picture(img, ASK_NUM)]
    if first is not None:
        msgs += [{"role": "assistant", "content": first}, {"role": "user", "content": ASK_ADD}]
    return msgs


def reads_after(log: pathlib.Path, anchor: str, start: int = 0, wait_s: float = 15.0) -> tuple:
    """The engine's (prompt, reused, read) of each request after `anchor` (from `start`) in its log, and where the
    text ends; waits for one at least (the engine writes its line after the answer went out).  The line's shape
    depends on the engine's age - 1.4's conv line first, then the two older shapes (planner-metal-lines item 3:
    the disk step's reuse read printed "?" on 1.4 because only the older shapes were parsed)."""
    end = time.time() + wait_s
    while True:
        text = log_since(log, 0)
        at = text.find(anchor, start) if anchor else start
        got = [tuple(map(int, m)) for m in READS.findall(text[at:])] if at >= 0 else []
        if not got and at >= 0:
            # 1.4's conv line: "R of P prompt tokens served by the slot's state" (served first, total second)
            got = [(int(p), int(r), int(p) - int(r)) for r, p in CONV_READS.findall(text[at:])]
        if not got and at >= 0:
            got = [(int(p), int(r), int(p) - int(r)) for p, r in SLOT_READS.findall(text[at:])]
        if got or time.time() > end:
            return got, len(text)
        time.sleep(0.5)


# why a conversation was not read back: its turn save refused by the folder (the session dir's own lines)
SAVE_FAILED = re.compile(r"session dir: turn save \([^)]*\) failed: [^\n]*")
DIR_CAP = re.compile(r"session dir: cap [^\n]*")


def save_trouble(text: str) -> str:
    """The session folder's refusals in the log - every failed turn save and the last cap line (the cap is the
    disk's free space minus its reserve: a tmpfs /tmp filled by earlier steps leaves almost none) - or ''."""
    failed = SAVE_FAILED.findall(text)
    if not failed:
        return ""
    caps = DIR_CAP.findall(text)
    return "; ".join(failed[-2:]) + (f" [{caps[-1]}]" if caps else "")


def log_since(log: pathlib.Path, mark: int) -> str:
    data = log.read_bytes() if log.exists() else b""
    return (data[mark:] if len(data) >= mark else data).decode("utf-8", "replace")


def tokenizer(cfg: dict):
    sys.path.insert(0, str(ROOT / "tools"))
    import strata_tokenizer as ST
    return ST.Tokenizer.from_dir(cfg["tokenizer"])


def pic_start(tok) -> int:
    """The picture's first cell in pic_conv's prompt (the system turn, then the user turn's <|vision_start|>)."""
    return len(tok.encode(f"<|im_start|>system\n{FILLER}<|im_end|>\n<|im_start|>user\n<|vision_start|>",
                          parse_special=True))


def check_disk(a, cfg: dict, start, stop, log: pathlib.Path) -> tuple:
    """Turn 1 on a running server, its restart, then the follow-ups (same picture, another)."""
    first = answer(chat(a.port, pic_conv(digits_png()), max_tokens=32, **THINK_OFF))
    time.sleep(3)   # (the turn's save is written in the background)
    stop()
    t0 = time.time()
    start()
    load_s = time.time() - t0
    t1 = time.time()
    same = answer(chat(a.port, pic_conv(digits_png(), first), max_tokens=32, **THINK_OFF))
    same_s = time.time() - t1
    # (the restarted server may begin its log again: from its read-back line on)
    # (the read-back line: QFN's "... conversation back from disk")
    text = log_since(log, 0)
    anchor = max(("read back a saved conversation", "conversation back from disk"), key=text.rfind)
    at = text.rfind(anchor)   # (the last one: an earlier item's conversation may have come back from disk too)
    r1, mark2 = reads_after(log, anchor, max(at, 0))
    text = log_since(log, 0)
    back = [text[at:].splitlines()[0].strip()] if at >= 0 else []
    t2 = time.time()
    other = answer(chat(a.port, pic_conv(digits_png("24"), first), max_tokens=32, **THINK_OFF))
    other_s = time.time() - t2
    r2, _ = reads_after(log, "", mark2)
    pic_at = pic_start(tokenizer(cfg))
    ok = ("42" in first and "50" in same and bool(back) and len(r1) == 1 and r1[0][1] >= r1[0][0] - 64
          and len(r2) == 1 and r2[0][1] <= pic_at and bool(other))
    trouble = "" if back else save_trouble(text)
    return ok, (f"turn 1 {first!r}; restart {load_s:.0f} s; {back[0] if back else 'NO read-back line'}"
                f"{f' (the folder refused the save: {trouble})' if trouble else ''}; same picture: "
                f"prompt {r1[0][0] if r1 else '?'} = {r1[0][1] if r1 else '?'} reused + {r1[0][2] if r1 else '?'} read, "
                f"{same!r} ({same_s:.1f} s); another picture: {r2[0][1] if r2 else '?'} reused (picture at {pic_at}), "
                f"{other!r} ({other_s:.1f} s)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=pathlib.Path, default=ROOT)
    ap.add_argument("--config", type=pathlib.Path, default=None, help="a setup-written config (with its vision entry)")
    ap.add_argument("--python", default=sys.executable, help="the server's Python (the setup's venv)")
    ap.add_argument("--port", type=int, default=8092)
    ap.add_argument("--work", type=pathlib.Path, default=None)
    ap.add_argument("--out", type=pathlib.Path, default=None,
                    help="the gate's own out dir: the run's logs are copied there and the tool's own temp "
                         "work dir (the session saves with it) removed on exit, on SIGINT/SIGTERM and on an "
                         "exception (PLAN-gate-tool-fixes-1311 item 1)")
    ap.add_argument("--keep-work", action="store_true",
                    help="keep the run's work folder for debugging (its path prints); default: the folder is "
                         "removed when the run ends, the saved conversations and logs with it")
    ap.add_argument("--load-timeout", type=float, default=900.0)
    ap.add_argument("--write-pngs", type=pathlib.Path, default=None, help="write the test pictures there and stop")
    ap.add_argument("--saves", action="store_true",
                    help="also the saved picture conversation item (disk): a --config with --session-dir")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    GW.set_keep(a.keep_work)
    if a.config is None and not a.write_pngs:
        ap.error("--config (a setup-written config with its vision entry), or --write-pngs")
    root = a.root.resolve()
    if a.write_pngs:
        a.write_pngs.mkdir(parents=True, exist_ok=True)
        (a.write_pngs / "digits-42.png").write_bytes(digits_png())
        (a.write_pngs / "red-circle.png").write_bytes(circle_png())
        print(f"wrote {a.write_pngs}/digits-42.png, red-circle.png")
        return 0
    work = a.work or GW.default_work(root, "qwen4-vision-")
    GW.register(work)
    work.mkdir(parents=True, exist_ok=True)
    keeper = WorkFolder(work, own=a.work is None and not a.keep_work, out=a.out).install()   # (--keep-work: kept, logs still copied)
    cfg = json.loads(a.config.read_text(encoding="utf-8"))   # (only the port, the log and the saved conversations moved)
    cfg.update(port=a.port, log=str(work / "server.log"))
    cfg.pop("api_key", None)   # (the test server is local, on its own port: no key to send, none to print)
    if "--session-dir" in cfg["args"][:-1]:
        cfg["args"][cfg["args"].index("--session-dir") + 1] = str(work / "sessions")
    cfg_path = work / "qwen4-vision-smoke.json"
    server = [a.python, str(root / "serve" / "server.py"), "--config", str(cfg_path), "--port", str(a.port),
              "--host", "127.0.0.1"]
    print(f"work {work}\nconfig: {json.dumps(cfg)}\nserver: {' '.join(server)}")
    if a.dry_run:
        keeper.cleanup()
        return 0
    cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    if a.saves and "--session-dir" not in cfg["args"][:-1]:
        print("FAIL saves: the config has no --session-dir")
        keeper.cleanup()
        return 1
    log = open(work / "server.out", "w")
    srv: dict = {}

    def start():
        """serve/server.py up and healthy (SystemExit-free: a RuntimeError says why)."""
        p = subprocess.Popen(server, cwd=str(root), stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                             env=dict(os.environ, SAGUARO_NO_BROWSER="1"))
        srv["p"] = p
        t0 = time.time()
        while True:
            if p.poll() is not None:
                raise RuntimeError(f"the server exited ({p.returncode}); see {work / 'server.out'}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=5) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            if time.time() - t0 > a.load_timeout:
                raise RuntimeError(f"not ready in {a.load_timeout:.0f} s; see {work / 'server.out'}")
            time.sleep(2)

    def stop():
        p = srv.pop("p", None)
        if p is None:
            return
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=90)
        except Exception:   # noqa: BLE001
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()

    results = []
    try:
        t0 = time.time()
        try:
            start()
        except RuntimeError as e:
            print(f"FAIL load: {e}")
            return 1
        print(f"PASS load: ready in {time.time() - t0:.0f} s")
        ctx: dict = {}
        items = [("digits", check_digits), ("shape", check_shape), ("describe", check_describe),
                 ("followup", check_followup), ("text", check_text)]
        if a.saves:
            items += [("disk", lambda port, c: check_disk(a, cfg, start, stop, work / "server.log"))]
        for name, fn in items:
            t1 = time.time()
            try:
                ok, why = fn(a.port, ctx)
            except Exception as e:   # noqa: BLE001 - one item's failure must not hide the others
                ok, why = False, f"{type(e).__name__}: {e}"
            results.append(ok)
            print(f"{'PASS' if ok else 'FAIL'} {name}: {why} ({time.time() - t1:.1f} s)", flush=True)
    finally:
        stop()
        log.close()
        keeper.cleanup()
    kept = "" if not keeper.kept() else f" (kept: {work} - no --out, or --work named)"
    print(f"vision smoke: {'PASS' if all(results) else 'FAIL'} "
          f"({sum(results)}/{len(results)}; logs in {keeper.where()}){kept}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(GW.run_main(main))   # (the run's work folder removed on every exit path; --keep-work keeps it)
