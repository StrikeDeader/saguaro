#!/usr/bin/env python3
"""tools/qwen4/vision_pair.py - the same picture rows through two Qwen4 engines, greedy, token by token: two
configs (e.g. saguaro-qfn from two builds, or two quants of the model).  vision-qfn encodes
each test picture once (CPU, --no-pad-resize), then each engine (its config's args and cards, one after the other, on
its line protocol, no server) answers the same GENI prompts; the output says where the two answers part.

    vision_pair.py --a a.json --b b.json [--n 64] [--work DIR]

Exit 0 when every answer is right on both engines (the "42" picture -> 42, the circle -> red).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vision_smoke as VS  # noqa: E402
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # (gate_work beside this file)
import gate_work as GW  # noqa: E402  (tools/qwen4/gate_work.py: the work folder on disk, removed when the run ends)

ITEMS = [("digits", lambda: VS.digits_png(), "What number is written in this picture? Answer with the number only.", "42"),
         ("circle", lambda: VS.circle_png(), "Describe this picture in one sentence.", "red")]
STOP = (248046, 248044)


def encode(cfg: dict, work: pathlib.Path) -> dict:
    v = cfg["vision"]
    args = [v["exe"], "--mmproj", v["mmproj"], "--model", v["model"], "--max-tokens", "1024", "--no-pad-resize"]
    out = {}
    with open(work / "vision.log", "a") as vlog:
        vp = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=vlog, text=True, bufsize=1,
                              env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": ""})
        try:
            while not (vp.stdout.readline() or "READY").startswith("READY"):
                pass
            for name, mk, _, _ in ITEMS:
                png, sve = work / f"{name}.png", work / f"{name}.sve"
                png.write_bytes(mk())
                vp.stdin.write(f"ENC {png} {sve}\n")
                vp.stdin.flush()
                r = vp.stdout.readline().split()
                if not r or r[0] != "OK":
                    raise RuntimeError(f"vision-qfn: {' '.join(r)}")
                out[name] = (sve, int(r[1]))
        finally:
            vp.stdin.write("QUIT\n")
            vp.stdin.flush()
            vp.wait(timeout=60)
    return out


def prompt(tok, n_pad: int, q: str) -> list:
    pic = "<|vision_start|>" + "<|image_pad|>" * n_pad + "<|vision_end|>"
    return tok.encode(f"<|im_start|>user\n{pic}{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                      parse_special=True)


def run(cfg: dict, sves: dict, tok, n: int, log: pathlib.Path, timeout: float) -> dict:
    e = VS.LineEngine(cfg, log, timeout)
    try:
        return {name: e.geni(sves[name][0], prompt(tok, sves[name][1], q), n)[0] for name, _, q, _ in ITEMS}
    finally:
        e.quit()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", type=pathlib.Path, required=True)
    ap.add_argument("--b", type=pathlib.Path, required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--work", type=pathlib.Path, default=None)
    ap.add_argument("--keep-work", action="store_true",
                    help="keep the run's work folder for debugging (its path prints); default: the folder is "
                         "removed when the run ends, the saved conversations and logs with it")
    ap.add_argument("--load-timeout", type=float, default=900.0)
    a = ap.parse_args()
    GW.set_keep(a.keep_work)
    work = a.work or GW.default_work(None, "qwen4-vpair-")
    GW.register(work)
    work.mkdir(parents=True, exist_ok=True)
    ca, cb = (json.loads(p.read_text(encoding="utf-8")) for p in (a.a, a.b))
    tok = VS.tokenizer(ca)
    sves = encode(ca, work)
    print("pictures: " + ", ".join(f"{k} {v[1]} rows" for k, v in sves.items()), flush=True)
    outs = []
    for tag, cfg in (("a", ca), ("b", cb)):
        outs.append(run(cfg, sves, tok, a.n, work / f"engine-{tag}.log", a.load_timeout))
    ok = True
    for name, _, _, want in ITEMS:
        ta, tb = ([t for t in o[name] if t not in STOP] for o in outs)
        same = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
        da, db = tok.decode(ta).strip(), tok.decode(tb).strip()
        good = want in da.lower() and want in db.lower()
        ok = ok and good
        print(f"{'PASS' if good else 'FAIL'} {name}: {same} of {max(len(ta), len(tb))} tokens the same\n"
              f"  a: {da!r}\n  b: {db!r}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(GW.run_main(main))   # (the run's work folder removed on every exit path; --keep-work keeps it)
