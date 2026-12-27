#!/usr/bin/env python3
"""DeepSeek-V4.1 on the model host against saguaro-ds4: the same prompt ids, greedy, one card, no drafter (needs a card).

  python3 bench/ds4_host_check.py --old build/saguaro-ds4 --host build/saguaro-model --pack <model>/maya-ds4 \
      --ids prompt.ids --device 0 --n 128 --out DIR

prompt.ids: comma-separated token ids.  Runs, one process at a time: saguaro-ds4 twice (its own spread: a routed expert's
sums differ by where it runs), then the host: the prompt alone, a second turn, the first chat again after another took
the card's rows, two chats at once, and the first chat after a restart from its session file.  Exit 0: every host run
agrees with saguaro-ds4 for at least as many tokens as saguaro-ds4 agrees with itself, and the restored chat goes on.
"""
import argparse
import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import model_host  # noqa: E402


def same(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--old", "--host", "--pack", "--ids", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--max-context", type=int, default=32768)
    a = ap.parse_args()
    out = Path(a.out).absolute()
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    ids = [int(x) for x in Path(a.ids).read_text().replace("\n", ",").split(",") if x.strip()]

    def old(tag, prompt):
        f = out / f"{tag}.ids"
        f.write_text(",".join(map(str, prompt)))
        with open(out / f"{tag}.log", "wb") as log:
            r = subprocess.run([a.old, "--pack", a.pack, "--ids", f"@{f}", "--n", str(a.n), "--gpus", str(a.device),
                                "--max-context", str(a.max_context), "--dspark", "none"],
                               stdout=subprocess.PIPE, stderr=log, check=True)
        lines = [ln for ln in r.stdout.decode().splitlines() if ln.strip()]
        return [int(x) for x in lines[-1].split(",") if x.strip()]

    def host(tag):
        cfg = {"exe": a.host, "family": "ds4", "pack": a.pack, "devices": [a.device], "parallel": 2, "draft": 0,
               "max_context": a.max_context, "resident": 1, "session_dir": str(out / "sessions")}
        return model_host.ModelHostEngine(cfg, log_path=str(out / f"{tag}.log"))

    def gen(e, prompt, n=a.n):
        return [t for t in e.generate(prompt, n, {}, threading.Event()) if t is not None]

    a1, a2 = old("old-1", ids), old("old-2", ids)
    floor = same(a1, a2)
    print(f"prompt {len(ids)} tokens; saguaro-ds4 agrees with itself for {floor} of {a.n}", flush=True)
    other = ids[: max(1, len(ids) // 2)]
    turn = ids + a1 + ids[-32:]
    b_other, b_turn = old("old-other", other), old("old-turn", turn)
    res = {}
    e = host("host-1")
    try:
        first = gen(e, ids)
        res["one chat"] = same(first, a1)
        res["another chat"] = same(gen(e, other), b_other)
        res["the first chat's next turn"] = same(gen(e, turn), b_turn)
        got = {}
        th = [threading.Thread(target=lambda k=k, p=p: got.__setitem__(k, gen(e, p))) for k, p in enumerate((ids, other))]
        [t.start() for t in th], [t.join() for t in th]
        res["two at once, first"], res["two at once, second"] = same(got.get(0, []), a1), same(got.get(1, []), b_other)
    finally:
        e.close()
    e = host("host-2")
    try:
        res["the next turn after a restart"] = same(gen(e, turn), b_turn)
    finally:
        e.close()
    bad = 0
    for k, v in res.items():
        ok = v >= floor
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {k}: {v} of {a.n} tokens as saguaro-ds4 (at least {floor})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
