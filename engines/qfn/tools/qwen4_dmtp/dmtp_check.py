"""GPU == reference for the DMTP drafter, round by round, on the engine's own inputs.

An engine run with SAGUARO_DMTP_TRACE=<file> records every context push and every round (the committed rows' taps, the anchor, T1, the MTP
head's input, the block's embeddings, and the GPU's six proposals with their final mixer rows).  This replays them through dmtp_ref.py's
numpy drafter with the engine's arithmetic emulated (Q8_0 weights, int8 activations, q8_1 into the head) and the same context window, and
reports per round whether the proposals agree, the rows' cosine, and the acceptance the run had (a round's accepted drafts = the next
round's committed rows - 1).

  python dmtp_check.py DMTP_DIR TRACE [--full-window W] [--limit N] [--no-emulate]
"""
import argparse
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dmtp_ref as R  # noqa: E402

N = 2048
NTAP = 5
TAIL = 6


def records(path):
    with open(path, "rb") as f:
        magic, ver = struct.unpack("<2i", f.read(8))
        assert magic == 0x54504D44 and ver == 1, "not a DMTP trace"
        while True:
            h = f.read(4)
            if len(h) < 4:
                return
            tag = struct.unpack("<i", h)[0]
            if tag == 1:
                pos0, n = struct.unpack("<2i", f.read(8))
                taps = np.frombuffer(f.read(4 * n * NTAP * N), np.float32).reshape(n, NTAP * N)
                yield ("C", pos0, n, taps)
            elif tag == 2:
                pos0, n_new, anchor, t1 = struct.unpack("<4i", f.read(16))
                taps = np.frombuffer(f.read(4 * n_new * NTAP * N), np.float32).reshape(n_new, NTAP * N)
                hm = np.frombuffer(f.read(4 * N), np.float32)
                emb = np.frombuffer(f.read(4 * 8 * N), np.float32).reshape(8, N)
                dd = np.frombuffer(f.read(4 * TAIL), np.int32)
                pp = np.frombuffer(f.read(4 * TAIL), np.float32)
                rows = np.frombuffer(f.read(4 * TAIL * N), np.float32).reshape(TAIL, N)
                yield ("R", pos0, n_new, anchor, t1, taps, hm, emb, dd, pp, rows)
            else:
                raise ValueError("bad record tag %d" % tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ddir")
    ap.add_argument("trace")
    ap.add_argument("--full-window", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-emulate", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--cpu-dump", help="a dump_dmtp_taps.cpp file of the same prompt: the engine's taps and h_MTP against llama.cpp's, per position")
    a = ap.parse_args()
    embed, head = R.target()
    D = R.DMTP(a.ddir, embed, head, emulate=not a.no_emulate, full_window=a.full_window)
    lo = hi = -1
    rounds = same = 0
    first_diff = []
    coss = []
    prev = None   # (round's n_new list for acceptance)
    accepted = []
    embed_maxdiff = 0.0
    cpu = R.read_dump(a.cpu_dump) if a.cpu_dump else None
    tap_cos = [[] for _ in range(NTAP)]
    hm_cos = []

    def cmp_taps(pos0, taps):
        if cpu is None:
            return
        ctaps = cpu[2]
        for i in range(taps.shape[0]):
            p = pos0 + i
            if p >= ctaps.shape[0]:
                return
            for t in range(NTAP):
                x, y = taps[i, t * N:(t + 1) * N], ctaps[p, t * N:(t + 1) * N]
                tap_cos[t].append(float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30)))
    for rec in records(a.trace):
        if rec[0] == "C":
            _, pos0, n, taps = rec
            if hi != pos0:
                lo = pos0
            D.push_context(pos0, taps)
            cmp_taps(pos0, taps)
            hi = pos0 + n
            continue
        _, pos0, n_new, anchor, t1, taps, hm, emb, dd, pp, rows = rec
        if hi != pos0:
            lo = pos0
        D.push_context(pos0, taps)
        cmp_taps(pos0, taps)
        if cpu is not None and cpu[3] is not None and pos0 + n_new < cpu[3].shape[0] and int(cpu[1][pos0 + n_new]) == anchor:
            y = cpu[3][pos0 + n_new]
            hm_cos.append(float(np.dot(hm, y) / (np.linalg.norm(hm) * np.linalg.norm(y) + 1e-30)))
        s = pos0 + n_new
        hi = s
        if prev is not None:
            accepted.append(n_new - 1)
        prev = n_new
        ids = D.block_ids(anchor, t1)
        embed_maxdiff = max(embed_maxdiff, float(np.abs(np.asarray(embed[ids], np.float32) - emb).max()))
        path = D.draft(s, anchor, t1, hm, ctx_lo=max(lo, 0), embeds=emb)
        ref = np.asarray(path[1:], np.int32)
        fin = D.last_fin[D.score_start : D.score_start + TAIL]
        cos = [float(np.dot(fin[i], rows[i]) / (np.linalg.norm(fin[i]) * np.linalg.norm(rows[i]) + 1e-30)) for i in range(TAIL)]
        coss.append(min(cos))
        rounds += 1
        ok = bool(np.array_equal(ref, dd))
        same += ok
        if not ok:
            k = int(np.argmax(ref != dd))
            first_diff.append(k)
            if a.verbose or len(first_diff) <= 5:
                print("round %d at s=%d: GPU %s, reference %s (first difference at draft %d; rows cos min %.6f)" % (
                    rounds, s, dd.tolist(), ref.tolist(), k + 1, min(cos)))
        if a.limit and rounds >= a.limit:
            break
    acc = np.asarray(accepted)
    print("rounds %d: GPU proposals == reference in %d (%.2f %%); rows cosine min %.6f, median %.6f; the engine's block embeddings vs the GGUF's: "
          "max |diff| %.3g" % (rounds, same, 100.0 * same / max(rounds, 1), min(coss) if coss else 0, float(np.median(coss)) if coss else 0, embed_maxdiff))
    if len(acc):
        print("acceptance in the run: %.2f tokens per verify step (%d steps), histogram of accepted drafts %s" % (
            1.0 + acc.mean(), len(acc), np.bincount(acc, minlength=8).tolist()))
    if cpu is not None:
        print("engine taps vs llama.cpp's (cosine per tap, median / min over %d positions): %s; h_MTP: median %.5f min %.5f (%d rounds)" % (
            len(tap_cos[0]), ", ".join("%.5f / %.5f" % (np.median(c), np.min(c)) for c in tap_cos if c),
            float(np.median(hm_cos)) if hm_cos else 0, float(np.min(hm_cos)) if hm_cos else 0, len(hm_cos)))
    if first_diff:
        print("first differing draft positions: %s" % np.bincount(first_diff, minlength=TAIL).tolist())


if __name__ == "__main__":
    main()
