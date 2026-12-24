#!/usr/bin/env python3
"""tools/qwen4/detok.py - token ids to text with the GGUF's own byte-level vocab (no server, no tokenizer folder).

    python3 tools/qwen4/detok.py --model FIRST_SHARD.gguf 151644 872 ...
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "engines" / "qfn" / "tools"))
from qfn_gguf_reader import GGUFFile  # noqa: E402


def byte_decoder() -> dict:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("ids", nargs="+", type=int)
    a = ap.parse_args()
    ids = a.ids
    toks = GGUFFile(pathlib.Path(a.model)).metadata["tokenizer.ggml.tokens"]
    dec = byte_decoder()
    out = bytearray()
    for i in ids:
        t = toks[i]
        if t.startswith("<|") or t in ("<think>", "</think>"):
            out += t.encode()
        else:
            out += bytes(dec.get(c, ord("?")) for c in t)
    print(ids)
    print(out.decode("utf-8", "replace"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
