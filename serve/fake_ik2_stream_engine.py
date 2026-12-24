#!/usr/bin/env python3
"""serve/fake_ik2_stream_engine.py - a stand-in for `saguaro-ik2 --serve` (and saguaro-ik2-metal's) that prints the
same lines with a real delay between them: the start lines, INFO, READY, a PP line per prompt chunk, one "T <id>" per
token after --delay seconds, then the 9-field DONE.  For serve/test_ik2_streaming.py (PLAN-f5-ik2-streaming): what the
server does with an engine's lines must keep the streamed chunks spread out over the decode, not collect them to the
end - so this engine is the timing reference the test measures against.

The two engines this stands in for flush every line they write (src/ik2/metal/ik2_metal_main.cpp:204-205 and the CUDA
serve loop in src/ik2/ik2_main.cu: std::printf("T %d\\n", tok); std::fflush(stdout)), and the driver reads its stdout
line by line (serve/server.py's StrataEngine._pump), so a token is on the wire the moment it is generated.  This fake
does the same (out() writes and flushes), which is the property under test.

The token ids are serve/test_inkling2_frontend.py's InkTok's: the Inkling 2 segment marks - a thinking segment, then
the answer's text segment, then the end of sampling - with the answer's words as plain bytes.  --plain writes the
answer with no thinking segment (the shape a thinking-off request gets after the IK2_TEXT_PREFILL opens its text
segment), for the note-hold cases.

    serve/fake_ik2_stream_engine.py --serve [--delay 0.05] [--tokens 24] [--chunk 64] [--plain]
"""
from __future__ import annotations

import sys
import time

# InkTok's specials (serve/test_inkling2_frontend.py): the six base ones then the Inkling marks, ids 256+k
MODEL, THINK, TEXT, END, EOS = 263, 266, 267, 269, 270


def out(s: str):
    sys.stdout.write(s + "\n")
    sys.stdout.flush()


def main():
    args = sys.argv[1:]

    def val(name, default):
        return args[args.index(name) + 1] if name in args else default

    delay = float(val("--delay", "0.05"))
    n_tok = int(val("--tokens", "64"))     # caps the answer; the built-in ones are shorter, so the default sends them whole
    chunk = int(val("--chunk", "64"))
    plain = "--plain" in args          # the thinking-off shape: the answer's text written plain, no THINK segment
    ready = val("--ready", "READY 8192 stop pause keepread")
    out("saguaro ik2: 30 layers (2 visits), 128 experts (fake, every expert resident)")
    out("INFO engine=ik2-metal engine_kind=ik2 model=Inkling-2 kv=f16 ctx=8192 gpus=1 dspark=0 lookup=0 "
        "drafting=off experts=3840 parallel=1 watchdog_s=600 path=resident lane=0")
    out(ready)
    sys.stdout.flush()
    for line in sys.stdin:
        f = line.split()
        if not f:
            continue
        if f[0] == "QUIT":
            break
        if f[0] not in ("GEN", "GENI"):
            out("ERR unsupported command")
            continue
        max_new = int(f[1])
        ids = []
        for w in f[2:]:
            if "=" not in w:
                ids = [int(x) for x in w.split(",") if x]
        t0 = time.monotonic()
        for p0 in range(0, len(ids), chunk):
            time.sleep(delay)
            p1 = min(p0 + chunk, len(ids))
            ms = (time.monotonic() - t0) * 1e3
            out(f"PP {p1} {len(ids)} {ms:.0f} {(p1 - p0) / max(1e-3, ms / 1e3):.1f} 0 "
                f"new_read={p1 - p0} read_ms={ms:.1f}")
        t1 = time.monotonic()
        if plain:
            # thinking off, the prompt opened the text segment: the model writes the answer plain (a note that never
            # closes, or the answer itself), no THINK/END/MODEL/TEXT marks - just the words and the end of sampling
            toks = (list(b"Paris is the capital.") + [EOS])[:max_new]
        else:
            toks = ([THINK] + list(b" thinking ") + [END, MODEL, TEXT] + list(b" the answer ") + [EOS])[:max_new]
        toks = toks[:n_tok]
        n = 0
        for tok in toks:
            time.sleep(delay)
            out(f"T {tok}")
            n += 1
        out(f"DONE {n} {len(ids)} {(t1 - t0) * 1e3:.1f} {(time.monotonic() - t1) * 1e3:.1f} stop 0 0 0 0 0")


if __name__ == "__main__":
    main()