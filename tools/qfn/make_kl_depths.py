#!/usr/bin/env python3
# tools/qfn/make_kl_depths.py - writes tools/qfn/kl-set-qwen4-depths.json: the 8K/32K/128K prompt set the
# pr24-review card check's KL arms run at (PLAN-pr24-review.md item 4: the BF16-reference KL arms on Paul's
# P40 "at 8K/32K/128K"; the frozen tools/qfn/kl-set-qwen4.json holds 6 prompts of ~9.5K-29K, no 128K).
# Derived from the frozen set alone - no tokenizer, no engine, no GPU, no network - so every host at this
# commit reads the same committed ids (the frozen set's own rule: the ids are frozen, built once).
#
#   yaml-8k         the frozen yaml-config prompt (9485 tokens) minus 1293 tokens taken off the head's
#                   end (just before <|im_end|>)   -> 8192
#   code-cpp-32k    the frozen code-cpp prompt (29054) + 3714 filler tokens inserted before the turn's
#                   <|im_start|>                   -> 32768
#   prose-ops-128k  the frozen prose-ops prompt (21054) + 110018 filler tokens inserted the same way
#                                                  -> 131072
#
# Filler = the other four doc prompts' own ids (ask + head, ids[1:<|im_end|>], the leading <|im_start|>
# excluded), cycled from the front - speed.py's depth prompts cycle the set's text the same way.
# <|im_start|>/<|im_end|> never enter the filler: kl.cuts (the engine's own split rule) would gain a root
# cut and the scored window would not match the plan.  The tails stay the frozen prompts' byte-identical
# suffixes from the turn's <|im_start|> on, so each prompt's scored window (1030 <= short_read 1038) and
# the engine's split are unchanged - cmd_run's scored-count check passes - and bf16_ref.py scores exactly
# the same positions.  In the truncated prompt the tail no longer follows the head's last token (a
# 1293-token gap); in the extended ones the filler sits between the head and the turn.  Each prompt's ask
# text still names its source prompt.  What the set measures is the scored window's KL against the BF16
# reference at the three prompt depths, not the filler's semantics.  The 128K prompt needs the engine's
# context >= 131072 (the read-speed arm's 131072 depth asks the same of the config).
#
# usage: python3 tools/qfn/make_kl_depths.py           # build + write the frozen file
#        python3 tools/qfn/make_kl_depths.py --check   # verify the committed file rebuilds identically
import argparse, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "qfn"))
import kl  # cuts() - the engine's own split rule, to verify every prompt built here

DEPTHS = [("yaml-8k", "yaml-config", 8192), ("code-cpp-32k", "code-cpp", 32768),
          ("prose-ops-128k", "prose-ops", 131072)]
NOTE = ("the 8K/32K/128K depth set for the pr24-review card check's KL arms, derived from the frozen "
        "kl-set-qwen4.json by tools/qfn/make_kl_depths.py (yaml-config truncated to 8192; code-cpp and "
        "prose-ops extended with cycled filler from the frozen set's own doc-prompt ids to 32768 and "
        "131072; tails and scored windows unchanged).  Needs the engine's context >= 131072.")


def filler_ids(st, exclude):
    """The other four doc prompts' ask + head ids (the leading <|im_start|> excluded), in set order -
    the filler for an extended prompt.  agent-tools' transcript is not filler material (its turns carry
    <|im_start|>/<|im_end|>), and neither does the source prompt's own pool (no immediate repeat)."""
    ims, ime = st["im_start"], st["im_end"]
    out = []
    for p in st["prompts"]:
        if p["name"] == "agent-tools" or p["name"] == exclude:
            continue
        ids = p["ids"]
        e = ids.index(ime)
        head = ids[1:e]
        assert not [x for x in head if x in (ims, ime)], p["name"]
        out += head
    return out


def cycle(seq, n):
    assert seq and n >= 0
    return [seq[i % len(seq)] for i in range(n)]


def build_one(st, src, name, depth):
    ims, ime = st["im_start"], st["im_end"]
    ids, turn0 = list(src["ids"]), src["turn_at"]
    if depth < len(ids):                       # truncate: drop tokens off the head's end, before im_end
        k = len(ids) - depth
        e = ids.index(ime)
        assert 0 < k < e, (name, k, e)
        new = ids[:e - k] + ids[e:]
    elif depth > len(ids):                     # extend: insert the filler before the turn's im_start
        new = ids[:turn0] + cycle(filler_ids(st, src["name"]), depth - len(ids)) + ids[turn0:]
    else:
        new = ids
    starts = [i for i, x in enumerate(new) if x == ims]
    assert len(starts) == 2 and starts[0] == 0 and new.count(ime) == 1, name
    turn = starts[1]
    n, scored = len(new), len(new) - 1 - starts[1]
    assert len(new) == depth, (name, len(new), depth)
    assert scored == src["scored"], (name, scored, src["scored"])   # the window is the source's
    assert scored <= st["short_read"], (name, scored)
    assert new[turn:] == ids[turn0:], name                          # the tail is byte-identical
    e_new = new.index(ime)                                          # the head is clean up to im_end
    assert not [i for i in range(1, e_new) if new[i] in (ims, ime)], name
    parts = kl.cuts(new, st["short_read"], ims)
    assert parts == [(0, turn, False), (turn, n - 1, True)], (name, parts)
    return {"name": name, "ids": new, "turn_at": turn, "scored": scored}


def build(st):
    by = {p["name"]: p for p in st["prompts"]}
    return {"short_read": st["short_read"], "topk": st.get("topk", kl.TOPK),
            "im_start": st["im_start"], "im_end": st["im_end"], "note": NOTE,
            "prompts": [build_one(st, by[src], name, depth) for name, src, depth in DEPTHS]}


def main():
    ap = argparse.ArgumentParser(description="build/verify tools/qfn/kl-set-qwen4-depths.json "
                                             "(the 8K/32K/128K KL depth set; see the header)")
    ap.add_argument("--set", default=str(ROOT / "tools" / "qfn" / "kl-set-qwen4.json"),
                    help="the frozen prompt set the depth prompts derive from")
    ap.add_argument("--out", default=str(ROOT / "tools" / "qfn" / "kl-set-qwen4-depths.json"))
    ap.add_argument("--check", action="store_true",
                    help="verify the committed --out rebuilds identically from --set (write nothing)")
    a = ap.parse_args()
    st = json.loads(pathlib.Path(a.set).read_text())
    want = build(st)
    if a.check:
        got = json.loads(pathlib.Path(a.out).read_text())
        assert got == want, f"{a.out}: differs from what {a.set} rebuilds to - regenerate it"
        print(f"{a.out}: matches the rebuild from {a.set} ({len(want['prompts'])} prompts)")
        return 0
    pathlib.Path(a.out).write_text(json.dumps(want))
    total = sum(len(p["ids"]) for p in want["prompts"])
    print(f"wrote {a.out}: {len(want['prompts'])} prompts, {total} tokens, --short-read {want['short_read']}")
    src_of = {name: src for name, src, _ in DEPTHS}
    for p in want["prompts"]:
        print(f"  {p['name']:15s} {len(p['ids']):7d} tokens (source {src_of[p['name']]}), "
              f"turn_at {p['turn_at']}, scored {p['scored']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())