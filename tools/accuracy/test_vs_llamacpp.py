#!/usr/bin/env python3
"""tools/accuracy/test_vs_llamacpp.py - the KL math of tools/accuracy/vs_llamacpp.py on synthetic logits:
CPU only, no model, no card, no GPU.  The card half (llama-perplexity, the engine) the manager runs; this
pins the numbers he will read off them.

  kl_ref_topk   - identical truncated rows give 0; a row with the whole hidden tail moved gives EXACTLY the
                  rest-bucket term; out-of-vocabulary ids fall into the rest bucket, never a crash; the KL is
                  a lower bound (a finer partition can only add) and never negative;
  row_stats     - same-top1 on the full-vocab argmax, both NLLs from the same target token, sag_logp drives
                  the Saguaro NLL (its logpos row's own column), empty top is nothing to compare;
  align         - finds a BOS-sized shift on a synthetic logpos axis and says so, ties toward |shift| small,
                  refuses on nothing to match;
  read_ref_logits - a fabricated llama-perplexity base file round-trips through the header sniff (both header
                  orders), rows come back log-softmaxed, a file whose header cannot be sniffed is refused;
  summarize     - the ALL line and its per-position buckets (a context-length effect lands in its own bucket);
  override_args - an arm's --kv replaces the config's own --kv in place; a flag it lacks is appended;
  score_prompt  - the coverage floor drops padded/shifted rows, keeps true ones.

Run: /opt/llm/saguaro/.venv/bin/python tools/accuracy/test_vs_llamacpp.py
"""
from __future__ import annotations

import json
import math
import struct
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vs_llamacpp as V  # noqa: E402

SCRATCH = Path(__file__).resolve().parents[2] / "scratch" / "test_vs_llamacpp"


def lse(logits):
    m = max(logits)
    return m + math.log(sum(math.exp(v - m) for v in logits))


def softmax(logits):
    z = lse(logits)
    return [math.exp(v - z) for v in logits]


def make_top(logits, k):
    ids = sorted(range(len(logits)), key=lambda i: -logits[i])[:k]
    z = lse(logits)
    return [(i, logits[i] - z) for i in ids]


class KlRefTopk(unittest.TestCase):
    def test_identical_rows_kl_zero(self):
        logits = [-0.1, -2.3, -5.5, -9.0]
        ref = [v - lse(logits) for v in logits]
        top = make_top(logits, 2)                      # truncated to the same top-2 the ref puts all its mass in
        got = V.kl_ref_topk(ref, top)
        self.assertIsNotNone(got)
        kl, cov = got
        self.assertAlmostEqual(kl, 0.0, places=12)
        self.assertGreater(cov, 0.99)              # the top-2 of these logits carry 99.6 % of the mass

    def test_one_sided_rest_dropped_and_clamped(self):
        # ref: 0.5 on id0, 0.5 hidden; Saguaro: 1.0 on id0 and NO rest.  The one-sided rest term would be
        # +inf, the id0 bucket alone is negative: exactly the case ds4_w4a8_kl.py's rule drops and clamps -
        # and the 0.5 coverage is what tells the reader the row proves nothing (scored only at min_cov <= 0.5)
        ref = [math.log(0.5), math.log(0.5), -100.0]
        kl, cov = V.kl_ref_topk(ref, [(0, 0.0)])       # logp 0 -> p=1
        self.assertEqual(kl, 0.0)
        self.assertAlmostEqual(cov, 0.5, places=12)

    def test_both_rest_buckets(self):
        # ref: 0.4 on id0, 0.6 hidden. Saguaro: 0.3 on id0 (its top-1), rest 0.7.
        ref = [math.log(0.4), math.log(1e-45)]
        kl, cov = V.kl_ref_topk(ref, [(0, math.log(0.3))])
        want = 0.4 * math.log(0.4 / 0.3) + 0.6 * math.log(0.6 / 0.7)
        self.assertAlmostEqual(kl, want, places=12)
        self.assertAlmostEqual(cov, 0.4, places=12)

    def test_negative_never_and_lower_bound(self):
        # a sharp ref hidden mass vs a flat Saguaro tail: summing hidden tokens one side cannot see could go
        # negative; the bucket rule cannot, and it stays under the full KL over the same rows
        n = 32
        ref_logits = [30.0 if i == 5 else 0.0 for i in range(n)]
        ref = [v - lse(ref_logits) for v in ref_logits]
        sag_logits = [-4.0] * n
        top = make_top(sag_logits, 8)
        kl, _cov = V.kl_ref_topk(ref, top)
        self.assertGreaterEqual(kl, 0.0)
        z = lse(sag_logits)
        full = sum(math.exp(r) * (r - (s - z)) for r, s in zip(ref, sag_logits))   # un-coarsened KL
        self.assertLessEqual(kl, full + 1e-9)

    def test_empty_and_bad_rows(self):
        self.assertIsNone(V.kl_ref_topk([0.0], []))
        self.assertIsNone(V.kl_ref_topk([], [(0, 0.0)]))
        self.assertIsNotNone(V.kl_ref_topk([math.log(1.0)], [(0, 0.0), (7, -5.0)]))  # id 7 out of vocab: rest

    def test_duplicate_ids_refused(self):
        self.assertIsNone(V.kl_ref_topk([0.0, -1.0], [(0, 0.0), (0, -1.0)]))


class RowStats(unittest.TestCase):
    def test_fields(self):
        logits = [-0.2, -1.7, -4.0, -8.8]
        ref = [v - lse(logits) for v in logits]
        top = make_top(logits, 3)
        st = V.row_stats(ref, 0, top, sag_logp=-0.2)
        self.assertEqual(st["same_top1"], 1)
        self.assertAlmostEqual(st["nll_ref"], -ref[0], places=9)   # the reference's own logp of the target
        self.assertAlmostEqual(st["nll_sag"], 0.2, places=9)       # Saguaro's from its row's column, not top-1
        self.assertEqual(st["sag_top_logps"], [lp for _, lp in top])
        self.assertEqual(st["top1_ref"], st["top1_sag"])
        self.assertGreater(st["covered"], 0.99)
        self.assertGreaterEqual(st["rest_ref"], 0.0)

    def test_same_top1_uses_full_vocab_argmax(self):
        # Saguaro's top-1 is id 1 but the reference (full vocab) says id 9 was the likely token
        ref = [-0.01, -6.0, -9.0, -9.0]
        ref = [v - lse(ref) for v in ref]
        st = V.row_stats(ref, 1, [(1, -6.0), (2, -9.0)], sag_logp=-6.0)
        self.assertEqual(st["same_top1"], 0)
        self.assertEqual(st["top1_ref"], 0)

    def test_target_out_of_vocab_and_no_top(self):
        self.assertIsNone(V.row_stats([0.0], 3, []))


class Align(unittest.TestCase):
    SAG = {i: (10 + i, -0.5, [(10 + i, -0.5), (7, -3.0)]) for i in range(20)}   # top1 == the target id

    def test_finds_bos_shift(self):
        ref_top1 = [3] + [10 + i for i in range(30)]   # one BOS row in front
        shift, agree, tried, hits = V.align(ref_top1, self.SAG)
        self.assertEqual(shift, -1)                    # ref row j = sag pos j + shift ... pos = j - shift
        self.assertGreater(agree, 0.95)
        self.assertEqual(tried, 20)

    def test_zero_shift(self):
        ref_top1 = [10 + i for i in range(40)]
        shift, agree, _t, _h = V.align(ref_top1, self.SAG)
        self.assertEqual(shift, 0)

    def test_max_pos_shift_is_feasible(self):
        # nit 9: s = max(sag pos) puts the last sag row on ref row j = 0 and is feasible, but the old
        # upper bound max(sag_rows) - 1 excluded it.  A single row at pos 5 whose top-1 matches ref row 0
        # is aligned only at s = 5; with max(sag_rows) = 5 inside the window the bound is not clamped
        # away, so the old code (hi = 4) could not see the one shift that matches.
        ref_top1 = [42] + [99] * 29
        sag = {5: (42, -0.5, [(42, -0.5)])}
        shift, agree, _tried, hits = V.align(ref_top1, sag, window=16)
        self.assertEqual(shift, 5)
        self.assertAlmostEqual(agree, 1.0)
        self.assertEqual(hits, 1)

    def test_empty_inputs(self):
        self.assertEqual(V.align([], self.SAG), (0, 0.0, 0, 0))
        self.assertEqual(V.align([1, 2, 3], {}), (0, 0.0, 0, 0))


class RefLogits(unittest.TestCase):
    def _write(self, path, header_words, vocab, rows):
        with open(path, "wb") as f:
            for w, fmt in header_words:
                f.write(struct.pack(fmt, w))
            for r in rows:
                f.write(struct.pack(f"<{vocab}f", *r))

    def test_roundtrip_both_header_orders(self):
        vocab, nrows = 2048, 3
        rows = [[0.0] * vocab for _ in range(nrows)]
        rows[1][5] = 10.0
        SCRATCH.mkdir(parents=True, exist_ok=True)
        for shape, hdr in (("rows_vocab", [(nrows, "<Q"), (vocab, "<Q")]),
                           ("vocab_rows", [(vocab, "<Q"), (nrows, "<Q")]),
                           ("u32_rows_vocab", [(nrows, "<I"), (vocab, "<I")])):
            p = SCRATCH / f"ref-{shape}.bin"
            self._write(p, hdr, vocab, rows)
            got, meta = V.read_ref_logits(p)
            self.assertEqual(meta["n_vocab"], vocab, shape)
            self.assertEqual(meta["n_rows"], nrows, shape)
            self.assertEqual(len(got), nrows, shape)
            pr = [math.exp(v) for v in got[1]]
            self.assertAlmostEqual(sum(pr), 1.0, places=9)
            self.assertGreater(pr[5], 0.9, shape)      # the spiked row survived the normalization
            self.assertEqual(meta["rows_flat"], 2, shape)   # the two uniform rows read as padded

    def test_trailing_garbage_and_unsniffable(self):
        vocab = 2048
        p = SCRATCH / "ref-tail.bin"
        self._write(p, [(2, "<Q"), (vocab, "<Q")], vocab, [[0.0] * vocab, [10.0] + [0.0] * (vocab - 1)])
        with open(p, "ab") as f:
            f.write(struct.pack("<4f", 0.5, 0.5, 0.5, 0.5))
        got, meta = V.read_ref_logits(p)               # the trailing floats are ignored: the data is the tail
        self.assertEqual(meta["n_rows"], 2)
        self.assertEqual(len(got), 2)
        self.assertGreater(math.exp(got[1][0]), 0.5)
        bad = SCRATCH / "ref-bad.bin"
        bad.write_bytes(b"\x00" * 40)
        with self.assertRaises(SystemExit):
            V.read_ref_logits(bad)

    def test_odd_size_clean_refusal(self):
        # nit 11: read_ref_logits used to b.view("<u8") the WHOLE file, so an odd float32 count raised a
        # raw ValueError (a traceback), not the clean refusal; a size that is not a whole number of float32
        # words did the same.  The sniff now reads only the 16-byte header and checks the size first, so
        # both are a clean SystemExit.  assertRaises(SystemExit) fails if a ValueError escapes instead.
        SCRATCH.mkdir(parents=True, exist_ok=True)
        odd = SCRATCH / "ref-odd-floats.bin"
        odd.write_bytes(b"\x00" * 12)          # 3 float32 words - an odd count, the old view("<u8") case
        with self.assertRaises(SystemExit):
            V.read_ref_logits(odd)
        notword = SCRATCH / "ref-not-a-word.bin"
        notword.write_bytes(b"\x00" * 6)       # not a whole number of float32 words
        with self.assertRaises(SystemExit):
            V.read_ref_logits(notword)

    def test_ambiguous_header_needs_vocab_floor(self):
        # Medium 4: the size test a*v <= n_floats is symmetric in rows/vocab, so once BOTH header dims
        # clear the 1000 floor (any real run: rows ~16K, vocab ~248K) (rows,vocab) and (vocab,rows) both
        # fit and the old sniff silently took the first - transposing the file.  The run's max token id
        # lower-bounds the vocabulary (vocab > every id), so it breaks the tie; when it cannot (or is
        # absent) the read must refuse loudly, not guess.  Fixture: a (vocab=2048, rows=1500) header -
        # both dims > 1000 - over 1500x2048 data with a spike at row 7, col 5 to pin the orientation.
        SCRATCH.mkdir(parents=True, exist_ok=True)
        rows, vocab = 1500, 2048
        p = SCRATCH / "ref-ambiguous.bin"
        data = [[0.0] * vocab for _ in range(rows)]
        data[7][5] = 10.0
        self._write(p, [(vocab, "<Q"), (rows, "<Q")], vocab, data)   # header in (vocab, rows) order
        with self.assertRaises(SystemExit):                          # no floor: both orders fit -> ambiguous
            V.read_ref_logits(p)
        with self.assertRaises(SystemExit):                          # floor below both dims: still ambiguous
            V.read_ref_logits(p, max_token_id=100)
        got, meta = V.read_ref_logits(p, max_token_id=1800)          # floor between rows and vocab
        self.assertEqual(meta["n_rows"], rows)                       # only the v=vocab orientation survives
        self.assertEqual(meta["n_vocab"], vocab)
        self.assertGreater(math.exp(got[7][5]), 0.9)                 # spike at row 7 col 5: right way round
        with self.assertRaises(SystemExit):                          # floor above vocab: no orientation fits
            V.read_ref_logits(p, max_token_id=3000)


class Summarize(unittest.TestCase):
    def _rows(self):
        out = []
        for pos in (100, 900, 3000, 20000):
            logits = [-0.2 - 0.01 * pos, -1.7, -4.0, -8.8]
            ref = [v - lse(logits) for v in logits]
            top = make_top(logits, 3)
            st = V.row_stats(ref, 0, top, sag_logp=-0.2)
            st["pos"] = pos
            out.append(st)
        return out

    def test_all_line_and_buckets(self):
        rows = self._rows()
        s = V.summarize(rows, [r["pos"] for r in rows])
        self.assertEqual(s["positions"], 4)
        self.assertAlmostEqual(s["kl_mean"], 0.0, places=12)
        self.assertEqual(s["same_top1_pct"], 100.0)
        self.assertEqual(set(s["by_bucket"]), {"<512", "<2048", "<8192", "<32768"})
        self.assertEqual(s["by_bucket"]["<512"]["positions"], 1)
        self.assertEqual(s["by_bucket"]["<32768"]["positions"], 1)
        self.assertIsNotNone(s["ppl_ref"])

    def test_empty(self):
        s = V.summarize([], [])
        self.assertEqual(s["positions"], 0)
        self.assertIsNone(s["kl_mean"])
        self.assertIsNone(s["ppl"])
        self.assertEqual(s["by_bucket"], {})


class Arms(unittest.TestCase):
    def test_override_replaces_in_place(self):
        args = ["--pack", "p", "--kv", "int8", "--max-context", "1048576"]
        out = V.override_args(args, {"--kv": "fp16", "--pcie-frac": "1"})
        self.assertEqual(out.count("--kv"), 1)
        self.assertEqual(out[out.index("--kv") + 1], "fp16")
        self.assertEqual(out[out.index("--pcie-frac") + 1], "1")
        self.assertNotIn("int8", out)

    def test_arms_qfn_covers_the_plan_suspects(self):
        names = {x["name"] for x in V.ARMS["qfn"]}
        for need in ("kv-fp16", "cpu-off", "qsa-dense", "select-sm75", "select-simt", "compat-bf16"):
            self.assertIn(need, names)
        dense = next(x for x in V.ARMS["qfn"] if x["name"] == "qsa-dense")
        self.assertIn("no_switch", dense)              # the dense-selection suspect HAS an honest no-switch note
        self.assertIn("args", next(x for x in V.ARMS["qfn"] if x["name"] == "kv-fp16"))

    def test_arms_for_selection(self):
        sel = V.arms_for("qfn", "kv-fp16,cpu-off")
        self.assertEqual([x["name"] for x in sel], ["kv-fp16", "cpu-off"])
        with self.assertRaises(SystemExit):
            V.arms_for("qfn", "kv-nope")
        self.assertEqual(V.arms_for("mm3", "all"), [])


class ScorePrompt(unittest.TestCase):
    def test_coverage_floor(self):
        good = [math.log(p) for p in (0.5, 0.3, 0.15, 1e-45, 1e-45)]     # top-3 ids carry 0.95 of it
        flat = [math.log(1.0 / 16)] * 16                                  # only 3/16 inside any top-3
        top = [(0, -0.3), (1, -1.3), (2, -2.3)]
        rows = {5: (0, -0.3, top), 6: (1, -0.3, top)}
        kept = V.score_prompt([flat, good], 5, rows, min_cov=0.5)         # row pos -> ref index pos-shift
        self.assertEqual([r["pos"] for r in kept], [6])                   # pos 5 hit the flat row: dropped
        kept_all = V.score_prompt([flat, good], 5, rows, min_cov=0.0)
        self.assertEqual([r["pos"] for r in kept_all], [5, 6])


class FakeTok:
    """A character-level stand-in for the pack tokenizer: one id per character, the two chat markers as
    single control ids when parse_special is set - enough to pin text_ids without a model install."""

    def encode(self, text, parse_special=False):
        ids, i = [], 0
        while i < len(text):
            if parse_special and text.startswith("<|im_start|>", i):
                ids.append(248045); i += 13
            elif parse_special and text.startswith("<|im_end|>", i):
                ids.append(248046); i += 10
            else:
                ids.append(ord(text[i])); i += 1
        return ids


class BuildPlumbing(unittest.TestCase):
    """The pure pieces of build: fixed_set_sources assembles the fixed corpus marker-free (the server.py
    slice used to carry its own IM_END/IMAGE_PAD/VISION_START constants and tripped the guard), cut_parts
    mirrors kl.py's engine rule, scored_rows is the windowed span minus the last token, and text_ids'
    marker guard fires on a cut that lands on a marker."""

    def test_fixed_sources_stay_marker_free(self):
        bodies, code, docs, chat = V.fixed_set_sources(1)
        for src in (bodies, code, docs):               # the build's own guard, wired to a test this time
            self.assertNotIn("<|", src)
        self.assertIn(V.IM_START_TXT, chat)            # the template's markers ride in the render only
        self.assertIn(V.IM_END_TXT, chat)

    def test_text_ids_shape(self):
        tok = FakeTok()
        text = "hello world, plain text here. " * 20
        ids, head = V.text_ids(tok, text, 100, 50)
        self.assertEqual(ids[0], V.IM_START)
        self.assertEqual(ids.count(V.IM_START), 2)          # the template's two, none from the text
        self.assertEqual(ids.count(V.IM_END), 1)
        self.assertEqual(ids[-50:], tok.encode(text[100:150]))   # the scored tail is the text past the head
        self.assertEqual(head, 100)

    def test_text_ids_guard_only_for_the_tail(self):
        # the template's own chat markers sit in the head BY DESIGN (build renders them there; cuts'
        # turn_at is the last im_start, root stays unset below root) - only a marker in the scored tail
        # moves the turn boundary, and only that case raises (blocker 2: the guard used to fire on every
        # prompt because it also checked the head, which always carries the rendered chat)
        tok = FakeTok()
        text = "<|im_start|>user\nhello<|im_end|>\n" + "answer body words here. " * 30
        ids, head = V.text_ids(tok, text, 20, 50)           # both markers inside head_tokens=20: fine
        self.assertEqual(head, 20)
        self.assertEqual(ids.count(V.IM_START), 3)          # the template's two + the chat's one, none in tail
        self.assertEqual(ids.count(V.IM_END), 2)
        self.assertEqual(ids[-50:], tok.encode(text, True)[20:70])   # the scored tail: the body past the head
        bad = "x" * 30 + "<|im_start|>" + "y" * 100         # the marker at token 30 lands inside tail ids[12:32]
        with self.assertRaises(SystemExit):
            V.text_ids(tok, bad, 12, 20)

    def test_cut_parts_and_scored_rows(self):
        # an extra im_start at token 3 (the rendered chat's own, in the head): kl.py's cuts tolerates it -
        # the first marker after 0 is below root, so root_at stays -1 and the split is unchanged
        ids = [248045, 5, 5, 248045] + [5] * 2997 + [248046, 5, 248045] + [6] * 7 + [9] * 1024
        parts = V.cut_parts(ids, 1032)
        self.assertEqual(parts[-1][2], True)             # the tail part goes through the windows
        self.assertEqual(parts[-1][1], len(ids) - 1)     # the engine drops the last token
        rows = V.scored_rows(parts)
        self.assertEqual(rows[-1], len(ids) - 2)
        self.assertEqual(len(rows), parts[-1][1] - parts[-1][0])
        self.assertEqual(len(parts), 2)                  # only the turn boundary and the end split it

    def test_set_shape_matches_kl_reader_expectations(self):
        # a hand-built set.json of build's shape (no tokenizer here): the keys kl.py's cmd_run reads
        s = {"short_read": 1032, "topk": 64, "prompts": [
            {"name": "x", "ids": [1, 2, 3], "turn_at": 1, "scored": 2}]}
        d = json.loads(json.dumps(s))
        self.assertEqual(set(d["prompts"][0]), {"name", "ids", "turn_at", "scored"})


class BuildWired(unittest.TestCase):
    """cmd_build end to end with a fake tokenizer in place of the pack one (TOK_DIR and the
    strata_tokenizer import patched, both restored after): build used to refuse its own source set
    (blocker 1) and text_ids used to raise on the chat markers build renders by design (blocker 2),
    so no set.json ever came out - only a wired run proves the pipeline reaches the write."""

    def test_build_writes_a_set(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tokdir = SCRATCH / "fake-tok"
        tokdir.mkdir(parents=True, exist_ok=True)
        (tokdir / "vocab.json").write_text(json.dumps({"a": 0, "b": 1}), encoding="utf-8")
        (tokdir / "merges.txt").write_text("a b", encoding="utf-8")
        (tokdir / "token_type.json").write_text("[0, 0]", encoding="utf-8")
        fake = types.ModuleType("strata_tokenizer")
        fake.Tokenizer = lambda *args, **kw: FakeTok()
        real_st = sys.modules.get("strata_tokenizer")
        real_dir = V.TOK_DIR
        ns = types.SimpleNamespace(out=str(SCRATCH / "build-wired"), tail=V.TAIL, ctx_small=2304,
                                   ctx_big=16896, chat_turns=1)
        try:
            sys.modules["strata_tokenizer"] = fake
            V.TOK_DIR = str(tokdir)
            rc = V.cmd_build(ns)
        finally:
            V.TOK_DIR = real_dir
            if real_st is not None:
                sys.modules["strata_tokenizer"] = real_st
            else:
                sys.modules.pop("strata_tokenizer", None)
        self.assertEqual(rc, 0)                       # both blockers used to stop build here
        setp = json.loads((SCRATCH / "build-wired" / "set.json").read_text(encoding="utf-8"))
        self.assertEqual([p["name"] for p in setp["prompts"]], ["chat-code-2k", "chat-code-16k"])
        self.assertTrue((SCRATCH / "build-wired" / "texts" / "chat-code-2k.txt").exists())
        for p in setp["prompts"]:
            self.assertGreater(p["scored"], 0)
            self.assertEqual(p["ids"][p["turn_at"]], V.IM_START)        # the turn boundary is the template's
            self.assertEqual(p["ids"][p["turn_at"] + 1:].count(V.IM_START), 0)   # none in the scored tail


if __name__ == "__main__":
    SCRATCH.mkdir(parents=True, exist_ok=True)
    unittest.main(verbosity=2)
