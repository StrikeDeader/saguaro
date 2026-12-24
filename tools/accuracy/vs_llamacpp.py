#!/usr/bin/env python3
"""tools/accuracy/vs_llamacpp.py - Saguaro's next-token distributions against llama.cpp's, teacher-forced,
and where the difference comes from.  Tooling only: every mode works without a GPU (`build`, `ref` and
`ref-vs` as plain prints, `compare`, `run --dry-run`, `attribution --dry-run`); the modes that load a model
(`ref --exec`, `ref-vs --exec`, `run`) are the manager's, on his cards, exactly like tools/qfn/kl.py's `run`.

GitHub #1 (ref/issue1-quality.md) measured on 2x P40: teacher-forced chat text, Saguaro's top-64 logprobs
(SAGUARO_LOGPOS / SAGUARO_LOGPOS_TOPK=64, one GPU) against llama.cpp's full-vocabulary logits: Saguaro Q8_0 KLD
0.018 / 94.6 % same top token against the llama.cpp Q8_0 reference (PPL 3.245); llama.cpp Q4_K_M 0.069 / 88.8 %;
Saguaro Q4_K_M 0.084 / 88.0 %.  This tool reproduces that measurement on our own texts and quants, and adds an
ATTRIBUTION mode: one Saguaro run per suspect switch (K/V int8 vs FP16, QSA selection, the CPU expert lane, the
hi/lo FP16 selection scores vs the FP32 kernel, the GGUF as-is vs the --compat-bf16 repack), each against the
same llama.cpp reference, so a table says which switch moves the KL and by how much.

The method (tools/card_tests/ds4_w4a8_kl.py documents the bucket trick, tools/qfn/kl.py the harness):

  build        the fixed text set, CPU and repo-local: rendered chat + code prompts of ~2K and ~16K tokens;
               the token ids come from the pack tokenizer (the same BPE the GGUF carries), so the .txt files
               handed to llama.cpp and the ids handed to the engine are the same characters tokenized the same
               way, and compare verifies the two id sequences really do agree position by position;
  ref          the llama-perplexity run that puts every text file through llama.cpp teacher-forced and saves
               the reference logits (`--kl-divergence-base out.bin`: the base run dumps the per-position
               next-token logits there).  Prints the commands by default - the plan's dry run - and with
               --exec runs them (a card: the manager) and parses the PPL / KLD lines out of stdout into meta.json;
  ref-vs       the same llama.cpp tool scoring one quant against those saved logits (--kl-divergence
               --kl-divergence-base): the method behind the llama.cpp-Q4_K_M row of the issue's table;
  run          one Saguaro arm over the same ids through tools/qfn/kl.py's runner (GEN of every prompt,
               SAGUARO_LOGPOS top-64 over the scored tail, SAGUARO_DUMP_FIRST_LOGITS per prompt);
  compare      ref logits vs each run dir: mean KL per scored position over the buckets both sides can see -
               Saguaro's top-64 tokens keep their own bucket, everything else falls into one "rest" bucket
               (the ds4_w4a8_kl.py coarsening: never negative, a lower bound on the true KL) - the same-top-1
               percentage, both sides' NLL, and all of it per position bucket so a context-length effect
               shows; prints the alignment it chose and the top-64 coverage;
  attribution  one `run` per suspect switch against one reference, then one `compare` over all arms.

The suspect switches and their names in engines/qfn: --kv / --pcie-frac / --pool-workers / SAGUARO_SELECT_SM75
and the glm/ds4 hooks are in docs/SETTINGS.md's Qwen3.8-Flash-Next tables, but SAGUARO_SELECT_SIMT,
SAGUARO_SELECT_OLD, SAGUARO_GDN_CHUNKED(_SM75) and SAGUARO_KV_ROT / SAGUARO_KV_INT8_ROT are engine env vars
that live only in the sources - each arm's "why" cites the file:line, not SETTINGS.md (review Medium 5).
A suspect with no engine switch (QSA selection forced dense exists only in the offline qsa_parity --qsa-dense
harness) is said so in the table instead of run.  QFN first; --arch glm / ds4 / mm3 are hooks whose ARMS
tables carry the settings those engines do document, unverified here.

Alignment: the engine's logpos lines carry each row's target token id; the reference .bin carries rows in
llama.cpp's token order without ids.  compare finds the constant offset between the two position axes (the
BOS and any leading special-token difference) by trying every offset in a window and taking the one whose
reference argmax agrees most with Saguaro's top-1 - and it then PROVES the match on the rows it can see
(Saguaro's top-64 must carry most of each matched reference row's probability mass), refusing to score a
misalignment.  --ref-offset pins the shift when the auto pick says NO.

Run: /opt/llm/saguaro/.venv/bin/python tools/accuracy/vs_llamacpp.py --help    (or a subcommand's --help)
The pure functions (kl_ref_topk, row_stats, align, read_ref_logits, summarize, ARMS) are
unit-tested by tools/accuracy/test_vs_llamacpp.py on synthetic logits - CPU, no model, no card.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import types

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
QFN_TOOLS = ROOT / "engines" / "qfn" / "tools"
for p in (str(ROOT / "tools" / "qfn"), str(QFN_TOOLS)):
    if p not in sys.path:
        sys.path.insert(0, p)
import kl as QK  # noqa: E402  tools/qfn/kl.py: the engine runner (cmd_run), the logpos reader, the cut rule

TOPK = QK.TOPK                      # 64, the same top-K GitHub #1 measured with
TAIL = QK.TAIL                      # scored tail per prompt (tokens), the same 1k kl.py scores
IM_START, IM_END = QK.IM_START, QK.IM_END
TOK_DIR = os.environ.get("QFN_TOKENIZER", QK.TOK_DIR)   # the pack tokenizer (vocab/merges/token_type jsons)
LLAMA_BIN = "/data/llm/llama.cpp-latest/build/bin"      # the llama.cpp checkout of the plan; --llama-bin to move

# position buckets the report summarizes by, so a context-length effect shows as a column, not a hunch
POS_BUCKETS = (512, 2048, 8192, 16384, 32768, 131072)

# ------------------------------------------------------------------ the attribution arms (QFN first)
# One Saguaro run per suspect of GitHub #1; args go through override_args (an arm's value replaces the
# config's own flag), env through the config's "env" (the engine's environment).  Docs: --kv / --pcie-frac /
# --pool-workers / SAGUARO_SELECT_SM75 and the glm/ds4 hooks are in docs/SETTINGS.md's Qwen3.8-Flash-Next
# tables; SAGUARO_SELECT_SIMT / _SELECT_OLD / _GDN_CHUNKED(_SM75) / _KV_ROT are engine-source-only and each
# arm's "why" cites the file:line.  "no_switch" arms print their reason instead of a command; "repack" arms
# print a tools/iq_pack.py step and run the engine with --pack replaced by the repacked folder.
ARMS = {
    "qfn": [
        {"name": "kv-fp16", "args": {"--kv": "fp16"},
         "why": "suspect 1, the exact side: the K/V cache in FP16 instead of the setup's int8 "
                "(--kv is in docs/SETTINGS.md; SAGUARO_KV_ROT / SAGUARO_KV_INT8_ROT - generate.cpp:3775/4330, "
                "not in SETTINGS.md - only touch the rotation, not the cache precision)"},
        {"name": "kv-q4_0", "args": {"--kv": "q4_0"},
         "why": "suspect 1, the low side: both K and V rotated 4-bit (a switch the setup's int8 config never shows)"},
        {"name": "cpu-off", "args": {"--pcie-frac": "1"},
         "why": "suspect 3: the CPU expert lane OFF - every RAM-tier expert computed on the GPU over PCIe "
                "instead of on the CPU pool (base = the pinned --pcie-frac 0, the CPU lane ON; the pool itself "
                "has no off switch, --pool-workers 0 means 'all physical cores')"},
        {"name": "select-sm75", "env": {"SAGUARO_SELECT_SM75": "1"},
         "why": "suspect 4, hi/lo FP16: the sparse-attention block scores on FP16 tensor cores with hi/lo "
                "splits (sm_75+; changes the selected cells) - base already runs it on the sm_75 stack"},
        {"name": "select-simt", "env": {"SAGUARO_SELECT_SIMT": "1"},
         "why": "suspect 4, the FP32 path: the same block scores in the FP32 tiled kernel (PR #2071 measured "
                "mean KL ~0.01 across this switch), i.e. the FP32 path of the hi/lo attention scores exists.  "
                "SAGUARO_SELECT_SIMT is an engine env var (qsa_select.cu:2075, =2 at :2121), not in SETTINGS.md"},
        {"name": "select-old", "env": {"SAGUARO_SELECT_OLD": "1"},
         "why": "suspect 4, the pre-tensor-core warp selection kernel (cards without the TC path).  "
                "SAGUARO_SELECT_OLD is an engine env var (prefill.cpp:4062), not in SETTINGS.md"},
        {"name": "gdn-chunked", "env": {"SAGUARO_GDN_CHUNKED": "1"},
         "why": "suspect 4, the GatedDeltaNet recurrence in WY chunks (different bits than the serial FP32 "
                "recurrence the prompt path uses by default).  SAGUARO_GDN_CHUNKED is an engine env var "
                "(prefill/kernels.cu:879/2770), not in SETTINGS.md"},
        {"name": "gdn-hilo", "env": {"SAGUARO_GDN_CHUNKED_SM75": "1"},
         "why": "suspect 4, hi/lo on the GDN recurrence: the chunks on FP16 tensor cores with hi/lo splits "
                "on sm_75+ (SAGUARO_GDN_CHUNKED is implied).  SAGUARO_GDN_CHUNKED_SM75 is an engine env var "
                "(prefill/kernels.cu:2771), not in SETTINGS.md"},
        {"name": "compat-bf16", "repack": {"compat_bf16": True},
         "why": "suspect 5: the GGUF repacked with tools/iq_pack.py --compat-bf16 (the small router / GDN / "
                "QSA / PLE projections the engine reads as BF16 rounded to BF16; experts, attention "
                "projections, embeddings and the PLE table unchanged).  Runs against the llama.cpp reference "
                "made from the SAME GGUF, so the repack's rounding is the only delta - a third llama.cpp "
                "reference from the repacked file is not a thing (llama.cpp reads the GGUF, not the pack)"},
        {"name": "compat-asis", "repack": {"compat_bf16": False},
         "why": "suspect 5's base: the same repack step WITHOUT --compat-bf16, so repack-vs-repack isolates "
                "the rounding (on Strata's own packs these projections are BF16 already and both arms answer "
                "the same tokens - the test says exactly that when it sees it)"},
        {"name": "qsa-dense", "no_switch":
            "no engine switch forces the QSA selection dense: the indexer's cell list is baked into the "
            "prompt path and the verify path; only the offline harness engines/qfn/src/kernels/qsa_parity.cpp "
            "--qsa-dense swaps the selection for every cell (it prints cell agreement, not a KL).  Closest "
            "runtime switches, which change WHICH cells the selection keeps but never attend dense: "
            "SAGUARO_SELECT_OLD / SAGUARO_SELECT_SM75 / SAGUARO_SELECT_SIMT (the arms above)."},
    ],
    # hooks for the families the plan says to leave ready: documented switches only, UNVERIFIED for these
    # engines (never run here); an arm with no name under "why" would not be added - extend on the card day.
    "glm": [
        {"name": "kv-int8", "env": {"SAGUARO_GLM_KV_INT8": "1"},
         "why": "hook: the GLM attention's latent cache in INT8 vs FP16 (docs/SETTINGS.md); `--kv int8` in the "
                "config's args is the same switch"},
        {"name": "cpu-lane-off", "env": {"SAGUARO_GLM_CPU_LANE": "0"},
         "why": "hook: the GLM CPU lane off, RAM-tier experts over PCIe on the GPU instead (docs/SETTINGS.md)"},
    ],
    "ds4": [
        {"name": "mxfp4-fp8", "env": {"SAGUARO_DS4_MXFP4_WMMA_FP8": "2"},
         "why": "hook: the DeepSeek prompt experts on AMD's FP8 matrix cores (upstream #1243); "
                "tools/card_tests/ds4_w4a8_kl.{py,sh} is that engine's own KL harness for it"},
    ],
    "mm3": [],   # no documented answer-changing precision switch found in docs/SETTINGS.md for MiniMax-M3.1
}


# ------------------------------------------------------------------ math (unit-tested on synthetic logits)
def log_softmax(x: list[float]) -> list[float]:
    m = max(x)
    lse = m + math.log(sum(math.exp(v - m) for v in x))
    return [v - lse for v in x]


def kl_ref_topk(ref_logp: list[float], top: list[tuple[int, float]]) -> tuple[float, float] | None:
    """KL(ref || Saguaro) over the buckets both sides can see: every token of Saguaro's top-K keeps its own
    bucket (the reference reads its own probability there), everything the top-K does not list falls into one
    "rest" bucket.  A coarsening of the true partition, so - exactly like ds4_w4a8_kl.py's kl_rows - it can
    never go negative and it is a lower bound on the true KL (the tail's own differences are lumped away).
    Returns (kl, covered); covered = the reference's own mass inside the top-K ids, reported so the
    bound's tightness is visible.  None when the row has nothing to compare."""
    if not top or not ref_logp:
        return None
    ids = [t for t, _ in top]
    if len(ids) != len(set(ids)):
        return None
    if not any(0 <= t < len(ref_logp) for t in ids):
        return None                                  # no bucket of this row exists in the reference vocabulary
    covered = sum(math.exp(ref_logp[t]) for t in ids if 0 <= t < len(ref_logp))
    rest_r = max(0.0, 1.0 - covered)
    rest_s = max(0.0, 1.0 - sum(math.exp(max(lp, -100.0)) for _, lp in top))
    kl = 0.0
    for t, lp_s in top:
        if not (0 <= t < len(ref_logp)):
            continue
        p, q = math.exp(ref_logp[t]), math.exp(max(lp_s, -100.0))
        if p > 0.0 and q > 0.0:
            kl += p * math.log(p / q)
    if rest_r > 0.0 and rest_s > 0.0:
        kl += rest_r * math.log(rest_r / rest_s)
    return max(0.0, kl), covered


def row_stats(ref_logp: list[float], target: int, top: list[tuple[int, float]],
              sag_logp: float | None = None) -> dict | None:
    """One scored position against one reference row: kl (the bucket coarsening above), same_top1 (the
    reference's full-vocab argmax vs Saguaro's top-1), nll_ref / nll_sag (both sides' -log p of the SAME
    target token - Saguaro's from its logpos row's own column, its full-vocabulary value, not top-K
    restricted, so the two NLLs are comparable), covered, top1_ref, top1_sag, rest_ref (the reference's mass
    the top-K cannot see) and sag_top_logps (the top row's logps, for the confident-position split).
    None when the row cannot be scored."""
    st = kl_ref_topk(ref_logp, top)
    if st is None:
        return None
    kl, covered = st
    return {"kl": kl, "covered": covered, "rest_ref": max(0.0, 1.0 - covered),
            "same_top1": 1 if max(range(len(ref_logp)), key=ref_logp.__getitem__) == top[0][0] else 0,
            "nll_ref": -ref_logp[target] if 0 <= target < len(ref_logp) else None,
            "nll_sag": -sag_logp if sag_logp is not None else None,
            "sag_top_logps": [lp for _, lp in top],
            "top1_ref": max(range(len(ref_logp)), key=ref_logp.__getitem__), "top1_sag": top[0][0]}


def pos_bucket(pos: int, edges=POS_BUCKETS) -> str:
    for hi in edges:
        if pos < hi:
            return f"<{hi}"
    return f">={edges[-1]}"


def align(ref_top1: list[int], sag_rows: dict[int, tuple[int, float, list[tuple[int, float]]]],
          window: int = 16) -> tuple[int, float, int, int]:
    """The constant shift between the two position axes.  A logpos row at position pos carries the target id
    ids[pos+1], so it is the distribution over vocabulary AFTER the token at pos; llama.cpp's row j is the
    same thing after its token (j + shift) for one constant shift (BOS and any leading special-token handling
    that differs).  The shift is scored by agreement of the reference argmax with Saguaro's top-1 over the
    rows both cover, ties toward the smallest |shift|.  Returns (shift, agree fraction, rows tried, best hits)."""
    if not ref_top1 or not sag_rows:
        return 0, 0.0, 0, 0
    # a shift s aligns sag pos with ref row j = pos - s, valid for 0 <= j < len(ref_top1); the largest
    # feasible s is therefore max(pos) (j = 0 for the last row), not max(pos) - 1 (nit 9 off-by-one).
    lo = min(sag_rows) - len(ref_top1) + 1
    hi = max(sag_rows)
    lo, hi = max(lo, -window), min(hi, window)
    best, hits_best, tried = 0, -1, 0
    for s in range(lo, hi + 1):
        hits = n = 0
        for pos, (_t, _lp, top) in sag_rows.items():
            j = pos - s
            if 0 <= j < len(ref_top1):
                n += 1
                hits += ref_top1[j] == top[0][0]
        if n and (hits > hits_best or (hits == hits_best and abs(s) < abs(best))):
            best, hits_best, tried = s, hits, max(tried, n)
    return best, (hits_best / tried if tried else 0.0), tried, max(hits_best, 0)


def means(per_row: list[dict]) -> dict:
    """One line's worth of means over scored positions (None-safe: a row without an NLL simply is not counted)."""
    n = len(per_row)
    same = sum(r["same_top1"] for r in per_row)
    conf = [r for r in per_row if len(r["sag_top_logps"]) >= 2
            and r["sag_top_logps"][0] - r["sag_top_logps"][1] >= QK.RULE["conf_gap"]]
    conf_same = sum(r["same_top1"] for r in conf)
    nll_r = [r["nll_ref"] for r in per_row if r["nll_ref"] is not None]
    nll_s = [r["nll_sag"] for r in per_row if r["nll_sag"] is not None]
    kls = sorted(r["kl"] for r in per_row)
    return {"positions": n,
            "kl_mean": sum(kls) / n if n else None,
            "kl_p99": kls[int(0.99 * (len(kls) - 1))] if kls else None,
            "kl_max": kls[-1] if kls else None,
            "same_top1_pct": 100.0 * same / n if n else None,
            "conf": len(conf), "conf_top1_pct": 100.0 * conf_same / len(conf) if conf else None,
            "nll_ref": sum(nll_r) / len(nll_r) if nll_r else None,
            "nll_sag": sum(nll_s) / len(nll_s) if nll_s else None,
            "ppl_ref": math.exp(sum(nll_r) / len(nll_r)) if nll_r else None,
            "ppl": math.exp(sum(nll_s) / len(nll_s)) if nll_s else None,
            "covered_mean": sum(r["covered"] for r in per_row) / n if n else None,
            "rest_ref_mean": sum(r["rest_ref"] for r in per_row) / n if n else None}


def summarize(per_row: list[dict], positions: list[int]) -> dict:
    """means() over the positions plus the same means per position bucket, so a context-length effect shows
    as a column instead of a hunch (the buckets are POS_BUCKETS over the SAGUARO position axis)."""
    out = means(per_row)
    bys = {}
    for r, p in zip(per_row, positions):
        bys.setdefault(pos_bucket(p), []).append(r)
    out["by_bucket"] = {b: means(rows) for b, rows in sorted(bys.items())}
    return out


# ------------------------------------------------------------------ set building (CPU; the pack tokenizer reads files)
def tok_encode(tok, s: str, specials: bool = False) -> list[int]:
    return list(tok.encode(s, parse_special=specials))


def text_ids(tok, text: str, head_tokens: int, tail_tokens: int) -> tuple[list[int], int]:
    """The rendered chat prompt of one text and its token ids, kl.py's doc_prompt shape:
    [im_start] user\n[title] Continue ... head [im_end] \\n [im_start] assistant\n<think>... tail
    - the tail (tail_tokens of the text past head_tokens) is what the windows score, the head is read batched.
    Markers in the HEAD are by design: build renders the chat with the template's literal markers, and
    kl.py's cuts tolerates extra im_start ids below root (its turn_at is the LAST one, which stays this
    prompt's assistant header).  Raises when the scored TAIL carries a marker: that id would become
    turn_at and move the windowed part's start into the tail (the split check in cmd_build then refuses)."""
    ids = tok_encode(tok, text, specials=True)      # the rendered markers become single control ids, as llama.cpp's
    if len(ids) < head_tokens + tail_tokens + 64:
        head_tokens = max(len(ids) - tail_tokens, 1)
    ask = tok_encode(tok, f"user\nContinue the following text exactly from where it stops.\n\n")
    hdr = tok_encode(tok, "assistant\n<think>\n\n</think>\n\n", specials=True)
    body_head, tail = ids[:head_tokens], ids[head_tokens:head_tokens + tail_tokens]
    if {IM_START, IM_END} & set(tail):              # a marker in the scored tail would move the turn boundary
        raise SystemExit("vs_llamacpp: the scored tail carries a chat marker - raise the context so the head "
                         "cut passes the chat part, or trim the text")
    full = ([IM_START] + ask + body_head + [IM_END] + tok_encode(tok, "\n") + [IM_START] + hdr + tail)
    return full, head_tokens


def cut_parts(ids: list[int], short_read: int, root=2048) -> list[tuple[int, int, bool]]:
    return QK.cuts(ids, short_read, root)   # the engine's own split rule, verbatim from kl.py


def scored_rows(parts: list[tuple[int, int, bool]]) -> list[int]:
    """The positions one GEN produces logpos lines for: every windowed part, dropping the request's last
    token (the engine never scores the token nothing predicts)."""
    rows = []
    for a, b, win in parts:
        if win:
            rows.extend(range(a, b))
    return rows


IM_START_TXT, IM_END_TXT = "<|im_start|>", "<|im_end|>"


def fixed_set_sources(rep: int) -> tuple[str, str, str, str]:
    """build's fixed set as raw text: (chat bodies, code, docs, rendered chat).  The chat is a fixed
    conversation rendered through the template's literal <|...|> markers (build encodes that render with
    specials=True, so the template's markers become the control ids the engine's split rule counts) and
    repeated rep times; plain <think> prose, no marker inside the model-visible bodies.  The three
    guard-checked sources - bodies, code, docs - must never carry a "<|" of their own.  The serve/server.py
    slice skips its 283-285 (the IM_END / IMAGE_PAD / VISION_START constants: those lines are markers)."""

    def rd(rel, lo=1, hi=None):
        return QK.lines(str(ROOT / rel), lo, hi)

    chat_turns = [
        ("system", "You are Saguaro, a coding assistant running inside the user's inference-engine repository. "
                   "Answer briefly, in prose, with file paths where they help."),
        ("user", "Where do the teacher-forced log-probabilities the quant yardstick reads come from, and which "
                 "switch decides the K/V cache's precision?"),
        ("assistant", "<think>\nThe verify windows write the logpos lines; the setup writes the K/V format into "
                      "the config, and the docs table names every switch. I should answer from the settings page.\n"
                      "</think>\n\nThe engine writes one logpos line per scored window row after a read "
                      "(verify.cpp, SAGUARO_LOGPOS); the K/V's precision is the engine argument --kv - int8, "
                      "fp16, k8v4 or q4_0 - which the setup writes into the config, and any of them rounds the "
                      "attention differently than FP16. The sparse-attention selection is a separate story: it "
                      "runs on FP16 tensor cores with hi/lo splits on sm_75 and on an FP32 tiled kernel "
                      "otherwise, and which kernel it uses changes which cells a query keeps."),
    ]
    bodies = "\n".join(b for _, b in chat_turns)
    chat = "".join(f"{IM_START_TXT}{role}\n{body}{IM_END_TXT}\n" for role, body in chat_turns) * max(1, rep)
    code = (rd("engines/qfn/src/core/verify.cpp", 1, 420) + "\n"
            + rd("engines/qfn/src/prefill/prefill.cpp", 4040, 4135) + "\n"
            + rd("engines/qfn/src/kernels/cuda/qsa_select.cu", 1700, 1800) + "\n"
            + rd("serve/server.py", 1, 282) + rd("serve/server.py", 286, 320))
    docs = rd("docs/SETTINGS.md", 2187, 2400)
    code, docs = code.replace("<|", "< |"), docs.replace("<|", "< |")   # (repo files change: keep them marker-free)
    return bodies, code, docs, chat


def cmd_build(a) -> int:
    """The fixed text set: repo-local chat + code rendered through the chat template's literal markers, the
    ids from the pack tokenizer, ~2K and ~16K prompts.  CPU; needs the pack's tokenizer files."""
    sys.path.insert(0, str(QFN_TOOLS))
    import strata_tokenizer as ST  # noqa: E402
    tp = pathlib.Path(TOK_DIR)
    try:
        vocab = json.loads((tp / "vocab.json").read_text(encoding="utf-8"))
    except OSError as e:
        print(f"vs_llamacpp: no tokenizer at {tp} ({e}): run build on a box that has the pack installed, "
              f"or point QFN_TOKENIZER at its tokenizer folder", file=sys.stderr)
        return 1
    toks = [None] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t
    tok = ST.Tokenizer(toks, (tp / "merges.txt").read_text(encoding="utf-8").split("\n"),
                       json.loads((tp / "token_type.json").read_text()))

    bodies, code, docs, chat = fixed_set_sources(a.chat_turns)
    for src_name, src in (("chat bodies", bodies), ("code", code), ("docs", docs)):
        if "<|" in src:
            print(f"vs_llamacpp: the {src_name} carry a special-token marker; the split rule counts "
                  f"im_start ids only - trim the source", file=sys.stderr)
            return 1
    out = pathlib.Path(a.out)
    (out / "texts").mkdir(parents=True, exist_ok=True)
    # the windowed part is the assistant header PLUS the text tail (text_ids puts [im_start] hdr tail after
    # the turn boundary), so a fixed short_read = tail + 8 is too small for any tokenizer whose header is
    # more than a few tokens and the split check refuses every prompt.  Derive it from the largest actual
    # windowed span instead - kl.py's build does exactly this (its short_read = max span + 8).
    encoded = []
    for name, text, want in (("chat-code-2k", chat + "\n" + code, a.ctx_small),
                             ("chat-code-16k", chat + "\n" + docs + "\n" + code, a.ctx_big)):
        n_tok = len(tok_encode(tok, text, specials=True))
        head = max(want - a.tail, 1)
        if n_tok < head + a.tail + 64:      # the repo slice is shorter than the wanted context: take it as-is
            head = max(n_tok - a.tail, 1)
        ids, head_used = text_ids(tok, text, head, a.tail)
        encoded.append((name, text, ids, head_used))
    short_read = max(len(ids) - 1 - max(i for i in range(1, len(ids)) if ids[i] == IM_START)
                     for _, _, ids, _ in encoded) + 8
    prompts = []
    for name, text, ids, head_used in encoded:
        parts = cut_parts(ids, short_read)
        if any(w for _, _, w in parts[:-1]) or parts[-1][2] is not True:
            print(f"vs_llamacpp: {name}: the engine's split {parts} would not read the tail through the "
                  f"windows (short_read {short_read}) - raise --tail or the context", file=sys.stderr)
            return 1
        rows = scored_rows(parts)
        if not rows or rows[-1] != len(ids) - 2:
            print(f"vs_llamacpp: {name}: scored rows end at {rows[-1] if rows else '-'}, want "
                  f"{len(ids) - 2}", file=sys.stderr)
            return 1
        (out / "texts" / f"{name}.txt").write_text(text, encoding="utf-8")
        prompts.append({"name": name, "text": f"texts/{name}.txt", "ids": ids,
                        "turn_at": parts[-1][0], "scored": len(rows), "head": head_used})
        print(f"{name:14s} {len(ids):6d} tokens: batched head {parts[-1][0]:6d}, windows {len(rows)} (scored), "
              f"{head_used} head tokens of text")
    setp = {"short_read": short_read, "topk": TOPK, "tail": a.tail, "prompts": prompts,
            "tokenizer": str(tp), "note": "targets row pos = ids[pos+1]; the scored tail is the request's last "
                                          "windowed part; llama.cpp scores texts/*.txt as-is (add a BOS only "
                                          "inside the .bin - compare's alignment absorbs it)"}
    (out / "set.json").write_text(json.dumps(setp), encoding="utf-8")
    print(f"wrote {out}/set.json: {len(prompts)} prompts, "
          f"{sum(len(p['ids']) for p in prompts)} tokens, --short-read {short_read}")
    return 0


# ------------------------------------------------------------------ reading the two sides' rows
class RefRows:
    """A lazy view of one reference .bin (the review's High-3 OOM fix).  The rows stay a float32 memmap; a
    row's log-softmax is computed on demand - compare only ever scores the ~1k positions of the scored tail,
    so only those rows are touched - and the per-row argmax the alignment needs is one vectorised numpy pass
    (.top1).  The whole reference is never held as float64 + Python lists: at ~16.9K rows x ~248K vocab that
    was ~32 GB of float64 plus ~100 GB of PyFloats for a ~16 GB file, where ~1050 rows per prompt are used.
    Indexing (rows[j]) and len(rows) behave as before, so score_prompt / row_stats / the tests are unchanged."""

    def __init__(self, mm):
        self._mm = mm                 # a 2-D float32 memmap view, shape (n_rows, n_vocab)
        self._top1 = None

    def __len__(self) -> int:
        return self._mm.shape[0]

    def __getitem__(self, j):
        import numpy as np
        x = np.asarray(self._mm[j], dtype=np.float64)      # one row only (~2 MB at 248K vocab)
        x -= x.max()
        np.exp(x, out=x)
        x /= x.sum()
        np.log(np.maximum(x, 1e-300), out=x)
        return x.tolist()

    @property
    def top1(self) -> list[int]:
        """The reference's full-vocab argmax per row (== the log-softmax argmax), one chunked numpy pass -
        not the pure-Python max(range(len(r))) per row compare used to do for every row."""
        if self._top1 is None:
            import numpy as np
            n_rows, n_vocab = self._mm.shape
            out = np.empty(n_rows, dtype=np.int64)
            step = max(1, 2_000_000 // max(n_vocab, 1))    # ~2M floats (8 MB) per chunk
            for a in range(0, n_rows, step):
                out[a:a + step] = np.asarray(self._mm[a:a + step]).argmax(axis=1)
            self._top1 = out.tolist()
        return self._top1


def read_ref_logits(path, max_token_id: int = 0) -> tuple[RefRows, dict]:
    """llama-perplexity's KL-divergence base file: the header llama.cpp's perplexity.cpp writes (row count and
    n_vocab as u64 or u32, in both orders - sniffed from the first 16 bytes, reported) and n_rows x n_vocab
    little-endian float32 rows, one per scored token.  Returns (RefRows, {"n_rows", "n_vocab", "shape",
    "rows_flat"}): RefRows log-softmaxes a row only when it is scored (see its docstring).  rows_flat counts
    rows that are flat uniform over the whole vocabulary (top probability under 1.5/n_vocab: a padded
    position, nothing was really predicted there); the coverage floor in compare drops them from the scoring
    wherever one lands, the count keeps the index honest.  A file that is not a whole number of float32 words,
    or whose header cannot be sniffed, is refused with a clean SystemExit (no numpy view traceback).

    max_token_id is the largest token id the run produced (the set's ids, or a run's logpos ids): the
    reference vocabulary must exceed every one of them, so a header orientation whose vocab axis does not
    clear this floor cannot be the vocabulary.  That breaks the rows/vocab symmetry the size test alone
    leaves (review Medium 4); with no floor (0) an ambiguous header is refused rather than guessed."""
    import numpy as np
    import struct
    fsize = os.path.getsize(str(path))
    if fsize % 4:
        raise SystemExit(f"vs_llamacpp: {path}: {fsize} bytes is not a whole number of float32 words - a "
                         f"llama-perplexity base file is a small header then n_rows x n_vocab float32")
    n_floats = fsize // 4
    with open(str(path), "rb") as fh:
        head = fh.read(16)
    cands = []
    if len(head) >= 16:
        q0, q1 = struct.unpack("<QQ", head[:16])
        cands += [(q0, q1, "u64"), (q1, q0, "u64 swap")]
    if len(head) >= 8:
        i0, i1 = struct.unpack("<II", head[:8])
        cands += [(i0, i1, "u32"), (i1, i0, "u32 swap")]
    size_ok = []
    for a, v, s in cands:      # a = rows, v = vocab (or the swap of it); the data must fill the rest of the file
        if 1000 < v < 10_000_000 and 0 < a < 100_000_000 and a * v <= n_floats and (n_floats - a * v) < max(4 * v, 4096):
            size_ok.append((a, v, s))
    if not size_ok:
        raise SystemExit(f"vs_llamacpp: {path}: no logits header found in {n_floats} floats - a llama-perplexity "
                         f"base file should start with (n_rows, n_vocab) or (n_vocab, n_rows) as two integers "
                         f"(u64 or u32); if this build writes another header, say so in the report and extend "
                         f"the sniff here")
    # The size test is symmetric in rows/vocab: once BOTH dims clear the 1000 floor (any real run: rows
    # ~16K, vocab ~248K) (rows, vocab) and (vocab, rows) both fit and the file would be read transposed.
    # The run's token ids lower-bound the vocabulary (vocab > every id), so an orientation whose vocab axis
    # does not clear max_token_id cannot be the vocabulary - that breaks the tie.  If several still fit,
    # refuse loudly rather than guess (the old code took the first and silently transposed).
    fits: dict[tuple[int, int], str] = {}
    for a, v, s in size_ok:
        if v > max_token_id:
            fits.setdefault((a, v), s)
    if not fits:
        raise SystemExit(f"vs_llamacpp: {path}: no header orientation has a vocab over {max_token_id} (the run's "
                         f"largest token id) - the reference vocabulary would be smaller than a token the engine "
                         f"produced, so this is the wrong file or the wrong quant")
    if len(fits) > 1:
        desc = ", ".join(f"(rows={a}, vocab={v}, {s})" for (a, v), s in fits.items())
        raise SystemExit(f"vs_llamacpp: {path}: header is ambiguous - {desc} all fit the file size and the vocab "
                         f"floor (>{max_token_id}); the rows/vocab order cannot be told apart.  Report the file's "
                         f"true shape, or use a build that writes a self-describing header")
    (n_rows, n_vocab), shape = next(iter(fits.items()))
    off = 4 if shape.startswith("u64") else 2     # the header's own size in float32 words
    if n_floats < off + n_rows * n_vocab:         # a short file: score the rows it really holds
        n_rows = (n_floats - off) // n_vocab
    full = np.memmap(str(path), dtype="<f4", mode="r", shape=(n_floats,))   # lazy: pages fault in as touched
    mm = full[off:off + n_rows * n_vocab].reshape(n_rows, n_vocab)          # trailing floats past the rows ignored
    thr = 1.5 / n_vocab
    flat = 0
    step = max(1, 2_000_000 // max(n_vocab, 1))
    for a in range(0, n_rows, step):              # chunked: uniform rows are padded positions, nothing predicted
        c = np.asarray(mm[a:a + step], dtype=np.float64)
        c -= c.max(axis=1, keepdims=True)
        np.exp(c, out=c)
        c /= c.sum(axis=1, keepdims=True)
        flat += int((c.max(axis=1) < thr).sum())
    return RefRows(mm), {"n_rows": n_rows, "n_vocab": n_vocab, "shape": shape, "rows_flat": flat}


def set_max_token_id(setp) -> int:
    """The largest token id anywhere in the set's prompts - a lower bound on the reference vocabulary (the
    reference's vocab must exceed every id the engine can produce).  Passed to read_ref_logits as the floor
    that breaks the header's rows/vocab symmetry (review Medium 4).  0 when the set carries no ids."""
    return max((max(p["ids"]) for p in setp.get("prompts", []) if p.get("ids")), default=0)


# ------------------------------------------------------------------ the llama.cpp reference (the manager runs it on a card)
def ref_cmd_for(a, name, txt) -> list[str]:
    """One llama-perplexity base run: teacher-forced over the text file, next-token logits for every position
    saved to out/<name>.bin.  llama.cpp's perplexity takes its reference flow in one flag: the base run with
    --kl-divergence-base FILE dumps the per-position logits there, and a later --kl-divergence run against the
    same FILE scores a model against them (that later run is exactly how the llama.cpp-Q4_K_M arm of GitHub #1
    would be measured, from the same Q8_0 .bin).  A build that insists on --kl-divergence before it writes the
    file gets it via --kl-require."""
    cmd = [os.path.join(a.llama_bin, "llama-perplexity"), "-m", a.gguf, "-f", str(txt),
           "-c", str(a.ctx), "--chunks", str(a.chunks), "--temp", "0", "-ngl", str(a.ngl),
           "--kl-divergence-base", str(pathlib.Path(a.out) / f"{name}.bin")]
    if a.kl_require:
        cmd.append("--kl-divergence")
    return cmd + a.llama_arg


KLD_LINE = re.compile(r"KLD:\s*(-?[\d.]+)\s*nats?\s*/\s*token")
PPL_LINE = re.compile(r"PPL:\s*([\d.]+)")


def parse_ppl_stdout(text: str) -> dict:
    """The summary numbers llama-perplexity prints at the end (the issue's reference PPL 3.245 reads off the
    same kind of line).  Averages only if the build prints an average; the last average wins."""
    out = {}
    for line in text.splitlines():
        m = PPL_LINE.search(line)
        if m:
            out["ppl"] = float(m.group(1))            # the last PPL line wins: the average line comes last
        m = KLD_LINE.search(line)
        if m:
            out["kld_nats_per_token"] = float(m.group(1))
    return out


def cmd_ref(a) -> int:
    """Produce the reference logits for every text of the set: with --exec on a card (GPU: the manager's), by
    default only the commands, so the plan's dry run prints everything (ref-cmds is the same without meta)."""
    setp = json.loads((pathlib.Path(a.set) / "set.json").read_text(encoding="utf-8"))
    max_id = set_max_token_id(setp)        # vocab floor: breaks the header's rows/vocab symmetry (Medium 4)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"gguf": a.gguf, "llama_bin": a.llama_bin, "ctx": a.ctx, "chunks": a.chunks, "ngl": a.ngl,
            "kl_require": bool(a.kl_require), "files": {}}
    rc = 0
    for pr in setp["prompts"]:
        txt = pathlib.Path(a.set) / pr["text"]
        cmd = ref_cmd_for(a, pr["name"], txt)
        print(" ".join(map(str, cmd)))
        rec = {"cmd": [str(x) for x in cmd], "text": str(txt)}
        if a.exec:
            p = subprocess.run(cmd, capture_output=True, text=True)
            (out / f"{pr['name']}.ppl.log").write_text(p.stdout + "\n" + p.stderr, encoding="utf-8")
            rec.update(parse_ppl_stdout(p.stdout))
            rec["rc"] = p.returncode
            if p.returncode:
                print(f"vs_llamacpp: llama-perplexity failed on {pr['name']} (rc {p.returncode}): see "
                      f"{out}/{pr['name']}.ppl.log", file=sys.stderr)
                rc = 1
            else:
                binp = out / f"{pr['name']}.bin"
                rec["bin"] = str(binp)
                try:
                    _rows, hdr = read_ref_logits(binp, max_token_id=max_id)
                    rec["header"] = hdr
                    print(f"{pr['name']}: {hdr['n_rows']} rows x {hdr['n_vocab']} vocab ({hdr['shape']}), "
                          f"{hdr['rows_flat']} flat rows", flush=True)
                except SystemExit as e:
                    print(str(e), file=sys.stderr)
                    rc = 1
        meta["files"][pr["name"]] = rec
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if not a.exec:
        print("vs_llamacpp: printed only - rerun with --exec on the card box to produce the reference logits")
    return rc


def cmd_compare_shapes(a) -> int:
    """The llama.cpp-vs-llama.cpp row of GitHub #1's table: llama-perplexity itself scores a second quant
    against the saved Q8_0 logits (--kl-divergence --kl-divergence-base).  Prints the commands; --exec runs
    them on a card."""
    setp = json.loads((pathlib.Path(a.set) / "set.json").read_text(encoding="utf-8"))
    rc = 0
    for pr in setp["prompts"]:
        cmd = [os.path.join(a.llama_bin, "llama-perplexity"), "-m", a.gguf,
               "-f", str(pathlib.Path(a.set) / pr["text"]), "-c", str(a.ctx), "--chunks", str(a.chunks),
               "--temp", "0", "-ngl", str(a.ngl), "--kl-divergence",
               "--kl-divergence-base", str(pathlib.Path(a.ref_dir) / f"{pr['name']}.bin")]
        cmd += a.llama_arg          # nit 6: --llama-arg was accepted here but silently dropped
        print(" ".join(cmd))
        if a.exec:
            p = subprocess.run(cmd, capture_output=True, text=True)
            got = parse_ppl_stdout(p.stdout)
            print(f"{pr['name']}: {got}")
            rc = rc or p.returncode
    return rc


# ------------------------------------------------------------------ the Saguaro arms (kl.py's runner; GPUs: the manager)
def override_args(args: list[str], over: dict) -> list[str]:
    """An arm's engine arguments, applied in place: the value replaces the config's own flag's value where the
    flag is there (last copy would win in the engine's parser anyway, but one copy keeps the log honest), and
    is appended where it is not."""
    out = list(args)
    for flag, val in over.items():
        if flag in out:
            i = out.index(flag)
            if i + 1 < len(out) and not out[i + 1].startswith("--"):
                out[i + 1] = str(val)
            else:
                out.insert(i + 1, str(val))
        else:
            out += [flag, str(val)]
    return out


def pack_override(args: list[str], pack_dir) -> list[str]:
    """The repack arms run the same engine on the repacked folder: --pack points there (--native, if the
    config uses it, keeps naming the GGUF: the repack only re-rounds the small dense projections)."""
    return override_args(args, {"--pack": str(pack_dir)})


def arms_for(arch: str, names: str) -> list[dict]:
    if arch not in ARMS:
        raise SystemExit(f"vs_llamacpp: --arch {arch}: known: {', '.join(sorted(ARMS))}")
    arms = ARMS[arch]
    if names and names != "all":
        want = {n.strip() for n in names.split(",") if n.strip()}
        unknown = want - {x["name"] for x in arms}
        if unknown:
            raise SystemExit(f"vs_llamacpp: no {arch} arms named {', '.join(sorted(unknown))} "
                             f"(have: {', '.join(x['name'] for x in arms)})")
        arms = [x for x in arms if x["name"] in want]
    return arms


def run_arm(cfg_path: str, set_path: str, out_dir: str, arm: dict, dry: bool, env_extra: list) -> None:
    """One Saguaro arm over the whole set, through tools/qfn/kl.py's runner (READY wait, GEN of every prompt,
    logpos line-count check, meta.json).  The arm's engine args go in kl.py's trailing --arg list, AFTER its
    FIXED block: the engine's parser re-reads every flag it meets, so the last copy wins (generate.cpp's
    `else if (a == "--kv") o.kv = next(...)` loop) - an arm's --kv or --pcie-frac therefore beats both the
    config's own flag and FIXED's pinned one.  The arm's env goes in the config's "env" (kl.py applies it to
    the engine, and --env entries land last of all)."""
    cfg = json.loads(pathlib.Path(cfg_path).read_text(encoding="utf-8"))
    over = arm.get("args") or {}
    arg_pairs = [x for flag, val in over.items() for x in (flag, str(val))]
    env = dict(cfg.get("env") or {})
    env.update(arm.get("env") or {})
    if env:
        cfg["env"] = env
    if arm.get("repack") is not None:
        src = cfg.get("native_gguf")
        if not src:
            src = str(pathlib.Path(cfg.get("cwd") or ".") / "model.gguf")
        dst = pathlib.Path(out_dir) / "pack"
        cmd = [sys.executable, str(ROOT / "tools" / "iq_pack.py"), "--gguf", src, "--out", str(dst),
               "--skip-experts"]
        if arm["repack"].get("compat_bf16"):
            cmd.append("--compat-bf16")
        print("repack:", " ".join(cmd), flush=True)
        cfg["args"] = pack_override(cfg.get("args") or [], dst)
        pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)
        (pathlib.Path(out_dir) / "repack.cmd").write_text(" ".join(cmd) + "\n", encoding="utf-8")
        if not dry:
            p = subprocess.run(cmd)
            if p.returncode:
                raise SystemExit(f"vs_llamacpp: the {arm['name']} repack failed (rc {p.returncode}): see the "
                                 f"iq_pack line above (its --gguf wants the model's shard 1 - name it in the "
                                 f"config as \"native_gguf\" if this guess is wrong)")
    pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)
    set_file = pathlib.Path(set_path)
    if set_file.is_dir():
        set_file = set_file / "set.json"
    arm_cfg = pathlib.Path(out_dir) / "arm-config.json"
    arm_cfg.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    ns = types.SimpleNamespace(config=str(arm_cfg), set=str(set_file), out=out_dir, env=list(env_extra),
                               pid_file=None, dry_run=dry, only=None, greedy=0, greedy_only=False,
                               arg=list(arg_pairs))
    QK.cmd_run(ns)


def cmd_run(a) -> int:
    """One Saguaro arm (or, with --arm, one named attribution arm's switches) over the whole set."""
    arm = {"name": pathlib.Path(a.out).name}
    if a.arm:
        arm = arms_for(a.arch, a.arm)[0]
        if arm.get("no_switch"):
            print(f"arm {arm['name']}: NO SWITCH - {arm['no_switch']}", file=sys.stderr)
            return 2
        print(f"arm {arm['name']}: {arm.get('why', '')}")
    run_arm(a.config, a.set, a.out, arm, a.dry_run, a.env or [])
    return 0


# ------------------------------------------------------------------ compare: reference rows vs a run
def score_prompt(ref_rows: list[list[float]], shift: int, sag: dict, min_cov: float = 0.0) -> list[dict]:
    """The scored positions of one prompt: every logpos row whose matched reference row is in range, scored by
    row_stats, and kept when the reference's mass inside Saguaro's top-K reaches min_cov - the alignment's
    proof that the two tokenizations really agree at that position (a flat padding row, or a row shifted onto
    the wrong token, sits far under any sane floor)."""
    out = []
    for pos, (tgt, s_logp, top) in sorted(sag.items()):
        j = pos - shift
        if not (0 <= j < len(ref_rows)):
            continue
        st = row_stats(ref_rows[j], tgt, top, s_logp)
        if st is None or st["covered"] < min_cov:
            continue
        st["pos"] = pos
        out.append(st)
    return out


def fmt(v, places=6) -> str:
    return "  -  " if v is None else f"{v:.{places}f}"


def print_line(tag_prompt: str, s: dict) -> str:
    return (f"{tag_prompt:26s} {s['positions']:5d} {fmt(s['kl_mean'])} {fmt(s['kl_p99'], 5)} {fmt(s['kl_max'], 4)} "
            f"{('-' if s['same_top1_pct'] is None else format(s['same_top1_pct'], '.2f') + '%'):>8s} "
            f"{('-' if s['conf'] == 0 else format(s['conf_top1_pct'], '.2f') + '%'):>9s} "
            f"{fmt(s['nll_ref'], 4)} {fmt(s['nll_sag'], 4)} {fmt(s['ppl_ref'], 3)} {fmt(s['ppl'], 3)} "
            f"{fmt(s['covered_mean'], 4)} {fmt(s['rest_ref_mean'], 4)}")


HDR = (f"{'run / prompt':26s} {'pos':>5s} {'KLD':>8s} {'p99':>7s} {'max':>6s} {'same top':>8s} {'conf top':>9s} "
       f"{'NLL ref':>7s} {'NLL sag':>7s} {'PPL ref':>7s} {'PPL':>7s} {'cov':>6s} {'rest':>6s}")


def cmd_compare(a) -> int:
    """The reference .bin rows against every run dir: the alignment per prompt (printed, provable, pinnable),
    then KLD / same-top / NLL / PPL / top-K coverage per prompt and per position bucket, and a json blob."""
    setp = json.loads((pathlib.Path(a.set) / "set.json").read_text(encoding="utf-8"))
    max_id = set_max_token_id(setp)        # vocab floor: breaks the header's rows/vocab symmetry (Medium 4)
    ref_dir = pathlib.Path(a.ref)
    ref_rows = {}
    for pr in setp["prompts"]:
        binp = ref_dir / f"{pr['name']}.bin"
        if not binp.exists():
            raise SystemExit(f"vs_llamacpp: no reference logits at {binp}: run `ref --exec` first")
        rows, hdr = read_ref_logits(binp, max_token_id=max_id)
        ref_rows[pr["name"]] = rows
        print(f"reference {pr['name']}: {hdr['n_rows']} rows x {hdr['n_vocab']} vocab "
              f"({hdr['shape']}), {hdr['rows_flat']} flat rows")
    out = {}
    rc = 0
    for d in a.runs:
        rdir = pathlib.Path(d)
        if not (rdir / "logpos.tsv").exists() or not (rdir / "meta.json").exists():
            print(f"run {rdir.name}: no logpos.tsv/meta.json (a --dry-run produces nothing to compare)",
                  file=sys.stderr)
            rc = 1
            continue
        _meta, runs = QK.read_run(rdir)
        all_rows, all_pos = [], []
        res = {}
        skipped = [pr["name"] for pr in setp["prompts"] if pr["name"] not in runs]
        print(f"\nrun {rdir.name}")
        print(HDR)
        for pr in setp["prompts"]:
            if pr["name"] not in runs:
                continue
            sag = runs[pr["name"]][0]
            rows_ref = ref_rows[pr["name"]]
            ref_top1 = rows_ref.top1                       # one numpy argmax pass, not a Python loop per row
            if a.ref_offset is not None:
                shift = a.ref_offset
                agree = None          # pinned, not measured: null in the json (nit 8: a bare NaN is invalid
                                      # strict JSON downstream, and json.dumps(allow_nan=False) now proves it)
            else:
                shift, agree, _tried, _hits = align(ref_top1, sag, window=a.align_window)
            scored = score_prompt(rows_ref, shift, sag, min_cov=0.0)
            proof = sum(s["covered"] for s in scored) / len(scored) if scored else 0.0
            kept = [s for s in scored if s["covered"] >= a.min_cov]
            pos = [s["pos"] for s in kept]
            verdict = "OK" if kept and proof >= a.proof_cov else "NO"
            res[pr["name"]] = {"shift": shift, "align_agree": agree, "covered_mean": proof, "verdict": verdict,
                               "scored": len(kept), "dropped_low_coverage": len(scored) - len(kept),
                               "summary": summarize(kept, pos) if kept else None}
            print(print_line(pr["name"], res[pr["name"]]["summary"]) if kept else
                  f"{pr['name']:26s} {'nothing scored (alignment ' + verdict + ')':>5s}")
            if a.buckets and kept:
                for b, bs in res[pr["name"]]["summary"]["by_bucket"].items():
                    print(print_line("    pos " + b, bs))
            if verdict == "NO":
                rc = 1
                print(f"    {pr['name']}: alignment {verdict} (shift {shift}, ref-mass inside the top-K "
                      f"{fmt(proof, 4)}): the two tokenizations do not line up - check the prompt text, the BOS "
                      f"handling, or pin --ref-offset (now {shift})")
            all_rows += kept
            all_pos += pos
        if skipped:   # nit 10: a --only run (or one that answered fewer prompts) compares less than the
            print(f"    not in this run, skipped: {', '.join(skipped)}")   # set - say so, not a clean shorter table
        res["ALL"] = summarize(all_rows, all_pos) if all_rows else None
        print(print_line("ALL", res["ALL"]) if all_rows else "ALL: nothing scored")
        if a.buckets and all_rows:
            for b, bs in res["ALL"]["by_bucket"].items():
                print(print_line("ALL pos " + b, bs))
        out[rdir.name] = res
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    ref_meta = ref_dir / "meta.json"
    if ref_meta.exists():
        m = json.loads(ref_meta.read_text(encoding="utf-8"))
        ppls = {k: v.get("ppl") for k, v in m.get("files", {}).items()}
        print(f"\nllama.cpp reference: {m.get('gguf')}  PPL per text: {ppls}")
    print(f"method: KL(ref || Saguaro) per position over Saguaro's top-{TOPK} + one rest bucket "
          f"(the ds4_w4a8_kl.py coarsening: a LOWER bound, never negative); cov = the reference's own mass "
          f"inside those {TOPK} ids (proof the positions line up); rest = 1 - cov; NLL/PPL from both sides' "
          f"full-vocabulary probabilities of the target token")
    return rc


def cmd_attribution(a) -> int:
    """One Saguaro run per suspect switch against one reference (the GitHub #1 table read by suspect), each
    arm's switches named in docs/SETTINGS.md; --dry-run prints every command instead of touching a GPU.
    Suspects with no engine switch are SAID, not run; a repack arm gets its tools/iq_pack.py step printed."""
    arms = arms_for(a.arch, a.arms)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done = []
    meta = {"config": a.config, "set": a.set, "arch": a.arch, "arms": {}}
    for arm in arms:
        name = arm["name"]
        if arm.get("no_switch"):
            print(f"\narm {name}: NO SWITCH - {arm['no_switch']}")
            meta["arms"][name] = {"status": "no switch", "why": arm["no_switch"]}
            continue
        print(f"\narm {name}: {arm['why']}")
        adir = out / name
        meta["arms"][name] = {"why": arm["why"], "args": arm.get("args") or {}, "env": arm.get("env") or {},
                              "repack": arm.get("repack"), "dir": str(adir)}
        run_arm(a.config, a.set, str(adir), arm, a.dry_run, a.env or [])
        if not a.dry_run:
            done.append(str(adir))
    (out / "attribution.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if a.dry_run:
        print(f"\nvs_llamacpp: dry run - nothing started; the {len(arms)} arms above are the commands. "
              f"On the card: rerun without --dry-run (the runs load the engine per arm, like tools/qfn/kl.py), "
              f"then this prints the table for all arms at once:\n  python tools/accuracy/vs_llamacpp.py "
              f"compare --set {a.set} --ref {a.ref} {' '.join(str(out / x['name']) for x in arms if not x.get('no_switch'))}")
        return 0
    if not done:
        print("vs_llamacpp: every arm was a no-switch note; nothing to compare")
        return 0
    ca = types.SimpleNamespace(set=a.set, ref=a.ref, runs=done, buckets=not a.no_buckets, min_cov=a.min_cov,
                               proof_cov=a.proof_cov, align_window=a.align_window, ref_offset=None,
                               json=str(out / "compare.json"))
    return cmd_compare(ca)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("build", help="tokenize the fixed chat+code set (~2K and ~16K), CPU")
    p.add_argument("--out", required=True)
    p.add_argument("--tail", type=int, default=TAIL, help="scored tail tokens per prompt")
    p.add_argument("--ctx-small", dest="ctx_small", type=int, default=2304)
    p.add_argument("--ctx-big", dest="ctx_big", type=int, default=16896)
    p.add_argument("--chat-turns", dest="chat_turns", type=int, default=1)
    p.set_defaults(fn=cmd_build)

    def common_llama(p):
        p.add_argument("--llama-bin", default=LLAMA_BIN, help="llama.cpp build/bin folder")
        p.add_argument("--ctx", type=int, default=20480, help="llama.cpp context (must outlast the text)")
        p.add_argument("--chunks", type=int, default=2048, help="llama-perplexity --chunks")
        p.add_argument("--ngl", type=int, default=999, help="-ngl for the card box; the manager lowers it")
        p.add_argument("--llama-arg", action="append", default=[], help="extra llama-perplexity arg (repeatable)")
        p.add_argument("--exec", dest="exec", action="store_true",
                       help="run llama-perplexity (GPU: the manager's); default prints the commands")

    p = sub.add_parser("ref", help="the llama-perplexity reference logits for the set's texts")
    p.add_argument("--set", required=True, help="the build's out folder")
    p.add_argument("--out", required=True, help="folder for <name>.bin + meta.json")
    p.add_argument("--gguf", required=True, help="the reference GGUF (shard 1 of the multi-shard set)")
    p.add_argument("--kl-require", dest="kl_require", action="store_true",
                   help="also pass --kl-divergence (some builds only dump the base logits with it set)")
    common_llama(p)
    p.set_defaults(fn=cmd_ref)

    p = sub.add_parser("ref-vs", help="llama.cpp-vs-llama.cpp KLD (--kl-divergence --kl-divergence-base): the "
                                      "issue's second and third rows' method")
    p.add_argument("--set", required=True)
    p.add_argument("--ref-dir", dest="ref_dir", required=True, help="the ref folder holding <name>.bin")
    p.add_argument("--gguf", required=True, help="the quant being scored against the reference")
    common_llama(p)
    p.set_defaults(fn=cmd_compare_shapes)

    p = sub.add_parser("run", help="one Saguaro arm over the set (GPUs: the manager; --dry-run prints)")
    p.add_argument("--set", required=True)
    p.add_argument("--config", required=True, help="the engine config (kl.py format)")
    p.add_argument("--out", required=True)
    p.add_argument("--arm", help="an attribution arm name to apply (see attribution)")
    p.add_argument("--arch", default="qfn")
    p.add_argument("--env", action="append", help="extra K=V into the engine's env (repeatable)")
    p.add_argument("--dry-run", dest="dry_run", action="store_true")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("compare", help="reference logits against each run dir: KLD, same-top, NLL, buckets")
    p.add_argument("--set", required=True)
    p.add_argument("--ref", required=True, help="the ref folder holding <name>.bin")
    p.add_argument("runs", nargs="+", help="run dirs (kl.py layout)")
    p.add_argument("--min-cov", dest="min_cov", type=float, default=0.9,
                   help="score a position only when the reference's top-K mass is at least this (0.9: 10 %% "
                        "or more of it outside the 64 ids says the row is shifted or padded)")
    p.add_argument("--proof-cov", dest="proof_cov", type=float, default=0.5,
                   help="alignment verdict threshold on the same coverage")
    p.add_argument("--align-window", dest="align_window", type=int, default=16)
    p.add_argument("--ref-offset", dest="ref_offset", type=int, default=None,
                   help="pin the position shift instead of the auto search")
    p.add_argument("--no-buckets", dest="buckets", action="store_false", help="skip the per-position-bucket table")
    p.add_argument("--json", help="write the whole result as json")
    p.set_defaults(fn=cmd_compare, buckets=True)

    p = sub.add_parser("attribution", help="one run per suspect switch against one reference (dry-run prints all)")
    p.add_argument("--set", required=True)
    p.add_argument("--ref", required=True, help="the ref folder (for the compare at the end)")
    p.add_argument("--config", required=True, help="the base engine config (what the setup wrote)")
    p.add_argument("--out", required=True)
    p.add_argument("--arch", default="qfn", help="qfn (filled) / glm / ds4 / mm3 (hooks)")
    p.add_argument("--arms", default="all", help="comma list of arm names, or all")
    p.add_argument("--env", action="append", help="extra K=V for every arm's engine (repeatable)")
    p.add_argument("--min-cov", dest="min_cov", type=float, default=0.9)
    p.add_argument("--proof-cov", dest="proof_cov", type=float, default=0.5)
    p.add_argument("--align-window", dest="align_window", type=int, default=16)
    p.add_argument("--no-buckets", dest="no_buckets", action="store_true")
    p.add_argument("--dry-run", dest="dry_run", action="store_true")
    p.set_defaults(fn=cmd_attribution)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())