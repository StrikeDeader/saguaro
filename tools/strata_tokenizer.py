"""tools/strata_tokenizer.py - the tokenizer, as the reference implementation of record.

WHY THIS EXISTS AND WHERE IT SITS.  The GGUF carries the whole tokenizer in metadata: `tokenizer.ggml.model`
= `gpt2`, 248,320 `tokens`, 247,587 `merges`, `token_type`, `pre` = `qwen35`, and a Jinja `chat_template`.
None of that needs the 35 GB of weights, so it is extracted into the pack's `tokenizer/` directory
(docs/pack-format.md §6) and this module is what reads it back.  A C++ port follows and is tested against
this one.

THE DECISIVE PROPERTY IS THE ROUND TRIP.  Byte-level BPE maps each BYTE to a printable unicode character so
that any UTF-8 input is representable with no UNK token.  Every failure mode of that mapping - the wrong
offset for a byte, a merge applied in the wrong order, a pre-tokenizer split that drops a character - still
produces plausible token ids.  `decode(encode(s)) == s` is the check that sees them, and it is exact because
the byte layer is lossless.  It is asserted over a corpus chosen to hit the boundaries: multi-byte UTF-8,
emoji (4-byte), combining marks, whitespace runs, and C0 control bytes.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import regex

# ------------------------------------------------------------------ byte <-> unicode (GPT-2 byte-level BPE)
def bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 byte encoder: 256 bytes -> 256 printable characters, reversibly.

    Bytes 33..126, 161..172 and 174..255 map to themselves; the remaining 68 (space, newline, the C0
    controls and the high range that would be invisible) are shifted into 256+n so that no byte is
    unprintable.  The shift is the whole trick and getting its ORDER wrong is invisible in the output ids.
    """
    bs = (list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


BYTE_TO_UNICODE = bytes_to_unicode()
UNICODE_TO_BYTE = {v: k for k, v in BYTE_TO_UNICODE.items()}


def _vocab_fingerprint(tokens, ids) -> str:
    """A digest of the token table and its reverse map as they stand: the same on every call while they are
    untouched, something else once memory corruption has scribbled either (see Tokenizer.corruption_note)."""
    h = hashlib.sha1()
    for t in tokens:
        h.update(t.encode("utf-8", "surrogatepass"))
        h.update(b"\0")
    h.update(str(len(ids)).encode())
    return h.hexdigest()[:16]

# The `qwen35` pre-tokenizer, transcribed from the ORACLE rather than from the family resemblance:
# `.ref/llama.cpp/src/llama-vocab.cpp` L396, `case LLAMA_VOCAB_PRE_TYPE_QWEN35`.  The commented-out line
# above it is the `tokenizer.json` original, and llama.cpp's active version differs from it - it spells the
# contraction classes out instead of using `(?i:...)`, which is behaviourally the same.
#
# THE `\p{M}` IS THE WHOLE POINT OF THIS BEING TRANSCRIBED.  The QWEN3 pattern two cases earlier (L389) is
# the same shape with `\p{L}` where this has `[\p{L}\p{M}]` and without `\p{M}` in the punctuation negation.
# Writing the QWEN3 pattern for `qwen35` looks right, round-trips perfectly, and is wrong: a combining mark
# is `\p{M}`, so without it the mark gets swallowed into the following punctuation run and a token like `_j`
# never forms.  It cost 3 strings out of 1875 and only `tokenize_oracle_check` could see it.
QWEN35_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# The `glm4`/`glm5` pre-tokenizer, transcribed from llama-vocab.cpp L406-410 at the vendored pin
# (LLAMA_VOCAB_PRE_TYPE_CHATGLM4).  Two differences from qwen35, both load-bearing:
#   * the digit run is `\p{N}{1,3}` - a 4-digit number splits 3+1, not as one whole run;
#   * the letter class is `\p{L}+` WITHOUT `\p{M}`, AND the punctuation class is
#     `[^\s\p{L}\p{N}]` without `\p{M}` - so a combining mark attaches to the FOLLOWING
#     punctuation run, the exact opposite of the qwen35 `\p{M}` subtlety above.
# AND the encoding semantic differs: llama.cpp sets `ignore_merges = true` for glm4/glm5, so a
# pre-token piece that is an exact vocabulary token is emitted WHOLE (no merges applied); only
# the leftovers go through BPE.  Transcribing the regex alone and keeping the merges would be
# the same class of plausible-but-wrong as the qwen3-for-qwen35 mistake above.
GLM_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# The `tekken` pre-tokenizer (NemoChonk's Tekken tokenizer, tiktoken-style): one Split regex before the
# byte-level map - a contraction, then a word (an optional lead that is neither letter nor digit, then
# letters and combining marks), digit runs of at most three, punctuation runs, newlines, trailing
# whitespace, whitespace - and merges by rank (no ignore_merges, no normalizer).  The GPT-4 family's
# shape; THIS is the fixture's pattern - the model's own tokenizer.json was not in this worktree when the
# family was written (PLAN-nc-n1-5, N1.5 runs beside N0), and the release's file carries its own Split:
# from_tekken reads the pattern the tekken.json file names, and this transcription is the GGUF path's
# (tokenizer.ggml.pre = "tekken" carries no regex, as no GGUF does) until then.
TEKKEN_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


# `tekken-num3` (NemoChonk's GGUF: tokenizer.ggml.pre): Tekken's Split with numbers in right-aligned groups of three -
# llama.cpp src/llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3 (MIT; /data/llm/llama.cpp-qwen4 59b7165), written
# here in the tokenizer.json form that comment gives (the `regex` module reads the \p classes llama.cpp's std::regex
# rewrite works around).  llama.cpp sets ignore_merges and add_bos for it.
TEKKEN_NUM3_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
TEKKEN_PRE = ("tekken-num3",)

# The `deepseek3` pre-tokenizer (DeepSeek-V3 .. V4.1's tokenizer.json, llama.cpp's LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM):
# THREE Split stages with behavior "Isolated", each applied to every piece the one before produced - digit runs of at
# most 3, then runs of CJK ideographs / kana, then the word pattern - and the text between a stage's matches stays a
# piece of its own (a digit run passes the word pattern untouched that way).  Then the byte-level mapping; merges by
# rank as usual (no ignore_merges).
DEEPSEEK3_PATTERNS = (
    r"\p{N}{1,3}",
    r"[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"
    r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)
# `hy_v4` (Hy4-flash's tokenizer) splits with these same three stages, word for word (the HUNYUAN_DENSE expressions,
# which are DEEPSEEK3_LLM's), merges by rank
# `ernie5` (ERNIE-5.5's tokenizer.json, baidu/ERNIE-5.5-Flash-Preview, Apache-2.0): its Sequence of pre-tokenizers -
# Digits (individual_digits false: each run of numeric characters a piece), then four "Isolated" splits of the digit
# runs into thousands groups from the right (a run longer than 510 in 510s first; then the leading 1 or 2 digits a run
# whose rest is whole groups of 3 starts with; then the groups of 3), then DeepSeek-V3's CJK and word stages - before
# the byte-level map; merges by rank (no ignore_merges)
ERNIE5_PATTERNS = (
    r"\p{N}+",
    r"\p{Nd}{1,510}(?=(?>\p{Nd}{510})*(?:\P{Nd}|$))|\G\p{Nd}{510}",
    # (tokenizer.json's `\p{Nd}{3}+\z` in Oniguruma's reading: one or more groups of 3 - `regex` would take `{3}+` for a
    #  possessive quantifier - up to the end of the string, `regex`'s \Z)
    r"\A\p{Nd}{1,2}(?=(?:\p{Nd}{3})+\Z)",
    r"\A\p{Nd}{3}|\G\p{Nd}{3}",
) + DEEPSEEK3_PATTERNS[1:]
PRE_ISOLATED = {"deepseek3": DEEPSEEK3_PATTERNS, "hy_v4": DEEPSEEK3_PATTERNS, "ernie5": ERNIE5_PATTERNS}


# The `minimax` pre-tokenizer: MiniMax-M3.1's tokenizer.json verbatim - an NFC normalizer, then one Split (invert,
# "Removed") with this regex, GPT-4o's (o200k) - before the byte-level map.  The NFC runs on each plain segment,
# between the added tokens, as `tokenizers` does for added tokens that are not normalized.
MINIMAX_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

class _IsolatedSplits:
    """findall() over a sequence of "Isolated" splits (see DEEPSEEK3_PATTERNS)."""

    def __init__(self, patterns):
        self.stages = [regex.compile(p) for p in patterns]

    def findall(self, text: str) -> list[str]:
        pieces = [text]
        for pat in self.stages:
            out = []
            for piece in pieces:
                pos = 0
                for m in pat.finditer(piece):
                    if m.start() > pos:
                        out.append(piece[pos:m.start()])
                    if m.end() > m.start():
                        out.append(m.group(0))
                    pos = m.end()
                if pos < len(piece):
                    out.append(piece[pos:])
            pieces = out
        return pieces


# Inkling 2's pre-tokenizer under the names its GGUFs carry: "gpt-4o" (the conversion as unsloth's UD-Q4_K_XL was
# made), "inkling" (as their UD-Q3_K_XL was, later) and "inkling2" (llama.cpp master's: Inkling-2-Mini's files) - the
# same split, the same vocabulary and merges
# Ling-3.2-air ("bailingmoe2") pre-tokenizer regex: transcribed from inclusionAI/Ling-3.2-air's
# tokenizer.json (Copyright (c) inclusionAI / Ant Group, MIT License; also carried in
# ggml-org/llama.cpp src/llama-vocab.cpp under LLAMA_VOCAB_PRE_TYPE_BAILINGMOE, MIT License).
BAILINGMOE2_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)"
    r"|[^\r\n\p{L}\p{N}]?+\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]++[\r\n]*"
    r"|\s*[\r\n]"
    r"|\s+(?!\S)"
    r"|\s+"
)

O200K = ("gpt-4o", "inkling", "inkling2")
# Qwen4 (llama.cpp PR 33626): Qwen3.5's split, tiktoken-encoded - its tokenizer.json sets ignore_merges, so an exact
# vocabulary hit is one token, as GLM's
QWEN4_PRE = ("qwen4",)
HF_TOKENIZER_DIRS = ("", "tokenizer-compat")   # where a Qwen4 repo keeps tokenizer.json: its root, else this folder


def pre_pattern(pre: str) -> str:
    """The single-regex split of a pre-tokenizer name (not the Isolated or o200k ones)."""
    if pre in ("glm4", "glm5"):
        return GLM_PATTERN
    if pre == "bailingmoe2":
        return BAILINGMOE2_PATTERN
    if pre in TEKKEN_PRE:
        return TEKKEN_NUM3_PATTERN
    if pre == "tekken":   # (a tekken.json's own name: the fixture transcription, from_tekken's default)
        return TEKKEN_PATTERN
    return QWEN35_PATTERN


def hf_tokenizer_json(model_dir) -> pathlib.Path | None:
    """A Hugging Face repo folder's tokenizer.json: at its root, else in tokenizer-compat/ (Qwen4); None if neither."""
    for sub in HF_TOKENIZER_DIRS:
        tj = pathlib.Path(model_dir) / sub / "tokenizer.json"
        if tj.is_file():
            return tj
    return None


def qwen_pre_of(tokenizer_json) -> str:
    """The pre-tokenizer of a Qwen3.5-family tokenizer.json: "qwen4" when its BPE sets ignore_merges (the converter's
    get_vocab_base_pre in PR 33626), else "qwen35"."""
    hf = json.loads(pathlib.Path(tokenizer_json).read_text(encoding="utf-8"))
    return "qwen4" if (hf.get("model") or {}).get("ignore_merges") else "qwen35"


class Tokenizer:
    def __init__(self, tokens: list[str], merges: list[str], token_types: list[int] | None = None,
                 pre: str = "qwen35", special_ids: dict[str, int] | None = None,
                 pattern: str | None = None):
        self.tokens = tokens
        self.pre = pre
        # Each supported scheme names a transcription of the vendored llama.cpp reference; an
        # unknown scheme is REFUSED rather than silently tokenized with the wrong splits.
        if pre not in ("qwen35", "qwen4", "glm4", "glm5", "deepseek3", "minimax", "hy_v4", "bailingmoe2",
                       "ernie5", "tekken") + O200K + TEKKEN_PRE:
            raise ValueError("the %r pre-tokenizer is not transcribed; known: qwen35, qwen4, glm4, glm5, deepseek3, "
                             "minimax, hy_v4, bailingmoe2, ernie5, tekken, gpt-4o, inkling, inkling2, tekken-num3" % pre)
        # glm4/glm5 set ignore_merges: an exact vocab hit emits the whole pre-token piece.  `gpt-4o` (Inkling 2's: its
        # tokenizer.json's one Split with GPT-4o's o200k regex - MINIMAX_PATTERN - and no normalizer, its BPE with
        # ignore_merges; also named "inkling": O200K) the same
        self.ignore_merges = pre in ("glm4", "glm5") + O200K + QWEN4_PRE + TEKKEN_PRE
        self.token_types = token_types
        self.special_ids = special_ids or {}
        self.ids = {t: i for i, t in enumerate(tokens)}
        if len(self.ids) != len(tokens):
            raise ValueError("vocabulary has duplicate tokens: %d entries, %d unique"
                             % (len(tokens), len(self.ids)))
        self._loaded_fingerprint = _vocab_fingerprint(self.tokens, self.ids)
        # Merge rules as (left, right) -> rank.  A merge list that is not a total order over its pairs, or one
        # naming a token that is not in the vocabulary, would make BPE silently produce different ids than the
        # model was trained with, so both are checked here rather than discovered as a bad answer later.
        self.ranks: dict[tuple[str, str], int] = {}
        for i, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) != 2:
                raise ValueError("merge %d is not a pair: %r" % (i, m))
            if parts[0] not in self.ids or parts[1] not in self.ids:
                raise ValueError("merge %d names a token outside the vocabulary: %r" % (i, m))
            self.ranks[(parts[0], parts[1])] = i
        # (a file that carries its own Split - a tekken.json's `pattern`, tiktoken-style: the regex travels
        # with the vocab - is read as it is written; the pre-tokenizer's transcription is the fallback)
        self._re = (regex.compile(pattern) if pattern else
                    _IsolatedSplits(PRE_ISOLATED[pre]) if pre in PRE_ISOLATED else
                    regex.compile(BAILINGMOE2_PATTERN) if pre == "bailingmoe2" else
                    regex.compile(MINIMAX_PATTERN) if pre in ("minimax",) + O200K else
                    regex.compile(pre_pattern(pre)))
        self.pattern = pattern
        self._nfc = pre == "minimax"

        # The literals matched directly instead of being run through BPE.  GGUF token types: 3 = CONTROL,
        # 4 = USER_DEFINED.  The two classes behave DIFFERENTLY and llama.cpp's own tokenizer settled which:
        #
        #   * type 4 (USER_DEFINED: `<think>`, `<tool_call>`, `<tool_response>`, ...) is matched ALWAYS,
        #     with or without parse_special.
        #   * type 3 (CONTROL: `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, ...) is matched ONLY when
        #     parse_special is set.
        #
        # Measured, not assumed: with parse_special=False the oracle still emitted `<tool_response>` as one
        # token and mine emitted four, and the three disagreements were exactly the type-4 cases while every
        # type-3 case agreed.  Treating both classes alike costs 3 strings in 1229 and silently changes a chat
        # prompt, because `<|im_end|>` decomposed into ordinary pieces is not the token the model expects.
        self.special_tokens: dict[str, int] = {}
        if token_types:
            for i, ty in enumerate(token_types):
                if ty in (3, 4):
                    self.special_tokens[tokens[i]] = i
        always = [t for t, i in self.special_tokens.items() if token_types and token_types[i] == 4]
        # Longest literal first, or `<|im_end|>` could match a shorter prefix of itself.  `regex.escape` so a
        # token containing regex metacharacters (several do: `<|`, `[`, `(`) is matched literally.
        self._always_re = self._alt(always)
        self._special_re = self._alt(list(self.special_tokens))

    @staticmethod
    def _alt(literals: list[str]):
        if not literals:
            return None
        return regex.compile("|".join(regex.escape(s) for s in sorted(literals, key=len, reverse=True)))

    def corruption_note(self) -> str:
        """An empty string when the token tables still match what __init__ loaded, else the words an error should carry.  The
        tables are never written after load, so a difference is memory corruption in this process, not a bad file -
        2026-11-16: a server's in-memory table grew NUL bytes and lost entries after days of uptime (the same files
        encode fine in a fresh process), and the bare KeyErrors it raised read like a broken vocabulary.  The fix is
        a restart, so say that rather than leave callers to suspect the model files."""
        if _vocab_fingerprint(self.tokens, self.ids) == self._loaded_fingerprint:
            return ""
        return ("; the token table changed in memory after load (heap corruption in this process) - "
                "restart the process")

    # -------------------------------------------------------------- constructors
    @classmethod
    def from_dir(cls, path) -> "Tokenizer":
        """A pack's tokenizer/ directory (extract() below), with the pre-tokenizer its tokenizer.json names: built
        without it, a GLM pack was split the qwen35 way - every number one digit a token where GLM groups up to three
        (#27: numbers came back garbled in long prompts).  No tokenizer.json (never written by extract): qwen35."""
        t = pathlib.Path(path)
        vocab = json.loads((t / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for s, i in vocab.items():
            tokens[i] = s
        meta = json.loads((t / "tokenizer.json").read_text(encoding="utf-8")) if (t / "tokenizer.json").exists() else {}
        types = json.loads((t / "token_type.json").read_text()) if (t / "token_type.json").exists() else None
        tk = cls(tokens, (t / "merges.txt").read_text(encoding="utf-8").split("\n"), types,
                 meta.get("pre", "qwen35"), meta.get("special_ids") or None)
        # "aliases" {id: text}: the text an output token stands for in what the server reads (token_bytes) - Hy4-flash's
        # suffixed tags under GLM's spelling (<think:6124c78e> -> <think>, its <tool_calls:..> wrapper -> nothing);
        # prompts still encode the tokens by their own text
        tk.aliases = {int(k): v for k, v in (meta.get("aliases") or {}).items()}
        return tk

    @classmethod
    def from_hf_json(cls, path, pre: str, special: dict | None = None) -> "Tokenizer":
        """A Hugging Face tokenizer.json (byte-level BPE): its vocab + added tokens (type 3 when special) and merges -
        for Inkling 2 Mini the same tables as the GGUFs' (checked: every token, every merge, every type)."""
        hf = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        vocab = hf["model"]["vocab"]
        n = max(list(vocab.values()) + [a["id"] for a in hf.get("added_tokens", [])]) + 1
        tokens, types = [None] * n, [1] * n
        for s, i in vocab.items():
            tokens[i] = s
        for a in hf.get("added_tokens", []):
            tokens[a["id"]] = a["content"]
            types[a["id"]] = 3 if a.get("special") else 4
        merges = [" ".join(m) if isinstance(m, list) else m for m in hf["model"]["merges"]]
        return cls(tokens, merges, types, pre, special)

    @classmethod
    def from_hf_dir(cls, path, pre: str | None = None) -> "Tokenizer":
        """A Qwen3.5 / Qwen4 Hugging Face repo folder: its tokenizer.json (the root's, else tokenizer-compat/'s), the
        pre-tokenizer read from it (qwen_pre_of) unless `pre` names one."""
        tj = hf_tokenizer_json(path)
        if tj is None:
            raise ValueError("%s has no tokenizer.json (at its top or in tokenizer-compat/)" % path)
        return cls.from_hf_json(tj, pre or qwen_pre_of(tj))

    @classmethod
    def from_strata(cls, path) -> "Tokenizer":
        """A Strata .strata pack: the tokenizer.json its Hugging Face repo ships beside it (Inkling 2: the GGUFs' own
        tables), the ids the pack's config names."""
        p = pathlib.Path(path)
        tj = p.parent / "tokenizer.json"
        if not tj.exists():
            raise ValueError("%s: a Strata pack carries no tokenizer - put the repo's tokenizer.json beside it" % p)
        cfg = json.loads((p.parent / "config.json").read_text()) if (p.parent / "config.json").exists() else {}
        eos = cfg.get("eos_token_id", cfg.get("text_config", {}).get("eos_token_id"))
        special = {"tokenizer.ggml.eos_token_id": int(eos), "tokenizer.ggml.eot_token_id": int(eos)} \
            if eos is not None else {}
        pre = {"inkling2_loop": "inkling2"}.get(cfg.get("model_type", ""), "inkling2")
        tk = cls.from_hf_json(tj, pre, special)
        stm = p.parent / "special_tokens_map.json"   # (its pad token: the GGUFs' padding_token_id)
        pad = json.loads(stm.read_text()).get("pad_token") if stm.exists() else None
        if isinstance(pad, str) and pad in tk.ids:
            tk.special_ids["tokenizer.ggml.padding_token_id"] = tk.ids[pad]
        return tk

    @classmethod
    def from_gguf(cls, path) -> "Tokenizer":
        with open(path, "rb") as fh:
            if fh.read(8) == b"STRATA\x00\x01":
                return cls.from_strata(path)
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        from gguf_reader import GGUFFile
        md = GGUFFile(pathlib.Path(path)).metadata
        need = ["tokenizer.ggml.tokens", "tokenizer.ggml.merges"]
        missing = [k for k in need if k not in md]
        if missing:
            raise ValueError("GGUF is missing %s; it does not carry a tokenizer" % ", ".join(missing))
        model = md.get("tokenizer.ggml.model")
        if model != "gpt2":
            raise ValueError("expected a byte-level BPE tokenizer (model 'gpt2'), got %r" % model)
        special = {k: int(md[k]) for k in md
                   if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
        return cls(list(md["tokenizer.ggml.tokens"]), list(md["tokenizer.ggml.merges"]),
                   list(md.get("tokenizer.ggml.token_type") or []) or None,
                   md.get("tokenizer.ggml.pre", "qwen35"), special)

    @classmethod
    def from_tekken(cls, path) -> "Tokenizer":
        """A model folder's tekken.json - NemoChonk's Tekken tokenizer's published vocab file, tiktoken-style:
        the Split regex travels with the vocab, so the reader ships what the file says.  The file mirrors
        the GGUF's tokenizer header - `tokens` / `merges` as tokenizer.ggml.tokens / .merges, `token_type`
        optional, `pre` naming the pre-tokenizer ("tekken" unless the file says otherwise), `pattern` its
        Split (TEKKEN_PATTERN unless the file says otherwise) - plus `special_ids` ({"bos": .., "eos": ..},
        as the header's bos / eos token ids)."""
        tj = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        tokens, merges = tj.get("tokens"), tj.get("merges")
        if not isinstance(tokens, list) or not isinstance(merges, list):
            raise ValueError("%s: tekken.json needs tokens and merges" % path)
        return cls(tokens, merges, tj.get("token_type") or None, tj.get("pre") or "tekken",
                   tj.get("special_ids") or None, pattern=tj.get("pattern"))

    # -------------------------------------------------------------- the algorithm
    def _bpe(self, word: str) -> list[str]:
        """Merge `word` (already byte-mapped) by LOWEST RANK first, repeatedly - not left to right.

        Applying merges in list order rather than rank order is the classic BPE bug: it produces a different
        segmentation and a plausible token count.
        """
        parts = list(word)
        while len(parts) > 1:
            best, best_rank = None, None
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        return parts

    def _encode_plain(self, text: str) -> list[int]:
        # a piece always encodes to the same ids, so they are remembered (a prompt repeats most of its words, and an
        # agent re-sends the whole conversation every turn); the memo is dropped whole when it grows past ~300K pieces
        memo = self.__dict__.setdefault("_piece_memo", {})
        if len(memo) > 300_000:
            memo.clear()
        out: list[int] = []
        if self.__dict__.get("_nfc"):
            import unicodedata
            text = unicodedata.normalize("NFC", text)
        for piece in self._re.findall(text):
            hit = memo.get(piece)
            if hit is not None:
                out.extend(hit)
                continue
            # The vocab is stored in the BYTE-LEVEL alphabet, so the ignore_merges whole-vocab
            # lookup (llama-vocab.cpp L633-637: an exact hit is emitted whole, only leftovers
            # reach BPE) must run on the byte-MAPPED piece - for ASCII the mapping is the
            # identity and the raw lookup agrees, for everything else it does not (x=Δy²: the
            # mapped piece 'Â²' is one token, the raw piece '²' is not in the vocab at all).
            mapped = "".join(BYTE_TO_UNICODE[b] for b in piece.encode("utf-8"))
            if self.ignore_merges and mapped in self.ids:
                ids = (self.ids[mapped],)
            else:
                got = []
                for tok in self._bpe(mapped):
                    i = self.ids.get(tok)
                    if i is None:
                        raise KeyError("BPE produced a token outside the vocabulary: %r%s"
                                       % (tok, self.corruption_note()))
                    got.append(i)
                ids = tuple(got)
            memo[piece] = ids
            out.extend(ids)
        return out

    def _encode_segment(self, text: str) -> list[int]:
        """_encode_plain, remembering long segments (the text between two special tokens: a message, a tool result):
        BPE never merges across a special token, so a re-sent conversation's earlier messages encode to the same ids
        and come from here (LRU, up to ~1M tokens)."""
        if len(text) < 2048:
            return self._encode_plain(text)
        cache = self.__dict__.get("_seg_cache")
        if cache is None:
            import collections
            import threading
            cache = self.__dict__["_seg_cache"] = collections.OrderedDict()
            self.__dict__["_seg_lock"] = threading.Lock()
            self.__dict__["_seg_tokens"] = 0
        lock = self.__dict__["_seg_lock"]
        with lock:
            hit = cache.get(text)
            if hit is not None:
                cache.move_to_end(text)
                return list(hit)
        ids = self._encode_plain(text)
        with lock:
            if text not in cache:
                cache[text] = tuple(ids)
                self.__dict__["_seg_tokens"] += len(ids)
                while self.__dict__["_seg_tokens"] > 1_000_000 and len(cache) > 1:
                    _, old = cache.popitem(last=False)
                    self.__dict__["_seg_tokens"] -= len(old)
        return ids

    def _encode_matching(self, text: str, pat, plain=()) -> list[int]:
        """Encode `text`, emitting any literal `pat` matches as single tokens and BPE-ing the rest.

        The split happens on the RAW text, before the byte mapping, because a special token's string is a
        literal to match rather than bytes to decompose.  Everything between the matches is tokenized
        normally - which is why a near-miss like `<|im_star` still costs ordinary tokens.  A match that starts
        inside one of the `plain` (start, end) spans is not a token: it is left to the text around it.
        """
        if pat is None:
            return self._encode_segment(text)
        out: list[int] = []
        pos = 0
        spans = iter(sorted(plain))
        upcoming = next(spans, None)
        plain_end = 0
        for m in pat.finditer(text):
            start = m.start()
            while upcoming is not None and upcoming[0] <= start:   # matches come in text order: each span once
                plain_end = max(plain_end, upcoming[1])
                upcoming = next(spans, None)
            if start < plain_end:
                continue
            if start > pos:
                out.extend(self._encode_segment(text[pos:start]))
            out.append(self.special_tokens[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out.extend(self._encode_segment(text[pos:]))
        return out

    def encode(self, text: str, parse_special: bool = False, plain=()) -> list[int]:
        """Tokenize `text`.

        `parse_special` controls only the type-3 CONTROL literals such as `<|im_end|>`; the type-4
        USER_DEFINED ones such as `<think>` are matched either way.  See the note in `__init__`.
        `plain`: (start, end) spans of `text` that are ordinary text even where they spell a literal - a `</think>`
        or `<|user|>` quoted inside a message - and are tokenized with the text around them.
        """
        return self._encode_matching(text, self._special_re if parse_special else self._always_re, plain)

    def token_bytes(self, i: int) -> bytes:
        """The raw bytes of one token (a multi-byte character can be split across tokens)."""
        cache = self.__dict__.setdefault("_bytes_cache", {})
        b = cache.get(i)
        if b is None:
            if i < 0 or i >= len(self.tokens):
                raise IndexError("token id %d is outside the vocabulary (%d)%s"
                                 % (i, len(self.tokens), self.corruption_note()))
            alias = self.__dict__.get("aliases", {}).get(i)
            if alias is not None:
                b = cache[i] = alias.encode("utf-8")
                return b
            if self.token_types and self.token_types[i] in (3, 4):
                # a control / user-defined token is its text as is (llama.cpp's token_to_piece): GLM's are ASCII,
                # where the byte alphabet is the identity, DeepSeek's (<｜User｜>, ｜DSML｜) are not
                b = cache[i] = self.tokens[i].encode("utf-8")
                return b
            raw = bytearray()
            for ch in self.tokens[i]:
                v = UNICODE_TO_BYTE.get(ch)
                if v is None:
                    raise KeyError("token %d contains a character outside the byte alphabet: %r%s"
                                   % (i, ch, self.corruption_note()))
                raw.append(v)
            b = cache[i] = bytes(raw)
        return b

    def decode(self, ids: list[int], errors: str = "replace") -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors=errors)


# ------------------------------------------------------------------ the pack's tokenizer/ directory
def extract(gguf_path, out_dir, chat_template=None) -> dict:
    """Write the tokenizer into `<out_dir>/tokenizer/` so the engine never opens the weight shards for it.
    `chat_template`: a template file to write in place of the GGUF's (Inkling 2: thinkingmachines' own,
    tools/ik2/chat_template.jinja - the conversion's differs)."""
    out = pathlib.Path(out_dir) / "tokenizer"
    out.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer.from_gguf(gguf_path)
    cfg = {
        "model": "gpt2",
        "pre": tk.pre,
        "vocab_size": len(tk.tokens),
        "n_merges": len(tk.ranks),
        "special_ids": tk.special_ids,
        "add_bos_token": False,
        # The pattern is SHIPPED, not recomputed by the reader: it is transcribed from llama.cpp for the
        # declared `pre` type, and a C++ port that re-derived it would be free to get `\p{M}` wrong again.
        "ignore_merges": tk.ignore_merges,
        "pre_pattern": MINIMAX_PATTERN if tk.pre in ("minimax",) + O200K else pre_pattern(tk.pre),
        "pre_pattern_source": ("GPT-4o's o200k Split, as the model's tokenizer.json gives it" if tk.pre in O200K else
                               "llama.cpp src/llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3 (tokenizer.json form, "
                               "ignore_merges)" if tk.pre in TEKKEN_PRE else
                               "the fixture's transcription of the GPT-4 family's Split, until the release's "
                               "tokenizer.json lands" if tk.pre == "tekken" else
                               "llama.cpp PR 33626 src/llama-vocab.cpp (qwen4: LLAMA_VOCAB_PRE_TYPE_QWEN35 + "
                               "ignore_merges)" if tk.pre in QWEN4_PRE else
                               ".ref/llama.cpp src/llama-vocab.cpp L406 (LLAMA_VOCAB_PRE_TYPE_CHATGLM4; "
                               "glm4/glm5 set ignore_merges)" if tk.ignore_merges else
                               ".ref/llama.cpp src/llama-vocab.cpp L396 (LLAMA_VOCAB_PRE_TYPE_QWEN35)"),
    }
    (out / "vocab.json").write_text(json.dumps(tk.ids, ensure_ascii=False), encoding="utf-8")
    (out / "merges.txt").write_text("\n".join("%s %s" % k for k, _ in
                                              sorted(tk.ranks.items(), key=lambda kv: kv[1])), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(tk.token_types), encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    # the model's own chat template: fine-tunes change it (Swift 1.5 differs from Qwen3.8-Flash-Next's)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from gguf_reader import GGUFFile
    tpl = pathlib.Path(chat_template).read_text(encoding="utf-8") if chat_template else \
        GGUFFile(pathlib.Path(gguf_path)).metadata.get("tokenizer.chat_template")
    if tpl:
        (out / "chat_template.jinja").write_text(tpl, encoding="utf-8", newline="\n")
    return cfg


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="round-trip a corpus and report")
    ap.add_argument("--chat-template", help="a chat template file to write in place of the GGUF's")
    args = ap.parse_args()
    cfg = extract(args.gguf, args.out, args.chat_template)
    print("tokenizer/: vocab %d, merges %d, pre %s, specials %s"
          % (cfg["vocab_size"], cfg["n_merges"], cfg["pre"], cfg["special_ids"]))
    if args.check:
        tk = Tokenizer.from_gguf(args.gguf)
        corpus = ["", "Hello, world!", "  leading and trailing  ", "a\n\n\nb",
                  "def f(x):\n\treturn x  # comment\n", "\u4f60\u597d\uff0c\u4e16\u754c", "\u0645\u0631\u062d\u0628\u0627",
                  "\U0001f600\U0001f680\U0001f1fa\U0001f1f8", "e\u0301\u0301 combining", "\x00\x01\x7f control",
                  "\u00a0non-breaking\u00a0space", "1234567890", "MixedCASE_and-dashes", "\r\n\r\n", "\u2028\u2029",
                  "x" * 5000]
        bad = 0
        for s in corpus:
            ids = tk.encode(s)
            back = tk.decode(ids)
            if back != s:
                print("  *** ROUND TRIP FAILED *** %r -> %d ids -> %r" % (s[:40], len(ids), back[:40]))
                bad += 1
        print("round trip: %d strings, %d failed" % (len(corpus), bad))
        return 0 if bad == 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
