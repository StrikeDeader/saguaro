"""tools/calibrate_driver/strata.py - the "strata" family of the one calibrate driver (P6 item 4).

The old tools/calibrate.py's measurement, kept whole (setup's --calibrate on a strata-*.json config, and
QFN's hardware tuning: saguaro.py's qfn_hardware_calibration runs it through the QFN batch driver):

Three settings depend on the machine more than on the model, and the defaults are right for the PC they were
measured on (a Ryzen 5 7600 + RTX 5070 on PCIe 5):
  --pcie-frac     the share of the experts missing from VRAM that are copied over PCIe and run on the GPU instead of
                  on the CPU.  A fast PCIe link and a slow CPU want more; a laptop's x8 link or a fast CPU want less.
  --spec-min-p    how sure the draft layer must be to extend a verify window by another guess.  A slower CPU pays more
                  per extra window row (more experts per window), so it wants a higher floor.
  --pool-workers  the CPU threads that compute experts.  Every physical core is not always best: on hybrid CPUs the
                  efficiency cores can make the whole window wait for them.
  --prefill-pipe  a layer split's prompt chunks (this PC's b/a in tokens: a chunk's fixed cost over a token's), so
                  the cards read different chunks at once; measured as the read rate of an ~8K-token prompt.
The PCIe share, the draft floor and the pipe are measured through one engine (per-request `strata_tune` keys); the
worker count needs a restart per value.  The first two and the workers by decode speed; the pipe by read speed.

A setting is kept only when it beats the default by more than MIN_GAIN in an interleaved re-measurement - the
adaptive expert tier and the OS make single measurements noisy by a few percent.

The driver writes what it kept into the machine tuning profile (var/tuning/<device-key>.toml, CFG-6) under the
guardrails (profile.py: pcie_frac, spec_min_p, cpu_workers, prefill_pipe are exact choices; anything else is
rejected with one line).  tools/calibrate.py stays beside this as a thin shim that prints the new command:

    python tools/calibrate_driver.py strata <strata-*.json>
"""
from __future__ import annotations

import json
import statistics
import threading
import time
from pathlib import Path

MIN_GAIN = 0.03                    # a setting must beat the default by this much to be kept
PCIE_FRACS = (0.0, 0.2, 0.35, 0.55, 0.75)
SPEC_MIN_PS = (0.3, 0.5, 0.7)
MAX_NEW = 128
PIPES = (1.0, 300.0, 500.0, 1000.0, 1536.0)   # --prefill-pipe candidates (1: today's chunks evened out)
PIPE_TOKENS = 8192                             # the read the pipe is measured on: several chunks at any candidate
PROMPTS = (
    "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests.",
    "Explain in two paragraphs how a refrigerator moves heat from inside to outside.",
    "List twelve European capitals with one sentence about each.",
)


def chat_ids(tok, text: str) -> list[int]:
    return tok.encode(f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                      parse_special=True)


def arg_value(args: list[str], flag: str) -> str | None:
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


def with_arg(args: list[str], flag: str, value: str | None) -> list[str]:
    """`args` with `flag value` set (replaced if present), or removed when value is None."""
    out = list(args)
    if flag in out:
        i = out.index(flag)
        del out[i:i + 2]
    if value is not None:
        out += [flag, value]
    return out


def worker_candidates(default: int) -> list[int]:
    """The engine's own count, and fewer: two thirds and a half (at least 2), without repeats."""
    c = [default]
    for w in (round(default * 2 / 3), round(default / 2)):
        if w >= 2 and w not in c:
            c.append(w)
    return c


def pick(measured: dict, default_key, min_gain: float = MIN_GAIN):
    """The key with the best median tok/s, or `default_key` unless the best beats it by more than min_gain."""
    med = {k: statistics.median(v) for k, v in measured.items() if v}
    if not med or default_key not in med:
        return default_key
    best = max(med, key=med.get)
    return best if med[best] > med[default_key] * (1.0 + min_gain) else default_key


class Session:
    """One running engine: measure decode tok/s for a setting (the median of the prompts' rates)."""

    def __init__(self, engine, ids_list):
        self.engine = engine
        self.ids_list = ids_list

    def rate(self, tune: dict | None = None) -> float:
        rates = []
        for ids in self.ids_list:
            sampling = {"temperature": 0}
            if tune:
                sampling["strata_tune"] = tune
            n = sum(1 for t in self.engine.generate(ids, MAX_NEW, sampling, threading.Event()) if t is not None)
            ms = (self.engine.last or {}).get("decode_ms") or 0.0
            if n > 8 and ms > 0:
                rates.append(n / (ms / 1000.0))
        return statistics.median(rates) if rates else 0.0

    def read_rate(self, ids, tune: dict) -> float:
        """Prompt read tok/s of `ids` (read fresh: they start with a nonce) under `tune`; 0.0 when it did not read."""
        sampling = {"temperature": 0, "strata_tune": tune, "strata_checkpoint": False}
        for _ in self.engine.generate(ids, 1, sampling, threading.Event()):
            pass
        last = self.engine.last or {}
        n, ms = last.get("prompt_read") or last.get("prompt_tokens") or 0, last.get("prompt_ms") or 0.0
        return n / (ms / 1000.0) if n > 0 and ms > 0 else 0.0

    def warm_up(self, rounds: int = 2):
        for _ in range(rounds):
            self.rate()


def run(cfg: dict, say=print, start_engine=None, config_path=None) -> dict:
    """Measure on the engine `cfg` describes; returns {"settings": {flag: value}, "report": {...}}.
    `start_engine(args)` returns a started engine (serve.server.StrataEngine or a stand-in in tests).
    `config_path` (the config's file on disk) is what the started engine's "settings" block is read from when this
    run builds its own start_engine - the one builder tools/settings_schema.py's qfn_settings_args appends
    --settings-file <the absolute path>, the path never the values (GitHub #33: without it a key in the block is
    OFF in the tuning sweep too, and the kept --pcie-frac / --spec-min-p / --pool-workers are measured with the
    block off); None leaves the block off, as before.  A bad block raises SettingsError before the first start."""
    if start_engine is None:
        from serve.server import StrataEngine, child_env
        settings_argv: list = []
        if config_path is not None:
            import settings_schema
            settings_argv = settings_schema.qfn_settings_args(cfg, config_path)

        def start_engine(args):
            return StrataEngine(cfg["exe"], list(args) + settings_argv, cwd=cfg.get("cwd"), log=cfg.get("log"),
                                env=child_env(cfg))
    import strata_tokenizer as ST
    tpath = Path(cfg["tokenizer"])
    vocab = json.loads((tpath / "vocab.json").read_text(encoding="utf-8"))
    toks = [None] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t
    tok = ST.Tokenizer(toks, (tpath / "merges.txt").read_text(encoding="utf-8").split("\n"),
                       json.loads((tpath / "token_type.json").read_text()))
    ids_list = [chat_ids(tok, p) for p in PROMPTS]
    args = list(cfg["args"])
    split = isinstance(cfg.get("gpu"), list) and len(cfg["gpu"]) > 1
    if split and "--layer-split" not in args:   # several cards: measured as it runs
        args += ["--layer-split", str(cfg.get("layer_split") or "auto")]
    long_ids = (lambda nonce: long_prompt(tok, nonce)) if split and "--prefill-pipe" in args else None
    return measure(args, ids_list, start_engine, say, long_ids=long_ids)


def pipe_number(v: str | None) -> float | None:
    """A config's --prefill-pipe as a number; None for `auto[:SEED]` (the engine measures its own, so --calibrate
    leaves it) and anything unreadable."""
    try:
        return float(v) if v is not None else None
    except ValueError:
        return None


def long_prompt(tok, nonce: int, n: int = PIPE_TOKENS) -> list[int]:
    """~n tokens of numbered sentences, led by `nonce` so no conversation cache holds a prefix of it."""
    head = f"Request {nonce}. Summarize the following notes in one line.\n"
    lines, i = [], 0
    while True:
        lines.append(f"Note {i}: " + PROMPTS[i % len(PROMPTS)])
        i += 1
        if i % 64 == 0 and len(chat_ids(tok, head + "\n".join(lines))) >= n:
            return chat_ids(tok, head + "\n".join(lines))


def pipe_sweep(s: "Session", long_ids, d_pipe: float, say=print) -> tuple[float, dict, dict]:
    """--prefill-pipe on a layer split: each candidate's ~8K read once, then the best against the config's own
    (`d_pipe`) interleaved, three times each.  Returns (chosen, sweep, confirm)."""
    nonce = iter(range(1, 1_000_000))
    s.read_rate(long_ids(next(nonce)), {"prefill_pipe": d_pipe})   # (the first read pays the buffers' set-up)
    by_pipe = {}
    for r in sorted(set(PIPES) | {d_pipe}):
        by_pipe[r] = [s.read_rate(long_ids(next(nonce)), {"prefill_pipe": r})]
        say(f"    prompt pipe {r:g}: {by_pipe[r][0]:.0f} tok/s read")
    best = max(by_pipe, key=lambda k: by_pipe[k][0])
    confirm = {d_pipe: [], best: []}
    if best != d_pipe:
        for _ in range(3):
            for k in (d_pipe, best):
                confirm[k].append(s.read_rate(long_ids(next(nonce)), {"prefill_pipe": k}))
    return (pick(confirm, d_pipe) if best != d_pipe else d_pipe), by_pipe, confirm


def measure(base_args: list[str], ids_list, start_engine, say=print, long_ids=None) -> dict:
    t0 = time.time()
    report: dict = {}
    say("  Loading the model for the measurements ...")
    base_args = apply(base_args, {})                   # the product defaults: what the measurements must beat
    eng = start_engine(base_args)
    try:
        info = dict(getattr(eng, "info", {}) or {})
        d_pcie = float(info.get("pcie_frac", 0.55))
        d_minp = float(info.get("spec_min_p", 0.5))
        d_workers = int(info.get("pool_workers", 0)) or None
        s = Session(eng, ids_list)
        s.warm_up()
        # 1. the PCIe share, at the default draft floor
        by_pcie = {}
        for f in sorted(set(PCIE_FRACS) | {round(d_pcie, 2)}):
            by_pcie[f] = [s.rate({"pcie_frac": f, "spec_min_p": d_minp})]
            say(f"    PCIe share {f:.2f}: {by_pcie[f][0]:.1f} tok/s")
        best_pcie = max(by_pcie, key=lambda k: by_pcie[k][0])
        # 2. the draft floor, at that share
        by_minp = {}
        for p in sorted(set(SPEC_MIN_PS) | {round(d_minp, 2)}):
            by_minp[p] = [s.rate({"pcie_frac": best_pcie, "spec_min_p": p})]
            say(f"    draft floor {p:.2f}: {by_minp[p][0]:.1f} tok/s")
        best_minp = max(by_minp, key=lambda k: by_minp[k][0])
        # 3. the winner against the default, interleaved, three times each
        dflt, cand = (round(d_pcie, 2), round(d_minp, 2)), (best_pcie, best_minp)
        confirm = {dflt: [], cand: []}
        if cand != dflt:
            for _ in range(3):
                for k in (dflt, cand):
                    confirm[k].append(s.rate({"pcie_frac": k[0], "spec_min_p": k[1]}))
        chosen = pick(confirm, dflt) if cand != dflt else dflt
        pipe = None
        d_pipe = pipe_number(arg_value(base_args, "--prefill-pipe"))
        if long_ids is not None and d_pipe is None and arg_value(base_args, "--prefill-pipe") is not None:
            say("    prompt pipe: --prefill-pipe auto - the engine measures it itself, not swept here")
        if long_ids is not None and d_pipe is not None:
            pipe, by_pipe, pconf = pipe_sweep(s, long_ids, d_pipe, say)
            report.update(pipe_sweep={f"{k:g}": v for k, v in by_pipe.items()},
                          pipe_confirm={f"{k:g}": v for k, v in pconf.items()})
            pipe = None if pipe == d_pipe else pipe
        report.update(default={"pcie_frac": dflt[0], "spec_min_p": dflt[1], "pool_workers": d_workers},
                      pcie_sweep={str(k): v for k, v in by_pcie.items()},
                      min_p_sweep={str(k): v for k, v in by_minp.items()},
                      confirm={f"{k[0]}/{k[1]}": v for k, v in confirm.items()})
    finally:
        close(eng)
    settings = {}
    if pipe is not None:                               # (kept in the config's args: not a DEFAULTS reset)
        settings["--prefill-pipe"] = f"{pipe:g}"
    if chosen != dflt:
        settings["--pcie-frac"] = f"{chosen[0]:.2f}"
        settings["--spec-min-p"] = f"{chosen[1]:.2f}"
    base_rate = statistics.median(confirm[chosen]) if confirm.get(chosen) else None
    # 4. fewer CPU workers (a restart each), with the chosen settings
    if d_workers and len(worker_candidates(d_workers)) > 1:
        tuned = with_arg(with_arg(base_args, "--pcie-frac", f"{chosen[0]:.2f}"), "--spec-min-p", f"{chosen[1]:.2f}")
        by_workers = {}
        for w in worker_candidates(d_workers):
            say(f"  Measuring with {w} CPU workers (restarts the engine) ...")
            e = start_engine(with_arg(tuned, "--pool-workers", None if w == d_workers else str(w)))
            try:
                sw = Session(e, ids_list)
                sw.warm_up(1)
                by_workers[w] = [sw.rate(), sw.rate()]
                say(f"    {w} workers: {statistics.median(by_workers[w]):.1f} tok/s")
            finally:
                close(e)
        w_best = pick(by_workers, d_workers)
        report["workers"] = {str(k): v for k, v in by_workers.items()}
        if w_best != d_workers:
            settings["--pool-workers"] = str(w_best)
            base_rate = statistics.median(by_workers[w_best])
        elif by_workers.get(d_workers):
            base_rate = statistics.median(by_workers[d_workers])
    report["seconds"] = round(time.time() - t0)
    report["tok_s"] = round(base_rate, 1) if base_rate else None
    return {"settings": settings, "report": report}


def close(eng):
    proc = getattr(eng, "proc", None)
    if proc is None:
        return
    try:
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.stdin.close()
        proc.wait(60)
    except Exception:
        proc.kill()


DEFAULTS = {"--pcie-frac": None, "--spec-min-p": "0.5", "--pool-workers": None}   # None: the engine's own choice


def apply(args: list[str], settings: dict) -> list[str]:
    """`args` with the calibrated settings; a setting the calibration did not change goes back to the product
    default (setup's --spec-min-p 0.5, the engine's own PCIe share and worker count), so an older calibration's
    values never linger."""
    out = list(args)
    for flag, default in DEFAULTS.items():
        out = with_arg(out, flag, settings.get(flag, default))
    for flag, value in settings.items():               # (--prefill-pipe: a measured value replaces the setup's)
        if flag not in DEFAULTS:
            out = with_arg(out, flag, value)
    return out