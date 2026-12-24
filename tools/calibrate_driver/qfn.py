"""tools/calibrate_driver/qfn.py - the "qfn" family of the one calibrate driver (P6 item 4).

The old tools/qfn_calibrate.py's measurement, kept whole - QFN's drafter check: does the Lamina MTP layer
make THIS PC faster?  (saguaro.py's --calibrate and --speed-calibration on a Qwen3.8-Flash-Next config.)

The server always loads the Lamina draft layer - the folder the config's --mtp names (tools/qfn/download.json's
"mtp"); its drafts are turned off with --mtp-max-t 1 (windows of one token, prompt-lookup drafts only).  Whether
the drafts pay off depends on the PC: how much of the model the GPUs' memory holds, and on the CPU, the RAM and
the SSD.  So it is measured here, like CYBER-FROST's MTP check and DeepSeek's DSpark check (the ds4 family), on
the same harness (the draft family: the same warm-up and questions, the sustained speed):

  - the config twice: drafting ON (its own --mtp args as they stand) and OFF (--mtp-max-t 1) - one engine start
    each through QFN's batch driver (serve/qfn_engine.py, the way serve/server.py's start_qfn starts it);
  - first a warm-up that is not counted, then fresh questions about a document, each answered at length, until
    each side has written MIN_TOKENS tokens: its speed is all those tokens over all the time spent writing them;
  - the drafts are kept only when they win by more than MIN_GAIN - a tie keeps decoding without them;
  - the engine reads a copy of this PC's expert profile and writes back to the copy only: the calibration's
    answers do not lead the next start's placement.

A drafter choice is a config decision, not a tuning-table field (D-024's guardrails name exact tuning fields
only): this family writes no machine-profile row - the driver says so in one line - and the caller keeps the
answer where it always did (the config's installer block).  QFN's hardware tuning (the PCIe share, the draft
floor, the CPU workers, the prefill pipe) is the strata family's, which QFN's --calibrate runs before this one.
tools/qfn_calibrate.py stays beside this as a thin shim that prints the new command:

    python tools/calibrate_driver.py qfn <saguaro-qwen3.8-flash-next-*.json>
"""
from __future__ import annotations

import copy
import shutil
import tempfile
from pathlib import Path

import calibrate_draft as CD          # noqa: E402  (requests, measure: the same warm-up and questions as the others')
import calibrate_driver.draft as D    # noqa: E402  (the harness's own module: the sustained-speed numbers it reads)

MIN_GAIN = 0.03            # the drafts must beat no-drafting by this much (CYBER-FROST's MTP check uses 3% too)
MIN_TOKENS = 1024          # tokens each side writes after its warm-up (the DSpark check's number)
DOC_TOKENS = 512           # the document's length (each question reads it again: kept short)


def option(args: list, name: str) -> str | None:
    return args[args.index(name) + 1] if name in args[:-1] else None


def without(args: list, name: str) -> list:
    out = list(args)
    while name in out[:-1]:
        i = out.index(name)
        del out[i:i + 2]
    return out


def mtp_dir(cfg: dict) -> Path | None:
    """The MTP drafter this config drafts with, as its own --mtp arg names it: the Lamina folder (the setup downloads
    it into its models folder; the live configs name it by hand - ./ref/*.json) or Qwen4's MTP GGUF (the engine builds
    its drafter from the file at load).  None: no --mtp in its args at all."""
    args = [str(x) for x in (cfg.get("args") or [])]
    d = option(args, "--mtp")
    return Path(d) if d else None


def has_drafter(cfg: dict) -> bool:
    """The config's --mtp drafter on this PC: the Lamina folder with its files (dense.txt is the layer's index - every
    Lamina download of it carries it, tools/qfn/download.json), or Qwen4's MTP GGUF (the file the engine builds the
    drafter from at load)."""
    d = mtp_dir(cfg)
    return d is not None and ((d / "dense.txt").is_file() or d.is_file())


def with_drafting(cfg: dict, on: bool) -> dict:
    """The config drafting with the Lamina layer (on: its --mtp args as they stand) or without its drafts (off:
    --mtp-max-t 1 - the drafter stays loaded, its windows hold one token, only prompt-lookup drafts run)."""
    out = copy.deepcopy(cfg)
    args = [str(x) for x in (out.get("args") or [])]
    args = without(args, "--mtp-max-t")
    if not on:
        args += ["--mtp-max-t", "1"]
    out["args"] = args
    return out


def profile_copy(cfg: dict, tmp: Path) -> dict:
    """The config reading (and saving back) a copy of this PC's expert profile in `tmp`: the calibration's
    answers neither lead the next start's placement nor overwrite what the runs learned."""
    out = copy.deepcopy(cfg)
    args = [str(x) for x in (out.get("args") or [])]
    if not any(f in args[:-1] for f in ("--expert-profile", "--expert-profile-save")):
        return out
    dst = tmp / "expert-profile.bin"
    src = option(args, "--expert-profile")
    if src and src != "none" and Path(src).is_file() and not dst.exists():
        shutil.copyfile(src, dst)
    for flag in ("--expert-profile", "--expert-profile-save"):
        if flag in args[:-1]:
            args = without(args, flag) + [flag, str(dst)]
    out["args"] = args
    return out


def decide(off: float, on: float, min_gain: float = MIN_GAIN) -> str:
    """Which side the measurements keep: "on" when the drafts beat no-drafting by more than `min_gain`, else
    "off" - a tie keeps decoding without drafts, as the other engines' speed calibrations do."""
    return "on" if off > 0 and on > off * (1.0 + min_gain) else "off"


def start_qfn_engine(cfg: dict, config_path=None):
    """`start_engine` for both calibration harnesses: the draft family's hands it the config of the side it measures,
    the strata family's the args list; either way it starts QFN the way its server does (serve/server.py's start_qfn):
    the batch driver serve/qfn_engine.py, its engine_args (the config's, the layer split, --batch from "parallel",
    --pool-cores, the draft settings), the config's "settings" block as --settings-file when `config_path` names the
    config on disk (the path, never the values - GitHub #33: without it a key in the block is OFF in the calibration
    too), and its child_env."""

    def start(side):
        c = dict(side) if isinstance(side, dict) else {**cfg, "args": list(side)}
        c = {**c, "args": [str(x) for x in c.get("args") or []]}
        from serve import qfn_engine as QE
        argv = QE.engine_args(c)
        if config_path is not None:
            import settings_schema
            argv += settings_schema.qfn_settings_args(c, config_path)
        return QE.StrataEngine(c["exe"], argv, cwd=c.get("cwd"), log=c.get("log"), env=QE.child_env(c))

    return start


def run(cfg: dict, say=print, start_engine=None, config_path=None) -> dict:
    """Both sides measured, without the drafts first: {"off": {...}, "on": {...}, "keep": "on" or "off", "gain":
    the drafts' speed over no-drafting's - 1}.  `start_engine(cfg)` returns a started engine (a stand-in in
    tests).  Raises when a side could not be measured.
    The harness's sustained-speed numbers are this family's (MIN_TOKENS/DOC_TOKENS) for the two sides' runs, as
    the old tool set them on the harness module; the harness itself is reached through calibrate_draft, so the
    patches a test sets there (requests, measure) reach this run exactly as the old module-global calls did.
    `config_path` (the config's file on disk) is what the started engine's "settings" block is read from when this
    run builds its own start_engine - None leaves the block off, as before."""
    if start_engine is None:
        start_engine = start_qfn_engine(cfg, config_path)
    saved = D.MIN_TOKENS, D.DOC_TOKENS
    D.MIN_TOKENS, D.DOC_TOKENS = MIN_TOKENS, DOC_TOKENS
    res: dict = {}
    try:
        warm, questions, n_doc = CD.requests(cfg)
        for i, (key, on, label) in enumerate((("off", False, "without drafting"), ("on", True, "the MTP drafter"))):
            with tempfile.TemporaryDirectory(prefix="qfn-speed-") as tmp:   # (each side from the PC's own profile)
                c = profile_copy(with_drafting(cfg, on), Path(tmp))
                res[key] = CD.measure(c, label, warm, questions, n_doc, start_engine, say, f"[{i + 1}/2] ")
    finally:
        D.MIN_TOKENS, D.DOC_TOKENS = saved
    for key, label in (("off", "without drafting"), ("on", "the MTP drafter")):
        if res[key]["tokens"] < MIN_TOKENS // 2:
            raise RuntimeError(f"{label} wrote only {res[key]['tokens']} tokens: too few for a sustained speed")
    o, d = res["off"]["tok_s"], res["on"]["tok_s"]
    res["keep"] = decide(o, d)
    res["gain"] = round(d / o - 1.0, 3) if o > 0 else None
    return res