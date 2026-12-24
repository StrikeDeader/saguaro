#!/usr/bin/env python3
"""tools/card_tests/dflash_vs_mtp.py - the X12 card check as a tool: on one card, does a GLM-5.3-Flash config
answer the SAME and how fast, drafting with a DFlash2 drafter versus the MTP block (a single card: versus not
drafting, which is what the engine does with the MTP block there)?

    ./tools/card_tests/dflash_vs_mtp.py CONFIG --port 8091 --drafter DFLASH.gguf
                                               [--max-tokens 200] [--out scratch/dflash-vs-mtp]

Upstream Maya offers the DFlash2 drafter on sm_80+ only: its drafting was measured on the int8 tensor-core GEMVs
(glm_fast.cu mma_arch = compute capability >= 8).  The drafter itself runs on every card from Pascal up - below
sm_80 its GEMVs take the dp4a kernels, on HIP the RDNA / tiled ones (the mma kernels are CUDA-only, guarded
__CUDA_ARCH__ >= 800 && !MAYA_USE_HIP); what is unknown is whether it is FASTER than the MTP block there, and
whether it runs at all on a card it was never offered on (a Tesla P40, a Turing card, an RDNA4 GPU).  The switch
SAGUARO_GLM_DFLASH_TEST makes it selectable in a config on those cards (saguaro.py dflash_test_allowed); this tool
times it on the card the manager points a build at.  No download: --drafter names the GGUF already on the box.

The tool runs the SAME config twice on one port, a test copy of it each time (cardrun: its own log and session
folder, no api_key, the TEST build's exe when SAGUARO_TEST_EXE names one), and asks each run a short code question
and a short chat question greedily:

  * mtp      - the config without --dflash (the engine's MTP block, or no drafting at all on one card)
  * dflash2  - the same config with --dflash <drafter>

For each run it reads the engine's own facts out of its log: the INFO line's `mtp=` / `dflash=` (which drafter is
live), and the DONE lines' drafts accepted / offered and the decode time, so PASS rests on the engine's counters,
not on a guess.

PASS (one line): the DFlash2 run loaded the drafter (INFO dflash=1) and actually drafted (drafts offered and kept
both above 0) and both questions answered to a natural stop; the MTP run shows dflash=0 (so it is --dflash that
turned drafting on, nothing else); and the two runs' answers match (a drafter only proposes - the model verifies -
so DFlash2 must give the MTP run's exact answers).  The tokens/s of each run, the drafts kept, the answer-equality
and the speed delta ride along as the evidence: a DFlash2 answer that is correct but SLOWER is still a PASS here -
this check proves the drafter runs and is lossless on the card; whether it wins is the number the manager reads.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun                     # noqa: E402

# one short code question and one short chat question, greedy - the same two asked of both runs
CODE_PROMPT = "Write a Python function `fizzbuzz(n)` that returns a list of the strings for 1..n " \
              "(multiples of 3 -> 'Fizz', of 5 -> 'Buzz', of both -> 'FizzBuzz'). Code only."
CHAT_PROMPT = "In two sentences, what does a graphics card's VRAM do, and why does a large language model care?"
PROMPTS = [("code", CODE_PROMPT), ("chat", CHAT_PROMPT)]

# the engine's INFO line carries the live drafters: `... mtp=%d dflash=%d ...` (src/program/generate.cpp)
INFO_RE = re.compile(r"\bmtp=(\d+)\b.*\bdflash=(\d+)\b")
# the engine's DONE line: DONE generated prompt_tokens prompt_ms decode_ms finish accepted offered reused [...]
DONE_RE = re.compile(r"^DONE\s+(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\d+)\s+(\d+)")


def drop_flag(args: list, flag: str) -> list:
    """args with `flag` and its value gone (a valueless flag drops alone)."""
    out, i = [], 0
    while i < len(args):
        if args[i] == flag:
            i += 2 if i + 1 < len(args) and not str(args[i + 1]).startswith("-") else 1
            continue
        out.append(args[i])
        i += 1
    return out


def variant_args(base_args: list, drafter: str) -> dict:
    """The two runs' args from one config's: --dflash dropped for the MTP run, set to the drafter for DFlash2."""
    mtp = drop_flag(list(base_args), "--dflash")
    return {"mtp": mtp, "dflash2": mtp + ["--dflash", str(drafter)]}


def baseline_label(cfg: dict) -> str:
    """What the MTP run actually drafts with: one GPU decodes without the MTP block (the verify rows' experts cost
    more than the drafts save), so there the fair name is 'no drafting'; two or more draft with the MTP block
    (the same split speed_calibration makes, saguaro.py speed_calibration)."""
    return "no drafting" if len(cfg.get("gpu") or [0]) < 2 else "the MTP block"


def max_context_of(args: list, default: int = 32768) -> int:
    for flag in ("--max-context", "--ctx"):
        if flag in args and args.index(flag) + 1 < len(args) and str(args[args.index(flag) + 1]).isdigit():
            return int(args[args.index(flag) + 1])
    return default


def parse_facts(engine_log: str, answers: list) -> dict:
    """The engine's own numbers for one run, read out of its log (the INFO drafter flags + the DONE draft counters
    and decode time) and the answers we collected.  A recorded log and a list of (text, finish) is what the CPU
    test feeds this, so the verdict is pinned by the snippets, not a live engine."""
    info = INFO_RE.search(engine_log)
    gen = dec_ms = offered = accepted = done = 0
    for line in engine_log.splitlines():
        m = DONE_RE.match(line)
        if not m:
            continue
        done += 1
        gen += int(m.group(1))
        try:
            dec_ms += float(m.group(4))
        except ValueError:
            pass
        accepted += int(m.group(6))
        offered += int(m.group(7))
    return {"mtp": int(info.group(1)) if info else None,
            "dflash": int(info.group(2)) if info else None,
            "generated": gen, "decode_ms": dec_ms, "done_lines": done,
            "drafts_offered": offered, "drafts_accepted": accepted,
            "answers": [a for a, _ in answers],
            "answered": bool(answers) and all(a.strip() for a, _ in answers)
                         and all(f == "stop" for _, f in answers) and done >= len(answers)}


def tok_s(facts: dict) -> float | None:
    """Decode tokens/s from the run's DONE totals (generated tokens over the decode milliseconds); None when the
    engine reported no decode time (nothing drafted, or a run that never reached a DONE line)."""
    if facts.get("decode_ms", 0) and facts.get("generated", 0):
        return facts["generated"] / (facts["decode_ms"] / 1000.0)
    return None


def one_run_line(tag: str, facts: dict) -> str:
    ts = tok_s(facts)
    return (f"{tag}: dflash={facts['dflash']} mtp={facts['mtp']} "
            f"drafts {facts['drafts_accepted']}/{facts['drafts_offered']} kept/offered "
            f"{(f'{ts:.1f} tok/s' if ts is not None else 'no tok/s')}")


def compare(mtp: dict, dflash: dict, base_label: str) -> tuple:
    """(ok, the one-line evidence) from the two runs' facts.  PASS: DFlash2 loaded and drafted and answered, the MTP
    run stayed off, and the answers match (drafting is lossless).  The speed delta is reported, never required."""
    bad = []
    if dflash.get("dflash") != 1:
        bad.append(f"DFlash2 run did not load the drafter (INFO dflash={dflash.get('dflash')}): the drafter did not "
                   f"run on this card - check the engine log")
    if not dflash.get("answered"):
        bad.append("DFlash2 run did not answer both questions to a natural stop")
    if dflash.get("drafts_offered", 0) <= 0:
        bad.append("DFlash2 drafted no tokens (drafts_offered 0): it loaded but never proposed")
    if dflash.get("drafts_accepted", 0) <= 0:
        bad.append("no DFlash2 draft was accepted (drafts_accepted 0): the drafter's proposals never matched")
    if mtp.get("dflash") == 1:
        bad.append("the MTP run also shows dflash=1: --dflash was not dropped, the two runs are the same run")
    if not mtp.get("answered"):
        bad.append(f"the {base_label} run did not answer both questions to a natural stop"
                   if base_label == "no drafting" else f"{base_label} run did not answer both questions to a "
                                                        "natural stop")
    if dflash.get("answered") and mtp.get("answered") and dflash["answers"] != mtp["answers"]:
        bad.append("the answers differ between the runs: a drafter only proposes and the model verifies, so DFlash2 "
                   "must give the baseline's exact tokens")
    t_m, t_d = tok_s(mtp), tok_s(dflash)
    if t_m is not None and t_d is not None and t_m > 0:
        gain = (t_d - t_m) / t_m * 100.0
        speed = f"DFlash2 {t_d:.1f} vs {base_label} {t_m:.1f} tok/s ({gain:+.0f}%)"
    else:
        speed = f"DFlash2 {t_d if t_d is not None else '?'} vs {base_label} {t_m if t_m is not None else '?'} tok/s"
    same = (dflash["answers"] == mtp["answers"]) if (mtp.get("answered") and dflash.get("answered")) else None
    line = "; ".join([one_run_line(base_label, mtp), one_run_line("DFlash2", dflash),
                      speed, f"answers {'match' if same else ('differ' if same is False else 'not compared')}"])
    return (not bad, ("; ".join(bad) + " | " + line) if bad else line)


def run_variant(name: str, cfg: dict, out: Path, port: int, exe: str, max_tokens: int) -> dict:
    """One run of the comparison: a test copy of `cfg` on `port` with its own out folder, asked PROMPTS greedily;
    returns its parse_facts.  The caller stops the server; this starts it and returns the facts (raises on a dead
    load, which main turns into a FAIL)."""
    out.mkdir(parents=True, exist_ok=True)
    tc = cardrun.test_config(cfg, out, port, exe=exe)
    sess = out / "sessions"
    if sess.is_dir():
        import shutil
        shutil.rmtree(sess)
    sess.mkdir(exist_ok=True)
    cfg_path = out / "config.json"
    cfg_path.write_text(json.dumps(tc, indent=1), encoding="utf-8")
    mc = max_context_of(tc.get("args") or [])
    srv = cardrun.CardServer(cfg_path, port, out)
    try:
        srv.start()
        srv.wait_ready()
        model = cardrun.model_id(port)
        answers = []
        for _tag, text in PROMPTS:
            pc, _ = cardrun.tokenize_count(port, [{"role": "user", "content": text}])
            why = cardrun.context_guard(mc, pc, max_tokens)
            if why:
                raise RuntimeError(f"{name}: {why}")
            reply = cardrun.ask(port, {"model": model, "temperature": 0, "max_tokens": max_tokens,
                                       "messages": [{"role": "user", "content": text}]})
            got, finish, _ = cardrun.answer_of(reply)
            answers.append((got, finish))
        return parse_facts(srv.read_engine_log(), answers)
    finally:
        srv.stop()


def main(argv: list) -> int:
    a = cardrun.parse_common("dflash-vs-mtp", argv, desc=__doc__, extra=[
        (["--drafter"], {"default": None, "help": "the DFlash2 GGUF on this box (default: the config's own --dflash)"}),
        (["--max-tokens"], {"type": int, "default": 200, "help": "each question's answer cap"}),
    ])
    out = Path(a.out)
    if str(out) in ("", ".", ".."):
        print("--out wants a dedicated folder, not '%s'" % a.out, file=sys.stderr)
        return 2
    try:
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
        if cardrun.family_of(cfg) != "glm":
            raise ValueError(f"this check is for the GLM engine (the DFlash2 drafter); {a.config} is "
                             f"{cardrun.family_of(cfg)}")
        drafter = a.drafter
        ca = cfg.get("args") or []
        if not drafter and "--dflash" in ca[:-1]:
            drafter = ca[ca.index("--dflash") + 1]      # the drafter the config already drafts with
        if not drafter:
            raise ValueError("no drafter to test with: pass --drafter DFLASH.gguf (no download) or keep a --dflash "
                             "in the config")
        if not Path(drafter).is_file():
            raise ValueError(f"the drafter is not on this PC: {drafter} (the check does not download it)")
        exe = cardrun.test_exe(cfg)
        label = baseline_label(cfg)
        print(f"dflash-vs-mtp: config {a.config} on :{a.port}, exe {exe}, drafter {drafter}, "
              f"baseline '{label}', out {out}", flush=True)
        args = variant_args(cfg.get("args") or [], drafter)
        results = {}
        for name in ("mtp", "dflash2"):
            run_cfg = json.loads(json.dumps(cfg))
            run_cfg["args"] = args[name]
            print(f"dflash-vs-mtp: starting the {name} run ...", flush=True)
            results[name] = run_variant(name, run_cfg, out / name, a.port, exe, a.max_tokens)
    except Exception as e:
        return cardrun.verdict(False, f"{type(e).__name__}: {e}")
    ok, line = compare(results["mtp"], results["dflash2"], label)
    return cardrun.verdict(ok, line)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
