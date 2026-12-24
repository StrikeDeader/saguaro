#!/usr/bin/env python3
"""tools/card_tests/spec_pipe_exact.py - the spec-pipe exactness card check: with the spec_pipe setting on, does
a two-card layer split answer the SAME, and what did the window ahead keep?

    ./tools/card_tests/spec_pipe_exact.py CONFIG --port 8095
    ./tools/card_tests/spec_pipe_exact.py CONFIG --port 8095 --prompts prompts.jsonl --max-tokens 900
    SAGUARO_TEST_EXE=scratch/build-spec-pipe/qfn/saguaro-qfn ./tools/card_tests/spec_pipe_exact.py CONFIG --port 8095

Issue #17's port (PLAN-port-spec-pipe step 2) claims identical text: the author's 14 of 14 long greedy
requests, on 2x P40.  This is the card half of that check (the CPU half - the rollback state's positions
and counts, and the source-shape pins - is tools/test_spec_pipe_rollback.py).  It runs the SAME config
twice on one port, a test copy of it each time (cardrun: its own log and session folder, no api_key, the
TEST build's exe when SAGUARO_TEST_EXE names one):

  * off - the config with settings.spec_pipe false (the key unset is the same arm: off by default)
  * on  - the same with settings.spec_pipe true and spec_pipe_adapt 0.8, the issue's own test setting
    (more tuning rides along with --env KEY=VALUE for the env knobs that are still env)

and asks each run the same prompts greedily, one at a time - the pipe acts only while ONE conversation
decodes alone, so the runs never overlap.  The prompts: the four kinds the issue's table has (code, prose,
JSON, and a copy - a block the answer repeats verbatim, which is where the guess path's copied-text match
fires), or --prompts FILE (a JSON array of strings, or JSONL, one prompt per line).

PASS rests on the engine's own facts:
  * the on-run's start line says "spec_pipe: ACTIVE" - a "not taken" line FAILS the check with the
    engine's reason (the pipe needs a two-card split: --batch 2 or more in two groups, one stage pair; a
    4-card config says so here, and the N-card design - the plan's step 3 - is what would lift it);
  * the on-run's log carries the batch summary's window-ahead line - on an ACTIVE run its absence FAILS
    the check: without it nothing proves a window actually started ahead (the batch never went idle, or
    the run ended before the summary), and the ACTIVE line plus identical answers alone prove nothing;
  * both runs answered every prompt (no empty answer, no error finish);
  * every answer is BYTE-IDENTICAL between the arms - a guess the verdict rejects is rolled back, so the
    tokens cannot move (the author's check; this is its observable form).

The engine's own counters ride along as evidence, not gates: the batch summary's
"spec_pipe: N windows started ahead (M from copied text), K kept (P%)" line's numbers (the keep
rate is the gain's driver - the issue's table: copy ~94 %, prose ~35 %) and each run's rows/s line.

NOT covered here, said so: the author's state-fingerprint check compared the state after each verdict
(recurrent state, indexer tail, pooled keys, the last 24 K/V cells in VRAM and RAM, n-gram history) against
a build that never started a window ahead.  The engine exposes none of that - no hook writes those
fingerprints - so byte-identical greedy answers across long runs are the proxy available without engine
instrumentation; an internal fingerprint hook would be the follow-up if a divergence ever shows.

Needs: the model set up, the cards free, the port free.  Everything it writes lands under --out.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun                     # noqa: E402

# the start line the engine writes when the setting is on (generate.cpp's spec_pipe block): ACTIVE, or the
# gate that refuses it named with the reason
START_RE = re.compile(r"saguaro generate: spec_pipe(?: is on but not taken - (.+)|: ACTIVE)")
# the batch summary's window-ahead line (generate.cpp's idle block)
SUMMARY_RE = re.compile(r"spec_pipe: (\d+) windows started ahead \((\d+) from copied text\), "
                        r"(\d+) kept \((\d+)%\)")

# the issue's four kinds, greedy: code, prose, JSON, and a copy (the answer repeats a block verbatim - the
# guess path's copied-text match is what fires there, the issue's biggest gain)
COPY_BLOCK = "\n".join(
    f"row {i:03d}: the quick brown fox jumps over the lazy dog while the server counts tokens {i * 7:04d}"
    for i in range(40))
PROMPTS = [
    ("code", "Write a Python function `fib(n)` returning the first n Fibonacci numbers, then a one-line "
             "docstring for it. Code only."),
    ("prose", "In one paragraph, explain what a GPU's tensor cores do and why an older card still serves "
              "well for small models."),
    ("json", 'Reply with ONLY a JSON object with the keys "name" (a string), "count" (an integer) and '
             '"items" (an array of three strings). No prose.'),
    ("copy", "Repeat the following block verbatim, then write the single word DONE on the last line:\n"
             + COPY_BLOCK),
]


def max_context_of(args: list, default: int = 32768) -> int:
    for flag in ("--max-context", "--ctx"):
        if flag in args and args.index(flag) + 1 < len(args) and str(args[args.index(flag) + 1]).isdigit():
            return int(args[args.index(flag) + 1])
    return default


def load_prompts(path: str | None) -> list:
    """--prompts FILE: a JSON array of strings, or JSONL with one prompt string (or {"prompt": ...}) per
    line.  Without it, the built-in four kinds."""
    if not path:
        return PROMPTS
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
        if isinstance(data, list) and all(isinstance(x, str) for x in data):
            return [(f"p{i}", t) for i, t in enumerate(data)]
    except json.JSONDecodeError:
        pass
    out = []
    for i, line in enumerate(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
            out.append((f"p{i}", d["prompt"] if isinstance(d, dict) else str(d)))
        except (json.JSONDecodeError, KeyError, TypeError):
            out.append((f"p{i}", line))
    if not out:
        raise ValueError(f"{path}: no prompts found")
    return out


def arm_overrides(arm: str, extra: list) -> tuple[dict, dict]:
    """The arm's settings-block overrides and its env additions (settings-1311-env-to-toml: the spec-pipe
    family is the config's "settings" block now - the env switch is gone): off = spec_pipe false (the key
    unset is the same arm: off by default), on = the issue's test setting (spec_pipe true,
    spec_pipe_adapt 0.8); --env KEY=VALUE rides on both arms' env - the converted knobs are settings, the
    passthrough carries the env knobs that are still env."""
    settings = {"spec_pipe": arm == "on"}
    if arm == "on":
        settings["spec_pipe_adapt"] = 0.8
    env = {}
    for kv in extra:
        if "=" not in kv:
            raise ValueError(f"--env wants KEY=VALUE, got {kv!r}")
        k, v = kv.split("=", 1)
        env[k] = v
    return settings, env


def run_arm(name: str, cfg: dict, prompts: list, out: Path, port: int, exe: str | None,
            max_tokens: int, settings: dict, env: dict) -> dict:
    """One arm: a test copy of `cfg` with the arm's settings over its own "settings" block and its `env`
    over its own "env", on `port`, asked `prompts` greedily, one at a time.  Returns its answers and the
    engine log's facts."""
    out.mkdir(parents=True, exist_ok=True)
    run_cfg = json.loads(json.dumps(cfg))
    run_settings = dict(run_cfg.get("settings") or {})
    run_settings.update(settings)
    run_cfg["settings"] = run_settings
    run_env = dict(run_cfg.get("env") or {})
    run_env.update(env)
    run_cfg["env"] = run_env
    tc = cardrun.test_config(run_cfg, out, port, exe=exe)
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
        for tag, text in prompts:
            pc, _ = cardrun.tokenize_count(port, [{"role": "user", "content": text}])
            why = cardrun.context_guard(mc, pc, max_tokens)
            if why:
                raise RuntimeError(f"{name}: {why}")
            reply = cardrun.ask(port, {"model": model, "temperature": 0, "max_tokens": max_tokens,
                                       "messages": [{"role": "user", "content": text}]})
            got, finish, _ = cardrun.answer_of(reply)
            answers.append((tag, got, finish))
        log = srv.read_engine_log()
    finally:
        srv.stop()
    start = START_RE.search(log)
    summary = SUMMARY_RE.search(log)
    return {
        "answers": answers,
        "active": bool(start and start.group(1) is None),
        "not_taken": start.group(1) if start else None,
        "no_start_line": start is None,
        "summary": {"launched": int(summary.group(1)), "copy": int(summary.group(2)),
                    "kept": int(summary.group(3)), "pct": int(summary.group(4))} if summary else None,
        "rows_s": re.findall(r"([\d.]+) rows/s", log),
    }


def main(argv: list) -> int:
    a = cardrun.parse_common("spec-pipe-exact", argv, desc=__doc__, extra=[
        (["--prompts"], {"default": None, "help": "a JSON array or JSONL of prompts (default: the built-in four kinds)"}),
        (["--max-tokens"], {"type": int, "default": 400, "help": "each prompt's answer cap (default 400; the issue's long runs went to 900)"}),
        (["--env"], {"action": "append", "default": [], "help": "KEY=VALUE over both arms' env (the env knobs that are still env; the spec-pipe family is the config's settings block now)"}),
    ])
    out = Path(a.out)
    if str(out) in ("", ".", ".."):
        print("--out wants a dedicated folder, not '%s'" % a.out, file=sys.stderr)
        return 2
    try:
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
        if cardrun.family_of(cfg) != "qfn":
            raise ValueError(f"this check is for the Qwen engine (the spec_pipe setting lives in engines/qfn); "
                             f"{a.config} is {cardrun.family_of(cfg)}")
        prompts = load_prompts(a.prompts)
        exe = cardrun.test_exe(cfg)
        print(f"spec-pipe-exact: config {a.config} on :{a.port}, exe {exe}, {len(prompts)} prompts, "
              f"max-tokens {a.max_tokens}, out {out}", flush=True)
        results = {}
        for arm in ("off", "on"):
            print(f"spec-pipe-exact: starting the {arm} arm ...", flush=True)
            arm_settings, arm_env_over = arm_overrides(arm, a.env)
            results[arm] = run_arm(arm, cfg, prompts, out / arm, a.port, exe, a.max_tokens,
                                   arm_settings, arm_env_over)
    except Exception as e:                                    # noqa: BLE001 - the verdict carries the words
        return cardrun.verdict(False, f"{type(e).__name__}: {e}")

    bad, lines = [], []
    on = results["on"]
    if on["not_taken"]:
        bad.append(f"the pipe did not run: spec_pipe is on but not taken - {on['not_taken']} "
                   "(the check needs a two-card split config: --batch 2 or more in two groups, one stage pair)")
    elif on["no_start_line"]:
        bad.append("the on-run's engine log has no spec_pipe start line at all")
    else:
        lines.append("the on-run logged ACTIVE")
    s = on["summary"]
    if s:
        lines.append(f"windows ahead {s['launched']} ({s['copy']} from copied text), kept {s['kept']} ({s['pct']}%)")
        if s["launched"] == 0:
            bad.append("the on-run started no window ahead: the conversations never decoded alone on the "
                       "split while the check asked (the pipe acts only then), so the answers prove nothing")
    elif on["active"]:
        bad.append("the on-run logged ACTIVE but its log has no window-ahead summary line: nothing proves a "
                   "window actually started ahead (the batch never went idle, or the run ended before the "
                   "summary), so the ACTIVE line plus identical answers alone prove nothing")
    else:
        lines.append("no window-ahead summary line in the on-run's log (the batch never went idle, or the "
                     "run ended before the summary)")
    for arm in ("off", "on"):
        for tag, text, finish in results[arm]["answers"]:
            if not text:
                bad.append(f"the {arm} arm's {tag} answer is empty (finish {finish})")
    off_a = {tag: text for tag, text, _ in results["off"]["answers"]}
    on_a = {tag: text for tag, text, _ in results["on"]["answers"]}
    differ = [tag for tag in off_a if off_a.get(tag) != on_a.get(tag)]
    if differ and not bad:
        bad.append("the answers differ between the arms: " + ", ".join(differ) +
                   " - a rejected guess rolls back, so the tokens cannot move")
    same = not differ
    if results["off"]["answers"] and results["on"]["answers"]:
        lines.append(f"answers {'match' if same else 'differ'} on {len(off_a)} prompts")
    t_off = [float(x) for x in results["off"]["rows_s"][-1:]]
    t_on = [float(x) for x in on["rows_s"][-1:]]
    if t_off and t_on:
        gain = (t_on[0] - t_off[0]) / t_off[0] * 100.0
        lines.append(f"rows/s off {t_off[0]:.1f} vs on {t_on[0]:.1f} ({gain:+.0f}%) - evidence, not a gate")
    return cardrun.verdict(not bad, "; ".join(bad + lines))


if __name__ == "__main__":
    sys.exit(main(sys.argv))