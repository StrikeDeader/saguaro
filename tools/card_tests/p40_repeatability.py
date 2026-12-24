#!/usr/bin/env python3
"""tools/card_tests/p40_repeatability.py - the rp1 repeatability batch on Paul's P40 (PLAN-rp1-repeatability-p40):
the same 5 greedy prompts (3 short + ~4K + ~8K), 5 runs per arm, a FRESH server start between runs, in five
arms; the table (tools/card_tests/p40_repeatability_report.py) then says per arm whether the runs are identical
to each other, where the first difference is, and how each arm differs from plain greedy.

    CFG=/path/to/saguaro-qwen4-*.json PYTHON=/opt/llm/saguaro-beta/.venv/bin/python \
        ./tools/card_tests/p40_repeatability.py --dry-run      # the plan only: no card, no server, nothing started
    CFG=... ./tools/card_tests/p40_repeatability.py             # the batch (ONE window: see the card protocol below)
    CFG=... ./tools/card_tests/p40_repeatability.py --only A,C  # a subset of the arms
    ./tools/card_tests/p40_repeatability.py --report-only --out <the batch's folder>

The arms (the plan's A-E, on the engine's own switches - what each changes and why is recorded in every
runs.jsonl line under "changes"):

  A  default        the production config untouched.
  B  give0          env SAGUARO_ELASTIC_SLOTS_GIVE=0.  The setup's GENERIC_ENV (tools/qfn_fit.py) writes it
                    =1 on every QFN config; the engine reads it once (generate.cpp's elastic_give_env: any
                    value but "0" is on).  This is the plan's second candidate source - the slot budget
                    taking cold experts' VRAM for conversation state.  NOTE: the give path serves the --batch
                    slot sessions; a parallel-1 solo config may make it a no-op - the batch measures that.
                    With the give path off an elastic picture encoder gets no VRAM (no --vram-elastic), so
                    the server refuses pictures: B and D skip the picture probe there (arm_skip).
  C  nodraft        args --mtp-max-t 1 --suffix-draft 0.  The plan's "--spec 0" is NOT usable here: a native
                    (IQ) pack refuses --spec < 2 at start (generate.cpp's native-pack check), and Qwen4's
                    config always carries --native.  The engine's own no-draft switch is --mtp-max-t 1 (the
                    setup turns drafting off that way, saguaro.py's "drafting: off on this layout" line):
                    the MTP window becomes one token, i.e. plain greedy.  --suffix-draft 0 turns the prompt
                    lookup off too (its default is 3, and it drafts on its own even with --mtp-max-t 1), so
                    the arm is plain greedy with no speculation of any kind - the "plain" the plan compares
                    against.  --spec 3 stays (the native pack's floor); --mtp stays loaded (the setup's
                    no-draft layout keeps it; only the window goes to one).
  D  give0-nodraft  B + C.
  E  fixedwin       args --suffix-draft 0 --spec-min-p 0, drafting on.  What varies run to run is the
                    WINDOW CHOICE: DraftPolicy's per-round lookup pick (generate.cpp's serial loop:
                    policy.choose) and the --spec-min-p shrink (the window grows only while the draft
                    probabilities stay >= 0.7, the config's value).  --suffix-draft 0 removes the lookup
                    pick, --spec-min-p 0 removes the shrink (--lookup-chain is 0 by default and the config
                    does not set it; SAGUARO_SPEC_COST is off by default), so every window is the --spec
                    window - 3 tokens - fixed: MTP on, window fixed.  (The plan's "--adapt-every 0" is the
                    adaptive EXPERT tier's interval, not the drafting window; it does not fix the window.)

The prompts are deterministic (the three short ones fixed text; the two long ones a fixed-seed word filler,
~4 characters a token, then one summarizing instruction), written under the out folder at batch start and
reused by a resumed batch.  Every request is temperature 0 with max_tokens 256 (the plan's 64-256; a short
answer that stops early is recorded with its finish_reason and token count).  One RUN = one fresh server
start + the 5 prompts in fixed order; the session folder of a run is removed the moment that run's server
stops (the 12-02 incident's lesson, as p40_sweep.sh), so only the logs, the test configs and runs.jsonl
stay under the out folder.

The card protocol is the plan's, and the batch is ONE window around it (the manager's steps, in order):
  1. a CLAIM line in Paul's /tmp/gpu-status;
  2. unload production:  curl -s -X POST http://127.0.0.1:8080/api/models/unload/qwen4-35b-a3b
  3. run this batch back to back (it checks llama-swap's /running before EVERY run and EVERY prompt and
     stops at once if production is serving or loaded again - SWAP_URL= skips the check and says so loudly);
  4. reload production with one request (expect HTTP 200);
  5. remove the CLAIM.
The config's gpu must name exactly ONE card and it must be the one --gpu says (default 1: the plan's
"GPU 1 ONLY - never GPU 0"); a card nvidia-smi does not call a P40 is refused too (ALLOW_OTHER_GPU=1).
That card rule and the llama-swap check are Paul's box's (his GPU 0 is his own): --host paul (the default) keeps
them.  Any other --host (tools/gate/g1.py passes run.py's: mangonel, mortar, mac) runs on the config's own gpu
list, and its llama-swap check is off unless SWAP_URL / --swap-url names one - the caller's card protocol
(tools/p3_exit.py's wrap) holds production there.

--prompt-set g1 is G1's fixed greedy set (tools/gate/g1.py: short, 32k, 120k, picture) instead of rp1's p0-p4;
the same deterministic text and picture on every host.
nvidia-smi is READ - the card guard and three state samples per run (tools/card_tests/p40_gpu_state.py) -
and never written.  The out folder defaults OUTSIDE the tree (the 12-02 sweep filled an install with 189 GB
of session folders); an --out inside an install is refused.

Needs CFG=, curl, nvidia-smi and a python that can run serve.server (PYTHON=, else the running one; the
beta's venv on Paul's box).  SAGUARO_TEST_EXE names a candidate engine the way the other card tools take
it (cardrun.test_exe), so the batch can run the beta's freshly built saguaro-qfn or the install's.
Rough wall time: a run is the model load plus the 5 reads and answers - about 8 minutes - so 5 arms x 5
runs is roughly 3.5 h; --only and --runs scope it.  A run that fails stops the batch (its server is
stopped, its logs stay under the out folder, the table prints what ran); re-running resumes around the
(arm, run) pairs already in runs.jsonl.

A resume only resumes ITS OWN runs (PLAN-g1-no-stale-resume).  Every runs.jsonl line carries the batch that
wrote it under "stamp" - the tree it ran from, the config's sha256 and the engine build's stamp record
(tools/card_tests/batch_stamp.py) - and on resume the lines of ANOTHER tree, config or build, together with
their arm<arm>-run<run> folders, are moved under <out>/stale/<time>/ and never reused; a line with no stamp
at all is set aside too, because a batch that did not know its identity cannot be vouched for.  The batch then
says what it did - "resumed N runs from this tree (...)" or "fresh: ..." - and --fresh moves every recorded run
aside whatever its stamp.  This is the 12-22 incident's fix: G1 resumed arm A's five 12-19 runs (beta.10, before
the PSI fix 594668d2b) into beta.16's table and judged beta.16 FAIL on numbers that were not its own.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_stamp as BS             # noqa: E402  (the batch's own identity: tools/card_tests/batch_stamp.py)
import cardrun                       # noqa: E402
import p40_gpu_state as gs           # noqa: E402
import p40_repeatability_report as rp  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

ARMS = {
    "A": {"desc": "default", "env": {}, "args": []},
    "B": {"desc": "SAGUARO_ELASTIC_SLOTS_GIVE=0 (the slot give path off)",
          "env": {"SAGUARO_ELASTIC_SLOTS_GIVE": "0"}, "args": []},
    "C": {"desc": "drafting off: plain greedy (--mtp-max-t 1 --suffix-draft 0)",
          "env": {}, "args": [("--mtp-max-t", "1"), ("--suffix-draft", "0")]},
    "D": {"desc": "B + C", "env": {"SAGUARO_ELASTIC_SLOTS_GIVE": "0"},
          "args": [("--mtp-max-t", "1"), ("--suffix-draft", "0")]},
    "E": {"desc": "drafting on, window fixed (--suffix-draft 0 --spec-min-p 0)",
          "env": {}, "args": [("--suffix-draft", "0"), ("--spec-min-p", "0")]},
}

WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa "
         "quebec romeo sierra tango uniform victor whiskey xray yankee zulu analysis bucket canyon engine floor "
         "gamma hinge input junction latent metric needle oracle pixel query radio sector token unity vector "
         "window xenon yield zenith").split()

# the 5 greedy prompts: 3 short + ~4K + ~8K, deterministic (the long ones a fixed-seed filler, ~4 chars a
# token, then one instruction so the answer is bounded and full of the near-ties the plan is about)
LONG_SEEDS = {"p3": (4096, "rp1-p3"), "p4": (8192, "rp1-p4")}


def filler(n_chars: int, seed: str) -> str:
    rng = random.Random(seed)
    out, got = [], 0
    while got < n_chars:
        w = rng.choice(WORDS)
        out.append(w)
        got += len(w) + 1
    return " ".join(out)


# G1's fixed greedy set (tools/gate/g1.py PROMPTS): one short, two fixed-seed reads (~4 chars a token; the server's
# /tokenize count is printed and recorded) and one picture (tools/qwen4/vision_smoke.py's synthetic circle)
G1_LONG = {"32k": (32768, "g1-32k"), "120k": (122880, "g1-120k")}
PAUL_HOSTS = ("paul", "p40")         # the hosts whose GPU-1-only rule and llama-swap check apply


def picture_png() -> bytes:
    import importlib.util
    spec = importlib.util.spec_from_file_location("g1_vision_smoke", ROOT / "tools" / "qwen4" / "vision_smoke.py")
    vs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vs)
    return vs.circle_png()


def g1_prompts() -> list:
    import base64
    ps = [("short", "Spell the word saguaro, one letter at a time, separated by spaces.")]
    for name, (n, seed) in G1_LONG.items():
        ps.append((name, f"Repeatability passage {name}, about {n} tokens.\n"
                         + filler(n * 4, seed) + "\nSummarize the passage above in one sentence."))
    url = "data:image/png;base64," + base64.b64encode(picture_png()).decode()
    ps.append(("picture", [{"type": "image_url", "image_url": {"url": url}},
                           {"type": "text", "text": "Describe this picture in one sentence."}]))
    return ps


def content_text(content) -> str:
    """A probe's content as text (a picture probe's parts as JSON) - what is hashed and written to disk."""
    return content if isinstance(content, str) else json.dumps(content, sort_keys=True)


def prompts(prompt_set: str = "rp1") -> list:
    if prompt_set == "g1":
        return g1_prompts()
    ps = [("p0", "Reply with the single word OK."),
          ("p1", "What is 17 times 4? Answer with the number only."),
          ("p2", "Spell the word saguaro, one letter at a time, separated by spaces.")]
    for name, (n, seed) in LONG_SEEDS.items():
        ps.append((name, f"Repeatability passage {name}, about {n} tokens.\n"
                         + filler(n * 4, seed) + f"\nSummarize the passage above in one sentence."))
    return ps


# llama-swap's /running: the EXACT field names that mean work in flight (p40_sweep.sh's busy_check set, so a
# config limit like max_queue_size is never read as production traffic and an unknown row still lands in the
# refuse arm - the gate stays fail-closed whichever way the schema turns out)
ACTIVE = {"active", "active_requests", "activerequests", "inflight", "in_flight", "inflight_requests",
          "in_flight_requests", "requests_in_flight", "current_requests", "current", "processing",
          "processing_requests", "processing_count", "active_count", "pending", "pending_requests",
          "waiting", "waiting_requests", "queued", "queued_requests", "queue",
          "num_active", "num_in_flight", "num_inflight", "num_processing", "num_pending", "num_waiting", "num_queued"}


def inflight(obj) -> int:
    if isinstance(obj, dict):
        n = 0
        for k, v in obj.items():
            if isinstance(v, bool):
                continue
            if str(k).lower() in ACTIVE:
                n = max(n, v if isinstance(v, int) else len(v) if isinstance(v, (list, dict)) else 0)
            elif isinstance(v, dict):
                n = max(n, inflight(v))
        return n
    return 0


def busy_check(swap_url: str, idle_ok: bool) -> None:
    """Production first (the plan: stop at once if Paul's own requests arrive at :8080 for his models):
    llama-swap must answer, and nothing may be serving or loaded on it."""
    if not swap_url:
        print("NOTE: SWAP_URL is empty - the llama-swap check is SKIPPED. Nothing else on the card must be serving.")
        return
    try:
        with urllib.request.urlopen(swap_url + "/running", timeout=5) as r:
            body = r.read().decode("utf-8", "replace")
    except Exception as e:
        raise SystemExit(f"llama-swap does not answer at {swap_url}/running ({e}): the box's production state "
                         f"is unknown, so the batch refuses to start (SWAP_URL=<url> for the right one, "
                         f"SWAP_URL= to say there is no llama-swap here)")
    try:
        d = json.loads(body)
    except ValueError:
        raise SystemExit("the /running answer is not JSON: refusing to start on a box whose production state "
                         "cannot be read")
    rows = d.get("running") if isinstance(d, dict) else d
    busy, loaded = [], []
    for r0 in rows or []:
        r0 = r0 if isinstance(r0, dict) else {"model": str(r0)}
        m = r0.get("model") or r0.get("name") or "?"
        if isinstance(m, dict):
            m = m.get("name") or m.get("id") or "?"
        n = inflight(r0)
        (busy if n > 0 else loaded).append("%s (%d in flight)" % (m, n) if n else str(m))
    if busy:
        raise SystemExit("the P40 is busy with production: %s - the batch stops" % ", ".join(busy))
    if loaded and not idle_ok:
        raise SystemExit("a model is LOADED on the card (%s) with nothing in flight: a second engine on the P40 "
                         "would evict it. Unload it in llama-swap first (the plan's step 2), or set IDLE_OK=1 if "
                         "the card is really free" % ", ".join(loaded))


def config_gpus(cfg: dict) -> list:
    g = cfg.get("gpu")
    items = g if isinstance(g, (list, tuple)) else str(g or "").split(",")
    return [int(str(x).strip()) for x in items if str(x).strip() != ""]


def gpu_guard(cfg: dict, want: int, allow_other: bool, check_name: bool, host: str = "paul") -> str:
    """On Paul's box (host paul/p40) the config's gpu must name exactly one card and it must be `want` (the plan:
    GPU 1 ONLY - never GPU 0); with check_name the card must be a P40 unless ALLOW_OTHER_GPU.  Any other host
    runs on the config's own gpu list, unchecked.  Returns the card's name when it answered."""
    g = cfg.get("gpu")
    idx = config_gpus(cfg)
    if host not in PAUL_HOSTS:
        return ""
    if idx != [want]:
        raise SystemExit(f"rp1 measures GPU {want} only (the plan: GPU 1 ONLY - never GPU 0): the config's gpu "
                         f"is {g!r}")
    name = ""
    if check_name:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", str(want)],
                                 capture_output=True, text=True, timeout=25)
            name = out.stdout.strip().splitlines()[0].strip() if out.returncode == 0 else ""
        except Exception:
            name = ""
        if name and "P40" not in name and not allow_other:
            raise SystemExit(f"card {want} is '{name}', not a P40: ALLOW_OTHER_GPU=1 to run it anyway")
    return name


def apply_arm(cfg: dict, arm: str):
    """The arm's changes on a deep copy of the config: env overrides, and each arg flag's value replaced when
    the config carries it (a second occurrence would let the parser's last value win anyway, but the line in
    runs.jsonl and the config on disk should say what the arm IS).  Returns (cfg, changes)."""
    c = json.loads(json.dumps(cfg))
    changes = {"env": {}, "args": []}
    env = c.setdefault("env", {})
    for k, v in ARMS[arm]["env"].items():
        env[k] = v
        changes["env"][k] = v
    args = list(c.get("args") or [])
    for flag, val in ARMS[arm]["args"]:
        if flag in args:
            args[args.index(flag) + 1] = val
        else:
            args += [flag, val]
        changes["args"].append([flag, val])
    c["args"] = args
    c["idle_unload_s"] = 0            # no idle unload between the batch's runs
    return c, changes


def arm_skip(cfg: dict, arm: str, name: str, text) -> str:
    """Why this arm cannot ask this probe on this config ('' = it can).  A picture under an arm that turns the
    slot give path off (B, D) on an elastic picture encoder with no --vram-elastic: the engine then announces no
    room it can lend (no "INFO vision_lend=1" - generate.cpp's give setup - and its VRAM command needs
    --vram-elastic's segmented cache), so the server refuses every picture by design (serve/vision/elastic.py,
    the U6 SIGKILL fix).  Not the engine's fault and not a repeatability result: the probe is skipped and
    recorded as skipped (beta.10's P3 exit on all three hosts stopped here)."""
    if isinstance(text, str) or str((cfg.get("env") or {}).get("SAGUARO_ELASTIC_SLOTS_GIVE", "1")) != "0":
        return ""
    vis = cfg.get("vision") or (cfg.get("settings") or {}).get("vision") or {}
    if not (isinstance(vis, dict) and vis.get("elastic")):
        return ""
    if cfg.get("vram_elastic") is True or "--vram-elastic" in (cfg.get("args") or []):
        return ""
    return (f"arm {arm} turns the slot give path off and the config's picture encoder is elastic with no "
            "--vram-elastic: the engine has no VRAM to lend it, so the server refuses pictures")


def is_install_tree(d: Path) -> bool:
    return (d / "saguaro.py").is_file() and list(d.glob("saguaro-*.json")) != []


def out_in_install(p: Path):
    for d in [p.resolve(), *p.resolve().parents]:
        if is_install_tree(d):
            return d
    return None


def write_probes(out: Path, ps: list) -> None:
    d = out / "probes"
    d.mkdir(parents=True, exist_ok=True)
    for name, text in ps:
        (d / f"{name}.txt").write_text(content_text(text) + "\n", encoding="utf-8")


_CURRENT = None                      # the run's live server, so a signal stops it before the batch dies


def _on_signal(signum, _frame):
    if _CURRENT is not None:
        try:
            _CURRENT.stop()
        except Exception:
            pass
    sys.exit(128 + signum)


def cards_wait(cfg: dict, python: str, gpu_idx: int) -> None:
    """Wait for the config's cards to empty before the run's server starts (PLAN-gate-wait-cards-empty): the
    server that just stopped may still be releasing VRAM, and a load started then OOMs at init (the mangonel
    g4-saves FAIL, ref/mangonel-6-saves-oom.out).  The shared helper tools/gate/cards.py, run with the batch's
    own python - its report goes to the batch's stdout; a tree without the helper is a NOTE, not a stop, and a
    timeout stops the batch (the helper names the holder above)."""
    helper = ROOT / "tools" / "gate" / "cards.py"
    if not helper.is_file():
        print("NOTE: no tools/gate/cards.py in this tree: the cards-empty wait could not run")
        return
    gpus = config_gpus(cfg) or [gpu_idx]
    rc = subprocess.run([python, str(helper), "wait", "--gpus", ",".join(str(g) for g in gpus),
                         "--below-mib", "1024", "--timeout-s", "180"]).returncode
    if rc != 0:
        raise SystemExit("the cards did not empty in 180 s before the run's server started - the batch stops "
                         "(the helper's report above names the holder)")


def run_one(arm: str, run_i: int, cfg_base: dict, args, gpu_idx: int, gpu_name: str, ps: list,
            token_cache: dict, stamp: dict) -> dict:
    """One (arm, run): a fresh server, the 5 prompts in order, the card's state around them, one runs.jsonl
    line.  The server is stopped and the run's session folder removed whatever happens.  `stamp` is the batch's
    identity (tools/card_tests/batch_stamp.py), recorded on the line so a later resume can tell whose run this
    is - the 12-22 incident's fix."""
    run_dir = Path(args.out) / f"arm{arm}-run{run_i}"
    run_dir.mkdir(parents=True, exist_ok=True)
    exe = cardrun.test_exe(cfg_base)
    tc = cardrun.test_config(cfg_base, run_dir, args.port, exe=exe)
    cfg, changes = apply_arm(tc, arm)
    cfg_path = run_dir / "cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    server = cardrun.CardServer(cfg_path, args.port, run_dir, python=args.python)
    global _CURRENT
    _CURRENT = server
    state_before = state_during = state_after = None
    results = []
    skipped = []
    try:
        cards_wait(cfg_base, args.python, gpu_idx)
        server.start()
        server.wait_ready(args.ready_s)
        state_before = gs.sample(gpu_idx)
        model = cardrun.model_id(args.port)
        for name, text in ps:                 # the prompt's size, once per batch: the same text every run
            if name not in token_cache and not isinstance(text, str):
                token_cache[name] = (None, None)  # a picture probe: tiny, and /tokenize takes text
            if name not in token_cache:
                count, max_len = cardrun.tokenize_count(args.port, [{"role": "user", "content": text}])
                why = cardrun.context_guard(max_len, count, args.maxt)
                if why:
                    raise SystemExit(f"prompt {name} does not fit the model's context: {why}")
                token_cache[name] = (count, max_len)
                print(f"   {name}: {count} tokens (context {max_len})")
        for name, text in ps:
            why = arm_skip(cfg, arm, name, text)
            if why:
                skipped.append({"p": name, "why": why})
                print(f"   {name}: skipped - {why}")
                continue
            busy_check(args.swap_url, args.idle_ok)      # the plan: stop at once if Paul's requests arrive
            t0 = time.time()
            try:
                reply = cardrun.ask(args.port, {"model": model, "temperature": 0, "max_tokens": args.maxt,
                                                "messages": [{"role": "user", "content": text}]},
                                    timeout=args.request_s)
            except RuntimeError as e:
                tail = server.read_engine_log()[-2000:]
                raise SystemExit(f"arm {arm} run {run_i} prompt {name}: {e}\nthe engine log's tail:\n{tail}")
            got, finish, _cached = cardrun.answer_of(reply)
            usage = reply.get("usage") or {}
            results.append({"p": name, "text": got,
                            "sha": hashlib.sha256(got.encode("utf-8")).hexdigest()[:16],
                            "tokens": usage.get("completion_tokens"), "finish": finish,
                            "prompt_tokens": token_cache[name][0],
                            "wall": round(time.time() - t0, 2)})
            print(f"   {name}: {results[-1]['tokens']} tokens, finish={finish}, {results[-1]['wall']} s, "
                  f"sha={results[-1]['sha']}")
        state_during = gs.sample(gpu_idx)
        state_after = gs.sample(gpu_idx)
    finally:
        server.stop()
        _CURRENT = None
        shutil.rmtree(run_dir / "sessions", ignore_errors=True)
    line = {"arm": arm, "run": run_i, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "stamp": dict(stamp or {}),
            "gpu": f"{gpu_idx}:{gpu_name or '?'}", "exe": Path(str(cfg.get("exe", ""))).name,
            "changes": changes, "gpu_state": {"before": state_before, "during": state_during, "after": state_after},
            "probes": results, "skipped": skipped, "serve_log": str(run_dir / "serve.log"), "engine_log": str(run_dir / "engine.log")}
    with open(Path(args.out) / "runs.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(line) + "\n")
    return line


def folder_bytes(d: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(d):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="the rp1 repeatability batch (PLAN-rp1-repeatability-p40)")
    ap.add_argument("--out", default="", help="the batch's folder (default ${XDG_CACHE_HOME:-$HOME/.cache}/"
                                              "saguaro-rp1/<time>, outside any install)")
    ap.add_argument("--port", type=int, default=8096, help="the test server's port (default 8096, the plan's)")
    ap.add_argument("--gpu", type=int, default=1, help="the one card the config must name (default 1)")
    ap.add_argument("--runs", type=int, default=5, help="runs per arm (default 5, the plan's)")
    ap.add_argument("--maxt", type=int, default=256, help="max_tokens per prompt (default 256, the plan's 64-256)")
    ap.add_argument("--only", default="", help="comma-separated arms to run (default: all five)")
    ap.add_argument("--ready-s", type=int, default=2400, help="the model-load budget per run (default 2400)")
    ap.add_argument("--request-s", type=int, default=7200, help="one request's timeout (default 7200)")
    ap.add_argument("--swap-url", default=None,
                    help="llama-swap to gate on (default $SWAP_URL, else http://127.0.0.1:8080 on Paul's box and "
                         "no check on any other host; empty skips the check)")
    ap.add_argument("--host", default="paul", help="the box (default paul: GPU 1 only + the llama-swap check; any "
                    "other host runs on the config's own gpu list)")
    ap.add_argument("--prompt-set", choices=("rp1", "g1"), default="rp1",
                    help="rp1's p0-p4 (default) or G1's fixed set: short, 32k, 120k, picture")
    ap.add_argument("--idle-ok", action="store_true", default=os.environ.get("IDLE_OK") == "1",
                    help="a model merely LOADED does not stop the batch (also IDLE_OK=1)")
    ap.add_argument("--allow-other-gpu", action="store_true", help="a card that is not a P40 may run")
    ap.add_argument("--python", default=os.environ.get("PYTHON") or sys.executable,
                    help="the python that runs serve.server (default $PYTHON or this one)")
    ap.add_argument("--dry-run", action="store_true", help="the plan only: no card, no server, nothing started")
    ap.add_argument("--report-only", action="store_true", help="the table from a finished or lost run's runs.jsonl")
    ap.add_argument("--fresh", action="store_true",
                    help="start over: every recorded run in --out (whatever its stamp) is moved under "
                         "<out>/stale/<time>/ with its run folder and none is reused (PLAN-g1-no-stale-resume)")
    args = ap.parse_args(argv)
    args.host = str(args.host or "paul").lower()
    if args.swap_url is None:
        args.swap_url = os.environ.get("SWAP_URL", "http://127.0.0.1:8080" if args.host in PAUL_HOSTS else "")

    if not args.out:
        base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
        args.out = str(base / "saguaro-rp1" / time.strftime("%Y%m%d-%H%M%S"))
    out = Path(args.out)
    install = out_in_install(out)
    if install:
        raise SystemExit(f"--out {out} is inside the install {install} (saguaro.py with a saguaro-*.json beside "
                         f"it): the 12-02 sweep filled an install like that with 189 GB of session folders. "
                         f"Point --out outside the tree.")

    if args.report_only:
        runs_path = out / "runs.jsonl"
        if not runs_path.is_file():
            print(f"no runs.jsonl at {runs_path}", file=sys.stderr)
            return 2
        print(rp.render(rp.load_runs(runs_path)))
        return 0

    cfg_path = os.environ.get("CFG", "")
    if not cfg_path:
        print("CFG=/path/to/saguaro-qwen4-*.json is required (see the header)", file=sys.stderr)
        return 2
    if not Path(cfg_path).is_file():
        print(f"no config at {cfg_path}", file=sys.stderr)
        return 2
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    gpu_name = gpu_guard(cfg, args.gpu, args.allow_other_gpu, check_name=not args.dry_run, host=args.host)
    if args.host not in PAUL_HOSTS:       # the card the state samples read: the config's first one
        args.gpu = (config_gpus(cfg) or [0])[0]

    ps = prompts(args.prompt_set)
    arms = [a.strip().upper() for a in args.only.split(",") if a.strip()] or list(ARMS)
    for a in arms:
        if a not in ARMS:
            print(f"unknown arm {a!r} (the plan's arms are A-E)", file=sys.stderr)
            return 2

    # the batch's own identity, and the resume rule (PLAN-g1-no-stale-resume): a run recorded by another tree,
    # another config or another engine build - or by a batch that stamped nothing - is moved aside with its run
    # folder and never reused.  --dry-run classifies and prints, moves nothing.
    stamp = BS.batch_stamp(cfg_path, cfg)
    runs_path = out / "runs.jsonl"
    split_info = BS.split_runs(runs_path, stamp, fresh=args.fresh, apply=not args.dry_run,
                               run_dir=lambda ln: out / ("arm%s-run%s" % (ln.get("arm"), ln.get("run"))))
    resume_note = BS.resume_note(split_info, stamp)
    print(resume_note)
    for why in split_info["reasons"]:
        print(f"   set aside: {why}")
    done = set()
    if runs_path.is_file():
        for r in rp.load_runs(runs_path):
            if not BS.why_stale(r, stamp, fresh=args.fresh):
                done.add((str(r.get("arm")), r.get("run")))

    print(f"rp1 repeatability batch: {len(arms)} arms x {args.runs} runs x {len(ps)} prompts, "
          f"max_tokens {args.maxt}, port {args.port}, host {args.host}, "
          + (f"GPU {args.gpu}" if args.host in PAUL_HOSTS else f"the config's gpu {config_gpus(cfg) or '-'}")
          + (f" ({gpu_name})" if gpu_name else ""))
    print(f"out: {out}")
    print(f"exe: {Path(str(cfg.get('exe', ''))).name}"
          + (f" (test build: {cardrun.test_exe(cfg)})" if cardrun.test_exe(cfg) else ""))
    for a in arms:
        print(f"  arm {a} ({ARMS[a]['desc']}): env {ARMS[a]['env'] or '-'}  args {ARMS[a]['args'] or '-'}")
    for name, text in ps:
        print(f"  {name}: {len(content_text(text))} chars, sha256[:16]="
              f"{hashlib.sha256(content_text(text).encode('utf-8')).hexdigest()[:16]}")
    todo = [(a, i) for a in arms for i in range(1, args.runs + 1) if (a, i) not in done]
    print(f"runs already in runs.jsonl: {len(done)}; to run: {len(todo)}")
    if args.dry_run:
        per_run = 300 + sum(len(content_text(t)) // 4 for _n, t in ps) // 200 + len(ps) * args.maxt // 15 + 60
        print(f"rough wall time: {len(todo) * per_run / 3600:.1f} h "
              f"(a run is the load plus 5 reads and answers; --only / --runs scope it)")
        print("card protocol (the manager's, around this one batch): CLAIM in Paul's /tmp/gpu-status; unload "
              "production (curl -s -X POST http://127.0.0.1:8080/api/models/unload/qwen4-35b-a3b); run the batch; "
              "reload production with one request (expect HTTP 200); remove the CLAIM.")
        return 0

    print("card protocol reminder: the CLAIM line is in Paul's /tmp/gpu-status and production is unloaded "
          "before this batch starts; the batch stops at once if llama-swap shows production serving or loaded.")
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    token_cache: dict = {}
    write_probes(out, ps)
    try:
        for a, i in todo:
            busy_check(args.swap_url, args.idle_ok)
            print(f"== arm {a} run {i}")
            run_one(a, i, cfg, args, args.gpu, gpu_name, ps, token_cache, stamp)
    except SystemExit:
        print()
        if runs_path.is_file():
            print(rp.render(rp.load_runs(runs_path)))   # what ran is still the table the plan asks for
        raise
    print()
    print(rp.render(rp.load_runs(runs_path), resume=resume_note))
    print(f"\nthe run folder holds {folder_bytes(out)} bytes (the session folders went with their runs; the "
          f"logs, the test configs and runs.jsonl stay)")
    return 0


if __name__ == "__main__":
    sys.exit(main())