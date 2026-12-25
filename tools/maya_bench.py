"""tools/maya_bench.py - the speed-test standard behind ./saguaro.sh --bench (Windows: START-SAGUARO.bat --bench).

One engine start per round and every measurement inside that one session: a warm-up answer (a 2K prompt and a short
answer: the prompt path and the decode path both warm), 3 answers of 256 new tokens (greedy, thinking off) and the 2K
and 8K prompts 3 times each (different openings: nothing reused), then - for as many places as the config asks its
engine for - rounds of 1, 2 and 4 different 2K prompts sent together (ref/parallel.py's method; each answer's own
figure includes its prompt read and its turn waiting; --bench-parallel off skips it).  An engine whose start said
batch_slots= (QFN: the solo decode loop is gone, issue #18) answers every request of more than one token in a batch
slot - BGEN in, the answer on the slot's own lines (Session.gen_batch), the way its server drives it - so the bench
measures the shipped one-decode-step path; every other engine takes the plain GEN line.  Medians with min-max, what
drafting chose, the wall time of each phase, and one result line (machine, GPU, driver, model, config, commit,
release, date) appended to saguaro-bench-results.txt.  --compare: the same on this build and another one (a folder
or a git ref), alternated A, B | B, A | A, B ... (the build that opens a
round alternates: round_order) on the same model files, config and learned files (copied, never learned
again) with empty kept conversations every session (throwaway_conversations): exactness first, then the speed
medians and the difference.

The pure parts (parsing, medians, the result line, the quiet-machine verdict, the comparison) have no GPU, network or
engine dependency: tools/test_bench.py tests them.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

PROMPT_SIZES = (2048, 8192)
PARALLEL_NS = (1, 2, 4)   # --bench's several-at-once section: these many answers sent together (ref/parallel.py)
DECODE_TOKENS = 256
REPEATS = 3
WARM_TOKENS = 32
SMOKE_ANSWERS = 2        # --bench-smoke: this many short answers and no 2K / 8K prompts - "does it still answer, and the
SMOKE_TOKENS = 64        # same": minutes on a model too large for its box to run the standard (never a speed number)
MIN_ANSWER = 64          # an answer shorter than this (the model stopped early) is listed, not in the decode median
RESULTS_FILE = "saguaro-bench-results.txt"
LEARNED_MAX = 64 << 20   # a learned file named in the config (an expert profile ...): at most this; a model is larger
GOLDEN_DIR = "golden"    # data/golden/<machine>/: this PC's saved answers (tools/maya_golden.py), never a learned file
HEAD_TOKENS = 48         # --bench-tokens: the first tokens of each answer kept as text too (for a person to read)
# the GPU-lock folders a test box keeps (a file a GPU: gpu0, gpu1 ... or radeon / v100) and the "too hot" flags;
# SAGUARO_GPU_LOCKS / SAGUARO_HOT_FLAG add one each
LOCK_DIRS = ("~/.saguaro/locks",)
HOT_FLAGS = ("~/.saguaro/hot",)
# (issue #4: on a shared box --bench's quiet check used to refuse because another process idled on the card - an
#  image server on 148 MiB.  A compute app holding less than SMALL_MIB on a card under SMALL_UTIL_PCT % busy is a
#  note for the report, not a refusal; --bench-anyway / SAGUARO_BENCH_ANYWAY goes further and runs on despite any
#  finding, the report saying what was there.)
SMALL_MIB = 1024
SMALL_UTIL_PCT = 5


# ------------------------------------------------------------------------------------------------ pure parts
def median(xs):
    xs = sorted(xs)
    if not xs:
        return 0.0
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2.0


def stats(xs) -> tuple:
    """(median, min, max) of a list of speeds; zeros for none."""
    return (median(xs), min(xs), max(xs)) if xs else (0.0, 0.0, 0.0)


def fmt_stats(s, digits=1) -> str:
    m, lo, hi = s
    return f"{m:.{digits}f} ({lo:.{digits}f}-{hi:.{digits}f})"


def gen_line(n_new: int, ids, multi: bool, rid: int = 0) -> str:
    """The GEN line: an engine that runs several conversations (READY ... multi=<n>) takes a request with its id."""
    return f"GEN {n_new} temperature=0{' rid=%d' % rid if multi else ''} " + ",".join(map(str, ids)) + "\n"


def reply_fields(line: str, multi: bool):
    """A DONE / ERR line's fields as a one-conversation engine writes them (several conversations: DONE <rid> ...,
    the id dropped); None for another request's line or one that is neither."""
    f = line.split()
    if not f or f[0] not in ("DONE", "ERR"):
        return None
    if multi and len(f) > 1 and f[1].isdigit():
        if f[1] != "0":
            return None
        f = f[:1] + f[2:]
    return f


def token_of(line: str, multi: bool):
    """The token id of a 'T <id>' line ('T <rid> <id>' from a several-conversation engine, ours rid 0); else None."""
    if not line.startswith("T "):
        return None
    f = line.split()
    try:
        if multi and len(f) >= 3:
            return int(f[2]) if f[1] == "0" else None
        return int(f[-1])
    except ValueError:
        return None


def _isnum(x) -> bool:
    try:
        float(x)
        return True
    except ValueError:
        return False


def parse_done(f) -> dict:
    """DONE <produced> <prompt> <prompt ms> <decode ms> <finish> <drafts accepted> <drafted> <reused> ... (every
    engine's serve contract); missing trailing fields read as 0."""
    def num(i, kind=float):
        try:
            return kind(f[i])
        except (IndexError, ValueError):
            return kind(0)
    return {"produced": num(1, int), "prompt": num(2, int), "prompt_ms": num(3), "decode_ms": num(4),
            "finish": f[5] if len(f) > 5 else "", "d_acc": num(6, int), "d_off": num(7, int), "reused": num(8, int)}


def decode_speed(d: dict) -> float:
    return d["produced"] / d["decode_ms"] * 1000.0 if d["decode_ms"] > 0 else 0.0


def prompt_speed(d: dict) -> float:
    read = d["prompt"] - d["reused"]
    return read / d["prompt_ms"] * 1000.0 if d["prompt_ms"] > 0 and read > 0 else 0.0


def batch_answer(adm, fig, toks, produced=None, finish=None, decode_ms=None, d_acc=None, d_off=None) -> dict:
    """The DONE-fields dict of a BGEN answer (Session.gen_batch): the decode figures of the slot's BDONE - or,
    when the answer ended at its admission (BADM <slot> 0), of the admission's DONE - over the read figures of
    BRA 1 (SAGUARO_SLOT_ADMIT: the read went beside the slots) or of the admission's DONE (the old way).  The
    shape parse_done gives, so every figure of the bench reads alike."""
    d = dict(adm) if adm else {"produced": len(toks), "prompt": 0, "prompt_ms": 0.0, "decode_ms": 0.0,
                               "finish": "", "d_acc": 0, "d_off": 0, "reused": 0}
    if fig:
        d.update(fig)
    for k, v in (("produced", produced), ("finish", finish), ("decode_ms", decode_ms),
                 ("d_acc", d_acc), ("d_off", d_off)):
        if v is not None:
            d[k] = v
    return d


def decode_samples(answers) -> list:
    """The decode speeds the median covers: answers of MIN_ANSWER tokens or more (a short one - the model ended
    early - says little about the speed); all of them when none is."""
    full = [a for a in answers if a["produced"] >= MIN_ANSWER] or list(answers)
    return [decode_speed(a) for a in full if a["decode_ms"] > 0]


DRAFT_LINE = re.compile(r"^(?:INFO )?drafting: (.+?)(?: - |, \d|$)")
# a first start's measurement: what it chose (said after the engine's plan line, which names every source it loaded)
MEASURED_LINE = re.compile(r"measured this PC once in \d+ s: drafting - (.+?)(?: \(|;|$)")
MEASURING_LINE = re.compile(r"measuring this PC once, before the first answer: drafting")


def drafting_choice(args, env: dict, engine_lines, answers, family: str = "") -> str:
    """What drafting the engine used: its own 'drafting: X - why' line (--drafting auto's choice), else the config's
    setting, else what its log shows; with the share of drafted tokens accepted when the engine counts them."""
    said = ""
    for x in engine_lines:
        m = DRAFT_LINE.match(x.strip())
        if m:
            said = m.group(1).strip()
        m = MEASURED_LINE.search(x)
        if m:                                # (the choice, not the plan line before the measurement)
            said = m.group(1).strip()
        elif MEASURING_LINE.search(x):       # (no result line after it: still not the plan line's sources)
            said = "measuring"
    a = [str(x) for x in args or []]
    flag = lambda k: a[a.index(k) + 1] if k in a[:-1] else None   # noqa: E731
    if not said:
        for k, name in (("--drafting", "drafting"), ("--draft", "draft"), ("--dspark", "DSpark"),
                        ("--speculative", "speculative")):
            if flag(k) is not None:
                said = f"{name} {flag(k)}"
                break
    if not said:                             # (GLM's and DeepSeek's engines say it in their log lines)
        text = "\n".join(engine_lines).lower()
        if family in ("glm", ""):
            said = "MTP" if "glm mtp:" in text else "DFlash2" if "glm dflash" in text else ""
        elif family == "deepseek":           # (the CLI's 'dspark: ...' line, the server's '... (DSpark 12 of 20)')
            # (issue #9: the per-request line's DSpark share is the drafter's own - zero when the prompt lookup
            #  drafts alone (ERNIE: the engine turns DSpark off, the suffix drafter runs by default,
            #  --suffix-draft) - and a line merely carrying '(dspark 0 of 0)' made the bench say DSpark for
            #  lookup drafts (the 2x P40 reports: "DSpark, 33% / 81% of drafts accepted").  Name what drafted.)
            m_ds = re.search(r"\(dspark (\d+) of (\d+)", text)
            m_lk = re.search(r"prompt lookup: (\d+) rounds", text)
            if (m_ds is not None and int(m_ds.group(1)) + int(m_ds.group(2)) > 0) or re.search(r"^dspark", text, re.M):
                said = "DSpark"
            elif (m_lk is not None and int(m_lk.group(1)) > 0) or m_ds is not None:
                said = "prompt lookup"
        elif family == "qfn":                # (QFN's INFO line: mtp=1 when its --mtp folder loaded a drafter;
            #  mtp_max=1 when its drafts are off (--mtp-max-t 1: windows of one token, prompt-lookup drafts only);
            #  no INFO line seen: what the config's args say.  Which drafter --mtp names is the folder: CYBER-FROST's
            #  sits beside its pack as <pack>/mtp (qfn_drafter_step), every other --mtp is the Lamina layer -
            #  except Qwen4's, which reads its GGUF in place (--native, with or without --pack): its drafter is the model
            #  file's own MTP block (--mtp N) or the MTP GGUF beside it (its Q8_0: --mtp FILE.gguf), never Lamina's)
            mtp = flag("--mtp")
            native = flag("--native")
            if native or (mtp and mtp.lower().endswith(".gguf")):   # (Qwen4: --native GGUF, with or without --pack)
                drafter = ("MTP (the model's own MTP file)" if mtp and mtp.lower().endswith(".gguf")
                           and Path(mtp).name != Path(native or "").name else "MTP (the model's own block)")
            else:
                drafter = ("MTP (from the model's NextN block)"
                           if mtp and flag("--pack") and Path(mtp).name == "mtp"
                           and Path(mtp).parent == Path(flag("--pack")) else "MTP (Lamina)")
            if re.search(r"\bmtp=1\b", text):
                said = "MTP drafts off (--mtp-max-t 1)" if re.search(r"\bmtp_max=1\b", text) else drafter
            elif flag("--mtp"):
                said = "MTP drafts off (--mtp-max-t 1)" if flag("--mtp-max-t") == "1" else drafter
    acc = sum(x["d_acc"] for x in answers)
    off = sum(x["d_off"] for x in answers)
    # (no branch above said anything: this is where every family's answer comes from - the merge kept dev's
    #  `said = said or "no drafting"` at the end of that block as well, which filled `said` before this line could
    #  see it, so a run whose engine kept 150 of 200 drafts was still reported as "no drafting")
    if not said:                             # (drafts offered: drafting was on, whatever the log called it)
        said = "drafting on" if off > 0 else "no drafting"
    return said + (f", {100.0 * acc / off:.0f}% of drafts accepted" if off > 0 and acc <= off else "")


def first_difference(a, b):
    """Where two token lists first differ (None: equal)."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def exactness(ref: dict, other: dict) -> list:
    """{request name: tokens} vs another run's: [] when every greedy answer is equal, else one line a request that
    differs ('decode 2: token 117 of 256')."""
    out = []
    for k in ref:
        if k not in other:
            out.append(f"{k}: missing in the other run")
            continue
        i = first_difference(ref[k], other[k])
        if i is not None:
            out.append(f"{k}: differs from token {i} ({len(ref[k])} vs {len(other[k])} tokens)")
    return out


def exact_verdict(this_runs, other_runs) -> tuple:
    """Every pairing of this build's rounds with the other's: ('yes', []) when all are equal; 'yes in k of n
    pairings' when some are (an engine that varies between its own starts); ('NO', the first pairing's differences)
    when none is."""
    pairs = [(a, b) for a in this_runs for b in other_runs]
    same = sum(not exactness(b, a) for a, b in pairs)
    if pairs and same == len(pairs):
        return "yes", []
    if same:
        return f"yes in {same} of {len(pairs)} pairings (the answers vary between starts)", []
    return "NO", exactness(pairs[0][1], pairs[0][0]) if pairs else ["no rounds"]


# the numbers an A/B's two sides must start alike on, as the engine itself says them on its load INFO line
# (engines/qfn/src/program/generate.cpp): the expert arena it carved and the batch window it opened.
INFO_START_KEYS = (("expert_slots", re.compile(r"\bexpert_slots=(\d+)")),
                   ("batch_slots", re.compile(r"\bbatch_slots=(\d+)")))


def engine_start_fingerprint(lines) -> dict:
    """The shape the engine said it loaded with, off its own lines: {expert_slots: n, batch_slots: n} for what its
    INFO line carried (a key absent when the engine said nothing - no --batch is no batch_slots=).  {} for an
    engine that says neither (the line engines): a pair whose two sides disagree measures the harness, not the
    builds (11-30 mortar batch 19b: \"parallel\": 2 reached one side's --batch only - 2443 with 2 slots against
    2886 without - and the A/B read -25.9 % decode for it)."""
    out = {}
    for key, rx in INFO_START_KEYS:
        for line in lines or ():
            m = rx.search(line)
            if m:
                out[key] = int(m.group(1))
                break
    return out


# the expert arena may differ a little between two builds: they size their caches slightly differently (the 12-01
# release sweep refused pairs like 4417 vs 4420, 4651 vs 4654 and 1949 vs 1931, a difference far below what a
# prompt-read or decode median can tell apart).  The settings that change the command - the batch window above all
# (its own number, like the config's "parallel", context and kv, what bench_start_command builds) - stay strict.
EXPERT_SLOT_TOL_PCT = 0.01
EXPERT_SLOT_TOL_SLOTS = 32


def fingerprint_pair(a: dict, b: dict) -> tuple:
    """(the disagreements that refuse an A/B, the expert_slots difference that is allowed and must be said): the two
    sides must have started the same engine (11-30 mortar batch 19b: 2443 expert slots with --batch against 2886
    without, and the A/B read -25.9 % decode for the harness's own difference) - so every number the pair's INFO
    lines carry must agree, expert_slots within EXPERT_SLOT_TOL_PCT / EXPERT_SLOT_TOL_SLOTS of the other's."""
    bad, note = [], ""
    for key, _rx in INFO_START_KEYS:
        x, y = a.get(key), b.get(key)
        if x == y:
            continue
        said = lambda v: v if v is not None else "not said"     # noqa: E731
        if key == "expert_slots" and x is not None and y is not None and \
                abs(x - y) <= max(EXPERT_SLOT_TOL_SLOTS, EXPERT_SLOT_TOL_PCT * max(x, y)):
            note = (f"expert_slots {x} vs {y} ({y - x:+d}): allowed within the {EXPERT_SLOT_TOL_PCT * 100:g} % / "
                    f"{EXPERT_SLOT_TOL_SLOTS}-slot tolerance - the builds size their expert caches slightly "
                    "differently")
        else:
            bad.append(f"{key}={said(x)} vs {said(y)}")
    return bad, note


def fingerprint_split(bad: list) -> tuple:
    """(the expert_slots disagreements, the rest) of fingerprint_pair's bad (g3-per-step): expert_slots is
    the one number with a tolerance, and past it the A/B no longer refuses - both runs are complete by the time the
    pair is read, the rows measure the same thing (12-01), and the rows name the difference and carry the figures
    that would show it.  Every other disagreement means the two sides did not start the same engine (11-30 mortar
    batch 19b) and still refuses - the batch window included, and an expert_slots one side never said: a silent
    side is another engine, not a rounding of the same arena (12-01)."""
    soft, hard = [], []
    for b in bad:
        (soft if b.startswith("expert_slots=") and "not said" not in b else hard).append(b)
    return soft, hard


def slot_over_note(a: dict, b: dict) -> str:
    """The expert_slots difference past the tolerance, named (g3-per-step): the A/B goes on, but the rows
    must say the two builds started with differently sized expert caches.  "" when either side said nothing."""
    x, y = a.get("expert_slots"), b.get("expert_slots")
    if x is None or y is None:
        return ""
    return (f"expert_slots {x} vs {y} ({y - x:+d}): past the {EXPERT_SLOT_TOL_PCT * 100:g} % / "
            f"{EXPERT_SLOT_TOL_SLOTS}-slot tolerance - the two builds started with differently sized expert caches; "
            "both runs are complete, so the A/B went on and the rows carry the difference's figures (ms per step and "
            "draft acceptance beside tok/s)")


def serve_env_diff(this_env: dict, other_env: dict) -> str:
    """The engine-visible environment differences between the two trees' serve code (PLAN-gate-small-141 item 7):
    every key the two environments set to a different value, and every key only one of them carries, named with
    the values.  The A/B starts both arms from THIS build's one command builder (the 11-30 bar on the other
    build's builder), so a serve default the other tree sets differently cannot show in the comparison itself -
    this names it, so the rows say what the two trees' serve code would differ on.  "" when the two are equal."""
    parts = []
    for k in sorted(set(this_env) | set(other_env)):
        x, y = this_env.get(k), other_env.get(k)
        if x == y:
            continue
        if x is None:
            parts.append(f'{k} only in the other build ("{y}")')
        elif y is None:
            parts.append(f'{k} only in this build ("{x}")')
        else:
            parts.append(f'{k}: this "{x}", other "{y}"')
    return "; ".join(parts)


def decode_step_stats(answers) -> tuple:
    """The figures the bench's answers carry beside tok/s (g3-per-step): (ms per step, (drafts accepted,
    drafts offered)).  A step is one decode window: it writes the answer's first token and every draft it accepts, so
    the steps an answer ran are its produced tokens minus its accepted drafts (no drafting: every token its own step,
    and ms per step is ms per token).  The ms is the median of the answers' own decode_ms over their steps; the
    acceptance the answers' drafts together.  (None, (0, 0)) when no answer carries the figures."""
    per, acc, off = [], 0, 0
    for a in answers:
        steps = a.get("produced", 0) - a.get("d_acc", 0)
        if a.get("decode_ms", 0) > 0 and steps > 0:
            per.append(a["decode_ms"] / steps)
        acc += a.get("d_acc", 0)
        off += a.get("d_off", 0)
    return (median(per) if per else None), (acc, off)


def pct(new: float, base: float) -> str:
    return f"{(new - base) / base * 100.0:+.1f}%" if base > 0 else "n/a"


def record_line(r: dict) -> str:
    """The one-line result record (the standard's 'What a result line records')."""
    pr = " / ".join(f"{n // 1024}K {r['prompt'][n][0]:.0f}" for n in sorted(r["prompt"]))
    return " | ".join([r["machine"], r["gpus"], r["driver"], r["model"], r["config"], r["commit"], f"v{r['version']}",
                       f"decode {fmt_stats(r['decode'])}", f"prompt {pr or 'n/a'}", r["date"]] +
                      ([r["note"]] if r.get("note") else []))


RECORD_DECODE = re.compile(r"^decode ([\d.]+) \(([\d.]+)-([\d.]+)\)$")


def parse_record(line: str) -> dict:
    """A result line back into its fields (for tools reading maya-bench-results.txt)."""
    p = [x.strip() for x in line.strip().split(" | ")]
    if len(p) < 10:
        raise ValueError("not a --bench result line")
    m = RECORD_DECODE.match(p[7])
    if not m or not p[8].startswith("prompt "):
        raise ValueError("not a --bench result line")
    prompt = {}
    for part in p[8][len("prompt "):].split(" / "):
        if part != "n/a":
            k, v = part.split()
            prompt[int(k[:-1]) * 1024] = float(v)
    return {"machine": p[0], "gpus": p[1], "driver": p[2], "model": p[3], "config": p[4], "commit": p[5],
            "version": p[6].lstrip("v"), "decode": tuple(float(x) for x in m.groups()), "prompt": prompt,
            "date": p[9], "note": " | ".join(p[10:])}


def quiet_reasons(busy_gpus, locks, load, hot) -> list:
    """Why this machine is not quiet enough for a speed number (the standard's 'Before every run'): another program
    on the GPU(s), a GPU lock someone holds, CPU load 2 or more, a 'too hot' flag.  [] = quiet."""
    out = [f"GPU {g} is in use ({why})" for g, why in busy_gpus]
    out += [f"GPU lock {name} is held: {who or '(no note)'}" for name, who in locks]
    if load is not None and load >= 2.0:
        out.append(f"CPU load {load:.1f} (needs < 2)")
    out += [f"{p} exists (the machine is too hot)" for p in hot]
    return out


# (Windows draws the desktop on the same card: nvidia-smi's "compute apps" then list every program that draws a
#  window - dwm.exe, explorer.exe, the browser - with no memory figure.  They are not another job on the GPU.)
DESKTOP_APPS = {"dwm.exe", "explorer.exe", "msedge.exe", "msedgewebview2.exe", "chrome.exe", "firefox.exe",
                "brave.exe", "opera.exe", "vivaldi.exe"}
DESKTOP_MIB = 2048        # (Windows: more memory than this in use on a GPU is another job's, not a desktop's)


def desktop_app(name: str) -> bool:
    """A Windows program that only draws on the GPU: the desktop's own (anything in the Windows folder) or a
    browser."""
    parts = [x for x in re.split(r"[\\/]", name.lower()) if x]
    return bool(parts) and (parts[-1] in DESKTOP_APPS or "windows" in parts[:-1])


# (issue #3: inside a container - an unprivileged LXC, Docker, Podman - nvidia-smi names GPU processes by the
#  HOST's pid, so every one of them looks "outside this container", our own Saguaro server included.  The quiet
#  check detects the container, says the pid is a host pid that may be Saguaro itself, and recognises our own
#  server when one runs here and the card's in-use memory is (near) all that process's.)
ENGINE_NAME = re.compile(r"(?:^|/)(?:saguaro-[a-z0-9_-]+|maya-metal)(?:\.exe)?$", re.I)
VRAM_MATCH_MIB = 2048      # (a compute app's MiB and the card's total in-use MiB this close apart: the app holds
                           #  (near) all the card - the candidate for "our own server", not a stranger beside it)
_CONTAINER = None          # (in_container()'s answer, decided once)


def _detect_container() -> bool:
    """The container checks one by one: Podman's /run/.containerenv, Docker's /.dockerenv, systemd's $container in
    pid 1's environment, a cgroup path naming docker/lxc/kubepods/containerd/libpod, and systemd-detect-virt -c
    (which also catches LXC).  Any hit says container; none, or no way to look, says not."""
    for p in ("/run/.containerenv", "/.dockerenv"):
        try:
            if Path(p).exists():
                return True
        except OSError:
            pass
    try:
        if b"container=" in Path("/proc/1/environ").read_bytes():
            return True
    except OSError:
        pass
    try:
        if re.search(r"docker|lxc|kubepods|containerd|libpod",
                     Path("/proc/self/cgroup").read_text(errors="replace")):
            return True
    except OSError:
        pass
    virt = _out(["systemd-detect-virt", "-c"], timeout=5).strip().lower()
    return bool(virt) and virt not in ("none", "no")


def in_container() -> bool:
    """Are we inside a container (Docker, Podman, LXC, ...)?  nvidia-smi then reports the HOST's pids, and a GPU
    process this system cannot see may well be our own Saguaro server (issue #3).  Decided once, kept."""
    global _CONTAINER
    if _CONTAINER is None:
        _CONTAINER = _detect_container()
    return _CONTAINER


def saguaro_here() -> bool:
    """A Saguaro server or engine runs on this system right now (a psutil look at the cmdlines: 'serve.server', or
    one of our engine binaries - saguaro-qfn, saguaro-glm, maya-metal, ...).  Inside a container nvidia-smi lists
    GPU processes by host pid and names none of them, so this is how the quiet check can tell 'that pid may be
    ours' from a stranger's.  False without psutil, or when the scan fails."""
    try:
        import psutil
    except ImportError:
        return False
    me = os.getpid()
    try:
        procs = psutil.process_iter(["cmdline"])
    except Exception:                                    # noqa: BLE001 - psutil's own idea of a failed scan
        return False
    for p in procs:
        try:
            if p.pid == me:
                continue
            cmd = p.info.get("cmdline") or []
        except Exception:                                # noqa: BLE001 - a process ended under the scan
            continue
        if not cmd:
            continue
        if any("serve.server" in c for c in cmd) or any(ENGINE_NAME.search(c) for c in cmd):
            return True
    return False


def vram_matches(mib: str, used) -> bool:
    """nvidia-smi's per-process MiB and the card's total in-use MiB within VRAM_MATCH_MIB of each other: the
    process holds (near) all the card's memory - the figure that makes 'our own server' a fair claim."""
    num = re.match(r"(\d+)", (mib or "").strip())
    if not num or used is None:
        return False
    return abs(int(num.group(1)) - used) <= VRAM_MATCH_MIB


def proc_said(pid: str, mib: str, container: bool = True, ours: bool = False) -> str:
    """An nvidia-smi compute-app row whose process name says nothing - "[Not Found]" is what nvidia-smi prints
    inside a container, where the pid belongs to the host's pid namespace (issue #1 item 6: 'GPU 1 is in use
    (pid 255188 [Not Found])' left the reporter guessing at their own 148 MiB idle ComfyUI).  A pid that IS
    visible here gets its own name from /proc/<pid>/comm; one that is not says where it lives, with nvidia-smi's
    memory figure.  Inside a container the pid is a host pid whoever owns it (issue #3: the pid the check called
    "outside this container" was the reporter's own Saguaro server in the same LXC), so the words say that - and
    'our own Saguaro server' when the caller matched the process to one running here (ours).  container=False
    (the Windows caller: no pid namespaces, no /proc there) keeps the line to the bare pid and figure without
    the container's words."""
    try:
        comm = Path(f"/proc/{pid}/comm").read_text(errors="replace").strip()
    except (OSError, ValueError):        # no /proc (Windows), a gone process, an odd pid string
        comm = ""
    if comm:
        return f"pid {pid} {comm}"
    num = re.match(r"(\d+)", mib.strip()) if mib else None
    tail = f", {num.group(1)} MiB in use" if num else ""
    if not container:
        return f"pid {pid}{tail}"
    if in_container():
        who = "a host pid: our own Saguaro server" if ours else "a host pid: inside a container this may be Saguaro itself"
        return f"pid {pid} ({who}{tail})"
    return f"a process outside this container, pid {pid}{tail}"


def small_holder(mib, util) -> bool:
    """A compute app holding `mib` MiB on a card at `util` % busy: under both SMALL_MIB and SMALL_UTIL_PCT, a note
    for the report instead of a refusal (issue #4: a shared box's image server idling on 148 MiB).  A figure that
    is missing is no claim of small: strict there, as ever."""
    return (mib is not None and mib < SMALL_MIB
            and util is not None and util < SMALL_UTIL_PCT)


def quiet_notes(noted) -> list:
    """The small holders said in place of a refusal (issue #4): one report line each - what holds the card, and
    why it is only noted - [] when the check noted none."""
    return [f"GPU {g} also held by {why} - under {SMALL_MIB} MiB and the card under {SMALL_UTIL_PCT}% busy: "
            f"noted, not refused" for g, why in noted]


def gpus_busy_nvidia(apps_csv: str, util_csv: str, ours, windows: bool = False) -> tuple:
    """nvidia-smi's compute apps (gpu index,pid,name[,MiB]) and readings (index,utilization %[,MiB in use]) ->
    (busy, noted), both [(index, why)] of our GPUs (ours: index list, or None for all) another program uses:
    `busy` refuses the run, `noted` is said in the report and gone past (small_holder: an app under SMALL_MIB MiB
    on a card under SMALL_UTIL_PCT % busy).  Linux: any compute app counts; one whose name says nothing inside a
    container is said as the host pid it is, and as our own Saguaro server when one runs here and the card's
    in-use memory matches it (issue #3).  Windows: that list holds every program that draws a window, so only one
    with a memory figure that is not the desktop's counts - and the GPU's own readings decide: 20% busy, or more
    than DESKTOP_MIB in use."""
    out, noted, drawing = [], [], {}
    mem, util_of = {}, {}                         # (the card's total in-use MiB and its busy %, per GPU index)
    for row in util_csv.splitlines():
        f = [x.strip() for x in row.split(",")]
        if len(f) > 1 and f[0].isdigit() and f[1].isdigit():
            util_of[int(f[0])] = int(f[1])
        if len(f) > 2 and f[0].isdigit() and re.match(r"\d", f[2]):
            mem[int(f[0])] = int(f[2])
    found_here = None                               # (saguaro_here(), looked up once, only if a row needs it)
    for row in apps_csv.splitlines():
        f = [x.strip() for x in row.split(",")]
        if len(f) >= 3 and f[0].isdigit() and (ours is None or int(f[0]) in ours):
            name = re.split(r"[\\/]", f[2])[-1]
            if windows and (desktop_app(f[2]) or not (len(f) > 3 and re.match(r"\d", f[3]))):
                if not desktop_app(f[2]):
                    drawing.setdefault(int(f[0]), []).append(name)
                continue
            mib = re.match(r"(\d+)", f[3]) if len(f) > 3 else None
            if name.lower() in ("[not found]", "[n/a]", "unknown", ""):     # (#1 item 6: name the process anyway)
                if found_here is None:
                    found_here = not windows and in_container() and saguaro_here()
                why = proc_said(f[1], f[3] if len(f) > 3 else "", container=not windows,
                                ours=found_here and vram_matches(f[3] if len(f) > 3 else "", mem.get(int(f[0]))))
            else:
                why = f"pid {f[1]} {name}"
            if small_holder(int(mib.group(1)) if mib else None, util_of.get(int(f[0]))):
                noted.append((int(f[0]), why))
            else:
                out.append((int(f[0]), why))
    seen = {g for g, _ in out}
    for row in util_csv.splitlines():
        f = [x.strip() for x in row.split(",")]
        if not (len(f) >= 2 and f[0].isdigit() and int(f[0]) not in seen and (ours is None or int(f[0]) in ours)):
            continue
        g = int(f[0])
        who = ": " + ", ".join(sorted(set(drawing.get(g, [])))[:4]) if drawing.get(g) else ""
        if f[1].isdigit() and int(f[1]) >= 20:
            out.append((g, f"{f[1]}% busy{who}"))
        elif windows and len(f) > 2 and f[2].isdigit() and int(f[2]) > DESKTOP_MIB:
            out.append((g, f"{f[2]} MiB in use by other programs{who}"))
    return out, noted


def lock_names(backend: str, gpus) -> list:
    """The lock files our run takes: gpu<N> for each NVIDIA GPU it uses, radeon on AMD."""
    if backend == "hip":
        return ["radeon"]
    return [f"gpu{i}" for i in (gpus or [0])]


# ------------------------------------------------------------------------------------------------ the machine
def _out(cmd, timeout=15) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def lock_dirs() -> list:
    ds = list(LOCK_DIRS) + ([os.environ["SAGUARO_GPU_LOCKS"]] if os.environ.get("SAGUARO_GPU_LOCKS") else [])
    return [Path(d).expanduser() for d in ds if Path(d).expanduser().is_dir()]


def held_locks(names, mine="") -> list:
    out = []
    for d in lock_dirs():
        for n in names:
            p = d / n
            if p.exists():
                who = p.read_text(errors="replace").strip().splitlines()[:1] if p.is_file() else []
                if not (mine and who and who[0] == mine):
                    out.append((str(p), who[0] if who else ""))
    return out


def busy_threads(a, b) -> float:
    """Two /proc/stat 'cpu' lines a second apart -> how many CPU threads were busy on average (the load now)."""
    x, y = [int(v) for v in a.split()[1:]], [int(v) for v in b.split()[1:]]
    d = [q - p for p, q in zip(x, y)]
    total = sum(d[:8])
    idle = d[3] + (d[4] if len(d) > 4 else 0)            # (idle + iowait)
    return (total - idle) / total * (os.cpu_count() or 1) if total > 0 else 0.0


def cpu_load_now():
    """The CPU load over the last second (busy threads), not the 1-minute average - that one still counts a model
    load that just ended for a minute or two; the average where /proc/stat is missing, None on Windows."""
    try:
        a = Path("/proc/stat").read_text().splitlines()[0]
        time.sleep(1.0)
        return busy_threads(a, Path("/proc/stat").read_text().splitlines()[0])
    except OSError:
        pass
    try:
        return os.getloadavg()[0]
    except (AttributeError, OSError):
        return None                          # (Windows: no load figure - the GPU check stands)


def on_windows() -> bool:
    return os.name == "nt"


def lock_ok_asked(flag: bool = False) -> bool:
    """--bench-lock-ok, or SAGUARO_BENCH_LOCK_OK=1: a GPU lock that is already held (taken by hand for this run) is
    accepted - the run neither takes nor releases it.  Default: strict, a held lock stops the benchmark."""
    return bool(flag) or os.environ.get("SAGUARO_BENCH_LOCK_OK", "").strip().lower() in ("1", "true", "yes", "on")


def anyway_asked(flag: bool = False) -> bool:
    """--bench-anyway, or SAGUARO_BENCH_ANYWAY=1 (issue #4): the run goes on whatever the machine holds - the quiet
    check's findings are said on the console and written to the report instead of refusing it, and it does not wait
    for a quiet machine.  Default: the quiet check stands."""
    return bool(flag) or os.environ.get("SAGUARO_BENCH_ANYWAY", "").strip().lower() in ("1", "true", "yes", "on")


def bench_out_dir(flag=None):
    """--bench-out DIR, or SAGUARO_BENCH_DIR=DIR (defect 2, found 12-20 - a bench of a production install from
    outside overwrote the install's own saguaro-bench.txt / .log / -results.txt): where --bench and --compare write
    their files (saguaro-bench.txt, saguaro-bench.log, saguaro-bench-other.log, saguaro-bench.json,
    saguaro-bench-results.txt) and the plain run's throwaway conversations folder.  The flag wins over the env;
    None (the default): the Saguaro folder (ROOT), as before."""
    p = str(flag or os.environ.get("SAGUARO_BENCH_DIR") or "").strip()
    return Path(p).expanduser() if p else None


def machine_quiet(backend: str, gpus, lock_note="", lock_ok: bool = False, notes=None) -> list:
    """Why this machine is not quiet enough for a speed number ([] = quiet).  `notes` (a list the caller keeps):
    the small holders the check noted instead of refusing (issue #4), one line each - set to the last check's notes,
    so a wait_quiet loop leaves the machine as it found it at the end."""
    noted = []
    if backend == "hip":
        busy = []
        txt = _out(["rocm-smi", "--showuse", "--json"])
        try:
            for card, v in json.loads(txt or "{}").items():
                u = next((int(float(x)) for k, x in v.items() if "GPU use" in k), 0)
                if u >= 20:
                    busy.append((card, f"{u}% busy"))
        except (ValueError, AttributeError):
            pass
    elif backend == "metal":
        busy = []
    else:
        # (compute apps name their GPU by bus id: mapped to nvidia-smi's index first)
        idx, util = {}, []
        for row in _out(["nvidia-smi", "--query-gpu=index,pci.bus_id,utilization.gpu,memory.used",
                         "--format=csv,noheader,nounits"]).splitlines():
            f = [x.strip() for x in row.split(",")]
            if len(f) >= 3:
                idx[f[1].lower()] = f[0]
                util.append(",".join([f[0], f[2]] + f[3:4]))
        apps = []
        for row in _out(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,process_name,used_memory",
                         "--format=csv,noheader"]).splitlines():
            f = [x.strip() for x in row.split(",")]
            if len(f) >= 3 and f[0].lower() in idx:
                apps.append(",".join([idx[f[0].lower()]] + f[1:4]))
        busy, noted = gpus_busy_nvidia("\n".join(apps), "\n".join(util), gpus, windows=on_windows())
    load = cpu_load_now()
    hot = [p for p in list(HOT_FLAGS) + ([os.environ["SAGUARO_HOT_FLAG"]] if os.environ.get("SAGUARO_HOT_FLAG") else [])
           if Path(p).expanduser().exists()]
    locks = [] if lock_ok else held_locks(lock_names(backend, gpus), lock_note)
    if notes is not None:
        notes[:] = quiet_notes(noted)
    return quiet_reasons(busy, locks, load, hot)


def wait_quiet(backend, gpus, wait_min: float, say, lock_note="", lock_ok: bool = False, notes=None) -> list:
    """Wait (up to wait_min minutes) for a quiet machine; [] when quiet, else the reasons it still is not.
    `notes`: as machine_quiet's - the last check's noted small holders, whatever the wait ended in."""
    t_end = time.time() + wait_min * 60
    told = None
    while True:
        why = machine_quiet(backend, gpus, lock_note, lock_ok, notes)
        if not why or time.time() >= t_end:
            return why
        kind = [re.sub(r"[\d.]+", "#", x) for x in why]     # (said again when the reasons change, not their numbers)
        if kind != told:
            say("  waiting for a quiet machine: " + "; ".join(why))
            told = kind
        time.sleep(15)


def take_locks(backend, gpus, note, held_ok: bool = False) -> list:
    """Create our lock files, each in one step and only if nobody has it: of two runs that found the machine quiet
    in the same second, one gets the file.  The run that lost one gives back what it took and raises RuntimeError
    (it must not start beside the other).  held_ok (--bench-lock-ok: a lock taken by hand for this run): a lock
    that is already there is left as it is and is not a loss.  Returns the files taken."""
    taken, lost = [], []
    for d in lock_dirs():
        for n in lock_names(backend, gpus):
            p = d / n
            try:
                with open(p, "x", encoding="utf-8") as f:
                    f.write(note + "\n")
                taken.append(p)
            except FileExistsError:              # (somebody's already)
                if held_ok:
                    continue
                who = p.read_text(errors="replace").strip().splitlines()[:1] if p.is_file() else []
                lost.append(f"{p} ({who[0] if who else 'no note'})")
            except OSError:                      # (a folder we cannot write: no lock there, as before)
                pass
    if lost:
        release_locks(taken, note)
        raise RuntimeError("another run took " + ", ".join(lost) + " first")
    return taken


def release_locks(taken, note):
    for p in taken:
        try:
            if p.read_text(errors="replace").strip().splitlines()[:1] == [note]:
                p.unlink()
        except OSError:
            pass


def gpu_summary(backend: str, found) -> tuple:
    """('3x Tesla V100-PCIE-32GB', driver) of the GPUs a run uses."""
    names = [g.get("name", "?") for g in found]
    if not names:
        return ("Apple GPU" if backend == "metal" else "?"), "?"
    groups = []
    for n in dict.fromkeys(names):
        c = names.count(n)
        groups.append(f"{c}x {n}" if c > 1 else n)
    drv = next((str(g["driver"]) for g in found if g.get("driver")), "")
    if not drv and backend == "hip":
        for p in ("/opt/rocm/.info/version",):
            if Path(p).exists():
                drv = "ROCm " + Path(p).read_text().strip()
    return ", ".join(groups), drv or "?"


def commit_of(root: Path) -> str:
    c = _out(["git", "-C", str(root), "rev-parse", "--short=8", "HEAD"]).strip()
    if c and _out(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"]).strip():
        c += "+changes"
    return c or "?"


# ------------------------------------------------------------------------------------------------ one session
class Session:
    """One engine process: start, READY, GEN requests (tokens + DONE), QUIT - every phase timed."""

    def __init__(self, cmd, env, cwd, log_path: Path):
        self.log_path = log_path
        self.log = open(log_path, "w", encoding="utf-8")
        self.t0 = time.time()
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True,
                                  env=env, cwd=cwd, bufsize=1)
        self.multi = 0                       # READY ... multi=<n>: n conversations at once (GEN lines carry rid)
        self.batch = 0                       # INFO ... batch_slots=<n> (QFN): n BGEN slots, BT / BDONE lines
        self.lines = []                      # (stdout lines before READY: an engine's own drafting choice ...)
        while True:
            line = self.p.stdout.readline()
            if not line:
                self.close()
                raise RuntimeError(f"the engine stopped while loading (its log: {log_path})")
            if line.startswith("READY"):
                words = [w for w in line.split() if w.startswith("multi=")]
                # (a number as the server reads it; multi=<not-a-number> still said "several at once": treat it as
                #  one place on rid-tagged lines, as the old any(...) did, rather than sending it plain GEN lines)
                self.multi = next((int(w[6:]) for w in words if w[6:].isdigit()), 1 if words else 0)
                break
            self.lines.append(line.rstrip())
            self.batch = max(self.batch, next((int(w[12:]) for w in line.split()
                                               if w.startswith("batch_slots=") and w[12:].isdigit()), 0))
            self.log.write(line if line.endswith("\n") else line + "\n")   # (the start lines: stdout's, kept too)
            self.log.flush()
        self.load_s = time.time() - self.t0

    def gen(self, ids, n_new):
        """(DONE fields as a dict, the answer's tokens); raises on ERR.  self.timing: this request's (sent, first
        token, DONE) clocks - its turn record's times (bench_turn).  An engine whose start said batch_slots=<n>
        (QFN, issue #18: the solo decode loop is gone) answers a request of more than one token in a batch slot -
        gen_batch, the way its server drives it; the plain GEN line is for the engines that still run one."""
        if self.batch and n_new > 1:
            return self.gen_batch(ids, n_new)
        t_sent = time.time()
        self.timing = (t_sent, None, None)
        self.p.stdin.write(gen_line(n_new, ids, self.multi))
        self.p.stdin.flush()
        toks = []
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"the engine stopped during the benchmark (its log: {self.log_path})")
            t = token_of(line, self.multi)
            if t is not None:
                if not toks:
                    self.timing = (t_sent, time.time(), None)
                toks.append(t)
                continue
            f = reply_fields(line, self.multi)
            if f is None:
                self.lines.append(line.rstrip())   # (the engine's own lines between the answers: its INFO and, from
                continue                           #  saguaro-qfn, its STAT speed lines - they go to its stdout)
            if f[0] == "ERR":
                raise RuntimeError("the engine refused a benchmark request: " + " ".join(f[1:]))
            self.timing = (t_sent, self.timing[1], time.time())
            return parse_done(f), toks

    def gen_batch(self, ids, n_new):
        """The same (dict, tokens) for a QFN engine's batch slot (issue #18: GEN n>1 is refused - the solo decode
        loop is gone): BGEN 0 <n_new> ... into a free slot, the way the server drives decode (serve/qfn_engine.py's
        generate_batched), and the answer read off the engine's own lines - the two shapes it answers in:
        - the old way: the admission on the control lines (its T, its DONE's read figures, BADM <slot> 1) and the
          slot writing on in BT / BDONE;
        - SAGUARO_SLOT_ADMIT: BQ 1 (the read goes beside the slots), then the slot's lines - BRA 1's read figures,
          BT for every token, BDONE for the slot's own.
        BADM <slot> 0 ends the answer at its admission (the DONE above carries its figures); ERR / BRE / a refused
        admission raise as gen's ERR does."""
        t_sent = time.time()
        self.timing = (t_sent, None, None)
        self.p.stdin.write(f"BGEN 0 {n_new} temperature=0 " + ",".join(map(str, ids)) + "\n")
        self.p.stdin.flush()
        toks, adm, fig = [], None, None   # (the answer's tokens, the admission's DONE fields, BRA 1's read figures)
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"the engine stopped during the benchmark (its log: {self.log_path})")
            f = line.split()
            if not f:
                continue
            if f[0] == "ERR" or f[0] == "BRE":
                raise RuntimeError("the engine refused a benchmark request: " + " ".join(f[1:]))
            if f[0] == "BRA" and len(f) > 2 and f[1].isdigit():
                if f[2] != "1":           # (BRA <slot> 0 <why>: the read ended without an answer - a refusal)
                    raise RuntimeError("the engine ended a benchmark request at its admission: " +
                                       (" ".join(f[3:]) or "the slot would not hold it"))
                kv = dict(x.partition("=")[::2] for x in f[3:] if "=" in x)
                fig = {"prompt": int(float(kv["prompt"])) if _isnum(kv.get("prompt", "x")) else 0,
                       "reused": int(float(kv.get("reused") or 0)),
                       "prompt_ms": float(kv["read_ms"]) if _isnum(kv.get("read_ms", "x")) else 0.0}
                continue
            if f[0] == "BQ":
                continue                  # (the engine's own verdict on the admission: beside the slots or the old way)
            if f[0] == "BT" and len(f) > 2 and f[1].isdigit():
                t = int(f[2])
            elif f[0] == "T" and len(f) > 1 and f[1].isdigit():
                t = int(f[1])             # (the old way's admission's own token, on the control lines)
            else:
                t = None
            if t is not None:
                if not toks:
                    self.timing = (t_sent, time.time(), None)
                toks.append(t)
                continue
            if f[0] == "DONE":
                adm = parse_done(f)       # (the admission's figures: the read's prompt / prompt_ms / reused)
                continue
            if f[0] == "BADM" and len(f) > 2 and f[1].isdigit():
                why = f[3] if len(f) > 3 else ""
                if f[2] == "0":
                    if why in ("ram", "solo"):
                        # (a slot could not hold the conversation: the server waits for room and retries a slot;
                        #  the bench runs one request at a time with nothing to wait for - say the refusal)
                        raise RuntimeError("the engine would not hold a benchmark request in a batch slot: " + why)
                    self.timing = (t_sent, self.timing[1], time.time())
                    # (the answer ended at its admission: the DONE above carries its figures)
                    return batch_answer(adm, fig, toks), toks
                continue                  # (BADM 1: the slot writes the rest - BT / BDONE follow)
            if f[0] == "BDONE" and len(f) > 2 and f[1].isdigit():
                self.timing = (t_sent, self.timing[1], time.time())
                return batch_answer(adm, fig, toks,
                                    produced=int(f[2]) if f[2].isdigit() else len(toks),
                                    finish=f[3] if len(f) > 3 else "",
                                    decode_ms=float(f[4]) if len(f) > 4 and _isnum(f[4]) else 0.0,
                                    d_acc=int(f[7]) if len(f) > 7 and f[7].isdigit() else 0,
                                    d_off=int(f[8]) if len(f) > 8 and f[8].isdigit() else 0), toks
            self.lines.append(line.rstrip())   # (the engine's own lines between the answers: PP, RHB, INFO, STAT ...)

    def close(self) -> float:
        t = time.time()
        try:
            if self.p.poll() is None:
                self.p.stdin.write("QUIT\n")
                self.p.stdin.flush()
                self.p.wait(timeout=30)
        except (OSError, subprocess.TimeoutExpired, ValueError):
            pass
        if self.p.poll() is None:            # (a slow teardown costs the bench nothing it measures)
            self.p.kill()
            self.p.wait()
        self.log.close()
        for pipe in (self.p.stdin, self.p.stdout):        # (the session is over: its pipes go with it)
            try:
                pipe.close()
            except (OSError, ValueError):
                pass
        return time.time() - t


def plan_prompts(doc, ctx: int, sizes=PROMPT_SIZES, repeats=REPEATS):
    """The prompts: for each size, `repeats` slices of the docs' tokens with different openings (nothing reused
    between them, nor with the warm-up's, which opens at the end) - sizes the config's context or the docs cannot
    hold are left out."""
    out = {}
    step = 997
    for n in sizes:
        if n + 64 > ctx or n + step * (len(sizes) * repeats) > len(doc):
            continue
        out[n] = [doc[(len(out) * repeats + k) * step:(len(out) * repeats + k) * step + n] for k in range(repeats)]
    warm = doc[-min(sizes[0], len(doc)):]
    return out, warm


def plan_parallel(doc, ctx: int, size: int = PROMPT_SIZES[0], ns=PARALLEL_NS, step=997, after=6):
    """The several-at-once prompts: max(ns) slices of the docs' tokens opening after every window the standard
    run opened (`after` windows of `step`: the 2K and 8K ones - an 8K one runs far past its opening, and these
    slices sit behind the last of those ranges, but none shares an opening with a standard window, so as in
    plan_prompts different openings mean different prefixes and nothing is checkpoint-reused here either).  {}
    when the docs cannot hold them or the context is too small (the section is then skipped with a note)."""
    n_max = max(ns)
    if size + 64 > ctx or len(doc) < step * (after + n_max - 1) + size:
        return {}
    return {size: [doc[step * (after + i):step * (after + i) + size] for i in range(n_max)]}


def prompt_text_files(names) -> list:
    """Of a commit's file names, the ones --bench cuts its prompts from, in order: README.md, docs/*.md,
    bench/results/*.md (each folder's own files, sorted by name)."""
    pick = lambda d: sorted(n for n in names if n.startswith(d) and n.endswith(".md") and "/" not in n[len(d):])  # noqa
    return [n for n in names if n == "README.md"] + pick("docs/") + pick("bench/results/")


def input_hashes(chats, prompts, warm) -> dict:
    """{request name (run_session's): a hash of its input tokens} - two runs asked the same thing when these are
    equal (the 2K / 8K prompts are cut from the docs, which change)."""
    h = lambda ids: hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:16]  # noqa: E731
    out = {"warm-up": h(warm)}
    out.update({f"decode {i + 1}": h(ids) for i, ids in enumerate(chats)})
    out.update({f"prompt {n // 1024}K #{k + 1}": h(ids) for n, slices in prompts.items()
                for k, ids in enumerate(slices)})
    return out


def run_session(start, chats, prompts, warm, label, say, decode_tokens: int = DECODE_TOKENS,
                par: dict | None = None, cfg_places: int = 1) -> dict:
    """Everything one round measures, in one engine session: the warm-up answer, the decode answers, the prompts
    and - with `par` (plan_parallel's plan) - the several-at-once rounds, the engine still warm and open.
    Returns the samples, the greedy tokens of every request (exactness), the several-at-once figures (or None)
    and the wall time of each phase."""
    ph = {}
    turns = []                                           # (every measured request's turn record: saguaro-bench.json)
    s = Session(*start)
    ph["load"] = s.load_s
    say(f"  {label}loaded in {s.load_s:.0f} s")
    par_runs = None
    try:
        t = time.time()
        _, wtok = s.gen(warm, WARM_TOKENS)               # (warm-up: a 2K prompt and a short answer)
        ph["warm-up"] = time.time() - t
        answers, toks = [], {"warm-up": wtok}
        t = time.time()
        for i, ids in enumerate(chats):
            d, tk = s.gen(ids, decode_tokens)
            answers.append(d)
            toks[f"decode {i + 1}"] = tk
            turns.append(bench_turn(f"decode {i + 1}", d, s.timing, len(tk)))
            say(f"  {label}decode  {decode_speed(d):6.1f} tokens/s  ({d['produced']} tokens)")
        ph["decode"] = time.time() - t
        t = time.time()
        reads, reused = {n: [] for n in prompts}, 0
        for k in range(max((len(v) for v in prompts.values()), default=0)):
            for n, slices in prompts.items():            # (2K, 8K, 2K, 8K ...: a slow drift touches both alike)
                d, tk = s.gen(slices[k], 1)
                reads[n].append(prompt_speed(d))
                reused += d["reused"]
                toks[f"prompt {n // 1024}K #{k + 1}"] = tk
                turns.append(bench_turn(f"prompt {n // 1024}K #{k + 1}", d, s.timing, len(tk)))
                say(f"  {label}prompt  {reads[n][-1]:6.0f} tokens/s  ({n} tokens)")
        ph["prompts"] = time.time() - t
        if par is not None:
            t = time.time()
            par_runs = run_parallel(s, par, decode_tokens, cfg_places, say, label, turns=turns)
            ph["several"] = time.time() - t
        lines = s.lines
    finally:
        ph["stop"] = s.close()
    lines = lines + s.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return {"answers": answers, "reads": reads, "tokens": toks, "phases": ph, "engine_lines": lines,
            "reused": reused, "parallel": par_runs, "turns": turns}


def _turn_record():
    """serve/turn_record.py (the one turn-record schema the server's GET /metrics/turns uses too)."""
    try:
        from serve import turn_record
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from serve import turn_record
    return turn_record


def bench_turn(label: str, d: dict, timing, n_tokens: int | None = None, **kw) -> dict:
    """One measured request as a turn record (schema 1, source "bench"): the engine's DONE figures (parse_done's
    dict) and the bench's own clocks - timing = (sent, first token, DONE), time.time() seconds, None: not seen."""
    TR = _turn_record()
    sent, first, end = (tuple(timing or ()) + (None, None, None))[:3]
    produced = d.get("produced")
    offered = d.get("d_off")
    return TR.record(source="bench", label=label, time=sent, end=end,
                     prompt_tokens=d.get("prompt"), reused_tokens=d.get("reused"),
                     read_tokens=max(0, (d.get("prompt") or 0) - (d.get("reused") or 0)) if d.get("prompt") else None,
                     read_ms=d.get("prompt_ms"), first_token_ms=TR.ms_between(sent, first),
                     generated_tokens=n_tokens if n_tokens is not None else produced,
                     write_ms=TR.ms_between(first, end) if first else None,
                     engine_generated=produced, engine_write_ms=d.get("decode_ms"),
                     drafts_offered=offered, drafts_accepted=d.get("d_acc") if offered is not None else None,
                     finish=kw.pop("finish", None) or d.get("finish") or None, **kw)


# ------------------------------------------------------------------------------------------------ several at once
def parallel_places(cfg: dict, reported: int = 0) -> int:
    """How many answers this engine sends out at once: what it said when it started (READY ... multi=<n>, or
    QFN's INFO ... batch_slots=<n>) when it said, else what the config asks for - its "parallel": N (QFN's
    server turns it into the engine's --batch) or a --parallel / --batch / --slots in its args; at least 1."""
    if reported:
        return max(1, int(reported))
    try:
        out = int(cfg.get("parallel") or 0)
    except (TypeError, ValueError):
        out = 0
    a = [str(x) for x in cfg.get("args") or []]
    for k in ("--parallel", "--batch", "--slots"):
        if k in a[:-1]:
            try:
                out = max(out, int(a[a.index(k) + 1]))
            except ValueError:
                pass
    return max(1, out)


def parallel_ns(places: int) -> tuple:
    """Of 1, 2 and 4 answers at once, the ones this run measures and the ones it skips (the engine has `places`
    places; the skipped ones are said in the table)."""
    return ([n for n in PARALLEL_NS if n <= places], [n for n in PARALLEL_NS if n > places])


def _par_line(s) -> tuple:
    """The engine's next line as (text, fields); the round ends as plainly as Session.gen reads an ERR."""
    line = s.p.stdout.readline()
    if not line:
        raise RuntimeError(f"the engine stopped during the several-at-once round (its log: {s.log_path})")
    f = line.split()
    if f and f[0] == "ERR":
        raise RuntimeError("the engine refused a parallel benchmark request: " + " ".join(f[1:]))
    return line, f


def parallel_phase(s, slices, n_new: int, turns: list | None = None) -> tuple:
    """ref/parallel.py's method on the engine's own lines: every request written before the first answer is read
    (all sent together), then read until every one of them has ended: its DONE / BDONE, an answer ending at its
    admission (BADM <slot> 0), or a slot the engine says died (BRE <slot> <why>) or whose read ended without an
    answer (BRA <slot> 0 <why>) - the protocol's own terminal lines for a slot: its part of the round ends there,
    "failed: <why>" in place of its tok/s, and the round never hangs waiting for a BDONE that will not come.
    Returns (total tok/s over the
    whole round - a failed slot's tokens are unknown and count for nothing - and every request's own figure in
    the order they were sent: its tok/s, its time from its own GEN line to its end, prompt read and turn
    waiting included, or its "failed:" line).  The two several-conversation protocols: rid (READY multi=<n>:
    GEN rid=<id> in, T / DONE <rid> out) and QFN's slots (INFO batch_slots=<n>: BGEN <slot> in, BT / BDONE
    <slot> out, the answer that ends at its admission named by that admission's control DONE and BADM
    <slot> 0) - a slot engine takes every round on BGEN, the 1-answer round too (issue #18: it refuses GEN n>1).
    The engines without slots take one request alone on the plain GEN line every engine knows.  `turns`: a list
    each request's turn record (bench_turn, label "parallel <n> #<i>") is appended to."""
    n = len(slices)
    ids_of = lambda ids: ",".join(map(str, ids))                        # noqa: E731
    # QFN: one request per batch slot - and every round goes in as BGEN (issue #18: the engine refuses GEN n>1)
    slots = bool(s.batch)
    if slots:
        reqs = [f"BGEN {i} {n_new} temperature=0 {ids_of(ids)}" for i, ids in enumerate(slices)]
    elif s.multi:
        reqs = [gen_line(n_new, ids, True, i)[:-1] for i, ids in enumerate(slices)]
    else:
        reqs = [gen_line(n_new, ids, False)[:-1] for i, ids in enumerate(slices)]
    t_w, t0 = {}, time.time()
    for i, rq in enumerate(reqs):
        t_w[i] = time.time()
        s.p.stdin.write(rq + "\n")
    s.p.stdin.flush()
    got, waiting = {}, set(range(n))
    first, done_of, prompt_of = {}, {}, {}        # (the turn records: each request's first token, its end figures,
    adm_done, ntok, pend = {}, {}, None           #  a slot admission's read figures, the tokens seen)
    failed = {}                                   # (BRE <slot> <why>: the engine's own end of a slot that died;
    admitted = 0                                  #  its reason goes to the table in place of that answer's tok/s)
    while waiting:                                # (QFN: BADM slot 0 means the answer ends at its admission and
        line, f = _par_line(s)                    #  no BDONE will come for it)
        i = None
        if f and len(f) > 1 and f[1].isdigit() and ((slots and f[0] == "BT") or (s.multi and not slots and f[0] == "T")):
            first.setdefault(int(f[1]), time.time())           # (a slot's / a rid's own token)
            ntok[int(f[1])] = ntok.get(int(f[1]), 0) + 1
        elif f and f[0] == "T" and slots:                      # (an admission's tokens on the control lines: the
            pend = pend or [time.time(), 0]                    #  slot it belongs to says BADM next)
            pend[1] += 1
        elif not slots and not s.multi and f and f[0] == "T" and waiting:
            first.setdefault(min(waiting), time.time())
            ntok[min(waiting)] = ntok.get(min(waiting), 0) + 1
        if slots and f and f[0] == "BADM" and len(f) > 2 and f[1].isdigit() and pend:
            first.setdefault(int(f[1]), pend[0])
            ntok[int(f[1])] = ntok.get(int(f[1]), 0) + pend[1]
            pend = None
        if slots:
            if f and f[0] == "BDONE" and len(f) > 2 and f[1].isdigit():
                i, produced = int(f[1]), (int(f[2]) if f[2].isdigit() else 0)
                done_of[i] = {"produced": produced, "finish": f[3] if len(f) > 3 else "",
                              "decode_ms": float(f[4]) if len(f) > 4 and _isnum(f[4]) else None,
                              **({"d_acc": int(f[7]), "d_off": int(f[8])} if len(f) > 8 and f[7].isdigit()
                                 and f[8].isdigit() else {})}
            elif f and f[0] == "BADM" and len(f) > 2 and f[1].isdigit() and f[2] == "0":
                i, produced = int(f[1]), admitted
                done_of[i] = adm_done
            elif f and f[0] == "BADM" and len(f) > 2 and f[1].isdigit():
                prompt_of[int(f[1])] = adm_done   # (the admission's read: the prompt figures of that slot's turn)
                continue
            elif f and f[0] == "DONE" and len(f) > 1 and f[1].isdigit():
                admitted = int(f[1])              # (an admission's first token: its slot says BADM next)
                adm_done = parse_done(f)
                continue
            elif f and f[0] == "BRA" and len(f) > 2 and f[1].isdigit() and f[2] == "1":
                kv = dict(x.partition("=")[::2] for x in f[3:] if "=" in x)
                if _isnum(kv.get("prompt", "x")):     # (a slot admission read beside: its own figures)
                    prompt_of[int(f[1])] = {"prompt": int(float(kv["prompt"])),
                                            "reused": int(float(kv.get("reused") or 0)),
                                            "prompt_ms": float(kv["read_ms"]) if _isnum(kv.get("read_ms", "x"))
                                            else None}
                s.lines.append(line.rstrip())     # (kept with the engine's other lines, as before)
                continue
            elif f and f[0] == "BRA" and len(f) > 2 and f[1].isdigit():
                j = int(f[1])                      # (BRA <slot> 0 <why>: the read ended without an answer - the
                if j in waiting:                   #  slot's own terminal line, as BRE's: ending it here keeps the
                    waiting.discard(j)             #  round from hanging on a slot that will answer nothing)
                    failed[j] = " ".join(f[3:]) or "the engine ended the slot at its admission"
                continue
            elif f and f[0] == "BRE" and len(f) > 1 and f[1].isdigit():
                j = int(f[1])
                if j in waiting:                  # (terminal for that slot: no BT / BDONE follows - ending it
                    waiting.discard(j)            #  here is what keeps the round from hanging on a dead slot)
                    failed[j] = " ".join(f[2:]) or "the engine said the slot died"
                continue
            elif f and f[0] not in ("T", "PP", "STAT", "BSTAT", "PSTAT", "BT", "BADM", "BDONE", "BQ", "BRE"):
                s.lines.append(line.rstrip())
                continue
        elif s.multi:                             # rid-tagged lines, rids 0 .. n-1
            if f and f[0] == "DONE" and len(f) > 1 and f[1].isdigit():
                i, produced = int(f[1]), parse_done(f[:1] + f[2:])["produced"]
                done_of[i] = parse_done(f[:1] + f[2:])
            elif not (f and f[0] in ("T", "PP", "PAUSE", "LP")):
                s.lines.append(line.rstrip())
                continue
        else:                                     # plain GEN lines, answered one at a time in the order written
            t = token_of(line, False)
            if t is not None:
                continue
            fields = reply_fields(line, False)
            if fields is None:
                s.lines.append(line.rstrip())
                continue
            i, produced = min(waiting), parse_done(fields)["produced"]
            done_of[i] = parse_done(fields)
        if i is not None and i in waiting:
            waiting.discard(i)
            got[i] = (produced, time.time() - t_w[i])
    wall = time.time() - t0
    if turns is not None:
        for i in range(n):
            d = dict(prompt_of.get(i) or {}, **{k: v for k, v in (done_of.get(i) or {}).items() if v is not None})
            d.setdefault("prompt", len(slices[i]))
            end = t_w[i] + got[i][1] if i in got else None
            turns.append(bench_turn(f"parallel {n} #{i + 1}", d, (t_w[i], first.get(i), end), ntok.get(i),
                                    finish="error" if i in failed else None, error=failed.get(i)))
    total = sum(p for p, _ in got.values()) / wall if wall > 0 else 0.0   # (a failed slot's tokens: unknown, 0)
    return total, ["failed: " + failed[i] if i in failed else (got[i][0] / got[i][1] if got[i][1] > 0 else 0.0)
                   for i in range(n)]


def run_parallel(s, plan, n_new: int, cfg_places: int, say, label: str = "", turns: list | None = None) -> dict:
    """The several-at-once part of one session: N different 2K prompts sent together for N in 1 / 2 / 4 within
    the engine's places (the config's "parallel" / --parallel / --batch, or what the engine itself said at its
    start), each answer `n_new` greedy tokens; the skipped Ns named for the table."""
    places = max(1, s.multi or s.batch or cfg_places)
    size = min(plan) if plan else 0
    out = {"places": places, "size": size, "runs": [], "skipped": list(PARALLEL_NS)}
    if not plan or not plan.get(size):
        out["note"] = "not measured: the docs are too short for these prompts, or the context too small"
        return out
    run_ns, out["skipped"] = parallel_ns(places)
    for n in run_ns:
        total, each = parallel_phase(s, plan[size][:n], n_new, turns=turns)
        say(f"  {label}{n} at once: total {total:6.1f} tok/s, each "
            + ", ".join(x if isinstance(x, str) else f"{x:.1f}" for x in each))
        out["runs"].append((n, total, each))
    return out


def parallel_section(par) -> list:
    """saguaro-bench.txt's "several at once" part: one line a measured N - the total tok/s and each answer's own,
    the way ref/parallel.py prints them (an answer whose slot the engine died on prints its "failed:" line), and
    the Ns this engine cannot fill.  Nothing at all when the section was skipped (--bench-parallel off): the
    file keeps the bytes of before the several-at-once rounds; the console of the run says why."""
    if not par:
        return []
    if not par["runs"]:
        return ["several at once: " + (par.get("note") or "not measured")]
    out = [f"several at once ({par['size'] // 1024}K-token prompts sent together, {DECODE_TOKENS} tokens each, "
           "greedy, thinking off; each answer's own time includes its prompt read and queueing):"]
    for n, total, each in par["runs"]:      # (an answer whose slot the engine died on (BRE) prints its error)
        out.append(f"  {n} at once: total {total:.1f} tok/s ("
                   + ", ".join(x if isinstance(x, str) else f"{x:.1f}" for x in each) + ")")
    if par["skipped"]:
        out.append(f"  ({', '.join(map(str, par['skipped']))} not measured: this engine runs {par['places']} "
                   f"{'answers' if par['places'] > 1 else 'answer'} at once)")
    return out


# ------------------------------------------------------------------------------------------------ learned files
def learned_files(root: Path, cfg: dict) -> list:
    """The files an engine start reads and may rewrite (expert profiles, drafting and route choices, hot-expert
    scores): this build's data folder, and the files the config names that are small enough not to be a model."""
    gold = root / "data" / GOLDEN_DIR            # (the saved answers, tools/maya_golden.py: no engine reads them)
    out = [p for p in (root / "data").rglob("*") if p.is_file() and gold not in p.parents] \
        if (root / "data").is_dir() else []
    vals =[str(x) for x in cfg.get("args") or []] + [str(v) for v in (cfg.get("env") or {}).values()]
    for v in vals:
        try:
            p = Path(v)
            if p.is_absolute() and p.is_file() and p.stat().st_size <= LEARNED_MAX and p not in out:
                out.append(p)
        except (OSError, ValueError):
            pass
    return out


def choice_files(root: Path, cfg: dict) -> dict:
    """{file: a hash of its bytes} of the saved per-PC choices an engine start reads (what greedy answers may
    legitimately depend on): the learned files, without the test fixtures git tracks in data/'s sub-folders."""
    tracked = {(root / x).resolve() for x in _out(["git", "-C", str(root), "ls-files", "data"]).splitlines()}
    out = {}
    for p in learned_files(root, cfg):
        if p.parent != root / "data" and p.resolve() in tracked:
            continue
        try:
            name = p.relative_to(root).as_posix() if LearnedState._under(p, root) else str(p)
            out[name] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        except OSError:
            pass
    return dict(sorted(out.items()))


def learned_listing(root: Path, cfg: dict) -> list:
    """The learned files that exist now (a file a first start writes shows up as new between two listings)."""
    return sorted(str(p) for p in learned_files(root, cfg))


CAL_FILE = "glm-cpu-cal.txt"     # GLM's kept CPU-lane timing: one line a build (its key starts with the build's own stamp)


def _cal_split(line: str):
    """(key's part after the build stamp, key, values) of a cal line, or None."""
    key, tab, vals = line.rstrip("\n").rpartition("\t")
    if not tab:
        return None
    return key.partition(" | ")[2], key, vals


def share_timing(this_file: Path, other_file: Path) -> int:
    """Both builds run on one CPU and card: the other build's kept timing takes the values this build's priming start
    measured (each build keys its line by its own compile stamp, so two builds time separately - and a timing a few
    percent apart moves experts between the CPU lane and PCIe: other bits, other greedy answers).  Returns the lines set."""
    if not (this_file.is_file() and other_file.is_file()):
        return 0
    mine = {}
    for ln in this_file.read_text(encoding="utf-8", errors="replace").splitlines():
        sp = _cal_split(ln)
        if sp:
            mine[sp[0]] = sp[2]
    out, n = [], 0
    for ln in other_file.read_text(encoding="utf-8", errors="replace").splitlines():
        sp = _cal_split(ln)
        if sp and sp[0] in mine and sp[2] != mine[sp[0]]:
            ln, n = sp[1] + "\t" + mine[sp[0]], n + 1
        out.append(ln)
    other_file.write_text("\n".join(out) + "\n", encoding="utf-8")
    return n


def prime_session(start, warm, say, label):
    """One throw-away engine start: it writes what it keeps on its first start (GLM's CPU-lane timing ...), so every
    round after it - this build's and the other's - starts from that kept state, not from a first start's."""
    s = Session(*start)
    say(f"  {label}priming start: loaded in {s.load_s:.0f} s")
    try:
        s.gen(warm, WARM_TOKENS)
    finally:
        s.close()


def round_order(r: int) -> tuple:
    """--compare: the two builds' order in round r (from 0).  The start that opens a round comes out a little slower
    than the one after it, so the opening build alternates (this, other | other, this | ...): over an even number of
    rounds each build opens as often as the other and the order adds nothing to their difference."""
    return ("this", "other") if r % 2 == 0 else ("other", "this")


class LearnedState:
    """A snapshot of the learned files at the start: restored before each round (both builds start from the same
    state, nothing learned again) and at the end; a second build's data folder gets the same copies (its own files
    put back at the end)."""

    def __init__(self, root: Path, cfg: dict, snap_dir: Path):
        self.root, self.snap = root, snap_dir
        shutil.rmtree(snap_dir, ignore_errors=True)
        self.saved = {}
        for i, p in enumerate(learned_files(root, cfg)):
            dst = snap_dir / f"{i}-{p.name}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            self.saved[p] = dst
        self.others = {}                     # {other root: ({its data files at the start}, {file: bytes or None})}
        self.kept = {}                       # {build root: {file: its copy after the priming start}} (prime_keep)

    @staticmethod
    def _put(src: Path, dst: Path):
        if not dst.exists() or dst.stat().st_size != src.stat().st_size or dst.read_bytes() != src.read_bytes():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    @staticmethod
    def _files(d: Path) -> set:
        """A data folder's files - never the saved answers (data/golden): a restore must not sweep them away as
        'written by the run'."""
        return {p for p in d.rglob("*") if p.is_file() and GOLDEN_DIR not in p.relative_to(d).parts[:1]} \
            if d.is_dir() else set()

    def _drop_new(self, d: Path, keep: set):
        """A file a run wrote that was not there at the start (a first start's measurement) goes too."""
        for p in self._files(d) - keep:
            try:
                p.unlink()
            except OSError:
                pass

    def restore(self, other: Path | None = None):
        """Put the snapshot back (this build's data folder and the config's files) - and, with `other`, the same
        copies into that build's data folder."""
        for p, s in self.saved.items():
            self._put(s, p)
        mine_kept = self.kept.get(self.root, {})
        for p, s in mine_kept.items():
            self._put(s, p)
        self._drop_new(self.root / "data", set(self.saved) | set(mine_kept))
        if other is None:
            return
        start, backup = self.others.setdefault(other, (self._files(other / "data"), {}))
        mine = set()
        for p, s in self.saved.items():
            if self._under(p, self.root / "data"):
                q = other / p.relative_to(self.root)
                if q not in backup:
                    backup[q] = q.read_bytes() if q.exists() else None
                self._put(s, q)
                mine.add(q)
        for q, s in self.kept.get(other, {}).items():     # (what the other build's own priming start left)
            if q not in backup:
                backup[q] = q.read_bytes() if q.exists() else None
            self._put(s, q)
            mine.add(q)
        self._drop_new(other / "data", start | mine)

    def prime_keep(self, root: Path):
        """After a priming start of the build at `root`: the files its data folder holds now are that build's start state
        for every round (restore puts them back), as a user's second start finds them."""
        got = self.kept.setdefault(root, {})
        for i, p in enumerate(sorted(self._files(root / "data"))):
            if p.stat().st_size > LEARNED_MAX:
                continue
            dst = self.snap / f"kept-{len(self.kept)}-{i}-{p.name}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            got[p] = dst

    def adopt(self, cfg: dict):
        """Files the first round learned that the snapshot did not have (a first start's measurements) join it: no
        later round learns them again.  Files it rewrote keep their snapshot (each start begins the same)."""
        for p in learned_files(self.root, cfg):
            if p not in self.saved:
                dst = self.snap / f"{len(self.saved)}-{p.name}"
                shutil.copy2(p, dst)
                self.saved[p] = dst
        return self

    def finish(self):
        """The learned files as they were before the bench, in both builds."""
        self.restore()
        for other, (start, backup) in self.others.items():
            for q, data in backup.items():
                if data is None:
                    q.unlink(missing_ok=True)
                else:
                    q.write_bytes(data)
            self._drop_new(other / "data", start)
        shutil.rmtree(self.snap, ignore_errors=True)

    @staticmethod
    def _under(p: Path, d: Path) -> bool:
        try:
            p.relative_to(d)
            return True
        except ValueError:
            return False


# ------------------------------------------------------------------------------------------------ the other build
CMAKE_SET_TARGET_PROPS = re.compile(r"set_target_properties\s*\(\s*([A-Za-z_][\w.-]*)\s+PROPERTIES(.*?)\)", re.S)
CMAKE_OUTPUT_NAME = re.compile(r"\bOUTPUT_NAME\s+([A-Za-z_][\w.-]*)\b")


def cmake_target_for_program(cmakelists: Path, program: str) -> str | None:
    """The CMake target a checkout's own project builds `program` (saguaro-qfn) under: the target whose
    OUTPUT_NAME is the program's name - engines/qfn and its metal/ project both declare it (`add_executable(strata
    ...)` + `set_target_properties(strata PROPERTIES OUTPUT_NAME saguaro-qfn)`), in every 1.2.x-1.4 - or the target
    when the project names the executable after the program outright (add_executable(saguaro-qfn ...)).  None when
    the file names no such target (an unreadable file too: the caller keeps its own default).  The block parse is
    deliberately shallow - a property value with a ")" in it would end the block early and cost a false negative,
    never a wrong answer."""
    try:
        text = cmakelists.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for m in CMAKE_SET_TARGET_PROPS.finditer(text):
        on = CMAKE_OUTPUT_NAME.search(m.group(2))
        if on and on.group(1) == program:
            return m.group(1)
    if re.search(r"add_executable\s*\(\s*" + re.escape(program) + r"(?![\w.-])", text):
        return program
    return None


def other_build_paths(here: Path, exe: Path, build_dir: Path | None = None) -> tuple:
    """(the CMake build folder relative to a checkout, the engine binary's path relative to it) for --compare's other
    checkout.  The build folder is the exe's own folder - every family's engine is built straight into it - except
    QFN on the top project's layout, whose build_dir is given as the folder above (None - the Mac's Metal project or
    a standalone engines/qfn build - means the exe's own folder, as for the other families): the top project builds engines/qfn as its qfn_engine external
    project into <build>/qfn, so CMakeCache.txt (the settings to copy) and the saguaro-qfn target live one level
    above the exe, and configuring the top project into <build>/qfn itself would leave the other checkout with no
    qfn target at all (found on mortar 11-30: --bench --compare <ref> could not build the other commit's QFN
    engine)."""
    src = build_dir if build_dir is not None else exe.parent
    rel_build = src.relative_to(here) if LearnedState._under(src, here) else Path("build")
    rel_exe = exe.relative_to(here) if LearnedState._under(exe, here) else rel_build / exe.name
    return rel_build, rel_exe


def other_root(spec: str, here: Path, exe: Path, say, target: str | None = None,
               build_dir: Path | None = None) -> Path:
    """--compare's other build: a Saguaro folder (its engines built), or a git ref of this repository - checked out in
    .bench-builds/<commit> and its engine built there with this build's CMake settings (kept for the next time).  target:
    the CMake target (ours keep the maya / maya-ds4 / ... names; the program is saguaro-*), the program's name when None.
    build_dir: this build's CMake build folder when it is not the exe's own folder (QFN built by the TOP project:
    <build>/qfn holds the engine, <build> the cache and the saguaro-qfn target - see other_build_paths); None covers
    every other family and a standalone engines/qfn build (the P40's build-p40) - and what gets configured is whatever
    project that build's own CMakeCache was written from: the checkout's top, or the same subproject of the other
    checkout.  A standalone engines/qfn folder is that case: the top project never made it and has no target for it;
    its cache names engines/qfn, whose `strata` target (OUTPUT_NAME saguaro-qfn, as in the P40's tools/qfn/build.sh)
    builds the exe - the top project's saguaro-qfn custom target does not exist in that project (12-01: the P40's
    --compare "cannot build at all", ninja: unknown target 'saguaro-qfn').  The same rule carries the Mac: its
    QFN engine is built by engines/qfn's CMake - SAGUARO_BACKEND=metal on this tree (MU-8) - and the baseline's
    source folder is read from THIS build's cache (its home is engines/qfn on this tree's Mac builds), never
    the baseline's own: a pre-MU-8 baseline builds its Mac engine through engines/qfn/metal's own project, and
    its engines/qfn has no strata target on a Mac (the GPU gate; -DSAGUARO_BACKEND=metal is no option there),
    so a checkout with no engines/qfn/cmake/backend_metal.cmake hook but a metal/CMakeLists.txt is configured
    from engines/qfn/metal instead - the pre-MU-8 shape the cache home used to name.  The engine target is read
    from the checked-out tree's own CMakeLists (cmake_target_for_program - `strata` in every 1.2.x-1.4); the
    TOP project has no saguaro-qfn target on Metal in any version, so asking it is the Mac's 1.3.13 baseline's
    "ninja: unknown target 'saguaro-qfn'" (PLAN-g3-baseline-tag-build)."""
    p = Path(spec).expanduser()
    if p.is_dir() and (p / "saguaro.py").exists():
        return p.resolve()
    sha = _out(["git", "-C", str(here), "rev-parse", "--verify", "--quiet", spec + "^{commit}"]).strip()
    if not sha:
        raise RuntimeError(f"--compare {spec}: neither a Saguaro folder nor a git ref of {here}")
    wt = here / ".bench-builds" / sha[:12]
    if not (wt / "saguaro.py").exists():
        say(f"  checking out {spec} ({sha[:8]}) in {wt}")
        r = subprocess.run(["git", "-C", str(here), "worktree", "add", "--detach", str(wt), sha],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"git worktree add failed: {r.stderr.strip()[-300:]}")
    rel_build, rel_exe = other_build_paths(here, exe, build_dir)
    bdir = wt / rel_build
    if not (wt / rel_exe).exists():
        cache = (build_dir if build_dir is not None else exe.parent) / "CMakeCache.txt"
        cache_text = cache.read_text(errors="replace") if cache.exists() else ""
        src, tgt = wt, target or exe.stem
        home = cmake_home(cache_text)
        try:      # (which CMake project this build folder was configured from: the checkout's top, or a subproject
            rel = Path(home).resolve().relative_to(Path(here).resolve()) if home else Path(".")     #  of its own)
        except ValueError:
            rel = Path(".")                 # (a cache of some other checkout: the top project is all we can know)
        if rel.parts[:2] == ("engines", "qfn") and Path(tgt).stem == "saguaro-qfn":
            if (rel == Path("engines", "qfn")
                    and re.search(r"^SAGUARO_BACKEND:\w+=metal$", cache_text, re.M)
                    and not (wt / rel / "cmake" / "backend_metal.cmake").exists()
                    and (wt / rel / "metal" / "CMakeLists.txt").exists()):
                # (the MU-8 review's F1: a Metal build against a pre-MU-8 baseline.  THIS cache's home is
                #  engines/qfn (MU-8 moved it there), but the baseline's Mac engine is engines/qfn/metal's own
                #  project: its engines/qfn's `strata` sits behind the CUDA / HIP gate a Mac configure leaves off,
                #  and -DSAGUARO_BACKEND=metal means nothing there (the hook is new in MU-8) - configuring it
                #  would die "ninja: unknown target 'strata'".  The checkout's shape says pre-MU-8: no
                #  engines/qfn/cmake/backend_metal.cmake hook, but metal/CMakeLists.txt.  Only a Metal build falls
                #  back - a Linux compare's cache carries no SAGUARO_BACKEND=metal, and its pre-MU-8 baseline's
                #  engines/qfn builds under the copied SAGUARO_ENABLE_* switches as ever)
                rel = Path("engines", "qfn", "metal")
            # (the baseline version's own build entry names its own target: read it from the checked-out tree's
            #  CMakeLists - engines/qfn and its metal/ project both build the engine as `strata` in every 1.2.x-1.4,
            #  but a version that names the target differently would fail "unknown target" the same way.  The Mac's
            #  1.3.13 baseline is the case that taught this: its own Metal CMake (engines/qfn/metal) builds the
            #  engine as `strata`, while the TOP project it used to be asked for has no saguaro-qfn target at all
            #  on Metal - "ninja: unknown target 'saguaro-qfn'")
            tgt = cmake_target_for_program(wt / rel / "CMakeLists.txt", Path(tgt).stem) or "strata"
        opts = cmake_options(cache_text,
                             old_engine_names=not (wt / "engines" / "qfn" / "cmake"
                                                   / "saguaro_old_names.cmake").exists())
        t = time.time()
        say(f"  building {exe.name} of {sha[:8]} (once; kept in {bdir}) ...")
        bcache = bdir / "CMakeCache.txt"      # (a reused .bench-builds folder: -G must agree with the generator it
        m = re.search(r"^CMAKE_GENERATOR:INTERNAL=(.+)$", bcache.read_text(errors="replace"), re.M) \
            if bcache.exists() else None      #  was configured with the first time - a fresh one takes Ninja)
        gen = ["-G", m.group(1)] if m else (["-G", "Ninja"] if shutil.which("ninja") else [])
        for cmd in (["cmake", *gen, "-S", str(wt if rel == Path(".") else wt / rel), "-B", str(bdir), *opts],
                    ["cmake", "--build", str(bdir), "--target", tgt, "-j", str(os.cpu_count() or 8)]):
            with open(wt / "bench-build.log", "a") as log:
                if subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode:
                    raise RuntimeError(f"building {spec} failed: {wt / 'bench-build.log'}")
        say(f"  built in {time.time() - t:.0f} s")
    return wt


CMAKE_ENTRY = re.compile(r"^([A-Za-z0-9_.+-]+):([A-Z]+)=(.*)$")     # one KEY:TYPE=VALUE line of a CMakeCache.txt

# what NOT to carry into another checkout's configure: CMake's own bookkeeping (its INTERNAL / STATIC entries carry
# the folder it wrote them for), the tool programs it probes again itself (CMAKE_MAKE_PROGRAM among them - a make
# program forced on a Ninja folder fails it), and the values it computes from this machine's compiler (forcing a
# compiler's ID or version in rewrites the build's identity).  Everything else - options, flags, and the
# UNINITIALIZED entries a -D left behind (CMAKE_PREFIX_PATH, CMAKE_MODULE_PATH ...) - is this build's own setting:
# the 12-01 mortar A/B configured the other commit without its ROCm search path because the old keep-list had no
# room for it, and built a HIP engine without MAYA_PREFILL_MMQ's companions likewise.
CMAKE_SKIP = re.compile(r"^(?:CMAKE_(?:CACHEFILE_DIR|CACHE_\w+_VERSION|COMMAND|CPACK_COMMAND|CTEST_COMMAND|UNAME|"
                        r"GENERATOR(?:_.*)?|HOME_DIRECTORY|ROOT|INSTALL_SO_NO_EXE|NUMBER_OF_MAKEFILES|"
                        r"PLATFORM_INFO_INITIALIZED|EXECUTABLE_FORMAT|SYSTEM(?:_.*)?|HOST(?:_.*)?|"
                        r"DETECT_TEST_COMPILER|CUDA_TOOLKIT_.*)|"
                        r"CMAKE_(?:AR|RANLIB|STRIP|NM|OBJCOPY|OBJDUMP|READELF|ADDR2LINE|LINKER|DLLTOOL|TAPI|"
                        r"MAKE_PROGRAM|RC|MT|DUMPBIN|CXXFILT|ELFINK)$|"
                        r".*(?:_COMPILER_ID|_COMPILER_VERSION|_COMPILER_TARGET|_COMPILER_EXTERNAL_TOOLCHAIN|"
                        r"_SIMULATE_ID|_SIMULATE_VERSION|_IGNORE_PATHS)$|"
                        r"CMAKE_\w*_(?:AR|RANLIB)$)")      # (the compiler's binutils - and an option like
                                                           #  DS4_CUDA_PEER_AR is no CMAKE_ tool, it stays)


def cmake_options(cache_text: str, old_engine_names: bool = False) -> list:
    """This build's CMake settings as -D options for another checkout: every cache entry CMake did not write or
    probe itself (the 12-01 mortar A/B lost CMAKE_PREFIX_PATH / MAYA_PREFILL_MMQ's build that way).  The old
    STRATA_ spelling goes beside every MAYA_ (the top project's rename, and a pre-v1.1.75 checkout knows only
    that one); with `old_engine_names`, beside every SAGUARO_ engine option too - a checkout from before
    engines/qfn's S11 rename (cmake/saguaro_old_names.cmake, 1.2.5) knows those only as STRATA_, while one after
    it FATALs on a STRATA_ name, so other_root decides the flag from the checkout it has."""
    out = []
    for line in cache_text.splitlines():
        m = CMAKE_ENTRY.match(line.strip())
        if not m or m.group(2) in ("INTERNAL", "STATIC"):
            continue
        k, _, v = m.groups()
        # empty, a probe that failed (X-NOTFOUND, or a bare NOTFOUND) and an inline ADVANCED: marker are no value
        # to carry; neither spelling is in these boxes' caches, so this is future-proofing of the keep-everything parse
        if not v or v == "NOTFOUND" or v.startswith("ADVANCED:") or v.endswith("-NOTFOUND") or CMAKE_SKIP.match(k):
            continue
        out.append(f"-D{k}={v}")
        if k.startswith("MAYA_"):
            out.append(f"-DSTRATA_{k[5:]}={v}")
        elif old_engine_names and k.startswith("SAGUARO_") and not k.startswith("SAGUARO_QFN"):
            out.append(f"-DSTRATA_{k[8:]}={v}")      # (the S11 table: every STRATA_X became SAGUARO_X except the
    return out                                       #  six kept ones, which never appear as SAGUARO_, and the
                                                     #  top's SAGUARO_QFN switch, which was never renamed)


def cmake_home(cache_text: str) -> str:
    """The source folder a CMakeCache.txt was configured from (its CMAKE_HOME_DIRECTORY line; "" without one)."""
    m = re.search(r"^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$", cache_text, re.M)
    return m.group(1).strip() if m else ""


def map_cfg(cfg: dict, here: Path, there: Path) -> dict:
    """The same config for the other build: its engine binary (same place in its folder) and folder."""
    c = json.loads(json.dumps(cfg))
    exe = Path(c["exe"])
    c["exe"] = str(there / exe.relative_to(here)) if LearnedState._under(exe, here) else str(there / "build" / exe.name)
    if not c.get("cwd") or Path(c["cwd"]).resolve() == here.resolve():
        c["cwd"] = str(there)
    return c


SESSION_DIR_FLAG = "--session-dir"    # QFN's kept-conversation folder, a config argument (its INFO's session-dir)
KEEP_BY_DEFAULT = ("glm", "deepseek")  # the families that keep conversations without the config naming a folder:
#  GLM's slots (default <pack>/slots) and DeepSeek's (kept by default since 1.2.5) - both in the SHARED model folder,
#  so an A/B must redirect them even when the config says nothing about them


def throwaway_conversations(cfg: dict, folder: Path, family: str = "") -> dict:
    """A copy of the config whose engine starts with its kept conversations in `folder`: every *_SLOT_DIR the
    config's env names (GLM's, DeepSeek's, MiniMax's, Hy4's, Inkling's) and QFN's --session-dir are pointed there,
    and the families that keep conversations without a word in the config (KEEP_BY_DEFAULT) get their folder set to
    it too.  --compare gives every session its own fresh folder: the fixed bench prompts must never be read back as
    the conversation the previous round kept (12-01 release sweep: every round after the first "read" a handful of
    new tokens and printed ~7 tok/s), one side's slots must not answer the other's (both builds run on the same
    pack), and the user's own conversations are neither written to nor wiped by a bench."""
    c = json.loads(json.dumps(cfg))
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(c.get("env") or {})
    for k in list(env):
        if str(k).endswith("_SLOT_DIR"):
            env[k] = str(folder)
    if family in KEEP_BY_DEFAULT:      # (their default folder is the shared pack's: redirect it when it is unnamed)
        env.setdefault("SAGUARO_GLM_SLOT_DIR" if family == "glm" else "SAGUARO_DS4_SLOT_DIR", str(folder))
    c["env"] = env
    for key in ("args", "user_args"):  # (user_args win over args at the real start, so both get the redirect)
        a = c.get(key)
        if isinstance(a, list) and SESSION_DIR_FLAG in [str(x) for x in a]:
            a = [str(x) for x in a]
            # every occurrence, not just the first: the engine re-reads the flag per occurrence and keeps the
            # LAST one (engines/qfn/src/program/generate.cpp, o.session_dir), so a second one would win
            for i, x in enumerate(a):
                if x == SESSION_DIR_FLAG:
                    a[i + 1:i + 2] = [str(folder)]
            c[key] = a
    return c


# the one throwaway folder a plain --bench run's session keeps its conversations in (under .bench-builds, git-
# ignored, removed with the run)
BENCH_CONV_DIR = Path(".bench-builds") / "conversations" / "bench"


def bench_session_conversations(cfg: dict, family: str, root: Path) -> dict:
    """The config one plain --bench session starts with: throwaway_conversations pointed at a fresh folder under
    root/.bench-builds - leftovers of a crashed run removed first, so the session reads no conversation at all.
    A plain --bench ran on the config's own kept-conversation folder, and the engine keeps conversations by
    default (SAGUARO_DS4_SLOT_KEEP, the pack's slots): a run saved the bench's own fixed prompts there, and the
    next run on the same pack took them back - the prompts "read" the conversation's pre-last-token checkpoint
    and one new token, ~7-9 tok/s prompt lines and "prompt reuse seen" (issue #9: the 2x P40 split's --bench
    read its 2K / 8K prompts back from the folder the one-card run kept, 9 / 8 tok/s where the read itself ran
    67).  --compare got throwaway folders on 12-01 (defect 1); the plain run gets them too, and the user's own
    conversations are neither read by a bench nor written to it.  The caller removes the folder with the run."""
    conv = root / BENCH_CONV_DIR
    shutil.rmtree(conv, ignore_errors=True)   # (a crashed run's leftovers: never read back)
    return throwaway_conversations(cfg, conv, family)


def start_command(root: Path, cfg: dict, cfg_file: Path):
    """[cmd, env] the build in `root` starts this config's engine with - its own serve/server.py (engine_args,
    engine_environment), run as a separate Python so its modules never mix with this build's.  A batch-engine
    config (the QFN engine, engine_kind "batch") also gets the config's "settings" block as --settings-file -
    the config's absolute path, never the values, through that build's own qfn_settings_args when it has one
    (GitHub #33: without it a key in the block is OFF in the A/B too; an older build without the helper starts
    as it always did).  `cfg_file` is resolved here, before the other build's Python sees it."""
    cfg_file = Path(cfg_file).resolve()
    code = ("import json,sys; sys.path[:0]=[sys.argv[1], sys.argv[1]+'/tools']; import serve.server as SV; "
            "c=json.load(open(sys.argv[2])); argv=[c['exe'],'--serve']+SV.engine_args(c); "
            "argv += SV.qfn_settings_args(c, sys.argv[2]) if hasattr(SV, 'qfn_settings_args') "
            "and SV.engine_kind(c) == 'batch' else []; "
            "print(json.dumps([argv,"
            "(SV.engine_environment(c, __import__('pathlib').Path(sys.argv[2]).resolve().with_name('vision-memory.json')) "
            "if hasattr(SV, 'engine_environment') else SV.child_env(c))]))")   # (an older build: child_env alone)
    r = subprocess.run([sys.executable, "-c", code, str(root), str(cfg_file)], capture_output=True, text=True,
                       cwd=str(root))
    if r.returncode:
        raise RuntimeError(f"{root}: its start command could not be read: {r.stderr.strip()[-300:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def serve_env(root: Path, cfg_file: Path) -> dict:
    """The engine-visible environment the build in `root` would start this config's engine with - its own
    serve/server.py's engine_environment (an older build without it: child_env), run as a separate Python so its
    modules never mix with this build's (start_command's subprocess pattern, the environment only - the command
    is not read: an A/B's two arms start from THIS build's one command builder, the 11-30 bar).  The serve code
    sets environment defaults for BOTH arms of an A/B, so a default the other tree sets differently cannot show
    in the comparison (PLAN-gate-small-141 item 7); this reads the other tree's own copy so the difference can
    be printed beside this build's."""
    cfg_file = Path(cfg_file).resolve()
    code = ("import json,sys; sys.path[:0]=[sys.argv[1], sys.argv[1]+'/tools']; import serve.server as SV; "
            "c=json.load(open(sys.argv[2])); "
            "print(json.dumps(SV.engine_environment(c, __import__('pathlib').Path(sys.argv[2]).resolve().with_name('vision-memory.json')) "
            "if hasattr(SV, 'engine_environment') else SV.child_env(c)))")   # (start_command's environment expression, the argv left out; an older build: child_env alone)
    r = subprocess.run([sys.executable, "-c", code, str(root), str(cfg_file)], capture_output=True, text=True,
                       cwd=str(root))
    if r.returncode:
        raise RuntimeError(f"{root}: its engine-visible environment could not be read: {r.stderr.strip()[-300:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------------------------------------------ the result
def summarize(runs, prompts) -> dict:
    """Rounds of one build -> its decode / prompt samples and medians."""
    answers = [a for r in runs for a in r["answers"]]
    reads = {n: [x for r in runs for x in r["reads"].get(n, []) if x > 0] for n in prompts}
    return {"decode": stats(decode_samples(answers)), "prompt": {n: stats(v) for n, v in reads.items() if v},
            "answers": answers, "short": sum(a["produced"] < MIN_ANSWER for a in answers)}


def parallel_summary(runs) -> dict:
    """A side's several-at-once rounds aggregated for the A/B (PLAN-g3-compare-parallel, issue #30): for every N
    its rounds measured, the per-answer tok/s - the median of every answer's own figure across the rounds, the
    per-row decode figure issue #30 reports - and the engine total (the median of the rounds' totals).  ->
    {N: {"per_answer": x, "total": y}}; {} when no round measured any (the section is then absent, as the old
    compare's bytes)."""
    eachs, totals = {}, {}
    for r in runs:
        for n, total, each in (r.get("parallel") or {}).get("runs") or []:
            floats = [x for x in each if isinstance(x, (int, float)) and not isinstance(x, bool)]
            if floats:
                eachs.setdefault(n, []).extend(floats)
            if total and total > 0:
                totals.setdefault(n, []).append(float(total))
    return {n: {"per_answer": median(eachs[n]) if n in eachs else 0.0,
                "total": median(totals[n]) if n in totals else 0.0}
            for n in sorted(set(eachs) | set(totals))}


def parallel_size(runs) -> int:
    """The several-at-once prompts' token size a side's rounds measured (0 when none did): every round's plan
    carries it, and they all cut from the same docs."""
    for r in runs:
        size = (r.get("parallel") or {}).get("size")
        if size:
            return int(size)
    return 0


def phase_line(runs) -> str:
    keys = [k for k in ("load", "warm-up", "decode", "prompts", "several", "stop")   # (several: only of a run
            if any(k in r["phases"] for r in runs)]                                  #  that measured it)
    tot = {k: sum(r["phases"].get(k, 0.0) for r in runs) for k in keys}
    return ", ".join(f"{k} {tot[k]:.0f} s" for k in keys) + f" (total {sum(tot.values()):.0f} s)"


def compare_line(a: dict, b: dict, a_name: str, b_name: str, verdict: str,
                par_a: dict | None = None, par_b: dict | None = None) -> str:
    """The one-line A/B summary: exactness, then this build's speed against the other's.  par_a / par_b
    (parallel_summary's - the other's and this build's): the several-at-once arms (PLAN-g3-compare-parallel,
    issue #30) - one "N at once" a N both builds measured, judged by its per-answer tok/s (the per-row decode
    figure the gate's PERF-1 rule reads) with the engine total of both alongside."""
    parts = [f"compare {b_name} vs {a_name}", f"exact: {verdict}",
             f"decode {b['decode'][0]:.1f} vs {a['decode'][0]:.1f} {pct(b['decode'][0], a['decode'][0])}"]
    for n in sorted(set(a["prompt"]) & set(b["prompt"])):
        parts.append(f"{n // 1024}K {b['prompt'][n][0]:.0f} vs {a['prompt'][n][0]:.0f} "
                     f"{pct(b['prompt'][n][0], a['prompt'][n][0])}")
    for n in sorted(set(par_a or {}) & set(par_b or {})):
        pa, pb = (par_a or {})[n], (par_b or {})[n]
        parts.append(f"{n} at once {pb['per_answer']:.1f} vs {pa['per_answer']:.1f} "
                     f"{pct(pb['per_answer'], pa['per_answer'])} "
                     f"(total {pb['total']:.1f} vs {pa['total']:.1f} {pct(pb['total'], pa['total'])})")
    return " | ".join(parts)


def parallel_compare_section(par_a: dict | None, par_b: dict | None, size: int = 0) -> list:
    """saguaro-bench.txt's A/B "several at once" part (PLAN-g3-compare-parallel): one line a N both builds
    measured - this build's per-answer tok/s against the other's (the arm the gate judges, issue #30's per-row
    decode) and the engine total of both.  [] when neither side measured any: the section is absent, as the old
    compare's bytes (and --bench-parallel off, or a config under 2 places, run no such round)."""
    if not par_a and not par_b:
        return []
    ns = sorted(set(par_a or {}) & set(par_b or {}))
    if not ns:
        return []
    out = [f"several at once ({size // 1024}K-token prompts sent together, {DECODE_TOKENS} tokens each, greedy, "
           "thinking off; each answer's own time includes its prompt read and queueing; this build vs the other):"]
    for n in ns:
        a, b = (par_a or {})[n], (par_b or {})[n]
        out.append(f"  {n} at once: {b['per_answer']:.1f} vs {a['per_answer']:.1f} tok/s per answer "
                   f"({pct(b['per_answer'], a['per_answer'])}), engine total {b['total']:.1f} vs {a['total']:.1f} "
                   f"tok/s ({pct(b['total'], a['total'])})")
    return out
