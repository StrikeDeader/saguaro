#!/usr/bin/env python3
"""tools/card_tests/port_batch.py - ONE card runner per host class so the manager can grade every pending
port branch quickly (PLAN-port-card-batch.md; the matrix it feeds is plans/q1/PORT-RESULTS.md).

    ./tools/card_tests/port_batch.py --host t4 --config <model config JSON> [options]
    ./tools/card_tests/port_batch.py --host t4 --config <cfg> --dry-run     # the plan, nothing run

What it does, in order:

  1. COLLECT every `saguaro/q1-port-*` branch (this repo, `--repo`, default the worktree root) except the
     card-batch's own.  Per branch, from git alone (the branch may be checked out in another worktree -
     its objects are what is read): the tip, the verdict (REVIEW-RESULT.md's VERDICT line, else a
     FIX-REPORT.md's presence, else UNREVIEWED), the tracked scratch/*/run.sh if the branch tracks one,
     the switches the branch's CODE adds (getenv / option() lines in the diff against the merge base with
     saguaro/dev - the REPORT/REVIEW/scratch texts are NEVER scanned, so a report quoting an env name is
     not a switch), and the engine families its code touches.  A branch whose diff touches no code file
     (the audit / already-have ports: REPORT and REVIEW only) is a NO-CODE port: nothing to measure, its
     row says so.
  2. GRADE-ABILITY per host class.  A port is graded on a class when its run.sh's host-classes section
     says APPLIES for it (the tracked run.sh scripts carry the 12-07 per-class rule), else the curated
     HOST_CLASSES_CURATED below (from each branch's REPORT/REVIEW), else the default: every CUDA/HIP
     class (t4, amd, p40) - mac only when the port touches src/metal.  "build only" classes (a class
     that compiles the port but serves none of its engine, e.g. GLM on amd/p40) get no measurement -
     the row notes it.  A port whose code touches no path of the config's engine family is skipped for
     that config (the batch grades ONE engine per run: the config's).
  3. MERGE PLAN: the port branches are merged onto the base one by one with `git merge-tree --write-tree`
     (plumbing: objects only, no ref, no worktree, nothing checked out), chained through a dangling
     commit-tree so each merge sees the ports before it.  A conflicted port is BLOCKED (listed, skipped,
     its row says MERGE-BLOCKED); the rest merge on top of it.  `--dry-run` prints this and stops.
  4. BUILD: the merged tree is exported (`git archive`) into a NEW dir under --out and built there with
     the tree's own tools/build.py (--host picks backend/arch: t4 = cuda 75, amd = hip gfx1201,
     p40 = cuda 61, mac = metal).  The base arm runs the GIVEN --base-build (a build dir or a binary;
     production installs are only ever read through, never written).
  5. MEASURE, per port with a switch: the switch's on/off arms INTERLEAVED `--reps` times (off, on, off,
     on at the default 2) on the ONE merged engine - the switch is an env, so one build serves both
     arms, as the port run.sh scripts do.  Per arm: decode tok/s solo, two chats, an 8K read, all greedy
     through the test server (cardrun.py's test copy: own port, own log, own session dir, the config
     itself read-only, its own port and the production ports refused).  Exactness: greedy identity - the
     probes' answer shas must match across the arms; a port whose REPORT says the move is
     numerics-changing (NUMERICS_CHANGING below) is graded by KL instead (the KL command is printed, the
     manager runs it - it needs a card and the lead).  Ports WITHOUT a switch get ONE before/after A/B:
     the base build against the merged build, run once - every switch-less port's row cites that shared
     pair (with one merged engine a switch-less port cannot be isolated from its neighbours; the plan
      says "one before/after A/B", and that is the one).  The chat answer's `timings` - serve/server.py's
      request_timings(), built from the engine's parsed DONE and carried on the answer in llama.cpp's
      names (predicted_per_second / prompt_per_second) - gives the exact decode and 8K-read rates; the
      engine log's DONE line is the fallback and wall time last, and the row's note says which.
  6. ROWS: one PORT-RESULTS row per port, POS/NEU/NEG with the numbers (decode tok/s off->on and the
     delta %, the chats, the 8K read tok/s, the exactness verdict); --results FILE updates the matrix
     (a row keyed "| <task> | <host> |" is replaced, a missing one appended; without --results the rows
     print to stdout only - the matrix lives outside this repo, the manager merges them in).

Guards: own port (the config's own port and the production ports are refused; an occupied port stops a
real run), own dirs (everything written lives under --out, default scratch/port-batch-<host>), the config
is only read, and no GPU work happens on a worktree box: the build and the engine runs are the
manager's card box's.  The plan's testable half - collect / plan / table - is CPU and is tested in
tools/card_tests/test_port_batch.py.  The merge step writes dangling git objects only (git's own object
store; nothing is committed to a ref, nothing is checked out).

Rows (the format this tool prints and updates; the manager's matrix may wrap them in a wider table):

    | port | host | engine | switch | verdict | decode tok/s off->on (delta) | chats | 8K read tok/s off->on | exactness | run.sh | note |
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

HOSTS = ("t4", "amd", "p40", "mac")
HOST_BUILD = {"t4": ("cuda", "75"), "amd": ("hip", "gfx1201"), "p40": ("cuda", "61"), "mac": ("metal", "")}
PROD_PORTS = (5812,)                      # the production instance's port (the gate-expf run.sh's PROD_PORT)
DEFAULT_PORT = 5981

# The diff paths that are never scanned for switches: a REPORT quoting SAGUARO_X is not the port adding
# SAGUARO_X (basalt-sizing's report names five envs the port never touched - its diff is the report itself).
REPORT_PATH = re.compile(r"^(scratch/|REPORT-|REVIEW-|FIX-REPORT|PLAN-|NOTICE\.md|CHANGELOG\.md|VERSION$)")

# Ports whose REPORT/REVIEW says the move CHANGES numerics (the tokens may legitimately differ):
# exactness is the KL gate, not greedy identity.  Everything else defaults to identity (its report's own
# gate says the answers must not move - e.g. ds4-layer-yield's --yield-check, maya-1166's identical arms).
NUMERICS_CHANGING = {
    "basalt-gate-expf",      # __expf -> expf: the gate's last bits move (upstream PR #1580 measured it)
    "gu-nt512",              # new NT=256 kernel bodies for the gated experts
    "hip-int8-prefill",      # int8 WMMA prefill: a different arithmetic path
    "idx-fp16-rope-lazy",    # fp16 keys: the scorer's inputs move
    "poly-draft-head",       # the 2-bit head copy replaces the head product
    "poly-hip-gdn-mma",      # the new MMA path
    "poly-hip-gdn-scan",     # the new scan path
}

# Host classes a port is GRADED on, for the branches with no tracked run.sh, from each branch's
# REPORT/REVIEW under the 12-07 rule.  An empty set = nothing to grade (no code, or no class serves the
# port's engine).  Branches WITH a tracked run.sh are parsed from it instead (parse_runsh_hosts); the
# curated entry is the fallback when its section says nothing clear ("?").
HOST_CLASSES_CURATED = {
    "basalt-draft-costing": {"t4", "amd", "p40"},   # QFN draft policy; no run.sh tracked
    "basalt-drafter-graphs": set(),                 # no code (audit)
    "basalt-glm-kv-int8": set(),                    # no code
    "basalt-memhold": {"t4", "amd", "p40"},         # maya+QFN lock_resident; A/B bit-identical by construction
    "basalt-robustness": {"t4", "amd", "p40"},      # QFN expert_source + tests
    "basalt-sizing": set(),                         # no code (ALREADY-HAVE verdict)
    "ds4-decode-graphs": {"t4", "amd", "p40"},      # T4 home; P40 needs CUDA 12.x; HIP model half off by design
    "glm-hc3-deadlock": {"t4"},                     # GLM served on T4; its run.sh's t4 line says no keyword
    "gu-nt512": {"t4", "amd", "p40"},               # per-card kernels: T4 KQL pair, P40 native pair, gfx12 pair
    "hip-int8-prefill": {"amd"},                    # gfx11/gfx12 WMMA only
    "hip-kv-graphs": {"amd"},                       # HIP window graphs; no CUDA card time owed
    "hy4-lend": {"t4", "amd"},                      # non-TP Hy4 shapes (4x T4 layer split, single 9070 XT); p40 N/A
    "idx-fp16-rope-lazy": {"t4", "amd", "p40"},     # fp16 paths HIP; T4/P40 keep FP32 keys (smoke)
    "ling-topk": {"t4", "amd", "p40"},              # Ling runs sm_61+; mac refused (no Metal path)
    "maya-1166": {"t4"},                            # T4 home; amd build-only/inert on one card; p40 INERT by default
    "maya-960": {"t4"},                             # GLM served on T4; amd/p40 build-only
    "mmap-page-bound": {"t4", "amd", "p40"},        # QFN expert_source
    "ple-reader-lock": {"t4", "amd", "p40"},        # QFN ngram reader (run.sh tracked, but no host section)
    "poly-draft-head": {"t4", "amd", "p40"},        # QFN MTP head2
    "poly-looped-sidecar": {"t4", "amd", "p40"},    # its REPORT: all three apply, mac N/A
    "poly-qwen4-fusion": {"t4", "amd", "p40"},      # its REPORT: all three apply, mac N/A
    "poly-stage-next": set(),                       # no code
    "qwen4-toolcall-serve": set(),                  # no code
    "strata-c1-drafting": {"t4", "amd", "p40"},     # QFN SAGUARO_SUFFIX_* + bench/c1json
}

# Which engine family a code path belongs to (families_for).  A port touching no family path at all
# (shared paths only - src/platform, serve/, tools/ ... - or no code) grades against every family;
# family paths name the families a port grades against.
FAMILY_PREFIXES = {
    "qfn": ("engines/qfn/",),
    "deepseek": ("src/ds4/",),
    "hy4": ("src/hy4/",),
    "ling": ("src/ling/",),
    "minimax": ("src/mm3/",),
    "ik2": ("src/ik2/",),
    "glm": ("src/core/glm", "src/kernels/cuda/glm", "include/saguaro/core/glm", "include/saguaro/spec/",
            "src/spec/"),
    "metal": ("src/metal/",),
}

# env names that are settings, not on/off switches (a path, a size, a knob's tuning): never toggled
NOT_A_SWITCH = re.compile(r"_(DIR|PATH|LOG|GB|TRACE|STATS|CHECK|PROF|DIAG|FILE|OUT|EXE)$")

DECODE_PROMPT = "In one sentence, what does a KV cache do for a transformer's decode?"
CHAT_PROMPTS = {
    "chat1": "Name the three parts of a transformer layer, in order, one line each.",
    "chat2": "A user asks for a haiku about cold storage. Write it.",
}


def git(repo, *args, check=True):
    r = subprocess.run(["git", "-C", str(repo)] + list(args), capture_output=True, text=True)
    if check and r.returncode != 0:
        raise SystemExit(f"git {' '.join(args[:3])}... failed ({r.returncode}): {r.stderr.strip()[:400]}")
    return r.stdout


def list_ports(repo):
    """Every saguaro/q1-port-* branch except the card-batch's own, sorted (the merge order)."""
    out = git(repo, "branch", "--format=%(refname:short)").split()
    return sorted(b for b in out if b.startswith("saguaro/q1-port-") and "card-batch" not in b)


def task_of(branch):
    return branch[len("saguaro/q1-port-"):]


def resolve_base(repo, base):
    r = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", base],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"base {base!r} does not resolve in {repo} - pass --base <ref>")
    return r.stdout.strip()


def code_files(repo, mb, branch):
    """The branch's changed files minus the report/scratch texts (the diff that says what the port DOES)."""
    names = git(repo, "diff", "--name-only", mb, branch).splitlines()
    return [n for n in names if n and not REPORT_PATH.match(n)]


def runsh_path(repo, branch):
    """The branch's tracked scratch/*/run.sh, if it tracks one (the name is not always scratch/<task>/)."""
    for f in git(repo, "ls-tree", "-r", "--name-only", branch).splitlines():
        if f.startswith("scratch/") and f.endswith("/run.sh"):
            return f
    return None


def parse_verdict(repo, branch):
    """MERGE / MERGE-WITH-NITS / FIXED / UNREVIEWED / BLOCKED - the review's word, or what the branch's
    own file set says when there is no review file (a FIX-REPORT without its REVIEW-RESULT = the blocker
    was addressed)."""
    def show(name):
        r = subprocess.run(["git", "-C", str(repo), "show", f"{branch}:{name}"],
                           capture_output=True, text=True)
        return r.stdout if r.returncode == 0 else None
    review = show("REVIEW-RESULT.md")
    if review is not None:
        m = re.search(r"VERDICT[:\s*]*\**\s*(MERGE-WITH-NITS|MERGE|FIX-FIRST|BLOCKED)", review)
        v = m.group(1) if m else "UNREVIEWED"
        if v in ("FIX-FIRST", "BLOCKED"):
            return "FIXED" if show("FIX-REPORT.md") is not None else "BLOCKED"
        return v
    if show("FIX-REPORT.md") is not None:
        return "FIXED"
    if any(n.startswith("REPORT-") for n in git(repo, "ls-tree", "-r", "--name-only", branch).splitlines()):
        return "UNREVIEWED"
    return "NO-REPORT"


SWITCH_ENV = re.compile(r'\b(?:getenv|env|env_f|env_i|env_num|env_dbl|env_switch)\(\s*"([A-Z][A-Z0-9_]{2,})"')
SWITCH_ENV_PREFIXED = re.compile(r'\bsaguaro_env\(\s*"([A-Z][A-Z0-9_]{2,})"')   # prepends SAGUARO_
SWITCH_ENV_CTX = re.compile(r"\b(SAGUARO_[A-Z0-9_]{2,})\b")
SWITCH_CTX_WORD = re.compile(r"env|getenv|from_env|ENV", re.I)
SWITCH_CMAKE = re.compile(r"option\(\s*(SAGUARO_[A-Z0-9_]+)")

# The ports whose primary switch the detection cannot pick out (several envs ride the diff; the first
# alphabetically is not the port's).  The rest take the first detected env; --switch overrides any.
PRIMARY_SWITCH = {
    "ds4-decode-graphs": "SAGUARO_DS4_GRAPHS",   # _DEBUG/_FUSE/_MAX_WIN are hooks, CACHE_MARGIN a tuning
    "hy4-lend": "SAGUARO_HY4_LEND",              # the LEND_* family hangs off it
}


SWITCH_EXCLUDE = ["--", ".", ":(exclude)scratch", ":(exclude)REPORT-*", ":(exclude)REVIEW-*",
                  ":(exclude)FIX-REPORT*", ":(exclude)PLAN-*", ":(exclude)NOTICE.md",
                  ":(exclude)CHANGELOG.md", ":(exclude)VERSION"]


def detect_switches(repo, mb, branch):
    """The switches the branch's code (and docs) adds: env reads and cmake options.  The
    REPORT/REVIEW/scratch texts are excluded from the diff, so a report quoting an env is not a switch.
    A name that is a path/size/tuning setting (NOT_A_SWITCH) is never an on/off toggle."""
    diff = git(repo, "diff", mb, branch, *SWITCH_EXCLUDE)
    envs, opts = set(), set()
    for line in diff.splitlines():
        if not line.startswith("+") or line.startswith("+++"):
            continue
        body = line[1:]
        for m in SWITCH_ENV.finditer(body):
            envs.add(m.group(1))
        for m in SWITCH_ENV_PREFIXED.finditer(body):
            envs.add("SAGUARO_" + m.group(1))
        for m in SWITCH_CMAKE.finditer(body):
            opts.add(m.group(1))
        if SWITCH_CTX_WORD.search(body):
            for m in SWITCH_ENV_CTX.finditer(body):
                envs.add(m.group(1))
    envs = {e for e in envs if e.startswith("SAGUARO_") and not NOT_A_SWITCH.search(e)}
    return {"env": sorted(envs), "cmake": sorted(opts)}


def parse_runsh_hosts(text):
    """The host-classes section of a port's run.sh: {class: APPLIES|BUILD|NA|?} - the 12-07 rule the
    script's own header states.  '?' = the section names the class without a verdict keyword."""
    m = re.search(r"^#\s*(HOST CLASSES|host classes)\b", text, re.M | re.I)
    if not m:
        return {}
    seg = re.split(r"^#\s*(modes|Usage|usage|Examples|example)\b", text[m.start():], flags=re.M)[0]
    found = {}
    for ln in seg.splitlines():
        ln = ln.lstrip("# ").strip()
        for cls, pat in (("t4", r"^T4\b"), ("amd", r"^(RX 9070|gfx1201|MI50|AMD)"),
                         ("p40", r"^P40\b"), ("mac", r"^(Mac|Metal)\b")):
            if re.search(pat, ln, re.I):
                if re.search(r"NOT APPLICABLE|DOES NOT APPLY|N/A|not applicable", ln, re.I):
                    kw = "NA"
                elif re.search(r"build only|BUILD ONLY", ln):
                    kw = "BUILD"
                elif re.search(r"APPLIES|APPLICABLE", ln, re.I):
                    kw = "APPLIES"
                else:
                    kw = "?"
                found.setdefault(cls, []).append(kw)
    return {cls: ("APPLIES" if "APPLIES" in kws else "BUILD" if "BUILD" in kws
                  else "NA" if "NA" in kws else "?") for cls, kws in found.items()}


def host_classes_for(task, runsh_text, code):
    """(classes the port is GRADED on, where the answer came from).  The tracked run.sh's section first,
    then the curated table, then the default: every CUDA/HIP class, mac only for a Metal port."""
    if runsh_text:
        parsed = parse_runsh_hosts(runsh_text)
        graded = {c for c, k in parsed.items() if k == "APPLIES"}
        if graded:
            return graded, "run.sh"
    cur = HOST_CLASSES_CURATED.get(task)
    if cur is not None:
        return cur, "curated"
    classes = {"t4", "amd", "p40"}
    if any(f.startswith("src/metal/") for f in code):
        classes.add("mac")
    return classes, "default"


def families_for(code):
    """(engine families the port's code touches, grades_against_every_family).  The second is True when
    the port touches no family path at all (shared paths only - src/platform, tools/ ... - or no code)
    or when it touches serve/: the server half is host-wide Python and grades against every engine
    (maya-941-metal's pause wire is the shape).  A port touching family paths AND shared paths grades
    against its families only (the family signal is the stronger one - a GLM port's src/program hunk is
    GLM's own code path inside a shared file)."""
    fams = set()
    for f in code:
        for fam, prefixes in FAMILY_PREFIXES.items():
            if any(f.startswith(p) for p in prefixes):
                fams.add(fam)
    serves = any(f.startswith("serve/") for f in code)
    return fams, (not fams or serves)


def collect(repo, base):
    """Every port branch as one dict: the task, its tip, verdict, run.sh, switches, families, code count."""
    base_ref = resolve_base(repo, base)
    ports = []
    for branch in list_ports(repo):
        task = task_of(branch)
        mb = git(repo, "merge-base", base_ref, branch).strip()
        code = code_files(repo, mb, branch)
        runsh = runsh_path(repo, branch)
        runsh_text = git(repo, "show", f"{branch}:{runsh}") if runsh else None
        classes, src = host_classes_for(task, runsh_text, code)
        fams, grades_all = families_for(code)
        ports.append({
            "task": task, "branch": branch, "tip": git(repo, "rev-parse", "--short", branch).strip(),
            "verdict": parse_verdict(repo, branch), "code": code, "n_code": len(code),
            "runsh": runsh, "runsh_text": runsh_text, "classes": classes, "classes_src": src,
            "families": fams, "grades_all": grades_all,
            "switches": detect_switches(repo, mb, branch),
        })
    return ports


def merge_all(repo, base_ref, ports, strict=False):
    """Merge the ports onto the base one by one (git merge-tree plumbing: objects only, no ref moved,
    nothing checked out).  Returns {"acc": the accumulated dangling commit or None, "tree": its tree,
    "status": {task: MERGED | MERGED-META: <files> | BLOCKED: <files>}}.  A conflict confined to the
    report/review texts (REVIEW-RESULT.md, NOTICE.md - every port force-adds its own) does not block:
    the tree keeps those files' conflict markers, which no build reads, and the port stays MERGED-META.
    A conflict on a code file BLOCKS the port and the chain carries on without it (strict: stop)."""
    acc = base_ref
    status = {}
    merged_any = False
    for p in ports:
        r = subprocess.run(["git", "-C", str(repo), "merge-tree", "--write-tree", acc, p["branch"]],
                           capture_output=True, text=True)
        if r.returncode == 0:
            tree = r.stdout.strip().splitlines()[0].strip()
            msg = f"port-batch: merge {p['task']}"
            acc = git(repo, "commit-tree", tree, "-p", acc, "-p", p["branch"], "-m", msg).strip()
            status[p["task"]] = "MERGED"
            merged_any = True
        else:
            files = sorted(set(re.findall(r"[Mm]erge conflict in (.+)", r.stdout))
                           | set(re.findall(r"CONFLICT \(modify/delete\):\s*(\S+)", r.stdout)))
            if files and all(REPORT_PATH.match(f) for f in files):
                tree = r.stdout.strip().splitlines()[0].strip()
                acc = git(repo, "commit-tree", tree, "-p", acc, "-p", p["branch"],
                          "-m", f"port-batch: merge {p['task']} (meta conflicts)").strip()
                status[p["task"]] = "MERGED-META: " + ", ".join(files)
                merged_any = True
            else:
                status[p["task"]] = "BLOCKED: " + (", ".join(files) if files else r.stderr.strip()[:120])
                if strict:
                    break
    tree = git(repo, "rev-parse", f"{acc}^{{tree}}").strip()
    return {"acc": acc if merged_any else None, "base": base_ref, "tree": tree, "status": status}


def export_tree(repo, tree, dest):
    """The merged tree into a NEW dir (git archive | tar -x): a plain source tree the build runs in."""
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with subprocess.Popen(["git", "-C", str(repo), "archive", "--format=tar", tree],
                          stdout=subprocess.PIPE) as arc:
        tar = subprocess.run(["tar", "-x", "-C", str(dest)], stdin=arc.stdout)
        arc.stdout.close()
        if tar.returncode != 0:
            raise SystemExit(f"git archive {tree[:10]} | tar -x failed ({tar.returncode})")


def build_cmds(host, src_dir, build_dir, python=None):
    """The build lines for one host class: the exported tree's OWN tools/build.py (it builds the tree it
    sits in - ROOT is its own parent), the class's backend/arch."""
    backend, arch = HOST_BUILD[host]
    cmd = [python or sys.executable, str(Path(src_dir) / "tools" / "build.py"), str(build_dir),
           "--backend", backend]
    if arch:
        cmd += ["--arch", arch]
    return cmd


def find_binary(build_dir, name):
    """The engine binary named `name` under a build dir (the config's exe basename), else None."""
    p = Path(build_dir)
    if not p.is_dir() or not name:
        return None
    hits = sorted(p.rglob(name))
    return str(hits[0]) if hits else None


def port_switch(port, switch_over=None):
    """The port's primary runtime switch: the --switch override, else the curated PRIMARY_SWITCH, else
    the first detected env, else None (a cmake-only switch or no switch at all)."""
    if switch_over and port["task"] in switch_over:
        return switch_over[port["task"]]
    if port["task"] in PRIMARY_SWITCH:
        return PRIMARY_SWITCH[port["task"]]
    envs = port["switches"]["env"]
    return envs[0] if envs else None


def arms_for(port, reps, switch_over=None):
    """The measurement arms for one switch port: its on/off arms INTERLEAVED `reps` times
    (off, on, off, on ...).  None for a port the switch layer does not arm (no code, no runtime
    switch)."""
    if port["n_code"] == 0:
        return None
    sw = port_switch(port, switch_over)
    if sw is None:
        return None
    arms = []
    for i in range(max(1, reps)):
        arms.append({"port": port["task"], "arm": "off", "run": 2 * i + 1, "switch": None})
        arms.append({"port": port["task"], "arm": "on", "run": 2 * i + 2, "switch": sw})
    return arms


def exactness_mode(task, override=None):
    if override:
        return override
    return "kl" if task in NUMERICS_CHANGING else "identity"


def delta_pct(off, on):
    if not off:
        return None
    return (on - off) / off * 100.0


def grade(dpct, exact, mode, band):
    """POS / NEU / NEG (or KL-OWED / DIFFERS / -) from the decode tok/s delta and the exactness gate.
    `exact` None = not measured; False on an identity port is DIFFERS (red until explained); False on a
    KL port is KL-OWED (the manager runs the KL gate; the speed figures stand either way)."""
    if dpct is None:
        return "-"
    if exact is False:
        return "KL-OWED" if mode == "kl" else "DIFFERS"
    if dpct >= band:
        return "POS"
    if dpct <= -band:
        return "NEG"
    return "NEU"


ROW_HEAD = ("| port | host | engine | switch | verdict | decode tok/s off->on (delta) | chats |"
            " 8K read tok/s off->on | exactness | run.sh | note |")
ROW_SEP = "|" + "-" * (len(ROW_HEAD) - 2) + "|"


def render_row(task, host, engine, switch, verdict, decode, chats, read, exact, runsh, note):
    return ("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
            % (task, host, engine, switch or "-", verdict, decode, chats, read, exact, runsh or "-", note or "-"))


def update_results(path, rows):
    """The matrix update: a row keyed "| <task> | <host> |" in the file is replaced, a missing one
    appended; the file is created with the header when absent, and an existing file that carries no
    header row (an empty --results, or one written without one) gets the header seeded on top - a bare
    row with no ROW_HEAD above it is not a readable matrix.  The rows also print to stdout."""
    path = Path(path)
    if path.is_file():
        lines = path.read_text(encoding="utf-8").splitlines()
    else:
        lines = []
    if not any(ln.lstrip().startswith("| port | host |") for ln in lines):
        lines = [ROW_HEAD, ROW_SEP] + lines
    for row in rows:
        cells = [c.strip() for c in row.split("|")]
        task, host = cells[1], cells[2]
        hit = [i for i, ln in enumerate(lines)
               if ln.strip().startswith("|") and len(ln.split("|")) > 2
               and ln.split("|")[1].strip() == task and ln.split("|")[2].strip() == host]
        if hit:
            lines[hit[0]] = row
        else:
            lines.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def parse_done(log_text):
    """The engine's last DONE line in this run's log text: (made, prompt_tokens, prompt_ms, decode_ms,
    finish).  None when the log carries none (the figures then fall to the next source, probe_figures)."""
    last = None
    for ln in log_text.splitlines():
        m = re.match(r"DONE\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\S+)", ln.strip())
        if m:
            last = m
    if not last:
        return None
    return (int(last.group(1)), int(last.group(2)), float(last.group(3)), float(last.group(4)),
            last.group(5))


def probe_figures(name, reply, made, wall, done=None):
    """(decode_tps, src, read_tps) for one probe, best source first.  The reply's `timings` - what
    serve/server.py's request_timings() builds from the engine's parsed DONE (the engine's `last`, set
    by _parse_done on the engine's stdout DONE line, which the server consumes in-process; the server
    spawns the engine with stdout=PIPE and logs only its stderr, so the DONE line is NEVER in the engine
    log) and carries on the chat-completion answer in llama.cpp's names - gives the exact rates:
    predicted_per_second for decode, prompt_per_second for the read8k probe's read.  The engine log's
    DONE line (parse_done) is the fallback, and wall time (made over the request's wall seconds) last -
    `src` says which, and the row's note carries it.  read_tps is the read8k probe's only figure and
    stays None when neither source carries a prompt clock."""
    tim = (reply or {}).get("timings") or {}
    read_tps = None
    if name == "read8k":
        rps = tim.get("prompt_per_second") or (
            tim["prompt_n"] / (tim["prompt_ms"] / 1000.0)
            if tim.get("prompt_ms") and tim.get("prompt_n") else None)
        if rps:
            read_tps = round(rps, 1)
    tps = tim.get("predicted_per_second") or (
        tim["predicted_n"] / (tim["predicted_ms"] / 1000.0)
        if tim.get("predicted_ms") and tim.get("predicted_n") else None)
    if tps:
        return round(float(tps), 2), "timings", read_tps
    if done and done[0] > 1 and done[3] > 0:
        if read_tps is None and name == "read8k" and done[1] > 0 and done[2] > 0:
            read_tps = round(done[1] / (done[2] / 1000.0), 1)
        return round((done[0] - 1) / (done[3] / 1000.0), 2), "done", read_tps
    if made > 0 and wall > 0:
        return round(made / wall, 2), "wall", None
    return None, None, read_tps


def owed_assets(args):
    """What a real run is owed before it can measure: the base build and the 8K-read prompt."""
    owed = []
    if not args.base_build:
        owed.append("--base-build DIR|BIN (the shared A/B's before; a production install is only read)")
    if not args.read8k:
        owed.append("--read8k FILE (an ~8K-token prompt; the read arm is owed without it)")
    return owed


def measure_arm(cfg_path, out, port, exe, probes, python):
    """One arm's measurement: the test server up (own port, own dirs - the caller has set the arm's env),
    the probes through it greedy, the figures from the reply's `timings` (the server's parsed engine DONE
    in llama.cpp's names - the engine log never carries a DONE line: the server consumes the engine's
    stdout in-process), the log's DONE line and wall time as the fallbacks (probe_figures, said per
    probe)."""
    os.environ["SAGUARO_TEST_EXE"] = str(exe)
    tc_path, _tc, used = cardrun.write_test_config(cfg_path, out, port)
    srv = cardrun.CardServer(tc_path, port, out, python=python)
    res = {"exe": used, "probes": {}}
    try:
        srv.start()
        srv.wait_ready()
        model = cardrun.model_id(port)
        for name, messages, max_new in probes:
            mark = cardrun.log_mark(srv.engine_log)
            t0 = time.time()
            body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_new}
            reply = cardrun.ask(port, body)
            wall = time.time() - t0
            text, finish, _cached = cardrun.answer_of(reply)
            usage = reply.get("usage") or {}
            made = int(usage.get("completion_tokens") or 0)
            done = parse_done(cardrun.read_log(srv.engine_log, mark))
            tps, src, read_tps = probe_figures(name, reply, made, wall, done)
            entry = {"sha": hashlib.sha256(text.encode()).hexdigest()[:16], "tokens": made,
                     "finish": finish, "wall_s": round(wall, 1)}
            if tps is not None:
                entry["tps"], entry["src"] = tps, src
            if read_tps is not None:
                entry["read_tps"] = read_tps
            res["probes"][name] = entry
    finally:
        srv.stop()
    return res


def summarize_arm(res):
    """One arm's figures across its probes: the mean decode tok/s (the decode probe), the probes' shas
    (the exactness fingerprint), the 8K read's tok/s."""
    probes = res.get("probes") or {}
    decode = probes.get("decode") or {}
    shas = {k: v.get("sha") for k, v in probes.items()}
    read = probes.get("read8k") or {}
    return {"decode_tps": decode.get("tps"), "src": decode.get("src"), "shas": shas,
            "read_tps": read.get("read_tps")}


def port_figures(results, task):
    """One switch port's off/on figures over its interleaved arms: the mean decode tok/s per arm, the
    exactness fingerprint (the probes' shas must agree across every arm of the port), the 8K read means."""
    offs, ons = [], []
    off_reads, on_reads = [], []
    fingerprints = []
    for a in results.get("arms", []):
        if a.get("port") != task:
            continue
        fig = summarize_arm(a)
        (offs if a["arm"] == "off" else ons).append(fig["decode_tps"])
        (off_reads if a["arm"] == "off" else on_reads).append(fig["read_tps"])
        fingerprints.append(fig["shas"])
    if not offs or not ons:
        return None
    def mean(xs):
        vals = [x for x in xs if x]
        return round(sum(vals) / len(vals), 2) if vals else None
    off_tps, on_tps = mean(offs), mean(ons)
    exact = None
    if fingerprints:
        first = fingerprints[0]
        exact = all(fp == first for fp in fingerprints)
    return {"off_tps": off_tps, "on_tps": on_tps, "delta": delta_pct(off_tps, on_tps),
            "exact": exact, "off_read": mean(off_reads) or None, "on_read": mean(on_reads) or None}


def port_row(p, host, family, fig, band, exact_mode, runsh=None, switch_over=None):
    """One port's finished row: the figures in, POS/NEU/NEG (or KL-OWED / DIFFERS) out.  switch_over is
    threaded so the row's switch column names the --switch override that was actually toggled, not the
    first detected env."""
    sw = port_switch(p, switch_over)
    runsh = p["runsh"] if runsh is None else runsh
    if fig is None:
        return render_row(p["task"], host, family, sw, "-", "-", "-", "-", exact_mode, runsh, "not measured")
    chats = "same" if fig["exact"] else ("differ" if fig["exact"] is False else "?")
    exact = {"identity": "same" if fig["exact"] else "DIFFERS",
             "kl": "kl-owed" if fig["exact"] is False else ("same" if fig["exact"] else "?")}[exact_mode]
    v = grade(fig["delta"], fig["exact"], exact_mode, band)
    decode = ("-" if fig["off_tps"] is None or fig["on_tps"] is None
              else f"{fig['off_tps']}->{fig['on_tps']} ({fig['delta']:+.1f}%)")
    read = ("-" if fig["off_read"] is None and fig["on_read"] is None
            else f"{fig['off_read']}->{fig['on_read']}")
    return render_row(p["task"], host, family, sw, v, decode, chats, read, exact, runsh, fig.get("src") or "")


def port_guard(args, cfg):
    """The production-port refusal and the config's own port (the run.sh scripts' rule)."""
    if args.port in PROD_PORTS:
        raise SystemExit(f"port {args.port} is a production port - the batch runs its own (never the install's)")
    cfg_port = int(cfg.get("port") or 0)
    if cfg_port and args.port == cfg_port:
        raise SystemExit(f"port {args.port} is the config's own production port - pick another (--port)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", required=True, choices=HOSTS, help="the host class to grade on")
    ap.add_argument("--config", required=True, help="the model config JSON (read-only; the test copy moves "
                                                    "under --out, as cardrun.py's rules say)")
    ap.add_argument("--base", default="saguaro/dev",
                    help="the base ref the ports merge onto (default saguaro/dev)")
    ap.add_argument("--base-build", help="the base build: a build dir or the engine binary (the A/B's before)")
    ap.add_argument("--repo", default=str(ROOT), help="the repo to collect the port branches from")
    ap.add_argument("--out", default=None, help="the run's folder (default scratch/port-batch-<host>-<engine>)")
    ap.add_argument("--results", help="a PORT-RESULTS.md to update (rows also print to stdout)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT,
                    help=f"the batch's own port (default {DEFAULT_PORT})")
    ap.add_argument("--reps", type=int, default=2, help="on/off interleavings per switch port (default 2)")
    ap.add_argument("--speed-band", type=float, default=2.0, help="the NEU band, percent (default 2.0)")
    ap.add_argument("--decode-max", type=int, default=128, help="the decode probe's max_tokens (default 128)")
    ap.add_argument("--python", help="the python for the server and the build (default: this one)")
    ap.add_argument("--chat1", help="chat 1's prompt file (default the built-in)")
    ap.add_argument("--chat2", help="chat 2's prompt file (default the built-in)")
    ap.add_argument("--read8k", help="the 8K-read prompt file (owed for a real run)")
    ap.add_argument("--switch", action="append", default=[], metavar="TASK=ENV",
                    help="override a port's primary switch (repeatable)")
    ap.add_argument("--exactness", action="append", default=[], metavar="TASK=MODE",
                    help="override a port's exactness mode: identity|kl (repeatable)")
    ap.add_argument("--only", help="comma-separated tasks to keep")
    ap.add_argument("--except", dest="except_", help="comma-separated tasks to drop")
    ap.add_argument("--strict", action="store_true", help="stop the merge plan at the first conflict")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; run nothing")
    args = ap.parse_args(argv)

    repo, host = Path(args.repo), args.host
    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        raise SystemExit(f"no such config: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    family = cardrun.family_of(cfg)
    out = Path(args.out) if args.out else Path("scratch") / f"port-batch-{host}-{family}"

    ports = collect(repo, args.base)
    base_ref = resolve_base(repo, args.base)
    keep = {t.strip() for t in args.only.split(",")} if args.only else None
    drop = {t.strip() for t in args.except_.split(",")} if args.except_ else set()
    ports = [p for p in ports if (not keep or p["task"] in keep) and p["task"] not in drop]

    switch_over = {}
    for spec in args.switch:
        task, _, env = spec.partition("=")
        switch_over[task.strip()] = env.strip()
    exact_over = {}
    for spec in args.exactness:
        task, _, mode = spec.partition("=")
        mode = mode.strip()
        if mode not in ("identity", "kl"):
            raise SystemExit(f"--exactness {task.strip()}={mode}: mode must be 'identity' or 'kl' "
                             f"(a typo'd mode would KeyError in the row pass after every arm ran)")
        exact_over[task.strip()] = mode

    blocked_v = [p for p in ports if p["verdict"] == "BLOCKED"]
    no_code = [p for p in ports if p["n_code"] == 0 and p["verdict"] != "BLOCKED"]
    graded = [p for p in ports if host in p["classes"] and p["verdict"] != "BLOCKED" and p["n_code"] > 0]
    other_engine, cmake_ports, noswitch, switch_ports = [], [], [], []
    for p in graded:
        if not p["grades_all"] and family not in p["families"]:
            other_engine.append(p)
        elif port_switch(p, switch_over) is not None:
            switch_ports.append(p)
        elif p["switches"]["cmake"]:
            cmake_ports.append(p)
        else:
            noswitch.append(p)

    print(f"port-batch: host={host} engine={family} base={args.base} ({base_ref[:10]}) out={out}")
    print(f"collected {len(ports)} port branches; no-code {len(no_code)}; graded on {host}: {len(graded)}"
          f" (other-engine {len(other_engine)},"
          f" switch {len(switch_ports)}, cmake-switch {len(cmake_ports)}, no-switch {len(noswitch)})")
    for p in blocked_v:
        print(f"  BLOCKED (review): {p['task']}")
    for p in other_engine:
        print(f"  skipped, other engine ({','.join(sorted(p['families']))} != {family}): {p['task']}")

    merges = merge_all(repo, base_ref, graded, strict=args.strict)
    for p in graded:
        st = merges["status"].get(p["task"], "?")
        if st != "MERGED":
            print(f"  merge {st}: {p['task']}")
    # A conflict-BLOCKED port's changes are NOT in the merged tree: measuring it would read its switch
    # toggling nothing (a false NEU row) and its no-switch row would cite an A/B against a build that
    # never carried its code.  Drop them from every group and give them MERGE-BLOCKED rows - merge_all's
    # docstring's promise ("listed, skipped, its row says MERGE-BLOCKED").
    merge_blocked = [p for p in graded if merges["status"].get(p["task"], "?").startswith("BLOCKED")]
    if merge_blocked:
        blocked_tasks = {p["task"] for p in merge_blocked}
        switch_ports = [p for p in switch_ports if p["task"] not in blocked_tasks]
        noswitch = [p for p in noswitch if p["task"] not in blocked_tasks]
        cmake_ports = [p for p in cmake_ports if p["task"] not in blocked_tasks]
        other_engine = [p for p in other_engine if p["task"] not in blocked_tasks]

    owed = owed_assets(args) if not args.dry_run else []
    if owed:
        print("owed:")
        for o in owed:
            print(f"  {o}")

    rows = []
    for p in no_code:
        rows.append(render_row(p["task"], host, family, None, "NO-CODE", "-", "-", "-", "-",
                               p["runsh"], "no code changed (audit / already-have)"))
    for p in blocked_v:
        rows.append(render_row(p["task"], host, family, None, "MERGE-BLOCKED", "-", "-", "-", "-",
                               p["runsh"], "review BLOCKED"))
    for p in merge_blocked:
        status = merges["status"][p["task"]]
        rows.append(render_row(p["task"], host, family, None, "MERGE-BLOCKED", "-", "-", "-", "-",
                               p["runsh"], status.split("BLOCKED: ", 1)[-1] or status))
    for p in other_engine:
        rows.append(render_row(p["task"], host, family, None, "-", "-", "-", "-", "-", p["runsh"],
                               f"other engine ({','.join(sorted(p['families']))})"))
    for p in cmake_ports:
        rows.append(render_row(p["task"], host, family, ",".join(p["switches"]["cmake"]), "-", "-", "-",
                               "-", "-", p["runsh"], "cmake switch: needs two builds - the batch builds one"))
    for p in switch_ports:
        sw = port_switch(p, switch_over)
        note = f"{2 * max(1, args.reps)} runs"
        rows.append(render_row(p["task"], host, family, sw, "-", "-", "-", "-",
                               exactness_mode(p["task"], exact_over.get(p["task"])), p["runsh"], note))
    shared_note = (f"shared A/B (base vs merged, once): {', '.join(p['task'] for p in noswitch)}"
                   if noswitch else None)
    for p in noswitch:
        rows.append(render_row(p["task"], host, family, None, "-", "-", "-", "-", "-", p["runsh"],
                               shared_note))
    for p in ports:
        if p["verdict"] != "BLOCKED" and host not in p["classes"] and p["n_code"]:
            rows.append(render_row(p["task"], host, family, None, "-", "-", "-", "-", "-", p["runsh"],
                                   f"not graded on {host} ({p['classes_src']})"))

    print()
    print(ROW_HEAD)
    print(ROW_SEP)
    for r in rows:
        print(r)

    if args.dry_run:
        print()
        print("dry-run: nothing built, nothing run.  A real run would:")
        if merges["acc"]:
            print(f"  export {merges['tree'][:10]} -> {out}/src-merged ; build -> {out}/build-{host}")
            print("  " + " ".join(build_cmds(host, out / "src-merged", out / f"build-{host}", args.python)))
        else:
            print("  (no port merged - nothing to build; every graded port is conflict-BLOCKED)")
        print(f"  per switch port: off/on arms interleaved x{args.reps} on the merged engine, probes "
              f"decode/chat1/chat2/read8k, greedy, via cardrun's test copy on port {args.port}")
        if noswitch:
            print("  the no-switch ports: one shared A/B, base-build vs merged-build, run once")
        return 0

    if owed:
        return 2

    # ---- the real run (the manager's card box; never a worktree box) ----
    port_guard(args, cfg)
    held = cardrun.port_pids(args.port)
    if held:
        raise SystemExit(f"port {args.port} is held by {held} - stop it or pick another (--port)")
    out.mkdir(parents=True, exist_ok=True)
    if not merges["acc"]:
        raise SystemExit("no merged tree (every port blocked?) - nothing to build")
    src, bdir = out / "src-merged", out / f"build-{host}"
    print(f"exporting the merged tree to {src} ...", flush=True)
    export_tree(repo, merges["tree"], src)
    print("building ...", flush=True)
    cmd = build_cmds(host, src, bdir, args.python)
    if subprocess.run(cmd).returncode != 0:
        raise SystemExit(f"build failed ({cmd[0]} {' '.join(cmd[1:])})")
    exe_name = Path(str(cfg.get("exe", ""))).name
    merged_bin = find_binary(bdir, exe_name)
    if not merged_bin:
        raise SystemExit(f"no {exe_name} under {bdir} - the build made no engine?")
    base_bin = args.base_build
    if base_bin and Path(base_bin).is_dir():
        found = find_binary(base_bin, exe_name)
        if not found:
            raise SystemExit(f"no {exe_name} under {base_bin}")
        base_bin = found

    chat1 = Path(args.chat1).read_text() if args.chat1 else CHAT_PROMPTS["chat1"]
    chat2 = Path(args.chat2).read_text() if args.chat2 else CHAT_PROMPTS["chat2"]
    probes = [("decode", [{"role": "user", "content": DECODE_PROMPT}], args.decode_max),
              ("chat1", [{"role": "user", "content": chat1}], args.decode_max),
              ("chat2", [{"role": "user", "content": chat2}], args.decode_max)]
    if args.read8k:
        probes.append(("read8k", [{"role": "user", "content": Path(args.read8k).read_text()}], 8))

    results = {"host": host, "engine": family, "base": base_ref, "merged_tree": merges["tree"],
               "port": args.port, "arms": []}
    saved_env = dict(os.environ)
    try:
        for p in switch_ports:
            arms = arms_for(p, args.reps, switch_over)
            sw = port_switch(p, switch_over)
            for arm in arms:
                os.environ.pop(sw, None)          # the OFF arm: the primary unset, every other env at default
                if arm["arm"] == "on":
                    os.environ[sw] = "1"
                print(f"measuring {p['task']} arm={arm['arm']} run={arm['run']} ...", flush=True)
                aout = out / "arms" / f"{p['task']}-{arm['arm']}-{arm['run']}"
                aout.mkdir(parents=True, exist_ok=True)
                res = measure_arm(cfg_path, aout, args.port, merged_bin, probes, args.python)
                res.update({"port": p["task"], "arm": arm["arm"], "run": arm["run"]})
                results["arms"].append(res)
        if noswitch and base_bin:
            for label, exe in (("base", base_bin), ("merged", merged_bin)):
                print(f"measuring shared A/B arm={label} ...", flush=True)
                aout = out / "arms" / f"shared-{label}"
                aout.mkdir(parents=True, exist_ok=True)
                res = measure_arm(cfg_path, aout, args.port, exe, probes, args.python)
                res.update({"port": "<shared>", "arm": label, "run": 1})
                results["arms"].append(res)
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")

    final = []
    for p in switch_ports:
        fig = port_figures(results, p["task"])
        final.append(port_row(p, host, family, fig, args.speed_band,
                              exactness_mode(p["task"], exact_over.get(p["task"])),
                              switch_over=switch_over))
    shared_figs = [a for a in results["arms"] if a.get("port") == "<shared>"]
    if shared_figs:
        base_fig = summarize_arm(next(a for a in shared_figs if a["arm"] == "base"))
        merged_fig = summarize_arm(next(a for a in shared_figs if a["arm"] == "merged"))
        sfig = {"off_tps": base_fig["decode_tps"], "on_tps": merged_fig["decode_tps"],
                "delta": delta_pct(base_fig["decode_tps"], merged_fig["decode_tps"]),
                "exact": base_fig["shas"] == merged_fig["shas"],
                "off_read": base_fig["read_tps"], "on_read": merged_fig["read_tps"],
                "src": base_fig["src"]}
        for p in noswitch:
            final.append(port_row(p, host, family, sfig, args.speed_band, "identity"))
    # the finished rows replace the planned ones for the measured ports; the rest carry through
    planned_others = [r for r in rows
                      if r.split("|")[1].strip() not in {p["task"] for p in switch_ports} | {p["task"] for p in noswitch}]
    all_rows = final + planned_others
    print()
    print(ROW_HEAD)
    print(ROW_SEP)
    for r in all_rows:
        print(r)
    if args.results:
        update_results(args.results, all_rows)
        print(f"rows updated in {args.results}")
    print(f"results: {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())