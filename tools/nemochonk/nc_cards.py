#!/usr/bin/env python3
"""tools/nemochonk/nc_cards.py - NemoChonk's card harness (PLAN-nemochonk row N1.8): the manager's card scripts
for the family, written not run (this box has no card), one entry per host like tools/p3_exit.py.

The rows (PLAN-nemochonk section 7, "Gates and the load-based parity test"):
  g2       the KL gate against the CPU reference: llama.cpp 3ea58b12's F32 logits on mangonel's CPU (the goldens
           tools/nemochonk/goldens.py `run` writes, NCG1), each published layout's engine logits KL-checked
           against the same base at 2K / 32K / 120K prompts, bar = 1.5x the same session's base-vs-base floor
           (tools/gate/g2.py's pass rule, called not copied).  Past 128K the reference is verified nowhere
           (llama.cpp to 128K), so the check there is needle retrieval at 250K and 1M (Basalt's method): the
           step delegates to tools/qwen4/long_ctx_check.py per size, whose planted reference-number recall IS the
           needle.
  g3       the PERF-3 row per candidate layout (mangonel: 4-way and 2-way T4 layer splits; mortar: one card +
           the RAM tier; Paul: the P40 + the RAM tier) - the only speed measure (Ken Q1): 1/2/4 conversations,
           8K/32K reads, TTFT under load, decode during a 65K read, resume, edits.  Today's tools measure the
           decode medians, the several-at-once section and the 8K reads (tools/gate/g3.py's COVERAGE); the arms
           they cannot measure are reported NOTMEASURED by the run's own helper, never passed silently.  The
           first rows become the family's floors (D-011); the fastest layout that passes G2 is the host's
           default (Ken Q2) - the pick is the manager's, the script prints the table.
  g4       the feature gate: 1M smoke + pictures + drafting (tools/qwen4/served_smoke.py's items carry the
           drafting step, tools/qwen4/vision_smoke.py the pictures, tools/qwen4/long_ctx_check.py the 1M
           conversation) - each a step whose exit code is its verdict, judged by tools/gate/g4.py's own rule.
  gm       the memory gate: the long-ctx step on the family's config (release_gate's own long_ctx_check run:
           grow, the configured context, restore, two long at once) - p3_exit's gm row, on this family's
           config instead of the engine plan.
  parity   the load-based parity test (docs/NEW-MODEL-CHECKLIST.md section 1): real 100K-250K agent contexts
           under load - 4 conversations decoding at ~30K / 100K / 250K, a 64K+ read arriving under 3 decoding,
           a displaced conversation back, a reload with all saved, 10 minutes of tokens a minute and per-card
           busy %.  The comparison is production Qwen4 on QFN: without a baseline file the run FAILs ("a
           parity number without a baseline is a number without a meaning", ds4_w4a8_kl's rule).

Everything is BUILT from what exists, called and never copied:
  * the card protocol is tools/release_gate.py's (the claim line in the host's /tmp/gpu-status, the always-
    restore trap, the agents' hold, production stopped once its own /metrics says nothing is in flight, Paul's
    GPU-1 recheck and the VRAM check) - the same blocks p3_exit.py composes, under THIS run's claim tag
    ("CLAIM nc-cards-<host>: ...");
  * the timing guard is p3_exit.py's (a foreign CLAIM line, the clock lock on a multi-card NVIDIA host, Paul's
    GPU 1 idle - tools/gate/run.py's clocks_state / clock_pin / host tables read over ssh);
  * the verdicts are the gates' own pure rules: tools/gate/g2.py's pass_rule (KL), tools/gate/g3.py's
    pass_rule (PERF-1's tolerance on the recorded rows), tools/gate/g4.py's pass_rule (a step's exit code).

Every generated script echoes the exact command it runs and ends in the house PASS:/FAIL: line (cardrun's
verdict convention); the parsing and the verdicts are pinned by tools/nemochonk/test_nc_cards.py against
canned outputs - no ssh, no card, no server.  The card work is the install's server's and engine's, on the
box the manager runs this on.

    python3 tools/nemochonk/nc_cards.py mangonel --config saguaro-nemochonk-mx.float4.json --g2-golden scratch/nc-goldens/mx.float4
    python3 tools/nemochonk/nc_cards.py mangonel --config ... --g3-layouts split4=cfg4.json,split2=cfg2.json --g2-golden ...
    python3 tools/nemochonk/nc_cards.py mortar  --dry-run
    python3 tools/nemochonk/nc_cards.py --table

Exit code: 0 every check PASSed, 1 a check FAILed, 2 nothing ran or the host's verdict is INCOMPLETE (a
REFUSED / NOT-RUN check without any FAIL - the exit is not proven until every check passes).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "gate"))
import release_gate as RG          # noqa: E402  (the protocol, the ssh - called, never copied)
import run as GATERUN              # noqa: E402  (tools/gate/run.py: the clock-state reader, the host tables)
import g2 as G2MOD                 # noqa: E402  (the KL pass rule - SPEC's E1 row)
import g3 as G3MOD                 # noqa: E402  (PERF-1's tolerance rule)
import g4 as G4MOD                 # noqa: E402  (the step-verdict rule)

HOSTS = ("mangonel", "mortar", "paul")
LAYOUTS = {"mangonel": ("split4", "split2"),      # 4-way layer split; 2-way inside a socket pair (P9 later)
           "mortar": ("card1-ram",),              # one 9070 XT + the RAM tier (CPU lane, never pinned)
           "paul": ("p40-ram",)}                  # the P40 + the RAM tier (IQ2_XXS <= 256K, Ken Q12)
CHECKS = ("g2", "g3", "g4", "gm", "parity")
OUT_DEFAULT = "scratch/nc-cards"
PORT_BASE_DEFAULT = 8091          # the test servers' band (tools/card_tests/harness/win4.sh: 8091-8099)
NEEDLE_SIZES = "250000,1000000"   # past 128K the check is needle retrieval (Basalt's method; Ken Q9)
PROMPT_LENGTHS = "2048,32768,120000"
PARITY_SIZES = "30000,100000,250000"
PARITY_READ_TOKENS = 65536        # the 64K+ read arriving under 3 decoding (the checklist's words)
PARITY_MINUTES = 10               # "10 minutes of tokens a minute and per-card busy %"
STALL_SECS = 10                   # a stretch this long with every card at 0 is the checklist's stall
PARITY_TOLERANCE = 0.05           # PERF-1's same-build noise, read as its upper end (parity: "match or beat")

# The PERF-3 row's arms (SPEC's PERF-3 via tools/gate/g3.py's COVERAGE) and the row lines the runs print:
#   PERF3 <arm> <value> <unit>                 a measured row
#   PERF3-NOTMEASURED <arm> - <why>            an arm today's tools cannot measure (reported, never passed)
PERF3_ARMS = ("decode1", "decode2", "decode4", "read8k", "read32k",
              "ttft-load", "decode-during-65k-read", "resume", "edits")
PERF3_LINE = re.compile(r"^PERF3 ([A-Za-z0-9-]+) ([0-9.]+) (\S+)\s*$")
PERF3_NOM_LINE = re.compile(r"^PERF3-NOTMEASURED ([A-Za-z0-9-]+) - (.*)$")

# The parity run's rows:   PARITY <arm> <value> <unit>   and   PARITY-STALL <start_s> <dur_s>.
# The checklist's measured set: prompt-read tok/s per size, the others' decode tok/s DURING the read, restore
# time (RAM / disk), total tokens a minute over 10 minutes, per-card busy %.  Arms below are the required set
# plus one read-<size> arm per asked size.
PARITY_LINE = re.compile(r"^PARITY ([A-Za-z0-9-]+) ([0-9.]+) (\S+)\s*$")
PARITY_STALL = re.compile(r"^PARITY-STALL ([0-9.]+) ([0-9.]+)\s*$")
PARITY_REQUIRED = ("decode-during-read", "restore-ram", "restore-disk", "tokens-per-min", "busy-pct")
# the comparison's direction: a seconds arm is lower-better, the rest higher-better; busy-pct is recorded,
# never compared (a lower busy % is not a win - it is what the stall hunt looks at)
PARITY_LOWER = ("restore-ram", "restore-disk")

# The KL run's rows:   G2 <len> kl=<x> floor=<y> bar=<z> PASS|FAIL   (nc_g2.py prints them)
G2_LINE = re.compile(r"^G2 (\d+) kl=([0-9.eE+-]+) floor=([0-9.eE+-]+) bar=([0-9.eE+-]+) (PASS|FAIL)\s*$")

# The needle run's rows:   NEEDLE <size> PASS|MISS - <why>   (nc_g2.py's needles mode prints them)
NEEDLE_LINE = re.compile(r"^NEEDLE (\d+) (PASS|MISS)(?: - (.*))?\s*$")


def claim_tag(host: str) -> str:
    """This run's CLAIM tag: nc-cards-<host> - the tag the scripts' claim block writes, so tools/gate/run.py's
    claim check and this run's own guard read this run's line and no other run's ever does (p3_exit's rule)."""
    return f"nc-cards-{host}"


# ------------------------------------------------------------------------------------------------ the card protocol
def _nc_claim_block(host: str, a) -> str:
    """The claim (release_gate _claim_block's shape, p3_exit _p3_claim_block's composition, under THIS run's
    tag): the line goes into the host's card log and the script's trap (RG._restore_block) removes exactly it."""
    note = shlex.quote(a.note or "")
    return (f'GATE_CLAIM="CLAIM {claim_tag(host)}: {note} $(date \'+%Y-%m-%d %H:%M:%S %Z\')"\n'
            + f"touch {RG.STATUS_FILE}\n"
            + f'echo "$GATE_CLAIM" >> {RG.STATUS_FILE}\n')


def _wrap(host: str, a, kind: str = "full") -> str:
    """The block before a check that loads a model (p3_exit._wrap's composition): kind "claim" the claim line
    and its removal trap only; kind "full" the whole protocol - the claim, the always-restore trap, the agents'
    hold, production stopped once its own /metrics says nothing is in flight, Paul's GPU-1 recheck, the clock
    lock re-taken after mangonel's llama-swap unload, and the VRAM check (GPU 1 only on Paul's box)."""
    claim = _nc_claim_block(host, a)
    restore = RG._restore_block(host)
    if kind == "claim":
        return claim + restore
    beta = shlex.quote(a.beta)   # (p3_exit._wrap's composition since the card hold + the cards-empty wait)
    return (claim + restore + RG._hold_block(host, a) + RG._card_hold_block(host, a, "NemoChonk cards")
            + RG._stop_block(host, a)
            + (RG._paul_recheck(beta) if host == "paul" else "")
            + ('sudo -n llm-gpu-clocks lock >/dev/null 2>&1 || true\n' if host == "mangonel" else "")
            + RG._cards_wait_block(host, beta)
            + RG._vram_block(host))


def _tail_block(rc_var: str = "rc") -> str:
    """The house PASS/FAIL tail over a step's exit code (cardrun.verdict's words): 0 PASS, RG.AWAY_RC REFUSED
    (the reason is the script's own last line), anything else FAIL."""
    return (f'if [ "${rc_var}" -eq 0 ]; then echo "PASS: exit 0"\n'
            f'elif [ "${rc_var}" -eq {RG.AWAY_RC} ]; then echo "FAIL: AWAY - $(tail -1 "$OUT/run.log" 2>/dev/null)"\n'
            f'else echo "FAIL: exit ${rc_var} - see $OUT/run.log"; fi\n')


def _g3_layouts(a) -> list:
    """--g3-layouts "name=path,name=path" -> [(name, path)] (the candidate layouts of this host's row; the
    configs live on the card host, paths as given there)."""
    out = []
    for part in (str(a.g3_layouts or "")).split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"--g3-layouts wants name=config pairs: {part!r} has no '=' "
                             f"(fix: split4=/path/on/the/host/cfg.json)")
        name, path = part.split("=", 1)
        out.append((name.strip(), path.strip()))
    if len({n for n, _ in out}) != len(out):
        raise ValueError("--g3-layouts names a layout twice - each candidate layout needs its own config")
    return out


# ------------------------------------------------------------------------------------------------ the check scripts
def _g2_script(host: str, a) -> str:
    """The g2 check: the KL against the CPU goldens and the needles past 128K - nc_g2.py under the full
    protocol.  The goldens are the manager's CPU reference (tools/nemochonk/goldens.py run on mangonel's CPU,
    NCG1 per prompt length); without them the check is NOT-RUN (checks_for), never guessed."""
    beta = shlex.quote(a.beta)
    golden = shlex.quote(a.g2_golden)
    return (f"BETA={beta}\ncd \"$BETA\" || exit 1\n"
            + 'GATE_OUT="${XDG_CACHE_HOME:-$HOME/.cache}/saguaro-nc-cards"; mkdir -p "$GATE_OUT"\n'
            + RG._config_pick(a) + _wrap(host, a)
            + 'OUT="$GATE_OUT/g2"; mkdir -p "$OUT"\n'
            + 'CMD=("$BETA/.venv/bin/python" tools/nemochonk/nc_g2.py --config "$CFG" --port '
            + str(a.port_base) + ' --out "$OUT" --golden ' + golden + ' --prompts '
            + shlex.quote(a.g2_prompts) + ' --bar-ratio ' + str(a.g2_bar_ratio) + ' --needles '
            + shlex.quote(a.g2_needles) + ' --timeout ' + str(a.g2_timeout) + ')\n'
            + 'echo "the command: ${CMD[*]}"\n'
            + '"${CMD[@]}" 2>&1 | tee "$OUT/run.log"\n'
            + 'rc=${PIPESTATUS[0]}\n'
            + _tail_block()
            + "exit $rc\n")


def _g3_script(host: str, a) -> str:
    """The g3 check: the PERF-3 row per candidate layout, in --g3-layouts order, under ONE claim: the cards
    are this run's from the first layout to the last (the protocol - hold, production stop, VRAM check - is
    set up once around the whole loop).  Each layout's rows go to its own folder; the pick among them (the
    fastest that passes G2, Ken Q2) is the manager's - the run prints the table and the exact commands."""
    beta = shlex.quote(a.beta)
    layouts = _g3_layouts(a)
    parts = [f"BETA={beta}\ncd \"$BETA\" || exit 1\n",
             'GATE_OUT="${XDG_CACHE_HOME:-$HOME/.cache}/saguaro-nc-cards"; mkdir -p "$GATE_OUT"\n',
             _wrap(host, a)]
    parts.append('OVERALL=0\n')
    for i, (name, path) in enumerate(layouts):
        port = a.port_base + i
        parts.append(f"\n# layout {name}: {path}\n")
        cmd = ("$BETA/.venv/bin/python tools/nemochonk/nc_g3.py --config " + shlex.quote(path)
               + " --port " + str(port) + " --out \"$GATE_OUT/g3/" + name + "\""
               + (" --rounds " + str(a.g3_rounds) if a.g3_rounds else "")
               + (" --tolerance " + str(a.g3_tolerance) if a.g3_tolerance else ""))
        parts.append(f'echo "the command: {cmd}"\n')
        parts.append(f"mkdir -p \"$GATE_OUT/g3/{name}\"\n")
        parts.append(f"{cmd} 2>&1 | tee \"$GATE_OUT/g3/{name}/run.log\"\n")
        parts.append("rc=${PIPESTATUS[0]}\n")
        parts.append(f'echo "LAYOUT {name} rc=$rc"\n')
        parts.append('if [ "$rc" -ne 0 ]; then OVERALL=1; fi\n')
    parts.append('if [ "$OVERALL" -eq 0 ]; then echo "PASS: every layout\'s PERF-3 row measured"; '
                 'else echo "FAIL: a layout\'s row failed - see the runs above"; fi\n')
    parts.append("exit $OVERALL\n")
    return "".join(parts)


def _g4_script(host: str, a) -> str:
    beta = shlex.quote(a.beta)
    cmd = ('"$BETA/.venv/bin/python" tools/nemochonk/nc_g4.py --config "$CFG" --port-base '
           + str(a.port_base + 1) + ' --out "$GATE_OUT/g4" --steps ' + shlex.quote(a.g4_steps)
           + ' --timeout ' + str(a.g4_timeout))
    return (f"BETA={beta}\ncd \"$BETA\" || exit 1\n"
            + 'GATE_OUT="${XDG_CACHE_HOME:-$HOME/.cache}/saguaro-nc-cards"; mkdir -p "$GATE_OUT"\n'
            + RG._config_pick(a) + _wrap(host, a)
            + 'OUT="$GATE_OUT/g4"; mkdir -p "$OUT"\n'
            + f'echo "the command: {cmd}"\n'
            + f"{cmd} 2>&1 | tee \"$OUT/run.log\"\n"
            + 'rc=${PIPESTATUS[0]}\n'
            + _tail_block()
            + "exit $rc\n")


def _gm_script(host: str, a) -> str:
    """The gm check: release_gate's long-ctx step on THIS family's config (p3_exit's gm row, the engine-plan
    loop replaced by the config the manager names): grow to --longctx-tokens, the configured context, the
    restore, two long at once - tools/qwen4/long_ctx_check.py, whose exit code is the verdict."""
    beta = shlex.quote(a.beta)
    cmd = ('"$BETA/.venv/bin/python" tools/qwen4/long_ctx_check.py --config "$CFG" --root "$BETA" --port '
           + str(a.port_base + 6) + ' --long-tokens ' + str(a.longctx_tokens)
           + ' --timeout ' + str(a.longctx_timeout) + ' --out "$GATE_OUT/gm"')
    return (f"BETA={beta}\ncd \"$BETA\" || exit 1\n"
            + 'GATE_OUT="${XDG_CACHE_HOME:-$HOME/.cache}/saguaro-nc-cards"; mkdir -p "$GATE_OUT"\n'
            + RG._config_pick(a) + _wrap(host, a)
            + 'OUT="$GATE_OUT/gm"; mkdir -p "$OUT"\n'
            + f'echo "the command: {cmd}"\n'
            + f"{cmd} 2>&1 | tee \"$OUT/run.log\"\n"
            + 'rc=${PIPESTATUS[0]}\n'
            + _tail_block()
            + "exit $rc\n")


def _parity_script(host: str, a) -> str:
    beta = shlex.quote(a.beta)
    vendor = GATERUN.HOST_VENDORS.get(host) or "nvidia"
    cmd = ('"$BETA/.venv/bin/python" tools/nemochonk/nc_parity.py --config "$CFG" --port '
           + str(a.port_base + 5) + ' --out "$GATE_OUT/parity" --minutes ' + str(a.parity_minutes)
           + ' --sizes ' + shlex.quote(a.parity_sizes) + ' --convs ' + str(a.parity_convs)
           + ' --read-tokens ' + str(a.parity_read_tokens) + ' --vendor ' + vendor
           + ' --tolerance ' + str(a.parity_tolerance)
           + (' --baseline ' + shlex.quote(a.parity_baseline) if a.parity_baseline else "")
           + ' --timeout ' + str(a.g2_timeout))
    return (f"BETA={beta}\ncd \"$BETA\" || exit 1\n"
            + 'GATE_OUT="${XDG_CACHE_HOME:-$HOME/.cache}/saguaro-nc-cards"; mkdir -p "$GATE_OUT"\n'
            + RG._config_pick(a) + _wrap(host, a)
            + 'OUT="$GATE_OUT/parity"; mkdir -p "$OUT"\n'
            + f'echo "the command: {cmd}"\n'
            + f"{cmd} 2>&1 | tee \"$OUT/run.log\"\n"
            + 'rc=${PIPESTATUS[0]}\n'
            + _tail_block()
            + "exit $rc\n")


def checks_for(host: str, a) -> list:
    """The host's harness checks in run order: each {"name", "timing", "script" | "notrun"}.  A "notrun"
    entry carries the reason the check cannot run here (a missing input the caller must name) and is recorded
    NOT-RUN - never passed silently (p3_exit's rule)."""
    checks = []

    def add(name, *, timing=False, script=None, notrun=None):
        checks.append({"name": name, "timing": timing, "script": script, "notrun": notrun})

    if a.g2_golden:
        add("g2", script=_g2_script(host, a))
    else:
        add("g2", notrun=("no --g2-golden named - the KL gate needs the CPU reference: the manager's llama.cpp "
                          "3ea58b12 run on mangonel's CPU (tools/nemochonk/goldens.py run --model <the published "
                          "GGUF> --out <len>.ncg --tokens <len> per 2048 / 32768 / 120000, NCG1); fix: name the "
                          "golden folder with --g2-golden"))
    try:
        layouts = _g3_layouts(a)
    except ValueError as e:
        layouts = []
        add("g3", notrun=str(e))
    if layouts:
        add("g3", timing=True, script=_g3_script(host, a))
    else:
        add("g3", timing=True, notrun=("no --g3-layouts named - the G3 row runs per candidate layout: this "
                                       "host's candidates are " + ", ".join(LAYOUTS.get(host, ("?",)))
                                       + " (fix: --g3-layouts name=config-on-the-host, e.g. split4=cfg.json,"
                                       "split2=cfg2.json)"))
    add("g4", script=_g4_script(host, a))
    add("gm", script=_gm_script(host, a))
    add("parity", timing=True, script=_parity_script(host, a))
    if getattr(a, "only", None):
        want = {x.strip() for x in a.only.split(",") if x.strip()}
        unknown = want - {c["name"] for c in checks}
        if unknown:
            raise ValueError(f"--only names checks this host does not have: {', '.join(sorted(unknown))}")
        checks = [c for c in checks if c["name"] in want]
    return checks


# ------------------------------------------------------------------------------------------------ the guard (p3_exit's, this run's tag)
def timing_guard(host: str, facts: dict) -> list:
    """The pure refusal list for starting a TIMING check (g3, parity) on `host` with the host's `facts` (what
    collect_facts read over ssh): "" per met rule, the reason per unmet one (p3_exit.timing_guard's rules):
      * no CLAIM line of ANOTHER run in the host's card log - the cards are claimed;
      * clocks locked on a multi-card NVIDIA host (mangonel's 4x T4 - PERF-6; the state unreadable also
        refuses; mortar's 9070 XT is the noted exception and Paul's box single-card, so the clause does not
        apply there);
      * on Paul's box: GPU 1 idle and its use readable (the box is idle only, GPU 1 only)."""
    refusals = []
    tag = claim_tag(host)
    own = re.compile(r"CLAIM\s+" + re.escape(tag) + r"(?=$|[\s:])")
    foreign = [ln.strip() for ln in (facts.get("status") or "").splitlines()
               if re.match(r"\s*CLAIM\s+", ln) and not own.match(ln.strip())]
    if foreign:
        refusals.append("the host's card log carries another run's CLAIM line(s): " + "; ".join(foreign[:3])
                        + " - the cards are claimed; wait for that run to finish and remove its line before "
                          "measuring on them")
    vendor = GATERUN.HOST_VENDORS.get(host)
    cards = GATERUN.HOST_CARDS.get(host)
    if vendor == "nvidia" and (cards or 0) >= 2:
        state = GATERUN.clocks_state(*(facts.get("clocks") or (None, "")), GATERUN.clock_pin(host))
        if state is not True:
            cmd = os.environ.get("SAGUARO_CLOCK_CMD") or GATERUN.CLOCK_CMD_DEFAULT
            why = "unlocked" if state is False else "unreadable"
            refusals.append(f"the clocks are {why} on a multi-card NVIDIA host ({cards} cards) - an unpinned "
                            f"timing measurement is void (PERF-6); fix: run `{cmd} status` by hand and lock "
                            f"them (`{cmd} lock`) before the check")
    if host == "paul":
        used = facts.get("gpu1_used_mib")
        if used is None:
            refusals.append("GPU 1's use cannot be read on Paul's box (nvidia-smi did not answer) - the box "
                            "is idle only; fix: check GPU 1 by hand before the check")
        elif used > 1024:
            refusals.append(f"GPU 1 shows {used} MiB used - Paul's box is idle only (and GPU 1 only: GPU 0 is "
                            "his own); fix: wait for the other program to finish, or ask Paul")
    return refusals


def collect_facts(host: str, ssh, a) -> dict:
    """The host's facts for the timing guard, read over ssh (the only reader; the tests pass a fake): the card
    log's text, the clock state when the clock-lock clause applies, and - on Paul's box - GPU 1's used MiB.
    A read that fails for any reason is None / "", never a false pass."""
    facts = {"status": "", "clocks": None, "gpu1_used_mib": None}
    rc, out = ssh(host, f"cat {RG.STATUS_FILE} 2>/dev/null")
    facts["status"] = out if rc == 0 else ""
    vendor = GATERUN.HOST_VENDORS.get(host)
    cards = GATERUN.HOST_CARDS.get(host)
    if vendor == "nvidia" and (cards or 0) >= 2:
        cmd = (os.environ.get("SAGUARO_CLOCK_CMD") or GATERUN.CLOCK_CMD_DEFAULT).split() + ["status"]
        rc2, out2 = ssh(host, " ".join(shlex.quote(c) for c in cmd))
        facts["clocks"] = (rc2, out2)
    if host == "paul":
        rc3, out3 = ssh(host, "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 "
                              "2>/dev/null | head -1")
        m = re.search(r"\d+", out3 or "")
        if rc3 == 0 and m:
            facts["gpu1_used_mib"] = int(m.group())
    return facts


# ------------------------------------------------------------------------------------------------ the pure verdicts
def perf3_parse(text: str) -> tuple:
    """The measured rows and the not-measured arms out of a nc_g3 run's output:
    "PERF3 decode1 24.1 tok/s" / "PERF3-NOTMEASURED read32k - <why>".  -> (rows, notmeasured): rows are
    [{"arm", "value", "unit"}] in the order they appear, notmeasured {arm: why}.  Pure - canned outputs are
    the tests'."""
    rows, nom = [], {}
    for ln in (text or "").splitlines():
        s = ln.strip()
        m = PERF3_LINE.match(s)
        if m:
            rows.append({"arm": m.group(1), "value": float(m.group(2)), "unit": m.group(3)})
            continue
        m = PERF3_NOM_LINE.match(s)
        if m:
            nom[m.group(1)] = m.group(2).strip()
    return rows, nom


def perf3_verdict(rows: list, notmeasured: dict, baseline: list | None = None,
                  tolerance: float = 0.05) -> tuple:
    """The pure rule on a layout's PERF-3 row (-> (ok, detail)):
      * nothing measured, or a non-positive / non-finite value: FAIL;
      * with a baseline (another layout's or a previous release's rows, same format): PERF-1's rule via
        tools/gate/g3.py's own pass_rule - every common arm at least base * (1 - tolerance), a baseline arm
        this run did not measure a fail by name;
      * without one (the family's first rows - D-011: they BECOME the floors): PASS on every measured arm,
        the not-measured arms named in the note - reported, never passed silently."""
    if not rows:
        return False, "nothing measured - the bench produced no rows, so nothing passed"
    bad = [r for r in rows if not math.isfinite(r["value"]) or r["value"] <= 0]
    if bad:
        r = bad[0]
        return False, (f"arm {r['arm']} measured {r['value']} {r['unit']} - a row must be a positive number "
                       f"(a zero or a negative figure is the engine not answering, not a speed)")
    if baseline is not None:
        by_arm = {r["arm"]: r for r in rows}
        cmp_rows, missing = [], []
        for b in baseline:
            r = by_arm.get(b["arm"])
            if r is None:
                missing.append(b["arm"])
                continue
            cmp_rows.append({"arm": b["arm"], "cand": r["value"], "base": b["value"],
                             "pct": (r["value"] - b["value"]) / b["value"] * 100.0 if b["value"] else 0.0})
        if missing:
            return False, (f"the baseline measures {', '.join(missing)} and this run does not - a row cannot "
                           f"be compared with one that was never measured")
        ok, detail = G3MOD.pass_rule(cmp_rows, tolerance)
        return ok, detail
    note = ""
    if notmeasured:
        note = (" - arms today's tools do not measure (reported, not passed): "
                + ", ".join(f"{a} ({w})" for a, w in sorted(notmeasured.items())))
    listed = ", ".join("{}={}{}".format(r["arm"], r["value"], r["unit"]) for r in rows)
    return True, (f"{len(rows)} arm(s) measured ({listed})"
                  f" - the family's first rows: these are the floors now (D-011){note}")


def parity_parse(text: str) -> tuple:
    """The rows and the stalls out of a nc_parity run's output: "PARITY decode-during-read 41.2 tok/s" /
    "PARITY-STALL 123.0 14.5".  -> (rows, stalls): rows [{"arm", "value", "unit"}], stalls [(start_s,
    dur_s)].  Pure - canned outputs are the tests'."""
    rows, stalls = [], []
    for ln in (text or "").splitlines():
        s = ln.strip()
        m = PARITY_LINE.match(s)
        if m:
            rows.append({"arm": m.group(1), "value": float(m.group(2)), "unit": m.group(3)})
            continue
        m = PARITY_STALL.match(s)
        if m:
            stalls.append((float(m.group(1)), float(m.group(2))))
    return rows, stalls


def parity_verdict(rows: list, stalls: list, baseline: list | None = None,
                   tolerance: float = PARITY_TOLERANCE) -> tuple:
    """The pure rule on the load-based parity test's rows (docs/NEW-MODEL-CHECKLIST.md section 1):
      * any stall (a stretch where every card and the bus sat at 0) FAILs, named with its length;
      * a required arm missing (one read-<size> per size counts toward the reads) FAILs by name;
      * no baseline FAILs too - the checklist's gate is the COMPARISON against production Qwen4 on QFN
        ("must match or beat the old one before agents, Hermes or a production default move"), and a parity
        number without a baseline is a number without a meaning (ds4_w4a8_kl's rule);
      * with one: every shared arm match-or-beat beyond the same-build tolerance - seconds arms lower is
        better, tok/s and tokens-per-min higher is better; busy-pct is recorded, never compared.
    -> (ok, detail)."""
    if stalls:
        worst = max(stalls, key=lambda s: s[1])
        return False, (f"{len(stalls)} stall(s) - every card and the bus sat at 0: worst {worst[1]:.1f} s "
                       f"from t+{worst[0]:.1f} s (the checklist: look for any stretch where every card and "
                       f"the bus sit at 0)")
    arms = {r["arm"] for r in rows}
    sizes = {a.split("-", 1)[1] for a in arms if a.startswith("read-")}
    missing = [a for a in PARITY_REQUIRED if a not in arms]
    if not sizes:
        missing.append("a read-<size> arm")
    if missing:
        return False, (f"the workload did not measure {', '.join(missing)} - a parity run that skips an arm "
                       f"is not a parity run (the checklist's measured set)")
    if baseline is None:
        return False, ("no baseline - parity is the comparison against production Qwen4 on QFN, and a number "
                       "without a baseline is a number without a meaning; fix: run the same script against "
                       "the production Qwen4 config (same --sizes, --minutes) and pass its rows file with "
                       "--baseline")
    by_arm = {r["arm"]: r for r in rows}
    worse = []
    for b in baseline:
        r = by_arm.get(b["arm"])
        if r is None or b["arm"] == "busy-pct":
            continue
        if b["arm"] in PARITY_LOWER:
            ok = r["value"] <= b["value"] * (1.0 + tolerance)
        else:
            ok = r["value"] >= b["value"] * (1.0 - tolerance)
        if not ok:
            worse.append(f"{b['arm']} {r['value']:.1f} vs {b['value']:.1f} ({b['unit']})")
    if worse:
        return False, (f"slower than production beyond the {(1-tolerance)*100:.0f}%-tolerance: "
                       + "; ".join(worse) + " - the new engine must match or beat the old one before agents, "
                         "Hermes or a production default move to it (NEW-MODEL-CHECKLIST section 1)")
    return True, (f"the workload matches or beats production on every shared arm (within the "
                  f"{(1-tolerance)*100:.0f}%-tolerance); no stalls; {len(rows)} arm(s) measured")


def needle_parse(text: str) -> list:
    """"NEEDLE 250000 PASS - reference number recalled" rows -> [(size, ok, why)] (nc_g2's needles mode).  Pure."""
    out = []
    for ln in (text or "").splitlines():
        m = NEEDLE_LINE.match(ln.strip())
        if m:
            out.append((int(m.group(1)), m.group(2) == "PASS", (m.group(3) or "").strip()))
    return out


def needle_verdict(rows: list) -> tuple:
    """The pure rule: every needle recalled (-> (ok, detail)).  No needle row is a FAIL - a needle that was
    never run is a needle that failed (the plan's past-128K check)."""
    if not rows:
        return False, "no needle rows - the past-128K check did not run (the plan: needle retrieval at 250K " \
                      "and 1M, Basalt's method)"
    bad = [(s, why) for s, ok, why in rows if not ok]
    if bad:
        return False, ("needle(s) not recalled: " + "; ".join(f"{s}: {why or 'the reference number was gone'}"
                                                              for s, why in bad))
    return True, (f"every needle recalled ({', '.join(str(s) for s, _, _ in rows)}) - the past-128K check "
                  f"holds where the reference is verified nowhere")


def kl_parse(text: str) -> list:
    """"G2 2048 kl=0.0012 floor=0.0008 bar=0.0012 PASS" rows -> [{"len", "kl", "floor", "bar", "ok"}]
    (nc_g2's KL mode).  Pure."""
    out = []
    for ln in (text or "").splitlines():
        m = G2_LINE.match(ln.strip())
        if m:
            out.append({"len": int(m.group(1)), "kl": float(m.group(2)), "floor": float(m.group(3)),
                        "bar": float(m.group(4)), "ok": m.group(5) == "PASS"})
    return out


def kl_verdict(rows: list, bar_ratio: float = G2MOD.BAR_RATIO_DEFAULT) -> tuple:
    """The pure rule over a KL run's rows: every prompt length within the bar (tools/gate/g2.py's own
    pass_rule per length - the rule stated once there).  -> (ok, detail)."""
    if not rows:
        return False, "no G2 rows - the KL run produced nothing to judge"
    bad = []
    for r in rows:
        ok, detail = G2MOD.pass_rule(r["kl"], r["floor"], bar_ratio)
        if not ok:
            bad.append(f"{r['len']}: {detail}")
    if bad:
        return False, ("KL beyond the bar: " + "; ".join(bad))
    return True, (f"every length within {bar_ratio:g}x the floor's mean KL ({', '.join(str(r['len']) for r in rows)})")


def g4_verdict(steps: list) -> tuple:
    """The pure rule over a g4 run's steps (tools/gate/g4.py's own pass_rule: a step's exit code is its
    verdict, 77 SKIP).  -> (ok, detail)."""
    return G4MOD.pass_rule(steps)


# ------------------------------------------------------------------------------------------------ the record (p3_exit's shape)
def host_verdict(results: list) -> str:
    """The host's verdict over its checks' rows: FAIL when any check FAILed; PASS when EVERY check PASSed;
    INCOMPLETE otherwise (a REFUSED / NOT-RUN check without any FAIL - the exit is not proven until every
    check passes, and a check the tools cannot produce is not a pass)."""
    if any(r.get("verdict") == "FAIL" for r in results):
        return "FAIL"
    if results and all(r.get("verdict") == "PASS" for r in results):
        return "PASS"
    return "INCOMPLETE"


def results_path(out_dir: Path, host: str) -> Path:
    return Path(out_dir) / f"nc-cards-{host}.json"


def write_results(path: Path, host: str, a, results: list) -> dict:
    doc = {"ts": RG.now(), "host": host, "beta": a.beta, "config": a.config, "note": a.note or "",
           "checks": results, "verdict": host_verdict(results)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, default=str), encoding="utf-8")
    return doc


def load_results(out_dir: Path) -> list:
    out = []
    for p in sorted(Path(out_dir).glob("nc-cards-*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    return out


def table_text(docs: list) -> str:
    if not docs:
        return "no NemoChonk card-harness results recorded yet (scratch/nc-cards/nc-cards-<host>.json)"
    lines = []
    for doc in docs:
        lines.append(f"the NemoChonk harness on {doc.get('host', '?')} ({doc.get('ts', '?')}): {doc.get('verdict', '?')}")
        lines.append(f"  beta {doc.get('beta', '?')}, config {doc.get('config') or '(the most recently used)'}")
        for r in doc.get("checks") or []:
            lines.append(f"  {r.get('verdict', '?'):<10} {r.get('name', '?'):<7} {r.get('detail', '')}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ the run (p3_exit's shape)
def run_host(host: str, a, out_dir: Path, ssh=None) -> tuple:
    """The host's run: every check in order over ssh; a timing check's guard first (a refusal is recorded
    REFUSED with the reason and the check is not started); a FAIL stops the host's run (release_gate's rule -
    the rest are recorded NOT-RUN).  Returns (exit code, the results doc)."""
    ssh = ssh or RG.ssh_run
    results = []
    checks = checks_for(host, a)
    stopped = None
    for c in checks:
        name = c["name"]
        if stopped is not None:
            results.append({"name": name, "verdict": "NOT-RUN",
                            "detail": f"the run stopped at {stopped} - not reached"})
            continue
        if c.get("notrun"):
            results.append({"name": name, "verdict": "NOT-RUN", "detail": c["notrun"]})
            print(f"NOT-RUN {name} ({host}): {c['notrun']}", flush=True)
            continue
        if c["timing"]:
            facts = collect_facts(host, ssh, a)
            refusals = timing_guard(host, facts)
            if refusals:
                results.append({"name": name, "verdict": "REFUSED", "detail": "; ".join(refusals)})
                print(f"REFUSED {name} ({host}): {refusals[0]}", flush=True)
                continue
        hold = RG.PAUL_HOLD if host == "paul" else None
        hold_owned = False
        if hold:
            rc_h, out_h = ssh(hold[0], RG._hold_take_script(hold[1]))
            hold_owned = RG._hold_owned(rc_h, out_h)
        try:
            rc, out = ssh(host, c["script"])
        finally:
            if hold and hold_owned:
                ssh(hold[0], f"rm -f {hold[1]}")
        if rc == 0:
            results.append({"name": name, "verdict": "PASS", "detail": "the check passed"})
            print(f"PASS {name} ({host})", flush=True)
        elif rc == RG.AWAY_RC:
            why = out.strip().splitlines()[-1] if out.strip() else "the check refused to run here"
            results.append({"name": name, "verdict": "REFUSED", "detail": f"AWAY: {why}"})
            print(f"REFUSED {name} ({host}): AWAY - {why}", flush=True)
        else:
            tail = "\n".join(out.strip().splitlines()[-6:])
            results.append({"name": name, "verdict": "FAIL", "detail": f"exit {rc}", "tail": tail})
            print(f"FAIL {name} ({host}, exit {rc}):\n{tail}", flush=True)
            stopped = name
    doc = write_results(results_path(out_dir, host), host, a, results)
    return (0 if doc["verdict"] == "PASS" else 1 if doc["verdict"] == "FAIL" else 2), doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("host", nargs="?", help="the host: " + ", ".join(HOSTS))
    ap.add_argument("--table", action="store_true", help="the recorded per-host table")
    ap.add_argument("--beta", default=RG.BETA_DEFAULT,
                    help=f"the beta install on the host (default {RG.BETA_DEFAULT}; never the production "
                         f"install)")
    ap.add_argument("--config", default=None, help="the family's run config on the host (the nemochonk config; "
                                                    "required - the most-recently-used pick could name another "
                                                    "family's)")
    ap.add_argument("--note", default="NemoChonk card harness (N1.8)", help="the CLAIM line's note")
    ap.add_argument("--g2-golden", default=None, metavar="DIR",
                    help="the CPU reference's golden folder on the host (golden-<len>.ncg per prompt length, "
                         "tools/nemochonk/goldens.py run's output); without it g2 is NOT-RUN")
    ap.add_argument("--g2-prompts", default=PROMPT_LENGTHS, help="the KL prompt lengths (default " + PROMPT_LENGTHS + ")")
    ap.add_argument("--g2-needles", default=NEEDLE_SIZES, help="the needle sizes past 128K (default " + NEEDLE_SIZES + ")")
    ap.add_argument("--g2-bar-ratio", type=float, default=G2MOD.BAR_RATIO_DEFAULT,
                    help="the KL bar's ratio against the floor (default 1.5, SPEC's E1)")
    ap.add_argument("--g2-timeout", type=float, default=7200.0, help="the golden / needle steps' per-step timeout")
    ap.add_argument("--g3-layouts", default=None, metavar="NAME=CFG,...",
                    help="the candidate layouts' configs on the host (name=path,...); without it g3 is NOT-RUN")
    ap.add_argument("--g3-rounds", type=int, default=0, help="the bench's loads per arm (0: the bench's own)")
    ap.add_argument("--g3-tolerance", type=float, default=0.0, help="PERF-1's same-build noise for a baseline "
                                                                     "comparison (0: the tool's own 5%%; the "
                                                                     "first rows have no baseline)")
    ap.add_argument("--g4-steps", default="smoke,pictures,pictures-saves,1m",
                    help="the G4 steps (default: every one - the drafting step rides the smoke tool)")
    ap.add_argument("--g4-timeout", type=float, default=7200.0, help="the 1M conversation's per-request timeout")
    ap.add_argument("--longctx-tokens", type=int, default=200000, help="the gm step's grown conversation "
                                                                        "(release_gate's long-ctx default)")
    ap.add_argument("--longctx-timeout", type=float, default=3600.0, help="the gm step's one-request timeout")
    ap.add_argument("--parity-sizes", default=PARITY_SIZES, help="the parity conversations' context sizes "
                                                                 "(default " + PARITY_SIZES + ")")
    ap.add_argument("--parity-convs", type=int, default=4, help="the parity workload's conversations (default 4)")
    ap.add_argument("--parity-read-tokens", type=int, default=PARITY_READ_TOKENS,
                    help="the read that arrives under 3 decoding (default 65536, the checklist's 64K+)")
    ap.add_argument("--parity-minutes", type=int, default=PARITY_MINUTES,
                    help="the soak's minutes (default 10, the checklist's)")
    ap.add_argument("--parity-baseline", default=None, metavar="FILE",
                    help="production Qwen4's recorded parity rows on the host; without it parity FAILs "
                         "(the comparison IS the gate)")
    ap.add_argument("--parity-tolerance", type=float, default=PARITY_TOLERANCE,
                    help="the match-or-beat tolerance (default 0.05, PERF-1's noise)")
    ap.add_argument("--port-base", type=int, default=PORT_BASE_DEFAULT,
                    help="the first test server's port (default 8091; the win4 band is 8091-8099)")
    ap.add_argument("--out", default=OUT_DEFAULT, help=f"where the results files land (default {OUT_DEFAULT})")
    ap.add_argument("--only", default=None, metavar="A,B",
                    help="run only these checks (a re-run after a fix; the earlier run's file keeps the rest)")
    ap.add_argument("--dry-run", action="store_true", help="print the host's check scripts, run nothing")
    a = ap.parse_args(argv)

    if a.table:
        if a.host:
            ap.error("--table takes no host")
        print(table_text(load_results(Path(a.out))))
        return 0
    if not a.host:
        ap.error("give <host> (or --table)")
    if a.host not in HOSTS:
        print(f"unknown host {a.host!r}: the NemoChonk harness runs on " + ", ".join(HOSTS))
        return 2
    beta = a.beta.rstrip("/") or "/"
    if beta == RG.PRODUCTION or Path(beta).name == "saguaro":
        print(f"refused: {a.beta} is the production install - the harness only ever touches the beta install "
              f"({RG.BETA_DEFAULT}) and its own ports")
        return 2
    a.beta = beta
    if not a.config:
        # every check except g3 runs against --config (g3's layouts name their own); without it those
        # scripts' _config_pick falls back to the beta's most-recently-used config - another family's at
        # best - and records its verdicts under nemochonk.  Only --only g3 may run config-less.
        want = {x.strip() for x in str(a.only or "").split(",") if x.strip()}
        if not want or want - {"g3"}:
            ap.error("the harness needs --config (the family's run config on the host): g2/g4/gm/parity run "
                     "against it, and without it they fall back to the beta's most-recently-used config "
                     "(release_gate's pick), which could name another family's - only --only g3 runs without "
                     "one (its --g3-layouts name their own configs)")
    try:
        checks = checks_for(a.host, a)
    except ValueError as e:
        print(str(e))
        return 2
    if a.dry_run:
        print(f"the NemoChonk harness on {a.host} ({RG.HOSTS[a.host]['desc']}): beta {a.beta}, config "
              f"{a.config or '(per layout)'}")
        print("the card protocol: every model check claims the cards (a \"CLAIM "
              f"{claim_tag(a.host)}: ...\" line in the host's {RG.STATUS_FILE}, removed by the script's "
              "trap), holds the host's agents, stops production once its own /metrics says nothing is in "
              "flight and ALWAYS restores it.  The timing checks (g3, parity) are refused unless the host's "
              "rules are met: no other run's CLAIM line, clocks locked on mangonel's 4x T4, GPU 1 idle on "
              "Paul's box.")
        for c in checks:
            print(f"\n--- {c['name']} ---   (ssh {a.host} {' '.join(RG.remote_shell(a.host))})"
                  + ("   [TIMING - guarded]" if c["timing"] else ""))
            print((c["notrun"] and f"NOT-RUN: {c['notrun']}") or c["script"].rstrip("\n"))
        return 0
    rc, doc = run_host(a.host, a, Path(a.out))
    print(f"\nthe NemoChonk harness on {a.host}: {doc['verdict']} - results: {results_path(Path(a.out), a.host)}")
    return rc


if __name__ == "__main__":
    sys.exit(main())