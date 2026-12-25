#!/usr/bin/env python3
"""tools/gate/run.py - PLAN-p0-gate-run (PLAN-migration P0 item 2, ARCH 15.1, BLD-2/3, PERF-8, D-028): the one
entry for every card gate - `tools/gate/run.py --gate <G> --host <h> --config <cfg> [--arms a,b]` - built on
tools/card_tests/cardrun.py the way ARCH 15.1's table names (the test copy, its own log, the sessions, the port;
cardrun refuses writes into the install).

P0 lands GS, the stamp gate (ARCH 14.1/15.1): the refusals run BEFORE any measurement, so a card number can never
come from a build that is not clean or not of this tree, a config the gate must never run (Turbo), or a box whose
cards another run claims or whose clocks move under the measurement:

  1. the clean-build marker and the build stamp (PERF-8, D-028, BLD-2/3): the build is not from a clean build
     dir when `<BUILD>/<target>.clean` - the file the stock build (saguaro.py) writes after a build from a clean
     build dir (`ninja -t clean <target>` or a fresh dir), holding the stamp of `<BUILD>/<target>.stamp`, that any
     incremental build deletes - is missing, disagrees with the stamp record, or the record is not the
     checked-out tree's (tools/build_stamp.verdict - the one decision --update makes; target = the config exe's
     CMake target, BUILD = the install's build folder holding the record).  The check binds only the gates that
     report numbers - GS (the stamp gate itself), G2 (the KL numbers) and G3 (the speed/timing numbers); G0/G1's
     equality and identity verdicts and G4/GM's behaviour steps run with the check listed as "not a timing gate"
     in the result JSON (PLAN gate-run-preflight item 2).  The result's tree_stamp is the checkout's git tree.
  2. the config (VER-4): a config with Turbo on - the release gate never runs a Turbo config.  (force_config is
     withdrawn - Ken 12-17, p3-force UPDATE 1, D-041: over-allocation is reported, never forced; the gate has no
     force_config handling any more.)  When the caller names the RUNNING engine's /health (gs_checks' health,
     or --health-json FILE on the command line - p3-force N2: without a seam the check never ran),
     the gate never tests an unguaranteed setup: /health's overallocated / pin_failed are the engine's own
     (overallocated_health_refusal) - a config edited after the load leaves the engine over-allocated and the
     file check cannot see it.
  3. the GPU claim (the card protocol, PERF-8): no CLAIM line for THIS run in the host's card log
     (/tmp/gpu-status - the file tools/release_gate.py, tools/ik2/claim.sh and tools/ik2/bench.py use): the run
     must have claimed the cards it is about to measure on.
   4. the clock lock (PERF-6): clocks not locked on a multi-card NVIDIA host - an unpinned multi-card measurement
      is void (mortar's 9070 XT is the noted exception: measured unlocked, noted per row).  PLAN
      gs-clock-under-load: the check reads the LOCK itself, not the live SM clock - under a production's load a
      locked card's live clock sags below the pin (mangonel's 70 W T4s read 930-1470 MHz while serving, 12-22),
      so a busy host's live reading cannot vouch for the lock and p3_exit's gs check (wrap="claim": no production
      stop) refused on every busy box.  The first reading is the driver's own lock report - `nvidia-smi -q -d
      CLOCK` (read-only; clocks_lock_state reads the "Locked Clocks" / "Applications Clocks" / "Clocks Event
      Reasons" / "Clock Policy" lines, the shapes the plan names); what mangonel's 620.70.06 driver reports for
      a locked card was checked 12-22 (read-only): Applications Clocks is deprecated there, no "Locked" section
      exists and the applications-clocks event reason is the -ac setting's, not `nvidia-smi -lgc`'s - so on that
      driver the lock reading is unknown and the check falls to the second reading: `llm-gpu-clocks status`'s
      per-card CSV ("0, 1590 MHz, 42.51 W, 44.50" - card, SM clock, power, temperature; the helper pins with
      `nvidia-smi -lgc 1590,1590` and unlocked idle T4s read 300-585 MHz - mangonel-g4.out, 12-18), which vouches
      only when EVERY card reads the pinned SM clock (the plan: the live-clock reading is the fallback for when
      idle - an idle locked card reads the pin, an unlocked one 300-585).  The pin comes from
      SAGUARO_CLOCK_PIN_MHZ or the per-host table HOST_CLOCK_PINS, never hard-coded in the check; anything else
      is unknown, and unknown refuses.

P1 folds G0-G4 under this entry (PLAN-migration P1 item 14, ARCH 15.1): each gate is a module beside this one
(tools/gate/g0.py ... g4.py) with its inputs, its pass rule (a pure function over recorded sample results) and
its machine-readable result; the GS checks above run BEFORE any of them measures (ARCH 15.1's all-gates row).

P2 (PLAN-p2-mac-gate, PLAN-migration P2 item 10: "the Mac in the gate set for QFN from this phase") adds the
host table below: HOSTS carries the `mac` entry - what the Mac's gate run is (the QFN Metal engine, IQ3_XXS, the
production config shape 2 x 512K at parallel 2), how the manager hands it to the Mac session (the Mac runs the
entry locally and posts the result file back; no ssh - docs/RELEASE-CHECKS.md: "The Mac runs its own gate
locally: unchanged"), which gate rows apply on Metal and which are N/A with the reason (run_gate refuses an N/A
row on the host whose entry says so, naming the reason), and the pass bars.  DATA ONLY - nothing in the table
runs; the card boxes' own facts stay where the card harness keeps them.
The gate modules CALL the tools that measure today (p40_repeatability.py + its report, ds4_w4a8_kl.sh /
p100_kl.py, maya_golden.bench_command over maya_bench's interleaved --compare, the card_tests behaviour scripts)
- nothing is copied, nothing they measure changes.  GM's steps are tools/release_gate.py's until P0 item 3 wires
them here; the entry names every gate and refuses the one that is not yet in.

PLAN-bench-hold-unloaded adds the optional --hold-unloaded URL,MODEL,KEYFILE: before the measurement the gate
POSTs the fronting llama-swap's unload for MODEL (the API key read from KEYFILE, sent as the x-api-key header
FROM THE FILE - never on a command line, never in a log) and takes the card hold (PLAN card-hold,
tools/card_hold.py): while the measurement runs, production's starts on the box refuse at once, so the
front cannot load the model into it.  At the end one read of URL/running: the model there (a production that
does not read the hold) marks the run "disturbed" in the result JSON (hold_unloaded.events carries the time) so
the verdict can drop or flag it; nothing is reloaded (the caller does that).  tools/gate/hold_unloaded.py is the mechanism; 12-20: a client
request reloaded production Qwen4 on mangonel two minutes into a Q6_K A/B and every run then failed.

PLAN-settings-quality-page-2 item 2 adds the optional --record PATH (with --record-setting KEY and
--record-value VALUE): after a measuring gate's result JSON is written, this run's row goes into the
measurements table the app's "Speed and accuracy" page reads (data/setting-measurements.json) through the
ONE writer tools/setting_measurements.py's append_row - the gate's own numbers (G2's judge-mode kl_mean and
floor_mean, G3's compare rows' percentages), the tree stamp as the commit, the result JSON as the source.
Nothing is typed into a number; the setting, the value and the card class are the operator's, because only
the operator knows which setting this arm measures.

Nothing here starts a server or runs a card in the tool itself: GS is the checks (its "measurement" is the
verification), the clock-lock check only READS the clock state - the driver's lock report (`nvidia-smi -q -d
CLOCK`) first, `llm-gpu-clocks status`'s live-clock CSV as the fallback (PLAN gs-clock-under-load) - and the
gate modules' card runs go through an injectable runner - the real-host runs of G0-G4 are the manager's (this
run's REPORT lists them; the CPU tests judge recorded sample results and never touch a card).

    tools/gate/run.py --gate GS --host mangonel --config saguaro-qwen4-....json
    tools/gate/run.py --gate G1 --host p40 --config <cfg> [--engine qfn]     # P1: every gate, one entry
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))     # the gate modules beside this one (g0 ... g4)
sys.path.insert(0, str(ROOT / "tools" / "card_tests"))
import cardrun as CR  # noqa: E402  (the helper every card check shares: family_of, verdict; ARCH 15.1's base)
sys.path.insert(0, str(ROOT / "tools"))
import build_stamp as BS  # noqa: E402  (the stamp record, the clean marker and --update's verdict: one source)
import g0 as G0MOD  # noqa: E402  (P1: the gate modules - inputs, pass rule, measurement call; PLAN item 1)
import g1 as G1MOD  # noqa: E402
import g2 as G2MOD  # noqa: E402
import g3 as G3MOD  # noqa: E402
import g4 as G4MOD  # noqa: E402
import hold_unloaded as HOLD  # noqa: E402  (PLAN-bench-hold-unloaded: --hold-unloaded's mechanism)
import setting_measurements as SM  # noqa: E402  (PLAN-settings-quality-page-2 item 2: the measurements
#  table's schema and its one writer - --record appends this gate run's row through it)

STATUS_FILE = "/tmp/gpu-status"        # the host's card log: one CLAIM line per run (tools/release_gate.py:203)
CLOCK_CMD_DEFAULT = "sudo -n llm-gpu-clocks"   # (tools/ik2/bench.py's SAGUARO_CLOCK_CMD convention)

# Every card gate of ARCH 15.1's table.  P0 landed GS; P1 (PLAN-migration item 14) folds G0-G4 in as the modules
# above - each with its inputs, its pure pass rule and its measurement call.  GM's steps are tools/release_gate.py's
# until P0 item 3 wires them here; the entry still names it and refuses it with the pointer.
GATES = ("GS", "G0", "G1", "G2", "G3", "G4", "GM")
GATE_MODULES = {"G0": G0MOD, "G1": G1MOD, "G2": G2MOD, "G3": G3MOD, "G4": G4MOD}
PENDING_WHY = {
    "GM": "the GM steps are tools/release_gate.py's until P0 item 3 wires them here",
}

# The clean-build check binds only the gates that report numbers (PERF-8: a number only from a known build):
# GS - the stamp gate itself, the check being its purpose - G2 (the KL numbers) and G3 (the speed/timing
# numbers).  G0/G1 judge byte-equality and greedy identity, and G4/GM's steps are behaviour (a step's exit code
# is its verdict): those run with the check listed as "not a timing gate" in the result JSON - a behaviour gate's
# verdict is not a number (PLAN gate-run-preflight item 2).  Do not fake a marker to pass the bound gates.
TIMING_GATES = ("GS", "G2", "G3")
NOT_A_TIMING_GATE = ("not a timing gate - the clean-build check binds only the gates that report numbers "
                     "(GS, G2, G3; PERF-8): this gate's verdict is not a number, so it runs without the "
                     "clean-build marker")

# The known card boxes and what each one's cards are (bench/card-138/ports.py's HOSTS, the same facts): the
# clock-lock check needs the vendor (NVIDIA only - PERF-6) and, when the config names no cards, the card count.
# Every box the vendor table knows must have a card count too (N3/REVIEW-RESULT): a box missing from HOST_CARDS
# would fall to the "host is unknown" note though its vendor is known - paul is the single P40 ("idle only").
HOST_VENDORS = {"mangonel": "nvidia", "p40": "nvidia", "paul": "nvidia", "mortar": "amd", "mac": "apple"}
HOST_CARDS = {"mangonel": 4, "p40": 1, "paul": 1, "mortar": 1, "mac": 1}

# The SM clock each card box's cards are pinned to, in MHz - what the clock check's readings vouch against:
# the driver's lock report's locked clock (`nvidia-smi -q -d CLOCK`'s Locked / Applications Clocks sections,
# PLAN gs-clock-under-load) and, as the fallback, `llm-gpu-clocks status`'s per-card CSV ("0, 1590 MHz, 42.51 W,
# 44.50" - card, SM clock, power, temperature) on EVERY card (the helper /usr/local/sbin/llm-gpu-clocks pins with
# `nvidia-smi -lgc 1590,1590`; the T4s' pinned SM clock is 1590, unlocked idle T4s read 300-585 MHz).  The pin
# comes from SAGUARO_CLOCK_PIN_MHZ (tools/ik2/bench.py's SAGUARO_CLOCK_CMD convention's sibling) when set, else
# from this table - never hard-coded in the check itself (PLAN gate-run-preflight item 1).  A box the table does
# not name and the env does not pin is unknown, and unknown refuses on a multi-card NVIDIA host.
HOST_CLOCK_PINS = {"mangonel": 1590}
CLOCK_PIN_ENV = "SAGUARO_CLOCK_PIN_MHZ"

# A clock reading's MHz value (gate-run-preflight N1): digits with an optional single decimal point.  The old
# `[\d.]+` also matched "1.2.3", and float() then raised an uncaught ValueError - a traceback instead of the
# unknown verdict a malformed answer deserves.
CLOCK_MHZ_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*mhz$", re.IGNORECASE)

# The driver's own lock reading (PLAN gs-clock-under-load): `nvidia-smi -q -d CLOCK`, read-only - a -q query
# needs no root and locks or unlocks nothing.  SAGUARO_CLOCK_LOCK_CMD (the SAGUARO_CLOCK_CMD convention's
# sibling) names another command on a box whose driver answers the lock differently; the answer is parsed by
# clocks_lock_state, which reads the "Locked Clocks" / "Applications Clocks" / "Clocks Event Reasons" /
# "Clock Policy" lines (the shapes the plan names) and vouches for nothing on a driver that reports no lock
# state - mangonel's 620.70.06, checked 12-22 read-only: Applications Clocks deprecated, no Locked section,
# the applications-clocks event reason the -ac setting's and not `-lgc`'s.  Unknown there falls to the
# live-clock fallback (clocks_state), never refuses on its own.
CLOCK_LOCK_CMD_DEFAULT = "nvidia-smi -q -d CLOCK"
CLOCK_LOCK_CMD_ENV = "SAGUARO_CLOCK_LOCK_CMD"

# ------------------------------------------------------------------------------------------------ the host entries
# The gate host table (PLAN-p2-mac-gate, PLAN-migration P2 item 10 + its hosts row: "the Mac (QFN Metal, gated
# with QFN from P2, ARCH 17.1)"): what each host's gate run carries, as DATA - nothing here runs (the
# bench/card-138/ports.py pattern: the strings are what the manager reads and what run_gate checks its refusals
# against).  The card boxes' own facts (their claims, ports, production protocol) live where the card harness
# keeps them (bench/card-138/ports.py's HOSTS, tools/release_gate.py, docs/RELEASE-CHECKS.md); this table is what
# the ENTRY needs to hand a host its run - and from P2 the Mac is in QFN's gate set: the manager hands the gate
# to the Mac session, the Mac runs it locally and posts the result file back (no ssh - the manager never reaches
# into the Mac).  run_gate reads an entry's gates row and refuses a gate the entry says is N/A on that host, with
# the entry's reason; the rest is for the manager and the Mac session to read.
HOSTS = {
    "mac": {
        "vendor": "apple",
        "box": "Apple M2 Max, 32 GB unified memory (Metal; the one Apple device is the box's single 'card')",
        # what the Mac's gate run is: the QFN Metal engine on the production config shape this plan names
        "what": {
            "engine": "qfn",                        # QFN's Metal engine - the same saguaro-qfn the setup builds
            "engine_path": "engines/qfn/metal",
            "exe": "build-metal/qfn/saguaro-qfn",
            "backend": "metal",
            "model": "Qwen4-35B-A3B",
            "quant": "UD-IQ3_XXS",                  # every expert resident on 32 GB; pictures on (vision-qfn +
                                                    # mmproj); MTP drafting (--mtp, the model file's MTP block)
            "config": {
                "max_context": 524288,              # 512K per conversation
                "parallel": 2,                      # the setup's default "answers at once" (docs/METAL.md)
                "guarantee": "2 x 512K",            # the production shape: G = 2 conversations x 512K guaranteed
                "note": "the shape this plan names (PLAN-p2-mac-gate).  DECISIONS-ken-p3 Q15 has the manager "
                        "check the Mac's live config first (2 x 1M was asked 12-16), so the live config decides "
                        "what a run names - the entry's shape is the plan's, not a measurement of the box",
            },
        },
        # how the manager hands the gate to the Mac session: local run, result posted back, no ssh
        "handoff": {
            "ssh": False,
            "how": "the manager hands the gate command and the config to the Mac session; the Mac runs "
                   "tools/gate/run.py locally on its own box - the box's own card log (/tmp/gpu-status) carries "
                   "the run's CLAIM line, as on every host - and posts the result file back to the manager",
            "result": "the result JSON the run writes under --out (the entry's default scratch/gate): "
                      "gate-<GATE>-mac-<config-sha256-16>.json - that file is what the Mac session posts; the "
                      "manager reads it and never the box",
        },
        # which gate rows apply on Metal, and which are N/A with the reason (run_gate refuses an "na" row on
        # this host, quoting the reason).  Every row of GATES carries a verdict; nothing is left unlisted.
        "gates": {
            "GS": ("applies", "every card gate, from P0 (PLAN's gates row, ARCH 15.1); on the Mac the clock-lock "
                             "check skips with its note - one Apple device, not a multi-card NVIDIA host"),
            "G0": ("na", "the eq-compare method names the CUDA build's sections (.text/.rodata/.nv_fatbin) and "
                         "cuobjdump's kernel list (tools/gate/g0.py); a Metal build is Mach-O with MSL compiled "
                         "at run time - it has neither; pure moves are gated with G0 on the CUDA host"),
            "G1": ("applies", "the Mac is gated with QFN from P2 (PLAN's hosts row, ARCH 17.1): E0's rule - same "
                              "binary + config + placement + batch shape -> identical tokens - is the engine's "
                              "own and does not depend on the backend; the fixed prompt set runs on the Mac's "
                              "production config (the picture prompt via vision-qfn, the batch shape at "
                              "parallel 2), and from P2 the ledger's per-card table is equal too (the Metal "
                              "backend lands under metal_compat, P2 item 1)"),
            "G2": ("na", "the row applies to E1 engines, HIP QFN and any math change; QFN on Metal is none of "
                         "those - the Metal engine is judged by its own parity suite "
                         "(engines/qfn/metal/tests: expert_parity, prompt_parity, sample_parity, token_chain); a "
                         "math change anywhere re-instates the row (its own clause)"),
            "G3": ("applies", "anything that can move speed (PERF-1); the Mac's PERF-3 row is the M2 Max row "
                              "(SPEC's PERF-3 table; docs/SPEEDS.md's M2 Max figures)"),
            "G4": ("applies", "the behaviour steps run on the Mac's production config: save->restart->restore "
                              "(the Mac's disk-save path for snapshots over a 16th of the RAM), exit within "
                              "budget, 1M smoke (Qwen4's native 1M, elastic YaRN), pictures (vision-qfn), "
                              "drafting (MTP), give-way to apps (the macOS memory-pressure path, "
                              "SAGUARO_METAL_PRESSURE), ranks (from P5), Turbo per chat (from P6); "
                              "mortar-pressure is the 9070 XT's step, not the Mac's"),
            "GM": ("applies", "every phase (VER-4, PLAN's GM row): 200K + the configured max_context + restores "
                              "+ two long at once (the production shape's parallel 2) + the impossible config "
                              "rejected; the 1M conversation restores from the per-release saved file "
                              "(<beta>/longctx-session-qfn, tools/qwen4/prepare_long_session.py built it once "
                              "per release per host); reconcile from task_vm_info.phys_footprint - unified "
                              "memory, never RSS + Metal (MEM-3)"),
        },
        # the pass bars of the rows that apply (the pure rules live in the gate modules; these are what they
        # judge against on this host)
        "bars": {
            "GS": "every check passes: this tree's stamp, the clean-build marker, an ungated config, the claim, "
                  "the clock note",
            "G1": "every (arm, prompt) cell identical across its runs and the fixed prompt set covered "
                  "(tools/gate/g1.py's rule); from P2 the ledger's per-card table equal",
            "G3": "no arm slower than the baseline beyond same-build noise - PERF-1's ~3-5 %, read as 5 % "
                  "(tools/gate/g3.py's tolerance); against the previous release on the same box, clean stamped "
                  "builds only (PERF-8); reference row: docs/SPEEDS.md's M2 Max UD-IQ3_XXS figures (62.0 tok/s "
                  "lone, 64.5 total two at once, 619/635 tok/s 2K/8K read - v1.3.2, re-measure clean)",
            "G4": "every step's exit code 0, or 77 = SKIP for a step that does not apply (tools/gate/g4.py's rule)",
            "GM": "no refusal, no truncation, the impossible config rejected (VER-4); reconcile within 64 MiB "
                  "per card and 256 MiB host - the gate FAILS above on the Mac (P2's exit: Linux and the Mac "
                  "fail, only Windows warns)",
        },
        "ci": "the Metal build is in CI on every commit (.github/workflows/macos.yml: the qfn-metal job builds "
              "and links engines/qfn with -DSAGUARO_BACKEND=metal, the metal job runs maya-metal's tests) - not "
              "a Mac-session run",
    },
}


def host_entry(host: str) -> dict | None:
    """The gate host table's entry for `host`, or None when the table has none (the card boxes' facts live in
    the card harness - bench/card-138/ports.py's HOSTS and docs/RELEASE-CHECKS.md).  run_gate reads an entry's
    gates row to refuse a gate the entry says is N/A on that host; nothing else here runs."""
    return HOSTS.get(host)


# ------------------------------------------------------------------------------------------------ the tree stamp
def tree_stamp(root: Path = ROOT) -> str:
    """The checked-out tree's git-tree hash: the result JSON's tree_stamp (which checkout the gate ran from).
    Whether the BINARY is this tree's is the build stamp's answer, not this hash's: clean_build_refusal reads the
    build's record and recomputes the stamp from the tree with tools/build_stamp.verdict (D-029/D-037)."""
    p = subprocess.run(["git", "rev-parse", "HEAD^{tree}"], cwd=str(root),
                       capture_output=True, text=True, timeout=30)
    if p.returncode != 0:
        raise RuntimeError(f"git rev-parse HEAD^{{tree}} failed (rc {p.returncode}): {p.stderr.strip()[:200]}")
    return p.stdout.strip()


# ------------------------------------------------------------------------------------------------ the checks
# Every check answers "" when it passes, or the reason it refuses.  Each refusal names the fix (PLAN item 3).

def engine_of(cfg: dict, override: str | None = None) -> str:
    """The engine's name in the result JSON and the gate modules: --engine when the caller names one (P1's
    --gate G0|...|G4 [--engine ...]), else the config's family, the way cardrun.family_of reads a card box's
    config.  The build-dir files are named by the exe's build-stamp TARGET instead (clean_build_refusal)."""
    return override or CR.family_of(cfg)


def config_hash(cfg_path: Path) -> str:
    """The config's fingerprint for the result JSON (ARCH 15.1: the result carries the config hash)."""
    return hashlib.sha256(Path(cfg_path).read_bytes()).hexdigest()[:16]


def cfg_target(cfg: dict) -> str | None:
    """The config engine's build-stamp target (saguaro-qfn, maya-ds4, ...), or None."""
    exe = str(CR.test_exe(cfg) or cfg.get("exe") or "")
    return BS.target_for_program(Path(exe).name) if exe else None


def stamp_build_dir(build_dir: Path, target: str) -> Path:
    """The install's BUILD folder for `target`: where the stock build writes <target>.stamp and <target>.clean
    (saguaro.py's BUILD - build/, build-hip/, build-metal/, build-sycl/).  build_dir is the exe's folder (or
    --build-dir): BUILD itself for the top project's engines, BUILD/qfn for saguaro-qfn - the folder holding
    the record wins (tools/build_stamp.stamp_record_for's own two places), else qfn/'s parent, else build_dir."""
    build_dir = Path(build_dir)
    for d in (build_dir, build_dir.parent):
        if (d / f"{target}.stamp").is_file() or BS.clean_marker_path(d, target).is_file():
            return d
    return build_dir.parent if build_dir.name == "qfn" else build_dir


def clean_build_refusal(cfg: dict, build_dir: Path, engine: str | None = None, root: Path | None = None) -> str:
    """PERF-8 / D-028 / BLD-2-3: the clean-build marker (`<BUILD>/<target>.clean`, which saguaro.py's build writes
    after a build from a clean build dir and any incremental build deletes) present, holding the stamp of the
    build's record (`<BUILD>/<target>.stamp`, tools/build_stamp's JSON record), and that record this tree's - the
    stamp recomputed from `root` (the checkout) with the record's own options, tools/build_stamp.verdict, the one
    decision --update makes.  A missing marker, a missing record, the two disagreeing, or a record of a different
    tree all refuse: the build is not from a clean build dir of this tree.  engine: only for the words."""
    root = Path(root) if root is not None else ROOT
    target = cfg_target(cfg)
    if target is None or target not in BS.ENGINE_STAMP_INPUTS:
        return (f"the config's engine ({cfg.get('exe') or 'none'}) is not one this version's build stamps - the gate cannot "
                f"show which tree built it; fix: gate a config whose engine the stock build compiles "
                f"(tools/build_stamp.py's PROGRAM_TARGETS)")
    bdir = stamp_build_dir(build_dir, target)
    marker = BS.clean_marker_path(bdir, target)
    stamp_file = bdir / f"{target}.stamp"
    marker_stamp = BS.read_clean_marker(bdir, target)
    if marker_stamp is None:
        return (f"the build is not from a clean build dir: {marker} is missing - the clean build writes it "
                f"(after `ninja -t clean` or in a fresh dir) and any incremental build deletes it; fix: rebuild "
                f"from a clean build dir so the marker is written (`saguaro.py --setup --rebuild`, or `--update` "
                f"on a tree change; BLD-3/PERF-8)")
    rec = BS.read_stamp(stamp_file)
    if rec is None:
        return (f"the clean-build marker {marker} is there but {stamp_file} is not (or is not a stamp record) - "
                f"the build never recorded which tree built it; fix: rebuild from a clean build dir with the "
                f"stamp step (BLD-2)")
    stamp = str(rec.get("stamp"))
    if marker_stamp != stamp:
        return (f"the clean marker's stamp ({marker_stamp[:12]}) is not the build's stamp ({stamp[:12]}) - the "
                f"marker and the build disagree; fix: rebuild from a clean build dir (BLD-3)")
    verdict, expected = BS.verdict(root, target, rec)
    if verdict != "current":
        return (f"the binary was built from tree stamp {stamp[:12]}, the checked-out tree's is "
                f"{(expected or '?')[:12]} - a mismatching build's numbers are void (PERF-8); fix: rebuild from "
                f"this tree (`--update` rebuilds from a clean build dir on any tree change, D-029/D-037)")
    return ""


def config_refusal(cfg: dict) -> str:
    """VER-4: the gate never runs a Turbo config.  Turbo on is the config's "turbo" note
    (serve/models.py's turbo_on: a dict is on).  force_config is withdrawn (Ken 12-17, p3-force UPDATE 1,
    D-041: over-allocation is reported, never forced) - the gate has no force_config handling: a config that
    still names it is the settings code's warning-and-ignore case (settings_file.hpp, tools/settings_schema.py),
    not the gate's.  A config edited AFTER a load is the running engine's story, not the file's - that is
    overallocated_health_refusal's."""
    if isinstance(cfg.get("turbo"), dict):
        return ("the config has Turbo on (its \"turbo\" note) - the gate never runs Turbo (VER-4); fix: switch "
                "Turbo off for the model (serve/models.py's turbo_disable) before gating")
    return ""


def overallocated_health_refusal(health) -> str:
    """VER-4 / p3-force UPDATE 1 (Ken 12-17, D-041): the gate never tests an unguaranteed setup - read from
    the RUNNING engine's /health, not the config file: a config edited after the load leaves the engine
    over-allocated (or with a failed dedicated pin) and the file check cannot see it (serve/server.py's /health
    carries overallocated: true / pin_failed: true from the engine's INFO facts).  `health` is the parsed /health
    JSON body, or None when nothing is running (the check then does not run - the config check covers the file)."""
    if not isinstance(health, dict):
        return ""
    if health.get("overallocated"):
        return ("the running engine's /health says overallocated: true - the load ran an over-allocated plan "
                "and the gate never tests an unguaranteed setup (VER-4, p3-force UPDATE 1): the config was "
                "likely edited after the load, so the file check above cannot see it; fix: stop the engine, "
                "lower --max-context, the conversations at once (full_context_conversations / parallel) or the "
                "caps to make the guarantee real, and start it again before gating")
    if health.get("pin_failed"):
        return ("the running engine's /health says pin_failed: true - a dedicated pin failed at load and the "
                "gate never tests an unguaranteed setup (VER-4, p3-force UPDATE 1; D-020: the load continues "
                "shared): fix: prepare the OS for the dedicated promise (LimitMEMLOCK=infinity on Linux, the "
                "lock-pages privilege on Windows, iogpu.wired_limit_mb on the Mac - D-020) or run memory_mode "
                "shared, and start the engine again before gating")
    return ""


def claim_refusal(status_path: Path, tag: str) -> str:
    """The card protocol (PERF-8's harness clause, tools/ik2/claim.sh's pattern, release_gate.py's claim block):
    this run's CLAIM line is in the host's card log - one "CLAIM <tag> ..." line naming THIS run, written before
    the run and removed after.  A CLAIM of another run is not this run's claim: the cards may be free, but the
    gate may not measure on a box it has not claimed.  The tag must be a whole token of the line (N5/REVIEW-
    RESULT): "CLAIM gate-GS-mangonel-extra: ..." does not stand in for this run's "gate-GS-mangonel"."""
    try:
        text = Path(status_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    pat = re.compile(r"CLAIM\s+" + re.escape(tag) + r"(?=$|[\s:])")
    for line in text.splitlines():
        if pat.match(line):
            return ""
    return (f"no GPU CLAIM line for this run ({tag}) in {status_path} - the run has not claimed the cards it "
            f"measures on; fix: claim them first (one \"CLAIM {tag}: <note> <date>\" line - the tag reads "
            f"gate-<G>-<host>, the tools/ik2/claim.sh pattern) and remove the line after the run")


def gpu_count(cfg: dict) -> int | None:
    """How many cards the config names: its "gpu" list, else --gpus N (the two spellings the setup writes)."""
    g = cfg.get("gpu")
    if isinstance(g, list) and g:
        return len(g)
    args = [str(a) for a in (cfg.get("args") or [])]
    for i, a in enumerate(args):
        if a == "--gpus" and i + 1 < len(args):
            try:
                return int(args[i + 1])
            except ValueError:
                return None
        if a.startswith("--gpus="):
            try:
                return int(a.split("=", 1)[1])
            except ValueError:
                return None
    return None


def vendor_of(cfg: dict, host: str) -> str | None:
    """"nvidia", "amd" or "apple" (or None when nothing says): the known boxes first, then the config's own env
    (CUDA_* is an NVIDIA box's, HSA_/ROCR_/HIP_ an AMD one's - bench/card-138/ports.py's HOSTS facts)."""
    if host in HOST_VENDORS:
        return HOST_VENDORS[host]
    env = cfg.get("env") or {}
    if any(str(k).startswith("CUDA_") for k in env):
        return "nvidia"
    if any(str(k).startswith(p) for k in env for p in ("HSA_", "ROCR_", "HIP_")):
        return "amd"
    return None


def clock_pin(host: str) -> float | None:
    """The SM clock this host's cards are pinned to, in MHz: SAGUARO_CLOCK_PIN_MHZ when it names one (a
    malformed value is unknown, not a silent fall-through), else the per-host table HOST_CLOCK_PINS; None when
    neither says.  The clock check never hard-codes a pin (PLAN gate-run-preflight item 1)."""
    env = os.environ.get(CLOCK_PIN_ENV)
    if env is not None and str(env).strip() != "":
        try:
            return float(str(env).strip())
        except ValueError:
            return None
    return HOST_CLOCK_PINS.get(host)


def clocks_state(rc, output: str, pin_mhz: float | None = None):
    """True / False / None (unknown) from `llm-gpu-clocks status`'s answer - the LIVE SM clock's CSV, and since
    PLAN gs-clock-under-load the clock check's fallback reading (the driver's own lock report, clocks_lock_state,
    answers first: the live clock sags below the pin under a load even on a locked card).  The tool prints
    per-card CSV - "0, 1590 MHz, 42.51 W, 44.50" (card index, SM clock, power, temperature; the helper pins with
    `nvidia-smi -lgc 1590,1590`, unlocked idle T4s read 300-585 MHz - mangonel-g4.out, 12-18) - so LOCKED means
    the command SUCCEEDED (rc == 0 - a failed command's output cannot vouch for the lock state, and the runner's
    error path returns rc None) and EVERY card's line reads the pinned SM clock (pin_mhz:
    SAGUARO_CLOCK_PIN_MHZ or the per-host table).  An output that plainly says "unlocked"/"not locked" answers
    False; anything else - a failed command, no pin named, a line that does not parse, a card off the pin, a
    card list that reads as empty - is unknown: the gate may not call a measurement clock-locked it cannot
    read, and unknown refuses once both readings have said nothing.  (This answers REPORT-p0-gate-run.md's open
    question 1: mangonel's status prints the CSV, with no "locked" word for a word-based parser to find.)"""
    if rc != 0:
        return None
    out = (output or "").lower()
    if "unlocked" in out or "not locked" in out:
        return False
    if pin_mhz is None:
        return None
    cards = 0
    for line in (output or "").splitlines():
        line = line.strip()
        if not line:
            continue
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < 2:
            return None
        m = CLOCK_MHZ_RE.match(fields[1])
        if not m:
            return None
        if float(m.group(1)) != pin_mhz:
            return None                      # a card off the pin: not every card reads it
        cards += 1
    if cards == 0:
        return None
    return True


def clocks_runner():
    """The real clock-status runner: SAGUARO_CLOCK_CMD (tools/ik2/bench.py's convention) or
    `sudo -n llm-gpu-clocks`, with `status`.  It only READS the state - nothing here locks or unlocks."""
    cmd = (os.environ.get("SAGUARO_CLOCK_CMD") or CLOCK_CMD_DEFAULT).split()

    def run() -> tuple:
        try:
            p = subprocess.run(cmd + ["status"], capture_output=True, text=True, timeout=30)
            return p.returncode, (p.stdout or "") + (p.stderr or "")
        except (OSError, subprocess.SubprocessError) as e:
            return None, str(e)
    return run


# --------------------------------------------------------------------- PLAN gs-clock-under-load: the LOCK reading
# The live SM clock sags below the pin under a production's load even on a locked card (mangonel's 70 W T4s
# read 930-1470 MHz while serving, 12-22), so the clock check reads the LOCK itself first - the driver's own
# report - and keeps the live-clock CSV (clocks_state) as the fallback for when idle: an idle locked card reads
# the pin there, an unlocked one 300-585 MHz.  The reader is `nvidia-smi -q -d CLOCK` (read-only; no root for a
# -q query, nothing locked or unlocked here).  What a lock looks like differs by driver; the shapes read are
# the plan's, and a driver that reports none of them (mangonel's 620.70.06, checked 12-22: Applications Clocks
# "Requested functionality has been deprecated", no "Locked" section, the applications-clocks event reason the
# -ac setting's and not `-lgc`'s) answers unknown - the fallback decides, and the reading never refuses on its
# own (a busy box must not turn into a refusal because its driver is silent about the lock).

def clocks_lock_state(rc, output: str, pin_mhz: float | None = None, cards: int | None = None):
    """True / False / None (unknown) from the driver's own lock reading - `nvidia-smi -q -d CLOCK`'s per-GPU
    text (PLAN gs-clock-under-load).  Per GPU block the reader looks for the plan's shapes: a "Locked Clocks"
    (or "Locked Clocks Target") section's Graphics clock, an "Applications Clocks" section's Graphics clock
    (the -ac setting, where a driver still carries it), a "Clocks Event Reasons" section's "Applications
    Clocks Setting : Active", and a "Clock Policy" line that says locked.  A block whose lock reads the pin
    vouches for that card; a lock reading off the pin contradicts; "Requested functionality has been
    deprecated", N/A and an INACTIVE event reason vouch for nothing either way - the event reason tracks the
    -ac setting, and the boxes' lock is `nvidia-smi -lgc`, which that reason cannot see (checked on
    mangonel's 620.70.06, 12-22, read-only).  Every block vouching -> True; any block contradicting -> False;
    anything else - a failed command, no pin named, no answer, fewer blocks than `cards`, a block with no
    evidence - is unknown, and unknown falls to the live-clock reading (clocks_state).  The CSV form of
    `--query-gpu=clocks_event_reasons.applications_clocks_setting` (one answer per card) is read too: every
    card "Active" vouches - fewer rows than `cards` is unknown, the -q form's own floor - and "Not Active"
    vouches for nothing (the same -ac caveat)."""
    if rc != 0 or pin_mhz is None:
        return None
    lines = (output or "").splitlines()
    vals = [ln.strip().lower() for ln in lines if ln.strip()]
    if vals and all(re.match(r"^(active|not active|no info|n/a)$", v) for v in vals):
        # the event-reason CSV form: only "Active" vouches, and "Not Active" vouches for nothing either way
        # (the reason is the -ac setting's, not -lgc's) - unknown, the fallback decides
        if cards is not None and len(vals) < cards:
            return None                           # fewer rows than cards: it cannot vouch for every card
        return True if all(v == "active" for v in vals) else None
    if not vals:
        return None
    blocks, cur = [], None
    for ln in lines:
        if re.match(r"^GPU\b", ln):
            cur = []
            blocks.append(cur)
        elif cur is not None:
            cur.append(ln)
    if not blocks:
        blocks = [lines]                      # no per-GPU headers: the whole answer is one block
    if cards is not None and len(blocks) < cards:
        return None                           # fewer blocks than cards: it cannot vouch for every card
    for block in blocks:
        state = _lock_block_state(block, pin_mhz)
        if state is False:
            return False
        if state is not True:
            return None                       # a block with no evidence: the reading cannot vouch for every card
    return True


def _lock_block_state(block: list, pin_mhz: float) -> bool | None:
    """One GPU block's lock state from its `nvidia-smi -q` text: True (a lock at the pin vouches), False (a
    lock off the pin contradicts), None (nothing in the block says).  Lines are the block's own: a line with
    a colon is "key : value", a line without one names the section that follows (nvidia-smi -q's shape:
    section headers bare, keys indented under them)."""
    secs: dict = {}
    section = ""
    for ln in block:
        s = ln.strip()
        if not s:
            continue
        if ":" in s:
            key, _, value = s.partition(":")
            secs.setdefault(section, []).append((key.strip(), value.strip()))
        else:
            section = s
    evidence = False
    for name, kvs in secs.items():
        n = name.lower()
        if n in ("locked clocks", "locked clocks target", "applications clocks"):
            for key, value in kvs:
                if key.lower() != "graphics":
                    continue
                m = CLOCK_MHZ_RE.match(value)
                if not m:
                    break                     # deprecated / N/A: the section says nothing either way
                if float(m.group(1)) == pin_mhz:
                    evidence = True
                else:
                    return False              # locked, but off the pin: contradicts
        elif n == "clocks event reasons":
            for key, value in kvs:
                if key.lower() == "applications clocks setting":
                    # "Active" vouches; "Not Active" vouches for nothing either way - the reason tracks the
                    # -ac setting, and the boxes' lock is `nvidia-smi -lgc`, which it cannot see
                    if value.lower() == "active":
                        evidence = True
                    break
        elif n == "clock policy":
            for key, value in kvs:
                v = value.lower()
                if "unlocked" in v or "not locked" in v:
                    return False
                if "lock" in v:
                    evidence = True
    return True if evidence else None


def clocks_lock_runner():
    """The real driver lock reading's runner: SAGUARO_CLOCK_LOCK_CMD (the SAGUARO_CLOCK_CMD convention's
    sibling) or `nvidia-smi -q -d CLOCK`.  It only READS - a -q query needs no root and locks or unlocks
    nothing (PLAN gs-clock-under-load).  A missing tool or a timeout is (None, str(e)): unknown, and the
    clock check falls to the live-clock reading."""
    cmd = (os.environ.get(CLOCK_LOCK_CMD_ENV) or CLOCK_LOCK_CMD_DEFAULT).split()

    def run() -> tuple:
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            return p.returncode, (p.stdout or "") + (p.stderr or "")
        except (OSError, subprocess.SubprocessError) as e:
            return None, str(e)
    return run


def clocks_verdict(lock, live, pin_mhz: float | None = None, cards: int | None = None) -> tuple:
    """The layered clock verdict (PLAN gs-clock-under-load): -> (state, source), state True / False / None
    (unknown).  `lock` is the driver's own lock reading - (rc, output) of `nvidia-smi -q -d CLOCK`, parsed by
    clocks_lock_state - and `live` the live-clock CSV reading - (rc, output) of `llm-gpu-clocks status`,
    parsed by clocks_state; either may be None (not read).  The lock reading answers first: the live SM clock
    sags below the pin under a measurement's own load even on a locked card (the 70 W cap), so a busy host's
    live reading cannot vouch for the lock.  The live reading is the fallback for when the driver reports no
    lock state or is unreadable - at idle it vouches both ways (an idle locked card reads the pin, an
    unlocked one 300-585 MHz).  source names the reading that answered ("lock" / "live" / None)."""
    state = clocks_lock_state(*(lock or (None, "")), pin_mhz, cards)
    if state is not None:
        return state, "lock"
    state = clocks_state(*(live or (None, "")), pin_mhz)
    return state, "live"


def clocks_refusal(cfg: dict, host: str, runner=None, lock_run=None) -> tuple:
    """PERF-6: multi-card measurements are clock-locked; unpinned ones are void.  The check applies on a
    multi-card NVIDIA host (the known boxes' vendors and counts, else the config's); elsewhere it passes with a
    note (mortar's 9070 XT is measured unlocked, noted per row - PERF-6's own exception).  PLAN
    gs-clock-under-load: the LOCK is read first - the driver's own report (clocks_lock_runner, parsed by
    clocks_lock_state) - and the live SM clock is the fallback for when idle (clocks_runner's CSV, parsed by
    clocks_state): a locked card under a production's load reads below the pin, so the live reading alone
    refused every busy box.  Returns (refusal, note)."""
    vendor = vendor_of(cfg, host)
    if vendor != "nvidia":
        return "", f"the clock-lock check does not apply (host {host!r} is not NVIDIA as far as anything says)"
    n = gpu_count(cfg)
    if n is None:
        n = HOST_CARDS.get(host)
    if n is None:
        return "", "the config names no card count and the host is unknown - the clock-lock check is skipped; " \
                   "name --host or give the config its gpu list"
    if n < 2:
        return "", f"single-card ({n} card) - PERF-6's clock-lock clause is for multi-card measurements"
    pin = clock_pin(host)
    rc_l, out_l = (lock_run or clocks_lock_runner())()
    state = clocks_lock_state(rc_l, out_l, pin, cards=n)
    if state is None:
        rc, output = (runner or clocks_runner())()
        state = clocks_state(rc, output, pin)
    if state is None:
        # (gate-run-preflight N2: a malformed SAGUARO_CLOCK_PIN_MHZ is not "no pin named" - the old wording
        #  sent the reader to the wrong lever)
        env_pin = os.environ.get(CLOCK_PIN_ENV)
        if pin is not None:
            pin_words = f"locked means every card reads the pinned SM clock ({pin:g} MHz on {host!r})"
        elif env_pin is not None and str(env_pin).strip() != "":
            pin_words = (f"{CLOCK_PIN_ENV} is set but malformed ({env_pin!r} is not a number) - a malformed "
                         f"pin vouches for nothing (unknown); fix the value or unset it")
        else:
            pin_words = (f"no pinned SM clock is named for host {host!r} - {CLOCK_PIN_ENV} or a "
                         f"HOST_CLOCK_PINS row")
        return (f"the clock-lock state cannot be read on a multi-card NVIDIA host ({n} cards) - the driver's "
                f"lock reading (`{os.environ.get(CLOCK_LOCK_CMD_ENV) or CLOCK_LOCK_CMD_DEFAULT}`) and "
                f"`{(os.environ.get('SAGUARO_CLOCK_CMD') or CLOCK_CMD_DEFAULT)} status` did not together answer "
                f"a readable lock state ({pin_words}); fix: run them by hand and lock the clocks "
                f"(`{(os.environ.get('SAGUARO_CLOCK_CMD') or CLOCK_CMD_DEFAULT)} lock`) before measuring",
                "clocks: unknown")
    if not state:
        return (f"the clocks are not locked on a multi-card NVIDIA host ({n} cards) - an unpinned multi-card "
                f"measurement is void (PERF-6); fix: lock them "
                f"(`{(os.environ.get('SAGUARO_CLOCK_CMD') or CLOCK_CMD_DEFAULT)} lock`) and re-check with "
                f"`status` before measuring",
                "clocks: unlocked")
    return "", "clocks: locked"


def gs_checks(cfg: dict, host: str, *, build_dir: Path, status_path: Path | None = None,
              tree: str | None = None, clocks_run=None, gate: str = "GS", claim_tag_override: str | None = None,
              engine: str | None = None, health=None) -> tuple:
    """The GS checks, in PLAN-p0-gate-run item 2's order, before any measurement.  Returns (checks, refusals,
    notes, tree): checks is [(name, ok, detail)] for EVERY check - the detail is the refusal's words when it
    refuses, the note when it passes (--dry-run prints all of them, PLAN item 3); refusals is [(name, why)] for
    the ones that refuse - the gate stops there; notes are the passing checks' words (the result JSON records
    them); tree is the checked-out tree's stamp the checks resolved (None only when the tree stamp refused, so
    the caller records the stamp of the tree the checks actually ran against - REVIEW-RESULT F1).
    status_path None means the host's card log, STATUS_FILE (tests pass a fake).  claim_tag_override lets a
    caller that holds the cards itself (tools/release_gate.py's claim block writes "CLAIM release-gate: ...")
    name the tag its CLAIM line carries.  health is the RUNNING engine's parsed /health JSON when a server is
    up (the caller that starts one reads it and passes it): the over-allocated-engine check then runs against
    the engine's own word, not the file's (a config edited after the load - UPDATE 1).  None: the check does
    not run (the config check above covers the file)."""
    status_path = Path(status_path or STATUS_FILE)
    tag = claim_tag_override or claim_tag(host, gate)
    checks, refusals, notes = [], [], []

    def add(name: str, ok: bool, detail: str):
        checks.append((name, ok, detail))
        if ok:
            notes.append(f"{name}: {detail}")
        else:
            refusals.append((name, detail))

    if tree is None:
        try:
            tree = tree_stamp()
        except (RuntimeError, OSError, subprocess.SubprocessError) as e:
            add("tree stamp", False,
                f"the checked-out tree's stamp cannot be computed: {e} - fix: run the gate from a git checkout "
                f"(the result records which tree it ran from)")
            # N6 (REVIEW-RESULT): the remaining checks are listed as skipped (not run - the build's stamp cannot
            # be compared without the tree), so --dry-run still prints every check, PLAN item 3's contract.
            # The skip list keeps the checks' normal order (N6, p3-force review): with a health named,
            # "over-allocated engine" sits between config and gpu claim here too, not appended after the four.
            skipped = ["clean build", "config"]
            if health is not None:
                skipped.append("over-allocated engine")
            skipped += ["gpu claim", "clock lock"]
            for name in skipped:
                checks.append((name, False, f"skipped: the tree stamp cannot be computed, so {name} does not run"))
            return checks, refusals, notes, None
    add("tree stamp", True, tree[:12])
    if gate in TIMING_GATES:
        why = clean_build_refusal(cfg, build_dir, engine)
        add("clean build", not why, why or f"{clean_marker_of(cfg, build_dir)} present, stamp matches the tree")
    else:
        # PLAN gate-run-preflight item 2: the behaviour/identity gates run with the check listed as
        # "not a timing gate" in the result JSON (do not fake a marker to pass the bound gates).
        add("clean build", True, NOT_A_TIMING_GATE)
    why = config_refusal(cfg)
    add("config", not why, why or "no Turbo")
    if health is not None:
        # p3-force UPDATE 1 (Ken 12-17, D-041; VER-4): the RUNNING engine's own word - a config edited after
        # the load leaves the engine over-allocated (or pin-failed) and the file check cannot see it (the
        # server's /health carries overallocated: true / pin_failed: true).
        why = overallocated_health_refusal(health)
        add("over-allocated engine", not why,
            why or "the running engine's /health says the setup is guaranteed")
    why = claim_refusal(status_path, tag)
    add("gpu claim", not why, why or f"the {tag} line is in {status_path}")
    why, note = clocks_refusal(cfg, host, clocks_run)
    add("clock lock", not why, why or note)
    return checks, refusals, notes, tree


def claim_tag(host: str, gate: str = "GS") -> str:
    """The run's CLAIM tag: the gate's own name and host, so a CLAIM line of another run never stands in for
    this run's (the tools/ik2/claim.sh and release_gate.py lines are of THEIR runs).  A caller that holds the
    cards itself passes its own tag instead (--claim-tag)."""
    return f"gate-{gate}-{host}"


# ------------------------------------------------------------------------------------------------ the entry
def load_config(cfg_path: Path) -> dict:
    try:
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit(f"cannot read the config {cfg_path}: {e}")
    if not isinstance(cfg, dict):
        raise SystemExit(f"the config {cfg_path} is not a JSON object")
    return cfg


def resolve_build_dir(cfg: dict, override: str | None) -> Path:
    """Where the clean marker and the stamp file live: --build-dir when given; else the folder the run's exe is
    in - the TEST build when SAGUARO_TEST_EXE names one (cardrun.test_exe: the folder a card check builds into,
    where the clean build's marker is), else the config exe's own folder (bin/ on an install); else the repo's
    build/."""
    if override:
        return Path(override)
    exe = CR.test_exe(cfg) or str(cfg.get("exe") or "")
    if exe:
        p = Path(exe)
        if p.is_dir():
            return p
        if str(p.parent) not in ("", "."):
            return p.parent
    return ROOT / "build"


def command_runner(cmd, env=None, timeout=None):
    """The real runner: one command, the process's environment plus the module's own keys (CFG= and the like),
    its output captured.  The gate modules take any object with this shape - the CPU tests pass a fake and never
    start a process."""
    e = dict(os.environ)
    e.update({str(k): str(v) for k, v in (env or {}).items()})
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout, env=e)


def run_gate(gate: str, host: str, cfg_path: Path, *, out: Path | None = None, build_dir: str | None = None,
             arms: str = "", status_path: Path | None = None, tree: str | None = None,
             clocks_run=None, dry_run: bool = False, claim_tag_override: str | None = None,
             engine: str | None = None, runner=None, gate_args=None, python: str | None = None,
             health=None, hold_unloaded: str | None = None, hold_interval: float | None = None) -> tuple:
    """One card gate on one host with one config.  Returns (ok, lines): the lines are what the caller prints -
    every refusal with its fix, then the verdict.  GS runs its checks and nothing else (its measurement IS the
    verification).  G0-G4 (P1, PLAN item 1) run the SAME GS checks first - ARCH 15.1's all-gates row: the GS
    checks run before any measurement - then their module measures (or judges a recorded result) and applies its
    pure pass rule; the result JSON carries the GS checks, the rule and the measurement.  runner substitutes the
    command runner (tests pass a fake); gate_args is the parsed CLI namespace carrying the gate's own options;
    engine overrides the config's family for the engine naming.  status_path None means the host's card log,
    STATUS_FILE (tests pass a fake).  claim_tag_override lets a caller that holds the cards itself
    (release_gate.py's claim block) name the tag its CLAIM line carries.  health is the RUNNING engine's parsed
    /health JSON when a server is up (the caller that starts one reads it and passes it): the over-allocated-
    engine check then runs against the engine's own word - a config edited after the load leaves the engine
    over-allocated and the file check cannot see it (UPDATE 1, VER-4); None: the check does not run.
    hold_unloaded is the --hold-unloaded URL,MODEL,KEYFILE spec (PLAN-bench-hold-unloaded): a malformed spec or
    an unreadable KEYFILE refuses BEFORE any measurement; otherwise the card hold and the pre-unload wrap the
    measuring gates' mod.run (PLAN card-hold) and the result JSON carries hold_unloaded (disturbed + events).
    hold_interval is accepted for the old watcher's callers and unused."""
    if gate not in GATES:
        return False, [f"REFUSE: unknown gate {gate!r} - the entry knows {', '.join(GATES)} (ARCH 15.1)"]
    mod = GATE_MODULES.get(gate)
    if mod is None and gate in PENDING_WHY:
        return False, [f"REFUSE: gate {gate} is not landed yet - {PENDING_WHY[gate]}"]
    entry = host_entry(host)
    if entry:
        row = (entry.get("gates") or {}).get(gate)
        if row and row[0] == "na":
            return False, [f"REFUSE [{gate}]: the {host} host entry says {gate} is N/A on this host - {row[1]}; "
                           f"fix: run {gate} on a host its row applies to (the {host} entry's 'gates' row names "
                           f"where it runs)"]
    hold = None
    if hold_unloaded:
        try:
            spec = HOLD.parse_spec(hold_unloaded)
            hold_cfg = load_config(cfg_path)
            hold = HOLD.UnloadHold(spec, cards=HOLD.CH.cards_of_config(hold_cfg) or "all",
                                   **({"interval": hold_interval} if hold_interval is not None else {}))
        except ValueError as e:
            return False, [f"REFUSE [hold-unloaded]: {e}"]
    cfg = load_config(cfg_path)
    bdir = resolve_build_dir(cfg, build_dir)
    eng = engine or engine_of(cfg)
    checks, refusals, notes, tree = gs_checks(cfg, host, build_dir=bdir, status_path=status_path, tree=tree,
                                              clocks_run=clocks_run, gate=gate, claim_tag_override=claim_tag_override,
                                              engine=eng, health=health)
    lines = []
    if arms:
        lines.append(f"NOTE: --arms {arms} - recorded for the result JSON"
                     + ("; G4 selects its steps with --g4-only" if mod is G4MOD else ""))
    if hold is not None:
        lines.append(f"NOTE: --hold-unloaded {hold.url},{hold.model} (PLAN-bench-hold-unloaded, PLAN card-hold): "
                     f"the card hold and the pre-unload wrap the measurement - production's starts refuse while "
                     f"it runs; the key is read from {hold.keyfile} and sent as "
                     f"the {HOLD.KEY_HEADER} header from the file - never on a command line, never in a log; "
                     f"at the end nothing is reloaded (the caller does that)")
    python = python or sys.executable
    if mod is not None:
        try:
            inp = mod.inputs(cfg, host, engine=eng, build_dir=bdir, out=Path(out) if out else None,
                             a=gate_args)
        except ValueError as e:
            # (p1-gate-fold NIT-1: the gate's own inputs erroring must not hide the GS refusals - the checks
            #  ran before this, and their refusals are facts the operator needs, so they print first)
            for name, why in refusals:
                lines.append(f"REFUSE [{name}]: {why}")
            lines.append(f"REFUSE [{gate}]: {e}")
            return False, lines
        if dry_run:
            lines.append(f"dry-run: the GS checks, in order, then {gate}'s plan - nothing is measured, "
                         f"nothing is written")
            for name, ok, detail in checks:
                mark = "OK    " if ok else ("SKIP  " if detail.startswith("skipped:") else "REFUSE")
                lines.append(f"  {mark} [{name}]: {detail}")
            if refusals:
                lines.append("  (the gate would refuse before measuring - the plan below is what a clean run "
                             "would issue)")
            for c in mod.plan(inp, cfg_path, python, Path(out) if out else None):
                # (p1-gate-fold NIT-2: a plan step that carries an env - g4's CFG= - must print it, or the dry run
                #  shows a command that is not the one a run issues; the env-less shapes render exactly as before)
                if isinstance(c, str):
                    lines.append(f"  plan: {c}")
                    continue
                env = c.get('env') if isinstance(c, dict) else None
                cmd = c.get('cmd', c) if isinstance(c, dict) else c
                prefix = (' '.join(f"{k}={v}" for k, v in sorted(env.items())) + ' ') if env else ''
                lines.append(f"  plan: {prefix}{' '.join(str(x) for x in cmd)}")
            return (not refusals,
                    lines + [f"DRY-RUN: {gate} would {'run' if not refusals else 'refuse before measuring'}"])
        for name, why in refusals:
            lines.append(f"REFUSE [{name}]: {why}")
        if refusals:
            return False, lines
        rec_why = SM.record_ready(gate_args)
        if rec_why:
            return False, lines + [f"REFUSE [record]: {rec_why}"]
        if hold is not None:
            try:
                hold.start()                # the card hold, then the pre-unload (PLAN card-hold)
            except (HOLD.CH.HeldError, OSError) as e:
                return False, [f"REFUSE [hold-unloaded]: the card hold could not be taken: {e}"]
        try:
            ok, detail, measure = mod.run(inp, runner=runner or command_runner, out=Path(out) if out else None,
                                          cfg_path=cfg_path, python=python)
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            return False, [f"FAIL [{gate}]: {e}"]
        finally:
            if hold is not None:
                hold.stop()                 # nothing is reloaded here - the caller does that
        verdict = "PASS" if ok else "FAIL"
        result = {"gate": gate, "host": host, "verdict": verdict, "engine": eng, "rule": mod.RULE,
                  "config": {"path": str(cfg_path), "sha256": config_hash(cfg_path)},
                  "build_dir": str(bdir), "tree_stamp": tree or "",
                  "checks": [{"name": n, "ok": o, "detail": d} for n, o, d in checks],
                  "notes": notes, "arms": arms or None, "dry_run": dry_run, "measure": measure}
        if hold is not None:
            result["hold_unloaded"] = hold.summary()
            if hold.disturbed():
                lines.append(f"NOTE: hold-unloaded: {hold.model} was loaded at the end of the measurement (a "
                             f"production that does not read the card hold?) and was unloaded - the run is "
                             f"marked \"disturbed\" in the result JSON (hold_unloaded.events carries the time); "
                             f"the verdict may drop or flag it")
        if out is not None:
            out = Path(out)
            out.mkdir(parents=True, exist_ok=True)
            result_path = out / f"gate-{gate}-{host}-{result['config']['sha256']}.json"
            result_path.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
            lines.append(f"result: {result_path}")
        else:
            result_path = None
        rec = getattr(gate_args, "record", None)
        if rec:
            try:
                written = SM.append_row(gate_row(gate, host, result, result_path, gate_args), rec)
            except (ValueError, OSError) as e:
                return False, lines + [f"FAIL [record]: {e}"]
            lines.append(f"recorded: {rec} - {written['setting']}={written['value']} on "
                         f"{written['card_class']}, {gate} {verdict}")
        lines.append(f"{verdict}: {gate} on {host} with {cfg_path.name}: {detail}")
        return ok, lines
    # ---------------------------------------------------------------- GS: the checks are the whole gate
    if hold is not None:
        lines.append(f"NOTE: --hold-unloaded does not run here - GS has no measurement to hold (the hold wraps "
                     f"the measuring gates' runs; the plan names G3 and the p3_exit g3 path)")
    if dry_run:
        # PLAN item 3: a --dry-run that only prints the checks - every one with its verdict, nothing measured,
        # nothing written (no result JSON below).
        lines.append("dry-run: the GS checks, in order - nothing is measured, nothing is written")
        for name, ok, detail in checks:
            mark = "OK    " if ok else ("SKIP  " if detail.startswith("skipped:") else "REFUSE")
            lines.append(f"  {mark} [{name}]: {detail}")
        return not refusals, lines + [f"DRY-RUN: {'all GS checks pass' if not refusals else 'the gate would refuse'}"]
    for name, why in refusals:
        lines.append(f"REFUSE [{name}]: {why}")
    if refusals:
        return False, lines
    # N2 (REVIEW-RESULT): the verdict line prints the clock check's own note - "clocks: locked" only when the
    # check actually verified locked clocks; a skipped check (AMD, single-card, unknown host) says so, so the
    # line can never be read as a locked-clocks confirmation it is not.
    clock_note = next((d for n, ok, d in checks if n == "clock lock" and ok), "clocks: not applicable")
    verdict_line = (f"GS on {host} with {cfg_path.name}: clean build of tree {tree_stamp_short(cfg, bdir, eng)}, "
                    f"config ungated-clean, cards claimed, {clock_note}")
    result = {"gate": gate, "host": host, "verdict": "PASS", "engine": eng,
              "config": {"path": str(cfg_path), "sha256": config_hash(cfg_path)},
              "build_dir": str(bdir),
              "checks": [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks],
              "notes": notes, "arms": arms or None, "dry_run": dry_run}
    if not dry_run and out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        result["tree_stamp"] = tree or ""
        result_path = out / f"gate-{gate}-{host}-{result['config']['sha256']}.json"
        result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
        lines.append(f"result: {result_path}")
    lines.append("PASS: " + verdict_line)
    return True, lines


def gate_row(gate: str, host: str, result: dict, result_path, a) -> dict:
    """The measurements row this gate run's result says (PLAN-settings-quality-page-2 item 2): the numbers
    are the gate's own - G2's judge mode's kl_mean and floor_mean, G3's compare rows' percentages - and
    the setting / value / card class are the ones --record-* named.  Nothing is typed into a number."""
    measure = result.get("measure") if isinstance(result.get("measure"), dict) else {}
    numbers = measure.get("numbers") if isinstance(measure.get("numbers"), dict) else {}
    kl = (f"{numbers['kl_mean']:.6f}" if isinstance(numbers.get("kl_mean"), (int, float))
          else SM.NOT_MEASURED)
    kl_floor = (f"{numbers['floor_mean']:.6f}" if isinstance(numbers.get("floor_mean"), (int, float))
                else SM.NOT_MEASURED)
    rows = measure.get("rows") if isinstance(measure.get("rows"), list) else []
    speed = "; ".join(f"{r['arm']} {r['pct']:+.1f}%" for r in rows
                      if isinstance(r, dict) and isinstance(r.get("pct"), (int, float))) or SM.NOT_MEASURED
    note = f"{gate} on {host}: {result.get('verdict')} - {result.get('rule')}"
    if a.record_note:
        note += f"; {a.record_note}"
    return SM.new_row(a.record_setting, a.record_value, origin="run", date=SM.today(),
                      commit=result.get("tree_stamp") or SM.NOT_MEASURED, kl=kl, kl_floor=kl_floor,
                      speed=speed, source=f"run: {result_path}" if result_path else
                      f"run: tools/gate/run.py --gate {gate} --host {host}", note=note,
                      **{k: v for k, v in SM.record_options(a).items() if k != "note"})


def clean_marker_of(cfg: dict, bdir: Path) -> Path | str:
    target = cfg_target(cfg)
    return BS.clean_marker_path(stamp_build_dir(bdir, target), target) if target else "?"


def tree_stamp_short(cfg: dict, bdir: Path, engine: str | None = None) -> str:
    target = cfg_target(cfg)
    rec = BS.read_stamp(stamp_build_dir(bdir, target) / f"{target}.stamp") if target else None
    return str(rec["stamp"])[:12] if rec else "?"


def main(argv: list) -> int:
    ap = argparse.ArgumentParser(prog="tools/gate/run.py",
                                 description="the one entry for every card gate (ARCH 15.1): GS, and P1's G0-G4 "
                                             "under tools/gate/g0.py ... g4.py (GM until P0 item 3)")
    ap.add_argument("--gate", required=True, choices=GATES, help="the card gate to run")
    ap.add_argument("--host", required=True, help="the card box (mangonel, mortar, p40, mac, ...) - the claim "
                    "tag and the clock-lock check's facts; a host in the table above (HOSTS) also has its gate "
                    "rows enforced - an N/A row refuses with the entry's reason")
    ap.add_argument("--config", required=True, help="the run config JSON (only read)")
    ap.add_argument("--engine", default=None, help="the engine's name (default: the config's family - the name "
                    "the build-dir marker/stamp files and the gate modules use)")
    ap.add_argument("--arms", default="", help="the arms for the result JSON (the gates' own selection: G4's "
                    "--g4-only, G3's baseline)")
    ap.add_argument("--out", default="scratch/gate", help="where the result JSON lands (default scratch/gate)")
    ap.add_argument("--build-dir", default=None, help="where the clean marker and stamp file live (default: the "
                    "run's exe's folder - the TEST build when SAGUARO_TEST_EXE names one)")
    ap.add_argument("--dry-run", action="store_true", help="print the checks and the gate's plan: no "
                    "measurement, no result JSON")
    ap.add_argument("--claim-tag", default=None, help="the tag the run's CLAIM line in the card log carries "
                    "(default gate-<gate>-<host>: the line reads \"CLAIM gate-<G>-<host>: <note> <date>\" in "
                    f"{STATUS_FILE}; a caller that holds the cards itself - release_gate.py's claim block - "
                    "names its own)")
    ap.add_argument("--hold-unloaded", default=None, metavar="URL,MODEL,KEYFILE",
                    help="keep the fronting llama-swap's MODEL unloaded around the measurement "
                         "(PLAN-bench-hold-unloaded, PLAN card-hold): the card hold (production's starts on this "
                         "box refuse while the measurement runs) and POST URL/api/models/unload/MODEL before it; "
                         "the model loaded at the end marks the run \"disturbed\" in the result JSON; the API key is read from KEYFILE and sent as the "
                         "x-api-key header from the file (never on a command line, never in a log); at the end "
                         "nothing is reloaded (the caller does that).  The plan names the G3 and p3_exit paths")
    ap.add_argument("--health-json", default=None, metavar="FILE",
                    help="the RUNNING engine's parsed /health JSON, recorded to FILE (the caller that has the "
                         "server up reads /health and writes it): the over-allocated-engine GS check then runs "
                         "against the engine's own word - a config edited after the load leaves the engine "
                         "over-allocated or pin-failed and the file check cannot see it (p3-force UPDATE 1, "
                         "VER-4); a malformed or missing file refuses before any check runs.  Absent: the check "
                         "does not run (the config check above covers the file)")
    for mod in GATE_MODULES.values():       # each gate's own options (PLAN item 1's --gate G0|...|G4 surface)
        mod.add_args(ap)
    SM.add_record_args(ap)
    a = ap.parse_args(argv[1:])
    health = None
    if a.health_json:
        # p3-force N2 (nits-checks-141 B3): the check needs the RUNNING engine's /health and no caller passed
        # it - the CLI seam is this flag, so the check can run from the command line, not only from a caller
        # that holds the dict in hand.
        try:
            health = json.loads(Path(a.health_json).read_text(encoding="utf-8"))
            if not isinstance(health, dict):
                raise ValueError("the file is not a JSON object")
        except (OSError, ValueError) as e:
            print(f"REFUSE [health-json]: {a.health_json}: {e} - fix: record the RUNNING engine's /health "
                  f"(the server's /health answers a JSON object; overallocated / pin_failed are its keys) "
                  f"to a readable file and name it with --health-json", flush=True)
            return 1
    ok, lines = run_gate(a.gate, a.host, Path(a.config), out=Path(a.out), build_dir=a.build_dir,
                         arms=a.arms, dry_run=a.dry_run, claim_tag_override=a.claim_tag, engine=a.engine,
                         gate_args=a, hold_unloaded=a.hold_unloaded, health=health)
    for ln in lines:
        print(ln, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))