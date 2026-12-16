#!/usr/bin/env python3
"""bench/card-1310/ports.py - the 1.3.10 card batch's TABLE: the ports, their switches, the hosts and the
load schedule.  DATA ONLY (plus the planner that reads it): no card, no server, no engine, nothing run.

    python3 bench/card-1310/ports.py --list                 # every row, one line each
    python3 bench/card-1310/ports.py --host mangonel --schedule
    python3 bench/card-1310/ports.py --host mortar --schedule

Why a table and not a script with the ports baked in: PLAN-card-prep-1310.md says the batch reads its ports
from here and nowhere else, and a row is added by appending a dict to PORTS; the planner, the runner
(run_batch.py) and the results table (table.py) all take what they need from it and nothing else.

The rows are the 1.3.10 ports, read from the two integrations' own owed lists (the plan names both, and both
are read from the git history - the worktree's own records):

  * REPORT-int-1310a.md (commit 58e98cd1a9), section "The card list owed": q8-onecopy (item 1), sfx-skip
    (item 2), grid-pad (item 3), cache-root-run (item 4), ckpt-live-reuse (item 5);
  * REPORT-int-1310b.md (commit bfb82aab27), section "The combined card test list owed": ernie-bench (item 1),
    arena-prefault / faster-cold-load (item 3), cache-clear-api (item 4);
  * the Engram-table speed arm (engram-table-bf16): its branch REPORT is in the git history
    (saguaro/q1-engram-table-bf16:REPORT-engram-table-bf16.md) and its checker tool is in the tree
    (tools/qwen4/engram_check.py); the plan's external folder (plans/later/engram-table-bf16) is OUTSIDE this
    worktree and was not read (the run's boundary), so the row is built from those two in-repo sources.

Fields (every row carries the base ones; an absent one is None / () / {}):

  name        the row's key (the results table's first column, and --only / --except's names)
  source      which integration / plan the row came from (int-1310a / int-1310b / later)
  branch      the port branch (where there is one)
  switch      the SAGUARO_* env that turns the port on, or None when the port has no switch
  on / off    the values that mean on and off (off None = the switch's own default; the baseline load writes
              every switch's off value explicitly, so a switch that defaults ON - SAGUARO_CACHE_ROOT_RUN -
              still gets a real off arm)
  read_at     where the switch is read: "engine", "serve", "config" (a run-config key / engine flag), or
              "none" (no switch at all)
  hosts       the host classes the port is graded on ("mangonel", "mortar", "p40")
  exact       True when the port claims byte-equal answers (the greedy compare gate), False when it does not
              (the KL / agreement gate), None when no exactness question is owed
  companion   env set on BOTH arms wherever this port is in scope on that host (constant across a port's
              arms, so the A/B stays valid for every other port on that host too)
  independent True when the switch may be set together with other ports' switches in ONE load (--pack)
  gate        the ctest / parity gate the port's own report names (printed with the row; the manager runs it)
  note        what the row is, in the report's own words

The NEW fields a 1.3.10 row may carry (the ones a card-138 row did not need):

  mode        the kind of grading, and so the verdict the table gives (table.py):
                None        - the standard switch A/B: the baseline is the off arm, an on/<port> load is the
                              on arm, the grade reads the four figures (decode, the 8K/32K reads, the TTFT);
                "cross"     - (carried by `cross` below, mode stays None) the port is crossed with a partner
                              switch; the planner emits the partner-alone and the both-on loads too;
                "tool"      - an external tool measures it (ckpt-live-reuse: tools/qwen4/ckpt_reuse_bench.py),
                              NOT the batch's arms; no standard load, the row is a planned arm the manager
                              runs (and `separate_long` marks it as yielding to the timing loads);
                "functional"- a functional check, not a speed arm (cache-clear-api); no standard load;
                "config_ab" - a multi-arm run-config A/B (engram-table: three --ple-gguf arms); a config load,
                              the arms are the manager's;
                "not_runnable" - cannot run on our hosts (ernie-bench: no ERNIE model); no load, the table
                              says NOT-RUNNABLE and the row names who is asked instead.
   cross       {"switch": <partner SAGUARO_* env>, "on": ..., "off": ..., "partner_arm": bool, "role": str}
              the second switch a port is crossed with.  "partner_arm" True emits the partner-alone load (the
              (0,1) arm of a 2x2 cross: sfx-skip, grid-pad); False emits only the both-on load (q8-onecopy's
              negative arm: Q8_ONE_COPY=1 with DENSE_MMQ=1).  The partner's off value is written into the
              baseline and every load when the partner is NO row's switch (the pin keeps the cross's (0,x)
              arm clean); when the partner IS a row, that row's own scope decides - a row outside the
              selection stays UNSET (bug 2: the mortar run wrote GFX12_DEFAULTS=0 into every load for a row
              outside the selection).
  separate_long  True when the arm is a separate long run that yields to the timing loads (ckpt-live-reuse).
  tool        the external tool that measures a mode="tool" row (a path, for the manager).
  figure_note what the row's figure is when it is not one of the batch's standard arms (the manager measures
              it on the card; the row names it so the schedule and the report carry it).

The load schedule (planner `loads`), and the one fact that shapes it:

  A LOAD is one server start = one engine load (serve/qfn_engine.py spawns the engine as a child; the model
  load is the minutes-long part).  No env switch in this tree can be changed inside a running server or
  engine process - serve/server.py's apply_server_env (serve/server.py:11069) writes os.environ once, before
  the server starts, and the engine's switches are read at start or at first dispatch - so ONE LOAD CARRIES
  ONE ENVIRONMENT.  "Several toggles per load" is therefore `--pack`: with pack N, N switches are set at once
  in one load and each port's on-arm is read against the all-off baseline, which is confounded with the
  load's other toggles (the row says which); with pack 1 (the default) each load carries one toggle and
  every port's A/B is clean.  Separate loads are only owed where it must be: a config-key port (its config is
  read at start), a port whose companion env must stand on both arms (the companion goes into every load of
  that host instead, so it costs no load), and a crossed port (its partner-alone and both-on arms).

  Loads, for the ports in scope:
    baseline  every in-scope switch at its off value, every cross partner that is no row's switch at its off
              value (a row outside the selection stays UNSET - bug 2), every companion set - the OFF arm of
              every switch port, and the single measurement of every no-switch port.
    on/<port> the baseline plus that port's switch on - pack 1: one per switch port.
    pon/<port> (cross ports with partner_arm) the baseline plus the PARTNER's switch on, the port itself off
              - the (0,1) arm of the 2x2 cross (sfx-skip, grid-pad).
    cross/<port> (every cross port) the baseline plus the port's switch AND the partner's switch on - the
              (1,1) arm (sfx-skip, grid-pad) / the negative arm (q8-onecopy).
    config/<port>  the baseline with the port's run-config keys / engine flags (engram-table's --ple-gguf).
    (a mode="tool" / "functional" / "not_runnable" port carries NO standard load: it is a planned row the
     manager runs their own way; schedule_text lists it as planned so the schedule still says it is owed.)

  --interleave (the plan's bug 3) re-orders the A/B arms A B A B: every on-load (on/, pon/) is bracketed
  by its own baseline instance (baseline, baseline-2, ... - extra server starts, the interleave's cost),
  so a clock drift on an unlocked card lands on both arms of an A/B alike (the P40's +-47 % two-clock-
  state decode).  The cross/ and config/ loads follow in the planner's order.
"""
from __future__ import annotations

import argparse
import json

# ------------------------------------------------------------------------------------------------ hosts
# The three card boxes the plan names, with the protocol each one's own tools and reports state.  Nothing
# here is run: the strings are what run_batch.py prints for the manager and checks its guards against.
HOSTS = {
    "mangonel": {
        "cards": "4x Tesla T4 16 GB (sm_75), CUDA",
        "build": ("cuda", "75"),
        "clocks": True,                      # clock-locked: llm-gpu-clocks lock (the plan's clause)
        "clock_cmd": "sudo -n llm-gpu-clocks",
        "prod": "its model unloaded through llama-swap (llama-swap itself stays up; /tmp/mangonel.hold holds "
                "the agents - docs/RELEASE-CHECKS.md)",
        "claim": "/tmp/gpu-status, a 'CLAIM card-1310: <host> <date>' line, removed after",
        "ports": "the batch's own port (--port, default 8091); production's port is never used",
        "grade_1310": "sfx-skip, cache-root-run, ckpt-live-reuse (tool), cache-clear-api (functional), "
                      "engram-table (config A/B)",
    },
    "mortar": {
        "cards": "RX 9070 XT 16 GB (gfx1201), HIP",
        "build": ("hip", "gfx1201"),
        "clocks": False,
        "clock_cmd": None,
        "prod": "the `saguaro` service stopped only if it was active (docs/RELEASE-CHECKS.md); the plan's "
                "protocol: CLAIM, unload :8080, then the batch on 8091+",
        "claim": "/tmp/gpu-status, a 'CLAIM card-1310: mortar <date>' line, removed after",
        "ports": "8091 and up (the plan's clause); :8080 is production's and is unloaded, never used",
        "grade_1310": "q8-onecopy (+ its negative arm), sfx-skip, grid-pad, cache-root-run, arena-prefault "
                      "(the serial-lock / UMA host)",
    },
    "p40": {
        "cards": "Tesla P40 24 GB (sm_61), CUDA 12.x - GPU 1 ONLY, never GPU 0",
        "build": ("cuda", "61"),
        "clocks": False,
        "clock_cmd": None,
        "prod": "ONLY its production Qwen4 server process (SIGTERM once its own log shows no request for "
                "5 min; never llama-swap's unload API); re-checked right before every run - llama-swap may "
                "reload for an in-flight request (docs/RELEASE-CHECKS.md, tools/card_tests/p40_repeatability.py)",
        "claim": "Paul's /tmp/gpu-status, a 'CLAIM card-1310: p40 <date>' line, removed after",
        "ports": "the batch's own port; the config's gpu must name exactly GPU 1",
        "grade_1310": "NOTHING: the 1.3.10 owed lists name no port for this box.  Its card-138 role was "
                      "issues #14 (SAGUARO_DENSE_F32) and #15 (SAGUARO_SM61_Q8IL), both 1.3.8 ports graded "
                      "in 1.3.9; the 1.3.10 ports are HIP/gfx12 (mortar) or host-agnostic and were owed on "
                      "mangonel/mortar.  This box's 1.3.10 schedule is the empty baseline - skip it for this "
                      "batch (the REPORT says so)",
    },
}

# ------------------------------------------------------------------------------------------------ the table
PORTS = [
    # ------------------------------------------------------------------ overnight 12-15: the P40 decode work
    {"name": "sm61-table", "source": "arch-sm61-decode", "branch": "test/p40-1310",
     "switch": "SAGUARO_SM61_DEFAULTS", "on": "1", "off": "0", "read_at": "engine",
     "hosts": ("p40",), "exact": False, "companion": {}, "independent": True, "mode": None,
     "gate": "the sm_61 table (PATTN_SM60, DENSE_F32 + the staged family KQ_SPLIT/EXPERT_V2K/Q8ROWS1) off vs on",
     "note": "arch-sm61-decode: staged/decode-once expert family added to the sm_61 table"},
    {"name": "sm61-expert-grp", "source": "port-sm61-expert-grp-v2", "branch": "test/p40-1310",
     "switch": "SAGUARO_SM61_EXPERT_GRP", "on": "1", "off": "0", "read_at": "engine",
     "hosts": ("p40",), "exact": False, "companion": {"SAGUARO_SM61_DEFAULTS": "1"}, "independent": True, "mode": None,
     "gate": "log 'saguaro sm61-expert-grp: Qwen4 ... ' on; issue #16 v2 kernels Q4_K/Q5_K/Q6_K/Q8_0",
     "note": "issue #16 v2 (reporter's kernels + ours) on top of the sm_61 table"},
    # ------------------------------------------------------------------ int-1310a item 1: the RDNA4 Q8 one-copy
    {"name": "q8-onecopy", "source": "int-1310a", "branch": "saguaro/q1-gfx12-q8-onecopy",
     "switch": "SAGUARO_Q8_ONE_COPY", "on": "1", "off": "0", "read_at": "engine",
     "hosts": ("mortar",), "exact": True, "companion": {}, "independent": False, "mode": None,
     "cross": {"switch": "SAGUARO_DENSE_MMQ", "on": "1", "off": "0", "partner_arm": False,
               "role": "negative"},
     "gate": "q8_one_copy_rule_test (the branch's 29 checks); the FIRST HIP build of the branch's "
             "native_mmvq.cu/native_dense.cpp (tools/qfn/build_hip.sh, must print QFN HIP BUILD OK) heads the "
             "list; arm B's log 'Q8 one-copy: 50 of 50 dense Q8_0 matrices kept as packed planes only ... "
             "510.0 MiB of VRAM freed for the expert cache' + the expert-cache line ~3658 -> ~3922 slots; the "
             "negative arm's log 'asked for but no matrix took it' with the cache at arm A's count; optional: "
             "q8_one_copy_parity adapted for HIP (CUDA-only today, Pascal-wide shapes)",
     "note": "the packed Q8_0 copy becomes the only copy of an eligible dense Q8_0 matrix (HIP/gfx12), opt-in "
             "SAGUARO_Q8_ONE_COPY=1, default off.  Arm A = the 1.3.7+ defaults (two-copy, the baseline), arm B "
             "= SAGUARO_Q8_ONE_COPY=1, on Qwen4-35B-A3B UD-Q4_K_XL on the RX 9070 XT, one short greedy prompt "
             "per arm.  Bar: no throw (the 'no kernel'/'no GGUF blocks' throws would be a reader gap), coherent "
             "answers, byte-equal.  The NEGATIVE arm (cross/<q8-onecopy>: SAGUARO_Q8_ONE_COPY=1 with "
             "SAGUARO_DENSE_MMQ=1) is its own load: the one-copy rule declines a dense MMQ matrix, so the log "
             "must say 'asked for but no matrix took it' and the expert cache stays at arm A's count"},
    # ------------------------------------------------------------------ int-1310a item 2: the lookup drafter skip
    {"name": "sfx-skip", "source": "int-1310a", "branch": "saguaro/q1-lookup-skip-rebase",
     "switch": "SAGUARO_SFX_SKIP", "on": "1", "off": "0", "read_at": "engine",
     "hosts": ("mangonel", "mortar"), "exact": True, "companion": {}, "independent": False, "mode": None,
     "cross": {"switch": "SAGUARO_MTP_DRAFT_PASSES", "on": "1", "off": "0", "partner_arm": True,
               "role": "cross"},
     "figure_note": "the skip-rate line 'SAGUARO_SFX_SKIP: N of M drafter launches skipped' showing a healthy "
                    "rate on BOTH switch-on arms; tok/s no slower than the switch-off baseline",
     "gate": "suffix_drafter_test, window_plan_test, mtp_pass_rows_test (merge 2's gate); the engine build "
             "(CUDA device passes + link) FIRST - the merged generate.cpp (SFX_SKIP + ROOT_RUN wiring) has "
             "never been compiled by anyone and the first full compile rides ahead of this switch item",
     "note": "Basalt #2403's prompt-lookup drafter skip, default off.  The FOUR-ARM A/B - SAGUARO_SFX_SKIP "
             "off/on crossed with SAGUARO_MTP_DRAFT_PASSES off/on - on the Qwen4 config with MTP (--spec >= 2, "
             "--suffix-draft at its default 3) at PARALLEL 1 (the skip fires only at copy_active_max 1, the "
             "agent shape): baseline (0,0), on/sfx-skip (1,0), pon/sfx-skip (0,1), cross/sfx-skip (1,1).  Bar: "
             "greedy tokens byte-identical across all four arms"},
    # ------------------------------------------------------------------ int-1310a item 3: the RDNA4 grid padding
    {"name": "grid-pad", "source": "int-1310a", "branch": "saguaro/q1-port-grid-pad",
     "switch": "SAGUARO_GRID_PAD", "on": "1", "off": "0", "read_at": "engine",
     "hosts": ("mortar",), "exact": True, "companion": {}, "independent": False, "mode": None,
     "cross": {"switch": "SAGUARO_MTP_DRAFT_PASSES", "on": "1", "off": "0", "partner_arm": True,
               "role": "cross"},
     "figure_note": "prefill flat, decode UP (upstream's reference: R9700 +14.60 % after a 22K prompt, "
                    "+18.23 % short GPU-resident; 9070 XT +21 %/+20 % chat/agent without MTP; our stack is "
                    "ROCm 7.1.0); the clock caveat applies (mortar has no clock lock -> two-clock-state figures)",
     "gate": "grid_pad_test, tools/check_hip_compat.py (merge 3's named test); the HIP build FIRST (the first "
             "compile of the padded/guarded kernels and of the two .cu edits); the four-arm byte-equal on chat "
             "decode AND agent decode",
     "note": "Strata #2492's RDNA4 grid padding, default off.  The four arms - SAGUARO_GRID_PAD 0/1 each with "
             "and without MTP (the SAGUARO_MTP_DRAFT_PASSES cross), on chat decode and agent decode - Qwen4-"
             "35B-A3B UD-Q4_K_XL, 32K context, int8 KV, --spec 4, ABBA order, greedy.  Bar: greedy tokens "
             "byte-identical arm for arm (any divergence is a port bug).  DEFAULT MOVES ON ONLY IF EXACT AND "
             "FASTER on our stack; otherwise it stays the opt-in it ships as"},
    # ------------------------------------------------------------------ int-1310a item 4: the sysprompt-end root checkpoint
    {"name": "cache-root-run", "source": "int-1310a", "branch": "saguaro/q1-check-sysprompt-ckpt",
     "switch": "SAGUARO_CACHE_ROOT_RUN", "on": "1", "off": "0", "read_at": "engine",
     "hosts": ("mangonel", "mortar"), "exact": True, "companion": {}, "independent": False, "mode": None,
     "figure_note": "the re-read tokens on chat 2 (the BRA/RDONE lines): LOWER on the default-on arm (the "
                    "second chat mounts the root through the client's system prompt instead of re-reading it); "
                    "the =0 arm reproduces 1.3.9's re-read",
     "gate": "root_boundary_test (17 checks), conv_cache_test (regression); the full engine build first (this "
             "box has no nvcc for the merged generate.cpp)",
     "note": "Strata #9729's system-prompt-end checkpoint: the root is the end of the run of leading same-role "
             "turns, in the read scan and both retention root_length calls.  SAGUARO_CACHE_ROOT_RUN ships ON "
             "by default (the branch's default), so the A/B is default-on (=1, the on-load) vs =0 (the "
             "baseline's explicit off).  The shape: TWO FRESH CHATS of the same client with the SAME LONG "
             "system prompt (at least --prompt-cache-root tokens).  Bar: identical greedy answers (the fix is a "
             "pure checkpoint-placement change, no answer change), and the re-read figures lower on the "
             "default-on arm"},
    # ------------------------------------------------------------------ int-1310a item 5: the save-reuse workload
    {"name": "ckpt-live-reuse", "source": "int-1310a", "branch": "saguaro/q1-ckpt-reuse-workload",
     "switch": "SAGUARO_CKPT_LIVE_REUSE", "on": "1", "off": "0", "read_at": "engine",
     "hosts": ("mangonel",), "exact": None, "companion": {}, "independent": False,
     "mode": "tool", "separate_long": True, "tool": "tools/qwen4/ckpt_reuse_bench.py",
     "figure_note": "arm B's turn-save lines show growth 'already in its file' (the reuse observable - "
                    "ckpt_use counts takes-over, not save-side reuse, a 0 there is not evidence); the "
                    "session-file MiB written ends up lower than arm A's for the same traffic",
     "gate": "tools/qwen4/test_ckpt_reuse_bench (17 tests); SETTLE the review's MEDIUM-1 FIRST: confirm the "
             "capture carries a true stdout+stderr engine log, else reread_tokens / the sess_event breakdown "
             "read 0 in a standard cardrun capture; plus the report's trace/turns-6 leg and the read-only "
             "production-log parser pass",
     "note": "the save-reuse workload (the switch itself is 1.3.9's).  A SEPARATE LONG ARM: it yields to the "
             "timing loads (the plan's clause).  Measured by tools/qwen4/ckpt_reuse_bench.py, NOT the batch's "
             "arms, so it carries no standard load.  The 2-arm A/B (REPORT-ckpt-reuse-workload section 4): on "
             "the 2-slot Qwen4 host, one test copy per arm - fresh session folder and fresh logs per arm - "
             "BOTH arms pin SAGUARO_TURN_SAVE_DELAY_S=0 (so the previous turn's save lands) and differ ONLY "
             "in the switch; 6 conversations x 4 turns, seeded 20-60 s tool gaps, every reply appended EXACTLY "
             "as answered (reasoning included); arms interleaved A/B/A/B if a rep is repeated"},
    # ------------------------------------------------------------------ int-1310b item 1: the ERNIE bench split
    {"name": "ernie-bench", "source": "int-1310b", "branch": "saguaro/q1-ernie-bench-split",
     "switch": None, "on": None, "off": None, "read_at": "none",
     "hosts": (), "exact": None, "companion": {}, "independent": False, "mode": "not_runnable",
     "gate": "none runnable here",
     "note": "NOT RUNNABLE on our hosts: the three issue-#9 fixes need an ERNIE Maya-M model on a 2x P40 layer "
             "split, and we have NO ERNIE model on mangonel/mortar/p40.  The reporter of issue #9 is asked to "
             "run the check instead (REPORT-int-1310b section 1's shapes): (a) the reporter's shape - ERNIE "
             "Maya-M 2x P40, --bench twice in a row on the same pack/config, prompt figures cold on both runs "
             "(the ~67 tok/s class, the 2K/8K bench prompts up from 9/8), no 'prompt reuse seen', decode "
             "unchanged, the user's kept conversations untouched; (b) any ERNIE --bench line names the drafter "
             "'prompt lookup' (not DSpark) with the accepted share (the 33 %/81 % class), a DeepSeek DSpark run "
             "still says DSpark; (c) ERNIE decode with both profiling switches off vs the v1.3.9 build: within "
             "noise; (d) with SAGUARO_DS4_PROF=1: nonzero stage times summing to about the decode's per-token "
             "ms, per-GPU lines on the split; (e) with SAGUARO_DS4_CPU_STATS=1: 'per call: gate/up / bands / "
             "down' nonzero on ERNIE's IQ experts and the profiled run answering the same tokens as with the "
             "switch off.  Plus the manager's build: the engine build compiles src/ds4/ds4_model.cu"},
    # ------------------------------------------------------------------ int-1310b item 3: the #I9 prefault port
    {"name": "arena-prefault", "source": "int-1310b", "branch": "saguaro/q1-faster-cold-load",
     "switch": "SAGUARO_ARENA_PREFAULT", "on": "1", "off": "0", "read_at": "engine",
     "hosts": ("mortar",), "exact": True, "companion": {}, "independent": False, "mode": None,
     "figure_note": "cold-start server-ready timing (a FRESH process, a cold page cache) + the arena note "
                    "line: the =1 arm must carry '; prefaulted X.X GiB on N threads before the lock "
                    "(SAGUARO_ARENA_PREFAULT)' ('thread' singular at width 1 - the string the code emits, "
                    "pinned.cu:138) and the =0 arm nothing of the kind",
     "gate": "memory_test's prefault cases (4/1/64-thread paths, bytes untouched/zero, mincore 0-of-16384 -> "
             "all resident); the nvcc compile of engines/qfn/src/core/pinned.cu (the manager's build, heads "
             "the list); the =1 arm's server-ready equal or better + the greedy 8/8 answers IDENTICAL across "
             "the arms; the shared-arena exclusion (the round-2 review's MEDIUM-1): the A/B runs WITHOUT "
             "--shared-expert-arena on an EXISTING backing file, and B's arena note carries NO prefault text; "
             "the feature-off no-op check (a default start carries no prefault text)",
     "note": "the #I9 prefault port (idea from ik_llama.cpp #3096, no code copied): platform::prefault_writable "
             "writes one ZERO byte per page from N threads over 8 MiB chunks, wired into the expert arena's "
             "SERIAL-LOCK paths only, behind SAGUARO_ARENA_PREFAULT=1 + SAGUARO_ARENA_PREFAULT_THREADS "
             "(default 8, clamped 1..32) + the 8 GiB floor (kPrefaultMinBytes).  ONLY on a host whose arena "
             "takes the serial lock: the switch is a NO-OP where cudaHostRegister succeeds.  HOST CHOSEN FROM "
             "THE CODE'S CONDITIONS: mangonel's T4 and p40's P40 are discrete CUDA GPUs whose registration "
             "succeeds (pinned.cu:564 'cudaHostRegister PORTABLE ok' - no serial lock, prefault never fires), "
             "so this is MORTAR: its RX 9070 XT (gfx1201, HIP) is the host whose expert arena takes the "
             "serial-lock path - the UMA/working-set lock (pinned.cu:535-551, arena_no_register) or the "
             "sliced/refused-registration fallback (pinned.cu:599-607) - so prefault fires there.  The owed "
             "REPORT (int-1310b 3b) names two arm shapes: shape A (sliced tail, SAGUARO_ARENA_PIN_GIB=4 on a "
             "host whose arena is >= ~12 GiB) and shape B (whole-arena UMA lock, SAGUARO_ARENA_PIN_GIB=none); "
             "shape B is mortar's UMA lock path the plan guesses"},
    # ------------------------------------------------------------------ int-1310b item 4: the cache-clear API
    {"name": "cache-clear-api", "source": "int-1310b", "branch": "saguaro/q1-port-cache-clear-api",
     "switch": "SAGUARO_CACHE_CLEAR_API", "on": "1", "off": "", "read_at": "serve",
     "hosts": ("mangonel",), "exact": None, "companion": {}, "independent": False, "mode": "functional",
     "figure_note": "not a speed arm: a functional check of POST /v1/cache/clear",
     "gate": "serve/test_cache_clear (5 tests, the mock engine); the real-engine witness is the card work",
     "note": "POST /v1/cache/clear - the server's conversation cache (Service.convs's Conversations rows and "
             "the client sessions' records) emptied while the engine runs, behind SAGUARO_CACHE_CLEAR_API "
             "(default off; without it a 501 naming the switch).  A functional check, NOT a speed arm, so it "
             "carries no standard load.  The witness (REPORT-int-1310b section 4): arms (a) a real QFN serve "
             "config (solo, --session-dir on) with the switch off -> 501 naming the switch, no state touched; "
             "(b) the same with SAGUARO_CACHE_CLEAR_API=1 -> two turns of one conversation, between turns POST "
             "/v1/cache/clear, then a third turn continuing; /metrics after each step; a second arm posting the "
             "clear mid-answer.  Bar: (b) 200 with cleared.conversations/cleared.sessions matching the "
             "Monitor's table, engine_held matching the rows the Context panel counted held, the Conversations "
             "card empty afterwards; the third turn CONTINUES the conversation exactly as before the clear "
             "(same reused tokens, same first-token time class); mid-answer clear -> in_flight=1 and the row "
             "present until the answer ends.  Plus the optional engine-wire BCLEAR follow-up (card-gated)"},
    # ------------------------------------------------------------------ later: the Engram-table speed A/B
    {"name": "engram-table", "source": "later", "branch": "saguaro/q1-engram-table-bf16",
     "switch": None, "on": None, "off": None, "read_at": "config",
     "hosts": ("mangonel",), "exact": None, "companion": {}, "independent": False, "mode": "config_ab",
     "config_args": [("--ple-gguf", "<companion path>")],
     "figure_note": "speed only: per arm the 8K/32K/128K reads, the solo + 2-chat decode, the TTFT on a resume, "
                    "the RAM/locked memory and the load time",
     "gate": "tools/qwen4/engram_check.py --selftest (9/9 cases); ple_reader_selftest / ple_reader_test --gguf "
             "(GPU-configured, engines/qfn/CMakeLists.txt:619/1787-1790 - the manager's build); the engine's "
             "load line 'PLE on, table 160003584 rows of <path>' (generate.cpp:6719-6720) must name the "
             "companion per arm",
     "note": "the IQ4_NL vs Q8_0 vs BF16 Engram-table SPEED A/B (speed only), on mangonel.  THREE arms via "
             "--ple-gguf: the shipped IQ4_NL (the baseline - no --ple-gguf, the engine finds shard 2 by name, "
             "or --ple-gguf <shard 2> to make it explicit), the Q8_0 companion (21,760,487,616 B) and the BF16 "
             "companion (40,960,917,696 B).  Route A (recommended, REPORT-engram-table-bf16 section B): the "
             "companions already exist, published and pinned - unsloth's engram/ folder at the GGUF revision "
             "tools/qwen4/models.json pins, sha256-checked (Q8_0 0d6fdae2..., BF16 a58ad32b...).  The pack "
             "needs NO rebuild (the table is not in the pack, iq_pack.py's NOT_IN_PACK).  Keep the host's "
             "--ple-io (BF16 ram = 38.15 GiB mlock + the memlock rlimit; auto = ple_auto's rule).  Host RAM "
             "rule: --ple-io ram only when table_bytes <= MemAvailable - expert tier - committed K/V - 4 GiB "
             "(mangonel 251 GB fits BF16 with room).  The plan's external folder "
             "(plans/later/engram-table-bf16) is OUTSIDE this worktree and was not read (the run's boundary); "
             "this row is built from the branch's REPORT (git history) + the in-tree engram_check.py"},
]


# ------------------------------------------------------------------------------------------------ reading
def by_name(name: str) -> dict:
    for p in PORTS:
        if p["name"] == name:
            return p
    raise SystemExit(f"no such port: {name} (try --list)")


def in_scope(host: str, only=None, except_=None) -> list:
    """The rows this host grades: the table's own host list first, then --only / --except."""
    rows = [p for p in PORTS if host in p["hosts"]]
    if only:
        rows = [p for p in rows if p["name"] in only]
    if except_:
        rows = [p for p in rows if p["name"] not in except_]
    return rows


def companions(host: str, rows: list) -> dict:
    """The env every load of this host carries: the union of the in-scope ports' companion blocks for it.
    Constant across a port's arms, so it cannot confound an A/B; said in the schedule so nobody is surprised."""
    env = {}
    for p in rows:
        env.update((p.get("companion") or {}).get(host) or {})
    return env


# ------------------------------------------------------------------------------------------------ the planner
class Load:
    """One load: one server start, one engine load, ONE environment (see the module docstring)."""

    def __init__(self, name, kind, env, config_keys=None, config_args=None, ports=(), note=""):
        self.name = name
        self.kind = kind                  # baseline | on | cross | config
        self.env = dict(env)
        self.config_keys = dict(config_keys or {})
        self.config_args = list(config_args or [])
        self.ports = list(ports)          # the ports whose arms this load carries
        self.note = note

    def as_dict(self):
        return {"load": self.name, "kind": self.kind, "env": self.env, "config_keys": self.config_keys,
                "config_args": self.config_args, "ports": self.ports, "note": self.note}

    def env_text(self):
        return " ".join(f"{k}={v}" for k, v in sorted(self.env.items())) or "(nothing set)"


# the grades that carry NO standard load: the manager runs them their own way (a tool, a functional check,
# or they cannot run here at all).  schedule_text lists them as planned so the schedule still says they are owed.
PLANNED_MODES = ("tool", "functional", "not_runnable")


def _graded(rows: list) -> list:
    """The rows the batch grades with standard loads (mode None / config_ab): the switch A/Bs, the crosses and
    the config A/B.  The tool / functional / not_runnable rows are excluded (no standard load)."""
    return [p for p in rows if p.get("mode") not in PLANNED_MODES]


def loads(host: str, rows: list, pack: int = 1, reps: int = 1, interleave: bool = False) -> list:
    """The load schedule for `rows` on `host`.

    baseline  every in-scope switch at its off value, every cross partner that is no row's switch at its
              off value (a row outside the selection stays UNSET - bug 2), + this host's companions: the
              OFF arm of every switch port and the single measurement of every no-switch port.
    on/<port> the baseline plus the port's switch on.  pack 1: one load per switch port (clean).  pack N: the
              switch ports are chunked N at a time and a chunk's load carries all of them on.
    pon/<port> (a cross port with partner_arm) the baseline plus the PARTNER's switch on, the port itself off
              - the (0,1) arm of the 2x2 cross.
    cross/<port> (a cross port) the baseline plus the port's switch AND the partner's switch on - the (1,1) arm
              / the negative arm.
    config/<port>  the baseline with the port's run-config keys / engine flags (a config is read at start).

    A port whose companion must stand on both arms costs no extra load: its companion is in `companions`, so
    it is in the baseline and in every on-load already.  A mode=tool/functional/not_runnable port carries no
    load here (it is a planned row; schedule_text lists it).

    `interleave` (the plan's --interleave, bug 3) re-orders the schedule A B A B - the baseline and the
    on-loads ALTERNATE, every on-load bracketed by its own baseline instance (baseline, baseline-2, ...):
    on an unlocked card the clocks drift, and a baseline beside each on-load in time takes the same drift
    as the on-load (the P40's +-47 % two-clock-state decode).  The baselines are extra server starts -
    the interleave's cost.  The cross/ and config/ loads follow in the planner's order."""
    pack = max(1, int(pack))
    graded = _graded(rows)
    comp = companions(host, graded)
    switch_rows = [p for p in graded if p["read_at"] in ("engine", "serve") and p["switch"]]
    config_rows = [p for p in graded if p["read_at"] == "config"]
    none_rows = [p for p in graded if p["read_at"] == "none"]

    base_env = dict(comp)
    for p in switch_rows:
        base_env[p["switch"]] = p["off"] if p["off"] is not None else ""
    # The 12-15 lesson (bug 2): a load writes the IN-SCOPE rows' own switches and NOTHING else - a switch
    # outside the selection stays UNSET (the mortar run wrote GFX12_DEFAULTS=0 into every load for a row
    # outside the selection).  A cross partner's off value is therefore written only when the partner is
    # NO row's switch (sfx-skip's and grid-pad's MTP_DRAFT_PASSES, q8-onecopy's DENSE_MMQ: the pin keeps
    # the cross's (0,x) arm clean).  When the partner IS a row, that row's own scope decides: in scope,
    # its off value is already written above; outside the selection, unset - per this rule.  The pon/ and
    # cross/ loads below still set the partner ON: that is the arm's own definition, not an off value.
    row_switches = {p["switch"] for p in PORTS if p.get("switch")}
    for p in switch_rows:
        cross = p.get("cross") or {}
        if cross.get("switch") and cross["switch"] not in row_switches:
            base_env.setdefault(cross["switch"], cross.get("off", "0"))
    out = [Load("baseline", "baseline", base_env,
                ports=[p["name"] for p in switch_rows] + [p["name"] for p in none_rows],
                note="every in-scope switch at its off value, every cross partner that is no row's switch "
                     "at its off value (out-of-scope rows stay unset)"
                     + (" + the host's companions" if comp else ""))]

    # the on-loads: one toggle per load at pack 1, a chunk per load above it.  A port the table marks
    # independent=False keeps a load of its own even when packed - sharing is the table's licence, not a guess.
    solo = [p for p in switch_rows if not p["independent"]]
    packable = [p for p in switch_rows if p["independent"]]
    chunks = [([p], f"{p['switch']}={p['on']}, every other switch at its off value") for p in switch_rows]
    if pack > 1:
        chunks = [([p], f"{p['switch']}={p['on']}, every other switch at its off value") for p in solo]
        for i in range(0, len(packable), pack):
            chunk = packable[i:i + pack]
            mates = [q["name"] for q in chunk[1:]]
            chunks.append((chunk, "packed: " + ", ".join(f"{p['switch']}={p['on']}" for p in chunk)
                           + (f"; confounded with {', '.join(mates)}" if mates else "")))
    for chunk, note in chunks:
        env = dict(base_env)
        for p in chunk:
            env[p["switch"]] = p["on"]
        out.append(Load("on/" + "+".join(p["name"] for p in chunk), "on", env,
                        ports=[p["name"] for p in chunk], note=note))

    # the cross loads: the partner-alone (pon/) and the both-on (cross/) arms of a crossed port.
    for p in switch_rows:
        cross = p.get("cross") or {}
        if not cross.get("switch"):
            continue
        if cross.get("partner_arm"):
            env = dict(base_env)
            env[cross["switch"]] = cross["on"]
            out.append(Load("pon/" + p["name"], "on", env, ports=[p["name"]],
                            note=f"the (0,1) arm: {cross['switch']}={cross['on']} with {p['switch']} off - the "
                                 f"partner alone, for the {p['name']} 2x2 cross's byte-equal compare"))
        env = dict(base_env)
        env[p["switch"]] = p["on"]
        env[cross["switch"]] = cross["on"]
        role = cross.get("role", "cross")
        out.append(Load("cross/" + p["name"], "cross", env, ports=[p["name"]],
                        note=(f"the negative arm: {p['switch']}={p['on']} WITH {cross['switch']}={cross['on']} "
                              f"(the {role}: the log check its gate names, not a speed figure)")
                        if role == "negative" else
                        (f"the (1,1) arm: {p['switch']}={p['on']} + {cross['switch']}={cross['on']} - both on, "
                         f"for the {p['name']} 2x2 cross's byte-equal compare")))

    for p in config_rows:
        out.append(Load(f"config/{p['name']}", "config", dict(comp),
                        config_keys=p.get("config_keys"), config_args=p.get("config_args"),
                        ports=[p["name"]],
                        note="the run-config keys / engine flags this port's arms need (a config is read at "
                             "start, so it cannot share a load)"
                             + (f"; the {p.get('mode')} arms are the manager's (see the row)"
                                if p.get("mode") == "config_ab" else "")))

    # Two crossed ports that share a partner can produce the SAME partner-alone arm (sfx-skip's and
    # grid-pad's (0,1) arm are both "MTP_DRAFT_PASSES=1, every other switch off" on mortar): one server
    # start measures it once.  Collapse loads with an identical kind+env, the survivor carrying both ports.
    seen, deduped = {}, []
    for ld in out:
        key = (ld.kind, tuple(sorted(ld.env.items())))
        prev = seen.get(key)
        if prev is not None:
            for n in ld.ports:
                if n not in prev.ports:
                    prev.ports.append(n)
            if ld.name not in prev.note:
                prev.note += f" | same server state as {ld.name} (one load serves both crosses)"
        else:
            seen[key] = ld
            deduped.append(ld)
    if interleave:
        deduped = _interleaved(deduped)
    return deduped


def _interleaved(sched: list) -> list:
    """A B A B (the plan's --interleave, bug 3): the baseline and the on-loads ALTERNATE - every on-load
    (on/ and pon/) is bracketed by its own baseline instance (baseline, baseline-2, ... - distinct loads,
    one server start each: the interleave's cost), so a clock drift on an unlocked card lands on both arms
    of an A/B alike (the P40's +-47 % two-clock-state decode).  The cross/ and config/ loads follow in the
    planner's order.  A schedule with no baseline or fewer than two on-loads is already A B and comes back
    unchanged."""
    base = next((ld for ld in sched if ld.kind == "baseline"), None)
    on = [ld for ld in sched if ld.kind == "on"]
    if base is None or len(on) < 2:
        return sched

    def named(ld, name):
        return Load(name, ld.kind, ld.env, ld.config_keys, ld.config_args, ld.ports, ld.note)

    out = []
    for i, ld in enumerate(on):
        out.append(named(base, "baseline" if i == 0 else f"baseline-{i + 1}"))
        out.append(ld)
    out += [ld for ld in sched if ld.kind not in ("baseline", "on")]
    return out


def schedule_text(host: str, rows: list, pack: int = 1, reps: int = 1, interleave: bool = False) -> str:
    """The schedule as the manager reads it: one line per load, then the planned (no-standard-load) rows."""
    sched = loads(host, rows, pack, reps, interleave)
    lines = [f"schedule for {host}: {len(sched)} loads (pack {pack}, {reps} rep(s) of the arms per load"
             + (", interleaved A B A B" if interleave else "") + ")"]
    for ld in sched:
        lines.append(f"  {ld.name:28s} {ld.env_text()}")
        lines.append(f"      carries: {', '.join(ld.ports) or '-'}")
        lines.append(f"      {ld.note}")
    planned = [p for p in rows if p.get("mode") in PLANNED_MODES]
    if planned:
        lines.append(f"  planned (no standard load - the manager runs these their own way):")
        for p in planned:
            mode = p["mode"]
            extra = (f" via {p['tool']}" if mode == "tool" and p.get("tool") else
                     " (cannot run on our hosts)" if mode == "not_runnable" else "")
            lines.append(f"  [planned/{mode}] {p['name']}{extra}: see the row's gate/note")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ cli
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="every row, one line each")
    ap.add_argument("--host", choices=sorted(HOSTS), help="the host class to schedule for")
    ap.add_argument("--schedule", action="store_true", help="the load schedule for --host")
    ap.add_argument("--pack", type=int, default=1, help="switches set at once per load (default 1: clean)")
    ap.add_argument("--reps", type=int, default=1, help="the arms' repetitions per load (default 1)")
    ap.add_argument("--interleave", action="store_true",
                    help="alternate the baseline and the on-loads A B A B (bug 3: each on-load bracketed "
                         "by its own baseline instance - the clock drift lands on both arms alike)")
    ap.add_argument("--only", help="comma-separated port names to keep")
    ap.add_argument("--except", dest="except_", help="comma-separated port names to drop")
    ap.add_argument("--json", action="store_true", help="the rows / schedule as JSON")
    ap.add_argument("--dry-run", action="store_true",
                    help="accepted and meaningless: this script is the table, it runs nothing (the plan asks "
                         "every script to take --dry-run; this one has nothing to not-run)")
    a = ap.parse_args(argv)

    only = {t.strip() for t in a.only.split(",")} if a.only else None
    drop = {t.strip() for t in a.except_.split(",")} if a.except_ else set()

    if a.list or not (a.host and a.schedule):
        rows = in_scope(a.host, only, drop) if a.host else PORTS
        if only:
            rows = [p for p in rows if p["name"] in only]
        rows = [p for p in rows if p["name"] not in drop]
        if a.json:
            print(json.dumps(rows, indent=1))
        else:
            for p in rows:
                mode = p.get("mode")
                print(f"{p['name']:22s} {p['source']:9s} {str(p['switch'] or '-'):28s} "
                      f"{p['read_at']:7s} hosts={','.join(p['hosts']) or '-':24s} "
                      f"exact={'y' if p['exact'] else ('n' if p['exact'] is False else '-')} "
                      f"mode={mode or 'speed'}")
                print(f"    {p['note']}")
        return 0

    rows = in_scope(a.host, only, drop)
    if a.json:
        print(json.dumps([ld.as_dict() for ld in loads(a.host, rows, a.pack, a.reps, a.interleave)], indent=1))
    else:
        print(schedule_text(a.host, rows, a.pack, a.reps, a.interleave))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())