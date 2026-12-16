#!/usr/bin/env python3
"""bench/card-138/ports.py - the 1.3.8 card batch's TABLE: the ports, their switches, the hosts and the
load schedule.  DATA ONLY (plus the planner that reads it): no card, no server, no engine, nothing run.

    python3 bench/card-138/ports.py --list                 # every row, one line each
    python3 bench/card-138/ports.py --host mangonel --schedule
    python3 bench/card-138/ports.py --host p40 --schedule --pack 2

Why a table and not a script with the ports baked in: PLAN-card-prep-138.md says int-138c will add more rows, so
the batch reads its ports from here and nowhere else.  A row is added by appending a dict to PORTS; the planner,
the runner (run_batch.py) and the results table (table.py) all take what they need from it and nothing else.

The rows, and where each came from (the batch's own record of the sources):

  * int-138a's SWITCH-TABLE.md (the branch's own table, four rows: the MTP draft passes, the loop guard's
    hesitation, the mtp_q4 / spec_min_p run-config keys, and the DFlash2 ring audit that has no code);
  * int-138b's REPORT-int-138b.md section 3, "The switch table (for the manager's card batch)" (eleven rows:
    the eleven merges, each with its on/off env, its default and what turns it on or off);
  * int-138c's two merges (issue #15's SAGUARO_SM61_Q8IL one-copy decline, issue #14's SAGUARO_DENSE_F32
    Qwen4 dense shapes) - the plan says int-138c "will add more rows"; these two are already on the branch, so
    they are here, and the next ones are appended to PORTS the same way;
  * the Engram-table speed arm, a PLACEHOLDER (plans/later/engram-table-bf16 is not in this tree).

Fields (every row carries all of them; an absent one is None / () / {}):

  name        the row's key (the results table's first column, and --only / --except's names)
  source      which integration the row came from (int-138a / int-138b / int-138c / later)
  branch      the port branch (where there is one)
  switch      the SAGUARO_* env that turns the port on, or None when the port has no switch
  on / off    the values that mean on and off (off None = the switch's own default; the baseline load writes
              every switch's off value explicitly, so a switch that defaults ON - the setup writes
              SAGUARO_DENSE_F32 on IQ3_S - still gets a real off arm)
  read_at     where the switch is read: "engine" (the engine reads it at start / first dispatch), "serve"
              (serve/*.py reads os.environ per request), "config" (a run-config key, not an env: the config is
              read at start), "none" (no switch at all)
  hosts       the host classes the port is graded on ("mangonel", "mortar", "p40")
  exact       True when the port claims byte-equal answers (the greedy compare gate), False when it does not
              (the KL / agreement gate), None when no exactness question is owed
  companion   env set on BOTH arms wherever this port is in scope on that host (zerocopy-combine on the
              9070 XT: SAGUARO_FUSE_WAIT=0 on both arms or the switch silently does nothing there).  It is
              constant across a port's arms, so the A/B stays valid for every other port on that host too
  independent True when the switch may be set together with other ports' switches in ONE load (--pack);
              False when its measurement must not share a load with another switch (the planner gives it its
              own loads either way - the flag is the manager's licence, not a guard)
  gate        the ctest / parity gate the port's own report names (printed with the row; the manager runs it)
  note        what the row is, in the report's own words

The load schedule (planner `loads`), and the one fact that shapes it:

  A LOAD is one server start = one engine load (serve/qfn_engine.py spawns the engine as a child; the model
  load is the minutes-long part).  No env switch in this tree can be changed inside a running server or
  engine process - serve/server.py's apply_server_env (serve/server.py:11069) writes os.environ once, before
  the server starts, and the engine's switches are read at start or at first dispatch - so ONE LOAD CARRIES
  ONE ENVIRONMENT.  "Several toggles per load" is therefore `--pack`: with pack N, N switches are set at once
  in one load and each port's on-arm is read against the all-off baseline, which is confounded with the
  load's other toggles (the row says which); with pack 1 (the default) each load carries one toggle and
  every port's A/B is clean.  Separate loads are only owed where it must be: a config-key port (its config is
  read at start) and a port whose companion env must stand on both arms (the companion goes into every load
  of that host instead, so it costs no extra load).

  Loads, for the ports in scope:
    baseline  every switch at its off value, every companion set - the OFF arm of every switch port, and the
              single measurement of every no-switch port (they ride it: with one build and one env there is
              nothing to isolate a switch-less port with, the port_batch.py precedent)
    on/<port> the baseline plus that port's switch on - pack 1: one per switch port; pack N: the ports the
              table marks independent are chunked N at a time and a chunk's load carries all of them on
              (every other port keeps a load of its own, whatever pack says).
    config/<port>  the baseline with the port's run-config keys / engine flags set - one per config port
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
        "claim": "/tmp/gpu-status, a 'CLAIM card-138: <host> <date>' line, removed after",
        "ports": "the batch's own port (--port, default 8091); production's port is never used",
    },
    "mortar": {
        "cards": "RX 9070 XT 16 GB (gfx1201), HIP",
        "build": ("hip", "gfx1201"),
        "clocks": False,
        "clock_cmd": None,
        "prod": "the `saguaro` service stopped only if it was active (docs/RELEASE-CHECKS.md); the plan's "
                "protocol: CLAIM, unload :8080, then the batch on 8091+",
        "claim": "/tmp/gpu-status, a 'CLAIM card-138: mortar <date>' line, removed after",
        "ports": "8091 and up (the plan's clause); :8080 is production's and is unloaded, never used",
    },
    "p40": {
        "cards": "Tesla P40 24 GB (sm_61), CUDA 12.x - GPU 1 ONLY, never GPU 0",
        "build": ("cuda", "61"),
        "clocks": False,
        "clock_cmd": None,
        "prod": "ONLY its production Qwen4 server process (SIGTERM once its own log shows no request for "
                "5 min; never llama-swap's unload API); re-checked right before every run - llama-swap may "
                "reload for an in-flight request (docs/RELEASE-CHECKS.md, tools/card_tests/p40_repeatability.py)",
        "claim": "Paul's /tmp/gpu-status, a 'CLAIM card-138: p40 <date>' line, removed after",
        "ports": "the batch's own port; the config's gpu must name exactly GPU 1",
        "issues": "#14 (SAGUARO_DENSE_F32's Qwen4 dense shapes) and #15 (SAGUARO_SM61_Q8IL's one-copy "
                  "decline) - the two int-138c ports this box exists to grade",
    },
}

# ------------------------------------------------------------------------------------------------ the table
PORTS = [
    # ------------------------------------------------------------------ int-138a (SWITCH-TABLE.md, four rows)
    {"name": "mtp-draft-passes", "source": "int-138a", "branch": "saguaro/q1-port-mtp-passes",
     "switch": "SAGUARO_MTP_DRAFT_PASSES", "on": "1", "off": "0", "read_at": "engine",
     "hosts": ("mangonel", "mortar"), "exact": True, "companion": {}, "independent": False,
     "gate": "decode 2 / 4 / 8 chats greedy with =0 vs =1: the accepted tokens identical arm for arm; the "
             "throughput at 2/4/8 slots is the point (Basalt #2022 measured +1.32 / +3.23 / +6.66 %)",
     "note": "the MTP draft passes.  int-138a's table said the switch was 'nowhere yet - the machinery only'; "
             "the generate.cpp wiring landed with the batch-mtp-wiring fix (a4f7638635), which reads it "
             "default-off, so it is graded here.  The split-attention path is not reproduced by the passes and "
             "the shared expert stays a per-row loop: a divergence there is a bug, not a tuning difference"},
    {"name": "loop-guard-hesitation", "source": "int-138a", "branch": "saguaro/q1-port-loop-guard-hesitation",
     "switch": "SAGUARO_LOOP_GUARD_HESITATION", "on": "1", "off": "0", "read_at": "serve",
     "hosts": ("mangonel",), "exact": True, "companion": {}, "independent": True,
     "gate": "(a) no hesitation line on a real model's normal thinking, (b) the stub-loop repro closes with "
             "the model's own end-of-thinking token and the second call's sampling is identical to the first's "
             "(serve/test_loop_guard.py pins this off-card), (c) decode tok/s =1 vs the off default",
     "note": "the loop guard's hesitation close.  serve/loop_guard.py's hesitation_on() (an os.environ read "
             "the engine-source scan does not cover), routed through SERVER_ENV so the config's env block "
             "reaches it.  The guard's master switch SAGUARO_LOOP_GUARD is untouched: with it off no "
             "hesitation is built whatever this says.  The score's every-128-tokens rescan must not measurably "
             "slow decode"},
    {"name": "mtp-q4-minp", "source": "int-138a", "branch": "saguaro/q1-port-mtp-q4",
     "switch": None, "on": None, "off": None, "read_at": "config",
     "config_keys": {"mtp_q4": "head", "spec_min_p": "0.5"},
     "config_args": [("--mtp-q4", "head"), ("--spec-min-p", "0.5")],
     "hosts": ("mangonel", "p40"), "exact": False, "companion": {}, "independent": False,
     "gate": "the engine's own figures (its serve lines' decode tok/s, the draft-acceptance figures); the "
             "start proof is the serve line's spec_min_p= matching the arm's config; any answer diff is "
             "REPORTED, not failed",
     "note": "the mtp_q4 / spec_min_p RUN-CONFIG KEYS (serve/models.py's QFN_KEYS), not env switches: they "
             "write the engine flags --mtp-q4 (all|proj|head) and --spec-min-p that the engine already reads.  "
             "A config is read at start, so each arm is its own load.  Upstream's numbers are sm_86; our Q8G "
             "path already changes the Q8_0 mix on Turing, so the A/B decides.  The config must run the MTP "
             "drafter (--mtp with drafting on)"},
    {"name": "df2-ring-one", "source": "int-138a", "branch": None,
     "switch": None, "on": None, "off": None, "read_at": "none",
     "hosts": (), "exact": None, "companion": {}, "independent": False, "gate": "nothing owed",
     "note": "the audit's report-and-stop branch: DFlash2's ring commit is already one kv_ring_kernel launch "
             "per layer per batch commit on both commit paths, and the per-slot shape cannot exist for DFlash2 "
             "(the load gate refuses --batch).  No code, no switch, no test owed"},

    # ------------------------------------------------------------------ int-138b (REPORT-int-138b.md section 3)
    {"name": "ple-reopen-hang", "source": "int-138b", "branch": "saguaro/q1-port-ple-reopen-hang",
     "switch": None, "on": None, "off": None, "read_at": "none",
     "hosts": ("mangonel", "mortar", "p40"), "exact": None, "companion": {}, "independent": False,
     "gate": "the engine build only - the module is CPU/disk and its selftest ran off-card",
     "note": "unconditional fix (the max_inflight ordering); no new SAGUARO_ key, so nothing to A/B.  Its row "
             "rides the baseline load's numbers and says so"},
    {"name": "sampler-nan-temp", "source": "int-138b", "branch": "saguaro/q1-port-sampler-nan-temp",
     "switch": None, "on": None, "off": None, "read_at": "none",
     "hosts": ("mangonel", "mortar", "p40"), "exact": True, "companion": {}, "independent": False,
     "gate": "ctest -R '^sampler_parity' when the engine is next on a card (fixture 19's NaN/tiny-temperature "
             "greedy pin) - recommended, not a gate",
     "note": "unconditional routing fix; t <= 0 and t > FLT_MIN are byte-identical, so the greedy compare over "
             "the batch's own arms is the check"},
    {"name": "logit-bias-key", "source": "int-138b", "branch": "saguaro/q1-port-logit-bias-key",
     "switch": None, "on": None, "off": None, "read_at": "none",
     "hosts": (), "exact": None, "companion": {}, "independent": False, "gate": "no card owed",
     "note": "unconditional .9g at both key sites; serve-side, CPU-only tests ran off-card.  No card owed - "
             "the row exists so the table says so instead of leaving the port unlisted"},
    {"name": "lane-mgpu-race", "source": "int-138b", "branch": "saguaro/q1-port-lane-mgpu-race",
     "switch": None, "on": None, "off": None, "read_at": "none",
     "hosts": ("mangonel",), "exact": None, "companion": {}, "independent": False,
     "gate": "a 2-GPU box: ling with --gpus 0,1, pipelined prefill live (8k+ token prompts, no --ep-prefill), "
             "experts not host-pinned or SSD-backed, 10-20 prompts back to back; pass = no SIGSEGV/crash/"
             "restart, answers sane, the fetch counters (ram_fetch/ssd_fetch/cpu_lane/admitted) move; then the "
             "single-GPU arm (--gpus 0); optionally ctest -R hy4_lane_concurrent_test",
     "note": "unconditional call mutex + atomic stats counter.  The trigger regime needs two cards and the "
             "ling engine, which this batch's Qwen4 config does not run: the row is the regime's recipe, and "
             "the baseline's own numbers are not the gate"},
    {"name": "iq1s-shiftmask", "source": "int-138b", "branch": "saguaro/q1-port-iq1s-shiftmask",
     "switch": None, "on": None, "off": None, "read_at": "none",
     "hosts": ("mangonel", "mortar", "p40"), "exact": True, "companion": {}, "independent": False,
     "gate": "mmq_qwen4_parity (the load-bearing regression gate), iq_parity + iq_multi_parity (26 of the 28 "
             "sites bitwise old-vs-new), prefill_fused_moe_test; no KL gate owed (bit-exact by construction)",
     "note": "unconditional read replacement (the IQ1_S shift-and-mask extraction), bit-exact by "
             "construction.  The timing arm needs an IQ1_S pack on the config's engine; without one the row "
             "reads neutral by construction and says so"},
    {"name": "schema-refs", "source": "int-138b", "branch": "saguaro/q1-port-schema-refs",
     "switch": "SAGUARO_SCHEMA_REFS", "on": "1", "off": "", "read_at": "serve",
     "hosts": ("mangonel", "mortar", "p40"), "exact": True, "companion": {}, "independent": True,
     "gate": "nothing on card - serve-side, and both CPU arms are pinned by serve/test_responses_schema.py",
     "note": "tool-call argument repair by schema: any value not in '' / '0' is on (serve/response_schema.py)."
             "  A serve-side read, so it needs no engine reload in principle - but the server reads its own "
             "os.environ, which the batch cannot change in a running process, so it is loaded like the rest"},
    {"name": "convcache-publish", "source": "int-138b", "branch": "saguaro/q1-port-convcache-publish",
     "switch": None, "on": None, "off": None, "read_at": "none",
     "hosts": ("mangonel", "mortar", "p40"), "exact": None, "companion": {}, "independent": False,
     "gate": "the engine build (the touched header is host-only and in generate.cpp's include chain); the two "
             "conversation tests ran off-card",
     "note": "unconditional transactional put.  SAGUARO_BUILD_CONVERSATION_TESTS is a build option for the "
             "test target only, not a port switch"},
    {"name": "save-pingpong", "source": "int-138b", "branch": "saguaro/q1-port-save-pingpong",
     "switch": None, "on": None, "off": None, "read_at": "none",
     "hosts": ("mangonel", "mortar", "p40"), "exact": True, "companion": {}, "independent": False,
     "gate": "an on-card save smoke with --session-dir (the restart-saves `disk` step's shape), reporting the "
             "save's MB/s line if the engine logs it",
     "note": "'there is no switch and none is owed' (the port's review): the ping-pong FileSink's bytes are "
             "identical by construction, so every existing save/restore check is the check"},
    {"name": "session-ladder", "source": "int-138b", "branch": "saguaro/q1-port-session-ladder",
     "switch": None, "on": None, "off": None, "read_at": "none",
     "hosts": (), "exact": None, "companion": {}, "independent": False, "gate": "nothing owed",
     "note": "audit-only, no code: the port does not apply to this tree"},
    {"name": "q8v70-turing", "source": "int-138b", "branch": "saguaro/q1-port-q8v70-turing",
     "switch": None, "on": None, "off": None, "read_at": "none",
     "hosts": ("mangonel",), "exact": None, "companion": {}, "independent": False,
     "gate": "optional: cmake --build build --target q8_gemv_bench, then ./build/q8_gemv_bench --cols 2,3,4 "
             "--ab, expecting Q8G to take every n_out >= 2048 shape bitwise",
     "note": "audit-only, no code: the PR's STRATA_Q8_V70 does not exist in this tree"},
    {"name": "zerocopy-combine", "source": "int-138b", "branch": "saguaro/q1-port-zerocopy-combine",
     "switch": "SAGUARO_ZERO_COPY_COMBINE", "on": "1", "off": "0", "read_at": "engine",
     "hosts": ("mangonel", "mortar", "p40"), "exact": True,
     "companion": {"mortar": {"SAGUARO_FUSE_WAIT": "0"}}, "independent": False,
     "gate": "native_multi_parity ('native_multi_parity OK', the new hits-added line bitwise, 8 cases); then "
             "the 0-ULP parity A/B on T4 and P40 RAM-expert decode, --expert-cache pinned for both arms, "
             "tokens/logits bitwise; then the decode tok/s A/B, same two arms",
     "note": "verify.cpp's zero_copy_combine_on (atoi != 0), NEUTRAL in the repeatable registry.  On the "
             "9070 XT it needs SAGUARO_FUSE_WAIT=0 on BOTH arms or it silently does nothing there (fuse_wait_on "
             "defaults on for gfx12) - that companion is therefore set in every load of that host, which keeps "
             "every other port's A/B on mortar valid too.  House rule: default on only if exact AND faster; "
             "until then it stays off as shipped"},

    # ------------------------------------------------------------------ int-138c (the two rows already on it)
    {"name": "q8il-onecopy", "source": "int-138c", "branch": "saguaro/q1-q8il-onecopy",
     "switch": "SAGUARO_SM61_Q8IL", "on": "1", "off": "0", "read_at": "engine",
     "hosts": ("p40",), "exact": True, "companion": {}, "independent": False,
     "gate": "mmvq_il_parity's Q8_0 cases on the card (bitwise, every T and rows choice) and the engine case "
             "with its expected log lines; the decline is logged once ('the interleaved Q8_0 kernel declines "
             "the one-copy matrices')",
     "note": "issue #15.  Off on sm_61 since 1.3.6 (the p40-nonfinite-136 blocker); 1.3.8 fixes the cause (a "
             "one-copy packed matrix walked as GGUF blocks).  THE SWITCH DOES NOTHING FOR ONE-COPY MATRICES - "
             "their rows run the packed kernel whatever it says - so on the Qwen4 Pascal default (SAGUARO_Q8_"
             "ONE_COPY) the arm reads neutral BY CONSTRUCTION; the =1 arm only means something where the "
             "weights are two-copy (SAGUARO_Q8_PACKED=1 or SAGUARO_Q8_ONE_COPY=0).  The engine's 'saguaro q8 "
             "rows sm61:' line is the fire proof"},
    {"name": "p40-dense-f32", "source": "int-138c", "branch": "saguaro/q1-p40-dense-f32-default",
     "switch": "SAGUARO_DENSE_F32", "on": "1", "off": "0", "read_at": "engine",
     "hosts": ("p40",), "exact": True, "companion": {}, "independent": False,
     "gate": "gemm_f32_parity's Qwen4 shape set on the box's own cuBLAS first (the parity gate), then the "
             "read A/B (the report's p40_sweep.sh --only SAGUARO_DENSE_F32=1 READ_CTX 8192/32768 PAIRS=1 "
             "CONTEXTS=0), the route's stderr line as the fire proof, the identity-hash + read-delta decision",
     "note": "issue #14: the three Qwen4 dense shapes (8192x2048, 4096x2048, 2048x4096) in gemm_f32_parity's "
             "second set, under geo::select(true) - a set under the wrong geo takes min_t 0 and passes "
             "vacuously.  The route runs the measured dense shapes' FP16-operand GEMMs as cublasSgemm on exact "
             "FP32 copies where cuBLAS 12.4 picks its slow maxwell_sgemm_fp16_64x64; bitwise the FP16 call at "
             "the taken sizes is a measurement of that library.  The setup writes the switch on IQ3_S only, so "
             "the baseline load writes =0 explicitly.  docs/SETTINGS.md has no row for it yet (the landing "
             "owes it)"},

    # ------------------------------------------------------------------ the plan's placeholder
    {"name": "engram-table-bf16", "source": "later", "branch": None,
     "switch": None, "on": None, "off": None, "read_at": "none",
     "hosts": ("mangonel", "mortar", "p40"), "exact": None, "companion": {}, "independent": False,
     "gate": "nothing yet - plans/later/engram-table-bf16 is not in this tree",
     "note": "PLACEHOLDER ONLY, as the plan asks: the Engram-table speed arm.  The plan names "
             "plans/later/engram-table-bf16, which this tree does not carry (no plans/ folder), so the arm is "
             "listed, planned and printed, and never measured: its row says PLACEHOLDER and the runner skips "
             "it.  When that plan lands, its switch (or its build) goes in this row like any other"},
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
        self.kind = kind                  # baseline | on | config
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


def loads(host: str, rows: list, pack: int = 1, reps: int = 1) -> list:
    """The load schedule for `rows` on `host`.

    baseline  every in-scope switch at its off value + this host's companions: the OFF arm of every switch
              port and the single measurement of every no-switch port.
    on/<port> the baseline plus the port's switch on.  pack 1: one load per switch port (clean).  pack N: the
              switch ports are chunked N at a time and a chunk's load carries all of them on - fewer loads,
              each port's on-arm confounded with its chunk-mates (the row's note says which).
    config/<key>  the baseline with the port's run-config keys / engine flags (a config is read at start).

    A port whose companion must stand on both arms costs no extra load: its companion is in `companions`, so
    it is in the baseline and in every on-load already."""
    pack = max(1, int(pack))
    comp = companions(host, rows)
    switch_rows = [p for p in rows if p["read_at"] in ("engine", "serve") and p["switch"]]
    config_rows = [p for p in rows if p["read_at"] == "config"]
    none_rows = [p for p in rows if p["read_at"] == "none"]

    base_env = dict(comp)
    for p in switch_rows:
        base_env[p["switch"]] = p["off"] if p["off"] is not None else ""
    out = [Load("baseline", "baseline", base_env,
                ports=[p["name"] for p in switch_rows] + [p["name"] for p in none_rows],
                note="every switch at its off value" + (" + the host's companions" if comp else ""))]

    # the on-loads: one toggle per load at pack 1, a chunk per load above it.  A port the table marks
    # independent=False keeps a load of its own even when packed - sharing is the table's licence, not a guess.
    # At pack 1 EVERY switch port gets its own load (the independent flag only ever licenses sharing).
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

    for p in config_rows:
        out.append(Load(f"config/{p['name']}", "config", dict(comp),
                        config_keys=p.get("config_keys"), config_args=p.get("config_args"),
                        ports=[p["name"]],
                        note="the run-config keys / engine flags this port's arms need (a config is read at "
                             "start, so it cannot share a load)"))
    return out


def schedule_text(host: str, rows: list, pack: int = 1, reps: int = 1) -> str:
    """The schedule as the manager reads it: one line per load."""
    lines = [f"schedule for {host}: {len(loads(host, rows, pack, reps))} loads (pack {pack}, {reps} rep(s) "
             f"of the arms per load)"]
    for ld in loads(host, rows, pack, reps):
        lines.append(f"  {ld.name:28s} {ld.env_text()}")
        lines.append(f"      carries: {', '.join(ld.ports) or '-'}")
        lines.append(f"      {ld.note}")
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
                print(f"{p['name']:22s} {p['source']:9s} {str(p['switch'] or '-'):28s} "
                      f"{p['read_at']:7s} hosts={','.join(p['hosts']) or '-':24s} "
                      f"exact={'y' if p['exact'] else ('n' if p['exact'] is False else '-')}")
                print(f"    {p['note']}")
        return 0

    rows = in_scope(a.host, only, drop)
    if a.json:
        print(json.dumps([ld.as_dict() for ld in loads(a.host, rows, a.pack, a.reps)], indent=1))
    else:
        print(schedule_text(a.host, rows, a.pack, a.reps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())