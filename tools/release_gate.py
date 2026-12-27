"""tools/release_gate.py - the deployment gate (docs/RELEASE-CHECKS.md): a real stock deployment of the candidate
on the four test hosts before any release.  Every release - hotfixes included - starts as a prerelease, and the
early test builds are BETAS: vX.Y.Z-beta.N (VERSION X.Y.Z-beta.N, `gh release create --prerelease`) is where a
build under test goes, while an rc (vX.Y.Z-rcN) is only a build we would ship as-is if it passes.  This tool
deploys a candidate with the STOCK commands into the beta install (/opt/llm/saguaro-beta - a second install beside
production: around the steps that load a model production is stopped and ALWAYS restored - the plan gate-prod-stop
- but the gate never writes into the production install, nor uses its ports), runs the gate's per-host steps over
ssh, and records a PASS / FAIL / AWAY table with which kind of prerelease ran recorded in every row.  The
release-ready check (--release, and the table's release-ready line) requires an RC whose full gate - the soak step
included - passed on every host: a beta is refused.

    python tools/release_gate.py <host> <ref> [--dry-run]        # the gate's steps on one host, over ssh
    python tools/release_gate.py <host> <ref> --only soak        # only the named steps (gate order kept, the
                                                                 # run recorded partial - passes of the same
                                                                 # commit from several runs add up)
    python tools/release_gate.py <host> <ref> --skip-steps page  # the gate without the named steps
    python tools/release_gate.py <host> <ref> --away "reason"    # record the host AWAY, run nothing
    python tools/release_gate.py --table [ref]                   # the recorded PASS / FAIL / AWAY table
    python tools/release_gate.py --release <rc-tag>              # the release commands - ONLY for an rc whose
                                                                 # full gate (the soak included) passed

`<host> <ref>` is also the "test release": any ref (a feature branch, a commit) is deployed into the beta install
with the stock commands on every host to verify it is operational - card tests run against the beta install's
server, not a dev tree's binary.  Hosts: mangonel (4x T4, CUDA 13, AVX1, llama-swap), mortar (RX 9070 XT, HIP),
paul (Tesla P40, sm_61, CUDA 12 - the toolkit that broke 1.2.14's build), mac (Apple Silicon, Metal), win (the
Windows 11 VM on mortar - the Windows source builds' host, no GPU passthrough yet).

Each host, in order (each step's exit code is its verdict; a FAIL stops the host's run):
  update        the stock install/update: clone when missing, fetch, checkout <ref>, ./saguaro.sh --yes --no-start
  stock-start   a FRESH ./saguaro.sh --config <install config> --port <gate port> (never an already-up server,
                never serve/server.py directly), waited for on /health, one chat, stopped; on a host with a
                second card, also a copy of the config with "gpu": [1] started on card 1
  build-log     the build/setup logs carry no stop ([X]) or error line
  report        ./saguaro.sh --report writes saguaro-report.txt
  prod-configs  tools/check_production_configs.py --install the production install (1.4 P6 item 10's gate
                check): no production config carries an override the tuning table already gives - read-only,
                the beta tree's tuning/*.toml over the production install's configs; a FAIL names the keys
                (the stock --update on production migrates them).  The win host has none of this
  served-smoke  tools/qwen4/served_smoke.py - answer / stream / thinking / tool / parallel / drafting - against
                the beta install's own server.py (--root is the install), on the gate's own port (--port, never
                production's)
  monitor       ./saguaro.sh monitor --once against the install's own server (started with the stock start when
                it is not already up, and stopped again when the gate started it)
  page          the web app, headless: tools/page_check.py against the install's own server (started with the
                stock start when it is not already up, and stopped again when the gate started it) - the chat,
                Models, Monitor and Settings pages in headless chromium, any console error or failed request a
                FAIL; a host with no browser prints SKIP and passes (the Mac opens its page by hand)
  restart-saves tools/qwen4/saves_check.py --items disk --served: a conversation, the server restarted, the
                next turn read from disk
  long-answer   tools/qwen4/long_answer_check.py: one long answer (thinking on, --long-tokens 6000 by default -
                past the serve watchdog's 60 s wherever the engine answers slowly), then the engine log scanned
                for the watchdog's "no progress for" line (PLAN-metal-slot-watchdog's gate step: the 1.3.7-rc5
                Mac's lone chat killed 4 times mid-answer, every answer longer than the limit dying with it)
  long-ctx     tools/qwen4/long_ctx_check.py (PLAN-gate-longctx, the 12-15 RCA's item D - ref/RCA-paul-
                164k-20261215.md; per engine since the plan p0-gm-per-engine item 1): EVERY production engine
                the install carries (QFN/Qwen4, DS4, GLM - tools/config_names.py's engine_plan, each named in
                the output), on the install's own config per engine: one conversation grown in agent-style
                turns to 200K tokens (--longctx-tokens), the max_context conversation from the per-release
                saved file when the install carries one (item 2: <beta>/longctx-session-<engine>, tools/
                prepare_long_session.py built it once per release - otherwise grown live, with a NOTE), the
                server restarted and it restored from the engine's saved-conversation folder and continued one
                turn (the needle recalled, the restore's own lines in the log), then two >=128K conversations
                at once.  Any refusal (EngineOutOfVram / EngineOutOfRam, "no free memory", "could not hold"),
                truncation (the needle gone) or finish=length below max_tokens FAILS the gate; the parsing is
                release_gate's own (longctx_refusal_lines and the verdicts below), pinned by
                tools/test_release_gate.py against the Paul 12-15 lines.  Each engine run also prints the
                impossible-config check's skip line (longctx_impossible_skip: the check is not wired into this
                step yet; force_config is withdrawn - Ken 12-17, UPDATE 1, D-041)
  ram-growth   tools/ram_growth.py run (PLAN-ram-growth-gate: rc2 passed every gate, then its engine's unexplained RAM
                grew ~20 MB an answer overnight): --ram-answers short answers (default 300) on the install's own
                server at its own slot count, prompts of mixed length and long conversations reused, then the
                engine's "host RAM ledger" lines of that run judged.  FAIL when "other" passes 4 GiB above its value
                after warm-up, or grows over 2 MB an answer over the last half (robust fit), or the lines are
                missing, or the engine restarted.  Over 300 answers the +-0.5 GiB swing of "other" fails that
                2 MB rule 11.9% of the time on a level run (PLAN-ram-gate-noise-142): when only the slope rule
                failed and the level holds, and the slope is not over 10 MB an answer - a real leak fails at once -
                the step goes on to 1000 answers on the same server and that verdict counts.  Warm-up is told from
                growth by the known pools: it ends when the named holders are full, never by "other" itself, and is
                capped (that tool's docstring).  The Mac
                and the win host have no /proc, so their engines print no ledger line: NOT-RUN, recorded as that
  load          (--load only, for the engines that changed) tools/parity_load.py --steady-s <n>
  soak          (rc tags by default; --soak forces it on any ref, --no-soak skips it; --soak-min N, 15-30,
                default 20) the install's own server started like the other steps, then
                tools/qwen4/ckpt_reuse_bench.py in a loop for N minutes: the host's slot count + 2
                conversations at once (overloaded on purpose), 12K-token system prompts, 1.5K tool results,
                5-40 s gaps, 8 turns, 1024-token answers, plus the long answer (the long_answer_check step's
                prompt, thinking on) - PASS = no request error, no engine exit/restart, no "no progress for" /
                FATAL / illegal / out of memory / signal line in the engine log, every conversation finished;
                the report carries TTFT p50/p90 first-turn vs resume and the total answers.  Its own ledger
                lines are judged by the ram-growth step's two rules too

Around the steps that load a model - served-smoke, monitor, page, restart-saves, long-answer, long-ctx, ram-growth and the load step (1.3.4: its mangonel rc1 and
mortar rc2 failed served-smoke because production was loaded beside the beta engine; Paul had to stop his Qwen4
by hand) - the gate clears production off the cards first, per host: a CLAIM line in the host's /tmp/gpu-status
(removed after), the host's agents held, production stopped, and ALWAYS restored (a trap EXIT - the script's
try/finally).  The stop waits on the server's OWN state first (plan gate-inflight-check - the log-quiet wait
cut answers under --batch, 12-10 08:31 / 09:10: 4 + 3 production answers cut, because the engine writes no
per-second progress then): after the hold the gate polls GET <server>/metrics until live.active == 0 and
live.queued == 0, up to 10 min, then AWAY (never stop with answers running) - mangonel through llama-swap's
/upstream/<model id>/metrics, mortar through the service's /metrics, Paul's box through his server's own port's
/metrics (read-only);  --metrics-url names one when a default is not it and --key-file holds the production
server's API key (the gate's key handling: sent as x-api-key, never printed, never written to the host).  The
log quiet check stays only as the fallback when /metrics does not answer (not loaded = nothing in flight).
mangonel: the model unloaded (llama-swap stays up), /tmp/mangonel.hold;  mortar: the saguaro
service, stopped only if it was active and started only if it was, /tmp/mortar.hold;  Paul's box: ONLY its production Qwen4 server
process (`serve/server.py ... saguaro-qwen4-35b-a3b-ud-q4_k_xl.json`, SIGTERM, wait), never llama-swap's unload
API, and the agents held with /tmp/paul.hold on mangonel (llama-swap reloads the pinned model on demand
afterwards);  the Mac runs its own gate locally: unchanged.  The holds stop no one by themselves
(plan gate-tool-fixes-1311 item 2, 12-17 mangonel: the agents' retried requests reloaded the model through
llama-swap 2 min after the unload): after the hold the gate stops the supervisor's agent runs on that host
(the opencode run processes whose -m is the host's provider) and waits until none remain, THEN unloads - the
supervisor resumes them in their sessions afterwards.  Before a model step, a card whose VRAM another process holds mostly is a FAIL
naming it (served_smoke.py already NOTEs it; the gate fails).  On Paul's box GPU 1 is re-checked right before
the step - llama-swap may reload at once for an in-flight request: stopped once more, else the host is AWAY with
the reason (the step's exit 254).

The step temp dirs do not survive the gate (PLAN-gate-tool-fixes-1311, the 12-17 rc1 gates' 63 GB / 25 GB of
session saves in /tmp): the four step tools (served_smoke, vision_smoke --saves, long_answer_check,
long_ctx_check) copy their logs to the gate's own --out dir (default <beta>/scratch/gate-out) and remove
their temp work dir - the session saves with it - on exit, on SIGINT/SIGTERM and on an exception; the gate,
before its first model step, lists any leftover /tmp/qwen4-*/ or /tmp/longctx-*/ of a previous gate that no
process holds open and deletes their sessions/ (logs kept), saying so; and before a saving model step the
session folder's filesystem must hold the step's largest save plus the engine's keep-free reserve
(SAGUARO_SESSION_KEEP_FREE_GB, 16 GB by default) - FAIL with the numbers if not, before anything loads.

An over-allocated config runs the long-ctx step with a derived VALID config (PLAN-gate-tool-fixes-1311 item
3, Ken 12-17: 2 x 512K on one P40): when the engine's load-time context check warned (read from the
install's own engine log - the monitor step loads the model with the install's config before this step),
the gate writes the same file with --max-context reduced to what the box backs into the gate's out dir and
the step runs it; the gate log names both configs.

The win host (the Windows 11 VM on mortar) has no GPU passthrough yet, so its steps are the ones that hold
without a card - the steps the 1.3.5 Windows source builds never had a gate over (a tester's RTX 3070 found the
probe PATH, the reserve and the sm_86 arch bugs).  In order:
  update        the stock install/update: clone when missing, fetch, checkout <ref>; an existing install also takes
                the stock update (saguaro.py --update --ref <ref>: every installed config's changed engines rebuilt)
  check         the stock PC check (saguaro.py --check - what START-SAGUARO.bat --check runs; the .bat itself is
                not: its `if errorlevel 1 pause` hangs an unattended run and masks the exit code behind it), with
                the card rules faked: a stand-in nvidia-smi.exe (the tester's RTX 3070: 8 GB, cc 8.6, a CUDA 13-era
                driver) compiled with the .NET Framework's own csc.exe and put at the front of PATH - the VM has no
                card, so nvidia-smi does not answer, and the check would refuse a PC with none
  setup         the stock setup up to the engine build (saguaro.py --setup --model qwen4 --yes --no-start
                --cuda-arch <n>): the card rules faked as above, --cuda-arch names the build's architectures (the
                tester's 3070's, 86, by default), and --yes takes the model download's no - the setup stops at
                "Nothing was downloaded" with the engine built.  The step then holds it to the build: the engine
                exe is there and its stamp (build/MAYA-BUILD.json) carries every architecture asked for
  build-log     the build/setup logs carry no stop ([X]) or error line - and no compiler warning line either
                (MSVC's "warning Cxxxx", clang's / nvcc's "warning: "; CMake's own "Warning:" is not one): the
                Windows builds have never been gated, and a build that warns is a FAIL here
  probe         the engine's DLL path: build/qfn/saguaro-qfn.exe --version (the engine's own word, before any GPU
                is touched) with the stamp's lib_dirs first on the search path - the rule the setup's probe runs
                under.  The tester's 0xC0000135 (a DLL not found: CUDA installed in the same session, its folder
                not on the console's PATH) fails this step with the code decoded
  update-running the stock update replacing a running engine: the engine file is held with a handle that carries
                exactly the lock a running .exe does (a write-open refused, a rename allowed - no process runs the
                engine, which would need a GPU, a model and a server), the stamp's src staled and an engine source
                touched so the update must rebuild it and its link must reach the held file, and saguaro.py
                --update --config <the gate's own config> must replace the held engine through the file-in-use rule
                (the one from before aside as <exe>.update-running) and exit 0 - a ref without the rule fails here
                (the link cannot write the held file; the update rolls back)
  served-smoke, monitor, page, restart-saves, long-answer, long-ctx, load
                the model steps - the same steps the Linux hosts run, with the install's own commands - SKIP
                (and pass) while nvidia-smi does not answer: they apply once the VM gets a GPU.  Each prints its
                SKIP line before anything else, so a cardless VM never pays for a model load

The gate passes when the rc passed on EVERY host that is available to run it: the table records each host as
PASS / FAIL / AWAY with the reason (unreachable, on hold by its owner, hardware down).  A reachable host that was
not run is a FAIL, not AWAY - --release refuses while any host has no recorded run - and at least one host must
have PASSed: a release needs basic checks that ran.  The release notes' check line (printed with the release
commands) lists which hosts the rc passed on.

Before any host is touched, the gate runs tools/check_non_linux.py on the checkout it is run from: the Mac
build's platform/ and core/ sources compiled in both worlds (the Linux definitions and the non-Linux stubs a Mac
compiles) and their symbols compared - a Linux-only signature change whose stub was not updated (12-05's
numa_bind broke the macOS link and was found only on the Mac) refuses the deployment here, on the box with the
compiler, instead of on a deploy.  The compile phases SKIP - exit 0 - on a box with no C++ compiler, but the
textual backend-definitions phase still runs and can refuse the checkout (exit 1) there too (int-1312a N4 /
check-non-linux-links: the old help said the whole check SKIPs); --dry-run prints and runs nothing, so it
never reaches the pre-check.

Then, before any host - and so before any card step - is touched, the gate runs tools/old_compiler_check.py on
the same checkout (PLAN-old-compiler-gate item 2): the tree built with the old PC's own toolchain - Ubuntu
22.04's GCC 11, CUDA 12.0, sm_61 - in a docker container (1.4.0-rc1 did not compile there, and nothing noticed
before the install on a PC with GCC 13).  A failed target refuses the deployment here; where docker does not
exist the step is NOT-RUN (a plain line, the gate proceeds - the check needs a box with docker).  Before the
step builds or compiles it checks the room of the disks it really uses - docker's data folder for its ~11.4 GB
image, the checkout's filesystem for the container's build folders - and skips (SKIPPED, never a PASS, with
the figures) when either is short (gate-disk-full-142 item 1); --skip-old-compiler leaves the step out the
same way.  --dry-run never reaches it either.

The beta install is set up once with the stock commands (its model, its own port, beside production); the gate
updates its code and runs the checks.  The served-smoke and restart-saves steps run the install's own run config
(--config, or its most recently used saguaro-*.json) on the gate's own port.

Exit code: 0 a PASS or a recorded AWAY, 1 a FAIL, 2 nothing ran (unknown host, the production
install as --beta, an unreachable host, a step's own AWAY - its exit 254 - the non-Linux stubs pre-check or the
old-compiler pre-check refusing the checkout, or --release refused).
The pure parts (the steps' command generation, the table, the release plan) need no ssh and no GPU:
tools/test_release_gate.py.
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import config_values as CV       # noqa: E402
import ram_growth                # noqa: E402  (the ram-growth step's limits)

REPO_URL = "https://github.com/ksanislo/saguaro.git"
BETA_DEFAULT = "/opt/llm/saguaro-beta"
PRODUCTION = "/opt/llm/saguaro"          # the gate never touches it, nor its ports
GATE_JSONL = "scratch/release-gate.jsonl"
# The two prerelease tag forms (the plan gate-soak-betas): a beta (vX.Y.Z-beta.N, VERSION X.Y.Z-beta.N) is an
# early test build; an rc (vX.Y.Z-rcN) is only a build we would ship as-is if it passes.  The gate deploys and
# gates both kinds and records which ran in every row; only an rc - its full gate, the soak step included,
# passed on every host - is released (soak_gaps / release_ready_line / release_plan below).
RC_TAG = re.compile(r"^v(\d+\.\d+\.\d+)-rc\d+$")
BETA_TAG = re.compile(r"^v(\d+\.\d+\.\d+)-beta\.(\d+)$")


def tag_kind(ref: str) -> str:
    """Which kind of prerelease a ref is: "rc" (a build we would ship as-is if it passes), "beta" (an early test
    build), or "" (a branch, a commit, a release tag - anything else).  The gate's record carries the kind with
    the run (run_host's rows, --away's), and the table's release-ready line reads it."""
    if RC_TAG.match(ref or ""):
        return "rc"
    if BETA_TAG.match(ref or ""):
        return "beta"
    return ""

# the four test hosts (docs/RELEASE-CHECKS.md): desc = what it is, note = the release notes' check line's words,
# said = how the table and the refusal lines name it.  The ssh alias is the host's name (the owner's ~/.ssh/config).
# aliases = the names the box answers to beyond the tools' own name: its hostname (ssh_run's here-check reads
# these - a gate started ON a box whose hostname differs from the tools' name, Paul's "paulish" for "paul", runs
# its steps locally instead of ssh'ing to a name the box does not resolve - 12-22) and any other ssh alias its
# owner's ~/.ssh/config carries.  The tools' name is always among them.
HOSTS = {
    # "arch": the host's cards as the tuning rows name them, for the prod-configs step's --arch (rc2c-nits-141
    # C5): the check then reads those cards' rows instead of probing the machine once per config - a probe that
    # fails (nvidia-smi not answering) left config_archs None and the check passing every key silently.  A host
    # with no "arch" (mac: Metal, config_archs is frozenset() with no probe) passes no --arch and probes as before.
    "mangonel": {"desc": "4x Tesla T4, CUDA 13, AVX1, llama-swap",
                 "note": "mangonel 4x T4 (CUDA 13)", "said": "mangonel",
                 "arch": ("sm_75",),
                 "cards": 4,   # (the gate's stock-start step also runs one config on the second card)
                 "aliases": ("mangonel",)},
    "mortar": {"desc": "RX 9070 XT (HIP)",
               "note": "mortar RX 9070 XT (HIP)", "said": "mortar",
               "arch": ("gfx1201",),
               "aliases": ("mortar",)},
    "paul": {"desc": "Tesla P40 (sm_61, CUDA 12 - the toolkit that broke 1.2.14's build)",
             "note": "Paul's Tesla P40 (CUDA 12)", "said": "Paul's box",
             "run_as": "llm",   # (the installs there belong to the service user: the steps run as it)
             "arch": ("sm_61",),
             "aliases": ("paul", "paulish")},   # (the box's hostname is "paulish"; the tools call it "paul")
    "mac": {"desc": "Apple Silicon (Metal)",
            "note": "Mac M2 Max (Metal)", "said": "the Mac",
            "aliases": ("mac",)},
    "win": {"desc": "Windows 11 VM on mortar (no GPU passthrough yet): the Windows source builds' host",
            "note": "mortar win11 VM (Windows source build)", "said": "the Windows VM",
            "aliases": ("win",)},
}

# The steps that load the model (the plan gate-prod-stop): around them the gate claims the cards, stops
# production and ALWAYS restores it.  The Mac runs its own gate locally: never wrapped.
MODEL_STEPS = ("stock-start", "served-smoke", "monitor", "page", "restart-saves", "long-answer", "long-ctx",
               "ram-growth", "load", "soak")   # monitor/page/ram-growth/soak start the server when none is up
# The soak step's minutes (the plan gate-soak-betas: every RC that looks ready to go gets a 15-30 minute load
# test): --soak-min N, allowed 15-30, default 20.  The step runs for rc tags by default; --soak forces it on
# any ref (a beta's run), --no-soak skips it (a beta run, or a quick rc re-check - which then makes the rc
# release-unready: release_plan requires the soak step's PASS in every host's row).
SOAK_MIN_DEFAULT = 20
SOAK_MIN_LOW, SOAK_MIN_HIGH = 15, 30


def soak_wanted(ref: str, a) -> bool:
    """Whether the soak step runs for this ref: rc tags by default (an rc is the build we would ship as-is if it
    passes - the plan's load test is for those), --soak forces it on any ref, --no-soak skips it."""
    if getattr(a, "no_soak", False):
        return False
    if getattr(a, "soak", False):
        return True
    return tag_kind(ref) == "rc"


MANGONEL_LOG = "/opt/llm/saguaro/saguaro-qwen4-35b-a3b-ud-q4_k_xl.log"   # read only: the quiet wait before the stop
STATUS_FILE = "/tmp/gpu-status"    # the host's card log: one CLAIM line per run, removed after
AWAY_RC = 254                      # a step's "cannot run here now" verdict: the host is recorded AWAY with the script's reason
# Paul's box: production is the Qwen4 server llama-swap pins (ttl 0 - it never unloads by itself).
P40_LOG = "/opt/llm/saguaro/saguaro-qwen4-35b-a3b-ud-q4_k_xl.log"   # the server's own log: the requests are its lines (llama-swap's journal does NOT log requests)
P40_CFG = "saguaro-qwen4-35b-a3b-ud-q4_k_xl.json"
# The in-flight wait (plan gate-inflight-check): the release gate's "quiet" log check cut answers under
# --batch (12-10 08:31 / 09:10: 4 + 3 production answers cut - under --batch the engine writes no per-second
# progress, so the log can be quiet while answers are running).  The stop now waits on the server's OWN state
# instead: GET <server>/metrics -> live.active == 0 and live.queued == 0, up to INFLIGHT_MIN after the agents'
# hold, then AWAY (never stop with answers running).  The log quiet check stays only as the fallback when
# /metrics does not answer (not loaded = nothing in flight).  The endpoints are the hosts' facts: mangonel's
# read goes through llama-swap's /upstream/<model id>/metrics (the swap's port and the model's id default to
# what the hosts run), mortar's to the service's port, Paul's to his server's own port (read from the
# production config, read-only);  --metrics-url names one when a default is not it, and --key-file holds the
# production server's API key (the gate's key handling: read here, sent as x-api-key, never printed, never
# written to the host).
INFLIGHT_MIN = 10          # the plan: up to 10 min after the hold, then AWAY
INFLIGHT_EVERY = 5         # the poll's own sleep, seconds (the loop counts INFLIGHT_MIN * 60 / INFLIGHT_EVERY)
MANGONEL_METRICS = "http://127.0.0.1:8080/upstream/qwen4-35b-a3b/metrics"   # (llama-swap's default port, the model's llama-swap id)
# mangonel's model comes off the cards through llama-swap's own unload call: llama-swap itself is never stopped - it also
# carries live sessions to the other hosts.  It loads the model again on the next request.
MANGONEL_UNLOAD = "http://127.0.0.1:8080/api/models/unload/Qwen4-35B-A3B-UD-Q4_K_XL"
MANGONEL_KEY_FILE = "$HOME/.config/llama-swap-claude-key"                   # (on the host; read there, never printed)
MORTAR_METRICS = "http://127.0.0.1:8080/metrics"                            # (the service's port: the setup's default)
# The hold that keeps the agents off during Paul's box's model steps: the agents that manage Paul's box run
# on mangonel (the plan: /tmp/paul.hold on mangonel), so the gate touches and removes it over ssh to mangonel
# around each of those steps (run_host).  mangonel's own hold (/tmp/mangonel.hold) is inside its step's script.
PAUL_HOLD = ("mangonel", "/tmp/paul.hold")


def _hold_take_script(path: str) -> str:
    """Take a .hold over ssh (Paul's hold, run_host's): touch it only when this run creates it, saying
    "created" / "preexisting" so the caller removes it only when it created it - a hold another run
    already had (its agents still held) must survive this run's end."""
    return (f"if [ -e {path} ]; then echo preexisting; "
            f"else touch {path} && echo created; fi")


def _hold_owned(rc: int, out: str) -> bool:
    """Whether a _hold_take_script call created the hold (its "created" line, exit 0)."""
    return rc == 0 and "created" in (out or "").splitlines()

# ------------------------------------------------- the step temp dirs and the session folder (plan gate-tool-fixes-1311 item 1)
#
# The 12-17 aborted rc1 gates left 63 GB (mangonel tmpfs) and 25 GB (mortar tmpfs) of session saves in
# /tmp/qwen4-*/ and /tmp/longctx-*/; the rc2 gates' session folder cap then fell to ~0 and restart-saves /
# long-ctx failed.  The fix has three parts: the step tools remove their own temp dir on exit / SIGINT /
# SIGTERM / an exception (tools/qwen4/workdir.py - the logs copied to the gate's --out dir first, the session
# saves deleted with the folder); the gate lists any leftover of a previous gate before its first model step
# (not in use: no process has it open) and deletes their sessions/ (logs kept), saying so; and before a model
# step the session folder's filesystem is checked to hold the step's largest save plus the engine's keep-free
# reserve - FAIL with the numbers if not, before anything loads.
LEFTOVER_PREFIXES = ("qwen4-", "longctx-")   # the step tools' temp folder prefixes under /tmp
KEEP_FREE_GB = 16        # the engine's session-folder floor (session_dir.hpp's kDirKeepFree; the host's
                         # SAGUARO_SESSION_KEEP_FREE_GB overrides it, as it overrides the engine's own)
# The step's largest session save, a conservative planning figure in MiB: the long-ctx step grows 200K-token
# conversations and saves each one whole with its checkpoints (4 GiB rounds that up generously); the other
# saving steps save short conversations.  Steps whose session folder is the install's own (not the tool's
# temp dir under /tmp) are not here: monitor, page, soak, load.
STEP_SAVE_MIB = {"served-smoke": 512, "restart-saves": 1024, "long-answer": 512, "long-ctx": 4096}

# The plan's disk-space margin (PLAN-g4-pressure-cleanup): a check that runs a saving step is refused BEFORE it
# starts when the filesystem holding the step's session saves has less than (the step's expected saves + this
# margin) free - the clear refusal instead of a misleading FAIL mid-run, when the session saves refuse on a
# full disk (12-22: the G4 mortar-pressure step left 124 GB of saves behind and a full disk then failed
# g4-saves, "auto session cap 0 MiB").  Distinct from KEEP_FREE_GB (the engine's own session-folder floor,
# session_dir.hpp's kDirKeepFree, 16): this is the plan's conservative planning margin for the pre-check that
# save_room_precheck generates - the two checks answer different questions (will the engine take these saves /
# is there room to run the step at all without filling the disk).
SAVE_CHECK_MARGIN_GB = 20


def leftover_session_dirs(tmp, busy=None) -> list:
    """The leftover /tmp/qwen4-*/ /tmp/longctx-*/ work dirs of a previous gate under `tmp` that carry a
    sessions/ folder and no process holds open (`busy`: callable(path) -> True when in use - the gate's scan
    checks /proc's cwd and fds; the tests fake it).  Sorted.  Their logs are kept - only their sessions/ is
    removed (clean_leftovers does that, the plan's block the gate runs before its first model step)."""
    tmp = Path(tmp)
    out = []
    if not tmp.is_dir():
        return out
    for d in sorted(tmp.iterdir()):
        if not d.is_dir() or not any(d.name.startswith(p) for p in LEFTOVER_PREFIXES):
            continue
        if not (d / "sessions").is_dir():
            continue
        if busy is not None and busy(d):
            continue
        out.append(d)
    return out


def clean_leftovers(tmp, busy=None) -> list:
    """leftover_session_dirs with each one's sessions/ removed (the logs kept), saying so - the plan item 1's
    cleanup the gate's generated block runs on the host.  Returns the cleaned dirs, sorted."""
    removed = []
    for d in leftover_session_dirs(tmp, busy):
        shutil.rmtree(d / "sessions", ignore_errors=True)
        removed.append(d)
    return removed


def room_for_saves(free_kib: int, save_mib: int, keep_free_gb: int) -> tuple:
    """(ok, free_kib, need_kib): the session folder's filesystem holds the step's largest save plus the
    engine's keep-free reserve (the plan item 1's check before anything loads; the generated block reads the
    free figure with df, this is the arithmetic pinned)."""
    need_kib = (save_mib + keep_free_gb * 1024) * 1024
    return free_kib >= need_kib, free_kib, need_kib


def disk_full_message(path: str, free_mib: int, need_mib: int | None = None) -> str:
    """The one wording for a full disk, with the path (gates-small-141 point 3): a saving step on a full
    disk says this - never "the cards are held" (a card_hold failure) or "does not build on an old PC"
    (an old-compiler failure).  The generated blocks inline the same wording with $GATE_SAVE_DIR / the
    df figure (shell, not this helper); this pins the shape the tests check."""
    msg = f"disk full at {path}: {free_mib} MiB free"
    if need_mib is not None:
        msg += f" ({need_mib} MiB needed)"
    return msg


def disk_full_in(text: str) -> bool:
    """A no-space failure in tool output (the daemon's / a write's wording), as opposed to a real failure."""
    low = (text or "").lower()
    return "no space left" in low or "enospc" in low or "disk full" in low


# ------------------------------------------------- stopping the host's agents before the unload (plan gate-tool-fixes-1311 item 2)
#
# 12-17 mangonel: the gate unloaded production while the host's agents still had open sessions - their
# retried requests reloaded the model through llama-swap 2 min later and the gate's own server found 15 MiB
# free (the monitor step FAIL).  The hold file alone stopped no one.  After the hold the gate now stops the
# supervisor's agent runs on that host - the opencode run processes whose -m is the host's provider (the
# provider ids name their host) - and waits until none remain, THEN unloads; the supervisor resumes them in
# their sessions afterwards.  Same for /tmp/mortar.hold on mortar (set it, stop mortar's agents, remove it
# after).  The selection is agent_stop_pids below (pinned by tools/test_release_gate.py against fake ps
# output); the generated block runs it through the install's own python (the house idiom: the soak step's
# scripts import release_gate the same way - the install is a checkout of this tree).
def agent_stop_pids(ps_text: str, host: str) -> list:
    """The supervisor's agent runs on `host` to stop before its production is unloaded (the plan item 2): the
    opencode run processes whose -m names this host's provider - the provider ids name their host
    (-m mangonel-..., -m=mortar-...; matched case-insensitively, the host name within the -m value).
    `ps_text` is `ps -eo pid=,args=`'s output; returns (pid, args) pairs in ps order.  The gate's own
    processes never match: the ssh bash and the ps/python pipeline carry neither "opencode" nor a -m."""
    out = []
    host_l = host.lower()
    for ln in ps_text.splitlines():
        ln = ln.strip()
        if not ln or "opencode" not in ln.lower():
            continue
        parts = ln.split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        pid, args = parts
        m = re.search(r"(?:^|\s)-m[= ](\S+)", args)
        if m and host_l in m.group(1).lower():
            out.append((int(pid), args))
    return out


# ------------------------------------------------- the over-allocated config (plan gate-tool-fixes-1311 item 3)
#
# Ken 12-17: the config the gate is given can be over-allocated for the box - Paul's 2 x 512K on one P40 -
# and the engine's load-time context check warns (generate.cpp: "the configured --max-context %lld is not
# guaranteed at load: ... it holds %lld or less for all of them together" and "the guaranteed context is
# %lld of the configured %lld cells ... lower --max-context to %lld at setup").  The gate reads the warning
# from the load log (the install's own engine log - the monitor step loads the model with the install's
# config before the long-ctx step), derives a VALID config - the same file with --max-context reduced to
# what the box backs - into the gate's out dir, and the long-ctx step runs it; the gate log names both
# configs.  The parsing and the derivation are pure (overalloc_advice / derive_overalloc /
# derive_longctx_config), pinned by tools/test_release_gate.py against Paul's case.
# The engine's own warning words (the last line wins each figure):
OVERALLOC_TOTAL_RE = re.compile(r"it holds (\d+) or less for all of them together")
OVERALLOC_CARD_RE = re.compile(r"the guaranteed context is (\d+)")   # (the per-card warning's "(the
                                                                     #  guaranteed context is %lld cells)"
                                                                     #  and the load line's "... is %lld of
                                                                     #  the configured %lld cells" alike)
OVERALLOC_LOWER_RE = re.compile(r"lower --max-context to (\d+)")


def overalloc_advice(text: str) -> dict:
    """The engine's load-time over-allocation warning's figures: total - what the box holds for all
    conversations together (the RAM check's warning); card - the guaranteed context per conversation the
    card backs (the per-card warning); lower_to - the engine's own --max-context advice.  Last line wins
    each; all None when the log carries no warning (the config is not over-allocated, or the engine printed
    none - e.g. the load the log carries was not this config's)."""
    total = card = lower_to = None
    for m in OVERALLOC_TOTAL_RE.finditer(text):
        total = int(m.group(1))
    for m in OVERALLOC_CARD_RE.finditer(text):
        card = int(m.group(1))
    for m in OVERALLOC_LOWER_RE.finditer(text):
        lower_to = int(m.group(1))
    return {"total": total, "card": card, "lower_to": lower_to}


def _flag_value(args: list, flag: str):
    """The value of `flag` in an engine-args list (the value must precede the list's end - the same rule
    long_ctx_check.read_max_context uses), None when the flag is not there."""
    if flag in (args or [])[:-1]:
        try:
            return (args or [])[(args or []).index(flag) + 1]
        except (ValueError, IndexError):
            return None
    return None


def derive_overalloc(args: list, parallel: int, advice: dict) -> dict | None:
    """The derived VALID config's figures (plan item 3): None when there is nothing to derive (no warning,
    no --max-context to reduce, or the configured context already fits).  --max-context reduced to what the
    box backs per conversation: the box's whole-conversations figure split over the configured parallel,
    capped by the card's guaranteed context and the engine's own --max-context advice (both per-conversation
    figures, taken at the engine's word - the warning is the engine's verdict on the configured batch);
    parallel unchanged (the split already counts the conversations at once, and the engine's own advice
    only lowers --max-context).  Returns (args, parallel, ctx, configured, why)."""
    raw = _flag_value(args, "--max-context")
    try:
        configured = int(raw)
    except (TypeError, ValueError):
        return None
    caps, why = [], []
    if advice.get("total"):
        caps.append(max(1, int(advice["total"]) // max(1, parallel)))
        why.append(f"the box holds {advice['total']} cells for all conversations together "
                   f"(split over {max(1, parallel)} at once)")
    if advice.get("card"):
        caps.append(int(advice["card"]))
        why.append(f"the card guarantees {advice['card']} cells per conversation")
    if advice.get("lower_to"):
        caps.append(int(advice["lower_to"]))
        why.append(f"the engine advises --max-context {advice['lower_to']}")
    if not caps:
        return None
    ctx = min(caps)
    if ctx >= configured:
        return None
    new_args = list(args)
    new_args[new_args.index("--max-context") + 1] = str(ctx)
    return {"args": new_args, "parallel": max(1, parallel), "ctx": ctx, "configured": configured,
            "why": "; ".join(why)}


def derive_longctx_config(cfg_path, log_path, out_path):
    """The long-ctx step's derived config (plan item 3): read the config and the engine log (the install's
    own - the monitor step's load wrote its over-allocation warning into it); over-allocated: write the
    derived VALID config - the same file with --max-context reduced to what the box backs
    (derive_overalloc) - to out_path and return its path; else None (nothing to derive: the config is not
    over-allocated, the log carries no warning, or it cannot be read - the step then runs the given config
    and, if the box truly cannot hold it, the step's own refusals fail it, which is the gate's point).
    Two caveats (gate-tool-fixes-1311 #5): the warning read is the install log's NEWEST (append-only,
    last line wins each figure), so if the monitor step found the server already up it may be an earlier
    load's, with a different config; and a config with no "log" key reads no warning at all - the step
    NOTEs that and runs the config as given."""
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    host, parallel = CV.is_model_host(cfg), CV.parallel_of(cfg)
    args = ["--max-context", str(CV.context_of(cfg, 0))] if host else list(cfg.get("args") or [])
    text = ""
    if log_path:
        try:
            text = Path(log_path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
    d = derive_overalloc(args, parallel, overalloc_advice(text))
    if d is None:
        return None
    if host:                                             # (the model host's context is a key of its own)
        CV.set_context(cfg, d["ctx"])
    else:
        cfg["args"] = d["args"]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return str(out)


# ------------------------------------------------------------------------------------------------ the steps
_BASE_LINUX_STEPS = ("update", "build-log", "report", "prod-configs", "served-smoke", "monitor", "page",
                     "restart-saves", "long-answer", "long-ctx", "ram-growth", "soak")
_BASE_WIN_STEPS = ("update", "check", "setup", "build-log", "probe", "update-running", "served-smoke",
                   "monitor", "page", "restart-saves", "long-answer", "long-ctx", "ram-growth", "soak")


def _parse_step_names(value, flag: str) -> list | None:
    """A --only / --skip-steps comma list, in input order with duplicates dropped; None when the flag was
    not given, ValueError when it names nothing."""
    if value is None:
        return None
    names = []
    for part in str(value).split(","):
        name = part.strip()
        if name and name not in names:
            names.append(name)
    if not names:
        raise ValueError(f"{flag} names no steps")
    return names


def _step_selection(a) -> tuple:
    """(only, skip) from a's --only / --skip-steps (None / [] when not given)."""
    return (_parse_step_names(getattr(a, "only", None), "--only"),
            _parse_step_names(getattr(a, "skip_steps", None), "--skip-steps") or [])


def _apply_step_selection(steps: list, only, skip: list, universe: tuple) -> list:
    """`steps` narrowed by --only (gate order kept, not input order) and then --skip-steps.  A name outside
    the host's possible steps (base + load + soak) is refused, as is a selection leaving no step."""
    if only is not None:
        unknown = [n for n in only if n not in universe]
        if unknown:
            raise ValueError(f"--only names steps this host does not have: {', '.join(unknown)}")
    unknown = [n for n in skip if n not in universe]
    if unknown:
        raise ValueError(f"--skip-steps names steps this host does not have: {', '.join(unknown)}")
    out = [s for s in steps if only is None or s[0] in only]
    if skip:
        out = [s for s in out if s[0] not in skip]
    if not out:
        raise ValueError("--only / --skip-steps leave no step to run")
    return out


def _is_partial_run(a) -> bool:
    """A run narrowed by --only or --skip-steps ran fewer steps than a full gate: recorded partial, so it
    never makes a version release-ready by itself (latest_by_host merges several partial runs)."""
    try:
        only, skip = _step_selection(a)
    except ValueError:
        return True
    return bool(only) or bool(skip)


def _full_step_set(host: str, ref: str, group: list) -> set:
    """The steps a complete gate on `host` for `ref` carries, for the partial merge: the base steps (soak
    only for an rc), plus load when any run in the group wanted it."""
    base = set(_BASE_WIN_STEPS if host == "win" else _BASE_LINUX_STEPS)
    if tag_kind(ref) != "rc":
        base.discard("soak")
    if any("load" in (r.get("steps") or {}) for r in group):
        base.add("load")
    return base


def steps_for(host: str, ref: str, a) -> list:
    """(name, shell script) per step, in the order the gate runs them - the pure command generation the tests pin.
    Every script stays inside the beta install (a.beta) and on the gate's own ports: production and its ports are
    never named - except the per-host prod-clear blocks around the model steps (the plans gate-prod-stop and
    gate-inflight-check), which name only what the plans give (the production logs, the production config's port
    for the in-flight read, the production server's command line).  A step's exit code is its verdict; a step's
    exit 254 (AWAY_RC) is the host's AWAY with the script's reason.  The win host's steps are PowerShell (the VM's
    ssh); the others are bash."""
    if host == "win":
        return steps_for_win(ref, a)
    only, skip = _step_selection(a)
    beta = shlex.quote(a.beta)
    steps = [("update", _step_update(ref, beta)),
             ("stock-start", _step_stock_start(beta, a, host)),
             ("build-log", _step_build_log(beta)),
             ("report", _step_report(beta)),
             ("prod-configs", _step_prod_configs(beta, a, host)),
             ("served-smoke", _step_served_smoke(beta, a)),
             ("monitor", _step_monitor(beta, a)),
             ("page", _step_page(beta, a)),
             ("restart-saves", _step_restart_saves(beta, a)),
             ("long-answer", _step_long_answer(beta, a)),
             ("long-ctx", _step_long_ctx(beta, a)),
             ("ram-growth", _step_ram_growth(beta, a))]
    # --only names a conditional step to run alone (--only soak on a commit, --only load): naming it
    # brings it in even when its default rule would leave it out; --no-soak still vetoes a named soak.
    if a.load or (only and "load" in only):
        steps.append(("load", _step_load(beta, a)))
    if soak_wanted(ref, a) or (only and "soak" in only and not getattr(a, "no_soak", False)):
        steps.append(("soak", _step_soak(beta, a)))
    steps = _apply_step_selection(steps, only, skip, _BASE_LINUX_STEPS + ("load",))
    # (plan gate-tool-fixes item 1: the first model step also carries the leftover scan - the previous
    #  gate's /tmp/qwen4-*/ /tmp/longctx-* dirs it no longer needs are listed and their sessions/ removed)
    first = next((i for i, (n, _) in enumerate(steps) if n in MODEL_STEPS), None)
    return [(name, _clear_around(host, ref, a, name, script, scan=(i == first)))
            for i, (name, script) in enumerate(steps)]


# ------------------------------------------------------------- the gate's own scratch on the host (tools-tmp-cleanup)
#
# The step tools remove their own work folders when they end (tools/qwen4/gate_work.py), so what is left of the
# gate's scratch on the host after a run is the work base itself (var/gate-work/, under the install being gated -
# with whatever a hard-killed step left in it), the gate's output scratch (scratch/gate-out/) and the soak step's
# (scratch/gate-soak/).  The plan tools-tmp-cleanup: they are removed after the run unless --keep-work kept them.
SCRATCH_CLEANUP_MARK = "# the gate's scratch dirs: removed after the run (--keep-work keeps them)"


def _keep_work_arg(a) -> str:
    """--keep-work's propagation to the step tools: the gate's keep flag keeps the steps' work folders too (the
    tools' own --keep-work - their paths print then), so a kept gate run keeps everything for debugging.
    getattr: the step generators are embedded by callers with a partial namespace (tools/p3_exit.py's)."""
    return " --keep-work" if getattr(a, "keep_work", False) else ""


def scratch_cleanup_script(host: str, beta: str) -> str:
    """The host's gate scratch removal, run after the run (the plan tools-tmp-cleanup).  Best effort: a missing
    install is no error (the verdict is already made), and each dir removed is named.  The win host's is
    PowerShell (its steps are)."""
    if host == "win":
        b = _psq(beta.rstrip("\\").rstrip("/") or "\\")
        return (SCRATCH_CLEANUP_MARK + "\n"
                + f"$BETA = {b}\n"
                + "if (Test-Path $BETA) {\n"
                + "  Set-Location $BETA\n"
                + "  foreach ($d in @('var\\gate-work', 'scratch\\gate-out', 'scratch\\gate-soak')) {\n"
                + "    if (Test-Path $d) {\n"
                + "      Remove-Item -Recurse -Force $d\n"
                + "      Write-Output \"the gate's scratch: removed $d\"\n"
                + "    }\n"
                + "  }\n"
                + "}\n"
                + "exit 0\n")
    return (SCRATCH_CLEANUP_MARK + "\n"
            + f"BETA={shlex.quote(beta)}\n"
            + 'cd "$BETA" 2>/dev/null || exit 0\n'
            + "for d in var/gate-work scratch/gate-out scratch/gate-soak; do\n"
            + '  if [ -d "$d" ]; then\n'
            + '    rm -rf "$d"\n'
            + "    echo \"the gate's scratch: removed $d\"\n"
            + "  fi\n"
            + "done\n")


# ------------------------------------------------------------------ clearing production off the cards (gate-prod-stop)
def _clear_around(host: str, ref: str, a, name: str, script: str, scan: bool = False) -> str:
    """The plan (gate-prod-stop): around the steps that load a model the gate claims the cards, stops production
    and ALWAYS restores it.  The Mac is never wrapped (it runs its own gate locally)."""
    if host == "mac" or name not in MODEL_STEPS:
        return script
    return _prod_wrap(host, ref, a, name, scan=scan) + script


def _prod_wrap(host: str, ref: str, a, name: str = "", scan: bool = False) -> str:
    """The block before a model step: claim the cards (a CLAIM line in the host's /tmp/gpu-status, removed after),
    hold the host's agents, stop production - once its own /metrics says nothing is in flight (plan
    gate-inflight-check) - wait for the cards to empty (PLAN-gate-wait-cards-empty), and check the cards are
    clear.  A trap EXIT restores all of it - the script's try/finally: however the step ends (pass, fail, or its
    own AWAY), production is back and the claim is gone.  The first model step's block also scans /tmp for a
    previous gate's leftover session saves (scan, plan gate-tool-fixes item 1 - it frees room before the check
    below reads it), and a saving step (STEP_SAVE_MIB) checks the session folder's filesystem has room before
    anything loads - BEFORE the card hold, so a full disk is named "disk full at <path>" by that check and
    never reaches _card_hold_block's "the cards are held" failure (gates-small-141 point 3)."""
    beta = shlex.quote(a.beta)
    return (_claim_block(ref)
            + _restore_block(host)
            + (_tmp_leftover_block() if scan else "")
            + (_save_room_block(name, beta) if name in STEP_SAVE_MIB else "")
            + _hold_block(host, a)
            + _card_hold_block(host, a, name)
            + _stop_block(host, a)
            + (_paul_recheck(beta) if host == "paul" else "")
            + _cards_wait_block(host, beta)
            + _vram_block(host))


def _claim_block(ref: str) -> str:
    """The claim: one line in the host's /tmp/gpu-status (the repo's convention - tools/ik2/claim.sh writes the
    same kind), removed by the trap after the step.  The ref is assigned plain (shlex.quote) and read back with
    $GATE_REF, so its text is never re-parsed."""
    return (f"GATE_REF={shlex.quote(ref)}\n"
            + 'GATE_CLAIM="CLAIM release-gate: $GATE_REF $(date \'+%Y-%m-%d %H:%M:%S %Z\')"\n'
            + f"touch {STATUS_FILE}\n"
            + f'echo "$GATE_CLAIM" >> {STATUS_FILE}\n')


def _card_hold_block(host: str, a, name: str = "") -> str:
    """PLAN card-hold: the card hold for the step, taken BEFORE production is stopped - from then on every
    production start on the host (llama-swap loading the model for a client, a restarted service) refuses at once
    instead of loading into the step's cards.  The beta install's own tools/card_hold.py writes it; it ends with
    this step's script ($$ - a killed step too), at its expiry (the gate's longest waits + 15 min), or in
    gate_restore; the step's own server passes it (SAGUARO_HOLD_TOKEN, exported).  Paul's box: GPU 1 only (GPU 0
    is his own).  A hold someone else has: the step fails (the cards are theirs) and the trap restores.  A beta
    without the helper (an older ref): a NOTE, the step runs as before."""
    beta = shlex.quote(a.beta)
    cards = "1" if host == "paul" else "all"
    span = (int(getattr(a, "start_timeout", 600) or 600) + int(getattr(a, "longctx_timeout", 3600) or 3600)
            + 2 * 3600 + 15 * 60)
    why = shlex.quote(f"the release gate's {name or 'model'} step")
    return ("# the card hold (PLAN card-hold): production's starts on this host refuse while the step runs\n"
            f"GATE_HOLD_PY={beta}/.venv/bin/python\n"
            f"GATE_HOLD_CH={beta}/tools/card_hold.py\n"
            'if [ -f "$GATE_HOLD_CH" ]; then\n'
            f'  GATE_HOLD_TOKEN=$("$GATE_HOLD_PY" "$GATE_HOLD_CH" take --who release-gate --reason {why}'
            f' --cards {cards} --for {span}s --pid $$) || {{ echo "FAIL: the cards are held for other work (above)"; exit 1; }}\n'
            '  export SAGUARO_HOLD_TOKEN="$GATE_HOLD_TOKEN"\n'
            'else\n'
            '  echo "NOTE: no tools/card_hold.py in the beta install: the step runs without a card hold"\n'
            'fi\n')


def _card_hold_release() -> str:
    """gate_restore's part: our card hold out again (by its token - never someone else's)."""
    return ('  if [ -n "${GATE_HOLD_TOKEN:-}" ]; then\n'
            '    "$GATE_HOLD_PY" "$GATE_HOLD_CH" release --token "$GATE_HOLD_TOKEN" 2>/dev/null || true\n'
            '  fi\n')


def _claim_release() -> str:
    """Our CLAIM line out again (the claim.sh pattern: the exact line, through a temp file)."""
    return (f'grep -vxF "$GATE_CLAIM" {STATUS_FILE} > {STATUS_FILE}.gate.$$ 2>/dev/null\n'
            f'cat {STATUS_FILE}.gate.$$ > {STATUS_FILE}\n'
            f'rm -f {STATUS_FILE}.gate.$$\n')


def _restore_block(host: str) -> str:
    """The trap EXIT's restore, per host - production back (mangonel: nothing to do, llama-swap
    loads the model on the next request; mortar: only if it was active;
    Paul: nothing to do, llama-swap reloads the pinned Qwen4 on demand), the hold out, the claim out."""
    if host == "mangonel":
        return ("gate_restore() {\n"
                # (PLAN-gate-only-142: only a hold this run created is removed - a pre-existing one
                #  belongs to another run's agents, still held)
                '  if [ "${GATE_HOLD_OWNED:-}" = 1 ]; then\n'
                "    rm -f /tmp/mangonel.hold\n"
                "  fi\n"
                + _card_hold_release()
                + _claim_release() + "}\n"
                "trap gate_restore EXIT\n")
    if host == "mortar":
        return ("gate_restore() {\n"
                '  if [ "${GATE_HOLD_OWNED:-}" = 1 ]; then\n'
                "    rm -f /tmp/mortar.hold\n"
                "  fi\n"
                + _card_hold_release() +
                '  if [ "$GATE_WAS_ACTIVE" = 1 ]; then\n'
                '    sudo -n systemctl start saguaro 2>/dev/null || echo "NOTE: the saguaro service was not started again"\n'
                "  fi\n"
                + _claim_release() + "}\n"
                "trap gate_restore EXIT\n")
    return ("gate_restore() {\n"
            + _card_hold_release()
            + _claim_release() + "}\n"
            "trap gate_restore EXIT\n")


def _hold_block(host: str, a) -> str:
    """The agents held while the cards are the gate's - and STOPPED (plan gate-tool-fixes item 2): the hold
    file alone stopped no one (12-17 mangonel: the agents' retried requests reloaded the model through
    llama-swap 2 min after the unload and the gate's own server found 15 MiB free).  After the hold the gate
    stops the supervisor's agent runs on that host (the opencode run processes whose -m is the host's
    provider - agent_stop_pids, pinned by tools/test_release_gate.py against fake ps output) and waits until
    none remain, THEN production is unloaded; the supervisor resumes them in their sessions afterwards.
    mangonel: /tmp/mangonel.hold; mortar: /tmp/mortar.hold (set it, stop mortar's agents, remove it after -
    the trap); Paul's box's agents run on mangonel and the gate holds them itself over ssh (PAUL_HOLD,
    run_host); the Mac runs its own gate locally: no hold."""
    if host not in ("mangonel", "mortar"):
        return ""
    beta = shlex.quote(a.beta)
    return (f"# hold the host's agents while the cards are the gate's, and stop them (plan\n"
            f"# gate-tool-fixes item 2: 12-17 mangonel - the hold file stopped no one; the agents'\n"
            f"# retried requests reloaded the model through llama-swap 2 min after the unload)\n"
            f"# PLAN-gate-only-142: a hold already there belongs to another run - touch it, but only a\n"
            f"# hold this run created is removed by the trap (GATE_HOLD_OWNED)\n"
            f"if [ -e /tmp/{host}.hold ]; then\n"
            f"  echo \"NOTE: /tmp/{host}.hold already existed - leaving it in place when this step ends\"\n"
            f"  GATE_HOLD_OWNED=\n"
            f"else\n"
            f"  touch /tmp/{host}.hold\n"
            f"  GATE_HOLD_OWNED=1\n"
            f"fi\n"
            f"GATE_BETA={beta}\n"
            f"GATE_PY={beta}/.venv/bin/python\n"
            "gate_agent_pids() {\n"
            "  ps -eo pid=,args= 2>/dev/null | \"$GATE_PY\" -c '\n"
            "import sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "import release_gate as RG\n"
            f"for pid, _cmd in RG.agent_stop_pids(sys.stdin.read(), \"{host}\"):\n"
            "    print(pid)' \"$GATE_BETA/tools\"\n"
            "}\n"
            "# (gate-tool-fixes-1311 M1: the selection's exit status used to be dropped by $(...) - a broken\n"
            "#  selection (the beta's python missing, or an older ref without agent_stop_pids) printed nothing\n"
            "#  and \"[ -z ] && return 0\" proceeded to the unload, silently reopening the 12-17 race; the\n"
            "#  status is kept now, and a broken selection fails loudly - a genuinely empty one still passes)\n"
            "gate_agent_selection_failed() {\n"
            "  echo \"FAIL: this host's agent selection did not run (the beta install's python, or an older ref without release_gate.agent_stop_pids) - not unloading beside agents that may still run (12-17 mangonel)\"\n"
            "  exit 1\n"
            "}\n"
            "gate_stop_agents() {\n"
            "  local pids i\n"
            "  for i in $(seq 1 24); do\n"
            "    pids=$(gate_agent_pids) || gate_agent_selection_failed\n"
            "    [ -z \"$pids\" ] && return 0\n"
            "    echo \"stopping this host's agents ($pids): SIGTERM - the supervisor resumes them in their sessions\"\n"
            "    kill $pids 2>/dev/null\n"
            "    sleep 5\n"
            "  done\n"
            "  pids=$(gate_agent_pids) || gate_agent_selection_failed\n"
            "  if [ -n \"$pids\" ]; then\n"
            "    echo \"FAIL: this host's agents still run after 2 min ($pids) - not unloading beside them: their retried requests would reload the model (12-17 mangonel)\"\n"
            "    exit 1\n"
            "  fi\n"
            "}\n"
            "gate_stop_agents\n")


def _out_block(a) -> str:
    """GATE_OUT (plan gate-tool-fixes item 1): the gate's own out dir on the host - the step tools copy their
    logs there and remove their temp work dirs (the session saves with them) on exit, on SIGINT/SIGTERM and on
    an exception.  --out names it; by default it is the beta install's scratch/gate-out (the steps' cwd)."""
    out = shlex.quote(a.out) if getattr(a, "out", None) else '"$BETA/scratch/gate-out"'
    return f"GATE_OUT={out}\nmkdir -p \"$GATE_OUT\"\n"


def _tmp_leftover_block() -> str:
    """The plan item 1's leftover scan, run before the first model step: the /tmp/qwen4-*/ /tmp/longctx-*/
    work dirs of a previous gate that no process holds open (checked through /proc's cwd and fds) are listed
    and their sessions/ removed - the logs kept - saying so.  The pure half of it (leftover_session_dirs /
    clean_leftovers) is pinned by tools/test_release_gate.py against a fake /tmp."""
    return ("# the plan gate-tool-fixes item 1: a previous (aborted) gate's step temp dirs survive in /tmp\n"
            "# with their session saves (12-17: 63 GB on mangonel's tmpfs, 25 GB on mortar's - the next\n"
            "# gate's session folder cap then fell to ~0).  List the leftovers no process holds open,\n"
            "# delete their sessions/ (logs kept), saying so.\n"
            "gate_tmp_leftovers() {\n"
            "  local d probe busy\n"
            "  for d in /tmp/qwen4-* /tmp/longctx-*; do\n"
            "    [ -d \"$d\" ] || continue\n"
            "    [ -d \"$d/sessions\" ] || continue\n"
            "    busy=''\n"
            "    # (gate-tool-fixes-1311 #3: one find pass per probe instead of forking a readlink per\n"
            "    #  /proc fd per leftover dir - the old shape was O(dirs x procs x fds) and could stall\n"
            "    #  minutes on a busy host; find reads the links itself.  -lname's glob is fnmatch\n"
            "    #  without FNM_PATHNAME, so \"$d/*\" covers the whole tree under d)\n"
            "    for probe in /proc/[0-9]*/fd /proc/[0-9]*/cwd; do\n"
            "      if [ -n \"$(find \"$probe\" \\( -lname \"$d\" -o -lname \"$d/*\" \\) -print -quit 2>/dev/null)\" ]; then\n"
            "        busy=1; break\n"
            "      fi\n"
            "    done\n"
            "    if [ -n \"$busy\" ]; then\n"
            "      echo \"NOTE a leftover work dir of a previous gate is in use - left alone: $d\"\n"
            "      continue\n"
            "    fi\n"
            "    # (gate-tool-fixes-1311 #2: the delete is checked and announced after - the old line\n"
            "    #  announced \"deleted\" before rm -rf and never checked it, so another user's leftover\n"
            "    #  left the message wrong and the room unfreed)\n"
            "    echo \"leftover of a previous gate (not in use): $d - deleting its sessions/, logs kept\"\n"
            "    if rm -rf \"$d/sessions\"; then\n"
            "      echo \"  removed: $d/sessions\"\n"
            "    else\n"
            "      echo \"  NOTE: $d/sessions could not be removed (another user's?) - the room check below is the judge\"\n"
            "    fi\n"
            "  done\n"
            "}\n"
            "gate_tmp_leftovers\n")


def _save_room_block(name: str, beta: str = "/tmp") -> str:
    """The session folder's room check (plan item 1), before a saving model step loads anything: the
    filesystem the step's session folder lives on (1.4: the step tools' work folders are under the gated
    install's var/gate-work/ - tools/qwen4/gate_work.py - so the install's filesystem) must hold the step's
    largest save (STEP_SAVE_MIB) plus the engine's keep-free reserve (KEEP_FREE_GB; the host's
    SAGUARO_SESSION_KEEP_FREE_GB overrides it, as it overrides the engine's own) - FAIL with the numbers if
    not (12-17: a tmpfs /tmp filled by earlier steps left ~0 free and the session saves were refused).  The
    arithmetic is room_for_saves, pinned by tools/test_release_gate.py."""
    save = STEP_SAVE_MIB[name]
    return ("# the plan gate-tool-fixes item 1: the session folder's filesystem must hold the step's largest\n"
            f"# save ({save} MiB) plus the engine's keep-free reserve before anything loads - 12-17: a tmpfs\n"
            "# /tmp filled by earlier steps left ~0 free and the session saves were refused\n"
            'GATE_KEEP_FREE_GB="${SAGUARO_SESSION_KEEP_FREE_GB:-16}"\n'
            'case "$GATE_KEEP_FREE_GB" in \'\'|*[!0-9]*) GATE_KEEP_FREE_GB=16;; esac\n'
            f'GATE_SAVE_DIR={beta}\n'
            'GATE_FREE_KB=$(df -Pk "$GATE_SAVE_DIR" 2>/dev/null | awk \'NR==2 {print $4}\')\n'
            'case "$GATE_FREE_KB" in \'\'|*[!0-9]*) GATE_FREE_KB=0;; esac\n'
            f"GATE_NEED_KB=$(( ({save} + GATE_KEEP_FREE_GB * 1024) * 1024 ))\n"
            "if [ \"$GATE_FREE_KB\" -lt \"$GATE_NEED_KB\" ]; then\n"
            "  echo \"FAIL: disk full at $GATE_SAVE_DIR: $((GATE_FREE_KB / 1024)) MiB free; the "
            f"{name} step needs {save} MiB for its largest save plus the engine's keep-free reserve "
            "($((GATE_NEED_KB / 1024)) MiB) - the session saves would be refused\"\n"
            "  exit 1\n"
            "fi\n")


def save_room_precheck(save_mib: int, beta: str, what: str) -> str:
    """The plan's disk-space pre-check (PLAN-g4-pressure-cleanup), generated before a check that runs a saving
    step: the filesystem holding the step's session saves (`beta` - the gated install, whose var/gate-work/
    holds the step tools' session saves, tools/qwen4/gate_work.py) must hold the step's expected session saves
    (save_mib) plus SAVE_CHECK_MARGIN_GB (20) of margin - REFUSE with the numbers BEFORE anything is claimed,
    stopped or loaded, instead of a misleading FAIL mid-run, when the session saves refuse on a full disk
    (12-22: a full disk failed g4-saves, "auto session cap 0 MiB").  `what` names the check in the refusal;
    `beta` is quoted here (the caller passes the install's path as it has it).  The arithmetic is
    room_for_saves' with the plan's margin, pinned by tools/test_release_gate.py."""
    return ("# PLAN-g4-pressure-cleanup: the filesystem holding the step's session saves must hold the step's\n"
            f"# expected saves ({save_mib} MiB) plus the plan's {SAVE_CHECK_MARGIN_GB} GiB margin before anything\n"
            "# is claimed, stopped or loaded - 12-22: a full disk then failed g4-saves, auto session cap 0 MiB\n"
            f"GATE_SAVE_DIR={shlex.quote(beta)}\n"
            'GATE_FREE_KB=$(df -Pk "$GATE_SAVE_DIR" 2>/dev/null | awk \'NR==2 {print $4}\')\n'
            'case "$GATE_FREE_KB" in \'\'|*[!0-9]*) GATE_FREE_KB=0;; esac\n'
            f"GATE_NEED_KB=$(( ({save_mib} + {SAVE_CHECK_MARGIN_GB} * 1024) * 1024 ))\n"
            "if [ \"$GATE_FREE_KB\" -lt \"$GATE_NEED_KB\" ]; then\n"
            "  echo \"REFUSED: disk full at $GATE_SAVE_DIR: $((GATE_FREE_KB / 1024)) MiB free; the "
            f"{what} check's step expects {save_mib} MiB of session saves plus the plan's {SAVE_CHECK_MARGIN_GB} "
            "GiB margin ($((GATE_NEED_KB / 1024)) MiB) - the session saves would refuse mid-run on a full disk "
            "(the 12-22 shape: 'auto session cap 0 MiB').  Fix: free space on that filesystem (a step's own "
            "session saves go when the step ends - the 124 GB / 86 GB leftovers are what filled the disk), or "
            "name a smaller expected save for this box\"\n"
            "  exit 1\n"
            "fi\n")


def _metrics_url_for(host: str, a) -> str:
    """The /metrics URL the in-flight wait reads: --metrics-url when given, else the host's default.  Paul's
    box has no default here - its script builds the URL from the production config's port (the plan: his
    server's /metrics on its port)."""
    if getattr(a, "metrics_url", None):
        return a.metrics_url
    return {"mangonel": MANGONEL_METRICS, "mortar": MORTAR_METRICS}.get(host, "")


def _inflight_wait(host: str, a) -> str:
    """The in-flight wait block of a host's prod-clear (plan gate-inflight-check), between the hold and the
    stop: the server's own /metrics says whether an answer is running (live.active / live.queued) and the stop
    happens only at 0 / 0 - up to INFLIGHT_MIN after the hold, then AWAY (AWAY_RC), never a stop that cuts an
    answer.  The log quiet check (the plan's fallback) runs only when /metrics does not answer: mangonel's and
    Paul's log checks stay as they were; mortar's plan names no log, so there a dead /metrics proceeds with a
    NOTE (the service's stop is graceful: an in-flight request is wrapped up, SAGUARO_ENGINE_WRAP_S).  The key
    (--key-file, a.prod_key) goes out as x-api-key and is never printed; the parse runs on the beta install's
    own python - a read that fails for any reason is "down", the fallback, never a false idle."""
    py = f"{shlex.quote(a.beta)}/.venv/bin/python"
    key = shlex.quote(getattr(a, "prod_key", "") or "")
    url = _metrics_url_for(host, a)
    head = ""
    if host == "paul" and not url:
        # the plan: Paul's read is his server's own /metrics on its port - the port from the production
        # config (read-only, like the log), 8080 when the config does not say
        head = (f"# Paul's in-flight read (the plan): his server's own /metrics on its port - the port\n"
                f"# from the production config (read-only), {P40_CFG} does not say it or it cannot be read:\n"
                f"# 8080\n"
                f'P40_PORT=$("{py}" -c \'import json,sys; print(json.load(open(sys.argv[1])).get("port", 8080))\' '
                f'"{PRODUCTION}/$P40_CFG" 2>/dev/null)\n'
                'case "$P40_PORT" in \'\'|*[!0-9]*) P40_PORT=8080;; esac\n'
                'GATE_METRICS_URL="http://127.0.0.1:$P40_PORT/metrics"\n')
    else:
        head = f"GATE_METRICS_URL={shlex.quote(url)}\n"
    if host == "mangonel":
        fallback = ("      # the fallback (the plan): the log quiet check, only when /metrics does not answer\n"
                    '      if [ -z "$(find "$PLOG" -newermt "-20 seconds" 2>/dev/null)" ]; then gate_inflight=1; fi\n')
    elif host == "paul":
        fallback = ("      # the fallback (the plan): the last REQUEST line's age (the housekeeping lines -\n"
                    "      # RAM pressure etc. - are not use); no log or an old last request: nothing in flight\n"
                    '      last=$(tail -c 4000000 "$P40_LOG" 2>/dev/null | grep -aE "^[0-9-]+ [0-9:.]+ '
                    '(\\[saguaro\\] done:|saguaro serve: prompt )" | tail -1 | cut -c1-19)\n'
                    '      if [ ! -f "$P40_LOG" ] || [ -z "$last" ] || [ $(( $(date +%s) - $(date -d "$last" +%s) )) '
                    '-ge 300 ]; then gate_inflight=1; fi\n')
    else:
        fallback = ("      # the plan names no log for mortar: a dead /metrics proceeds with the stop - the\n"
                    "      # service's stop is graceful (an in-flight request is wrapped up: SAGUARO_ENGINE_WRAP_S),\n"
                    "      # so nothing is cut\n"
                    '      echo "NOTE: /metrics did not answer and mortar has no log fallback: proceeding with the stop (graceful)"\n'
                    "      gate_inflight=1\n")
    polls = INFLIGHT_MIN * 60 // INFLIGHT_EVERY
    return (head
            + "# --- the in-flight wait (plan gate-inflight-check): the server's own /metrics says whether an\n"
            + "# answer is running - live.active / live.queued - and the stop happens only at 0 / 0.  The log\n"
            + "# quiet check is the fallback only when /metrics does not answer (not loaded = nothing in\n"
            + "# flight).  Up to 10 min after the hold, then AWAY - never stop with answers running.  (12-10:\n"
            + "# the log wait cut 4 + 3 production answers under --batch - the engine writes no per-second\n"
            + "# progress, so the log is quiet while answers run.)\n"
            + f"GATE_KEY={key}\n"
            + f"GATE_PY={py}\n"
            + "gate_metrics_idle() {\n"
            + "  # idle | busy | down: the server's own state; down = the read failed (-> the fallback)\n"
            + "  local body st\n"
            + '  if [ -n "$GATE_KEY" ]; then\n'
            + '    body=$(curl -fsS --max-time 5 -H "x-api-key: $GATE_KEY" "$GATE_METRICS_URL" 2>/dev/null) || { echo down; return; }\n'
            + "  else\n"
            + '    body=$(curl -fsS --max-time 5 "$GATE_METRICS_URL" 2>/dev/null) || { echo down; return; }\n'
            + "  fi\n"
            + "  st=$(printf '%s' \"$body\" | \"$GATE_PY\" -c '\n"
            + "import json, sys\n"
            + "try:\n"
            + '    live = json.load(sys.stdin).get("live") or {}\n'
            + "except Exception:\n"
            + '    print("down")\n'
            + "    sys.exit(0)\n"
            + 'a, q = live.get("active"), live.get("queued")\n'
            + "if a is None or q is None:\n"
            + '    print("down")\n'
            + "elif int(a) == 0 and int(q) == 0:\n"
            + '    print("idle")\n'
            + "else:\n"
            + '    print("busy %s %s" % (a, q))\n'
            + "' 2>/dev/null)\n"
            + "  case \"$st\" in\n"
            + "    idle|busy*|down) printf '%s\\n' \"$st\" ;;\n"
            + "    *) echo down ;;\n"
            + "  esac\n"
            + "}\n"
            + "gate_inflight=''\n"
            + f"for _ in $(seq 1 {polls}); do            # ({INFLIGHT_MIN} min: {polls} x {INFLIGHT_EVERY} s)\n"
            + "  st=$(gate_metrics_idle)\n"
            + '  case "$st" in\n'
            + "    idle) gate_inflight=1 ;;\n"
            + "    down)\n"
            + fallback
            + "  esac\n"
            + '  [ -n "$gate_inflight" ] && break\n'
            + f"  sleep {INFLIGHT_EVERY}\n"
            + "done\n"
            + 'if [ -z "$gate_inflight" ]; then\n'
            + '  echo "AWAY: production still had answers running after ' + str(INFLIGHT_MIN) + ' min (the last /metrics said: $st) - not stopped; never cut one"\n'
            + f"  exit {AWAY_RC}\n"
            + "fi\n")


def _stop_block(host: str, a) -> str:
    """Production stopped, per host - the plan's ways, never anything else's.  Each way waits on the
    in-flight wait first (plan gate-inflight-check): the stop happens only once the server's own /metrics
    says nothing is in flight (live.active == 0 and live.queued == 0), up to 10 min, then AWAY."""
    if host == "mangonel":
        # an answer in flight is never cut: the agents are held above, so wait (<= 10 min) on the server's
        # own /metrics, then unload the model (12-09 03:10 / 03:23, 12-10 08:31 / 09:10: stops mid-answer)
        return (f'PLOG={MANGONEL_LOG}\n'
                + _inflight_wait("mangonel", a)
                + f"printf 'header = \"Authorization: Bearer %s\"\\n' \"$(cat {MANGONEL_KEY_FILE})\" | "
                  f"curl -fsS -m 180 -o /dev/null -K - -X POST {MANGONEL_UNLOAD} "
                  '|| { echo "could not unload the production model"; exit 1; }\n'
                + "sleep 5\n")
    if host == "mortar":
        wait = _inflight_wait("mortar", a)
        return ('GATE_WAS_ACTIVE=""\n'
                "if sudo -n systemctl is-active --quiet saguaro; then GATE_WAS_ACTIVE=1; fi\n"
                'if [ -n "$GATE_WAS_ACTIVE" ]; then\n'
                + wait
                + '  sudo -n systemctl stop saguaro || { echo "could not stop the saguaro service (sudo -n refused?)"; exit 1; }\n'
                "fi\n")
    # Paul: ONLY the production Qwen4 server process (never llama-swap's unload API), and only once its own
    # state says nothing is in flight (plan gate-inflight-check) - a log still being written is the fallback.
    return (f"P40_LOG={P40_LOG}\nP40_CFG={P40_CFG}\n"
            + _inflight_wait("paul", a)
            + "# stop ONLY the production Qwen4 server process (SIGTERM, wait); the gate's own beta install is\n"
            "# excluded by name, and llama-swap's unload API is never touched\n"
            "p40_stop() {\n"
            "  pids=''\n"
            '  for p in $(pgrep -f "serve/server.py.*$P40_CFG" 2>/dev/null || true); do\n'
            "    tr '\\0' ' ' < \"/proc/$p/cmdline\" 2>/dev/null | grep -q saguaro-beta && continue\n"
            '    pids="$pids $p"\n'
            "  done\n"
            '  [ -n "$pids" ] || { echo "no production Qwen4 server process running - nothing to stop"; return 0; }\n'
            '  echo "stopping production Qwen4:$pids (SIGTERM, waiting)"\n'
            "  kill $pids 2>/dev/null\n"
            "  for _ in $(seq 1 45); do\n"
            "    alive=''\n"
            "    for p in $pids; do\n"
            '      kill -0 "$p" 2>/dev/null && alive="$alive $p"\n'
            "    done\n"
            '    [ -z "$alive" ] && return 0\n'
            "    sleep 2\n"
            "  done\n"
            "  kill -9 $pids 2>/dev/null\n"
            "  sleep 3\n"
            "  for p in $pids; do\n"
            '    kill -0 "$p" 2>/dev/null && return 1\n'
            "  done\n"
            "  return 0\n"
            "}\n"
            'p40_stop || { echo "could not stop the production Qwen4 server process"; exit 1; }\n')


def _cards_wait_cmd(host: str, beta: str) -> str:
    """The wait command itself (PLAN-gate-wait-cards-empty): the shared helper tools/gate/cards.py run with the
    install's own venv python (the house idiom), Paul's box on GPU 1 only - GPU 0 is his own.  The beta literal
    is shlex-quoted by the caller: the wrap runs before the step's own BETA= line, so $BETA is not yet set."""
    return (f"{beta}/.venv/bin/python {beta}/tools/gate/cards.py wait"
            + (" --gpus 1" if host == "paul" else "")
            + " --below-mib 1024 --timeout-s 180")


def _cards_wait_block(host: str, beta: str) -> str:
    """Wait for the cards to empty before the step loads (PLAN-gate-wait-cards-empty): the engine the wrap just
    stopped may still be releasing VRAM, and a load that starts then OOMs at init (mangonel g4-saves,
    ref/mangonel-6-saves-oom.out).  A timeout fails the step (|| exit 1, the trap restores production).  A beta
    without the helper (an older ref) is a NOTE, not a failure - the step runs as it did before the plan."""
    return ("# wait for the cards to empty before the step loads: the engine that just stopped may still be\n"
            "# releasing VRAM, and a load started then OOMs at init (ref/mangonel-6-saves-oom.out)\n"
            f'if [ -f {beta}/tools/gate/cards.py ]; then\n'
            f'  {_cards_wait_cmd(host, beta)} || exit 1\n'
            'else\n'
            '  echo "NOTE: no tools/gate/cards.py in the beta install: the cards-empty wait could not run"\n'
            "fi\n")


def _cards_wait_inline(host: str, beta: str, indent: str = "  ") -> str:
    """The same wait indented for use inside another block, where a timeout falls through to the caller's own
    verdict (Paul's recheck: wait, then the re-read, then the AWAY - `|| true`).  A beta without the helper is a
    NOTE, not a failure."""
    lines = [f'if [ -f {beta}/tools/gate/cards.py ]; then',
             f'  {_cards_wait_cmd(host, beta)} || true',
             'else',
             '  echo "NOTE: no tools/gate/cards.py in the beta install: the cards-empty wait could not run"',
             'fi']
    return "".join(indent + line + "\n" for line in lines)


def _paul_recheck(beta: str) -> str:
    """Right before the step: GPU 1's VRAM - llama-swap may have reloaded production at once for an in-flight
    request (the plan).  Loaded: stop once more, wait for the cards to empty (a stopped engine's VRAM takes a
    moment to free - PLAN-gate-wait-cards-empty: an immediate re-read AWAYs on the tail), still loaded: the
    host is AWAY with the reason."""
    return ("# llama-swap may have reloaded production for an in-flight request: GPU 1's VRAM, right\n"
            "# before the step; back: stop once more; still there: AWAY with the reason\n"
            "p40_gpu1_used() {\n"
            "  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 2>/dev/null | head -1 | tr -d ' '\n"
            "}\n"
            "used=$(p40_gpu1_used)\n"
            "case \"$used\" in ''|*[!0-9]*) used=0;; esac\n"
            "if [ \"$used\" -gt 1024 ]; then\n"
            '  echo "GPU 1 shows ${used} MiB used - production was likely reloaded (an in-flight request); stopping it once more"\n'
            "  p40_stop || true\n"
            + _cards_wait_inline("paul", beta)
            + "  used=$(p40_gpu1_used)\n"
            "  case \"$used\" in ''|*[!0-9]*) used=0;; esac\n"
            "  if [ \"$used\" -gt 1024 ]; then\n"
            '    echo "AWAY: GPU 1 still shows ${used} MiB after one more stop - production Qwen4 will not stay off the cards"\n'
            f"    exit {AWAY_RC}\n"
            "  fi\n"
            "fi\n")


def _vram_block(host: str = "") -> str:
    """The cards are the gate's now: a process holding most of a card's VRAM is a fail-fast, naming it - WHO
    loaded them, the compute apps' pids resolved to their user and command line (plan gate-tool-fixes item 2;
    served_smoke.py already NOTEs it - the gate fails).  nvidia-smi where there is one,
    rocm-smi on the AMD box; neither here is a NOTE, not a verdict."""
    return ("# the cards are the gate's now: another process holding most of a card's VRAM fails the step,\n"
            "# naming it (served_smoke.py already NOTEs it; the gate fails fast)\n"
            "if ! command -v nvidia-smi >/dev/null 2>&1 && ! command -v rocm-smi >/dev/null 2>&1; then\n"
            '  echo "NOTE: no nvidia-smi/rocm-smi here: the VRAM check could not run"\n'
            "fi\n"
            "gate_vram_held() {\n"
            "  if command -v nvidia-smi >/dev/null 2>&1; then\n"
            "    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits"
            + (" -i 1" if host == "paul" else "") + " 2>/dev/null |\n"   # Paul: GPU 1 only - GPU 0 is his own
            "      awk -F', *' '$2+0 > ($3+0)/2 { print \"GPU \" $1 \": \" $2 \" MiB used of \" $3 \" MiB\" }'\n"
            "  elif command -v rocm-smi >/dev/null 2>&1; then\n"
            "    rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F', *' '\n"
            "      NR==1 { for (i = 1; i <= NF; i++) { if ($i ~ /Used/ && $i ~ /Memory/) used = i; else if ($i ~ /Memory/) tot = i }; next }\n"
            "      tot && used && $(used)+0 > $(tot)+0/2 { print \"GPU \" $1 \": \" $(used) \" MiB used of \" $(tot) \" MiB\" }'\n"
            "  fi\n"
            "}\n"
    "held=$(gate_vram_held)\n"
    'if [ -n "$held" ]; then\n'
    '  echo "the cards are not clear: another process holds most of a card\'s VRAM:"\n'
    '  echo "$held"\n'
    "  if command -v nvidia-smi >/dev/null 2>&1; then\n"
    "    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true\n"
    "    # (plan gate-tool-fixes item 2: say WHO loaded them - the compute apps' pids resolved to their\n"
    "    #  user and command line, not just a pid and a process name)\n"
    "    for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null); do\n"
    '      ps -o pid=,user=,args= -p "$pid" 2>/dev/null || echo "  pid $pid (already gone)"\n'
    "    done\n"
    "  else\n"
    "    rocm-smi --showpidgpus 2>/dev/null | head -20 || true\n"
    "  fi\n"
    "  exit 1\n"
    "fi\n")


def _step_update(ref: str, beta: str) -> str:
    """The stock install/update: a missing beta install is cloned and set up (the README's clone line, then the
    setup at the ref with the recommended answers, --no-start so the gate owns the server's lifecycle); an existing
    one takes the stock update (./saguaro.sh --update --ref: the ref checked out, then the engines of EVERY installed
    config whose source changed rebuilt - not the last setup's model alone, 1.3.3-rc1's gate on the Mac)."""
    return f"""set -e
BETA={beta}
if [ ! -d "$BETA/.git" ]; then
  git clone {REPO_URL} "$BETA"
  cd "$BETA"
  git checkout {shlex.quote(ref)}
  ./saguaro.sh --yes --no-start
  exit 0
fi
cd "$BETA"
git fetch origin --tags
./saguaro.sh --update --ref {shlex.quote(ref)}
"""


def _step_build_log(beta: str) -> str:
    """The build log clean: the setup's whole output (saguaro-setup.log) carries no stop marker ([X]), and the compile
    logs (build-engine.log, build-vision.log - rewritten by every compile step) no error line.  A missing log is
    clean: nothing was compiled this run."""
    return f"""BETA={beta}
cd "$BETA" || exit 1
rc=0
if [ -f saguaro-setup.log ] && grep -q '\\[X\\]' saguaro-setup.log; then
  echo "saguaro-setup.log: the setup stopped:"
  grep -n '\\[X\\]' saguaro-setup.log | tail -3
  rc=1
fi
for lg in build-engine.log build-vision.log; do
  if [ -f "$lg" ] && grep -qE '(^| )error:|FAILED:|ninja: build stopped' "$lg"; then
    echo "$lg: the compile stopped:"
    grep -nE '(^| )error:|FAILED:|ninja: build stopped' "$lg" | tail -3
    rc=1
  fi
done
exit $rc
"""


def _step_report(beta: str) -> str:
    return f"""BETA={beta}
cd "$BETA" || exit 1
./saguaro.sh --report || exit 1
test -f saguaro-report.txt || {{ echo "saguaro-report.txt was not written"; exit 1; }}
"""


def _step_prod_configs(beta: str, a, host: str) -> str:
    """The P6 item 10 gate check (ref/PLAN-migration.md P6: "no overrides in production configs (gate
    check)"): tools/check_production_configs.py --install over the PRODUCTION install's configs - read-only
    (the gate's production access that reads, like the in-flight /metrics wait and Paul's config's port),
    run from the beta install's own tree so the tuning/*.toml checked against is the candidate's.  A FAIL
    means a production config still carries an override the tuning table already gives: the stock --update
    on production migrates them (1.4 P6 item 10), or the keys come out by hand.  --after-update: the check
    runs on COPIES (the beta tree's var/gate-work/) migrated by the candidate's own live-config migration -
    on a prerelease production still runs the older release, so a key the update removes is a NOTE and only
    one surviving the migration FAILS.  --arch (rc2c-nits-141 C5): the host's own cards, so the check reads
    their rows instead of probing the machine once per config - a probe that fails left it passing every key
    silently.  The win host has no production install and no step here."""
    arch = "".join(f" --arch {shlex.quote(x)}" for x in HOSTS.get(host, {}).get("arch", ()))
    return f"""BETA={beta}
cd "$BETA" || exit 1
.venv/bin/python tools/check_production_configs.py --install {PRODUCTION} --after-update{arch}{_keep_work_arg(a)}
"""


def _config_pick(a) -> str:
    """The CFG block shared by the steps that run against the install's own server (monitor, page): the config
    named with --config when there is one (and it must exist), else the beta install's most recently used config -
    listed by the install's own tools/config_names.py (the house idiom of the page step's browser gate), so the
    sidecars beside a config are never taken for one (its conversation labels - 1.3.5's <config>.conv-sessions.json -
    or a bench result: the list skips them by name and by content).  No config means the install is not set up,
    and the step says so."""
    cfg = shlex.quote(a.config) if a.config else ""
    return (f'if [ ! -f {cfg} ]; then echo "the config {a.config} is not on the host"; exit 1; fi\n'
            f'CFG={cfg}\n' if a.config else
            'CFG=$("$BETA/.venv/bin/python" -c \'import sys; sys.path.insert(0, "tools"); import config_names; '
            'ps = config_names.list_configs("."); '
            'print(max(ps, key=lambda p: p.stat().st_mtime) if ps else "")\' 2>/dev/null)\n'
            'if [ -z "$CFG" ]; then echo "no run config in $BETA: the beta install is not set '
            'up"; exit 1; fi\n')


def _server_up(a) -> str:
    """The PORT/start block shared by those steps: the config's port (8080 when the config does not say), and -
    when the server is not already answering on it - the stock start in its own process group (setsid where it
    exists; macOS has no setsid(1), so there the install's own python does os.setsid() and execs the stock start -
    1.3.5-rc4's Mac gate: a start that was no group of its own survived `kill -- -pid` and kept :8091), waited
    for until /health answers or $started dies, the wait a.start_timeout seconds long.  After it, $started names
    the process the step started ('' when the server was already up) and $PORT the port - _server_down stops it."""
    waits = max(1, a.start_timeout // 2)
    return f"""PORT=$("$BETA/.venv/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("port", 8080))' "$CFG" 2>/dev/null)
[ -n "$PORT" ] || PORT=8080
started=''
if ! curl -fsS -o /dev/null --max-time 5 "http://127.0.0.1:$PORT/health" 2>/dev/null; then
  echo "the install's server is not answering on its port $PORT: starting it (the stock start)"
  if command -v setsid >/dev/null 2>&1; then
    setsid nohup ./saguaro.sh --config "$CFG" > saguaro-gate-server.log 2>&1 &   # own process group: the stop takes the server too
  else
    # macOS has no setsid(1): the install's own python makes the child its own session and group leader (os.setsid)
    # and execs the stock start - $! is then the group's leader, as on the setsid path
    "$BETA/.venv/bin/python" -c 'import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' nohup ./saguaro.sh --config "$CFG" > saguaro-gate-server.log 2>&1 &
  fi
  started=$!
  up=''
  for _ in $(seq 1 {waits}); do
    if curl -fsS -o /dev/null --max-time 5 "http://127.0.0.1:$PORT/health" 2>/dev/null; then up=1; break; fi
    if ! kill -0 "$started" 2>/dev/null; then
      echo "the start ended; saguaro-gate-server.log:"
      tail -5 saguaro-gate-server.log
      exit 1
    fi
    sleep 2
  done
  if [ -z "$up" ]; then
    echo "the server did not come up in {a.start_timeout} s; saguaro-gate-server.log:"
    tail -5 saguaro-gate-server.log
    kill -- -"$started" 2>/dev/null; sleep 5; kill -9 -- -"$started" 2>/dev/null   # (an error page outlives a plain TERM of the wrapper)
{_port_free()}    exit 1
  fi
fi
"""


def _port_free() -> str:
    """The port check after the group stop (1.3.6: the Mac rc4 gate's stop left its server on :8091 - macOS has no
    setsid(1), so the start was no group of its own and `kill -- -pid` missed it): whatever still holds the port
    is named (ps) and killed, TERM then -9.  A host without lsof skips the check."""
    return """holders=$(command -v lsof >/dev/null 2>&1 && lsof -ti ":$PORT" 2>/dev/null)
if [ -n "$holders" ]; then
  echo "the port $PORT is still held after the stop - what holds it:"
  for pid in $holders; do ps -p "$pid" -o pid=,command= 2>/dev/null || echo "  pid $pid (already gone)"; done
  kill $holders 2>/dev/null
  sleep 3
  holders=$(lsof -ti ":$PORT" 2>/dev/null)
  if [ -n "$holders" ]; then
    echo "still held after the TERM - KILL:"
    for pid in $holders; do ps -p "$pid" -o pid=,command= 2>/dev/null || echo "  pid $pid (already gone)"; done
    kill -9 $holders 2>/dev/null
  fi
fi
"""


def _server_down() -> str:
    """The stop block for what _server_up started: SIGTERM, a moment, then -9, then the port verified free
    (_port_free names and kills whatever still holds it) - only when the step started it (a server that was
    already up, a service of the install, is never touched)."""
    return """if [ -n "$started" ]; then
  kill -- -"$started" 2>/dev/null
  sleep 5
  kill -9 -- -"$started" 2>/dev/null
""" + _port_free() + """fi
"""


def _step_monitor(beta: str, a) -> str:
    """The CLI: ./saguaro.sh monitor --once against the install's own server.  When the server is not already up
    on the config's port, the step starts it with the stock start (and stops it again when it started it); a host
    whose install runs as a service is monitored as it is."""
    return f"""BETA={beta}
cd "$BETA" || exit 1
{_config_pick(a)}{_server_up(a)}echo "the CLI: ./saguaro.sh monitor --once (the install's own port $PORT)"
./saguaro.sh monitor --once --config "$CFG"
rc=$?
{_server_down()}exit $rc
"""


def _step_page(beta: str, a) -> str:
    """The web app, headless (t3): tools/page_check.py against the install's own server - it loads every page the
    server serves (the chat, the Models, Monitor and Settings views) in headless chromium and fails on any console
    error or failed request, naming the first line.  A host with no browser (the Mac) prints SKIP and passes: the
    browser check runs BEFORE the server start, so a host that cannot check never pays for a model load.  The
    server itself is the install's own, started and stopped as the monitor step does (_server_up/_server_down);
    a loaded model is the check's precondition - while it loads every page answers with the loading screen, which
    passes, so the step is run against the install the monitor step just monitored."""
    browser_gate = ('if ! "$BETA/.venv/bin/python" -c \'import sys; sys.path.insert(0, "tools"); '
                    'import page_check; sys.exit(0 if page_check.find_browser() else 1)\' 2>/dev/null; then\n'
                    '  echo "SKIP page: no chromium/chromium-browser/google-chrome on this host - the pages were '
                    'not loaded; open the install\'s page by hand"\n'
                    '  exit 0\n'
                    'fi\n')
    return f"""BETA={beta}
cd "$BETA" || exit 1
{browser_gate}{_config_pick(a)}{_server_up(a)}echo "the pages: tools/page_check.py against the install's own server (its port $PORT)"
"$BETA/.venv/bin/python" tools/page_check.py "http://127.0.0.1:$PORT"
rc=$?
{_server_down()}exit $rc
"""


def host_has_second_card(host: str) -> bool:
    """The host carries a second discrete card (HOSTS' card count): the stock-start step then also starts one
    config on card 1, as a user with two cards does - the 12-26 start stamp bug hid behind card-0-only runs."""
    return int(HOSTS.get(host, {}).get("cards") or 0) >= 2


def _step_stock_start(beta: str, a, host: str) -> str:
    """The start as a user does it: a FRESH ./saguaro.sh --config "$CFG" --port <gate port> (never a server that
    was already up, never serve/server.py directly - 1.4.1 shipped with a start that failed through saguaro.sh
    while server.py worked), waited for on /health, one chat, stopped.  On a host with a second card the picked
    config is started first, as picked, and then a copy with "gpu": [1] is started on card 1 as well - two full
    start/chat/stop cycles, the first never replaced by the second.  The start is in its own process group
    (setsid, or the install python's os.setsid on macOS) so the stop takes the server too.  $PORT is set before
    the first start, so _port_free() in a timeout branch can expand it."""
    waits = max(1, a.start_timeout // 2)
    start = f"""if command -v setsid >/dev/null 2>&1; then
    setsid nohup ./saguaro.sh --config "$CFG" --port {a.port} > saguaro-gate-stock.log 2>&1 &
  else
    "$BETA/.venv/bin/python" -c 'import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' nohup ./saguaro.sh --config "$CFG" --port {a.port} > saguaro-gate-stock.log 2>&1 &
  fi
  started=$!
  up=''
  for _ in $(seq 1 {waits}); do
    if curl -fsS -o /dev/null --max-time 5 "http://127.0.0.1:{a.port}/health" 2>/dev/null; then up=1; break; fi
    if ! kill -0 "$started" 2>/dev/null; then
      echo "the stock start ended; saguaro-gate-stock.log:"
      tail -5 saguaro-gate-stock.log
      exit 1
    fi
    sleep 2
  done
  if [ -z "$up" ]; then
    echo "the stock start did not come up in {a.start_timeout} s; saguaro-gate-stock.log:"
    tail -5 saguaro-gate-stock.log
    kill -- -"$started" 2>/dev/null; sleep 5; kill -9 -- -"$started" 2>/dev/null
{_port_free()}
    exit 1
  fi
"""
    chat = f"""\"$BETA/.venv/bin/python\" - \"$PORT\" <<'PY' || rc=1
import json, sys, urllib.request
req = urllib.request.Request(
    f"http://127.0.0.1:{{sys.argv[1]}}/v1/chat/completions",
    data=json.dumps({{"model": "stock-start", "messages": [{{"role": "user", "content": "ping"}}],
                      "max_tokens": 4, "stream": False}}).encode(),
    headers={{"Content-Type": "application/json"}})
with urllib.request.urlopen(req, timeout=300) as resp:
    assert resp.status == 200 and json.load(resp)["choices"], "no choices in the stock start's first chat"
PY
"""
    stop = f"""kill -- -"$started" 2>/dev/null
sleep 5
kill -9 -- -"$started" 2>/dev/null
{_port_free()}"""
    def cycle(echo: str) -> str:
        return echo + "\n" + start + chat + stop

    script = (f"BETA={beta}\ncd \"$BETA\" || exit 1\n{_config_pick(a)}"
              f"PORT={a.port}\nrc=0\n"
              + cycle(f"echo \"the stock start: ./saguaro.sh --config $CFG --port {a.port} (fresh, not an already-up server)\""))
    if host_has_second_card(host):
        script += (f"""mkdir -p var/gate-work
"$BETA/.venv/bin/python" -c 'import json,sys; c=json.load(open(sys.argv[1])); c["gpu"]=[1]; json.dump(c, open("var/gate-work/stock-start-second-card.json","w"), indent=1)' "$CFG" || exit 1
CFG=$BETA/var/gate-work/stock-start-second-card.json
"""
                   + cycle('echo "the stock start on the second card (gpu [1]): ./saguaro.sh --config $CFG --port '
                           f'{a.port} (fresh, not an already-up server)"'))
    return script + "exit $rc\n"


def _step_stock_start_win(beta: str, a) -> str:
    """The win host's stock start: saguaro.py --config --port (its stock start) on the gate's port, waited for on
    /health, one chat, stopped - SKIPs without a card, as the other model steps do."""
    waits = max(1, a.start_timeout // 2)
    return (f"$BETA = {_psq(beta)}\nSet-Location $BETA\n"
            + _win_gpu_gate("stock-start") + _win_config_pick(a)
            + f"""$PORT = {a.port}
$started = Start-Process -FilePath (Join-Path $BETA ".venv\\Scripts\\python.exe") -WorkingDirectory $BETA -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $BETA "saguaro-gate-stock.log") -RedirectStandardError (Join-Path $BETA "saguaro-gate-stock.err.log") -ArgumentList ('saguaro.py --config "' + $CFG + '" --port ' + $PORT)
$up = $false
for ($i = 0; $i -lt {waits}; $i++) {{
  curl.exe -fsS -o NUL --max-time 5 "http://127.0.0.1:$PORT/health" 2>$null | Out-Null
  if ($LASTEXITCODE -eq 0) {{ $up = $true; break }}
  if (-not (Get-Process -Id $started.Id -ErrorAction SilentlyContinue)) {{
    Write-Output "the stock start ended; saguaro-gate-stock.err.log:"
    Get-Content (Join-Path $BETA "saguaro-gate-stock.err.log") -Tail 5 -ErrorAction SilentlyContinue
    exit 1
  }}
  Start-Sleep -Seconds 2
}}
if (-not $up) {{
  Write-Output "the stock start did not come up in {a.start_timeout} s"
  Stop-Process -Id $started.Id -Force -ErrorAction SilentlyContinue
  exit 1
}}
& ".venv\\Scripts\\python.exe" -c 'import json,sys,urllib.request; req=urllib.request.Request("http://127.0.0.1:"+sys.argv[1]+"/v1/chat/completions", data=json.dumps({{"model":"stock-start","messages":[{{"role":"user","content":"ping"}}],"max_tokens":4,"stream":False}}).encode(), headers={{"Content-Type":"application/json"}}); r=urllib.request.urlopen(req, timeout=300); assert r.status==200 and json.load(r)["choices"]' $PORT
$rc = $LASTEXITCODE
Stop-Process -Id $started.Id -Force -ErrorAction SilentlyContinue
exit $rc
""")


def _step_served_smoke(beta: str, a) -> str:
    """answer / stream / thinking / tool / parallel / drafting (tools/qwen4/served_smoke.py's items): the install's
    own run config, copied by the tool with only its port, log and saved conversations moved, served by the install's
    own server.py (--root) on the gate's own port."""
    return f"""BETA={beta}
cd "$BETA" || exit 1
{_config_pick(a)}{_out_block(a)}.venv/bin/python tools/qwen4/served_smoke.py --config "$CFG" --root "$BETA" --port {a.port} --out "$GATE_OUT"{_keep_work_arg(a)}
"""


def _step_restart_saves(beta: str, a) -> str:
    """A restart with saves: tools/qwen4/vision_smoke.py --saves on the install's own config - a picture
    conversation, the server restarted, the follow-up read back from disk (and the picture items)."""
    return f"""BETA={beta}
cd "$BETA" || exit 1
{_config_pick(a)}{_out_block(a)}.venv/bin/python tools/qwen4/vision_smoke.py --config "$CFG" --root "$BETA" --port {a.port} --saves --out "$GATE_OUT"{_keep_work_arg(a)}
"""


def _step_long_answer(beta: str, a) -> str:
    """One long answer (PLAN-metal-slot-watchdog's gate step): tools/qwen4/long_answer_check.py on the install's
    own config - the tool copies it with only its port, log and saved conversations moved (served_smoke's rule),
    serves it on the gate's own port, sends one thinking answer of --long-tokens tokens (6000 by default: past
    the serve watchdog's 60 s wherever the engine answers slowly - the 1.3.7-rc5 Mac died this way, a lone chat
    killed 4 times mid-answer because the Metal slot decode never beat) and fails on the watchdog's "no progress
    for" line in the engine log."""
    return f"""BETA={beta}
cd "$BETA" || exit 1
{_config_pick(a)}{_out_block(a)}.venv/bin/python tools/qwen4/long_answer_check.py --config "$CFG" --root "$BETA" --port {a.port} --max-tokens {a.long_tokens} --out "$GATE_OUT"{_keep_work_arg(a)}
"""


RAM_NOT_RUN = "NOT-RUN: the engine prints no host RAM ledger on this platform (it reads /proc)"


def _step_ram_growth(beta: str, a) -> str:
    """The engine's unexplained RAM over many short answers (PLAN-ram-growth-gate): tools/ram_growth.py run against
    the install's own server, started and stopped as the monitor step does.  A Mac says NOT-RUN before any load:
    its engine prints no ledger line."""
    return f"""BETA={beta}
cd "$BETA" || exit 1
if [ "$(uname -s)" = Darwin ]; then echo "ram-growth {RAM_NOT_RUN}"; exit 0; fi
{_config_pick(a)}{_server_up(a)}"$BETA/.venv/bin/python" tools/ram_growth.py run --config "$CFG" --port "$PORT" --answers {a.ram_answers} --wait-s {a.start_timeout} > saguaro-gate-ram.out 2>&1
rc=$?
{_server_down()}cat saguaro-gate-ram.out   # (last: the gate records a FAIL's last line as its reason)
rm -f saguaro-gate-ram.out
exit $rc
"""


def _step_ram_growth_win() -> str:
    """Windows has no /proc either: its engine prints no ledger line, card or not."""
    return f'Write-Output "ram-growth {RAM_NOT_RUN}"\nexit 0\n'


def _step_load(beta: str, a) -> str:
    """The short load run, for the engines that changed (--load): tools/parity_load.py --steady-s <n>."""
    return f"""cd {beta} || exit 1
if [ ! -f tools/parity_load.py ]; then echo "SKIP load: tools/parity_load.py is not in this tree"; exit 0; fi
.venv/bin/python tools/parity_load.py --steady-s {a.steady_s}
"""


# ---------------------------------------------------------------- the soak step (the plan gate-soak-betas)
#
# The python the step writes to the host is these constants (plain strings: their braces are literal, and the
# generated script interpolates them - the Linux step through heredocs, the win step through PS here-strings),
# and the pass/fail parsing they call lives in this module too (soak_stop_lines / soak_pass_verdict /
# soak_summary): the beta install is a checkout of this tree, so the step imports release_gate the way the other
# steps import config_names / page_check, and the gate and the hosts read the verdict one way.  The bench itself
# is tools/qwen4/ckpt_reuse_bench.py (brought over from saguaro/q1-ckpt-reuse-workload with its tests): it
# exits 1 on any request error and records every request (ttft_s, resume, err) in --out's JSON.

SOAK_WAIT_PY = '''import json, os, sys, time, urllib.request
# the model loaded: /v1/models lists it (it stays empty while the model loads), bounded by SOAK_WAIT_S
port = int(os.environ.get("SOAK_PORT", "0"))
key = ""
kf = os.environ.get("SOAK_KEY_FILE", "")
if kf and os.path.exists(kf):
    with open(kf, encoding="utf-8") as f:
        key = f.read().strip()
deadline = time.time() + float(os.environ.get("SOAK_WAIT_S", "600"))
while time.time() < deadline:
    try:
        req = urllib.request.Request("http://127.0.0.1:%d/v1/models" % port)
        if key:
            req.add_header("Authorization", "Bearer " + key)
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read()).get("data") or []
        if data:
            print("the model is loaded: %s" % data[0].get("id"))
            sys.exit(0)
    except Exception:
        pass
    time.sleep(5)
print("the model did not load within %s s: /v1/models stays empty" % os.environ.get("SOAK_WAIT_S", "600"))
sys.exit(1)
'''

SOAK_LONG_PY = '''# the long answer (the plan gate-soak-betas: "plus at least one long answer (> 90 s, the long_answer_check
# step's prompt)"): the long_answer_check step's own request - its LONG_PROMPT verbatim, thinking on,
# max_tokens 6000 (tools/qwen4/long_answer_check.py, the metal-slot-watchdog gate step) - non-streaming; its
# verdict is the answer's own: finish_reason stop/length.  The step starts it before the bench loop, so it
# decodes under the load (the > 90 s of decoding the plan names is the slow hosts' case; a fast host passes
# trivially, as long_answer_check itself says).
import json, os, sys, time, urllib.request
LONG_PROMPT = ("Think step by step, and be exhaustive: explain the complete history of how mathematics developed, "
               "from ancient counting and measurement through Euclid, calculus, and the 19th century's rigor, to "
               "modern set theory and computation - reason through every era and its key ideas carefully before "
               "you answer.")
port = int(os.environ.get("SOAK_PORT", "0"))
key = ""
kf = os.environ.get("SOAK_KEY_FILE", "")
if kf and os.path.exists(kf):
    with open(kf, encoding="utf-8") as f:
        key = f.read().strip()
headers = {"Content-Type": "application/json"}
if key:
    headers["Authorization"] = "Bearer " + key
model = "qwen4"                      # the fallback; the server's first model when it answers
try:
    req = urllib.request.Request("http://127.0.0.1:%d/v1/models" % port)
    if key:
        req.add_header("Authorization", "Bearer " + key)
    with urllib.request.urlopen(req, timeout=10) as r:
        data = json.loads(r.read()).get("data") or []
    if data:
        model = data[0].get("id") or model
except Exception:
    pass
body = {"model": model, "messages": [{"role": "user", "content": LONG_PROMPT}],
        "temperature": 0, "max_tokens": 6000, "chat_template_kwargs": {"enable_thinking": True}}
t0 = time.time()
req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port,
                             data=json.dumps(body).encode(), headers=headers)
try:
    with urllib.request.urlopen(req, timeout=1800) as r:
        resp = json.loads(r.read())
except Exception as e:
    print("the long answer did not come back (%s: %s) after %.0f s" % (type(e).__name__, e, time.time() - t0))
    sys.exit(1)
c = (resp.get("choices") or [{}])[0]
finish = c.get("finish_reason")
toks = (resp.get("usage") or {}).get("completion_tokens")
print("the long answer (the long_answer_check step's prompt, thinking on, max_tokens 6000): "
      "finish=%s, %s tokens, %.0f s" % (finish, toks, time.time() - t0))
sys.exit(0 if finish in ("stop", "length") else 1)
'''

SOAK_VERDICT_PY = '''# every pass's recorded traffic: no request error, every conversation finished (convs x turns requests - a
# failed request ends that conversation, the bench's own rule); then the soak's report line - the passes'
# pooled TTFT p50/p90, first-turn vs resume, and the total answers.  The parsing is release_gate's own.
import glob, json, sys
sys.path.insert(0, "tools")
import release_gate as RG
bad, replays = [], []
for p in sorted(glob.glob(sys.argv[1] + "/pass-*.json")):
    try:
        with open(p, encoding="utf-8") as f:
            replay = json.load(f).get("replay") or {}
    except (OSError, ValueError) as e:
        bad.append("%s: cannot be read (%s)" % (p, e))
        continue
    why = RG.soak_pass_verdict(replay)
    if why:
        bad.append("%s: %s" % (p, why))
    replays.append(replay)
if not replays:
    bad.append("no pass recorded traffic")
print(RG.soak_summary(replays))
for b in bad:
    print("soak FAIL: " + b)
sys.exit(1 if bad else 0)
'''

SOAK_LOG_PY = '''# the engine log since the soak began (the offset the step recorded): the plan's stop lines - "no progress
# for" (the watchdog), FATAL / illegal / out of memory, and the signal / exit-restart lines - through
# release_gate's own parser (SOAK_STOP_RE), so the gate and the hosts read them one way.
import sys
sys.path.insert(0, "tools")
import release_gate as RG
try:
    with open(sys.argv[1], "rb") as f:
        f.seek(int(sys.argv[2]))
        text = f.read().decode("utf-8", "replace")
except OSError as e:
    print("soak NOTE: the log cannot be read (%s); its verdict is skipped" % e)
    sys.exit(0)
bad = RG.soak_stop_lines(text)
if bad:
    print("the engine log carries %d stop line(s) since the soak began:" % len(bad))
    for ln in bad[:5]:
        print("  " + ln[:200])
else:
    print("the engine log is clean since the soak began")
sys.exit(1 if bad else 0)
'''

# The soak's pass/fail parsing - pure, and pinned by tools/test_release_gate.py with real engine-log lines.
SOAK_STOP_RE = re.compile(r"no progress for|fatal|illegal|out of memory|killed by signal|"
                          r"the engine had stopped|stopped unexpectedly|the engine exited", re.IGNORECASE)


def soak_stop_lines(text: str) -> list:
    """The engine-log lines that fail a soak: the watchdog's "no progress for" (the line that ended the 1.3.7-rc5
    Mac's lone chat four times, issue #29), the plan's fault words (FATAL / illegal / out of memory), and the
    signal / exit-restart lines - serve/server.py's death marks, the house set tools/soak_report.py reads.  One
    entry per offending line (the line itself, for the step's report)."""
    return [ln.strip() for ln in text.splitlines() if SOAK_STOP_RE.search(ln)]


def soak_pass_verdict(replay: dict) -> str | None:
    """None when a bench pass is clean; the reason when it is not: a request error (the bench's own exit 1
    catches it too - this pins the recorded traffic), or a conversation that did not finish every turn."""
    if not replay:
        return "no recorded traffic"
    errors = int(replay.get("errors") or 0)
    reqs = replay.get("requests") or []
    convs, turns = int(replay.get("convs") or 0), int(replay.get("turns") or 0)
    if errors:
        return f"{errors} request error(s)"
    if convs and turns and len(reqs) != convs * turns:
        return f"only {len(reqs)} of {convs * turns} requests: a conversation did not finish"
    return None


def soak_summary(replays: list) -> str:
    """The soak's report line: passes, total answers, and the pooled TTFT p50/p90 first-turn vs resume (the
    bench's nearest-rank rule, pooled over every pass's error-free requests - the plan's "report TTFT p50/p90
    first-turn vs resume and total answers")."""
    first, ret, total = [], [], 0
    for r in replays:
        for q in r.get("requests") or []:
            total += 1
            if q.get("err"):
                continue
            (ret if q.get("resume") else first).append(float(q.get("ttft_s") or 0.0))

    def pct(vals, q):
        if not vals:
            return 0.0
        s = sorted(vals)
        return s[max(0, min(len(s) - 1, int(round(q * (len(s) - 1)))))]

    return (f"soak: {len(replays)} pass(es), {total} answer(s); TTFT first-turn p50/p90 "
            f"{pct(first, 0.5):.2f}/{pct(first, 0.9):.2f} s, resume {pct(ret, 0.5):.2f}/{pct(ret, 0.9):.2f} s")


def _step_soak(beta: str, a) -> str:
    """The soak step (the plan gate-soak-betas): the 15-30 minute load test every RC that looks ready to go
    gets.  The install's own server is started like the monitor/page steps (_server_up/_server_down), the model
    load is waited for (/v1/models lists it once loaded), then tools/qwen4/ckpt_reuse_bench.py runs in a loop
    until the deadline - the host's slot count (the config's parallel) + 2 conversations at once, overloaded on
    purpose, 12K-token system prompts, 1.5K tool results, 5-40 s gaps, 8 turns, 1024-token answers - while the
    long answer (the long_answer_check step's prompt, thinking on, max_tokens 6000) decodes under the load.
    PASS = no request error (the bench's exit), every conversation finished (the passes' recorded traffic), the
    engine log clean of the plan's stop lines (soak_stop_lines, read from the offset the step recorded), the
    server still answering after the load.  It replaces the manual soak's bench
    (/data/llm/bench/soak-137rc7/load.sh, the 12-13 soak - outside the worktree, not read)."""
    return f"""BETA={beta}
cd "$BETA" || exit 1
{_config_pick(a)}{_server_up(a)}
SOAK_DIR=scratch/gate-soak
rm -rf "$SOAK_DIR" && mkdir -p "$SOAK_DIR"
soak_cleanup() {{
  rm -f "$SOAK_DIR/key"
{_server_down()}
}}
# the host's slot count (the config's parallel: the engine's --batch), the log, and the install's own API key
# (read from its own config on this host into a 0600 file the bench and the long answer send as Bearer; never
# printed, removed by soak_cleanup)
SLOTS=$("$BETA/.venv/bin/python" -c 'import json,sys; print(int(json.load(open(sys.argv[1])).get("parallel") or 1))' "$CFG" 2>/dev/null)
case "$SLOTS" in ''|*[!0-9]*) SLOTS=1;; esac
CONVS=$((SLOTS + 2))     # the plan: the host's slot count + 2 - overloaded on purpose
LOG=$("$BETA/.venv/bin/python" -c 'import json,sys; v=json.load(open(sys.argv[1])).get("log"); print(v if isinstance(v, str) else "")' "$CFG" 2>/dev/null)
KEY=$("$BETA/.venv/bin/python" -c 'import json,sys; v=json.load(open(sys.argv[1])).get("api_key"); print(v if isinstance(v, str) else (v[0] if isinstance(v, list) and v else ""))' "$CFG" 2>/dev/null)
KEYFILE=""
KEYFILE_ARGS=""
if [ -n "$KEY" ]; then
  umask 077; printf '%s' "$KEY" > "$SOAK_DIR/key"; umask 022
  KEYFILE="$SOAK_DIR/key"
  KEYFILE_ARGS="--api-key-file $KEYFILE"
fi
unset KEY
LOG_OFFSET=0
if [ -n "$LOG" ] && [ -f "$LOG" ]; then
  LOG_OFFSET=$(stat -c %s "$LOG" 2>/dev/null || stat -f %z "$LOG" 2>/dev/null || echo 0)
fi
echo "the soak ({a.soak_min} min): $CONVS conversations at once (the host's $SLOTS slots + 2, overloaded), 8 turns, 5-40 s tool gaps, ~12000-token system prompts, ~1500-token tool results, 1024-token answers - tools/qwen4/ckpt_reuse_bench.py in a loop, plus the long answer (the long_answer_check step's prompt)"
# the model loaded: /v1/models lists it (it stays empty while the model loads), bounded by the gate's start timeout
SOAK_PORT="$PORT" SOAK_KEY_FILE="$KEYFILE" SOAK_WAIT_S={a.start_timeout} "$BETA/.venv/bin/python" - <<'SOAKWAIT'
{SOAK_WAIT_PY}
SOAKWAIT
if [ $? -ne 0 ]; then
  echo "soak FAIL: the model did not load (or the server is not answering on $PORT); the soak cannot start"
  soak_cleanup
  exit 1
fi
# the long answer starts now, in the background: it decodes under the load (its own verdict is the answer's:
# finish_reason stop/length)
SOAK_PORT="$PORT" SOAK_KEY_FILE="$KEYFILE" "$BETA/.venv/bin/python" - > "$SOAK_DIR/long.out" 2>&1 <<'SOAKLONG' &
{SOAK_LONG_PY}
SOAKLONG
LONG_PID=$!
# the bench loop: a pass at a time until the deadline (a pass may outlast it - the pass in flight always
# finishes; the bench's default seed makes every pass resume the same conversations: sustained load, the
# reuse path's own traffic)
END=$(( $(date +%s) + {a.soak_min} * 60 ))
pass=0
while [ "$(date +%s)" -lt "$END" ]; do
  pass=$((pass + 1))
  if [ -n "$LOG" ]; then
    "$BETA/.venv/bin/python" tools/qwen4/ckpt_reuse_bench.py --url "http://127.0.0.1:$PORT" $KEYFILE_ARGS --convs "$CONVS" --turns 8 --gap-min 5 --gap-max 40 --sys-tokens 12000 --turn-tokens 1500 --max-tokens 1024 --timeout 1800 --engine-log "$LOG" --out "$SOAK_DIR/pass-$pass.json"
  else
    "$BETA/.venv/bin/python" tools/qwen4/ckpt_reuse_bench.py --url "http://127.0.0.1:$PORT" $KEYFILE_ARGS --convs "$CONVS" --turns 8 --gap-min 5 --gap-max 40 --sys-tokens 12000 --turn-tokens 1500 --max-tokens 1024 --timeout 1800 --out "$SOAK_DIR/pass-$pass.json"
  fi
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "soak FAIL: pass $pass ended with request errors (the bench exits 1 on any); its report is above"
    kill "$LONG_PID" 2>/dev/null
    soak_cleanup
    exit 1
  fi
done
# the long answer's verdict (it ran under the load; its answer must have come back finished)
wait "$LONG_PID"
if [ $? -ne 0 ]; then
  cat "$SOAK_DIR/long.out"
  echo "soak FAIL: the long answer did not finish"
  soak_cleanup
  exit 1
fi
cat "$SOAK_DIR/long.out"
# every conversation finished, and the soak's report: the passes' recorded traffic, pooled
"$BETA/.venv/bin/python" - "$SOAK_DIR" <<'SOAKVERDICT'
{SOAK_VERDICT_PY}
SOAKVERDICT
if [ $? -ne 0 ]; then
  soak_cleanup
  exit 1
fi
# the engine log since the soak began: no "no progress for" / FATAL / illegal / out of memory / signal /
# exit-restart line (the plan's words; the house set tools/soak_report.py reads - release_gate's own parser)
if [ -n "$LOG" ] && [ -f "$LOG" ]; then
  "$BETA/.venv/bin/python" - "$LOG" "$LOG_OFFSET" <<'SOAKLOG'
{SOAK_LOG_PY}
SOAKLOG
  if [ $? -ne 0 ]; then
    soak_cleanup
    exit 1
  fi
  # the engine's unexplained RAM over this run: the ram-growth step's two rules
  RAM_OUT=$("$BETA/.venv/bin/python" tools/ram_growth.py judge "$LOG" --offset "$LOG_OFFSET" --in-run --label "soak ram-growth" 2>&1)
  if [ $? -ne 0 ]; then
    soak_cleanup
    echo "$RAM_OUT"
    exit 1
  fi
  echo "$RAM_OUT"
else
  echo "soak NOTE: the config names no log file; the verdict is the bench's and the server's"
  echo "soak ram-growth NOT-RUN: no log file to read the engine's host RAM ledger from"
fi
# the server still answering after the load (an engine that died mid-soak says so here or in the log scan)
if ! curl -fsS -o /dev/null --max-time 10 "http://127.0.0.1:$PORT/health" 2>/dev/null; then
  echo "soak FAIL: the install's server is not answering after the soak"
  soak_cleanup
  exit 1
fi
soak_cleanup
echo "soak PASS: {a.soak_min} min of agent-style load, every conversation finished, the engine log clean"
exit 0
"""


# ---------------------------------------------------------------- the long-ctx step (the plan gate-longctx)
#
# The 12-15 RCA (ref/RCA-paul-164k-20261215.md, item D): a 164K-token agent conversation on Paul's P40 was
# refused every one of its 72 requests - "elastic slots: the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no
# room for 164374 cells in slot 0", "BADM 0 0 solo: the solo session still holds it", "the GPU had no free
# memory for this request ... try it again" - because the slot budget was a fixed number, not the configured
# context, and no gate grew a conversation past ~130K on a single card.  The step's pass/fail parsing is pure,
# like the soak's, and pinned by tools/test_release_gate.py against those recorded lines (they FAIL it): the
# plan's refusal words (EngineOutOfVram / EngineOutOfRam, "no free memory", "could not hold"), the engine's own
# admission-failure lines, the 1.3.4 bug's shape - a budget refusal ending a request with its one token and
# finish length, which the client reads as max tokens - the needle (a fact planted in the first turn and checked
# in the last: a context truncated to fit loses it), and the restore's own evidence (the post-restart turn must
# come back from the session folder, not re-read from 0 - the RCA's failure lives in the restore path).

# The refusal lines the gate fails on: the plan's words (EngineOutOfVram / EngineOutOfRam - the driver's own
# exceptions, serve/qfn_engine.py - D-053's last resort, raised only at _leave_slot's bound since
# p3-qe-refusals-reland; "no free memory" - the old no-VRAM end's wording, gone from the driver with the re-land,
# the scan watching for its return; "could not
# hold" - the slot's admission-failure line, generate.cpp:28836), the engine's refusal reasons ("no RAM is
# left" / "no VRAM is left" - generate.cpp:18178's err texts; the driver's RAM_SHORT / VRAM_SHORT re-castings are
# gone with p3-qe-refusals-reland), the
# slot budget's line (the RCA's, generate.cpp:18178), BADM with a memory-refusal marker ("BADM <slot> 0
# ram" / "BADM <slot> 0 solo" - generate.cpp:29078's rule: a memory refusal always says solo or ram; a bare
# BADM 0 is the request ending as the engine said - a device refusal, nonfinite - and is not one), and - the
# plan p0-gm-per-engine item 3: any refusal within max_context fails the step on EVERY production engine -
# GLM's elastic refusal ("glm elastic: CUDA<n> context budget (<n> MB) has no room for another conversation's
# state", glm_multi.cu:849, and its "no expert slots left to give a context" err, :570 - the lines that stand
# after paul-kv-giveway-164k-2's item E too, which only steps the pool down to its working minimum before it;
# the give-down line itself - "the expert cache gives down to its working minimum" - is the cache yielding,
# not a refusal, and stays out: the refusal that follows names itself), and item E's own last-resort refusals
# on DS4 and GLM ("the expert cache beyond the load's take room gave all it can" - ds4_model.cu's
# el_deep_take; "the expert pool gave all it can" - glm_multi.cu's pool_give; b2c4736473, merged in the
# 1.3.10 rc - "gave all it can" names both).  The resident-budget's "has no room for any tier" line
# (generate.cpp:7747) stays clean, as does DS4's load-time "has no room for its parts" (ds4_model.cu:8689 -
# a load error the step's server-start fails on, not a request refusal).
LONGCTX_REFUSAL_RE = re.compile(
    r"EngineOutOfVram|EngineOutOfRam"
    r"|no free memory"
    r"|could not hold"
    r"|no RAM is left|no VRAM is left"
    r"|the slot budget \(SAGUARO_ELASTIC_SLOTS_MIB\) has no room"
    r"|has no room for another conversation's state"
    r"|no expert slots left to give a context"
    r"|gave all it can"
    r"|BADM \d+ 0 (?:ram|solo)\b")


def longctx_refusal_lines(text: str) -> list:
    """The refusal lines that fail the long-ctx step - one entry per offending line (the line itself, for the
    step's report).  The tool scans the engine log (the config's log carries the engine's stderr) and the
    server's own output (the INFO lines), and a failed request's error body, through this one parser."""
    return [ln.strip() for ln in text.splitlines() if LONGCTX_REFUSAL_RE.search(ln)]


def longctx_answer_verdict(finish, tokens, max_tokens) -> str | None:
    """None when the answer's end is honest; the reason when it is not.  A finish=length whose tokens are below
    the budget is the 1.3.4 bug's shape (test_batch_admit_fallback.py: "a budget refusal ending the request
    with its one token and finish length, which the client read as max tokens") - a refusal in disguise, and
    the plan's "finish=length below max_tokens FAILS the gate"; a finish=length with NO token count is the
    same check unreadable (a server omitting usage): the gate may not call it honest (gate-longctx #3), so
    it fails too; any end other than stop/length is the request not finished."""
    if finish is None:
        return "the answer reported no finish_reason"
    if finish == "length":
        if not isinstance(tokens, int):
            return ("finish=length with no completion_tokens: the answer's token count is absent, so the "
                    "1.3.4 shape (a refusal's one token ending the request with finish=length) cannot be "
                    "ruled out - a server omitting usage does not pass the honesty check")
        if tokens < max_tokens:
            return (f"finish=length below max_tokens ({tokens} < {max_tokens}): a refusal in disguise "
                    f"(the 1.3.4 bug's shape)")
    if finish not in ("stop", "length"):
        return f"finish_reason {finish!r}: the answer did not finish"
    return None


def longctx_needle_verdict(finish, tokens, max_tokens, answer, needle) -> str | None:
    """The needle turn's verdict (the plan: the needle is checked in the last turn): the planted fact must
    still be there - a context truncated to fit, or a restore that lost it, takes it with it - the answer must
    have finished (finish=length truncates it, and the needle turn asks for one line: its budget is not the
    point), and the end must be honest (longctx_answer_verdict first)."""
    why = longctx_answer_verdict(finish, tokens, max_tokens)
    if why:
        return why
    if finish != "stop":
        return (f"finish=length: the needle turn's answer was truncated (the budget {max_tokens} ran out - "
                f"the needle turn asks for one line)")
    if needle not in (answer or ""):
        return ("the needle is gone: the context was truncated to fit or the restore lost it "
                "(the conversation must hold what its first turn planted)")
    return None


# The restore's own evidence (the post-restart turn's lines): the engine's per-request context source
# (generate.cpp:26034's "INFO ctx_source=...", disk / ram - gpu is the live session, not a restore), the
# session folder's restore event, the conversation cache's own line, the server's read-back lines
# (qfn_engine.py:870's "reading ... back from disk", vision_smoke's check_disk anchors), and - the plan
# p0-gm-per-engine item 3, the GM gate on every production engine - DS4's slot keep taking a conversation back
# ("saguaro ds4 slots: took back a <n>-token conversation from ...", ds4_main.cpp's note: its stderr line and
# its "NOTE sessions:" line, which the server echoes) and GLM's slot take from disk ("glm slots: fast take
# <n> positions, ..." - glm_fast_path.cu; the RAM move, "fast take <n> positions from RAM", is not a restore
# of a saved conversation and stays out).  A turn with none of them re-read the prompt from 0 - the restore
# path never ran, and the RCA's failure lives in it.
LONGCTX_RESTORE_RE = re.compile(r"ctx_source=(?:disk|ram)\b|sess_event=restored|conversation cache: restored"
                                r"|back from disk|read back a saved conversation"
                                r"|took back a \d+-token conversation"
                                r"|glm slots: fast take \d+ positions(?! from RAM)")


def longctx_restore_lines(text: str) -> list:
    """The restore evidence lines in `text` (the engine/server log since the restart)."""
    return [ln.strip() for ln in text.splitlines() if LONGCTX_RESTORE_RE.search(ln)]


# The GM step's engines (the plan p0-gm-per-engine item 1; VER-4 / D-036: the GM gate holds for every
# production engine from P0): the config's family (maya_quants.family_of, through tools/config_names.py's
# engine_plan) and the name the step's output carries for it.
GM_ENGINES = (("qfn", "QFN/Qwen4"), ("deepseek", "DS4"), ("glm", "GLM"))


def longctx_engine_label(family: str) -> str:
    """The GM step's name for an engine family (the plan: each engine named in the output)."""
    for fam, label in GM_ENGINES:
        if fam == family:
            return label
    return family


# The impossible-config check (the plan p0-gm-per-engine item 1): a model that physically cannot run (the
# weights that must stay past a card's capacity) is refused at load with the numbers - the one ERR-12
# config_invalid line (p3-plan-at-load, PLAT-5).  force_config is WITHDRAWN (Ken 12-17, p3-force UPDATE 1,
# D-041: over-allocation is reported, never forced), so the check's "run under force_config labelled FORCED"
# half is retired with it; the refusal-at-load half is in the tree but not wired into this step yet, so the
# step prints this skip line (once per engine run) and the check is owed.
def longctx_impossible_skip() -> str:
    """The impossible-config check's skip line (the plan: "until then a skip line naming it")."""
    return ("SKIP impossible-config: a model that physically cannot run must be refused at load with the "
            "numbers (need vs have, the largest term, a suggested valid config - the ERR-12 config_invalid "
            "line; the planner is in this tree - p3-plan-at-load - but the check is not wired into this step "
            "yet, the plan p0-gm-per-engine item 1 names it); force_config is withdrawn (Ken 12-17, UPDATE 1, "
            "D-041: over-allocation is reported, never forced) - the run-under-FORCED half is retired")


def _step_long_ctx(beta: str, a) -> str:
    """The long-ctx step (the plan gate-longctx, the 12-15 RCA's item D; extended per engine by the plan
    p0-gm-per-engine item 1): EVERY production engine the install carries (QFN/Qwen4, DS4, GLM - the plan's
    list, each named in the output) gets the run, on the install's own config per engine (the most recently
    used one per family, tools/config_names.py's engine_plan; --config names one config and covers its engine
    alone).  Per engine, tools/qwen4/long_ctx_check.py grows one conversation in agent-style turns to
    --long-tokens (the plan: 200K, --longctx-tokens), takes the max_context conversation from the per-release
    saved file when the install carries one (the plan p0-gm-per-engine item 2: <beta>/longctx-session-<engine>
    - tools/qwen4/prepare_long_session.py built it once per release per host, so the gate restores it instead
    of growing it again; without it the conversation grows live, with a NOTE), restarts the server and
    continues it from the engine's saved-conversation folder (the needle recalled, the restore's own lines in
    the log), then runs two >=128K conversations at once.  Any refusal (EngineOutOfVram / EngineOutOfRam,
    "no free memory", "could not hold"), truncation (the needle gone) or finish=length below max_tokens fails
    the step - the parsing is release_gate's own (the tool imports it the way the soak step's scripts do: the
    install is a checkout of this tree).  An over-allocated config (the engine's load-time context check warns -
    plan gate-tool-fixes-1311 item 3, Ken 12-17: 2 x 512K on one P40) runs with a derived VALID config instead -
    the same file with --max-context reduced to what the box backs, written into the gate's out dir per engine,
    both configs named in the log."""
    pick = _config_pick(a) if a.config else ""
    only = ' --config "$CFG"' if a.config else ""
    return f"""BETA={beta}
cd "$BETA" || exit 1
{pick}{_out_block(a)}PLAN=$("$BETA/.venv/bin/python" tools/config_names.py --engine-plan{only}) || exit 1
if [ -z "$PLAN" ]; then echo "long-ctx: no production engine config in $BETA (qfn / deepseek / glm): the install is not set up for any production engine"; exit 1; fi
RC=0
while IFS=$'\\t' read -r ENGINE CFG; do
  echo "long-ctx [$ENGINE]: $CFG"
  # PLAN-gate-tool-fixes-1311 item 3 (Ken 12-17: 2 x 512K on one P40): an over-allocated config - the
  # engine's load-time context check warns - runs the long-ctx step with a derived VALID config: the same
  # file with --max-context reduced to what the box backs, written into the gate's out dir; the gate log
  # names both configs.  The warning is read from the install's own engine log (the monitor step loaded the
  # model with this config before this step); the derivation is release_gate's own (derive_longctx_config).
  LONGCTX_CFG="$CFG"
  LONGCTX_LOG=$(.venv/bin/python -c 'import json,sys; v=json.load(open(sys.argv[1])).get("log"); print(v if isinstance(v, str) else "")' "$CFG" 2>/dev/null)
  # (gate-tool-fixes-1311 #5: a config with no "log" key silently derived nothing - say so; and the warning
  #  the derivation reads is the install log's NEWEST (append-only, last line wins each figure): if the
  #  monitor step found the server already up, the newest warning may be an earlier load's, with a different
  #  config - the derived config's echo names that)
  if [ -z "$LONGCTX_LOG" ]; then
    echo "NOTE long-ctx [$ENGINE]: the config names no \"log\" key - no over-allocation warning can be read, the step runs the config as given (the step's own refusals are the judge)"
  fi
  DERIVED=$(.venv/bin/python - "$CFG" "$LONGCTX_LOG" "$GATE_OUT/longctx-derived-$ENGINE.json" <<'LONGCTXDERIVE'
import sys
sys.path.insert(0, "tools")
import release_gate as RG
p = RG.derive_longctx_config(sys.argv[1], sys.argv[2] or None, sys.argv[3])
print(p or "")
LONGCTXDERIVE
)
  if [ -n "$DERIVED" ]; then
    echo "the config $CFG is over-allocated for this box (the engine's load-time context check warns - the install log's newest such warning, which an earlier load with a different config could have left): the long-ctx step runs the derived config $DERIVED (--max-context reduced to what the box backs; the gate log names both configs)"
    LONGCTX_CFG="$DERIVED"
  fi
  SESS="$BETA/longctx-session-$ENGINE"
  if [ -d "$SESS" ]; then
    "$BETA/.venv/bin/python" tools/qwen4/long_ctx_check.py --config "$LONGCTX_CFG" --root "$BETA" --port {a.port} --long-tokens {a.longctx_tokens} --timeout {a.longctx_timeout} --prepared-session "$SESS" --out "$GATE_OUT"{_keep_work_arg(a)} || RC=1
  else
    echo "NOTE long-ctx [$ENGINE]: no prepared session $SESS - the max_context conversation is grown live (the plan p0-gm-per-engine item 2: prepare it once per release per host with tools/qwen4/prepare_long_session.py --config \\"$CFG\\" --out \\"$SESS\\")"
    "$BETA/.venv/bin/python" tools/qwen4/long_ctx_check.py --config "$LONGCTX_CFG" --root "$BETA" --port {a.port} --long-tokens {a.longctx_tokens} --timeout {a.longctx_timeout} --out "$GATE_OUT"{_keep_work_arg(a)} || RC=1
  fi
done <<< "$PLAN"
exit $RC
"""


# ----------------------------------------------------------------- the Windows host (the win11 VM on mortar)
#
# The VM has no GPU passthrough yet, so these are the steps that hold without a card: the stock PC check, the
# stock setup up to the engine build (the card rules faked - a stand-in nvidia-smi saying the tester's RTX 3070 -
# and --cuda-arch naming the build's architectures), the build log (its warnings included: the Windows builds
# have never been gated), the engine's DLL path (the tester's 0xC0000135), and the stock update replacing a
# running engine file.  The model steps (served-smoke, monitor, page, restart-saves, load) are the same steps the
# Linux hosts run, with the install's own commands; each SKIPs while nvidia-smi does not answer and runs once the
# VM gets a GPU.  The transport is ssh to the VM's OpenSSH server (Win11's optional feature) with PowerShell as
# the remote shell - the win2 tasks themselves left no remote mechanism in the tree (the 12-07/08 builds were
# hand runs at the VM's console), so the gate's own ssh alias mechanism is the one it reuses.
#
# The steps never run START-SAGUARO.bat: its `if errorlevel 1 pause` hangs an unattended run (pause waits for a
# keypress on the console) and it masks the exit code behind that pause - the steps run the python entry the bat
# reaches, with the bat's own .venv bootstrap.  A bare-name spawn on Windows only ever finds .exe on PATH (never
# a .bat shim), which is why the stand-in nvidia-smi is compiled to an .exe with the .NET Framework's own csc.exe
# (in-box on Windows 11) rather than dropped on PATH as a script.

def _psq(s) -> str:
    """A PowerShell single-quoted string: literal, the one escape being a doubled single quote."""
    return "'" + str(s).replace("'", "''") + "'"


def _win_venv() -> str:
    """The .venv bootstrap, START-SAGUARO.bat's own: its repair of a .venv from an earlier run that failed
    half-way (a python but no pip), its :findpy pick of a working 64-bit Python 3.10+ - the py launcher, then
    python on PATH (the probe rejects the Microsoft Store stub and a too-old one), then the per-user folders -
    and its :venv create.  Nothing is pip-installed here: saguaro.py installs what the run needs into the .venv
    itself (the bat pip-installs nothing before a run either)."""
    return """if (Test-Path ".venv\\Scripts\\python.exe") {
  # a .venv from an earlier run that failed half-way has a python but no pip: start it again (the bat's repair)
  & ".venv\\Scripts\\python.exe" -m pip --version *> $null
  if ($LASTEXITCODE -ne 0) { Remove-Item -Recurse -Force ".venv" }
}
if (-not (Test-Path ".venv\\Scripts\\python.exe")) {
  $pyExe = $null
  $pyPre = @()
  if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3 -c "import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" *> $null
    if ($LASTEXITCODE -eq 0) { $pyExe = "py"; $pyPre = @("-3") }
  }
  if (-not $pyExe -and (Get-Command python -ErrorAction SilentlyContinue)) {
    & python -c "import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" *> $null
    if ($LASTEXITCODE -eq 0) { $pyExe = "python" }
  }
  if (-not $pyExe) {
    foreach ($v in "313", "312", "311", "310") {
      $cand = Join-Path $env:LOCALAPPDATA "Programs\\Python\\Python$v\\python.exe"
      if (Test-Path $cand) { $pyExe = $cand; break }
    }
  }
  if (-not $pyExe) {
    Write-Output "no 64-bit Python 3.10+ on this PC: install it (winget install -e --id Python.Python.3.12 --scope user), then run the gate again"
    exit 1
  }
  & $pyExe @($pyPre + @("-m", "venv", ".venv"))
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path ".venv\\Scripts\\python.exe")) { Write-Output "the .venv was not created"; exit 1 }
}
"""


def _win_fake_card() -> str:
    """The card rules faked: the VM has no GPU passthrough, so nvidia-smi does not answer and the check / setup
    would refuse a PC with no card.  A stand-in nvidia-smi.exe - the tester's RTX 3070 (8 GB, compute capability
    8.6, a CUDA 13-era driver: 581.80, over the 580 CUDA 13 asks) - compiled with the .NET Framework's own csc.exe
    into the install's scratch folder and put at the front of PATH, so the card rules run against that card
    exactly as they would against the tester's (the 8 GB is what drives the small-card rules, the 8.6 the arch)."""
    return """$fake = Join-Path $BETA "scratch\\gate-fake"
New-Item -ItemType Directory -Force -Path $fake | Out-Null
$csc = Join-Path $env:WINDIR "Microsoft.NET\\Framework64\\v4.0.30319\\csc.exe"
if (-not (Test-Path $csc)) { $csc = Join-Path $env:WINDIR "Microsoft.NET\\Framework\\v4.0.30319\\csc.exe" }
if (-not (Test-Path $csc)) { Write-Output "no .NET Framework csc.exe to compile the stand-in nvidia-smi with (Windows 11 carries it in-box)"; exit 1 }
$cs = @(
  'using System;',
  'class FakeNvidiaSmi {',
  '  static void Main(string[] a) {',
  '    string s = string.Join(" ", a);',
  '    if (s.Contains("memory.used")) { Console.WriteLine("0, 0"); return; }',
  '    if (s.Contains("query-gpu")) {',
  '      if (s.Contains("display_active")) { Console.WriteLine("0, NVIDIA GeForce RTX 3070, 8192, 8.6, 581.80, 00000000:01:00.0, Disabled"); return; }',
  '      Console.WriteLine("0, NVIDIA GeForce RTX 3070, 8192, 8.6, 581.80, 00000000:01:00.0"); return;',
  '    }',
  '  }',
  '}'
)
Set-Content -Path (Join-Path $fake "FakeNvidiaSmi.cs") -Value $cs
& $csc /nologo "/out:${fake}\\nvidia-smi.exe" (Join-Path $fake "FakeNvidiaSmi.cs")
if (-not (Test-Path (Join-Path $fake "nvidia-smi.exe"))) { Write-Output "the stand-in nvidia-smi did not compile"; exit 1 }
$env:PATH = $fake + ";" + $env:PATH
"""


def _win_gpu_gate(name: str) -> str:
    """The model steps' card gate: nvidia-smi not answering (the VM has no GPU passthrough yet) is a SKIP, not a
    FAIL - the step applies once the VM gets a GPU (docs/RELEASE-CHECKS.md's browser-gate idiom: a host that
    cannot check never pays for a model load, and a SKIP is a pass, not a failed release)."""
    return f"""$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $smi) {{ Write-Output "SKIP {name}: no nvidia-smi on this host - the model steps apply once the VM has a GPU"; exit 0 }}
& nvidia-smi --query-gpu=name --format=csv,noheader 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {{ Write-Output "SKIP {name}: nvidia-smi did not answer - the model steps apply once the VM has a GPU"; exit 0 }}
"""


def _win_config_pick(a) -> str:
    """The CFG block the steps that run against the install's own server share (the Linux _config_pick's shape):
    the config named with --config when there is one (and it must exist), else the beta install's most recently
    used saguaro-*.json - no config means the install is not set up, and the step says so."""
    cfg = _psq(a.config) if a.config else ""
    return (f"if (-not (Test-Path {cfg})) {{ Write-Output \"the config {a.config} is not on the host\"; exit 1 }}\n"
            f"$CFG = {cfg}\n" if a.config else
            '$CFG = (Get-ChildItem "$BETA\\saguaro-*.json" -ErrorAction SilentlyContinue |\n'
            '        Where-Object { $_.Name -ne "saguaro-bench.json" } |\n'
            '        Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName\n'
            'if (-not $CFG) { Write-Output "no run config (saguaro-*.json) in $($BETA): the beta install is not set up - the setup step stops before the model download on purpose; run saguaro.py --setup --model qwen4 --download-model once, then run the gate again"; exit 1 }\n')


def _win_server_up(a) -> str:
    """The PORT/start block the monitor and page steps share (the Linux _server_up's shape): the config's port
    (8080 when the config does not say), and - when the server is not already answering on it - the stock start
    (saguaro.py --config, in its own process), waited for until /health answers or the start dies, the wait
    a.start_timeout seconds long.  After it, $started names the process the step started ($null when the server
    was already up); _win_server_down stops it.  (Windows: stopping the started saguaro.py ends its server and
    engine too - the setup's job object closes with the process, end_with_me's rule.)"""
    waits = max(1, a.start_timeout // 2)
    return f"""$PORT = & ".venv\\Scripts\\python.exe" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("port", 8080))' "$CFG" 2>$null
if (-not $PORT) {{ $PORT = 8080 }}
$health = "http://127.0.0.1:$PORT/health"
$started = $null
$up = $false
curl.exe -fsS -o NUL --max-time 5 $health 2>$null | Out-Null
if ($LASTEXITCODE -eq 0) {{ $up = $true }}
if (-not $up) {{
  Write-Output "the install's server is not answering on its port $($PORT): starting it (the stock start)"
  $started = Start-Process -FilePath (Join-Path $BETA ".venv\\Scripts\\python.exe") -WorkingDirectory $BETA -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $BETA "saguaro-gate-server.log") -RedirectStandardError (Join-Path $BETA "saguaro-gate-server.err.log") -ArgumentList ('saguaro.py --config "' + $CFG + '"')
  for ($i = 0; $i -lt {waits}; $i++) {{
    curl.exe -fsS -o NUL --max-time 5 $health 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) {{ $up = $true; break }}
    if (-not (Get-Process -Id $started.Id -ErrorAction SilentlyContinue)) {{
      Write-Output "the start ended; saguaro-gate-server.err.log:"
      Get-Content (Join-Path $BETA "saguaro-gate-server.err.log") -Tail 5 -ErrorAction SilentlyContinue
      exit 1
    }}
    Start-Sleep -Seconds 2
  }}
  if (-not $up) {{
    Write-Output "the server did not come up in {a.start_timeout} s; saguaro-gate-server.err.log:"
    Get-Content (Join-Path $BETA "saguaro-gate-server.err.log") -Tail 5 -ErrorAction SilentlyContinue
    Stop-Process -Id $started.Id -Force -ErrorAction SilentlyContinue
    exit 1
  }}
}}
"""


def _win_server_down() -> str:
    """The stop block for what _win_server_up started: terminate, a moment, then taskkill /T - only when the step
    started it (a server that was already up, a service of the install, is never touched)."""
    return """if ($started) {
  Stop-Process -Id $started.Id -Force -ErrorAction SilentlyContinue
  Start-Sleep -Seconds 5
  if (Get-Process -Id $started.Id -ErrorAction SilentlyContinue) { taskkill /F /T /PID $started.Id 2>$null | Out-Null }
}
"""


def steps_for_win(ref: str, a) -> list:
    """The win host's steps, in the order the gate runs them (the docstring's list)."""
    only, skip = _step_selection(a)
    beta = a.beta.rstrip("\\").rstrip("/") or "\\"
    steps = [("update", _step_update_win(ref, beta)),
             ("stock-start", _step_stock_start_win(beta, a)),
             ("check", _step_check_win(beta)),
             ("setup", _step_setup_win(beta, a)),
             ("build-log", _step_build_log_win(beta)),
             ("probe", _step_probe_win(beta)),
             ("update-running", _step_update_running_win(ref, beta)),
             ("served-smoke", _step_served_smoke_win(beta, a)),
             ("monitor", _step_monitor_win(beta, a)),
             ("page", _step_page_win(beta, a)),
             ("restart-saves", _step_restart_saves_win(beta, a)),
             ("long-answer", _step_long_answer_win(beta, a)),
             ("long-ctx", _step_long_ctx_win(beta, a)),
             ("ram-growth", _step_ram_growth_win())]
    if a.load or (only and "load" in only):
        steps.append(("load", _step_load_win(beta, a)))
    if soak_wanted(ref, a) or (only and "soak" in only and not getattr(a, "no_soak", False)):
        steps.append(("soak", _step_soak_win(beta, a)))
    return _apply_step_selection(steps, only, skip, _BASE_WIN_STEPS + ("load",))


def _step_update_win(ref: str, beta: str) -> str:
    """The stock install/update: a missing beta install is cloned (the README's clone line) and the checkout moved
    to <ref> - the setup step sets it up (its card rules are faked, which a fresh install's stock setup cannot do
    on a cardless VM); an existing one takes the stock update too (saguaro.py --update --ref: the ref checked out
    above, then every installed config's changed engines rebuilt - the Linux gate's ./saguaro.sh --update --ref)."""
    return (f"$BETA = {_psq(beta)}\n"
            f"$env:GATE_REF = {_psq(ref)}\n"
            + """if (-not (Test-Path (Join-Path $BETA ".git"))) {
  git clone {REPO_URL} $BETA
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Set-Location $BETA
git fetch origin --tags
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
git checkout $env:GATE_REF
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if (Test-Path ".venv\\Scripts\\python.exe") {
  # an existing install takes the stock update; a fresh clone has no config and no .venv yet - the setup step
  # does it (with the card rules faked)
  & ".venv\\Scripts\\python.exe" saguaro.py --update --ref $env:GATE_REF
  exit $LASTEXITCODE
}
exit 0
""".replace("{REPO_URL}", REPO_URL))


def _step_check_win(beta: str) -> str:
    """The stock PC check: saguaro.py --check - what START-SAGUARO.bat --check runs (the .bat itself is not: its
    pause hangs an unattended run and masks the exit code).  The card rules run against the stand-in nvidia-smi
    (the tester's RTX 3070): the VM has no card, so the check would otherwise refuse a PC with none."""
    return (f"$BETA = {_psq(beta)}\n"
            + "Set-Location $BETA\n"
            + _win_venv() + _win_fake_card()
            + 'Write-Output "the stock PC check (the card rules faked: a stand-in nvidia-smi saying the tester RTX 3070)"\n'
            + '& ".venv\\Scripts\\python.exe" saguaro.py --check\n'
            + "exit $LASTEXITCODE\n")


def _step_setup_win(beta: str, a) -> str:
    """The stock setup up to the engine build: --setup --model qwen4 --yes --no-start --cuda-arch <n>, the card
    rules faked as the check step's, --cuda-arch naming the build's architectures (the tester's 3070's by
    default), --yes taking the model download's no - the setup stops at "Nothing was downloaded" with the engine
    built (saguaro.py's main: a setup with no config written exits 0).  The step then holds it to the build: the
    engine exe is there, and its stamp carries every architecture asked for - the tester's sm_86 bug was an
    engine built for the wrong architecture, and the stamp is the build's own word on what it built for."""
    return (f"$BETA = {_psq(beta)}\n"
            f"$env:GATE_CUDA_ARCH = {_psq(a.cuda_arch)}\n"
            + "Set-Location $BETA\n"
            + _win_venv() + _win_fake_card()
            + 'Write-Output "the stock setup up to the engine build (the card rules faked; --cuda-arch '
            + str(a.cuda_arch) + ' names the build\'s architectures; the model download is left: --yes takes its no)"\n'
            + f'& ".venv\\Scripts\\python.exe" saguaro.py --setup --model qwen4 --yes --no-start --cuda-arch {_psq(a.cuda_arch)}\n'
            + "$rc = $LASTEXITCODE\n"
            + "if ($rc -ne 0) { exit $rc }\n"
            + _win_engine_check())


def _win_engine_check() -> str:
    """The setup step's hold on the build: the engine exe is there, the stamp exists, and the stamp carries every
    architecture --cuda-arch asked for (the tester's RTX 3070 found an engine built for the wrong architecture)."""
    return """$exe = "build\\qfn\\saguaro-qfn.exe"
if (-not (Test-Path $exe)) { Write-Output "the setup finished but the engine is not there ($exe)"; exit 1 }
$stamp = Get-Content "build\\MAYA-BUILD.json" -Raw | ConvertFrom-Json
if (-not $stamp) { Write-Output "no build stamp (build\\MAYA-BUILD.json): the engine was not compiled here"; exit 1 }
$have = @($stamp.archs | ForEach-Object { [int]$_ })
$bad = @()
foreach ($w in ($env:GATE_CUDA_ARCH -replace ';', ',' -split ',')) {
  $w = $w.Trim()
  if ($w -and $have -notcontains [int]$w) { $bad += $w }
}
if ($bad.Count -gt 0) {
  Write-Output ("the engine was not built for every architecture asked for (missing sm_" + ($bad -join ", sm_") + "; the stamp says " + ($stamp.archs -join ",") + ")")
  exit 1
}
Write-Output "the engine is built: $exe (the stamp's archs: $($stamp.archs -join ','))"
exit 0
"""


def _step_build_log_win(beta: str) -> str:
    """The build log clean - and warning-free: the setup's whole output (saguaro-setup.log, when the TUI wrote it)
    carries no stop marker ([X]), and the compile logs (build-engine.log, build-vision.log - rewritten by every
    compile step) no error line and no compiler warning line either.  The Windows builds have never been gated,
    and the plan names the build log's warnings: MSVC's "warning Cxxxx" and clang's / nvcc's "warning: " fail the
    step (CMake's own "CMake Warning:" is not a compiler warning and does not).  A missing log is clean: nothing
    was compiled this run."""
    return (f"$BETA = {_psq(beta)}\n"
            + "Set-Location $BETA\n"
            + """$rc = 0
if (Test-Path "saguaro-setup.log") {
  $stopped = @(Select-String -Path "saguaro-setup.log" -Pattern '\\[X\\]')
  if ($stopped.Count -gt 0) {
    Write-Output "saguaro-setup.log: the setup stopped:"
    $stopped | Select-Object -Last 3 | ForEach-Object { Write-Output $_.Line }
    $rc = 1
  }
}
foreach ($lg in @("build-engine.log", "build-vision.log")) {
  if (-not (Test-Path $lg)) { continue }
  $errs = @(Select-String -Path $lg -CaseSensitive -Pattern '(^| )(fatal )?error:|error C[0-9]|FAILED:|ninja: build stopped')
  if ($errs.Count -gt 0) {
    Write-Output "${lg}: the compile stopped:"
    $errs | Select-Object -Last 3 | ForEach-Object { Write-Output $_.Line }
    $rc = 1
  }
  $warns = @(Select-String -Path $lg -Pattern 'warning C[0-9]+|warning: ' -CaseSensitive)
  if ($warns.Count -gt 0) {
    Write-Output "${lg}: $($warns.Count) warning line(s) - the gate fails a build that warns:"
    $warns | Select-Object -Last 5 | ForEach-Object { Write-Output $_.Line }
    $rc = 1
  }
}
exit $rc
""")


def _step_probe_win(beta: str) -> str:
    """The probe's DLL path: build/qfn/saguaro-qfn.exe --version (the engine's own word, answered before any GPU
    is touched) with the stamp's lib_dirs first on the search path - the rule the setup's probe runs under (the
    server's child_env rule in one helper).  The tester's RTX 3070 died here with 0xC0000135 (a DLL not found:
    CUDA installed in the same session, its folder not on the console's PATH); an engine that cannot load its
    DLLs fails this step with the code decoded."""
    return (f"$BETA = {_psq(beta)}\n"
            + "Set-Location $BETA\n"
            + """$stamp = Get-Content "build\\MAYA-BUILD.json" -Raw | ConvertFrom-Json
if (-not $stamp) { Write-Output "no build stamp (build\\MAYA-BUILD.json): the setup step builds the engine"; exit 1 }
foreach ($d in @($stamp.lib_dirs)) {
  if ($d -and (Test-Path $d)) { $env:PATH = $d + ";" + $env:PATH }
}
Write-Output ("the engine's probe: build\\qfn\\saguaro-qfn.exe --version (the stamp's lib_dirs first on PATH: " + (@($stamp.lib_dirs) -join "; ") + ")")
& "build\\qfn\\saguaro-qfn.exe" --version
$rc = $LASTEXITCODE
if ($rc -lt 0) { $rc = $rc + 4294967296 }   # NTSTATUS exits come back signed (0xC0000135 as -1073741515)
if ($rc -eq 3221225781) { Write-Output "0xC0000135: a DLL the engine needs was not found - the CUDA folder the build names is not reachable (the folders searched: " + (@($stamp.lib_dirs) -join "; ") + ")" }
if ($rc -eq 3221225785) { Write-Output "0xC0000139: an entry point was not found - the engine was built against a different CUDA than the one on this PC" }
if ($rc -eq 3221225477) { Write-Output "0xC0000005: the engine died with an access violation" }
if ($rc -eq 3221226505) { Write-Output "0xC0000409: the engine fast-failed (a stack check / security failure)" }
exit $rc
""")


def _step_update_running_win(ref: str, beta: str) -> str:
    """The stock update replacing a running engine: on Windows a running engine .exe cannot be written over,
    though it can be renamed - the update's file-in-use rule moves the one from before aside
    (<exe>.update-running) and the build writes the new one at its place (win2-update's rule).  The gate holds
    the engine file with a handle that carries exactly the lock a running .exe does for the two things the rule
    does to it (a write-open refused, a rename allowed): no process runs the engine - that would need a GPU, a
    model and a server - but what the rule interacts with is the file's lock, not the process.  The stamp's src
    is staled and an engine source touched, so the update must rebuild the engine and its link must reach the
    held file: the aside rule's moment is the rebuild that follows, the only way to tell the rule works from a
    build that never touched the locked file (a ref without the rule fails here: the link cannot write the held
    file, and the update rolls back).  (A failed rebuild rolls the update back: the engine from before comes
    back and the stamp with it.)"""
    return (f"$BETA = {_psq(beta)}\n"
            f"$env:GATE_REF = {_psq(ref)}\n"
            + "Set-Location $BETA\n"
            + """$exe = "build\\qfn\\saguaro-qfn.exe"
if (-not (Test-Path $exe)) { Write-Output "no engine at $($exe): the setup step builds it"; exit 1 }
$hold = $null
try { $hold = [System.IO.File]::Open((Resolve-Path $exe).Path, "Open", "Read", "Read, Delete") }
catch { Write-Output "the engine file could not be held ($($_.Exception.Message))"; exit 1 }
if (-not $hold) { Write-Output "the engine file could not be held"; exit 1 }
$cfg = Join-Path $BETA "scratch\\gate-update-config.json"
New-Item -ItemType Directory -Force -Path (Split-Path $cfg) | Out-Null
$exe_abs = (Resolve-Path $exe).Path
$stampPath = "build\\MAYA-BUILD.json"
$stamp = Get-Content $stampPath -Raw | ConvertFrom-Json
if (-not $stamp) { Write-Output "no build stamp ($stampPath): the setup step builds the engine"; exit 1 }
# (lib_dirs as the setup writes them: without CUDA's folder the update's plan check cannot start the engine)
[System.IO.File]::WriteAllText($cfg, (@{ exe = $exe_abs; backend = "cuda"; lib_dirs = @($stamp.lib_dirs) } | ConvertTo-Json))
$stamp.src = "0000000000000000000000000000000000000000"   # staled on purpose: the update must rebuild
[System.IO.File]::WriteAllText((Resolve-Path $stampPath).Path, ($stamp | ConvertTo-Json -Depth 6))
# an engine source touched, so the rebuild has something to do: the checkout is already at the ref the setup
# built, and without a changed source ninja finds nothing to do and never relinks - the held file never reached
$units = @(Get-ChildItem "engines\\qfn\\src" -Recurse -File -ErrorAction SilentlyContinue |
  Where-Object { $_.Extension -in ".c", ".cc", ".cpp", ".cu" })
if ($units.Count -eq 0) { Write-Output "no engine sources under engines\\qfn\\src: the update has nothing to rebuild"; exit 1 }
foreach ($u in $units) { $u.LastWriteTime = Get-Date }
$rc = 0
try {
  Write-Output "the stock update with the engine file held (a write-open refused, a rename allowed - the lock a running .exe carries)"
  & ".venv\\Scripts\\python.exe" saguaro.py --update --ref $env:GATE_REF --config $cfg
  $rc = $LASTEXITCODE
} finally {
  $hold.Dispose()
}
if ($rc -ne 0) { exit $rc }
$aside = "$exe.update-running"
if (Test-Path $aside) { Write-Output "the engine from before is aside ($aside) - a leftover the next --update clears when nothing holds it" }
Write-Output "the update replaced the held engine: the new one is at $exe"
exit 0
""")


def _win_out() -> str:
    """GATE_OUT (plan gate-tool-fixes item 1), PowerShell: the gate's own out dir in the install's scratch -
    the step tools copy their logs there and remove their temp work dirs (the session saves with them) on
    exit.  (The win model steps SKIP while nvidia-smi does not answer, so this runs before any of them
    starts - the folder is made once, cheaply.)"""
    return ('$GATE_OUT = Join-Path $BETA "scratch\\gate-out"\n'
            "New-Item -ItemType Directory -Force -Path $GATE_OUT | Out-Null\n")


def _step_served_smoke_win(beta: str, a) -> str:
    """answer / stream / thinking / tool / parallel / drafting (tools/qwen4/served_smoke.py's items): the install's
    own run config, on the gate's own port - the tool starts and stops its own server.  SKIPs without a card."""
    return (f"$BETA = {_psq(beta)}\n"
            + "Set-Location $BETA\n"
            + _win_gpu_gate("served-smoke") + _win_config_pick(a) + _win_out()
            + f'& ".venv\\Scripts\\python.exe" tools\\qwen4\\served_smoke.py --config "$CFG" --root "$BETA" --port {a.port} --out "$GATE_OUT"{_keep_work_arg(a)}\n'
            + "exit $LASTEXITCODE\n")


def _step_monitor_win(beta: str, a) -> str:
    """The CLI: saguaro.py monitor --once against the install's own server (started with the stock start when it
    is not already up, and stopped again when the gate started it).  SKIPs without a card."""
    return (f"$BETA = {_psq(beta)}\n"
            + "Set-Location $BETA\n"
            + _win_gpu_gate("monitor") + _win_config_pick(a) + _win_server_up(a)
            + 'Write-Output "the CLI: saguaro.py monitor --once (the install\'s own port $PORT)"\n'
            + '& ".venv\\Scripts\\python.exe" saguaro.py monitor --once --config "$CFG"\n'
            + "$rc = $LASTEXITCODE\n"
            + _win_server_down() + "exit $rc\n")


def _step_page_win(beta: str, a) -> str:
    """The web app, headless: tools/page_check.py against the install's own server - the same pages, console
    errors and failed requests the Linux page step fails on.  A host with no browser (or no card) prints SKIP and
    passes; the browser check runs before the server start, so a host that cannot check never pays for a model
    load."""
    browser_gate = ('& ".venv\\Scripts\\python.exe" -c \'import sys; sys.path.insert(0, "tools"); '
                    'import page_check; sys.exit(0 if page_check.find_browser() else 1)\' 2>$null\n'
                    'if ($LASTEXITCODE -ne 0) {\n'
                    '  Write-Output "SKIP page: no chromium/chromium-browser/google-chrome on this host - the pages were not loaded; open the install\'s page by hand"\n'
                    '  exit 0\n'
                    '}\n')
    return (f"$BETA = {_psq(beta)}\n"
            + "Set-Location $BETA\n"
            + _win_gpu_gate("page") + browser_gate + _win_config_pick(a) + _win_server_up(a)
            + 'Write-Output "the pages: tools/page_check.py against the install\'s own server (its port $PORT)"\n'
            + '& ".venv\\Scripts\\python.exe" tools\\page_check.py "http://127.0.0.1:$PORT"\n'
            + "$rc = $LASTEXITCODE\n"
            + _win_server_down() + "exit $rc\n")


def _step_restart_saves_win(beta: str, a) -> str:
    """A restart with saves: tools/qwen4/vision_smoke.py --saves on the install's own config - a picture
    conversation, the server restarted, the follow-up read back from disk (and the picture items).  SKIPs without
    a card."""
    return (f"$BETA = {_psq(beta)}\n"
            + "Set-Location $BETA\n"
            + _win_gpu_gate("restart-saves") + _win_config_pick(a) + _win_out()
            + f'& ".venv\\Scripts\\python.exe" tools\\qwen4\\vision_smoke.py --config "$CFG" --root "$BETA" --port {a.port} --saves --out "$GATE_OUT"{_keep_work_arg(a)}\n'
            + "exit $LASTEXITCODE\n")


def _step_long_answer_win(beta: str, a) -> str:
    """One long answer (PLAN-metal-slot-watchdog's gate step): tools/qwen4/long_answer_check.py on the install's
    own config - one thinking answer of --long-tokens tokens, then the engine log scanned for the watchdog's
    "no progress for" line.  SKIPs without a card."""
    return (f"$BETA = {_psq(beta)}\n"
            + "Set-Location $BETA\n"
            + _win_gpu_gate("long-answer") + _win_config_pick(a) + _win_out()
            + f'& ".venv\\Scripts\\python.exe" tools\\qwen4\\long_answer_check.py --config "$CFG" --root "$BETA" --port {a.port} --max-tokens {a.long_tokens} --out "$GATE_OUT"{_keep_work_arg(a)}\n'
            + "exit $LASTEXITCODE\n")


def _step_long_ctx_win(beta: str, a) -> str:
    """The long-ctx step on the Windows VM (the plan gate-longctx): tools/qwen4/long_ctx_check.py on the
    install's own config - the tool starts and stops its own server, like the Linux step.  SKIPs without a
    card."""
    return (f"$BETA = {_psq(beta)}\n"
            + "Set-Location $BETA\n"
            + _win_gpu_gate("long-ctx") + _win_config_pick(a) + _win_out()
            + f'& ".venv\\Scripts\\python.exe" tools\\qwen4\\long_ctx_check.py --config "$CFG" --root "$BETA" --port {a.port} --long-tokens {a.longctx_tokens} --timeout {a.longctx_timeout} --out "$GATE_OUT"{_keep_work_arg(a)}\n'
            + "exit $LASTEXITCODE\n")


def _step_load_win(beta: str, a) -> str:
    """The short load run, for the engines that changed (--load): tools/parity_load.py --steady-s <n>.  SKIPs
    without a card (and where the tree has no such tool)."""
    return (f"$BETA = {_psq(beta)}\n"
            + "Set-Location $BETA\n"
            + _win_gpu_gate("load")
            + 'if (-not (Test-Path "tools\\parity_load.py")) { Write-Output "SKIP load: tools/parity_load.py is not in this tree"; exit 0 }\n'
            + f'& ".venv\\Scripts\\python.exe" tools\\parity_load.py --steady-s {a.steady_s}\n'
            + "exit $LASTEXITCODE\n")


def _step_soak_win(beta: str, a) -> str:
    """The soak step on the Windows VM: the same flow as the Linux hosts, in PowerShell - the card gate first
    (SKIP while nvidia-smi does not answer: the VM has no GPU passthrough yet, and a SKIP is a pass, not a
    failed release), the install's own server started as the monitor/page steps do, the model load waited for,
    the bench in a loop with the long answer beside it (the same python the Linux step writes, here as files -
    PS here-strings @'...'@ are literal), the log scan and the verdict through this tree's own parsers
    (release_gate's soak_stop_lines / soak_pass_verdict / soak_summary), the server stopped as
    _win_server_down does."""
    cleanup = ("& $soakCleanup\n" + _win_server_down())
    return (f"$BETA = {_psq(beta)}\n"
            + "Set-Location $BETA\n"
            + _win_gpu_gate("soak") + _win_config_pick(a) + _win_server_up(a)
            + f"""$py = Join-Path $BETA ".venv\\Scripts\\python.exe"
$soakDir = Join-Path $BETA "scratch\\gate-soak"
if (Test-Path $soakDir) {{ Remove-Item -Recurse -Force $soakDir }}
New-Item -ItemType Directory -Force -Path $soakDir | Out-Null
$soakCleanup = {{ Remove-Item -Force (Join-Path $soakDir "key") -ErrorAction SilentlyContinue }}
# the host's slot count (the config's parallel), the log, and the install's own API key (never printed; a file
# the tools send as Bearer, removed by the cleanup)
$SLOTS = & $py -c 'import json,sys; print(int(json.load(open(sys.argv[1])).get("parallel") or 1))' "$CFG" 2>$null
if (-not $SLOTS -or "$SLOTS" -notmatch '^\\d+$') {{ $SLOTS = 1 }}
$CONVS = [int]$SLOTS + 2
$LOG = & $py -c 'import json,sys; v=json.load(open(sys.argv[1])).get("log"); print(v if isinstance(v, str) else "")' "$CFG" 2>$null
$KEY = & $py -c 'import json,sys; v=json.load(open(sys.argv[1])).get("api_key"); print(v if isinstance(v, str) else (v[0] if isinstance(v, list) and v else ""))' "$CFG" 2>$null
$KEYFILE = ""
if ($KEY) {{ Set-Content -Path (Join-Path $soakDir "key") -Value $KEY -NoNewline -Encoding ASCII; $KEYFILE = Join-Path $soakDir "key"; $KEY = $null }}
$LOG_OFFSET = 0
if ($LOG -and (Test-Path $LOG)) {{ $LOG_OFFSET = (Get-Item $LOG).Length }}
Write-Output "the soak ({a.soak_min} min): $CONVS conversations at once (the host's $SLOTS slots + 2, overloaded), 8 turns, 5-40 s tool gaps, ~12000-token system prompts, ~1500-token tool results, 1024-token answers - tools\\qwen4\\ckpt_reuse_bench.py in a loop, plus the long answer (the long_answer_check step's prompt)"
# the model load's wait, the long answer, the verdict and the log scan: the same python the Linux step writes
@'
{SOAK_WAIT_PY}
'@ | Set-Content -Path (Join-Path $soakDir "wait.py") -Encoding UTF8
$env:SOAK_PORT = "$PORT"; $env:SOAK_KEY_FILE = "$KEYFILE"; $env:SOAK_WAIT_S = "{a.start_timeout}"
& $py (Join-Path $soakDir "wait.py")
if ($LASTEXITCODE -ne 0) {{
  Write-Output "soak FAIL: the model did not load (or the server is not answering on $PORT); the soak cannot start"
{cleanup}
  exit 1
}}
@'
{SOAK_LONG_PY}
'@ | Set-Content -Path (Join-Path $soakDir "long.py") -Encoding UTF8
$long = Start-Process -FilePath $py -ArgumentList (Join-Path $soakDir "long.py") -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $soakDir "long.out") -RedirectStandardError (Join-Path $soakDir "long.err")
# the bench loop: a pass at a time until the deadline (a pass may outlast it - the pass in flight finishes)
$end = (Get-Date).AddMinutes({a.soak_min})
$pass = 0
$rcAll = 0
while ((Get-Date) -lt $end) {{
  $pass++
  $bench = @("--url", "http://127.0.0.1:$PORT", "--convs", "$CONVS", "--turns", "8", "--gap-min", "5", "--gap-max", "40", "--sys-tokens", "12000", "--turn-tokens", "1500", "--max-tokens", "1024", "--timeout", "1800", "--out", (Join-Path $soakDir "pass-$pass.json"))
  if ($LOG) {{ $bench += @("--engine-log", $LOG) }}
  if ($KEYFILE) {{ $bench += @("--api-key-file", $KEYFILE) }}
  & $py "tools\\qwen4\\ckpt_reuse_bench.py" @bench
  if ($LASTEXITCODE -ne 0) {{
    Write-Output "soak FAIL: pass $pass ended with request errors (the bench exits 1 on any); its report is above"
    $rcAll = 1
    break
  }}
}}
$long.WaitForExit()
Get-Content (Join-Path $soakDir "long.out") -ErrorAction SilentlyContinue
if ($long.ExitCode -ne 0) {{
  Write-Output "soak FAIL: the long answer did not finish"
  $rcAll = 1
}}
@'
{SOAK_VERDICT_PY}
'@ | Set-Content -Path (Join-Path $soakDir "verdict.py") -Encoding UTF8
& $py (Join-Path $soakDir "verdict.py") $soakDir
if ($LASTEXITCODE -ne 0) {{ $rcAll = 1 }}
@'
{SOAK_LOG_PY}
'@ | Set-Content -Path (Join-Path $soakDir "logscan.py") -Encoding UTF8
if ($LOG -and (Test-Path $LOG)) {{
  & $py (Join-Path $soakDir "logscan.py") $LOG $LOG_OFFSET
  if ($LASTEXITCODE -ne 0) {{ $rcAll = 1 }}
  & $py "tools\\ram_growth.py" judge $LOG --offset $LOG_OFFSET --in-run --label "soak ram-growth"
  if ($LASTEXITCODE -ne 0) {{ $rcAll = 1 }}
}} else {{
  Write-Output "soak NOTE: the config names no log file; the verdict is the bench's and the server's"
}}
curl.exe -fsS -o NUL --max-time 10 "http://127.0.0.1:$PORT/health" 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {{
  Write-Output "soak FAIL: the install's server is not answering after the soak"
  $rcAll = 1
}}
{cleanup}
if ($rcAll -ne 0) {{ exit 1 }}
Write-Output "soak PASS: {a.soak_min} min of agent-style load, every conversation finished, the engine log clean"
exit 0
""")


# ------------------------------------------------------------------------------------------------ the record
def jsonl_path(a) -> Path:
    return Path(a.jsonl) if a.jsonl else ROOT / GATE_JSONL


def record(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def load_rows(path: Path) -> list:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def latest_by_host(rows: list, ref: str | None = None) -> dict:
    """(ref, host) -> the newest recorded row for the table, with the step passes of the same commit's
    earlier runs added in (a host run twice: the last run is the row, but a --only soak run does not
    erase the full run before it, nor a --only update run the --only soak run before it).  Newer runs
    overwrite the steps they re-ran; the merged row is partial only when no non-partial PASS run exists
    and the accumulated steps still do not cover a full gate (_full_step_set) - so a run with --only
    never makes a version release-ready by itself, and several partial passes add up to one."""
    groups = {}
    for r in rows:
        if ref is not None and r.get("ref") != ref:
            continue
        groups.setdefault((r.get("ref"), r.get("host")), []).append(r)
    out = {}
    for key, group in groups.items():
        ordered = sorted(group, key=lambda r: str(r.get("ts", "")))
        steps = {}
        for r in ordered:
            steps.update(r.get("steps") or {})
        merged = dict(ordered[-1])
        merged["steps"] = steps
        if ordered[-1].get("verdict") == "PASS":
            full_pass = any(r.get("verdict") == "PASS" and not r.get("partial") for r in ordered)
            if full_pass and not any(v == "FAIL" for v in steps.values()):
                merged["partial"] = False
            else:
                merged["partial"] = (not _full_step_set(key[1], key[0], ordered).issubset(steps)
                                     or any(v == "FAIL" for v in steps.values()))
        else:
            merged["partial"] = bool(ordered[-1].get("partial"))
        out[key] = merged
    return out


def gate_verdict(verdicts: dict) -> str:
    """PASS when every host is PASS or AWAY and at least one PASSed: a FAIL or a host with no recorded run is a
    FAIL (a reachable host that was not run is a FAIL, not an AWAY), and a release needs basic checks that ran."""
    if not any(v == "PASS" for v in verdicts.values()):
        return "FAIL"
    for host in HOSTS:
        if verdicts.get(host) not in ("PASS", "AWAY"):
            return "FAIL"
    return "PASS"


def table_text(ref: str | None, rows: list) -> str:
    """The recorded table: one block per ref (or the one named), a line per host, and the gate's verdict."""
    latest = latest_by_host(rows, ref)
    refs = sorted({r.get("ref") for r in rows if ref is None or r.get("ref") == ref})
    lines = []
    for r in refs:
        lines.append(f"the release gate: {r}")
        verdicts = {}
        for host in HOSTS:
            row = latest.get((r, host))
            if row is None:
                verdicts[host] = "NOT RUN"
                why = "no gate run recorded - a reachable host that was not run is a FAIL, not an AWAY"
            elif row.get("verdict") == "PASS":
                verdicts[host] = "PASS"
                why = " ".join(k if v != "NOT-RUN" else f"{k}(NOT-RUN)" for k, v in (row.get("steps") or {}).items())
                if row.get("partial"):
                    why += " [partial]"
            elif row.get("verdict") == "AWAY":
                verdicts[host] = "AWAY"
                why = row.get("reason") or "(no reason recorded)"
            else:
                verdicts[host] = "FAIL"
                why = row.get("reason") or " ".join(k for k, v in (row.get("steps") or {}).items() if v == "FAIL")
            lines.append(f"  {host:<9} {verdicts[host]:<7} {why}")
        verdict = gate_verdict(verdicts)
        counts = " ".join(f"{w}: {sum(1 for v in verdicts.values() if v == w)}"
                          for w in ("PASS", "FAIL", "AWAY", "NOT RUN"))
        lines.append(f"  gate: {verdict} ({counts})")
        ready = release_ready_line(r, latest, verdict)
        if ready:
            lines.append(ready)
    if not lines:
        lines.append("no gate runs recorded yet")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ the release
def soak_gaps(ref: str, latest: dict) -> list:
    """The hosts whose PASS row does not carry a passed soak step: an rc's release needs the FULL gate, the soak
    step included (a --no-soak quick re-check, or a run recorded before the soak step existed, leaves a host
    here).  Pure, like the rest of the release section."""
    gaps = []
    for host in HOSTS:
        row = latest.get((ref, host))
        if row is not None and row.get("verdict") == "PASS" \
                and (row.get("steps") or {}).get("soak") != "PASS":
            gaps.append(host)
    return gaps


def ram_gaps(ref: str, latest: dict) -> list:
    """The hosts whose PASS row has no ram-growth verdict (a run from before the step existed: rc2 passed that way,
    then grew all night).  NOT-RUN counts: the platform has no ledger line to judge."""
    return [h for h in HOSTS if (row := latest.get((ref, h))) is not None and row.get("verdict") == "PASS"
            and (row.get("steps") or {}).get("ram-growth") not in ("PASS", "NOT-RUN")]


def release_ready_line(ref: str, latest: dict, verdict: str) -> str:
    """The table's release-ready line for a prerelease ref ("" for anything else): the full gate - the soak step
    included - passed on every host that ran.  The same rule --release enforces."""
    kind = tag_kind(ref)
    if not kind:
        return ""
    if kind == "beta":
        return ("  release-ready: no - a beta is an early test build, not a release candidate; cut an rc from it "
                "and run the full gate on the rc")
    partial = [h for h in HOSTS if (row := latest.get((ref, h))) is not None and row.get("verdict") == "PASS"
               and (row.get("partial") or any(v == "FAIL" for v in (row.get("steps") or {}).values()))]
    if verdict == "PASS" and partial:
        return ("  release-ready: no - partial runs only on: " + ", ".join(partial)
                + " - a run with --only / --skip-steps is partial and never makes a version release-ready by "
                  "itself; the passes of the same commit add up, so run the steps it still lacks")
    gaps, ram = soak_gaps(ref, latest), ram_gaps(ref, latest)
    if verdict == "PASS" and not gaps and ram:
        return "  release-ready: no - the ram-growth step did not run on: " + ", ".join(ram)
    if verdict == "PASS" and not gaps:
        return "  release-ready: yes - the full gate, the soak step included, passed on every host that ran"
    if verdict != "PASS":
        return "  release-ready: no - the gate is not PASS on every host that ran"
    return "  release-ready: no - the soak step did not pass on: " + ", ".join(gaps)


def release_plan(ref: str, latest: dict) -> tuple:
    """(ok, lines): the release commands for the rc - printed ONLY when the rc's FULL gate passed: every host PASS
    or AWAY with its reason, at least one PASS, and the soak step passed on every host that ran (soak_gaps).  A
    beta is refused - it is an early test build, not a release candidate.  Otherwise the refusal says why.  Pure:
    the lines are the commands and the release notes' check line (which hosts the rc passed on)."""
    if tag_kind(ref) == "beta":
        return False, [f"refused: {ref} is a beta - an early test build, not a release candidate.",
                       "The naming rule: early test builds are betas (vX.Y.Z-beta.N, VERSION X.Y.Z-beta.N, gh "
                       "prerelease); an rc (vX.Y.Z-rcN) is only a build we would ship as-is if it passes.  Tag "
                       "this beta's commit vX.Y.Z-rcN (VERSION X.Y.Z-rcN), gh release create --prerelease, and run "
                       "the FULL gate on the rc - the soak step included - on every test host; only after that "
                       "gate passes is the SAME commit tagged vX.Y.Z (VERSION bump commit only) and released."]
    m = RC_TAG.match(ref or "")
    if not m:
        return False, [f"refused: {ref} is not a prerelease tag (vX.Y.Z-beta.N or vX.Y.Z-rcN).",
                       "The first rule: every release - hotfixes included - starts as a PRERELEASE: an early test "
                       "build is a beta (vX.Y.Z-beta.N), a build we would ship as-is if it passes is an rc "
                       "(vX.Y.Z-rcN).  Tag the candidate, gh release create --prerelease, run the gate on it "
                       "(tools/release_gate.py <host> <ref> on every test host); only an rc whose full gate - the "
                       "soak step included - passed is tagged vX.Y.Z (VERSION bump commit only) and released."]
    version = m.group(1)
    bad, away, passed = [], [], []
    for host, info in HOSTS.items():
        row = latest.get((ref, host))
        if row is None:
            bad.append(f"{host}: no gate run recorded - a reachable host that was not run is a FAIL, not an AWAY")
        elif row.get("verdict") == "FAIL":
            bad.append(f"{host}: FAIL ({row.get('reason') or 'the steps failed'})")
        elif row.get("verdict") == "AWAY":
            away.append(f"{info['said']} AWAY ({row.get('reason') or 'no reason recorded'})")
        elif row.get("verdict") == "PASS":
            passed.append(info["note"])
        else:
            bad.append(f"{host}: an unreadable gate row (verdict {row.get('verdict')!r})")
    if bad:
        return False, [f"refused: the rc {ref} has no passing gate table:", *bad,
                       "run the gate on every host (or record an AWAY with its reason: --away), then ask again."]
    partial = [h for h in HOSTS if (row := latest.get((ref, h))) is not None and row.get("verdict") == "PASS"
               and (row.get("partial") or any(v == "FAIL" for v in (row.get("steps") or {}).values()))]
    if partial:
        return False, [f"refused: the rc {ref} has no passing gate table - partial runs only on: "
                        + ", ".join(partial),
                        "a run with --only / --skip-steps is recorded partial and never makes a version "
                        "release-ready by itself; the passes of the same commit add up, so run the steps it "
                        "still lacks (e.g. --only with the missing steps, or a full gate on the hosts)."]
    gaps = soak_gaps(ref, latest)
    if gaps:
        return False, [f"refused: the rc {ref} has no passing gate table - the soak step did not pass on: "
                       + ", ".join(gaps),
                       "an rc's release needs the FULL gate, the soak step included (15-30 min of agent-style "
                       "load; it runs for rc tags by default, and --no-soak skips it on purpose, which makes the "
                       "run release-unready).  Re-run the gate on the hosts it is missing from "
                       "(tools/release_gate.py <host> <ref>), then ask again."]
    ram = ram_gaps(ref, latest)
    if ram:
        return False, [f"refused: the rc {ref} has no passing gate table - the ram-growth step did not run on: "
                       + ", ".join(ram), "Re-run the gate on them (tools/release_gate.py <host> <ref>), then ask again."]
    if not passed:
        return False, [f"refused: no test host ran the rc {ref} - every host is AWAY. A release needs basic "
                       "checks that ran; bring a host back and run the gate on it."]
    check = (f"Checked as prerelease {ref}, a stock install on every test host: {', '.join(passed)} - all PASS."
             if not away else
             f"Checked as prerelease {ref}, a stock install on the test hosts that were available: "
             f"{', '.join(passed)} - all PASS; " + "; ".join(away) + ".")
    verdicts = ", ".join(f"{HOSTS[h]['said']} {latest[(ref, h)].get('verdict', '?')}" for h in HOSTS)
    return True, [f"the rc passed: {ref} ({verdicts})",
                  "the release commands (the rc's commit, a VERSION bump commit only, then the tag and the "
                  "release):",
                  "",
                  f"  git checkout {ref}        # the rc's commit - the code the gate passed",
                  f"  echo {version} > VERSION",
                  f"  git commit -am \"Saguaro {version}\"",
                  f"  git tag v{version}",
                  f"  git push origin v{version}         # (and the branch the rc was cut from)",
                  f"  gh release create v{version} --title \"Saguaro {version}\" --notes-file <the release notes>",
                  "",
                  "the release notes' check line (which hosts the rc passed on):",
                  "",
                  f"  {check}",
                  "",
                  "after the release: update production with the same stock commands (docs/RELEASE-CHECKS.md); "
                  "the rc stays offered to beta-channel installs only."]


# ------------------------------------------------------------------------------------------------ the run
def host_is_here(host: str) -> bool:
    """Whether `host` is this box: its short hostname (socket.gethostname's first dot-part) equals the host's
    tools' name or one of the host table's aliases for it (HOSTS' "aliases" - paul's box is hostname "paulish",
    the tools call it "paul").  The gate on its own host runs its steps locally; ssh'ing to a name the box does
    not resolve would fail (12-22: a gate started ON paulish ssh'd to "paul", worked around by hand with a
    ~/.ssh/config alias).  One source for the here-check, used by ssh_run - and by tools/p3_exit.py, whose runs
    go through the same runner (its ssh defaults to this module's ssh_run)."""
    import socket
    short = socket.gethostname().split(".")[0].lower()
    names = HOSTS.get(host, {}).get("aliases") or (host,)
    return short in {n.lower() for n in names}


def remote_shell(host: str) -> list:
    """The host's shell for a step: `bash -s`, or as the host's run_as user (`sudo -n -u USER -H bash -s`) where the
    installs belong to a service user (Paul's box: llm - as the login user the build's configure is refused).  The
    win host's is PowerShell reading the step from stdin (`-Command -`): the VM's OpenSSH server runs it, and the
    script's `exit N` is the step's verdict."""
    if host == "win":
        return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", "-"]
    user = HOSTS.get(host, {}).get("run_as")
    return ["sudo", "-n", "-u", user, "-H", "bash", "-s"] if user else ["bash", "-s"]


def ssh_run(host: str, script: str) -> tuple:
    """One step over ssh: the script on stdin, the host's shell (remote_shell) - run locally when the step's host
    IS this box (host_is_here: the tools' name or one of its aliases, Paul's "paul" for hostname "paulish").
    The only function that touches ssh.  Returns (exit code, output); ssh's own errors come back as 255."""
    here = host_is_here(host)   # (the gate on its own host: no ssh to itself)
    p = subprocess.run((remote_shell(host) if here else ["ssh", "-o", "ConnectTimeout=10", host, *remote_shell(host)]),
                       input=script, text=True, capture_output=True)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_host(host: str, ref: str, a, path: Path) -> int:
    """The host's run: each step over ssh until one FAILs (its whole output is printed - every FAIL line, not
    just an 8-line tail - and the record's reason is its last line); an unreachable host (ssh's own error, 255)
    is recorded AWAY, not FAIL; a step's own AWAY (its exit 254, the plan's GPU-1 reload that will not stay off)
    is recorded AWAY with the script's reason.  Around Paul's box's model steps the agents are held with
    /tmp/paul.hold on mangonel (the plan: the agents that manage it run there).  After a run that passed, the
    gate's own scratch dirs on the host are removed (scratch_cleanup_script - the plan tools-tmp-cleanup),
    unless --keep-work kept them, the host is unreachable (no ssh to clean it), or a step FAILED - a failed run
    keeps its scratch so the failed step's logs survive for debugging.  Returns the exit code."""
    steps = steps_for(host, ref, a)
    partial = _is_partial_run(a)
    results, failed, tail = {}, None, ""
    away, unreachable = 0, False
    for name, script in steps:
        print(f"--- {name} ({host}: {ref}) ---", flush=True)
        hold = PAUL_HOLD if (host == "paul" and name in MODEL_STEPS) else None
        hold_owned = False
        if hold:
            rc_h, out_h = ssh_run(hold[0], _hold_take_script(hold[1]))
            hold_owned = _hold_owned(rc_h, out_h)
            if not hold_owned and "preexisting" not in (out_h or "").splitlines():
                print(f"NOTE: could not hold the agents ({hold[1]} on {hold[0]}): {out_h.strip()}")
        try:
            rc, out = ssh_run(host, script)
        finally:
            if hold and hold_owned:
                ssh_run(hold[0], f"rm -f {hold[1]}")
        if rc == AWAY_RC:
            why = out.strip().splitlines()[-1] if out.strip() else "the step refused to run here"
            record(path, {"ts": now(), "ref": ref, "host": host, "verdict": "AWAY", "kind": tag_kind(ref),
                          "reason": why, "steps": results, "partial": partial})
            print(f"AWAY {host}: {why}")
            away = 2
            break
        if rc == 255:
            why = out.strip().splitlines()[-1] if out.strip() else "ssh could not reach the host"
            record(path, {"ts": now(), "ref": ref, "host": host, "verdict": "AWAY", "kind": tag_kind(ref),
                          "reason": f"unreachable: {why}", "steps": results, "partial": partial})
            print(f"AWAY {host}: unreachable ({why})")
            away, unreachable = 2, True
            break
        results[name] = "PASS" if rc == 0 else "FAIL"
        if rc != 0:
            failed, tail = name, out
            print(f"FAIL {name} (exit {rc}):")
            # every line of the failed step, not just its tail: the FAIL line (and the reason under it) is
            # what the run is judged on, and an 8-line tail hid it whenever the step logged past it
            print(out.strip())
            break
        # the RAM report is shown on a pass too, and a platform without the ledger line is no PASS
        ram = [ln for ln in out.splitlines() if ln.startswith(("ram-growth", "soak ram-growth"))]
        if ram:
            print("\n".join(ram))
        if name == "ram-growth" and any(ln.startswith("ram-growth NOT-RUN") for ln in ram):
            results[name] = "NOT-RUN"
        print(f"{results[name]} {name}", flush=True)
    # a failed run keeps its logs: the scratch cleanup (the plan tools-tmp-cleanup) is skipped so the failed
    # step's copied logs (scratch/gate-out) survive for debugging; --keep-work and an unreachable host skip it too
    if failed:
        print(f"NOTE: the gate's scratch on {host} is kept: the run FAILED at {failed} - the step's work folder "
              f"and its copied logs are under {a.beta}/var/gate-work and {a.beta}/scratch/gate-out")
    elif not unreachable and not a.keep_work:
        try:
            rc_s, out_s = ssh_run(host, scratch_cleanup_script(host, a.beta))
        except (OSError, subprocess.SubprocessError) as e:
            rc_s, out_s = 1, str(e)
        out_s = (out_s or "").strip()
        if out_s:
            print(out_s)
        if rc_s != 0:
            print(f"NOTE: the gate's scratch dirs on {host} could not be removed (exit {rc_s})")
    if failed:
        lines = tail.strip().splitlines()
        record(path, {"ts": now(), "ref": ref, "host": host, "verdict": "FAIL", "kind": tag_kind(ref),
                      "reason": failed + (f": {lines[-1]}" if lines else ""),
                      "steps": results, "partial": partial})
        return 1
    if away:
        return away
    record(path, {"ts": now(), "ref": ref, "host": host, "verdict": "PASS", "kind": tag_kind(ref),
                  "reason": "", "steps": results, "partial": partial})
    print(f"PASS {host}: the gate's steps all passed")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("host", nargs="?", help="the test host: " + ", ".join(HOSTS))
    ap.add_argument("ref", nargs="?", help="the candidate: an rc tag (vX.Y.Z-rcN), a beta tag (vX.Y.Z-beta.N), "
                                           "a branch or a commit")
    ap.add_argument("--dry-run", action="store_true", help="print the host's step commands, run nothing")
    ap.add_argument("--away", default=None, metavar="REASON",
                    help="record the host AWAY with the reason (unreachable, on hold by its owner, hardware down), "
                         "run nothing")
    ap.add_argument("--table", action="store_true", help="the recorded PASS / FAIL / AWAY table (all refs, or the "
                                                         "ref given)")
    ap.add_argument("--release", default=None, metavar="REF",
                    help="the release commands for the rc REF - refused unless its FULL gate (the soak step "
                         "included) passed on every host; a beta is refused")
    ap.add_argument("--beta", default=BETA_DEFAULT, help=f"the beta install on the host (default {BETA_DEFAULT}; "
                                                         "never the production install)")
    ap.add_argument("--gguf", default=None, help="(ignored since 1.3.3: the steps run the install's own config)")
    ap.add_argument("--exe", default=None, help="the engine binary (served_smoke / saves_check's --exe; their "
                                                "default when not given)")
    ap.add_argument("--port", type=int, default=8091, help="the gate's own port for the smoke and saves servers "
                                                            "(never production's)")
    ap.add_argument("--gpu", default="0", help="the card(s) the checks run on (as the tools take them)")
    ap.add_argument("--cuda-arch", default="86", help="the win host's --cuda-arch: the architectures the VM's engine "
                                                      "build names (the tester's RTX 3070's, 86, by default - the "
                                                      "VM has no card, so the build's arch is named, not read)")
    ap.add_argument("--mtp", default="3", help="drafting: 3 (the model file's MTP block) or an MTP GGUF's path; "
                                                 "'none' skips the drafting item")
    ap.add_argument("--split-gpus", type=int, default=0, help="N: the layers split over the first N --gpu cards")
    ap.add_argument("--engine-args", default="", help="more engine args for the smoke / saves servers")
    ap.add_argument("--ctx", type=int, default=16384, help="the checks' context")
    ap.add_argument("--config", default=None, help="the beta install's run config (default: its most recently "
                                                   "used saguaro-*.json)")
    ap.add_argument("--load", action="store_true", help="the short load run, for the engines that changed "
                                                        "(tools/parity_load.py)")
    ap.add_argument("--steady-s", type=int, default=120, help="--load's steady window (seconds)")
    ap.add_argument("--soak", action="store_true",
                    help="run the soak step even for a non-rc ref (it runs for rc tags by default; --no-soak "
                         "skips it)")
    ap.add_argument("--no-soak", action="store_true",
                    help="skip the soak step (a beta's run, or an rc's quick re-check: the run is then "
                         "release-unready - --release requires the soak step's PASS in every host's row)")
    ap.add_argument("--only", default=None, metavar="A,B",
                    help="run only these steps (comma list, checked against the host's steps, gate order kept; "
                         "naming soak or load brings that step in even for a non-rc ref; the run is recorded "
                         "partial and never makes a version release-ready by itself - passes of the same commit "
                         "from several runs add up)")
    ap.add_argument("--skip-steps", default=None, metavar="A,B",
                    help="skip these steps (comma list, checked against the host's steps); the run is recorded "
                         "partial")
    ap.add_argument("--soak-min", type=int, default=SOAK_MIN_DEFAULT,
                    help=f"the soak's minutes ({SOAK_MIN_LOW}-{SOAK_MIN_HIGH}, default {SOAK_MIN_DEFAULT})")
    ap.add_argument("--saves-items", default="disk", help="the restart-saves step's items (saves_check.py)")
    ap.add_argument("--long-tokens", type=int, default=6000,
                    help="the long-answer step's token budget (the plan: ~6000 - an answer that decodes past the "
                         "serve watchdog's 60 s wherever the engine answers slowly)")
    ap.add_argument("--longctx-tokens", type=int, default=200000,
                    help="the long-ctx step's grown conversation (the plan gate-longctx: 200K tokens; the host's "
                         "configured context clamps it when it is smaller)")
    ap.add_argument("--longctx-timeout", type=int, default=3600,
                    help="the long-ctx step's one-request timeout (seconds: a 200K prompt's prefill is minutes "
                         "on the slow hosts, and the pair runs two >=128K conversations at once)")
    ap.add_argument("--ram-answers", type=int, default=ram_growth.ANSWERS_DEFAULT, metavar="N",
                    help="the ram-growth step's short answers (default %(default)s; at least "
                         f"{ram_growth.MIN_LINES})")
    ap.add_argument("--start-timeout", type=int, default=600, help="the monitor step's wait for the install's "
                                                                     "server to come up (seconds)")
    ap.add_argument("--metrics-url", default=None, metavar="URL",
                    help="the production server's /metrics URL for the in-flight wait (plan gate-inflight-check; "
                         "default: mangonel " + MANGONEL_METRICS + " via llama-swap, mortar " + MORTAR_METRICS +
                         ", Paul's box his server's own port read from the production config)")
    ap.add_argument("--key-file", default=None, metavar="F",
                    help="a file holding the production server's API key (the gate's key handling for the "
                          "in-flight wait's /metrics reads: sent as x-api-key, never printed, never written to "
                          "the host; --dry-run prints it masked)")
    ap.add_argument("--out", default=None, metavar="DIR",
                    help="the gate's own out dir on the host (default <beta>/scratch/gate-out): the step "
                          "tools copy their logs there and remove their temp work dirs - the session saves "
                          "with them - on exit, on SIGINT/SIGTERM and on an exception "
                          "(PLAN-gate-tool-fixes-1311 item 1)")
    ap.add_argument("--keep-work", action="store_true",
                    help="keep the gate's own scratch dirs on the host (var/gate-work/, scratch/gate-out/, "
                         "scratch/gate-soak/) and the steps' work folders after the run, for debugging "
                         "(default: removed after the run - the plan tools-tmp-cleanup)")
    ap.add_argument("--skip-old-compiler", action="store_true",
                    help="leave the old-compiler pre-check out (the local docker build of the tree with "
                          "Ubuntu 22.04's GCC 11 / CUDA 12.0 / sm_61): shown as SKIPPED, never a PASS; the "
                          "check also skips itself when docker's data folder has under 20 GB free")
    ap.add_argument("--jsonl", default=None, help=f"the gate's record (default {GATE_JSONL})")
    a = ap.parse_args(argv)

    if a.soak and a.no_soak:
        ap.error("--soak and --no-soak contradict")
    if not SOAK_MIN_LOW <= a.soak_min <= SOAK_MIN_HIGH:
        ap.error(f"--soak-min must be {SOAK_MIN_LOW}-{SOAK_MIN_HIGH} (got {a.soak_min})")

    if a.ram_answers < ram_growth.MIN_LINES:
        ap.error(f"--ram-answers must be at least {ram_growth.MIN_LINES} (got {a.ram_answers})")

    if a.release:
        if a.host or a.table:
            ap.error("--release takes only the ref")
        ok, lines = release_plan(a.release, latest_by_host(load_rows(jsonl_path(a)), a.release))
        print("\n".join(lines))
        return 0 if ok else 2
    if a.table:
        if a.host and a.ref:
            ap.error("--table takes only a ref")
        print(table_text(a.ref or a.host, load_rows(jsonl_path(a))))
        return 0
    if not a.host or not a.ref:
        ap.error("give <host> <ref> (or --table [ref] / --release <ref>)")
    if a.host not in HOSTS:
        print(f"unknown host {a.host!r}: the gate's hosts are " + ", ".join(HOSTS))
        return 2
    beta = a.beta.rstrip("/") or "/"
    if beta == PRODUCTION or Path(beta).name == "saguaro":
        print(f"refused: {a.beta} is the production install - the gate only ever touches the beta install "
              f"({BETA_DEFAULT}) and its own ports")
        return 2
    a.beta = beta
    a.prod_key = ""
    if a.key_file:
        try:
            a.prod_key = Path(a.key_file).read_text(encoding="utf-8-sig").strip()
        except OSError as e:
            print(f"cannot read the key file {a.key_file}: {e.strerror or e}")
            return 2
    path = jsonl_path(a)
    if a.away is not None:
        record(path, {"ts": now(), "ref": a.ref, "host": a.host, "verdict": "AWAY", "kind": tag_kind(a.ref),
                      "reason": a.away, "steps": {}})
        print(f"AWAY {a.host}: {a.away} (recorded)")
        return 0
    try:
        steps = steps_for(a.host, a.ref, a)
    except ValueError as e:
        ap.error(str(e))
    if a.dry_run:
        print(f"the gate on {a.host} ({HOSTS[a.host]['desc']}): {a.ref}")
        if _is_partial_run(a):
            print("partial run (--only / --skip-steps): recorded partial, never release-ready by itself")
        print(f"beta install: {a.beta} - the gate never writes into the production install, nor uses its ports")
        if a.host != "mac":
            print("around the model steps (served-smoke, monitor, page, restart-saves, long-answer, long-ctx, "
                  "ram-growth, load, soak): the cards "
                  "are claimed "
                  f"(a CLAIM line in the host's {STATUS_FILE}, removed after), production is stopped once its own "
                  "/metrics says nothing is in flight (live.active / live.queued at 0 / 0 - up to "
                  f"{INFLIGHT_MIN} min after the hold, then AWAY, never a stop that cuts an answer; the log quiet "
                  "check is the fallback when /metrics does not answer - plan gate-inflight-check): "
                  "mangonel: llama-swap, read through its /upstream/<model id>/metrics; mortar: the saguaro "
                  "service, only if it was active; Paul's box: ONLY its production Qwen4 server process, read "
                  "through its server's own port) and ALWAYS restored; the host's agents are stopped after the "
                  "hold and waited for before the unload (plan gate-tool-fixes item 2); a card whose VRAM "
                  "another process holds mostly is a FAIL naming it - who loaded them, user and command line "
                  "included");
            print("the step temp dirs do not survive the gate (plan gate-tool-fixes item 1): before the first "
                  "model step any leftover /tmp/qwen4-*/ or /tmp/longctx-*/ of a previous gate that no process "
                  "holds open is listed and their sessions/ removed (logs kept); the step tools copy their logs "
                  "to the gate's out dir and remove their temp work dirs on exit / SIGINT / SIGTERM / exception; "
                  "and a saving model step first checks the session folder's filesystem holds its largest save "
                  "plus the engine's keep-free reserve - FAIL with the numbers if not")
        if a.host == "paul":
            print("Paul's box's agents are held for its model steps: /tmp/paul.hold on mangonel, "
                  "touched and removed around each of them")
        print("after the run: the gate's own scratch dirs on the host (var/gate-work/, scratch/gate-out/, "
              "scratch/gate-soak/) are removed (--keep-work keeps them)")
        for name, script in steps:
            print(f"\n--- {name} ---   (ssh {a.host} {' '.join(remote_shell(a.host))})")
            print(_mask_key(script, a).rstrip("\n"))
        return 0
    # the non-Linux stubs pre-check (the module docstring): on this checkout, before any host is touched - a
    # tree whose non-Linux stubs drifted from its Linux definitions cannot build on the Mac, and the gate does
    # not deploy it to find that out there.  (The compile phases SKIP on a box with no C++ compiler; the
    #  textual backend-definitions phase still runs and can refuse the checkout - int-1312a N4.)
    print("--- stubs (local: tools/check_non_linux.py on this checkout) ---", flush=True)
    check = subprocess.run([sys.executable, str(ROOT / "tools" / "check_non_linux.py")],
                           capture_output=True, text=True)
    print((check.stdout or "") + (check.stderr or ""), end="")
    if check.returncode != 0:
        print(f"refused: the non-Linux stubs check failed on this checkout - the Mac build breaks where its "
              f"non-Linux stubs drifted from the Linux definitions (12-05, numa_bind); fix it before the gate "
              f"deploys {a.ref}")
        return 2
    # the old-compiler pre-check (PLAN-old-compiler-gate item 2, the module docstring): the same box, before any
    # host - and so before any card step - is touched.  (NOT-RUN / SKIPPED, exit 0 - where docker does not
    # exist or the data folder is short of 20 GB; --skip-old-compiler leaves it out the same way.)
    if old_compiler_precheck(skip=getattr(a, "skip_old_compiler", False)) != 0:
        return 2
    return run_host(a.host, a.ref, a, path)


def old_compiler_precheck(run=None, skip=False) -> int:
    """The old-compiler step (PLAN-old-compiler-gate item 2): tools/old_compiler_check.py on this checkout,
    before any host - and so before any card step - is touched.  A tree that does not build on an old PC's own
    toolchain (Ubuntu 22.04's GCC 11, CUDA 12.0, sm_61 - the box 1.4.0-rc1's install broke on, with nothing
    noticing before the install) is not deployed to find that out on the host.  The check's own verdict is the
    step's: 0 pass, 1 a target failed (the gate refuses - 2), 3 no docker (NOT-RUN: a plain line, the gate
    proceeds - the check needs a box with docker), 4 SKIPPED (a disk the step needs - docker's data folder
    for its ~11.4 GB image, the checkout's filesystem for its build folders - is short of its room, or
    --skip-old-compiler: shown as SKIPPED, never a PASS, the gate proceeds),
    5 disk full (the check ran out of disk space - the image build failed with no space left, or the
    container's own compile did: named as "disk full at <path>", not as a build failure on an old PC).
    `run` is the command runner (tools/test_release_gate.py fakes it); the check's own output
    streams to the gate's."""
    if skip:
        print("SKIPPED: --skip-old-compiler - the old-compiler check was left out of this run; nothing was "
              "built (not a PASS)")
        return 0
    run = run or subprocess.run
    print("--- old compiler (local: tools/old_compiler_check.py on this checkout) ---", flush=True)
    rc = run([sys.executable, str(ROOT / "tools" / "old_compiler_check.py")]).returncode
    if rc == 3:
        print("NOT-RUN: no docker on this box - the old-compiler check could not run; the gate proceeds")
        return 0
    if rc == 4:
        print("SKIPPED: the old-compiler check was skipped (see above: a disk the step needs - docker's data "
              "folder for its image, the checkout's filesystem for its build folders - is short of its room, "
              "or the check was left out); the gate proceeds - not a PASS")
        return 0
    if rc == 5:
        print("disk full: the old-compiler check ran out of disk space (see above: no space left on "
              "docker's data folder or on the checkout's filesystem for its build folders) - free space "
              "and re-run; this is not a build failure on an old PC")
        return 2
    if rc != 0:
        print(f"refused: the old-compiler check failed on this checkout - the tree does not build on an old "
              f"PC's toolchain (Ubuntu 22.04's GCC 11 / CUDA 12.0 / sm_61; 1.4.0-rc1 did not compile there and "
              f"nothing noticed before the install on a PC with GCC 13); fix it before the gate deploys")
        return 2
    return 0


def _mask_key(script: str, a) -> str:
    """--dry-run's printout with the production key masked: the key file's content is read here and embedded
    in the step's script (it travels over ssh's stdin, never printed, never written to the host) - --dry-run
    must not be the one place it leaks."""
    key = getattr(a, "prod_key", "")
    if key:
        script = script.replace(f"GATE_KEY={shlex.quote(key)}", "GATE_KEY='***'")
    return script


if __name__ == "__main__":
    sys.exit(main())