#!/usr/bin/env python3
"""bench/card-1310/run_batch.py - the 1.3.10 card batch: ONE engine build of the beta install, every port's
switch A/B'd across the loads that table, the plan's arms in each, one results table per host and a keep/drop
line per port out.

    ./bench/card-1310/run_batch.py --host mangonel --config CFG.json --dry-run   # the plan, nothing run
    ./bench/card-1310/run_batch.py --host mangonel --config CFG.json             # the batch (the manager's box)

WHAT IT IS.  The plan (PLAN-card-prep-1310.md) is one engine build of the beta install with each 1.3.10 port's
env switch A/B'd on it: the ports come from bench/card-1310/ports.py (the table; int-138c appends rows there),
the arms from bench/card-1310/arms.py (the plan's list: the 8K and 32K reads, the solo 512-token decode, two
chats at once, a resumed turn's TTFT, and the exactness gate - a byte-equal compare for a port that claims
exact, a KL/agreement gate for one that does not), and the output from bench/card-1310/table.py.

A LOAD is one server start = one engine load, and ONE LOAD CARRIES ONE ENVIRONMENT: no env switch in this
tree can be changed inside a running server or engine process (serve/server.py:11069 apply_server_env writes
os.environ once, before the start; the engine reads its switches at start or at first dispatch).  So the
batch's unit of work is the load, and "several toggles per load" is --pack: with pack N the ports the table
marks independent are switched together in one load (fewer loads, each port's on-arm confounded with its
chunk-mates, which the row says); pack 1 (the default) keeps every A/B clean.  Separate loads are only owed
where it must be: a run-config-key port (a config is read at start) and a port whose companion env must
stand on both arms - and that companion goes into every load of the host instead, so it costs no load.

The schedule, for the ports in scope on the host:

    baseline     every switch at its OFF value (written explicitly - the setup writes SAGUARO_DENSE_F32 on,
                 so an explicit off arm is owed) + the host's companions.  Carries every switch port's off
                 arm and the single measurement of every no-switch port.
    on/<port>    the baseline plus that port's switch on.
    config/<p>   the baseline with the port's run-config keys / engine flags.

RUNNING IT.  The manager's card box, inside the box's own card protocol, which this script prints step by
step with --dry-run AND RUNS in a real run (the 12-13 runs found it PRINTED the protocol and never ran it -
on mangonel production stayed loaded and the test load failed for room): the CLAIM line in the host's
/tmp/gpu-status; production off the cards - mangonel: POST /api/models/unload/<model> through llama-swap with
the key from --api-key-file (read into a variable, never printed), /tmp/mangonel.hold touched, then a wait
until no saguaro-qfn compute app is on any card (nvidia-smi), re-checked before EVERY load and restored
(rm hold + one keyed request) at the end and on any failure; mortar: only if :8080 has a model loaded, POST
/models/unload with its key; Paul's P40: SIGTERM only the llm-owned serve/server.py once its log shows no
request for 5 min - never llama-swap's unload API, GPU 0 never touched; the clock lock on mangonel
(llm-gpu-clocks lock, the plan's clause), and the batch's own port - never production's, and on mortar 8091
and up as the plan says.  The engine is the beta install's (SAGUARO_TEST_EXE or --exe, the way every other
card tool takes it: a full path or a build folder; both default to nothing and --exe then defaults to the
config's own exe - the plan); --python defaults to the install's .venv/bin/python (the system python lacks
jinja2); the run config is only ever READ - the test copy's log, session folder and learned-state files all
move under --out (tools/card_tests/cardrun.py), and a copy that would still write into the install is
refused before it starts.

GUARDS, all of them before a card is touched: the config must exist; the port must be free and must not be
production's or the config's own; --out must not be inside an install (the 12-02 sweep filled one with 189 GB
of session folders); on Paul's box the config's gpu must name exactly the one card and it must be a P40
(tools/card_tests/p40_repeatability.py's guard, GPU 1 only - issues #14 and #15 are that box's two ports);
and a prompt that does not fit the config's context is refused before it is sent (cardrun.context_guard:
raise the context, never shrink it - a truncated prompt answers about something else).

EVERY RUN IS CHECKED AGAINST THE PLAN'S FIVE MINUTES: a load or an arm that goes past --max-min is marked
OVER BUDGET in its row rather than hidden - an over-budget figure is still a figure, but the manager must
know the clocks or the box's load moved.

THE 12-14/15 RUNS' THREE BUGS (PLAN-card-runner-fixes2.md), fixed:
  1. reads: with --reps > 1 a read arm's rep 2+ used to re-send rep 1's saved conversation and measure
     the cache at 20-40K tok/s 'reads'.  Every rep now sends a FRESH prompt - a unique nonce at the very
     start (arms.rep_prompts, a function of the rep alone so the exactness compare across loads stays
     valid) - and each rep's slice of the engine log is asserted '0 reused' (arms.reused_check; the
     resumed arm's turn 2, the request that MEASURES the reuse, is the one allowed nonzero).
  2. --only/--except: out-of-scope switches stay UNSET in every load (ports.loads writes the in-scope
     rows' own switches and no row's off value outside the selection - the mortar run's GFX12_DEFAULTS=0
     in every load; a cross partner that is no row's switch keeps its off pin, the cross's (0,x) arm).
  3. decode: one 512-token answer is +-47 % on an unlocked card (the P40's two clock states), so
     --decode-reps N (default 3) answers the decode arm N times per run - the row grades the MEDIAN and
     the record and the table carry the spread - and --interleave alternates the baseline and the on-loads
     A B A B, each on-load bracketed by its own baseline instance (ports._interleaved; the figures pair
     each on-load with the baseline beside it, run_batch.baseline_for).

A LOAD THAT FAILS IS A FAIL-LOAD, NOT A DEAD BATCH (the plan's gap 2): the load's record.json says so (the
failure's words, the two logs' paths), the ports it carried are graded FAIL-LOAD in the table and the
keep/drop lines, and the next load runs.  (The review's INFO-2 - a mid-batch failure used to cost the
remaining loads - is what this fixes.)

THE GRADE READS ALL FOUR FIGURES (the plan's gap 3): decode AND the 8K/32K reads AND the resumed TTFT -
a port that wins reads by >= 3 % beyond the noise band with decode flat is KEEP-WIN (Dense F32 on the P40,
+7 % reads and decode flat, read neutral under the decode-only rule), and one that loses ANY of them beyond
the band is the DROP candidate.  The rule itself is bench/card-1310/table.py's, and its unit tests are in
bench/card-1310/test_card1310.py.

--dry-run runs nothing: no card, no server, no engine, no /tmp, no clock command.  It prints the protocol
STEP BY STEP (the plan: --dry-run shows each protocol step - claim, the host's production-off steps, the
re-check before every load, the clock lock, the loads, the restore, the unclaim), the schedule, the
estimate, the planned table and the KL commands.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools" / "card_tests"))
sys.path.insert(0, str(ROOT / "tools"))

import arms            # noqa: E402
import ports           # noqa: E402
import table           # noqa: E402
import cardrun         # noqa: E402
import build_stamp     # noqa: E402  the engine build stamp guard (PLAN-build-stamp-1310 item 5)

# the plan's five minutes, and what a load is expected to cost before it runs (the dry run's estimate).
# The arm figures come from docs/BENCHMARKS.md's own rows for these cards - the 4x Tesla T4 row reads 8K at
# 953 tok/s and decodes at 45.4 tok/s, the single Tesla P40 row reads 8K at 990 tok/s - with slack for the
# answer and the queueing.  EST_LOAD_S is an ASSUMPTION (the model load: minutes, and it is the dominant term);
# the dry run says so, and a real run replaces it with the measured load_s of the load before it.
MAX_MIN_DEFAULT = 5.0
EST_LOAD_S = 180.0
EST_ARM_S = {"read8k": 15.0, "read32k": 45.0, "decode512": 20.0, "chats2": 25.0, "resumed": 15.0}
PROD_PORTS = (8080,)                      # the production install's port on every box (mortar's :8080 is named)

# The card protocol's own facts - the hosts' facts, the ones tools/release_gate.py carries for the same boxes.
# The plan's gap 1: the batch PRINTED the protocol and never ran it (on mangonel production stayed loaded and
# the test load failed for room), so these steps are RUN by a real run, step by step, and printed by --dry-run.
MANGONEL_SWAP = "http://127.0.0.1:8080"                        # llama-swap's port (the host's fact)
MANGONEL_UNLOAD = MANGONEL_SWAP + "/api/models/unload/Qwen4-35B-A3B-UD-Q4_K_XL"
MANGONEL_RELOAD = MANGONEL_SWAP + "/v1/models"                 # the restore's one keyed request
MANGONEL_HOLD = "/tmp/mangonel.hold"                           # the agents' hold (docs/RELEASE-CHECKS.md)
MORTAR_PORT = 8080                                             # the saguaro service's port (the setup's default)
MORTAR_LIST = f"http://127.0.0.1:{MORTAR_PORT}/v1/models"
MORTAR_UNLOAD = f"http://127.0.0.1:{MORTAR_PORT}/models/unload"
ENGINE_NEEDLE = "saguaro-qfn"            # the plan's wait: production's saguaro-qfn off every card
PROD_OFF_WAIT_S = 120.0                  # the wait's ceiling (the engine's release takes seconds; the gate sleeps 5)
PROD_OFF_EVERY_S = 2.0
P40_LOG = "/opt/llm/saguaro/saguaro-qwen4-35b-a3b-ud-q4_k_xl.log"   # the production server's own log (read-only)
P40_CFG = "saguaro-qwen4-35b-a3b-ud-q4_k_xl.json"
P40_USER = "llm"                         # the plan: the llm-owned serve/server.py, never anything else's
P40_QUIET_S = 300.0                      # the plan's 5 min without a request before the SIGTERM
P40_QUIET_CAP_S = 600.0                  # then the batch stops - an answer is never cut (the gate's INFLIGHT_MIN)
P40_TERM_S = 90.0                        # SIGTERM's wait, then SIGKILL (the gate's p40_stop's shape)
# a production log's REQUEST lines (release_gate's Paul fallback's own pattern: the housekeeping lines - RAM
# pressure etc. - are not use)
REQUEST_LINE = re.compile(r"^(\d{4}-\d{2}-\d{2} [\d:.]+) (?:\[saguaro\] done:|saguaro serve: prompt )", re.M)


# ------------------------------------------------------------------------------------------------ guards
def owed(args) -> list:
    """What a real run is owed before it can measure (the dry run prints them; a real run stops on them).
    --exe is NOT owed any more (the plan): it defaults to the config's own exe - SAGUARO_TEST_EXE still names
    a candidate build when one is wanted."""
    owed = []
    if not args.config:
        owed.append("--config CFG.json (the beta install's run config; it is only read)")
    elif not Path(args.config).is_file():
        owed.append(f"--config {args.config} is not a file")
    return owed


def pick_python(root, given=None):
    """(the python that runs serve.server, a NOTE when it is not the install's).  The plan: --python defaults
    to <install>/.venv/bin/python - the system python lacks jinja2 and the server dies at start.  A tree
    without the venv falls back to the running interpreter, and says so."""
    if given:
        return given, ""
    v = Path(root) / ".venv" / "bin" / "python"
    if v.is_file():
        return str(v), ""
    return sys.executable, (f"NOTE: {v} is not there: the server runs on {sys.executable} - the system python "
                            f"lacks jinja2 and may die at start (--python names one)")


def port_guard(args, cfg):
    """The production-port refusal and the config's own port (the card tools' rule, and the plan's mortar
    clause: 8091 and up)."""
    if args.port in PROD_PORTS:
        raise SystemExit(f"port {args.port} is production's port - the batch runs its own (mortar: 8091 and up)")
    cfg_port = int(cfg.get("port") or 0)
    if cfg_port and args.port == cfg_port:
        raise SystemExit(f"port {args.port} is the config's own port - pick another (--port)")
    if args.host == "mortar" and args.port < 8091:
        raise SystemExit(f"mortar's protocol is port 8091 and up (the plan's clause); --port {args.port} is not")


def gpu_guard(cfg, host, want):
    """Paul's box: the config's gpu must name exactly one card and it must be the one --gpu says (GPU 1 only,
    never GPU 0 - the plan's clause and p40_repeatability's)."""
    if host != "p40":
        return
    g = cfg.get("gpu")
    idx = [int(str(x).strip()) for x in (g if isinstance(g, (list, tuple)) else str(g or "").split(","))
           if str(x).strip() != ""]
    if idx != [want]:
        raise SystemExit(f"the P40 batch measures GPU {want} only (never GPU 0): the config's gpu is {g!r}")


def out_not_in_install(out):
    """--out must not be inside an install (the 12-02 sweep filled one with 189 GB of session folders)."""
    for d in [Path(out).resolve(), *Path(out).resolve().parents]:
        if (d / "saguaro.py").is_file() and list(d.glob("saguaro-*.json")):
            raise SystemExit(f"--out {out} is inside an install ({d}): the batch's session folders do not go "
                             f"into one (the 12-02 lesson)")


def stamp_guard(cfg):
    """PLAN-build-stamp-1310 item 5: refuse to run the arms on an engine whose build stamp is not the tree's.
    A measurement on a stale engine - the bug class 7aeacdff52 fixed narrowly for the *_qwen4.cu copies, where an
    update linked an object a missed dependency left stale - measures a build nobody can reproduce, so the batch
    stops before a card is touched.  The engine is the install's (SAGUARO_TEST_EXE / --exe, else the config's own);
    its stamp (build/<target>.stamp, written by saguaro.py's build) is compared against the stamp the install's
    tree compiles now (tools/build_stamp.py - the one hash --update and the server's /health read).  An engine this
    version does not stamp is left alone (nothing to compare); a missing or differing stamp refuses the batch."""
    exe = cardrun.test_exe(cfg) or cfg.get("exe")
    if not exe:
        return                                     # (no engine named anywhere: nothing to check here)
    target = build_stamp.target_for_program(Path(str(exe)).name)
    if target is None or target not in build_stamp.ENGINE_STAMP_INPUTS:
        return                                     # (not an engine this version stamps: the guard does not apply)
    root = Path(cardrun.ROOT)
    rec = build_stamp.stamp_record_for(Path(str(exe)),
                                       search_dirs=[root / "build", root / "build-hip",
                                                    root / "build-metal", root / "build-sycl"])
    state, expected = build_stamp.verdict(root, target, rec)
    if state == "current":
        print(f"engine stamp OK: {target} {expected} - the install's tree compiles this engine")
        return
    built = (rec or {}).get("stamp") or "missing"
    raise SystemExit(
        f"the engine's build stamp is not the tree's ({target}: built {built}, the tree compiles "
        f"{expected or 'nothing comparable'}) - the batch would measure a build nobody can reproduce (the "
        f"stale-object class 7aeacdff52 fixed).  Rebuild it - {root / 'saguaro.py'} --update, or --setup --rebuild "
        f"- then run the batch again.")


# ------------------------------------------------------------------------------------------------ the card protocol
def protocol_lines(host):
    """The box's protocol, in order, as the manager runs it (docs/RELEASE-CHECKS.md's host table, the plan's
    mortar clause, tools/card_tests/p40_repeatability.py's P40 steps)."""
    h = ports.HOSTS[host]
    lines = [f"card protocol for {host} ({h['cards']}):",
             f"  1. claim:  {h['claim']}",
             f"  2. production off the cards: {h['prod']}"]
    if h.get("issues"):
        lines.append(f"     the ports this box grades: {h['issues']}")
    if h["clocks"]:
        lines.append(f"  3. clock lock: {h['clock_cmd']} lock   (the plan's clause: clock-locked; unlocked at "
                     f"the end)")
    else:
        lines.append("  3. no clock lock on this box - the figures carry the clock caveat (two clock states on "
                     "one card moved an unchanged binary's decode +-47% on paul's night-1 sweep)")
    lines.append(f"  4. the batch on its own port: {h['ports']}")
    lines.append("  5. production back, then the CLAIM line removed")
    return lines


def claim(host, what, status_path="/tmp/gpu-status"):
    """The box's claim (bench/hy4/run.py's shape: wait for the others' lines, append ours, remove it after).
    Only ever called by a real run - --dry-run never touches /tmp."""
    me = f"CLAIM card-1310: {host} {what}"
    import fcntl
    lock = open("/tmp/card-1310.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    p = Path(status_path)
    while True:
        lines = p.read_text().splitlines() if p.exists() else []
        other = [ln for ln in lines if ln.startswith(("CLAIM", "BUSY")) and not ln.startswith("CLAIM card-1310:")]
        if not other:
            break
        print("waiting for:", other[0], flush=True)
        time.sleep(4)
    with p.open("a") as f:
        f.write(f"{me} {time.strftime('%Y-%m-%d %H:%M %Z')}\n")
    return lock, str(p)


def unclaim(status_path):
    p = Path(status_path)
    if p.exists():
        keep = [ln for ln in p.read_text().splitlines() if not ln.startswith("CLAIM card-1310:")]
        p.write_text("\n".join(keep) + ("\n" if keep else ""))


def clocks(cmd, what):
    """llm-gpu-clocks lock / unlock (the plan's clause, mangonel).  A real-run step only."""
    if not cmd:
        return
    r = subprocess.run(cmd.split() + [what], capture_output=True, text=True)
    print(f"clocks {what}: rc {r.returncode} {r.stdout.strip()[:120]}{r.stderr.strip()[:120]}", flush=True)


# ------------------------------------------------- production off the cards, RUN (the plan's gap 1)
# The protocol the 12-13 runs found missing: the batch printed these steps and never ran them.  Every step
# below is a thin I/O wrapper over a pure decision (the parsers, the filters, the waits' conditions), and the
# unit tests (bench/card-1310/test_card1310.py) pin the decisions; --dry-run prints the same steps (protocol_steps).

def read_key(path):
    """The production key, read into a variable and NEVER printed (the plan: --api-key-file, read into a
    variable, never printed - it goes out as a header, into no URL, into no exception's words).  '' when no
    file is named: the requests then go unkeyed, and a 401/403 says so."""
    if not path:
        return ""
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"--api-key-file {path} is not a file")
    return p.read_text(encoding="utf-8").strip()


def http_request(method, url, key="", timeout=30, body=None):
    """One HTTP call to a production endpoint, the key as 'Authorization: Bearer' when there is one (the
    server's own reading: serve/server.py accepts Bearer or x-api-key).  Returns (status, body text); a
    connection that fails is status 0 with the reason.  The key is a header only - never in the URL, never
    in what comes back."""
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        try:
            text = e.read().decode("utf-8", "replace")
        except Exception:                                    # noqa: BLE001 - the body is a bonus, not the verdict
            text = ""
        return e.code, text
    except (urllib.error.URLError, OSError, ValueError) as e:
        return 0, str(e)


def compute_apps_rows(text):
    """nvidia-smi's --query-compute-apps answer as [(pid, name, used)] rows; a row that does not parse is
    skipped (the plan's wait reads this, so a malformed row never reads as 'clear')."""
    rows = []
    for ln in (text or "").splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        rows.append((int(parts[0]), parts[1], parts[2] if len(parts) > 2 else ""))
    return rows


def compute_apps():
    """The box's compute apps now.  A box whose nvidia-smi does not answer FAILS CLOSED: the plan's wait
    condition cannot be verified, and running beside production is the 12-13 failure this protocol exists to
    prevent."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=25)
    except (OSError, subprocess.SubprocessError) as e:
        raise SystemExit(f"nvidia-smi does not run here ({e}): the protocol's 'production off the cards' wait "
                         f"cannot be verified - the batch stops")
    if r.returncode != 0:
        raise SystemExit(f"nvidia-smi refused the compute-apps query (rc {r.returncode}): {r.stderr.strip()[:200]}")
    return compute_apps_rows(r.stdout)


def prod_engine_rows(rows):
    """The compute-app rows that are a production engine (the plan's wait: no saguaro-qfn on any card).  At
    the wait and at the re-checks the batch's own engine is not on the cards (the previous load's server is
    stopped before its load is done), so a saguaro-qfn row IS production's."""
    return [row for row in rows if ENGINE_NEEDLE in row[1]]


def wait_cards_clear(say, timeout_s=PROD_OFF_WAIT_S, every_s=PROD_OFF_EVERY_S):
    """The plan's wait: until no saguaro-qfn compute app is on any card.  The ceiling passes with production
    still on: the batch stops (the caller's finally restores)."""
    t0 = time.time()
    while True:
        hit = prod_engine_rows(compute_apps())
        if not hit:
            say(f"production off: no {ENGINE_NEEDLE} on any card - the cards are clear")
            return
        if time.time() - t0 > timeout_s:
            raise SystemExit(f"production's engine is still on the cards after {timeout_s:.0f} s: {hit} - the "
                             f"batch stops (restore runs; production is back on the cards either way)")
        say(f"waiting for production's engine to leave the cards: {hit}")
        time.sleep(every_s)


def user_uid(name):
    """The uid of a user name, None when the box has no such user (the P40 protocol's owner check fails
    closed without it)."""
    import pwd
    try:
        return pwd.getpwnam(name).pw_uid
    except KeyError:
        return None


def scan_procs():
    """[(pid, cmdline, uid)] for every process this run can read (/proc; one that vanished mid-scan is
    skipped).  The uid is the /proc entry's owner - the process's own user."""
    out = []
    try:
        names = [n for n in os.listdir("/proc") if n.isdigit()]
    except OSError:
        return out
    for n in names:
        try:
            cmd = (Path("/proc") / n / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip()
            uid = (Path("/proc") / n).stat().st_uid
        except OSError:
            continue
        if cmd:
            out.append((int(n), cmd, uid))
    return out


def prod_server_pids(entries, cfg_stem, uid, exclude=()):
    """The production Qwen4 server's pids (the plan: SIGTERM ONLY the llm-owned serve/server.py): the cmdline
    names serve/server.py AND the production config, the process is owned by `uid`, and no exclude token is
    in the cmdline (this batch's out folder and port, the beta install - defence in depth: the batch's own
    server says '-m serve.server', so the serve/server.py filter passes it by already).  GPU 0 is never
    touched: the choice is by name and owner, never by card, and the card guard keeps the batch on GPU 1."""
    pids = []
    for pid, cmd, owner in entries:
        if "serve/server.py" not in cmd or cfg_stem not in cmd:
            continue
        if owner != uid:
            continue
        if any(tok and tok in cmd for tok in exclude):
            continue
        pids.append(pid)
    return sorted(pids)


def log_quiet_s(text, now=None):
    """Seconds since the log's last REQUEST line (the plan's rule: the SIGTERM only once the log shows no
    request for 5 min - release_gate's Paul fallback's own pattern).  None when the log carries no request
    line (or does not exist): nothing in flight, the gate's own reading."""
    now = now if now is not None else time.time()
    last = None
    for m in REQUEST_LINE.finditer(text or ""):
        last = m
    if last is None:
        return None
    try:
        ts = time.mktime(time.strptime(last.group(1).split(".")[0], "%Y-%m-%d %H:%M:%S"))
    except (ValueError, OverflowError):
        return None
    return max(0.0, now - ts)


def prod_log_tail(path, nbytes=4_000_000):
    """The production log's last `nbytes` (release_gate reads the same tail: the log only grows)."""
    try:
        size = Path(path).stat().st_size
        with open(path, "rb") as fh:
            fh.seek(max(0, size - nbytes))
            return fh.read().decode("utf-8", "replace")
    except OSError:
        return ""


def wait_log_quiet(say, path, quiet_s=P40_QUIET_S, cap_s=P40_QUIET_CAP_S, every_s=10.0):
    """The plan's wait: SIGTERM only once the production log shows no request for 5 min.  A log still being
    written keeps the wait going up to cap_s - then the batch stops: an answer is never cut (the gate's
    INFLIGHT_MIN's own reading)."""
    t0 = time.time()
    while True:
        age = log_quiet_s(prod_log_tail(path))
        if age is None or age >= quiet_s:
            return age
        if time.time() - t0 >= cap_s:
            raise SystemExit(f"production's log has had a request within the last {quiet_s / 60:.0f} min after "
                             f"{cap_s / 60:.0f} min of waiting - the batch stops; an answer is never cut")
        say(f"production's log shows a request {age:.0f} s ago - waiting for {quiet_s:.0f} s of quiet")
        time.sleep(every_s)


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def stop_pids(pids, say, term_s=P40_TERM_S):
    """SIGTERM the pids and wait, SIGKILL what stands (release_gate's p40_stop's shape).  Returns the pids
    still alive after it - the caller's fail-closed condition."""
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError) as e:
            say(f"  pid {pid}: {e}")
    t0 = time.time()
    while time.time() - t0 < term_s:
        if not [pid for pid in pids if pid_alive(pid)]:
            return []
        time.sleep(2)
    for pid in [pid for pid in pids if pid_alive(pid)]:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    time.sleep(3)
    return [pid for pid in pids if pid_alive(pid)]


def models_loaded(listing):
    """True when a /v1/models answer lists a model whose status is 'loaded' (the plan's mortar condition:
    unload ONLY if a model is loaded on :8080 - the server's own status field, serve/server.py's listing)."""
    for m in (listing or {}).get("data") or []:
        st = m.get("status") or {}
        value = st.get("value") if isinstance(st, dict) else st
        if value == "loaded":
            return True
    return False


def mangonel_unload(prod, say):
    """llama-swap's keyed unload call (the plan; llama-swap itself stays up - it also carries live sessions
    to the other hosts, and it loads the model again on the next request)."""
    say(f"production off (mangonel): POST {MANGONEL_UNLOAD}"
        + (" (keyed)" if prod.get("key") else " (unkeyed: no --api-key-file)"))
    code, body = http_request("POST", MANGONEL_UNLOAD, key=prod.get("key", ""), timeout=180)
    if code not in (200, 201, 202, 204):
        raise SystemExit(f"llama-swap refused the unload (HTTP {code}): {body[:200]}"
                         + ("" if prod.get("key") else "  (name the key file: --api-key-file)"))


def prod_off_mangonel(prod, args, say):
    """The plan's mangonel steps, in order: hold the agents, unload the model through llama-swap's keyed
    call, then wait until production's saguaro-qfn is off every card."""
    prod["off_started"] = True
    say(f"production off (mangonel): holding the agents ({MANGONEL_HOLD})")
    try:
        with open(MANGONEL_HOLD, "a"):
            pass
        prod["hold"] = True
    except OSError as e:
        raise SystemExit(f"could not touch {MANGONEL_HOLD} ({e}): the agents would reload production mid-batch")
    mangonel_unload(prod, say)
    wait_cards_clear(say)


def mortar_has_model(prod, say, why="production off (mortar)"):
    """:8080's own listing answers whether a model is loaded (the plan's condition).  A service that does
    not answer has nothing to unload; a 401/403 is the missing key, said as such."""
    code, body = http_request("GET", MORTAR_LIST, key=prod.get("key", ""))
    if code in (401, 403):
        raise SystemExit(f"mortar's :8080 refused the request without a working key (HTTP {code}): name it "
                         f"(--api-key-file)")
    if code != 200:
        say(f"{why}: NOTE - :8080 does not answer (HTTP {code}): no model to unload")
        return False
    try:
        return models_loaded(json.loads(body))
    except ValueError:
        say(f"{why}: NOTE - :8080's /v1/models answer is not JSON: treating :8080 as idle")
        return False


def mortar_unload(prod, say):
    say(f"production off (mortar): POST {MORTAR_UNLOAD} (keyed)")
    code, body = http_request("POST", MORTAR_UNLOAD, key=prod.get("key", ""), body={})
    if code not in (200, 201, 202, 204):
        raise SystemExit(f"mortar's :8080 refused the unload (HTTP {code}): {body[:200]}")


def prod_off_mortar(prod, args, say):
    """The plan's mortar step: ONLY if :8080 has a model loaded, POST /models/unload with its key.  The
    service stays up and reloads on the next request, so nothing is owed at the end."""
    prod["off_started"] = True
    if not mortar_has_model(prod, say):
        return
    mortar_unload(prod, say)


def p40_prod_pids(args):
    """The production Qwen4 server's pids on Paul's box (the plan: ONLY the llm-owned serve/server.py).  The
    owner check fails closed when the box has no 'llm' user.  The excludes are defence in depth for the
    batch's own server (its command line says '-m serve.server', so the serve/server.py filter already
    passes it by; the out folder and the port are named here too, in both spellings - relative and resolved,
    because --out may be either)."""
    uid = user_uid(P40_USER)
    if uid is None:
        raise SystemExit(f"no user '{P40_USER}' on this box: the P40 protocol's owner check cannot run - the "
                         f"batch stops (the plan names the llm-owned serve/server.py, nothing else)")
    out = Path(args.out) if args.out else Path("scratch") / f"card-1310-{args.host}"
    exclude = [str(out), str(out.resolve()), f"--port {args.port}", "saguaro-beta"]
    return prod_server_pids(scan_procs(), Path(P40_CFG).stem, uid, exclude)


def prod_off_p40(prod, args, say):
    """The plan's P40 steps: SIGTERM ONLY the llm-owned serve/server.py production Qwen4 process, once its
    own log shows no request for 5 min.  llama-swap's unload API is NEVER used and GPU 0 is NEVER touched:
    the choice is by name and owner (prod_server_pids), and the card guard keeps the batch on GPU 1."""
    prod["off_started"] = True
    pids = p40_prod_pids(args)
    if not pids:
        say("production off (p40): no production Qwen4 server process running - nothing to stop")
        return
    say(f"production off (p40): waiting for {P40_QUIET_S / 60:.0f} min of quiet in {P40_LOG}")
    wait_log_quiet(say, P40_LOG)
    say(f"production off (p40): SIGTERM {pids} - llama-swap's unload API is never used, GPU 0 is never touched")
    alive = stop_pids(pids, say)
    if alive:
        raise SystemExit(f"the production Qwen4 server survived the stop: {alive} - the batch stops")


def prod_recheck_mangonel(prod, args, say):
    """Before EVERY load (the plan): production must still be off the cards.  Back on: the unload runs again
    and the wait again; the wait's ceiling is the batch stopping."""
    hit = prod_engine_rows(compute_apps())
    if not hit:
        return
    say(f"recheck before the load: production's engine is back on the cards {hit} - unloading again")
    mangonel_unload(prod, say)
    wait_cards_clear(say)


def prod_recheck_mortar(prod, args, say):
    if not mortar_has_model(prod, say, why="recheck before the load"):
        return
    say("recheck before the load: :8080 has a model loaded again - unloading again")
    mortar_unload(prod, say)
    if mortar_has_model(prod, say, why="recheck before the load"):
        raise SystemExit("mortar's :8080 still has a model loaded after the second unload - the batch stops "
                         "(measuring beside production is the 12-13 failure)")


def prod_recheck_p40(prod, args, say):
    pids = p40_prod_pids(args)
    if not pids:
        return
    say("recheck before the load: the production Qwen4 server is back (llama-swap reloads for an in-flight "
        "request) - waiting for quiet and stopping it again")
    wait_log_quiet(say, P40_LOG)
    alive = stop_pids(pids, say)
    if alive:
        raise SystemExit(f"the production Qwen4 server survived the second stop: {alive} - the batch stops")


PROD_OFF = {"mangonel": prod_off_mangonel, "mortar": prod_off_mortar, "p40": prod_off_p40}
PROD_RECHECK = {"mangonel": prod_recheck_mangonel, "mortar": prod_recheck_mortar, "p40": prod_recheck_p40}


def prod_restore(host, prod, args, say):
    """At the end and on ANY failure (the plan): mangonel - rm /tmp/mangonel.hold, then ONE keyed request so
    llama-swap reloads the model on demand (best effort: a failure is a NOTE, the hold is out either way).
    mortar and Paul's box owe nothing: the service / llama-swap reloads on the next request.  Never raises -
    the caller's finally is the last word and must not be taken down by a restore that failed."""
    if not prod.get("off_started"):
        return
    try:
        if host == "mangonel":
            if prod.get("hold"):
                try:
                    Path(MANGONEL_HOLD).unlink()
                    say(f"restore: {MANGONEL_HOLD} removed")
                except OSError as e:
                    say(f"restore: NOTE - {MANGONEL_HOLD} could not be removed: {e}")
            code, _body = http_request("GET", MANGONEL_RELOAD, key=prod.get("key", ""), timeout=60)
            if code == 0:
                say("restore: NOTE - the keyed request did not reach llama-swap (it reloads on the next "
                    "request anyway)")
            else:
                say(f"restore: one keyed request sent (HTTP {code}) - llama-swap reloads the model on demand")
    except Exception as e:                                    # noqa: BLE001 - the restore is best effort
        say(f"restore: NOTE - {e}")


def protocol_steps(host, args):
    """(pre, post): every protocol step a real run takes around the loads, in order - the plan: --dry-run
    shows each protocol step (the 12-13 runs found the batch printed the protocol and never ran it).  The
    strings name the URLs, files, signals and waits; prod_off_*/prod_recheck_*/prod_restore run them."""
    pre, post = [], []
    if not args.no_claim:
        pre.append(f"claim: a 'CLAIM card-1310: {host} <date>' line in /tmp/gpu-status (others' CLAIM/BUSY "
                   f"lines waited out; the line removed at the end)")
    if host == "mangonel":
        pre.append(f"production off: touch {MANGONEL_HOLD} (the agents held while the cards are the batch's)")
        pre.append(f"production off: POST {MANGONEL_UNLOAD} - the key from --api-key-file, read into a "
                   f"variable, never printed (llama-swap itself stays up)")
        pre.append(f"production off: wait until no {ENGINE_NEEDLE} compute app is on any card (nvidia-smi "
                   f"--query-compute-apps, every {PROD_OFF_EVERY_S:.0f} s, up to {PROD_OFF_WAIT_S:.0f} s; a box "
                   f"whose nvidia-smi does not answer stops the batch)")
        pre.append("before EVERY load: the same wait re-checked - production back on the cards: the unload "
                   "runs again; still there: the batch stops")
        if not args.no_clocks and ports.HOSTS[host]["clocks"]:
            pre.append(f"clock lock: {ports.HOSTS[host]['clock_cmd']} lock   (unlocked at the end)")
        post.append(f"clock unlock: {ports.HOSTS[host]['clock_cmd']} unlock")
        post.append(f"restore (at the end and on ANY failure): rm {MANGONEL_HOLD}, then ONE keyed request "
                    f"(GET {MANGONEL_RELOAD}) so llama-swap reloads the model on demand")
    elif host == "mortar":
        pre.append("production off: GET " + MORTAR_LIST + " (keyed) - the server's own status field")
        pre.append("  ONLY if a model is loaded: POST " + MORTAR_UNLOAD + " with the production key (never "
                   "printed); nothing loaded: nothing to do; the service stays up and reloads on the next "
                   "request")
        pre.append("before EVERY load: the same check - :8080 loaded again: the unload runs again; still "
                   "loaded: the batch stops")
        post.append("restore: nothing owed (the service reloads the model on the next request)")
    else:
        pre.append("production off: find the llm-owned serve/server.py production Qwen4 process (the "
                   "production config's name in its command line; this batch's out folder and port and the "
                   "beta install are excluded - the batch never stops its own)")
        pre.append(f"  wait until its log shows no request for {P40_QUIET_S / 60:.0f} min (up to "
                   f"{P40_QUIET_CAP_S / 60:.0f} min, then the batch stops - an answer is never cut)")
        pre.append(f"  SIGTERM it (wait {P40_TERM_S:.0f} s, then SIGKILL); llama-swap's unload API is NEVER "
                   f"used; GPU 0 is NEVER touched - the choice is by name and owner, and the card guard keeps "
                   f"the batch on GPU 1")
        pre.append("before EVERY load: the process is re-checked (llama-swap may reload for an in-flight "
                   "request): back: the quiet wait and the stop run again; still there: the batch stops")
        post.append("restore: nothing owed - llama-swap reloads Paul's pinned model on demand")
    if not args.no_claim:
        post.append("unclaim: the CLAIM line removed")
    return pre, post


# ------------------------------------------------------------------------------------------------ the config copy
def load_config(args, load, out):
    """The load's test copy of the run config under out/<load>/: cardrun's surgery (its own log, session
    folder and learned-state files, no api key, the port on the command line) plus the load's env and its
    config keys / engine flags.  The live config is only read.  Returns the copy's path."""
    d = out / "loads" / load.name
    d.mkdir(parents=True, exist_ok=True)
    tc_path, tc, used = cardrun.write_test_config(Path(args.config), d, args.port)
    env = dict(tc.get("env") or {})
    for k, v in load.env.items():
        env[k] = v
    if env:
        tc["env"] = env
    args_list = list(tc.get("args") or [])
    for flag, val in load.config_args:
        if flag in args_list:
            args_list[args_list.index(flag) + 1] = val
        else:
            args_list += [flag, val]
    tc["args"] = args_list
    for k, v in load.config_keys.items():
        tc[k] = v
    tc_path.write_text(json.dumps(tc, indent=1), encoding="utf-8")
    return tc_path, tc, used


# ------------------------------------------------------------------------------------------------ one load
def run_load(args, load, out, python):
    """One load: the server up on its own port with the load's env, the arms through it, the server down.
    Returns the load's record (the arms' figures, the wall time, the budget verdict)."""
    tc_path, tc, used = load_config(args, load, out)
    srv = cardrun.CardServer(tc_path, args.port, out / "loads" / load.name, python=python)
    t0 = time.time()
    rec = {"load": load.name, "kind": load.kind, "env": load.env, "load_ports": load.ports,
           "config": str(tc_path), "exe": used, "arms": [], "notes": []}
    try:
        srv.start()
        srv.wait_ready(timeout_s=args.load_timeout)
        rec["load_s"] = round(time.time() - t0, 1)
        prompts = arms.build_prompts(srv, args.port)
        names = [a["name"] for a in selected_arms(args)]
        # the context guard counts the prompts the batch ACTUALLY sends: the rep-0 nonces are on them, in
        # their longest form (the decode arm's last run - every other prompt is shorter or equal)
        why = context_check(args.port, arms.rep_prompts(prompts, 0, max(0, args.decode_reps - 1)), names)
        if why:
            rec["notes"].append(why)
            raise SystemExit(why)
        rec["reused_per_rep"] = []
        for rep in range(args.reps):
            # bug 1's assertion rides the engine's own per-request line: this rep's slice of the engine
            # log, from the mark the rep started at (the logs only ever grow)
            mark = cardrun.log_mark(srv.engine_log)
            arm_recs = arms.run_arms(names, args.port, prompts, max_new_of=max_new_of,
                                     rotate=rep, timeout=args.arm_timeout, rep=rep,
                                     decode_reps=args.decode_reps)
            for a in arm_recs:
                rec["arms"].append(a)
                # the folded decode arm's wall_s is the SUM of its N answers (fold_decode) - the note says
                # so, so an OVER BUDGET on it is not read as a one-request breach (LOW-2)
                label = f"arm {a['arm']} of load {load.name}"
                if a.get("decode_samples"):
                    label += f" (the SUM of {len(a['decode_samples'])} answers, not one request's wall)"
                note = arms.budget_check(a.get("wall_s") or 0, args.max_arm_s, label)
                if note:
                    rec["notes"].append(note)
            counts = arms.reused_counts(cardrun.read_log(srv.engine_log, mark))
            rec["reused_per_rep"].append(counts)
            note = arms.reused_note(rep, counts, sent=bool(arm_recs))
            if note:
                rec["notes"].append(note)
            why = arms.reused_check(rep, counts, resumed="resumed" in names)
            if why:
                rec["notes"].append(why)
                raise SystemExit(why)
        rec["wall_s"] = round(time.time() - t0, 1)
        note = arms.budget_check(rec["wall_s"], args.max_min * 60, f"load {load.name}")
        if note:
            rec["notes"].append(note)
    finally:
        srv.stop()
    return rec


def failed_record(args, ld, out, exc):
    """The record of a load that FAILED (the plan's gap 2: one failed load - a switch that refuses to start -
    marks the ports it carries FAIL-LOAD and the batch goes on with the next load).  The same shape as a
    clean record, the failure said, and the two logs' paths named for the manager (they stay under
    out/loads/<load>/ whatever happened)."""
    d = out / "loads" / ld.name
    tc = d / "config.json"
    return {"load": ld.name, "kind": ld.kind, "env": ld.env, "load_ports": ld.ports,
            "config": str(tc) if tc.is_file() else None, "exe": None,
            "arms": [], "notes": [], "failed": True,
            "error": f"{type(exc).__name__}: {exc}",
            "serve_log": str(d / "serve.log"), "engine_log": str(d / "engine.log")}


def fail_by_port(loads):
    """{port: the failure's words} for every port a FAILED load carries (the plan: record that port as
    FAIL-LOAD).  A port on more than one failed load keeps the first failure."""
    out = {}
    for r in loads:
        if not r.get("failed"):
            continue
        for n in r.get("load_ports") or []:
            out.setdefault(n, r.get("error") or "the load failed")
    return out


def run_kl(args, out, rows, python):
    """The KL gate for the ports that do not claim byte-equal answers: tools/qfn/kl.py's own build/run/compare,
    one pair of runs per port (the config as given, and a copy with that port's switch on).  The gate needs
    the lead's prompt set and a card, so it is printed with --dry-run and run only with --kl; a failure here
    is reported and never fatal - the batch's speed and agreement figures stand either way, and the KL is the
    quality gate, not this batch's."""
    non_exact = [p for p in rows if p.get("exact") is False]
    if not non_exact:
        return
    py = python or sys.executable
    set_path = out / "kl-set.json"
    for p in non_exact:
        d = out / "kl" / p["name"]
        d.mkdir(parents=True, exist_ok=True)
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        if p.get("switch"):
            cfg.setdefault("env", {})[p["switch"]] = p["on"]
        elif p.get("config_keys"):
            cfg.update(p["config_keys"])
        on_cfg = d / "config-on.json"
        on_cfg.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        cmds = arms.kl_commands(args.config, str(on_cfg), str(set_path), str(d), py)
        if set_path.is_file():
            cmds = cmds[1:]
        for line in cmds:
            print("KL: " + line, flush=True)
            r = subprocess.run(line, shell=True, capture_output=True, text=True)
            text = (r.stdout or "") + (r.stderr or "")
            if text.strip():
                print(text.strip()[-2000:], flush=True)
            if r.returncode != 0:
                print(f"KL: rc {r.returncode} - the gate stopped here; the speed and agreement figures stand",
                      flush=True)
                return


def context_check(port, prompts, arm_names):
    """'' when every arm's prompt fits the context the server reports, the reason when one does not - said
    BEFORE the request is sent (cardrun.context_guard's rule: raise --ctx / --max-context, never shrink it; a
    prompt that is truncated answers about something else and the figure would be a lie).  The count and the
    limit are the server's own (/tokenize: the same template and tokenizer the request itself uses)."""
    for name in arm_names:
        msgs = {"chats2": [prompts["chat1"], prompts["chat2"]],
                "resumed": [prompts["resumed1"]]}.get(name, [prompts.get(name) or prompts["decode512"]])
        max_new = max_new_of(name)
        for m in msgs:
            try:
                n, max_model_len = cardrun.tokenize_count(port, m)
            except Exception as e:
                return f"the server's /tokenize did not answer for the {name} prompt ({e}): the batch will not " \
                       f"send a prompt whose size it could not count"
            if not max_model_len:
                continue
            why = cardrun.context_guard(max_model_len, n, max_new)
            if why:
                return f"arm {name}: {why}"
    return ""


def max_new_of(name):
    return next(a["max_new"] for a in arms.ARMS if a["name"] == name)


# ------------------------------------------------------------------------------------------------ the figures
def load_figures(rec):
    """One load's arms folded into {arm: record} (the chats2 pair keeps both requests, the resumed arm keeps
    its second turn - the TTFT's source)."""
    out = {}
    for a in rec.get("arms", []):
        if a["arm"] == "chats2":
            for i, r in enumerate(a.get("requests") or []):
                out[f"chats2-{i + 1}"] = r
            out["chats2-total"] = {"total_tps": a.get("total_tps"), "total_tokens": a.get("total_tokens"),
                                   "wall_s": a.get("wall_s")}
        elif a["arm"] == "resumed":
            out["resumed"] = a.get("turn2") or {}
            out["resumed-turn1"] = a.get("turn1") or {}
        else:
            out[a["arm"]] = a.get("request") or {}
    return out


def port_figure(base_fig, on_fig, port):
    """One port's figures over its two arms: the off arm from the baseline load, the on arm from the load that
    carries it switched on, the exactness over the arms both carry, and the deltas the verdict grades - the
    decode AND the 8K/32K reads AND the resumed TTFT (the plan's gap 3: the decode-only rule graded Dense
    F32 on the P40 - +7 % reads, decode flat - neutral)."""
    if base_fig is None or on_fig is None:
        return None
    off = {"decode_tps": (base_fig.get("decode512") or {}).get("decode_tps"),
           "decode_samples": (base_fig.get("decode512") or {}).get("decode_samples"),
           "read8k_tps": (base_fig.get("read8k") or {}).get("read_tps"),
           "read32k_tps": (base_fig.get("read32k") or {}).get("read_tps"),
           "ttft_ms": (base_fig.get("resumed") or {}).get("ttft_ms")}
    on = {"decode_tps": (on_fig.get("decode512") or {}).get("decode_tps"),
          "decode_samples": (on_fig.get("decode512") or {}).get("decode_samples"),
          "read8k_tps": (on_fig.get("read8k") or {}).get("read_tps"),
          "read32k_tps": (on_fig.get("read32k") or {}).get("read_tps"),
          "ttft_ms": (on_fig.get("resumed") or {}).get("ttft_ms"),
          "chats_total_tps": (on_fig.get("chats2-total") or {}).get("total_tps")}
    ex = arms.exactness({k: v for k, v in base_fig.items() if k != "chats2-total"},
                        {k: v for k, v in on_fig.items() if k != "chats2-total"})
    fig = {"off": off, "on": on, "identical": ex["identical"], "differs": ex["differs"],
           "decode_delta": table.delta_pct(off["decode_tps"], on["decode_tps"]),
           "first_diff": (ex["differs"][0].get("arm") + ": " + ex["differs"][0].get("off_at", "")[:20]
                          + " vs " + ex["differs"][0].get("on_at", "")[:20]) if ex["differs"] else None}
    # the deltas the verdict grades beyond the decode (the plan's gap 3), for the record's own reading
    fig["read8k_delta"] = table.delta_pct(off["read8k_tps"], on["read8k_tps"])
    fig["read32k_delta"] = table.delta_pct(off["read32k_tps"], on["read32k_tps"])
    fig["ttft_delta"] = table.delta_pct(off["ttft_ms"], on["ttft_ms"])
    return fig


# ------------------------------------------------------------------------------------------------ the run
def selected_arms(args):
    """The arms this run measures (--arms scopes them; the default is the plan's whole list)."""
    if not args.arms:
        return list(arms.ARMS)
    want = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = [w for w in want if w not in arms.ARM_NAMES]
    if unknown:
        raise SystemExit(f"--arms names {', '.join(unknown)}, which are not arms (try: "
                         + ", ".join(arms.ARM_NAMES) + ")")
    return [a for a in arms.ARMS if a["name"] in want]


def estimate(schedule, reps, arm_list, decode_reps=1):
    """The dry run's time estimate: a load's seconds x the loads, against the plan's five minutes.  The
    decode arm's estimate counts its --decode-reps answers (bug 3: the arm answers decode_reps times per
    run), so the interleaved/repped schedule's estimate stays honest."""
    per_load = EST_LOAD_S + sum(EST_ARM_S.get(a["name"], 30.0)
                                * (decode_reps if a["name"] == "decode512" else 1)
                                for a in arm_list) * reps
    total = per_load * len(schedule)
    over = [ld.name for ld in schedule if per_load > MAX_MIN_DEFAULT * 60]
    return per_load, total, over


def baseline_for(schedule, on_load_name):
    """The baseline load that brackets `on_load_name` in the schedule (bug 3's --interleave: the on-load's
    off arm is the baseline nearest it in time - the load right before it when it is a baseline, so a clock
    drift lands on both arms of the A/B alike).  The schedule's first baseline otherwise - the plain
    schedule's one baseline, and a cross/ or config/ load's bracket in the interleaved schedule."""
    first, prev = None, None
    for ld in schedule:
        if ld.kind == "baseline" and first is None:
            first = ld.name
        if ld.name == on_load_name:
            if prev is not None and prev.kind == "baseline":
                return prev.name
            return first
        prev = ld
    return first


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", required=True, choices=sorted(ports.HOSTS),
                    help="the box: mangonel (4x T4, CUDA sm_75), mortar (RX 9070 XT, HIP gfx1201), "
                         "p40 (Paul's Tesla P40, sm_61 - issues #14/#15)")
    ap.add_argument("--config", help="the beta install's run config JSON (read-only; the test copy moves "
                                     "under --out)")
    ap.add_argument("--exe", help="the engine build: a full path, or a build folder the config's exe is "
                                  "looked up in (SAGUARO_TEST_EXE, as every other card tool takes it).  "
                                  "Default: the config's own exe - the install's engine")
    ap.add_argument("--install", help="the install the batch measures: the folder that holds serve/ and the "
                                      "run config (the server is started from it, and cardrun's state guards "
                                      "read it).  Default: the tree this script lives in - so a copy of this "
                                      "folder inside the beta install measures the install, and a run from a "
                                      "dev tree with --exe pointing at the install's engine measures that")
    ap.add_argument("--out", help="the run's folder (default scratch/card-1310-<host>)")
    ap.add_argument("--port", type=int, default=8091, help="the batch's own port (default 8091; never "
                                                           "production's, and on mortar 8091 and up)")
    ap.add_argument("--reps", type=int, default=1, help="the arms' repetitions per load (default 1)")
    ap.add_argument("--decode-reps", dest="decode_reps", type=int, default=3,
                    help="the decode arm's 512-token answers per run (default 3): the row grades the "
                         "MEDIAN and the record and the table carry the spread - one answer is +-47 %% on "
                         "an unlocked card (the P40's two clock states, bug 3)")
    ap.add_argument("--interleave", action="store_true",
                    help="alternate the baseline and the on-loads A B A B (bug 3: each on-load bracketed "
                         "by its own baseline instance - the clock drift lands on both arms alike; the "
                         "baselines are extra server starts, the interleave's cost)")
    ap.add_argument("--arms", help="comma-separated arm names to run (default all: "
                                   + ",".join(arms.ARM_NAMES) + ").  Scope it when one arm cannot fit the "
                                   "plan's five minutes on the box - on a P40 the 32K read alone can")
    ap.add_argument("--pack", type=int, default=1, help="switches set at once per load for the ports the "
                                                        "table marks independent (default 1: every A/B clean)")
    ap.add_argument("--max-min", type=float, default=MAX_MIN_DEFAULT,
                    help="the plan's per-run budget in minutes (default 5); a load or arm past it is marked")
    ap.add_argument("--max-arm-s", type=float, default=300.0,
                    help="one request's budget in seconds (default 300 = the plan's five minutes)")
    ap.add_argument("--band", type=float, default=2.0, help="the verdict's neutral band, percent (default 2)")
    ap.add_argument("--only", help="comma-separated port names to keep")
    ap.add_argument("--except", dest="except_", help="comma-separated port names to drop")
    ap.add_argument("--gpu", type=int, default=1, help="Paul's box: the one card (default 1 - never GPU 0)")
    ap.add_argument("--python", help="the python that runs serve.server (default: <install>/.venv/bin/python "
                                     "- the system python lacks jinja2 and the server dies at start)")
    ap.add_argument("--api-key-file", dest="api_key_file",
                    help="the production server's key file (mangonel's llama-swap key, mortar's :8080 key): "
                         "read into a variable, sent as Authorization: Bearer, never printed")
    ap.add_argument("--load-timeout", type=int, default=1800, help="the model load's wait, seconds")
    ap.add_argument("--arm-timeout", type=int, default=1800, help="one request's wait, seconds")
    ap.add_argument("--no-claim", action="store_true", help="skip the /tmp/gpu-status claim (a queue that "
                                                            "holds the cards' claim itself)")
    ap.add_argument("--no-clocks", action="store_true", help="skip the clock lock (the figures then carry the "
                                                             "clock caveat)")
    ap.add_argument("--kl", action="store_true", help="run the KL gate's tools/qfn/kl.py lines for the ports "
                                                      "that do not claim exact (they need the lead's prompt "
                                                      "set; printed otherwise)")
    ap.add_argument("--results", help="a results file to update with this host's table")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; run nothing")
    args = ap.parse_args(argv)
    if args.decode_reps < 1:
        # 0 would send ONE answer (run_arms' gate is decode_reps > 1) while the dry run's estimate
        # multiplies by 0, and a negative would make the estimate's arm term negative (LOW-3)
        raise SystemExit("--decode-reps must be >= 1 (the decode arm answers at least once per run)")

    host = args.host
    if args.install:
        # the server is started from the install (cardrun's cwd and its state guards read cardrun.ROOT), so
        # a batch run from a dev tree against the beta install points this at the install
        cardrun.ROOT = Path(args.install).resolve()
    out = Path(args.out) if args.out else Path("scratch") / f"card-1310-{host}"
    python, py_note = pick_python(cardrun.ROOT, args.python)
    only = {t.strip() for t in args.only.split(",")} if args.only else None
    drop = {t.strip() for t in args.except_.split(",")} if args.except_ else set()
    rows = ports.in_scope(host, only, drop)
    schedule = ports.loads(host, rows, args.pack, args.reps, args.interleave)

    print(f"card-1310: host={host}  {ports.HOSTS[host]['cards']}")
    exe_shown = args.exe or os.environ.get("SAGUARO_TEST_EXE") or "(the config's own)"
    print(f"config={args.config or '(owed)'}  exe={exe_shown}"
          f"  install={cardrun.ROOT}  out={out}  port={args.port}  reps={args.reps}  pack={args.pack}"
          f"  decode-reps={args.decode_reps}  interleave={'on' if args.interleave else 'off'}"
          f"  python={python}")
    if py_note:
        print(py_note)
    print()
    for ln in protocol_lines(host):
        print(ln)
    print()

    cfg = {}
    if args.config and Path(args.config).is_file():
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if cfg:
        print(f"the config's engine: {Path(str(cfg.get('exe', ''))).name or '?'} "
              f"(family {cardrun.family_of(cfg)}), gpu={cfg.get('gpu')!r}, port={cfg.get('port')!r}")
        carried = {k: v for k, v in (cfg.get("env") or {}).items() if k.startswith("SAGUARO_")}
        if carried:
            print("the config's own SAGUARO_* env (the baseline's explicit off values OVERRIDE these):")
            for k, v in sorted(carried.items()):
                print(f"  {k}={v}")
    print()

    owed_list = owed(args)
    if owed_list:
        print("owed:")
        for o in owed_list:
            print(f"  {o}")
        print()

    print(f"schedule: {len(schedule)} loads")
    for ld in schedule:
        print(f"  {ld.name}")
        print(f"    env: {ld.env_text()}")
        if ld.config_keys or ld.config_args:
            print(f"    config: keys {ld.config_keys or {}} args {ld.config_args or []}")
        print(f"    carries: {', '.join(ld.ports) or '-'}")
    print()

    per_load, total, over = estimate(schedule, args.reps, selected_arms(args), args.decode_reps)
    arm_s = sum(EST_ARM_S.get(a["name"], 30.0)
                * (args.decode_reps if a["name"] == "decode512" else 1)
                for a in selected_arms(args)) * args.reps
    print(f"estimate: ~{per_load / 60:.1f} min per load (the model load ~{EST_LOAD_S / 60:.1f} min ASSUMED + "
          f"the arms ~{arm_s:.0f} s from docs/BENCHMARKS.md's own card rows), ~{total / 60:.1f} min for the batch"
          + (f"; OVER the plan's {MAX_MIN_DEFAULT:.0f} min per run: {', '.join(over)} - scope it with --arms "
             f"(one request's own budget is --max-arm-s, {args.max_arm_s:.0f} s)" if over else ""))
    print(f"arms per load: {', '.join(a['name'] for a in selected_arms(args))} (rotated per rep; every rep "
          f"sends a fresh nonced prompt - no reused conversation, and the engine log's '0 reused' is "
          f"asserted per rep; the decode arm answers {args.decode_reps}x per run and the row grades its "
          f"median, the record and the table its spread)")
    if args.interleave:
        print("interleave: the baseline and the on-loads alternate A B A B - each on-load bracketed by its "
              "own baseline instance (baseline, baseline-2, ...; the extra server starts are the cost); "
              "the cross/ and config/ loads follow")
    print()

    non_exact = [p for p in rows if p.get("exact") is False]
    if non_exact:
        py = python
        set_path = out / "kl-set.json"
        print("the KL gate (the ports that do not claim byte-equal answers; --kl runs these):")
        for p in non_exact:
            d = out / "kl" / p["name"]
            on_cfg = d / "config-on.json"
            what = p.get("switch") or p.get("config_keys") or p.get("config_args")
            print(f"  {p['name']}: base = {args.config}; on = the same config with {what} set -> {on_cfg}")
            cmds = arms.kl_commands(args.config, str(on_cfg), str(set_path), str(d), py)
            if set_path.is_file():
                cmds = cmds[1:]
            for c in cmds:
                print(f"    {c}")
        print("  the gate needs the lead's prompt set and a card; its words decide, this batch's speed and "
              "agreement figures stand either way")
        print()

    planned = [(p, None, "") for p in rows]
    print(table.render(host, planned, args.band,
                       title="# card-1310 on %s - PLANNED (dry run: nothing measured yet)" % host,
                       planned=True))

    if args.dry_run:
        print("dry-run: nothing built, nothing run, no card touched, no /tmp written, no clock command.")
        print("a real run would, in this order - the protocol, step by step (the plan: --dry-run shows each "
              "protocol step; the 12-13 runs found it printed and never ran):")
        pre, post = protocol_steps(host, args)
        for s in pre:
            print(f"  {s}")
        for ld in schedule:
            print(f"  load {ld.name}: the test copy of the config with {ld.env_text()}, serve.server up on "
                  f":{args.port}, the {len(selected_arms(args))} arms through it x{args.reps} (the decode "
                  f"arm's {args.decode_reps} answers per run, its median graded), then down")
        if args.kl:
            print("  the KL gate's kl.py lines for the ports that do not claim exact (--kl)")
        for s in post:
            print(f"  {s}")
        print("  the table and the keep/drop lines printed")
        return 0

    if owed_list:
        return 2
    if not Path(args.config).is_file():
        raise SystemExit(f"no such config: {args.config}")
    out_not_in_install(out)
    port_guard(args, cfg)
    gpu_guard(cfg, host, args.gpu)
    held = cardrun.port_pids(args.port)
    if held:
        raise SystemExit(f"port {args.port} is held by {held} - stop it or pick another (--port)")
    out.mkdir(parents=True, exist_ok=True)
    if args.exe:
        os.environ["SAGUARO_TEST_EXE"] = args.exe     # cardrun.test_exe's own knob: a path or a build folder
    stamp_guard(cfg)                                   # (PLAN-build-stamp-1310 item 5: refuse stale arms before a card is touched)

    lock = status = None
    if not args.no_claim:
        lock, status = claim(host, args.config or "batch")

    # The protocol, RUN (the plan's gap 1): production off the cards before the first load, the check before
    # EVERY load, the restore at the end and on any failure.  prod is created before prod_off so a restore
    # has something to say even when the off steps die half-way (the hold touched, the unload refused).
    prod = {"host": host, "hold": False, "off_started": False, "key": ""}
    results = {"host": host, "config": args.config,
               "exe": args.exe or os.environ.get("SAGUARO_TEST_EXE") or "(the config's own)",
               "port": args.port, "reps": args.reps, "pack": args.pack,
               "decode_reps": args.decode_reps, "interleave": args.interleave, "loads": []}
    figures = {}
    locked = False
    try:
        prod["key"] = read_key(args.api_key_file)
        PROD_OFF[host](prod, args, print)
        if not args.no_clocks and ports.HOSTS[host]["clocks"]:
            clocks(ports.HOSTS[host]["clock_cmd"], "lock")
            locked = True
        for ld in schedule:
            print(f"load {ld.name}: {ld.env_text()} ...", flush=True)
            PROD_RECHECK[host](prod, args, print)
            try:
                rec = run_load(args, ld, out, python)
            except (Exception, SystemExit) as e:      # the plan's gap 2: FAIL-LOAD, and the batch goes on
                rec = failed_record(args, ld, out, e)
                print(f"  load {ld.name}: FAIL-LOAD - {rec['error']}", flush=True)
                print("  going on with the next load", flush=True)
            results["loads"].append(rec)
            for n in rec["notes"]:
                print("  " + n, flush=True)
            (out / "loads" / ld.name / "record.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    finally:
        if locked:
            clocks(ports.HOSTS[host]["clock_cmd"], "unlock")
        prod_restore(host, prod, args, print)
        if status:
            unclaim(status)
        if lock is not None:
            lock.close()

    by_load = {r["load"]: load_figures(r) for r in results["loads"] if not r.get("failed")}
    fails = fail_by_port(results["loads"])
    for p in rows:
        if p.get("read_at") == "none":
            continue
        on_load = next((ld for ld in schedule if p["name"] in ld.ports and ld.kind in ("on", "config")), None)
        on_fig = by_load.get(on_load.name) if on_load else None
        # the off arm is the baseline that BRACKETS the on-load (--interleave: the baseline beside it in
        # time, so a clock drift lands on both arms alike); the plain schedule's one baseline otherwise
        base_fig = by_load.get(baseline_for(schedule, on_load.name)) if on_load \
            else by_load.get("baseline")
        figures[p["name"]] = port_figure(base_fig, on_fig, p)
    if args.kl:
        run_kl(args, out, rows, python)

    (out / "results.json").write_text(json.dumps({"host": host, "loads": results["loads"],
                                                  "figures": figures}, indent=1), encoding="utf-8")
    text = table.render(host, [(p, figures.get(p["name"]), "") for p in rows], args.band, fails=fails)
    print()
    print(text)
    if args.results:
        print("updated", table.update_results(args.results, text))
    print(f"results: {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())