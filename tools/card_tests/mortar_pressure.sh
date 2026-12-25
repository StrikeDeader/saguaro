#!/usr/bin/env bash
# tools/card_tests/mortar_pressure.sh - P124x on the card: the agent-like load that ended the 9070 XT box, run
# against the fixed engine.  RAM and VRAM are sampled every SAMPLE_S seconds for DURATION seconds; the rules
# this branch adds (the resident-budget margin, the 512+512 reserve floor, the swap-voids-the-credit release,
# the drained-#267 recovery) must keep the box out of the shape report 1.1 read thirteen times.
#
#   CFG=/path/to/<model>.json ./tools/card_tests/mortar_pressure.sh
#   CFG=... DURATION=3600 VRAM_FLOOR_MIB=512 ./tools/card_tests/mortar_pressure.sh
#   ./tools/card_tests/mortar_pressure.sh --out scratch/mortar-pressure-2   # write under a different folder
#   ./tools/card_tests/mortar_pressure.sh --keep-work                       # the session saves stay (debugging)
#
# What it does: a test copy of the card model config on port 8092 with its OWN session dir, its OWN engine log
# and the api_key dropped (the readiness poll and the requests send none) - everything it writes lands under
# its --out folder (default scratch/mortar-pressure) and nothing of the live box's config, log or sessions is
# touched (its config is only read).  The load is the plan's: THREE conversations of ~100K / ~175K / ~250K
# tokens, each one reading its prompt and then answering follow-up turns for DURATION s - with --parallel 2
# one always waits, so the turns cycle through parks, turn-save captures, session writes and restores: the
# RAM churn the mortar box died of.  A sampler reads /proc/meminfo (MemAvailable, SwapTotal-SwapFree), the
# card's free VRAM, /proc/vmstat's pswpout and amdgpu's GTT in use (every card summed - TTM's limit is global)
# every SAMPLE_S s into samples.csv.  The VRAM reader is the first that answers (rocm-pressure-swap: the CB2 run
# found none - rocm-smi's CSV did not match and nothing else was tried): amdgpu's sysfs
# (/sys/class/drm/card*/device/mem_info_vram_{total,used}, the card with the most VRAM), amd-smi, rocm-smi
# (PATH or /opt/rocm*/bin, JSON), nvidia-smi.  The reader it took is said at the start.
#
# PLAN-g4-pressure-cleanup - the step's own footprint: the session saves the load writes (~124 GB on 12-22,
# ~86 GB on the 12-18 CB2 run - a full disk then failed g4-saves, "auto session cap 0 MiB") are deleted when
# the step ends, PASS or FAIL - the logs, the prompts and the JSON stay under --out; --keep-work keeps the
# saves too.  And before anything is written or loaded, the filesystem holding --out must hold the step's
# expected session saves (EXPECT_MIB, 128 GiB by default - a conservative planning figure: the 12-22 run left
# 124 GB) plus MARGIN_GIB (20 by default, the plan's margin): the step REFUSES with the numbers under that,
# instead of the session saves refusing mid-run on a full disk.
#
# Before the load starts the card is read once more (gate-small-141 item 8): how much VRAM the desktop and other
# programs already hold is said, and when that alone is under VRAM_FLOOR_MIB the step says NOT-RUN and stops
# (exit 77 - a runner records SKIP, not FAIL) instead of a "VRAM fell under the floor" FAIL the pressure never
# caused.  No reader answering stands this check down (the run's own sampler + verdict still apply).
#
# PASS (the plan's line, and the PASS/FAIL verdict lands on stdout):
#   * no abort      - no "the engine had stopped" in the server log.  Every #267 shape fails this: a
#                     not-drained line is fatal, and a drained one (the recovered note, P124x d) ends its
#                     request without a kill but the engine exits after the line and the server reloads it
#                     today (review F-A - the serve loop has no return-to-stdin path for it yet).  The
#                     recovered line is echoed at the verdict so the run can tell the shapes apart;
#   * VRAM never under the floor - every free-VRAM sample >= VRAM_FLOOR_MIB (default 512: the engine's own
#                     #2065 paging line; the fix should keep the card at or above 512 + slack at request start);
#   * no swap growth - swap in use never rises more than SWAP_GROW_MIB above its baseline at load start
#                     (residual swap the box booted with is allowed; a storm is not); the swap-out the kernel
#                     did during the run (pswpout) is printed beside it;
#   * VRAM sampled  - "no VRAM samples" is a FAIL (the CB2 run passed its VRAM half silently); ALLOW_NO_VRAM=1
#                     accepts it on a box without any reader;
#   * and the release rule said its piece if it had to: the pressure lines the engine prints are listed.
# It waits until the port is free before starting, and on exit kills whatever still holds the port (the
# server's child engine outlives the launcher) and deletes the step's own session saves (PLAN-g4-pressure-
# cleanup - the logs, the prompts and the JSON stay; --keep-work keeps the saves too).  Needs: curl + a python
# (the install's .venv by default) + a VRAM reader (amdgpu sysfs, amd-smi, rocm-smi or nvidia-smi) for the
# VRAM half.
set -u -o pipefail

OUT=scratch/mortar-pressure
KEEP_WORK=
while [ $# -gt 0 ]; do
    case "$1" in
        --out) OUT=${2:?--out wants a folder}; shift 2 ;;
        --keep-work) KEEP_WORK=1; shift ;;
        *) echo "unknown argument: $1 (see the header)"; exit 1 ;;
    esac
done
case "$OUT" in ""|.|..) echo "--out wants a dedicated folder, not '$OUT'"; exit 1 ;; esac

PYTHON=${PYTHON:-/opt/llm/saguaro/.venv/bin/python}
PORT=${PORT:-8092}
CFG=${CFG:?the card model config JSON (the one the live server uses; it is only read)}
DURATION=${DURATION:-1800}            # the plan: 30 min of agent-like load
SAMPLE_S=${SAMPLE_S:-10}              # the plan: RAM / VRAM sampled each 10 s
TOKENS_A=${TOKENS_A:-100000}
TOKENS_B=${TOKENS_B:-175000}
TOKENS_C=${TOKENS_C:-250000}
VRAM_FLOOR_MIB=${VRAM_FLOOR_MIB:-512}     # kVramSafeMib (Linux): the engine's own LOW line
SWAP_GROW_MIB=${SWAP_GROW_MIB:-256}       # SAGUARO_PARK_SWAP_MIB: growth past this is a storm
ALLOW_NO_VRAM=${ALLOW_NO_VRAM:-0}         # 1: a box with no VRAM reader passes without the VRAM half
# PLAN-g4-pressure-cleanup: the disk-space pre-check's figures - the step's expected session saves (a
# conservative planning figure: the 12-22 run left 124 GB; 128 GiB rounds it up) plus the plan's margin
EXPECT_MIB=${EXPECT_MIB:-131072}
MARGIN_GIB=${MARGIN_GIB:-20}
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT_DIR" || exit 1
. "$(dirname "${BASH_SOURCE[0]}")/health.sh"   # readiness: ready / loading / failed (PLAN-p124t2: stop at a failed load)
DIR=$OUT
SERVE_LOG="$DIR/serve.log"
ELOG="$DIR/engine.log"               # the engine's own stderr, kept inside the out folder (never the install's log)
CSV="$DIR/samples.csv"

port_pids() {   # whatever still holds the port (a previous run's engine child outlived its launcher)
    ss -ltnp 2>/dev/null | grep ":$PORT " | grep -oE "pid=[0-9]+" | cut -d= -f2
    lsof -nP -t -i "TCP:$PORT" -s TCP:LISTEN 2>/dev/null
    true
}

cleanup() {   # on exit the port is ours again: kill the server and whatever still holds it (its engine child).
              # only once WE started one - a failure before that must leave a live server on the port alone.
              # And the step's own session saves go when the step ends, PASS or FAIL (PLAN-g4-pressure-
              # cleanup): the logs, the prompts and the JSON stay under $DIR; --keep-work keeps the saves too
    if [ -f "$DIR/serve.pid" ]; then
        kill "$(cat "$DIR/serve.pid")" 2>/dev/null
        for p in $(port_pids); do kill "$p" 2>/dev/null; done
        for _ in $(seq 1 6); do kill -0 "$(cat "$DIR/serve.pid")" 2>/dev/null || break; sleep 1; done
    fi
    step_sessions_clean "$DIR" "$KEEP_WORK"
    true
}

fail() { echo "FAIL: $*"
         cleanup
         echo "--- last of $SERVE_LOG ---" >&2; tail -40 "$SERVE_LOG" 2>/dev/null >&2
         echo "--- last of $ELOG ---" >&2; tail -20 "$ELOG" 2>/dev/null >&2; exit 1; }

# ---- the disk-space pre-check (PLAN-g4-pressure-cleanup): the filesystem holding the out folder must hold
# the step's expected session saves plus the margin - refuse with the numbers before anything is written or
# loaded, instead of the session saves refusing mid-run on a full disk (12-22: g4-saves, "auto session cap
# 0 MiB", on a disk the pressure step had filled; 12-18: the CB2 run's 86 GB)
step_room_check "$DIR" "$EXPECT_MIB" "$MARGIN_GIB"

rm -rf "$DIR"; mkdir -p "$DIR" "$DIR/sessions"

# ---- the test copy of the config: same engine, its own session dir, log and no key ---------------------------
CFG_T="$DIR/mortar-pressure.json"
"$PYTHON" - "$CFG" "$CFG_T" "$DIR/sessions" "$ELOG" <<'PY' || fail "could not write the test config"
import json, sys
cfg = json.load(open(sys.argv[1]))
args = list(cfg.get("args") or [])
if "--session-dir" in args:
    args[args.index("--session-dir") + 1] = sys.argv[3]
else:
    _env = cfg.setdefault("env", {})            # (GLM/DS4/ik2 name it in the env: *_SLOT_DIR)
    _slot = [k for k in _env if k.endswith("_SLOT_DIR")]
    for _k in _slot:
        _env[_k] = sys.argv[3]
    if not _slot:
        args += ["--session-dir", sys.argv[3]]
cfg["args"] = args
cfg.pop("api_key", None)   # (a test copy: no key, the readiness poll and the requests send none)
cfg["log"] = sys.argv[4]   # the engine's stderr lands in the out folder, not in the install's own log
json.dump(cfg, open(sys.argv[2], "w"), indent=1)
PY

for _ in $(seq 1 60); do             # start only on a free port: a held one means the old engine is still in there
    [ -z "$(port_pids)" ] && break
    sleep 1
done
[ -z "$(port_pids)" ] || { echo "port $PORT is still held by $(port_pids | tr '\n' ' ') - stop the server on it first"; exit 1; }

card_hold_take "mortar_pressure.sh" "card test mortar_pressure.sh"   # (PLAN card-hold: production stays off the cards)

# ---- the pre-load VRAM check (gate-small-141 item 8): how much the desktop and other programs hold ------------
# before the engine loads.  A run that FAILs "VRAM fell under the floor" is misleading when the card was already
# under the floor before the load - the desktop (and other programs) held the VRAM, not the pressure.  So read the
# card here (the only point where the VRAM in use is other programs'), say how much they hold, and when that alone
# is under the floor say NOT-RUN and stop (exit 77 - a runner records SKIP, not FAIL) instead of loading into a
# FAIL.  amdgpu sysfs first (mortar), nvidia-smi as the fallback; a box no reader answers for stands down here and
# the run's own sampler + VRAM-floor verdict still apply.
"$PYTHON" - "$VRAM_FLOOR_MIB" <<'PY'
import glob, re, shutil, subprocess, sys
floor = int(sys.argv[1])
def read_int(path):
    try:
        return int(open(path).read().split()[0])
    except Exception:
        return None
def sysfs_read():                             # (total, used) MiB of the largest amdgpu card, else None
    best = None
    for t in glob.glob("/sys/class/drm/card[0-9]*/device/mem_info_vram_total"):
        if "-" in t.split("/")[4]:
            continue
        total = read_int(t)
        used = read_int(t.replace("vram_total", "vram_used"))
        if total and used is not None and (best is None or total > best[0]):
            best = (total, used)
    return (best[0] >> 20, best[1] >> 20) if best else None
def nvsmi_read():                             # (total, used) MiB of the largest NVIDIA card, else None
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15).stdout
        rows = [tuple(int(x) for x in re.findall(r"\d+", r))[:2] for r in out.splitlines()]
        rows = [r for r in rows if len(r) == 2]
        if not rows:
            return None
        total, used = max(rows)               # max by total - the engine loads the big card
        return total, used
    except Exception:
        return None
read = sysfs_read() or nvsmi_read()
if read is None:
    print("VRAM before the load: no reader answered - the pre-load check stands down; the run's own sampler and "
          "VRAM-floor verdict still apply")
    sys.exit(0)
total, used = read
free = total - used
print(f"VRAM before the load: other programs hold {used} MiB; {free} MiB free of {total} MiB (floor {floor} MiB)")
if free < floor:
    print(f"NOT-RUN: the desktop and other programs hold {used} MiB - only {free} MiB is free, under the {floor} "
          f"MiB floor, before the load starts.  The pressure run would fail on VRAM the load never touched, not on "
          f"the box under pressure.  Fix: free the VRAM (the desktop and other programs) so the card starts above "
          f"the floor, or this box cannot run the pressure test fairly.")
    sys.exit(77)
PY
prc=$?
if [ "$prc" -eq 77 ]; then exit 77; fi
if [ "$prc" -ne 0 ]; then echo "the pre-load VRAM check errored (rc $prc) - proceeding with the run"; fi

# ---- start the server --------------------------------------------------------------------------------------
nohup "$PYTHON" -m serve.server --config "$CFG_T" --port "$PORT" >"$SERVE_LOG" 2>&1 &
echo $! > "$DIR/serve.pid"
trap cleanup EXIT
echo "server pid $(cat "$DIR/serve.pid") on :$PORT, log $SERVE_LOG (loading the model ...)"
for _ in $(seq 1 240); do
    case "$(health_status "$PORT")" in
        ready) break ;;
        failed) fail "the model failed to load - /health says so (its error is in the log tail below)" ;;
    esac
    kill -0 "$(cat "$DIR/serve.pid")" 2>/dev/null || fail "the server died while loading; see $SERVE_LOG"
    sleep 5
done
[ "$(health_status "$PORT")" = ready ] || fail "no /health after 20 min"
MODEL=$("$PYTHON" - "$PORT" <<'PY'
import json, sys, urllib.request
print(json.load(urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/v1/models"))["data"][0]["id"])
PY
) || fail "no model id on :$PORT"
echo "model: $MODEL"

# what the rules said at start (informational, and the budget clamp must be honest about the box):
grep -E "resident budget|reserve stays at least|resident RAM|swap in use passes" "$SERVE_LOG" "$ELOG" 2>/dev/null | head

# ---- prompts: fresh random words, ~4 chars a token, a different seed per conversation -----------------------
prompt() { "$PYTHON" - "$1" "$2" <<'PY'
import random, sys
rng = random.Random(f"p124x-{sys.argv[2]}")
words = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa "
         "quebec romeo sierra tango uniform victor whiskey xray yankee zulu analysis bucket canyon engine floor "
         "gamma hinge input junction latent metric needle oracle pixel query radio sector token unity vector "
         "window xenon yield zenith memory swap resident park window tier cache margin pool capture").split()
out, n = [], 0
while n < int(sys.argv[1]):
    w = rng.choice(words)
    out.append(w)
    n += len(w) + 1
print(f"P124x pressure probe {sys.argv[2]}: " + " ".join(out))
PY
}
prompt "$((TOKENS_A * 4))" A > "$DIR/prompt_A.txt" || fail "prompt A"
prompt "$((TOKENS_B * 4))" B > "$DIR/prompt_B.txt" || fail "prompt B"
prompt "$((TOKENS_C * 4))" C > "$DIR/prompt_C.txt" || fail "prompt C"

# ---- the sampler: /proc/meminfo, /proc/vmstat and the card, every SAMPLE_S s, until the run ends -------------
"$PYTHON" - "$CSV" "$SAMPLE_S" "$DIR/stop" <<'PY' >"$DIR/sampler.log" 2>&1 &
import csv, glob, json, os, re, shutil, subprocess, sys, time
csv_path, sample_s, stop = sys.argv[1:4]
def swap_and_avail():                       # /proc/meminfo is in kB
    kv = {}
    for line in open("/proc/meminfo"):
        k, _, rest = line.partition(":")
        kv[k] = int(rest.split()[0])
    return kv.get("MemAvailable"), max(0, kv.get("SwapTotal", 0) - kv.get("SwapFree", 0))
def pswpout_kib():                          # pages since boot -> KiB
    try:
        for line in open("/proc/vmstat"):
            k, _, v = line.partition(" ")
            if k == "pswpout":
                return int(v) * (os.sysconf("SC_PAGE_SIZE") // 1024)
    except Exception:
        pass
    return None
def read_int(path):
    try:
        return int(open(path).read().split()[0])
    except Exception:
        return None
def gtt_used_mib():                         # amdgpu's GTT in use, every card (TTM's limit is global)
    tot, any_ = 0, False
    for f in glob.glob("/sys/class/drm/card[0-9]*/device/mem_info_gtt_used"):
        if "-" in f.split("/")[4]:
            continue
        v = read_int(f)
        if v is not None:
            tot, any_ = tot + v, True
    return tot >> 20 if any_ else None
def tool_path(name):
    p = shutil.which(name)
    if p:
        return p
    for c in sorted(glob.glob(f"/opt/rocm*/bin/{name}"), reverse=True):
        if os.access(c, os.X_OK):
            return c
    return None
def walk(o):
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from walk(v)
def mib_of(v):                              # amd-smi: {"value": 16304, "unit": "MB"} or "16304 MB"
    unit = "MB"
    if isinstance(v, dict):
        unit, v = str(v.get("unit", "MB")), v.get("value")
    m = re.match(r"\s*([0-9.]+)\s*([A-Za-z]*)", str(v))
    if not m:
        return None
    n, u = float(m.group(1)), (m.group(2) or unit).upper()
    scale = {"B": 1 / 1048576, "KB": 1 / 1024, "KIB": 1 / 1024, "MB": 1, "MIB": 1, "GB": 1024, "GIB": 1024}
    return n * scale.get(u, 1)
def sysfs_reader():
    best = None
    for t in glob.glob("/sys/class/drm/card[0-9]*/device/mem_info_vram_total"):
        if "-" in t.split("/")[4]:
            continue
        total = read_int(t)
        u = t.replace("vram_total", "vram_used")
        if total and read_int(u) is not None and (best is None or total > best[0]):
            best = (total, u)
    if not best:
        return None
    total, u = best
    return lambda: (total - (read_int(u) or 0)) >> 20 if read_int(u) is not None else None
def amdsmi_reader():
    exe = tool_path("amd-smi")
    if not exe:
        return None
    def read():
        out = subprocess.run([exe, "metric", "--mem-usage", "--json"], capture_output=True, text=True, timeout=15).stdout
        best = None
        for d in walk(json.loads(out)):
            if "total_vram" in d and ("used_vram" in d or "free_vram" in d):
                t = mib_of(d["total_vram"])
                f = mib_of(d["free_vram"]) if "free_vram" in d else t - mib_of(d["used_vram"])
                if t and (best is None or t > best[0]):
                    best = (t, f)
        return int(best[1]) if best else None
    return read
def rocmsmi_reader():
    exe = tool_path("rocm-smi")
    if not exe:
        return None
    def read():
        out = subprocess.run([exe, "--showmeminfo", "vram", "--json"], capture_output=True, text=True, timeout=15).stdout
        best = None
        for card in json.loads(out).values():
            if not isinstance(card, dict):
                continue
            t = next((int(v) for k, v in card.items() if "Total Memory (B)" in k and "Used" not in k), None)
            u = next((int(v) for k, v in card.items() if "Total Used Memory (B)" in k), None)
            if t and u is not None and (best is None or t > best[0]):
                best = (t, u)
        return (best[0] - best[1]) >> 20 if best else None
    return read
def nvsmi_reader():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    def read():
        out = subprocess.run([exe, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15).stdout
        vals = [int(x) for x in re.findall(r"\d+", out)]
        return min(vals) if vals else None
    return read
vram_name, vram = "none", None
for name, make in (("amdgpu sysfs", sysfs_reader), ("amd-smi", amdsmi_reader), ("rocm-smi", rocmsmi_reader),
                   ("nvidia-smi", nvsmi_reader)):
    try:
        r = make()
        if r is not None and r() is not None:     # the first reader that ANSWERS, not the first that exists
            vram_name, vram = name, r
            break
    except Exception as e:
        print(f"VRAM reader {name}: {e}", flush=True)
print(f"VRAM reader: {vram_name}", flush=True)
def vram_free_mib():
    try:
        return vram() if vram else None
    except Exception:
        return None
t_end = time.time() + 24 * 3600            # the run stops the loop by writing the stop file
with open(csv_path, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["epoch", "mem_available_kib", "swap_used_kib", "vram_free_mib", "pswpout_kib", "gtt_used_mib"])
    while not os.path.exists(stop) and time.time() < t_end:
        avail, swap = swap_and_avail()
        w.writerow([int(time.time()), avail, swap, vram_free_mib(), pswpout_kib(), gtt_used_mib()])
        fh.flush()
        time.sleep(float(sample_s))
PY
SAMPLER=$!

# ---- the load: three conversations reading ~100K/175K/250K, then follow-up turns to the deadline ------------
run_conv() {   # run_conv <name> <prompt-file> : one conversation until $DIR/stop appears; rc 0 = clean
    "$PYTHON" - "$1" "$2" "$MODEL" "$PORT" "$DIR/stop" "$DIR/conv_$1.log" <<'PY'
import json, os, sys, urllib.request
name, pf, model, port, stop, logf = sys.argv[1:7]
msgs = [{"role": "user", "content": open(pf).read()}]
turn = 0
def ask():
    body = {"model": model, "temperature": 0, "max_tokens": 160, "messages": msgs}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as r:
        d = json.load(r)
    return d["choices"][0]["message"]["content"], d.get("usage", {})
try:
    while not os.path.exists(stop):
        text, usage = ask()
        turn += 1
        msgs += [{"role": "assistant", "content": text},
                 {"role": "user", "content": f"Follow-up {turn}: say OK and one sentence about the brief."}]
        with open(logf, "a") as lg:
            lg.write(f"turn {turn}: prompt={usage.get('prompt_tokens')} completion={usage.get('completion_tokens')}\n")
    with open(logf, "a") as lg:
        lg.write(f"done: {turn} turns\n")
except Exception as e:      # an answer that died mid-run: the watchdog verdict below decides
    with open(logf, "a") as lg:
        lg.write(f"died: {e}\n")
    sys.exit(1)
PY
}
conv() {   # conv <name> <prompt-file>: start it and remember its pid
    run_conv "$1" "$2" &
    echo "$!" > "$DIR/conv_$1.pid"
}
echo "== load: three conversations (~${TOKENS_A}/${TOKENS_B}/${TOKENS_C} tokens), ${DURATION}s, samples every ${SAMPLE_S}s =="
for _ in $(seq 1 30); do [ -s "$CSV" ] && [ "$(wc -l < "$CSV")" -ge 2 ] && break; sleep 1; done
BASE_SWAP=$(awk -F, 'NR==2 {gsub(/\r/, "", $3); print $3}' "$CSV")   # the sampler's first data row (csv.writer:
                                                                     # comma-separated, CRLF line ends)
[ -n "$BASE_SWAP" ] || fail "the sampler wrote no rows (see $DIR/sampler.log)"
grep -m1 "^VRAM reader:" "$DIR/sampler.log"
conv A "$DIR/prompt_A.txt"
conv B "$DIR/prompt_B.txt"
conv C "$DIR/prompt_C.txt"

END=$(( $(date +%s) + DURATION ))
while [ "$(date +%s)" -lt "$END" ]; do
    kill -0 "$(cat "$DIR/serve.pid")" 2>/dev/null || fail "the server died during the load; see $SERVE_LOG"
    grep -q "the engine had stopped" "$SERVE_LOG" && fail "abort: the engine had stopped during the load (the plan's no-abort line)"
    sleep 5
done
: > "$DIR/stop"
wait "$(cat "$DIR/conv_A.pid")" 2>/dev/null; RA=$?
wait "$(cat "$DIR/conv_B.pid")" 2>/dev/null; RB=$?
wait "$(cat "$DIR/conv_C.pid")" 2>/dev/null; RC=$?
[ "$SAMPLER" ] && wait "$SAMPLER" 2>/dev/null

# ---- the verdict: no abort, VRAM never under the floor, no swap growth ---------------------------------------
grep -q "the engine had stopped" "$SERVE_LOG" && fail "abort: the engine had stopped during the load"
grep -E "timed out at layer|released and the GPU finished" "$SERVE_LOG" "$ELOG" 2>/dev/null | head -4
RSS=$({ ps -C saguaro-qfn -o rss= 2>/dev/null; } | awk '{s += $1} END {print int(s / 1024)}')
echo "== verdict =="
echo "conversations ended rc $RA/$RB/$RC (0 = every turn answered to the deadline); engine RSS now: ${RSS:-?} MiB"
echo "pressure/release lines the engine said (P124x rule c):"
grep -E "already in swap|pooled park buffers|resident budget" "$SERVE_LOG" "$ELOG" 2>/dev/null | tail -8
echo "host pressure lines (rocm-pressure-swap: swap-out / TTM presses the host, the give order runs):"
grep -cE "mem\.pressure_host_enter" "$ELOG" 2>/dev/null | sed 's/^/  pressure_host_enter: /'
grep -E "mem\.pressure_host_enter|mem\.host_give|mem\.pressure_host_exit|sched\.resume\{cause=memory" "$ELOG" 2>/dev/null | tail -12
"$PYTHON" - "$CSV" "$BASE_SWAP" "$VRAM_FLOOR_MIB" "$SWAP_GROW_MIB" "$ALLOW_NO_VRAM" <<'PY' || fail "the samples.csv verdict came out FAIL (above)"
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
base = int(sys.argv[2]); floor = int(sys.argv[3]); grow = int(sys.argv[4]); allow_no_vram = sys.argv[5] == "1"
if not rows:
    print("FAIL: the sampler wrote no rows"); sys.exit(1)
vmins = [int(r["vram_free_mib"]) for r in rows if r["vram_free_mib"] not in ("", "None")]
smax = max(int(r["swap_used_kib"]) for r in rows)
amax = min(int(r["mem_available_kib"]) for r in rows if r["mem_available_kib"])
print(f"samples: {len(rows)}, swap used max {(smax - 0) >> 10} MiB (baseline {base >> 10} MiB, growth budget {grow} MiB), "
      f"MemAvailable min {amax >> 10} MiB" + (f", VRAM free min {min(vmins)} MiB (floor {floor})" if vmins else ", no VRAM samples"))
outs = [int(r["pswpout_kib"]) for r in rows if r.get("pswpout_kib") not in (None, "", "None")]
if len(outs) >= 2:
    print(f"swap-out during the run (pswpout): {(outs[-1] - outs[0]) >> 10} MiB")
gtts = [int(r["gtt_used_mib"]) for r in rows if r.get("gtt_used_mib") not in (None, "", "None")]
if gtts:
    print(f"amdgpu GTT in use (all cards): min {min(gtts)} MiB, max {max(gtts)} MiB")
bad = []
if not vmins and not allow_no_vram:
    bad.append("no VRAM samples (no reader answered - see sampler.log; ALLOW_NO_VRAM=1 accepts it)")
if vmins and min(vmins) < floor:
    bad.append(f"VRAM fell to {min(vmins)} MiB, under the {floor} MiB floor")
if (smax - base) > grow * 1024:
    bad.append(f"swap grew {((smax - base) >> 10)} MiB past its baseline (over the {grow} MiB line)")
if bad:
    print("FAIL: " + "; ".join(bad)); sys.exit(1)
print("PASS: no abort, VRAM never under the floor, no swap growth")
PY

echo "artifacts under $DIR (serve.log, engine.log, samples.csv, conv_*.log); the engine stopped with the server; the step's own session saves go with the step (PLAN-g4-pressure-cleanup - --keep-work kept them)."
