#!/usr/bin/env bash
# tools/card_tests/amd_ds4mm3_rerun.sh - A2's rerun script for the manager: the DeepSeek-V4.1-Flash and
# MiniMax-M3.1-Flash figures of ref/REPORT-amd-ds4-mm3.md (2026-11-23, RX 9070 XT + 91 GB) on THIS box, one
# AMD GPU, the numbers of the landed switches (SAGUARO_MM3_RAM_HEADROOM_GB / POOL_REGISTER / FILE_EVICT /
# DIRECT / FILE_READERS at their AMD defaults, the setup's --ssd-cache auto for DeepSeek) re-measured.
#
# The run, one arm per engine (in the style of park.sh): a TEST COPY of the newest saguaro-ds4*.json and of
# the newest saguaro-mm3*.json (or CFG_DS4= / CFG_MM3=), each on its own port (8091 / 8092), its own
# --session-dir (or *_SLOT_DIR) and its own logs under --out - the install's config, log and sessions are
# only read.  The two never load together: on a 16 GB card the dense part alone wants most of the VRAM, so
# the arms run one after the other, each a fresh load, on the same GPU.  Per arm, for each of the prompt
# sizes 2048 8192 32768 (SIZES=): park_build.py builds the prompt MEASURED (the server's own /tokenize), it
# is asked for a DECODE (128) token streamed answer, and the client times the read (send to first token)
# and the answer (first to last token).  Before the arm, after the load, and after every step the script
# records the engine's RSS and VmSwap (/proc), the system's swap in use (/proc/meminfo) and the VRAM in use
# (rocm-smi --showmeminfo vram).  A size that does not fit the server's context (MiniMax at 16K on a 16 GB
# card) is SKIPPED with the context said, not sent.
#
# The engine kind comes from the config's exe (saguaro-ds4 / maya-ds4 -> ds4, saguaro-mm3 / maya-mm3 -> mm3);
# any other engine is refused politely.  SAGUARO_TEST_EXE= runs a built engine in both arms instead of the
# installed one.  On exit whatever still holds a port is killed (the engine child outlives its launcher).
#
# Compare against the 11-23 table (that box: Ryzen 7 9800X3D, 91 GB, PCIe 5 SSD, the models on a 9100 PRO;
# the numbers carry their date and build there - the manager reruns here and updates the docs):
#   ds4 (GSQ-RCO IQ2_XS, --ssd-cache auto, 64K): 2K 118 / 8K 210 / 32K 200 tok/s read, 13.2/12.4/13.1 decode
#   mm3 (Maya-S, AMD defaults, 16K): 2K 45 / 8K 45 tok/s read, 4.07/4.12 decode; 16K 44 / 4.03
#
#   ./tools/card_tests/amd_ds4mm3_rerun.sh                      # both arms, ports 8091 + 8092, 2K/8K/32K
#   ARMS=ds4 ./tools/card_tests/amd_ds4mm3_rerun.sh --out scratch/amd-rerun-1
#   CFG_MM3=saguaro-mm3-hip.json SIZES="2048 8192" ./tools/card_tests/amd_ds4mm3_rerun.sh
#   SAGUARO_TEST_EXE=build-hip/maya-mm3/saguaro-mm3 ...         # a candidate engine
#
# Needs: both models set up on this AMD PC (their saguaro-*.json), curl + a python (the install's .venv when
# present), rocm-smi on PATH for the VRAM column (the run goes on without it).
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
OUT=scratch/amd-ds4mm3-card
while [ $# -gt 0 ]; do
    case "$1" in
        --out) OUT=${2:?--out wants a folder}; shift 2 ;;
        *) echo "unknown argument: $1 (see the header)"; exit 1 ;;
    esac
done
case "$OUT" in ""|.|..) echo "--out wants a dedicated folder, not '$OUT'"; exit 1 ;; esac
ARMS=${ARMS:-"ds4 mm3"}
SIZES=${SIZES:-"2048 8192 32768"}    # the plan's 2K / 8K / 32K reads
DECODE=${DECODE:-128}                # tokens of streamed answer per step
DS4_PORT=${DS4_PORT:-8091}
MM3_PORT=${MM3_PORT:-8092}
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
. "$(dirname "$0")/health.sh"        # readiness: ready / loading / failed (PLAN-p124t2)

port_pids() {   # whatever still holds the port (a previous run's engine child outlived its launcher)
    ss -ltnp 2>/dev/null | grep ":$PORT " | grep -oE "pid=[0-9]+" | cut -d= -f2
    lsof -nP -t -i "TCP:$PORT" -s TCP:LISTEN 2>/dev/null
    true
}

SRV_PID=""
cleanup() {
    [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null
    for p in $(port_pids); do kill "$p" 2>/dev/null; done
    true
}
trap cleanup EXIT

say() { printf '\n== %s\n' "$*"; }

# metrics: one line "RSS_GB VmSwap_GB SwapUsed_GB VRAM_GB" for a pid ("-" where a value is not there)
metrics() {   # $1 = engine pid (may be empty)
    "$PY" - "${1:-}" <<'PYEOF'
import re, sys
pid = sys.argv[1]
rss = swap = None
if pid:
    try:
        txt = open(f"/proc/{pid}/status", encoding="utf-8").read()
        rss = float(re.search(r"VmRSS:\s+(\d+) kB", txt).group(1)) / 1048576
        swap = float(re.search(r"VmSwap:\s+(\d+) kB", txt).group(1)) / 1048576
    except (OSError, AttributeError, ValueError):
        pass
sw = None
try:
    mi = dict(re.findall(r"^(\w+):\s+(\d+) kB", open("/proc/meminfo", encoding="utf-8").read(), re.M))
    sw = (int(mi["SwapTotal"]) - int(mi["SwapFree"])) / 1048576
except (OSError, KeyError, ValueError):
    pass
vram = None
try:
    import subprocess
    out = subprocess.run(["rocm-smi", "--showmeminfo", "vram"], capture_output=True, text=True, timeout=10).stdout
    used = [int(x) for x in re.findall(r"VRAM Total Used Memory \(B\):\s*(\d+)", out)]
    if used:
        vram = sum(used) / 2**30
except (OSError, subprocess.SubprocessError, ValueError):
    pass
print(" ".join("-" if v is None else f"{v:.2f}" for v in (rss, swap, sw, vram)))
PYEOF
}

# the engine's pid: the server's (or a grandchild's) child running the engine binary
engine_pid() {   # $1 = server pid, $2 = engine kind (ds4|mm3)
    "$PY" - "$1" "$2" <<'PYEOF'
import os, sys
srv, kind = int(sys.argv[1]), sys.argv[2]
kids = {}
for p in os.listdir("/proc"):
    if not p.isdigit():
        continue
    try:
        stat = open(f"/proc/{p}/stat", encoding="utf-8", errors="replace").read()
        ppid = int(stat.rsplit(")", 1)[1].split()[1])
    except (OSError, IndexError, ValueError):
        continue
    kids.setdefault(ppid, []).append(int(p))
want = {"ds4": ("saguaro-ds4", "maya-ds4"), "mm3": ("saguaro-mm3", "maya-mm3")}[kind]
found = []
def walk(p):
    for c in kids.get(p, []):
        try:
            comm = open(f"/proc/{c}/comm", encoding="utf-8").read().strip()
        except OSError:
            comm = ""
        if any(comm.startswith(w) for w in want):
            found.append(c)
        walk(c)
walk(srv)
print(found[0] if found else "")
PYEOF
}

# the streamed request: the prompt measured by the server's /tokenize, the read timed to the first
# token and the answer to the last one; prints "PROMPT_TOK READ_TPS DECODE_TPS FIRST_S ANSWER_S CHUNKS"
run_step() {   # $1 = body file
    PORT=$PORT "$PY" - "$1" <<'PYEOF'
import json, os, sys, time, urllib.request, urllib.error
body = json.load(open(sys.argv[1], encoding="utf-8"))
port = os.environ["PORT"]
def toks(msgs):   # the prompt's real size: the server's own /tokenize on the messages (the same template)
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/tokenize",
                                     data=json.dumps({"messages": msgs}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return int(json.loads(r.read()).get("count") or 0)
    except (urllib.error.URLError, KeyError, TypeError, ValueError):
        return 0
ptok = toks(body.get("messages", []))
req_body = {**body, "stream": True}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=json.dumps(req_body, ensure_ascii=False).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time(); t1 = t2 = None; n = 0
try:
    with urllib.request.urlopen(req, timeout=7200) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                d = json.loads(payload)["choices"][0]["delta"].get("content")
            except (KeyError, IndexError, ValueError):
                continue
            if d:
                now = time.time()
                if t1 is None:
                    t1 = now
                t2 = now
                n += 1
except urllib.error.HTTPError as e:
    print(f"HTTP {e.code} {e.read().decode('utf-8', 'replace')[:200]}", file=sys.stderr)
    sys.exit(1)
if t1 is None:
    print("0 0 0 - - 0")
    sys.exit(1)
read_s = max(t1 - t0, 1e-9)
dec_s = max(t2 - t1, 1e-9) if n > 1 else float("nan")
rt = ptok / read_s if ptok else float("nan")
dt = (n - 1) / dec_s if n > 1 else float("nan")
print(f"{ptok} {rt:.1f} {dt:.1f} {t1 - t0:.1f} {t2 - t1:.1f} {n}")
PYEOF
}

max_ctx() {   # the server's context: /tokenize answers with its max_model_len
    curl -s -m 20 -H "Content-Type: application/json" -d '{"prompt": "x"}' \
        "http://127.0.0.1:$PORT/tokenize" | "$PY" -c 'import json,sys
try:
    print(json.load(sys.stdin).get("max_model_len") or "")
except (KeyError, ValueError):
    print("")'
}

run_arm() {   # $1 = engine kind (ds4|mm3)
    KIND=$1
    PORT=$( [ "$KIND" = ds4 ] && echo "$DS4_PORT" || echo "$MM3_PORT" )
    CFG_SRC=$([ "$KIND" = ds4 ] && echo "${CFG_DS4:-}" || echo "${CFG_MM3:-}")
    if [ -z "$CFG_SRC" ]; then
        CFG_SRC=$(ls -t saguaro-$KIND*.json 2>/dev/null | head -1 || true)
        [ -n "$CFG_SRC" ] || CFG_SRC=$(ls -t maya-$KIND*.json 2>/dev/null | head -1 || true)
    fi
    [ -n "$CFG_SRC" ] && [ -f "$CFG_SRC" ] || { say "no $KIND config found - skipping the $KIND arm (CFG_$([ "$KIND" = ds4 ] && echo DS4 || echo MM3)= points at one)"; return 0; }
    ENK=$("$PY" - "$CFG_SRC" <<'PYEOF'
import json, sys
exe = (json.load(open(sys.argv[1], encoding="utf-8")).get("exe") or "").replace("\\", "/").rsplit("/", 1)[-1]
print("ds4" if exe.startswith(("saguaro-ds4", "maya-ds4")) else "mm3" if exe.startswith(("saguaro-mm3", "maya-mm3")) else exe)
PYEOF
)
    [ "$ENK" = "$KIND" ] || { say "refused: $CFG_SRC runs $ENK, not $KIND (the arm's kind comes from its exe)"; return 0; }
    WORK=$OUT/$KIND; rm -rf "$WORK"; mkdir -p "$WORK/sessions"
    LOG=$WORK/engine.log; SRV=$WORK/server.log; CFG=$WORK/config.json
    say "the $KIND arm: test copy of $CFG_SRC on port $PORT (logs under $WORK)"
    "$PY" - "$CFG_SRC" "$CFG" "$PORT" "$WORK/sessions" "$LOG" <<'PYEOF'
import json, os, sys
src, dst, port, sess, log = sys.argv[1:6]
cfg = json.load(open(src, encoding="utf-8"))
args = [a for a in cfg.get("args", [])]
if "--session-dir" in args:
    i = args.index("--session-dir"); args[i + 1] = sess
else:
    _env = cfg.setdefault("env", {})            # (ds4 names its slot folder in the env: *_SLOT_DIR)
    _slot = [k for k in _env if k.endswith("_SLOT_DIR")]
    for _k in _slot:
        _env[_k] = sess
    if not _slot:
        args += ["--session-dir", sess]
cfg["args"] = args
cfg["port"] = int(port)
cfg.pop("api_key", None)
cfg["log"] = log
if os.environ.get("SAGUARO_TEST_EXE"):
    cfg["exe"] = os.environ["SAGUARO_TEST_EXE"]
json.dump(cfg, open(dst, "w", encoding="utf-8"), indent=1)
print(f"test config {dst}: port {port}, session dir {sess}, exe {cfg.get('exe')}")
PYEOF
    for _ in $(seq 1 60); do            # start only on a free port: a held one means the old engine is still in there
        [ -z "$(port_pids)" ] && break
        sleep 1
    done
    [ -z "$(port_pids)" ] || { echo "port $PORT is still held by $(port_pids | tr '\n' ' ') - stop the server on it first"; return 1; }
    say "starting the $KIND test copy (the model loads - watch $SRV)"
    "$PY" saguaro.py --config "$CFG" --port "$PORT" > "$SRV" 2>&1 &
    SRV_PID=$!
    for _ in $(seq 1 240); do
        case "$(health_status "$PORT")" in
            ready) break ;;
            failed) echo "the model failed to load - /health says so; the last 20 lines of $SRV:"; tail -n 20 "$SRV"; return 1 ;;
        esac
        kill -0 $SRV_PID 2>/dev/null || { echo "the server died while loading; the last 20 lines of $SRV:"; tail -n 20 "$SRV"; return 1; }
        sleep 5
    done
    [ "$(health_status "$PORT")" = ready ] || { echo "the API did not come up in 20 min; see $SRV"; return 1; }
    EPID=$(engine_pid "$SRV_PID" "$KIND")
    CTX=$(max_ctx)
    say "$KIND loaded (engine pid ${EPID:-unknown}, context ${CTX:-?}) - metrics after the load: RSS VmSwap SwapUsed VRAM: $(metrics "$EPID")"
    for N in $SIZES; do
        if [ -n "$CTX" ] && [ $((N + DECODE + 512)) -gt "$CTX" ]; then
            say "$KIND $N tokens: SKIP - the server's context is $CTX (16 GB cards cap MiniMax at 16K)"
            continue
        fi
        PORT=$PORT MAX_TOKENS=$DECODE "$PY" "$(dirname "$0")/park_build.py" "$WORK/s$N.json" "$N" \
            "sweep-$KIND-$N" "Summarise this reference in one short sentence."
        START=$(( $(wc -l < "$LOG" 2>/dev/null || echo 0) ))
        say "$KIND read $N tokens + $DECODE-token answer"
        RES=$(run_step "$WORK/s$N.json") || { echo "  the request failed - see $LOG"; continue; }
        read -r F_PTK F_RT F_DT F_FIRST F_ANS F_CH <<< "$RES"
        echo "  prompt $F_PTK tokens: read $F_RT tok/s (first token after $F_FIRST s), answer $F_DT tok/s ($F_CH chunks in $F_ANS s)"
        echo "  metrics after this step: RSS VmSwap SwapUsed VRAM: $(metrics "$EPID")"
        tail -n +$((START + 1)) "$LOG" | grep -E "request [0-9]+: prompt|DONE" | tail -4 | sed 's/^/  log: /' || true
    done
    say "done with the $KIND arm; stopping the test copy"
    kill $SRV_PID 2>/dev/null || true
    wait $SRV_PID 2>/dev/null || true
    SRV_PID=""
    for p in $(port_pids); do kill "$p" 2>/dev/null; done
    sleep 5    # let the card free before the next arm loads
}

rm -rf "$OUT"; mkdir -p "$OUT"
say "AMD DeepSeek + MiniMax rerun (plan a2): arms '$ARMS', sizes '$SIZES', $DECODE-token answers, out $OUT"
for KIND in $ARMS; do
    case "$KIND" in ds4|mm3) run_arm "$KIND" ;; *) echo "unknown arm '$KIND' (ds4, mm3)"; exit 1 ;; esac
done
say "all arms done - compare with the 11-23 figures in the header; the results live under $OUT"
