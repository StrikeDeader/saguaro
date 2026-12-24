#!/usr/bin/env bash
# tools/card_tests/ds4_w4a8_kl.py's twin - the card run behind SAGUARO_DS4_MXFP4_WMMA_FP8 (upstream #1243).
#
# What is being decided: upstream #1243 sends the DeepSeek MXFP4 prompt experts on RDNA4 through the FP8 matrix
# cores with BF16 inputs and power-of-two E8M0 activation scales, and upstream made that the DEFAULT on
# gfx1200 / gfx1201.  Its own numbers moved 2.81% of the gate / up FP8 codes and 1.73% of the SwiGLU ones and its
# author writes that the screen he ran does not establish a quality or throughput gain, so we took the code and
# left it OFF (docs/SETTINGS.md's row, docs/UPSTREAM.md section 6: an upstream change that moves answers is
# opt-in until a KL run clears it).  The one number that clears it is a KL run of the quant we actually run on
# the 9070 XT - which is this script.
#
# The run, once per arm (in the style of park_beside.sh and lost_read.sh): a TEST COPY of the DeepSeek config on
# PORT (default 8091) with its own --session-dir, its own engine log and its api_key dropped - the install's
# config, log and sessions are only read, everything written lands under --out.  The arms differ by ONE key in
# the test copy's env, SAGUARO_DS4_MXFP4_WMMA_FP8, written explicitly so an arm never depends on the box's env:
#   off   0        today's FP16 matrix path (the reference arm; also what ships)
#   on    ON_MODE  the FP8 path: ON_MODE=2 (the default) is the BF16-input E8M0 one upstream made its default,
#                  ON_MODE=1 the older amax/448 FP8 one - see the switch's row in docs/SETTINGS.md for the modes
#   floor 0        the SAME bodies answered a second time from a second load with the switch off: the machine's own
#                  run-to-run KL, which is the only thing a KL means anything against
# Per arm: (R) one fresh TOKENS-token prompt read through once, answered with 8 tokens - the engine's own
# "prompt N tokens = R reused + M read in X ms (Y tok/s)" line is that arm's read speed; (K) the same PROMPTS
# bodies, each its own conversation, temperature 0 with logprobs and top_logprobs=TOP, answered once - the bodies
# are built ONCE (measured with /tokenize through tools/card_tests/park_build.py) and the very same files go to
# every arm, so both arms read the same tokens.
#
# Then the helper (tools/card_tests/ds4_w4a8_kl.py) prints, for both arms: the read ms and tok/s and their ratio,
# the top-1 agreement of the sampled tokens, the KL of the top-k rows over the positions whose context still
# agrees (up to and including the first token the arms sample differently), the mean |dlogprob| of the tokens both
# rows show, and where the two arms first part.  PASS = the off-vs-on mean KL within BAR_RATIO (default 1.5,
# docs/DIVERGENCE.md's bar) times the off-vs-floor KL, which needs ARMS to include floor; with the default two
# arms it prints the numbers and says CHECK, because a KL without a floor is a number without a meaning.  Nothing
# gates on speed - the +13% prefill figure upstream quotes is a fork's mode-1 prototype, so the script only
# measures and prints it.
#
#   CFG=saguaro-deepseek-<quant>-hip.json ./tools/card_tests/ds4_w4a8_kl.sh
#   ARMS="off floor on" TOKENS=20000 PROMPTS="512 4096" ./tools/card_tests/ds4_w4a8_kl.sh --out scratch/kl-1
#   ON_MODE=1 ARMS="off on floor" ...   # mode 1 (amax/448) against the same floor, to compare the two FP8 modes
#
# The config must run the DeepSeek engine (the switch is ds4's); any other engine is refused politely.
# SAGUARO_TEST_EXE= runs a built engine instead of the installed one.  Needs the model set up, curl, a python
# (the install's .venv when present) and a loaded card: two or three model loads, no benchmarks, nothing
# destructive.  The parsing and the verdict are unit-tested without a GPU by
# tools/card_tests/test_ds4_w4a8_kl.py.
#
# Note on sizes: park_build.py caps a body at max_model_len - 16 - 40 tokens (its own reply allowance), so keep
# ANSWER under ~50 on a config with a tight max_context; a request that still does not fit is answered with the
# server's 400 body, which the helper prints.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
OUT=scratch/ds4-w4a8-kl
while [ $# -gt 0 ]; do
    case "$1" in
        --out) OUT=${2:?--out wants a folder}; shift 2 ;;
        *) echo "unknown argument: $1 (see the header)"; exit 1 ;;
    esac
done
case "$OUT" in ""|.|..) echo "--out wants a dedicated folder, not '$OUT'"; exit 1 ;; esac
PORT=${PORT:-8091}
TOKENS=${TOKENS:-20000}               # the prompt-read arm: one fresh read of about this many tokens
PROMPTS=${PROMPTS:-"512 4096"}        # the KL prompts, one conversation each, at these token sizes
ARMS=${ARMS:-"off on"}                # off / on / floor (and mode1 with MODE1=1), in that order; off first
ANSWER=${ANSWER:-32}                  # the KL answers' reply cap (see the size note above)
TOP=${TOP:-20}                        # top_logprobs a token: serve/server.py's TOP_LOGPROBS_MAX
BAR_RATIO=${BAR_RATIO:-1.5}           # PASS: the off-vs-on KL below BAR_RATIO times the off-vs-floor one
ON_MODE=${ON_MODE:-2}                 # the value the "on" arm pins: 2 = BF16 + E8M0, 1 = amax/448 FP8
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
HELPER="$(dirname "$0")/ds4_w4a8_kl.py"
SWITCH=SAGUARO_DS4_MXFP4_WMMA_FP8
. "$(dirname "$0")/health.sh"         # readiness: ready / loading / failed (PLAN-p124t2)
WORK=$OUT
CFG_SRC=${CFG:-$(ls -t saguaro-*.json 2>/dev/null | grep -v -e '\.conv-sessions\.json$' -e '\.shared-settings\.json$' -e '\.turbo\.json$' -e 'saguaro-bench\.json$' | head -1 || true)}   # (the sidecars beside a config are not configs: tools/config_names.py's name rules)
[ -n "$CFG_SRC" ] || { echo "no saguaro-<model>.json here: set the model up first, or point CFG= at the DeepSeek config (see the header)"; exit 1; }
[ -f "$CFG_SRC" ] || { echo "CFG=$CFG_SRC is not a file"; exit 1; }

ENGINE=$("$PY" - "$CFG_SRC" <<'PYEOF'
import json, sys
from pathlib import Path
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
exe = Path(str(cfg.get("exe") or "")).name.lower().replace(".exe", "")
print("ds4" if "ds4" in exe else "other")
PYEOF
)
[ "$ENGINE" = ds4 ] || { echo "This test measures SAGUARO_DS4_MXFP4_WMMA_FP8, the DeepSeek MXFP4 prompt kernels.";
         echo "$CFG_SRC runs a different engine, which has no such path to measure - declining politely.";
         exit 1; }

rm -rf "$WORK"; mkdir -p "$WORK"
SRV_PID=""
STARTED=0

port_pids() {   # whatever still holds the port (a previous run's engine child outlived its launcher)
    ss -ltnp 2>/dev/null | grep ":$PORT " | grep -oE "pid=[0-9]+" | cut -d= -f2
    lsof -nP -t -i "TCP:$PORT" -s TCP:LISTEN 2>/dev/null
    true
}

cleanup() {   # on exit the port is ours again: kill the server and whatever still holds it (its engine child)
    [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null
    for p in $(port_pids); do kill "$p" 2>/dev/null; done
    true
}
card_hold_take "ds4_w4a8_kl.sh" "card test ds4_w4a8_kl.sh"   # (PLAN card-hold: production stays off the cards)
trap cleanup EXIT

say() { printf '\n== %s\n' "$*"; }
fail() { echo "FAIL: $*" >&2
         [ -n "${SRV_LOG:-}" ] && { echo "--- last of $SRV_LOG ---"; tail -40 "$SRV_LOG" 2>/dev/null; }
         cleanup; exit 1; }
bytes_now() { wc -c < "$1" 2>/dev/null | tr -d ' '; }
settle_read() {   # until the engine log holds a read line after byte offset $1 (and has been quiet 1 s), 60 s most
    for _ in $(seq 1 120); do
        if tail -c +"$(( $1 + 1 ))" "$2" 2>/dev/null | grep -qE "read in [0-9]+ ms \("; then
            a=$(bytes_now "$2"); sleep 1; [ "$(bytes_now "$2")" = "$a" ] && return 0
        else sleep 0.5; fi
    done
}
port_free() {   # the port idle again, killing a wedged holder between arms rather than only waiting for it
    for _ in $(seq 1 60); do [ -z "$(port_pids)" ] && return 0; sleep 1; done
    [ "$STARTED" = 1 ] || return 1              # (never a server we did not start: wait, then refuse)
    for p in $(port_pids); do kill -9 "$p" 2>/dev/null; done   # (a wedged holder of OUR arm's port)
    for _ in $(seq 1 30); do [ -z "$(port_pids)" ] && return 0; sleep 1; done
    [ -z "$(port_pids)" ]
}

arm_value() { case "$1" in
        off|floor) echo 0 ;;
        on)  echo "$ON_MODE" ;;
        *) return 1 ;;
    esac; }

start_copy() {   # $1 arm: a test copy on the port, its own sessions and log, the switch pinned to the arm's value
    local A=$1 V
    V=$(arm_value "$A") || { echo "ARMS takes off / on / floor, not '$A'"; exit 1; }
    ELOG=$WORK/$A/engine.log; SRV_LOG=$WORK/$A/server.log
    mkdir -p "$WORK/$A/sessions"
    "$PY" - "$CFG_SRC" "$WORK/$A/config.json" "$PORT" "$WORK/$A/sessions" "$ELOG" "$SWITCH" "$V" <<'PYEOF'
import json, os, sys
src, dst, port, sess, log, key, val = sys.argv[1:8]
cfg = json.load(open(src, encoding="utf-8"))
args = list(cfg.get("args") or [])
if "--session-dir" in args:                          # the test copy keeps its conversations to itself
    i = args.index("--session-dir"); args[i + 1] = sess
else:
    env = cfg.setdefault("env", {})                  # (DS4 names it in the env: *_SLOT_DIR)
    slot = [k for k in env if k.endswith("_SLOT_DIR")]
    for k in slot:
        env[k] = sess
    if not slot:
        args += ["--session-dir", sess]
cfg["args"] = args
cfg["port"] = int(port)
cfg.pop("api_key", None)                             # (a test copy: no key, the readiness poll and asks send none)
cfg["log"] = log                                     # the engine's stderr: the read line is read from here
if os.environ.get("SAGUARO_TEST_EXE"):               # a built engine, to test a candidate build
    cfg["exe"] = os.environ["SAGUARO_TEST_EXE"]
cfg.setdefault("env", {})[key] = val                 # the ONLY difference between the arms, written explicitly
json.dump(cfg, open(dst, "w", encoding="utf-8"), indent=1)
print(f"test config {dst}: port {port}, sessions {sess}, log {log}, {key}={val}")
PYEOF
    port_free || fail "port $PORT is still held by $(port_pids | tr '\n' ' ') - stop the server on it first"
    say "arm $A: $SWITCH=$V, starting the test copy on port $PORT (the model loads - watch $SRV_LOG)"
    "$PY" saguaro.py --config "$WORK/$A/config.json" --port "$PORT" > "$SRV_LOG" 2>&1 &
    SRV_PID=$!
    STARTED=1
    for _ in $(seq 1 240); do
        case "$(health_status "$PORT")" in
            ready) return 0 ;;
            failed) fail "arm $A: the model failed to load - /health says so" ;;
        esac
        kill -0 "$SRV_PID" 2>/dev/null || fail "arm $A: the server died while loading"
        sleep 5
    done
    fail "arm $A: the API did not come up in 20 min"
}

stop_copy() {   # the engine's last stderr lines are evidence too, so wait for them before reading the log
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
    SRV_PID=""
    sleep 2
}

build_bodies() {   # once for every arm: the same files everywhere, so the arms read the same tokens
    [ -f "$WORK/read.body" ] && return 0
    say "building the request bodies (measured with /tokenize on port $PORT)"
    "$PY" "$HELPER" body --port "$PORT" --out "$WORK/read.body" --size "$TOKENS" --seed w4a8-read-$PORT \
        --question "Reply with the word OK." --max-tokens 8 --logprobs 0 || fail "the read body"
    i=0
    for size in $PROMPTS; do
        i=$((i + 1))
        "$PY" "$HELPER" body --port "$PORT" --out "$WORK/ask$i.body" --size "$size" --seed "w4a8-p$i-$PORT" \
            --question "Summarise the reference in two sentences." --max-tokens "$ANSWER" --top "$TOP" \
            || fail "the KL body $i ($size tokens)"
    done
}

ask() {   # $1: does the answer need logprobs (1 for the KL prompts, 0 for the plain read), $2 body, $3 out
    "$PY" "$HELPER" ask --port "$PORT" --body "$2" --out "$3" --expect-logprobs "$1"
}

run_arm() {   # $1 arm: one load, its fresh read, its answers
    local A=$1 i=0
    start_copy "$A"
    build_bodies
    local MARK_R; MARK_R=$(bytes_now "$ELOG")
    say "arm $A: phase R, a fresh ~$TOKENS-token prompt read once"
    ask 0 "$WORK/read.body" "$WORK/$A/read.answer" || fail "arm $A: the read request failed (too big for this config?)"
    settle_read "$MARK_R" "$ELOG"
    "$PY" "$HELPER" readms --log "$ELOG" --start "$MARK_R" --out "$WORK/$A.read" \
        || fail "arm $A: no engine read line for the fresh prompt (the request reused instead of reading?)"
    say "arm $A: phase K, the same bodies answered with logprobs (top $TOP)"
    for size in $PROMPTS; do
        i=$((i + 1))
        ask 1 "$WORK/ask$i.body" "$WORK/$A/ask$i.answer" || fail "arm $A: the KL request $i failed"
    done
    stop_copy
}

for ARM in $ARMS; do
    arm_value "$ARM" >/dev/null || { echo "ARMS takes off / on / floor, not '$ARM'"; exit 1; }
    run_arm "$ARM"
done

say "comparing the arms"
N=$(echo "$PROMPTS" | wc -w)
ON=""
FLOOR=""
for A in $ARMS; do
    case "$A" in
        off) ;;
        floor) FLOOR=$A ;;
        *) if [ -z "$ON" ]; then ON=$A; fi ;;
    esac
done
[ "$ON" ] || fail "the arms must name the on arm beside off (ARMS=\"off on\")"
PAIR=""
ON_LIST=""
FLOOR_LIST=""
for i in $(seq 1 "$N"); do
    PAIR="$PAIR $WORK/off/ask$i.answer"
    ON_LIST="$ON_LIST $WORK/$ON/ask$i.answer"
    if [ -n "$FLOOR" ]; then FLOOR_LIST="$FLOOR_LIST $WORK/$FLOOR/ask$i.answer"; fi
done
"$PY" "$HELPER" kl --a $PAIR --b $ON_LIST --out "$WORK/kl-$ON" || fail "the off-vs-$ON comparison"
FLOOR_KL=""
if [ -n "$FLOOR" ]; then
    "$PY" "$HELPER" kl --a $PAIR --b $FLOOR_LIST --out "$WORK/kl-floor" || fail "the off-vs-floor comparison"
    FLOOR_KL="$WORK/kl-floor"
fi
say "the verdict ($CFG_SRC, TOKENS=$TOKENS, PROMPTS=\"$PROMPTS\", ANSWER=$ANSWER, TOP=$TOP, arms: $ARMS)"
RC=0
if [ -n "$FLOOR_KL" ]; then
    "$PY" "$HELPER" verdict --kl "$WORK/kl-$ON" --floor "$FLOOR_KL" \
        --read-off "$WORK/off.read" --read-on "$WORK/$ON.read" --bar-ratio "$BAR_RATIO" || RC=$?
else
    "$PY" "$HELPER" verdict --kl "$WORK/kl-$ON" \
        --read-off "$WORK/off.read" --read-on "$WORK/$ON.read" --bar-ratio "$BAR_RATIO" || RC=$?
fi
echo "everything is under $WORK (per arm: config.json, engine.log, server.log, read.answer, askN.answer and"
echo "ARM.read; the comparisons in $WORK/kl-$ON${FLOOR_KL:+ and $WORK/kl-floor}); the test copy is stopped."
echo "Only a PASS puts $SWITCH=$ON_MODE into the AMD config; a CHECK means re-running with ARMS=\"off floor on\"."
exit $RC
