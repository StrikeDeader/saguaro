#!/usr/bin/env bash
# tools/card_tests/layer_pause.sh - P125j on the card: a STOP that catches a low prompt read mid-chunk
# pauses it between two LAYERS, so the normal request that cut it waits one layer pass, not a chunk - and
# the cut read still resumes with the engine's own reuse, reads every token of the prompt exactly once,
# and answers exactly what an uninterrupted read of the same prompt answers.
#
#   CFG=/path/to/<model>.json ./tools/card_tests/layer_pause.sh
#   ./tools/card_tests/layer_pause.sh --out scratch/layer-pause-2   # write under a different folder
#   ./tools/card_tests/layer_pause.sh --keep-work                   # the session saves stay (debugging)
#
# What it does: a test copy of the card model config on port 8092 with its OWN session dir, its OWN engine
# log and the api_key dropped (the readiness poll and the requests send none) - everything it writes lands
# under its --out folder (default scratch/layer-pause) and nothing of the live box's config, log or
# sessions is touched (its config is only read).  The test copy also PINS expert residency
# (PLAN-g4-pin-residency item 1: --adapt-every 0 --pcie-frac 0 --prefill 2048,
# SAGUARO_ELASTIC_SLOTS_GIVE=0 - on a card that does not hold every expert the adaptive tier / PCIe /
# elastic give-way move residency between requests and part greedy answers at near-ties, ref/REPORT.md),
# and keeps the config's expert profile under the --out folder (item 2: today --expert-profile-save
# writes the beta install's var/.../expert-profile.bin, a write into the install under test).
# SAGUARO_LAYER_PAUSE=1 and SAGUARO_PRIORITY_IDLE_S=0
# (P125j's defaults) are exported for the server it starts.  Then:
#   phase L: a fresh TOKENS-token prompt (60K by default; sized with the server's own tokenizer, POST
#            /api/tokens - the ~4 chars a token guess alone was ~20 % short: 48,061 for 60,000) asked at "low"
#            priority (temperature 0, 64 tokens); at CUTS random read positions INSIDE the read (between a
#            quarter of the prompt and two chunks before its end, ascending - a cut drawn past the last chunk
#            lands after the read finished and tests nothing) a short NORMAL request runs through and cuts the
#            read.  Per cut: the engine must
#            log "the read paused at chunk" (a between-LAYERS pause, not the old chunk-end stop), the server
#            line must name it ("inside chunk c at layer l"), the normal request's first token must land
#            within FIRST_TOKEN_S seconds (1 by default - the whole point of P125j), and the low read must
#            resume with the engine's own "prompt read continued: M of N tokens reused", M > 0.  This holds on
#            the BATCH lane too (P125m): with --batch the read runs on the engine's own reader thread ("read N
#            tokens on a thread of its own ... concurrent") and must pause there just the same - a config
#            printing that line while no 'prompt read paused' line ever comes is the rc124-cand3 card FAIL.
#            Over the
#            whole phase the engine's own per-leg figures must add up: the legs' read counts sum to the
#            prompt (nothing read twice) and the last leg ends at reused + read = the prompt.
#   phase C: the SAME prompt asked uninterrupted on a fresh engine (the server restarts with an empty
#            session dir): the control answer.
# REQUIRE_LAYER=0 drops the "between layers" requirement (the rest stands): a --batch engine that reads prompts
# INTO their slots (SAGUARO_SLOT_ADMIT, on by default since v1.3.6: "prompts are read into their slots") stops a
# cut read at its next CHUNK end and keeps it there (SPEC LIFE-5) - that path has no layer pause, so with it the
# between-layers check cannot pass (the script says so when it sees that line).  SLOT READS (G4 on mortar's
# Qwen4, b10): when the engine says that line at load and REQUIRE_LAYER / CUTS / CHUNK are not set, the run takes
# that path's own shape - no between-layers requirement, one cut (a resumed slot read's progress lines are not the
# read's position, so a second cut has nothing to wait on), the engine's own chunk ("prompt chunk auto: N") for the
# cut window, and the engine's own figures for the keep: "its read was stopped at X of N tokens (keeps X read: G10)"
# and the resumed request's "X of N prompt tokens served by the slot's state" / "N prompt tokens (X reused)" - the
# legs of the old-school reader ("prompt N tokens = R reused + K read") are not printed there.  A resume the slot
# served must reuse exactly what the stop kept; under memory pressure the engine parks the paused read (host RAM,
# or its session file on disk) and resumes it from there (MANAGER NOTE 12-22: "reused from RAM" / "reused from its
# session file") - a park resume is accepted as long as its reused figure covers the read up to the cut.
# PASS: every cut resumed with M > 0, at least one cut landed between layers, the TTFT of a cut's normal
# request was within FIRST_TOKEN_S, the reads summed to the prompt, and phase L's answer equals phase C's
# (64 tokens, temperature 0 - an uninterrupted read's answer to the same prompt).  A differing text alone
# is no FAIL (PLAN-layer-pause-test-142: rounding-level differences are allowed - the resumed read's chunk
# grid starts inside the old run's, the experts' residency differs between the two engine starts, the
# CPU/card expert split is measured from timing): the pair is re-run - at most 2 more rounds, the engine
# restarting between them, each round's cut positions re-drawn - and tools/card_tests/layer_pause_verdict.py
# stands the verdict: FAIL if it differs in every round, or an answer is broken (empty, a fragment repeated
# back to back, M = 0 - the read counts are this script's own checks, which fail earlier); PASS with a NOTE
# naming the first differing character otherwise.  When the server returns top logprobs, the first
# differing token's gap judges instead (a near tie, small gap, a NOTE; a large gap a FAIL at once) and the
# verdict says so - QFN's engine reports none (/health says so, and the script does not ask), so on the cards the rounds
# carry it.  No benchmarks, nothing
# destructive.  It waits until the port is free before starting, and on exit kills whatever still holds the
# port (the server's child engine can outlive the launcher) and deletes the step's own session saves
# (PLAN-g4-pressure-cleanup - the logs, prompts and JSON stay; --keep-work keeps the saves too).  Needs: curl
# + a python (the install's .venv).
set -u -o pipefail

OUT=scratch/layer-pause
KEEP_WORK=
while [ $# -gt 0 ]; do
    case "$1" in
        --out) OUT=${2:?--out wants a folder}; shift 2 ;;
        --keep-work) KEEP_WORK=1; shift ;;
        *) echo "unknown argument: $1 (see the header)"; exit 1 ;;
    esac
done
case "$OUT" in ""|.|..) echo "--out wants a dedicated folder, not '$OUT'"; exit 1 ;; esac

# the tree's own .venv first (the Mac's install is not /opt/llm/saguaro), then the standard install's, then python3
_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
# (bash 3.2 - the Mac's /bin/bash - cannot parse a brace group inside a $( ) inside a ${:-} default; the plain
#  if/for is the same pick, and every bash can read it)
if [ -z "${PYTHON:-}" ]; then
    for p in "$_ROOT/.venv/bin/python" /opt/llm/saguaro/.venv/bin/python; do
        if [ -x "$p" ]; then PYTHON=$p; break; fi
    done
fi
PYTHON=${PYTHON:-python3}
PORT=${PORT:-8092}
CFG=${CFG:?the card model config JSON (the one the live server uses; it is only read)}
TOKENS=${TOKENS:-60000}
CUTS_SET=${CUTS:+1}; CHUNK_SET=${CHUNK:+1}; REQUIRE_LAYER_SET=${REQUIRE_LAYER:+1}
CUTS=${CUTS:-2}                       # random cut moments; each is one short normal request
FIRST_TOKEN_S=${FIRST_TOKEN_S:-1.0}   # the plan's bound: the cut normal request's first token within 1 s
READ_TOL=${READ_TOL:-1024}            # tokens of slack in the "sum of reads = the prompt" check
CHUNK=${CHUNK:-4096}                  # the read's chunk: no cut is drawn within two of them of the prompt's end
REQUIRE_LAYER=${REQUIRE_LAYER:-1}     # 0: a cut need not land between layers (the slot-read path has no layer pause)
ANSWER_TOKENS=${ANSWER_TOKENS:-64}
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT_DIR" || exit 1
. "$(dirname "${BASH_SOURCE[0]}")/health.sh"   # (health_status / step_sessions_clean / step_room_check;
                                               #  card_hold_take: PLAN card-hold - sourced up here so the
                                               #  cleanup of an early fail has the helpers)
DIR=$OUT
SERVE_LOG="$DIR/serve.log"
ELOG="$DIR/engine.log"                # the engine's own stderr, kept inside the out folder (never the install's log)

port_pids() {   # whatever still holds the port (a previous run's engine child outlived its launcher)
    ss -ltnp 2>/dev/null | grep ":$PORT " | grep -oE "pid=[0-9]+" | cut -d= -f2
    lsof -nP -t -i "TCP:$PORT" -s TCP:LISTEN 2>/dev/null
    true
}

server_pid() { [ -f "$DIR/serve.pid" ] && cat "$DIR/serve.pid" || true; }

cleanup() {   # on exit the port is ours again: kill the server and whatever still holds it (its engine child).
              # only once WE started one - a failure before that must leave a live server on the port alone.
              # And the step's own session saves go when the step ends, PASS or FAIL (PLAN-g4-pressure-
              # cleanup): the logs, prompts and JSON stay under $DIR; --keep-work keeps the saves too
    if [ -f "$DIR/serve.pid" ]; then
        kill "$(server_pid)" 2>/dev/null
        for p in $(port_pids); do kill "$p" 2>/dev/null; done
        for _ in $(seq 1 6); do kill -0 "$(server_pid)" 2>/dev/null || break; sleep 1; done
    fi
    step_sessions_clean "$DIR" "$KEEP_WORK"
    true
}

fail() { echo "FAIL: $*" >&2
         cleanup
         echo "--- last of $SERVE_LOG ---"; tail -40 "$SERVE_LOG" 2>/dev/null
         echo "--- last of $ELOG ---"; tail -20 "$ELOG" 2>/dev/null; exit 1; }

detect_slot_reads() {   # the engine's load line says which path it reads prompts on (idempotent: each
                        # round's fresh engine prints it again; the figures it adjusts keep their values)
    if grep -qF 'prompts are read into their slots' "$ELOG"; then   # (the engine's load line)
        SLOT_READS=1
        [ -n "$REQUIRE_LAYER_SET" ] || REQUIRE_LAYER=0
        [ -n "$CUTS_SET" ] || CUTS=1
        if [ -z "$CHUNK_SET" ]; then
            c=$(grep -oE "prompt chunk auto: [0-9]+ tokens" "$ELOG" | tail -1 | grep -oE "[0-9]+")
            [ -n "$c" ] && CHUNK=$c
        fi
        echo "slot reads (SAGUARO_SLOT_ADMIT): REQUIRE_LAYER=$REQUIRE_LAYER CUTS=$CUTS CHUNK=$CHUNK - a cut stops the read at its next chunk end"
    else
        SLOT_READS=0
    fi
}

rm -rf "$DIR"; mkdir -p "$DIR" "$DIR/sessions"

# ---- the test copy of the config: same engine, its own session dir, log, no key, residency pinned -------------
CFG_T="$DIR/layer-pause.json"
"$PYTHON" - "$CFG" "$CFG_T" "$DIR/sessions" "$ELOG" "$DIR" <<'PY' || fail "could not write the test config"
import json, os, sys
cfg = json.load(open(sys.argv[1]))
args = list(cfg.get("args") or [])
if "--session-dir" in args:
    args[args.index("--session-dir") + 1] = sys.argv[3]
else:
    args += ["--session-dir", sys.argv[3]]
# PLAN-g4-pin-residency item 1: pin expert residency in this step's test copy - the adaptive tier off,
# no PCIe read share, a fixed prompt chunk, the slot give off (ref/REPORT.md: on a card that does not
# hold every expert these move residency between requests and part greedy answers at near-ties).  The
# batch path stays: --repeatable would pin the one-slot path, which is not what this step tests.
for flag, value in (("--adapt-every", "0"), ("--pcie-frac", "0"), ("--prefill", "2048")):
    if flag in args:
        i = args.index(flag)
        if i + 1 < len(args) and not str(args[i + 1]).startswith("-"):
            args[i + 1] = value
        else:
            args.insert(i + 1, value)          # a bare flag gets its value (the --kv-streaming lesson)
    else:
        args += [flag, value]
# item 2: the expert profile stays in this run's --out folder, as cardrun.test_config does for pause.py
# (today --expert-profile-save writes the beta install's var/.../expert-profile.bin: a write into the
# install under test).  The --expert-profile load is read-only and stays where the config puts it.
def under_out(value):
    name = os.path.basename(str(value))
    return os.path.join(sys.argv[5], name if name else "expert-profile.bin")
_i = 0
while _i < len(args):
    if args[_i] == "--expert-profile-save":
        if _i + 1 < len(args) and not str(args[_i + 1]).startswith("-"):
            args[_i + 1] = under_out(args[_i + 1])
            _i += 1
        else:
            # a bare flag would leave the engine saving to its default path (possibly inside the install
            # under test): it gets the out folder's path (the --kv-streaming lesson)
            args.insert(_i + 1, under_out(""))
            _i += 2
    else:
        _i += 1
cfg["args"] = args
env = dict(cfg.get("env") or {})
env["SAGUARO_ELASTIC_SLOTS_GIVE"] = "0"        # the slot give off (the setup's GENERIC_ENV writes it as "1")
if isinstance(cfg.get("expert_profile_save"), str) and cfg["expert_profile_save"].strip():
    cfg["expert_profile_save"] = under_out(cfg["expert_profile_save"])
if env.get("SAGUARO_METAL_EXPERT_PROFILE_SAVE"):
    env["SAGUARO_METAL_EXPERT_PROFILE_SAVE"] = under_out(env["SAGUARO_METAL_EXPERT_PROFILE_SAVE"])
cfg["env"] = env
cfg.pop("api_key", None)   # (a test copy: no key, the readiness poll and the requests send none)
cfg["log"] = sys.argv[4]   # the engine's stderr lands in the out folder, not in the install's own log
if os.environ.get("SAGUARO_TEST_EXE"):   # a build from tools/qfn/build.sh, to test a candidate engine
    cfg["exe"] = os.environ["SAGUARO_TEST_EXE"]
json.dump(cfg, open(sys.argv[2], "w"), indent=1)
PY

for _ in $(seq 1 60); do             # start only on a free port: a held one means the old engine is still in there
    [ -z "$(port_pids)" ] && break
    sleep 1
done
[ -z "$(port_pids)" ] || { echo "port $PORT is still held by $(port_pids | tr '\n' ' ') - stop the server on it first"; exit 1; }

# ---- start the server (P125j's own defaults, said out loud) --------------------------------------------------
start_server() {   # (also used for phase C's fresh engine: the same config, an empty session dir)
    SAGUARO_LAYER_PAUSE=1 SAGUARO_PRIORITY_IDLE_S="${IDLE:-0}" nohup "$PYTHON" -m serve.server \
        --config "$CFG_T" --port "$PORT" >>"$SERVE_LOG" 2>&1 &
    echo $! > "$DIR/serve.pid"
}
card_hold_take "layer_pause.sh" "card test layer_pause.sh"   # (PLAN card-hold: production stays off the cards)
start_server
trap cleanup EXIT
echo "server pid $(server_pid) on :$PORT, log $SERVE_LOG (loading the model ...)"
wait_ready() {   # $1: the pid the death check runs against
    for _ in $(seq 1 240); do
        curl -fs -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0
        kill -0 "$1" 2>/dev/null || fail "the server died while loading; see $SERVE_LOG"
        sleep 5
    done
    curl -fs -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || fail "no /health after 20 min"
}
wait_ready "$(server_pid)"
MODEL=$("$PYTHON" - "$PORT" <<'PY'
import json, sys, urllib.request
print(json.load(urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/v1/models"))["data"][0]["id"])
PY
) || fail "no model id on :$PORT"
echo "model: $MODEL"
detect_slot_reads

# ---- prompts: fresh random words, ~4 chars a token -----------------------------------------------------------
prompt() { "$PYTHON" - "$1" "$2" <<'PY'
import random, sys
rng = random.Random(f"p125j-{sys.argv[2]}")
words = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa "
         "quebec romeo sierra tango uniform victor whiskey xray yankee zulu analysis bucket canyon engine floor "
         "gamma hinge input junction latent metric needle oracle pixel query radio sector token unity vector "
         "window xenon yield zenith").split()
out, n = [], 0
while n < int(sys.argv[1]):
    w = rng.choice(words)
    out.append(w)
    n += len(w) + 1
print(f"P125j layer-pause probe {sys.argv[2]}: " + " ".join(out))
PY
}
count_tokens() {   # the prompt's real token count as the server renders it (POST /api/tokens, the chat template)
    "$PYTHON" - "$1" "$MODEL" "$PORT" <<'PY'
import json, sys, urllib.request
body = json.dumps({"model": sys.argv[2], "messages": [{"role": "user", "content": open(sys.argv[1]).read()}]})
req = urllib.request.Request(f"http://127.0.0.1:{sys.argv[3]}/api/tokens", data=body.encode(),
                             headers={"content-type": "application/json"})
print(json.load(urllib.request.urlopen(req, timeout=120))["tokens"])
PY
}
CHARS=$((TOKENS * 4))
for _ in 1 2 3; do                    # ~4 chars a token to start, then scaled by what the tokenizer says
    prompt "$CHARS" L > "$DIR/prompt_L.txt" || fail "prompt L"
    NTOK=$(count_tokens "$DIR/prompt_L.txt") || fail "no token count from /api/tokens"
    off=$(( NTOK > TOKENS ? NTOK - TOKENS : TOKENS - NTOK ))
    [ $(( off * 50 )) -le "$TOKENS" ] && break              # within 2 %
    CHARS=$(( CHARS * TOKENS / NTOK ))
done
echo "prompt L: $NTOK tokens (asked for $TOKENS)"
LO=$(( NTOK / 4 ))
HI=$(( NTOK * 3 / 4 < NTOK - 2 * CHUNK ? NTOK * 3 / 4 : NTOK - 2 * CHUNK ))
[ "$HI" -gt "$LO" ] || fail "a $NTOK-token prompt leaves no room for a cut inside the read (CHUNK=$CHUNK): raise TOKENS"

ask() {   # ask <prompt-file> <tag>: the low request; its answer lands in $DIR/resp_<tag>.json
    "$PYTHON" - "$1" "$MODEL" "$ANSWER_TOKENS" "$PORT" <<'PY' > "$DIR/body_$2.json"
import json, sys, urllib.request
# logprobs asked where the engine reports them, so the verdict can judge the first differing token by them
# (PLAN-layer-pause-test-142); asking an engine without them (QFN's) is a 400 - the verdict then goes by the
# rounds and says so.
health = json.load(urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[4]}/health", timeout=30))
n = min(5, int((health.get("capabilities") or {}).get("logprobs") or 0))
print(json.dumps({"model": sys.argv[2], "priority": "low", "temperature": 0, "max_tokens": int(sys.argv[3]),
                  **({"logprobs": True, "top_logprobs": n} if n else {}),
                  "messages": [{"role": "user", "content": open(sys.argv[1]).read()}]}))
PY
    curl -s -o "$DIR/resp_$2.json" -m 3600 -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H "content-type: application/json" --data-binary "@$DIR/body_$2.json"
}
short() {   # one short normal request - the one that cuts the low read; prints its time-to-first-token
    "$PYTHON" - "$MODEL" <<'PY' > "$DIR/body_short.json"
import json, sys
print(json.dumps({"model": sys.argv[1], "priority": "normal", "max_tokens": 24, "temperature": 0,
                  "messages": [{"role": "user", "content": "Reply with the word OK."}]}))
PY
    curl -s -o "$DIR/resp_short.json" -m 600 -w "%{time_starttransfer}" -X POST \
        "http://127.0.0.1:$PORT/v1/chat/completions" -H "content-type: application/json" \
        --data-binary "@$DIR/body_short.json"
}
bytes_now() { wc -c < "$1" 2>/dev/null | tr -d ' '; }
lines_from() { tail -c +"$(( $2 + 1 ))" "$1"; }
serve_lines() { lines_from "$SERVE_LOG" "$1"; }      # the server's own lines: [saguaro] progress, pause, continue
engine_lines() { lines_from "$ELOG" "$1"; }          # the engine's stderr: the pause keeps, the reused figures
maxpos() { serve_lines "$1" | tr -d ',' | grep -oE "reading the prompt: [0-9]+ of" | awk '{print $4}' | sort -n | tail -1; }
count() { serve_lines "$1" | grep -cF "$2" || true; }
ecount() { engine_lines "$1" | grep -cF "$2" || true; }

# ---- phase L: the fresh low read, cut at random moments - one round of the verdict loop --------------------------
# (PLAN-layer-pause-test-142: every verdict round re-runs this on a fresh engine with its own re-drawn cut
# positions; $1 is the round's tag - L, L2, L3 - and the low request's answer lands in $DIR/resp_$1.json)
phase_L() {
    TAG=$1
    detect_slot_reads
    REUSED_M=
    PAUSE_SEEN=0
    # (bash 3.2 - the Mac's /bin/bash - has no mapfile/readarray: the lines go into the array by index;
    # re-drawn each round - a different cut moment of the read, the same prompt)
    TARGETS=()
    _n=0
    while IFS= read -r _line || [ -n "$_line" ]; do TARGETS[$_n]="$_line"; _n=$((_n + 1)); done < <("$PYTHON" -c 'import random, sys; lo, hi, n = map(int, sys.argv[1:]); print(*sorted(random.randint(lo, hi) for _ in range(n)), sep="\n")' "$LO" "$HI" "$CUTS")
    [ "${#TARGETS[@]}" -eq "$CUTS" ] || fail "could not draw the cut positions"
    echo "== phase L (round $ROUND): a fresh ${NTOK}-token low read, ${CUTS} normal interruptions at random read positions ${TARGETS[*]} =="
    MARK_L=$(bytes_now "$SERVE_LOG")
    MARK_EL=$(bytes_now "$ELOG")
    ask "$DIR/prompt_L.txt" "$TAG" &
    LOW_PID=$!
for i in $(seq 1 "$CUTS"); do
    target=${TARGETS[$((i - 1))]}     # (inside the read: a quarter of the prompt to two chunks before its end)
    while :; do
        p=$(maxpos "$MARK_L"); p=${p:-0}
        [ "$p" -ge "$target" ] && break
        kill -0 "$LOW_PID" 2>/dev/null || fail "the low read ended before position $target (cut $i)"
        sleep 1
    done
    [ "$p" -lt $(( NTOK - CHUNK )) ] || fail "cut $i would land at read position $p of $NTOK - in or past the read's last chunk, the read is over before the cut can reach it (the test's timing, not the engine: lower the targets or raise TOKENS)"
    echo "-- cut $i at read position ${p} >= ${target} (random): running a short normal request"
    TTFT=$(short) || fail "the short normal request (cut $i) failed"
    TTFT_WORST=$("$PYTHON" -c "print(max($TTFT_WORST, $TTFT))")
    echo "   the normal request's first token: ${TTFT}s"
    for _ in $(seq 1 180); do
        [ "$(count "$MARK_L" 'prompt read paused')" -ge "$i" ] && break
        sleep 1
    done
    [ "$(count "$MARK_L" 'prompt read paused')" -ge "$i" ] || fail "no 'prompt read paused' line for cut $i"
    for _ in $(seq 1 600); do        # grace 0 now: the resume is immediate, the line then carries M
        [ "$(count "$MARK_L" 'prompt read continued')" -ge "$i" ] && break
        sleep 1
    done
    [ "$(count "$MARK_L" 'prompt read continued')" -ge "$i" ] || fail "no 'prompt read continued' line for cut $i"
    if [ "$(ecount "$MARK_EL" 'the read paused at chunk')" -gt "$PAUSE_SEEN" ]; then
        PAUSE_SEEN=$(ecount "$MARK_EL" 'the read paused at chunk')
        echo "   a between-LAYERS pause (engine line 'the read paused at chunk ... layer ...')"
        serve_lines "$MARK_L" | grep -E "prompt read paused at .*inside chunk [0-9-]+ at layer [0-9]+" \
            > "$DIR/paused_lines.txt" || true
        [ -s "$DIR/paused_lines.txt" ] || fail "the engine paused between layers but the server line does not name the layer/chunk"
        echo "   $(tail -1 "$DIR/paused_lines.txt")"
        # the TTFT promise counts for the cuts that actually landed between layers
        ok=$(awk -v a="$TTFT" -v b="$FIRST_TOKEN_S" 'BEGIN { print (a <= b) ? "yes" : "no" }')
        [ "$ok" = yes ] || fail "the normal request that cut a LAYER-paused read waited ${TTFT}s for its first token (> ${FIRST_TOKEN_S}s)"
    else
        echo "   (this cut landed on a chunk end - the plain stop, no layer pause this time)"
    fi
done
wait "$LOW_PID" || fail "the low request failed (see $DIR/resp_$TAG.json): prompt too long for this config?"
grep -qE 'finish' "$DIR/resp_$TAG.json" 2>/dev/null || fail "the low request did not answer"
if grep -qF 'prompts are read into their slots' "$ELOG"; then   # (the engine's load line, before phase L's mark)
    echo "   slot reads: this engine reads --batch prompts into their slots (SAGUARO_SLOT_ADMIT) - a cut stops the read"
    echo "   at its next chunk end and keeps it there; that path has no between-layers pause"
fi
if [ "$REQUIRE_LAYER" != 0 ]; then
    LAYER_SEEN=$((LAYER_SEEN + PAUSE_SEEN))
    [ "$LAYER_SEEN" -ge 1 ] || fail "no cut paused the read between layers (${CUTS} random moments all hit chunk ends? raise CUTS; on the slot-read path above there is no layer pause: REQUIRE_LAYER=0 checks the rest)"
else
    echo "   (REQUIRE_LAYER=0: the between-layers requirement is off; $LAYER_SEEN cut(s) paused between layers)"
fi
if [ "$(ecount "$MARK_EL" 'on a thread of its own')" -gt 0 ]; then
    echo "   batch lane: the read ran on its own thread (SAGUARO_PIPED_CONCURRENT) and the cuts paused it"
    echo "   there - the leg that silently ran reads to their end until P125m captured the pause on it"
fi
if [ "$SLOT_READS" = 1 ]; then
    # the engine's own figures (the server's continue line can name a figure before the slot's BRA: see the header)
    STOPS=()
    _n=0
    while IFS= read -r _line || [ -n "$_line" ]; do STOPS[$_n]="$_line"; _n=$((_n + 1)); done < <(engine_lines "$MARK_EL" | grep -oE "its read was stopped at [0-9]+ of $NTOK tokens" | awk '{print $6}')
    SERVED=()
    _n=0
    while IFS= read -r _line || [ -n "$_line" ]; do SERVED[$_n]="$_line"; _n=$((_n + 1)); done < <(engine_lines "$MARK_EL" | grep -oE "takes the request: continue \(hint [0-9]+\), [0-9]+ of $NTOK prompt tokens served" | awk '{print $7}')
    # MANAGER NOTE 12-22: under memory pressure the engine parks the paused read (to host RAM, or to its
    # session file on disk) and resumes it from there - the admission's line then says "reused from RAM" /
    # "reused from its session file", with the restored conversation's tokens as its reused figure.  A park
    # resume is valid as long as that figure covers the read up to the cut (>= the stop); the slot's own
    # exact-match check stands for a resume the slot served itself.
    PARK=()
    _n=0
    while IFS= read -r _line || [ -n "$_line" ]; do
        PARK[$_n]=$(printf '%s\n' "$_line" | grep -oE "\([0-9]+ reused\)" | head -1 | tr -dc '0-9')
        _n=$((_n + 1))
    done < <(engine_lines "$MARK_EL" | grep -E "admitted beside the decoding slots: $NTOK prompt tokens \([0-9]+ reused\) .*reused from (RAM|its session file)")
    ADM=$(engine_lines "$MARK_EL" | grep -oE "admitted beside the decoding slots: $NTOK prompt tokens \(([0-9]+) reused\)" \
        | tail -1 | grep -oE "\([0-9]+" | tr -d '(')
    echo "   engine: read stopped at ${STOPS[*]:-none}; resumes served ${SERVED[*]:-none}; from the park reused ${PARK[*]:-none}; the answering read reused ${ADM:-none}"
    serve_lines "$MARK_L" | grep -oE "prompt read continued: [0-9,]+ of [0-9,]+ tokens reused" | sed 's/^/   server: /'
    [ "${#STOPS[@]}" -ge "$CUTS" ] || fail "the engine said no 'its read was stopped at X of $NTOK' line per cut (${STOPS[*]:-none})"
    PARK_USED=0
    for k in "${!STOPS[@]}"; do
        [ "${STOPS[$k]}" -gt 0 ] || fail "a stopped read kept nothing (${STOPS[*]})"
        if [ "${SERVED[$k]:-}" = "${STOPS[$k]}" ]; then
            continue          # the slot served the resume: it reused exactly what the stop kept
        fi
        covered=0
        if [ "${#PARK[@]}" -gt 0 ]; then
            for p in "${PARK[@]}"; do
                [ "$p" -ge "${STOPS[$k]}" ] && covered=1 && break
            done
        fi
        [ "$covered" = 1 ] || fail "resume $((k + 1)) was served ${SERVED[$k]:-nothing} tokens by its slot, the stop kept ${STOPS[$k]}, and no park resume (RAM / session file) reused at least that: something was read twice or lost"
        PARK_USED=1
        echo "   resume $((k + 1)) came from the park (host RAM / session file): its reused figure covers the read up to the cut"
    done
    # (bash 3.2 has no negative array subscripts: the last stop is the length-minus-one index)
    LAST_STOP=${STOPS[$((${#STOPS[@]}-1))]}
    if [ "${ADM:-0}" != "$LAST_STOP" ]; then
        # a park resume's figure is the restored conversation's tokens: it covers the read up to the cut (>= the stop)
        [ "$PARK_USED" = 1 ] && [ "${ADM:-0}" -ge "$LAST_STOP" ] \
            || fail "the answering read reused ${ADM:-none}, the last stop kept ${LAST_STOP}"
    fi
    SUM_K=$NTOK; LAST_N=$NTOK
    if [ "$PARK_USED" = 1 ]; then
        echo "   every stop kept what it read; its resume reused it from the slot or from the park (RAM / session file)"
    else
        echo "   every stop kept what it read and its resume reused exactly that"
    fi
else
REUSED=()
_n=0
while IFS= read -r _line || [ -n "$_line" ]; do REUSED[$_n]="$_line"; _n=$((_n + 1)); done < <(serve_lines "$MARK_L" | grep -oE "prompt read continued: [0-9,]+ of [0-9,]+ tokens reused" | sed -E 's/^prompt read continued: ([0-9,]+) of .*$/\1/' | tr -d ',')
[ "${#REUSED[@]}" -eq "$CUTS" ] || fail "continue lines without figures: ${REUSED[*]:-none}"
for r in "${REUSED[@]}"; do
    [ "$r" -gt 0 ] || fail "a resumed read reported 0 reused - the pause was dropped (figures: ${REUSED[*]})"
done
# the engine's own per-leg figures (its own lines only: the short requests' small prompts are not legs)
LEG_FIGS=$(engine_lines "$MARK_EL" | grep -oE "prompt [0-9]+ tokens = [0-9]+ reused \+ [0-9]+( of [0-9]+)? read in" \
    | awk '{gsub(/=/,""); if ($2 + 0 >= '"$NTOK"' / 2) print $2, $4, $7}' || true)
[ -n "$LEG_FIGS" ] || fail "no engine read figures for the low read (the 'prompt N tokens = R reused + K read' lines)"
echo "$LEG_FIGS" | awk '{printf "   leg: prompt %s tokens, %s reused, %s read\n", $1, $2, $3}'
read -r SUM_K LAST_N LAST_R LAST_K <<EOF
$(echo "$LEG_FIGS" | awk '{s += $3; n = $1; r = $2; k = $3} END {print s, n, r, k}')
EOF
over=$(( SUM_K > LAST_N ? SUM_K - LAST_N : LAST_N - SUM_K ))
echo "   legs' reads sum: $SUM_K vs prompt $LAST_N; last leg: $LAST_R reused + $LAST_K read"
[ "$over" -le "$READ_TOL" ] || fail "the legs read $SUM_K tokens against a $LAST_N-token prompt: something was read twice"
[ $(( LAST_R + LAST_K )) -eq "$LAST_N" ] || fail "the last leg does not end at reused + read = the prompt ($LAST_R + $LAST_K != $LAST_N)"
echo "   reused per resume: ${REUSED[*]}"
fi
# the verdict's M (PLAN-layer-pause-test-142): the slot path's answering read reused figure, else the
# legacy path's last resume's - the script's own checks above have already failed on 0 reused or a
# wrong read count; the verdict module re-checks what it is given
if [ "$SLOT_READS" = 1 ]; then
    REUSED_M=${ADM:-}
else
    REUSED_M=${REUSED[$((${#REUSED[@]}-1))]:-}
fi
}

# ---- phase C: the SAME prompt, uninterrupted, on a fresh engine ----------------------------------------------
# (an uninterrupted read's answer is the check: temperature 0, so the tokens come out identical unless a
# rounding-level near tie parts them - PLAN-layer-pause-test-142.  The same server with its caches would
# just reuse the conversation - so: stop it, empty its session dir, start again.  Nothing else on the box
# is touched.)
fresh_engine() {   # stop the server, empty its session dir and its engine log: the next start is fresh
    kill "$(server_pid)" 2>/dev/null
    for _ in $(seq 1 60); do [ -z "$(port_pids)" ] && break; sleep 1; done
    for p in $(port_pids); do kill "$p" 2>/dev/null; done
    sleep 2
    rm -rf "$DIR/sessions"; mkdir -p "$DIR/sessions"
    : > "$DIR/engine.log"                 # this control's engine lines on their own
}
ask_control() {   # $1: the tag (C, C2, C3 - one verdict round each); the answer in resp_$1.json
    MARK_C=$(bytes_now "$SERVE_LOG")
    start_server
    echo "server pid $(server_pid) again (loading ...)"
    wait_ready "$(server_pid)"
    ask "$DIR/prompt_L.txt" "$1" || fail "the control request failed (see $DIR/resp_$1.json)"
    grep -qE 'finish' "$DIR/resp_$1.json" 2>/dev/null || fail "the control did not answer"
    [ "$(count "$MARK_C" 'prompt read paused')" -eq 0 ] || fail "the control was cut too (a request leaked from L?)"
}

# ---- the rounds and the verdict (PLAN-layer-pause-test-142) ------------------------------------------------------
# (a differing text alone is no FAIL: the two reads differ at rounding level - the resumed read's chunk grid
# starts inside the old run's (layer_pause.hpp's Point.chunk note), the experts' residency differs between
# the two engine starts, the CPU/card expert split is measured from timing - and a near tie can part.  The
# pair (a fresh cut read and a fresh control) is re-run at most 2 more rounds, inside this one run; the
# engine restarts between rounds because the cut read and the control each need a session dir the other's
# saved conversation cannot poison.  The verdict is layer_pause_verdict.py's: FAIL if the pair differs in
# every round, or an answer is broken (empty, a fragment repeated back to back, M = 0 - the read counts are
# this script's own checks, which fail earlier); PASS with a NOTE naming the first differing character
# otherwise; with the server's top logprobs the first differing token's gap judges instead - a near tie a
# NOTE, a large gap a FAIL at once - and the verdict says so.)
VERDICT="$ROOT_DIR/tools/card_tests/layer_pause_verdict.py"
ROUND=1
TTFT_WORST=0
LAYER_SEEN=0
REUSED_ROUNDS=()
while :; do
    if [ "$ROUND" = 1 ]; then L_TAG=L; C_TAG=C; else L_TAG="L$ROUND"; C_TAG="C$ROUND"; fi
    phase_L "$L_TAG"
    REUSED_ROUNDS[$((ROUND - 1))]=$REUSED_M
    echo "== phase C (round $ROUND): the control - the same prompt, no interruption, fresh engine =="
    fresh_engine
    ask_control "$C_TAG"
    R_ARGS=
    [ -n "$REUSED_M" ] && R_ARGS="--reused $REUSED_M"
    "$PYTHON" "$VERDICT" judge --cut "$DIR/resp_$L_TAG.json" --control "$DIR/resp_$C_TAG.json" $R_ARGS \
        > "$DIR/verdict_r$ROUND.txt" 2>&1
    JUDGE_RC=$?
    cat "$DIR/verdict_r$ROUND.txt"
    case "$JUDGE_RC" in
        0|3|4|5|6) ;;
        *) fail "the verdict could not run (see $DIR/verdict_r$ROUND.txt and $SERVE_LOG)" ;;
    esac
    [ "$JUDGE_RC" != 3 ] && break          # identical / near tie / broken / large gap: no more rounds
    [ "$ROUND" -ge 3 ] && break            # the third round differed too: decide() fails it
    ROUND=$((ROUND + 1))
    fresh_engine                           # the next round's cut read needs a fresh engine: the control's
    start_server                           # conversation saved in its session dir would be reused by the
    wait_ready "$(server_pid)"             # low read, and the round would test nothing
done

PAIR_ARGS=()          # (an array, not a string: an --out folder with a space in it must survive)
_r=1
while [ "$_r" -le "$ROUND" ]; do
    if [ "$_r" = 1 ]; then _lt=L; _ct=C; else _lt="L$_r"; _ct="C$_r"; fi
    _m=${REUSED_ROUNDS[$((_r - 1))]:-}
    [ -n "$_m" ] && _m=":$_m"
    PAIR_ARGS+=(--pair "$DIR/resp_$_lt.json:$DIR/resp_$_ct.json$_m")
    _r=$((_r + 1))
done
"$PYTHON" "$VERDICT" decide "${PAIR_ARGS[@]}" > "$DIR/verdict.txt" 2>&1
VERDICT_RC=$?
cat "$DIR/verdict.txt"
[ "$VERDICT_RC" = 0 ] || fail "the verdict above: the cut read's answer and the control's differ for real"
cleanup
echo "PASS: P125j - the cut read paused between layers (first token of the normal request in ${TTFT_WORST}s," \
     "resumes with M > 0, ${SUM_K} read against a ${LAST_N}-token prompt, the answer matches the uninterrupted read's - the pair ran $ROUND round(s))"
exit 0
