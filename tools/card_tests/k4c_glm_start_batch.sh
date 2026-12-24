#!/usr/bin/env bash
# tools/card_tests/k4c_glm_start_batch.sh - PLAN-k4c: the GLM Maya-L HIP 58-granule card batch on mortar's
# RX 9070 XT (gfx1201).  The k4b fix (branch saguaro/q1-k4b-glm-hip-58-granules, tip efa9adb74) grants each
# grow's own span in <=32-granule chunks; the 12-05 batch hung 0/2 fixed and 0/3 unfixed right after the
# pool's "reservation of 6404 MiB" line (~/scratch/cardbatch/logs on mortar).  This is the ONE short prepared
# batch that proves it, in the plan's order:
#
#   1. a CLAIM line in /tmp/gpu-status (waiting for any other agent's CLAIM/BUSY/WAIT first);
#   2. sudo -n systemctl stop saguaro (the production service off the card);
#   3. N_FIXED (default 10) starts in a row of the FIXED build, each waited out to a 240 s ready timeout and
#      each followed by the short answer (the 17x23 question, expect 391);
#   4. N_CONTROL (default 2) starts of the UNFIXED beta binary as the control (the 12-05 evidence says every
#      one hangs - a control that starts clean would undermine the wall reading and is flagged loudly);
#   5. sudo -n systemctl start saguaro; the CLAIM line removed.
#
# Every start writes its own engine log under OUT (default scratch/k4c-glm-batch); a hung start's evidence
# (the SAGUARO_GLM_VMM_DEBUG reservation lines and the log tail at the wall) is captured to
# OUT/evidence_<arm>_<n>.txt, and the dmesg amdgpu-fault count is taken before and after the batch
# (OUT/dmesg_before.txt / dmesg_after.txt).  The summary (starts OK / hung per build, the reservation lines,
# the dmesg counts) lands in OUT/summary.txt - that is the report's table.
#
# The config surgery is the plan's: CFG (the beta's saguaro-l-hip.json, ONLY read) is copied per arm with
# exe pointed at the candidate build, the port set, its own sessions folder (the family's *_SLOT_DIR env /
# --session-dir arg moved under OUT, SAGUARO_GLM_SLOT_DIR set when the config has none), its own engine
# log, no api_key, and SAGUARO_GLM_VMM_DEBUG=1 (the k4 reservation diagnostic; the beta binary ignores it).
#
#   CFG=/opt/llm/saguaro-beta/saguaro-l-hip.json \
#   FIXED_EXE=~/scratch/k4c/saguaro-glm \
#   BETA_EXE=/opt/llm/saguaro-beta/bin/saguaro-glm \
#   ./tools/card_tests/k4c_glm_start_batch.sh --dry-run    # the plan only: nothing claimed, nothing started
#   CFG=... FIXED_EXE=... BETA_EXE=... ./tools/card_tests/k4c_glm_start_batch.sh
#
# PASS: N_FIXED/N_FIXED fixed starts OK (ready + the 391 answer), no hip 700 in any fixed log.  The control
# arm's outcomes are evidence, not the gate.  Needs: the model set up (its config JSON), both binaries,
# curl, sudo -n, a python that can run serve.server (PYTHON=, else the beta's venv when present).  An EXIT
# trap restarts production and removes the CLAIM even on a failure or an interrupt.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
. "$(dirname "$0")/health.sh"        # readiness: ready / loading / failed (stop at a failed load)

DRY=0
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY=1; shift ;;
        *) echo "unknown argument: $1 (see the header)"; exit 1 ;;
    esac
done

CFG=${CFG:?the beta saguaro-l-hip.json (it is only read)}
FIXED_EXE=${FIXED_EXE:?the k4b-branch build of saguaro-glm (full path)}
BETA_EXE=${BETA_EXE:-/opt/llm/saguaro-beta/bin/saguaro-glm}
PORT=${PORT:-8097}                   # the plan's port for this batch
READY_TIMEOUT=${READY_TIMEOUT:-240}  # the plan's ready timeout per start, seconds
N_FIXED=${N_FIXED:-10}
N_CONTROL=${N_CONTROL:-2}
OUT=${OUT:-scratch/k4c-glm-batch}
case "$OUT" in ""|.|..) echo "--out wants a dedicated folder, not '$OUT'"; exit 1 ;; esac
PYTHON=${PYTHON:-$([ -x /opt/llm/saguaro-beta/.venv/bin/python ] && echo /opt/llm/saguaro-beta/.venv/bin/python \
           || { [ -x /opt/llm/saguaro/.venv/bin/python ] && echo /opt/llm/saguaro/.venv/bin/python || echo python3; })}
CLAIM_TAG=${CLAIM_TAG:-k4c-agent}
STATUS=/tmp/gpu-status
ASK_Q="What is 17x23? Reply with just the number."
ASK_WANT=391
ASK_MAX_TOKENS=${ASK_MAX_TOKENS:-64} # the plan fixes the question and the ready timeout; 64 leaves a
                                     # thinking model room to reach the answer after its reasoning
ASK_TIMEOUT=300                      # the answer request's own cap (a ready engine answers in seconds)

[ -r "$CFG" ] || { echo "CFG '$CFG' is not readable"; exit 2; }
if [ "$DRY" = 0 ]; then
    [ -x "$FIXED_EXE" ] || { echo "FIXED_EXE '$FIXED_EXE' is not executable"; exit 2; }
    [ -x "$BETA_EXE" ] || { echo "BETA_EXE '$BETA_EXE' is not executable"; exit 2; }
else
    [ -x "$FIXED_EXE" ] || echo "dry-run: FIXED_EXE '$FIXED_EXE' does not exist (the build comes first)"
    [ -x "$BETA_EXE" ] || echo "dry-run: BETA_EXE '$BETA_EXE' does not exist"
fi

mkdir -p "$OUT"
SRV_PID=""
CLAIM_LINE=""
STOPPED_PROD=0
cleanup() {
    [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null || true
    if [ "$DRY" = 0 ]; then for p in $(port_pids); do kill "$p" 2>/dev/null || true; done; fi
    [ "$STOPPED_PROD" = 1 ] && [ "$DRY" = 0 ] && sudo -n systemctl start saguaro 2>/dev/null || true
    if [ -n "$CLAIM_LINE" ] && [ "$DRY" = 0 ] && [ -f "$STATUS" ]; then
        local grc=0
        grep -vxF "$CLAIM_LINE" "$STATUS" > "$STATUS.k4c.$$" || grc=$?
        if [ "$grc" -le 1 ]; then cat "$STATUS.k4c.$$" > "$STATUS" || true; fi
        rm -f "$STATUS.k4c.$$"
    fi
    true
}
port_pids() {   # whatever still holds the port (an engine child can outlive the launcher)
    ss -ltnp 2>/dev/null | grep ":$PORT " | grep -oE "pid=[0-9]+" | cut -d= -f2
    lsof -nP -t -i "TCP:$PORT" -s TCP:LISTEN 2>/dev/null
    true
}
card_hold_take "k4c_glm_start_batch.sh" "card test k4c_glm_start_batch.sh"   # (PLAN card-hold: production stays off the cards)
trap cleanup EXIT

# ---- the test copies: the plan's config surgery, per arm ---------------------------------------------
write_cfg() {   # write_cfg <arm> <exe> <engine-log>: the config copy for one start
    "$PYTHON" - "$CFG" "$OUT/config_$1.json" "$2" "$PORT" "$OUT/sessions_$1" "$3" <<'PY'
import json, sys
src, dst, exe, port, sess, log = sys.argv[1:7]
cfg = json.load(open(src, encoding="utf-8"))
cfg["exe"] = exe                      # the candidate build, not the install's
cfg["port"] = int(port)
cfg["log"] = log                      # this start's own engine log (the SAGUARO_GLM_VMM_DEBUG lines land here)
args = list(cfg.get("args") or [])
if "--session-dir" in args and args.index("--session-dir") + 1 < len(args):
    args[args.index("--session-dir") + 1] = sess
cfg["args"] = args
env = dict(cfg.get("env") or {})
moved = False
for key in list(env):
    if key.endswith("_SLOT_DIR"):
        env[key] = sess               # the family's saved-conversation folder, under OUT
        moved = True
if not moved:
    env["SAGUARO_GLM_SLOT_DIR"] = sess   # GLM's default is the install's <pack>/slots: never that
env["SAGUARO_GLM_VMM_DEBUG"] = "1"   # the k4 reservation diagnostic (the beta binary ignores it)
cfg["env"] = env
cfg.pop("api_key", None)              # a test copy: the readiness poll and the requests send none
json.dump(cfg, open(dst, "w", encoding="utf-8"), indent=1)
PY
    echo "wrote $OUT/config_$1.json (exe $2, log $3)"
}

# ---- the dmesg fault count, before and after -----------------------------------------------------------
dmesg_faults() {   # dmesg_faults <outfile>: the amdgpu fault lines to <outfile>, the count on stdout
    local txt
    txt=$(sudo -n dmesg 2>/dev/null || dmesg 2>/dev/null) || { echo "n/a"; : > "$1"; return 0; }
    printf '%s\n' "$txt" | grep -iE '(amdgpu|gpu).*(page )?fault|page fault' > "$1" || true
    wc -l < "$1"
}

# ---- one start: fixed or beta ---------------------------------------------------------------------------
run_start() {   # run_start <arm> <n> <exe>
    local arm=$1 i=$2 exe=$3
    local cfg="$OUT/config_$arm.json" elog="$OUT/engine_${arm}_$i.log"
    write_cfg "$arm" "$exe" "$elog"
    : > "$elog"
    local k st=timeout ready_s=0
    for k in $(seq 1 60); do         # start only on a free port
        [ -z "$(port_pids)" ] && break
        sleep 1
    done
    if [ -n "$(port_pids)" ]; then
        echo "  $arm#$i: port $PORT still held by $(port_pids | tr '\n' ' ') - recorded as HUNG"
        echo -e "$arm\t$i\tHUNG-port\t-\t-\t-" >> "$OUT/summary.tsv"
        return 0
    fi
    nohup "$PYTHON" -m serve.server --config "$cfg" --port "$PORT" >> "$OUT/serve.log" 2>&1 &
    SRV_PID=$!
    echo "  $arm#$i: server pid $SRV_PID on :$PORT (loading ...)"
    local t0=$(date +%s)
    for k in $(seq 1 $((READY_TIMEOUT / 5))); do
        case "$(health_status "$PORT")" in
            ready) st=ready; break ;;
            failed) st=failed; break ;;
        esac
        kill -0 "$SRV_PID" 2>/dev/null || { st=dead; break; }
        sleep 5
    done
    ready_s=$(( $(date +%s) - t0 ))
    local nres
    nres=$(grep -c 'reservation of' "$elog" 2>/dev/null) || nres=0
    local outcome=$st answer=""
    if [ "$st" = ready ]; then
        local model
        model=$(curl -s -m 30 "http://127.0.0.1:$PORT/v1/models" | "$PYTHON" -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])') \
            || model=""
        if [ -n "$model" ]; then
            printf '{"model": "%s", "max_tokens": %d, "temperature": 0, "messages": [{"role": "user", "content": "%s"}]}' \
                "$model" "$ASK_MAX_TOKENS" "$ASK_Q" > "$OUT/body_${arm}_$i.json"
            if curl -s -m "$ASK_TIMEOUT" -o "$OUT/resp_${arm}_$i.json" -X POST \
                    "http://127.0.0.1:$PORT/v1/chat/completions" -H "content-type: application/json" \
                    --data-binary "@$OUT/body_${arm}_$i.json"; then
                answer=$("$PYTHON" -c 'import json,sys
try:
    r = json.load(open(sys.argv[1]))
    print(((r.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
except Exception:
    print("")' "$OUT/resp_${arm}_$i.json")
                case "$answer" in
                    *"$ASK_WANT"*) outcome=OK ;;
                    *) outcome=BAD ;;
                esac
            else
                outcome=BAD
            fi
        else
            outcome=BAD
        fi
    fi
    echo "$outcome" > "$OUT/outcome_${arm}_$i"
    echo -e "$arm\t$i\t$outcome\t${ready_s}s\t$(printf '%s' "$answer" | tr '\t\n' '  ' | cut -c1-40)\t$nres reservation line(s)" \
        >> "$OUT/summary.tsv"
    echo "  $arm#$i: $outcome after ${ready_s}s (answer: $(printf '%s' "$answer" | head -c 60))"
    if [ "$outcome" != OK ]; then
        {
            echo "== $arm#$i: $outcome after ${ready_s}s, $(date) =="
            echo "-- the SAGUARO_GLM_VMM_DEBUG reservation lines --"
            grep -E 'reservation of|SAGUARO_GLM_VMM_DEBUG' "$elog" 2>/dev/null || echo "(none)"
            echo "-- refused / sync / hip lines --"
            local refused
            refused=$(grep -iE 'refus|hip [0-9]|hipDeviceSynchronize|error' "$elog" 2>/dev/null | tail -20)
            if [ -n "$refused" ]; then echo "$refused"; else echo "(none)"; fi
            echo "-- the log tail --"
            tail -15 "$elog" 2>/dev/null
        } > "$OUT/evidence_${arm}_$i.txt"
        echo "  evidence: $OUT/evidence_${arm}_$i.txt"
    fi
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
    SRV_PID=""
    for k in $(seq 1 60); do
        [ -z "$(port_pids)" ] && break
        for p in $(port_pids); do kill "$p" 2>/dev/null || true; done
        sleep 1
    done
    sleep 5                          # the card settles before the next start
}

# ---- the batch ------------------------------------------------------------------------------------------
echo "== k4c GLM HIP start batch: $N_FIXED fixed + $N_CONTROL control starts on :$PORT, out $OUT =="
echo "CFG=$CFG FIXED_EXE=$FIXED_EXE BETA_EXE=$BETA_EXE PYTHON=$PYTHON"
printf 'arm\tn\toutcome\tready\tanswer\treservations\n' > "$OUT/summary.tsv"

if [ "$DRY" = 1 ]; then
    echo
    echo "dry-run: the config surgery, validated (the copies land under $OUT):"
    write_cfg fixed "$FIXED_EXE" "$OUT/engine_fixed_1.log"
    write_cfg beta "$BETA_EXE" "$OUT/engine_beta_1.log"
    echo
    echo "dry-run: the plan from here, nothing touched:"
    echo "  1. wait for other agents' CLAIM/BUSY/WAIT lines in $STATUS, then append:"
    echo "     CLAIM $CLAIM_TAG: k4c glm hip start batch port $PORT \$(date '+%H:%M:%S %Z')"
    echo "  2. sudo -n systemctl stop saguaro"
    echo "  3. dmesg amdgpu-fault count -> $OUT/dmesg_before.txt"
    for i in $(seq 1 "$N_FIXED"); do
        echo "  4.$i. start FIXED_EXE, /health ready within ${READY_TIMEOUT}s, then the ${ASK_Q} question (expect $ASK_WANT, max_tokens $ASK_MAX_TOKENS)"
    done
    for i in $(seq 1 "$N_CONTROL"); do
        echo "  5.$i. start BETA_EXE (the unfixed control), same ready timeout and question"
    done
    echo "  6. dmesg amdgpu-fault count -> $OUT/dmesg_after.txt"
    echo "  7. sudo -n systemctl start saguaro"
    echo "  8. remove the CLAIM line"
    echo "  9. the summary -> $OUT/summary.txt (PASS: $N_FIXED/$N_FIXED fixed starts OK)"
    exit 0
fi

while grep -E '^(CLAIM|BUSY|WAIT) ' "$STATUS" 2>/dev/null | grep -qv 'normal use'; do
    echo "waiting on another agent's line in $STATUS ..."
    sleep 20
done
CLAIM_LINE="CLAIM $CLAIM_TAG: k4c glm hip start batch port $PORT $(date '+%H:%M:%S %Z')"
echo "$CLAIM_LINE" >> "$STATUS"
echo "claimed: $CLAIM_LINE"

sudo -n systemctl stop saguaro
STOPPED_PROD=1
echo "production stopped"

DMESG_BEFORE=$(dmesg_faults "$OUT/dmesg_before.txt")
echo "dmesg amdgpu-fault lines before: $DMESG_BEFORE ($OUT/dmesg_before.txt)"

for i in $(seq 1 "$N_FIXED"); do run_start fixed "$i" "$FIXED_EXE"; done
for i in $(seq 1 "$N_CONTROL"); do run_start beta "$i" "$BETA_EXE"; done

DMESG_AFTER=$(dmesg_faults "$OUT/dmesg_after.txt")
echo "dmesg amdgpu-fault lines after: $DMESG_AFTER ($OUT/dmesg_after.txt)"

sudo -n systemctl start saguaro
STOPPED_PROD=0
echo "production restarted"

grc=0
grep -vxF "$CLAIM_LINE" "$STATUS" > "$STATUS.k4c.$$" || grc=$?
if [ "$grc" -le 1 ]; then cat "$STATUS.k4c.$$" > "$STATUS" || true; fi
rm -f "$STATUS.k4c.$$"
CLAIM_LINE=""
echo "CLAIM removed"

# ---- the verdict ----------------------------------------------------------------------------------------
{
    echo "== k4c GLM HIP start batch, $(date) =="
    echo "fixed build: $FIXED_EXE"
    echo "control:     $BETA_EXE"
    echo "dmesg amdgpu-fault lines: before $DMESG_BEFORE, after $DMESG_AFTER"
    echo
    cat "$OUT/summary.tsv"
} | tee "$OUT/summary.txt"

OK_FIXED=$(awk -F'\t' '$1=="fixed" && $3=="OK"' "$OUT/summary.tsv" | wc -l)
HIP700=$(grep -lE 'hip 700' "$OUT"/engine_fixed_*.log 2>/dev/null | wc -l || true)
echo
if [ "$OK_FIXED" = "$N_FIXED" ] && [ "$HIP700" = 0 ]; then
    echo "PASS: $OK_FIXED/$N_FIXED fixed starts OK (ready + the $ASK_WANT answer), no hip 700 in a fixed log"
    exit 0
fi
echo "FAIL: $OK_FIXED/$N_FIXED fixed starts OK, hip 700 in $HIP700 fixed log(s) - see the evidence files and $OUT/summary.txt"
exit 1