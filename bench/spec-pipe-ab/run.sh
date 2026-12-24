#!/usr/bin/env bash
# bench/spec-pipe-ab/run.sh - the spec_pipe default A/B on ONE mangonel T4 pair (PLAN-spec-pipe-default-check
# step 2, issue #17): should `spec_pipe` be ON by default for two-card layer splits?
#
# The tester's 2x P40 numbers (ref/issue-17-tester-results.md, 1.3.11 / UD-Q6_K) are the lead: +26% code,
# +62% first file edit, +17% JSON, +6/+6% at 30K/60K, 0% on 4 chats, reads flat, text identical on/off,
# 620/620 short answers the same.  This is the same set on mangonel's T4s - a different card, a different
# quant (UD-Q4_K_XL), and the setting as it will ship (the config's "settings" block, not an env switch).
#
# WHERE THE PIPE ENGAGES (the enable conditions this run's config must satisfy - generate.cpp's spec_pipe
# block: the setting AND grouped AND --batch-mtp AND two groups AND one stage pair): a two-card layer
# split (gpu [0, 1], one stage pair), an EVEN "parallel" of 2 or more (the auto groups take the most
# divisor of --batch up to one per card, so an odd parallel gives one group and no pipe), --mtp and
# --spec 2+ in the args, and SAGUARO_PIPED_MTP=1 in the env (on a grouped split that is what keeps
# --batch-mtp alive - generate.cpp's groups gate drops it otherwise, with or without the setting).  No
# production config in the tree engages it (mangonel 4x T4: three stage pairs and four groups - "not
# taken"; mortar / Paul / the Mac: one card, no split); the flip's whole reach is a two-card config like
# this one.  The helper (spec_pipe_ab.py check) refuses a config that would not log ACTIVE.
#
# The run (the helper does the loading; this script the protocol):
#   * 3 rounds, arms rotated (round 1 off-then-on, round 2 on-then-off, round 3 off-then-on), a FRESH
#     server per arm - a test copy of the config (tools/card_tests/cardrun.py: its own engine log and
#     session folder under --out, no api_key, the SAGUARO_TEST_EXE build when named) whose ONE difference
#     between arms is settings.spec_pipe (off written explicitly: after the default flip an unset key
#     would mean ON) with SAGUARO_PIPED_MTP=1 over the env on both arms;
#   * every request greedy (temperature 0) with thinking off; the tok/s figures are the engine's own
#     summary lines (the p40_sweep.sh parse);
#   * the loads, one at a time: code / file edit (1st send) / JSON / prose (one chat each, 512 tokens),
#     writing at 30K and 60K context, 4 chats at once (the no-change control - the pipe acts only while
#     ONE conversation decodes alone), 8K and 32K prompt reads; then the short set: 100 questions one at
#     a time (the tester's 620-question set has no script in bench/; 100 is the plan's fallback), built
#     once with their expected answers (weekday, 4-digit products, lookups in a table, sums);
#   * the clocks of the config's cards are locked for the run and given back on exit (sudo; --no-lock-
#     clocks to skip, --dry-run to print the plan and touch nothing).
#
# The output is ONE table like the tester's (medians of the rounds, change %), the exactness line (every
# answer byte-identical off vs on, every round - the gate; a difference FAILS the run) and a PASS/FAIL
# line.  PASS rests on ACTIVE + windows started + identical text; the speed column is the manager's
# decision input for the default flip, not gated.
#
#   CFG=/path/to/two-card-config.json ./bench/spec-pipe-ab/run.sh            # the manager runs this
#   CFG=... ./bench/spec-pipe-ab/run.sh --dry-run                            # the plan, nothing run
#   CFG=... ROUNDS=5 PORT=8096 ./bench/spec-pipe-ab/run.sh --out scratch/spec-pipe-ab-x16
#   SAGUARO_TEST_EXE=/opt/llm/saguaro/build-spec-pipe/qfn/saguaro-qfn ...    # a built engine, not the install's
#
# Needs on the box: the model set up, the two cards free (the script says what else runs on them and
# goes on - the manager chose the window), the port free, sudo for the clock lock.  Everything it writes
# lands under --out (default scratch/spec-pipe-ab; a re-run over the same folder is fine - the helper's
# logs are per arm-round).
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
CFG=${CFG:-}
OUT=scratch/spec-pipe-ab
PORT=8095
ROUNDS=${ROUNDS:-3}
LOCK_CLOCKS=1
DRY=0
while [ $# -gt 0 ]; do
    case "$1" in
        --out) OUT=${2:?--out wants a folder}; shift 2 ;;
        --port) PORT=${2:?--port wants a number}; shift 2 ;;
        --rounds) ROUNDS=${2:?--rounds wants a number}; shift 2 ;;
        --python) PY=${2:?--python wants a path}; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        --no-lock-clocks) LOCK_CLOCKS=0; shift ;;
        *) echo "unknown argument: $1 (see the header)"; exit 1 ;;
    esac
done
[ -n "$CFG" ] || { echo "CFG=/path/to/two-card-config.json is required (the header says its shape)"; exit 1; }
[ -f "$CFG" ] || { echo "CFG=$CFG is not a file"; exit 1; }
case "$OUT" in ""|.|..) echo "--out wants a dedicated folder, not '$OUT'"; exit 1 ;; esac
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
HELPER="$(dirname "$0")/spec_pipe_ab.py"

# the config's cards (the two the split runs on) - the same list the lock and the hint address
GPUS=$("$PY" - "$CFG" <<'PYEOF'
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
print(",".join(str(g) for g in (cfg.get("gpu") or [0])))
PYEOF
)

echo "spec-pipe A/B: config $CFG on :$PORT, cards $GPUS, $ROUNDS rounds, out $OUT"
"$PY" "$HELPER" check --config "$CFG" --port "$PORT"

if [ "$DRY" = 1 ]; then
    echo "-- dry run: nothing is run.  The schedule:"
    for r in $(seq 1 "$ROUNDS"); do
        if [ $((r % 2)) -eq 1 ]; then order="off on"; else order="on off"; fi
        echo "   round $r: $order (a fresh server per arm)"
    done
    echo "   then: the table (medians of $ROUNDS rounds), the exactness gate, the PASS/FAIL line"
    if [ "$LOCK_CLOCKS" = 1 ]; then
        echo "-- the clock lock (sudo; given back on exit), by hand if you prefer:"
        for ci in ${GPUS//,/ }; do
            echo "     sudo nvidia-smi -lgc <max>,<max> -i $ci   (the SM clock; -rmc/-rgc afterwards)"
        done
    fi
    exit 0
fi

# what else is on the cards: said, not refused - the manager chose the window
echo "-- the cards' compute apps now (the run goes on regardless):"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>/dev/null | sed 's/^/   /' || true

LOCK_DONE=""   # what was taken, PER CARD ("card:lgc" / "card:rmc"): a card's successful lock never overwrites
               # another card's, and nothing is given back on a card the run did not lock (p40_sweep.sh's rule)
unlock_clocks() {
    [ -n "$LOCK_DONE" ] || return 0
    echo "-- giving the cards back their default clocks (took:$LOCK_DONE)"
    for tok in $LOCK_DONE; do
        ci=${tok%%:*}; kind=${tok##*:}
        if [ "$kind" = lgc ]; then sudo nvidia-smi -rgc -i "$ci" 2>&1 | sed 's/^/   /' || true
        else sudo nvidia-smi -rmc -i "$ci" 2>&1 | sed 's/^/   /' || true; fi
    done
}
trap unlock_clocks EXIT

if [ "$LOCK_CLOCKS" = 1 ]; then
    for ci in ${GPUS//,/ }; do
        msm=$(nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits -i "$ci" | tr -d ' ')
        out=$(sudo nvidia-smi -lgc "$msm,$msm" -i "$ci" 2>&1) && \
            LOCK_DONE="${LOCK_DONE:+$LOCK_DONE }${ci}:lgc" || \
            { echo "   the SM clock was not locked on $ci (rc from: $out) - the table's figures carry no clock claim"; }
        mmem=$(nvidia-smi --query-gpu=clocks.max.mem --format=csv,noheader,nounits -i "$ci" | tr -d ' ')
        if sudo nvidia-smi -lmc "$mmem,$mmem" -i "$ci" >/dev/null 2>&1; then
            LOCK_DONE="${LOCK_DONE:+$LOCK_DONE }${ci}:rmc"
        else
            echo "   the memory clock was not locked on $ci (many Tesla boards refuse -lmc); the recorded figures stand"
        fi
    done
    echo "-- clocks locked: ${GPUS} at their maximums (given back on exit)"
else
    echo "-- clocks NOT locked (--no-lock-clocks): the figures carry no clock claim"
fi

"$PY" "$HELPER" shortset --out "$OUT/shortset.json"

for r in $(seq 1 "$ROUNDS"); do
    # arms rotated: odd rounds off-then-on, even rounds on-then-off (a warming card or a neighbour's job
    # cannot favour one arm)
    if [ $((r % 2)) -eq 1 ]; then order="off on"; else order="on off"; fi
    for arm in $order; do
        echo "== round $r, arm $arm: a fresh server on :$PORT =="
        "$PY" "$HELPER" run-arm --config "$CFG" --arm "$arm" --round "$r" --port "$PORT" \
            --out "$OUT/round-$r/$arm" --shortset "$OUT/shortset.json" --python "$PY"
    done
done

"$PY" "$HELPER" table --out "$OUT" --rounds "$ROUNDS" --config "$CFG"