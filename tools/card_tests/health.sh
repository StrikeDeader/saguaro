# tools/card_tests/health.sh - the readiness probe the card tests share (PLAN-p124t2): GET /health as one word.
# Plus the two shared helpers PLAN-g4-pressure-cleanup adds: step_sessions_clean (the step's own session saves
# go when the step ends, --keep-work keeps them) and step_room_check (the disk-space pre-check: refuse under
# (expected + margin) free instead of a misleading FAIL mid-run).
#
# serve/server.py answers on the port from the first second of every start (its "starting" service, issue #20):
#   while the engine loads   503 {"status": "loading", ...}
#   the model failed to load 503 {"status": "failed", "error": ...}   (LoadState.fail / LoadState.health - the
#       process then STANDS with the page that says what went wrong, so a readiness poll that only takes a 200
#       as ready waits its full 20 min through a dead engine, the cards idle)
#   the model is there       200 (the real Service has taken the port over)
#
#   . "$(dirname "$0")/health.sh"                       # from a script in tools/card_tests/, after its cd to ROOT
#   case "$(health_status "$PORT")" in
#       ready)  ... break ;;                            # the API is up
#       failed) ... exit 1 ;;                           # stop at once: print the server log's last 20 lines
#       loading) ... ;;                                 # keep waiting: still starting, or nothing answers the
#                                                       # port yet - a dead server process is the loop's own
#                                                       # kill -0 check, never a /health answer
#   esac
#
# Needs curl.  Tested without a card or a model by tools/test_card_tools.py (a fake /health answering each state).

health_status() {   # $1: the port -> prints "ready", "loading" or "failed"; nothing else, always exit 0
    local out code body
    out=$(curl -s -m 5 -w '\n%{http_code}' "http://127.0.0.1:$1/health" 2>/dev/null) || { echo loading; return 0; }
    code=${out##*$'\n'}
    body=${out%$'\n'*}
    if [ "$code" = "200" ]; then
        echo ready
    elif printf '%s' "$body" | grep -qE '"status"[[:space:]]*:[[:space:]]*"failed"'; then
        echo failed
    else
        echo loading
    fi
}

# The card hold (PLAN card-hold): the test holds the cards for as long as THIS script runs - every production start
# on the box (llama-swap's, systemd's) refuses at once instead of loading into them; the hold ends with the
# script's process (however it ends - a kill -9 too) or after CARD_HOLD_FOR (default 6h), whichever is first.  The
# token goes into the environment, so the script's own test servers pass the hold.  A hold someone else has: the
# script stops here (their cards).  Call once, after PYTHON is set:   card_hold_take "<who>" "<reason>" [cards]
_CARD_HOLD_PY="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/card_hold.py"
card_hold_take() {
    local tok
    if [ -n "${SAGUARO_HOLD_TOKEN:-}" ]; then return 0; fi   # (a parent run's hold already covers this one)
    tok=$("${PYTHON:-python3}" "$_CARD_HOLD_PY" take --who "$1" --reason "$2" --cards "${3:-all}" \
          --for "${CARD_HOLD_FOR:-6h}" --pid $$) || { echo "the cards are not this test's - stopping" >&2; exit 1; }
    export SAGUARO_HOLD_TOKEN="$tok"
}

# The step's own session saves (PLAN-g4-pressure-cleanup): a step that points an engine at its own session dir
# (a test copy's --session-dir / *_SLOT_DIR under its --out folder) deletes that dir when the step ends - PASS
# or FAIL - the logs, the prompts and the JSON stay under the step's folder.  12-22: the G4 mortar-pressure step
# left 124 GB of saves in ~/.cache/saguaro-p3-exit/g4/mortar-pressure/sessions and the 12-18 CB2 run 86 GB in
# <install>/scratch/cb2-pressure/sessions - a full disk then failed g4-saves ("auto session cap 0 MiB").
# --keep-work keeps them.  Call from the step's cleanup (the EXIT trap):
#   step_sessions_clean "$DIR" "${KEEP_WORK:-}"
step_sessions_clean() {   # $1: the step's folder whose sessions/ goes; $2: non-empty (KEEP_WORK=1) -> keep
    [ -n "${2:-}" ] && return 0
    local d="$1/sessions"
    [ -d "$d" ] || return 0
    rm -rf "$d" 2>/dev/null || true
    if [ -d "$d" ]; then
        echo "NOTE: $d could not be removed (the engine may still hold it) - remove it by hand"
    else
        echo "NOTE: the step's session saves are deleted ($d); the logs, prompts and JSON stay under $1"
    fi
    return 0
}

# The disk-space pre-check (PLAN-g4-pressure-cleanup): before a step that writes session saves starts, the
# filesystem holding the step's folder must hold the step's expected session saves plus a margin - refuse with
# the numbers (exit 1) instead of a misleading FAIL mid-run, when the session saves refuse on a full disk
# (12-22: g4-saves failed "auto session cap 0 MiB" on a disk the pressure step had filled).  Call before
# anything the step writes:   step_room_check "$DIR" "$EXPECT_MIB" "$MARGIN_GIB"
step_room_check() {   # $1: the step's folder; $2: the expected session saves, MiB; $3: the margin, GiB
    local dir="$1" expect_mib="$2" margin_gib="$3" free_kib need_kib
    mkdir -p "$dir" 2>/dev/null || true   # (df reads the filesystem through it; a refusing run leaves the
                                          # folder - the step's own rm -rf runs after this check)
    free_kib=$(df -Pk "$dir" 2>/dev/null | awk 'NR==2 {print $4}')
    case "$free_kib" in ''|*[!0-9]*) free_kib=0;; esac
    need_kib=$(( (expect_mib + margin_gib * 1024) * 1024 ))
    if [ "$free_kib" -lt "$need_kib" ]; then
        echo "REFUSED: the filesystem holding $dir has $((free_kib / 1024)) MiB free; the step needs its expected session saves (${expect_mib} MiB) plus ${margin_gib} GiB of margin ($((need_kib / 1024)) MiB) - the session saves would refuse mid-run on a full disk (the 12-22 shape: \"auto session cap 0 MiB\").  Fix: free space on that filesystem (a step's own session saves go when the step ends - the 124 GB / 86 GB leftovers are what filled the disk), or name a smaller EXPECT_MIB for this box"
        exit 1
    fi
    echo "NOTE disk: $dir has $((free_kib / 1024)) MiB free (the step expects ${expect_mib} MiB of session saves + ${margin_gib} GiB margin)"
    return 0
}
