#!/usr/bin/env bash
# tools/card_tests/minp_sweep.sh - minp-134: is --spec-min-p 0.7 the right default on every backend?
# (the sq4 RX 9070 XT note that started it: dropping the floor bought +10% decode, solo - the shrink it turns off
# is the one thing between the fixed verify window and the drafter's own confidence).  One host, the install's OWN
# config copied to a spare port, and --spec-min-p armed off / 0.5 / 0.7 - interleaved twice, the second pass in the
# reverse order so a box that drifts over the hour favours no arm - measured with the sq4 harness: one user,
# reasoning effort low, 900-token answers x10 (ANSWERS= / MAXTOK= / EFFORT= to change the shape), its OWN sessions
# dir per run, plus a 2-at-once run (two conversations decoding together, which is what the engine's batch window
# and the t_rule floor act on).  The report is decode median + range and the draft acceptance per arm - the figures
# the engine itself measured, read from each answer's own `timings` (predicted_per_second, draft_n,
# draft_n_accepted - the same fields the server's /v1/status shows, so they are the solo request's AND the batch
# slot's, on every backend saguaro-qfn runs on: CUDA, HIP, Metal).
#
#   CFG=/path/to/saguaro-qwen4-<quant>.json ./tools/card_tests/minp_sweep.sh
#   CFG=... ./tools/card_tests/minp_sweep.sh --dry-run            # the plan (arms, rounds, runs, wall) only
#   CFG=... ./tools/card_tests/minp_sweep.sh --report-only        # the tables from a finished or lost run's runs.jsonl
#   CFG=... ./tools/card_tests/minp_sweep.sh --out DIR            # the run's folder; the default is OUTSIDE the
#                                                                 # tree the script runs from, under
#                                                                 # ${XDG_CACHE_HOME:-$HOME/.cache}/saguaro-minp/<time>
#                                                                 # (a sweep run from an install wrote 189 GB into
#                                                                 # it on 12-02; an --out inside a tree that has a
#                                                                 # saguaro-*.json next to saguaro.py is refused)
#   CFG=... PORT=8095 ./tools/card_tests/minp_sweep.sh            # another spare port (default 8091)
#   CFG=... ROUNDS=4 ./tools/card_tests/minp_sweep.sh             # more interleaved passes (default 2)
#   CFG=... PARALLEL=2 ./tools/card_tests/minp_sweep.sh           # force the engine's batch slots (the config's own
#                                                                 # "parallel" is kept when this is not set)
#
# The arms.  "off" REMOVES --spec-min-p from the copied config's args - the engine's own default is 0.0, which is
# the no-shrink window: every round verifies the full S_mtp = min(--mtp-max-t, --spec) tokens.  0.5 / 0.7 set the
# floor the way the setup writes it: the window starts at 1 token and grows while the last draft's probability
# clears the floor (engines/qfn's generate.cpp solo loop and the batch slots' t_rule), so a floor ABOVE the
# product default tightens it and "off" is the loosest setting the engine has.  The config must carry --mtp: with
# no drafter every window is one token and the floor changes nothing, so both arms would measure the same code and
# the sweep refuses it (the p40_sweep rule).  The engine is checked, not assumed: every run's gate reads the engine
# log's own "engine started:" line - the full command line the server writes at the start - and fails the run when
# it does not carry the armed value (an arm that never took effect can never pose as a measured result).
#
# The runs.  Per round, per arm (forward order off 0.5 0.7, the reverse on even rounds): one solo run, then one
# 2-at-once run - a fresh server per run on the spare port, its own engine log and its own sessions folder, which
# goes the moment that run's server stops (the 12-02 lesson: sessions folders stay only under the run's folder, and
# even those are removed here; the logs, the test configs and runs.jsonl stay).  A run already in runs.jsonl is
# skipped, so an interrupted sweep resumes (FRESH=1 starts over); --report-only reads whatever is there.  A resume
# only resumes THIS sweep's runs (PLAN-g1-no-stale-resume): every line carries the tree, the config and the engine
# build that recorded it, and the lines of another tree, config or build - or any line under FRESH=1 - are moved
# under <out>/stale/<time>/ before the first run and never reused.
#
# What is measured.  Each answer's own `timings` from the server: predicted_per_second (the engine's decode clock -
# generated tokens over decode ms, the same figure the engine's summary line prints), draft_n_accepted / draft_n
# (the MTP drafts the window offered and kept for that request).  Per arm: the decode MEDIAN and the RANGE over
# every answer of every run of that arm, the acceptance as accepted/offered summed over the arm, and the median's
# delta against the off arm.  The per-round medians print beside the table - the round-to-round spread IS the box's
# noise floor, and a delta under it is a tie, not a win.  The 2-at-once table adds the total (sum of generated over
# the phase's wall), which is what two conversations actually buy.  When the config's "parallel" is under 2 the
# phase prints a note and measures two conversations the server SERIALIZES - still a number, not the concurrency -
# and PARALLEL=2 forces the batch slots for the whole sweep.
#
# What it touches: a TEST COPY of the given config (its own port, its own engine log, its own sessions folder per
# run, no api_key, idle_unload_s 0 so nothing unloads between a run's own answers) under --out.  The live box's
# config, log and sessions are only read.  The cards are the config's own gpu list, passed through untouched - no
# card guard, no nvidia-smi: the sweep is backend-agnostic (the config's backend decides), and it never changes a
# clock, a switch or an env of the box's own.  Production is the manager's to schedule: this runs in a card window,
# on the spare port, and the port must be free before every run (a held one stops the sweep).
#
# Needs curl and a python (the install's venv by default, else python3); the model already set up.  Rough wall:
# the load plus ANSWERS x MAXTOK tokens per user per run - 12 runs (ROUNDS=2) is about an hour on a box that
# decodes sq4 at 60 tok/s, and ROUNDS= / ANSWERS= scale it.
set -u -o pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT_DIR" || exit 1
. "$(dirname "${BASH_SOURCE[0]}")/health.sh"   # readiness: ready / loading / failed

OUT=${XDG_CACHE_HOME:-$HOME/.cache}/saguaro-minp/$(date -u +%Y%m%d-%H%M%S)
PORT=${PORT:-8091}
PYTHON=${PYTHON:-}
if [ -z "$PYTHON" ]; then                      # the install's venv where there is one, else whatever python3 is
    for p in /opt/llm/saguaro/.venv/bin/python python3 python; do
        command -v "$p" >/dev/null 2>&1 && { PYTHON=$p; break; }
    done
fi
ROUNDS=${ROUNDS:-2}                            # interleaved passes; even passes run the reverse order
ANSWERS=${ANSWERS:-10}                         # answers per user per run (the sq4 harness's x10)
MAXTOK=${MAXTOK:-900}                          # tokens the harness asks for per answer
EFFORT=${EFFORT:-low}                          # the request's reasoning_effort (the sq4 harness's "low")
REQ_TIMEOUT=${REQ_TIMEOUT:-3600}               # one answer's budget: a slow box's 900 tokens plus its reads
READY_S=${READY_S:-1800}                       # the model-load budget per run
FRESH=${FRESH:-0}
STAMP_JSON=                                 # this sweep's identity (tree / config / engine build), stamped_batch()'s
PARALLEL=${PARALLEL:-}                         # set: the test configs' "parallel" (the engine's --batch)
CFG_SRC=${CFG:-}
DRY=0
REPORT_ONLY=0
while [ $# -gt 0 ]; do
    case "$1" in
        --out) OUT=${2:?--out wants a folder}; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        --report-only) REPORT_ONLY=1; shift ;;
        *) echo "unknown argument: $1 (see the header)"; exit 1 ;;
    esac
done
case "$OUT" in ""|.|..) echo "--out wants a dedicated folder, not '$OUT'"; exit 1 ;; esac

ARMS="off 0.5 0.7"
DIR=$OUT
RUNS=$DIR/runs.jsonl
ELOG=                                          # the current run's engine log (run_one gives every run its own)

say() { printf '\n== %s\n' "$*"; }
fail() { echo "FAIL: $*" >&2; report; exit 1; }

is_install_tree() {   # saguaro.py with a saguaro-*.json beside it: that is an install (the p40_sweep guard, same reason)
    local d=$1
    [ -f "$d/saguaro.py" ] || return 1
    ls "$d"/saguaro-*.json >/dev/null 2>&1
}
out_in_install() {   # out_in_install <path>: the path itself or any parent an install?  prints that tree (name walk)
    local p=$1 d
    case "$p" in /*) : ;; *) p=$ROOT_DIR/$p ;; esac
    p=${p%/}
    d=$p
    while :; do
        is_install_tree "$d" && { printf '%s\n' "$d"; return 0; }
        [ "$d" = "/" ] && break
        d=${d%/*}
        [ -n "$d" ] || d=/
    done
    return 1
}
if INSTALL=$(out_in_install "$OUT"); then
    {
        echo "--out $OUT is inside the install $INSTALL (saguaro.py with a saguaro-*.json beside it): the 12-02"
        echo "sweep filled an install like that with 189 GB. Point --out outside the tree."
    } >&2
    exit 1
fi

cfg_facts() {   # the config's own facts, and the two refusals: not the QFN engine, or no drafter (the floor is inert
                # there - both arms would measure the same code, the p40_sweep rule).  Prints the facts on success.
    "$PYTHON" - "$CFG_SRC" <<'PY'
import json, os, sys
try:
    cfg = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception as e:
    sys.exit("the config does not read: %s" % e)
args = list(cfg.get("args") or [])
exe = os.path.basename(str(cfg.get("exe") or ""))
if not exe.startswith("saguaro-qfn"):
    sys.exit("the config's engine is '%s', not saguaro-qfn*: this sweep arms --spec-min-p, which the QFN engine's "
             "MTP window sizing reads (engines/qfn's generate.cpp) - point CFG= at a saguaro-qfn config" % (exe or "?"))
if "--mtp" not in args:
    sys.exit("the config has no --mtp: with no drafter every verify window is one token and --spec-min-p changes "
             "nothing, so the off and on arms would measure the same code - the sweep refuses it (the p40_sweep rule)")
i = args.index("--spec-min-p") if "--spec-min-p" in args[:-1] else -1
cur = args[i + 1] if i >= 0 else "(absent - the engine's 0.0)"
print("engine: %s   model: %s   backend: %s   gpu: %s" % (exe, cfg.get("model_name") or "?",
      cfg.get("backend") or "?", cfg.get("gpu") if cfg.get("gpu") is not None else "(the box's)"))
print("parallel: %s   the config's own --spec-min-p: %s   --spec: %s" % (
      cfg.get("parallel") if cfg.get("parallel") is not None else "(the server's)",
      cur, args[args.index("--spec") + 1] if "--spec" in args[:-1] else "(absent)"))
PY
}

already_ran() {   # already_ran <arm> <round> <phase>: is this run already in runs.jsonl AND of THIS sweep's
    [ -s "$RUNS" ] || return 1                 # tree / config / engine build?  (the line is PARSED, not grepped:
    "$PYTHON" - "$RUNS" "$1" "$2" "$3" "${STAMP_JSON:-}" <<'PY' 2>/dev/null || return 1   # matching with spaces
import json, sys                               # would silently stop resuming the day)
runs_path, arm, rnd, phase, stamp_json = sys.argv[1:6]
try:
    stamp = json.loads(stamp_json) if stamp_json.strip() else None
except ValueError:
    stamp = None
for line in open(runs_path, encoding="utf-8"):
    line = line.strip()
    if not line:
        continue
    try:
        r = json.loads(line)
    except Exception:
        continue
    if r.get("arm") == arm and str(r.get("round")) == rnd and r.get("phase") == phase:
        if stamp is None:                       # no identity to compare: the old rule (a NOTE said so at start)
            sys.exit(0)
        got = r.get("stamp") if isinstance(r.get("stamp"), dict) else {}
        if all(str(got.get(k) or "") == str(stamp.get(k) or "") for k in ("tree", "config", "build")):
            sys.exit(0)                         # this sweep's own run: kept
        sys.exit(1)                             # another tree's / config's / build's: run it again
sys.exit(1)
PY
}

report() {   # the tables out of runs.jsonl (also what a FAIL leaves behind)
    [ -s "$RUNS" ] || { echo "(no runs yet in ${RUNS:-unset})"; return 0; }
    "$PYTHON" -c "" 2>/dev/null || { echo "(cannot print the table: '$PYTHON' does not run - the raw lines are in $RUNS)"
                                     return 0; }
    "$PYTHON" - "$RUNS" "$ANSWERS" "$MAXTOK" <<'PY'
import json, statistics, sys
runs_path, answers, maxtok = sys.argv[1], sys.argv[2], sys.argv[3]
runs = [json.loads(l) for l in open(runs_path, encoding="utf-8") if l.strip()]
ARMS = ["off", "0.5", "0.7"]

def med(v):
    return statistics.median(v) if v else None

def fmt(v, p=1):
    return ("%" + "." + str(p) + "f") % v if v is not None else "-"

def pct(a, b):
    return 100.0 * a / b if b else None

for phase, users in (("solo", 1), ("two", 2)):
    rows = [r for r in runs if r.get("phase") == phase]
    if not rows:
        continue
    label = ("solo: 1 user x %s answers of %s tokens, effort %s" % (answers, maxtok, "low")) if phase == "solo" \
        else ("2 at once: %s users x %s answers of %s tokens" % (users, answers, maxtok))
    print("\n== %s ==" % label)
    head = "arm".ljust(8) + "runs".rjust(6) + "dec median".rjust(12) + "dec range".rjust(18) \
        + "accept %".rjust(10) + "vs off".rjust(9) + ("total tok/s".rjust(13) if phase == "two" else "")
    print(head)
    print("-" * len(head))
    base = None
    for arm in ARMS:
        rs = [r for r in rows if r.get("arm") == arm]
        if not rs:
            continue
        dec = [d for r in rs for d in (r.get("dec") or []) if d]
        acc = sum(r.get("acc") and sum(a for a in r["acc"] if a is not None) or 0 for r in rs)
        off = sum(r.get("off") and sum(o for o in r["off"] if o is not None) or 0 for r in rs)
        m = med(dec)
        if arm == "off":
            base = m
        rng = ("%s-%s" % (fmt(min(dec)), fmt(max(dec)))) if dec else "-"
        line = arm.ljust(8) + str(len(rs)).rjust(6) + fmt(m).rjust(12) + rng.rjust(18) \
            + (fmt(pct(acc, off)) if off else "-").rjust(10)
        line += (("%+.1f%%" % (100.0 * (m / base - 1.0))) if (m and base) else "-").rjust(9)
        if phase == "two":
            gens = [g for r in rs for g in (r.get("gen") or []) if g]
            walls = [r["wall_s"] for r in rs if r.get("wall_s")]
            tot = sum(gens) / sum(walls) if gens and walls else None
            line += fmt(tot).rjust(13)
        print(line)
        per_round = []
        for rnd in sorted({r.get("round") for r in rs}):
            dm = med([d for r in rs if r.get("round") == rnd for d in (r.get("dec") or []) if d])
            per_round.append("r%s %s" % (rnd, fmt(dm)))
        print("      per round: " + "   ".join(per_round) + "   (the round-to-round spread is the box's noise floor)")
    if base:
        print("\ndelta vs off is this table's arm decode median over the off arm's; a delta under the per-round "
              "spread is a tie.")
    if phase == "two":
        print("\ntotal tok/s is the phase's generated tokens over its wall - what the two conversations together buy;")
        print("with the config's parallel under 2 the server serialized them and the note in the run log says so.")

print("\nper run (every run in the table passed its arm gate - the engine started with the armed value):")
for r in sorted(runs, key=lambda r: (str(r.get("round")), ARMS.index(r.get("arm")) if r.get("arm") in ARMS else 9,
                                     r.get("phase", ""))):
    dec = [d for d in (r.get("dec") or []) if d]
    print("  r%-2s %-4s %-5s  %s answers  dec median %s  wall %.0f s" % (
        r.get("round"), r.get("arm"), r.get("phase"), len(dec), fmt(med(dec)), r.get("wall_s") or 0))
PY
}

[ "$REPORT_ONLY" = 1 ] && { report; exit 0; }
[ -n "$CFG_SRC" ] || { echo "CFG=/path/to/saguaro-<model>.json is required (see the header)"; exit 1; }
[ -f "$CFG_SRC" ] || { echo "no config at $CFG_SRC"; exit 1; }
[ -n "$PYTHON" ] || { echo "no python found (set PYTHON=)"; exit 1; }

say "the config"
cfg_facts || exit 1

TOTAL=$(( ROUNDS * 3 * 2 ))                   # 3 arms x 2 phases per round
LOAD_EST=240                                  # the load: a generous per-run budget for the estimate
DECODE_EST=$(( ANSWERS * MAXTOK / 60 ))       # ~60 tok/s: the estimate's pace, not a promise
RUN_EST=$(( LOAD_EST + DECODE_EST ))
TWO_EST=$(( LOAD_EST + 2 * ANSWERS * MAXTOK / 75 ))
WALL_MIN=$(( (ROUNDS * 3 * RUN_EST + ROUNDS * 3 * TWO_EST) / 60 ))

say "the plan"
printf 'arms: %s   rounds: %s (even rounds run the reverse order)   runs: %s   port: %s   out: %s\n' \
    "$ARMS" "$ROUNDS" "$TOTAL" "$PORT" "$OUT"
printf 'harness: %s answers of %s tokens per user, reasoning effort %s, its own sessions dir per run; the 2-at-once\n' \
    "$ANSWERS" "$MAXTOK" "$EFFORT"
printf '  phase runs two conversations together.  Figures: each answer'"'"'s own timings (the engine'"'"'s decode clock\n'
printf '  and the MTP drafts), reported per arm as decode median + range and acceptance.\n'
[ -n "$PARALLEL" ] && printf 'parallel: %s forced into every test config (the config'"'"'s own is kept otherwise)\n' "$PARALLEL"
printf 'rough wall: about %d min (%s runs x the load + the answers; ROUNDS= / ANSWERS= scale it)\n' \
    "$WALL_MIN" "$TOTAL"
[ "$DRY" = 1 ] && exit 0

mkdir -p "$DIR/cfg" || fail "cannot write $DIR"
stamped_batch() {   # PLAN-g1-no-stale-resume: this sweep's own identity, and the rule that keeps a resume from
                    # resuming somebody else's runs.  Every runs.jsonl line carries it (measure() stamps the
                    # line), and before the first run the lines of ANOTHER tree, config or engine build - or
                    # every line under FRESH=1 - are moved under $DIR/stale/<time>/ and never reused, so a sweep
                    # never reports another build's numbers as its own.  A tree without
                    # tools/card_tests/batch_stamp.py leaves the sweep unstamped and says so.
    STAMP_JSON=$("$PYTHON" tools/card_tests/batch_stamp.py stamp --config "$CFG_SRC" 2>/dev/null) || STAMP_JSON=
    if [ -z "$STAMP_JSON" ]; then
        echo "NOTE: tools/card_tests/batch_stamp.py did not run - this sweep cannot stamp its runs, so a resume"
        echo "      cannot tell whose runs they are.  FRESH=1 to start over."
        return 0
    fi
    local args=(--runs "$RUNS" --config "$CFG_SRC")
    [ "$FRESH" = 1 ] && args+=(--fresh)
    local out
    out=$("$PYTHON" tools/card_tests/batch_stamp.py split "${args[@]}" 2>/dev/null) || {
        echo "NOTE: $RUNS could not be split by identity - it is left as it is; FRESH=1 to start over"
        return 0; }
    printf '%s\n' "$out" | "$PYTHON" -c 'import json, sys; print(json.load(sys.stdin)["note"])' \
        || printf '%s\n' "$out"
}
stamped_batch

port_pids() {   # whatever still holds the port (a previous run's server outlived its launcher)
    ss -ltnp 2>/dev/null | grep ":$PORT " | grep -oE "pid=[0-9]+" | cut -d= -f2
    lsof -nP -t -i "TCP:$PORT" -s TCP:LISTEN 2>/dev/null
    true
}

cleanup() {   # the port is ours again: this run's server and whatever still holds it
    [ -f "$DIR/serve.pid" ] || return 0
    kill "$(cat "$DIR/serve.pid")" 2>/dev/null
    local p
    for p in $(port_pids); do kill "$p" 2>/dev/null; done
    true
}

sessions_cleanup_all() {   # every sessions.* folder this sweep made (the engines are stopped, nothing reads them)
    [ -n "${DIR:-}" ] && [ -d "$DIR" ] || return 0
    rm -rf "$DIR"/sessions.*
    true
}

finish() {   # the EXIT path: the port, then every session folder (idempotent: the traps and EXIT both run it)
    cleanup
    sessions_cleanup_all
}
card_hold_take "minp_sweep.sh" "card test minp_sweep.sh"   # (PLAN card-hold: production stays off the cards)
trap finish EXIT
trap 'finish; exit 130' INT
trap 'finish; exit 143' TERM

write_cfg() {   # write_cfg <file> <arm> <round> <phase> <sessdir>: the config's own copy with only what a test run
                # needs changed - the spare port, this run's log and sessions folder, no api_key, no idle unload -
                # and the arm's --spec-min-p: "off" REMOVES the flag (the engine's default 0.0 is the no-shrink
                # window), a value replaces or appends it.  Everything else is the install's own.
    "$PYTHON" - "$CFG_SRC" "$1" "$2" "$3" "$4" "$5" "$ELOG" "$PORT" "$PARALLEL" <<'PY' || fail "could not write the test config"
import json, pathlib, sys
src, dst, arm, rnd, phase, sess, log, port, parallel = sys.argv[1:10]
cfg = json.load(open(src, encoding="utf-8"))
args = list(cfg.get("args") or [])
if "--session-dir" in args:
    args[args.index("--session-dir") + 1] = sess
else:
    slot = [k for k in (cfg.get("env") or {}) if k.endswith("_SLOT_DIR")]
    for k in slot:
        (cfg.setdefault("env") or {})[k] = sess
    if not slot:
        args += ["--session-dir", sess]
if arm == "off":
    out, skip = [], False
    for a in args:                      # the flag and its value both go: the engine's own default is the no-shrink window
        if skip:
            skip = False
            continue
        if a == "--spec-min-p":
            skip = True
            continue
        out.append(a)
    args = out
else:
    if "--spec-min-p" in args[:-1]:
        args[args.index("--spec-min-p") + 1] = arm
    else:
        args += ["--spec-min-p", arm]
cfg["args"] = args
pathlib.Path(sess).mkdir(parents=True, exist_ok=True)
cfg.pop("api_key", None)                # the sweep's server is local, on its own port: no key to send, none to print
cfg["log"] = log                        # the engine's stderr: the start narrator and the summary lines land here
cfg["port"] = int(port)
cfg["idle_unload_s"] = 0                # nothing unloads between a run's own answers
if parallel:
    cfg["parallel"] = int(parallel)
json.dump(cfg, open(dst, "w", encoding="utf-8"), indent=1)
PY
}

arm_gate() {   # arm_gate <engine-log> <arm>: the engine's own "engine started:" line (the server writes the full
               # command line to the log at the start) must carry the armed value - the off arm's must NOT carry
               # --spec-min-p at all.  A mismatch fails the run: an arm that never took effect can never pose as a
               # measured result (the p40_sweep marker-line rule, read off the config the engine really started on).
    "$PYTHON" - "$1" "$2" <<'PY'
import sys
path, arm = sys.argv[1], sys.argv[2]
try:
    text = open(path, "r", encoding="utf-8", errors="replace").read()
except OSError as e:
    sys.exit("the engine log does not read: %s" % e)
lines = [l for l in text.splitlines() if "engine started:" in l]
if not lines:
    sys.exit("the engine log has no 'engine started:' line: the engine never started (see the server log)")
toks = lines[-1].split()
i = toks.index("--spec-min-p") if "--spec-min-p" in toks else -1
seen = toks[i + 1] if i >= 0 else None
want = None if arm == "off" else arm
if seen != want:
    sys.exit("the engine started with --spec-min-p %s, the arm armed %s: the config the server read is not the arm's "
             "(last start line: %s)" % (seen if seen is not None else "(absent)", want if want is not None else "(absent)",
                                        lines[-1][:200]))
print("   arm gate: the engine started with --spec-min-p %s" % (seen if seen is not None else "(absent - the engine's 0.0)"))
PY
}

serve_start() {   # serve_start <config> <serve-log> <label>: the port free, the server, the readiness wait
    local cf=$1 slog=$2 label=$3 _
    for _ in $(seq 1 60); do
        [ -z "$(port_pids)" ] && break
        sleep 1
    done
    [ -z "$(port_pids)" ] || fail "port $PORT is still held by $(port_pids | tr '\n' ' ') - stop the server on it first"
    nohup "$PYTHON" -m serve.server --config "$cf" --port "$PORT" >"$slog" 2>&1 &
    echo $! > "$DIR/serve.pid"
    for _ in $(seq 1 $(( READY_S / 5 ))); do
        case "$(health_status "$PORT")" in
            ready) break ;;
            failed) fail "$label: the model failed to load (its error is at the end of $slog)" ;;
        esac
        kill -0 "$(cat "$DIR/serve.pid")" 2>/dev/null || fail "$label: the server died while loading; see $slog"
        sleep 5
    done
    [ "$(health_status "$PORT")" = ready ] || fail "$label: no /health after $READY_S s; see $slog"
}

harness() {   # harness <phase> <users> <arm> <round>: the sq4 harness - one user (or `users` conversations at
              # once), EFFORT reasoning effort, ANSWERS answers of MAXTOK tokens each, in one conversation per user
              # (the turns accumulate: the shape a real user has, and the conversation cache's).  Every answer's own
              # `timings` is the figure: predicted_per_second (the engine's decode clock), draft_n_accepted /
              # draft_n (the MTP drafts), usage.completion_tokens.  One runs.jsonl line per run; a run where no
              # answer reported a decode figure fails (nothing was measured).
    "$PYTHON" - "$PORT" "$1" "$2" "$3" "$4" "$ANSWERS" "$MAXTOK" "$EFFORT" "$REQ_TIMEOUT" "$RUNS" \
              "${STAMP_JSON:-}" <<'PY' || return 1
import json, statistics, sys, threading, time, urllib.request
port, phase, users_n, arm, rnd, answers, maxtok, effort, timeout, runs_path, stamp_json = sys.argv[1:12]
try:
    stamp = json.loads(stamp_json) if stamp_json.strip() else {}
except ValueError:
    stamp = {}
users_n, answers, maxtok, timeout = int(users_n), int(answers), int(maxtok), float(timeout)
MODEL = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=60))["data"][0]["id"]
PROMPTS = [
    "Write a detailed essay of about 700 words explaining how the water cycle works, covering evaporation, "
    "condensation, precipitation and runoff.",
    "Write a detailed essay of about 700 words explaining how a bill becomes a law, covering each stage and who "
    "is involved.",
    "Write a detailed essay of about 700 words explaining photosynthesis, covering the light reactions, the Calvin "
    "cycle and the limiting factors.",
    "Write a detailed essay of about 700 words explaining how an airplane stays aloft, covering lift, thrust, drag "
    "and weight.",
    "Write a detailed essay of about 700 words explaining the causes of ice ages and how scientists study them.",
    "Write a detailed essay of about 700 words explaining how computers represent numbers in binary, covering "
    "integers, floating point and rounding errors.",
    "Write a detailed essay of about 700 words explaining how the immune system fights infection, covering the "
    "innate and the adaptive defenses.",
    "Write a detailed essay of about 700 words explaining how volcanoes form and erupt, covering magma, plate "
    "boundaries and the hazards.",
    "Write a detailed essay of about 700 words explaining how bridges carry loads, covering trusses, suspension "
    "and the materials.",
    "Write a detailed essay of about 700 words explaining how ocean currents move heat around the planet, covering "
    "wind, salinity and the gyres.",
]

def ask(messages):
    body = json.dumps({"model": MODEL, "messages": messages, "temperature": 0,
                       "max_tokens": maxtok, "reasoning_effort": effort}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    c = out["choices"][0]
    t = out.get("timings") or {}
    return {"dec": t.get("predicted_per_second"), "gen": (out.get("usage") or {}).get("completion_tokens"),
            "acc": t.get("draft_n_accepted"), "off": t.get("draft_n"),
            "text": (c.get("message") or {}).get("content") or ""}

def one_user():
    hist, res = [], []
    for i in range(answers):
        msgs = hist + [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}]
        r = ask(msgs)
        res.append(r)
        hist = msgs + [{"role": "assistant", "content": r["text"]}]
        print("   [%s] turn %d/%d: %s tok, dec %s tok/s, drafts %s of %s" % (
            phase, i + 1, answers, r["gen"], r["dec"], r["acc"], r["off"]), flush=True)
    return res

t0 = time.time()
if users_n == 1:
    all_res = [one_user()]
else:
    per = [None] * users_n
    ths = []
    def run(i):
        try:
            per[i] = one_user()
        except Exception as e:   # noqa: BLE001 - the thread's failure surfaces in the join below
            per[i] = e
    for i in range(users_n):
        ths.append(threading.Thread(target=run, args=(i,)))
        ths[-1].start()
    for t in ths:
        t.join()
    bad = [p for p in per if isinstance(p, Exception)]
    if bad:
        sys.exit("a conversation failed: %s" % (bad[0],))
    all_res = per
wall = time.time() - t0
flat = [r for user in all_res for r in user]
dec = [r["dec"] for r in flat if r["dec"]]
if not dec:
    sys.exit("no answer in this run reported a decode figure (timings.predicted_per_second): the server did not "
             "give the engine's own clock, so nothing was measured")
line = {"arm": arm, "round": int(rnd), "phase": phase, "users": users_n, "stamp": stamp,
        "dec": [r["dec"] for r in flat], "gen": [r["gen"] for r in flat],
        "acc": [r["acc"] for r in flat], "off": [r["off"] for r in flat],
        "wall_s": round(wall, 1), "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
with open(runs_path, "a", encoding="utf-8") as f:
    f.write(json.dumps(line) + "\n")
print("   %s done in %.0f s: dec median %s tok/s (range %s-%s), acceptance %s" % (
    phase, wall, statistics.median(dec), min(dec), max(dec),
    ("%d of %d" % (sum(a for a in line["acc"] if a is not None), sum(o for o in line["off"] if o is not None)))
    if any(o for o in line["off"]) else "n/a"))
PY
}

run_one() {   # run_one <arm> <round> <phase>: the copied config, the server, the gate, the harness, the folder back
    local arm=$1 rnd=$2 phase=$3
    if already_ran "$arm" "$rnd" "$phase"; then
        echo "-- $arm round $rnd $phase: already in runs.jsonl from this tree/config/build, kept (FRESH=1 to redo)"
        return 0
    fi
    local cf="$DIR/cfg/$arm-r$rnd-$phase.json" slog="$DIR/serve-$arm-r$rnd-$phase.log"
    ELOG="$DIR/engine-$arm-r$rnd-$phase.log"
    : > "$ELOG"
    local sess="$DIR/sessions.$arm-r$rnd-$phase"
    write_cfg "$cf" "$arm" "$rnd" "$phase" "$sess"
    echo "-- arm $arm round $rnd phase $phase on :$PORT, log $slog"
    serve_start "$cf" "$slog" "arm $arm round $rnd $phase"
    local gate_out
    if ! gate_out=$(arm_gate "$ELOG" "$arm" 2>&1); then
        fail "arm $arm round $rnd $phase: $gate_out"
    fi
    echo "$gate_out"
    if [ "$phase" = two ]; then
        local par
        par=$("$PYTHON" - "$CFG_SRC" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
p = cfg.get("parallel")
print(int(p) if p else 1)
PY
        ) || par=1
        [ "${PARALLEL:-$par}" -ge 2 ] 2>/dev/null || echo "   NOTE: the config's parallel is $par - the two conversations"
        [ "${PARALLEL:-$par}" -ge 2 ] 2>/dev/null || echo "   will be SERIALIZED by the server: this run measures the queue, not the concurrency (PARALLEL=2 forces the batch slots)"
    fi
    harness "$phase" "$([ "$phase" = solo ] && echo 1 || echo 2)" "$arm" "$rnd" \
        || fail "arm $arm round $rnd $phase: the harness failed (no line goes to runs.jsonl for it, so the next start redoes it)"
    cleanup
    rm -f "$DIR/serve.pid"
    sleep 5
    rm -rf "$sess"   # this run's server is stopped and nothing reads the folder again
}

say "the sweep: $ROUNDS interleaved rounds x 3 arms x (solo + 2 at once)"
for r in $(seq 1 "$ROUNDS"); do
    if [ $(( r % 2 )) -eq 1 ]; then order="$ARMS"; else order="0.7 0.5 off"; fi
    for arm in $order; do
        run_one "$arm" "$r" solo
        run_one "$arm" "$r" two
    done
done

say "the tables"
report
echo
RUN_BYTES=$(du -sb "$DIR" 2>/dev/null | cut -f1) || RUN_BYTES=""
[ -n "$RUN_BYTES" ] || RUN_BYTES=$(du -sk "$DIR" 2>/dev/null | awk '{print $1 * 1024}')   # BSD du (the Mac) has no -b
echo "the run folder $DIR holds ${RUN_BYTES:-?} bytes (the sessions.* folders are gone; the"
echo "logs, the test configs and runs.jsonl stay - --report-only reads the tables back out of it)"