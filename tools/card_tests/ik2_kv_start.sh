#!/usr/bin/env bash
# tools/card_tests/ik2_kv_start.sh - PLAN-p125e / p125o card test: does a larger --max-context still cost the
# experts their VRAM tier before a single token is generated (ref/REPORT-p125b-ik2-vram.md), or does the elastic
# start step (SAGUARO_IK2_KV_START) and the preloaded offload tier (b1) keep them where they were - and (P125o,
# the growable K / V a2 / a3) does a conversation that grows past the start step actually run?
#
# It starts a test copy of the server on its own port (default 8092) with its own --session-dir, its own engine log
# and its own config copy (the api_key dropped - the readiness poll and the requests send none), once per context of
# CONTEXTS (default: 32768 and 262144).  Per context it prints the engine's placement lines from its log - the plan
# line ("experts ... K / V cache ... free"), the elastic NOTE ("NOTE context: ... committed ...", with the
# "growable chunks ... runs to the ceiling" wording of the VMM-backed start), the resident / tier / offload / warm
# line, the "kv cache: ... GiB VRAM" figure - the memory the cache takes at the load, which must not follow the
# ceiling - and what /api/context says the conversation's ceiling is.  Then it reads a prompt of READ tokens
# (default 20000, inside the committed start step) and, on a ceiling above GROW, one of GROW tokens (default
# 60000 - past the 32768 start step: on a VMM-backed start this commits the chunks it writes and answers).  At the
# big ceiling it also asks a whole committed start step plus 64 tokens to show what the first stretch past the
# commit answers with (a full answer since a3; a clean "maximum context length" only where the elastic start ran
# without the growable cache).
#
# Where the growth read ran, one more ask follows: a one-line prompt that does NOT continue the conversation - the
# engine must set the grown one aside in host RAM (the park).  That is the round-5 review's item (a): the park
# path read the elastic K / V through the runtime's copy and SIGSEGVs on the mortar's ROCm unless fixed, and a
# row without the switch passes over it (the grow request continues the cache's conversation, so no park fires).
# On the fix the engine log's "set aside" note completes and the ask answers; unfixed the server dies here.  And
# the grow itself is the first evidence a runtime MEMSET over a range lands (the freshly committed span's
# zeroing): a growth read that fails AFTER the log's "pool N gave" line is that memset, not the copy class.
#
# PASS: the 262144 start keeps its experts in VRAM - no "offload: 0 of" line, and the count in VRAM is within 2 % of
# the 32768 row's (the tools/mem_vs_ctx.py rule), with the elastic NOTE or a preloaded "tier:" line as the witness;
# the K / V the two starts lay out reads the same (the "kv cache:" GiB, within 2 % - the ceiling must cost ~0
# until used); the 20K reads complete; and the 60K read not just answers but answers right: its first word is the
# reference's first word, "alpha" (tokens alone are no verdict - a write epilog that lands rows in the wrong place
# still emits tokens).  Where the growth read ran: the conversation switch answered too (HTTP 200) and the engine
# log holds its "set aside" line - the park of the grown conversation survived it.  Where the start says it grows:
# a VMM-backed elastic card; elsewhere the growth is only reported.
#
# Everything it writes lands under its --out folder (default scratch/ik2-kv-start-card); the install's own config,
# log and sessions are never touched (the newest saguaro-ik2 config is only read).  It waits until the port is free
# before starting, and on exit kills whatever still holds it (the engine's child can outlive the launcher).
#
#   ./tools/card_tests/ik2_kv_start.sh                       # port 8092, 32768 vs 262144, a 20K read + a 60K growth read
#   CONTEXTS="32768 65536" ./tools/card_tests/ik2_kv_start.sh
#   GROW=0 ./tools/card_tests/ik2_kv_start.sh                # skip the past-the-start-step read
#   SAGUARO_TEST_EXE=scratch/build-ik2-elastic-2/saguaro-ik2 ./tools/card_tests/ik2_kv_start.sh   # a candidate engine
#
# Needs: Inkling 2 Mini already set up (a saguaro-*.json whose engine is saguaro-ik2), curl + a python (the
# install's .venv is used when present).
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
OUT=scratch/ik2-kv-start-card
while [ $# -gt 0 ]; do
    case "$1" in
        --out) OUT=${2:?--out wants a folder}; shift 2 ;;
        *) echo "unknown argument: $1 (see the header)"; exit 1 ;;
    esac
done
case "$OUT" in ""|.|..) echo "--out wants a dedicated folder, not '$OUT'"; exit 1 ;; esac
PORT=${PORT:-8092}
CONTEXTS=${CONTEXTS:-"32768 262144"}
READ=${READ:-20000}
GROW=${GROW:-60000}
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
CFG_SRC=""
# the sidecars beside a config are filtered out (the name rules of tools/config_names.py: the server's
# conversation labels, the dashboard settings, the live Turbo sidecar and --bench's result are not configs)
for f in $(ls -t saguaro-*.json 2>/dev/null | grep -v -e '\.conv-sessions\.json$' -e '\.shared-settings\.json$' -e '\.turbo\.json$' -e 'saguaro-bench\.json$'); do
    if grep -qE '"[^"]*(saguaro|maya)-ik2"' "$f" 2>/dev/null; then CFG_SRC=$f; break; fi
done
[ -n "$CFG_SRC" ] || { echo "no saguaro-ik2 config here: set Inkling 2 Mini up first (or run from the Saguaro folder)"; exit 1; }
rm -rf "$OUT"; mkdir -p "$OUT"

say() { printf '\n== %s\n' "$*"; }
port_pids() {
    ss -ltnp 2>/dev/null | grep ":$PORT " | grep -oE "pid=[0-9]+" | cut -d= -f2
    lsof -nP -t -i "TCP:$PORT" -s TCP:LISTEN 2>/dev/null
    true
}
cleanup() {
    [ -n "${SRV_PID:-}" ] && { kill "$SRV_PID" 2>/dev/null || true; }
    for p in $(port_pids); do kill "$p" 2>/dev/null || true; done
    true
}
wait_free_port() {
    for _ in $(seq 1 60); do [ -z "$(port_pids)" ] && return 0; sleep 1; done
    echo "port $PORT is still held by $(port_pids | tr '\n' ' ') - stop the server on it first"; exit 1
}

read_prompt() {   # $1 file, $2 tokens of filler, $3 max_tokens
    "$PY" - "$1" "$2" "$3" <<'PYEOF'
import json, sys
f, n, mx = sys.argv[1:4]
filler = (" ".join(["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"]
                   * (int(n) // 10 + 1)))[:int(n) * 5]
json.dump({"model": "m", "temperature": 0, "max_tokens": int(mx),
           "messages": [{"role": "system", "content": f"Reference: {filler}"},
                        {"role": "user", "content": "What is the first word of the reference? Answer in one word."}]},
          open(f, "w", encoding="utf-8"), ensure_ascii=False)
PYEOF
}

ask() {   # $1 file: prints "HTTP <code> <completion_tokens> <seconds> <first word, lowercased>"; never dies
    "$PY" - "$1" "$PORT" <<'PYEOF'
import json, re, sys, time, urllib.error, urllib.request
body = json.load(open(sys.argv[1], encoding="utf-8"))
req = urllib.request.Request(f"http://127.0.0.1:{sys.argv[2]}/v1/chat/completions",
                             data=json.dumps(body, ensure_ascii=False).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time()
try:
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.loads(r.read())
    u = out.get("usage") or {}
    txt = ((out.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    m = re.search(r"[A-Za-z]+", txt)
    print(f"HTTP {r.status} {u.get('completion_tokens', '?')} {time.time() - t0:.1f}s {m.group(0).lower() if m else '-'}")
except urllib.error.HTTPError as e:
    print(f"HTTP {e.code} - {time.time() - t0:.1f}s {e.read().decode()[:200]}")
except urllib.error.URLError as e:   # (the merge review's nit: a refused connection - the server died mid-read -
    print(f"HTTP down - {time.time() - t0:.1f}s {e}")   # must print its line and let the script say so, not crash
PYEOF
}

place() {   # the count of experts the engine said it keeps in VRAM ("3072", "1234", "0", "-" for unknown)
    sed -ne 's/.*resident: every expert in VRAM (\([0-9]*\) copied.*/\1/p; s/.*offload: \([0-9]*\) of [0-9]* experts in VRAM.*/\1/p' "$1" | tail -1
}

# bash 3.2 - the Mac's /bin/bash - has no associative arrays (declare -A): the per-context figures live in
# plain scalars.  The loop's last context's end in the plain ones (the side-by-side's BIG); the first context's
# (SMALL) are captured here, and the grow block's three reset each round, so a context whose grow block did not
# run reads the side-by-side's defaults from them (GROWRES / SWITCHRES "-", PARKED "no" - the unset keys' values).
FIRST_CTX=$(echo "$CONTEXTS" | cut -d" " -f1)
PLACEMENT=- KVGI=- PLACEMENT_S=- KVGI_S=-
GROWABLE=no TIERGAVE=no GROWRES=- SWITCHRES=- PARKED=no
for CTX in $CONTEXTS; do
    GROWRES=- SWITCHRES=- PARKED=no
    wait_free_port
    SESS=$OUT/sessions-$CTX; LOG=$OUT/engine-$CTX.log; SRV=$OUT/server-$CTX.log; CFG=$OUT/config-$CTX.json
    mkdir -p "$SESS"
    "$PY" - "$CFG_SRC" "$CFG" "$PORT" "$SESS" "$LOG" "$CTX" <<'PYEOF'
import json, sys
src, dst, port, sess, log, ctx = sys.argv[1:7]
cfg = json.load(open(src, encoding="utf-8"))
args = [a for a in cfg.get("args", [])]
if "--max-context" in args:                            # the ceiling under test
    args[args.index("--max-context") + 1] = ctx
else:
    args += ["--max-context", ctx]
if "--session-dir" in args:
    args[args.index("--session-dir") + 1] = sess
else:
    _env = cfg.setdefault("env", {})            # (GLM/DS4/ik2 name it in the env: *_SLOT_DIR)
    _slot = [k for k in _env if k.endswith("_SLOT_DIR")]
    for _k in _slot:
        _env[_k] = sess
    # (no session setting at all: nothing to redirect - saguaro-ik2 has no --session-dir, it exits on one)
cfg["args"] = args
cfg["port"] = int(port)
cfg.pop("api_key", None)                               # (a test copy: no key, the readiness poll needs none)
cfg["log"] = log
if __import__("os").environ.get("SAGUARO_TEST_EXE"):   # a build, to test a candidate engine
    cfg["exe"] = __import__("os").environ["SAGUARO_TEST_EXE"]
json.dump(cfg, open(dst, "w", encoding="utf-8"), indent=1)
PYEOF
    say "--max-context $CTX: starting the test copy on port $PORT (the model loads - watch $SRV)"
    "$PY" saguaro.py --config "$CFG" --port "$PORT" > "$SRV" 2>&1 &
    SRV_PID=$!
    trap cleanup EXIT
    for _ in $(seq 1 240); do
        curl -sf -o /dev/null "http://127.0.0.1:$PORT/metrics" 2>/dev/null && break
        kill -0 "$SRV_PID" 2>/dev/null || { echo "the server died; see $SRV"; exit 1; }
        grep -q "the model failed to load" "$SRV" 2>/dev/null && { echo "the model failed to load; see $SRV / $LOG"; exit 1; }
        sleep 5
    done
    curl -sf -o /dev/null "http://127.0.0.1:$PORT/metrics" || { echo "the API did not come up in 20 min; see $SRV"; exit 1; }
    disown "$SRV_PID" 2>/dev/null || true

    say "--max-context $CTX: the engine's load lines"
    grep -E "experts [0-9.]+ GiB, dense weights|NOTE context:|resident: every expert|tier: [0-9]+ of|offload: [0-9]+ of|warm: |kv cache: " "$SRV" "$LOG" 2>/dev/null | sed -e 's/^[^:]*: //' || echo "  (no placement line found - the engine log holds none)"
    say "--max-context $CTX: the ceiling the engine announced"
    curl -sf "http://127.0.0.1:$PORT/api/context" | "$PY" - <<'PYEOF' || echo "  (/api/context did not answer)"
import json, sys
d = json.load(sys.stdin)
print(f"context: {d.get('context')}")
PYEOF
    PLACEMENT=$(place "$LOG")
    [ -n "$PLACEMENT" ] || PLACEMENT=-
    KVGI=$(sed -ne 's/.*kv cache: .*(\([0-9.]*\) GiB VRAM.*/\1/p' "$LOG" | tail -1)
    [ -n "$KVGI" ] || KVGI=-
    grep -q "commits the chunks it writes and runs to the ceiling" "$LOG" 2>/dev/null && GROWABLE=yes || GROWABLE=no
    if [ "$CTX" = "$FIRST_CTX" ]; then PLACEMENT_S=$PLACEMENT; KVGI_S=$KVGI; fi

    say "--max-context $CTX: a $READ-token read (inside the committed start step)"
    read_prompt "$OUT/read-$CTX.json" "$READ" 16
    ask "$OUT/read-$CTX.json"
    if [ "$GROW" -gt 0 ] 2>/dev/null && [ "$GROW" -lt "$CTX" ]; then
        say "--max-context $CTX: a $GROW-token read (past the 32768 start step - the K / V must grow into its chunks)"
        read_prompt "$OUT/grow-$CTX.json" "$GROW" 16
        GROWRES=$(ask "$OUT/grow-$CTX.json")
        echo "$GROWRES"
        say "--max-context $CTX: a conversation switch (the grown one must be set aside, not crash the engine)"
        "$PY" - "$OUT/switch-$CTX.json" <<'PYEOF'   # (the round-5 review's item (a): a prompt sharing no token
import json, sys                                      #  with the reference conversation - the park fires here,
json.dump({"model": "m", "temperature": 0, "max_tokens": 4,   #  and its rows leave the elastic ranges on the fix
           "messages": [{"role": "user", "content": "Reply with the single word: ok"}]},
          open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)
PYEOF
        SWITCHRES=$(ask "$OUT/switch-$CTX.json")
        echo "$SWITCHRES"
        grep -q "set aside" "$LOG" 2>/dev/null && PARKED=yes || PARKED=no
    fi
    if [ "$CTX" != "$FIRST_CTX" ]; then
        say "--max-context $CTX: asking past the committed context (what the first stretch beyond the commit answers with)"
        COMMIT=$(sed -ne 's/.*laid out for the first \([0-9]*\) positions.*/\1/p' "$LOG" | tail -1)
        if [ -n "$COMMIT" ]; then
            read_prompt "$OUT/past-$CTX.json" "$COMMIT" 64   # a full commit of prompt + 64 to generate: past it
            ask "$OUT/past-$CTX.json"
        else
            echo "  (no NOTE context: line - the elastic start was not taken here, nothing is committed short)"
        fi
    fi
    say "--max-context $CTX: the give-back and the expert tier's give-way (a4 / b4, from the engine log)"
    GB=$(grep -E "kv: gave back|expert tier gave way" "$LOG" 2>/dev/null | tail -3 || true)
    if [ -n "$GB" ]; then printf '%s\n' "$GB"; else echo "  (none: nothing was given back and the tier did not give way on this context)"; fi
    grep -qE "expert tier gave way" "$LOG" 2>/dev/null && TIERGAVE=yes || TIERGAVE=no
    say "--max-context $CTX: stopping the test copy"
    kill "$SRV_PID" 2>/dev/null || true   # (the merge review's nit: under set -eu a copy that died early must
    for p in $(port_pids); do kill "$p" 2>/dev/null || true; done   # not take the script down with it at the stop)
    sleep 3
done

say "the two contexts side by side"
SMALL=$(echo "$CONTEXTS" | cut -d" " -f1); BIG=$(echo "$CONTEXTS" | tr " " "\n" | tail -1)
S=$PLACEMENT_S; B=${PLACEMENT:--}
KS=$KVGI_S; KB=${KVGI:--}
GR=${GROWRES:--}; GROWS=${GROWABLE:-no}; TG=${TIERGAVE:-no}
SW=${SWITCHRES:--}; PK=${PARKED:-no}
echo "  experts in VRAM: $SMALL -> $S, $BIG -> $B"
echo "  K / V laid out:  $SMALL -> $KS GiB, $BIG -> $KB GiB (the ceiling must cost ~0 until used)"
echo "  the $BIG growth read of $GROW tokens: $GR (the $BIG start advertises growth: $GROWS)"
echo "  the conversation switch after the grow: $SW (park 'set aside' witnessed: $PK)"
echo "  the expert tier gave way to the grow on $BIG (b4): $TG (the engine log holds the lines either way)"
if [ "$B" = "0" ]; then
    echo "RESULT: FAIL - the $BIG ceiling starts with no expert in VRAM (the P125b row, unfixed)"
    exit 1
fi
if [ "$S" != "-" ] && [ "$B" != "-" ] && [ "$KS" != "-" ] && [ "$KB" != "-" ]; then
    "$PY" - "$S" "$B" "$KS" "$KB" "$GR" "$GROWS" "$SW" "$PK" <<'PYEOF'
import sys
s, b = int(sys.argv[1]), int(sys.argv[2])
ks, kb = float(sys.argv[3]), float(sys.argv[4])
grow, grows = sys.argv[5], sys.argv[6] == "yes"
sw, pk = sys.argv[7], sys.argv[8] == "yes"
if b < s * 0.98:
    sys.exit(f"RESULT: FAIL - the big ceiling holds {b} of the {s} experts the small one keeps (> 2 % moved)")
if kb > ks * 1.02:
    sys.exit(f"RESULT: FAIL - the big ceiling lays out {kb} GiB of K / V against the small one's {ks}: the ceiling "
             "still costs VRAM at the load")
if grow != "-":
    parts = grow.split()
    code = parts[1] if len(parts) > 1 else "-"
    toks = parts[2] if len(parts) > 2 else "-"
    word = parts[4] if len(parts) > 4 else "-"
    if code != "200" or toks in ("-", "0"):
        note = (" - this start says it grows (NOTE context: ... commits the chunks it writes), so a conversation "
                "past the committed start step must answer" if grows else
                " - this start does not advertise the growable cache, so a refused read is the a1 fallback: check "
                "the NOTE context: line (no virtual memory API here) and run tools/mem_vs_ctx.py for the rest")
        note += ("; if the engine log holds a 'pool N gave' line before the death, the suspect is kv_grow's "
                 "zeroing memset over the freshly committed range (never landed on a card row), not the copy class")
        note += ("; and where the log's last line is 'expert cache: no slot free' after a 'tier gave way' line, "
                 "it is alloc_slot's die (the batch 14 class): a pick of a demoted expert asked the cache for "
                 "a VRAM slot instead of streaming its pinned RAM copy over the bus")
        sys.exit(f"RESULT: FAIL - the growth read past the committed start step answered '{grow}'{note}")
    if word != "alpha":
        sys.exit(f"RESULT: FAIL - the growth read past the committed start step emitted tokens but answered "
                 f"'{word}', not the reference's first word 'alpha': the rows written past the commit are not the "
                 "rows attention reads (a wrapped or unmapped write epilog - tokens alone are no verdict)")
    sp = sw.split()
    scode = sp[1] if len(sp) > 1 else "-"
    if scode != "200":
        sys.exit(f"RESULT: FAIL - the conversation switch after the growth read answered '{sw}': setting the grown "
                 "conversation aside did not survive it - unfixed, full_rows' runtime DtoH over the elastic ranges "
                 "SIGSEGVs the engine right here (the batch-8 copy class, one function later)")
    if not pk:
        sys.exit("RESULT: FAIL - the growth read grew the cache but the engine log holds no 'set aside' line: the "
                 "switch did not park the grown conversation, so the park path was not exercised - check the keep "
                 "feature (SAGUARO_IK2_KEEP) and the switch answer above")
w = "and the read past the committed start step grew the cache and answered 'alpha'" if grows else "and both reads ran"
if grow != "-":
    w += ", the conversation switch parked the grown one (the 'set aside' line)"
print(f"RESULT: PASS - the {b} experts in VRAM follow the small context's {s} (the 2 % rule), the global cache "
      f"lays out {kb} GiB at both ceilings, {w}")
PYEOF
else
    echo "RESULT: check by hand - a figure did not parse (experts $S vs $B, cache $KS vs $KB GiB, growth read $GR, switch $SW)"
fi
