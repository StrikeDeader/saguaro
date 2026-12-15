#!/usr/bin/env bash
# tools/card_tests/p40_sweep.sh - the Tesla P40 (sm_61) switch sweep of ref/REPORT-a2-p40-qfn-audit.md items 1, 4, 5,
# 6 and 7: for every candidate bit-exact switch, interleaved on/off runs on the card, and an identity gate that says
# whether the greedy tokens really are the same.  It measures, it does not decide: the winners of THIS table are what
# nv_default_env()'s empty `mj == 6 && mn == 1` entry gets filled with (SAGUARO_SM61_DEFAULTS=0 turns that table off).
#
#   CFG=/path/to/saguaro-<model>.json ./tools/card_tests/p40_sweep.sh
#   CFG=... ./tools/card_tests/p40_sweep.sh --only SAGUARO_ATTN_V3=1,SAGUARO_ARGMAX_ROWS_SM61=1 --pairs 3
#   CFG=... ./tools/card_tests/p40_sweep.sh --dry-run                # the plan (switches, runs, wall estimate) only
#   ./tools/card_tests/p40_sweep.sh --check-only                     # just the llama-swap gate: is the P40 free?
#   CFG=... ./tools/card_tests/p40_sweep.sh --report-only            # the table from a finished or lost run's runs.jsonl
#                                                                    # (name its folder: --out <that folder>)
#   CFG=... ./tools/card_tests/p40_sweep.sh --out DIR                # the run's folder; the default is OUTSIDE the
#                                                                    # tree the script runs from, under
#                                                                    # ${XDG_CACHE_HOME:-$HOME/.cache}/saguaro-sweep/<time>
#                                                                    # (a sweep run from an install wrote 189 GB into
#                                                                    # it on 12-02); an --out inside a tree that has a
#                                                                    # saguaro-*.json next to saguaro.py is refused
#                                                                    # unless --out-inside
#   CFG=... ./tools/card_tests/p40_sweep.sh --warm                   # a throwaway FULL pass of the arm's own config
#                                                                    # immediately before EVERY measured run: night 2
#                                                                    # showed a run's speed state comes from what the
#                                                                    # server before it touched, so the warm pass must be
#                                                                    # the same full pass, not a 16-token one
#                                                                    # (opt-in; it costs about one run per run)
#   CFG=... ./tools/card_tests/p40_sweep.sh --lock-clocks            # hold the card at its max clocks for the run
#                                                                    # (sudo nvidia-smi -lgc/-lmc, given back on exit;
#                                                                    # opt-in and never the default - production box)
#
# A SPLIT config (a layer split, "gpu": [0, 1] - issue #4's 2x P40 running Qwen4 Q8_0) sweeps the split as the unit
# under measurement: every card of the config's own gpu list is checked (each a P40, each compute capability 6.x -
# ALLOW_OTHER_GPU=1 for another sm_6x box), every run samples EVERY card's state before / during / after itself, a
# pair counts only when every card of both runs shares its state (the per-card clock checks, kept per card), and the
# table is ONE table for the config - not one per card.  --lock-clocks and the lock hint address every card.  See
# docs/TUNING.md ("Several cards (a layer split)") for how a 2x P40 box runs it.
#
# Per switch: PAIRS (5 by default) pairs of fresh servers, order rotated (a pair runs off-then-on or on-then-off by its
# number and by the switch index, so a warming card or a neighbour's job cannot favour one arm).  Every run loads the
# model once and measures decode tok/s at 0 / 8K / 30K context and the 8K prompt read - all from the engine's own
# summary line ("prompt N tokens = ... read in ... ms (X tok/s), M generated in ... ms (Y tok/s)") - and then answers
# three fixed greedy prompts whose text is hashed: that hash is the identity gate, and every pair's on-arm hash must
# equal its off-arm hash.  One extra NOISE arm (unset against unset) is the sweep's own noise floor, printed beside
# every delta.
#
# Night 1 (ref/run1-table-and-runs.txt) is why the tool now insists on two things.  (1) The identity column read
# "no runs" on every row although every run printed an ident=<hash>: one function's un-local loop variable -
# cleanup()'s `for p in $(port_pids)` - wrote the killed engine child's pid into the sweep loop's own `p`
# (`for p in $(seq 1 $PAIRS)`), so the SECOND arm of every pair was recorded as pair=1824531 (a pid) and the two arms
# never shared a pair key: the pairing key was broken, the hashes were fine.  A switch whose arms never share a pair
# number now says NO PAIR MATCH, and one whose hashes disagree says DIFFERS and prints the pair with both hashes.
# (2) The OFF arm - the engine unchanged, so both arms are the same binary - measured 16.40, 21.40, 17.20, 16.35,
# 21.25 tok/s: the card ran the sweep in TWO clock states and with PAIRS=2 that swing was every "result"
# (FUSE_DECODE -47%, FUSE_WAIT +27%) while the NOISE arm claimed +-4%.  So every run records the card's own state in
# runs.jsonl (tools/card_tests/p40_gpu_state.py: sm/mem clocks, the maximum clocks, pstate, power draw and limit,
# temperature and clocks_throttle_reasons.*, sampled after its warm-up request - a between-runs sample catches the
# resting card's idle clocks (sm=544 mem=405) and never pairs with the hot state the figures belong to - once with
# the measured requests done and once at the end of the run), and the table only compares runs that measured in the
# same state: a delta is the mean of the pair deltas over same-state pairs, the pairs it had to drop are printed
# with both states quoted, the noise floor is the NOISE arm's own worst same-state pair, a switch that won on some
# same-state pairs and lost on others is marked SIGN-SPLIT, and every run's state is printed with a state letter.  The
# sweep never changes the card: --warm and --lock-clocks are the operator's call, and the table only prints the sudo
# nvidia-smi -lgc hint
# (with this card's own maximum clocks) when the sweep could not keep one state.
#
# Night 2 (ref/run2-TABLE.txt + ref/run2-runs.jsonl, the sweep of this very tool) is why the tool now pairs on TWO
# states and re-cut --warm.  (1) Every run recorded the SAME clock state - all 72 lines carry one run_sig
# (sm=1531 mem=3615 limit=250 throttle mask=0x0), so t2's same-state filter said "same" for every pair - and the runs still
# alternate ~12.6 / ~22 tok/s in a near-perfect sequence alternation (61 of 71 consecutive-run transitions flip):
# the bimodality is HOST-side, not card-side.  The card ran at its maximum clocks and drew only ~60 W in EVERY run
# (the lock was never asked for and never mattered), so it waited for data in both states; the data's path is the
# page cache - 32 GB of RAM against a model whose experts stream -
# and each run's FULL pass through the request sequence reorders that cache so the NEXT server starts in the opposite
# state, while the state inside one server never changes (a slow run's second measured request is as slow as its
# first).  The pair's two arms therefore always sit on opposite sides of the alternation: the first arm of a pair ran
# slow in 31 of 36 pairs, the second fast in 29 of 36, so every switch's delta (+37% / -13%) and the NOISE arm's
# +76.8% "noise floor" measured which arm won the coin, not the switch.  So the table now pairs runs on their
# MEASURED speed state too - the largest gap in dec_0 splits the sweep into a fast and a slow cluster - a pair whose
# arms fall on opposite sides is dropped like a drift pair, and the report prints the sequence's alternation rate
# and every switch whose on/off arms saw a different fast/slow split.  (2) Night 2 ran with --warm and still
# alternated, because a 16-token warm pass does not touch the page cache the way a full run does.  --warm therefore
# became what the data supports: the arm's own full throwaway pass (its config, its env, its request sequence), run
# immediately before EVERY measured run - the two measured arms then both start one flip past an identical
# predecessor and share a state.  Night 2's second mystery, the greedy output: one binary produced two hashes
# (58a48a2a x64, 586cba78 x8) and seven of the eight odd runs were in the FAST state, so the output split is not the
# 12/22 split - the engine's placement/kernel path changes with the run's host-memory situation in a way runs.jsonl
# cannot pin down (it records no engine-log path): an open question for the engine, and the identity gate keeps
# refusing to vouch for those rows either way.
#
# The switches: TWO lists, and the config's own model picks one (installer.family "qwen4" or a model_name naming
# Qwen4 -> the Qwen4 list; the Flash-Next list otherwise - SWITCHES= or --only still overrides).  Every arm sets
# its value EXPLICITLY: the off arm the switch's documented off value (the table in switch_off_value(), read off
# engines/qfn's own getenv sites and SETTINGS.md's rows), NEVER unset.  Unsetting is what made the sm_61 sweep's
# off arm "on": SAGUARO_PATTN_SM60 is ON by default on Pascal (nv_default_env()'s mj == 6 && mn == 1 entry, 1.3.2),
# so an off arm that unsets the variable gets the default's 1 and both arms run the switch.  A spec whose off arm
# would not change the engine's default is REFUSED (its two arms would measure the same code): SAGUARO_GDN_CHUNK=1
# is that case - the wmma path IS the default and =1 selects it - so =1 joins no list and the check turns it away
# if a hand-written list carries it.
#
# The Flash-Next list (the measured stack, which never fires on a P40 because nv_defaults.cpp keys it on
# mj == 6 && mn == 0, plus the sm_61 twins added with the P40 audit and the two prompt switches):
#
#   SAGUARO_ADAPT_NOWAIT=1  SAGUARO_ADAPT_LAG=2  SAGUARO_SIDE_MIXER=2  SAGUARO_FUSE_WAIT=2
#   SAGUARO_B6_MMVQ_ROWS=1  SAGUARO_FUSE_DECODE=1  SAGUARO_GR_UP75=1     (the sm_60 stack)
#   SAGUARO_QSA_ROWS=1  SAGUARO_ATTN_V3=1  SAGUARO_ARGMAX_ROWS_SM61=1  SAGUARO_SM61_Q8ROWS1=1
#   SAGUARO_PATTN_SM60=1    SAGUARO_GDN_CHUNK=2
#
# The Qwen4 list (engines/qfn serves both models - the kernels compiled for each shape, dispatched at the launch
# site - so the decode / verify / expert-tier members above act on Qwen4's paths too and stay; what Qwen4 adds
# are the rows its own paths read, per the P40 audit and issue #4's 2x P40 Qwen4 Q8_0 measurements):
#
#   SAGUARO_Q8_SM60=1  SAGUARO_MTP_Q8_SM60=1  SAGUARO_SM61_Q8ROWS1=1    (the Pascal Q8 rows: the packed Q8_0
#   kernel the setup writes for all-sm_6x PCs - its off arm =0 is the A/B - the MTP drafter's Q8_0 projections,
#   and the dense Q8_0 GEMV row mapping that overlaps them)
#   SAGUARO_PATTN_SM60=1                                                (the prompt attention's sm_6x kernels)
#   SAGUARO_MMQ_DIRECT=1  SAGUARO_B6_MMVQ_ROWS=1                        (the prompt MMQ path and the expert GEMV)
#   SAGUARO_QSA_ROWS=1  SAGUARO_ATTN_V3=1  SAGUARO_GDN_CHUNK=2          (the GDN / QSA kernels)
#   SAGUARO_ADAPT_NOWAIT=1  SAGUARO_ADAPT_LAG=2  SAGUARO_SIDE_MIXER=2  SAGUARO_FUSE_WAIT=2
#   SAGUARO_FUSE_DECODE=1  SAGUARO_GR_UP75=1  SAGUARO_ARGMAX_ROWS_SM61=1
#   SAGUARO_KQ_SPLIT=1  SAGUARO_EXPERT_V2K=1                            (the K-quant expert-pack switches: the
#    decode-once SplitK multi kernels and the staged s27 kernels - their gates are shape-based (q36geo: n_embd
#    2048, n_ff 512, dn 13) and kSplit<14> is the Qwen4 build, so both act on Qwen4's expert path on a P40;
#    bitwise, the identity gate applies.  The note below called them Flash-Next-ONLY - stale for Qwen4, found
#    while porting issue #16's kernel; they join the list here, no default changes)
#
# What is Flash-Next-ONLY is not in either list: SAGUARO_SM75_Q8ROWS1 (the Turing table's dense Q8_0 GEMV row
# rule - native_mmvq.cu's sm_75 mapping; a P40's Pascal twin SAGUARO_SM61_Q8ROWS1 is in both lists) and
# SAGUARO_HC_Q8 ("not a switch on a Qwen4 GGUF": Qwen4's hyper-connection projections are the GGUF's own Q8_0
# rows).  (SAGUARO_KQ_SPLIT and SAGUARO_EXPERT_V2K were listed here as Flash-Next-ONLY until 1.3.10: their gates
# are shape-based and match Qwen4's expert path, so the Qwen4 list now carries them.)  --prefill-pipe is the split's ENGINE ARG (auto, or the measured 500 on a 2x P40 box), not a
# switch: the sweep leaves it to the config and measures whatever the config runs - sweep a split with the pipe
# the box serves, and change the pipe with the config, not with the sweep.
#
# The identity gate, by switch: a bitwise switch is identical when its greedy tokens equal the baseline's (and each of
# the three sm_61 twins names itself in the engine log when it took effect - "saguaro attn-v3:",
# "saguaro argmax-rows-sm61:", "saguaro q8rows1 sm61:" - the sweep FAILS an on-arm run whose line is missing, so a
# no-op can never pose as a measured result); SAGUARO_PATTN_SM60's target is the
# kernel-level `qsa_pattn_parity` instead, so its row says `parity` and the sweep runs that target first when
# QFN_BUILD=<dir> names a build that has it; SAGUARO_GDN_CHUNK changes the summation order, so its row says `KL` and
# the verdict belongs to tools/qfn/kl.py - an exact table never takes it.  SAGUARO_SM61_Q8ROWS1 only bites where the
# GGUF-layout exact kernels run: the setup writes SAGUARO_Q8_SM60=1 for all-sm_6x PCs and there the packed Pascal
# kernel covers the same Q8_0 matrices, so its row is only visible with the packed kernel out of the way - bench
# SAGUARO_Q8_SM60=1 (on arm packed as the config writes it, off arm =0) beside SAGUARO_SM61_Q8ROWS1=1, or run the
# sweep with TABLE=1 and a filled sm_61 table; they overlap.  A spec whose value equals the switch's documented
# off value (SAGUARO_Q8_SM60=0 and the like) is refused: both arms would run the same code.
#
# What it touches: a TEST COPY of the given config (its own session dir, its own engine log and server log, no
# api_key, port 8091) under --out (default ${XDG_CACHE_HOME:-$HOME/.cache}/saguaro-sweep/<time>, OUTSIDE the tree -
# an --out inside an install, a tree with a saguaro-*.json next to saguaro.py, is refused unless --out-inside: the
# 12-02 run from Paul's install left 189 GB of session folders inside it).  Every arm's and every warm pass's
# session folder is removed the moment that arm's server stops, and all of them on the EXIT path (Ctrl-C included):
# only the logs, the test configs and runs.jsonl stay.  Before the first server starts, the filesystem under --out
# must be able to hold every arm's session folder at once (the config's own session folder sizes one arm, 20 GB when
# the config does not say) - one STOP line otherwise; and the run ends by printing the bytes its folder holds.
# The live box's config, log and sessions are only read.
# The cards are the config's own `gpu` (the server passes it as CUDA_VISIBLE_DEVICES with CUDA_DEVICE_ORDER=PCI_BUS_ID,
# so they are nvidia-smi's numbers): every card must be one nvidia-smi calls a P40 (ALLOW_OTHER_GPU=1 for another
# sm_6x box) and answer as compute capability 6.x, so a sweep - one card or a split - is all-sm_6x.  A second GPU
# is never selected, measured or touched: the config's own gpu list is the whole sweep's world, and a split's
# sessions, engines and figures are the SPLIT's (the table is per config, not per card).
# nvidia-smi is READ - the card guard, and three state samples per run - and WRITTEN only by --lock-clocks, which is
# opt-in, needs root, and gives the clocks back with -rgc/-rmc when the sweep ends: without that flag the sweep
# changes nothing on the card, whatever its table concludes.
#
# Production comes first: the box's llama-swap /running (SWAP_URL=, default http://127.0.0.1:8080) is checked before
# the sweep and before EVERY run.  It must answer, and no model may be serving a request; a model merely LOADED also
# stops it, since starting a second engine on the P40 would evict it (unload it, or IDLE_OK=1 if the card is really
# free).  The request counts are read from EXACT field names (busy_check's ACTIVE set, nested descriptors included), so
# a config limit like max_queue_size is not mistaken for work and a row of an unknown shape still lands in the refuse
# arm; --check-only against the live llama-swap once before the first window pins the real /running shape.
# SWAP_URL= (empty) skips the check, for a box with no llama-swap, and says so loudly.
#
# Needs curl, nvidia-smi and a python (the install's .venv by default); the model already set up.  Table output last,
# plus runs.jsonl (one line per run, each carrying the card state that run measured in - a line written before that
# was recorded is still read, and its pairs are then marked "no card state") - a run already in it is skipped, so an
# interrupted sweep resumes (FRESH=1 starts over).  A resume only resumes THIS sweep's runs
# (PLAN-g1-no-stale-resume): every line carries the tree, the config and the engine build that recorded it, and
# the lines of another tree, config or build - or any line under FRESH=1 - are moved under <out>/stale/<time>/
# before the first run and never reused, so a sweep never reports another build's numbers as its own.
# Rough wall time per run: the load plus about 4 minutes (the 30K
# read dominates), so 15 arms x 10 runs is a full night; --only, PAIRS=, CONTEXTS= and DECODE= scope it, and --warm
# adds one throwaway full pass per measured run (it doubles the request time, not the pairing's trust).
set -u -o pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT_DIR" || exit 1
. "$(dirname "${BASH_SOURCE[0]}")/health.sh"   # readiness: ready / loading / failed

# the run's folder lives OUTSIDE the tree the script runs from: a sweep run from an install wrote 189 GB of
# session folders into engines/qfn/p40-sweep and took the box to 99% (12-02).  --out moves it, --out-inside
# allows an --out inside an install anyway; resume and --report-only then name the folder the plan printed.
# The default resolves under `set -u` with NO environment at all: a systemd-run unit gets neither HOME nor
# XDG_CACHE_HOME, and a bare $HOME in the fallback stopped the sweep with "HOME: unbound variable" before it
# wrote anything (issue #4's box).  The chain: XDG_CACHE_HOME, else $HOME/.cache, else the home directory the
# passwd database gives this uid - the same place $HOME/.cache would have pointed.  None resolvable: OUT stays
# empty and the check after the argument loop stops the sweep saying so (never a guessed folder for the
# hundreds of GB an arm can write).  --out still works: it is parsed after this.
CACHE_HOME=${XDG_CACHE_HOME:-}
if [ -z "$CACHE_HOME" ]; then
    HOME_DIR=${HOME:-}
    [ -n "$HOME_DIR" ] || HOME_DIR=$(getent passwd "$(id -u)" 2>/dev/null | cut -d: -f6)
    [ -n "$HOME_DIR" ] && [ -d "$HOME_DIR" ] && CACHE_HOME=$HOME_DIR/.cache
fi
OUT=${CACHE_HOME:+$CACHE_HOME/saguaro-sweep/$(date -u +%Y%m%d-%H%M%S)}
OUT_INSIDE=${OUT_INSIDE:-0}
PAIRS=${PAIRS:-5}
PORT=${PORT:-8091}
PYTHON=${PYTHON:-/opt/llm/saguaro/.venv/bin/python}
SWAP_URL=${SWAP_URL-http://127.0.0.1:8080}
IDLE_OK=${IDLE_OK:-0}
ALLOW_OTHER_GPU=${ALLOW_OTHER_GPU:-0}
FRESH=${FRESH:-0}
STAMP_JSON=                         # this sweep's identity (tree / config / engine build), stamped_batch()'s
TABLE=${TABLE:-0}                     # 1: leave SAGUARO_SM61_DEFAULTS alone (drop-one against a filled sm_61 table)
WARM=${WARM:-0}                       # 1 / --warm: the arm's own throwaway full pass before every measured run
LOCK_CLOCKS=${LOCK_CLOCKS:-0}         # 1 / --lock-clocks: hold the card's clocks for the run (needs root; opt-in,
                                      # it changes the card for every process on the box, so never the default)
CONTEXTS=${CONTEXTS:-"0 8192 30720"}  # the 0 entry is a short prompt: its decode is the cold-cache figure
READ_CTX=${READ_CTX:-8192}            # the context whose read tok/s goes into the table
DECODE=${DECODE:-128}                 # tokens answered per measured request
ID_TOKENS=${ID_TOKENS:-32}            # greedy tokens per identity probe
READY_S=${READY_S:-2400}              # the model-load budget (31 GiB box, possibly cold file cache)
QFN_BUILD=${QFN_BUILD:-}              # a build folder with qsa_pattn_parity in it (optional, for the PATTN gate)
DRY=0
REPORT_ONLY=0
CHECK_ONLY=0
ONLY=""
while [ $# -gt 0 ]; do
    case "$1" in
        --out) OUT=${2:?--out wants a folder}; shift 2 ;;
        --out-inside) OUT_INSIDE=1; shift ;;
        --only) ONLY=${2:?--only wants NAME[=value](,NAME[=value]...)}; shift 2 ;;
        --pairs) PAIRS=${2:?--pairs wants a number}; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        --warm) WARM=1; shift ;;
        --lock-clocks) LOCK_CLOCKS=1; shift ;;
        --report-only) REPORT_ONLY=1; shift ;;
        --check-only) CHECK_ONLY=1; shift ;;
        *) echo "unknown argument: $1 (see the header)"; exit 1 ;;
    esac
done
[ -n "$OUT" ] || { echo "STOP: cannot resolve a default run folder: XDG_CACHE_HOME and HOME are both unset and the passwd database has no home directory for uid $(id -u) - set XDG_CACHE_HOME (systemd-run: -p Environment=XDG_CACHE_HOME=<folder>) or pass --out DIR"; exit 1; }
case "$OUT" in ""|.|..) echo "--out wants a dedicated folder, not '$OUT'"; exit 1 ;; esac

is_install_tree() {   # saguaro.py with a saguaro-*.json beside it: that is an install - the tree Paul's box
                      # runs production from, and the one the 12-02 sweep filled with 189 GB of session folders
    local d=$1
    [ -f "$d/saguaro.py" ] || return 1
    ls "$d"/saguaro-*.json >/dev/null 2>&1
}
out_in_install() {   # out_in_install <path>: the path itself or any parent an install?  prints that tree.
                     # The path may not exist yet, so this walks the NAME, never the filesystem below it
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
if [ "$OUT_INSIDE" != 1 ] && INSTALL=$(out_in_install "$OUT"); then
    {
        echo "--out $OUT is inside the install $INSTALL (saguaro.py with a saguaro-*.json beside it): the 12-02"
        echo "sweep filled an install like that with 189 GB. Point --out outside the tree, or --out-inside if you"
        echo "really mean to write there"
    } >&2
    exit 1
fi

GPU_INDEXES=()                             # the config's own gpu list (filled by the card guard; one card or a split)
GPU_NAMES=()
# The two switch lists (the header says which is which and what is Flash-Next-only).  The config's own model picks
# one in build_switch_list() below; SWITCHES= still overrides both.
FLASH_NEXT_SWITCHES="SAGUARO_ADAPT_NOWAIT=1
SAGUARO_ADAPT_LAG=2
SAGUARO_SIDE_MIXER=2
SAGUARO_FUSE_WAIT=2
SAGUARO_B6_MMVQ_ROWS=1
SAGUARO_FUSE_DECODE=1
SAGUARO_GR_UP75=1
SAGUARO_QSA_ROWS=1
SAGUARO_ATTN_V3=1
SAGUARO_ARGMAX_ROWS_SM61=1
SAGUARO_SM61_Q8ROWS1=1
SAGUARO_PATTN_SM60=1
SAGUARO_GDN_CHUNK=2"
QWEN4_SWITCHES="SAGUARO_Q8_SM60=1
SAGUARO_MTP_Q8_SM60=1
SAGUARO_SM61_Q8ROWS1=1
SAGUARO_PATTN_SM60=1
SAGUARO_MMQ_DIRECT=1
SAGUARO_B6_MMVQ_ROWS=1
SAGUARO_QSA_ROWS=1
SAGUARO_ATTN_V3=1
SAGUARO_GDN_CHUNK=2
SAGUARO_FUSE_DECODE=1
SAGUARO_GR_UP75=1
SAGUARO_ADAPT_NOWAIT=1
SAGUARO_ADAPT_LAG=2
SAGUARO_SIDE_MIXER=2
SAGUARO_FUSE_WAIT=2
SAGUARO_ARGMAX_ROWS_SM61=1
SAGUARO_KQ_SPLIT=1
SAGUARO_EXPERT_V2K=1"

switch_off_value() {   # the switch's DOCUMENTED off value - what its off arm sets explicitly, never unset (an unset
                       # off arm takes the engine's default, and the sm_6x table turns SAGUARO_PATTN_SM60 ON there).
                       # Read off engines/qfn's own getenv sites and SETTINGS.md's Pascal rows; empty = the sweep
                       # does not document it (the caller then assumes the boolean 0 and says so)
    case "$1" in
        SAGUARO_ADAPT_LAG) printf '1' ;;    # generate.cpp: unset or 1 keeps the tier in line (the lag is opt-in)
        SAGUARO_GDN_CHUNK) printf '1' ;;    # gdn_chunk.cu: the wmma path IS the default; =2 the FP32 FMA scan
        SAGUARO_ADAPT_NOWAIT|SAGUARO_SIDE_MIXER|SAGUARO_FUSE_WAIT|SAGUARO_B6_MMVQ_ROWS) printf '0' ;;
        SAGUARO_FUSE_DECODE|SAGUARO_GR_UP75|SAGUARO_QSA_ROWS) printf '0' ;;
        SAGUARO_ATTN_V3|SAGUARO_ARGMAX_ROWS_SM61|SAGUARO_SM61_Q8ROWS1) printf '0' ;;
        SAGUARO_PATTN_SM60) printf '0' ;;   # qsa_pattn.cu: unset compiles off; the sm_6x table is what turns it on
        SAGUARO_Q8_SM60|SAGUARO_MTP_Q8_SM60|SAGUARO_MMQ_DIRECT|SAGUARO_MMQ_KQ) printf '0' ;;
        SAGUARO_KQ_SPLIT|SAGUARO_EXPERT_V2K) printf '0' ;;   # iq_kernels.cu: unset keeps the per-entry kernels on a P40
        *) printf '' ;;
    esac
}

build_switch_list() {   # the config's model picks the list (Qwen4's paths read their own rows - the header names
                        # them), SWITCHES= / --only still override; every spec is checked against its documented
                        # off value and a spec whose off arm would not change the engine's default is refused
    local model_kind=${1:-flash} src=$FLASH_NEXT_SWITCHES
    [ "$model_kind" = qwen4 ] && src=$QWEN4_SWITCHES
    [ -n "${SWITCHES:-}" ] && src=$(printf '%s' "$SWITCHES" | tr ',' '\n')
    SW=()
    local s
    while IFS= read -r s; do
        s=$(printf '%s' "$s" | tr -d ' \t')
        [ -n "$s" ] && SW+=("$s")
    done <<EOF
$src
EOF
    if [ -n "$ONLY" ]; then      # --only picks the runs, in the order given
        ONLY_LIST=$(printf '%s' "$ONLY" | tr ',' '\n')
        SW=()
        while IFS= read -r s; do
            s=$(printf '%s' "$s" | tr -d ' \t')
            [ -n "$s" ] && SW+=("$s")
        done <<EOF
$ONLY_LIST
EOF
        [ ${#SW[@]} -gt 0 ] || { echo "--only wants NAME[=value](,NAME[=value]...)"; exit 1; }
    fi
    local spec name val off kept=()
    for spec in "${SW[@]}"; do
        name=${spec%%=*}
        val=${spec#*=}
        [ "$val" = "$spec" ] && val=1
        off=$(switch_off_value "$name")
        if [ -z "$off" ]; then
            off=0    # undocumented: every SAGUARO_* read in engines/qfn is boolean-ish, 0 being its off
            echo "NOTE: $name has no documented off value in the sweep's table; its off arm sets 0 (assumed)"
        fi
        if [ "$val" = "$off" ]; then
            echo "SKIP: $spec refused - its off arm would set the same value ($off), so both arms would run the"
            echo "      same code and the row would measure nothing (the check that refuses a switch whose off"
            echo "      arm would not change the engine's default; e.g. SAGUARO_GDN_CHUNK=1: wmma IS the default)"
            continue
        fi
        kept+=("$spec")
    done
    SW=(${kept[@]+"${kept[@]}"})
    [ ${#SW[@]} -gt 0 ] || { echo "every switch in the list was refused: nothing to sweep"; exit 1; }
}

DIR=$OUT
RUNS=$DIR/runs.jsonl
ELOG=                             # the run's engine log (run_one gives every run its own, so its offsets start at 0)
CFG_SRC=${CFG:-}

say() { printf '\n== %s\n' "$*"; }
fail() { echo "FAIL: $*" >&2; report; exit 1; }

already_ran() {   # already_ran <switch> <pair> <arm>: is this run already in runs.jsonl AND of THIS sweep's
    [ -s "$RUNS" ] || return 1   # tree / config / engine build?  The line is PARSED, not grepped: matching
    "$PYTHON" - "$RUNS" "$1" "$2" "$3" "${STAMP_JSON:-}" <<'PY' 2>/dev/null || return 1   # "switch": "..." with
import json, sys                                                              # spaces would silently stop
runs_path, sw, pair, arm, stamp_json = sys.argv[1:6]                          # resuming the day json.dumps is
try:                                                                          # ever written with other separators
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
    if r.get("switch") == sw and str(r.get("pair")) == pair and r.get("arm") == arm:
        if stamp is None:                       # no identity to compare: the old rule (a NOTE said so at start)
            sys.exit(0)
        got = r.get("stamp") if isinstance(r.get("stamp"), dict) else {}
        if all(str(got.get(k) or "") == str(stamp.get(k) or "") for k in ("tree", "config", "build")):
            sys.exit(0)                         # this sweep's own run: kept
        sys.exit(1)                             # another tree's / config's / build's: run it again
sys.exit(1)
PY
}

report() {   # the table out of runs.jsonl (also what a FAIL leaves behind)
    [ -s "$RUNS" ] || { echo "(no runs yet in ${RUNS:-unset})"; return 0; }
    "$PYTHON" -c "" 2>/dev/null || { echo "(cannot print the table: '$PYTHON' does not run - the raw lines are in $RUNS)"
                                     return 0; }   # so a FAIL is never the last word: its message and this note remain
    "$PYTHON" - "$RUNS" "$CONTEXTS" "$READ_CTX" <<'PY'
import json, sys
runs_path, contexts, read_ctx = sys.argv[1], sys.argv[2].split(), sys.argv[3]
runs = [json.loads(l) for l in open(runs_path, encoding="utf-8") if l.strip()]
sys.path.insert(0, "tools/card_tests")
try:                                    # the same helper the runs are recorded with: one place reads a card state
    import p40_gpu_state as gs
except Exception:
    gs = None

# the sweep's OTHER state, the one night 2 proved is host-side: the run's own measured speed.  dec_0 splits the
# sweep into a fast and a slow cluster when its largest sorted gap is past 20% of the split point (night 2:
# 13.3 -> 21.4, a 47% gap); a pair whose arms fall on opposite sides of that split is then refused the way a
# clock-state drift pair is, because its delta would measure the alternation, not the switch.
def speed_split(rs):
    vs = sorted(r["fig"]["dec_0"] for r in rs if r.get("fig", {}).get("dec_0"))
    if len(vs) < 4:
        return None
    gap, thr = max(((vs[k + 1] - vs[k], (vs[k] + vs[k + 1]) / 2.0) for k in range(len(vs) - 1)))
    if thr <= 0 or gap < 0.2 * thr:
        return None
    lo = sum(1 for v in vs if v <= thr)
    return thr if 2 <= lo <= len(vs) - 2 else None

speed_thr = speed_split(runs)
for r in runs:
    v = r.get("fig", {}).get("dec_0")
    r["_spd"] = None if (speed_thr is None or not v) else ("F" if v > speed_thr else "S")
sws = sorted({r.get("switch", "?") for r in runs})
cols = [c for c in ["dec_" + c for c in contexts] + ["read_" + read_ctx]
        if any(r.get("fig", {}).get(c) is not None for r in runs)]

def mean(sw, arm, col):
    v = [r["fig"][col] for r in runs
         if r.get("switch") == sw and r.get("arm") == arm and r.get("fig", {}).get(col) is not None]
    return sum(v) / len(v) if v else None

def n_runs(sw, arm):
    return len({r.get("pair") for r in runs if r.get("switch") == sw and r.get("arm") == arm})

def pct(x, w=11):
    return (("%+.1f%%" % x).rjust(w)) if x is not None else "-".rjust(w)

def label(c):
    kind, _, v = c.partition("_")
    n = int(v)
    short = "0" if n == 0 else ("%dK" % (n // 1024) if n % 1024 == 0 else str(n))
    return ("dec@" if kind == "dec" else "read@") + short

def idents(sw, arm):
    """pair -> the greedy-token hash that arm recorded (a run that recorded none is no evidence of identity)."""
    return {r["pair"]: r["ident"] for r in runs
            if r["switch"] == sw and r["arm"] == arm and r.get("ident")}

def ident_cell(both, same, n_on, n_off):
    """the identity gate: every measured pair's on hash must equal its off hash.  Two arms of one pair that share no
    pair key say NO PAIR MATCH rather than "no runs" (night 1 read "no runs" on every row because the pair label was
    a pid on one arm), so a broken pairing key can never be mistaken for an unmeasured switch."""
    if not both:
        return "no runs" if not (n_on or n_off) else "NO PAIR MATCH"
    if len(same) == len(both):
        return "yes %d/%d" % (len(same), len(both))
    return "DIFFERS %d/%d" % (len(both) - len(same), len(both))

def run_sig(r):
    return gs.run_sig(r) if gs else None

def pair_rows(sw):
    """one switch's pairs as (pair, its off run, its on run) - an arm that never finished is a half pair."""
    per = {}
    for r in runs:
        if r.get("switch") == sw:
            per.setdefault(r.get("pair"), {})[r.get("arm")] = r
    return [(p, per[p].get("off"), per[p].get("on")) for p in sorted(per, key=str)]

def pair_state(off, on):
    """(usable, off signature, on signature, kind).  A pair counts for the delta only when both arms measured in the
    SAME state - the CARD's (night 1: the OFF arm ran the sweep in two clock states, 16.40 / 21.40 / 16.35 / 21.25
    tok/s, and with PAIRS=2 every delta was that swing - FUSE_DECODE -47%, FUSE_WAIT +27% - not the switch) AND the
    HOST-side speed state night 2 exposed (one clock state, 72/72 runs, and the runs still alternated 12.6 / 22
    tok/s run after run).  unrec = both arms are pre-fix lines with no card state: comparable, but the table says
    the delta cannot be vouched for."""
    so, sn = run_sig(off), run_sig(on)
    if off is None or on is None:
        return False, so, sn, "half"
    both_none = so is None and sn is None
    if both_none:
        pass                                  # pre-state lines: no card verdict, the speed check still applies
    elif so is None or sn is None:
        return False, so, sn, "unrec"
    elif so != sn:
        return False, so, sn, "drift" if so.startswith("DRIFT") or sn.startswith("DRIFT") else "diff"
    if speed_thr is not None and off.get("_spd") != on.get("_spd"):
        return False, so, sn, "speed"
    return True, so, sn, "unrec" if both_none else "same"

def clock_cell(stats):
    full = stats["same"] + stats["unrec"] + stats["diff"] + stats["drift"] + stats["speed"]
    if not full:
        return "no pairs"
    if not stats["same"] and stats["unrec"] == full:
        return "no card state"
    cell = "%d/%d same" % (stats["same"], full) + ("" if stats["same"] else "!")
    for k in ("diff", "drift", "speed", "unrec"):
        if stats[k]:
            cell += " %d %s" % (stats[k], k)
    return cell

# every switch, pair by pair: the delta is the mean of the PAIR deltas over same-state pairs (card clocks AND the
# measured speed cluster) only, so neither a bimodal card nor a bimodal host can leak into it, and the pairs that
# had to be dropped are printed instead of hidden
info = {}
for sw in sws:
    rows = pair_rows(sw)
    stats = {"same": 0, "unrec": 0, "diff": 0, "drift": 0, "half": 0, "speed": 0}
    drops, deltas, letters, pdelta = [], {c: [] for c in cols}, {}, {}
    for p, off, on in rows:
        for r in (off, on):
            s = run_sig(r)
            if s and not s.startswith("DRIFT") and s not in letters:
                letters[s] = chr(ord("A") + len(letters))
        ok, so, sn, kind = pair_state(off, on)
        stats[kind] += 1
        if kind in ("diff", "drift", "speed"):
            drops.append((p, so, sn, kind, (off or {}).get("_spd"), (on or {}).get("_spd")))
        d = {}
        if ok:
            for c in cols:
                a, b = (off or {}).get("fig", {}).get(c), (on or {}).get("fig", {}).get(c)
                if a and b:
                    d[c] = (b / a - 1.0) * 100.0
                    deltas[c].append(d[c])
        pdelta[p] = (d, kind, so, sn)
    info[sw] = {"rows": rows, "stats": stats, "drops": drops, "letters": letters, "deltas": deltas, "pdelta": pdelta}

def noise_floor(c):
    """the sweep's own noise floor for one column: the largest |delta| the NOISE arm (unset against unset) measured
    INSIDE one same-clock-state pair.  Night 1 printed +-4% taken across the arm means while the card itself swung
    from 16 to 21 tok/s - a figure measured across two clock states is not a noise floor."""
    v = info.get("NOISE", {}).get("deltas", {}).get(c) or []
    return max(abs(x) for x in v) if v else None

def mean_swing(c):
    a, b = mean("NOISE", "on", c), mean("NOISE", "off", c)
    return abs(a / b - 1.0) * 100.0 if a and b else None

floors = {c: noise_floor(c) for c in cols}
nz = [x for x in floors.values() if x is not None]
noise_max = max(nz) if nz else None
head = "switch".ljust(26) + "".join(label(c).ljust(11) for c in cols) \
    + "noise%".rjust(9) + "  " + "identical".ljust(20) + "state (clock & speed)".ljust(27) + "pairs"
print(head)
print("-" * len(head))
id_diff, id_nopair, splits = [], [], []
for sw in sws:
    d = info[sw]
    line = sw.ljust(26)
    split = []
    for c in cols:
        v = d["deltas"][c]
        line += pct(sum(v) / len(v) if v else None)
        floor = max(1.0, floors.get(c) or 2.0)          # past the sweep's own noise, that is what a sign means
        if v and any(x > floor for x in v) and any(x < -floor for x in v):
            split.append(label(c))
    line += pct(noise_max, 9)
    gate = next((r.get("gate", "bitwise") for r in runs if r.get("switch") == sw), "bitwise")
    on_id, off_id = idents(sw, "on"), idents(sw, "off")
    both = [p for p in on_id if p in off_id]
    same = [p for p in both if on_id[p] == off_id[p]]
    if gate == "bitwise":
        cell = ident_cell(both, same, len(on_id), len(off_id))
        if cell.startswith("DIFFERS"):
            id_diff += [(sw, p, on_id[p], off_id[p]) for p in sorted(both, key=str) if on_id[p] != off_id[p]]
        if cell == "NO PAIR MATCH":
            id_nopair.append(sw)
        line += "  " + cell.ljust(20)
    elif gate == "parity":
        line += "  " + "parity: qsa_pattn_parity".ljust(20)
    else:
        line += "  " + "KL: tools/qfn/kl.py".ljust(20)
    line += "  " + clock_cell(d["stats"]).ljust(27)
    line += "off %d + on %d" % (n_runs(sw, "off"), n_runs(sw, "on"))
    if split:
        line += "   <== SIGN-SPLIT " + " ".join(split)
        splits.append(sw)
        d["split"] = split
    print(line)
print("\nabsolute means (tok/s), off | on - EVERY run whatever clock state it ran in, so a card that changed state")
print("across the sweep moves these numbers without any switch being responsible:")
for sw in sws:
    for c in cols:
        o, n = mean(sw, "off", c), mean(sw, "on", c)
        print(("  " + sw + " " + c).ljust(48) + ("%9s |%9s" % (("%.2f" % o) if o else "-", ("%.2f" % n) if n else "-")))
if id_diff:
    print("\nDIFFERS: these pairs' greedy tokens are NOT the baseline's, so the switch is not bit-exact:")
    for sw, p, a, b in id_diff:
        print("  %-26s pair %-12s on %s != off %s" % (sw, p, a, b))
if id_nopair:
    print("\nNO PAIR MATCH: the on and off runs of these switches never share a pair number, so the identity gate had "
          "nothing to compare (a pair label that is a process id is the signature - re-run those switches):")
    for sw in id_nopair:
        print("  %-26s on pairs %s / off pairs %s"
              % (sw, sorted(idents(sw, "on"), key=str), sorted(idents(sw, "off"), key=str)))

# ---- the card itself, run by run: the states are printed because a delta that was dropped for a state is only ----
# ---- half the story - the other half is seeing which state the pair actually ran in -----------------------------
print("\nper-run card state (the letter is the clock state the run measured in; a pair counts when its two runs "
      "carry the same one):")
if gs is None:
    print("  (tools/card_tests/p40_gpu_state.py is not importable: the recorded states cannot be read)")
else:
    seen = any((r.get("gpu_state") or {}) for r in runs)
    for sw in sws:
        for p, off, on in info[sw]["rows"]:
            for r in (off, on):
                if r is None:
                    continue
                st = r.get("gpu_state") or {}
                s, letter = run_sig(r), "?"
                if s:
                    letter = "drift" if s.startswith("DRIFT") else info[sw]["letters"].get(s, "?")
                print("  %-26s pair %-10s %-3s state %s speed %s  %s"
                      % (sw, str(p), str(r.get("arm")), letter, r.get("_spd") or "-",
                         " | ".join("%s: %s" % (k, gs.fmt_state(st.get(k))) for k in ("before", "during", "after"))))
    if not seen:
        print("  (no card state in these lines: they were written before the sweep recorded one. Every delta above is "
              "then whatever state the two runs happened to be in - re-run the sweep to get a vouchable table.)")

dropped = [(sw,) + t for sw in sws for t in info[sw]["drops"]]
if dropped:
    print("\ndropped pairs (their two arms did not measure in one state - the card's clocks or the host-side speed "
          "night 2 showed - so their delta measures the box, not the switch):")
    for sw, p, so, sn, kind, sp_o, sp_n in dropped:
        print("  %-26s pair %-10s %-5s off [%s]%s / on [%s]%s"
              % (sw, str(p), kind, so or "no state", " speed " + str(sp_o) if kind == "speed" else "",
                 sn or "no state", " speed " + str(sp_n) if kind == "speed" else ""))
if splits:
    print("\nSIGN-SPLIT: this switch was faster on some same-state pairs and slower on others, past the sweep's own")
    print("noise floor, so its row is not a verdict. Two pairs are all it takes - that is what a card sitting in two")
    print("clock states looks like when one pair's arms landed in different states:")
    for sw in splits:
        print("  %s (%s)" % (sw, " ".join(info[sw]["split"])))
        for p, off, on in info[sw]["rows"]:
            d, kind, so, sn = info[sw]["pdelta"][p]
            print("     pair %-10s %-5s %s" % (str(p), kind,
                  "  ".join(label(c) + " " + (("%+.1f%%" % d[c]) if c in d else "-") for c in cols)))

# ---- night 2: the run ORDER is itself a measured quantity when the sequence alternates - which arm lands in which ----
# ---- state is then decided by the pair rotation, by construction, and no clock reading says so ---------------------
if speed_thr is not None:
    spd = [r["_spd"] for r in runs if r["_spd"]]
    flips = sum(1 for a, b in zip(spd, spd[1:]) if a != b)
    print("\nsequence-position check (night 2: this box has TWO states - the card's clocks AND a host-side one the "
          "runs only show in their own figures):")
    print("  dec_0 splits this sweep at %.2f tok/s: %d slow runs, %d fast runs."
          % (speed_thr, spd.count("S"), spd.count("F")))
    if len(spd) >= 8 and flips >= 0.6 * (len(spd) - 1):
        print("  SEQUENCE ALTERNATION: %d of %d consecutive runs flip fast<->slow. That is the signature of runs "
              % (flips, len(spd) - 1))
        print("  chasing each other's page cache (a 32 GB box streaming its experts), and a pair's two arms land on")
        print("  opposite sides of it: those pairs are dropped above, and --warm (the arm's own full throwaway pass")
        print("  before EVERY measured run) is what puts both arms in one state.")
    biased = []
    for sw in sws:
        n = of = ff = 0
        for p, off, on in info[sw]["rows"]:
            if off is not None and on is not None and off.get("_spd") and on.get("_spd"):
                n += 1
                ff += 1 if on["_spd"] == "F" else 0
                of += 1 if off["_spd"] == "F" else 0
        if n and ff != of:
            biased.append((sw, ff, of, n))
    if biased:
        print("  RUN-ORDER BIAS: these switches saw the fast state a different number of times per arm, so their")
        print("  deltas measure the run order, not the switch (night 2: +37% / -13% was exactly this):")
        for sw, ff, of, n in biased:
            print("     %-26s on arm fast %d/%d pairs, off arm fast %d/%d" % (sw, ff, n, of, n))
    else:
        print("  every switch ran the same fast/slow split in both arms: the deltas above are not run-order artefacts.")
if noise_max is not None:
    wide = [c for c in cols
            if mean_swing(c) is not None and mean_swing(c) > 2.0 * (floors.get(c) or 0.0) + 1.0]
    if wide:
        print("\nthe NOISE arm's own arm-means disagree far more than its same-state pairs do (%s): the card moved"
              " state during the sweep, which is why those deltas are not trusted."
              % ", ".join(label(c) for c in wide))
# the cards: every nvidia-smi index the runs recorded (a split's "gpu" field is "0,1"), and each card's own maximum
# clocks from the runs' samples - so the lock hint addresses every card of the split, with its own numbers
cards = {}
for r in runs:
    ids, _, _name = str(r.get("gpu", "?")).partition(":")
    for i in ids.split(","):
        i = i.strip()
        if i:
            cards.setdefault(i, True)
maxc = {}
for r in runs:
    st = r.get("gpu_state") or {}
    for k in ("during", "after", "before"):
        s = st.get(k)
        if not isinstance(s, dict):
            continue
        for c, mms in (gs.max_clocks_by_card(s) if gs else {}).items():
            key = c if c else (sorted(cards)[0] if len(cards) == 1 else "<n>")
            if key not in maxc and mms[0] not in ("?", None):
                maxc[key] = mms
if dropped or splits or not any((r.get("gpu_state") or {}) for r in runs):
    print("\nthe sweep could not keep one state for every run. Which state moved says which fix helps:")
    print("  --warm  a throwaway FULL pass of the arm's own config immediately before every measured run: for the")
    print("          host-side speed state (night 2's alternating 12.6/22 tok/s), both arms then start one flip past")
    print("          an identical predecessor; it also pays the cold page cache outside the measured runs")
    print("  lock the clocks for the run, opt-in (--lock-clocks) and never by default, because it changes the card for")
    print("  every process on the box and needs root:")
    for c in (sorted(cards) or ["<n>"]):
        msm, mmem = maxc.get(c, ("?", "?"))
        print("     sudo nvidia-smi -lgc %s,%s -i %s   (the SM clock, the card's own maximum)" % (msm, msm, c))
        if mmem not in ("?", None):
            print("     sudo nvidia-smi -lmc %s,%s -i %s   (the memory clock, where this driver allows it)"
                  % (mmem, mmem, c))
        print("     sudo nvidia-smi -rgc -i %s   and -rmc when it is over - the sweep gives them back itself if it locked"
              " them" % c)
PY
}

busy_check() {   # production first: llama-swap /running must answer, and show nothing serving (and nothing loaded)
    if [ -z "$SWAP_URL" ]; then
        echo "NOTE: SWAP_URL is empty - the llama-swap check is SKIPPED. Nothing on this P40 must be serving."
        return 0
    fi
    local body rc=0
    body=$(curl -s -m 5 "$SWAP_URL/running" 2>/dev/null) || rc=1
    [ "$rc" = 0 ] && [ -n "$body" ] || fail "llama-swap does not answer at $SWAP_URL/running: the box's production state is unknown, so the sweep refuses to start (SWAP_URL=<url> for the right one, SWAP_URL= to say there is no llama-swap here)"
    IDLE_OK="$IDLE_OK" "$PYTHON" - "$body" <<'PY' || fail "the llama-swap check refused the start"
import json, os, sys
try:
    d = json.loads(sys.argv[1])
except Exception:
    sys.exit("the /running answer is not JSON: refusing to start on a box whose production state cannot be read")
rows = d.get("running") if isinstance(d, dict) else d
# EXACT field names that mean "requests in flight / waiting".  A substring scan reads a config limit such as
# max_queue_size or max_requests as busy work (the sweep would never start), and misses a count NESTED in the row's
# model descriptor; this set matches whole lowercase keys and descends into nested dicts, so an unrecognised row
# falls to the loaded arm, which refuses too - the gate stays fail-closed whichever way the schema turns out.
# Run --check-only against the live llama-swap once before the first window to see the real /running shape.
ACTIVE = {"active", "active_requests", "activerequests", "inflight", "in_flight", "inflight_requests",
          "in_flight_requests", "requests_in_flight", "current_requests", "current", "processing",
          "processing_requests", "processing_count", "active_count", "pending", "pending_requests",
          "waiting", "waiting_requests", "queued", "queued_requests", "queue",
          "num_active", "num_in_flight", "num_inflight", "num_processing", "num_pending", "num_waiting", "num_queued"}
def inflight(obj):
    n = 0
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, bool):
                continue
            if str(k).lower() in ACTIVE:
                if isinstance(v, int):
                    n = max(n, v)
                elif isinstance(v, (list, dict)):
                    n = max(n, len(v))
            elif isinstance(v, dict):              # the nested model descriptor can carry the counters
                n = max(n, inflight(v))
    return n
busy, loaded = [], []
for r in rows or []:
    if not isinstance(r, dict):
        r = {"model": str(r)}
    m = r.get("model") or r.get("name") or "?"
    if isinstance(m, dict):                        # llama-swap nests the model descriptor
        m = m.get("name") or m.get("id") or "?"
    name = str(m)
    n = inflight(r)
    if n > 0:
        busy.append("%s (%d in flight)" % (name, n))
    else:
        loaded.append(name)
if busy:
    sys.exit("the P40 is busy with production: %s - the sweep stops" % ", ".join(busy))
if loaded and os.environ.get("IDLE_OK") != "1":
    sys.exit("a model is LOADED on the card (%s) with nothing in flight: a second engine on the P40 would evict it. "
             "Unload it in llama-swap first, or set IDLE_OK=1 if the card is really free" % ", ".join(loaded))
PY
    echo "llama-swap: nothing serving on the card"
}

session_size_estimate() {   # the bytes ONE arm's session folder can hold, read from the config's OWN session
                            # folder: its biggest single file is one conversation's slot, the shape one arm
                            # writes.  Nonzero exit (and no number) when the config names no session folder,
                            # it cannot be read, or it holds nothing - the caller then uses 20 GB
    "$PYTHON" - "$CFG_SRC" <<'PY'
import json, os, sys
try:
    cfg = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    sys.exit(1)
args = list(cfg.get("args") or [])
sess = args[args.index("--session-dir") + 1] if "--session-dir" in args else None
if not sess:
    for k, v in (cfg.get("env") or {}).items():
        if str(k).endswith("_SLOT_DIR") and v:
            sess = str(v)
            break
if not sess:
    sys.exit(1)
if not os.path.isabs(sess):                       # the config's paths are relative to its own folder (cwd ".")
    sess = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), sess)
if not os.path.isdir(sess):
    sys.exit(1)
best = 0
for root, _dirs, files in os.walk(sess):
    for f in files:
        try:
            best = max(best, os.path.getsize(os.path.join(root, f)))
        except OSError:
            pass
if best <= 0:
    sys.exit(1)
print(best)
PY
}

space_gate() {   # space_gate <dir> <need-bytes> [why]: ONE line and a nonzero return when the filesystem
                 # under <dir> cannot hold what the sweep's arms can write into it - the 12-02 run filled the
                 # box to 99% with session folders; this stops it before the first server starts
    local dir=$1 need=$2 why=${3:-} avail
    avail=$(df -B1 --output=avail -- "$dir" 2>/dev/null | awk 'NR == 2 {print $1}')
    [ -n "$avail" ] || { echo "STOP: cannot read the free space under $dir - the sweep refuses to start"; return 1; }
    if [ "$avail" -lt "$need" ]; then
        echo "STOP: $avail bytes free under $dir, the sweep needs $need ($why) - point --out at a filesystem with room"
        return 1
    fi
    return 0
}

run_folder_bytes() {   # the bytes the run's folder holds (printed at the end: the sweep says what it cost)
    du -sb "$1" 2>/dev/null | cut -f1
}

[ "$REPORT_ONLY" = 1 ] && { report; exit 0; }
if [ "$CHECK_ONLY" = 1 ]; then      # the production gate alone: is the P40 free?  (nothing is started, nothing is read)
    busy_check
    exit 0
fi
[ -n "$CFG_SRC" ] || { echo "CFG=/path/to/saguaro-<model>.json is required (see the header)"; exit 1; }
[ -f "$CFG_SRC" ] || { echo "no config at $CFG_SRC"; exit 1; }

# the config's own model picks the switch list (Qwen4's paths read their own rows - the header names both lists
# and what is Flash-Next-only), and build_switch_list refuses a spec whose off arm would not change the engine's
MODEL_KIND=$("$PYTHON" - "$CFG_SRC" <<'PY'
import json, sys
try:
    cfg = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    print("flash")          # unreadable JSON: the file-exists check above passed, so the default list is used
    raise SystemExit(0)
name = str(cfg.get("model_name") or "").lower()
fam = str((cfg.get("installer") or {}).get("family") or "").lower()
print("qwen4" if "qwen4" in name or fam == "qwen4" else "flash")
PY
) || MODEL_KIND=flash
build_switch_list "$MODEL_KIND"
echo "switch list: the $([ "$MODEL_KIND" = qwen4 ] && printf 'Qwen4' || printf 'Flash-Next') list (the config's model)"

CFG_GPU=$("$PYTHON" - "$CFG_SRC" <<'PY'
import json, sys
try:
    cfg = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    print("?")
    raise SystemExit(0)
g = cfg.get("gpu")
if isinstance(g, (list, tuple)):
    items = g
elif isinstance(g, int) and not isinstance(g, bool):
    items = [g]
elif isinstance(g, str):
    items = [p.split(":")[0] for p in g.split(",")]
else:
    items = []
print(",".join(str(x).strip() for x in items if str(x).strip()) or "?")
PY
) || CFG_GPU="?"

MAXCTX=$(printf '%s\n' $CONTEXTS | sort -n | tail -1)   # the biggest read dominates the estimate (CONTEXTS= changes it)
RUN_SECONDS=$(( 300 + MAXCTX / 200 + 2 * READ_CTX / 200 + 3 * DECODE / 15 + 3 * ID_TOKENS / 15 + 30 ))   # the load, the reads at ~200 tok/s, the answers at ~15 tok/s
WARM_SECONDS=$(( 300 + MAXCTX / 200 + 2 * READ_CTX / 200 + 2 * DECODE / 15 ))
                                             # a throwaway FULL pass: the load, the reads, the answers, no probes
TOTAL=$(( ( ${#SW[@]} + 1 ) * 2 * PAIRS ))
WARMS=$(( TOTAL ))                           # --warm: one full throwaway pass before every measured run
EXTRA=0
[ "$WARM" = 1 ] && EXTRA=$WARMS
say "the plan"
printf 'switches: %d + NOISE   pairs: %s   runs: %s   contexts: %s   decode: %s tok   port: %s   out: %s\n' \
    "${#SW[@]}" "$PAIRS" "$TOTAL" "$CONTEXTS" "$DECODE" "$PORT" "$OUT"
if [ "$CFG_GPU" != "?" ] && [ "$(printf '%s' "$CFG_GPU" | awk -F, '{print NF}')" -gt 1 ]; then
    printf 'cards (the config'"'"'s gpu, nvidia-smi numbers): %s - a SPLIT: every card is checked sm_6x, every run\n' \
        "$CFG_GPU"
    printf '  samples every card state, a pair counts only when every card of both runs shares its state, and the\n'
    printf '  table is one table for the config - the split is the unit under measurement, not each card\n'
else
    printf 'cards (the config'"'"'s gpu, nvidia-smi numbers): %s\n' "$CFG_GPU"
fi
printf 'card state: each run records the card (sm/mem clocks, max clocks, pstate, power draw and limit, temperature,\n'
printf '  throttle reasons) before, during and after itself, and a delta is taken only over pairs whose two runs share\n'
printf '  a clock state.  Speed state: a sweep whose dec_0 splits into a fast and a slow cluster (night 2: the host-\n'
printf '  side page-cache alternation, invisible to the card) is paired within its cluster too, and the report flags\n'
printf '  a sequence-position correlation.  Nothing about the card is touched unless --lock-clocks is given.\n'
printf 'warm-ups: %s throwaway full pass(es) (--warm: %s)   clock lock: %s\n' \
    "$([ "$WARM" = 1 ] && printf '%d' "$WARMS" || printf 'none')" "$([ "$WARM" = 1 ] && echo on || echo off)" \
    "$([ "$LOCK_CLOCKS" = 1 ] && echo "sudo nvidia-smi -lgc for the run (opt-in)" || echo off)"
printf 'rough wall time: %.1f h (a run is the model load plus its reads; --only / PAIRS= / CONTEXTS= scope it)\n' \
    "$(awk -v n="$TOTAL" -v s="$RUN_SECONDS" -v w="$EXTRA" -v ws="$WARM_SECONDS" 'BEGIN { printf "%.1f", (n*s + w*ws) / 3600 }')"
for s in "${SW[@]}"; do printf '  %s\n' "$s"; done
[ "$DRY" = 1 ] && exit 0          # the plan alone: no card, no llama-swap, nothing started

# ---- the disk gate (12-02: the sweep filled an install and then the box to 99%): before anything starts, the ----
# ---- filesystem under --out must be able to hold EVERY arm's session folder at once - the worst case the ----
# ---- per-arm cleanup above is meant to never reach, so a box that cannot hold it never starts the sweep at all
PER_SESSION=$(session_size_estimate) || PER_SESSION=""
if [ -n "$PER_SESSION" ]; then
    WHY="$TOTAL arms x $PER_SESSION bytes (the config's own session folder)"
else
    PER_SESSION=$(( 20 * 1024 * 1024 * 1024 ))
    WHY="$TOTAL arms x 20 GB (the config's session size is unknown)"
fi
mkdir -p "$DIR" || fail "cannot write $DIR"
space_gate "$DIR" "$(( TOTAL * PER_SESSION ))" "$WHY" || exit 1

# ---- the card guard: the config's own gpu - ONE card, or a SPLIT of sm_6x cards (issue #4's 2x P40).  Every card ----
# ---- of the list must be a P40 (ALLOW_OTHER_GPU=1 for another sm_6x box) and, when nvidia-smi answers it, a 6.x ----
# ---- compute capability, so a split sweep is all-sm_6x; a second GPU outside the config's list is never used. ------
CARD=$("$PYTHON" - "$CFG_SRC" <<'PY'
import json, subprocess, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
g = cfg.get("gpu")
if isinstance(g, (list, tuple)):
    items = g
elif isinstance(g, int) and not isinstance(g, bool):
    items = [g]
elif isinstance(g, str):
    items = [p.split(":")[0] for p in g.split(",")]
else:
    items = []
idx = [int(str(x).strip()) for x in items if str(x).strip() != ""]
if not idx:
    sys.exit("the config names no card (gpu): the sweep measures the config's own cards")
if len(set(idx)) != len(idx):
    sys.exit("the config's gpu names a card twice: %r" % (g,))
def smi(field):
    out = subprocess.run(["nvidia-smi", "--query-gpu=" + field, "--format=csv,noheader"],
                         capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit("nvidia-smi did not answer (--query-gpu=%s): %s" % (field, out.stderr.strip() or "no output"))
    return [n.strip() for n in out.stdout.splitlines()]
names = smi("name")
for i in idx:
    if i < 0 or i >= len(names):
        sys.exit("nvidia-smi has no card %d (it lists %d)" % (i, len(names)))
caps = []
try:
    caps = smi("compute_cap")     # an older driver may not answer it: the name check below then carries the guard
except SystemExit:
    caps = []
for i in idx:
    cap = caps[i] if i < len(caps) else ""    # caps is nvidia-smi's FULL per-physical-card list: card i's own
                                              # capability is caps[i], never the position in the config's gpu list
                                              # (a non-prefix list like [0,2] would otherwise read another card's cap)
    if cap and not cap.startswith("6."):
        sys.exit("card %d is compute capability %s, not sm_6x: a split sweep is all-sm_6x (P40 / P100 / GTX 10)"
                 % (i, cap))
print("\n".join("%d|%s" % (i, names[i]) for i in idx))
PY
) || { echo "$CARD" >&2; exit 1; }
GPU_INDEXES=() GPU_NAMES=()
while IFS='|' read -r ci cn; do
    [ -n "$ci" ] && { GPU_INDEXES+=("$ci"); GPU_NAMES+=("$cn"); }
done <<< "$CARD"
GPU_INDEX=${GPU_INDEXES[0]}
GPU_NAME=${GPU_NAMES[0]}
echo "cards: nvidia-smi $(IFS=,; printf '%s' "${GPU_INDEXES[*]}") = $(IFS=,; printf '%s' "${GPU_NAMES[*]}") (the config's own gpu; one card, or a split of ${#GPU_INDEXES[@]} - a second GPU outside the list is never used)"
for ci in "${!GPU_INDEXES[@]}"; do
    case "${GPU_NAMES[$ci]}" in
        *P40*) : ;;
        *) [ "$ALLOW_OTHER_GPU" = 1 ] || { echo "card ${GPU_INDEXES[$ci]} is '${GPU_NAMES[$ci]}', not a P40: ALLOW_OTHER_GPU=1 to sweep it anyway"; exit 1; } ;;
    esac
done

busy_check
mkdir -p "$DIR/cfg" "$DIR/probes" || fail "cannot write $DIR"
stamped_batch() {   # PLAN-g1-no-stale-resume: this sweep's own identity, and the rule that keeps a resume from
                    # resuming somebody else's runs.  Every runs.jsonl line carries it (measure() stamps the
                    # line), and before the first run the lines of ANOTHER tree, config or engine build - or
                    # every line under FRESH=1 - are moved under $DIR/stale/<time>/ and never reused.  The
                    # 12-22 incident: a resumable batch picked up runs another build had recorded and judged
                    # the new build on them.  A tree without tools/card_tests/batch_stamp.py leaves the sweep
                    # unstamped and says so, rather than resuming blind.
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

port_pids() {   # whatever still holds the port (a previous run's engine child outlived its launcher)
    ss -ltnp 2>/dev/null | grep ":$PORT " | grep -oE "pid=[0-9]+" | cut -d= -f2
    lsof -nP -t -i "TCP:$PORT" -s TCP:LISTEN 2>/dev/null
    true
}
cleanup() {   # the port is ours again: this run's server and whatever still holds it (its engine child)
    [ -f "$DIR/serve.pid" ] || return 0
    kill "$(cat "$DIR/serve.pid")" 2>/dev/null
    # `p` is LOCAL and must stay local: the sweep's own loop is `for p in $(seq 1 $PAIRS)` and run_one calls this
    # cleanup at the end of the arm, so an un-local p left the loop variable holding the engine child's PID - the
    # SECOND arm of every pair then recorded pair=1824531 (a pid, night 1's "pair 1824531") while the first arm
    # recorded pair=1.  That is also why the identity column said "no runs": on and off never shared a pair key.
    local p
    for p in $(port_pids); do kill "$p" 2>/dev/null; done
    true
}

sessions_cleanup_all() {   # every sessions.* folder this sweep made: the engines are stopped and nothing reads
                           # them again, so only the logs, the test configs and runs.jsonl stay.  The 12-02
                           # incident: run_one removed only OTHER runs' folders older than 10 min, never its own
                           # and never at the end, and ~74 folders of 1.5 GB stayed behind (189 GB)
    [ -n "${DIR:-}" ] && [ -d "$DIR" ] || return 0
    rm -rf "$DIR"/sessions.*
    true
}

# ---- the clock lock: opt-in (--lock-clocks), never the default, because this card runs production.  On a split, ----
# ---- every card of the config's gpu list is locked and given back, so the whole sweep measures one state. ----------
LOCK_DONE=""      # what was taken, PER CARD: "<card>:lgc" / "<card>:rmc" tokens - a card's successful lock never
                  # overwrites what another card took (a plain assignment lost the first card's "rmc" when a later
                  # card's -lgc succeeded), and nothing is given back on a card the sweep did not lock; empty means
                  # there is nothing to give back

max_clock_line() {   # EVERY card's own maximum clocks as "<idx> sm mem" lines ("?" when nvidia-smi will not say), so
                     # the lock command and the printed hint use each card's numbers and never an invented one
    local ci
    for ci in "${!GPU_INDEXES[@]}"; do
        printf '%s %s\n' "${GPU_INDEXES[$ci]}" \
            "$("$PYTHON" "$GPU_STATE_PY" --max-clocks "${GPU_INDEXES[$ci]}" 2>/dev/null || printf '? ?')"
    done
}

lock_clocks() {   # hold every card of the sweep at its maximum clocks, so each run measures one clock state - the
                  # only way to be SURE the cards do not move under the measurement (the table can otherwise only
                  # drop the pairs that visibly changed state).  Needs root, changes the cards for every process on
                  # the box, so it is opt-in; the driver refusing it is printed and the sweep carries on, with its
                  # pairs judged on the state each run actually recorded
    local ci maxs msm mmem out rc
    while read -r ci maxs; do
        [ -n "$ci" ] || continue
        msm=${maxs%% *} ; mmem=${maxs##* }
        if [ "$msm" = "?" ]; then
            echo "NOTE: --lock-clocks was asked for but card $ci's nvidia-smi gave no maximum clocks; by hand:"
            echo "  sudo nvidia-smi -lgc <max>,<max> -i $ci      sudo nvidia-smi -rgc -i $ci (afterwards)"
            continue
        fi
        echo "-- --lock-clocks: holding card $ci at $msm MHz for the sweep (root, and it affects every"
        echo "   process on this box - production was already checked; the clocks are given back when the sweep ends)"
        out=$(sudo nvidia-smi -lgc "$msm,$msm" -i "$ci" 2>&1); rc=$?
        [ -z "$out" ] || printf '%s\n' "$out" | sed 's/^/   /'
        if [ "$rc" = 0 ]; then
            LOCK_DONE="${LOCK_DONE:+$LOCK_DONE }${ci}:lgc"
        else
            echo "   the driver refused the SM clock lock (rc=$rc): the sweep runs unlocked and its table marks the pairs"
            echo "   it cannot vouch for.  By hand: sudo nvidia-smi -lgc $msm,$msm -i $ci"
        fi
        if [ "$mmem" != "?" ]; then
            out=$(sudo nvidia-smi -lmc "$mmem,$mmem" -i "$ci" 2>&1); rc=$?
            [ -z "$out" ] || printf '%s\n' "$out" | sed 's/^/   /'
            if [ "$rc" = 0 ]; then
                LOCK_DONE="${LOCK_DONE:+$LOCK_DONE }${ci}:rmc"
            else
                echo "   the memory clock was not locked (rc=$rc - many Tesla boards refuse -lmc); the recorded clocks say"
                echo "   which state each run really measured"
            fi
        fi
    done <<EOF
$(max_clock_line)
EOF
}

unlock_clocks() {   # give back, PER CARD, whatever --lock-clocks took (LOCK_DONE's "<card>:lgc" / "<card>:rmc"
                    # tokens): this box serves production, the sweep does not keep the cards, and a card the sweep
                    # locked nothing on is not touched either - -rgc/-rmc on it would reset clocks another process
                    # may have taken on it during the sweep
    [ -n "$LOCK_DONE" ] || return 0
    echo "-- giving the cards back their default clocks (--lock-clocks took:$LOCK_DONE)"
    local tok ci what
    for tok in $LOCK_DONE; do
        ci=${tok%%:*}
        what=${tok##*:}
        case "$what" in
            lgc) sudo nvidia-smi -rgc -i "$ci" 2>&1 | sed 's/^/   /' ;;
            rmc) sudo nvidia-smi -rmc -i "$ci" 2>&1 | sed 's/^/   /' ;;
        esac
    done
    LOCK_DONE=""
}

finish() {   # the EXIT path: the clocks this run took on, then the port, then every session folder the sweep
             # made - the 12-02 run left 189 GB of them behind, and an interrupted run left whatever its last
             # arm had made.  finish is idempotent, so the INT/TERM traps and the EXIT trap can both run it
    [ -n "$LOCK_DONE" ] && unlock_clocks
    cleanup
    sessions_cleanup_all
}
card_hold_take "p40_sweep.sh" "card test p40_sweep.sh"   # (PLAN card-hold: production stays off the cards)
trap finish EXIT
trap 'finish; exit 130' INT     # Ctrl-C: the server on the port dies and its session folder goes with it
trap 'finish; exit 143' TERM

# ---- the fixed prompts: the same text in every run, so each run reads fresh but stays comparable ------------------
"$PYTHON" - "$DIR/probes" "$CONTEXTS" <<'PY' || fail "could not write the probe prompts"
import pathlib, random, sys
d, contexts = pathlib.Path(sys.argv[1]), sys.argv[2].split()
words = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa "
         "quebec romeo sierra tango uniform victor whiskey xray yankee zulu analysis bucket canyon engine floor "
         "gamma hinge input junction latent metric needle oracle pixel query radio sector token unity vector "
         "window xenon yield zenith").split()
def filler(n, seed):
    rng = random.Random(seed)
    out, got = [], 0
    while got < n:
        w = rng.choice(words)
        out.append(w)
        got += len(w) + 1
    return " ".join(out)
for c in contexts:                              # ~4 characters a token; 0 is a short prompt
    n = int(c)
    (d / f"ctx{n}.txt").write_text(f"P40 sweep prompt of about {n} tokens: {filler(max(n, 8) * 4, f'p40a-ctx{n}')}\n",
                                   encoding="utf-8")
for i, q in enumerate(("Reply with the single word OK.",
                       "What is 17 times 4? Answer with the number only.",
                       "Spell the word saguaro, one letter at a time, separated by spaces.")):
    (d / f"id{i}.txt").write_text(q + "\n", encoding="utf-8")
PY

# the kernel-level identity target of SAGUARO_PATTN_SM60, once, before the card work starts
if [ -n "$QFN_BUILD" ] && [ -x "$QFN_BUILD/qsa_pattn_parity" ]; then
    say "qsa_pattn_parity (the identity target of SAGUARO_PATTN_SM60)"
    if "$QFN_BUILD/qsa_pattn_parity" > "$DIR/qsa_pattn_parity.log" 2>&1; then
        echo "qsa_pattn_parity: OK ($(tail -1 "$DIR/qsa_pattn_parity.log"))"
    else
        echo "qsa_pattn_parity: FAILED - see $DIR/qsa_pattn_parity.log"; tail -5 "$DIR/qsa_pattn_parity.log"
    fi
elif [ -n "$QFN_BUILD" ]; then
    echo "NOTE: QFN_BUILD=$QFN_BUILD has no qsa_pattn_parity: SAGUARO_PATTN_SM60's identity stays unchecked"
fi

# ---- one arm of one pair: write its config, start, measure, stop, append one runs.jsonl line -----------------------
GPU_STATE_PY=tools/card_tests/p40_gpu_state.py

gpu_state_json() {   # one sample of EVERY card the sweep measures, as one compact JSON line: a one-card sweep is the
                     # flat sample of --gpu N; a split is {"<idx>": sample, ...} keyed by nvidia-smi index (what
                     # p40_gpu_state.is_split() reads back).  The OFF arm of night 1 (an unchanged engine) measured
                     # 16.40 / 21.40 / 16.35 / 21.25 tok/s across switches: the card ran the sweep in two clock
                     # states, and a run that does not say which one it ran in cannot be compared with anything, so
                     # every run keeps a sample - of every card of the split - before, during and after itself
    if [ "${#GPU_INDEXES[@]}" -gt 1 ]; then
        "$PYTHON" - "$(IFS=,; printf '%s' "${GPU_INDEXES[*]}")" <<'PY' 2>/dev/null \
            || printf '{"error": "the state sampler did not run for the split"}'
import json, sys
sys.path.insert(0, "tools/card_tests")
import p40_gpu_state as gs
print(json.dumps({g: gs.sample(g) for g in sys.argv[1].split(",")}, sort_keys=True))
PY
    else
        "$PYTHON" "$GPU_STATE_PY" --gpu "$GPU_INDEX" 2>/dev/null \
            || printf '{"error": "the state sampler did not run: %s"}' "$GPU_STATE_PY"
    fi
}
gpu_state_show() {   # one already-taken sample, as one readable line (a split's line names every card)
    "$PYTHON" "$GPU_STATE_PY" --show "$1" 2>/dev/null || printf '(no sample)'
}

write_cfg() {   # write_cfg <file> <on|off> <NAME> <value> <offvalue> <session-dir>.  Every arm sets its value
                # EXPLICITLY: the on arm the switch's on value, the off arm the switch's DOCUMENTED off value -
                # never unset.  Unsetting is what made the sm_61 sweep's off arm "on": SAGUARO_PATTN_SM60 is ON by
                # default on Pascal (nv_default_env()'s mj==6&&mn==1 entry), so an off arm that unsets gets the
                # default's 1 and both arms run the switch.  The off value comes from switch_off_value() (the caller
                # passes it), so the two arms always differ by exactly the one switch.
    "$PYTHON" - "$CFG_SRC" "$1" "$2" "$3" "$4" "$5" "$6" "$ELOG" \
              "$PORT" "$TABLE" <<'PY' || fail "could not write the test config"
import json, os, pathlib, sys
src, dst, mode, name, val, offval, sess, log, port, table = sys.argv[1:11]
cfg = json.load(open(src, encoding="utf-8"))
args = list(cfg.get("args") or [])
env = cfg.setdefault("env", {})
if "--session-dir" in args:
    args[args.index("--session-dir") + 1] = sess
else:
    slot = [k for k in env if k.endswith("_SLOT_DIR")]      # (GLM/DS4/ik2 name it in the env: *_SLOT_DIR)
    for k in slot:
        env[k] = sess
    if not slot:
        args += ["--session-dir", sess]
cfg["args"] = args
pathlib.Path(sess).mkdir(parents=True, exist_ok=True)
cfg.pop("api_key", None)          # the readiness poll and the requests send none
cfg["log"] = log                  # the engine's stderr: the request figures are read from here
cfg["port"] = int(port)
cfg["idle_unload_s"] = 0          # no idle unload between the measured requests of one run
if name == "-":
    pass                        # the noise arm: neither arm touches the environment
elif mode == "on":
    env[name] = val
else:
    env[name] = offval          # the off arm: the switch's documented off value, EXPLICIT - never unset, because
                                # the engine's own default table would re-apply the on value (PATTN on sm_6x)
if table != "1":
    env["SAGUARO_SM61_DEFAULTS"] = "0"    # a filled sm_61 table would set members of this very list (TABLE=1 keeps it)
if os.environ.get("SAGUARO_TEST_EXE"):
    cfg["exe"] = os.environ["SAGUARO_TEST_EXE"]              # a candidate engine from tools/qfn/build.sh
json.dump(cfg, open(dst, "w", encoding="utf-8"), indent=1)
PY
}

measure() {   # measure <switch> <pair> <arm> [record=1]: warm-up, the measured requests, the
              # identity probes; the card's own state before / during / after (EVERY card of a split); one jsonl
              # line.  record=0 runs the SAME requests and writes NOTHING - it is a --warm pass (night 2: only a
              # full pass through the request sequence reorders the page cache the way a measured run does; a
              # 16-token touch does not).  The "before" sample is taken HERE, after the warm-up request - not
              # between runs, where the resting card is at its idle clocks (sm=544 mem=405 on a P40) and a run
              # recorded in that state never pairs with the hot state its figures belong to (issue #4's box:
              # idle-clock befores fed the table drift drops and SIGN-SPLIT rows)
    "$PYTHON" - "$PORT" "$ELOG" "$DIR/probes" "$CONTEXTS" "$READ_CTX" "$DECODE" "$ID_TOKENS" "$1" "$2" "$3" \
              "$RUNS" "$(IFS=,; printf '%s' "${GPU_INDEXES[*]}")" "$(IFS=,; printf '%s' "${GPU_NAMES[*]}")" \
              "${4:-1}" "${STAMP_JSON:-}" <<'PY' || return 1
import hashlib, json, os, re, sys, time, urllib.request
port, elog, probes, contexts, read_ctx, decode, id_tok, sw, pair, arm, runs_path, gpu, gname, record, stamp_json \
    = sys.argv[1:16]
try:
    stamp = json.loads(stamp_json) if stamp_json.strip() else {}
except ValueError:
    stamp = {}
gpus = [g for g in gpu.split(",") if g != ""]
contexts = contexts.split()
decode, id_tok = int(decode), int(id_tok)
sys.path.insert(0, "tools/card_tests")          # the sampler/signature helper the report uses too
try:
    import p40_gpu_state as gs
except Exception as e:                          # a missing helper costs the bookkeeping, never the measurement
    gs = None
    CARD_ERR = "the state sampler is unusable: %s" % e
else:
    CARD_ERR = None


def card_sample():
    if gs is None:
        return {"error": CARD_ERR}
    if len(gpus) > 1:                          # a split: one sample per card, keyed by nvidia-smi index
        return {g: gs.sample(g) for g in gpus}
    return gs.sample(gpus[0])


def size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


# the engine's own summary line (generate.cpp's serve loop): the read and decode figures it measured for that request
SUMMARY = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+)(?: of \d+)? read in ([\d.]+) ms \(([\d.]+) tok/s\), "
                     r"(\d+) generated in ([\d.]+) ms \(([\d.]+) tok/s\)")
# with --batch N (parallel > 1) 1.3.9 serves each request in a batch slot and logs it as two lines instead of the
# serve: summary: "slot S admitted ...: N prompt tokens (R reused) read in X ms" and, last, "slot S's answer done
# (...): M generated in Y ms (Z tok/s)" - turned here into the summary's 8 groups so the rest reads them unchanged
BATCH_READ = re.compile(r"saguaro batch: slot (\d+) admitted beside the decoding slots: (\d+) prompt tokens "
                        r"\((\d+) reused\) read in ([\d.]+) ms")
BATCH_DONE = re.compile(r"saguaro batch: slot (\d+)'s answer done \([^)]*\): (\d+) generated in ([\d.]+) ms "
                        r"\(([\d.]+) tok/s\)")

def match_summary(text):
    m = SUMMARY.search(text)
    if m:
        return m.groups()
    d = BATCH_DONE.search(text)              # written after the answer: until it lands the request is not done
    if not d:
        return None
    reads = [r for r in BATCH_READ.finditer(text, 0, d.start()) if r.group(1) == d.group(1)]
    if not reads:
        return None
    r = reads[-1]
    tok, reused, ms = int(r.group(2)), int(r.group(3)), float(r.group(4))
    rate = 1000.0 * (tok - reused) / ms if ms > 0 else 0.0
    return (str(tok), str(reused), str(tok - reused), r.group(4), "%.1f" % rate, d.group(2), d.group(3), d.group(4))

MODEL = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=60))["data"][0]["id"]

def ask(text, n):
    body = json.dumps({"model": MODEL, "temperature": 0, "max_tokens": n,
                       "messages": [{"role": "user", "content": text}]}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=7200) as r:
        out = json.loads(r.read())
    return out["choices"][0]["message"]["content"] or "", time.time() - t0

def wait_summary(off, what, limit=1800):
    """the engine writes its summary line AFTER the answer went out: wait for it, or the figures shift by one request"""
    until = time.time() + limit
    while time.time() < until:
        sz = size(elog)
        if sz > off:
            with open(elog, "r", encoding="utf-8", errors="replace") as f:
                f.seek(off)
                g = match_summary(f.read())
            if g:
                time.sleep(0.5)               # let a later line land before the next request reads the offset
                return g
        time.sleep(0.5)
    sys.exit(f"no engine summary line for the {what} request: its log line does not match the expected shape "
             f"(the figures would be read from the wrong request, so the run stops)")

fig = {}
ask("P40 sweep warm-up.", 16)                    # the first launches, the routers' first reads
wait_summary(0, "warm-up")                       # its own line, before the measured requests' offsets
# this run's "before" sample: taken once the warm-up request has the card up at its working clocks.  Between two
# runs the card rests at its idle clocks (sm=544 mem=405 on a P40), and a run recorded in that state never pairs
# with the hot state its measured figures belong to - the drift drops and SIGN-SPLIT rows issue #4's box saw
state_before = card_sample()
time.sleep(2)
# a twin that never fired measures the OFF path and prints a quiet off==on row, so the on arm of these three must see
# the engine name the switch in its log (a typo in the switch name, or for SAGUARO_SM61_Q8ROWS1 a model whose Q8_0
# matrices the packed q8_sm60 kernel already covers - see the header - fails here instead of posing as a result):
MARK = {"SAGUARO_ATTN_V3": "saguaro attn-v3:",
        "SAGUARO_ARGMAX_ROWS_SM61": "saguaro argmax-rows-sm61:",
        "SAGUARO_SM61_Q8ROWS1": "saguaro q8rows1 sm61:"}
if arm == "on" and sw in MARK:
    with open(elog, "r", encoding="utf-8", errors="replace") as f:
        if MARK[sw] not in f.read():
            sys.exit(f"the engine log has no '{MARK[sw]}' line: this on arm never took effect, so the run would measure "
                     f"the off path - check the switch name, and for SAGUARO_SM61_Q8ROWS1 bench SAGUARO_Q8_SM60=1 "
                     f"beside it (its off arm =0) or run the sweep with TABLE=1 and a filled sm_61 table: the packed "
                     f"Pascal kernel otherwise covers the same Q8_0 matrices, and SAGUARO_Q8_SM60=0 is refused as a "
                     f"spec - its value IS the switch's documented off value")
for c in contexts:
    text = open(os.path.join(probes, f"ctx{c}.txt"), encoding="utf-8").read()
    off = size(elog)
    _reply, wall = ask(text, decode if int(c) else max(32, decode))
    g = wait_summary(off, f"ctx{c}")
    fig["dec_" + c] = float(g[7])                # the engine's own decode tok/s (8 groups: prompt reused read ms
    if int(c) == int(read_ctx):                  # tok/s generated ms tok/s - the last is the decode one
        fig["read_" + read_ctx] = float(g[4])    # its prompt-read tok/s (new tokens only)
    fig["ttft_" + c] = round(wall, 2)
card_during = card_sample()      # the card as it was for the measured figures: taken while the engine still runs,
                                 # so the clocks are the state those tok/s belong to, not the idle ones of a rest
ids = []
for i in range(3):
    text = open(os.path.join(probes, f"id{i}.txt"), encoding="utf-8").read()
    off = size(elog)
    got, _ = ask(text, id_tok)
    wait_summary(off, f"identity probe {i}")
    ids.append(got)
card_after = card_sample()       # the end of the run, server still up: the run's second hot sample (a pair of hot
                                 # samples that disagree is a run that drifted mid-run - see p40_gpu_state.run_sig)
gate = "parity" if sw.startswith("SAGUARO_PATTN_SM60") else (
       "KL" if sw.startswith("SAGUARO_GDN_CHUNK") else "bitwise")
line = {"switch": sw, "pair": int(pair), "arm": arm, "fig": fig, "gate": gate,
        "ident": hashlib.sha256("\n".join(ids).encode()).hexdigest()[:16],
        "stamp": stamp,
        "gpu": f"{gpu}:{gname}",
        "gpu_state": {"before": state_before, "during": card_during, "after": card_after},
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
if record == "1":
    with open(runs_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
    print("   " + "  ".join(f"{k}={v}" for k, v in sorted(fig.items())) + "  ident=" + line["ident"])
else:
    print("   warm pass done (its figures and its ident are NOT recorded): "
          + "  ".join(f"{k}={v}" for k, v in sorted(fig.items())))
if gs is not None:
    print("   card before: " + gs.fmt_state(state_before))   # (after the warm-up request: the card is up, not resting)
    print("   card during: " + gs.fmt_state(card_during))
    print("   card after:  " + gs.fmt_state(card_after))
PY
}

serve_start() {   # serve_start <config> <serve-log> <label>: a free port, the server, the readiness wait - the same
                  # start every run does, so a warm-up run really is a run (its label names it in the failure text)
    local cf=$1 slog=$2 label=$3 _
    for _ in $(seq 1 60); do                     # start only on a free port: a held one means the old engine is in there
        [ -z "$(port_pids)" ] && break
        sleep 1
    done
    [ -z "$(port_pids)" ] || fail "port $PORT is still held by $(port_pids | tr '\n' ' ') - stop the server on it first"
    # wait for the cards to empty (PLAN-gate-wait-cards-empty): the server that just stopped may still be
    # releasing VRAM, and a load started then OOMs at init - the config's own cards are the ones that matter
    if [ -f tools/gate/cards.py ]; then
        "$PYTHON" tools/gate/cards.py wait --gpus "$(IFS=,; printf '%s' "${GPU_INDEXES[*]}")" \
            --below-mib 1024 --timeout-s 180 \
            || fail "$label: the cards did not empty in 180 s (the helper above names the holder)"
    else
        echo "NOTE: no tools/gate/cards.py here: the cards-empty wait could not run"
    fi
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

run_one() {   # run_one <spec> <index> <pair> <arm>
    local spec=$1 idx=$2 pair=$3 arm=$4
    local name=${spec%%=*} val=${spec#*=} sw=$spec
    [ "$val" = "$spec" ] && val=1
    [ "$sw" = "NOISE" ] && { name="-"; val="-"; }      # the noise arm: neither arm sets anything
    local off; off=$(switch_off_value "$name"); [ "$name" = "-" ] && off="-"   # the off arm's explicit value
    if already_ran "$sw" "$pair" "$arm"; then
        echo "-- $sw pair $pair $arm: already in runs.jsonl from this tree/config/build, kept (FRESH=1 to redo)"
        return 0
    fi
    busy_check                                   # production may have woken up between two runs
    local cf="$DIR/cfg/run$idx-$pair-$arm.json" slog="$DIR/serve-$idx-$pair-$arm.log"
    # (no card sample here any more: between two runs the card rests at its idle clocks - sm=544 mem=405 on a P40 -
    #  and a run recorded in that state never pairs with the hot state its figures belong to.  measure() takes the
    #  "before" sample after this run's warm-up request, when the card is up at its working clocks)
    # every run gets its OWN engine log: the request figures are read by byte offset, and an offset only means
    # "this run's first request" in a file that starts empty
    ELOG="$DIR/engine-$idx-$pair-$arm.log"
    : > "$ELOG"
    local sess="$DIR/sessions.$$-$(date -u +%Y%m%d-%H%M%S)-$RANDOM"
    write_cfg "$cf" "$arm" "$name" "$val" "$off" "$sess"
    echo "-- $sw pair $pair arm=$arm on :$PORT (card $(IFS=,; printf '%s' "${GPU_INDEXES[*]}") $(IFS=,; printf '%s' "${GPU_NAMES[*]}")), log $slog"
    serve_start "$cf" "$slog" "$sw pair $pair $arm"
    measure "$sw" "$pair" "$arm" || fail "$sw pair $pair $arm: the measurement failed (a line goes to runs.jsonl only on success, so a finished run is kept and this one is simply redone on the next start)"
    cleanup
    rm -f "$DIR/serve.pid"
    sleep 5
    # the arm's OWN session folder goes the moment the arm is done: its server is stopped (cleanup above) and
    # nothing reads the folder after.  The old line removed only folders older than 10 min - never this arm's,
    # never at the end - and the 12-02 sweep left ~74 of them, ~1.5 GB each, inside the tree it ran from
    rm -rf "$sess"
}

warm_run() {   # warm_run <spec> <index> <pair> <arm>: --warm's predecessor of ONE measured run - the SAME config,
               # the SAME env and the SAME request sequence as the run that follows it, with nothing recorded.
               # Night 2 ran the old warm (a 16-token touch ahead of a PAIR, env deliberately unset) and still
               # alternated: a run's speed state comes from what the server BEFORE it touched, only a full pass
               # reorders the page cache the way a measured run does, and an unset-env predecessor is not the
               # predecessor the off arm got.  With the arm's own full pass immediately before every measured run,
               # both arms start one flip past an identical predecessor and share a state.  The pass never gates:
               # a failure says NOTE and the measured run runs anyway.  Skipped when this arm is already in
               # runs.jsonl, so resuming never pays for a useless load.
    local spec=$1 idx=$2 pair=$3 arm=$4
    if already_ran "$spec" "$pair" "$arm"; then
        return 0
    fi
    local name=${spec%%=*} val=${spec#*=}
    [ "$val" = "$spec" ] && val=1
    [ "$spec" = "NOISE" ] && { name="-"; val="-"; }
    local off; off=$(switch_off_value "$name"); [ "$name" = "-" ] && off="-"   # the arm's own off value too
    local cf="$DIR/cfg/warm-$idx-$pair-$arm.json" slog="$DIR/serve-warm-$idx-$pair-$arm.log"
    ELOG="$DIR/engine-warm-$idx-$pair-$arm.log"  # its own log: the offsets measure() uses start at 0
    : > "$ELOG"
    local sess="$DIR/sessions.$$-$(date -u +%Y%m%d-%H%M%S)-$RANDOM-w$arm"
    write_cfg "$cf" "$arm" "$name" "$val" "$off" "$sess"   # the arm's own environment: the run behind it must match
    echo "-- warm-up for $spec pair $pair arm=$arm (throwaway FULL pass: its figures are not recorded), log $slog"
    busy_check
    serve_start "$cf" "$slog" "warm-up for $spec pair $pair $arm"
    measure "$spec" "$pair" "$arm" 0 || echo "NOTE: the warm-up pass failed; the measured run runs anyway"
    echo "   card after:  $(gpu_state_show "$(gpu_state_json)")"   # (the card at rest once the pass's server is down)
    cleanup
    rm -f "$DIR/serve.pid"
    sleep 5
    rm -rf "$sess"   # the warm pass is done and its server stopped: its throwaway session folder goes too
                     # (night 2 ran --warm: every warm pass made one of these and nothing ever removed it)
}

if [ "$LOCK_CLOCKS" = 1 ]; then                  # opt-in only: the card is shared with production
    lock_clocks
    echo "   card now: $(gpu_state_show "$(gpu_state_json)")"
fi
[ "$WARM" = 1 ] && echo "NOTE: --warm adds one throwaway FULL pass (the arm's own config) before every measured run -"
[ "$WARM" = 1 ] && echo "the sweep costs about twice its requests, and both arms of a pair then start from one state;"
[ "$WARM" = 1 ] && echo "the warm-up's own numbers are never recorded."

say "the sweep: ${#SW[@]} switches + NOISE, $PAIRS pairs, rotated order"
i=0
for spec in "${SW[@]}"; do
    i=$((i + 1))
    for p in $(seq 1 "$PAIRS"); do
        # the order rotates with the pair AND the switch index: half the pairs start off-then-on, half on-then-off, and
        # which half moves on every switch, so no arm always eats a neighbour's job.  The rotation cannot bias a
        # STATE any more: with --warm every arm's measured run starts after its own identical full pass (night 2
        # showed the state comes from the server immediately before), and without --warm a pair whose two arms land
        # on opposite sides of an alternation is dropped and flagged by the table instead of reported as a delta.
        if [ $(( (p + i) % 2 )) -eq 0 ]; then order="off on"; else order="on off"; fi
        for arm in $order; do
            [ "$WARM" = 1 ] && warm_run "$spec" "$i" "$p" "$arm"
            run_one "$spec" "$i" "$p" "$arm"
        done
    done
done
for p in $(seq 1 "$PAIRS"); do                   # the noise arm: the baseline against itself
    if [ $(( (p + 1) % 2 )) -eq 0 ]; then order="off on"; else order="on off"; fi
    for arm in $order; do
        [ "$WARM" = 1 ] && warm_run "NOISE" 0 "$p" "$arm"
        run_one "NOISE" 0 "$p" "$arm"
    done
done

say "the table"
report
echo
echo "delta % is the on arm over the off arm, over the pairs whose two runs measured in the SAME state - the card's"
echo "clocks AND the host-side speed cluster (night 2) - (positive: the switch is faster); a pair whose two arms"
echo "ran in different states is dropped and listed below the table, and the sequence-position check says whether"
echo "the run ORDER itself was moving under the sweep.  noise % is the NOISE arm (unset against unset): the largest"
echo "delta its own same-state pairs gave, so a box that moves cannot hide behind it.  identical is the greedy"
echo "tokens against the baseline's, over every pair"
echo "measured; DIFFERS names the pair whose hashes disagree, NO PAIR MATCH that the two arms never shared a pair"
echo "number.  SIGN-SPLIT means the switch won on some same-state pairs and lost on others, past that noise floor:"
echo "its row is not a verdict, and --warm / --lock-clocks are the way to make the next one readable."
echo "A switch joins nv_default_env()'s mj == 6 && mn == 1 entry only when it is faster AND identical on every pair"
echo "(SAGUARO_PATTN_SM60 by qsa_pattn_parity, SAGUARO_GDN_CHUNK never: it changes bits and needs tools/qfn/kl.py)."
echo
echo "the run folder $DIR holds $(run_folder_bytes "$DIR") bytes (its sessions.* folders are gone; the logs, the"
echo "test configs and runs.jsonl stay)"

