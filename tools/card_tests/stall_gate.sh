#!/usr/bin/env bash
# tools/card_tests/stall_gate.sh - PLAN-no-hard-stalls step 3: the release-gate stall check's card run.
#
# A thin wrapper over tools/card_tests/stall_gate_run.py (the workload) and tools/card_tests/stall_gate.py (the
# analysis, unit-tested off-card by test_stall_gate.py).  It starts a TEST COPY of a saguaro-<model>.json (the
# first argument; without one, the newest in the repo root) on its own port (default 8094) with its own
# --session-dir, its own engine log and the engine's stall detector armed (SAGUARO_STALL_WARN_MS below the gate),
# drives the agent-like workload - 8-16 slots, 3-120 s pauses, a ~90K read, one restart mid-run - and FAILS if any
# all-slot gap exceeds GATE_MS (2 s).  The run's report carries the detector's lines whatever the verdict, so a PASS
# still says what the engine was doing between windows and a FAIL names the step that held the loop.
#
# This is the GPU half: it needs the cards and a loaded model, so the MANAGER runs it (the analysis half runs
# off-card).  SAGUARO_TEST_EXE names the candidate engine (a full path, or a build folder whose basename the
# config's exe is looked up in); without it the run uses the config's own exe.
#
#   ./tools/card_tests/stall_gate.sh                       # port 8094, 16 slots, 3 turns, 90K read, one restart
#   ./tools/card_tests/stall_gate.sh saguaro-qwen4.json    # name the config (default: the newest in the repo root)
#   SLOTS=8 TURNS=4 ./tools/card_tests/stall_gate.sh       # a smaller agent batch
#   SAGUARO_TEST_EXE=scratch/build-no-hard-stalls/qfn/saguaro-qfn ./tools/card_tests/stall_gate.sh
#
# Needs: the model set up (a saguaro-<model>.json in the repo root), the cards free (the harness's claim), the
# port free.  Everything it writes lands under --out (default scratch/stall-gate-card).
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
OUT=${OUT:-scratch/stall-gate-card}
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
[ "$PY" = "python3" ] && PY=/opt/llm/saguaro/.venv/bin/python
exec "$PY" tools/card_tests/stall_gate_run.py --out "$OUT" "$@"