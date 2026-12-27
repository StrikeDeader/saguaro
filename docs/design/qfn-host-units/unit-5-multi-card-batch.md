# Unit 5 — Several cards: layer split and batch

Parent: `docs/design/QFN-ON-HOST.md` §3 Units 5a-5e, §2 (two stages of cards,
batch beside read). Depends on Unit 1e and Unit 2. CPU only in this unit's
hands; card gates are the manager's. Not parallel-safe with Units 6-8 (touches
the host plan and the scheduler). 5a-5e are sequential.

## Goal

The layer split across cards and batch slots beside read, as host steps:
placement priced by the already-extracted `exec/split_search.hpp`, stages as
host steps, slots as `runtime/sched` steps. `serve/qfn_engine.py` stays the
default.

## Split (required: `BSlot` tables alone are ~2,162 lines, plus the split seats)

| Sub-unit | Span | Moved / changed |
|---|---|---|
| 5a | `generate.cpp:4951-5179` (~228) | Placement: split search called from the host plan at bind (`app/model_host/host_plan.hpp`), not from `main()`'s seat; two stages first, then N stages; P2P only inside 0-1 and 2-3 (RULES.md) — the search prices the pairs, never assumes all-to-all |
| 5b | `:14929-~16000` (~1,071) | `BSlot` tables, first half; elastic give (:15288) through the host's claim book |
| 5c | `~16000-17091` (~1,091) | `BSlot` tables, remainder; grow-path (:17091); park/disk saves and shared openings through the Store (extracted `conversation_file`/`session_dir`, :11389 path) — Unit 1e proved save/restore greedy; 5c proves it under batch |
| 5d | `:17091-~17967` (~876) | Grow-path continuation + pregrow (:17276) |
| 5e | `:17967-19802` (~1,835) | Pipelined groups (`--batch-groups`) + `SAGUARO_SLOT_ADMIT`, switches kept |

Each sub-unit is ≤ ~2,000 lines by span, builds and passes its CPU proof
alone, and keeps today's path the default. No sub-unit may grow past
~2,000 moved lines; split further before starting, and name the new split
here. Batch slots become host-loop steps across 5b-5e; elastic slot growth
goes through the claim book the host already runs.
- Tensor parallel is **not** in this unit (design §2/§3): QFN has no TP.
  If the card test shows layer-split + CPU lane losing to a TP baseline the
  manager supplies, that is a new unit, not a Unit 5 amendment.

## CPU proof (each sub-unit alone)

- 5a: placement for two stages on a P2P pair vs a non-pair (the search
  refuses or prices the non-pair, never assumes P2P).
- 5b-5e: batch admission grows a slot only through the claim book; pregrow
  and pipelined groups keep their switches.
- `ctest -R 'qfn|host_loop|host_plan'` green; `check_non_linux` rc 0;
  HIP syntax check on changed files only; CUDA build of touched targets only.

## Card test owed (manager — after 5e only; 5a-5d owe none)

- **G1**/**G3** on 2x T4 (one pair) and 4x T4 (pairs 0-1, 2-3): greedy-identical
  and decode within band for **one chat, then two chats, then prompt reads**
  (RULES.md's main measure — a split optimal for one chat is not enough).
- Batch beside read: reads beside decode at the decode band; a cancelled
  slot's kept room resumes (Unit 2's keep-read, under batch).
- Park/restore under batch: a parked conversation restores byte-identical
  through the Store while other slots decode.

## Files

Changed: `models/qfn/qfn_engine.cpp`, `app/model_host/host_plan.hpp`,
`runtime/sched/`, `engines/qfn/src/program/generate.cpp` (split/batch seats
only), `models/qfn/tests/qfn_split_test.cpp` (new). Commit per piece, named
paths only.
