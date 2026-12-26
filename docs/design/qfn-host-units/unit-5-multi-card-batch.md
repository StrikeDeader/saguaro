# Unit 5 — Several cards: layer split and batch

Parent: `docs/design/QFN-ON-HOST.md` §3 Unit 5, §2 (two stages of cards,
batch beside read). Depends on Units 1 and 2. CPU only in this unit's hands;
card gates are the manager's. Not parallel-safe with Units 6-8 (touches the
host plan and the scheduler).

## Goal

The layer split across cards and batch slots beside read, as host steps:
placement priced by the already-extracted `exec/split_search.hpp`, stages as
host steps, slots as `runtime/sched` steps. `serve/qfn_engine.py` stays the
default.

## What moves / changes

- Placement: the split search (`generate.cpp:4951-5179`) is called from the
  host plan at bind (`app/model_host/host_plan.hpp`), not from `main()`'s
  seat. Two stages first (primary + one later stage, stage sessions :5179),
  then N stages. P2P only inside 0-1 and 2-3 on the 4x T4 target (RULES.md);
  the search must price the pairs, not assume all-to-all.
- Batch: `BSlot` tables (`generate.cpp:14929-17091`) become host-loop steps;
  elastic slot growth (:15288, :17091, :17276 pregrow) goes through the
  claim book the host already runs. Pipelined groups (:17967,
  `--batch-groups`) and `SAGUARO_SLOT_ADMIT` (:19802) keep their switches.
- Park / disk saves and shared openings through the Store here (the
  `session_dir` :11389 path becomes `runtime/conv` saves) — Unit 1 proved
  save/restore greedy; this unit proves it under batch.
- Tensor parallel is **not** in this unit (design §2/§3): QFN has no TP.
  If the card test shows layer-split + CPU lane losing to a TP baseline the
  manager supplies, that is a new unit, not a Unit 5 amendment.

## CPU proof

- New CPU tests: placement for two stages on a P2P pair vs a non-pair (the
  search refuses or prices the non-pair, never assumes P2P); batch admission
  grows a slot only through the claim book.
- `ctest -R 'qfn|host_loop|host_plan'` green; `check_non_linux` rc 0;
  HIP syntax check on changed files only; CUDA build of touched targets only.

## Card test owed (manager)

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
