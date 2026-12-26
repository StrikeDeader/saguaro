# Unit 3 — Experts in RAM and on SSD, give-way

Parent: `docs/design/QFN-ON-HOST.md` §3 Unit 3, §2 (RAM/SSD, give-way).
Depends on Unit 1e. CPU only in this unit's hands; card gates are the manager's.
Parallel-safe with Units 2 and 4 (disjoint files/seats).

## Goal

The expert tiers today's engine runs — VRAM cache, resident RAM, mmap/SSD,
adaptive tier — served through `runtime/experts` behind `QfnEngine`, and
`Model::give_way`/`take_back` releasing room when another process takes the
card. Nothing lost or slower on the RULES targets.

## What moves / changes

- RAM resident mode (`generate.cpp:9490-10005`) and the CPU pool (:6478)
  behind `runtime/experts`' RAM tier; the CPU lane stays the host scheduler's
  arbitration (ARCH 2.5), the engine's pool is the lane's worker.
- SSD: mmap (`generate.cpp:933`), `--ssd-expert-cache-mib` /
  `--ssd-expert-cache-headroom-mib` (:936-938), drop-expert-pages (:938-940),
  PLE SSD reads (:610-619). Cache caps and headroom move with the tier; the
  `--ple-io auto` decision stays engine-side until Unit 4.
- Give-way: VRAM elastic (:14780), foreign pressure (:16107,
  `core/vram_giveway.hpp`, `core/ram_giveback_policy.hpp`) → `Model::give_way`
  / `take_back` (`include/saguaro/model/model.hpp:529,560`), wired through
  `app/model_host/host_plan.hpp:434,468`'s existing seat. The engine releases
  expert-cache slots and slot budget; the host calls, the engine never
  self-evicts on foreign pressure.
- The expert cache's hit path is all-or-nothing (`hits_ready()`,
  `generate.cpp:8426`): re-plumbing through `runtime/experts` must preserve
  it. If the hit path cannot be preserved, the unit stops and reports —
  do not ship the miss path.

## CPU proof

- Existing `expert_cache` / `expert_source` tests stay green.
- New CPU tests: RAM-tier resident set is exactly the profile's; SSD cache
  cap evicts in the declared order; `give_way` returns the bytes it released
  and `take_back` re-books them (fake seat).
- `ctest -R 'qfn|expert'` green; `check_non_linux` rc 0; HIP syntax check on
  changed files only; CUDA build of touched targets only.

## Card test owed (manager)

- Resident mode on 1x RX 9070 XT (16 GB, gfx1201/HIP) and 1x P40 (24 GB,
  sm_61): greedy-identical, decode tok/s within today's band, hit rate
  reported alongside tok/s.
- Foreign-pressure give-way: a second process taking VRAM causes the engine
  to release expert-cache room and recover when it frees (the :16107 path).
- SSD: a cold expert is fetched from SSD with no prompt/token stall beyond
  today's `--ple-io` behaviour.

## Files

Changed: `models/qfn/qfn_engine.cpp`, `engines/qfn/src/core/expert_source.cpp`
(wiring only), `runtime/experts/` (tier seats), `app/model_host/host_plan.hpp`
(give-way wiring only), `models/qfn/tests/qfn_experts_test.cpp` (new).
Commit per piece, named paths only.
