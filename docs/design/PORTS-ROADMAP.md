# Ports roadmap - older engines onto the shared model host (`saguaro-model`)

Base: `saguaro/q1-merge-142b` (`d4bdf7d066`). CPU-only survey: no code changed, no card run.
Sources: `models/<family>/`, `src/{core,ds4,mm3,hy4,ik2,ling}/`, `app/model_host/` +
`runtime/{mem,conv,sched,exec,experts}/` at this base, `ref/PLAN-migration.md` P7
(`:328-350`), `ref/RULES.md`, README's "Tested on" table, `docs/MODELS.md`, and the
finished local branches `saguaro/q1-p7-*` read only (their `REPORT-p7-*.md` and
`REVIEW-RESULT.md` at each tip). Qwen (`engines/qfn`, already linked into
`saguaro-model`, `CMakeLists.txt:3728`) has its own plan and is not covered.

## Summary

| Engine | In this tree already | Best `q1-p7-*` branch holds beyond it | Still missing | Host lacks for it | Work left (agent-hours) | Test machines (README "Tested on") | Users affected |
|---|---|---|---|---|---|---|---|
| GLM-5.3-Flash (`src/core`) | `models/glm/` unit-1 family + Ledger boundary (`glm_runtime.cpp`, `glm_spec.hpp`, `register.cpp`), compiled into the legacy `maya` binary only, **not** linked into `saguaro-model` | `p7-glm-port-1`: part 1 - family + route, old path default (MERGE-WITH-NITS). `p7-glm-kernels-merge-1`/`-2`: dead-closure list off `maya_kernels`, registry data for the 2 prompt ops | Part 2: SeqView/KvView + ReadPipeline, planner-sized bind, elastic K/V -> `HostArena`/`DeviceArena`, experts -> `Residency`, save -> `conv::Store`, drafter registration; MU-13 GLM Metal step (`L x2`) | ReadPipeline (absent, `include/saguaro/model/model.hpp:287`); planner-sized bind for any family; family not linked into `saguaro-model` | GLM port `L x2` (16-24) + MU-13 `L x2` (16-24); kernels merge remainder ~0 code, G3 card run owed | 4x T4, RX 9070 XT, Mac M2 Max (no P40 cell) | Flagship: first row in README/MODELS, default packs, Metal users |
| DeepSeek-V4.1-Flash + ERNIE-5.5-Flash (`src/ds4`) | `models/ds4/` unit-1 family + Ledger route, compiled into `maya-ds4` only, not into `saguaro-model`; ERNIE is an arch inside `src/ds4` (no family, no spec) | `p7-ds4-port-1` (unit 1, MERGE-WITH-NITS), `p7-ds4-port-2` (unit 2 **partial**: routing machinery + 12 of ~47 sites; tip still **FIX-FIRST**), `p7-ds4-port-3` (Broker `settle` + DS4 give-way driver, MERGE, OFF by default). Preps: `p7-prep-ds4` (design, units U1-U4 + E1-E2) | ~35 direct alloc sites, VMM shapes -> `mem` backend, planner-sized bind, conv-owned K/V, expert tails -> `Residency` + loans, reader/drafter/store/wire (U3-U4); ERNIE family split E1 + ERNIE_RX helper E2 (or deferred to P9) | As GLM, plus: no ERNIE spec/family; helper-GPU scope still open (port-2 names the ambiguity); `exec::Comm` for peer/TP shapes | Row `L x3` (24-35); prep's own estimate 36.5-47 h; E1+E2 7-11 h | 4x T4, RX 9070 XT (ERNIE: HIP compile checked only, not run; ERNIE_RX measured on RX 6700) | Large-memory users (284-748 B packs); ERNIE users on `saguaro-ds4` |
| MiniMax-M3.1-Flash (`src/mm3`) | Nothing: no `models/mm3/` in this tree | `p7-mm3-port-1` (family + route, MERGE-WITH-NITS), `p7-mm3-port-2` (routing piece landed: all 50 raw sites routed; tip still **FIX-FIRST**). Prep: `p7-prep-mm3-hy4` (MM3 section) | Unit-2 remainder: planner-sized bind, `--parallel` -> scheduler rows + claims, VMM -> `DeviceArena`, layer-split/TP -> `exec::Plan`/`Comm`, MM3-2: saves under TP, state owners | `exec::Comm`/`Plan` read by no engine (P9, G3-gated); scheduler rows not yet used by an engine; allowlist lint scans `engines/` only | Row `L x2` (16-24); unit-2 remainder ~8-12 h + MM3-2 `L` | 4x T4, RX 9070 XT | V100+ / Windows users; slowest on AMD (5.0 tok/s Maya-S) |
| Hy4-Flash (`src/hy4`) | Nothing: no `models/hy4/` in this tree | `p7-hy4-port-1` (family + route, no review file at tip), `p7-hy4-port-2` (Hy4-1 CPU-lane copy merge, A9 2.3, MERGE-WITH-NITS after fix pass) | Hy4-2: AVX1 parity + memory-runtime wiring (elastic K/V, give-way, saves, drafter) | Shared CPU-lane merge is done (Hy4-1) - Ling/IK2 depend on it; remaining gaps are the same host pieces as GLM | Row `L + M` (11-19); Hy4-2 is the `M` half | 4x T4 (its measured layout), RX 9070 XT (not recommended: `HY4_AMD_RECOMMENDED` unflipped) | 4x-equal-16 GB-card users; one conversation at a time |
| Inkling 2 Mini (`src/ik2`) | Nothing: no `models/ik2/` in this tree | `p7-ik2-port-1` (family + route; FIX-FIRST finding fixed in a fix pass, no re-review file at tip) | IK2-1 remainder: factor `ik2_main.cu` (44k lines) into load + step so the family can call it, delete `kParMax`, scheduler rows; IK2-2: expert residency, TP/EP, K/V, saves; MU-14 IK2 Metal step (`L + M`) | As GLM; TP/EP needs `exec::Comm`; Metal step needs `gpu::Metal` (MU-9) | Row `L + M` (11-19) + MU-14 `L + M` (11-19) | 4x T4, RX 9070 XT, Tesla P40, Mac M2 Max (all four) | 1-2 card users, P40 and Mac text-only users |
| Ling-3.2-air (`src/ling`) | Nothing: no `models/ling/` in this tree | `p7-ling-port-1` (family + route, MERGE-WITH-NITS) | Ling-1 remainder (~4-8 h): remaining alloc sites, elastic K/V -> `DeviceArena`/`HostArena`, expert tiers -> `Residency`, `.lingrp` restores -> `conv::Store`, vision/sampler/pack onto owners | Same host pieces as GLM; no TP dependency (single GPU) | Row `L` (8-12) - smallest | 4x T4, RX 9070 XT, Tesla P40 | Smallest user base; single-GPU / P40 users |

## Proposed order (one per release, after Qwen)

1. **1.4.4 - GLM.** Most used, and the template: kernels merge is done, part 1 is in,
   and part 2 forces the shared host pieces (ReadPipeline, planner-sized bind,
   `Residency` wiring) that every later port reuses. Do MU-13 (Metal) with it.
   Risk: largest single release; its G3 card gates are preregistered, so the
   manager's card batch is on the critical path.
2. **1.4.5 - Ling.** Easiest remaining job (one `L` unit, no TP, lane merge
   already landed by Hy4-1). Proves the single-GPU path end to end at the lowest
   cost; catches host gaps cheaply before the TP engines.
3. **1.4.6 - Hy4.** Hy4-1 (the lane merge) is done; only Hy4-2 remains. The
   4x-T4 layout is the flagship measured row, so its G3 gate is meaningful.
4. **1.4.7 - IK2.** All four test machines, but the `ik2_main.cu` refactor is
   the riskiest single move in the set; do it after the host pieces are proven.
5. **1.4.8 - MM3.** TP plan + saves under TP, on top of the `exec::Comm` work
   the earlier ports will have exercised; its port-2 branch needs its FIX-FIRST
   findings closed first.
6. **1.4.9 / 1.4.10 - DS4 + ERNIE.** Largest row, the ERNIE family split and the
   helper GPU, and the only engine whose second unit is still partial at a
   FIX-FIRST tip. Last, as the prep's own dependency order says (U2 needs
   claims/Broker, U4 needs `conv::Store` + wire 3).

This is a reordering of `ref/PLAN-migration.md`'s P7 table order, not a change to
its release labels (P7 = 1.4.4-1.4.10, one engine each).

## Could one of them honestly make 1.4.2?

**None.** 1.4.2 is P5 (wire 3, ranks, closed errors, `ref/PLAN-migration.md:272`).
Every port above is at the declaration stage: a family registered behind a
`models/<family>/` directory, a Ledger route for allocations, the old engine path
still the default, no family linked into `saguaro-model`, and no card gate
(G2/G3/G4/GM/GS, Windows build, allowlist removal) run for any of them. Two
branches are still FIX-FIRST at their tips (`p7-ds4-port-2`, `p7-mm3-port-2`),
two have no review file at their tip (`p7-glm-kernels-merge-2`, `p7-hy4-port-1`),
and one re-review is still owed (`p7-ik2-port-1`). Slotting any of them into
1.4.2 would ship an inert family or hold the release for card gates that have
not run. The closest thing to releasable is the GLM kernels merge (build-side
complete), but it changes no user-visible behaviour and its preregistered G3
card run is still owed - it is a prerequisite for the GLM port, not a 1.4.2
feature.

## What the host lacks (shared, at this base)

- No family for MM3/Hy4/IK2/Ling exists in `models/`; DS4/GLM families exist but
  are compiled only into the legacy engine binaries (`CMakeLists.txt:1521`,
  `:1590`), never into `saguaro-model` (`CMakeLists.txt:3728` links only
  `nemochonk_model glimmer_model qfn_model`).
- `ReadPipeline` does not exist (`include/saguaro/model/model.hpp:287`).
  `prefill_begin/run/finish` around one `Model::prefill` is still a comment.
- No family has a planner-sized bind; every bind loads the engine as it loads
  today.
- `runtime/mem/{device_arena,host_arena,broker,ledger}.hpp`,
  `runtime/conv/{claims,store}.hpp`, `runtime/experts/residency.hpp`,
  `runtime/sched/scheduler.hpp` and `runtime/exec/{plan,comm}.hpp` all exist as
  libraries, but no ported engine reads them yet, and `host_loop.cpp` still
  carries its own scheduling policy (`app/model_host/tests/scheduler_replay_test.cpp`
  compares it against `sched::Scheduler` rather than wiring it).
- `exec::Comm` (NCCL/RCCL, peer, host bounce) is header-level; no engine
  consumes `exec::Plan`, and P9's gate is G3 >= today per engine.
- Vision: `host_main.cpp` already serves pictures for families that declare a
  tower, but DS4/GLM specs declare `caps.images` from pack facts only
  (`models/ds4/ds4_spec.hpp:142`, `models/glm/glm_spec.hpp:181`); the mmproj
  reader/tower path for those families is a later unit.
- Serve-side, `serve/legacy_driver.py` (LegacyDriver) exists but is imported by
  neither `serve/server.py` nor `serve/model_host.py`; unported engines still run
  on the line protocol via `StrataEngine`.

## GLM-5.3-Flash

In the tree: `models/glm/` (unit 1, from the 1.4.1 integration) - spec, a Model
over today's `src/core` engine, registration, two CPU tests; the engine itself
(`src/core`, ~39k lines) is the `maya` binary. Beyond it: `p7-glm-port-1`
(part 1, MERGE-WITH-NITS; deletes `SAGUARO_GLM_BESIDE_STREAM` handling and the
8-sequence cap) and the kernels merge (`p7-glm-kernels-merge-1` build-side list
off `maya_kernels`, `-2` registry data for `glm_prompt_attn`/`glm_prompt_experts`;
`-2` has no review file at its tip - re-review before counting it done).
Missing: part 2 (SeqView/KvView, ReadPipeline, planner-sized bind,
`HostArena`/`DeviceArena`, `Residency`, `conv::Store`, drafter registration) and
MU-13, the Metal step (`glm_metal*.cpp`, `L x2`). Size: `L x2` + `L x2`
(32-48 h total). Test machines: 4x T4, RX 9070 XT, Mac M2 Max. Users: the
flagship - default packs, the most README/MODELS rows, Metal users.

## DeepSeek-V4.1-Flash + ERNIE-5.5-Flash

In the tree: `models/ds4/` (unit 1) over `src/ds4` (~62k lines, the `maya-ds4`
binary); ERNIE-5.5 is an arch inside that engine (`src/ds4/ds4_ernie_rx.cu`,
`--ds4-quant ernie-*`), with no family, spec, or P7 row of its own. Beyond it:
`p7-ds4-port-1` (unit 1, MERGE-WITH-NITS), `p7-ds4-port-2` (unit 2 partial:
routing machinery + 12 direct sites, GL1 interface, N1 fix; tip still
FIX-FIRST), `p7-ds4-port-3` (Broker `settle` + give-way driver, MERGE, behind
`SAGUARO_DS4_BROKER`, OFF by default), and `p7-prep-ds4` (design: U1-U4 for DS4,
E1 family split + E2 ERNIE_RX helper for ERNIE; prep's own hour estimate
36.5-47 h, above the P7 row's 24-35). Missing: the remaining ~35 alloc sites,
VMM shapes, planner-sized bind, conv-owned K/V, expert tails, reader/drafter/
store/wire, and E1/E2 (E2 may defer to P9 - open question in the prep). Size:
`L x3` (24-35, realistically 36-47) + E1+E2 (7-11 h). Test machines: 4x T4 and
RX 9070 XT; ERNIE is HIP-compile-checked only, never run on AMD. Users: the
largest packs (284-748 B) on big-memory servers; ERNIE via `saguaro-ds4`.

## MiniMax-M3.1-Flash

In the tree: nothing under `models/`; `src/mm3` (~26k lines) is the
`saguaro-mm3` binary. Beyond it: `p7-mm3-port-1` (family + route,
MERGE-WITH-NITS) and `p7-mm3-port-2` (unit 2 routing piece landed - all 50 raw
sites through the Ledger; tip still FIX-FIRST). Missing: unit-2 remainder
(planner-sized bind, `--parallel` -> scheduler rows + claims, VMM ->
`DeviceArena`, layer-split/TP -> `exec::Plan`/`Comm`) and MM3-2 (saves under
TP, state owners). Size: `L x2` (16-24 h). Test machines: 4x T4, RX 9070 XT.
Users: V100+ and Windows users; the slowest AMD row (5.0 tok/s, Maya-S, 16K
context), so its card gates matter most.

## Hy4-Flash

In the tree: nothing under `models/`; `src/hy4` (~32k lines) is `saguaro-hy4`.
Beyond it: `p7-hy4-port-1` (family + route, no review file at tip) and
`p7-hy4-port-2` (Hy4-1: the CPU-lane copy merge, A9 2.3 - Hy4/IK2/Ling now
share one row set; MERGE-WITH-NITS after a fix pass). Missing: Hy4-2 - AVX1
parity plus memory-runtime wiring (elastic K/V, give-way, saves, drafter).
Size: `L + M` (11-19 h); Hy4-1 is done, so ~half remains. Test machines: 4x T4
(its measured 4-equal-16 GB layout) and RX 9070 XT (builds/runs, not
recommended until `HY4_AMD_RECOMMENDED` flips). Users: 4-card servers, one
conversation at a time; 63.4 GB shared n-gram table beside every pack.

## Inkling 2 Mini

In the tree: nothing under `models/`; `src/ik2` (~44k lines) is `saguaro-ik2`.
Beyond it: `p7-ik2-port-1` (family + route; the review's FIX-FIRST finding was
fixed in a follow-up pass, re-review still owed). Missing: IK2-1 remainder -
factor `ik2_main.cu` into load + step, delete `kParMax` (currently 8), scheduler
rows - and IK2-2 (expert residency, TP/EP, K/V, saves), plus MU-14, the IK2
Metal step (`L + M`). Size: `L + M` (11-19) + MU-14 `L + M` (11-19). Test
machines: all four (4x T4, RX 9070 XT, Tesla P40, Mac M2 Max). Users: 1-2
card users, P40 and Mac (text-only on Metal) users; reads pictures.

## Ling-3.2-air

In the tree: nothing under `models/`; `src/ling` (~18k lines) is `saguaro-ling`.
Beyond it: `p7-ling-port-1` (family + route, MERGE-WITH-NITS). Missing: the
Ling-1 remainder (~4-8 h) - remaining alloc sites, elastic K/V ->
`DeviceArena`/`HostArena`, expert tiers -> `Residency`, `.lingrp` restores ->
`conv::Store`, vision/sampler/pack onto owners. Size: `L` (8-12 h) - the
smallest row, and no TP. Test machines: 4x T4, RX 9070 XT, Tesla P40. Users:
single-GPU and P40 users; reads pictures (0.9 GB mmproj).

## Open questions

1. GLM kernels merge `-2` and Hy4 port-1 have no review file at their tips;
   IK2 port-1's fix pass has no re-review. Are these counted as done, or do
   they need review passes before their ports are scheduled?
2. DS4 port-2's helper-GPU scope (port-2's report names the ambiguity between
   `ds4_model.cu`'s `helper_open` and the ERNIE_RX helper): is it unit 2 or E2?
3. ERNIE E2 (helper GPU onto the plan) deferred to P9, as the prep's open
   question 2 allows, or done inside the DS4 row?
4. MM3 port-2 is FIX-FIRST at its tip; does its fix pass unblock the MM3-2
   (saves under TP) job, or is MM3-2 gated on the `exec::Comm` card gates?
5. The raw-alloc lint scans `engines/` only; when does it extend to `src/`,
   and which engine's allowlist entry leaves first?
