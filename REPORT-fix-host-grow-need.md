# REPORT-fix-host-grow-need - a slot short of host RAM waits, never ends the engine

Base: `saguaro/q1-rc2` (d22bbcbc89). Branch: `saguaro/q1-fix-host-grow-need`. Plan: `PLAN-fix-host-grow-need.md`.
Log that drove it: `ref/paul-0421.log` (Paul's 31 GB P40 host, 1.4.0-rc2): a running answer reached cell ~131066, the
host K/V copy backs 131072 (a page edge), the grow to the next step was refused under the 4 GiB host reserve, and
`Verifier::host_grow_rows` asked 131073 > 131072 -> "host copy is not backed" -> ERR -> the whole engine ended.

Cause (the plan's step 1, mapped first): the pump's need before a window - `sl.p + window_plan::cells_ahead(...)` for
batched slots, `sl.p + 2 + kVerifyMaxT` for a lane slot - is smaller than what the launch then asks the host copy for
(`pos[t] + max_t_ + 1` per row, the verifier's look-ahead past the window's last row). At a page edge the need fit
under the backed page while the ask ran past it: `slot_fit` saw "backed", never reclaimed, never waited, and the
launch died inside the refused grow.

## What changed (one commit per plan step)

**Step 2 - `905043b03d`: one function gives the end cell a launch may ask for; both sides use it.**
- `engines/qfn/include/saguaro_qfn/program/window_plan.hpp`: new `launch_end_cell(pos, max_t) = pos + max_t + 1`
  (next to `cells_ahead`, with the reasoning).
- `engines/qfn/src/program/generate.cpp` pump (~20038): need =
  `min(launch_end_cell(sl.p + plan_limits.rows - 1, stage_verifier(0).max_t()), o.max_context)` - the group's last
  row plus the verifier's ask, capped at `max_context` as today (`length` stays the only end near the cap). Covers
  the lane slots too (the `2 + kVerifyMaxT` approximation is gone).
- `engines/qfn/src/program/generate.cpp` spec-pipe window-ahead (~19947): need =
  `launch_end_cell(p2 + n - 1, stage_verifier(0).max_t())` (was `p2 + kVerifyMaxT + 4`); the
  `need + 2 < o.max_context` guard and the backed check are unchanged.
- `engines/qfn/src/core/verify.cpp` `host_grow_rows` (~3692): the ask is computed through the same
  `launch_end_cell(pos[t], max_t_)` - same value, one source. The verifier's ask was NOT lowered.

**Step 3 - `6971473ea2`: a refused host grow inside a launch holds the slots instead of ending the engine.**
- `engines/qfn/include/saguaro_qfn/core/host_grow_room.hpp`: `refused_grow(const std::string&)` - the pump's hold
  marker, matching the verifier's two refusal strings ("host copy is not backed ...").
- `engines/qfn/src/program/generate.cpp`: `hold_slots_vram(gi, k, why, host)` names the RAM it waits for; the
  `batch_launch_rows` failure handler (~20122) splits a VRAM short (`vram_short`, ERR as before) from a host
  refusal (`refused_grow`) - the latter defers the commit, holds the group's slots (BWAIT memory, the window
  retries at the hold's pace) and the engine goes on. With the step-2 need in place this is the bound, not the
  path: the launch should not reach the refused grow at all.
- `engines/qfn/src/core/verify.cpp`: comments at both refusal strings tying the marker to `refused_grow`.

The wait path the plan asked to check (read, not changed - it now receives the right need): `slot_grow_or_end`
(~20041) -> `slot_fit` returns 1 (`h.fits = fit(target) || fit(need)`, `target = slot_grow_target(...)`) -> else
`ram_reclaim` (~24628: parks idle conversations, evicts the oldest cache entry; 0 gave / 1 exhausted / 2 busy) ->
gave-but-still-short or busy -> BWAIT (`kRetryMs` pace), return 2, the window retries. An idle conversation in the
other slot does give its RAM (reclaim parks it).

**Corrected (q1-host-grow-fix2):** this report first said a lone slot nothing can help ends driver-side
(`ROOM_IDLE_REFUSALS_MAX`) and that `decide()` ruled the engine's side. Neither was so: `decide()` was never called, the
driver's bound covers admissions only, and the wait did not beat, so the 60 s watchdog ended the engine under it. Now a
hold beats at its retry pace, and `grow_wait::StuckClock` ends one answer (`memory`, text and conversation kept) after
120 s in which nothing could give, no other answer ran and the free RAM did not rise.

**Step 4 - `10e2509ddd`: the refusal pair's pace.**
- `host_grow_room.hpp`: `kRefusalPairMs = 10000` and `RefusalPair` (`due`/`say`/`reset`).
- `engines/qfn/src/core/layer.cpp` `host_make_room` (~1322): the "the host copy grows by ..." / "the host copy may
  not grow ..." pair (printed ~900 times in a second on Paul's gate) is said once when the wait begins (the gate
  starts at 0), then at most every 10 s while the refusals go on; a grow that makes it (`qsa_host_grow_step`'s
  success points, ~1735 and ~1827) resets the gate, so the next wait says its pair at once. The relief still runs
  on every refusal - only the lines are paced.

**Step 5 - `5e33243c58`: CPU tests (red on the base, green after).**
- `engines/qfn/tests/program/window_plan_test.cpp` `launch_end()`: for 196,608 window shapes (rows 2..8 x
  mtp alone 0..7 x mtp shared 0..7 x copy drafts 0..7 x active 1..8 x max_t 2..8) every planned row's ask
  (`launch_end_cell(pos[t], max_t)`) is within the pump's need; plus the Paul page edge pinned: at p=131063 with a
  2-row window the base need (131066) sat under the backed page (131072) while the launch asked 131073 - the fixed
  need (131079) clears it. Red on the base: `launch_end_cell` does not exist there (the test does not compile), and
  the scenario's assertions pin the bug's shape (base need <= backed < ask).
- `engines/qfn/src/core/host_grow_room_test.cpp` block 8: `RefusalPair` pacing (first pair at once, silent inside
  10 s, at most every 10 s, reset by a grow that makes it) and `refused_grow` matching the verifier's two refusal
  strings and nothing else (a VRAM OOM, a context over-run, an empty error).

**CHANGELOG - `2bce094c3a`:** one user-facing bullet (moved into "### Saguaro 1.4.0" by q1-host-grow-fix2).

## Step 1's table: every caller that sizes a need, and what the launch asks

| Caller (site) | Need before | The launch's end cell (host-copy ask) | Gap / what changed |
|---|---|---|---|
| Pipelined pump, batched slots (`generate.cpp` ~20038) | `sl.p + cells_ahead(plan_limits, active_total())` | `pos[t] + max_t_ + 1` per row (`host_grow_rows`, from `stage_batch` ~4978 inside `batch_launch_rows`) | `cells_ahead` counts the window's drafts + the verifier's own rows, not the ask's reach past the last row. Paul: need 131066 <= backed 131072, ask 131073 > 131072. **Fixed:** need = `launch_end_cell(sl.p + rows - 1, stage 0 max_t)`, capped at `max_context` |
| Same pump site, lane slots | `sl.p + 2 + kVerifyMaxT` | same | A hand-rolled approximation of the same ask. **Fixed:** the unified formula covers lanes |
| Spec-pipe window-ahead (`generate.cpp` ~19947) | `p2 + kVerifyMaxT + 4` (`p2 = L.pos[0] + na`) | same | The +4 slack can fall short when the window's last row runs past `p2`. **Fixed:** `launch_end_cell(p2 + n - 1, max_t)`; the `need + 2 < max_context` guard kept |
| Admission's first window (`slot_fit(b, n + 1)` ~18350/~21860/~28058, `slot_admit_fit(b, n)`) | `n + 1` (the prompt) | backs the whole prompt | None: the ask covers the prompt itself; every later window goes through the pump. Unchanged |
| Settle's pre-back for other slots (~18543) | `bs[j].p + 2 + eslot_step` | - | A best-effort pre-back, not a window's need; the pump re-sizes at launch. Unchanged |
| VRAM budget low-water (`slots_low_water` ~17110, `cells_ahead`) | `cells_ahead` | - (VRAM ring, not a host copy) | The plan's guardrail: VRAM-ring needs unchanged. Unchanged |
| Drafter (`mtp.cpp` `stage_round` ~2506, `chain_launch` ~2900) | `p + a + max_t_ + 2` (`host_backed_grow`) | the drafter's own graphs ask the same | **Corrected (q1-host-grow-fix2):** one cell more than the verifier asks from the same row, so at the widest window it ran past the need, and a refusal in `stage_round` ended the engine (only `chain_launch` absorbed it). **Fixed:** `slot_need` covers `drafter_end_cell`, and a refused drafter grow is a round without drafts |
| Verifier batch (`host_grow_rows` ~3692; only call site `stage_batch` ~4978) | - (this IS the ask) | `launch_end_cell(pos[t], max_t_)` - now the same function | Stage 0's `max_t` is the max across stages (`batch_mtp ? kVerifyMaxT : max(o.spec, min(o.batch, kVerifyMaxT))`, ~12044); `kVerifyMaxT = 8`, wide (`kVerifyWideMaxT = 64`) is solo-only |
| Verifier solo (`host_grow_solo` ~3675, ask `pos0 + T + 1`, from `run` ~3723/3792 and `prelaunch` ~3802) | - | same value | The solo CLI path (`ver.run` at ~27095/28892/30875); serve only uses `batch_launch_rows`. A refusal there ends that CLI request - D-053's shape, not the engine. Unchanged |

Host pool context: pages = `ceil(max_cells / page_size)` with `max_cells = o.max_context` (`session_init`);
`kv_host_grow_covers` caps the ask at `max_pages`, matching the pump's cap at `o.max_context`.

## Checks run (all in this worktree, no GPU used)

- **QFN CPU build + ctest:** `cmake -S engines/qfn -B scratch/build-cpu -DCMAKE_BUILD_TYPE=Release
  -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_BUILD_CONVERSATION_TESTS=ON -DSAGUARO_NATIVE_EXPERTS=ON
  -DSAGUARO_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257`; full build clean; `CUDA_VISIBLE_DEVICES="" ctest
  -j 16`: **192/192 passed** (4 skipped: `expert_multi_test`, `native_hadamard_test`, `tq_cpu_parity`,
  `tq_cpu_parity_avx2` - they need model/GPU fixtures). `window_plan_test`, `host_grow_room_test`, `grow_wait_test`
  run green individually as well.
- **HIP syntax check:** `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16 --build-dir scratch/hip-syntax`: **clean** -
  engines/qfn 264/264, src/ 192/192, tests/ 75/75, app/models/runtime/ggml/tools all pass.
- **CUDA build of saguaro-qfn:** `CUDA_VISIBLE_DEVICES="" python3 tools/build.py scratch/build-cuda --backend cuda
  --nvcc /usr/local/cuda-13.1/bin/nvcc --llama-dir /data/llm/toolchains/llama.cpp-3cf03257 --arch 75`: **252 files
  compiled, engine produced** (`scratch/build-cuda/qfn/saguaro-qfn`). This is what compiles the touched
  `generate.cpp` / `verify.cpp` / `layer.cpp` in the CUDA configuration (the CPU build's `strata` target is
  GPU-gated).
- **Serve suite for the touched modules** (the engine-side behaviour this fix rides on - room wait, refusals, KV
  give-way, Paul's scenarios - all CPU-only against fake engines): `serve.test_room_wait_bound`,
  `serve.test_vram_refusal`, `serve.test_batch_admit_fallback` (25 tests) and `serve.test_paul_kv_giveway`,
  `serve.test_paul_kv_180k`, `serve.test_paul_kv_180k_2`, `serve.test_paul_kv_rc3` (59 tests): **84/84 OK**.
- `serve/qfn_engine.py` not touched (per the job's constraint); no push.

## GPU tests left to the manager

1. **Paul's repro:** the 31 GB P40 host config from `ref/paul-0421.log`; a long decode that crosses the host-copy
   page edge (131072 cells) under the 4 GiB reserve. Expect: the grow runs, idle conversations give RAM, or the
   slot holds (BWAIT) and the answer goes on when room returns - no "host copy is not backed", no engine end; the
   refusal pair at most once per 10 s while a wait goes on.
2. **The give-way's live paths:** a slot that waits mid-answer and gets its RAM back when another conversation
   ends (reclaim's "gave" branch), and the engine's 120 s bound for a lone slot. Both are parts of
   `tools/card_tests/host_grow_edge.py`.
3. **The release gates** (docs/TESTING.md): 4x T4 / RX 9070 XT / P40 rounds; the engine parity tests on Tesla
   V100s before a merge (CONTRIBUTING.md:58-61); the HIP ctest run on an AMD card (`tools/qfn/build_hip.sh`);
   `tools/ci/check.sh` + `tools/ci/t1.py` on a GPU box; `tools/card_tests/`.

## Open questions

- The `RefusalPair` gate is **global** (one per process), not per slot: with several slots held at once the pair is
  said at most every 10 s in total. Deliberate - the spam was the problem - but say so if per-slot pacing is wanted.
- The spec-pipe's `need + 2 < o.max_context` guard was kept as-is; with the exact ask the +2 is redundant but
  harmless. Near `max_context` the need caps there and `length` remains the only end (the plan's guardrail).
- `host_grow_solo`'s refusal still ends that CLI (solo) request - serve never goes through `run()`; D-053-consistent.
- Observation, no change: a standalone `engines/qfn` configure with `-DSAGUARO_NATIVE_EXPERTS=OFF` fails to link 8
  test targets (`expert_layout.cpp` is unconditional but the avx1 kernel TUs are gated by the flag). Pre-existing,
  unrelated to this fix; the CPU build above uses the default ON with a local ggml checkout.