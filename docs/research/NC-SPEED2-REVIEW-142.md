# NC-SPEED2-REVIEW-142 — an independent review of saguaro/q1-nc-speed2

**Verdict: fix first.** Both changes' mechanics are sound — the kernel's math checks out by hand, the draft-width gate self-corrects — but the branch
changes default behaviour with no switch (a binding RULES violation) and its own measurement path can silently measure the wrong kernel. Fixes are
small, under each fault. Read-only: no code change, no build, no card run. Base: merge-base `1f23c69b58` of `saguaro/q1-int-141k`; diff
`1f23c69b58..saguaro/q1-nc-speed2` (5 commits). Per the plan the expert split-by-use item (77d97405: `ep_assign_layer` use→number, `heat()`
visibility, the `model_place_fake_test` homes check, the `speed_ab --giveback` harness) is skipped — "already taken for 1.4.1".

## Faults

**F1 — the draft-width rule has no switch and no log line (binding RULES).** `runtime/sched/src/draft_width.cpp:57` +
`runtime/sched/src/host_loop.cpp:1058`. The gate (first two steps of each (rows, depth-bucket) shape, and one step in ~300, run without drafts so
`won` is weighed against a measured bare step) applies to everyone, unturnoffable, unlogged. RULES: "Every change behind its own switch, OFF until
measured, and one log line at load that says it is on." Failure case: a user upgrades; every server silently loses drafts for the first two steps of
every row-count/depth shape and 1 step in 300; if that costs tok/s on some card class there is no switch to A/B against in production and no log line
tying the change to the regression.

**F2 — the residency table silently beats the stage switch; nothing logs which kernel ran.** `models/nemochonk/moe/moe_gpu.cu:1401-1408` vs `:1321`.
With `NEMOCHONK_MMVQ_IL=1` (the rc2 table, off by default — `models/nemochonk/kernels/mm_il_table.hpp:152-160`, "ships the table path off until the card window
measures it"), the T4 / P40 / RX 9070 MXFP4 cells `{2,0,4,0,0}` (`models/nemochonk/kernels/mm_il_table.hpp:59,67,73`; sm_80+ has no table, so there stage 2 still runs) route
the experts' GEMV to `launch_mx_rows` and return before `launch_stage`: `NEMOCHONK_GV_STAGE=2` never runs. Failure case: the card window runs with
both switches on; `speed_ab --stage` (`models/nemochonk/tests/speed_ab_main.cpp:268`) and `moe_read_device_test`
(`models/nemochonk/tests/moe_read_device_test.cpp:153`) do not pin the table off, so both silently measure/validate the rows kernel — the A/B shows
"no gain" and the kernel is rejected on a wrong measurement, or accepted untested. Fix: the bench and test pin `NEMOCHONK_MMVQ_IL=0` (or `il_tune`) or
log the path taken.

**F3 — the block kernel drops the matrix-tail over-read guard (latent OOB).** `moe_gpu.cu:1267-1268` vs the guard at `:1212-1214` ("the matrix's last
bytes: no over-read"). The rows kernel falls back to byte loads on its last row; the block kernel always reads five words (20 B) from `off & ~3`. For
`nb = in/32` with `nb % 4 != 0` (e.g. in=800 → nb=25, last block off=408, f=0) the last block reads 3 bytes past the row; on the last row of the last
expert that is past the weight allocation when it ends exactly at the matrix. NemoChonk's two shapes are safe (in=768: nb=24, in=4096: nb=128 — both
f=3, the read ends exactly at the row end) and the device test exercises only those (`models/nemochonk/tests/moe_read_device_test.cpp:21`: lat=768, ffn=4096), so the
exposure is untested. Failure case: a future MXFP4 geometry with in % 128 != 0 whose weights sit at the end of a tight allocation → illegal address on
the last pick's last row, stage 2 on. Fix: port the `:1212` guard, or decline stage 2 when `nb % 4 != 0` (one line in `launch_stage`).

**F4 — no log line for stage 2; the non-bit-identical output names no check.** `moe_gpu.cu:1686-1692` reads the env silently; the comment at
`:1244-1246` says the row's sum rounds in another order (same integer products, different float accumulation) but names no KL check. The only numeric
guard is the device test's 2% relative-L2 against the CPU reference (`moe_read_device_test.cpp:58-59`). RULES: "one log line at load that says it is
on. Output bit-identical where it can be; else say why and what KL check it needs." Failure case: stage 2 on in production with nothing logged; a
silent numeric drift ships with no switch to trace it to.

**F5 (nit) — the gate path skips the `skipped` bookkeeping.** `draft_width.cpp:57-60` returns false without incrementing `skipped`, which the non-gate
path does at `:73` when it does not ask. Failure case: a resting drafter whose bare cell goes stale — the re-measure step does not advance `skipped`,
so the next ask lands a step late against the `every` schedule. Harmless; the two paths disagree.

## Checked sound (no fault)

- **Kernel math, by hand, all four alignments.** `pick = 0x4321 + 0x1111*f` selects exactly the 16 code bytes (values 0-31) in order for f = off&3 =
  0,1,2,3; the v0..v3 × lo/hi dp4a pairing reproduces the rows kernel's lane pairing (weight value 2j ↔ activation j in the low half, 2j+1 ↔
  activation 16+j — the sub-lane split at `moe_gpu.cu:1204-1205,1222`); the scale byte is `w0 >> 8f`; alignment holds (the launcher checks codes % 16
  at `:1321`; in % 32 == 0 at `:1722`); the integer dot is exact (32 products of ≤ 127×12 → ≤ 48,768, no int32 overflow); early returns are warp-
  uniform, so the full-mask `__shfl_xor_sync` is safe.
- **Portability as written.** `__byte_perm`/`__dp4a`/`__shfl_xor_sync`/`__ldg` all have HIP shims
  (`include/saguaro/hip_compat/intrinsics.hpp:130,307`; `nc_dp4a`'s sm≥610/byte path, `moe_gpu.cu:789-799`) — gfx1201 and sm_61 need no kernel change;
  the compile is for the manager (this plan: no build). Metal does not compile this .cu — unaffected.
- **Switch off changes nothing.** Default stage 1 → the same rows path; the env read only moved into the accessor, same lazy semantics
  (`moe_gpu.cu:1318,1686-1692`). Stage 2 is decode-step only (the direct path, `:1695-1704`, T*k ≤ 192); the prefill work-list path is untouched. No
  new buffers: the kernel reads the per-thread grow-only codes scratch within the step's stream — nothing freed or lent while a recorded step uses it
  (the give-way lending lives in the skipped ep item).
- **The gate self-corrects; no livelock.** Every gated step runs bare and `observe_undrafted` advances the cell (`host_loop.cpp:1269`), so `b.n`
  reaches 2 and drafting resumes; the stale re-measure keeps `won` priced against a measured bare. R ≤ max_rows_ always (`rows_.resize(cfg_.rows)`,
  `host_loop.cpp:72`), so the clamped `bare_` index at `draft_width.cpp:56` is always a cell `observe_undrafted` can learn. Beside a read: timed=false
  → the old behaviour and no observation (`host_loop.cpp:1267`). `fixed_draft` bypasses propose entirely. Nit (perf only): up's nb=24 < 32 leaves 8
  lanes idle a warp (`moe_gpu.cu:1260`), inherent to a block a lane.

## Glimmer (the rule applies to it too — judged)

Sound. The rule is shape-keyed and lives in the shared HostLoop (`host_loop.cpp:1058`), so Glimmer gets it automatically; the recorded Glimmer 30B
texts (`draft_width_test.cpp:31-65`) replay with the gate active (propose at `:104` defaults timed=true; `observe_undrafted` at `:126` keeps the cells
advancing) on the T4/Mac/dear-draft machines within the author's 7% bound (claimed; not run here). Cost to Glimmer is bounded: 2 bare steps per (rows,
depth) shape + 1/300. The gate fixes a real Glimmer risk: `won` was priced against a guessed bare (`shape()`, `draft_width.cpp:36`) before any
undrafted step; on tool-call text (drafts never hold) a stale guess can keep hopeless drafts running — the re-measure bounds that. Vision reads run
beside steps (timed=false) → unchanged. No Glimmer-specific fault.

## Would each test fail without the change

- `draft_width_test.cpp`: yes — the 4-arg `propose` / 5-arg `replay` do not compile on base; `first == 2` and `last >= 60` (`:274-296`) assert the
  gate and the stale re-measure. The NemoChonk rate bounds (`:258-273`) are new behaviour, unverifiable without running.
- `moe_read_device_test.cpp`: yes — `moe_gpu_gv_stage()` does not exist on base. But with `MMVQ_IL=1` it passes without exercising the block kernel
  (F2).
- `model_place_fake_test.cpp`: the homes check belongs to the skipped ep item.

## What is missing before each can be on by default

- **Kernel (GV_STAGE=2):** the tail guard or shape decline (F3); the table precedence handled — bench/test pin it off or log the path (F2); the load
  log line (F4); an end-to-end logit/KL check of stage 2 vs 1 over the 1.4.0 soak corpus (the reordering is ~1e-6 relative, but the rule wants a named
  check); the card runs below.
- **Draft-width rule:** a switch + log line, or a manager ruling that a policy refinement is exempt (F1); a real-server measurement that one-chat
  decode holds ≥ today's 43-46 tok/s (STEP-BUDGET) with the gate on.

## What a card run must show (for the manager; none run here)

1. 4×T4 and 2×T4, `NEMOCHONK_MMVQ_IL` unset (else the table takes the experts and stage 2 never runs): `speed_ab --stage` eager steps, widths 1 and
  3 — expect the busiest card's expert 2.95 → ~2.4 ms at 1 row, 7.7 → ~6.3 at 3 rows (EXPERT-KERNEL.md), 2-4% of a one-chat step; no loss on four
  chats or prompt reads.
2. P40 (sm_61) and RX 9070 XT (HIP, gfx1201): the same single-card A/B; HIP syntax check of `moe_gpu.cu` (gfx1201) and an sm_61 compile — not done
  here (no build; the prescribed toolchains lie outside this worktree).
3. `moe_read_device_test` green on all three classes with the table pinned off (stage 2 and 1, MXFP4/MXFP4, within 2% L2); `draft_width_test` (CPU)
  green, NemoChonk bounds included — not run here.
4. 1.4.0 soak with GV_STAGE=2: logits/KL vs stage 1 within tolerance; one-chat decode ≥ 43-46 tok/s; the Glimmer machines unchanged.
