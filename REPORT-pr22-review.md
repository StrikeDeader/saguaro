# REPORT-pr22-review.md - review + port of GitHub PR #22 onto v1.3.10-rc5

PR #22 (StrikeDeader, LLM-written; `ref/pr-22.md`, `ref/pr-22.diff`): "The side branches of
SAGUARO_SIDE_MIXER in a batch window of one conversation", head commit `9807126d83` (on
`29b4387f77`, just after 1.3.9). The plan's base branch `saguaro/q1-pr22-base` is that head;
this branch (`saguaro/q1-pr22-review`) starts at the same commit. `ref/pr-22.diff` was checked
against the head commit's own diff: content-identical (only git's hunk-header context lines
differ).

Verdict up front: the merge onto rc5 is clean, the code review found the ordering claims hold,
and all six named CPU checks pass. One correction to the plan's premise (step 2 below): the GDN
gates go to the side in EVERY batch window, multi-slot ones included - the PR says so itself;
only the QSA part is restricted to one-conversation windows. No GPU was run; the card checks are
listed for the manager (step 7).

## Step 1 - merge v1.3.10-rc5: clean, nothing resolved

`git merge v1.3.10-rc5` merged with NO conflicts - nothing had to be resolved by hand. Commit
`7a6cf080c5` ("Merge tag 'v1.3.10-rc5' into saguaro/q1-pr22-review"); merge base
`29b4387f77`.

rc5 touched 6 of the PR's 7 files, in hunks that do not overlap the PR's:

| file | rc5 changed | PR's change survived at |
|---|---|---|
| `docs/SETTINGS.md` | +54/- lines (MMQ_KTAIL, MMQ_DP4A rewrite, SM75_EXPERT_MMA, ...) | the `SAGUARO_QSA_BESIDE` row after `SAGUARO_SELECT_SM75`, `docs/SETTINGS.md:2501` |
| `engines/qfn/include/strata/kernels/native_mmvq.hpp` | 17 lines (grid_pad etc.) | `native_q8_sm60_beside` declaration, `native_mmvq.hpp:42-44` |
| `engines/qfn/src/core/verify.cpp` | 15 lines (route_window include + the dec_batch router branch, ~2426) | GDN hunk 1828-1829, QSA hunk 2012-2022/2143-2165 - far from rc5's router hunk |
| `engines/qfn/src/kernels/cuda/native_mmvq.cu` | 370 lines (grid_pad early-exits, SAGUARO_RDNA_MALL nt_w loads) | `native_q8_sm60_beside` definition, `native_mmvq.cu:2399-2405` |
| `engines/qfn/src/kernels/cuda/q8_sm60.cuh` | untouched by rc5 | `beside_bps()` / `blocks_per_sm()`, `q8_sm60.cuh:86-100` |
| `serve/env_switches.py` | +17 lines (new switches) | `"SAGUARO_QSA_BESIDE"`, `serve/env_switches.py:1675` |
| `tools/test_repeatable_switches.py` | 13 lines (NEUTRAL/REVIEW edits) | the NEUTRAL entry, `tools/test_repeatable_switches.py:564` |

Proof the merge kept exactly rc5 + the PR: `git diff v1.3.10-rc5 HEAD` is the PR's diff and
nothing else (7 files, 42 insertions, 6 deletions). The PR text's warned conflict ("one conflict
in the generated `serve/env_switches.py`" with #19) did not occur against rc5;
`gen_env_switch_table.py --check` passes (step 6), so the merged generated file is exactly what
the scan of `src/` + `engines/` gives.

## Step 2 - multi-slot windows: the plan's premise is half wrong

The plan asks to prove windows with rows of SEVERAL slots (`rowwise`, `engines/qfn/src/core/verify.cpp:1475`)
run exactly as before and that only one-conversation batch windows change. Finding:

- QSA section: TRUE. The PR's new `sidem`/`side_proj` are gated `(!batch_rec_ || !rowwise)`
  (`verify.cpp:2014-2015`), so for rowwise windows both are false and every inline call keeps
  its pre-PR position and stream: `quant_attn()` first on cs (`verify.cpp:2022`, the pre-PR
  `verify.cpp` old-2010 line), `idx_key(cs)` (`2166`), `idx_snap(cs)` (`2185`),
  `idx_append(cs)` (`2233`), `q_chain(cs)` + `idx_query(cs)` (`2238-2239`), `idx_select(cs)`
  (`2321`). No branch is taken; with `SAGUARO_SIDE_MIXER=0` nothing anywhere changes (the branch
  streams/events are not even created, `verify.cpp:1281-1290`).
- GDN section: FALSE as stated. The PR drops the batch exclusion from the gates:
  `gdn_sidem = side_mixer && !has_gdn_l` and `gdn_side_proj = side_mixer_mode >= 2 && !has_gdn_l`
  (`verify.cpp:1828-1829`; pre-PR these were `sidem && ...` / `side_proj && ...` with the outer
  `sidem`/`side_proj` excluding batch windows, `verify.cpp:1426,1433`). So with the switch on,
  the GDN gates and the gate projection branch out in rowwise windows too - the PR description
  says exactly this ("The GDN gates go to the side in every batch window"). The result is still
  bitwise the same (step 3), but the SCHEDULING of multi-slot windows changes, so "runs exactly
  as before" does not hold for them; only the QSA indexer/query branches are one-conversation-only.

Which windows are which: `lone = batch_rec_ && lone_rows(brow_, T)` (`verify.cpp:1474`,
`lone_rows` at `302-306`: every row one slot - one conversation's MTP draft rows; a 1-row batch
window is lone too, since `SAGUARO_BATCH_SELF_COMMIT` is opt-in, `verify.cpp:285`). Behavior
matrix with the merge:

| window | SIDE_MIXER=0 | =1 | =2 |
|---|---|---|---|
| solo (non-batch) | inline (untouched) | gates + indexer on `side_` (as 1.3.9) | + query chain and gate projection on `side2_` (as 1.3.9) |
| batch, one conversation (`lone`) | inline (untouched) | gates + indexer on `side_` (NEW), `quant_attn` deferred (`2151`), query chain inline | + query chain on `side2_` (NEW) with `SAGUARO_QSA_BESIDE`, gate projection on `side2_` (NEW) |
| batch, several slots (`rowwise`) | inline (untouched) | gates on `side_` (NEW); QSA inline | gates + gate projection on `side2_` (NEW); QSA inline |

Cards affected by default (`SAGUARO_SIDE_MIXER=2` unset-default): sm_86 table
(`engines/qfn/src/core/nv_defaults.cpp:29`), sm_75/T4 (`nv_defaults.cpp:46`), sm_60/P100
(`nv_defaults.cpp:62`), RTX 50/sm_120 (`g_side_mixer`, `verify.cpp:234-251` +
`sm120_series.hpp:41`). sm_61/P40 is NOT in any table (off by default, as the PR says); the
tables only apply to CUDA (`generate.cpp:3908-3924`), and the HIP arch tables
(`engines/qfn/src/core/arch_defaults.cpp`) never set it. The plan's "sm_75 (T4), sm_86 and RTX 50
tables set it to 2" is confirmed (sm_60 too).

## Step 3 - ordering proof for the new side branches (one-conversation batch windows)

Fork/join machinery (pre-existing, `verify.cpp:1427-1431`): `branch(e, cs, side)` records `e` on
cs and makes the side stream wait - the side branch sees everything captured on cs before it;
`cudaStreamWaitEvent(cs, join)` makes cs wait for the side stream's work. Events are reused per
layer/window; each capture bakes its own edges (the solo-window side path has run this since
34a35db/b063c13).

Indexer branch (`verify.cpp:2143-2152`, on `side_`), in capture order: fork `2144` ->
`idx_key` `2145` -> `idx_snap` `2146` -> `idx_append` `2147` -> `idx_query` `2148` ->
`idx_select` `2149` -> record `mjoin_` `2150` -> `quant_attn()` on cs `2151`.

- Reads: `mixed_` (written on cs by the GR read, `verify.cpp:1708`, BEFORE the fork); `step_`
  (copied on cs `1490`) and `pos_i` (copied `1496`), both before every fork; the weights; the
  slot's indexer state `idx_tail` (read by `idx_snap`, `2057-2065`) and `idx_pooled`/`idx_dead`
  (read by `idx_select`, `2096`) - the latter two written by `idx_append` EARLIER ON THE SAME
  STREAM (`2066-2082`), and `idx_tail` by the previous window: its write is an ancestor of that
  window's graph exit (the `mjoin_` wait, `2322`, gates it; for a rowwise previous window the
  append ran on cs, `2233`), and windows are launched in order on the verifier's stream - the
  same hand-off the solo side path and the rowwise batch path already rely on.
- Writes: `idx_raw`, `tail_snap_b_`, `qidx_`, `scores_`/`sel_` (window scratch) and the slot's
  indexer state - all on `side_`. No read-before-write: cs writes nothing between the fork and
  the join (`2322`) that `side_` reads - between `2144` and `2322` cs writes `xq_`/`xil_`
  (`2151-2156`, the indexer branch never reads those), `kcur_`/`vcur_` (`2168-2169`), the K/V
  pools (`2188-2211`) - none of them touched by the indexer lambdas. The slot idx-state writes
  on `side_` are consumed by cs only after `2322` (and by the next window after the join chain).
  `tail_snap_b_` is read by the host after the graph completes; the graph's end depends on the
  `mjoin_` join, as it did for the solo path.
- The deferred `quant_attn()` (`2151`, after the fork): the whole point is that the indexer's
  small kernels are enqueued before the dense quantize (`2016-2017` comment). Safe because the
  indexer branch reads no buffer `quant_attn` writes (`xq_`/`xil_`), and `quant_attn` reads only
  `mixed_`, which the branch never writes.

Query-projection branch (`verify.cpp:2153-2165`, on `side2_`): interleave on cs `2154-2156`
(reads `xq_` written on cs, same stream) -> fork `pfork_` `2158` (so `side2_` sees `xq_`/`xil_`
from `quant_attn` `2151` and the interleave) -> `q_chain(side2_)` `2161` (reads `xq_`/`xil_`,
`mixed_` via `xf_` for native_type 30, weights, `pos_`; writes `qfull_`/`qcur_`) -> reset
`beside` `2162` -> record `pjoin_` `2164`. cs reads `qcur_`/`qfull_` only after the `pjoin_`
wait (`2326`): attention `2338-2343`, gate apply `2347`. cs's later rewrite of `xq_`
(`quant_in(attn32_...)`, `2358`) is after the `pjoin_` wait, so `side2_`'s reads are done. The
two branches touch disjoint buffers (`side_`: idx state/`idx_raw`/`qidx_`/`scores_`/`sel_`;
`side2_`: `qfull_`/`qcur_`), so they cannot race each other. `qbr` (SAGUARO_DF_BRANCH) can never
overlap: `br` requires `!side_mixer` (`verify.cpp:1459`).

GDN gates (`verify.cpp:1831-1837`, on `side_`): fork `1832` -> `gdn_ab(xm, wa, wb, wdt, wsa,
gate + tb*HV, beta + tb*HV, N, HV, n, side_)` `1833-1835` -> record `mjoin_` `1836`.
**Confirmed: the gates read only the window's rows - no slot state.** `gdn_ab` (lambda
`1786-1813`) reads `xm = mixed_ + tb*N` (the window's rows, written on cs by the GR read
`1708`, before the fork) and the four weight tensors; it writes `gate`/`beta` (the window's
scratch, `1822-1823`). The slot's GDN/conv state is touched only by the conv (`1872-1892`) and
the recurrence (`1928-1955`), both still on cs, and the recurrence reads `gate`/`beta` only
after the `mjoin_` wait (`1918`). The gate projection (`1840-1855`, on `side2_`) likewise reads
only `xq_`/`xil_` (quantized on cs at `1838`/interleave `1845-1848`, before its fork `1849`) and
writes `z_` (window scratch), read by the recurrence after the `pjoin_` wait (`1914`). `mm(wqkv)`
stays on cs (`1850`, recorded before the branch's launches per the `1841-1843` comment). The
inline gate call is skipped when the branch ran (`1906`), `mm(wg)` when the projection ran
(`1911`), and `fuse_ab` is off whenever `gdn_sidem` (`1867`).

FP32 sum order - answers do not change:

- Same lambdas, same kernels, same arguments as the solo-window side path (the code above IS the
  solo path's code; for solo windows `!batch_rec_` makes `2014-2015` evaluate as before), and
  every kernel's arithmetic is per row and stream-independent: `idx_key`/`idx_query` take the
  same `qb` split as solo (`2011`, `2052-2056`, `2083-2094`); `idx_append` takes the batched
  steps kernel exactly as a solo window does (`2067`, `!rowwise` for lone); `idx_select` and
  `q_chain` are argument-identical. Pre-PR, the lone batch window ran these same lambdas inline
  on cs (old `2166`/`2185`/`2233`/`2238-2239`/`2321`); same kernel + same arguments => bitwise
  the same sums on any stream.
- The fused-conv replacement is bitwise: with `gdn_sidem` now true, `fuse_ab` (`1867`) turns
  off for lone batch windows, so the conv runs as `gdn_conv_l2_multi` + branched `gdn_ab`
  instead of `gdn_conv_ab_multi` - and that fused kernel calls the very same bodies:
  `gdn_conv_l2_body` (`engines/qfn/src/kernels/cuda/verify_kernels.cu:222` vs `:73`) and
  `gdn_ab_body` (`verify_kernels.cu:224` vs `:150`). (On CUDA `fuse_convab_on()` is always
  false anyway, `verify.cpp:428-435`; the fusion is HIP opt-in.)
- The `SAGUARO_QSA_BESIDE` grid limit does not reorder any sum: `q8sm60::kernel`'s row loop is
  grid-stride (`q8_sm60.cuh:54`) and each row's dot/shuffle reduction depends only on the row
  and lane, not `gridDim.x` - "The same rows either way" (`q8_sm60.cuh:86-87`).
- Caveat (off by default): with `SAGUARO_GDNAB_SPLITK=1` a lone batch window's gates now go
  through the `gdn_ab` lambda's split-K path (`verify.cpp:1792-1802`) where pre-PR the fused
  kernel (no split) ran; split-K's own "combine reorders the sum, a near-tie can move" caveat
  (`1795-1796`, `docs/SETTINGS.md:2447`) then applies. Default off => no effect by default.

## Step 4 - SAGUARO_QSA_BESIDE (default 2)

- What it limits: only the grid of the `SAGUARO_Q8_SM60` kernel (`q8sm60::kernel`) launched by
  the QSA query projection (`q_chain`) when it runs beside the indexer. `verify.cpp:2159-2162`:
  read once from the env (default 2), set via `strata::kernels::native_q8_sm60_beside(beside)`
  before `q_chain`, reset to 0 after - even when `q_chain` fails (`2161-2163`). The setting is a
  thread-local (`q8_sm60.cuh:88`), read at launch-record time by `blocks_per_sm()`
  (`q8_sm60.cuh:92-100`): `grid = min(groups, sm_count * blocks_per_sm)` (`q8_sm60.cuh:113`),
  with `blocks_per_sm` = `beside` when `0 < beside < v`, else `v` (`v` =
  `SAGUARO_Q8_SM60_BPS` or 4). Same rows, bitwise same output (step 3). It does NOT limit the
  GDN gate projection (no call there) or any other launch (reset to 0 after `q_chain`; the
  parity/bench tools see the default 0). The `if (sidem)` guard at `2160` is redundant
  (`side_proj` => `mode >= 2` => `side_mixer` => `sidem`), harmless.
- Only with SAGUARO_Q8_SM60 - CONFIRMED: `beside_bps()` is read only by `q8sm60::blocks_per_sm`,
  used only by `q8sm60::launch_one`, reached only from   `q8_packed_mmvq` under
  `q8_sm60_on()` inside `#if !defined(__HIPCC__)` (`native_mmvq.cu:2143-2160`). `q8_sm60_on()`
  (`native_mmvq.cu:1993-2027`): false on HIP builds; on CUDA, on by default only on Pascal
  (cc 6.x), `=0` off, `=1` forces on any card. So on T4/sm_75, sm_86, sm_120 (where
  SIDE_MIXER=2 is the default) the switch is inert unless `SAGUARO_Q8_SM60=1` is forced; the
  side branches still run there, only the grid limit does nothing.
- `0` keeps today's launch - CONFIRMED: `blocks_per_sm()` returns `v` (the usual 4, or
  `SAGUARO_Q8_SM60_BPS`) when `beside == 0` (`q8_sm60.cuh:98-99`), i.e. the pre-PR grid. Note
  the env's own default is 2, not 0: on a Pascal with SIDE_MIXER on, the query projection's grid
  changes from 4 to 2 blocks/SM by default - that is the PR's intent. Values >= `v` also give
  `v`. Documented at `docs/SETTINGS.md:2501`; in the generated switch set
  (`serve/env_switches.py:1675`) and the NEUTRAL list (`tools/test_repeatable_switches.py:564`).

## Step 5 - HIP

- Compiles: yes. `verify.cpp` is shared by both backends and the PR adds no new CUDA runtime /
  cuBLAS names (only `std::getenv`/`atoi` and the already-mapped `cudaEventRecord` /
  `cudaStreamWaitEvent` / `branch()`); `check_hip_compat` passes (step 6).
  `native_q8_sm60_beside` is a no-op under `__HIPCC__` (`native_mmvq.cu:2399-2405`),
  `q8_sm60.cuh` is not included in HIP builds at all (`native_mmvq.cu:2030-2032`), and
  `q8_sm60_on()` returns false there (`native_mmvq.cu:1995-1997`). The declaration in
  `native_mmvq.hpp:42-44` is unconditional, the definition exists in both variants.
- Runs on RDNA: only if the user sets `SAGUARO_SIDE_MIXER` - the default is 0 on HIP/Metal
  (`g_side_mixer`, `verify.cpp:237-238`) and neither HIP arch table (`arch_defaults.cpp`,
  gfx12/gfx1151) sets it. With the switch off, nothing changes on RDNA.
- With `SAGUARO_SIDE_MIXER=2` on RDNA the same branches run (same `verify.cpp` code) and the
  step-3 ordering proof applies identically: HIP streams/events carry the same fork/join
  semantics, the buffers and their writers are the same, and `SAGUARO_QSA_BESIDE` does nothing
  (no-op setter, no q8sm60 kernel). The branch streams/events are created the same way
  (`verify.cpp:1281-1290`, no backend guard). One HIP-specific note: the shared-expert fork's
  comment (`verify.cpp:308-315`) records that cross-stream event deps cost more than they give
  on some AMD cards - a performance, not correctness, matter, and pre-existing for solo windows.

## Step 6 - CPU tests (all pass; logs under scratch/, gitignored)

Run one at a time with `/opt/llm/saguaro/.venv/bin/python` (3.13.5), no GPU, no engine:

| check | command | result |
|---|---|---|
| test_repeatable_switches | `-m unittest tools.test_repeatable_switches -v` | PASS - Ran 5 tests, OK (`scratch/test_repeatable_switches.log`) |
| test_settings_doc | `tools/test_settings_doc.py` | PASS - Ran 5 tests, OK (`scratch/test_settings_doc.log`) |
| test_engine_env_names | `-m unittest tools.test_engine_env_names -v` | PASS - Ran 8 tests, OK (`scratch/test_engine_env_names.log`) |
| check_hip_compat | `tools/check_hip_compat.py` | PASS - exit 0, every CUDA name the HIP build compiles has a mapping (`scratch/check_hip_compat.log`; the log's SyntaxWarning is the checker's own `_eval_if` (tools/check_hip_compat.py:146-160) evaluating an `__has_include(...)` expression - e.g. src/ik2/ik2_main.cu:62, src/ds4/ds4_main.cpp:65, both from rc5; reproduced in isolation: the unknown macro becomes `0("...")`, Python warns, the checker catches the TypeError and counts the line as compiled; verdict and exit code unaffected) |
| check_pre75 | `tools/check_pre75.py` | PASS - exit 0, 185 Pascal-tier CUDA sources, no unguarded sm_70+ intrinsic, no raw `__dp4a` in the sm_60 pass (`scratch/check_pre75.log`) |
| gen_env_switch_table | `tools/gen_env_switch_table.py --check` | PASS - exit 0, `serve/env_switches.py` is exactly what the scan gives (the PR's `SAGUARO_QSA_BESIDE` entry is what the generator writes) (`scratch/gen_env_switch_table_check.log`) |

These are the plan's named modules and nothing else. No build was run (the plan names none; the
engine build needs the full CUDA toolchain and was left to the manager's card runs).

## Step 7 - card checks for the manager (GPU runs - none performed here)

1. mangonel T4 (sm_75, `SAGUARO_SIDE_MIXER=2` by default via `nv_defaults.cpp:46`), 2-card and
   4-card:
   - one conversation (lone batch window - the PR's new path) and two conversations (rowwise -
     QSA unchanged, GDN gates newly branched);
   - greedy output bitwise vs the PR off: same build with `SAGUARO_SIDE_MIXER=0` (and/or the
     pre-PR v1.3.10-rc5 build) - the tokens must be identical;
   - decode speed at 4K and 60K contexts, switch on vs off (the PR's +1.8% was measured on P40
     only; on T4 `SAGUARO_QSA_BESIDE` is inert - no q8sm60 - so any gain there is the branches
     alone, unmeasured before).
2. Paul's P40 (GPU 1, sm_61 - switch off by default): `SAGUARO_SIDE_MIXER=2` off vs on, greedy
   bitwise + decode 4K/60K. This is the configuration the PR author measured (+1.8%), and the
   one where `SAGUARO_QSA_BESIDE=2` actually bites (q8sm60 on by default on Pascal): the query
   projection's grid goes 4 -> 2 blocks/SM beside the indexer.
3. Also worth a look if the cards exist (the PR changed their batch path by default and the
   author tested none of them): sm_86 (A4000/3060), sm_60 (P100), sm_120 (RTX 50).
4. The PR's own untested list: T4 or any card but the P40, several conversations with this
   change alone, another quant with this change alone, images, AMD builds.

## Rules checked

- No GPU used: no CUDA/HIP test binaries, no engine, no nvidia-smi; only the six CPU checks
  above (source-reading Python). GPU runs are listed for the manager (step 7).
- Stayed inside the worktree: relative paths only (the one allowed absolute path:
  `/opt/llm/saguaro/.venv/bin/python`); temp files and logs under `scratch/` (gitignored).
- Committed after each step that changes the tree: step 1's merge is `7a6cf080c5`; steps 2-5 are
  analysis and 6-7 produce no tree changes (logs in `scratch/`), so this report is the only
  further commit. `git add` named files only; no `git add -A`; no Co-Authored-By /
  Claude-Session / Assisted-by lines in my commits (the PR head commit's own trailers are the
  author's and were not touched).
- No sub-agents; every step done in-session, one request at a time.
- `serve/qfn_engine.py` never edited (no engine-Python change was needed; the extraction tool
  was not run).
- Only the plan's named test modules were run, one at a time.
- No `cd`, no `git stash`, no `pkill -f`/`pgrep -f`.

## Files changed by this review

- `7a6cf080c5` - merge of tag `v1.3.10-rc5` into `saguaro/q1-pr22-review` (clean; brings in all
  of rc5 and keeps the PR's 7-file diff exactly - verified by `git diff v1.3.10-rc5 HEAD`).
- `REPORT-pr22-review.md` - this report (committed with it; note: the file was listed in the
  repo's shared `.git/info/exclude` - outside this worktree, left untouched - so it was
  force-added by name, `git add -f REPORT-pr22-review.md`; no `git add -A`).
- No source file was edited by hand.

## Open questions

1. The plan's premise "only one-conversation batch windows change" is wrong for the GDN gates:
   they branch in every batch window with the switch on (`verify.cpp:1828-1829`), multi-slot
   windows included - bitwise-same results (step 3), different scheduling. The PR description
   states this; the plan and the PR disagree, the PR is right. Worth re-wording the plan's step
   2 for the record.
2. The PR author tested only 2x P40 with `SAGUARO_SIDE_MIXER=2` set by hand. The cards where
   the switch is on BY DEFAULT (T4, A4000/3060, P100, RTX 50) are untested by the author; the
   manager's T4 check covers sm_75, the rest (sm_86/sm_60/sm_120) are not on the plan's list.
3. `SAGUARO_GDNAB_SPLITK=1` (default off) changes which gate kernel a lone batch window uses
   (split-K via the `gdn_ab` lambda instead of the fused conv kernel's unsplit a/b half) - the
   switch's own near-tie caveat applies; no default impact.
4. Performance on the default-on cards (T4 etc.) is unmeasured for the new branches - the +1.8%
   is P40-only, and on T4 the `SAGUARO_QSA_BESIDE` part is inert (step 4). The manager's 4K/60K
   decode A/B (step 7) is the gate.
5. Cosmetic: the redundant `if (sidem)` guard at `verify.cpp:2160` (inside `if (side_proj)`,
   `sidem` is always true) - no action needed.
6. Not verified here (no build): that the merged tree compiles for every backend. The named
   static checks pass (hip_compat, pre75, env table), and the merge touched no PR hunk, but a
   build is owed before the card runs.