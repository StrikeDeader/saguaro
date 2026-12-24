# burst-b2 - the wide window's ceiling to 64, the AIMD bet, and the piece-8 finding

Branch `saguaro/q1-burst-b2`, base `saguaro/dev` merged with `saguaro/q1-burst-b1`
(`7d2ad2651`).  burst-b1 built the T=16 wide verify window behind `SAGUARO_BURST_WIDE` and
designed the rest in `docs/design/burst-b.md` (the burst-b-attn investigation, reviewed
MERGE at `07e121892`).  This run carries the design up: the ceiling to 64 (step 1,
`cfdd9e5a1`), the DraftPolicy's AIMD bet (step 2, `35889996c`), and the answer to piece 8 -
the multi-query exact attention kernel - which is **not implemented, and cannot be made
bitwise exact as §3.7 sketches it** (§4 below).  Same rules as burst-b1: default off is
byte-identical, CUDA sm_75 + sm_61 + HIP compile, no GPU runs (the manager's card scripts
verify on hardware).

## 1. Step 1 - the ceiling to 64 rows (commit cfdd9e5a1)

`SAGUARO_BURST_WIDE=1` raises the verify window from `kVerifyMaxT` (8) to
`kVerifyWideMaxT`, which burst-b2 raises from 16 to 64.  What the raise touched, and why
each piece is safe:

- `verify_kernels.hpp`: `kVerifyWideMaxT` 16 -> 64; `kResidentPlanEntries` 128 -> 512
  (Qwen4's 64 x 8 = 512 fits exactly; a 10-expert geometry's 640 is refused at
  `Verifier::init` as before - the check itself is symbolic).  `kVerifyGraphSlots` follows
  (65: one window-graph slot per width up to the cap).
- `verify_kernels.cu`: `resident_plan_kernel`'s warp scan generalized from the fixed 4 warps
  to `kResidentPlanWarps = kResidentPlanMax / 32` (16 at 512: `s_wsum` sized by it, the two
  prefix loops and the block total walk it).  The kernel's arithmetic is per-entry integer
  and unchanged - only its thread count grows (one block, 512 threads, ~4.6 KB shared).
- `expert_source.cpp` `kMaxWindowEntries` 256 -> 640; `pool.hpp` `kMaxSplitMulti` 128 -> 512;
  the pool's `split_multi_` buffers now grow on demand in `run_split_multi` /
  `run_split_multi_native` up to the cap instead of being resized to it in `prepare()` - a
  run that never goes wide allocates only the experts it routes (the per-entry `SplitBufMulti`
  carries MAXT rows, so the fixed pre-allocation would have been ~360 MB per pool).
- `draft_policy.cpp` `kShape[]` extended 4.0..26.0, continuing the per-token slope to the 64
  cap (a prior only, replaced by each width's first measured round).
- No engine-side chunking changed: b1's caller-side groups of 8 (`mmvq_columns`,
  `fused_gr_read_rows`, the s2/native multi entry points, the GDN row chunks, the CPU
  expert's groups of 8) already walk any n; the split-K paths, `s2_expert_grouped`'s GMAX
  and the batch/pipeline windows stay at their 8-row caps (a wide window is refused on a
  non-native layout, the split paths stay gated to n <= kVerifyMaxT).

## 2. Step 2 - the AIMD bet (commit 35889996c)

`SAGUARO_BURST_BET=1` (default off) arms the bet §3.6 of the design doc describes, with
burst-a's streak as its gate: `generate.cpp` arms it in both solo loops only together with
`SAGUARO_BURST_EDIT` - no streak, no bet.  The bet's width starts at the ordinary cap
(`kVerifyMaxT`); after each round:

- a **full-width lookup round** (t at the bet's width - the streak's "full" is the bet's
  width, so the bet only rises on rounds that fill it) that is **profitable** - the committed
  tokens at or above the round's expectation `1 + q + ... + q^(t-1)` from the match bucket's
  lookup rate, and the round within its priced cost plus 25% (`round_ms <= priced * 1.25`,
  priced captured before the round updates the cost EMA) - adds a step of 8 toward the cap;
- a **miss** halves the width (floor `kVerifyMaxT`) and holds it for 4 rounds (no increase
  while the hold runs);
- an **ended streak** (an MTP or chained round, or the switch off) resets the width to the
  floor.

`choose()` and `chain()` work within the bet's ceiling; the MTP window is its own (the engine
keeps it at or below the bet's floor).  `test_repeatable_switches` classifies the switch
NEUTRAL.

**Exactness.**  Verification is exact for any window width - the bet only chooses *which*
window is verified - so the greedy tokens are identical on vs off.  The copy-corpus
simulation in `draft_policy_test` pins it: the bet-armed arm commits the same stream as the
reference arm, and the bet carries the window to 48 rows (> the floor 8), so the identity
test is not vacuous.  The bet block's unit checks (floor, climb to the cap, halve + hold,
reset on streak end, chained-window reset, chain ceiling, identity) pass standalone.

## 3. What burst-b2 does NOT deliver: the wide window's attention cost

The design doc §1-2 measured it: Qwen4's decode attention reads K/V once **per row**
(`qsa_decode_attn_batch`'s grid `(n_chunks, n_head_kv, n_q)` with `blockIdx.z` the query row,
`qsa_decode_attn.cu:1034`, per-row offsets `:163-168`, own-cell K via `load8` `:247` and V
`:291-317`), so a T-row window reads T x 4.006 MiB per QSA layer - 2.5 GiB at T=64 over the
10 QSA layers, linear in T and flat in context.  burst-b2 makes T=32/64 windows *legal and
rare* (the bet keeps them to profitable bursts); it does not make them *cheap*.  §4 explains
why the piece-8 kernel that would fix the reads is not written here.

## 4. Piece 8 - the multi-query exact attention kernel: the finding

The plan's condition: "the multi-query exact attention kernel **if** burst-b-attn found
decode attention reads K/V per row."  It did (REPORT-burst-b-attn, `6f5f37497`).  The design
doc §3.7 sketches the kernel and argues it is bitwise the per-row result:

> Each row attends only to its own selection; the kernel does not change which cells a row
> attends to, only how their K/V bytes are fetched.  Every per-(row, cell) score is still
> the same `load8`-dot expression in the same order, and each row's value fold still adds
> its cells in ascending order, so the per-row partials (`part_acc/m/l`), the chunk max/exp-sum
> and the merge ... are unchanged.

**The argument conflates ascending order with grouping, and the parity contract is bitwise
against the current `qsa_decode_attn_batch`.**  The per-row partials are per (row, the row's
own 64-cell chunk), and each is a reduction over *that chunk's cell set*:

- `part_m` / `part_l`: a `warp_max` / `warp_sum` tree over the chunk's 64 cells
  (`qsa_decode_attn.cu:279-290`; the pre-75 body at `:712-723`);
- `part_acc`: a sequential ascending `fmaf` chain over the chunk's cells (`:291-317`, the
  4-cell-unrolled variant `:731-770` - batched loads, same ascending order);
- the merge (`attn_merge_kernel` / `attn_merge_v2_kernel`, `:774-877`): a grouping-dependent
  `fmaf` chain over the chunks in order - `fmaf` is not associative, so regrouping the cells
  changes the bits.

§3.7's kernel has a block own a chunk of the **union** of the rows' selections and fold each
row's cells into that row's accumulators.  A row's chunk `c` cells generally straddle several
union chunks, so the (row, c) partial would be split across blocks; recombining two partial
partials is exactly the merge operation applied an extra time - a different `fmaf` chain than
the single merge, hence different bits - and doing it with atomics is nondeterministic.  The
only cell sets where union-chunking equals per-row chunking are rows selecting identical,
64-aligned cell sets; the rows' selections are independent per-row indexer top-k's
(`verify.cpp:2171-2196`, the per-row select-and-attend branch; selection width 2051,
`qsa.hpp:127-136`) - arbitrary overlapping subsets, never aligned by construction.  The doc's
own shared-selection variant (all rows attend one selection, K/V read once) changes *what rows
attend to* and is rejected by the plan's exactness requirement.

Conversely, a kernel that preserves the per-row chunk groupings - block = (row's chunk, KV
head), as today - reads each row's own cells: no cross-row K/V sharing (overlapping cells
across rows are read by independent blocks; L2 does not remove the work or the latency chain,
the doc's own §1).  **So no shared-read multi-query kernel exists for arbitrary selections
without changing the partials' grouping, and §3.7 as sketched cannot meet the bitwise parity
contract the existing harnesses pin (`verify_parity.cpp`, `qsa_merge_daily_parity.cpp`,
`spec_verify_parity.cpp`).**

It was not written blind anyway: the run rules allow no GPU verification, and the kernel is an
L-sized matrix (4 KV modes x the default and pre-sm_75 bodies x the lane-cell / gfx906
swizzle / reduce12 / q8_v3 variants, `:1043-1110`) whose acceptance criterion is bitwise
parity on hardware.  Shipping it unverified against a parity contract it provably cannot meet
would be a contract violation by construction.

**Correction for the record:** `docs/design/burst-b.md` §3.7's exactness argument is unsound
as written (ascending order within a union chunk does not preserve the per-row 64-cell chunk
reductions).  The doc is burst-b-attn's reviewed artifact and is not edited here; anyone
attempting piece 8 should first answer the grouping question above, and any candidate kernel
must be pinned bitwise against `qsa_decode_attn_batch` on the existing harnesses before it is
accepted.  The `SAGUARO_BATCH_ATTN_ROWS` one-launch path (`qsa_decode_attn_batch_rows`,
`qsa_decode_attn.cu:1205`, grid still `(n_chunks, n_head_kv, n_q)` at `:1222` - the same
per-row body) remains the cheapest exact option: it removes launch overhead, not reads.

## 5. Tests

Run off-card (CPU only, no GPU):

- `draft_policy_test` (standalone g++ build): PASS - all blocks, including the bet block and
  the copy-corpus identity with the bet armed (widest window 48 > floor 8).
- `tools.test_repeatable_switches`: 5 tests OK (`SAGUARO_BURST_BET` classified NEUTRAL).

Left to the manager's card scripts (`scratch/burst-b2/run.sh`, see REPORT-burst-b2.md):
`resident_plan_parity` (n = 1..512), `expert_multi_test` (the 9..64 rounds), greedy identity
`SAGUARO_BURST_WIDE`/`SAGUARO_BURST_BET` 0-vs-1, the AIMD speed A/B, and T=64 VRAM against
`batch_graph_bytes`.