# burst-b — wide verify windows (burst-edit step B): the attention read study and the design

Burst editing, step B. Step A (branch `saguaro/q1-burst-a`, merged into this branch's base) put the
*trigger* in: the suffix drafter's forward cursor re-locks onto unchanged text past an edit, and
`DraftPolicy` counts a streak of back-to-back full lookup windows (`burst_active()`,
`engines/qfn/include/saguaro_qfn/spec/draft_policy.hpp:81-91`). Step B is the *width*: let a copy burst verify a window far
wider than today's `kVerifyMaxT = 8` rows — up to 64 — without paying for it on ordinary text.

This document is the investigation the plan asks for plus the design. It is design only: no code is
changed here, and the change list in §6 is what a later step would implement. Everything below was
read off the card, from this tree's source; nothing was run on a GPU.

Sources and their limits:

- The plan's reference, `SURVEY-QFN.md` section 6 item 2, lives outside this worktree
  (`/data/llm/logs/...`) and is **not** in this repository's history either (the burst-a and
  burst-replay reports record the same absence). It could not be copied in or read under the run
  rules; the design is written from the plan's own enumeration of the pieces plus the code. Flagged
  again in the report's open questions.
- Base: `saguaro/dev` with `saguaro/q1-burst-a` merged (this branch).
- Model shape throughout: Qwen4-35B-A3B as shipped — `qwen4_35b_a3b()`
  (`engines/qfn/include/saguaro_qfn/core/geometry.hpp:86-106`) and the kernels' compile-time
  `geo::Shape<true>` (`engines/qfn/include/saguaro_qfn/core/kernel_geo.hpp:14-41`): `n_embd 2048`,
  `n_layers 40`, `qsa_interval 4` → **10 QSA (attention) layers, 30 GDN layers**, `n_head 16`,
  `n_head_kv 2` (G = 8 query heads per KV head, `kernel_geo.hpp:19,28`), `head_dim 256`, indexer
  4 × 128 with `idx_top_k 2048` / `idx_block 4` (the defaults; Qwen4 does not override them),
  `hc 4`, `ssm_v_heads 32`, `ssm_value_dim 4096`, `ssm_conv_channels 8192`, `n_expert 256`,
  `n_expert_used 8`, `n_ff 512`. The struct defaults at `geometry.hpp:25-59` are Flash-Next's
  (2560/48/24/512) — one binary runs both shapes, selected at load (`select_geometry`).

---

## 1. The investigation: does decode attention read K/V once for all rows, or once per row?

**Once per row.** The verify window's attention reads each row's selected cells' K/V independently;
there is no sharing or deduplication across the window's rows.

The window's attention is `qsa_decode_attn_batch` (`engines/qfn/src/kernels/cuda/qsa_decode_attn.cu:1129`),
called from the verify layer for all `n` rows at once
(`engines/qfn/src/core/verify.cpp:2114`, solo path; `:2042` for the `SAGUARO_BATCH_ATTN_ROWS` path;
`:2069`/`:2074` for the per-slot batch path; the MTP drafter uses the same entry at
`engines/qfn/src/core/mtp.cpp:1198`). Its chunk pass launches

```
grid = dim3(n_chunks, n_head_kv, n_q)        // qsa_decode_attn.cu:1034
```

so `blockIdx.z` **is the query row**, and the kernel body offsets every per-row argument by it
(`qsa_decode_attn.cu:163-168`):

```
q    += blockIdx.z * (n_kv_heads * G) * HD;   // this row's query
ids  += blockIdx.z * cap;                     // this row's selection
step += blockIdx.z * kStepCount;              // this row's step record
part_acc/m/l += blockIdx.z * scratch_stride;  // this row's partials
```

Each row's blocks then read the K of their own selected cells for scoring
(`load8`, `qsa_decode_attn.cu:247`/`:265`, body at `:156`) and the V for the value accumulation
(`:299-312`, `:758-767`). The K/V *pool* pointer `p` is shared, but every row reads the cells of its
**own** `ids` list. Two rows that happen to select the same cell still each issue their own read —
there is no cross-`blockIdx.z` reuse. So a `T`-row window issues `T` independent reads of its
selection's K/V.

The rows' selections are genuinely independent, not one shared list: the indexer scores and
top-k's **each row's own query** against the pooled keys and writes a per-row selection
(`idx_select`, `verify.cpp:1882-1886`; `qsa_block_scores`/`qsa_block_topk` take `n` rows and stride
`sel_` by `cap_` per row, `verify.cpp:1039`). Consecutive window positions therefore select largely
*overlapping but not identical* cell sets — which is exactly the redundancy a wide window pays
`T` times today.

Two clarifications so the answer is not over-read:

- The **indexer** (selection) is a different array and a different shape. `qsa_block_scores` is a
  tiled GEMM over (query-row × block) that stages the pooled keys in shared memory and reuses them
  across the queries in a tile (`block_scores_simt_kernel`, `engines/qfn/src/kernels/cuda/qsa_select.cu:734-779`;
  the warp/tensor-core scorers beside it). It reads the *pooled indexer keys*
  (`idx_pooled`, `(max_cells/idx_block + 2, idx_dim)` fp32, `engines/qfn/include/saguaro_qfn/core/layer.hpp:269`), **not** the
  K/V cache, and it already shares those reads across the queries it tiles. The per-row problem is
  specific to the attention kernel's K/V reads.
- The CUDA pre-sm_75 kernel (`attn_chunk_kernel_pre75`), the Turing INT8 `attn_chunk_q8_v3_kernel`
  (`qsa_decode_attn.cu:374`), the gfx906 query-swizzle/reduce12 variants and the HIP paths are all
  rearrangements of the same per-row body — same operands, same order, same **per-row reads**. The
  finding holds across sm_75/sm_61 and HIP.

---

## 2. The measurement: bytes of K/V read per window at 100K context

Read off the code, no card. QSA is **sparse**: a query attends only to its selected cells, and the
selection width saturates.

- Selection width per row: `qsa_selection_width(n_kv, s) = min(n_kv, idx_top_k + idx_block - 1)
  = min(n_kv, 2051)` (`engines/qfn/include/saguaro_qfn/kernels/qsa.hpp:133-136`; Qwen4's `idx_top_k 2048`
  / `idx_block 4` are the `geometry.hpp:46-47` defaults, which `qsa_real_shapes()` at `qsa.hpp:109-117`
  mirrors). At 100K context (`n_kv = 100000 ≥ 2051`) every row selects **2051 cells**. The kernel
  reads `n_ids = step[kStepWidth] = 2051` cells per row (`qsa_decode_attn.cu:172`, `:176`).
- Bytes per selected cell (default **fp16** KV, `KV_MODE 0`): the cell is read by one block per KV
  head (`n_head_kv = 2`), each reading that head's K (`head_dim 256`) for scoring and V (`256`) for
  the value → `2 heads × (256 K + 256 V) × 2 B = 2048 B/cell`. (Shape-independent: `kNKV 2` /
  `kHD 256` are shared by both compiled shapes, `compiled_geo.hpp:36-37`.)
- Per row, per QSA layer: `2051 × 2048 = 4,200,448 B ≈ 4.006 MiB`.
- Reads are **per row** (§1), so a `T`-row window reads `T` times that, per QSA layer; the model has
  **10** QSA layers (40 layers, interval 4).

| T (rows) | per row | per QSA layer (T rows) | whole window (×10 layers) |
| ---: | ---: | ---: | ---: |
| 8  | 4.006 MiB | 32.05 MiB | 320.5 MiB |
| 16 | 4.006 MiB | 64.09 MiB | 640.9 MiB |
| 32 | 4.006 MiB | 128.19 MiB | 1.25 GiB |
| 64 | 4.006 MiB | 256.38 MiB | 2.50 GiB |

(Exact bytes: per row 4,200,448; per layer `T × 4,200,448`; window `10 × T × 4,200,448`. T=64 window
= 2,688,286,720 B.)

Reading the table:

- **The reads scale linearly with T, not with context.** Because QSA is sparse, going from 8K to
  100K context does not change these numbers once context ≥ 2051 — the selection is already at its
  2051 ceiling. What changes the bytes is **T**: widening the window 8× (8→64) multiplies the K/V
  read 8×. That is the whole cost of a wide window on the attention side, and it is why §3.7 matters.
- These are the bytes the kernel *issues*. Overlapping selections across consecutive rows mean the
  second reader of a cell often hits L2, so DRAM traffic is lower — but the reads are still issued
  per row, and L2 does not remove the work or the latency chain. A multi-query kernel (§3.7) removes
  the issued reads, down to the **union** of the window's selections.
- Quantized KV shrinks the bytes per cell roughly proportionally (the kernel reads the same cells):
  int8 K+V ≈ 1088 B/cell (≈0.53×), q4_0 ≈ 576 B/cell (≈0.28×), the documented `k8v4` hybrid
  816 B/cell (≈0.40×, `generate.cpp:1062`). fp16 is the baseline above; the linear-in-T shape is
  unchanged for every format.
- For contrast, **dense** attention over the full 100K would read `100000 × 2048 ≈ 195 MiB` per row
  per layer — ~48× the sparse figure. QSA's sparsity is what makes a wide window affordable at all;
  the per-row read is the remaining inefficiency.

The indexer's pooled-key reads are a separate, partly-shared cost (§1) and are not in the table; they
scale with context (25,002 pooled keys at 100K) and with the queries a tile covers, not one-per-row.

---

## 3. The design: wide windows, T up to 64

The window's rows are already carried as `T = max_t` throughout the verifier
(`verify.cpp:873`, `MT = max_t_` at `:1278`), and the graphs are already captured per window size
(`capture(int T)`, `verify.cpp:2748`). The ceiling is `kVerifyMaxT = 8`
(`engines/qfn/include/saguaro_qfn/kernels/verify_kernels.hpp:21`), enforced at
`verify.cpp:837` and baked into a set of ≤8-row kernels and fixed-size arrays. Widening to 64 means
lifting that ceiling and giving every ≤8-row piece a wide-window form. The pieces, in dependency
order:

### 3.1 MMVQ column groups of 8 (dense projections)

The window's dense projections (GDN qkv/gate/out, attention q/k/v/out, the router, the shared
expert) run as multi-column MMVQ over the window's rows: `native_mmvq(..., ncols = n)` and friends
(`verify.cpp:1589-1606`, the `nm`/`mm` lambdas). MMVQ's multi-column kernels cover **ncols 2..8**
only (`engines/qfn/src/kernels/cuda/native_mmvq.cu:823`; the contract at
`engines/qfn/include/saguaro_qfn/kernels/native_mmvq.hpp:15-19`), and the *exact* multi-column layout is
per-column bitwise equal to a single-column call (`native_mmvq.hpp:29-34`,
`native_mmvq_set_multi_exact`, default on).

For `T > 8` the fix is to run the rows in **column groups of 8**, each group one MMVQ call, keeping
per-column order exact. The activation and output layouts are already column-contiguous
("activation column j is `x + j*n_in`, its Q8_1 blocks at `j*n_in/32`; output column j is
`y + j*n_out`", `native_mmvq.hpp:17-18`), so a group is a pointer offset — `xq_` is already sized
for `T` columns (`native_q8_1_bytes(max_in, T)`, `verify.cpp:1030-1031`). The change is a chunking
loop around each multi-column call:

```
for (c0 = 0; c0 < n; c0 += 8)
    native_mmvq(type, w, xq_ + col_off(c0), out + c0*n_out, n_in, n_out, min(8, n - c0), st);
```

Because each group of ≤8 is the exact layout, the result is bitwise the `n` single-column calls —
the greedy output is unchanged for any T. The same chunking applies to the sibling multi-row forms
the window uses: `bf16_gemv_fp32_mmvf_multi` (`verify.cpp:1591`), `native_mmvq_il`
(`:1602`, itself capped at 2..4 columns, `native_mmvq.hpp:186-190`), `gr_write_multi` /
`fused_gr_read_multi` (`:1485`, `:1547`), the PLE multi projections (`:1447-1468`) and the router's
multi form. The q8_1 image (`xq_`) and its interleaved copy (`xil_`) are already T-column, so only
the call sites chunk.

### 3.2 T-sized GDN / commit storage

The GDN layers' per-window storage is already strided by `MT = max_t_` (`verify.cpp:1278`,
`:1642-1645`): `qkv_L_`, `h_L_` (`nG × T × C`), `gate_L_`, `beta_L_` (`nG × T × HV`), the recurrence
buffers `z_`/`y_` (`T × ZV`), and `commit_` (`2 + T`, `:1025`). Raising `max_t` to 64 sizes these for
64 with no layout change. What is **not** wide-ready are the kernels coded to ≤8 rows:

- The GDN a/b gates are templated `MAX_T = kVerifyMaxT` (`gdn_ab_body`,
  `engines/qfn/src/kernels/cuda/verify_kernels.cu:93-142`, accumulators `float acc[MAX_T]`). A 64-row
  window needs `MAX_T = 64` (or a row-chunked launch); the conv (`gdn_conv_l2_body`, `:38-68`) and
  the commit (`gdn_conv_commit_kernel`, `:76-91`) are per-token over a 3-wide history and do not
  scale with T.
- The recurrence `gdn_step_norm_multi(state, ..., te, ...)` (`verify.cpp:1755`) already walks `te`
  tokens over the shared state; its per-token cost is unchanged, but the launch must accept 64.
- The commit graph (`capture_commit`, `verify.cpp:2887`) advances the sequence state (GDN conv
  history, SSM state, QSA position, indexer tails) by `n_keep` tokens; it is T-shaped already
  (`2 + T`), so it sizes with `max_t`.

The CPU-side row-range kernels are the other ≤8 constraint: the CPU expert applies up to `MAXT = 8`
tokens routed to one expert (`engines/qfn/include/saguaro_qfn/kernels/cpu/expert.hpp:137-160`,
`pool.hpp:62-65`, `:378-379`). A 64-row window routes up to 64 tokens per expert, so the CPU expert
path must chunk into ≤8-row groups (same pattern as §3.1) or raise `MAXT`. The GPU expert kernels
that read `kVerifyMaxT` (`s2_expert_grouped.cu`, `iq_kernels.cu`) need the same review.

### 3.3 split-K slots

The split-K partials buffer is laid out `[split][row][slot]` with **`kPartK = 8` slots**, explicitly
tied to the window cap: "a window holds at most kVerifyMaxT (8) rows"
(`engines/qfn/include/saguaro_qfn/kernels/splitk.hpp:41-43`), scratch sized
`kMaxSplits × rows × kPartK` (`splitk.hpp:166`, carved at `verify.cpp:1046-1049`). The a/b split
kernel carries `T ≤ 8` per-token accumulator chains (`ref_gdn_ab_partial`'s `lane[l][8]`,
`splitk.hpp:123-153`; `splitk.cu` beside it). For T=64 either raise `kPartK` to 64 and the
accumulator arrays, or — simpler, since split-K is opt-in and off by default
(`SAGUARO_ROUTER_SPLITK` / `SAGUARO_GDNAB_SPLITK`, `verify.cpp:182-209`) — keep the ≤8-row split path
and row-chunk wide windows through it. The split's only bit difference is the partials' combine order
(`splitk.hpp:13-22`), already gated behind a card A/B, so chunking does not add a new exactness
concern.

### 3.4 graphs per (T, layout)

Window graphs are captured per (doorbell variant, window size): `cudaGraphExec_t exec_[2][9]` and
`exec_nr_[2][9]` (`engines/qfn/include/saguaro_qfn/core/verify.hpp:678-679`) — the second index is the
window size `0..8` — captured by `capture(int T)` (`verify.cpp:2748`, `record_window` at `:1271`) and
launched at `:3311`/`:3434`. Batch windows key their graphs by full row layout
(`exec_bm_`, `bkey`, `verify.hpp:451-470`) with an LRU (`batch_graph_limit_`, `:454`) and a measured
per-graph VRAM (`batch_graph_bytes()`, `:252-254`).

"Graphs per (T, layout)" is the natural extension: make the window-size index reach 64 (a
`std::map<int, cudaGraphExec_t>` per variant, or `exec_[2][65]`), so each `(T, doorbell variant)` —
and each batch `(row layout, variant)` — has its own graph. The machinery for the VRAM consequence
already exists: `instantiate_evicting` frees the graphs of other window sizes, largest first, when a
new size's graph will not fit (`verify.hpp:518-521`, `verify.cpp` beside it) — added because "a
window size whose graph does not fit used to end the engine". Capturing "every window size" up front
(`verify.hpp:348`) would capture 4 sizes × 2 variants; lazy capture-on-first-use (the current
behaviour, `verify.cpp:3283-3295`) is cheaper and should stay the default.

### 3.5 DraftPolicy to 64

`DraftPolicy::kMaxT = 8` (`engines/qfn/include/saguaro_qfn/spec/draft_policy.hpp:25`) caps the cost tables
(`cost_`, `cost_n_`, `last_`, `mtp_tok_`, `mtp_n_` are `[kMaxT + 1]`, `:100-110`) and the constructor
clamps `max_t_` to it (`draft_policy.cpp:29-30`). The engine caps the window at 8 in three places:
`o.spec = std::min(o.spec + 2, 8)` (`generate.cpp:4021`), the lookup-chain cap
(`generate.cpp:4029`), and the `Verifier::init` check `max_t > kVerifyMaxT` (`verify.cpp:837`). The
policy is constructed with `S = o.spec` (`generate.cpp:14579`).

Raising the cap to 64: `kMaxT = 64` (the tables grow to 65 doubles × 3 context buckets — trivial),
the `kShape[]` prior needs entries past 8 or must scale from measured widths (`draft_policy.cpp:13`,
`:41-53` — `cost_ms` already scales unmeasured sizes from measured ones by `kShape`, so extending
`kShape` or falling back to the scaling is the work), the three engine caps above lift to 64, and
`Verifier::init`'s check follows `kVerifyMaxT`. The suffix drafter already proposes up to
`max_match = 64` (`SuffixDrafter sfx(..., 64, ...)`, `generate.cpp:14578`;
`engines/qfn/include/saguaro_qfn/spec/suffix_drafter.hpp:23`), so the *proposal* side needs no change — only the policy's and
the verifier's acceptance of it. The policy still only chooses which drafts to verify; the output is
unchanged for any window size (`draft_policy.hpp:13-15`).

### 3.6 The AIMD bet

A 64-row window is only worth it when the drafts will hold — a copy burst. On ordinary text a wide
window verifies mostly-rejected rows and loses (the cost shape `kShape`, `draft_policy.cpp:13`, runs
3.6× a one-token round at T=8 and keeps climbing). The bet is an **AIMD** controller over the window
size, gated by burst-a's `burst_active()`:

- **State:** `T_bet` (the current bet width, start 8), a success/failure tally, and a cooldown.
- **Additive increase:** while `burst_active()` and a `T_bet`-row round is profitable — committed
  tokens at or above the round's expectation, and `round_ms ≤ cost_ms(T_bet) × (1 + slack)` — raise
  `T_bet` by a step (e.g. +8) toward the 64 cap. Increases are slow: a hit is cheap relative to the
  burst's payoff, and over-reaching costs a whole wide round.
- **Multiplicative decrease:** when a wide round misses (acceptance below expectation, or the round
  ran over its priced cost), cut `T_bet` multiplicatively (e.g. `T_bet = max(8, T_bet / 2)`) and hold
  off wide windows for a short cooldown. Decreases are fast because a missed wide round is expensive
  (it burns `kShape[T]`× a base round) and must not be repeated.
- **Integration:** the update hangs off the round outcome the engine already reports to the policy —
  `observe(lookup, t, accepted, match, round_ms)` (`draft_policy.cpp:154-176`) / `observe_chain`
  (`:261-281`) — or beside the `policy.choose` call sites (`generate.cpp:25095`, `:25566`). The bet
  sets the cap `DraftPolicy::choose` may pick from for the round (today `max_t_`), so the policy's
  existing expected-tokens-per-ms comparison still makes the final call within the bet's ceiling.
  `burst_active()` (`draft_policy.hpp:91`) is the gate: no burst, no wide bet, ordinary text keeps the
  MTP's small window.
- **Safety:** verification is exact for any T (the greedy tokens are identical on vs off — the same
  argument burst-a rests on, `draft_policy.hpp:84-86`), so the bet changes only speed, never output.
  A wrong bet is recovered by the multiplicative decrease.

This is a new component (a `BurstWindowBet`, or a field set on `DraftPolicy`); it needs its own
switch classified in the repeatable-switch list (`tools/test_repeatable_switches.py`, as burst-a's
`SAGUARO_BURST_EDIT` was) and unit tests for the increase/decrease/cooldown edges.

### 3.7 The multi-query exact attention kernel (the read fix)

Because §1 shows the reads are per row, a wide window's attention is the piece that must change to
make T=64 affordable: at T=64 the window issues 2.5 GiB of K/V reads (§2) where the rows' selections
overlap heavily. The fix is a **multi-query exact attention kernel** that reads each selected cell's
K/V **once** and computes its score and value contribution for **every row that selected it**.

Why it can be *exact* (bitwise the per-row result):

- Each row attends only to its **own** selection; the kernel does not change *which* cells a row
  attends to, only how their K/V bytes are fetched. Every per-(row, cell) score is still the same
  `load8`-dot expression in the same order (`qsa_decode_attn.cu:254-255`), and each row's value fold
  still adds its cells in ascending order (`:295-316`, `:752-768`), so the per-row partials
  (`part_acc/m/l`), the chunk max/exp-sum and the merge (`attn_merge_kernel`/`attn_merge_v2_kernel`,
  `:774-877`) are unchanged. The contract is the same one the existing parity harnesses pin
  (`verify_parity.cpp`, `qsa_merge_daily_parity.cpp`, `spec_verify_parity.cpp`): a new kernel is
  accepted only bitwise against `qsa_decode_attn_batch` on the same inputs.

Shape of it:

1. **Union build (small, before attention).** The T selections are each ascending cell lists
   (`qsa.hpp:269`: "the largest ... cells ... ascending, into `ids`"). Merge the T sorted lists into
   the union of selected cells plus, per union cell, the list (or a `T ≤ 64` bitmask — one `uint64`)
   of the rows that selected it. Cost is O(union), done once per window per QSA layer.
2. **Multi-query chunk kernel.** A block owns a chunk of the **union** and one KV head; it reads each
   union cell's K once (scoring) and V once (value), and for each cell loops the rows in that cell's
   row-list, scoring against that row's query and folding `w[row][cell] × V[cell]` into that row's
   accumulator. The query tile is the constraint: one row's queries for a KV head are `G × HD` floats
   (`sq[G][HD]`, `qsa_decode_attn.cu:169`; G is 8 on Qwen4 — 16 heads / 2 KV heads,
   `kernel_geo.hpp:19,28` — and 12 on Flash-Next, `:29-30`, `:121`), so an 8 KB query tile on Qwen4
   means a block can hold several rows' queries in shared memory (T4/sm_75 is 64 KB/SM) — rows are
   processed in subgroups whose query tiles fit, each subgroup pass reading the union chunk's K/V
   once. K/V global reads drop from `T × 2051` cells to `|union|` cells per (window, KV head); for
   consecutive positions with heavy overlap `|union| ≪ T × 2051`, and the saving grows with T.
3. **Merge unchanged.** The per-row partials feed the existing merge; no change there.

The honest limit: this is a real kernel, not a wrap. It must be written for each KV mode (fp16/int8/
q4_0/k8v4), for the default and the pre-sm_75 body, and integrated into the graph capture (§3.4) and
the verify/MTP call sites. The cheaper intermediate — `SAGUARO_BATCH_ATTN_ROWS`'s one-launch-per-8-rows
path (`verify.cpp:2017-2044`, `qsa_decode_attn_batch_rows`, `qsa_decode_attn.cu:1205`) — removes
*launch* overhead but still reads per row (its rows kernel runs the same per-row body,
`:1234-1240`), so it is not a substitute. A *shared-selection* variant (all rows attend one selection,
K/V read once) would be simpler but changes what rows attend to — **rejected**, the plan asks for
exact.

---

## 4. VRAM per T on a 16 GB card

The window's device arena is carved once at `init` sized by `max_t` (`verify.cpp:1023-1052`), so it
grows linearly with the widest T the verifier is initialised for. The dominant per-token terms
(Qwen4's shape — `n_embd 2048`, 30 GDN layers, `C 8192`, `ZV 4096`, `n_head 16`, K=8 experts used —
fp32 buffers, at 100K context where `max_blocks_ ≈ 25002`, `verify.cpp:870`):

| term (per token) | bytes/token | note |
| --- | ---: | --- |
| `qkv_L_` + `h_L_` (GDN conv in/out) | 1,966,080 | `2 × 30 × 8192 × 4` — the dominant term (1.875 MiB) |
| `attn_scratch_` (chunked-attention partials) | 545,152 | `(33 chunks × 16 heads × 258 + 64) × 4`, `verify.cpp:871` |
| `parts_` + `hit_out_` + `h_ymiss_` (expert combine) | 196,608 | `3 × 8 × 2048 × 4` |
| `qfull_`+`qcur_`+`attn_`+`attn32_` | 81,920 | `(16×512 + 3×16×256) × 4` |
| `scores_` (block scores) | 100,008 | `max_blocks_ × 4`, scales with context |
| `R_` + `xn_` (residual / hyper-connections) | 65,536 | `2 × 4 × 2048 × 4` |
| `z_`+`y_`+`y_dummy_` (GDN recurrence) | 49,152 | `3 × 4096 × 4` |
| PLE/emb/mixed/bo/shared | 40,960 | `5 × 2048 × 4` |
| q8_1 images (`xq_`,`sh_xq_`,`xil_`) | ~18,432 | `max_in 4096`, already T-column |
| `gate_L_`+`beta_L_`, `sel_`, `idx_raw_L_`+`qidx_`, `kcur_`+`vcur_`, `logits_`, misc | ~29,600 | |
| **total** | **≈ 3.09 MB/token ≈ 2.95 MiB/token** | |

| T | window arena (device) |
| ---: | ---: |
| 8  | ≈ 24 MiB |
| 16 | ≈ 47 MiB |
| 32 | ≈ 94 MiB |
| 64 | ≈ 189 MiB |

On top of the arena:

- **Mapped/pinned staging** (`h_ple_`, `h_x_`, `h_ymiss_`, `h_ids_`, `h_w_`, ... `verify.cpp:883-899`)
  is a similar-shaped copy in **host** RAM, not VRAM — free on the 256 GB-RAM machines these cards
  serve.
- **Graphs**: one window graph per captured `(T, variant)` plus the commit graph (§3.4). Per-graph
  VRAM is measured at runtime (`batch_graph_bytes()`, `verify.hpp:252-254`); the OOM path evicts other
  sizes' graphs (`instantiate_evicting`). Capturing 4 sizes × 2 variants is the VRAM risk, not the
  arena.

Context on a 16 GB card (T4 sm_75 / RX 9070 XT gfx12): Qwen4-35B-A3B UD-Q4_K_XL already runs on 1-2×
T4 16 GB with its experts in RAM (`docs/SPEEDS.md`), so the GPU holds the dense weights + active
experts + the KV cache + the window arena. The KV cache at 100K fp16 is ≈ `10 × 100000 × 2048 B
≈ 1.9 GiB` (plus the indexer's pooled keys, fp32, ≈ 122 MiB). Against that, the **incremental** VRAM
of a wide window is the arena delta — ≈ 165 MiB from T=8 to T=64 — plus any extra graphs. That is
affordable on 16 GB *if* the KV/weights budget leaves the headroom; the binding constraints are the
per-graph memory and the capture-time spike, which the existing eviction path is built to absorb. The
arena itself is not the obstacle; §3.7's read cost (and §2's linear-in-T bytes) are the reason a wide
window needs the multi-query kernel before T=64 is *fast*, independent of whether it *fits*.

---

## 5. What stays exact (the invariant across all of it)

Every piece above preserves the greedy output: verification is exact for any window size, the MMVQ
column groups are the exact per-column-bitwise layout, the multi-query kernel is bitwise the per-row
kernel by construction (§3.7), and the AIMD bet only chooses *which* rows are verified. This is the
same contract burst-a rests on (`draft_policy.hpp:84-86`: "verification keeps the greedy output on vs
off either way") and the reason none of this needs a model re-validation — only a bitwise parity
harness per new kernel and the existing greedy-identity A/B on the card.

---

## 6. Change list (file:line) and effort per piece

Effort is rough engineering time for one familiar engineer, S/M/L. The critical path is §3.7.

| # | piece | primary sites | effort |
| --- | --- | --- | --- |
| 1 | Lift the ceiling | `kVerifyMaxT` `verify_kernels.hpp:21`; `verify.cpp:837`; `cpu::MAXT` `expert.hpp:142`; `kAttnRowsMax` `qsa_decode_attn.hpp:36`; fixed `[8]` arrays `verify.hpp:449,456,506` | S (0.5-1 d) |
| 2 | MMVQ column groups of 8 | `verify.cpp:1589-1606` (`nm`/`mm`), `:1447-1468` (PLE), `:1485`/`:1547` (GR), router multi; contract `native_mmvq.hpp:15-34`, `native_mmvq.cu:823` | M (2-3 d) |
| 3 | T-sized GDN/commit + CPU-expert chunking | buffers already T-strided `verify.cpp:873,1278,1642-1645`; `gdn_ab_body` `verify_kernels.cu:93-142`; `gdn_step_norm_multi` `verify.cpp:1755`; commit `:2887`; CPU expert `expert.hpp:137-160`, `pool.hpp:62-65` | M (2-3 d) |
| 4 | split-K slots | `kPartK` `splitk.hpp:41-43`, scratch `:166` + `verify.cpp:1046-1049`; `splitk.cu` accumulators | S-M (1-2 d) |
| 5 | graphs per (T, layout) | `exec_[2][9]`/`exec_nr_[2][9]` `verify.hpp:678-679`; `capture(T)` `verify.cpp:2748`; eviction `verify.hpp:518-521` | S-M (1-2 d) |
| 6 | DraftPolicy to 64 | `kMaxT` `draft_policy.hpp:25`, tables `:100-110`; `kShape` `draft_policy.cpp:13`; engine caps `generate.cpp:4021,4029,14579`; `verify.cpp:837` | S (1 d) + tests |
| 7 | AIMD bet | new component; hook `observe`/`observe_chain` `draft_policy.cpp:154,261` or `generate.cpp:25095,25566`; gate `burst_active()` `draft_policy.hpp:91`; classify in `tools/test_repeatable_switches.py` | M (2-3 d) |
| 8 | **multi-query exact attention kernel** | new kernel beside `qsa_decode_attn.cu` (union build + multi-query chunk + unchanged merge `:774-877`); call sites `verify.cpp:2042,2069,2114`, `mtp.cpp:1198`; parity harnesses `verify_parity.cpp` / `qsa_merge_daily_parity.cpp` | **L (5-8 d)** |

Sequencing: 1 → (2,3,4,5,6 in any order) → 7 → 8. The wide window is *usable* after 1-6 (with the
per-row read cost of §2); it is *fast* at T=64 only after 8. 7 is what keeps ordinary text off the
wide path so the cost is paid only on bursts.

---

## 7. What the manager runs on the card (none of it here)

No GPU was touched for this document. When implemented, the card work is:

- **Bitwise parity** of the multi-query attention kernel against `qsa_decode_attn_batch` on the same
  inputs, all four KV modes, default and pre-sm_75 bodies (the existing parity-harness pattern).
- **Greedy identity** wide-window vs today's 8-row on a fixed prompt set (the output must be
  byte-identical; §5).
- **Speed A/B** of the AIMD bet on vs off over a copy-burst corpus and an ordinary-text corpus
  (the bet changes only speed), and the wide-window K/V-read saving (§2 vs the union) with
  `SAGUARO_SPEC_TRACE`-style timing.
- **VRAM** of the T=64 arena + graphs on a 16 GB card at the production context, against the
  `batch_graph_bytes()` measurement.