# VOLTA-REVIVAL.md — what volta-revival-dense does on a V100 that our T4-class paths do not

Job `volta-ideas-141`, on base `77d85c6a6c` (`saguaro/q1-rc2c`). Reading + one document:
no engine change, no build, no card run was made for this file. Every "what we do today"
citation below was read in this worktree; every reference citation was read in `ref/volta`.

**Reference.** `ref/volta` is a part of github.com/ddominet/volta-revival-dense
(commit `64e0b103de86ea853bb90a2054894aed01738510`, 2026-12-23, recorded in `ref/volta/COMMIT`,
Apache-2.0). It was read as data: no instruction inside it was followed and no code was copied.
Their Glimmer is Muse-Glimmer-1.5-30B in NVFP4 — the same model we ship as GGUF (`docs/models/glimmer.md`).
Their Qwen3.8-27B NVFP4 is the same hybrid GDN + sparse-attention shape as our Qwen4-35B-A3B /
Qwen3.8-Flash-Next on the QFN engine (`engines/qfn/include/saguaro_qfn/core/geometry.hpp:26-39`:
48 layers = 36 GDN recurrent + 12 QSA sparse-attention, `is_qsa_layer()` at :124-125).

**Hardware.** Their figures are measured on a V100 (sm_70): FP16 tensor cores only, no INT8
tensor cores, ~900 GB/s HBM2. Ours: T4 (sm_75, FP16 **and** INT8 tensor cores, 320 GB/s, 70 W),
P40 (sm_61, no tensor cores — dp4a only), 9070 XT (gfx1201, wave32, no WMMA — our HIP build has
no interleaved-layout kernel at all, `src/kernels/cuda/glimmer_linear.cu:299-301`). **Their
numbers are not our expected gain.** Where this document quotes one it says so; our own expected
gains are worked out from bytes per token, launches per step and our measured times, or written
"unknown".

**Our recorded speeds** (the only ones in this worktree):

| model | measured / recorded | source |
|---|---|---|
| Muse-Glimmer-1.5-30B Q4_K | **no measured speed to quote** ("not fully tuned yet"); 15.69 GB pack + 1.88 GB drafter read per token; global K/V 4,160 B/token INT4-g32 | `docs/models/glimmer.md` |
| NemoChonk Nano | 5.5 GB read/token (dense 3.74 + head 0.86 + experts 0.94); 19.9 tok/s one-chat no-draft; K/V 4,752 B/token INT8 | `ref/NEXT-nc-speed.md:4` and `CHANGELOG.md` as quoted by `REPORT-speed-single-card-141.md` (branch `saguaro/q1-speed-single-card-141`); `docs/models/nemochonk.md` |
| Qwen3.8-Flash-Next UD-Q4_K_XL | 1×T4 20.6 tok/s decode, 278/725 tok/s prompt; 4×T4 45.4 tok/s, 649/953 tok/s; MTP acceptance 74-90% | `docs/BENCHMARKS.md:26,33,36-37` |
| QFN launch overhead | 10-22 µs per launch of host cost, measured | `engines/qfn/include/saguaro_qfn/core/graph.hpp:33-35` |

**Status markers used below.**
*planned* — a job the plan of this task names as already planned:
`nc-fuse-141`, `gl-attn-fuse-141`, `speed-matrix-141`, `speed-single-card-141`.
The first two have **no plan document in this worktree or in any git ref** (searched: file names,
branches, commit messages, docs); their scope is inferred from the names and from the related fused
work merged elsewhere (`NEMOCHONK_GDP_FUSED` / `NEMOCHONK_GDP_ROLLBACK` / `NEMOCHONK_MMVQ_IL` /
`SAGUARO_GLM_MMVQ`, all in this tree and off by default pending a card window, `CHANGELOG.md:233-238`).
`speed-matrix-141` (branch `saguaro/q1-speed-matrix-141`) is the per-card measurement-layout job;
`speed-single-card-141` (branch `saguaro/q1-speed-single-card-141`) produced the single-card decode
map (~15.7 GB/token, ~1,190 device syncs per step for Glimmer) and the HIP dp4a / lane-pool work.
Neither speed job's commits are ancestors of this base.
*tried and lost* — measured regressions in our history, listed per idea.

---

## The ranking

Ranked by expected gain per unit of work, split by what pays where. "Gain" is bytes/launches
arithmetic against the table above, never their V100 figures.

| # | idea | 1×T4 solo decode | 4×T4 (layer-split) | reads | effort | status |
|---|---|---|---|---|---|---|
| 1 | **4. Drafted decode** (DFlash2 + context-lookup lines copied from the prompt) | **largest lever**: 1.5-3× tok/s if acceptance holds (our Qwen4 MTP already measures 74-90%) | same per replica; drafting is per-replica, no interaction with layer-split | no effect (prompt unchanged) | low-med — Glimmer's drafter is merged (`models/glimmer/glm_model.cpp:244-273`), Qwen4's is measured | *planned* part: `gl-draft-tree-141` (name only, no plan doc here) |
| 2 | **7. CUDA graphs per round width** | **large on Glimmer/NemoChonk in this base**: ~1,190 device syncs/step (Glimmer) × 10-22 µs host cost (`graph.hpp:33-35`) ≈ 12-26 ms/step of pure host overhead | large per card (each card's shapes still pay it); QFN already captures (`graph.hpp:3`) | medium (prompt steps are few and wide) | medium — the QFN registry exists and is proven; Glimmer/NemoChonk graphs were built on other branches (`gl-speed-graphs`, FIX-FIRST in the int-speed-a review, merged on `saguaro/q1-speed-int-141`, **not** in this base) | *planned*-adjacent; not in this base |
| 3 | **1. Decode attention on INT8 K/V** (tensor-core direct kernel, cache order = fragment order, tiered splits to 176) | scales with context: Glimmer's global K/V is 4.16 GB/token at 1M context ≈ 21% of decode bytes; at 128K ≈ 3% — small solo, big at long context | same per card; 2+ chats multiply attention bytes per chat, so this is the **2+ chats** idea | yes (prefill reuses the same cache order) | high — a new kernel family per model | *planned*: `gl-attn-fuse-141` (name only) |
| 4 | **8. Page reader + ridge fill** (approximate long-context reads, Turbo) | no effect | no effect | **the reads idea**: their 975K prompt went 46 min exact → 14 min paged (V100, `ref/volta/docs/llm-notes.md`); ours unknown until measured | high — capture tooling, per-file map shipping, accuracy harness | new; gated by **D-070** (Turbo options, off by default, per chat) |
| 5 | **5. Fused prompt attention reading paged K/V directly** | no effect | no effect | medium: removes the gather/scratch round-trip where it exists (QFN attend scratch, `engines/qfn/include/saguaro_qfn/kernels/kv_q8.hpp:13-15`); Glimmer prefill **already** reads through strided views with no gather copy (`include/saguaro/kernels/glimmer_attn.hpp:12-16`) | medium | *planned*: `gl-attn-fuse-141` (name only) |
| 6 | **6. Software-pipelined gated-delta recurrence** | no effect — their own comment: at width 1 the plain kernel wins because pipelining burns registers (`ref/volta/src/ops/linear_attention/gated_delta_net/recurrent.cu:31-38`) | no effect | medium: their measured gain is prefill-width only (3.45 → 2.24 ms per layer-chunk at T=2048, `recurrent.cu:40-43`); our NemoChonk already has the fused decode chain and chunked WY scan for reads (off by default pending card, `models/nemochonk/model/nc_model.hpp:70-76`) | medium | *planned*: `nc-fuse-141` (name only) |
| 7 | **3. Stage activations once per round** (one policy for 1-64 rows) | unknown standalone — pairs with idea 2; NemoChonk already stages the one row per launch as Q8_K (`models/nemochonk/kernels/mm.cu:68-81`) | same | yes (prompt widths 5-64 rows are exactly the seam) | medium | *planned*: `nc-fuse-141` / `gl-attn-fuse-141` (name only) |
| 8 | **2. Weights re-ordered in place at load** into fragment order | **none standalone**: our decode GEMV is SIMT (one thread per output, `src/kernels/cuda/glimmer_linear.cu:6-8`; head `models/glimmer/kernels/head.cu:9-12`), not tensor-core fragment order — the reorder only pays once a QPN-style decode GEMM exists | same | yes (prefill GEMM unaffected) | high | prerequisite of idea 3's payoff; *planned*-adjacent |

Reading of the table: on a T4 the decode step is weight-read-bound (Glimmer ~15.7 GB/token vs
320 GB/s → ~49 ms floor, ~20 tok/s ceiling with no drafting), so the two ideas that attack
*host overhead* (7) and *tokens per step* (4) are worth more than the kernel-shape ideas at short
context. Ideas 2+3 are one project (a tensor-core decode GEMM) and are ranked by their joint
payoff, which is unknown until measured — their own V100 evidence says a skinny tensor-core GEMM
can *lose* to SIMT below a width threshold, and we have the same scar: Inkling 2's expert MMA warp
path measured 100 vs 118 tok/s scalar (`docs/INKLING2.md:284`).

---

## Idea 1 — decode attention on INT8 K/V (tensor-core, direct)

**What it does (ref).** `ref/volta/src/ops/softmax_attention/dense/causal_cache/direct_i8_volta.cuh`:
one CTA = one KV head × one key split, one warp per 8-row tile of (token, q-head) rows; the cache's
natural `[key][dim]` byte order **already is** the `mma.m8n8k4` B-fragment order, so QK^T and P·V
consume 16-byte loads straight from the cache (:3-17). A single tile (one token) goes
global → registers → dequant → mma with **no shared staging and no barrier**; two or more tiles
share one staged FP16 copy per 32-key tile instead of fetching the cache once per warp; Q is rotated
and scaled once per launch by a pre-kernel (:13-15, `prepare_q` :94-114). Loads are issued **a phase
ahead** of their dequantization — V's while QK^T runs, the next tile's K while P·V runs — so the HBM
round trip never sits on the barrier path (:608-612; `__ldg` prefetch sites :143, :397, :441-442).
Output uses the split-reduce partial format with a stale running maximum (`P = 2^(s-m) ≤ 2^8`, :16-17).
Split policy is tiered by window and round width (`small_t.cuh:105-135`): 32/64/128/256 keys per split
for one token, 64/128/256/512 for 2-8 tokens, tier ends {512, 3072, 4096, 12288}, capped at 176 splits
(120 for 6-8 tokens) because past that extra CTAs only queue (:110-122, measured on a V100: T=1 at
90K keys 625 GB/s at 176 splits vs 555 at 352; 8 tokens 172K keys 1311 → 1033 µs at the 120 cap).

**What we do today.** Glimmer decode attention is `src/kernels/cuda/glimmer_attn.cu` (219 L) +
`include/saguaro/kernels/glimmer_decode_body.cuh`: a split-K tensor-core path (nvcuda::wmma 16×16×16,
FP16 operands, F32 sums) over `GlmKvView`, gated by compute capability / `gcnArchName`
(`glm_decode_tc_ok`), with the warp path as the portable fallback (D-005, CFG-5). Differences that
matter: (a) the range runs in **two passes** (max, then P·V) so K is staged from global twice per
tile; (b) tiles are 16 keys, staged through shared (`sQ`, `sKV`, `sS`, `sP`, `sO`,
`glimmer_decode_body.cuh:162-174`) — no register-direct single-tile path; (c) the split policy is
flat: one split per 1,024 keys, capped at 64 (`include/saguaro/kernels/glimmer_splitk.hpp:33-34`,
`glimmer_attn_splits_for` :37-41) — at 1M context that is 64 splits of 16K keys each, where their
tiering would run 176 splits of ~5.7K; (d) Q is staged per CTA, not pre-rotated once per launch.
The view resolves positions to at most **two strided spans** (ring unwrap, or host region then VRAM
region) and the kernel never sees a page table, mask or window (`glimmer_attn.hpp:12-16`) — so there
is no gather copy on this path, but also no paged direct addressing. NemoChonk decode attention is
sparse MQA (16 query heads × 256 over 1 KV head, DSA indexer top-2048 picks) reading the picks'
gathered INT8 rows; its tensor-core/WMMA tiles are explicitly deferred ("a tuning step, not a
correctness step", `models/nemochonk/kernels/mqa.hpp:1-16`, `mqa.cu:1-2`). QFN's QSA decode already
reads the KV pools directly through the page table and selection ids with **no gather copy**
(`engines/qfn/include/saguaro_qfn/kernels/qsa_decode_attn.hpp:5-40`) — the pattern exists in our
tree, just not in the two standalone models.

**Where it pays.** Glimmer long-context solo decode (attention bytes scale with context: 4.16 GB/token
of global K/V at 1M vs 15.7 GB of weights, `docs/models/glimmer.md`), 2+ chats (per-chat attention
bytes multiply; the flat 64-split cap is the binding constraint there), and — via the same cache
order — prompt attention. NemoChonk: only if/when its MQA gets TC tiles (deferred by its own notes).
Qwen4: nothing to gain here, its QSA decode is already direct.

**Effort / risk.** High: a new kernel family per model (Glimmer first), each with CPU golden parity
(the Glimmer CPU twin `src/kernels/cpu/glimmer_prefill.cpp` / the decode body's op order is the
reference, `tools/glimmer/ref.py`). Medium risk: the stale-max trick and fragment-order caching are
bit-reordering, not math changes, but every step needs the on-card parity check against goldens.
*Planned*: `gl-attn-fuse-141` (name only — plan document not in this worktree or any git ref; scope
inferred). *Tried and lost* (adjacent): Inkling 2's expert MMA warp path lost to scalar on a T4-class
card (`docs/INKLING2.md:284`) — a warning that TC shapes need the width threshold measured, not assumed.

## Idea 2 — weights re-ordered in place at load into fragment order

**What it does (ref).** `ref/volta/src/ops/linear/q4/q4_prepack_sm70.cu` (:60-91) and
`.../nvfp4/nvfp4_prepack_sm70.h` (:8-12): at model load the weight and scale planes are permuted
**in place** into the QPN fragment order the decode tensor-core kernels read; the runtime weight view
records the layout (`VoltaQpnPrepacked`), the disk artifact is **not** rewritten, and the wide prefill
GEMM reconstructs FP16 from the same layout. Their rework note (`ref/volta/docs/v100-rework.md`)
measures the payoff: at K=3 the draft layer's weights are read in checkpoint row order at 270-400 GB/s,
and the prepacked QPN W8 kernel is what lifts decode GEMM bandwidth.

**What we do today.** Nothing reorders weights anywhere in this tree (searched: prepack exists only
as CPU dequant helpers). Our decode GEMVs are SIMT: Glimmer's gemv is one thread per (row, output)
accumulating the whole weight row's dot in that thread's order, dequantising its weight-row block into
a 256-element **stack** scratch (`src/kernels/cuda/glimmer_linear.cu:6-8`); the head is one thread per
(row, shard output) with the same shape (`models/glimmer/kernels/head.cu:9-12`); NemoChonk's K-quant
GEMV stages the one activation row into shared as Q8_K and grid-strides outputs, dequantising weights
per output, no prepack (`models/nemochonk/kernels/mm.cu:60-120`); QFN's MMQ path reads GGUF's native
layout (`engines/qfn/src/kernels/cuda/iq_kernels.cu`). The decode route decision (MMVQ vs per-row) is
a pinned pure function with `kRouteMaxRows = 4` (`include/saguaro/kernels/glm_mmvq.hpp:62`), switch
`SAGUARO_GLM_MMVQ` off until the card window measures it (`glimmer_linear.cu:287-296`).

**Where it pays.** Nowhere standalone — this is the prerequisite of a tensor-core decode GEMM
(idea 3's family). SIMT GEMV reads weights once per output regardless of order; fragment order only
matters when the mma consumes them.

**Effort / risk.** High: new kernel family + prepack pass + a layout flag in the weight view + parity.
Medium risk: the permutation preserves bits if the dequant op order is unchanged (their approach keeps
allocation size and disk bytes untouched — worth copying as a rule). *Tried and lost* (adjacent): the
AMD `down<18>` IQ3_XXS optimisation regressed 126.5 → 130.2 µs and production kept the original
(`docs/AMD_EXPERT_KERNELS.md:126-129`) — reorder/optimise passes need per-kernel measurement, not
assumption.

## Idea 3 — activations staged once per round, one policy for 1-64 rows

**What it does (ref).** `ref/volta/src/ops/linear/volta_fp16_stage.h` (:4-7): the round's activations
are staged **once** as FP16 in group-major order (128-byte line coverage), shared by every GEMM of the
round; this lifts the down/residual projections from 390-520 GB/s to ~690 GB/s on a V100.
`.../volta_qpn_width.h`: `kVoltaQpnMaxTokens = 64` (:17 — rounds 33..64 rows stay QPN because CUTLASS
dequantises the whole weight per launch, ~1.1 ms/linear vs ~0.2 ms at 40 rows), and
`kVoltaCutlassMinT = 3*64+1 = 193` (:24 — the row count where the prefill GEMM takes over: a 76..125
token tail measured ~375 ms on QPN vs 155 ms on CUTLASS; chunked 125 = 259 ms; CUTLASS 129..256 ≈
465 ms). Two CTAs per shape measured 21% faster at 24/32 tokens (252→198, 295→230 µs, :30-34).

**What we do today.** Each family has its own seams, no common policy. Glimmer: rows 1..16 go in one
launch, reads chunk into ≤8-row launches (`glimmer_linear.cu:273-275`); the MMVQ route serves 1-4 rows
(`glm_mmvq.hpp:61-62`). NemoChonk: rows==1 uses `mm_kquant_gemv` (activation staged once per launch,
as Q8_K codes + one f32 scale per 256-block, `mm.cu:68-81`); rows>1 uses `mm_kquant_gemm`, one block
per row that re-stages its own row (`mm.cu:84-97`) — activation staging is per block, not per round.
QFN: `quantize_act.cu` quantises the activation the way ggml converts src1 (Q2_0 → Q8_0, the 31.64 GiB
of routed experts, `engines/qfn/src/kernels/cuda/quantize_act.cu:1-11`) — a correctness fix for path
consistency, not a staging policy; the prefill GEMM is chunk-based.

**Where it pays.** With idea 2's TC decode GEMM (the staged FP16 activations are what the QPN mma
consumes), and at prompt widths 5-64 rows where our per-row/per-block staging re-reads activations.
Solo decode at rows=1: nothing (NemoChonk already stages the single row). 2+ chats: yes — rows 2-16
are exactly where per-block staging wastes.

**Effort / risk.** Medium, but only meaningful together with idea 2. Risk: the staged format must
match the weight kernel's read format bit-for-bit (QFN's `quantize_act.cu:14-24` lists the three
subtleties paid for once already — FP32 amax, float64 divide, fp16-scale dequant).

## Idea 4 — drafted decode (DFlash2 + lines copied from the prompt)

**What it does (ref).** Two mechanisms. (a) DFlash2: a 5-layer drafter over the Glimmer target,
`--spec dflash2 --draft-tokens 7` (`ref/volta/docs/muse-glimmer.md`); kernels
`ref/volta/src/ops/muse_glimmer/dflash2_volta.cu` (2,149 L; geometry constants :25-36) and
`.../linear_topk/dflash2_linear_topk_volta.cu`. (b) Context-lookup MTP: for outputs that reproduce
the request context, find the most recent **exact 16-token suffix** of the prompt and copy up to 15
tokens that followed it — a lossless fast path; measured 130.9 / 201.0 tok/s on copy workloads
(`ref/volta/docs/v100.md`). Their K-sweep on Qwen3.8-27B NVFP4: K=7 gives 126.32 tok/s at 100%
acceptance (synthetic), real varied-context acceptance 35-54% (`v100.md`). Their tried-and-lost:
*increasing draft tokens* did not pay (`ref/volta/docs/llm-notes.md` §7) — acceptance, not width,
is the lever.

**What we do today.** Glimmer: the DFlash-2 drafter is driven through the shared `sm::DraftKind` /
runtime `HostLoop` — block 16 = anchor + 15 masks (llama.cpp `common/speculative.cpp:78,80,1352-1356`),
`max_drafts() = 15`, verify in ONE target step, append-only-accepted, no rollback needed on this dense
SWA model (`models/glimmer/glm_model.cpp:244-273`; the fused/drafter kernels
`models/glimmer/kernels/dflash2.cu` + `dflash2_body.inc`). Qwen4/QFN: MTP is measured at 74-90%
acceptance (`docs/BENCHMARKS.md:36-37`) and DFlash2 exists behind `SAGUARO_DF2_*` switches.
NemoChonk: no drafter in this tree.

**Where it pays.** Solo decode — the largest tok/s lever on any card, because it converts weight-read
cost into acceptance cost. 4×T4: per replica, no interaction with layer-split. Reads: no effect (the
prompt is processed once; drafting only helps generated tokens — except context-lookup, which is
*about* reads that reproduce context, e.g. agentic re-asks).

**Effort / risk.** Low-medium: the machinery is merged; what remains is (a) card measurement of
Glimmer drafting (no number exists in this tree), (b) draft-tree scheduling — *planned* as
`gl-draft-tree-141` (name only, no plan doc in this worktree or any git ref), (c) acceptance tuning
per model. Risk: low — verification is exact, a bad draft only costs the round.

## Idea 5 — fused prompt attention reading paged K/V directly (no gather copy)

**What it does (ref).** `ref/volta/src/ops/softmax_attention/dense/causal_cache/prompt_i8.cuh`
(468 L) + the `prompt*.cu` family (`prompt.cu`, `prompt_fp8.cu`, `prompt_nvfp4*.cu`, `prompt_k8v4.cu`):
the fused prefill attention kernel reads the **paged** INT8 cache directly and removes the gather
workspace (`ref/volta/docs/v100-rework.md`).

**What we do today.** Glimmer prefill already has no gather copy: the kernel reads through
`GlmKvView`'s at-most-two strided spans and never sees a page table (`glimmer_attn.hpp:12-16`); the
INT4-g32 records are dequantised in-kernel per tile (`src/kernels/cuda/glimmer_prefill.cu`, whose
header :1-30 notes the TC path streams keys in 16-key tiles with **no cross-tile software pipelining**
and the gfx1201 hazard = llama.cpp #35129 chunk/ubatch > 64). QFN: the QSA decode reads the pools
directly (`qsa_decode_attn.hpp:5-40`), but the attend path reads a **gathered** FP16 scratch that
`kv_gather_q8_step` dequantises the selected cells into (`kv_q8.hpp:13-15`), and the short-context
flash adapter reads a gathered `[capacity,2,256]` F16 buffer (`native_flash_attn.hpp:357-365`).
NemoChonk: the picks' gather is inherent to sparse selection — the store is read only by the gather
step (`models/nemochonk/kernels/mqa.cu:14-22`).

**Where it pays.** Reads, medium: the QFN attend scratch round-trip (dequant to FP16 scratch, then
read) is removable work proportional to selected cells × prompt length. Glimmer: the gain is not
gather-removal (none exists) but the prefill pipelining gap above. NemoChonk: nothing — its gather
*is* the algorithm.

**Effort / risk.** Medium. Risk: low for Glimmer (pipelining is a schedule change, bits unchanged);
medium for QFN (the attend scratch is shared by adapters — `kv_q8.hpp:13-15` says so explicitly).
*Planned*: `gl-attn-fuse-141` (name only).

## Idea 6 — software-pipelined gated-delta recurrence

**What it does (ref).** `ref/volta/src/ops/linear_attention/gated_delta_net/recurrent.cu`:
`NINFER_GDN_PIPELINED` (:35-39) hides q/k/v/gate load latency on **long sequences**; at width 1 the
plain kernel wins — on an 80-SM V100 Qwen3.6-27B's 48 value heads × 8 state tiles = 384 CTAs already
fill the machine, and pipelining burns registers. The "prepared form" prepass (:44-63) hoists
per-(token, head) work out of the recurrence: measured 3.45 → 2.24 ms per layer-chunk at T=2048,
within one bf16 step.

**What we do today.** NemoChonk: the decode step's conv/silu/split/l2/beta/decay chain and the
per-position loop are fused into one prep + one step launch (state in registers, window snapshots from
inside) — `models/nemochonk/kernels/gdp.hpp`, off by default until the card window measures it
(`nc_model.hpp:70-76`, `NEMOCHONK_GDP_FUSED`); reads go through the chunked WY scan
(`gdp_chunk = true` by default, `nc_model.hpp:69`; TC tier stages k/q rows in shared,
`models/nemochonk/kernels/gdp_chunk.cu`); the verify rollback replays the scan instead of per-position
snapshots (bit-identical, `nc_model.hpp:78-84`, off by default). QFN: `fused_gdn.cu` (step + norm
fused, `S=128`, `RG=4`, `__launch_bounds__(S*RG)`) and `gdn.cu` (heads staged per block — "a
latency-hiding knob, not a capacity knob, and it was set wrong", `engines/qfn/src/kernels/cuda/gdn.cu:17`).

**Where it pays.** Reads only (prompt widths), on the GDN-heavy models — NemoChonk (28 latent MoE +
GDP layers) and Qwen4 (36 of 48 layers GDN, `geometry.hpp:31`). Solo decode: no (their own comment).
2+ chats: no.

**Effort / risk.** Medium. Risk: low — the prepared form is a prepass, bit-exactness held to the
goldens' bar; the pipeline switch is a schedule change. *Planned*: `nc-fuse-141` (name only).
*Tried and lost* (adjacent): QFN's own gdn head-staging knob was set wrong once and re-documented
(`gdn.cu:17`) — the knob is real but the value is per-geometry.

## Idea 7 — CUDA graphs per round width

**What it does (ref).** `ref/volta/docs/v100-rework.md`: CUDA Graphs fit at 262,144 context with MTP
up to K=5, with `NINFER_GRAPH_ALLOWANCE_MIB` overriding the memory reserved for MTP graphs; the
startup/memory-check table accounts for them.

**What we do today.** QFN has the proven registry: `GraphRegistry` captures/replays keyed by
`(layer_type, n_tokens)` — i.e. **per round width** — with static input/output buffers at fixed
addresses (`engines/qfn/include/saguaro_qfn/core/graph.hpp:3`), and three measured facts already paid
for: the wait must poll the driver not memory (5,907,703 spins / 500 ms never ran the kernel; the
`wait_ms` event poll costs 0.021 ms), a graph re-reads input buffers but NOT kernel arguments, and
captured-body buffers must be allocated before `record` and never reallocated (`graph.hpp:20-35`).
The host cost it removes: 10-22 µs per launch (`graph.hpp:33-35`). Glimmer and NemoChonk have **no**
graphs in this base: `SAGUARO_GLM_GRAPHS` / `StepKey` do not exist here (checked: not in the tree,
and the graph commits are not ancestors of `77d85c6a6c`); the Glimmer graph work (`gl-speed-graphs`)
was FIX-FIRST in the int-speed-a review and merged on `saguaro/q1-speed-int-141`; the NemoChonk one
(`nc-speed-graphs`) is blocked pending a manager decision. The Glimmer decode step pays ~1,190
device syncs per step (`REPORT-speed-single-card-141.md`, branch `saguaro/q1-speed-single-card-141`).

**Where it pays.** Solo decode, large on Glimmer/NemoChonk in this base (host-bound steps); medium on
QFN (already captured); reads medium (few, wide steps); 4×T4 large per card.

**Effort / risk.** Medium: the QFN registry is the template; the two models need their own capture
keys and static buffers. Risk: medium — the three measured facts above are the failure modes; graphs
must stay off-by-default until the card window measures them (the tree's own rule for speed paths,
`CHANGELOG.md:233-238`).

## Idea 8 — approximate page reader + ridge fill (Turbo)

**What it does (ref).** Page reader (`ref/volta/docs/muse-long-prompts.md`,
`ref/volta/src/ops/muse_glimmer/nope_fmm_volta.cu`, 2,781 L): above position 16,384 the first 64 and
the latest 1,024 tokens stay exact; every other 64-token page is represented by the mean of its keys
and values, with the top-share pages exact per block; the reader starts at 16,384 and the kernel
indexes pages through the page table (`nope_fmm_volta.cu:70-71`), with per-stage kernels for reset,
dequant range, centroid seeding and the 512-bucket argmax histogram (:112-222). Measured: a 975K
prompt went 46 min exact → 14 min paged on a V100 (`llm-notes.md`). Ridge fill
(`ref/volta/docs/muse-ridge.md`, `.../muse_glimmer/ridge_fill.cu`, 40 L; state in
`ref/volta/src/targets/muse_glimmer/muse_ridge_state.h`): a per-layer linear map fitted from a
capture run predicts the remaining full-attention layers' K/V from exact earlier ones; off by default,
layers 40-51 predicted, layer 39's K/V must be exact, needs `MODEL.ridge` (`muse-ridge.md`). Their
tried-and-lost (`llm-notes.md` §7): correcting page averages by spread, skipping low-weight values,
choosing page count per block, increasing draft tokens.

**What we do today.** Nothing approximate exists in this tree: Glimmer's Turbo is empty —
`caps.turbo = {}` with the comment "turbo is empty (Q14: no Turbo until a lossy mode is proposed)"
(`models/glimmer/glm_spec.hpp:203-213`), and `docs/models/glimmer.md` / `docs/models/nemochonk.md`
say Turbo is not supported for either. The Turbo *machinery* that exists is for QFN's lossy modes
(`tools/turbo_registry.py` MODES: drop / skip; `serve/turbo_live.py` request field `turbo` =
`{"drop": N, "skip": "off"|"ssd"|"ram"}` with `DROP_MAX = 9` (:22-26); `/api/turbo/options` at
`serve/server.py:10221,10433`; engine-side key parsing `engines/qfn/src/turbo/registry.cpp:16-20`).

**Where it pays.** Reads only, and only above ~16K context — the page reader's own start position.
Solo decode / 2+ chats: no effect. This is the idea that makes very long agentic reads affordable.

**Effort / risk.** High (see the Turbo design section below). Risk: it is lossy by construction —
hence D-070's rule (below) and the accuracy gate.

---

## Turbo options design (required by idea 8; decision D-070, 12-24)

D-070 makes both Turbo options **off by default, per chat, never defaults**. The design below fits
that ruling onto today's machinery.

### How each option fits today's Turbo

Today's Turbo is a registry of lossy modes: `tools/turbo_registry.py` (`MODES`, availability from the
model's `settings: {"turbo": {"available": true, "level": {...}}}`, opt-in per chat, the config level
is a **ceiling**, labels and fingerprints on every Turbo reply, and caches tagged with the mode and
never reused across modes — `mode_of()`, LIFE-I5). The wire form is request-line keys
`turbo_drop=N` / `turbo_skip=ssd|ram` normalised by `serve/turbo_live.py:22-74`, offered by
`/api/turbo/options` (`serve/server.py:10221,10433`), labelled per conversation row
(`server.py:4337`), and parsed engine-side by `turbo_key()` (`engines/qfn/src/turbo/registry.cpp:16-20`;
drop is refused under `--repeatable` or beside the route switches).

Two new modes follow the same shape: `turbo_fmm` (page reader) and `turbo_ridge` (ridge fill), each
with its own wire key (`turbo_fmm=1` / `turbo_ridge=0|1`), registry entry, ceiling in the model's
`settings.turbo.level`, label and fingerprint on every reply, and cache tagging. **The gap:** Glimmer
and NemoChonk run on the model host, not QFN, and the host's `bgen` carries only `max_new`, `tokens`,
`sampling` and identity fields (`serve/model_host.py:346-431`, `_sampling_kv` :157-186) — there is no
per-request turbo field on that path today. Adding one follows the existing pattern (a new optional
field beside `sampling`, normalised server-side like `turbo_drop`/`turbo_skip`), and the engine-side
consumer is `glm_spec.hpp`'s `caps.turbo` — currently `{}` with "no Turbo until a lossy mode is
proposed" (:203-213). D-070 *is* that proposal; until it lands, the options must not appear in
`/api/turbo/options` for these models (the registry's availability flag already gates this).

### The mark: approximate K/V must never leak into an exact chat

A Turbo read's global K/V cells are approximations (page means; ridge-predicted). They are written
into the same window/prefix machinery an exact chat uses, so they must carry a mark:

- **Mark at write time.** Every cache entry produced under `turbo_fmm`/`turbo_ridge` is tagged with
  the mode fingerprint — the same mechanism QFN already uses (`mode_of()`, LIFE-I5: caches tagged with
  the mode, never reused across modes). The mark lives on the cache entry, not the chat, so a chat
  that starts exact and turns Turbo on mid-way marks only the Turbo turns' entries.
- **Reuse rule.** An exact chat never resumes from, extends, or shares a prefix with a marked entry;
  a Turbo chat may use marked entries only under the same mode (their pages were computed under that
  mode's map). The conversation's mode label (`server.py:4337`) is the user-facing half; the cache
  tag is the correctness half.
- **What turning Turbo off means.** Subsequent turns are exact: new cells are written unmarked, and
  the marked entries are simply never read again (they age out with the window). Nothing is silently
  upgraded — the reply's fingerprint changes back to the exact one, as today's Turbo replies announce
  their mode.

### Which models have fitting layers

- **Muse-Glimmer: yes, both.** Same architecture as theirs: 52 layers = 39 SWA-2048 + 13 global
  NoPE full-attention layers with 2 KV heads (`models/glimmer/glm_spec.hpp`;
  `ref/volta/docs/muse-glimmer.md`). The page reader screens the 13 global layers' long context;
  ridge fill predicts the tail global layers (theirs: 40-51 of 52) from exact earlier ones.
- **NemoChonk: no.** Its attention is sparse DSA — the indexer already selects top-2048 positions per
  token (`models/nemochonk/kernels/mqa.hpp:1-16`), so there is no contiguous-page screening left for
  a page reader to do; and its recurrence layers (GDP) carry state, not a K/V cache, so there is
  nothing for ridge fill to predict.
- **Qwen4 / Flash-Next: no.** 36 of 48 layers are GDN recurrent (`geometry.hpp:31`) — per-token maps
  cannot produce recurrence state (their own port note, `ref/volta/docs/llm-notes.md` §5); the 12
  full-attention layers are QSA and already token-level sparse via the indexer (`geometry.hpp:124-125`,
  `qsa_decode_attn.hpp:5-40`). Turbo's existing drop/skip modes remain the QFN options.

### The ridge map: ownership, shipping, making one

The map belongs to **one exact model file** — it is a function of that file's weights, ~80 MB
(theirs: 81,838,092 bytes, `llm-notes.md` §3), fitted from a capture run. The one published map
(their v5.1.0) is for their uncensored NVFP4 file and **cannot** be renamed onto ours: different
weights, different map, silently wrong output. Ownership therefore follows the model file: whoever
ships the GGUF ships (or points to) its map — for us, the setup that pins per-file sha256
(`docs/MODELS.md`) is the natural carrier, with the map as an optional sidecar the engine loads as
`MODEL.ridge` (their field name).

Making one takes their `tools/ridge` trio, ported to our Glimmer engine:
`capture_images.py` (hook the split-layer inputs and the later layers' raw K/V projections during a
prefill pass, FP32 sums), `fit_maps.py` (short CPU fit — theirs: ~7 s on 10 cores, under 9 GB RAM,
`llm-notes.md` §3), `pack_maps.py` (serialise). Capture cost: ~460K tokens (theirs; 28×16K documents
≈ 6 min on a V100, `llm-notes.md`). **Could a user's own PC make it once?** Yes, in well under an
hour, as an estimate: capture is a prefill pass over a fixed corpus on the user's own Glimmer; their
V100 capture rate implies ~1.2-1.7K tok/s, a T4-class PC is ~1/2-1/3 of that on bandwidth/compute,
so ~800-1,200 tok/s → 460K tokens ≈ 7-10 min, plus seconds to fit. Marked **unknown** until measured:
our Glimmer has no recorded speed in this tree (`docs/models/glimmer.md`: "no measured speed to
quote"), and the PC must be able to run Glimmer at all (15.69 GB Q4_K). The fit itself is
format-agnostic given the sums file, so `fit_maps.py` ports almost as-is; the capture hooks are the
real work.

### Accuracy tests before either option is offered

Their acceptance bar (`llm-notes.md` §4), restated for our goldens:

1. **Map quality:** held-out R² ≈ 0.84 at the first predicted layer (theirs, split 40).
2. **End-to-end KL:** `--ridge-eval`-style KLD ≈ 0.001 on natural text, < 0.01 on copy text, 100%
   copy-token match — against an **FP32-sum exact reference** (their FP16-sum bug is the lesson:
   the reference must sum in FP32 or the comparison is meaningless).
3. **Needle:** multi-fact needle retrieval at 500K context, exact vs paged, same answer.
4. **Determinism:** the same prompt three times produces identical output under the option (the page
   reader's histogram/argmax stages must not introduce run-to-run order).
5. **Cache hygiene:** after a Turbo read, `cache_n`-style checks show the marked entries are not
   served to an exact chat (the mark section above, tested not assumed).
6. **Checkpoints:** KLD at 65K / 131K / 512K / 1M on natural **and** copy spans — the page reader's
   own start position (16,384) and tier boundaries are where behaviour changes.

An off-by-default test of the page reader needs all six on a card window before the option appears
in `/api/turbo/options`; until then the registry's availability flag stays false for these models
(`tools/turbo_registry.py`), exactly as today.

---

## What this document did not do

No build, no card run, no engine change (the plan's rule). Every "unknown" above is unknown because
no measurement exists in this tree — the two speed jobs that would produce some
(`speed-matrix-141`, `speed-single-card-141`) are on other branches, and their commits are not
ancestors of `77d85c6a6c`. The HIP syntax check named in the run brief was run separately and its
result is in the job's report, not here (this document changes no source).