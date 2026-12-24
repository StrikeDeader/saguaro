# DESIGN-qwen4-dflash2 - DFlash2 block drafting for Qwen4-35B-A3B on engines/qfn

PLAN-port-df2-qwen4.md on the 1.3.6-rc5 base: this design, the CUDA implementation behind
`--draft dflash2` for Qwen4-35B-A3B (MTP stays the default), and the upstream acceleration package
(REPORT-up-strata-1211.md §0.3 #2: 9326 suffix skip + restricted vocab, 9169/9165 gfx12 RDNA4
defaults, 9194 gfx1200 GEMM row, 9276/9240 split/device fixes). The port re-applies the reviewed
phase-1 generalisation (branch saguaro/q1-port-qwen4-dflash2; Strata `086fbb763c` + the Q4Dflash2
series) onto this base; HIP and Metal stay later phases, §9 says what they need. The source of the
port: Strata `086fbb763c` and the Q4Dflash2 series (REPORT-up-strata-1209.md top #1) - their
main-engine `Dflash2Drafter` + CUDA kernels already run the Qwen4 geometry (NH=16, NKV=2, HD=128,
hidden=2048, 512-wide GEMM tiles, sm_75+), and our own DFlash2 support for Qwen3.8-Flash-Next
(core/dflash2.cpp + kernels/cuda/dflash2.cu) is the Flash-Next-only shape of the same machinery.

Today the engine refuses `--draft dflash2` for Qwen4 (src/program/generate.cpp, the
`kQwen4 && o.draft == "dflash2"` branch: "not available for Qwen4-35B-A3B: the MTP drafts"). This
design removes that refusal behind a switch, default OFF, until the manager's card A/B.

## 1. The draft model and its license

- **The pack**: `RadixArk/Qwen4-35B-A3B-Dflash2` (Strata's QWEN4_35B.md §11/§13), a 395M-parameter
  block drafter, **Apache-2.0**, revision `e2d573467f835d61d460885e34eb2b0fdd52f187`. Strata pins
  that revision, verifies the sha256 of `config.json` + `model.safetensors`, and packs it with
  their `tools/dflash2_pack.py`: 81 tensors, 405.4 MB as Q4_0 matrices with bf16 selector
  codebooks, or 222.7 MB with the codebooks re-quantized to Q4_0 (`--q4_0-selector`, the "selq4"
  pack). The pack format is the same DF2P v1 file the Flash-Next drafter reads
  (`"DF2P"`, u32 version, u32 index length, text index, 256-byte-aligned tensors).
- **The code**: the port is from Strata's `engine/src/core/dflash2.cpp` and
  `engine/src/kernels/cuda/dflash2.cu` (Strata is MIT; NOTICE.md already credits Strata tree-wide,
  so no new license file is needed - the credit goes in the commit bodies and NOTICE.md's model
  paragraph names the Apache-2.0 checkpoint, as it does for the other weights).
- **Geometry** (the pack's `cfg` lines; Strata q4_dflash2_bw.cu:731 and QWEN4_35B.md agree):
  hidden 2048, 5 layers, 16 query heads, 2 KV heads (GQA 8:1), head dim 128, inter 6144, window
  2048, conv group 16, selector rank 256, top-k 16, block 8 (anchor + 7 masks), conv kernel 2,
  mask token 0, rope theta 10000, eps 1e-6, **taps [19, 23, 27, 31, 35]**.
- **Two things the Flash-Next pack does not exercise, the Qwen4 pack does** (both are Strata's
  measured defaults for this checkpoint):
  1. **Q4_0 weights** - the Qwen4 pack's matrices are 4-bit (18 bytes per 32 values), not Q8_0.
     The loader tiles them like Q8_0 (a nibble plane + the fp16 scale plane) and a Q4 GEMM kernel
     (dp4a over unpacked nibbles, the `sum((q-8) x) = sum(q x) - 8 sum(x)` correction) reads them.
  2. **Block-input taps + causal block attention** - see §4 and §5.

## 2. What changes in the tree (the CUDA implementation)

The drafter class, its kernels and the wiring are already shape-general everywhere except five
places; the port generalizes exactly those, Flash-Next's shape reducing to today's code at every
step (the attention indexing below is algebraically the same expressions for NH=32/NKV=8).

1. **The load gate** (core/dflash2.cpp): today it pins the Flash-Next shape
   (`NH_ != 32 || NKV_ != 8 || ... || N_ != 2560`). It becomes Strata's constraint set: HD = 128,
   NH a multiple of 4 >= 4, (NH/4) a multiple of NKV, N in [512, 3072] a multiple of 512, I a
   multiple of 512, conv group divides N with `conv_stride() = 4 * (N / group)` a multiple of 16,
   window in [1, kRing-16], rank 256, L in [1, 8], taps non-empty and distinct, mask token in
   range - plus the pack's own matrix/vector shape checks (fc, the per-layer projections, the
   selector) so a malformed pack fails at load with a name, not at a kernel. The new `cfg` keys the
   Qwen4 pack carries (`block`, `conv_kernel`, `top_k`) are parsed and checked (8 / 2 / 16).
2. **The attention kernels** (kernels/cuda/dflash2.cu): today the grid is
   `(kDf2Kv, kDf2MaxChunks)` with 32 queries (4 heads x 8 rows) per KV head hardcoded. It becomes
   Strata's parameterization: the grid is `(NH/4, kDf2MaxChunks)` - one block per group of 4 query
   heads (32 queries, the same register tiles) - `kvh = qgroup / (NH/4/NKV)`, and the query head
   index, the Q load stride and the merge's quant block all read the runtime `NH`/`NKV`. For
   Flash-Next (NH=32, NKV=8) that is 8 groups of 1 per KV head: `kvh = blockIdx.x`, byte-for-byte
   the indexing it uses today.
3. **Causal block attention**: the Qwen4 checkpoint is trained with causal block attention (row i
   sees block keys j <= i; Strata's `dflash2_attention_mode.hpp` defaults it on for the q4_lite
   geometry, commit 086fbb763c). The block-key mask gains a `causal` flag -
   `!causal || key_row <= query_row` - keyed on `strata::geo::kQwen4` (the loaded target's shape,
   set before the drafter loads), overridable with `SAGUARO_DF2_ATTN_MODE=causal|noncausal` for
   the A/B. Flash-Next keeps non-causal: its mask expression is unchanged.
4. **The Q4_0 path**: `df2_q4_tile` (GGML Q4_0 blocks -> the tiled nibble plane + scale plane, the
   Q8 tile's 4-bit twin), a `gemm4_kernel` (the `gemm8_kernel`'s structure with nibble unpacking
   and the xsum correction; same dp4a, same reduction tree, bitwise the same arithmetic form), and
   the selector's Q4 codebook rows (read row by row in block order, `q4row_at`). `Df2Mat` gains a
   `q4` flag (default false: DMTP and the benches are untouched); `df2_select` gains a trailing
   `cb_q4` (default false). The Q4_0-selector pack (222.7 MB) loads through the same path.
5. **The buffers** (core/dflash2.cpp): the hardcoded Flash-Next widths become the pack's -
   `dyn_` at `conv_stride()` per row (640 -> 512 for Qwen4; the record block's `640`/`320` become
   `conv_stride()`/`conv_stride()/2`), `part_` at `kDf2MaxChunks * (NH/4) * 32 * 130`, the
   planar activation scratch at `kRows * max(N, NH*HD, I)` and `kRows * taps * N`. Every Flash-Next
   figure is the same number the file has today.

The ring stays 2064 slots (window 2048 + 16 slack) in both shapes; only its width changes
(NKV * HD per slot: 8 * 128 -> 2 * 128 floats, so the Qwen4 ring is 21 MiB against Flash-Next's
85 MiB). The block, the selector walk, the top-16, the rope table and the conv kernels are already
shape-general (they read N/NH/NKV/HD/I from the pack).

## 3. The switch, and what the manager A/Bs

`SAGUARO_DF2_QWEN4=1` (default OFF) is the only new switch. With it OFF, Qwen4 keeps refusing
`--draft dflash2` exactly as today and nothing else in the tree changes behaviour: the Flash-Next
drafter's kernels reduce to their current indexing and buffer figures (§2), and the Qwen4 path is
unreachable. With it ON, Qwen4 + `--draft dflash2 --draft-model PACK` loads the Qwen4 pack under
the same gates the Flash-Next path uses (§6). The A/B is the manager's: the greedy output must not
move (the verify window decides every emitted token - §7), the acceptance and the decode tok/s are
the measurement (Strata's figures for this checkpoint: +26-30 % decode after long prompts on
gfx1201/gfx1100, 265 tok/s on a 3090 with the GSQ IQ3_S pack; the tree's own default window for
Qwen4 DFlash2 upstream is `--spec 6 --draft-conf 0.35`).

`--draft-cap`'s per-card auto cap (`dflash2_auto_cap`) is unchanged in this phase: it was measured
on the Flash-Next drafter; the Qwen4 window/confidence the card actually wants is the A/B's answer
(open question 2).

## 4. Taps: block-input, by model shape

The drafter reads the target's hidden states as context. Two tap styles exist (Strata's
`tap_plan.hpp`): **output** - a layer's completed output, the mean of the 4 hyper-connection
streams (`df2_tap_gr`) - which every pinned pack except this one was measured with and is the
Flash-Next path's today; and **block-input** - the input of the NEXT layer, after its hc mix and
before its attention, taken from the verifier's `mixed` buffer. The RadixArk Qwen4 checkpoint and
SGLang's DFLASH taps are trained on block-input (Strata's `--draft-tap block-input`, auto for
Qwen4 in their PR #8806, +113 % structured decode there).

This tree already carries both: `prefill.set_taps` / `ver.set_taps` capture the output style
(DFlash2's today), `prefill.set_taps_mix` / `ver.set_taps_mix` capture the mixed rows - target
layer L's tap is produced by layer L + 1 (`tap_split.hpp`), exactly Strata's
`layer_of(requested, BlockInput) = requested + 1`. For taps [19, 23, 27, 31, 35] on the 40-layer
Qwen4 that captures layers 20, 24, 28, 32, 36's attention mix - all inside the trunk, none is the
last layer, so the final-mixer special case never fires.

**Decision**: the Qwen4 DFlash2 path wires `set_taps_mix` (prefill and verify) automatically - the
pack family is known from the model shape, and the only Qwen4 DFlash2 pack in existence is the
block-input one; a flag users could set wrong would only cost acceptance. Flash-Next keeps
`set_taps`. A `--draft-tap` flag for future packs is a follow-up (open question 3). The tap rows
are N-wide f32 either way, so the drafter's context path is unchanged.

## 5. Verify path (unchanged shape, Qwen4 taps)

The round is the Flash-Next path's, verbatim (generate.cpp's `draft_next` -> `df2.draft`):

1. **Prefill**: the last 2047 prompt rows' taps stream into the drafter's ring
   (`prefill.on_taps` -> `df2.context`), the ring holding committed rows only.
2. **Each verify window**: the verifier captures the window's tap rows (`ver.tap_dev()`), and
   `df2.draft(taps, n_new, pos0, anchor, ...)` runs the captured graph: the new context rows' K/V
   join the ring beside the block's forward (fc -> 5 layers -> final norm -> head -> top-16 ->
   selector walk), producing 7 drafts + probabilities.
3. **The window**: the drafts go in front of the anchor token; the verifier runs the target over
   the window and commits the accepted prefix. Rejected drafts leave nothing to roll back (the
   ring holds committed rows only; the block's keys stay outside it).
4. **--draft-conf P** cuts the window where the selector's probability product falls below P
   (already wired for dflash2; the Qwen4 path gets it for free).

What is Qwen4-specific inside the round: the tap style (§4) and the causal block mask (§2.3). The
acceptance rate is the pack's property, measured by the A/B.

## 6. Coexistence with MTP (unchanged gates)

`--draft dflash2` keeps every gate the Flash-Next path has (generate.cpp's `why` list): it needs
`--mtp` (the MTP layer stays loaded as the fallback and the draft-vocabulary file's home,
`<mtp>/draft_vocab.bin`), `--spec 2` or more, a native pack, one card and the CLI run - no
`--serve`, no `--batch`, no layer split - and `--draft-model PACK`. A load failure says why and
falls back to the MTP, as today. The MTP remains the default drafter for every model: `--draft`
defaults to `mtp`, and with `SAGUARO_DF2_QWEN4` unset the Qwen4 refusal stands.

VRAM: the drafter's pack + buffers + ring are priced at load (`df2.vram_bytes()`, one line at
bind), and the expert cache's start accounting already reserves DFlash2's draft head + logits
(the `mtp.bind_bytes(...) + 48 MiB` term at the two sizing sites - conservative for the Qwen4
pack, whose draft head and logits are smaller than that figure's assumption). The Qwen4 drafter
is smaller than Flash-Next's overall (pack 405 MiB vs 760, ring 21 vs 85 MiB, the block buffers
scale with N/NH/I), so the Flash-Next `--vram-reserve-mib 1900` advice does not carry over
verbatim; the load-failure line for Qwen4 says the pack's own figure instead (§2 of the REPORT
will carry the measured number).

## 7. Exactness - do the output bits change?

- **Switch OFF (the default)**: no. Qwen4 keeps refusing `--draft dflash2`; the Flash-Next
  drafter's kernels and buffers reduce to today's expressions and figures at the Flash-Next shape
  (§2 - the same indexing, the same arithmetic, the same bytes), so a Flash-Next run's bits are
  unchanged. The compile checks (sm_75, sm_61, the HIP-compat source checks) plus the Flash-Next
  pack's own load path are this phase's evidence; the on-card bit-identity run is the manager's.
- **Switch ON**: a new opt-in drafter path for Qwen4. DFlash2 is speculative - every draft is
  checked by the target's verify window, which decides every emitted token - so the committed
  tokens are exact by the tree's standing speculative-decoding contract (the same contract the
  Flash-Next DFlash2 and the MTP ship under; upstream's batch-aware variant measured 0-ULP). The
  KL gate (tools/qfn/kl.py) is the manager's if any answer moves; none is expected to.

## 8. Batch slots (not in this phase)

DFlash2 stays a one-conversation CLI drafter: `--batch`, `--serve` and layer splits keep the
existing refusal (the `why` gate). Strata's serve-side design for this (their dflash2.hpp's
`clone_alloc`/`clone_bind` - a slot's drafter shares the parent's immutable pack, embedding and
draft head and owns only its ring, buffers, streams and graphs, ~100 MiB; the deferred-context
ring log for rounds a slot cannot draft; `draft_launch`/`draft_finish` so several slots' graphs
run at once) is recorded here as the later phase's shape, not ported: this tree's batch slots run
the MTP chain (`slot_mtp`), and giving them a second drafter is a product change of its own. The
DMTP drafter - this tree's Qwen4 serve-side option - is untouched by this phase.

## 9. HIP and Metal (later phases - what they need)

- **HIP (the RX 9070 XT, gfx1201)**: the kernel file already compiles for HIP (SAGUARO_HAVE_DFLASH2
  is CUDA-or-HIP; the fork default is off there, SAGUARO_DF2_PRIO opt-in). What the Qwen4 path
  needs: (1) the same generalized attention + Q4 GEMM + causal mask compiled under hipcc - no new
  intrinsics are introduced (dp4a is the tree's own STRATA_DP4A, which the HIP compat layer
  provides; the new kernels add no arch-gated PTX), so the HIP-compat source checks are the gate
  and the gfx1201 build is the manager's; (2) Strata's measured numbers for this checkpoint on
  gfx1201/gfx1100 (+26-30 % after long prompts, PR #8809) are the A/B's target; their HIP fast
  kernels (FP16 KV, SoA Q4 repack, fused head top-k - PR #8854, still a draft upstream) are
  optional tuning, not correctness.
- **Metal (the M2)**: the Metal build compiles the engine without DFlash2 (CMake: "the Metal and
  SYCL builds compile without it"; Strata's Metal drafter pack - PR #8807, 16:2 heads, causal
  block - is their `engine/metal/src/engine/msl/dflash2.metal`, a separate MSL implementation).
  A Metal phase would port that MSL drafter against our Dflash2Drafter's interface; nothing in
  this phase's CUDA work is Metal-visible. Metal compiles generate.cpp (metal/CMakeLists.txt) but
  not the DFlash2 sources (SAGUARO_HAVE_DFLASH2 is CUDA-or-HIP only), so the lifted refusal is
  itself guarded on SAGUARO_HAVE_DFLASH2: a build without the drafter keeps refusing
  `--draft dflash2` for Qwen4 whatever the switch says.

## 10. Tests this phase runs (CPU only; the cards serve other work)

- **A new CPU test** for the pure geometry/gate logic extracted into a header
  (`saguaro_qfn/core/df2_pack_gate.hpp`: the pack's constraint predicate, `conv_stride`, the attention
  group mapping) - the Flash-Next and Qwen4 shapes pass, the malformed shapes fail with the right
  reason, the group mapping decodes every block to the right (kvh, head) for both shapes. The
  tree's precedent for this split is tap_split.hpp / vram_policy.hpp / mtp_reserve.hpp.
- **Compile checks**: `dflash2.cu` through nvcc for sm_75 and sm_61 (the P40's arch; no sm_70+
  intrinsic enters unguarded - tools/check_pre75.py reads the sources), `dflash2.cpp` host syntax,
  and the HIP-compat source checks (tools/check_hip_compat.py's name mappings, the
  `-D__HIPCC__` preprocess shape the qsa-tc-sm86 review used). No GPU binary is run.
- **The manager's card list** (in the REPORT): the T4 sm_75 and P40 sm_61 builds + the Qwen4
  DFlash2 run (pack from RadixArk's checkpoint, `--mtp` + `--spec 6 --draft-cap 6` per upstream's
  defaults), the greedy-output identity vs the MTP-only arm, the acceptance + tok/s A/B with and
  without `SAGUARO_DF2_QWEN4=1`, the Flash-Next DFlash2 regression run (the OFF arm's bit-identity
  on a Flash-Next card), and the gfx1201 build + A/B where the card serves Qwen4.

## 11. Open questions (for the manager / later phases)

1. The Qwen4 pack's fetch/pin path: this tree's setup does not fetch Drafter packs (the Flash-Next
   DFlash2 pack is pinned in strata_control/drafting.py for serve; the CLI takes `--draft-model`).
   Whether the setup should offer the RadixArk pack (download + sha256, as Strata's Control does)
   is a product decision; the CLI path works with a hand-packed file either way.
2. The window/confidence defaults for Qwen4 (`--spec`, `--draft-conf`, `--draft-cap`): upstream
   measures 6 / 0.35 across sm_120, sm_89 and a 12 GB sm_86; this tree's `dflash2_auto_cap` was
   measured on the Flash-Next drafter. The A/B decides; no new default is written here.
3. A `--draft-tap output|block-input` flag (Strata's shape) if a future pack reads the other
   style; today the style follows the model shape (§4).
4. The Q4_0 GEMM's tuning (Strata's per-arch variant table, their sm_120/RDNA4 wins) and the
   tensor-core GEMM/attention kernels (sm_80+, their TC path) are performance work for after the
   A/B; phase 1 ships the portable dp4a form, bitwise the same arithmetic.
5. Strata's ring-log / deferred-context / batch-slot machinery (§8) - the serve-side phase.