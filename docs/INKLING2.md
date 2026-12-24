# Running Inkling-2-Small - phase 1, the specification

What an Inkling 2 engine in Maya starts from: the model exactly, the file format it reads, a reference forward
pass every kernel is parity-tested against, and how each op maps onto what Maya's engines already have. Written
2026-11-13 against `main` c5842c5 (v1.1.57); the request is issue #974.

In Saguaro: the engine (`src/ik2/`, `saguaro-ik2`) came over from upstream Maya v1.1.72; the phase-1 tools named in
sections 2 and 3 (`tools/inkling2_gguf.py`, `ref/inkling2.py`, `tests/inkling2_ref_test.py`, `tests/inkling2_real_check.py`)
stayed upstream and are not in this repository. Saguaro's own checks are `tools/ik2/` (`kl.py`, `t4_check.py`,
`serve_check.py`) and `tools/test_setup_ik2.py`.

## 1. The model, exactly

[thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) (Apache 2.0, released
2026-11-12), `Inkling2ForConditionalGeneration`, transformers' `inkling2` (in its main from 109a7d19bf, no release
yet):

| | |
| --- | --- |
| Total / active | 594 B / ~17 B a token (dense ~4.7 B, experts ~12.2 B) |
| Layers | 48, every one MoE; 40 sliding (window 1,024) and 8 full (5, 11, .., 47) |
| Attention | GQA 48 / 8 heads of 128; **no RoPE**: a relative bias (each head's 16 states mixed into a bias by distance, out to 1,024); a sink logit a head a token; a sigmoid gate on the output; q's scaled L2 clip and k's (22.6), v's weightless RMS norm; the full layers' log scaling of q and the relative states past 128K positions |
| Short convs | 4 taps on k and v (a full layer's dynamic: static taps + per-token taps from the input), after the attention and after the MoE |
| Attention residuals | blocks of 6 layers: a learned query (a full layer's 3: q, k, v) attends over the block states and the stream |
| MoE | 384 experts, 8 a token, no shared expert, width 2,304; sigmoid router with a selection bias, the weights normalized x 8; SwiGLU with softcaps (gate 4, up 25) |
| Head | logits softcapped at 30, the first 200,058 of 201,024 rows real |
| Weights shipped | experts NVFP4 (layers 0-39: e2m1 x e4m3 per 16 x amax / 2688 per expert) and MXFP8 (40-47); the rest BF16 |
| Extras | a DSpark-style drafter (`mtp.safetensors`, or a GGUF of it; 5 layers: drafting, set up by default); a vision tower |

## 2. The file: llama.cpp's `inkling2` GGUF

The format is llama.cpp's Inkling 2 conversion (ggml-org/llama.cpp PR #32187, draft, stacked on Inkling 1's
#25731), which is what [unsloth/Inkling-2-Small-GGUF](https://huggingface.co/unsloth/Inkling-2-Small-GGUF) ships
(UD-IQ1_S 172 GB to UD-Q8_K_XL 387 GB). An engine that reads it runs unsloth's files and any of Maya's own.

`tools/inkling2_gguf.py` writes that layout from the checkpoint (its docstring has the layout in full). It was written
from the PR's conversion and checked against unsloth's files:

- `--plan --against`: its 1,260 tensors are unsloth's UD-IQ1_S's, name for name and dim for dim; every tensor it
  writes as F32 is F32 there, and the reverse; its `inkling2.*` keys are theirs, value for value.
- Every F32 tensor unsloth keeps unquantized and the shards here hold - the folded convs (sliding and full, static
  and dynamic), norms, clips' scales, relative projections, residual queries, the router and its bias, the NVFP4
  experts' scales - compared bit for bit with unsloth's bytes (fetched by range): 653 tensors, all equal.

The conventions a kernel must follow (the conversion folds them in):

- **A short conv is a plain dot product.** `w [C, taps]`, tap taps-1 the current token, the residual and the output
  scale inside: `y[t] = sum_j w[c, j] x[t - 3 + j]`. A full layer's k / v add `sum_lag dyn[t, h(c) * 4 + lag]
  x[t - lag]` with `dyn = shortconv_{k,v}_dyn @ x_in` (lag 0 the current token, already scaled).
- **An NVFP4 expert tensor has a scale beside it.** `ffn_{gate,up,down}_exps.scale` (F32, one per expert), applied
  after the dot product - to gate and up before the activation. unsloth's requantized experts (IQ1_S, IQ2_XXS,
  IQ3_XXS) keep it for layers 0-39; layers 40-47 have none (the BF16 conversion folded MXFP8's exactly).
- **An absent `.scale` is 1.0, except beside NVFP4.** The scale only carries information beside NVFP4 experts, whose
  blocks have a fixed range. A requantized expert (IQ\*, Q\*_K) can fold the amax into its blocks, and some quants do:
  `peasantsmith/Inkling-2-Small-GGUF` (IQ2_XXS-mix) has 1,140 tensors and no `.scale`, where unsloth's have 1,260
  (3 x 40 layers more). A reader takes a missing `.scale` beside a non-NVFP4 expert as 1.0 - exact for such a file -
  and refuses an NVFP4 expert without one (its values would be wrong by its amax).
- `attn_res_score` (layer l's: the query before layer l's attention; a full layer's three), `ffn_res_score`,
  `output_res_score`: the attention residuals' queries. `exp_probs_b.bias`: the router's selection bias (for the
  pick only, not the weights).
- Not in the file: the drafter and the vision tower (the PR leaves them out; unsloth ships the tower as `mmproj`).

## 3. The reference: `ref/inkling2.py`

The forward pass over any `inkling2` GGUF, op by op in float64, in ref/glm.py's conventions (weights `(out, in)` from
`ref/load.py`, which now reads NVFP4 and unsloth's IQ types through gguf-py). Each intermediate a kernel produces is
recorded under a seam name (`blk.L.k_conv`, `.q`, `.k`, `.v`, `.r`, `.attn_gated`, `.attn_out`, `.picks`,
`.ffn_out`, `.out`, `logprobs`; `--dump-dir`), so a kernel is compared a seam at a time. Its docstring states the
forward in full.

`tests/inkling2_ref_test.py` holds it to transformers end to end: a small random Inkling 2 (12 layers, 2 full,
NVFP4 and MXFP8 experts as the checkpoint stores them, BF16 dense) written as the checkpoint, converted by
`tools/inkling2_gguf.py`, read back by the reference. Over 300 tokens against a window, a relative extent of 64 and
a log-scaling floor of 100: **max |dlogp| 6.4e-6, max KL 1.6e-12, top-1 100%** - fp32's rounding in the transformers
side. Each of these breaks fails it: the dynamic conv's taps by tap instead of lag, the sink dropped, the log
scaling dropped, an expert's scale dropped, the stream not restarted at a block boundary, the residual norm's eps,
the window off by one, the selection bias in the weights.

Needs transformers' main with `inkling2` (skipped without it) and gguf-py with NVFP4 (llama.cpp's).

### 3.1 On the real model

`tests/inkling2_real_check.py`: the real Inkling-2-Small, converted by `tools/inkling2_gguf.py` (11 files, 484 GB -
unsloth's BF16 is 484.4 GB; layers 40-47's MXFP8 experts doubled into BF16), through the reference, against
transformers' own decoder layers over the original checkpoint (fp32 on one RTX 5090, a layer at a time; every
expert decoded from the checkpoint's NVFP4 / MXFP8 bits). 256 tokens of text written for the test, all 48 layers:

| | transformers, the checkpoint | ref/inkling2.py, the GGUF |
| --- | --- | --- |
| perplexity (the next token right: 61.2%) | 3.597 | 3.597 |
| max \|dlogp\| against transformers | | 4.7e-5 |
| KL against transformers, mean / max | | 2.6e-12 / 1.4e-11 |
| the same top-1 token | | 100% of positions |
| time | 230 s (GPU) | 1,899 s (CPU, float64) |

And transformers' greedy answer, the same weights, to "In two sentences: why does a short convolution before
attention help a language model?" at thinking effort `none` (32 tokens, cut by the budget):

> <|message_model|><|content_text|>A short convolution before attention helps a language model by capturing local
> patterns and nearby token relationships that attention might otherwise miss. This gives the model a stronger

## 4. What maps onto Maya's engines

| Op | In Maya | New |
| --- | --- | --- |
| Dense matrices (Q6_K / Q8_0 / BF16 in unsloth's) | every engine's mat-vec / GEMM | - |
| Experts (IQ1_S / IQ2_XXS / IQ3_XXS / IQ4_XS; NVFP4 in the BF16 file) | the expert cache and its tiers (VRAM / RAM / SSD), the IQ kernels | the per-expert scale on gate / up / down; an NVFP4 decode for the BF16 / Q8 files |
| Router: sigmoid + selection bias, normalized x 8 | GLM / DeepSeek's `exp_probs_b` routers | - |
| SwiGLU with softcaps | the expert activation | 4 tanh(g / 4) sigmoid(g) 25 tanh(u / 25) |
| Attention: GQA 6:1, sliding window, sigmoid output gate | MiniMax-M3.1's GQA + window (mm3) | the relative bias (a head's 16 states . rel_proj[:, d]), a sink logit a head a token, the L2 clips, log scaling on full layers; no RoPE |
| Short convs | - | a 4-tap causal conv (state: 3 rows a conv a layer); the full layers' dynamic taps |
| Attention residuals | - | a softmax over <= 9 normed states a token (block states kept per token: 8 x 4,608) |
| Head | softcapped logits (GLM) | the 200,058-row slice |
| Drafter | DSpark (mm3_dspark, DeepSeek's) | Inkling's own weights (`mtp.safetensors`, not in the GGUF) |

The KV cache is small: the 40 sliding layers keep 1,024 positions (~170 MB at FP16 for all of them, any context);
the 8 full layers ~32 KB a token at FP16 - 1M context is 32 GB FP16, 16 GB INT8. A sequence's other state: four
convs' last 3 inputs a layer, and each position's block states (8 x 4,608) while it is in a prompt.

## 5. Memory

unsloth's smallest (UD-IQ1_S, 172 GB) is over 128 GB of VRAM + RAM, so as Maya does for DeepSeek the experts not
in memory are read from the SSD. A ~150 GB pack in the shape of Maya's DeepSeek XS (friendly expert types, the
dense weights GPTQ'd at 5-6 bits) is the target for a 160 GB pool; unsloth's KLD (0.092 against their BF16 file,
which keeps the experts' original bits) is the bar.

## 6. Phase 2: the engine, `saguaro-ik2`

`src/ik2/` runs unsloth's GGUFs in place (UD-Q4_K_XL: NVFP4 experts in layers 0-39; UD-Q3_K_XL: IQ3_XXS / IQ4_XS),
CUDA on Linux, Volta (sm_70) on; Pascal (sm_6x) on the FP32 kernels of its own (`src/ik2/ik2_pascal.cu`), the prompt's dense projections on cuBLAS Sgemm (`SAGUARO_IK2_PASCAL_PROMPT`). Built by CMake beside the other engines (`saguaro-ik2`, and `ik2_kernels_test` with
`MAYA_BUILD_TESTS`); a 90 in `CMAKE_CUDA_ARCHITECTURES` builds sm_90a for the Hopper attention; `all` / `all-major`
take the compiler's list from sm_60 on. CUDA 12.x for a V100 or a Pascal card (CUDA 13 has no sm_70 / sm_6x).

**Kernels per architecture** (`k::arch_class()`; a fix for one class leaves the others' code as it is):

| GPU class | One token's attention | NVFP4 experts (one token) | Prompt attention | Verify window (drafting) |
| --- | --- | --- | --- | --- |
| Ampere and newer (sm_80+) | `mma.sync` m16n8k16 | `mma.sync` m16n8k16 | fused (`mma.sync`, `cp.async`; sm_90a: wgmma) | block path |
| Turing (sm_75) | Ampere's, m16n8k16 as two m16n8k8 | Ampere's, the same | cuBLAS (the fused kernel needs `cp.async` and more shared memory) | block path, exact (checked on a T4); drafting off (a NOTE): a window costs more than the drafts it keeps (section 9) |
| Volta (sm_70) | its own: `mma.m8n8k4`, 32 keys a warp step | its own: `mma.m8n8k4` | cuBLAS; full layers from 64K keys deep its own `mma.m8n8k4` kernel (keys through shared memory, 8 queries a block; `SAGUARO_IK2_PA70=0`: cuBLAS) | none: drafting off (a NOTE) |
| Pascal (sm_6x) | its own (`src/ik2/ik2_pascal.cu`): a block a KV head and its 3 query heads, F32 (`SAGUARO_IK2_PASCAL_ATTN=0`: the scalar kernel) | its own F32 mat-vecs, NVFP4 and Q8_0 (`SAGUARO_IK2_PASCAL_EXPERTS=0`: the scalar ones); the dense Q8_0 too (`SAGUARO_IK2_PASCAL_Q8=0`) | the dense projections: cuBLAS Sgemm on F32 upcasts of the FP16 tiles from T 512 up (`SAGUARO_IK2_PASCAL_PROMPT=0`: cuBLAS FP16); the experts' and the router's GEMMs: cuBLAS (FP16 in, F32 sums: faster than its Sgemm at the experts' shapes on CUDA 12.0); chunk 8192 / 4096 where every expert stays in VRAM | none: drafting off (a NOTE) |

Each class is exact within itself (the same greedy answers start after start); the classes differ from each other in
their sums' order, as different kernels do. `SAGUARO_IK2_ARCH=60` / `70` / `75` takes an older class's kernels on a newer GPU (tests;
Turing's code only where the build has it - a `75-virtual` build).

**Where the weights sit.** The dense weights (attention, router, head: ~4.7 B) are decoded once to FP16 in VRAM. The
routed experts stay as the GGUF holds them, all of them in pinned host memory (the files are read and registered
in place, a layer at a time: 48 s from NVMe for UD-Q4_K_XL), and the GPU keeps a cache of them in what VRAM is left
(`--cache-gb`). The host needs the experts' size in RAM: ~323 GiB for UD-Q4_K_XL, ~260 GiB for UD-Q3_K_XL.

**Prompts** go through layer by layer in passes, so a pass copies each expert it misses once. The pass size comes
from GPU 0's measured room at load: 4,096 tokens, doubled to 8,192 or 16,384 while the bigger pass's scratch stays within
a ninth of that room (a 32 GB card at 256K context: 8,192, so an 8K prompt is one sweep of the experts), never past the context
(`prompt passes: N tokens` in the log; `SAGUARO_IK2_SUP` sets it). Prompts longer than 4,096 tokens can give other last bits
in another pass size; drafting on and off, and one to three GPUs, take the same one; the next layer's likely experts are copied while this one runs, and a pass evicts its own experts first
(scan resistance) instead of flushing the cache. `SAGUARO_IK2_WARM` fills the cache at load with the experts tokens pick
most (a profile written with `SAGUARO_IK2_POP_OUT`). The attention is one fused kernel (relative bias, sinks, sliding window
and clips; FP16 MMA, and wgmma on Hopper).

**Decode** is bound by the PCIe link (~47 expert misses a token on the H200). `SAGUARO_IK2_CPU=1` computes a missing
expert on the CPU when that is sooner than its copy (NVFP4 experts, AVX-512).

**Two GPUs** (`--gpus 2`, outside the setup's path of section 8: with `SAGUARO_IK2_UNSUPPORTED=1`): `SAGUARO_IK2_EP=1` deals each layer's experts to both by how often they are picked
(`SAGUARO_IK2_EP_SPLIT`, GPU 1's share), each GPU with its own cache and link; attention and the KV cache stay on GPU 0.
Without it the layers are split between the GPUs.

**Serving.** `--serve` speaks Maya's engine protocol (`serve/server.py`'s `StrataEngine`: `INFO`, `READY <ctx> stop` -
its solo line adds `pause`, and `keepread` where a STOP keeps the read at the chunk boundary its passes ran to (off with
`SAGUARO_IK2_KEEP=0`, KV-streaming or KV-Q4, or a drafter without `SAGUARO_IK2_DRAFT_SNAP`); `--parallel` says
`READY <ctx> stop pause multi=N keepread` - a cut reader keeps what its passes read at their last finished pass and the
resumed read continues from there (`SAGUARO_IK2_KEEP_READ=0` drops the plain STOP's keep and the word; `PAUSE <rid>`
keeps either way; 1.2.7, the a2 parity audit §4) - then
`GEN`, `PP`, `T`, `DONE`, `STOP`), keeps the conversation's cache for its next turn, and ends a request at
`<|content_model_end_sampling|>` and `<|endoftext|>` (`--eos` to change). The server side:

- `tools/ik2/chat_template.jinja` is thinkingmachines' own template (the GGUF carries the conversion's, which
  differs). `ChatTemplate` recognizes it (`.inkling`): the thinking level by its names (`none` .. `max`; thinking off
  is `none`, Auto its default 0.9), a past call's arguments given as a JSON string (OpenAI's form; the template
  refuses one) parsed into an object, `None` content as "". A tool result goes back under its tool's name (the template
  writes `<|message_tool|>NAME`): the adapters pass a call's `id`, a result's `tool_call_id` (Anthropic's
  `tool_use_id`) and a tool message's `name` to it, which looks the name up by the id.
- The model writes typed segments rather than tags - `<|content_thinking|>`, `<|content_text|>`, a call as
  `<|message_model|>NAME<|content_invoke_tool_json|>{"name": .., "args": {..}}<|end_message|>`.
  `InklingRewriter` turns them, as they stream, into what `OutputParser` reads (DeepSeek's and MiniMax's path).
- A required tool call (`tool_choice`) opens in its own form; a picture is refused in plain words when the config
  has no image encoder (section 8: pictures).
- `tools/strata_tokenizer.py` reads the tokenizer under both names unsloth's files give its pre-tokenizer (`gpt-4o`,
  `inkling`): 442 strings against the model's own `tokenizer.json`, all equal, with both files.

To run it (no setup in `saguaro.py` then):

    python tools/strata_tokenizer.py --gguf Inkling-2-Small-UD-Q4_K_XL-00001-of-00009.gguf --out ik2 \
        --chat-template tools/ik2/chat_template.jinja --check
    cat > ik2.json <<EOF
    {"exe": "build/saguaro-ik2", "args": ["--model", "Inkling-2-Small-UD-Q4_K_XL-00001-of-00009.gguf",
     "--max-context", "65536", "--cache-gb", "200"], "tokenizer": "ik2/tokenizer", "model_name": "inkling-2-small"}
    EOF
    python serve/server.py --engine maya --config ik2.json

### 6.1 Measured

UD-Q4_K_XL, KV in FP16, the experts in pinned host memory, PCIe 5:

| | H200 (141 GB) | RTX PRO 6000 (96 GB) | 2x RTX PRO 6000, `SAGUARO_IK2_EP=1` |
| --- | --- | --- | --- |
| Expert cache | ~114 GiB | ~67 GiB | one on each GPU |
| Decode | 35-36 tok/s (`SAGUARO_IK2_CPU=1`: 36.2) | 22 tok/s | 42 tok/s |
| A 21.8k-token prompt, fresh | 5.9 s | 7.7-8.0 s | 7.25-7.8 s |
| A 105k-token prompt | 19.3 s | | |

(Two GPUs read a prompt hardly faster: nsys shows each idle over a third of the time, waiting on its copies - the
link is busy only 61% - with the host's per-layer work between them. Decode nearly doubles.)

UD-Q3_K_XL on the H200: decode 44.6 tok/s (its experts are smaller: fewer misses, more of them cached).

Against `ref/inkling2.py` (float64) over the same GGUF, 48 tokens: layers 0-5 within 3e-4 relative, every top-1
token the same, KL mean 8.5e-4 (max 7.2e-3). With `SAGUARO_IK2_KV=fp8` 5 of the 48 top-1 tokens differ (KL mean 8.3e-3):
Inkling's router is full of near-ties, and FP8's 1.5% in layer 0's attention output already changes 7 tokens'
experts there - so FP16 is the default.

`ik2_kernels_test` holds each kernel (attention in its forms, the convs, the attention residual, routing, the
expert decodes and their softcapped SwiGLU) to a double-precision reference on the CPU; no model needed.

What did not help (kept out): prefetching two or three layers ahead, or before the routing round trip (both crowd
the cache: a 21.8k prompt on an RTX PRO 6000 went 8.05 -> 9.7 s); predicting the next layer's experts from this
layer's input (46% precise); tensor parallel experts (`SAGUARO_IK2_TP=1`: 42.8 vs EP's 41.3 tok/s but slower prompts; kept
as an option); the drafter (`--draft`: 2.4-2.7 tokens a step, but verifying 8 costs ~260 ms).

## 7. Next

1. Setup in `saguaro.py` (download, the RAM / VRAM check, the run config), as Hy4-Flash has - done for Inkling-2-Mini
   (`saguaro.py --setup --model inkling-2-mini`: docs/MODELS.md); Inkling-2-Small by hand still.
2. Several requests at once; the vision tower inside the engine (pictures work through the image encoder `vision-glm`: section 8).
3. A Maya quant of the experts in the shape of DeepSeek XS (section 5), for 160 GB of host memory.

## 8. Inkling-2-Mini: the looped model, whole on one 24 GB card (smaller NVIDIA cards: the rest of the experts in RAM)

[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26 B, Apache 2.0) is the family's small
model with a loop in it: 24 layers of weights, of which layers 6..17 run three times - 48 layer visits a token.
Width 2304, 24 heads on 8 K / V heads (D 128), 128 experts a layer (8 a token, F 1152), a window of 1024 keys in all
layers but 5, 11, 17 and 23, the same relative bias, sinks, clips, short convs and attention residuals (block 6).

**The loop** (transformers PR #51050, llama.cpp PR #32695). Each pass of the core starts again from the stream and
the block states the core was first given. A pass after the first reads the pass before it through four messages a
layer - for q, k, v and the MoE - each an attention residual over the earlier pass's block states and its final
stream (`loop_res_query`, `loop_kv_res_query`), let into the layer's input by a gate of rank 64:
`(1 - tanh(F g)) x + tanh(G g) m`, `g = D [rms(x); rms(m)]`. The weights are a layer's; the KV cache and the conv
histories are a visit's. `ref/inkling2.py` and `saguaro-ik2` keep a list of visits; with `num_loops` 1 it is the layers.

**The file.** unsloth's Mini GGUFs are in the layout llama.cpp master reads (other tensor and key names, the convs
not folded, gate and up merged into `ffn_gate_up_exps`); the reference and the engine read both layouts.
Since 2026-11-23 the repo writes its Mini files as llama.cpp master does (`general.architecture inkling2_loop`:
24 layers and `loop.count` where PR #32187's layout counts a token's 48 layer visits, the core's controllers
`loop_{q,k,v,ffn}_ctrl_*`, a layer's `loop_msg_query`; the earlier files are in its `Old_Support` folder). The
weights are the same under other names - checked value for value against UD-Q4_K_XL - and the engine reads these
too: UD-IQ3_XXS gives the same tokens from both files, at the same speed.
UD-Q4_K_XL (17.6 GB) holds the experts of layers 0-19 in NVFP4 - their original bits - and those of layers 20-23
and the dense weights in Q8_0. (UD-Q8_K_XL keeps layers 20-23's experts in BF16: not read here.)
Against llama.cpp (b12590 with the Inkling 2 PRs) the reference agrees on 47 of 47 top-1 tokens, KL 2.5e-3; the
engine against the reference on 45-46 of 47, KL 6e-3..7e-3 - near ties of the router, as section 6.1 found; with
the messages left out the KL is 0.56.

**Everything in VRAM: the resident token path.** The experts are 14.7 GiB, the dense weights 1.1 GiB as the GGUF's
Q8_0 blocks (taken apart: the values and the scales each on their own, `mv_q8p`), so on a 24 GB card every expert
stays in VRAM and a token needs nothing from the host between its embedding and its logits: an expert's blocks are
found on the device (a table of pointers, `route_token`), the position is read on the device, no cuBLAS, no
synchronisation - and a token's launches replay as one CUDA graph (`SAGUARO_IK2_FAST`, `SAGUARO_IK2_GRAPH`). The experts are copied
to VRAM straight from the mapped files (a reload takes 3 s). What a token costs then is its weights' bytes (3.7 GB:
half the experts', half the dense) and its launches - each 2 us and more whatever it does - so:

- the short convs ride the products before them (`mv_q8p_conv`), the MoE's conv the experts' combine, the sinks
  the clips' launch; a looped layer's q, k and v products are one launch (`MvAlt`), its three norms one, its four
  messages one; the router's picks and their tables one (`route_token`): 1404 -> 781 launches a token;
- the attention of a token runs on the tensor cores, a warp at a time straight from the cache into the registers
  (`attn_decode_mma`: no shared memory, so sixteen and more warps an SM hide the memory's latency). It reads the
  cache at the memory's speed - 846 GB/s FP16, 776 GB/s FP8 on an RTX 3090 - and an FP8 cache, half the bytes, is
  the faster one deep in a context. Its bytes are made FP16 in the registers without a branch (`e4m3x4_h4`);
- sampling takes its candidates from the device (`cand_topk`): a thousand logits and a few more instead of the
  vocabulary's 200,058 every token.
- the NVFP4 experts of a token run on the tensor cores straight from their blocks (`experts_gate_up_swiglu_mma`,
  `experts_down_mma`, `SAGUARO_IK2_EXPERT_MMA`): a code times its sub-block's scale is exact in FP16, the sums are FP32, and
  the gate / up input goes in as two FP16 limbs in two of the eight columns, which is the FP32 input's product. A
  warp alone on 16 rows was slower than the scalar kernel (100 against 118 tok/s): it waits for a block's bytes
  before it asks for the next ones. Eight warps on the same 16 rows, each a stride of the row, read 745 GB/s;
- the attention residuals ask for four states at once, and a pass's messages for all twelve core layers are one
  launch (the bank does not change within a pass): 781 -> 757 launches a token, the same sums bit for bit.

With these three, same card and file, FP8 cache: 124.8 tok/s 47 tokens deep (was 111.9), 120.7 at 4,096 (108.6),
103.2 after a 63,981-token document (94.1), 89.1 after 127,910 (81.4). The scalar expert path
(`SAGUARO_IK2_EXPERT_MMA=0`) gives the logits of before bit for bit; over 399 forced tokens the tensor-core experts are a
median KL of 5.7e-5 from it with 394 of the top tokens the same (the tensor-core attention against its scalar
kernel on that text: 1.7e-4 and 393), and on 96 GSM8K questions they solve 74 where the scalar ones solve 73.

A prompt goes the cache path's way with every expert a hit; the attention's flash kernel reads an FP8 cache too
(the tile's bytes by `cp.async`, FP16 of them in shared memory), and a looped layer's gates are cuBLAS products
over a chunk. A short prompt - a chat turn, up to 96 tokens (`SAGUARO_IK2_RG_SLOTS`) - has its experts read by groups, an
expert's blocks once for up to 8 of its tokens, instead of decoded to FP16 for a GEMM: 12 new tokens take 56 ms
(were 118).

**Measured**, one RTX 3090 (24 GB, 300 W), UD-Q4_K_XL, tok/s:

| | llama.cpp b12590 | `saguaro-ik2`, FP16 cache | FP8 cache |
| --- | --- | --- | --- |
| A token, 47 tokens deep | 57 | 112 | 110 |
| 4,096 deep | | 106 | 107 |
| 65,536 deep | | 84 | 91 |
| 131,072 deep (context 262,144) | | | 81 |
| A prompt of 4,096 / 65,536 tokens | 1052 / - | 2526 / 2499 | 2504 / 2387 |
| Sampling at temperature 1 | | 110 | |

**Context.** The eight visits of the layers without a window keep 32 KB a token in FP16, 16 KB in FP8. With an FP8
cache every expert stays in VRAM up to `--max-context 352256` (text only; 22.3 GiB at 262,144), and 262,144 fits
beside the image encoder. Past that, up to the trained 1,048,576, the experts leave the card before the cache does:
a token reads the whole cache but only about eight experts a layer, so the engine takes the offload path (below:
a tier of the most-used experts in VRAM, the others in RAM) and keeps the whole cache in VRAM. On a 24 GB card at
1M (FP8) that is a 2.9 GiB tier, 12 GiB of experts pinned in RAM and 16 GiB of cache on the card. Measured on a V100
(PCIe 3) as a 24 GB card at `--max-context 1048576`, decode at 2K / 256K / 512K / 1M deep: 32.7 / 26.0 / 23.8 /
19.1 tok/s (KV streaming before: 79.7 / 3.71 / 1.87 / 0.94); as a 32 GB card at 1M (10.6 GiB tier) 25.9. The
part of the cache no position has reached yet is lent to more experts (most picked first, at the top of the cache;
copied in batches from an answer's first token, given back as the context grows - the answers stay the same;
`SAGUARO_IK2_LEND=0`: off): 67.7 / 64.1 / 57.1 / 49.9 / 32.1 / 19.2 tok/s at 2K / 32K / 128K / 256K / 512K / 1M. The
slope deep in a context is the attention reading the cache: about 16 KB a token of context at ~790 GB/s on the V100
(87% of its 900 GB/s; every expert in VRAM at 600K: 86.0 / 80.1 / 58.8 / 44.2 tok/s at 2K / 32K / 256K / 512K).
KV streaming (`--kv-streaming auto`, the default; `on` / `off`, `--kv-resident N`) is the last resort, where the
cache alone does not fit beside the dense weights and half a GiB of tier (an 8 / 12 GB card past 256K, a 16 GB one
at 1M), and on an AMD APU (its memory is the RAM: every expert stays): the cache of all but N (at least 1) of the eight full
visits sits in pinned RAM. A token copies those rows by DMA into a small VRAM ring, a few of the attention kernel's
blocks a slot, the copies running ahead of the kernels (their partials those of the whole launch); a prompt chunk
copies a visit's rows into one VRAM staging pair first - the VRAM of one of the N visits (the swing visit: its rows
go to RAM while a prompt runs, back to VRAM for the tokens). The same kernels on the same bytes: the same answers as
with the cache in VRAM. It takes it only where the RAM holds the rows (plus 4 GiB) and says so at the start; each
token copies the RAM part over the bus (~1 tok/s at 1M with 12 GiB of it), so the link's speed sets it. An FP8 cache is as far
from the FP16 logits whichever kernels read it (KL 1.9e-3 on the tensor cores, 2.0e-3 scalar, over 199 forced
tokens; FP16 on the tensor cores 2.2e-5) - but any two FP8 runs part within a few tokens: a difference of 1e-5
flips codes of a 3-bit mantissa.

**Pictures** go through `tools/vision`'s image encoder (`vision-glm`) built against a llama.cpp that has the Inkling 2 tower
(`PROJECTOR_TYPE_INKLING2V`; Maya's own build adds it to the pinned llama.cpp: `tools/vision/inkling2v_patch.py`,
and needs no text model for it - the config's "vision" entry names none) and the model's `mmproj-Inkling-2-Mini-BF16.gguf`
(Maya's repo; unsloth's `mmproj-BF16.gguf`, the same bytes, works too). The
setup sets them up; the encoder starts when a picture arrives (on the GPU while its free VRAM holds it, else on the
CPU) and ends after the request's pictures, so it keeps no VRAM. The server sends the encoder's rows with the request
(`GENI`), the engine puts them in place of the image tokens (`--image-token`, 200054) without the embedding's norm.
640 x 448 is 192 tokens and 22 ms.

**The drafter** (`--draft mtp.safetensors`, the official DSpark checkpoint: 5 layers; its taps the stream at
visits 5, 23 and 41 and the final hidden, `mtp_config.target_layer_ids`; or a GGUF of it - llama.cpp's `dflash`
architecture, e.g. unsloth's `dspark-Inkling-2-Mini-Q8_0.gguf`, whose metadata is checked against this drafter and
whose Q8_0 matrices are read on the tensor cores straight from their blocks) drafts after the last chosen token, and the
model checks the window - the anchor and the drafts - in one go on the **block path** (`fast_block`): the resident
token path for 2 .. 8 tokens, every position read from the device, the picks grouped by expert on the device (an
expert's blocks read once for the tokens that picked it: 5 tokens need 2.7 times one token's experts, not 5), the
convs' histories and inputs recorded and taken back in one launch for the rejected tokens - one CUDA graph a window
size. Greedy keeps the agreeing drafts and the model's next token. A sampled request draws each position's token
from the model's distribution with noise that depends on the request, the position and the token only (the
Gumbel-max draw: the token with the largest log probability plus its noise, `k::gumbel_noise`) - the model's
distribution exactly, whatever was drafted - and a draft is kept where it is that token; the drafter draws its drafts
with the same noise, so the two agree far more often than a draft's probability (new code at temperature 1: 58 ->
68% of the drafts kept). `--check-sampling` tests the draw. `SAGUARO_IK2_DRAFT_COUPLE=0`: the drafter's best tokens, each
kept with the model's probability of it (also the model's distribution exactly).

**Drafting on = drafting off.** The window gives every token the one-token path's values to the bit (the **exact
window**, the default): its dense products are `mv_q8p`'s sums for each token with the weights read once
(`k::mv_q8p_cols`: the tokens a template parameter, an input asked for a step ahead and the weights four, the
one-token expression's own order of multiply-adds; a visit's q, k, v, r and gate rows one launch), its attention
each token's own blocks of the one-token kernel in one launch - and on a layer without a sliding window the tokens'
queries side by side on a key's rows, read once (`attn_decode_mma_win`: a column's steps, warps and sums are the
one-token kernel's wherever the window's tokens have the same steps a warp, which the kernel decides on the device;
the other windows, one in 16 x the warps positions, take the tokens' own blocks) - its experts the token kernels' sums (the
tensor cores' NVFP4 blocks with the same warp split and order; the row dots - the Q8_0 layers, and every layer
where the tensor-core kernels are off - a member at a time, an expert read once for its tokens). So greedy answers
are the same with drafting and without it, and sampled ones follow the same distribution. `SAGUARO_IK2_WINDOW_CHECK=n`
compares the first n windows with the one-token path row for row. `SAGUARO_IK2_BLOCK_EXACT=0` takes the tensor cores' FP16
tiles and the window's own attention instead (a few 1e-5 off: greedy answers then differ with drafting on; the
contributor's figures below were measured that way).

**The prompt lookup** (`src/spec/suffix_drafter`) drafts the tokens that followed the latest earlier copy of the
text's end - edits, quoted code, repeated lines - with no weights; the same window checks them. `--drafting`: **auto**
(the setup's default) measures once on the PC, before the first answer, which of no drafting, the prompt lookup, the
drafter and both answers fastest (a chat, a code and a tool-call request, `SAGUARO_IK2_DRAFT_IDS`), and keeps it in
`data/ik2-drafting.txt` (per engine build, GPU, driver, model files, context and cache - a choice an older build measured is measured
again once; `saguaro.py --speed-calibration` measures again);
**on** drafts with the drafter and the prompt lookup, the controller choosing each step; **off** loads neither. A
request's `spec=1` asks for no drafting. The drafter takes room only where the start plan stays as it is without it
(every expert in VRAM, the same context and cache), else it is left out with a NOTE. Pictures take nothing from it:
the plan is the same with images on or off, and the image encoder runs on the CPU whenever the VRAM free beside the
model and the drafter does not hold it. It is loaded last before the expert cache and
what is left is measured: where the context rows of its layer without a window do not fit in FP16 (4 KiB a
position) they are kept in FP8 (2 KiB; `SAGUARO_IK2_DRAFT_KV=f16|fp8` decides instead), so a 24 GB card keeps the drafter at
262,144 tokens with the FP8 cache (`tools/ik2_fit.py` `draft_gib`: 0.65 GiB + 4 KiB a token for FP16 rows, half that
with FP8). The Monitor's Speculation shows the drafts kept (STAT `draft_acc` / `draft_off`, `draft_ms`, `verify_ms`).

Past what a card holds with every expert (the offload path: a long context, or a card under 24 GB with
UD-Q4_K_XL) the drafter's window runs on the dynamic expert cache (`SAGUARO_IK2_OFF_DYNAMIC`, ours: on by default on
one GPU): the window's picks go through the tier and its misses are fetched once for all the window's tokens, the
lookup's records take what the tier's budget yields (the start line says it), and the context, the cache and the
pictures' room stay as without it. Its context rows are FP16, else FP8 (`SAGUARO_IK2_DRAFT_KV` decides). Where part of
the cache streams from RAM drafting stays off with a NOTE; on two GPUs (the split) it stays off too - the window is
not checked there yet. `--drafting auto` measures the sources that loaded in one start, as everywhere. The setup's
`tools/ik2_fit.py` `draft_fits` / `drafting_off_reason` count it the same way (and keep drafting off on an AMD card's
offload path, where it was measured slower than plain decoding; `SAGUARO_IK2_DRAFT_FORCE=2` drafts anyway).

Deep in a long context a window can cost more than the plain tokens it gives. The controller times an answer's
drafting rounds against its plain tokens at the depth the answer is at, and where the rounds give fewer tokens a
second the answer goes on in plain tokens, with a rare look again (`SAGUARO_IK2_DRAFT_GATE=0`: without). Only the speed
changes: the tokens are the same with drafting or without.

Whether a window pays depends on the text: the drafts are taken 1.8 tokens a step in prose, 3 in new code, 4.3 in a
document's edit. A controller decides each step (`SpecCtl`): a window of B's expected tokens, (1 - a^B) / (1 - a)
with a the recent acceptance, over its measured time, against a plain token's; after 8 plain tokens it drafts once
to look again. One RTX 3090, greedy, against plain decode: prose 131 / 127 tok/s, new code 162 / 126, an edit 213 /
124; through the server new code 207 tok/s, at temperature 0.7 209. The drafter's context: its windowed layers a
ring of 2048 rows, the layer without a window the whole context in FP16 (`SAGUARO_IK2_DRAFT_CTX` caps it: a 64K document
continues at 3.07 tokens a step with the whole context, 2.24 with the last 16K).

To run it (one GPU):

    python tools/strata_tokenizer.py --gguf Inkling-2-Mini-UD-Q4_K_XL.gguf --out ik2 \
        --chat-template tools/ik2/chat_template.jinja --check
    cat > ik2-mini.json <<EOF
    {"exe": "build/saguaro-ik2", "args": ["--model", "Inkling-2-Mini-UD-Q4_K_XL.gguf", "--max-context", "262144"],
     "env": {"SAGUARO_IK2_KV": "fp8"}, "tokenizer": "ik2/tokenizer", "model_name": "inkling-2-mini",
     "vision": {"exe": "build-vision/bin/vision-glm", "mmproj": "mmproj-Inkling-2-Mini-BF16.gguf", "gpu": true}}
    EOF
    python serve/server.py --engine maya --config ik2-mini.json

Thinking off (`reasoning_effort` `none`, `enable_thinking` false) has the prompt open the answer's text segment:
the model has no switch for its thinking, only the effort level, and at the lowest it still thinks a little.


**Several conversations at once: `--parallel N`** (1-8; Inkling 2 Mini): write `--parallel`, `N` into the
config's `"args"` yourself (the setup does not offer it for this model yet). The engine then decodes up to N
conversations together, each in a slot of its own: the context is shared out between them (256K with
`--parallel 4`: 64K each), a sliding window and short-convolution states each, the dense weights read once for
all of them, and every conversation gets the tokens it would get alone. It runs where every expert stays in
VRAM on one GPU and each slot has at least 4,096 positions; elsewhere (the offload path, two GPUs, a streamed
cache) the engine says so with a NOTE and answers one at a time.

**Smaller cards: the offload path.** Where the experts do not all fit (an 8, 12 or 16 GB card, or a 24 GB one past
its context), tokens still take the resident path's launches, one CUDA graph a token, with a tier of the experts in
VRAM - the ones Maya's profile (`data/expert-profile-ik2mini.bin`, prompts and answers over code, docs and a tool
chat) says are picked most a byte, the looped core's counted three times - and every other expert pinned in RAM: a
pick the tier does not hold is copied by the GPU itself into a staging slot (a small cache of its own) right after the
router, with no host step, and the same expert kernels read the same bytes, so the answers are the ones every expert
in VRAM gives. With `SAGUARO_IK2_LANE=1` (lane parity) the CPU lane takes a share of the misses beside the copies, split by
measured costs; every expert then runs one exact arithmetic on either side (`src/ik2/ik2_exact.h`, held bit for bit
by `tests/ik2_off_test.cu`), so an answer does not depend on where an expert ran. Only the experts the tier does not
hold are pinned (Linux and Windows - Windows maps each pinned run at a device address of its own, so the GPU
finds an expert through a table of them): the tier is planned on the card's free VRAM first, copied in from the mapped files, then
the rest read and pinned - an 8 GB card's tier is 2.6 GiB of RAM the PC does not need (12.1 GiB pinned; 12 GB card
~8 GiB, 16 GB ~4 GiB). `SAGUARO_IK2_PIN_ALL=1` pins every expert. Where the system will not lock that much (Windows locks
only part of the RAM for the GPU) the runs are pinned in pieces as far as it allows, and the engine starts on the cache
path with the rest in plain RAM - slower, a NOTE says so (`SAGUARO_IK2_PIN_CAP_GB`). On a shared PC `SAGUARO_IK2_RAM_GB` (the setup's RAM
question) caps the experts held in RAM: the most-picked stay, the rest are copied in from the mapped files when picked
(the cache path in place of the dynamic GPU cache, which pins every expert - one T4: 33 against 43 tok/s; a cap every expert fits under keeps the dynamic cache; one line at the load says how many). The PC needs the model in RAM and VRAM together (about
24 GB, e.g. 16 GB of RAM with an 8 GB card; no SSD tier): the setup refuses less in one line. Drafting stays off on
the offload path (its window runs only where every expert is in VRAM; a NOTE says so).

**In the setup.** Inkling-2-Mini comes in to the setup: Linux or Windows, one NVIDIA GPU of 8 GB or more, sm_70
(Volta: V100) or newer, Pascal (sm_6x) on the FP32 kernels of its own; tested on RTX 3090s (sm_86) and V100s (sm_70); a Tesla P40 (sm_61,
CUDA 12.0: the kernels test and the T4 quant resident, 2026-11-23); Turing (sm_75) kernel-tested only, Blackwell
(sm_100 / sm_120) compile-checked only; Windows run on an RTX 3050 8 GB (@cobra91's MSVC port, its VRAM as CUDA gets it
measured by the setup). Elsewhere `saguaro-ik2` stops at the start with one line saying why (under
`--serve` also as a `NOTE` the server prints): no NVIDIA GPU, a GPU older than sm_60 (Maxwell and before), a build with no kernels for the GPU's arch, less than 7 GiB of VRAM,
`--gpus 3` or more. `SAGUARO_IK2_UNSUPPORTED=1` runs it anyway where it can run at all: the older two-GPU
modes (`SAGUARO_IK2_EP=1` or `SAGUARO_IK2_TP=1`, section 6) - untested here.

**Two NVIDIA GPUs** (`--gpus 2`, Linux; the setup offers it where two cards can be used, the larger first): where the
first card holds every expert it runs alone (the resident path - faster there than the split: 2x V100 32 GB, one card
86.7 tok/s against ~74 with the experts split). Else the split: the first card runs the offload path (the dense
weights, the K / V cache, every prompt, its tier of the experts), the second holds the next experts by the profile's
picks a byte, the rest stay in pinned RAM. A token's MoE: the input and the router's logits go to the second card, it
routes them with its own table and runs the picks it holds with the token path's kernels, its rows come back and take
those picks' places before the sum - so every row and the sum's order are one card's, and the answers do not depend
on which card holds an expert (two cards of one kind: the one-card offload path's answers, checked on the CLI and the
server's answers, tool calls, pictures and loop guard). Copies between the cards: peer to peer only where the driver
offers it, the IOMMU translates neither card and a test copy at load arrives intact, else the shorter wait of the
driver's copy and pinned host memory, timed at load (`SAGUARO_IK2_HOST_STAGE=1` forces the latter, `SAGUARO_LINK_PICK=driver`
the former; the same answers: on an RTX 5080 + RTX 4060 Ti without P2P, 97-116 us a round trip against 120-170 us by
the driver). Drafting is off on two cards (a NOTE; not checked against plain
decoding there yet). Measured on 2x V100 (FP16 cache, 32K context, a 2K prompt): two 12 GB cards (emulated) 78.7
tok/s answers / 1186 tok/s prompts, two 8 GB cards 46.3 / 935 (one 8 GB card: 15.0 / 927). The prompts stream the
second card's experts from RAM, so they run at the offload path's speed. On Windows the setup offers one card (two
are untested there). CMake skips `saguaro-ik2` without a CUDA arch of 60 or more in the list (Pascal: the FP32 kernels
of its own).

**Long prompts on Turing and two cards (upstream PR #1233; all opt-in, the defaults and their answers unchanged).** Our sm_75 builds
already run the fused prompt attention in a one-tile layout; upstream added two further Turing layouts to pick:
`SAGUARO_IK2_FLASH_TURING=1` selects the 32-key one (K then V in one 19 KB tile, three blocks an SM; `SAGUARO_IK2_FLASH_TV=0`:
the 64-key single-buffer one, our default's form), the FP16 cache's path (the FP8 cache keeps our one-tile kernel). Same FP32
accumulation in another order: most answers the same tokens, some differ in their wording after the first lines.
`SAGUARO_IK2_PF_GPU1=1` (the two-card split on the offload path, not with `--ep` or `--tp 2`): the prompt's experts that GPU 0's
tier lacks run on GPU 1, which holds them, instead of streaming from RAM; the rows between the cards go by peer copies with
`SAGUARO_IK2_PF_PEER=1` (access enabled and copies checked at load, both ways, on the source card's stream) or through pinned
host memory (`SAGUARO_IK2_PF_HOST=1` forces that). The answers do not change (the sums split in two parts, added).
`SAGUARO_IK2_DRAFT_GPU=1` runs the drafter on GPU 1 of the split (with the output head as planar Q8), which gives its VRAM back
to GPU 0's expert tier; the same answers. `SAGUARO_IK2_PA70_TURING=1` runs Volta's fused prompt attention on sm_75 past 16384
positions (`SAGUARO_IK2_PA70_MIN`), the option that needs no new layout; `SAGUARO_IK2_PROF=1` prints a request's time by phase
(full / sliding attention, its pieces, the experts' pieces, GPU 0's wait for GPU 1) on stderr. Upstream measured on RTX 2080 Ti
(262K context, greedy): with `SAGUARO_IK2_FLASH_TURING=1 --chunk 8192` a 100K prompt read rose from 342 to about 1994 tok/s on one
card, and to about 2289 on an NVLink pair with `SAGUARO_IK2_PF_GPU1=1 SAGUARO_IK2_PF_PEER=1` added - their numbers, our T4s not
measured. They also found that a peer copy issued on the DESTINATION card's stream arrives partly wrong between about 256 KB and
3 MB on such a pair (on the SOURCE card's stream every size is right), which is why the checks above issue theirs on the source's
stream. `tools/ik2_check.py` reproduces their speed table and checks the settings' answers; `tests/ik2_p2p_stream.cu` shows which
way a pair of cards' peer copies behave; `tests/ik2_kernels_test.cu` covers the flash kernel's layouts against a double reference.

**Three or more NVIDIA GPUs** (`--gpus N`, N up to 8, Linux): the same split with more cards beside the first. Each of
GPUs 1 .. N-1 in turn takes the next experts of the same order (the profile's picks a byte), as many as its own free
memory holds (no sizes fixed in the engine; `SAGUARO_IK2_VRAM_GB2`, `SAGUARO_IK2_VRAM_GB3`, ... cap one card for tests as
`SAGUARO_IK2_VRAM_GB1` does GPU 1); GPU 1's share is the two-card split's, and a later card that gets none is left out (GPU 1
with none: GPU 0 alone, as with two cards). Where one card is of another kind than GPU 0, every card's room counts in
whole GiB, so the split does not move between starts. A token's
MoE goes to every card at once: each routes the input with its own table, runs the picks it holds and sends their rows
back; GPU 0's table marks all of them as held elsewhere, and a small map (which card holds which expert) lets each
card's rows fill only its own picks' places before the sum. Every row is still the token path's kernels' and the sum's
order one card's, so `--gpus 3` gives the greedy tokens of `--gpus 2` and of one card (cards of one kind). Drafting's
verify windows go to every card the same way. (Upstream's `SAGUARO_IK2_PEER_DIRECT_SIGNAL` per-card mail ring is
kept here as dead code and arms nothing: the engine never sets a card's mail, so the setting does nothing.) A long prompt
of Inkling 2 Small (the layer-major passes) is read on every card: GPU 0 runs its tier's experts, each other card the ones
it holds, and each expert in RAM goes to the card whose link and work would end the layer soonest (each link's speed with
all cards copying at once and an expert's time are measured at load); the other cards send each pick's row back and GPU 0
adds every expert's rows in index order, as one card does - the same bits as GPU 0 alone, so the same answers on 1, 2 and 3
cards (cards of one kind; a card of another kind leaves its share to GPU 0). `SAGUARO_IK2_PFX=0`: GPU 0 alone, as before;
`SAGUARO_IK2_PFX_LOG=1`: what each card ran a pass. Each other card keeps ~0.3 GB for it (a few dozen fewer experts there). Inkling 2
Mini's prompts are not layer-major passes and stay on GPU 0. Where the first card alone holds every expert it still runs
alone. `SAGUARO_IK2_PF_GPU1=1` and `SAGUARO_IK2_DRAFT_GPU=1` use GPU 1 only; `SAGUARO_IK2_EP=1` / `SAGUARO_IK2_TP=1` stay two-card modes. Not on AMD or
Windows yet (the same refusals as two cards).

**The split's misses on every card's link** (two cards or more, cards of one kind): the experts no card holds stay in
pinned RAM, and each of them now has one card that fetches it when a token picks it - GPU 0 or another card, over that
card's own PCIe link into its own small staging - and runs it there with the same kernels on the same bytes, so the
rows and the answers are the ones GPU 0 alone would give. At load each layer's experts in RAM are dealt out by the
profile's picks against every card's fetch time, measured with all cards copying at once (the host's own bus, memory and
sockets, nothing fixed in the engine); the staging comes out of a card's room only where the split leaves experts in RAM.
`SAGUARO_IK2_SPLIT_FETCH=0`: GPU 0 fetches them all, as before. Verify windows fetch on GPU 0 as before (prompts: the paragraph
above).
Where the experts are the plain kind (Inkling 2 Small's IQ types, not the NVFP4 tensor cores') every card fetches its
share of each such miss instead (`SAGUARO_IK2_PART`, on by default): the gate and up rows of its part of h and the down rows of
its part of the output, a third of the expert on three cards, all links at once; the parts of h are read across the
cards (peer access) and each card makes its down rows on the whole h, so every row is still the one GPU 0 would make.
Its slots are a part's size (three times as many in the same staging), and the token runs as one CUDA graph over the
cards (`SAGUARO_IK2_TWO_GRAPH=0`: one by one).
Lane parity on the split is the engine's choice, as on one card (`SAGUARO_IK2_LANE` unset; `0`: mode A, `1`: lane parity by
hand): at load it works out a token's expert time both ways from the PC's calibration and then from the links' and the
lane's times measured while every card copies (the lane shares the RAM's bandwidth with them), and takes lane parity
only where it is the faster (the `decode mode (the split)` line). Every card's rows are then the exact sums, GPU 0's
share of the misses goes to its bus or the CPU lane, and the answers are one card's lane-parity answers; where mode A
stays, the split's answers are mode A's as before. Drafting on the offload path keeps mode A.

**Long prompts on Turing and two cards (opt-in settings; the defaults and their answers are unchanged).** On an RTX 20 card the fused
prompt attention was off (it wants `cp.async` and more shared memory than a Turing SM has) and the prompt's attention ran through cuBLAS with the
whole logits matrix in memory, so a 100K prompt was attention-bound (79% of the time). `SAGUARO_IK2_FLASH_TURING=1` runs the Ampere flash kernel on sm_75
with a Turing layout (32-key tiles, K then V in one 19 KB tile, three blocks an SM; `SAGUARO_IK2_FLASH_TV=0`: 64-key tiles, one block an SM); FP16 cache
only (an FP8 cache keeps the old path). Same FP32 accumulation, a different order: most answers are the same tokens, some differ in their wording
after the first lines. `SAGUARO_IK2_PF_GPU1=1` (two-card split): the prompt's experts that GPU 0's tier lacks run on GPU 1, which holds them, instead of
streaming from RAM (`SAGUARO_IK2_PF_PEER=1`: the rows between the cards by peer copies when the pair has NVLink - checked at load both ways - else through
pinned host memory; `SAGUARO_IK2_PF_HOST=1` forces that). `--chunk 8192` reads prompts faster than the default 2048 on these cards (the experts' weights are
decoded once a chunk). `SAGUARO_IK2_DRAFT_GPU=1` runs the drafter on GPU 1 (frees GPU 0's expert tier of the drafter's VRAM). **A peer copy between two
RTX 2080 Ti on NVLink that is issued on the DESTINATION card's stream arrives partly wrong for sizes from about 256 KB to 3 MB (measured; one on the
SOURCE card's stream is right at every size, 47 GB/s), so the load-time test above, which issues them on the destination's stream, refuses peer copies there
and the engine stays on host staging; the settings above issue theirs on the source's stream.** `SAGUARO_IK2_PROF=1` prints a request's time by phase.
Measured on RTX 2080 Ti 22 GB cards (modded, turing-unlock active, 250 W, PCIe 3.0 x16 each; two NVLink links on the pair), Xeon E5-2699 v4,
52 GB RAM, driver 615.71, CUDA 13.4: unsloth's UD-Q4_K_XL (17.6 GB: the experts of layers 0-19 NVFP4, layers 20-23 and the dense weights Q8_0;
other quants not measured), 262,144 context, drafting off, greedy, one request, prompts of 3,887 / 33,707 / 115,237 tokens; the "no bridge"
row is the same cards with the peer copies switched off (`SAGUARO_IK2_PF_HOST=1 SAGUARO_IK2_HOST_STAGE=1`):

**AMD (HIP).** A HIP build has `saguaro-ik2` for every arch of its list (Linux; Windows: it builds there, not yet run with a graphics card). The kernels
written for `mma.sync` / `ldmatrix` / `cp.async` run through AMD versions that keep their fragment layouts; the prompt's
hot paths have kernels of their own on RDNA 3 / 3.5 / 4's matrix cores (`src/ik2/ik2_rdna.inc`): a layer's routed
experts in three launches straight from their blocks (`SAGUARO_IK2_RDNA_MOE=0`: off) and the fused attention in 24 KB of shared
memory (`SAGUARO_IK2_RDNA_FLASH=0`: off); the other FP16 GEMMs take hipBLASLt's kernel measured once per shape, kept in
Saguaro's `var/<GGUF name>-lt-picks.txt` (the server sets `SAGUARO_IK2_LT_STORE`; an older `lt-picks.txt` beside the
GGUF is copied there first; run by hand, the engine keeps them beside the GGUF). A token's and a verify window's IQ1_S,
IQ2_XXS and NVFP4 experts take row kernels of AMD's own (`src/ik2/ik2_rdna_iq.inc`: a wave's rows, a step's inputs read
once for them, a group's decoded values shared by its members; `SAGUARO_IK2_RDNA_IQ=0`: off, `SAGUARO_IK2_RDNA_NV=0`:
NVFP4 off) and the drafter's Q8_0 products a kernel of their own (`SAGUARO_IK2_DRAFT_Q8COLS=0`: q8_tile).
`tests/ik2_rdna_iq_test.cu` holds NVFP4 and Q8_0 to the generic kernels' bits; IQ1_S and IQ2_XXS have no generic case
on this tree (`row_dot`'s type switch ends in `decode_value`, which has no case for them either, so their generic rows
are zeros) - the test runs those on the AMD kernels and says so rather than comparing. Other expert types take the
scalar expert kernels (`SAGUARO_IK2_EXPERT_MMA=1`: the mma layout). Answers repeat on a GPU (every sum in a fixed order)
but are not CUDA's bits.
The engine refuses an AMD GPU older than RDNA 3 at its start; on an APU (Strix / Gorgon Halo) it counts the RAM the
system has available, less max(8 GiB, 10%), as the GPU's room. AMD keeps every expert in the GPU's memory where the
file fits, else it takes the offload path as on NVIDIA, from 12 GB (upstream v1.1.75; 16 GB checked here on an RX 9070 XT,
upstream ran a Radeon 8065S set as a 12 and a 16 GB card). Run on a Radeon 8065S (Ubuntu, ROCm 7.1).

**Defaults.** Thinking Machines' `generation_config.json`: temperature 1.0 (no top_p, no top_k: 1.0 and off).
Thinking is the template's `reasoning_effort`, a name or a number in [0.0, 0.99]: `none` 0.0, `minimal` 0.1, `low`
0.2, `medium` 0.7, `high` 0.9 (the template's default), `xhigh` and `max` 0.99.

**Files** (Apache 2.0, the model and unsloth's GGUF alike):

| File | Repository | sha256 |
|---|---|---|
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` (17.6 GB) | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | `e62d463c135ffe283df8d94b279a96ca145ac128b52ce854478613045bf4de15` |
| `mmproj-Inkling-2-Mini-BF16.gguf` (0.6 GB, pictures; unsloth's `mmproj-BF16.gguf` byte for byte, an existing copy is kept) | [peasantsmith/Inkling-2-Mini-Maya-GGUF](https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF) (`vision/`) | `2c165c78790e78a3f45a2d1e9e931083e52ee69d45ff2a0dc9c281fdf1a666e7` |
| `dspark-Inkling-2-Mini-Q8_0.gguf` (0.4 GB, the drafter as a GGUF, Q8_0: the setup fetches it on NVIDIA, not with `--drafting off`; unsloth's file byte for byte) | [peasantsmith/Inkling-2-Mini-Maya-GGUF](https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF) (`drafter/`) | `2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773` |
| `mtp.safetensors` (0.6 GB, the same drafter as published, BF16: the setup fetches it on AMD; thinkingmachines' file byte for byte) | [peasantsmith/Inkling-2-Mini-Maya-GGUF](https://huggingface.co/peasantsmith/Inkling-2-Mini-Maya-GGUF) (`drafter/`) | `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2` |

Outside the setup's path, the older two-GPU mode with a loop runs as expert parallel (`SAGUARO_IK2_EP=1`, its caches filled at the
start: checked on Windows, an RTX 5080 with an RTX 4060 Ti; refused where the copies between the cards would have to go
through host memory); the drafter is one GPU's.  Not done: the loop in the layer-major prompt passes (`SAGUARO_IK2_SUP`: off
for a looped model), a second card for the KV cache (a million tokens is 16 GiB of it), the drafter's own launches
as a graph (2-3 ms a step now).

## 9. Saguaro: Turing (sm_75), one and two Tesla T4s

`saguaro-ik2` is upstream's `maya-ik2` of v1.1.74 (Volta and Turing kernels of its own, per-architecture gates, the
offload path, two GPUs with the experts split, `--parallel`, KV streaming); sections 1-8 are upstream's text with our
names (`saguaro-ik2`, `SAGUARO_IK2_*`, `saguaro.py`). Our first port (of v1.1.72, which refused below sm_80: our own
sm_75 forms, a one-card expert cache, two cards by layers) is replaced by it. What is ours on top:

- the CPU lane's NVFP4 rows on AVX alone (`ik2_cpu.cpp`: a Xeon E5 v2 has no AVX2 / FMA), chosen at run time;
  upstream's exact lane (`ik2_lane.cpp`) picks its scalar form on such a CPU (correct, slower: lane parity stays off
  where it does not pay, as the engine measures);
- an expert tensor's row check by its own row length (`C` for gate / up, `F` for down), so 256-value types load on
  gate_up (our one-T4 quant's IQ3_XXS / IQ4_XS);
- saved conversations and rewind snapshots in the serve loop (`SAGUARO_IK2_SLOT_DIR`, `SAGUARO_IK2_KEEP`, ...);
  under `--parallel` each slot's conversation is saved to the folder before its slot is overwritten (unless the same
  conversation or another slot continues it) and when the engine ends - the files are read back at a start: a solo
  start restores them, and under `--parallel` a request that continues a saved conversation reads it back into its
  slot;
- the serve / Monitor wiring, the setup's layouts and this page's measurements;
- on AMD the ik2 sources build with `-ffp-contract=on` (clang's default `fast` fused `moe_combine_conv`'s sums unlike
  the window's kernels, so every window was a few 1e-3 off and drafting - the prompt lookup included - changed greedy
  answers); the drafter's BF16 products on a kernel of ours before sm_80 (cuBLAS's BF16 on a T4: 13 ms a draft);
  a Strata pack's drafter left out with a NOTE (its head is not FP16 / planar Q8_0; it used to stop the engine).

**Drafting defaults by layout** (Ken, 2026-11-23; with upstream v1.1.75's GGUF drafter, its one-launch exact window and
our switches; logs/saguaro/REPORT-ik2-draft-gain.md). Each is set only where the environment does not name it, so
`SAGUARO_IK2_<X>=0` / `=1` still decides:

| Layout | Drafting | Switches on by default | Measured (decode, 15-request mix) |
| --- | --- | --- | --- |
| T4, UD-Q4_K_XL dynamic cache | on | `BLOCK_EXACT=0` (rounding-level window), `DRAFT_GATE=0` + `DRAFT_BACKOFF`, `DRAFT_SNAP` + `DRAFT_SNAP_RINGS`, `BLOCK_SPLIT`, `DRAFT_HEAD_TILES` | +8.6 %; KL 5.3e-5 vs the one-token path, answers differ at near-ties |
| T4, one-T4 quant resident | on | exact window, `LOOKUP_MATCH`, `DRAFT_GATE=0` + `DRAFT_BACKOFF`, `DRAFT_SNAP` + `_RINGS`, `BLOCK_SPLIT`, `DRAFT_HEAD_TILES` | +4..+5 %, bit-identical |
| AMD, every expert resident (RX 9070 XT) | on | upstream's gate, `LOOKUP_MATCH`, `DRAFT_SNAP` | +11 %, bit-identical |
| AMD offload path | off (`SAGUARO_IK2_DRAFT_FORCE=2`: anyway) | - | -1..-12 % |
| Ampere and newer, Volta | as upstream (`--drafting auto`), `DRAFT_SNAP` | - | - |
| Pascal; two GPUs (split); `--tp`; `--parallel 2` | off | - | - |

The two "bit-identical" cells are the exact window's property: every window row is the one-token path's own arithmetic
at any width (the window check below; `SAGUARO_IK2_WINDOW_CHECK`). A window that is not exact - the rounding-level one
above, or another engine's verify window - can differ at near-ties with drafting on ([USING.md](USING.md)).

**Drafting on the T4s and the RX 9070 XT, before v1.1.75's drafting** (2026-11-22, exact window, the BF16 drafter). Greedy, six requests (code, prose, chat) of 400
tokens, drafting off / on interleaved; every on-run's answers bit-equal to off (window check: every row the one-token
path's to the bit, on the T4 and, with the build fix above, on the RX 9070 XT):

| Layout | off tok/s | on tok/s | drafts kept | a plain token | a window of 2 / 3 / 4 (incl. drafting) |
| --- | ---: | ---: | ---: | ---: | --- |
| T4, UD-Q4_K_XL offload (dynamic cache), the drafter | 40.9 | 37.6 (-8 %; code +1..-7 %, prose / chat -10 %) | 25-70 % | 25-26 ms | 41 / 50 / 60 ms (drafting 7.8 ms) |
| T4, one-T4 quant resident (32K / 8K) | 44.4 | 43.3 lookup only (-2 %) | - | 23 ms | 53 / 69 / 87 ms (lookup) |
| RX 9070 XT, one-T4 quant resident 16K, the drafter | 77.5 | 74.2 (-4 %; code2 +10 %) | 30-67 % | 12.9 ms | 22 / 29 / 33 ms (drafting 3 ms) |
| RX 9070 XT, UD-Q4_K_XL offload, the drafter | 71.5 | 66.6 (-7 %) | 25-70 % | 14.3 ms | 26 / 36 / 35 ms |

Why it does not pay here: the exact window computes each token's products with the one-token path's sums, so on a T4
it is compute-bound, not bandwidth-bound - nsys, UD offload: a window of 2 is 38 ms of GPU time (experts 23.3, dense
11.2, attention 2.7) against ~25 ms a token, a window of 4 58 ms; the experts of 2-4 tokens are mostly different ones
(8 of 128 each), so the window shares little but the dense weights. The drafter cannot sit beside the one-T4 quant on
one T4 (not even at 8K), nor beside SQ-15 on the RX 9070 XT at 32K; two GPUs have no drafting (the split's window is
not built). The drafter inside Strata's packs (`dspark.*`, 3 layers in S5_K / Q8_ROW) is the same model as
`mtp.safetensors` (3 layers, BF16): not read, it would only save the drafting's bytes, not the window.

**Inkling-2-Mini UD-Q4_K_XL's tensors**: experts of layers 0-19 NVFP4 (10.68 GiB), of layers 20-23 Q8_0 (4.03 GiB);
dense matrices Q8_0 (1.55 GiB, 0.47 of it the embedding, which stays on the host); norms, convs, routers and loop
gates F32 (0.14 GiB). 16.4 GiB in all - more than one T4's 15.6, so:

- **One T4**: the offload path - a tier of the most-used experts in VRAM (`SAGUARO_IK2_WARM`: Saguaro's profile,
  `data/expert-profile-ik2mini.bin`, which the setup writes), the others pinned in RAM and fetched by the GPU as tokens
  pick them; the cache stays on the card at 32,768. `SAGUARO_IK2_ROOM_MB` (1024 by default) is the offload path's
  room for prompts and staging. Drafting is off (Turing, and the offload path).
- **Two T4s**: the split - the first card on the offload path (dense weights, the K / V cache, every prompt, its tier),
  the second with the next experts: at 131,072 with the FP16 cache every expert is on the two cards
  (`tools/ik2_fit.py` `plan_two`). `--parallel` is not taken on two cards (the engine says so).
- **The one-T4 quant** (11.45 GiB of experts, lower quality - KL
  0.012 against UD-Q4_K_XL) keeps
  every expert resident on one T4 at 32,768 - the resident path, where `--parallel` runs.

**Check on the cards**: `tools/ik2/t4_check.sh --gpus 2,3` runs `ik2_kernels_test` (each kernel against a double
reference), then loads the model on one card and on two, asks a greedy question, reads a long prompt, and prints the
speeds and each card's VRAM. `ik2_cpu_test` (no GPU) holds the AVX rows to the format's definition; `ik2_off_test`
holds the offload path's lane to the GPU's bits.

**Configs**: `configs/Inkling-2-Mini-UD-Q4_K_XL.json` (two cards) and `configs/Inkling-2-Mini-UD-Q4_K_XL.1card.json`.
The tokenizer folder they name: `python tools/strata_tokenizer.py --gguf FILE --out <model folder> --chat-template
tools/ik2/chat_template.jinja --check`.

A 16 GB AMD card (an RX 9070 XT, gfx1201, ROCm 7.1), checked 2026-11-22: upstream's AMD path kept every expert
in VRAM (24 GB for UD-Q4_K_XL); here the offload path runs on AMD as on NVIDIA (it builds for HIP upstream; only its
gate was NVIDIA-only). UD-Q4_K_XL at 32K with the dynamic GPU cache: 71.2 / 65.2 / 60.5 tok/s at ~50 / 8K / 30K, an
8K read 1,668 tok/s (the fixed tier: 52.4 / 58.1 / 51.2); the one-T4 quant every expert resident (`--chunk 1024`, `SAGUARO_IK2_RESERVE_MB=1024`):
83.3 / 73.3 / 66.7 tok/s, 8K read 1,148 tok/s. Both: every serve check (chat, tools, stops, pictures, Monitor) and
the conversation check (set aside, resumed, saved, read back by a new engine) pass. `ik2_kernels_test` there: 349 ok,
1 FAIL (`moe_combine_conv` against `moe_combine_f32` + `conv4_res` to the bit - the fused kernel's sums round
differently under hipcc; upstream's kernels, not changed here). Not checked on AMD: drafting, two AMD GPUs, the CPU
lane (the decode chose no lane on a Zen 5).

## 10. Saguaro: served on the T4s (checked 2026-11-21 on the PREVIOUS engine, our v1.1.72 port), and what an install needs

`tools/ik2/serve_check.py --gpus 2` (one card) and `--gpus 2,3 --ctx 131072 --chunk 2048` (two) run the real engine
under `serve/server.py` and check: /health, a thinking chat, thinking off, the config's sampling (temperature 1.0)
against greedy, a streamed answer with its read progress, a tool call and its result turn (whole and streamed), a
stop while it writes and while it reads a 19.6K prompt, the web app's resumable stream, Anthropic's messages and
OpenAI's responses, pictures (a colour, a drawn scene, a photo, the photo again), and the Monitor's figures while an
answer runs. Results in `build-ik2/serve-check*/results.json`.

| UD-Q4_K_XL, FP16 cache (previous engine) | one T4, context 32,768 | two T4s, context 131,072 |
| --- | --- | --- |
| This engine (v1.1.74-based + PR #1118's GPU cache + Turing's fused prompt attention): every check passes; bench | 40.0 tok/s decode, 837 tok/s 8K read | 51.3 tok/s decode, 1102 tok/s 16K read |
| Start to /health | 8 s (16-18 s the first time: the encoder is measured) | 12 s (16 s) |
| VRAM after the load | 14.9 GiB | 14.9 GiB + 8.7 GiB |
| A short chat: first token / decode | 0.5-0.7 s / 36-38 tok/s | 0.35-0.45 s / 50 tok/s |
| An 11,900-token prompt: read / decode after it | 23.9 s (499 tok/s) / 32 tok/s | 14.2 s (841 tok/s) / 44 tok/s |
| Experts in VRAM | 2,487 of 3,072 slots (61% of a long answer's picks hit) | all |
| A new picture (640 x 480 photo, 240 tokens), before its prompt is read | 5.7 s on the CPU | 1.3 s on the second card |

**Pictures.** The encoder measures 1.29 GB on a T4 (4,096 image tokens; once, kept in `vision-memory.json` beside the
config). One card: the engine leaves ~1.0 GB free (`SAGUARO_IK2_ROOM_MB` 1024), so the encoder runs on the CPU (AVX
build: 2-6 s a new picture, none for one seen before). `SAGUARO_IK2_ROOM_MB=1536` puts it on the GPU (0.8-1.8 s) but
costs 115 expert slots and a resident layer visit: decode 9-11% slower on every answer - not worth it unless most
requests carry new pictures. Two cards: the server starts the encoder on the config's GPU with the most free
memory (the second: ~6.9 GiB free at a context of 131,072).

**Install by hand** (the setup does all of this itself; `<saguaro>` = the Saguaro folder, `<models>` = the models
folder):

1. The tokenizer folder beside the model (writes `<out>/tokenizer/`, 5 files; `--check` round-trips 16 strings):

       <saguaro>/.venv/bin/python tools/strata_tokenizer.py \
           --gguf <models>/Inkling-2-Mini-UD-Q4_K_XL/Inkling-2-Mini-UD-Q4_K_XL.gguf \
           --out <models>/Inkling-2-Mini-UD-Q4_K_XL --chat-template tools/ik2/chat_template.jinja --check

2. `build/saguaro-ik2`, the vision encoder (the config's `vision.exe`) and a config: `configs/Inkling-2-Mini-UD-Q4_K_XL.json`
   (two cards) or `.1card.json` (one) are the measured ones, with their paths relative to the Saguaro folder (the
   model in `models/`, its state in `var/`); edit them to your folders. The config's folder must be writable by the
   server's user (`vision-memory.json`).
3. Each config's `model_name` is the id the API serves; two profiles of one model need their own `model_name` and log
   file. `"SAGUARO_IK2_STATS": "1"` in a config's `env` gives the Monitor its VRAM hit.
4. Start it from the Saguaro folder: `.venv/bin/python serve/server.py --config <config> --port 8099`. Under a proxy
   that starts models on demand (llama-swap and the like), use the same command with the proxy's port and give it a
   stop timeout of about a minute: on QUIT the engine saves the open conversations to `SAGUARO_IK2_SLOT_DIR` first.
