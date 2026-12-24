# DESIGN-glimmer-shared.md — Q15: shared kernels vs models/glimmer (GL0.1)

Job GL0.1 (PLAN-gl0-1-fixtures), base rel-140b9. This note decides, per GL0 kernel row of ref/PLAN-glimmer.md
§4, whether the kernel is **shared** (src/kernels/ + a variant-table entry in tools/gen_kernel_registry.py) or
**models/glimmer only**, with the parameters the shared entry must take. GL0.3-GL0.10 follow it. Method: Glimmer's
numbers from PLAN-glimmer §3's tensor table and llama.cpp 3cf03257's src/models/muse-glimmer.cpp; Qwen3.8-27B's from
the header read r2 recorded in PLAN-glimmer §7 (the 27B's GGUF header itself sits under /opt/llm/models, outside
this worktree, so it was not read directly) plus src/models/qwen35.cpp. Rule (Q15): models/glimmer now;
models/dense/ only when Qwen4-27B or the next dense family ships.

## The two shapes

| Axis | Muse Glimmer 1.5 30B | Qwen3.8-27B |
|---|---|---|
| layers | dense 52: 39 local (SWA 2048, RoPE, FP16 K/V ring) + 13 global (NoPE, INT4 g32 K/V default / INT8 setting, to 1M) | 64 trunk + 1 MTP; gated delta-net 3 : 1 gated full attention (interval 4); 262K ctx |
| hidden / FFN | 6656 / 19,968 | 5120 / 17,408 |
| heads | 32 Q : 2 KV (16:1), head_dim 128 | 24 Q : 4 KV (6:1), head_dim 256 |
| attention extras | QK-norm (head 128); sigmoid output gate from a separate wqkv_gate on the pre-attn input; RoPE on the local layers only; sandwich post-norms eps 1e-8 (attn + ffn) | QK-norm (attn_q/k_norm, head 256); gate fused into the Q projection — one Q proj outputs query + gate, sigmoid × attn_out before o_proj (qwen35.cpp:265, 321-327), the same position; partial M-RoPE (64 of 256 dims, sections 11/11/10, theta 1e7) on the full-attn layers; GDN layers (wqkv/wqkv_gate/ssm_*, silu norm-gate) carry no attention K/V |
| weights / head | Q4_K published (Q4_K_M mixes, Q8_0, UD IQ*); head 6656×202,048, ×0.19612, tanh softcap 20 | Q8_0; softcap off |
| drafter | DFlash-2: 5 layers, block 16, hidden 3072→6656, Q4_K + BF16 conv/selector widened to FP16, non-causal, 5 taps | a DFlash2 pack exists (z-lab) — the generalised drafter may be shared once it ships |
| rows | multi-conversation: every kernel takes a rows dimension (PLAN §4) | same |

## Decisions per kernel row

| Row / kernel | Decision | Shared entry's parameters |
|---|---|---|
| GL0.4 embedding rows + weightless RMS-norm (Q4_K dequant host-side, norm fused into the first layer's input) | **shared** — both models: tok_embd + input norm | weight type (Q4_K/Q8_0/F32), vocab, eps, rows |
| GL0.4 fused [q, gate, k, v] GEMV/GEMM (the exact vec_dot_q4_K_q8_1 order; MMQ; dp4a sm_61; q8_sm60) | **shared** — 27B fuses the gate into the Q projection, Glimmer carries wqkv_gate separately from the same pre-attn input: one entry with per-output weight pointers covers both packings | (in, rows_q, rows_gate, rows_k, rows_v), weight type, rows |
| GL0.3a QK RMS-norm | **shared** — both have attn_q_norm/attn_k_norm | head_dim (128/256), eps |
| GL0.3a RoPE local-only / NoPE global | **models/glimmer** — Glimmer: NORMAL rope on the is_swa layers; 27B: partial M-RoPE, a different op that stays in the Qwen4/q36 path until a dense family needs it. The per-layer enable flag is a parameter of the attention entry, not a kernel of its own | — (the attention entry takes rope: {freq_base, n_rot, per-layer enable}) |
| GL0.3a/b SWA ring K/V (FP16, wrap 2064, decode split over 2 KV heads × 16 Q rows) | **models/glimmer** — 27B has no sliding window | ring size, heads, rows |
| GL0.3a/b global K/V store: split-K decode + prefill tiles | **shared over the store geometry, format per family** — the first reading puts "split-K decode over a K/V store at 128 and 256 head dims and any GQA ratio" in shared; the INT4 g32 quantise format (K after QK-norm, V after v_proj, scale/offset per 32) is Glimmer's trained default (Q3) and stays family-local until a second model trains it | head_dim (128/256), GQA ratio, K/V element format (FP16/INT8/INT4-g32), window, rows |
| GL0.3a sigmoid output gate, fused into o_proj's input quantisation | **shared** — same position in both | rows; gate packing (separate tensor vs fused Q half) is a detail of the GEMV entry |
| GL0.4 fused norm + residual + quantise | **shared** — parameterised (pre/post, eps pair, weight present, quantise target); Glimmer's sandwich (two post-norms eps 1e-8 + the embedding norm) is a parameter combination, the 27B's attn post-norm the same | eps, weight, quantise type (q8_1 / per-token INT8 / none), rows |
| GL0.4 SwiGLU FFN (MMQ SWIGLU_Q8 epilogue; CPU-slice rows) | **shared** — 27B: 5120→17,408, same SwiGLU | (in, ff), weight type, rows |
| GL0.4/GL0.10 activation quantise (q8_1 per 32 first; then per-token symmetric INT8, Q4) | **shared** — "the per-token INT8 activation path" is in the first reading's shared list | group (32 / per-row×256), rows; per-arch default chosen at G2 |
| GL0.5 head + scale + softcap epilogue, vocab TP split | **shared** — "the head + softcap epilogue (softcap off for the 27B)" | vocab rows (TP split), scale, softcap on/off + value |
| GL0.6 TP split + Comm (column q/gate/k/v + FFN up/gate, row o/down, 2 all-reduces a layer) | **shared** — "the TP split and Comm"; family-local PeerComm + HostBounce sit behind exec::Comm | split points, Comm interface, TP degree |
| GL0.7 DFlash-2 drafter generalised | **models/glimmer now** — the 27B's DFlash2 pack may make it shared later; written with its parameters anyway (hidden, block, taps, target_layers, weight type, conv/selector precision) so promotion is a move, not a rewrite | — |
| GL0.8 dense CPU slice (AVX1/AVX2/AVX-512 bit-identical) | **models/glimmer now**, built on the shared CPU lane-tier pattern (ds4_mx_kern.inc: one body, three ISAs); promotes with the second 16 GB-card family | — |
| GL0.9 tuning | not a kernel: per-family rows in the registry's tuning/*.toml class tree | — |

GL0.2 (loader/describe) and the GL1 runtime rows are not kernel decisions and are untouched here.

## Registry mechanics (what GL0.3-GL0.10 follow)

- A shared kernel lands in src/kernels/{cpu,cuda}/ with its parity test beside it (the glm_*_parity.cpp pattern);
  models/glimmer links it through its own target, never the reverse.
- Each variant declares the capabilities it needs in tools/gen_kernel_registry.py's variant table (the CFG-5
  vocabulary, never an exact-cc match); the engine picks per card class from tuning/*.toml; unknown capability =
  the portable kernel + one log line, never an abort (D-005, CFG-5).
- A family-only kernel stays behind models/glimmer's include path (the nemochonk_ref pattern) and is not registered
  until a second family needs it; promotion follows Q15's rule above.
- Every shared entry takes a rows dimension from day one (PLAN §4: dense weights are read once a step whatever the
  row count; ~16 rows on a T4, ESTIMATE).
- head_dim 128 (Glimmer) and 256 (27B) are the two values the shared attention / K/V-store / QK-norm entries are
  exact for; anything else falls back per the registry, never a new exact-cc variant.

## Not decided here (left to the jobs and the manager)

- The INT4 g32 K/V kernel's tile shape and the host-tier hand-off (GL0.3a/b, GL1.3).
- Whether the generalised DFlash-2 moves to src/kernels when the 27B drafter ships (GL0.7 writes it family-local).
- The per-arch activation default, q8_1 vs per-token INT8 — chosen at G2 (GL0.10).
- The card checks this job could not run (no GPU work, no paths outside the worktree): the CUDA sm_75 build and the
  gfx1201 HIP syntax check belong to the kernel jobs and the manager (GL0.1's REPORT lists them).