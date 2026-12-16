# Saguaro

Saguaro is a fork of [Project Maya](https://github.com/peasantsmith) (itself a fork of Strata), run on a 4 x Tesla T4 box:
GLM-5.3-Flash, DeepSeek-V4.1-Flash, Qwen3.8-Flash-Next (engines/qfn, from Strata), MiniMax-M3.1-Flash, Hy4-Flash and
Inkling 2 Mini (both engines from Project Maya v1.1.72) under one server.

Credits: Project Maya (Peasant Smith and the Project Maya contributors) and Strata (Niko1221 and the Strata contributors) -
their MIT License and copyright notices are kept unchanged in LICENSE and engines/qfn/LICENSE and apply to this code.
Model weights keep their own licenses (LICENSE.deepseek-v41, LICENSE.minimax-m31 - MiniMax Community License,
LICENSE.qwen-community-1.0, LICENSE.hy4-flash - Tencent Hy License; Inkling 2 Mini: Apache 2.0). Third-party pieces keep theirs (serve/web/fonts/OFL.txt, serve/web/LICENSE.lucide.txt, ...).

Strata packs (.strata): src/strata_fmt/ and tests/strata_ref.h port Strata v0.2.19's container reader, manifest
parser, S_K / SF4 / Q8_ROW decode arithmetic and Inkling name map (engine/src/artifact/strata_reader.cpp,
engine/src/inkling2/ink_json.h, ink_gguf_loader.h, engine/src/quant/sk_codecs.cpp; MIT License, Copyright (c) 2026
Strata contributors - https://github.com/Niko1221/Strata). Strata's packs on Hugging Face are Apache 2.0.

Verify-window graph variant (engines/qfn): the pipelined window's and the batch window's zero-doorbell verdict is
taken once at launch (refresh_ar's read of the host residency table) and served by the stored decision -
include/strata/core/window_graph.hpp, Verifier::pl_launch / service / batch_launch_rows / batch_serve /
batch_poll in src/core/verify.cpp, and window_graph_test - ported from Strata PR 9342 (the fix for the window
launching the wrong graph while a prompt borrows expert slots; MIT License, Copyright (c) the Strata contributors,
as above).

Sampler NaN / tiny temperature greedy normalization (engines/qfn): a request whose temperature is NaN or
subnormal - like <= 0 - is greedy at every decision site, not a uniform draw over top-k (inv_t = 0) or a
softmax of overflowed logits: include/strata/kernels/sampler.hpp's kSampleTempFloor and
sampler_greedy_request, read at the sampler's routing and its three inv_t guards (src/kernels/cuda/sampler.cu),
the serve path's per-request greedy flag (src/program/generate.cpp), the verifier's sampled decision
(src/core/verify.cpp), the MTP drafter's coupled gate (src/core/mtp.cpp) and the parity mirrors
(src/kernels/sampler_parity.cpp), pinned by sampler_parity's NaN/tiny-temperature fixture and
tests/core/sampler_greedy_temp_test - ported in idea from Strata PR #9485 (MIT License, Copyright (c) the Strata
contributors - https://github.com/Niko1221/Strata). The PR's diff was unreachable from this tree (an open PR;
the site list and the fix's framing came from the intake surveys' verification of it against this tree), so no
Strata code was copied - the floor, the helper and the call sites are this tree's own.

Strata #9295 (the Turing prompt path, engines/qfn): the prompt block scorer's per-call CTA range (scores_thread_br,
SAGUARO_SCORES_THREAD_BR - qsa_select.cu) and the prompt attention's Turing conflict-free probability layout (Smem2T's
p2 (even, odd) pairs and the rotated q.k partials - qsa_prompt_attn.cu) are ported from Strata (MIT License,
Copyright (c) 2026 Strata contributors - https://github.com/Niko1221/Strata); the same bits as the code they replace,
and qsa_scores_parity now covers the scorer's new small-context range.
gfx12 (RDNA4) defaults (engines/qfn): the --draft dflash2 window cap of 4 and draft-confidence default of 0.10 on
Linux RDNA4 (src/program/generate.cpp's dflash2 load block), and the arch_defaults table's SAGUARO_Q8_PACKED for
gfx1200 / gfx1201 (src/core/arch_defaults.cpp, pinned by arch_defaults_test): ported from Strata PR 9169 and PR
9165 (CyberZenSec; the +14.9..64.8% and +15..65% bit-exact decode measurements are theirs - MIT License,
Copyright (c) the Strata contributors, as above). PR 9165's four batch-stack rows (SAGUARO_CKPT_POOL /
SAGUARO_SLOT_CKPT_MOVE / SAGUARO_SLOT_COPY_DIRECT / SAGUARO_SLOT_COPY_BATCHSYNC) came out of the gfx12 defaults
again in 1.3.7 - as defaults they put an admission's checkpoint restore's commit-event wait beside the serve
thread's window captures on the verifier's stream, which HIP forbids and which ended the engine (the 12-13 mortar
crash; REPORT-gfx12-ckpt-capture.md); the switches stay opt-in, the same bytes move.

The QFN engine's --expert-cache auto slot cap (engines/qfn's include/strata/core/expert_cache.hpp's cap_auto_cache_slots, src/program/generate.cpp's auto-sizing branch, and expert_cache_cap_test) ports Strata #9449 (MIT License, Copyright (c) 2026 Strata contributors - https://github.com/Niko1221/Strata): the auto cache's slot count is now capped unconditionally at the model's n_layers * n_experts - one slot per (layer, expert) pair - and at a loaded profile's pair count when there is one (the tighter ceiling, #831's shape), so the no-profile path no longer sizes the cache for phantom slots the model has no expert to fill. Strata's 5090: the cache fell 23.67 -> 16.88 GiB and prefill gained up to +26.8% from the headroom. The cap is pure arithmetic in a host-only header (the residency_report.hpp pattern) that a CPU test pins; the per-layer caps and Metal's auto cap are untouched.

The QFN engine's ConversationCache::put (engines/qfn's include/strata/core/conversation_cache.hpp, pinned by the new conversation_cache_publication_test) publishes a parked conversation as one transaction, porting Strata #9486 (itself the port of upstream PR #5530, aktalascloud d2fb1b9e4c; MIT License, Copyright (c) 2026 Strata contributors - https://github.com/Niko1221/Strata): the serial goes into its deque first and every push is undone when a later allocation throws, the image moves into the entry only after the entry's own push succeeded (this tree's entries_ is a deque of shared_ptrs, so the move-assignment - which allocates nothing - stands in for upstream's move-into-push_back), and the serial counter advances only when all four deques are in. A bad_alloc used to leave the four parallel deques out of step with the image already moved, so a later lookup read the wrong conversation; now the cache and the caller's image are unchanged and a retry works. Same state as before on success - a fix, not a change; nothing to switch off.

SSD expert page cache (engines/qfn's FileExpertSource - engines/qfn/src/core/expert_source.cpp - the generate
engine's --ssd-expert-cache-mib / --ssd-expert-cache-headroom-mib / --drop-expert-pages, and the
file_expert_source_test's cache test): ported from Basalt (https://github.com/jesdga95/basalt, MIT License,
Copyright (c) 2026 Jesús Gulfo), PR 1781's bound on the file pages mapped experts keep - an LRU page budget for
the experts served from the file (madvise DONTNEED on their page-rounded ranges past the budget), a headroom
floor that checks MemAvailable less the cache's own pages, and the option to give the pages back to the file
cache on evictions and releases (POSIX_FADV_DONTNEED after the madvise); all three default off.

PolyStrata (BasinKV sparse KV offload, engines/qfn/src/basinkv/): basinkv.hpp / basinkv.cpp / basinkv.cu and their
tests port PolyStrata's src/poly/basinkv.hpp / .cpp / .cu, basinkv_host_test.cpp and basinkv_test.cu (the opt-in
SAGUARO_BASINKV* mode; MIT License, Copyright (c) the PolyStrata contributors -
https://github.com/simplexai-labs/PolyStrata). The port is itself a clean-room implementation informed by BasinKV
(Zellige AI, https://github.com/zellige-ai/basinkv, Apache-2.0) and the OasisKV lookahead-prefetch architecture
(Xiao, Cho, et al., arXiv:2608.08097, 2026). The same files name their source at the top of each.

PolyStrata (draft-head port, engines/qfn): src/kernels/cuda/mtp_head2.cu and
include/strata/kernels/mtp_head2.hpp carry PolyStrata's engine/src/poly/qwen4.cu q4_head2_* kernels (the 2-bit
MTP draft head, SAGUARO_MTP_HEAD2 - their STRATA_QWEN4_DRAFT_HEAD2=1, commit ef3f90eab), and
data/draft_vocab_qwen4.bin is their terminal/data/draft_vocab.bin (the curated 106K draft vocabulary of commit
9fb8d0ce0); MIT License, Copyright (c) the PolyStrata contributors -
https://github.com/simplexai-labs/PolyStrata. The kernel files name their source at the top.

The QFN engine's PcieAuto fast-link rule - SAGUARO_PCIE_FAST_LINK (engines/qfn/include/strata/core/pcie_fast_link.hpp,
engines/qfn/src/core/pcie_fast_link_test.cpp, and its generate.cpp wiring) - ports Strata PR #8859's
STRATA_PCIE_FAST_LINK (MIT License, Copyright (c) 2026 Strata contributors - https://github.com/Niko1221/Strata):
the opt-in shape, the measured-link gate (>= 20 GB/s, and >= 0.75 of the CPU pool's rate when PcieAuto refines)
and the jump to pcie_frac 1.0 are upstream's; the 0.60 ceiling, the 1.85 pool factor and the discrete gate's
reading are this tree's.

The fused MoE prompt experts' Q4_K / i-quant down projections on AMD gfx12 (engines/qfn, SAGUARO_PF_FUSED_IQD,
engines/qfn/src/prefill/moe_fused_iq.cu) re-implement the idea of Strata PRs #8795 and #8791 (Niko1221/Strata; MIT
License, Copyright (c) 2026 Strata contributors - https://github.com/Niko1221/Strata). Strata's Qwen4 engine is a
different codebase, so this is a re-implementation of the fused Q4_K-down / gfx12 int8-down path, not a patch.

The QFN engine's --batch slot VRAM reclaim and range guards - SAGUARO_BATCH_SLOT_RECLAIM, slot_drafter_rows and
fit_solo_windows (engines/qfn/include/strata/program/batch_groups.hpp, engines/qfn/src/program/batch_groups_test.cpp,
and their generate.cpp wiring) - port Strata PR 8765's --batch fixes (MIT License, Copyright (c) 2026 Strata
contributors - https://github.com/Niko1221/Strata): the reclaim's shape (the not-kept slot sessions' carves freed
so the expert cache holds them), the two range guards (the slot drafter's rows capped at the window; the requests'
own windows cut to the verifier's rows at serve start) and the error strings they guard are upstream's; this tree's
slot machinery is this tree's - the share_rope borrow that makes Strata's rope-table rebuild unnecessary, the absent
wide_read arm and --lookup-max-t flag the helpers' comments name, and the switch itself.

The opt-in CUDA device stack limit, `SAGUARO_CUDA_STACK_BYTES` (src/core/device.cu and
engines/qfn/src/core/device.cu), ports the idea of Strata PR 9092 + #8973 (Strata; MIT License, Copyright (c) 2026
Strata contributors - https://github.com/Niko1221/Strata): an opt-in `cudaDeviceSetLimit(cudaLimitStackSize)`
behind a switch, default off. An idea port, not a code port - no Strata code was read or copied; the switch, its
wiring and the measured stack-frame figures (docs/SETTINGS.md) are this tree's own.

Q5_0 expert dots (engines/qfn/src/kernels/cuda/iq_kernels.cu's vec_dot_q5_0_q8_1): ported from Basalt
(https://github.com/jesdga95/basalt, MIT License, Copyright (c) 2026 Jesus Gulfo), commit f8cefca6 "kernels: the
Q5_0 expert dot takes its -16 offset against the quantized activations": the constant -16 per-weight offset now
multiplies the sum of the quantized activations the codes meet (the dp4a chain's own sum, as Q5_1's min term does),
not the q8_1 block's float sum (ds.y), which misses the activations' rounding - SwiGLU outputs are not zero-mean, so
a Q5_0 expert down came out with about twice the error of every other down type.
Strata (DFlash2 speedups, engines/qfn): include/strata/spec/suffix_copy.hpp and the copy-ahead skip in
src/program/generate.cpp port Strata's 7afbfa4 (PR #9326, the lossless suffix copy-ahead DFlash2 skip), and
include/strata/spec/dflash2_vocab_band.hpp, df2_topk_band in src/kernels/cuda/dflash2.cu and the band path in
src/core/dflash2.cpp port Strata's 2824b77 (the dynamic restricted Qwen4 vocabulary band with its mid-vocab
fallback); the opt-in SAGUARO_DF2_FASTDRAFT mode. The two commits are the PR's FITQ-independent pair, ported
onto this tree's DFlash2 drafter (Strata is MIT; the credit above covers their code). The copy-ahead gate and
the band's algorithm are adapted from GPTware TensorFold (Copyright 2026 GPTware / TensorFold contributors,
Apache License 2.0); the ported files and their unit tests (src/spec/suffix_copy_test.cpp,
tests/core/dflash2_vocab_band_test.cpp) name their source at the top.

PolyStrata (batch slots that draft, engines/qfn): the Mac build's --batch slots draft MTP proposals
(metal/src/engine/window.cpp's per-slot groups and folds, src/core/mtp.cpp's per-slot draft K/V and its synchronous
draft round, src/core/verify.cpp's per-slot commit, src/program/generate.cpp's lifted gate) informed by PolyStrata
#578 (da1ce90a) and #651 (06b531c6), merged - MIT License, Copyright (c) the PolyStrata contributors -
https://github.com/simplexai-labs/PolyStrata. Their engine is a separate tree (engine/src/poly/) and touches no .metal
files; this is our window engine written against it, not a copy.

Qwen4-35B-A3B prompts are tokenized with Qwen's own chat encoder, serve/qwen4_encoding.py (encoding_qwen4.py from
Qwen/Qwen4-35B-A3B; Copyright Qwen, Apache License 2.0 - LICENSE.qwen4), kept unchanged but for its header.

Qwen4-35B-A3B's MTP graft, tools/qwen4_graft.py (the model step of --update, saguaro.py's graft_qwen4_models), ports
MTP/graft_mtp.py from unsloth/Qwen4-35B-A3B-GGUF (Unsloth; the repository's license, Apache License 2.0 -
https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF): the byte-range patch's logic (the GGUF header walk to the
blk.40 range, the ranged download, the two sha256 checks, the in-place patch and its read-back), adapted to this
project's catalog, tables and records.

Basalt: the suffix drafter's 8-gram index, dirty reset and incremental sync in src/spec/suffix_drafter.cpp and
include/maya/spec/suffix_drafter.hpp (with src/spec/suffix_drafter_test.cpp's unit tests) are ported from Basalt
(MIT License, Copyright (c) 2026 Jesús Gulfo - https://github.com/jesdga95/basalt, commits 97bf1f16, d7558e4e and
f790236b).

The drafter-launch skip (SAGUARO_SFX_SKIP, default off) ports Basalt PR #2403's shape - the window-room fill test
(SuffixDrafter::fill_tokens), the shared replaces_launch() predicate with its grammar gate, and the policy learning
from skipped rounds - from jesdga95/basalt (MIT License, Copyright (c) 2026 Jesús Gulfo, commits 269f5f2154,
c762ada1d3 and 0f76aa5c8a): engines/qfn's include/strata/spec/suffix_drafter.hpp, include/strata/program/
window_plan.hpp and src/program/generate.cpp's batch pump.  The same port for the DeepSeek-V4.1 engine
(SAGUARO_DS4_SFX_SKIP, default off) carries the two predicates into include/maya/spec/suffix_drafter.hpp (QFN's
grammar argument dropped - this tree has no grammar-carrying requests) and the round's skip into
src/ds4/ds4_sfx_skip.hpp and src/ds4/ds4_main.cpp's round(), over DS4's own DraftPolicy::trust.

PLE reader robustness (engines/qfn/src/ngram/ple_reader.cpp and its selftest): ported from Basalt
(https://github.com/jesdga95/basalt, MIT License, Copyright (c) 2026 Jesús Gulfo), commit ce7c648a's PLE reader
fixes - the row cache inserts with a single lookup, a row straddling two pages is planned as one slice per page so
its second page coalesces with the rows starting there and is read once, `open`'s table-size check is in difference
form and cannot wrap 64 bits, and the I/O worker naps until a fault-injected completion is due (no busy spin) and
unwinds in-flight tickets if the read wait ever ends early - and commit edd09ff3f's re-open hang fix (a re-open that
fails its size check no longer has close() drain slots it never issued; `max_inflight` is set only once every slot
is free and is reset at close; Strata PR #9493, open).

engines/qfn's draft policy carries two ports from jesdga95/basalt (MIT License, Copyright (c) 2026 Jesús Gulfo -
https://github.com/jesdga95/basalt): the calibrated draft-acceptance bins (draft_cum.hpp's a6052564, as the optional
SAGUARO_SPEC_CAL prior) and the cost-aware draft rule's survival estimate and log-odds blend (the DraftRule controller,
behind SAGUARO_SPEC_DRAFT_RULE), itself a port of NInfer's speculative controller (https://github.com/Neroued/ninfer,
Neroued and contributors, Apache-2.0).

Qwen4's fused hyper-connection read and its pending control-vector write follow basalt's decode write-gate exp
consistency fix (jesdga95/basalt 2bf7cb03, PR #1580 - the gate family built on the precise expf, matching the other
gate paths; MIT License, Copyright (c) 2026 Jesús Gulfo), behind the SAGUARO_GR_EXPF_GATES build option (default
off): engines/qfn's src/kernels/cuda/fused_gr.cu and src/kernels/cuda/cvec.cu.

PolyStrata (engines/qfn): the GPU NUMA affinity bind (`SAGUARO_NUMA_CARD`, off by default) ports PolyStrata's PR 607 -
their engine/src/poly/cpu_topology.hpp's GPU-node decision helpers and engine/src/poly/engine.cpp's stay_near GPU-node
half - into engines/qfn (include/strata/platform/gpu_numa.hpp, src/platform/numa_cpus.cpp's
numa_allowed_cpus_by_node, src/program/generate.cpp's bind block); MIT License, Copyright (c) the PolyStrata
contributors - https://github.com/simplexai-labs/PolyStrata. Their page-cache branch is not ported (this tree has no
stay_near's expert spans to sample). The files name their source at the top. Contributing branch:
saguaro/q1-port-numa-gpu-affinity.

The Turing int8 prompt path for Qwen4's IQ packs (engines/qfn/src/prefill/moe_fused_iq.cu, SAGUARO_PF_FUSED_SM75)
is an idea port of PolyStrata's commit 097a4628a (PR #340, "Turing int8 prompt products for Qwen4"): the codebook
formats' gate/up on the int8 tensor cores at 2 warps a row. PolyStrata is MIT (Copyright (c) 2026 Niko1221 and the
Strata contributors / VecSzn and the PolyStrata contributors - https://github.com/simplexai-labs/PolyStrata); the
kernels are this project's own - the source commit is not reachable from this tree, so no code was copied.

The loop guard's hesitation score (serve/loop_guard.py - hesitation_score, Hesitation, the HES_* constants,
SAGUARO_LOOP_GUARD_HESITATION) ports PolyStrata PR #674 ("serve: add opt-in reasoning_loop_recovery \"wrap\" mode")'s
short-prose-line detector: the last 16 non-empty lines of the reasoning, the short-prose lines (56 characters or
fewer, 9 words or fewer, fenced/indented code, JSON and list lines skipped by their regexes), the repeated-line and
distinct-word fractions and the 0.65 threshold are theirs; what fires on them - this tree's own close-thinking path,
no penalty, every 128 thinking tokens - is this tree's. PolyStrata is MIT (Copyright (c) the PolyStrata contributors
- https://github.com/simplexai-labs/PolyStrata); their PR is open and the port was made from its public diff.

Qwen4-35B-A3B's DFlash2 drafter (`--draft dflash2`) runs Strata's Dflash2Drafter and its CUDA kernels (MIT, credited above) on the RadixArk/Qwen4-35B-A3B-Dflash2 block-drafter checkpoint (Apache License 2.0 - https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2, revision e2d573467f835d61d460885e34eb2b0fdd52f187), packed from its config.json and model.safetensors into the DF2P v1 format the Flash-Next drafter reads.

DeepSeek's `--mmap-experts auto` part copy carries Project Maya's PR 1649 (router0mail;
https://github.com/mw00/project-maya; MIT License, Copyright (c) the Project Maya contributors): the decision rule
(`copy_part_auto`, `kAutoPartMin` in src/ds4/ds4_prompt_mem.hpp) and its test block (tests/ds4_prompt_mem_test.cpp)
are the PR's, and src/ds4/ds4_model.cu's `copy_experts` wiring (the budget, the start line and the flow's DMA of the
copies) adapts the PR's hunks to this tree - opt-in behind `SAGUARO_DS4_COPY_PART=1`, default off, where upstream's
is on with `--mmap-experts auto`.

GLM-5.3-Flash's prompts on Pascal: src/kernels/cuda/glm_batch.cu's register-tiled FP32 prompt attention
(mla_attn_f32t_kernel, SAGUARO_GLM_PREFILL_ATTN_TILED) and src/core/glm_prefill.cu's dense projections through MMQ
(SAGUARO_GLM_PASCAL_MMQ) port mw00/project-maya PRs #1653 and #1650 (autemetry-james; MIT - the Project Maya credit
above covers their code): the two kernels as proposed, the settings renamed SAGUARO_* and defaulted off until the
P40 A/B, and the PRs' glm-dsa-only clamp / FP16-guard calls dropped with the tree that has no glm-dsa prompt path.

Free RAM under cgroup limits - include/maya/platform/host_ram.hpp, tools/host_mem.py and the RAM readers rewired
onto them - re-implemented from the idea of Basalt PR 1670 (https://github.com/jesdga95/basalt, MIT License,
Copyright (c) 2026 Jesus Gulfo), commits 8a16349bb + f61c39009: every RAM reading a decision is sized from takes
min(MemAvailable, the room under this process's cgroup limits - v2 memory.max - memory.current, v1's equivalent),
so a container or a systemd slice with a limit sizes from the room it may use, not the host's figure (the class of
1.3.5's start OOM).  No Basalt code is copied; engines/qfn's strata::core::host_available_memory, already in this
tree, was the reference.

DeepSeek's exact-FP32 prompt-chunk all-reduce (src/ds4/ds4_kernels.cu: allreduce_dma_f32 and the
ar_sum_zc_kernel / ar_from_zc_kernel kernels, the ar_zc_blocks grid cap) ports Project Maya's PR
#1609 + #1610 (TheOfficialAmos; mw00/project-maya, MIT License - LICENSE): a tensor-parallel group's
prompt-chunk all-reduce summing the members' partials exactly, in FP32 and in member order, when
SAGUARO_DS4_AR_F16=0 (before, the setting reached the decode only and a prompt chunk's all-reduce
stayed FP16), and the opt-in SAGUARO_DS4_AR_ZC_BLOCKS cap on the zero-copy all-reduce kernels' grid
(the same bits at any value) - reimplemented for this tree's SAGUARO_ env-var names and the chunk's
F32-sized rows and sums.

A finite half range for the K/V cache - the int8/fp16 K/V writers and their readers across engines/qfn, the src/ tree,
hy4 and ling, and the shared q8_1_finite.hpp (q8_1_finite, q8_group_quant) they all run - re-implemented from the idea
of Basalt PR 1999 (https://github.com/jesdga95/basalt, MIT License, Copyright (c) 2026 Jesús Gulfo), an open PR at
head f305d2492e: every K/V writer holds its value and its int8 group's stored scale inside fp16's finite range and caps
the code so code * scale cannot round back to inf, and every reader of an int8 KV scale reads a scale already stored as
inf or NaN as 0, so a huge activation cannot poison attention (the class of a saved conversation that every later turn
restored and failed the same way).  No Basalt code is copied; the arithmetic is re-implemented as this tree's own -
engines/qfn's strata::kernels and include/maya/kernels q8_1_finite.hpp.

PolyStrata (serve): the held dead tool-markup block - the output parser's hold of a tool call written as markup it
cannot read (Qwen4's function tag without its '=', serve/frontend.py's OutputParser), so a real call in the same
reply drops it instead of the client rendering the dead XML beside a call it already made - re-implements the idea
of PolyStrata's PR 598, fix/tool-markup-beside-call (their ToolMarkupHold in terminal/serve); MIT License,
Copyright (c) the PolyStrata contributors - https://github.com/simplexai-labs/PolyStrata.  No code copied: their
hold is an event-level filter over their parser's events, ours the parser's own hold at its malformed-call path;
the file names its source in the comments.

Response validation resolves a schema's local `$ref`s (serve/response_schema.py's compile_schema, behind
SAGUARO_SCHEMA_REFS, default off), following Strata PR #9599 (open; MIT License, Copyright (c) 2026 Strata
contributors - https://github.com/Niko1221/Strata): the URI fragment is percent-decoded before the JSON Pointer
is split (RFC 6901) and array indices are followed as well as dictionary keys - their `_only_objects` pointer
walk, re-implemented here inside compile_schema's bounded walk with this tree's ValueError reporting (no code
copied); the `$ref`/`$defs`/`oneOf`/`allOf` keywords themselves ride behind the switch, this tree's
compile_schema having rejected them while frontend.may_be_string has always read them. References that are not
local, that cycle, or that select nothing still 400.

The Windows serve-shutdown fixes in serve/qfn_engine.py and serve/server.py (never closing a pipe a reader thread
still blocks on, waiting out a kill TerminateProcess refused on a child stuck in ExitProcess, and never starting a
second engine beside one that has not ended) port the idea of Project Basalt's fixes (jesdga95/basalt, commits
720f7f35c and c9b7991e5; MIT License, Copyright (c) 2026 Jesús Gulfo -
https://github.com/jesdga95/basalt): the shapes were re-implemented for this tree's drivers, no code copied.
A layer split's later cards price their post-cache workspace as its own line and refuse at start when it leaves no
room for a single expert slot (engines/qfn's src/program/generate.cpp, SAGUARO_SPLIT_POSTCACHE_MIB), following
Basalt's StagePostCache split-budget work (jesdga95/basalt dd152e485 / d1ce85075 - the later stages' post-cache
allocations priced from exact sizing instead of filling the card to the reserve and failing after model load;
MIT License, Copyright (c) 2026 Jesús Gulfo).

The chunked GDN prompt recurrence (engines/qfn's src/prefill/gdn_chunk.cu) returns its failure - a workspace
allocation or a refused launch - to the caller, which falls back to the plain recurrence, instead of exiting the
process on a layer split's per-request stage threads, following Basalt's error-exit class (jesdga95/basalt
a5b22d996 - the prompt path's exits become error returns so the server reports the failed request and keeps
serving; MIT License, Copyright (c) 2026 Jesús Gulfo).

The server's start names the Python package the model's tokenizer could not import (serve/server.py's load, the
failed page and the /health error carry "the model's tokenizer needs a Python package this start lacks
(No module named 'regex'); install it - for a missing 'regex': pip install regex"), following Basalt's
tokenizer-package check (jesdga95/basalt 5c135698f - the tokenizer's packages fail the model's checks, not the
first request; MIT License, Copyright (c) 2026 Jesús Gulfo).

Qwen3.8-Flash-Next's DFlash2 and DMTP drafters load on SAGUARO_PRIMARY_DEVICE, not device 0
(engines/qfn's src/program/generate.cpp), following Strata PR #9240 (Stickman803 - on a host whose primary is
not device 0 the drafter would otherwise read the verifier's taps across devices, an access violation right
after the first verify window; MIT License, Copyright (c) the Strata contributors -
https://github.com/Niko1221/Strata).
engines/qfn's three bitwise kernel speed-ups port shapes from Basalt (jesdga95/basalt, MIT License, Copyright
(c) 2026 Jesús Gulfo - https://github.com/jesdga95/basalt): the native router's pick loop
(src/kernels/cuda/native_router.cu, with include/strata/kernels/native_router_pick.hpp) sorts each lane's experts
once and pops the winner (c6dc00aa6's shape), its argmax running as two integer reductions instead of a float
butterfly (e93ed1a79's); the prompt attention's shared-memory scores table is transposed
(src/kernels/cuda/qsa_prompt_attn.cu, 63b10c087's layout); and the q4_0 prompt-attention gather loads aligned uint4
windows through the register pipeline instead of 2-byte chains (the same file, with
include/strata/kernels/q4_win.hpp; af804272d's shape).  The upstream commits are not reachable from this tree, so no
upstream code was read or copied - the kernels are this project's own, re-implemented from the intake survey's
descriptions (REPORT-up-basalt-1211.md's Top 10 #7-#9).

The 12-11 wave ports from Project Maya itself (mw00/project-maya - the project this fork is built on; MIT License,
copyright notices kept unchanged in LICENSE, credited above): the DS4 GGUF-family CPU-lane flow (69a21668aa, with
4a7b9d504e's longest-jobs-first half and f4dfb09448's look-ahead order fix; src/ds4/ds4_model.cu), the DS4
lane-calibration and watchdog fixes (fce044666b's #1580 and 3164a6db2b's #1561; src/ds4/), the #1318 where()
handshake diagnostics (2b59fc5825, 33f781d4c8, 6dc7b29d4e), the loop-guard memo (1c6718767f's #1142;
serve/loop_guard.py), the answer-room reserve (bf6d03395f; serve/server.py), the GLM sleep-backoff event waits
(open PR #1667's 1f103646ca, sleep-backoff half; src/core/glm_fast_state.hpp, src/core/glm_window.cu) and the Ling
one-pass top-k (e0f2f25154's #1521; src/ling/ling_main.cu).

The multi-GPU lane-serialization fix - hy4::Lane::parallel_for's call mutex, Ling's atomic fetch/admit
counters and last_kernel_, and the per-GPU s_xfer stream for the pipelined prefill's cross-GPU host-bounce
copies (src/hy4/hy4_lane.cpp, src/ling/ling_model.hpp/.cu, tests/hy4_lane_concurrent_test.cpp) - ports Project
Maya's commit ac58f5ce41 (Peasant Smith; mw00/project-maya - the project this fork is built on; MIT License,
credited above), merged to Maya main in-window: with 2+ GPUs' stage_worker threads running one pipelined
prefill over unpinned host/SSD experts, the callers used to enter the lane's parallel_for at once and race
its single job slot - one caller clearing p->f while another's workers dereferenced it (a SIGSEGV).  The port
keeps upstream's shapes; this tree's adaptations are the (!o_.tp || l.dev_idx == 0) guard on the fault
message's last-kernel name (our writes keep it, upstream's lack it) and the <algorithm> include the
concurrent test's std::fill needs.

Turing fused prompt experts (engines/qfn/src/prefill/moe_fused_iq.cu): the sm_75 fused prompt-expert kernels - the
Turing format set and pair check (kT75Formats, t75_setup, t75_pair_ok, t75_ww), the PR 9285 down-projection kernels
(IQ3_S, IQ4_XS, Q4_K, Q5_K, Q6_K) and the PR 9283 W8 warp-specialized form (behind SAGUARO_PF_FUSED_W8) - are ported
from Strata's src/prefill/moe_fused_iq.cu (MIT License, Copyright (c) 2026 Strata contributors -
https://github.com/Niko1221/Strata, PRs #9285 and #9283). The port is itself a clean-room implementation informed by
Strata's kernels; the source and the PRs are named in the port's commits (the file's inline comments mark the 9285 parts).

The expert cache's elastic-shrink residency fix - engines/qfn's ExpertCache::shrink retiring the residency entries of
the tail it unmapped (src/core/expert_cache.cpp), admit bounded by the live slot count (the per-layer range clamped and
the shared counter against it), device_slot / slot_tail null past the live end (the .cpp and include/strata/core/
expert_cache.hpp), and the prompt path's per-expert blob pointer failing with a named error instead of reading through
a dead slot (src/prefill/prefill.cpp's three resident-expert reads; tests/core/expert_cache_segmented_test.cpp's new
checks) - ports the shape of Basalt's open PR #2373, fixing their issue #1942 (https://github.com/jesdga95/basalt, MIT
License, Copyright (c) 2026 Jesús Gulfo): a prompt read right after an elastic-KV shrink hit a stale residency entry
and read a slot the driver no longer maps (their access violation; our trigger is the --vram-elastic VRAM command).
The PR's diff was read (gh, into scratch/) and its three parts re-implemented against this tree's tables (the cache's
residency_ beside the engine's own host_res); no Basalt code is copied.

The engine-log folder's recreation at start/restart - the parent mkdir before each of the engine log's opens
(serve/server.py's Engine.__init__ and the two vision-log opens at the starts, serve/qfn_engine.py's driver log) -
ports the shape of Basalt's commit 7731f3b1 (their issue #2334; https://github.com/jesdga95/basalt, MIT License,
Copyright (c) 2026 Jesús Gulfo): open() creates the file, not its folder, and their restart() re-entered __init__
with the stored spawn args, so a deleted log folder wedged every restart until an operator recreated it.  The
per-open mkdir and the test (serve/test_restart_recovery.py's DeletedLogFolderRestart) are this tree's own; no
Basalt code is copied.

The implicit Release default - cmake/default_build_type.cmake, run as a top-level include (appended to
CMAKE_PROJECT_TOP_LEVEL_INCLUDES before project(), removed after; the post-project() default deleted from
CMakeLists.txt) - ports Basalt's commit 68317419 (their issue #2312; https://github.com/jesdga95/basalt, MIT
License, Copyright (c) 2026 Jesús Gulfo), carried nearly as-is: the variable prefix and the comments are adapted,
the logic is Basalt's.  CMake 4.x with MSVC initializes the build type to Debug before project() runs, so a default
set after project() never fired there.

The CUDA toolkit-root default - the four lines before find_package(CUDAToolkit) in CMakeLists.txt and
engines/qfn/CMakeLists.txt, setting CUDAToolkit_ROOT to CMAKE_CUDA_COMPILER_TOOLKIT_ROOT when neither the variable
nor the environment sets it - ports Basalt's commit fb5aba0a (their issue #2280; https://github.com/jesdga95/basalt,
MIT License, Copyright (c) 2026 Jesús Gulfo) nearly as-is: the comments are this tree's, the block is theirs.
Without it, FindCUDAToolkit can resolve cudart/cuBLAS from a distribution package's library root beside a newer
nvcc, and the engine silently runs against the older cuBLAS - about half the prefill throughput in upstream's
measurement (their issue #2280's body).

Qwen3.8-Flash-Next's MTP drafter's two speed knobs as run-config keys - serve/models.py's QFN_KEYS carrying
"mtp_q4" (the engine's --mtp-q4: the draft layer's projections and/or draft head as 4-bit copies) and
"spec_min_p" (the engine's --spec-min-p: the draft's confidence floor) - port Strata PR #9404's idea
(MIT License, Copyright (c) 2026 Strata contributors - https://github.com/Niko1221/Strata). The engine flags
are this tree's own; upstream's hardcoded 0.5 min-p default is not imported (an empty key falls back to the
engine's 0.0), and the T4 / P40 card A/B decides any default before it moves.

The engine key's logit-bias serialization - the `logit_bias=` fragment the GEN line carries, at both key sites
(serve/server.py's StrataEngine.sampling_keys bias_key and serve/logit_bias.py's engine_key, its cached copy
included) - prints nine significant digits (`.9g`) instead of the default `:g` - ports Basalt's commit 0f7ddf52
(their PR #2439, fixing their issue #2438; https://github.com/jesdga95/basalt, MIT License, Copyright (c) 2026
Jesús Gulfo), the one-token format change carried nearly as-is.  The default six digits round -99.99999 to -100,
which the engine (as ours does - engines/qfn's logit_bias.hpp maps -100 to -inf) treats as a hard exclusion, so a
client's heavy suppression silently became a token ban; an explicit -100 still prints -100 and still bans.  Our
tree carries a second key site that upstream's single-file fix does not have (the cached engine_key); the test
pins both sites' agreement (serve/test_server.py's test_logit_bias_key_nine_digits).

The IQ kernels' register byte/halfword extraction - engines/qfn's include/strata/kernels/packed_byte.hpp, and the
shift-and-mask reads that replace the byte/halfword pointer casts on the get_int_b2 results across
engines/qfn's src/kernels/cuda/iq_kernels.cu (all 28 sites, the two IQ1_S paths included), src/prefill/moe_mmq.cu's
strata_q2_kernel and src/kernels/cuda/s2_expert_grouped.cu's chunk_dot - port Basalt's commit ed2dc00b (their PR
#2392; https://github.com/jesdga95/basalt, MIT License, Copyright (c) 2026 Jesús Gulfo).  CUDA 13.2's cicc
miscompiles (const uint8_t *) &qs_packed after get_int_b2 - cvt.u32.u16 without the & 0xFF on the even bytes - so
a table index built from the cast's bytes reaches past the table, and on the affected cards every batched prefill
of 56+ tokens turns to gibberish.  The helper header is theirs as-is, minus pack_scale_min which no site here
uses; the call sites' shift-and-mask reads are the same bits, keep the values in registers (the casts forced
spills), and were +22.1% on their IQ1_S MMQ prefill (293 -> 240 us, RTX 5060 Ti, CUDA 13.2).

Names kept for compatibility: MAYA_* / STRATA_* settings, the engines' file names, session formats and version strings.

An agent's re-rendered reply (serve/qfn_engine.py's TurnReuse, serve/server.py's prepare): the serve-side
re-injection of the engine's own tokens for the last assistant turn, so a client that sends the conversation back
with the answer re-written does not make the whole prompt be read again.  Ported in idea from Strata's PR 9262 and
the stacked PR 9363 (https://github.com/Niko1221/Strata, MIT License, Copyright (c) 2026 the Strata contributors);
the code here is our own, and the exactness rule (a mismatch beyond that turn falls back to the client's own
prompt) is ours.

The pipelined session-file save (engines/qfn): FileSink in src/core/conversation_file.cpp ping-pongs two 16 MiB
write buffers with a lazily started writer thread - while the writer drains block N to the OS, the producer copies
block N+1 out of the K/V sources - with the synchronous drain kept as the fallback when the writer thread cannot
start, and the save RAM preflight reserving the two buffers.  The byte stream is unchanged (the blocks go down in
the same fixed order; the golden format test passes untouched) and the progress reports stay on the caller's
thread, following real movement.  Ported from Strata PR 4411 (https://github.com/Niko1221/Strata, MIT License,
Copyright (c) 2026 the Strata contributors, as above), adapted to this tree's FileSink: its cancelled hook is
checked on the producer's thread at every block boundary, where the serialized drain() checked it.

Strata #9539's combine half (the zero-copy combine, engines/qfn): combine_topk_vec4_hits' hit-row read - a hit
row's part is 0.0f + hit and parts4 is never read for it (src/kernels/cuda/native_moe.cu) - and the verify
window's SAGUARO_ZERO_COPY_COMBINE (their STRATA_ZERO_COPY_COMBINE; src/core/verify.cpp's zc_here: the combine
reads the CPU's missed rows from the pinned m_ymiss_ in place, the window's copy launch and the parts_out
round-trips are dropped) port the combine half of Strata PR 9539 (https://github.com/Niko1221/Strata, MIT
License, Copyright (c) the Strata contributors); their DMA half (STRATA_ADAPT_FETCH_DMA) is N/A - this tree has
no ADAPT_FETCH.  The kernel's hit-row form is bitwise what the zeroed row plus moe_hit_add's add gave, and the
0-ULP and +1.9-6.2% decode measurements on VRAM-constrained cards are theirs (r17-confirm-ab.log, their PR).
The serve frontend's tool-call argument repair (serve/frontend.py's repair_arguments and the streamed view's
per-parameter hold that makes the streamed call the one the final event carries; serve/server.py's repaired line)
ports Strata PR #6315 (open; MIT License, Copyright (c) 2026 Strata contributors -
https://github.com/Niko1221/Strata)'s fix for #6285: a tool call written in a shape its tool's declared schema does
not settle - a parameter named without its plural `s` (`command` for a declared `commands`), the call's parameters
inside an undeclared `arguments` envelope (an object, plain text, a list, or JSON text within it), or an array of
strings written as an array of objects - is read as the call the model meant, each only when the schema settles one
reading; anything unsettled stays as written, and a call the schema already settles is untouched.  Their measured
loss (the two agentic runs of #6285): 7 refusals in 270 tool calls and 9 in 330.  Adapted for this tree: the
envelope's string values for declared non-string parameters read as JSON when they parse (this tree's parse
vocabulary), not through their coerce_value (#5493's lenient-JSON machinery, not ported); the type reader covers the
top-level `type`, not the anyOf / oneOf branches (#2371's machinery - an anyOf-declared parameter is left as
written); the streamed hold is per-parameter at value completion, where their #5493 holds every non-string parameter
until the call closes (this tree's streamed shape differs - its clients assemble a call from the tool_args deltas
and drop the final event); the log line is #4427's shape under this tree's prefix.
The /slots save|restore HTTP surface - serve/server.py's POST /slots/<id>?action=save|restore {"filename": NAME}
behind --slot-save-path / "slot_save_path" (off by default), and serve/test_slot_files.py - ports the server half of
Strata's open PR #9483 (MIT License, Copyright (c) 2026 Strata contributors -
https://github.com/Niko1221/Strata): the llama-server-compatible API shape (the filename in the body, the id_slot /
n_saved / n_written / timings answer, the SERR kinds' status codes with the published flag), the 501s for an engine
without session files or running parallel requests, and the wait-then-503 for a busy engine.  Their engine half is
not ported: this tree has no strata-q4-lite - the Qwen4 engine (engines/qfn) already writes its own session files
(SAVE / RESTORE, driven here by serve/qfn_engine.py's session_file) and refuses them with --batch, so the parallel
half (/slots/N, /slots/auto into a named slot, BSAVE / BRESTORE) waits on that engine work.

Pinned-arena prefault (engines/qfn): SAGUARO_ARENA_PREFAULT / SAGUARO_ARENA_PREFAULT_THREADS - a fresh expert
arena of 8 GiB or more is populated by touching its pages from several threads before the serial lock (mlock /
VirtualLock) walks it: include/strata/platform/memory.hpp's prefault_writable and src/platform/memory.cpp's
implementation, wired into the arena's serial-lock paths in src/core/pinned.cu (the UMA working-set lock, the
sliced and refused-registration fallbacks, the pin-by-need holes; register_now's `fresh` flag keeps the
fill-then-register path - whose pages the readers already hold - out of it), pinned by platform_memory_test -
ported in idea from ikawrakow/ik_llama.cpp PR #3096 (commit 3fb19c50e710; ik_llama.cpp is a llama.cpp fork -
MIT License, Copyright (c) the ggml authors, https://github.com/ggml-org/llama.cpp): upstream measured a single
MADV_POPULATE_WRITE-style populate serialising at ~40 GB/s whatever the thread count against ~120 GB/s for
pages touched from several (387 GiB: 10.7 s -> 3.4 s).  No upstream code was copied - the helper, the switch
and the wiring are this tree's, and the switch is opt-in (default off): this tree's default load path already
faults the arena's pages in through the parallel load readers, so the switch is for the serial-lock paths.
The same PR's second half - 8-thread interleaved 64 MiB O_DIRECT split reads of tensors >= 16 GiB - has no
counterpart to port: this tree's expert loader reads no single range that large (the bulk loads run per layer,
per expert and per NUMA node on several threads, and the 26.8 GiB PLE table is read row by row through
platform::DirectFile's O_DIRECT pool), so neither half was taken (REPORT-faster-cold-load.md).

POST /v1/cache/clear - serve/server.py's cache-clear endpoint (Service.clear_conversation_cache, behind
SAGUARO_CACHE_CLEAR_API, default off) and serve/test_cache_clear.py - follows the idea of Basalt PR #2576
(merged; jesdga95/basalt, MIT License, Copyright (c) 2026 Jesús Gulfo - https://github.com/jesdga95/basalt):
an HTTP route that empties the conversation cache's tiers while the engine runs, an ops lever for the
long-running serve instead of a restart.  No Basalt code is copied; the shape is re-implemented for this
tree's own cache - the server's Conversations rows and client-session records (their LRU table and registry),
with the engine's own tiers (the slots' K/V, the session folder) left to the engine's idle policy and folder
cap, which no server wire command forces, and reported back (engine_held) rather than claimed.  Their endpoint
empties the engine's RAM and disk tiers in one call; ours empties what this server owns and says what it does
not, since this tree splits the cache across the server and the engine the way the Context panel already does.

The sm_61 grouped expert kernel for Qwen4 (engines/qfn) - SAGUARO_SM61_EXPERT_GRP, on by default on sm_61 since
1.3.10 (the sm_61 defaults table; =0 drops it): the issue #16 reporter's patch, ported as proposed.
engines/qfn/src/kernels/cuda/sm61_expert_grp.cuh's sm61_grp_kernel stages 16 (gate/up) or 32 (down) rows of an
expert into shared memory with 16-byte loads and dp4a's 16 weights of one scale group at a time against the staged
q8_1 activations, for the Q4_K / Q5_K / Q6_K / Q8_0 gate/up and downs at Qwen4's 2048x512, the activation sums
Q6_K's -32 offset and Q4_K / Q5_K's mins need computed once per token at staging (Q8_0 needs neither: one scale per
32 weights, no activation sums).  The same terms as row_dot's in another summation order - not token-identical - so
the switch is sm_61-gated and, since 1.3.10, on by default there (the sm_61 defaults table; =0 drops it), and the
reporter's measured effect (2x P40, UD-Q6_K: +14..+27 % decode, +2..+5 % reads, a tie on 932 checkable questions)
is theirs until our P40 re-measurement.  The port adds what the plan names and the proposal flagged as unchecked: the
alignment check (down_off declines at launch - the current kernel takes the fall-through - and each group's base is
checked in the kernel with a byte-at-a-time copy, the bases arriving in device-side plan arrays no caller keeps a
host copy of; every placement this tree has rounds expert slots to 256 bytes, so that copy is insurance, never the
fast path), the compute-capability gate, the Q4_K instantiation (the proposal's Q5_K branch without the fifth bit,
so UD-Q4_K_XL's 24 Q4_K gate/up layers join its 17 Q5_K ones), and the start-up line naming the switch when it is
read on.  The reporter's second patch version (issue #16, comment 2) adds a Q4_K - instruction for instruction this
port's substitution-derived instance, its only differing line the weaker static_assert - and a Q8_0 kernel (34-byte
blocks read with funnel shifts, one scale per 32 weights), ported with the 64-bit shift form instead of the
CUDA-only __funnelshift_r (the HIP build compiles this source), the same alignment check and fallback; their v2
measurement (2x P40: UD-Q4_K_XL decode +15..+24 %, Q8_0 +22..+46 %, reads flat, 1834 vs 1830 right of 1860 on the
620-question set) is theirs until our re-measurement likewise.  The issue carries no handle and no license
statement (its own note: the proposal was written by an LLM, Claude Opus 5.5); the parity test is
sm61_expert_grp_parity, and REPORT-port-sm61-expert-grp.md and REPORT-port-sm61-expert-grp-v2.md record what was
taken from whom and what was added.
