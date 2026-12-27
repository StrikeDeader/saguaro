# Saguaro on Apple Silicon (Metal)

Back to the [README](../README.md).

On a Mac the setup asks which model: GLM-5.3-Flash, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Inkling 2 Mini or Muse Glimmer
1.5 30B. On a Mac of
64 GB or less it offers Qwen4-35B-A3B and marks how each runs beside other apps (Qwen4 and Inkling well; Flash-Next and
GLM slow there, best on a Mac left to them), then asks how much of the RAM Saguaro may use (below).

GLM-5.3-Flash runs on a Mac with Apple Silicon, on its GPU through Metal, with the same dashboard and the same
OpenAI- and Anthropic-compatible API as on Linux and Windows (streamed answers, tool calls, thinking levels). It reads
pictures (`vision-glm`, the image encoder, runs on the GPU too), and it drafts
with the model's MTP block or the DFlash2 drafter (`--draft dflash2`) when that is faster on the Mac. One conversation at a time;
its context menu stops at 131072, the length this engine is measured to (the CUDA / HIP one goes to 1M). The setup
offers no model beyond the ones below: DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash, Hy4-Flash, Ling-3.2-air,
ERNIE-5.5-Flash and NemoChonk are set up on NVIDIA / AMD only for now, and picking one stops the setup with that
reason.

Muse Glimmer 1.5 30B runs on the Mac on the model host (`saguaro-model`, the root CMake with
`MAYA_KERNELS_METAL=ON` in `build-metal`), from the catalog's published packs - the default INT4 Q4_K with its
DFlash-2 drafter, `./saguaro.sh --setup --model glimmer`. One conversation at a time; the context menu stops at
262144, the length measured on an M2 Max with 32 GB, where the model + drafter used about 19 GiB of the Mac's memory,
also with the 256K chat full, wrote code at 44 and prose at 19 tokens/s on 500-660-token prompts (54 on one short code answer) and read prompts at
109-112 tokens/s. A Mac with less memory is warned
and asked, never refused; pictures are not offered on a Mac yet. Its figures are on [its page](models/glimmer.md).

Qwen3.8-Flash-Next runs on the Mac too, on `saguaro-qfn`'s Metal engine (`engines/qfn/metal`): the setup offers its
two streaming quants (`gsq-iq3_s`, `ud-q4_k_xl` - the other three of them are NVIDIA / AMD only), with no picture tower
and no draft layer there yet; its Mac figures are on [SPEEDS.md](SPEEDS.md). **Context:** the menu goes from 16384 up to
262144, the trained context.
The NVIDIA / AMD configs reach 1M past it with elastic YaRN (plain RoPE while a conversation stays under 262K, the
YaRN table above it), but the Metal decode window rotates with its own plain RoPE table and the per-conversation
YaRN switch is NVIDIA / AMD only, so the Mac menu stops at the trained context until the Metal engine has them. The
window's K/V is backed lazily as a conversation grows, so a longer context costs only what a conversation reads.

<a id="qwen4"></a>Qwen4-35B-A3B runs on the Mac on QFN's Metal engine (`engines/qfn/metal`), the same `saguaro-qfn`
(in `build-metal/qfn`) that runs Qwen3.8-Flash-Next: one engine for both models, which reads the model's sizes from the
GGUF at load. It runs over QFN's pack of the first shard. When every expert fits in Metal's share of the memory they
stay resident (`SAGUARO_METAL_STREAM=0`); otherwise - or when shard 1 is bigger than one Metal buffer, UD-Q4_K_XL on
32 GB - the experts are streamed from the SSD into an arena of what Metal's share leaves (`SAGUARO_METAL_STREAM=1`,
`SAGUARO_METAL_ARENA_GB`), which learns the Mac's routing into the model's expert profile. The arena needs at least
4 GiB: where the quant leaves less, the setup turns the pictures off if that frees enough, else it stops and names a
smaller quant. `./saguaro.sh --setup --backend metal --model qwen4-35b-a3b` picks the quant and context: on a 32 GB Mac
UD-IQ3_XXS with pictures, every expert resident; UD-Q4_K_XL streams, pictures on or off.

**Context (Qwen4): 32K to 1M, 1M recommended.** The window's int8 K/V starts at 32768 cells (0.4 GB) and grows with
the conversation in 65536-cell steps (13.3 KB a cell: 3.5 GB at 256K, 13.9 GB at 1M), then gives back its cells past
65536 when a shorter conversation comes next, so every context costs the same at load. The engine tries to leave
macOS 7 GB (15% of the RAM on a bigger Mac) beside what it holds. A conversation that needs more than that is not
refused and not cut short: the K/V grows anyway, and macOS makes room by compressing and swapping, which is slower. Only
a request longer than the configured context is refused. On a 32 GB M2 Max, UD-Q4_K_XL
streamed (1.3.x, a 14.4 GB arena) read a 240K-token document in 505 s (about 476 tokens/s), the K/V grown from 32K to 262K.
With every expert resident (UD-IQ3_XXS) there is no arena to give room back.

**Memory when a conversation outgrows it (Qwen4, streamed):** a request that needs more RAM than is left first takes
back the pooled park blocks, then the expert arena gives way - its coldest slots (counted by what is really in RAM:
macOS compresses or swaps cold ones) are freed from the arena's end, at least a size class's minimum kept - and decode
reads more experts from the SSD meanwhile (`the expert arena gave way: X GB of RAM (N slots)` in the log). When the
K/V shrinks again, or a later request fits, the arena grows back, toward its configured size as macOS has the memory
(`the expert arena grew back`). On the M2 Max 32 GB with 1.3.x, a follow-up to the 240K conversation after a short other chat: the
arena gave 8.0 GB (14.4 -> 6.4 GB), the conversation came back from disk and answered in 5.9-7.2 s, and the arena grew
back to 11.0 GB once the short chat trimmed the K/V; swap 2.0 GB at the start, 5.8-7.2 GB at the peak, 2.1-2.2 GB after.

**Saving conversations on a Mac:** the RAM is the GPU's too, so a conversation's snapshot bigger than a 16th of it
(2 GiB on 32 GB: a 240K-token Qwen4 conversation is 3.2 GB) is not parked in RAM but saved to disk straight from the
GPU (`skip parking (... over a 16th of this Mac's RAM: saved to disk instead)`; 4.1 s for that 240K one). Before
this rule the same run swapped 7-10.6 GB. A conversation saved as a session log (`.sessionlog`) comes back mapped,
its K/V pages straight to the GPU, not read whole into RAM: a 109,740-token switch-back under RAM pressure read its
file in 1.4 s and answered in 5.1 s, where it re-read the whole conversation for 198.6 s before; the 240K one read
back in 3.1 s. `--conversation-cache-read-min-free-mib` (512) is the RAM floor of that read.

**Memory sizing (Qwen4, streamed):** the setup sizes the arena to leave 4 GiB of RAM beside it for the K/V and the
saves, with the 7 GiB for macOS on top. Since 1.4.0 the setup and the engine also leave 3 GB of the GPU's memory share
free: about 12.8 GB of arena on a 32 GB Mac with UD-Q4_K_XL. A larger arena in the config (`SAGUARO_METAL_ARENA_GB`; a
1.3.x setup wrote 14.4 on that Mac) is lowered to fit, and the log says so (`the expert arena is X GB, not the Y GB
SAGUARO_METAL_ARENA_GB asks for`).

**Pictures (Qwen4):** with the mmproj (`mmproj-F16.gguf`, 0.9 GB, downloaded by the setup unless `--no-vision`) the setup
builds QFN's picture reader, `vision-qfn` (`engines/qfn/tools/vision` with ggml's Metal backend, in `build-vision-qfn`),
and runs it resident on the GPU beside the engine (about 1.2 GB, up to 1024 picture tokens); the engine gets `--vision`.

**Drafting (Qwen4):** with every expert on the GPU, or with the experts streamed, the setup adds `--mtp <shard 1>`: one
draft a step from the MTP block inside the model file (`blk.40`). On an M2 Max 32 GB, UD-IQ3_XXS: 54.5-62.4 tokens/s on
prose, code and thinking against 54.6 undrafted; streamed with a 4 GB arena, 31.7 against 16.9. Since 1.4.0's position
and drafter-race fixes a verify window's rows are the one-token calls' bits at every width: drafted text matched the
undrafted text on 54 of 54 checks, the same over 5 fresh starts. Drafting is on by default; `--drafting off` at setup
turns it off, and the saved conversations then start fresh. A quant whose file has no MTP block (its own
drafter file) stays undrafted.

**Answers at once (Qwen4):** the setup asks how many conversations decode together, 1 to 3 (default 2, or the value
a config from before has; `--parallel N` answers it), and writes it as the config's `"parallel"` (the engine's `--batch N`). Each conversation beyond the first
gets a batch slot with its own K/V and state (0.4 GB at the start, growing with the conversation). Every conversation
can draft. Measured on an M2 Max 32 GB:

| Quant | Experts | Version | One chat | Two chats, together |
| --- | --- | --- | ---: | ---: |
| UD-Q4_K_XL | streamed from the SSD | 1.4.0 before release, 2K-token prompts | 25.0 tokens/s | 27.6 tokens/s |
| UD-Q4_K_XL | streamed from the SSD | 1.3.13, the same test | 24.6 tokens/s | 28.1 tokens/s |
| UD-IQ3_XXS | all in memory | 1.3.x | 56 tokens/s | 64.5 tokens/s |
| UD-IQ3_XXS | streamed from the SSD | 1.3.x | about 35 tokens/s | 46.7 tokens/s |

A config that names an earlier Qwen4 engine - `saguaro-qwen4-metal` (before 1.3.0) or `saguaro-qfn-qwen4`
(1.3.0 and 1.3.1) - is set up again on `build-metal/qfn/saguaro-qfn` at its next start, its context, port and model
files kept.

**RAM for Saguaro (1.3.4):** on a Mac whose memory is small next to the model (64 GB or less), the setup asks
"How much RAM can Saguaro use?" and keeps the rest for your other apps; `--ram-budget-gib N` answers it, a setup again
keeps the earlier answer, and the dashboard's Settings > Model offers the same amounts (applied at the next load).
Less than all of it streams the experts from the SSD into what the answer leaves beside the rest of the model, and when
macOS runs short of memory that part gives some back and takes it again when memory is free (not with `memory_mode`
`dedicated`). Measured on an M2 Max 32 GB with 1.3.x:

- Qwen4-35B-A3B UD-IQ3_XXS (the streamed arena), beside 12 GB of other apps: 8 GB about 19 tokens/s, 12 GB
  (recommended) 38, 16 GB 46, the whole model (19.3 GB) 55; the first token of a 5.6K prompt about 12 s in each, no
  swapping.
- Qwen3.8-Flash-Next (its arena): GSQ-RCO IQ3_S beside an 8 GB app, 12 GB about 8 tokens/s, 16 GB 11, 18.4 GB 12.5;
  UD-Q4_K_XL with no other app, 13.5 GB about 4.8, 16 GB 6, 18.4 GB 6.9.
- GLM-5.3-Flash (its expert pool, `--expert-gb`, at least about 6.9 GB): with no other app 16 GB about 2.4 tokens/s,
  19.3 GB 2.7 (the SSD's reads bound it); beside an 8 GB app the pool gave memory back to that floor at every amount,
  about 2.4.

Inkling 2 Mini holds the whole model and has no smaller setting.

<a id="inkling"></a>Inkling 2 Mini runs on the Mac on its own engine, `saguaro-ik2-metal` (`src/ik2/metal`): Metal kernels
of its own (compiled when the engine starts) over unsloth's UD-Q4_K_XL GGUF, mapped whole into Metal's share of the
memory with every expert resident, beside the F16 cache of the eight visits without a window (1 GB per 32K of
context, taken as a conversation fills it: grown in steps of 64K, so a long context unused costs nothing). `./saguaro.sh --setup --backend metal --model inkling-2-mini` builds it, checks the file and writes
`saguaro-inkling-2-mini-metal.json`; it needs a Mac with 32 GB or more (the menu: 32K up to 1M where the filled cache fits Metal's
share of the memory - 128K on 32 GB, 512K on 64 GB, 1M on 96 GB and more; the largest recommended; measured up to 128K, past that it fits but is not measured). `SAGUARO_IK2_KV=fp8` keeps that cache in E4M3 (CUDA's format, half the bytes: 2.7 instead of 3.9 GB at a 113K prompt); off by default, it changes 5-8 of 128 greedy tokens against F16 (KL 1e-2 to 3e-2 on 2K prompts), as on CUDA. Text only,
one conversation at a time; Strata's packs are not offered on the Mac. Its logits match the engine's own
CPU reference ops (top-1 the same on 32 teacher-forced tokens, KL 6e-6 one token at a time). Prompts are read in chunks
of 512 (`--chunk` up to 1024: about 8% faster, 0.5 GB more). On an M2 Max 32 GB at 64K, `--bench`: about 33 tokens/s
writing, 469 tokens/s reading a 2K prompt and 442 at 8K; the first start maps the 17.6 GB file (about 9 s). One
conversation at a time: two at once were measured, not built (the engine's 2-row step against one row, M2 Max 32 GB) -
about 1.39x the tokens/s in total on short prompts and 1.09x at 40K, each answer 30-45% slower.

**Drafting (Inkling 2 Mini):** the setup downloads unsloth's DSpark drafter (`dspark-Inkling-2-Mini-Q8_0.gguf`, 0.4 GB,
sha256 checked) and writes `--drafting on --draft <it>`: the drafter and the prompt lookup propose, and one window of up
to 8 tokens checks them through the one-token kernels' own bodies, so greedy answers are token for token the same as
without drafting, and sampled ones keep the model's distribution (each position drawn by Gumbel-max, as on CUDA). A
controller times each source and width and drafts only where that pays (where neither does, it decodes plainly and
looks again now and then, the drafter's context caught up in one batch). On an M2 Max 32 GB at 64K, greedy, 384
tokens: thinking +8-17%, an edit of a pasted file +18%, a summary of an 8K-token read +14-23%, code about even,
plain prose and chat -0.3 to -1%; `--bench` decode 33.0 -> 35.2-35.9 tokens/s, prompt reading unchanged. A resent
prompt that ends a few tokens inside what the engine holds (a thinking budget closed after a window ran on) goes
back to it instead of reading the conversation again. It takes 0.75 GB at 64K (1.0 GB at 128K) and about
9 s more at start. `--drafting off` turns it off; without the drafter file it drafts with the prompt lookup alone.

**Status:** Mac support is a community contribution. Every change is built and unit-tested on GitHub's
Apple Silicon runners (the `macos` workflow: the engine, its sampler and the small synthetic-model tests), and
Qwen3.8-Flash-Next runs on an Apple M2 Max with 32 GB (GSQ-RCO IQ3_S: [Speeds](SPEEDS.md)); GLM-5.3-Flash on Metal
runs with the real model too (Maya-S on the M2 Max 32 GB: answers, code and a tool call; about 2.6 tokens/s writing with
the experts streaming from the SSD). If you try it on a Mac, please tell us how it went in a
[GitHub issue](https://github.com/ksanislo/saguaro/issues): the chip and its unified memory, the model, the speed
`./saguaro.sh --bench` prints, and anything that went wrong (`./saguaro.sh --report` collects the details).

```sh
./saguaro.sh --backend metal --check            # this Mac: chip, unified memory, Xcode's compiler, CMake
./saguaro.sh --backend metal --setup            # pick the model, build its engine, download it, write the config
./saguaro.sh                                    # start it: dashboard at http://127.0.0.1:8080
```

You need macOS on Apple Silicon (M1 or newer), the Xcode Command Line Tools (`xcode-select --install`), CMake 3.24+
(`brew install cmake`) and Python 3.10+. On a Mac `./saguaro.sh` picks the Metal backend by itself when nothing is set
up yet.

## How it runs

`maya-metal` (src/metal) is its own engine. It runs the whole forward pass as ggml graphs on ggml's Metal backend,
from the pinned llama.cpp that Saguaro already builds against, with the GGUF read directly: no pack. Its graph follows
llama.cpp's `glm5-next` model op for op (the mHC streams, the KDA linear-attention layers, the k-pool sparse indexer
and the nope MLA, the MoE), and the numbers are ggml's, the same kernels Saguaro's CUDA engine was validated against.

What is Saguaro's own is the memory plan. A Mac has one pool of unified memory, usually smaller than the model:

- **Dense weights, the KV cache and the recurrent state stay resident** (about 14 GB for Maya-S, plus the context).
- **The routed experts (95 % of the model) live in a slot pool.** If every expert fits (128 GB Macs and up for the
  smaller quants), they are all loaded at start and a token runs as one graph. Otherwise the pool takes what the
  GPU's working set leaves: the graph is cut after each MoE router, the engine reads that layer's top 8, reads the
  experts that are not resident from the SSD with parallel reads, and runs them from their slots. The least
  recently used experts make room. At start the pool is filled from this Mac's own expert profile, which the engine
  learns from every request (`expert-profile.bin` beside the model), or from the shipped one
  (`data/expert-profile-glm.bin`) the first time.
- The GPU never pages model data in from the file: that is far slower than the engine's parallel reads into the
  pool.

On a Mac with less unified memory than the model, decode speed depends on how many experts a token needs that are
not resident, and so on the SSD.

- Cancelling a request while its prompt is still being read does not stop the read on a Mac (measured with Qwen4): it goes
  on to the end of the prompt, and other chats wait until then.

## Speed

Qwen3.8-Flash-Next GSQ-RCO IQ3_S on an Apple M2 Max (32 GB): see [Speeds](SPEEDS.md). Your `./saguaro.sh --bench` numbers on
other Macs are welcome in an issue. What to expect:
with less unified memory than the model, part of the experts come from the SSD as a conversation needs them, and decode
is bound by those reads rather than by the GPU - so MTP drafting is off then (`SAGUARO_GLM_MTP_DECODE=1` turns it on). A
Mac that holds every expert (128 GB and more for the smaller quants) decodes from memory, where drafting pays.

The pool takes no more than the Mac has free when Saguaro starts, less `SAGUARO_GLM_RAM_HEADROOM_GB` (6 GB): unified memory
is shared with every other program, and a pool past it would be swapped (a slice that reads swapped experts stalls
for seconds). Close other large programs before starting Saguaro for the most experts in memory.

## Drafting

Decoding drafts a few tokens ahead and checks them in one pass of the model (a verify window), so each pass over the
weights can write several tokens. Drafting proposes, the verify step decides: every row of the window is picked with
the same sampler, the same seed counter and the same penalties as plain decoding, and the tokens after the first draft
the model would not have written are dropped, the recurrent state rolled back to that row. The answers are
near-identical to plain decoding's, not bit-identical: a window's rows are not the same bits as single tokens
(within 4.9e-6 of them, below) - ggml-metal picks its matrix kernel by the column count, so where two tokens nearly
tie, a window of another length can pick the other one ([USING.md](USING.md)).
The MTP draft length adapts to measured timing and is kept across requests, so the same greedy request can take
another path the second time (a prefix-cache hit after a cold prompt, say). `SAGUARO_GLM_MTP_FIXED=N` fixes the length;
`spec=1` (or `SAGUARO_GLM_MTP_DECODE=0`) decodes one token at a time.

- **MTP**: the model's own NextN block drafts with chained greedy steps; the draft length adapts to how many drafts are
  accepted and what a round costs on this Mac (as on CUDA: `SAGUARO_GLM_MTP_DRAFT`, `SAGUARO_GLM_MTP_FIXED`,
  `SAGUARO_GLM_MTP_ADAPT`). It is on when every expert fits in memory, where a token is GPU work and a window writes
  several for about the price of one. With experts streamed from the SSD a window needs more of them than one token
  does, so it is off there (`SAGUARO_GLM_MTP_DECODE=1` turns it on, `0` off).
- **DFlash2** (`--draft dflash2` at setup): a 0.7 GB block-diffusion drafter reads five of the model's layers and
  drafts up to 7 tokens in one pass, kept while the drafter is confident (`spec_min_p`, `spec_n_min`, `spec_cum`).
- A request's `spec=1` turns drafting off; `SAGUARO_GLM_NO_MTP=1` for the engine.

## Accuracy

The engine holds the CUDA engine's GLM parity gates (`src/core/glm_model_test.cpp`, `glm_model_big_test.cpp`) on the
Metal GPU (`ctest` in a Metal build; the figures below are from the contributor's Mac - GitHub's runners repeat the
small fixture's tests on every change):

| Test | Gate | maya-metal |
| --- | --- | --- |
| `metal_model_test` (6 layers, against `ref/glm.py`) | logits within 2e-3; streamed = batched within 1e-5; greedy chain equal | max 2.7e-6; 3.6e-7; equal |
| `metal_model_big_test` (45 layers, 512 tokens, f64 oracle) | KL p99 < 1e-4, max KL < 0.1, argmax >= 505/512, streamed vs batched < 5e-5 | KL p99 2.1e-8, max 2.3e-2, 511/512, 2.3e-6 |
| the same, the expert pool at its smallest and 64-token slices | the same gates | the same numbers |
| `metal_model_window` / `metal_model_big_window` (verify windows of 1-8 rows, every third draft wrong) | tokens = plain decoding's | equal; logits within 4.9e-6 |
| `metal_model_mtp` / `metal_model_big_mtp` (MTP drafting, fixed lengths 1 / 2 / 4 and adaptive) | tokens = plain decoding's | equal |

Two choices keep it at f32 accuracy where Metal would otherwise round:

- ggml-metal's matrix-matrix kernel rounds its tiles to half precision. Weights stored in float (the router, the mHC
  projections) therefore run as f32 matrix-vector products, one per token, so a prompt and a decode step give the
  same bits. Quantized weights use ggml-metal's matrix kernels as llama.cpp does.
- The MLA latent cache is F32 by default (about 22 KB per token; `--kv-f16` halves it, as the CUDA engine stores it).
  On the GPU the DSA layers' matrix products round it to half anyway, so it is F16 there; `--kv-f32`
  (`SAGUARO_METAL_KV_F32=1`) keeps it F32, and the fused sparse-attention kernel then reads F32 rows.

## Options

`maya-metal --help` lists them. The ones that matter:

| Option | What it does |
| --- | --- |
| `--max-context N` | context length (set by the setup) |
| `--expert-gb X` | unified memory for the expert pool, in GB (default: the GPU's working set less the dense weights, the cache and 6 GB) |
| `--expert-profile F` | the ranked expert profile that fills the pool at start (set by the setup) |
| `--io-threads N` | parallel SSD reads for expert misses (default 16) |
| `--kv-f16` | the MLA latent cache in F16 |
| `--kv-f32` | keep the MLA latent cache F32 on the GPU too (twice the cache memory; for accuracy A/B runs) |
| `--cpu` | run on the CPU through ggml-cpu (reference runs) |

`maya-metal --gguf MODEL.gguf --ids 1,2,3 --n 64` decodes 64 tokens greedily from those token ids and prints the
speed, the expert hit rate, the bytes read and where the time went.

## Building it by hand

```sh
cmake -S . -B build-metal -DMAYA_ENABLE_METAL=ON
cmake --build build-metal -j
ctest --test-dir build-metal          # the parity tests above (the 45-layer fixture needs Python with numpy)
```

## Muse Glimmer on a Mac: the checklist

A Mac run of Muse Glimmer (the setup's Mac path, PLAN-glimmer-setup-mac-142):

1. **Setup:** `./saguaro.sh --setup --backend metal --model glimmer` on an Apple Silicon Mac (32 GB measured;
   16 GB is warned and asked, never refused). The menu offers the catalog's six packs; the default INT4 Q4_K +
   DFlash-2 drafter; the context menu stops at 262144 (the measured one).
2. **Start:** the server starts `build-metal/saguaro-model` (the `MAYA_KERNELS_METAL` build) with the written
   config; `./saguaro.sh` brings it up.
3. **One answer:** one conversation answers a prompt (the measured M2 Max figures: code 44, prose 19 tokens/s on
   500-660-token prompts, 54 on one short code answer, reading 109-112 tokens/s; about 19 GiB of the 32 GB used,
   also with the 256K chat full).
4. **A picture request's refusal:** a request with a picture or video is refused with the plain line (no Metal
   picture reader yet) - the text answer still works.
5. **Update:** `./saguaro.sh --update` (a git pull, then a start) recompiles `saguaro-model` when the source
   moved (`refresh_engine` and the stamp-clean rebuild both through the model host's own build step, not
   GLM's `maya-metal`), and leaves it alone when it did not.
