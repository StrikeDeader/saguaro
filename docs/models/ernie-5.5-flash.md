# ERNIE-5.5-Flash

**[ERNIE-5.5-Flash-Preview](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview)** (Baidu) is a
mixture-of-experts model of about 300 B parameters: 512 routed experts a layer, 10 picked a token. It runs on
Saguaro's DeepSeek engine, `saguaro-ds4`, in Project Maya's GGUF quants.

- **Pictures and text:** text only. The model has no vision tower in its GGUFs; the setup says so at the image step.
- **Machines:** NVIDIA, Linux. From Pascal (compute capability 6.1 - a Tesla P40 measured) and newer. One GPU a layer; a
  config naming several cards splits the layers over them (no tensor parallel). The engine compiles for AMD too, but
  the ERNIE path itself has not run on an AMD GPU yet; an AMD card beside the NVIDIA one can read the most-routed
  experts as an opt-in (measured on an RX 6700).
- **Several cards:** one GPU a layer, one request at a time. Conversations are kept: a displaced one parks, and its next turn reads only the tokens
  it has not read.
- **Speed:** on a community machine's Tesla P40 (Maya-M, 131072 context): 11.5 tokens/s writing, prompts 76 / 63 at
  2K / 8K; the layer split over two P40s writes 12.9 with the reads unchanged. On an RTX 5070 12 GB with
  128 GB of RAM at 128K (Maya-S): decode ~18-20 tokens/s (~20.4-21.5 with an RX 6700 beside it) and prompts
  ~280-350 tokens/s. All figures: [BENCHMARKS.md](../BENCHMARKS.md).
- **The default file:** there is no fixed default - the setup recommends the largest of the three sizes this PC's VRAM and RAM hold. The files are not downloadable from the setup yet. Put the Maya GGUF shards of the size you want in a folder
  and run `./saguaro.sh --setup --model ERNIE-5.5-Flash --model-dir <that folder>`; the setup packs them and writes
  the run config. Once the files are pinned in its tables it downloads them, as for the other models.

Back to [the models](../MODELS.md) and the [README](../../README.md).

## What it is

About 300 B parameters; a token runs 10 of each layer's 512 routed experts, over a latent mixture (two routers, a
shared expert) - the engine's own description of the architecture is in [ERNIE55.md](../ERNIE55.md). Its context is
up to a 1M on elastic caches, upstream measured to 128K.

## The licence

**Apache-2.0** - the licence Baidu's card ships with; the Maya GGUF quants are quantizations of those weights and
carry the same licence. Use, modification, redistribution and commercial use are allowed, with the licence and the
notices kept. Read `LICENSE.ernie55` in Saguaro's repository before you use it.

## The files

Saguaro makes no quant of its own. The setup offers Project Maya's three sizes
([peasantsmith/ERNIE-5.5-Flash-Preview-Maya-GGUF](https://huggingface.co/peasantsmith/ERNIE-5.5-Flash-Preview-Maya-GGUF))
and recommends the one this PC's VRAM + RAM hold - the largest that fits, else the smallest (`--model
ernie-maya-s`, or `--ds4-quant ernie-xs / ernie-s / ernie-m`, names one):

| File | Experts | VRAM + RAM | |
| --- | --- | ---: | --- |
| ERNIE-5.5-Flash · Maya-XS (`ernie-maya-xs`) | IQ1_S | 65 GB | for a PC with about 80 GB |
| ERNIE-5.5-Flash · Maya-S (`ernie-s`) | IQ2_XXS, FP8 dense | 81 GB | the quant the engine was measured on |
| ERNIE-5.5-Flash · Maya-M (`ernie-m`) | IQ3_S | 127 GB | the closest of the three to the original; for a PC with about 150 GB |

The setup runs its packer over the GGUF shards - the weights stay where they are, read in place - and writes
`saguaro-ernie55.json`.

## Where the experts live

The experts that do not fit in VRAM are read from RAM and the SSD; the files want an NVMe SSD. One GPU serves a
layer; naming several cards in the config splits the layers over them. Opt-in (`SAGUARO_DS4_ERNIE_RX`): an AMD card
beside the NVIDIA one holds the CPU lane's most-routed experts by the pack's profile, and a decoded token's picks it
holds are computed there side by side with the CPU lane.

## Context

The menu runs from 32,768 to 1,048,576 tokens. The caches are elastic: they cost what a conversation writes, not
what the ceiling says, so a 1M start holds the same VRAM as a 32K one. The setup recommends the largest of the menu
whose worst-case caches fit what the PC's VRAM + RAM hold beyond the quant's files. Upstream measured everything at
128K; past the model's trained reach the setup says plainly that the answer is extrapolation.

## Several cards

One GPU a layer, not one card in all: a `"gpu"` list naming several cards splits the layers over them, and that is
intended - measured, the split over two Tesla P40s holds about nine times the experts in VRAM and writes 12-17 %
faster than the x8 card alone, with the prompt reads unchanged. Tensor parallel is not there for this model: `--tp`
stays 1.

## Thinking and sampling

- **Thinking:** low, medium, high, or none - rendered by Baidu's own encoder, as for the other models.
- **Sampling defaults** (Baidu's `generation_config.json`): temperature 1.0, top_p 0.95. Without them the server
  samples with top_p 1.0, and the long tail sends answers off course.
- **Drafting:** the prompt-lookup drafter runs by default - it proposes the tokens that followed an earlier repeat of
  the context, with no draft blocks of its own; `--suffix-draft 0` turns it off.
- **Tool calls** work through the OpenAI- and Anthropic-compatible APIs, as for the other models.

## Not supported yet

- Pictures (text only).
- Several requests at once.
- An AMD run of the ERNIE path itself (the engine compiles for HIP; the side card above is the measured AMD part).
- The download: the files are not pinned in the setup's tables yet - until they are, it takes a folder of shards you
  already have.

What the engine's ERNIE path is and what it measured: [ERNIE55.md](../ERNIE55.md).

