# The models

Saguaro runs the models in the table below. The setup offers [Muse Glimmer 1.5 30B](models/glimmer.md) on NVIDIA, AMD and
the Mac, and [NemoChonk Nano](models/nemochonk.md), text only, on NVIDIA and AMD.

Qwen3.8-Flash-Next (unsloth's UD-Q4_K_XL and Q8_0, IST-DASLab's
GSQ-RCO IQ3_S and Coder IQ1_M, and Blackfrost-AI's CYBER-FROST fine-tune as a quant of its own) runs on its own engine,
`saguaro-qfn` (`engines/qfn`, from Strata): the setup offers it with `--model qwen3.8-flash-next`
(`--model cyber-frost` for the fine-tune) on Linux,
on one AMD RDNA 3 / 4 GPU of 16 GB or more
(measured on an RX 9070 XT with 96 GB of RAM - [AMD_SAGUARO.md](AMD_SAGUARO.md#qwen38-flash-next-on-the-saguaro-qfn-engine))
and on NVIDIA on one card of 16 GB or more, or up to four equal ones taking the layers in turn; and on Apple Silicon,
in the two quants that stream their experts from the SSD ([METAL.md](METAL.md)). Baidu's ERNIE-5.5-Flash-Preview runs on the DeepSeek engine as well: `--model ERNIE-5.5-Flash` ([ERNIE55.md](ERNIE55.md)). The measured speeds of every model on
every machine are on one screen: [SPEEDS.md](SPEEDS.md).
Two more models have a page of their own: [Hy4-Flash](HY4-FLASH.md) (four cards) and
[Inkling 2 Mini](INKLING2-MINI.md) (one or two 16 GB cards).
This page has each one's files, what they need and what is special about it. Back to the [README](../README.md).

- [All models at a glance](#all-models-at-a-glance)
- [How the quants are named](#how-the-quants-are-named)
- [Quality](#quality)
- [GLM-5.3-Flash](#glm-53-flash)
- [DeepSeek-V4.1-Flash-1017](#deepseek-v41-flash-1017)
- [MiniMax-M3.1-Flash](#minimax-m31-flash)
- [Hy4-Flash](#hy4-flash)
- [Ling-3.2-air](#ling-32-air) (its engine builds for NVIDIA and - under Linux - for AMD, measured on an RX 9070 XT)
- [Inkling 2 Mini](#inkling-2-mini)
- [ERNIE-5.5-Flash](#ernie-55-flash)
- [Qwen3.8-Flash-Next (saguaro-qfn)](#qwen38-flash-next-saguaro-qfn)
- [Qwen4 (saguaro-qfn)](#qwen4-saguaro-qfn) (Qwen4-35B-A3B)
- [Community quants of GLM-5.3-Flash](#community-quants-of-glm-53-flash)

## All models at a glance

The setup recommends a quant for your PC; to pick one yourself, give its setup id: `./setup.sh --model glm-maya-s24`.

| Model | Engine | Quants (default marked) | Size | Needs | NVIDIA | AMD | Pictures | --model id |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)**<br><sub>zai-org · MIT · 321 B, 18 B active · up to 1M context</sub> | `saguaro-glm` | **Maya-S** (default) · Maya-S24 · Maya-XS · Maya-M · Maya-M-Derisked · Maya-L · turboderp's EXL3 3.05 / 4.05 bpw | 73.4-156.3 GB (Maya) · 125.3 / 165.2 GB (EXL3) | one GPU or more; the memory pool (VRAM + RAM) picks the tier | V100 / RTX 20 and newer, up to 16 cards; Pascal (Tesla P40 / P100, GTX 10) with its own kernels, measured with two P40s ([#212](https://github.com/ksanislo/saguaro/issues/212)); Apple Silicon over Metal in the GGUF quants ([METAL.md](METAL.md)) | builds and runs; its GPU self-tests pass on an RX 9070 XT | yes | `glm-maya-s` / `-s24` / `-xs` / `-m` / `-m-derisked` / `-l` · `EXL3-3.05bpw` / `EXL3-4.05bpw` |
| **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)**<br><sub>DeepSeek · MIT · 748 B · up to 1M context</sub> | `saguaro-ds4` | unsloth's **UD-IQ2_XXS** (default; UD-IQ1_S on a smaller PC) and other sizes · Maya-S / Maya-XS · LibertAIDAI's EXL3 2.9 / 3.5 bpw · orcarouter's abliterated (`--ds4-quant`) | 284 / 327 GB (UD-IQ1_S / UD-IQ2_XXS, with the Engram tables) | about 166 GB of VRAM + RAM hold UD-IQ2_XXS; with less, the experts that do not fit are read from the SSD | Pascal (compute capability 6.1, a Tesla P40: the F32 / DP4A kernels, since 1.2.8) and newer, V100 and newer on the tensor-core kernels; Linux and Windows | runs on an RX 9070 XT with the GGUF quants (14.6 tok/s writing, [AMD_SAGUARO.md](AMD_SAGUARO.md)) | yes, with the GGUFs (EXL3: RTX 30 / A100 on) | `DeepSeek-V4.1-Flash-1017`; Maya: `deepseek-maya-s` / `-xs` |
| **[MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)**<br><sub>MiniMax · [MiniMax Community License](../LICENSE.minimax-m31) · 428 B, 23 B active · up to 1M context</sub> | `saguaro-mm3` | Maya-XS · Maya-S · Mia-AiLab's EXL3 3.5 bpw (no fixed default: the setup recommends by this PC's memory) | 93 / 122 GB (Maya) · 197 GB (EXL3) | about 250 GB of VRAM + RAM hold it all; the experts that do not fit are computed on the CPU | V100 and newer; Linux and Windows | runs on an RX 9070 XT with the Maya GGUFs, 16K context (5.0 tok/s writing, [AMD_SAGUARO.md](AMD_SAGUARO.md)) | yes | `minimax-maya-xs` / `-s` · `MiniMax-M3.1-Flash` |
| **[Hy4-Flash](https://huggingface.co/tencent/Hy4-flash)**<br><sub>Tencent · [Tencent Hy License](../LICENSE.hy4-flash) · 220 B · one conversation at a time</sub> | `saguaro-hy4` | **Maya-S** (default; measured size) · Maya-XS · Maya-M · Maya-L - every size beside one shared 63.4 GB n-gram table | 44.8-89.5 GB + the 63.4 GB table | made for four equal 16 GB cards: Maya-S on 4x Tesla T4 ([SPEEDS.md](SPEEDS.md)) | V100 and newer, Linux; four equal 16 GB cards get the layout measured on 4x Tesla T4 | builds and runs there and the setup offers it there, but it stays a choice and not the recommendation on AMD until `HY4_AMD_RECOMMENDED` flips; measured on an RX 9070 XT, Maya-S IQ2_S ([SPEEDS.md](SPEEDS.md)) | yes - measured on 4x T4 (FP16 path) | `hy4-flash-maya-s` / `hy4-flash-maya-xs` / `hy4-flash-maya-m` / `hy4-flash-maya-l` |
| **[Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air)**<br><sub>inclusionAI · MIT · 42 layers, 512 experts a layer of which 8 run a token · up to 262,144 tokens context (its trained reach; the elastic K/V carries a conversation past) · reads pictures · several conversations at once (`--parallel`, one GPU)</sub> | `saguaro-ling` | Maya-S · Maya-M · Maya-L (no fixed default: the setup takes the largest size that fits VRAM + RAM without reading experts from the SSD) | 36.9 / 46.0 / 59.2 GB | one GPU or several (the layers split); about 48-68 GB of VRAM + RAM at its full 262K context; the experts a card does not hold are computed from RAM, the rest read from the SSD | sm_61 and newer, Linux and Windows; Pascal - the Tesla P40 / GTX 10 take the engine's FP32 / DP4A kernels, its first P40 speed row still owed; the T4 and newer the tensor-core ones | one AMD RDNA 3 / 3.5 / 4 GPU (Radeon RX 7000 / 9000, a Ryzen AI Max APU) under Linux; measured on an RX 9070 XT: Maya-S, 32K context, a 2K prompt read ~1800 tok/s, 37.5 writing ([SPEEDS.md](SPEEDS.md)) | yes (the 0.9 GB mmproj; its VRAM is borrowed only while a picture is read) | `ling-3.2-air-maya-s` / `-maya-m` / `-maya-l` |
| **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**<br><sub>Thinking Machines · Apache 2.0 · 26 B · reads pictures · one conversation at a time</sub> | `saguaro-ik2` | unsloth's UD-Q4_K_XL · Strata's SQ-20 / SQ-15 / SQ-10 packs | 18.3 GB with its vision tower (unsloth's GGUF); Strata's packs 10.5 / 14.4 / 19.4 GB | one or two 16 GB cards: the measured row is on [SPEEDS.md](SPEEDS.md) | NVIDIA from 8 GB cards (V100 / T4 / RTX 20 and newer; Pascal - a Tesla P40 - measured); one or two cards; Apple Silicon over Metal with 32 GB or more, UD-Q4_K_XL, text only ([METAL.md](METAL.md#inkling)) | builds and runs on one AMD RDNA 3 / 4 GPU of 12 GB or more (measured on an RX 9070 XT) | yes | `inkling-2-mini` / `-sq-20` / `-sq-15` / `-sq-10` |
| **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)**<br><sub>Qwen · Apache 2.0 · 35 B, 3 B active · up to 1M context · reads pictures · several conversations at once</sub> | `saguaro-qfn`<br><sub>QFN's engine</sub> | **UD-Q4_K_XL** (default) · unsloth's UD ladder from UD-IQ1_S to UD-Q8_K_XL · ggml-org's Q8_0 | per quant [below](#qwen4-saguaro-qfn) (UD-Q4_K_XL: 24.7 GB + the 11.5 GB n-gram table) | one 16 GB card and RAM, or a layer split over up to four NVIDIA cards | Pascal (2x Tesla P40 measured, [BENCHMARKS.md](BENCHMARKS.md)) and newer, Linux; Apple Silicon over Metal ([METAL.md](METAL.md#qwen4)) | runs on one AMD GPU (RX 9070 XT, [SPEEDS.md](SPEEDS.md)) | yes | `qwen4-35b-a3b` / `qwen4-35b-a3b-<quant>` |
| **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)**<br><sub>Qwen · [Qwen Community License 1.0](../LICENSE.qwen-community-1.0) · 125 B, 10 of 512 experts a token · up to 1M context (262K on a Mac) · reads pictures</sub> | `saguaro-qfn`<br><sub>Strata's engine</sub> | **UD-Q4_K_XL** (default) · Q8_0 · GSQ-RCO IQ3_S · GSQ-RCO Coder IQ1_M · Blackfrost-AI's CYBER-FROST-3.8 Q5_K_M (its fine-tune, a quant of its own); a Mac: GSQ-RCO IQ3_S and UD-Q4_K_XL | 111 / 188 GB (Q4 / Q8_0) · 84 / 58 GB (GSQ-RCO IQ3_S / Coder IQ1_M) · 112.5 GB (CYBER-FROST) | one 16 GB card with ~96 GB of RAM, or up to four equal NVIDIA cards; Linux; Windows since 1.3.5 - builds on Windows, not yet run there with a graphics card; Apple Silicon over Metal | V100 and newer, Pascal too (measured on a Tesla P40; a Tesla P100 builds and gets its own FP16 kernels, unmeasured - [P100-TESTING.md](P100-TESTING.md)); one card of 16 GB+, or up to four equal ones taking the 48 layers in turn | runs on one RDNA 3 / 4 card of 16 GB+ with ~96 GB of RAM (measured on an RX 9070 XT); builds on Windows, not yet run there with a graphics card; a Mac: [METAL.md](METAL.md) | yes (the tower's reader is built for your cards; no AMD picture run measured yet; not on the Mac yet) | `qwen3.8-flash-next` / `-q8_0` / `-iq3_s` / `-coder-iq1_m` · `cyber-frost` |
| **[ERNIE-5.5-Flash-Preview](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview)**<br><sub>Baidu · [Apache 2.0](../LICENSE.ernie55) · ~300 B · up to a 1M context on elastic caches, upstream measured to 128K</sub> | `saguaro-ds4`<br><sub>DeepSeek's engine</sub> | Maya-XS IQ1_S · Maya-S IQ2_XXS · Maya-M IQ3_S (no fixed default: the setup recommends by this PC's memory; `--ds4-quant ernie-xs / ernie-s / ernie-m`) | 65 / 81 / 127 GB | about that much VRAM + RAM hold it; the experts that do not fit are read from RAM and the SSD | Pascal (a Tesla P40 measured, [#12](https://github.com/ksanislo/saguaro/issues/12)) and newer, Linux; one GPU a layer - a `"gpu"` naming several cards splits the layers over them (no tensor parallel) | the engine compiles for HIP (gfx1201 checked; the ERNIE path itself has not run on an AMD GPU yet); an AMD card beside the NVIDIA one can read the most-routed experts (`SAGUARO_DS4_ERNIE_RX`: opt-in, measured on an RX 6700) | no | `ernie-maya-xs` / `-s` / `-m` · `ERNIE-5.5-Flash` |
| **[NemoChonk](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)**<br><sub>Mistral 5 · [Mistral 5 Ecosystem Open-Weight License](../LICENSE.mistral5) · Nano 95.2 B / 6.7 B active · up to 1M context · text only in this release · several conversations at once</sub> | `saguaro-model`<br><sub>the model host</sub> | the menu's five published files - the first screen's Q2_K and MXFP4 (ggml-org), plus unsloth's UD-Q2_K_XL / UD-Q3_K_XL / UD-Q8_K_XL under "more published files"; each pack the model file(s) + the shared MTP head, text only - no picture tower; the community's GGUFs import as published | Nano 42-62 GB (the menu's packs, the MTP head included) | a big server holds Nano whole; one strong card runs it with the experts the card does not hold computed from RAM | Pascal (compute capability 6.1, a Tesla P40) and newer, Linux | ROCm; no Mac version | no (text only in this release) | `nemochonk` / `nemochonk-nano` |
| **[Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)**<br><sub>Meta · Apache-2.0 + the Muse Glimmer Usage Policy · 27.8 B dense beside a 1.8 B vision tower · up to 1M context · reads pictures and video · several conversations at once</sub> | `saguaro-model`<br><sub>the model host</sub> | the menu's six published packs - the first screen's INT4 Q4_K (default, Meta's trained recipe), unsloth's UD-Q5_K_M and ggml-org's Q8_0, plus Q4_K_M / UD-Q5_K_XL / UD-Q6_K_XL under "more published files"; the default pack the model + its DFlash-2 drafter + its picture file (the 1.8 B vision tower); the other five the model + drafter, text only | 18-33 GB (the menu's packs, the drafter included) | one card; dense, so every weight is read for every token | Pascal (compute capability 6.1 - the Tesla P40 on its FP32 / DP4A kernels) and newer, Linux | ROCm; Apple Silicon over Metal | yes (the default pack's 1.66 GB mmproj, streamed per encode and never resident; the other packs and the Mac text only) | `glimmer` / `muse-glimmer-1.5-30b` |

The setup recommends, with no model set up yet: **Qwen3.8-Flash-Next** on lower-end hardware - every card 24 GB or less,
one or two NVIDIA cards or one AMD RDNA 3 / 4 GPU (its engine's one-card layout), and enough RAM and VRAM for the quant -
in the largest of UD-Q4_K_XL, GSQ-RCO IQ3_S and GSQ-RCO Coder IQ1_M that runs there, which its row says;
**Inkling 2 Mini** on one or two NVIDIA cards under 24 GB or one 16-23 GB AMD RDNA 3 / 4 GPU, where no
Qwen3.8-Flash-Next quant runs; **Hy4-Flash** on four equal 16 GB cards (on NVIDIA - on AMD the same recommendation
waits on one flag, `HY4_AMD_RECOMMENDED`, and those PCs keep the GLM line below); on other AMD PCs,
**GLM-5.3-Flash** in the largest quant that fits VRAM + RAM. `./saguaro.sh --check` prints the layout it would write for your cards, or the reason it
does not fit. CYBER-FROST-3.8 is Blackfrost-AI's fine-tune of Qwen3.8-Flash-Next, run by the same engine as a quant
of its own (`--model cyber-frost`; its old ids resolve to it). Beside Project Maya's quants of GLM, DeepSeek, MiniMax and Hy4, the
setup offers community-provided ones of most models. Each model's files, drafters, pictures and options are in its
section below.

Disk room each needs (a fast NVMe SSD, not a hard disk): ~100 GB for GLM-5.3 · Maya-S, ~160 GB for GLM-5.3 · Maya-L, ~350 GB for DeepSeek V4.1 · Maya-S, ~470 GB for unsloth's Q8 GGUF of it, ~95 GB for MiniMax M3.1 · Maya-XS, ~200 GB for MiniMax-M3.1-Flash's EXL3 quant, 58-188 GB for Qwen3.8-Flash-Next (58.4 GB for GSQ-RCO Coder IQ1_M, 83.6 for GSQ-RCO IQ3_S, 111.3 for UD-Q4_K_XL, 112.5 for CYBER-FROST, 188.2 for Q8_0), 44.8-89.5 GB plus a shared 63.4 GB table for Hy4-Flash, 18.3 GB for Inkling 2 Mini (Strata's packs 10.5-19.4 GB), 65-127 GB for ERNIE-5.5-Flash, 42-62 GB for NemoChonk Nano (the menu's packs, the MTP head included), 18-33 GB for Muse Glimmer 1.5 30B (the menu's packs), and the picture encoder (1.1 GB).

## How the quants are named

Every Saguaro quant is named after its model first, then its tier - XS, S, M or L, by how many bits its experts keep - so
"GLM-5.3 · Maya-S" and "MiniMax M3.1 · Maya-S" never get mixed up; community quants keep their own names. The setup asks which one to download; to pick one
yourself, give its setup id: `./setup.sh --model glm-maya-s24`. The names used before (`--model Maya-S24`,
`--ds4-quant maya-xs`, ...) keep working.

Picking a quant: more bits keep more of the original and need more VRAM + RAM; the setup names what fits your PC.
For Qwen3.8-Flash-Next, UD-Q4_K_XL is the default, Q8_0 is closest to the original, and the smaller GSQ-RCO and Coder
quants suit one 16-24 GB card. GLM, DeepSeek and MiniMax come in Maya tiers from XS to L.

## GLM-5.3-Flash

**[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)** (zai-org, MIT license; 321 B parameters, about 18 B
active per token, a context of up to 1 M tokens), on Saguaro's first engine (`saguaro-glm`).

Project Maya's own quants of GLM-5.3-Flash, made from Z.ai's FP8 release with statistics from the FP8 model. Each keeps
the model's MTP block, which drafts tokens ahead.

| Model | Setup id | Size | Made for | Against the FP8 model |
| --- | --- | ---: | --- | --- |
| **GLM-5.3 · Maya-S** (default) | `glm-maya-s` | 96.5 GB | PCs with a smaller memory pool (RAM and VRAM together) | 97.9% of its zero-shot accuracy; the same next token 83% of the time |
| **GLM-5.3 · Maya-S24** | `glm-maya-s24` | 94.7 GB | cards of 24 GB or less: 4-bit attention leaves ~1.5 GB more of the card for experts, decode +14% | 97.7%; 83% |
| **GLM-5.3 · Maya-XS** | `glm-maya-xs` | 73.4 GB | PCs with 64 GB of RAM and a 24 GB card, at 128K context (int8 KV cache, thinking budget 8192) | - |
| **GLM-5.3 · Maya-M** | `glm-maya-m` | 116 GB | a bigger memory pool; more bits where they count, calibrated toward tool calls and front-end code | 97.9%; 86% |
| **GLM-5.3 · Maya-M-Derisked** | `glm-maya-m-derisked` | 116 GB | Maya-M with a weight edit by [Blackfrost_AI](https://x.com/Blackfrost_AI) that reduces blanket refusals ([its repo](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-M-Derisked-IQ2_S-GGUF)) | not measured yet |
| **GLM-5.3 · Maya-L** | `glm-maya-l` | 156.3 GB | the biggest memory pools | **99.2%**; 90% |

The setup recommends one for your PC. How they're made and measured: [MAYA-S](../bench/results/MAYA-S.md),
[MAYA-S24](../bench/results/MAYA-S24.md), [MAYA-M](../bench/results/MAYA-M.md), [MAYA-L](../bench/results/MAYA-L.md). On
[Hugging Face](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF).

The same question also offers turboderp's **EXL3 3.05** and **EXL3 4.05** bpw files (125.3 and 165.2 GB, NVIDIA V100
and newer, AMD RDNA 3 / 4) - [what they are](#community-quants-of-glm-53-flash). Their `EXL3-sc_4.10bpw` sibling is not
in the list; you take it by hand (`--model EXL3-sc_4.10bpw`).

Its context menu: 8192 to 1048576 tokens - GLM-5.3-Flash's own reach, which the engine runs with elastic caches: a
context not in use costs nothing at the load (0 MiB pinned; the latent cache grows a granule at a time as a
conversation reaches past it), so **Maya-L asks for the 1048576** - measured on the 4 x Tesla T4 box's own shape
([BENCHMARKS.md](BENCHMARKS.md)) - and the other Maya quants keep the 32768 default. On the Mac the menu stops at
131072, the length the Metal engine is measured to. Maya-XS asks for the 131072 it is made for, with its int8 KV
cache and its thinking budget of 8192.

On AMD, GLM-5.3-Flash reads pictures too: setup builds its image encoder for the GPU (no AMD run of one is measured
here yet - [docs/AMD_SAGUARO.md](AMD_SAGUARO.md)).

### GLM-5.3-Flash's options

- **Several requests at once:** `./saguaro.sh --parallel 4` (Windows: `START-SAGUARO.bat --parallel 4`; up to 8) keeps it in
  the config, and the dashboard shows how many answers are being written. Each extra request keeps its own context in
  VRAM, so a few fewer experts fit there ([how](SETTINGS.md#several-requests-at-once)). They add up: on one GPU a
  token of each goes through the model together, so the dense weights are read once for all of them. In tokens per
  second for all of them together, against the same questions one after another: x1.41 for two and x1.35 for four on a
  V100 that streams most of Maya-S's experts from RAM, x1.67 for two and x2.02 for four on a Gorgon Halo (Radeon
  8065S, 160 GB for the GPU) that holds every expert in GPU memory. The more of the model VRAM holds, the more it
  gains.
- **Long contexts:** new setups keep each attention layer's cache in RAM with a window of it in VRAM
  (`--kv-streaming on`; `./saguaro.sh --setup` adds it to an existing config), so the VRAM holds more experts - at 512K
  on an RTX 3090, prompts 4-9x faster and decode +5%; 1M context fits one 3090 ([how](SETTINGS.md)).
- **Faster answers with a DFlash2 drafter:** `./saguaro.sh --setup --draft dflash2` (NVIDIA RTX 30 / A100 and newer,
  and one AMD Ryzen AI Max APU) downloads a small drafter that drafts up to 7 tokens a round and gives near-identical
  answers (a near-tie can differ - [USING.md](USING.md))
  - Maya-L +44% on nine GPUs and +12% on two (against the MTP block), +19% on one RTX 3090, +9% on a Radeon 8060S
  with unsloth's UD-IQ2_XXS ([how](SETTINGS.md#drafting-with-dflash2)). How much
  it gains depends on the PC: on one GPU that reads much of the model from RAM it is often slower. So a
  [speed calibration](SETTINGS.md#the-speed-calibration) measures it on your PC and keeps it only where it is faster.
  The drafter's license is non-commercial (CC BY-NC-ND 4.0).

## DeepSeek-V4.1-Flash-1017

The setup also offers **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)**
(DeepSeek, MIT license; 748 B parameters) on an engine of its own (`saguaro-ds4`): `./setup.sh --setup` and pick it, or
`./setup.sh --model DeepSeek-V4.1-Flash-1017`.

The server uses the pinned official prompt encoder, with numeric reasoning budgets and ID-matched parallel tool
results. See [the prompt format notes](deepseek-prompt-format.md) for API details and the standalone Jinja limits.

The setup lists unsloth's UD sizes first. The default is UD-IQ2_XXS on a PC whose VRAM + RAM hold its 166 GB, and
UD-IQ1_S (123 GB) on a smaller one. The Maya, EXL3 and abliterated
quants are under the menu's "more published files" entry.

| Files | Size | Runs on |
| --- | ---: | --- |
| **[DeepSeek V4.1 · Maya-S](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF)** (`deepseek-maya-s`), Project Maya's own quant: the experts in 2-3 bits, 92.6% the same next token as the original | 340 GB, with the Engram tables (Q6_K) | NVIDIA from Pascal (compute capability 6.1) on, and AMD; Linux and Windows |
| **[DeepSeek V4.1 · Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF)** (`deepseek-maya-xs`): the experts in ~1.6 bits, with its own 2-bit drafter - the whole model in a 128 GB PC's memory (the Engram tables stay on the SSD) | 277 GB, with the Engram tables (Q6_K) | the same |
| unsloth's [UD-IQ1_S GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (`--ds4-quant gguf-iq1_s`): experts IQ1_S / IQ2_XXS by layer; about 123 GB of VRAM + RAM hold it - the default on a smaller PC; not measured by us | 284 GB, with Saguaro's n-gram tables | the same |
| unsloth's [UD-IQ1_M GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (`--ds4-quant gguf-iq1_m`): for PCs with about 150 GB of VRAM + RAM | 301 GB, with Saguaro's n-gram tables | the same |
| unsloth's [UD-IQ2_XXS GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (`--ds4-quant gguf-iq2_xxs`): experts IQ1_S to IQ3_XXS by layer; about 166 GB of VRAM + RAM hold it - the default on a PC with that much or more. On four Tesla T4: 13.9 tok/s for one chat, 23.4 for four together (Maya-S 14.4 / 22.9); GPQA-Diamond without thinking 155 of 198 (Maya-S 145) | 327 GB, with Saguaro's n-gram tables | the same |
| unsloth's [UD-Q2_K_XL GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (`--ds4-quant gguf-q2_k_xl`): experts IQ2_XXS to IQ3_S / MXFP4 by layer; about 200 GB of VRAM + RAM hold it | 361 GB, with Saguaro's n-gram tables | the same |
| unsloth's [UD-IQ3_XXS GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (`--ds4-quant gguf-iq3_xxs`): experts IQ2_XXS to Q3_K / MXFP4 by layer; about 234 GB of VRAM + RAM hold it | 395 GB, with Saguaro's n-gram tables | the same |
| unsloth's [UD-IQ3_S GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (`--ds4-quant gguf-iq3_s`): close to Q8's quality, for PCs with about 270 GB of VRAM + RAM; shares its n-gram tables with Project Maya's quants | 424 GB, with the n-gram tables | the same |
| unsloth's [UD-Q8_K_XL GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (`--ds4-quant gguf-q8`; DeepSeek's own formats): the closest to the original, for PCs with about 310 GB of VRAM + RAM | 467 GB, with Saguaro's n-gram tables | the same |
| LibertAIDAI's [EXL3 2.9 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw) + DeepSeek's Engram tables | 414 GB | NVIDIA from Pascal (compute capability 6.1) on; pictures from RTX 30 / A100 on; on AMD the kernels pass their tests and the whole model has had a smoke test only |
| LibertAIDAI's [EXL3 3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw) + the same Engram tables (`--ds4-quant exl3-3.5`: closer to the original, ~280 GB of VRAM + RAM) | 461 GB | the same |
| orcarouter's [Abliterated GGUFs](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1017-abliterated-GGUF), the model with its refusals removed: Mix-128G (`--ds4-quant abliterated-128g`, ~114 GB of VRAM + RAM) or Mix-256G (`abliterated-256g`, ~236 GB); `abliterated` picks the one your PC holds. Their n-gram table is left out and Saguaro's Q6_K tables are read instead (once for both). A gated repo: accept its terms, then `HF_TOKEN` or `hf auth login` | 275 / 397 GB, with the 161 GB of n-gram tables shared with Saguaro's DeepSeek quants (downloaded once) | NVIDIA from Pascal (compute capability 6.1) on (AMD not tried yet) |

- **Any amount of memory:** the most-used experts go to the GPUs, the others are read in place from the model's files -
  from RAM where they fit, from the SSD otherwise. More VRAM and RAM is faster; keep the files on an NVMe SSD. The
  setup recommends a 256K context where your VRAM and RAM hold the model, 64K otherwise. Its context menu: 32768 to
  1048576 tokens (65536 by default).
- **The DSpark drafter:** with the GGUFs the setup also fetches the model's own drafter (8 GB from Saguaro's repo:
  DeepSeek's FP4 experts, its dense weights in 8-bit) and measures whether drafting makes your PC faster; it keeps it
  only where it does.
- **Pictures:** with the GGUFs the setup fetches DeepSeek's vision tower (1 GB of its checkpoint). It waits in RAM
  and takes no VRAM between pictures: while a picture is read it borrows about 320 MB of the first GPU's memory, then
  gives it back to the model. `--no-vision` leaves it out.
- **One GPU or several:** the layers are split across the GPUs (pairs of equal GPUs also split each layer where the
  files' formats allow), its thinking levels (Off, Low, High, Max) in the chat, and its own numbers in the monitor.
- **Strix Halo / Gorgon Halo on Windows:** Windows counts the GPU's share of the memory against its page file, so the
  setup asks for a page file big enough to keep every expert on the GPU and says the size
  ([AMD_SAGUARO.md](AMD_SAGUARO.md)).

### DeepSeek's options

All of these are optional; the details and every setting are in [SETTINGS.md](SETTINGS.md).

- **Several requests at once:** `./saguaro.sh --parallel 4` (Windows: `START-SAGUARO.bat --parallel 4`; up to 8), as for
  GLM-5.3-Flash: each conversation keeps its own state, and a token of each goes through the model together. In tokens
  per second for all of them together: x1.57 for two and x1.26 for four on a V100 with most of Maya-XS's experts in
  RAM, against the same questions one after another with the DSpark drafter
  ([how](SETTINGS.md#deepseek-v41-flash-several-requests-at-once)).
- **Conversations kept:** the DeepSeek-V4.1-Flash-1017 engine holds one conversation: a prompt that continues it
  reuses its state, anything else starts over. A conversation another request takes the
  model from - a chat, or an agent's parent and workers - is set aside, and a request that continues it reads only its
  new tokens: in RAM, or across a restart from the folder (on by default; `SAGUARO_DS4_SLOT_KEEP=0` turns it off).
  How many are kept in RAM, the folder, its
  size cap and how long a slot lives are settings too
  ([conversations kept](SETTINGS.md#deepseek-conversations-kept-an-agents-parent-and-workers-on-one-model)).
- **Loading the experts:** the engine reads the pack's expert regions into VRAM and RAM at start. Once a region's
  bytes are copied, the load drops its pages from the file cache (`posix_fadvise`), so the same bytes are not held
  twice and a pack whose copies would not fit beside their cache loads at the disk's speed
  (`SAGUARO_DS4_LOAD_DROP_CACHE`, on; `0` keeps them: a restart then starts warm, and a pack that fits loads a few
  seconds faster without the calls). `SAGUARO_DS4_LOAD_THREADS` (12) and `SAGUARO_DS4_LOAD_INTERLEAVE` (off) set the load's
  threads and file order; [loading the experts](SETTINGS.md#deepseek-loading-the-experts) has the numbers for a GGUF and an EXL3
  pack, and the huge-page note for a load that stalls part-way.
- **Engram prompt read-ahead:** on one GPU, an optional read-ahead fills the ordinary row cache before each consuming
  layer. It groups sorted rows into larger zone reads, removes duplicate reads, and sizes look-ahead from the cache
  budget instead of letting a large prompt overwrite rows before their use. The model's row bytes and decode path are
  unchanged; it is off by default ([settings and caveats](SETTINGS.md#deepseek-engram-prompt-read-ahead)).
- **Large-RAM Linux hosts:** optional
  [locked Engram tables and strict CPU-expert RAM placement](SETTINGS.md#deepseek-explicit-ram-residency). Both are
  off by default; they need enough physical RAM.
- **Expert-copy startup on Linux (GGUF):** optional [direct reads](SETTINGS.md#deepseek-expert-copy-io) for the
  experts copied into RAM (off by default).
- **Prompt experts on AMD:** `SAGUARO_DS4_EXPERT_MMQ=1` uses the existing int8 MMQ path for routed IQ experts. It is off
  by default and adds q8 activation rounding ([routed prompt experts on AMD](SETTINGS.md#deepseek-routed-prompt-experts-on-amd)).

## MiniMax-M3.1-Flash

The setup also offers **[MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)** (MiniMax; 428 B
parameters, 23 B active per token, up to 1 M tokens; the [MiniMax Community License](../LICENSE.minimax-m31): free for
non-commercial use, commercial use has conditions) on an engine of its own (`saguaro-mm3`, contributed by
[@needmorevram](https://github.com/needmorevram), #477): `./setup.sh --model MiniMax-M3.1-Flash`.

| Files | Size | Runs on |
| --- | ---: | --- |
| **[MiniMax M3.1 · Maya-XS](https://huggingface.co/peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF)** (`minimax-maya-xs`), Project Maya's own quant: the experts in ~1.6 bits - the whole model in a 128 GB PC's memory | 93 GB | NVIDIA V100 / RTX 20 and newer, and AMD; Linux and Windows |
| **[MiniMax M3.1 · Maya-S](https://huggingface.co/peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF)** (`minimax-maya-s`): the experts in ~2.1 bits, closer to the original; 87.6% the same next token as the original (the average over its categories) | 122 GB | the same |
| Mia-AiLab's [EXL3 3.5 bpw](https://huggingface.co/Mia-AiLab/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.5-bpw), with MiniMax's DSpark drafter and vision tower | 197 GB | NVIDIA V100 / RTX 20 and newer, Linux and Windows |

With the Maya quants the setup fetches the vision tower and the DSpark drafter from the EXL3 repo (about 4 GB) for
pictures and drafting, on NVIDIA and AMD alike.

- **Set up for your PC:** the experts that do not fit in VRAM are computed on the CPU from RAM; its context menu: 32768
  to 1048576 tokens (up to the model's 1M), the one recommended by your memory, 65536 where nothing larger fits beside
  the model and run end to end here up to 262144; tensor parallel where the GPUs form groups; and the DSpark drafter only
  where it measures faster on your PC.
- **MiniMax's own settings:** the model card's sampling (temperature 1.0, top-p 0.95) and its thinking levels - Auto
  (the default: it decides whether to think), the five efforts Low to Max, and Off - with MiniMax's own prompt format.
- **Pictures:** on from the start, the model's vision tower running in the engine; `--no-vision` leaves it out.
- **Several requests at once:** `./saguaro.sh --parallel 4` (up to 8) keeps it in the config. Each conversation has its
  own KV cache in VRAM, so KV streaming and the DSpark drafter are off while it is above 1, and the setup recommends a
  context that leaves the caches room ([how](SETTINGS.md#several-requests-at-once)).
- **Tool calls, the OpenAI- and Anthropic-compatible API and the dashboard** work as for the other models, with its
  own numbers in the monitor.

Its engine settings: [SETTINGS.md](SETTINGS.md#minimax-m31-flash).

## Hy4-Flash

**[Hy4-Flash](https://huggingface.co/tencent/Hy4-flash)** (Tencent; 220 B parameters, 512 experts a layer of which 16
run a token, an n-gram table read from the SSD; the [Tencent Hy License](../LICENSE.hy4-flash)) on an engine of its own
(`saguaro-hy4`), in Project Maya's GGUF quants: `./setup.sh --model hy4-flash-maya-s`.

| Files | Size | Runs on |
| --- | ---: | --- |
| **[Hy4-Flash · Maya-S](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF)** (`hy4-flash-maya-s`): the experts in 2-3 bits | 53.0 GB + the 63.4 GB n-gram table | NVIDIA and AMD, Linux; measured on 4x Tesla T4: about 32 tokens/s writing, 590 reading (GPU clocks locked); on an RX 9070 XT: 17.3 writing, 445 reading |
| Maya-XS, Maya-M, Maya-L (`hy4-flash-maya-xs` / `-m` / `-l`) | 44.8 / 68.4 / 89.5 GB + the same table | the same engine; not measured here yet |

One conversation at a time, no saved conversations yet, no drafter set up, pictures not measured on Tesla T4s yet.
Its context menu: 8192 to 1048576 tokens, up to the model's own **1M** (the pack's `context_length`): the K/V rows and
the indexer's pooled keys are elastic - a 1M context starts with the same memory as a 32K one and costs only what a
conversation writes. On AMD the setup offers every size and runs them (an RX 9070 XT has loaded Maya-S and answered),
but keeps Hy4-Flash a choice rather than the recommendation it is on four equal NVIDIA cards until
`HY4_AMD_RECOMMENDED` flips; four equal AMD cards are recommended GLM-5.3-Flash.
What it needs, the install on four cards, the clock lock for Tesla T4s and the measurements:
**[HY4-FLASH.md](HY4-FLASH.md)**; the figures: [SPEEDS.md](SPEEDS.md).

## Ling-3.2-air

> **Installable on NVIDIA (Linux and Windows) and on AMD (Linux).** The setup, the Models page and the server read a
> `saguaro-ling` config and `saguaro-ling` builds with it: it is in the default CUDA build,
> and on AMD the engine builds for ROCm (HIP) and the
> setup offers it on one RDNA 3 / 3.5 / 4 GPU under Linux: `--setup --backend hip --model ling-3.2-air-maya-s`.
> An RX 9070 XT ran that setup end to end - Maya-S read a 2K prompt at ~1800 tokens/s and wrote at 37.5
> ([SPEEDS.md](SPEEDS.md)). The section below is what it runs.

**Ling-3.2-air** (inclusionAI; 512 experts a layer of which 8 run a token; MIT) on an engine of its own
(`saguaro-ling`, upstream Maya v1.1.84's), in Project Maya's GGUF quants
([peasantsmith/Ling-3.2-air-Maya-GGUF](https://huggingface.co/peasantsmith/Ling-3.2-air-Maya-GGUF),
the files pinned to a commit in `tools/ling/download.json`): `./setup.sh --model ling-3.2-air-maya-s`.
The GGUF is read in place (`--gguf`, the file or its first shard) - no pack. Its context menu: 8192 to
1048576 tokens - the model's trained reach is 262,144; past it the conversation rides the elastic YaRN and the
elastic K/V of [LING.md](LING.md) (upstream measured to 262,144; past the trained reach the setup says plainly
that the answer is extrapolation, as ERNIE's does).

| Files | Size | Runs on |
| --- | ---: | --- |
| **Ling-3.2-air · Maya-S** (`ling-3.2-air-maya-s`): the experts in ~2 bits (IQ2_XXS) | 36.9 GB | NVIDIA sm_61+ (the Tesla P40 / GTX 10 take the engine's FP32 / DP4A kernels; V100 / RTX 20 and newer, the Tesla T4 among them, the tensor-core ones), Linux and Windows; one AMD RDNA 3 / 3.5 / 4 GPU (Radeon RX 7000 / 9000, a Ryzen AI Max APU) under Linux - the HIP build, run end to end on an RX 9070 XT (the note above); about 48 GB of VRAM + RAM at its full 262K context |
| Ling-3.2-air · Maya-M (`ling-3.2-air-maya-m`): IQ2_S | 46.0 GB | the same engine; ~56 GB of memory at 262K |
| Ling-3.2-air · Maya-L (`ling-3.2-air-maya-l`): IQ3_S, two shards | 59.2 GB | the same engine; ~68 GB of memory at 262K |

One GPU or several (the layers split across them); the experts a card does not hold are computed from RAM, the
rest read from the SSD - the split is the engine's own to measure at its first start and keep
(`--cal-file`). Tool calls, thinking on or off (its own template), up to a **1M** context (262K trained, past it
extrapolation on the elastic YaRN); MTP drafting where the
file has the model's draft block, measured once on this PC (`--drafting auto`); pictures through its vision file
(the 0.9 GB mmproj, downloaded beside the model; the engine borrows VRAM only while a picture is read); several
conversations at once with `--parallel` on one GPU, each its span of the elastic cache. Its own sampling:
temperature 1.0, top-p 0.95, top-k 20 (inclusionAI's `generation_config.json`).
A GGUF of your own: `./setup.sh --model ling-3.2-air --model-dir <the folder with the .gguf>`; the config it writes
is `saguaro-ling-3.2-air-<size>.json` (one `saguaro-ling-3.2-air.json` for your own file). On AMD it is Linux only
(the setup refuses an AMD GPU on Windows in one line); on NVIDIA it needs compute capability 6.1 or newer (Pascal
6.1 - the Tesla P40 / GTX 10 - runs on the engine's FP32 / DP4A kernels, no tensor cores there); its CPU
expert lane runs AVX1 rows where the CPU has no AVX2 (a Xeon E5 v2 runs the Maya quants' IQ rows on them, the same
bits as ggml-cpu's dot).

## Inkling 2 Mini

**[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (Thinking Machines; 26 B parameters, a
looped model with 8 of 128 experts a token; Apache 2.0) on an engine of its own (`saguaro-ik2`), from
[unsloth's UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (18.3 GB with its vision tower):
`./setup.sh --model inkling-2-mini`. The setup asks which file set to take: unsloth's GGUF, or one of
[Strata's packs](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) of the same model, read exactly as Strata
decodes it - **SQ-20** (the original weights bit for bit, 19.4 GB: `--model inkling-2-mini-sq-20`, a 24 GB card),
**SQ-15** (14.4 GB: `-sq-15`, a 16 GB card) or **SQ-10** (10.5 GB: `-sq-10`, a 12 GB card); `--ik2-quant
ud-q4_k_xl|strata-sq-20|strata-sq-15|strata-sq-10` says it without the question. **The model for one or two 16 GB
cards** - the setup recommends it there where no Qwen3.8-Flash-Next quant runs. Its context menu: 32768 to 1048576
tokens (one 16 GB card 32768, two cards holding every expert 131072).

| Cards | Context | Measured here (2026-11-22) |
| --- | ---: | --- |
| One Tesla T4: the offload path - the most-used experts in VRAM, the rest in RAM | 32K | about 40 tokens/s writing, 840 reading |
| Two Tesla T4s: every expert in VRAM across the two | 131K | about 51 tokens/s writing, 1100 reading |
| One RX 9070 XT (16 GB, RDNA 4): the offload path | 32K | about 71 tokens/s writing, 1670 reading |
| One RX 9070 XT, the one-T4 quant (every expert in VRAM; lower quality: KL 0.012 vs UD-Q4_K_XL) | 32K | about 80 tokens/s writing, 1150 reading |

It also sets up on NVIDIA cards from 8 GB (V100 and newer, and Pascal - a Tesla P40, GTX 10 - on its own
scalar kernels; the experts a card does not hold stay in RAM) and on AMD
RDNA 3 / 4 GPUs of 12 GB or more. Tool calls, five thinking levels, pictures; one conversation at a time on two cards
(several at once where one GPU holds every expert; four more kept aside in RAM). Drafting with the model's own drafter
(0.4 GB) is on by default with one Tesla T4 and with every expert on an AMD GPU: on a 15-request coding / agent /
chat mix about +9 % writing speed on one T4 (UD-Q4_K_XL; answers may differ at near-ties), +4..+5 % on one T4 with the
one-T4 quant and +11 % on an RX 9070 XT with it (bit-identical in the measured runs); off on an AMD card that keeps
experts in RAM (measured slower there) and on two cards.
The install, the settings and the limits: **[INKLING2-MINI.md](INKLING2-MINI.md)**; the engine itself:
[INKLING2.md](INKLING2.md).

## Qwen3.8-Flash-Next (saguaro-qfn)

**[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** (Qwen; 125 B parameters, 10 of 512 experts a
token; the [Qwen Community License 1.0](../LICENSE.qwen-community-1.0)) on an engine of its own (`saguaro-qfn`,
`engines/qfn`, from Strata), from [unsloth's GGUFs](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF):
`./setup.sh --model qwen3.8-flash-next`. This is the model as Qwen released it; Blackfrost-AI's CYBER-FROST fine-tune
is offered as a quant of the same engine (`--model cyber-frost`, every old id still resolving to it).

| Files | Size | Runs on |
| --- | ---: | --- |
| unsloth's [UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) (`qwen3.8-flash-next`, the default): the routed experts in Q4_K / Q5_K / Q6_K | 111.3 GB | Linux: NVIDIA from Pascal on, one GPU of 16 GB or more or up to four equal ones; AMD on one RDNA 3 / 4 GPU of 16 GB or more; a Mac (it is repacked into the file the GPU maps) |
| unsloth's [Q8_0](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) (`qwen3.8-flash-next-q8_0`): every weight in 8 bits, the most accurate quant | 188.2 GB | the same; not set up on a Mac |
| IST-DASLab's [GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (`qwen3.8-flash-next-iq3_s`): the model re-quantized with GSQ + RCO (Apache 2.0), for one 16-24 GB card | 83.6 GB | the same; on a Pascal card it is the one measured (a Tesla P40); on a Mac the first one offered |
| IST-DASLab's [GSQ-RCO Coder IQ1_M](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) (`qwen3.8-flash-next-coder-iq1_m`): the code-tuned GSQ-RCO variant - half of the 512 experts pruned - for one 16 GB card | 58.4 GB | the same; not set up on a Mac |
| Blackfrost-AI's [CYBER-FROST-3.8 Q5_K_M](https://huggingface.co/peasantsmith/CYBER-FROST-3.8-PS-GUFF) (`cyber-frost`, in peasantsmith's GGUF): the fine-tune's one file, its Q5_K experts; the drafter is built from the NextN block inside it | 112.5 GB | the same; not set up on a Mac |

- **What it needs:** about 96 GB of RAM beside the 16 GB card - the experts a card does not hold are cached in a
  pinned RAM tier of the RAM less 20 GB (`--resident-budget-gib`) and the rest is read from the SSD as tokens route
  them, so more VRAM and RAM is faster and the files want an NVMe. Its context menu: 32768 to 1048576 tokens, 65536 by
  default (262144 where the layers are split): past the trained 262144 the elastic YaRN offers 524288 and 1048576; on a
  Mac the menu goes 16384 to 262144, the trained context (the K/V sits in RAM and only a window of it in VRAM, so a long
  context costs the cards little). Windows: offered since 1.3.5 - `saguaro-qfn` builds on Windows, not yet run there with a graphics card ([WINDOWS.md](WINDOWS.md)).
- **Several cards (NVIDIA):** up to four equal cards take the 48 layers in turn, each caching its own layers' experts;
  four "16 GB" sm_75 cards get the live 4x Tesla T4 server's own split and its prompt pipeline. `./saguaro.sh --check`
  prints the layout it would write for your cards, or the reason it does not fit, and says when a layout is not
  measured on these cards yet.
- **On a Mac (Apple Silicon):** `./saguaro.sh --backend metal` offers the two quants whose experts stream from the SSD
  where the unified memory cannot hold them - GSQ-RCO IQ3_S and UD-Q4_K_XL - at a context of 16384 to 262144, with no
  picture tower and no draft layer there yet ([METAL.md](METAL.md)).
- **Drafting, pictures, several answers at once:** the Lamina MTP draft layer (0.8 GB) is downloaded and drafted with
  where it measures faster on your PC (`--calibrate`, `--speed-calibration`, `--drafting off`); the model's vision
  tower (its mmproj, 0.9 GB) is fetched and its reader built for these cards (`--no-vision` leaves it out);
  `--parallel 4` writes several answers at once - off by default on one 16 GB card, where it measured slower, and 2
  across several GPUs.

Measured on one RX 9070 XT (16 GB, gfx1201, ROCm 7.1) with a Ryzen 7 9800X3D and 96 GB of DDR5, the config the setup
writes (64K context, drafting on, a 71 GB RAM tier): 256-token greedy answers at 27.5-40.9 tokens/s and 8K-16K prompts
read at 524-1,079 tokens/s, a 45 s load. The same PC on Q8_0: answers at 14-15 tokens/s and prompts at 73-315 tokens/s
(about 50 GB of its experts read from the SSD). The whole table, the load's numbers and the KL against the T4 build:
[AMD_SAGUARO.md](AMD_SAGUARO.md#qwen38-flash-next-on-the-saguaro-qfn-engine).

Its settings: [SETTINGS.md](SETTINGS.md#qwen38-flash-next-saguaro-qfn); the install:
[SETUP.md](SETUP.md#what-the-first-run-does).

## Qwen4 (saguaro-qfn)

**[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (Qwen; Apache 2.0; 35 B parameters, 3 B active - 8 of
256 experts and a shared one a token - plus a 20 B n-gram ("engram") embedding at layer 2 and a 2 B MTP layer; a native
1M context) on `saguaro-qfn`, from [unsloth's GGUFs](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), pinned and
sha256-checked: `./setup.sh --model qwen4-35b-a3b` (UD-Q4_K_XL, the default) or `--model qwen4-35b-a3b-ud-iq2_xxs`
and so on. The engine's kernels are compiled for this model's sizes and Qwen3.8-Flash-Next's alone - a Qwen4 of other sizes (a
dense one such as the old Qwen4-27B) is refused, so the catalog names none; a model is added to `tools/qwen4/models.json` only when the compiled engine
can run it (`tools/qwen4_dayone.py` converts a repo that has no GGUFs).

Each quant is a folder of two files: the model, and its n-gram table (`-00002-of-00002`, 11.5 GB for UD-IQ1_M to
UD-Q4_K_XL, 15.4 GB for the Q5 ones, 21.8 GB for UD-Q6_K_XL and UD-Q8_K_XL). The table is looked up a few rows a token:
it stays in RAM / the page cache and never takes VRAM - with too little RAM it is read from the SSD on demand. The
repo's `engram/` folder holds the same table at other precisions (BF16 41 GB, Q8_0 21.8 GB, ...) to swap in by hand;
no quant needs them.

**Drafting with DMTP (opt-in):** `./setup.sh --model qwen4-35b-a3b --draft dmtp` also downloads
[Piggy12/Qwen4-35B-A3B-dmtp](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) (Apache-2.0, 0.7 GB, pinned and
sha256-checked) into `<model folder>/DMTP`: the MTP block proposes the first draft and DMTP's 5-layer block drafter the
next six in one pass, a verify window of 8; the Models page's Drafting switches between it, MTP and none. One
conversation at a time (with `parallel` above 1 or a Mac the MTP drafts); a layer split runs DMTP too - every stage
captures the taps its layers produce and they are gathered to the drafter's card, the last stage's - falling back to
the MTP's own window where a stage cannot reach that card peer to peer. Drafting never changes
the tokens: the verify window decides every one. The drafter's own reference (`tools/qwen4_dmtp/dmtp_ref.py`) on greedy
answers of this quant: 3.99 tokens per verify step on code, 2.74 on prose, where the MTP's first draft alone gives 1.93 /
1.82 (the model card: HumanEval 3.82, Alpaca 2.62).

The setup's quant menu is a ladder, one row per card size (`--qwen4-quant <name>`, or `q4` / `q8`). The default is
UD-Q4_K_XL wherever RAM holds the experts the card does not, its n-gram table and 8 GB to spare - the CPU keeps this
3B-active model fast with most of its experts in RAM (one Tesla T4 with 70 % of them in pinned RAM writes 43.6
tokens/s); with less RAM the setup recommends the largest row RAM and VRAM hold, but never under UD-IQ3_XXS where
that runs - the sizes below it answer noticeably worse, so they are picked only where UD-IQ3_XXS cannot run
(UD-IQ1_M last) - and above the floor the page cache decides: a larger row is recommended even if some of its
experts are read from the SSD, as long as that share fits the page cache the PC can spare:

| Files | Download | Picked for | Quality |
| --- | ---: | --- | --- |
| UD-IQ1_M | 22.3 GB | 8 GB cards (part of it in RAM) | ~2.5 bits a weight |
| UD-IQ2_XXS | 23.4 GB | 12 GB cards | ~2.7 bits |
| UD-IQ2_M | 26.6 GB | 16 GB cards (T4, RX 9070 XT) | ~3.4 bits |
| UD-IQ3_XXS | 28.7 GB | 20 GB cards, whole | ~3.9 bits |
| **UD-Q4_K_XL** | 36.2 GB | 24 GB cards (P40), the default | ~5.7 bits |
| UD-Q6_K | 50.9 GB | 32 GB cards, whole | ~6.7 bits |
| Q8_0 ([ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), three files) | 49.0 GB | the most accurate; experts beside the card in RAM | KLD 0.036, 94.0 % same top token (ggml-org) |

Every other quant of unsloth's repo is taken by its name too (`--qwen4-quant UD-Q5_K_XL`).

Where each one fits (`python tools/qwen4_fit.py --table`; the files' sizes - VRAM: every expert on the card; VRAM + RAM:
the experts that do not fit computed on the CPU from RAM; slow (SSD): some experts read from the SSD; -: does not fit;
the 35B splits its layers across the cards when one card does not hold its experts):

| | 1x T4 | 2x T4 | 4x T4 | RX 9070 XT | Tesla P40 | M2 Max 32 GB |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| Qwen4-35B-A3B UD-IQ1_M (10.8 + 11.5 GB) | VRAM | VRAM | VRAM | VRAM | VRAM | VRAM |
| Qwen4-35B-A3B UD-IQ2_XXS (11.9 + 11.5 GB) | VRAM | VRAM | VRAM | VRAM | VRAM | VRAM |
| Qwen4-35B-A3B UD-IQ2_M (15.1 + 11.5 GB) | VRAM + RAM | VRAM | VRAM | VRAM + RAM | VRAM | VRAM |
| Qwen4-35B-A3B UD-IQ3_XXS (17.2 + 11.5 GB) | VRAM + RAM | VRAM | VRAM | VRAM + RAM | VRAM | VRAM |
| Qwen4-35B-A3B UD-Q4_K_XL (24.7 + 11.5 GB) | VRAM + RAM | VRAM | VRAM | VRAM + RAM | VRAM + RAM | VRAM + RAM |
| Qwen4-35B-A3B UD-Q6_K (29.2 + 21.8 GB) | VRAM + RAM | VRAM + RAM | VRAM | VRAM + RAM | VRAM + RAM | slow (SSD) |
| Qwen4-35B-A3B Q8_0 (37.5 + 11.5 GB) | VRAM + RAM | VRAM + RAM | VRAM | VRAM + RAM | slow (SSD) | slow (SSD) |

- **Engine:** Qwen4-35B-A3B runs on QFN's engine compiled for its sizes - `saguaro-qfn`, the one Qwen3.8-Flash-Next
  runs on; the compiled path is the only one (the q36 runtime driver is gone). The setup asks the engine
  (`saguaro-qfn --print-path <file>`: one JSON line - compiled or refused, with the reason) and stops if it says
  anything else. It takes its pack - one a quant, in `<model folder>/pack-<quant>` (`Qwen4-35B-A3B/pack-ud-iq3_xxs`,
  `pack-ud-q4_k_xl`) - and runs several conversations at once (`"parallel"`, the engine's `--batch`). The setup puts it
  on every card of a box of matching cards (4 T4s with clocks locked, UD-Q4_K_XL, 1.3.0: one chat 92 tokens/s with
  drafting, a 64K-token prompt read in 17.6 s - CHANGELOG 1.3.0); on mixed cards on the fewest that hold
  its experts - the best card alone, then one socket pair, then all of them - split by layers (the config's
  `"layer_split"`: in proportion to each card's VRAM, the last card - which runs the output head - taking fewer; each card
  keeps its layers' hottest experts and its layers' K/V, what VRAM does not hold is computed on the CPU from RAM;
  several conversations at once across the split, pipelined through the cards). What to set and what to expect: [TUNING.md](TUNING.md#qwen4-35b-a3b-on-several-gpus). Tesla T4s: lock
  their clocks for any layer split (`sudo nvidia-smi -lgc 1590,1590`, undo `-rgc`) - the setup says so. The engine is
  compiled for this model's sizes and Qwen3.8-Flash-Next's alone: a Qwen4 of other sizes is refused.
- **What it needs:** its context menu: 32768 to 1048576 tokens (its native 1M). The K/V is int8 (about 10 KB a
  position over the 10 attention layers) and pinned in RAM as a conversation fills; the setup writes
  `--kv-resident 32768`: the newest 32768 positions of each layer stay in VRAM (0.3 GB), the whole cache in pinned RAM
  (about 2.6 GB at 256K, 10.3 at 1M). The default context is the largest of the menu the quant runs at (its weights,
  the resident window and the buffers on the smallest card) and a full conversation's pinned K/V fits in the RAM the
  CPU's experts, the n-gram table and 8 GB leave - 1M on one T4 with 64 GB of RAM. Linux, NVIDIA (one GPU or a split
  across up to four for the 35B) or one AMD GPU. On a Mac the 35B runs on QFN's Metal engine, the same `saguaro-qfn`
  as Qwen3.8-Flash-Next, to its 1M with the K/V grown on demand in unified memory (see [METAL.md](METAL.md#qwen4)).
- **Saved conversations:** every turn is written to the model's `var/sessions` in the background (`--session-dir`,
  QFN's names and limits), a conversation another request displaces parks in RAM (`--conversation-cache-mib auto`,
  not below 1024 tokens), and a prompt read stops at the turn boundary to keep a restore point - the next turn goes on
  from its conversation's end or that point, from a session, the RAM cache or the disk. A stopped or paused answer
  or read keeps what it reached (PAUSE / priority from the server). The files hold the state as segments of the K/V
  layout and the split they were written with. They are a cache: files saved with another model, setting or engine
  version that changes the layout are deleted at the next start, and the conversation is read again from its text. A prompt read reports its
  own tokens and time (the read tok/s on the page and in `/metrics`); no live Turbo (the engine skips no experts) and
  `--calibrate` runs QFN's tuning on it (the PCIe share, the draft floor, the CPU workers, the MTP drafter on/off).
- **Thinking and tools:** Qwen's own template (`tokenizer-compat/chat_template.jinja`, also
  `tools/qwen4/chat_template.jinja`): `<think>` + reasoning + `</think>` with no separators; the levels are xhigh /
  high (its default) / low / off - every client's word maps onto them (`max` is xhigh, `medium` high, `none` / `off`
  thinking off). Tool calls are Qwen's `<function=...>` form; tool results are a `tool` turn of their own. Its
  tokenizer is tiktoken's (`ignore_merges`: the `qwen4` pre-tokenizer). Sampling: Qwen's thinking set (temperature
  1.0, top_p 0.95, top_k 20); with thinking off Qwen recommends temperature 0.7, top_p 0.8, presence_penalty 1.5 - set
  those in the chat settings, the server does not switch sampling by thinking mode.
- **Drafting and pictures:** the engine drafts with QFN's MTP drafter, built at load from the MTP block inside every
  unsloth quant (blk.40, `--mtp <shard 1>`, beside `--spec 3 --spec-min-p 0.5`); ggml-org's Q8_0 has none, so for it the
  setup downloads the drafter's own file (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`, 2 GB, `--mtp FILE`). Every backend drafts.
  Qwen's 12-07 updated MTP weights (unsloth's re-upload, "Update MTP weights (1207)" - the bytes the standalone
  `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` carries) load with `--mtp <file>`: on a 2x Tesla P40 split they measured +5-7 %
  decode on new code and about the same on edits, with no retuning (user report, issue #4).
  `--drafting off` leaves it out. Pictures are on: the setup downloads the vision tower (`mmproj-F16.gguf`, 0.9 GB) and
  builds the picture reader (vision-qfn) as for Qwen3.8-Flash-Next; the engine lends it room from its batch slots
  (`"parallel"` 2 or more) or, on one NVIDIA card answering one request at a time, from a `--vram-elastic` expert
  cache. A layout with neither (one AMD GPU or a split at `--parallel 1`) reads text only and the setup says so
  (`--parallel 2` brings the pictures back); `--no-vision` leaves them off.

## ERNIE-5.5-Flash

**[ERNIE-5.5-Flash-Preview](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview)** (Baidu; ~300 B parameters, 512
experts a layer, [Apache 2.0](../LICENSE.ernie55)) runs on the DeepSeek engine, `saguaro-ds4`: `./setup.sh --model
ERNIE-5.5-Flash` asks which of peasantsmith's Maya quants to get, by this PC's VRAM + RAM (or `--model
ernie-maya-s`, or `--ds4-quant ernie-xs / ernie-s / ernie-m`).  The setup runs `tools/ds4/pack_ernie55.py` over the
GGUF shards (the weights stay where they are) and writes `saguaro-ernie55.json`; what the engine's ernie path is and
what it measured is on its own page, [ERNIE55.md](ERNIE55.md).

| Files | VRAM + RAM | Runs on |
| --- | --- | --- |
| [ERNIE-5.5-Flash-Preview · Maya-XS](https://huggingface.co/peasantsmith/ERNIE-5.5-Flash-Preview-Maya-GGUF) (experts IQ1_S) | 65 GB | NVIDIA (CUDA), Linux; one GPU a layer (a `"gpu"` naming several cards splits the layers over them); the engine's HIP build too, as DeepSeek's, though no AMD run of ERNIE is measured yet; the experts that do not fit in VRAM are read from RAM and the SSD |
| [ERNIE-5.5-Flash-Preview · Maya-S](https://huggingface.co/peasantsmith/ERNIE-5.5-Flash-Preview-Maya-GGUF) (experts IQ2_XXS, FP8 dense) | 81 GB | the same, and the one measured: an RTX 5070 12 GB with 128 GB of RAM at 128K writes decode ~18-20 tok/s (~20.4-21.5 with an RX 6700 beside it) and prompts ~280-350 tok/s |
| [ERNIE-5.5-Flash-Preview · Maya-M](https://huggingface.co/peasantsmith/ERNIE-5.5-Flash-Preview-Maya-GGUF) (experts IQ3_S) | 127 GB | the same; for a PC with about 150 GB of VRAM + RAM; measured on a Tesla P40: 11.5 tokens/s writing, prompts 76 / 63 at 2K / 8K, a 35K prompt read at 51-67 tok/s by card and chunk - and the layer split over two P40s writes 12.9 with the reads unchanged ([#12](https://github.com/ksanislo/saguaro/issues/12), [#9](https://github.com/ksanislo/saguaro/issues/9), Bg983HjPD992) |

Text only, one request at a time; thinking on and off, tool calls, conversations kept.  Its context menu: 32768 to
1048576 tokens - up to a 1M context on the elastic caches ([ERNIE55.md §4](ERNIE55.md)); past the trained reach the
setup says plainly that the answer is extrapolation.  The shards are listed in
`tools/ds4/download_ernie55.json` once they are pinned; until then the setup takes a folder of them you already have
(`--model ERNIE-5.5-Flash --model-dir <their folder>`), which is also how the setup runs before those files are
offered.

## NemoChonk

**[NemoChonk](models/nemochonk.md)** (Mistral 5; [Mistral 5 Ecosystem Open-Weight License](../LICENSE.mistral5)) is
Mistral 5's mixture-of-experts family - **Nano** (95.2 B parameters, 6.7 B active a token) is what the setup offers;
**Flash** (422 B, 24 B active) is not offered in this release, no measured run of it on Saguaro's engine yet.  It
runs on Saguaro's model host, `saguaro-model`, on NVIDIA from Pascal (compute capability 6.1, a Tesla P40) and newer
and on AMD (ROCm); there is no Mac version.  Text only as the setup installs it - pictures need a picture file
added by hand, and the reader runs on the CPU - and an extra model: no PC's default moves to it.
Its speeds are on [SPEEDS.md](SPEEDS.md).  Its context menu: 32768 to 1048576 tokens - up to the trained 1 M, the
K/V int8 at every context.  What it is, the files and the figures: [its page](models/nemochonk.md).

## Muse Glimmer 1.5 30B

**[Muse Glimmer 1.5 30B](models/glimmer.md)** (Meta; Apache-2.0 with the Muse Glimmer Usage Policy) is a dense 27.8 B
model on Saguaro's model host, `saguaro-model`: `./setup.sh --model glimmer` (or `muse-glimmer-1.5-30b`) sets
it up.  It runs on NVIDIA from Pascal (compute capability 6.1 - the Tesla P40 on the engine's FP32 / DP4A kernels)
and newer, on AMD (ROCm) and on the Mac (Apple Silicon over Metal).  On NVIDIA and AMD it reads pictures
and video - the setup's default pack includes the model's 1.8 B vision tower (its picture file, streamed per encode)
and builds the picture reader; the other published packs and the Mac stay text only.  It is an extra model: no PC's
default moves to it.  Its speeds are on [SPEEDS.md](SPEEDS.md).  Its context menu: 32768 to 1048576 tokens - up to the
trained 1 M; on a Mac, up to the measured 262144.
What it is and the figures: [its page](models/glimmer.md).

## Every published file

Every file of the nine all-quants catalogs (part 1, [D-068](../ref/D-068.md)) - unsloth's and ISTA-DASLab's builds
beside the setup's own quants. The setup offers them as a tree: the curated picks with the recommendation for your
PC marked, then one branch per maker (`./saguaro.sh --setup --preview --all-text` prints the menu text for your PC);
`--quant` names any file directly and `--yes` takes the recommendation. One qualification: GLM's four UNLISTED
unsloth quants (UD-IQ1_S, UD-IQ2_XXS, UD-IQ3_XXS, UD-IQ4_XS) are held out of the setup's offering - never offered,
never recommended - until part B passes, so the table below lists all twelve of GLM's unsloth files while the tree
offers eight; `--model`/`--quant` by name still downloads a held one. A file the engine cannot run on a backend is
listed here as it is in the setup - not hidden, and not selectable there until the engine grows the path. The table
below is generated from the catalogs (`python3 tools/gen_models_tree_table.py --write`).

<!-- tree-table:begin (generated by tools/gen_models_tree_table.py --write; do not edit by hand) -->
| Model | Maker | File | GB | Publisher's score | Runs on |
| --- | --- | --- | --- | --- | --- |
| GLM-5.3-Flash | unsloth | [UD-IQ1_S](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) | 93.09 | - | NVIDIA, AMD |
| GLM-5.3-Flash | unsloth | [UD-IQ1_M](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) | 97.58 | - | NVIDIA, AMD |
| GLM-5.3-Flash | unsloth | [UD-IQ2_XXS](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) | 101.84 | - | NVIDIA, AMD |
| GLM-5.3-Flash | unsloth | [UD-Q2_K_XL](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) | 108.72 | - | NVIDIA, AMD |
| GLM-5.3-Flash | unsloth | [UD-IQ3_XXS](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) | 120.37 | - | NVIDIA, AMD |
| GLM-5.3-Flash | unsloth | [UD-Q3_K_XL](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) | 147.54 | - | NVIDIA, AMD |
| GLM-5.3-Flash | unsloth | [UD-IQ4_XS](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) | 156.82 | - | NVIDIA, AMD |
| GLM-5.3-Flash | unsloth | [UD-Q4_K_XL](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) | 199.71 | - | NVIDIA, AMD |
| GLM-5.3-Flash | unsloth | [UD-Q5_K_XL](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) | 240.31 | - | NVIDIA, AMD |
| GLM-5.3-Flash | unsloth | [UD-Q6_K_XL](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) | 291.83 | - | NVIDIA, AMD |
| GLM-5.3-Flash | unsloth | [Q8_0](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) | 340.98 | - | NVIDIA, AMD |
| GLM-5.3-Flash | unsloth | [BF16](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) | 641.64 | - | NVIDIA (slow path), AMD (slow path) |
| Qwen3.8-Flash-Next | unsloth | [UD-IQ1_S](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 66.38 | - | NVIDIA, AMD, Apple |
| Qwen3.8-Flash-Next | unsloth | [UD-IQ1_M](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 68.01 | - | NVIDIA, AMD, Apple |
| Qwen3.8-Flash-Next | unsloth | [UD-Q2_0](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 70.55 | - | NVIDIA, AMD, Apple |
| Qwen3.8-Flash-Next | unsloth | [UD-IQ2_XS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 75.83 | - | NVIDIA, AMD, Apple |
| Qwen3.8-Flash-Next | unsloth | [UD-Q2_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 79.58 | - | NVIDIA, AMD, Apple |
| Qwen3.8-Flash-Next | unsloth | [UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 83.63 | - | NVIDIA, AMD, Apple |
| Qwen3.8-Flash-Next | unsloth | [UD-Q3_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 89.46 | - | NVIDIA, AMD, Apple |
| Qwen3.8-Flash-Next | unsloth | [UD-IQ4_XS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 93.67 | - | NVIDIA, AMD, Apple |
| Qwen3.8-Flash-Next | unsloth | [UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 111.33 | - | NVIDIA, AMD, Apple |
| Qwen3.8-Flash-Next | unsloth | [UD-Q5_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 158.29 | - | Apple |
| Qwen3.8-Flash-Next | unsloth | [UD-Q6_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 169.17 | - | Apple |
| Qwen3.8-Flash-Next | unsloth | [Q8_0](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 188.23 | - | NVIDIA, AMD, Apple |
| Qwen3.8-Flash-Next | unsloth | [BF16](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 354.03 | - | not verified yet |
| Qwen3.8-Flash-Next | ISTA-DASLab | [IQ1_M](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) | 58.41 | SWE-bench Verified 79.20 (95.7% of base 82.80); LCB v6 87.43 (100.0%) | NVIDIA, AMD, Apple |
| Qwen3.8-Flash-Next | ISTA-DASLab | [Q2_0](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | 66.42 | 101.4% of base (ZS avg 78.00 of 76.94) | NVIDIA, AMD, Apple |
| Qwen3.8-Flash-Next | ISTA-DASLab | [IQ2_XS](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | 68.03 | 100.3% (77.16) | NVIDIA, AMD, Apple |
| Qwen3.8-Flash-Next | ISTA-DASLab | [IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | 75.84 | 100.4% (77.23) | NVIDIA, AMD, Apple |
| Qwen3.8-Flash-Next | ISTA-DASLab | [IQ3_S](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | 83.62 | task avg 93.26 against the base's 93.12 | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-IQ1_S](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 21.27 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-IQ1_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 22.35 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-IQ2_XXS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 23.4 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-IQ2_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 24.47 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-IQ2_S](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 25.54 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-IQ2_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 26.61 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-Q2_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 27.68 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 28.74 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-IQ3_S](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 29.81 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-Q3_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 30.88 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 32.04 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-IQ4_NL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 33.1 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-Q4_K_S](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 34.18 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-Q4_K_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 35.18 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 36.24 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-Q5_K_S](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 41.26 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-Q5_K_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 42.38 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-Q5_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 43.2 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-Q6_K](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 50.95 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-Q6_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 52.21 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [Q8_0](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 59.99 | - | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | unsloth | [UD-Q8_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 62.29 | - | not verified yet |
| Qwen4-35B-A3B | unsloth | [BF16](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 112.81 | - | not verified yet |
| Qwen4-35B-A3B | ISTA-DASLab | [IQ2_S](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 13.39 | 95.3% of base (task avg 72.31 of 75.91, 5 benchmarks) | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | ISTA-DASLab | [Q2_K_XL](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 14.46 | 96.0% (72.88) | not verified yet |
| Qwen4-35B-A3B | ISTA-DASLab | [Q3_K_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 14.46 | 96.9% (76.97 of 79.44, 4 benchmarks) | not verified yet |
| Qwen4-35B-A3B | ISTA-DASLab | [IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 15.54 | 100.2% (76.08) | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | ISTA-DASLab | [IQ3_S](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 16.61 | 98.4% (74.67) | NVIDIA, AMD, Apple |
| Qwen4-35B-A3B | ISTA-DASLab | [Q3_K](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 16.61 | 99.8% (79.26) | not verified yet |
| Qwen4-35B-A3B | ISTA-DASLab | [Q3_K_XL](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 18.77 | 99.6% (79.16) | not verified yet |
| Qwen4-35B-A3B | ISTA-DASLab | [Q4_K_S](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 20.92 | 100.6% (79.91) | not verified yet |
| DeepSeek-V4.1-Flash-1017 | unsloth | [UD-IQ1_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) | 232.98 | - | NVIDIA, AMD |
| DeepSeek-V4.1-Flash-1017 | unsloth | [UD-IQ1_M](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) | 250.4 | - | NVIDIA, AMD |
| DeepSeek-V4.1-Flash-1017 | unsloth | [UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) | 300.48 | - | NVIDIA, AMD |
| DeepSeek-V4.1-Flash-1017 | unsloth | [UD-Q2_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) | 334.79 | - | NVIDIA, AMD |
| DeepSeek-V4.1-Flash-1017 | unsloth | [UD-IQ3_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) | 394.74 | - | NVIDIA, AMD |
| DeepSeek-V4.1-Flash-1017 | unsloth | [UD-IQ3_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) | 423.63 | - | NVIDIA, AMD |
| DeepSeek-V4.1-Flash-1017 | unsloth | [UD-Q3_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) | 485.07 | - | not verified yet |
| DeepSeek-V4.1-Flash-1017 | unsloth | [UD-Q4_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) | 500.71 | - | not verified yet |
| DeepSeek-V4.1-Flash-1017 | unsloth | [UD-Q8_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) | 508.38 | - | not verified yet |
| DeepSeek-V4.1-Flash-1017 | ISTA-DASLab | [IQ2_XXS](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF) | 72.12 | SWE-bench Verified 77.00 (94.8% of base 81.20); LCB v6 88.57 (98.7%) | NVIDIA, AMD |
| DeepSeek-V4.1-Flash-1017 | ISTA-DASLab | [IQ1_M](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) | 120.72 | 98.7% of base (task avg 92.32 of 93.54) | NVIDIA, AMD |
| DeepSeek-V4.1-Flash-1017 | ISTA-DASLab | [IQ2_XXS](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) | 138.24 | 100.0% (93.54) | NVIDIA, AMD |
| DeepSeek-V4.1-Flash-1017 | ISTA-DASLab | [IQ2_XS](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) | 155.23 | 99.8% (93.37) | NVIDIA, AMD |
| DeepSeek-V4.1-Flash-1214 | unsloth | [UD-IQ1_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | 232.98 | - | NVIDIA, AMD |
| DeepSeek-V4.1-Flash-1214 | unsloth | [UD-IQ1_M](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | 250.4 | - | NVIDIA, AMD |
| DeepSeek-V4.1-Flash-1214 | unsloth | [UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | 300.48 | - | NVIDIA, AMD |
| DeepSeek-V4.1-Flash-1214 | unsloth | [UD-Q2_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | 334.79 | - | NVIDIA, AMD |
| DeepSeek-V4.1-Flash-1214 | unsloth | [UD-IQ3_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | 394.74 | - | NVIDIA, AMD |
| DeepSeek-V4.1-Flash-1214 | unsloth | [UD-IQ3_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | 423.63 | - | NVIDIA, AMD |
| DeepSeek-V4.1-Flash-1214 | unsloth | [UD-Q3_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | 491.21 | - | not verified yet |
| DeepSeek-V4.1-Flash-1214 | unsloth | [UD-Q4_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | 506.85 | - | not verified yet |
| DeepSeek-V4.1-Flash-1214 | unsloth | [UD-Q8_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | 508.38 | - | not verified yet |
| DeepSeek-V4.1-Flash-1214 | unsloth | [Q8_0](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | 514.52 | - | not verified yet |
| DeepSeek-V4.1-Flash-1214 | unsloth | [BF16](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | 698.85 | - | not verified yet |
| DeepSeek-V4.1-Flash-1214 | ISTA-DASLab | [IQ1_S](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | 103.84 | 98.9% of base (task avg 92.81 of 93.83) | not verified yet |
| DeepSeek-V4.1-Flash-1214 | ISTA-DASLab | [IQ1_M](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | 121.04 | 100.2% (94.00) | NVIDIA, AMD |
| DeepSeek-V4.1-Flash-1214 | ISTA-DASLab | [IQ2_XXS](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | 138.81 | 99.7% (93.52) | NVIDIA, AMD |
| MiniMax-M3.1-Flash | unsloth | [UD-IQ1_M](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF) | 129.36 | - | NVIDIA, AMD |
| MiniMax-M3.1-Flash | unsloth | [UD-IQ2_XXS](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF) | 134.95 | - | NVIDIA, AMD |
| MiniMax-M3.1-Flash | unsloth | [UD-Q2_K_XL](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF) | 143.91 | - | NVIDIA, AMD |
| MiniMax-M3.1-Flash | unsloth | [UD-IQ3_XXS](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF) | 160.05 | - | NVIDIA, AMD |
| MiniMax-M3.1-Flash | unsloth | [UD-IQ3_S](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF) | 175.45 | - | not verified yet |
| MiniMax-M3.1-Flash | unsloth | [UD-Q3_K_XL](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF) | 193.95 | - | not verified yet |
| MiniMax-M3.1-Flash | unsloth | [UD-Q4_K_XL](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF) | 249.4 | - | not verified yet |
| MiniMax-M3.1-Flash | unsloth | [UD-Q8_K_XL](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF) | 259.08 | - | not verified yet |
| Inkling-2-Mini | unsloth | [UD-IQ1_S](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 7.76 | mean KLD 0.0911 vs UD-Q8_K_XL, 89.4% same top token | NVIDIA, AMD |
| Inkling-2-Mini | unsloth | [UD-IQ1_M](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 8.02 | 0.0867, 90.2% | NVIDIA, AMD |
| Inkling-2-Mini | unsloth | [UD-IQ2_XXS](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 8.49 | 0.0726, 90.6% | NVIDIA, AMD |
| Inkling-2-Mini | unsloth | [UD-Q2_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 9.14 | 0.0595, 91.6% | NVIDIA, AMD |
| Inkling-2-Mini | unsloth | [UD-IQ3_XXS](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 11.66 | 0.0269, 94.7% | NVIDIA, AMD |
| Inkling-2-Mini | unsloth | [UD-Q3_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 13.63 | 0.0174, 96.3% | NVIDIA, AMD |
| Inkling-2-Mini | unsloth | [UD-IQ4_XS](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 15.73 | 0.0109, 97.7% | NVIDIA, AMD |
| Inkling-2-Mini | unsloth | [UD-Q4_K_M](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 16.61 | 0.0108, 97.9% | NVIDIA, AMD |
| Inkling-2-Mini | unsloth | [UD-Q4_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 17.63 | 0.0107, 98.0% | NVIDIA, AMD |
| Inkling-2-Mini | unsloth | [UD-Q8_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 22.87 | the reference | NVIDIA, AMD |
| Inkling-2-Mini | ISTA-DASLab | [IQ2_S](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) | 8.98 | 94.3% of base (task avg 83.52 of 88.61) | NVIDIA, AMD |
| Inkling-2-Mini | ISTA-DASLab | [Q2_K_XL](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) | 9.79 | 98.0% (86.83) | NVIDIA, AMD |
| Inkling-2-Mini | ISTA-DASLab | [IQ3_XXS](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) | 10.61 | 97.7% (86.59) | NVIDIA, AMD |
| Inkling-2-Mini | ISTA-DASLab | [IQ3_S](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) | 11.43 | 99.2% (87.86) | NVIDIA, AMD |
| Muse-Glimmer-1.5-30B | unsloth | [UD-IQ2_XXS](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 10.74 | - | NVIDIA, AMD |
| Muse-Glimmer-1.5-30B | unsloth | [UD-IQ2_XS](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 11.51 | - | NVIDIA, AMD |
| Muse-Glimmer-1.5-30B | unsloth | [UD-IQ2_M](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 12.25 | - | NVIDIA, AMD |
| Muse-Glimmer-1.5-30B | unsloth | [UD-Q2_K_XL](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 12.44 | - | NVIDIA, AMD |
| Muse-Glimmer-1.5-30B | unsloth | [UD-IQ3_XXS](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 13.12 | - | NVIDIA, AMD |
| Muse-Glimmer-1.5-30B | unsloth | [UD-IQ3_M](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 13.35 | - | NVIDIA, AMD |
| Muse-Glimmer-1.5-30B | unsloth | [UD-Q3_K_XL](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 14.12 | - | NVIDIA, AMD |
| Muse-Glimmer-1.5-30B | unsloth | [UD-IQ4_XS](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 15.68 | - | NVIDIA, AMD |
| Muse-Glimmer-1.5-30B | unsloth | [UD-Q4_K_XL](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 15.69 | - | NVIDIA, AMD |
| Muse-Glimmer-1.5-30B | unsloth | [NVFP4](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 16.36 | - | not verified yet |
| Muse-Glimmer-1.5-30B | unsloth | [UD-Q5_K_M](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 19.19 | - | NVIDIA, AMD |
| Muse-Glimmer-1.5-30B | unsloth | [UD-Q5_K_L](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 19.77 | - | NVIDIA, AMD |
| Muse-Glimmer-1.5-30B | unsloth | [UD-Q5_K_XL](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 21.78 | - | NVIDIA, AMD |
| Muse-Glimmer-1.5-30B | unsloth | [UD-Q6_K_XL](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 26.25 | - | NVIDIA, AMD |
| Muse-Glimmer-1.5-30B | unsloth | [Q8_0](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 29.61 | - | NVIDIA, AMD |
| Muse-Glimmer-1.5-30B | unsloth | [BF16](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 55.73 | - | NVIDIA, AMD |
| Muse-Glimmer-1.5-30B | ISTA-DASLab | [IQ2_XS](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) | 10.99 | 95.9% of base (task avg 90.09 of 93.93) | not verified yet |
| Muse-Glimmer-1.5-30B | ISTA-DASLab | [IQ2_S](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) | 11.81 | 98.1% (92.15) | not verified yet |
| Muse-Glimmer-1.5-30B | ISTA-DASLab | [IQ3_XXS](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) | 12.63 | 99.7% (93.66) | not verified yet |
| Muse-Glimmer-1.5-30B | ISTA-DASLab | [IQ3_S](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) | 13.44 | 98.8% (92.80) | not verified yet |
| NemoChonk-Nano-95B-A7B-Preview | unsloth | [UD-IQ2_XXS](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | 26.76 | - | NVIDIA, AMD, CPU |
| NemoChonk-Nano-95B-A7B-Preview | unsloth | [UD-Q2_K_XL](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | 38.33 | - | NVIDIA, AMD, CPU |
| NemoChonk-Nano-95B-A7B-Preview | unsloth | [UD-IQ3_XXS](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | 41.4 | - | NVIDIA, AMD, CPU |
| NemoChonk-Nano-95B-A7B-Preview | unsloth | [UD-Q3_K_XL](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | 49.91 | - | NVIDIA, AMD, CPU |
| NemoChonk-Nano-95B-A7B-Preview | unsloth | [UD-Q4_K_XL](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | 53.38 | - | NVIDIA, AMD, CPU |
| NemoChonk-Nano-95B-A7B-Preview | unsloth | [UD-Q8_K_XL](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | 58.02 | - | NVIDIA, AMD, CPU |
| NemoChonk-Nano-95B-A7B-Preview | ISTA-DASLab | [IQ2_XXS](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) | 28.14 | 95.8% (82.29) | not verified yet |
| NemoChonk-Nano-95B-A7B-Preview | ISTA-DASLab | [IQ2_XS](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) | 31.09 | 95.0% (81.62) | not verified yet |
| NemoChonk-Nano-95B-A7B-Preview | ISTA-DASLab | [IQ2_S](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) | 34.05 | 98.7% (84.77) | not verified yet |
| NemoChonk-Nano-95B-A7B-Preview | ISTA-DASLab | [IQ3_XXS](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) | 37.01 | 99.8% (85.69) | NVIDIA, AMD, CPU |
| NemoChonk-Nano-95B-A7B-Preview | ISTA-DASLab | [IQ3_S](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) | 39.97 | 99.9% of base (task avg 85.76 of 85.88) | NVIDIA, AMD, CPU |
<!-- tree-table:end -->

## Community quants of GLM-5.3-Flash

These also run on Saguaro:

| Model | Size | How | Notes |
| --- | ---: | --- | --- |
| [EXL3 3.05 bpw](https://huggingface.co/turboderp/GLM-5.3-Flash-exl3/tree/3.05bpw) by turboderp | 125.3 GB | in the setup: `--model EXL3-3.05bpw` | NVIDIA, and AMD; tested on Linux, not measured against the FP8 model |
| [EXL3 4.05 bpw](https://huggingface.co/turboderp/GLM-5.3-Flash-exl3/tree/4.05bpw) by turboderp | 165.2 GB | in the setup: `--model EXL3-4.05bpw` | NVIDIA, and AMD; not measured against the FP8 model |

## Quality

A quant trades size for how close it stays to the original model, and each one is measured by whoever made it:

- **Qwen3.8-Flash-Next:** unsloth's UD-Q4_K_XL and Q8_0, the GSQ-RCO and Coder quants and CYBER-FROST are the community's own; their
  model cards say how they were made. UD-Q4_K_XL is the default and Q8_0 the closest to the original. A ~250 GB
  full-precision reference cannot run on these boxes, so each quant's number here is a task score on a fixed question
  set: run [tools/quality_score.py](../tools/quality_score.py) against each quant's server with the same set (your own
  file - no copyrighted question text ships) and the scores come out with a 95 % confidence interval.
- **GLM, DeepSeek and MiniMax Maya quants** are Project Maya's: their numbers are on each model's
  [card](https://huggingface.co/peasantsmith), the GLM ones in [MAYA-S](../bench/results/MAYA-S.md),
  [MAYA-S24](../bench/results/MAYA-S24.md), [MAYA-M](../bench/results/MAYA-M.md) and [MAYA-L](../bench/results/MAYA-L.md).
- **The engines:** a change that cannot be exact is checked against the model's own spread, where the engine can report
  it ([docs/DIVERGENCE.md](DIVERGENCE.md) says which changes are exact and which are not).
