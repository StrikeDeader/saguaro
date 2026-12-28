# The models

Saguaro runs the eleven models in the table below. Each model has a page of its own with its files, what it
needs and what is special about it; the sections below are short paragraphs pointing at them. The setup offers
[Muse Glimmer 1.5 30B](models/glimmer.md) on NVIDIA, AMD and the Mac, and [NemoChonk Nano](models/nemochonk.md), text
only, on NVIDIA and AMD.
The measured speeds of every model on every machine are on one screen: [SPEEDS.md](SPEEDS.md).
Back to the [README](../README.md).

- [All models at a glance](#all-models-at-a-glance)
- [How the quants are named](#how-the-quants-are-named)
- [GLM-5.3-Flash](models/glm-5.3-flash.md)
- [DeepSeek-V4.1-Flash-1017](models/deepseek-v4.1-flash.md)
- [MiniMax-M3.1-Flash](models/minimax-m3.1-flash.md)
- [Hy4-Flash](models/hy4-flash.md)
- [Ling-3.2-air](models/ling-3.2-air.md)
- [Inkling 2 Mini](models/inkling-2-mini.md)
- [Qwen3.8-Flash-Next](models/qwen3.8-flash-next.md)
- [Qwen4-35B-A3B](models/qwen4-35b-a3b.md)
- [ERNIE-5.5-Flash](models/ernie-5.5-flash.md)
- [NemoChonk](models/nemochonk.md)
- [Muse Glimmer 1.5 30B](models/glimmer.md)
- [Community quants of GLM-5.3-Flash](#community-quants-of-glm-53-flash)
- [Quality](#quality)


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
| **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)**<br><sub>Qwen · Apache 2.0 · 35 B, 3 B active · up to 1M context · reads pictures · several conversations at once</sub> | `saguaro-qfn`<br><sub>QFN's engine</sub> | **UD-Q4_K_XL** (default) · unsloth's UD ladder from UD-IQ1_S to UD-Q8_K_XL · ggml-org's Q8_0 | per quant [its page](models/qwen4-35b-a3b.md) (UD-Q4_K_XL: 24.7 GB + the 11.5 GB n-gram table) | one 16 GB card and RAM, or a layer split over up to four NVIDIA cards | Pascal (2x Tesla P40 measured, [BENCHMARKS.md](BENCHMARKS.md)) and newer, Linux; Apple Silicon over Metal ([METAL.md](METAL.md#qwen4)) | runs on one AMD GPU (RX 9070 XT, [SPEEDS.md](SPEEDS.md)) | yes | `qwen4-35b-a3b` / `qwen4-35b-a3b-<quant>` |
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
setup offers community-provided ones of most models. Each model's files, drafters, pictures and options are on
its own page.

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

[GLM-5.3-Flash](models/glm-5.3-flash.md) - zai-org's 321 B mixture of experts (about 18 B active per token, up to 1M context) on Saguaro's first engine, `saguaro-glm`: Project Maya's quants from the FP8 release, plus turboderp's EXL3 files. Its files, what it needs and what is special about it: [its page](models/glm-5.3-flash.md).

## DeepSeek-V4.1-Flash-1017

[DeepSeek-V4.1-Flash-1017](models/deepseek-v4.1-flash.md) - DeepSeek's 748 B mixture of experts (up to 1M context) on its own engine, `saguaro-ds4`: unsloth's UD GGUFs first, then Project Maya's quants, LibertAIDAI's EXL3 and the abliterated GGUFs. Its files, what it needs and what is special about it: [its page](models/deepseek-v4.1-flash.md).

## MiniMax-M3.1-Flash

[MiniMax-M3.1-Flash](models/minimax-m3.1-flash.md) - MiniMax's 428 B mixture of experts (23 B active per token, up to 1M context) on its own engine, `saguaro-mm3`: Project Maya's Maya-XS and Maya-S and Mia-AiLab's EXL3 3.5 bpw. Its files, what it needs and what is special about it: [its page](models/minimax-m3.1-flash.md).

## Hy4-Flash

[Hy4-Flash](models/hy4-flash.md) - Tencent's 220 B mixture of experts (512 experts a layer, 16 run a token) on its own engine, `saguaro-hy4`, in Project Maya's GGUF quants - made for four equal 16 GB cards. Its files, what it needs and what is special about it: [its page](models/hy4-flash.md).

## Ling-3.2-air

[Ling-3.2-air](models/ling-3.2-air.md) - inclusionAI's mixture of experts (42 layers, 512 experts a layer of which 8 run a token, trained reach 262,144 tokens) on its own engine, `saguaro-ling`, in Project Maya's GGUF quants, read in place. Its files, what it needs and what is special about it: [its page](models/ling-3.2-air.md).

## Inkling 2 Mini

[Inkling 2 Mini](models/inkling-2-mini.md) - Thinking Machines' 26 B looped mixture of experts (8 of 128 experts a token) on its own engine, `saguaro-ik2`, from unsloth's UD-Q4_K_XL GGUF or Strata's SQ packs - the model for one or two 16 GB cards. Its files, what it needs and what is special about it: [its page](models/inkling-2-mini.md).

## Qwen3.8-Flash-Next (saguaro-qfn)

[Qwen3.8-Flash-Next](models/qwen3.8-flash-next.md) - Qwen's 125 B mixture of experts (10 of 512 experts a token, up to 1M context) on `saguaro-qfn`, the engine from Strata: unsloth's UD and Q8_0 GGUFs, IST-DASLab's GSQ-RCO quants and Blackfrost-AI's CYBER-FROST fine-tune as a quant of its own. Its files, what it needs and what is special about it: [its page](models/qwen3.8-flash-next.md).

## Qwen4 (saguaro-qfn)

[Qwen4-35B-A3B](models/qwen4-35b-a3b.md) - Qwen's 35 B mixture of experts (3 B active, up to 1M context) on the same `saguaro-qfn` engine, from unsloth's GGUF ladder and ggml-org's Q8_0, with the 20 B n-gram table beside every quant. Its files, what it needs and what is special about it: [its page](models/qwen4-35b-a3b.md).

## ERNIE-5.5-Flash

[ERNIE-5.5-Flash](models/ernie-5.5-flash.md) - Baidu's ~300 B mixture of experts (512 experts a layer, 10 picked a token) on the DeepSeek engine, `saguaro-ds4`, in Project Maya's Maya-XS / Maya-S / Maya-M GGUF quants. Its files, what it needs and what is special about it: [its page](models/ernie-5.5-flash.md).

## NemoChonk

[NemoChonk Nano](models/nemochonk.md) - Mistral 5's mixture-of-experts family on Saguaro's model host, `saguaro-model`: Nano (95.2 B, 6.7 B active) is what the setup offers; Flash (422 B) is not offered in this release, no measured run on Saguaro's engine yet. Its files, what it needs and what is special about it: [its page](models/nemochonk.md).

## Muse Glimmer 1.5 30B

[Muse Glimmer 1.5 30B](models/glimmer.md) - Meta's dense 27.8 B model (no experts, up to 1M context) on Saguaro's model host, `saguaro-model`, in the published INT4 Q4_K, UD and Q8_0 packs. The default pack reads pictures and video on NVIDIA and AMD; the other packs and the Mac are text only. Its files, what it needs and what is special about it: [its page](models/glimmer.md).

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
