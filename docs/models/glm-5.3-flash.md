# GLM-5.3-Flash

**[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)** (zai-org) is a mixture of experts: 321 B
parameters, about 18 B active for each token, with a context of up to 1M tokens. It runs on Saguaro's first
engine, `saguaro-glm`.

- **Machines:** NVIDIA from Pascal (Tesla P40 / P100, GTX 10) on, up to 16 cards; AMD (HIP) on Linux; Apple
  Silicon over Metal, in the GGUF quants, to 131072 tokens. The EXL3 quants run on NVIDIA and AMD only.
- **Pictures and text:** it reads pictures, with its own vision encoder. The setup asks for it unless you say
  `--no-vision`.
- **Speed:** writing / reading in tokens/s: 17.3 / 364 on 4x Tesla T4 (Maya-L), 19.5 / 179 on 2x Tesla P40 (Maya-S24).
  All figures: [SPEEDS.md](../SPEEDS.md).
- **The default file** is GLM-5.3 · Maya-S. The setup recommends a size for your PC, Maya-S24 on cards of 24 GB
  or less. Pick it with `./setup.sh --model glm-maya-s`.

Back to [the models](../MODELS.md) and the [README](../../README.md).

## What it is

45 layers, most of them linear-attention layers with one sparse-attention layer in four. Each token picks 8 of
288 experts, plus one shared expert. The first three layers are dense. The model keeps an MTP block that drafts
tokens ahead, and the setup can instead use a small DFlash2 drafter where that is faster on your PC.

The study behind the engine, with every number, is [GLM5-FLASH.md](../GLM5-FLASH.md); the settings live in
[SETTINGS.md](../SETTINGS.md).

## The licence

**MIT.** Use, modify, redistribute and sell it, keeping the copyright and licence notice. Read the licence in
the model's repository before you use it.

## The files

Project Maya's quants, made from Z.ai's FP8 release. Each keeps the model's MTP block. The picture encoder
(1.14 GB) comes with every file.

| File | Setup id | Download | Made for |
| --- | --- | ---: | --- |
| **GLM-5.3 · Maya-S** | `glm-maya-s` | 96.5 GB | smaller memory pools (RAM and VRAM together) |
| GLM-5.3 · Maya-S24 | `glm-maya-s24` | 94.7 GB | cards of 24 GB or less (4-bit attention, decode +14%) |
| GLM-5.3 · Maya-XS | `glm-maya-xs` | 73.4 GB | 64 GB of RAM and a 24 GB card, at 128K context |
| GLM-5.3 · Maya-M | `glm-maya-m` | 116 GB | a bigger memory pool; calibrated toward tool calls and front-end code |
| GLM-5.3 · Maya-M-Derisked | `glm-maya-m-derisked` | 116 GB | Maya-M with a weight edit that reduces blanket refusals |
| GLM-5.3 · Maya-L | `glm-maya-l` | 156.3 GB | the biggest memory pools |

The setup also offers turboderp's EXL3 3.05 bpw (125.3 GB) and EXL3 4.05 bpw (165.2 GB), read in place from
their safetensors. Their 4.10 bpw sibling and unsloth's UD quants are not offered; name them by hand with
`--model EXL3-sc_4.10bpw` or `--gguf-dir`, and Saguaro is not measured with them. Against the FP8 model, Maya-S
keeps 97.9% of its zero-shot accuracy and picks the same next token 83% of the time; Maya-L keeps 99.2% and
90%. The measurements are in [MAYA-S](../../bench/results/MAYA-S.md) and its siblings.

## Where the experts live

The experts take most of the model. The most-used ones sit in the cards' memory, the rest in RAM, and what
RAM cannot hold is read from the SSD. The size you pick decides how much fits, and more memory is faster.

## Context

The menu runs from 8192 to 1048576 tokens, GLM-5.3-Flash's own reach. The caches are elastic: a context not in
use costs nothing at the load. The setup asks for 1048576 on Maya-L, 131072 on Maya-XS, and 32768 on the
others. On a Mac the menu stops at 131072. New setups keep each attention layer's cache in RAM with a window of
it in VRAM (`--kv-streaming on`), so the VRAM holds more experts - at 512K on an RTX 3090, prompts 4-9x faster
and decode +5%; 1M context fits one 3090.

## Several cards

The layers split over up to 16 cards, all of them used by default. Several requests at once (`--parallel 4`,
up to 8) share the dense weights, so their answers add up faster than one after another. Each extra request
keeps its own context in VRAM, so a few fewer experts fit there. In tokens per second for all of them together,
against the same questions one after another: x1.41 for two and x1.35 for four on a V100 that streams most of
Maya-S's experts from RAM, x1.67 for two and x2.02 for four on a Gorgon Halo (Radeon 8065S, 160 GB for the GPU)
that holds every expert in GPU memory. The more of the model VRAM holds, the more it gains.

## Thinking and sampling

- **Thinking:** Off, Low, High or Max. The default is **Max**. Maya-XS uses a thinking budget of 8192 tokens.
- **Sampling defaults** (the model's own): temperature 1.0, top_p 0.95. Maya-XS uses temperature 0.7, top_p
  0.95 and min_p 0.05.
- **Tool calls** work through the OpenAI- and Anthropic-compatible APIs, as for the other models.
- **Drafting:** the model's MTP block by default, or a DFlash2 drafter (`--draft dflash2`, NVIDIA RTX 30 /
  A100 and newer, and one AMD Ryzen AI Max APU). A speed calibration keeps it only where it is faster on
  your PC. Maya-L +44% on nine GPUs and +12% on two (against the MTP block), +19% on one RTX 3090, +9% on a
  Radeon 8060S with unsloth's UD-IQ2_XXS. The drafter's licence is non-commercial (CC BY-NC-ND 4.0).
- **Turbo** is available, as a lossy speed mode that trades quality for speed; it is off unless a chat
  opts in.

## Not supported yet

- The EXL3 quants on a Mac.
- Accuracy figures for Maya-M-Derisked: not measured yet.

