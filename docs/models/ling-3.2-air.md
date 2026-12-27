# Ling-3.2-air

**[Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air)** (inclusionAI) is a mixture-of-experts model of
about 128 B parameters: 42 layers - 35 with a constant-size recurrent state, 7 with a latent KV cache - of which 40
route over 512 experts a layer, 8 a token. It reads pictures, takes up to several conversations at once on one GPU,
and runs on Saguaro's own `saguaro-ling` engine.

- **Pictures and text:** it reads pictures. The setup downloads the model's vision file (0.9 GB) beside the model; the engine borrows VRAM
  only while a picture is read. `--no-vision` leaves pictures off.
- **Machines:** NVIDIA from Pascal (compute capability 6.1) and newer, Linux and Windows: the Tesla P40 /
  GTX 10 take the engine's FP32 / DP4A kernels, the Tesla T4 and newer the tensor-core ones. AMD on one RDNA 3 / 3.5
  / 4 GPU (Radeon RX 7000 / 9000, a Ryzen AI Max APU) under Linux, measured on an RX 9070 XT. No Mac.
- **Speed:** with Maya-S, writing / reading in tokens/s: 4x Tesla T4 32.0 at a 131,072-token context (25.2 with
  drafting off); RX 9070 XT 37.5 / 1806 at its 32K context - that read is a 2K prompt. All figures:
  [SPEEDS.md](../SPEEDS.md).
- **The default file:** there is no fixed default - the setup takes the largest size that fits (see The files). Pick Ling-3.2-air in the setup's model list, or run
  `./saguaro.sh --setup --model ling-3.2-air-maya-s` (`--setup --backend hip --model ling-3.2-air-maya-s` on an
  AMD GPU).

Back to [the models](../MODELS.md) and the [README](../../README.md).

## What it is

A hybrid: 35 of the 42 layers carry a constant-size recurrent state instead of a KV cache, and 7 carry a latent one -
the conversation's memory of those layers stays small whatever its length. 40 layers route a token over 512 experts,
8 of them. The model has its own MTP draft block, where the file carries it.

## The licence

**MIT.** Use, modification, redistribution and commercial use are allowed, with the copyright notice kept. Read the
model's repository licence before you use it.

## The files

Saguaro makes no quant of its own. It reads Project Maya's published GGUF quants
([peasantsmith/Ling-3.2-air-Maya-GGUF](https://huggingface.co/peasantsmith/Ling-3.2-air-Maya-GGUF)), pinned to a
commit and checked by size and sha256, in place - no pack. There is no fixed default: the setup takes the largest
size whose file and cache fit this PC's VRAM and RAM without reading experts from the SSD.

| File | Quant | Size | |
| --- | --- | ---: | --- |
| Ling-3.2-air · Maya-S (`ling-3.2-air-maya-s`) | IQ2_XXS | 36.9 GB | about 48 GB of VRAM + RAM at the full 262K context |
| Ling-3.2-air · Maya-M (`ling-3.2-air-maya-m`) | IQ2_S | 46.0 GB | about 56 GB of memory at 262K |
| Ling-3.2-air · Maya-L (`ling-3.2-air-maya-l`) | IQ3_S | 59.2 GB, two shards | about 68 GB of memory at 262K |

A GGUF of your own goes in with `./saguaro.sh --setup --model ling-3.2-air --model-dir <the folder with the .gguf>`;
the config it writes is `saguaro-ling-3.2-air-<size>.json` (one `saguaro-ling-3.2-air.json` for your own file).
The GGUF is read in place (`--gguf`, the file or its first shard) - no pack.

## Where the experts live

At its first start the engine measures how to split the experts between GPU, CPU and SSD on this PC and keeps the
result beside the model (`--calibrate` clears it). The experts a card does not hold are computed from RAM, the rest
are read from the SSD - the files want an NVMe SSD. With several cards the layers split across them; a card driving a
display runs last.

## Context

The model was trained for 262,144 tokens; the menu runs from 8,192 to 1,048,576 tokens. Past the trained reach the
conversation rides the elastic YaRN and the elastic K/V, and the setup says plainly that the answer there is
extrapolation. The cache is small for this model - 8,064 bytes a token in FP16, 4,704 in 8-bit rows (`--kv q8`) - and
it is elastic: a 1M ceiling costs a fresh chat only 4,096 positions' rows at the load, deeper rows arriving as the
conversation writes them.

## Several cards

One GPU or several, the layers split across them (tensor parallel is not there yet). Several conversations at once
(`--parallel N`, the Models page's "Answers at once") run on ONE GPU, each its span of the elastic cache - the card's
memory is the limit: a 24 GB-class card takes 16 conversations at 32K and 3-4 at the full 262K, an 8 GB-class card
usually one. The setup refuses a number the card does not back.

## Thinking and sampling

- **Thinking:** one switch, on by default. It offers Off and High; Off is really off.
- **Sampling defaults** (inclusionAI's `generation_config.json`): temperature 1.0, top_p 0.95, top_k 20 - no min-p,
  no penalties.
- **Drafting** with the model's own MTP block is `--drafting auto` by default: where the file has the block, the
  engine measures once whether drafting makes answers faster on this PC and keeps the faster.
- **Tool calls** work in the template's own format, read back by the server into the API's tool-call form, as for
  the other models.

## Not supported yet

- Past the trained 262,144: on offer, but no conversation that long has run on a card yet - the answers there are
  extrapolation.
- Tensor parallel.
- AMD on Windows, the Mac, and several AMD GPUs at once.

What works today, the settings and the limits: [LING.md](../LING.md). The installation:
[SETUP.md](../SETUP.md#what-the-first-run-does).

