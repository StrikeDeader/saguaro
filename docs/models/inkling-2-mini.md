# Inkling 2 Mini

**[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (Thinking Machines) is a looped
mixture-of-experts model: 26 B text parameters, 24 layers of which 12 run three times, 8 of 128 experts a token. It
reads pictures. It runs on Saguaro's own `saguaro-ik2` engine, and it is the model for a PC with **one or two 16 GB
cards**.

- **Pictures and text:** it reads pictures. The setup downloads the model's vision tower (0.6 GB); the image encoder starts when a picture
  arrives and keeps no VRAM between pictures. `--no-vision` leaves it out. On the Mac, text only.
- **Machines:** NVIDIA cards from 8 GB (V100 / Tesla T4 / RTX 20 and newer; Pascal - a Tesla P40,
  GTX 10 - on its own scalar kernels), one or two of them. AMD on one RDNA 3 / 3.5 / 4 GPU of 12 GB or more (checked
  on an RX 9070 XT). A Mac with 32 GB or more runs it on its own Metal engine
  ([METAL.md](../METAL.md#inkling)). Windows builds, not yet run with a graphics card.
- **Speed:** with the default file, writing / reading in tokens/s: 1x Tesla T4 ~40 / ~840; 2x Tesla T4 72.3 / 1456;
  RX 9070 XT ~71 / ~1670; Apple M2 Max 35.9 / 442 with drafting. All figures: [SPEEDS.md](../SPEEDS.md).
- **The default file** is unsloth's UD-Q4_K_XL. The setup's pick, on one or two NVIDIA cards under 24 GB, or one 12-23 GB AMD card, where no
  Qwen3.8-Flash-Next quant runs. Pick Inkling 2 Mini in the setup's model list, or run
  `./saguaro.sh --setup --model inkling-2-mini`.

Back to [the models](../MODELS.md) and the [README](../../README.md).

## What it is

A looped model: 12 of its layers run three times each, so 26 B parameters carry a 24-layer model's depth. 8 of the
128 experts a layer holds run a token. The experts the card does not hold stay in RAM and the GPU fetches them as
tokens route to them - which is what lets one 16 GB card run it.

## The licence

**Apache-2.0** - the model, unsloth's GGUF and Strata's packs alike. Use, modification, redistribution and commercial
use are allowed, with the licence and the notices kept. Read the model's repository licence before you use it.

## The files

Saguaro makes no quant of its own. The setup offers four sets of the same model and picks the one for your cards
(`--ik2-quant`, or `--model inkling-2-mini-sq-15` and so on):

| File | From | Download | Picked for |
| --- | --- | ---: | --- |
| UD-Q4_K_XL (GGUF) | [unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 17.6 GB | one or two 16 GB cards; the default |
| Strata SQ-20 | [strata-engine](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) | 19.3 GB | 24 GB cards: the original weights bit for bit |
| Strata SQ-15 | strata-engine | 14.3 GB | a smaller download |
| Strata SQ-10 | strata-engine | 10.5 GB | 8-12 GB cards |

The GGUF's size with the vision tower (0.6 GB) is 18.3 GB. A Strata pack is read exactly as Strata decodes it - every
weight as its own decode gives it - and its folder also holds the repo's tokenizer. The drafter (the model's own,
0.4 GB) is fetched where drafting runs; an NVMe SSD loads the model in about ten seconds.

## Where the experts live

On one card, the most-used experts stay in VRAM and the rest are pinned in RAM, fetched by the GPU as tokens route to
them: about 6 GiB of RAM beside the system with one 16 GB card. RAM and VRAM together need about 24 GB - there is no
SSD tier, and the setup refuses less. Two cards hold every expert in VRAM between them. A card of 24 GB or more (and
an AMD card that holds every expert) keeps the whole model in VRAM.

## Context

The menu runs from 32,768 to 1,048,576 tokens. What the setup writes follows the cards: 32K on one 16 GB card,
131,072 on two cards holding every expert, up to 256K on one NVIDIA card of 24 GB or more (128K with the FP16
cache), up to 128K on one AMD card of 24 GB or more. The K/V is FP16 by default; the Models page offers FP8 for half
the bytes.

## Several cards

One card, or two where there are two (the setup asks first when both are possible, the larger first; `--gpu 2` or
`--gpus 2,3` names them yourself). On two cards every expert is in VRAM across the two, and the context reaches
131,072. Answers at once (`--parallel N`, up to 8) run only where one GPU holds every expert - a 24 GB card, or a
GGUF of your own whose experts all fit one card; the Models page or the config's own `--parallel` sets them. One
conversation at a time elsewhere: a second request waits for the first. Up to four conversations are kept aside in
RAM and come back without their prompt read again.

## Thinking and sampling

- **Thinking:** Off, Low, Medium, High or Max. The default is **High**; the model has no switch of its own -
  Off opens the answer's text at once.
- **Sampling defaults** (the author's): temperature 1.0, top_p 1.0, no top-k, no penalties.
- **Drafting** with the model's own drafter is on by default where it was measured to pay - one Tesla T4, and an AMD
  GPU holding every expert; off on two cards and on an AMD card's offload path (measured slower there). Elsewhere
  `--drafting auto` measures once whether it pays on the PC.
- **Tool calls** work through the OpenAI- and Anthropic-compatible APIs, as for the other models.

## Not supported yet

- Turbo: Inkling 2 has none - no button, and its requests run exact.
- Pictures on the Mac.
- Windows with a graphics card (it builds there, not yet run).

The install, the settings and the limits: [INKLING2-MINI.md](../INKLING2-MINI.md). The engine itself:
[INKLING2.md](../INKLING2.md).

