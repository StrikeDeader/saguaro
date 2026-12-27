# Hy4-Flash

**[Hy4-Flash](https://huggingface.co/tencent/Hy4-flash)** (Tencent) is a mixture of experts: 220 B
parameters, 512 experts a layer of which 16 run a token, and an n-gram table the model looks up for every
token. It runs on an engine of its own, `saguaro-hy4`, and is made for four cards.

- **Machines:** NVIDIA from compute capability 7.0 on (no Pascal: the engine's kernels are tensor-core
  only) and AMD (HIP), on Linux. On Windows it builds, but has not run there with a graphics card yet.
  There is no Mac engine.
- **Pictures and text:** it reads pictures, with the vision tower running in the engine and taking no
  VRAM of its own.
- **Speed:** writing / reading in tokens/s: about 32 / about 590 on 4x Tesla T4 (Maya-S), 19.3 / 377 on an RX
  9070 XT (Maya-S). All figures: [SPEEDS.md](../SPEEDS.md).
- **The default file** is Maya-S, recommended where your memory holds it. Pick it with
  `./setup.sh --model hy4-flash-maya-s`.

Back to [the models](../MODELS.md) and the [README](../../README.md).

## What it is

512 experts a layer, 16 of them for each token. Everything that is not a routed expert - attention, the
head, the cache - fits in about 10 GB of VRAM, whatever context you pick; the experts fill the rest.
One conversation at a time.

The install on four cards, the clock lock for Tesla T4s, and the measurements are in
[HY4-FLASH.md](../HY4-FLASH.md); the settings live in [SETTINGS.md](../SETTINGS.md).

## The licence

**The Tencent Hy License** ([LICENSE.hy4-flash](../../LICENSE.hy4-flash)), derived from Apache 2.0 with
added commercial terms for large Model-as-a-Service businesses in Section 10. Read it before you use the
model, and take the Section 10 terms into account before offering it as a service.

## The files

Project Maya's GGUF quants. Every size also needs the n-gram table (63.4 GB, one file for all four: a
second size links to it and downloads nothing twice) and the vision tower (0.8 GB).

| Size | Setup id | Trunk | VRAM + RAM hold it |
| --- | --- | ---: | ---: |
| Maya-XS | `hy4-flash-maya-xs` | 44.8 GB | about 52 GB |
| **Maya-S** | `hy4-flash-maya-s` | 53.0 GB | about 64 GB |
| Maya-M | `hy4-flash-maya-m` | 68.4 GB | about 76 GB |
| Maya-L | `hy4-flash-maya-l` | 89.5 GB | about 100 GB |

Maya-S is the size measured on the project's hardware; the others install the same way and have not been
run there yet. On four equal 16 GB NVIDIA cards the setup writes the layout measured on 4x Tesla T4; any
other set of cards gets the engine's own choices at a 32K context. On one or two cards it starts, with
most of its experts on the CPU, and that is not measured. On AMD the setup offers every size and runs them
(an RX 9070 XT has loaded Maya-S and answered), but keeps Hy4-Flash a choice rather than the recommendation
it is on four equal NVIDIA cards until `HY4_AMD_RECOMMENDED` flips.

## Where the experts live

The experts fill the rest of the cards' memory, and the ones that do not fit run on the CPU. The n-gram
table (63.4 GB) stays on the SSD: the engine reads its rows page by page while the model answers, so
keep the files on an NVMe SSD.

## Context

The menu runs from 8192 to 1048576 tokens, the model's own 1M reach. The K/V rows and the indexer's
pooled keys are elastic: a 1M context starts with the same memory as a 32K one and costs only what a
conversation writes. Contexts past 131K are marked "not tested yet" on the dashboard.

## Several cards

The model is made for four equal 16 GB cards. Any other set of cards runs with the engine's own card
split, at a 32K context. There is no parallel mode: one conversation at a time, and a second request
waits for the first.

## Thinking and sampling

- **Thinking:** High (the default) or Off - the two levels the model is made for.
- **Sampling defaults** (Tencent's own): temperature 0.9, top_p 1.0.
- **Tool calls** work through the OpenAI- and Anthropic-compatible APIs, as for the other models.

## Not supported yet

- A drafter: no drafter is installed, and no Turbo. The model's MTP block and the DFly2 drafter are by
  hand only.
- Saved conversations: off unless you name a folder in the config.
- Windows with a graphics card, and the Mac.
- Maya-XS, Maya-M and Maya-L on the project's hardware: installable, not yet run there.

