# DeepSeek-V4.1-Flash-1017

**[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)** (DeepSeek) is a
mixture of experts: 748 B parameters, with a context of up to 1M tokens. It runs on an engine of its own,
`saguaro-ds4`.

- **Machines:** NVIDIA from Pascal 6.1 (Tesla P40 / GTX 10) on, and AMD (HIP), on Linux and Windows. The
  EXL3 quants need Pascal 6.1 on or AMD for the model, and RTX 30 / A100 on for pictures. There is no Mac
  engine.
- **Pictures and text:** it reads pictures. With the EXL3 quants the vision tower runs in the engine; with
  the GGUFs the setup fetches the vision tower (about 1 GB), which waits in RAM and borrows about 320 MB of
  the first GPU only while a picture is read. `--no-vision` leaves it out.
- **Speed:** writing / reading in tokens/s: 21.1 / 382 on 4x Tesla T4 (GSQ-RCO IQ2_XS), 14.6 / 729 on an RX 9070
  XT (GSQ-RCO IQ2_XS). All figures: [SPEEDS.md](../SPEEDS.md).
- **The default file** is unsloth's UD-IQ2_XXS on a PC whose VRAM and RAM hold its 166 GB, and UD-IQ1_S on a
  smaller one. Pick it with `./setup.sh --model DeepSeek-V4.1-Flash-1017`.

Back to [the models](../MODELS.md) and the [README](../../README.md).

## What it is

43 layers, each picking 6 experts for a token. The model also looks up an n-gram table (the Engram tables)
for every token.

The server uses DeepSeek's own prompt encoder, pinned, so parallel tool results keep their call order and
their IDs. The details, and the limits of the standalone Jinja export, are in
[deepseek-prompt-format.md](../deepseek-prompt-format.md). The settings live in [SETTINGS.md](../SETTINGS.md).

## The licence

**MIT.** Use, modify, redistribute and sell it, keeping the copyright and licence notice. The prompt
encoder is MIT too; its notice is in `LICENSE.deepseek-v41`. Read the licence in the model's repository
before you use it.

## The files

The setup's first screen lists unsloth's UD sizes, smallest first. Sizes below are the download, with
Saguaro's Q6_K n-gram tables (161 GB) replacing each GGUF's own table shard - UD-Q8_K_XL aside, below;
the second figure is the VRAM + RAM that hold the model itself, the tables aside.

| File | `--ds4-quant` | Download | VRAM + RAM hold it |
| --- | --- | ---: | ---: |
| UD-IQ1_S | `gguf-iq1_s` | 284 GB | about 123 GB |
| UD-IQ1_M | `gguf-iq1_m` | 301 GB | about 140 GB |
| **UD-IQ2_XXS** | `gguf-iq2_xxs` | 327 GB | about 166 GB |
| UD-Q2_K_XL | `gguf-q2_k_xl` | 361 GB | about 200 GB |
| UD-IQ3_XXS | `gguf-iq3_xxs` | 395 GB | about 234 GB |
| UD-Q8_K_XL | `gguf-q8` | 508 GB | about 306 GB |

UD-IQ2_XXS on four Tesla T4: 13.9 tok/s for one chat, 23.4 for four together (Maya-S 14.4 / 22.9).
GPQA-Diamond without thinking: 155 of 198 (Maya-S 145).

UD-Q8_K_XL is the exception: its own n-gram tables (203 GB, MXFP8) are read from the SSD beside the model
and are not shareable with the other quants' Q6_K tables.

Under "more published files": Project Maya's Maya-S (340 GB with the Engram tables, 186 GB hold it) and
Maya-XS (277 GB, 121 GB hold it, with its own 2-bit drafter); unsloth's UD-IQ3_S (424 GB, about 262 GB
hold it, sharing the Q6_K tables with the Maya quants); LibertAIDAI's EXL3 2.9 bpw (414 GB, about
230 GB hold it) and EXL3 3.5 bpw (461 GB, about 280 GB hold it), each with DeepSeek's Engram tables (203 GB);
and orcarouter's abliterated Mix-128G (275 GB, about 114 GB hold it) and Mix-256G (397 GB, about 236 GB
hold it), a gated repo that needs your Hugging Face token. UD-Q4_K_XL and UD-Q3_K_XL are by hand only.
Maya-M is listed but its files are not published yet.

The setup also fetches the DSpark drafter (8 GB) for the GGUFs and measures whether drafting makes your PC
faster; it keeps it only where it does. Maya-S picks the same next token as the original 92.6% of the
time.

## Where the experts live

The most-used experts go to the GPUs; the others are read in place from the model's files, from RAM where
they fit and from the SSD otherwise. The tables stay on the SSD. More VRAM and RAM is faster, and the
files should stay on an NVMe SSD. On Windows, a Strix Halo / Gorgon Halo counts the GPU's share of memory
against its page file, so the setup asks for a page file big enough to keep every expert on the GPU:
[AMD_SAGUARO.md](../AMD_SAGUARO.md).

## Context

The menu runs from 32768 to 1048576 tokens. The setup asks for 256K where your VRAM and RAM hold the
model and its caches, and 64K otherwise. At 512K and 1M the caches take VRAM from the expert cache, and a
prompt that long reads slowly.

## Several cards

The layers split over the GPUs; pairs of equal GPUs also split each layer where the files' formats allow
it. Several requests at once (`--parallel 4`, up to 8) go through the model together, against the same
questions one after another: x1.57 for two and x1.26 for four on a V100 with most of Maya-XS's experts in
RAM, with the DSpark drafter. The engine keeps one conversation's state, and a conversation another request
takes from is set aside and read back from only the tokens after the last saved one. The engine's other
settings are in [SETTINGS.md](../SETTINGS.md).

## Thinking and sampling

- **Thinking:** Off, Low, High or Max. The default is **High** (an effort of 75). Requests also take a
  number from 1 to 100; `medium` and `xhigh` mean 75 and 100.
- **Sampling defaults** (DeepSeek's own): temperature 1.0, top_p 1.0.
- **Tool calls** work through the OpenAI- and Anthropic-compatible APIs, as for the other models, with
  parallel results in call order.
- **Turbo** is available, as a lossy speed mode that trades quality for speed; it is off unless a chat
  opts in.

## Not supported yet

- The EXL3 quants on AMD: the kernels pass their tests and the whole model has had a smoke test only.
- The abliterated GGUFs on AMD: not tried yet.
- The Mac: there is no Metal engine for this model.

