# MiniMax-M3.1-Flash

**[MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)** (MiniMax) is a mixture of
experts: 428 B parameters, 23 B active per token, with a context of up to 1M tokens. It runs on an engine
of its own, `saguaro-mm3`.

- **Machines:** NVIDIA from V100 / RTX 20 on, and AMD (HIP), on Linux and Windows. There is no Mac
  engine, and no Pascal support: the engine's kernels are tensor-core only.
- **Pictures and text:** pictures are on from the start; the model's vision tower runs in the engine.
  `--no-vision` leaves it out.
- **Speed:** writing / reading in tokens/s: 7.7 / 191 on 4x Tesla T4 (Maya-S), 5.0 / 113 on an RX 9070 XT
  (Maya-S). All figures: [SPEEDS.md](../SPEEDS.md).
- **The default file** depends on your PC: the setup recommends the EXL3 quant where VRAM and RAM hold
  its about 250 GB, and the largest Maya size that fits otherwise. Pick it with
  `./setup.sh --model MiniMax-M3.1-Flash`.

Back to [the models](../MODELS.md) and the [README](../../README.md).

## What it is

A mixture of experts in which about 23 B parameters run for each token. With the GGUF quants the setup
also fetches the vision tower and the DSpark drafter from the EXL3 repo (about 4 GB), for pictures and
drafting, on NVIDIA and AMD alike. The settings live in
[SETTINGS.md](../SETTINGS.md#minimax-m31-flash).

## The licence

**The MiniMax Community License** ([LICENSE.minimax-m31](../../LICENSE.minimax-m31)). Free for
non-commercial use, keeping the copyright and licence notice. For commercial use you must prominently
display "Built with MiniMax M3.1-Flash"; if the product or service generates more than 20 million US
dollars a year, you need MiniMax's separate prior written authorization, and otherwise a one-time notice
to api@minimax.io. The licence also lists prohibited uses. Read it before you use the model.

## The files

| File | Setup id | Download | VRAM + RAM hold it |
| --- | --- | ---: | ---: |
| MiniMax M3.1 · Maya-XS | `minimax-maya-xs` | 93 GB | about 100 GB |
| MiniMax M3.1 · Maya-S | `minimax-maya-s` | 122 GB | about 130 GB |
| Mia-AiLab's EXL3 3.5 bpw | `MiniMax-M3.1-Flash` | 197 GB | about 250 GB |

The Maya quants put the experts in about 1.6 bits (Maya-XS) and about 2.1 bits (Maya-S); Maya-XS fits a
128 GB PC's memory whole and Maya-S picks the same next token as the original 87.6% of the time. The EXL3 quant comes with MiniMax's DSpark drafter and
vision tower, and pictures and drafting work with it without extra downloads. The DSpark drafter is kept
only where it measures faster on your PC. About 250 GB of VRAM and RAM hold the EXL3 quant in full; with
less, the setup warns.

## Where the experts live

The experts that do not fit in VRAM are computed on the CPU from RAM. About 250 GB of VRAM and RAM hold
the EXL3 quant in full; with less, the setup warns.

## Context

The menu runs from 32768 to 1048576 tokens, the model's own reach. The setup recommends the largest
context whose KV cache fits beside the model in your VRAM and RAM, up to 262144 where that holds, and
65536 where nothing larger fits. Contexts past 262144 carry warnings. With several requests at once each
conversation has its own KV cache in VRAM, so KV streaming and the DSpark drafter are off while the count
is above 1.

## Several cards

The layers split over the GPUs, in groups of 4 or 2 where the GPUs make whole groups. Several requests
at once (`--parallel 4`, up to 8) keep it in the config.

## Thinking and sampling

- **Thinking:** Auto (the default: the model decides whether to think), the five efforts Low to Max, and
  Off.
- **Sampling defaults** (MiniMax's own): temperature 1.0, top_p 0.95.
- **Tool calls** work through the OpenAI- and Anthropic-compatible APIs, as for the other models.
- **Turbo** is available, as a lossy speed mode that trades quality for speed; it is off unless a chat
  opts in.

## Not supported yet

- The Mac: there is no Metal engine for this model.
- The EXL3 quant on AMD: the kernels pass their tests, but the whole model has not run on one yet. The
  Maya GGUF quants do run on AMD.
- Pascal cards: there are no Pascal kernels for this engine.

