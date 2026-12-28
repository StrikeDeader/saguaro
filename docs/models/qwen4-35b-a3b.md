# Qwen4-35B-A3B

**[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (Qwen) is a mixture-of-experts model: 35 B text
parameters, 3 B active a token - 8 of 256 experts and a shared one - beside a 20 B n-gram ("engram") embedding and a
2 B MTP draft layer. It reads pictures, its context is a native 1M tokens, and it runs on Saguaro's QFN
engine, the same one Qwen3.8-Flash-Next runs on.

- **Engine:** since 1.4.3 Saguaro's model host, `saguaro-model`, serves it on Linux with NVIDIA or AMD cards;
  `SAGUARO_QFN_HOST=0` goes back to `saguaro-qfn` ([SETTINGS.md](../SETTINGS.md#qwen-on-the-model-host)).
- **Pictures and text:** it reads pictures. The setup downloads the model's vision tower (0.9 GB) and builds its picture reader as for
  Qwen3.8-Flash-Next; `--no-vision` leaves pictures off. A layout with no room for the reader - one AMD GPU, or a
  layer split answering one request at a time - reads text only, and the setup says so (`--parallel 2` brings the
  pictures back).
- **Machines:** Linux. NVIDIA from Pascal on (two Tesla P40s measured) and newer: one GPU, or its
  layers split over up to four. AMD on one GPU (measured on an RX 9070 XT). Apple Silicon over Metal
  ([METAL.md](../METAL.md#qwen4)). Windows builds, not yet run with a graphics card
  ([WINDOWS.md](../WINDOWS.md)).
- **One GPU and RAM is enough.** The experts a card does not hold are computed on the CPU from RAM - one Tesla T4
  with 70 % of them in pinned RAM writes 43.6 tokens/s ([MODELS.md](../MODELS.md)). UD-IQ2_XXS fits a 16 GB card
  whole.
- **Speed:** with the default file and MTP drafting, writing / reading in tokens/s: 2x Tesla T4 86-94 / 1535-1635;
  RX 9070 XT 108.6 / 4438; Tesla P40 84.0 / 917; 2x Tesla P40 87.0 / 1409; Apple M2 Max 62.0 / 635 with UD-IQ3_XXS
  (and 17.2 / 317 with UD-Q4_K_XL, its experts streamed from the SSD). All figures:
  [SPEEDS.md](../SPEEDS.md).
- **The default file** is UD-Q4_K_XL. Pick it in the setup's model list, or run `./saguaro.sh --setup --model qwen4-35b-a3b`;
  `--model qwen4-35b-a3b-<quant>` names another.

Back to [the models](../MODELS.md) and the [README](../../README.md).

## What it is

40 layers, 10 of them full attention. The 20 B n-gram table sits at layer 2 and is looked up a few rows a token: it
stays in RAM and never takes VRAM. The 2 B MTP layer drafts tokens ahead. Every unsloth quant is a folder of two
files - the model, and its n-gram table.

## The licence

**Apache-2.0.** Use, modification, redistribution and commercial use are allowed, with the licence and the notices
kept. Read `LICENSE.qwen4` in Saguaro's repository before you use it.

## The files

Saguaro makes no quant of its own. It reads the published files, pinned to a commit and checked against each file's
sha256. The setup's quant menu is a ladder, one row per card size, and recommends the row your PC holds:

| File | From | Download | Picked for |
| --- | --- | ---: | --- |
| UD-IQ1_M | [unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 22.3 GB | 8 GB cards (part of it in RAM) |
| UD-IQ2_XXS | unsloth | 23.4 GB | 12 GB cards |
| UD-IQ2_M | unsloth | 26.6 GB | 16 GB cards (Tesla T4, RX 9070 XT) |
| UD-IQ3_XXS | unsloth | 28.7 GB | 20 GB cards, whole |
| **UD-Q4_K_XL** | unsloth | 36.2 GB | 24 GB cards (Tesla P40), the default |
| UD-Q6_K | unsloth | 50.9 GB | 32 GB cards, whole |
| Q8_0 | [ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | 49.0 GB | the most accurate; its experts beside the card in RAM |

The sizes are model plus table: the table is 11.5 GB with the IQ and Q4 rows, 15.4 GB with the Q5 ones and 21.8 GB
with UD-Q6_K and above. Every other quant of unsloth's repo is taken by its name too (`--qwen4-quant UD-Q5_K_XL`).
Q8_0 is ggml-org's, in three files, and carries no MTP block - for it the setup downloads the drafter's own file
(2 GB). Q8_0 is the most accurate: KLD 0.036, 94.0% same top token (ggml-org). The picture tower (0.9 GB) comes with
every row. Drafting with DMTP - the MTP block proposing the first draft and a 5-layer drafter the next six - is
opt-in: `--draft dmtp` (0.7 GB). Its own reference on greedy answers of this quant: 3.99 tokens per verify step
on code, 2.74 on prose, where the MTP's first draft alone gives 1.93 / 1.82 (the model card: HumanEval 3.82,
Alpaca 2.62). The repo's `engram/` folder holds the same table at other precisions (BF16 41 GB, Q8_0 21.8 GB, ...)
to swap in by hand; no quant needs them.

## Where the experts live

The experts the card holds stay in VRAM; the ones it does not hold are computed on the CPU from RAM; with too little
RAM the n-gram table is read from the SSD on demand. The K/V is int8: the newest 32,768 positions of each layer stay
in VRAM (0.3 GB), the whole cache is pinned in RAM (about 2.6 GB at 256K, 10.3 GB at 1M). The files want an NVMe SSD.

## Context

The menu runs from 32,768 to 1,048,576 tokens - the model's native 1M. The default is the largest of the menu the
quant runs at - its weights, the resident K/V window and the buffers on the smallest card - with a full conversation's
pinned K/V inside the RAM the CPU's experts, the n-gram table and 8 GB leave: 1M on one Tesla T4 with 64 GB of RAM.

## Several cards

On NVIDIA, the layers split over up to four cards, in proportion to each card's VRAM - the last card, which runs the
output head, takes fewer. On mixed cards the setup takes the fewest that hold the model's experts. A split runs
several conversations at once, pipelined through the cards. Tesla T4s: lock their clocks for any layer split
(`sudo nvidia-smi -lgc 1590,1590`, undo `-rgc`) - the setup says so. What to set and what to expect:
[TUNING.md](../TUNING.md#qwen4-35b-a3b-on-several-gpus).

## Thinking and sampling

- **Thinking:** xhigh, high, low or off. The default is **high**; every client's word maps onto them (`max`
  is xhigh, `medium` high, `none` / `off` thinking off).
- **Sampling defaults** (Qwen's thinking set): temperature 1.0, top_p 0.95, top_k 20. With thinking off Qwen
  recommends temperature 0.7, top_p 0.8, presence_penalty 1.5 - set those in the chat settings; the server does not
  switch sampling by thinking mode.
- **Drafting** with the model's MTP block is on by default (built at load from the block inside every unsloth
  file); `--drafting off` leaves it out. Drafting never changes the tokens: the verify window decides every one.
- **Turbo** runs on this engine. The live per-request Turbo (Settings > Turbo, live, or a chat's own bolt) drops or
  skips experts for speed, and the engine applies the skip, so the page offers the Skip choice. The Turbo button
  (Settings > Chat defaults) sets the model's fastest settings - on this engine the MTP drafter and no skip rows:
  QFN's expert skipping lives wholly in the live half.
- **Tool calls** are Qwen's own form, through the OpenAI- and Anthropic-compatible APIs, as for the other models.
- **Saved conversations:** every turn is written to the model's `var/sessions` in the background; a conversation
  another request displaces parks in RAM, and a restart reads a conversation back from its files.

## Not supported yet

- Other Qwen4 sizes: the engine is compiled for this model's sizes and Qwen3.8-Flash-Next's alone - a Qwen4 of other
  sizes (a dense one such as the old Qwen4-27B) is refused.
- Windows with a graphics card (it builds there, not yet run).

The engine's settings and switches: [SETTINGS.md](../SETTINGS.md#qwen4-35b-a3b-saguaro-qfn). The Mac's:
[METAL.md](../METAL.md#qwen4).

