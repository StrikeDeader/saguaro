# Qwen3.8-Flash-Next

**[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** (Qwen) is a mixture-of-experts model: 125 B
text parameters, 10 of 512 experts run a token, with a context of up to 1M tokens. It reads pictures. It runs on
Saguaro's QFN engine, the one from Strata.

- **Engine:** since 1.4.3 Saguaro's model host, `saguaro-model`, serves it on Linux with NVIDIA or AMD cards;
  `SAGUARO_QFN_HOST=0` goes back to `saguaro-qfn` ([SETTINGS.md](../SETTINGS.md#qwen-on-the-model-host)).
- **Pictures and text:** it reads pictures. The setup downloads the model's vision tower (0.9 GB) and builds its reader for your cards;
  `--no-vision` leaves pictures off. Not on the Mac yet, and no AMD picture run is measured yet.
- **Machines:** Linux. NVIDIA from Pascal on (a Tesla P40 measured; a Tesla P100 builds, unmeasured -
  [P100-TESTING.md](../P100-TESTING.md)): one card of 16 GB or more, or up to four equal ones. AMD on one RDNA 3 / 4
  card of 16 GB or more (measured on an RX 9070 XT). Apple Silicon runs the two quants whose experts stream from the
  SSD ([METAL.md](../METAL.md)). Windows builds, not yet run with a graphics card
  ([WINDOWS.md](../WINDOWS.md)).
- **Speed:** with the default file and sampling, writing / reading in tokens/s: 4x Tesla T4 45.4 / 953, and 37.3, 61.1
  and 95.0 for one, two and four chats together; RX 9070 XT ~40 / 524; Tesla P40 17.8 / 411 with GSQ-RCO IQ3_S;
  Apple M2 Max 10.5 / 169 with IQ3_S. All figures: [SPEEDS.md](../SPEEDS.md).
- **The default file** is UD-Q4_K_XL. The setup's pick for lower-end PCs is every card 24 GB or less, one or two NVIDIA cards or one AMD RDNA 3 / 4
  GPU - in the largest quant that runs there. Pick Qwen3.8-Flash-Next in the setup's model list, or run
  `./saguaro.sh --setup --model qwen3.8-flash-next`.

Back to [the models](../MODELS.md) and the [README](../../README.md).

## What it is

48 layers; a token runs 10 of the layer's 512 experts, so most of the model's weight is read only as tokens route to
it. That is what lets it run on one 16 GB card: the card keeps the experts that fit, and the rest are fetched as they
are wanted. The trained context is 262,144 tokens; past it the elastic YaRN offers 512K and 1M, and a conversation
that long reads extrapolated answers.

## The licence

**Qwen Community License 1.0.** Use, modification, redistribution and commercial use are allowed, with the notice
kept. Two conditions: a commercial product or service over 100 million monthly users or 20 million USD monthly
revenue must show the model's name on its interface, and a Model-as-a-Service or AI Work Assistant business needs a
separate licence from Qwen (internal use that reaches no third party does not). Read
`LICENSE.qwen-community-1.0` in Saguaro's repository before you use it.

## The files

Saguaro makes no quant of its own. It reads the published files as they are, pinned to a commit and checked against
each file's sha256. The setup asks which file set to take; its ids name one (`--model
qwen3.8-flash-next-q8_0`, `-iq3_s`, `-coder-iq1_m`), and the default is UD-Q4_K_XL.

| File | From | Size | |
| --- | --- | ---: | --- |
| UD-Q4_K_XL | [unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 111.3 GB | the default |
| Q8_0 | unsloth | 188.2 GB | the most accurate |
| GSQ-RCO IQ3_S | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | 83.6 GB | one 16-24 GB card; the one measured on a Tesla P40; on a Mac the first offered |
| GSQ-RCO Coder IQ1_M | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) | 58.4 GB | the code-tuned variant, half of the 512 experts pruned; one 16 GB card |
| CYBER-FROST-3.8 Q5_K_M | [Blackfrost-AI](https://huggingface.co/peasantsmith/CYBER-FROST-3.8-PS-GUFF) | 112.5 GB | their fine-tune of this model, a quant of its own: `--model cyber-frost` |

The picture tower (0.9 GB) comes with every file set, CYBER-FROST included. The drafter is the Lamina MTP draft layer
(0.8 GB), downloaded and drafted with where it measures faster on your PC; CYBER-FROST's drafter is built from the
block inside its own file. On a Mac only IQ3_S and UD-Q4_K_XL are offered, repacked into the file the GPU maps;
the other quants are not set up on a Mac.

## Where the experts live

The experts the card holds stay in VRAM; the next ones live in a pinned tier of RAM (the RAM less 20 GB, never above
the model's own expert bytes); the rest are read from the SSD as tokens route to them. More VRAM and RAM is faster,
and the files want an NVMe SSD. With enough RAM for all of them the OS file cache is the tier and nothing is pinned.

## Context

The menu runs from 32,768 to 1,048,576 tokens. One card defaults to 65,536 (measured there: prompts up to 60K
tokens); a layer split recommends 262,144, or 1M where the RAM can pin a full context's K/V. Past the trained
262,144 the setup says the answer is extrapolation. The K/V is INT8, about 12.7 KB of pinned RAM a context token,
with the newest 32,768 positions of each conversation also on the cards. On a Mac the menu runs 16,384 to 262,144.

## Several cards

On NVIDIA, up to four equal cards take the 48 layers in turn, each caching its own layers' experts; four "16 GB"
sm_75 cards get the live 4x Tesla T4 server's own split. A mismatched pair - the smaller card well under the larger's
memory - instead runs the whole model on the larger card and gives the smaller one an expert cache.
`./saguaro.sh --check` prints the layout it would write for your cards, or the reason it does not fit. On one card too
small for the comfortable layout the setup scales down, says what it turned off and asks you to confirm.

## Thinking and sampling

- **Thinking:** on, and its default effort is **xhigh**; the levels are low, medium and xhigh (every client's word
  maps onto them), and asking for no thinking turns it off.
- **Sampling defaults** (the model's own): temperature 1.0, top_p 0.95, top_k 20.
- **Several answers at once:** `--parallel 4` writes several at once - off by default on one 16 GB card, where it
  measured slower, and 2 across several GPUs.
- **Tool calls** work through the OpenAI- and Anthropic-compatible APIs, as for the other models.
- **Turbo** runs on this engine. The live per-request Turbo (Settings > Turbo, live, or a chat's own bolt) drops or
  skips experts for speed, and the engine applies the skip, so the page offers the Skip choice. The Turbo button
  (Settings > Chat defaults) sets the model's fastest settings - on this engine the MTP drafter and no skip rows:
  QFN's expert skipping lives wholly in the live half.

## Not supported yet

- Pictures on the Mac; a measured AMD picture run.
- Windows with a graphics card (it builds there, not yet run).

The engine's settings, switches and tuning: [SETTINGS.md](../SETTINGS.md#qwen38-flash-next-saguaro-qfn). The
installation: [SETUP.md](../SETUP.md#what-the-first-run-does). The AMD and Mac measurements:
[AMD_SAGUARO.md](../AMD_SAGUARO.md) and [METAL.md](../METAL.md).

