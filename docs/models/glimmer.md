# Muse Glimmer 1.5 30B

**[Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** (Meta) is a dense model: 27.8 B
text parameters, no experts, with a context of up to 1M tokens. It runs on Saguaro's model host,
the program `saguaro-model`.

- **Pictures and text:** reads pictures and video. The setup's default pack includes the model's picture file - its 1.66 GB vision
  tower, streamed per encode and never resident - and builds the picture reader, so the model host serves pictures
  and video. Each picture takes at most 4,096 tokens; a video is read as frames, 2 a second and at most 600 of them
  (five minutes), each frame 256 tokens. On a card with no room beside the model, other chats' memory is parked for
  the encode and given back, or the picture is read on the CPU. The other published packs stay text only - no picture
  file - and the host refuses an mmproj that has no reader with it.
- **Machines:** NVIDIA, AMD and the Mac. On an M2 Max with 32 GB (INT4 Q4_K and its drafter) it wrote code at 44 and prose at 19
  tokens/s on 500-660-token prompts (54 on one short code answer), read prompts at 109-112 tokens/s, and used about
  19 GiB of the Mac's memory, also with the 256K chat full. A Mac with less memory gets a warning and a question. Pictures are not offered on a Mac yet.
- **Speed:** with the default file and sampling, in tokens/s for one, two and four chats together (200 tokens each,
  after the prompt reads): 4x Tesla T4 42, 73 and 80; RX 9070 XT 40, 76 and 78; Tesla P40 27, 40 and 54. All
  figures: [SPEEDS.md](../SPEEDS.md).
- **The default file** is INT4 Q4_K. It is no PC's default. Pick Muse Glimmer in the setup's model list, or run
  `./saguaro.sh --setup --model glimmer`.

Back to [the models](../MODELS.md) and the [README](../../README.md).

## What it is

52 layers: 39 look at the newest 2,048 tokens only, and 13 look at the whole conversation. Dense means
that every weight is read for every token.

## The licence

**Apache-2.0, plus the Muse Glimmer Usage Policy.** Apache-2.0 allows use, modification, redistribution and commercial
use, with the licence and the notices kept. The Usage Policy forbids listed uses (illegal activity, weapons, critical
infrastructure, deception, malware and others). It says the model is not for people under 18, and asks those who
deploy it to disclose known dangers and never to present its output as written by a human. Read `LICENSE` and
`USAGE_POLICY.md` in the model's repository before you use it.

## The files

Saguaro makes no quant of its own for this model. It reads the published files as they are, and checks each download
against its sha256. The setup offers the same files on every PC, with the size of each and whether it fits yours. A
file that is too big gives a warning and asks you to confirm.

| File | From | Model | Drafter | |
| --- | --- | ---: | ---: | --- |
| INT4 Q4_K | [meta-models](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | 15.69 GB | 1.88 GB | the default: Meta trained the model for this format |
| UD-Q5_K_M | [unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 19.19 GB | 2.96 GB | first screen |
| Q8_0 | [ggml-org](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF) | 29.61 GB | 2.96 GB | first screen, the largest |
| Q4_K_M | ggml-org | 19.25 GB | 2.96 GB | under "more published files" |
| UD-Q5_K_XL | unsloth | 21.78 GB | 2.96 GB | under "more published files" |
| UD-Q6_K_XL | unsloth | 26.25 GB | 2.96 GB | under "more published files" |

The drafter (DFlash-2) comes with every file. NVFP4 files do not load.

## Where the experts live

There are no experts. Every weight is read for every token, so there is nothing to move to RAM: the
model is fastest when all of it is on the cards, and on one card too small for the whole model part of
the work runs on the CPU, which is slower.

## Context

The menu runs from 32768 to 1048576 tokens (1M). The K/V (the memory of the conversation) is INT4, the format
the model was trained with:

| | Per token | 128K | 256K | 1M |
| --- | ---: | ---: | ---: | ---: |
| K/V of the 13 whole-conversation layers | 4,160 B | 0.51 GiB | 1.02 GiB | 4.06 GiB |

The other 39 layers use a fixed 82 MB for each conversation.

## Several cards

The model can run on one card, or share its layers over several. On pairs of cards each layer can also be split
between the two cards of a pair.

`"copies"` in the model's config starts one engine for each group of cards, all behind one server. With
`"copies": [[0, 1], [2, 3]]` each pair of cards holds the whole model. A chat goes to the copy that can answer it
fastest, and stays there unless another copy would be clearly faster. It is off without the key.

The setup answers **two chats at once** on each copy. Raise `"parallel"` in the model's config for more.

## Saved conversations

As the setup installs it, saved conversations are kept in RAM only: up to 64 of them, and they are lost when the
server stops. To keep them on disk, add `"session_dir": "path/to/the/folder"` to the model's config.

## Shared openings (chats that begin with the same long document)

By default the model host shares only the part before the first user turn: chats that open with the same
long document read the document again. With `"root_doc": true` in the model's config (the host flag
`--root-doc`, or `"root_doc": true` in a `--settings-file`), a request that names the document's end - the
server sends it as the bgen k=v `root_doc=<token count>` - is kept as a shared opening at that position:
the first chat reads the document once, and later chats whose prompts start with the same tokens take
that state and read on from the document's end. The cut is kept only past the system opening, before the
last turn boundary, at or past `prompt_cache_root`, and with no picture below it; any other named cut is
ignored and the usual opening is used. The answers are the same with and without it (the same rows are
read; a shared opening rounds only as today's shared system prompt does).

It is **off until measured on a card**. The card test is: four chats, each beginning with the same
20,000-token document and a different short question, run with `--root-doc` off and on - time to first
answer for the second, third and fourth chats, and the tokens read; on, the three later chats must read
only their questions. No card test has run yet.

## Thinking and sampling

- **Thinking:** low, medium, high or xhigh. The default is **xhigh**. The model has no "off": asking for no
  thinking gives low.
- **Long thinking counts against the token limit.** With a small `max_tokens` the thinking can use all of it, and the
  answer comes back empty with the finish reason `length`. In our tests a simple look-up took 1,000 to 3,000 tokens of
  thinking, and a puzzle-like one more than 6,000. The model has no thinking limit by default, so ask for at least
  **16,384 tokens in `max_tokens`** - room for the thinking and the answer. If a client cannot ask for that, set the
  model's `thinking_budget` in its config to 8,192 instead, which stops the thinking there and leaves the rest for
  the answer.
- **Sampling defaults** (the model's own): temperature 1.0, top_p 0.95, top_k 64.
- **Tool calls** work through the OpenAI- and Anthropic-compatible APIs, as for the other models.

## Not supported yet

- Pictures and video on a Mac.
- Turbo.
- `logit_bias`: a request that sets it is refused with a message.
