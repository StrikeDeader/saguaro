# NemoChonk - Mistral 5 Nano and Flash

**NemoChonk** is Mistral 5's mixture-of-experts family. It runs on Saguaro's model host, the
program `saguaro-model`. There are two sizes:

- **Nano** - [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview):
  95.2 B parameters, 6.7 B used for each token.
- **Flash** - [NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview):
  422 B parameters, 24 B used for each token. The setup does not offer it yet: nobody has run it on Saguaro's engine.

- **Pictures and text:** text only as the setup installs it. The setup does not offer or download the picture file. To read pictures,
  download the model's `mmproj-BF16.gguf` yourself and name it in the config as `"mmproj"`. The picture reader for
  these models runs on the CPU and is very slow; not recommended yet.
- **Machines:** NVIDIA and AMD. There is no Mac version.
- **Speed:** with the MXFP4 file at the default sampling, in tokens/s for one, two and four chats together (200 tokens
  each): 4x Tesla T4 40, 54 and 65. One Tesla P40 with UD-IQ2_XXS and part of the experts in RAM: 0.6 for one chat. All
  figures: [SPEEDS.md](../SPEEDS.md).
- **The default file:** there is no fixed default - the setup offers the five Nano files. It is no PC's
  default. Pick NemoChonk in the setup's model list, or run `./saguaro.sh --setup --model nemochonk`.

Back to [the models](../MODELS.md) and the [README](../../README.md).

## What it is

A mixture-of-experts family with two sizes: **Nano** (95.2 B parameters, 6.7 B used for each token) and
**Flash** (422 B, 24 B a token). Only Nano is offered in this release; Flash has not run on Saguaro's
engine yet. The most-used experts are kept in VRAM, others in RAM, and the rest is read from the SSD.

## The licence

The weights are under Mistral's **Mistral 5 Ecosystem Open-Weight** licence. You may use, copy, change, share and sell
them, and fine-tune them, if you keep the notice with every copy. One condition: **a business that runs a
Model-as-a-Service, or an organisation with more than $1B in revenue, needs Mistral's commercial licence before any
use.** Read `LICENSE.mistral5` in the model's repository before you use it.

## The files

Saguaro makes no quant of its own for this family. It reads the published files as they are, and checks each download
against its sha256. The setup offers the same Nano files on every PC, with the size of each and whether it fits yours. A
file that is too big gives a warning and asks you to confirm.

| File | From | Size | |
| --- | --- | ---: | --- |
| Q2_K | [ggml-org](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) | 44.2 GB | first screen; part of the experts in Q2_K |
| MXFP4 | ggml-org | 53.4 GB | first screen |
| UD-Q2_K_XL | [unsloth](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | 38.3 GB | under "more published files", the smallest |
| UD-Q3_K_XL | unsloth | 49.9 GB | under "more published files" |
| UD-Q8_K_XL | unsloth | 58.0 GB | under "more published files", the largest |

The sizes above are the model file(s) only. Each pack also downloads the shared drafter (MTP, 3.53 GB, from
ggml-org), so add 3.53 GB to every size. unsloth's UD-Q4_K_XL holds the same experts as MXFP4, so it is not in the
menu; you can import it.

## Where the experts live

The most-used experts are kept in VRAM, others in RAM, and the rest is read from the SSD. Experts that are not on a
card are computed by the CPU.

## Context

The menu runs from 32768 to 1048576 tokens (1M), the length the model was trained for. The K/V (the memory of
the conversation) is INT8.
For Nano:

| | Per token | 1M | Where it lives |
| --- | ---: | ---: | --- |
| K/V | 4,752 B | 4.98 GB | the newest part in VRAM, the rest in RAM |
| Search keys | 1,188 B | 1.25 GB | VRAM |

## Several cards

With several cards the layers are shared out over them. Two cards that can copy directly to each other work as a
pair and share their experts.

## Parallel chats and saved conversations

The setup answers **two chats at once** on each copy. Raise `"parallel"` in the model's config for more.

As the setup installs it, saved conversations are kept in RAM only: up to 64 of them, and they are lost when the
server stops. To keep them on disk, add `"session_dir": "path/to/the/folder"` to the model's config.

## Thinking and sampling

- **Thinking:** low, high or max. The default is high.
- **A past answer's thinking can be left out:** `chat_template_kwargs: {"preserve_thinking": false}` drops every
  past turn's reasoning but the last user message's on and after, `"none"` every past turn's (very long agent
  runs). The default keeps it all, and with it the prompt's prefix, so the engine's cache holds. The other models:
  [USING.md](../USING.md).
- **Sampling defaults** (the model card's): temperature 1.0, top_p 1.0, min_p 0.005.
- **Tool calls** work through the OpenAI- and Anthropic-compatible APIs, as for the other models.
- **Drafting is on as the setup installs it** (the MTP head, `"draft": 3`). Set `"draft": 0` in the config to turn
  it off.

## Not supported yet

- Pictures on the GPU.
- The Mac.
- Turbo.
- `logit_bias`: a request that sets it is refused with a message.

