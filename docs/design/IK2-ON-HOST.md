# Inkling 2 on the model host

`saguaro-model` runs Inkling 2 as the family `ik2` (models/ik2) behind `include/saguaro/model/model.hpp`. The family
calls today's engine, built a second time as the library `ik2_engine` (src/ik2 with `SAGUARO_IK2_HOSTED`), so every
kernel exists once. `saguaro-ik2` stays the default program for this model until the host path is measured on cards.

## What the engine does today, and who does it on the host

| Today (src/ik2) | On the host |
|---|---|
| `main`: arguments, the GGUF, the fit, the weights' load | the same code, run on the engine's own thread by `ik2::host::load` |
| `main --serve`: request lines, chats, turns, the fair order | app/model_host |
| the answer loop, stop ids, the sampler | the host; the family returns the last position's logits |
| `bind_slot`, slots, K/V growth and give-way | the host's Store; the family takes addresses with each call (`hosted_bind`) |
| saved conversations and checkpoints | the host's saves over the declared parts |
| the memory fit | the host's plan (ik2_spec.hpp); the engine's own check stays as a second refusal |
| `forward`, `fast_token`, `tp_forward`, `tp_token` | the engine, called by `prefill` and `decode` |
| `spec_step`, `fast_block`, ik2_draft.cu (drafting) | not on the host path yet |
| `par_step` (several chats in a step) | not yet |
| experts in RAM, the CPU lane, expert pairs, K/V streaming | not yet |
| pictures, Strata packs, src/ik2/metal | not yet |

## The conversation's state

Every state belongs to a layer visit (the looped core visits its layers several times), so `kv_cap` and the addresses
are per visit. Three parts a card, declared in models/ik2/ik2_spec.hpp:

- `kv_global`: the full-attention visits' K and V, per position. FP16 as today, or FP8 with `SAGUARO_IK2_KV=fp8`.
- `kv_ring`: the sliding visits' rings, `window + 2048` rows, fixed.
- `conv_hist`: the short convolutions' last three inputs, fixed and recurrent. A chat therefore continues only at its
  own length or at a checkpoint.

The one-token CUDA graphs hold these addresses. `hosted_bind` compares the addresses with the last call's and drops the
graphs when they changed (a grown chat, another chat); the next token records them again.

## What is refused, by name

Several chats at once, a verify window (drafting), pictures, experts that do not fit in VRAM, q4 K/V, cards not numbered
from 0, more than two cards, two cards without tensor parallelism, builds without CUDA or HIP.

## What the host lacks for this model

- **Experts in RAM.** The host's expert tier (runtime/) is not connected: a card that cannot hold every expert is
  refused. This is the most important gap for one 16 GB card with the larger quants.
- **Free at unload.** The engine's allocations live as long as its process. The host runs one model a process today, so
  nothing breaks; a host that swaps models inside a process would need a teardown.
- **Logits on the card.** The engine hands back the last position's logits through host memory, one copy each way a
  token. The host's window can be on the card, so this is a cost to measure, not a missing feature of the host.
- **Placement figures.** Work buffers are an estimate (`work_bytes`), floored at the engine's own 1.5 GiB reserve. The
  first card run must compare them with the memory used.

## Units left

Each is at most about 2,000 moved lines and builds alone.

1. Card check of what is here: one card, then the pair; fix what it finds; logits written to the card directly.
2. Drafting: `caps.drafts` DSpark and lookup, `decode` with width > 1 over `spec_step` / `fast_block`, the drafter's
   context rings as a state part.
3. Several chats: `par_step` behind `Step.rows > 1`, one graph per shape.
4. Experts in RAM: `Tier` and the expert slots from the host's plan in place of the engine's own pool; the CPU lane.
5. K/V streaming: the `kv_global` part as `Tier::both`, the engine's reads of host rows by `split`.
6. Expert pairs and four cards.
7. Pictures through the host's picture input; Strata packs.
8. Metal: src/ik2/metal behind the same `ik2_host.hpp` calls.
9. families/ik2.py starts `saguaro-model` for the layouts that passed on cards; then `main`'s serve half is deleted.
