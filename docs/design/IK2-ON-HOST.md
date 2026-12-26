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
| `par_step` (several chats in a step) | the engine, called by `decode` with several rows (`hosted_par`) |
| experts in RAM behind a VRAM cache (one card) | the engine's dynamic offload path over runtime/experts' RAM store |
| the CPU lane, expert pairs, K/V streaming | not yet |
| pictures, Strata packs, src/ik2/metal | not yet |

## The conversation's state

Every state belongs to a layer visit (the looped core visits its layers several times), so `kv_cap` and the addresses
are per visit. Three parts a card, declared in models/ik2/ik2_spec.hpp:

- `kv_global`: the full-attention visits' K and V, per position. FP16 as today, or FP8 with `SAGUARO_IK2_KV=fp8`.
- `kv_ring`: the sliding visits' rings, `window + 2048` rows, fixed.
- `conv_hist`: the short convolutions' last three inputs, fixed and recurrent. A chat therefore continues only at its
  own length or at a checkpoint.

The one-token CUDA graphs hold these addresses. The engine keeps eight slots, each a chat's addresses and its graphs;
a chat at new addresses (grown, restored) takes the slot longest unused and records its graphs again.

## Experts in RAM (one card)

The plan declares the experts as a cache: `cache_slots` = all, at least one layer's worth. When the engine finds that
they do not all fit beside the state at the full context (`Config.keep`, from `host_keep`), it asks the family for them:
`HostExperts` (ik2_experts.hpp) loads every expert into the RAM store in layer order, so a layer's experts lie at one
stride, and the engine pins them and fills its cache from there. Too little RAM is refused by name (2 GiB stay free).
The state is reserved at the full context from the start; the pool does not give way yet (`give_way`, a later unit).

## Several chats

Rows of one token each go through one `par_step` pass where one card holds every expert, up to eight; more rows take
further passes. With experts in RAM, or on a pair, the rows run one after another: the answers are right, without the
gain. A full visit's rows are found at `position % cells`, so chats of different sizes share a pass at the largest.

## What is refused, by name

A verify window (drafting), pictures, a pair that cannot hold every expert, too little RAM for the experts, q4 K/V, cards
not numbered from 0, more than two cards, two cards without tensor parallelism, builds without CUDA or HIP.

## What the host lacks for this model

- **RAM for experts in the plan.** `host_bytes` carries it only when the card's size is known and too small; the
  Placement field being added for the shared tier replaces that rule.
- **Free at unload.** The engine's allocations live as long as its process. The host runs one model a process today, so
  nothing breaks; a host that swaps models inside a process would need a teardown.
- **Logits on the card.** A single row's logits still pass through host memory, one copy each way a token; a shared
  step copies them on the card. A cost to measure, not a missing feature of the host.
- **Placement figures.** Work buffers are an estimate (`work_bytes`), floored at the engine's own 1.5 GiB reserve. The
  first card run must compare them with the memory used.

## Units left

Each is at most about 2,000 moved lines and builds alone.

1. Card check of what is here: one card, then the pair; fix what it finds; logits written to the card directly.
2. Drafting. `decode` with width > 1 over `fast_block(kLogits)`. The host takes a window back by sending a position
   inside it, so the engine must undo the convs then (`block_rollback`). The records it needs (`rec_old`, `rec_x`, about
   14 MiB a chat, and the window's position) become a state part, as NemoChonk keeps its window: they must follow the
   chat through a park or a save. Prompt lookup first (the host's own), then ik2_draft.cu as `spec::ModelDrafter`.
3. The pool gives way to chats (`give_way`, over the engine's lending) instead of the state reserved at full context.
4. A shared step with experts in RAM (the offload plan over several rows); the CPU lane.
5. K/V streaming: the `kv_global` part as `Tier::both`, the engine's reads of host rows by `split`.
6. Expert pairs and four cards.
7. Pictures through the host's picture input; Strata packs.
8. Metal: src/ik2/metal behind the same `ik2_host.hpp` calls.
9. families/ik2.py starts `saguaro-model` for the layouts that passed on cards; then `main`'s serve half is deleted.
