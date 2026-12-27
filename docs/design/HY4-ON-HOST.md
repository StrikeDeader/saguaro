# Hy4-Flash on the shared model host

What today's engine (`src/hy4/`, target `maya-hy4`, program `saguaro-hy4`) does itself, who does it on
`saguaro-model` (`app/model_host`), what the host lacks for this model, and the units left.
The pattern is `docs/design/QFN-ON-HOST.md`: the family owns weights, kernels and the step; the host owns the queue,
the chats, the saves, the memory plan, the give-way, the picks and the stop.

Today's engine stays the default. The host path is off until it is measured on a card: `SAGUARO_HY4_HOST=1`.

## 1. Who does what

| Today (`src/hy4/`) | On the host |
|---|---|
| `hy4_main.cpp`: stdin protocol, READY, requests one at a time | `runtime/serve` (wire 3) + `runtime/sched` |
| `hy4_main.cpp`: sampler, penalties, stops, think budget | `runtime/sample`, `host_loop.cpp` |
| `hy4_main.cpp`: saved conversations (`hy4_conv.hpp`, `state_save` / `state_load`, slots) | `runtime/conv` Store: parts as bytes |
| `hy4_snap.hpp`: restore points of the rings in pinned RAM | the Store's checkpoints (the fixed parts whole) |
| `hy4_elastic.hpp`: K/V reserved, backed as a chat writes | the Store's growth of the per-cell parts |
| `hy4_plan.hpp` + `plan()`: what fits, F16 / 8-bit rows, experts' share | the host's planner sizes the cards from the family's `Placement`; the engine's plan stays the check behind it |
| `kv_give_experts()`: experts give way to a growing chat | `Model::give_way` / `take_back` (unit 4) |
| `load_layer()`, `mat()`, `scratch()`: weights, buffers | the family (called, not copied) |
| `window()`, `attn_core()`, `experts...`: the step | the family (called, not copied) |
| `hy4_lane.cpp`: routed experts on the CPU | the family |
| `hy4_tp.cpp`, layer split, `HY4_PP` | the family (unit 5) |
| MTP block, DFly2 drafter | the family behind `spec::ModelDrafter` (unit 6) |
| `hy4_vision.cu` | the family behind `vision::Tower` (unit 7) |

## 2. The conversation's state

The engine holds one conversation in its layers (`Layer::kv / pooled / ivg`) and in `Impl::end / ring_lo / tokens`.
On the host the Store owns those bytes and a call points the layers at them (`Model::bind_state`).

| Part | Tier | Size | Layout |
|---|---|---|---|
| `latent` | vram, per position | row bytes x indexed layers | one run an indexed layer, a row a position: the normed `kv_cmpr`, then the rotated `k_pe` (`Geo::kv_row`), F16 or 8-bit (`kv_rb`) |
| `ix_pool` | vram, per position | `ix_dim` x 4 (2 with 8-bit rows) / `ix_kpool` x indexed layers | one run an indexed layer, a row a complete group of `ix_kpool` positions |
| `rings` | vram, fixed | see below | per layer in order: a sliding-window layer's latent rows, an indexed layer's value and gate rows; row = position % ring |
| `tail` | host, fixed | 32 | the last 8 token ids, position p in slot p % 8: the Engram n-gram table is looked up by the tokens before a position (`tokens[p - s]`, s < `ngram` <= 8) |

- The pools' rows are per GROUP: a run of C positions holds C / `ix_kpool` whole rows from its start. The Store grows,
  parks and saves a run by its used positions, which cover every complete group; an incomplete group has no row yet
  (it is pooled from `rings` when it completes). So a size that is no multiple of `ix_kpool` is harmless.
- One header says the layout for both sides: `src/hy4/hy4_state.hpp` (the engine binds by it, the family declares by it).
- Ring rows = window + max(slack, chunk) (`hy4_model.cu`, `ring = ...`). Today's slack is 16384 positions because a
  rewind reads the ring. The host copies the fixed parts whole at every checkpoint, so its slack is one chunk.
  `ModelSpec::rewind` stays 0 until a card run has shown a rewind (the slack would serve up to one chunk).
- `hring` (the trunk's last states) is read by the drafters only: not a part before unit 6. Its absence is a refusal of
  the drafters, not a silent zero.
- `mtp_done`, `snaps`, `imgs`, `df`: drafters, restore points, pictures. Off on this path.

## 3. What the host lacks for this model

1. **Routed experts in RAM or on the drive.** The planner sizes a card's expert slots (`DevicePlace::cache_slots`), but
   this engine's unit is a share of EVERY layer (`Options::vram_experts`), not a list. The adapter turns the slots into
   the share, rounded down. A per-layer list needs the engine's placer (unit 4).
2. **The CPU lane's RAM.** `DevicePlace::host_bytes` is pinned memory. The mapped model file (43 to 90 GB, plus the
   n-gram table) is page cache; the host has no line for "wants to stay cached". Said in the placement's notes only.
3. **A step of several chats.** The engine's `forward()` runs one conversation. The adapter runs a step's rows one
   after the other: correct, no gain from sharing. A batched step is unit 3.
4. **Reads beside decode.** `reads_beside()` stays false: one scratch, one stream.
5. **Logits on the card.** `forward()` copies the logits to the host; the placement says `logits_dev = -1` and the host
   picks on the CPU. The card's picker needs the head's buffer as the window (unit 2).
6. **A pack that is a folder.** `family_of()` opens `--pack` as a GGUF. The Hy4 pack is a folder (`hy4.txt`,
   `tensors.txt`, `engram.bin`): start with `--family hy4`. A Hy4 GGUF is recognised by its architecture and described
   from its header; binding it needs the packed folder and says so.

## 4. The units

Each at most about 2,000 moved lines, each builds alone.

| Unit | What | State |
|---|---|---|
| 1 | `models/hy4/`: spec, reader (folder and GGUF header), placement, registration, CPU tests; the engine's external state (`Options::external_state`, `Model::bind_state`); load, prefill and decode of one chat on one card | this branch, see `REPORT-hy4-host-143.md` |
| 2 | the logits left on the card in the host's window; the stop flag between chunks | open |
| 3 | rows of several chats in one step: `window()` over (chat, position) rows; `attn_core` takes the state a row | open |
| 4 | `give_way` / `take_back` over `kv_give_experts`; the placer driven by the host's slots; `HY4_HOT` in `quiet()` | open |
| 5 | several cards: the layer split first (parts per card, `StatePart::dev`), then tensor parallel | open |
| 6 | the drafters: `hring` as a part, the MTP block's rows as parts, then DFly2 | open |
| 7 | pictures: `hy4_vision.cu` behind `vision::Tower` | open |
| 8 | 8-bit rows picked by the host's plan (F16 where the context fits, as `--kv auto`), K/V streaming to RAM as `Tier::both` | open |
| 9 | `families/hy4.py` and the setup start `saguaro-model`; `hy4_main.cpp` retires after the card gates | open |

## 5. Decided here, with the source

- One engine, no second copy of kernels: the family library links `maya-hy4`'s own objects without `hy4_main.cpp`.
- State pointers bound per call: the shape of `models/ds4/ds4_runtime.cpp` (`seq_bind` before `feed`), with the bytes
  in the Store instead of the engine. Invented here: `bind_state`'s argument list.
- The warm-up of `Model::load` runs forwards over the caches; on this path there are none at load, so it is left out
  (as `SAGUARO_HY4_NO_WARMUP`): the first request pays the kernels' first launches.
