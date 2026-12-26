# Ling on the shared model host

Ling-3.2-air (architecture `bailingmoe3`: 42 blocks, KDA and MLA attention, 512 experts a layer in the published
GGUF) runs today on its own program, `saguaro-ling`. This file is the inventory and the order of moving it to
`saguaro-model` (`app/model_host`). `saguaro-ling` stays the default until the new path is measured on cards.
CPU-side work only so far: no card has run any of this.

## 1. What today's files do, and who does it on the host

| Today (`src/ling`) | On the host |
|---|---|
| `ling_main.cu` 3,310 lines: options, stdin protocol, queue, slots, sampling, stop, session files, exit save | the host (`host_main`, `sched/host_loop`, `conv/store`, `sample`): nothing is moved |
| `ling_restore.hpp`: restore points and session files | the host's Store: checkpoint, park, save, load of the declared parts |
| `ling_conv_pick.hpp`, `Model::conv_init / conv_bind` (`--parallel`, one card only) | the Store's records; `Model::host_bind` binds one per call, on any number of cards |
| `ling_elastic.hpp`, `ling_vmm.hpp`, `kv_*`: the growing K/V | the Store grows the parts; the VMM is still the expert pool's (give-way) |
| `ling_gguf.hpp`: file set and geometry | the family (`models/ling/ling_spec.hpp` reads the same code) |
| `ling_model.cu`: load, layer split, read pipeline, step, expert pool, CPU lane | the family, by calling `ling::Model` (`models/ling/ling_host.cu`); no second copy of a kernel |
| `ling_kernels.cu` 2,983 lines | the family, unchanged |
| `ling_drafting.hpp`, `Model::mtp_*`, `step_window`: the MTP drafter | not on the host yet (unit 3) |
| `ling_vision.cu`: the picture tower | not on the host yet (unit 5) |
| `ling_parity.*`: file and kernel checks | stays with `saguaro-ling` |

## 2. The seam

`Options::host_state` (off; `saguaro-ling` never sets it). With it `ling::Model`

- allocates no K/V and no KDA state; `host_bind()` points each layer at the host's regions before a call, and
  keeps one recorded step (graph) for each bound state, the least recently used one dropped;
- takes the prompt chunk and the layer split as the plan gave them, and sizes each card's expert pool by the
  host's slots (`host_pool_bytes`); it keeps no prompt tiles in unbooked VRAM (`LING_KV_REUSE`);
- gives room back from the expert pool when the host asks (`host_give_way`), and ends each call with every card's
  stream idle (`host_sync`), as the host may move the state next.

State parts, per card `s`: `mla_lat.s` (FP16, a run per MLA layer), `mla_kpe.s`, `kda.s` (fixed: each KDA layer's
recurrent state, then its convolution tail); last `meta` (host memory): the position the recurrent state stands at.
A call must start at that position or at 0; anything else is refused by name. A card without a layer of one kind
has no such part. For the published IQ2_XXS file: 8,064 bytes a position and 74.9 MiB fixed for a conversation.

Placement: equal block ranges in card order, as today's default. The prompt chunk is 256 to 2,048 by the room beside
the dense weights. Refused by name: a context past the trained 262,144, tensor parallel, other layouts, pictures,
a step wider than one token a row.

## 3. What the host lacks for Ling

1. **RAM of the experts.** The engine keeps copies of the experts outside VRAM in RAM and sizes that itself (the
   available RAM less 8 GiB). The host's plan does not book it, so parked chats and that store can both count on the
   same RAM. The engine's file tier is not reported either.
2. **Regrowing the pool.** `take_back` is 0: an expert pool that gave way stays small until a restart.
3. **YaRN past 262,144.** The rope level is conversation state (rows are rotated again when it changes): it needs a
   field in `meta` and the rewrite over the host's runs. Until then the host path has LESS context than
   `saguaro-ling` (1M), so it cannot become the default.
4. **Drafts.** The MTP block has its own K/V and a ring of hidden rows: two more parts, a `ModelDrafter`, and
   `step_window` / `commit_window` through `Step.width > 1`.
5. **Rows in one step.** A step runs its rows one after another (as `--parallel` does today): N chats share one
   chat's speed.
6. **Stop inside a read call.** A read call is one chunk on one card, 2 x cards chunks on several; a stop is seen
   between calls only.
7. **Reads beside answers** (`reads_beside`), INT8 K/V (`--kv q8`), pictures with their 3-axis positions.
8. **cuBLAS scratch** is booked as an estimate (256 MiB a card); the load prints allocated against booked.

## 4. Units

| # | Unit | Lines moved or new | Done when |
|---|---|---|---|
| 1 | Family, plan, one and several cards, several chats, saves (this branch) | ~900 new, ~220 moved | the card test in `REPORT-ling-host-143.md` passes |
| 2 | RAM store sized by the host's plan; `take_back`; expert profile saved | ~400 | a parked chat and the store never exceed the RAM budget |
| 3 | Drafter: two parts, `ModelDrafter`, windows | ~900 | greedy text the same with drafts on and off |
| 4 | YaRN level in `meta`, rotation over the host's runs; 1M | ~300 | a chat crossing 262,144 answers as `saguaro-ling` does |
| 5 | Pictures through the host's tower lending | ~800 | the picture smoke of `saguaro-ling` |
| 6 | One forward for several rows; reads beside answers | ~1,500 | 2 and 4 chats faster than taking turns |
| 7 | `families/ling.py` and the server use the host | ~200 | no target slower than `saguaro-ling` |

Each unit builds alone and leaves `saguaro-ling` as it is. Tensor parallel (`--tp 2`) follows unit 6.
