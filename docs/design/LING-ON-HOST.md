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
- gives room back from the expert pool when the host asks (`host_give_way`), takes it again at a quiet point
  (`host_take_back`: up to the size at the load, the hottest experts first), and ends each call with every card's
  stream idle (`host_sync`), as the host may move the state next.

State parts:

| Part | Kind | Holds |
|---|---|---|
| `mla_lat.<block>` | per cell, on the block's card | 1,024 B FP16 (`f16`, today's default) or 544 B INT8 (`q8`) |
| `mla_kpe.<card>` | per cell, a run per MLA block | 128 B a block |
| `kda.<card>` | fixed | each KDA block's recurrent state, then its convolution tail |
| `rope.<context>` | per cell, host, 1 B | only past the trained context: the rope level of the position's row |
| `meta` | fixed, host | the position the recurrent state stands at |

A call must start at `meta`'s position or at 0; anything else is refused by name. The latent rows are a part a block so
that a growing chat moves one block's rows at a time: the plan books half of the largest part beside the rows (3.5 GiB at
1M for one part a card, 0.5 GiB for one a block). A chat of the published file takes 8,064 B a position in `f16`,
4,704 B in `q8`, and 74.9 MiB fixed. The format is the host's `--kv` / the config's `"kv"`; a save of the other format is
another identity and is not loaded.

**1M.** As today, a chat is plain up to 262,144 positions; the call that passes them turns the stored rows once
(`Model::rope_raise`) and the rest is written at the YaRN level. Two differences. A long new prompt is read in calls, so
its first 262,144 positions are computed plain; `saguaro-ling` reads it as one call, all at the YaRN level. And a chat
rolled back below the line has its rows turned back (`elastic::yarn_undo_scale`). The Store's checkpoint takes `meta`
back but not the rows, hence the level beside the rows. A call that fails while it turns rows marks them mixed, and only
a call at 0 is taken then. The factor is context / 262,144, so the part's name carries the context: saves of another
context setting are not loaded.

**RAM.** `Placement::expert_ram_bytes` says what the experts take in RAM at most. The host books it, less 8 GiB or the
guaranteed chats' host tier, whichever is more (`host_plan.hpp`, `expert_ram`), hands the figure to the family
(`ModelConfig::expert_ram_bytes`) and lets the chats hold only the rest (`chat_ram`). Nothing is booked where every card
keeps all of its experts at the full context. Ling fills it by whole blocks and reads the others from the drive.

A card that must give way later starts one expert short in each block: the engine keeps RAM copies only for blocks that
are not whole in VRAM, and without a copy a block cannot give.

Placement: equal block ranges in card order, as today's default. The prompt chunk is 256 to 2,048 by the room beside
the dense weights. Refused by name: more than 1,048,576 positions, another K/V format, tensor parallel, other layouts,
pictures, a step wider than one token a row.

**Moving to the shared expert tiers** (`runtime/experts`, `EXPERTS-ON-HOST.md`, not merged here). Nothing of it is copied.

| Here | There |
|---|---|
| `ModelConfig::expert_ram_bytes` | `RamOptions::budget` |
| `expert_ram()` in `host_plan.hpp` | `expert_ram_budget()` with `headroom` 8 GiB |
| `Layer`: file, offset and stride of gate / up / down, a blob aligned to 256 | `ExpertLayout`: three parts, `align` 256 |
| `Layer::host_blobs`, by block | `RamStore`, by expert, hottest first |
| `read_expert_blob` | `ExpertSource::acquire` |
| `pool_give_gpu`, `pool_take_gpu` | `Residency` with the pool as its `Mover` |

## 3. What the host lacks for Ling

1. **Giving RAM back.** The experts' RAM is booked at the load and stays: parked chats that need more go to the session
   files. The shared RAM store gives way by expert; Ling gets that by moving onto it.
2. **RAM by use.** The planner knows the machine's RAM, not what other programs hold now. The engine takes the smaller
   of the booking and what is free less 8 GiB; the chats' share is not corrected.
3. **A guarantee for every chat.** The plan wants room for all `--parallel` chats at the full context. `saguaro-ling`
   starts several chats at 1M and lets them share what there is.
4. **Drafts.** The MTP block has its own K/V and a ring of hidden rows: two more parts, a `ModelDrafter`, and
   `step_window` / `commit_window` through `Step.width > 1`.
5. **Rows in one step.** A step runs its rows one after another (as `--parallel` does today): N chats share one
   chat's speed.
6. **A client's cancel inside a read call.** The host's stop flag is for its end only (`HostLoop::quit`); a read on several
   cards then ends at one chunk on all of them (`seam::ReadFeed`). A cancel is seen between calls: one chunk on one card,
   2 x cards chunks on several. Seeing it earlier needs a flag from the host.
7. **Reads beside answers** (`reads_beside`), pictures with their 3-axis positions.
8. **Room after the load.** Exact in the plan: the BLAS workspace (32 MiB, QFN's) and the prompt kernels' rows (72 MiB).
   Not measured: the kernels' code (144 MiB) and a chat's recorded step (8 MiB), and AMD's libraries (320 MiB, Hy4's figure).

## 4. Units

| # | Unit | Lines moved or new | Done when |
|---|---|---|---|
| 1 | Family, plan, one and several cards, several chats, saves (done, not run on a card) | ~900 new, ~220 moved | the card test in `REPORT-ling-host-143.md` passes |
| 2 | `q8`, 1M, the experts' RAM in the plan, the pool grows back (done, not run on a card) | ~350 | the same test, steps 5 to 8 |
| 3 | Onto `runtime/experts`: RAM by expert, give-way, the drive's cache | ~600 | no slower than `saguaro-ling` with a third of the experts outside VRAM |
| 4 | Drafter: two parts, `ModelDrafter`, windows | ~900 | greedy text the same with drafts on and off |
| 5 | Pictures through the host's tower lending | ~800 | the picture smoke of `saguaro-ling` |
| 6 | One forward for several rows; reads beside answers | ~1,500 | 2 and 4 chats faster than taking turns |
| 7 | `families/ling.py` and the server use the host | ~200 | no target slower than `saguaro-ling` |

Each unit builds alone and leaves `saguaro-ling` as it is. Tensor parallel (`--tp 2`) follows unit 6.
