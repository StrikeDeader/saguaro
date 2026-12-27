# DeepSeek-V4.1-Flash on the model host

Today `saguaro-ds4` (target `maya-ds4`, `src/ds4/`) is a whole program: engine, conversations, memory, serve loop.
On the host the engine keeps the model and its experts; the host keeps the conversations, the queue, the sampler and
the protocol. This file says who does what, what the host lacks for this model, and the units left.

## Who does what

| today in `src/ds4/` | on the host |
|---|---|
| `ds4_main.cpp`: GEN lines, admission, batching, PAUSE / STOP, stop words, INFO lines | `runtime/sched` + `runtime/wire` |
| `ds4_main.cpp`: conversation slots, restore points, session files, turn saves (`ds4_slots.hpp`, slot_save/load) | `runtime/conv` Store over the family's state parts |
| `ds4_model.cu`: elastic K/V pool, `el_*`, who gives memory to whom | Store regions + host plan; experts give way through `Model::give_way` (unit 2) |
| `ds4_model.cu`: sample, log-probabilities, penalties | host picker over the logits window |
| `ds4_main.cpp`: arch defaults, NUMA policy, shipped expert profile, module warm-up | `ds4_startup.cpp` + `ds4_module_warm.cpp`, called by both programs (unit 1b, done) |
| `ds4_model.cu`: load, dense layers, experts in VRAM / RAM / SSD store, CPU lane, prompt chunks, decode | stays: called, not copied |
| `ds4_model.cu`: DSpark drafter, verify windows, draft cost | `Model::drafter()` + host draft widths (unit 4) |
| `ds4_vision.cu` | `Model::tower()` (unit 6) |
| `ds4_model.cu`: layer split, TP, EP pairs, read helper, piped decode | stays in the engine; the placement reports it (unit 5) |

## How a conversation's state is the host's

The engine already keeps a set of pointers a conversation (`SeqState`) and swaps them in. `Options::host_state` (off by
default; the old program never sets it) lets the caller supply them: `Model::seq_attach()` points an engine
conversation at the host's regions before each call. The engine then holds nothing between calls, so any host
conversation can use any engine slot. The parts, in order (`models/ds4/ds4_pack.hpp`):

| part | kind | bytes |
|---|---|---|
| `rings` | fixed, card | every trunk layer's window ring (128 x 528) and each compressor's partial group (2 x ratio x 512 x 4) |
| `kv.<layer>` | per cell, card | one a KV source: ceil(288 / ratio); rows are packed, a row a completed group |
| `index_keys.<layer>` | per cell, card | one a KV source an indexer layer reads: ceil(80 / ratio) |
| `engram_tail` | fixed, host | the last (n-gram - 1) Engram tokens: the look-back at a read's start |

A V4.1-Flash conversation is 920 bytes a token (0.90 GiB at 1M) plus about 2.6 MiB of rings. K/V formats are unchanged. `bind()` compares
this layout with the engine's own (`host_layout()`) and refuses a difference. The older `describe()` counted index
keys for every indexer layer; the engine only keeps them for KV sources, so the host uses the layout above.

`Options::host_state_bytes` keeps the card room the host allocates after the load (rings x rows, K/V at the context, the
largest part's copy while it grows, logits window, 128 MiB) free of experts.

## What the host lacks for this model

1. **Experts in RAM / on SSD.** The planner already splits a model's experts over VRAM, RAM and SSD, but the host gave
   the conversations it parks all of that RAM too. `DevicePlace::cache_rest_in_ram` (DS4 sets it, nobody else) takes the
   experts' part off, when all of them fit; when they do not, the engine by default reads them from the files and copies none.
   Still different: the engine copies only with 16 GiB to spare (its margin and the auto rule), the planner does not know that.
2. **Slots are advice.** The engine sizes its experts from the free VRAM, not from `cache_slots`. It keeps room for the
   full context, so it does not depend on giving way, but it holds fewer experts than a plan that lets them give way.
3. **CPU lane.** The host has no line for its threads; the engine picks them itself.
4. **Pairs of cards (EP).** `DevicePlace` cannot say "this expert is served by the other card of the pair".
5. **Reads beside decode.** The engine's reader works on its own streams and wants a conversation of its own for the
   whole read; the host's read call is one chunk.
6. **Turbo.** The host carries one on/off per row, DS4 has two levels (`set_turbo`).

7. **Start-up before CUDA.** `bind()` runs after the host has asked the cards for their memory, so a
   `CUDA_MODULE_LOADING` the engine sets there comes too late. Only `DS4_MODULE_WARM` and `DS4_READ_HELP` want one (both
   off). The NUMA policy holds for the threads the engine starts, not for the host's own.

None of these stops one chat on one card; none was built here.

## The engine's own buffers in the plan

`src/ds4/ds4_work_mem.hpp` counts them from the pack's numbers with the engine's own lists: a window's buffers, the prompt
path's fixed part, its ring at the most it can be (400 MB; the real size follows the measured link), a multi step's rows, the
load's small conversation. A GGUF pack's prompt rows are lent by the expert slots, so they are not counted; an EXL3 pack's are,
for a chunk of 8,192. The slots of the pulls count only on a card that does not hold every expert. V4.1-Flash GSQ-RCO on 16 or
24 GB: 1,122 MiB at 1M context, 968 MiB at 128K (the guess before was 1,536), 173 MiB of pull slots, 2.7 GiB of pinned RAM
(the embedding and two chunks' rows). Not counted: cuBLAS's workspace and the kernels' code. The lists are a second copy
of the engine's, so `bind()` prints planned against loaded and says when the load took over 16 MiB more.

## Units left

Each is at most about 2,000 moved lines and builds alone. Every new behaviour behind its own switch, off.

1. **1a. Card check of this step** (no code): the test in `REPORT-ds4-host-143.md`.
   **1b. Setup parity: done**, not run on a card. bind() still never writes `<pack>/expert-profile.bin`.
2. **Experts give way.** `give_way` / `take_back` over the engine's take-from-experts code (`el_take`, its give-back), so
   `host_state_bytes` shrinks to the first state. Separates that code from the elastic pool.
3. **Read beside decode.** `reads_beside()` over the engine's reader; needs lacking item 5.
4. **DSpark drafter.** `drafter_rings` / drafter parts in the state, `Model::drafter()`, verify windows (width > 1) with
   the engine's `verify`, draft widths by the host. Then lookup windows.
5. **Several cards.** Layer split first (one part a source per card that reads it), then TP, then EP pairs 0-1 / 2-3;
   `Placement` from the engine's split.
6. **Pictures.** The tower as `Model::tower()`; picture rows as `PictureRows`.
7. **RAM and SSD store:** `--ssd-cache` and `--mmap-experts` as family settings.
8. **HIP.** Link the same objects on RDNA4; the seam uses only calls the engine already makes there.
9. **Switch-over.** Setup and server configs, saved conversations, then delete the serve loop, slots, sampler and
   elastic pool from `src/ds4/`. Only after equal text and equal speed on every card type.
ERNIE-5.5 shares the engine but has MLA caches of another shape: refused by name until it has its own parts.
