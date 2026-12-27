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
2. **Experts do not leave the card.** The engine now takes at most the plan's slots (`Options::host_cache_bytes`), and keeps
   the whole context free from the start. What it holds less than the plan's figure at the load is handed to the growing
   conversations by `give_way` and taken back (`ds4_room.hpp`): bookkeeping, no expert moves. Unit 2 makes them move.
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
load's small conversation. The slots of the pulls count only on a card that does not hold every expert.

**The rows of a prompt chunk** (1.8 GiB for 8K tokens, 3.5 for 16K, 7.1 for 32K). A GGUF pack's lie in expert slots when the
card's room for experts holds them twice; else the engine takes its own. `chunk_pick()` applies that rule to the room left with
every chat at the whole context, less 1.25 GiB for the engine's reserve: rows that do not fit twice are booked. The engine
takes no longer default chunk than the one planned (`Options::host_chunk`), so it can not choose rows the plan did not see. On
a card near the limit that is a shorter chunk than `saguaro-ds4` would take, and slower long reads. An EXL3 pack's are always booked.

**Host RAM** (`DevicePlace::host_bytes`): the embedding, three sets of a chunk's rows, the ring's stage in RAM, the request
ring, the swap, refill and pull stages, and the Engram rows' cache at its most (256 MiB, not pinned).

V4.1-Flash GSQ-RCO, 2 chats: 1,122 MiB of card buffers at 1M context, 968 MiB at 128K, 173 MiB of pull slots; RAM 2.7 GiB (16 GB
card, 1M) to 4.3 GiB (24 GB). Not counted: cuBLAS's workspace, the kernels' code, the load's own short-lived stages. The lists
are a second copy of the engine's, so `bind()` prints planned against loaded and says when the load took over 16 MiB more.

## Units left

Each is at most about 2,000 moved lines and builds alone. Every new behaviour behind its own switch, off.

1. **1a. Card check of this step** (no code): the test in `REPORT-ds4-host-143.md`.
   **1b. Setup parity: done**, not run on a card. bind() still never writes `<pack>/expert-profile.bin`.
2. **Experts give way**, planned below.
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

## Unit 2: experts give way (plan)

**Gain.** Today the room of the whole context stands empty while the chats are short. For GSQ-RCO at 1M that is 170 experts with 2
chats (813 instead of 643 on 16 GB, 1,595 instead of 1,425 on 24 GB) and 678 with 8 chats (24 GB). No answer depends on it.

**Why it is not a wrapper.** `el_take` / `el_give_back` do the move already, but:

- `el_open` makes no pool under `host_state`, and the pool's granules go to the engine's own conversations. The host's go through
  the driver, so a given granule must be released to it, and made again on the way back.
- `el_take_refusal` refuses whenever `recent_n > 0`. One GGUF card has 32 recent slots a layer by default (`DS4_LAND`), so on
  one card nothing would ever be taken. The recent slots are the last slots of a layer: they lie in the very tail that gives.
- Whether the tail can give is known only after the slots are placed: `kmax` is the smallest layer's slot count less one, and a card
  that lends no prompt rows has no tail. Experts placed into room that then can not be given back would starve the chats.

**Steps.** Switch `DS4_HOST_GIVE_WAY=1`, off; one load line says the bytes that can move. Each step builds alone.

1. `elastic::Pool`: `give_out(di, n)` releases idle granules to the driver, `refill(di, n)` makes them again; a count `out[di]` that
   `audit()` and `held_dev()` include. Test: `ds4_elastic_pool_test` on its fake driver, with a create that fails half way.
2. `el_take_solo` for a GGUF layer with recent slots. `rc_drain(true)` is there. A recent slot's expert is a copy: clear
   `rc_exp` / `rc_fill` / `rc_land` as the EXL3 branch does, no RAM slot and no file read; on the way back the slot returns empty.
   `el_slot_given` already keeps fills out of a given slot. Drop the refusal for this mode only.
3. `Options::host_take_bytes` = (slots at the load - slots at the full context) x slot size. `el_open` makes the pool with no
   conversation buffers, each sequence's `tokens` set to the context, so `seq_backed`, `el_cover` and `seq_reserve` stay
   no-ops; the load's own scratch K/V keeps its plain allocation (`el_open() != nullptr` at the window buffers and in
   `alloc_seqs`). `el_fill` makes no granules and sets `el_rmax` to the bytes plus two granules.
4. `keep_b` leaves out `host_take_bytes` only while the take stands. In `place_experts`, before the tail is allocated: if the
   refusal is not empty, the card does not lend, `cap < need + take_room`, or `tail_alloc` fails, clear the take and place
   again. Nothing is allocated before that point but the engine's own rows, which are taken once.
5. `Model::host_give(bytes)`: `el_take`, then `give_out`; `host_take(bytes)`: `refill`, `el_give_back`, then `give_out` of what was
   not used. Whole granules (2 MiB); both restore the current device. `Ds4Model::give_way` asks `CacheRoom` first, then this;
   `take_back` the other way round. The host calls both between steps, on the thread that runs them.
6. Plan: a taken expert keeps its bytes twice in pinned RAM (its granule's page and a copy-tier slot); book 2 x `host_take_bytes`
   in `host_bytes`, or drop the page where the copy tier has the expert.

**Card test.** 16 GB, 2 chats, `DS4_CHECK_ELASTIC=1` (compares the bytes of every granule and RAM copy): grow one chat past
the load's state, end it, let the host go idle, repeat three times. Pass: "every byte as given", no "PAST THE PLAN", free VRAM
back at its first figure, answers like the switch-off run's. Then speed: short chats with the switch on against off.
