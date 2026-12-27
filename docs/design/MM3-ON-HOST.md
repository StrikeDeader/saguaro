# MiniMax-M3.1-Flash (mm3) on the shared model host

State 2026-12-26: units 1 and 2 are written, not run on a card (see REPORT-mm3-host-143.md for what is proven). `saguaro-mm3` stays the default engine. The host's family is
`mm3` (`saguaro-model --family mm3 --pack <the pack folder>`: a pack is `mm3.txt` + `tensors.txt` beside the model's files, so
the family is named, not read from a GGUF header).

## What today's files do, and who does it on the host

| Today | Lines | On the host |
|---|---|---|
| `mm3_main.cpp`: stdin protocol, queue, `--parallel` slots, stop / pause / wrap, sampling, DSpark verify, saved chats (`SlotStore`), parks, `INFO` / `VRAM` lines, profile file, `--calibrate-prefill`, `--ppl` | 3,157 | host (`runtime/sched`, `conv`, `serve`, `sample`), except: DSpark verify (unit 5), profile file (unit 3), the two measuring modes (stay in `saguaro-mm3`) |
| `mm3_park.hpp`, `mm3_state_gate.hpp`, `mm3_slots.hpp`, `mm3_serve_wire.hpp`, `mm3_sample.hpp`, `mm3_cands.hpp`, `mm3_kv_host_growth.hpp`, `mm3_kv_relief.hpp` | 1,040 | host; they go when `saguaro-mm3` goes |
| `mm3_model.cu`: load, layer split, residency, pinned pool, promotions, CPU lane calls, the token / window / prompt paths, graphs, card pipeline; and K/V ring, elastic index keys, `state_save`, park jobs | 5,910 | family, through `Options::host_kv`; the second half of the list is the host's and is skipped in that mode |
| `mm3_kernels.cu`, `mm3_exl3.cu`, `mm3_gguf.cu`, `mm3_gv.cu`, `src/ds4/ds4_iq*` | 7,270 + ds4 | family, called as they are |
| `mm3_cpu*.cpp`, `mm3_lane_plan.hpp` | 790 | family (CPU lane) |
| `mm3_tp.cu` (tensor parallel, EXL3 packs, one chat) | 3,530 | unit 7 |
| `mm3_dspark.cu` | 731 | unit 5 |
| `mm3_vision.cu` | 730 | unit 4 |

## How it fits together

- `models/mm3/mm3_spec.hpp` reads the pack with the engine's own reader. The functions both sides count with are in headers
  without a GPU include: `mm3_sizes.hpp`, `mm3_kv_fmt.hpp`, `mm3_gguf_host.hpp`.
- State: five parts a card (`k`, `k_scale`, `v`, `v_scale`, `index`), one run a layer, INT8 K/V with rotated rows and BF16 index
  keys as today: 1,312 bytes a position a layer, 78,720 for the 60 layers. No fixed parts, so any position can be rewound to.
- Placement: the engine's split rule (`split_layers`) over the cards' memory; the engine then loads exactly that split.
- Experts: a card's slots are the host's cache (`cache_slots`, a slot is the card's largest expert). Past them: pinned pool,
  CPU lane, then the files, as today. `give_way` / `take_back` move the coldest experts (needs CUDA's virtual memory; on AMD
  `give_way` answers 0). A card whose experts may be asked back runs no host-free layers and no graphs.
- Before each call `set_host_kv` seats the rows' memory in the engine's sequence slots; graphs are dropped when an address moved.
- Logits: the engine reads them to the host, so the window is host memory (`logits_dev` -1) and the host picks.

## The K/V window (unit 2)

- The runtime's store slides the window (as for Glimmer and NemoChonk): `[0, split)` in pinned RAM, `[split, ...)` on the card. The
  engine's own streaming keeps a ring plus a copy of everything in RAM; that ring is not used here.
- `KvHost::split` (ring 0) is the only new thing the kernels know: a key below `split` is read from the host rows. The card's
  pointers are given as position 0's, so writing and reading a card row is the same code as without a window.
- The four K/V parts are `Tier::both`. The index keys stay on the card (256 bytes a position a layer, 3.75 GiB for 262K over all
  cards): each token scores all of them.
- A prompt chunk first copies the host blocks it kept into gather slots (`kv_gather`, today's code): up to 2,048 blocks of 128
  positions, booked as `read_bytes`; blocks past the slots are read over PCIe. Without the wide read there are no slots. A token
  reads its blocks in place, as today.
- `split` and the pointers are part of what a captured graph holds, so a slide drops the graphs (once per half window).
- INT8 only; a BF16 cache with a window is refused by name.

Settings read from the environment until the host has keys for them: `SAGUARO_MM3_CHUNK` (1024), `SAGUARO_MM3_STAGING` (48),
`SAGUARO_MM3_PROFILE` (an expert profile to place by; none: round robin).

## What the host lacks for this model

1. (closed) **RAM for experts and for parked chats was promised twice**: `keep_bytes` was the whole `host_capacity` whatever the
   family pinned. Now `Model::expert_ram()` says what the family holds after `bind()`, and the store gets the rest (`keep_room`).
   The mm3 pool leaves room for the K/V host tier and for parking every row's state (at most a quarter of the host's room).
   NemoChonk also holds experts in RAM and does not answer `expert_ram()` yet.
2. **A family's own settings** (chunk, staging, profile): `ModelConfig` has no place for them.
3. **`describe()` is not told whether the plan runs a window.** So the gather slots (below) are booked for any context past 32K
   (277 MiB a card at 262K). `bind()` sees the plan: without a window they are not allocated and their room holds experts instead.
   The plan's own expert count does not show those. Wanted: the window in `ModelConfig` before `describe()`.
4. **Per-chat slots.** A lone chat's next step may land in another sequence slot after a neighbour leaves; harmless, but it
   drops the graphs.

## Units left, in order (each buildable alone)

2. **K/V window**: written, see below.
3. **Learned expert profile**: load / save in the family (`quiet()`), items 1 and 2 above in the host. ~300 lines.
4. **Pictures**: `Vision` behind `vision::Tower`, its room from `lend_slots`; `set_images` from `ReadCtx::pictures`. ~400 lines.
5. **DSpark**: its ring as a state part, `propose()` over `draft()`, steps of width > 1 through the window path. ~1,000 lines.
6. **Several stages at once**: `lanes()` / `begin()` / `finish()` over `pipe_tick`, and a read beside steps. ~800 lines.
7. **Tensor parallel** (`mm3_tp.cu`): needs its K/V shards as parts. ~2,000 lines.
8. **Logits on the head's card** with the device picker. ~150 lines.
9. The switch-over in `serve/` and `families/minimax.py` after the card gates; then the host's half of `src/mm3` is deleted.
