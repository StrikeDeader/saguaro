# The elastic KV resident window (SAGUARO_KV_RESIDENT_ELASTIC) - design

DESIGN ONLY (Ken 12-06 list item for 1.3.5/1.3.6/1.4): no code changes beyond this doc.
Scope: QFN's engine (`engines/qfn`, `saguaro-qfn`), Qwen4-35B-A3B and Qwen3.8-Flash-Next, KV
streaming (`--kv-resident`). The MTP/DMTP drafter's ring (a streamed state with `ring_cells > 0`,
`kv_plan`'s mode 2) is NOT in scope - its window is sized by the draft width and stays as it is.

## 1. What KV streaming does today, and where the window is fixed

A streamed QSA layer keeps its AUTHORITATIVE K/V in pinned, device-mapped host memory
(`engines/qfn/include/saguaro_qfn/kernels/kv_stream.hpp:1-21`). VRAM holds a pool of `n_slots` pages (one page =
`page_size` = 4 cells = one indexer block; 4,224 B in int8, 2,304 B in q4_0, 3,264 B in K8V4 -
`kv_stream.cu:208-216`, `kv_q8.hpp:22-26`, `kv_q4.hpp:33-37`), and the page table is a RESIDENCY
MAP. After the indexer selects a token's cells (Qwen4: `idx_top_k` = 2048, `idx_block` = 4 -
`geometry.hpp:46-47`, `qsa.hpp:104`), `kv_stream_resolve` makes every named block resident: a
clock sweep picks victim slots and the copy kernel reads the missed blocks from the host copy over
PCIe, inside the captured layer graphs (`kv_stream.cu:91-180,223-243`, called from `qsa_layer` at
`layer.cpp:3393`). Writers always write the host copy and the slot only if resident, so slots never
go stale (`kv_stream.hpp:16-17`).

The window size is fixed at load, in four places that all read one number:

1. `--kv-resident N` is parsed once (`generate.cpp:3231`), validated (`:4001-4005`) and set into
   `g_kv_resident` (`layer.cpp:622,2237`); the minimum is `qsa_kv_resident_min()` = 20480 cells
   (`layer.cpp:2239`). The tuner only offers 32768/49152/65536 (`strata_control/tune_knobs.py:147`),
   and the setup writes 32768 (`docs/SETTINGS.md:2422`).
2. `kv_plan` (`layer.cpp:1509-1527`) turns it into the plan once: mode 1 (streamed) with
   `slots = ceil(max(g_kv_resident, 20480) / page_size)`; a context that fits is mode 0 (whole).
3. `qsa_state_init` carves the VRAM pools for exactly `p.slots` pages (`layer.cpp:2727-2821`) and
   the residency map's arrays (`slot_block/stamp/ref`, `miss_block/miss_slot`) for exactly
   `p.slots` slots (`layer.cpp:2860-2868`). `qsa_state_bytes` (`:2673-2707`) prices the same.
4. `resolve_kernel` takes the map by VALUE, so `m.n_slots` is baked into every captured layer graph
   (`kv_stream.cu:91-120`; the map's pointers are fixed addresses - `kv_stream.hpp:65`).

Under `SAGUARO_ELASTIC_SLOTS` the pool arrays sit in a VMM range backed from the per-device slot
budget - but the range is reserved for `p.slots` units (`layer.cpp:2769` `add(b, p.slots, true)`)
and `slot_units` caps at `a.units` (`slot_sizing.hpp:37-44`): the budget can back the window's
chunks as the conversation fills it, and never one past it. The elastic-slot growth driver
(`session_slot_fit` -> `qsa_slots_grow`, `session.cpp:215-272`, called at the admit and the read,
`generate.cpp:15510`) therefore grows the BACKING of a fixed window, not the window.

So today the window is a load-time constant per state, and the only ways to change it are a restart
or a different `--kv-resident`. The measured cost of fixing it low: a window below the context made
answers 22-34% slower (tuner's never-pick list, `tune_knobs.py:164`); raising 32768 -> 65536 at
128K measured +5.4% decode, 5/5, on the R9700 (`tune_knobs.py:82-83`, arm `kv_resident_64k`).

## 2. What already exists to build on

The engine has five growth machines; the window needs no new kind of machinery, only a new customer
of them:

- **VMM** (`engines/qfn/include/saguaro_qfn/core/vmm.hpp`): an address range reserved once, physical memory mapped
  and unmapped in the device's granularity (2 MiB on CUDA/HIP; `vmm_granularity`, `vmm_available`,
  `vmm_reason` says which cards do and why not). Every captured graph and stored pointer stays valid
  because no address ever moves.
- **The elastic K/V pools (`--kv-grow`, mode 0 only)**: `ElasticPool` ranges per state
  (`layer.cpp:1395-1501`, `qsa_kv_elastic_grow/shrink`), and `kvg_ensure`/`kvg_trim`
  (`generate.cpp:9505-9669`) grow the pools by having the expert cache give up slots just below the
  prompt loan (with the hotter-into-colder expert move) and hand them back on a trim. Its gate is
  explicit: one GPU, `--kv-resident <= 0`, no `--batch`, a profile, every expert in RAM
  (`generate.cpp:6144-6152`) - i.e. exactly the configurations this design does NOT cover today.
- **The elastic slots + the give path**: the per-device `SlotBudget` of whole chunks
  (`layer.cpp:1549-1652`, `qsa_slot_budget_add/give/take/release`), `qsa_slots_grow`'s all-or-nothing
  map from it (`:1761-1809`), `qsa_slot_trim`'s give-back (`:1810-1830`), and the serve loop's Give
  path (`generate.cpp:15071-15141`): per card, the expert cache gives the budget whole chunks from
  the slots just below its prompt loan, only on a quiet card (no window in flight, no prompt chunk
  being read), and the VRAM relief hook (`vram_relief`, `layer.cpp:1659-1670`) lets a grow ask the
  cache for room with ANY expert source. The Give path already runs with no `--batch` at all
  (`generate.cpp:15088-15089`, for the follow pools).
- **The bands and the watchers**: `vram_giveway.hpp` - free VRAM under the trigger means another
  process took the card (the cache gives chunks to the driver, bounded steps, until the band top);
  free VRAM above the band top means growth back; the band IS the hysteresis. Sampled by the serve
  loop's settle, about once a second. `vram_policy.hpp:22-30` - the card's own paging floor
  (`safe_floor_mib`, 512 Linux / 1024 Windows). `idle_reclaim.hpp` (qe1) - an idle slot gives its
  VRAM back on a PRESSURE-following wait while the expert cache is short (`cache_short`, 90%); the
  moving conversation is never the one that gives way. `host_pressure.hpp` (PLAN-bl31) - the 1 Hz
  RAM-pressure beat. `VramLive` (`engines/qfn/include/saguaro_qfn/program/vram_live.hpp`) - the per-card VRAM fingerprint
  report. `slot_give_guard.hpp` (SAGUARO_DEBUG_SLOT_GUARD) - the live loan/region snapshot every
  give path is checked against.
- **The host half**: `SAGUARO_KV_HOST_ELASTIC` (`layer.cpp:675-782`) pins the host copy as the
  conversation grows, and `SAGUARO_KV_VRAM_ELASTIC` (`layer.cpp:1844-2060`, on by default) grows
  the context-scaled DEVICE arrays (page table, pooled keys) with it - gated on
  `g_kv_resident > 0 && host_elastic_on() && vmm_available()` (`layer.cpp:1988`). The window is the
  one part of a streamed state's VRAM that does NOT follow: it is the part this design makes follow.
  `SAGUARO_KV_HOST_ARENA` (opt-in, p3-host-arena item 2) moves that pinning off the decode step: the
  process HostArena (`runtime/mem/include/saguaro/mem/host_arena.hpp`) adopts the pools' array runs
  and registers them ahead of need (the ensure at `slot_admit_fit`'s tail; the mem thread once
  p3-mem-thread-pregrow lands), and the growth path skips the registration when the arena already
  holds the pages - `cudaHostRegister` never runs on the step path (PERF-9).

## 3. The design

### 3.1 At load: reserve the addresses for the biggest window the context can name

With the switch on and a card that does VMM, a streamed state's K/V pool arrays are reserved in a
`VmmRange` sized for `max_window = min(max_context, ...)` cells - not for `--kv-resident` cells -
exactly the `ElasticPool` treatment `qsa_state_init` gives a mode-0 state under `g_kv_elastic`
(`layer.cpp:2783-2805`), extended to mode 1. The start step maps what `--kv-resident` asks for
(the window as today, byte for byte, when the switch is off or the card cannot do VMM). Address
space is cheap and nothing links the driver library (`vmm.hpp:1-7`); physical chunks are mapped on
demand. The residency map's five arrays (`slot_block/stamp/ref`, `miss_block/miss_slot`, carved
whole at `layer.cpp:2860-2868`) are over-carved for `max_window` slots instead of VMM-backed - at
1M context that is 5 x 262,144 x 4 B = 5 MiB of address space per QSA layer, and the fill rules
already exist (`follow_fill_locked`'s `kSlotFillPending`, `layer.cpp:1707-1738`: a fresh chunk of
those arrays must hold -1 / -1 / 0 or nothing reads them legally).

`qsa_state_bytes` prices the over-carve; the load's `DeviceNote` accounting carries it by name.

### 3.2 The window size becomes device-visible (the captured-graph problem)

`resolve_kernel` reads `m.n_slots` from the by-value map (`kv_stream.cu:120`), so a graph captured
at load freezes the window. Re-capturing on every grow is not an option (the layer graphs are
captured once per decode shape at load; a window move is a serve-time event). Instead the live slot
count moves into the map's device-resident control array: `kKvCtlInts` is 16 and ints 10-15 are
free (the u64 counters take 4-9 - `kv_stream.hpp:78`). `ctl[10]` = the live slot count; the kernels
that read `m.n_slots` (resolve's clock-sweep bound and victim scan, reset's slot loop) read
`ctl[10]` and fall back to `m.n_slots` when it is 0, so a graph captured without the switch, and
every existing call site, behave exactly as today. The host writes `ctl[10]` (one 4-byte
`cudaMemcpyAsync`) only on a quiet card, AFTER the chunks it names are mapped (grow) or BEFORE the
chunks it drops are unmapped (shrink) - both under the same quiesce the give path already requires
(`generate.cpp:15073-15074`, `kvg_ensure`'s `quiesce` contract, `generate.cpp:9503-9504`).

The kernel-side guard stays: `n_slots >= RT` (1024) is checked at enqueue
(`kv_stream.cu:231-238`), and the policy floor is `qsa_kv_resident_min()` = 20480 cells = 5120
slots - which also covers the MTP verify window's resolve (n_q drafts x (cap/page_size + 2) = 8 x
514 = 4,112 distinct blocks at DMTP's 8-wide verify, `MODELS.md` Qwen4 drafting; `verify.cpp:2086`).

### 3.3 Granules and steps

- Physical granule: one VMM chunk, 2 MiB (`vmm_granularity`). In int8 a chunk holds 496 slots
  (496 x 4,224 B = 1.998 MiB) = 1,984 cells. A grow maps whole chunks; a shrink unmaps whole
  chunks. No partial chunks, no address moves - the `--kv-grow` contract (`vmm.hpp:1-7`).
- Logical step: `SAGUARO_KV_RESIDENT_ELASTIC_STEP` cells, default 8192 (the `kvg.step` /
  `SAGUARO_KV_GROW_STEP` precedent, `generate.cpp:9482,9493`): the window's target moves in whole
  steps, so the driver is called once per step, not per chunk.
- The window never exceeds the conversation's own cells (`min(max_context, live cells)`) - a block
  past `n_kv` is never named by a selection - and never below 20480 cells (3.2).

### 3.4 Grow: when, from where, in what order

Triggers (all host-side, all on a quiet card - the settle's "no window in flight" check,
`generate.cpp:15073-15074`; never in the token path):

1. **The serve loop's settle** (~1 Hz, where `giveway_step` and `eidle_tick` already run): per
   card, sample `cudaMemGetInfo`; for every streamed state whose conversation has outgrown its
   window, ask for one step more while free VRAM stays above the giveway band top (the band IS the
   hysteresis - a grow at the band top is never chased by a sample at the band top,
   `vram_giveway.hpp:33-40`).
2. **The admit and the read** (`session_slot_fit`'s sites, `generate.cpp:15510`, `:6717`): a
   conversation that grows past its window grows the window with the same fit call that grows its
   host copy and follow pools - but ONLY after the fit's correctness arrays are backed (3.6's
   priority rule), and a refused window grow is soft (the conversation decodes with the window it
   has, exactly as today).
3. **A resume** (a parked conversation comes back): the window regrows from its floor toward the
   parked conversation's cells, the `kvg_trim`'s `hold` rule inverted (`generate.cpp:9632-9639`,
   #1128: a parked conversation comes back through the grow).

Chunk sources, in order (the first that answers pays; the mix is logged):

1. the card's slot budget's spare chunks (`qsa_slot_budget_take`, `layer.cpp:1627-1638`) - chunks
   the cache already gave or the load made;
2. fresh VRAM: `vmm_chunk_new` while free stays above `safe_floor_mib` + the band
   (`vram_policy.hpp:22-30`) - the "GBs unused" on a 4x T4 (64 GB) rig;
3. the expert cache's give path: the `vram_relief` hook (`layer.cpp:1659-1670`) into the Give
   walk-down (`generate.cpp:15071-15141`): slots just below the prompt loan give up their experts
   (the CPU computes those from RAM, like any miss), with `kvg_ensure`'s hotter-into-colder move
   (`generate.cpp:9520-9587`) and its floor (128 slots, `:15086`) and loan guard (never an active
   loan, `:9540-9543`, `slot_give_guard`). The cache keeps what a smaller cache would hold; the
   window's VRAM is expert-cache VRAM - the trade 6 measures (section 6).

After the map: the fresh chunks' map entries are filled (3.1), `ctl[10]` is written, and ONE line
per grow says cells, MiB, the source mix and the milliseconds - the `kvg` grow line's shape
(`generate.cpp:9619-9624`).

### 3.5 Shrink: when, in what eviction order

Triggers:

1. **The giveway trigger**: free VRAM under `SAGUARO_VRAM_GIVEWAY_MIB` means another process took
   the card - the window gives back BEFORE the cache gives to the driver (the window is
   performance-only; the cache's chunks are experts the decode is waiting for), in bounded steps
   (`SAGUARO_VRAM_GIVEWAY_STEP_MIB`'s 256 MiB-a-round precedent, `vram_giveway.hpp:36-40`).
2. **Expert-cache pressure**: the idle-reclaim policy's `cache_short` (the cache holds under 90% of
   its slots, `idle_reclaim.hpp:21-27`) or a rising RAM-tier miss rate: the window hands chunks back
   to the cache (mapped into its VMM range again, `kvg_trim`'s give-back loop's shape,
   `generate.cpp:9640-9665`) and the cache refills its hottest experts.
3. **Another conversation needs the room**: the budget is short for a slot's correctness arrays
   (3.6's priority rule), or a slot is admitted and its fit refuses.
4. **An idle park** (`SAGUARO_ELASTIC_IDLE`): a parked slot's window trims to the floor first - its
   chunks are the cheapest VRAM on the card to give (the conversation is not decoding; its host copy
   is authoritative and complete).

The eviction order, per state, on a quiet card:

1. Quiesce (nothing running on the device, the adaptive tier's swaps landed - `kvg_ensure`'s
   contract) and `device_sync`: a chunk unmapped under a copy faults it (`generate.cpp:9588-9590`).
2. Rank the window's chunks by coldness on the host: one D2H read of `slot_stamp`/`slot_ref`
   (n_slots x 8 B - 64 KiB at the default window), chunks scored by (fewest referenced slots,
   oldest minimum stamp). A chunk's slots are a contiguous run (the arrays lay units out in order,
   `slot_sizing.hpp:27-35`), so coldness is scored per CHUNK and the coldest chunks go first - this
   keeps whole chunks freeable, which positional LRU at slot granularity cannot.
3. Evict before unmap: every slot of a chunk to give is re-pointed (`page_table[slot_block[sl]] =
   -1`, the block goes back to "not resident") by one small kernel over the evicted slots - the
   host copy is authoritative, nothing goes stale, and the next resolve re-stages the block as a
   miss (that re-stage IS the shrink's cost, and it lands on the coldest blocks by construction).
4. `device_sync`, then unmap the chunks (`VmmRange::unmap`, `vmm.hpp:69-70`) and hand them back in
   the reverse of 3.4's source order (cache chunks -> the cache's range; budget chunks -> the
   budget's free list; fresh chunks -> the driver, `vmm_chunk_free`).
5. `ctl[10]` down, one line per shrink (cells, MiB, to whom, the milliseconds).

The floor: never below 20480 cells (3.2), and never below the resolve guard's 1024 slots.

### 3.6 Priority with the batch slots and the prompt reserve (qfn-prompt-reserve)

**Batch slots.** Every slot session keeps its own streamed states and its own window; the windows
of one card draw on that card's ONE budget and ONE give path. The priority rule is correctness
first, performance second, and it is the rule the idle policy already states ("the moving
conversation is never the one that gives way", `idle_reclaim.hpp:8-9`, extended to the window):

- a slot's context-scaled arrays (page table, pooled keys, host copy - the `session_slot_fit` /
  `session_host_fit` chain, `session.cpp:215-293`) are grown BEFORE any window grow on that card,
  and a window grow that cannot get its chunks fails soft;
- an idle park trims a parked slot's window before its correctness arrays (3.5 trigger 4), and a
  budget shortfall for correctness arrays takes window chunks first;
- the give path's existing guards apply unchanged to window gives: the walk-down stays below the
  prompt loan's `top` (`generate.cpp:15131-15134`), never crosses an active loan (`:9540-9543`),
  and every give runs past `slot_give_guard` when SAGUARO_DEBUG_SLOT_GUARD=1 (`:9558-9563`).

**The prompt reserve.** The prompt path's buffers are BORROWED from the cache, not withheld beside
it (`generate.cpp:5382-5388`): the loan is the cache's tail `[first, slots)` and the read's buffers
live in `[first_now, slots)` (PfPart, `generate.cpp:10431-10433`, `:15131-15134`). Without
borrowing - no profile to fill a cache from, or `--no-prefill-borrow` - the buffers take a reserve
instead: `split_pf_mib` = 160 + chunk x 680/1024 + the 96-blob ring (`generate.cpp:5389-5396,
5420-5421`), withheld from the cache sizing by `stage_room` (`:5481-5493`) beside the windows
(96 MiB), the drafter (1000 MiB on the last stage) and the pipe's additions. The window's rules
against all of it:

- the window NEVER maps into the loan region or into a stage's own prompt buffers: its chunks come
  from the budget, fresh VRAM above the floor, or the cache's give - and the give's walk-down is
  the one that stops below the loan (above);
- the window is FROZEN while a prompt chunk is being read on its card (the give path's quiet-card
  rule, `generate.cpp:15073-15074`: "no prompt chunk being read"); a grow waits for the settle
  after the read, a shrink waits for it too (the eviction's re-point kernel must not cross a read
  that stages through the same page table);
- the load-time arithmetic is untouched: the cache sizes itself from free VRAM less the reserve
  (`generate.cpp:7445+`, `expert_cache.cpp:31-72`, the floor rules of `vram_policy.hpp`), and the
  window grows AFTER that, into what the card reports free or what the cache gives - so `split_pf_mib`
  and `--no-prefill-borrow` need no change, and a split's startability gate (the prompt path must
  start, `generate.cpp:5664-5676`) sees the same numbers as today.

## 4. The switch

`SAGUARO_KV_RESIDENT_ELASTIC` - **default off**; `=1` on, `=0`/unset off (the
`SAGUARO_KV_GROW`/`SAGUARO_KV_VRAM_ELASTIC` reading pattern, `generate.cpp:6144`, `layer.cpp:746`).
On requires, and falls back to today's behaviour with one line saying why (the `vmm_reason`
pattern, `vmm.hpp:35-38`):

- `--kv-resident N` with N > 0 (streaming; with N = 0 the whole K/V is in VRAM and `--kv-grow` is
  the machine for it),
- `vmm_available()` on the card (CUDA/HIP, ROCm 6+ / CUDA 10.2+ drivers; not Metal, not Windows
  where the range refuses - `vmm_reason` says which),
- serve mode (the solo session and the `--batch` slot sessions; the CLI single-shot path carves as
  today, the `qsa_set_vram_elastic` scoping rule, `generate.cpp:6160-6165`).

Knobs: `SAGUARO_KV_RESIDENT_ELASTIC_STEP` (cells, default 8192); the giveway band and trigger are
REUSED (`SAGUARO_VRAM_GIVEWAY_MIB` / `_BAND_MIB` / `_STEP_MIB`) so the window, the cache and the
slots hysteresis on one band and cannot chase each other across three lines.  With
`SAGUARO_VRAM_GIVEWAY` off, `gw_lim` keeps the struct's defaults (512 MiB trigger / 512 MiB band /
256 MiB step, `vram_giveway.hpp:34-45` - it is filled from the env only under the switch,
`generate.cpp:15676-15681`), so the window hystereses on those: there is no priority inversion (with
giveway off the cache gives nothing, so the window cannot give before it) and every give is soft with
the host copy authoritative - but the card check should know the window runs on the defaults in that
configuration;
`SAGUARO_KV_RESIDENT_ELASTIC_MAX` (cells, default 0 = no cap past `--max-context`) for a card check
that wants a ceiling. It is distinct from `SAGUARO_KV_VRAM_ELASTIC` (the follow rule for the
context-scaled arrays, on by default, `docs/SETTINGS.md:2288`) and from `--kv-grow` /
`SAGUARO_KV_GROW` (mode 0, one GPU, no `--batch`, `generate.cpp:6144-6152`): this switch governs
the K/V slot window of a STREAMED state, the one array set the follow rule does not cover.

Logging: the load's one line (the window's start cells, the reserved addresses, the engaged-or-fell-
back reason); one line per grow and per shrink (3.4/3.5); the `VramLive` fingerprint carries the
window's bytes so the Monitor's per-card line moves with it (`vram_live.hpp:1-12`).

## 5. Expected gain

Per decode step, per QSA layer, the selection names at most `idx_top_k + idx_block - 1` = 2,051
cells = 513 blocks (`qsa.hpp:127-134`, `kv_stream.cu:100-115` dedups per block). Qwen4-35B-A3B: 40
layers, 10 of them QSA (`geometry.hpp:86-106`); int8 K/V: 4,224 B a block. The window's job is to
hold the named blocks; a named block outside it is a PCIe copy on the decode stream (the copy
kernel runs inside the captured graph, `kv_stream.cu:169-180,241` - not overlapped, and over the
same x16 link the expert fetches use: on the 4-GPU 128K rig the PCIe expert fetches were 20-38% of
a stream's time, `bench/results/2026-11-02-4gpu-4x128k/README.md`).

The link: the 4x T4 rig is PCIe 3.0 x16 a card (`docs/BENCHMARKS.md:27`) - 15.75 GB/s theoretical;
the engine prices an unmeasured link at 12 GB/s (`generate.cpp:9397`) and measures each card's at
load (`probe_pcie_h2d_gbps`, `generate.cpp:2640-2697`). The staging copies are zero-copy READS by
the kernel (host memory pulled over PCIe), which on this class of card run at or below the DMA H2D
figure - the card check measures, the table below assumes 12 GB/s.

Worst case at a context of C cells, window 32,768 (8,192 blocks), selection uniform over the
context (an UPPER bound - the indexer favours recent and high-scoring cells, so the real miss rate
is lower and the counters measure it):

| context | blocks | window covers | misses/layer/step | bytes/step (10 QSA layers, int8) | at 12 GB/s | cells no longer staged per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64K | 16,384 | 50.0% | <= 256 | <= 10.3 MiB | <= 0.90 ms | <= 10,240 |
| 256K | 65,536 | 12.5% | <= 449 | <= 18.1 MiB | <= 1.58 ms | <= 17,960 |
| 1M | 262,144 | 3.1% | <= 497 | <= 20.0 MiB | <= 1.75 ms | <= 19,880 |

Against the token wall: Qwen4 on the T4 rigs decodes at 92 tok/s with drafting on 4x T4
(`docs/MODELS.md`, Qwen4 section) and 97.9 tok/s on 2x T4 (`docs/BENCHMARKS.md`) - ~10.9 ms a token
- so the bound is ~8% / ~15% / ~16% of the token's wall at 64K / 256K / 1M, all of it removable by
a window that covers the selection's reach. The measured anchor for half the job: +5.4% decode at
128K from doubling 32768 -> 65536 (`tune_knobs.py:82-83`), and 22-34% lost to a window fixed below
the context (`tune_knobs.py:164`). What the elastic window adds over the tuner's arm: the grow is
automatic (no knob pick per context), it follows the conversation (a 1M context grows toward 1M as
VRAM allows), and it gives the VRAM back when the cache, the prompt path or another conversation
needs it - the tuner's arm could only trade one for the other at load.

The VRAM a full window costs (int8, 10 QSA layers): 64K -> 660 MiB; 256K -> 2.58 GiB;
1M -> 10.3 GiB. On the 4x T4 split (10 QSA layers over 4 cards, ~2-3 a card): ~165-198 MiB,
~0.64-0.77 GiB, ~2.6-3.1 GiB a card. The first two fit in a T4's unused GBs beside the reserve;
1M does not fit whole, and the design says so: the window grows into what is free and gives back
under pressure - at 1M it settles where the band puts it, which is still far past 32,768.

The trade the card check must price: every GiB the window takes from the cache is a GiB of experts
the CPU computes from RAM (the give path's own words, `generate.cpp:9466-9472`). The `kv_resident_64k`
arm measured the trade net-positive at 128K on one card; whether it stays net-positive on a 4x T4
split, where the links are the bottleneck and the RAM tier is already busy, is section 6's job.

## 6. Test plan for a card check

GPU runs are the manager's; this list is what the card check runs, in order.

**CPU-only first (the implementer, no card):**

1. A pure sizing helper for the window's arithmetic (the `slot_sizing.hpp` / `ee8e3dc89` pattern -
   "the growth sizing is a unit-tested helper"): start/step/floor/chunk counts for every
   (`--kv-resident`, `--max-context`, format) combination, the over-carve's bytes, the giveway
   band's grow/shrink asks. Unit test beside it (`tests/core/`).
2. The `ctl[10]` fallback: a map with `ctl[10] = 0` resolves exactly as `m.n_slots` (the
   `kv_stream` counters' existing test seam); the fill rules for a fresh chunk of the over-carved
   map arrays (-1 / -1 / 0) pinned the way `follow_fill_locked`'s are.
3. `vmm_grow_test`'s give-way order extended with the window as a third customer (beside the slots
   and the follow pools) - the order the chunk sources answer in (3.4).

**On a card (the manager):**

4. Build `saguaro-qfn` with `SAGUARO_BUILD_TESTS=ON`; run the CPU suite (no card needed) green.
5. **Correctness, the streaming contract**: greedy decode A/B, switch off vs on, at 64K and 256K
   contexts held past the window: the SAME tokens (window position moves where blocks live, never
   what they are - the host copy is authoritative, `kv_stream.hpp:16-17`). Then the moving parts:
   a grow mid-decode (admit a second conversation that outgrows the first's window), a shrink under
   the giveway trigger mid-decode, and a park/resume (`SAGUARO_ELASTIC_IDLE=1`, a short `_IDLE_S`):
   identical greedy answers after the resume, the `#1128` parked-conversation rule included.
6. **The counters**: `kv_stream_counters` (misses / lookups / calls, `kv_stream.cu:162-165,330-342`)
   at 64K / 256K / 1M, switch off vs on: misses fall toward zero as the window covers the
   selection; the overflow flag (`ctl[3]`) is NEVER set (the floor holds); the grow/shrink lines
   appear with their cells / MiB / source mix / milliseconds.
7. **The give-backs, one at a time**: (a) the giveway trigger (raise
   `SAGUARO_VRAM_GIVEWAY_MIB` above the card's free, or run a VRAM-taking process): the window
   gives before the cache gives to the driver, and grows back above the band top; (b) cache
   pressure (a cold profile, `--expert-cache` small): `cache_short` trims the window and the cache
   refills its hottest experts; (c) the prompt loan: a long read beside a decode (the beside-stream
   path) freezes the window on that card and no chunk lands in `[first_now, slots)`; (d) an idle
   park: the parked slot's window trims to the floor first and its chunks return to the budget.
   Every give runs past `SAGUARO_DEBUG_SLOT_GUARD=1` with zero guard events.
8. **Speed**: `./saguaro.sh --bench` decode at 64K / 256K / 1M, switch off vs on, solo and
   `--parallel 4` where the rig allows; the 4x T4 numbers beside `docs/BENCHMARKS.md`'s rows.
   Expected: a win at the deep contexts where the counters show misses, flat at shallow ones
   (the window at or past the context changes nothing); the cache's slot count in the log lines
   prices the trade (section 5's last paragraph).
9. **The fallbacks**: a card without VMM (or `SAGUARO_DEBUG` off the driver's entry points): the
   load's one line says ENGAGED or fell back with `vmm_reason`'s words, and the run is byte-identical
   to the switch off; `--kv-resident 0` (mode 0): inert (`--kv-grow`'s machine, not this one);
   `--max-context` at or below the window (mode 0): inert; Windows / HIP / Metal: the gate's line,
   no behaviour change.
10. **The accounting**: the load's `DeviceNote` table carries the reserved addresses and the start
    step's bytes by name; `VramLive`'s per-card line moves with the window; the Monitor
    (`docs/MONITOR.md`) shows the window's share of the card's VRAM.

## 7. Risks and open questions

- **The zero-copy read rate is not the DMA rate.** The 12 GB/s figure is the planner's H2D
  assumption; the staging copies are kernel reads of pinned host memory. If the reads run far
  slower, the miss cost per block is higher and the grow is worth MORE, not less - but the table in
  section 5 would understate it. The counters plus wall time (test 6/8) settle it.
- **One band, three customers.** The window, the slots and the cache all hysteresis on the giveway
  band; a window that grows to the band top and a cache that gives to the band bottom can still
  chase each other across it in principle. The design reuses the band rather than adding one
  (three lines oscillate worse than two); if the card check sees it, the window gets its own
  (narrower, inside) band - an open question for the manager's A/B.
- **Fairness across slots** when one card's budget is short for two growing windows: first-come,
  as the budget is today (all-or-nothing per call, `layer.cpp:1773`). A fairer rule (the shorter
  window grows first) is a policy change the card check can ask for; it is not in this design.
- **The window vs the cache at 1M on a split rig**: the give path's floor (128 slots) and the
  RAM tier's load decide where the window settles; whether a T4 split wants the window to yield to
  the cache below some hold percentage (the `cache_short` 90% rule applied in reverse) is measured
  by test 7b/8, not assumed.
- **Conversation files are unaffected**: the window is runtime state; a saved conversation's host
  copy is complete and authoritative, and a resume re-stages through the resolve (the
  `kv_pool_block_hash` / `kv_host_block_match` verification, `kv_stream.hpp:116-124`, is unchanged).
- **Not taken, kept warm**: growing the DRAFTER's ring (mode 2) with the same machinery - its
  window is sized by the draft width and the ring's restore is a DMA pass (`kv_ring_restore`), a
  different shape; and `--kv-grow` for mode 0 under `--batch` (its gate refuses batch slots today,
  `generate.cpp:6148-6151`) - the ElasticPool work here is the precondition for it.