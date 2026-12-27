# A mixture-of-experts model's experts on the shared model host

One way to keep experts in a card's memory, in RAM and on the drive, for every family. The rules (who lives where) were
already in `runtime/experts` (`residency.hpp`); this adds the bytes behind them. The design is QFN's; below each part is
where it comes from. E = `engines/qfn/src/core/expert_source.cpp`, lines as of this commit.

## What a family fills in

1. `ExpertLayout` (`source.hpp`): the files, the number of experts, and per layer the parts of one expert (gate, up,
   down, ...) as file, offset, stride and bytes. In memory an expert is its parts back to back, each at a multiple of
   `align`. That covers an experts.bin (one part), a GGUF read in place (three) and packs with one stride per layer.
   The family reads these numbers from its headers through `runtime/artifact`; tensor types stay the family's business.
2. Its kernels: the card kernel that takes a slot's address, and the CPU kernel that computes rows [r0, r1) of one expert.
3. A `Mover` (`residency.hpp`): how an expert is copied into a slot of the card's cache.
4. An event for a queued copy, as a number (`CopyToken`) and "has it landed" (`CopyDone`).

## What is shared

| Part | Where | From QFN | State |
|---|---|---|---|
| Slots in VRAM: placement, swaps, give-way, take-back, usage profile | `residency.hpp` | generate.cpp, see the header | was there |
| RAM store: hottest first, one arena a NUMA node, pinned front part, coldest given back first | `ram_store.hpp` | E:3798 `pin_cache_complement`, E:3370 `relieve_ram_floor`, E:3740 `take_back_worker`, E:4774 `install_resident` | built |
| No byte given back or overwritten under a reader | `reader_fence.hpp` | moved, the engine uses this one | moved |
| Drive: direct reads, a cache of fixed size, reads ahead that never go before a request | `file_tier.hpp` | E:1869 `claim_stage`, E:2260 `prefetch_begin`, E:2326 `wait_landed`, E:2475 `open_direct`, E:5089 `set_ssd_expert_cache` | built |
| Many ranges as one queue on the drive | `direct_read.hpp` | moved, `read_direct` calls it | moved |
| Both behind one interface | `source.hpp`, `tiered_source.hpp` | `ExpertSource` in the engine's `expert_source.hpp` | built |
| Copies ahead of use while decoding | `upload_ring.hpp` `UploadRing` | E:7242 `ForesightSwap::request_locked`, E:7162 `take` | bookkeeping built |
| A whole layer streamed for a prompt read | `upload_ring.hpp` `StreamRing` + `copy_many` | `prefill.cpp:614` `Stager`, E:3204 `copy_blobs` | bookkeeping built |
| CPU lane: who computes what | `cpu_lane.hpp` `plan_layer` | E:5367 `expert_pool_dispatch_multi` | built |
| CPU lane: rows per thread and NUMA node | `cpu_lane.hpp` `RowSplit`, `work_queue.hpp` | `kernels/cpu/pool.cpp:1129`, `:1087` `claim_slice` | built |
| How many misses the card reads itself | `pcie_model.hpp` | moved | moved |
| How much RAM the tier may take | `ram_budget.hpp`, `tier_need.hpp` | moved (`tier_room`, `clamp_resident_budget`) | moved, built |
| RAM store as the broker's step 5 | `ram_evictable.hpp` | `program/evict_experts.hpp` | built |

## Where it differs from QFN, and why

- **A `Batch` holds its experts until it is released.** QFN's file-tier pointers stay valid for "the next one or two
  layers" and are then reused. Here a slow reader is safe by construction, and a copy to a card carries its Batch until
  it has landed.
- **The drive's cache is one block of a fixed number of slots.** QFN's stage buffers grow on demand and its page cache is
  bounded by dropping pages. A fixed block is a number the memory plan can book. Asking for more experts at once than
  there are slots is refused by name.
- **Every place in the RAM store is whole pages** (at most 4 KiB lost an expert, 16 KiB on a Mac). QFN packs without gaps
  and then cannot give back pages two experts share.
- **The upload ring's slots serve all layers of a card**, QFN has some for each layer. Which is better is not measured.
- **Reads ahead fill at most a quarter of the cache.** QFN bounds them by age. The quarter is a guess, not measured.
- Not brought over: the zero-copy read of a mapped GGUF (`zc_roles`), the page-cache gate (`gate_capacity`), pinning in
  steps beside a full page cache (#1250), undoing the pin of the front part to give more back, Windows' locked pages.

## Memory

Every host byte goes through `HostMem`; `OsHostMem` notes it in the `mem::Ledger`: the RAM store under `experts`, the
drive's cache under `pinned_staging`, pinned and pageable apart, pages given back taken off at once.

Before the load, `tier_need()` says what will be taken, and the family writes it into its `Placement`:

- `expert_file_bytes` (the drive's read cache) and `DevicePlace::work_bytes` (the upload ring) are in the plan's must.
- `expert_ram_bytes` (the RAM store) is an "at most". The plan grants what is left after the conversations' K/V and room
  to park them all, and the host hands the grant to the family as `ModelConfig::expert_ram_bytes` (-1: nothing asked).
- `--plan`, its JSON and the load's lines show both; a family that sets neither gets the plan it had.

A family without the host's grant uses `expert_ram_budget()`. The store gives way through `RamEvictable`.

The grant is a share of the machine's RAM; what is free at the load may be less. `Model::BindInput::ram` (`mem::HostBook`,
null from callers without one) carries the host's `Ledger`, the RAM free now (within the cgroup, less the planner's
reserve) and what the conversations were promised and do not hold yet. A family gives the first two to `OsHostMem` and
loads `expert_ram_budget(grant, book.expert_room(), 0, 0, need)`. Free RAM is read on Linux only; elsewhere the grant alone holds.

After a give-way the family calls `RamRefill`: `giving()` before the give, `quiet(held, book.expert_room())` at the host's
quiet point. It reads in again on its own thread, 10 s after the last give, 4 GiB every 10 s, never past the load's size.

## Threads and order

- `find`/`begin` take no lock a give-way holds while it waits. A give-way hides experts first, waits for the readers
  that came before, then gives the pages back. When a reader takes longer than `quiet_ms` its pages wait: the next give-way
  frees them first, and a `take_back` before that serves the experts again without a read (QFN's fix a2cbe24f10).
- A copy that has landed must not hold off a give-way: give `RamEvictable` a `settle` that calls `UploadRing::settle`.
- `give_way`, `take_back` and `replace` may run beside each other and beside readers. `take_back` and a `replace`
  without `src` read the drive: never on the step's thread. An expert a swap is bringing in is left alone by a
  `take_back` until the swap ends.
- A store has a fence of its own; `global()` is the QFN engine's. Marks on either never touch the other.
- `stop()` ends waits and queued reads; a Batch already handed out stays good. Release every Batch, the ones in an
  UploadRing too, before the source is destroyed.
- One step: `plan_layer`, then the card's hits, then `StreamRing`/staging copies for `upload`, `begin` for `cpu`, the
  CPU rows of each expert as `wait_some` reports it, `UploadRing::request` for the next layer's guesses, `step_done`.

## Order of use

1. A family that has its experts in RAM only: `TieredSource` with a budget for all of them, `plan_layer`, `RowSplit`.
2. Then the drive: a smaller budget; nothing else changes for the family.
3. Then the upload ring, behind a switch, measured against the CPU lane alone.
4. NemoChonk is the first user (`SAGUARO_NC_EXPERT_TIER=1`, off): its RAM copies and file reads are this store, its
   kernels, lane and streaming are as they were. Its own copies go when a card run shows no loss. QFN moves last.
