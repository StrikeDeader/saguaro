# nc-read-ram-142: reading a prompt with experts in RAM - steps 1-2

Geometry (models/nemochonk/ref/ram-experts-trace-142.md:3-6, the published Nano shape): 40 trunk
blocks, 28 MoE blocks, dim 3072, latent 768, expert hidden 4096, 512 experts a MoE block, top-k 10.
One routed expert = up (768x4096) + down (4096x768): MXFP4 1,671,936 B a half (3.34 MB a pick),
UD-IQ2_XXS 811,008 B a half (1.62 MB a pick). Work a pick: 2 x 768 x 4096 = 6.29 M MACs.
P40 figure (ref/FOLLOWUPS-141.md:145): 4,246 of 14,336 experts in RAM, a 1,941-token read ~364 s,
312 ms a step with the speed switches on, one CPU thread at 100 %.

## 1. Per chunk: which expert bytes cross PCIe, how often again, what waits for what

### The chunk

- A read is cut into passes of `opt_.max_chunk`, default 512 (nc_model.hpp:63-71, `read_pass_env`,
  512..2048), and `read_pass()` (nc_model.cpp:2542-2551) returns `moe::kPickRows` = 512
  (moe/moe_act.hpp:30) whenever any MoE layer is not fully resident with a ready grouped read -
  i.e. on the P40, always. So a read is 512-token passes however `NEMOCHONK_READ_PASS` is set.
- Each pass is `pass()` (nc_model.cpp:2181): per block, `moe_start` (2282-2286), the mixer
  (GDP / DSA, 2293-2300), then `moe_finish` (next block's start cannot precede the join, 2123).

### Which bytes cross PCIe

- `moe_start` (nc_model.cpp:1854) runs the front on the card (moe_front, 1872), downloads the picks
  (`j.ids`, T x k), then `note_use` (1880) and decides: any pick not in VRAM -> `stream_in`
  (1884) if `T >= kStreamMinRows` (64, nc_model.cpp:1777) and the layer is cacheable.
- `stream_in` (nc_model.cpp:2050) dedupes the chunk's picks per layer (`seen`, 2052-2060) and
  streams each distinct non-resident expert once: `host_rows` (RAM tier = a pointer return,
  file tier = a `pread` into a per-thread stage, nc_experts.cpp:384-408) -> `memcpy` into a pinned
  ring slot (2104-2105) -> `h2d_async` on a copy stream (2107). The stage buffer is two turns
  (`ss.turn`, 2065, 2081); the pinned ring is 8 slots, two halves of 4 (kStreamPinSlots,
  nc_place.hpp:1083, nc_model.cpp:1778).
- The cap is the whole story: `stream_cap` defaults to `kStreamCap` = 64 distinct misses a layer
  (nc_place.hpp:1082; options_of sets it at nc_model.cpp:2913; `give_way` widens a per-card cap
  only up to 64, nc_model.cpp:2962, 2970). `stream_in` returns false when `order.size() > cap`
  (2062) - all-or-nothing: no expert streams, the whole layer falls to the CPU lane
  (nc_model.cpp:1885-2047), and PCIe carries 0 expert bytes for that layer.

### How often the same expert crosses again

- Across layers: never - an expert belongs to one MoE block (`B.expert_li`, nc_model.cpp:1879);
  a copy for layer li is never used by layer lj.
- Across chunks of the same layer: every chunk. The stage buffer is reused (`ss.turn` alternates
  two buffers, nc_model.cpp:2065) and nothing is promoted: the VRAM pool is refilled only at a
  quiet point, `quiet()` -> `refill()` (nc_model.cpp:2930-2935, nc_experts.cpp:423-460,
  bounded at 64 swaps a call). A 512-token chunk makes 5,120 picks over 512 experts; even at
  uniform routing the expected distinct count is 512 x (1 - e^-10) ~ 512, so every non-resident
  expert is already picked in chunk 1 - and is copied (or lane-computed) again, identically,
  in chunk 2, 3, ... The chunk size barely changes this: distinct saturates by ~150 tokens
  (T=64: ~366 of 512; T=200: ~509). A bigger chunk amortises a fixed per-layer expert load over
  more tokens, but NC's cap means the load is not a PCIe load at all (below).
- Within a chunk: once (the `seen` dedupe, 2052-2060; the lane groups by expert too, 1893-1900).

### What waits for what

- The stream thread (nc_model.cpp:2089) is the only copy thread: `host_rows` -> `memcpy` ->
  `h2d_async` serialised per expert. It syncs the copy stream only every two halves
  (2097: `q0 >= 2 * half`), then a final `stream_sync` (2112) and a *synchronous* `h2d` of the
  pointer table (2113). The host thread runs the layer's mixer while the thread copies
  (overlap, nc_model.hpp:101), but `moe_finish` joins the thread (2123) *before*
  `moe_experts` (2155) and `moe_back` - so copies never overlap the layer's own expert compute,
  nor the next layer's anything. No issuer runs ahead: the next layer's picks are not known
  until this layer's MoE output exists, and `stream_in` only streams routed misses.
- The lane arm (when streaming fails) spawns its own thread (2046) over the same mixer, but
  `moe_finish` joins it before `moe_put_slots` (2159) / `moe_experts` (2161).

### Should vs takes

- PCIe floor if every non-resident expert streamed once per chunk: with ~30 % non-resident
  (P40: 4,246 RAM + file share of 14,336), ~150 experts a layer x 28 layers x 1.62 MB
  (IQ2_XXS) = ~6.8 GB per 512-token chunk, i.e. ~0.57 s a chunk at 12 GB/s - ~2.3 s for
  2,000 tokens, with compute overlapped. (MXFP4: 4.7 GB a chunk, ~0.39 s.)
- Takes: 364 s for 1,941 tokens (FOLLOWUPS-141.md:145), ~91 s a chunk - ~160x the PCIe floor.
  The gap is not the bus: on the P40 the cap (64) is below the distinct-miss count (~150-500)
  for essentially every MoE layer, so `stream_in` returns false and the read is CPU-lane work:
  5,120 picks x 28 layers x 6.29 M MACs = 9.0e11 MACs a chunk, at ~1e10 MAC/s scalar
  (the lane's Q8_K-activation types run the scalar `qrow_dot`, moe/moe_cpu_lane.cpp:182-191,
  per ram-experts-trace-142.md:27-28) - the observed ~91 s. PCIe is idle; the single lane
  thread is the wall. (When a layer *is* nearly fully resident and streams, the copy is
  single-threaded `memcpy` + issue with a sync every 8 experts - the bus is not saturated
  there either, but that case is rare at 30 % RAM residency.)

## 2. How QFN does the same (the reference)

- **Stream everything non-resident, ahead of routing.** At `T >= kStreamAllMinDefault` = 1024
  (prefill.cpp:231, 4082) every non-resident expert of every layer streams in a fixed
  (layer, expert) order, `seq` (prefill.cpp:4122-4176) - not only routed ones - so the copy
  engine does not wait for routing.
- **A deep ring and a separate issuer thread.** Ring 384 slots pinned (1024 fused,
  prefill.cpp:280-377, byte-budgeted at `Q2_0_BLOB` per slot, 329-357); a threaded issuer
  (`SAGUARO_PREFILL_ISSUER`, prefill.cpp:4205-4252) issues `seq` ahead of the consumer,
  throttled only by `a_consumed + ring` (4230), while the consumer thread runs attention and
  MoE. A `Stager` thread set host-copies unpinned blobs into pinned buffers (prefill.cpp:614,
  4176, 4194).
- **Chunk size.** Auto scan, up to 8,192 tokens; the attention and MoE halves share scratch
  buffers so a chunk can grow ("every expert is streamed once per chunk, so a bigger chunk
  streams fewer bytes per token", prefill.cpp:1339-1343).
- **CPU's share.** Below `stream_all_min`, staged chunks hand the decode CPU pool a measured
  share of the non-resident experts (`SAGUARO_PREFILL_CPU_SHARE`, on by default for CUDA /
  single-GPU, prefill.cpp:238-267, 4091, 5097-5178) - the GPU streams the rest. The CPU
  computes on a thread while the host streams and runs the GPU's experts (5350).
- NC ports the shape partially: the two-turn stage + pinned ring + copy thread beside the
  mixer (nc_model.cpp:115-130, 2087-2117) is QFN's staged walk, but with a routed-only list,
  an 8-slot ring, a 64-expert cap, and a join before expert compute. The missing pieces, in
  QFN order: stream-all (so copies run ahead), the issuer thread, and the CPU share for the
  overflow. Step 3 builds the overflow part - the only one that removes the cap cliff without
  booking a QFN-size ring in VRAM.
