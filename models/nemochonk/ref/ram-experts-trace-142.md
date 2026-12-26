# nc-ram-experts-142: one step and one prompt read, with experts in RAM (steps 1-2)

Geometry (loader_test.cpp:239-269's nano meta, the published Nano shape): 40 trunk blocks, 28 MoE
blocks, dim 3072, latent 768, expert hidden 4096, 512 experts a MoE block, top-k 10. One routed
expert = up (768x4096) + down (4096x768): MXFP4 1,671,936 B each (3.34 MB a pick), UD-IQ2_XXS
66 B/256 values: 811,008 B each (1.62 MB a pick). Work a pick: 2 x 768 x 4096 = 6.29 M MACs.
Residency: NcExperts (model/nc_experts.hpp:44, model/nc_experts.cpp) - VRAM cache (slot pools),
RAM tier (host copies, first-touch by build()'s single-threaded memcpy, nc_experts.cpp:372-378),
file tier (pread into a per-worker stage, nc_experts.cpp:384-408). P40 figure from the plan:
4,246 of 14,336 experts in RAM (28 MoE x 512), a step ~300 ms, one CPU thread at 100 %.

## One decode step (T=1), one MoE block

1. Host thread: moe_start (model/nc_model.cpp:1832) - moe_front on the card (nc_ops_gpu.cu:919:
   router gate, latent-down, top-k) or on the CPU backend (model/nc_ops_cpu.cpp:264, single
   thread). Waits: the front is synchronous on the host side.
2. nc_model.cpp:1857-1861: note_use + scan ids; any pick not in VRAM -> lane.
3. If overlap (nc_model.hpp:101, default on), nc_model.cpp:1941 spawns ONE lane thread running
   work(); the host thread runs the mixer (GDP/DSA) on the card meanwhile.
4. work() (nc_model.cpp:1867-1935) groups picks by expert, then claims WHOLE EXPERTS:
   pooled (NEMOCHONK_LANE_POOL=1, off by default) via moe_lane_pool.hpp:62 dispatch, else
   nw = min(distinct lane experts, lane_threads()) threads, lane_threads() =
   hardware_concurrency()/2 (nc_model.cpp:1789-1792), no affinity. Each worker: host_rows
   (nc_experts.cpp:384; RAM tier = pointer return, file tier = pread up+down into its stage),
   then for groups of <= 8 picks: act_quant + lane::up (all 4096 rows), act_quant + lane::down
   (all 768 rows), into the pick's slot. MXFP4 rows run AVX-512/2/1 tiers (moe/moe_cpu_lane.cpp:142-164);
   every Q8_K-activation type (Q2_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, ...) runs the SCALAR core
   qrow_dot (moe/moe_cpu_lane.cpp:182-191) - no vector kernel exists for them in the lane.
5. moe_finish (nc_model.cpp:2016): joins the lane thread, then the card's VRAM experts
   (ops::moe_experts) and moe_back (shared expert + weighted sum), single-threaded launches on
   the host side. The next block's moe_start waits for this join.

Per step: <= 10 picks a MoE block, 28 blocks. With ~30 % of picks in RAM and ~30 % on the file
tier (P40's 4,246 RAM of 14,336, the rest split VRAM/file), ~6 lane picks a block, ~168 a step:
~560 MB of expert bytes (MXFP4) / ~272 MB (IQ2_XXS) from RAM or disk, ~1.06 G MACs. At 300 ms
that is ~1.9 GB/s and ~3.5 G MAC/s - the rate of ONE scalar qrow_dot core, not of a DRAM
bandwidth limit. The lane's parallelism is capped by the distinct-expert count: with few lane
picks (hot layers, most picks in VRAM) only that many workers run, and each worker does a whole
expert's 8,164 rows before the barrier at moe_finish - the "one thread at 100 %" the P40 run
showed. No work is pinned to the socket that first-touched the RAM tier's pages.

## One prompt read

prefill/prefill_logits (nc_model.cpp:2447, 2486) cut the prompt into passes of max_chunk
(nc_model.hpp:71). Each pass is pass() (nc_model.cpp:2076): embedding, then per block
moe_start / mixer / moe_finish as above, with T = the chunk. For T >= 64 (kStreamMinRows,
nc_model.cpp:1776) with a cacheable layer and distinct misses <= stream_cap, the misses stream
to the card instead of the lane: stream_in (nc_model.cpp:1945-2014) spawns ONE thread that, per
pinned-ring half (4 experts), host_rows -> memcpy to pinned -> h2d_async, stream_sync every two
halves, then uploads the pointer table; moe_finish joins it and runs the card experts.
Below 64 tokens (and past the stream cap) the read takes the same lane path as a step, with
up to 8 picks grouped per expert call. So a long read is PCIe-copy-bound through one thread,
not lane-bound; a short read is lane-bound exactly like a step.

## QFN comparison (engines/qfn, the reference)

- CPU lane dispatch: engines/qfn/src/core/expert_source.cpp:5418-5529 - one job per distinct
  expert, the activation quantised ONCE and shared by the batch (pool.hpp:48-55), jobs into a
  persistent pool, run() / run_split() (pool.hpp:5527-5529: "rows of every expert across all
  threads (bitwise the same as run)"). NemoChonk quantises per pick per worker and claims whole
  experts; row-splitting is the missing piece.
- Thread pool: engines/qfn/include/saguaro_qfn/kernels/cpu/pool.hpp - persistent workers,
  kSpinBeforeSleep 20 ms (pool.hpp:299), epoch-tagged claims (issue #29, pool.hpp:19-27) so a
  late sleeper cannot join the wrong batch. moe_lane_pool.hpp:42-131 already ports the epoch
  shape (spin 2 ms, epoch-guarded task read); it is off by default.
- Worker count: engines/qfn/include/saguaro_qfn/kernels/cpu/pool_plan.hpp - physical cores of
  the host's socket minus the host's, cap 32, reserve 1 on big CPUs, quota-aware; never
  "half the logical processors". NemoChonk's hardware_concurrency()/2 is the placeholder.
- Staging: engines/qfn/src/core/expert_source.cpp (FileExpertSource, pread_full,
  nc_experts.cpp:55-65's port) and a pinned ring on a copy stream for the read upload -
  stream_in above ports that shape, one copy thread, sync per two halves.
- NUMA: engines/qfn/src/core/numa_place.cpp, park_numa.cpp - workers bound to the node of
  the card / memory they serve. NemoChonk's lane_plan (model/nc_place.hpp:567-585, one group
  per NUMA node, cpus-1 threads) is computed but never consumed: run_main.cpp never sets
  NcPlaceOpts::cpus_per_node, and moe_start never reads place_.lane or binds a worker.

## What step 3 builds (port, not invention)

Row-split the lane's expert work over the worker set - QFN's run_split: claim
(expert, pick-group, row-chunk) for the up, barrier, then for the down, instead of claiming
whole experts. Rows are independent and each row's accumulation is in block order, so the
numbers are bit-identical (lane::up_tier/down_tier already take r0/r1,
moe_cpu_lane.hpp:42-45; windows already checked in tests/moe_cpu_lane_test.cpp:188-229).
Behind NEMOCHONK_LANE_SPLIT (off until a card measures it, ref/RULES.md:7), one log line at
first use. The RAM tier's first-touch, NUMA binding and vector IQ rows stay for step 5.
