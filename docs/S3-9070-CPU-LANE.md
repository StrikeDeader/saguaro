# S3: the RX 9070 XT's CPU lane - what each lever is worth, from the survey numbers

`ref/SURVEY-single-card-20261203.md` measured mortar (RX 9070 XT 16 GB, PCIe 5.0 x16, Ryzen 7 9800X3D 8C/16T,
91 GB RAM, AVX-512 in use): QFN 42.5 tok/s, GLM 19.4, both limited by the CPU lane - all 8 physical cores busy
computing the experts that are not in VRAM while the card waits. This page turns those numbers into an estimate
per lever, before the code behind the switches. Every figure here is arithmetic on the survey plus the engine's
own constants; nothing was measured on the card (no GPU in this worktree). The card A/Bs are the manager's list
in `REPORT-s3-9070-cpu-lane.md`.

## The shapes the numbers sit on

| quantity | QFN (UD-Q4) | GLM (Maya-S-v2) |
|---|---|---|
| token time at solo | 1000/42.5 = **23.5 ms** | 1000/19.4 = **51.5 ms** (GLM's own counter says 49) |
| routed experts a token | 48 layers x 10 = **480** | 45 MoE layers x 8 = 360, of which **78 on the CPU lane** |
| one expert blob | Q2_0 `BLOB` = 1,382,400 B; a UD-Q4 (Q4_K_XL) native blob ~2.8 MB (3 x 2560 x 640 weights at ~4.5 bpw) | ~7.5 MB (the lane's own comment: "Maya-S24's 7.5 MB experts") |
| CPU-lane bytes a token | (1-h) x 480 x 2.8 MB ~ **0.73 GB at h=0.46** | 78 x 7.5 MB = **0.585 GB** |
| CPU-lane time a token | ~18 ms at ~40 GB/s (the pool's measured DRAM rate) | **19.5 ms** (GLM's counter) - the same 30 GB/s a busy 8-core lane really gets |
| PCIe 5.0 x16 | ~55 GB/s effective (63 raw) | same |

The two rates that matter are **~40 GB/s of the CPU pool** (8 cores, DRAM- and compute-bound; the survey's
"9.4 / 16 busy threads" and 23 % VRAM bandwidth say the lane, not the card, is the wall) and **~55 GB/s of the
link**. A byte moved over the link costs the CPU lane nothing it spends computing; a byte the lane reads costs
both. That asymmetry is levers (a) and (b); (c) buys more resident bytes per GiB; (d) reads one blob for two rows.

## (a) Residency: fewer misses

The pool's cost is linear in the miss rate: `CPU ms = (1-h) x 480 x blob / 40 GB/s` for QFN. The profile's
hit curve (the engine's own measurements): 8 slots a layer -> h ~ 0.21, 64 a layer -> h ~ 0.70
(`expert_cache.hpp`, `Memory/cache_allocation.py`), 4,105 slots ten-fold leave-one-out -> 0.6447.

On 16 GB the cache is what is left after weights, the session's K/V at `--max-context`, the prompt-path
reservation, the draft head and the reserve. Each **1 GiB freed goes to 354 UD-Q4 slots (776 Q2_0) = ~7.4
slots a layer**, worth **dh ~ +0.05 to +0.08** on the curve's slope between 8 and 64 a layer: 24-38 fewer
CPU-lane experts a token, **~1.7-2.7 ms of lane time, ~+3.5 to +5.5 tok/s at 42.5** (the slope flattens as h
climbs, so take the low end twice).
Where the GiB can come from, per the survey's question:

* **K/V at short contexts**: the session carves its context state for `--max-context` at the load; a 16 GB
  card serving 16K reads pays for a 1M-context reservation it never touches. `--kv q4_0` and the elastic
  paths already price this; the new `SAGUARO_QFN_RESIDENCY=1` / `SAGUARO_GLM_RESIDENCY=1` lines (this plan)
  say what the reservation costs **in expert slots**, so the operator can see the trade at the load.
* **scratch / staging**: the prompt-path reservation is priced by a 0.1.39 rule that over-prices
  (~16 GiB at 24576 against ~2.4 GiB really allocated; `SAGUARO_OWNED_PRICE=exact` exists); on a 16 GB card
  every over-priced GiB is ~350 cold experts not resident.
* **slot granularity**: a native pack's blobs differ per layer; uniform `max_blob` slots waste the slack.
  The sized-slot path (`open_sized`, `--expert-cache-per-layer`) already recovers it; the residency line
  names the slot count so the recovery is visible.

GLM: the same arithmetic with 7.5 MB blobs - 1 GiB freed = ~143 slots; the lane's 78 misses a token fall
~1 per +140 slots of the right experts, ~0.4 ms a token, ~+0.15 tok/s per GiB. GLM's lane is a smaller share
of a slower token, so (a) is worth less there than on QFN; (b) is worth more.

## (b) The CPU / PCIe split: stream more

Per expert (UD-Q4 blob): CPU lane ~69 us (2.8 MB at 40 GB/s, and the cores are the scarce resource);
over the link ~50 us of copy (2.8 MB at 55 GB/s) plus a GPU compute the card does for free (4.9 M MACs is
~0.25 us of RDNA4) and a staging slot. The copy engine reads DRAM beside the GPU's own work - the survey's
"94 % busy" is stall-inclusive (amdgpu counts time stalled on host memory), so the card has room.

QFN already times both sides per layer and plans the split (`SAGUARO_PCIE_BALANCE`, `PcieModel`: the pool's
`a + c n_c + d n_p` and the GPU's `g0 + g n_p`, minimizing `max(GPU, CPU)`), measured on an RTX 5090 +
9950X3D where the pool was DRAM-bound (`d ~ c`: few move). On the 9800X3D the pool is **compute-bound**
(8 cores full, VRAM bandwidth 23 %): there `d ~ 0` and the model should move most misses to the link.
The estimate: moving m of ~260 misses a token costs m x 50 us of link (m = 130 -> 6.5 ms, inside the token)
and frees m x 69 us of lane - **~9 ms a token, ~+4 to +5 tok/s**, if the fits see both sides. The plan's
"check the plan's inputs on this card" is exactly this: the new `SAGUARO_PCIE_BALANCE` INFO line prints the
fitted `a c d p0 g0 g` and the ready state, so the mortar log says whether the model saw `d ~ 0` and streamed.
GLM times both sides at the load (`lane_plan`, "an expert %.3f ms on the CPU vs %.3f ms over PCIe") and
retimes the CPU side in decode (`lane_retime`); its INFO line (this plan) reports the plan table and the
lane's experts/ms per token, so the 78/19.5 counter is visible in the server log too.

## (c) Mixed-precision residency: cold experts smaller on the card

The yardstick is `docs/QUANT-PLAN.md`: the public 3.5 -> 3.0-bit step costs ~0.07 KL, and the shipped quants
target KL <= 0.05 against the reference. A cold expert is cold because the profile says it is routed rarely,
so its KL weight is small: downgrading the **coldest** slice of the resident set spends far less KL per byte
freed than downgrading the model.

Estimate for QFN on 16 GB: hold the coldest ~30 % of the resident experts at ~3 bpw instead of ~4.5:
frees ~0.30 x (1 - 3.06/4.5) ~ 9.6 % of the cache bytes -> ~+10 % slots -> **dh ~ +0.01-0.015 -> ~0.5-0.8 ms
a token, ~+1 to +1.5 tok/s**, for a KL cost well under 0.01 (30 % of residents, each at the bottom of the
routing table, at a 0.07-KL full-model step scaled by their routing share). Modest - it is a lever for the
last GiB, not the first. The code behind `SAGUARO_QFN_COLD_QUANT` / `SAGUARO_GLM_COLD_QUANT` plans the split
and its KL bound (the planner is CPU-tested); the GPU kernels for the second quant are card work (the
sized-slot arena already holds blobs of different sizes, so the storage side exists).

## (d) Multi-token rows for a 2+-row step

The lane's cost per expert blob read is ~1.0 for one token and ~1.33 for two (GLM's own measurement:
IQ3_S/IQ4_XS 2 / 4 / 8 tokens cost 1.33x / 1.74x / 3.5x one, 40 threads of a Xeon 6152; QFN's multi kernels
are the same shape, MAXT=8). A step with 2 rows (an MTP draft and its verify, `--batch-mtp`) routes both
rows' experts; an expert both rows route is read ONCE for both.

Estimate: with 2 rows and an expert-overlap of o (the two rows are adjacent positions - the same hot experts
dominate), the saving is on the SHARED experts only: at o = 0.4, 40 % of the blob reads cost 1.33 instead of
2.0 -> **-13 % lane bytes: ~-2.5 ms on GLM's 19.5 (~+1.0 tok/s)**. QFN's verify windows already take the multi dispatch (~1.5 tokens per distinct
expert today); the counters added by this plan say how often, on this card, with drafting on. GLM's window
lane already merges rows (`win_cpu_merged`); the MTP layer itself is excluded from the CPU lane today
(`fast_cpu_lane_setup` skips `Ly.mtp`) - `SAGUARO_GLM_MTP_LANE=1` lets the draft layer's experts take the
lane's multi rows too, default off until the card A/B says which way is faster.

## What each lever is worth on mortar, ranked

| lever | QFN 42.5 tok/s | GLM 19.4 tok/s | switch |
|---|---|---|---|
| (a) residency: 1 GiB freed -> slots | +3.5 to +5.5 tok/s per GiB (first GiB) | +0.15 tok/s per GiB | `SAGUARO_QFN_RESIDENCY` / `SAGUARO_GLM_RESIDENCY` (report), existing sizing knobs |
| (b) stream more over PCIe 5.0 | +4 to +5 tok/s (half the misses) | +1 to +2 tok/s (lane 19.5 -> ~15 ms) | `SAGUARO_PCIE_BALANCE` (exists) + INFO; GLM `lane_plan` (exists) + INFO |
| (c) cold experts at a smaller quant | +1 to +1.5 tok/s | +0.3 tok/s | `SAGUARO_QFN_COLD_QUANT` / `SAGUARO_GLM_COLD_QUANT` (new, off) |
| (d) multi-token rows, 2-row steps | up to +1 tok/s (drafting on; windows already merged) | +1 tok/s | counters new; GLM `SAGUARO_GLM_MTP_LANE` (new, off) |

Assumptions stated where they bite: the 40 GB/s pool rate is the Q2_0 kernel's measured DRAM rate (the
UD-Q4 native kernel's rate on a 9800X3D is not measured here); the h-vs-slots slope is interpolated between
the engine's two measured points; the KL numbers are QUANT-PLAN's published steps, not measured on these
quants; the overlap o for (d) is assumed 0.4, not measured. Every card A/B in the report tests one line here.
