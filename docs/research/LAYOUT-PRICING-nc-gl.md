# LAYOUT-PRICING-nc-gl - what each multi-card layout can give NemoChonk and Glimmer

PLAN-layout-pricing-141 (1.4.1; docs only, no code, no build, no card). Base saguaro/q1-rc2c.
Priced from this tree's code; every constant is sourced in section 0, guesses are marked (g).
Time model: t_step = bytes_read / bandwidth + launches x 2 us + messages x latency (section 4).
Formula units: section 4 shows the model runs ~1.4x under today's measured 4x T4 rate; multiply
absolute steps by ~1.4 to land on it, and trust the layout RATIOS only if that gap is layout-independent
(it is not known to be - card re-profile #1, section 5).

## 0. Constants

| constant | value | source |
|---|---|---|
| NC reads/step, 1 chat, experts resident | dense 3.74 + head 0.86 + experts 0.94 = 5.54 GB | ref/NEXT-nc-speed.md:4; bytes ref/gguf-headers-nemochonk.md:17 (experts 47.92 GB / 28 layers / 512 = 3.34 MB one, top-10 of 512: tools/nemochonk/geometry.py:183-185) |
| NC 2-chat experts | ~1.87 GB (~19.6 distinct/layer of 20 picks; estimate) | birthday estimate over 512 experts |
| NC dense rate, T4 | ~210 GB/s (mm_q8_multi 17.7 ms/step) | ref/NEXT-nc-speed.md:9 |
| NC expert GEMV rate, T4 | 131-148 GB/s, use 140 | ref/UPSTREAM-nemochonk.md:57-58 (c85644154) |
| launch cost | ~2 us, "and more whatever it does" | docs/INKLING2.md:269-270 |
| NC launches/step | 1603 (profile p5); cards serial over the split | ref/NEXT-nc-speed.md:3 |
| GL launches/step | ~1190 (39x23 + 13x22 + ~3); every entry device-sync'd on the null stream | ref/UPSTREAM-glimmer.md:63-69 |
| GL reads/step | 15.69 GB Q4_K (dense: every weight read every token); KV 4160 B/token x 13 global layers + 82 MB local rings | docs/models/glimmer.md:17-19,37,50-54 |
| GL geometry | E 6656, FFN 19968, 32 Q / 2 KV heads of 128, vocab 202048, 52 layers | models/glimmer/tests/glm_tp_split_test.cpp:35-36; tools/glimmer/test_loader.py:25,258 |
| T4 links | 12 GB/s P2P inside pairs 0-1 / 2-3; QPI 6 GB/s across, no P2P | ref/TOPOLOGY.md:19-23 |
| T4 power | self-limit ~70 W (bursts ~100 W) | ref/TOPOLOGY.md:5; docs/DIVERGENCE.md:13-16 |
| P40 / 9070 XT bandwidth | 347 GB/s / 644 GB/s (spec; family kernels unmeasured there) | src/ik2/ik2_pascal.cu:3; ref/UPSTREAM-nemochonk.md:255 |
| message latency | P2P small copy 5-10 us (g); host bounce 20-40 us (g); TP4 collective 40 us (g) | GUESS - no in-tree figure; card measurement #2 (section 5) |
| NC handoff bytes | T x S x E x 4 = 36.9 KB at T=1 (E 3072, S 3) | models/nemochonk/model/nc_model.cpp:1944-1945,284-285 |
| NC TP reduce bytes | T x E x 4 = 12.3 KB per member push; MoE output d2d to members | models/nemochonk/model/nc_model.cpp:1903-1916,1981,2042,2012-2014 |
| NC EP per MoE layer | ids 40 B + latent 3.1 KB to far, slots 30.7 KB back (T=1) | models/nemochonk/model/nc_ops_gpu.cu:761-770 |
| NC pair split per block | ~58 KB, ~4 peer copies (input groups + far rows back) | models/nemochonk/model/nc_split.hpp:52-86; group sizes price() models/nemochonk/model/nc_place.hpp:258-294 |
| anchors | NC 22.1 tok/s (4x T4, MXFP4) = 45.25 ms/step; 19.9 at b60298c6b; DS4's EP 12 -> 23 tok/s | PLAN-layout-pricing-141.md:6; ref/NEXT-nc-speed.md:2; models/nemochonk/model/nc_ep.hpp:3 |

Layouts in code: NC single / layer_split / tp / tp_stages (models/nemochonk/model/nc_place.hpp:46,793-828), pair split
(models/nemochonk/model/nc_split.hpp), EP in a P2P pair (models/nemochonk/model/nc_experts.hpp:56-61, on-device by default models/nemochonk/model/nc_model.cpp:2073-2081,
only while every expert fits VRAM), CPU lane for RAM/file experts (models/nemochonk/model/nc_model.cpp:1654-1856);
GL single / layer_split / tp / tp_stages + CPU slice (models/glimmer/glm_place.hpp:55,238-258). NC TP over a
non-P2P group is refused by name (models/nemochonk/model/nc_place.hpp:601-610) - section 3 prices it anyway.

## 1. NemoChonk per layout (MXFP4, experts resident; 1 chat / 2 chats batched)

2 chats: same launches, same message counts, handoff/collective bytes x2, expert reads ~x2 -
step +~20%, so aggregate +~60% and per-chat -~20% vs the single-chat column.

| layout | machine | reads/card | messages/step | step | tok/s 1ch / 2ch agg |
|---|---|---|---|---|---|
| split4, plain (exec default, models/nemochonk/model/nc_place.hpp:775-787) | 4x T4 | 1.39 GB | 3 handoffs, 110 KB (1 bounce) | 31.9 ms formula; 45.25 measured | 31 / 52 |
| split4 + pair split + EP | 4x T4 | 1.39 GB, pairs run a stage together | ~2.3 MB / ~160 P2P + 0.95 MB / 84 EP + 3 handoffs | ~18 ms | 55 / 100 |
| split4 + pair split, EP off (NEMOCHONK_EP=0 - models/nemochonk/model/nc_model.cpp:2078-2081; or build/give-way drops it, models/nemochonk/model/nc_experts.hpp:56-61; the non-fitting experts then lane - P40/9070 rows) | 4x T4 | 1.39 GB - unchanged; each card reads all of its own stage's expert picks (0.23 GB), none of its partner's (every expert stays on its layer's card, models/nemochonk/model/nc_experts.hpp:59-61; no far-row swap, models/nemochonk/model/nc_split.hpp:6-7) | ~2.3 MB / ~160 P2P + 3 handoffs - EP's 0.95 MB / 84 gone (models/nemochonk/model/nc_ops_gpu.cu:761-770) | ~21 ms - each stage's expert phase runs whole on its owner (6.7 vs ~3.4 ms/step) | 47 / 79 |
| tp-stages: TP2x2 + EP (models/nemochonk/model/nc_place.hpp:556-686) | 4x T4 | 1.5 GB (2.35 last rank 0: head whole there, :892-894) | ~2.4 MB / ~200 (44 reduces x2 + 28 MoE d2d + 84 EP + 1 bounce) | ~22.5 ms | 44 / 77 |
| tp: TP2 (one pair) | 2x T4 | 3.8 GB rank 0 / 3.0 rank 1 (head on rank 0) | ~2.4 MB / ~200, all P2P | ~19 ms | 53 / 87 |
| split2 + pair split + EP | 2x T4 | 2.8 GB | ~3.2 MB / ~290, all P2P | ~16 ms | 62 / 103 |
| split2 + pair split, EP off | 2x T4 | 2.8 GB - unchanged; each card reads all of its own stage's picks (0.47 GB), none of its partner's | ~2.3 MB / ~205, all P2P - EP's share gone | ~19 ms - the same whole-on-owner expert phase (6.7 vs ~3.3 ms/step) | 53 / 87 |
| single + CPU lane | 1x P40 | 4.95 GB card + ~0.58 GB lane (MXFP4 53.4 GB cannot fit 24 GB) | none | 40-55 ms (g: lane rate unmeasured) | 18-25 / 29-40 |
| single + CPU lane | 1x 9070 XT | 4.8 GB card + ~0.74 GB lane (no file fits 16 GB) | none | 25-40 ms (g) | 25-40 / 36-57 |

Reads/card notes: split4+EP - each card reads its stage's own rows less far rows plus the partner's far
rows (zero extra bytes, models/nemochonk/model/nc_split.hpp:6-7; stage_need models/nemochonk/model/nc_place.hpp:932-939); experts alternate by heat
across the pair (EP). TP rows: member = tp_split/tp + whole replicated dense (stage_need :895-917;
tp_split ~2.5 GB of the 3.74 dense, estimate from tools/nemochonk/geometry.py:179-193 vs models/nemochonk/model/nc_place.hpp:147-163's list),
experts under EP split across the pair, a group wider than 2 keeps them whole on rank 0 (:963-968).
P40/9070: the lane's misses read RAM and compute on host threads, joined mid-step (models/nemochonk/model/nc_model.cpp:1684-1755);
the join tail is the band's width. DS4's measured EP precedent: 12 -> 23 tok/s (models/nemochonk/model/nc_ep.hpp:3).

## 2. Glimmer per layout (Q4_K 15.69 GB; 1 chat; ~1190 launches/step wherever the cards are)

2 chats: weights unchanged, KV x2 (negligible at 1-2K), collective/handoff bytes x2 - step +<2%,
so aggregate ~= 2x per-chat. KV reads 1-7 MB/step at 1-2K context, negligible vs weights (docs/models/glimmer.md:50-54).

| layout | machine | reads/card | messages/step | step | tok/s 1ch |
|---|---|---|---|---|---|
| tp4 (models/glimmer/glm_place.hpp:242) | 4x T4 | 3.92 GB | 104 collectives (models/glimmer/glm_model.cpp:1102,1112) = 1248 pushes x 26.6 KB = 33 MB, cross-socket via HostBounce | ~23-25 ms (g) | 40-43 |
| tp-stages: TP2x2 (:240) | 4x T4 | 3.92 GB, 2 serial stages | 104 x 2 pushes = 5.5 MB P2P + 1 handoff 53 KB bounce | ~39 ms | 26 |
| tp2 (:244) | 2x T4 | 7.85 GB | 208 pushes = 5.5 MB, all P2P | ~38.5 ms | 26 |
| split4 (:246) | 4x T4 | 3.92 GB, 4 serial stages | 3 handoffs, 160 KB | ~76 ms | 13 |
| single | 1x P40 (paul-p40 :252) | 15.7 GB @ ~170 (g) | none | ~92 ms | 11 |
| single + CPU slice (:248-255) | 1x 9070 XT | ~14.1 GB card + ~1.16 GB FFN rows on CPU (10% slice) | d2h/h2d per layer | 40-90 ms (g: CPU dot rate unmeasured) | 11-24 |

Collective bytes: m x E x 4 per member push, m = rows (models/glimmer/glm_model.cpp:962-963); 26.6 KB at T=1, 53.2 at
T=2. The FFN is 11.6 of the 15.2 GB trunk (g: derived - 52 x 3 x 6656 x 19968 Q4_K weights, :22's geometry),
which is why the CPU slice is expensive per row.
Caveat on every TP row: the family is routed (app/model_host/host_main.cpp:49) but its decode walk
still issues every op on a null stream, device-synced per entry (models/glimmer/glm_model.cpp's 31 nullptr call sites;
ref/UPSTREAM-glimmer.md:59-69), so these assume Technique 1's per-card streams land (g); the MMVQ route
is also off by default (SAGUARO_GLM_MMVQ, tools/card_tests/rc2_window/switches.json:25-27), leaving the
per-row GEMV (src/kernels/cuda/glimmer_linear.cu:139-154) - the rates above are the bandwidth-bound
floor, not today's kernel.

## 3. The two that do not exist

**NC TP4 through pinned RAM.** place_tp refuses any member pair without P2P (models/nemochonk/model/nc_place.hpp:601-610);
the bounce Comm exists (models/nemochonk/model/nc_tp_comm.hpp:7-10, comm_impl's HostBounceComm, "mangonel's 2+2") but the
planner never wires a mixed Peer/bounce group. Priced as if wired: reads/card - rank 0 carries tp_split/4
+ replicated dense + ALL experts (group > 2 keeps them on rank 0, models/nemochonk/model/nc_place.hpp:963-968) + the whole head
= ~3.7 GB -> ~19 ms; ranks 1-3 ~1.9 GB -> ~9.5; messages ~44 reduces x 4 members x 12.3 KB (+ 28 MoE
copies) with two
cross-socket hops each, ~30-60 us/collective (g) -> ~3-5 ms. Step ~22-24 ms -> ~42-45 tok/s: NOT better
than split4+EP (~18) or TP2x2 (~22.5) on paper - the rank-0 imbalance (all experts + head) eats the
4-way read split. It would win only with EP across the group and the vocab-split head (both "a later
step", models/nemochonk/model/nc_place.hpp:892-894,968), which would put it near ~13-15 ms (g).

**Two stages kept full by drafted rows.** A 2-stage split (2 cards, pair split + EP as in section 1)
with MTP depth-3 (tools/nemochonk/geometry.py:186) drafting: each step verifies T = 1+3 rows, so the GEMVs read every
weight once for 4 rows - the cards run "full" - and tokens/step = 1 + a + a^2 + a^3 for per-position
acceptance a (independent-position model, g; the 45% figure is ref/NEXT-nc-speed.md:10's owed measurement).
The cost: expert reads scale with DISTINCT picks, ~38.6/layer at 4 rows (estimate) -> 3.6 GB vs 0.94,
plus 3 draft steps (~0.3 GB + GDP-state D2D, models/nemochonk/kernels/gdp.cu:319-338) ~2.5 ms. On 2x T4: verify ~11 (dense) +
12.9 (experts) + 1.8 (launches) + 2.5 (drafts) ~= 29 ms/step -> a=0.45: 60 tok/s; a=0.60: 75; a=0.85: 110.
Against the no-draft base (~16 ms, 62 tok/s): drafting is a WASH at 45%, +21% at 60%, +77% at 85%
(formula units; the ~1.4x calibration scales both sides, ratios hold). On 4x T4 the same rows over two
TP2 pairs halve the reads again (~17 ms/step + collectives) but change nothing about the expert scaling.
No pipeline driver exists - pass() is serial per step (models/nemochonk/model/nc_model.cpp:1933-2054) - so "kept full" here is
GEMV width, not stage overlap; true stage overlap is new code (P9's wiring).

## 4. The formula, and the 22.1 tok/s check

t_step = reads/bandwidth + launches x 2 us + messages x latency. For split4, 1 chat, MXFP4, resident:
4.6 GB / 210 + 0.94 / 140 + 1603 x 2 us + 3 x ~15 us = 21.9 + 6.7 + 3.2 + 0.05 = 31.9 ms -> 31.3 tok/s.
Measured 22.1 tok/s = 45.25 ms: the formula misses by 29% (> 20%), so what is unexplained:
1. 2 us is the host-side launch figure; 1603 DEPENDENT launches on one stream leave inter-kernel bubbles
   that "add to it" (ref/UPSTREAM-nemochonk.md:104-107) - a 5 us average device gap is +8 ms. (g)
2. The 70 W cap: sustained bandwidth sits under the burst-measured 210/140 (docs/DIVERGENCE.md:13-16;
   ref/TOPOLOGY.md:5) - dense at 170 instead of 210 is +10 ms. (g)
3. The 210 GB/s figure is mm_q8_multi alone (ref/NEXT-nc-speed.md:9); the GDP/DSA/norm/hc kernels and
   the indexer's scoring sit outside it and are FP32, no tensor cores (models/nemochonk/kernels/gdp.cu:1-8).
4. If the run was not all-resident, the lane's mid-step join (models/nemochonk/model/nc_model.cpp:1962,2010) stalls per MoE layer.
5. The profile's own kernel sum ("15-16 ms a card, serial", ref/NEXT-nc-speed.md:3 -> 60-64 ms) overshoots
   the measured 45.25 - the truth sits between the two models, and nothing here brackets it tightly.
Card re-profile #1 (section 5) is what settles the split; until then every absolute number above is
formula units x ~1.4 at best.

## 5. Ranking per machine, and the two measurements that settle the most

- 4x T4, NC: split4+pair-split+EP (~18) > TP2x2+EP (~22.5) > TP4-pinned (~23, hypothetical) > split4
  plain (45.25 measured). 2 chats: same order.
- 4x T4, GL: TP4 (~24) > TP2x2 (~39) > split4 (~76) - but TP4's margin rests entirely on the
  cross-socket collective latency (g), and every GL TP row waits on async streams.
- 2x T4, NC: split2+EP (~16) > TP2 (~19; the unsplit head on rank 0 is the gap - a split head closes it).
- 2x T4, GL: TP2 (~38.5) > split2 (~76), 2x.
- 1x P40: NC single is lane-bound and unmeasured (18-25, g); GL single is the safe pick (fits, ~11 floor).
- 1x 9070 XT: GL single + CPU slice (11-24, g) > NC single (25-40, g, no file fits - lane-dominated).

The two card measurements that would settle the most:
1. A decode-step profile of the CURRENT build on mangonel's 4x T4 - per-card kernel ms, idle, launch
   count, residency stats. It splits the 13 ms unexplained gap (power cap vs bubbles vs lane), which
   calibrates every NC number here and sizes the graph work (R1).
2. Small-message latency on mangonel's 2+2: the HostBounce all-reduce at 12-53 KB and the P2P pair copy.
   The only pure-guess constant left that swings a ranking - GL's TP4-vs-TP2x2 order and NC's TP message
   terms both turn on it.