# NemoChonk Nano on Metal: what it needs

**Status, 2026-12-25: closed for 32 GB Macs unless the answers say otherwise.** By estimate UD-IQ2_XXS is about level with Qwen4
in speed there, not faster (section 7). Only clearly better answers than Qwen4 UD-Q4_K_XL's on the same tasks reopen it. Macs with
more memory are a separate question, not looked at. No Metal code exists.

Read from the code at f195134d6 and from the headers of the published files. Nothing here was run. The rule is Glimmer's
(D-044): Metal adds a device layer and kernels, nothing else.

## 1. Which file

Nano: 40 blocks, 28 of them with 512 experts, 10 picked a token (280 experts a token). M2 Max, 32 GB of RAM, Metal's working set 26.8 GB.

| File | Whole | Experts | An expert | Dense | Read by a token's experts |
|---|---|---|---|---|---|
| UD-IQ2_XXS | 26.6 GB | 23.1 GB | 1.61 MB | 3.44 GB | 452 MB |
| UD-Q2_K_XL | 38.3 GB | 34.3 GB | 2.39 MB | 4.01 GB | 670 MB |

Beside the dense part come the K/V and search keys (5,940 B a token: 1.56 GB at 262,144) and the workspace. If the engine
stays near 21 GB, as Qwen4 does here, about 14 to 16 GB are left for experts. If all experts were used equally often:

| Experts in memory | UD-IQ2_XXS: held / from the SSD a token | UD-Q2_K_XL: held / from the SSD a token |
|---|---|---|
| 14 GB | 61 % / 179 MB | 41 % / 397 MB |
| 16 GB | 69 % / 139 MB | 47 % / 357 MB |

Real use is uneven, so the hottest experts cover more than this: section 7 has the measured counts and the estimate from them.

UD-IQ2_XXS is held in `models.json` because the card's dense path does not read IQ4_XS (two tensors, 0.04 GB). QFN's Metal
kernels do. Its answers' quality at about 2 bits is unknown: that needs a check before anyone is offered it.
The drafter's file is another 3.53 GB, with its own head and embedding. On 32 GB that is a fifth of the experts' room: off at first.

## 2. Shared, used as it is

`nc_model.cpp`, `nc_state`, `nc_place`, the loader, the host. The device layer is the CUDA names on Metal, as for Glimmer.
Tables of raw pointers (`up_tab`, `down_tab`) work already: all buffers sit in one residency set, and the pointer the host code holds
is the buffer's GPU address.

## 3. What has to change in shared code (to agree on first)

1. **A decode step's missing experts.** Today the CPU computes them (`moe_start`'s lane); only reads of 64 tokens and more
   stream them to the card. On one memory the natural path is: read the expert from the file straight into a slot, then
   run it on the GPU with the others. That is `stream_in` without its row limit, its pinned ring and its copy.
2. **`NcExperts::host_rows` holds the pool's mutex across the file read**, so the lane's threads read one expert at a time.
   This is so on every backend with experts on the SSD. The read can leave the lock: the offsets do not change, `pread`
   needs no shared position. (The seek-then-read variant for Windows would need its own handle a thread.)
3. **No RAM tier on one memory**: a copy in RAM would take the arena's own room. `ram_experts` = 0, as Glimmer's host tier is off.
4. **Give-way**: the cache already gives in chunks of 32 experts (`give_vram`, `take_vram`); macOS's warn has to reach it as it reaches Qwen4's arena.

## 4. Kernels

| Part | CUDA | On Metal |
|---|---|---|
| Experts | `moe_gpu.cu` | QFN's `moe.metal` / `moe_mm.metal` have the row readers for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S; an expert here is up, squared ReLU with the clamp, down, without QFN's gate, so the kernels are new around those readers. **IQ1_S has none** (3.9 GB of UD-IQ2_XXS), nor have Q2_K and MXFP4 |
| Router, shared expert, norm | `moe_gpu.cu` | new, small |
| Dense Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_XS | `mm*.cu` | QFN's `gemv.metal`, `dense_mm.metal` |
| GDP, token step | `gdp.cu` | new; close to Qwen4's GDN but with 3 updates a token, so not the same kernel |
| GDP, prompt chunk | `gdp_chunk.cu` | new, the f32 tier only |
| Search keys, top 2,048 | `dsa*.cu` | new |
| Sparse attention, int8 K/V | `mqa*.cu` | new |
| Wide residual | `hc.cu` | new, small |

Double precision is used in the l2 and RMS sums, the wide residual's write, the dense f32 paths and the attention's partial sums. Metal
has none. As with Glimmer: f32, against the goldens' existing bars; a miss is reported and the bar stays.

A layer whose experts are not all in memory sends its picks to the host: up to 28 round trips a token. That is the second cost to measure
after the SSD.

## 5. Order

1. Build choice and device layer; the dense products and the norms against the CPU build's tests.
2. GDP step, sparse attention, wide residual, experts: the tiny model's goldens end to end.
3. The missing experts straight into slots (3.1, 3.2). First real run, UD-Q2_K_XL or UD-IQ2_XXS. Measure held experts, SSD bytes and round trips a token.
4. Only if that is promising: the prompt chunk, IQ1_S tuning, recorded graphs.

**Stop rule:** if step 3 shows that the SSD alone keeps it below what Qwen4 gives on this Mac, say so and leave it there.

## 6. The seam for missing experts on one memory (design, no code yet)

**The choice** is a property of the device layer, never "is Metal": `bool dev::one_memory(int dev)`, true when the host can
write the address the kernels read. False on CUDA and HIP: they keep the lane and `stream_in` as they are.

**Where a missing expert goes: a ring of spare slots**, not a slot taken from a cached expert during the step. An earlier
layer's launch may still be reading any cached slot, since the walk does not wait for the GPU between layers. A ring has one rule to get
right: a slot is used again only after the launch that read it has ended.

    struct Fetch {                       // one layer's missing experts of one step
        std::vector<int> e, slot;        // the experts and the spare slots lent to them
        const uint8_t* const* tab;       // up | down, n entries each: host_tab(li) plus the lent slots
        void* done;                      // recorded behind the launch that reads them
    };
    bool NcExperts::fetch_begin(int li, const int32_t* ids, size_t n, Fetch& f);  // lends slots; false: more than the ring holds
    void NcExperts::fetch_read(const Fetch& f, int i);                            // reads expert i into its slot; no lock; throws
    void NcExperts::fetch_launched(Fetch& f);                                     // after moe_experts: the slots come free with `done`
    void NcExperts::fetch_drop(Fetch& f);                                         // after an error: the slots are free at once

In `moe_start`: where `any_lane` is true and the layer's card has one memory, `fetch_begin`, then the worker threads call
`fetch_read`. `moe_finish` joins them, launches with `f.tab` and calls `fetch_launched`. It is the path `stream_tab` takes today.

**Who owns a slot**

| State | Owner | Seen by `in_vram`, give-way, `refill` |
|---|---|---|
| free | the ring | no |
| lent, being read | the `Fetch`; only its thread writes it | no |
| lent, read | the launch, until `done` | no |
| promoted | the pool | yes |

The lock is held in `fetch_begin`, `fetch_launched` and `fetch_drop`, never during a read. `refill()` runs at a quiet point, so
every `done` has passed. There a ring slot whose expert is now hotter than the coldest cached one changes places with it: two
owners are exchanged, nothing is copied or read again.

**A read that fails** (short read, I/O error) throws in its worker, as the lane's errors do today: `moe_finish` joins all workers, calls
`fetch_drop` and rethrows. The step fails by name. Nothing was launched or published, so the cache holds no half-written expert,
and the next step may try again. No fall-back to the CPU: it would read the same bytes from the same file.

**More picks than the ring holds** (a wide step or a prompt read): `fetch_begin` returns false. Such a layer is run in groups of
the ring's size, each with its own launch over the picks it covers. This needs the grouped launch nc-speed1 is changing now, so its shape waits for that.

**Size of the ring**: at least two layers' distinct missing picks, so that one layer reads while the one before computes. One token:
20 slots, 32 to 48 MB. The planner books it as the stage is booked today (`kStreamCap`).

**Also seen:** all slots of a pool have the size of the largest expert of any layer. The published files mix formats by layer, so the
smaller ones waste the rest of their slot. For UD-IQ2_XXS the mean expert is 1.61 MB; what the largest is, and so the loss, is worth
working out with the profile: a pool for each size would give it back.

**Tests without a GPU** (the CPU build and the fake device can answer `one_memory` true): the numbers equal the lane's; a slot is not lent
again before its `done`; a failing read leaves `in_vram`, the tables and the free list as before; give-way during a read never touches a lent slot.

## 7. Will it be fast enough on 32 GB? (estimate, 2026-12-25)

**What was measured:** how often each expert is used (MXFP4 on the CUDA cards: two agent runs, one chat run, one code run; rejected
drafts are counted too), and the SSD of an M2 Max at reads of this size (about 0.45 ms per MB for UD-IQ2_XXS). **What is a guess:** 18 to 30 ms a
token for the GPU and the 28 host round trips. The quants are assumed to pick the same experts as MXFP4. No drafter.

The experts held are chosen from one run and tested on another; choosing and testing on the same run gave 28 to 43 tok/s and was
too good. UD-IQ2_XXS, 14 GB for experts (8,695 of 14,336, 61 %), written tokens; share of the uses held, then SSD time a token:

| Chosen by | Agent | Chat | Code |
|---|---|---|---|
| Agent run 1 | 94.6 %, 11 ms | 70.1 %, 61 ms | 88.7 %, 23 ms |
| Chat | 82.9 %, 35 ms | 96.4 %, 7 ms (same run) | 76.2 %, 48 ms |
| Agent and code | 95.7 %, 9 ms | 72.2 %, 56 ms | 96.9 %, 6 ms (same run) |
| Agent, chat and code in equal parts | 94.7 %, 11 ms | 91.2 %, 18 ms (same run) | 94.7 %, 11 ms (same run) |

"Same run": the tested run is part of the choice, so the figure is a best case. The agent column is always tested on run 2, which no choice used.

| Writing, 14 GB, the profile in equal parts | tok/s |
|---|---|
| Agent work | 24 to 34 |
| Chat, best case | 21 to 28 |
| Work of a kind the profile has not seen (the 56 ms above) | 12 to 14 |
| To compare: Qwen4 UD-Q4_K_XL on this Mac, `docs/SPEEDS.md` | 25.0 |

- Memory counts as much as the profile: with 12 GB the equal parts cost 19 ms (agent) and 30 ms (chat), with 16 GB 5 and 9 ms.
- Chat and code use different experts, so a profile needs both, on every backend.
- Experts moving in and out while it runs are not in the estimate; they would soften the unseen case after a while.
- UD-Q2_K_XL and MXFP4 were ruled out by the first, too kind estimate already: 19 to 25 and 11 to 13 tok/s.
- Distance from MXFP4 (KL, same first choice): Q2_K 0.0275, 94.8 %; UD-Q2_K_XL 0.0247, 95.1 %; UD-IQ2_XXS 0.098, 89.8 %.
