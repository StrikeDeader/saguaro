# Tuning and settings

Everything on this page is optional: the engine sizes itself for the PC it runs on. Back to the
[README](../README.md).

On Linux ROCm, see [device allowlisting](ROCM-DEVICE-ALLOWLIST.md) for running Saguaro on selected physical GPUs.

The settings below are environment variables named `SAGUARO_*`: set them before a start, or keep them in the config
with `./saguaro.sh --setup --env SAGUARO_NAME=value`. Every setting has one name: the earlier `MAYA_*` and `STRATA_*`
spellings no longer count (tools/saguaro/migrate_configs.py moves a config's `env` to the new names).

The switches that turn something off - `SAGUARO_GLM_NO_SPEC` (no drafting on a split: token by token), `SAGUARO_GLM_NO_MTP`
(the NextN draft block not loaded) and `SAGUARO_GLM_NO_PREFILL` (prompts read token by token) - are on with `1`, and off
when unset or set to `0`, `false`, `off`, `no` or nothing. (Before v1.1.56 any value turned them on, `0` included.)

Responses API cache, background queue, event/reader limits and owner quotas are
server settings under `SAGUARO_GLM_RESPONSES_*`, with defaults and units in
[Responses settings](RESPONSES.md#settings-and-metrics). They can be set in the same
config `env` block; response storage and background work remain request opt-ins.

The engine sizes itself: it splits the layers across the GPUs it is given (up to 16; with more than two, each GPU
takes layers in proportion to its free VRAM), fills each GPU's free VRAM with experts, sizes its RAM tier from the
free RAM, and measures the CPU against the PCIe link at start to decide how many RAM experts the CPU computes itself.

**Tuning for your PC** (`./saguaro.sh --calibrate`, also offered at the end of the setup): that start-up guess times one
expert each way; the tuning measures the real output speed instead, in one engine run (about 10-15 minutes, most of
it loading the model), with a few splits of the RAM-tier experts between the CPU and the PCIe link and with fewer CPU
threads - more threads than the memory can feed only wait, and on a hybrid CPU the efficiency cores can hold the rest
up - and, on one GPU whose CPUs show no SMT siblings, with more (up to the CPUs less two, while each count beats the
best so far: a VM's vCPUs have no SMT siblings, so the engine takes two thirds of them, and a 16-vCPU guest decoded
fastest with 14) - and, when part of the model is read from the SSD, with smaller disk reads (the best size depends on the drive and
its driver). Every measurement answers prompts it has not answered before, as a chat's text is new to the expert tiers (the
same few answers over and over left VRAM holding exactly their experts, and the speed it reported was one no chat
reached), and the engine saves no learned expert profile (`--expert-profile-save`) and works on a copy of a usage
file (`SAGUARO_GLM_USAGE`), so the tuning's answers do not change what the
next start loads first. A setting is kept when it is more than 3% faster than the engine's own choice. The result
goes into the config's `"env"` (`SAGUARO_GLM_PCIE_SHARE`, `SAGUARO_GLM_CPU_LANE`, `SAGUARO_GLM_READ_CHUNKS`) and into
`~/.config/project-maya/calibration.json` for this PC, model and context, so setting up again keeps it. Stop a
running server first: the tuning needs the GPU(s).

**The CPUs the engine runs on.** The CPU lane's threads share the engine's CPUs with the thread that issues every
decode step and with the expert tiers' service threads (one a GPU), which are busy most of the time while experts sit in
RAM; the lane's idle workers also spin for a while after each batch. The default thread count leaves a third of the
cores to them only when the engine may use every CPU of a PC whose cores have no SMT siblings. Confined to fewer CPUs
(`taskset`, a container's cpuset), the lane takes a thread for every core it may use, and a decode step then waits for
a time slice as well as for its experts. So give the engine all the CPUs you can, on a hybrid CPU the efficiency cores
as well as the performance cores, or, where it has to stay confined, set `SAGUARO_GLM_CPU_LANE` (`SAGUARO_GLM_CPU_LANE<n>`)
lower so a few of its cores stay free. The start log says how many threads each GPU's lane has and what an expert
costs there (`glm fast: CUDA0 CPU lane: 8 threads, an expert ... ms on the CPU vs ... ms over PCIe`).

`SAGUARO_GLM_CPU_LANE` is a **debug override of a calibrated value**: the count `./saguaro.sh --calibrate` measures for
this machine (`tools/calibrate_glm.py`, kept only when it beats the engine's own by over 3%). It fixes the lane's
thread *share* - it does not pick an instruction set, which is chosen at build time when setup.py compiles the engine
for this CPU; a CPU without AVX2 runs the engine's AVX1 rows, and there is no switch here to change that.

These settings change what the engine chooses (put them in the config with `--env`, or into its `"env"` block):

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_GLM_EXPERT_HELPER` | unset (off) | Native-GGUF expert helper: the visible GPU index (`1`, not a Boolean). GPU 0 keeps the trunk and MTP; the helper owns a complementary expert cache, with heat-coordinated replacement and GPU quantization/reduction. Alone: `SAGUARO_GLM_SPLIT=0`, without `--layer-split`. Beside a layer split (`SAGUARO_GLM_SPLIT=auto` or boundaries): the helper's device is left out of the split and each part owns its own share of the helper over its own layers - two cards and a Ryzen AI Max APU as the unified-memory helper; `SAGUARO_GLM_DEVS` may name the split's devices (never the helper's). Unset this variable to disable. UMA helpers alias the pinned RAM tier; discrete helpers use their VRAM. See [AMD helper setup and scope](AMD_SAGUARO.md#expert-helper) |
| `SAGUARO_GLM_HELPER_CHECK` | unset (off) | A load-time self-check of the expert helper, on a sample: of every MoE layer it serves, up to N (1-8) of its experts - their RAM-tier bytes against the pack's, then their weighted sum on a fixed input by the helper and by the part's own GPU with the same kernels. A differing byte or a sum beyond 1e-5 relative fails the start; a layer split checks each part's helper once all of them are open. One `glm helper check:` line per part, counting its MoE layers, those holding helper experts and those checked (or saying NO helper / NO expert) |
| `SAGUARO_GLM_HELPER_ZEROCOPY` | on for an integrated helper | An integrated (unified-memory) expert helper reads each call's input and plan from, and writes its result into, one mapped pinned block - four copies fewer a call; `0` makes the copies (a discrete helper always copies). With `SAGUARO_GLM_PROF` set, each helper prints a `glm helper prof` line at the end: its calls, experts a call, host time (enqueue, wait, the result's copy), each stage's GPU time and the bandwidth its kernels read the experts at |
| `SAGUARO_GLM_RAM_HEADROOM_GB` | 6 | RAM left free for the system when the RAM tier is sized (Apple Silicon: unified memory left free beside maya-metal's expert pool, from what is free when it starts); it also takes one more GPU's prompt buffers, pinned after the measurement - a split of three or more GPUs sets the others' aside on top, and each later GPU measures again and leaves at least half of it free. The pinned tier can't be swapped out, so a Linux desktop whose kernel starts swapping with more free (several displays, a busy session) wants more: a 128 GB desktop with three GPUs and three displays stayed responsive at 16, and swapped at 12 (#77) |
| `SAGUARO_GLM_RAM_GB` | from free RAM | a fixed RAM-tier size in GB |
| `SAGUARO_GLM_GIVE_BACK` | off | `1`: the RAM tier gives memory back under pressure (Linux: free RAM under 4 GB or PSI memory pressure) - whole 1 GB pinned pieces from the end of the tier, their experts read from the SSD again - and pins them back when free RAM returns (over 8 GB). Pins the tier in pieces (`SAGUARO_GLM_PIN_PIECE_MB`, 1024) instead of one NUMA-placed mapping. A growing conversation's K/V takes from the tier's pieces too when its latent cache's pin is refused (the relief, down to 16 slots a class - context-wins-over-caches). Unset: nothing changes. Opt-in (shared-machine mode; not yet written by the setup) |
| `SAGUARO_GLM_COMPLETE_POOL` | on | where the GPU's expert budget holds every expert, the 3 spares a layer and the prompt path's borrowed slots (the Ryzen AI Max APUs' memory on Windows - a Radeon 8065S holds Maya-S with ~60 GB to spare), each layer keeps exactly that many: the start loads every expert, a prompt borrows only the slots beyond them (none moved out, none read from the SSD again), the decode never misses and the CPU lane has nothing to take (8065S, Maya-S: decode +2.6-4%, +7% after an 8K-token prompt, the same answers; NVIDIA since v1.1.35, where a split held every expert and the capped pool lent residents to every long prompt: a 4x A100 split's decode 2.5x, #474). `0` = off (the capped pool, for A/B). Where the budget cannot hold every expert nothing changes. Linux APUs keep their unified-memory policy |
| `SAGUARO_GLM_RESIDENT_SKIP` | AMD: on | while every expert is in VRAM, the decode leaves out each route's wait and fetch launches, which would find nothing to do (two a layer and token); `0` = launch them anyway; `1` = on for NVIDIA too |
| `SAGUARO_GLM_FLUSH`, `SAGUARO_GLM_PREFILL_FLUSH` | off, off | Windows + AMD only: the HIP runtime holds queued kernels until the host waits; `n` = the decode submits its first layer as soon as it is queued and then every n layers, `1` = the prompt path each sub-batch and each layer's experts (`cudaStreamQuery`, which does not wait). On a Radeon 8065S every 4 layers was ~4% slower than without; prompts no faster |
| `SAGUARO_GLM_RAM_RESIDENT` | off | `1` (or `--glm-ram-resident`): the RAM tier holds every expert not in VRAM and nothing is evicted to disk. The start fails if it cannot. For PCs whose RAM holds everything off-card (a 4090 D with 128 GB: decode 1.9x as fast with `PROMOTE_MIN=6`). `SAGUARO_GLM_RAM_SLACK` is extra slots per MoE layer (default 16) |
| `SAGUARO_GLM_RAM_BALANCED` | off | opt-in, single GPU with `RAM_RESIDENT=1`: reserve every expert class's mandatory capacity (including prefill lending and promotion spares) before distributing optional slack. On Windows/NVIDIA, cap the plan by the matching adapter's DXGI non-local budget, less current usage, staging/update buffers and the existing 512 MiB upload guard. `RAM_SLACK` is best-effort in this mode. Driver pinning must still succeed; insufficient mandatory capacity fails startup, never falls back to disk. Does not bypass driver page-locking limits. Non-resident and staging-only tiers retain their existing policy; multi-GPU resident use is rejected |
| `SAGUARO_GLM_SPLIT` | `auto`: a split search on 2-4 GPUs (and on more under DFlash2's pipelined window), by free VRAM with more | the first layer of each later GPU (`24`, or `7,12,17,22,27,32,37,41` for nine); `0` = one GPU. The config's `"layer_split"` sets the same. `auto` prices every placement before loading: each card's room for experts after its layers' weights and state, the share of each layer's routes the experts it then holds take (your usage counts; without them a built-in coverage curve, 1 - (1 - f)^3 of the routes for a share f of a layer's experts, ^1.4 for an EXL3 pack - `SAGUARO_SPLIT_COVER_B` sets the exponent; EXL3-4.05bpw under DFlash2 over an RTX 3090 and eight 5060 Ti: the 3090 takes 9 layers instead of 7, 63.8 / 32.6 / 64.4 -> 79.8 / 40.4 / 81.9 tok/s), each layer's reads over the card's memory bandwidth and each miss over the host's RAM speed - and takes the fastest one every card can start (on a two-GPU split that drafts with the model's MTP block the two cards work on consecutive tokens, so the token costs the slower card: RTX 3090 + 5060 Ti drafting with a NextN block, 24 -> 26, the cards 25.3 / 32.2 -> 28.1 / 29.8 ms a token, decode +3-5%). Under DFlash2's pipelined window (three GPUs or more) the slowest card paces every draft: the search runs on any number of GPUs (from five, a DP over the layers for each cap on the slowest card), each layer also costs a fixed 0.4 ms (`SAGUARO_GLM_SPLIT_LAYER_MS`) and a miss is priced at the shared CPU pool's speed, half the host's (Maya-L over an RTX 3090 and eight 5060 Ti: the 3090 takes 8 layers instead of the 10 its VRAM share gave it, 57.1 / 58.9 -> 61.6 / 63.1 tok/s). `SAGUARO_GLM_SPLIT_LOG=1` prints every placement's prediction |
| `SAGUARO_GLM_PARALLEL_LOAD` | on | a split's GPUs load at once, a thread each: they plan their RAM tiers one after another in GPU order (each gets the tier a load one by one gives it), then pin and warm them at the same time (4 x Tesla T4, Maya-L from a cold page cache: start to the first token 142 -> 96 s). `0` = one GPU after another |
| `SAGUARO_GLM_CPU_LANE` | one thread per physical core (one GPU, or one pool shared by a split of 3+ GPUs: at most one NUMA node's; two GPUs: half each; cores without SMT: two thirds of them) | CPU threads for RAM-tier experts; `0` = off (the tuning sets it) |
| `SAGUARO_GLM_CPU_LANE_MAX` | unset | a CPU-lane pool of this many threads (at most 64) with the count above active and the rest asleep, so a request's `cpu_threads` can try more than the engine started with (the engine's INFO line says the pool's size as `cpu_threads_max`) - the tuning's own engine runs with it set to the PC's CPUs on one GPU without SMT siblings. No effect at or below the count above, on a pool a split of 3+ GPUs shares, or on DFlash2's two CPU lanes |
| `SAGUARO_GLM_ROW_HALVES` | off | `1`, a host with two NUMA nodes: each RAM-tier slot keeps its layout ([gate \| up \| down], whole for the device) but the low half of each matrix's rows sits on the first node and the high half on the second (4 KB pages, `mbind` preferred - a full node spills to the other), and the CPU lane's jobs go in a queue a node, each thread taking its own node's rows first: no expert byte crosses the socket link. The rows and their arithmetic are the shared queue's, so the answers are the same bit for bit. 2x Xeon E5-2690 v4 + 3x V100 + RTX 3060, Maya-S v2, one conversation: 42.5 -> ~46 tok/s; four conversations at 128K: part of the 80-84 tok/s in `bench/results/2026-11-02-4gpu-4x128k` |
| `SAGUARO_GLM_LANE_CPUS<n>` | unset | with a pool of its own for CUDA&lt;n&gt; (`SAGUARO_GLM_CPU_LANE<n>`): that pool's CPUs exactly (`0,1,2,28,...`), e.g. cores of both sockets so that `SAGUARO_GLM_ROW_HALVES` still reads node-local rows. (Four pools of 12 on both sockets measured 13 tok/s a conversation against 20+ for one shared pool of 48 - the shared pool stays the default) |
| `SAGUARO_GLM_POOL_CPUS`, `SAGUARO_GLM_SVC_CPUS<n>` | unset | the shared CPU-lane pool's workers one to a CPU, in the listed order; CUDA&lt;n&gt;'s service thread (its routes' last worker) on the listed CPUs. Diagnostics - no gain measured on the 2-socket Xeon |
| `SAGUARO_GLM_LANE_PROF` | off | `1`: the CPU lane prints its per-stage times (activation quantize, gate/up, down, sum) and experts per call every 4096 calls |
| `SAGUARO_GLM_PF_CE` | off | with `SAGUARO_GLM_PREFETCH_N`: the next layer's predicted experts are copied by the service thread with `cudaMemcpyAsync` on a high-priority stream (the copy engines) instead of the side stream's copy kernel, the layer waiting on a flag. On 3x V100 + RTX 3060 it took the prefetch from 33-38 to 42-44 tok/s, still below no prefetch (~46) - the PCIe wait outweighs the hits it adds |
| `SAGUARO_GLM_CPU_LANE<n>` | the setting above | the same for CUDA`<n>` alone (`SAGUARO_GLM_CPU_LANE0=6`, `SAGUARO_GLM_CPU_LANE1=2`): two cards on links of different speed want different counts - the slower the link, the more CPU threads help. RTX 4070 Ti SUPER on PCIe 3.0 x4 + RTX 5070 Ti on 4.0 x16, split 17: 6 / 2 threads beat the default 4 / 4 |
| `SAGUARO_GLM_CPU_SHARED` | on with 3+ GPUs | a split of three or more GPUs runs its cards one after another, so one CPU pool serves them all in turn, sized as one GPU's; `0` = a pool per GPU with the cores divided between them (A/B), `1` = one pool for two GPUs too. A card given its own count (`SAGUARO_GLM_CPU_LANE<n>`) keeps a pool of its own |
| `SAGUARO_GLM_CPU_CONCURRENT` | on | the pool a split shares: several GPUs' routes on it at once, a later GPU's jobs first (under DFlash2's pipelined window each GPU holds an earlier token than the one before it); `0` = one route at a time, the others waiting for it whole (A/B). The same answers either way |
| `SAGUARO_GLM_CPU_CAL` | unset | a file you name (e.g. `data/cpu-cal.txt`; unset: the timing is taken again at every start): the CPU lane's timing at start (an expert on the CPU, one over PCIe; ~1.7 s a GPU) is kept there, a line a GPU, and later starts read it - after an update too (v1.1.77: the line belongs to the PC - its CPU, the pack, card, slot and thread count - not to the engine build, so an update no longer times again and the answers stay; a line an earlier version saved is taken over as it is). Another CPU, pack, card, slot or thread count times again. `SAGUARO_GLM_CPU_CAL_REDO=1` (for one start) times again and replaces a saved value only when the new one is more than 25% faster - within 25%, or slower (other work on the PC only adds time), the saved timing and the answers stay; `SAGUARO_GLM_CPU_CAL_REDO=2` takes the new timing as it is. A line that decode finds more than 15% off five times in a row is still dropped, and the next start times again |
| `SAGUARO_GLM_DSA_FFN_GRAPH` | on | while the KDA graphs run (on by default on NVIDIA): a DSA (non-recurrent) layer's feed-forward side of a decode token replays as a CUDA graph instead of a direct launch - captured once per plan/buffer key, replayed per token (fewer launches). `0` keeps those FFNs direct. The same bypasses apply (upstream #795, v1.1.52) |
| `SAGUARO_GLM_CPU_SPLIT` | about 48 pieces in all | decode: each CPU-lane thread's share of a token's RAM-tier experts is cut into this many pieces (1-64), claimed in turn, so one thread held up by the disk readers doesn't hold up the token. Few threads take several pieces each (6 threads: 8 - one V100, Maya-S: 17.1 tok/s against 14.3 with one); 40 or more take one each, which streams the memory best |
| `SAGUARO_GLM_PCIE_SHARE` | measured at start | the share of a token's RAM-tier experts copied over PCIe and run on the GPU instead of on the CPU: `0` = the CPU takes every one, `1` = none (the tuning sets it; `SAGUARO_GLM_CPU_PLAN` = the split per expert count, digits for 0..8) |
| `SAGUARO_GLM_CPU_RETIME` | on | the split the start-up timing chose (neither of the two above set) is timed again in decode: over the first windows of 2,000 CPU-lane experts (at most eight; the first only warms up), when the lane's own cost an expert there is more than 15% from the one the split was planned with the same way in two windows in a row, the split is planned again from their mean, at most three times, with one `CPU lane timed again in decode` line each. A start on a busy CPU (one timed 0.611 ms an expert against the usual ~0.24) no longer keeps its split for the engine's life. `0` = off |
| `SAGUARO_GLM_LANE_INFO` | off | `1`: every 2,000 CPU-lane experts one `lane info:` line - of a token's RAM-tier misses what the split DID: CPU and PCIe experts a token, the lane's busy ms a token, and its realized ms an expert against the cost the split was planned with. An over note (`the lane runs over: streaming more would help`) says this card's lane is dearer than the plan assumed - try a larger `SAGUARO_GLM_PCIE_SHARE` (the `1` A/B: everything over PCIe); an under note says the lane could take more. The load line and `SAGUARO_GLM_CPU_RETIME` say what the split is; this says whether it holds at work, past the retiming's first windows (S3 (b), docs/S3-9070-CPU-LANE.md; CPU test `tests/core/glm_lane_report_test`) |
| `SAGUARO_GLM_COLD_QUANT` | off | `<0..1>`: `1` prints the PLAN (reported, not applied: the pool is uniform-stride and no kernels exist for the second quant) to hold the coldest pool residents at that fraction of the pack's slot - hot -> cold while the main pool's bytes fit them, downgrading the coldest taken resident when the next does not, KL-bounded (`SAGUARO_GLM_COLD_KL` a downgrade's cost, default 0.0007: QUANT-PLAN's 0.07-KL full-model step scaled by a bottom-of-table routing share; `SAGUARO_GLM_COLD_KL_BUDGET` the total, default 0.01). One `cold quant:` line at the warm-up: residents full/small, GiB, KL spent of budget, and the plain sizing's count in the same bytes; ranked by the seeded route counts (a loaded profile's heat, else index order - the line says which); a complete pool says nothing (S3 (c); CPU test `tests/core/glm_cold_quant_plan_test`) |
| `SAGUARO_GLM_MTP_LANE` | off | `1`: the draft (NextN) layer takes the CPU lane too - until now its RAM-tier misses always streamed, even while a compute-bound lane idled (the survey's 9800X3D). Same format checks as the trunk layers; the load says `MTP lane: the draft layer takes the CPU lane too` and its lane entries count into the run's new `glm win:` line, which appears whenever drafting merges lane reads at all (with or without this switch): merged lane experts a token (an expert several window rows route is computed ONCE), their rows, the blob reads saved, and `the draft layer W/tok on the lane` with this switch on (S3 (d); CPU test `tests/core/glm_win_merge_test`) |
| `SAGUARO_GLM_DUAL_PREFILL` | off | `1`, two GPUs that reach each other's memory (NVLink): a prompt of one chunk runs the split's halves one after the other, so the waiting GPU and its PCIe link sit idle. With this on, the waiting GPU stages every second expert of the working half's staging groups: host to its own (idle) staging buffer over its own link, then peer to peer over NVLink. A group then arrives through both links. Longer prompts (several chunks) are pipelined across the GPUs and stage as before. The answers stay the same unless the prompt's CPU share plan, which learns from the copy times, gives the CPU different experts (`SAGUARO_GLM_SCORE_PREFILL=1`, 3000-token context: KL 0.000000). Maya-M on 2x RTX 3090 (x8 each + NVLink), Ryzen 3950X, 128 GB: prompt 1K 283 -> 362 tokens/s (+28 %), 4K 622 -> 772 (+24 %), 16K 1034 -> 1142 (+10 %), 64K unchanged. Over PCIe-only peer access the copy would cross the working GPU's link anyway, so expect no gain there. The start checks that peer copies arrive intact (a 4 MB pattern each way): a machine whose GPUs report peer access but deliver wrong bytes keeps it off and says so |
| `SAGUARO_GLM_PREFILL_CALC` | off | `1`, two GPUs without peer access (no NVLink; with it `SAGUARO_GLM_DUAL_PREFILL` is the one): while one GPU runs its half of a one-chunk prompt, the waiting GPU **computes** a share of each MoE layer's RAM-tier experts - their weights over its own PCIe link from the working GPU's pinned RAM tier, the chunk's inputs and routes over the host to it, the weighted sum of its rows back - so both links stream. The share is learned per GPU from both lanes' times (`SAGUARO_GLM_PREFILL_CALC_SHARE=0..0.9` fixes it); the GPU with fewer multiprocessors takes the lightest experts. EXL3 experts only; longer prompts (several chunks) are pipelined and stage as before. No VRAM beyond the prompt path's loan (the waiting GPU's buffers are carved from its own idle prompt buffers); a chunk's sum (T x n_embd floats) of pinned RAM more per GPU. Not bit-exact - the share's rows are summed apart and added, and cuBLAS may pick other kernels on the other GPU: `SAGUARO_GLM_SCORE_PREFILL=1`, 2048-token context, CPU lane off: KL 0.0126, the size of any re-blocking (`SAGUARO_GLM_PREFILL_SUB=512`: 0.0138). turboderp's sc_3.10bpw on RTX 3090 + RTX 3060 (PCIe 4.0 x8 each), Ryzen 9 5900X, most experts in RAM: prompt 512 tokens 98 -> 144 tokens/s (+48 %), 1K 155 -> 229 (+48 %), 2K 244 -> 349 (+43 %), 4K 352 -> 468 (+33 %), 7K 445 -> 557 (+25 %). `SAGUARO_GLM_PREFILL_CALC_CHECK=1` (debug, slow) computes the share again on the working GPU and prints how far the two sums differ, layer by layer |
| `SAGUARO_GLM_PREFETCH_N` | 0 | `1` or `2` (more is read as 2; the engine log says the settings at start): each layer copies up to this many of the next layer's predicted experts (its router on this layer's input) that are not in VRAM into that layer's spares while it computes. `SAGUARO_GLM_PREFETCH_AT`: when the copy starts - `route` (the default: at once, beside this layer's own PCIe fetch and CPU lane), `fetch` (after this layer's fetch) or `cpu` (after its CPU lane); `SAGUARO_GLM_PREFETCH_BLOCKS`: the copy's blocks (default half the SMs); `SAGUARO_GLM_PREFETCH_RANK`: copy only the prediction's first n ranks (its first guesses are right almost always, its 5th-8th mostly not). Maya-M on an RTX 3090 + 3060 with `RAM_RESIDENT=1`, decode at 21K: off 19.64, `N=1` 17.0, `N=1 AT=fetch BLOCKS=4` 19.75, `+ RANK=2` 20.22 tokens/s (VRAM hits 64 -> 69 %); Maya-L there (bigger experts, a busier link): no gain |
| `SAGUARO_GLM_ROUTE_RANK` | on | a micro-optimization of the decode's route kernel: its top-k picks by rank, every thread at once, instead of one warp's k serial rounds (the same experts in the same order, ties to the lower id). A V100: the route kernel 40 -> 35 us, decode 0.15-0.33% faster. `0` = the serial rounds (A/B). Used when the experts are a multiple of 32 and at most 320 (GLM's 256) |
| `SAGUARO_GLM_ROUTE_FAST` | on | a micro-optimization of the decode's route kernel, in the order it reads and writes: the route error flag from a device copy (the host-mapped one was a PCIe round trip at every route's start), the CPU lane's request input out at the start, the plan's global reads (route counts, helper flags, spares, the predicted experts' entries) loaded in parallel into shared memory, the request's head a thread a field, and the weights' sum and the CPU lane's picks on a warp instead of one thread. The same plan and request. A V100: the route kernel ~35 -> ~29 us (-12 % and -8 % more), decode 0.1-0.4 % faster deterministic. `0` = the old order (A/B). Experts per token at most 8 |
| `SAGUARO_GLM_ROUTE_PROF` | off | measurement: `1` times the decode route kernel's phases in cycles (block 0, from its start) and the plan's own phases, averaged over the routes and printed at exit |
| `SAGUARO_GLM_NUMA` | on with 2+ NUMA nodes; AMD's Linux registers the tier on one node too | `0` = allocate the RAM tier without spreading it page by page over the sockets' memory |
| `SAGUARO_GLM_READ_CHUNKS` | 8 | the experts read from the SSD while it answers (and a prompt's): each part of one in this many pieces at once, 1-16. The best size depends on the drive, its driver and the CPU - 8 on a Linux NVMe, 4 on a Windows laptop's Intel RST RAID (decode +15%) - and the tuning measures 4 and 2 against 8 when part of the model lives on the SSD |
| `SAGUARO_GLM_STREAM_FETCH` | on | an expert the decode reads from the SSD goes to the GPU piece by piece as its `SAGUARO_GLM_READ_CHUNKS` pieces land, instead of after the whole read - the copy hides behind the read; the same answers. GGUF packs, up to 10 pieces a part. A V100, Maya-S24 with an 8 GB RAM tier on a 32 GB PC (~59 disk reads a token): decode +2-34% (6 of 6 pairs, ~+22% on average); every expert in RAM: unchanged. `0` = after the whole read (before v1.1.39) |
| `SAGUARO_GLM_PREFILL_MIN_CHUNK` | 512 | a split: a prompt shorter than one chunk per card is cut into one chunk per card (none under this many tokens), so the cards' turns overlap instead of one card working at a time - an agent's short tool turn reads faster. With `SAGUARO_GLM_PREFILL_MIN_CHUNKS` set, the larger of the two floors applies |
| `SAGUARO_GLM_PREFILL_RAMP`, `SAGUARO_GLM_PREFILL_RAMP_MIN` | on, 512 | a split: a long prompt opens and closes with smaller chunks, halving from half a chunk down to the minimum (512: 512, 1024 before the full chunks; 64: 64, 128, ... 1024) - the cards take turns on a chunk, so the pipeline fills and drains on small ones instead of a whole chunk keeping one card busy; the middle stays full chunks. `0` = equal chunks |
| `SAGUARO_GLM_PREFILL_CHUNK` | unset | `--prefill N` from the environment (the older setting; it wins over the config's `--prefill`) |
| `SAGUARO_PREFILL_LEND_PCT`, `SAGUARO_GLM_PREFILL_MB` | 90 or 85, unset | `--prefill auto`: the share of each card's expert-pool slots a prompt may borrow for its buffers: 90 when at least 90% of the experts' bytes are held pinned (in VRAM or the RAM tier), else 85 - or a fixed budget in MB |
| `SAGUARO_PREFILL_FAST_DEQUANT` | 1 | Prompts: IQ2_XXS / IQ2_S experts dequantized to FP16 for the FP16 expert path (`SAGUARO_GLM_PREFILL_BLAS`) by Saguaro's own kernel - bit-identical to ggml's, about twice its speed on a CMP 170HX. `0` = ggml's. NVIDIA only. |
| `SAGUARO_GLM_LEND_PARK_LRU` | 1 | when a prompt borrows the pool's tail, an expert leaving VRAM is moved over a RAM-tier expert of a lower use count - and, at `1`, on equal counts over the one used less recently (the counts age, so most are equal). A V100, Maya-S24, 512 tokens after a fresh 24K prompt: disk reads 520-578 -> 309-337, decode +2-5%. `0` = a strictly lower count only (before v1.1.21). `SAGUARO_GLM_TIER_DIAG=1` counts the disk reads by cause (`SAGUARO_GLM_TIER_DIAG_EVERY`: every N boundaries, 64) |
| `SAGUARO_GLM_DENSE_MV` | 1 where it fits (per card) | GLM decode: the one-token Q4_K GEMVs of the dense weights, with the BF16 jobs of the same input, in one persistent launch an input width (`src/kernels/cuda/glm_dense_mv.cuh`): rows through a `cp.async` ring, each row's sum taken through `mv`'s butterfly order (CPU-verified identical here; upstream's shipped `reduce_rows` folded different rows' partials together at every width but 16384 - fixed in this port, and the on-card KL/top-token identity check is owed). It runs on cards whose block can take up to 163,840 bytes of shared memory: sm_80 / sm_90 / sm_100 data-centre parts (A100, CMP 170HX, H100, B200); RTX 30 / 40 / 50 cards (99 KB), older cards and a mixed rig's other cards keep `mv`'s kernels. `0` = `mv`'s kernels. CUDA only. |
| `SAGUARO_GLM_PREFILL_TAIL_SKIP` | on | single-device prompts without a loaded NextN/MTP block: skip the last layer's attention output projection and FFN after updating all its caches; `0` restores the full computation. Splits and `GLM_CB_DIR` seam dumps keep the full path |
| `SAGUARO_GLM_PREFILL_WINDOW` | the chunk's tokens | prompts: the expert output rows kept on the GPU at once - each expert set's rows are added into the layer's output as the window fills, instead of every routed row waiting for one combine (~40 KB a token instead of ~185, so a chunk holds ~2x the tokens); `0` = every row (the old layout) |
| `SAGUARO_GLM_PREFILL_FUSED` | on for gfx1151 and gfx1100 | HIP with MMQ built: fused int8 WMMA gate/up, clipped SwiGLU and down for GLM routed experts (4096/2048 geometry and covered IQ types). `0` retains MMQ and its scratch layout. Strix Halo measured +13.2/+7.5/+4.8% prompt speed at 4K/8K/16K on the v1.0.16-based prototype; with the wmma2 attention on a Radeon 8065S (Windows, Maya-S), 3K / 8K-token prompts 233 / 253 -> 271 / 278 tokens/s. 4x RX 7900 XT (gfx1100, Maya-S24, ROCm 10): +5-13% at 1.3K-16K-token prompts. Other AMD architectures retain MMQ. |
| `SAGUARO_PF_WMMA` | off | NVIDIA Volta (sm_70; other cards keep MMQ): the prompt path's routed-expert GEMMs run as a grouped WMMA kernel - weights dequantized to FP16 in shared memory, FP16 tensor-core tiles with FP32 accumulators - instead of MMQ's dp4a on the CUDA cores; decode is unchanged. The launcher checks each shape and falls back to MMQ whole-path from the first one it cannot run, so a device or format outside the covered set (the native packs' IQ3_XXS / IQ3_S / IQ2_S gate-up and IQ4_NL / Q2_0 down products, K a whole 256 values) costs nothing. Maya-M on 2x Tesla V100-32GB: prompt 2.6K tokens 8.18 -> 7.30 s (+11.6%), 7.8K 12.63 -> 11.90 s (+5.8%), 20K 26.14 -> 24.3 s (+7%); decode unchanged (~50 ms/token either way). The outputs differ from MMQ's within FP16 weight rounding and FP32 accumulation order (checked against a double reference over the same FP16 weights by the `pf_wmma_parity` test, max error <= 2e-5 of the matrix's max magnitude) |
| `SAGUARO_GLM_USAGE` | off | a file to keep your expert usage in between starts (written after every request; the warm-up then loads your experts ahead of the expert profile's). Off, a start goes by the expert profile alone (below); a pack's old `expert_usage.txt` is no longer read unless this names it |
| `SAGUARO_GLM_SLOTS` | 4 | conversations kept aside on the SSD, so switching back to one doesn't re-read its prompt; `0` = off |
| `SAGUARO_GLM_SLOT_FAST` | on | how a conversation's save is written: the slot's state is copied out of every part at once into a host image (pinned while `SAGUARO_GLM_SLOT_FAST_PIN_MB` - 4096 - has room, else malloc'd and double-buffered), and one background thread writes the file (a temporary name, renamed when whole; a conversation taken back waits for its write, and the exit flushes what is queued - at most `SAGUARO_GLM_SLOT_FAST_QUEUE_MB`, 8192, inside the server's quit). The same bytes move: only who copies them, and when, changes - a restored conversation answers as before, and a switch's time to first token loses the save's seconds (small saves 115-168 ms -> 7 ms warm, ~0.9 s/GB). `0` = off: the save runs on the serve thread, as before |
| `SAGUARO_GLM_PREFIX_CUT` | `1` (on with the slots) | with the slots on (one or several conversations): a prompt read also ends a call at the end of its system prompt (the first user turn, at least `SAGUARO_GLM_SLOT_MIN` tokens, 64 past where the read starts; a short first question after it goes through the token path) and keeps the state there in a slot of its own - another conversation with the same system prompt and tools (a new conversation of the same client, another request of the same kind) restores it and reads only the rest, as the one-conversation path does through its checkpoints. Once per system prompt; such a slot goes only as the least recently used, after a restart with `SAGUARO_GLM_SLOT_KEEP` too. A restored read gives the same tokens as a read from token 0 with the cut; the cut itself moves a chunk boundary of that read, so a greedy answer can differ from a read without it (as `--prefill N` can). `0` = off (no cut) |
| `SAGUARO_GLM_SHARED_SLOTS` | `1` | `0`: the shared slots and `gt=` off - the system prompt's slot only without checkpoints, the snapshot by `SAGUARO_GLM_SNAP_GEN`, as v1.1.48 (an on/off comparison) |
| `SAGUARO_GLM_SNAP_GEN` | `0` | when the server does not say where the reply opens (`gt=`); `1`: where the snapshot (the state the next turn continues from) stands: before the prompt's generation prompt (its trailing `<|assistant|>`, then `<think>` or `<think></think>`) instead of before its last token. The next prompt of the conversation then continues it whatever came of the answer: the answer itself as before, nothing (an answer the client cancelled and sends again with a new message after it, without the cancelled answer), or the same prompt again (it reads 2-3 tokens). Before, a cancelled answer's next prompt left the snapshot at its `<|assistant|>` and, once another conversation had taken the model, read its whole prompt again. Opt-in: the prompt's last 2-4 tokens then go through the token path instead of the batched one, so a greedy answer can differ from one with the default. `0` = before the last token |
| `SAGUARO_GLM_KEEP_CANCELLED` | `1` | a prompt read the client cancelled (it went away, or gave up waiting) keeps what it read: the prompt path stops every part at the same chunk boundary and that state becomes the snapshot (with one or several conversations, pictures too); failing that, the longest checkpoint of that prompt the read reached, so the same prompt sent again reads only the rest, and a conversation that runs in between sets it aside in a slot. With one conversation the cancel is also seen between two calls of the read (a call of one chunk never asked for it, so the read went on to its end). The checkpoint fallback: text prompts only; `SAGUARO_GLM_KEEP_CANCELLED_EXACT=0` keeps only that (as v1.1.48). `0` = the state is dropped and the next prompt reads from token 0, as before |
| `SAGUARO_GLM_CKPTS`, `SAGUARO_GLM_CKPT_EVERY` | 4, 16384 | checkpoints of the conversation in the model at earlier positions than the one the next turn continues from, in RAM (~150 MB each for GLM-5.3-Flash): at the end of the system prompt (the first user turn), at the start of the prompt's last turn, and every `_EVERY` freshly read prompt tokens (`0` = none of these), where at least 512 fresh tokens lie before. A prompt that leaves the conversation earlier - an edited or replaced last message, another chat with the same system prompt and tools, a client that rewrote an older turn - restores the longest checkpoint it starts with and reads only the rest, where it read everything from token 0 (`glm checkpoints` in the engine log). At most `SAGUARO_GLM_CKPTS` (up to 16; `0` = off), the least recently used replaced; one conversation at a time (not with `--parallel`), text prompts only. With the disk slots on - also with several conversations, where the in-RAM checkpoints are off - a prompt read also stops at the end of the system prompt and where it parts from a kept conversation (an agent's sessions that share their instructions), each kept as a shared slot that the next conversation starting there takes back; and a request's state is kept before its reply's opening (the server's `gt=`), so the next turn continues it even after that answer was cancelled or dropped from the history. Measured 2026-10-15 (Maya-L split, 8192-token chunks, a 100,535-token fresh read): `_EVERY` is also how many pieces the read is cut into, and every piece pays a fixed ~14.6 s fill beside ~6.5 s a chunk, so fewer pieces is straight wall time - 16384 cut that read into 5 pieces (49152 + 16384x3 + 2230) read in 148.8 s, 32768 into four (32768x3 + tail) in 134.9 s (-9.3%), `0` into one of 13 chunks in 93.2 s (**-37.4%**) |
| `SAGUARO_GLM_MULTI_CKPTS` | `0` (off) | `--parallel` above 1: `1` keeps the conversation checkpoints above for each conversation at once (#711) - in its own context, with its sequence state, so a request that leaves its conversation before the snapshot's position (an edited or regenerated last message, a cancelled answer sent again without it, a client that rewrote or trimmed an older turn) restores the longest checkpoint it starts with and reads only the rest, where it read from the system prompt's slot (`SAGUARO_GLM_PREFIX_CUT`) or from token 0. A request goes to the idle context whose snapshot or checkpoint it extends furthest, else the least recently used one, as before. Each context keeps up to `SAGUARO_GLM_CKPTS` (fewer when the contexts are many: 32 in all, ~150 MB of RAM each for GLM-5.3-Flash - 2.4 GB for four conversations at the default 4); the periodic ones (`SAGUARO_GLM_CKPT_EVERY`) stay off here unless that is set, since each one ends a prompt-path call while the others wait to decode. The system prompt's slot is still kept (another context restores it). Text prompts only |
| `SAGUARO_GLM_SLOT_MIN`, `SAGUARO_GLM_SLOT_GB`, `SAGUARO_GLM_SLOT_DIR` | 1024, auto, `<pack>/slots` | the shortest conversation kept aside (tokens, down to 1), the folder's total size on disk (`auto`: the folder's use plus the free space less the 16 GB floor; a number of GB still caps, `0` is off), and the folder |
| `SAGUARO_GLM_SLOT_ANY_SPLIT` | `1` | a slot loads onto whatever layer split runs now (each layer's state to the GPU that runs it); `0`: only onto the split that wrote it, as v1.1.48 |
| `SAGUARO_GLM_SLOT_KEEP`, `SAGUARO_GLM_SLOT_DAYS` | off, 7 | `1`: the kept conversations outlive the engine - the folder is not emptied at start (a slot is kept when its `.meta` names this model, engine version and pack, else removed), the conversation in the model is kept when the engine ends, and a slot unused for `SAGUARO_GLM_SLOT_DAYS` days is removed. With a supervisor that stops the model when it idles (llama-swap), the next request after a restart reads only its new tokens (a 4K-token conversation back in 0.2 s instead of re-read) |
| `SAGUARO_GLM_SEQS`, `SAGUARO_GLM_SEQ_CTX` | 1, the context | the first is `--parallel` (above): n conversations at once, n sequence states - the first for the whole context, the others for `SAGUARO_GLM_SEQ_CTX` tokens. On a split a token of each goes through the GPUs one behind the other, so every GPU works on a different conversation (4x RTX 4090, Maya-S24: 110 tok/s alone, 132 in all for two, 225 for four); each extra state takes its size from the expert pool (three at 64K: 3.5 GB) |
| `SAGUARO_GLM_SPLIT_ROWS` | `0` (off) | Multi-GPU decode only: `1`–`8` batches up to this many concurrent requests on each part. Each group shares dense weight reads while sequence-specific attention and routed experts remain per-request; groups pipeline across the split. Each part allocates row activations before sizing its expert pool (about 8 MiB per GPU). Unset or `0` preserves the existing pipeline. On four RTX 4000 Ada GPUs with Maya-M and eight requests, `2` measured 94.5 tok/s aggregate (+27% over the 74.42 tok/s legacy median); larger groups were slower. Single-request decode and prefill stayed within ±5% in the matched check. |
| `SAGUARO_GLM_EVEN_GROUPS` | `0` (off) | With `SAGUARO_GLM_SPLIT_ROWS` = k: `1` cuts the running requests into max(2, ceil(n / k)) groups of near-equal size (k at most) instead of filling groups of k in turn, so k or fewer requests no longer make one group that leaves every GPU but one idle (with k = 4: two groups of 2 at four requests, two of 4 at eight). The groups are sized from all running requests, so a group that comes back from the split is not cut again. The multi bench's split-rows path uses the same groups |
| `SAGUARO_GLM_SKIP_EMPTY` | `0` (off) | Batched decode steps (`--parallel`: one GPU, or a split with `SAGUARO_GLM_SPLIT_ROWS`): `1` leaves out each row's disk-miss wait, PCIe fetch and CPU-lane wait in a layer whose every expert is in VRAM (as of the last tier update), and elsewhere runs the wait and the fetch as one launch. It changes which launches run, not their arithmetic. The single-request token path is unchanged (`SAGUARO_GLM_RESIDENT_SKIP` is its whole-model version) |
| `SAGUARO_GLM_GROUP_EXPERTS` | `0` (off) | Batched decode steps: `1` routes every row of a step's group first and runs each distinct routed expert once for all the rows that chose it (the verify window's batched MoE), with one merged CPU-lane request per group on the part's own CPU pool, instead of each row's whole MoE in turn. Each row's output is meant to be the per-row kernels' bit for bit (`glm_moe_rows_test` checks the kernels). Takes 8 scratch expert slots per extra row of a group (k - 1 rows on a split, `--parallel` - 1 on one GPU) and the verify window's buffers from VRAM before the expert pool is sized |
| `SAGUARO_GLM_ROWS_BATCH` | `0` (off) | Batched decode steps (`--parallel`: one GPU, or a split with `SAGUARO_GLM_SPLIT_ROWS`): `1` launches the rows' residual mixing (hc, the grid-barrier kernel: each row's blocks in one grid while they all fit resident, else one launch a row) and KDA prep + recurrence once for all the rows instead of once a row. Each row has its own scratch and runs the same device functions as the per-row kernels (`glm_rows_kernels_test` compares the kernels bitwise on random inputs); fewer launches mean a faster batched step. Short-context requests have given the same greedy tokens as without it, but a long-context request's greedy answer can differ - compare on your own prompts before relying on exactness |
| `SAGUARO_GLM_ROWS_ATTN` | `0` (off) | Batched decode steps: `1` runs a DSA layer's attention for all the rows of a step in one launch (each row over its own conversation's cache, resident or KV-streamed) instead of one launch a row: one row's split attention fills only 64 thread blocks, so a launch a row leaves much of a large card idle, and those launches can be a large share of a batched step's GPU time. The query and output projections of all the rows go in one launch too (the verify window's batched MLA), and so do the rows' indexer selections (one 1,024-thread block a row instead of a launch a row). Each row's output is the per-row path's bit for bit (`glm_rows_attn_test`: 2-16 rows, mixed contexts, resident and streamed caches, FP16 and INT8 latents; the selections cell for cell). Needs the tensor-core attention (NVIDIA compute capability 8.0+, kv_lora 512; elsewhere the rows run one by one); a `SAGUARO_GLM_MULTI_MTP` window's rows of one conversation on a KV-streamed layer resolve their cells in one call (each row's own resolve could evict a block the row before it reads). Takes per row its q, context and selection buffers the launch's partials and each row's indexer scores (~30 MB a GPU at 16 rows and a 512K context) from VRAM before the expert pool |
| `SAGUARO_GLM_ROWS_SMALL` | `0` (off) | Batched decode steps: `1` launches more of the per-row small kernels once for all the rows. With `SAGUARO_GLM_ROWS_ATTN` on, these are the DSA indexer's scores (each row's blocks on its own grid row) and the KV-streaming resolves (each conversation's own map, one block each, then one copy launch). Everywhere a group's routed experts are grouped (`SAGUARO_GLM_GROUP_EXPERTS`), the grouping runs with a thread an entry instead of one thread for all 128 entries. Each row's results are the per-row kernels' value for value (`glm_rows_attn_test`) |
| `SAGUARO_GLM_MULTI_MTP` | `0` (off) | With `--parallel` and batched steps (`SAGUARO_GLM_SPLIT_ROWS` on a split, or one GPU), the NextN (MTP) block loaded (no `SAGUARO_GLM_NO_MTP`): `1`-`7` drafts per request and step. Each running request's step carries a verify window - the token it feeds and up to that many drafts the NextN block made for the positions after it - as consecutive rows of its group; the head picks a token for every row, the rows up to the first draft that differs from what was written are kept, and where a draft missed the recurrent (KDA) states go back to a copy taken before the window and the kept rows are replayed. The NextN block then writes its cache for the kept rows and drafts the next window from the last kept row. The kept tokens are meant to be the ones the batched step without drafts writes for the same samples, with the same other settings (`SAGUARO_GLM_ROWS_BATCH` and the rest) in both: a draft is kept only where it equals the model's pick at its position, and after a miss the recurrent states are those of a step that never saw the rejected drafts. Which experts a step computes in VRAM or on the CPU lane follows the expert tiers' timing, which can differ between two runs, so a long greedy answer can still come out different - compare greedy answers on your own prompts before relying on exactness. A request alone still takes the speculative decode (`SAGUARO_GLM_MULTI_SPEC=0`: the windows then). Takes per request and GPU a copy of its recurrent states and its window's KDA inputs, and wider row buffers, before the expert pool; the NextN block's experts sit on the last GPU. The drafts run as batched rows of the NextN block, its weights read once for all requests (`SAGUARO_GLM_MULTI_MTP_DRAFT_ROWS=0`: each request's draft steps through the single-token block in turn) |
| `SAGUARO_GLM_MULTI_MTP_ROWS` | 16 | With `SAGUARO_GLM_MULTI_MTP`: a group's rows at most (8-16); the longest windows give up drafts first when a group's windows do not fit. With `SAGUARO_GLM_GROUP_EXPERTS`, rows past `SAGUARO_GLM_SPLIT_ROWS` group their experts only while every expert is in VRAM (else one row at a time) |
| `SAGUARO_GLM_MULTI_MTP_MAX` | 4 | With `SAGUARO_GLM_MULTI_MTP`: the windows only while this many requests or fewer run (more: the batched steps without drafts, which keep every GPU busy already - a window's extra rows then cost about what they save); `0` = always |
| `SAGUARO_GLM_MULTI_MTP_VOCAB` | on | With `SAGUARO_GLM_MULTI_MTP`: the drafts' head runs over the draft vocabulary (the one-GPU MTP decode's); `0` = the whole head |
| `SAGUARO_GLM_ROWS_ELASTIC` | `0` (off) | Batched decode steps (`--parallel`: one GPU, or a split with `SAGUARO_GLM_SPLIT_ROWS`) and `SAGUARO_GLM_MULTI_MTP` windows on the elastic contexts (`SAGUARO_GLM_ELASTIC`, on by default): `1` backs the elastic context memory under the positions the batched rows write, the way the single-token path does for its one (they bind no sequence and run no `fast_layers`, so without it a step is safe only while the conversation's last token-path step backed ahead of it - a window writes its rows, the NextN block's cache rows and its draft chain past the request's position). A step backs through its last written position plus the grow window (`SAGUARO_GLM_ROWS_ELASTIC_GROW`, see there; the rules: `saguaro/core/mtp_rows.hpp`), with `SAGUARO_GLM_MULTI_MTP` on the scheduler keeps that much budget per running request before it issues a window, and with `--kv-streaming` the rows register the host copy's rows to the same position. A `glm rows elastic:` stderr line counts the grows. Off: the rows paths leave the elastic backing exactly as they found it |
| `SAGUARO_GLM_ROWS_ELASTIC_GROW` | 16 | With `SAGUARO_GLM_ROWS_ELASTIC`: the grow window - a rows grow backs this many positions (0-4096) past what its rows write, so a budget-tight card, where the context's own 256-position backing step does not fit and one grow maps exactly what is asked, maps a window's granules once per window instead of one position's every step (`0` = ask exactly what the step writes: a grow on every batched step). The wider ask is taken only where the elastic budget pays for it at that moment, so it never turns a step the exact ask could back into a refused one |
| `SAGUARO_GLM_VISION_MMPROJ` | the config's `vision.mmproj` (set by the server) | The picture tower file a saved conversation that holds pictures is bound to (its name + size); after the file changes such a slot is kept but read again, text-only slots stay reusable. Empty: picture slots carry no tower, as before F4 |
| `SAGUARO_GLM_PREFILL_INTERLEAVE` | unset (off) | `--parallel`: `<tokens>[,<rounds>[,cut]]` reads a new prompt in pieces of about `<tokens>` (256 at least) while other requests are running, and between two pieces each running request decodes `<rounds>` (1) more tokens, so a long prompt no longer stops every other conversation for its whole read. By default a piece is a whole number of the chunks the uncut read takes, and each call is cut in exactly those, so the chunk boundaries are the uncut read's; `,cut` takes pieces of exactly `<tokens>` in chunks of their own (shorter stalls; the chunk sizes change the prompt's numerics, as `--prefill N` does). Not bit-exact either way: each piece lends and returns the expert pool's tail, and the decode steps between pieces fetch and promote experts, so which experts a chunk finds in VRAM, staged or on the CPU lane can differ from the uncut read, and with it the order the experts' outputs are summed in. Every piece fills and drains a split's pipeline, and where experts stream from RAM the decoders re-fetch between pieces what each piece's loan set aside, so the read takes longer. A STOP or PAUSE for the request being read ends its read alone. Prompts with images are read whole. With nothing else running the prompt is read in one call, as before (`SAGUARO_GLM_PREFILL_INTERLEAVE_ALWAYS=1`, a test, cuts it anyway) |
| `SAGUARO_GLM_PREFILL_GAPS` | unset (off) | A split with `SAGUARO_GLM_SPLIT_ROWS`: `<percent>[,<max gap ms>]` lets the running requests decode while a new prompt is read - at the read's chunk boundaries (every part idle, the pipeline and the uncut read's chunk boundaries kept, the expert pool's tail still lent) and once before the read - for about `<percent>`% of the time (1-90; a gap is percent / (100 - percent) of the stage before it, one decode round at least, `<max gap ms>` (4000) at most). With every expert in VRAM the read takes about that share longer, and a running request waits about one pipeline stage instead of the whole read. A round is one token for every running request whatever the budget, so where experts stream from RAM or disk a round inside the loan can take longer than the stage; a gap that overruns `<max gap ms>` ends the gaps of that read (one stderr line says so). Text prompts only; not with `SAGUARO_GLM_PREFILL_CALC` or the dual-link prompt; one GPU or no split rows: off (one stderr line). Inside a gap no expert-tier update runs; a request paused there keeps its state, taken once the read is over. Not bit-exact: a gap's decode can move experts into the card's spare slots, so a later chunk can find other experts resident, staged or on the CPU lane than the uncut read and sum their outputs in another order - greedy answers of long-context requests can differ from the setting off. Takes precedence over `SAGUARO_GLM_PREFILL_INTERLEAVE`. A gap at a chunk boundary runs once the budget earned since the last gap is half a decode round (the last gap's) or more - else that stage adds to the next boundary's - so short chunks (`SAGUARO_GLM_PREFILL_MIN_CHUNKS`) keep about the share (`SAGUARO_GLM_PREFILL_GAP_CREDIT=0`: a gap at every boundary, a round at least each) |
| `SAGUARO_GLM_PREFILL_MIN_CHUNKS` | unset (off) | A split: `<n>[,<min tokens>]` cuts every prompt-path call into `<n>` chunks at least (1-8), none shorter than `<min tokens>` (512; 256 at least), so the parts pipeline a read that fits in one chunk. Such a read - most of a long tool-using conversation's: a turn on a restored conversation, the rest after a restored system prompt - otherwise runs on one GPU after the other, each idle half the time; in `<n>` chunks each part works `n / (n + parts - 1)` of it (two GPUs: 2 chunks 67%, 3 75%, 4 80%), against a fixed cost per chunk (every MoE layer's routes go to the host for its plan, every expert's weights are read once a chunk) and fewer rows per GEMM. Longer reads keep as many chunks as the largest chunk needs if that is more. Choosing `<n>`: EXL3 experts with at most `SAGUARO_GLM_EXL3_MMA_ROWS` (64) rows in a chunk go through the tensor-core kernels, whose cost grows with the rows, while busier ones are reconstructed to FP16 once a chunk - so chunks of up to ~2K tokens cost about the same per token whatever their size, and cutting a read of 1-4K tokens into them is nearly free, while cutting a long one into chunks under ~2K trades the reconstruction's fixed cost for the kernels' higher one per row: `4` (512 tokens at least) is a good start; more chunks than that, or chunks under 512 tokens, add fixed costs (and decode gaps) for little. With `SAGUARO_GLM_PREFILL_GAPS` a cut read has a decode gap at each boundary that is due (see there). The read is no longer one chunk, so `SAGUARO_GLM_PREFILL_CALC` (one-chunk prompts only) never applies to a cut call. Not bit-exact: the chunk length changes the prompt's arithmetic, as `--prefill N` does (the mixer's sub-batches, the experts' row groups, the order partial sums are added in) - greedy answers can differ from the setting off. One GPU: no effect |
| `SAGUARO_GLM_MULTI_ROOM`, `SAGUARO_GLM_MULTI_SPEC` | 16384, on | with `SAGUARO_GLM_SEQS`: the room a conversation state must leave after a prompt (a longer prompt waits for the first, large state; max tokens are cut to the state), and whether a request alone uses the speculative decode |
| `SAGUARO_GLM_MULTI_BOUNDARY_READ` | 0 (off) | N tokens a conversation decodes between tier updates while a prompt is read beside (the Reader; nothing decodes during an in-thread read): each update then waits on the read's queued chunk, so a larger N than the tier-boundary cadence (32, pinned since 1.4) spares the read |
| `SAGUARO_GLM_PREFILL_FG` | off | with `SAGUARO_GLM_SEQS`: `1` = a prompt that arrives while others decode stops them until it is read (the old behaviour). Off: it is read on a thread and a stream of its own (the decode's stream has the priority), the others go on decoding; one prompt at a time, a request that arrives meanwhile waits |
| `SAGUARO_GLM_PREFILL_BESIDE` | 1024 | a prompt read beside a decode uses chunks of at most this many tokens (`0` = the full chunk): a running kernel is not interrupted, so smaller chunks let the decode in between more often (and the prompt borrows less of the expert pool); the read is slower for it |
| `SAGUARO_GLM_PREFILL_BESIDE_STREAM` | 1024 | the same chunk rule for a read beside a decode under `--kv-streaming` (`0` = the full chunk): under streaming every chunk also copies the read's host rows into the stage over the PCIe link the decode's resolves use, so the streamed read's chunk cost differs from the unstreamed one's and gets its own knob; an unstreamed read takes `SAGUARO_GLM_PREFILL_BESIDE`. The chunk a read chose is said once in its start line (`glm multi: request N reads M prompt tokens beside K decoding (chunks of C)`) |
| `SAGUARO_GLM_ELASTIC`, `SAGUARO_GLM_ELASTIC_KV_GB`, `SAGUARO_GLM_ELASTIC_POOL`, `SAGUARO_GLM_ELASTIC_STEP`, `SAGUARO_GLM_ELASTIC_KEEP` | on (`0`: off), 0.25 (pool on) or one context, on, 4096, 1 | CUDA's virtual memory, and ROCm's too since 1.2.7 where the HIP build has `hipMemCreate` / `hipMemMap` (a build without them keeps the state static and reads `0`-style asks only): ON by default since 1.2.5 - every conversation state (`SAGUARO_GLM_SEQS`) reserves the whole context and backs its context-sized DSA caches as it fills, `_STEP` positions at a time, out of a budget per card (`_KV_GB`; `SAGUARO_GLM_SEQ_CTX` is not used), so a context that is not in use costs nothing; `0` turns it back off. Works with `--kv-streaming` since G21: the streamed caches then live in the reservation too - the resident window's latent rows are the VRAM ring (backed slot by slot as the conversation resolves them, its clock capped at what is mapped), and the context's rows are the host copy's granules, pinned as written. With `_POOL` (default) the expert pool backs its slots granule by granule: when the budget is short the coldest layer tops give their slots to the contexts, idle contexts first giving theirs back (to a slot); when the engine is idle the contexts beyond the `_KEEP` most recent go to slots and the experts take their room back |
| `SAGUARO_GLM_PROMOTE` | 8 | when the CPU computes every RAM-tier expert (it beats the PCIe link), experts moved between VRAM and RAM in the background per token, so VRAM follows what you use; `0` = off |
| `SAGUARO_GLM_PROMOTE_MIN` | 0 | a fetched expert is kept in VRAM only when its aged route count is at least this. `0` or `1` is the old rule (keep it whenever a spare is free). A flat route table promotes one-off experts and then evicts them; `6` stopped that churn on one 4090 D with 128 GB of RAM; with little RAM it costs (2x V100, 30 GB: 29.6 -> 28.3 tokens/s) |
| `SAGUARO_GLM_PROMOTE_FILL` | 24 | while VRAM has free expert slots (after a prompt gives back what it borrowed), up to this many of the hottest RAM-tier experts are copied into them per token (several per layer) instead of `SAGUARO_GLM_PROMOTE`; `0` = the same pace as the moves. The refill runs whatever the CPU lane's plan (the moves between VRAM and RAM only with the all-CPU plan): on nine GPUs whose 5060 Tis send one of 7-8 RAM-tier experts over PCIe, ~13% of VRAM used to stay empty after a long prompt |
| `SAGUARO_GLM_VRAM_EVICT` | `lru` with one conversation, `least` with several | a layer's spare is refilled by evicting its least recently used expert; `least` (or `0`) evicts its least-used by the aged counts instead, recency breaking ties (the rule until this became the default). `live`: `lru` while at most one request runs, `least` while several (a request alone under `SAGUARO_GLM_SEQS=8` then evicts as with one conversation). With `live`, `SAGUARO_GLM_VRAM_EVICT_SOLO_AFTER=<n>` (or `<t>s`) switches to `lru` only after n decode steps on the first GPU (or t seconds) with at most one request, back to `least` at once when a second one comes; `SAGUARO_GLM_VRAM_EVICT_LOG=<n>` logs the cumulative VRAM expert hits every n steps (100 under `live`, any rule when set). With several conversations at once (`--parallel`) the default stays `least`: they take turns, and the recency let the latest one's experts push out what all of them use. It matters as much as experts are promoted (fetched over PCIe rather than computed by the CPU lane): Maya-S over 3x Tesla V100 16 GB (62 GB of RAM, an NVMe tier, one conversation at 128K), interleaved `--bench` runs, decode 24.8 -> 26.1 tok/s; Maya-L on an RTX 3090 + 3060 with a RAM tier and an NVMe tier, decode at 21K +2.6% (VRAM hits 54.5 -> 55.9 %); Maya-M there with `SAGUARO_GLM_CPU_PLAN=012234567` (one PCIe fetch a route at most) unchanged |
| `SAGUARO_GLM_DEMOTE` | off | `all`: an expert evicted from VRAM always moves into the RAM tier (the RAM tier's own victim leaves by `SAGUARO_GLM_RAM_EVICT`), instead of only when its aged count beats the RAM tier's least-used. The routes come back to recently evicted experts, and a dropped one is read from the disk again. It matters when the experts spill to the disk and the RAM tier is larger than the VRAM pool; pair it with `SAGUARO_GLM_RAM_EVICT=lru`. GLM-5.3-Flash UD-IQ3_XXS on 2x RTX 5090 with 8 GB pools and a 50 GB RAM tier: decode 16.1 -> 18.7 tok/s alone and 19.2 with `SAGUARO_GLM_RAM_EVICT=lru` (which alone leaves it at 16.2), disk 0.305 -> 0.236 / 0.225 GB a token (five prompts, every one faster); with a 20 GB RAM tier (VRAM-heavy) unchanged (26.2 / 25.8). The answers are the same as without it except for which experts the CPU lane computes |
| `SAGUARO_GLM_ADMIT` | off | `all`: a decode's disk read that finds no free RAM-tier slot takes the slot of the least recently used RAM expert of a layer the token has already passed, instead of landing in staging and being dropped after its route (the boundary otherwise keeps `SAGUARO_GLM_RAM_FREE` slots free a class for reads; reserving more leaves them empty). Pair it with `SAGUARO_GLM_DEMOTE=all` and `SAGUARO_GLM_RAM_EVICT=lru`. Where experts spill to the disk: GLM-5.3-Maya-XS on 2x RTX 5090 with a 60 GB RAM tier, the three together decode 9.7 -> 11.7 tokens/s (disk 55.4 -> 39.7 reads a token), and with `SAGUARO_GLM_ROUTE_AFFINITY=0.05` 20.4 -> 22.0; at `=0.2` (Turbo) a wash. Only where experts sit changes: with `SAGUARO_GLM_CPU_LANE=0` the answers are bit for bit the same |
| `SAGUARO_GLM_CONV_EXPERTS` | off | `1`: the VRAM experts are allocated over the live conversations (several-conversation serve). Each running or OPEN conversation's top `SAGUARO_GLM_CONV_FLOOR` (16) experts a layer are kept (the floor), and the rest of a layer's slots (minus `SAGUARO_GLM_CONV_SLACK`, 4) go by score: its decode shares at weight 1 while it runs, `SAGUARO_GLM_CONV_W_OPEN` (0.25) while open, plus `SAGUARO_GLM_CONV_EPS` (0.1) times the global share. A conversation is OPEN for `SAGUARO_GLM_CONV_OPEN_S` (5) seconds after its last request (a conversation = prompts that extend one another past the system prompt). Victims go lowest level first, then by the eviction rule. Recomputed at each admission and end, and every `SAGUARO_GLM_CONV_TICK_S` (2) s. Once closed: `SAGUARO_GLM_CONV_W_CLOSED` (shares at that weight) and `SAGUARO_GLM_CONV_RECALL_CAP` (its recalled experts a layer kept as floor), both halving every `SAGUARO_GLM_CONV_HALF_S` (60) s, both 0; `SAGUARO_GLM_CONV_CLOSED_FLOOR=<n>`: a closed conversation keeps its own top n a layer as floor, n halving every `_HALF_S` (at most `_FLOOR` a layer for all of them, the most recent first). `SAGUARO_GLM_CONV_PREFETCH=1`: the allocation's missing experts come up from the RAM tier, highest level first, on their own stream. This never blocks: a boundary's moves wait for an idle copy stream at `_RATE` (275/s a card; `_READ_RATE` 64 beside a prompt read; `_BURST` 32), up to `_KICK` (64) more at a prompt read's start, and over a resident only `SAGUARO_GLM_CONV_CHURN` (4) levels lower. `SAGUARO_GLM_CONV_PROTECT=1`: the allocation only protects the open conversations' floors and orders the preload; every other victim is plain `lru`; `=live`: the same, but `least` (the aged counts) for them while two requests or more run. `SAGUARO_GLM_CONV_PAIR=1`: a preload's demoted victim hands its slot straight to the layer's best missing expert. `_READ_RATE=0` / `_KICK=0`: no preload while a prompt is read. `SAGUARO_GLM_CONV_OPEN_S` without `_EXPERTS`: `VRAM_EVICT=live` takes `lru` only while no other conversation is open. `SAGUARO_GLM_VRAM_EVICT_LOG_S=<s>`: the VRAM hit counter line every s seconds too |
| `SAGUARO_GLM_ROUTE_DUMP` | off | `<dir>`: each request's routed (layer, expert) counts in `<dir>/routes-*.txt` (prompt P lines; decode D lines are its OWN sequence's routes - every decode route is tagged with its row's sequence, so requests decoding together are not blended), `<dir>/prompt-chunks.txt` (each prompt chunk's counts per layer, timestamped, by sequence), `<dir>/timeline.txt` (every second, each running request's own decode routes since its last line), `<dir>/slots.txt` (each layer's VRAM expert slots). `SAGUARO_GLM_COPY_PROBE=<n>`: every `SAGUARO_GLM_COPY_PROBE_S` (20) s, n RAM-tier experts copied to a scratch buffer beside the decode and the pinned RAM -> VRAM rate logged (measurement) |
| `SAGUARO_GLM_CONV_UNION` | off | with `SAGUARO_GLM_CONV_EXPERTS=1`: the VRAM target a layer = the top slots (minus `_SLACK`) of the weighted union of the live conversations' own decode routes (the per-row route tags, halving every `_UNION_H_S`, 30) plus `_UNION_BETA` (1) x the global aged share / (1 + the conversation's tokens / `_UNION_TOK0`, 50), weighted 1 while it decodes or reads, then halving every `_UNION_IDLE_HALF_S` (5) s idle, 0 after `_UNION_DROP_S` (35) s; re-published every `_TICK_S` and at each admission / end; `SAGUARO_GLM_CONV_PREFETCH` moves the delta. The target a layer is the top min(main slots, the elastic pool's mapped slots) - `_SLACK`; a move only displaces a resident outside the target; a conversation's counts are its own sequence's from its first token (nothing of its read); needs `SAGUARO_GLM_CONV_EXPERTS=1` (both read as integers). `_PREFETCH_DT_MAX` (1 s): the time a boundary credits at the rate; `_PREFETCH_INFLIGHT` (128): under the union the moves in flight, checked before every move (each prompt read's lending and each elastic give waits for them) |
| `SAGUARO_GLM_CONV_SHADOW` | off | with `SAGUARO_GLM_CONV_EXPERTS=1`: each conversation keeps its own lru set (its sequence's decode routes, by the per-row route tags); at every tier boundary each layer's target = the top min(main slots, the elastic pool's mapped) - `_SLACK` of the running conversations' sets merged by recency rank (a conversation with none: the aged counts); a paused conversation's set freezes and is its target when it resumes. `SAGUARO_GLM_CONV_PREFETCH` moves the delta (hottest first, its own stream, never while a prompt reads with `_READ_RATE=0`, the in-flight cap per move); only residents outside the target are displaced. Composes with the tier-boundary cadence (32, pinned since 1.4) |
| `SAGUARO_GLM_IDLE_PREFETCH` | off | `1`, with `SAGUARO_GLM_CONV_PREFETCH`'s target (`CONV_EXPERTS`' allocation or `CONV_SHADOW`'s): the card's service thread streams the target's RAM-resident experts over the link while the link is idle - its route ring quiet 200 ms (the card computes, or nothing runs between turns, where no boundary fires and the boundary preload therefore moves nothing) - but not at deep idle (`SERVICE_DEEP_S` past: the gate's ~10 wakeups a second stay work-free). The boundary preload's conservative half: a FREE slot only (never a resident's - a route may read it mid-token), no table edit (the expert goes live at the next boundary's landing step; a route fetching it first keeps its RAM entry and the landing's duplicate rule frees the later copy), never beside a prompt read (its fetches own the link) and not while the lending holds the moves. The card's one link bucket, shared with the boundary arm: `_RATE` (default `CONV_PREFETCH_RATE`, 275/s) up to `_BURST` (default `_BURST`, 32), `_MAX` (8) hands a pass and `_LAYER` (2) of one layer, a look every `_MS` (10) ms, `_LOG` (512) copies a line (the moves ride `CONV_PREFETCH`'s counters, so its `glm conv: rN end: preload ...` line counts them too; card test owed, answers unchanged by construction) |
| `SAGUARO_GLM_TAB_ZC` | off | the boundary's expert-table update kernel reads its pinned buffers in place instead of copying them first: the copy no longer queues behind background expert moves on the copy engine (a boundary waited up to ~3 ms beside `SAGUARO_GLM_CONV_PREFETCH`) |
| `SAGUARO_GLM_SPEC_TAIL_THREAD` | off | the spec decode (a split into head and tail parts): a second host thread enqueues the tail's next position, so the head's next pass is not queued behind it (the head waited ~9 ms a step for the tail's enqueue); not with `SAGUARO_GLM_SPEC_CANCEL` |
| `SAGUARO_GLM_CONV_SHADOW_CHECK` | 0 | debug: the first N shadow targets of each card also sort the clocks and compare with the incrementally kept order; a line every 256 targets with the count that differ |
| `SAGUARO_GLM_MV_RDNA` | AMD: on for the Ryzen AI Max APUs (gfx115x) | the decode's dense GEMVs (the Q6_K and BF16 projections) in one RDNA3 kernel that keeps two blocks' loads in flight, bit for bit the original kernels' (Radeon 8065S, Maya-S: decode +3.1%); `1` = on any gfx11 (an RX 7900: not measured yet), `0` = off. The engine logs once per GPU which ran (`glm mv: CUDA<n> dense GEMVs on the RDNA3 kernel / original kernels`). NVIDIA: no effect |
| `SAGUARO_GLM_MTP_GGUF` | the model's own | two GPUs or more: a GGUF holding the MTP draft block to draft with - for a model published without one, or a more precise block than its own (`tools/maya_quant/mtp_gguf.py` writes a model's block alone); `SAGUARO_GLM_NO_MTP=1` = no drafting |
| `SAGUARO_GLM_MTP_KEEP` | 2 | two GPUs or more: the draft block computes the experts it is missing from VRAM only among its route's n best-scored ones (CPU lane / PCIe as for any route) and skips the rest - a draft only has to be a good guess, but a rejected one costs the first GPU a redo. `2` drafts better than skipping all and was never slower (2x V100: 82-83% accepted against 76-81%; RTX 3090 + 3060: 19.5 -> 20.6 tok/s); `0` = skip every missing expert, `SAGUARO_GLM_MTP_MISS=1` = fetch them all |
| `SAGUARO_GLM_MTP_DECODE` | on for the Ryzen AI Max APUs (Strix / Gorgon Halo, gfx115x) | one GPU: faster answers where the GPU holds the whole model (a Radeon 8065S, Maya-S: 256-token answers +44-50% to short prompts, +26-27% after 3-8K-token prompts), near-identical answers (a near-tie can differ - [USING.md](USING.md)). `0` = off; `1` = on for one GPU elsewhere (usually slower where experts stream from RAM). Not with `--parallel` or a DFlash2 drafter. Apple Silicon (maya-metal): on when every expert fits in memory, off when they stream from the SSD ([docs/METAL.md](METAL.md)) |
| `SAGUARO_GLM_TRUNK_KEEP`, `SAGUARO_GLM_TRUNK_KEEP_MAP` | unset (8) | **changes the answers** - for a RAM-bound split that would rather be faster: the model's own layers leave out the experts they are missing from VRAM from route rank n on, as the draft block does; `_MAP` = one digit per layer (`8` = every expert). The lowest-ranked experts carry the least weight and are the coldest; GLM-5.3's early layers notice a left-out expert far more than its late ones (keep 5 in one band of layers at a time, Maya-M, KL to the full model on held-out text: layers 3-7 0.040, 23-29 0.012, 30-44 0.002-0.003). RTX 3090 + 3060, decode at 21K: Maya-M 20.0 -> 24.6 tok/s with `_MAP=8888888888888888888888855555554444444444444448` (keep 5 on layers 23-29, 4 on 30-44) and split 28, KL 0.018 (code 0.017), where a uniform `TRUNK_KEEP=7` gives 21.8 at 0.032; Maya-L +25% with the same map and split 27, KL 0.017. The verify windows (DFlash2, the batched window) leave out the same experts as the token path |
| `SAGUARO_GLM_DISK_SKIP_W`, `SAGUARO_GLM_DISK_SKIP_FROM` | off (0, 8) | **an approximation, for experts that do not fit in VRAM + RAM**: a routed expert in neither VRAM nor the RAM tier is left out of the token instead of read from the SSD when its share of the route's weights is below `SAGUARO_GLM_DISK_SKIP_W`, or its rank (0-7, the route's order: score + bias) is at least `SAGUARO_GLM_DISK_SKIP_FROM`. The weight rule leaves out what matters least: a 3090 with 60 GB of RAM and 74 GB of experts on a PCIe 4 NVMe, `--bench` decode 13.3 -> 21.6 tokens/s at `_W=0.12`; KL against the full computation (CPU lane off, 575 tokens): `_W=0.12` 0.12, `_W=0.14` 0.15, `_FROM=6` 0.08, `_FROM=4` 0.11 (Maya-S is 0.43 from FP8; the CPU lane's own arithmetic moves the output by ~0.06). The engine log's `glm skip` line counts the experts left out. Lookahead (`SAGUARO_GLM_AHEAD`) then reads only the ranks a route would wait for |
| `SAGUARO_GLM_MISS_SKIP_W`, `SAGUARO_GLM_MISS_SKIP_FROM` | off (0, 0) | **changes the answers** - for a RAM-bound decode: a routed expert that is NOT IN VRAM and carries less than this share of the route's weights is left out (no PCIe fetch, no CPU-lane work), on layers from `_FROM` on - `TRUNK_KEEP`'s idea by weight instead of rank, so a token routed to one or two strong experts drops more of its light misses than one spread evenly. GLM-5.3's early layers notice it far more than its late ones: keep `_FROM` at about 23 (on every layer, 0.04 already gave KL 0.041 for ~1% speed). RTX 3090 alone, Ryzen 7 9700X, DDR5-3600, `_FROM=23`, full suite (chat / agent tok/s, KL to the untrimmed model on 1,746 tokens): Maya-S24 `TRUNK_KEEP_MAP` stage 4 (`...5555555444...`) 27.4 / 27.3, KL 0.027; 0.12: 29.3 / 27.7, KL 0.037; 0.14: 30.1 / 29.0, KL 0.052; 0.16: 30.9 / 29.6, KL 0.075 (`TRUNK_KEEP_MAP` at the same KL: 29.7 / 28.8). Maya-M stage 4 19.9 / 18.1, KL 0.038; 0.12: 21.3 / 19.5, KL 0.047; 0.14: 21.8 / 21.0, KL 0.060. A request may set its own for a sweep without a restart: `"strata_tune": {"miss_skip_w": 0.14, "miss_skip_from": 23}` (0: off for it) |
| `SAGUARO_GLM_RESIDENT_TOPK`, `SAGUARO_GLM_RESIDENT_SKIP_W` | off (0, 0) | **changes the answers - Turbo**: for a model that fits in VRAM, where the miss skips above have nothing to leave out. A decoded token computes only its `_TOPK` heaviest routed experts (by route weight; the top-1 always runs), and/or drops every routed expert whose share of the route's weights is below `_SKIP_W`, **wherever the expert lives** (VRAM too): a dropped expert is a null plan entry - no fetch, no CPU-lane work, no weight - and the kept weights are renormalised when the model's are (GLM's are). Decode and verify windows only; prefill and the MTP layer stay exact. AMD Strix Halo (Windows, all experts in VRAM), Maya-M-Derisked with MTP, greedy, a three.js page: 33.2 tok/s (Turbo's other settings) -> 34.6 (`_TOPK=6`), 37.0 (5), 38.8 (4), 30.2 (3: the page had a duplicate import and the drafts missed more); `_SKIP_W=0.10` 36.9, `0.20` garbage. Turbo uses `_TOPK=4` |
| `SAGUARO_GLM_SPEC_HEAD` | half the GPUs | more than two GPUs: how many of the split's first GPUs form the head group of the speculative decode - the head group runs the draft's position while the rest finish the current token, as the two halves of a two-GPU split do (4x Tesla T4, Maya-S: decode 14.1 -> 21.0 tok/s against no drafting); `SAGUARO_GLM_NO_SPEC=1` = token by token |
| `SAGUARO_GLM_SPEC_WIN` | three Volta GPUs or more | GLM-5.3-Flash on a split: `1` = the MTP block's drafts go through the pipelined verify window, every GPU of the split on a different token at once; `2` = the batched window (the whole window a GPU at a time); `0` = the two-group speculative decode (`SAGUARO_GLM_SPEC_HEAD`). Unset: `1` on a split of three GPUs or more that are all Volta (compute capability 7.0: Tesla V100, Titan V, Quadro GV100 - upstream #235), `0` on every other split (our Tesla T4s: 7.5, unchanged) and on AMD |
| `SAGUARO_GLM_SPEC_CANCEL` | off | two GPUs (a head group of one GPU): `1` = when the tail's token shows that the draft was wrong, the head's speculative pass for it stops at its next layer (its heavy kernels do nothing, its routes go out empty) and the redo starts at once, while the tail drafts - instead of after the rest of a pass already known to be thrown away. The tokens are the same (greedy, CPU lane and layer map off: three requests identical to the token, 166 cancels in one of them). RTX 3090 + 3060, Maya-M: 5.4-6.5 ms of the first GPU's time saved per rejected draft (greedy, identical text: decode +0.9 to +2.6 %); at 21K with sampling it stayed within the run-to-run noise there (+0.6-1.2 %) - it pays more where the first GPU paces more clearly and more drafts are rejected. With `SAGUARO_GLM_SPEC_SAMPLE=1` the two add up: +5.3 % together on that box (the first GPU's average pass 31.6 -> 30.4 ms) |
| `SAGUARO_GLM_SPEC_SAMPLE` | off | two GPUs or more (the pipelined decode), sampled requests: `1` = speculative sampling - the draft block's draft is DRAWN from its own distribution q (the request's sampler chain on its logits, a Philox stream of its own) and the token is the draft with probability min(1, p/q), else a draw from max(0, p - q): the tokens keep the plain draw's distribution exactly, and a draft stands sum(min(p, q)) of the time instead of p(the draft block's top token). A fixed seed still repeats its answer - not the answer it gives without this. Greedy requests (and penalties, which this path does not take) are unchanged. RTX 3090 + 3060, Maya-M, 21K, default sampling: drafts kept 68.6 -> 74.7 %, decode +1.6-2.7 % alone, +5.3 % with `SAGUARO_GLM_SPEC_CANCEL=1` (24.30 -> 25.57 tok/s) |
| `SAGUARO_GLM_SPEC_FOLLOW` | off | speed A/B (`--spec-follow PATH`): a file of token ids (as `--tokens-file` takes them) - every request decodes that continuation instead of its own picks and ends with it, and the drafting decodes (the two-GPU draft decode, the one-GPU MTP block, DFlash2) keep exactly the drafts that match it: two builds or settings then process the same text with the same windows, drafts and routes, where a near-tie flip would otherwise change the text and with it the draft acceptance and the speed. The log's `glm follow:` line counts the tokens where the model's own pick differed (a check of the numbers: a placement change flips a few near-ties). One conversation at a time (not with `SAGUARO_GLM_SEQS`). A text from another model, or from the same model with other settings, favours the drafts that made it: compare a change on the same model and its own text |
| `SAGUARO_GLM_SPEC_FOLLOW_SAVE` | off | `--spec-follow-save PATH`: each request's decoded token ids are written to that file - the continuation `SAGUARO_GLM_SPEC_FOLLOW` reads |
| `SAGUARO_GLM_SERVICE_IDLE_MS` | 200 | the engine's tier threads (one per GPU) spin while a decode routes experts and sleep after this long without one, so an idle engine uses ~1% of a core instead of one core per GPU; `0` = spin always |
| `SAGUARO_GLM_SERVICE_DEEP_S` | 60 | after this many seconds without a request the tier threads sleep on a gate (`SAGUARO_GLM_SERVICE_DEEP_MS`, 100, at a time) instead of waking 500 times a second; the next request's line wakes them at once, so the first token waits for nothing. `0` = never |
| `SAGUARO_DS4_CPU_PREPARE_ROWS` | off | `1`: at DeepSeek GGUF load, before CPU-lane tuning, run the existing guarded one-token and multi-token row selection/parity checks for each distinct gate/up or down format with experts outside VRAM. IQ1_S also prepares its native multi-token fallback, since the one-GPU plan can later disable its own rows. This moves first-use checks to startup; it keeps the same numerical checks and fallback decisions. Unset or any value other than exactly `1` keeps lazy checks. Adds startup work; no steady-state speedup is claimed. Builds with `-DMAYA_NATIVE_EXPERTS=OFF` keep a no-op stub. |
| `SAGUARO_DS4_SERVICE_IDLE_MS` | 200 | DeepSeek's CPU-lane thread: the same stages as `SAGUARO_GLM_SERVICE_IDLE_MS` (spin through a decode, then sleeps of 0.1 ms, 2 ms), where it used to wake every 20 µs for ever; `0` = the old behaviour |
| `SAGUARO_DS4_SERVICE_DEEP_S` | 60 | DeepSeek's CPU-lane thread after this many seconds without a request: it sleeps on the gate (`SAGUARO_DS4_SERVICE_DEEP_MS`, 100, at a time) until the next request's line; `0` = never |
| `SAGUARO_DS4_PREFETCH_RECENT` | off (0) | DeepSeek's decode guesses get a second signal (QFN's recent-pick, `qfn_prefetch.cpp` ported): `N` the conversation's most recent picks a layer keeps (`1`..`64`), and the guesses for the next layers lead with those recents - newest first, then the profile's heat - ahead of the device's router-gate guesses (`SAGUARO_DS4_AHEAD`'s prefetches and `SAGUARO_DS4_PREFETCH`'s ring copies; the RAM store's guesses ride the same order with `SAGUARO_DS4_STORE_AHEAD`). A pick one token old is this conversation's expert; the gate's guesses are wrong by a whole window too. `0` / unset: the gate-only guesses, as before. The same experts are computed either way - only fetched / staged earlier or on another lane (the placement class, as `SAGUARO_DS4_PREFETCH`): decode's CPU-lane misses are the metric, the card A/B is what decides it. Needs `SAGUARO_DS4_AHEAD` or `SAGUARO_DS4_PREFETCH` on (the engine log says the setting at start) |
| `SAGUARO_GLM_PREFILL_CPU` | on | prompts: the least routed RAM-tier experts are computed on the CPU while the GPU loads the rest over PCIe, the split balanced each layer so both finish together; `0` = off. `SAGUARO_GLM_PREFILL_CPU_ROW_MS` fixes the CPU cost of a row it plans with (default: timed once with the CPU lane and kept with its timing in `SAGUARO_GLM_CPU_CAL`, learned from there) |
| `SAGUARO_GLM_PREFILL_CPU_GATE` | 2 | prompts: the CPU lane takes a share only when the start-up timing's PCIe copy of an expert is more than this many times its CPU time (`glm fast: ... an expert X ms on the CPU vs Y ms over PCIe`); the plan still balances both lanes per layer, so `0` lets it split whenever the CPU helps. One RTX 5070 12 GB (PCIe 4.0 x16) beside an EPYC 7302 (0.252 vs 0.357 ms, so the default gives the CPU nothing), Maya-S24: 2K / 8K-token prompts 309 / 323 -> 404 / 428 tokens/s at `0`, decode unchanged (16.6 / 17.1) |
| `SAGUARO_GLM_PRESTAGE_PROP` | `0` (off) | `1`: scale down the prompt prestage buffer proportionally on single-GPU runs with the CPU lane active when a chunk `T` is smaller than `min(S->T, 12288)` (down to a floor of 24), preventing oversized prestage bursts from idling the CPU lane on short chunks (upstream #1493); an explicit `SAGUARO_GLM_PRESTAGE` keeps its whole buffer every chunk. Can shift the resident/CPU split and greedy tokens |
| `SAGUARO_GLM_PREFILL_CPU_BASE` | `2.0` | prompts: multiplier on `cpu_c_ms` for each expert's fixed startup cost when balancing the CPU lane against PCIe copies (for example `1.0` with `SAGUARO_GLM_PREFILL_CPU_ROW_MS=0.016` on EXL3 K4 Xeon w7-3465X; changing the balance can shift greedy tokens) |
| `SAGUARO_GLM_PRESTAGE` | 160 on one GPU, 0 on more | prompts: experts copied to the GPU while a layer's attention runs (the PCIe link is idle then), into a buffer of this many experts borrowed from the pool's tail - the next layer's most routed RAM-tier ones; `0` = off. On a multi-GPU split where a meaningful share of the experts lives in RAM, an explicit small buffer (for example `32`) can make long cold prompts read faster while the experts kept in VRAM for decode stay as they are: a contributor's run on four 24 GB cards showed the gain growing with the prompt's length and decode unchanged; it borrows a few hundred MB a GPU during prompts. `SAGUARO_GLM_PRESTAGE_ADAPT=1` (not measured yet) learns each layer's count from how long its attention takes |
| `SAGUARO_GLM_DISK_READERS` | off (0) | prompts: this many reader threads read the disk-only experts, each with one expert in flight (its three parts read whole) and each handed on as soon as it and those before it landed, instead of one reader reading `SAGUARO_GLM_DISK_QD` at a time in small pieces and handing the batch on when all of it landed. An NVMe whose random reads want large requests gains most: a DRAM-less Kingston NV3 (74 GB of experts, a 3090 with 60 GB of RAM), `--bench` with `8`: a 2K prompt +50%, an 8K one +25%; same output (KL against the old reader 0.019, within its own run-to-run 0.018). An NVMe with its own DRAM can lose instead (a Samsung PM981a beside 2x V100: prompts 15% slower with `8`), so measure yours |
| `SAGUARO_GLM_PREFILL_TRACE` | off | `1`: per layer of every prompt chunk, the attention time and when the prestage copies, the copy lane and the CPU lane ended (debug) |
| `SAGUARO_GLM_PREFILL_STAGES` | on | prompts: where a chunk's wall went, one line a part a chunk - the copy lane's span (the copies, the ring waits for a group's staging slot the compute stream is still reading, the gaps inside a layer's groups, the windows between two layers' groups where a lane that is going to idle, idles: the mixer and the host's plan) with its lead and tail beside it (lead + lane + tail = the chunk's wall), the bytes and experts each lane moved (with the pcie GB/s over the copy time), and the layer lane's max/min; plus one line a prompt with what each part's chunks walled and what the hand-overs between them cost (`glm prefill: 6500 tokens in 4802 ms (0.74 ms/token, 1353 tok/s), 1 chunk of 6500 | CUDA0 4523 ms, ...`). The `copies` also carry the CPU lane's uploads (same stream). It costs nothing measurable: the syncs it adds wait on copies the compute stream has already waited on (the last MoE layer prestages no next one). `0` = off |
| `SAGUARO_GLM_PREFILL_KEEP` | 13 (route + spares + 2) | prompts: the slots a layer of the expert pool keeps while the pool lends the prompt path its tail, so the chunk's buffers are sized by `(slots a layer - this) x the part's stride sum`. Lowering it lends more and buys a bigger chunk (`--prefill`) at the resident cache's expense - the tail still serves decode between prompts, but a layer's permanent slots shrink by the same amount. The floor is route + spares (11 here): the pool's own sizing needs that much left (`need = route + spares + lent`), so a smaller number is clamped up, not obeyed. Measured on the Maya-L four-way split (a 9-MoE-layer 5060 part, 32 slots a layer, 110 MB a slot column): the chunk's borrow is 830 MB + 0.119 MB a token + 96 weight scratch + 134-149 staging, so 6500 tokens borrow 1863 MB of the 2097 MB it can lend (19 slots) and 8192 needs 2319 - measured: at 11 with `SAGUARO_GLM_RESERVE_MB=400` (35 slots) the bind reaches 8192 and no further (`--prefill 16384` halves once and prints `chunks of 8192`); 16384 needs 3292 MB, which a 5060 holding three dense layers does not have to lend |
| `SAGUARO_GLM_MMQ_RESERVE_MB` | off (0) | prompts: VRAM kept out of the expert pool for the prompt path's MMQ scratch (llama.cpp's stream-k fixup tiles), subtracted by both the pool's sizing (`fast_setup`) and the chunk this part is sized for (`prefill_setup`); 0 is right with the slab, which carries the scratch in the prompt path's own loan (16 MB, a bound), so a value above 0 only takes room from the experts |
| `SAGUARO_GLM_WARM_PROMPT` | off (0) | `--serve`: one synthetic prompt of this many tokens (at least 32) through the whole part chain before READY, so a session's first request does not pay what only a first prompt pays (issue #8: the first prompt of every session read 95-133 ms/token against 23-44 warm - every kernel's first launch, the prompt path's own allocations, the tiers' first reads). It costs about one chunk of the smallest part's size (a few seconds to ~15 s on a four-way split of a big model, beside the tiers' own warm-up at a start), the ids are spread over the vocabulary, and the state is zeroed right after (`glm fast: the prompt path is warm (64 tokens in ...)`), so no conversation sees it. `0` or unset = off |
| `SAGUARO_GLM_KQ` | on | prompts' CPU experts: the multi-token AVX-512 Q3_K/Q2_K kernel (about 2x ggml's from 8 tokens an expert); `0` = ggml's dots only |
| `SAGUARO_GLM_CPU_MT` | on | CPU experts that several tokens share (a DFlash2 window's merged CPU pass, a prompt's CPU experts): each weight row decoded once for up to 8 tokens - IQ2_XXS/XS/S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q5_K, on AVX2 or AVX-512 - with results bit-identical to ggml's one-pair dots (checked against them at the first use; a format that does not match keeps ggml's). Maya-L on a Xeon 6152, 40 threads, an expert shared by 2 / 4 / 8 tokens: 455 -> 333 / 889 -> 434 / 1794 -> 864 us. IQ2_XXS and IQ3_XXS rows build their signs in registers (one core, 2-8 tokens: 23-34% faster than the table lookups). One token: `SAGUARO_GLM_CPU_1T`; `0` = ggml's dots only |
| `SAGUARO_GLM_CPU_1T` | on | a decode step's CPU experts with IQ3_S or IQ3_XXS weights (Maya-L's gate/up), one token each: ggml-cpu's AVX2 dot with a cheaper decode - IQ3_XXS's signs built in registers, IQ3_S's grid indices in scalar registers - bit-identical to it (checked against it at the first use). Maya-L on a Xeon 6152, one expert's gate/up + down for one token, 1 / 12 / 40 threads: 3677 -> 3274 / 370 -> 333 / 250 -> 247 us - the fewer cores the CPU lane has, the more it gains. IQ2_XXS (Maya-S / Maya-S24's gate/up) on a CPU with AVX-512 VBMI and BMI2 (Zen 4 and later, Ice Lake and later): the grid as 2-bit codes in registers (every grid byte is 0x08 / 0x19 / 0x2b) and the signs built by pdep, bit-identical too - a Ryzen 7 9700X with an RTX 3090, Maya-S24, 8 threads: an expert 0.220 -> 0.175-0.196 ms, decode +6-8%. `0` = ggml's dot, `SAGUARO_NO_IQ512=1` = the AVX-2 tier only |
| `SAGUARO_IQ2XXS_1T` | off | `1`: a decode step's IQ2_XXS CPU experts (Maya-S's gate/up), one token each, on an AVX2 dot with ggml's lanes and float steps (bit-identical, checked at the first use) whose grid rows and sign vectors come from broadcast loads and blends instead of `set_epi64x` inserts. 1.05x ggml's on one Xeon E5-2690 v4 core, no faster in the 4-GPU decode with every core and SMT sibling busy - off by default |
| `SAGUARO_GLM_PREFILL_SUB` | NVIDIA: up to 4096; AMD: 256 | prompts: the sub-batch the attention layers, the dense FFN and the shared expert run in (16-8192). Unset on NVIDIA, the attention layers' and the dense FFN's is 256 doubled while it fits in memory the chunk's MoE buffers already take (fewer, larger GEMMs, each weight dequantized once a sub-batch) and the shared expert's stays 256; `256` = the old sub-batches |
| `SAGUARO_GLM_KV_INT8` | off | `1` (or `--kv int8` in the config's `"args"`): the attention's latent cache in INT8 - 512 codes and one FP16 scale per 32 values, 544 bytes a token and layer instead of 1024. One V100, 128K context: state 1.78 -> 1.13 GB, 84 more expert slots; no measurable quality change (KL against FP16 within FP16's own run-to-run spread); prompts read within about 2% of FP16's speed (two V100s, 8K-32K) |
| `--kv-streaming on\|off`, `--kv-resident N` | on (the setup's configs), 32768 | KV streaming, as Strata's: the setup writes `"--kv-streaming", "on"` into every config's `"args"` - `off` there turns it off, `--kv-resident N` beside it sets the window (`SAGUARO_GLM_KV_RESIDENT` the same from the environment), and a setup again keeps what you set: each attention layer's latent cache lives in pinned RAM and N of its positions (at least 20480) in VRAM, so the VRAM the rest took holds experts. After the indexer picks a token's 2,048 positions, the blocks of 4 it names that are not in VRAM are copied in over PCIe (a clock sweep picks what leaves); prompts read a layer's whole cache from a staging copy, filled over PCIe while the layers before it compute (`SAGUARO_GLM_KV_PREFETCH=0`: on the compute stream, before the layer). A context of N positions or fewer is not streamed; with several conversations at once (`--parallel`) each keeps its own host copy. It pays off where the cache is large beside the cards: long contexts and several conversations on 1-3 GPUs (Maya-L with the DFlash2 drafter, an RTX 3090 and RTX 5060 Tis, 183 GB of RAM). At 512K on the 3090 the cache would take 6.4 GB of VRAM: with streaming 1,176 expert slots instead of 714, and prompts 4-9x faster (100K tokens 836 against 92 tok/s - without it the pool lends the prompt path only 768-token chunks), decode +5%. 1M on the 3090 starts only with streaming (a 900K-token prompt at 489 tok/s). Three GPUs at 1M decode 16% faster; two GPUs at 1M read prompts 26% faster with `--prefill 32768` (without streaming the split falls back to 16K chunks); four conversations at 128K (`--parallel 4`) on two GPUs decode 37% faster together. At 128K with one conversation it changes little (the 3090: expert slots 1,218 -> 1,302, decode within run-to-run noise; prompts as fast as before - 100K tokens 856 / 858 tok/s, without the prefetch 809). Decoding gives the same tokens as without it; a prompt's tokens can differ slightly, as with any change in which experts fit in VRAM |
| `SAGUARO_GLM_DSA_SCORE` | on | prompts: the sparse attention's indexer scores as a register-tiled FP32 GEMM (a 3090, 4096 tokens at position 10K: 78.8 -> 5.6 ms); `0` = the warp-per-pool kernel |
| `SAGUARO_GLM_DSA_ALL` | on | decode: while a context of at most the indexer's top-k positions (2048) leaves every pool in the selection, the sparse attention takes them all in position order without scoring them - the indexer's query GEMV, its scores and the selection left out (~40 us a DSA layer); every decode path the same, so the tokens match between them. `0` = scored and selected as at any length |
| `SAGUARO_GLM_MLA_MMA` | on (NVIDIA sm_80+) | decode: the sparse attention's latent scores and context on the tensor cores (FP16 parts with F32 sums, the products at F32's precision), a block running over up to 16 chunks of 32 cells; a verify window's tokens in a few launches. ~4x faster than the F32 chunks at 512-2048 cells (RTX 5060 Ti 49 -> 11 us a token and DSA layer at 512). `0` = the F32 chunks |
| `SAGUARO_GLM_MLA_V70` | on (NVIDIA sm_70 / sm_72) | decode on Volta (V100): the sparse attention on the tensor cores - the prompts' one-pass kernel (mma.m8n8k4, `SAGUARO_GLM_PREFILL_ATTN`) over one token's cells in splits of whole 32-cell tiles (about a block a multiprocessor), the splits' partials merged after. A V100: the attention 192 + 43 -> 49 + 6 us a layer; decode 3-7 % faster. FP16 query and weights with F32 sums, so not bit for bit the F32 kernel's (KL against it 0.009 at 8K, 0.013 at 24K). `0` = the F32 split kernel; `SAGUARO_GLM_MLA_V70_SPLITS` sets the splits a head group takes |
| `SAGUARO_GLM_MV_P100`, `SAGUARO_GLM_MV_P100_R` | on (compute capability 6.0 only) | decode on a Tesla P100 (GP100): the one-column Q6_K GEMVs - Maya-M's dense weights - read each row's blocks as aligned words handed to the lanes by warp shuffles, 2 rows a warp below 4096 rows in a launch, else 4, with the same sums bit for bit (four GP100 dies, Maya-M: decode +23%). `0` = the generic kernel; `SAGUARO_GLM_MV_P100_R` `2` or `4` forces the rows a warp |
| `SAGUARO_GLM_GU_STAGE` | on (compute capability 6.0 only) | decode on a Tesla P100 (GP100): the routed experts' gate/up kernel stages the layer's input in shared memory once a block (IQ2_S gate/up, 8 experts on a GP100 die: 274 -> 256 us), the same sums; `0` = it reads the input from global memory |
| `SAGUARO_GLM_PREFILL_ATTN` | tensor cores | prompts' sparse attention kernel: on Ampere and newer an mma.sync kernel with 32 heads a block (a 3090, 26.6K-token prompt: 832 -> 966 tok/s); on Volta a one-pass kernel on mma.m8n8k4 (a V100, 27K-token prompt: 840 -> 917 tok/s), `tc2` = Volta's previous two-pass kernel; `wmma` = the 91 KB shared-memory kernel, `tcreg` = the register kernel Turing runs, `f32` = the FP32 kernel. AMD CDNA3/4 (gfx942 / gfx950): the FP32 kernel by default; `mfma` opts into a matrix-core (MFMA) kernel, the wave64 twin of `wmma2` (its contributor measured prompts about +28% at 25K tokens on an MI350P; FP16 products with F32 sums, so not bit for bit the FP32 kernel's; untested on gfx942 and not run by the maintainers, so off by default). AMD RDNA: `wmma2`, the default on gfx12 (R9700 / RX 9070: prompts +8-10%) and Strix Halo (gfx1151: prompts +4%), or `f16q`, the default on the other gfx11. `SAGUARO_GLM_PREFILL_ATTN_CHECK=1` compares the chosen kernel with the FP32 one (debug) |
| `SAGUARO_GLM_PREFILL_ATTN_TILED` | off (opt-in) | prompts' sparse attention where the FP32 kernel runs (Pascal, or `SAGUARO_GLM_PREFILL_ATTN=f32`): the FP32 kernel as a register-tiled kernel with 64 heads a block instead of 16: a token's latent rows are read once for its 64 heads, both products are tiled as small GEMMs with the next slice's loads in flight, and INT8 latents (`SAGUARO_GLM_KV_INT8`) are decoded in F32 and integer instructions instead of FP16 multiplies (1/64 of the F32 rate on Pascal) - the same values bit for bit. The same F32 arithmetic summed in another order: rel L2 against the 16-head kernel 7e-7 median, 1.3e-6 at most over a `--bench` (`SAGUARO_GLM_PREFILL_ATTN_CHECK=1`), so greedy answers can differ from the setting off. One launch, 1024 tokens x 2048 cells, Tesla P40: INT8 latents 186 -> 55 ms, FP16 105 -> 53 ms. 2x Tesla P40 (250 W), Maya-S24, `--bench` medians of 3 alternated runs each: prompt 2K 124 -> 138, 8K 188 -> 232 tok/s, decode unchanged. It needs ~235 registers a thread: an older nvcc (before 12.4) gives it fewer under Pascal's `-Xptxas -dlcm=ca` and it is then slower than the 16-head kernel. `0` = the 16-head kernel (the default); `1` = the tiled one in any build |
| `SAGUARO_GLM_EXL3_MMA_ROWS` | 64 | EXL3 packs' prompts: an expert routed at most this many of a chunk's tokens runs in tensor-core kernels that decode its trellis as they go (RTX 30 and newer; V100, T4 and RTX 20 through `SAGUARO_EXL3_WMMA`); a busier one is decoded to FP16 once and multiplied by cuBLAS. `0` = cuBLAS for every expert |
| `SAGUARO_EXL3_WMMA` | on (NVIDIA sm_7x: V100, T4, RTX 20) | EXL3 packs' prompts on GPUs before the RTX 30: the light experts (`SAGUARO_GLM_EXL3_MMA_ROWS`) on the tensor cores - the matrix-core prompt kernel (as on RDNA 3) on wmma's 16x16x16 FP16 product with F32 sums, each weight tile decoded once for 16 rows. Before, every expert was decoded to FP16 for cuBLAS, however few its rows. A V100, EXL3-2.05bpw: prompt 2K / 8K / 27K +12 / +9 / +3 %, KL against BF16 unchanged (0.252 / 0.253). `0` = cuBLAS for every expert, as before |
| `SAGUARO_GLM_EXL3_MMA_ROWS_SHORT` | unset (off) | `<rows>[,<max chunk tokens>]`: in a prompt chunk of up to `<max chunk tokens>` (4096) an EXL3 expert routed up to `<rows>` of the chunk's tokens goes through the tensor-core kernels instead of being reconstructed to FP16 for cuBLAS; longer chunks keep `SAGUARO_GLM_EXL3_MMA_ROWS`. In a short chunk (a short read, or a read cut into short chunks) the experts have tens to a few hundred rows each and the FP16 reconstruction, a fixed cost per expert and chunk, is most of the chunk's expert time; in a long chunk the FP16 product is cheaper. `192` is a good start. Not bit-exact: the two paths add in another order, so greedy answers can differ from the setting off. Prompts only; decode is unchanged |
| `SAGUARO_GLM_EXL3_DECODE` | by GPU | EXL3 packs' decode kernels: RTX 30 and newer decode each tile on the tensor cores (`new`); NVIDIA GPUs before them (V100, T4, RTX 20) keep v1.1.8's kernels (`legacy`), which decode about 10% faster there than the new ones on the CUDA cores, with v1.1.8's output. `legacy` or `new` picks one on any GPU (A/B); prompts take the same path either way |
| `SAGUARO_EXL3_GU_SPLIT` | on | EXL3 packs' decode on the `legacy` kernels (V100, T4, RTX 20): a routed expert's gate and up in blocks of their own, the second of a pair taking both through the swiglu - instead of one block per expert and 128 outputs through both in turn (a token's experts gave a V100's 80 multiprocessors ~80 blocks). The same bits. A V100, EXL3-2.05bpw: the kernel 180 -> 124 us, decode 1.2-2.8 % faster. `0` = one block for both (A/B) |
| `SAGUARO_EXL3_WIN_TOK` | off | `1`: on CUDA, EXL3 verify-window expert kernels (`RunWin` / `RunWinDown`) specialize tile count to `2` when `T <= 2` and `4` when `T <= 4` (matching HIP's `win_tok`) instead of always launching `Tokens=8`; same per-token MMA arithmetic and reduction order. |
| `SAGUARO_GLM_EXL3_ROT` | 1 | EXL3 packs' prompts, an expert through cuBLAS (A/B): its rows take the input and output rotations and its weight is only decoded to FP16 (`x W = H(H(x * suh) W') * svh`, as in decode); `0` = the weight rotated and scaled to FP16 instead (two 128-point transforms of every weight: an 8K prompt on 9 GPUs 5-7% slower) |
| `SAGUARO_GLM_MMQ_GLU` | on (NVIDIA, RTX 20 and newer) | prompts: the experts' SwiGLU applied in the MMQ gate/up product's write-back (`third_party/ggml/mmq-fused-swiglu.patch` on the pinned MMQ): it writes a chunk's T x n_ff values instead of T x 2 n_ff that a separate kernel reads back - the same values bit for bit where the plain product sums each output in one block, as at a chunk's size (`glm_mmq_glu_test`). Maya-L's shape, one layer of an 8K chunk: RTX 5060 Ti 43.5 -> 36.0 ms, RTX 3090 26.3 -> 25.4 ms; an RTX 3090 alone reads prompts as fast as before (they wait on the CPU and PCIe there). `0` = the separate kernel. A ggml checkout the patch does not apply to (`-DMAYA_GGML_DIR`) builds without it |
| `SAGUARO_GLM_PASCAL_MMQ` | off (opt-in) | prompts: the dense projections' quantized weights (`hgemm_q`: Q4_K, Q6_K and the other types MMQ covers; not BF16 or EXL3) through the experts' MMQ kernels (dp4a) as one "expert" every token goes to, instead of a dequantize to FP16 + cuBLAS. Pascal has no tensor cores, so cuBLAS multiplies FP16 weights in FP32; MMQ reads the quantized weight once and multiplies in INT8. The activations are rounded to Q8_1 as the experts' are, so answers differ from the cuBLAS path in the last bits. The scratch is the FP16 weight slices' buffer (no VRAM more); a buffer too small for a 64-token tile falls back to cuBLAS, as does a call with `beta` != 0. 2x Tesla P40 (250 W, PCIe 3.0 x8), Maya-S24, `--bench` medians of 3 alternated runs each: prompt 2K 125 -> 136, 8K 187 -> 207 tok/s, decode unchanged. `0` = cuBLAS (the default); `1` = on for any GPU (A/B) |
| `SAGUARO_GLM_DROP_CACHE` | on with 2+ NUMA nodes | before the RAM tier is pinned, the model files' clean page cache is dropped (the engine reads experts with O_DIRECT): a cached GGUF filling one node made the interleaved tier land 78% on the other, and the CPU lane read one socket's memory; `0` = keep it |
| `SAGUARO_GLM_PROFILE_WEIGHT` | 1 | with `SAGUARO_GLM_USAGE`: the weight of the pack's routing profile (`expert_counts.txt`) against your usage file in the start-up order of the expert tiers; `0` = your usage only |
| `SAGUARO_GLM_LOOP_THINK`, `SAGUARO_GLM_LOOP_ANSWER` | 256, 1024 | the loop guard: when the last this-many generated tokens are one pattern of at most 32 tokens repeated exactly (a quantized model can fall into `0 0 0 ...` until `max_tokens`), thinking is closed at once, and in the answer the model's current tool-call argument (or else the turn) is closed so an agent goes on; a second loop in the same answer ends it. `0` = off |
| `SAGUARO_GLM_WIN_PIPE` | three GPUs or more | DFlash2 on a split: `1` = the pipelined verify window (the GPUs on consecutive tokens at once), `0` = the batched one (the whole window a GPU at a time). Two GPUs take the batched one, three or more the pipelined one |
| `SAGUARO_GLM_WIN_THREADS`, `SAGUARO_GLM_WIN_SKIP` | on | the pipelined window (A/B): `0` = one host thread issuing every GPU's work (nine GPUs: 3-5 ms a token, longer than any GPU's share) / the tokens after a wrong draft run their work anyway |
| `SAGUARO_GLM_WIN_PROV` | on | the pipelined window (A/B): the routes of its tokens after the first leave no trace in the expert tiers until the window is committed (a cancelled token's spare claims undone, a kept one's counts added then), so whether a token past a wrong draft ran or skipped never changes the expert placement - the same answers from start to start on a split (upstream v1.1.94). `0` = their tier moves count at once, as before |
| `SAGUARO_GLM_HEAD_SPLIT`, `SAGUARO_GLM_HEAD_SPLIT_CHECK` | on (EXL3 packs with DFlash2 on 3+ GPUs), off | the pipelined window's pick reads the output head's first half of the vocabulary on the last GPU and the second half on a helper GPU (the one of the fewest layers between the first and the last, which keeps its own copy: ~240 MB of its expert pool) at once, then joins them - the whole row's pick; `SAGUARO_GLM_HEAD_SPLIT=0` = the whole head on the last GPU. `SAGUARO_GLM_HEAD_SPLIT_CHECK=1` (debug, slower, greedy): the whole row as well, the picks compared - the count of picks and of differing ones in the engine log at exit |
| `SAGUARO_GLM_DFLASH_HEAD_SPLIT` | on (with the head split) | a DFlash2 draft's head reads the same halves at once - the vocabulary's first half on the last GPU, the second on the helper, each taking its own slices' top-k candidates (the helper idles while the drafter runs); ~0.5 ms off each round's drafting. `0` = the whole head on the last GPU |
| `SAGUARO_GLM_DFLASH_AHEAD` | on (pipelined window) | the next round's context injection and draft are queued from a thread of their own as soon as the round's last pick is in, beside the commit and the next anchor's begin (their ~1.3 ms of launches were behind those, the drafter's GPU idle meanwhile). `0` = at the top of the next round |
| `SAGUARO_GLM_LOOKUP`, `SAGUARO_GLM_LOOKUP_MIN`, `SAGUARO_GLM_LOOKUP_TRUST`, `SAGUARO_GLM_LOOKUP_MAX` | unset (off), 3, 16, the window's slots (15) | GLM-5.3-Flash with the DFlash drafter, the pipelined window. `1`: prompt lookup drafts beside the drafter (DeepSeek's `--suffix-draft` index, `saguaro/spec/suffix_drafter.hpp`): an index over the conversation's tokens - the prompt as read (a picture's positions as marks nothing matches) and every token written - proposes the tokens that followed the longest earlier occurrence of the context's tail (an edit, quoted code, a tool call's arguments) as the round's drafts, up to the window's 15 draft slots, past the drafter's block of 7. The choice reads only the two proposals and the match length (`GlmLookup::choose`, `include/saguaro/core/glm_lookup.hpp`): a match of `_TRUST` tokens or more takes the lookup's run whatever the drafter drafted; a shorter one (from `_MIN`) keeps the drafter's block where the two differ and, where the block is the run's start (or the drafter made no draft), goes on past it by at most as many drafts as the match is long; no match: the block, as before. `2`: as `1`, and a trusted run is verified alone - the drafter is not started for that round, the drafts are pushed right behind the anchor - while the lookup's first drafts have held (each proposal's first token is scored against the round's first pick: 8 scored, 80 % right, decayed). `_MAX`: a lookup window's drafts at most (windows past 8 tokens have not run on the pairs before: `7` keeps to the drafter's size). A draft stands only when it is the token the window's sampler picks for its row, so the tokens are the same (greedy) and the draws the same (sampled) with any setting; only tokens a round move. The index is kept across requests when the new prompt starts with all it holds (`SuffixDrafter::restart`; the last prompt + its answer in the ids the model wrote), rebuilt otherwise (11 / 16 / 29 ms at 30K / 150K / 350K tokens); ~130 MB of RAM at a 1M context. A line a request on stderr: `glm lookup: index ... | N rounds: a drafter, b lookup (c alone), d drafter + lookup | drafts offered / kept: drafter x / y, lookup x / y | proposals, first token right`. Not on the batched window, the token path or with `SAGUARO_GLM_DFLASH_EXPLORE` (decoded as without it). `tests/glm_lookup_test.cpp` |
| `SAGUARO_GLM_DFLASH_INJ_OVERLAP` | on | the drafter's context injection (the kept positions' K / V into its ring, ~0.5 ms on an RTX 5060 Ti) on a stream of its own beside the next draft: the draft's first layer runs meanwhile, each layer's attention waiting only for that layer's rows. `0` = before the draft, on its stream |
| `SAGUARO_GLM_WIN_COMMIT_WAIT` | off | `1` = a pipelined window's commit waits until every GPU's restore and replay is queued before the next anchor is begun (by default each GPU's next begin queues behind its own commit, and the state is waited for before anything else reads it) |
| `SAGUARO_GLM_WIN_REPLAY` | on | a DFlash window's commit replays the kept tokens onto the recurrent states' backup through all of a GPU's KDA layers at once (two launches a token), then copies the backup to the live states - and the next pipelined window skips its backup. `0` = the live states restored, then replayed layer by layer |
| `SAGUARO_GLM_WIN_LANES`, `SAGUARO_GLM_WIN_CPU`, `SAGUARO_GLM_WIN_STAGGER`, `SAGUARO_GLM_WIN_ALLCPU` | 2, on, on, on | the batched window (one GPU, or two): its CPU lane on two pools - one GPU: a second pool on the other NUMA node (`2`: both unpinned, `1`: pinned to a node each, `0`: one pool); two GPUs: each GPU's window layer also on the other GPU's pool - with each layer's distinct experts read once and split between the two (`SAGUARO_GLM_WIN_CPU=0`: a token a pool); the window's tokens in two groups whose layer halves interleave, so the CPU answers one group while the GPU runs the other's attention (`SAGUARO_GLM_WIN_STAGGER=0`: all of them a layer at a time); and every RAM-tier expert of a window to the CPU (`SAGUARO_GLM_WIN_ALLCPU=0`: the calibrated CPU / PCIe plan). One single token keeps one pool |
| `SAGUARO_GLM_CPU_PIN_1S` | off | Linux 1-socket hosts (`n_parts == 1`): `1` = pins the CPU lane worker pool 1-to-1 onto physical cores first followed by SMT siblings to avoid worker migration across scheduling domains |
| `SAGUARO_GLM_X3_OVERSUB` | 0 | `1..4`: oversubscription factor for column-run partitioning and pre-prep job ordering in `x3_jobs` when batch worker count leaves columns under-split (`0` = default integer floor division) |
| `SAGUARO_GLM_WIN_CPU_MERGE` | off | `1` = on single-socket hosts with DFlash2 (no `win_lane[0..1]`), allocates `cpu_win` and routes verify-window CPU experts through `win_cpu_merged` on `F->cpu_pool` so shared experts across the window's tokens are read from RAM once instead of once per token (exact same per-expert CPU math) |
| `SAGUARO_GLM_WIN_ALLCPU_MAX_T` | 0 (off) | `<T>`: sends every RAM-tier expert to the CPU for verify windows with at most `T` tokens even when `SAGUARO_GLM_WIN_ALLCPU=0` (keeps `SAGUARO_GLM_PCIE_SHARE` for larger windows; `0` = off; when enabled with `> 0`, changes the CPU/PCIe split for windows `<= T`, which can shift floating-point tie-breaks) |
| `SAGUARO_GLM_WIN_STAGGER_MIN_T` | 2 | minimum verify-window token count `T` required to run the two-group interleaved stagger (`SAGUARO_GLM_WIN_STAGGER`; values below `2` are clamped to `2`) |
| `SAGUARO_GLM_WIN_BATCH` | NVIDIA: on, AMD: off | the batched window's routed experts: each distinct expert once for all of the window's tokens (`1`), or each token's experts on the token path's kernels (`0`; AMD's default - its token-path expert kernels are tuned for the Ryzen AI Max APUs, and the window's tokens then also run a layer at a time). The same tokens either way |
| `SAGUARO_GLM_WIN_FUSE_COMBINE` | on | fused EXL3 `win_cpu_merged` windows (`own` lane, >=2 tokens): appends the per-token weighted combine and sequence publish as tail jobs inside `x3_jobs_tail` using cache-line-padded per-token completion counters instead of running a separate post-barrier combine loop; the combine's summation order is the loop's, so the answers are bit for bit the same; `0` = separate combine loop after `x3_jobs` |
| `SAGUARO_GLM_WIN_MULTI` | on | with `SAGUARO_GLM_WIN_BATCH` off (AMD): the window's tokens' routed experts in one launch for all of them (each token's arithmetic as on its own; an expert two tokens route is read from memory once - a Radeon 8065S's answers +10%); `0` = one token after another. The same tokens either way |
| `SAGUARO_GLM_GU22_TUNED` | off | AMD RDNA3 / Strix Halo (gfx1100, gfx1151), 4096 x 2048 experts: `1` = IQ2_S gate/up (Maya-M's) on the tuned expert kernel IQ2_XXS already uses (packed sign expansion, grid in LDS), on the token path and the window's multi-token launch, for the GPUs' own experts and an expert helper's alike. The expert bench (`hip_expert_kernel_bench --sweep --exact --fixture 22,18`) found it bit-identical to the original kernel on both and 1.34-1.43x faster on an RX 7900 XTX (device memory), 1.12x on the Radeon 8060S reading pinned host memory, at 4-8 experts a call; opt-in until measured end to end. Either way the engine logs once per GPU and call path which kernel IQ2_S gate/up ran (`glm experts: CUDA<n> IQ2_S gate/up on the tuned RDNA / original kernel (token path / multi-token launch)`) |
| `SAGUARO_GLM_DSA_SCORE2` | off (the original kernel) | GLM decode's tokens (the single-token path and a window's tokens), the sparse-attention indexer's scores over the visible pools (32 heads x 128 only): a take-two kernel by its label `[r\|s][l\|x][1\|2]b[2\|4\|8\|16]` - the query in registers or LDS, the warp reduction across the lanes (`l`: the RDNA3 DPP butterfly, the same additions in the same order) or through the shuffles, one or two pools a warp at a time, 2 to 16 blocks a multiprocessor (e.g. `rl2b4`). Each pool's arithmetic is the original's, so the scores and the selection are bit for bit the same (`glm_attn_bench --sweep` checks all 32 labels on synthetic inputs); it changes only how the work is laid out (the original refills 16 KB of query into LDS for every 8 pools). A value that is no label stops the process. The engine logs once per GPU which ran (`glm dsa scores: CUDA<n> on the original kernels / on the take-two kernels <label>`) |
| `SAGUARO_GLM_MLA_ATTN2` | off (the original kernels) | GLM decode's token path (a prompt's windows keep the original kernels), MLA's split attention over the selected latents (on AMD, and anywhere the tensor-core attention does not run): a take-two kernel by its label `h<16\|32\|64>[l\|x][v\|e][c\|o]` - heads a block (16 stages every 32-cell chunk four times over 64 heads, 64 once), the warp reductions across the lanes or through the shuffles, the chunk's FP16 latent rows staged 16 bytes a lane or an element at a time, the merge taking each chunk's exp factor once a block (`c`) or the original merge (e.g. `h64lvc`). Every head's arithmetic, the chunking and the merge order are the original's, so the context is bit for bit the same (`glm_attn_bench --sweep` checks all 24 labels on synthetic inputs, FP16 latents). A value that is no label stops the process. The engine logs once per GPU which ran (`glm mla split attention: CUDA<n> on the original kernels / on the take-two kernels <label>`) |
| `SAGUARO_GLM_WIN_X3`, `SAGUARO_GLM_WIN_X3_POOLS` | on, 2 | EXL3 packs, the batched window (A/B): `SAGUARO_GLM_WIN_X3=0` = each token's routed experts on the GPU one token after another instead of each distinct expert once for all its tokens (the same bits either way); `SAGUARO_GLM_WIN_X3_POOLS=1` = a merged window layer's CPU experts on the first pool alone instead of split over both (with one GPU both unpinned pools share the same cores; EXL3-4.05bpw with DFlash2 on one RTX 3090: the same speed either way) |
| `SAGUARO_GLM_DFLASH_STATS`, `SAGUARO_GLM_DFLASH_PROF` | off | DFlash2: a line a round to that file (drafts checked and kept, the draft's and the window's ms, the round's CPU-lane experts and VRAM misses, the drafts' confidences) / `1` = each request's round timing in the engine log |
| `SAGUARO_GLM_DFLASH_TL` | off | DFlash2's pipelined window: a line a round to that file - ms from the round's first token's start: the drafts ready and pushed, the host's begin steps, each pick as it comes out of the last GPU, then a `c` line with the commit done |
| `SAGUARO_GLM_DFLASH_PRIO` | on | the drafter's stream at the device's highest priority, so a draft is not held behind the last GPU's queued work (9 GPUs, EXL3-4.05bpw: a draft 6.4 -> 5.7 ms); `0` = the default priority |
| `SAGUARO_GLM_DFLASH_FUSED` | on | fuses DFlash2 RMSNorm+Q8_1, Q/K head norm+RoPE, V transpose+KV inject, and attention split reduction into fewer kernel launches; `0` = separate launches |
| `SAGUARO_GLM_DFLASH_GRAPH` | on | CUDA only: captures DFlash2 `draft_start` into a three-part CUDA graph (prefix, per-layer attention/FFN, and tail) keyed by draft length, head type, and MMA selection; `0` = stream-launch capture off |
| `SAGUARO_GLM_DFLASH_GPU_STAGE` | off | `1`: allocates DFlash2's trunk-feature staging ring (`m.stage`, ~167 MB for 2,048 positions) in GPU VRAM with `cudaMemcpyDeviceToDevice` instead of pinned host RAM (`cudaMemcpyDeviceToHost` / `cudaMemcpyHostToDevice`), eliminating host round-trips on single-GPU setups (`spec=1` / no-draft rounds recover plain decode rate). |
| `SAGUARO_GLM_DFLASH_TEST` | off | the manager's card-test switch: the setup keeps MTP (never offers DFlash2) on AMD cards except a Ryzen AI Max APU, and on NVIDIA cards before sm_80 (Pascal / Volta / Turing) - upstream measured only the sm_80+ int8 tensor-core drafting. The drafter still *runs* there (below sm_80 its GEMVs take the dp4a kernels, not the tensor cores; on HIP they take the RDNA / tiled kernels), but whether it beats the MTP block (or, on one GPU, not drafting) is unknown. Set it to offer DFlash2 on those cards as well, so a hand config or `--speed-calibration` can pick it and `tools/card_tests/dflash_vs_mtp.py` can time it. It only unlocks the offer: a `--yes` setup still defaults to MTP unless `--draft dflash2` names it, so nothing changes for anyone who leaves it unset |
| `SAGUARO_GLM_TIMING`, `SAGUARO_GLM_POOL_STATS` | off | `1` = timing and cache statistics in the engine log |
| `SAGUARO_GLM_ROUTE_LOG` | off | `<prefix>`: every decode route as a line in `<prefix>.<GPU>` - the layer, its experts, which were fetched, missed or computed on the CPU, then after a `\|` the 16 near misses (the next ranks by the same score) - for cache studies: `tools/glm_tier_replay.py` replays a log through a model of the VRAM tier's rules and alternatives |
| `SAGUARO_GLM_SCORE_PREFILL` | off | with `SAGUARO_GLM_SCORE=<c>` (score `--tokens` after the first c): `1` reads those c tokens through the prompt path instead of one by one, so a long context is scored in minutes (debug: comparing KV-cache formats at long context) |
| `SAGUARO_GLM_MULTI_BENCH` | off | `<n>,<prompt>,<tokens>` (with `SAGUARO_GLM_SEQS` >= n, `--glm-pack`, no `--serve`): n prompts, then that many greedy tokens each - sequence 0 alone through the token path, then all n through the pipelined decode; positive `SAGUARO_GLM_SPLIT_ROWS` groups up to k sequences per part and reports `split-rows`; prints both rates and how many of sequence 0's tokens agree (all of them with `SAGUARO_GLM_CPU_LANE=0`). `SAGUARO_GLM_MULTI_DUMP=<file>` also writes every sequence's tokens there, a line each (then the lone run's), to compare two builds or settings token for token |
| `SAGUARO_GLM_THINK_RESERVE` | 1024 | the server: the token reserve for the final answer when a request's output limit is tiny. The config's `"thinking_budget"` (default no limit since 1.3.3; GLM Maya-XS 8192) is lowered by a request's `max_tokens` (or the context left) only when that limit is 1024 tokens or fewer (a side request such as a title): then a quarter is kept for the answer, with this preferred floor, capped at half the limit so reasoning still has room; the forced `</think>` token also counts toward the limit. A larger `max_tokens` is the cap on the whole output and leaves the thinking budget as it is (a chat client's 4096 no longer closes the thinking at ~3K tokens; a thinking that reaches the limit ends with `finish_reason` "length"); the reserve can also be supplied as `SAGUARO_GLM_THINK_RESERVE` in the run config's `env` |
| `SAGUARO_ENGINE_STALL_S` | 90 | the server: an engine silent this long that also used no CPU, disk or GPU in that time is stuck - it is ended, the request gets an error and the next request starts it again (a silent engine that is working is never ended); `0` = off |
| `SAGUARO_START_RETRY_S` | 30 | the server: after a start that failed (the card held by another program, a GPU that fell off the bus), no request tries to start the engine again for this long - it gets the 503 with the reason - and after that a request does (a card another program held frees up; hammering it every request only delays that); `0` = try again at once |
| `SAGUARO_REQUEST_TIMEOUT_S` | 300 | the server: the seconds one socket read or write may wait - a client that sends half a request and nothing more must not hold its thread for ever. Per operation: an answer that writes nothing while it thinks is not cut |
| `SAGUARO_REQUEST_QUIET_S` | 900 | the server: a running request whose engine has printed nothing of its own (no `T` / `PP` / `DONE` line) for this long is ended with an error and gives its queue place back - a prompt read reports `PP` as it goes, so quiet means lost, not busy; `0` = wait for ever |
| `SAGUARO_DRAIN_S` | 60 | the server, `--parallel`: after a cancel, how long the stopped request's own engine lines are waited for before its queue place goes free - an engine that does not honour its STOP (or has let the request id go) would otherwise hold it for ever; a stuck engine there is ended by the stall watchdog |
| `SAGUARO_CANCEL_STOP` | unset | the server: a cancelled or disconnected request on an engine that can pause (`READY ... pause`) is stopped with `PAUSE keep`, so the engine keeps the conversation - the prompt's state set aside for the next turn - instead of `STOP` dropping it and the next prompt re-reading all of it; `1` = the old `STOP` (upstream #941) |
| `SAGUARO_WATCHDOG_S` | 180 | the engine: a request that finishes no prompt layer and no token for this long has hung, even with a thread spinning (#40). The engine writes where it stopped to its log (on Windows also `maya-stall-<pid>.dmp`, every thread's stack: attach both to an issue) and ends; the request gets an error and the next request starts it again. `0` = off |
| `SAGUARO_STALL_WARN_MS` | 1500 | the engines (GLM, DeepSeek, MiniMax, Inkling, Ling, Hy4): the batch stall detector (the no-hard-stalls rule, ported from the Qwen engine). While requests are decoding, one log line names the operation that held the serve loop - a conversation's save, a slot taken back, an elastic backing - whenever no token went out for this long: `saguaro batch: stall <N> ms: <the step>`. The first step whose end finds the gap past the bar is the one that held it; one line per stall, quiet until the next token. It never changes a token (a couple of clock reads per operation); `0` = off |
| `SAGUARO_DS4_WATCHDOG_S` | 600 | DeepSeek's engine (`saguaro-ds4 --serve`): a request whose prompt, tokens and steps between stop moving for this long has hung (#539, #494: a tensor-parallel group with one GPU spinning and the other idle). The engine writes where the main thread and each GPU's thread of a prompt were (`saguaro ds4 serve: where it stopped: ...`) and ends; the request gets an error and the next one starts it again. `0` = off. Not this setting's, and always on: a request that leaves a GPU holding layers in a fault (an illegal address, a failed launch - every later call on that GPU fails) or the prompt path's room not handed back ends the engine the same way once that request's error is out (`saguaro ds4 serve: a GPU's state is unknown after this request`, exit 3), and the next request - even one already waiting - starts a fresh one; before, it stayed up and refused every later request until a restart by hand |
| `SAGUARO_HTTP_BACKLOG`, `SAGUARO_MAX_BODY_MIB` | 256, 256 | the server: connections that may wait to be accepted, and the largest request body in MiB (a larger one gets a 413 before it is read) |
| `SAGUARO_ENGINE_QUIT_S` | 50 | the server: how long the engine gets to end (and keep its conversation, with `SAGUARO_GLM_SLOT_KEEP`) after a stop - SIGTERM and SIGHUP are handled like Ctrl+C, a second one is ignored (a second Ctrl+C ends the server at once); a supervisor's own grace (llama-swap's `unloadTimeout`) should exceed it |
| `SAGUARO_ENGINE_WRAP_S` | 40 | the server: on a stop, a request in progress is wrapped up instead of dropped - its thinking is closed at once and it answers for up to this long (then it is cut), so the client gets an answer and the turn ends; requests still queued are refused. Keep it plus the engine's end inside the supervisor's grace (llama-swap's `unloadTimeout`); `0` = cut at once |
| `SAGUARO_SHUTDOWN_S` | 15 | the server, Qwen engine (batch protocol): how long the server-side shutdown gives the engine to end on its own after STOP + QUIT before it says what its exit save holds; once it says (`INFO exit_save_s=`), the wait is that save's budget plus the time to free the memory the engine holds (a second a GiB of its resident memory, +10 s). Past it the server sends SIGKILL - the engine ignores SIGTERM under `--serve` by design - and waits for the killed engine as long as freeing its memory takes (at least 20 s, a line every 10 s); still running then, it says so in one line. `0` ends the engine at once. A supervisor's stop timeout must cover the whole stop: see `"exit_save_timeout_s"` |
| `SAGUARO_FATAL_EXIT_S` | 10 | the server, Qwen engine: after the engine prints a fatal line (one whose GPU state cannot be drained) the server gives it this long to end *itself* before it kills it - recent engines exit on their own in milliseconds, so the reload reports the engine's exit code instead of the kill; an older build waits this grace out. `0` = kill at once (the pre-1.2.5 shape) |
| `SAGUARO_SUPERVISOR` | auto | the server: the name of a model switcher that owns this server's starts, stops and switches. Left unset it looks at its parent process (llama-swap: our parent after its shell exec'd us) - when its `cmd:` starts us through a wrapper script the parent is that script and the name is missed, so behind llama-swap say it outright: `SAGUARO_SUPERVISOR: llama-swap` in the model's `env` (what that takes over: `/health` names the supervisor, the page's Models list is llama-swap's own, and model switches, config writes, port moves and updates are refused with 409 - the page never fights the supervisor; `""` says there is none). The page's polls ask llama-swap's `/running` either way (P125n: they never load an unloaded model on their own) |
| `SAGUARO_UPDATE_REEXEC` | unset (the update sets it) | the installer's `--update` (the stock update path for a supervised install): the update that moved the checkout re-execs the new version's `saguaro.py` once - so a release's own update rules apply to this update - and sets this to `1` for the child; a re-exec already carrying it does not re-exec again. Internal: nothing to set |
| `SAGUARO_FAIR_SLICE_S` | 0 (off) | the server: an answer that has been decoding this many seconds while another request waits gives the engine to it and continues afterwards, from where it was (the engine keeps its state with what it wrote: one token is read again). Concurrent chats and an agent's side requests no longer wait for a whole answer (4x RTX 4090, a short question during a 3000-token answer: first token after 34 s -> 13-17 s at 15-20). Each switch sets a conversation aside on disk (0.1-1 s up to 100K tokens on a SATA SSD array), so a slow disk wants a longer slice |
| `SAGUARO_LATE_CLOSE` | on | the server, GLM: after the thinking budget closed the thinking, the model's own second `</think>` in the answer (outside code, before any tool call) ends the thinking there - the tag is dropped, and a whole (non-streamed) Chat Completions reply moves the text before it to `reasoning_content`; a stream already sent it. `0` = off (the second close is dropped and its text stays in the answer). Upstream #1286. |
| `SAGUARO_LOOP_GUARD` | on | the server, every model: an answer that falls into a loop (one block of tokens repeated back to back) is caught as it starts and steered out of it - see [The loop guard](#the-loop-guard). `0` = off (as `"loop_guard": false` in the config) |
| `SAGUARO_LOOP_GUARD_HESITATION` | off | the server, every model: the hesitation half of the loop guard - a model stuck writing short prose lines again and again while it thinks ("Wait." / "Let me check." ...) is closed out of it: every 128 thinking tokens the last 16 non-empty lines are scored (15+ must be short prose - 56 characters or fewer, 9 words or fewer; code, JSON and list lines skipped), and past 0.65 the thinking closes with the model's own end-of-thinking token and it answers, the sampling never changing. Normal thinking, plans as lists, code, JSON and varied short lines score 0. See [The loop guard](#the-loop-guard). Off by default (the 1.3.8 integration's default until the card A/B proves it); `1` = on (the exact loops keep `SAGUARO_LOOP_GUARD`) |
| `SAGUARO_LOOP_GUARD_COLLAPSE_MAX` | 32000 | the server: how many characters of conversation (content, reasoning and tool calls, roughly tokens x 3.5) the loop guard may still rewrite history in. Above it the prompt is left whole - a collapse changes the prompt's prefix, so the engine's snapshot and checkpoints no longer match and the whole conversation is read again (a 126K-token prompt: 16 chunks, about 2 minutes). The generation-side protections (`stops_short`, `keep_going`, the repetition penalty) still apply there. `0` = no limit, the behaviour before this setting. See #702. |
| `SAGUARO_LOOP_GUARD_MEMO` | off (0) | the server: `1`: the loop guard's scans of the whole conversation on every request (`tool_blocked`, `echoes`, `tool_repeat`, `collapse`, `said_before`: 34 ms at 1,700 messages, measured on the CPU) keep what they work out of one message's own text - a call's arguments and a tool result in one form, the pieces of the model's reasoning and text - by that text; everything that looks across messages (counts, runs, the window since the user's last message) is still worked out every request, so the results are the same for every conversation, edited, cut or interleaved (5 ms at 1,700 messages). Three memos of at most ~32 M characters each (two generations; what the current requests use stays). The collapse limit is also checked as the characters are counted, not after counting them all. Upstream #1142. |
| `SAGUARO_THINK_RECLOSE_HOLD` | 400 | the server, DeepSeek: after the thinking closes, up to this many characters of the answer's first text are held back (a tool call or a new thinking releases them at once); a second close turns what was held into reasoning, and the reasoning token count follows. The tokens are the same, only their label moves. `0` = no hold. See #1392. |
| `SAGUARO_MODEL_MANAGEMENT` | on | the server: llama.cpp's model management endpoints `POST /models/load`, `POST /models/unload` and `GET /models/sse`, for API clients and commands (load the model, free its GPU memory, watch its state). They need the API key when one is set. `0` = off (as `"model_management": false` in the config); off, they answer 404 |
| `SAGUARO_LOAD_BY_NAME` | off | the server, needs model management on: `1` = a chat request (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`) whose `"model"` names another installed model - its config name or the model's own name, case-insensitive, as `/v1/models` shows them - switches to it the way the Models page's Switch and `/models/load` do (one log line naming the caller: `[saguaro] model switch: OpenAI load-by-name: <requested> -> <config> (from <address>, User-Agent "...")` - every switch and every unload by request logs one like it, with the path it came by), so a client that sends a model id (opencode, Hermes) gets that model, like llama-swap. The request itself gets a 503 with `Retry-After`: the switch ends this server and Saguaro starts again with the named config, so it cannot be answered from here - retry it once `GET /v1/models` shows the new model loaded. A request running on the current model is never cut short: the switch waits for it. F11: the request's `"model"` is checked on every answer path whatever this says - a request naming another model is never answered by the loaded one: the loaded model's own names (its `/v1/models` id, its config's stem, the model's name, an `"aliases"` one) are answered; a name no installed model has (a client's own, such as Claude Code's `claude-...` or `gpt-4o`) is answered by the loaded model and logged once per name; with this setting off, a name for another installed model is a 409 naming the loaded model (the Ollama `/api` and `/models/load` keep switching as they always did). Every refusal logs one line: `[saguaro] model refusal: <path>: "<requested>" -> <code> (from <address>, User-Agent "...")`. Needs the API key from another device, like `/models/load`. As `"load_by_name": true` in the config; `0` turns it back off |
| `SAGUARO_VIDEO_MAX_FRAMES` | 240 | the server (GLM): the most frames a video may give (read at 4 a second, so 240 = a minute); a longer video is refused before it is decoded, with its length in the message. Every frame takes an image's share of the context. Videos need ffmpeg and ffprobe installed |
| `SAGUARO_FAIR_READ_S`, `SAGUARO_FAIR_READ_YIELD_S` | 0 (off), 30 | the server, several conversations at once: a prompt the engine has been reading this many seconds while another request waits behind it (sent, nothing heard from it yet) is paused at the engine's next chunk - the engine keeps what it read - and goes on with the rest once the waiting requests have started (at most the yield seconds later). A short turn no longer waits for another chat's whole long read; the read loses a pipeline refill per pause. After upstream PR #144's design |
| `SAGUARO_PRIORITY_AGE_S` | 0 (off) | the server: set above 0: a queued low request that has waited this many seconds counts as a normal one (see Request priority below). Off by default: a low request waits as long as a higher-priority one uses or waits for the model - it is never dropped or errored for waiting |
| `SAGUARO_PRIORITY_IDLE_S` | 5 | the server: the idle rule for `low` requests (see Request priority below): a low request starts, or resumes after a pause, only when nothing normal or high runs or waits AND none finished in the last this many seconds - so a person's follow-up a few seconds after an answer finds the model where they left it. `0` = no grace. 5 through 1.2.5: P125j briefly shipped 0 - a QFN prompt read steps aside at its next LAYER, not only at a chunk's end - but that cut works only on the SOLO read that keeps its rows (a batch slot's read is never cut, and the engine arms the layer pause only at the read that captures it), so the grace is back at 5 until the pause covers every lane; set it to 0 yourself only where those cuts actually happen; Settings > Network changes it at once and saves it as `"priority_idle_s"` in the run config |
| `SAGUARO_PRIORITY_READS` | off | the server (and the QFN engine, through the inherited environment): `1` arms priority-aware prompt reads (P4). On, the driver's read queue (`serve/qfn_engine.py`) orders its waiters by the request's queue level - a high request's read goes first - and a lower-priority read in flight gives way (`BYIELD`, keeping the part it read) when a high request arrives for the lines, while a high read never gives way; the model-id level suffix (`"<model>:high"`), the `done:` `prio=` tag, the `GET /metrics` `totals.by_priority` key and the per-priority INFO tally line are all behind it too, so off everything is exactly the base's (the reads schedule as before). The engine-internal gap scheduling (the smaller chunk / decode share for reads beside the decoding slots, `priority_reads.hpp::decide`) still lands with the card-box follow-up - it needs a GPU build to run |
| `SAGUARO_WAIT_EVENT_S`, `SAGUARO_WAIT_SPACE_S` | 15, 20 | the server: how a request that had to wait - queued in the FIFO at least once, or paused for a higher priority - keeps its client, which sees nothing of it. Only a request that waited changes its framing; one that never queued and never paused streams and answers exactly as before, however slow it is. For one that waited: after the second many seconds without a real event its stream adds one empty event beside its keep-alive comments (chat completions a chunk whose delta is `{}`, `/v1/messages` an Anthropic `ping`, `/v1/responses` another `response.in_progress`; the ollama-style streams send nothing - an empty line would break them), never text in the answer; a non-streaming one gets its 200 and headers and a space every `SAGUARO_WAIT_EVENT_S` until the JSON - at once when it is paused, `SAGUARO_WAIT_SPACE_S` after its wait started when it only queued - spaces before a JSON body are valid, and from the headers out an error cannot change the status any more (it says so in the log once) |
| `SAGUARO_QUEUE_PING_S` | 2 | the server: how often a request waiting for its turn (or paused) sends a keep-alive comment to its client |
| `SAGUARO_UPDATE_CHECK` | on | the server: `0` turns off the dashboard's new-release check (it asks GitHub at most once every six hours); see [Setup](SETUP.md) |
| `SAGUARO_UPDATE_REEXEC` | (set by the update) | `./saguaro.sh --update` sets it when it re-runs itself as the version it just checked out (so that version's own update rules apply); a run that finds it set does not re-run again - not a setting to set by hand |
| `SAGUARO_UPDATE_FROM` | (set by the update) | the installer: the ref the checkout was at before `--update` moved it, noted by the parent for the run it re-execs, so the re-exec'd version can put the checkout back if the update cancels (CTX-8 / D-033); a run that finds it set uses it as the ref to restore - not a setting to set by hand |
| `SAGUARO_BUILD_OUTPUT` | unset | the installer: `full` prints every line of the compilers on the screen, as setup's `--full-build-output` does (see [Setup](SETUP.md)); without it each compile step shows one progress line |
| `SAGUARO_NO_BROWSER` | off | the start never opens a browser at this start (the same as `"open_browser": false` in the config - for a server restarted often, or one only reached through its API) |
| `SAGUARO_SERVER_LOG` | the config's `"log"` | the server: this server's own `[saguaro]` lines go to that file as well as the terminal (the engine's output is already appended there, so the file tells both sides of a request); `0` = terminal only |
| `SAGUARO_SAVINGS_PATH` | `var/state/token-savings.json` in the install | the server: the file the token count and the Savings figures are kept in (by default one file for every config of the install; the older beside-the-config ledgers are folded into it at the start); `off` keeps none |
| `SAGUARO_PACK_TEMPLATE` | unset | the server: `1` lets a GLM-5 pack answer with the chat template that ships with it, instead of the server's `glm5_chat_template.jinja` (which otherwise replaces a pack's - CYBER-FROST always keeps its own) |
| `SAGUARO_PULL_COMMAND` | unset | the server: a JSON list naming the command that downloads a model, `{model}` replaced by the repo id - it replaces Saguaro's own download in the Models page's download slot |
| `SAGUARO_RESTART_ON_UPDATE` | unset | the server: set by `saguaro.py` when it starts the server (so it can start it again): a saved port then applies at once - the server ends and starts again on the new port - instead of only at the next start by hand |
| `SAGUARO_CUDA_STACK_BYTES` | unset (the driver's stack limit stands) | The per-thread kernel stack limit, in bytes, the engine's CUDA kernels run under - `cudaDeviceSetLimit(cudaLimitStackSize)` on every GPU the engine binds (its primary, the expert-helper and peer cards; Strata PR 9092 + #8973's opt-in, ported). The limit decides only whether a kernel whose compiled stack frame is larger than it launches at all (a kernel needing more stack than the limit fails its launches with an out-of-resources error); no kernel's arithmetic reads it, so the output bits are identical with it set or not (0 ULP). A value BELOW an engine's largest frame breaks that engine's launches, so it must be at or above the largest. Measured largest compiled frames (sm_75, CUDA 13.1's ptxas, this tree): the engines linking the shared GPU kernel library - saguaro-glm, -ds4, -ling - top out at 1024 bytes (`sampler_kernel<2>`, src/kernels/cuda/sampler.cu); the others' own largest: saguaro-mm3 512 (`markov_sample_kernel`, mm3_kernels.cu), saguaro-ik2 288 (`off_lane_plan_kernel<false>`, ik2_off.cu), saguaro-hy4 64 (hy4_kernels.cu); saguaro-qfn's is 432 (`native_gu_swiglu_kernel<29, false>`, iq_kernels_qwen4.cu; runner-up 400, qsa_decode_attn.cu) - so 1024 covers every engine measured here and 512 covers saguaro-qfn; the Pascal (sm_61) frames were not measured here (this machine's CUDA 13.1 dropped compute_61), so re-measure with `ptxas -v` before going below a stated largest on a Pascal card. The driver's default is device- and driver-dependent (commonly quoted as 1024 bytes a thread), so the switch is for a launch that fails out of resources, or for Strata's configuration; raising the limit can make the driver reserve more VRAM (Strata measured +190..222 MiB on their cards), so A/B it on yours. HIP / SYCL / Metal builds have nothing to set here (the wave's scratch size is fixed at compile time) and say so once if it is set. Read by saguaro-qfn (primary, helper and peer cards), saguaro-glm (each split part and its expert helper) and strata-device's diagnostics; the other root engines (saguaro-ds4 / -hy4 / -ik2 / -ling / -mm3) do not read it yet and keep the driver's limit. Not this setting's neighbour: `SAGUARO_SM75_STACK` (a per-arch table of tuning defaults) |
| `SAGUARO_METAL_ARENA_GB` | the setup sizes it | the Qwen engine on Apple Silicon (maya-metal): the streamed expert arena's size in GB of unified memory for the most-used experts; more is faster while macOS does not swap. The setup sizes it from the machine's RAM and keeps a value set by hand |
| `SAGUARO_METAL_PRESSURE` | 1 | the Qwen engine and GLM's maya-metal on Apple Silicon, experts streamed (GLM: its expert pool, down to the least a prompt needs). GLM (unchanged): when macOS's memory pressure is warn its pool gives back 1.5 GB every 2 s, at critical half of it, and grows back once memory is free again; `0` turns it off. The Qwen engine's streamed arena moved to the shared-mode pressure path (MU-2): the `pressure` thread's Mac sampler decides (a warn gives 1.5 GB, a critical half the pool in use; the regrow waits 10 s normal and keeps macOS's available share a step above the warn floor), the drain gates it - a give is skipped while the available share is high (macOS's level lags its own count) and gives stop after one that freed nothing until the pressure clears - and the arena gives back and regrows through the give-way table (off in dedicated mode, MEM-11). Here `0` stops the engine's idle-K/V give-way level read only; the arena's give-back follows the memory mode |
| `SAGUARO_METAL_EXPERT_PROFILE_SAVE` | the compiled Qwen4 setup sets it when streaming | saguaro-qfn on Apple Silicon (Qwen3.8-Flash-Next, Qwen4-35B-A3B) streaming their experts: where the arena writes the routing it saw (an expert profile, most-routed first) every 4096 decode windows and at exit; the next start fills the arena from it (`--expert-profile`) |
| `SAGUARO_IK2_RAM_GB` | unset (no cap) | the most RAM in GiB the experts no GPU holds take (NVIDIA on Linux; the setup's RAM question writes it): the most-picked kept, the rest read from the files when picked (the page cache, which the system takes back first) on the cache path. The same answers, slower decode below the experts' size; under the experts' size it runs the cache path in place of the dynamic GPU cache (same bits; a cap they all fit under keeps the dynamic cache); refused with `SAGUARO_IK2_CPU=1`, and a start NOTE says where it is ignored - see [INKLING2.md](INKLING2.md) |
| `SAGUARO_IK2_KV` | `f16` | Inkling 2's KV cache format: `f16` or `fp8` (half the cache; a few top-1 tokens can differ) - see [INKLING2.md](INKLING2.md) |
| `SAGUARO_IK2_VRAM_TRACE` | off | `1`: every VRAM allocation of 1 MiB or more with its source line and the card's free memory after it, as the load makes them; `2`: every allocation (tests) |
| `SAGUARO_IK2_RECENT` | off (off until the fleet's cards A/B it - the engine switches it on by itself in the bus-fetch decode mode of a looped model from the second start of a Linux + NVIDIA PC there; not yet here, and not on Windows until those cards answer) | `0`: off, `1`: on wherever it can run. The recent experts (one GPU's offload path, the decode mode that fetches every missing expert over the bus; not on a split, not with the dynamic GPU cache, no KV streaming or drafting on the offload path): a part of the VRAM tier's room becomes staging slots that keep the last tokens' fetched experts, so a token finds there what the tokens before it fetched; a prompt reads a kept expert in place, as it reads the tier's. The same answers; nothing where every expert is in VRAM; decode clearly faster on an 8 / 10 GB card in that mode. Windows (compiled, not run on a PC of ours): the kept experts leave more of the model pinned in RAM, and a refused staging allocation ends the keeping for the run in one line, the load going on (`1` on there without the budget check). `N` (2 or more): N staging slots in all (tests) |
| `SAGUARO_IK2_RECENT_PCT` | `25` | the recent experts' share of the tier's room in percent (at most the bytes of the experts the room does not hold), dealt over the slot sizes by a token's layer visits (tests) |
| `SAGUARO_IK2_WLEND`, `SAGUARO_IK2_WLEND_CHECK` | off (off until the fleet's cards A/B it - upstream turns it on by itself in the bus-fetch decode mode of one NVIDIA GPU's offload path) | `0`: off, `1`: on wherever it can run (lane parity too; not with the dynamic GPU cache, no split, KV streaming or drafting on that path). Work-buffer lending: the prompt pass's work buffers are sized for a whole chunk and a token uses their first rows only, so between prompts the rows past the first 128 hold more experts - the next most picked outside the tier - and give them back before a prompt chunk runs. The same answers; it pins and allocates no memory of its own. `SAGUARO_IK2_WLEND_CHECK=1` (tests): every lent expert compared with its bytes in RAM when it is given back |
| `SAGUARO_IK2_HEADROOM_MB` | unset (off) | for tests (giving the memory back to other programs is not proven yet): `N` = MiB of the card's memory always left free; what is free above N at a request's first token goes to a block of its own that holds more experts (through prompts too), freed at once when other programs leave less than half of N free. The same answers; the same layouts as `SAGUARO_IK2_WLEND` |
| `SAGUARO_IK2_HOT_POOL` | `0` | `1` with `SAGUARO_IK2_HOT=1` (one GPU, the bus-fetch decode mode): the learned placement deals a slot size's places over all its layers (a looped layer's expert counts every visit; `SAGUARO_IK2_HOT_PRIOR` tokens, 2048, of an even prior) instead of layer by layer. Tests: no gain measured on new prompts beside the recent experts. Intel GPUs (the hot cache itself): on for every model, the trade between any two experts of a slot size whatever their layers |
| `SAGUARO_IK2_KEEP_EST` | off (`1` asks for it, and it takes effect only where the kept experts are on - `SAGUARO_IK2_RECENT=1`; upstream has it on by default where its recent experts switch on by themselves, which this tree has not switched on yet) | `0`: the decode mode's estimate as before. On: the bus-fetch side counts only the misses the recent experts and the lent rows leave - this PC's own measured share (kept in the calibration file + `.keep` after a bus-fetch run), two thirds of them before a PC has measured |
| `SAGUARO_IK2_TIER_CACHE_MIN` | on (Windows with one NVIDIA card only; nothing elsewhere) | `0`: the offload path's VRAM tier plan as before. On Windows the experts the tier does not hold are pinned in RAM for the GPU and Windows locks only part of the RAM: where they pass the process's pinning budget (read through DXGI, no pin tried), the tier's pools are planned with the cache path's least a pool from the start, so a refused pin lands on a cache path that can run them instead of ending the start; one NOTE line says so |
| `SAGUARO_IK2_LANE_ROWS` | the CPU's best | tests: the CPU lane's rows in a form below the CPU's best (`avx2`, `scalar`) - the same answers, the speed of a CPU without the better form; its own calibration |
| `SAGUARO_IK2_LANE_TUNE` | on (lane parity, the lane's size left to the engine) | the CPU lane's size chosen while it decodes: the lane is made at its largest (every logical CPU of the process but one, left to the thread that waits for the GPU) with the threads past the size in use asleep, and a trial measures the candidate sizes on the answers' own tokens - a few tokens a size in turns up and down, round after round, over as many answers as it takes (sizes far behind leave it after the first rounds; a many-core PC's sizes past its cores are not tried), the time between two decoded tokens only (never a prompt read, a pause or an answer's first tokens). Kept: the smallest size that is not behind the best by more than the trial's own measured noise (0.75% at least, 1.5% at most), so sizes that cannot be told apart leave the most CPUs to other programs, and every logical CPU but one is used only when that is measured the best. Written beside the calibration (`SAGUARO_IK2_CALIB`'s file, key `...|size|h<share of the experts in RAM>`, with the rounds and the noise it rests on); later starts read it back. Every 2,000 decoded tokens (twice as far apart each time it agrees) the size kept is tried against its two neighbours again and changes only when another beats it by more than the noise and 1.5%. The same answers at every size. Other programs: a trial waits while they use 1.25 CPUs or more over two seconds (one line says so, one when it goes on; the rounds measured before stay); outside a trial the lane gives back the CPUs they need beyond the free ones at once (half of its size at most, never under one thread a core but one) and takes them again after 1.5 quiet seconds. `0`: the size the load's timing picks, as before; a number above 1: the decoded tokens between two looks. `SAGUARO_IK2_LANE_TUNE_LOG=file`: every token's size, time and state. Not used with `SAGUARO_IK2_LANE_THREADS` |
| `SAGUARO_IK2_HFETCH` | on by default on Intel GPUs on Windows (the offload path, one GPU, mode A); off on Intel GPUs on Linux; not a setting on NVIDIA and AMD cards | `0`: off (the copy kernel, as before); `1`: on, on Linux too. Intel GPUs: a token's experts that are fetched from RAM are copied by the host while the experts the card already holds run, the fetched ones right after - the same answers. Measured on an Arc B580 on Windows; through WSL2 it was not a gain, so it is off there unless set (`SAGUARO_IK2_AHEAD=4` rides its look-ahead on it there) |
| `SAGUARO_IK2_SLOT_BG` | `1` (on) | the serve loop's kept conversations leave host memory on a writer's queue, never on the serve thread (the shared `BgWriter`, bl10): a trim that would write a conversation to `SAGUARO_IK2_SLOT_DIR` submits it and moves on - the entry is 'writing', no longer counted against `SAGUARO_IK2_KEEP` / `SAGUARO_IK2_KEEP_GB`, and its "went to the folder" line comes when the next request drains the result. At most twice `SAGUARO_IK2_KEEP_GB` in RAM during the writes; over that the write is synchronous, as before. A conversation taken back while its write is in flight claims it (the write is dropped or stopped, the rows in RAM are used - no read). The engine end gives the writer 45 s and says how many were written / dropped. `0`: synchronous, as before bl12 |
| `SAGUARO_HY4_HOT` | on | Hy4-Flash: in a layer whose routed experts a GPU holds only some of, the hot ones the CPU lane would run are swapped into VRAM from a learned profile (`SAGUARO_HY4_HOT_LEARN=1` learns it again); `0` off; under tensor parallel only when set to `1` ([HY4-FLASH.md](HY4-FLASH.md), [TUNING.md](TUNING.md)) |
| `SAGUARO_HY4_SLOT_BG_GB` | 8 | Hy4-Flash's saved conversations (the folder `SAGUARO_HY4_SLOT_DIR` keeps aside, [HY4-FLASH.md](HY4-FLASH.md)): a conversation set aside by another request, or at the engine's end, is written to the folder on a writer thread - captured to RAM on the serve thread (the GPU's rows only) and written behind it - when it is at most this many GB, so the next request does not wait for the disk. The queued and running writes hold at most this much RAM together; a larger conversation, or one with no room in the hold, is written in line as before (said once why). `0` = off - every save in line. A read-back of a conversation whose write is still running waits it out (the read-back's note says how long); the engine's end gives the queued writes 45 s, then goes on without them |
| `SAGUARO_HY4_RMS_SPLIT` | on | Hy4-Flash: the RMS norm of a few rows (32 or fewer - a decode's window) runs over more of the GPU instead of one SM per row - a row's squares are summed in the kernel's own order over eight warps (pass one), then the row is scaled and rounded as before (pass two); the same sums in the same order, the same bits. Needs `SAGUARO_HY4_RMS_AHEAD` (on). `0`: the one-block kernel, as before ([HY4-FLASH.md](HY4-FLASH.md)) |
| `SAGUARO_HY4_HC_SPLIT` | on | Hy4-Flash: the hyper-connection's finish runs over more of the GPU instead of one SM per token - a token's 512-thread block was one SM's work: its sums are made in the kernel's own order over four blocks of four warps (pass one), then the row is normed and rounded to int8 as before (pass two); the same products and sums in the same order, the same bits. `0`: the one-block kernel, as before ([HY4-FLASH.md](HY4-FLASH.md)) |
| `SAGUARO_HY4_LEND` | off (`1`: on) | a PC whose GPU holds only some of a layer's routed experts: between prompts a GPU's prompt buffers (the one block a prompt chunk works in, about 1.2 GB per 1,024 tokens of `--chunk`) sit idle but for a token window's few. With `1` the rest of that block holds more of the GPU's layers' routed experts - the most used ones the CPU lane would run (by `SAGUARO_HY4_HOT`'s scores, else the profile's counts) - so a token runs them on the GPU. A prompt of more than a token window (16 tokens) first takes them all out of use and frees the room its chunk needs (a short prompt frees only the least used few); after it the kept ones come back and the freed room is filled again from the model's file, by background threads during the answer (`SAGUARO_HY4_LEND_THREADS`) and the rest at the request's end. The experts the GPU runs change only between requests, as with `SAGUARO_HY4_HOT`: an answer runs on one placement. The start says `INFO lend: CUDA<n> lends <x> GB (<k> experts)`, or `INFO lend: off (<reason>)` where it does not lend: with the GPU fetch (`SAGUARO_HY4_FETCH`, which owns the slots), tensor parallel, the DFly2 drafter, `SAGUARO_HY4_KV_GROW` (it renumbers the experts' slots between answers, which would leave the lent ones pointing at the wrong slots), the MTP block loaded (unless `SAGUARO_HY4_LEND_MTP=1`), `--chunk` at the token window, or every expert in VRAM. It works beside `SAGUARO_HY4_HOT` (a lent expert counts as one in VRAM; no expert is held twice), `SAGUARO_HY4_PSTREAM`, `SAGUARO_HY4_PP` and pictures (a picture frees the room it needs first). An expert that moves between the VRAM and the CPU lane changes the answers' last bits, so answers can differ from those with it off (as with `SAGUARO_HY4_HOT`); unset or `0`: nothing is made and nothing changes |
| `SAGUARO_HY4_LEND_MTP` | off | with `SAGUARO_HY4_LEND=1` and the MTP block loaded: `1` lends beside it - the block's passes between prompts go in pieces of the token window's 16 rows, the room its buffers have then. Unset, the MTP block keeps lending off (its INFO line names this switch) |
| `SAGUARO_HY4_LEND_NOSTAGE` | 512 | `SAGUARO_HY4_LEND=1`: a prompt of up to this many tokens (and under a full `--chunk`) is read without the staging slots - its experts outside VRAM run on the CPU lane, none streamed - so a short turn frees little more than the token window's buffers. A chunk `SAGUARO_HY4_PSTREAM` streams keeps the slots whatever its size |
| `SAGUARO_HY4_LEND_THREADS` | 2 | `SAGUARO_HY4_LEND=1`: the background threads a GPU that copy the freed room's experts back from the model's file during the answer |
| `SAGUARO_HY4_LEND_ASYNC` | on | `SAGUARO_HY4_LEND=1`: `0` copies the freed room's experts back before the prompt's call returns, so its answer runs on them (a longer wait for the first token); on: in the background during the answer, the rest at the request's end, and the next request runs on them |
| `SAGUARO_HY4_LEND_LOG` | off | `SAGUARO_HY4_LEND=1`: `1` logs the records at the start, and each prompt's and each picture's carve (what it kept and freed), each refill and when it was published |
| `SAGUARO_HY4_LEND_FAULT` | off | a test knob for `SAGUARO_HY4_LEND`: `once` makes the first copy a background copier thread issues fail, once a run (its expert is copied again in line between requests, as after any failed copy); `always` makes every refill copy after the load's first fill fail, the background ones and the in-line ones. A copy that fails in line (between requests, or at a prompt's end with `SAGUARO_HY4_LEND_ASYNC=0`), or background copies that fail three requests in a row, turn lending off for the rest of the run: one line on stderr, the lent experts back on the CPU lane, the prompt buffers as without `SAGUARO_HY4_LEND`. So with `SAGUARO_HY4_LEND_ASYNC=0` (no copier threads) `once` never fires, and the first failed copy - `always`'s first - turns lending off |
| `SAGUARO_IK2_PASCAL_BLOCK` | on (Pascal; nothing on newer cards) | `0`: drafting off on Pascal, as before the verify window's kernels. On a machine of real Pascal GPUs only (Tesla P40 / GTX 10, compute capability 6.x) the engine's verify window runs on its own kernels - each of a group's rows the one-token kernel's to the bit, the group's weights read once for its members - so it drafts with the token path's own arithmetic; a newer GPU beside a P40's, or `SAGUARO_IK2_BLOCK_EXACT=0`, leaves it off (a NOTE says so). See [INKLING2-MINI.md](INKLING2-MINI.md) |
| `SAGUARO_IK2_DRAFT_POLICY`, `SAGUARO_IK2_DRAFT_CONF` | `by_pos`, `on` | Inkling 2's drafting: how a step's window is chosen. `geo`: one acceptance for all positions, as before. `prob`: the window from the drafter's own probability of each draft (its softmax over the vocabulary, the int8 fold; `SAGUARO_IK2_DRAFT_CONF=0`: the width by position alone, as before) - the drafter drafts first, and the window ends where the next draft's expected token no longer pays its slot's time at the rate the answer runs at; the chance a draft is kept is learned from the drafts the model judged, by probability and position, greedy and sampled requests apart (before any record: the drafter's probability itself). A start begins with the rule by position and the rule by probability takes over once its record has learned (`SAGUARO_IK2_DRAFT_START`). The decision only: the tokens are the same |
| `SAGUARO_IK2_DRAFT_START`, `SAGUARO_IK2_DRAFT_LEARN` | `1` (AMD: `0`), `16` | how `SAGUARO_IK2_DRAFT_POLICY=prob` starts. `1`: a start chooses its windows by position with the costs it always started from, the record of the drafts judged learning from those windows, and the rule by the drafter's probability takes over - greedy and sampled requests each on their own record - once every probability bin that holds a tenth of the judged drafts or more has `SAGUARO_IK2_DRAFT_LEARN` of them (16: four times the weight the rule gives the drafter's own probability); the costs then become the measured ones (the plain token's, the windows' without the drafter's step). `0`: the rule from a start's first token, the first plain token's time scaling the widths' costs - the default on AMD, where it was measured so. The decision only: the answers are the same |
| `SAGUARO_IK2_DRAFT_REST`, `SAGUARO_IK2_DRAFT_TRUST` | `0`, `0` | opt-in rests of the drafter, with `SAGUARO_IK2_DRAFT_POLICY=prob` running. `SAGUARO_IK2_DRAFT_REST=N`: while the drafting steps lose time on balance - over about thirty of them - the drafter rests after one that lost, 1, 2, 4 .. plain tokens, N the most; a step that won halves the rest, a balance back above zero ends it. `SAGUARO_IK2_DRAFT_TRUST=1`: the drafting judged by what the answer really ran at - every step, the drafter's steps that gave no window included, against plain tokens: where a stretch of 12 tokens and the request's longer run both ran slower than plain tokens the drafter rests 48 plain tokens, four times as long after each further stretch that lost, a stretch that clearly paid one level back; text the drafter follows on the whole never rests. The decision only: the tokens are the same |
| `SAGUARO_IK2_PFX_WIN` | `0` | `1`: a prompt of 2 .. 96 tokens runs through the verify windows, 8 tokens a window - a window's rows are the one-token path's to the bit, its dense weights read once for its tokens (the exact window's own check). On a PC bound by its memory bus the chunk path reads such a prompt no faster than it decodes. The answers are the same |
| `SAGUARO_IK2_RDNA_PF` | on (`2`) on AMD builds (HIP only; an NVIDIA build compiles none of it) | the prompt's routed experts on AMD's matrix cores (ik2_rdna_pf.inc), the old kernel's sums to the bit: `2` (the default): tiles of up to 64 rows for a layer whose experts mostly hold well over 32 of the chunk's rows (the rule in `SAGUARO_IK2_RDNA_PF_Q` twelfths), `1`: 32-row tiles always, `3`: 64-row tiles always (a measurement), `0`: the old kernel - see [INKLING2.md](INKLING2.md) |
| `SAGUARO_IK2_RDNA_PF_Q` | `9` | the `SAGUARO_IK2_RDNA_PF=2` rule in twelfths (a measurement): 64-row tiles when they are at most q/12 as many as the layer's 32-row tiles would be |
| `SAGUARO_IK2_RDNA_AT` | on (`1`) on AMD builds (HIP only; an NVIDIA build compiles none of it) | the prompt's fused attention on AMD's matrix cores (ik2_rdna_at.inc), the one-head kernel's partials to the bit: `1` (the default): a tile's relative bias read before its products, `0`: attn_flash_rdna_kernel again, `12` / `13` / `16`: 2 / 3 / 6 heads of a K / V head a block (a measurement; only these shapes are implemented, any other falls back to the one-head kernel) |
| `SAGUARO_IK2_RDNA_IQ` | on on AMD builds (HIP only; an NVIDIA build compiles none of it) | whether the IQ block types (IQ1_S / IQ2_XXS) take the RDNA expert path at all - whether `experts_rdna_available` accepts them (`ik2_rdna.inc`), and with it `ik2_rdna_iq.inc`'s kernels for a token's and a verify window's experts and `ik2_rdna_rg.inc`'s for a short prompt's groups; `0`: the old dense-only gate, AMD's IQ prompt layers back on the decode-to-FP16 path and the generic kernels everywhere else |
| `SAGUARO_IK2_RDNA_RG` | on on AMD builds (HIP only; an NVIDIA build compiles none of it) | a short prompt's IQ1_S / IQ2_XXS expert groups on ik2_rdna_rg.inc's kernels, the generic group kernels' sums to the bit; `0` (or `SAGUARO_IK2_RDNA_IQ=0`): the generic group kernels |
| `SAGUARO_IK2_WIN_PROF` | off | `1`: a verify window runs outside the recorded graph and its parts are timed apart by its width, each waited for (a measurement; the engine waits inside the launches, so what is timed is the launches, not a graph's replay) |
| `SAGUARO_SCHEMA_REFS` | off | the server: a request schema's local `$ref`/`$defs` and `oneOf`/`allOf` branches are accepted and resolved instead of refused as unknown keywords - each local pointer resolved the way Strata #9599 does (#6315's tool-call argument repair): the URI fragment percent-decoded before the JSON Pointer is split (RFC 6901), array indices followed as well as dictionary keys. `1` = on; off, the keywords frontend.may_be_string already reads are still accepted and the rest refused, as before the port. `serve/test_responses_schema.py` pins both sides |
| `SAGUARO_HOST_WAIT_ON_SHORTFALL` | off | the model host: `1`: a chat short of memory past its card's cache floor holds its row and retries on the host's hold timer (500 ms in production) instead of ending with a `memory` finish - until the cache or another chat's give-back makes room. Only `length` at `max_cells`, a cancel, or a failure no room can ever fix (a need past `max_cells`, a copy or prefill failure) ends it. Off (the default): the stuck-clock `memory` end stays. One `[host] SAGUARO_HOST_WAIT_ON_SHORTFALL is on: ...` line at start |
| `SAGUARO_HOST_GIVEWAY_TABLE` | off | the model host: `1`: a chat short of memory has its card budget give way in the compiled give-way table's order (`config::kGiveWayOrder`, read there and never retyped) instead of the family's single `give_way` at the cache's floor - the Store's saved RAM copies (rank 1), then the family's expert RAM tier (rank 5), then the card's own expert cache (rank 7, still at its floor in whole slots); the ranks with no host source (page cache, PLE rows, the idle-VRAM split) are passed over and ranks 8/9 pause rather than give, so the walk ends and the request waits or is refused as it does today - the walk adds no new end. The RAM ranks free host RAM, not card bytes: logged with their rank, not booked into the card budget. Each rank that gives logs one `[host] card N: mem.give owner=... rank=...` line. Off (the default): the single `give_way` path, byte for byte. One `[host] SAGUARO_HOST_GIVEWAY_TABLE is on: ...` line at start. Step 1 of the elastic host's give-way; off until measured on a card |
| `SAGUARO_HOST_RECENT_S` | off | the model host: `1`: when the store parks a chat for room (past `--resident`, or a card allocation past its budget), a chat whose turn ended more than the compiled `recent_s` (120 s) ago parks before one whose turn ended within it - an agent waiting between tool calls keeps its card copy longest - least recently used first inside each group, and a chat being saved, read or answered never parks. Off (the default): the plain least-recently-used order. One `[host] SAGUARO_HOST_RECENT_S is on: ...` line at start |
| `SAGUARO_HOST_EXPERT_PAGES` | on | the model host, Qwen: the experts that stay on the drive are read through the page cache, where free RAM holds them; `0` reads them past it |
| `SAGUARO_HOST_TAKE_OVER` | on for a family whose chats grow in place (Qwen) | the model host: with as many chats on the cards as run at once, a new chat takes the memory of a short idle one (its state goes to RAM), so what was recorded for that place goes on; `0`: it gets memory of its own |

The model host's config keys (top level of the model's config, not the `"settings"` block): `"vision_exe"` - the
picture reader's path, for a family whose tower runs in an external program (Muse Glimmer). The setup writes it
together with `"mmproj"` when the pack carries a picture file and the reader is built; absent (the default): no
external reader is named, so the family serves text only. The host's picture-encoding cache keeps 64 pictures in
host RAM (oldest out, keyed by the pixels and the encoder file), with no config key of its own. `"idle_give_s"`: a chat
idle this many seconds gives its card memory back while nothing runs - its copy stays in RAM and its next turn goes on
from there - and the experts take the room; absent or 0 (the default): only when another chat needs the room. A Qwen
config's `SAGUARO_ELASTIC_IDLE=1` and `SAGUARO_ELASTIC_IDLE_S` set it.

**Request priority** (`priority`). A request can say how long it may hold the queue: the body field `"priority"` -
`"high"`, `"normal"` (the default, today's behaviour) or `"low"` - or the `X-Saguaro-Priority` header, where
the body wins when a request sends both. Those three are the only accepted names: anything else - `"background"`
and `"idle"` included - is a 400 that names the three values. Every API takes it:
`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/api/chat` and `/api/generate`. The run config's
`"priority"` is the level a request that says nothing runs at. (OpenAI's `service_tier` is something else and does
nothing here.) The queue then hands the engine to the highest priority waiting - first come first served inside one
priority - and nothing else changes while requests all have the same level. `high` goes before `normal` and `low`;
and `low` means "only while idle": a low request starts, or resumes after a pause, only when nothing normal or high
runs or waits AND none has finished in the last `SAGUARO_PRIORITY_IDLE_S` seconds (default 5 until the layer pause passes its card test, then 0 - no grace: since P125j a
low prompt read steps aside at the next LAYER of its chunk, not only at the chunk's end - and since P125m the same
holds under `--batch`, where the read on the engine's concurrent reader thread takes that pause too (an engine
that reports no batch `layer_pause` is never cut there) - so a waiting person no longer
waits out a chunk and an agent's tool-call gap needs no grace to cover; 5 through 1.2.5; with `SAGUARO_LAYER_PAUSE=0`
the read stops between chunks again and this grace is what keeps a follow-up's wait short - set it back to 5) - a
person's follow-up a few seconds after an answer finds the model where they left it. While it waits out the grace
its keep-alives go on as usual; it is never dropped for waiting.

A running answer gives its place up at once, at its next token: a `low` one whenever any `normal` or `high`
request is running or waiting - even when a place is free, since `low` means "only while idle" and on a parallel
engine it would otherwise keep the card's speed from the people using it (every running low answer steps aside,
not one per waiter); a `normal` one only when a `high` request is waiting AND every place is taken, and then only
as many as that waiter needs - the low ones, which step aside anyway, are what frees its place, so a normal one
is cut only when there is no low one to give, and when more than one `normal` answer runs it is the one that
started its turn LAST that gives its place up. A `high` answer never gives its place up. The giving-up is the way a
fair slice does it (PAUSE where the engine can, else
a cut), and without waiting for `SAGUARO_FAIR_SLICE_S`; when its turn comes back it resumes at exactly the token it
reached - nothing it had written is generated again, and the thinking budget and the loop guard count from where it
got to - while it waits with keep-alives to its client. A prompt read is only cut short for engines that keep a
stopped read alive - QFN while it runs solo (its conversation stays live at the token it reached; its batch slots
drop a stopped read, so a batch read runs on) and GLM by its PAUSE - and an engine that would lose what it read
finishes it. A request is never cut for one of its own or a lower priority, and requests
with images are never cut at all, as today. Nothing is promoted by waiting by default: a low request waits
as long as a higher-priority one uses or waits for the model, however long - a paused or waiting request is never
dropped or errored for waiting, it ends only when its client goes away, asks to stop, or the server stops (a pause
past ten minutes says so once, `[saguaro] priority: a low answer has been paused for 10 min`); with
`SAGUARO_PRIORITY_AGE_S` set above 0 a low waiter that has waited that long counts as a normal one.
The Monitor shows a small `high` / `low` tag on the running and queued
rows, and a paused one says "paused for a higher-priority request"; `/metrics` carries `"priority"` and
`"paused_for_priority"` in its live rows and every finished request's row. While it waits its client sees it as
alive: the keep-alive comments, and after `SAGUARO_WAIT_EVENT_S` without a real event one empty event too (the
ollama-style streams send nothing); a non-streaming request gets its 200 and headers early - at once when it is
paused, `SAGUARO_WAIT_SPACE_S` after its wait began when it only queued - and a space until the JSON arrives. The
trigger is the waiting itself: a request that never queued and never paused is framed byte for byte as it was
before this feature, however long its answer or its prompt read takes, and an error of such a request keeps its
real status.

**A key's own priority** (1.2.5). An `"api_key"` entry may be an object as well as a plain key, and then it gives
that key's requests a level of their own: `{"key": "...", "priority": "low", "max_priority": "low", "name":
"agents"}` - `priority` the level its requests run at when they name none, `max_priority` a ceiling they cannot be
asked past, and `name` the label the logs and the Monitor call it (never the key). The level a request runs at is
then the body's `"priority"`, else the `X-Saguaro-Priority` header, else the key's `priority`, else the run config's
`"priority"`, else `normal` - and last the key's `max_priority` caps whatever that came to. So an agent handed a low,
capped key cannot step your own work aside even when it asks to: one that asks for `high` on that key runs `low`,
and the log says so once per key (`[saguaro] key 'agents': priority high asked, low allowed`). A request's level and
the key's `name` show in the Monitor's request lines (the priority badge's tooltip: `via key "agents"`) and in
`/metrics` - the name, never the key. A plain string key (or `"k1,k2"`, or a list) carries none of the three and
behaves exactly as before; the web app's own chats are unaffected unless the browser sends a key that has a priority.
A bad `"priority"` / `"max_priority"` in the config is a clear error at startup that names the key. A normal key for
you and a low, capped key for agents:

```json
["k-for-me",
 {"key": "k-for-agents", "priority": "low", "max_priority": "low", "name": "agents"}]
```

**A conversation's own priority** (the Monitor's and the chat's control). `POST /api/conversations/<id>/priority`
with `{"priority": "high" | "normal" | "low"}` - the same three names, and anything else the same 400 that names
them; an API key when the server has one, a 404 for an id the Monitor does not show - sets the queue level of
everything that conversation does. It beats what the conversation's requests ask for (the body field, the header,
the config default), and it sticks while the conversation is in a slot or parked - gone when its row leaves the
cache, after which the requests' own levels apply again as usual. A turn that is still WAITING moves in the queue
the moment it is set: the place it stands in is found and regraded, so raising a queued turn to `high` puts it in
front of the normals that arrived before it (and pushes it down again just as plainly). An answer running now takes
it at its next pause point: from the next tick its step-aside decisions run at the conversation's level - an
agent's long answer can be pushed to `low` while it is being written and give its place up from there, or brought
back to `high` and stop giving it up - and its grant moves to the new level there. Where the engine cannot pause
what it holds (a batch slot's prompt read on an engine that keeps no stopped read) the level applies from that
turn's end, and both controls say so in their tooltip. The caller's key caps the set exactly as it caps a request's
own level (g9): a key whose `max_priority` is `low` cannot raise a conversation above `low` - the answer carries
the level it was allowed plus `"capped": true`, and the log says so once per key
(`[saguaro] key 'agents': conversation priority high asked, low allowed`). `/metrics` conversations rows
carry `"priority"` (the level the row runs at: the conversation's own when one is set, its running turn's
otherwise, `null` for a parked row with neither) and `"priority_set"` (an override is set - the "set here" dot). In
the Monitor's Conversations card the `P` badge is the control: hover or tap it for the `H` / `N` / `L` choices; in
the chat itself the same control sits in the header, keyed by the conversation the server names in the answer's
stream (`strata_conv`, which only the app's own chats are sent), so what either shows is what the server says. A
choice that no longer has a row to set - the conversation left the server's memory - is a 404 the page says out
loud; the chat's next turn starts a new one.

**Request rank** (`rank`). A request can ask for a finer queue order than the three levels: the body field
`"rank"` - an integer 0-9, the default 5 - or the `X-Saguaro-Rank` header, where the body wins when a request
sends both. A value that is not an integer 0-9 - a fraction, a word, a bool, anything outside 0-9 - is a 400 that
names the field. Every API reads the header: `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/api/chat`
and `/api/generate`. The body field works on the three `/v1` routes; on the two Ollama routes `/api/chat` and
`/api/generate` it is dropped - there the header is the only way to set the rank, and a body value neither takes
effect nor is a 400.

What a rank does today: waiting requests are ordered by rank - the highest rank waiting is admitted next, first
come first served inside one rank - and a waiting request's rank rises slowly with its wait (one step per 60 s of
waiting, up to three steps above its base and never past 9; rank 0 never rises), so a long-waiting request climbs
toward the ranks above it. Rank 0 means "idle time only": a rank-0 request is admitted only when nothing else is
running or waiting AND no rank 1 or higher request has finished in the last `SAGUARO_PRIORITY_IDLE_S` seconds
(the same grace the low level's idle rule uses; default 5, `0` = no grace) - it is held, never refused for
waiting. Ranks order who is admitted next. They share speed between running answers only with `SAGUARO_RANK_SHARE=1`
(off by default, the Qwen engine).

The ceiling: a request may LOWER its rank, never raise it past its principal's ceiling - the key's `"max_rank"`
(an `"api_key"` entry may carry it like `max_priority`, see *A key's own priority* above), else the run config's
`"rank_ceiling"` (int 0-9, default 5; a bad value refuses to start the server), else 5. A higher ask is lowered
to the ceiling and the log says so once per key (`[saguaro] rank 8 asked, kept to the ceiling 2 for key
 'agents'`); a lower ask is kept. How the ranks and the levels relate: a request that names
no rank takes its level's - high 8, normal 5, low 2 - under the same ceiling, so with the default ceiling a high
request stays at 5; a rank the request names is used as it is. The priority levels
keep their own behaviour (a low answer stepping aside at its next token, the H/N/L conversation control,
`max_priority`): ranks do not move it, and the two coexist - a request's
level still decides whether it may step a running answer aside, its rank decides who is admitted next from the
waiting ones. `SAGUARO_PRIORITY_READS` (off by default) is about those levels' prompt reads, not ranks: on, the
driver's read queue orders its waiters by the request's level - a high read goes first - and a lower read in
flight gives way when a high request arrives; ranks order admission whether it is on or off.

```bash
curl -s localhost:8080/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -d '{"model": "glm-5.3-flash", "messages": [{"role": "user", "content": "Hi"}],
       "max_tokens": 200, "rank": 2}'
```


**An agent's alias at low** (the example below was validated with `llama-swap -validate` on llama-swap v260):
ONE entry for the model with the agent's alias on it, and the field set by `filters: setParamsByID:` keyed to that
alias ON THE SAME ENTRY - an alias is another name this model configuration answers for, and `setParamsByID`
applies last, so a request to `glm-agent` runs on the model that is already running, no swap and no second process
(a SECOND model entry would swap to its own process, which is the opposite of one server one model, and is not how
this is done). v260's config file has `models` as a MAP keyed by the model id, every entry carrying its `cmd`:

```yaml
models:
  glm:                             # v260: models is a map keyed by the model id, and the entry needs its cmd
    aliases:
      - glm-agent                  # requests to glm-agent run on THIS model: no swap, no second process
    cmd: llama-server --model glm.gguf --port ${PORT}
    filters:
      setParamsByID:
        glm-agent:
          priority: low
```

Every request through that alias then arrives as low: a normal request that lands while one of its answers is
writing starts at the answer's next token instead of after the whole of it, and the log says so
(`[saguaro] priority: a low answer paused at 214 tokens for a normal-priority request (1 waiting)`, then
`[saguaro] priority: the low answer continues`); the agent notices nothing, its answer is the same text, only
later by one turn's worth of tokens.

**The expert profile** (`data/expert-profile-glm.bin`). At start the engine fills VRAM with the experts a profile ranks
first. That profile ranks every (layer, expert) pair, and its order also decides how many VRAM slots each layer
gets - except the MTP draft layer on a split, which runs on every drafted token and so keeps at least an equal share
of its card's slots. Setup passes the shipped one, `data/expert-profile-glm.bin`, to every model (`--expert-profile` in the config's
`"args"`; a config written before it gets it at its next start, so an update needs no setup). It comes from the
router's routing, so it serves every quant of GLM-5.3-Flash: a routing trace of Maya-L with the MTP draft block
running, over 66 requests (code, math with thinking, chat, eight languages, tool calls, long documents). Maya-L on an
RTX 3090 + 8x RTX 5060 Ti, a fresh start: decode 40.7 tok/s on average against 35.4 without a profile, 96% of the
routes served from VRAM at first against 89%. Nothing is learned across starts unless you ask for it: while it runs,
the engine still moves the experts you use into VRAM, but the next start begins from the profile again. These engine
arguments go in the config's `"args"`; a setup again keeps them:

| Argument | What it does |
| --- | --- |
| `--expert-profile FILE` | start from this profile instead of the shipped one |
| `--expert-profile-save FILE` | save what the expert tiers learned as a profile: the experts in VRAM, then the routing counted, then the profile it started from. Written on exit and every `--expert-profile-save-every MIN` minutes between requests (default 10; `0` = on exit only). Point `--expert-profile` at it to start from there (a file of your own, not the shipped one: a setup again keeps it) |
| `--dump-routing FILE` | write every route (prompt and answer) as a routing trace, `tools/make_profile.py`'s input |

To build a profile for your own use: start the model once with `--dump-routing /tmp/trace.bin`, send it requests
typical of your use (code, docs, chat, languages), stop it, then run
`python tools/make_profile.py --glm --no-base /tmp/trace.bin --out my-profile.bin`. The tool also reads the engine's
text records - a usage file (`SAGUARO_GLM_USAGE`), a pack's `expert_counts.txt` - and `--equal` weighs several inputs
the same. Without any profile, the engine reads a pack's own `expert_counts.txt` / `expert_prior.txt`
(`tools/glm_expert_prior.py`), else fills in expert order.

**Prompt chunks** (`--prefill`). The engine reads a prompt in chunks, and every expert a chunk routes to is
copied into VRAM once per chunk, so larger chunks read long prompts faster; a chunk's buffers are borrowed from the
expert pool while the prompt runs. The setup writes `--prefill auto` into the config's `"args"` (a setup again keeps
what you changed there):

| Argument | What it does |
| --- | --- |
| `--prefill auto` | the largest chunk, in steps of 256 tokens, whose buffers each card's expert pool can lend - at most 90% of its slots (85% when under 90% of the experts' bytes are in VRAM or the pinned RAM tier), always keeping a route's experts and the spares - up to 32768 tokens on one GPU and 8192 on a split - each the faster there (one V100, 26K-token prompts: 559 tok/s at 32768, 367 at 8192; two V100s: 709 at 8192, 551 at 32768). On a split every card reads the same chunks, so the smallest card's sets it, and the log names a card that holds it below the first card's |
| `--prefill N` | chunks of N tokens (`32768`, say), halved until each card's pool can lend them - only a route's experts and the spares must stay; `0` = token by token. On a split with 96 GB of RAM or more the setup points to `32768` |

If the initial Auto chunk would leave too few expert slots in the measured pool, Maya trims the prestage buffer and
tries a smaller chunk before falling back to one token at a time. For a fast GLM engine, `GET /metrics` reports
`engine.prefill_batched` as `1` when all parts can read prompts in batches or `0` for the token path.

One card streams nearly every expert over PCIe for each chunk, so fewer, larger chunks pay off on long prompts. On a
split, a prompt that fits one chunk runs the cards one after the other, while two or more keep both busy.

## Turbo

Turbo trades quality for speed on purpose - benchmarks and playing with the engine. It has two halves that never
switch each other on:

- **The Turbo button** (Settings > Chat defaults, beside the model's parameters) is the model's fastest settings.
  The page's half is greedy decoding and the fastest thinking level. The engine's half is written into the run
  config and starts Saguaro again as a saved engine setting does (where the server can restart; one answer at a
  time the server holds without a restart): context 32768 on GLM and MiniMax, the fastest drafter the pack has
  (DSpark on DeepSeek and MiniMax, MTP on QFN - GLM keeps the drafter the setup measured) with DSpark's draft
  floor at `0.3` and `SAGUARO_DS4_DSPARK_CUM=0.3`, DeepSeek's prompt lookup on, and where the engine has expert
  skipping the rows in the tables above:   `SAGUARO_GLM_MISS_SKIP_W=0.16` with `SAGUARO_GLM_MISS_SKIP_FROM=23` and
  `SAGUARO_GLM_RESIDENT_TOPK=4`, `SAGUARO_DS4_RAM_SKIP_W=0.14` and `SAGUARO_DS4_RESIDENT_TOPK=3` (the measured
  values sit in the two RESIDENT_TOPK rows above, each of them flagged there as changing the answers). On
  the smallest quants (GLM and DeepSeek Maya-XS) it keeps every routed expert: the cap only gained a few percent
  there and their answers went bad. What the button changed is kept in the config's `"turbo"` note and switching
  it off puts every one of them back. Inkling 2 and Hy4-Flash have no Turbo at all (no expert skipping, no
  drafter set up): no button, and their requests run exact.
- **The live per-request Turbo** is lossy speed that rides on the request: `"turbo": {"drop": N, "skip":
  "off"|"ssd"|"ram"}` on a chat / messages / responses body - the engine's line gets `turbo_drop=N` and
  `turbo_skip=ssd|ram`: run the top-k without its N lightest routed experts (renormalised), and leave out an
  expert the SSD tier would serve, or one VRAM does not hold. It applies to that chat's tokens only; every other
  chat in the batch stays exact. The web app's own chats run with the model's live default (Settings > Turbo,
  live: Drop experts, Skip slow experts) unless the chat's own bolt says otherwise, and it persists between
  restarts in the sidecar `<config minus .json>.turbo.json` beside the run config - never in the config itself,
  not listed as a model, and deleted with it. **An API request gets Turbo only from its own field** (PLAN-p124s):
  neither the page's panel nor the button ever switches Turbo on for one.

The button never touches the live half, and no `SAGUARO_*TURBO*` environment variable exists: what the engine
skips it says through the rows named above, and what a request skips through its keys. The Skip choice only
shows where the engine applies it (a QFN from before its skip build says so and the page hides it).

### What the model's config says about Turbo

Turbo is one mode with a registry behind it (`tools/turbo_registry.py`: every lossy feature, the config key
its level lives under, its range, the words shown for it). The model's config says whether Turbo is available
for it and at what level:

```json
"settings": {"turbo": {"available": true, "level": {"drop": 3, "skip": "off"}}}
```

`available` false or absent means no button on the page and a request asking for Turbo is refused (a 400
naming this key); the panel cannot store a level either. Where it is true the config's level is the ceiling a
request runs at - a request asking for less gets what it asked for, one asking for more gets the config's.
`./saguaro.sh --update` writes this block for an install whose model ran Turbo from the sidecar above (its
level, `available: true`), keeping the sidecar; a config that already says `available` is never touched again.

A reply made in Turbo carries the label: `saguaro_turbo` on the answer (`{"label": "Turbo · -3 experts",
"features": ["drop=3"]}`) on `/v1/chat/completions` and `/v1/responses`, and the same words beside the answer
on the page, kept with the message. An exact reply carries neither - its answer is byte for byte what it was.
And the two never share a cache: a conversation the server continues is tagged with the mode it was made in,
so a Turbo chat's prefix, K/V and saved context are never picked up by an exact chat, nor the reverse.

## The expert pool's size

What each GPU's VRAM holds besides the model's dense weights, its context state and the drafter goes to experts (the
expert pool), less a reserve for the driver, the sampler and what is allocated later (the verify windows' graphs,
captured on first use). The setup writes `--expert-cache auto` into the config's `"args"`; a number of your own
there, and the reserves below, go there too, and a setup again keeps them (`SAGUARO_GLM_EXPERT_CACHE`,
`SAGUARO_GLM_RESERVE_MB` and `SAGUARO_GLM_RESERVE_LATER_MB` set the same from the environment; the config's args win):

| Argument | What it does |
| --- | --- |
| `--expert-cache auto` | the default: the pool takes the free VRAM less the reserve. Once that budget is written, the free VRAM is read again: under Windows an allocation counts only once it is touched, the free figure read before it can be about a gigabyte too high, and a card filled past it pages GPU memory to system RAM instead of failing (decode several times slower; a request can stall for good). Short of the reserve, the pool gives back the difference and is checked again; an allocation the driver refuses (Windows also charges VRAM to the commit, RAM + page file) ends it at what the driver gave. Not checked: an APU (Ryzen AI Max: its GPU memory is the system's), and a budget well beyond all the pool can take (every expert with the spares and a prompt's room - it cannot fill the card). `SAGUARO_GLM_POOL_CHECK=0` skips the check |
| `--expert-cache N` | your own size: the first GPU's pool holds at most N experts (N of its largest expert slots); a split's later GPUs stay on `auto`. It is not checked once written: a card it fills too far is only reported at start |
| `--vram-reserve-mib N` | the VRAM left free beside the pool: 700 MiB by default (1024 on a Ryzen AI Max APU under Linux). On a small card where that would leave the pool less than a route's experts and the spares in every layer, `auto` lowers it as far as 300 MiB and says so; a number set here is kept. The setup takes it too (`--vram-reserve-mib N`) |
| `--vram-reserve-later-mib N` | the same on a split's later GPUs (default: `--vram-reserve-mib`'s) - a card that drives no display needs less |
| `SAGUARO_VRAM_LATE_MB=N` | every engine (GLM, DeepSeek, MiniMax, Hy4-Flash): since v1.1.73 a start measures what the engine allocates after its memory plan (some hundred MiB: workspaces, graphs, a request's buffers) and keeps that much free **beside** a reserve set by hand, so the reserve itself stays free while it runs. The start says so in one line (`keeps N MiB free beside the M MiB reserve`); the figure is kept per GPU and setting in the model folder's `vram-late.txt`, is never more than 1024 MiB, and never keeps a model from loading. `SAGUARO_VRAM_LATE_MB=0` turns it off (the reserve is taken off the free VRAM once, as before v1.1.73), `SAGUARO_VRAM_LATE_MB=N` sets it by hand. With no reserve set nothing extra is kept, unless the default reserve would be used up completely (an 8 GB card). On an AMD GPU the setup writes a reserve by itself (3072 MiB, 1024 on a Linux APU) and marks it as its own in the config (`SAGUARO_VRAM_RESERVE_SETUP_MB`): that one counts as the default, so nothing extra is kept beside it either; a reserve you set yourself (`--vram-reserve-mib`) gets the measured extra on top |

At start the engine log says how much VRAM each GPU has free with everything loaded (`saguaro serve: CUDA0: ... MiB of
VRAM free with everything loaded`). Under 256 MiB (512 on a split's later GPUs) it adds `LOW` and the reserve that would
leave room. The engine only says so: raise `--vram-reserve-mib` (`--vram-reserve-later-mib`), lower `--max-context`, or
close other programs that use the GPU. A drafter's verify windows allocate on first use, after the start: an RTX 3090
with DFlash2 at 32K had 431 MiB free at start and 77 MiB after the first request - fine on Linux, where a full card
fails an allocation instead of paging, but on Windows a reason to raise the reserve.

## Repeatable answers

A greedy request (`temperature` 0) returns the same tokens after a restart only if every expert is computed by the same
path each time. With the CPU lane on it is not: a RAM-tier expert goes to the lane or over PCIe to the GPU depending on
where it sits, and the two paths round differently - the GPU's kernels quantise the activations in blocks of 32 values,
ggml-cpu's dot (the lane) in blocks of 256, and an expert's output differs by about 2% (relative L2, median of 150 lane
calls over 42 layers of Maya-S, against a double-precision reference the lane is 1.7% off and the GPU 1.1%). The router's
top-8 amplifies that: once the lane computes one expert that the GPU did before, within a few tokens a quarter or more of the layers
pick a different set of 8 experts, and the greedy tokens part within some tens of tokens. What changes which
experts the lane computes from one start to the next:

| What | Why it differs | What fixes it |
| --- | --- | --- |
| the VRAM pool | `--expert-cache auto` takes the free VRAM less the reserve, so a few hundred MiB used by another program is some hundred experts fewer (the start's `tiers warm: N experts` and `only ... MiB free once the expert pool ... GB less` lines; 9,453-9,488 experts in five starts of one PC) | `--expert-cache N` in the config's `"args"` (they win over `SAGUARO_GLM_EXPERT_CACHE`), N a little under what `auto` gave |
| the lane's split | timed at start: where an expert costs about the same on the CPU and over PCIe (0.137 and 0.141 ms), starts land on neighbouring splits (`... 3 3 3` and `... 3 3 4`) | `SAGUARO_GLM_PCIE_SHARE` or `SAGUARO_GLM_CPU_PLAN` |
| the split timed again | `SAGUARO_GLM_CPU_RETIME` plans it again from decode's own timing | `SAGUARO_GLM_CPU_RETIME=0` |
| background moves between the tiers | they go live when their copies finish | `SAGUARO_GLM_PROMOTE=0` |
| the RAM tier | sized from the free RAM unless `SAGUARO_GLM_RAM_GB` is set | set it |

With those fixed (RTX 5090, Maya-S-v2-IQ2_XXS, a 42 GB RAM tier, `--expert-cache 3250`, `SAGUARO_GLM_PROMOTE=0`,
`SAGUARO_GLM_CPU_RETIME=0`, `SAGUARO_GLM_CPU_PLAN=001122333`; six prompts of 256 tokens, greedy, five engine starts) all
70 pairs of token streams were identical, also with 300 MiB less VRAM free at the start (105 of 105 pairs against the
first five starts) - decode 18.31 tok/s against 18.26 with the defaults (medians of five). With the same 300 MiB taken and
`--expert-cache auto`, none of 105 pairs matched. With the defaults, 17 of 70 pairs of starts matched.

`SAGUARO_GLM_CPU_LANE=0` takes the question away: every expert is computed by the GPU's kernels wherever it sits, so the
tokens are the same after every restart and with any RAM tier (identical for 26 and 42 GB here), at 4% (26 GB) to 10%
(42 GB) lower decode speed. Neither way makes two different settings agree: a different pool, RAM tier or split gives
different, equally valid tokens, and so does another build or driver. Measured on one PC; DFlash2, MTP, several GPUs, Linux
and AMD were not tried.

Drafting does not change the tokens bit for bit: a drafter proposes, the verify step decides, and the verify window's
width shifts the logits, so where two tokens nearly tie a window of another length can pick the other one (measured
12-05: 1 token in 200 of greedy answers differed with the MTP block and 4 in 200 with DeepSeek's MTP, all at
near-ties - an earlier 48-token run on one V100 had the window's rows bit for bit what the token path computes, which
the longer runs did not hold). With drafting on a near-tie can differ run to run ([USING.md](USING.md)); for
repeatable answers turn drafting off and the experts' places fixed (above). Loading a drafter changes the tokens too:
it takes VRAM, so other experts sit in VRAM, and the prompt path computes a layer's experts in sets by where they sit -
the resident ones in one product, the staged ones in groups, the rows summed as each set comes in - which rounds
otherwise. With and without DFlash2 loaded the tokens parted after 17 of 48. The decode does not depend on where the
experts sit: with the prompt read token by token (`SAGUARO_GLM_NO_PREFILL=1`, far slower prompts) both gave the same
logits.

## Repetition penalties

A request's `repeat_penalty` (or `repetition_penalty`), `frequency_penalty` and `presence_penalty` work as in
llama.cpp, over the last `repeat_last_n` (or `penalty_last_n`) tokens - 64 when the request names no window, 0 for no
penalties at all, -1 for the whole context; at most 4096 tokens are counted, so -1 means the last 4096 on a longer
context - counted over the prompt's end and then what the answer has written so far. A token among them has its logit
divided by the repeat penalty (multiplied when the logit is negative), lowered by `frequency_penalty` for each time it
occurs there and by `presence_penalty` once. A run config's `sampling` block can set them for every request.

GLM applies them on every decode path: greedy requests too (`temperature` 0 picks the best token after the
penalties; the loop guard only catches a stretch repeated word for word, a penalty also pushes back on an answer that
keeps rewording itself), with drafting (MTP, DFlash2: each pick of a verify window counts the tokens before it, the
drafts among them, so a draft is kept only where it is the penalized pick) and with several requests at once.
DeepSeek-V4.1 applies them the same way, its DSpark drafts' verify included (a sampled request's drafts are then kept by
the speculative-sampling rule over the penalized distribution). A
repeat penalty of 1 and frequency and presence penalties of 0 are off: such a request decodes exactly as one without
them.

## Writing to max_tokens (`ignore_eos`)

A chat completion with `"ignore_eos": true` (vLLM's and llama.cpp's field) runs to its `max_tokens`: each token that
ends an answer (the end of a turn, and the markers a model would start the next turn with) gets a logit bias of -100,
as in llama.cpp, so the model goes on with what it would write next instead of stopping - for speed benchmarks at a
fixed answer length. It needs `max_tokens`, and an engine that applies token biases - GLM's, DeepSeek's and the Qwen
engine's batch slots on every backend (which take a request's own `logit_bias` as well; a Qwen slot's list may name every
token id once, the bans included); MiniMax's does not, so there it is refused.

## Token log-probabilities (`logprobs`, DeepSeek)

A chat completion with `"logprobs": true` (and `"top_logprobs"`: 0 to 20 alternatives, 0 when absent) gets OpenAI's
`choices[0].logprobs`: for each token of the answer its `token`, `logprob`, `bytes` and `top_logprobs` (the most likely
tokens of its position, most likely first) - in `logprobs.content`, and for the reasoning's tokens in
`logprobs.reasoning_content` (as the `reasoning_content` text beside `content`). Streamed, each text chunk carries its
own tokens' entries. The Responses API asks with `include: ["message.output_text.logprobs"]` (or a `top_logprobs`) and
returns them in the message's `output_text` part and its deltas; the reasoning item has none.

The numbers are the model's softmax over its logits after the request's repetition penalties, at temperature 1 and
before `top_k` / `top_p` / `min_p` - OpenAI's convention, the same whatever the request's temperature (a sampled token
can be one the list does not show). A token the model gives no chance has -9999 (JSON has no -inf). Each token's own
row is used: with DSpark drafts, an accepted draft's and the token after them each come from their own row of the
verify window, so the numbers are those of a step without drafts, up to the rounding of a window's arithmetic. Tool
calls, the end-of-thinking token and the end of turn have no entries.

Only the DeepSeek engine (saguaro-ds4) reports them (`GEN ... logprobs=<n>`: an `LP [<rid>] <id> <logprob> <id>:<logprob>
...` line after each token's `T` line; its start says `INFO logprobs=20`). A request without them decodes exactly as
before - no device work, no extra wait; one that asks costs a kernel over the token's logit row (the window's rows with
drafts) and a small copy a step. Another engine (GLM, MiniMax) answers a request that asks with a 400.
`SAGUARO_DS4_LOGPROBS_CHECK=1` (tests, off by default) also computes each row on the host from its
logits and logs every row that differs by more than 1e-4, and a count every 256 rows.

## The loop guard

A quantized model, greedy above all, can fall into a loop: the same sentence, number sequence or block of code again
and again until `max_tokens`. The server watches every answer for one, in the thinking and in the answer, on every
model (GLM, DeepSeek, MiniMax) - beside the GLM engine's own check for short patterns (`SAGUARO_GLM_LOOP_THINK`,
`SAGUARO_GLM_LOOP_ANSWER`).

- **What counts as a loop:** the end of what was written is one block of 8-2048 tokens repeated exactly, back to back
  (4 times for a block under 32 tokens, 3 times for a longer one), over 96 tokens at least. In the thinking it takes
  more: 5 and 4 times, over 192 tokens at least (reasoning that drafts a plan again is not a loop). A table's rows,
  an array, a name used over and over or code lines alike are not exact copies of one block back to back, so they go
  on untouched. The check costs a few microseconds a token.
- **The first loop** (the first and second in the thinking): the repeats not sent yet are dropped and the model goes
  on from there with a mild repetition penalty (1.15 over the last 2 x the block's length, at least 128 tokens) for
  the next 2 x the block's length + 128 tokens; then the request's own sampling again.
- **A third loop in the thinking:** the thinking is closed (the model's own end-of-thinking token) and it answers,
  with the same short penalty at first. The thinking is never ended any other way: the answer always follows.
- **Hesitation (PolyStrata #674's score, MIT):** a model that is not looping exactly can still be stuck - short prose
  lines again and again while it thinks ("Wait." / "Let me check." / "OK." ...; 8K-16K+ tokens of it on the small
  quants). Every 128 thinking tokens the last 16 non-empty lines are scored: 15+ of them must be short prose (56
  characters or fewer, 9 words or fewer; fenced and indented code, JSON, lists and tables are skipped), and the lines
  must repeat with few distinct words (the score past 0.65). Then the thinking closes with the model's own
  end-of-thinking token and it answers - nothing dropped, no penalty, the sampling never changing. Normal thinking, a
  plan as a list, code, JSON and short lines that all differ score 0 (`serve/test_loop_guard.py`'s Hesitation pins
  both sides). Off by default (the 1.3.8 integration's default until the card A/B proves it);
  `SAGUARO_LOOP_GUARD_HESITATION=1` turns this half on alone.
- **A second loop in the answer, or a fourth in all:** the answer ends there (`finish_reason` "stop"). When no answer
  text was written yet (a model without an end-of-thinking token, looping while it reasons), the answer says so in
  one line instead of ending empty.
- **Streaming:** the stream is at most 64 tokens behind the model. Tokens that repeat what came before them are held
  back only for that short tail; a block the model copies from earlier in its output (a draft written again, a
  restated plan) streams on as it is written. What was sent stays; a loop's repeats past the tail are cut from what
  follows.
- **Nothing changes without a loop:** the same engine calls with the same sampling, the same tokens.
- **Across turns (agents):** an agent can loop with every answer short and fine - the same tool call, the same result,
  the same call again. When a request ends with tool results and its last call (name, arguments and result all the
  same) is the 3rd of its kind among the last 12 calls since the user's last message, a short message follows that
  result, marked as the server's: the call gave nothing new, so use what is there, try a different approach or answer.
  Only that prompt changes; the model goes on. A command run again after an edit gives another result, so it does not
  count. The note is worded differently at the 3rd, 4th and 5th run; the last one says a block comes next. A call
  made again after those three notes is **blocked**: it never reaches the client, the server answers it in the prompt
  ("not run") with a firmer note and the model goes on in the same answer, its thinking started for it a step away from
  the call (worded differently each time). It is never stopped: if it writes the blocked call again, the same happens,
  a little hotter (temperature +0.15 a time from the 2nd, at most 1.5), until it does something else. A user's bare
  "continue" / "proceed" / "ok" does not start the count over, and the model is told at once which calls stay blocked.
  Within a row of the same call, a result that differs only in numbers or garbled bytes counts as the same (not for a
  wait with `sleep`). Blocks count in `/metrics`
  `loop_guard.tool_blocked` and `maya:loop_guard_tool_blocked_total`.
- **A conversation that repeats itself:** once one piece of the model's own text turns up in 3 of its messages (or
  one call with the same result has run 3 times), the prompt leaves out what the model already wrote: a sentence of
  its reasoning or a paragraph of its answer text that it wrote before, and a tool round whose calls and results all
  repeat earlier ones with nothing new said. The model then reads what it found once, not dozens of copies of the
  same thoughts to go on from (GLM-5.3 had one sentence 543 times in an 88K prompt). Only the prompt changes, and each
  message depends only on the ones before it, so the next request's prompt starts the same and the cache holds.
  Counted in `loop_guard.collapsed` and `maya:loop_guard_collapsed_total`.
- **An answer that ends the turn with nothing new:** in a conversation that repeats itself a model can end its turn
  with its own words about the loop ("OK - the loop guard is right. Break out: use what I have") or with what it
  already said - and the agent stops there while the work is not done. Such an answer goes on: a short user message,
  marked as the server's, follows it ("do not stop here, the task is not done: take the next concrete step") and the
  model continues in the same answer. An answer with anything new in it - a finding, an answer to the user, one line
  of it - ends the turn as always, however short it is, and so does any answer after 3 such notes in one answer. An
  answer to the user is never kept going: when the request ends with a user message, not a tool result, the model is
  answering the user, and a sentence said again across user turns is the user asking the same kind of thing again,
  not a loop (#921). The reasoning is not re-opened: it was closed before the answer went out, so the model goes on
  in the answer's own channel (a client sees the answer continue, not its thinking rewritten, with a paragraph break
  before the continuation). Counted in `loop_guard.kept_going` and `maya:loop_guard_kept_going_total`.
- **A turn-end marker inside the thinking:** a model that quotes these markers, or writes about them, wrote them in its
  thinking - and there the server ended the turn (or the engine itself, at its EOS token): the thinking was cut off
  and the answer never came. Inside the thinking such a marker is the model's text, not the turn's end: the server
  skips the marker's token and the thinking goes on; at the engine's own end-of-sequence token it goes on from the
  quote with a short note as the server's (at most twice), and the thinking continues in its own channel. In the
  answer a marker other than the engine's own EOS token, written as text - quoted in inline code or a code fence, or
  inside a tool call's arguments - is text too; a marker spelled out of ordinary pieces in the answer's prose still
  ends it, and so does the engine's EOS token there (a call cut off by it is incomplete, not failed).

The server window gets a line for each loop broken (`[saguaro] loop guard: a 19-token block 5 times in the answer at
token 1,763: repeats dropped, a short repetition penalty`); the dashboard's Monitor marks that request (Loop guard,
on hover what it did) and counts the loops since the start, as do `/metrics` (`loop_guard`) and
`/metrics/prometheus` (`maya:loop_guard_*_total`; the notes across turns: `[saguaro] loop guard: `bash` 3 times with the
same arguments and result: a note after it`, `maya:loop_guard_tool_repeats_total`).

Off for the server: `SAGUARO_LOOP_GUARD=0`, or `"loop_guard": false` in the run config. A request can choose for itself
with `"loop_guard": false` (or `true`) beside its sampling fields (Chat Completions, Anthropic Messages). The
hesitation score alone: off by default, `SAGUARO_LOOP_GUARD_HESITATION=1` turns it on.

## Several requests at once

This is a setting of **GLM-5.3-Flash**, **DeepSeek-V4.1-Flash** ([DeepSeek's below](#deepseek-v41-flash-several-requests-at-once))
and **MiniMax-M3.1-Flash**. A saved conversation slot reuses earlier state; it does not decode requests at the same time.

**MiniMax-M3.1-Flash:** `saguaro-mm3 --parallel N` (the setup and `START-SAGUARO.bat --parallel 4` write it into the config)
gives every conversation its own KV cache, always in VRAM: KV streaming and the DSpark drafter are off while N is above
1 (the engine says so with a NOTE; the config keeps both settings for the day N is 1 again), and `--tp` runs the layer
split. The cache takes about 61 KB a position with INT8, so N conversations of a context need N x 61 KB x context of
VRAM: the setup recommends the context at which they take a third of the GPUs' memory (4 conversations: 128K on three
32 GB cards), and the engine shortens a context that does not fit beside the model, with a NOTE.

`--parallel N` (1 or more, default 1). `./saguaro.sh --parallel 4` (Windows:
`START-SAGUARO.bat --parallel 4`) keeps it in the config's `"args"` (the dashboard's Models page: Answers at once). Saguaro
then answers up to N requests at the same time, and the ones after them wait their turn. The dashboard shows how many
answers are being written, and `/v1/status` reports N as its concurrency.
- **One GPU:** a token of each request goes through the model together. Every dense weight (the attention
  projections, the shared experts, the dense FFN layers and the output head) is read once for all of them, while the
  attention and the routed experts run per request. Each request gets exactly the tokens it would get alone (greedy,
  CPU lane off: checked with 2 and 4 at once). Real chat questions on a V100 32 GB that streams most of Maya-S's
  experts from RAM: 21.2 tok/s in all for two at once against 15.0 one after another (x1.41), x1.35 for four. Each
  conversation brings its own experts, so on a card that holds only part of them they share its VRAM; the more of the
  model VRAM holds, the less they compete. With every expert in GPU memory (a Strix Halo with Maya-S): x1.67 for two at
  once and x2.02 for four.
- **Two GPUs or more:** by default, each card works on a different request, one behind the other. With `SAGUARO_GLM_SPLIT_ROWS`, each part instead batches groups of requests, with several groups pipelined across the split.
- **A request alone:** with split rows enabled on the tested four-GPU Maya-M setup, decode and prefill stayed within ±5% of the legacy path. Where speculative decode is supported, the existing single-request speculative branch takes precedence.

At four requests on the same host, `k=1` was within run-to-run noise of legacy, while `k=2` and `k=4` reduced throughput. These short prompts did not fill the configured 256K contexts, so this measures decode throughput rather than full-context capacity.

Each extra request keeps its own context state in VRAM (the attention caches, the recurrent states and a snapshot),
taken from the expert pool at the start, so a larger N leaves fewer experts in VRAM; the log's `glm multi:` line gives
the size. With N above 1 the engine decodes without a [DFlash2 drafter](#drafting-with-dflash2) (the log says so).

### DeepSeek-V4.1-Flash: several requests at once

`saguaro-ds4 --parallel N` holds N conversations, each with its own state: its window rings, its compressed KV and index
keys, its checkpoints. That is about 1.1 KB a position on each GPU for each of them, a whole context's worth each,
taken from the experts' VRAM at the start (the log's `ds4: --parallel` line gives the size). The setup's recommended
context shares the memory beside the model among the N conversations.
- **A request alone** decodes as with one conversation: the DSpark drafter and the prompt lookup as configured.
- **Two or more:** their rounds go through the model together. Each request's DSpark drafter guesses its next tokens
  (its share of a 16-row window: up to 7 drafts for two at once, 3 for four), and every request's token and drafts
  are verified in one step; a request whose drafts are rejected undoes only its own rows. A round with no drafts
  (the drafter's confidence too low, or `--dspark off`) is a token of each. With `SAGUARO_DS4_DRAFT_COST=1` (opt-in, the
  [row](#deepseek-long-prompts-read-without-the-second-halfs-work) beside `SAGUARO_DS4_DSPARK_CUM`'s) the windows are
  sized together by what the step's rows cost. The dense weights, the router and the
  experts the requests share are read once for all of them, and each request's attention reads its own
  conversation's caches.
  Each request gets exactly the tokens it would get alone with plain steps: greedy, with the experts where the load put
  them and the PCIe lane off, its logits are bit for bit its own (checked with 2 and 4 at once: `saguaro-ds4 --parallel 4
  --multi-check --ids ...`). The CPU lane's and the PCIe lane's rounding can change the last bits, as it already can
  between two runs of one request.
- **A new request** takes the idle conversation its prompt continues. If none fits, it takes an empty one, else the
  least recently used, which first goes to a [kept conversation](#deepseek-conversations-kept-an-agents-parent-and-workers-on-one-model)
  with `SAGUARO_DS4_SLOT_KEEP` on (the default). Its pictures are read by the engine between two of the others' tokens: the vision tower
  borrows its room and gives it back before the prompt.
- **Prompts are read a piece at a time.** The prompts being read take turns, a piece each - a chunk per pipeline stage,
  so a split's GPUs all stay busy - and every running request writes a token between two pieces. A long prompt no
  longer stops the others' answers for its whole read, and a prompt that fits in one piece goes ahead of the longer
  reads, so a short question does not wait behind them. Each piece is a whole number of the uncut read's chunks, and
  every answer is the one it gets alone (the same checks as above, with pieces). A prompt with pictures is read whole.
  A prompt read alone - no other prompt being read, no answer running - goes in one run, the pipeline full, until a
  request comes: the run then ends at the next chunk every stage reaches and the pieces start. A long prompt's skip
  (`SAGUARO_DS4_YOCO`) counts its kept rows from the prompt's end, not each piece's, so a piece before them reads only the
  layers up to the skip, as in the read whole. `SAGUARO_DS4_READ_PIECE=<n>` makes a piece n chunks a stage (1), and
  `SAGUARO_DS4_READ_ROUNDS=<n>` lets the running answers write n tokens each between two pieces (1), `SAGUARO_DS4_READ_PIECE_TOKENS=<n>` makes
  a piece n tokens instead (below a chunk a stage too: each piece then its own run through the stages; opt-in, to
  measure), and
  `SAGUARO_DS4_READ_SHARE=<percent>` instead lets them write for that share of the time, their tokens' against the last
  piece's (a prompt that fits in one piece still goes after one token). A share helps a short answer beside a long
  read (on 3 GPUs, 20: a 24-token answer beside a 101K read done in 15-30 s, not 56 s) but delays the next long
  reads, so it is off: in `tools/ds4/agent_bench.py` it made a turn's first token later.
  `SAGUARO_DS4_READ_ORDER=arrival` reads each prompt in the order it came, the others waiting (as v1.1.34 did); with an answer running, the prompt is read in pieces and the answer writes between them, so it never stalls for a whole read. On 3 GPUs
  (2x RTX 5090 + RTX 3090, GSQ IQ2_XXS, about half the experts in RAM), `tools/ds4/agent_bench.py` - 4 agents x 8
  turns, 4-12K-token first prompts, tool results of 150-2,000 tokens with one in ten of 5-20K: a turn's first token
  5.23 s on the mean and 13.5 s at p95, against 6.14 and 29.1 s whole; a turn done and the wall the same (20.0 s,
  190.5 s). Pieces of one chunk were slower (7.13 s, the wall 212 s): each piece fills the pipeline again.
- **Between a chunk's layers** (`SAGUARO_DS4_LAYER_YIELD=N`, opt-in, one GPU): a piece is a whole chunk, so on one GPU
  a prompt of up to a chunk still holds the running answers for its whole read (one RX 7900 XTX, a 4K prompt beside an
  answer: 6.9 s without a token). With `SAGUARO_DS4_LAYER_YIELD=1` the read waits after every layer (`N`: every N-th) once
  an answer is due, and the answers write their token there; `SAGUARO_DS4_LAYER_YIELD_MS=<ms>` lets the read run at least
  that long between two such rounds (without it the read gets only the layers a round takes: four times slower). At
  `_MS=100` the longest gap of an answer beside a 4K read was 0.5 s, the read 7-17% longer. The read's logits are the
  same bit for bit. Where the prompt path borrows the experts' slots (`SAGUARO_DS4_BORROW`, on by default on one GPU) the
  experts under the chunk's buffers are on the CPU lane for a round, as between a prompt's pieces, so the answer beside
  the read follows where its experts sit; without borrowing it is the same bit for bit too. With one request running it
  never pauses. Not with several GPUs, off the flow, with `SAGUARO_DS4_ENGRAM_PREFETCH`, or on borrowed slots the CPU
  lane cannot take (an EXL3 pack's): the engine says once that it is not used.
- **Several GPUs:** the layer split and the tensor-parallel groups take the batched step as they take one token; each
  step's new compressed rows go to the other groups' GPUs in one hand-off.
- **What it gains:** real questions through the server, against the same questions one after another (each alone,
  with the DSpark drafter): x1.57 tokens a second in all for two at once and x1.26 for four on a V100 32 GB with most
  of Maya-XS's experts in RAM. Each conversation brings its own experts, so where VRAM holds only part of them they
  compete for it; the more of the model VRAM holds, the more it gains. On a Strix Halo (Radeon 8065S) with Maya-XS,
  against plain steps one after another: x1.58 for two and x2.21 for four; there the drafter alone is about as fast as
  two at once (x1.10 for two against one at a time with it), measured before the steps of several requests carried
  drafts.
- **The drafter in the steps of several:** each request's rounds keep the drafts the model agrees with, as alone. One
  RTX 3090 + eight RTX 5060 Ti (`--tp 8`, EXL3 3.5 bpw, two thirds of the experts in RAM), two requests at once,
  greedy, just started: two short stories 37.3 + 44.5 tok/s each (32.1 + 34.7 without drafts), two pieces of code
  46.3 + 50.1 tok/s; warmer, 46.7 + 53.6 and 62.9 + 62.8. `--multi-check`, 2 x 200 tokens of code, every draft
  verified: 79.3 tok/s in all together with the drafter, against 56.4 without drafts and 73.0 for the two one after
  another, each alone with the drafter. The drafts of two or three requests are made in one drafter pass (their
  blocks' rows through the DSpark blocks together: 79.3 against 72.4 with a pass each); where the experts are mostly
  in RAM, each verified row costs the CPU lane its experts, so a round of two windows takes longer than one of one.
  One RTX 3090 + two RTX 5060 Ti (`--tp 2`, 207 GB of experts read in place from the files), 2 x 160 tokens: 25.2
  tok/s in all in one drafter pass, 19.4 with a pass each, 19.8 without drafts, 19.5 one after another alone with
  the drafter; through the server two requests at once ran at 14-19 tok/s each, about what each gets alone.
- **Agents** (several tool-using conversations, long prompts): a turn's first token comes sooner - the requests no
  longer wait in line for a whole answer, nor for a whole prompt read.
- **Checking that conversations stay apart:** `python tools/ds4/concurrent_check.py --clients 4 --turns 2` against the
  running server (`--url`, default `http://127.0.0.1:8080/v1`) sends that many conversations at once, each hiding a
  code of its own after a text they all share, and asks for it back (`--turns 2`: in a second turn). An answer naming
  another conversation's code is a leak (exit 1); one that misses its own is counted, and fails only with `--strict`.
  `--rounds N` repeats with new codes, `--stream` reads streamed answers.

#### A step's attention in one launch

In a step of several requests each layer runs every request's attention on its own: its window ring read into a
window buffer, its new KV rows finished and written to the ring, the compressor, the indexer, the sparse attention and
the output's rotation - several launches a request a layer. `SAGUARO_DS4_MULTI_ATTN` (on) gives each request's window buffer
a block of one shared buffer and runs the ring reads, the KV rows' finish, the ring writes, the sparse attention, its
output's rotation and q's rotation once for all the step's rows: one token each, verify windows of up to 7 rows, the
drafter's blocks. The compressor and the indexer still run a request at a time, and a verify window of 8 rows or more
keeps its own attention launch. Each row is computed by the same kernels with the same arithmetic - only which launch
computes it changes - so its logits are meant to be the same bits. It takes ~11 MB a GPU (the shared buffer and the
decoded selections of 16 rows) from the experts' room, and nothing without `--parallel`. `build/ds4_multi_attn_test`
(built by name) compares the two ways' launches on random caches bit for bit. An RTX 3090 + eight RTX 5060 Ti (`--tp 8`,
EXL3 3.5 bpw, `--parallel 2 --multi-check`, the expert cache off): the same logits bit for bit, and 2 x 200 tokens at
43.9 -> 49.3 tok/s in all without drafts, 52.0 -> 56.3 with them; through the server, two requests at once were
within the run-to-run spread.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_MULTI_ATTN` | on (1) | with `--parallel` above 1, a step's attention for all its requests' rows in one launch a step instead of one a request (the same bits); `0`: one a request, as before |
| `SAGUARO_DS4_LAYER_YIELD` | off (0) | one GPU: `N`, a prompt's read waits after every N-th layer of a chunk while the running answers write a token, as [above](#several-requests-at-once) (the read's logits the same bits; with borrowed slots the answers' last bits follow the CPU lane) |
| `SAGUARO_DS4_LAYER_YIELD_MS` | 0 | with `SAGUARO_DS4_LAYER_YIELD`: the read runs at least this many ms between two rounds (100: an answer's longest gap beside a 4K read 0.5 s, the read 7-17% longer) |
| `SAGUARO_DS4_MV_ROWS` | 2 | (environment) the dense low-bit GEMVs (a GGUF's Q5_K / Q6_K / i-quant matrices) at 2 to 16 activations - a multi step's rows, a verify window's: rows a warp (1, 2 or 4), each activation sub-block loaded and summed once for them; the same bits at any value. One activation keeps one row a warp. 4 x T4, `--parallel 4`, 4 x 48 tokens: 22.6 -> 28.8 tok/s in all (the step's dense GEMVs 69 -> 26 ms) |
| `SAGUARO_DS4_MC_COUNTS` | unset | (environment, tests) `--multi-check` then times the first c conversations together for each c listed (`2,3`), fresh from their prompts: one load gives the step's speed at every count |
| `SAGUARO_DS4_MV_PACK` | on | (environment) the same GEMVs at 2 to 16 activations: 2 / 4 / 8 / 16 columns as the activations need (was 4 or 16), and a warp's R x columns sums reduced together - half the shuffles a level while pairs remain, each sum still `warp_sum`'s order, so the same bits. `0`: as before. T4, Q5_K, one layer's GEMVs (ds4_gguf_test --bench-mvq): 2 activations 467 -> 447 us, 4: 572 -> 532, 8: 1197 -> 858. 4 x T4, `--parallel 4`, 4 x 48 tokens, A B B A: 27.1 / 28.1 -> 28.3 / 28.3 tok/s together |
| `SAGUARO_DS4_Q8_ROWS` | on | (environment) a GGUF's dense Q8_0 matrices (`kFmtQ8_0`: attention, shared experts, output of quants that keep them Q8_0) at 2 to 16 activations: `SAGUARO_DS4_MV_ROWS` rows a warp, each activation block loaded once for them, and with `SAGUARO_DS4_MV_PACK` the sums reduced together; a row a warp at up to 4 activations where every row is longer than 4096 (slower there on a T4). The same bits; `0`: a row a warp, as before. One activation is unchanged (256-299 GB/s on the T4). T4, one layer's GEMVs as Q8_0 (`ds4_gguf_test --bench-mvq 8`): 4 activations 714 -> 670 us, 8: 1237 -> 830 |
| `SAGUARO_DS4_Q6K_MMV` | off (until the card test, X11) | `1`: a GGUF's dense Q6_K matrices take a dedicated mat-vec (`q6k_mmv_kernel`) instead of the generic low-bit GEMV - the same lane walk, dots and sums (`tests/ds4_q6k_mmv_test` pins the two bit for bit), but the quarter, the funnel shift and the window addresses are loop-invariant for a lane of this type and set once a row, where the generic GEMV re-computes them a sub-block (18 loads, two address setups, unpack-bound on a T4). R > 2 activations keep the generic kernel. A first-launch INFO line and `iq::q6k_mmv_taken()` prove it ran; times: `ds4_q6k_mmv_bench` (T4 / P40 numbers go here with the card test) |

#### Pieces, restore points and the parts check

A prompt read in pieces stops at each [restore point](#deepseek-restore-points-inside-a-prompt-opt-in-until-measured) it asks for, as a prompt read whole
does: a piece ends there, and tells the engine only of the prompt up to that point, so the state kept there is the one
a read up to it leaves. Between two points a long prompt's skip still counts from the next point, not from each piece.

`saguaro-ds4 --parts-check --ids ...` (tests; with `--parallel 2` another conversation read and stepped between the parts)
reads a prompt in one run and again in parts of one chunk of that run's own plan, and compares the two bit for bit,
with both reads' waits for Engram rows; the other conversation's tokens against its own alone are informational. In
that check, where the GPUs lend the prompt's buffers their expert slots (a GGUF's experts read in place), the room stays
lent from one part to the next (`SAGUARO_DS4_PROMPT_KEEP_LEND=0`: handed back after every part), and a part's first chunk's
Engram rows are read while the part before it runs (`SAGUARO_DS4_PROMPT_EG_AHEAD=0`: when the part starts). The server does
not read prompts this way: its pieces are the scheduler's above.

`SAGUARO_DS4_ENGRAM_THREADS` sets how many threads read a prompt's Engram rows. Rows that are not in the page cache come from
the SSD, and the threads are its queue: on Linux the default is twice the hardware threads, at least 16 and at most 64
(a 16-thread host read real-text prompts about 21 % faster with 32 threads than with 8); on Windows 64. Rows already
in RAM need few threads, so it matters most for Engram tables on an SSD.

A prompt of one chunk (up to `--prefill-chunk` tokens: every short follow-up read) waits for all its Engram rows - both
tables, about 35 rows a token past the row cache - before its first layer runs. `SAGUARO_DS4_EG_LATE=1` starts the layers at
once: the reader puts each table's rows out as soon as they are read, the first Engram layer's table first, and each
Engram layer waits for its own. The layers before an Engram layer run while its rows are read, and the second table's
rows arrive behind the layers in between. The same rows go in, so the answers are bit for bit the same; it pays where
the rows come from the SSD. Off (the default): unchanged.


## Drafting with DFlash2

`./saguaro.sh --setup --draft dflash2` downloads the drafter (0.7 GB,
[on Hugging Face](https://huggingface.co/Anbeeld/GLM-5.3-Flash-DFlash2-GGUF); its license is CC BY-NC-ND 4.0:
non-commercial use only) and passes it as `--dflash GGUF` in the config's `"args"`; NVIDIA GPUs and one AMD Ryzen AI
Max APU, one request at a time (`--parallel 1`). The setup offers it on RTX 30 / A100 and newer (sm_80): on Tesla V100s
it decoded slower than the MTP block, on one GPU and on two. On AMD it offers it on one Ryzen AI Max APU (Strix / Gorgon
Halo, gfx1151) - other AMD GPUs, and an APU beside a discrete card, keep the MTP block (not measured there). How much it gains also depends on the PC - where most experts come from RAM, checking
the drafts can cost more than they save (an RTX 3090 + 3060 with Maya-M, #127) - so the setup measures it there
([the speed calibration](#the-speed-calibration)).

A DFlash2 drafter made for GLM-5.3-Flash - a small block drafter that reads
the model's hidden states at five of its layers and drafts up to 7 tokens in one pass, with the model's own embedding
and head - takes the place of the MTP block: with it the engine does not load the MTP block. Each round it drafts a
block, one verify window checks the drafts, and the longest right prefix is kept with the model's own next token - the
same tokens as decoding one at a time.

On three GPUs or more the window is a pipeline: the GPUs work on consecutive tokens of the window at once (one host
thread a GPU issues the work), the drafter drafts while the window's first token is already running, each token's pick
is read as it leaves the last GPU, and the tokens after a wrong draft skip their work (their experts are not fetched or
computed on the CPU either) while the next round starts behind them. The slowest GPU paces every draft, so the split
search balances the GPUs' time there, not only their VRAM (`SAGUARO_GLM_SPLIT`, above).

On one GPU, and on two, the window is a batched pass instead, built for a decode whose CPU lane sets the pace: its
tokens in two groups whose layers interleave (the CPU answers one group's experts while the GPU runs the other's
attention), each layer's experts read once for the tokens that share them and split between two CPU pools - a second
one on the other socket with one GPU, the other GPU's pool with two - and the window's RAM-tier experts all on the
CPU. Two GPUs check at least one draft a round and up to four while the product of their confidences stays at 0.9
(there a window of two costs only ~1.25 lone tokens); one GPU checks the drafts above confidence 0.95, and none below
it (~1.55 lone tokens).

| Argument | What it does |
| --- | --- |
| `--dflash GGUF` | the drafter (`SAGUARO_GLM_DFLASH` the same); it sits on the GPU with the model's head |
| `--spec T` | a round's window at most T tokens: the token and up to T - 1 drafts (default: the drafter's block, 8; four drafts on two GPUs) |
| `--spec-min-p P` | the drafts stop at the first whose selector confidence is below P (default 0.5 on three GPUs or more, where a wrong draft costs little; 0.95 on one GPU; on two GPUs the product of the confidences instead, below) |

A request can set its own window and cut (for tuning, without a restart): `"strata_tune": {"spec": 6,
"spec_min_p": 0.5}` (and `"spec_n_min"`: drafts kept whatever their confidence, `"spec_cum"`: a cut on the product of
the confidences - two GPUs default to 1 and 0.9; `SAGUARO_GLM_DFLASH_MIN` / `_CUM` set them for every request);
`"spec": 1` decodes without drafting.

Maya-L, greedy answers to five prompts - explanation, code, a list, a short story, a question about a
20,000-character document - in tokens/s, each pair measured back to back. Nine GPUs (an RTX 3090 and eight RTX 5060
Ti, the CPU lane on):

| | explanation | code | list | story | document | all |
| --- | --- | --- | --- | --- | --- | --- |
| the MTP block (two runs) | 43.7 | 44.7 | 46.1 | 38.3 | 42.0 | 42.6 |
| DFlash2 (three runs) | 60.1 | 76.2 | 90.8 | 48.0 | 51.8 | **61.4 (+44%)** |

One RTX 3090 (the MTP block is not loaded on one GPU: plain decode), and the 3090 with one 5060 Ti:

| | explanation | code | list | story | document | all |
| --- | --- | --- | --- | --- | --- | --- |
| 3090, plain decode (two runs) | 16.4 | 15.7 | 15.6 | 16.4 | 14.0 | 15.8 |
| 3090, DFlash2 (two runs) | 19.4 | 20.6 | 20.2 | 17.1 | 16.4 | **18.8 (+19%)** |
| 3090 + 5060 Ti, the MTP block (three runs) | 20.9 | 21.3 | 21.9 | 16.7 | 19.4 | 19.7 |
| 3090 + 5060 Ti, DFlash2 (three runs) | 23.2 | 24.2 | 25.8 | 19.4 | 19.2 | **22.1 (+12%)** |

One Radeon 8060S (a Ryzen AI MAX+ 395, 108 GB of its memory for the GPU, every expert of unsloth's UD-IQ2_XXS in it;
there the MTP block drafts on one GPU, `SAGUARO_GLM_MTP_DECODE`), `./saguaro.sh --bench` (greedy, up to 256 tokens):

| | code | explanation | HTML | all |
| --- | --- | --- | --- | --- |
| the MTP block (three runs) | 27.6 | 25.3 | 29.3 | 27.4 |
| DFlash2 (three runs) | 30.5 | 26.5 | 32.5 | **29.8 (+9%)** |

Prompts are read at the same speed with either (153-162 tok/s at 2K and 8K tokens). The speed calibration there
(sampled, after an 8,192-token document): 21.9 against 23.0 tok/s (+5%, at the 5% it needs: run to run it can keep
either), 87% and 91% of the drafts accepted. With the
prompt read token by token (`SAGUARO_GLM_NO_PREFILL=1`), decoding with and without DFlash2 (`"spec": 1`) gave the same
text on three prompts of 384 tokens, twice each; with the prompt path on, two reads of one prompt can part already
(it borrows the pool's slots), with or without a drafter. `glm_dflash_test` passes there (0 of 7 picks differ, the
hidden states' cosine 0.9947 or more).

### The speed calibration

When the setup drafts with DFlash2 - and once, at the first start after an update, for a config that already drafts
with it - Saguaro measures it on your PC against the MTP block (one GPU: against decoding without drafting - on a Ryzen
AI Max APU that is the MTP block's one-GPU decode, `SAGUARO_GLM_MTP_DECODE`) and keeps
the faster. It loads the model twice, the same config without and with `--dflash`. Each time it reads a long document
(about 8,000 tokens, the depth of a real conversation) and answers once to warm up - not counted - then answers fresh
questions about it, sampled as the dashboard samples (the same questions and seeds both times), until about 1,500
tokens are written. The sustained speed - all those tokens over all the time spent writing them - decides: DFlash2
stays only when it is more than 5% faster. It takes 5-20 minutes and shows each step as it goes. The result is kept in
the config (`installer.speed_calibration`); `./saguaro.sh --speed-calibration` measures again (new GPUs, more RAM).
DeepSeek-V4.1's DSpark drafter gets the same check against decoding without drafting (10-30 minutes).

You can also choose yourself and skip the measuring: the setup asks first (m = measure, y = draft with the drafter,
n = no drafting), or pass `--drafting on` / `--drafting off` (`--drafting measure` measures; with `--yes` the setup
measures). Your choice is kept in the config like a measured result, so a start does not measure by itself.
`--no-speed-calibration` is the same as `--drafting on`.

## DeepSeek: small-prompt path selection

DeepSeek can read a small prompt through the streamed GPU flow or through repeated 16-token windows. It measures
transfer and CPU rates at load, then updates its predictions from completed reads. Flow timing corrections stay within
the size class that produced them: 2-31, 32-127, 128-511, or 512 and more tokens. An unmeasured class uses the initial
calibration, so a slow tiny warm-up does not inflate a larger prompt's flow estimate. Windows remain available when
predicted faster; reads of at least 2,048 new tokens use flow when that path is available.

This learning is automatic. `./saguaro.sh --calibrate` separately tunes GPU grouping and CPU threads under the config's
memory policy. The Models page's **Experts VRAM does not hold** choice remains unchanged: **Auto** copies them when
they fit, **From the files** leaves them file-backed, and **In RAM** copies as many as the budget permits.
`SAGUARO_DS4_PATH_PICK=0` is a diagnostic override that selects flow and skips the startup path calibration. It is not needed
to enable size-local feedback, and it is not a universal tuning recommendation.

## DeepSeek: the PCIe lane

While answering, a token's routed experts that VRAM does not hold were all computed on the CPU (the CPU lane). Now,
as for GLM, some of them can go to the GPU instead: read into pinned memory, copied into a few staging slots on the
GPU and computed there, while the CPU computes the rest - so both finish together. How many is decided for every token
from this PC's own measured times: the CPU's time for an expert of the layer's format, the time to read and copy one
to the GPU, the GPU's own time, and whether the experts are in RAM or must come from the SSD. A PC with a strong GPU
link and a weaker CPU streams more; a fast CPU with a slow link streams little or nothing (its GPUs then keep their
slots for experts). Each GPU streams its own layers' experts over its own link; an integrated GPU (Strix Halo) reads
them from pinned memory where they lie when that measured faster. The times are measured at the first start and kept
in `lane-times.txt` beside the model's pack; later starts check them in a few milliseconds, and decode times both lanes
again under load. Both lanes share the PC's memory, SSD and cores, so while answering the first tokens it also checks
that streaming really is faster here, taking turns with the CPU lane alone (separately for tokens whose experts are all
in RAM and tokens that read some from the SSD); where it is not at least 3% faster, it stops streaming and the times
file keeps that verdict. It applies while answering, not while reading the prompt. That check times each layer's
lanes; a second one (v1.1.25, #329) times whole tokens - runs of 8 with streaming allowed and without - because the
streamed experts' trips through the host memory can slow the rest of a token, which no layer's own timing sees; where
whole tokens are not at least 3% faster with it, streaming stops (kept for the next start too).

With one discrete NVIDIA GPU, on Linux or Windows (a single GPU, no helper GPU - where this path was measured; AMD
and several GPUs keep v1.1.27's path unless the settings below are set to 1, and the start's log says which path
it took; on Windows the copies are pinned by need, see `SAGUARO_DS4_PIN_BY_NEED`), and only where experts actually stream from RAM (v1.1.30, #496: the start's timing finds that streaming beats
the CPU lane for some number of a token's experts; where the CPU lane is as fast - a large GPU beside many cores - the
path ends after the timing, and from the next start on it is off from the beginning, its VRAM left to experts, while
`lane-times.txt` keeps that verdict; delete the file to measure again; `SAGUARO_DS4_STREAM_WIN=0 SAGUARO_DS4_LAND=0 SAGUARO_DS4_STREAM_ZC=0`
keep v1.1.27's path anyway): where the CPU lane's experts are copied into RAM (`--mmap-experts auto` when they all fit, or `off`) on one
NUMA node, the copies are pinned and mapped, and the GPU pulls a streamed expert straight from
its copy: it is no longer read into the pinned staging first, so it crosses the RAM once instead of three times and
takes none of the CPU's cores. With DSpark, most of the answer is decoded in verify windows of several tokens; their
experts stream too (up to 16 a layer), not only a single token's. A streamed expert then stays in VRAM: it lands in
one of the layer's recent slots (32 a layer, taken from the profile's coldest VRAM experts) and serves the next
windows. The stream lane's time is measured on the GPU itself. On an RTX 3090 + Ryzen 5 5600X with Maya-XS:
`--bench` decode 12.9 -> 27.8 tokens/s; after a 128K / 256K prompt 14.0 -> 23.2 / 15.9 -> 26.1; prompts unchanged.
On Windows 11, RTX 3090 + Ryzen 7 5800X + 128 GB with Maya-XS and `--mmap-experts off` (on 128 GB the auto copy's
margin leaves the experts in the files): `--bench` decode 14.4 -> 20.7 tokens/s with this path (9.1 with the
experts left in the files); all 101 GB of copies pinned in 3.3 s.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_STREAM` | on (1) | `0`: every expert VRAM does not hold on the CPU, as before |
| `SAGUARO_DS4_STREAM_TOKEN_AB` | on (1) | `0`: the per-layer check alone decides, as in v1.1.24 |
| `SAGUARO_DS4_STREAM_ZC` | on with one NVIDIA GPU (Linux or Windows) where experts stream | `0`: copied experts pass the pinned staging, as before (the GPU does not pull them in place) |
| `SAGUARO_DS4_STREAM_ZC_ALL` | off (0) | with `SAGUARO_DS4_STREAM_ZC=1` and the baseline PCIe lane allowed: after an expert copy is actually pinned, an ordinary one-token route whose picks all have pinned, device-readable copies streams every non-VRAM pick instead of using the measured split. It never overrides a persisted device `lane=off` or changes pre-placement allocation; without usable ZC it is inert. Uncovered routes, the CPU-only/fallback A/B arms, and DSpark verify-window eligibility stay as before; the device-lane decision these flags make is not persisted |
| `SAGUARO_DS4_STREAM_ZC_NOWAIT` | off (0) | with `SAGUARO_DS4_STREAM_ZC_ALL` active: an ordinary one-token layer whose every possible non-VRAM expert has a pinned copy skips the empty CPU response and its wait. Partial layer coverage, the whole-step CPU A/B arm, forced routes, helpers, tensor-parallel/drafter layers, skip policies, and DSpark windows keep the original behavior; without active ZC-all this setting is inert |
| `SAGUARO_DS4_STREAM_WIN` | on with one NVIDIA GPU (Linux or Windows) where experts stream | `0`: verify windows do not stream (a single token's experts only, as before) |
| `SAGUARO_DS4_STREAM_SLOTS` | 16 | a verify window's streamed experts at most, a layer (1-16) |
| `SAGUARO_DS4_STREAM_SHARED` | off (0) | opt-in until the cards measure it: a verify window streams the experts its tokens *share* in place of the split its cost model picks - the experts `N` or more of the window's tokens route to go to the GPU (most-shared first, `SAGUARO_DS4_STREAM_SLOTS` at most), the single-use ones stay on the CPU lane. `1`: the rule at `N=2`; 2-16 set `N`. `DS4_STREAM_SHARED=1` works too. The engine logs the rule's counters, with the windows' tokens-per-expert histogram (`DS4_STREAM_SHARED ... verify windows: windows=.. streamed=.. tokens 1:.. 2:..`) |
| `SAGUARO_DS4_EP` | off (0) | `1`: static expert-parallel decode - each card of a same-socket pair keeps a pool of its partner's layers' hottest CPU-lane experts and computes them for it on async decode windows (GGUF MXFP4 packs; refuses the helper GPU, `SAGUARO_DS4_RECENT` (or `SAGUARO_DS4_LAND`'s 32 on a GGUF), `SAGUARO_DS4_TP_GGUF_UNEVEN`, sync decode). 4x T4: decode solo 12 -> 23 tok/s, 4 chats 16.9 -> 31, a 32K read ~5 % slower. Turns `SAGUARO_DS4_MODULE_WARM` on. The setup writes `1` with `SAGUARO_DS4_EP_PAIRS` for the cards chosen on a GGUF quant's install of two or more NVIDIA cards carrying none of the refused switches; on AMD (never measured on a card there) and on the EXL3 quants (not GGUF packs) it stays off, opt-in as before |
| `SAGUARO_DS4_EP_SHARE` | 0.5 | with `SAGUARO_DS4_EP`: the share of each card's expert room given to the partner's experts (0.05 .. 0.95) |
| `SAGUARO_DS4_EP_PAIRS` | `0:1,2:3` | with `SAGUARO_DS4_EP`: the card pairs (CUDA ids; the setup writes the pairs of the cards it chooses - the ids the engine numbers them, 0 .. n-1) |
| `SAGUARO_DS4_EP_DEBUG` | off | with `SAGUARO_DS4_EP`: a stall report naming the oldest unanswered partner job |
| `SAGUARO_DS4_MODULE_WARM` | off (on with `SAGUARO_DS4_EP`) | lazy CUDA module loading with every kernel of the binary loaded at each device's start (more expert room than EAGER, no first-launch stalls); `SAGUARO_DS4_MODULE_WARM_SKIP` = comma-separated kernel-name parts to leave lazy, `SAGUARO_DS4_MODULE_WARM_MB` = the VRAM kept for kernels still loaded later (cuBLAS's) |
| `SAGUARO_DS4_PIPE` | off (0) | `1`: pipelined decode - the conversations' plain rounds go as two groups in flight (one group's later layers run on the later GPU while the other's earlier ones run on the first), from `SAGUARO_DS4_PIPE_MIN` conversations at once; a plain layer split only (refused with `SAGUARO_DS4_EP`, ERNIE, threads mode, `--tp` tensor parallelism, the helper GPU, dumps, a failed peer all-reduce); logprobs / logit_bias requests and a background read defer the round |
| `SAGUARO_DS4_PIPE_MIN` | 4 | with `SAGUARO_DS4_PIPE`: the conversations at once a round pipelines from (2 at least; with fewer, DSpark's drafts fit a round) |
| `SAGUARO_DS4_READ_GROUP` | off | `<chunks>`: the single-GPU layer-major prompt read runs in groups of that many consecutive chunks - one group's activations held in host RAM instead of every chunk's (same answer for any size); one INFO line at the first read says whether it engaged |
| `SAGUARO_DS4_LAND` | on with one NVIDIA GPU (Linux or Windows) where experts stream | `0`: a streamed expert does not stay in VRAM, and a GGUF gets no recent slots |
| `SAGUARO_DS4_RECENT` | 32 (a GGUF: with `SAGUARO_DS4_LAND`) | the recent slots a layer (VRAM slots taken from the profile's coldest experts) |
| `SAGUARO_DS4_ERNIE_CHUNKS` | on (1) | ERNIE-5.5-Flash ([ERNIE55.md](ERNIE55.md)): `0` reads prompts in windows of 16 instead of the chunked prompt path (much slower; for comparisons) |
| `SAGUARO_DS4_ERNIE_HEAD_Q8` | on (1) | ERNIE-5.5-Flash: the BF16 head held as Q8_0 at load (half its 1.65 GB: the VRAM a 128K context's chunked prompts need on a 12 GB card, and 0.8 GB less read a token); `0` keeps BF16 |
| `SAGUARO_DS4_ERNIE_SYNC` | off (0) | ERNIE-5.5-Flash: `1` waits for the GPU at each decoded layer's end (as before; a check) |
| `SAGUARO_DS4_ERNIE_RX` | unset | ERNIE-5.5-Flash, Linux, opt-in: the path of `libmaya_ds4_ernie_rx.so` (`tools/ds4/build_ernie_rx.sh`, an AMD card's HIP build of the expert kernels): the card computes the CPU lane's most-routed experts for a decoded token, beside the lane (measured: an RX 6700 10 GB beside an RTX 5070 takes 2977 experts - 44% of the profile's picks, 9.7 GB - and decode goes 17.3-20.4 -> 20.4-21.5 tok/s; [ERNIE55.md](ERNIE55.md#an-amd-card-beside-the-nvidia-one-linux-opt-in)) |
| `SAGUARO_DS4_ERNIE_RX_DEVICE` | 0 | its HIP ordinal |
| `SAGUARO_DS4_ERNIE_RX_MIB` | 9216 | its experts' budget on the card (MiB) |
| `SAGUARO_DS4_PIN_BY_NEED` | off (0); on for Windows' one-GPU path | where the system cannot lock every expert copied into RAM for the GPU (Windows locks about half the RAM): `1` pins them a layer at a time, the layers whose copies the routing profile uses most first, until a pin fails or `SAGUARO_DS4_PIN_GB` is reached; the GPU pulls those in place, the rest go through the staging. Without it a pin that fails leaves every copy to the staging (an RTX 3090, Maya-XS, 101 GB of copies held to 50 GB pinned: decode 16.3 -> 20.3 tokens/s; all of them pinned: 29.0). A GPU that does not address registered memory at its host address (Windows' WDDM) takes its mapped address, with one GPU |
| `SAGUARO_DS4_PIN_GB` | 0 (no cap) | with `SAGUARO_DS4_PIN_BY_NEED`: pin at most this many GB of the copies |

The engine's decode summary (`streamed to the GPU: N`) and the `pcie=` key of its STAT lines (experts a token
streamed) show it at work; the start's log prints each format's times and how many of a token's experts it streams.

With several GPUs, where the CPU lane's experts are copied into RAM (two NUMA parts) and prompts run in chunks, the
copies are pinned at load as well, and the prompt path copies a GGUF's expert to the GPU straight from them: no pass
through the CPU's staging first, which only gathers a tensor-parallel member's columns of the down. The load says
`the copied experts pinned (N GB in S s)`; where the pin fails it says so, and the prompt path stages them as before.
On an RTX 3090 + 8 RTX 5060 Ti (`--tp 8`, orcarouter's Mix-256G, 125 GB pinned in 50-110 s) a 16K prompt 406 -> 595
tokens/s.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_COPY_PIN` | on (several GPUs, copies in RAM, chunked prompts) | `0`: the copies are not pinned; the prompt path stages every expert through the CPU, as before |
| `SAGUARO_DS4_FLOW_DIRECT` | off (0) | `1`: on the flow (a GGUF's prompt path), a pinned copy is DMA'd in place from its NUMA parts, as off the flow, instead of copied by the readers into staging first - the same bytes, the same results. 4x T4, a 28K read: the readers' copies held the stream to ~1.7 GB/s a GPU. With `SAGUARO_DS4_YOCO_FLOW=1 SAGUARO_DS4_COMBINE_ROWS=1` (4x T4, GSQ IQ2_XS, `SAGUARO_DS4_RING_MB=390`, A B B A): 28K 88.4 -> 66.0 s, 100K 239.3 -> 183.2 s (opt-in until measured more widely) |
| `SAGUARO_DS4_READER_PIN` | on (1) | on a host of two NUMA nodes or more, each GPU's prompt-path readers (the `DS4_READERS` threads that read a GGUF's experts into its staging) pinned on that GPU's own node's physical cores - left where the OS put them before, on a two-node host they drifted across sockets mid-read, and the staged bytes and the arena part they feed are on the GPU's node. The load says so once a card: `ds4 readers: CUDA<n> pinned to node <k> (<c> cores)`. One node, no NUMA or no sysfs answer: nothing pinned, as before. `0`: off |
| `SAGUARO_DS4_COMBINE_ROWS` | off (0) | `1`: a prompt chunk's expert outputs added over the set's own tokens, not every token of the chunk - the same sums in the same order; a small prompt ring (one expert a batch) paid ~8 s of combines in a 28K read on a T4 |
| `SAGUARO_DS4_ZERO_COPY_COMBINE` | off (0) | `1`: the host-routed decode's expert sum reads the CPU lane's weighted part where the CPU wrote it (the pinned `h_part` block, host-mapped) instead of copying it into a VRAM buffer first - the layer's H2D copy and its VRAM round-trip are gone, the same values added in the same order. Only `SAGUARO_DS4_SYNC` (or `SAGUARO_DS4_ASYNC_T` below 16) takes that path: the default async decode already has the CPU lane's part arrive in a host-mapped block the expert kernels read in place, and a prompt's `moe_combine` is all on the card. QFN's `SAGUARO_ZERO_COPY_COMBINE` measured +0.6 % decode on 4x T4 and +1.1 % on an RX 9070 XT, byte-identical on both and within noise on a P40; DS4's is opt-in until its own card A/B |
| `SAGUARO_DS4_PIN_LAST` | on with NVIDIA on Windows, else off | `1`: the copies are pinned at the end of the load, after the engine's own pinned buffers (prompt staging, the CPU lane's rings), and only while `SAGUARO_DS4_PIN_ROOM_GB` more can still be locked - else they stay unpinned and the prompt path stages them, as when the pin fails. Windows caps what one process may lock; pinning 131.8 GB of copies on a 160 GB PC left too little for the staging and the start failed (#589). `0`: pinned as the experts are copied, as on Linux |
| `SAGUARO_DS4_PIN_ROOM_GB` | 1 | with `SAGUARO_DS4_PIN_LAST`: the room left lockable for what the engine pins later |
| `SAGUARO_DS4_COPY_FAIR` | on (with RAM copies) | `0`: the copy budget takes the experts in one global most-routed order, as before. On: each layer's most-routed experts interleave round-robin, so the budget covers every layer once before it deepens any - a token crosses every layer, and a colder layer with no copied expert at all disk-reads on each of its picks (measured on 2x RTX 3080 + 96 GB RAM, a 155 GB GGUF with 61% of the CPU-lane experts copied: long generations about 3x faster with the fair interleave than over the global order). |

## DeepSeek: long prompts read without the second half's work

DeepSeek-V4.1-Flash's layers 20-39 see the earlier tokens of a prompt only through what layer 20 keeps of them (its
compressed KV and index keys), and each of them looks back one window of 128 tokens. So for the answer and for what the
decode keeps, those layers need their full work only on the last ~2,700 tokens of a prompt: before that, layer 20
computes just what the later layers read, and layers 21-39 do nothing. The answers are the same (up to the order the
experts' outputs are added in), long prompts are read faster, and the experts are read as before. DeepSeek's own
serving goes further and runs layers 20-39 on the last 128 tokens only, which shifts the answers a little; `2` does
that. It applies to prompts of ~3,700 new tokens or more, on one GPU (several GPUs read prompts as before).

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_PROMPT_SKIP` | on (1) | `0`: every layer on every token of a prompt, as before; `2`: DeepSeek's own (the last 128 tokens only) |
| `SAGUARO_DS4_YOCO_FLOW` | off (0) | `1`: a layer split of single-GPU layers on the flow takes the skip too (the cut at a chunk's start, as off the flow); without it a split on the flow reads every layer on every row unless the layers from the skip on share one GPU |
| `SAGUARO_DS4_YOCO_TP` | off | `1`: the skip also for one tensor-parallel group that holds every layer and reads its prompts on the flow (`SAGUARO_DS4_FLOW_TP=1`), its rows cut anywhere in a chunk as on one GPU (off the flow a group skips already) |
| `SAGUARO_DS4_DSPARK_CUM` | 0.5 | DSpark drafting: a draft is verified only while the chance that it and every draft before it are kept (the product of their confidences) stays at least this, so a window whose later drafts would likely be lost is not verified whole. The same tokens but for near-tie flips (the cut changes the window's width, and the width shifts the logits at a near-tie - [USING.md](USING.md)); a Radeon 8065S with Maya-S decoded 12.04 -> 12.82 tok/s (+6.5%). `0` = off (only each draft's own floor, `--dspark-conf`); a request's `strata_tune` `spec_cum` sets it for that request |
| `SAGUARO_DS4_DRAFT_COST` | off (0) | opt-in until measured on GPUs. `1`: DSpark's window by what a verified row costs on this PC, in place of the cut above. Of the drafts above their own floor (`--dspark-conf`), a round verifies as many as commit the most tokens a millisecond: the chance each draft holds (its confidence, moved towards what drafts of that confidence at that position did) against the measured round time of a window of that many rows, kept apart for contexts under 8K, under 64K and longer. A round far slower than its size is known to take (a stall, a cold read) counts as twice that at most; a size measured in a slow stretch, or not yet, is tried again when its drafts are likely to hold. With `--parallel` the windows of a step are planned together at the measured time of a step of that many requests by its rows in all: one request's extra rows are charged for the time they add to the others, and a request whose drafts are likelier to hold may take more than its even share of the 16 rows. The same tokens but for near-tie flips: every draft is still verified, only how many are verified changes, and the window's width shifts the logits at a near-tie ([USING.md](USING.md)). A request's own `spec_cum` keeps the fixed cut for it. The engine log gives the measured costs after each request (`draft cost (DS4_DRAFT_COST)`); `DS4_DRAFT_COST=1` works too |
| `SAGUARO_DS4_DSPARK_LAZY` | on (1) | DSpark drafting: the drafter's head, markov steps and confidences run only for the rows the round's cut (`--dspark-conf`, `SAGUARO_DS4_DSPARK_CUM`, `SAGUARO_DS4_DSPARK_MAX`) can still keep, in up to three steps, the cut checked on the host after each; a head on one device only (a tensor-parallel head group and `SAGUARO_DS4_DSPARK_DUMP` run every row). The same drafts and tokens. `0`: every row, as before |
| `--suffix-draft` (saguaro-ds4) | 3 (on, NVIDIA and AMD) | (the dashboard's Models page: Prompt lookup) prompt lookup beside DSpark: where the answer repeats earlier context (code edits, quoted text), a round verifies the tokens that followed that earlier occurrence (up to 15, past DSpark's block) instead of DSpark's drafts, when its first token agrees with DSpark's and the measured round times and acceptance say it commits more tokens a millisecond. The same tokens but for near-tie flips (greedy: a near-tie can take another word - [USING.md](USING.md); sampled: every token still the model's own draw). 9 GPUs (RTX 3090 + 8x RTX 5060 Ti), Mix-256G, `--tp 8`: whole-file edits 84 -> 111 and 96 -> 144 tok/s, ordinary answers unchanged. Without DSpark (`--dspark none` or `off`, or a round after DSpark's drafts all fell below their confidence) the lookup's drafts are weighed against a plain step the same way: EXL3 3.5 bpw, `--tp 8`, no DSpark, a whole-file edit 48 -> 166 tok/s, a JSON list 57 -> 154, prose unchanged. The value is the shortest match it proposes from; `--suffix-draft 0` turns it off; a request's `strata_tune` `suffix_draft` (0/1) sets it for that request. On AMD its long verify windows (up to 16 tokens) do not always give the same bits as the short ones, so a greedy answer can take another word at a near-tie (the same quality); a Strix Halo with DSpark: a whole-file edit 46 -> 58 tok/s, ordinary answers unchanged |

## DeepSeek: which way a prompt goes, and its buffers

With every layer's experts on the flow (a GGUF's, read in place), a prompt goes through the chunked pass or through
windows of 16 tokens by a timing prediction: this run's measured speeds, what earlier prompts took and what the page
cache holds. The two paths round differently, so the same prompt can take the other path in another run and give other
logits. `SAGUARO_DS4_PROMPT_PICK=length` decides by the prompt's length alone (the chunked pass from 96 tokens, windows
of 16 below), so a prompt always takes the same path, and the load no longer times the paths. It is opt-in until it is
measured.

A process's first cuBLAS products pay the library's start, and the first prompt through the chunked pass paid it. The
engine now pays it at load, on a thread of its own, while the first person still types: the pass's kinds of product on
zeros in the prompt buffers, which stay zeros, so the answers are the same. A prompt that comes first waits for it,
never longer than its own first products would have taken; a picture waits for it too (it may borrow those buffers).

Where the chunk's buffers do not fit the GPUs, the load no longer fails: the chunk is halved (down to 256 tokens), and
below that prompts run in windows of 16. The log says which.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_PROMPT_PICK` | the timing pick | `length`: the chunked pass from 96 tokens, windows of 16 below; `length:N`: from N tokens (opt-in until measured) |
| `SAGUARO_DS4_PROMPT_WARM` | on | `0`: the first chunked prompt pays the GEMM library's start, as before |
| `SAGUARO_DS4_RING_MB` | by the link | the prompt path's staging ring a GPU (MB). Unset: sized at load from the GPU's measured host link - batches (a quarter of the ring each) of about 10 ms of it - one expert where the link takes 1 ms or more for one - at least one expert, at most the 400 MB it was before and 1/16 of the GPU's VRAM room for experts, so a slow link (PCIe Gen2) waits less for each batch and a fast one keeps 400 MB (the log's `prompt ring` line); `auto`: from each GPU's VRAM room for experts at load, 64 MB a GB of it, 400-1200 MB - more of a prompt's likely experts queued early where the GPUs cannot hold them, for that much VRAM less for experts (opt-in until measured) |
| `SAGUARO_DS4_SETTLE_MS` | 0 (off) | after a chunked prompt, the expert cache learns from the prompt's picks (as it does from windows) and moves the hottest of them into VRAM in rounds of its usual swap rule, for at most this many ms, so the decode that follows finds them on the card; the first answer token comes that much later. Placement only, as the cache's own moves (opt-in until measured) |

## DeepSeek: trying the 4.3 GB drafter (setup, opt-in)

| Setting | Default | Meaning |
|---|---|---|
| `SAGUARO_DS4_DRAFTER` | unset | `xs2`: the setup takes the DSpark drafter with its routed experts in 2 bits (4.3 GB, the one Maya-XS ships with) instead of the shared 8 GB one, for any Maya quant, and builds the pack's `mtp.*` blocks from it - nothing downloads unless the setup is told to; a complete `dspark/dspark-xs2.bin` + `.json` beside the quants is taken as it is. Unset: every quant keeps the drafter it ships with. The cards measure its acceptance and speed against the 8 GB drafter before anything defaults to it |

## DeepSeek: choosing the drafter GPU group

With several GPU groups, the DSpark drafter normally occupies the first group's lead GPU. Set
`SAGUARO_DS4_DSPARK_GROUP` to a zero-based group index to place its three blocks and experts on another group's lead.
This can free space on a tensor-parallel pair by moving the drafter to a separate GPU. It moves memory pressure
to the chosen GPU, whose main-model expert cache may shrink; it does not split the drafter across the group.

Use an explicit `SAGUARO_DS4_SPLIT` so the trunk layout stays under your control. For example, with three GPUs and
`--tp 2`, `SAGUARO_DS4_SPLIT=36,4 SAGUARO_DS4_DSPARK_GROUP=1` puts the first 36 trunk layers on the two-GPU group, the last four
on the singleton group, and the drafter on that singleton GPU. Group indices refer to the engine's groups,
not physical GPU indices. The startup message identifies the selected group's lead device.

The setting requires DSpark to be loaded and a multi-GPU layout. Invalid group values or a missing explicit
split fail loading. Unset it to restore the first-group placement; it changes no default. Moving weights between
execution devices or changing expert residency can change floating-point results, so this is not a bit-exactness
or universal speedup claim. Measure your workload with drafting enabled and disabled.

## DeepSeek: long prompts on two tensor-parallel groups

A long prompt's chunks go through the GPU groups as a pipeline, and past the prompt skip's first layer (V4.1: 20)
the layers run only on the prompt's last rows - so the layers before it set a chunk's pace. One wide group
holding them all is slow: its members wait on the host-memory sums every layer, and DeepSeek-V4.1's 2304-wide
experts (18 blocks of 128) split over 8 GPUs leave two of them 3 blocks a layer that every sum waits for. Two
groups of four, each taking about half of those layers, run two chunks at once. `--tp 4` makes the groups (the
RTX 3090 alone, then two of four RTX 5060 Ti) and `SAGUARO_DS4_SPLIT=3,10,27` gives the 3090 layers 0-2 and the drafter,
the first group layers 3-12 and the second 13-39 with the head (the automatic split does not yet weigh the skip:
it puts every layer before it on one group). RTX 3090 + eight RTX 5060 Ti, EXL3 3.5 bpw, `--prefill-chunk 8192`
(6400 lent, `SAGUARO_DS4_EXL3_LEND=1`), a fresh 118K-token prompt: `--tp 8` 1,775-1,786 tok/s, this 2,307 (each stage ~1.8-2.1 s a chunk);
decode at 118K context the same (33.0 against 31.9 tok/s, 32 greedy tokens); perplexity 3.4080 against 3.4083
(47,081 tokens). `SAGUARO_DS4_RECENT=40` lends chunks of 8192: 2,389 tok/s, but fewer experts stay in VRAM (decode at
118K 28.6). `SAGUARO_DS4_SPLIT=3,9,28`: 2,128; `2,10,28`: 2,071; `--tp 9`: 1,558. At short context it answers slower: 12
short prompts with DSpark (temperature 1) 63.7 against 69.8 tok/s - the first group's 10 layers keep ~89% of their
experts in VRAM, the second's 27 only ~23%, and each token waits on the second's CPU lane.

## DeepSeek: skipping light experts the SSD would read

When DeepSeek-V4.1-Flash's experts do not fit in VRAM and RAM, a token waits for the SSD to read the experts it was
routed to. `SAGUARO_DS4_DISK_SKIP_W` lets a token go without a routed expert that weighs little in its route **and** is
not in RAM at that moment; experts already in VRAM or RAM are always computed. **It changes the answers**, is off by
default. It applies while answering (and to a draft's check), never while reading the prompt.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_DISK_SKIP_W` | off (0) | leave out a routed expert below this share of its token's route weights when its pages are not in RAM (the page cache or the RAM tier; on Windows: sampled pages of the engine's working set). The weight it carried is lost. `0.10` changes the answers less, `0.14` leaves out more |
| `SAGUARO_DS4_DISK_SKIP_FROM` | 0 | the first layer it applies to |
| `SAGUARO_DS4_RAM_SKIP_W` | off (0) | the same rule for **every** routed expert VRAM does not hold, in RAM or not: a token goes without the light ones the PCIe lane or the CPU lane would read. Where the experts all sit in RAM the decode is bound by the RAM's bandwidth, and each one left out is an expert's bytes not read (an RTX 3090 + Ryzen 5 5600X, Maya-XS with DSpark, `--bench` decode 27.8 -> 33.3 tokens/s at `0.10`, 39.7 at `0.14`; 16-token windows of these docs, each sequence's perplexity against the exact build's: mean \|log ratio\| 0.117 at `0.10`, 0.153 at `0.14`, against 0.073 between two exact runs). With it `SAGUARO_DS4_DISK_SKIP_W` does nothing |
| `SAGUARO_DS4_RESIDENT_TOPK`, `SAGUARO_DS4_RESIDENT_SKIP_W` | off (0, 0) | **changes the answers - Turbo**: the same rule for every routed expert **wherever it lives** (VRAM too), where `SAGUARO_DS4_RAM_SKIP_W` only reaches the ones VRAM does not hold. A decoded token (or a draft window's row) computes only its `_TOPK` heaviest routed experts of the model's 6 (the top-1 always runs) and/or drops those whose share of the route's weights is below `_SKIP_W`; the kept weights are renormalised to the route's sum. Dropped experts get a null plan entry (the GPU kernels skip them, the CPU lane never sees them). Prefill is exact. AMD Strix Halo (Windows, all experts in VRAM), UD-IQ1_M with DSpark, greedy, a three.js page: 40.8 tok/s off, 42.5 with Turbo's other settings, 44.6 (`_TOPK=5`), 47.1 (4), 49.4 (3), 50.6 (2: the page still parsed, 2% more than 3); `_SKIP_W=0.12` 45.1, `0.20` garbage. Turbo uses `_TOPK=3` |
| `SAGUARO_DS4_DISK_SKIP_AUTO` | 0 | `1` (with `SAGUARO_DS4_DISK_SKIP_W`): skip only while the model is cold, so warm answers are the unmodified model's. It starts on after a start, and switches off - in the middle of an answer too - once the share of experts read from the SSD stops falling (a level that depends on the PC), or after `SAGUARO_DS4_DISK_SKIP_BUDGET` (512) tokens. It switches on again only between requests, never during an answer and never just because a conversation moves to a new topic: when most of the experts the last answer left in RAM are gone (an idle while other programs took the RAM) |

It helps where answering waits on the SSD - a PC whose RAM holds only part of the experts, most on a first answer
about a topic - and does nothing where the experts sit in VRAM and RAM. Without `SAGUARO_DS4_DISK_SKIP_AUTO`, where the
RAM cannot hold the experts a conversation uses, it keeps skipping on later answers too. The engine's decode summary
(`decode left out ...`, `DISK_SKIP auto: ...`) and the `skipped=` / `skip_on=` keys of its STAT lines show what it
did.

An expert it leaves out is never computed, so its pages never come off the SSD: where the RAM copies
(`--mmap-experts off`) do not hold every expert, one that is picked light again and again is left out all through a
conversation. `SAGUARO_DS4_COPY_SWAP=1` lets the copies follow the routes, as the RAM tier's do: between answers' tokens a
layer's hottest expert read from the files (its heat counts the left-out picks too) takes the place of its coldest
copy, read by a thread of its own into a free slot the layer keeps (one expert a layer more RAM, ~0.44 GB on Maya-S).
The copies keep their RAM, so nothing else leaves the page cache for them. The same answers' arithmetic: it changes only
where experts sit, and so fewer are left out. An RTX 3090 with 128 GB of RAM, Maya-S, `SAGUARO_DS4_COPY_GB=96`,
`SAGUARO_DS4_DISK_SKIP_W=0.20`, 8,192-token answers: 15.0 / 15.8 -> 15.8 / 15.9 tok/s, 5.0-5.8 -> 3.5-4.5 experts a token
left out in the second half; after a 4,096-token answer, 6 prompts' KL against no skipping 0.0184 -> 0.0149 (no skip:
0.0171, all within the noise). The idea is Abyss's RAM fill for its disk tail skip
([zephel01/Abyss](https://github.com/zephel01/Abyss) v1.3.46, issue #8 there).

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_COPY_SWAP` | off (0) | `1` (copy mode: `--mmap-experts off`): a layer's hottest expert read from the files takes the place of its coldest copy; nothing to do where the copies hold every expert |
| `SAGUARO_DS4_COPY_SWAP_MARGIN` | 1.25 | a move when the hot one's heat is above the cold one's x this + 1 |
| `SAGUARO_DS4_COPY_SWAP_EVERY` | 8 | at most one move every this many tokens (one at a time); 4 or 2 left out no fewer on the PC above and were slower |

With `SAGUARO_DS4_DISK_SKIP_W` set, the engine log gets a line every 512 decoded tokens: the experts a token left out and
the copy swaps (`ds4: DISK_SKIP: ...`).

## DeepSeek: a RAM store for the experts read from the SSD (opt-in until measured)

Where the RAM cannot hold every expert VRAM leaves over (a 64 GB PC beside a 120-270 GB GGUF), the CPU lane reads them
in place from the model's files (`--mmap-experts`, auto when the copy does not fit), and the OS page cache decides which
stay in RAM: it knows nothing of which experts are hot, reads a page at a time as the lane faults, and gives them up to
any other I/O. `--ssd-cache` gives that RAM to a store of whole experts instead (the setup writes `--ssd-cache auto` into a GGUF's config on AMD under Linux: an RX 9070 XT with 91 GB of RAM and GSQ-RCO IQ2_XS decodes at 11-13 tok/s with it, 4.4 without):

- an expert is read whole into a slot of the store's own, past the page cache (Linux: `O_DIRECT`; a file whose
  unbuffered reads fail - some USB bridges refuse them - is read through the page cache from then on, and the log says
  so; on Windows through the files' ordinary handles, so there the page cache still sees the reads - see
  `SAGUARO_DS4_STORE_UNBUFFERED`);
- a slot is its expert's own size: each of its three matrices rounded up to whole 4096-byte pages, with room for the
  page offset it is read at, so layers of one quantization share a slot size and a GGUF that quantizes its layers
  differently gets a few (the 2.25 bpw set's experts run from 9.12 to 11.34 MB). The store's size counts those bytes,
  so the same RAM holds more experts than slots of the largest size would;
- when it is full, `--ssd-policy` decides which expert gives way: `lru` the least recently asked for, `lfu` the least
  asked for lately (its count decays), among the experts of the same slot size; never one a token is computing. Each
  slot size keeps the share of the store it took (at load: in the order below) until RAM is given back, and while a
  slot size holds no slots, room for its first ones stays kept for it, in the store and in the RAM the others grow
  into (those first ones need only 6 GB of RAM free beside them, halfway from `SAGUARO_DS4_STORE_FLOOR_GB` to
  `SAGUARO_DS4_STORE_GROW_GB`), so a layer read late, or one whose RAM was given back, still gets some;
- at load it is filled with the profile's hottest CPU-lane experts, then (`SAGUARO_DS4_STORE_SPARE`) with the VRAM experts the
  profile counts least - the ones the expert cache gives back to the CPU lane first - then with the CPU-lane experts
  the profile has not seen, experts of equal count across the layers in turn; an expert that leaves VRAM is
  copied into it from VRAM (`SAGUARO_DS4_STORE_PUT`), so the lane does not read it from the SSD;
- a token computes the experts the store holds while it reads the others, each as its read lands (`SAGUARO_DS4_STORE_SPLIT`);
- the PCIe lane, the expert cache's moves into VRAM and the prompt's chunks copy an expert out of the store when it
  holds one, instead of reading it;
- it grows in chunks while 8 GB of RAM stays free beside it, and gives chunks back when the free RAM falls below 4 GB
  (another program opened), checked every second.

It changes no arithmetic: the same bytes are computed the same way (the PCIe lane's split follows measured times, so
it may stream other experts, as it can from one run to the next). Whether it is faster than the page cache has not been
measured yet, so it is off by default. It applies to a GGUF's experts read in place; where
`--mmap-experts auto` copies them all into RAM it does nothing (the copy is the faster way), and it stays off with
`SAGUARO_DS4_RAM_TIER=1`. The engine log says what it took (`ds4: RAM store ...`: its GB and slot sizes, then the experts
read in at load, their GB and how many of each slot size) and, after a decode, how a token's
experts came (`RAM store: ...`; STAT lines: `store_hit=`, `store_miss=`, `store_wait_ms=`).

The `SAGUARO_DS4_STORE_*` settings go in a config's `"env"` or the environment.

| Setting | Default | |
| --- | --- | --- |
| `--ssd-cache GB\|auto\|off` (or `SAGUARO_DS4_STORE_GB`) | off | the store's size in GB, each expert counted at its own size, at most every expert it could hold; `auto`: the free RAM at load (after VRAM's experts and any RAM copies) less `SAGUARO_DS4_STORE_ROOM_GB`, not started under 4 GB |
| `--ssd-policy lru\|lfu` (or `SAGUARO_DS4_STORE_POLICY`) | `lru` | which expert gives way when it is full |
| `SAGUARO_DS4_STORE_ROOM_GB` | 12 | `auto` leaves this much of the free RAM to the system and the owner's programs |
| `SAGUARO_DS4_STORE_FLOOR_GB` | 4 | below this much free RAM the store gives chunks back |
| `SAGUARO_DS4_STORE_GROW_GB` | 8 | a new chunk only while this much RAM stays free beside it (a slot size's first: halfway from `SAGUARO_DS4_STORE_FLOOR_GB` to this) |
| `SAGUARO_DS4_STORE_THREADS` | 8 | its reading threads |
| `SAGUARO_DS4_STORE_PRELOAD` | 1 | `0`: nothing read at load; the first tokens fill it |
| `SAGUARO_DS4_STORE_SPARE` | 1 | `0`: no VRAM experts in the slots the CPU lane's leave over |
| `SAGUARO_DS4_STORE_PUT` | 1 | `0`: an expert leaving VRAM is not copied into the store (the lane reads it from the SSD when it needs it) |
| `SAGUARO_DS4_STORE_SPLIT` | 1 | `0`: a token waits for all its reads, then computes its experts at once |
| `SAGUARO_DS4_STORE_FLOW` | 1 | `0`: a prompt's chunks read every expert from the files, as without the store |
| `SAGUARO_DS4_STORE_AHEAD` | 0 | `1`: the lookahead's guesses for the next layers are read into the store behind every demand read, a guess still queued once the token is past its layer dropped. Off: with the store the guesses are not read at all (never into the page cache) |
| `SAGUARO_DS4_STORE_UNBUFFERED` | 0 | Windows: `1` reads with `FILE_FLAG_NO_BUFFERING`, a handle a reading thread; Windows' unbuffered reads of a file the engine also maps take a slow path, so measure it first |

Not taken over from the design this follows, as they measured as losses there: filling the store in the background
after the model is ready, the GPU reading the store's slots in place over PCIe, and filling it after each prompt with
the prompt's experts.

To measure it against the page cache (one model, the same prompts, both ways): a GGUF set larger than the RAM, e.g. the
2.25 bpw set, the engine started in a memory cgroup (`systemd-run --user --scope -p MemoryMax=64G ...`) with the page
cache emptied before each run, `--n` decodes of the same prompts with and without `--ssd-cache auto`, comparing decode
tok/s, `decode reads from the disk` and the `RAM store` line.

## DeepSeek: explicit RAM residency

These independent settings are off by default. They are for Linux hosts with enough physical RAM to hold the
chosen model, its Engram tables and the other programs using the machine. They do not change tensor values or
skip any experts, and do not promise a speed increase over a warm page cache.

| Setting | Default | Effect |
| --- | --- | --- |
| `SAGUARO_DS4_ENGRAM_RAM` | `0` | `1`: map and lock both complete Engram tables before serving. The reader copies rows from the locked mappings, including FP8 scales; an unregistered range fails instead of reading the file. Supports Q6_K, MXFP8 and native FP8 + separate scales. Linux; explicitly requesting it on Windows fails. |
| `SAGUARO_DS4_RAM_MARGIN_GB` | `8` | DeepSeek: the system RAM (in GiB, 0 to 4096) the memory planning leaves to everything else when it sizes the expert copies, the warm-up and the prompt caches. A larger value keeps more RAM for other programs; the separate extra room `--mmap-experts auto` wants before it copies every expert is unchanged. It is planning headroom only: later allocations and page-cache growth are not limited by it. `SAGUARO_DS4_COPY_GB` and `SAGUARO_DS4_WARM_CAP_GB` still cap what is copied or warmed. Logged at start when set. |
| `SAGUARO_DS4_REQUIRE_ALL_RAM` | `0` | `1`, with `--mmap-experts off`: copy every CPU-lane GGUF expert to anonymous RAM. Do not reduce the selection to the available-memory estimate or `SAGUARO_DS4_COPY_GB`; insufficient allocation or an incomplete selection fails startup instead of silently leaving experts in their files. |

The second option applies to the GGUF expert-copy path. It does not lock the experts: **locked Engram tables and
CPU experts copied to RAM are different guarantees**. Ordinary expert RAM can still be swapped by the OS. Budget
the RAM, avoid swap pressure, and check the model process's `VmSwap` if the deployment requires zero swap.
The original automatic / file-backed modes, Windows and other models keep their existing behavior when these
options are unset or `0`. Restart the model after changing either option.

For an existing DeepSeek config, retain its other fields and add to `env`:

```json
{"SAGUARO_DS4_ENGRAM_RAM": "1", "SAGUARO_DS4_REQUIRE_ALL_RAM": "1"}
```

Also retain `--mmap-experts off` in the engine's `args`. Neither setting changes context length, DSpark, expert
precision, the GPU selection or the VRAM reserve.

**Locked-memory limit.** MXFP8 / native FP8 tables for 1017 occupy about 202.76 GB decimal; Q6_K depends on the pack.
The process's soft and hard `RLIMIT_MEMLOCK` must cover the page-rounded mappings. Set the limit for the account
or service that actually starts Saguaro (for systemd, the user manager's hard limit matters as well as the service's
`LimitMEMLOCK`). An unlimited limit does not supply RAM. A failed `mlock`, invalid range or unsupported table type
stops initialization with the reason; the engine does not silently fall back to disk.

**NUMA and cache pressure.** Locked file mappings can reuse pages already on one socket even with an interleave
policy. On a multi-socket host inspect `numastat -p PID`, `/proc/PID/numa_maps` and each node's free memory. Leave
headroom on every node. Unused tmpfs copies of another model consume RAM and possibly swap; they are not ordinary
reclaimable disk cache. These settings do not alter global cache limits, delete files or move pages between nodes.
Do not truncate or replace a mapped weight file while its model is running.

**Verify the result.** Look for `Engram RAM ONLY` and the count of experts copied to RAM in the engine log.
On Linux, check that the relevant table ranges in `/proc/PID/smaps` have `VmFlags: ... lo`, `Rss == Size`, and
`Swap: 0`; check the whole process's `VmSwap` separately. The expert-copy count must equal the CPU-lane expert
count. GPU-resident experts are separate. Do not infer these guarantees from total machine `MemAvailable` alone.

A small model-free regression test is available as `python tools/test_ds4_engram_ram.py` on Linux with a C++ compiler.
It checks file/RAM byte agreement, reads after unlink, split FP8 scales, MXFP8 extraction, bounds, and failure when
the memlock limit is zero. Run it as an ordinary user without `CAP_IPC_LOCK`.

## DeepSeek: the CPU lane's threads

DeepSeek's engine computes the routed experts that are not in VRAM on the CPU (the CPU lane), a thread per physical
core; a core's second thread (SMT) is left to the disk and Engram readers. Where the PC offers another way - the
performance cores alone on a hybrid CPU (Intel's P- and E-cores), the first socket's cores alone on two sockets or
more (the experts read in place) - a start times each, once the experts are placed, on the same calls a decode step
makes (several rounds, in turns), and keeps another way only when it is more than 5% faster. The choice never changes
an answer, only the speed; the log says what was measured (`ds4: CPU lane: node, 22 threads (measured, ...)`). It
needs at least 8 experts of one layer on the lane (otherwise the lane hardly runs). Only the CPUs the engine may run
on are used (`taskset`, a container's cpuset).

`SAGUARO_DS4_CPU_LANE` and `--cpu-threads` are **debug overrides of a measured value**: the engine times the lane's ways
itself at start (above), and the setup's `./saguaro.sh --calibrate` measures `--cpu-threads` for this machine
(`tools/calibrate_ds4_tp.py`). Set either and the measuring stops and the value you gave is used. Neither chooses an
instruction set - that is fixed at build time: a CPU without AVX2 runs the engine's AVX1 rows (its GGUF quants), and
there is no switch here to change that.

| Setting | Default | |
| --- | --- | --- |
| `--cpu-threads N` (the config's engine `args`) | a thread per core | at most N threads, a thread per core; nothing is measured |
| `SAGUARO_DS4_CPU_LANE` | measured | `cores`, `pcores`, `node` or `smt` (a thread per logical CPU): that way, nothing is measured |
| `SAGUARO_DS4_CPU_LANE_CPUS` | unset (natural core order) | an ordered comma-separated CPU list for one CPU-lane part: listed allowed CPUs are pinned first, duplicates and disallowed CPUs are ignored, and every unlisted allowed CPU is appended in its original order. Use it to spread workers across CCD/L3 groups without applying `taskset` to the rest of the engine; only worker affinity changes, never the arithmetic. See [CPU-lane ordering](DS4_CPU_LANE_ORDER.md) for an example and measurements |
| `SAGUARO_DS4_LANE_JOBS` | unset (off) | a positive number: that many jobs per CPU-lane thread on the IQ and mixed IQ/MXFP4 expert paths - small calls then use fewer rows per job, down to 8 rows for IQ and 32 for MXFP4; unset or `0` keeps the stock 64 rows. The parity path is unchanged |
| `SAGUARO_DS4_PROMPT_F16` | unset (off) | `1`: AMD `gfx103x` only (RX 6000, Radeon PRO V620) - the prompt's dense GEMMs FP16 in and FP16 out (rocBLAS is tuned there only for FP16-out GEMMs), each row widened to FP32 in place. It changes the answers slightly (each output is rounded to FP16 first); other cards and NVIDIA keep the existing path (`saguaro ds4: CUDA0 ...: the prompt's dense GEMMs FP16 in and out` per GPU) |
| `SAGUARO_DS4_PROMPT_F16_CHECK` | unset (off) | `1`: with the above, the outputs past FP16's range (not finite after widening) are counted and said per GPU after each chunked prompt. Should read 0 |
| `SAGUARO_DS4_COPY_NUMA` (the config's `"env"`) | 2 parts at most | the CPU lane's RAM copies of its experts in this many NUMA parts, `1`-`4`, each on its own node with a worker pool there - so a host of three or four sockets uses them all (the default takes two). 4x Xeon E7-8880 v4 (88 cores), Maya-S + DSpark, `--mmap-experts off`: two RTX 3090s (a pair on sockets 0-1, and one on 2-3, two runs each on the first) 37-39 -> 49 tok/s decode, after a 68K prompt 24-26 -> 32-33 tok/s, the prompt read 644-655 -> 805 tok/s on the first pair (802 both ways on the second); four RTX 3090s (less on the CPU lane) unchanged |
| `SAGUARO_DS4_LANE_SPIN_US` | 20000 | the lane's workers spin this many us idle before they sleep (0 .. 1000000): a decode hands the lane work on few layers, and on an APU a shorter spin leaves the integrated GPU more of the shared power (the answers are the same) |
| `SAGUARO_EXL3_NO_VBMI2` | off | `1`: disables the specialized AVX-512 VNNI + VBMI2 (`vpshrdvd` / `vpermt2d`) unpack kernel for EXL3 `K=4` (`K2=8`) rows (`exl3_cpu_rows_acc*`) and falls back to the generic AVX-512 VNNI path. The VBMI2 path executes FMAs in exact `r=0..15` order and produces bit-for-bit identical outputs across `N=1..8` tokens. |

## DeepSeek: IQ1_S experts on AMD Zen, Zen+ and Zen 2 CPUs

ggml-cpu builds IQ1_S's grid indices (Maya-XS's experts) with the BMI2 `pdep` instruction. AMD's family 17h CPUs
(Zen, Zen+, Zen 2: Ryzen 1000 / 2000 / 3000 desktop, Ryzen 4000 and a few 5000 laptop chips, EPYC 7001 / 7002,
Threadripper 1000-3000) and Hygon's
run `pdep` in microcode, hundreds of cycles each, so the CPU lane spent most of an expert there. On those CPUs the
CPU lane now takes its own IQ1_S rows, which build the indices with plain shifts: the same numbers bit for bit
(checked against ggml-cpu's dot at the start; if they ever differ, ggml-cpu's rows are kept). A user's report from
an EPYC (Zen 2) with Maya-XS: an expert on the CPU 1.6 -> 0.44 ms. Zen 3 and later and Intel CPUs keep the
measured choice as before. The log says `ds4: CPU lane IQ1_S rows: ours without pdep (...)` when it applies.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_IQ1_PDEP` | `0` on AMD family 17h / Hygon, else `1` | `0`: the rows without `pdep` on any CPU (tests: `ds4_iq1_rows_test` checks them against ggml-cpu); `1`: the measured choice (ggml-cpu's dot for a single token) |
| `SAGUARO_DS4_IQ1M_PDEP` | with BMI2: `0` on AMD before family 19h (Zen 3) / Hygon, else `1` | IQ1_M experts' own rows (one token and several): `1` builds the grid indices with `pdep`, `0` with plain table lookups; both bit for bit ggml-cpu's dot (`native_rows_exact_test` checks both; the start check tests the one in use). Only for checking the other form; without BMI2 always `0` |

## DeepSeek: IQ1_S, IQ1_M and IQ2_S experts on the GPU

IQ1_S, IQ1_M and IQ2_S decode through a codebook of 8 KiB, which the GPU kernels copy into each block's shared memory
before the block reads its weights - for a decoded token's few experts nearly as much as the weights themselves. On
CUDA the kernels of these three types for a token's and a verify window's experts, and for a prompt's experts of at
most 4 rows, run only as many blocks as the GPU holds at once: each loads the codebook once, then takes one tile of
rows after another. IQ1_M's codes then come from a table of 4096 entries (the grid value and its 1/8 shift in one
lookup). Each output is summed by the same lanes in the same order as before, so the answers are the same bits
(`ds4_gguf_test --persist` checks this on a GPU; `ds4_iq_host_test` checks the table against ggml without one). The
other types, MiniMax's kernels and AMD (HIP) are unchanged.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_IQ_PERSIST` | on (CUDA, compute capability 8.0 and up) | `0`: the full grids for IQ1_S / IQ1_M / IQ2_S as before (a block a tile, each loading the codebook); the same answers; `1` turns them on for older cards too (a V100 runs about 2% slower with them). `SAGUARO_DS4_IQ_RP=4` or `SAGUARO_DS4_IQ_AHEAD=1` also keep the full grids for the IQ1 types' token kernels |

## DeepSeek: IQ4_NL experts

A pack whose experts are IQ4_NL (ggml type 20, blocks of 32 values) loads: the GPU kernels take them on every path
(token, window, prompt), and the CPU lane reads them through ggml-cpu's rows. The CPU lane rounds their activations to
Q8_0 (ggml's pairing for IQ4_NL), the GPU to Q8_K as for the other low-bit types, so such an expert's sums differ a
little more between the two lanes than the other types' do. A dense matrix in IQ4_NL takes ds4_iq's GEMV as the other
low-bit dense types do.

## DeepSeek: AVX-512 rows for IQ2_XS and IQ1_M experts

On a CPU with AVX-512 (F, BW, VL, DQ) and BMI2 - Intel Xeons since Skylake-SP, AMD Zen 4 and later - the CPU lane has
rows of its own for IQ2_XS and IQ1_M experts (and IQ3_XXS): ggml-cpu's AVX2 dot in 512-bit lanes, each 64 values
decoded once for the call's tokens. The 7-bit sign indices of IQ2_XS / IQ3_XXS get their parity bits in a vector (by
VPOPCNTDQ where the CPU has it) instead of a table load each, and IQ1_M's grid indices come from `pdep`. They need no
VBMI, and they give ggml-cpu's numbers bit for bit (checked against its dot at the start; if they ever differ, the rows
before are kept). By default they serve IQ2_XS from one token a call and IQ1_M from one token (from two on Zen 4).
A Xeon Gold 6152 (Skylake-SP), one thread, GB/s of weights for 1 / 2 / 4 tokens against the rows before: IQ2_XS
2.32 / 2.05 / 1.37 -> 3.62 / 3.02 / 2.09, IQ1_M 1.12 / 0.95 / 0.64 -> 2.05 / 1.63 / 1.08 (`ds4_iq512_rows_test
--bench`, not yet measured on a whole CPU lane). IQ3_XXS keeps its rows (on that Xeon its AVX2 rows were faster). The
log says `ds4: CPU lane iq2_xs rows: AVX-512` when they apply.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_IQ512` | by CPU (above) | `1`: these rows for every call of the three types wherever the CPU runs them (tests: `ds4_iq512_rows_test` checks them against ggml-cpu); `0`: never |

## DeepSeek: a GEMV call's int8 inputs rounded in one launch

A GGUF pack's Q8_0 (and low-bit dense) GEMVs round their activations to int8 first. This used to take one small launch
per job: a decoded token runs a few hundred of them per GPU, each about 2 us of work behind a launch gap. Now a call's
jobs are rounded in one launch before its GEMVs, by the same per-block code. An input that several jobs of the call
read is rounded once and shared: the attention's `wq_a`, `wkv` and the compressor's two matrices all read one x, and
the shared expert's `w1` and `w3` read one too. The int8 values, the scales and the answers are bit for bit the same.
`SAGUARO_DS4_Q8_CHECK=1` checks the batched, shared rounding against the per-job one on every GPU at load (any
difference fails the start); `ds4_gguf_test --trims` checks every mode.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_Q8_BATCH` | on | `0`: a launch a job, as before (the same bits either way) |
| `SAGUARO_DS4_Q8_SHARE` | on | `0`: each job rounds its own input, even one another job of the call reads (the same bits either way); both `0`: as before |
| `SAGUARO_DS4_Q8_CHECK` | off | `1`: the batched, shared rounding checked against the per-job one on every GPU at load |

## DeepSeek: a decoded token's small launches fused

A decoded token runs a few launches a layer that do almost nothing: the HC split (one warp) and its pre-norm (one
block), the attention input's int8 rounding and the layer's copy of the pre slots; and on a group's lead the router
stage - the layer's gate, the next layer's gate (the lookahead's guesses), the routing and the guesses, four launches.
`SAGUARO_DS4_HC_FUSE=1` runs the split and the norm in one launch and rounds the attention's input there (three launches
fewer a layer); `SAGUARO_DS4_ROUTE_FUSE=1` runs the two gates in one launch and the routing and the guesses in another.
`2` does the same for a DSpark verify window's rows too (`SAGUARO_DS4_HC_FUSE=2` also rounds the FFN's input for the
shared expert). The old kernels stay; at load, before any request, every GPU runs both paths on its first and last
layers (random, edge and tie inputs) and compares every byte - a difference fails the start, so the answers are the
same. Not on a wave64 build (gfx908).

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_HC_FUSE` | off (0) | `1`: a decoded token's HC split and norm in one launch, the attention input rounded to int8 there; `2`: a verify window's rows too, and the FFN input rounded for the shared expert (the same bits, checked at load) |
| `SAGUARO_DS4_ROUTE_FUSE` | off (0) | `1`: a decoded token's router stage on a group's lead in two launches instead of four; `2`: a verify window's rows too (the same bits, checked at load; one layer of lookahead, `SAGUARO_DS4_AHEAD` 1, the default). With `2`, `SAGUARO_DS4_ROUTER_ROWS` `2` / `0` run a decode window's rows on the one-token pair kernel too, a row of blocks a token (the same bits) |
| `SAGUARO_DS4_HC_MSN` | off (0) | `1` (with `SAGUARO_DS4_HC_FUSE=2`): a decode window's HC mix and its HC split and pre-norm - the attention's and the FFN's, after their `hc_post` - in one launch each instead of two (1024-thread blocks: the norm block runs the split's own code, each other block four mix blocks side by side). The same bits; compared at load (1, 3 and 16 rows) against the separate launches, a difference fails the start |
| `SAGUARO_DS4_ROUTE_WARP` | off (0) | `1`: the fused routing's two top-k selections (`route_pair_kernel`) by one warp each instead of the whole block's barrier rounds - the same rule (the largest score, then the lowest index), so the same picks |
| `SAGUARO_DS4_X_EARLY` | off (0) | `1`: a decode window's rows of x go into the helper's request (host memory) from extra blocks of the router's gate launch, beside its dots, instead of `route_pair_kernel` storing them after the routing - the same bytes (with the one-token gate kernels: one row, or `SAGUARO_DS4_ROUTER_ROWS` `2` / `0`) |
| `SAGUARO_DS4_PUB_FOLD` | off (0) | `1`: the fused routing's last block to finish publishes the request (a system-scope fence, its row count, a fence, then the sequence number) instead of a one-thread publish launch after it - the same writes in the same order |
| `SAGUARO_DS4_KV_ONE` | off (0) | `1`: a decode window's attention core copies the ring's rows out, finishes the window's new KV rows (norm, rotation, rounding) and writes them back into the ring in one launch instead of three - the same bits (not a DSpark block, which keeps its ring as it was) |
| `SAGUARO_DS4_FIN_FOLD` | off (0) | `1`: the attention output's finish (its inverse rotation) in the few-queries sparse attention kernel, each block its own head's vector after its output; with `SAGUARO_DS4_KV_ONE=1` also q's rotation, in extra blocks of that launch - two launches fewer a layer, the same functions on the same vectors, so the same bits |
| `SAGUARO_DS4_GRAPHS` | off (0) | `1`: a decode step's whole window - every kernel, copy and event of the layer chain, one conversation a window, the async decode path - captured into a CUDA graph and replayed as a single launch, the per-launch host cost (and its sensitivity to a busy host) gone. One GPU or the threads form (`--threads`, `--tp 2`): a member's thread captures its own device's stream, its own journal, its own graph of the window, the members' hand-offs and all-reduces flag spins the kernels resolve at execution; a DSpark drafter is fine - the trunk's step and verify windows are the drafter's own (its draft chain stays eager, its per-position host syncs). Each graphs window runs ONE traversal, in capture mode: the host path runs once (as the eager path's does), every launch recorded; a bucket holds one window shape, and its execs replay re-fed from that traversal's journal (a dynamic site - a position, a ring slot, a sequence, a row count - re-fed with the window's own values; a static site's shape must hold), while a shape the bucket will not hold promotes the traversal's own capture as the bucket's next first run. The same kernels in the same order with the same values: the outputs are the eager path's, bit for bit. Anything that refuses - a capture error, a journal that cannot hold, a node that will not match - disarms graphs for the run (one line on stderr, the window running its own capture's graph first) and decode runs as before; the shapes this cut does not cover (a prompt, `--parallel`'s multi-conversation windows, HIP) run as before whether it is set or not. `SAGUARO_DS4_GRAPHS_DEBUG=1`: the match's, the fill's and every window's findings on stderr; `SAGUARO_DS4_GRAPHS_FUSE=N` (a test hook): a static site's shape bent from the Nth refill on, to prove the refusal-disarm machinery live |
| `SAGUARO_DS4_GRAPHS_DEBUG` | off | `1`: the graphs' bring-up findings on stderr - every window's launches, the refill's refusals with their kernels named, a capture that did not take and why |
| `SAGUARO_DS4_GRAPHS_FUSE` | off | `N`: from the Nth bucket-hit window on, a static site's grid is bent (compared only, never fed) - the bucket must refuse, re-capture, and the disarm must come within the recap budget with decode continuing eager and correct |

## DeepSeek: the router's weights in BF16

The router (384 experts x 5120 a layer) is read twice a decoded token a layer: its gate and the next layer's guesses.
DeepSeek-V4.1's GGUFs hold it in BF16, and the engine kept an F32 copy - 7.9 MB a read instead of 3.9. With
`SAGUARO_DS4_ROUTER_BF16=1` the BF16 rows stay as they are on the GPU and the kernels widen each value to F32 (exactly) and
sum the same products in the same order, so the logits are the same bits; the router's VRAM (~160 MB) goes to experts.
On AMD it is the default, with the router's loads four at a time a lane (gfx1151: 52 -> 21 us a read, decode +3.5%).
`SAGUARO_DS4_ROUTER_CHECK=1` compares every BF16 router at load against the F32 copy and against the host's replay of the
old kernel's sums (1, 3 and 40 rows, and the pair kernel of `SAGUARO_DS4_ROUTE_FUSE`) - a difference fails the start.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_ROUTER_BF16` | on (AMD), off (NVIDIA) | `1`: a BF16 router stays BF16 on the GPU (half the bytes, the same bits); `0`: the F32 copy, as before |
| `SAGUARO_DS4_ROUTER_CHECK` | off | `1`: every BF16 router checked at load against the F32 copy and the old kernel's sums |

The HC mix and split (`hc_mix`, then a one-warp `hc_split`) run twice a layer. Where they are not fused as above,
one launch now does both: the block that finishes a token's last mix runs that token's split, with the same code, so
the values are the same. On NVIDIA they run on a second stream beside the attention and the MoE, off the layer's path,
so there the default keeps the two launches (`2` fuses them there too; not measured yet). On AMD, and with
`SAGUARO_DS4_HC_STREAM=0`, they run on the layer's own stream and take the one launch.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_HC_MIX_SPLIT` | `0` | `1`: the HC mix and split in one launch where they run on the layer's own stream (AMD, `SAGUARO_DS4_HC_STREAM=0`); `2`: on NVIDIA's side stream too; `0`: two launches everywhere, as before (the same bits every way; opt-in until measured) |

A GGUF pack's output head now takes 8 rows a pass instead of 4. Each pass reads the whole head (129280 rows, or a
GPU's share of them), so up to 8 rows (the drafter's block, a short verify window) read it once instead of twice, and
16 rows twice instead of four times. Each row's logits are the same bits at any count.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_HEAD_COLS` | 8 | a GGUF head's rows a pass, `1` .. `16` (it was 4; the same logits at any count) |

`SAGUARO_DS4_DECODE_TRIM=<bits>` takes four more small steps out of a decoded window, each checked at load the same way:
`1` the shared expert's swiglu rounds its output to int8 for its down GEMV, `2` q's norm rounds its output for wq_b,
`4` a verify window's compressor snapshot (four copies) and a ratio-1 layer's latent copy one kernel each, `8` the
DSpark drafter's hand-offs between its GPUs (`SAGUARO_DS4_DRAFT_DEV`) through host-mapped rows and a flag, as a layer
split's groups hand theirs, instead of copies through pinned memory and events. The bits add up (`15`: all four).

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_DECODE_TRIM` | 0 | bits: `1` s2's int8 input from the swiglu, `2` wq_b's from q's norm, `4` the snapshot and latent copies one kernel each, `8` the drafter's hand-offs by host-mapped rows (the same bits, checked at load) |

## DeepSeek: the attention's dense matrices re-quantized at load (opt-in, changes the answers)

A GGUF pack keeps its dense weights in Q8_0. Every decoded token reads all of them, and they take VRAM the experts
could use. `SAGUARO_DS4_DENSE_REQ=q5_k` re-quantizes the largest of them (the attention's `wq_b`, `wo_a` and `wo_b`) at load
with ggml's own quantizer. They then run as a GGUF's low-bit dense matrices do (ds4_iq's GEMV for a token, its FP16 rows
for a prompt). The first start converts them on the CPU (about 20 s for DeepSeek-V4.1-Flash) and keeps the result in
the pack (`<pack>/dense-req-<type>/`, about 3 GB for Q5_K). A later start reads that cache instead (about 2 s). A
cache from another source file or type is not used; delete the folder to free the space.

On an RTX 3090 (24 GB) with 128 GB RAM (Ryzen 7 9700X), DeepSeek-V4.1-Flash-1017 Maya-S, `--mmap-experts off`, `SAGUARO_DS4_DISK_SKIP_W=0.20`:

| | dense weights | experts in VRAM | chat decode | KL (10 questions) | 16K-token NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8_0 (off) | 8.46 GB | 1,177 | 18.6 tok/s | 0.0194 | - |
| `q5_k` | 6.70 GB | 1,361 | 19.7 tok/s (+6%) | 0.0270 | +0.0049 |
| `iq4_xs` | 5.97 GB | 1,407 | 20.1 tok/s (+8%) | 0.0429 | - |

KL is against the unmodified model (no skip, Q8_0). `q4_k` and `iq4_xs` save a little more and change the answers two
to three times as much, so `q5_k` is the one to try. The gain comes from the experts the freed VRAM holds, so it is
largest where the CPU lane runs many experts, and nothing where VRAM already holds every expert.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_DENSE_REQ` | off | `q5_k`, `q4_k` or `iq4_xs`: the Q8_0 dense matrices below re-quantized to that type at load (changes the answers a little). The GPU kernels are in every build; the conversion needs the native-experts build (ggml) - without it the matrices stay Q8_0, with a log line |
| `SAGUARO_DS4_DENSE_REQ_MATCH` | `attn.wq_b,attn.wo_a,attn.wo_b` | the matrices it takes: a comma-separated list, a tensor whose name contains one of them |

## DeepSeek: projecting a direction out (`--ablate`)

`--ablate FILE` removes one direction r from every residual write: each layer's attention output and MoE output
become y - s r (r . y) right before `hc_post`. The use it is written for is abliteration (r a refusal direction), and
the pack is not changed. The direction comes from a `llama-cvector-generator` file (`direction.N`, pick N with
`--ablate-layer`) or from a rank-1 abliteration LoRA GGUF (`lora_a` = s r^T W, `lora_b` = -r, the
`abliterate.direction_layer` and `abliterate.scale` keys), whose direction, layer and scale it reads. An adapter is
applied only as a projection: it must carry the same direction on all three writers of every block (`attn_output_b`,
`ffn_down_shexp`, `ffn_down_exps`); one for some blocks only, without the routed experts, or for another depth is
refused. Its A halves are not used; on the weights it was computed against the result is the
adapter's, on other weights it is the exact projection rather than the adapter. Without `--ablate` nothing runs.
Measured with drafting off, 4x RTX 3090, four restart pairs alternating the two: decode 1.5-3.8% slower (about 3%),
no consistent prompt-speed difference.

| Setting | Default | |
| --- | --- | --- |
| `--ablate FILE` (the config's engine `args`) | off | a control vector or a whole-model abliteration adapter (GGUF) |
| `--ablate-layer N` | the adapter's, or a one-direction file's | which `direction.N` of a control vector (1-4096) |
| `--ablate-scale F` | the adapter's `abliterate.scale` (x `adapter.lora.alpha`), else 1 | s, 1e-6 to 1e6; 1 removes the component along r, above 1 over-projects |

## DeepSeek: tensor parallel 2 on Project Maya's own quants

`--tp n` splits each expert's FFN between the group's GPUs, and a GGUF's experts split only in whole blocks of their
type: Project Maya's quants use 256-value blocks, n_ff 2304 = 9 blocks, so `--tp 2` (or 4 or 8) falls back to 1 with
"tensor parallel 2 -> 1". `SAGUARO_DS4_TP_GGUF_UNEVEN=1` lets a member take whole blocks as even as they go, 5 + 4 for
two GPUs, with the odd block going round the members layer by layer, as EXL3's split128 does. Each member loads,
streams and swaps its own range, the shared expert is split at the same range, and each member's exact expert bytes
are fitted to its own VRAM (a slot fewer at a time when the mean overshoots). A member's prompt copies carry only its
own part (its gate / up rows and its columns of the down), not the whole expert. With `SAGUARO_DS4_FLOW_TP=1` its members take
the prompt flow too, each streaming its own rows, the down gathered on the GPU (on a disk-streaming box the group's
prompts are much slower off the flow).
`SAGUARO_DS4_TP_CHECK=1` checks every expert format and rotation at load, before any request: one token through each
member's parts as decode runs them, summed on the host and compared with the whole expert and shared expert (more than
1e-3 of the largest output fails the start), and each member's prompt copies on its GPU against the file's bytes, bit
for bit.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_TP_GGUF_UNEVEN` | off | `1`: a GGUF's experts split in whole blocks, as even as they go, so its group can form; with `SAGUARO_DS4_HELPER`, the helper takes the group's layers too (on its lead) |
| `SAGUARO_DS4_TP_CHECK` | off | `1`: each member's parts checked against the whole expert at load |
| `SAGUARO_DS4_FLOW_DOWN_SHARE` | off | `1` (with `SAGUARO_DS4_FLOW_TP=1`): a group's members read each streamed expert's down from the files once, through the page cache (dropped once every member read it), where each member read it from the disk itself - the same bytes |
| `SAGUARO_DS4_FLOW_AR_DMA` | off | `1` (on the flow, `SAGUARO_DS4_FLOW_TP=1`, and a group of three members or more, with the wire's sums in FP16 - `SAGUARO_DS4_AR_F16`, on by default): a prompt chunk's all-reduce goes through `chunk_allreduce`, the helper the batches off the flow already use - the DMA reduce-scatter (`ar_rs16_kernel`), or the host's sums when `SAGUARO_DS4_AR_HOST` covers the group - instead of the group's F32 kernel all-reduce: the same rows, in FP16 on the wire. Two members and `SAGUARO_DS4_AR_F16=0` are unchanged. On four mixed-capacity GPUs (two RTX 3090s, two CMP 170HX), weighted `--tp 4`, 50K-token prompt, `--prefill-chunk 4096`, `SAGUARO_DS4_FAT_ROWS=64`, three repeats: 1,623.7 tok/s with the setting off, 1,684.5 with the DMA path, 1,734.0 with `SAGUARO_DS4_AR_HOST=4` and its four threads; decode 62.7 / 62.0 / 65.7, inside that box's noise (two copies of the same binary differed by 7% in decode across arms) |
| `SAGUARO_DS4_FLOW_DOWN_PART` | off | `1` (with `SAGUARO_DS4_FLOW_TP=1` and `SAGUARO_DS4_TP_GGUF_UNEVEN`): each member copies only its own columns of a streamed expert's down to the GPU, compacted where it was read, not the whole down and a gather there - the same bytes in its slot (`SAGUARO_DS4_TP_CHECK` checks them at load) |
| `SAGUARO_DS4_TP_BORROW` | off | `1` (with `SAGUARO_DS4_FLOW_TP=1`): a group's members lend the prompt path the room of their last expert slots for its buffers, as one GPU does, so larger chunks (16K / 32K tokens) leave the decode as many VRAM experts; the experts under the buffers stream during the prompt and are read back after it (its time logged, as the decode waits for it) |
| `SAGUARO_DS4_EXL3_LEND` | off | `1` (opt-in until a DeepSeek EXL3 pack has run it on our machines; never on one GPU, where lent buffers gave wrong answers): an EXL3 pack (its CPU-lane experts copied into RAM) with the expert cache on, on two GPUs or more: every GPU lends the prompt path the expert cache's recent slots for its chunk buffers while a prompt runs - copies of CPU-lane experts, which stream from RAM meanwhile and are copied back after it - so the chunk buffers hold no VRAM of their own between prompts and a larger `--prefill-chunk` costs the decode nothing (8192: as large as the recent slots and the RAM allow - the chunk is lowered to what each GPU's recent slots hold, and the host buffers grow with it). On such a GPU the cache's swap slot sits before the recent slots, so no expert without a copy in RAM is ever lent. A layer of a lending GPU that every expert fitted keeps one of them in RAM, so it has the cache's slots to lend. RTX 3090 + eight RTX 5060 Ti, EXL3 3.5 bpw, `--prefill-chunk 8192` (7424 lent) against 4096 without it: a fresh 118K-token prompt 1,490 -> 1,748 tok/s, an agent's turn of 4,100 tokens 10.1 -> 8.1 s, 1,040 tokens 4.4-4.9 -> 4.1-4.7 s, 5,456 experts a 5060 Ti in VRAM instead of 5,040 (decode at 130K context 54-64 -> 64-70 tok/s), perplexity 3.4117 -> 3.4083. `SAGUARO_DS4_CHECK_LEND=1` compares each lent slot's bytes before and after. A layer split that lends refuses to load where its layers keep too few recent slots for the chunk (a smaller `--prefill-chunk` then). With the elastic K/V take on (`SAGUARO_DS4_ELASTIC_TAKE`, by default), such a lender's recent slots also give the conversations' K/V pool granules when a card's budget runs short - the experts under a given granule compute from their RAM copies on the CPU lane, as a lent slot's do, and the cache drains the fills before a granule is given, skips a given slot and restores it when the room comes back |

A group of two sums its members' partial rows (the attention output's and the MoE's, every layer) by writing its whole
partial out to host-mapped memory and then reading the other's in, four bytes a lane - one direction of the links at a
time. `SAGUARO_DS4_AR2=1` does a prompt chunk's all-reduces in one launch that writes and reads in 128 KB pieces, the
other member's rows read 16 bytes a lane: the same sums, bit for bit. `2` also sends both partials as FP16 (half the
bytes; both members round theirs alike, so they stay equal, but the sums are FP16's, not exact).
`SAGUARO_DS4_AR2_DECODE=1` takes the decode windows' all-reduces to the same kernel, exact. A group of three or more is
unchanged, except on the flow (`SAGUARO_DS4_FLOW_TP=1`) with `SAGUARO_DS4_FLOW_AR_DMA=1`, which takes its prompt chunks' sums
to the helper the batches off the flow already use (`SAGUARO_DS4_FLOW_AR_DMA` above). `ds4_gguf_test --ar <GPU> <GPU>` checks both
against the host's sums on two GPUs and times them.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_AR2` | off (0) | a group of two's prompt-chunk all-reduces: `1` pipelined in one launch, the same sums; `2` FP16 on the wire (half the bytes, the sums FP16's) |
| `SAGUARO_DS4_AR2_DECODE` | off (0) | `1`: a group of two's decode-window all-reduces in the same kernel, exact |
| `SAGUARO_DS4_AR_F16` | on (FP16 on the wire) | a group of three members or more: `0` sums the members' partials exactly, in FP32 and in member order, in the decode (`ar_rs_kernel`) and in a prompt chunk's all-reduce (`allreduce_dma`: the same pieces' schedule with the FP32 rows, twice the bytes over PCIe - on 4x CMP 170HX at PCIe Gen2, `--tp 4`, a 32K prompt reads at 1,276 tok/s against 1,618 with FP16); unset or `1`: FP16 partials and sums (half the bytes; each partial rounded and clamped to FP16's range). Before 1.3.6, `0` reached the decode only - a prompt chunk's all-reduce stayed FP16 whatever this said. The host-summed path (`SAGUARO_DS4_AR_HOST`, five members or more) stays FP16 |
| `SAGUARO_DS4_AR_ZC_BLOCKS` | 1024 | the grid of a prompt chunk's zero-copy all-reduce kernels at most (three members or more: the sums and the gather read over PCIe from host memory). Their threads mostly wait on those loads, so a full grid holds every SM and the compute it should overlap (the next attention slab's) waits; a few blocks keep the link as busy. The same bits at any value. 4x CMP 170HX, PCIe Gen2 x16, `--tp 4`, `SAGUARO_DS4_AR_F16=0`, 32K prompt: 1,273 tok/s at 1024; 1,382-1,402 at 4; 1,340 at 2; 1,175 at 1. A faster link wants more |
| `SAGUARO_DS4_AR_P2P` | off (0) | `1`: a group's all-reduce buffers in its first GPU's memory (above); `SAGUARO_DS4_AR_P2P_LOG=1` names a group that stays host-mapped |
| `--prefill-chunk` (DeepSeek, default) | auto: 4096 / 8192 | the prompt chunk a PC sets when the model loads, by the share of the experts on the CPU lane (estimated from the VRAM and the pack): under 40% 4096, 40% and above 8192 (the engine log prints `prompt chunk 8192 (about N% ...)`). It is capped at 8192; a prompt streams every expert from RAM once a chunk, so where the RAM holds most of them the larger chunk reads long prompts up to ~19% faster. `--prefill-chunk N` sets it by hand |

`SAGUARO_DS4_AR_P2P=1` puts a group's all-reduce buffers and flags in the memory of its first GPU, the other members reaching them by peer access, where the host-mapped rows were a round trip through RAM. The buffers are moved at the end of the load (peer access enabled earlier broke the load's other kernels). A group of up to four members takes it only when every member's BAR1 is at least 1 GiB (ReBAR on: the kernels' loads and stores through a 256 MiB window hung, even for 64 KB); other groups, and a buffer the first GPU has no room for (raise `--reserve-mib`), stay host-mapped. On AMD (HIP builds) the buffers stay host-mapped whatever the BAR (the peer buffers hung the first request on a pair of RX 7900 XTX, #809); the BAR size in the log is read from the card's largest BAR there. Measured on 6x RTX 3090 (tensor parallel 2, three pairs), 12K real-text prompt: prefill 1041 -> 1290 tokens/s, 24K: 1116 -> 1399, decode 96 -> 103 (one stream); tensor parallel 3: no change. The output of this engine is not bit-for-bit repeatable with or without it (last-row logits differ by up to ~4 between two runs of the same setup); the sums themselves are the same.
| `SAGUARO_DS4_HIP_PEER_AR` | off (0) | a tensor-parallel pair's prompt-chunk all-reduces straight between the two GPUs' VRAM, exact (member 0's partial plus member 1's): HIP, and NVIDIA built with `DS4_CUDA_PEER_AR` (on; NVLink pairs ~1.3x faster long prompts on 8x RTX 3090). `auto` compares host, AR2 (when unset) and peer once at startup for eligible TP2 prompt groups; `0`/unset: the existing transport, no probing; `1` forces compatible P2P without timing. Requires bidirectional peer access and spare VRAM; explicit AR2 and flow groups retain their paths. `SAGUARO_DS4_PEER_AR_TIMEOUT_S` (60) bounds a rank's wait for its partner. See [HIP_PEER_PREFILL.md](HIP_PEER_PREFILL.md) |
| `SAGUARO_DS4_PEER_VMM` | off (0) | `1` (CUDA builds): a tensor-parallel pair's peer buffers - the exact peer prompt all-reduce's receive rows and flags (`SAGUARO_DS4_HIP_PEER_AR`) and `SAGUARO_DS4_AR_P2P`'s - are VMM allocations (`cuMemCreate` + `cuMemSetAccess`) granted to the partner alone, instead of `cudaDeviceEnablePeerAccess`, which maps the partner's whole context through its BAR1 aperture and fails wherever the engine holds more than BAR1 on each GPU (RTX 4090 D 48 GB: a 32 GiB BAR1 against 45-48 GB of DeepSeek EXL3 a GPU, #1202). The same transport and the same sums (member 0's partial plus member 1's), so the same answers; nothing else of either GPU's memory is mapped for the other. On 2x RTX 4090 D (EXL3 2.9 bpw, `--tp 2`) the prompt-chunk all-reduce is several times faster and a long prompt is read faster, decode is the same, and almost none of BAR1 is in use. `init_peer_ar` needs about three chunk rows free when it runs (544 MiB at chunk 8192 with `auto`): a fresh pack at the default reserve can come out short and keep the host transport (the log's `peer prefill all-reduce unavailable` line), so give it `--reserve-mib` (1000 there). With the peer prompt all-reduce on, `SAGUARO_DS4_AR_P2P` leaves the unused chunk rows host-mapped. The driver entry points are looked up at run time (no libcuda link). HIP builds: unchanged |
| `SAGUARO_DS4_PEER_AR_PROBE_MS` | 3000 | `SAGUARO_DS4_HIP_PEER_AR=auto`: each pair's startup measurement budget in ms, from after its setup; a probe that does not finish in time keeps the host transport |
## DeepSeek: helper memory in the Monitor

With `SAGUARO_DS4_HELPER`, the Monitor shows the helper's allocated expert pool as **Helper experts**, separately
from the drafter, the primary expert pool and the driver's miscellaneous memory. A dedicated helper outside
`--gpus` has its own GPU row. The byte count is the actual allocated pool (including recent-expert slots),
not the configured memory limit; small helper working buffers remain in the driver's miscellaneous category.

The expert-placement bar describes **Primary cache and RAM backing** when the helper is active. Helper copies
are not added to those unique-expert counts: CPU backing remains available for fallback. The note reports the
profiled cached-expert count and helper selections per evaluated token, and identifies helper failure. The
primary-cache hit rate continues to exclude helper execution; no routing or cache policy changes.

## DeepSeek: the DSpark drafter's blocks on a group's members

The drafter's blocks run whole on the drafter's group's lead, and their VRAM experts come out of the lead's room. A
tensor-parallel group's members hold the same trunk slots, so every drafter byte on the lead leaves as many idle on
the other members. `SAGUARO_DS4_DRAFT_DEV` puts each block on a member of its own: its weights, ring and VRAM experts on
that GPU, out of that member's room (the 99% rule as before, the extra experts only while the member keeps the next
tightest member's room), so the tightest member has more left for the trunk. Each block's GPU projects the taps
itself; between two blocks on different GPUs their rows go through pinned host memory, as a layer split's groups
hand theirs. The load line names the blocks a GPU holds (`+ blocks 0`).

How many of a block's experts VRAM keeps: on one GPU, all of them as the room goes; on a group of several, once the
expert profile has seen the drafter, those that take 99% of the block's routes, and more only while its member keeps
the room of the group's next tightest member - the rest on the CPU lane. `SAGUARO_DS4_DRAFT_VRAM` sets it instead: each
block keeps up to that many, the profile's hottest, as the room goes; the rest on the CPU lane, so the trunk keeps the
room. A request's log then says how many of the drafter's picks took the CPU lane.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_DRAFT_DEV` | off (every block on the lead) | the member each DSpark block runs on: one number for every block, or one a block (`1,0,0`: block 0 on member 1, the others on the lead); 0 is the lead |
| `SAGUARO_DS4_DRAFT_VRAM` | off (placed as above) | the most VRAM experts each DSpark block keeps, its profile's hottest: one number for every block, or one a block (`96,48,32`); 0 .. a block's experts (128) |

`SAGUARO_DS4_MARKOV_Q8=1` keeps the drafter's markov head (its F16 bias over the vocabulary, about 66 MB, read in full by
every drafted token) as Q8_0 blocks instead, rounded from the pack as it loads (the pack is not changed): half the
bytes each step reads and half the VRAM. It applies on the drafter's lead and on a head group's members that split
the markov steps (`SAGUARO_DS4_MK_SPLIT`). This changes outputs of the drafter: the bias moves by the rounding, so some drafts
may change and fewer or more may be kept. Every draft is still verified, so the answer's tokens stay the model's own
choices. Opt-in until measured on GPUs.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_MARKOV_Q8` | off (0) | `1`: the DSpark markov head as Q8_0 blocks (half its bytes and memory; the drafts may change, the verified answers do not) |

`SAGUARO_DS4_DRAFT_GPU` instead names the GPU IDs printed at startup, including GPUs in different target TP groups.
For a target split over a two-card group and a third card, `2` puts every drafter block on GPU 2; `0,1,2` puts one
of three blocks on each GPU. Blocks still run whole and in order. Their dense weights, attention state and expert
storage belong to the chosen GPU; expert placement charges its target group, preserving the target's shared-slot
budget. The existing pinned-host handoff carries rows between blocks on different GPUs.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_DRAFT_GPU` | off (existing placement) | one selected GPU ID for all DSpark blocks, or one ID per block; cannot be combined with `SAGUARO_DS4_DRAFT_DEV` |

This is an opt-in placement experiment, not a speed recommendation. Moving blocks changes the target's available
expert-cache room and adds transfers at device boundaries; compare end-to-end throughput and draft acceptance.
It requires loaded DSpark blocks. An unknown/unselected ID, malformed list or wrong block count fails loading.

## RDNA4 EXL3 matrix prefill

For HIP gfx12 GPUs running EXL3 experts, these switches select the matrix
prefill path, opt-in on RDNA4 devices for now (`EXL3_WMMA_GFX12=1`), with 16-row tiles.
Use the exact `EXL3_*` names in the config's `env` or with setup's `--env`;
these kernel switches do not use the `SAGUARO_*` prefix.

| Setting | Default | What it does |
| --- | --- | --- |
| `EXL3_WMMA_GFX12` | off | `1`: allow RDNA4 matrix instructions; unset or `0`: portable grouped EXL3 prefill on gfx12 |
| `EXL3_WMMA_GFX950` | off | `1`: the EXL3 prompt path on CDNA 4 (gfx950, MI350X) matrix cores (MFMA); unset or `0`: the portable path on gfx950, as before. Its sums are grouped differently, so the answers can differ slightly |
| `EXL3_WMMA_ROWS` | `16` | `16` or `32`: routed rows processed per block |
| `EXL3_WMMA` | enabled where supported | `0`: disable matrix prefill, overriding the gfx12 setting; `1`: allow it |

Restart after changing these settings. Decode/verification kernels retain
their existing arithmetic, but prefill rounding can change subsequent routing
and answers. See [RDNA4 EXL3 guided setup](EXL3_RDNA4.md#guided-setup) for the
configuration example, verification, measured scope and rollback.

## DeepSeek: a helper GPU for the experts VRAM leaves over

A pack's routed experts that do not fit the layer GPUs' VRAM run on the CPU lane. A GPU that is not one of the
layer devices - an integrated one (Strix Halo's Radeon 8060S beside discrete cards) or a small extra card - can take
those instead: `SAGUARO_DS4_HELPER=<visible GPU>` with `SAGUARO_DS4_HELPER_GB=<GB>` gives it a pool of the most-routed
experts the layer GPUs do not hold (by the expert profile). Its picks run on its own stream from the window's plan
(decode and a DSpark verify window), the CPU lane's service thread adds the sums, and a failure or a 10 s silence hands
the picks back to the CPU lane. An expert is summed on the helper instead of the CPU lane, so its output can differ in
the last bits. The DeepSeek counterpart of GLM's `SAGUARO_GLM_EXPERT_HELPER` (#201). **Linux only (tested); Windows +
AMD untested** - there AMD's driver starts queued GPU work only when the host waits, so the helper is likely to
stay silent past the 10 s limit and hand its picks back to the CPU lane.

A tensor-parallel group's layers stay off the helper (their picks on the CPU lane), unless
`SAGUARO_DS4_TP_GGUF_UNEVEN=1`: then the helper takes them too, on the group's lead - its pool holds whole experts, the
lead's requests take them and each pick's sum joins the lead's CPU part once, before the group's all-reduce.
`SAGUARO_DS4_HELPER_CHECK` checks such a layer apart from a one-GPU layer of the same format.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_HELPER` | off | the helper's visible GPU index (outside `--gpus` unless shared mode is enabled); with `SAGUARO_DS4_HELPER_GB`. Linux only (tested); Windows + AMD untested |
| `SAGUARO_DS4_HELPER_GB` | - | its experts' pool, GB |
| `SAGUARO_DS4_WARM_CAP_GB` | - | required with the helper: the load's experts in host RAM, GB, beside the pool (an integrated GPU's pool is host RAM too); ignored under `SAGUARO_DS4_REQUIRE_ALL_RAM=1` (every expert in RAM) |
| `SAGUARO_DS4_HELPER_CHECK` | off | `1`: at load, two tokens per expert format through the helper against the CPU lane, and its grouped window path against its per-token one, bit for bit |

Uniform EXL3 layers can also use the helper, including layers sharded across a target TP group. Enable
`SAGUARO_DS4_HELPER_EXL3=1` explicitly; the helper stores complete experts and executes their contributions while
the CPU handles the remaining misses. Mixed-format EXL3 layers are not selected. EXL3 does not support nonzero `SAGUARO_DS4_HELPER_RECENT`;
its static helper pool remains available. CPU backing remains available
for fallback, and CPU versus GPU floating-point arithmetic can change model outputs.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_HELPER_EXL3` | off | `1`: allow uniform EXL3 experts in the helper pool |
| `SAGUARO_DS4_HELPER_SHARED` | off | `1`: let the helper also host DSpark blocks; currently requires EXL3, `--tp 2`, loaded DSpark blocks and zero target layers on that GPU |

With shared mode, select the helper in `--gpus`, place DSpark there with `SAGUARO_DS4_DRAFT_GPU`, and use
`SAGUARO_DS4_SPLIT` to keep target layers off it. The requested helper pool is reserved before drafter placement;
choose its budget to leave room for the drafter, context buffers, scratch and the normal VRAM reserve. Without
shared mode, the existing rule remains: the helper must be outside `--gpus`.

`SAGUARO_DS4_WARM_CAP_GB` remains required with either helper mode. It caps warm copies in mmap mode, not total
process RAM with `--mmap-experts off`. `SAGUARO_DS4_HELPER_CHECK=1` also verifies uploaded EXL3 bytes and retained
CPU fallback. The helper is disabled unless requested; no GPU ID, pool size, CPU thread count or cache policy
changes by default. See [EXL3 helper configuration and validation](EXL3-HELPER.md) for examples and limitations.

A prompt's experts that VRAM does not hold are read from the model's files as the prompt picks them (the flow), those
the helper's pool holds too. With `SAGUARO_DS4_FLOW_HELPER=1` an expert the pool holds is copied out of it instead - the
same bytes, so the same answers, the decode unchanged - and the disk reads only the rest.
`SAGUARO_DS4_FLOW_HELPER_CHECK=N` has the load's first N prompts compare every expert copied out of the pool with the
model's files (each read again, so those prompts are not timed); a difference fails the prompt.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_FLOW_HELPER` | off | `1`: a prompt's streamed experts the helper's pool holds copied out of it instead of read from the files (the same bytes) |
| `SAGUARO_DS4_FLOW_HELPER_CHECK` | 0 | N: the load's first N prompts compare every expert copied out of the pool with the model's files; a difference fails the prompt |
| `SAGUARO_DS4_HELPER_RECENT` | 0 (off) | N (up to 64): N slots a layer in the helper's pool (inside `SAGUARO_DS4_HELPER_GB`, carved first) for the CPU lane's experts the layer used lately - one used `SAGUARO_DS4_HELPER_RECENT_NEED` times in the layer's last `SAGUARO_DS4_HELPER_RECENT_WIN` decode steps is copied in, the least recently used goes; such an expert is summed on the helper, so the answers can differ in the last bits |
| `SAGUARO_DS4_HELPER_RECENT_NEED` | 2 | its uses in the window that bring an expert to a recent slot (1-64, at most `_WIN`) |
| `SAGUARO_DS4_HELPER_RECENT_WIN` | 8 | the decode steps a layer's uses are counted over (1-64) |
| `SAGUARO_DS4_HELPER_RECENT_FILLS` | 2 | new recent slots a layer a step at most (1-16) |

## DeepSeek: where the measured hipBLASLt picks are kept (AMD)

On AMD the engine measures hipBLASLt's kernels for each prompt GEMM shape at its first use on a GPU and keeps the
picks in `<pack>/lt-picks.txt`, so later starts reuse them. A pack whose files must not change (one shared between
installs, or checked by hash before each start) can keep them elsewhere.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_LT_STORE` | `<pack>/lt-picks.txt` | the picks in this file instead; empty: none kept, each start measures its own |

## EXL3: optional scalar prompt tiles on RDNA4

For uniform 3/4-bit mul1 EXL3 experts on gfx12, larger scalar tiles can share a decoded weight across more routed
rows. This is opt-in and hardware/workload dependent: a larger tile uses more registers and shared memory, and can
run fewer blocks at once. Matrix kernels retain priority; mixed layouts, other formats and other GPU architectures
keep their existing paths. The option changes neither expert selection nor weights and preserves each output's
DOT2 arithmetic order. Decode/verification-window kernels are unchanged.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_EXL3_HIP_SCALAR_ROWS` | `0` (original 8) | `8`, `12`, `16`, `24`, or `auto`; invalid values retain the original path. `auto` chooses one tile per dispatched expert batch from its maximum routed-row count, without extra GPU readback |
| `SAGUARO_EXL3_HIP_SCALAR_GU_MIN_ROWS` | `48` | with `auto`: below this many maximum rows, gate/up uses original 8; otherwise 12 |
| `SAGUARO_EXL3_HIP_SCALAR_DOWN_MIN_ROWS` | `128` | with `auto`: below this many maximum rows, down uses 12; otherwise 24 |

The cutoffs are nonnegative integers (`0` always selects the larger tile); invalid or overflowing values use their
documented defaults. They are starting points from a small R9700 study, not tuning recommendations for every card.
Serving configs use `SAGUARO_*`; native launches also accept the unprefixed `EXL3_*` names. See
[EXL3_HIP_SCALAR_ROWS.md](EXL3_HIP_SCALAR_ROWS.md) for the measured scope and reproducer.

## DeepSeek: packed EXL3 tensor-parallel cache transfers

`SAGUARO_DS4_EXL3_PACKED_HOST=1` stores resident EXL3 host experts as GPU-ready member blobs;
the CPU reads views of those blobs while retaining the original split-K reduction
order. This layout requires a two-member tensor-parallel group, one
host NUMA part, uniform integer-bit expert layouts and aligned FFN partitions.
The additional host storage is checked against the available RAM budget.

With that layout enabled, `SAGUARO_DS4_EXL3_DIRECT_SWAPS=1` enables a cache replacement path.
It copies the GPU-ready member blobs directly between their host and VRAM slots,
avoiding host reassembly and splitting, and queues both members before waiting.
The existing GPU-turn copy guards and cache publication rules still apply.

Both options default to `0`; unsupported layouts use the original path. They change
transfer scheduling, not expert selection or compute kernels. Different cache
completion timing can still change CPU/GPU execution placement and model numerics.
Use `SAGUARO_DS4_CHECK_SWAPS=1` for byte checks against the model files during validation;
leave those checks off for timing measurements.

## DeepSeek: the starting expert profile

The engine keeps how often each expert was routed in `<pack>/expert-profile.bin`: at a start the most-routed experts
go into VRAM and are read ahead into RAM first, and the counts grow with every answer (saved after each one). A new
pack has no counts yet, so the setup copies `data/expert-profile-ds4.bin` into it - DeepSeek's routing over a mix of
chat, code, multilingual text, reasoning and tool calls (`tools/ds4/profile.py`). Its counts weigh as much as about
2,000 tokens of answers, so what your PC routes soon outweighs them. A pack that already has a profile keeps its own;
an `--expert-profile` in the config's `args` (a file, or `none`) is used instead. A pack with no profile yet (set up by
hand, or mounted read-only so setup could not copy one in) starts from the shipped one too: the engine finds it beside
its own folder (`data/` next to `build-*/`) and writes what it learns to the pack's file if it can. The load's
`ds4: expert profile ...` line says which file was read; a missing or wrong-sized one is said there too. On three
RX 7900 XTX (layer split, 64K) the shipped profile against none: 38.3 against 35.7 tok/s served (4 starts each), 60 against
52 on a 1,024-token prompt's first 512 tokens.

## DeepSeek: tools for a pack, a build and the drafter

`saguaro-ds4` runs these only when asked; serving is the same without them.

| Argument | What it does |
| --- | --- |
| `--pack-info` (with `--pack <dir>`) | describes the pack without a GPU and without reading its weights: the routed experts' types layer by layer (gate and up / down) with an expert's and a token's bytes, where each part goes (the GPUs, pinned RAM, the files), how much of the expert profile's routing the most-routed experts take (50 / 80 / 90 / 95 / 99%: how many, how many GB - what VRAM and RAM must hold), the drafter's and the Engram's metadata, tensors of a type no kernel takes, and every file `model_dir` points at (there, and as long as its tensors need). A pack whose weights were moved or cleaned up still reads perfectly and only fails at the load: it is called a `DEAD PACK` here. Suspicious metadata is warned about, e.g. `dspark_block_size` 0 beside the drafter's tensors (the drafter is then not loaded), or an expert profile of another size (ignored at the load). Exit code 0: it can load; 1: not a pack; 2: it cannot load. `--expert-profile FILE` reads that profile instead of the pack's |
| `--version` | the release (the `VERSION` file's) and the commit the binary was built from, e.g. `saguaro-ds4 1.1.35 (build 193b851c0d2e)`; `--verbose` puts the same as a `saguaro saguaro ds4: build ...` line at the top of the engine log. The commit is git's at each build (`-dirty`: built with changes not committed); a source folder without git takes a `BUILD_ID` file's first line, and `cmake -DMAYA_BUILD_ID=...` sets it outright |
| `--profile-run FILE` | an expert profile from a corpus: each line of `FILE` a run of token ids (`0,128803,...`, BOS and text, as `--ppl` takes them: `tools/ds4/tok.py --text` gives a text's ids, the BOS id `0` goes first) read from a fresh state; the routing is counted and saved as it goes (every 10 lines or minute, and at the end) to `--profile-out` (default `FILE.profile.bin`): that run's counts alone. The pack's profile places the experts and is not written; the drafter is not loaded unless `--dspark` says so; every layer routes every token, the prompt skip off (`SAGUARO_DS4_PROMPT_SKIP` set keeps yours). `python tools/ds4/profile.py make --pack <pack> --out my-profile.bin RUN.profile.bin ...` turns such files into a starting profile (each run weighing the same), `profile.py compare` says how much two agree |
| `--profile-readonly` | the expert profile (the pack's, or `--expert-profile`'s) places the experts but is never written back: a test run with another layout, other settings or odd prompts leaves the pack's counts as they were |
| `--profile-out FILE` | any run: what this run routed alone (the counts read at the start taken off) also goes to `FILE`, whenever the profile is saved (after each answer, at the end) - e.g. `--serve --profile-readonly --profile-out mine.bin` collects a session's routing without touching the pack's |
| `--spec-eval FILE` (`--n N`, 256) | the DSpark drafter's acceptance: each line of `FILE` a prompt's ids (as `--profile-run`'s), read from a fresh state, then N tokens written after it (greedy; `--temperature` / `--seed` to sample) with every draft verified - no confidence floor or cut, no prompt lookup. Per prompt and in all: tokens a round, drafts kept, per draft position and by the drafter's confidence (tenths), the drafter's and the verify's time a round. The tokens are the model's own as always; only which drafts are verified differs from serving |
| `SAGUARO_DS4_ROUND_LOG=<file>` | (environment) a line a decoding round that drafted, appended: the tag (`ids`, `p<n>` for a `--spec-eval` prompt, `r<n>` / `rid<n>` for a server's request), the position, the source (`dspark` or `lookup`), the drafts made, verified and kept, and the drafter's confidences - acceptance under any confidence floor can be worked out afterwards. One conversation's rounds (not a `--parallel` step of several); off: nothing written, serving unchanged |
| `--sampler-test N` (with `--ids`) | whether speculative sampling gives the model's own draws: after the prompt and its greedy next token, the token after that is drawn 20 N times from the model's own row and N times through a drafted round (the drafts drawn from the drafter's distribution, `SAGUARO_DS4_DSPARK_SAMPLE=1` unless set; `SAGUARO_DS4_DSPARK_SAMPLE=0`: its argmax), the state taken back to the prompt each time. A chi-square test compares the two for four sampling chains (the last with penalties, whose drafts are the argmax); p under 0.001 is a `MISMATCH` (exit 1), and the plain draws' two halves give the same test's reference. Use a prompt whose next words are open (a story's middle, not a fact); N 1000 takes a few minutes |

## DeepSeek: loading the experts

The engine reads the pack's expert regions into VRAM and RAM at start: 15,744 experts, 73 GB into VRAM and 147 GB
into RAM here. The load is disk-bound, and the pack's files are read one after another, so a single file's regions
are read in sequence. Three settings change how it reads them: the first is on, the other two keep today's behaviour
by default.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_LOAD_DROP_CACHE` | on | drop each region's pages from the file cache once its bytes are copied; `0` keeps them |
| `SAGUARO_DS4_LOAD_THREADS` | 12 | the threads that read the experts' regions (an EXL3 or other region pack; a GGUF pack's copies keep their own count): more threads load faster on a machine with the cores |
| `SAGUARO_DS4_LOAD_INTERLEAVE` | on (1) | the files round-robin - the first expert of each file, then the second, ... - so the threads read several files at once (a pack split over two drives streams both; the same bytes; a Gorgon Halo's EXL3 2.9 load 109 -> 75 s); `0`: file by file, as before v1.1.55 |
| `SAGUARO_DS4_INPLACE_TRIM_GB` | 6 on Windows, 0 elsewhere | the in-place experts' pages the working set may hold above the load's own: over it a trimmer demotes the oldest noted ranges to the standby list (`VirtualUnlock`), where they count as available and soft-fault back unchanged; `0` disables the trimmer |
| `SAGUARO_DS4_INPLACE_TRIM_MS` | 250 | the trimmer's pass interval, in milliseconds (minimum 50) |

### The pages are dropped as the bytes are copied

A buffered read leaves the expert's bytes in the file cache as well as in VRAM or RAM - the same 223 GB twice, on
a machine with 251 GB. Past the first ~77 GB every new page is then allocated by reclaiming in the thread that
copies: 0.79-0.91 GB/s measured, with 124-140 GB of page cache, memory PSI full at 69.7% and `pgsteal_direct`
growing at the very rate of the copy. The load now calls `posix_fadvise(DONTNEED)` on each expert's region once its
bytes are copied (`copy_experts` for a GGUF's experts into RAM, `load_experts` for an EXL3 pack's): the page cache
stays at a few MB and the copy runs at the disk's speed. In place, where the CPU lane's experts *are* the file cache,
only the VRAM experts' pages are dropped, as they already were.

The drop is not free: walking 203 GB of pages costs about 20 us a MB, 4 s in all - and on a pack whose RAM tier
leaves the cache room, the reclaim that the drop saves costs less than that. It is on by default because the pack
that does not fit pays minutes, not seconds, and `SAGUARO_DS4_LOAD_DROP_CACHE=0` is the better setting where the drop
costs more than it saves.

### Windows: the in-place experts and the working set

On Linux the in-place experts' pages live in the page cache, which counts as available memory: a decode that reads
them grows nothing that matters. On Windows the same pages, faulted by the CPU lane's computes and the lookahead's
prefetches, sit in *this process's working set* and count as in use until trimmed - a 32k prompt plus a 2k decode on
a warm-capped pack added 18.6 GB that way (private bytes flat, so no allocation leak: mapped file pages). The
`SAGUARO_DS4_INPLACE_TRIM_GB` trimmer notes each in-place range the lanes touch and, past the ceiling, demotes the
oldest of them with `VirtualUnlock`: a clean file page moves to the standby list, where it counts as available and
soft-faults back unchanged, so this costs neither I/O nor the bytes. `os::advise(!need)`'s Windows branch demotes
through the view `map_ro` registered for the fd, which makes the promotion- and swap-time releases real there too.

Measured cold (the container stopped, `echo 3 > /proc/sys/vm/drop_caches`, then started; the engine's own
`ds4: loaded in` line):

UD-Q4_K_XL, GGUF, 11 files over two NVMe drives (65 GB of experts into VRAM, 223 GB copied into RAM):

- before: 0.79-0.91 GB/s, page cache 124-140 GB, ~6 min to `/health` 200
- after: 5.6-6.0 GB/s, page cache 4 MB, **56.7-58.6 s** to `/health` 200

EXL3 2.9bpw, 203 GB (14.7k experts into 146.7 GB of RAM, `--mmap-experts off`):

- today (12 threads, file by file, no drop): 41.4 and 42.1 s, page cache peaking at 140-143 GB
- pages dropped (12 threads, file by file): 45.2 and 48.5 s, page cache 11 GB
- pages dropped, 24 threads, interleaved: 27.1 and 27.0 s, page cache 12 GB, 11.4 GB/s

The second line is the cost above: the RAM tier leaves the cache room, so the drop alone is a little slower. What
takes 203 GB to 27 s is the order and the threads.

### If the load stalls part-way: huge pages

The RAM tier is allocated with `MADV_HUGEPAGE`. On a machine where the 2 MB blocks run out (here: at 190 GB of the
223), every further 2 MB fault does a synchronous direct compaction, and when that keeps failing the fault stalls
and retries: 77 MB/s measured, `/proc/buddyinfo` with no order-9 blocks left, `compact_stall` 108 a second and
`compact_success` 0. `echo defer > /sys/kernel/mm/transparent_hugepage/defrag` makes a fault that cannot have a
huge page fall back to 4 KB at once and leaves `kcompactd` to refill in the background: 77 MB/s -> 760 MB/s, and
no stalls. That is the machine's setting, not the engine's - a `tmpfiles.d` line keeps it:

    w /sys/kernel/mm/transparent_hugepage/defrag - - - - defer

### DeepSeek expert-copy I/O

These options apply only to GGUF CPU experts selected for copying into anonymous RAM
(`--mmap-experts off` or an explicit copy budget). They do not change routing, tensor bytes, Engram reads,
CPU/GPU placement, or inference arithmetic. Both default to `0`; the normal buffered read path remains the default. The release of the source pages runs by
default anyway through `SAGUARO_DS4_LOAD_DROP_CACHE` (above), with this boundary-page rule. `SAGUARO_DS4_COPY_DIRECT` is Linux-only.

| Environment variable | Default | Effect |
|---|---|---|
| `SAGUARO_DS4_COPY_DROP_CACHE` | `0` (the release is on through `SAGUARO_DS4_LOAD_DROP_CACHE`) | `1`: after all three matrices and both NUMA parts of an expert have copied successfully, release whole source pages. Linux uses `POSIX_FADV_DONTNEED`; Windows uses `VirtualUnlock` to remove them from this process's working set while preserving their file-backed contents for a later fault. Partial boundary pages are retained. Global eviction remains advisory, and pages shared with another process can remain cached. |
| `SAGUARO_DS4_COPY_DIRECT` | `0` | `1`: copy expert data through the existing Linux direct-I/O descriptor and a reusable per-worker 4 KiB-aligned staging buffer. The exact bytes are then copied to the NUMA destination. Unsupported or failed direct reads fall back to buffered reads; startup reports direct and fallback byte counts. |

Put the variables in a model config's `env`, for example:

```json
{"SAGUARO_DS4_COPY_DROP_CACHE": "1", "SAGUARO_DS4_COPY_DIRECT": "0"}
```

For direct reads instead, use `SAGUARO_DS4_COPY_DROP_CACHE=0`, `SAGUARO_DS4_COPY_DIRECT=1`. They can also be combined so that
buffered fallbacks receive release hints. A hint may affect another process reading the same expert file, so use
it when startup cache pressure matters more than retaining that file's cache. Other tensor ranges are not explicitly
advised; OS eviction remains advisory and is page/folio-granular. Windows ignores `SAGUARO_DS4_COPY_DIRECT`, but honors the
source-page release through `VirtualUnlock`. Direct reads are not necessarily faster than buffered reads with
source-page release.

The controls do not clear global caches, compact memory, change ZFS limits, lock CPU expert RAM, or guarantee zero
swap. They also do not eliminate page cache created by other startup readers. Check the existing Engram residency
and strict-expert RAM settings separately.

CPU-only checks: `python tools/test_ds4_copy_cache.py`. On filesystems that refuse direct I/O the test still checks
buffered fallback; its output says whether direct reads were exercised. `DS4_TEST_FILE_DIR=/path/on/nvme` selects a
filesystem for the fixture. Cache residency is diagnostic because DONTNEED does not promise immediate eviction.

## DeepSeek: the experts' RAM copies on 2 MB huge pages

The copies of the CPU lane's experts in RAM (`--mmap-experts auto` when they all fit, or `off`) are ordinary memory
with transparent huge pages. Pinned for the GPUs (on by default with several GPUs and chunked prompts,
`SAGUARO_DS4_COPY_PIN`), such memory is registered in 4 KB pages, so a prompt's DMA from it goes through 512 times as many
translations. Where the admin reserves the kernel's pool of explicit 2 MB pages and it holds every copy, the copies
are taken from it instead (`MAP_HUGETLB`), and the pin keeps 2 MB pages. The pool is not counted in MemAvailable: the
RAM the copies may take adds its free pages. Without a reserved pool nothing changes.

The pool is reserved once a boot, in 2 MB pages: the copies' size (the load's `copied into RAM (N GB ...)` line)
divided by 2 MiB, plus a little for rounding (each layer's NUMA part rounds up to a whole page) - 150 GB of copies:

    sudo sysctl vm.nr_hugepages=72000

A line in `/etc/sysctl.d/` keeps it (`vm.nr_hugepages = 72000`). Pages reserved this way are out of every other
program's reach, whether the engine runs or not; reserve them early after a boot, before the RAM fragments (`grep Huge
/proc/meminfo` shows how many the kernel found). The pool is split evenly over the NUMA nodes, and each node's copies
are taken from its own node first.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_COPY_HUGETLB` | on when the reserved pool holds every copy | `0`: the ordinary arena; `1`: from the pool as far as it goes, the rest ordinary (a line says when it ran out) |
| `SAGUARO_DS4_NO_HUGEPAGES` (or `SAGUARO_NO_LARGEPAGES`) | off | `1`: the copies' ordinary arena (and the engine's other anonymous buffers) without `MADV_HUGEPAGE`. With transparent huge pages' defrag on `madvise` and the RAM full of page cache, each fault of such a range compacts memory first - Strata's DeepSeek engine saw a 102 GB copy fall to 54 MB/s (kcompactd at 100%) |
| `SAGUARO_DS4_COPY_THP` | `1` | the CPU-lane copies' THP advice only: `0` none (huge pages where the kernel has them free, no compaction at each fault), `-1` `MADV_NOHUGEPAGE`; the same bits either way |
| `SAGUARO_DS4_COPY_PIN_RO` | off | `1`: the copies pinned read-only (`cudaHostRegisterReadOnly`; the GPUs only read them), where every GPU takes it - a GeForce does not, and the log says so |

## DeepSeek: integrated GPUs

An integrated GPU's memory is the PC's RAM. `--mmap-experts auto` no longer copies the CPU lane's experts into RAM
beside one: the GPU's own allocations (the experts it holds, and what it allocates later) come out of the same RAM,
and every copy beside them leaves the machine too little of it. The experts stay in the files; the log says so where
they would have fit. This is for integrated NVIDIA GPUs; an AMD APU (Strix Halo), whose GPU memory is mostly a BIOS
carve-out apart from the RAM the OS sees, copies them as before.

On Linux with an integrated NVIDIA GPU (a DGX Spark's GB10), the driver's free memory counts only MemFree, while the
model's files just read sit in the page cache the kernel can give back; `SAGUARO_DS4_UMA_FREE=1` places the experts (and
sizes the other GPU budgets) by MemAvailable less a headroom instead, so more of them are in GPU memory. It is opt-in
until it is measured.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_COPY_ALL` | none beside an integrated GPU | `1`: `--mmap-experts auto` copies them when they fit, as on a discrete GPU; `0`: auto never copies (on any GPU) |
| `SAGUARO_DS4_COPY_PART` | off | `1`: `--mmap-experts auto` when not every CPU-lane expert fits copies the most-routed part (sized as `--mmap-experts off` sizes it) when the RAM the process can get holds at least `SAGUARO_DS4_COPY_PART_MIN` of their bytes - the rest read in place - and the prompt path DMAs the copies from where they lie unless `SAGUARO_DS4_FLOW_DIRECT=0`. The same expert bytes either way, so the answers do not move. Not beside an integrated GPU, nor with `SAGUARO_DS4_COPY_ALL=0`. (Project Maya's PR 1649, ported; opt-in until measured on ours - a small part cost decode on 32 / 64 GB of RAM there) |
| `SAGUARO_DS4_COPY_PART_MIN` | `0.80` | with `SAGUARO_DS4_COPY_PART=1`: the share of the CPU lane's expert bytes the RAM must hold for the part copy; above `1`: never a part, all or none as before. On 128 GB beside one R9700 (111 of 117 GB copied) every turn's first token came 7-20 % sooner with the same decode (Project Maya #1075) |
| `SAGUARO_DS4_UMA_FREE` | off | `1`: an integrated NVIDIA GPU on Linux places by MemAvailable less `SAGUARO_DS4_UMA_HEADROOM_GIB` when that is larger than the driver's free memory |
| `SAGUARO_DS4_UMA_HEADROOM_GIB` | 6 | with `SAGUARO_DS4_UMA_FREE=1`: the RAM left to the rest of the system (GiB) |

## DeepSeek: the per-architecture defaults tables

`saguaro-ds4` applies a per-architecture table of exact speed switches at start - the shape of Qwen4's `SAGUARO_SM75_STACK` /
`SAGUARO_SM61_DEFAULTS` tables (`src/ds4/ds4_arch_defaults.cpp`, PLAN-ds4-arch-tables.md): one table per architecture the engine
owns a box of - sm_61 (Tesla P40), sm_75 (Tesla T4, the EP box) and gfx12 (RDNA4, the RX 9070 XT) - applied only when every
visible device has that one architecture (a mixed box keeps the old defaults), before the model's load reads any switch. A
switch the user set (to anything, `0` included) always wins; a member drops with `NAME=0`; the start-up line names what was set.
A switch joins a table only when it is measured exact (the same greedy tokens as the default's) AND faster on that architecture
- Qwen4's admission rule. The tables are empty today: every DS4 candidate in the tree is either already the shipped default (the
indexer's int8 TC on gfx11, `SAGUARO_DS4_ATTN_V7` on 7.x, `SAGUARO_DS4_ATTN_WMMA` on gfx11 / gfx12), documented answer-changing
in the last bits (the int8-TC indexer family, `SAGUARO_DS4_ATTN_V7_T4`), or byte-identical by its load-time check but unmeasured
for speed per arch (the `SAGUARO_DS4_ROUTE_FUSE` launch-fusion family) - the per-arch members are the manager's per-arch card
loads' result. While a table is empty its off-switch changes nothing either way.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_SM61_DEFAULTS` | on | `0`: turn the sm_61 (Tesla P40) switch table off. The table is empty today (the candidates and their classes are in the source's row comments); a per-arch card load fills it and the start-up line names what was set |
| `SAGUARO_DS4_SM75_DEFAULTS` | on | `0`: turn the sm_75 (Tesla T4, the EP box) switch table off. Empty today; the EP box's tuned set is the card measurement's result |
| `SAGUARO_DS4_GFX12_DEFAULTS` | on | `0`: turn the gfx12 (RDNA4, RX 9070 XT) switch table off. Empty today; `SAGUARO_DS4_INDEX_TC_GFX12` (opt-in today, not byte-identical) is the row's candidate |

## DeepSeek: Engram prompt read-ahead

On one GPU with a nonzero `SAGUARO_DS4_ENGRAM_CACHE_MB`, `SAGUARO_DS4_ENGRAM_PREFETCH=1` reads a prompt's Engram rows into the ordinary
row cache before the consuming layers ask for them. Sorted canonical rows are read in zones, duplicate destinations are
filled from the canonical row, and a consumer waits for its own unit rather than racing the prefetcher. This changes I/O
scheduling only: the row payload presented to the model is the same, and decode does not use the prefetcher.

The automatic policy uses 75% of the row-cache budget for its live-set estimate. It reads the whole prompt when that fits.
On chunk-major runs it otherwise picks the largest compute-chunk window whose current-plus-previous live set fits;
layer-major retains completed layers in the shared cache, so its automatic policy is whole-prompt-or-ordinary instead of
using that two-window estimate. Sparse YOCO unit lists also use the ordinary path because their chunk-index gaps cannot
receive consumption credits. Scratch space, the hash index, reader buffers, and the model itself still need RAM beyond
the row payload, so a large cache is not a promise that any particular full-context prompt fits. If even one look-ahead
unit cannot fit the estimate, the ordinary read path is used instead.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_ENGRAM_PREFETCH` | `0` | `1`: enable one-GPU prompt read-ahead; `0`: the existing prompt/decode behavior |
| `SAGUARO_DS4_ENGRAM_PREFETCH_CHUNKS` | `-1` | `-1`: automatic cache-budgeted whole/bounded planning; `0`: explicit whole-prompt look-ahead, allowed up to actual row capacity; a positive value fixes look-ahead to that many compute chunks |
| `SAGUARO_DS4_EG_RANDOM` | off (0) | Linux: `1` turns the kernel's readahead off on the Engram reader's files (its rows are small reads at hashed offsets, so a readahead window is mostly bytes no one asked for, which can push the CPU lane's experts out of the page cache on a PC short of RAM). Off by default: where the page cache has room it made prompts a few percent slower |
| `SAGUARO_DS4_EG_ZONE_KB` | `0` | maximum read-zone span in KiB (capped at 64 MiB); `0`: ordinary row reads. `4096` was validated on Windows with an NVMe Engram file; other storage may prefer another value |

`SAGUARO_DS4_EG_SORT_MODE=std` forces the portable sort, and `SAGUARO_DS4_EG_DEDUP=0` disables post-sort deduplication; both exist as
fallbacks and A/B controls. By default radix32 is used only after every row proves its 32-bit row-ID/byte-offset mapping;
otherwise radix64 or `std::sort` is used. `SAGUARO_DS4_EG_PROFILE=1` logs planning and read/cache timings. Cancellation wakes the
prefetch condition variable, and an active batch finishes before its worker can exit. While prefetch is active, `STAT`
reports `eg_prefetch_rows`, `eg_prefetch_hits`, `eg_prefetch_reads`, `eg_prefetch_io_ms`, and `eg_prefetch_wait_ms`;
these are separate from the consumer's lookup/on-demand-read counters, so prefetched physical reads are not mislabeled
as consumer cache hits.

## DeepSeek: conversations kept (an agent's parent and workers on one model)

The engine holds one conversation: a prompt that continues it reuses its state, anything else starts over. An agent
whose parent and workers interleave - and whose prompts alternate between ~70k and ~185k tokens - then reads the
whole prompt again on every switch (257 of 632 requests in one log read from token 0; the 142 of them longer than 30k
tokens read at ~930 tok/s: a 70k-token prompt takes ~75 s, a 185k one ~200 s). With this on, the conversation in the
model is set aside when another one takes its place - its whole state: the position, every layer's 128-token window
ring, the compressors' partial groups and the four KV sources' compressed KV and index keys up to it - and a request
that continues a kept conversation takes it back, reading only its new tokens (a 12k-token conversation back in ~0.1 s
instead of ~12 s). A conversation with pictures is kept too: it holds each picture's place and fingerprint (not
the pixels), and comes back only for a prompt with the same pictures at the same places. On by default since 1.2.5;
`SAGUARO_DS4_SLOT_KEEP=0` turns it off and every prompt that does not continue the conversation in the model reads it
from token 0, as the engine always did.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_SLOT_KEEP` | on | keep the conversation when another one takes the model, and across runs in the folder; `0`: every prompt that does not continue the conversation in the model reads it from token 0, as before |
| `SAGUARO_DS4_KEEP_THINKING` | off | `1`: an earlier turn's reasoning (`reasoning_content`) stays in the prompt, where DeepSeek's own serving drops it at the next user turn. A tool-less chat needs this as well as `SAGUARO_DS4_SLOT_KEEP`: with thinking dropped, every turn renders a history that differs at each assistant turn, so its next turn continues no state at all (a Strix Halo, Ryzen AI Max: a 4,215-token follow-up behind a 4,197-token state read in 19.3 s; with both on, it reused 4,197 of 4,215 and read in 2.7 s). Requests that carry tools keep their thinking already (`serve/ds41_encoding.py`), so agent traffic is unchanged. The prompts are longer by the reasoning they carry - paid once as reuse, not as a read |
| `SAGUARO_DS4_SLOT_CAP` | 4 | the conversations kept in RAM (one is tens to hundreds of MB, the context's compressed KV being the most); past it the least recently used is written to the folder - RAM first, the folder past the cap - and read back from there (reading a 185k-token state off an NVMe: ~0.5 s, against ~200 s of re-reading); `0` = no conversations kept |
| `SAGUARO_DS4_SLOT_RAM_GB` | 0 | optional steady-state RAM byte budget for parked conversations (GB): the incoming state is serialized before eviction, so its allocation can temporarily exceed the cap, then the least recently used spills to the folder; one RAM conversation is kept even when it alone is over the cap; `0` = count-limited only; invalid/non-finite/negative values fall back to `0` with a diagnostic |
| `SAGUARO_DS4_SLOT_GB` | auto | the folder's conversations' total size (`auto`: the folder's use plus the free space less the 16 GB floor; a number of GB still caps, `0` is off), over their `.bin` files: at start, and after every conversation written to it, the least recently used in the folder is removed while they are over it - never the one just written, so a conversation bigger than the cap stays |
| `SAGUARO_DS4_SLOT_DIR` | `<pack>/slots` | the folder: a conversation is a `.bin` (its state) and a `.meta` (this model's identity, its tokens and its size), both written under a temporary name first. The DeepSeek setup names the model's `var/slots` in the config, so a repack does not drop what earlier runs kept |
| `SAGUARO_DS4_SLOT_MIN` | 1024 | the shortest conversation set aside (tokens): a shorter one is read again in about the time its slot would take |
| `SAGUARO_DS4_SLOT_DAYS` | 7 | a slot not used for this many days is removed at start; so is any file not this model's, another engine's, or incomplete. The engine's end (QUIT or the end of its input) writes the conversations in RAM to the folder, so a restart reads on from them (the server gives it `SAGUARO_ENGINE_QUIT_S`, 50 s, to do so) |
| `SAGUARO_DS4_SLOT_BG` | on | `1` (the default): the folder write of the conversation that leaves RAM goes to a background writer (`include/saguaro/program/bg_writer.hpp`) instead of the serve thread - the request that pushed it past the cap does not wait for the write; the slot keeps its RAM copy (counted in RAM and in `SAGUARO_DS4_SLOT_RAM_GB`) until the write's result is drained at the top of the next request and after each save, a slot whose write is in flight is never resubmitted, and a take or a drop claims the write first so a conversation taken back is never written; the engine's end flushes within `SAGUARO_ENGINE_QUIT_S` minus 5 s (at most 600 s), past which the queued writes are given up on; `0`: the write happens on the serve thread, as before |

The client sends each assistant turn's `reasoning_content` back with the turn, as it got it: from `content` alone the
prompt differs from the state and nothing is reused - no error and no log line.

The engine's log says what happened (`ds4 slots: saved/took back/wrote ...`; the server shows those lines as
`[saguaro] sessions: ...`). A slot's identity is the engine's version, the model's geometry and files and whether the
DSpark blocks are loaded, so a slot from another model, another pack or an engine that changed the state's layout is
refused rather than read.

## DeepSeek: restore points inside a prompt (opt-in until measured)

The engine can take a conversation back to three places: the end of its last prompt, the position before it, and the
anchor where its run of continued prompts began. A prompt that leaves the conversation before those - the last user
message edited, a new question after the same long document, an agent framework that renders its history again, another
agent behind the same system prompt - was read again from token 0 (or, with `SAGUARO_DS4_SLOT_KEEP`, from one of a kept
conversation's same three places). Now (`SAGUARO_DS4_RESTORE_POINTS`, 4 by default) the server asks the engine (`marks=` and `shared=` on its GEN line) to
keep the state at three more places of each prompt it reads:

- the start of the last user turn (a tool result's turn too): an edited or retried last message reads only itself;
- 512 tokens before the prompt's end, when the last turn is longer than that: a new question after the same document,
  in the same message, reads those 512 tokens and itself. The read stops there, so those tokens are a run of their own;
  where most experts are not in VRAM that short run costs nearly a whole pass over them, on the CPU lane or lent to the
  GPU's prompt path, and on a layer split whose experts stream it is one more pass of them through every GPU, one
  after another (#668: a ~20K-token prompt read ~13% slower on one GPU with 91% of the experts on the CPU lane; one
  V100 with 12% of the experts in VRAM: ~11%; a 4-GPU split: ~2.3 s more on every prompt). The engine measures it on
  the reads that keep the point - that run's wall time a token against the rest of the read's - and leaves the point
  out while it costs more than reading those tokens again (over twice the time a token); one read in 32 still keeps
  it, to measure again;
- the end of the system prompt and its tools (the first user turn), given up last: another conversation behind the same
  start reads only its own part.

None under 1,024 tokens, and none for a prompt with pictures. The read keeps the state at each point - the window rings
and the compressors' partial groups, a few MB in RAM (V4.1: its 43 layers' 128-row rings; the engine's log gives the
size at the first one) - and a later prompt that leaves this one past a point reads on from there, from exactly that
state. Where the points lie near the prompt's end (the tail point, and the last user turn's start when that turn is
short), the read takes them on the way: one run of chunks, its layers keeping the state before each point as they pass
it (`SAGUARO_DS4_MARKS_INSIDE`). Before, the read stopped at each and read the stretch after it as a prompt of its own -
and with experts on the CPU lane each run of chunks streams them all once, a few seconds on GPUs that cannot hold them,
so an agent's turn of 1,000 tokens took two of those. Elsewhere it still stops at the point: with the prompt skip
(`SAGUARO_DS4_PROMPT_SKIP`) the one run would put the rows between a far point and the prompt's end through layers 20-39,
which the stretch read alone skips (one read through a point does so only while that costs at most a chunk's rows).
A read from token 0 also stops at the end of the system prompt and its tools, whose state is kept apart for new
conversations (below). A tail point taken on the way costs no stop, so the tail point's measured cost (above) counts
only the reads that stop at it. Each piece read alone, layers 20-39 also run on up to ~2,700 tokens before its point, which a read without the point
would have skipped, and the pieces' chunks end at the point, so that first read's answer can differ from a read without
points the way another `--prefill-chunk` can. `saguaro-ds4 --marks-check --ids ...` compares the two reads: with the skip
off the same logits bit for bit, and from each point the same state. Each conversation `--parallel` holds has its own points, and a kept conversation keeps them and
is taken back at them too. An RTX 3090 + eight RTX 5060 Ti, EXL3 3.5 bpw, an 18K-token chat: its last message edited, the
first token after 15.0 s without the points (every token read again), 0.2 s with them (18,041 tokens kept, 14 read);
the first read of the chat 16.7 -> 17.7 s.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_RESTORE_POINTS` | 4 | `N` (1-16): the server asks for the points, and the engine keeps up to N a conversation besides its three - the least recently used gives way, the shared start last - in RAM, in every conversation it holds and in every kept conversation's slot; `0`: no GEN line carries them, the engine as before |
| `SAGUARO_DS4_RESTORE_TAIL` | 512 | how many tokens before the prompt's end the tail point sits; `0`: no tail point |
| `SAGUARO_DS4_RESTORE_TAIL_AUTO` | 1 | the engine leaves the tail point out where it measured its cost higher than reading its tokens again (above); `0`: kept on every read, as before |
| `SAGUARO_DS4_MARKS_INSIDE` | on (1) | `0`: the read stops at every point, as before |
| `SAGUARO_DS4_RESTORE_TURNS` | 6 | the server (DeepSeek): up to N earlier turn starts besides the last one are asked for as restore points too, spread over the conversation on a fixed grid (a compaction or chain summary that keeps the history up to one of them then reads only what follows it); `0`: the last user turn only, as before |

### New conversations behind the same system prompt and tools

The point at the end of the system prompt and its tools also serves conversations that start later: when a prompt read
from token 0 reaches it, the engine keeps a copy of the state there apart from the conversation (its compressed KV,
rings and partial groups, in RAM). A new conversation that starts with the same system prompt and tools - after an
unrelated chat, in another `--parallel` conversation, with or without `SAGUARO_DS4_SLOT_KEEP` - takes it back and reads
only its own part. It is the state a read of the same prompt from token 0 keeps at that point (that read also stops
there), so the rest is read from the same state a cold read reaches. The state is small (V4.1's compressed KV: about
20 MB for an 11K-token system prompt with 12 tools). Agent clients that open a new conversation for every task or
sub-agent gain the most: on one V100, a new conversation behind an 11.3K-token system prompt and tools had its first
token about 19x sooner after an unrelated conversation, and about 25x sooner with `--parallel 2` while another
conversation was answering.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_PREFIX_KEEP` | 2 | how many system-prompt starts are kept, the least recently used giving way; `0`: none |
| `SAGUARO_DS4_PREFIX_GB` | 2 | their RAM at most (a start bigger than this is not kept) |
| `SAGUARO_DS4_PREFIX_MIN` | 1024 | the shortest start kept, in tokens |

## DeepSeek: tensor parallel groups of 3 with a GGUF pack

A GGUF pack's tensor parallel width must divide the attention heads (64) and the output groups (8), so `--tp 3`
falls back to a narrower group (the log says `tensor parallel 3 -> ...`), although Maya-S's and Maya-XS's experts
split in 3 (n_ff 2304: 768 rows a member, whole 256-value blocks) and not in 2.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_TP_UNEVEN_HEADS` | off | `1`: keep a width the heads do not split in evenly. The heads go over the most members they split among evenly (64 heads over 3: 2 members of 32), the remaining member computes only its FFN share, as a non-GGUF pack's group does; a BF16 / Q8_0 head whose vocabulary does not split evenly takes 128-column shares. The FFN must still split in whole blocks |

## DeepSeek: pictures without VRAM between them

DeepSeek's vision tower keeps its weights (about 1 GB) in RAM and holds no VRAM between pictures, so that memory
goes to the model's experts. A picture borrows about 320 MB of the first GPU's memory while it is read, and the
engine gives it back before the prompt is read. Where the memory comes from depends on the setup:

- Usually it is the prompt buffers, which are idle between prompts. This costs nothing.
- On one GPU with unsloth's GGUFs, the prompt path borrows expert slots of its own, and a picture borrows those same
  slots. The experts in them are read back afterwards, as after a long prompt. A tensor-parallel group's borrowed
  slots (`SAGUARO_DS4_TP_BORROW`) are not lent to pictures: there the tower keeps its room if the prompt buffers are smaller.
- Otherwise, a picture takes free memory while it is read.

The pictures of one request share a single borrowing. The monitor's GPU map shows the vision tower only while a
picture is being read. The picture itself is read exactly as before. When prompts run in windows
(`--prefill-chunk 0`), there are no prompt buffers to lend, so the tower keeps its room for the whole run, as before
v1.1.31.

| Setting | Default | What it does |
|---|---|---|
| `SAGUARO_DS4_VISION_RESIDENT` | off | `1`: the tower keeps its ~320 MB on the first GPU for the whole run (as before v1.1.31) |

## MiniMax-M3.1-Flash

`./saguaro.sh --setup --model MiniMax-M3.1-Flash` writes `saguaro-mm3.json` (Project Maya's GGUF quants: their own, below) with what fits this PC: the context (below), the
model's pictures on, the tensor-parallel groups from the GPU count, and the DSpark drafter only where this PC's speed
calibration (or your answer at the setup) says drafting is faster. A setup again keeps every engine option listed
here that the config already has.

**Defaults from MiniMax's model card**: temperature 1.0, top-p 0.95 (no top-k, no min-p). The thinking level a
request gets when it names none is `auto`: the card names no default effort, so none is set and the model decides
whether to think, as MiniMax's template does by default. The levels:

| `reasoning_effort` | The prompt |
|---|---|
| `auto` (default) | MiniMax's template as it is: adaptive thinking, no effort named |
| `low`, `medium`, `high`, `xhigh`, `max` | the same, with that effort (the card's five); the model still decides whether to think |
| `none` | thinking off: the turn opens with `</mm:think>`, the system prompt says thinking is disabled (MiniMax-M3's words) |

The prompt is Saguaro's own copy of MiniMax's template (`tools/mm3/chat_template.jinja`, used by every MiniMax pack):
byte for byte MiniMax's for every level but `none`. Change the default with `"reasoning_effort"` in the config.

**The context.** The setup offers 32K to 1M (the model's own reach) and recommends the largest, up to 256K, whose KV
cache fits beside the model in this PC's VRAM + RAM. With KV streaming (on by default) every position's K / V sits in
pinned RAM - about 120 KB a token in BF16, 62 KB in INT8 - and the newest 32K positions in VRAM as well. Past 256K the
engine has not been run end to end yet; the setup and the dashboard say so. The dashboard's Context size shows the
cache's RAM at each size and warns when it takes more than is free.

Engine options, in the config's `"args"`:

| Option | Default | What it does |
|---|---|---|
| `--max-context` | the setup's choice | the context, in tokens (the dashboard's Context size changes it) |
| `--kv-streaming` | `on` (the setup) | `on`: every position's K / V in pinned RAM, a ring of the newest in VRAM; `off`: all of it in VRAM |
| `--kv-resident` | 32768 | with KV streaming: the positions of each layer kept in VRAM |
| `--kv-cache` | `int8` | the K / V cache's format: `int8` or `fp8` (half of BF16's memory), `fp4` (a quarter), `bf16` (exact), or K and V apart (`int8,fp4`); the index keys stay BF16 |
| `--kv-rot` | `on` | the cache's rows rotated before they are rounded (outliers spread over the row); `--kv-rotate` is the same option |
| `--vision` | `on` (the setup) | the model's vision tower in the engine (~1.9 GB on its GPU); `off` frees it for experts (`--no-vision` at the setup) |
| `--vision-gpu` | 0 | which of the config's GPUs holds the vision tower |
| `--dspark` | `off` until measured | `on`: the DSpark drafter proposes tokens, the model checks them (near-identical tokens: a near-tie can differ - [USING.md](USING.md)); `./saguaro.sh --speed-calibration` measures which is faster here |
| `--dspark-conf` | 0.7 | a draft is verified only while its confidence is at least this (the dashboard's Models page: Draft confidence) |
| `--tp` | from the GPU count | tensor parallel: the GPUs in groups of 4 or 2 (the first alone when the others make whole groups); `0`: layers split across the GPUs |
| `--cache-gb` | 1.5 | (the dashboard's Models page: Expert cache) with `--tp`: each GPU's expert cache, out of its experts in VRAM - at least this; where the GPU memory is tight the engine makes it larger by itself (a NOTE), and when `--tp` does not fit at all it runs the layer split instead (a NOTE) |
| `--tp-chunk` | 1024 | with `--tp`: the prompt's tokens a pipeline chunk takes |
| `--tp-ffn-rows` | 0 | with `--tp`: a chunk's FFN in slices of this many tokens (0: the whole chunk; 256 keeps more experts in VRAM) |
| `--dspark-cost` | 0 | (> 0) drafts are verified only while their confidences' product stays above this |
| `--cpu-threads` | one a physical core (2 cores left free where there are no SMT siblings) | the CPU lane's threads, the calling one included (the experts VRAM does not hold are computed on the CPU from pinned RAM), at most one a physical core; `-1`: no CPU lane. Up to v1.1.33 the engine started one thread more than asked |
| `--reserve-gb` | 1.0 (0.3 with `--tp`) | VRAM each GPU keeps free beyond the plan (the dashboard's Models page: VRAM kept free) |
| `--resident-cap` | as many as fit | routed experts kept in VRAM, a layer at most |
| `--chunk` | the prefill calibration's (1024 before it) | prompt tokens a forward takes at most; given here, the calibration's is not taken (the dashboard's Models page: Prompt chunk) |
| `--prefill-gemm` | the prefill calibration's (`blas` before it) | Project Maya's GGUF quants: the prompt's dense matrix products through the BLAS (cuBLAS / hipBLAS) or, on AMD, `hipblaslt` (each shape's fastest kernel timed on this GPU once, kept beside the model in `lt-picks.txt`); `auto`: the calibration's |
| `--no-prefill-tune` | - | the engine's defaults instead of this PC's prefill calibration (`--prefill-tune FILE`: another file than the pack's `prefill-tune.txt`) |
| `--staging` | 48 | expert staging slots a GPU |
| `--profile` | `data/expert-profile-mm3.bin` | the routing profile: the most-routed experts are placed in VRAM |
| `--parallel` | 1 | up to N conversations at once (1-8): a KV cache each (the context the engine fits is for every one of them), a token of each running conversation through the model together - the dense matrices read once for all of them, each conversation's attention over its own cache, so each answer is the one it gets alone (greedy, the CPU lane off). On a layer split the GPUs work as a pipeline, each on a different group of the conversations. Above 1: no DSpark drafting, no KV streaming, and `--tp` runs the layer split |

**Project Maya's GGUF quants.** `./saguaro.sh --setup --model minimax-maya-xs` (or `minimax-maya-s`; before:
`--model MiniMax-M3.1-Flash --mm3-quant gguf-xs`, which still works) sets up Project Maya's own quants instead of the
EXL3 one: MiniMax M3.1 · Maya-XS (the experts in about 1.6 bits, ~93 GB: the whole model in a 128 GB PC's memory) or
MiniMax M3.1 · Maya-S (about 2.1 bits, ~122 GB), from
[peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF](https://huggingface.co/peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF)
(`Maya-XS/MiniMax-M3.1-Flash-Maya-XS-IQ1_S-0000N-of-00002.gguf`, `Maya-S/MiniMax-M3.1-Flash-Maya-S-IQ2_XXS-...`); each
gets a config of its own, `saguaro-minimax-maya-xs.json` / `saguaro-minimax-maya-s.json`. They run on NVIDIA
from V100 on and on AMD, Linux and Windows. The files follow llama.cpp's MiniMax-M3 layout; the sparse-attention
indexers of the first three layers sit in a small file of their own beside them (`...-maya-indexers.bin`, a GGUF; `.gguf` up to v1.1.30, renamed by the setup), which
Saguaro loads so the model runs as MiniMax defines it - keep it with the other files. Pictures and the DSpark drafter
come from the EXL3 repo's own files (its vision tower and its draft, about 4 GB, downloaded into
`MiniMax-M3.1-Flash-companions` beside the model, or taken from an EXL3 download already there), on NVIDIA and on
AMD alike. The options above apply, but for `--tp` (the GGUFs run the layer split) and `--cache-gb`;
`tools/mm3/pack_gguf.py --model <folder>` builds the pack by hand (`--text-only`: without the companions).

**The prefill calibration.** How a PC reads prompts fastest depends on its GPU, so it is measured there: the setup
(step 9), `./saguaro.sh --calibrate` and the first start of a MiniMax config set up before it run the engine once over a
~4K-token text (`saguaro-mm3 --calibrate-prefill`, tools/calibrate_mm3_prefill.py) with a few settings - the chunk of
tokens a step takes and, with Project Maya's GGUF quants on AMD, the matrix products' library - and keep the fastest. A larger
chunk's buffers take VRAM from the experts: where every expert still fits it is simply taken when faster; where most
experts stay in RAM (each chunk then copies them over PCIe, so a larger one reads prompts much faster) a second start
with the default chunk measures the decode too, and the larger chunk is kept only when it reads prompts at least 25%
faster and decodes at most 3% slower. The engine stores it beside the model (`prefill-tune.txt`, a line
for this PC: its GPUs, their architecture, the GPU runtime and the driver) and takes it at every start; a new GPU or
driver gets the defaults until it is measured again. The config records the result (`installer.prefill_calibration`).
It takes one start of the model and a few minutes; the answers are the model's either way.

Setup and debugging variables:

| Variable | Default | What it does |
|---|---|---|
| `SAGUARO_MM3_ELASTIC` | on from `32768` | elastic index keys: each conversation's index cache is a virtual-memory range, `32768` positions' rows mapped at the load and more taken from the coldest resident experts as it grows (a context not in use costs no VRAM; the same tokens); `=<positions>` asks for another start, `0`: the whole context's index rows are carved at the load (needs the virtual-memory API, no `SAGUARO_MM3_IC_STREAM`, no `--tp`; off silently where those do not hold). `SAGUARO_MM3_ELASTIC_MIN_FREE_MB` (256) is the VRAM left free, `SAGUARO_MM3_ELASTIC_SLACK_MB` (128) the slack of the free memory the keys may use first |
| `SAGUARO_MM3_KV_HOST_ELASTIC` | on | KV streaming's host cache is one address range for the whole context whose pages are pinned per conversation as it grows (the start costs one step of RAM, not `--max-context`'s GB, and the RAM does not cap the context at the load; the same rows and the same answers); `0`: the whole cache is pinned at the load as before. When a conversation's pin is refused for RAM the idle conversations' pinned host K/V give their bytes back to the growing one (the relief, least recently used first; a conversation that gives back reads from token 0 or its saved file when it returns - context-wins-over-caches). Linux only; off silently without it or where the card will not use a registered address directly, off with a NOTE when the mmap of the range fails |
| `SAGUARO_MM3_KV_HOST_STEP` | `32768` | positions of the host K / V a conversation pins at a grow (its second step doubles what it holds; a trim gives whole steps back) |
| `SAGUARO_MM3_SLOT_DIR`, `SAGUARO_MM3_SLOT_MIN`, `SAGUARO_MM3_SLOT_GB`, `SAGUARO_MM3_SLOT_DAYS` | off, 1024, 64, 7 | saved conversations: the folder a conversation is set aside in when a request that does not continue it would drop it (it is at least `_MIN` tokens) and when the engine ends - a `.bin` (every position's state) and a `.meta` (this model's identity, its tokens), each written under a temporary name first; the shortest conversation set aside (tokens, down to 1), their total size on disk (GB, least recently used first out), and how long a slot may go unused before it is removed at start. Off when the folder is unset (the setup writes none). Under `--tp` the conversations are set aside too (bl5): the tensor-parallel engine's own state save gathers the members' head shards into the same rows, so a file written under `--tp` restores on a layer-split start and the reverse. With the DSpark drafter loaded its ring rows ride the file's trailing "dspark" section, so a restored conversation drafts against its own rows; a file saved without the drafter - or an old file, no section - restores with the window reset (the drafts are weak until `window` new positions were read, not wrong: the target verifies them). Conversations with pictures are not saved |
| `SAGUARO_MM3_HOST_FREE` | `1` | decode: a layer whose routed experts are all in VRAM plans them on the GPU, so a token or a verify window runs without waiting for the host at each layer; `0`: the host plans every layer (the same tokens) |
| `SAGUARO_MM3_PIPE` | `1` | `--parallel` on a layer split: the GPUs as a pipeline (each holds a different group of the running conversations, the same tokens); `0`: all of them through the GPUs together, one GPU at a time |
| `SAGUARO_MM3_GRAPH` | `1` | decode on one GPU with every MoE layer host-free: a token's and a verify window's forward replayed as one graph (the same tokens); `0`: launched kernel by kernel |
| `SAGUARO_MM3_HOST_STAGE` | `0` | several GPUs: `1` hands the activations between GPUs over through pinned host memory on every pair (by default a pair copies peer to peer only where the driver offers it, the IOMMU translates neither GPU and a test copy at load arrives intact, else the shorter wait of the driver's copy and this, timed at load - `SAGUARO_LINK_PICK`; `SAGUARO_MM3_PEER=1` tries peer copies under a translating IOMMU too, still tested) |
| `SAGUARO_LINK_PICK` | measured | a pair without peer access (saguaro-ik2's two-GPU split, saguaro-mm3's layer split): at load the driver's copy and pinned host memory are timed on a chain of copies the engine's own size, and the shorter wait is taken (an RTX 5080 + RTX 4060 Ti without P2P: 97-116 us a round trip against 120-170 us by the driver; saguaro-ik2 67.4 -> 73.2 tok/s after a 302-token prompt). `driver` (or `off`): the driver's copy wherever its test passed. `SAGUARO_LINK_PICK_MARGIN`: the percent ours has to be shorter by (5) |
| `SAGUARO_MM3_RAM_HEADROOM_GB` | AMD `16`; NVIDIA a tenth of the RAM (4-16) | the RAM left to the OS beside the pinned pool and KV streaming's host cache |
| `SAGUARO_MM3_RAM_GB` | unset (the pool as big as the RAM allows) | the pinned pool at most this many GB (the setup's "How much RAM can Saguaro use?"); the experts left out are read from the model's files |
| `SAGUARO_MM3_POOL_REGISTER` | AMD `1`, NVIDIA `0` | the pinned pool as anonymous memory registered with the GPU (`1`) or from the driver's pinned allocator (`0`); on AMD the allocator's pages count against TTM's limit (half the RAM), past which the kernel swaps them out |
| `SAGUARO_MM3_DIRECT` | AMD `1`, NVIDIA `0` | the experts the pool leaves to the model's files read unbuffered (O_DIRECT, Linux) into pinned blobs (staging) or the CPU lane's own; `0`: through the file mapping and the page cache. On an RX 9070 XT with 91 GB of RAM and Maya-S (a third of the experts on the SSD) prompts 12 -> 45 tok/s, decode 1.8 -> 4 tok/s; the same tokens |
| `SAGUARO_MM3_FILE_READERS` | `8` | with `SAGUARO_MM3_DIRECT` and `SAGUARO_MM3_FILE_EVICT` (off with `FILE_EVICT=0`): the threads that read a prompt pass's or the CPU lane's file experts side by side; `0`: one at a time |
| `SAGUARO_MM3_FILE_EVICT` | AMD `1`, NVIDIA `0` | the experts the pool leaves to the model's files dropped from the page cache once read (a staging copy assembled, the CPU lane's sums done), so the cache never crowds out the pinned pool; it also drives the multi-reader file reads (`SAGUARO_MM3_FILE_READERS`) and the prefetch of a token's / a pass's file experts. Experts read unbuffered (`SAGUARO_MM3_DIRECT`) never enter the cache and are not touched; a file the OS will not open unbuffered keeps the mapping and is evicted after use |
| `SAGUARO_MM3_WIN_SUBMIT` | `1` | Windows + AMD: each layer's queued work started as it is enqueued (the driver otherwise waits for the host); `0`: off |
| `SAGUARO_MM3_ATTN_WIDE`, `SAGUARO_MM3_MSA_WIDE` | `1` | the sparse attention's decode kernel with more threads, the indexer's prompt scores in register tiles - each the same results as before; `0`: the earlier kernels |
| `SAGUARO_MM3_LT_STORE` | the pack's `lt-picks.txt` | where hipBLASLt's measured kernels are kept |
| `SAGUARO_MM3_LANE_FREE` | `2` | without `--cpu-threads`, on a CPU without SMT siblings free (a VM's vCPUs, a CPU without SMT): the cores the CPU lane leaves to the engine's other threads and the OS; `0`: every core, as before |
| `SAGUARO_MM3_PROF` | off | debugging: `1` each forward's GPU time by part (events), `2` the same with the host waiting at each part (AMD), and the DSpark proposals' parts |
| `SAGUARO_MM3_MIN_CC` | - | testing only: `70` lets the setup take GPUs before RTX 30 / A100 (a V100), with a warning |
| `SAGUARO_MM3_IQ_Q8K` | `1` | GGUF quants: the routed experts' inputs rounded as the CPU lane rounds them (a scale every 256 values), so an expert gives the same sums on the GPU and the CPU; `0`: a scale every 32 |
| `SAGUARO_MM3_TIMING`, `SAGUARO_MM3_CONF`, `SAGUARO_MM3_LANE_PROF`, `SAGUARO_MM3_MISS_STATS`, `SAGUARO_MM3_TP_PROF`, `SAGUARO_MM3_TP_TRACE`, `SAGUARO_MM3_NSYS` | off | debugging: the engine prints timings, the drafts' confidences, the CPU lane's and tensor parallel's profiles |
| `SAGUARO_MM3_PROMOTE` | - | debugging: the expert cache's promotion rule with `--tp` (`threshold,pending,decay`) |
| `SAGUARO_MM3_STRESS`, `SAGUARO_MM3_STRESS_T` | off | debugging: a drafting stress run |
| `SAGUARO_MM3_DUMP_KEPT`, `SAGUARO_MM3_DUMP_HS` | off | debugging: write the sparse attention's kept blocks / hidden states to files |
| `SAGUARO_MM3_TOPK` | the model's | debugging only: routes each token to this many experts - the answers are no longer the model's |

## DeepSeek: routed prompt experts on AMD

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_DS4_EXPERT_MMQ` | unset (off) | `1`: use the existing GLM q8_1/int8 MMQ path for supported DeepSeek IQ expert prompt sets of at least 32 rows; other sets keep the existing path. HIP only. |
| `SAGUARO_DS4_PREFILL_FUSED` | on for gfx1151 (Strix / Gorgon Halo) | the prompt sets through GLM's fused int8 experts (`SAGUARO_GLM_PREFILL_FUSED`'s kernels at DeepSeek-V4.1's 5120 / 2304 shape, with IQ1_M gate / up and down and IQ2_XXS / IQ2_XS downs added): the weights decoded to int8 in the WMMA tiles' shared memory, the activations and the SwiGLU's H rounded to int8 per 32 values, the products on the int8 matrix cores - where it covers both formats of a layer's experts (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS gate / ups), else the existing path. No VRAM of its own: the int8 rows sit in the set's down output and H in its FP16 rows until the down writes them. Radeon 8060S, the GSQ-RCO IQ2_XXS GGUF (IQ1_M / IQ2_XXS / IQ2_XS experts): `--bench` prompts 234 -> 257 tok/s (2K), 430 -> 468 (8K), decode unchanged; perplexity over 7,699 tokens of these docs 8.4907 -> 8.4937. It changes answers slightly (the int8 activations). `0` = off; `1` = on for gfx1100 and RDNA4 too (not measured). Takes the sets it covers before `SAGUARO_DS4_EXPERT_MMQ` |
| `SAGUARO_DS4_MXFP4_WMMA_FP8` | unset (off; upstream #1243 defaults it to `2` on RDNA4) | the DeepSeek MXFP4 prompt sets on HIP gfx1200 / gfx1201 through the FP8 matrix cores instead of the F16 ones, the MXFP4 weights decoded to E4M3 in the tiles' shared memory: `2` = the BF16 inputs and SwiGLU H with the E4M3 activation scales rounded up to a power of two per 32 values (what upstream made automatic - only for a layer whose gate / up AND down are MXFP4, which is what shares the BF16 H), `1` = FP8 with amax / 448 scales, FP16 inputs and H, `0` or unset = the existing F16 matrix path. Off here because the BF16 / E8M0 rounding moved 2.81% of the gate / up FP8 codes and 1.73% of the SwiGLU ones upstream, and that moves answers: turn it on only after a KL run of the quant you actually run on the card (`tools/card_tests/ds4_w4a8_kl.sh` runs the off and on arms). Other GPUs keep the F16 matrix path whatever the value; `1` keeps FP16 inputs and H as well, so it also covers a layer whose two roles differ. Every mode reads the same MXFP4 weight files and PCIe payloads. HIP only |

The switch quantizes both the prompt activations and the FP16 SwiGLU intermediate to q8_1.
This approximate prompt path can change answers; it is off by default. It uses a separate workspace for each
host thread, device and stream, and keeps the existing path during graph capture.

## HIP EXL3 single-row matrix jobs

HIP automatically uses a smaller EXL3 matrix-vector kernel when every job in a batch has one activation row.
It keeps workspace for one row instead of eight. A batch containing any multi-row job keeps the generic kernel.
No setting is needed. Set `SAGUARO_DS4_EXL3_MV1=0` in the engine configuration's `env` and restart to force the generic
path; unset it or use `1` to restore automatic single-row selection. Use this exact spelling for the kernel switch.

The input-split planner stays unchanged, preserving the order of partial sums. This does not expand weights, reserve
another expert cache, or change model quantization. It affects native EXL3 matrix jobs; GGUF jobs use their own path.

## HIP EXL3 nontemporal weight loads (opt-in)

`SAGUARO_DS4_EXL3_NT` makes the EXL3 decode kernels of a device read their weight tiles as nontemporal loads. On gfx11 these
are `slc dlc` loads: hit-evict in L0 and L1, stream in L2, and no allocation in the MALL (Infinity Cache), so weights a
decode step reads once do not displace what the device reads again. The values are the same, so outputs are identical.

| Value | Kernels |
|---|---|
| `0` (default) | none |
| `1` | expert windows (`win_gu`, `win_down` and their mixed-K forms) |
| `2` | dense matrix-vector jobs (`mv_kernel`) |
| `3` | both |

`SAGUARO_DS4_EXL3_NT<dev>` (for example `SAGUARO_DS4_EXL3_NT2=1`) sets it for one device and takes precedence over `SAGUARO_DS4_EXL3_NT`. A
window whose groups take more than one pass of eight entries reads its tiles again and keeps the cached loads.

Validation command after building `exl3_test` on an idle GPU:

```sh
ctest --test-dir build-hip -R '^(exl3_test|exl3_mv1_test|exl3_mv_generic_test)$' --output-on-failure
```

The default, explicit-enable and opt-out tests run the existing CPU-reference and exact multi-row checks, plus mixed one-/three-row batches with
strided inputs and guarded outputs. It includes integer EXL3 bitrates with all three codebooks and the supported
half-integer bitrates. A controlled DS4 native-driver screen on three R9700s, based on v1.1.27, measured 3.4-5.0% higher generation
throughput with draft proposals disabled, and about 0.7% with MTP. Expert placement was frozen and adjacent on/off
requests shared one loaded model; the drafter stayed loaded in both modes. A separate fresh-load comparison was
inconclusive because the controls drifted. These are limited model measurements, not production API acceptance or
a general speed guarantee. Full-vocabulary diagnostic dumps matched across settings and repeats on the tested
states; other GPU architectures and broader workloads remain unvalidated.

## The MLA decode attention on the matrix cores (AMD RDNA 3, opt-in)

Opt-in. On RDNA 3 / 3.5 (`gfx11`: RX 7000, Radeon 780M, Strix / Gorgon Halo) the decode attention of `glmd::mla_dec`
(saguaro-ling's on AMD, and GLM-5.3's where it takes that kernel: gfx1151, or `SAGUARO_GLMD_MLA_DEC=1`) can run on the
WMMAs: a block for 16 heads instead of 8, the scores and the weighted sum from FP16 products with F32 sums (the
arithmetic of the CUDA build's tensor-core decode) in place of the portable kernel's F32 FMAs. The logits differ from the
portable kernel's by rounding, so a long greedy answer can part from it after a while. Measured with Ling-3.2-air Maya-L
on three Radeon RX 7900 XTX (gfx1100), 32K context: a decode step 16.08 -> 12.88 ms, the context's cost 0.152 -> 0.047
ms per 1K cells, decode with drafting 73.1 -> 91.5 tok/s at 32K and 88.6 -> 107.8 at 16K, about the same at 2K (8.16
against 8.04 ms a token); all 12 questions about 16K- and 32K-token prompts answered right, as with the portable kernel,
and drafts accepted on a real 32K summary 76-80% of the time (72.7% with it; on a prompt of random tokens fewer were
accepted). Not measured on other gfx11 GPUs or with GLM-5.3; NVIDIA and other AMD cards keep the portable kernel.

| Setting | Default | |
| --- | --- | --- |
| `SAGUARO_GLMD_MLA_DEC_RDNA` | unset (off) | `1`: the decode attention on the matrix cores on `gfx1100` / `gfx1101` / `gfx1102` / `gfx1150` / `gfx1151` (the log says so per GPU, or that it was ignored on another arch) |
| `SAGUARO_GLMD_MLA_DEC_RDNA_SPLITS` | `64` | with the above, the most splits of the context a block of heads takes (1-64) |
| `SAGUARO_GLMD_MLA_DEC_RDNA_MIN_TILES` | `2` | with the above, the fewest 32-cell tiles a split takes (1-64): fewer, larger splits at short contexts |

## AMD: setting up with a ROCm older than 7

The HIP setup takes ROCm 7 or newer. A distribution's own ROCm 6.x packages (Debian's 6.4 under `/usr`, hipBLAS 2.x) are
untested and refused unless this is set when the setup or `--check` runs (in the shell, not the config's `"env"`); see
[AMD_SAGUARO.md](AMD_SAGUARO.md). With ROCm 7 the setting does nothing.

| Variable | Default | What it does |
|---|---|---|
| `SAGUARO_HIP_ALLOW_ROCM6` | unset (ROCm 6 refused) | `1`: the setup goes on with a ROCm 6.x, with a warning (untested: the build or the engine may fail); the build then takes hipBLAS 2's `HIPBLAS_V2` API and leaves out `hipblasSetWorkspace`, which hipBLAS 2 does not have |
| `SAGUARO_HIP_COPY_STAMP` | on | AMD on Linux, the Qwen engine: ROCm's runtime stamps each copy with its times, so it marks the copy finished and reuses its signal; without it the engine's RAM grows by about 10 MB an answer. `0` turns it off |

## Qwen3.8-Flash-Next (saguaro-qfn)

`./saguaro.sh --setup --model qwen3.8-flash-next` sets up Qwen3.8-Flash-Next (unsloth's UD-Q4_K_XL and Q8_0 quants,
and Blackfrost-AI's CYBER-FROST fine-tune as a quant of its own - see the last section) on
the QFN engine (the tree in `engines/qfn`): inside Saguaro's model host on Linux with NVIDIA or AMD cards, or as its own program, `saguaro-qfn`. The
settings sit in three places, and the tables below cover all three: the engine's command-line options go in the config's
`"args"`, `SAGUARO_*` environment variables go in the config's `"env"` (the engine's) or in the server's own environment,
and what is neither goes in the config as its own key. The engine reads a few hundred further `SAGUARO_*` switches for
its kernels, its graphs and its debugging; those are development knobs documented in the engine's source comments, not
here. Rows that change the model's tokens say so; the rest are exact (the same answers, some faster).

<a id="qwen-on-the-model-host"></a>**Which program serves it: `SAGUARO_QFN_HOST`** (the config's `"env"`, or the shell; the config wins). Both Qwen
models use the same config either way.

| `SAGUARO_QFN_HOST` | What serves the config |
| --- | --- |
| not set (the default) | Linux with NVIDIA or AMD cards: Saguaro's model host, `saguaro-model`, when it was built with the QFN engine (the setup and `--update` build it so, beside `saguaro-qfn`). A config with an option the model host does not have starts on `saguaro-qfn`, and the start names that option: `--kv` other than `int8`, no `--expert-profile`, `SAGUARO_IDX_FP16`, `SAGUARO_REPEATABLE`. A Mac, Windows, and an NVIDIA card below compute capability 6.1: `saguaro-qfn` |
| `0` | `saguaro-qfn`, as before 1.4.3 |
| `1` | the model host; a config it cannot serve does not start, and the message says why. A Mac: `saguaro-qfn`. Windows: the setup does not build the model host with the QFN engine |

If a start on the model host fails, `"SAGUARO_QFN_HOST": "0"` in the config's `"env"` starts the same config on
`saguaro-qfn`. Each program keeps its saved chats in a folder of its own (the model host's is `host` in the session
folder) and never reads the other's: after a change of program a chat is read once more from its text. On the model host
the files `saguaro-qfn` left count to `--session-dir-gib`, leave first when room is needed, and leave after
`--session-dir-days` (7) without use. The engine's options below apply to both; the start names those the model host
handles in its own way, and in a line of its own the `SAGUARO_*` settings that have no effect there.
Of the saved-chat settings the model host takes `SAGUARO_TURN_SAVE`, `_DELAY_S`, `_MIN_TOKENS`, `_QUIET`,
`SAGUARO_WRITE_BUDGET_GIB`, `SAGUARO_SESSION_APPEND` and `SAGUARO_EXIT_SAVE`.

**Long contexts.** The setup offers the contexts up to the model's trained 262144, and past it in whole 64K steps to
1048576 - 512K and 1M - which run on the elastic YaRN: the config carries `--rope-scaling yarn` with
`--rope-scale` the chosen max over 262144 (1M: 4, 384K: 1.5) beside `--yarn-orig-ctx 262144`, and
`SAGUARO_YARN_ELASTIC` - the engine's own default for a YaRN config since PA9, and still written as `=1` in the
config's `"env"` - so a conversation reads plain RoPE until it actually passes the trained
262144 and only then takes the YaRN table (short chats never feel the extension). Past the trained context the setup
says what a choice costs: the K/V is ~12.7 KB of pinned RAM a context token a conversation in INT8 - 1M with two
answers at once is ~27 GB, the newest 32K of each conversation on the cards too (`--kv-resident`) - and a context ×
answers-at-once whose K/V alone exceeds the RAM is refused. Settings > Model's Context size runs to the same 1M and
says the same: past 256K each size reads "YaRN, extended" with the pinned-RAM line under it, and a move of the slider
rewrites `--rope-scale` with the new max.

**Environment variables.** Engine ones go in the config's `"env"` block; server ones are read from the environment the
server itself starts in (the `"env"` block reaches only the engine). `1` turns a switch on, `0` off, unset the default.

| Variable | Default | What it does |
|---|---|---|
| `SAGUARO_REPEATABLE` | off (opt-in, testing) | `1`: the engine's `--repeatable` - the repeatable TESTING mode: it pins the knobs a greedy answer would otherwise depend on run to run (static residency: no adaptive tier and no warm-up swaps; `--pcie-frac 0`: the CPU computes every missed expert; a fixed prompt chunk and pipe; no batch slots), so the same prompt gives the same tokens on every start. Two entry points, read the same way: this variable, or the config's `"repeatable": true` (which the server turns into the flag). Under the mode the server keeps the settings the engine refuses but a config carries anyway out of the args it hands the engine, saying each: `--batch` / `--slots` above 0 (the `"parallel"` key's) and `--adapt-every` are left out (the mode pins batch 0 and static residency, and the engine refuses `--adapt-every` beside `--repeatable` even at 0), and `--prefill auto` becomes a fixed `--prefill 2048` (the engine's own fallback chunk; the auto form is sized from the lendable VRAM and varies run to run). The settings not named here (`--adapt-async`, `--expert-profile-save`, `--pcie-frac`, `--prefill-pipe auto`) are still refused by the engine, naming the one, exit 2 - never silently overridden; the start prints its pins in one line and `/health`'s `capabilities.repeatable` says so. Production is unchanged (off unless asked). [TUNING.md](TUNING.md#6-repeatable-mode-testing) |
| `SAGUARO_SLOT_ADMIT` | gone | Retired: every `--batch` admission reads its prompt straight into the slot that answers it (pictures, `logit_bias` and loop adapters included) and restores a saved conversation into that slot. A `0` is reported at start as gone and ignored. |
| `SAGUARO_SLOT_ADMIT_MULTI` | off (needs `SLOT_ADMIT`) | beside decoding slots, more than one queued read runs at once instead of one after the other; the base `READ_YIELD` and `SLOT_ADMIT_CHUNK` build on. The same tokens |
| `SAGUARO_SLOT_ADMIT_CHUNK` | 0 | a read beside decoding slots lends the prompt path at most N tokens of its buffers at a time (0: the prompt path's own chunk); the T4 setups run 4096. The same tokens |
| `SAGUARO_QFN_EVEN_CHUNKS` | on | PF1: a prompt longer than one chunk reads in `n = ceil(prompt / chunk)` chunks of EQUAL size (ceil(prompt / n) rounded up to the 256-token tile, never above the auto/configured chunk) instead of full chunks and a short last one - the same chunk count and streamed experts, and no chunk runs underfilled (an RX 9070 XT: the 2,662-token tail of a 60,006-token read ran ~3 s at half power). A last chunk below 1024 tokens moves only the experts its own tokens route to and stays as it is: evening it out would add a full pass over the experts. `0`: fixed chunks and the short tail (today's rule; the A/B off). `SAGUARO_PREFILL_EQUAL` keeps its old meaning (off unless `=1`) only while this name is unset |
| `SAGUARO_QFN_RESIDENCY` | off | `1`: after the expert cache is sized, print `residency:` lines - the cache's slots and GiB as a share of the free VRAM it was sized against, what each region kept OUT of the cache COSTS in expert slots (the VRAM reserve, the prompt path's own buffers, the draft head, the pipeline windows, the session's context state at --max-context), what uniform slots waste against the smallest per-layer blob, and what each freed GiB buys. Read-only: the cache is the same either way - it says where a card's VRAM could come from (S3 (a), docs/S3-9070-CPU-LANE.md; CPU test `engines/qfn/tests/core/residency_report_test`) |
| `SAGUARO_QFN_COLD_QUANT` | off | `<0..1>`: `1` prints the PLAN (reported, not applied: no kernels for the second quant are built) to hold the profile's coldest experts at that fraction of the pack's blob - taken hot -> cold while the cache's bytes fit them, downgrading the coldest taken resident when the next does not, KL-bounded (`SAGUARO_QFN_COLD_KL` a downgrade's cost, default 0.0007: QUANT-PLAN's 0.07-KL full-model step scaled by a bottom-of-table routing share; `SAGUARO_QFN_COLD_KL_BUDGET` the total, default 0.01). One `cold quant:` line at the load: residents full/small, GiB, KL spent of budget, and the plain sizing's count in the same bytes (S3 (c); CPU test `engines/qfn/tests/core/cold_quant_plan_test`) |
| `SAGUARO_READ_YIELD` | off (needs `SLOT_ADMIT_MULTI`) | beside-reads go in pieces of `SAGUARO_READ_YIELD_CHUNK` tokens (2048), the one with the least left first (one unfed for `SAGUARO_READ_YIELD_STARVE_S`, 20, goes first), and at a piece boundary they give way to a waiting text request, held in their slots with the loan kept. The same tokens |
| `SAGUARO_READ_TURNS` | on with CUDA and on the Mac where the expert source that stages its blobs (the GGUF in place) is the only reason the slots wait; off for any other or further reason, and with HIP (not measured there) | `1` on, `0` off. Where the slots wait for a prompt read (the start says `the slots waiting for each read`: the Mac, an expert source that stages its blobs), the read and the answers take turns. After at least 2 s the read stops at its next chunk end while an answer is being written; the answers then write for as long as that stretch took, a newly admitted one for up to 10 s, and the read goes on from there. A long read waits at most 10 s after its own last chunk, plus the rest of a shorter prompt being read by then. When no answer could write in a turn (one waits for memory, say), the read goes on for 30 s in full chunks. A request of high priority (`SAGUARO_PRIORITY_READS`) takes no turns. While an answer is being written the read goes in smaller chunks, sized from its own measured speed to about 2 s each (never under 1,024 tokens; not on the Mac), so the long read takes longer. Measured on a Tesla P40 with Qwen4-35B-A3B and its experts read from the GGUF file (`--resident-budget-gib 8`), a 95,854-token prompt read beside a running answer: the answer's longest pause 106.5 s without turns, 2.7 s with them; 148 and 5,980 tokens written meanwhile; the read 109 s and 223 s (52 turns). On an M2 Max with 32 GB, a prompt of about 100,000 tokens: a short question asked during it had its first word after 5 s instead of 163 to 171 s, an answer already running paused 7.5 s at most instead of 174 to 186 s; the read took 210 s instead of 182 to 190 s beside two short questions, and 341 to 347 s instead of 174 to 187 s beside an answer that ran all the time. Reads with nothing beside them took the same time. A read with no answer beside it never stops and keeps its chunks; a picture's read is not cut. Without it a short question asked during a long read waits for the whole read. The same tokens up to rounding (other chunk sizes) |
| `SAGUARO_BATCH_READS` | off | one batch carries the experts the SSD reads several queued prompt reads all want: at most `SAGUARO_BATCH_READS_MAX` segments per read (default 4, kept in 2..16). The same tokens |
| `SAGUARO_BATCH_READS_FAST` | 512 (when batched) | a read of at most N tokens is urgent and takes its share of the next batch at once; `SAGUARO_BATCH_READS_FAST_SHARE` (128), `_CHUNK` (0) and `_SHRINK` (512) are its companion rules. The same tokens |
| `SAGUARO_BATCH_READS_DECODE_WINDOWS` | 2 (0: off) | while slots decode beside the reads, decoding takes turns: every stage stops taking chunks at its next boundary and the slots decode alone through N windows, one due every `SAGUARO_BATCH_READS_DECODE_SHARE` ratio of read time (0.3), bounded by `_DECODE_MAX_MS` (4000) and `_DECODE_DRAIN_MS` (10000). The same tokens |
| `SAGUARO_FAST_LANE` | on with one group of slots, off with several (needs `--batch-mtp`; several also `SAGUARO_PIPED_MTP` and `SAGUARO_STAGE_SERVE`) | a read of at most `SAGUARO_FAST_LANE_MAX` tokens (96) runs through its group's windows as all-kept rows: a short request, or a long chat's next turn, is read inside its slot instead of waiting for the prompt path. The same tokens |
| `SAGUARO_PIPED_MTP` | off | `--batch-mtp` on a pipelined-group split: a group's window carries each live slot's token plus its MTP drafts while at most `SAGUARO_PIPED_MTP_MAX` conversations decode (default 2, 0: never); `SAGUARO_PIPED_MTP_DRAFTS` is drafts per slot and window (default `--spec` - 1, and 1 with one group). One group (one GPU) always drafts; `_MAX` and `_DRAFTS` apply to it too. The same tokens |
| `SAGUARO_BURST_EDIT` | 0 (off) | burst-a: the suffix drafter re-locks onto the unchanged text past an edit - the lookup cursor re-locks forward (+16 within 512 tokens) onto the unchanged text, and a streak of copy rounds (back-to-back full lookup windows, no MTP in between) arms a full lookup window. The verify pass is exact, so the answer is the same on and off - the switch only reorders which window drafts - and the identity is unit-tested off-card |
| `SAGUARO_ELASTIC_SLOTS` | off | the batch slots' sessions hold their VRAM as growable pages that fill with the conversation (budget 1024 MiB a card; since 1.4 the engine no longer reads `SAGUARO_ELASTIC_SLOTS_MIB`; steps `SAGUARO_ELASTIC_SLOTS_STEP` cells, 4096) instead of carving every slot's whole `--max-context` at load. The same tokens |
| `SAGUARO_ELASTIC_SLOTS_GIVE` | off (with `ELASTIC_SLOTS`) | when a card's slot budget runs short, that card's expert cache gives the slots room from below its prompt loan and takes it back when the slots let go. The same tokens while no expert is evicted for a give; an evicted one answers from the RAM tier until its chunk comes back, which can part a greedy answer (repeatable answers keep this off - [USING.md](USING.md)) |
| `SAGUARO_DEBUG_SLOT_GUARD` | off | debug (P124e round 10): every handout of an expert-cache slot or chunk - the elastic K/V's give, the elastic-slots give and its relief / free-to-driver, the trims, and the prompt loan's relayout - is checked against the ACTIVE loan (`[first_now, slots)` of every part on that cache) and the region the OTHER give-way already handed out; both give-ways start from the same lend line, so a crossing means the same chunks handed out twice. A crossing prints one line naming the path, the slots/chunks and who owns them, and aborts - the core dump carries it. Off: one test of a static bool, nothing else |
| `SAGUARO_DEBUG_VA` | off | debug (P124e round 12): one stderr line for every address-space op - every VMM `reserve` / `map` / `unmap` / `release` (cuMemAddressReserve/hipMemAddressReserve, cuMemMap/hipMemMap and their unmap/free) and every pinned host `pin` / `unpin` (the K/V copies' whole runs, pieces and prefixes) - naming the range `[base, +size)`, the device and the owner (`rope cos`, `yarn sin`, `follow pool`, `slot pool`, `scores scratch`, `expert cache arena`, `kv host piece`, ...), plus the slot budget's chunk handouts (`budget+` / `budget-` / `budget-free`, by handle - a chunk gets its VA where a pool maps it). A GPU page-fault address then falls in exactly one logged range, and the log says who reserved it and whether anything unmapped it while a kernel could still read it. Off: every hook is one test of a static bool |
| `SAGUARO_ELASTIC_IDLE` | off (needs `ELASTIC_SLOTS` + `_GIVE`) | each slot starts at its first cells plus `SAGUARO_ELASTIC_IDLE_SPARE_MIB` (64) and takes the rest from the expert cache as it grows; a slot idle for `SAGUARO_ELASTIC_IDLE_S` seconds parks its conversation and hands its VRAM back (the engine's `BIDLE` line; the server routes it). The same tokens |
| `SAGUARO_ELASTIC_IDLE_S` | 120 | the seconds a slot may sit idle before `ELASTIC_IDLE` parks it (the T4 setups run 300) |
| `SAGUARO_ELASTIC_IDLE_FAST_S` | 0 (off) | with `ELASTIC_IDLE`: the wait follows the pressure, not only the timer - while another conversation decodes and the expert cache holds under 90% of its slots, an idle slot parks after this many seconds instead of `ELASTIC_IDLE_S` (the k5 survey's idea 1, QEngine's policy: its VRAM returns to the cache the decoding conversation is starving on). Off by default since 1.3.5 (1.3.4's 2 s evicted agent slots in their tool-call gaps and stopped every slot on each park's save); `0`: off, the timer alone. The same tokens |
| `SAGUARO_VRAM_GIVEWAY` | REMOVED (p3-foreign-pressure) | the qe4 experiment's gate is gone: the VRAM give-way to other programs is now the ONE foreign-pressure path (MEM-9, D-008), ON by default in shared mode - the `pressure` thread (runtime/mem's pressure.hpp) samples each card's foreign use (card use minus our own: the Ledger's device view until the NVML / DRM fdinfo per-process sources land with the gate wiring) and posts; the serve loop gives through the Broker's compiled table at the quiet settles (the expert caches, rank 7, first), the game wins when the table is exhausted (`BWAIT game` heartbeats; a growing slot's failed allocation WAITS, never ends the answer), and the regrow is K/V first, then experts. The knobs keep their names as the new path's tuning: `SAGUARO_VRAM_GIVEWAY_MIB` (the card's free RESERVE - the #2065 paging line, 512 on Linux, by default), `SAGUARO_VRAM_GIVEWAY_STEP_MIB` (256, QEngine's per-step bound: the most the table gives per post), `SAGUARO_VRAM_GIVEWAY_BAND_MIB` (512, the resident K/V window's hysteresis band), `SAGUARO_VRAM_GIVEWAY_PARK_S` (while the table gave all it can, `ELASTIC_IDLE`'s bar drops to this many seconds - the kept slots park and their slot VRAM gives too). A give whose bytes another hand takes straight back stops being asked after two rounds (the answered rule, restated on the samples). `/metrics` carries `foreign_pressure` / `fp_paused_bytes` (the engine's INFO keys). Dedicated mode never starts the thread (MEM-11). The old gate's A/B is the manager's CB2 mortar game pressure |
| `SAGUARO_KV_VRAM_ELASTIC` | on | the solo session's VRAM pools and pooled keys grow with its context (`session_vram_fit`) instead of being carved for `--max-context` at load; `0`: off. The same tokens |
| `SAGUARO_KV_ELASTIC_VRAM` | off | the resident K/V (`--kv-resident`) window can be the elastic pool's lowest-priority borrower: the settle computes the K/V's borrow and says it in a rate-limited log line (`SAGUARO_KV_ELASTIC_VRAM_LOG_S` seconds, default 5; `0`: every change is logged), the window growing a step at a time (`SAGUARO_KV_ELASTIC_VRAM_STEP` cells, default 8192). The policy is a pure header (`kv_elastic_vram.hpp`, a 34-check unit test); off until the card A/B - the switch needs the env set nonzero and with it off the window stays exactly `--kv-resident` |
| `SAGUARO_KV_RESIDENT_ELASTIC` | off | the resident K/V window grows into free VRAM and gives it back: on the quiet settle above the giveway band top it grows a step (`SAGUARO_KV_RESIDENT_ELASTIC_STEP` cells, default 8192) into the free VRAM and gives it back when the card is taken or the cache is short - the window is the first to give and the last to take - evicting the coldest tail first (the host copy is the authority: a dropped cell is a miss later, never a write-back). Needs `--kv-resident N` with N > 0, serve mode and a card that does VMM (one line says why when it falls back); `SAGUARO_KV_RESIDENT_ELASTIC_MAX` caps the window in cells (`0`: no cap past `--max-context`). The grow/shrink bookkeeping is a pure helper (`kv_resident_elastic.hpp`, a 55-check CPU test); off, the window is carved as today, byte for byte |
| `SAGUARO_BASINKV` | off | BasinKV sparse KV offload (ported from PolyStrata's `src/poly/basinkv.*`, MIT - `engines/qfn/src/basinkv/`, NOTICE.md): a fixed FP16 hot slab in VRAM per full-attention layer (sink + per-head sparse + local ring + open tail blocks, `SAGUARO_BASINKV_RESIDENT` tokens, default 2048, a multiple of 256), the full KV history in pinned RAM (`SAGUARO_BASINKV_KV_QUANT`: `int8` or `wht_int4`), a compressed GPU block index (`SAGUARO_BASINKV_INDEX`: `quest` INT8 bounds or `sphere` WHT-INT4 centroids, radius weights `SAGUARO_BASINKV_ALPHA` / `SAGUARO_BASINKV_BETA`) and lookahead prefetch of at most `SAGUARO_BASINKV_CAP` (8, 1..64) cold blocks per KV head per step - VRAM stays flat at long contexts where a dense KV cache would not fit. Sparse block selection changes attention: opt-in, off by default, and the on-card KL/NIAH gate is what would turn it on by default. **Wiring pending**: the pool landed standalone with its tests (`basinkv_host_test`, `basinkv_test`); the QSA layer's caller is the follow-up the port's REPORT maps, so today the switch changes nothing |
| `SAGUARO_MTP_VRAM_RESERVE` | off | the VRAM reserve a start with the MTP drafter (`--mtp`) is computed from the settings chosen - the prefill chunk, the context and the batch slots (the drafter's scratch + KV, its weights and experts, the verify-window graphs and workspace, 300 MiB a slot beyond the first, a margin; never below the old fixed 1000 MiB) - instead of the fixed reserve, and a card that cannot hold it beside the trunk walks a ladder: fewer slots, then a smaller chunk (never an explicit `--prefill`), then no drafter, one log line per step, never a failed start (Strata's `a97fe55c7`, ported). `1`: on; `--repeatable` forces it off. Off by default: the plan changes what a start keeps (the expert cache sizes smaller, the chunk and the slots can move, the drafter can go), so the run is not bit-identical to the default start |
| `SAGUARO_DF2_FASTDRAFT` | off | `1`: two lossless speedups for the Qwen4-35B-A3B DFlash2 drafter (the CLI's `--draft dflash2` with `SAGUARO_DF2_QWEN4=1`), ported from Strata's PR #9326 (`7afbfa4`, `2824b77`; the copy-ahead gate and the vocab band are adapted from GPTware TensorFold, Apache-2.0 - see NOTICE.md). (a) Copy-ahead skip: when the suffix drafter (`--suffix-draft`, on by default) can already propose the next window from history - a match of at least 8 tokens - the round's DFlash2 neural forward pass is skipped and the copied continuation takes the window; the deferred rows reach the drafter's KV ring through `context()`, so the ring stays coherent across skipped rounds. (b) Dynamic restricted vocab band: on Qwen4's 248,320-row head with no static draft-vocabulary file, the draft head scores `[0, 131072)` plus the 276-token special tail `[248044, 248320)` - about 47% less head traffic a round, no vocab file, no extra head VRAM - and an anchor token in the unscored middle band falls back to the full head for a few rounds (the counter decays on clean rounds). Both change only which tokens are drafted: the target's verify window decides every committed token, so the greedy answer is identical on and off (Strata measured +11.7% spec decode on an RTX 3090, 100% bit-exact greedy). The skip is a greedy-run speedup - a sampled run is never skipped. Off (the default): every round runs the full-head neural drafter as before |
| `SAGUARO_NUMA_PLACE` | off (opt-in) | multi-socket PCs: place the experts' RAM copies and the prompt buffers on the GPU's NUMA node; `bind` also pins the reading threads there. The same tokens |
| `SAGUARO_NUMA_CARD` | off (opt-in) | multi-socket PCs: `1` binds the engine's driving/launching thread - and the threads it starts, which inherit its mask - to the NUMA node of the card it drives (the card's `/sys/bus/pci/devices/<bdf>/numa_node`), before the arena, the pool and the driver's callbacks are created, so their reads and staging sit beside the card's memory. The decision is a pure header (`gpu_numa.hpp`, a port of PolyStrata PR 607, `gpu_numa_test`); cards across nodes, an unknown node, a node the cpuset will not allocate on, or a process an external taskset already holds to one node refuse the bind (a no-op), one line says the bind or why not. The CPU pool's workers keep their own pins (`SAGUARO_NUMA_POOL`/`SAGUARO_NUMA_SPLIT` unchanged). Off until the card A/B; thread placement only, so the same tokens |
| `SAGUARO_NUMA_POOL` | tried where there are 2+ nodes | the CPU expert pool splits its workers across the NUMA nodes; `0` turns the default split-try off (one node: nothing to do). The same tokens |
| `SAGUARO_PARALLEL_LOAD` | off (Linux only) | `1`: read the experts into the RAM tier at load with `pread` on a thread per NUMA node; `SAGUARO_PARALLEL_LOAD_REGISTER=first\|overlap` orders registering the copies. The same tokens |
| `SAGUARO_NO_LARGEPAGES` | on since PA9 (`0`: the large-page attempt and the THP request as before) | skip the large-page attempt for the resident pool (Windows `MEM_LARGE_PAGES`, Linux `MAP_HUGETLB`) and the `MADV_HUGEPAGE` request, and take 4 KB pages instead - the same-run A/B, different speed. The same tokens. The setup wrote `1` on every config; since PA9 the engine itself defaults it, so a hand-made config keeps the 4 KB pages (#771's 25 s -> 432 s start, #2126's compaction stall) |
| `SAGUARO_SHORT_READS` | off | a layer split's stages take the idle CPU pool too, for staged chunks of at most 3072 tokens, while no slot decodes. The same tokens |
| `SAGUARO_STAGE_SERVE` | off | each stage of a layer split gets its own CPU expert pool on its GPU's NUMA node and its own Drive; with pipelined groups one pinned thread per stage serves its doorbells. `split`: always the stage's own pool (the earlier form, an A/B). The same tokens |
| `SAGUARO_P2P_HANDOFF` | off | `1`: a stage boundary whose writer can reach the reader's VRAM hands off peer to peer instead of through host memory; `2`: the prompt path's chunks too (2 buffers of a chunk per boundary). The same bytes |
| `SAGUARO_SLOT_COPY_DIRECT` | off | an admission copies the session's state GPU-to-GPU across the split's stages instead of the checkpoint image's round trip through host memory (~40-90 ms per admission on a 4-card split). The same bytes |
| `SAGUARO_SLOT_GRID` | off | a batch slot saves its turn checkpoints in N distance buckets, so a conversation that returns resumes from the nearest one instead of re-reading; needs `--prompt-cache`. Replaced by `SAGUARO_CKPT_SPREAD` (off by default since Ken 12-02). The same tokens |
| `SAGUARO_CKPT_SPREAD` | 0 (off) | Q11: a long conversation keeps its checkpoints SPREAD - the newest two message starts AND one every N tokens back to the START (the slot, the parked images and the session files all carry them; a spill or turn save whose RAM preflight refuses writes the deepest checkpoint alone and logs one line), so a prompt that diverges from its conversation anywhere re-reads at most ~N tokens instead of the whole conversation (a returning 208K prompt whose slot held only its two deepest checkpoints used to re-read from 0). One checkpoint is ~118 MB of RAM at the Qwen3.8-Flash-Next geometry plus 4 bytes per token of ids, so a conversation of T tokens keeps about T/N of them; while it is on the main chain's cap does not evict and the tail checkpoint gets no priority of its own (the "the tail leaves before a periodic one" rule of the off mode) - it simply rides in the newest two; `0`: the old rule (`--prompt-cache` newest-N, `SAGUARO_SLOT_GRID` buckets). The same tokens |
| `SAGUARO_CACHE_MESSAGE_BOUNDARY` | off | the turn checkpoint an admitted read takes also lands on a message boundary inside the turn, so a resumed conversation picks up at a message edge. The same tokens |
| `SAGUARO_BATCH_MTP` | on with 2 or more slots | the same as `--batch-mtp`: the batch slots draft. One rule (`window_plan.hpp`) gives each window its rows: a conversation that decodes alone verifies the MTP drafts that clear `--spec-min-p`, or a copy of earlier text (`--suffix-draft`) when that is worth more; 2 to `SAGUARO_PIPED_MTP_MAX` conversations share the rows; more than that draft nothing. The same tokens (the server prints the 8-row note when `"parallel"` exceeds 8) |
| `SAGUARO_SPEC_PIPE` | gone - the setting `spec_pipe` (settings-1311-env-to-toml) | The env switch no longer works (the 1.4 env ban, CFG-2: 1.3.11's reads became settings): the window-ahead pipe (issue #17, StrikeDeader; the patch LLM-written, tested on 2x P40 only - a lead, not a claim) is the user-settings table's `spec_pipe` family - the config's "settings" block, validated at load: `spec_pipe` (on/off, off by default) with its tuning `spec_pipe_rows` / `spec_pipe_gate` (4 / 0.69: the window ahead's rows and the draft probability it takes), `spec_pipe_rows_lo` / `spec_pipe_gate_lo` (2 / 0.2: the short mode's), `spec_pipe_adapt` (0: off; below the running draft-acceptance mean - e.g. 0.8 - the short mode), `spec_pipe_copy` / `spec_pipe_copy_rows` (6 / 8: the shortest match guessed from, and the rows copied text takes), `spec_pipe_chain` (7: the drafts the drafter chains when the key is on). The same tokens: one conversation decoding alone on a two-card layer split (`--batch-mtp`, two groups, one stage pair) - while its window runs on the second card, the first starts the next window made of guesses (the MTP drafts that cleared the gate, or the text after a long earlier match) supposing every row right; the verdict gates every row and the bonus token, a wrong guess rolls the state back and the real prefix commits. Acts only while one conversation generates; the start logs `spec_pipe: ACTIVE` or not taken and why, and the batch summary counts the windows started ahead and kept |
| `SAGUARO_BATCH_SLOT_RECLAIM` | off | a `--batch` slot session that is not kept - the ones a later layer-split stage could not carve, the ones a batch window holds fewer of, the ones a `--batch` that never got two slots - hands its carve back for the expert cache, which opens after (Strata PR 8765: a 12 GB card at 256K got the 3 GiB back - 2251 experts in VRAM instead of 502, 65 -> 122 tok/s); one line says what went back. Off keeps the carves stranded, as today. The same tokens |
| `SAGUARO_TURN_SAVE` | on | with a `--session-dir`: a conversation's finished turn is appended to its session file in the background without parking it; `0`: only parked conversations are written - the setup's `--session-saves evict` writes it (a conversation is written when it leaves the RAM/VRAM cache and at the exit; see [USING.md, Saved conversations](USING.md#saved-conversations)) |
| `SAGUARO_SESSION_IO_PRIO` | `idle` (Linux) | the session folder's own threads - the writer, the preloader and the reader pool - run at idle block-I/O priority (`ioprio_set` IDLE): their 2-3 GB saves and 5 GB conversation pre-reads go only when the drive has nothing else pending, so they cannot hold a decoding slot's PLE row reads in D behind them (the 12-07 captures' finding: decode stalled behind the folder's I/O on the same NVMe). The folder's one start line says it; the PLE reader's own reads keep the thread's normal priority - the session I/O gives way, decode does not. `be`: the lowest best-effort (level 7). `normal`: the old behaviour - the card script's A/B arm. No knob on Windows/macOS (no per-thread block-I/O priority there); the same tokens |
| `SAGUARO_TURN_SAVE_QUIET` | off | PLAN-no-hard-stalls: a turn save's capture (the running state's and the K/V delta's device-to-host copies) runs on the serve thread, so beside a decoding batch it holds the loop and every slot stalls (mangonel 12-07 11:42:32: a 6.2 s all-card-idle gap, the turn save of a finished turn the prime suspect). With the key on, `turn_tick` captures a finished turn only at a quiet batch - no slot decoding, no group in flight - so the capture never sits between two decode windows. The tokens are the same (the capture is only deferred); the trade is crash safety under sustained load: a turn whose batch never quiets stays unsaved until it does (the conversation is still in its slot's RAM). Default off until a card run weighs that against the stall it removes |
| `SAGUARO_STALL_WARN_MS` | 1500 | PLAN-no-hard-stalls: the batch stall detector. When no batch window has run for this many ms while slots were decoding, the engine says one line naming the operation that held the loop - `saguaro batch: stall <N> ms: <the step>` - so every future all-slot gap names its cause in the log instead of leaving a silent gap. The phase markers wrap the operations that can hold the serve loop (the elastic-idle park, the turn save, an admission's slot grow, a restore moving into a slot, the expert-cache lend/refill, the pipeline drain, the VLEND/VRECLAIM step). Exact and cheap (a couple of clock reads per operation); it never changes a token. `0`: the detector is off. The release-gate check (`tools/card_tests/stall_gate.sh`) reads these lines and fails a run whose worst gap is over 2 s |
| `SAGUARO_CKPT_LIVE_REUSE` | off (opt-in) | save-write-volume: the newest message-start checkpoint's state IS the previous turn's end state - the tokens before it are that turn's whole conversation - so a session file already holds those bytes as its live state; the two sit under different keys, whose chunk hashes never match (they are seeded by the key), and every turn wrote the ~118 MB of state again (Qwen4-35B: 36 GDN layers of fp32 recurrence + conv history). With this on a checkpoint state array whose bytes are identical to the file's previous live-state chunks is reused instead of written again - the bytes are compared chunk by chunk, the first differing chunk writes what it writes today: the turn save's "already in its file" grows by the state, and the file's garbage grows half as fast (the old live chunks stay named), so the whole-rewrite compaction comes later. `1`: on |
| `SAGUARO_TURN_SAVE_DELAY_S` | 120 | save-tuning: a turn save is written D seconds after the turn ended instead of at once (write-behind). Qwen: a save still queued when the conversation goes on in place (a delta only; a whole capture lands, it births the file) or its place is taken is dropped, and the conversation's next save re-bases on the file (the cells since the last landed save are recaptured; the file keeps every landed save). The Maya engines (GLM, DS4, Hy4, IK2, Ling, MM3) read the same key through one parse (`turn_save_delay_s()`, `saguaro/program/bg_writer.hpp`) and default to 120; their saves are whole files, so a queued save is dropped when the conversation goes on and the engine can serve it from RAM (DS4's slot hand-back, IK2's unpark, Ling's points the conversation goes past), and a chat that comes back has its queued write urged instead (GLM, Hy4, MM3 - the file is the only copy there; on Hy4 the writer sorts its queue by due so the urged write jumps ahead, but GLM's and MM3's writers are FIFO - the urge only resets the due, so beside another slot's still-delayed write a returning chat can wait out that write's remaining delay, bounded by the delay itself - the review's M1, a churn arm owed on the card); an engine that ends never waits out the delay. The chat shape the delay serves: a conversation that returns within seconds never pays for a save its next turn would have stolen; agent bursts (mangonel: turns minutes apart) still land nearly all of theirs. `0`: write-behind off, every save at once. See [USING.md, Disk writes](USING.md#disk-writes) for the policy table |
| `SAGUARO_TURN_SAVE_MIN_TOKENS` | 0 (off) | save-tuning: a conversation shorter than N tokens is not saved at its turns - its file stays what the last longer turn (or a park, the exit) left it, and the next save re-bases on the file once the conversation grows past N. The single-chat-user lever (short exchanges re-read fast anyway; `--conversation-cache-min-tokens` gates the RAM park, this gates the disk save). `0`: every turn saved |
| `SAGUARO_WRITE_BUDGET_GIB` | 0 (off) | save-tuning: the day's writes stop past G GiB - every landed write counts against the local day's budget (it rolls over at the first write after midnight); past it the oldest queued turn save goes first (the conversation least likely to return - an active one's next turn queues a new save) and new turn saves are refused, each a `sess_event=turn_dropped` line. Only turn saves are gated: a park's spill, a compaction and the exit save write as usual (a park's file IS the conversation's disk save). `0`: no budget |
| `SAGUARO_DIRTY_CAP_MB` | 512 - the setting `dirty_cap_mb` (env-reads-1313-settings) | The env switch still works (the reader's old-form shim - one notice line when it takes a name the config's "settings" block does not set; the block's value wins when it names the key); the setting `dirty_cap_mb` is the 1.4 home. save-tuning (Qwen engines, issue #16): the session folder's writer starts the disk writing each save file as soon as it is written (Linux `sync_file_range`, without waiting), and after every M MiB of save writes it waits until the files written since then are on the disk before it takes its next save. A slow disk (a SATA SSD behind 8 chats' saves) then never collects gigabytes of unwritten data that block the server's small writes - the log, the token count - and stall every chat. Only the writer thread waits: no request does, no save is dropped, the stop's flush is not paced. On a disk that keeps up the wait returns at once (an NVMe test: the writer's peak unwritten data ~0.5-1.6 GB -> under 10 MB, the writer ~0.15 s slower per GiB written). macOS / Windows: the wait only (fsync / FlushFileBuffers). `0`: off, the kernel writes when it chooses |
| `SAGUARO_EXIT_SAVE` | on | save-tuning: the exit save - at the engine's end the current conversation is written and everything queued lands (today). `0`: the engine ends without writing the current conversation - what is on disk is what the last turn (or park) left, and a fast restart on a small box gives the shutdown's writes back; the folder's destructor still writes what is queued, a write-behind turn save included. The same bytes |
| `SAGUARO_PARK_FAST` | on | parking a conversation: the K/V buffer grows without the zero fill (the copy is the pages' first touch), the threaded host copies start at 4 MiB instead of 64 and wake on completion, and the prompt checkpoints copy on several threads; `0`: the pre-2026-11-19 path. The same bytes |
| `SAGUARO_RESTORE_BATCH` | off (opt-in) | X3: restoring a parked conversation batches each layer's five K/V parts into ONE threaded host copy on a persistent copy-thread pool, instead of one call per part (the 12-02 log's "26 threaded / 39 single memcpy", 65 thread spawns and stream syncs per restore); the small scale/index parts ride the threads with the big ones. Thread count stays `SAGUARO_SNAPSHOT_COPY_THREADS`. INFO `sess_event=restored` adds `sess_copy_batched=<n>` and the restore's split note says `batched <n>` layers. The same bytes |
| `SAGUARO_PARK_NUMA` | off (opt-in) | X3: a parked conversation's fresh 16 MiB K/V segments get their NUMA placement set before their first touch (the parking thread's node), and the parked-block pool tags each block with its pages' node and hands a taker a same-node block when it has one - parked bytes stop sitting on the socket the restore does not read from. Linux multi-node only; a single-node box says so at startup. INFO `sess_event=parked` adds `sess_blocks=<takes>/<local>/<binds>` with it on. Bytes never move once resident; the same bytes |
| `SAGUARO_RAM_PRESSURE` | REMOVED (p3-foreign-pressure) | PLAN-bl31's staged host-RAM response is replaced by the same ONE foreign-pressure path (MEM-9): the `pressure` thread samples the host - `/proc/pressure/memory`'s some avg10 over 10 and MemAvailable under the cgroup limits (Windows: the commit left) - with the process's own PINNED host bytes counted in the floor check (they cannot swap - the real OOM risk), and below the floor (2 GiB by default) the serve loop gives back in the plan's item A order, never refusing and never ending a running answer: (1) the expert RAM tier gives way (the table's rank 5 through the Broker; its bytes are re-read from disk later - the prompt path reads them from the pack, decode stays alive; the experts the setup ranked resident are never given), (2) idle conversations park to disk (the session dir holds them), (3) a growing conversation's NEW K/V host copy goes to ordinary swappable memory instead of pinned (the arena's chunks stay pageable and stage through the bounce ring - slower, alive). Take back when the pressure ends (30 s of calm): the tier grows back rate-limited, new K/V host copies pin again. Every step logs one `mem.host_give` line; the pause's cause, bytes and seconds ride `sched.resume` + the INFO keys `fp_host` / `fp_host_want_bytes` (/metrics' engine section). The bl31 stage ladder's conversation-cache hold and PLE shrink have no counterpart in the new order (the plan's replacement); the cache's own budget rule (park_policy) is unchanged |
| `SAGUARO_QFN_PREFETCH` | off (opt-in) | X2: decode copies the next layers' likely experts over the idle link into the Foresight ring while ONE conversation decodes (exact on and off); `SAGUARO_QFN_PF_RING` slots a layer (2), `SAGUARO_QFN_PF_AHEAD` layers deep (1), `SAGUARO_QFN_PF_LANE=0` guesses from the router's picks and the profile heat instead of the CPU lane's plan on one card |
| `SAGUARO_PREFILL_HELP_MULTI` | off (opt-in) | X4: on a layer split the idle neighbour card streams and computes a share of a multi-chunk read's experts (its own, batched or queued reads); one INFO line names whether it runs and why not |
| `SAGUARO_YARN_ELASTIC` | on for a YaRN config since PA9 (`0`: off) | with `--rope-scaling yarn`, the native rope and indexer kernels and INT8/K8V4/FP16 K without a rotation: a conversation runs plain RoPE until a request of it passes `--yarn-orig-ctx` tokens (`SAGUARO_YARN_ELASTIC_THR` overrides), then reads the YaRN table - short chats never feel the extension, so their tokens differ from the always-YaRN run's by design. The setup wrote `=1` on every config; since PA9 the engine itself defaults it for a YaRN config (a none/linear rope run is not told about it unless `=1` asks) |
| `SAGUARO_API_KEY` | unset (no key; a warning on a network-reachable server) | the keys the server accepts, several comma-separated; the config's `"api_key"` is the same (only the config can give a key a priority - see *A key's own priority* above) |
| `SAGUARO_ALLOW` | unset (every client `--host` reaches) | the client networks the server answers (CIDR or addresses, comma-separated); the config's `"allow"` and `--allow` say the same. Loopback is always let in |
| `SAGUARO_ENGINE_READY_S` | 900 | how long an engine start may take before the server ends it (the next request tries again); 0 waits for ever, as before. The config's `"engine_ready_s"` sets the same |
| `SAGUARO_VISION_READY_S` / `SAGUARO_VISION_ENCODE_S` | 300 | the picture encoder's start wait and its wait for one picture, same rule |
| `SAGUARO_ENGINE_STALL_S` | 90 | an engine that prints nothing and moves no bytes of I/O for this long is not slow but frozen: it is ended and the next request starts it again; 0: off; needs psutil |
| `SAGUARO_NAN_GUARD` | on | the engine: a verify window whose head logits held a NaN or an infinity (#879) - the window's tokens are not emitted, the request ends with an error (`DONE ... nonfinite`; a batch slot's `BDONE ... nonfinite`), one log line names the window and position, and every state that may carry the poison is dropped so the next request reads its prompt from token 0. The server sends a request that had produced nothing once more and ends one that had started. The check rides the window's own sync (the kernel writes one word per 1/16th of a row beside the greedy pick), so a clean run pays no extra wait and the tokens are the same; a faulting request goes from garbage tokens to this error. `0` = off (the kernel is not recorded) |
| `SAGUARO_NAN_INJECT` | unset | debug (#879): the windows (counted from 1 over the process) the guard reports as non-finite without a GPU fault - the whole nonfinite response (the request's error, the state drop, the server's retry) tested on a healthy card |
| `SAGUARO_WATCHDOG_S` | 60 | the Qwen engine (`saguaro-qfn`; the GLM engine's row above defaults 180): a request that finishes no prompt layer, no verify window and no token for this long has hung, even with a thread spinning (issue #29) - the engine writes a bounded stall report (the stage and how long, the layers served since the last finished step - 0 = stopped, more = slow - the VRAM free when the request began, the pool's and the window's own diagnostics twice, 2 s apart, the process's memory; on Windows also `strata-stall-<pid>.dmp`, every thread's stack: attach both to an issue), releases the GPU's spin waits and ends; the request gets an error and the next request starts it again. A step that is slow but moving is not hung: see `SAGUARO_WATCHDOG_IO_S`. `0` = off |
| `SAGUARO_WATCHDOG_IO_S` | 10 x `SAGUARO_WATCHDOG_S` (0: none) | the engine: the all-in allowance of a request the watchdog would otherwise have ended while the file tier is still being read (major faults or bytes read advance - slow storage or low RAM: a prompt layer whose experts are re-read from the pack can take minutes with the heartbeat standing still, #1407); past the allowance, or once the tier has been idle 10 s, the watchdog ends the engine as above. One line says the waiting started |
| `SAGUARO_LOG_ASYNC` | on | the Qwen engine (`saguaro-qfn`): its stderr is a pipe into a bounded queue of whole lines (1024 lines of 1 KiB, a longer line cut and marked) that two threads carry to the real stderr, so a log write copies a line and returns however the reader is doing - a tee under a rate-limited journal, or any stalled reader, costs dropped lines instead of a GPU step waiting on the log (QEngine's `QE_LOG_ASYNC`, its issue #32, where the stall ended the process at a slot hand-off). A full queue drops the oldest line and one line says how many; the lines' order is kept. The protocol is on stdout and never touches the queue, and a crash's own stack trace is written past it. The exit paths flush (the watchdog before its abort, the engine's `_Exit` sites, `atexit`); a hard kill can lose the queue's last lines. `0` = the synchronous stderr exactly as before |
| `SAGUARO_START_RETRIES` | 3 | a start that dies at once inside the GPU runtime with none of the engine's lines (ROCm's `hsa_exception` class) is tried again after a short wait; 0: never |
| `SAGUARO_ADMIT_SHORT_FIRST` | unset (off) | with batch slots, new requests take the control lines (one prompt read at a time) short first: at most N tokens goes before longer ones, and a longer one counts as short once it waited `SAGUARO_ADMIT_MAX_WAIT_S` (30) |
| `SAGUARO_KEEP_LEFTOVERS` | off | before a start the server ends engines a lost earlier server left holding the GPU and the memory (checked by PID, start time and command line); `1` leaves them alone |
| `SAGUARO_REQUEST_LINES` | off | `1`: one stdout line per finished request, from the engine's own summary line in its log |
| `SAGUARO_BATCH_TRACE` | off | the server's own trace: one more line per batch slot step, for reading a stall's queue |
| `SAGUARO_BATCH_TELEMETRY` | off | the engine prints its per-window batch telemetry; the config's `"batch_telemetry"` is what normally sets this |
| `SAGUARO_GDN_CONV_FUSE` | off | qe5 (the k5 QEngine survey's idea 6): DeltaNet decode's causal conv + SiLU run inside the qkv in-projection's epilogue - `gdn_qkv_conv_silu` (`engines/qfn/src/kernels/cuda/gdn_conv_fuse.cu`) accumulates each output row with the same warp-collective row function its standalone GEMV uses, then lane 0 applies the conv step and the SiLU, so the conv kernel, its DtoD copy into `b.h` and the SiLU pass leave the LEGACY decode path: one launch per GDN layer where there were three (the survey: ~70-100 us a step on T4, relatively more where launch cost weighs more - P40, HIP). BITWISE the unfused sequence - the conv and silu expressions are the standalone kernels' own, shared through `gdn_conv_dev.cuh`; `fusions_parity` checks the output AND the slid conv state bitwise on a card over all four `attn_qkv` side kinds, and `gdn_conv_fuse_test` (CPU) pins the expressions. Only the legacy path: the native/BF16 projections and the `fused_pre` / `native_gdn` paths keep their kernels, and the batch/verify path has its own conv and its own `SAGUARO_FUSE_CONVAB` fusion. The engine says `saguaro gdn-conv-fuse:` when it took effect. The card A/B (T4 + P40 solo and n4 step time; the RX 9070 XT via `tools/hip_syntax_check.py` then the same A/B) is what turns a card on - REPORT-qe5-deltanet-conv-fuse.md lists the runs |
| `SAGUARO_ROUTER_SPLITK` | off | qe7 (the k5 QEngine survey's idea 10): a batch window's router projection split over its inner dimension - the reduction axis (n_embd) cut into 2 (`=2`) or 4 (`=4`) ranges, each (expert, split) pair its own block, the partial sums combined in split order (`engines/qfn/include/saguaro_qfn/kernels/splitk.hpp`), so more of the machine works on the small matrix while 8-16 conversations decode together. The combine reorders the sum: at a near-tie the pick can move, so the tokens are not guaranteed the unsplit run's - the card A/B with the KL harness (T4 + RX 9070 XT at `--batch 8`; REPORT-qe7-router-split.md lists the runs) is what turns a card on, and the CPU side of the policy is `splitk_test`. The aux fusion (SAGUARO_LFUSE's shared-expert gate riding the projection) does not ride the split - the gate takes its own path. Anything but 2 or 4: off |
| `SAGUARO_ROUTER_P40` | gone - the setting `router_p40` (settings-1311-env-to-toml) | The env switch no longer works (the 1.4 env ban, CFG-2): the P40 router is the user-settings table's `router_p40` - a decode window's router projection, the experts' q8_1 image of its input, the top-k and the all-resident plan in one launch (16 warps a block by default; `8` - eight warps, 33 blocks; `0` - the four launches). Bitwise the four launches it replaces. Qwen4-35B-A3B's shape (256 experts, 8 picks), up to 8 rows; a router LoRA, a routing prior or margin and profiling keep the four launches. `SAGUARO_ROUTER_P40_DRY` became `router_p40_dry` (the dry block; true by default) and `SAGUARO_P40_SHGATE` became `p40_shgate` (the shared expert's gate row with the launch; true by default) |
| `SAGUARO_ROUTER_P40_DRY` | gone - the setting `router_p40_dry` (settings-1311-env-to-toml) | The env switch no longer works: `router_p40_dry` (true by default) - one more block runs the launch's tail early on scratch memory, only to bring its code into the instruction cache; false: no such block, the same output |
| `SAGUARO_P40_SHGATE` | gone - the setting `p40_shgate` (settings-1311-env-to-toml) | The env switch no longer works: `p40_shgate` (true by default) - the shared expert's gate row is computed in the router's launch and applied by the combine kernel; false: the gate keeps its own launch, the same output |
| `SAGUARO_GDNAB_SPLITK` | off | qe7, the same inner-dimension split for the GDN a/b gates of a window of 2 or more rows - the BF16 rows, or Qwen4's Q8_0 `ssm_beta_alpha`: the reduction axis cut into 2 or 4 ranges, one warp per (row, split), the partials combined in split order and the sigmoid / softplus epilogue applied in the reduce, so more of the machine works while the few blocks the unsplit kernel launches (2 * ssm_v_heads of them) wait on the weight read. A one-row window keeps the single launch. The same reordering, the same card A/B and KL-harness gate as `SAGUARO_ROUTER_SPLITK` |
| `SAGUARO_ROUTE_WIN` | off (`=1`; a gfx906 build keeps the window router on, `=0` the one way off) | the window router (Strata #3476's `STRATA_ROUTE_WIN`, ported): a router the native one does not take - any `(n_expert, k)` but the compiled shape's, a pruned Coder's fewer experts say - gets the whole verify window's rows in ONE multi-column BF16 projection and ONE n-token top-k per layer (`moe_route_window`) instead of a launch pair per token. Bitwise the per-token calls by construction - the same projection kernel per column, the same top-k kernel per row (`route_window_parity` checks it on a card; `route_window_test` the gate's CPU side) - so the tokens are the per-token router's whatever the window's shape. It runs under `--native` (the batched projection's contract), and a native-shaped model (Qwen4-35B-A3B's 256x8, Flash-Next's 512x10) routes through the native router's multi-row launch instead - the switch then says so at startup, one line naming why it is not taken. Upstream measured +9 % decode on a gfx1201 R9700 (Coder IQ1_M, `--spec 4`) and Strata's strata-qwen4 README +11 % on an RX 9070 XT / +8 % on an RX 7900 XT (Qwen4-35B-A3B, identical output); not repeated on our stack, so the default moves only after the card A/B (house rule). The start says `route window: ACTIVE` with the model and the card when it runs - the card test's proof. `SAGUARO_ROUTE_PER_TOKEN=1`: the per-token calls |
| `SAGUARO_LAYER_PAUSE` | on | P125j: a QFN prompt read a priority cut (or a cancel) catches mid-chunk finishes the current LAYER, keeps that chunk's residual rows with the conversation and ends as a cut read; the next request of the same prompt goes on at the saved layer (its lower layers' K/V for the chunk is already written; the rows park with the conversation and never reach the session dir). Since P125m this covers `--batch` too: the read on the concurrent reader thread (and on a `--layer-split` pipe's head stage) takes the same pause, the DONE carries `paused_layer`/`paused_chunk`/`paused_at`, the INFO batch line says `layer_pause=1` and the server cuts batch reads with it. `0`: the plain between-chunk stop, exactly as before |
| `SAGUARO_SLOT_SOLO` | on | when a request replaces the conversation the main context holds, that conversation is not parked (copied out) if a batch slot already holds it - the slot is the copy, and a re-park would only be overwritten by the next turn; `0`: park as before |
| `SAGUARO_BATCH_WRAP_SPILL` | off | the tokens the engine ran past a thinking budget's stop join the wrap-up under `--batch` too, so the continuation extends what the slot holds instead of reading it again; read from the server's environment and from the config's `"env"` alike |
| `SAGUARO_MAX_BODY_MIB` | 256 | the most a request body may hold: larger ones are answered 413 before they are read; 0 or an unreadable value: the default |
| `SAGUARO_HTTP_BACKLOG` | 256 | the listen backlog (socketserver's own 5 reset early clients in a 30-40 client burst; the requests wait in the server, not the kernel) |
| `SAGUARO_ENGINE_NICE` | +5 on Linux where the desktop is drawn by a built-in Radeon APU, 0 elsewhere | the nice value the engine starts with, so the compositor competes with its spinning CPU pool; `0`: off (also on any PC without such a chip) |
| `SAGUARO_LOG_TIME` | on | every line the server and the engine print starts with the date and time, and a request line names its request, conversation and slot; `0`: off; the config's `"log_time"` is the same |
| `SAGUARO_LOG_CLIENT_META` | off | a NEW conversation logs once what the client sent beside its prompt - the session headers (`x-session-affinity`, `X-Session-Id`, `x-parent-session-id`, `X-Title`), the User-Agent and the body's `prompt_cache_key` / `user` / `metadata.*` (Anthropic's `metadata.user_id` included), each value shortened, never the prompt's text - the fields the Monitor's conversation labels are read from; never logged per request, and never unless set |
| `SAGUARO_CACHE_CLEAR_API` | off | the server: `POST /v1/cache/clear` (Basalt #2576's shape - the ops idea for the long-running serve), emptying this server's conversation cache while the engine runs: the Conversations rows and the client sessions' records go (the labels' sidecar, kept between starts, stays; the next turn re-labels under its rule), a row with a turn running stays and is counted. The answer carries what was cleared, what stayed in flight and what the engine still held (`engine_held` - the slots' K/V goes on the engine's idle policy and the session folder on its cap; no wire command from the server forces either). `1` = on; without it the endpoint answers 501 naming this switch |
| `SAGUARO_DEBUG` | off | echo the MCP servers' stderr to the console, and keep every generated id of a request (the raw model text a parse problem ate) |
| `SAGUARO_HOME`, `SAGUARO_PROFILE_DIR`, `SAGUARO_INSTALL_DIR`, `SAGUARO_RUNTIME_DIR`, `SAGUARO_STATE_DIR` | the install's own folders | move one of Strata's per-user folders; the file-repair checks treat everything inside one as the user's own |
| `SAGUARO_COMPONENTS_DIR` / `SAGUARO_ENGINE_BACKEND` | the install's components / the detected GPU's | the folder of engine-component packages; name the backend (cuda, hip, ...) instead of the one the GPU detection picks |
| `SAGUARO_REQUIRE_SIGNED_COMPONENTS` | off | refuse an unsigned or unverifiable engine package instead of taking it; `SAGUARO_UPDATE_TRUSTED_KEYS` names a file of extra feed public keys (the owner's documented override, said when in effect) |
| `SAGUARO_NO_ACQUIRE` | off | forbid the auto-acquisition of components and models for the whole process: the missing thing raises with the explicit command that gets it |
| `SAGUARO_HIPBLASLT_TABLE` | auto | AMD: use the engine package's measured hipBLASLt kernel tables - `off`, `on`, `auto`; the config's `"hipblaslt_table"` is the same; the server resolves the choice and passes the table's path to the engine as `SAGUARO_HIPBLASLT_TUNING` (nobody sets that one by hand). The engine loads a table only when its header names the card's architecture family and the installed hipBLASLt's exact version (the number is `hipblasLtGetVersion`'s: 1.1.0 -> 100100, what ROCm 7.1 reports; 1.2.2 -> 100202; 1.5.0 -> 100500); both header spellings load - the engine's `STRATA_HIPBLASLT_TUNING_V1` and the `tools/hip` tables' `MAYA_HIPBLASLT_TUNING_V1` (the dual-read, docs/design/arch14/legacy-names.md) - and a table is calibrated per card with `tools/hip/tune_hipblaslt` (its Qwen4 shape list is `gemm_autotune.hpp`'s `sweep_shapes`, the Qwen4 set). On gfx1201 "auto" does not use a table (the answers can differ in the last digits from plain hipBLAS); `on` asks for it |
| `SAGUARO_GEMM_AUTOTUNE` | off | `1`: at the first start, measure this card's GEMM variants over the engine's dense-projection shapes and write the winners to `gemm-autotune.txt` in the config's var dir (the folder `--session-dir` is under; beside the expert profile when no `--session-dir` is set), keyed by a GPU + driver + build fingerprint (a table measured on another card / driver / build is refused and re-measured); later starts reuse it and the dispatch runs the measured winner. CUDA measures the one choice the card's default policy leaves (BF16: cuBLAS's BF16 call against the FP16 tensor-core route on 7.0-7.4; FP16: the FP16 call against the FP32 route on a pre-sm_75 Pascal build where the two agree bitwise); AMD measures hipBLASLt solutions against the plain hipBLAS call. Off by default: the sweep changes which kernel answers a shape (across machines the answers can differ at near-ties - the reason the shipped hipBLASLt table was held back), so it waits on the manager's card A/B (P40 sm_61, gfx1201 - a card batch run on mortar / Paul, not this tree); see REPORT-qe3-gemm-autotune.md |
| `SAGUARO_WMMA_GEMM` | off | `1`: the RDNA3 / RDNA3.5 / RDNA4 dense prompt GEMMs run on the engine's WMMA kernels (FP16, and BF16 unless `SAGUARO_WMMA_BF16=0`) before hipBLASLt - FP32 accumulation in another k order than hipBLASLt's, so the answers differ at rounding level (the KL gate, `tools/qfn/kl.py`, before any default move). gfx12 (RDNA4) keeps the 64x64 / 16x16 tiles for the shapes below the large regime and hipBLASLt for the large one (T >= 64, N >= 1024, K a multiple of 64): the 128x256 large-tile kernel that took them measured -70 % on an RX 9070 XT before PLAN-wmma-gfx12-fix (rocprofv3 on mortar, 12-15: VGPR 256 + 956 B/lane of scratch - the per-lane live set spilled past the register budget - 150 launches 7.54 s against hipBLASLt's MT128x128x32_MI16x16x1's 0.318 s; a 16K read 3.23 -> 11.06 s) and is off the path; `SAGUARO_WMMA_GFX12_128=1` (opt-in, off by default) puts a 128x128 successor back on those shapes - its per-lane count fits the budget (no scratch) but it is unmeasured, awaiting the card A/B. RDNA3 (gfx1100 / gfx1151) and the 128x128 kernel: unmeasured |
| `SAGUARO_SYCL_BIN` | the launcher's own `build-sycl-aot/strata` | the Intel launcher script is not the engine: the server's feature check reads the real binary this names |
| `SAGUARO_LIFELINE` / `SAGUARO_RUNTIME_PROFILE` | unset | `watcher`: force the portable lifeline path (tests); the profile name goes into the process record of every child |

**Turing (Tesla T4 / RTX 20, compute capability 7.5) tuning switches.** The Turing kernels of PRs #2069-#2223 were
measured on an RTX 2080 Ti and a CMP 50HX; they are bitwise the same tokens, the live 4x-Turing box has run them
through its config's `"env"` since 0.1.45, and since K1 they are ON BY DEFAULT on a compute-7.5 card - `SAGUARO_SM75_PERF=0`
turns the whole series off and they still change nothing on any other card. Each keeps its own switch even where
another one covers it, and the own switch wins over the series in both directions. A row whose sums
change says so; the others give bitwise the same tokens.

| Variable | Default | What it does |
|---|---|---|
| `SAGUARO_SM75_PERF` | on on a compute-7.5 card (K1; the series the live T4 box runs) | `0`: turn the bitwise Turing kernel series off on a compute-7.5 card (`SAGUARO_EMULATE_CC=75` lets a 75-virtual build on a newer card run it - that card takes the series by default too now, so a run that must not have it sets `=0`). The same tokens |
| `SAGUARO_SM75_STACK` | on on sm_75 (K1; the live 4x T4 box has run it via its config's `"env"` since 0.1.45) | `0`: turn the exact speed table off on sm_75 (Flash-Next's UD-Q4_K_XL / Q8_0 packs). It sets `SAGUARO_ADAPT_NOWAIT=1`, `SAGUARO_ADAPT_LAG=2`, `SAGUARO_SIDE_MIXER=2`, `SAGUARO_ATTN_DAILY=1`, `SAGUARO_QSA_ROWS=1`, `SAGUARO_KQ_SPLIT=1`, `SAGUARO_EXPERT_V2K=1`, `SAGUARO_SM75_Q8ROWS1=1` and `SAGUARO_MMQ_DIRECT=1` unless you set one yourself (yours wins either way); drop a member with `NAME=0`, `=1` stays a no-op. The start-up line names what was set. Exact switches, the same tokens |
| `SAGUARO_SM75_Q8G` | on on a 7.5 card (K1) | Q8_0 GEMVs at 2-8 columns on the Turing row kernel (a workgroup stages the activations in shared memory once, a warp per R rows; lane l's chunk is pass m/4 of the exact kernel): bitwise; `0` turns it off. `SAGUARO_SM75_Q8G_MIN_OUT` (2048) is its rule; the rows a warp are pinned to 2 since 1.4 |
| `SAGUARO_KQL` | `3` on sm_75 with the series (K1; the live T4 box runs 3), `0` elsewhere | the K-quant and Q8_0 experts' rows staged into shared memory before the dots (a warp copies P consecutive rows with 16-byte loads, then runs the per-lane dots and the same butterfly sum): `1` gate/up, `2` down, `3` both, `0` off on a Turing card too; `SAGUARO_KQL_GU_P` / `SAGUARO_KQL_D_P` pick the rows a warp, `SAGUARO_KQL_WARPS` 4 or 8 warps a block. Bitwise the same outputs. A HIP build (AMD wave32, gfx11 / gfx12) runs the same kernels - the dots are the compat layer's signed dot4 instruction - with the staged rows pinned inside the 64 KiB LDS a wave32 workgroup may claim (a 16-warp launch that would not fit falls through to the 256-thread kernel, the same bits); it stays `0` there by default until the card A/B clears it |
| `SAGUARO_GDN_KEYHEAD` | on on sm_75 (K1) and sm_80+ | take the GatedDeltaNet recurrence kernel that sm_80+ use (a chunk walked by 64 blocks, the key head staged) on sm_75 as well, with plain copies instead of `cp.async`; it follows the SM count otherwise. `0` off everywhere, `1` also sm_70 (measured there: no). The same bits |
| `SAGUARO_GDN_P40` | on on sm_60 / sm_61 (measured on 2x Tesla P40 only) - the setting `gdn_p40` (env-reads-1313-settings) | The env switch still works (the reader's old-form shim - one notice line when it takes a name the config's "settings" block does not set; the block's value wins when it names the key); the setting `gdn_p40` (a bool; false: that kernel) is the 1.4 home. a decode window's GatedDeltaNet step on a kernel that loads every token's inputs while the head's state is on its way, with two barriers a token and the output norms spread over the row groups. Bitwise `gdn_step_norm_multi_kernel`. `0`: that kernel |
| `SAGUARO_ARGMAX_ROWS_SM70` | on on sm_7x (K1; measured on sm_70, live on the T4 box) | a sm_7x card takes sm_8x's one-block greedy argmax in `sample_tokens` too; `0` keeps the multi-block pick there; sm_90+ have the cluster kernel anyway. The token picked is the same |
| `SAGUARO_BF16_TC` | the card's default: cuBLAS's BF16 GEMM from sm_75 on, the FP16 tensor-core path on Volta, FP32 below sm_70 | `1`: run the BF16 projections (SSM, router, indexer, HC mix, PLE) through the FP16 tensor cores on a card that would not do so by default - `2` forces the FP16 path anywhere for tests; the tensor-core sums round differently than cuBLAS's BF16 GEMM: it changes the answers |
| `SAGUARO_BF16_TC_SKIP` | nothing skipped | under `SAGUARO_BF16_TC`, which of `indexer`, `router`, `ssm`, `hc`, `ple` (a comma list; `none`: nothing) keep cuBLAS's BF16 GEMM, so the selections they feed - which experts, which KV blocks - see the default path's sums; `SAGUARO_BF16_TC_SKIP_INDEXER=1` adds the indexer alone |
| `SAGUARO_MMQ_KQ` | on since PA9 (`0`: the FP16 dequant path) | the K-quant experts' (Q4_K, Q5_K, Q6_K, Q5_1) prompt products through llama.cpp's MMQ int8 kernels instead of the FP16 dequant path: other rounding, it changes the answers; the kernels come from the `saguaro_kq` library beside the engine (without it the experts take the FP16 path and the log says so). The setup wrote `1` on every config, AMD included; since PA9 the engine itself defaults it. `SAGUARO_MMQ_KQ_LAYERS=a-b,c` takes only those layers' experts |
| `SAGUARO_MMQ_DIRECT` | off; on on a compute-7.5 card (K3; the live 4x T4 box's config env has set it since 11-13) | with the MMQ K-quant path (and, for the native packs' nine quants, a pointer-table build - compiled in by CMake's `SAGUARO_MMQ_TAB` option, not an environment setting): the prompt MMQ reads the resident experts in place in their cache slots instead of through a gathered copy, every tile summed in the same order: bitwise the same as gathering; `2`: the guard layout with today's gather (the bitwise A/B reference). Builds without the pointer-table MMQ say so and ignore it. On a 7.5 card `SAGUARO_SM75_STACK=0` turns it off with the whole table; a value you set yourself (including `0`) is always kept |
| `SAGUARO_MMQ_KTAIL` | off | the pointer-table MMQ skips a row's padded K tail of zeros (the launcher logs once, on the first product that has the skipped half); the zeros add nothing, the sums are the same |
| `SAGUARO_MMQ_SWIGLU_Q8` | off | the prompt MMQ fuses SwiGLU into the down product's q8_1 quantize - the intermediate H is rounded per 32 values on its way into the down GEMM: faster, and it changes the answers |
| `SAGUARO_MMQ_DP4A` | off | on Pascal (compute 6.x) cards only, and CUDA builds only: the K-quant and Q8_0 experts' prompt products run on the engine's own int8 dp4a tiles (`engines/qfn/src/kernels/cuda/dp4a_mmq.cu`) - activations quantized to q8_1, weights kept in their GGUF blocks, the products accumulated in int32 with `__dp4a` and FP32 per-group scales (the sm_75 MMQ tiles' tiling with the mma replaced by the one instruction Pascal has): other rounding, it changes the answers; other cards ignore it. **What it replaces is NOT the FP16 dequant path - read this before turning it on.** On a compute-6.1 card (a Tesla P40) the defaults already take those products through llama.cpp's MMQ, which on Pascal is itself an int8 dp4a kernel (`mmq-config-pascal-dp4a.cuh` gives Q4_K / Q5_K / Q5_1 / Q6_K / Q8_0 a Pascal dp4a tile config): the K-quants through `libsaguaro_kq` (`SAGUARO_MMQ_KQ`, on since PA9), Q8_0 through the engine's own instance. So `SAGUARO_MMQ_DP4A=1` trades one dp4a implementation for another and measured about 5x SLOWER - 2x Tesla P40, UD-Q6_K, an 8K read 1260 -> 250 tok/s (issue #13). **Leave it off for K-quant models on a P40.** The FP16 dequant path it was aimed at is what a compute-6.0 card (a P100: `SAGUARO_HGEMM_SM60`, no dp4a for MMQ there), `SAGUARO_MMQ_KQ=0`, or an install with no `libsaguaro_kq` beside the engine takes - there the tiles are the int8 path the sm_61 audit wanted, and the A/B is worth running. The tile's arithmetic is pinned CPU-side by `dp4a_tile_parity` / `dp4a_tab_test` and judged on the card with `tools/qfn/kl.py` |
| `SAGUARO_SM75_EXPERT_MMA` | off | on compute-7.5-and-newer cards, CUDA builds only: a decode/verify window's expert groups of >= 8 entries run their Q4_K / Q5_K / Q6_K / Q8_0 gate/up and down on the card's INT8 tensor cores (`mma.sync` m8n8k16, ~130 TOPS against the dp4a tiles' ~32) - the weights stay in their GGUF blocks, the activations q8_1, every 32-value chunk accumulated in exact int32 with the FP32 per-block scale step after (`engines/qfn/include/saguaro_qfn/kernels/sm75_mma.hpp`); the smaller groups in the same call keep the staged dp4a kernels' bit-for-bit row dot. The float scale step REGROUPS against the dp4a path (the integer side exact and order-free; the header comment says exactly which roundings differ) - it changes the answers, the `SAGUARO_MMQ_DP4A` class, opt-in. `SAGUARO_SM75_EXPERT_MMA_MIN` (8) is the rows threshold; the first fire prints one stderr line (the card, the threshold, the types, the geometry, the capture state) - the card test's proof it ran. The K-quant downs need whole 256-value super-blocks, so a 640-wide FF (Flash-Next's) never takes the branch; HIP/RDNA never does. Pinned CPU-side by `sm75_mma_test`, parity on the card by `iq_multi_parity --sm75-mma`, judged with `tools/qfn/kl.py` |
| `SAGUARO_SELECT_SM75` | off | `1`: compute the sparse-attention block scores with the tiled kernel on compute capability 7.5 and newer - not the warp kernel's bits: the blocks it keeps can differ, so it changes the answers; `SAGUARO_SELECT_SM75_TPC=n` fixes the key tiles per CTA (default: enough CTAs for eight tiles an SM, kept in 1..16; an `n` set by hand runs to 2^20) |
| `SAGUARO_QSA_BESIDE` | 2 (with `SAGUARO_SIDE_MIXER` and `SAGUARO_Q8_SM60`) - the setting `qsa_beside` (env-reads-1313-settings) | The env switch still works (the reader's old-form shim - one notice line when it takes a name the config's "settings" block does not set; the block's value wins when it names the key); the setting `qsa_beside` is the 1.4 home. the query projection that runs beside the sparse attention's indexer launches at most this many blocks an SM, so that the indexer's small kernels find room beside it. `0`: the usual number; the same output |

**Volta (Tesla V100, compute capability 7.0) tuning switches.** PR 1401's three exact Volta paths - the expert rows'
shared-memory layout (mode 8), the interleaved multi-column GEMVs (`mmvq_il_parity` bitwise) and the GR fast path
("V100-SXM2: 50.9 -> 46.7 us a read at T 1, bitwise") - are ON by default on a 7.0 card since K1, awaiting the
manager's card confirmation (the card checks are on his list).

| Variable | Default | What it does |
|---|---|---|
| `SAGUARO_SM70_TABLE` | on on sm_70 (K1; PR 1401, measured on a V100-SXM2) | `0`: keep the CUDA-layout kernels there (expert mode, interleaved GEMVs, GR fast path - one switch for all three); `1` forces them (a no-op now). Every other card is untouched; the same bits |

**Pascal (Tesla P40 / P100, GTX 10; compute capability 6.0 and 6.1) tuning switches.** These are the exact
(SIMT/`__dp4a`, no tensor cores) paths that exist for a Turing or newer card and got an sm_61 twin, so they are
opt-in on Pascal until a P40 measures them - `tools/card_tests/p40_sweep.sh` is that measurement (5 interleaved
on/off pairs per switch, a noise arm, and a KL / rounding-spread gate - a switch joins when it is faster or equal on the card and its output stays within the rounding spread (the KL against the default's within the run-to-run noise), Q8_0 exact); the rest of the Pascal family
(`SAGUARO_Q8_SM60` (on by default, below), `SAGUARO_MTP_Q8_SM60` (on by default, below), `SAGUARO_DENSE_F32` (on by default on sm_61, below), `SAGUARO_PATTN_SM60` (on by default, below), `SAGUARO_GDN_CHUNK`,
`SAGUARO_SM61_TABLE`) needs the pre-Turing build: an engines/qfn build whose `CMAKE_CUDA_ARCHITECTURES` names the sm_60/61/70 archs (CUDA 12.x) - a supported tier since 1.2.5, no extra flag - and is
described in `docs/DIVERGENCE.md` items 14 and 4.

| Variable | Default | What it does |
|---|---|---|
| `SAGUARO_SM61_DEFAULTS` | on | `0`: turn the sm_61 (`nv_default_env()`'s `mj == 6 && mn == 1`) switch table off, as `SAGUARO_SM86_PERF` / `SAGUARO_SM60_PERF` do theirs and `SAGUARO_SM75_STACK=1` turns theirs on. The table holds `SAGUARO_PATTN_SM60` and `SAGUARO_DENSE_F32` (both measured on a P40) plus the staged / decode-once expert family - `SAGUARO_KQ_SPLIT` and `SAGUARO_EXPERT_V2K`, two of the sm_75 table's expert rows (bitwise the per-entry kernels, dp4a native on sm_61, Qwen4's 2048 / 512 shape in their gates; the P40 A/B - each switch off alone - has writing neutral, so they stay). `SAGUARO_SM61_EXPERT_GRP` joined it in 1.3.10 (issue #16's grouped dp4a expert kernel; token-identical since 1.4 - see its row below). The sm_75 table's third expert row `SAGUARO_SM75_Q8ROWS1` left this table in 1.3.11: the same A/B has the rule off at +1.1 to +3.3 % writing (reads within ~1 %), so on a P40 it is opt-in again. `SAGUARO_TSUM` joined it in 1.3.11 (issue #16, 2 x P40 UD-Q6_K: writing +0.4 to +1.8 %, 4 chats +4.5 %, reads flat; the sums in another order, bench text identical) - `dev_class()` still reads `SAGUARO_SM75_Q8ROWS1` on sm_6x; `tools/card_tests/p40_sweep.sh` fills the rest and the start-up line names what was set. Since 1.3.13 also `SAGUARO_SIDE_MIXER=2` (PR #22; Paul's P40 UD-Q4_K_XL: one chat +1 to +3 %, two chats +1 to +7 %, reads equal, the same output). |
| `SAGUARO_PATTN_SM60` | on on sm_60 / sm_61 (1.3.2; issue #4, 2 x P40, Qwen4 Q8_0: reads +4.4 .. +5.8 % from 2K to 41K tokens, writing unchanged) | the prompt path's sparse attention on the sm_6x score / value kernels instead of the decode kernels 32 queries at a time - bit for bit the same output (`qsa_pattn_parity`), int8 K/V, pre-Turing CUDA build only; `0` keeps the decode kernels. The engine says `saguaro pattn: SAGUARO_PATTN_SM60=1` when it took effect |
| `SAGUARO_DENSE_F32` | on on sm_61 (1.3.8; issue #14, 2 x P40, Qwen4 UD-Q6_K: 8K reads 1295 -> 1328 and 32K 1433 -> 1511 tok/s, +4-5 %, identical greedy answers) | the prompt path's dense projections' FP16 GEMMs run as `cublasSgemm` on exact FP32 copies of the FP16 operands instead of cuBLAS's FP16-operand call, which on Pascal answers most chunk sizes with its slow `maxwell_sgemm_fp16_64x64`. Only the shapes `dense_f32_min_t` lists take it (Qwen4's 8192x2048 from T 640, 4096x2048 from 768, 2048x4096 from 8192 - issue #16's 2 x P40 speed table, which also keeps the bitwise side; the Flash-Next shapes keep issue #14's 256 / 512 / 4096), and only in a pre-sm_75 CUDA build (`SAGUARO_PRE75_BUILD`). The bitwise equality belongs to the cuBLAS build, so `gemm_f32_parity` - which now covers the Qwen4 shapes under their own geo - is the check to run on your box; `0` keeps the FP16 call, and `SAGUARO_SM61_DEFAULTS=0` takes the whole table off. The engine says `prefill gemm: the dense projections' FP16 GEMMs run as cublasSgemm on FP32 copies` when it first takes |
| `SAGUARO_SM61_DENSE_MMQ` | off (opt-in; sm_61, a pre-sm_75 CUDA build) - the setting `sm61_dense_mmq` (env-reads-1313-settings) | The env switch still works (the reader's old-form shim - one notice line when it takes a name the config's "settings" block does not set; the block's value wins when it names the key); the setting `sm61_dense_mmq` (a bool) is the 1.4 home. the prompt path's Q8_0 dense projections (Qwen4's qkv / query, gate and output shapes; chunks from 256 rows) through llama.cpp's int8 MMQ (dp4a) instead of a dequantize and an FP32 product: the prompt read +12 to +15 % on 2x Tesla P40 (UD-Q4_K_XL, UD-Q6_K; 8K to 134K tokens). **Not token-identical**: the activations are rounded to q8_1, as decode rounds them, so greedy answers can differ. It works with `SAGUARO_Q8_ONE_COPY` (the blocks are rebuilt in the dequantization scratch) and takes 18 KiB of VRAM a card. Decode is unchanged |
| `SAGUARO_SM61_DENSE_MMQ_SKIP` | empty (skip nothing) - the setting `sm61_dense_mmq_skip` (env-reads-1313-settings) | The env switch still works (the reader's old-form shim - one notice line when it takes a name the config's "settings" block does not set; the block's value wins when it names the key); the setting `sm61_dense_mmq_skip` is the 1.4 home. a comma-separated list of tensor classes that stay on the FP16 dequantize + cuBLAS route instead of `SAGUARO_SM61_DENSE_MMQ`'s int8 MMQ - the review's KL arms: leaving a sensitive class out shows whether it is what moves the answers. A class is a tensor role (the name's component before `.weight`: `attn_q`, `attn_k`, `attn_v`, `attn_output`, `attn_qkv`, `attn_gate`, `ssm_out`, ...), a merged GGUF tensor the engine splits into views (`attn_qkv_gate` -> `attn_qkv` + `attn_gate`, `ssm_beta_alpha` -> `ssm_beta` + `ssm_alpha`, `hc_*_down_inject` -> `*_down` + `*_inject`), or a group word (`attn` / `ssm` / `hc` / `ffn` match every role under them, `shexp` the three `ffn_*_shexp`). Matching is on the whole role, so `attn_q` never catches `attn_qkv`. Empty (the default) skips nothing - every eligible Q8_0 dense projection takes the MMQ as before - and the engine names the list once when it first runs. The HIP prompt MMQ (`SAGUARO_DENSE_MMQ`) honours the same list under `SAGUARO_PREFILL_MMQ_SKIP` (the setting `prefill_mmq_skip`, same shim), so the two arms are tested the same way |
| `SAGUARO_Q8_SM60` | on on sm_60 / sm_61 (PA9; the setup has written `1` for all-sm_6x PCs since 0.1.45, `tools/qfn_fit.py` `PASCAL_ENV`, and since PA9 the engine itself defaults it on a Pascal card, so a hand-made config keeps it) | every Q8_0 dense matrix and the head get the packed planes and the decode GEMVs run the Pascal kernel (`q8_sm60.cuh`) instead of the exact kernels: **not bitwise** theirs (the Pascal kernel sums in another order; float rounding only, the int8 dots are exact - `q8_sm60.cuh`), so the KL/greedy check on a Pascal card is the manager's open card check. `0`: the exact kernels; `1` forces it on any card for tests. The engine says `saguaro q8 sm60:` when it took effect |
| `SAGUARO_MTP_Q8_SM60` | on on sm_60 / sm_61 (PA9; with `SAGUARO_Q8_SM60`) | the MTP drafter's own Q8_0 matrices (the draft head's subset, the projections) on the Pascal GEMV too; the drafts differ in rounding only, the replies do not depend on the drafts. `0` off, `1` forces on any card; with `SAGUARO_Q8_SM60=0` the packing declines and the drafter keeps the GGUF layout |
| `SAGUARO_Q8_ONE_COPY` | Qwen4-35B-A3B only on CUDA (with `SAGUARO_Q8_SM60` on); off on HIP (AMD) - `1` asks for it there | one copy of an eligible Q8_0 dense matrix: only the packed planes go to the GPU and every reader (the decode GEMVs, the prompt's dequant) takes them - Qwen4 on a P40 keeps 860 MiB more for experts, bitwise the same answers. Qwen3.8-Flash-Next keeps both copies until its one copy is fixed (on a P40 it changed the answers). `0`: both copies on every model; `1`: one copy on any model (tests). On a HIP build (AMD) it is opt-in only: `1` with `SAGUARO_Q8_PACKED` on (the gfx12 default) puts the eligible dense Q8_0 matrices up as their packed planes alone, so 1.3.7's second packed copy (+510 MiB on mortar's RX 9070 XT, 264 expert slots) is not made; the decode GEMVs read the planes through the packed kernel and the prompt's dequant through the planes kernel, bitwise the two-copy layout's outputs (the proof: REPORT-gfx12-q8-onecopy.md; the card check is the manager's). The prompt path's quantized MMQ (`SAGUARO_DENSE_MMQ`, HIP-only) reads the GGUF layout with no planes reader, so while it is `1` every matrix stays two-copy. The engine says `saguaro: Q8 one-copy:` at load |
| `SAGUARO_HC_P40` | gone - the setting `hc_p40` (settings-1311-env-to-toml) | The env switch no longer works: `hc_p40` carries it - "auto" (the default; on on sm_60 / sm_61, measured on 2x Tesla P40 only, when the packed copies fit without shrinking the expert cache below every expert - off, said in one load line, when they would not), "on" (forced), "off" (the GGUF-layout read). Qwen4-35B-A3B's hyper-connection projections (Q8_0): a second copy of their weights in the order the kernel's lanes read them, so one load brings 16 bytes (`down`) or 8 (`up`), and the reduction as one launch of its own. Bitwise the GGUF-layout kernels' values. Takes about 9 MiB of VRAM a layer: auto keeps the copies only while the expert cache still holds every expert with them (the auto sizing gives them back when it would not - a card where every expert does not fit anyway must not lose cache slots to them, and the experts that fall out can change the text). The engine says `hc_p40:` with the size when it took effect |
| `SAGUARO_QKV_PACKED` | gone - the setting `qkv_packed` (settings-1311-env-to-toml) | The env switch no longer works: `qkv_packed` carries it - "auto" (the default; on on sm_60 / sm_61 with `SAGUARO_Q8_SM60` on, measured on 2x Tesla P40 only, when the packed copies fit without shrinking the expert cache below every expert - off, said in one load line, when they would not), "on" (forced), "off" (the GGUF-layout kernel). The merged `attn_qkv` / `attn_gate` views (Q8_0) get packed planes for the decode too, with a kernel that keeps the GGUF-layout kernel's order of additions: bitwise its values, unlike `SAGUARO_Q8_SM60`'s own kernel. The prompt path keeps reading the GGUF rows, so this is a second copy: about 19 MiB of VRAM a layer, under the same expert-cache gate as `hc_p40`. The engine says `qkv_packed:` with the size when it took effect |
| `SAGUARO_HGEMM_SM60` | on on sm_60 (Tesla P100; p100-sm60, not yet run on a P100) | the prompt path's FP16 GEMMs (the dense projections, and the routed experts - see `SAGUARO_PREFILL_MMQ` below) as cuBLAS FP16-compute GEMMs on GP100's double-rate HFMA2: FP16 sums over K chunks of `SAGUARO_HGEMM_SM60_KC` values (512; a smaller power of two when K needs it), each chunk added in FP32, a chunk whose FP16 sum overflowed recomputed in FP32. Not the FP32-accumulate call's bits (`gemm_h16_parity` measures the error, `docs/P100-TESTING.md` the KL); `0` keeps the FP32-accumulate call; `force` runs it on any CUDA card (a correctness test: a P40 runs FP16 at 1/64 rate). The engine says `prefill gemm: FP16 GEMMs on HFMA2` when it took effect. When every card is a P100 and this is on, the routed experts' prompt products take the FP16 route instead of MMQ (sm_60 has no dp4a for MMQ's int8 dots): `SAGUARO_PREFILL_MMQ=1` keeps MMQ, and the engine says `prefill: the routed experts' prompt products take the FP16 route` |
| `SAGUARO_SELECT_SM60` | on on sm_60 (Tesla P100; p100-sm60, not yet run on a P100) | the sparse-attention block scores (the prompt path's QSA selection) on a tiled HFMA2 kernel: rows scaled by powers of two, FP16 sums over 16 products added in FP32. Not the warp kernel's bits - the blocks kept can differ at near-ties (`qsa_select_bench --parity` with `QSA_BENCH_FAST_BAR`); `0` keeps the warp kernel; `force` runs it on any CUDA card below sm_80 (a correctness test). The engine says `qsa select: HFMA2 scorer` when it took effect |
| `SAGUARO_ATTN_V3` | Turing, on by default with the series (K1) | `1`: the INT8 decode attention on the reduced-shuffle kernel (`attn_chunk_q8_v3_kernel`), on any CUDA card including the pre-sm_75 ones, where it replaces PR #540's `attn_chunk_kernel_pre75`; `0` keeps the default kernel (on Turing, `0` wins over the series; `SAGUARO_SM75_PERF=0` turns it off there). The kernel is pure SIMT FP32 with the same operands in the same order, so the tokens are the same and the engine says `saguaro attn-v3:` when it took effect |
| `SAGUARO_SCORES_P40` | gone - the setting `scores_p40` (settings-1311-env-to-toml) | The env switch no longer works: `scores_p40` (true by default - on on sm_60 / sm_61, measured on 2x Tesla P40 only) carries the sparse attention's block scores of a decode window on a kernel where a thread keeps one query head in registers and adds its partial sums in the warp butterfly's order by itself; false: `block_scores_multi_kernel`. Bitwise the same |
| `SAGUARO_TOPK_P40` | gone - the setting `topk_p40` (settings-1311-env-to-toml) | The env switch no longer works: `topk_p40` (true by default - on on sm_60 / sm_61, measured on 2x Tesla P40 only) carries the block top-k of a decode window with one read of the scores instead of six: a bound from 1,024 samples, the candidates above it kept in shared memory, the radix threshold over those. The same ids, ties included; too many or too few candidates take the six reads in the same launch; false: the six-read kernel |
| `SAGUARO_ATTN_P40` | gone - the setting `attn_p40` (settings-1311-env-to-toml) | The env switch no longer works: `attn_p40` (true by default - on on sm_60 / sm_61, measured on 2x Tesla P40 only) carries Qwen4-35B-A3B's int8 decode attention (the chunk pass): the cells' scales and rows staged once a block, the query kept in registers, eight cells' bytes a load; false: `attn_chunk_kernel_pre75`. Bitwise the same; another head layout keeps that kernel |
| `SAGUARO_ARGMAX_ROWS_SM61` | off | a sm_6x card takes sm_8x's greedy row argmax in `sample_tokens` too (the pick over several blocks of one row, bitwise the one-block kernel's; the twin of `SAGUARO_ARGMAX_ROWS_SM70`, which does this for `major == 7`, and honoured for `major == 6` as that one is for `major == 7`). The token picked is the same, and the engine says `saguaro argmax-rows-sm61:` when it took effect |
| `SAGUARO_SM61_Q8ROWS1` | off | sm_6x takes sm_86's dense Q8_0 GEMV rule of one row per block at `n_out >= 2048` (the twin of `SAGUARO_SM75_Q8ROWS1`; each row keeps its own partials and reduction, so every output is the same bits). `dev_class()` also reads `SAGUARO_SM75_Q8ROWS1` on sm_6x, but the `SAGUARO_SM61_DEFAULTS` table no longer sets it (1.3.11: the P40 Q8_0 A/B has the rule off at +1.1 to +3.3 % writing, reads within ~1 %), so on a P40 the rule is opt-in - by `SAGUARO_SM61_Q8ROWS1=1` or an explicit `SAGUARO_SM75_Q8ROWS1=1` (the sweep's `SAGUARO_SM61_Q8ROWS1=1` arms and this row's log line are unchanged). It overlaps `SAGUARO_Q8_SM60=1`, which the setup writes for all-sm_6x PCs and which runs the packed Pascal kernel instead of these kernels: with the packed kernel on, this switch only covers the shapes it declines, so bench the two together. The engine says `saguaro q8rows1 sm61:` when it took effect |
| `SAGUARO_SM61_Q8IL` | off on sm_61 (1.3.6) | Q8_0 joins the interleaved multi-row (IL) family on the P40: a verify window's 2..8 batched decode rows (the decoding chats + MTP draft rows) of a Q8_0 projection or the head load each weight block once and `__dp4a` it against every interleaved column instead of each row running its own mat-vec - bitwise the per-row kernel's outputs (`q8il_rows_test` off-card, `mmvq_il_parity`'s Q8_0 cases on the card), so its rows-a-warp table cells are speed alone (retune with `mmvq_il_parity --bench --emit-table`) - but the per-row kernel is not always what the default runs, and **`=1` is not token-identical to the default**: on Pascal with `SAGUARO_Q8_SM60` on (the default), every registered Q8_0 key whose shape `q8sm60::launch` takes runs the Pascal packed kernel, and its per-32 products are added in another order than the exact kernels' (`q8_sm60.cuh`: "outputs are not bitwise theirs"). The head - a Q8_0 `output.weight` packed as a separate copy with its GGUF layout kept (`native_head.cpp:82-83`), so not a one-copy key and not declined - takes the IL kernel at T 2..8 while the default runs the Pascal kernel: last-bit head logits can flip a greedy argmax on a near-tie (card batch 12-13, one two-chat answer differed; the analysis and the <= 5 min P40 check are in REPORT-q8il-not-exact.md). Solo T=1 never takes Q8_0 IL on sm_61 (the one-column table has no type-8 row) and T>8 chunks through `mmvq_columns` in both arms, so those arms stay byte-identical. **1.3.6 ships it off on sm_61** (the p40-nonfinite-136 blocker): on by default it made the P40's logits non-finite at every position while 1.3.5, with no Q8_0 IL path, is fine, and the manager's bisect isolated it (`=0` -> greedy output bitwise 1.3.5's). The arithmetic is the per-row kernel's own - a bounded int32 dot plus two fp16 scales cannot yield a non-finite - so the cause was not the card but the pointer (issue #15, fixed in 1.3.8): on a one-copy load (`SAGUARO_Q8_ONE_COPY`, the Qwen4 default on Pascal) the matrix's `native_data` is its packed planes alone, and `native_mmvq_il` walked them as 34-byte GGUF blocks - int8 bytes read as fp16 scales. The IL path now declines any pointer `native_q8_0_planes_of` recognizes and runs `native_mmvq`'s packed kernel instead (bitwise the non-IL path's outputs, the decline logged once), so **the switch does nothing for one-copy matrices** - their rows run the packed kernel whatever it says (the decline is bitwise the non-IL path's); `=1` opts Q8_0 rows in for every key the decline does not drop - the two-copy GGUF layout (`SAGUARO_Q8_PACKED=1` or `SAGUARO_Q8_ONE_COPY=0`), the head's separate packed copy (above), and Qwen4's `attn_qkv`/`attn_gate` row views (their merged `attn_qkv_gate` parent is not packable, so no packed copy exists and both arms run the exact kernels - identical); unset or `=0` keeps Q8_0 on native_mmvq's kernels, byte-identical to 1.3.5. (`SAGUARO_SM61_TABLE=0` still turns the whole IL family off on a P40, `SAGUARO_MMVQ_IL_WIDE=0` just its 5..8-column part.) Only sm_61 has Q8_0 rows, so no other card takes the kernel. The engine says `saguaro q8 rows sm61:` on the first take and every 8192 takes |
| `SAGUARO_SM61_EXPERT_GRP` | on on sm_61 (1.3.10; the `SAGUARO_SM61_DEFAULTS` table sets it, `SAGUARO_SM61_EXPERT_GRP=0` drops it) | issue #16's grouped-dp4a expert kernel for Qwen4 on a P40 (sm_61 only, per device): 16 (gate/up) or 32 (down) rows of an expert staged to shared memory with 16-byte loads, the entry's q8_1 activation blocks staged once per token, for the Q4_K / Q5_K / Q6_K / Q8_0 gate/up and downs at n_embd 2048 / n_ff 512. **Token-identical since 1.4** (PLAN-sm61-q5k-q6k-experts): the kernel runs `row_dot`'s own summation tree - `Fmt<T>::dot`, the per-entry kernels' own dots, over `row_dot_subw`'s streams, combine and xor tail - on the staged bytes, so every output equals the per-entry kernel's to the bit and greedy answers equal the switch off's. The port (1.3.10) ran the reporter's order - a lane taking 16 weights of one scale group at a time, four `__dp4a` into one int32, one float conversion and one scale - the same terms in another order, not token-identical, covered by a 3e-2 parity bound; 1.4 replaced it. The proposal covered Q5_K / Q6_K (the reporter's 2x P40 UD-Q6_K measurement, on the old order: decode +14..+27 %, reads +2..+5 %, a tie on 932 checkable questions); the reporter's second patch version added Q4_K - instruction for instruction this tree's substitution-derived instance - and Q8_0 (34-byte blocks read with funnel shifts, one scale per 32), ported here with the 64-bit shift form instead of the CUDA-only `__funnelshift_r` (the HIP build compiles this source), the same alignment check and fallback. Their 2x P40 v2 measurement: UD-Q4_K_XL decode +15..+24 %, Q8_0 +22..+46 %, the 8.7K / 35.5K reads flat, 1834 vs 1830 right of 1860 on the 620-question set - their numbers, on the old order, until our P40 re-measurement of the exact kernel. Coverage: UD-Q4_K_XL 41/41 gate/up (24 Q4_K + 17 Q5_K) and 41/41 down (Q6_K + Q5_K), UD-Q6_K 41/41 both halves (its one Q8_0 layer joins), a Q8_0 quant's experts 41/41 both halves. The proposal's unchecked alignment assumption is checked: a `down_off` that is not 16-byte aligned declines at launch (the current kernels take the call), and each group's base is checked in the kernel with a byte-at-a-time copy (every placement this tree has rounds expert slots to 256 bytes, so that copy is insurance, never the fast path). `sm61_expert_grp_parity`'s two arms hold it BITWISE over the Q4_K / Q5_K / Q6_K / Q8_0 gate/up x down cross product (32 cases in the default build) and the declined shapes and types - the old 3e-2 activation-rounding bound covered the reporter's re-ordering and is gone with it; the host gate is `sm61_grp_exact_test`, per type, bit for bit against `row_dot`'s tree plus an fp64 oracle. **On by default on sm_61** (the `SAGUARO_SM61_DEFAULTS` table, 1.3.10): the row's go was the old kernel's P40 decode +4-5 % (UD-Q4_K_XL) and the parity test's PASS (per-case relative L1 ~1e-7, the summation order only); with the exact kernel the speed is the manager's P40 card check (REPORT-sm61-q5k-q6k-experts.md names the runs) and the answers are token-identical to the switch off - the KL against the old kernel is not the bar, the comparison is against the BF16 model. `0` keeps the current kernels, byte-identical; unset takes the table's default - on on sm_61, off on every other card. The engine says `saguaro sm61-expert-grp:` when the switch is read on |
| `SAGUARO_SM61_EXPERT_GRP_SM75` | off | the second card's gate for the switch above: dp4a is native on compute capability 7.5 (Turing, the Tesla T4) too, so `1` admits a 7.5 card to `SAGUARO_SM61_EXPERT_GRP`'s grouped kernel - per device and cached like the 6.1 gate, and only with `SAGUARO_SM61_EXPERT_GRP=1` (both must be on); without it nothing changes on any card, and on a P40 the switch is inert. **Precedence, with both on**: on a 7.5 card the grouped kernel takes the calls it covers - the Qwen4 n_embd 2048 / n_ff 512 shape, Q4_K / Q5_K / Q6_K / Q8_0 in both halves (a layout with a type the kernel has no branch for in either half, Q5_1 among them, keeps the paths below), the launch's 16-byte-aligned `down_off` - ahead of the expert paths that would otherwise win there: `SAGUARO_SM75_EXPERT_MMA` (opt-in), KQL (the Turing default), `SAGUARO_EXPERT_V2K` (the sm_75 table's row) and the fused SwiGLU's, which yield; the T4 defaults table (`SAGUARO_EXPERT_V2K`, `SAGUARO_KQ_SPLIT`, `SAGUARO_SM75_Q8ROWS1`) is unchanged, and a P40 keeps today's precedence whatever this switch says - so the card A/B measures the kernel against the T4 stack. The accuracy bar is the 6.1 gate's: **token-identical** since 1.4 - the same `row_dot` tree on both cards, and KQL, the T4's default expert path, is bitwise the per-entry kernels, so `sm61_expert_grp_parity`'s two arms run on a 7.5 card too (the check arm sets this switch, the dump arm's reference is what the card answers with the switches off - KQL's bits on a T4) and hold bitwise there as well. The engine says `saguaro sm61-expert-grp-sm75:` when the switch is read on |
| `SAGUARO_P40_EXPERT` | gone - the setting `p40_expert` (settings-1311-env-to-toml) | The env switch no longer works: `p40_expert` (true by default again since rc1 - D-063, GitHub #34: off cost a P40 14-22 % of decode, so 1.4's off is undone; inert on every other card, the kernels' own sm_61 and shape guards keeping it out; measured on 2x Tesla P40 only) carries the grouped expert kernel's Q5_K / Q6_K gate / up and Q6_K down on kernels that read the weights straight into registers, the next 16 bytes in flight while a lane computes on these: more warps fit an SM, and up to 4 tokens of an expert share one read of its weights. Those kernels carry the PRE-1.4 grouped kernel's values - the reporter's summation order, bitwise the old `sm61_grp_kernel` but NOT `row_dot`'s tree, so not token-identical to `SAGUARO_SM61_EXPERT_GRP=0`'s; false, `sm61_grp_kernel` takes those calls with `row_dot`'s bits, and the other types always keep it. The engine says `saguaro p40-expert:` when the switch is read on |

**Engine arguments.** in the config's `"args"`; the setup writes what fits this PC and a setup again keeps what the
config already has. A flag the server sets itself (`--serve`, `--gpu`, `--batch` from `"parallel"`, `--layer-split` from
`"layer_split"`) is named here too, since the config can carry it by hand.

| Option | Default | What it does |
|---|---|---|
| `--serve` | the server always passes it | the engine reads commands on stdin (GENI requests) instead of generating one `--tokens` prompt |
| `--gpu LIST` | every visible card | run on these GPUs (comma-separated nvidia-smi / PCI indices); sets `CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER` inside the engine |
| `--pack DIR` | `pack/full` | the pack: the model's index, its small weights and the tokenizer with the chat template |
| `--native SHARD` | unset | the model's GGUF (the metadata shard, or the shard holding `per_layer_token_embd.weight`), served through the native paths |
| `--layer-split A,B,C` | the server adds it from `"layer_split"` (`auto`) | an explicit split: the first layer of each later GPU's share - `"24,36,42"` for four cards |
| `--split-skip-if-fits` | off | an auto split runs on the first card alone when it holds every profiled expert and the KV |
| `--trim-stage-weights` | off | an explicit split: each GPU loads only its own layers' dense weights |
| `--max-context N` | 4096 (the setup writes 1048576) | the KV/state capacity, for the engine's own context and for every batch slot |
| `--kv fp16\|int8\|q4_0\|k8v4` | `fp16` (the setup writes `int8`) | the K/V cache's format: `int8` half the VRAM (the model card's own choice), `k8v4` exact INT8 K plus rotated Q4_0 V, `q4_0` both rotated 4-bit; any of them rounds the attention differently than `fp16` |
| `--kv-resident N` | 0: all in VRAM (the setup writes 32768) | KV streaming: keep N cells of each attention layer in VRAM (min 20480) and the whole K/V in pinned RAM; the freed VRAM goes to expert slots |
| `--kv-grow` | off | the K/V takes VRAM only for the cells requests reach and the expert cache keeps the rest, giving slots back as the context grows (one GPU, with `--expert-profile`) |
| `--expert-cache N\|auto` | 0 (the setup writes `auto`) | expert blobs resident in VRAM; `auto` takes the free VRAM less the reserve |
| `--vram-reserve-mib N` | 700 | the VRAM left free beside the pool: the driver, the sampler and the allocations that come later |
| `--vram-reserve-later-mib N` | `--vram-reserve-mib`'s | the same on a split's later GPUs - a card that drives no display needs less |
| `--expert-profile FILE` | unset | pre-load the VRAM tier in the profile's order (tools/make_profile.py) instead of admitting experts on first use |
| `--expert-profile-save FILE` | off | save what the adaptive tier learned at QUIT and every `--expert-profile-save-every` minutes (10; 0: QUIT only), so the next start begins from it |
| `--rope-scaling T` | the model file's rope keys, else none | extend the context past the trained one: `none`, `linear` or `yarn`; fixed at startup (K sits post-RoPE in the cache) |
| `--rope-scale F` | the model file's factor, else 1 | the extension factor for `linear` / `yarn` |
| `--yarn-orig-ctx N` | the model's, else 262144 | the trained context the YaRN correction targets (`--yarn-ext-factor`, `--yarn-attn-factor`, `--yarn-beta-fast`, `--yarn-beta-slow` are its knobs) |
| `--mtp DIR` | unset (the setup writes `<pack>/mtp`) | the MTP draft layer's folder; the server's drafting and every `parallel` setup need it |
| `--spec N` | the setup's (3 on the T4 configs) | the tokens an MTP window proposes per check (up to 8; `--suffix-draft` lets prompt-lookup drafts grow it) |
| `--spec-min-p P` | 0.0 (the setup writes 0.5-0.7) | how sure the draft layer must be to extend a window by another guess |
| `--mtp-max-t M` | 0: `--spec` | cap the windows at M tokens - `1`: drafts off, prompt-lookup drafts only |
| `--prefill CHUNK\|auto` | unset (the setup writes `auto`) | batched prompt processing in chunks; `auto`: the largest chunk up to 8192 whose buffers the expert cache can lend (`auto:16384`, `auto:32768` or `SAGUARO_PREFILL_AUTO_MAX` allow bigger ones) |
| `--prefill-pipe R` | 0: off | a layer split: size the prompt chunks so the stages read at once - R is this PC's b/a in tokens; `1` only evens out the buffers' chunk count. `auto[:SEED]` (the setup's default on a split since 1.3.2; also `SAGUARO_PREFILL_PIPE=auto`): each stage times the chunks it reads, the engine fits b (per chunk) and a (per token, growing with depth) robustly, plans by b/a at each segment's depth once the chunks span enough sizes (until then SEED, default 1, or the value saved for this setup in `prefill-pipe.txt` beside `--expert-profile`), logs `prefill-pipe auto: b/a N tokens from M reads`, and follows drift slowly (the value moves only when 15 % off). A saved row is used only for the same setup - the pack, the split and its cards, and the state that moves b/a: `parallel`, `--resident-budget-gib`, the experts' size (the quant), the engine build and the share of the experts in VRAM; another setup's row is not used and the start says `no saved value for this setup, measuring`. The start line and each read's plan line say when the value in force was measured, by which build and from how many reads (`b/a 92 measured 2026-12-10 by build 3f2a... from 6 reads`) until this run's own first fit checks it; a saved value more than 2x off that first fit is replaced at once (`replaced the saved b/a 92 at once`). A row from 1.3.10 or before has no date, build or state: it is used for its pack + split as of unknown age, under the same 2x rule, and the first save replaces it. One card: nothing to pipeline, nothing recorded. A request can plan its own prompt with another value, for A/B tests without a restart: `"strata_tune": {"prefill_pipe": 1000}` in a `/v1/chat/completions` request body (`/v1/responses` refuses fields it does not list) or a config's `"sampling"` block (every request then) - 0 off, 1 evened out, above 1 a b/a in tokens; that request's chunks follow it and the run's own value is untouched (its reads still feed the auto fit) |
| `--pcie-frac F` | the model's (0.2 direct for a Q2_0 pack, 0.55 DMA for native packs; a lone GPU refines it in its first decode windows) | the share of the RAM-tier experts computed by the GPU over the PCIe link rather than on the CPU pool |
| `--pool-workers N` | every physical core but the host's (hybrid CPUs with P-core affinity: P-cores less 1) | the CPU expert pool's worker count |
| `--pool-cores LIST` | unset | pin the CPU workers to exactly these logical processors (`0,2,4,6`, `2-14:2`, or a list); the config's `"pool_cores"` writes it |
| `--pool-affinity MODE` | `all` | worker CPU affinity on a hybrid CPU: `auto` (P-cores first, then siblings, then E-cores), `p-cores`, or `measure` (time both at start and take the faster) |
| `--host-core WHERE` | `first` | the host thread's core: `first`, `last`, or `sibling` (the first core's other hardware thread, so Windows' GPU interrupts on the first logical processor do not hit the spinning host) |
| `--aux-cpus SET` | `off` | where the neither-pool-nor-host threads run: `auto` (the host core's SMT siblings, then spare cores) or a CPU list |
| `--prompt-cache N` | 6 | keep N conversation checkpoints between requests (~118 MB of RAM each; 0: read every prompt from the start); `--prompt-cache-every N` also checkpoints every N fresh prompt tokens (16384); with `SAGUARO_CKPT_SPREAD` (0 = off; when on, e.g. 32768) the chain keeps the spread set instead of the newest N |
| `--conversation-cache-mib N\|auto` | sized from the free RAM, up to 8192 | the RAM budget for parked conversations; `auto`: they share the live K/V's pool of positions and leave when RAM runs short (`SAGUARO_PARK_MIB=auto` wins) |
| `--conversation-cache-slots N` | 4 (64 with `auto`) | at most N parked conversations |
| `--conversation-cache-min-tokens N` | 0: park any | park only conversations of at least N tokens, so short side requests do not take the slots a long one needs |
| `--conversation-cache-min-free-mib N` | 2560 | the RAM floor kept under MemAvailable and the cgroup limit when parking, saving or restoring |
| `--conversation-cache-read-min-free-mib N` | 512 | the same floor for a request's own read of a session file (`.session` or `.sessionlog`, both mapped): its K/V pages go to the GPU, only its small copies need RAM; the background preload keeps the floor above |
| `--memory-limit-mib N` | 0: none | the RAM this engine's container may use when it cannot see its cgroup limit (parking keeps its floor under it) |
| `--ssd-expert-cache-mib N` | 0: off | the file pages kept mapped for the experts served from the file (the `--mmap-experts` / `--resident-experts` tier) capped at N MiB: past the budget the least recently used experts give their pages back (madvise DONTNEED) and are read from the file on their next use, so a tight cap trades decode speed for RAM. Only experts actually served from the file count, not the RAM copy |
| `--ssd-expert-cache-headroom-mib N` | 0: off | instead of a cap, keeps N MiB of RAM free for the rest of the system *besides* that cache: MemAvailable already counts the cache's clean mapped pages as free, so the floor ignores them and drops cached experts while the RAM left outside the cache is below it (checked every 32 touches) |
| `--drop-expert-pages` | off | an expert's file pages leave the file cache too on evictions and on release (POSIX_FADV_DONTNEED after the madvise), so the OS file cache holds no more than the engine counts, at the cost of re-reading those experts from the SSD. Works without the budget flags; needs `--mmap-experts` or `--resident-experts` (the arena path reads each expert once) |
| `--session-dir DIR` | unset | keep the parked conversations on disk too, one file each, written in the background 2 s after parking and appended to as the conversation grows; read back when a request continues one |
| `--session-dir-gib N\|auto` | 64 | the folder's size cap, on what it takes on disk (every file in it); held under the folder + the disk's free space less 16 GB kept free, re-read at each save (the log's `session dir: cap` line says what it came from); `auto`: no set size, the disk alone decides; `0`: off - no saves to disk, the folder is not opened and nothing is written at turns, evictions or the exit, the conversations live in RAM only (the setup's `--session-saves off` writes it). The least recently used conversations go before a save that would cross it; one being read or written, or still held by a chat, never goes - a save that does not fit without it is skipped |
| `--session-dir-no-reserve` | off | keep nothing free on the disk for the cap above (a disk given over to saves); `--session-min-free-mib` (4096) still guards each write |
| `--session-dir-files N` | 64 | the folder's file count cap |
| `--session-dir-days N` | 7 | a file not written or resumed for N days goes |
| `--session-dir-exit-s S\|auto` | auto | the exit-time save's budget (the config's `"exit_save_timeout_s"`): auto - what is left to write over the folder's measured write rate, +50 %, +5 s, in 10-600 s |
| `--batch N` / `--slots N` | 0: off (the server writes `"parallel"` as `--batch`) | up to N requests decode together in batch slots, each slot a full session on its own; `--batch-mtp`: each slot also verifies one MTP proposal per window; `--batch-groups G`: the slots in G groups pipelined through the split's GPUs |
| `--vram-elastic` | off (the server writes `"vram_elastic"`) | the expert cache in segments (`--vram-segment-mib`, 512), so `POST /v1/vram` can give VRAM to other programs between requests and take it back |
| `--peer-device N` | unset | a second GPU as an adaptive expert-cache tier over P2P (it also computes its experts' prompt rows); not with `--layer-split`. Since 1.3.11 the setup writes it on a two-card NVIDIA (CUDA) box whose cards are mismatched - the smaller card's VRAM under 60 % of the larger's, and the larger holding everything but the experts plus a real expert share: the larger card runs every layer and the experts that fit on it, the smaller an expert-cache tier (`--expert-profile` and the expert cache come with it). Measured on a P40 24 GB + GTX 1080 8 GB pair (Qwen4 UD-Q4_K_XL, one chat): prompt reads 6K/24K/45K 768/752/719 -> 1071/1084/1019 tok/s (+39-44 %), decode at 3K/45K context 66.5/53.8 -> 64.6/59.8 tok/s. Equal or near-equal cards, three or more cards, an AMD or Metal box, a dense model, no expert profile, a larger card that cannot hold its load, or the config's `"no_peer"` keep the layer split |
| `--vision` | the server writes it when `"vision"` names an encoder | take images: the engine answers GENI requests whose embeddings come from the picture encoder |
| `--ple-io direct\|mmap\|ram\|auto` | `auto` (since 1.3.5; `direct` before) | how the n-gram (PLE) table is read - layer 1's lookup, a token's few rows from it, in the pack's second GGUF shard (the table's size per model: the paragraph below). `auto`: the engine measures at start - the table fits the RAM the install may use (MemAvailable less the expert tier, the committed K/V and the 4 GiB margin) -> `ram`, else -> `direct` with the row cache sized from the room (an eighth of it, in [65536, 67108864] rows); one line says the choice and why (`saguaro generate: --ple-io auto: ...`). The setup writes no flag and a setup again keeps the choice. `direct`: unbuffered SSD reads, the table never enters RAM or the file cache (the 1.3.4 default; #605: on a slow drive a prompt can wait on them for minutes). `ram`: the whole table locked in RAM at start (mlock; VirtualLock on Windows) - no SSD read on the prompt or token path. `mmap`: the A/B arm. The same tokens in every mode: where the rows are read from, not what they are |
| `--ple-row-cache N` | 1048576 (0: off) | the bounded cache of fetched rows `direct` keeps - N rows x the table's row bytes (72 B a Qwen4 row, 90 B a Flash-Next one: the default is ~75 / ~94 MB of RAM). `--ple-io auto` sizes it from the room and never resizes a hand-set value |

**The n-gram table's RAM cost per model (`--ple-io`).** The table is the pack's second GGUF shard
(`-00002-of-00002`): 160,003,584 rows on Qwen4-35B-A3B, 320,001,536 on Qwen3.8-Flash-Next - 11.5 GB for Qwen4's
UD-IQ1_M..UD-Q4_K_XL ladder, 15.4 GB for the Q5 quants, 21.8 GB for UD-Q6_K_XL / UD-Q8_K_XL
([Qwen4-35B-A3B](models/qwen4-35b-a3b.md)), 28.8 GB for Flash-Next's IQ4_NL table (the repo's `engram/` folder holds
the same tables at other precisions - Qwen4's BF16 41 GB, Q8_0 21.8 GB - to swap in by hand). What each mode costs
in RAM:

| Table | `ram` (locked at start) | `direct`'s row cache (the 1,048,576-row default) |
|---|---|---|
| Qwen4-35B-A3B, the UD ladder (11.5 GB) | 11.5 GB | ~75 MB |
| Qwen4-35B-A3B, Q5 / Q6_K_XL / Q8_K_XL (15.4 / 21.8 GB) | 15.4 / 21.8 GB | ~75 MB |
| Qwen3.8-Flash-Next, IQ4_NL (28.8 GB) | 28.8 GB | ~94 MB |

`auto` takes `ram` when the room - MemAvailable less the expert tier, the committed K/V and the 4 GiB the host-RAM
plan keeps - holds the table; else `direct` with a row cache of the room's eighth (the park free floor's share),
between 65536 rows (the pressure stage 3's floor: the cache keeps serving, small) and 64 Mi rows (past it the hit
rate has saturated). Unknown facts keep `direct`. The rule is a pure function with a CPU test (`ple_auto_test`);
the engine's one start line names the choice and its figures. The same tokens either way.

**Config keys.** what the server reads of `config.json` besides `"args"`, `"env"` and `"exe"`.

| Key | Default | What it does |
|---|---|---|
| `"exe"` | - | the engine binary; its option strings are read for the feature checks (behind an Intel launcher script, the binary `SAGUARO_SYCL_BIN` names) |
| `"args"` | - | the engine's command line; the server adds `--serve`, the GPUs, and the flags its own keys below stand for |
| `"user_args"` | unset | options set by hand that win over the generated ones at every start, so a setup run or the app rewriting `"args"` cannot undo them |
| `"cwd"` | unset | the engine's working directory; the config's relative paths (profiles, sessions) are read from it |
| `"env"` | unset | environment variables added to the engine's environment - the engine's `SAGUARO_*` settings go here (the server's own go in the server's environment) |
| `"log"` | unset | where the engine's output is written; the picture-elastic folder and `ds4-slots` sit beside it |
| `"gpu"` | every visible card | the GPU indices to run on (nvidia-smi's numbering; HIP's on AMD); two or more is a layer split unless the args use `--peer-device` |
| `"hip_ordinal"` | unset | AMD: the ordinal setup recorded for the card (`strata-device --list-devices`); on Windows an integrated Radeon can take ordinal 0 and push the real card to 1, and this wins over `"gpu"` for a one-card config |
| `"gpu_order"` | unset | `"as_given"`: an auto layer split keeps the config's GPU order instead of putting the faster card last |
| `"backend"` | detected | which engine package to run: `cuda`, `hip`, `cpu` or `metal` |
| `"arch"` | `qwen4exp` | the model family: the prompt path, the tool-call forms and the default name (`qwen35moe` is the earlier Qwen3.5 pack) |
| `"lib_dirs"` | unset | extra folders searched for the engine's shared libraries |
| `"model_name"` | the family's name (`qwen3.8-flash-next` here) | the name the API reports |
| `"label"` | from the quant (`"MiniMax M3.1 · Maya-XS"`) | the name the screen's model card shows |
| `"aliases"` | unset | other names this model answers to |
| `"tokenizer"` | the pack's tokenizer | the folder with the `tokenizer.json` the server encodes prompts with |
| `"host"` | 127.0.0.1 | the address to listen on |
| `"port"` | 8080 | the port to listen on; `--port` wins over it. Settings > Network saves a new port here, and it applies at once when the server was started by `saguaro.py` (`SAGUARO_RESTART_ON_UPDATE` above), else at the next start |
| `"api_key"` | unset: no key | the keys the server accepts (comma-separated or a list); empty but present warns. A list entry may also be an object `{"key": "...", "priority": "low", "max_priority": "low", "max_rank": 2, "name": "agents"}` giving that key's requests a default level, a priority ceiling, a rank ceiling (see *Request rank* above) and a label - see *A key's own priority* above |
| `"cors_origins"` | unset | origins allowed CORS on `/v1/*` (a wildcard is said as a warning without an API key) |
| `"allow"` | unset: every client | the client networks the server answers, e.g. `"192.168.40.0/22"` (a list, or comma-separated; a bare address is one host). Others are closed before a byte is read and logged once; this PC (loopback) is always let in. Behind a proxy on the same PC (llama-swap) every client is loopback - filter there instead. Also `--allow` / `SAGUARO_ALLOW`; `./saguaro.sh --setup --allow 192.168.40.0/22` (or a start with `--allow`) writes it here and a setup again keeps it (`--allow ''`: every client). Settings > Network shows and saves it: a change is validated the same way and new connections follow it at once, no restart |
| `"priority_idle_s"` | unset: 5 | the low-priority idle grace, seconds: the same as `SAGUARO_PRIORITY_IDLE_S` (see Request priority above; `0` = no grace). Settings > Network shows and saves it; it applies at once, and the environment variable or this config's `"env"` entry keep the lead at the next start |
| `"exit_save_timeout_s"` | `"auto"` | the Qwen engines (QFN, Qwen4): the whole exit-time save's budget, seconds (the engine's `--session-dir-exit-s`; an explicit flag in `"args"` wins). `"auto"`: what is left to write - the queued saves, plus the new tokens of a conversation its turn save has not covered, written straight to disk (nothing is parked in RAM at exit) - over this run's measured write rate to the session folder (100 MB/s assumed before the first save), +50 % and +5 s, kept in 10-600 s; the engine logs `session dir: exit save: ...` with the figures and `exit save done in T s (estimate B s for about N MiB)`. Past the budget every write stops at its next block and the conversations stay as their last turn saved them. The server waits for it (see `SAGUARO_SHUTDOWN_S`); a start under systemd warns when the unit's `TimeoutStopSec` (llama-swap's unit's, when llama-swap started it) is shorter than a stop with a full context could take |
| `"idle_unload_s"` | 0: never | unload the model after this many idle seconds; the next request starts the engine again. `./saguaro.sh --setup --idle-unload 600` (or a start with `--idle-unload`) writes it and a setup again keeps it - on a gaming PC a forgotten session then frees the GPU |
| `"pin_model"` | false | the model that runs is pinned: a request that would switch it - llama.cpp's `/models/load`, a chat's load-by-name, an Ollama `/api` request naming another installed model - is refused with a 409 naming the loaded model; the Models page's own Switch still works (the owner's choice). `--pin-model` on the server's command line sets it too; the setup never writes the key |
| `"aliases"` | unset | other names this model answers to (a list of names, or one comma-separated string), like llama-server's `--alias` (QFN's #297): `/v1/models` lists each under its own id, and F11's check on a request's `"model"` treats one as the loaded model's own - the request is answered, not refused |
| `"turn_log"` | false: off | `true`: every turn's record (the same JSON as `GET /metrics/turns`, schema 1) is appended as one line to `<engine log name>-turns.jsonl` beside the engine log; a string: that file instead. See [USING.md, Per-turn records](USING.md#per-turn-records) |
| `"parallel"` | 1: one at a time | up to N requests decode together (`--batch N`), more wait their turn; above 8 the server says the batch window's limit and the engine adjusts (with `--batch-mtp` more ride through the eight-row windows) |
| `"drafting"` | `auto` | which drafter guesses ahead: `auto`, `mtp`, `dflash2` or `off`; a choice that cannot be applied starts the MTP and leaves the reason in `/metrics` (`drafting_note`) |
| `"layer_split"` | `auto` | `auto`, or the first layer of each later GPU's share - `"24,36,42"` or `[24, 36, 42]` - handed to `--layer-split` |
| `"split_skip_if_fits"` | false | an auto split runs on the first card alone when it holds every profiled expert and the KV |
| `"no_peer"` | unset | `true`: the setup keeps the layer split on a two-card NVIDIA box instead of writing the `--peer-device` expert-cache tier a mismatched pair would otherwise run (since 1.3.11); a setup again keeps the key |
| `"vram_elastic"` | false | the expert cache in segments so `POST /v1/vram` can hand VRAM to other programs and take it back; `"vram_segment_mib"` sizes the segments (512); the vision section's `"elastic"` needs this |
| `"pool_cores"` | unset | pin the CPU expert workers to these logical processors (`--pool-cores`) |
| `"reasoning_effort"` | unset (the model decides) | the thinking level a request gets when it names none (the dashboard's Chat defaults write it) |
| `"reasoning_budget_tokens"` | unset | the thinking budget for every request that names none: reasoning stops there and the answer follows; a request can set its own |
| `"sampling"` | the model card's defaults | server-level sampling defaults - `temperature`, `top_p`, `top_k`, `min_p`, `seed`, the repeat and presence penalties and their windows (llama.cpp's names for the same fields accepted), plus `"strata_tune"`: per-request engine settings. A request's own fields always win; a bad value refuses to start the server, an unknown key is named at startup and ignored |
| `"fit_max_tokens"` | true | fit a request's `max_tokens` to the context that remains instead of running into the wall mid-answer |
| `"effort_position"` | `"start"` | where the thinking-effort note goes: `"end"` puts it in a trailing system turn the engine checkpoints in front of (needs an engine with `--tail-role-token`) |
| `"images"` | unset | the image-generation block (set up by `setup --images`): serves `POST /v1/images/generations` beside the model |
| `"engine_ready_s"` | 900 | how long a start may take before READY; big models on slow disks need more (`SAGUARO_ENGINE_READY_S` is the same) |
| `"engine_silence_s"` | 300 | how long an engine may print nothing inside a request before the server ends it; 0: wait for ever |
| `"batch_telemetry"` | false | have the engine print its per-window batch telemetry (`SAGUARO_BATCH_TELEMETRY=1` in its environment) |
| `"open_browser"` | true | `false`: never open a browser, even when the run script passes `--open` |
| `"expert_profile_save"` | unset | the path where the engine saves its learned expert profile at QUIT and every `"expert_profile_save_every"` minutes (10; 0: QUIT only); the next start begins from it when it is a profile of this model |
| `"vision"` | unset | the picture encoder: `"exe"`, `"mmproj"`, `"model"` (the files it reads), `"gpu"` (true: on its card, with ~700 MiB of the engine's VRAM kept free for it unless the args set `--vram-reserve-mib` themselves; a card number - `--vision-gpu N` at the setup - runs the encoder on that card alone, resident: its ~2 GB come off that card instead of the model's own, so a 2-model box or a spare small card can hold it, and a pinned encoder does not lend the expert pool's tail (pinned to the model's first card, it still does); a setup again keeps it; false: on the CPU), `"resident"` (true: the encoder runs beside the model and holds its VRAM, instead of the on-demand start that lends the tail of the expert cache while it encodes; Metal is always like this), `"threads"` (CPU encode), `"max_tokens"` / `"min_tokens"` per picture (the defaults: 1024 on GPU, 300 on CPU; min is mtmd's floor), `"no_flash_attn"` (true: the encoder runs its attention in full precision instead of flash attention) and `"elastic"` - start with the first picture and stop `elastic_idle_s` (30) without one, `"elastic_mib"` (2048) lent by the engine's expert cache, the weights kept file-cache hot for `"elastic_keep_s"` (600); elastic needs the config's `"vram_elastic"` |

Saguaro's server does not read these keys, which only QFN's own former server (`engines/qfn/serve/server.py`, no longer started by Saguaro) read: `"allowed_hosts"`, `"answer_room"`, `"anthropic_thinking"`, `"api_monitor"`, `"before_load"`, `"codex_compaction_cache"`, `"codex_thread_titles"`, `"env_to_user"`, `"event_log"`, `"lazy_load"`, `"log_time"`, `"max_queue"`, `"min_free_vram_mib"`, `"prevent_sleep"`, `"queue_timeout"`, `"reasoning_close_retry"`, `"reasoning_loop_recovery"`, `"repeat_stop_tokens"`, `"replicas"`, `"slot_save_path"`, `"telemetry_read_key"`, `"tool_call_recovery"`, `"trusted_origins"`, `"trusted_proxies"` - in a config they do nothing.

Two switches the running configs still carry are not settings any more and do nothing:
`SAGUARO_BATCH_READS_OVERTAKE` and `SAGUARO_PARK_STAGING_MIB` are set in some configs' `"env"` but read nowhere in the
engine or the server - they can be dropped at the next edit.

1.4 deleted thirteen names (the p6 classification's delete classes; CHANGELOG's 1.4 section): the four whose values
did something - `SAGUARO_GLM_KDA_GRAPH` (pinned to the compiled default: on in CUDA builds unless
`SAGUARO_GLM_DEFER_CPU` is set, off in HIP builds), `SAGUARO_GLM_CPU_PIN` (the auto behaviour only: Linux hosts with
two NUMA nodes or more pin, other hosts and Windows leave it to the OS), `SAGUARO_GLM_MULTI_BOUNDARY` (pinned to 32)
and `SAGUARO_SM75_Q8G_ROWS` (pinned to 2) - and nine read nowhere: `SAGUARO_ALLOWED_HOSTS`,
`SAGUARO_DROP_CACHE_ON_EXIT`, `SAGUARO_KEEP_EMPTY_TURNS`, `SAGUARO_NO_PRESET`, `SAGUARO_OFFLINE`,
`SAGUARO_OWNER_ATTEST_KEY`, `SAGUARO_REPLICA_START`, `SAGUARO_REPLY_REUSE`, `SAGUARO_TELEMETRY_KEY`.  A config's
env or a shell still carrying one gets one start line naming it ("... is no longer read: ...") instead of the
setting going silently nowhere.

Two more names are the launcher's and the server's own, not settings to set: `SAGUARO_SWITCH=1` says this start is a
model switch made on the page (`saguaro.py` sets it when it starts again after a switch: `/health` says `switch`,
`/v1/models` keeps listing, a page that already shows the app waits instead of reloading), and
`SAGUARO_RESERVE_RESTARTED=1` is what the server marks the engine's environment with when it starts it again over a
VRAM reserve that came out short (#1026), so the same restart is not taken twice.

### CYBER-FROST-3.8-PS (the `cyber-frost` quant)

`./saguaro.sh --setup --model cyber-frost` (the old ids `cyber-frost`, `cyber-frost-3.8`, `cyber-frost-3.8-ps` and
their `-q5_k_m` spellings all resolve here) sets up Blackfrost-AI's CYBER-FROST-3.8 - a fine-tune of Qwen3.8-Flash-Next
(the Qwen Community License 1.0, `LICENSE.qwen-community-1.0`) - as this family's `cyber-frost-q5_k_m` quant:
peasantsmith's one 112.5 GB GGUF, downloaded from the commit `tools/qfn/download.json` pins and checked against its
sha256, packed and run by `saguaro-qfn` like every other quant. Its config keeps the name it always had,
`saguaro-cyber-frost.json` (`saguaro-cyber-frost-hip.json` on AMD); a config the old engine's Qwen path wrote is rewritten
for `saguaro-qfn` once, by the setup or the next start, keeping its context, port, sampling and model files.

* **The drafter** is built from the NextN block inside its own file (`tools/mtp_from_gguf.py`) into
  `<pack>/mtp`, and the config's `--mtp` names it - the same `--mtp` / `--mtp-max-t` settings as the Lamina layer.
* **The template** is the model's own: thinking is always on, and the thinking level is its reasoning effort -
  `xhigh` (default; the server's `max`), `medium` (the server's `high`), `low`; `none` closes the think block at
  once (`<think>\n\n</think>`, as its Qwen base writes thinking off). Tool calls are Qwen's XML form.
* **Pictures**: the fine-tune kept the base model's vision tower byte for byte, so the setup downloads the base
  model's mmproj (0.9 GB, pinned and sha256-checked) and writes the elastic `"vision"` entry above - `vision-qfn`
  reads it, on every quant of this family.
* **Defaults from the model card**: temperature 1.0, top-p 0.95, top-k 20 (the GGUF's `general.sampling`).

**AMD arch defaults** (`engines/qfn/src/core/arch_defaults.cpp`). On a Strix Halo (gfx1151) the engine turns on a set
of kernel switches measured exact (bitwise) there, each unless the environment already names it: prompt
`SAGUARO_GDN_HEAD`, `SAGUARO_GDN_PP=2`, `SAGUARO_GDN_CONVL2`, `SAGUARO_GDN_NOY`, `SAGUARO_CVEC_FUSE`,
`SAGUARO_HCD_EXACT`, `SAGUARO_PF_PAD`, `SAGUARO_TOPK_REG_MIN_BLOCKS=4096`; decode `SAGUARO_Q8_PACKED`,
`SAGUARO_Q6_PACKED`, `SAGUARO_MMVF_ROWS`, `SAGUARO_ATTN_LANECELL`, `SAGUARO_EXPERT_V2`, `SAGUARO_TSUM`, `SAGUARO_LFUSE`,
`SAGUARO_GDN_SPLIT`, `SAGUARO_QFUSE`, `SAGUARO_PLE_BATCH`, `SAGUARO_SH_STREAM` (and a few more in that file).
`SAGUARO_GFX1151_DEFAULTS=0` leaves the whole set off. RDNA 4 (gfx1200 / gfx1201) gets those five prompt switches
plus 9165's packed Q8_0 decode layout (the rest of the decode half measured slower on an R9700);
`SAGUARO_GFX12_DEFAULTS=0` leaves them all off. PR 9165's four batch-stack switches (`SAGUARO_CKPT_POOL`,
`SAGUARO_SLOT_CKPT_MOVE`, `SAGUARO_SLOT_COPY_DIRECT`, `SAGUARO_SLOT_COPY_BATCHSYNC`) are opt-in only on this arch
since 1.3.7: as gfx12 defaults they took the host work out of every admission, so an admission's checkpoint restore
waited a decode slot's commit event while the serve thread captured that slot's verify window - a wait HIP forbids,
and the failed wait ended the engine (the 12-13 mortar crash; REPORT-gfx12-ckpt-capture.md). The same bytes move
with the switches on; the 9070 XT A/B that would price them apart is owed. On that arch the
DFlash2 drafter's window is also capped at 4 tokens and pruned at a draft confidence of 0.10 unless
`--draft-cap` / `--draft-conf` says otherwise or `SAGUARO_GFX12_DEFAULTS=0` (Strata PR 9169, bit-exact).

## Qwen4-35B-A3B (saguaro-qfn)

`./saguaro.sh --setup --model qwen4-35b-a3b` runs Qwen4-35B-A3B on `saguaro-qfn`, the same binary as
Qwen3.8-Flash-Next: its kernels are compiled for both models' sizes and the engine picks the one in the GGUF at load
(there is no build switch and no second engine). It is Qwen3.8-Flash-Next's engine: the same pack, the same
command-line options, the same `SAGUARO_*` tuning keys - every row of the
[Qwen3.8-Flash-Next](#qwen38-flash-next-saguaro-qfn) section above applies as it is, and the setup writes QFN's
args and layout tuning into the config's `"args"` / `"env"`. The model, the quant ladder and where each one fits
are in [Qwen4-35B-A3B](models/qwen4-35b-a3b.md); which program serves it, `saguaro-model` or `saguaro-qfn`:
[SAGUARO_QFN_HOST](#qwen-on-the-model-host). On a Mac the same model runs on QFN's Metal engine, also
`saguaro-qfn` ([METAL.md](METAL.md#qwen4)).

The runtime path is gone: the q36 driver (`engines/qfn/src/qwen35`, built as `strata-q36`) was removed in 1.3.0,
and with it every `SAGUARO_Q36_*` switch and the `SAGUARO_QWEN4_PATH` / `SAGUARO_QWEN4_GDN_GATE` settings - they
no longer select anything; an old config's `"env"` can drop them. The setup asks the engine
(`saguaro-qfn --print-path <GGUF>`) and stops with its reason when the file's dims match neither model.

**Hyper-connection weights** (environment).

| Setting | Default | What it does |
|---|---|---|
| `SAGUARO_HC_Q8` | auto | On a Flash-Next GGUF: `1` reads the hyper-connection projections as a Q8_0 copy made at load, `0` keeps the BF16 read; unset = on for gfx12 (RDNA4) and gfx1151 (Strix Halo), off elsewhere. Not a switch on a Qwen4 GGUF: the engine always decodes the GGUF's own Q8_0 hyper-connection projections (`hc_*_up`, `hc_*_down_inject`, `output_hc_*`) and GDN gates (`ssm_beta_alpha`) - the model's actual weights, which the pack's BF16 copy rounds; quants whose `hc_*_up` is Q4_K / Q6_K decode those rows from the GGUF too |

**Drafting.** The compiled engine drafts with Qwen4's own MTP block on QFN's drafter: `--mtp <GGUF>` (the shard
holding `blk.40`, or the quant's MTP GGUF) builds the drafter at load (its experts as Q2_0, its draft head over
the first 65536 token ids; `--mtp-draft-vocab FILE` names another subset - `data/draft_vocab_qwen4.bin`,
PolyStrata's curated 106,299-token English + Chinese subset that keeps all 55,328 Han tokens and the control
tokens, is one to point it at; a subset file's ids are checked against the vocabulary and rejected when outside
it or repeated), or `--mtp DIR` reads `tools/mtp_from_gguf.py`'s folder. The setup writes it unless `--drafting
off`; DFlash2 is refused for Qwen4. `--spec` / `--spec-min-p` / `--mtp-max-t` are the Flash-Next section's rows.

**The 2-bit draft head** (`SAGUARO_MTP_HEAD2`, opt-in - **changes the model's tokens** where two are close). The
row below. The Q4_0 draft LM head of the same PolyStrata pair (`--draft-head-q4`) the engine already carries:
`--mtp-q4 head` re-quantizes the MTP draft head's subset to Q4_0 at load, and `SAGUARO_DF2_HEAD_Q4` DFlash2's
gathered head.

| Setting | Default | What it does |
|---|---|---|
| `SAGUARO_MTP_HEAD2` | off | the MTP drafter's guesses from a 2-bit copy of the whole output matrix (PolyStrata's `STRATA_QWEN4_DRAFT_HEAD2=1`, ported): every token of the 248,320-row vocabulary is guessable where the draft head's product takes the first 65536 ids - about half the tokens of Russian text and 40-80% of Korean, Arabic or Japanese are past them. Their RTX 4060 Laptop 8 GB (UD-IQ4_XS, `--kv q8_0`, 500 tokens, interleaved): Russian 84.78 vs 69.29 tok/s (+22 %), Japanese 81.83 vs 76.25 (+7 %), Chinese 84.27 vs 81.28 (+4 %), English 85.54 vs 86.01 (within the spread). The copy costs 152 MiB of VRAM, which English text, nearly all below 65536, gets little for. CUDA and HIP only; refused - with a reason printed, the head left as it was - with a one-token window (`--mtp-max-t 1`, `--no-draft`), a draft vocabulary subset, `--mtp-q4 head`, the coupled draft sampler (`SAGUARO_SPEC_COUPLED`) or the head on another card. **The guesses change, so the answers can**: a wrong guess costs a window place, and other guesses make other verify windows whose sums can differ in the last bits, so a greedy answer can turn where two tokens are close, as with `--window`. The engine says `saguaro mtp: the draft's guesses from a 2-bit copy` when it took effect. |

**The DMTP block drafter** (`--draft dmtp --draft-model DIR`, with `--mtp`; `./saguaro.sh --setup --draft dmtp`
writes it): [Piggy12/Qwen4-35B-A3B-dmtp](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) (Apache-2.0, 0.7 GB: DIR holds
its `config.json` and `model.safetensors`, downloaded pinned and sha256-checked) continues the MTP block's first draft
with six more in one pass, a window of 8 (`--spec 8`; `--draft-conf P` ends it where the product of the selector's
probabilities falls below P). One conversation at a time: with `--batch` (the config's `"parallel"` above 1) or `--pipeline-windows` the MTP drafts alone with its own window (`--spec 8` is taken as 3). One card or a layer split: on a split every stage captures the taps its layers produce and they are gathered peer to peer into the drafter's card, the last stage's (it holds the head, as the MTP does); where a stage cannot reach that card the engine falls back to the MTP's own window at start.
Exact: the verify window decides every token. About 0.7 GB of VRAM before the expert cache is sized.

| Setting | Default | What it does |
|---|---|---|
| `SAGUARO_DMTP_FULL_WINDOW` | 2048 | the DMTP drafter's full-attention layer: how many context rows it keeps and reads (the other four layers read 2048 by design). The reference after a 4,932-token code prompt: 4.26 tokens per verify step with the whole context, 4.28 at 2048, 4.29 at 4096 - so no full-context ring per conversation |
| `SAGUARO_DMTP_TRACE`, `SAGUARO_DMTP_TIMING`, `SAGUARO_DMTP_NOGRAPH`, `SAGUARO_DMTP_SCORE_START` | off | checks: every context push and round to that file for `tools/qwen4_dmtp/dmtp_check.py` (the numpy reference replays them: GPU proposals == reference); a round's GPU time in the CLI's summary; the round without its CUDA graph; the block row the six drafts are read from (1, the checkpoint's `scored_query_slots`) |

**What the setup writes.** The config's `"args"`: `--pack` and `--native`, `--expert-cache auto`, `--spec 3
--spec-min-p 0.5`, `--mtp <the drafter>`, a layer split's `--trim-stage-weights --prefill-pipe` (the pipe: 4 x T4's
measured value, 500 on any other split with every expert in VRAM - a chunk's fixed expert gather over a token's
cost, measured on 2 x P40, where 300-1000 all read an 8K prompt ~45 % faster than 1 - else 1; `--calibrate` measures
this PC's own; the split itself is the config's `"layer_split"` key), `--prefill auto`, `--max-context`, `--kv int8`, `--kv-resident`,
`--vram-reserve-mib`, `--session-dir`, the conversation-cache family, `--pool-workers` on a multi-socket CPU,
`--expert-profile` / `--expert-profile-save`, and `--vision` with the elastic picture reader as Flash-Next's.
On a two-card NVIDIA box with mismatched cards (since 1.3.11) the setup writes `--peer-device 1` beside
`--expert-profile` instead of the split's `--layer-split` / `--trim-stage-weights` / `--prefill-pipe`: the larger
card runs every layer and the experts that fit on it, the smaller an expert-cache tier (the `--peer-device` row
above; the config's `"no_peer": true` forces the layer split back).
The `"env"`: QFN's layout tuning for this PC (the Flash-Next section's rows - the elastic slots, the split's
read-beside family, the NUMA keys, ...) plus the two below.

| Variable | Default | What it does |
|---|---|---|
| `SAGUARO_NO_LARGEPAGES` | 1 (the engine's default since PA9; the setup writes it) | the Flash-Next section's row: the resident pool takes 4 KB pages instead of the large-page attempt |
| `SAGUARO_MMQ_KQ` | 1 (the engine's default since PA9; the setup writes it) | the K-quant MMQ prompt kernels - the Flash-Next section's row |
| `SAGUARO_Q8_PACKED` | on with Strix Halo (gfx1151, the engine's arch defaults) and Pascal (its Q8_0 kernel), off elsewhere | `1`: the packed Q8_0 decode copy (gfx1151: +2.3 % decode); `0`: decode reads the GGUF layout - the same tokens (Pascal keeps its packed kernel either way) |

**The Infinity Cache (MALL) residency policy** (`SAGUARO_RDNA_MALL`, opt-in - load hints only, the tokens never change).
Idea from scoria (MIT, (c) 2026 WeiZheng Huang): on RDNA a normal weight load allocates in the MALL (the 96 MB Infinity
Cache on gfx1100, 64 MB on gfx1201), so a token's main weight stream evicts the small data the next verify step reads
again; a non-temporal load (`slc dlc`) streams past the MALL and leaves it alone. `1` makes the engine's main weight
streams read non-temporal - the BF16 dense projections (`bf16_f32_mmvf` family), the S27 expert kernels the
`SAGUARO_EXPERT_V2K` path runs, and the ncols = 1 Q8_0 / IQ4_NL / Q4_0 / Q5_0 MMVQ - while the hot set keeps normal
loads and stays cached across the verify steps: the MTP drafter's dense tensors and the DMTP draft head (marked at
load), the router, the norms and the MTP K/V window (kernels the policy never touches). gfx11 / gfx12 only; on any
other card, and in every CUDA / gfx906 / Metal build, the switch does nothing. The engine says
`saguaro rdna-mall: ACTIVE` on stderr at start when it is on - the card test's marker. The streams not wired yet (the
multi-column MMVQ family, the Split / per-entry experts, S26) and the Qwen4 hot set's size against the 64 MB MALL are
in `REPORT-rdna-mall-residency.md`; `tools/hip/mall_bench.hip` (scoria's bench, ported) shows the cache effect on the
card. The DS4 engine's own equivalent for its EXL3 decode kernels is `SAGUARO_DS4_EXL3_NT` above.

## Ling-3.2-air (saguaro-ling)

Engine `saguaro-ling` (`src/ling`), run and set up per [LING.md](LING.md). The elastic knobs go in the config's
`"env"` block; `1` turns a switch on, `0` off, unset the default. The family of the GLM elastic rows above.

| Variable | Default | What it does |
|---|---|---|
| `SAGUARO_LING_GIVE_BACK` | off | `1` (opt-in, NVIDIA / AMD): under memory pressure (below 4 GiB free or memory PSI 10) an unpinned RAM-tier layer at a time goes to the SSD, and is read back in the background once 8 GiB is free. The same answers; not with the GPU-fetch mode or `--tp` - see [LING.md](LING.md) |
| `SAGUARO_LING_ELASTIC_KV` | on where it works (CUDA's virtual-memory management, and ROCm's too since 1.2.9 where the HIP build has `hipMemCreate` / `hipMemMap` - a build without them keeps the caches static, as an APU's engine does; on every card of the split, none of them an APU) | the MLA layers' latent caches are one address-space reservation a card the size of the whole `--ctx`, and physical pages follow the conversation: a context not in use costs no VRAM (until this, every MLA layer paid its whole `--ctx` cache at the load, ~1.15 GB a layer at 1M). When the cache reaches into the expert pool's room the pool gives way (the layer with the most giveable slots, never below the route's experts plus two spares, only layers whose experts have a RAM/SSD copy to refill from); a span the cards still cannot back fails the request (ERR, the engine stays up) and rolls the cards that grew back. Off (`0`, or silently where the gate does not hold): the static per-layer caches as before - the same answers either way |
| `SAGUARO_LING_YARN_ELASTIC` | on when the context passes the trained length (`--ctx` > 262144) | the Ling rope has no trained extension; past 262144 the engine runs elastic YaRN (QFN's scheme): below the trained length every bit is the plain rotation, a conversation that crosses it re-rotates its stored k_pe rows to the YaRN level once (factor `--ctx` / 262144) and walks on - the continuation answers like the same conversation on a yarn-off start up to the crossing. Restore points that run past the trained length need it: loading one into a start without it is refused (ERR, the request alone) rather than read through the wrong rotation. `0`: past the trained length the context simply fills |
| `SAGUARO_LING_RESTORE_BG` | 1 | restore points' disk writes (`.lingrp`) run on a writer thread's queue (the shared BgWriter, `include/saguaro/program/bg_writer.hpp`), so a request's first token never waits for the write: the startup save and every cut mark's save go out behind the engine's back, a failed write is said on the serve thread ("ling restore: skipping save"), and the exits flush what is queued within 45 s and drop the rest, noting the drop. `0`: the synchronous write as before - the serve thread waits for the `.lingrp` write |

## Live API prices (`live_prices`, `SAGUARO_LIVE_PRICES`) - off by default

The web page's Saved line counts what the same tokens would have cost on each model's own API. **Off by default, and
nothing leaves the box for prices while it is off**: the figures then come from the table shipped with Saguaro
(`data/api-prices.json`, refilled from OpenRouter's public list by `tools/refresh_prices.py` at each release;
Settings > Savings says "built-in prices"). Turning it on - the switch in Settings > Savings (it saves
`"live_prices": true` in the run config - or, under llama-swap, which owns the run configs, in the install's savings
file `var/state/token-savings.json` this server already writes, read back at the start behind the environment and the
config), or
`SAGUARO_LIVE_PRICES=1` in the environment before a start - makes Saguaro
fetch OpenRouter's public model list (GET `https://openrouter.ai/api/v1/models`, no key) at most once a day, and at a
start whose cache has aged past a day, on a background thread that never delays a request or the start. The request
asks for nothing but the public list: it carries nothing about the user, the chats, the model or the machine, and
OpenRouter learns only that a Saguaro asked. The result is cached beside the token count with its fetch time; a fetch
that fails keeps yesterday's cache or the shipped table, with one log line, and tries again an hour later.
`SAGUARO_LIVE_PRICES=0` says no whatever the config holds and whatever the page's switch asks while the server runs:
the env beats the run config at the start and the switch at runtime, and a toggle against it is refused with the
reason, nothing saved; the switch off - the default - is the same no.  Right after the switch goes on the Savings
line still says "built-in prices" - nothing waits for the network - and from the first fetch's answer on it says
"OpenRouter, <date>".

## Test switches: a small machine on a big one

`SAGUARO_SIM_RAM_GB=<n>` makes the setup see a machine with n GB of RAM (what the machine already uses still counts
against it), and `SAGUARO_SIM_VRAM_GB=<n>` caps every detected GPU at n GB. They change only what the setup believes;
to make the engine live by it too, run it in a memory cgroup (`systemd-run --user --scope -p MemoryMax=<n>G`) and
hold the rest of the VRAM from another process (`tools/card_tests/lowmem_sim.sh`). A line on stderr says when one is on.

## Metal conversation slots

The Metal backend can optionally keep conversation snapshots on disk. Set
`SAGUARO_METAL_SLOTS` to a positive maximum slot count and `SAGUARO_METAL_SLOT_DIR`
to a private writable directory to enable it (disabled by default). Snapshot
files can contain conversation data. `SAGUARO_METAL_SLOT_MIN` sets the minimum
prompt length (default 1024 tokens); `SAGUARO_METAL_SLOT_GB` sets the total disk
budget (default 16 GB). DFlash does not support these snapshots.

<!-- GENERATED-SETTINGS-TABLE-START - do not edit between these markers by hand: python3 tools/gen_settings_doc.py writes this section from config/settings.toml -->

## User settings (`config/settings.toml`)

Every user setting the server and the setup know, generated from `config/settings.toml`. **A setting with a flag or key in the Replaces column: set it with that flag, or with that key at the top level of the model config.** In 1.4.0 it has no effect inside the config's `"settings"` block: a start says so in one line, and does not start when it is `api_key`, `host`, `allow` or `cors_origins`. A setting with an empty Replaces column goes into the `"settings"` block ([SETTINGS-TOML.md](SETTINGS-TOML.md)); `no_peer` goes there too. The Qwen engine stops the load on an unknown or invalid key in the block; `python3 tools/settings_schema.py <config.json>` checks it before a start. The `SAGUARO_*` engine switches above this table are a different layer; no setting here comes from the environment.

| Setting | Type | Default | Range | Replaces | Rule | What it does |
| --- | --- | --- | --- | --- | --- | --- |
| `aliases` | array of string | `[]` | item string | `aliases` | ERR-5 | Other names this model answers to - the loaded model's own names, served by the gate (ERR-5 names what is not found); an alias that is another installed model's name is warned at the start. |
| `allow` | array of string | `[]` | item string | `--allow`, `allow` | AUTH-1 | Answer only clients in these networks, e.g. 192.168.40.0/22 (AUTH-1's allowed clients before the auth seam); several separated by commas on the command line; this PC is always let in; empty (the default): every client host reaches. |
| `api_key` | string | `` |  | `--api-key`, `api_key` | ERR-3 | Require this key on /v1/* (Authorization: Bearer ... or x-api-key; ERR-3 without it) and on the dashboard; several separated by commas; the web page asks for it. |
| `attn_p40` | bool | `true` |  |  | PLAT-1 | The int8 decode attention's Pascal pass on a Pascal card (was SAGUARO_ATTN_P40): true (the default - on where the card is Pascal); false - the pre75 pass stands. |
| `backend` | string | `cuda` | one of: `cuda`, `hip`, `metal`, `intel` | `--backend`, `backend` | PLAT-1 | The GPU backend this install runs on (PLAT-1): Metal on Apple Silicon, HIP on supported AMD; Intel is refused until its engine is built (PLAT-8); the setup picks it, the config records it. |
| `cors_origins` | array of string | `[]` | item string | `cors_origins` | ERR-4 | Browser pages allowed to call /v1/* from another origin (ERR-4 refuses a cross-origin page without them); absent: none. |
| `dirty_cap_mb` | int | `512` | int at least 0 |  | PERS-1 | The session folder's save-write pacing cap, in MiB (was SAGUARO_DIRTY_CAP_MB; save-tuning, issue #16): the folder's writer lets this many unwritten bytes stand before it waits for what it wrote - 512 (the default, the measured one), 0 - off (the kernel writes when it chooses). Only the writer thread waits: no request does, no save is dropped. The old env name is still read at load (one notice line) when the settings block does not name this key. |
| `drafter` | string | `mtp` | one of: `mtp`, `dflash2`, `dmtp` | `--draft` | DRAFT-1 | How the model drafts (DRAFT-1): its own MTP block (the default), a DFlash2 drafter, or Qwen4-35B-A3B's DMTP block; the setup writes it into the engine's arguments. |
| `drafting` | string | `auto` | one of: `auto`, `measure`, `on`, `off`, `mtp`, `dflash2` | `--drafting`, `--no-speed-calibration`, `drafting` | DRAFT-1 | Whether and how the drafter runs (DRAFT-1): the setup's auto - measured at the engine's start, measure - the speed calibration keeps it only if it is faster on this PC, on - draft with it, off - without it; the QFN engine reads the same config key with its own drafter choice (auto, mtp, dflash2 or off - strata_control/drafting.py's MODES; a value it does not know falls back to auto). |
| `exit_on_fail` | bool | `false` |  | `--exit-on-fail` | CFG-1 | End the process when the model fails to load, instead of keeping the port up with the page that says what went wrong; under a supervisor the process ends on a failed load either way. |
| `fit_max_tokens` | bool | `false` |  | `--fit-max-tokens`, `fit_max_tokens` | ERR-2 | Clamp max_tokens to the remaining context instead of rejecting the request (the default rejects with a 400, ERR-2, like llama.cpp). |
| `full_context_conversations` | int | `parallel` | int at least 0 |  | CTX-3 | How many conversations get a full-context guarantee - G, the CTX-3 guarantee's conversation count; "parallel" (the default) = every conversation, as 1.3.10. |
| `gdn_p40` | bool | `true` |  |  | PLAT-1 | A decode window's GatedDeltaNet step on the Pascal kernel that loads every token's inputs while the head's state is on its way (was SAGUARO_GDN_P40): true (the default - on on a Pascal card, where the kernel's arch guard allows), false - gdn_step_norm_multi_kernel. Bitwise that kernel's values. The old env name is still read at load (one notice line) when the settings block does not name this key. |
| `gpus` | array of int | `[0]` | item int, at least 0 | `--gpu`, `--gpus`, `gpu` | PLAT-3 | The GPU(s) this model runs on, as nvidia-smi (CUDA) / KFD topology (HIP) numbers them; several split the model's layers across them (up to 16, PLAT-3); absent or empty: GPU 0, as 1.3.10. |
| `hc_p40` | string | `auto` | one of: `auto`, `on`, `off` |  | PLAT-1 | Qwen4-35B-A3B's hyper-connection projections (Q8_0): a second copy in the order the P40 kernel's lanes read them, one load bringing 16 (down) or 8 (up) bytes (was SAGUARO_HC_P40; on on sm_60 / sm_61 where the packed copies fit without shrinking the expert cache below every expert): "auto" (the default) - the measured default, given back when the cache would shrink; "on" - forced even then (the log says so); "off" - the GGUF-layout read. |
| `host` | string | `127.0.0.1` |  | `--host`, `host` | CFG-1 | Where the server listens: 127.0.0.1 this PC only (the default), 0.0.0.0 also other devices on your network - set api_key too; the run scripts pass none, the config can. |
| `idle_unload_s` | float | `0` | float at least 0 | `--idle-unload`, `idle_unload_s` | MEM-10 | Unload the model after this many seconds without requests, so other programs can use the GPU memory and the RAM (MEM-10); the next request loads it again; 0: never (the default). |
| `ignore_machine_profile` | bool | `false` |  |  | CFG-6 | true: ignore the machine tuning profile (var/tuning/<device-key>.toml) and run the compiled defaults; the release gate sets it (CFG-6). |
| `layer_split` | string | `auto` |  | `layer_split` | PLAT-3 | The layer split across several GPUs (PLAT-3): "auto" (the default - the engine's own shares) or the first layer of each later GPU's share, e.g. "18" or "16,32"; a hand-tuned split, kept by a setup again. |
| `live_prices` | bool | `false` |  | `live_prices` | CFG-1 | Live API prices in the savings ledger (Settings > Savings); off by default; the environment's switch and a supervised start's kept choice ride over it, as today. |
| `load_by_name` | bool | `false` |  | `load_by_name` | SCHED-13 | A chat request whose "model" names another installed model switches to it first (SCHED-13, like llama-swap); needs model_management; off (the default): the request is refused with a 409 naming the loaded model. |
| `loop_guard` | bool | `true` |  | `loop_guard` | CFG-1 | The loop guard (serve/loop_guard.py), on unless false; a request's own "loop_guard": true still turns it on for that request when it is off here. |
| `max_context` | int | `32768` | int at least 1 | `--context` | CTX-1, CTX-2 | Context length in tokens: a request that fits is answered (CTX-1), the only size refusal is ContextTooLong (CTX-2); the generic default, the setup's own per family when absent (DeepSeek, MiniMax, QFN: 65536; GLM-5.3-Flash: 32768). |
| `mcp` | table | (from its fields) |  | `mcp` | CFG-1 | The MCP client's limits (serve/mcp.py's settings_from): the run config's optional "mcp" block; a key it does not know is ignored with a line, as today. |
| `mcp.timeout_s` | float | (none - stays absent) | float at least 0 |  | CFG-1 | Seconds a tool call may run before it gives up; the reader refuses 0 and below (a number of seconds greater than 0). |
| `mcp.start_timeout_s` | float | (none - stays absent) | float at least 0 |  | CFG-1 | Seconds an MCP server may take to start before it is given up on; the reader refuses 0 and below. |
| `mcp.max_result_chars` | int | (none - stays absent) | int at least 1 |  | CFG-1 | A tool result's characters cap, 1 or more; the reader refuses 0 and below. |
| `mcp.max_rounds` | int | (none - stays absent) | int at least 1 |  | CFG-1 | Tool-call rounds one request may use, 1 or more; the reader refuses 0 and below. |
| `mcp_servers` | table (free-form) | (free-form) |  | `--mcp-config`, `mcp_servers`, `mcpServers` | CFG-1 | MCP servers the web app's chat can use their tools from, Claude Desktop's shape (name -> {command, args, env} or {url}); --mcp-config names a JSON file whose servers win a name clash. |
| `memory_mode` | string | `shared` | one of: `shared`, `dedicated` |  | MEM-11 | shared (default): the box runs other things and memory is given back under pressure (MEM-9); dedicated: only the LLM runs here and the guarantee is locked at load. |
| `mmap_experts` | string | `auto` | one of: `auto`, `on`, `off` | `--mmap-experts` | MEM-7 | DeepSeek: the experts VRAM does not hold - read in place from the files (auto, the default), or off: copied into RAM (SAGUARO_DS4_REQUIRE_ALL_RAM=1 takes all of them); MEM-7's expert tiers. |
| `model_management` | bool | `true` |  | `model_management` | SCHED-13 | llama.cpp's model management - /models/load, /models/unload, /models/sse (SCHED-13's switching API): on unless false. |
| `mtp` | bool | `true` |  | `mtp` | DRAFT-1 | The draft layer's switch as the QFN engine reads it (DRAFT-1): false - every start takes the draft layer's options out of the engine's arguments (the person's key: setup carries it over when it writes the config again, the app's Models settings write it); absent or true: on. |
| `no_peer` | bool | `false` |  | `no_peer` | PLAT-3 | The user's "no peer tier" answer (setup-peer-device-mismatch, 1.3.11): false (the default) - two mismatched NVIDIA cards may run the engine's --peer-device pair when the fit allows (tools/qfn_fit.py's peer_pair / peer_holds); true - the layout stays the layer split's, byte for byte, and the setup carries the answer over (the forced layer split survives the setup again).  The old top-level config key "no_peer" keeps working (the entry's replaces). |
| `oom_priority` | string | `neutral` | one of: `engine_first`, `neutral`, `engine_last` |  | MEM-9 | Which process the OOM killer takes first when the host runs out of memory: engine_first (+500 - the engine yields so the desktop/game survives and the server restarts it, MEM-9's game wins; the shared/gaming PC's answer), neutral (0, today's posture), engine_last (-500 - a dedicated LLM server protects the engine). Linux only; elsewhere the key is accepted and logged as not applicable. Lowering below 0 needs CAP_SYS_RESOURCE - the log says so when it is not permitted. |
| `open_browser` | bool | `true` |  | `open_browser` | CFG-1 | false: a start never opens the browser (the same as SAGUARO_NO_BROWSER=1); the --open action form still opens it once when a start is given it. |
| `p40_expert` | bool | `true` |  |  | PLAT-1 | The grouped expert kernel's Qwen4 Q5_K / Q6_K gate / up and Q6_K down on the fewer-waits register kernels where the sm_61 and shape guards allow (was SAGUARO_P40_EXPERT): true (the default - issue #34 / D-063: off cost a P40 14-22 % of decode, so the setting is on again; the switch is inert on every other card, the kernels' own sm_61 and shape guards keeping it out); false - sm61_grp_kernel takes them with row_dot's bits. The register kernels carry the pre-1.4 grouped kernel's values (the reporter's summation order, not token-identical to SAGUARO_SM61_EXPERT_GRP=0's), the faster of the two. |
| `p40_shgate` | bool | `true` |  |  | PLAT-1 | The shared expert's gate row runs with the P40 router entry, applied by the combine (was SAGUARO_P40_SHGATE, default 1): true (the default); false - the gate row goes its own way. |
| `parallel` | int | `1` | int 1..32 | `--parallel`, `parallel` | SCHED-3 | How many requests are answered at once - the step's rows (SCHED-3); per-family caps: GLM-5.3-Flash, DeepSeek-V4.1-Flash and MiniMax-M3.1-Flash at most 8, Qwen3.8-Flash-Next up to 32. |
| `pin_model` | bool | `false` |  | `--pin-model`, `pin_model` | SCHED-13 | Pin the model that runs: a request that would switch it (llama.cpp's /models/load, a chat's load-by-name, an Ollama /api request naming another installed model) is refused with a 409 naming the loaded model (SCHED-13); the Models page's Switch still works. |
| `port` | int | `8080` | int 1..65535 | `--port`, `port` | CFG-1 | The dashboard's and the API's port (the default 8080; the server started alone without saguaro.py takes 8095); a start on a taken port stops there with that reason. |
| `prefill_mmq_skip` | string | `` |  |  | PLAT-1 | The HIP prompt MMQ's class exclusion (was SAGUARO_PREFILL_MMQ_SKIP; with SAGUARO_DENSE_MMQ=1): a comma-separated list of tensor classes that stay on the FP16 route instead of the int8 MMQ - the review's KL arms. Empty (the default) skips nothing; the engine names the list once when it first runs. sm61_dense_mmq_skip names the same list for the sm_61 MMQ. The old env name is still read at load (one notice line) when the settings block does not name this key. |
| `priority` | string | `normal` | one of: `high`, `normal`, `low` | `priority` | SCHED-4 | The queue level a request without its own runs at (SCHED-4's old classes: low -> 2, normal -> 5, high -> 8); "low" makes every request on this server step aside for other clients' normal ones. |
| `priority_idle_s` | float | `5` | float at least 0 | `priority_idle_s` | SCHED-8 | The idle rule (SCHED-8): a low-priority request starts, or resumes after a pause, only when nothing normal or high runs or waits and none finished within this many seconds (the default 5); 0: no grace. |
| `qkv_packed` | string | `auto` | one of: `auto`, `on`, `off` |  | PLAT-1 | The merged attn_qkv / attn_gate views (Q8_0) get packed planes for the decode too, bitwise the GGUF-layout kernel's values (was SAGUARO_QKV_PACKED; on on sm_60 / sm_61 with the Pascal Q8_0 kernel, under the same expert-cache gate): "auto" (the default), "on" - forced even when the cache would shrink, "off" - the GGUF-layout kernel. |
| `qsa_beside` | int | `2` | int at least 0 |  | PLAT-1 | Blocks per SM the query projection beside the sparse attention's indexer launches at most (was SAGUARO_QSA_BESIDE; with SAGUARO_SIDE_MIXER and SAGUARO_Q8_SM60): 2 (the default), 0 - the usual number. The same output either way; the indexer's small kernels find room beside it. The old env name is still read at load (one notice line) when the settings block does not name this key. |
| `ram_budget_gib` | float | `auto` | float at least 0 | `--ram-budget-gib` | CTX-3 | The model holds at most this many GB of RAM, the rest is read from the SSD (CTX-3's host capacity); "auto" (the default): the setup's RAM question, or the model's own fit where it is not asked. |
| `ram_cap_mib` | int | `0` | int at least 0 |  | CTX-3 | Cap on the host RAM the planner may use, in MiB - subtracted from the host capacity (CTX-3); 0 = no cap, as 1.3.10. |
| `rank_ceiling` | int | `5` | int 0..9 | `rank_ceiling` | SCHED-4 | The principal's rank ceiling: the highest rank (0-9) a request on this server may run at when its API key names no ceiling of its own ("max_rank"); a request may lower its rank, never raise it past this; the default 5 (the ceiling with no principal, behind llama-swap, D-018). |
| `reasoning_effort` | int or string | `auto` | int 1..100 | `reasoning_effort` | CFG-1 | The thinking level a request runs at when it names none: a named effort (none, low, medium, high, xhigh, max, auto...) or DeepSeek's budget 1..100; "auto" (the default): the model's own default level. |
| `router_p40` | int | `16` | int 0..16 |  | PLAT-1 | The P40 router's block warps (was SAGUARO_ROUTER_P40): 16 (the default - sixteen warps, 16 blocks); 8 - eight warps (33 blocks); 0 - the P40 router path off. |
| `router_p40_dry` | bool | `true` |  |  | PLAT-1 | The P40 router's dry run (was SAGUARO_ROUTER_P40_DRY): true (the default); false - off. |
| `sampling` | table | (from its fields) |  | `sampling` | CFG-1 | Defaults for the sampling fields a request leaves out, so a plain client gets configured sampling instead of greedy; the request's own fields always win; a bad value refuses to start the server, an unknown key is named at startup and ignored. |
| `sampling.temperature` | float | (none - stays absent) | float at least 0 |  | CFG-1 | 0 = greedy (the request's own temperature always wins). |
| `sampling.top_p` | float | (none - stays absent) | float 0..1 |  | CFG-1 | Nucleus sampling; the load refuses 0 and anything above 1. |
| `sampling.top_k` | int | (none - stays absent) | int 1..64 |  | CFG-1 | The sampled path takes an integer 1..64. |
| `sampling.min_p` | float | (none - stays absent) | float 0..1 |  | CFG-1 | Min-p sampling, 0..1. |
| `sampling.presence_penalty` | float | (none - stays absent) | float at least 0 |  | CFG-1 | OpenAI's presence penalty, 0 or more. |
| `sampling.frequency_penalty` | float | (none - stays absent) | float at least 0 |  | CFG-1 | OpenAI's frequency penalty, 0 or more. |
| `sampling.repetition_penalty` | float | (none - stays absent) | float at least 0 |  | CFG-1 | The repetition penalty; the load refuses 0 and below (1 = off). |
| `sampling.penalty_last_n` | int | (none - stays absent) | int at least -1 |  | CFG-1 | How far back the penalties reach: 0 no penalties, -1 the whole context. |
| `sampling.seed` | int | (none - stays absent) | int at least 1 |  | DET-4 | A positive integer: seeded sampling - DET-4's counter RNG keyed (seed, request, position). |
| `sampling.experimental_speed_projection` | bool | (none - stays absent) |  |  | CFG-1 | The default for requests that leave it out, when the engine has the vector. |
| `scores_p40` | bool | `true` |  |  | PLAT-1 | The P40 scores kernel on a Pascal card (was SAGUARO_SCORES_P40): true (the default - on where the card is Pascal); false - the generic scores stand. |
| `session_saves` | string | `on` | one of: `on`, `evict`, `off` | `--session-saves` | PERS-1 | When a QFN engine's saved conversations reach the disk (PERS-1): on (the default) - every finished turn is appended to its session file; evict - only when a conversation leaves the RAM/VRAM cache and at the exit; off - nothing is saved (--session-dir-gib 0), conversations live in RAM only. |
| `slot_save_path` | string | `` |  | `--slot-save-path`, `slot_save_path` | ERR-11 | Enable POST /slots/0?action=save\|restore (llama-server's API, ERR-11's storage errors): the conversation the engine holds, to or from this directory between two requests; empty (the default): off; the QFN engine only - a parallel run answers 501. |
| `sm61_dense_mmq` | bool | `false` |  |  | PLAT-1 | The prompt path's Q8_0 dense projections through llama.cpp's int8 MMQ (dp4a) on sm_61 (was SAGUARO_SM61_DENSE_MMQ): false (the default - the dequantize + cuBLAS route), true - the int8 MMQ (the prompt read +12 to +15 % on 2x Tesla P40). Not token-identical: the activations round to q8_1, as decode rounds them, so greedy answers can differ. Decode is unchanged. The old env name is still read at load (one notice line) when the settings block does not name this key. |
| `sm61_dense_mmq_skip` | string | `` |  |  | PLAT-1 | The sm_61 int8 MMQ's class exclusion (was SAGUARO_SM61_DENSE_MMQ_SKIP; the review's KL arms): a comma-separated list of tensor classes that stay on the FP16 dequantize + cuBLAS route instead of sm61_dense_mmq's int8 MMQ. Empty (the default) skips nothing; the engine names the list once when it first runs. prefill_mmq_skip names the same list for the HIP prompt MMQ. The old env name is still read at load (one notice line) when the settings block does not name this key. |
| `sm61_pattn_scores` | string | `exact` | one of: `exact`, `dp2a`, `dp4a` |  | PLAT-1 | The prompt path's sparse-attention scores on sm_61 (Qwen4-35B-A3B, int8 K/V, a pre-sm_75 CUDA build): exact (the default - every int8 key code converted to float, bit for bit the decode path's scores), dp2a - the query rounded to 16 bits and multiplied as integers, dp4a - the query rounded to 8 bits, the faster one with the larger rounding. dp2a and dp4a are not token-identical, so greedy answers can differ. Decode is unchanged. |
| `spec_pipe` | bool | `false` |  |  | DRAFT-1 | 1.3.11's window-ahead pipe (issue #17; was the SAGUARO_SPEC_PIPE env switch, off by default): false (the default) - off; true - a conversation decoding alone on a two-card layer split (--batch-mtp, two groups, one stage pair) runs the next window from the MTP drafts (or copied text) on the first card while the second finishes the current one; a wrong guess is rolled back (the verdict gates every row, so the tokens are the same).  The start logs one line saying ACTIVE or not taken and why. |
| `spec_pipe_adapt` | float | `0.0` | float at least 0 |  | DRAFT-1 | Below the running draft-acceptance mean, the window ahead takes the short mode's rows and gate (was SAGUARO_SPEC_PIPE_ADAPT; 0: off - the default): 0. |
| `spec_pipe_chain` | int | `7` | int 1..7 |  | DRAFT-1 | The drafts the drafter chains when the key is on (was SAGUARO_SPEC_PIPE_CHAIN; clamped to 1..7): 7 (the default). |
| `spec_pipe_copy` | int | `6` | int at least 0 |  | DRAFT-1 | The shortest match whose text is guessed from (was SAGUARO_SPEC_PIPE_COPY; 0: never): 6 (the default). |
| `spec_pipe_copy_rows` | int | `8` | int 2..8 |  | DRAFT-1 | The rows copied text takes (was SAGUARO_SPEC_PIPE_COPY_ROWS; clamped to 2..8): 8 (the default). |
| `spec_pipe_gate` | float | `0.69` |  |  | DRAFT-1 | The draft probability the window ahead takes (was SAGUARO_SPEC_PIPE_GATE): 0.69 (the default). No min: the old env parse had no floor and the engine's parse matches it - unlike spec_pipe_adapt / spec_pipe_gate_lo, whose 0 is the documented floor. |
| `spec_pipe_gate_lo` | float | `0.2` | float at least 0 |  | DRAFT-1 | The short mode's gate (was SAGUARO_SPEC_PIPE_GATE_LO): 0.2 (the default). |
| `spec_pipe_rows` | int | `4` | int 2..8 |  | DRAFT-1 | The window ahead's rows (was SAGUARO_SPEC_PIPE_ROWS; the engine clamps to 2..8): 4 (the default). |
| `spec_pipe_rows_lo` | int | `2` | int 2..8 |  | DRAFT-1 | The short mode's rows (was SAGUARO_SPEC_PIPE_ROWS_LO; clamped to 2..8): 2 (the default). |
| `thinking_budget` | int | `model` | int at least 0 | `thinking_budget`, `reasoning_budget_tokens` | CFG-1 | Cut a conversation's thinking at this many tokens (then the answer): "model" (the default) - the model's own default budget; 0 - no limit, the model ends its own reasoning; the QFN configs' "reasoning_budget_tokens" is the same setting. |
| `tokenizer` | string | `` |  | `--tokenizer`, `tokenizer` | CFG-1 | The pack's tokenizer directory; empty (the default): the install's pack tokenizer (pack/full/tokenizer), falling back to a byte tokenizer when absent. |
| `topk_p40` | bool | `true` |  |  | PLAT-1 | The P40 top-k kernel on a Pascal card (was SAGUARO_TOPK_P40): true (the default - on where the card is Pascal); false - the generic top-k stands. |
| `turbo` | table | (from its fields) |  |  | DET-6 | The lossy mode's model config - availability and level; chats opt in per chat, Turbo and exact caches never cross (LIFE-I5). |
| `turbo.available` | bool | `false` |  |  | DET-6 | The model config makes Turbo available; with false the page shows no button and a request asking for it gets ERR-2 (DET-6). |
| `turbo.level` | table | (from its fields) |  |  | DET-6 | The level Turbo runs at for this model, for example drop 3 (DET-6). |
| `turbo.level.drop` | int | `0` | int 0..9 |  | DET-6 | Drop the N lowest router weights per token, 0..9 (serve/turbo_live.py's drop); 0 = exact (DET-6). |
| `turbo.level.skip` | string | `off` | one of: `off`, `ssd`, `ram` |  | DET-6 | Skip experts read from SSD ("ssd") or not resident in VRAM ("ram"), or "off" (serve/turbo_live.py's skip); off = exact (DET-6). |
| `turn_log` | bool or string | `false` |  | `turn_log` | OBS-2 | Record every turn as one JSON line too (OBS-2's schema): true - beside the engine log; a string - that path; false or absent (the default): off. |
| `user_args` | array of string | `[]` | item string | `user_args` | CFG-1 | The engine options the person set by hand (strata_control/user_args.py): merged over the generated arguments at every start, the person's value winning a same-flag clash, so a setup run or the app rewriting "args" cannot undo them (#3216 #3215 #3270); empty (the default): none. |
| `vision` | table | (from its fields) |  | `--no-vision`, `--vision-gpu`, `vision`, `vision_off` | MEM-12 | The picture encoder: its files, its card and how it shares memory (MEM-12's vision loan); --no-vision takes the entry out (text only), --vision-gpu N pins it to card N, a setup again keeps it - the Models page's toggle moves it between "vision" and "vision_off". |
| `vision.exe` | string | (none - stays absent) |  |  | MEM-12 | The image encoder's executable (the setup writes it). |
| `vision.mmproj` | string | (none - stays absent) |  |  | MEM-12 | The encoder's model file (the mmproj GGUF). |
| `vision.model` | string | (none - stays absent) |  |  | MEM-12 | The text model the encoder reads pictures with; absent: the mmproj alone (Inkling 2's encoder). |
| `vision.gpu` | bool or int | (none - stays absent) |  |  | MEM-12 | true: the engine's first card, as before; a number: that card alone, resident - its ~2 GB come off that card instead of the model's own (--vision-gpu); false: the CPU; absent: the model's first card, on demand, lending the expert pool's tail (MEM-12). |
| `vision.threads` | int | (none - stays absent) | int at least 1 |  | MEM-12 | The encoder's CPU threads when it runs on the CPU. |
| `vision.max_tokens` | int | (none - stays absent) | int at least 1 |  | MEM-13 | The picture's image-token cap; absent: the largest of 4096 / 2048 / 1024 whose measured footprint stays within 15% of the card (MEM-13's planned loan at the tower's maximum input). |
| `vision.min_tokens` | int | (none - stays absent) | int at least 0 |  | MEM-13 | mtmd's image_min_tokens (Qwen4: 64, its processor's), as QFN's reader passes it. |
| `vision.no_flash_attn` | bool | (none - stays absent) |  |  | MEM-13 | Full-precision attention in the encoder (GLM-5.3's on a GPU: cosine 0.9997 vs 0.999). |
| `vision.no_pad_resize` | bool | (none - stays absent) |  |  | MEM-13 | Pictures stretched to the smart_resize size, not padded (Qwen4). |
| `vision.resident` | bool | (none - stays absent) |  |  | MEM-12 | The encoder stays resident beside the model, holding its VRAM; absent: on demand - it starts for a picture in memory the model lends and ends after it (MEM-12's loan). |
| `vision.elastic` | bool | (none - stays absent) |  |  | MEM-12 | true: QFN's elastic reader - the encoder stays down until a picture needs it and starts and ends with the pictures (QFN's picture reader class). |
| `vision.elastic_mib` | int | (none - stays absent) | int at least 0 |  | MEM-12 | MiB the expert cache keeps free for the elastic encoder when a picture arrives (MEM-12's loan); absent: the engine's 2048 - the setup adds the engine's prompt reserve to it where it writes vram_elastic. |
| `vision.elastic_idle_s` | float | (none - stays absent) | float at least 0 |  | MEM-12 | The elastic encoder stops after this many seconds without a picture (its VRAM back at once); absent: the engine's 30. |
| `vision.elastic_keep_s` | float | (none - stays absent) | float at least 0 |  | MEM-12 | The encoder's weight files stay hot in the OS file cache this many seconds after it stops, so the next restart loads from RAM (the cheap-restart state); absent: the engine's 600; 0: off. |
| `vram_cap_mib` | array of int | `[]` | item int, at least 0 |  | MEM-10 | Per-GPU caps on the VRAM the planner may use, in MiB, one entry per GPU (ARCH 4's vram_cap_mib[]); 0 or absent = no cap, as 1.3.10. |
| `vram_elastic` | bool | `false` |  | `vram_elastic` | MEM-12 | true: the QFN engine starts with --vram-elastic and its segmented expert cache keeps room for the picture encoder (MEM-12's loan on the VRAM-command path - one NVIDIA card at parallel 1, where the batch slots have no room to give; NVIDIA only, the engine answers VRAM then); the setup writes it where that is the only lend path; false or absent: off. |
| `vram_reserve_mib` | int | `auto` | int at least 0 | `--vram-reserve-mib` | MEM-10 | VRAM in MiB the expert pool leaves free on each GPU for the driver, the desktop and other programs (MEM-10); "auto" (the default): the setup's per-card rule (512-3072 MiB by card, display and memory). |

<!-- GENERATED-SETTINGS-TABLE-END -->
