# Tuning guide

What to try on **your** machine, and in what order. [SETTINGS.md](SETTINGS.md) is the complete reference for every
switch; this page is the path through it. Back to the [README](../README.md).

Read it with two things beside you: your config (`saguaro-<model>.json`) and `./saguaro.sh --report`
(`saguaro-report.txt`: this PC, the setup and the engine log's speed lines). Every number below says **where it was
measured** (card, count, CPU); a number measured on one machine is a starting point on another, not a promise.

## 1. First: measure, then change one thing at a time

1. `./saguaro.sh --setup` sizes the config for this PC (GPUs, RAM, SSD); `./saguaro.sh --calibrate` then measures
   what only this PC can answer (about 10-15 minutes, the GPU(s) to itself - stop a running server first). What it
   measures depends on the engine:
   - **Qwen3.8-Flash-Next**: the PCIe share (`--pcie-frac`), the draft floor (`--spec-min-p`) and the CPU worker
     count (`--pool-workers`), and the Lamina drafter on and off (`./saguaro.sh --speed-calibration` measures that
     one again any time). On a layer split the prompt pipeline rate `--prefill-pipe` is this PC's b/a in tokens,
     which the calibration measures too; an unmeasured PC gets `1` (even chunk counts only).
   - **GLM-5.3-Flash**: the CPU lane's threads and the PCIe share (`SAGUARO_GLM_CPU_LANE`, `SAGUARO_GLM_PCIE_SHARE`,
     `SAGUARO_GLM_READ_CHUNKS` when part of the model is on the SSD).
   - **DeepSeek-V4.1-Flash**: the GPU grouping (`--tp`) and `--cpu-threads`, one engine start each.
   - **MiniMax-M3.1-Flash**: the prompt chunk (`--chunk`) and the matrix products' library (`--prefill-gemm`).
   A setting is kept only when it beats the engine's own by a margin the calibration sets (3% for the Qwen and GLM
   settings, 5% for DeepSeek's GPU grouping, a prompt-speed margin for MiniMax's chunk); the result goes into the
   config, and a setup again keeps it.
2. `./saguaro.sh --bench` before and after **each** change (three greedy 256-token answers, the median, plus 2K-
   and 8K-token prompts; it writes `saguaro-bench.txt`). Runs drift a few percent: repeat a comparison three times,
   and change one thing at a time.
3. `./saguaro.sh --report` to share what you see - a [GitHub issue](https://github.com/ksanislo/saguaro/issues)
   with it is how this guide learns real numbers for machines we do not own.

## 2. By machine shape

### Several cards (a layer split)

- **`--prefill-pipe auto`, measured by the engine.** A split reads a prompt through its stages at once; the chunks are
  sized by this PC's b/a in tokens (a chunk's fixed cost - the expert gather or stream - over a token's). Since 1.3.2
  the setup writes `--prefill-pipe auto`: each stage times the chunks it reads anyway, the engine fits b and a, logs
  `prefill-pipe auto: b/a N tokens from M reads` once and saves it beside the expert profile (`prefill-pipe.txt`) for
  the next start of the same setup (since 1.3.11 the row also names parallel, resident budget, quant, build and VRAM
  residency, with its date and read count; a saved value more than 2x off the run's first fit is replaced at once). Our 4x Tesla T4 box seeds it with its measured 1536 (UD-Q4_K_XL) / 6144 (Q8_0) (`auto:1536`); a
  2x P40 box settles near 500 (issue #4). A number (`--prefill-pipe 500`) still fixes it.
- **Balance the split by FREE VRAM per card, not by layer count.** The engine's `auto` split already prices each
  card's room for experts after its layers' weights and state; a hand-written split should leave the cards' free
  VRAM even, and the card that hosts the picture encoder (and the embeddings) takes fewer layers - it needs the
  room. The engine log's per-card slot line, `CUDA0 ... (budget ... free)`, says how much of a card's budget is
  left: one card near zero while another has room is the sign of an uneven split. GitHub #1's hand-written 2x P40
  config split the 48 layers 24/24 and left CUDA0 with a budget of about 2 MiB free while the other card had room:
  the vision encoder sat on that card. `--vram-reserve-mib` (700) and `--vram-reserve-later-mib` ("a card that
  drives no display needs less") set aside the room each card keeps.
- **Pin the clocks on cards that never ramp.** A Tesla T4 idles its clock down while it waits its turn in the
  split: Hy4-Flash on our 4x T4 wrote 7.6 tok/s with the clocks unlocked and 15.4 with them locked
  ([HY4-FLASH.md](HY4-FLASH.md)); our T4 figures are taken locked, as the serving setup runs them:
  `sudo nvidia-smi -lgc 1590,1590` (undo: `sudo nvidia-smi -rgc`). The power cap still applies, so this cannot
  overheat the cards.
- **`--pcie-frac` and the slots.** The share of the RAM-tier experts copied over PCIe and run on the GPU instead
  of on the CPU: a fast link and a slow CPU want more, a laptop's x8 link or a fast CPU want less - `--calibrate`
  measures it. A card behind a narrow slot wants a different CPU-lane count from its neighbour: GLM's
  `SAGUARO_GLM_CPU_LANE0` / `SAGUARO_GLM_CPU_LANE1` (an RTX 4070 Ti SUPER on PCIe 3.0 x4 beside an RTX 5070 Ti on
  4.0 x16: 6 / 2 threads beat the default 4 / 4, [SETTINGS.md](SETTINGS.md)).
- **Measuring a switch on a split: `tools/card_tests/p40_sweep.sh` takes the split's own config.** Point `CFG=` at
  the layer-split config and the sweep measures the **split** as one unit, not each card: every card the config's
  `gpu` names is checked sm_6x (a P40 / P100; `ALLOW_OTHER_GPU=1` for another 6.x box), every run samples **every**
  card's clocks / power / throttle state and a pair counts only when each card of both runs shares its state, and the
  result is one table for the config. Each arm sets its switch **explicitly** - the off arm the switch's documented
  off value, never unset (on Pascal the `SAGUARO_SM61_DEFAULTS` table turns `SAGUARO_PATTN_SM60` **on**, so an unset
  off arm would run "on") - and a spec whose off arm would not change the engine's default is refused (`SAGUARO_GDN_CHUNK=1`:
  the wmma path *is* the default). The config's model picks the switch list (Qwen4 -> the Qwen4 list, which adds the
  Pascal Q8 rows `SAGUARO_Q8_SM60` / `SAGUARO_MTP_Q8_SM60` and the prompt MMQ path `SAGUARO_MMQ_DIRECT`; otherwise the
  Flash-Next list); `SWITCHES=` or the script's own "only" option still override. `--prefill-pipe` is left to the config (the split's engine
  arg, not a switch), and the script's dry-run mode prints the plan - switches, runs, wall time, the cards - without starting a
  server or touching a card.
- This subsection was measured on our 4x Tesla T4, and on a 2x Tesla P40 box (issue #4: Qwen4-35B-A3B Q8_0, layer
  split at 22, 55.0 tok/s with drafting, 656-708 tok/s reading - [BENCHMARKS.md](BENCHMARKS.md)). On other cards treat it
  as "try and `--bench`", and send a `--report` back.

### Qwen4-35B-A3B on several GPUs

Since 1.3.0 Qwen4-35B-A3B runs on QFN's own engine (1.3.0 / 1.3.1: `saguaro-qfn-qwen4`, compiled for its sizes;
since 1.3.2 the one `saguaro-qfn`, the same program and settings as Qwen3.8-Flash-Next), so the Flash-Next items above apply as they are: a multi-card setup writes a layer split
(`"layer_split"` in the config, handed to the engine as `--layer-split`; 11,22,33 on 4x Tesla T4), the measured
prompt pipe (`--prefill-pipe`, `auto` measures it on each split), `--pool-workers` and the NUMA keys. Lock the T4
clocks for any layer split - the "Pin the clocks" item above; the setup says so.

- **Mismatched two-card pairs (since 1.3.11):** a two-card NVIDIA (CUDA) box whose cards are mismatched - the
  smaller card's VRAM under 60 % of the larger's, and the larger holding everything but the experts plus a real
  expert share - runs the engine's `--peer-device` expert-cache tier instead of the layer split: the larger card
  every layer and the experts that fit on it, the smaller the experts that do not fit (measured, Qwen4
  UD-Q4_K_XL, one chat, Tesla P40 24 GB + GTX 1080 8 GB: prompt reads 6K/24K/45K 768/752/719 -> 1071/1084/1019
  tok/s, +39-44 %; decode at 3K/45K context 66.5/53.8 -> 64.6/59.8 tok/s; all 10240 experts on the two cards).
  Equal or near-equal cards keep the layer split; `"no_peer": true` in the config forces it back
  ([SETTINGS.md](SETTINGS.md#qwen4-35b-a3b-saguaro-qfn)).

- **What it does** (4x Tesla T4, UD-Q4_K_XL, clocks locked; CHANGELOG 1.3.0): one chat 92 tok/s with drafting, 4 chats
  +30 % and 8 chats +64 % over the earlier engine, a 64K-token prompt read 17.6 s (2.4x faster), an 8K read 1.5x.
- **Drafting** uses the model file's own MTP block (`--mtp <the model file>`, built at load in ~5 s): ~89 % of the
  drafts accepted, near-identical answers (a near-tie can differ - [USING.md](USING.md)).
- The earlier Qwen4 engine's `SAGUARO_Q36_*` settings and its split flags are gone with it (1.3.0); a config that still
  carries them is moved to the compiled engine at its next start.

**int8 K/V, the RAM spill and the 1M context.** The attention cache is int8 (a scale per 64 values, ~15 KB a position
instead of ~46 KB) and is backed as a conversation
fills: nothing is set aside at load. Past 32K the setup writes `--kv-resident 32768`: the newest 32768 positions stay on
the card, every position is also kept in pinned RAM, and the older blocks the sparse attention selects are read into a
slot pool on the card - the same bytes, the same answer (CHANGELOG 1.2.10). The context menu runs 32768 to 1048576 (the
native 1M); the setup picks the largest of 1M / 512K / 256K the card and RAM serve - **1M on one T4 with 64 GB of RAM**
(CHANGELOG 1.2.10; [MODELS.md](MODELS.md#qwen4-saguaro-qfn)).

### CPU / RAM

- **The CPU expert pool.** The default is one worker per physical core but the host's (`--pool-workers`);
  `--pool-cores` pins the workers to exact logical processors, `--host-core` picks the host thread's core
  (`first`, `last`, `sibling`), `--pool-affinity auto` puts P-cores first on a hybrid CPU, and `--aux-cpus` says
  where the neither-pool-nor-host threads run. On 2+ sockets `SAGUARO_NUMA_POOL` splits the workers across the
  NUMA nodes (tried by default; `0` turns the split-try off) and `SAGUARO_NUMA_PLACE` places the experts' RAM
  copies on the GPU's node. GitHub #1's 2-socket Ivy Bridge box ran `--pool-workers 15` of its 24 cores with
  `SAGUARO_NUMA_POOL=0`: on a box like that, try the NUMA pool on and more workers, and `--bench` both ways.
- **AVX1 / AVX2 / AVX-512 are chosen at build time**, when setup.py compiles the engine for this CPU - there is no
  switch to change them. A CPU without AVX2 (Ivy Bridge, the #1 box) runs the engine's AVX1 rows; Zen 4 and
  Skylake-SP and later get the AVX-512 rows (DeepSeek's log says `ds4: CPU lane iq2_xs rows: AVX-512` when they
  apply).
- **RAM vs model size.** When the model is bigger than the RAM, the experts it does not hold are read from the
  SSD and the box is disk-bound: MiniMax-M3.1-Flash Maya-S (122 GB) on a 91 GB RAM / RX 9070 XT machine wrote
  6.1 tok/s with the disk as the limit (our single-card survey, 12-03). Keep the model files on NVMe, and note
  that the first answers after a start are the slowest while the page cache fills. `--conversation-cache-mib auto`
  sizes the parked-conversation RAM from what is free, under the `--conversation-cache-min-free-mib` floor.
- **Containers (LXC / VM).** A container's core and RAM limits are the first thing the engine gets wrong: it
  counts the host's cores for the pool unless confined (`taskset`, a cpuset), so set `--pool-workers` to the cores
  you actually gave it; DeepSeek's lane already uses only the CPUs the engine may run on. When the engine cannot
  see its cgroup limit, `--memory-limit-mib` tells it the RAM the container may use. Inside a container
  `nvidia-smi`'s process list shows the engine's pid as "Not Found" - PID namespaces, not a fault.

### One fast card

Our 12-03 single-card survey (one engine at a time, solo / two chats at once / a long read; RX 9070 XT 16 GB on a
Ryzen 7 9800X3D with 91 GB RAM, and one Tesla P40 24 GB on a Ryzen 5 3600 with 31 GB) says where each engine's
limit sits on a single card:

- **CPU-lane bound** (QFN 42.5 tok/s solo on the 9070 XT, GLM 19.4, DeepSeek 12.9, Ling 42.3): the card waits on
  the host, not the other way round. A second chat does **not** add throughput there (QFN duo 32.5 against 42.5
  solo); what helps is keeping more experts off the CPU - more of them on the card (`--expert-cache auto`,
  `--kv-resident` / KV streaming to free VRAM for experts), smaller quants for the cold ones.
- **Where the card idles, batching helps**: Hy4 +46% and DeepSeek +34% with two chats on the 9070 XT, Ling +24% on
  the P40 (GPU half idle: kernel-launch / host gaps).
- **The P40 itself** (one card, Ryzen 5 3600): QFN 33.2 tok/s compute-bound (no tensor cores, per-row math),
  Inkling 44.0 at the VRAM bandwidth, Ling 27.3 launch-gap bound. These are one-P40 numbers - not a multi-P40
  split's.

### Per architecture: what is automatic, what to leave alone

- **Turing (T4 / RTX 20, sm_75) and Volta (V100, sm_70): the exact kernel series are ON by default** -
  `SAGUARO_SM75_PERF`, `SAGUARO_SM75_STACK`, `SAGUARO_KQL`, `SAGUARO_SM75_Q8G`, `SAGUARO_GDN_KEYHEAD`,
  `SAGUARO_ARGMAX_ROWS_SM70` on a 7.5 card, `SAGUARO_SM70_TABLE` on a 7.0 card. They give bitwise the same
  tokens; leave them alone (`0` only for an A/B).
- **Pascal (P40 / P100, sm_60/61): the packed Q8 kernels are ON by default** - `SAGUARO_Q8_SM60` /
  `SAGUARO_MTP_Q8_SM60` (not bitwise the exact kernels': float rounding only, `0` opts out) and `SAGUARO_PATTN_SM60`
  (1.3.2, bit for bit; the one measured member of `SAGUARO_SM61_DEFAULTS`' table - the issue #4 2x P40's Qwen4 Q8_0 -
  `SAGUARO_SM61_DEFAULTS=0` turns the table off). The setup also writes the two Q8 keys for all-sm_6x PCs, so a P40 config's `"env"` still
  carries them. The exact twins (`SAGUARO_ATTN_V3`, `SAGUARO_ARGMAX_ROWS_SM61`, `SAGUARO_SM61_Q8ROWS1`) stay opt-in
  until `tools/card_tests/p40_sweep.sh` measures them. Our P40 figures are from **one** P40 (Ryzen 5 3600): 17.8 tok/s
  GSQ-RCO IQ3_S ([BENCHMARKS.md](BENCHMARKS.md)); the 2x P40 30.8 / 18.1 tok/s row is a user's report (#1, 2x Xeon
  E5-2697 v2).
- **Power caps cost little on these cards**: #1's 2x P40 at a 125 W cap kept its decode speed (30.8 tok/s, the
  user's measurement) - `--bench` your own cap rather than raising it.
- **RDNA4 (9070 XT)**: GLM's fused int8 prompt path is automatic on gfx1100 / gfx1151
  (`SAGUARO_GLM_PREFILL_FUSED`); the EXL3 prompt matrix kernels are opt-in (`EXL3_WMMA_GFX12=1`, and its
  floating-point results can differ from the portable path - [SETUP.md](SETUP.md#rdna4-exl3-prefill)).
- **Apple (Metal)**: unified memory - `SAGUARO_GLM_RAM_HEADROOM_GB` is the memory left free beside the expert
  pool; Qwen3.8-Flash-Next runs its two SSD-streaming quants there, Qwen4 any that fits ([METAL.md](METAL.md)).

## 3. Several conversations at once

The config's `"parallel"` (QFN: the server passes it as `--batch N`; MiniMax: `--parallel N`; GLM:
`SAGUARO_GLM_SEQS`). Batching pays where the cards idle and not where one card is already fed from RAM:

- 4x Tesla T4 (2x Xeon E5-2660 v2), Qwen3.8-Flash-Next UD-Q4_K_XL: **37.3** tok/s for one chat, **61.1** for two,
  **95.0** for four, counted together ([BENCHMARKS.md](BENCHMARKS.md)).
- Qwen4-35B-A3B on a layer split pipelines its conversations through the cards (1.2.13): on 4x Tesla T4, UD-Q4_K_XL,
  **1.22x** at two chats, **1.38x** at four, **1.70x** at eight over the cards taking turns - the
  [Qwen4 section](#qwen4-35b-a3b-on-several-gpus) above.
- One card with the experts outside VRAM: a second chat usually costs, not gains (the 12-03 survey above).
- The batch window is eight rows; above 8 the server says so and the engine adjusts, and `--batch-groups G`
  pipelines the slots through a split's GPUs.
- Priority: a request can ask `low` and waits for the model to be idle - the grace is
  `SAGUARO_PRIORITY_IDLE_S` (5 s), so a person's follow-up a few seconds after an answer finds the model where
  they left it.

## 4. Per engine: the keys that matter first

- **Qwen4-35B-A3B** ([SETTINGS.md](SETTINGS.md#qwen4-35b-a3b-saguaro-qfn), the
  [Qwen4 section](#qwen4-35b-a3b-on-several-gpus) above): the config's `"layer_split"` (the layer split), QFN's
  split tuning keys (several chats on a split - the Flash-Next section's rows), `--mtp` (drafting with the
  model's own MTP block), `--kv-resident` (the RAM spill), `"parallel"` (conversations at once).
- **Qwen3.8-Flash-Next** ([SETTINGS.md](SETTINGS.md#qwen38-flash-next-saguaro-qfn)): `--prefill-pipe` (calibrated),
  `--pcie-frac`, `--pool-workers` / `--pool-cores` / `--host-core`, `SAGUARO_NUMA_POOL`, `--kv-resident`.
- **GLM-5.3-Flash** ([SETTINGS.md](SETTINGS.md#tuning-and-settings)): `SAGUARO_GLM_SPLIT` (`auto` prices every
  placement before loading), `SAGUARO_GLM_CPU_LANE` + `SAGUARO_GLM_PCIE_SHARE` (the calibration's two values),
  `SAGUARO_GLM_NUMA` and `SAGUARO_GLM_ROW_HALVES` (two sockets), `SAGUARO_GLM_READ_CHUNKS` (SSD reads).
- **DeepSeek-V4.1-Flash** ([SETTINGS.md](SETTINGS.md#deepseek-the-cpu-lanes-threads)): `--tp` (the GPU grouping,
  `--calibrate` measures it), `--cpu-threads`, `--mmap-experts`, `SAGUARO_DS4_CPU_LANE`.
- **MiniMax-M3.1-Flash** ([SETTINGS.md](SETTINGS.md#minimax-m31-flash)): `--chunk` and `--prefill-gemm` (the
  prefill calibration's two), `--tp`, `--parallel`, `--kv-cache`.
- **Hy4-Flash** ([HY4-FLASH.md](HY4-FLASH.md)): `--tp`, `--chunk`, `--reserve-gb`, `SAGUARO_HY4_HOT` (the measured 4x T4
  config is `--tp 4 --chunk 2048 --reserve-gb 0.5` with `SAGUARO_HY4_HOT=1`).
- **Ling-3.2-air** ([SETTINGS.md](SETTINGS.md#ling-32-air-saguaro-ling)): `SAGUARO_LING_ELASTIC_KV`,
  `SAGUARO_LING_YARN_ELASTIC`.
- **Inkling 2 Mini** ([INKLING2.md](INKLING2.md)): `SAGUARO_IK2_KV` (f16 / fp8), `SAGUARO_IK2_TIER_CACHE_MIN`
  (Windows offload plans).

## 5. What not to touch

- **Debug overrides of a calibrated value**: `SAGUARO_GLM_CPU_LANE`, `SAGUARO_DS4_CPU_LANE` / `--cpu-threads`,
  `SAGUARO_GLM_PCIE_SHARE`, `--pcie-frac`. They stop the engine's own measuring and keep your number; set them
  only to A/B against `--calibrate`.
- **Switches that change the answers** (their SETTINGS.md rows say so): `SAGUARO_MMQ_KQ`, `SAGUARO_BF16_TC`,
  `SAGUARO_SELECT_SM75`, `SAGUARO_MMQ_SWIGLU_Q8`, Turbo, `SAGUARO_GLM_DISK_SKIP_W` / `SAGUARO_GLM_DISK_SKIP_FROM`
  and `SAGUARO_DS4_DISK_SKIP_W` (they leave experts out of a token as an approximation).
- **K/V quantisation below int8**: `--kv q4_0` / `k8v4` (Qwen), `--kv-cache fp4` (MiniMax), `SAGUARO_IK2_KV fp8`
  round the attention differently and a few top tokens can differ. int8 or fp16 is the floor for a setup you have
  not re-checked by reading its answers.
- **The launcher's and server's own names**, never to set by hand: `SAGUARO_SWITCH`, `SAGUARO_RESERVE_RESTARTED`.
- **Dead switches**: `SAGUARO_BATCH_READS_OVERTAKE` and `SAGUARO_PARK_STAGING_MIB` are read nowhere - a config
  that carries them can drop them.  1.4 deleted thirteen more names (four pinned to their defaults, nine read
  nowhere; SETTINGS.md's note names them, and a start that still carries one says so).

## 6. Repeatable mode (testing)

`--repeatable` on the Qwen engine (`SAGUARO_REPEATABLE=1`, or `"repeatable": true` in the config) is an opt-in
TESTING mode, not a production setting: it pins the knobs a greedy answer would otherwise depend on run to run -
static residency (no adaptive tier, no warm-up swaps), `--pcie-frac 0` (the CPU computes every missed expert, so
nothing depends on where an expert happened to sit), a fixed prompt chunk and pipe, no batch slots - so the same
prompt gives the same tokens on every start of the same build on the same machine. Both entry points are read the
same way. Under the mode the server keeps the settings the engine refuses but a config carries anyway out of the args
it hands the engine, saying each: `--batch` / `--slots` above 0 (the `"parallel"` key's) and `--adapt-every` are left
out (the mode pins batch 0 and static residency, and the engine refuses `--adapt-every` beside `--repeatable` even at
0), and `--prefill auto` becomes a fixed `--prefill 2048` (the engine's own fallback chunk; the auto form is sized
from the lendable VRAM and varies run to run). The settings not named here (`--adapt-async`, `--expert-profile-save`,
`--pcie-frac`, `--prefill-pipe auto`) are still refused with the engine's message naming it, exit 2: the mode never
silently overrides what you asked for. The start prints its pins in one line (`--repeatable (level 1): chunk ... pcie
0 adapt off elastic-give off batch 0`), `/health`'s `capabilities.repeatable` says whether an engine runs the mode,
and `"parallel"` is not passed on under it (one request at a time). Production is unchanged - off unless asked - and the
mode is level 1 of the repeatability plan: identical answers across starts, not across builds, drivers or machines
([SETTINGS.md](SETTINGS.md#qwen38-flash-next-saguaro-qfn)'s `SAGUARO_REPEATABLE` row, and the
[Repeatable answers](SETTINGS.md#repeatable-answers) section for what parts answers otherwise).
