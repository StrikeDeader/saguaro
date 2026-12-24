# Hy4-Flash

**[Hy4-Flash](https://huggingface.co/tencent/Hy4-flash)** (Tencent; 220 B parameters, a mixture of experts with 512
experts a layer of which 16 run a token, and an n-gram table the model looks up for every token) runs on its own
engine, `saguaro-hy4`, from [Project Maya's GGUF quants](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF). It is
made for **four cards**. The model is under the **Tencent Hy License** ([LICENSE.hy4-flash](../LICENSE.hy4-flash):
derived from Apache 2.0, with added terms for large Model-as-a-Service businesses).

Back to [the models](MODELS.md) and the [README](../README.md).

## The files

| Size · setup id | Trunk | Experts | VRAM + RAM that hold it |
| --- | ---: | --- | ---: |
| Maya-XS · `hy4-flash-maya-xs` | 44.8 GB | 2 bits | 52 GB |
| **Maya-S** · `hy4-flash-maya-s` | 53.0 GB | 2 bits on layers 1-23, 3 bits on 24-41 | 64 GB |
| Maya-M · `hy4-flash-maya-m` | 68.4 GB | 3 bits, 4 on 7 layers | 76 GB |
| Maya-L · `hy4-flash-maya-l` | 89.5 GB | 4 bits, 5 on 5 layers | 100 GB |

Every size also needs the **n-gram table** (63.4 GB, one file for all four: a second size links to it and downloads
nothing twice) and takes the vision tower (0.8 GB). The table stays on the SSD: the engine reads its rows page by page
while the model answers. Maya-S is the size measured here; the others install the same way and have not been run on
this project's hardware.

## What it needs

| | |
| --- | --- |
| **GPU** | NVIDIA - compute capability 7.0 or newer, not on Pascal (Tesla P40 / P100, GTX 10): the engine's kernels are tensor-core only, there are no Pascal kernels (on a Pascal card the setup names the models it runs instead) - or AMD (HIP), Linux (Windows: it builds there, not yet run with a graphics card) (one RX 9070 XT with 96 GB of RAM ran Maya-S at 17.3 tok/s writing, ~445 reading - [below](#limits)); the setup recommends it on four equal NVIDIA cards. Four equal 16 GB cards (four Tesla T4s) are what it was measured on. Everything that is not a routed expert - attention, the head, the cache - has to fit in VRAM: about 10 GB, and the same whatever context you pick: past the elastic start step (a 32K step of positions) the context costs nothing at the load, its rows and the indexer's pools grow with what a conversation writes. The experts fill the rest and the others run on the CPU. |
| **RAM** | Enough for VRAM + RAM to reach the size's figure above (Maya-S: 64 GB), plus the system's own. |
| **Disk** | An NVMe SSD with 117 GB for Maya-S (trunk, table, vision tower). The table is read on every token: no spinning disk. |

On one or two cards it starts, with most of its experts on the CPU; that was not measured, and
[Inkling 2 Mini](INKLING2-MINI.md) is the model for such a PC.

## Install

```sh
git clone https://github.com/ksanislo/saguaro.git && cd saguaro
./setup.sh --model hy4-flash-maya-s
```

`--model hy4-flash` asks which size (Maya-S recommended where the memory holds it). The setup:

1. checks the PC and takes all the cards (`--gpus 0,1,2,3` names them yourself);
2. compiles `build/saguaro-hy4`;
3. shows the download (117 GB for Maya-S from `peasantsmith/Hy4-Flash-Maya-GGUF`, pinned to a commit) and starts it
   after you answer `y` (`--download-model` skips the question). It resumes where it stopped and checks each file's
   sha256;
4. builds the pack - the engine's index of the model files, a few MB, no weights copied - the same as
   `python tools/hy4/pack_gguf.py --model <folder> --files <trunk> <table> --mmproj <mmproj> --mtp none --drafter none`;
5. writes `saguaro-hy4-flash-maya-s.json` and starts the dashboard on `http://127.0.0.1:8080`.

On four equal 16 GB NVIDIA cards the config is the measured one: `--tp 4 --chunk 2048 --reserve-gb 0.5`, a 131K
context and `SAGUARO_HY4_HOT=1`, which places the experts in VRAM by the scores shipped in `data/` for Maya-S, and
`SAGUARO_HY4_VISION_F16=1` (the vision tower's GEMMs on FP16 tensor cores: a T4 has no BF16 ones; `SAGUARO_HY4_VISION_FP16` is
upstream's name for the same switch - `1` or `0` forces it either way on any card, and the AMD build picks FP16 by
itself on gfx906 and RDNA 1 / 2, where hipBLAS has no BF16 GEMM). Any other set of cards, AMD ones included, gets
the engine's own choices (`--tp auto`, `--chunk auto`) at a 32K context. The Context menu (and the Models page) offers
up to the model's own **1M tokens** (the pack's `context_length`): with the elastic K/V below a 1M start asks the
cards for the same memory as a 32K one and places the same experts - only a conversation that reaches past the step
pays, step by step, in RAM (the streamed rows) and in whatever VRAM the run keeps free. The dashboard marks
contexts past 131K "not tested yet" until the card runs say otherwise.

**Tesla T4s: lock the GPU clocks before you start.** While a card waits its turn it idles its clock down; with the
layers split across the four cards the model wrote 7.6 tok/s unlocked and 15.4 locked here, and every figure below is
with them locked:

```sh
sudo nvidia-smi -lgc 1590,1590     # undo: sudo nvidia-smi -rgc
```

The cards' power cap still applies, so this cannot overheat them.

From the web app: **Models › Download a model › Hy4-Flash · Maya-S**. The row says what it needs and how it fits this
PC's cards.

Files you already have go in with `./setup.sh --model hy4-flash-maya-s --model-dir /path/to/folder`: under their
published names in that folder, or in the repo's own subfolders (`Maya-S/`, `Maya-XS/`) as a plain download of the
repo leaves them.

## Speed

Maya-S on four Tesla T4s (16 GB, sm_75) with two Xeon E5-2660 v2, greedy 200-token answers, a 131K context, GPU clocks
locked (`bench/hy4/RESULTS.md` has every row):

| | 4x Tesla T4 |
| --- | ---: |
| Writing an answer | about 32 tok/s (31 at 60K tokens deep) |
| Reading a prompt | about 590 tok/s (10K tokens), 460 (60K) |
| Load | about 20 s once the files are in the page cache; the first load reads 49 GB from the SSD |
| Experts in VRAM | 85% (placed by the learned scores: the ones the answers route to most) |

One run each, with other work on the box at times: differences under about 3% are noise. How it got there, from the
first load's 7.6 tok/s: locked clocks (15.4), tensor parallel over the four cards (20.8), the learned placement (30.3),
a smaller prompt chunk that leaves more VRAM to the experts (32.5).

## What it does

- **Thinking:** High (the default) or Off - the two levels the model is made for.
- **Tool calls**, the OpenAI- and Anthropic-compatible API, streaming and stop, as for the other models.
- **Pictures:** the vision tower runs in the engine and takes no VRAM of its own. On four Tesla T4s a 621-token picture
  prompt is read in 2.7 s with `SAGUARO_HY4_VISION_F16=1` (3.1 s on the BF16 path), and the answers name its shapes, colours
  and text correctly; a picture already in the conversation is not read again.
- **Engine settings on the Models page:** context, GPUs, tensor parallel (Auto, Off, or the group's size), the VRAM
  kept free, the prompt chunk, CPU threads, the cache's rows (Auto, 8-bit, F16) and pictures. The engine stops at a
  flag it does not know, so the page writes only these.
- **The Monitor** shows how many experts are in VRAM and how many the CPU computes, the experts a token took from the
  CPU and the n-gram table's read time.

## Limits

- **One conversation at a time.** A second request waits for the first.
- **Saved conversations are off unless you name a folder:** add `"SAGUARO_HY4_SLOT_DIR": "<folder>"` (and `"SAGUARO_HY4_SLOT_GB"`,
  `auto` by default - the folder's use plus the free space less the 16 GB floor; a number of GB still caps, `0` is off)
  to the config's `env`. A conversation set aside by another, or at a restart or model switch, is then
  read back instead of read again: 10K tokens saved in 0.3 s (0.36 GB) and read back in 0.5-1.0 s on four T4s.
  Conversations with pictures are not saved. This works with KV streaming, KV spill and a loaded drafter too:
  the rows are saved by position and land back in whatever layout the new run uses, and the drafter's own cache
  rides the file (a file saved without one re-derives it at the first draft step).
- **No drafter is installed, and no Turbo.** On four Tesla T4s the model's MTP block was no faster (32-34 tok/s against
  32-33) and read prompts 35% slower; the DFly2 drafter does not load under tensor parallel. Both remain by hand
  (`--mtp`, `--dfly2`; the repo has the files).
- **Quality of this layout:** against the layer split with F16 cache rows, tensor parallel with 8-bit rows has a KL
  divergence of 0.06 and picks the same next token 88% of the time. Any change of rounding order moves this 2-3 bit
  quant by that much - a different chunk size alone does (0.059) - so it is the quant's floor, not a fault of the
  layout.
- **`SAGUARO_PCIE_SAFE=1`** (off by default): for a PC that resets when all its cards stream weights from host
  memory at the same time. Under tensor parallel a prompt read normally streams the experts that are not in VRAM to
  all four cards at once; with the switch they run on the CPU instead. It costs prompt-read speed (not yet measured;
  estimated up to a quarter), nothing while writing. Add it to the config's `env` only if your PC needs it.
- **Switches of upstream's tensor-parallel token windows (#1122, all on; `0` turns one off, the same tokens either
  way):** `SAGUARO_HY4_PREFETCH` (the next kernels' dense weights read into each GPU's cache while its partial is out for the
  sum; measured per GPU at the start, a number forces the bits; AMD: on by default with gfx1100, off with other AMD
  GPUs, `-1` measures everywhere), `SAGUARO_HY4_SUM_PER` (2048: the fewest values of a sum a host thread takes; AMD builds with
  the CPU lane leave it unset and run a token window's sums on one thread - its helpers would spin on the lane's
  cores), `SAGUARO_HY4_PF_BLOCKS`, `SAGUARO_HY4_PF_ATTN_EARLY`, `SAGUARO_HY4_PF_SMALL`,
  `SAGUARO_HY4_PULL_BLOCKS` / `SAGUARO_HY4_PUB_BLOCKS` (3), `SAGUARO_HY4_TP_SUM_STREAM`, `SAGUARO_HY4_Q8_FUSE` (kernels write the next GEMV's int8
  rows; our `SAGUARO_HY4_FUSE` applies only with it off), `SAGUARO_HY4_FFN_FORK`, `SAGUARO_HY4_EG_EARLY`, `SAGUARO_HY4_GEMV56`, `SAGUARO_HY4_GEMV_AHEAD`,
  `SAGUARO_HY4_GROUP_PAR2`, `SAGUARO_HY4_RMS_AHEAD`, `SAGUARO_IQ_MV_REG` (+ `_MIN`, `_THREADS`), `SAGUARO_IQ_MV56`,
  `SAGUARO_IQ_NE56`, `SAGUARO_IQ_DN_RW4`, `SAGUARO_IQ_Q8_WIDE`,
  `SAGUARO_IQ_MV_RW` (on with AMD gfx1100: the attention heads' short Q8_0 / Q6_K rows packed 2 or 4 to a warp, the
  same sums; `0`: one row a warp, `1`: on with any GPU); off: `SAGUARO_HY4_MTP_Q4K`, `SAGUARO_HY4_LOGIT_HASH` (debugging).
- **The `--tp 2` kernels are faster (upstream #1310, #1312; on, `0`: the one-block kernels, the same bits):** the
  RMS norm and the hyper-connection's finish run over more of the GPU for a few rows - a row's (a token's) one block
  was one SM's work. `SAGUARO_HY4_RMS_SPLIT`: the RMS norm of up to 32 rows of 1024 to 4096 values (a decode's
  window) sums a row's squares in the kernel's own order over eight warps (pass one), then scales and rounds the row
  as before (pass two); needs `SAGUARO_HY4_RMS_AHEAD` (on). `SAGUARO_HY4_HC_SPLIT`: the hyper-connection's finish
  makes a token's sums in the kernel's own order over four blocks of four warps (pass one), then norms the row and
  rounds it to int8 as before (pass two). The same products and sums in the same order: the same bits.
- **VRAM reserve held for the whole run (#1026):** with `--reserve-gb` given, what a start and its requests allocate
  after the plan is measured and kept free beside the reserve from the next start on (the pack's `vram-late.txt`);
  `SAGUARO_HY4_LATE_MB=<MiB>` fixes the figure (`0`: the reserve alone), `SAGUARO_HY4_LATE_FILE` names another file.
- **Elastic K/V: context not in use costs nothing.** The KV-streaming rows in pinned RAM register a granule
  (one `SAGUARO_HY4_KV_HOST_STEP` step of positions, 32768 by default) only when a conversation writes into it - a start
  pins 0 MiB, and its INFO line says so ("the rows' pin grows with use ... up to X GB"); the whole-context rows in
  VRAM and the indexer's pooled keys - a row a group of `kpool` positions - are reservations backed by
  doubling regions as the conversation reaches those positions. What a start *charges* - and so how many experts
  land in VRAM - is one such step of rows and pools, not `--max-context`: 131072 and 1048576 configure and answer
  the same; a conversation deeper than the step pays from the RAM (the pin) and from the VRAM the run keeps free,
  and where a machine runs out it ends that request with `KV streaming: no more pinned memory ...` or
  `elastic KV rows: ... cannot back ...` and the engine lives. Both are on; `SAGUARO_HY4_KV_HOST_ELASTIC=0` /
  `SAGUARO_HY4_KV_VRAM_ELASTIC=0` pin / allocate the whole context as before (and the plan then charges the whole context
  too). The rows, the pools, the kernels and the answers are the same either way. On a context of several hundred
  K, `--kv-spill` is the RAM's ceiling: the newest rows in RAM, the rest on the drive.
- **The cache's room lent to the experts (`SAGUARO_HY4_KV_GROW=1`: on; off by default, one GPU):** where the latent cache
  stays in VRAM (no KV streaming, no tensor parallel), its room past the conversation - and 16,384 positions more -
  takes the layer's most routed experts of the CPU lane between answers (`SAGUARO_HY4_HOT`'s scores); a window that would
  write a row inside the lent room gives those slots back first (the slot tables only, no copies), so the cache holds
  every position as before. The experts in VRAM change between answers only, as with `SAGUARO_HY4_HOT`, so one answer runs on
  one placement - but an expert that moves between the VRAM and the CPU lane changes the answers' last bits, so
  answers can differ from the same requests with the switch off.
- **Elastic K/V on AMD.** Both halves work on HIP too. The host rows: a driver that *refuses the promise*
  (`CanUseHostPointerForRegisteredMem`, which every ROCm so far does) still gets the arena when a probe proves a
  registered page keeps its host address - the same gate GLM's cache has, and the line
  `NOTE the host-pointer attribute is refused here, but a registered page answers with its own address: the rows'
  pin grows with use` says when the probe carried it. The VRAM rows and the pooled keys ride ROCm's own virtual
  memory API (`hipMemAddressReserve` / `hipMemCreate` / `hipMemMap`), found at the configure like saguaro-ik2's
  growing K/V finds it. **Where ROCm cannot do it** - a ROCm without those calls, or a GPU refusing virtual memory
  management - the rows and pools stay one whole-context allocation, the plan charges the context (so the experts
  do move with the ceiling there), and the engine says which of the two it is exactly once at the load:
  `NOTE elastic KV rows off: this ROCm has no hipMemCreate / hipMemMap - ...` or
  `NOTE elastic KV rows off: HIP0: no virtual memory management - ...`. An RX 9070 XT
  refused a grow under 1 MiB ("cannot back 0 MiB more of layer 0's cache at position 6144") - the card reports a
  4 KiB minimum granularity and RDNA 4's driver wants the 2 MiB steps every proven AMD user asks in (QFN's chunks,
  ik2's units), so a grow's allocations now round to 2 MiB at least (a whole number of the reported minimum) and a
  refused grow quotes the driver's answer and the card's free memory instead of guessing "the VRAM is full".
  A re-check passed 6144 and refused layer 0 at position 8191 - the second grow's
  `hipMemSetAccess` answered invalid argument for a range starting mid-reservation, flush against the first
  allocation, where the card had accepted every grant that starts at the reservation's own base (and QFN proves
  one grant may cover several whole allocations on this driver) - so a grow now grants access to the whole
  backed prefix from the base and keeps the allocation handle until the grant accepted; a driver that wants the
  old grow-span form is retried with it and remembered. On by default on AMD again since 1.2.6 (RX 9070 XT: an 8K
  and a 40K prompt read with no refused grow); `SAGUARO_HY4_KV_VRAM_ELASTIC=0` pins the rows whole at the load.
- **Contexts past 262144 on tensor parallel** skip the `ix_split` pick-sharing optimisation (a pool's number rides
  the members' wire in 16 bits, and past 65536 pools it does not fit): the same picks and the same answers, a
  little more work per prompt chunk.
- **Hand-offs between GPUs (layer split, #1100):** a peer copy only where it is offered, the IOMMU does not translate
  and a test copy arrives right, else through pinned host memory (`SAGUARO_HY4_HOST_STAGE=1` always, `SAGUARO_HY4_STAGE_MB` its
  pieces). Tensor parallel turns no peer access on.
- AMD: compiles for HIP (gfx1201 checked) and the setup offers it there (`--model hy4-flash-maya-s`, Linux, the engine's
  own card split at a 32K context). It has run there since: a test loaded Maya-S IQ2_S on an RX 9070 XT with
  96 GB of RAM and answered a 20K and a 78K-token read (about 445 tok/s read, 17.3 tok/s decode), and its K/V is
  elastic there too ([Limits](#limits) above - the start's memory no longer moving with the context is what the
  card's next run checks; `saguaro.py`'s `HY4_AMD_RECOMMENDED` is the one line that turns on the four-equal-cards
  recommendation after that - [AMD_SAGUARO.md](AMD_SAGUARO.md#what-runs-on-amd)). The vision tower picks FP16 GEMMs by
  itself on gfx906 / RDNA 1-2 (no BF16 matrix math); BF16 stays on RDNA 3 / 3.5 / 4 and newer CDNA.
  Windows: offered since 1.3.5 (CUDA and the AMD HIP SDK) but builds on Windows, not yet run there with a graphics card - the setup says so once at setup ([WINDOWS.md](WINDOWS.md#qwen4-qwen38-flash-next-and-hy4-flash-on-windows)). Mac: not built.

## Running it by hand or under a proxy

The setup's start script does this; by hand, from the Saguaro folder (`<config>` = the setup's
`saguaro-hy4-flash-maya-s.json`, or `configs/Hy4-Flash-Maya-S-IQ2_S.json`, the measured 4x T4 config with its paths
relative to the Saguaro folder - the model in `models/Hy4-Flash-Maya-S-IQ2_S/`, its state in `var/`):

```sh
sudo nvidia-smi -lgc 1590,1590           # Tesla T4s (above)
ulimit -l unlimited                      # or a memlock limit large enough for the pinned expert copies
.venv/bin/python serve/server.py --config <config> --host 127.0.0.1 --port 8099
```

The pack, if you built the model folder yourself (an index of the GGUF files and the tokenizer, a few MB, no GPU):

```sh
M=<models folder>/Hy4-Flash-Maya-S-IQ2_S
.venv/bin/python tools/hy4/pack_gguf.py --model $M --out $M/pack \
  --files Maya-S/Hy4-Flash-Maya-S-IQ2_S-00001-of-00002.gguf Maya-XS/Hy4-Flash-Maya-XS-IQ2_XXS-00002-of-00002.gguf \
  --mmproj Maya-XS/mmproj-Hy4-Flash-Maya-XS.gguf --mtp none --drafter none
```

Under a proxy that starts models on demand (llama-swap and the like), run the same command with the proxy's port and
give it a stop timeout of a minute or two: the server saves open conversations when it stops. The first start times the
prompt route on ~57K tokens before it is ready unless `"SAGUARO_HY4_MEASURE": "0"` is in the config's `env` - allow for that in
the proxy's health-check timeout. A good start logs `tensor parallel: every layer over GPUs 0,1,2,3`, `SAGUARO_HY4_HOT: tensor
parallel places the experts in VRAM at the start`, `CPU lane: N of 20992 routed experts in VRAM`, then `READY`.

`SAGUARO_HY4_HOT_FILE`'s scores are fixed; to learn them for your own traffic, run a layer-split start (`--tp 0`) with a new
file path over real use, then point the config at it. `SAGUARO_HY4_Q4X=0` keeps the CPU lane on the GGUF's own experts (its
4-bit copies need AVX2).
