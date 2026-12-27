# Setting up Saguaro

The setup in detail: what its first run does, starting again and updating, its options, and what to do if the build
fails. Once it runs, [what we ask a tester to run and send for a release](TESTING.md). Back to the
[README](../README.md).

**Looking before touching:** `./saguaro.sh --setup --preview` walks the setup's own screens - every question from the
first to the last - and says what the setup would do ("would download X (N GB) ...", "would write ...", "would build
...") instead of doing it: nothing is changed, and at the end a summary shows what would have been chosen, why it was
recommended, and the config it would have written. `--preview-pc NAME` picks pretend hardware instead of this PC's
(`1x16gb`, `1x24gb`, `2x24gb-p40`, `4x-t4`, `9070xt-96gb`, `mac-48gb`; `--preview-pc list` shows the table), and
`--preview --all-text` prints every model's menu text for that PC at once, without asking.

A card that is not in our test table - a Tesla T40, an RTX 2080 Ti, another? The one-page guide for trying Saguaro on
it, what to check before and what to send after: [TRY-YOUR-CARD.md](TRY-YOUR-CARD.md).

## What you need

| | |
| --- | --- |
| **GPU - NVIDIA** | compute capability 7.0 or newer, measured from the V100 / RTX 20 on: one card, or up to 16 that share the model; more VRAM is faster. Pascal (Tesla P40 / P100, GTX 10) runs Qwen3.8-Flash-Next, GLM-5.3-Flash, Inkling 2 Mini and Ling-3.2-air with its own kernels (Ling takes 6.1 cards: P40 / GTX 10, not the P100) - not MiniMax-M3.1-Flash and Hy4-Flash: their engines are tensor-core only, no Pascal kernels (compute capability 7.0 or newer) (Qwen on a P40: 17.8 tok/s, users' 2x Tesla P40 at 28.0 tok/s and 3x Tesla P100 at 17.9 tok/s with GLM, #212/#214 and #479/#504 - [docs/BENCHMARKS.md](BENCHMARKS.md#measured-on-saguaro), the headline figures on [docs/SPEEDS.md](SPEEDS.md)). Qwen3.8-Flash-Next takes one card of 16 GB or more, or up to four equal ones |
| **GPU - AMD** | RDNA 3 (RX 7900 XT / XTX), RDNA 4 (Radeon AI PRO R9700 / RX 9070) and the Strix Halo / Gorgon Halo APUs (Radeon 8060S / 8065S) with ROCm 7: GLM-5.3-Flash, Qwen3.8-Flash-Next and Inkling 2 Mini build and run there (measured on an RX 9070 XT, gfx1201, ROCm 7.1); DeepSeek-V4.1-Flash and MiniMax-M3.1-Flash run there too with their GGUF quants (RX 9070 XT, measured; MiniMax at 16K on a 16 GB card); Hy4-Flash builds for HIP, is offered there and has run on an RX 9070 XT (Maya-S IQ2_S: 17.3 tokens/s writing, 445 reading). RDNA 2 (RX 6800 / 6900, Radeon PRO V620 / W6800) builds with the portable kernels - run once on a PRO V620. Which models build today, with pictures: [docs/AMD_SAGUARO.md](AMD_SAGUARO.md#what-runs-on-amd); the measured figures of every machine: [docs/SPEEDS.md](SPEEDS.md) |
| **Windows** | 10 / 11 native (not WSL2): `START-SAGUARO.bat`, with the GLM-5.3-Flash, DeepSeek and MiniMax engines ([docs/WINDOWS.md](WINDOWS.md)); since 1.3.5 also Qwen4 / Qwen3.8-Flash-Next (`saguaro-qfn`) and Hy4-Flash (`saguaro-hy4`), and since 1.3.6 Inkling 2 Mini (`saguaro-ik2`), builds on Windows, not yet run there with a graphics card; Ling on AMD is Linux only for now. AMD on Windows incl. Strix Halo / Gorgon Halo: [docs/AMD_SAGUARO.md](AMD_SAGUARO.md) |
| **Mac** | Apple Silicon: `./saguaro.sh --backend metal` (picked by itself on a Mac with nothing set up yet); the setup asks which model, and on a Mac of 64 GB or less it offers Qwen4-35B-A3B and says which models run well beside other apps, then asks "How much RAM can Saguaro use?" (`--ram-budget-gib N`). GLM-5.3-Flash on its own engine (to 131072), Qwen3.8-Flash-Next and Qwen4-35B-A3B on the one `saguaro-qfn` (Flash-Next's two streaming quants, GSQ-RCO IQ3_S and UD-Q4_K_XL, 16384 to 262144; Qwen4 UD-IQ3_XXS resident or UD-Q4_K_XL streamed from the SSD, 32768 to its 1M with a K/V that grows on demand, pictures, MTP drafting and up to 3 conversations at once) and Inkling 2 Mini on `saguaro-ik2-metal` (32768 up to 1M as the memory holds it: 128K on 32 GB) - the others one conversation at a time. DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash, Hy4-Flash, Ling-3.2-air and ERNIE-5.5-Flash have no Metal engine and the setup stops on them with that reason ([docs/METAL.md](METAL.md)); built and unit-tested on GitHub's Macs; every Mac model runs on an Apple M2 Max with 32 GB ([Speeds](SPEEDS.md)) - on other Macs, please tell us how it went in an issue |
| **RAM** | More RAM keeps more experts close and is faster; Qwen3.8-Flash-Next wants about 96 GB beside its 16 GB card |
| **Disk** | **a fast NVMe SSD** with room for the model (~100 GB for GLM-5.3 · Maya-S, ~160 GB for GLM-5.3 · Maya-L, ~350 GB for DeepSeek V4.1 · Maya-S, ~470 GB for unsloth's Q8 GGUF of it, ~95 GB for MiniMax M3.1 · Maya-XS, ~200 GB for MiniMax-M3.1-Flash's EXL3 quant, 58.4-188.2 GB for Qwen3.8-Flash-Next by its quant, 22.3-59.4 GB for Qwen4-35B-A3B by its quant, 44.8-89.5 GB plus a shared 63.4 GB table for Hy4-Flash, 10.5-19.4 GB for Inkling 2 Mini by its file set) and its picture encoder (1.1 GB). Not a hard disk |
| **System** | Linux (x86-64; a CPU with AVX2 is best), the NVIDIA driver, CUDA 12.x (CUDA 13 works for RTX 20 and newer, not for the V100 or Pascal), g++, Python 3.10+ |

The setup checks all of this, prints the exact command for anything missing, and installs nothing system-wide.

## Install notes

- **Intel Arc:** not supported by Saguaro's engines - the v1.1.90 preview's setup side is in (`--backend intel`
  knows a discrete Arc card), but the SYCL port of the engine it would compile is not in this build, so the setup
  refuses there in one plain line before building anything. A community report of the Maya-XS DeepSeek GGUFs on
  llama.cpp's SYCL backend: [docs/INTEL_ARC.md](INTEL_ARC.md).
- **Model files downloaded another way** (a download manager, another PC, a Hugging Face cache):
  `./saguaro.sh --import-model FOLDER` finds Saguaro's files in FOLDER by size and checksum, whatever they are
  called, and moves them into place (`--copy` when FOLDER is on another drive; the originals stay). Files that do
  not match are left alone. Name the model with `--model` and the setup runs in the same run and writes the
  config; without one the import ends non-zero, printing the command that sets the model up - a script cannot end
  with no config written and exit 0.
- **Every option** (GPUs, context, a model folder you already have, remote access, ...): [Options](#options) below.

> **The start takes a few minutes:** the engine pins most of the free RAM (all but about 6 GB) for its expert
> tier, so other programs get little RAM while Saguaro runs.

## What the first run does

It first asks which model to set up:

- **GLM-5.3-Flash** - Project Maya's GGUF quants (or turboderp's EXL3 quants), from one GPU up; the steps below;
- **DeepSeek-V4.1-Flash-1017** - [LibertAIDAI's EXL3 quant at 2.9 bits](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw)
  (211 GB) or [at 3.5 bits](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw) (258 GB, about
  280 GB of VRAM and RAM; `--ds4-quant exl3-3.5`, its own folder; a second quant hard-links the Engram tables from the
  first instead of downloading them) and its two Engram tables from [DeepSeek's repo](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
   (203 GB), on its own engine (`build/saguaro-ds4`): Linux, NVIDIA V100 or newer (pictures: RTX 30 / A100 or newer); on AMD the kernels pass their tests and the whole model has had a smoke test only ([docs/EXL3_HIP.md](EXL3_HIP.md)); the GGUF quants do run on AMD: an RX 9070 XT with 91 GB of RAM writes ~13 tok/s with ISTA-DASLab's GSQ-RCO IQ2_XS, [AMD_SAGUARO.md](AMD_SAGUARO.md#deepseek-v41-flash-on-amd). It is fast with about 230 GB
  of VRAM and RAM together; with less, the setup warns and the engine reads the experts that do not fit from the
  model's files on the SSD (`--mmap-experts auto`), much slower - one RTX 3090 with 64 GB of RAM: prompts about 50
  tokens/s, answers 4-5 tokens/s (faster with `--dspark none`). The same steps with these differences: the
  contexts are 32K-1M (256K recommended where the PC's VRAM + RAM hold the model's files, else 64K; 512K and 1M
  take VRAM from the expert cache, and a prompt that long reads
  slowly - the indexer's work grows with the square of its length); step 5 shows both
  sources and checks every file against its pinned size (and, once downloaded, its sha256: `tools/ds4/download.json`, `download-3.5bpw.json`);
  `--model-dir DIR` uses files you already have; the pack is `DIR/maya-ds4/` (`tools/ds4/pack.py`, about a minute);
  pictures need nothing more - the model's own vision tower runs in the engine; the config is `saguaro-ds4.json`, with
  tensor parallel across pairs of equal GPUs (`--tp 2`). On two or more NVIDIA cards a GGUF quant's setup also writes
  expert-parallel decode: `SAGUARO_DS4_EP=1`, the cards chosen paired in `SAGUARO_DS4_EP_PAIRS` - each card keeps a
  pool of its partner's layers' hottest CPU-lane experts and computes them for it on decode (4x T4: solo 12 -> 23
  tok/s, four chats 16.9 -> 31; [SETTINGS.md](SETTINGS.md#deepseek-the-pcie-lane)); one card or AMD: not written.
  The engine balances its own layer split; `./saguaro.sh --calibrate`
  (not offered by the setup) measures each `--tp` that groups your GPUs differently and fewer CPU threads, an engine
  start each (about an hour on 9 GPUs), and keeps the fastest answers whose long prompts still read at 60% of the
  config's own `--tp`'s speed; a setting the engine does not start with is left out (`tools/calibrate_ds4_tp.py`; the
  result goes into `saguaro-ds4.json` and a setup again keeps it).

  Or from [unsloth's GGUFs](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (`--ds4-quant`; the setup asks):
  **UD-Q8_K_XL** (508 GB, the default: dense weights BF16, routed experts MXFP4, the Engram tables FP8 - DeepSeek's own
  formats); its **UD-Q4_K_XL** (501 GB: dense weights Q8_0, less VRAM) is no longer in the setup's list - `--ds4-quant
  gguf-q4` and an install of it work as before. The same engine reads them in place (the pack is
  `tools/ds4/pack_gguf.py`'s), from NVIDIA Volta (V100) on: the most-used experts in VRAM, the others read from the
  GGUF through the OS page cache - from RAM where they fit, from the SSD otherwise - so it runs whatever the memory
  (more VRAM and RAM is faster; keep the files on an NVMe SSD; `--mmap-experts off` copies as many of them into RAM as
  fit instead, on huge pages split across the CPU sockets' memory - measured no faster than the page cache). Prompts
  go through in chunks of 8192 tokens, also where tensor parallel falls back to one GPU per layer group (the log says
  `tensor parallel 2 -> 1`, as with the Saguaro quants) - before v1.1.17 those ran every prompt in windows of 16 tokens,
  an order of magnitude slower on long prompts (a community measurement, 7x RTX 3090, Maya-S read in place: 32K tokens
  99 tokens/s in windows, 1010 in chunks). The GGUFs have no DSpark drafter and no vision tower.
- **Qwen4-35B-A3B** (`--model qwen4-35b-a3b`, or `--qwen4-quant <quant>` / `q4` / `q8` without being asked) - Qwen's
  Qwen4 MoE (35B, 3B active a token, a 20B n-gram table) on `saguaro-qfn`, Qwen3.8-Flash-Next's engine (one binary for both models): one GPU, or its layers split
  across every card of matching ones (mixed cards: the fewest that hold its experts; `--gpus` names the cards), the experts
  that do not fit computed on the CPU (T4s: the setup says to lock their clocks). The quant menu has one row per card size - UD-IQ1_M (8 GB cards), UD-IQ2_XXS (12),
  UD-IQ2_M (16: Tesla T4, RX 9070 XT), UD-IQ3_XXS (20), UD-Q4_K_XL (24: Tesla P40), UD-Q6_K (32) from [unsloth's GGUFs](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), and Q8_0 from
  [ggml-org's](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) - the default is UD-Q4_K_XL wherever RAM holds the experts the card does not (+ the n-gram table + 8 GB), a smaller
  row only when RAM is short (one T4 with 70 % of the experts in RAM writes 43.6 tokens/s).
  Each unsloth quant is two files, the model and its n-gram table (11.5-21.8 GB), which stays in RAM / the page cache,
  never VRAM; both are pinned and sha256-checked. NVIDIA (Pascal on) and AMD, Linux, and Apple Silicon (one conversation
  at a time: [METAL.md](METAL.md#qwen4)); up to a 1M context (int8 K/V grown as
  it fills, the older part in RAM); pictures; drafting with its MTP block, several conversations at once (not on AMD
  yet); saved conversations. [Qwen4-35B-A3B](models/qwen4-35b-a3b.md).
  A pack (NVIDIA, AMD and the Mac alike) is one a quant, `<model folder>/pack-<quant>`
  (`Qwen4-35B-A3B/pack-ud-q4_k_xl` beside `pack-ud-iq3_xxs`), so quants set up side by side each keep their own;
  the shared `pack/` of an earlier setup is renamed to the quant whose files it indexes when that quant is set up
  again, and a start refuses a config whose pack indexes another quant's files.
- **Hy4-Flash** (`--model hy4-flash-maya-s`, or `hy4-flash` to be asked the size; `--hy4-quant maya-xs|maya-s|maya-m|maya-l`)
  - Project Maya's GGUF quants of Tencent's model on its own engine (`build/saguaro-hy4`): NVIDIA and AMD, Linux. The setup
  downloads the size's trunk, the n-gram table every size shares (63 GB, linked from another size's folder when one has
  it) and the vision tower - pinned and sha256-checked, `tools/hy4/download.json` - builds the pack
  (`tools/hy4/pack_gguf.py`) and writes the config for the cards chosen: four equal 16 GB cards get the layout measured
  on 4x Tesla T4 (`--tp 4 --chunk 2048 --reserve-gb 0.5`, a 131K context, `SAGUARO_HY4_HOT=1`), any other set the engine's own
  choices at 32K. [HY4-FLASH.md](HY4-FLASH.md).
- **Inkling 2 Mini** (`--model inkling-2-mini`) - unsloth's UD-Q4_K_XL GGUF, or one of Strata's packs of the same model
  (SQ-20 the original weights for a 24 GB card, SQ-15 for a 16 GB card, SQ-10 for a 12 GB card: `--ik2-quant
  ud-q4_k_xl|strata-sq-20|strata-sq-15|strata-sq-10`, `--model inkling-2-mini-sq-15` and its two siblings), on its own
  engine (`build/saguaro-ik2`),
  Linux: NVIDIA from the Tesla P40 / GTX 10 on (Pascal, compute capability 6.0 and newer, its own scalar
  kernels) with 8 GB or more, one card or two
  (`--gpu N`, `--gpus A,B`); or one AMD RDNA 3 / 4 GPU of 12 GB or more (checked on an RX 9070 XT). Where
  a card does not hold every expert the engine takes the offload path (the most-used experts in VRAM, the others pinned
  in RAM). The setup downloads the chosen file set and the vision tower (18.3 GB for unsloth's GGUF, pinned and
  sha256-checked,
  `tools/ik2/download.json`), or takes the files you have (`--model-dir`, also a quant of your own such as the one-T4
  quant), writes the tokenizer folder with the model's own chat template and the config for the layout (one 16 GB card:
  32K context; two: 131K; the menu offers 32768 to 1048576). Each GGUF on each card selection gets its own config
  (`saguaro-inkling-2-mini-gpu01.json` / `-gpu23.json` - a PC that runs two pairs keeps one per pair; a base-named
  config a setup before this wrote is kept in place by the pair whose cards it holds; a file of your own
  `saguaro-inkling-2-mini-<its name>-gpu<the cards>.json`), so the Models page switches between them each with its own layout; a setup run
  again works out what the setup chose (`--chunk`, drafting) for the file and cards, and keeps what you set yourself (on
  the Models page or by hand) - a Prompt chunk that does not fit the card is said, and the fitting one offered. It is the model the setup recommends on a PC with one or two NVIDIA cards under
  24 GB or one 16-23 GB AMD RDNA 3 / 4 GPU, where no Qwen3.8-Flash-Next quant runs there. Speeds:
  [INKLING2-MINI.md](INKLING2-MINI.md), and on [SPEEDS.md](SPEEDS.md) beside the other models.
- **NemoChonk Nano** (`--model nemochonk`, text only) and **Muse Glimmer 1.5 30B** (`--model glimmer`), on NVIDIA
  (Tesla P40 / GTX 10 and newer) and AMD. The setup offers Muse Glimmer on the Mac too (up to 262,144 tokens of context,
  one conversation at a time, no pictures yet), and does not offer NemoChonk there. Both run on `build/saguaro-model`
  (`build-metal/saguaro-model` on a Mac). The setup asks which published file to use, with the size of each and whether
  it fits this PC.
  A file bigger than this PC's memory gets a warning and a question, and is never refused. The licence notice is shown
  before the download, and every file is checked against its sha256. The contexts are 32768 to 1048576, 262144 by
  default. The files and the licences: [NemoChonk](models/nemochonk.md), [Muse Glimmer](models/glimmer.md).
- **MiniMax-M3.1-Flash** (`--model MiniMax-M3.1-Flash`) - [Mia-AiLab's EXL3 quant at 3.5 bits](https://huggingface.co/Mia-AiLab/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.5-bpw)
  (197 GB with MiniMax's DSpark drafter; every file pinned and checked, `tools/mm3/download.json`) on its own engine
  (`build/saguaro-mm3`): NVIDIA from V100 on, Linux and Windows - not on Pascal (Tesla P40 / P100, GTX 10): the
  engine's kernels are tensor-core only, there are no Pascal kernels (compute capability 7.0 or newer; on a Pascal
  card the setup names the models it runs instead); on AMD (as GLM's EXL3 quants there: the
  kernels pass their tests on AMD, the whole model has not run on one yet) - on AMD, Project Maya's GGUF quants
  (`--model minimax-maya-xs` / `minimax-maya-s`: [SETTINGS.md](SETTINGS.md#minimax-m31-flash)) run on one
  (an RX 9070 XT with 91 GB of RAM: Maya-S 69-118 tok/s prompts, ~5.5 tok/s answers,
  [AMD_SAGUARO.md](AMD_SAGUARO.md#minimax-m31-flash-on-amd)).
  About 250 GB of VRAM
  and RAM hold all of it; with less the setup warns. The same steps with these differences: the contexts are 32K-1M,
  the recommended one the largest (up to 256K) whose KV cache fits beside the model in this PC's VRAM + RAM, its RAM
  said, with warnings past 256K and when the cache would take the experts' RAM; the pack is `DIR/maya-mm3/`
  (`tools/mm3/pack.py`, Saguaro's own copy of MiniMax's chat template inside it); pictures are on - the model's vision
  tower runs in the engine (`--no-vision`: off); the config is `saguaro-mm3.json`, with tensor parallel in groups of 4 or 2
  where the GPUs make whole groups, KV streaming on, MiniMax's sampling (temperature 1.0, top-p 0.95) and thinking level
  Auto; then the DSpark drafter is measured on this PC (`--drafting` chooses without measuring), as DeepSeek's. Its
  settings: [SETTINGS.md](SETTINGS.md#minimax-m31-flash).

  Or orcarouter's [abliterated model](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1017-abliterated-GGUF)
  (DeepSeek-V4.1-Flash-1017 with its refusal direction taken out of the weights), in two versions:
  **Mix-128G** (`--ds4-quant abliterated-128g`; experts ~1.6 bits, ~114 GB of VRAM + RAM) and **Mix-256G**
  (`--ds4-quant abliterated-256g`; experts 2.5-4.25 bits by layer - IQ2_S / IQ3_XXS / IQ3_S / MXFP4 - ~236 GB of
  VRAM + RAM), in `<models>/DeepSeek-V4.1-Flash-1017-abliterated-GGUF/<version>`; `--ds4-quant abliterated` picks the
  one your PC holds. Their n-gram table (shard 2, not abliterated) is not downloaded: both read Saguaro's Q6_K tables
  (161 GB, in `Engram-Q6_K` beside them - linked from a Saguaro DeepSeek quant on the same drive, else downloaded once).
  Its repo is gated: accept its terms on Hugging Face, then set `HF_TOKEN` or run `hf auth login` - the download
  sends that token (curl reads it from a file only you can read). It is served as `deepseek-v4.1-flash-abliterated`,
  with DeepSeek's DSpark drafter and vision tower as for unsloth's GGUFs (the drafter only proposes tokens - the model
  checks each one).
- **Qwen3.8-Flash-Next** (`--model qwen3.8-flash-next`, or `--model qwen3.8-flash-next-q8_0` / `-iq3_s` /
  `-coder-iq1_m`; `qfn` and `qfn-q8_0` work too) - unsloth's GGUF quants of Qwen's own Qwen3.8-Flash-Next (UD-Q4_K_XL
  111.3 GB, the default, and Q8_0 188.2 GB) beside IST-DASLab's smaller GSQ-RCO IQ3_S (83.6 GB) and GSQ-RCO Coder IQ1_M
  (58.4 GB) for one 16-24 GB card, and Blackfrost-AI's CYBER-FROST-3.8 fine-tune as a quant of its own (112.5 GB,
  `--model cyber-frost`) on
  its own engine (`build/qfn/saguaro-qfn`, `engines/qfn`, from Strata): Linux, and Windows since 1.3.5 (builds on Windows, not yet run there with a graphics card - [WINDOWS.md](WINDOWS.md#qwen4-qwen38-flash-next-and-hy4-flash-on-windows));
  on Apple Silicon `--backend metal` sets it up too, in the two quants whose experts stream from the SSD
  (GSQ-RCO IQ3_S and UD-Q4_K_XL, a context of 16384 to 262144, no pictures and no draft layer there -
  [METAL.md](METAL.md)).
  NVIDIA from Pascal on (compute capability 6.0 and newer: a Tesla P40 is what it is measured on; a Tesla P100 (6.0)
  gets its own FP16 kernels but has not run it for us yet - the setup says so loudly, [P100-TESTING.md](P100-TESTING.md)
  is how to test it), the same for Qwen4: one GPU of 16 GB or more, or up
  to four equal ones taking the 48
  layers in turn (`--gpus A,B,C,D`; four "16 GB" sm_75 cards get the live 4x Tesla T4 server's own split); AMD: one
  RDNA 3 / 4 GPU of 16 GB or more, an APU not yet. `--check` prints the layout it would write for your cards, or the
  reason it does not fit - the 4x Tesla T4 server's split and one RX 9070 XT are what is measured; other layouts get
  the 48 layers shared out evenly and the engine's own prompt pipeline, and are said to be unmeasured.
  About 96 GB of RAM either way: the experts a card does
  not hold go in a pinned RAM tier of the RAM less 20 GB (`--resident-budget-gib`), the rest is read from the SSD;
  the contexts are 32768 to 1048576 (65536 recommended on one card, 262144 on a split; past the trained 262144 the
  elastic YaRN offers 524288 and 1048576). The same steps with these differences:
  the quant's files come pinned and sha256-checked from `tools/qfn/download.json`, or from the folder you have
  (`--gguf-dir DIR`; `--import-model FOLDER` finds them in a folder you downloaded yourself), and the pack indexes
  them in place; the picture tower (its mmproj, 0.9 GB) is fetched and its reader built for these cards
  (`vision-qfn`, `vision-qfn-hip` on AMD - `--no-vision` leaves both out, the reader starts when the first picture
  arrives); the Lamina MTP draft layer (0.8 GB) is downloaded and the setup asks whether to draft with it
  (`--drafting off` / `on`, like the other engines' drafters); the config is
  `saguaro-qwen3.8-flash-next-<quant>[-hip].json`, and `--parallel 4` lets several answers be written at once (off by
  default on one 16 GB card, where it measured slower, and 2 across several GPUs). `--calibrate` tunes the PCIe share,
  the draft floor and the CPU workers for this PC and measures the drafter (on a layer split the setup writes
  `--prefill-pipe auto[:SEED]` since 1.3.2: the engine measures the prompt pipe from the reads it does anyway, so
  `--calibrate` leaves it; only a fixed number there is still swept by an 8K read's speed), `--speed-calibration` measures the drafter
  alone and keeps the faster, and `--bench` benchmarks the model - all on `saguaro-qfn`. Its settings:
  [SETTINGS.md](SETTINGS.md#qwen38-flash-next-saguaro-qfn); what it is and its measured speeds:
  [Qwen3.8-Flash-Next](models/qwen3.8-flash-next.md); which program serves it (`SAGUARO_QFN_HOST`):
  [SETTINGS.md](SETTINGS.md#qwen-on-the-model-host); the AMD install and its measurements:
  [AMD_SAGUARO.md](AMD_SAGUARO.md#qwen38-flash-next-on-the-saguaro-qfn-engine); every measured figure on one screen:
  [SPEEDS.md](SPEEDS.md).

GLM-5.3-Flash's first run takes 20-40 minutes plus the download:

1. checks the PC (GPUs, driver, CUDA toolkit, compiler, RAM, CPU);
2. asks which GPUs to use (all of them by default, up to 16), how much context (32K recommended, 8K to 1M on offer),
   which model to
   download: GLM-5.3 · Maya-S (recommended; on cards of 24 GB or less the recommendation is Maya-S24), Maya-XS, Maya-M,
   Maya-M-Derisked, Maya-L, or turboderp's EXL3 quants at 3.05 or 4.05 bits (the EXL3 ones on NVIDIA and AMD, not on the
   Mac), and how it
   drafts: the model's MTP block (the default) or a [DFlash2 drafter](SETTINGS.md#drafting-with-dflash2) (NVIDIA RTX
   30 / A100 and newer, and one AMD Ryzen AI Max APU);
3. installs its Python packages into `.venv` and gets llama.cpp's source at a pinned commit (it lists both and asks);
4. compiles the engine for your GPU(s) (a few minutes, once);
5. **the model**: it shows the source, the size (Maya-S: 96.5 GB) and the exact `curl` commands, and downloads only
   when you answer `y`; every file is checked against its published sha256. You can run the commands yourself
    instead, or use files you already have: `./saguaro.sh --gguf-dir DIR` - other quants than the ones the list offers
    run, but Saguaro is not measured with them. With DFlash2 it also downloads the drafter (0.7 GB,
   checked against its sha256) next to the models;
6. builds the *pack* - the engine's index of the model files, about 1 GB, written into the model folder. A Saguaro
   model's files that were already there are checked against their sha256 first (once each); the pack records the
   files, and a start refuses it if they change afterwards (`--repack` builds it again);
7. **pictures**: compiles the image encoder (1 to 6 minutes, up to about 10 minutes on a small PC; once) and fetches its files (1.1 GB, shown and asked
   first); `--no-vision` skips it;
8. writes `saguaro-<model>.json` and `run-saguaro-<model>.sh` (a 1.2.1 install keeps its
   `maya-` config name until the next start renames it; Saguaro finds either); with DFlash2 it runs the
   [speed calibration](SETTINGS.md#the-speed-calibration) (5-20 minutes: DFlash2 stays only if it is faster on your
   PC); then the settings [tuned for this PC](SETTINGS.md) earlier, or it offers the tuning (about 10-15 minutes;
   `./saguaro.sh --calibrate` any time) - and starts the dashboard. To keep tuning by hand afterwards, what to try
   on a given machine and in what order: [Tuning guide](TUNING.md).

When you rerun setup for GLM-5.3-Flash on CUDA with the same native pack and GPUs in the same order, it keeps your
layer split, expert RAM-resident flag and RAM headroom. It also keeps `--spec` and `--spec-min-p` when you use the same
drafter (including MTP). If you explicitly pinned the expert CPU pool, the old lane count is reused with the same CPU
mask. A saved calibration or a new `--env SAGUARO_GLM_CPU_LANE=...` takes priority. A normal restart reads the existing
configuration directly.

> **The start takes a few minutes**: the engine pins most of the free RAM (all but about 6 GB) for its expert tier
> and warms its caches. Other programs get little RAM while Saguaro runs.

**Linux: systemd-oomd.** Stock Ubuntu 22.04 and newer run `systemd-oomd`, which ends a desktop session's whole
terminal (Saguaro, and the setup's own tuning with it) when the session's memory pressure stays over 50% for 20 seconds.
Loading a large RAM tier - about 200 GB of DeepSeek experts - reclaims the page cache for minutes and can cross that,
with RAM still free and nothing in `dmesg`; only the journal says `systemd-oomd killed ... process(es)` (issue #497).
`--check` and the setup warn when it runs. Stop it for the run with `sudo systemctl stop systemd-oomd` (it starts again
at the next boot), or exempt your user sessions for good with a drop-in, then log out and in:

```bash
sudo mkdir -p /etc/systemd/system/user@.service.d
printf '[Service]\nManagedOOMMemoryPressure=auto\n' | sudo tee /etc/systemd/system/user@.service.d/90-saguaro-oomd.conf
sudo systemctl daemon-reload
```

## RDNA4 EXL3 prefill

On an R9700 / RX 9070-family GPU, grouped EXL3 prompt processing can use the
RDNA4 matrix kernels, with 16-row tiles (opt-in for now: `EXL3_WMMA_GFX12=1`). [Guided setup](EXL3_RDNA4.md#guided-setup) shows how to save the
settings through `--env` or an existing configuration, verify the build and
tests, and switch back for comparison. This applies to EXL3 expert weights,
not GGUF, and floating-point results can differ from the portable path.

## Next time, and updating

**Next time**, just run `./setup.sh` again (or the model's `./run-saguaro-<model>.sh`): it starts right away, nothing is
downloaded twice, on the same screen - its dashboard shows the Monitor's numbers (the speed, where the experts live, the
GPUs, the requests), Tab its log. Ctrl+C stops it - and so does any other way of ending `saguaro.py`: `kill`, a
service manager, closing the terminal or the window, even a crash: the server and the engine end with it (the
engine keeps its conversation where there is time for that).

**Updating:** the dashboard's **About** says when a new version is out, and its **Update** button does it: Saguaro
downloads the new code (git), compiles only the engine files that changed and loads the same model again - the model
is not downloaded again, and your settings stay. By hand: stop Saguaro, run `./saguaro.sh --update`, then start it again.
(From 1.3.x to 1.4: [UPGRADING-1.4.md](UPGRADING-1.4.md).)
(The check asks GitHub for the latest release, at most every six hours; `SAGUARO_UPDATE_CHECK=0` turns it off.)
An install a supervisor starts (llama-swap, systemd) updates with `./saguaro.sh --update` and a restart of the
supervised server - [below](#running-under-llama-swap--systemd).

## Running Saguaro as a systemd service

Set the model up and start it by hand once first, then let a unit start it at boot. The unit runs the config the setup
wrote (`saguaro-<model>.json`, in the Saguaro folder):

```ini
[Unit]
Description=Saguaro
After=network-online.target
Wants=network-online.target

[Service]
User=you
WorkingDirectory=/path/to/saguaro
ExecStart=/path/to/saguaro/saguaro.sh --config /path/to/saguaro/saguaro-<model>.json
Restart=on-failure
RestartSec=30
RestartPreventExitStatus=75
TimeoutStartSec=3600
TimeoutStopSec=600
LimitMEMLOCK=infinity

[Install]
WantedBy=multi-user.target
```

- **A card hold is no failure.** While someone holds the GPUs (`./saguaro.sh --hold-cards`, a test tool's own hold -
  [USING.md](USING.md#holding-your-gpus-for-other-work)) a start exits at once with code 75.
  `RestartPreventExitStatus=75` keeps systemd from retrying into its start limit, which would leave the unit
  `failed` for good. Start it again when the hold ends: `sudo systemctl start <unit>`.
- **Memory-lock limit.** The engine page-locks its expert RAM tier (`mlock`), and a plain account may lock far less
  than that (`ulimit -l`: 64 KiB on older distros, 8 MiB on newer systemd), so without this line the tier's cold tail
  stays pageable and the kernel may swap cold experts out (the engine says `mlock failed (raise ulimit -l)` at
  start). `LimitMEMLOCK=infinity` in the unit covers it; a terminal start raises the soft limit to the hard one
  itself and says once what to do when even the hard limit is too low.
- **Time to start and stop.** A big model at a long context takes a long time to load (the engine pins its expert tier
  in RAM and warms its caches), and the more context you give it (1M tokens, say), the longer. systemd ends a unit that
  is not up inside `TimeoutStartSec` and starts it again, which then loads again, for ever. Set it well above the
  slowest start you have seen by hand (`TimeoutStartSec=infinity` turns it off). `TimeoutStopSec` is the time Saguaro has
  to save its conversations and free the GPUs after the stop signal; give a big model several minutes. The engine
  sizes its exit save by what is left to write and the disk's measured speed (`"exit_save_timeout_s"` in the config,
  SETTINGS.md), and the server waits that long plus the time to free its memory: a start warns when the unit's
  `TimeoutStopSec` is shorter than a stop with a full context could take. Under llama-swap the same holds for
  llama-swap's own unit (its stop ends the servers it started): give it a drop-in with `TimeoutStopSec=` of a few
  minutes (`systemctl edit llama-swap`, `[Service]` / `TimeoutStopSec=5min`).
- **Run the calibration once, by hand, first.** A start measures nothing when nobody is there to wait (a service, a
  pipe, `--yes`): it prints one line naming what it skipped and starts with the engine's defaults. Run the
  calibrations yourself in a terminal while the service is stopped (`./saguaro.sh --config saguaro-<model>.json
  --speed-calibration --no-start`, and for MiniMax `--calibrate --no-start` too). They load the model a few times and
  keep the answer in the config, so the service starts straight from it afterwards. A terminal start of the same config
  still measures what is missing, as before.
- **Logs.** The server's output (the same lines a terminal shows) goes to the journal: `journalctl -u saguaro -f`. The
  engine writes its own log to the file named by `"log"` in the config, `saguaro-<model>.log` beside it by default.
- The model needs the whole machine: stop the service before a calibration, a setup or `--check`, and do not start two
  units on the same GPUs.

## Running under llama-swap / systemd

A supervisor (llama-swap, systemd) starts the servers itself; the dashboard's Update button and the restart it does
are then the supervisor's business, and Saguaro's own update path is the stock one - exactly what any user's install
runs:

```sh
cd /path/to/saguaro
./saguaro.sh --update            # fetch + checkout, then rebuild what changed; starts no server
sudo systemctl restart saguaro   # ... or restart the supervised servers (llama-swap reloads its configs)
```

- **`./saguaro.sh --update [--ref <tag|branch|commit>]`** moves the checkout (default: the latest release tag; a host
  that tracks a branch passes `--ref <branch>`, a prerelease tag its `vX.Y.Z-beta.N` / `vX.Y.Z-rcN` - these update
  exactly like a release, only the ref differs) and then rebuilds the engines and picture readers of **every installed config** whose source changed:
  the `saguaro-*.json` files at the root, plus any config a supervisor names (`--config` repeated, `--configs-dir
  DIR`). A Qwen4 config written by 1.3.1 (engine `saguaro-qfn-qwen4`) is rewritten to `saguaro-qfn` first, the one
  engine both Qwen models run on since 1.3.2. It compiles in the install's own build dirs, prints what changed and
  what was compiled, and never starts a server. A Qwen config on Linux with NVIDIA or AMD cards has two programs, `saguaro-qfn` and
  `saguaro-model`: both are compiled (a full compile takes about 60 % longer than `saguaro-qfn` alone), and go back, together. A build that fails puts the engine (or reader) from before back in
  place (kept as `<exe>.update-prev` during the build) and exits non-zero. A config whose engine cannot be compared (no build stamp in its
  build dir, or an engine this version does not build) is said as "not checked", with `--setup --rebuild` as the way
  to compile it.
- **The update checks each Qwen config against the new version's memory plan** before it keeps the new version.
  - **The config fits,** or the engine has no plan to ask: the update goes on.
  - **The config is over-allocated:** every card holds its share, but the full context does not fit in VRAM and RAM
    together. The update says what is short and which context the machine can guarantee, keeps the config as it is and
    goes on. The config loads. The engine's load line and `/health` (`overallocated`) say so, and the Monitor page's
    Context bar shows in red the part of the context that this machine cannot hold at the moment.
  - **A card cannot hold its own share:** at a terminal you choose: write the suggested context into the config, keep the
    config as it is, or cancel and stay on the version you have. Without a terminal (`--yes`, a service) the update
    stops, puts the version from before back and exits with an error. `/health` shows the reason until an update
    completes.
- **A stale engine is said, never compiled at a supervised start** (that would time out the supervisor's health
  check): when llama-swap or systemd starts `serve/server.py` whose config's engine was compiled from a source the
  folder does not have any more, the log carries one loud line naming `./saguaro.sh --update`, and the dashboard's
  **About** shows the same. Run it, then restart.
- **Channels.** The dashboard's About shows which channel the install is on - `release` (at a release tag),
  `beta <branch>` (on a branch) or `commit` - and updates within it: a beta folder's Update button fast-forwards to
  the branch's tip, a release folder's to the latest release tag. A prerelease says so in its `VERSION` line
  (e.g. `1.3.7-beta.1`, `1.2.17-rc1`, `1.3.0-dev`). The flow is beta -> rc -> release: early test builds are betas
  (`vX.Y.Z-beta.N`); an rc (`vX.Y.Z-rcN`) is a build we would ship as-is if it passes, and it runs the full gate -
  the soak step included; only then is the commit tagged `vX.Y.Z` and released (docs/RELEASE-CHECKS.md).
  A beta install is set up like any other: `./saguaro.sh --setup --ref <branch>`
  moves the checkout there first, or clone fresh at that ref and run the normal setup.
- **A second install side by side** (a beta box next to production, e.g. `/opt/llm/saguaro-beta`): a fresh clone at
  that ref plus the normal setup, with its own configs, build dirs, `var/` sessions, ports and llama-swap / systemd
  entry - and the model FILES shared with the production install (`--models-dir` pointing at the same folder), never
  its state. Update each install with its own `./saguaro.sh --update`; they do not touch each other's files.
- The unit above (`saguaro.sh --config ...`) goes through saguaro.py, which compiles a changed engine at every start;
  a supervisor that runs `serve/server.py` directly does not - for those, `--update` is the path.

## Options

| Option | |
| --- | --- |
| `--setup` | set up again (other GPUs, context, model folder) |
| `--check` | only check the PC |
| `--gguf-dir DIR` | use GLM-5.3-Flash GGUF files you already have: their folder, or the `.gguf` file (the first one of a split model) when the folder holds several models. The folder must be writable: the pack goes inside it. A GGUF Saguaro does not list (a pruned model such as RCO-152E included: the shipped expert profile is for 288 experts a layer and is left out of any other count) gets its own sampling (`general.sampling.*`) and chat template from the file, else GLM's |
| `--models-dir DIR` | where downloaded models go, each in a folder named after it - `DIR/Maya-L/` holds that model's GGUF files (default `../saguaro-data/models`; a new install creates it, and an earlier `../Saguaro-data` or `../Maya-data` is used as it is - never renamed or moved - while `../saguaro-data` is not there); put it on the NVMe |
| `--import-model FOLDER` | use model files you downloaded some other way (a download manager, a copy from another PC, a Hugging Face cache): finds Saguaro's published files in FOLDER and its subfolders by size and sha256 - their names do not matter - and moves them into `--models-dir`'s layout (same drive) or copies them (another drive, a cache link: `--copy`; the originals stay). Prints what was found, what is missing and what did not match; files that did not match are never touched, and a file already in place is never replaced. Moved files are recorded as verified. With `--model` the setup runs in the same run and writes the config; without one it ends non-zero with the command that sets the model up (issue #3) |
| `--copy` | with `--import-model`: copy the files that cannot be moved |
| `--download-model` | download the model without asking (the commands and size are still printed) |
| `--model NAME` | which model and files, without asking. Project Maya's quants by their setup id - the model first, then the tier (XS, S, M, L by the experts' bits): `glm-maya-s`, `glm-maya-s24`, `glm-maya-xs`, `glm-maya-m`, `glm-maya-m-derisked`, `glm-maya-l`, `deepseek-maya-xs`, `deepseek-maya-s`, `deepseek-maya-m` (Maya-M's files are not published yet: named, it says so), `minimax-maya-xs`, `minimax-maya-s`, `hy4-flash-maya-xs`, `hy4-flash-maya-s`, `hy4-flash-maya-m`, `hy4-flash-maya-l` (or the full name, e.g. `MiniMax-M3.1-Flash-Maya-XS`). Or a model, its files asked: `DeepSeek-V4.1-Flash-1017`, `MiniMax-M3.1-Flash`, `Hy4-Flash`, `Inkling-2-Mini` (`inkling-2-mini`, and its Strata packs `inkling-2-mini-sq-20` / `-sq-15` / `-sq-10`), `Qwen3.8-Flash-Next` (`qwen3.8-flash-next`, `-q8_0`, `-iq3_s`, `-coder-iq1_m`; `qfn` and `qfn-q8_0` too) and its CYBER-FROST quant (`cyber-frost`), `Qwen4-35B-A3B` (`qwen4-35b-a3b`, `qwen4-35b-a3b-ud-iq2_m`, `qwen4-35b-a3b-q8` ...), `nemochonk` (`nemochonk-nano`), `glimmer` (`muse-glimmer-1.5-30b`). The names used before still work: `Maya-S-v2-IQ2_XXS` (GLM-5.3 · Maya-S), `Maya-S24`, `Maya-M`, `Maya-M-Derisked`, `Maya-L`, and `EXL3-3.05bpw` / `EXL3-4.05bpw` / `EXL3-sc_4.10bpw` - an EXL3 quant of GLM-5.3-Flash at 3.05 or 4.05 bits per weight, or the self-calibrated one at 4.10 with 8-bit attention and shared experts ([3.05bpw](https://huggingface.co/turboderp/GLM-5.3-Flash-exl3/tree/3.05bpw), 125.3 GB; [4.05bpw](https://huggingface.co/turboderp/GLM-5.3-Flash-exl3/tree/4.05bpw), 165.2 GB; [sc_4.10bpw](https://huggingface.co/turboderp/GLM-5.3-Flash-exl3/tree/sc_4.10bpw), 167.8 GB; all with the MTP block) that the engine reads in place from its safetensors: NVIDIA, and AMD; 3.05bpw tested on Linux, none measured against the FP8 model (`EXL3-sc_4.10bpw` is not in the setup's list: named by hand, or set up before, it works as before) |
| `--model-dir DIR` | use DeepSeek-V4.1-Flash-1017's files you already have: the folder with a GGUF's shards, or with the EXL3 quant's files and the Engram shards `model-00047-of-00048.safetensors` / `model-00048-of-00048.safetensors` of DeepSeek's repo (it must be writable: the pack goes inside it). Or an EXL3 folder of GLM-5.3-Flash or MiniMax-M3.1-Flash at any bit rate that is not one of the listed downloads (turboderp's other branches, Mia-AiLab's other bit rates): the setup reads the folder's own `config.json` and `model.safetensors.index.json`, checks each file whole by its header, never offers the listed downloads for it, writes a config named after the folder (`saguaro-<folder>.json`) and uses the folder's own sampling (`generation_config.json`) and chat template (`chat_template.jinja`) - GLM's / MiniMax's where the folder has none. MiniMax: `--model MiniMax-M3.1-Flash --model-dir DIR` is the same |
| `--ds4-quant Q` | DeepSeek-V4.1-Flash-1017's files. unsloth's GGUFs: `gguf-iq2_xxs` (the default where VRAM + RAM hold its 166 GB), `gguf-iq1_s` (the default on a smaller PC, 123 GB), `gguf-iq1_m` (about 150 GB), `gguf-q2_k_xl` (about 200 GB), `gguf-iq3_xxs` (about 234 GB), `gguf-iq3_s` (close to Q8's quality, about 270 GB), `gguf-q8` (UD-Q8_K_XL), and by hand only `gguf-q3_k_xl` and `gguf-q4` (UD-Q4_K_XL: dense weights Q8_0). Under the menu's "more published files": `maya-s`, `maya-xs` (Project Maya's quants, the same as `--model deepseek-maya-s` / `deepseek-maya-xs`), `exl3` (LibertAIDAI's EXL3 quant at 2.9 bits), `exl3-3.5` (its 3.5-bit quant: closer to the original, about 280 GB of VRAM and RAM), `abliterated-128g` / `abliterated-256g` (orcarouter's abliterated model as its Mix-128G / Mix-256G GGUF, with Saguaro's Q6_K n-gram tables; `abliterated`: the one this PC holds; a gated repo: `HF_TOKEN` or `hf auth login`); the EXL3 quants need NVIDIA V100 or newer (pictures: RTX 30 / A100 or newer) and are offered only there, and on AMD (as GLM's EXL3 quants there; [docs/EXL3_HIP.md](EXL3_HIP.md)) |
| `--ik2-quant Q` | Inkling 2 Mini's files: `ud-q4_k_xl` (unsloth's GGUF, the one measured here), `strata-sq-20` (Strata's pack of the original weights: a 24 GB card), `strata-sq-15` (a 16 GB card), `strata-sq-10` (a 12 GB card) - the same as `--model inkling-2-mini-sq-15` and its siblings; not given: the setup picks the file set that fits these cards |
| `--qwen4-quant Q` | Qwen4-35B-A3B's files: a quant's name (`UD-IQ1_M`, `UD-IQ2_XXS`, `UD-IQ2_M`, `UD-IQ3_XXS`, `UD-Q4_K_XL`, `UD-Q6_K`, `Q8_0`, or any other of unsloth's) or `q1` / `q2` / `q3` / `q4` / `q6` / `q8`; given alone it picks Qwen4 too; not given: the setup asks, UD-Q4_K_XL recommended where RAM holds what the card does not, else the largest row RAM + VRAM hold, but never under UD-IQ3_XXS where that runs |
| `--hy4-quant Q` | Hy4-Flash's size: `maya-s` (the measured one), `maya-xs`, `maya-m`, `maya-l` - the same as `--model hy4-flash-maya-s` and its siblings; not given: the setup asks, the size your memory holds recommended |
| `--mm3-quant Q` | MiniMax-M3.1-Flash's files: `exl3` (Mia-AiLab's EXL3 quant at 3.5 bits, NVIDIA), `maya-xs` or `maya-s` (Project Maya's GGUF quants, the same as `--model minimax-maya-xs` / `minimax-maya-s`; `gguf-xs` / `gguf-s` before) |
| `--no-vision` | text only: no image encoder (DeepSeek, MiniMax: their vision tower off; Qwen-3.8-Flash-Next: no mmproj download) |
| `--vision-gpu N` | the picture encoder's card: N (nvidia-smi's number, HIP's on AMD) runs the image encoder on that card alone, resident - its ~2 GB come off that card instead of the model's own (a 2-model box, or a host with a spare small card); written into the config's `"vision"` entry (`"gpu": N`) and kept by a setup again. Not given: the model's first card, as before - the encoder then runs on demand, lending the expert pool's tail. The models with their own encoder (GLM-5.3-Flash, Qwen3.8-Flash-Next, Qwen4, Inkling 2 Mini); DeepSeek's and MiniMax's vision tower runs in the engine (its `--vision-gpu` in the args) |
| `--draft mtp` / `--draft dflash2` | how the model drafts tokens ahead: its MTP block (the default), or a DFlash2 drafter - downloaded (0.7 GB) into `DIR/GLM-5.3-Flash-DFlash2/` and passed as `--dflash` (Maya-L: +44% on nine GPUs, +12% on two, +19% on one GPU; NVIDIA RTX 30 / A100 and newer, and one AMD Ryzen AI Max APU (Strix / Gorgon Halo) - older cards and other AMD GPUs keep the MTP block unless you pass this; the drafter's license is CC BY-NC-ND 4.0, non-commercial use only). The [speed calibration](SETTINGS.md#the-speed-calibration) then keeps it only if it is faster on your PC |
| `--gpu N` / `--gpus 0,1,2,3` | one GPU, or several (up to 16) that split the model's layers |
| `--context N` | context length in tokens: 8192, 32768 (default), 65536, 131072, 262144, 524288, 1048576 - GLM-5.3-Flash's own reach, which the engine runs (its context's caches are elastic by default: positions you do not use cost no VRAM); on the Mac (Metal) the menu stops at 131072; DeepSeek: 32768, 65536, 131072, 262144, 524288, 1048576 (recommended 262144 where VRAM + RAM hold the model, else 65536); MiniMax: the same list, the recommended one by this PC's memory and run end to end here to 262144; Hy4-Flash: 8192, 32768 .. 1048576 (the model's own 1M, elastic); Inkling 2 Mini: 32768 .. 1048576 (32768 on one 16 GB card, 131072 on two; on a Mac the largest its memory holds, 131072 on 32 GB); Qwen3.8-Flash-Next: 32768 .. 1048576, 65536 by default and 262144 where the layers are split (past the trained 262144 the elastic YaRN takes it to 1M; a Mac stops at 262144, from 16384 up); Qwen4-35B-A3B: 32768 .. 1048576 (its native 1M); on a Mac 1M is recommended, its K/V grown on demand and each request held to the RAM left then ([METAL.md](METAL.md#qwen4)); elsewhere by default the largest of 1M / 512K / 256K the card and the RAM serve - its int8 K/V grows as a conversation fills, past 32K the newest 32768 positions in VRAM and the older in pinned RAM (`--kv-resident 32768`): 1M on one T4 with 64 GB of RAM |
| `--vram-reserve-mib N` | VRAM in MiB the expert pool leaves free on each GPU (default 700), kept in the config - more where the desktop or other programs on the GPU need room ([the expert pool's size](SETTINGS.md#the-expert-pools-size)) |
| `--port N`, `--host 0.0.0.0 --api-key KEY` | another port; reachable from your network (always set a key; several: `KEY1,KEY2`). Without them a config the setup writes keeps the server settings it had - a new model's config takes them from the install's most recently used config: `api_key`, `host`, `allow`, `cors_origins`, `mcp_servers`, `idle_unload_s`, `priority_idle_s`, `live_prices`, the port, and (new configs only) `reasoning_effort`; the setup lists what it kept |
| `--allow CIDR[,CIDR]` | answer only clients in these networks (`192.168.40.0/22`; this PC is always let in), written into the config's `"allow"` and kept by a setup again; `--allow ''` answers every client again |
| `--idle-unload SECONDS` | unload the model after this many seconds without a request (`600` on a gaming PC: a forgotten session frees the GPU; the next request loads it again; `0` = never), written into `"idle_unload_s"` and kept by a setup again |
| `--env KEY=VALUE` | an engine setting kept in the config (see [Tuning](SETTINGS.md)). An empty value drops the key: `--env SAGUARO_GLM_RAM_HEADROOM_GB=` removes it from what the config before (or the layout) carried, so nothing of it reaches the engine - the engine reads an empty value as unset, and a setup again would otherwise keep re-adding it |
| `--host-compiler g++-12` | when your g++ is newer than your CUDA accepts ("unsupported GNU version") |
| `--nvcc PATH` | build with this CUDA toolkit instead of the newest installed one that fits your GPUs (`--nvcc /usr/local/cuda-12.8/bin/nvcc` beside a CUDA 13 install) |
| `--cuda-arch N,M` | build the engine for these CUDA architectures instead of what the chosen GPUs report - build on a newer PC to run on a Tesla P40 (`--cuda-arch 61`), or a card whose compute_cap nvidia-smi misreports; an all-below-75 list still asks for a CUDA 12.x toolkit, and CUDA 13 is refused with the reason (issue #1) |
| `--isa-floor auto\|avx\|none` | the CPU instruction floor of an all-pre-Turing (Pascal / Volta) QFN engine build - the QFN engine is the only one with the knob, other targets accept and ignore the switch: auto (the default) names `avx` when the CPU has no AVX2 - Ivy Bridge and the like - and `none` below AVX; `avx` or `none` say it directly, for building on one PC to run on an older one (the hand-built P40 recipe's `-DSAGUARO_ISA_FLOOR=avx`) |
| `--update` | update this install (the stock path for a supervised install): fetch and check out a ref (default: the latest release tag), then rebuild the engines of every installed config whose source changed - the `saguaro-*.json` files at the root plus `--config` (repeatable) and `--configs-dir` - in the install's own build dirs. Never starts a server; a failed build leaves the engine from before in place and exits non-zero ([below](#running-under-llama-swap--systemd)) |
| `--ref REF` | with `--update` or `--setup`: the tag, branch or commit to move to (a beta / development branch updates and sets up exactly like a release - only the ref differs) |
| `--configs-dir DIR` | with `--update`: also rebuild the engines of the configs in DIR (a supervisor's own folder) |
| `--config FILE` | the installed JSON config to start, or for `--bench` / `--report` (default: the most recently used); repeatable - with `--update`, the configs a supervisor names are rebuilt along with the install's own |
| `--vision-dir FOLDER` | GLM-5.3-Flash: the folder with the vision encoder's files (`mmproj-GLM-5.3-Flash-F16.gguf`, `GLM-5.3-Flash-vocab.gguf`) when they are not in `<model folder>/vision`, the model folder or the folder above it |
| `--llama-dir DIR` | a llama.cpp checkout at the pinned commit, instead of downloading its source |
| `--report` | write `saguaro-report.txt`: this PC, the setup and the engine's log lines a bug report needs |
| `--bench` | a standard speed test of the installed model, with Saguaro stopped: one warm-up answer, three answers of 256 tokens (greedy, thinking off), 2K and 8K prompts 3 times each, and (`--bench-parallel on`, the default) 1, 2 and 4 2K prompts at once; writes `saguaro-bench.txt` and `saguaro-bench.json`. `--bench-smoke`: two short answers only (does it load and answer). `--compare BUILD` (a Saguaro folder or a git ref) alternates another build on the same files, `--bench-rounds N` (2) times each. `--bench-out DIR` (or `SAGUARO_BENCH_DIR=DIR`) writes the run's files - `saguaro-bench.txt`, the engine log(s), `saguaro-bench.json`, the `saguaro-bench-results.txt` line - and the throwaway conversations there instead of the Saguaro folder, so a bench of a production install from outside leaves the install's own files alone (default: the Saguaro folder). `--bench-wait MIN` (10) waits for a quiet machine; `--bench-lock-ok` accepts a GPU lock you hold; `--bench-anyway` (or `SAGUARO_BENCH_ANYWAY=1`) runs on whatever the machine holds - the quiet check's findings are written to `saguaro-bench.txt` instead of refusing the run, and it does not wait. A small holder (under 1 GiB on a card under 5% busy) is noted in the report and gone past without any flag. A Saguaro server on the config's port is still refused (the benchmark needs the GPU memory it holds) - identified by its own `/health` JSON, so another program on that port (llama-swap fronting Saguaro, say) is not a refusal and the run goes on beside it; `--bench-anyway` passes a real Saguaro too, said in the report. `--bench-tokens FILE` saves the greedy tokens; `--bench-text-ref REF` cuts the prompts from another ref's docs |
| `--rebuild`, `--repack` | compile the engine / build the pack again |
| `--full-build-output` | every line of the compilers on the screen. Without it each compile step shows one progress line and writes the compilers' output to `build-engine.log` / `build-vision.log` in the install folder (its last lines are shown when a step stops). `SAGUARO_BUILD_OUTPUT=full` does the same |
| `--calibrate` | tune the engine for this PC (see [Tuning](SETTINGS.md) and the [tuning guide](TUNING.md)): GLM's CPU lane, DeepSeek's `--tp` and CPU threads, MiniMax's [prefill calibration](SETTINGS.md#minimax-m31-flash) (the chunk and the matrix products' library a prompt is read with); Qwen4's compiled engine is QFN's, so it takes QFN's tuning (the PCIe share, the draft floor, the CPU workers, its MTP drafter measured on and off); then start; with `--no-start` only tune |
| `--speed-calibration` | measure again whether the drafter (DFlash2, or DeepSeek's or MiniMax's DSpark) decodes faster on this PC ([how](SETTINGS.md#the-speed-calibration); 5-30 minutes, with Saguaro stopped) and keep the faster, then start; with `--no-start` only measure |
| `--ram-budget-gib N` | answers "How much RAM can Saguaro use?" (asked on a Mac of 64 GB or less, or where the model would take more than half the RAM): the model holds at most N GB, the rest read from the SSD - Qwen4 and Qwen3.8-Flash-Next on a Mac (the streamed arena), GLM-5.3-Flash on a Mac (`--expert-gb`); Qwen4 on NVIDIA / AMD also offers a bare-minimum line (6 GB: no expert kept in RAM, all read from the disk, up to a 64K context; measured: 6 GB holds a filled 64K context, 12 GB a filled 256K one) and wants 10 GB of RAM in the PC (16 GB for 256K); a PC of 16 GB or less also gets an 8 GB line (marked slower: it reads more experts from the SSD); with no model chosen, a PC of 64 GB of RAM or less is offered Qwen4-35B-A3B first (the quant its cards and RAM hold); a setup again keeps the earlier answer; the dashboard's Settings > Model offers the same amounts |
| `--drafting measure\|on\|off` | the drafter without the question: `measure` = the speed calibration (the default with `--yes`), `on` = draft with it, `off` = no drafting - both skip the measuring |
| `--no-speed-calibration` | the same as `--drafting on` |
| `--session-saves on\|evict\|off` | when Qwen3.8-Flash-Next's and Qwen4-35B-A3B's saved conversations reach the disk (on NVIDIA/AMD; written into the config, issue #6): `on` (the default) appends every finished turn to its session file; `evict` writes a conversation only when it leaves the RAM/VRAM cache and at the exit (`SAGUARO_TURN_SAVE=0`) - far less written, a returning one still restores from its file; `off` saves nothing (`--session-dir-gib 0`) - conversations live in RAM only, after a restart or a model switch every one is read again from its prompt. What each mode costs: [USING.md](USING.md#saved-conversations) |
| `--yes` | the recommended answers (the model download still needs `--download-model`) |
| `--plain` | the setup in plain text with typed answers, and Saguaro in the terminal, not on their own screen (a pipe gets this too, and `--yes` a plain setup); the setup screen's whole output is in `maya-setup.log` |

## Web pages on another address

A browser stops a web page served from another address (a local chat client on `http://127.0.0.1:8090`, say) from
calling Saguaro's API unless Saguaro allows that page. List the pages in the config, `saguaro-<model>.json`:

```json
"cors_origins": ["http://127.0.0.1:8090"]
```

Exact addresses (scheme, host and port, no path); `["*"]` lets every page in - set an `api_key` with it, or any page
you open could use your model. It opens `/v1/*` and nothing else: the settings and the tools stay for Saguaro's own page.
Without it nothing changes. A new `--setup` writes the config again: add the line back after it.

## Giving the GPU back when idle

To share the PC with other GPU programs (another model server, games), let Saguaro unload the model after a while without
requests. In the config, `saguaro-<model>.json`:

```json
"idle_unload_s": 900,
"env": {"SAGUARO_GLM_SLOT_KEEP": "1"}
```

(`--idle-unload 900` on the server's command line does the same.) After that many seconds with no request running or
waiting, the engine ends: its GPU memory and its pinned RAM tier are given back (an RTX 3090 with Maya-S24: 22.9 GB of
VRAM and 79 GB of RAM). The dashboard and `/health` say `unloaded`, and `/v1/models` still lists the model with the
status `unloaded`. The next request loads the model again - about a minute before its first token - and the experts
in VRAM warm up again over the next answers. With `SAGUARO_GLM_SLOT_KEEP=1` the conversation in the model is written to
the disk on the way out and read back, so the next turn of the same chat reads only its new tokens (1,630 of 1,690
prompt tokens reused after an unload). `0` (the default): never. A new `--setup` writes the config again: add the
lines back after it.

## If the build fails

- **Visual Studio Build Tools are installed but not found (Windows):** Saguaro checks the Installer's
  `%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe` first. If that copy is missing, it also
  looks for `vswhere.exe` on `PATH`. A [standalone copy](https://github.com/microsoft/vswhere/releases) can locate
  Build Tools in a custom installation directory; put its folder on `PATH` and restart Saguaro. The C++ component
  and CUDA-compatible Visual Studio version checks still apply.
- **"nvcc ... cannot build for these GPUs":** Volta needs CUDA 12.x, Blackwell 12.8 or newer. The setup takes the
  newest installed toolkit that fits.
- **Building without the setup** (`tools/build.py <new build dir>`, or `tools/qfn/build.sh <new build dir>`,
  a thin wrapper over it): one build entry point for every backend - the setup's own configure lines, so a dev
  build is the measured build.  `python tools/build.py scratch/build-t4` compiles the engine (sm_75, the
  measured T4 pair); `--arch 61` builds Pascal (it refuses a CUDA 13 toolkit for sm_6x/sm_70 up front, with the
  reason and where the 12.x toolkit lives, and takes `--nvcc` / `--host-compiler` / `--isa-floor` like the
  setup); `--backend hip` (`--arch gfx1201`, `--rocm ...`) and `--backend metal` the AMD and Mac paths;
  `--vision` builds the picture reader too; `--print` shows the lines without running anything.  A fresh
  clone needs nothing by hand: the build fetches `third_party/llama.cpp` itself at the pinned commit (the
  setup's own getter) and finds `cmake` / `ninja` in `.venv/bin` first (the setup's step 3 pip-installs them
  there), then on PATH - a tool in neither stops it with the way to get it (issue #3).  USERS build
  with `./saguaro.sh --setup`, which does everything the hand recipes used to ask by hand: on an all-Pascal box
  it picks a CUDA 12.x toolkit, refuses a CUDA 13 one with the reason (CUDA 13 dropped sm_6x and sm_70), passes
  the cards' `sm_NN`, names the CPU's ISA floor on an older CPU (an AVX1-only one: `-DSAGUARO_ISA_FLOOR=avx`),
  and builds the picture reader too.
- **"unsupported GNU version":** `./saguaro.sh --setup --host-compiler g++-12` (install `g++-12` first).
- **`cuda_profiler_api.h` is missing:** Saguaro's CUDA build needs the profiler API header as well as `nvcc` and the
  runtime (NVTX is used when it is there, not needed). Install that development component for your toolkit. With a split
  CUDA 13 toolkit, NVIDIA's official header wheel can also stay in a project-local folder:

  ```sh
  python3 -m pip install --target .cuda-headers \
    nvidia-cuda-profiler-api==13.3.27
  CPATH="$PWD/.cuda-headers/nvidia/cu13/include${CPATH:+:$CPATH}" ./saguaro.sh --setup
  ```

  Select wheel versions that match your toolkit. This include layout was checked with CUDA 13.3 and
  `nvidia-cuda-profiler-api==13.3.27`; other CUDA major versions can use a different
  layout. Use the same `CPATH` when rebuilding after an update. No shared toolkit files need changing.

## Adding a model family: the family descriptors

Every model family the setup knows is one descriptor file under `families/` (`families/qfn.py`,
`families/qwen4.py`, `families/glm.py`, ...): its name and shown name, the `--model` ids that resolve to it,
its engine (build target, binary, and whether that engine answers `--plan --json` - the memory plan p3
added), its quants and where their files are pinned (the manifest or catalog under `tools/`), its vision
companion, its drafter, the default context menu and recommendation, the `--parallel` rule and the engine's
own cap, the backends it runs on and its compute-capability floor - and, until its engine has a planner of
its own (P7), the family's fit rules: the layout and memory arithmetic the setup's questions read (moved
there from the old per-family `tools/*_fit.py` fit models, which are gone).

**A new family is a new descriptor file.** Copy the nearest family's file, set its fields, and register it:

1. `families/<family>.py` - every field the loader requires (`FAMILY`, `NAME`, `SHOWN`, `IDS`, `ENGINE`,
   `QUANTS`, `VISION`, `DRAFTER`, `CONTEXTS`, `DEFAULT_CONTEXT`, `PARALLEL`, `BACKENDS`, `MIN_CC`; `None`
   where the family has none) - a descriptor that misses one fails to load, by name.
2. `families/__init__.py`'s `ORDER` - one line: the family's place in the model question's rows (the order
   is the menu's order).
3. The engine's build target must exist (`family_target` / `exe_for_target` resolve it; the engines live
   under `engines/` and `src/`).

`tools/test_family_descriptors.py` fails on a file that is not registered, a registration without a file, or
a missing field, and pins the values the setup's screens carry; the setup's golden transcripts
(`tools/test_setup_*.py`, one per family, on fake hardware facts) pin what the setup asks and shows. The
setup reads the descriptors everywhere it used to carry per-family branches: the family list and its order,
the shown names, the `--model` id map, the build targets and engine binaries, the compute-capability floors
(the bl26 table), the Metal engines, the `--parallel` families and caps, the context menus and defaults, the
quant name tables and their manifests. Fit is the engine's: where the descriptor's `ENGINE["planner"]` is
true the setup asks the engine's `--plan --json` for the config it wrote (`setup_plan_check`, the same
verdict `--update`'s CTX-8 check reads) and offers the nearest valid pair; until every engine plans, the
descriptor's fit rules price the layouts the questions offer.
