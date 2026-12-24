# Running Ling-3.2-air

What works today, and what does not yet. Ling-3.2-air runs on its own engine, `saguaro-ling` (`src/ling`, CMake target `maya-ling`), which
alesha-pro contributed (PR #1224).

## 1. The model

[inclusionAI/Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air) (MIT), architecture `bailingmoe3`:

| | |
| --- | --- |
| Layers | 42: 35 with a constant-size recurrent state (KDA), 7 with a latent KV cache (MLA) |
| Experts | 40 of the layers route: 512 experts a layer, 8 a token |
| Draft block | the model's own MTP block (block 42), where the file carries it |
| Pictures | a vision tower, as a separate `mmproj` GGUF |
| Context | trained for 262,144; the setup offers 8,192 to 1,048,576 - past the trained reach on elastic YaRN (§4) |

## 2. Where it runs

| | |
| --- | --- |
| NVIDIA, Linux | Tesla P40 / GTX 10 (Pascal, compute capability 6.1) and newer, one GPU or several. Pascal runs the engine's FP32 / DP4A kernels and the portable decode attention (no tensor cores there); V100 / RTX 20 and newer take the WMMA tensor-core decode |
| NVIDIA, Windows | the same cards (`START-SAGUARO.bat --setup --model ling-3.2-air-maya-s`); the experts read from the SSD go through Windows' file cache (no unbuffered reads there) |
| AMD, Linux | one RDNA 3 / 3.5 / 4 GPU (gfx11 / gfx12): a Radeon RX 7000 / 9000 or PRO card of 8 GB or more, or a Ryzen AI Max APU (Strix / Gorgon Halo), whose memory is the RAM |
| CPU | AVX2; an AVX1-only CPU (a Xeon E5 v2) runs the lane's AVX1 rows, the same bits |
| AMD on Windows, Mac; several AMD GPUs; older AMD GPUs | not yet: the setup says so in one line and stops |

On AMD the engine is the same program built with ROCm (HIP), as the other models' AMD engines are. Run on an RX 9070 XT
(gfx1201, 16 GB: Maya-S at 32K read a 2K prompt at ~1800 tok/s and wrote 37.5 tok/s, CHANGELOG 1.2.8) and, upstream,
on a Gorgon Halo (Radeon 8065S, gfx1151, Ubuntu, ROCm 7.14); Radeon RX 7000 cards build the same engine but
have not been run here yet. On an APU the GPU's share is the PC's memory less max(8 GB, 10%) for the system
(and no more than Linux lets the GPU take: `ttm.pages_limit`, see [AMD_SAGUARO.md](AMD_SAGUARO.md)).

## 3. Setting it up

```
./saguaro.sh --setup --model ling-3.2-air-maya-s
./saguaro.sh --setup --backend hip --model ling-3.2-air-maya-s     # an AMD GPU
```

| Size | Setup id | File |
| --- | --- | --- |
| Ling-3.2-air · Maya-S | `ling-3.2-air-maya-s` | `Ling-3.2-air-Maya-S-IQ2_XXS.gguf`, 36.9 GB |
| Ling-3.2-air · Maya-M | `ling-3.2-air-maya-m` | `Ling-3.2-air-Maya-M-IQ2_S.gguf`, 46.0 GB |
| Ling-3.2-air · Maya-L | `ling-3.2-air-maya-l` | `Ling-3.2-air-Maya-L-IQ3_S-00001-of-00002.gguf` and `-00002-of-00002`, 59.2 GB |

The file is pinned in `tools/ling/download.json` by size and sha256, and checked after the download and when a copy
is already in the folder (`--model-dir <folder>` names a folder that has it).

Any other GGUF of the model (one file, or a split set by its first shard):

```
./saguaro.sh --setup --model ling-3.2-air --model-dir <folder with the .gguf>
```

A quant size gets its own config (`saguaro-ling-3.2-air-maya-s.json`), a file of your own `saguaro-ling-3.2-air.json`
(configs from before 1.2.2, `maya-ling-*.json`, are still found).
Running the setup again keeps what you set by hand in the config (engine flags such as `--cpu-threads` or
`--reserve-gb`, the port, the API key, your variables) and leaves a `.bak` of the config before.

## 4. What the setup chooses, and what the engine measures

Nothing here is a fixed number for one machine: the setup reads the PC, and the engine measures on it.

- **The size**: the one you name; with none named, the largest downloadable size whose file and cache fit this PC's
  VRAM and RAM without reading experts from the SSD.
- **The context**: recommended from the cards' VRAM; the menu runs from 8,192 to 1,048,576. The model was
  trained for 262,144; past it the conversation rides the engine's elastic YaRN (`SAGUARO_LING_YARN_ELASTIC`,
  on by default), and the setup says plainly that the answer there is extrapolation - the same words ERNIE's
  setup says past its trained reach. The cache is small for this model: 8,064 bytes a token in FP16, 4,704 in
  8-bit rows - and it is elastic (`SAGUARO_LING_ELASTIC_KV`, on by default where the card has VMM): a 1M
  ceiling costs a fresh chat only 4,096 positions' rows at the load, deeper rows arrive as a conversation
  writes them and the expert pool gives way as they do. The HIP engine grows on ROCm's own virtual memory
  since 1.2.9 where its build has `hipMemCreate` / `hipMemMap` (the same whole-2 MiB granules the RX 9070 XT
  took for the other engines), so the same words hold on an RDNA 3 / 3.5 / 4 GPU; only an APU - or a ROCm
  without the API, said once at the load - keeps the static caches, where the ceiling's cache stands in VRAM
  from the start.
- **The fit**: one planner (`tools/ling_fit.py`) for the setup and the Models page: what goes into VRAM on each
  GPU, what is computed from RAM, what is read from the SSD. "Runs slowly" and "does not fit" are said before
  anything is downloaded; `--force-fit` goes on anyway.
- **Several GPUs**: the layers are split across them, the cards ordered by the engine (a card driving a display
  last). Tensor parallel is not there yet.
- **Expert placement**: at its first start the engine measures how to split the experts between GPU, CPU and SSD on
  this PC and keeps the result in its calibration file, beside the model (`saguaro-ling/ling-calibration.txt`).
  `./saguaro.sh --calibrate` clears it, and the next start measures again.
- **Drafting**: `--drafting auto` by default. Where the file has the model's draft block, the engine measures once
  whether drafting makes answers faster on this PC and keeps the faster. `--drafting off` turns it off;
  `--drafting on` turns it on without measuring. A file without the draft block runs without it. The Models page
  offers On and Off (they write `--drafting on` / `--drafting off`); a setup's `auto` shows there as On and stays
  `auto` until one of them is picked.
- **The cache format**: FP16 rows by default. `--kv q8` in the config's arguments halves the cache (8-bit rows); the
  engine has no measured choice between the two yet.
- **Several conversations at once**: `--parallel N` (the setup's flag, kept in the config; the Models page's
  "Answers at once"). Each conversation gets its own span of the elastic context cache - its MLA rows, its drafter
  cache, its recurrent state and its CUDA graphs - on one GPU; the reads go in piece by piece between the other
  conversations' steps, so a long prompt no longer holds every answer. The engine has no fixed conversation count
  of its own - the card's memory is the limit - and `tools/ling_fit.py`'s `max_parallel` is the number the card
  backs at the chosen context beside the expert pool: 24 GB class takes 16 conversations at 32K
  and 3-4 at the full 262K (q8 buys one more), an 8 GB class card usually one. The setup and the menu offer up to
  32, as the command line does, and refuse a number the card does not back. The engine says its line and
  refuses at its start where the elastic cache is off (`SAGUARO_LING_ELASTIC_KV=0`), with `--tp` or over a layer
  split; `SAGUARO_LING_READ_PIECE` (tokens, 4096) sets how often the reads hand the card around.

## 5. Defaults, template, thinking, tools

- **Sampling**: the model's own `generation_config.json` - temperature 1.0, top-p 0.95, top-k 20; no min-p and no
  penalties. Written into the config at every setup; a value you change on the Settings page is followed.
- **Chat template**: inclusionAI's `chat_template.jinja`, the official text (`tools/ling/chat_template.jinja` adds a
  licence line above it). A `chat_template.jinja` you put in the model's folder is used instead.
- **Thinking**: the template has one switch, on by default. It offers Off and High; Off is really off (the
  template's "detailed thinking off").
- **Tool calls**: in the template's own format (`<tools>` signatures in the system turn, `<tool_call>` blocks in
  the answer), read back by the server into the API's tool-call form.
- **Loop guard**: on by default, as for every model (`"loop_guard": false` in the config turns it off).

## 6. Pictures

Pictures work: the setup downloads the model's vision file (`Ling-3.2-air-mmproj-BF16.gguf`, 0.9 GB, from Hugging Face,
pinned by size and sha256) beside the model and turns pictures on. An `mmproj` GGUF of Ling-3.2-air already
beside the model is used as it is. No VRAM is kept for it: the engine borrows room only while a picture is read.
`--no-vision` leaves pictures off (nothing is downloaded).

## 7. Restore points on disk

On by default: the setup writes `--restore-dir <model folder>/saguaro-ling/restore-points` into the config's
arguments, and a serve run with no `--restore-dir` keeps its points in that same folder beside the model file
(`--restore-dir ""` puts them back in memory only; `--restore-dir-max-mb` caps the folder's real use - default four
snapshots at `--ctx` (at least 2048), `auto` lets the disk decide, 0 writes none - always under the disk's free space
less 16 GB (`SAGUARO_SESSION_KEEP_FREE_GB`); room is made before each write, the oldest files first). The files hold the conversation's tokens in plain form.

## 8. Not there yet

- `--parallel` answers several conversations at once, but on ONE GPU only (the layer split and `--tp` are refused
  with it), and its steps are interleaved one conversation at a time rather than decoded in one batched kernel a
  round, as maya-ds4 batches; conversations share the card's expert pool, so more of them means fewer resident
  experts and slower tokens for every one.
- Past the trained 262,144: on offer since 1.2.8 on the elastic YaRN and the elastic K/V, but no conversation
  that long has run on a card yet - the answers there are extrapolation, and a card run is owed (the menu and
  the Models page stop the dashboard's slider at the trained reach until one has).
- No tensor parallel.
- AMD on Windows, Mac, and several AMD GPUs at once.
- Windows: one node's CPU pinning only (a PC with several NUMA nodes runs as one); `--image` on the engine's own
  command line takes PPM files only (the server's pictures are not affected).
- The same answer on one GPU and on several holds with `--repeatable` only; a normal run can differ in the last
  digits between layouts.

## 9. Benchmark

`./saguaro.sh --bench` knows the model: it reads the config the setup wrote and prints one line with the prompt read
and the answer speed for this PC.
