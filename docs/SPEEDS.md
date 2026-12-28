# Speeds

What you can expect by cards, RAM and model. Each cell is **writing / reading** in tokens per second: writing an answer, then
reading a prompt. Context size is not listed because elastic memory keeps it from changing the speed.

| Machine | Qwen3.8-Flash-Next | Qwen4-35B-A3B | GLM-5.3-Flash | DeepSeek-V4.1-Flash | MiniMax-M3.1-Flash | Hy4-Flash | Ling-3.2-air | Inkling 2 Mini | Muse Glimmer 1.5 30B | NemoChonk Nano |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **4x Tesla T4** 16 GB<br><sub>256 GB RAM</sub> | **45.4** / 953<br><sub>UD-Q4_K_XL</sub><br>**26.4** / 632<br><sub>Q8_0</sub> |  | **17.3** / 364<br><sub>Maya-L IQ3_S</sub> | **21.1** / 382<br><sub>GSQ-RCO IQ2_XS</sub> | **7.7** / 191<br><sub>Maya-S</sub> | **~32** / ~590<br><sub>Maya-S IQ2_S</sub> | **32.0**<br><sub>Maya-S, 131072 ctx, drafting on: 25.2 with it off</sub> | | **~42** / ~1150<br><sub>INT4 Q4_K, 1.4.1</sub> | **~40** / ~940<br><sub>MXFP4, 1.4.1</sub> |
| **2x Tesla T4** 16 GB<br><sub>256 GB RAM</sub> | **25.6** / 721<br><sub>UD-Q4_K_XL</sub> | **86-94** / 1535-1635<br><sub>UD-Q4_K_XL, MTP drafting, every expert in VRAM: decode on fresh v1.3.9 and 1.3.10-rc5 setups ([#18](https://github.com/ksanislo/saguaro/issues/18)); the read is a 12K prompt, not 8K, v1.3.10 ([#27](https://github.com/ksanislo/saguaro/issues/27))</sub> | | | | | | **72.3** / 1456<br><sub>UD-Q4_K_XL, tensor parallel</sub> | | |
| **1x Tesla T4** 16 GB<br><sub>256 GB RAM</sub> | **20.6** / 725<br><sub>UD-Q4_K_XL</sub> |  | | | | | | **~40** / ~840<br><sub>UD-Q4_K_XL</sub> | | |
| **RX 9070 XT** 16 GB<br><sub>96 GB RAM</sub> | **~40** / 524<br><sub>UD-Q4_K_XL</sub><br>**15.0** / 418<br><sub>Q8_0</sub> | **113.0**<br><sub>UD-Q4_K_XL, beta engine, one conversation, ~900-token answers: 105.0 with the built-in older MTP, 113.0 and 109.6 with Unsloth's Dec 7 MTP</sub><br>**108.6** / 4438<br><sub>UD-Q4_K_XL, drafting (built-in MTP), v1.3.2-rc1</sub> |  | **14.6** / 729<br><sub>GSQ-RCO IQ2_XS</sub> | **5.0** / 113<br><sub>Maya-S</sub> | **19.3** / 377<br><sub>Maya-S IQ2_S</sub> | **37.5** / 1806<br><sub>Maya-S, 32K ctx; the read is a 2K prompt</sub> | **~71** / ~1670<br><sub>UD-Q4_K_XL</sub> | **~40** / ~1200<br><sub>INT4 Q4_K, 1.4.1</sub> | |
| **Tesla P40** 24 GB<br><sub>32 GB RAM - the Qwen4 cell is a 256 GB box's run (note below)</sub> | **17.8** / 411<br><sub>GSQ-RCO IQ3_S</sub> | **84.0** / 917<br><sub>UD-Q4_K_XL, MTP drafting, one card, measured on v1.3.9 with the expert-group kernel on (the v1.3.10 P40 default) ([#16](https://github.com/ksanislo/saguaro/issues/16), StrikeDeader); 8.7K read (35.5K: 935)</sub> | | | | | | | **~27** / 305<br><sub>INT4 Q4_K, 1.4.1</sub> | **0.6**<br><sub>UD-IQ2_XXS, part of the experts in RAM, 1.4.1</sub> |
| **2x Tesla P40** 24 GB<br><sub>256 GB RAM</sub> | **30.8** / 302<br><sub>Q4_K_M</sub><br>**18.1** / 339<br><sub>Q8_0</sub> | **87.0** / 1409<br><sub>UD-Q4_K_XL, MTP drafting, both cards, measured on v1.3.9 with the expert-group kernel on (the v1.3.10 P40 default) ([#16](https://github.com/ksanislo/saguaro/issues/16), StrikeDeader); 8.7K read (35.5K: 1530)</sub><br>**87.0** / 1395<br><sub>UD-Q6_K, the same setup (35.5K: 1524)</sub><br>**79.2** / 1349<br><sub>Q8_0, the same setup (35.5K: 1512)</sub> | | | | | | | | |
| **2x Tesla P40** 24 GB<br><sub>200 GB RAM (an LXC container)</sub> | | | **19.5** / 179<br><sub>Maya-S24, 128K, MTP (88 % accepted), v1.3.4, both cards ([#10](https://github.com/ksanislo/saguaro/issues/10), Bg983HjPD992); 123 at 2K</sub><br>**12.2** / 155<br><sub>Maya-L, 128K, MTP (88 % accepted), v1.3.4, both cards ([#11](https://github.com/ksanislo/saguaro/issues/11), Bg983HjPD992); 97 at 2K</sub> | | | | | | | |
| **Apple M2 Max**<br><sub>32 GB unified memory</sub> | **10.5** / 169<br><sub>GSQ-RCO IQ3_S</sub> | **62.0** / 635<br><sub>UD-IQ3_XXS, 256K, v1.3.2</sub><br>**17.2** / 317<br><sub>UD-Q4_K_XL, experts streamed from the SSD (14.4 GB arena), drafting with the Dec 7 MTP (86 % accepted), v1.3.4-rc2</sub> | | | | | | **35.9** / 442<br><sub>UD-Q4_K_XL, 64K, drafting</sub> | **19** / 109-112<br><sub>INT4 Q4_K, prose; code 44; 500-660-token prompts</sub> | |

<sub>Writing: the median of three greedy 256-token answers (`./saguaro.sh --bench`). Reading: an 8K-token prompt.
Figures with ~ come from the model's own page, measured the same way. An empty cell means we have not measured that
pairing yet, not that it cannot run. With fewer cards than the model's weights need, the rest of its experts run from
RAM: that is why one or two T4s write slower than four. T4 figures are taken with the GPU clocks locked, as the
serving setup runs them. Ling-3.2-air's two cells are its own first runs: the RX 9070 XT one read a 2K prompt (not 8K)
at the 32K context its setup offered; the T4 one is Maya-S at 131072 with drafting on - `--drafting auto` (the default
again in 1.2.8) measured 25.2 with drafting off on the same cards and keeps it on. Qwen4-35B-A3B's cells fill in as each
machine's run is made, the quant, version and drafting in the cell's sub line; the RX 9070 XT's
older entry is a v1.3.2-rc1 `--bench` run (one engine, `saguaro-qfn`, for both Qwen models), the RX 9070 XT's newer
entry a beta-engine run of ~900-token answers (one conversation, no 8K read), and the Mac's streamed entry a
v1.3.4-rc2 `--bench` run. The 2x T4 cell's writing is a decode repro on fresh v1.3.9 and 1.3.10-rc5 setups
([#18](https://github.com/ksanislo/saguaro/issues/18)), not the three-answer `--bench` median, and its reading a 12K
prompt (not 8K) on v1.3.10 ([#27](https://github.com/ksanislo/saguaro/issues/27)). The two P40 cells' Qwen4 figures are
community runs on StrikeDeader's box (2x P40 at a 170 W cap, 2x E5-2697 v2, 256 GB DDR3, ECC off; the one-card figure
runs on a single P40 of that box, the other switched off, the rest of the experts from RAM), measured on v1.3.9 with the
expert-group kernel on: the writing one code chat (not the three-answer median), the reading an 8.7K prompt (not 8K; the
35.5K figures are in [#16](https://github.com/ksanislo/saguaro/issues/16)). The Dec 7 MTP is the updated MTP draft layer
(blk.40) in unsloth's 2026-12-07 re-upload of
the GGUF; the built-in older MTP is the draft layer of the previous release's files. The Mac's Inkling cell, its
resident Qwen4 cell and the cells with ~ come from [METAL.md](METAL.md) and the model pages, not from a BENCHMARKS.md
row. The cells with a GitHub issue link are community runs: the reporter's machine and version, as the row and the
cell say (the 200 GB 2x P40 row: GPU0 on PCIe 3.0 x8, GPU1 on x16, no P2P between them, an AVX-only Xeon pair,
200 GB of RAM in an LXC container). Muse Glimmer and NemoChonk Nano: single runs on the versions leading to 1.4.1, not the
`--bench` median. Writing is a 200-token answer at the default sampling (the Mac: greedy); Glimmer's reading is an 8K
prompt, NemoChonk's one of up to 22K tokens.</sub>

**Intel Arc B580 12 GB** (upstream Project Maya's own measurement, v1.1.90's Arc preview: Inkling 2 Mini Maya-L,
32K context, FP8 KV, oneMKL installed): **34.2** writing / **1043** reading tokens/s (1119 at 2K). No Saguaro machine
row yet: until the engine has kernels for these cards, the setup refuses `--backend intel` in one plain line before building
anything; the preview and its limits are in [INTEL_ARC.md](INTEL_ARC.md).

## Several conversations at once

On the 4x Tesla T4, Qwen3.8-Flash-Next UD-Q4_K_XL writes **37.3** tokens/s for one conversation, **61.1** for two and
**95.0** for four, counted together, with prompt reading and queueing included.

On the Apple M2 Max with 32 GB, Qwen4-35B-A3B UD-Q4_K_XL with its experts streamed from the SSD writes **25.0** tokens/s
for one conversation and **27.6** for two, counted together, with prompt reading included (medians, 2K-token
prompts, 256-token answers, fresh starts, 1.4.0 before release; 1.3.13 in the same test: 24.6 and 28.1).

Muse Glimmer (INT4 Q4_K) and NemoChonk Nano (MXFP4), counted together, 200-token answers at the default sampling, single
runs on the versions leading to 1.4.1:

| | 1 chat | 2 chats | 4 chats |
| :-- | --: | --: | --: |
| Muse Glimmer, 4x Tesla T4 | 42 | 73 | 80 |
| Muse Glimmer, RX 9070 XT | 40 | 76 | 78 |
| Muse Glimmer, Tesla P40 | 27 | 40 | 54 |
| NemoChonk Nano, 4x Tesla T4 | 40 | 54 | 65 |

Muse Glimmer on the Apple M2 Max with 32 GB (INT4 Q4_K and its drafter, 256K, one conversation): code **44** and prose
**19** tokens/s on 500-660-token prompts, **54** on one short code answer, prompts read at **109-112** tokens/s
(2026-12-26). It used about 19 GiB of a 32 GB Mac's memory, also with the 256K chat full.
[Its page](models/glimmer.md).

## More

- Every measured row, with its range, prompt sizes and settings: [BENCHMARKS.md](BENCHMARKS.md).
- Your own machine: `./saguaro.sh --bench`, then `./saguaro.sh --report`, and share it in a
  [GitHub issue](https://github.com/ksanislo/saguaro/issues).
