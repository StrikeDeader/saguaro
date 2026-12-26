# How fast is it?

Back to the [README](../README.md).

[Measured on Saguaro](#measured-on-saguaro) is our own machines, plus the community reports on Saguaro releases (the
rows that say so are users'). Share yours: `--bench`, then `--report`, in a
[GitHub issue](https://github.com/ksanislo/saguaro/issues).

## Measured on Saguaro

Our own machines on Saguaro 1.2.1 (2026-11-25) unless the row names another version (the v1.3.2-rc1 rows are 2026-12-05; the rows that say so are users'), with `./saguaro.sh --bench`: decode = three greedy 256-token answers, the median
(range); prefill = a 2K / 8K-token prompt.  `--bench` now measures the several-at-once figures too (the
several-chats table's method): for 1, 2 and 4 answers - as many as the config's places allow (`parallel`,
the engine's batch slots) - it sends that many different 2K prompts together and prints the total tok/s and
each answer's own, prompt reading and queueing included; `--bench-parallel off` skips that section of
saguaro-bench.txt.

For scripts, `--bench` also writes `saguaro-bench.json` beside the text file (schema 1): the full path of the
config it ran, the build, the medians, and every measured request as a turn record - the same fields as the
server's `GET /metrics/turns` ([USING.md, Per-turn records](USING.md#per-turn-records)), with `label` naming the
measurement (`decode 1`, `prompt 8K #2`, `parallel 4 #3`). Read figures from there, not from the text file or
the engine log's lines, whose wording changes between releases.

| Machine | Model | Decode (writing the answer) | Prefill (2K / 8K prompt) |
| --- | --- | ---: | ---: |
| **4x Tesla T4 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2660 v2, 251 GB RAM | Qwen3.8-Flash-Next UD-Q4_K_XL, 1M context, MTP | **45.4 tokens/s** (44.5-45.7) | 649 / 953 tokens/s |
| same | Qwen3.8-Flash-Next Q8_0, 1M context, MTP | 26.4 tokens/s (26.4-29.8) | 418 / 632 tokens/s |
| same | GLM-5.3-Flash Maya-L IQ3_S, 1M context, MTP | 17.3 tokens/s (16.4-17.8) | 145 / 364 tokens/s |
| same (v1.2.5-dev e4bd70e19, clocks locked) | DeepSeek-V4.1-Flash-1017 GSQ-RCO IQ2_XS, 1M context, DSpark | 21.1 tokens/s (17.9-21.6) | 171 / 382 tokens/s |
| same (v1.2.5-dev e4bd70e19, clocks locked) | MiniMax-M3.1-Flash Maya-S, 262K context | 7.7 tokens/s (6.8-8.0) | 179 / 191 tokens/s |
| **2x Tesla T4 16 GB** (of the same machine) | Inkling 2 Mini UD-Q4_K_XL, tensor parallel 2, 128K context, no drafting | **72.3 tokens/s** (72.1-72.5) | 976 / 1456 tokens/s |
| **2x Tesla T4 16 GB** (one socket pair of the same machine; v1.2.5-dev e4bd70e19, clocks locked) | Qwen3.8-Flash-Next UD-Q4_K_XL, 1M context, MTP, layer split, the other experts from RAM | 25.6 tokens/s (25.4-27.1) | 459 / 721 tokens/s |
| **1x Tesla T4 16 GB** (of the same machine; v1.2.5-dev e4bd70e19, clocks locked) | Qwen3.8-Flash-Next UD-Q4_K_XL, 1M context, MTP, the other experts from RAM | 20.6 tokens/s (20.4-20.6, two runs) | 278 / 725 tokens/s |
| **2x Tesla T4 16 GB**, ECC on, Xeon Gold 6152, 252 GB RAM (a Reddit user's report, Saguaro 1.2.0) | Qwen3.8-Flash-Next CYBER-FROST-3.8 Q5_K_M, 256K context, MTP | 32.0 tokens/s (26.1-35.4) | 446 / 633 tokens/s |
| **2x Tesla P40 24 GB** (125 W cap), 2x Xeon E5-2697 v2, 256 GB RAM, Saguaro 1.2.7 ([#1](https://github.com/ksanislo/saguaro/issues/1)) | Qwen3.8-Flash-Next Q4_K_M (bartowski), 256K context, MTP, layer split 24/24 | **30.8 tokens/s** (28.7-31.8) | 244 / 302 tokens/s |
| **2x Tesla T4 16 GB**, 2x Xeon Gold 6152, 252 GB RAM, Saguaro 1.2.12 ([#2](https://github.com/ksanislo/saguaro/issues/2)) | Qwen4-35B-A3B UD-Q4_K_XL, 1M context, MTP drafting (74 % accepted), layer split 21/20, every expert in VRAM | **77.1 tokens/s** (73.0-80.4) | 1008 / 848 tokens/s |
| **2x Tesla T4 16 GB**, 2x Xeon Gold 6152, 252 GB RAM, Saguaro 1.3.1 ([#6](https://github.com/ksanislo/saguaro/issues/6)) | Qwen4-35B-A3B UD-Q4_K_XL, 1M context, MTP drafting (90 % accepted), every expert in VRAM | **97.9 tokens/s** (90.9-106.6) | 1020 / 1423 tokens/s; 1 / 2 / 4 at once 57.2 / 58.9 / 68.7 total |
| **2x Tesla P40 24 GB** (125 W cap), 2x Xeon E5-2697 v2, 200 GB RAM, Saguaro 1.3.1 ([#4](https://github.com/ksanislo/saguaro/issues/4)) | Qwen4-35B-A3B Q8_0, 1M context, MTP drafting (90 % accepted), layer split 22, every expert in VRAM, 8 at once | **55.0 tokens/s** (50.3-58.3) | 656 / 708 tokens/s (`--prefill-pipe 500`: 738 / 984); 8 at once 52.5 total; a 548K prompt read at 637 tokens/s |
| **2x Tesla P40 24 GB** (driver 580.95.05; GPU0 on PCIe 3.0 x8, GPU1 on x16, no P2P), 2x Xeon E5-2697 v2 (AVX only), 200 GB RAM in an LXC container, models on a PCIe 4.0 NVMe at 3.0, Saguaro 1.3.4 (372b3e413 + the one-line [#7](https://github.com/ksanislo/saguaro/issues/7) fix) - a community report ([#10](https://github.com/ksanislo/saguaro/issues/10), Bg983HjPD992) | GLM-5.3-Flash Maya-S24, 131072 context, MTP drafting (88 % accepted), both cards | **19.5 tokens/s** (19.1-22.1) | 123 / 179 tokens/s; the #8 workaround (`SAGUARO_GLM_ELASTIC_KV_GB=1.5`, `--vram-reserve-mib 2560`) costs nothing measurable (19.3; 121 / 179); eight 35-37K-token code reviews read ~180 tokens/s and wrote 13-16 |
| same machine, Saguaro 1.3.4 - a community report ([#11](https://github.com/ksanislo/saguaro/issues/11), Bg983HjPD992) | GLM-5.3-Flash Maya-L, 131072 context, MTP drafting (88 % accepted), both cards | **12.2 tokens/s** (11.7-13.0) | 97 / 155 tokens/s (with the #8 workaround: 11.9; 96 / 157); eight 35-37K-token code reviews read ~160-170 and wrote 10-11 |
| same machine, the layer split over both cards (layers 0-22 on GPU0, 23-42 on GPU1, `--prefill-chunk 8192`; 5,422 experts in VRAM against ~600 on one card; Saguaro 1.3.4 - a community report: [#9](https://github.com/ksanislo/saguaro/issues/9), Bg983HjPD992) | ERNIE-5.5-Flash Maya-M, 131072 context, the bench line's DSpark (33 % of drafts accepted on one card, 81 % on the split), --tp 1 | **12.9 tokens/s** | unchanged by the split: 67 tokens/s on a 35K prompt (GPU1 alone at chunk 8192: 67); decode 12-17 % over GPU0 alone (11.5 on `--bench`; ~9.3 in the reviews) and no faster than GPU1 alone (x16); `--bench`'s own prompt figures read low on the split (9 / 8, "prompt reuse seen" - [ERNIE55.md](ERNIE55.md)) |
| **Tesla P40 24 GB** (GPU0 - the x8 card of the machine above; Saguaro 1.3.4 - a community report: [#12](https://github.com/ksanislo/saguaro/issues/12), Bg983HjPD992) | ERNIE-5.5-Flash Maya-M, 131072 context, the bench line's DSpark (33 % of drafts accepted), one GPU, --tp 1 | **11.5 tokens/s** (11.2-11.8) | 76 / 63 tokens/s; a 94K-token document read at 56.7 (chunk 8192, ~28 minutes, no error); the per-card / per-chunk read table is on [ERNIE55.md](ERNIE55.md) |
| **Apple M2 Max**, 32 GB unified memory, Saguaro 1.3.2-rc4 (engine identical to 1.3.2) | Qwen4-35B-A3B UD-IQ3_XXS, 256K context, MTP drafting (89 % accepted), one engine `saguaro-qfn` (Metal) | **62.0 tokens/s** (58.2-63.7) | 619 / 635 tokens/s; 1 at once 35.6 total |
| same | Qwen3.8-Flash-Next Q8_0 (unsloth), 256K context, MTP | **18.1 tokens/s** (17.5-18.3) | 189 / 339 tokens/s |
| **RX 9070 XT 16 GB** (gfx1201, PCIe 5.0), Ryzen 7 9800X3D, 96 GB RAM | Qwen3.8-Flash-Next Q8_0, 256K context, MTP | 15.0 tokens/s (12.7-16.5) | 113 / 418 tokens/s |
| same (v1.2.5-dev 33d8e74f5) | DeepSeek-V4.1-Flash-1017 GSQ-RCO IQ2_XS, 64K context, --ssd-cache auto | 14.6 tokens/s (14.2-14.9) | 252 / 729 tokens/s |
| same (v1.2.5-dev 33d8e74f5) | MiniMax-M3.1-Flash Maya-S, 16K context | 5.0 tokens/s (4.6-6.2) | 123 / 113 tokens/s |
| same | Inkling 2 Mini, the one-T4 quant (every expert in VRAM), 32K context | **75.7 tokens/s** (75.3-78.2) | 1181 / 1129 tokens/s |
| same | Hy4-Flash Maya-S IQ2_S (Saguaro 1.2.5), one GPU, the engine's own card split | 17.3 tokens/s | 445 tokens/s reading a 20K and a 78K-token prompt |
| **RX 9070 XT 16 GB** (gfx1201), Ryzen 7 9800X3D, 92 GB RAM, Saguaro v1.3.2-rc1 | Qwen4-35B-A3B UD-Q4_K_XL, 1M context, int8 K/V, MTP drafting (Lamina, 89 % accepted), one GPU | **108.6 tokens/s** (105.8-122.4) | 2273 / 4438 tokens/s; 1 / 2 at once 75.3 / 78.0 total |
| **Tesla P40 24 GB** (Pascal), Ryzen 5 3600, 31 GB RAM, Saguaro v1.3.2-rc1 | Qwen4-35B-A3B UD-Q4_K_XL, 1M context, int8 K/V, MTP drafting (Lamina, 88 % accepted), one GPU | **70.0 tokens/s** (63.4-75.8) | 857 / 990 tokens/s; 1 at once 42.8 |
| **Tesla P40 24 GB** (Pascal, PCIe 3.0), 32 GB RAM | Qwen3.8-Flash-Next GSQ-RCO IQ3_S, 256K context, MTP | 17.8 tokens/s (14.1-20.4) | 228 / 411 tokens/s |
| **Apple M2 Max, 32 GB unified memory** (Metal), Saguaro 1.2.4 | Qwen3.8-Flash-Next GSQ-RCO IQ3_S, 256K context, no drafting | 10.5 tokens/s (9.5-10.9) | 162 / 169 tokens/s |

Muse Glimmer 1.5 30B and NemoChonk Nano have no `--bench` rows yet: their measured speeds are on [SPEEDS.md](SPEEDS.md).

Several chats at once on the 4x Tesla T4 machine: total tokens/s while 1, 2 and 4 chats each write about 400 tokens on a similar
question (our own measurement, prompt reading and queueing included, so one chat reads lower than `--bench`):

| Model | 1 chat | 2 chats | 4 chats |
| --- | ---: | ---: | ---: |
| Qwen3.8-Flash-Next UD-Q4_K_XL | 37.3 | 61.1 | **95.0** |
| Qwen3.8-Flash-Next Q8_0 | 28.3 | 43.5 | 72.0 |
| GLM-5.3-Flash Maya-L IQ3_S | 15.4 | 20.6 | 29.9 |

A token is about ¾ of a word. The speed holds as a conversation grows, and the first answers after a start are
the slowest while the caches fill with what you use.
