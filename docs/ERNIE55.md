# ERNIE-5.5-Flash on saguaro-ds4

**[ERNIE-5.5-Flash-Preview](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview)** (Baidu, Apache 2.0
([LICENSE.ernie55](../LICENSE.ernie55)); ~300 B parameters, 512 routed experts a layer, 10 picked a token) runs on
the DeepSeek engine, `saguaro-ds4` (upstream PR #1360), from [peasantsmith's Maya GGUF
quants](https://huggingface.co/peasantsmith/ERNIE-5.5-Flash-Preview-Maya-GGUF): `./setup.sh --model
ERNIE-5.5-Flash` asks which of its three sizes to get (Maya-XS IQ1_S 65 GB, Maya-S IQ2_XXS 81 GB, Maya-M IQ3_S
127 GB of VRAM + RAM; `--model-dir <folder of the shards>` takes files you already have) and writes the run config
`saguaro-ernie55.json`.  Sections 1 and 2 are what that does, which you can also do by hand.

## 1. The pack

The setup runs this itself; by hand:

```
python tools/ds4/pack_ernie55.py --model <folder of the GGUF shards>
```

writes `<model>/maya-ds4/`: `ds4.txt` (`arch ernie55` and the model's dimensions), `tensors.txt` (where each tensor is
in the shards, read in place - nothing is converted), `ernie55.bin` (the mHC mixes transposed, a few KB) and
`tokenizer/` (the vocabulary with the `ernie5` pre-tokenizer, `tools/strata_tokenizer.py`, and
`tools/ds4/ernie55_chat_template.jinja`, by which the server knows the model).

## 2. Running it

What the setup writes as `saguaro-ernie55.json` (and `run-saguaro-ernie55.sh`), in short:

```json
{"exe": "<repo>/build/saguaro-ds4",
 "args": ["--pack", "<model>/maya-ds4", "--max-context", "131072", "--tp", "1", "--prefill-chunk", "2048"],
 "gpu": [0],
 "tokenizer": "<model>/maya-ds4/tokenizer", "model_name": "ernie-5.5-flash-preview",
 "sampling": {"temperature": 1.0, "top_p": 0.95}}
```

`python -m serve.server --config saguaro-ernie55.json`. The sampling is the model card's (Baidu's
`generation_config.json`): without it the server samples with top_p 1.0, and the long tail sends answers off course.
The OpenAI and Anthropic endpoints, thinking on and off (`reasoning_effort` low / medium / high, or none; rendered by
Baidu's own encoder, `serve/ernie55_encoding.py`) and tool calls work as for the other models. An answer ends at
`<|ernie:im_end|>` or `<|ERNIE_MASK|>` (the card's two end tokens). One GPU a layer, not one card in all: `--tp`
stays 1 (no tensor parallel; the engine turns a `--tp` above 1 down at the preflight), and the config's `"gpu"` list
may name several cards, the layers splitting over them - that works and is intended (the 2x Tesla P40 split in §6:
the reads unchanged, decode 12-17% over the x8 card alone from the ~9x experts in VRAM, 5,422 against ~600 on one
card).  Text only, one request at a time; the DSpark drafter, `--threads` and tensor
parallel are off for this model.  The prompt-lookup (suffix) drafter is not: it runs by default (`--suffix-draft N`,
3; `0` turns it off) - it proposes the tokens that followed an earlier repeat of the context, with no draft blocks
of its own - so the bench line's drafts (the 33% / 81% of them accepted in §6's reports) are its own, not
DSpark's (issue #9: the bench line mislabelled them DSpark, and this page said ERNIE drafts nothing; both corrected
in 1.3.10).

- **Contexts up to 1M on elastic caches**: the caches cost what a conversation writes, not what `--max-context`
  says (§4, `SAGUARO_DS4_ELASTIC_CONV`): a pool a card (`SAGUARO_DS4_ELASTIC_BUDGET_MB`, 256 by default) backs a conversation's
  rows as it grows and the conversation takes expert slots past it (`SAGUARO_DS4_ELASTIC_TAKE`), giving them back when it
  ends - a `--max-context 1048576` start holds the same VRAM as a 32K one. Upstream measured everything at 128K
  (§5, §6); past the model's trained reach (its `ds4.txt`, shown by the Models page) the compressed layers
  extrapolate on the pack's YaRN and the six plain-RoPE MLA layers extrapolate too - unmeasured quality.
- **128K on a 12 GB card**: the head is held as Q8_0 (`SAGUARO_DS4_ERNIE_HEAD_Q8=0`: BF16), which leaves the chunked
  prompt path its buffers beside a 128K conversation's caches (~1.1 GB).
- **The elastic rule is a card test**: `python3 tools/mem_vs_ctx.py saguaro-ernie55.json --contexts 32768,1048576`
  starts the same model at both ceilings and holds when RSS, pinned RAM and GPU used differ by less than
  max(2%, 256 MiB) and the engine's "a shared pool of Y MB" line says the same Y at both - context not in use
  costs nothing, measured, not promised (P124n; the manager's card run).
- **Conversations kept** (`SAGUARO_DS4_SLOT_KEEP`, on by default;
  [SETTINGS.md](SETTINGS.md#deepseek-conversations-kept-an-agents-parent-and-workers-on-one-model)): a slot holds the
  MLA layers' latent caches and indexer keys beside V4.1's state, so an agent's short side requests (a title, a
  summary) no longer make its next turn read the whole prompt again (a 3091-token conversation taken back from RAM:
  18 new tokens read in 0.6 s instead of ~10 s).
- **Short prompts**: `SAGUARO_DS4_CHUNK_MIN=128` takes prompts from 128 tokens through the chunked path (below 512 they run in
  windows of 16 by default, ~33 tok/s here).

### An AMD card beside the NVIDIA one (Linux, opt-in)

`SAGUARO_DS4_ERNIE_RX` loads an expert executor built for the AMD GPU's own runtime (`libmaya_ds4_ernie_rx.so`, from
`src/ds4/ds4_ernie_rx.cu` with the engine's own expert kernels; `HIP_ARCH=gfx1031 tools/ds4/build_ernie_rx.sh <dir>`
with ROCm's `hipcc`). At load it takes the CPU lane's most-routed experts by the pack's profile into the card's
memory (`SAGUARO_DS4_ERNIE_RX_MIB`, 9216 by default; `SAGUARO_DS4_ERNIE_RX_DEVICE`, its HIP ordinal, 0), the layers whose gate and up
differ in type excepted; a decoded token's picks it holds are computed there, side by side with the CPU lane (its
calls on a thread of their own), and the sum added into the lane's. A failure on the card: its experts on the CPU lane
from then on. Prompts are not helped (the chunked path's). The run's environment needs the ROCm libraries
(`LD_LIBRARY_PATH`). Answers can be worded differently from the CPU lane alone (the card sums in another order).

## 3. What the engine does for it

The architecture beside DeepSeek-V4.1's, as `saguaro-ds4` runs it (`Geo::ernie`; `layer_ernie` for decode and verify
windows, `layer_chunk_ernie` for chunked prompts):

| | ERNIE-5.5-Flash | in the engine |
| --- | --- | --- |
| Dense weights | FP8 E4M3, an F32 scale every 128 x 128 block | read in place (`gg::kFmtF8`): matrix-vector products in F32, prompts' GEMMs over FP16 rows |
| Attention, 37 layers | V4.1's compressed attention (ratio 128) + a 128-token window, a sigmoid gate on the output, the value heads' mix (I + V U^T) | V4.1's kernels, with the compressor's absolute position bias and the gate / mix (`vha_mix`, `sigmoid_mul`) |
| Attention, 6 layers (7, 14, ..., 42) | DeepSeek-V2 MLA (64 heads, kv_lora 512, RoPE 64, plain RoPE), a sink, the gate and mix; the DSA indexer (64 heads x 128, top 2048 older rows, then the window) | `mla_*`, `ix_*` (the latent cache in FP16, the indexer's keys in FP16; the absorbed queries) |
| mHC | 4 streams, the block's own pre (not V4.1's lagged one), the RMS epsilon outside the root | `hc_mix_*` with a negative epsilon |
| FFN | layer 0 dense (14336 wide); then a latent MoE: two routers (sigmoid + sigmoid, bias, top 10, renormalised, a per-expert scale), fc1 4096 -> 2048, the experts in 2048, latent norm, fc2, + a shared expert; SiTU-GLU (beta 4, linear 25) | the routed experts through the low-bit kernels with `iq::kActSitu` (GPU and CPU lane); gate and up of different types (layers whose gate is IQ2_XXS, up IQ1_M) in two passes |
| Head | the mHC head mix, then the logits' multimax | `head_ernie` (the head as Q8_0) |

Prompts: chunks of up to `--prefill-chunk` tokens (a token's ten picks as two rows of five, so the V4.1 paths' eight
picks a row stay as they are); `SAGUARO_DS4_ERNIE_CHUNKS=0` reads them in windows of 16 instead. Decode does not wait for the
GPU at each layer's end (`SAGUARO_DS4_ERNIE_SYNC=1` does, as a check).

## 4. Context, caches and RoPE

What one position costs the caches, as the engine keeps them: every one of the 6 MLA
layers a latent row (kv_lora 512 + RoPE 64, FP16 = 1152 B) and the indexer's key
(64 x 128, FP16 = 256 B) - 1408 B a layer, **8448 B across the six for every position** -
plus each compressed layer's own FP4 source row every 128th position (a few tens of
bytes a position with the 37 sources together). A 1M conversation is ~8.9 GB of caches; `--max-context`
is only the ceiling, and the caches take the engine's elastic conversation pool
(`SAGUARO_DS4_ELASTIC_CONV`, the same as DeepSeek's): reservations of the conversation's length
in address space, VRAM-backed as it writes, expert slots taken for it when it outgrows
the pool and given back when the conversation ends. (E1 merged the ERNIE path with these
caches allocated whole at load, sized by `--max-context` - 8.9 GB of VRAM at 1M before
a word was read; 1.2.6 made them elastic like everything else, which is also what lets
the setup offer the big contexts at all.)

RoPE, as the code reads it from the pack's GGUF metadata (what `tools/ds4/pack_ernie55.py`
wrote there from the model's own `config.json`, read at `src/ds4/ds4_model.cu`):

| the GGUF says | the engine does with it |
| --- | --- |
| `rope_theta` | the 6 MLA layers and the DSA indexer: **plain RoPE, no YaRN** (`rope_freqs` with factor 1 - what vLLM's ERNIE runs, and `tools/ds4/ref_ernie55.py` checks against) |
| `compress_rope_theta` | the 37 compressed layers: DeepSeek-V4's `precompute_freqs_cis` - the YaRN ramp |
| `rope_scaling.factor`, `.beta_fast`, `.beta_slow`, `.original_max_position_embeddings` | the YaRN ramp's width: the model's own extension of its trained length (`rope_scaling.original_max_position_embeddings`) |

Both are computed from a 64-float frequency table at each position (the kernels take the
position as an argument; no table is sized by any context), so nothing in the engine
caps a position count - what caps it is what the model was trained for. The compressed
layers carry the config's own YaRN the way QFN's elastic YaRN does; the MLA layers and
the indexer run the model's plain RoPE, which upstream measured to 128K (the PR's
`--max-context 131072`, its needle checks at 16K and 128K). The packer copies the model's
own `max_position_embeddings` into `ds4.txt` (1.2.6), so the Models page shows the
trained reach and says plainly which offered sizes sit past it: past the trained reach
the YaRN-scaled layers extrapolate and the plain-RoPE MLA layers extrapolate harder -
unmeasured quality, the needle card test is the judge.

## 5. Checked against

`tools/ds4/ref_ernie55.py`, a PyTorch reference that reads the same GGUF (`--sim-kv` rounds its caches as the engine
does: the window in FP8, the compressed rows in FP4):

- layer 0 the same to 1e-4 (relative); the rest drift by the int8 rounding of the experts' activations (about 0.5% a
  layer), as on DeepSeek;
- the logits over a 31-token prompt: median KL 0.008-0.012, the same top token 84-90% of the time (windows and
  chunks, BF16 and Q8_0 head alike);
- a 3454-token prompt (past the indexer's 2176) with a code word in its first line: every path answers it, at 16K
  and at 128K;
- greedy answers with and without the AMD card, with and without the per-layer wait, BF16 and Q8_0 head: all on
  topic and well formed.

## 6. Measured

One RTX 5070 (12 GB), an RX 6700 (10 GB), an EPYC 7302 (16 cores) with 128 GB of RAM (4 channels), Linux:

| | before (windows of 16) | now, 128K context |
| --- | ---: | ---: |
| A 1178-token prompt | 31.6 tok/s | 347 tok/s (16K context) |
| A 3454-token prompt | 30.6 tok/s (16K context) | 311 tok/s |
| A 12.4k-token prompt | | 283 tok/s |
| Decode, the RTX 5070 alone | 17.5-19.8 tok/s | 17.3-20.4 tok/s |
| Decode with the RX 6700 (2977 experts, 9.7 GB: 44% of the profile's picks) | | 20.4-21.5 tok/s |

Reported by users, not by us - their numbers, as they reported them (Saguaro 1.3.4, 372b3e413 + the one-line
[#7](https://github.com/ksanislo/saguaro/issues/7) fix, ERNIE-5.5-Flash Maya-M at 131072): a 2x Tesla P40 24 GB box
(driver 580.95.05; GPU0 on PCIe 3.0 x8, GPU1 on x16, no P2P between them), 2x Xeon E5-2697 v2 (AVX only, no AVX2 or
FMA), 200 GB of RAM in an LXC container, models on a PCIe 4.0 NVMe running at 3.0.

**One card** ([#12](https://github.com/ksanislo/saguaro/issues/12), Bg983HjPD992), `--bench` on GPU0 (the x8 card):
decode **11.5** tok/s (11.2-11.8), prompts **76** (2K) / **63** (8K) tok/s; the bench line says 128K DSpark, 33% of
drafts accepted (the drafts are the prompt lookup's - the bench line mislabelled them DSpark and this page said
ERNIE drafts nothing; both corrected in 1.3.10, §2).  The
94K-token document read at 56.7 tok/s (chunk 8192, about 28 minutes, no error); two 35-37K-token code reviews wrote
about 9.3 tok/s on GPU0.  Prompt reads by card and `--prefill-chunk` (one 35K-token prompt, then a 94K-token one, a
fresh slot folder each):

| Card | Chunk | 35K prompt | 94K prompt |
| --- | ---: | ---: | ---: |
| GPU0 (x8) | 2048 | 51 tok/s | - |
| GPU1 (x16) | 2048 | 60 tok/s | - |
| GPU1 (x16) | 4096 | 64.5 tok/s | 54.8 tok/s |
| GPU1 (x16) | 8192 | 67.0 tok/s | 56.7 tok/s |
| GPU1 (x16) | 16384 | 66.9 tok/s | 56.7 tok/s |

VRAM free stayed at 0.9 GB at every chunk size; 8192 is where reading stops improving on this box (the setup writes
2048).

**The layer split over both cards** (`"gpu": [0, 1]`; layers 0-22 on GPU0, 23-42 on GPU1; 5,422 experts held in VRAM
against about 600 on one card) ([#9](https://github.com/ksanislo/saguaro/issues/9), Bg983HjPD992):

| Configuration | Prompt read, 35K tokens | `--bench` decode | Decode in two 7-13K-token reviews |
| --- | ---: | ---: | ---: |
| GPU0 (x8), chunk 2048 | 51 tok/s | 11.5 tok/s | about 9.3 tok/s |
| GPU1 (x16), chunk 2048 | 60 tok/s | - | - |
| GPU1 (x16), chunk 8192 | 67 tok/s | - | - |
| GPUs 0+1 layer split, chunk 8192 | 67 tok/s | 12.9 tok/s | 10.9 tok/s |

Reading is unchanged by the split.  Decode is 12-17% faster than GPU0 alone (the x8 card); against GPU1 alone (x16)
the split measured no faster - the split's extra ~4,700 experts in VRAM barely moved the CPU lane's share of expert
calls (71.6 / 51.7 / 53.3% against 71.3 / 49.5 / 52.7% on the three answers; decode 10.2 / 11.3 / 10.6 tok/s against
11.4 / 11.6 / 11.8; the routed experts held in RAM 16,123 / 87.7 GB against 20,863 / 112.9 GB), which suggests the
expert profile already puts the hot experts on the card.  `--bench`'s own prompt figures read low on the split
(9 tok/s at 2K, 8 at 8K, flagged "prompt reuse seen") where the direct 35K test read 67 - the bench's prompt
figures, not the read (they were 76 / 63 on one card): the bench's fixed prompts had been saved into the kept-
conversation folder by an earlier `--bench` on the same pack (the engine keeps conversations by default), and the
split run read them back - each prompt "read" the saved conversation's checkpoint and one new token.  Corrected in
1.3.10: `--bench` starts every session with empty kept conversations (a throwaway folder), so its prompt figures
are cold reads again.  Greedy output (temperature 0, thinking off, 200 tokens): one
card alone was not repeatable on two of four short prompts, so those say nothing; of the two that repeated, the math
answer was identical on the split and the capital answer diverged at character 97 into a near-synonym wording - the
last-bits drift CONTRIBUTING describes when experts move between CPU and GPU, not a fault.  The bench lines report
81% of drafts accepted on the split against 33% on one card (the prompt lookup's own drafts, §2).  (`SAGUARO_DS4_PROF=1` and `SAGUARO_DS4_CPU_STATS=1`
print zeros for every stage on ERNIE's decode path - the reporter's logs are attached in the issue.)
