# REPORT-bf16-kl-harness - score kernels and quants against the BF16 model, not against the previous kernel

Plan: PLAN-bf16-kl-harness.md (Ken 12-15). Base int-1310d (aaf9e5805a). Branch saguaro/q1-bf16-kl-harness.
Idea from scoria (MIT, (c) 2026 WeiZheng Huang; ./ref/scoria-LICENSE, design log ./ref/scoria-DESIGN.md, its
harnesses ./ref/scoria-ref_ref_kld.py and ./ref/scoria-ref_kld_compare.py): a BF16 forward on the CPU, each
candidate's logits KLD'd against it over fixed text. No GPU was touched: no CUDA/HIP binary, no engine, no
nvidia-smi. Everything below ran on CPU in this worktree only.

## What changed

Two files, two commits:

1. **tools/qfn/bf16_ref.py (new, 97fa61b693)** - produces the BF16 model's reference logits once, on the CPU,
   and stores them as a tools/qfn/kl.py reference directory.
   - **The weights**: Qwen/Qwen4-35B-A3B's BF16 safetensors (Qwen, Apache 2.0, ~70 GB,
     https://huggingface.co/Qwen/Qwen4-35B-A3B - the same repo the setup's quants are derived from; unsloth's
     and ggml-org's GGUFs are quants of it, not the reference). The tool never downloads: `--model DIR` (or
     `$QFN_BF16_MODEL`) must already hold config.json + the safetensors shards; it loads with
     `local_files_only=True` and stops with the source note when the files are absent. It runs wherever the
     checkpoint and the RAM are - mangonel (251 GiB), CPU only.
   - **What it computes**: for each prompt of the frozen set (tools/qfn/kl-set-qwen4.json: 6 prompts, 100,286
     tokens, 6,178 scored positions), one teacher-forced forward of the whole prompt through transformers'
     Qwen4 model (`AutoModelForCausalLM.from_pretrained`, batch 1, `logits_to_keep` when the installed
     transformers has it, the full-prompt logits otherwise), and the engine's own output formats:
     - `logpos.tsv` in verify.cpp `window_logprobs`' exact layout (position, target, the target's logp, top
       token and its logp, agreement, the `<|im_end|>` logp, the target's without that mass, then 64
       `id:logprob` columns) over the set's scored tail - positions turn_at..n-2, target ids[p+1], the
       engine's own split, so an engine run's rows line up by position key;
     - `first.<k>`: the raw float32 full-vocabulary logits after the whole prompt (position n-1 -
       SAGUARO_DUMP_FIRST_LOGITS' meaning per kl.py's header);
     - `meta.json` with `"bf16_reference": true`, the model/set/dtype/cap, and the same prompts/first_line/
       end_line/first shape an engine run's meta.json has.
   - **Probes**: `--dry-run` (plan + model check, touches nothing), `--only NAME,...` (some prompts),
     `--cap N` (last N tail positions per prompt; a capped reference still compares - kl.py intersects the
     positions both sides have), `--dtype bf16|fp32` (default bf16: the reference IS the BF16 model, what a
     bf16 engine computes; fp32 is the higher-precision alternative - see open question 3), `--threads`.

2. **tools/qfn/kl.py (a81861670d, +28/-6)** - `compare` against a stored BF16 reference. When the reference
   directory's meta.json carries `bf16_reference: true`, compare reads it exactly like an engine-run reference
   (same shapes, no other code path changes) but: the header names the BF16 model as the reference, and
   instead of RULE's PASS/FAIL - the kernel-against-kernel bar, meaningless against BF16, where every quant
   fails by construction - it prints the runs **ranked by closeness to BF16** (mean KL ascending, then
   top-1), each with p99, confident top-1, PPL, dPPL and first-token KL. A plain engine-run reference keeps
   the old table + verdict path byte-for-byte. The header comment records the mode.

**How to use it** (the plan's question: is kernel A closer to BF16 than kernel B):

```sh
# once, on the box holding the BF16 checkpoint (mangonel; CPU only, no GPU):
python3 tools/qfn/bf16_ref.py --model /path/to/Qwen4-35B-A3B-bf16 --out /path/to/kl-ref-bf16
# timing probe first, to measure tok/s and extrapolate (--cap makes it cheap):
python3 tools/qfn/bf16_ref.py --model ... --out scratch/refprobe --only yaml-config --cap 100

# per kernel arm, as usual (GPU - the manager's):
python3 tools/qfn/kl.py run --config CFG.json --set tools/qfn/kl-set-qwen4.json --out RUN_DIR

# the answer - one line per arm, closest to BF16 first:
python3 tools/qfn/kl.py compare /path/to/kl-ref-bf16 RUN_A RUN_B [...]
```

The reference directory is ~15 MB (below), so it travels with the repo's outputs or sits beside them; it is
regenerable only by rerunning the forward, so keep it.

## Runtime estimate on mangonel's Xeons (unmeasured - probe with --only/--cap first)

Shape: 100,286 tokens total; 3B active parameters -> ~6 GFLOP/token of GEMMs (~6x10^14 FLOPs for the set)
plus attention (quadratic on the full-attention layers; code-cpp is the long one at 29,054 tokens). Batch-1
CPU prefill is memory-bandwidth bound: each token reads ~6 GB of active BF16 weights; a 2-socket Xeon of
mangonel's class (the recorded 252 GB box is 2x Xeon Gold 6152 - Skylake-SP: AVX-512, no AMX, no native BF16,
so BF16 weights compute as FP32) sustains roughly 150-200 GB/s effective, a ~25-35 tok/s ceiling; transformers'
per-layer Python dispatch and MoE gather/scatter (no fused kernels, unlike the engine) typically costs 2-3x
that. Estimate: **~10-20 tok/s -> 1.5-3 hours for the full set at --dtype bf16**, roughly double at fp32
(2x weight traffic), plus a one-time ~70 GB model load (minutes on NVMe). The probe above (100 positions of
the smallest prompt) measures the real tok/s in minutes; the plan's run is one-off either way.

## Disk for the stored logits

~15 MB total: 6,178 logpos.tsv lines at ~1.2 KB (the 64 topk columns dominate) ~ 7-8 MB, plus 6 first.<k>
files at 248,320 x 4 B = ~1.0 MB each (~6 MB), plus meta.json. Trivial next to the ~70 GB checkpoint it came
from; no compression needed.

## Tests run and their results (all CPU; the plan names no test module, so none was run)

- `python3 -m py_compile tools/qfn/bf16_ref.py tools/qfn/kl.py` - clean (system python3 3.13.5; the venv
  python has no torch/numpy path needed here - both tools import numpy lazily inside functions, so everything
  but the forward itself is importable without torch).
- `bf16_ref.py --dry-run --out scratch/dry --model nosuchdir` - prints the six prompts (100,286 tokens,
  6,178 scored positions, topk 64, im_end 248046), the missing-config.json reason and the source note; rc 1.
  With a directory that has a config.json but no shards the shard reason prints the same way (verified after the
  M1 fix: the guard was `if not idx and not shards` on a pathlib.Path - always truthy - now `not idx.exists()`).
- Format round-trip smoke (scratch/smoke_bf16_ref.py, gitignored): a fake reference directory written with
  bf16_ref.py's own `logpos_row`/meta writer (fake 512-vocab logits, the im_end extra column, 64 topk
  columns) and fake engine-run directories - `kl.py compare` read the BF16-flagged reference cleanly (table,
  KL, top-1, PPL, first KL all computed, rc 0); with two fake runs the closeness ranking ordered them
  closest-first; a reference without the flag still printed the PASS rule and verdicts unchanged. This proves
  the stored format is exactly what kl.py's reader consumes; it cannot prove the forward's numerics (no
  torch, no checkpoint here).
- Not run here, by design: the transformers forward itself (no torch in this worktree's python, no ~70 GB
  checkpoint, and mangonel's cards serve other work - the forward is CPU anyway but belongs on the box with
  the files).

## GPU owed to the manager (none run here)

1. The reference generation itself is CPU-only, but its first real run on mangonel should be probed
   (`--only yaml-config --cap 100`, then the full set) to settle the runtime estimate above.
2. The engine arms: `kl.py run` for each kernel/quant under comparison (GPUs), then
   `kl.py compare <bf16-ref dir> <runs...>` - the ranking is the plan's answer.
3. On the first real compare, confirm `first.<k>` alignment: the reference writes the logits after the whole
   prompt (position n-1, per kl.py's header); generate.cpp's SAGUARO_DUMP_FIRST_LOGITS comment says "the
   logits of each request's first window" - if a real run's first.N turns out to be a different row, the
   first-KL column is the only mismatched one (the logpos rows are position-keyed and unaffected).
4. Everything else in this plan is CPU-only and done.

## Open questions

1. **Checkpoint layout vs `AutoModelForCausalLM`.** The tool loads with the high-level Auto class. Scoria's
   harness instead builds `Qwen4MoeTextModel` from `config.json["text_config"]` and maps every tensor itself
   (`ref_forward.py`'s Ckpt/load_module - not in this tree), which suggests the Qwen4 checkpoint may be
   text_config-nested or carry names (PLE ngram-embedding shards, hyper-connection modules) the Auto path
   does not map. If the first mangonel run fails at load, the fix is a scoria-style loader in bf16_ref.py;
   this could not be checked here (no torch, no checkpoint).
2. **transformers version.** Needs a build with the qwen4_moe modeling (the one scoria's harness ran) and,
   ideally, `logits_to_keep` (a fallback exists: the full n x vocab logits in RAM - 29 GB fp32 for code-cpp,
   fine on 251 GiB but wasteful). Which build mangonel has is unknown.
3. **bf16 vs fp32 as the canonical reference.** Default is bf16 (the reference is the BF16 model - right for
   the kernel-against-kernel question, and it keeps scoria's measured sensitivity floor - ~0.006-0.013 KLD
   from any perturbation, DESIGN's control - out of the comparison). An fp32 reference would lower the floor
   for quant comparisons but raise the bar for rounding-order kernel work; the two can coexist as two
   directories. Decide on first use.
4. **The PLE/n-gram table.** The engine's Qwen4 path carries a large n-gram (PLE) table; scoria's harness
   loads `ple.ple_embedding.ngram_embedding` from the checkpoint as part of the model. Whether the HF
   checkpoint's PLE weights load through the Auto path (question 1) decides whether the reference includes
   them - it must, or the reference is not the model the engine runs.
5. **Numerics of the reference pass.** One teacher-forced pass vs the engine's batched-head + verify-window
   read: same positions and tokens by construction, different summation orders - which is exactly what the
   harness measures, but it means the reference's own bf16-vs-fp32 gap (question 3) sets the noise floor
   every kernel is judged against.
6. **Runtime unmeasured.** The 1.5-3 h figure is FLOPs/bandwidth arithmetic on mangonel's recorded CPU
   class, not a measurement; the probe settles it.