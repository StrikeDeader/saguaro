# ARMS-glm-unsloth-partB - the arm list for part B (PLAN-glm-unsloth-prep A5)

Part B is the on-card half: the four unsloth UD quants (families/glm.py's UNLISTED, pinned to
unsloth/GLM-5.3-Flash-GGUF @ a38483c8cd5df544f53d70fb281afe97369d5ab6) measured against the Maya tiers they stand
in for, on the two hosts the plan names.  Nothing here ran on a card: the configs are reconstructions from the
in-tree record (the live configs live on the hosts, outside this worktree - the live_configs README's own rule),
and every command is the manager's to run.  Rule D-067: when these pass, the default and the first screen move to
unsloth (families/glm.py's DEFAULT_QUANT - the ONE constant - and the menu's "more published files" shape, as
NemoChonk / Glimmer / DeepSeek 1017 do it), the Maya sizes go behind it, downloadable and never recommended.
Until then the default stays Maya-S-v2-IQ2_XXS and the UD quants are off the setup's screen.

## The arms

Sizes to match (the plan's table; GB = 1e9): Maya-S-v2 96.5 (today's default) <-> UD-IQ2_XXS 101.8 |
Maya-M 116 <-> UD-IQ3_XXS 120.4 | Maya-L 156.3 <-> UD-IQ4_XS 156.8.  Maya-XS (73.4) has NO unsloth match
(their smallest is UD-IQ1_S, 93.1) - it stays on the first screen for PCs that hold nothing bigger, and UD-IQ1_S
is measured as the ladder's bottom, not as an XS replacement.

Quality anchor - the reference the Maya-L number used (bench/results/MAYA-L.md): the FP8 model's own
next-token distributions (top-64 log-probs, calib.py's reference(), ref_topk.npz) on the 8 held-out sequences
(7,672 positions; seqs 0,3,6,9,12,15,18,21, len 1024), scored through the engine.  The published bars, same
yardstick: Maya-L 0.188 KL / 90.0% same-top (156.3 GB), Maya-M 0.291 / 86.8% (116), Maya-S-v2 0.428 / 83.3%
(96.5; MAYA-S-V2.md).  Speed anchor on 4x T4 (docs/BENCHMARKS.md): Maya-L IQ3_S, 1M context, MTP - 17.3 tok/s
(16.4-17.8) writing, 145 / 364 tok/s reading 2K / 8K.

### 4x Tesla T4 (mangonel: 4x 16 GB, 251 GB RAM) - four arms + the reference arm

The config below is what saguaro.py's write_config writes on this PC for a 1M-context GGUF arm (docs/BENCHMARKS.md's
Maya-L row: 1M, MTP), with the values to copy from mangonel's live GLM config marked.  **Only the model path
differs between the four arms** (`--glm-pack`, `tokenizer`, the log name): UD-IQ1_S, UD-IQ2_XXS, UD-IQ3_XXS,
UD-IQ4_XS.  Before running, diff this against mangonel's live GLM config and take its env / `--expert-profile` /
reserve lines over this file's - the live config is the authority (it is on the host, outside this worktree).

```json
{
  "exe": "/opt/llm/saguaro/build/saguaro-glm",
  "args": ["--glm-pack", "/opt/llm/models/UD-IQ2_XXS/pack",
           "--max-context", "1048576",
           "--expert-cache", "auto", "--prefill", "auto", "--kv-streaming", "on",
           "--vram-reserve-mib", "512"],
  "cwd": "/opt/llm/saguaro",
  "tokenizer": "/opt/llm/models/UD-IQ2_XXS/pack/tokenizer",
  "model_name": "glm-5.3-flash",
  "backend": "cuda",
  "gpu": [0, 1, 2, 3],
  "sampling": {"temperature": 1.0, "top_p": 0.95},
  "reasoning_effort": "max",
  "env": {"SAGUARO_GLM_RAM_GB": "COPY-FROM-LIVE"},
  "port": 8080, "host": "127.0.0.1",
  "log": "/opt/llm/saguaro/saguaro-ud-iq2_xxs.log"
}
```

- `SAGUARO_GLM_RAM_GB`: the RAM tier glm_cuda_budget answered on the live setup - copy it from mangonel's live
  GLM config (the plan's "only the model path differs": everything else is the live config's).
- `--expert-profile`: the live config carries `--expert-profile <...>/expert-profile-glm.bin` when the profile
  fits the pack (saguaro.py's write_config, PROFILE); the profile is the model's, not the quant's - copy the
  live line as it is, or drop it on every arm alike (a dropped profile changes routing, so the KL arms and the
  speed arms must all carry the same choice).
- The reference arm on this host: Maya-L (the live config itself, unchanged) for the speed continuity against
  BENCHMARKS' 17.3, and the FP8 reference for the KL (below - the FP8 run is not on this host; its top-64
  reference artifacts are what kl_eval.py reads).

### RX 9070 XT (mortar: 1x 16 GB gfx1201, HIP) - the four arms + the reference arm

From tests/fixtures/live_configs/mortar-glm-turbo.json - mortar's live GLM config (Maya-L, Turbo on) - with the
Turbo block left out (Turbo drops routed experts while decoding and changes answers by design, docs/DIVERGENCE.md
item 1: KL 0.192 on Maya-L - a KL arm must run the base env; the fixture's `turbo.before.env` is exactly it).
**Only the model path differs between the four arms.**  Context 32768 as mortar runs it (docs/AMD_SAGUARO.md:
Maya-L answers there at ~6 tok/s - the UD arms are measured against that, not against the T4's).

```json
{
  "exe": "/opt/llm/saguaro/build-hip/saguaro-glm",
  "args": ["--glm-pack", "/opt/llm/models/UD-IQ2_XXS/pack",
           "--max-context", "32768",
           "--expert-cache", "auto", "--prefill", "auto", "--kv-streaming", "on"],
  "cwd": "/opt/llm/saguaro",
  "tokenizer": "/opt/llm/models/UD-IQ2_XXS/pack/tokenizer",
  "model_name": "glm-5.3-flash",
  "backend": "hip",
  "gpu": [0],
  "sampling": {"temperature": 1.0, "top_p": 0.95},
  "reasoning_effort": "max",
  "env": {
    "SAGUARO_GLM_RESERVE_MB": "512",
    "SAGUARO_GLM_RAM_HEADROOM_GB": "16",
    "SAGUARO_VRAM_RESERVE_SETUP_MB": "512",
    "SAGUARO_GLM_SPLIT": "0",
    "SAGUARO_HIPBLASLT_TUNING": "/opt/llm/saguaro/tools/hip/gfx1201-glm-hipblaslt-100100.txt:/opt/llm/saguaro/tools/hip/gfx1201-glm-hipblaslt-100202.txt"
  },
  "lib_dirs": [],
  "port": 8080, "host": "127.0.0.1",
  "log": "/opt/llm/saguaro/saguaro-ud-iq2_xxs-hip.log"
}
```

The download itself, per arm (the setup, once per host - the files pin to the revision above and verify by
sha256): `/opt/llm/saguaro/.venv/bin/python saguaro.py --setup --model UD-IQ2_XXS --download-model --yes`
(and UD-IQ1_S / UD-IQ3_XXS / UD-IQ4_XS; `--model` takes the unlisted names - they are downloadable by name,
that is all they are until part B passes).

## The KL commands

The reference the Maya-L number used is the FP8 model's own distributions - its top-64 log-probs on the 8
held-out sequences, `ref_topk.npz` (calib.py's reference()) and `eval.npy` (prep_calib.py), written on Uranus
(`/mnt/nvme/maya/quant/` and `/mnt/nvme/maya/quant/stats/`, tools/maya_quant/eval_v1.sh's own paths).  They are
not in this worktree: copy both to the arm host (or regenerate on Uranus - the FP8 model, a card run), e.g. into
`/opt/llm/kl-glm/`.

One note on "tools/qfn-style": tools/qfn/kl.py's run/compare scores an engine through SAGUARO_LOGPOS /
--short-read, and those are read only by the QFN engine (engines/qfn/src/core/verify.cpp,
engines/qfn/src/program/generate.cpp) - the GLM engine does not carry them, so kl.py cannot score it today.
The GLM engine's own scoring path is SAGUARO_GLM_SCORE (src/program/generate.cpp), and the tool that drives it
is tools/maya_quant/kl_eval.py - the very tool the Maya-L / Maya-M / Maya-S-v2 numbers were measured with (the
same fixed set, teacher-forced, against the FP8 reference: the qfn harness's method, on this engine).  The
commands below are therefore kl_eval.py's; making tools/qfn/kl.py itself score the GLM engine would mean
porting the LOGPOS scoring into src/ - a code task beyond this plan (open question for the manager).

```sh
# per arm, on the arm host (GPU; the manager's), the same yardstick as Maya-L's table:
/opt/llm/saguaro/.venv/bin/python tools/maya_quant/kl_eval.py \
    --pack   /opt/llm/models/UD-IQ2_XXS/pack \
    --eval   /opt/llm/kl-glm/eval.npy \
    --ref    /opt/llm/kl-glm/ref_topk.npz \
    --seqs   0,3,6,9,12,15,18,21 --len 1024 \
    --exe    /opt/llm/saguaro/build/saguaro-glm        # mortar: /opt/llm/saguaro/build-hip/saguaro-glm
#   -> "seq N: ... KL <x> (max <y>)  same top <z>%  nll <w>" per sequence and the totals;
#      compare the totals against Maya-L 0.188 / 90.0%, Maya-M 0.291 / 86.8%, Maya-S-v2 0.428 / 83.3%
#      (UD-IQ2_XXS vs Maya-S-v2, UD-IQ3_XXS vs Maya-M, UD-IQ4_XS vs Maya-L - the size matches above;
#       UD-IQ1_S has no Maya match: read it against Maya-S-v2's 0.428 at 3.4 GB less (93.1 vs 96.5))
```

kl_eval.py drives the engine directly (`--glm-pack`, `--greedy`, `--tokens`, SAGUARO_GLM_SCORE) - the arm
configs above are for the speed arms and the manual runs; the KL arms need only the pack.

## The speed commands

The standard behind docs/BENCHMARKS.md's rows (`./saguaro.sh --bench`, tools/maya_bench.py: three greedy
256-token answers, the median and range; 2K / 8K prompt reads; the several-at-once section), against each arm's
config - start it (`saguaro.py --config <arm>.json`, or the setup's own start) and `./saguaro.sh --bench`.  The
4x T4 arms are compared against BENCHMARKS' Maya-L row (17.3 / 145 / 364) and the RX 9070 XT arms against
docs/AMD_SAGUARO.md's Maya-L line (~6 tok/s writing); a UD arm that answers correctly but far slower than its
Maya tier at the same size is a part-B finding, not a pass.

## What part B owes beyond the numbers (the card checks this prep could not do)

1. The pack build per UD quant on the arm host (pack_step: tools/iq_pack.py over the shards - CPU work, but on
   the host's files; the headers here prove the types, not the pack).
2. One load + one answer per arm per host (the engine reads the UD files end to end: the split layout with the
   metadata-only shard 1, the MTP block from blk.45 inside the shards - `--draft mtp`, the default).
3. The vision load with a UD install: unsloth's mmproj-F16.gguf (F16 / F32 only - the lean maya-vision build
   takes it) with the tokenizer from the model's own shard 1 (`"vocab_from": "model"`, maya_vision opens it
   vocab-only) - the path is wired (saguaro.py's vision_step) but never run on a card; one picture per arm.
4. The Metal path is unverified with any non-Maya file (ref/REPORT-quant-alternatives-survey.md §5): a Mac run
   of one UD arm is a part-B check if the Mac is in scope (GLM_METAL_CONTEXTS caps it at 131072).

## Open questions for the manager (part B's calls, not this plan's)

- The KL bar that passes part B (the plan sets none): closeness to the Maya tier's published KL at the matched
  size is the natural reading; the speed bar likewise (no slower than the Maya tier at the same size, or within
  a stated margin).
- Whether tools/qfn/kl.py gains the GLM engine's scoring (the LOGPOS port) or kl_eval.py stays the GLM yardstick.
- Where the FP8 reference artifacts live for the arm hosts (Uranus copy vs regenerate) - they are outside this
  worktree either way.