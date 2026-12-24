Qwen4 on several GPUs serves several chats much faster (4 T4s: 1.38x at 4 chats, 1.70x at 8) and drafts faster alone (1.42x), and on the Mac reads pictures, keeps picture chats, grows its context; Inkling on the Mac reads 3.4x faster.

**Qwen4-35B-A3B (several GPUs)**
- **Several conversations pipelined through the cards:** on a layer split each GPU works on another conversation's window instead
  of the cards taking turns (lanes of conversations, a CUDA graph per card part; `SAGUARO_Q36_PIPE=n`, 0 = off). 4 T4s, UD-Q4_K_XL:
  8 conversations 144 -> 253 tokens/s (1.70x), 4: 1.38x, 2: 1.22x; the same text as before.
- **The output head split over the last two cards** (when they have P2P; `SAGUARO_Q36_HEAD_SPLIT`, 0 = off): the last card was the
  pipeline's slowest; +19 % at 4 conversations, +4.5 % alone.
- **Faster drafting alone:** the draft head reads only the first 65536 token ids (`--draft-vocab`), and the draft chain stays on the
  GPU: 4 T4s 1.29x -> 1.42x over no drafting.
- `SAGUARO_Q36_VRAM_LEDGER=1` and `SAGUARO_Q36_MTP_TRACE=3` for diagnosis; `tools/qwen4/batch_bisect.py --extra`, `served_smoke.py --engine-args`.

**Qwen4-35B-A3B (Mac)**
- **Pictures on the Mac** (community contribution): vision-qfn built against the Metal libllama with mtmd; the setup downloads the tower.
- **Context that grows in steps on the Mac:** 32K, 64K, 128K, ... each with its own expert placement - short chats keep every expert on the GPU
  (UD-Q4_K_XL on an M2 Max 32 GB: 48.0 tokens/s at a short chat, was 38.7); UD-Q4_K_XL at 256K is offered with a swap warning.
- **Picture conversations saved on the Mac:** a conversation with pictures is saved to `var/sessions` after its turn and
  by SAVE, and comes back after a restart. Its next turn reuses it only when the request has the same pictures in the
  same places; otherwise reading starts at the first picture that differs. Files without pictures do not change. A file
  with pictures uses a new version, which older builds refuse. (M2 Max, UD-IQ3_XXS: a 1,813-token conversation with a
  picture read back from disk in 0.1 s, then 25 new tokens read, against 3.0 s to read it all again.)

**Inkling 2 Mini (Mac)**
- **Prompt reading about 3.4x faster** (community contribution): 64x32 matrix-unit tiles for the dense and expert products, attention on the
  matrix units, a 512-token chunk by default; M2 Max UD-Q4_K_XL 8K prompts 127 -> 442 tokens/s, writing 33.4.

**Pascal (issue #1)**
- The setup builds for a Tesla P40 by itself (CUDA 12.x, sm_61, the CPU ISA floor on CPUs without AVX2, g++-12); `--report` names a hand-built
  engine; old `.tmp` files a killed server left in the sessions folder are cleaned at start; the weight arena waits for a just-exited process's memory.

**Docs and CI**
- docs/TESTING.md (what a tester runs and sends) with a test-report issue form; docs/TUNING.md (what to try on which machine); GitHub CI compiles the QFN engine on Windows.

Based on Project Maya v1.1.90 (as 1.2.12).
