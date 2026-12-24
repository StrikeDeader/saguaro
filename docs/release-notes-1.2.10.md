Qwen4 grows up: 256K-1M context that costs only what a chat uses, split across several GPUs, saved conversations with pause and priority, twice the prompt-reading speed on NVIDIA, drafting beside other chats, and Qwen4 on the Mac.

**Qwen4-35B-A3B**
- **K/V on demand, int8:** the attention cache is int8 (a scale per 64 values, ~15 KB a position instead of ~46 KB)
  and is backed as a conversation fills - nothing is set aside at load any more. Past 32K the newest 32768 positions
  stay on the card and the rest lives in pinned RAM; the sparse attention reads the older blocks it selects into a
  slot pool on the card (the same bytes, the same answer). The setup now recommends the largest of 1M / 512K / 256K
  your card and RAM serve (1M on one T4 with 64 GB of RAM), and judges the quant with that in mind: a 16 GB card with
  32 GB of RAM now gets UD-IQ3_XXS.
- **Several GPUs:** the 35B splits its layers across the cards (`--split-gpus N`): every card of a box of matching
  ones, on mixed cards the fewest that hold its experts; each card keeps its own layers' hottest experts and K/V,
  several conversations answer at once across the split. Measured on 4 T4s with clocks locked (UD-Q4_K_XL): 1 card
  33.3 tok/s alone / 54.6 two chats, 2 cards 46.1 / 81.0, 4 cards 47.8 / 83.7. The setup tells T4 owners to lock
  their clocks for any layer split.
- **Saved conversations:** every turn is saved to disk in the background, a displaced conversation parks in RAM, and
  the next turn goes on from where its conversation stands (or its turn-boundary restore point) - after a restart
  too. Pause and priority from the server stop an answer or a prompt read where it is and keep it.
- **Drafting beside other chats:** up to 4 conversations decoding together draft with the MTP block in one verify
  window, each keeping its own accepted drafts (the answers are the ones without drafts); drafts per window follow
  the measured cost. On AMD drafting stays off for now (it still hangs on gfx1201); not while split.
- **Prompt reading about 2x faster on NVIDIA:** the attention over the indexer-selected blocks read each int8 K/V record
  once per query head (8 times over); it now reads it once per KV head (the same bits), and on T4 and newer it runs on
  tensor cores (fp32-accurate hi/lo FP16). 8K-token prompt on one T4: 440 -> 880-980 tokens/s; on 4 T4s: 460 -> 1080;
  on a Tesla P40: 280-375 -> 430-650.
- **On the Mac:** `./saguaro.sh --setup --backend metal --model qwen4-35b-a3b` builds Qwen4's own Metal engine
  (llama.cpp's Qwen4 graph at a newer commit, through libllama) and picks the quant and context for the Mac's memory
  (UD-IQ3_XXS at 256K on 32 GB; UD-Q4_K_XL at 128K). M2 Max 32 GB: about 40 tokens/s writing (UD-Q4_K_XL, 128K).
- **AMD:** the int8 K/V is set aside once on HIP (growing it through virtual memory faulted on gfx1201 with two chats);
  with the RAM spill that is only the newest 32K positions.
- **Engine fixes:** the MTP block's experts off MMQ no longer turn MMQ off for the main layers.

Based on Project Maya v1.1.90 (as 1.2.9).
