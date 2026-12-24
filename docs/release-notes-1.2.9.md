Qwen4 runs on Saguaro: Qwen4-35B-A3B from day one, with pictures and MTP drafting, on one GPU plus RAM - pick it in the setup, with a quant for 8, 12, 16, 24 and 32 GB cards and an 8-bit one.

1.2.8 with Qwen4 added; the rest of our work follows in the next releases.

**New model: Qwen4-35B-A3B**
- **In the setup:** `./saguaro.sh --setup` offers Qwen4-35B-A3B with a quant per card size (unsloth's UD quants and
  ggml-org's Q8_0); `--qwen4-quant` picks one without the menu. The n-gram ("engram") table stays in RAM and is read
  as needed, so it never takes VRAM.
- **Tested on** 4x Tesla T4, RX 9070 XT and Tesla P40: answers, streaming, thinking, tool calls and two chats at once
  through the server on each. Speed figures follow in the next release's SPEEDS table.
- **Checked against llama.cpp master and an exact fp64 reference:** every block of the engine matches the exact
  computation; on real text our logits track llama.cpp's (a code prompt: the same top token at every position).
- **Drafting and pictures:** the MTP layer drafts on NVIDIA (exact: the same answer as without drafts; on AMD it is
  off for now) and pictures work - the picture tower is downloaded with the model.
- **Not in yet:** context that grows on demand (the K/V is set aside for the whole chosen context at load: 256K by
  default on 16 GB cards and larger - int8 K/V and 1M with elastic memory come next), the BF16 weights, saved conversations on
  this model, and a split across several GPUs (next patch).

Based on Project Maya v1.1.90 (as 1.2.8).
