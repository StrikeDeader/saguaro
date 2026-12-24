Qwen4 drafts across several GPUs (+28-31 % on 4 T4s), every expert fits on 2 T4s and ~1 GB more expert room on every card, a short request no longer waits behind a long read, and on the Mac: Qwen4 drafting and faster reads, saved conversations, and Inkling 2 Mini.

**Qwen4-35B-A3B**
- **Drafting across several GPUs:** a Qwen4 MoE layer split (`--split-gpus N`) drafts with the MTP block on its last
  card; the setup turns it on for one conversation decoding alone (`--mtp 3`, drafts a step chosen by measured cost).
  On 4 Tesla T4s (clocks locked, UD-Q4_K_XL): 1.28-1.31x alone (code 1.49x), the same text as without drafting.
  Several conversations decoding together on a split do not draft yet (`SAGUARO_Q36_MTP_BATCH_MAX=0` in the config:
  there it broke even); pipelining them through the cards comes next.
- **Every expert in VRAM on 2 T4s, ~1 GB more on every card:** a scratch buffer for the f32 projections' split-K
  partials was sized for a case that cannot occur (1 GB a card, at most 2 MB used); the split planner now counts the
  engine's real buffers and tries smaller ones (a 64 MB scores buffer, a 256 MiB reserve, ...) until every card
  holds all its layers' experts; `SAGUARO_Q36_VRAM_LEDGER=1` prints what each card's VRAM holds.
- **Read speed shown:** the engine reports each prompt read's own tokens and time (`new_read=` / `read_ms=` on its
  progress lines, `RDONE` at the end, as QFN's), so the web page, the Monitor's live Prefill, the turn's stats and
  `/metrics` show the read tok/s again - before, Qwen4's reads counted nothing (seen on a P40).
- **The Monitor's facts:** the engine says its context, K/V type, the K/V bytes a position and its drafting at start
  (the context panel's memory figures, the Drafting line).
- **A short request no longer waits behind a long prompt read:** the engine gives way at the read's next chunk to a
  request with a much shorter prompt (QFN's rule: under half as long, at most twice per request), keeps the part
  read in a batch slot, and goes on from there afterwards - nothing is read twice.
- **No Turbo where there is none:** the runtime path and the Mac engine skip no experts; the live Turbo was offered
  and its requests silently ran exact. It is now hidden for Qwen4 (`INFO turbo=0`).
- **`--calibrate` / `--speed-calibration`** say there is nothing to tune for Qwen4 instead of running QFN's sweeps
  (PCIe share, draft floor, Lamina drafter) on settings this engine does not read.
- **`--report`** includes Qwen4's placement lines and each turn's read / write speed line.

**Mac**
- **Qwen4 drafting on the Mac** (community contribution): with every expert on the GPU the setup adds `--mtp 1`;
  M2 Max 32 GB, UD-IQ3_XXS at 256K: 49.8 -> 58.6 tokens/s writing.
- **Faster Qwen4 reads on the Mac:** two llama.cpp kernel patches the setup applies (the sparse attention reads each
  selected K/V row once per K/V head; the indexer packs two tokens): 8K prompts 567 -> 650 tokens/s, 128K 532 -> 582.
- **Inkling 2 Mini on the Mac:** its own Metal engine (`saguaro-ik2-metal`), UD-Q4_K_XL resident, 32K-128K context;
  M2 Max: 33.7 tokens/s writing.
- **Saved conversations on the Mac's Qwen4 engine** (community contribution): every turn saved to the model's
  `var/sessions`, a displaced conversation parked in RAM, a restore point at each turn boundary; the setup writes the
  flags. The server now drives `saguaro-qwen4-metal` with the Qwen4 driver (chosen by the config's `"arch":
  "qwen4exp"`, not the engine's file name), so its slots, saves and cut reads work as on CUDA.

**Setup**
- **A new model keeps the install's server settings:** a config the setup writes takes `api_key`, `host`, `allow`,
  `cors_origins`, `mcp_servers`, `idle_unload_s`, `priority_idle_s`, `live_prices` and the port from the install's
  most recently used config (a setup again keeps the config's own), and a new model the reasoning effort too; the
  setup says what it kept.
- **`--import-model` finds Qwen4's files** (each quant's shards, the shared n-gram shard, MTP/, the picture tower) -
  it rejected them before, though their hashes matched.
- **Qwen4's API prices pre-filled** for the Saved line ($0.06 in / $0.003 cached / $0.36 out per 1M tokens).

Based on Project Maya v1.1.90 (as 1.2.10).
