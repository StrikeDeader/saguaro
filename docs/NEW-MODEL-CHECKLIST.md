# Bringing up a new model or engine - the checklist

Written 2026-12-04 after Qwen4-35B-A3B's first days. Everything here went wrong, or was missing, at least once on
Qwen4 even though Qwen3.8-Flash-Next (QFN) already had it. "Parity" means the new engine matches the old one **under
the real workload** - several agents with long conversations on our cards - not that the same options exist.

Work through it for every new model family, every new engine path (e.g. a "runtime" driver next to a packed one),
and every major model drop (Qwen4 -> Qwen4.x). Each item names what to check and how; tick it only with a measured
result on cards.

The feature list to compare against is [FEATURES.md](FEATURES.md): every feature built in any engine, per engine,
each with its commit - QFN first as the reference, then the matrix, then the ranked dropped work. A new engine is
checked against it row by row; a row it cannot fill is a gap to port, not a new build.

## 1. The gate: a load-based parity test (do this before any host switches to the new model)

Run the same agent-style workload on the old engine and the new one, same cards, clocks locked:

- 4 conversations at about 30K, 100K and 250K tokens of context, all decoding;
- a long prompt read (64K+) arriving while 3 conversations decode;
- a conversation displaced (more conversations than slots) and brought back;
- the engine reloaded with all of them saved (the cold start after a restart or a config change).

Measure, for both engines: prompt-read tok/s, decode tok/s of the others DURING the read, restore time (RAM / disk),
total tokens a minute over 10 minutes, per-card busy % (nvidia-smi dmon) - and look for any stretch where every card
and the bus sit at 0. The new engine must match or beat the old one before agents, Hermes or a production default
move to it. Short-prompt benches (`--bench`, `--bench-batch`) are not enough: on Qwen4 they showed 250 tok/s at 8
chats while real 100K-250K agent contexts got 35-150 tok/s and minutes-long stalls.

## 2. Prompt reads

- [ ] **Chunk size follows free VRAM**, also with several conversations configured (Qwen4 hard-capped the chunk at
  1024 whenever `--batch` > 1; QFN reads 4-8K slices).
- [ ] **A read uses every card of a layer split at once**: chunks pipelined card to card (QFN `--prefill-pipe`), not
  one card busy while the rest idle - the reference implementation is Qwen4 (1.2.14 pipeline + 1.2.16 decode twins).
- [ ] **No host sync per layer per chunk** on the read path (Qwen4 synced every layer for MMQ sizing).
- [ ] **Several conversations' reads in flight together**; a short read never waits minutes behind a long one.
- [ ] **Decode keeps running during a read** (QFN's read-beside; the reference implementation is Qwen4: 1.2.14
  pipeline + 1.2.16 decode twins): running conversations keep >= 50 % of their solo speed.
- [ ] **A short request gives way** into a long read (BYIELD / give-way).
- [ ] **Live read rate reported while a read runs** - the web page, `saguaro.py monitor`, `/metrics`, and the log line.

## 3. Conversations: saves, park, restore

- [ ] **Restoring a saved conversation never stops the engine**: disk reads on a worker thread; only the requesting
  conversation waits (Qwen4 stopped everything for 8-36 s per restore).
- [ ] **Displaced conversations park in RAM** (the conversation cache's "auto" budget really uses the RAM: Qwen4 parked
  2 conversations an hour with 161 GB free) before they fall back to disk; nothing is re-read that could have been kept.
- [ ] **The saved-conversation folder cap** follows current free disk, not the value at start.
- [ ] Saves after each turn, restore points at turn boundaries, park/unpark, pause/priority, restart read-back
  (the engine protocol straight: an unbroken run against a saved / restored / paused one, token for token), with and without `--batch` (the park item needs more conversations than slots).
- [ ] Conversations with pictures save and restore too, and the picture tower is part of their identity.

## 4. Several GPUs

- [ ] Layer split planner counts the engine's real buffers (`SAGUARO_Q36_VRAM_LEDGER=1`-style ledger) and every expert
  fits where it can; fit levels before going hybrid.
- [ ] **Uneven layouts and mixed cards**: test a layout where a later card holds more layers than the first
  (`--split-layers 10,12,11,7` crashed Qwen4 1.2.11: llama.cpp's MMQ reads one tile past an expert's row table -
  pad every row table, every engine; see the a3 audit) and 1024/2048/4096 chunks.
- [ ] Decode across the split: several conversations pipelined through the cards (lanes), the output head not the
  bottleneck on the last card (head split), drafting alone and in a batch on the split.
- [ ] The production profile's `--parallel` matches the agent count; batches above 8 decode together if supported.

## 5. Drafting

- [ ] Drafting alone, in a batch, across a split; draft head limited to the likely vocabulary; drafts per step by
  measured cost; near-identical text vs no drafting (a near-tie can differ - [USING.md](USING.md); identical text is
  the gate only where the window is exact, INKLING2.md's).
- [ ] Any third-party drafter: license checked before it ships; opt-in if none is declared.

## 6. Server, setup and tooling

- [ ] Setup offers it on every backend that can run it (CUDA, HIP, Pascal, Metal) with a fit for each card size; the
  config inherits the install's server settings (api_key, host, allow, reasoning_effort, idle unload, port).
- [ ] `--import-model` knows its files; the API price table has its entry (`data/api-prices.json`), and installers
  copy that table (mangonel's install script did not).
- [ ] INFO lines for the Monitor (context, K/V, drafting, expert placement); `--report`, `--calibrate`, `--bench` say
  something true for it; Turbo hidden if it has none.
- [ ] Model switching: a request naming another installed model switches the server - every client of a host must name
  the model it serves (mortar went back to Qwen3.8 twice); the switch logs who asked.
- [ ] docs/SETTINGS.md lists every switch the engine reads (`tools/test_settings_doc.py`), docs/MODELS.md, SPEEDS.md
  (measured rows only), README "Tested on" (only after a real run).
- [ ] **The model has its page before its release**: `docs/models/<model>.md`, in the shared shape (What it is,
  The licence, The files, Where the experts live, Context, Several cards, Thinking and sampling, Not
  supported yet), linked from README's top list and "Tested on" table and from docs/MODELS.md's short
  paragraph. `tools/test_model_pages.py` and `tools/test_models_doc.py` pass: every offered quant and the
  context menu are on the page, and every relative link and anchor in it resolves.

## 7. Rolling it out

- [ ] The load-based parity test (section 1) passed on our cards first.
- [ ] Do not reload a live model while agents are busy: each reload drops every conversation's VRAM state and the
  agents come back together with 100K+ contexts (minutes of re-reads); batch config changes for a quiet moment.
- [ ] Hosts move one at a time (mortar, Paul, the Mac, then mangonel), with the old profile kept for a quick way back.

## 8. Moving a model to another engine

- [ ] The model's page is updated: the engine named on it, the files and quants it now reads, the cards and
  backends it runs on, and anything that stops working or starts working on the new engine.
- [ ] docs/MODELS.md's comparison-table row (engine, quants, needs) and the short paragraph under the
  model's heading match the page.
- [ ] SPEEDS.md is re-measured on the new engine: rows are replaced, not appended beside the old engine's
  figures, and the notes say which engine each figure is from.
- [ ] README "Tested on" is re-verified on the new engine before a cell is kept or added.
- [ ] `tools/test_model_pages.py` and `tools/test_models_doc.py` pass.
