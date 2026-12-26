# GLM-5.3-Flash on the model host

`saguaro-model --family glm` serves the model through the shared host (app/model_host, include/saguaro/model/model.hpp).
Today's program `saguaro-glm` (src/program/generate.cpp) stays the default until the new path is measured on cards.
Status words: done = in the tree and built; card = needs a card test; open = not written.

## Who does what

| today | file | on the host |
|---|---|---|
| queue, turns, stop, serve protocol | src/program/generate.cpp | host (runtime/sched, runtime/wire) |
| chats, prefix match, reply-start points | generate.cpp, src/core/glm_multi.cu, glm_fast_path.cu's slots | host (runtime/conv Store) |
| saves (slot files) | glm_fast_path.cu, slot_* | host (runtime/conv session files); old slot files are not read |
| K/V, indexer keys, KDA states: memory | load_pack's state arena, glm_multi.cu's elastic reservations | host: the three state parts below |
| expert pool giving way to chats | pool_give / pool_take_back | host asks (give_way / take_back), the engine does it |
| sampling | generate.cpp, glm_rows.cu | host; the family leaves the logits on the last card |
| weights, expert cache, RAM tier, CPU lane, kernels, the step | src/core/glm_*, src/kernels | family, unchanged |
| prompt path (chunks, streamed experts, read help) | src/core/glm_prefill.cu | family, unchanged |
| layer split | glm_auto_bounds, glm_search_bounds | family: `--layout K1,K2,..`, else shared out by the cards' memory |
| MTP / DFlash drafts | glm_mtp*.cu, glm_dflash*.cu, src/spec | open (unit 4) |
| pictures | tools/vision, generate.cpp's image rows | open (unit 6) |

## How a call works

`Glm5Model::host_mode()` before the load: no state arena, no sequences, the expert pool capped at the slots the host planned.
Each prefill / decode binds the conversation (`host_bind`, src/core/glm_host.cu), runs today's prefill() / forward(), waits
for the cards and lets go (`host_unbind`). Nothing of a chat stays in the engine between calls. The mode is off unless the
family turns it on: `saguaro-glm` never does.

State parts, one set a card (suffix `.0`, `.1`, .. on several cards):

- `kv`: the DSA layers' latent rows, one run a layer; 1024 bytes a position and layer, or 544 with SAGUARO_GLM_KV_INT8=1,
  as today.
- `indexer`: the DSA layers' pooled keys, one run a layer, 128 bytes a position and layer.
- `rings` (fixed): the residual pair, the KDA layers' states, the indexer rings (8256 positions), 64 bytes that name the
  position the states stand at. A call at any other position is refused, never answered from a wrong state.

A captured layer graph (SAGUARO_GLM_KDA_GRAPH) holds the caches' addresses; when the host moves a chat's caches the graphs
are dropped and captured again.

## The plan (`--plan`)

models/glm/glm_pack.hpp reads the pack folder: dense bytes a layer from index.txt and the shards' types, slot size from
native_experts.txt. The rules are the engine's own (include/saguaro/core/glm_pack_index.hpp, used by both). Estimates, from
the live engine's load lines on 4 T4, to be checked on a card: 512 MiB a card for context, prompt path and route state,
448 MiB for what kernels allocate on first use.

## What the host lacks for this model

1. RAM tier: the engine sizes its own copy of the experts in RAM (SAGUARO_GLM_RAM_GB and its headroom rule). The plan's RAM
   figure does not count it, so parked chats and the RAM tier can compete. Needs a "tier in host RAM" field in Placement.
2. K/V in host RAM: a part may be `Tier::both`, but the engine's streaming (SAGUARO_GLM_KV_RESIDENT) keeps its own ring and
   page maps. Until unit 5 a chat's K/V stays on the cards.
3. The fixed part is about 290 MB a chat (194 MB indexer rings, 99 MB KDA states). Each reply-start checkpoint copies it.
   The engine's own snapshots keep only the open group's ring rows and the KDA states.
4. Layout search: the host passes cards and memory; glm_search_bounds' cost model still needs a loaded engine.
5. `family_of` opens the pack as a GGUF: the pack folder needs `--family glm`; a shard's path finds the pack beside it.

## Units

1. Declaration, pack reader, plan. Done, CPU-tested.
2. One chat on 1..16 cards: load, prefill, greedy decode. Written; card.
   Several chats work by binding one after the other: correct, but no faster together.
3. Rows together: `multi_rows` / the pipeline over bound chats (glm_rows.cu, glm_multi.cu read SeqCtx; build one per bound
   row). About 600 lines. Needed before the default can move: 2 chats are the normal load.
4. MTP: the NextN block's state as a fourth part, Model::drafter() over glm_mtp.cu, verify windows. About 900 lines.
5. K/V streaming on the host's windowed parts. About 700 lines.
6. Pictures: the tower's room lent from the expert pool, rows injected at image positions. About 500 lines.
7. Read beside decode: read_begin() over the prompt path's View, which already keeps a read apart. About 500 lines.
8. Smaller: the expert profile and usage file as host settings, the RAM tier in the plan, a small checkpoint, EXL3 packs,
   the split search from the pack alone.
9. Card gates against saguaro-glm, then the default, then generate.cpp's loops go.
