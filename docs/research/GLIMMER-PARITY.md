# Muse Glimmer beside QFN: what an agent host needs

Read from the code on 2026-12-24 and 25, branch `saguaro/gl-speed1-parity`. Rows: sections 2-6 of
[NEW-MODEL-CHECKLIST.md](../NEW-MODEL-CHECKLIST.md), then the agent features. Glimmer runs on the shared model host
(`runtime/sched`, `runtime/conv`, `app/model_host`, `serve/model_host.py`), so a gap marked **host** is NemoChonk's too.
Section 1 of the checklist, the load test, has not been run. "New here": added on this branch, tested without a card only.

Short names: `gen` = `engines/qfn/src/program/generate.cpp`, `qe` = `serve/qfn_engine.py`, `loop` =
`runtime/sched/src/host_loop.cpp`, `store` = `runtime/conv/src/store.cpp`, `mh` = `serve/model_host.py`,
`main` = `app/model_host/host_main.cpp`, `srv` = `serve/server.py`. Effort: S hours, M a day, L more.

| Item | QFN | Glimmer | Missing | Effort | Agents |
|---|---|---|---|---|---|
| New chat with a known system text | `gen` 22102 (`root_scan`), 21624 (`slot_restore`) | new here: `runtime/conv/include/saguaro/conv/root.hpp`, `store` `save_root` / `mount_root`, `loop` `open_with_root` | card check | - | yes |
| `cached_tokens` in the reply | `qe` BDONE after the stop | new here: `mh` `generate`; it was lost whenever an answer ended by itself | - | - | yes |
| Decode beside a prompt read | on a layer split: the read on a thread of its own beside the slot groups (20858 on); else reads of about a second, then decode for 0.5 x that time (27428) | one setting, `decode_share`. Above 0 the read has its own threads (`Model::read_begin`) and stands back between two layers while a step is in its stage, for at most that share of its time (`glm_stage_gate.hpp`). At 0: `loop` `read_chunk`'s small calls, one step after each. Default: 1 where the model reads beside its steps, else 0. Four T4 (2 + 2), a 27.8K read beside one answer: 39.7 s and 14.2 pieces/s at 0.5, 43.8 s and 16.9 at 1, 52.1 s and 2.4 at 0 (alone: 29.2 s, 38); at 1 with the steps' streams first (a later base): 39.5 s and 19.2, 40.6 s and 17.0 without (alone: 25 s, 37) | - | - | - |
| Read chunk follows free VRAM | `gen` 3097 | partly: `main` takes `read_chunk()` (2,048), fixed at the start | larger chunks when room allows, if they measure faster | S | some |
| Read uses every card of a split | `gen` 945 (`--prefill-pipe`) | missing: one chunk passes all stages before the next starts (`loop` `read_one`) | chunks pipelined from stage to stage (**host**) | L | yes, on 4 cards |
| No host sync a layer | - | not checked here; the prompt read belongs to another branch | - | - | - |
| Several reads together, a short one passes | `gen` 25286 (BYIELD) | works: each reading chat gets one chunk a turn (`loop` `step`), so a short read is not held by a long one | - | - | yes |
| Fair slices, priority | `srv` `_sliced`, `qe` | partly: a cut answer or read goes on from its state (new here: `keeps_stopped_read`, `take_spill`); the queue ages (`loop` `admit`) | smaller chunks beside a high-priority chat (`priority_reads.hpp`) (**host**) | M | some |
| Read progress | `gen` 19317 (BRP) | new here: `mh` passes on `brp`; the host already sent it | - | - | yes |
| Restore never stops the engine | `session_dir.hpp` 78 (`FetchJob`, reader pool) | new here: `runtime/conv/src/session_io.cpp` reads the file, `loop` `open` lets only that chat wait. The copy from RAM to the cards still runs on the decode thread, as parking does | that copy in slices (**host**) | S | yes |
| Saves in the background | `session_dir.hpp` 373 (`writer_loop`) | new here: `session_io.cpp` writes; card bytes go over at most 16 MB a step beside running chats; a chat that comes back stops its own write | card check | - | yes |
| Park to RAM and back | `conv_cache.hpp` | works: `store` `park`, `make_resident`, `settle`; the RAM limit is the plan's (`main` 563). New here: checkpoint copies count toward it | - | - | yes |
| Saved-folder cap follows free disk | `session_dir.cpp` 1627 (`make_room_locked`) | the same rule: `store` `dir_room`, before each save; `session_keep_free_gb` (16) stays free; a save that cannot fit deletes nothing and is refused. QFN's own 64 GiB, 64 files and 7 days are not ported: here 4 x `keep` files | - | - | yes |
| Restore point at the turn start | `message_boundary.hpp` | works: `loop` `admit` sets it, `store` `checkpoint` keeps it. One a chat | an edit further back reads from the shared opening | M | some |
| Restart read-back | `session_dir.cpp` | works: `store` `load_dir`, exit save `save_all`; shared openings too. New here: QFN's time budget for the exit save, and the server waits for it (it killed the host after 30 s) | - | - | yes |
| Pictures in saved chats | `gen` GENI | not needed yet: the host refuses pictures (`mh` `generate`) | the vision tower itself | L | no |
| Planner counts real buffers, uneven cards | `gen` ledger | works by code: `models/glimmer/glm_place.hpp`; uneven layouts not run | card run | S | no |
| 2+2 cards, both pairs busy | batch groups, `gen` 19186 | missing: one step at a time passes both stages, so a pair waits for the other | two groups of chats in flight, one a pair (**host**) | L | yes, on 4 cards |
| `--parallel` fits the agent count | config | works: `parallel` (`mh` `host_args`) | - | - | yes |
| One shared decode step | batch windows | works: `loop` `begin_group` for one or many | - | - | yes |
| Draft count from acceptance | `gen` 19461 | works, per chat: `runtime/sched/src/draft_width.cpp` | - | - | yes |
| Drafts with several chats | `gen` batch MTP | works: `begin_group` drafts for all rows. One chat near its context end shortens everyone's drafts | per-row width there (**host**) | S | no |
| 1M context, memory as used | `kv_elastic_vram.hpp` | works by code: `store` `ensure_cells`, `slide` (older cells to RAM) | a card run at depth | S | yes |
| Give-way when memory runs short | `grow_wait.hpp`, displacing | new here: `runtime/sched/include/saguaro/sched/grow_wait.hpp`, `loop` `hold` / `pause_newest`. Idle chats park first; then the short chat waits and the others go on; when all wait, the newest pauses in RAM. One answer ends, kept, after 120 s without any way out | card check; ranks between chats are not used | S | yes |
| VRAM back to other programs | `vram_giveway.hpp` | missing: the frames are only logged (`runtime/serve/src/engine_server.cpp` 188) | park idle chats on request (**host**) | M | no on a server |
| Idle unload | `serve/driver` | works by code: the same server thread; `mh` has `close` and `restart` | - | - | no |
| Stop within a step | `read_stop.hpp` | works: between steps and between chunks (`loop` `drain`) | - | - | yes |
| Loop guard | `serve/loop_guard.py` | works; new here: it can close Glimmer's reasoning instead of ending the answer | - | - | yes |
| Thinking budget, room for the answer | engine closes at the budget | new here, server side: `srv` `host_close`. Was missing for Glimmer, and set but without effect for NemoChonk | closing in the engine would save re-reading the thinking from the turn start | S | yes |
| Tool calls, structured output | `serve/frontend.py` | works: `serve/glimmer_encoding.py`; JSON replies use the common server path | - | - | yes |
| Penalties, sampling, seed per chat | `gen` 11538 | works: `runtime/sample`, `loop` `pick_rows` | - | - | yes |
| `logit_bias` | `gen` 15326 | missing: refused with a message (`mh`) | carry it to the sampler (**host**) | S | no |
| Card lost | clean end, restart | works: `loop` `end_lost`, `mh` `restart` | - | - | yes |
| Stall watch | `stall_watch.hpp` | missing | port the policy; it needs a beat a step (**host**) | S | some |
| Setup, `--import-model`, CUDA / HIP | `saguaro.py` | works: `set_up_glimmer`, `tools/glimmer/setup.py`; no Mac version yet | - | - | no |
| API price entry | `data/api-prices.json` | missing | a published price to compare with | S | no |
| Monitor figures | INFO lines | partly: context, drafting, memory; no K/V size a token, no per-card split | more INFO fields (**host**) | S | no |
| Settings page | `docs/SETTINGS.md` | missing: the host's config keys (`decode_share`, `draft_fixed`, `pick`, ...), `SAGUARO_GLM_GRAPHS` and `SAGUARO_GLM_MMVQ` are not listed | the rows | S | no |

## What is missing, in the order an agent host needs it

1. **A short prompt beside a long read and an answer** (host). The read with the least left goes first (QFN's
   `SAGUARO_READ_YIELD` order, one without a call for 20 s before it), but only once the running call of up to 4,096
   tokens is over. QFN's yield inside a run is not ported.
2. **Both card pairs busy, and pipelined reads** (host). Needs steps in flight per stage in the loop and a model call
   that returns before its last stage ends. The largest item, and only for 2+2 cards.
3. **Parking and unparking in slices** (host). The copy between RAM and the cards of a long chat still holds every chat
   for its length.
4. **Smaller read chunks beside a high-priority chat** (host). `priority_reads.hpp` is pure and can be moved as it is.
5. **More than one restore point a chat** (host), for edits further back than the last turn.
6. **The small rest**: stall watch, `logit_bias`, Monitor fields, settings rows, VRAM hand-back, price entry.

## The `read.read` tool call

The model wrote it. The parser takes the name only from the call block's own `name` attribute
(`serve/glimmer_encoding.py`, `AtemRewriter`) and never joins it with the message's recipient. Meta's template shows
its examples as `example_tool_name_1.example_function_name_1`, and the model's next reasoning says it had copied that form.
