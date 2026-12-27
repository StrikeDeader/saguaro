# QFN on the shared model host

Base: `saguaro/q1-merge-142b` (HEAD `d4bdf7d066`). Plan: `PLAN-qfn-host-plan-143.md`.
CPU-only planning document — no code, no card run. `ref/RULES.md` binds (Ken 12-24):
targets 4x T4 (sm_75, P2P only inside 0-1 and 2-3), 2x T4, 1x P40 24 GB (sm_61),
1x RX 9070 XT 16 GB (gfx1201, HIP); nothing may lose; every change behind its own
switch, OFF until measured, one log line at load that says it is on; 1M context and
elastic memory stay; book every new buffer in the plan. QFN is the reference engine
(`engines/qfn`); DS4's expert parallel is the second reference. Invent only where
neither has an answer, and say so.

Goal, in one line: Qwen3.8-Flash-Next and Qwen4-35B-A3B (family `qfn`, architecture
`qwen4exp`) run on `saguaro-model` (`app/model_host`), as Glimmer and NemoChonk do
today, with `serve/qfn_engine.py`'s `LegacyDriver` path serving until the last unit
switches the default. The plan's order (§4) is the order of work: one card, all in
VRAM, greedy-identical first; then RAM, then several cards, then the rest, then the
switch.

**Status, 2026-12-27: built. §2-§5 are the plan as it was; this is what stands.**

| Part | Where |
|---|---|
| Load (weights, sessions, tiers, graphs), the same code as saguaro-qfn's | `models/qfn/qfn_engine.cpp` |
| Prompt reads: beside answers, several short prompts in one chunk, chunk ends for a waiting request | `qfn_read.cpp`, `qfn_prompt.cpp`; the order in `runtime/sched/src/host_loop.cpp` |
| Steps of 1-16 chats over the cards, one window a stage | `qfn_step.cpp` |
| MTP drafts | `qfn_draft.cpp` |
| Experts in VRAM, RAM and on the drive; VRAM floor; give-way and take-back | `qfn_tier.cpp`, `qfn_expert_host.cpp`, `qfn_resident.cpp` |
| Room on a full card before a read: window graphs, then experts, then that read ends with an error | `card_room.hpp`, `qfn_host_engine.cpp` |
| Pictures | `qfn_tower.cpp` |
| Conversations, saves, shared openings | `runtime/conv` |
| No memory call of the host while a decode window runs (one gate for all of them) | `device_gate()` |
| The chats' RAM: the plan's room, and never more than is really free; then the experts' copies give way, then idle chats go to their files | `Store::host_room`, `app/model_host` |
| A new chat in a short idle one's memory, so its captured windows go on | `Store::take_over` |
| A long read and the answers take turns while the RAM does not hold every expert | `ReadPath::turn_ms`, `Model::read_turn_ms` |
| A read or a step without card memory: the longest idle chat leaves the cards, then it tries again | `Store::give_card` |
| After 15 s with nothing running and experts missing on the cards: idle chats but the newest leave, one a turn | `HostConfig::cache_short` |
| Experts left on the drive are read through the page cache where free RAM holds them | `qfn_shared_experts.cpp`, SAGUARO_HOST_EXPERT_PAGES |
| Short prompts: up to 97 tokens in one call (as saguaro-qfn's lane), each answered when its own is through | `Model::short_read`, `Model::read_part_over` |

Not on the host: Metal. (Videos: neither program reads them for Qwen.) A long read keeps a restore point every 65,536 tokens only. A kernel launch
that CUDA refuses for memory in the middle of a read still ends the engine; the room above is there to prevent it.

## 1. What generate.cpp does today, and who does it afterwards

`engines/qfn/src/program/generate.cpp` is 30,814 lines at this base (the "~31K"
`models/qfn/qfn_model.hpp:8-9` cites). P4 item 1 has already moved many pure halves
out — config (`strata/config/options.hpp`), platform probes, `turbo/registry.hpp`,
`sched/group_policy.hpp`, `exec/split_search.hpp`, `exec/stage_serve.hpp`,
`serve/admission_parse.hpp`, `obs/batch_stall.hpp`, `model/control_vectors.hpp`,
`mem/chunk_plan.hpp`, `conv/session_identity.hpp` (see `ref/REPORT-p4-qfn-host-api.md`).
What remains is one `main()` (generate.cpp:1868) that parses, loads, plans, serves
and exits, plus the pre-`main()` helpers. The host already has the other half of
the job: `app/model_host` (queue, slots, saves, memory plan, give-way, pictures,
stop), `runtime/conv` (Store, parts), `runtime/sched` (host loop, shared step),
`runtime/mem`, `runtime/experts`, `runtime/serve`, `runtime/sample`, and the
`sm::Model` interface in `include/saguaro/model/model.hpp`. Glimmer
(`models/glimmer/glm_model.cpp`, `bind` :2805, `prefill` :2814, `decode` :2842)
and NemoChonk (`models/nemochonk/model/nc_model.cpp`, `bind` :246, `prefill` :2447,
`decode` :2565) are the two working examples of a family behind that interface;
QFN's seat is `models/qfn/qfn_model.cpp` — declaration real, `bind`/`prefill`/
`decode` refusing by name (:40-71).

The table below is the audit. "Who does it afterwards" is the end state after all
units (§3); the units that move each row say so in their brief. Line numbers are
this base's, re-read, not carried from old papers. "Already extracted" means a
library unit already owns the pure half; the `main()` seat only wires it.

| Area | generate.cpp (today) | Who does it afterwards |
|---|---|---|
| Argv / settings / env resolution | `main()` :1868-~3700; `Options` already in `strata/config/options.hpp` (P4 M1) | Host config (`app/model_host/host_main.cpp` seed + settings file) feeds `ModelConfig`; the engine keeps only backend knobs it owns, behind switches. Unit 1. |
| Machine / card facts probe | `probe_card_facts` :1621, `probe_host_facts` :1664, `probe_metal_facts` :1732, `probe_recorded_facts` :1760 | `runtime/mem` planner / `app/model_host/host_plan.hpp` (already has a give-way seat at :434, :468). Unit 1. |
| Weight load (dense + experts) | PLE :4442; stages' dense weights :4784-5179; `WeightTable::load` (in `src/core/weights.cpp`) called from `main()` | `QfnModel::bind()` via a new `QfnEngine::load()` library entry (ref/REPORT-p4-qfn-host-api.md §3.3: `Options` is the type `load()` takes; kernel-settings publication stays outside it). Units 1b-1e, 2. |
| Layer-split search | :4671-5179; pure half already `exec/split_search.hpp` (:5072 note) | Host plan at bind (`host_plan.hpp` placement search) calls the extracted search; `main()`'s seat deleted in Unit 5a. |
| Session carve + Verifier init | :5179-6478 (sessions, stage sessions, graph capture :8549, head before cache :6408) | `QfnEngine::bind_session()` over `CudaStep::window_init` (`step_cuda.hpp`, already forwards to `Verifier::init`). Units 1c (carve), 1e (graph capture / `window_init`). |
| Expert tiers: VRAM cache, profile fill, hit path | R4 slot storage :7210, fill :7912, LAYER-2 probe :8207, hit path :8426 | VRAM tier: `runtime/experts` + `QfnEngine` cache (as today, fed from the host plan). Unit 2. |
| Expert tiers: RAM resident / mmap / CPU pool | :6478-7210 (CPU pool), :9490-10005 (resident RAM), :13579 (adaptive tier) | `runtime/experts` RAM tier behind `QfnEngine` expert source; CPU lane via host sched. Unit 3. |
| Expert tiers: SSD (mmap, PLE rows, `--ssd-expert-cache-*`, `--ple-io`) | :610-619 usage, :933-948, :6583-6688, :7912+ | `runtime/experts` SSD tier; PLE row cache stays engine-side until Unit 4. |
| Batch slots / BSlot tables | :14929-17091 (slots, elastic give :15288, grow-path :17091, pregrow :17276) | `runtime/sched` host loop owns admission/growth; engine exposes per-step only. Unit 2 (single-slot first), Units 5b-5d (batch). |
| Serve loop: protocol, ranks, pause/resume, stop | :9134-29251 (P8 persistent engine; `BGEN`/`BDONE`/`BSTOP` in `serve/qfn_engine.py:728`) | `runtime/serve` + host loop; wire/handshake (`runtime/wire`) carries what remains. Unit 5. |
| Prefill pipe (chunks, fast lane, keep-read, layer pause) | :29251-29687 (P5); fast lane :5735-5834; `sched/read_run.{hpp,cpp}` partly extracted | `Model::prefill` + `read_begin`/`read_finish` (Glimmer's shape) over `prefill/prefill.cpp` (7,179 lines). Unit 2. |
| Decode / verify window | :29687-30681 (P6 spec); `verify.cpp` 6,437 lines behind `CudaStep::window_run` | `Model::decode` over `CudaStep::window_run` / `MetalStep`. Unit 1 (greedy, no draft). |
| MTP drafting (incl. batch-mtp, piped) | :3965-4025 (reserve), :5351-6030 (batch-mtp), `mtp.cpp` 3,032 lines | `Model::drafter()` (DRAFT-3); host verifies via `StepOut`'s logits window and `DraftOut::q_window`. Unit 4. |
| n-gram / suffix drafting (PLE history) | `kernels/ngram.hpp` calls :28494, :29455, :30193; `src/spec/suffix_drafter.cpp`, `controller.cpp` extracted | Host drafter registry; PLE history is state part `ple_hist`. Unit 4. |
| dflash2 / dmtp drafters | `--draft` parse :2313; dflash2 refused for Qwen4 :2765-2770; `dflash2.cpp`, `dmtp.cpp` | Qwen4: dmtp only (single conversation). dflash2 stays a Qwen3.6 path — do not port. Unit 4 (dmtp, gated). |
| Saves / checkpoints / park / restore | :11389 (conversation cache), `conversation_file.cpp` 1,726 lines, `session_dir.cpp` 1,737, park policies | `runtime/conv` Store over the eight declared parts (`models/qfn/qfn_spec.hpp:166-223`; G4 CPU proof `models/qfn/tests/qfn_store_test.cpp`). Unit 1e (greedy save/restore on CPU seat), Unit 5c (disk/park). |
| Shared openings (prefix reuse, checkpoint start) | :25303 (start from live session or checkpoint) | `runtime/conv` + host loop; engine takes `SeqView` position only. Unit 2. |
| Pictures (GENI, vision tower, mrope) | :4346-4671 (vision, mrope table), :685 `--vision`; driver `Vision` in `serve/qfn_engine.py:3859` | Host pictures path (as Glimmer's `glm_vision_test` seat); engine takes embedding rows only. Unit 6. |
| 1M context / YaRN elastic / elastic K/V | :9244-9490 (`--kv-grow`), :17875 (YaRN elastic), `--max-context` :2022, trained 262,144 (`qfn_spec.hpp:56`) | Host plan books 1M cells; engine keeps YaRN-elastic per-row state. Unit 6 (1M is a plan booking, not a kernel change). |
| Give-way (foreign pressure, VRAM elastic) | :14780-16566 (VRAM elastic, foreign-pressure :16107), `core/vram_giveway.hpp`, `core/ram_giveback_policy.hpp` | `Model::give_way` / `take_back` (`model.hpp:529-530`) — host calls, engine releases cache/slots. Unit 3. |
| Metrics / telemetry / stall | :6126 (INFO line), `obs/batch_stall.hpp` extracted, `window_step_facts` :19 | `runtime/serve` metrics; engine reports step facts only. Unit 1. |
| Turbo (drop / skip) | `turbo/registry.hpp` (already extracted, :19-25), `turbo_skip.hpp` | Per-request `Turbo` from host wire; engine routes with the bar. Declared in spec (`qfn_spec.hpp:259`). Unit 4. |
| Metal backend | `metal/src/engine/window.cpp` 4,629 lines; `step_metal.hpp` declared, `MetalStep` unbuilt on Linux; one CMake `SAGUARO_BACKEND=metal` (ref/REPORT-qfn-mu8-one-cmake.md) | `MetalStep` over runtime SeqView/KvView — Mac-round gated unit (Unit 7). Linux proof: `check_non_linux` only. |
| HIP / CUDA | `CudaStep` shared for both; `tools/hip_syntax_check.py` gfx1201 | Same `CudaStep`; CUDA build + HIP syntax check per unit. Every unit. |

Two facts fall out of the audit and shape §3:

1. **The seam already exists for the Metal half and half-exists for CUDA.** `step.hpp`'s
   `Step` interface (28 functions) and `CudaStep::bind()` (forwarding `window_init`/
   `window_run`/`window_copy_logits` and checkpoints to `Verifier`) are landed.
   `CudaStep`'s remaining methods still return the seat report because the seam
   signatures cannot carry the host entry points' arguments (`step_cuda.hpp` header
   note). Unit 1's job is to close that, not to invent a second interface.
2. **`main()` is ~20,000 lines of wiring, not of new algorithm.** Almost every row
   above names an already-extracted pure half or a library file (`verify.cpp`,
   `prefill.cpp`, `expert_source.cpp` 7,524 lines, `mtp.cpp`). The work is moving
   ownership, not rewriting kernels. Moving code and changing code stay in separate
   units (§3 rule).

## 2. What the host lacks against today's Qwen engine

Feature by feature, against the caps `qfn_spec.hpp:251-259` already declares
(`read_beside`, `keep_read`, `layer_pause`, `images`, `kv_host_tier`,
`parallel = {layer_split, cpu_lane}`, `drafts = {mtp}`, `turbo = {drop, skip}`).
"Declared" is not "served": the declaration is what the host will plan for once
the units land. Nothing below may be lost or slower — each row names its proof.

| Feature | Today in the engine | Host today | Gap / unit |
|---|---|---|---|
| Experts in RAM | Resident mode `--resident-experts` / `--resident-cpu-experts` :9490; CPU pool :6478; adaptive tier :13579 | `runtime/experts` has the tier shape (Glimmer/NC use it); QFN's `expert_source.cpp` (7,524 lines) is not behind it | Unit 3: RAM tier behind `QfnEngine`; CPU-lane arbitration (ARCH 2.5) is host's, engine's pool is the lane. |
| Experts on SSD | mmap :933, `--ssd-expert-cache-mib` :936, PLE SSD :610-619, `--ple-io auto` | No SSD expert tier in `runtime/experts` yet | Unit 3 (cache caps/headroom) + Unit 4 (PLE IO decision moves with the drafter). |
| Prefill pipe | P5 chunks :29251, fast lane :5735, keep-read, layer pause (`sched/read_run` extracted) | Host loop has read scheduling (`host_loop.hpp:60`); `Model::prefill` is QFN's refusal | Unit 2: `prefill()` over `Prefill`, `read_begin`/`read_finish` for beside-decode. |
| Two stages of cards (layer split) | Split search :4951-5179; stage sessions :5179; `--batch-groups` :17967 | `host_plan.hpp` placement search exists generically; spec declares `layer_split` but no placement | Unit 5a: placement from the extracted `split_search`, two-stage first, then N stages. |
| Tensor parallel | **None.** No `tp_` anywhere in `generate.cpp`; spec's `parallel` has no `tp` | Glimmer/NC have TP (`glm_spec.hpp:216`, `nc_spec.hpp:239` note "tp later, P9" for NC) | Gap, not a port: QFN has no TP to port. Unit 8 only if a card test shows layer-split + CPU lane losing to TP on 2x T4; otherwise declared absent. Do not invent kernels here. |
| MTP and n-gram drafting | MTP :3965-6030 + `mtp.cpp`; n-gram `kernels/ngram.hpp` :28494+; suffix drafter extracted | `Model::drafter()` / `DraftOut::q_window` (`model.hpp:355-360`); spec declares `mtp` only | Unit 4: register MTP (Qwen4) + suffix/ngram; dflash2 refused for Qwen4 (:2765) — not a gap. dmtp gated, single-conversation only (:3233). |
| Saves and shared openings | `conversation_file.cpp`, `session_dir.cpp`, checkpoint start :25303 | Store proven on CPU (`qfn_store_test`); host saves/park exist for other families | Unit 1e: bind + save/restore greedy. Unit 5c: park/disk/shared openings through Store. |
| Pictures | GENI :685, mrope :4346, driver `Vision` :3859 | Host pictures (Glimmer port, `host_pictures_test`) | Unit 6: embedding rows into `prefill`'s `embd_rows` (the seam already carries them). |
| 1M context | YaRN elastic :17875, `--kv-grow` :9244, trained 262,144 | Host plan books context per spec; trained context declared | Unit 6: plan booking + YaRN-elastic per-row state; no kernel change. Prove 120K/262K/1M on card. |
| Batch beside read | `--batch` slots :14929, pipelined groups :17967, `SAGUARO_SLOT_ADMIT` :19802 | `runtime/sched` shared step + `reads_beside()` | Units 5b-5e: batch slots as host-loop steps; read-beside via `decode_share`. |
| Give-way | VRAM elastic :14780, foreign pressure :16107, `vram_giveway.hpp` | `Model::give_way`/`take_back` + `host_plan.hpp:434` seat | Unit 3: wire engine cache release to the host call; prove other-process pressure. |
| Metal | `window.cpp` 4,629 lines, `MetalStep` declared not built | One CMake; `check_non_linux` proxy only | Unit 7 (Mac round): MetalStep over SeqView/KvView, then seam deletions. |
| HIP | `CudaStep` shared; syntax check gfx1201 | HIP syntax check + (manager's) HIP build | Every unit: syntax check on changed files; no HIP build here. |
| Turbo options | `turbo/registry.hpp` extracted; `turbo_drop`/`turbo_skip` per request | Host wire carries per-request options (ARCH 8.1) | Unit 4: pass `Turbo` through `Step`/`ReadCtx`; keep lossy, opt-in, logged. |
| Metrics | INFO line :6126, `window_step_facts` :19, stall obs extracted | `runtime/serve` metrics + host health | Unit 1: step facts through `Model`; stall obs already extracted. |

**Nothing lost or slower — the standing bar.** Every unit keeps today's
`--serve` path the default until the last unit (§3, §4). Each unit's card test
(§3) names the exact gate: greedy-identical (G1), save→restart→restore (G4),
throughput band (G3), and the 4x/2x/1x targets of RULES.md. A unit that cannot
meet its band does not flip its switch.

**Open facts the units must re-verify at their start** (not assumed here):
`qfn_spec.hpp` leaves weights unsized (0 bytes, :262-281) and reports no placement
— Unit 1e sizes them at bind; `mtp_kv`'s `blocks = 1` (settled in
ref/REPORT-qfn-mu6b-2.md §Step 2) must be re-checked against the CUDA session's
layout when Unit 1e binds `SessionState` to `PartView`s; the Metal `indexer_tail`
ring-consistency call (same report) belongs to Unit 7.

## 3. The order of work

Rules for every unit (from the plan and RULES.md):

- **One agent job each, at most ~2,000 moved lines.** A unit that grows past
  2,000 moved lines splits before it starts; the split is named in the unit's brief.
- **Moving code and changing code never in the same unit.** Extraction units are
  verbatim (the P4 pattern: byte-identical blocks, re-export seats, `--check`
  tools). Behaviour units change one thing, behind its own switch, OFF until
  measured, with one log line at load saying it is on.
- **Builds and passes its tests alone.** CPU proof in the unit; card proof owed
  by the manager and listed in the unit's brief. No GPU run in the unit's own
  hands — build GPU code, run CPU-only tests.
- **Today's path stays the default until the last unit.** `serve/qfn_engine.py`
  + `saguaro-qfn --serve` serve Qwen until Unit 8 flips the default behind a
  switch, after every gate has passed.
- **Parallelism:** units sharing a file never run at once. Units marked
  parallel-safe touch disjoint files and disjoint seats.

The units:

| # | Unit | Moved / changed | Files (principal) | CPU proof | Card test owed | Parallel-safe with |
|---|---|---|---|---|---|---|
| 1a–1e | **One card, greedy, no draft** — split, see `qfn-host-units/unit-1-one-card-greedy.md` | 1a argv/settings/env `:1868–~3700` (~1,832); 1b geometry + `WeightTable::load` `~3700–~5179` (~1,479); 1c session carve + stage sessions `:5179–6478` (~1,299); 1d CPU pool / expert-slot storage `:6478–~7900` (~1,422); 1e expert fill/hit + graph capture + `CudaStep::window_init` `~7900–9134` (~1,234) and only then bind sizes weights, `bind`/`decode` fill in | `models/qfn/qfn_engine.{hpp,cpp}` (new), `models/qfn/qfn_model.cpp`, `engines/qfn/src/program/generate.cpp` (load seat → call), `step_cuda.cpp` (1e only: close `window_run`, `window_copy_logits`) | Each sub-unit: `qfn_spec_test` + `qfn_store_test` stay green; 1e adds: bind refuses by name on bad pack, sizes weights from a fixture GGUF header; `ctest -R qfn` | Only after 1e: **G1** (short prompts only, §4/F2), **G4** save→restart→restore, **G3** one-chat decode tok/s within band | — (first; 1a→1e sequential) |
| 2 | **Prefill pipe** | `prefill()` + `read_begin`/`read_finish` over `Prefill`; shared openings via checkpoint start | `models/qfn/qfn_engine.cpp`, `engines/qfn/src/prefill/prefill.cpp` (wiring only), `qfn_model.cpp` | Prefill chunk-boundary CPU test on the fake/step seam; `host_loop_test` read-beside seat | G1 with long prompts; read-beside: prompt reads beside decode, no decode tok/s loss vs today | 3 (disjoint: prefill vs expert tiers) |
| 3 | **Experts in RAM + SSD, give-way** | RAM resident tier + SSD cache caps/headroom behind `runtime/experts`; `give_way`/`take_back` wired | `models/qfn/qfn_engine.cpp`, `engines/qfn/src/core/expert_source.cpp` (wiring only), `runtime/experts/` | Expert-source CPU tests (existing `expert_cache`/`expert_source` tests stay green); `give_way` unit test on the fake seat | Resident mode on 16 GB 9070 XT and 24 GB P40: greedy-identical, decode band; foreign-pressure give-way frees VRAM | 2, 4 (disjoint) |
| 4 | **Drafting + Turbo** | MTP registered as `Model::drafter()`; suffix/ngram drafter; `Turbo` through the step; dmtp gated | `models/qfn/qfn_engine.cpp`, `engines/qfn/src/core/mtp.cpp` (wiring only), `engines/qfn/src/spec/` | Drafter CPU tests (`suffix_drafter_test`, `controller_test` stay green); `Turbo` parse test | G1 with MTP on (greedy-identical); G3: accepted-draft rate and decode band with `--batch-mtp` off, then on; Turbo lossy drop/skip KL check vs no-turbo | 2, 3 |
| 5a–5e | **Several cards: layer split + batch** — split, see `qfn-host-units/unit-5-multi-card-batch.md` | 5a placement from extracted `split_search` `:4951–5179` (~228) + host-plan wiring; 5b `BSlot` tables + elastic give `:14929–~16000` (~1,071); 5c remaining `BSlot` tables + grow-path `:~16000–17091` (~1,091), park/disk wiring via extracted `conversation_file`/`session_dir`; 5d grow-path/pregrow `:17091–~17967` (~876); 5e pipelined groups + `SAGUARO_SLOT_ADMIT` `:17967–19802` (~1,835) | `models/qfn/qfn_engine.cpp`, `app/model_host/host_plan.hpp`, `runtime/sched/` | Placement CPU test (two-stage, P2P pairs 0-1 / 2-3); batch admission CPU test | Only after 5e: G1/G3 on 2x T4 and 4x T4 (P2P only inside pairs); batch beside read band | — (touches host plan; 5a→5e sequential) |
| 6 | **Pictures + 1M context** | Vision embedding rows into `prefill`; YaRN-elastic per-row state; 1M plan booking | `models/qfn/qfn_engine.cpp`, `app/model_host/host_plan.hpp` | `host_pictures_test` seat for embedding rows; YaRN-elastic unit test | G1 picture request; 120K / 262K / 1M greedy-identical; wired-memory check on Mac (with Unit 7) | 3, 4 |
| 7 | **Metal** | `MetalStep` over runtime `SeqView`/`KvView`; then seam `#if` deletions in own commits | `models/qfn/step_metal.cpp` (new), `engines/qfn/metal/src/engine/window.cpp`, `engines/qfn/src/core/step_metal.cpp` | `check_non_linux` (stub proxy) + `qfn_store_test` | **Mac round** (G1/G4/G3 + residency/wired-memory, as written in ref/REPORT-qfn-mu6b-2.md) | — (Mac host only) |
| 8 | **Switch the default** | `saguaro-model` serves Qwen by default; `LegacyDriver` becomes fallback behind a switch | `serve/` driver dispatch, `app/model_host/host_main.cpp` | `test_server` + family dispatch tests | Full soak: G1/G4/G3/GM/GS on all four RULES targets; default flip only after all pass | — (last) |

Tensor parallel is deliberately **not** a unit (§2): QFN has no TP to port.
If Unit 5's 2x/4x T4 card test shows layer-split + CPU lane losing to a TP
baseline the manager supplies, a TP unit is added then — as new code, behind a
switch, measured — not smuggled into Unit 5.

## 4. First goal

**Qwen4-35B-A3B on ONE card, everything in VRAM, greedy answers identical to
today's engine.** That is Units 1a-1e alone (after 1e): `QfnEngine::load()` +
`bind()` + greedy `decode()` through `CudaStep`. Unit 1 has no prefill pipe
(Unit 2 owns it) and `prefill()` stays refused, so Unit 1's G1 is **short
prompts only**, through the existing serve path shape — plainly, not claiming
a pipe it does not have. 32K and 120K prompts are Unit 2's G1, after its pipe
lands. Greedy-identical means: same tokens, same order, on the short-prompt
fixed set against `serve/qfn_engine.py` driving `saguaro-qfn --serve` today,
on one card, all weights resident. No draft, no batch, no split, no RAM/SSD
tier, no pictures.

Then: Units 2 (prefill pipe) and 3 (experts in RAM) next — parallel-safe,
disjoint files/seats, each depending only on Unit 1e (the §3 table and the
briefs are the order of record; Unit 3 does not wait on Unit 2), then
several cards (Units 5a-5e), then the rest (Units 4, 6, 7 — drafting,
pictures/1M, Metal, in any order the card hosts allow, since they are
disjoint), then the switch of the default (Unit 8, last, gated on every card
test above).

The switch of the default is the only unit that changes what a user gets by
default. Until it lands, every unit is reachable only by explicitly selecting
the host path, and the LegacyDriver path is untouched by construction: units
1-7 add seats; Unit 8 flips dispatch.

## 5. Risks, worst first

1. **`SessionState` ↔ `PartView` mapping is wrong, silently.** The eight parts
   are declared (`qfn_spec.hpp`) but the CUDA session's carve (per-layer
   `[rec|conv]`, position-major per-cell runs) has never been bound to the
   Store's run-major layout on CUDA/HIP. A wrong mapping still runs and still
   produces tokens — wrong ones after a restore or a park. *Early sign:*
   Unit 1's G4 (save→restart→restore) diverges on the second prompt; the CPU
   proof is `qfn_store_test` extended with a CUDA-shaped carve fixture before
   any card run. Mitigation: Unit 1's brief forbids flipping its switch on
   G1 alone; G4 is a hard gate.
2. **Load extraction changes first-call timing of read-once env helpers** (the
   M1/M2 lesson, ref/REPORT-p4-qfn-host-api.md §2: function-local statics read
   env lazily). Moving `main()`'s fill points changes *when* a knob is read,
   which can change behaviour without changing any line. *Early sign:* a
   `--plan` or load line differs from today's on the same flags. Mitigation:
   extraction unit keeps fill points where they are; only the call is moved.
3. **The expert cache's hit path is all-or-nothing** (`hits_ready()`,
   generate.cpp:8426). Re-plumbing the expert source through `runtime/experts`
   can drop the hit path to the miss path and halve decode speed without any
   error. *Early sign:* Unit 3's G3 decode tok/s falls while G1 still passes.
   Mitigation: Unit 3's card test reports hit rate alongside tok/s; the switch
   stays OFF below the band.
4. **`CudaStep` seat methods return false quietly.** Several methods still
   return the seat report (`step_cuda.hpp` header note). A caller that ignores
   the `Status` ships a silent no-op. *Early sign:* prefill/decode "succeeds"
   with empty logits. Mitigation: Unit 1's brief requires every `Status`
   checked at the call site (the Glimmer pattern, `glm_model.cpp:2842-2850`).
5. **Metal `indexer_tail` ring consistency** (ref/REPORT-qfn-mu6b-2.md §Step 1):
   the window's checkpoint counts a 4-row ring, the declared part is a 3-row
   tail. A restore that leaves the ring inconsistent corrupts later blocks
   silently. *Early sign:* Mac G4 diverges only after 4+ positions into a
   block. Mitigation: Unit 7's brief names the binding rule before the move.
6. **Two-stage placement prices one decode window, not a batch** (split search
   :5072). A split that is optimal for one chat can lose with a batch or a
   long read beside decode. *Early sign:* Unit 5's G3 passes for one chat,
   fails for two chats. Mitigation: Unit 5's card test includes two-chat and
   prompt-read measures (RULES.md's main measure), not just the single-chat
   number.
7. **1M plan booking over-commits the elastic pool.** Booking 1M cells at the
   plan without the `--kv-grow` elastic discipline evicts the expert cache
   (`kv_elastic_vram.hpp`). *Early sign:* Unit 6's 1M run is greedy-identical
   but slow. Mitigation: booking goes through the existing elastic pool, not
   a flat carve.
8. **dmtp / batch-mtp edge cases.** dmtp is single-conversation only
   (generate.cpp:3233); batch-mtp needs VRAM per slot. *Early sign:* a
   two-chat MTP run falls back silently to no-draft. Mitigation: Unit 4 gates
   both behind their switches and logs the fallback; the card test asserts the
   log line, not just the speed.
