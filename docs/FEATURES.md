# FEATURES.md — every feature built, per engine

Back to the [README](../README.md). The [new-model checklist](NEW-MODEL-CHECKLIST.md) compares a new model or engine
path against this table, row by row: it is the complete list of what this repo has built, so a new engine never has to
re-derive a feature that already exists somewhere.

**Sources.** `git log --no-merges` over the whole history (plus the merges' subjects — the `pr/` topic branches name
features), [CHANGELOG.md](../CHANGELOG.md) (the Saguaro 1.2.x/1.3.0 sections and the upstream Project Maya / Strata
history below them), [SETTINGS.md](SETTINGS.md) (every switch names a feature), the engines' own docs
([METAL.md](METAL.md), [LING.md](LING.md), [HY4-FLASH.md](HY4-FLASH.md), [INKLING2.md](INKLING2.md),
[INKLING2-MINI.md](INKLING2-MINI.md), [AMD_SAGUARO.md](AMD_SAGUARO.md), [SPEEDS.md](SPEEDS.md)), and the fit code
(`tools/qfn_fit.py`, `saguaro.py`'s `write_config_qfn`). docs/PERF-LEDGER.md does not exist in this tree.

**Notation.** A cell is `yes` / `partial` (what is missing) / `no` / `n/a` (why) / `?` (unsure — listed at the end).
Every `yes` cites a commit (short hash) or a CHANGELOG version/section. Rows tagged **[contract]** are user-visible
behaviour every engine should have — the product contract; rows tagged **[model]** are model-specific (why is given).
Backends: CUDA (NVIDIA), HIP (AMD), plus the per-arch tiers (Turing sm_75, Volta sm_70, Pascal sm_60/61) and Metal (Mac).

**Engines (columns).** QFN (`saguaro-qfn`, `engines/qfn` compiled path: Qwen3.8-Flash-Next AND, since 1.3.2-dev,
Qwen4-35B-A3B - one engine, its kernels compiled for both models' sizes, the model picked from the GGUF at load; the
q36 runtime driver, `saguaro-qfn-qwen4` and `saguaro-qwen4-metal` are gone, CHANGELOG 1.3.2), GLM (`saguaro-glm`,
`src/core`), DeepSeek (`saguaro-ds4`, `src/ds4`; ERNIE-5.5-Flash runs on it too), MiniMax (`saguaro-mm3`, `src/mm3`),
Hy4 (`saguaro-hy4`, `src/hy4`), Inkling (`saguaro-ik2`, `src/ik2`), Ling (`saguaro-ling`, `src/ling`) - and the Metal
(Mac) builds of each where they exist, in their own table below. NemoChonk and Muse Glimmer (`saguaro-model`, new in 1.4.0) are not in this table yet: see
[NemoChonk](models/nemochonk.md) and [Muse Glimmer](models/glimmer.md).

**Qwen4 on the QFN engine.** The matrix's old Qwen4 column described the q36 runtime driver (`SAGUARO_Q36_*`
switches, `--split-gpus`), which dev no longer has; it is dropped. Qwen4 gets what the QFN column says, with these
differences: native 1M context (no YaRN needed), pictures through vision-qfn with `no_pad_resize` (the HF processor's
stretch; saguaro.py writes `"no_pad_resize": true`), and its own fit (`tools/qwen4_fit.py`, sized for the compiled
engine). Where a cell or a Dropped-work item below names a Qwen4-only gap (layer pause, checkpoint spread, vision lend,
Turbo), it was a q36 gap; on dev Qwen4 runs the QFN code for each.

**Dev state, from code.** The matrix cells cite commits from the history; the table in
[Dev state of the shutdown and persistence contract](#dev-state-of-the-shutdown-and-persistence-contract) is a newer
code reading of `saguaro/dev`. Where they disagree, that table wins.

## QFN — the reference engine

QFN is Qwen3.8-Flash-Next on `saguaro-qfn` (the tree in `engines/qfn`, imported wholesale from Strata at `4f780fe71`,
2026-11-19; everything after that is built on top of it here). It is served by the batch-protocol driver
`serve/qfn_engine.py`, which is the source: a driver feature is made there directly.
Settings sit in three places: the engine's args (the config's `"args"`), the engine's `SAGUARO_*` env (the config's
`"env"`) and the server's config keys. The full switch tables are in [SETTINGS.md's QFN section](SETTINGS.md#qwen38-flash-next-saguaro-qfn);
this section is the feature list — every feature, switch and behaviour, how it works in one line and where it came from.

> **Sources note.** The plan names the live config `/opt/llm/saguaro/configs/Qwen3.8-Flash-Next-UD-Q4_K_XL.json`; it
> lives outside this worktree and could not be read. Its tuning is mirrored in-tree by `tools/qfn_fit.py`
> (`T4_ENV`, `T4_ONLY_ENV`, `GENERIC_ENV`, `PASCAL_ENV`, `SPLIT_ENV`, `TOPOLOGY_ENV` — "the live configs' T4 tuning
> env", `tools/qfn_fit.py:85-134`) and `saguaro.py`'s `write_config_qfn` (`saguaro.py:9313`). Every arg/env key those
> write is covered below. Features that arrived with the Strata import carry the import commit plus the file where
> they live.

### Prompt reads

- **Batched prompt reads, auto chunk sizing** — `--prefill CHUNK|auto`: the largest chunk up to 8192 whose buffers the
  expert cache can lend (`auto:16384` / `auto:32768` / `SAGUARO_PREFILL_AUTO_MAX` allow bigger) — SETTINGS.md args;
  `engines/qfn/src/program/`.
- **Equal chunks, no short tail** — `SAGUARO_QFN_EVEN_CHUNKS` (on): a prompt longer than one chunk reads in n equal
  chunks (256-token tile) instead of full chunks + a short last one; a last chunk below 1024 tokens moves only its own
  routed experts — PF1, `3be55513a`, `prefill_plan.hpp` (+ `prefill_plan_test`, `796c742a6`).
- **Read heartbeat (RHB)** — `rid= stage= done= new= reused= pass= ms=`, at most one line per ~1 s per reading
  request, from host points — `8477e8189` (engine, `read_progress.hpp`); the driver parses it into `read_live`
  (solo + per slot) `a07c6ed53`; `/metrics` carries each reading chat's state every second `2982523b4`.
- **Read progress per request, in real terms** — every read line carries the read's own tokens and ms `4d9e61a2a`;
  the figure is one per reading request, shared by every host point of a split read `2683276b2` + `6e54f3afa` (U5b,
  `read_progress_test` `7c98aac0e`).
- **Reads beside decoding slots (slot admit)** — `SAGUARO_SLOT_ADMIT`: an admission's prompt reads into its slot
  beside the decoding slots (`slot_admit=1`; the slot drafter's stream takes the highest priority so reads never
  delay the drafts); `_MULTI` runs more than one queued read at once, `_CHUNK` lends at most N tokens (the T4 setups
  run 4096) — SETTINGS.md; the admission takes the deepest source the solo path would take `d300182f6` (P125v), the
  admitted line says what was reused and from where `91f4ee06e`, `INFO slot_keepread=1` rides with it `d442f0169`.
- **Read yield (give way to a waiting text request)** — `SAGUARO_READ_YIELD` (needs `_MULTI`): beside-reads go in
  `_CHUNK`-token pieces (2048), the one with the least left first (starve guard `_STARVE_S`, 20), and at a piece
  boundary give way to a waiting text request, held in their slots with the loan kept — SETTINGS.md; the beside-read
  breakdown line `9ee21f8ca`.
- **Read turns** — `SAGUARO_READ_TURNS` (default on with CUDA and on the Mac, with experts read from the
  GGUF file): where the slots wait for a prompt read, the read stops at a chunk end while an answer runs, the answers decode for a turn, and the read goes
  on; its chunks are sized to about 2 s meanwhile — SETTINGS.md.
- **Batched SSD reads** — `SAGUARO_BATCH_READS`: one batch carries the experts several queued prompt reads all want
  (≤ `_MAX` segments per read, default 4, kept 2..16); `_FAST` (512) treats a short read as urgent;
  `_DECODE_WINDOWS` (2): while slots decode beside the reads, decoding takes turns for N windows between read
  boundaries (`_DECODE_SHARE` 0.3, bounded by `_DECODE_MAX_MS` / `_DRAIN_MS`) — SETTINGS.md.
- **Fast lane** — `SAGUARO_FAST_LANE` (default on with one group of slots): a read of at most `_FAST_LANE_MAX` (96) tokens
  runs through its group's windows as all-kept rows, so a short request decodes from the next window; the limit is
  context-aware past the max (rows × measured lane ms/row under the prompt's share) `339c7d360` — SETTINGS.md.
- **Pipelined MTP across slots** — `SAGUARO_PIPED_MTP`: a group's window carries each live slot's token plus its MTP
  drafts while at most `_MAX` (2, 0: never) conversations decode; `_DRAFTS` per slot and window — SETTINGS.md.
- **Layer pause** — `SAGUARO_LAYER_PAUSE` (on): a prompt read a priority cut (or a cancel) catches mid-chunk finishes
  the current LAYER, keeps that chunk's residual rows with the conversation and ends as a cut read; the next request
  of the same prompt goes on at the saved layer — P125j `56755db44` (+ `layer_pause_test.cpp`), armed ONLY at the
  read that captures it `500517c39`; covers `--batch` and the concurrent reader thread since P125m `b1eb4ed3f`; a
  read resumed inside its newest paused chunk runs that chunk's layers from the saved point `3e9d81676` (P125x).
- **A stopped read keeps what it read** — a cut/cancelled batch read keeps its deepest state live and the engine goes
  on — G10 `b6c8946d1`, the driver books a kept batch read `978917f01`, a mid-run cancel restores its deepest
  checkpoint before keeping `870dc9960`, refused checkpoints return to the pool `537552230`, the queued-phase keep
  wait and spill ride on `slot_keepread` `e65493d88`; a parked paused read survives every release — P125x
  `a6dd3a7ec`, a refused park of a paused read moves the pause rows into the image `acad11587`.
- **Read-prefix keep** — `SAGUARO_KV_PREFIX_KEEP`: a read keeps each QSA layer's staged K/V prefix on the card and
  copies only what is new — `e0003152b`.
- **Staging loan** — laid out for the conversation's reach plus a quarter's headroom so a growing chat does not
  re-lend `06589cc4d`; coverage asked of the conversation being read `d72f04e32` (P124q); a queued run sizes its one
  shared loan from the largest elastic need `6a724e108`.
- **A refused read fails its request, not the engine** — `e5946d15a` (P124q, with the drain-before-answer blocker
  `c20741fd0`), a refused SOLO read too `962de83cc`, a RAM-refused read returns instead of livelocking `aeb80e5cd`
  (P125t, test `e0c7193c0`); the refusal texts are named constants `d4a3a54bc`, pinned `e8c0f3244`.
- **Verify timeout (#267) ends the request, not the engine** — a drained timeout ends the request `652b1cd63`
  (P124x rule d); the escalation names which side stalled `8b08f1c51` (P124s), `d84913f32`.
- **Turbo, live and per request** — a request carries `turbo {"drop": N, "skip": tier}`: drop keeps a row's 10-N
  heaviest picks renormalised as the router does `08d672eda`; a dropped pick costs nothing `001448168`; skip=ram live
  (a pick not resident in VRAM) `34bea2c04`, skip=ssd by the RAM tier's own fact `99cbd9f79`; skip keeps the
  residency learning (a per-card skip_usage table) `7cfb2cd32`; one counter line per request `96b818b84`; the wire
  values fixed `2519feb13`, `c7967c42c`, `443af911f`, `f467a5848`, `b559abcdd`; per-request Turbo end to end
  `d79062341`, its routing fix in the generated source `936183783`, slot stages carry it `c03451d13`.
- **CPU lane / PCIe share** — `--pcie-frac` (the share of the RAM-tier experts computed by the GPU over PCIe; a lone
  GPU refines it in its first decode windows), `--pool-workers` / `--pool-cores` / `--pool-affinity`, `--host-core`,
  `--aux-cpus` — SETTINGS.md; Pascal takes the CPU prefill share up to 3072-token chunks by default `dd590ad4f`.
- **MMQ int8 prompt kernels** — `SAGUARO_MMQ_KQ` (on by default since PA9, `=0` the FP16 path): the K-quant experts' prompt products through llama.cpp's MMQ int8
  kernels instead of the FP16 dequant path (the `saguaro_kq` library beside the engine; other rounding — changes the
  answers), `_LAYERS` picks layers; `_DIRECT` reads the resident experts in place in their cache slots (bitwise the
  same as gathering; `2`: the guard layout A/B); `_KTAIL` skips a row's padded zero tail; `_SWIGLU_Q8` fuses SwiGLU
  into the down product's q8_1 quantize (changes the answers) — SETTINGS.md; the HIP parity test `1bc41fa7f`.
- **Short reads** — `SAGUARO_SHORT_READS`: a layer split's stages take the idle CPU pool too, for staged chunks of at
  most 3072 tokens, while no slot decodes — SETTINGS.md.
- **NUMA placement of the read path** — `SAGUARO_NUMA_PLACE` (the experts' RAM copies and the prompt buffers on the
  GPU's NUMA node; `bind` also pins the reading threads), `SAGUARO_NUMA_POOL` (the CPU pool's workers split across
  nodes, tried where there are 2+) — SETTINGS.md; `TOPOLOGY_ENV` in `tools/qfn_fit.py`.

### Decode and drafting

- **Batch slots** — `--batch N` / `--slots N`: up to N requests decode together, each slot a full session on its own;
  `--batch-mtp`: each slot also verifies one MTP proposal per window; `--batch-groups G`: the slots in G groups
  pipelined through the split's GPUs — SETTINGS.md; the server writes `"parallel"` as `--batch`; above 8 the
  eight-row windows carry more with `--batch-mtp`; the verify batch is bounded by what its slots have actually backed
  `ae4391f3e` (P124w, `batch_rows_test` `98f8c6094`).
- **MTP drafting** — `--mtp DIR`, `--spec N` (3 on the T4 configs), `--spec-min-p` (0.5-0.7 written), `--mtp-max-t`;
  prompt-lookup drafts (`--suffix-draft`) grow the window — SETTINGS.md; a GGUF that carries an in-file NextN block
  runs it as the drafter `db2e65562` (CYBER-FROST blk.48); `INFO mtp=` so the Monitor shows MTP drafting `65f5d8134`;
  the config's `"drafting"` key: `auto` / `mtp` / `dflash2` / `off`, an unappliable choice starts the MTP and leaves
  the reason in `/metrics` (`drafting_note`) — SETTINGS.md config keys.
- **Decode CUDA graphs** — the token/verify windows replay as captured graphs (TokenGraph); a stale graph re-captures
  instead of ending the engine `0378df758` (P125z2 FIX-FIRST 6); a deferred (or last) batch window recaptures its
  commit graph when another window's host grow dropped it `5682969af`.
- **Batch stats** — QFN under `--batch` reports its per-window VRAM hit etc. `0ba83823b` (+ `serve/test_batch_stats.py`);
  the `"batch_telemetry"` config key / `SAGUARO_BATCH_TELEMETRY` prints the engine's per-window batch telemetry.

### Memory and K/V

- **Expert cache, adaptive** — `--expert-cache N|auto` (the free VRAM less the reserve), `--expert-profile FILE`
  pre-loads the VRAM tier in the profile's order (tools/make_profile.py), `--expert-profile-save` saves what the
  adaptive tier learned at QUIT / every 10 min — SETTINGS.md; a loan lands the adaptive round's pending swaps first
  `1b7b183ea` (#879); `SAGUARO_XCACHE_VERIFY` checks resident experts against their source blobs `518498679`.
- **VramLive / elastic VRAM** — `--vram-elastic` + `--vram-segment-mib` (512): the expert cache in segments, so
  `POST /v1/vram` gives VRAM to other programs between requests and takes it back — SETTINGS.md; the live beat
  publishes it `b17004235`, stopped before teardown `86ebd9c0d`.
- **K/V formats** — `--kv fp16|int8|q4_0|k8v4`: int8 half the VRAM (the model card's own choice), k8v4 exact INT8 K
  plus rotated Q4_0 V, q4_0 both rotated 4-bit; any of them rounds the attention differently than fp16 — SETTINGS.md.
- **KV streaming** — `--kv-resident N` (the setup writes 32768): N cells of each attention layer in VRAM (min 20480),
  the whole K/V in pinned RAM, the freed VRAM to expert slots — SETTINGS.md; the host copy grows with use, not
  `--max-context` `747fe1908` (P124e), the batch slots' and drafters' too `b910fa1ab`; a grow makes room BEFORE it
  pins `4a18bdbd4`; the growth sizing is a unit-tested helper `ee8e3dc89` (`kv_host_growth.hpp`); a grow's line
  carries the milliseconds `9d452f5c4`.
- **Elastic VRAM pools (solo session)** — `SAGUARO_KV_VRAM_ELASTIC` (on): the solo session's VRAM pools and pooled
  keys grow with its context (`session_vram_fit`) instead of being carved for `--max-context` at load — `d47ab4634`;
  one fit grows and gives back both halves `6174c6abb`; the follow pools (page table, indexer's pooled keys, block
  scores) `f330df376`; entries made on map `d49bedb40`.
- **Elastic batch slots** — `SAGUARO_ELASTIC_SLOTS`: the slots' sessions hold their VRAM as growable pages filling
  with the conversation (budget `_MIB` 1024 MiB a card, steps `_STEP` 4096 cells) instead of carving every slot's
  whole `--max-context` at load; `_GIVE`: the expert cache gives the slots room from below its prompt loan and takes
  it back; `_IDLE` (+ `_IDLE_S` 120, the T4 setups run 300): a slot idle that long parks its conversation and hands
  its VRAM back (`BIDLE`) — SETTINGS.md.
- **VMM growth everywhere** — every growth-time VRAM allocation takes room from the expert cache BEFORE mapping
  `e758a5b07` (P124e r7); the give path runs on the file expert tier too `ec68da4a8`; a mapping failure names the
  driver call that refused `a83743418`; the cache giving its chunks back says so `374bac012`; the four elastic grow
  paths hand taken chunks over `7c42be546` (a double-release fixed `fec15b0cc`); tests `vmm_grow_test` `f8f6ff2c0`,
  its give-way order for each growth allocation pinned `0434ba69d`.
- **Resident budget rules** — the resident tier keeps a real margin beside it `624f95f58` (P124x rule a,
  `resident_policy.hpp`); the expert cache sizes against the engine's own paging floor `1c190a03a` (rule b,
  `vram_policy.hpp`; knob `SAGUARO_VRAM_RESERVE_FLOOR` `29fed29e2`); swap in use voids the parks' own-RAM credit
  `c54ba610d` (rule c); the margin counts the K/V the host copies COMMIT, never the `--max-context` ceiling
  `1dc74054a`; the reserve stays at least 1024 MiB `bfa290a42`.
- **RAM pressure order** — under RAM pressure the expert RAM tier gives back its coldest experts BEFORE a parked
  conversation is dropped `ec66d35d8` (P125y); the give-way is measured against the HOST `1f81a2392`; the P124x swap
  bar reads MOVEMENT, not the level `74aeecd34`.
- **Free-RAM floor** — defaults to 16 GiB or an eighth of the host's RAM, whichever is less `63ca2b293`.
- **Partial pinning** — `SAGUARO_PARTIAL_PIN` caps the paced complement's registration `adec69b88`; automatic with
  the elastic K/V host copy `f8ab034eb`.
- **Pinned memory** — 4 KB pages for the resident pool by default since PA9 (`SAGUARO_NO_LARGEPAGES` on: the
  large-page attempt and the `MADV_HUGEPAGE` request are what #771's 432 s start and #2126's compaction stall
  describe; `=0` asks for them); an mlock failure names what it hit `bbf211719` (P125q, `lock_resident_ranges`).
- **Verification knobs** — `SAGUARO_KV_VERIFY`: a place's K/V fingerprint tracked across moves `518498679`.

### Conversations

- **Prompt cache** — `--prompt-cache N` (6; ~118 MB of RAM each), `--prompt-cache-every N` (checkpoints every 16384
  fresh prompt tokens) — SETTINGS.md.
- **Checkpoints spread** — `SAGUARO_CKPT_SPREAD` (0, off; N tokens turns it on): the newest two message starts AND one every N
  tokens back to the START (the slot, the parked images and the session files all carry them), so a prompt that
  diverges anywhere re-reads at most ~N tokens instead of the whole conversation `23b686bb4` (Q11); the two automatic
  session-dir writers carry the spread set `b7815aa55` (+ `2a01943a0`), the appending file (format v3) carries it
  `1449ebea9`, `spread_keep` anchors ordered `de7d6c529`; a 50K+ prompt reusing less than half of its deepest match
  says so `179450860`; doc nit `129cb2160`. (Older form: `SAGUARO_SLOT_GRID` distance buckets, replaced.)
- **Session files** — `--session-dir DIR`: one appending file per conversation (format v3, `*.sessionlog`), written
  in the background 2 s after parking and appended to as it grows `f275b54fb`, `759f2ff7d`; the log's validity rules
  `5db154103`, `33d882865`; a file the writer is extending is not deleted as superseded `26b8ea183`; a re-park keeps
  the park clock `5a811128f`.
- **Turn saves** — `SAGUARO_TURN_SAVE` (on): a conversation's finished turn is appended to its session file in the
  background without parking it `7826afcc6`, `cd781388b`; a reply the server continues leaves its turn checkpoint as
  the file's resume point `4f8ba1627`; turn saves as plain lines and in `/metrics` `c8819a765`; the draft layer rides
  with `mtp_first` `310ddbdd3`; a slot skips the main turn save only when its own save will `6a17c52f2`.
- **Park in RAM** — `--conversation-cache-mib N|auto` (auto: the parked share the live K/V's pool of positions and
  leave when RAM runs short; `SAGUARO_PARK_MIB=auto` wins) `9e54f92e4`; `--conversation-cache-slots` (4, 64 with
  auto), `-min-tokens`, `-min-free-mib` (2560); the release policy `park_policy.hpp` `fbe5cb78e` (+ tests `b1277aa58`,
  `568c15a16`); park-fast `SAGUARO_PARK_FAST` (on: no zero fill, threaded host copies from 4 MiB, parallel
  checkpoints) `62200d92d`; a park adopts its turn save's running-state copy instead of copying the same bytes
  `175e4a8f1`, `b3166e0ff`; park/restore waits only for its own bytes `6c856de6c` (P125k, wait-set tests `4cdf20c9a`);
  the park's lost seconds are timed `0c8d5a6f6`.
- **Restores never stall the others** — the admission restore runs on a dedicated thread (`jp->setup =
  std::thread(...)`, `engines/qfn/src/program/generate.cpp:19123-19172`: a restore waits for the devices, which may
  be reading another admission's piece) and a background preloader warms sessions (`--session-dir-preload`,
  `SessionDir::preload_loop`, `engines/qfn/src/core/session_dir.cpp:127`, `:531-563`) — the only engine whose
  restore never stops the serve loop (a4 S3.1).
- **Disk ordering** — with a session folder a parked conversation never leaves RAM before its file is COMPLETE
  `5f91ad6bb` (P125y c3); a spill or turn save whose RAM preflight refuses writes the deepest checkpoint alone and
  logs one line (SETTINGS.md `SAGUARO_CKPT_SPREAD` row).
- **Exit-time saves** — `--session-dir-exit-s` caps the engine's exit-time session save `a1329b684` (P125d); since
  1.3.2 (issue #4) it defaults to auto (what is left to write over the measured write rate; the config's
  `"exit_save_timeout_s"`), the exit writes straight to disk instead of parking first, and the server waits the
  announced budget plus the memory's release instead of a fixed 15 s; `SAGUARO_SHUTDOWN_S` (15 s) is the wait before
  the engine announces it `b3acbff1c`; every shutdown wait prints where it is `293980bf9`.
- **Slot keep / solo routing** — there is no solo routing any more: every request goes to a batch slot from its
  first token (`f6e06677cf`, PLAN-solo-mode-flag), and a slot that is the only active one decodes at solo speed in
  place — its window the MTP drafts that clear `--spec-min-p` or a copy of earlier text, shared out when a second
  conversation arrives (`window_plan.hpp`). Its prompt is read into that slot, and a conversation saved in RAM or on
  disk is restored into it (`SAGUARO_SLOT_ADMIT`, on), so nothing is copied after the read. `SAGUARO_SLOT_SOLO` (on):
  the main context's outgoing conversation is not parked when a batch slot holds it and the request only rewinds its
  own reply `7f5ffc989`. (`SAGUARO_PARALLEL_SOLO` is retired with the split: a lone slot decodes at solo speed in
  place, so there is no going back to a solo path to switch between.)
- **Wrap spill** — `SAGUARO_BATCH_WRAP_SPILL`: the tokens run past a budget's stop join the wrap-up under
  `--batch` — SETTINGS.md.
- **Message-boundary checkpoints** — `SAGUARO_CACHE_MESSAGE_BOUNDARY`: the turn checkpoint an admitted read takes
  also lands on a message boundary inside the turn — SETTINGS.md.
- **Admission copy direct** — `SAGUARO_SLOT_COPY_DIRECT`: an admission copies the session's state GPU-to-GPU across
  the split's stages instead of the checkpoint image's host round trip (~40-90 ms per admission on a 4-card split) —
  SETTINGS.md.
- **Crash handling** — a fatal signal prints the engine's stack to its log `3b94f71dc`; a crash mid-load shows a page
  with the engine's exit code and its last ~20 log lines, load-again / last-good `b99538ed5` (P125m part 3); a sticky
  device fault names itself once and exits — no zombie engine `7c96adf64` (P125z, `SAGUARO_FATAL_EXIT_S` override
  `294b96d1b`); the weight arena waits for a just-exited process's memory `36876f923` (I1 5); stale session `.tmp`
  files a killed server left converge `1691601cc` (I1 4).
- **Session-state race hardening (P125z2)** — the reader gate is re-entrant per thread `7c42be546`, the stale-epoch
  check runs inside the gates at every replay/launch entry `2395e22c5`, the session captures stamp `host_epoch` at
  entry `177b283fb`, no host-gate guard spans a synchronize `40f882779` / `db82e4a8f`, the prefill path's host-copy
  reads enter the gate too `6e6efd1d9`, `host_ring::dump` is async-signal-safe end to end `2183b5c61`, an ordinary
  epoch bump no longer ends the process `7526509e1`, the restore-refresh writers are gated `bb04a0d07`,
  `host_gate_test.cpp` + `host_ring.hpp` committed `549c2e38d`, the review rounds' nits `23d24a97d`, `80808dc08`,
  `25cbcdfc9`, `9a50e8678`, `958440e43`, `42f6c077b`, the report `573c2c356`, `902f72f51`.

### Several GPUs

- **Layer split** — `--layer-split A,B,C` (the server adds it from `"layer_split"`, `auto`), `--split-skip-if-fits`
  (an auto split runs on the first card alone when it holds everything), `--trim-stage-weights` — SETTINGS.md; the
  planner in `tools/qfn_fit.py` (`stage_bounds`, `layer_split`, `proportional_split`, `card_min_gib`, `ram_min_gib`,
  `best_gpus`, `equal_group`).
- **Pipelined groups** — `--batch-groups G` + `SAGUARO_PIPED_MTP`: the slots pipelined through the split's GPUs —
  SETTINGS.md.
- **P2P handoff** — `SAGUARO_P2P_HANDOFF` (1: a stage boundary whose writer can reach the reader's VRAM hands off
  peer to peer instead of through host memory; 2: the prompt path's chunks too) — SETTINGS.md.
- **Stage serve** — `SAGUARO_STAGE_SERVE`: each stage of a layer split gets its own CPU expert pool on its GPU's NUMA
  node and its own Drive; with pipelined groups one pinned thread per stage serves its doorbells (`split`: the
  earlier always-own-pool form) — SETTINGS.md; `SPLIT_ENV` in `tools/qfn_fit.py`.
- **Prefill pipe** — `--prefill-pipe R`: size the prompt chunks so the stages read at once — R is this PC's b/a in
  tokens; `auto[:SEED]` (the setup's default on a split since 1.3.2) measures it from the engine's own prompt reads
  and saves it beside the expert profile; `1` only evens out the buffers' chunk count — SETTINGS.md.
- **Peer device** — `--peer-device N`: a second GPU as an adaptive expert-cache tier over P2P (it also computes its
  experts' prompt rows); not with `--layer-split` — SETTINGS.md. Since 1.3.11 the setup writes it on a two-card
  NVIDIA box with mismatched cards (the smaller card's VRAM under 60 % of the larger's, the larger holding its
  non-expert load plus a real expert share, `tools/qfn_fit.py`'s `peer_pair` / `peer_holds`): the larger card every
  layer and the experts that fit on it, the smaller an expert-cache tier — measured +39-44 % prompt reads on a P40 +
  GTX 1080 pair; `"no_peer": true` keeps the layer split.
- **Replicas** — `"replicas"`: N data-parallel replicas, one engine per card group, each with its own log and CPU
  cores (`"replica_cpus": false` drops the pinning, `"replica_load_tokens"` is the load the balancer weighs) —
  SETTINGS.md.
- **VRAM lines per card** — `--serve` prints a VRAM line per CUDA device it uses (the Monitor's format,
  serve/gpu_map.py: weight arena, native projections, head, session state, `--batch` slot sessions, expert cache,
  MTP drafter, layers; `act` besides the named parts; remote/peer expert cards get a line) `b5f4c45f7`; the K/V
  budget fields ride every line `a3d9fb60a`; the lines follow the cards when bookkeeping says a split moved `eb091d70c`.

### Pictures

- **Vision tower** — `--vision`: the engine answers GENI requests whose embeddings come from the picture encoder
  (`vision-qfn`); the server writes it when `"vision"` names an encoder — SETTINGS.md; the driver's own header lists
  the vision encoder among what it owns (`serve/qfn_engine.py:1-4`).
- **Elastic encoder, VLEND / VRECLAIM** — CUDA0 lends the picture encoder's VRAM while the batch slots decode (the
  engine's INFO says `vision_lend=1`; `VLENT free_mib= cache_mib=`; `VRECLAIMED cache_mib=`; an engine without
  `vision_lend` keeps plan 1's `vram_reserve` path) `0f75be496`; the idle stop in two — the VRAM goes back at
  `elastic_idle_s` (30 s by default) and the cheap restart follows `f9b11d663`; `--warmup-lazy` warms up at the full
  size after the first picture instead of before READY `c5e122bd5`; a pending VLEND/VRECLAIM no longer waits for a
  quiet CUDA0 — the next window boundary holds back card-0 windows and runs the give `d7789c322`; the pause fires
  under piped MTP `a1bd5cf6e`; VLEND is read by the stdin reader thread, not the serve loop `425607d6f`; log lines
  place the wait `bef100558`; a pending lend pre-empts a long prompt read at its next piece `40eb08257`.
- **Pictures on every 1-4 T4 layout** — the elastic encoder starts on VRAM the engine lends it and there are exactly
  two lend paths — `c38fc4e80` (U7 step 4).
- **Vision config keys** — `"vision"`: `"exe"` / `"mmproj"` / `"model"` (the files it reads), `"gpu"` (true: on its
  card with ~700 MiB of the engine's VRAM kept free for it; a card number - `--vision-gpu N` at the setup - runs the
  encoder on that card alone, resident, its VRAM coming off that card instead of the model's own; false: on the CPU),
  `"resident"` (the encoder runs beside
  the model and holds its VRAM, instead of the on-demand start that lends the tail of the expert cache; Metal is
  always like this), `"threads"` (CPU encode), `"max_tokens"` / `"min_tokens"` per picture (1024 GPU / 300 CPU
  defaults), `"no_flash_attn"`, `"elastic"` (start with the first picture, stop `elastic_idle_s` 30 without one,
  `elastic_mib` 2048 lent by the engine's expert cache, weights kept file-cache hot for `elastic_keep_s` 600; needs
  `"vram_elastic"`) — SETTINGS.md.
- **Vision ready waits** — `SAGUARO_VISION_READY_S` / `SAGUARO_VISION_ENCODE_S` (300 each) — SETTINGS.md.

### Server and API

- **Batch protocol** — BGEN / BDONE / BSTOP, the server-side slot admission, wrap spill, session files, the vision
  encoder — the driver's own header (`serve/qfn_engine.py:1-3`).
- **First-class engine** — `engine_kind=qfn`, TIER_SETS.qfn, qfn thinking fields `1c2b09929` (QFN-first T1); the
  program is named `saguaro-qfn` as shipped `0eefe1aa4`, log prefixes "saguaro <part>:" `e082cb94a`.
- **/metrics** — `read_states`: each reading chat's RHB state every second `2982523b4`; the session folder's state
  (saved conversations, files, bytes on disk) `40cbc04c7`; turn saves `c8819a765`; the parked conversations' count
  and budget `773d3b3d4`; `kv_bytes_token` / `kv_ram_bytes` — the K/V cost of one position, every engine reports it
  and the UI sizes the context from those, never a constant `c37f47324`; `drafting_note`.
- **STAT lines** — the tier line in solo decode with `promo=` `811f7a93d`; every solo decode path prints it
  `aac993d9d`; `ram_used`/`ram_gb` are what the resident complement holds NOW and the SSD tier is reported `817ed91c1`;
  one pass under `complement_mu_` `7a129ca62`.
- **Context set live** — `QfnEngine.set_context`: reload with a new `--max-context` instead of refusing — the driver
  rewrites its spawn command `6889a7835`; the Settings > Model slider reaches the elastic YaRN 1M with a YaRN hint
  and a cost line `316592573` (C18 step 3).
- **Server config keys** (SETTINGS.md config-keys table, all engines': `exe`, `args`, `user_args`, `cwd`, `env`,
  `log`, `gpu`, `hip_ordinal`, `gpu_order`, `backend`, `arch`, `lib_dirs`, `model_name`, `label`, `aliases`,
  `tokenizer`, `host`, `port`, `api_key` (a list entry may be an object giving that key a default level, a ceiling
  and a label), `allowed_hosts`, `trusted_proxies`, `cors_origins`, `allow` (CIDR lists; loopback always in),
  `priority_idle_s`, `trusted_origins`, `max_queue`, `queue_timeout`, `idle_unload_s`, `pin_model`,
  `min_free_vram_mib`, `parallel`, `drafting`, `layer_split`, `split_skip_if_fits`, `no_peer`, `vram_elastic`, `pool_cores`,
  `reasoning_effort`, `reasoning_budget_tokens`, `sampling` (+ `strata_tune`), `repeat_stop_tokens`,
  `reasoning_loop_recovery`, `reasoning_close_retry`, `answer_room`, `fit_max_tokens`, `tool_call_recovery`,
  `anthropic_thinking`, `codex_thread_titles` / `codex_compaction_cache`, `env_to_user`, `effort_position`,
  `images`, `prevent_sleep`, `lazy_load`, `engine_ready_s`, `engine_silence_s`, `batch_telemetry`, `event_log`
  (+ `event_log_days`), `log_time`, `api_monitor`, `telemetry_read_key`, `open_browser`, `replicas`,
  `expert_profile_save` (+ `_every`), `slot_save_path`, `before_load` (+ `_timeout_s` / `_ignore_failure` /
  `_strict`), `vision`).
- **Server env** — `SAGUARO_ADMIT_SHORT_FIRST` (short requests take the control lines first; a long one counts as
  short once it waited `_MAX_WAIT_S` 30), `SAGUARO_KEEP_LEFTOVERS`, `SAGUARO_REQUEST_LINES`, `SAGUARO_BATCH_TRACE`,
  `SAGUARO_MAX_BODY_MIB` (256), `SAGUARO_HTTP_BACKLOG` (256), `SAGUARO_ENGINE_NICE` (+5 on a built-in Radeon APU
  desktop), `SAGUARO_LOG_TIME` (on), `SAGUARO_ENGINE_STALL_S` (90: a frozen engine is ended and restarted),
  `SAGUARO_START_RETRIES` (3: a ROCm `hsa_exception` death is retried),
  `SAGUARO_NO_ACQUIRE`,
  `SAGUARO_REQUIRE_SIGNED_COMPONENTS` (+ `SAGUARO_UPDATE_TRUSTED_KEYS`),
  `SAGUARO_HIPBLASLT_TABLE`, `SAGUARO_HOME` /
  `SAGUARO_PROFILE_DIR` / `SAGUARO_INSTALL_DIR` / `SAGUARO_RUNTIME_DIR` / `SAGUARO_STATE_DIR`,
  `SAGUARO_COMPONENTS_DIR` / `SAGUARO_ENGINE_BACKEND`, `SAGUARO_SYCL_BIN`, `SAGUARO_LIFELINE` /
  `SAGUARO_RUNTIME_PROFILE`, `SAGUARO_API_KEY`, `SAGUARO_ALLOW`, `SAGUARO_ENGINE_READY_S` —
  SETTINGS.md env table.
- **Dropped settings** — `SAGUARO_BATCH_READS_OVERTAKE` and `SAGUARO_PARK_STAGING_MIB` are set in some live configs
  but read nowhere any more (SETTINGS.md note — droppable at the next edit).  1.4 deleted thirteen more names (the
  four behaviour-changing ones pinned to their defaults, nine read nowhere; SETTINGS.md's note and the CHANGELOG's
  1.4 section name them, and a start whose env or config still carries one says so).

### Setup and fit

- **The fit** — `tools/qfn_fit.py`: the quant ladder (gsq-iq3_s … ud-q8_0, cyber-frost-q5_k_m), `resident_budget_gib`,
  `page_cache_tier`, `kv_vram_gib`, `dense_gib`, `kv_resident_gib`, `yarn_scale`, `kv_pinned_gib`, `stage_bounds`,
  `card_min_gib`, `ram_min_gib`, `unsupported` / `comfortable` / `slow_why`, `equal_group`, `layout_env`;
  `saguaro.py`'s `write_config_qfn` (`saguaro.py:9313`) writes the config from it.
- **The live T4 tuning** — `T4_ENV` (SM75_PERF/STACK/Q8G, KQL=3, …), `T4_ONLY_ENV` (ARGMAX_ROWS_SM70, GDN_KEYHEAD —
  only where every card is cc 7.5), `GENERIC_ENV` (PARK_FAST, ELASTIC_SLOTS, ELASTIC_SLOTS_GIVE, …), `SPLIT_ENV`
  (STAGE_SERVE, PARALLEL_LOAD, P2P_HANDOFF, …) + `SPLIT_ENV_QUANT`, `TOPOLOGY_ENV` (NUMA_PLACE) —
  `tools/qfn_fit.py:85-134`; the env's own switch wins over the series in both directions (SETTINGS.md).
- **Contexts** — the setup offers up to the trained 262144 and past it in whole 64K steps to 1048576 on the elastic
  YaRN (`--rope-scaling yarn`, `--rope-scale` the chosen max over 262144, `--yarn-orig-ctx 262144`,
  `SAGUARO_YARN_ELASTIC=1`); past the trained context the setup says what a choice costs (~12.7 KB of pinned RAM a
  context token a conversation in INT8; a context × answers-at-once whose K/V exceeds the RAM is refused) —
  SETTINGS.md "Long contexts".
- **Elastic YaRN** — on by default for a YaRN config since PA9 (`SAGUARO_YARN_ELASTIC`; `=0` the always-YaRN run): a conversation reads plain RoPE until a request of it passes `--yarn-orig-ctx`
  (`SAGUARO_YARN_ELASTIC_THR` overrides), then reads the YaRN table; short chats never feel the extension (their
  tokens differ from an always-YaRN run's by design) — SETTINGS.md.
- **Speed calibration** — `--calibrate` measures the PC's b/a for `--prefill-pipe` — SETTINGS.md.
- **CYBER-FROST-3.8-PS** — the family's `cyber-frost-q5_k_m` quant (peasantsmith's 112.5 GB GGUF, pinned by
  `tools/qfn/download.json`): the drafter built from the in-file NextN block (`tools/mtp_from_gguf.py`), the model's
  own template (thinking always on, effort = reasoning effort: xhigh/medium/low, `none` closes the block), the base
  model's mmproj for pictures (kept byte for byte), card defaults temp 1.0 / top-p 0.95 / top-k 20 — SETTINGS.md
  "CYBER-FROST" section; `db2e65562`.
- **AMD setup** — `--model qwen3.8-flash-next` on AMD, `saguaro-cyber-frost-hip.json` `4307a88f5`;
  old-engine configs rewritten for `saguaro-qfn` once, keeping context/port/sampling/model files (SETTINGS.md).

### Hardware tuning

- **Turing (sm_75) series** — K1: the bitwise arch-kernel switches default ON on a compute-7.5 card `24ee93d3b`
  (`sm75_series.hpp`, mirroring `sm120_series.hpp`; `SAGUARO_SM75_PERF=0` turns the series off, `SAGUARO_EMULATE_CC=75`
  lets a 75-virtual build run it), the CPU default table pinned by `sm75_series_test` `a0946ae57`. The members, each
  with its own switch that wins over the series in both directions: `SM75_STACK` (sets ADAPT_NOWAIT=1, ADAPT_LAG=2,
  SIDE_MIXER=2, ATTN_DAILY=1, QSA_ROWS=1, KQ_SPLIT=1, EXPERT_V2K=1, SM75_Q8ROWS1=1, MMQ_DIRECT=1 unless set by hand), `SM75_Q8G`
  (Q8_0 GEMVs at 2-8 columns on the Turing row kernel; `_ROWS` 2, `_MIN_OUT` 2048), `KQL=3` (K-quant and Q8_0
  experts' rows staged into shared memory before the dots; `_GU_P` / `_D_P` / `_WARPS`), `GDN_KEYHEAD` (the sm_80+
  GatedDeltaNet recurrence kernel on sm_75 with plain copies), `ARGMAX_ROWS_SM70` (sm_8x's one-block greedy argmax
  in `sample_tokens`), `ATTN_V3` (INT8 decode attention on the reduced-shuffle kernel — pure SIMT FP32, same tokens),
  `SELECT_SM75` (tiled sparse-attention block scores — changes the answers; `_TPC` key tiles per CTA) — SETTINGS.md
  Turing table.  K3: `MMQ_DIRECT` — the prompt MMQ reads resident experts in their cache slots instead of through a
  per-chunk gather (bitwise the gathered MMQ; `=2` the A/B reference) — joins the table on a compute-7.5 card; the
  live 4x T4 configs have set it through their env since 11-13, and a build without `SAGUARO_MMQ_TAB` ignores it.
- **Volta (sm_70)** — `SAGUARO_SM70_TABLE` (on): PR 1401's three exact paths — the expert rows' shared-memory layout
  (mode 8), the interleaved multi-column GEMVs (`mmvq_il_parity` bitwise), the GR fast path ("V100-SXM2: 50.9 -> 46.7
  us a read at T 1, bitwise") — SETTINGS.md.
- **Pascal (sm_60/61)** — a supported tier since 1.2.5: the build is arch-driven, the STRATA_EXPERIMENTAL_SM60 gate
  is gone `ea4fe0ecc` (S11); the opt-in exact twins (until `tools/card_tests/p40_sweep.sh` measures them):
  `Q8_SM60` / `MTP_Q8_SM60` (the drafter's Q8_0 head and projections on the Pascal GEMV `67b4a9805`; ON by default
  on sm_60/61 since PA9 - not bitwise, float rounding only, `=0` opts out), `DENSE_F32`,
  `PATTN_SM60` (sm_6x prompt attention without partials `fd9cafe78`; ON by default on sm_60/61 since 1.3.2, issue #4's
  2 x P40 measured reads +4.4-5.8 %), `DOWN_WS` (decode down projection staged in
  shared memory `795497c3d`), `GDN_CHUNK` with an arch gate and an sm_61-sized kkt tile `776675dfd` (the gate asks
  the CARD its opt-in ceiling, not a cc table `8195aa33f`; the rules pinned header-only `95afbc75a`, the test follows
  the new rule `c7e75df67`), `SM61_DEFAULTS` (`nv_default_env()`'s empty scaffold with its own off switch
  `0da6b67b0`), `ARGMAX_ROWS_SM61` `88f467e67`, `SM61_Q8ROWS1` `9e1109d50`, `ATTN_V3` honoured on cc 6.x `e639c9571`;
  a twin that took no effect says so in the engine log `0dce4a14b` (P40a fix 3).
- **BF16 tensor cores** — `SAGUARO_BF16_TC` (1: the BF16 projections — SSM, router, indexer, HC mix, PLE — through
  the FP16 tensor cores on a card that would not by default; 2: force anywhere for tests; the tensor-core sums round
  differently — changes the answers), `_SKIP` (which of indexer/router/ssm/hc/ple keep cuBLAS's BF16 GEMM so the
  selections they feed see the default path's sums) — SETTINGS.md; the live T4 configs carry `BF16_TC_SKIP` /
  `SELECT_SM75` per quant (`t4_env`, `tools/qfn_fit.py:279`).
- **HIP / AMD** — the build on Saguaro's shared hip_compat layer, gfx1201 compiles `c2edfb3d4`; the decode GEMVs'
  warp sum in registers on RDNA (DPP / v_permlanex16, not ds_bpermute), same bits `988154c68`; the nodiscard fixes
  `e3d707bea`; the restore's first-use VRAM guard 192 MiB on ROCm 7.1 `786b49e20`; the MMQ parity test skips the
  trellis ids past GGML_TYPE_COUNT `0c4ac68f7`; measured hipBLASLt kernel tables via `SAGUARO_HIPBLASLT_TABLE` —
  SETTINGS.md.
- **Metal (Mac)** — `engines/qfn/metal` (Strata's Metal engine, imported `312f0320e`), built against Saguaro's QFN
  host code `e98b488d8`, `f2e39c87d`; the streamed arena uses `--expert-profile` and fills its floor slots
  `7ed548c1f`; the decode window's K/V grows with the conversation (lazily backed, as CUDA's elastic pools)
  `821b603ee`; conversation save/restore through the decode window, macOS memory readings, an honest GPU map
  `466962d1b`; the `cudaGetErrorName` shim `805107242`; the `--batch` off-gate's Metal arm `3b0df8469` (MP2: the
  engine said once that several conversations at once were not supported; since then Qwen4 runs up to 3 at once on the
  Mac, Qwen3.8 one); a stale build-metal cache is
  re-configured `f7f654685` (S11). The Mac figures are in [SPEEDS.md](SPEEDS.md); two streaming quants are offered,
  no picture tower and no draft layer there yet ([METAL.md](METAL.md)).
- **CPU** — pool workers/cores/affinity, host-core, aux-cpus, NUMA (above); the engine's threads are named
  saguaro-host / saguaro-pool-N / saguaro-* `aae096007`.
- **Build hygiene** — CMake options renamed STRATA_* → SAGUARO_* with no aliases, one clear refusal `be8aeed53`, the
  old-name guard runs before project() `7958d955b`, the deliberately-kept tuning macros survive `8ce02c940`, three
  stale comments renamed `d2ac2bcae`; settings are SAGUARO_*, not MAYA_*/STRATA_*, no aliases `3e0ef5fd6`; the
  prune: Saguaro uses QFN's engine, its build and the generator's code, not the vendored whole product `f5ec61040`.

## The feature matrix

The union of every feature built in any engine — a feature built for one engine is a row even if no other engine has
it. Columns: the seven CUDA/HIP engines (QFN, which also runs Qwen4, is the reference; see the section above) — the Metal builds have their
own table below. **[contract]** rows are user-visible behaviour every engine should have (the product contract);
**[model]** rows are model-specific (the cell says why or `n/a`). Every `yes` cites a commit or a CHANGELOG
version/section; `?` means unsure — the whole list is at the end of this section.

### Prompt reads

| Feature | QFN (+ Qwen4) | GLM | DeepSeek | MiniMax | Hy4 | Inkling | Ling |
|---|---|---|---|---|---|---|---|
| **[contract]** Chunked reads, auto chunk sizing | yes `--prefill auto`, SETTINGS | yes auto prefill retried against the measured pool `42dba3eab` | yes 4K chunks default multi-GPU (v1.1.48), `--prefill-chunk` | partial — `--chunk` + offline calibration tune the chunk, but nothing sizes it against free VRAM: default 1024, `plan_memory` never sizes the chunk (a4 S2.1: `src/mm3/mm3_model.hpp:29-30`, `src/mm3/mm3_model.cu:2351-2354`) | yes chunked prompts (CHANGELOG 2026-11-21) | partial — `--chunk auto` takes the largest of 8192/4096 that keeps every expert in VRAM, but the default is a fixed 2048 (a4 S2.1: `src/ik2/ik2_main.cu:11327`, `:12023-12050`) | yes chunks keep their expanded keys between them `253fdaec7` |
| **[contract]** Equal chunks, no short tail | yes `3be55513a` (PF1) | yes one GPU too (a split already was), `include/saguaro/program/prompt_chunks.hpp` | yes (always was; now on the shared rule, every tail evened) | yes serve reads + the TP pipeline | yes `forward` + the pipelined body | yes every read path | yes macro-blocks |
| **[contract]** Live read rate (RHB/PP lines) | yes `8477e8189` + `a07c6ed53` + `2982523b4` | yes PP `new_read=`/`read_ms=` lines (a4 S2.7: `src/program/generate.cpp:3547-3554`) | yes PP `new_read=`/`read_ms=` `4e1014576` | yes `fc002158f` | yes `0825e2e63` | yes PP lines with the live bar `8fa8a1cb0` | ? |
| **[contract]** Several reads in flight | yes `SAGUARO_SLOT_ADMIT_MULTI`, SETTINGS | no — one Reader; the others wait in `pending` (a4 S2.4: `src/program/generate.cpp:2863-2868`, `:3727-3731`) | yes `READ_ORDER=arrival` keeps writing while a prompt reads (v1.1.48); the readers take turns on a `read_line` deque (a4 S2.4: `src/ds4/ds4_main.cpp:2279-2286`) | no — `admit` reads the whole prompt inline on the serve loop; one read progresses at a time (a4 S2.4: `src/mm3/mm3_main.cpp:1628-1720`, `:1854-1868`) | no — one conversation at a time (HY4-FLASH.md Limits) | partial — one read pass per turn, FIFO among readers (a4 S2.4: `src/ik2/ik2_main.cu:15068-15070`) | partial — `--parallel` interleaves one conversation at a time (LING.md §8) |
| **[contract]** Read beside decode | yes slot admit `SAGUARO_SLOT_ADMIT`, SETTINGS | yes — the Reader thread plus `SAGUARO_GLM_PREFILL_INTERLEAVE` (a4 S2.5: `src/program/generate.cpp:1257-1264`, `:2863+`); under `--kv-streaming` too — the read takes the sequence's own host copies and residency maps (the engine's opt-out `SAGUARO_GLM_BESIDE_STREAM` is deleted, only "on" remains), the read's own chunk knob `SAGUARO_GLM_PREFILL_BESIDE_STREAM` (SETTINGS) | partial — `READ_ORDER=arrival` (v1.1.48) | yes (nuance) — decode steps interleave between the read's chunks (`gap_ms`); picture prompts are not interleaved (a4 S2.5: `src/mm3/mm3_main.cpp:1321-1323`, `:1752`, `:1769-1787`) | no — one conversation (Limits) | yes — each turn runs one read pass and every writing conversation's token in one step (a4 S2.5: `src/ik2/ik2_main.cu:15068-15070`) | partial — one GPU only, interleaved (LING.md §8) |
| **[contract]** Give-way of a read — a short request overtakes a long one (BYIELD) | yes — read yield `SAGUARO_READ_YIELD` (`_CHUNK` pieces, least-left first, starve guard `_STARVE_S`; SETTINGS) + engine-side `BYIELD <slot>` (`engines/qfn/src/program/generate.cpp:14202`, `:17570-17577`; the driver cuts at `serve/qfn_engine.py:2021`, `:2100`, `:2232`; a4 S2.6) | no — no BYIELD or give-way equivalent found (a4 S2.6) | yes — "a prompt whole in one piece goes ahead of the longer reads", `Model::set_yield` (a4 S2.6: `src/ds4/ds4_main.cpp:2283-2286`, `:2617-2624`; `src/ds4/ds4_model.cu:1263-1273`) | no — a GEN that arrives during a long read waits for the current `admit` to finish its whole read; no give-way (a4 S2.6: `src/mm3/mm3_main.cpp:1854-1868`) | ? | no — no BYIELD found (a4 S2.6) | ? |
| **[contract]** Fair pause of a read (PAUSE) | yes — layer pause `56755db44` (P125j): a cut read finishes its current layer, keeps the chunk's residual rows, resumes at the saved layer | ? | yes — the announced pause is real `7dc8bf368` | yes — fair slices cut with PAUSE, not a bare STOP `8a9667adf` | ? | ? | yes — the announced pause is real `6d8409024` (L2) |
| **[contract]** A stopped read keeps what it read | yes G10 `b6c8946d1` + P125x `a6dd3a7ec` | ? | yes deepest stored state stays live `70464b721`, `2879c3ef6` | yes `READY` announces keepread `87b7f2fce` | yes `87b7f2fce` | yes `87b7f2fce` | ? |
| **[contract]** CPU lane / RAM tier | yes `--pcie-frac`, pool workers, SETTINGS | yes shared CPU-lane pool left unpinned when tight `abdf593b2` | yes smaller CPU-lane jobs `a86309ca7`, ordered affinity `38b94bde8` | yes `--cpu-threads`, SETTINGS | yes CPU lane (SAGUARO_HY4_SUM_PER, SETTINGS-adjacent docs) | yes AVX-only CPU rows (v1.1.74 section) | yes CPU lane `0962546bb` |
| **[model]** Tensor-core prompt attention | yes `SAGUARO_ATTN_V3`, `SAGUARO_BF16_TC`, SETTINGS | yes wmma2 MLA prompt attention, MFMA wave64 twin on CDNA `d4b8712b5` | yes RDNA2 FP16-in/out prompts `eb46e8987` | yes `SAGUARO_MM3_ATTN_WIDE`/`_MSA_WIDE`, SETTINGS | yes 3D matrix heads in one GEMV on AMD `e7d2a4d03` | yes fused attention on Turing (one-tile form, CHANGELOG 2026-11-23) | ? |
| **[model]** MMQ int8 prompt kernels | yes `SAGUARO_MMQ_KQ` (+`_DIRECT`/`_KTAIL`/`_SWIGLU_Q8`), SETTINGS | yes — MMQ prompt path with the a3 row-table pad fix, IDS_PAD=512 (a4 S4.2: `include/saguaro/prefill/moe_mmq.hpp`) | yes expert MMQ incl. IQ1_S `c7180b32d` | n/a — excluded from the MMQ section (a4 S4.2; the latent hy4 copy stays behind `MAYA_DS4_IQ_ONLY`) | yes (HIP scratch row table pad `5d4e62ef2`) | n/a — no MMQ path (a3 cleared it, a4 S4.2) | ? |
| **[contract]** NUMA placement of the read path | yes `SAGUARO_NUMA_PLACE`/`_POOL`, SETTINGS | yes DFlash verify window on one NUMA node `f4422ff71` | yes `pr/ds4-numa-stage` merged `97ee988dd` | ? | ? | ? | ? |

### Decode

| Feature | QFN (+ Qwen4) | GLM | DeepSeek | MiniMax | Hy4 | Inkling | Ling |
|---|---|---|---|---|---|---|---|
| **[contract]** Batch decode (N chats together) | yes `--batch N`, SETTINGS | yes `--parallel` 1 or more - the engine's 8-cap is deleted (PLAN-p7-glm-port-1; the setup's menu stops at 8), enforced (a4 S4.4: `src/program/generate.cpp:5979-5980`) | yes `--parallel` `df2d53a4d` | yes `--parallel` 1-8, SETTINGS | no — a second request waits (Limits) | yes `--parallel` (v1.1.74 section), graph memory fixed `86bee4be0` | yes `--parallel`, ONE GPU only (LING.md §8) |
| **[contract]** Conversations pipelined through the cards | partial — `--batch-groups G` + piped MTP, SETTINGS | yes — the `multi_issue` pipelined decode, `SAGUARO_GLM_SPLIT_ROWS` (a4 S4.3: `src/program/generate.cpp:2719-2736`) | ? | yes `--tp-chunk` pipeline, SETTINGS | no — single conversation | no — `--tp` refuses `--parallel > 1`; several conversations decoding across a split is not supported (a4 S4.3: `src/ik2/ik2_main.cu:11441`, `:14801`) | no — `--parallel` refuses the split/`--tp` (LING.md §8) |
| **[contract]** CUDA graphs for decode | yes TokenGraph (stale re-captures `0378df758`) | yes decode layers' graphs default on NVIDIA (v1.1.75; pinned on since 1.4 - the on/off name is deleted) | ? | yes `SAGUARO_MM3_GRAPH`, SETTINGS | ? | yes a token's graph on the resident path `314e42d3c` | ? |
| **[contract]** Output head split over the last cards | no | yes — the head's GEMV runs in pieces across the split's parts (a4 S4.3: `src/core/glm_model.cu:1478-1615`) | partial — a second PC runs the last layers + head + sampling + DSpark `f4227791f` | no — the TP path slices the projections by head rows but the head, draft and tower sit on one member (a4 S4.3: `src/mm3/mm3_tp.cu:128`, `:304`) | ? | ? | ? |
| **[contract]** Drafting: MTP (and Lamina) | yes `--mtp`/`--spec`/`--spec-min-p`, SETTINGS; in-file NextN `db2e65562` | yes NextN split's recurrent-state backup `456a5ca02`; spec sampling `8e32deb0f`, cancel `fd6fa3281` | yes — MTP and DSpark batched through `step_multi`/`step_multi_spec` (a4 S4.3) | ? | partial — MTP present but not installed: no faster on 4 T4s (Limits) | ? | yes `--mtp` `0962546bb`, works under `--tp` `d89f550cf` |
| **[contract]** Drafting: DSpark | n/a — QFN's drafters are MTP + prompt lookup (SETTINGS `--suffix-draft`) | ? | yes DSpark + lookup metrics split `e0aa39358`, block spread default `fffa0250b` | yes `--dspark`/`--dspark-conf`, SETTINGS | yes on AMD, near-identical answers to plain `8d50ceb32` | yes on the Mac: DSpark + prompt lookup, cost-picking controller (1.2.14) | ? |
| **[model]** Drafting: DFlash2 | ? — the `"drafting"` key names it, SETTINGS | yes `--dflash GGUF`, pipelined verify window on 3+ GPUs `5cd445daf`; GPU-local staging ring `2f2d9660b`; EXL3 +14%/+28% `0cacf7144` | ? | ? | no — DFly2 does not load under tensor parallel (Limits) | ? | ? |
| **[contract]** Drafting: prompt lookup | yes `--suffix-draft` grows the window, SETTINGS | ? | yes beside `SAGUARO_DS4_DSPARK_SAMPLE=1` `54033cf50` | yes — the suffix (lookup) drafter on the solo path; none under `--parallel` (a4 S4.3: `src/mm3/mm3_main.cpp:405-409`, `:1326`) | ? | yes on the Mac (1.2.14); the suffix drafter also on CUDA (a4 S4.3: `src/ik2/ik2_main.cu:26-27`, `:2029-2064`) | ? |
| **[contract]** Turbo (expert skipping) | yes live per-request `d79062341`, drop `08d672eda`, skip tiers `34bea2c04`/`99cbd9f79` | yes (v1.1.50 Turbo button; smallest quants keep every expert) | yes (v1.1.50) | yes (v1.1.50) | no — no expert skipping, button hidden (CHANGELOG 2026-11-21) | no — same (CHANGELOG 2026-11-21) | ? |

### Memory

| Feature | QFN (+ Qwen4) | GLM | DeepSeek | MiniMax | Hy4 | Inkling | Ling |
|---|---|---|---|---|---|---|---|
| **[contract]** Expert cache / pool, adaptive | yes `--expert-cache auto` + profile learning, SETTINGS | yes elastic expert pool `2de558c44` | yes expert pool, profile covers the drafter's routes `8773a2915` | yes `--cache-gb`/`--profile`, SETTINGS | yes experts placed by learned scores (CHANGELOG 2026-11-21) | yes offload path's VRAM tier is a GPU cache `#1118` (CHANGELOG 2026-11-23) | yes disjoint VRAM experts under `--tp` `6e29814af` |
| **[contract]** Elastic context / K/V (VMM growth) | yes `SAGUARO_KV_VRAM_ELASTIC` + elastic slots, `e758a5b07` | yes elastic default `b7c1cd03b`, works with `--kv-streaming` `7dbeff237`, ROCm VMM `2de558c44` | yes elastic KV default `4d1fba6c1`; ERNIE caches through `SAGUARO_DS4_ELASTIC_CONV`, 1M offered `a1ddf92f8` | yes elastic index keys default `7755b9516`, host K/V in steps `caaa99287` | yes elastic K/V rows default on AMD `3cc532d49`, on HIP `f2cc3b7ee` | yes — VMM-backed elastic KV chunks + `elastic_start`, one GPU; not taken on `--tp`/`--parallel`/EP (a4 S4.1: `src/ik2/ik2_plan.hpp:40-46`, `:53-152`) | yes elastic YaRN + elastic K/V since 1.2.8 (LING.md §8) |
| **[contract]** KV streaming (host-RAM K/V + resident window) | yes `--kv-resident`, host copy grows with use `747fe1908` | yes latent cache on the granule arena `82851897c`; DFlash2 window + several conversations `0a7413e69` | yes compressed KV + index keys elastic `4d1fba6c1` | yes on by default `--kv-streaming`, SETTINGS | yes saves cover KV streaming + KV spill `7fdefa501` | yes INT4 KV with host streaming, opt-in (CHANGELOG 2026-11-23) | ? |
| **[contract]** KV quant formats (int8 and lower) | yes `--kv int8\|q4_0\|k8v4`, SETTINGS | yes int8 KV cache (v1.1.50 Maya-XS) | yes FP4 compressed-KV rows `c37f47324` | yes `--kv-cache int8\|fp8\|fp4`, SETTINGS | yes 8-bit rows under TP (KL 0.06, Limits) | yes `q4` (CHANGELOG 2026-11-23) | ? |
| **[contract]** Give-way to other apps (VRAM lend) | yes `--vram-elastic`, `POST /v1/vram`, SETTINGS | no | no | no | no | no | no |
| **[contract]** 1M-class context | yes to 1048576 on elastic YaRN, SETTINGS | yes to 1M on CUDA/HIP (METAL.md) | yes setup offers up to 1M `a1ddf92f8` | yes 32K-1M offered; past 256K not run end to end yet (SETTINGS) | 131K measured (CHANGELOG 2026-11-21) | ? | past 262144 on offer since 1.2.8, no card run yet (LING.md §8) |
| **[contract]** SSD / file expert tier | yes FileExpertSource + complement, `817ed91c1` | yes RAM tier, Windows pinning cap `717085e01` | yes n-gram tables from the SSD, parallel reads (v1.1.43) | yes O_DIRECT unbuffered reads `153e3874f` | yes (TP streams weights from host) | yes offload path streams from RAM (v1.1.74 section) | yes SSD expert tier `0962546bb`, buffered/direct reads `94da3314b` |

### Conversations

| Feature | QFN (+ Qwen4) | GLM | DeepSeek | MiniMax | Hy4 | Inkling | Ling |
|---|---|---|---|---|---|---|---|
| **[contract]** Saves to disk (session files) | yes `--session-dir`, sessionlog v3 `f275b54fb` | yes slot files (version-2 slot `75792f677`) | yes kept conversations on by default `c099a8a6b` | yes M2 saves `441d8b6d6`, `990513daf`, `b27f8d2b6`; the DSpark drafter's ring rows ride the file's trailing section, so a solo run with the drafter loaded saves too `db7ff47a4`; the tensor-parallel path saves too - its engine gathers the members' head shards into the same rows `1796bb4e6` | partial — off unless `SAGUARO_HY4_SLOT_DIR` is named (Limits), `7fdefa501` | yes `SAGUARO_IK2_SLOT_DIR` (v1.1.74 section; `--parallel`: each slot's conversation saved before its slot is overwritten and at the engine's end) | yes kept by default, `.lingrp` `daae526cc` (L2) |
| **[contract]** Turn saves without parking | yes `SAGUARO_TURN_SAVE` `cd781388b` | ? | ? | ? | ? | yes snapshot at a prompt's last message (v1.1.74 section) | ? |
| **[contract]** Restore points at turn boundaries | yes checkpoints + spread `23b686bb4`, message boundary key | yes a checkpoint's restore makes the drafter forget past positions `9365eda0b` | yes keep point taken by progress `73e5666cf`, never inside a picture's span `94568bc49` | ? | ? | yes (v1.1.74 section) | yes `94da3314b` |
| **[contract]** Park in RAM | yes `--conversation-cache-mib auto` `9e54f92e4` | partial — a RAM slot tier exists but `SAGUARO_GLM_SLOT_RAM_GB` defaults 0 (off) and is a fixed env cap, not a free-RAM budget (a4 S3.2: `src/program/generate.cpp:1394-1395`, `:1422-1424`) | partial — same shape: `SAGUARO_DS4_SLOT_RAM_GB` defaults 0 (off), fixed env cap (a4 S3.2: `src/ds4/ds4_main.cpp:913`, `:930-933`) | no — no RAM-resident conversation tier: ParkPool `de65fc09e` is staging RAM for the file writes only, budget `min(kv_host_bytes/4, ram_avail()/2)` (a4 S3.2: `src/mm3/mm3_main.cpp:560-577`) | yes displacement save `70668444f` | partial — on by default but a fixed `SAGUARO_IK2_KEEP_GB` budget, not free RAM (v1.1.74 section; a4 S3.2: `src/ik2/ik2_main.cu:14284-14321`) | ? |
| **[contract]** Restores never stall the others | yes — the admission restore runs on a dedicated thread + a background session preloader (a4 S3.1: `engines/qfn/src/program/generate.cpp:19123-19172`, `engines/qfn/src/core/session_dir.cpp:531-563`) | no — `slot_take` → `slot_load` runs synchronously on the serve loop (a4 S3.1: `src/program/generate.cpp:1717-1760`, `:3931`) | no — `slot_load` runs synchronously inside `admit` on the serve loop (a4 S3.1: `src/ds4/ds4_main.cpp:1228`, `:1663`, `:2726`) | no — `slots.load` is synchronous inside `admit` (a4 S3.1: `src/mm3/mm3_main.cpp:1707`); only the park side is off-thread (`02a9bf7d3`, `src/mm3/mm3_park.hpp`) | ? | no — the unpark is synchronous in the single-stream serve loop (a4 S3.1: `src/ik2/ik2_main.cu:14595-14700`, `:8042`) | ? |
| **[contract]** Folder cap (disk-following) | yes — the folder's real on-disk size re-read before each write, capped at min(`--session-dir-gib`, folder + free - 16 GB), LRU never evicts a conversation in use (REPORT-a2 R7: `engines/qfn/src/core/session_dir.cpp:95-112`, `:1185-1256`); the setup writes `--session-dir-gib auto` since 1.3.4 | yes — `SAGUARO_GLM_SLOT_GB` auto by default since 1.3.4 (the folder's real use under folder + free - 16 GB, room made before each write, LRU never a conversation in use - `include/saguaro/program/session_cap.hpp`; a number caps, `0` writes nothing) | yes — `SAGUARO_DS4_SLOT_GB` auto by default since 1.3.4 (the folder's real use under folder + free - 16 GB, room made before each write, LRU never a conversation in use - `include/saguaro/program/session_cap.hpp`; a number caps, `0` writes nothing) | yes — `SAGUARO_MM3_SLOT_GB` auto by default since 1.3.4 (the folder's real use under folder + free - 16 GB, room made before each write, LRU never a conversation in use - `include/saguaro/program/session_cap.hpp`; a number caps, `0` writes nothing) | yes — `SAGUARO_HY4_SLOT_GB` auto by default since 1.3.4 (the folder's real use under folder + free - 16 GB, room made before each write, LRU never a conversation in use - `include/saguaro/program/session_cap.hpp`; a number caps, `0` writes nothing) | yes — `SAGUARO_IK2_SLOT_GB` auto by default since 1.3.4 (the folder's real use under folder + free - 16 GB, room made before each write, LRU never a conversation in use - `include/saguaro/program/session_cap.hpp`; a number caps, `0` writes nothing) | partial — the restore folder's cap scales with the snapshots (`--restore-dir-max-mb`: four whole-context snapshots, at least 2 GiB, by default; `auto` the disk decides through session_cap.hpp; `0` none written) |
| **[contract]** Pictures in saves | yes parked images carry the checkpoints (SETTINGS `SAGUARO_CKPT_SPREAD` row) | yes — a slot keeps the pictures' `img_hash()` (a4 S3.5: `src/program/generate.cpp:1392-1394`, `:1727`; the tower's place in the identity not separately verified) | yes — a kept conversation holds its picture marks; `tools/ds4/slot_image_test.py` covers the image path (a4 S3.5: `src/ds4/ds4_main.cpp:24`) | no — conversations with pictures are not saved; a sequence whose held pictures are non-empty is skipped at both save points (a4 S3.5: `src/mm3/mm3_main.cpp:440-441`, `:1700`, `:1872-1874`) | no — conversations with pictures are not saved (Limits) | partial — the conversation file carries the pictures' hashes and KV snapshots, but the identity is the model's file name/size and the dimensions only (a4 S3.5: `src/ik2/ik2_main.cu:2118-2119`, `:14330-14335`) | ? |

### Several GPUs

| Feature | QFN (+ Qwen4) | GLM | DeepSeek | MiniMax | Hy4 | Inkling | Ling |
|---|---|---|---|---|---|---|---|
| **[contract]** Layer split / planner | yes `--layer-split` auto + `tools/qfn_fit.py` planner | yes parts, auto layer split for EXL3 `1a860faf2`; prestage opt-in `d9182006c` | yes `--tp` + parts | yes `--tp` groups of 4/2, layer-split fallback (SETTINGS) | yes tensor parallel over the cards (CHANGELOG 2026-11-21) | yes two GPUs with the experts split (v1.1.74 section) | yes `--layer-split N0,N1` `4f670cdd4` |
| **[contract]** Tensor parallel | no | no — not taken (v1.1.75) | yes `--tp`, exact peer-VRAM all-reduce `aff8816a2`, ReBAR P2P opt-in (v1.1.50 `#762`) | yes `--tp` (SETTINGS) | yes TP, token windows ~30% faster `b56f90863` | partial — experts split over two GPUs, not TP | yes opt-in `--tp` `6e29814af`, zero-CPU-sync mapped-PCIe signaling `b20cfa216` |
| **[contract]** P2P / link pick | yes `SAGUARO_P2P_HANDOFF`, `--peer-device`, SETTINGS | yes, opt-in: MI50/gfx906 P2P split hops `6665bc0c0` | yes peer access per allocation `4df276854`, identical-GPU pairing `9659ae12a` | yes `SAGUARO_LINK_PICK` timed at load `a17693f5d`, `SAGUARO_MM3_HOST_STAGE` | ? | yes `SAGUARO_LINK_PICK` (67.4 -> 73.2 tok/s, SETTINGS MM3 table) | yes mapped-PCIe direct signaling `b20cfa216` |
| **[contract]** NUMA staging | yes `SAGUARO_NUMA_PLACE`/`_POOL`, `SAGUARO_PARALLEL_LOAD`, SETTINGS | yes DFlash window on one node `f4422ff71` | yes `pr/ds4-numa-stage` `97ee988dd` | ? | ? | ? | ? |
| **[contract]** Parallel load | yes `SAGUARO_PARALLEL_LOAD` (+`_REGISTER`), SETTINGS | ? | ? | ? | yes `kv_load_mu` around the parallel layer load (upstream #1371 port `90f9c1d8d`) | ? | ? |
| **[contract]** Data-parallel replicas | yes `"replicas"` config key, SETTINGS | yes (server-level) | yes (server-level) | yes (server-level) | yes (server-level) | yes (server-level) | yes (server-level) |
| **[model]** Expert parallel (EP) | n/a — layer split + peer device | n/a | n/a | n/a | n/a | yes dual-GPU EP support `0486c9f5c` | n/a |

### Pictures

| Feature | QFN (+ Qwen4) | GLM | DeepSeek | MiniMax | Hy4 | Inkling | Ling |
|---|---|---|---|---|---|---|---|
| **[contract]** Vision tower | yes `--vision` + vision-qfn, SETTINGS | yes `vision-glm`, on the GPU through Metal too (METAL.md); reads pictures on AMD (v1.1.75 section) | yes tower, cuBLAS handles at the first picture on AMD `6c7fdadd1`; unsloth mmproj (v1.1.43) | yes `--vision` on by the setup, companions ~4 GB (SETTINGS) | yes BF16 packing on Windows/AMD `070e0d2c4`; not measured on T4s (CHANGELOG 2026-11-21) | yes image rows in place of the image tokens (GENI) `38d3cb932` | yes `0962546bb` |
| **[contract]** Elastic encoder / VRAM lend for pictures | yes VLEND/VRECLAIM `0f75be496`, every 1-4 T4 layout `c38fc4e80` | no | no | no | no | no | no |
| **[model]** No-padding resize | no | n/a | n/a | n/a | n/a | n/a | n/a |

### Server and reporting

| Feature | QFN (+ Qwen4) | GLM | DeepSeek | MiniMax | Hy4 | Inkling | Ling |
|---|---|---|---|---|---|---|---|
| **[contract]** `kv_bytes_token` / `kv_ram_bytes` in INFO | yes `c37f47324` | yes `c37f47324` | yes `c37f47324` | yes `c37f47324` | yes `be7742c2c` | ? | ? |
| **[contract]** VRAM line per card | yes `b5f4c45f7` (+`a3d9fb60a`, `eb091d70c`) | yes `eb091d70c` | yes `eb091d70c` | yes `eb091d70c` | yes on HIP `ea6921dea` | ? | ? |
| **[contract]** Fatal-signal stack trace | yes `3b94f71dc` | ? | yes `f2bed8f91` | yes `3c6bd2002` | ? | ? | yes `ed010710e` (L2, copied from QFN) |
| **[contract]** Crash page on a failed load | yes `b99538ed5` (P125m) | ? | ? | ? | ? | ? | ? |
| **[contract]** Monitor facts | yes mtp= `65f5d8134`, STAT tier line `811f7a93d`, read_states `2982523b4` | yes live draft acceptance for every drafter `5314d8a82`; Speculation card (v1.1.43) | yes Speculation card (v1.1.43) | yes Speculation card (v1.1.43) | yes experts card + Saved line (CHANGELOG 2026-11-21, v1.1.75 section) | yes expert-cache hits `SAGUARO_IK2_STATS` (CHANGELOG 2026-11-22) | ? |
| **[contract]** Log timestamps / request lines | yes `SAGUARO_LOG_TIME` (v1.1.50 `#783`, server-level) | yes (server-level) | yes (server-level) | yes (server-level) | yes (server-level) | yes (server-level) | yes (server-level) |
| **[contract]** `/metrics` + event log | yes rich: read_states, session folder `40cbc04c7`, parked budget `773d3b3d4`, turn saves `c8819a765` | ? | ? | ? | ? | ? | ? |
| **[contract]** `--bench` / `--bench --compare` | yes (v1.1.75 section, server-level) | yes (server-level) | yes (server-level) | yes (server-level) | yes (server-level) | yes (server-level) | yes `--bench` knows the model (LING.md §9) |

### Setup

| Feature | QFN (+ Qwen4) | GLM | DeepSeek | MiniMax | Hy4 | Inkling | Ling |
|---|---|---|---|---|---|---|---|
| **[contract]** Fit by cards/RAM, recommend | yes `tools/qfn_fit.py` + `write_config_qfn` | yes largest quant that fits VRAM+RAM, recommended on AMD (v1.1.75 section) | yes (v1.1.43/44 quant list) | yes (SETTINGS) | yes refuses with the reason where its non-expert parts do not fit (CHANGELOG 2026-11-21) | yes 1-2 16 GB cards model (CHANGELOG 2026-11-21) | yes setup/picker/Models page `6bf49f1c4` |
| **[contract]** Parallel default by the PC | ? | ? | ? | ? | no — one conversation | ? | no — one GPU |
| **[contract]** Speed calibration | yes `--calibrate` (prefill-pipe b/a) | yes calibration in the fast path `a4a45bd71` | ? | yes `--calibrate-prefill` (SETTINGS) | yes prefetch measured per GPU at the start (Limits) | yes drafting gate measured (v1.1.75 section) | yes "what the engine measures" (LING.md §4) |
| **[contract]** Prices for every model | yes `data/api-prices.json` (1.2.14, server-level) | yes (server-level) | yes (server-level) | yes (server-level) | yes (server-level) | yes (server-level) | yes (server-level) |
| **[contract]** No silent defaults / `--yes` | yes (v1.1.75 section, setup-level) | yes (setup-level) | yes (setup-level) | yes (setup-level) | yes (setup-level) | yes (setup-level) | yes (setup-level) |
| **[contract]** Models page: download/swap/delete | yes (v1.1.50, server-level) | yes (server-level) | yes (server-level) | yes (server-level) | yes (server-level) | yes (server-level) | yes (server-level) |

### Hardware

| Feature | QFN (+ Qwen4) | GLM | DeepSeek | MiniMax | Hy4 | Inkling | Ling |
|---|---|---|---|---|---|---|---|
| **[contract]** Turing (sm_75) kernels | yes the bitwise series, default on cc 7.5 `24ee93d3b` (K1) | yes sm_75 build fixes `f5261db4b` | yes sm_75 build fixes `f5261db4b`; attn-v7-t4 branch `0ea691582` | yes (built for Turing, v1.1.72 engines) | yes built for sm_75 (CHANGELOG 2026-11-21) | yes Turing kernels + fused attention (v1.1.74 section, CHANGELOG 2026-11-23) | yes builds at sm_75 `59e31f6b3` (L0) |
| **[contract]** CPU without AVX2 / AVX1 rows | ? | ? | yes `pr/avx1-iq1-q2k` `356d60837`, MXFP4 avx1 `53e342225` | ? | yes built for CPUs without AVX2 (CHANGELOG 2026-11-21) | yes AVX-only CPU rows (v1.1.74 section) | ? |
| **[contract]** Pascal (sm_60/61) | yes a supported tier since 1.2.5 `ea4fe0ecc`, P40 twins `88f467e67`/`9e1109d50`/`0da6b67b0`, setup builds for a P40 by itself (1.2.13) | ? | ? | ? | ? | ? | yes sm_61 device pass `f5d46e50c` (L5) |
| **[contract]** AMD / HIP | yes `4307a88f5`, hip_compat `c2edfb3d4`, RDNA warp sums `988154c68` | yes HIP, MFMA twin `d4b8712b5`, RDNA recommended (v1.1.75 section) | yes HIP build `90f9c1d8d`, RDNA4 FP8 prefill `bf6e269f8`, Strix/Gorgon +5% (v1.1.46) | yes extensive AMD work `153e3874f`, `3eecd96cb`, `f36918cd1` | yes AMD elastic default `3cc532d49`, RX 9070 XT | yes from 12 GB (v1.1.75 section), RDNA matrix cores `63d708f74`/`ccea415e0` | yes on AMD under Linux `0322d362e`, RX 7000/9000 decode `d0969995a` |
| **[contract]** Windows | yes (server + engine; `SAGUARO_NO_LARGEPAGES`' MEM_LARGE_PAGES path) | yes RAM tier's pinning cap under Windows' budget `717085e01` | yes in-place memory trim settings reach the engine (v1.1.46 `#728`) | yes `SAGUARO_MM3_WIN_SUBMIT` (SETTINGS) | yes vision BF16 packs `070e0d2c4` | yes native MSVC, CUDA 13 `0486c9f5c` | yes OS layer's Windows paths `9187bcc4e` |
| **[contract]** Metal (Mac) | yes `engines/qfn/metal` (table below) | yes `src/metal` (table below) | no — NVIDIA/AMD only for now (METAL.md) | no (METAL.md) | no (METAL.md) | yes `saguaro-ik2-metal` (table below) | no (not offered; METAL.md) |

### Dev state of the shutdown and persistence contract

A code reading of `saguaro/dev` (base 4d9f70d28, every cell checked in the code; no persistence or restore branch has
been merged to dev since). The file:line evidence for each cell is in the audit report
(`logs/opencode-dev/plans/q1/a2-engine-parity-refresh/REPORT-a2.md` on the build host). Where an older cell above
disagrees, this table wins.

| Row | QFN (+ Qwen4) | GLM | DeepSeek / ERNIE | MiniMax | Hy4 | Inkling | Ling |
|---|---|---|---|---|---|---|---|
| Saves kept across a restart on a stock setup | yes (`--session-dir`) | no: the slot folder is emptied at start unless `SAGUARO_GLM_SLOT_KEEP`, which the setup does not write | yes (the setup writes `SAGUARO_DS4_SLOT_DIR`) | no: the setup writes no `SAGUARO_MM3_SLOT_DIR` | no: the setup writes no `SAGUARO_HY4_SLOT_DIR` | no: the setup writes no `SAGUARO_IK2_SLOT_DIR` | yes |
| Saves written in the background | yes (a writer thread, delta logs) | yes (1.3.4, bl3: `SAGUARO_GLM_SLOT_FAST` on by default) | yes (1.3.4, bl11: `SAGUARO_DS4_SLOT_BG`, on) | yes once saves are on | yes (1.3.4, bl13: up to `SAGUARO_HY4_SLOT_BG_GB`, 8 GB) | yes (1.3.4, bl12: `SAGUARO_IK2_SLOT_BG`, on) | yes (1.3.4, bl14: `SAGUARO_LING_RESTORE_BG`, on) |
| Restore off the serve thread | yes (reader pool) | yes (1.3.4: `include/saguaro/program/restore.hpp`) | yes (1.3.4: restore.hpp) | yes (1.3.4: restore.hpp) | no | partial (1.3.4: read through restore.hpp, the request waits for it) | no |
| Several restores at once (F10) | yes (min(4, batch) readers) | no | no | no | no | no | no |
| Folder cap on real disk use, room before the write, in-use guard | yes (`--session-dir-gib`, default 64; real size re-read before each write; never evicts a conversation in use) | partial: 4 slots / 16 GB of tracked bytes, trimmed after the write; under 8 GB free the save is skipped | partial: 16 GB of tracked files; refuses a save under 8 GB free | partial: 64 GB tracked, trimmed after the write, no free-disk floor | partial: 64 GB tracked, after the write, no floor | partial: 64 GB tracked, trimmed only at start/exit, no in-use guard | partial: a 2 GB cap, room made before the write |
| Budgeted exit save (`INFO exit_save_s=`) | yes | yes (1.3.4: `include/saguaro/program/exit_save.hpp`) | partial (1.3.4: the background writes flush within `SAGUARO_ENGINE_QUIT_S` less 5 s; no INFO line) | yes (1.3.4) | yes (1.3.4) | yes (1.3.4) | yes (1.3.4) |
| Prompt pipeline across a split, size measured (`--prefill-pipe auto`) | yes, measured | partial: pipelined by default, chunk sized from memory, not measured | partial: 2-deep pipeline, fixed chunk | partial: pipelined only under `--tp`; layer split serial | partial: `--tp 4`; layer pipe opt-in `SAGUARO_HY4_PP`, 2 GPUs | partial: expert-parallel, fixed chunk | partial: stage pipeline, fixed block |
| Reads beside answers | yes on splits (env the setup writes only there) | partial: never while K/V streams, i.e. every setup config above 32K; one read at a time | yes with `--parallel` (the setup's default is solo) | partial: one read in flight; picture reads block decode | n/a: one conversation | partial: one read pass per step | yes on one GPU |
| More than 8 conversations | on a split (to 32); 8 on one GPU | no (8) | no (8) | no (8) | no (1) | no (8) | partial: to 32 on one GPU |
| Elastic VRAM K/V | yes (`SAGUARO_KV_VRAM_ELASTIC`) | yes (`SAGUARO_GLM_ELASTIC`) | partial: one GPU, no `--tp`, MXFP4 layers only - off on the setup's multi-GPU default; ERNIE yes | partial: index keys only, not under `--tp`; K/V a fixed ring | yes (`SAGUARO_HY4_KV_VRAM_ELASTIC`) | partial: never on 2 GPUs, `--tp` or `--parallel` | yes (`SAGUARO_LING_ELASTIC_KV`) |
| Live read beats (in-chunk progress, `restore_ms`) | yes | yes (1.3.4, pa10: `include/saguaro/program/read_beat.hpp`; no `restore_ms`) | yes (same) | yes (same) | yes (same) | yes (same) | yes (same) |
| Fatal trace + crash page | yes (Linux) | yes | yes | yes | yes | yes | yes |

**Background saves** — a shared helper now exists for taking a saved conversation off the serve thread:
`maya::program::BgWriter` (`include/saguaro/program/bg_writer.hpp`, bl10), an engine-neutral port of QFN's
`SessionDir` writer's rules (one writer thread; a short delay, so a conversation taken back at once is never
written; `claim` drops a queued write and cancels a running one at its next block; `urge`/`wait`; a held-bytes
cap that refuses a submit over it, so the caller writes synchronously instead of blowing up RAM;
`flush_until` + `drop_queued` at exit; `drain_done` for the engines whose slot tables are serve-thread-only;
unit test `tests/bg_writer_test.cpp`, CPU-only). Which engines use it (1.3.4): **QFN** — its own `SessionDir`
writer, the reference this helper was ported from; **DS4** (bl11: `SAGUARO_DS4_SLOT_BG`, on - the slot leaving RAM is
written on the helper's thread, a take-back claims it); **Inkling** (bl12: `SAGUARO_IK2_SLOT_BG`, on - a kept
conversation leaving host memory); **Hy4** (bl13: `SAGUARO_HY4_SLOT_BG_GB`, 8 GB default, 0 off — a displaced
conversation of up to that size is captured to RAM on the serve thread and written on the helper's thread, the
read-back waits the write out; a larger one is still written in line); **Ling** (bl14: `SAGUARO_LING_RESTORE_BG`, on -
the `.lingrp` restore points). Each engine plans its folder's room on the serve thread before it submits a write
(`session_cap.hpp`, the writes in flight counted). MiniMax and GLM keep their own paths (MM3 writes in the background
once saves are on; GLM's `SAGUARO_GLM_SLOT_FAST`, on by default since 1.3.4).

### Metal (Mac) builds

On dev the Mac's Qwen4 runs on the QFN Metal engine (`saguaro-qwen4-metal` is gone, CHANGELOG 1.3.2); the Qwen4
Metal column below describes the 1.2.13/1.2.14 engine and is kept for its history.

From [METAL.md](METAL.md) and the release notes (1.2.13, 1.2.14):

*The Qwen4 column's rows below the Engine one are the retired `src/metal/qwen4` engine's (1.2.13/1.2.14): Qwen4-35B-A3B
on the Mac runs on QFN's Metal engine since 1.3.0 (`4d9f70d28`), and those cells have not been re-audited against
METAL.md's Qwen4 section - which is the current description.*

| | QFN Metal | Qwen4 Metal | GLM Metal | Inkling Metal |
|---|---|---|---|---|
| Engine | `engines/qfn/metal` (`312f0320e`, `e98b488d8`) | `engines/qfn/metal` — the same compiled engine as QFN Metal (`saguaro-qwen4-metal` retired 1.3.0, METAL.md) | `src/metal` (`glm_metal.cpp`) (METAL.md) | `saguaro-ik2-metal` (1.2.13/1.2.14) |
| Models offered | the two streaming quants (gsq-iq3_s, ud-q4_k_xl) | qwen4-35b-a3b | GLM-5.3-Flash | Inkling 2 Mini |
| Context | 16384-262144 (the trained context; no elastic YaRN on the Mac yet — METAL.md) | menu from the fit; K/V grows in steps 32K/64K/128K… with its own expert placement (METAL.md) | stops at 131072 (METAL.md) | ? |
| Pictures | no tower yet (METAL.md) | yes, vision-qfn against the Metal libllama with mtmd (1.2.13) | yes `vision-glm`, on the GPU (METAL.md) | ? |
| Drafting | no draft layer yet (METAL.md) | yes MTP, on by default (METAL.md) | MTP block or DFlash2 `--draft dflash2` (METAL.md) | yes DSpark + prompt lookup, cost-picking controller (1.2.14) |
| Conversations | save/restore through the decode window `466962d1b` | yes: turns saved, displaced parked, restore points (METAL.md); picture conversations saved (1.2.13) | ? | ? |
| Several at once | no — the `--batch` off-gate says so once `3b0df8469` | yes `--parallel N` up to 3, each with its own K/V (METAL.md) | one conversation at a time (METAL.md) | ? |
| K/V growth | the decode window's K/V grows with the conversation `821b603ee` | yes, in steps, conversations carried over (METAL.md) | ? | ? |
| Notes | Mac figures in SPEEDS.md | no live Turbo on the Mac yet (METAL.md); prompt reading 3.4x faster came to Inkling, not here | upstream #334 lineage (METAL.md) | prompt reading ~3.4x faster, 64x32 matrix-unit tiles (1.2.13) |

### The "?" list (unsure — to verify against the engines' own history)

> The a4-checklist-audit (REPORT-a4-checklist-audit.md, `2ac594512` on branch `saguaro/q1-a4-checklist-audit`)
> audited GLM / DeepSeek / QFN / Inkling / MiniMax in code against the checklist's sections 2-4; every item it
> answers is folded into the cells above and its entry is gone from this list. What remains is unsure against
> anything this repo cites.

GLM: fair pause; stopped-read keep; DS4-style DSpark; expert-parallel n/a check; VRAM line; fatal trace; crash
page; turn saves; parallel default; calibration details; Turbo per-request shape; AVX2 floor; Pascal; Windows
details; Metal context/drafting/conversation details.

DeepSeek: lanes; CUDA graphs; DFlash2; Turbo per-request shape; KV streaming form; elastic context details; turn
saves; parallel default; calibration; VRAM line; crash page; Monitor read_states; P2P beyond the cited commits;
NUMA details; AVX2 floor; Pascal; Qwen4 HIP.

MiniMax: stopped-read keep beyond `87b7f2fce`; MTP; DFlash2; Turbo per-request shape; KV
streaming form; elastic context details; turn saves; restore points; parallel default; VRAM line; crash page;
NUMA; AVX2 floor; Pascal; Turing kernel specifics.

Hy4: live read rate beyond the PP pair; several reads in flight; read beside decode; give-way; fair pause; stopped-read keep
beyond `87b7f2fce`; MTP install status; DSpark form; prompt lookup; Turbo (no, by design); KV streaming form;
elastic context details; turn saves; restore points; park in RAM details; restores-beside; folder cap; pictures-in-
saves (no, by design); parallel default (no, by design); calibration details; VRAM line; fatal trace; crash page;
Monitor read_states; P2P; NUMA; AVX2 floor (yes, by design); Pascal; Windows details.

Inkling: fair pause; stopped-read keep beyond `87b7f2fce`; MTP; DSpark on CUDA; DFlash2; Turbo (no, by design); KV streaming
form; turn saves; restore points; parallel default; calibration details; VRAM line; fatal trace; crash page;
Monitor read_states; Pascal; Windows details; Metal context/pictures/conversations.

Ling: live read rate; several reads in flight; read beside decode; give-way; stopped-read keep;
DSpark; DFlash2; prompt lookup; Turbo; KV streaming form; KV quant; elastic context details (1.2.8 rows); turn
saves; park in RAM; restores-beside; folder cap; pictures-in-saves; parallel default (no, by design); calibration
details; VRAM line; crash page; Monitor read_states; AVX2 floor; Pascal beyond L5; Metal.

Qwen4: live read rate mechanism (the 1.2.14 line says it shows live — the RHB/PP form ?); several reads in flight
beyond the twins; give-way beyond `e4ba02106`; fair pause; stopped-read keep; MTP under batch (yes `eadbc7d7e` — the gate
?); DSpark; DFlash2; prompt lookup; Turbo; KV streaming form; elastic context beyond VMM backing; turn saves
beyond the segment log; restore points beyond `85c27adee`; park in RAM details; restores-beside (yes 1.2.14);
folder cap (yes 1.2.14); pictures-in-saves (yes on the Mac, 1.2.13); parallel default (yes 1.2.14); calibration;
VRAM line; fatal trace; crash page; Monitor read_states; HIP; Pascal; Windows; Metal drafting/context.

QFN (the few not cited above): the `"drafting": dflash2` option's engine-side implementation; `--suffix-draft`'s
commit; the Strata-era origins of the imported features (they ride in at `4f780fe71`).

## Dropped work

Items that name a Qwen4-only gap (11, 12, 14, 16) were q36-runtime gaps, closed on dev where Qwen4 runs on the QFN
engine. The persistence and shutdown gaps of the other engines are in the dev-state table above.

The contract rows ([contract] above) that engines lack or have partially, ranked so the worst user-visible gaps come
first — this is the work queue. Each item: what is missing, the reference implementation to port from (engine +
commit + file), a size estimate in hours, and the user impact. The a4-checklist-audit's report (REPORT-a4-
checklist-audit.md, `2ac594512` on branch `saguaro/q1-a4-checklist-audit`) is folded in: its code audit answers the
matrix cells above, and its gaps ranked by the hurt to 100K+ agent fleets are items 2-9 below.

### Ranked

1. **Hy4 — one conversation at a time.** A second request waits for the first (HY4-FLASH.md Limits). *Reference:*
   QFN's batch slots (`engines/qfn/src/program/generate.cpp`, `serve/qfn_engine.py` slot admission;
   `b6c8946d1` for the kept-read machinery) or DS4's `--parallel` (`src/ds4`, `df2d53a4d`). Hy4's tensor-parallel
   layout makes this the hard kind. *Estimate:* 40-80 h. *Impact:* high — every multi-user Hy4 box serialises.
2. **MM3 + GLM (+ IK2): one read at a time, and no give-way (a4 S2.4 + S2.6).** MM3 is the worst shape: `admit`
   reads the whole prompt inline on the serve loop, so a short request that arrives mid-read waits for the entire
   long read before its own first chunk (`src/mm3/mm3_main.cpp:1628-1720`, `:1854-1868`) — exactly the "short read
   waits minutes behind a long one" the checklist names. GLM has a background Reader (decode keeps running) but
   still only one read in flight and no BYIELD (`src/program/generate.cpp:2863-2868`); IK2 is FIFO among readers
   without give-way (`src/ik2/ik2_main.cu:15068-15070`). At 100K tokens a read is minutes long. *Reference:* DS4's
   `read_line` deque (`src/ds4/ds4_main.cpp:2279-2286`) + `Model::set_yield` (`:2283-2286`, `:2617-2624`) and QFN's
   batch reads (`engines/qfn/src/program/generate.cpp:18678-18700`) + engine-side BYIELD (`:14202`,
   `:17570-17577`). *Estimate:* MM3 24-40 h (inline admit → reader + yield), GLM 16-24 h, IK2 8-16 h. *Impact:*
   high — a4's top gap for agent fleets.
3. **GLM, DS4, IK2, MM3: restores run on the serve thread (a4 S3.1).** All four load a restored conversation
   synchronously while every other conversation waits (`src/program/generate.cpp:1717-1760`;
   `src/ds4/ds4_main.cpp:1228-1239`; `src/ik2/ik2_main.cu:14595-14700`; `src/mm3/mm3_main.cpp:1707`). A 100K-
   context conversation's state is large — Qwen4's 8-36 s stalls were the cited case, and these engines have the
   same shape. *Reference:* QFN's dedicated restore thread + session preloader
   (`engines/qfn/src/program/generate.cpp:19123-19172`, `engines/qfn/src/core/session_dir.cpp:531-563`).
   *Estimate:* 8-16 h per engine. *Impact:* high — the biggest throughput cliff after the read queue for fleets
   whose conversations are displaced and restored constantly.
4. **MM3 + GLM: per-layer host sync on the read path (a4 S2.3).** MM3 copies every MoE layer's routing to the host
   and synchronizes per layer per chunk (`src/mm3/mm3_model.cu:4355-4357`); GLM has the same per-layer
   "route/count sync" (`src/core/glm_prefill.cu:2985`). Both roughly halve long-read throughput on paper — the
   Qwen4 failure mode, unfixed here. *Reference:* DS4/QFN/IK2's device-side plans (DS4's six syncs across
   `forward_chunks`, QFN's device-side identity table `engines/qfn/src/program/prefill.cpp:3122`, IK2's
   `off_lane_wait`). *Estimate:* 16-32 h. *Impact:* medium-high.
5. **MM3: no RAM park tier at all, and pictures block saves entirely (a4 S3.2 + S3.5).** With many agents and few
   slots, MM3 falls back to folder reads for everything it displaces (`src/mm3/mm3_main.cpp:440-441`, `:560-577`),
   and a vision agent's conversation can never be parked or restored — it is re-read from scratch every time it is
   displaced. GLM/DS4/IK2 have RAM tiers but off-by-default or fixed caps, so the same re-reads happen sooner than
   they need to. *Reference:* QFN's conversation cache sized from free RAM (`engines/qfn/src/program/generate.cpp:864`,
   `:11130-11170`) and QFN's parked-images-carry-checkpoints (`23b686bb4`). *Estimate:* 8-16 h park tier + 8-16 h
   picture saves. *Impact:* medium-high.
6. **All five: folder caps never re-price against the disk (a4 S3.3).** A 100K-context fleet writes large
   conversation files; a fixed 16-64 GiB cap with an LRU means either thrash (cap too small for the fleet) or a
   full disk caught only by the save-time free-disk guard (cap too big). No engine follows current free disk.
   *Reference:* Qwen4's `--session-dir-gib auto` (1.2.14, `c7decdf31`, `18e85a22b`). *Estimate:* 4-8 h per engine.
   *Impact:* medium.
7. **IK2 + MM3: fixed chunk and budget defaults (a4 S2.1 + S3.2).** IK2's default chunk is 2048 unless `auto`
   (`src/ik2/ik2_main.cu:11327`) and `SAGUARO_IK2_KEEP_GB` = 8.0 is fixed (`:14284-14321`); MM3's default chunk is
   1024 (`src/mm3/mm3_model.hpp:29-30`) and nothing sizes it against free VRAM. A 256K-ceiling agent on the default
   settings reads at a quarter of the chunk the card could take. *Reference:* QFN's `--prefill auto` (free-VRAM
   chunk sizing). *Estimate:* 4-8 h each. *Impact:* medium.
8. **IK2: weakest conversation identity; MM3: picture conversations do not save (a4 S3.5 + open questions).** IK2's
   conversation identity is the model's file name and size plus the dimensions (`src/ik2/ik2_main.cu:14330-14335`) —
   an engine update or a repack that keeps the size would silently restore a conversation onto a different model.
   *Reference:* QFN's fingerprint + config + engine version + resolved rope
   (`engines/qfn/include/saguaro_qfn/core/conversation_file.hpp:25-100`). *Estimate:* 8-16 h. *Impact:* medium — a
   silent wrong-model restore is worse than a refusal.
9. **Concurrency capped at 8 everywhere (a4 S4.4).** A production profile running more than 8 agents gets queues,
   not parallelism, on every engine (GLM `src/program/generate.cpp:5514-5517`; DS4 `src/ds4/ds4_main.cpp:4801`;
   IK2 `src/ik2/ik2_main.cu:8010`; MM3 `src/mm3/mm3_main.cpp:2321`; QFN's eight-row verify window
   `engines/qfn/src/program/generate.cpp:6112-6145`). *Reference:* none exists — this is a shared design ceiling,
   not a per-engine port. *Estimate:* large, cross-engine. *Impact:* medium — above 8 agents the excess queues.
10. **Ling — `--parallel` on one GPU only, interleaved rather than batched.** It refuses the layer split and `--tp`
   with it, and its steps interleave one conversation at a time instead of one batched kernel a round (LING.md §8).
   *Reference:* DS4's batched `--parallel` (`src/ds4`, `df2d53a4d` — "the one-conversation loop backs the answer's
   next round too, as --parallel's does"). *Estimate:* 24-40 h. *Impact:* high — Ling scales to one chat.
11. **Qwen4 — no layer pause (mid-chunk cut + resume).** Qwen4 has give-way (`e4ba02106`) and beside-share limits
   (1.2.16), but a cut read does not finish its current layer and resume at the saved layer the way QFN's does.
   *Reference:* QFN P125j (`56755db44`, `engines/qfn/src/program/layer_pause*`, `layer_pause_test.cpp`; batch cover
   `b1eb4ed3f`, resume `3e9d81676`). *Estimate:* 16-24 h. *Impact:* medium-high — a cancelled/priority-cut Qwen4
   read re-reads more than it must (the live comparison owners care about).
12. **Qwen4 — no checkpoint spread.** Its saves have restore points (`85c27adee`) but not QFN's spread set (newest
   two message starts + one every N tokens back to the start), so a prompt that diverges deep in a long conversation
   re-reads further back than it must. *Reference:* QFN Q11 (`23b686bb4`, `engines/qfn` conv_cache `spread_keep`;
   writers `b7815aa55`, session file `1449ebea9`). *Estimate:* 8-16 h. *Impact:* medium.
13. **Hy4 — saved conversations off unless a folder is named.** A restart or a model switch re-reads the conversation
   (HY4-FLASH.md Limits). *Reference:* Ling's default-on keeps (`daae526cc`, `src/ling` restore dir) and DS4's
   default-on kept conversations (`c099a8a6b`, `src/ds4`). Hy4 already has the save machinery (`7fdefa501`,
   `src/hy4/hy4_conv.hpp`) — this is the default + the folder discovery. *Estimate:* 4-8 h. *Impact:* medium-high —
   cheap fix, visible loss on every restart.
14. **Qwen4 — no vision lend (VLEND/VRECLAIM).** The elastic picture encoder's VRAM lending is QFN-engine-side;
   Qwen4's pictures ride vision-qfn without the lend path on multi-card small-VRAM boxes. *Reference:* QFN
   (`0f75be496`, `c38fc4e80`, `engines/qfn` VLEND handling; `serve/qfn_engine.py` elastic-encoder scheduling).
   *Estimate:* 16-24 h. *Impact:* medium — pictures + several chats on T4-class cards.
15. **Hy4 / Inkling — no Turbo (no expert skipping).** The Turbo button and per-chat bolt are hidden for both
   (CHANGELOG 2026-11-21); their engines have no skip mechanism at all. *Reference:* QFN's router drop + skip tiers
   (`08d672eda`, `34bea2c04`, `99cbd9f79`, `engines/qfn` router) — the mechanism, not just the button.
   *Estimate:* 16-32 h each. *Impact:* medium — the quality/speed knob is missing on two of eight engines.
16. **Qwen4 — no Turbo.** Same as 15 for the live-comparison engine. *Reference:* as 15. *Estimate:* 16-32 h.
   *Impact:* medium.
17. **GLM — no tensor parallel, no "same answers on every start".** Both explicitly not taken from upstream
   (CHANGELOG v1.1.75 section). GLM's multi-GPU is the layer split with prestaged parts (`65f07af63` → opt-in
   `d9182006c`). *Reference:* DS4's `--tp` (`src/ds4`, `aff8816a2` peer-VRAM all-reduce; `4df276854` peer access
   per allocation). *Estimate:* 40+ h for TP; the same-answers property needs upstream features the GLM tree does
   not carry. *Impact:* medium — GLM is the Mac's main engine and a large-VRAM CUDA model; TP is the only way past
   layer-split bandwidth limits on small cards.
18. **Hy4 — pictures are not saved with a conversation.** (HY4-FLASH.md Limits.) *Reference:* Qwen4's Mac picture
    conversations (1.2.13: saved after the turn and by SAVE, versioned file, reuse only with the same pictures in
    the same places) and QFN's parked-images-carry-checkpoints (`23b686bb4`). *Estimate:* 8-16 h. *Impact:* medium.
19. **Give-way to other apps (VRAM lend) is QFN-only.** `POST /v1/vram` + the segmented expert cache exist nowhere
    else. *Reference:* QFN `--vram-elastic` (`engines/qfn` vram_policy; `b17004235` live beat). *Estimate:* 16-24 h
    per engine. *Impact:* medium — desktop sharing is a product-contract behaviour (the plan's row list names it).
20. **DONE (q1 p3): equal chunks on every engine**, one rule (`include/saguaro/program/prompt_chunks.hpp`, QFN's
    `even_chunk` as is; `tests/prompt_chunks_test.cpp` checks it against QFN's per engine). Was: every other engine read a short last chunk (the RX 9070 XT's ~3 s at
    half power on a 2,662-token tail, SETTINGS). *Reference:* `3be55513a` (`engines/qfn/include/saguaro_qfn/program/prefill_plan.hpp`
    + `engines/qfn/tests/program/prefill_plan_test.cpp`). *Estimate:* 4-8 h per engine. *Impact:* low-medium.
21. **Fatal-signal stack trace parity.** QFN (`3b94f71dc`), DS4 (`f2bed8f91`), MM3 (`3c6bd2002`) and Ling
    (`ed010710e`) have it; GLM, Hy4, Inkling, Qwen4 are unverified/missing. *Reference:* the DS4 port pattern
    (`maya::platform::install_fatal_trace()` at the top of main, `f2bed8f91`). *Estimate:* 2-4 h each. *Impact:*
    low-medium — debuggability of field crashes.
22. **Crash page on a failed load is QFN-only.** *Reference:* `b99538ed5` (P125m part 3: exit code + last ~20 log
    lines, load-again / last-good). *Estimate:* 4-8 h per engine. *Impact:* low-medium — a first-run failure today
    is a dead terminal.
23. **VRAM-line-per-card parity.** QFN (`b5f4c45f7`) and GLM/DS4/MM3 (`eb091d70c`) print it; Hy4 prints its budget
    line on HIP only (`ea6921dea`); Inkling, Ling, Qwen4 unverified. *Reference:* `b5f4c45f7` + `serve/gpu_map.py`.
    *Estimate:* 4-8 h each. *Impact:* low — the Monitor's card panel.
24. **IK2 — `check_parallel` refuses a flag the engine takes (a4 S4.4 flag).** IK2 has had `--parallel` since the
    1.2.7 multi-keep (`serve/server.py:1744`, `src/ik2/ik2_main.cu:11358`) but is not in `PARALLEL_FAMILIES`, so
    `check_parallel` refuses it (`saguaro.py:2526-2535`) — the CLI would reject a configuration the engine takes.
    *Reference:* one entry in `PARALLEL_FAMILIES` (`saguaro.py:2523`), once the owner confirms which side is current
    (a4 open question). *Estimate:* 1-2 h. *Impact:* low-medium — a working configuration is refused at setup.
25. **Metal coverage: DeepSeek, MiniMax, Hy4, Ling have no Mac build** — declared out of scope "for now"
    (METAL.md), and the setup stops with that reason. *Reference:* the existing Metal engines
    (`engines/qfn/metal` — Flash-Next and Qwen4 on one since 1.3.0 -, `src/metal`, `saguaro-ik2-metal`).
    *Estimate:* 40+ h each — this is a
    per-engine port, not a feature. *Impact:* scope decision, not a defect; listed so it is a decision, not an
    accident.
26. **Verification debt (no code known to be missing, no card run owed):** Ling past the trained 262144 — offered
    since 1.2.8 but no conversation that long has run on a card (LING.md §8); MiniMax past 256K — "the engine has
    not been run end to end yet" (SETTINGS); Hy4 pictures on Tesla T4s — not measured (CHANGELOG 2026-11-21);
    Volta sm_70 series — "awaiting the manager's card confirmation" (SETTINGS); Pascal twins — unmeasured until
    `tools/card_tests/p40_sweep.sh` runs (SETTINGS). *Estimate:* card time, not dev time. *Impact:* the answers
    past those points are extrapolation until run.

### Qwen4 vs QFN — the live comparison, summarised

**Historical (1.2.x):** this compared the q36 runtime driver with QFN. On dev Qwen4 runs on `saguaro-qfn` itself
(CHANGELOG 1.3.2), so the Qwen4-only gaps named here are closed by construction.

Qwen4 (the q36 runtime driver) already has, against the QFN reference: batch decode + drafting in batch
(`eadbc7d7e`), pipelined reads across cards (1.2.14), decode twins reading beside (1.2.16), live read rate
(1.2.14), restores beside decode (1.2.14), RAM parking with a budget (1.2.14), folder caps (1.2.14), int8 K/V
backed on demand (1.2.5-era `4732bd812`), native 1M context, pictures (`b30e06970`, `2455c3849`), MoE split across
cards (`ebb62c0f0`), head split (1.2.13), give-way without a second copy (`e4ba02106`). What it still lacks against
QFN: the layer pause (11), the checkpoint spread (12), the vision lend (14), Turbo (16), the fatal
trace / crash page / VRAM line (21-23, unverified), and the slot-keep/solo routing family (QFN `aaf1b50fd`,
`ef7cfddb1` — Qwen4's session routing is its own; verify equivalence).