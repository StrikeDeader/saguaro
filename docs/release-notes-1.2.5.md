Based on Project Maya v1.1.88, with upstream v1.1.85 - v1.1.88 taken in. Update recommended: it closes the host-K/V
race that ended a 181K-token conversation, brings DeepSeek and MiniMax to AMD and offers Hy4-Flash there, parks
MiniMax conversations in the background, and adds a terminal Monitor and per-key request priority.

**Reliability**
- **The host K/V race that could end a long conversation is closed (Qwen3.8-Flash-Next):** the host K/V pools'
  grows and give-backs now gate each other, and a captured graph whose bases moved is recaptured instead of
  replayed - an ordinary grow or trim no longer stops the engine (one such fault ended a 181K-token conversation).
- **A prompt read that pauses a second time keeps what it read since the first pause:** it is never dropped while
  its pause is live, and a resumed read runs its chunk from the saved layer instead of freezing there and losing
  the engine. *(Answers change where the bug hit.)*
- **A conversation read that RAM refuses keeps its file** (it was deleted as "unreadable") and answers the request
  from the plain prompt instead of hanging; it is read back on the next turn with more RAM.
- **The expert RAM tier gives way before a conversation is dropped** (1.2.4's known issue): the engine first
  trims its own pinned experts - coldest first, in steps - and only then releases parked conversations; the
  free-RAM floor is 16 GiB or an eighth of the host's RAM, whichever is less.
- **A fatal crash prints its stack to the engine's log on every engine now** (Linux), not only on Qwen3.8.
- **Upstream fixes taken in:** GLM-5.3-Flash no longer restores a cancelled short prompt from another conversation
  as its own start (see the setup notes), and a gcc-13 build no longer crashes at load.

**Request priority**
- **Qwen3.8 prompt reads step aside at the next layer** (the engine says `layer_pause=1`): a read caught mid-chunk
  keeps its rows and the next request goes on at the saved layer - nothing read again, batch reads included.
- **The engines say what a stopped read keeps (`keepread`) and the server follows the word instead of guessing by
  engine**; Hy4-Flash answers step aside mid-answer and go on from the token they reached.

**Models - memory grows with the conversation, by default**
- **GLM-5.3-Flash: the 1M context costs nothing until it is used** - the elastic state is on by default: a 20K
  read at 1M ran at the 32K time with 0 MiB pinned at the load, and the context menu reaches 1M.
- **Hy4-Flash's K/V grows with what a conversation writes** (CUDA) **and its native 1M is offered** - 131K and
  1M need the same bytes at the load; picks past 131K are marked "not tested yet".
- **DeepSeek-V4.1-Flash's caches grow by default** - memory at the load no longer depends on `--max-context` -
  and a conversation displaced by another is kept by default, back without reading its prompt again.
- **MiniMax-M3.1-Flash is elastic by default** - a 1M max-context costs a short chat nothing - **and a set-aside
  conversation now parks in the background:** a card run cut the answering chat's worst pause from 14.5 s to 7.5 s.
- **Inkling 2 Mini: a big ceiling no longer costs every expert** (one card: the cache starts at 32K and grows
  toward the ceiling); "minimal" effort now thinks a little (0.1) - this changes answers for `minimal` requests.

**AMD**
- **DeepSeek-V4.1-Flash and MiniMax-M3.1-Flash run on AMD now:** on an RX 9070 XT DeepSeek reads 160 / 619 /
  1097 tok/s at 2K / 8K / 32K prompts and answers 14-31 tok/s, MiniMax reads 69 / 118 and answers 5.5 - no
  swapping.
- **Hy4-Flash is offered on AMD - a choice, not the recommendation:** it ran on an RX 9070 XT (Maya-S IQ2_S) at
  19.3 tok/s writing, 377 reading (an 8K prompt); Qwen3.8-Flash-Next and Inkling 2 Mini stay the AMD recommendation.
- GLM-5.3's latent cache now starts empty at the load on AMD too (1.2.4 pinned it whole: 2.8 GB at 262K).
  Selected GPUs under ROCm: docs/ROCM-DEVICE-ALLOWLIST.md; speed figures: docs/SPEEDS.md.

**macOS (Apple Silicon, Qwen3.8-Flash-Next)**
- **Conversations keep on Metal:** the per-turn save, parking, the exit save and the restore work, and macOS
  memory is read for real, so the pressure rules finally apply on the Mac (1.2.4 crashed after every reply).
- The Metal window's K/V grows with the conversation; the context menu stops at the trained 262144 - the Metal
  engine has no YaRN to reach past it with; `--batch` / `--parallel` gets one warning, not a crash loop.

**Web page and Monitor**
- **The server answers only the networks you allow:** the new `allow` setting (config key, `--allow`,
  `SAGUARO_ALLOW`) takes addresses or CIDR networks - others are closed before a byte is read, loopback is
  always let in - and Settings > Network edits the list live.
- **A key can give its requests a priority:** an `api_key` entry may now name a `priority` for its requests, a
  `max_priority` ceiling and a display name - a low, capped agent key cannot step your own work aside.
- **`./saguaro.sh monitor` (alias `stats`) - the Monitor in your terminal:** the dashboard's figures at a
  one-second refresh that never wakes an unloaded model, with `--once` / `--plain` frames for scripts
  (docs/MONITOR.md); the web Monitor is rebuilt, with a per-chat priority control.

**Setup and upgrade notes**
- Update as usual - the page's Settings > About and updates, or `git pull` then `./setup.sh` (Windows:
  `START-SAGUARO.bat`): only what changed recompiles, the model is not downloaded again, and the soft
  memory-lock limit is raised to the hard one at start. The dashboard also stopped offering an update you
  already installed.
- engines/qfn's build options are `SAGUARO_*` now, with no `STRATA_*` aliases: the setup re-configures an old
  build folder from scratch once, and Pascal / Volta build outright from the arch list with no extra flag.
- Where cancelled prompt reads are common, clear the GLM slot folder after the update: a slot written by an
  affected build can still hold the leaked state.
- An open web page no longer wakes an unloaded model behind llama-swap.

**Known issues**
- A stop or restart during a long prompt read waits for the current chunk; on slower cards (Pascal) that can pass
  the 15 s grace and the engine is killed instead of quitting (the conversations are saved first).
- Under `--batch`, a follow-up that arrives while another conversation answers can be read again in full; a
  low-priority read finishes its current chunk (on Qwen3.8, its current layer) before stepping aside, and after
  a give-away that trimmed deep the GPU-registered expert prefix waits for a restart to re-register.
- Restoring a parked conversation can intermittently bring back the wrong pooled indexer rows.
- GLM's elastic state is CUDA-only (AMD configs keep the old whole-context carve).
- On AMD, Hy4-Flash reserves its K/V for the whole context at the load (its growing K/V refused prompts past
  about 6K tokens on a 16 GB card; `HY4_KV_VRAM_ELASTIC=1` turns it on).
