# Changelog

Every release is on GitHub (Releases) with these notes; every published change moves the last number. Update: the
page's Settings › About and updates (About > Update before the redesign; from v1.0.18), or `git pull`, then `./setup.sh` (Windows: `START-SAGUARO.bat`) - it recompiles
only what changed and starts; the model is not downloaded again.

## Saguaro

**Saguaro** runs GLM-5.3-Flash, DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash and Qwen3.8-Flash-Next (`engines/qfn`)
behind one server and one web UI, tuned for older multi-GPU hardware (NVIDIA Turing T4 - sm_75 tensor cores, Xeon
AVX1 CPUs). GitHub: [ksanislo/saguaro](https://github.com/ksanislo/saguaro).


### Saguaro 1.4.3-rc3 (prerelease)

- **Fixed on the model host since 1.4.3-rc2:**
  - An answer that pauses because the card has no memory left could be copied to RAM before its last step was through, and
    went on from an older state, without an error (Qwen; new in 1.4.3; found by reading, not seen in use).
  - A chat hung for ever with a `--kv-window` set by hand to less than two memory units (in 1.4.2 too).
- **Fixed on the model host since 1.4.3-rc1.** The first fault came with rc1; the others are in 1.4.2 too, for Muse Glimmer
  and NemoChonk:
  - Three or more chats that were answering at once waited for ever, without an error, when the card had no memory left for
    any of them and nothing could be moved off it.
  - After you went back to an earlier message in a chat, a restart could bring back the chat as it was before that.
  - In rare cases two chats with the same beginning were saved under one file name, and one of them was gone after a restart.
  - A request that sets a temperature but no `top_p`, with a config whose `sampling` names none either, was cut at 0.95; now it
    is not cut. A `min_p` above 1 and a `penalty_last_n` above 4,096 are limited to those values.
- **Qwen4-35B-A3B and Qwen3.8-Flash-Next now run on Saguaro's model host** (`saguaro-model`), the program that serves
  Muse Glimmer and NemoChonk, on Linux with AMD cards or NVIDIA cards from Pascal on. Your config starts without a
  change; one with an option the model host does not have starts on `saguaro-qfn` as before, and the start names the
  option. `"SAGUARO_QFN_HOST": "0"` in the config's `"env"` goes back to `saguaro-qfn`. A Mac and Windows stay on
  `saguaro-qfn`.
  - Chats saved by 1.4.2 are read once more from their text. Their old files count to the session folder's size limit
    and leave after 7 days without use.
  - Finished chats stay in RAM as long as there is room (up to 64), so the engine uses more RAM than `saguaro-qfn`; it
    gives it back when RAM gets short.
  - New chats that share a system prompt start sooner: eight agents started together on two Tesla T4s had their first
    token after 18 seconds instead of 47. On a Tesla P40 a new chat beside a 60,000-token read starts after 9.5 seconds
    instead of 54.
  - Known, against `saguaro-qfn`: 16 chats answering at once on two Tesla T4s are mostly 5 to 9 % slower (on four they are
    faster), and the last of 16 short prompts sent together starts 2 to 3 seconds later. When many agents send their next
    question at the same time, each waits longer for its first word (16 agents on four Tesla T4s: 9 to 12 seconds instead of
    5.5), but all of them are done sooner (100 to 105 seconds instead of 127). A long prompt read while new chats keep
    arriving takes longer (60,000 tokens: 82 seconds instead of 74 on two Tesla T4s, 34 instead of 27 on four). One or a few
    chats are level, and long prompts are within 3 %.
  - Known: a cancelled long prompt can take up to about 3 seconds longer to stop than before.
  - The setup and `--update` compile both programs for these models. A full compile takes about 60 % longer (on two
    10-core Xeons of 2013, 8 jobs, one card type: about 34 minutes instead of 21).
- **A likely fix in `saguaro-qfn` for a rare hang with many chats at once:** the engine stopped for a minute and then
  restarted, and every running answer was lost. We saw it twice on two Tesla T4s with 16 agents and fixed the place where
  it stood still. It did not come back in later runs, with or without the fix, so please report it if you still see it.
- **Glimmer now reads pictures and video**, not on a Mac yet. The setup's default pack includes the picture file and builds the
  picture reader; each picture takes at most 4,096 tokens, and a video is read as frames (2 a second, at most 600). On a
  card with no room beside the model, other chats' memory is parked for the encode and given back, or the picture is
  read on the CPU. A picture takes about 2 seconds on a Tesla P40, and about 13 on the CPU of a Ryzen 7 9800X3D. A picture
  sent again is not encoded again (the last 64 are kept in RAM).
- **Muse Glimmer can be set up on the Mac**, text only for now. A chat longer than about 25,000 tokens no longer stops
  the model there while its prompt is read: macOS ended the GPU work because the pieces of a long read kept the screen
  waiting; they are now kept short.
- **The setup shows every published file of a model.** Its picks for your PC come first; below them is one group per
  maker with all of its files, their size and whether they fit. `--quant` names any file directly, for example
  `--quant ISTA-DASLab:IQ2_XXS`. What the setup recommends is unchanged.

Models on the model host (Glimmer, NemoChonk, and now Qwen on Linux):

- **A saved chat's file now grows by what is new** since its last save; before, each save wrote the whole chat again.
  `"session_append": 0` in the model's config (Qwen: `"SAGUARO_SESSION_APPEND": "0"` in its `"env"`) goes back to whole
  files. On Windows the files are still written whole.
- Saved chats carry checksums. A file that a power loss or a bad disk damaged is noticed when the chat comes back. The
  chat then goes on from the save before, if the file still has it, or is read again from its text, instead of going on
  from wrong data.
- If you go back to 1.4.2: it cannot read the chats 1.4.3 saved and reads them again from their text. It deletes the
  files of Glimmer and NemoChonk chats that it cannot read.
- When a graphics card fails during a chat, its last save on disk is kept; before, the chat had to be read again in full.
- A chat near the end of its context could damage memory when it came back from its save. It no longer writes past its
  own memory.
- A chat that leaves RAM for its file now gives all of its RAM back. Before, once more than 64 chats were held, the
  restore points of each chat that left stayed in RAM and were not counted, so the engine grew over time.
- Stopping the engine now ends a prompt read at its next piece, keeping what was read, and an answer at its next step.
  Before, a read ran to its end first.
- Glimmer and NemoChonk: the Models page lists them as working and can switch to them, and the context slider and the
  engine settings reach the engine. In 1.4.2 the page called both broken and saved settings nobody read.
- NemoChonk no longer hangs when it cannot start one of its worker threads; the other threads do its work.
- NemoChonk: a speed switch this card or build cannot run is now turned off at load with a log line naming it. Before,
  it could stay named on without running. Defaults are unchanged.

Qwen on `saguaro-qfn` (a Mac, Windows, and Linux with `SAGUARO_QFN_HOST=0`):

- A chat with pictures answers its next question without reading or encoding the old pictures again (#45, #46, #47, #55,
  thanks to StrikeDeader).
- A reply your client sends back in another spelling is recognised every turn, and one you edited stays edited (#50,
  thanks to StrikeDeader).
- A new chat of the same agent starts from the system prompt of a saved chat instead of reading it again (#48, thanks to
  StrikeDeader). Each saved chat takes about 118 MB more on disk.
- Less work between two turns of an agent: a chat still in memory is not read from its file again, its save waits until
  the chat has rested for 3 seconds, and turns close together no longer copy the whole chat (#49, #51, #54, thanks to
  StrikeDeader).
- A lone chat drafts only the tokens its next step can use (#56, thanks to StrikeDeader).
- A follow-up turn after an answer that ended by itself, also with a tool call, now reuses the reply instead of reading
  it again. Before, only answers cut at the output limit were remembered.
- RAM the engine takes from its experts for a growing chat is now always given back. Before, when a long prompt read
  still used those experts, their RAM stayed taken and unused, and the chat could be refused its memory.
- Mac: a long prompt and the answers beside it now take turns, so the answers go on. The long prompt takes up to twice as
  long meanwhile.

Other models and the setup:

- Tesla P40, Qwen4: the new setting `sm61_pattn_scores` reads prompts with whole-number math. It can change answers
  slightly and is off by default (#53, thanks to Bg983HjPD992).
- Inkling: a chat's save is no longer refused when another save finishes while room is made for it.
- Ling: when an expert cannot be read from the drive during a prompt, the request ends with the error and the next one
  reads the expert again. Before, later answers could be wrong without a message.
- Ling: when recording a step on the GPU fails, the step runs once without the recording, and recording stays off until
  the next start. Before, the next step could fail too.
- AMD: RAM given back to the system now stays given back. Before, it could be taken again.
- The first start after an update no longer compiles an engine that is already up to date. When a start does have to
  compile, it says so first.
- The setup and the update stop when a new engine crashes while it checks your config. Before, a crash counted as "fits".
- A build folder made by another build tool no longer stops the setup or the update.
- Every model has a page of its own, linked from the README and [docs/MODELS.md](docs/MODELS.md).

### Saguaro 1.4.2 (2026-12-26)

A fix for 1.4.1, nothing else changed:

- **Muse Glimmer and NemoChonk Nano start again.** In 1.4.1 their setup finished, but `./saguaro.sh` then stopped with
  "the pack is missing (None)". If you were hit by this: update and start Saguaro again. The model does not have to be
  downloaded or set up again.
- They also start on a card other than the first (`--gpus 1`); 1.4.1 asked the engine for a card it could not see.
- `--parallel N` at a start now works for these two models, and a missing model or drafter file is named.

### Saguaro 1.4.1 (2026-12-26)

The code of 1.4.1-rc2. What changed since 1.4.0 is listed in the prerelease sections below. In short:

- **Muse Glimmer and NemoChonk Nano run at a usable speed.** On 4x Tesla T4, one chat: Glimmer 42 tokens/s, NemoChonk
  (MXFP4) 40. Glimmer is also tested on an RX 9070 XT, a Tesla P40 and an M2 Max. NemoChonk is only fast on Turing
  cards so far.
- **Long chats give their memory back** when they go idle, on the Mac and on AMD too.
- **A long prompt no longer stops the other answers** on an NVIDIA PC with too little RAM for the experts.

### Saguaro 1.4.1-rc2 (prerelease)

- Mac: with little memory free, a chat nobody is using is saved and gives up its memory while an answer runs, also when
  macOS does not warn, and the model's experts then get back the room they had. Measured on an M2 Max with 32 GB: once
  long chats were cleared, short answers came back to 86 to 99 % of their speed (1.4.0: about 50 %). While the long chats
  stay open, short answers stay slower.
- Glimmer: when a GPU ran out of memory while a chat grew, the next step could use memory that was already given back.
  The old memory now stays until the new one is there.
- Qwen: when the picture in a chat was replaced by another of the same size, the chat with the old picture was not saved.
  It is now.
- Qwen: when a very long chat went idle, only the first part of its memory in RAM was given back; the rest stayed taken
  until the chat grew again. The engine now goes on in small steps until all of it is given back.
- Qwen on AMD: RAM a finished long chat gave back was taken again a moment later, because the driver loaded it once more.
  It now stays free. Measured on a Radeon RX 9070 XT after a chat of 340,000 tokens: about 3.5 GB.
- Qwen: near the end of its context, a chat could ask for more memory than its own limit. It no longer does.
- NemoChonk on two or more GPUs: when a long chat took memory from the experts and gave it back, nearly all of the
  experts' work ended up on one GPU of a pair. Both now share it as they did after loading. Measured on Tesla T4s: the
  busier GPU does 54 % of that work again; it was 92 %.
- Glimmer and NemoChonk: a build without GPU support stops at the start when the config names GPUs. Before, it loaded
  the model and read the prompt on one CPU core.
- Several copies of one model: the Monitor and `/metrics` show the memory and the waiting requests of each copy, and the
  totals add them up. A request with a higher priority no longer waits because every copy is full, and a prompt that
  makes a copy fail is not tried on the others.
- When saved chats are deleted to make room, the log line says which limit was reached and its value.
- Known: on a Mac, short answers can stay slower for as long as very long chats are open.
- Known: a long prompt read that is interrupted for another request can end in a different answer than the same read
  without the interruption, also at temperature 0. On a Radeon RX 9070 XT it was 1 of 9 answers (1.4.1-rc1: 1 of 8); both
  answers were sensible.

### Saguaro 1.4.1-beta.1 (prerelease)

- **Qwen on NVIDIA: a long prompt no longer stops the other answers where the experts are read from the model file.** On
  a PC with too little RAM for the experts, every running answer stood still until the whole prompt was read. The read
  and the answers now take turns. On a Tesla P40, with a 95,854-token prompt beside a running answer, the answer's
  longest pause fell from 106.5 s to 2.7 s and it wrote 5,980 tokens instead of 148 meanwhile. The read itself takes
  longer while an answer runs: 223 s instead of 109 s. A read with nothing beside it is as fast as before.
  `SAGUARO_READ_TURNS=0` turns it off. It is off on AMD, on the Mac and in
  the other setups whose answers wait for a read, where it is not measured yet; `1` turns it on.
- Qwen, chats with pictures: the next turn of a chat with a picture goes back to the slot that holds it instead of
  reading everything again (#42, thanks to StrikeDeader).
- Qwen: a chat's memory in RAM that grew while another chat's step was being recorded on the GPU could end the engine
  ("operation failed due to a previous error during capture"). Fixed (#43, thanks to StrikeDeader).
- **Qwen: a request that is short of memory gets it from idle chats first.** Chats that nobody is using are saved and
  give up their memory before a request is refused. A refusal now says how much was missing.
- Qwen: after an answer cut at the output limit, the model saw your next message as part of its own answer. It now sees
  a closed answer and a new message.
- Qwen: an answer that reaches the very end of the context ends at once. It could wait two minutes and then end as out of
  memory.
- **Glimmer: faster drafting with several chats.** Each chat drafts as many tokens as it has use for, and up to 7 chats
  share one step.
- Glimmer and NemoChonk: several copies of one model behind one server, one per GPU or group of GPUs (`"copies"` in the
  model's config). Off by default.
- Glimmer and NemoChonk: when a GPU named in the config is not visible, the message names it and the setting that hides
  it. Before, it said the GPU was short of memory.
- MiniMax-M3.1: a prompt read that ended could leave recorded GPU work pointing at memory it had given back.
- Mac: when macOS keeps warning about memory while an answer runs, a chat nobody is using is saved and gives up its
  memory. After a very long chat the speed can still stay at about half, as in 1.4.0; the fix for that comes later.
- **NemoChonk Nano answers and reads faster on Tesla T4s, and long chats stay on the cards.** On four T4s with the MXFP4
  file: 40 tokens/s for one chat and 65 to 68 for four together. Prompts are read at about 930 tokens/s up to 22,000
  tokens and slower beyond; one of 121,000 tokens took about 170 s. Tesla T4s are the
  only cards this was measured on, so the new paths turn themselves on only on cards of that generation. One line at
  load names them.
- **NemoChonk and Glimmer: as much of a long chat stays on the cards as there is room for** when the whole context does
  not fit; it was always 32,768 tokens. One line at load says how much, and why.
- **Glimmer and NemoChonk: updating while the model runs works.** The update's check counted the memory the running
  model itself holds as taken, said the config does not fit and stopped. It now looks at the whole card.

### Saguaro 1.4.1-rc1 (2026-12-25, prerelease)

- MCP tools: when the output limit ends the answer right after a tool call the model had finished, the call now runs and
  the turn goes on as after a normal stop; a call the limit cut off mid-way still never runs. Before, ending at the limit
  showed the finished call as not run and ended the turn (#39, thanks to Maro-Valenday).
- **A request no longer stops the server while its own save is written.** A prompt that continues a conversation whose
  last turn is still being saved to its file used to hold the whole serve loop until that save landed; it now waits as
  its own state while other conversations are admitted, decode and are stopped as usual, and it reads from what is on
  disk if the save does not land in time. A save whose file is being read at that moment lands on the read instead of
  being dropped. Cancelling a waiting request (`BSTOP`) ends its wait and frees its slot - before, the slot stayed
  queued for the life of the engine and every later request for it was refused. The single-conversation path waits for
  its turn save the same way.
- **Settings › Speed and accuracy** (new section, read-only): the settings that can change an answer and the Turbo
  options, each with its sentence, its default, this server's value and the measurements on record - this server's card
  class first, "not measured" shown as such, the lossy Turbo rows marked apart, and where to set each one. What a
  setting is lives in `config/quality.toml`; the measurements live in their own table, `data/setting-measurements.json`,
  which the measuring tools append to when they are run with `--record` (a number with its card class, its source and
  its conditions, never a guess); `tools/quality_check.py` gates both so no row can drift from the settings schema.
- **Mac, fixes.** The engine gives memory back at macOS's first ask, also while no answer runs, and stays below the size at
  which macOS last asked. It takes memory back three times as fast while a quarter of the RAM is free. A GPU job that macOS ends is a clear error in the log, never wrong text: the engine starts again
  and the request gets a "try again" answer. GPU copies, fills and kernels always run in the order given.
- **A saved conversation removed because the folder holds its 64 files now says so,** instead of naming the size limit.
- **Mac: a cancelled prompt read stops at its next chunk.** A read that was cancelled (or given way to a shorter
  request) ran to its end before - 47 s on a 45K read on an M2 Max; it now stops where it is. macOS's memory asks are
  answered between a prompt read's chunks instead of waiting for the read's end (a warn 4 s into a 129K read no longer
  waits 4 minutes), and the monitor's log line says what it is - `mem.pressure_mac_ask`, an ask posted, not a give
  that ran. The between-chunk drain's cost is **unmeasured** (91.0 s vs 79.3 s, one run each), so the gap has its own
  switch, `SAGUARO_METAL_CHUNK_GAP`, **off until measured** (set it to 1 to time it); the unified drain's switch
  (`SAGUARO_METAL_UNIFIED_DRAIN`) keeps 1.4's default.
- **GLM: `--parallel` takes 1 or more.** The engine's own 8-cap is gone; the setup's menu still stops at 8, so that is
  the product's ceiling now rather than the engine's bound. `SAGUARO_GLM_BESIDE_STREAM` is deleted - a prompt read
  beside a decode under `--kv-streaming` always takes the read's own host copies now (it was on by default; only "on"
  remains).
- **NemoChonk Flash (422B) geometry: not offered yet.** The loader and the Model read the Flash files' own per-block
  geometry (the 52-block block map, the per-block expert types, the file's squared-ReLU clamp) instead of Nano's
  figures; no catalog entry, no setup path and no card measurement yet.
- **Under the hood, nothing changes yet for two families:** the GLM and QFN family seats (`models/glm`, `models/qfn`)
  land as declarations and refusing seats - the engines they describe are still served the way they are today.
- **The engine's failure lines now reach the server.** Four lines the Qwen engine wrote straight to standard output
  were landing on the wrong stream in server mode, so the server never saw them: the two "speculative verification
  failed" errors and, on macOS, the two memory-gauge lines. They go through the engine's protocol writer now, so a
  failed speculative step ends the conversation with a named error instead of vanishing, and the Mac memory gauges
  reach the server as they do on every other card. A lint (`tools/lint/stdout_lint.py`, with its own test in the CI)
  keeps the engine's standard output to protocol lines from here on.
- A request that arrived while the model was unloaded and another program held the card now waits for it, as
  [docs/USING.md](docs/USING.md) said it would. The server asks the engine for its memory plan with the model
  config (`--plan --settings-file <config> --json`, in the engine's own environment) - the Qwen engine answers
  `--plan` only that way, and without it the question was refused and no request ever waited: the load was tried
  at once on a full card. It compares each card's must-stay share of the plan (the weights, and the picture
  encoder's loan on card 0) with that card's free memory, and never the experts, which the planner puts in VRAM
  only when there is room - so a healthy machine does not wait for ever. The free figure counts what this server's
  own engine gives back, and a card that can never hold its share is not waited for. `/api/chat` and `/api/generate`
  read `max_wait_s` in the body too, as every other route does.
- **A past answer's thinking can be left out of the prompt** (`chat_template_kwargs: {"preserve_thinking": ...}`).
  A history used to go back as the model wrote it, reasoning and all, whatever a client asked; now `false` leaves
  out every past turn's reasoning but the last user message's on and after (Qwen4's rule - Qwen4, Qwen3.x and Ling
  honour it through their own templates, and the server serves NemoChonk, whose template has no switch of its own),
  and `"none"` every past turn's, for the very long agent runs.  The default keeps it all, and with it the prompt's
  prefix, so the engine's cache holds.  A model whose renderer has no switch (GLM-5.x, DeepSeek-V4.1,
  ERNIE-5.5-Flash, MiniMax-M3.1, Inkling 2, Muse Glimmer, Hy4-flash) is no longer silent about an asked mode: one
  log line per run per mode names the model and the modes it honours, and `/health` carries the list
  (`"preserve_thinking"`).  A value that is neither true, false nor "none" is a 400.
- **NemoChonk's decode gets the card's own four-way integer dot on AMD.** The expert and GEMV inner dots ran the
  portable byte loop on every AMD card; they now use the card's signed dot4 where it has one (RDNA4 and the CDNA
  parts), which is the same 32-bit result on all of them. No setting, no change to the output.
- **NemoChonk's MoE workers can stay alive between steps** (`NEMOCHONK_LANE_POOL=1`, off until it is measured on a
  card). A step used to start the lane's workers and join them again for every MoE layer; with the switch on they
  are kept and handed the next layer's work, which takes the start-up ramp out of the step.
- **`--bench` says what a step costs, not only what an answer costs.** Beside tokens per second: milliseconds per
  step, and the share of drafts accepted when drafting is on. In a `--compare` run the two builds' engine-visible
  environment is printed side by side, so a default one build sets and the other does not is said; and two builds
  that size their expert caches differently no longer refuse the comparison - the difference is named in the
  output instead, with the figures that would show what it costs.
- **The Qwen engine says so when the operating system will not give memory back.** A trim that unmaps the pages a
  conversation no longer covers reported that RAM as released while the process still held it whenever the OS
  refused the discard. It now logs one line per trim with the error number and the bytes really still held.
- **A session folder that drops a conversation says which limit it hit**, with its number: its size cap in MiB or
  its file limit. Both used to answer "over the folder's cap".
- **The automatic GPU choice names every card it picked.** The line listed the GPU numbers but showed only the
  first card's name and architecture, so a second card chosen was never named.
- **A drafting run can be measured per position.** The NemoChonk model runner takes `--draft-trace <file>`, and
  `tools/nemochonk/draft_picks.py` reads such a trace into per-position offered / matched / reached-prefix rates
  and the acceptance that counts - the figure the drafted-rows headline is made of.
- **A research note on what every layout would cost, per card.**
  [docs/research/LAYOUT-PRICING-nc-gl.md](docs/research/LAYOUT-PRICING-nc-gl.md)
  prices each NemoChonk / Glimmer layout that exists on 4x T4, 2x T4, 1x P40 and 1x RX 9070 XT (bytes read per
  step, launches, card-to-card messages, file and line for every figure), names the two that cannot work, and
  checks the formula against the measured 22.1 tokens/s. Nothing to install; the numbers are estimates until the
  card runs behind them.
- Setup no longer trusts a model file it checked a moment ago. Its "verified" record was keyed on the file's size
  and modification time alone, and on ZFS a same-size rewrite can keep both, so a file damaged in place kept passing
  the check with no warning - setup would use a corrupt model. The record now also carries the file's change time
  and its inode, and a file written in the last few seconds is checked again on the next run instead of cached, so a
  damaged file is re-checked while an unchanged one still is not read again.
- On Windows, the setup's stop now names the check that refused it. The OS-prep checks merge into one run of lines and
  the last of them headlines the stop; a refusing check (the room to pin RAM) ahead of a later check that only warns
  (which clang-cl compiles the engine) could let the warning headline the stop before. Refusals merge last now, so the
  stop headlines the refusal.
- **The KL compare tool warns about an unfinished reference.** Comparing an engine run against a BF16 reference whose
  own run crashed part way now prints a warning: `tools/qfn/kl.py compare` says the reference is marked partial and
  covers only the prompts it holds, so the scores and the ranking are over that incomplete set.
- **Mac: the 2 s memory report no longer over-reports while the expert arena grows.** The report composes the
  kernel's region walk and the Ledger's copy of the records at two instants; an arena grow or give-way landing
  between them (a region mapped, a record moved) made the report count bytes the copy did not know - one 12-23
  run's report stood 2039 MiB over the real footprint while the arena grew back 790 slots, holding 20 untagged
  regions with records=0, and was right again 6 s later. The report now carries a change counter around its whole
  take: an arena move during it re-takes the report (at most 3 takes), and an arena that never stands still keeps
  the last good report and says so (`mem.report_skipped`). No lock is held over the walk - an answer never waits
  for a report.
- **The release check builds on an older system first.** Before a release reaches any PC, every engine and the CPU
  tests are compiled in an Ubuntu 22.04 / GCC 11 / CUDA 12.0 container (`tools/old_compiler_check.py`; skipped, and
  said so, where docker is missing). 1.4.0-rc1 did not compile there and nothing noticed.
- **Muse Glimmer is several times faster.** Its weight products, output head and drafter now run on kernels made for each
  card: the T4's INT8 matrix units, the P40's INT8 dot products, the RX 9070 XT's own instructions. A decode step is
  prepared once and replayed, prompts are read 2,048 tokens at a time, and the next token is picked on the card. On
  4 x T4 with Meta's Q4_K at the default sampling: one chat writes about 37 tokens a second, two chats 62 together,
  four 80 (200 tokens each, prompt reads included); a code answer without thinking ran at 62-64. An 8K prompt is read at about 1,150 tokens a
  second. `SAGUARO_GLM_MMVQ=0` and `SAGUARO_GLM_GRAPHS=0` bring the old route back; the log says so at load.
- **Muse Glimmer drafts as many tokens as pay off.** The number follows how many drafts hold and what a step costs, and the
  drafter rests while its drafts cost more than they win. `"draft_fixed": true` in the config keeps the fixed number.
- **NemoChonk and Muse Glimmer: chats share what they have in common.** A new chat with a system prompt already read starts
  from it, also after a restart (8.5K tokens with 2.6K shared: first token after 6.7 s instead of 9.5 s on 4 x T4). Saved
  chats are read and written in the background, a stopped answer goes on where it stopped, a thinking budget now works,
  and a chat short of memory waits for room instead of failing. 128 MiB of each card stay free past the chats, so another
  program that takes some memory no longer ends the engine.
- **Muse Glimmer: a long prompt is read beside running answers.** On 4 x T4 (two pairs) a 27.8K prompt took 39.5 s beside
  an answer (about 25 s alone), and the answer went on at 19 tokens a second (34 alone); before, it nearly stood still. Among
  several prompts the one with the least left goes first, and none waits more than about 20 s for its turn.
  `"decode_share": 0` in the config brings the old order back.
- **Muse Glimmer can think for a long time, and the thinking counts against the token limit.** With a small `max_tokens` the
  answer can end empty (finish reason `length`). On a puzzle-like question 2 of 4 runs were still thinking after 6,000
  tokens; asked in plain words, 4 of 4 answered after 999 to 2,928 tokens. Leave room for it in `max_tokens`.
- **Muse Glimmer on one smaller card:** what does not fit stays in RAM and is read from there each step, as little as the
  context in use needs, instead of a refusal.
- **See the whole setup without changing anything.** `./saguaro.sh --setup --preview` walks every question and says
  what it would download, build and write instead of doing it, then shows what was chosen, why it was recommended and
  the config it would have written. `--preview-pc NAME` pretends another PC (`--preview-pc list`), `--all-text` prints
  every model's menu text.
  A preview changes nothing outside its own folder: real model folders are only read, any other change is refused by name.
- **NemoChonk's and Muse Glimmer's setup checks the memory plan** with the engine it just built, before the first
  start: it says what does not fit and offers the nearest pair that does. Keeping the config is always accepted.
- **Ranks, one step further.** A request with a queue level but no rank now gets that level's rank (high 8, normal 5,
  low 2, within its ceiling). On QFN and Qwen4, `SAGUARO_RANK_SHARE=1` gives a higher-ranked answer more of each step's
  drafts, and no running answer waits more than 8 steps; off until measured.
- **RAM given back to a growing conversation is only what it asks for,** saved read-aheads last. On Windows the turn
  captures and the parked pool are now capped by the PC's RAM as on Linux. `--update` keeps a speed setting when its
  off switch is set for the whole machine.
- **NemoChonk: a faster route, off until measured on a card.** `NEMOCHONK_MMVQ=1` runs the UD files' Q4_K / Q5_K / Q6_K
  dense rows on QFN's kernels, and says so in the log at load.
- **A long prompt that was paused reads on in the same steps,** so its answer is the one an unpaused read gives.
- **AMD on Linux: the expert cache is sized from the card's real free memory,** counting what the desktop and other
  programs hold. Before, it could fill the card past the planned reserve.
- **A guide for trying Saguaro on a card we have not tested:** [docs/TRY-YOUR-CARD.md](docs/TRY-YOUR-CARD.md).
- **The setup treats every NVIDIA card by its generation and memory, not by its name.** Four Tesla T40s, or other cards with
  more memory than a T4, get Hy4-Flash's four-card layout and its 131K context instead of 32K. Two cards that each hold all of
  Inkling 2 Mini set up on one of them instead of stopping. Where memory is short, Qwen4 offers the quant with the most
  context, and the larger one where that costs no context and fits on the cards. The advice to lock the clocks comes with
  Qwen4's and Hy4-Flash's layer splits whatever the NVIDIA cards are called. Not run on these cards; checked with pretend PCs.
- **The Monitor shows load, power and temperature with a single graphics card too** (#41, thanks to fdh-jewe).
- **Requests with a rank: a low-ranked request no longer stops the queue.** When a long read had given way while one waited,
  or when a rank-0 request had waited long for memory, no new request started until the low one had aged - with rank 0 for
  good. A conversation's own level, set on the Monitor, now moves its turns' rank too; a rank the client named stays.

### Saguaro 1.4.0 (2026-12-24)

1.4 replaces the 1.3 line. Its main change is how memory is handled: a conversation that needs more memory waits for
it instead of being refused, and a config that asks for more than the machine has gets a warning instead of a stop.
This section says what 1.4 is for a user. The prerelease section below lists the fixes of each beta. Every renamed
setting is in [docs/UPGRADING-1.4.md](docs/UPGRADING-1.4.md).

- **Two new models: NemoChonk Nano (Mistral 5) and Muse Glimmer 1.5 30B (Meta),** on a new shared engine program,
  `saguaro-model`. Text only for now, on NVIDIA and AMD, not on the Mac, and not tuned yet: the performance work
  comes in 1.4.1. With several cards the
  layers are shared out over them. Contexts go up to 1M. NemoChonk Nano's output (MXFP4) matches llama.cpp's at KL 0.0037
  (the same top token at 97.9 % of 2K positions). The setup offers both (`--model nemochonk`, `--model glimmer`); they
  are no PC's default. [NemoChonk](docs/models/nemochonk.md), [Glimmer](docs/models/glimmer.md).
- **The memory runtime.** When the Qwen engine loads, it works out what the context and the number of parallel answers
  need on each card and in RAM. If the machine is short, it says what is missing and which context fits, and loads
  anyway; `/metrics` shows it too (`saguaro_overallocated`, `saguaro_overallocation_shortfall_bytes`). While it runs, a
  conversation that needs more memory waits, and the expert cache and idle conversations give some back. A refusal for
  lack of memory is the last resort. `"memory_mode": "dedicated"` in the config's `"settings"` block locks the memory at
  load, for a machine that only runs the model; if the lock fails, the load goes on without it and says so
  (`saguaro_pin_failed`).
- **`--update` checks the memory plan** of every Qwen config with the new engine. A context that does not fit in VRAM
  and RAM together gets a warning with the numbers. When a card cannot hold its own share, a terminal offers the
  suggested context, the config as it is, or cancel; without a terminal the update stops and puts the old version back.
- **A list of settings, `config/settings.toml`.** It names every user setting with its type, default and range. The old
  options and config keys keep working and are still the ones to use. The newer settings (`memory_mode`,
  `ram_cap_mib`, `vram_cap_mib`, `full_context_conversations`, `oom_priority`, `ignore_machine_profile`, `turbo`,
  `no_peer`) and the engine switches of 1.3.11 to 1.3.13 go into the config's `"settings"` block. The Qwen engine stops
  the load on a key it does not know and names it; `python3 tools/settings_schema.py <config.json>` checks a config
  before a start. [docs/SETTINGS-TOML.md](docs/SETTINGS-TOML.md).
- **Priority reads (opt-in, `SAGUARO_PRIORITY_READS=1`).** A request can ask for a queue level in its model name
  (`"<model>:high"`, `:normal`, `:low`), for programs that cannot set a request field. The request's own `priority` and
  the `X-Saguaro-Priority` header win over it. While a high request reads or answers, a lower one's prompt is read only
  in the gaps, and it keeps what it has read. A low read still gets at least `SAGUARO_PRIORITY_LOW_MIN_SHARE` (0.25) of
  a full chunk each turn. While it is on, `/metrics` counts requests by priority.
- **Holding your GPUs for other work.** `./saguaro.sh --hold-cards "<reason>" [--cards 0,1] [--for 2h | --until HH:MM]
  [--who NAME]` keeps Saguaro off the cards; `--hold-status` shows the holds and `--release-cards` ends them. During a
  hold a start stops before it touches a GPU, with one line and exit code 75. A running server does not load its model
  again and answers 503 with the reason. No hold lasts longer than 24 hours. `tools/card_hold.py guard -- CMD` puts the
  same check in front of other programs. Under systemd use `RestartPreventExitStatus=75`.
  [docs/USING.md](docs/USING.md#holding-your-gpus-for-other-work).
- **Saved conversations are a cache.** A save belongs to the model, the settings and the engine version that wrote it.
  When one of those changes, the next start deletes the saves that no longer match and reads those conversations again
  from their text.
- **An answer that runs out of RAM waits instead of ending the engine.** When a long chat (131,072 tokens, 163,840 and
  so on) needed more RAM for its context while the machine was near its 4 GiB reserve, the engine stopped with "host
  copy is not backed" and every answer was lost (seen on a 31 GB PC with a P40). Now that answer waits, idle chats give
  their RAM, and it goes on when there is room; other answers keep running. If nothing can make room for 120 s and no
  other answer is running, that one answer ends. Its text and conversation are kept, and a note gives the numbers.
- Mac: two chats at once could disturb each other. When a chat's short prompt was read while another chat had just been
  read or was answering, the other chat took over a few tokens of the wrong conversation (seen as a red picture called
  "yellow", the colour in the other chat). In every Mac version since 1.3.4; other machines were never affected.
- **Mac: reply tokens at the right positions with pictures and parallel chats** (wrong since 1.3.4). Conversations saved
  by an older Mac build can hold the wrong positions, so the first start deletes them. NVIDIA and AMD are not affected.
- **Mac: drafting is repeatable, and on by default.** Qwen4-35B-A3B's drafter could read its data while it was still
  being written, so the same question could get another answer after a restart. That is fixed: drafted text matched
  undrafted text on 54 of 54 checks, the same over 5 fresh starts. `--drafting off` at setup turns drafting off.
- **Mac: 3 GB of the GPU's memory share stay free** when experts are streamed from the SSD. A larger
  `SAGUARO_METAL_ARENA_GB` in the config is lowered to fit, and the log says so: on an M2 Max with 32 GB, 14.4 GB
  becomes 12.79 GB. Measured there with Qwen4-35B-A3B UD-Q4_K_XL, fresh starts and 2K-token prompts: two chats at once
  write 27.6 tokens/s together (1.3.13: 28.1), one chat 25.0 (1.3.13: 24.6).
- **A picture question no longer waits for a running text answer.** The picture is read beside it. One picture is read
  at a time.
- **A long prompt with drafting no longer fails on a card that cannot use registered host memory** (#31; seen on a P40
  under Windows with `--kv-resident`): "mtp prefill: an illegal memory access" at the end of the prompt. Past 262K tokens
  the drafter now also uses the right positions on NVIDIA, so its drafts are accepted as often as below.
- **The Windows build compiles again** (#31). Two names in the code clashed with names in the Windows SDK. A test now
  finds such names. One log text changed: `ik2::k::pascal::` is now `ik2::k::pascal60::`.
- **Tesla P40: about 5 % faster again in the Qwen engine than beta.2 and later** (#30; measured on two P40s, reading and
  writing alike). A compiler flag meant for the other engines had reached it.
- **Tesla P40: the faster expert kernels are on by default** (`p40_expert`; Qwen4's Q5_K and Q6_K experts). Without them a
  P40 loses 14-22 % of its answer speed (#34). They add the same terms in another order, so a near-tie can pick another
  word. `"p40_expert": false` in the `"settings"` block turns them off; then the answers match the plain kernel's.

- **No expert is left out unless you ask for it.** A config with one conversation at a time could skip rarely used
  experts that were not in VRAM, on NVIDIA cards and the RX 9070 series (also in 1.3.x). On a Tesla P40 that changed a
  word of an answer after a pause. It is off by default now; `SAGUARO_ROUTE_TAIL_SKIP=7` in the config's `"env"` turns
  it back on.
- **A server no longer starts more open than its config says.** `api_key`, `allow`, `host` and `cors_origins` inside the
  `"settings"` block were ignored without a word (1.4.0-rc1). Now the start stops and names the key and its right place.
  An error in a key's priority no longer prints the key.

**Upgrading from 1.3.x** - run `./saguaro.sh --update` and restart. The full list is in
[docs/UPGRADING-1.4.md](docs/UPGRADING-1.4.md):

- `--update` updates the installed configs. A switch in `"env"` that only repeats the built-in value is removed (the old
  config is kept beside it, `.bak-<date>-pre-live-config`); others stay. `DS4_*` and `HY4_*` names get their `SAGUARO_`
  prefix. Qwen4's draft floor moves from 0.7 to 0.5 where the config has the old value. Turbo is written into the config
  of a model that has it set up.
- 18 `SAGUARO_*` switches of 1.3.11 no longer work: they are settings now. 6 switches of 1.3.12 and 1.3.13 are settings
  too, and their old names still work. `--update` moves all 24 from a config's `"env"` into its `"settings"` block.
- The first update can stop with `could not check out v1.4.0: Aborting` when old files were copied into the folder, and
  `git pull` does not work from the branch `main`.
  [What to do](docs/UPGRADING-1.4.md#if-the-first-update-stops).
- 13 switches are gone. Four now always use their earlier default (`SAGUARO_GLM_KDA_GRAPH`, `SAGUARO_GLM_CPU_PIN`,
  `SAGUARO_GLM_MULTI_BOUNDARY`, `SAGUARO_SM75_Q8G_ROWS`); nine were never read. A start names each one it finds.
- To go back: `./saguaro.sh --update --ref v1.3.13`. Conversations saved by 1.4 then start fresh.

**Known differences**:

- Text at temperature 0 is not identical to 1.3.x on every machine. **Tesla P40:** the grouped expert kernel's new order
  of adding (above), and memory given back at other moments. **Mac:** the two fixes above. **Tesla T4 and RX 9070 XT:**
  no cause was found in the code. A config that still sets one of the 18 switches gets the default instead;
  `python3 tools/resolved_settings.py --arch sm_61 --config <config> --other <the 1.3 install>` lists the differences.
- Turbo is the one mode that trades accuracy for speed. The model's config says whether it is available and at which
  level (`settings.turbo`). A chat turns it on with the page's button, a request with its own `turbo` field. Every Turbo
  reply says its level (`saguaro_turbo`), and its caches are kept apart from exact chats. Where the config does not offer
  it, a request that asks for it is refused.

### Saguaro 1.4.0-beta (prerelease)

The 1.4 prereleases: the 1.4 rework, with no intended change in how a model answers. Test releases for the gates
on every host, not release candidates.

**1.4.0 - since rc2**
- The release check now measures the engine's RAM over hundreds of answers, and fails when RAM that no part of the
  engine accounts for keeps growing. rc2 grew by about 20 MB an answer, and no check saw it. The engine's
  `host RAM ledger` log line counts swapped-out memory too (`VmSwap`).

**1.4.0-rc2 - fixed since rc1**
- **The engine's RAM grew with every answer** (since 1.3.x). Three things kept RAM nobody needed: a copy of each slot's
  whole chat after its save, saved chats read ahead for a request that then did not need them (up to 32), and, with
  several cards, freed checkpoints. They are now bounded, named in the "host RAM ledger" log line, and given back
  before any expert, chat or context memory when RAM is short.
  On AMD cards under Linux a fourth one grew by about 10 MB an answer inside ROCm's own runtime: its list of finished
  commands was never reused (12.8 million entries after 900 answers). The Qwen engine now has the runtime stamp its
  copies, which marks them finished. On an RX 9070 XT speed stayed the same. Not measured with several AMD cards.
  `SAGUARO_HIP_COPY_STAMP=0` turns it off.
- **A saved chat could be written over by a new one** (since 1.3.11). When a new chat opened with the same text as the
  chat its slot held (the same first message or system prompt), the engine took it for that chat gone back to its start:
  it dropped the rest and saved the new chat into its file. Now a request that would drop more than half of a chat is
  another chat, and the old one is kept in RAM and on disk.
- Setup and `--update` check the memory plan on the cards the config uses, not on every card in the PC. Before, a small
  second card (3 GB, for example) could end the setup with "this model cannot run on this machine", or stop an update.
- Setup no longer stops on the context it recommended itself: Qwen4-35B-A3B on one NVIDIA card of 8, 10 or 12 GB with
  64 GB of RAM or more. It recommended 1M, then refused it at the last step. It now recommends a context
  that fits, 512K or 256K.
- Setup no longer crashes on a config whose `"gpu"` is a plain number (`1` instead of `[1]`).
- The engines build with GCC 13 and older again (Ubuntu 22.04 and 24.04): rc1 could not be compiled there.
- `--update` notices every engine change. A change only under `runtime/`, or in the engine of NemoChonk and Glimmer, was
  answered with "already up to date", and the old engine went on under the new version.
- After a cancelled `--update`, the next one builds the engine and the picture reader again. Before, it could say
  "up to date" and keep the old ones under the new version.
- Setup after a card change compiles the engine for the new card when it also moves an older build folder to Ninja, and
  `--nvcc`, `--host-compiler` and `--isa-floor` count there. Before, it compiled for the old card.
- Web page: one damaged chat in the browser's storage no longer stops the page from starting (#38). It is skipped with a
  note, the other chats load, and the model's name and the tools no longer wait on the chat store.
- NemoChonk: unsloth's UD-Q2_K_XL and UD-Q3_K_XL answer. They loaded and then failed on every request ("dense weight
  type 14"), because their shared experts are stored as Q6_K.
- MCP tools: a call that leaves the server's name off (`replace_in_file` for `workstation__replace_in_file`, as Qwen4
  sometimes writes it) runs the one tool it can mean (#39). When it fits none or several, the model gets an error with the
  right names and can try again. Before, nothing ran and the answer just stopped.
- Qwen4: the log and `/health` show `xhigh` as `xhigh` (#38). They said `max`; the model always got `xhigh`.
- A conversation resumed while its last save was still being written waits for that save instead of reading the whole prompt again.
- Mac: when the server is killed or crashes, the engine now ends too. It used to keep running and hold its memory.
- Tools: the engine runs of `tools/qfn/kl.py`, `tools/qfn/speed.py`, the calibration and `--bench` now use the config's
  `"settings"` block, as the server does (#33). Before, every key in the block was off in those runs, so a comparison
  of such a key measured nothing.
- `--update` removes a switch from a config only when the built-in value for that config's own cards is the same.
  Before, another card family's value was enough: on a Tesla P40 it removed `SAGUARO_MMQ_DIRECT=1`, a T4 default, and
  long reads got slower (#34; found and traced by Bg983HjPD992).
- `--update` moves renamed switches into the config's `"settings"` block (#34). 1.4 no longer reads 18 speed switches of
  1.3.11 from `"env"`, so a config with `SAGUARO_SPEC_PIPE=1` lost it without a word (15-29 % slower answers on two
  P40s). The update moves each one, names it, drops names that no longer do anything, and keeps a copy of the config.
- A prompt read or an answer pausing about half a second to a second, once a minute, with one card sitting idle:
  something on the host reading PSS or `/proc/<pid>/smaps` of the engine's process (Proxmox's ksmtuned runs
  `ps -C kvm -o pss` every ~61 s, and some monitoring agents do the same) blocks the engine's launching thread.
  The troubleshooting page carries the symptom, the cause and the fix - RSS instead (`KSM_PS_METRIC=rss` in
  `/etc/ksmtuned.conf`), or stop the tool (GitHub #33).
- Mac: the engine leaves 3 GB of the GPU's memory share free when experts are streamed from the SSD, and lowers a larger
  `SAGUARO_METAL_ARENA_GB` to fit (the figures are in the 1.4.0 section above).
- Release gate tools: the clock check reads the driver's lock first (a locked card sags below the pin under load),
  and p3_exit, the G4 residency pin and the host-alias fix landed with them.
- The setup's new-model menus are the same on every PC. NemoChonk Nano offers its five published files (the first
  screen's Q2_K and MXFP4 from ggml-org, and under "more published files" unsloth's UD-Q2_K_XL, UD-Q3_K_XL and
  UD-Q8_K_XL); Muse Glimmer 1.5 30B offers six packs (the first screen's Meta INT4 Q4_K - the default - unsloth's
  UD-Q5_K_M and ggml-org's Q8_0, and under "more published files" Q4_K_M, UD-Q5_K_XL and UD-Q6_K_XL), each pack
  the model file plus its drafter. Every entry shows its size and whether it fits this PC; a file too big warns and
  asks to confirm, and is never refused. Text only in this release - the model host serves no pictures and no
  picture encoder is downloaded. NemoChonk Flash is not offered yet: nobody has run it on Saguaro's engine.
- Glimmer's DFlash-2 drafter runs end to end: drafts are verified against the model, and the engine's done line
  reports the drafter's acceptance per position.
- More published files are readable. The engines now read the weight formats the low-bit unsloth files use:
  NemoChonk adds Q3_K and IQ4_XS, Glimmer adds IQ2_XXS, IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS and BF16. NemoChonk's
  UD-IQ3_XXS and Glimmer's BF16 and UD-IQ4_XS files are therefore importable as published (`--import-model`);
  the menus are unchanged. Still held (refused at load, the file named): NemoChonk's UD-IQ2_XXS - its IQ4_XS
  tensors are dense and the card build's dense path does not read them yet - Glimmer's remaining IQ2/IQ3,
  UD-Q2_K_XL and UD-Q3_K_XL files, the NVFP4 files (Blackwell-only) and every picture encoder.
- NemoChonk: unsloth's files, whose dense weights are Q4_K, Q5_K and Q6_K, load on the cards, also when two cards work as
  a pair.
- Tesla P40: the faster expert kernels are on by default (`p40_expert`; Qwen4's Q5_K and Q6_K experts, #34).
  Without them a P40 loses 14-22 % of its answer speed. `"p40_expert": false` in the config's `"settings"` block
  turns them off, and the answers then match the plain kernel's (the 1.4.0 section above).
- Tesla P40: the `--vram-elastic` give path runs again (the P40 elastic-start fix). The engine's memory yield now
  fires exactly where the expert give would run, so the give a P40 config asks for happens instead of being
  refused, and the expert cache opens in VMM as on the other cards.
- The Qwen engine build compiles its own headers first: the engine's own include directory now comes ahead of the
  top-level one, so a stale top-level header can no longer shadow the engine's.
- Release gate tools: the gate's resumable batch runs stamp every recorded line with the tree, the config and the
  build and move another tree's, config's or build's lines aside before the first run (a batch no longer resumes
  stale lines); the gate's steps clean up the session saves they write and refuse a full disk before the card
  protocol (a full disk no longer fails a later step with a misleading "auto session cap 0 MiB"); and the
  long-context check runs with thinking off.
- Qwen: a picture sent while other requests were running reaches the model (#35, thanks to StrikeDeader). Before, the
  prompt could be read without its picture, and the model did not see it at all.
- Qwen: a picture conversation resumes past its first picture instead of reading its history again every turn
  (#36, thanks to StrikeDeader). In StrikeDeader's own test the same 15,270-token request went from 10.6 s to 1.0 s.
- Qwen: the engine no longer hangs when the picture encoder stops while a prompt is being read (#37, thanks to
  StrikeDeader). The read and the encoder's VRAM waited for each other until the stall watch ended the engine after 60 s.
- Windows: the Qwen, GLM, DeepSeek and MiniMax engines and the new `saguaro-model` compile again. rc1 stopped in
  `lock.cpp` (#40, thanks to Maro-Valenday) and in several places after it. Compiled and started on a Windows PC
  without a GPU; not yet tried with a card.
- DeepSeek-V4.1-Flash-1017: the setup lists unsloth's sizes first and picks UD-IQ2_XXS (UD-IQ1_S on a smaller PC). The
  Maya, EXL3 and abliterated files are under "more published files". An existing install keeps its files.
- MCP: when a tool's server crashes, the error always says why. On a busy PC the reason could be missing.
- Qwen with pictures: a text question that came in right behind a picture question could be read with the picture's
  positions, which can make its answer worse. It is read with its own now. (Found by reading the code; in 1.3 too.)
- Windows: the Hy4-Flash, Inkling 2 Mini and Ling-3.2-air engines build and start; before, their setup stopped at the
  engine. No engine has run on a Windows PC with a graphics card on our side yet: tell us how it goes.
- Windows: GLM-5.3-Flash's engine builds without the CUDA toolkit's NVTX part (it only labels ranges for a profiler), and
  building the Qwen engine no longer writes about 100,000 lines of compiler warnings.
- New speed paths for NemoChonk and Glimmer are in, off until measured on a card: `SAGUARO_GLM_MMVQ=1` (Glimmer's
  decode MMVQ route), `NEMOCHONK_MMVQ_IL=1` (the decode GEMVs' rows-a-warp tables), `NEMOCHONK_GDP_FUSED=1` (GDP's
  fused decode chain) and `NEMOCHONK_GDP_ROLLBACK=replay` (GDP's verify rollback by replay). With nothing set the
  1.4.0-rc1 paths run; each path answers the same bits as the other.

**1.4.0-rc1** - the first release candidate: the same code as beta.16 (gated on 4 x T4, RX 9070 XT and P40; no change since beta.16).

**Fixed since beta.15**
- Saved conversations are a cache again: a save another model, config or build wrote is removed at the next start
  (beta.15 kept such saves aside in `foreign/`); a Mac save from before the position fix is removed the same way.
- Mac: `--drafting off` on a re-setup drops `--mtp` again (beta.15 kept it with `--mtp-max-t 1` to protect the saves).
- A conversation grown past ~512K tokens could be refused mid-read ("the K/V staging and the backed context hold 524288 cells"):
  the host K/V copy now grows in bounded steps until it covers the whole read (wrong since beta.15, CUDA and AMD).

**Fixed since beta.14**
- NemoChonk Nano and Glimmer run on the new model host (one host for every model family as they move over); NemoChonk keeps every expert in VRAM on 4 x T4 at 1M context, uses the model's own chat template, and its expert-parallel pairs stay correct when long conversations take memory back.
- Mac: drafting is on again by default - a reply's rows now rotate at their real positions with pictures and parallel chats (wrong since 1.3.4), the drafter's prompt pass waits for its inputs, and a K/V growth no longer copies cells the GPU is still writing (since beta.14). Conversations saved by an unfixed Mac build are not continued.
- Saved conversations: a changed model or config keeps the old saves aside in the session folder's `foreign/` area instead of deleting them, and brings them back when the identity matches again.
- A picture question sent while a text answer runs no longer waits for that answer to finish.
- P40 (GitHub #32): `SAGUARO_BATCH_SELF_COMMIT` with `SAGUARO_BATCH_GDN_GROUPS` no longer gives wrong text. P40 (#30): the `-dlcm=ca` build flag is gone.
- The card hold: a test can hold the cards so a production start waits instead of taking them (`./saguaro.sh --hold-cards`).
- Batch slots grow back after a long conversation shrank them; Windows builds again (`far`/`small` names); `--plan` counts every block; release notes and upgrade notes for 1.4.0.

**Fixed since beta.13**
- Mac: decoding is back to full speed after macOS memory pressure. On beta.12 the expert arena stayed short after a pressure warning at load (35-43 tok/s against 46.6-47.0 before): queued gives now run as one give of their sum, a warning that outlasts macOS's lag gives again, and the arena's grow-back retries every 5 s until it is back.
- Mac: the memory ledger's report runs on its own thread (it took 570-680 ms on the serve thread every 2 s), and a decoding conversation's K/V grows on the memory thread instead of stalling the step.
- Mac: the memory accounting matches macOS's own footprint figure (pages the GPU alone touched, lazy K/V capacity and the weights file's clean pages are no longer counted), and /metrics reports step host time and K/V grow stalls.
- Mac: one memory sampler per fact, shared by the engine and the probe (no change in behaviour).
- Release tools: the P3 exit kit measures the beta install's own engine build and its own /metrics (it read production's), and the Mac memory reconcile check reads only at a quiet moment.
- Internal: the read-beat code moved out of the engine's main loop into its own unit (same tokens).

**Fixed since beta.12**
- AMD: the Qwen engine builds again (beta.11 and beta.12 stopped at `hip/hip_runtime.h: No such file or directory`).

**Fixed since beta.11**
- Mac: the Qwen engine builds again (beta.11's stock update stopped at `stubs.cpp: out-of-line definition of 'native' does not match`).

**Fixed/changed since beta.10**

*Fixes*
- A request could be answered with another request's tokens (since beta.4): when the engine placed a new request on a slot the moment the previous one finished, both read the same line queue, so a normal request's answer started with a high request's tokens and the other request hung. Each placement now reads its own slot lines; both requests get their own tokens (a test that failed this way now passes).
- A pause (a low or normal answer cut for a higher request, or a fair-share slice) no longer changes the answer: the resumed answer used to re-read 37 of its own tokens as prompt and went on differently (117 tokens against 113 for the uncut control); the cut now resumes past every token the engine had written. The "prompt read continued" line under --batch now shows the real reuse (45,312 tokens, where it said 0 of 59,903). Qwen4 under --batch, seen on a Linux/HIP host and a Mac.
- P40 (32 GB host): a fresh load could answer the same greedy prompt differently - 2 of 5 fresh loads did. The first memory-pressure reading after a load counted the load's own stalls as host pressure, so the engine emptied its expert RAM tier and took it back seconds later. Pressure is now measured over the monitor's own interval, not the kernel's 10-second average.
- The engine no longer aborts when the server shuts down after a failed conversation save (2-card layer split with elastic slots, NVIDIA; "free(): invalid pointer" on exit). A failed save is logged and skipped - the conversation is read again from the start next time - and the engine keeps running instead of exiting with "kv_stream: reset: invalid argument". On a 2-card split the first card's part of a save now runs on the first card, so the save works when the second card is the one short of VRAM (issue #28; from 1.3.12).
- A long conversation coming back after giving its memory up is no longer killed as hung (from 1.3.13): on a busy host pinning a ~258K-token conversation's K/V took 41.9 s with no heartbeat, the engine ran no window for 62 s, and the 60 s watchdog stopped it, cutting every running answer. Each finished pin or release step now counts as progress, and the stall report names the stage.
- A slow disk no longer stalls every chat while conversations are saved (issue #16, from 1.3.12): on a SATA SSD, 8 chats at once had gaps of up to about 30 s in which none got a token. The log, the token count (written at most every 5 s) and the save writes (the disk is waited for every 512 MiB, `SAGUARO_DIRTY_CAP_MB`, 0 off) are off the request path. The before/after on a slow disk is not measured yet.
- NVIDIA and AMD: repetition, presence and frequency penalties apply to every request (from 1.3.12). Batch slots ignored them before, so the loop guard's escalation did nothing. A greedy request without penalties is unchanged.
- Batch slots accept a request's `logit_bias` on NVIDIA, AMD and Mac (up to 1024 entries; a longer list is answered 400, never cut). The blanket refusal is gone.
- A request with `experimental_speed_projection: false` gets the exact (unprojected) answer on an engine with a control vector loaded. Before, it silently got the projected one. The request runs alone while it reads and decodes; other requests wait and are retried.
- With `SAGUARO_PRIMARY_DEVICE` other than 0 and no layer split, --batch slots were carved and copied on card 0 while the session was on the primary card. They now use the primary card.
- The server no longer aborts at exit with a crash report from its GPU-telemetry reader: the reader killed at shutdown is now marked as ending, not crashed.
- Mac IK2: the engine builds again on 1.4. beta.10's stock update stopped with `mtl_ledger.hpp:30:10: fatal error: saguaro/mem/ledger.hpp file not found`.

*Memory runtime*
- A request that cannot get memory when it is admitted waits, marked "solo", and is retried; it is no longer refused with the RAM / VRAM / slot-budget wording. The per-card slot budget (`SAGUARO_ELASTIC_SLOTS_MIB`) is no longer a setting: it stays at its former default, 1024 MiB.
- The unused `SAGUARO_SLOT_TAKEOVER*` settings are removed; no behaviour changes.
- Faster decode with one conversation (from 1.3.13, PR #22): the side branches of a batch window run beside the main one. 2 x T4: +2-4 % one chat, +1.5-2.7 % two chats. P40 (sm_61): on by default (`SAGUARO_SIDE_MIXER=2`), measured +1-3 % one chat, +1-7 % two chats, reads equal, same output.
- P40 (Pascal): a GDN decode step with fewer waits on memory (from 1.3.13, PR #23). An opt-in int8 path for the prompt's Q8_0 dense projections: `SAGUARO_SM61_DENSE_MMQ=1`, with `SAGUARO_SM61_DENSE_MMQ_SKIP` / `SAGUARO_PREFILL_MMQ_SKIP` to keep chosen tensors on FP16 (PR #24). Off by default.

*Gate / tools*
- The release gate's G1 (repeatability) runs on every host, not only the P40 test box: the card rule is host-neutral and uses one fixed prompt set (short, 32K, 120K, picture). A batch that exits non-zero now fails the gate (arms B/D failed on all three hosts in beta.10's exit run, which passed on arm A alone), and its stdout/stderr tails are recorded. Arms B/D skip the picture probe where a picture encoder has no VRAM.
- Gate G4: a step that does not apply to an engine is SKIP (exit 77), and the gate passes on the steps that ran, at least one. Save-restore asks with thinking off (Qwen4's default thinking spent all 48 tokens). Layer-pause handles engines that read prompts into their slots. The Mac's stock config no longer refuses every step.
- Gate GS accepts a stock install: `saguaro.py` writes a `<target>.clean` marker with the build stamp, and `--setup --rebuild` is now a clean build.
- `tools/gate_plan_precheck.py` checks every host's production configs against a candidate engine's planner before a tag. The engine gains `--plan --facts FILE` and `--dump-facts`.
- The gate's tools remove their temp folders when the run ends (`--keep-work` keeps them). The Mac's gate had left about 44 GB behind since 12-13, and a long-context item failed on "the session folder's cap would be crossed".
- `tools/hip_syntax_check.py` covers the Qwen engine too: src/ 97 of 97 and engines/qfn 81 of 81 compile clean for gfx1201.
- `p3_exit`: `--only` re-runs named checks, gate output goes to the user cache instead of inside the install, and a production stop sets `IDLE_OK=1` and relocks the clocks on a host whose model swapper unlocks them.
- BF16-reference KL harness (`tools/qfn/bf16_ref.py`, `kl.py` p99.9, 8K/32K/128K depth set), the 1.3.11 gate-tool fixes (step temp dirs, agents stopped for the hold) and a checker for non-Linux links come with the 1.3.x forward.



**Fixed/changed since beta.9**
- On a machine with little RAM, the end of a memory-pressure episode no longer pushes the engine back under its RAM floor. On beta.8 the Paul test host's engine ended this way during a long conversation: the expert RAM cache grew back all at once, with no reserve. It now grows back in the background, in steps that keep the reserve and the room the guaranteed context needs. On a small machine it may stay trimmed (the experts are then read from the SSD).
- The load's guaranteed host context now counts the second conversation image a turn save keeps, and a `SAGUARO_KV_HOST_MIB` cap: when the cap is what limits the context, a line says so. When the host RAM, not the card, is the limit, the card's warning now says the host RAM is the limit.
- The log line after every answer counts the turn saves still waiting to be written and the PLE rows as their own entries, so they are no longer lumped into "other".
- The turn-save failure line "the file is not at the commit this turn continues" no longer appears. The Mac beta.8 gate logged it once per 20-minute soak. When a conversation was parked to disk under memory pressure, its save record kept the old commit, so the next turn save was refused and written whole. The record now follows the file.
- Conversations in a batch slot no longer wait on an empty copy-stream sync when no expert was copied for that step (same tokens).
- Memory refusals (out of VRAM / out of RAM / GPU busy) are reported only as the last resort. The engine's wait-and-pause for memory reaches the request as the engine's own words, and 1.3.11's bounded refusal stays for the case where nothing can make room.
- GLM: a failed expert-shard read is retried twice before the engine stops, and the stop names the error. A failing close of the vision encoder or an MCP server no longer ends the server's shutdown early.
- Mac: the expert arena's give-back and grow-back under macOS memory pressure are now driven by the engine's memory monitor (the beta.8 stopgap is gone). Every Metal allocation is recorded with its owner, and the Monitor's "What fills the GPU" reads those records.
- Mac: the load report says "GPU" and "unified memory" instead of "CUDA0" and "VRAM". The plan's "guaranteed at load" sentence gives way to the Metal engine's own context check, so the two no longer contradict each other.
- Mac setup: a wired-memory limit that reads 0 (macOS's default) is treated as unset, so `--setup --model ik2` is no longer refused without `--ram-budget-gib`. Setup also finds a model already in the models folder under its own name (for example `Inkling-2-Mini-UD-Q4_K_XL`, or a Qwen4 quant laid out flat) and reads it there instead of offering the download again.
- The release gate's restart-saves step reads 1.4's prompt-reuse line, so it no longer prints "?".
- A batch slot whose context grows no longer prints the memory-shortfall refusal wording ("no RAM is left to pin its context", "no VRAM is left for its context", "the slot budget has no room to grow") when the cards' tables are exhausted: the slot waits - one BWAIT line, once per wait - and is retried at the next settle. A memory shortfall is a wait or a pause, nothing else; the request path's bounded refusal is unchanged.

**Fixed since beta.8**
- An update no longer stops on a config whose full context is larger than the machine's RAM while every card holds its share: it warns with the numbers (what is short and the context the machine holds) and goes on, as the load does.

**Fixed since beta.7**
- On a machine with little RAM the engine is no longer killed by the kernel when a long conversation grows: at load it prints the context the machine's RAM can really hold and keeps to it (on a test host with a 1M-token config, beta.6 was killed by the out-of-memory killer during a long conversation while its load lines promised the whole 1M). Memory a parked or dropped conversation frees now really goes back to the system, and a log line after every answer says where the engine's RAM is.
- The Mac gives memory back to macOS under memory pressure again (and takes it back when the pressure ends), as 1.3.11 did: in the Mac soak the first turn's median time fell from 802 s on beta.7 to 64 s.
- On the Mac the Qwen engine honours temperature, repetition penalties and logit bias again instead of always picking the most likely token.
- The update's context check (`--plan`) works for Qwen4 configs: it no longer stops on "block_count = 40, the kernels are compiled for 48", so the update checks the Qwen4 config instead of skipping it.
- The peer-tier choice the setup records (`no_peer`) and the speculative-pipeline and P40 tuning switches from 1.3.11 are settings in settings.toml now, not environment variables; an explicit `no_peer = false` stays false.

**Fixed since beta.6**
- The Mac engine builds again: the shared sampler headers were not on the Metal build's include path.

**Fixed since beta.5**
- An update that rebuilds one engine no longer deletes another engine built in the same folder: the clean rebuild cleans only the engine it rebuilds (on beta.5 rebuilding DeepSeek's engine removed Qwen4's engine and its kernel libraries), and an engine whose files are missing is rebuilt instead of being reported up to date.
- A long prompt read that is stopped part-way (the request cancelled or retried) keeps the tokens it had read, so the retry continues from there instead of reading the prompt again from the start.
- On AMD under Linux, the system pushing memory out to swap now counts as memory pressure, so the engine gives memory back instead of letting the desktop be swapped out (a run on an RX 9070 XT host swapped about 21 GB of other programs out with nothing given back).
- Two release gates started at once from the same install no longer overwrite each other's check files.

**Fixed since beta.4**
- A conversation that grows while another long one is open no longer gets refused for memory: the slot fit gives the expert cache's shortfall again (two ~131K-token conversations at once on a 16 GB card were refused with 4.3 GB of expert cache still able to give way), and its request to the memory broker is the slot's real need.
- The release gate's production-config check judges production configs as the stock --update will leave them, so a beta no longer fails on overrides the update removes.

- **One rule book and one harness:** a written spec with rule IDs that the code, tests and reviews trace to; the gate
  runner folded into one tool (`tools/gate/run.py`) with the long-context, per-engine memory and agent-gap checks.
- **Build:** two CUDA toolchains (an older one for Pascal/Turing, a current one for newer cards), a compatibility
  header that keeps the CUDA and HIP sources one source, generated kernel variants instead of hand-copied wrappers,
  a check that every object is fresh, and a Windows CI build of the engines the Windows setup installs.
- **Cleaner engines:** the engine talks to the server on its own protocol channel instead of stdout; restoring a
  saved conversation runs off the serving thread; dead code paths and the SYCL (Intel) target removed (Intel comes
  back as a planned runtime backend).
- **Tests:** a fake GPU for the server's behaviour tests, behaviour tests in place of source-text pins, and lints for
  layering and includes.
- **Memory ledger:** every engine allocation is booked to an owner (weights, experts, K/V, scratch, reserves) in one
  ledger, reconciled against what the driver reports; route allocations go through it, the Metrics page reads it.
- **Planner:** at load the planner works out what the configured context and parallel count need on each card and
  in host RAM, and reports it; it reports and warns only, it does not refuse a load.
- **Settings and tuning files:** settings and per-card tuning come from generated TOML tables instead of hand-kept
  code lists.
- **The Mac in the gate set:** the release gate runs the QFN Metal engine on the Mac (UD-IQ3_XXS, 2 x 512K).
- **One CMake build** for every engine.
- **Fixed: `--update` now migrates a build folder configured with another generator to Ninja.** Every 1.3.x install
  upgrading with a `build-hip/` (or `build/`, `build-metal/`, `build-sycl/`) configured with the Unix Makefiles or
  Visual Studio generator stopped at "was configured with the Unix Makefiles generator - delete it and run --setup
  again" (BLD-1: every setup build is Ninja now). The stock update moves such a folder aside whole, configures it
  fresh with Ninja, rebuilds every target that lived in it, and deletes the folder from before only once all of them
  built - putting it back if one did not, so the update's rollback keeps working and a running server's engine keeps
  its file. `--setup` migrates it the same way; `ninja_defs` still refuses a folder it is not going to rebuild.
- **Fixed: the gate's long-context step could not find the run config when it was named as a path** -
  `release_gate.py <host> <ref> --config /opt/llm/saguaro-beta/<model>.json`
  failed long-ctx with "no production engine config in /opt/llm/saguaro-beta" although the config was there. The
  step asks the install for its per-engine plan (`tools/config_names.py --engine-plan --config <path>`) and that
  plan compared the given path to the bare file names of the install's own list, so a path never matched. The plan
  now reads a path as the file it is - however the caller spelled the install's folder - still answers a bare name
  or a stem, takes a config of another folder as no match, and says on stderr why a named config was not found.
- **The setup checks the CUDA toolchain per card set before it builds (D-014).** From the detected cards it works
  out which toolkit versions can build for them (Pascal and Volta need CUDA 12.x - CUDA 13 dropped them; Blackwell
  needs 12.8 or newer), scans every toolkit root it knows (PATH, `CUDA_PATH` - and now `CUDA_HOME` too - and the
  default install folders, not only PATH), and uses the newest that fits. With nothing that fits it stops before
  any compile with one line: what the cards need and the install hint for the OS (Ubuntu's package or NVIDIA's).
  A mixed box (a Tesla P40 beside newer cards) needs both toolchains and is now told so, before the build: the
  newest CUDA 12.x found compiles both classes (the oldest card decides). The AMD check says the hipcc version it
  gated on. `tools/test_toolchain_check.py` pins the check on fake cards and fake toolkit roots.
- **New: the setup checks the OS's room to pin RAM before it builds anything** (the dedicated mode's promise, kept
  or refused up front): on Linux the memory-lock limit (`ulimit -l`) - the systemd unit's `LimitMEMLOCK` when the
  install runs under a unit, the shell's hard limit otherwise - against the smallest pinned tier every plan must
  clear (8 GiB), and a short limit is said with the exact fix for its context: a `"<user> - memlock unlimited"`
  line in `/etc/security/limits.conf` then log out and in, or a `/etc/systemd/system/<unit>.d/90-saguaro-memlock.conf`
  drop-in with `LimitMEMLOCK=infinity` then `daemon-reload` and restart. On Windows the "Lock pages in memory"
  right (`SeLockMemoryPrivilege`) with the secpol.msc / gpedit.msc user-rights fix; on a Mac the wired-memory
  limit (`iogpu.wired_limit_mb`) read and reported against the plan's need with the `sysctl` fix. With too
  little room to pin the setup says so, with the numbers and the fix, and goes on: the model runs with less of it
  held in RAM, slower. `--check` reports the same.
- **New (Windows): the setup says which clang-cl compiles the engine's C++** - Visual Studio's "Clang compiler for
  Windows" component or a standalone LLVM (one compiler family for the engine's sources, MSVC only as nvcc's host
  compiler) - and when neither is there, how to add the component (Visual Studio Installer › Modify › Individual
  components › "Clang compiler for Windows").
- **Priority-aware prompt reads (P4 step 1, `SAGUARO_PRIORITY_READS=1`, default off):** a request can now be told to
   run at the `high` queue level on its **model id** (`"<model>:high"` / `:normal` / `:low`, case-insensitive), for
   the agents that cannot set a request field - the level sits under the body's `priority` and the
   `X-Saguaro-Priority` header but above the key's and the config's default, and a key's `max_priority` still caps
   it.  The three levels and the per-key map were already there (R122 / 1.2.5); this is the model-id path plus the
   scheduling it feeds.
- **Priority-aware prompt reads in QFN (P4 step 2, same flag):** while any high request is decoding or reading, a
   lower-priority prompt read runs only in the gaps - a smaller chunk and a decode share that keeps the high rows'
   window - and is paused, keeping the part it has read, the moment a high request arrives; normal vs low keeps
   today's rule (the FIFO's).  The decision is the new header-only `priority_reads.hpp` (pure: no GPU, clock or
   environment), CPU-tested by `priority_reads_test` (registered by construction with the other header-only tests);
   `SAGUARO_PRIORITY_READS` reaches the engine through the inherited environment.  The serve-side read scheduling is
   wired (P4-wire): the driver's read queue (`serve/qfn_engine.py`) orders its waiters by the request's level - a
   high request's read goes first - and a lower-priority read in flight gives way (`BYIELD`, keeping the part it
   read, the slot's hold) when a high request arrives for the lines, while a high read never gives way.  The
   engine-internal gap scheduling (`priority_reads.hpp::decide`'s call site in `generate.cpp`'s live read loop, and
   the per-request level on BGEN) lands with the card-box follow-up - it needs a GPU build to run, so the decision
   unit stays CPU-tested and uncalled there for now.
- **A minimum share so low reads never starve (P4 step 3, same flag):** while a high stays active a low prompt read
   still advances by at least `SAGUARO_PRIORITY_LOW_MIN_SHARE` (default 0.25) of a full chunk every turn it runs - a
   floor on its gap chunk, never below one token - so a high that keeps the cards slows a low read but never freezes
   it.  0 turns the floor off (a low read takes the plain gap scale); it applies to low only, a normal read keeps the
   plain gap scale.  `priority_reads_test` pins the floor, its one-token minimum and its off switch.
- **Per-priority metrics (P4 step 4):** the server books every finished request into a per-level tally - written and
   read **tok/s** (off the sums), **read time**, and **queue waits** - reported at `GET /metrics` as
   `totals.by_priority`, tagged on each `done:` log line (`prio=high`), and summarised in one throttled INFO line,
   all three while `SAGUARO_PRIORITY_READS=1` is on, so the 8-agent test can split the night's tally by priority.
   (P4-wire: the `by_priority` key and the `done:` tag are behind the flag like the rest - off, `/metrics` carries no
   `by_priority` and the `done:` line carries no tag, byte-identical to before P4; the buckets still fill internally.)
- **Memory, continued:** the planner counts the engine's load-time K/V reservation, and its fixtures carry each
  host's production config. A conversation that needs more K/V grows through one admission-and-give-way path: it
  waits for memory instead of ending, other holders (the expert cache, idle conversations) give way in rank order,
  and what was given comes back afterwards. Host memory for a growing conversation is prepared ahead on a memory
  worker thread instead of on the decode step.
- **Conversations placed by the engine:** a request names its conversation and the engine says where it runs
  (a new place, or the slot that holds its prefix), instead of the server picking a slot.
- **More conversations at once where the card backs it:** Ling's setup offers up to 32 conversations at once (was
  8) when the card's memory fits them; the other engines' limits of 8 are their own and are now said where they apply.
- **Kernel registry and calibration:** generated kernel-variant tables per card class; one calibrate driver that
  writes a per-machine tuning profile; `--update` migrates the live configs' retired settings.
- **One sampler and one artifact reader** shared by the engines, pinned bit-for-bit to the engine's own code.
- **Server split into modules** (HTTP, queues, the engine driver, metrics, admin, model families); one descriptor
  per model family replaces the setup's per-family branches; a packager for prebuilt engines (not yet used by the
  setup).
- **Everything in 1.3.11** (below) is in this beta.
- **Fixed: the NVIDIA engine build stopped in a build folder that holds Qwen4's engine as well** - an update on a CUDA
  host: "ninja: error: ... third_party/ggml-tq/tq.cuh is defined as an output multiple times".
  The trellis prompt-kernel overlay listed `tq.cuh` as a configure input a second time (`configure_file` already
  does), which ninja refuses. Checked with a fresh configure of the stock setup's options: it fails without the fix
  and builds with it.

### Saguaro 1.3.11 (2026-12-18)

- **AMD: the engine no longer opens the integrated chip it cannot run on.** An automatic start shows the engine only the
  devices this build has code for (`HIP_VISIBLE_DEVICES`): a Ryzen 9800X3D's display Radeon (gfx1036) beside a 9070 XT no
  longer gets a context of its own (about 16 MB). An integrated GPU the build was compiled for - a laptop's or a Strix
  Halo's - stays visible, and a card named in the config or in `HIP_VISIBLE_DEVICES` is used as named. The stock HIP build
  now also builds the `strata-device` probe this choice runs, which it had not: the automatic choice had never run there.
- **Tesla P40 (sm_61): the dense FP32 route's minimum T per Qwen4 shape follows the P40 speed measurements
  (issue #16).** The route - the dense projections' FP16 GEMMs as `cublasSgemm` on exact FP32 copies of the FP16
  operands, `SAGUARO_DENSE_F32` - took Qwen4's qkv/query 8192x2048 from T 256, the gate 4096x2048 from 512 and the
  out 2048x4096 from 4096: Flash-Next's thresholds, which had not been measured on a P40. 2 x P40 (cuBLAS 12.8,
  the cards power-capped): the FP32 route loses below those sizes - the gate -16 % at 512, the out -12 % at 768 -
  and at 8192 wins on all three (+6 % to +13 %), while the two routes stay bitwise equal above T 128 / 256 / 512.
  The minimum T is now qkv 640, gate 768, out 8192: the losses avoided, the bitwise side kept. The winner flips
  between neighbouring sizes (cuBLAS choosing another kernel per size), so one minimum T cannot follow it -
  `SAGUARO_GEMM_AUTOTUNE`'s prompt buckets are the per-size place. Flash-Next's 2560-column thresholds are
  unchanged; `SAGUARO_DENSE_F32=0` or `SAGUARO_SM61_DEFAULTS=0` still turns the route off; `gemm_f32_parity`'s
  Qwen4 shape set carries the new first T per shape.
- **Tesla P40 (sm_61): `SAGUARO_TSUM` is on by default (issue #16).** The decode kernels' transposed warp sums, already
  a default on Strix Halo, measured on 2 x P40 (Qwen4 UD-Q6_K, all experts in VRAM, 3 rotated rounds): writing
  +0.4 to +1.8 %, 4 chats at once +4.5 %, prompt reads flat. The sums run in another order, so a few answers can
  differ (6 of 620 short answers in that test, the same score). `SAGUARO_TSUM=0` or `SAGUARO_SM61_DEFAULTS=0` turns
  it off.
- **Tesla P40 (sm_61): the defaults table no longer turns on the dense Q8_0 one-row GEMV rule
  (`SAGUARO_SM75_Q8ROWS1`, issue #16).** The rule - sm_86's one row per block for the dense Q8_0 GEMVs at
  `n_out >= 2048` - went into the sm_61 table in 1.3.10 marked not yet measured on a P40. The reporter's A/B on
  2 x P40 (Qwen4 Q8_0, one switch off at a time, identical text, writing tok/s) has it off at +1.8 % code,
  +3.3 % file edit, +1.1 % prose, +1.4 % JSON, reads within about ±1 % - so the row leaves the table and the
  rule is opt-in on a P40 again: `SAGUARO_SM61_Q8ROWS1=1`, or an explicit `SAGUARO_SM75_Q8ROWS1=1`
  (`dev_class()` still reads it on sm_6x). The same A/B has `SAGUARO_KQ_SPLIT` and `SAGUARO_EXPERT_V2K`
  neutral on writing, so both stay in the table. The sm_75 table is unchanged - a T4 keeps the row as part of
  `SAGUARO_SM75_STACK`. Tests: `nv_defaults_test` and `arch_kernel_map_test` pin the five-row sm_61 table and
  the row's absence from it.
- **Fixed: the setup could not be re-run on a single-card HIP install.** `keep_config_gpus` - the rule that keeps,
  at a `--yes` setup again, the cards the install's config ran on - read `--gpu 0` as not given (`not
  getattr(a, "gpu", None)`: 0 is falsy), and a single-card config's `"gpu": [0]` became `a.gpus = "0"`; the HIP
  picker's `--gpus` branch is the split's, and it refused that with "Saguaro's HIP port runs on one GPU or splits
  the model across two or more: --gpu 0, or --gpus 0,1,2,3" (`len(want) < 2`). Seen on a 9070 XT + iGPU box with
  and without `--gpu 0`. `--gpu 0` now counts as given everywhere (`is not None`, not truthiness), and
  `keep_config_gpus` keeps a single-card config as `a.gpu` (an int) and a several-card one as `a.gpus`, so the
  install's card reaches the HIP check's lone-card branch. Also: a card that no longer drives the display (the
  monitor moved to the iGPU) - a setup again with `--yes` keeps the old `--vram-reserve-mib` (keep_args), no
  silent change, and the setup line says when the detected display state would now give a different reserve
  (3072 desktop vs 512 headless) and how to apply it, in every setup whose keep keeps a reserve (GLM, DeepSeek,
  ERNIE, MiniMax, Hy4-Flash, Ling) - and only then: a figure the setup writes itself (Hy4-Flash's measured 4x-T4
  layout, a fresh setup) is not a kept reserve and says nothing. Ling's APU is the one exception to the rule's
  figure - its reserve is deliberately RAM-based (max(8 GB, 10%)), not the display rule's - so its setups stay
  silent, and where Ling does keep a hand-set `--reserve-gb` the line names that flag, not `--vram-reserve-mib`
  (saguaro-ling's engine has no such setting). Tests: the setup again on a one-card HIP config with
  `--yes` (no flag, and `--gpu 0`), a two-card one, and the CUDA paths unchanged (`tools/test_maya_hip`,
  `tools/test_setup_qwen4`); the kept-reserve notice and its silence (`tools/test_setup_ds4`,
  `tools/test_setup_mm3`, `tools/test_maya_prefill`, `tools/test_setup_hy4`, `tools/test_setup_ling`).

- **The Monitor's context bar shows the part of the configured context the host cannot back (red, at its right
  edge).** A streamed conversation's K/V lives in pinned host RAM that grows with the conversation, so a box whose
  RAM cannot hold the configured context's whole-context copies would refuse a request mid-answer - the load says
  so in the log and nothing on the page showed it. The bar now carries a red segment whose width is the part of
  the configured full-context K/V the host cannot back right now - the engine's pinned K/V for every session at
  `--max-context` (its HMEM line's whole figure) less the K/V host copies it already holds (the same line's pinned
  figure), against the RAM it may give - MemAvailable under the cgroup limits less the 4 GiB headroom, plus the
  part of the expert RAM tier that can give way to a growing conversation (its KMEM line's per-card givable) -
  clamped to 0, so the count follows the box: a third program freeing RAM shrinks or clears the tail on the next
  refresh, and our own conversation growing moves the in-use right without growing the red - anchored at the
  bar's RIGHT edge and growing leftwards, not appended after
  the in-use segments: in-use grows from the left, the red fills the unusable tail from the right, and where the
  two meet the in-use is drawn on top, so a conversation that reaches into the red is still shown as in use (that
  is the risky state). Recomputed on every `/metrics` refresh, not only at the load; `/metrics` carries it as
  `context.unbacked` and `/metrics/prometheus` as `saguaro_context_unbacked_bytes` (with
  `saguaro_context_unbacked_need_bytes` and `saguaro_context_unbacked_room_bytes`). No new text row and no legend
  cell - the colour and a hover title ("not backed by free RAM: a conversation that grows into this may swap") -
  and hidden (width 0) when everything fits, on Metal and on CUDA/HIP alike; an engine that reports no
  whole-context figure (no elastic slots, and every engine but QFN) shows no tail.

- **`/health` flags an over-allocated run config.** A config is never refused for over-allocated context - it is
  flagged. (The red notice line planned for the top of the Monitor is left out of 1.3.11: its RAM figure counted the
  engine's own caches, which give way under pressure, as used, so it fired on configs that fit; it returns once the
  engine reports its fixed RAM floor.) The bar itself is pinned for the overlap case: a conversation that reaches
  into the red is still drawn as in use (in-use from the left over the red from the right, however wide the two get together). `/health`
  now carries `over_allocated` (true/false - false when the engine reports no whole-context figure) with the two
  figures `unbacked_need_bytes` and `unbacked_room_bytes`, read live from the same source as the tail.

- **Fixed: a request whose memory can never come could wait for ever.** 1.3.10 removed the request-time memory
  refusal - a request a slot could not hold waited for the engine's give to complete and tried a slot again, and
  with nothing running it was never failed (RCA item C). When the need is larger than everything the engine can
  ever free - the card's whole room is less than the conversation's K/V (the int-14a hang: a 1 MiB card against a
  128-token prompt's 1966080 B, 319 identical retries in the fake engine's log) - that wait had no end. Now the
  refusals in a row with nothing running to give memory back are counted (the engine's own give runs inside each
  admission before its refusal): past two, the request ends with a clear error carrying the numbers - the refusal
  count, the marker, the prompt's tokens, the context - the way a too-long conversation is, instead of waiting for
  ever. One refusal is still waited out and answered on the retry (item C's course is unchanged), a running
  request ending still resets the count, and the wait's log line now says how far the bound is.

- **Fixed: a running answer is never ended for memory.** 1.3.10 ended a decoding batch slot whose context K/V
  could not grow (`ram` / `vram`), and the server turned that into a 503 after the answer had already streamed.
  A conversation within `--max-context` is now never refused for memory: the slot stays, the engine makes room
  (the card's expert cache gives way, idle conversations park, the settle give-way runs) and the window retries -
  the answer waits, its heartbeats go on, and the engine's log names the wait. `length` (truly at `--max-context`
  / the slot budget) keeps its end, and a YaRN row's VRAM short waits instead of ending the slot. The one case a
  wait can never answer - the RAM give-way exhausted, no other conversation holding or running memory, and
  nothing of the request streamed yet - ends with the clear error before any output; mid-answer the wait goes on,
  logged (the driver-side bound for a wait that can never be answered is wait-forever-refusal's, the same
  release). The decision is the new pure header `strata/program/grow_wait.hpp`, with the CPU tests
  `grow_wait_test` and `tools/test_grow_or_wait.py`.

- **Metal: the load-time context check runs on the Mac too.** 1.3.10's guarantee - the load proves the box can
  hold the configured `--max-context`'s K/V for every session, and says so (or warns it cannot, never refusing in
  1.3.x) - keys on the KV-streaming pinned HOST copies, a CUDA/HIP mechanism: a Mac's K/V is unified memory in
  the decode window that grows with the conversations, so the check had nothing to judge there and the Mac's load
  printed no line (only the window's own "the K/V at the configured context: N slots x M cells = X GB"). The
  window now carries the check on its own figures: need = the K/V at the full context for every session (the
  window's load line's figure), room = what macOS can give now less the memory guard's floor (its keep and the
  n-gram reserve - the K/V's own give-way rule); the same warning/guaranteed lines as the CUDA/HIP builds, the
  consequence clause the Mac's truth (a conversation past the room runs on memory macOS compresses and swaps
  for - slower, never refused). The engine also exposes the figures the way the CUDA/HIP builds do - the HMEM/KMEM
  gauge lines the server reads (HMEM's whole is the need, its pinned the K/V held now; KMEM carries the room) -
  giving the Monitor's context bar its numbers on the Mac (the bar's own RAM reading is still Linux-only; showing
  the red tail on a Mac is the context bar's follow-up).
  `ctx_check_test` (CPU only, the `arena_budget_test` pattern, run by the macos.yml qfn-metal job) carries the
   arithmetic on the 32 GB Mac's own numbers: 2 x 1M is 30.4 GB of K/V against the ~10 GB of room a 17.8 GB
   available reading leaves - the warning, with the 355319-cell context the room holds.

- **Metal: an idle conversation's K/V gives way when memory is short, and a parked slot gives back its last turn
  save's whole capture too.** Through 1.3.10 a Mac's batch slot K/V only grew - window_kv_room's trim runs for slot 0
  alone, and the CUDA give-way of an idle conversation (vram_reclaim) is unreachable on Metal (its callers are the
  slot budget's failed fits, which Metal never reaches, and session_zero keeps the K/V's cells) - so at 133365 tokens
  the engine held 28.7 GB of its 26.8 GB cap with an idle slot still holding an earlier 204K-token conversation's K/V
  (4.0 GB). Now, past the footprint cap or under macOS's critical memory pressure, the idle slot used longest ago is
  saved first (persist_slot, BIDLE printed, as on CUDA) and its K/V gives its cells back (to 32768, none kept); a slot
  taking a shorter conversation trims its K/V to the conversation it takes. And the real growth on Metal is not the
  core's session carves (anonymous mmap reserved, never touched after session_init) but each turn save's whole
  capture, held strong for the park that follows the turn (Malloc Large: 0.29 GB at load, 11.8 GB over the long-ctx
  step) - after the park, the parked slot's capture is given back too, nothing adopting it once the slot holds
  nothing. Measured, M2 Max 32 GB (Qwen4-35B-A3B UD-Q4_K_XL streamed, --parallel 2, --max-context 262144):
  long_ctx_check PASS 6/6 (grow-ctx 1714 s, against 1811 s on 1.3.10), K/V 12.1 -> 5.1 GB at grow-ctx's start where 1.3.10 kept
  the idle 204K slot, served-smoke and restart-saves PASS 6/6, lone chat's throughput unchanged (40.2 / 44.8 tok/s
  against v1.3.10's 41.3 / 45.2). Metal only - the CUDA/HIP paths are unchanged; arena_budget_test carries the new
  give-way and take-cap arithmetic on the M2 Max numbers.

- **Two mismatched NVIDIA cards run the engine's `--peer-device` expert-cache tier instead of the layer split
  (setup, Qwen4 + Qwen3.8-Flash-Next).** The setup's two writers check a two-card CUDA box for mismatched cards -
  the smaller card's VRAM under 60 % of the larger's (`tools/qfn_fit.py`'s `peer_pair`) - and when the larger card
  holds everything but the experts (its dense weights, the head, the draft layer, the resident K/V, the reserves)
  plus a real expert share (`peer_holds`: a GiB to spare), they write `--peer-device 1` beside `--expert-profile`
  instead of a `--layer-split`: the larger card runs every layer and the experts that fit on it, the smaller an
  expert-cache tier - the engine's own peer path, no P2P needed (its host route). Measured on a Tesla P40 24 GB +
  GTX 1080 8 GB box (Qwen4 UD-Q4_K_XL, one chat, the same prompts and bench as the layer-split run): prompt reads
  6K/24K/45K 768/752/719 -> 1071/1084/1019 tok/s (+39-44 %), decode at 3K/45K context 66.5/53.8 -> 64.6/59.8
  tok/s; all 10240 experts on the two cards (P40 9152 + 1080 1088, 2.1 GiB). Equal or near-equal cards (2x P40,
  2x/4x T4), three or more cards, an AMD or Metal box, a dense model, a missing expert profile, a larger card under
  the floor, and the config's new `"no_peer": true` all keep today's layer split byte for byte; the rule and its
  CPU tests: `tools/qfn_fit.py`'s `peer_pair` / `peer_holds` / `split_args_out` and the three setup-test modules'
  `PeerTier` classes.

- **Fixed: every new chat on the batch path re-read the system prompt (issue #26).** 1.3.10's root-checkpoint
  fix ran on the solo prompt path only, and the server sends every request through a batch slot (even at
  `--parallel 1`) - the batch admission's prompt read saved no root checkpoint at all, its one system-prompt
  checkpoint being the message boundary's, which needs the prompt at or past 8,192 tokens. A client whose system
  prompt is under that floor (the reporter's 6.3K: the header, 3 tools and the client's system) got "0 reused" on
  every new chat: the segment encoder's trailing generation-prompt turn puts the batch turn checkpoint after the
  question, so it is not a prefix of the next chat either. The batch admission now computes the root with the
  solo path's read-side scan - one shared helper (`root_scan`, root_boundary.hpp), the same
  `SAGUARO_CACHE_ROOT_RUN` switch, the same `--prompt-cache-root` floor - and saves it on both of the admission's
  read paths (the reader thread's and the pieces'), the slot keeping it across chats like the message / turn
  checkpoints; the retention policy already pinned that position (`root_length` reads the same switch), so the
  saved root is the pinned one. The 8,192 floor is untouched - the per-message checkpoints keep their own rule -
  and a prompt past the floor gets the checkpoint it had, now as the pinned root; `SAGUARO_CACHE_ROOT_RUN=0`
  restores the first-boundary scan (the switch's solo semantics), which on the reporter's 6.3K prompt saves
  nothing (the first boundary is below the 2,048 floor) - today's batch path unchanged. Tests: the new
  `root_batch_test` (CPU only, 20 checks - the reporter's 6.3K / 10K shapes, the second chat continuing from the
  root where today's chain reuses 0, the switch's two semantics, the save / pin agreement); `root_boundary_test`
  and `conv_cache_test` re-run unchanged. The card effect (the re-read saved) is not yet measured.
- **New opt-in `SAGUARO_SPEC_PIPE=1`: while one conversation decodes alone on a two-card layer split, the first
  card starts the next window from guesses while the second card finishes the current one** (port of issue #17,
  code written by StrikeDeader's LLM and tested on 2x P40 only - a lead, not a claim; the reporter could not
  confirm what the code says). While the window runs on the second card, the first launches the next, made of the
  MTP drafts that cleared the gate (or the text after a long earlier match), supposing every row right; the verdict
  gates every row and the bonus token - all kept and matching keeps the window ahead, else the state rolls back
  (recurrence, indexer tail and the commit's block positions included - the author's own rollback bug, fixed here)
  and the real prefix commits. Acts only while one conversation generates; the start logs one line saying ACTIVE or
  not taken and why, and the batch summary counts the windows started ahead and kept. The author's figures (2x P40,
  UD-Q6_K): +12-14 % over 14 long requests with the text identical 14 of 14, up to +65 % on copied text, +1-4 % on
  prose. Tunables: `SAGUARO_SPEC_PIPE_ADAPT` (0: off; below the running draft-acceptance mean the window ahead
  takes the short mode), `_ROWS` / `_GATE` (4 / 0.69), `_ROWS_LO` / `_GATE_LO` (2 / 0.2), `_COPY` / `_COPY_ROWS`
  (6 / 8: the shortest match guessed from, and the rows copied text takes), `_CHAIN` (7: the drafts the drafter
  chains). Default off; the ported gate handles exactly two cards (a 4-card split says so at the start and does
  not run it); not yet measured on our stack.

- **Fixed: a stale saved `--prefill-pipe auto` value could keep a layer split's prompt reads slow after a start
  (issue #27).** The value saved in `prefill-pipe.txt` was keyed by the pack, the split and its cards only, so a b/a
  measured under another state (another `parallel`, resident budget, build, or with part of the experts out of
  VRAM) was taken for this one and printed as "measured"; and while it was in force it planned every read of a
  prompt size in the same chunks, which the fit cannot learn from, so it was replaced only once varied reads came
  in. A 2 x T4 box read a 12K prompt in 1024-token chunks under a saved 92 until such reads re-fitted it to about
  830-1030. The row's key now also covers `parallel`, the resident budget, the experts' size, the engine build and
  the share of the experts in VRAM; a row saved under another state is not used (`no saved value for this setup,
  measuring`). The row stores, and the start and plan lines print, when the value was measured, by which build and
  from how many reads; a saved value more than 2x off the run's first fit is replaced at once and the log says so.
  That first fit needs chunk sizes 1.25x apart, which a workload of same-size prompts never produces while the saved
  value plans them, so while the value is unchecked (or a fresh run has no fit yet) about one read in five - a prompt
  planned in 4 or more chunks only - plans at a chunk size 1.25x or more away from the plan's, downward where it can
  (smaller chunks give the exploring read more of them, enough of the ring's sizes for the fit's spread gate), so the
  fit forms within a few reads and the value is checked even on such a workload; the exploring stops as soon as the
  value is checked, and a per-request `strata_tune.prefill_pipe` value is never explored.
  Rows from 1.3.10 and before still load, as unknown age, under the same 2x rule. `strata_tune.prefill_pipe` (a
  request's own pipe value, for A/B tests) is now documented in SETTINGS.md and USING.md.
- **Tesla P40 (sm_60 / sm_61): packed Q8_0 reads for the hyper-connections and the merged qkv / gate views
  (decode, PR #19 by StrikeDeader).** `SAGUARO_HC_P40` gives Qwen4-35B-A3B's hyper-connection projections a second
  copy of their Q8_0 weights in the order the kernel's lanes read them - one load brings 16 bytes (`down`) or 8
  (`up`) - and runs the reduction as one launch of its own; `SAGUARO_QKV_PACKED` packs the merged `attn_qkv` /
  `attn_gate` views for the decode too, with a kernel that keeps the GGUF-layout kernel's order of additions, so
  both are bitwise the kernels they replace (unlike `SAGUARO_Q8_SM60`'s own). Both default on when the packed
  copies fit without shrinking the expert cache below every expert - about 9 MiB and 19 MiB of VRAM a layer - and
  off, said in one load line, when they would not, since a card where every expert does not fit anyway must not
  lose cache slots to them; `=1` forces. Measured on a Tesla P40 (Qwen4 UD-Q4_K_XL): +8 % solo, +12 % with four
  chats at once. `SAGUARO_HC_P40=0` / `SAGUARO_QKV_PACKED=0` keep the GGUF-layout reads.
- **Tesla P40 (sm_61): the grouped expert kernel's Q5_K / Q6_K gate / up and Q6_K down read the weights straight
  into registers (PR #25 by StrikeDeader, `SAGUARO_P40_EXPERT`).** On top of #16's `SAGUARO_SM61_EXPERT_GRP`
  grouped kernel, `expert_p40.cuh` drops the 16-rows-to-shared-memory staging: the next 16 bytes are in flight
  while a lane computes on these, more warps fit an SM, and up to 4 tokens of an expert share one read of its
  weights. Bitwise `sm61_grp_kernel` - the same piece decomposition, the same weight bytes (the Q6_K extraction
  and the Q5_K in-register `k_scale_min` decode verified value-identical on CPU), the same dp4a chain order, the
  same FP32 trees and accumulation order. On by default on sm_61 with `SAGUARO_SM61_EXPERT_GRP`;
  `SAGUARO_P40_EXPERT=0` keeps the staging kernel. Measured on a Tesla P40: +1 to +6 % decode. The engine says
  `saguaro p40-expert:` when the switch is read on.
- **Tesla P40 (sm_60 / sm_61): faster block scores, block top-k and int8 chunk attention for a decode window
  (PR #20 by StrikeDeader).** `SAGUARO_SCORES_P40` keeps one query head in registers and adds its partial sums in
  the warp butterfly's order by itself (bitwise `block_scores_multi_kernel`); `SAGUARO_TOPK_P40` reads the scores
  once instead of six times - a bound from 1,024 samples, the candidates above it kept in shared memory, the radix
  threshold over those, the same ids ties included, and too many or too few candidates take the six reads in the
  same launch; `SAGUARO_ATTN_P40` stages the cells' scales and rows once a block, keeps the query in registers and
  loads eight cells' bytes at a time (bitwise `attn_chunk_kernel_pre75`; another head layout keeps that kernel).
  All three default on for a Pascal card and each has its `=0` arm back to the kernel it replaces. Measured by the
  contributor on 2 x P40 with every expert in VRAM: +3.5 % at 60K and +5 % at 140K context - our single-P40 box,
  where part of the experts sit in RAM, cannot resolve that, so the numbers are the contributor's.
- **Tesla P40 (sm_60 / sm_61): the MoE entry of a decode window in one launch (PR #21 by StrikeDeader,
  `SAGUARO_ROUTER_P40`).** `router_p40.cuh` fuses the router projection, the experts' q8_1 image of its input, the
  top-k and the all-resident plan into a single launch - the last block to finish its rows runs the top-k and the
  plan - bitwise the four launches it replaces, for Qwen4-35B-A3B's shape (256 experts, 8 picks) up to 8 rows; a
  router LoRA, a routing prior or another shape keeps the four. `SAGUARO_ROUTER_P40_DRY` (on with it) runs one
  more block's tail early on scratch memory only to bring its code into the instruction cache, and
  `SAGUARO_P40_SHGATE` (on with it) computes the shared expert's gate row in the launch and lets the combine apply
  it; either `=0` keeps its own launch, the same output. Default on for a Pascal card. Measured by the contributor
  on 2 x P40 with every expert in VRAM: +1.7 % - our single-P40 box cannot resolve that either, so the number is
  the contributor's.

### Saguaro 1.3.10 (2026-12-16)

- **Fixed: a long conversation within `--max-context` could be refused for lack of VRAM** ("the GPU had no free
  memory for this request", "no VRAM is left for this request's context"; seen on a 24 GB P40 at about 164K and
  180K tokens with Qwen4). Three causes, all fixed:
  - a conversation's K/V had two owners: the solo session kept its VRAM while its batch slot was sized, and a slot
    still holding the conversation's last turn was not asked to give way. Each conversation now has one owner, and a
    slot's old copy is saved and released before the next turn's memory check;
  - the conversation's own context backing (the follow pools' page tables and pooled keys, the block-score scratch,
    the RoPE rows) asked the expert cache for room only when the card was quiet, which it never is during a read or
    beside another chat. It now takes the whole shortfall from the expert cache, down to its working minimum (an
    evicted expert computes from the RAM tier: slower, never wrong);
  - a request that needs room now waits while the expert cache gives way and is then answered. The request-time
    memory refusal is gone; only "context too long" and device faults end a request. The DeepSeek and GLM expert
    caches also give way past the room sized at load.
  Measured on a single 24 GB P40: one conversation grown in agent-style turns past 360K tokens with no refusal.
- **New: the load checks the configured context against the box's RAM.** The load line says whether every
  conversation's K/V at `--max-context` fits the RAM at once, and if not, the context the RAM holds for all of them
  together. In 1.3.x this is a warning and the server starts as before; refusing such a config, with an explicit
  override, comes with 1.4's memory accounting.
- **Fixed (Mac): a long conversation could be refused at about half its configured context** once the engine's
  memory passed its footprint cap. The K/V now grows past the cap up to `--max-context` (macOS compresses and swaps,
  slower, not stopped), and the load checks that every slot's K/V at the configured context can be mapped, failing
  at load with the numbers if it cannot.
- **The release gate has a long-context step on every host**: one conversation grown in agent-style turns to 200K
  tokens, one to the configured maximum, both restored from disk and continued, and two long conversations at once.
  The last growth turn lands inside the configured context and the recall question runs with thinking off. Any
  refusal or truncation fails the gate.
- **Every engine target carries a build stamp**: one hash of everything the target is built from - every source,
  header, included `.cu` and CMake file of its tree, plus the build's options and toolkit version - compiled into
  the binary, printed on its first load line, shown in `/health` (`engine_stamp`) and written to
  `build/<target>.stamp`. The stamp's role is "which tree built this binary" (the load line, `/health`, the bench
  harness's check) - it does NOT prove every object in the binary is fresh. So `--update` rebuilds an engine whose
  stamp differs from the tree's - or has none - from a CLEAN build dir, never incrementally (a matching stamp costs
  seconds and compiles nothing), and the card harness (`bench/card-1310/run_batch.py`) refuses to measure an engine
  whose stamp is not the tree's: a measurement on a stale engine measures a build nobody can reproduce.
- **The DeepSeek engine's background prompt reader is on by default** (`SAGUARO_DS4_READER`, `=0` off): a long
  prompt's run of chunks goes through the cards beside the running answers - the other chat during a 61K read
  9.9-10.5 tok/s (41-49 % of solo, was 0.15), that read's first token +23 %, arrivals during a 61K read 39-46 s
  vs 74-83 s; exact with no concurrency (docs/DIVERGENCE.md's DS4 #2). The engine turns it off with the reason
  where the model does not fit it (one conversation, a tensor-parallel layer, no chunked prompt path).
- **`SAGUARO_SM61_EXPERT_GRP` is on by default on a P40** (the sm_61 defaults table; `=0` off): issue #16's
  grouped-dp4a expert kernel for Qwen4's Q4_K / Q5_K / Q6_K / Q8_0 experts. Measured on a P40 with UD-Q4_K_XL:
  decode +4-5 %; the GPU parity test PASSes at per-case relative L1 ~1e-7 - the same terms as the per-entry
  kernels in another summation order, so greedy answers can differ (the accuracy gate is the KL / checkable-question
  set, not greedy equality).
- **The DeepSeek setup writes the live 4x T4 + 2-socket box's tuning by the hardware it detects**: every card
  compute capability 7.5 gets the box's per-card tuning (the indexer's and the router's int8 tensor cores, the T4's
  sparse attention, and the launch-fusion / kernel-shape family - each the same bits checked at the load), a
  two-socket-or-more Linux host the NUMA staging and the copy/pin tuning (load 96.5 -> 79 s, reads -3.4 %), and a
  several-card GGUF install the read helper, the borrow and the flow's trio (a 28K read 88.4 -> 66.0 s).
  `--parallel` defaults to the cards' own count, capped at 4 and lowered while the conversations' caches do not
  fit; `--prefill-chunk` stays the engine's own RAM/VRAM rule. A config's or `--env`'s own settings always win.
- **New opt-in `SAGUARO_Q8_ONE_COPY=1` on RDNA4 (gfx12): the packed Q8_0 copy becomes the only copy of the eligible
  dense Q8_0 matrices.** The gfx12 packed-kernel default keeps a second, packed copy of Qwen4's 50 dense Q8_0
  matrices (+510 MiB), which cut the expert cache 3922 -> 3658 slots; with the switch the loader uploads only the
  packed planes and gives that VRAM back to the expert cache. Per-matrix, and opt-in only on the HIP path; the
  prompt path's quantized MMQ (`SAGUARO_DENSE_MMQ=1`) has no planes reader, so matrices stay two-copy while it is
  on. Default off; the card A/B is not yet measured.
- **New opt-in `SAGUARO_SFX_SKIP=1`: the batch pump can skip an MTP draft launch when the prompt-lookup drafter
  holds a long reliable match** (port of Basalt #2403). A slot whose lookup match clears the floor (the 2xLONG_ORDER
  match floor, the window's own room, the policy's trust at lookup_rate >= 0.90) replaces its next neural draft
  launch with the lookup's proposal; the plan follows the text while drafts are not ready, a skipped round's lesson
  is taken at the verdict, and the idle line reports the skip rate. Only fires at copy_active_max 1; default off;
  the four-arm card A/B (skip off/on crossed with `SAGUARO_MTP_DRAFT_PASSES` off/on, greedy answers byte-equal,
  decode not slower) is not yet measured.
- **New opt-in `SAGUARO_DS4_SFX_SKIP=1`: the DeepSeek-V4.1 engine can skip a round's DSpark block draft launch
  when its prompt lookup (`--suffix-draft`) holds a long reliable match** (the same port of Basalt #2403, on DS4's
  draft chain). A round whose lookup match clears the floor (the 2xLONG_ORDER match floor, the window's own room,
  the draft policy's trust at lookup_rate >= 0.90 over its measured windows) verifies the lookup's proposal instead
  of DSpark's drafts; the skipped round's lesson is taken at the verdict, the drafter's rings still seed with what
  verify keeps, and the round counts as the lookup's own (`lk_kept`/`lk_offered` at DONE). Verification is exact
  for any window, so the greedy answers are byte-equal on vs off; drawn drafts (`SAGUARO_DS4_DSPARK_SAMPLE=1`)
  keep their launch. Needs the prompt lookup on (`--suffix-draft`); default off; the four-arm card A/B (skip off/on
  crossed with `SAGUARO_DS4_DRAFT_COST` off/on, greedy answers byte-equal, decode not slower) is not yet measured,
  as QFN's above is.
- **New opt-in `SAGUARO_GRID_PAD=1`: the native MMVQ and bf16 launch grids pad on RDNA4** (port of Strata #2492).
  A grid that sits just under a whole multiple of the device's wave slots (a 4095-block decode grid on a 4096-slot
  device, for one) pads up, and the padded workgroups exit before row indexing, so greedy answers stay
  byte-identical; the packed Q8_0/Q6_K family is deliberately left unpadded. Upstream measured +14.6-22 % on these
  launches on RDNA4 cards; not yet measured on our stack. Default off.
- **Fixed: every new chat re-read the client's system prompt.** The prompt cache's root checkpoint - the point a new
  chat of the same client mounts through instead of re-reading - was named by the first turn boundary after token 0,
  but Qwen4's segment encoder writes the client's system prompt as its OWN turn after the header + tools turn, so
  the root left it out (Strata #9729). The root is now the end of the run of leading same-role turns, and the
  retention policy pins the same root the read saved; `SAGUARO_CACHE_ROOT_RUN=0` restores the first-boundary scan.
  The card effect (the re-read saved) is not yet measured.
- **Tools: the card batch runner (`bench/card-138/`) runs the card A/B batch end to end.** It turns production off
  per host before the first load, re-checks before every load and restores it at the end or on any failure; a
  failed load marks its ports FAIL-LOAD instead of ending the batch; and the keep/drop verdict reads all four
  figures - decode, the 8K/32K reads and the resumed TTFT: a port that wins reads by >= 3 % beyond the noise band
  with decode flat is KEEP-WIN, one that loses any figure beyond the band is the DROP candidate. Its 36-check unit
  test runs CPU-only.
- **Tools: `tools/qwen4/engram_check.py` checks a PLE-table GGUF against the engine loader's contract** (header-only
  Python, no engine, no GPU): the exact-name lookup, the format set, the row-byte geometry at both widths and the
  file's size/offset arithmetic as `PleTable::open` demands them. `--flash-next` checks the 160-wide geometry and
  `--selftest` runs synthetic accept/refusal cases.
- **Fixed: `--bench`'s prompt figures were the run's own saved prompts read back one token at a time.** The engine
  keeps conversations by default and a `--bench` run saved its own fixed prompts there with the per-prompt
  checkpoint, so the next run on the same pack read them back: a 2x P40 split printed 9 / 8 tok/s prompt lines with
  "prompt reuse seen" where the reads themselves ran 67 tok/s (a first run on a fresh folder read 76 / 63). The
  plain `--bench` now starts from a fresh throwaway conversations folder, as `--compare`'s have. The bench line
  also names what drafted - the split's prompt-lookup drafts (33 % / 81 % accepted; ERNIE runs the engine's DSpark
  off) were labelled DSpark and now say "prompt lookup" - and ERNIE's decode profiling reports real stage times
  instead of 0.00 ms everywhere (its layer path marked no stages and the CPU lane's IQ path counted no phases, both
  behind the existing profiling switches, off unchanged). The fix's card effect is not yet measured.
- **Fixed: the P40 sweep's "before" card sample was taken between runs, catching the resting card at its idle
  clocks** (sm=544 mem=405 on a P40), and the idle-clock befores fed the table's drift drops and SIGN-SPLIT rows;
  the sample is taken after the load's warm-up request has the card up, so a run pairs with the hot state its
  figures belong to. The sweep's default run folder also resolves with no `HOME` (a `systemd-run` unit gets neither
  `HOME` nor `XDG_CACHE_HOME`): `XDG_CACHE_HOME`, else `$HOME/.cache`, else the passwd database's home for this
  uid, else a named stop; `--out` unchanged. `docs/MODELS.md` records the updated MTP weights: +5-7 % decode on
  the 2x P40 split, measured with the standalone file and no retuning.
- **New opt-in `SAGUARO_ARENA_PREFAULT=1`: a fresh expert arena of 8 GiB or more is populated by touching its
  pages from several threads before the serial lock (mlock / VirtualLock) walks it** (idea ported from
  ik_llama.cpp #3096, credited in NOTICE.md; no code copied): one zero byte per page, so the region
  stays byte-identical to a fresh mapping; the width is `SAGUARO_ARENA_PREFAULT_THREADS` (default 8, clamped 1..32).
  Upstream measured the serial populate at ~40 GB/s whatever the thread count against ~120 GB/s for pages touched
  from several (387 GiB: 10.7 s -> 3.4 s); not yet measured on our stack. The switch is for the arena's serial-lock
  paths only - the default load path already populates through the parallel load readers - and a re-bound
  shared-file arena (another engine serving from it) is never prefaulted. Default off.
- **New `POST /v1/cache/clear` (opt-in `SAGUARO_CACHE_CLEAR_API=1`): the server's conversation cache can be
  emptied while the engine runs** - the Monitor's conversation rows and the client sessions' records, keeping a row
  with a turn running and answering what the engine still holds (`engine_held`) rather than claiming it (no wire
  command from the server forces the engine's own tiers). An ops lever for the long-running serve instead of a
  restart (the idea of Basalt #2576, no code copied, credited in NOTICE.md). Default off; not yet witnessed on a
  real engine.

### Saguaro 1.3.9 (2026-12-14)

**Fixes**

- **Fixed: a Qwen4 tool call written inside the thinking was lost.** When the model ended its thinking by writing the
  end marker as plain text and put the call on the same line, the server kept the call as reasoning: the turn ended
  with no call and the agent's edit was silently dropped. The call is now read as a call; a plain-text mention of the
  marker in ordinary reasoning still stays reasoning. Port of Strata #8073.
- **Fixed: `SAGUARO_SM61_Q8IL=1` made a Tesla P40's logits non-finite at every position (issue #15).** The interleaved
  Q8_0 kernel read the one-copy packed Q8_0 matrices (the Qwen4 default on Pascal) as GGUF blocks, so every dot was
  garbage. The kernel now declines those matrices and they run the packed kernel, bit for bit the switch-off path,
  with one log line. With the switch on, the output head still uses a different summation order from the default, so
  answers are not token-identical to the default; speed was flat on a P40 (decode -0.2 %), so the switch stays off
  by default. Tests: `q8il_one_copy_select_test`, and a one-copy case in `mmvq_il_parity`.
- **Fixed: a conversation's third turn could re-read the whole prompt from 0** when `SAGUARO_SLOT_GRID` was below 2 and
  `SAGUARO_CKPT_SPREAD` was 0, if the client left an earlier turn's reasoning out of the history it sent back. The
  read now goes on from the previous turn's end-of-prompt point.
- **Fixed: re-opening a per-layer-embedding (PLE) table that lies past the end of its file hung in `close()`**
  (port of Strata #9493; `ple_reader_test` covers both reader modes).
- **Fixed: a NaN or near-zero temperature now samples greedily** instead of producing undefined probabilities (port of
  Strata #9485).
- **Fixed: a `logit_bias` of -99.99999 was rounded to -100, which bans the token outright.** The engine key now
  keeps nine significant digits (port of Basalt #2439).
- **Fixed: a race in the Hy4 / Ling CPU lane when several GPUs called it at once** (port of Project Maya ac58f5ce41;
  `hy4_lane_concurrent_test`).
- **IQ1_S and IQ2_XS kernels read packed bytes by shift-and-mask instead of pointer casts** (port of Basalt #2392).
- **Fixed: a failed conversation-cache write can no longer leave a half-published entry** (port of Strata #9486).
- **Fixed: `SAGUARO_MTP_DRAFT_PASSES=1` refused to start on a multi-card layer split** ("mtp: incompatible shared
  weights"). The pass drafter now loads on the card that holds its shared weights, and if its setup still fails the
  server starts anyway with per-slot MTP drafts and one log line.

**Faster**

- **Tesla P40 (sm_61): Qwen4 prompt reads use cuBLAS's FP32 kernel for the dense projections (issue #14;
  `SAGUARO_DENSE_F32=1` joins the sm_61 defaults).** Measured on a P40 with UD-Q4_K_XL: 8K reads 894.6 -> 955.4 tok/s
  (+6.8 %), 32K reads 908.4 -> 974.3 tok/s (+7.3 %), decode unchanged, greedy answers byte-identical. The issue's
  reporter measured +4-5 % on 2x P40 with UD-Q6_K. `SAGUARO_DENSE_F32=0` or `SAGUARO_SM61_DEFAULTS=0` turns it off.
- **Session-file saves are pipelined:** two write buffers and a writer thread, so filling the next block overlaps
  writing the last (port of Strata #4411).

**Agents and the API**

- **Tool-call arguments are repaired against the tool's declared schema before the client sees them** (port of
  Strata #6315 and #9599, including JSON Schema `$ref`). The common case is a parameter name missing its plural `s`
  (`command` for a required `commands` array), which a validating client would drop. Only arguments the schema
  already rejects are rewritten, on both the streamed and the final view of the call.
- **`POST /slots/<id>?action=save|restore`** saves and restores a conversation's engine session over HTTP (port of
  Strata #9483's server half). Off unless the server is started with `--slot-save-path DIR`; filenames that are
  paths, hold `..` or control characters, or run past 255 bytes are refused.

**New switches, all off by default**

- **`SAGUARO_MTP_DRAFT_PASSES`**: batched MTP draft passes (Basalt #2022's pass runner) inside the shared decode step.
  Measured: +0.2 % decode on an RX 9070 XT, output byte-identical.
- **`SAGUARO_ZERO_COPY_COMBINE`**: the zero-copy combine half of Strata #9539. Measured: +1.1 % decode on an RX 9070 XT
  and +0.6 % on 4x T4, within noise on a P40, output byte-identical on all three.
- **`mtp_q4` and `spec_min_p` run-config keys** (port of Strata #9404). Measured: -0.8 % decode with
  `mtp_q4=head` + `spec_min_p=0.5`, and the output changes, so they stay opt-in.

**Release tooling**

- **The release gate runs a load soak for every release candidate** (`--soak`, `--no-soak`, `--soak-min 15-30`,
  default 20 minutes): more conversations than the host has slots, long agent-style prompts with gaps between turns,
  plus one long answer. It passes only with no request errors, every conversation finished, a clean engine log and
  the server still answering. `--release` refuses a candidate whose soak did not pass on every host. Load generator:
  `tools/qwen4/ckpt_reuse_bench.py`.
- Test builds are now tagged `vX.Y.Z-beta.N`; `-rcN` is kept for real release candidates.

### Saguaro 1.3.8 (2026-12-13)

- **Fixed (Mac): a long conversation was refused when macOS was short of memory.** With the experts mapped in place
  (`SAGUARO_METAL_STREAM=0`), nothing gave way, so once other programs held part of the memory kept for macOS, any
  growth of the K/V was refused ("this conversation needs 131208 tokens of context (0.0 GB more K/V); this Mac has room
  for 131072 tokens now"). The K/V now grows anyway while the engine's own memory stays under the cap it already plans
  by (the lesser of the GPU working set and the RAM less macOS's share); macOS pages other programs and the mapped
  model out for it, which is slower but keeps working. Refused only past that cap, with a message saying so. M2 Max
  32 GB, Qwen4-35B-A3B UD-IQ3_XXS: a 137,262-token turn with 1.7 GB available served at 34.6 tok/s (refused before);
  a 42.8K prompt on a fresh server with 6.3 GB available served (refused before at 32,768); a lone answer unchanged.
  Metal only.

### Saguaro 1.3.7 (2026-12-13)

- **Fixed: a full card, a missing Python package or a drafter on the wrong card could end the engine instead of one request** - a
  layer split's later card keeps a priced workspace for the windows it captures on first use and refuses at start, naming the card
  and what makes room, when the reserve leaves no expert slot (SAGUARO_SPLIT_POSTCACHE_MIB); the chunked GDN read on a split's
  stage thread returns its failure and the plain recurrence answers the request instead; the start names the Python package the
  model's tokenizer could not import, with the install line; and the DFlash2/DMTP drafters load on SAGUARO_PRIMARY_DEVICE, not
  device 0 (Strata #9240).
- **Fixed: `SAGUARO_MMQ_DP4A=1` together with `SAGUARO_MMQ_DIRECT=1` ended the engine on a Pascal card** (issue #13) - the
  prompt path's per-expert weight table is a host array, and the dp4a tiles were handed its ADDRESS while the llama.cpp MMQ
  branch beside them copies the addresses into the kernel argument; the first direct-mode product then read a host virtual
  address from the GPU (Xid 31 `FAULT_PDE`, `prefill copy_i32: an illegal memory access`). The tiles now take the table by
  value, as a kernel parameter, and refuse a group larger than the table (`dp4a_tab_test` pins it CPU-side). The kernel reads
  the same addresses, so nothing else changes.
- **Corrected: `SAGUARO_MMQ_DP4A` does not replace the FP16 dequant path on a P40** (docs/SETTINGS.md). On a compute-6.1 card
  the K-quant and Q8_0 experts already run through llama.cpp's MMQ, which on Pascal is itself an int8 dp4a kernel, so the
  switch trades one dp4a implementation for another and measured about 5x slower (2x Tesla P40, UD-Q6_K: an 8K read
  1260 -> 250 tok/s; one P40 with UD-Q4_K_XL: 8K and 32K reads about 4x slower, 10.8 -> 40.3 s and 39.0 -> 155.0 s). The FP16 dequant path it was aimed at is what a P100 (compute 6.0), `SAGUARO_MMQ_KQ=0` or an install
  without `libsaguaro_kq` takes. The switch stays off and the docs now say which path each configuration is on.
- **The Maya engines (GLM, DeepSeek, Hy4, Inkling 2, Ling, MiniMax-M3) wait 120 s before writing a chat's save**
  (`SAGUARO_TURN_SAVE_DELAY_S`; `0` writes every save at once): a chat that goes on or comes back within the
  window never pays for a write its next turn would have stolen - where the engine can serve the chat from RAM the
  queued write is dropped, where the file is the only copy a chat that comes back has its write urged instead (GLM's
  and MM3's writers are FIFO: beside another slot's still-delayed write the return can wait that write out - bounded
  by the delay itself). The same tokens; the Qwen engines keep their delta/re-base policy and the same 120 s default
  1.3.6 gave them.
- **Qwen4: the DFlash2 drafter gets two lossless speedups (`SAGUARO_DF2_FASTDRAFT=1`, default off).** Strata's PR #9326 (commits `7afbfa4` and `2824b77`; the copy-ahead gate and the vocab band are adapted from GPTware TensorFold, Apache-2.0 - credited in NOTICE.md), ported onto the Qwen4 DFlash2 path: (a) a copy-ahead skip - when the suffix drafter can already propose the next window from history (a match of at least 8 tokens), the round's neural drafter forward pass is skipped and the copied continuation takes the window, the deferred rows reaching the drafter's KV ring through `context()`; (b) a dynamic restricted vocab band - on Qwen4's 248,320-row head with no static draft-vocabulary file, the draft head scores `[0, 131072)` plus the 276-token special tail `[248044, 248320)` (about 47% less head traffic a round, no vocab file, no extra VRAM), an anchor token in the unscored middle band falling back to the full head for a few rounds. Both change only which tokens are drafted - the target's verify window decides every committed token, so the greedy answer is identical on and off (Strata measured +11.7% spec decode on an RTX 3090, 100% bit-exact greedy); the skip is a greedy-run speedup, a sampled run is never skipped. Off (the default) every round runs the full-head neural drafter as before. Not yet measured on a card, so it stays off.
- **The RX 9070 XT (RDNA4) drafts and serves slots faster out of the box:** the DFlash2
  drafter's verify window is capped at 4 tokens and pruned at a draft confidence of 0.10 on Linux RDNA4, and the
  checkpoint-pool / slot-copy batch stack plus the packed Q8_0 decode layout join the architecture's default
  switches (Strata PRs 9169 / 9165). Measured on a 9070 XT with Qwen4 UD-Q4_K_XL: a lone chat 12 % faster, 30K
  reads 13 % faster, two chats at once 2-5 % slower. Upstream measured these token-for-token identical; on a 16 GB
  card they are not: the packed layout keeps a second copy of 50 dense matrices (+510 MiB), so about 7 % fewer
  experts fit in VRAM, and experts computed on the CPU round differently. Answers differ in wording, as they do
  run to run, not in quality.
  `SAGUARO_GFX12_DEFAULTS=0` turns the defaults off.
- **Fixed: an RX 9070 XT (and any HIP card) could end the engine on a checkpoint restore beside a decoding slot**
  ("operation not permitted on an event last recorded in a capturing stream" / "operation failed due to a previous
  error during capture"; the engine exited and the in-flight requests were lost; about every 5 minutes under heavy
  agent load with more conversations than slots). HIP rejects a wait on any event whose last record was on a stream
  that is capturing at that moment, and the failed wait breaks the capture; CUDA only rejects events recorded inside a
  capture, so NVIDIA cards never hit it. A slot's deferred-commit event is now recorded on a stream no capture uses
  (same completion point, same tokens), and on HIP the five blocking copies that can run beside a capture (slot
  pregrow, read fit, layer pause) are queued and waited instead.
- **Fixed: a batch slot could read unmapped K/V memory after a shorter conversation followed a longer one** ("verify
  batch: layer N never rang (an illegal memory access was encountered)", the engine exited). When an idle slot that
  keeps its conversation is trimmed, its streamed K/V residency now starts over, as a rested slot's wake does; the
  host copy holds every cell, so the same tokens come out. Shared code: CUDA and HIP.
- **Fixed: with more conversations than slots, a conversation that left its slot could be neither parked nor saved,
  so its next turn read the whole conversation again.** A turn save waiting behind the 120 s write delay was treated as
  already written when another conversation took the slot, then cancelled; now the taken slot's queued save is written
  at once (only that slot's; the others keep their delay), and a cancel on a conversation that goes on in place keeps
  its purpose. Since 1.3.6.
- **Fixed (Mac): a prompt read beside a decoding chat stalled both.** A batch read is now cut into the Metal window's
  own 2048-row chunks (it was cut to 1024, and to 512 beside a decode, each piece paying the full pass over the
  experts not in memory), and the decoding chats get as long as each piece took. M2 Max 32 GB, Qwen4-35B-A3B
  UD-Q4_K_XL: a chat decoding beside a 15K read 9.9 -> 23.5 tok/s, that read 198 -> 299 tok/s; a lone 14K read
  ~420 -> ~590 tok/s.
- **An agent's next question no longer makes the whole conversation be read again.** Agents (opencode, Hermes) send the chat back with
  the answer re-written - the reasoning left out, a tool call's arguments in another order - and the tokens stopped matching, so a long
  conversation was read from the start every turn: 48 s to the first token at 262K tokens, against 0.27 s when they matched. The answer
  the model actually wrote is put back where the client's spelling was, and the first token comes as fast as an unchanged chat's. It takes
  the answer sent back as the model's own re-spelled, so an answer the client edited or reverted has the model's original put back in its
  place - the edit is not kept.
- **The same output, a faster prompt pass:** three kernel rewrites that are bitwise identical - the expert router picks
  from a sorted-per-lane list instead of rescanning every expert per pick, the prompt attention's scores table avoids
  shared-memory bank conflicts, and the 4-bit KV cache's prompt reads fetch wide aligned chunks instead of 2-byte ones.
- **A wave of upstream (Project Maya) fixes and speedups, ported:** DeepSeek GGUF packs with experts in RAM decode faster (the CPU lane's
  jobs wait per entry instead of on a barrier and the longest job takes the batch first; `SAGUARO_DS4_CPU_FLOW=0` goes back); the DS4
  store's calibration and watchdog fixes (a RAM-store miss no longer skews lane timing, a `--ppl` or profile run can no longer flip the
  host's lane policy for good, null guards, a shorter lock hold); Qwen4 chats whose `max_tokens` meets the thinking budget now get their
  answer instead of empty output; Ling's sampled decode runs about 18 % faster for the same tokens; GLM's host event waits sleep instead
  of burning a core per draft round; the loop guard's per-request work on long agent sessions drops from tens of ms to single digits with
  `SAGUARO_LOOP_GUARD_MEMO=1` (off by default).
- **T4: the prompt's experts can run on the fused int8 kernels** (`SAGUARO_PF_FUSED_SM75`, off): on a 7.5 card the
  Qwen4 / Flash-Next prompt's gate/up and down projections take a dedicated Turing kernel instead of the MMQ path. The
  Qwen4 packs' downs are covered too, so with the opt-in all of a Qwen4 layer's experts fuse (its IQ3_S / IQ4_XS / Q4_K
  / Q5_K / Q6_K downs; `SAGUARO_PF_FUSED_SM75_DN`, on, `0` rolls those downs back).  `SAGUARO_PF_FUSED_W8=1` (off) runs
  a Turing card's gate/up and down launches in a warp-specialized form instead - producer warps decode the weights to
  int8 in shared memory while consumer warps run the same int8 products, bit-identical to the plain form and a few
  percent faster (Strata PR #9283, measured on their Quadro RTX 6000); other cards ignore it.  Not yet measured on
  our cards; with the switches off nothing changes.
- **Two chats at once on a Mac draft for each other:** `--batch-mtp` now runs on the Mac build (it was refused there - its batch slots
  took one row a window, so a slot had nothing to draft). Each chat's MTP head proposes tokens the other verifies, as on CUDA and HIP;
  the answers are the ones greedy decoding gives with drafting off.
- **The Monitor's Context panel shows every conversation the box holds, whatever its state**: a conversation whose turn ended but that the engine still holds - its slot not given back yet - counts in Used like a running chat's, and its Cache column is filled (before: a 176,507-token conversation idle 260 s showed nothing, while the engine held its K/V in VRAM and pinned RAM for the whole elastic-idle wait). A conversation the engine gave back to its drive shows as "in RAM (file cache)" while the OS still holds its session file in RAM - its next turn reads it back from there, not the drive - beside Parked in RAM in the same colour, with its size, and counted off no capacity (the OS can drop it any moment); otherwise its row reads "On disk". The engine's log tells the release truthfully too: when the conversation was already saved on disk, the elastic-idle line says "given back (already saved on disk)" instead of "its K tokens parked in 0 ms" - 64 of 68 releases on 12-11 took that path, and the park never happened.
- **Fixed: a request after the expert cache gave VRAM back could crash the engine.** With `--vram-elastic`, the
  server's VRAM command shrinks the cache when another program needs the card - and the experts in the tail it gave
  back stayed marked resident: a later request could compute one from an address the driver no longer maps, an access
  violation that ended the engine (the crash Basalt's open PR #2373 fixes for their issue #1942, the same shape on our
  tables). The tail's residency entries are retired with the segments - those experts become CPU misses, as any expert
  outside the cache is, and a grow that maps the tail again puts them back - a new admission never takes a dead slot,
  and the prompt path that meets one says so by name instead of reading through it. `expert_cache_segmented_test`'s
  new checks pin the shrink/grow behaviour (the run needs a GPU).
- **Fixed: a deleted engine-log folder no longer keeps the server from restarting the engine.** Opening the log
  creates the file but not its folder, and a restart relaunches the engine with its stored command - so with the
  log's folder deleted from under the server (a cleanup, a moved folder) every start failed and the server answered
  a clean error while the engine never came back until someone recreated the folder by hand. The folder is now
  recreated before the log is opened - at the start, at a restart, and for the vision log too (Basalt's fix for
  their issue #2334, commit 7731f3b1, the same shape; `test_restart_recovery`'s DeletedLogFolderRestart covers both
  drivers - red without the fix, green with it).
- **Fixed: a plain `cmake` configure builds Release again, on CMake 4.x with MSVC too.** CMake 4.x initializes the
  build type to Debug before `project()` runs, so the Release default this tree sets after `project()` never fired
  there: a plain configure silently built a Debug engine (unoptimized, asserts on). The default now runs from a
  top-level include - after reading the toolchain, before `project()` enables the languages - so an explicit
  `-DCMAKE_BUILD_TYPE`, the `CMAKE_BUILD_TYPE` environment variable, a toolchain's choice and multi-config
  generators all keep theirs. One consequence on MSVC: a plain configure is Release when the PDB options are chosen,
  so a release build now gets the PDB issue #31 promised (Basalt's fix for their issue #2312, commit 68317419).
- **Fixed: a CUDA build links the cudart/cuBLAS of the nvcc that compiled it, not an older distro package beside
  it.** On a host carrying both the distro nvidia-cuda-toolkit (Debian/Ubuntu, CUDA 12.x) and a newer nvcc (CUDA
  13), CMake's toolkit search could take cudart and cuBLAS from the distro package: the engine built and ran
  against the older cuBLAS, which for dense fp16 products falls back to a single pinned SIMT kernel - upstream
  measured about half the prefill throughput on such a host (decode unchanged), and on the newest cards the older
  cuBLAS does not know the architecture at all. The toolkit root now defaults to the CUDA compiler's own toolkit;
  an explicit `-DCUDAToolkit_ROOT` or the environment variable still wins, and on a single-toolkit host nothing
  changes - the fix moves no arithmetic (Basalt's fix for their issue #2280, commit fb5aba0a).
- **Fixed: a returning chat is answered at once, not after another chat's long read.** A chat coming back with a few new messages (96757 of its 96802 tokens reused) had its read wait for the round already running - and when the front of the request line was a request the engine serves only after the round (an older-style request), it waited for the whole round: 45 new tokens waited 24.6 s behind another chat's 382744-token read, then took 345 ms itself. A turn whose new tokens are small (fast-lane sized, or a restore plus a short tail) now goes ahead of a line the run cannot take and is read on its own - answered at once; the long read keeps going, its time unchanged. One shared path, no new switch; the engine logs each such turn ("its N new tokens ... go ahead of the line the run cannot take").
- **One decode path for everything:** the main context's old solo loop is gone - every request is answered by a batch
  slot, and a single-place install runs its one slot in turn (drafting, the measured PCIe share and the tail-skip
  default as before).  A request a slot could not hold waits for a running request to end and tries the slot again,
  instead of going on in the main context; the Mac's slots draft too (--batch-mtp runs on the Mac build), so a chat
  left alone there decodes with its slot's drafts as everywhere else.  `--repeatable` runs on that one slot, and
  `logit_bias` stays refused with batch slots.
- **The auto expert cache no longer reserves slots for experts that do not exist (from Strata #9449):** `--expert-cache auto` sizes the cache from the card's free VRAM, and when no expert profile is loaded that size was not bounded by the model's own expert count - a card with enough VRAM could be handed one slot per (layer, expert) pair and then some, the surplus slots phantom: VRAM sized and counted free but claimed by no expert. The auto size is now capped at the model's `n_layers * n_experts` (and at a loaded profile's pair count when there is one). Upstream's 5090: the cache fell 23.67 -> 16.88 GiB and prefill gained up to +26.8% from the headroom. The T4 / P40 / RX 9070 XT / Mac all size under the cap today, so on this fleet this is headroom for large-VRAM cards, not a behaviour change.

### Saguaro 1.3.6 (2026-12-11)

- **The loop guard now catches hesitation, not only exact loops (PolyStrata #674's idea, MIT).** A model that is not repeating a block exactly can still be stuck: short prose lines again and again while it thinks ("Wait." / "Let me check." ... - 8K-16K+ tokens of it on the small quants). Every 128 thinking tokens the last 16 non-empty lines are scored; 15+ short prose lines (56 characters or fewer, 9 words or fewer - code, JSON and lists skipped) that repeat with few distinct words close the thinking with the model's own end-of-thinking token and let it answer, the sampling never changing. Normal thinking, plans as lists, code, JSON and varied short lines score 0 (`serve/test_loop_guard.py`'s Hesitation pins both sides). `SAGUARO_LOOP_GUARD_HESITATION=0` turns it off.
- **Fixed: the loop guard no longer cuts a correct repeated answer out of the prompt.** A chat that asked the same thing three times had its answers left out - a paragraph the model wrote in three of its answers is what a loop looks like, so the collapse cut them and the questions went out with no answers between them, and the model answered the wrong one (wrong-1796997655, wrong-1796988770). A paragraph written again under a user turn whose text an earlier turn carrying it also had is the user asking the same thing and the model answering again - not a loop, it stays; and a cut never leaves a question without its answer: the first answer of a turn that asked something which the cuts would take away whole stays, text and all. Real loops are still cut - a paragraph repeated inside one answer, repeated answers to different or empty user turns, repeated tool rounds (`serve/test_loop_guard.py`'s RepeatedQuestions pins both sides).
- **The wait for room is bounded, not for ever:** after 3 refused tries or 60 s, new requests wait behind the one that waits, so the running ones end and it gets the main context; a prompt too large for the context even alone is refused at once with its sizes.
- **Fixed:** a decoding chat could stall and fail while another chat's prompt was being read and borrowing expert slots
  (its window ran the wrong graph and waited for a ring that never came; 4 x T4: 17 of 50 benchmark jobs failed); a
  window is now served by the graph it was launched with.

- **Monitor:** with every expert on the GPUs the page no longer says that most experts run on the CPU.
- **Qwen4 and Flash-Next write far less to the disk:** a finished turn is saved 120 s later, and not at all when the chat goes on first
  (its next save covers both). On mangonel's real traffic that is about a fifth of the writes (~1.6 TB a day before); returning chats
  answer as fast as before. `SAGUARO_TURN_SAVE_DELAY_S=0` saves every turn at once again.

- **The Turing prompt's block scorer spreads over the card on shorter prompts** (from Strata #9295): a CTA took a fixed
  512 key blocks to score, so a short prompt's few CTAs left the card mostly idle (upstream: 4-36 CTAs on a 72-SM
  card); the range is now picked per call - the smallest that gives about 4 CTAs per SM of work, 128..512
  (`SAGUARO_SCORES_THREAD_BR` fixes it). Upstream's Quadro RTX 6000: the scorer 170.6 -> 70.3 ms on a cold 16.5K Qwen4
  read; the T4 A/B is owed. The scores are the same bits for every range (the parity test covers the new small
  contexts), and the prompt attention's Turing path takes upstream's conflict-free probability layout - the same bits
  by construction.
- **Fixed: a slow drive no longer gets the engine killed mid-request, and the Context panel no longer over-counts.**
  The watchdog's disk-wait allowance now reads the engine's threads actually waiting on disk (state D), so a drive
  slower than the tier's counters can show is not mistaken for a hang - and a request that needs no saved conversation
  no longer waits behind folder I/O it would not use; the Monitor's Context panel counts what the engine holds now -
  an idle row's cache is no longer claimed as used VRAM/RAM (mortar showed 3.73M positions where the engine held 690K
  live and one park), and Parked shows the engine's own token figure, never one derived from the bytes.

- **Fixed: the expert RAM tier never exceeds MemAvailable - the stock config's arena shrinks to the PLE room rule's room (plan qfn-ram-tier-overcommit part 1).** The 1.3.6-rc1 gate's Paul box (31 GB RAM + a Tesla P40, Qwen4-35B-A3B UD-Q4_K_XL) OOM-killed the engine: the 19.92 GiB expert arena over 20.71 GiB available, the K/V and the engine's own share pushing anon RSS to 22.4 GB. The stock shape (no `--resident-experts`, no `--resident-budget-gib`, no `--mmap-experts`, no shared arena) loaded the whole expert set into one arena; the #633 check only warns when `available < need`, so the arena loaded and the kernel killed it. `tier_room()` - the PLE room rule (`ple_auto.hpp`) turned around, the free RAM less the committed K/V and the headroom, saturating, never over the reading - sizes the tier's default; `clamp_resident_budget` and `expert_tier_want` count the committed K/V in the what-fits sizing (a NAMED budget's clamp stays the headroom-only room it was, its cap being the caller's P124x); `pin_cache_complement`'s no-budget whole-complement check (#403) is the rule's room with the K/V in it, so the auto tier yields its room to the K/V and the PLE decision counts the size the tier really takes. `generate.cpp`'s stock shape flips to the resident file tier sized to the room when the arena's whole load does not fit it - the hottest experts by profile rank kept in RAM, the rest read from the files, one line saying so - and to the file tier outright when no room is left beside the K/V and the headroom (the documented low-RAM mode); not on Metal, whose arena is the streamed one the Mac setup sizes (`SAGUARO_METAL_ARENA_GB`, the 1.3.5-rc4 Mac gate's fix). `ple_auto_test` (CPU only) rebuilt and run: 61 checks, rc 0 - Paul's box now 14.75 GiB tier, 0.25 GiB room, direct; the `expert_tier_want` K/V pins stand. The named-budget paths' behaviour is unchanged (kv 0).

- **Fixed: the Qwen4 setup asks the RAM question with the expert set, not the fit's spill, so `--ram-budget-gib` is written and kept (plan qfn-ram-tier-overcommit part 2).** On the same Paul box, `set_up_qwen4` asked `qfn_ram_question` with the fit's `spill_gib` - 1.43 GiB on that big card, what is left after the cards' VRAM - under the 8 GiB floor the question skips at, so `--setup --yes --ram-budget-gib 12` wrote no `--resident-budget-gib` and no `installer.ram_budget_gib` and the engine loaded the 19.92 GiB stock arena until the kernel OOM-killed it; `--update` ignored the flag the same way. The claim is now the expert set - `qwen4_expert_gib`, the weights less the dense part, what the stock shape's one arena loads - so the question is asked, the answer (4 GiB held + the tier) written, and a later update keeps the config's own answer; the early return still guards a genuinely small expert set. `tools/test_setup_qwen4` on a fake 31 GB P40 PC: the spill skips the question even with the flag (the bug), the expert set is asked and gives tier 8 / answer 12.0, an update keeps it, and the config carries `--resident-budget-gib 8` + `installer.ram_budget_gib` 12.0.

- **Fixed: a `--yes` re-run keeps the install's own GPU set at any size, not just a multi-card one (plan qfn-ram-tier-overcommit part 3).** On the same box, `./saguaro.sh --setup --yes --no-start --ram-budget-gib 12` on an existing Qwen4 install rewrote its GPU choice from `"gpu": [1]` to `[1, 0]`, + layer_split 33 + parallel 2, because the keep-the-config's-cards rule only fired when the old config had more than one card - a single-card install on a multi-card box was re-picked by `--yes` to every suitable card. `keep_config_gpus` (the rule, shared by `set_up_qwen4` and `set_up_qfn`, which carried the identical `len(prev["gpu"]) > 1` condition) now keeps the config's cards at any size unless `--gpu`/`--gpus` names them; a card that is gone still fails the picker's check, as the multi-card case always did. `tools/test_setup_qwen4`: the single-card install is kept and flows through `choose_gpus` to `[1]` (not the picker's `[0, 1]`), the multi-card install as before, `--gpu`/`--gpus` win, no prior set keeps nothing.

- **GLM's HIP elastic zeroing fill is bounded, and the RX 9070 XT's load refusal is bisectable (`SAGUARO_GLM_ELASTIC_ZERO`, on).** rc1's first start on mortar's RX 9070 XT (gfx1201, ROCm 7.1.0) died in the elastic expert pool's grow - "glm elastic: HIP0 layer 4 grow refused: hipDeviceSynchronize after the zeroing fill refused: hip 700", then hipMemUnmap refusals, "the expert pool (7460 MB) did not allocate" and hipBLASLt 700. `hip 700` is the sticky code: the fault precedes the sync that reports it. The zeroing fill is the HIP-only addition (CUDA's `vmm_back` zeroes nothing), and the elastic state's fixed part is backed in ONE `vmm_back` call (~1500 granules, gigabytes at a long context) whose single `hipMemset` was the largest one fill kernel any engine runs on this card - a fill whose page fault the driver processes late poisons the context and surfaces as a `hip 700` at a later grow (k4 follow-up 2). The fill now runs in the grant planner's bounded spans (at most 32 granules a `hipMemset`, hy4's card-proven shape), each waited out: every fill kernel is MB-scale, and a fault is caught at the span that raised it and named at its own offset, the pool rolled back. Where a grow is one granule - the expert pool's, `seq_grow`'s - it stays the one fill and one wait k4's guard always was. `SAGUARO_GLM_ELASTIC_ZERO=0` skips the fill itself: a start that loads with it off and not with it on pins the fault on the fill, whose fix would be to zero nothing the weights overwrite (the expert pool is not zeroed on the CUDA branch). The CUDA branch is byte for byte unchanged. The gfx1201 build and the mortar card starts are owed (this host has no ROCm): the stub syntax check and both HIP static gates pass, and the fill's own arithmetic is the grant planner's (`glm_memory_test`'s `check_vmm_grant_plan`).
- **QFN: the PcieAuto fast-link rule, opt-in (`SAGUARO_PCIE_FAST_LINK=1`, default off until the card A/B).** A port of Strata PR #8859: on a discrete card whose measured host->device link is fast (>= 20 GB/s - a PCIe 4.0/5.0 x16 slot; a PCIe 3.0 x16's ~15.75 GB/s stays below the gate), the start-up rule and PcieAuto jump `pcie_frac` to 1.0 - the GPU reads every missed expert over the link and the CPU expert pool is never woken for the 1-2 experts the 0.60 ceiling would have left over (the pool's per-layer dispatch/barrier stall Strata measured at 1.82-6.47 ms/round; +18..57% on UD-Q4_K_XL, +36..47% on IQ3_S, their 16 GB PCIe x16 card). Single-GPU only (an asymmetric split never applies GPU 0's 1.0 to a slow secondary card); integrated cards, an unset switch and `--pcie-frac` keep today's bytes. The share moves experts between the CPU pool's and the GPU's paths, which are not bit-identical, so answers can shift - the rule is a pure header (`strata/core/pcie_fast_link.hpp`) with a CPU test (`pcie_fast_link_test`); the per-host card A/B is the manager's (`tools/card_tests/pcie_fast_link_ab.py`).
- **Qwen4 on a T4 (sm_75): the IQ packs' prompt experts can run on the int8 tensor cores (`SAGUARO_PF_FUSED_SM75=1`, default off).** The fused int8 prompt path (moe_fused_iq.cu) covered only the Q2_0 pack on Turing - "the codebook formats' do not fit 64 KB at 4 warps a row" - so Qwen4's UD-IQ2 / UD-IQ3 packs' prompt experts stayed off the fused path on the T4. They now run at 2 warps a row, which fits the 64 KB budget (IQ2_S, the largest, 53,760 B), on the m8n8k16 int8 MMAs - a port of PolyStrata 097a4628a's (#340) `--prompt-int8` Turing unlock, credited in NOTICE.md. Numerics-changing (the int8 tensor-core products round differently): opt-in, and the manager's card A/B (top-1 agreement vs the FP16 path on our packs, the KL gate, prompt tok/s) decides the default. The Q2_0 pack's path and every other card are unchanged.
- **Qwen4: `--draft dflash2` drafts with the DFlash2 block drafter (`SAGUARO_DF2_QWEN4=1`, default off).** The engine's DFlash2 drafter - Strata's `Dflash2Drafter` and CUDA kernels (MIT; the checkpoint, RadixArk/Qwen4-35B-A3B-Dflash2, Apache-2.0 - credited in NOTICE.md) - now generalises from Flash-Next's fixed geometry to the Qwen4 pack's: Q4_0 matrices (a 4-bit GEMM and the attention's Q4 tile), causal block attention, and the pack's own `block` / `conv_kernel` / `top_k` widths, with the load gate checking every tensor's shape and the pack's `cfg` so a malformed pack fails at load with a name. Off (the default) nothing changes - Qwen4 + `--draft dflash2` is refused as before and the Flash-Next drafter reduces term for term, so no output bit moves; on, the Qwen4 pack loads under this opt-in speculative path and the verify window decides the committed tokens. The gate and the geometry are a pure header (`df2_pack_gate.hpp`) with a CPU test (`df2_pack_gate_test`); the acceptance, A/B and VRAM figures on a card are the manager's.
- **Qwen4 DFlash2 is HIP-clean for the AMD cards, and the Metal phase is planned.** The Qwen4 `--draft dflash2` path above (default off; MTP stays the default drafter) is ported to the engine's HIP shim for the wave32 RDNA targets (gfx1201 / gfx1100). The audit found one arithmetic gap and closed it: the opt-in draft-head re-quant's (`SAGUARO_DF2_HEAD_Q4`) `x*id + 8.5` pair could be contracted by clang into a single FMA on HIP, moving a Q4 code at a tie where ggml's reference keeps two roundings - it now keeps its two roundings on HIP under a contract-off region over the plain product (the tree's own pattern for HIP, where the rounding intrinsics are plain products clang may fuse), and on the CUDA device exactly as before, byte-identical on every other shape (the CPU test that pins the requant against ggml passes: 13712 blocks, and the pack-gate test still passes). The rest was already HIP-complete and is verified as such: every CUDA name the loader and kernels use has a shim mapping (the HIP-compat source gate passes, no inline PTX), the dp4a is the shim's signed dot4 on RDNA3/4, the attention's cross-lane reductions are full-wave32 masks, and its shared memory (42 KiB) is inside the 64 KiB budget. Checked on this host (no ROCm, no GPU): the source gates, the host translation units through the Metal compat shim, the changed header's three compile shapes, and the two CPU tests - the real hipcc gfx1201/gfx1100 build and the card A/B are the manager's. The Metal phase is planned in `DESIGN-qwen4-dflash2-metal.md`: the shared loader already parses against the Metal compat shim and the runtime's graph capture is real, so the work is the 20-kernel MSL layer (ported from Strata's `dflash2.metal`, the Qwen4 geometry) behind the same `Dflash2Drafter` interface, with MTP staying the Mac's default drafter whatever the M2 A/B says.
- **DeepSeek: `--mmap-experts auto` can copy the most-routed part of the CPU lane's experts when the RAM holds most of them but not every one (`SAGUARO_DS4_COPY_PART=1`, default off until the card A/B).** Today auto is all-or-none: every expert copied when they all fit, none when they do not - and the none case reads the SSD at every token. With the switch on and the RAM holding at least `SAGUARO_DS4_COPY_PART_MIN` (0.80) of the experts' bytes, the most-routed part is copied (sized as `--mmap-experts off` sizes it), the rest read in place, and the prompt path DMAs the copies from where they lie. The same expert bytes either way, so the answers do not move. Project Maya's PR 1649 (router0mail), ported; their card run (R9700, UD-IQ1_M): first token +100 tok 3.90 -> 1.96 s, prompt 2K 227 -> 359 tok/s. The rule is a pure header (`ds4_prompt_mem.hpp`) with the PR's CPU test beside `copy_all_auto`'s; the builds and the card A/B are the manager's.
- **GLM-5.3-Flash's prompts read faster on Pascal, two opt-in switches (default off until the P40 A/B grades them).** `SAGUARO_GLM_PREFILL_ATTN_TILED=1` reads the prompt's sparse attention as a register-tiled FP32 kernel - 64 heads a block instead of 16, a token's latent rows read once for all of them, INT8 latents decoded in F32 and integer instructions instead of FP16 multiplies (upstream's 2x Tesla P40, Maya-S24: prompt 2K 124 -> 138, 8K 188 -> 232 tok/s, decode unchanged; the same F32 arithmetic summed in another order - rel L2 7e-7 median against the 16-head kernel - so greedy answers can differ from the switch off), and `SAGUARO_GLM_PASCAL_MMQ=1` multiplies the dense projections' quantized weights through the experts' MMQ kernels (dp4a) as one "expert" every token goes to, instead of a dequantize to FP16 + cuBLAS in FP32 (upstream's 2x Tesla P40: prompt 2K 125 -> 136, 8K 187 -> 207 tok/s; the activations round to Q8_1 as the experts' do, so answers differ from the cuBLAS path in the last bits). Both are ports of Project Maya PRs #1653 + #1650 (MIT, credited in NOTICE.md); off, every read is today's bit for bit. The sm_61 build needs a CUDA 12.x toolkit (CUDA 13 dropped Pascal; the tiled attention's register budget wants nvcc 12.4+) - the P40 builds and runs are the manager's.
- **QFN on AMD gfx12 (RX 9070 XT / gfx1201): the fused MoE prompt path's Q4_K and i-quant down projections, opt-in (`SAGUARO_PF_FUSED_IQD=1`, default off).** On gfx12 the fused native experts covered these down projections: Q2_0 / IQ4_NL always, Q5_1 / Q8_0 under `SAGUARO_PF_FUSED_KQ` (the gfx11 "Aurora" opt-in); the K-quant downs (Q4_K / Q5_K / Q6_K) and the signed i-quant / IQ4_XS downs (IQ2_XXS / XS / S, IQ3_XXS / S, IQ4_XS) fell back to gather + FP16-dequantize + hipBLASLt. `native_w11_kernel` now walks a Q4_K / IQ4_XS / i-quant DOWN's 256-value super-blocks the way its gate/up instances already do - on a build whose expert n_ff is a multiple of 256 (Qwen4's 512) - behind `SAGUARO_PF_FUSED_IQD=1` on gfx12; only the down side changes, so a layer still needs its gate/up covered as today. Off (the default) the path is byte-identical to today and no existing down moves; on, those downs take the fused int8 path instead of MMQ, which differs from the FP16 expert path at rounding level - the same class as `SAGUARO_PF_FUSED` / `SAGUARO_PF_FUSED_KQ`, KL-gated, not bitwise-exact. A re-implementation of the idea in Strata PRs #8795 / #8791 (MIT, credited in NOTICE.md), not a patch that applies. The gfx1201 HIP build and the on-card A/B are the manager's; the super-block addressing and the coverage predicates are checked CPU-only.
- **QFN: the `--batch` slot VRAM reclaim, opt-in (`SAGUARO_BATCH_SLOT_RECLAIM=1`, default off until the card A/B), and the two `--batch` range guards.** A port of Strata PR 8765. The reclaim: the slot sessions that are not kept - the ones a later layer-split stage could not carve, the ones a batch window holds fewer of, the ones a `--batch` that never got two slots - left their cudaMalloc carve stranded (the SessionState does not own its carve; the drop paths destroy the session and not the memory), so the expert cache that opens after could not hold it; with the switch on the carve is freed under the allocating stage's device and one line says what went back (Strata: a 12 GB card at 256K got the 3 GiB back - 2251 experts in VRAM instead of 502, 65 -> 122 tok/s; off, today's bytes byte for byte). The guards, no switch (each fires only where the unguarded shape ends the start or the server, and today nothing that reaches them asks wider, so no output bit moves): the `--batch-mtp` slot drafters load for at most the window's rows (`slot_drafter_rows`; a wider `--spec` ended the start at "batch MTP slot N: mtp: max_t out of range"), and at serve start the requests' own windows (`--spec`, `--mtp-max-t`) are cut to the verifier's rows, said in one line (`fit_solo_windows`; a wider one ended the server on its first, "verify: window size out of range"). The guards' arithmetic is a pure header (`strata/program/batch_groups.hpp`) with the CPU test (`batch_groups_test`); the reclaim's card A/B (tok/s and the expert count, unset against =1) is the manager's.
- **Opt-in CUDA kernel stack limit (`SAGUARO_CUDA_STACK_BYTES`, default unset = the driver's limit).** Strata PR 9092 + #8973's opt-in (Strata is MIT - credited in NOTICE.md), ported as an idea into both engine trees: set to a positive byte count, the engine raises the per-thread stack limit (`cudaDeviceSetLimit(cudaLimitStackSize)`) on every GPU it binds - the primary, the expert-helper and the peer cards - where a kernel whose compiled stack frame is larger than the limit fails its launches with an out-of-resources error. The limit changes no kernel's arithmetic: the output bits are identical with it set or not (0-ULP), and unset it is no call at all, so every engine keeps today's behaviour until the manager's card A/B says otherwise. The stack frames the engines compile to (sm_75, `ptxas -v`) and the safe values are in [SETTINGS.md](docs/SETTINGS.md)'s row: 1024 bytes covers every engine measured (the shared kernel library's `sampler_kernel<2>`), 512 covers saguaro-qfn (432); raising the limit can make the driver reserve more VRAM (Strata measured +190..222 MiB on their cards), so the A/B measures it on the fleet's cards. Read by saguaro-qfn (primary, helper and peer cards), saguaro-glm (each split part and its expert helper) and strata-device; the other root engines keep the driver's limit for now. HIP / SYCL / Metal builds have nothing to set here (the scratch size is fixed at compile time) and say so once if it is set.
- **Fixed: the free RAM that sizes tiers, pools and budgets now respects cgroup limits (a container or a systemd slice with a limit).** Every RAM reading the src/ engines' decisions and the setup's memory question take min(MemAvailable, the room under this process's cgroup limits - v2 `memory.max - memory.current`, the v1 equivalent, the reclaimable page cache counted as free where the reader always did), so a container with an 8 GB limit on a 128 GB host sizes from the room it may use, not the host's figure - the class of 1.3.5's start OOM. One C++ helper (`include/maya/platform/host_ram.hpp`) and one Python helper (`tools/host_mem.py`), each with CPU tests on fake cgroup files; on a host without limits the readings are what they were. The idea is Basalt PR 1670 (MIT, credited in NOTICE.md).
- **DeepSeek: a tensor-parallel group's prompt-chunk all-reduce sums exactly in FP32 when `SAGUARO_DS4_AR_F16=0` - before, it was silently FP16 whatever that setting said - and `SAGUARO_DS4_AR_ZC_BLOCKS` caps the zero-copy all-reduce's grid (opt-in).** A group of three members or more reduced a prompt chunk's rows over the copy engines (`allreduce_dma`), rounding every member's partial to FP16 and summing the FP16 partials even with `SAGUARO_DS4_AR_F16=0`, the setting that asks for the exact sums - it reached the decode's `ar_rs_kernel` only. Now `0` sums the prompt chunk's partials exactly too, in FP32 and in member order (`allreduce_dma_f32`, the same pieces' schedule with the FP32 rows - twice the bytes over PCIe; the chunk's rows and sums are F32-sized already, so no buffer changes; past the zero-copy path's members it falls back to the decode's kernel). The default (unset or on) is bit-identical - the FP16 wire, the same sums; with `0` the prompt chunk's sums change and become more exact, the exactness the setting promised, every member summing the same partials in the same order so their copies of the stream stay equal, and the host-summed path (`SAGUARO_DS4_AR_HOST`) stays FP16 as before. `SAGUARO_DS4_AR_ZC_BLOCKS` (1024 unless set) caps those zero-copy kernels' grid - their threads mostly wait on PCIe loads, so a full grid holds every SM while a few blocks keep the link as busy - the same bits at any value. Ported from Project Maya PR #1609 + #1610 (TheOfficialAmos, MIT), credited in NOTICE.md; verified CPU-only (the HIP-name and Pascal-tier source gates, an sm_75 compile with no new warning), the CUDA/HIP build and the TP3+ card runs are the manager's.
- **Fixed: an oversized activation can no longer poison the K/V cache with inf or NaN.** Every int8/fp16 K/V writer in the engines - engines/qfn, the src/ tree's own int8/fp16 KV and the GLM latent records, hy4 and ling - now holds the value and its int8 group's stored scale inside fp16's finite range and caps the code so `code * scale` cannot round back to inf, and every reader of an int8 KV scale reads a scale already stored as inf or NaN as 0: a huge activation gives a lost group (zeros) instead of a NaN that reaches attention, the residual stream and the head and is saved with the conversation - the class where every later turn restored the poisoned block and failed the same way. Exact for in-range data (the hold and the scale clamp are no-ops there, and the code cap is exactly 127 whenever the stored scale is at most 515.8), so only the groups that used to dequantize to inf/NaN differ; the overflowing-row unit tests (kv_q8_parity, glm_lat8_test) are GPU - compile-checked here, the card run left to the manager. The idea is Basalt PR 1999 (MIT, credited in NOTICE.md).
- **Fixed: a Qwen4 turn that wrote the same tool call twice - once as `<function>` markup the parser cannot read (no `=`), once as the real call - sent the dead block's XML out as the answer's text beside the call, so the client rendered it next to a call it had already made** (upstream: 1 leaking turn in 8 fresh chats, 0 in 6 after their fix). The server's parser now holds such a block instead of sending it: a real call in the same reply drops it (the block is the same call written as markup), a reply that goes on past the block or ends without one still sends it as the answer's text, and the body still goes to the server's log as a malformed call (#613's rule for an announced-but-unparseable call is unchanged). The hold is in the shared output parser (serve/frontend.py) - every model family, streamed and whole giving the same events; the idea is ported from PolyStrata's PR 598 (MIT) and re-implemented here - credited in NOTICE.md.
- **Fixed: on Windows, ending the QFN engine could hang the server and start a second engine beside a zombie.** Three shapes ported from Project Basalt (jesdga95/basalt, MIT; 720f7f35c, c9b7991e5): a pipe a reader thread still blocks on (the engine gone but a helper child holding the write end, or `TerminateProcess` refused with WinError 5 on a child stuck in `ExitProcess`) is never closed under that thread - the stdout pump and the stderr copier are joined, and their streams and the log go only when they have ended; a refused kill is waited for, and an engine still running after it raises the one-line `EngineStuck` (`/models/unload` answers it with a 503 now, not a dropped connection) instead of reporting a clean unload; and a failed start whose engine is still running raises `EngineStuck` instead of spawning another engine onto the card it has not released. Linux behaviour is unchanged (the new branches fire only when a process survives its kill-and-wait or a reader is still blocked). No output bit moves.
- **Fixed: the setup's `--ds4-quant` refused ERNIE-5.5-Flash's quants - `ernie-xs` / `ernie-s` / `ernie-m` stopped at the parser with "invalid choice" (issue #7, the reporter's one-line fix).** The choices listed DeepSeek's own quants and `abliterated` only, though docs/ERNIE55.md, docs/MODELS.md and the setup's own `--model` help name ERNIE's three (and `maya-m` in their place set up DeepSeek's Maya-M, which is not published for it); the choices now take them and the `ernie` alias (the size this PC's memory holds), the option's help names them, and the other `--*-quant` options were checked the same way - every documented value was already in theirs.
- **Fixed: GLM-5.3-Flash's long prompts died at the elastic context budget instead of borrowing from the expert pool (issue #8).** 2x Tesla P40, Maya-S24 / Maya-L at 131072 context with the setup's own config (`--kv-streaming on`, `--expert-cache auto`, the elastic pool on by default): both loaded and passed `--bench`, but every 35-37K-token prompt failed about a minute into reading with "glm elastic: CUDA0 context budget (109 MB) is used up" and no hand-over logged. The per-card budget is a base by design - `min(one part's context-cache capacity, 250 MiB)` with `SAGUARO_GLM_ELASTIC_POOL` on, small here because streaming keeps the latent caches in a 32768-position ring - and the coldest layer tops were to give their slots to the contexts when it ran short (docs/SETTINGS.md); only the up-front reservation (`seq_reserve_all`, after the pipeline drained) asked the pool, while the grow every prompt read and decode step runs (`seq_grow`) refused at the ceiling. Both now ask through one helper (`el_grow_room`, glm_multi.cu): a grow the budget stopped takes exactly the shortfall (`glmfast::el_pool_short`) from the pool the way a reservation does - the hand-over logged as before ("layer N gives M expert slots ... to the contexts") - and the refusal stands only where the pool truly cannot give (its slots at the floor, or none: `SAGUARO_GLM_ELASTIC_POOL=0`). The reporter's workaround (`SAGUARO_GLM_ELASTIC_KV_GB=1.5` + `--vram-reserve-mib 2560`, measured free on 2x P40) raised that base and is no longer needed. The budget rule is a pure helper with a CPU test (`glm_memory_test`); the builds and the card runs are the manager's.
- **A config that still carries old setting names says so at start.** The engines read only `SAGUARO_*` switches since 1.3.2, so a config written before that (a hand config's `DS4_*` keys, say) kept working with every such switch silently OFF. The server now prints ONE loud start line per such config, naming every old key and its new name (`DS4_COPY_DIRECT -> SAGUARO_DS4_COPY_DIRECT`, ...); `tools/migrate_env_names.py <config>` renames them in place (values unchanged, a `.bak` kept, the result verified by parsing). The list of names the engines read is generated from the engine sources (`tools/gen_env_switch_table.py` -> `serve/env_switches.py`).
- **Fixed: on an H100, an Inkling 2 build without sm_90a code died with a trap in the prompt attention.** The wgmma (warpgroup MMA) kernel is an sm_90a feature, and `fa_wgmma` picked it from the card's compute capability alone - a build whose loaded image is plain sm_90 launched that kernel's trap copy on Hopper. No host API tells an sm_90 image from sm_90a (their version fields read the same), so the path now runs only where the build's own code reports the feature by a one-launch probe (the pattern qfn's W4A4 uses); everywhere else - and with `SAGUARO_IK2_WGMMA=0` - the mma.sync kernel runs, the same attention without the warpgroup's MMA, and on the Hopper card that fell back one line says why. The rule is a pure header (`src/ik2/ik2_wgmma.hpp`) with a CPU test (`ik2_wgmma_test`); the H100 run is the manager's.
- **QFN's kernel libraries are named libsaguaro_kq\*.** The K-quant MMQ prompt kernels load from `libsaguaro_kq.so` + `libsaguaro_kq_tab.so` beside the engine (`saguaro_kq*.dll` on Windows; the CMake targets are `saguaro_kq` / `saguaro_kq_tab`): our own build artifacts carry our name now. A rebuild removes an older install's copies from beside the engine so they are never loaded, and a build without the file leaves the K-quant experts on the FP16 prompt path, as before.
- **MiniMax: a growing conversation's K/V takes from the idle conversations' pinned host memory before a request is refused** (Ken's 12-07 context-wins-over-caches rule; QFN's kv-priority design ported to the MiniMax-M3.1 engine). A streamed K/V's host copy, when RAM refuses its pin, takes the bytes back from the idle conversations' pinned host K/V - least recently used first, never the growing conversation's own - under `--parallel` with `SAGUARO_MM3_PAR_STREAM=1` (each conversation its own host rows); those give their whole cache back and read from token 0, or their saved file, when they come back, and the grow retries once with what they hand back. The expert RAM tier and the index cache's host tier are each one pinned region with no granular give-back, and the setup sizes them so they do not starve the K/V; the refusals that remain carry the numbers. No new switch - it rides `SAGUARO_MM3_KV_HOST_ELASTIC` (on by default) and does nothing until a pin is refused, so every other path is exactly as it was.
- **QFN: a turn save no longer hashes what its file already holds.** The session log's turn save hashed every chunk it captured to find out whether the file already held it - and a conversation resumed from a checkpoint behind its last save recaptures the cells between the resume point and the last save with the bytes the file holds (the same tokens read again, deterministically to the same bytes; the engine reports them rewritten, so the keep mask stops at the resume point), re-hashing them every turn: on mangonel's 12-10 production run a 287K-token conversation's turn save hashed 561 MiB to write 282 MiB (329 saves hashed 132 GB in 100 minutes; the hasher was 22.5% of the engine's CPU). Now a chunk the file already holds at the same key and chunk length is compared against the file's own bytes instead of hashed - equal, it keeps the file's hash and stays where it is (the writer thread reads them; on a warm cache that is cheaper than hashing, on a cold one it can be slower); different or absent, it is hashed as before - so a save hashes only what is new or different. The fixture conversation (`session_log_hash_test`, CPU only) times the shapes: a re-read turn 236 -> 44 MiB hashed (5.4x, written unchanged), an unchanged turn 32 -> 0 (only its commit written); the append and whole-save shapes are unchanged. Exact by construction (the bytes decide, not a hash match), the session-file format unchanged (old files read as before, the reader untouched), and the turn-save line now carries the compared figure. The engine build and the on-card run are the release manager's.

- **Qwen4: a chat left alone decodes at full speed whatever came before it.** After a neighbour ended, a chat stayed on the slower
  several-chats path (RX 9070 XT: 62-65 % of its lone speed, 4 x T4: 90-94 %); now 97.5-100.5 % and 99.7-101.6 %. One card and several
  cards share one decode loop, and prompts are read and saved chats restored straight into the slot that answers.
- **Two chats at once are faster:** RX 9070 XT 114 to 135-139 tok/s in all, 4 x T4 123 to 153 tok/s. Running chats are slowed less by
  a long prompt on the T4s (30 to 35-41 tok/s each beside a 29K read); that prompt's first token comes about 1 s later (11.9 to 12.9 s).
- **Idle chats give their VRAM back to the experts** where experts are missing, and slots use free VRAM before they take any.
- **Fixed: a long saved chat that came back while another one was answering could crash the engine** (rc2 to rc4).
- **A request without memory for its slot waits for room** instead of failing when others run.
- **Fixed:** whole-device waits that could hang the engine beside running windows; host buffers that grew with every longer prompt.

#### Since 1.3.5 (rc1, 2026-12-10)

- **Fixed: the host RAM plan no longer prints an over-committed line for a PLE table locked in RAM (`--ple-io auto` or `ram`, mlock OK).** 1.3.5-rc2 made FileExpertSource's host-RAM plan count the PLE table's own bytes as a want when the table is in RAM (ram mode carries no row cache - the table IS the PLE consumer's RAM), so the sum of PLE-in-RAM + the expert tier + the room stays under the machine's RAM. But a LOCKED table's pages are unevictable, so the free-RAM reading taken at pin time already excludes them: counting them again double-counts, and on a ~23-30 GiB-available box with a named `--resident-budget-gib` and mlock OK the plan computed an overage of up to the table's bytes and printed "cut the PLE row cache: 10.73 -> X GiB" on a machine that has room and cuts nothing (the PLE cut is display-only - the tier's executed cut cannot fire there). The table's bytes are now counted only when the table is NOT locked - an unlocked Mmap table's file-backed pages are reclaimable, so the reading still counts them and the plan must subtract them (rc2's shape, unchanged); a locked table keeps the row cache's want, as Direct does. `ple_auto_test` (CPU only) pins both shapes: the locked table's plan fits ("all as asked"), the unlocked rc2 shape's figures stand.

- **The HIP build takes gfx90a** (upstream #1449): AMD Instinct MI200 / MI210 (CDNA2) is a registered wave64 target -
  it runs through the same logical-32-lane half-wavefront mapping as the MI100. Upstream validated it on one MI210;
  no such card is in this fleet (ours is the gfx1201 RX 9070 XT), and the card check is owed.
- **Setup and the Monitor survive a GPU whose `product_name` is not UTF-8** (upstream #1449): the read falls back to
  the arch's "AMD Radeon" name instead of failing on the decode error.
- **One line for the opt-ins, all off by default:** the GLM CPU lane's 1-socket 1-to-1 core pinning
  `SAGUARO_GLM_CPU_PIN_1S` and the `SAGUARO_GLM_X3_OVERSUB` column-split oversubscription (upstream #1446), and the
  DeepSeek decode-window one-launch fusions `SAGUARO_DS4_HC_MSN` (upstream #1461), `DS4_ROUTE_WARP`,
  `SAGUARO_DS4_X_EARLY`, `DS4_PUB_FOLD` and `SAGUARO_DS4_KV_ONE`, `SAGUARO_DS4_FIN_FOLD` (upstream #1462, #1463) -
  upstream claims the same bits, picks and bytes with them on; the RX 9070 XT A/B of every one is owed, and with
  them off nothing changes.
- **DeepSeek: a tuned dense Q6_K mat-vec, off until the card test:** a GGUF that keeps its attention and shared
  experts in Q6_K sent those GEMVs through the generic low-bit GEMV, whose per-sub-block window loads and address
  setups bind a T4 on this type. `SAGUARO_DS4_Q6K_MMV=1` (`DS4_Q6K_MMV`) takes a dedicated kernel that keeps the
  generic one's lane walk, dots and sums to the bit (`ds4_q6k_mmv_test`, no GPU) but sets each lane's window
  addresses, shift and scales once a row - they never change for a lane of this type. `ds4_q6k_mmv_bench` times it,
  `tools/ds4/requant_q6k.py` writes the Q6_K dense itself (from a pack's Q8_0 / BF16 weights, optionally with an
  imatrix); T4, P40 and the AMD builds are the manager's.
- **GLM: the idle link carries the conversation's experts (`SAGUARO_GLM_IDLE_PREFETCH`, off):** the per-conversation
  shadow/alloc preload (`CONV_PREFETCH`) moves experts at token boundaries, beside a prompt read and at its start - but
  between turns no boundary fires at all, the link sits idle for seconds, and a resumed conversation pays its misses
  again on the read's critical path. With the switch on, a card whose route ring has been quiet (its compute saturates
  it, or nothing runs) streams the target's RAM-resident experts into FREE VRAM slots itself - never a victim, no table
  edit (the copy goes live at the next boundary's landing step, unchanged), never beside a prompt read, from the card's
  one link bucket shared with the boundary preload. Answers change nothing by construction - a hand moves bytes
  earlier, never chooses which expert computes a token; the rules are CPU-tested (`tests/glm_live_pf_test.cpp`); the
  engine says the switch at start and counts passes, copies and MiB in `glm idle prefetch:` lines and the existing
  `glm conv: ... preload` report.
- **Batched int8 mat-vec rows for the Tesla P40 (`SAGUARO_SM61_Q8IL`, off by default on sm_61 in 1.3.6):** the P40's
  QFN decodes are compute-bound (no tensor cores), so a second chat doubled the Q8_0 mat-vec arithmetic - each row of
  a verify window (the decoding chats + MTP draft rows) ran its own pass over the same weights. Q8_0 joins the
  interleaved multi-row (IL) family: `IlQ8_0` loads each weight block once and `__dp4a`s it against every interleaved
  column, 2..8 rows, bitwise the per-row kernel's outputs (`q8il_rows_test` pins the walk and the dot on the CPU,
  `mmvq_il_parity`'s Q8_0 cases the whole call on a card; every rows-a-warp cell is speed alone and the sm_61 tables'
  Q8_0 cells are design defaults until the P40 measures them). **It ships off on sm_61 for 1.3.6** (the
  p40-nonfinite-136 blocker): on by default it made the P40's logits non-finite at every position - a prompt window at
  0, a decode at 29 - while 1.3.5, with no Q8_0 IL path, is fine, and the manager's bisect isolated it (`=0` -> greedy
  output bitwise 1.3.5's). The arithmetic is the per-row kernel's own and a bounded int32 dot plus two fp16 scales
  cannot yield a non-finite, so the cause is this card's execution of the batched kernel (the only sm_61 build path is
  CUDA 12.0, unreproducible on this cardless box); `=1` opts it back in for on-card investigation and retune, unset or
  `=0` keeps Q8_0 on native_mmvq's per-row kernels, byte-identical to 1.3.5. No other card has Q8_0 rows. The engine
  says `saguaro q8 rows sm61:` on the first take and every 8192 takes.
- **The P40 can take the experts' prompt products on int8 dp4a tiles:** `SAGUARO_MMQ_DP4A=1` on a compute-6.x
  card replaces the FP16-dequant expert read (`engines/qfn/src/kernels/cuda/dp4a_mmq.cu`) - the activations
  quantized to q8_1 per token tile, the weights kept in their GGUF blocks, the products accumulated in int32 with
  `__dp4a` and FP32 per-group scales - because the P40's prompt read is compute-bound on the FP16 dequant path
  (ref/SURVEY-single-card-20261203.md) and int8 `__dp4a` is the fast instruction Pascal has. Other rounding, it
  changes the answers: off by default, other cards ignore it, `tools/qfn/kl.py` judges it on the card; the
  arithmetic is pinned CPU-side by the engine's `dp4a_tile_parity` test.
- **The CPU lane's levers, measured before they are moved (S3):** `ref/SURVEY-single-card-20261203.md` found the RX
   9070 XT's decode CPU-lane-bound for QFN and GLM (all eight cores busy computing the experts VRAM has no room
   for: GLM 78 a token, 19.5 of 49 ms). `docs/S3-9070-CPU-LANE.md` prices the four levers on those numbers, and
   every lever now ships as an INFO counter and an opt-in switch so a card test can A/B it (all default off, all
   with CPU tests). QFN: `SAGUARO_QFN_RESIDENCY=1` says at the load what every region kept out of the expert
   cache costs in expert slots and what a freed GiB buys; the `PcieModel` behind `SAGUARO_PCIE_BALANCE` prints
   its fitted pool/GPU costs every 128th balanced window (`saguaro verify: pcie balance:` - it says whether the
   split follows the fits yet on this box); `SAGUARO_QFN_COLD_QUANT=<fraction>` plans (not applies: the kernels
   for a second quant are card work) the profile's coldest residents at a smaller quant, KL-bounded; and the
   bench's stats gain a `multi-token rows:` line counting the verify windows' 2+-token CPU jobs and the blob
   reads they saved. GLM: the pool's residency is now priced in experts beside the pool line (`residency: N of M
   experts resident ... each 1 GiB freed buys S slots a layer`); `SAGUARO_GLM_LANE_INFO=1` reports every 2,000
   lane experts what the CPU/PCIe split DOES - realized cost against the plan, with an over/under note;
   `SAGUARO_GLM_COLD_QUANT=<fraction>` is the pool's cold-quant plan, ranked by the profile's heat, reported for
   the same reason; and `SAGUARO_GLM_MTP_LANE=1` lets the draft layer take the lane while the new `glm win:` run
   line counts the merged window rows and the draft layer's share. New CPU tests: `residency_report_test`,
   `pcie_model_test`, `cold_quant_plan_test`, `multi_rows_test` (qfn), `glm_residency_report_test`,
    `glm_lane_report_test`, `glm_cold_quant_plan_test`, `glm_win_merge_test`.
- **DeepSeek: elastic K/V reaches a tensor-parallel group (`--tp`), so an eligible two-card config no longer
  carves every conversation's whole context at load:** the setup writes `--tp 2` on every multi-GPU box, and until
  now that turned elastic K/V off - a 1M config paid for 1M per conversation whether it was used or not. The expert
  tail's take (`DS4_ELASTIC_CONV`, on by default) now extends to a group giving its tail as one: every member gives
  the same granule count of its tail to the pool at once, the group's head drives the take and the give-back, and
  the loan guard sees the whole group, so a conversation's caches grow with it and a context not in use costs
  nothing. A group qualifies when its members split evenly and its layers are GGUF MXFP4 with one class
  (`src/ds4/ds4_elastic_group.hpp`, checked on the CPU by `tests/ds4_elastic_group_test.cpp`); an uneven or EXL3
  group's caches stand whole as before, and one GPU is untouched. A taken tensor-parallel expert computes from the
  file - its bytes are split across its members' tails, and the RAM tier would hold one member's part alone. The
  `--tp 2` card runs - the 262144-vs-1048576 load, a 2-chat run, a 60K read, decode tok/s against `--tp` without
  the pool - are with the manager; it ships only if decode and read are within noise.
- **`--bench` no longer refuses a run because another process idles on the card (issue #4).** On a shared box an image server holding 148 MiB on GPU 0 stopped the speed test; a holder under 1 GiB on a card under 5% busy is now noted in `saguaro-bench.txt` and gone past. `--bench-anyway` (or `SAGUARO_BENCH_ANYWAY=1`) runs on whatever the machine holds - the check's findings are said and reported instead of refusing, with no waiting.
- **GLM: a growing conversation's K/V takes from the evictable caches before a request is refused** (Ken's 12-07 context-wins-over-caches rule; QFN's kv-priority design ported to the GLM engine). The latent cache's granule pin, when RAM refuses it, asks the expert RAM tier's pinned pieces (`SAGUARO_GLM_GIVE_BACK=1`'s, or Windows' own 1 GB pieces), the parked conversations' RAM (`SAGUARO_GLM_SLOT_RAM_GB`'s) and the conversation checkpoints, down to their floors, and retries the pin once; the refusals that remain carry the numbers. No new switch - the relief does nothing until a pin is refused, so every other path is exactly as it was.

- **Fixed: `--update` died on the server's own sidecar on any install whose server saved a conversation label** (`saguaro-<model>.conv-sessions.json`, kept beside the run config since 1.3.5: "[!] ...conv-sessions.json: the update hit a bug (KeyError: 'exe')", the config counted as not current, exit 1 - on every later update). The update's config scan took the sidecar for a config: the one listing function (`tools/config_names.py`'s `list_configs`, behind the update's scan and `--configs-dir`, the re-setup, the Models page and the release gate's config pick) now leaves the files kept beside a config out - by name (the conversation-labels, dashboard-settings and Turbo sidecars, `--bench`'s result) and by content (a json carrying neither the engine nor its arguments is no config, whatever its name) - and the card-test scripts that pick the newest config filter the same names.
- **Fixed: on a small desktop card (12 GB or less) the setup's `--vram-reserve-mib` left the expert pool nothing and serve exited.** The display rule wrote 3072 MiB whatever the card's size: on an RTX 3070 8 GB with the desktop on it (5 GiB already in use) the engine saw ~3 GiB free, the reserve took it all, `--expert-cache auto` gave 0 slots and serve's verify - which needs the profile-filled VRAM expert tier - exited 1. The setup now writes 1536 MiB where every card is 12 GB or less (the 3070 ran with 1350 and ~650 MB free; 300 left it 3-50 MB) - the hosts it was measured on (16 GB and up: T4, RX 9070 XT, P40) keep their written values - and the engine's auto sizing, when a reserve leaves the tier no slot at all (a given one included), shrinks the reserve to what leaves the working cache, said in one line naming `--vram-reserve-mib` and the number that fits; the cache's size changes no output bit, so no answer moves.
- **QFN: every conversation decodes in a batch slot, at full speed when it is alone.** The server no longer runs a lone conversation in the engine's main context and moves it to a slot when a second one arrives, so one that started beside others, or outlives them, decodes as fast as one that was always alone. One rule (`window_plan.hpp`) gives every window its rows from how many conversations decode, the rows free, the context left and each slot's own drafts and text: alone, a conversation verifies the drafts that clear `--spec-min-p` or a copy of earlier text; beside others the rows are shared out; above `SAGUARO_PIPED_MTP_MAX` conversations none drafts. `SAGUARO_PARALLEL_SOLO` and `SAGUARO_SOLO_IN_PLACE` are gone. One GPU runs the same window pump as a layer split, with one group: the serial batch window is gone, two conversations on one card draft, and a short next turn is read inside its slot (`SAGUARO_FAST_LANE`).
- **Mac: a chat that runs alone with `--parallel` 2 or more drafts again.** A Mac's batch slots draft nothing (`INFO slot_drafts=0`), so there the server answers a lone request in the main context, moves it to a slot when another one comes, and back when it is left alone. Engines whose slots draft are sent the same commands as before.
- **QFN: a copy of earlier text is no longer priced out by one slow window.** A draft size is measured three times before its cost decides.
- **QFN: on a multi-socket PC the engine's thread can be bound to the NUMA node of the card it drives (`SAGUARO_NUMA_CARD=1`, default off).** The card's PCIe root hangs off one node; the engine's driving/launching thread - and the threads it starts (the arena's loaders, the warm-ups, the driver's callbacks), which inherit its mask - then read and stage beside that node's memory instead of across the socket. Opt-in until the card A/B: the decision is a pure header (`strata/platform/gpu_numa.hpp`, a port of PolyStrata PR 607, MIT) with a CPU test (`gpu_numa_test`, its live section pinning and reading a thread back on a two-node box); cards across nodes, an unknown node, a node the cpuset will not allocate on, or a process an external taskset already holds to one node all refuse the bind (a no-op), and one line says the bind or why not. The CPU pool's workers keep their own pins (`SAGUARO_NUMA_POOL`/`SAGUARO_NUMA_SPLIT` unchanged); thread placement only, so the same tokens. Upstream's measurement (dual-socket Xeon 8473C, 4x RTX PRO 6000): decode +10.9% (Qwen4-35B-A3B UD-Q4_K_XL) and +27.3% (Inkling-2-Mini UD-Q3_K_XS), prefill +18.7%.

- **Fixed: GLM's RAM tier on a single-node AMD Linux host pins through the registered path (mmap, fault-in, `cudaHostRegister`) instead of the driver's pinned allocator.** Under HIP the allocator is hipHostMalloc, whose pages count against TTM's page limit (half the RAM by default), past which the kernel swaps them out - measured on the 91 GB RX 9070 XT box: a 69 GB pool swapping at 100-400 MB/s (which is why the MM3 engine has defaulted to the registered path on AMD Linux; registered memory stays out of that accounting). GLM's registered path was gated to hosts of two or more NUMA nodes, so a single-node AMD machine pinned its whole tier - MemAvailable less the headroom, ~84 GB of the 96 - through the allocator, past TTM's limit with no swap room on a nearly full disk. On HIP a second gate had kept even 2+ node AMD hosts on the allocator: the driver's `CanUseHostPointerForRegisteredMem` check, which ROCm answers unsupported. The HIP build now skips it - the registration itself is the test, and where the driver refuses the tier falls back to the allocator as before - so AMD Linux registers the tier on one node or more. NVIDIA builds are byte-identical; `SAGUARO_GLM_NUMA=0` still refuses.
- **GLM's start narrates its quietest stretches: backing the expert pool and pinning the RAM tier print a line every 20 s (`SAGUARO_GLM_START_HEARTBEAT_S`, default 20, 0 = off) while they run - what, its size and how long.** A 12-09 GLM start on mortar left no log at all between the expert profile's line and the end of its 1200 s wait; the warm-up already reports every 10%. On a normal start the phases finish first and the lines stay silent.
- **Fixed: a failed engine compile during `--update` left NO engine (the 1.3.5 rc4 Mac-gate blocker).** The update kept the engine from before as a copy beside it (`.update-prev`) - INSIDE the build folder the build itself can remove: a linker deletes its target before writing it, and `fresh_qfn_build` drops a whole folder whose cache still names the old `STRATA_*` options - so the rc3 Mac gate's failed qfn link took `build-metal/qfn/saguaro-qfn` with it and the rollback's restore found nothing to put back (`[Errno 2]`); the server then refused to start. The copies now go to the build folder's OWN root (`update-prev-backup`, a subfolder no build step removes), together with the libraries the engine loads from beside itself (QFN's K-quant MMQ's under BOTH naming generations - `libstrata_kq*` before the kq-lib-rename and `libsaguaro_kq*` after, the engine from before being pre- or post-rename - and the Intel oneMKL shim) and the picture reader, and a failed build puts the engine from before AND its set back at the config's path; the "the engine from before is back in place" line is now true - the run says it only when the engine IS back, and names it when it could not be put back. Every platform (CUDA `build/`, HIP `build-hip/`, Metal `build-metal/`) and every user: the same path. `tools/test_update_cli.py` fakes the build that deletes its folder and leaves a partial output: the engine and its library set come back byte-identical.
- **Fixed: `--check` did not mention LLVM / clang-cl for Qwen4.** The `--check` flow's family dict was missing QWEN4 (and LING, MM3 for completeness), so `--check --model Qwen4` resolved to "glm" and did not print the clang-cl line. Now it resolves to "qwen4" and the check fires.

### Saguaro 1.3.5 (2026-12-09)

- **Fixed: on RTX 3070 (sm_86) Windows builds the Qwen4 and Flash-Next engines died with "unspecified launch failure" before the first token** (every chat with a prompt longer than a few tokens; `SAGUARO_QSA_WARP=1`, the pre-sm_80 warp kernels, was the workaround). An arch mismatch, not the math: the top-level build handed the `engines/qfn` sub-build a hardcoded sm_75 arch list for every list naming a 75-or-newer card, so the sm_86 card ran the compute_75 code its driver JIT-compiles from that PTX - and the copy of the sm_80-gated tensor-core kernels in that PTX is a trap (their `__CUDA_ARCH__ >= 800` bodies are the only real code; the crashing one was the QSA indexer's TF32 block scorer, `qsa_block_scores_tc`). The engine now builds for the 75+ archs of the build's own list (the card's own sm_86), and - so a stale image can never reach them again - the host picks those tensor-core kernels (the QSA block scorer, the opt-in INT8 prompt attention, the GR upmix) only when the image the driver loaded was itself built for sm_80+ (`cudaFuncGetAttributes`' PTX and binary version, once per device), else keeping the pre-sm_80 kernel and saying why in one line. The rule is a pure header (`strata/core/image_arch.hpp`) with a CPU test (`image_arch_test`); the builds and the card run are the manager's.
- **Fixed: on Windows the setup's engine probe ran without the CUDA folder the engine's DLLs need, and blamed the model file.** The tester's `saguaro-qfn --print-path` probe exited 3221225781 (0xC0000135, a DLL not found - CUDA 12.8.1 installed in the same session, the console's PATH without `CUDA\v12.8\bin`) and the setup said "printed no JSON line ... tell us the file's dims", the wrong direction: the generated config's `lib_dirs` already named that folder and the probe ignored it. The probe and the report's `--version` now run with the build's / the config's `lib_dirs` first on PATH - the server's start rule (its `child_env` puts them there) in one helper, `engine_env` - and the NTSTATUS exits an engine dies with before it prints are decoded into what to do: 0xC0000135 (a DLL not found, naming the folders searched), 0xC0000139 (entry point not found), 0xC0000005 (access violation), 0xC0000409 (fast-fail). Linux: the same helper puts the `lib_dirs` on `LD_LIBRARY_PATH` for those two starts, as the server's start does.
- **Fixed: on a Mac, `--ple-io auto` could lock the PLE table in RAM and then be killed.** The Metal decode window's expert arena (or the mapped pack) is allocated after the choice and was counted as 0, so a start with more free RAM chose `ram` and the arena then pushed the Mac out of memory (rc4 gate: chosen on 16.9 GiB, killed). The choice now counts it, from the same figure the stream plan uses, and the stream plan sizes a mapped table by its real row bytes (was a 192-byte guess: 30.7 GB planned for a 10.7 GB table). Mac only.
- **Fixed: the Mac's Qwen4 engine did not link in rc3.** The elastic K/V window's shrink calls a CUDA/HIP kernel (`kv_stream_release`) that Metal never reaches (K/V streaming stops earlier there); Metal now has the stub that says so by name if it ever is. Mac only.
- **Qwen4: the elastic-idle park no longer stops the batch (1.3.4 regression).** `SAGUARO_ELASTIC_IDLE_FAST_S` defaults to 0 again (1.3.4's 2 s evicted idle agent slots in their tool-call gaps - a 4x T4 test host on Dec 7: 417 parks, 355 of them 3 s or more, and every park wrote the conversation straight from the GPU to disk on the batch loop, up to 37.5 s with every slot stopped), and the elastic-idle save itself no longer blocks: the slot's conversation is captured to host memory and handed to the session folder's background writer, the VRAM goes back once the copy is done, and a slot the host has no room for is KEPT rather than evicted with a direct-to-disk write.
- **The Monitor's Conversations rows are labelled by the client, not by the first message, and one client session folds into one row** (Ken 12-07). A client-given conversation title wins (opencode's `metadata.title`, never the app name in `X-Title`); else a conversation whose client session id was seen before keeps that session's label across opencode's compactions - the "What did we do so far?" continuation and the "Here is the conversation so far" summary request carry the parent's label, the summary marked `(compaction)`; else today's first-user-message label. The labels and session ids live in a sidecar beside the config (`<config>.conv-sessions.json`) and survive restarts; no new network calls, no model calls. On the Monitor a session's rows fold into ONE row - its CURRENT engine conversation (state, context, cache, tok/s), the turn count continuing across compactions, and a `compacted N x` mark (the time since the last one and the context size it compacted at, so over-compaction stands out) - and expanding the row lists the session's earlier engine conversations (the compaction summary request included) with their context and where their cache still sits (VRAM / RAM). Rows without a session id are unchanged. `/metrics` carries the grouping (`live.conversation_sessions`) so other tools can group too. With `SAGUARO_LOG_CLIENT_META=1` a NEW conversation logs once what the client sent beside its prompt (the session headers, the User-Agent, `prompt_cache_key` / `user` / `metadata.*`) - never per request, never the prompt's text.
- **Windows: Qwen4-35B-A3B, Qwen3.8-Flash-Next and Hy4-Flash can be set up on Windows (source build).** `START-SAGUARO.bat` builds their engines with MSVC (NVIDIA) or AMD's HIP SDK; the setup says they are written for Windows and not yet built or run on a Windows PC until the first runs pass. QFN's conversation memory grows with the conversation on Windows too, and reads Windows' memory pressure.
- **Windows: Qwen4/QFN builds from source - MSVC + CUDA, C++ through clang-cl (LLVM).** The first real Windows build works (a Windows 11 VM on the RX 9070 XT test host: MSVC 14.44 hosts nvcc for CUDA 13.5, clang-cl 23 compiles the engine's C++); the source rides with it - GCC-only builtins made portable, run-time-sized arrays as `std::vector`, `moe_mmq_tab`'s signature `static_assert`s skipped under MSVC, `NOMINMAX` for every target, each kernel file's `/arch:`-level feature flags for clang-cl (plus VPOPCNTDQ / BMI2 on the AVX-512 set), and the session-log turn-save entry points' Windows stubs. Linux identical.
- **Qwen4-35B-A3B uses the MTP draft layer Unsloth updated on Dec 7.** Unsloth re-uploaded the GGUFs with the updated MTP block built into every quant's shard 1 (the same sizes, new bytes in the MTP block only); new setups download it (the catalog pins the re-upload), and `--update` grafts it into existing installs: only the changed bytes (0.5-1.7 GB of a 10-40 GB shard) are downloaded, the file on disk is checked to be the previous release and the patched one to be the current release (sha256, both), the block is patched in place and read back (a port of Unsloth's own `MTP/graft_mtp.py`, Apache-2.0, credited in NOTICE.md). Saved conversations survive the graft - it touches nothing the engine fingerprints; the one quant whose MTP is a separate file (Q8_0) has that file re-downloaded whole, and the update says its saved conversations are dropped. The RX 9070 XT test host (same engine, only `--mtp` changed, interleaved): median decode 105.0 -> 113.0 / 109.6 tokens/s.
- **QFN: a batch slot left alone decodes at solo speed in place (`SAGUARO_SOLO_IN_PLACE`, default off).** The window of the only active conversation verifies a solo-style chain in place - its token plus the proposals its own MTP drafter kept last round (`--spec-min-p` gated at draft time), committed by accepted prefix - and a second conversation arriving drops it back to the ordinary batch windows in place (per-window bookkeeping, no copy either way); the greedy tokens are identical to the solo path's, and with the flag off every shape, rule and statistic is today's. The two rules are pure (`solo_in_place.hpp`) with a 24-check CPU test.
- **QFN: the resident K/V can be the elastic pool's lowest-priority borrower (`SAGUARO_KV_ELASTIC_VRAM`, default off).** The settle computes the K/V's borrow and says it in a rate-limited log line; the policy is a pure header (`kv_elastic_vram.hpp`) with a 34-check unit test, and it is verified off: the switch needs the env set nonzero and with it off nothing changes.
- **QFN: the resident K/V window grows into free VRAM and gives it back (`SAGUARO_KV_RESIDENT_ELASTIC`, default off; needs `--kv-resident N` with N > 0, serve mode and a card that does VMM - one line says why when it falls back).** On the quiet settle above the giveway band top the window grows a step (`SAGUARO_KV_RESIDENT_ELASTIC_STEP` cells) into the free VRAM, and gives it back when the card is taken or the cache is short - the window is the first to give and the last to take - evicting the coldest tail first (the host copy is the authority: a dropped cell is a miss later, never a write-back). The grow/shrink bookkeeping is a pure helper (`kv_resident_elastic.hpp`) with a 55-check CPU test; off, the window is carved as today, byte for byte.
- **QFN: the suffix drafter re-locks onto the unchanged text past an edit (`SAGUARO_BURST_EDIT`, default 0).** The lookup cursor re-locks forward (+16 within 512 tokens) onto the unchanged text, and a streak of copy rounds arms a full lookup window with no MTP in between (the burst-edit port's step A). The verify pass is exact, so the answer is the same on and off - the switch only reorders which window drafts - and the identity is unit-tested off-card, including a simulation committing the same tokens over edit-shaped, copy and novel corpora.
- **Windows: `--update` replaces a running engine.** A running engine `.exe` cannot be replaced in place there, though it can be renamed, so the update moves the one from before aside (`<exe>.update-running`), builds the new engine at the config's path, and the running process keeps its file until the supervisor restarts it; a rename even refused fails only that config ("stop the server that runs it"), the rollbacks never replace over a running file, and a leftover aside from an interrupted update is cleared when nothing holds it. Linux never moves anything.
- **Windows: Ling-3.2-air can be set up on AMD PCs too (source build).** The setup offers it on the same card rules as Linux, with the same "written for Windows, not yet built or run on a Windows PC" warning; the engine keeps its whole-carve K/V caches there (the GPU-VMM growth has no Windows HIP API) and says so at the load. Linux identical.
- **Models page: a Mac's GLM config is no longer "missing", and a Mac's card says Metal.** `maya-metal` runs `--gguf` (no `--glm-pack`/`--pack`), so the missing-check took the pack path and refused a complete GLM-5.3-Flash config; the Metal GLM case now checks the exe and its `--gguf` file as the other cases do, and the card lists the model folder and size. The about line named every non-HIP backend CUDA; a Mac's card now says Metal.
- **Monitor: the Speculation tile shows the drafts' running totals.** The tile prefers the engine's drafts-kept running totals (the STAT now carries them), its label fits ("Kept · MTP") and the story is in the tooltip - which says what the idle figure can be, the last answer's or the engine's totals when it offered none; a batch slot's answer done logs one completion line per answer with its drafts.
- **Qwen4 and Flash-Next: the n-gram table is kept in RAM when it fits (`--ple-io auto`, the new default).** The engine measures at start: the PLE table - 11.5 GB for Qwen4's UD ladder, 28.8 GB for Flash-Next - is locked in RAM (mlock) when the RAM the install may use holds it beside the expert tier and the pinned K/V, so no SSD read ever sits on the prompt or token path; else the table stays read-direct with a row cache sized from the spare RAM (the fixed 1,048,576 rows ignored the machine: `auto` takes an eighth of the room, within [65536, 64 Mi] rows). One line says the choice and why; the setup writes no flag, so a setup again keeps the choice, and a hand-set `--ple-io` or `--ple-row-cache` is kept (`auto` never resizes the latter). The same tokens in every mode: where the rows are read from, not what they are. `ple_auto_test` (CPU only) drives the rule; the on-card run is left to the release manager.
- **Fixed: `--ple-io auto` OOM-killed Qwen4 at start on a small-RAM PC whose config leaves the expert RAM tier on auto (the 1.3.5 release blocker).** The decision counted the expert tier as 0 GiB when no `--resident-budget-gib` was written - but the tier is sized after the decision (FileExpertSource's what-fits path: the RAM available there less the headroom), and it took the RAM the PLE table already holds (the table's pages, unlocked when its lock failed, are reclaimable, so the free-RAM reading still counted them): the rc1 gate's 31 GB Tesla P40 host chose `ram` for the 10.73 GiB table on 19.96 GiB available, loaded it, the tier pinned over it, and 9 s later the kernel OOM-killed the engine (1.3.4's gate passed on the same box - no table in RAM then; the tier named at 8 GiB chose `direct` and ran fine). Now one plan covers both: the decision counts the tier's auto size - the same clamp the tier's sizing calls - so K/V comes first, then the caches, and a PLE table in RAM is a cache that never pushes the process over the machine's RAM; and a table that could not be locked and leaves the process under the plan's margin is downgraded to `direct` (the same rows, read from the SSD with the rule's row cache). The decision line carries the tier's size. rc2 on the same box was killed again the same way - the STOCK beta config carries no `--resident-*` flag at all, so the resident mode was off and the tier counted 0: the engine's expert RAM there is the ARENA, every expert in one anonymous, driver-registered load claimed after the decision (the server's own start line said it: "loading the experts into RAM (about 25 GB)"), and the 10.73 GiB table chose `ram` on 15.29 GiB of room over it. One function (`expert_tier_want`, expert_source.hpp) now gives the host RAM the engine's expert RAM takes for EVERY config shape - the named budget, the auto tier's what-fits clamp, or the stock config's arena (the layout's bytes plus one blob of slack, the figure the arena's own RAM check uses) - and the decision counts it, so the line's "less the X GiB expert tier" is the real number; FileExpertSource's host-RAM plan counts the PLE table's own bytes when the table is in RAM (ram mode carries no row cache - the table IS the PLE consumer's RAM), so the sum of PLE-in-RAM + the tier + the room stays under the machine's available RAM, cutting from the bottom of the order: context first, the caches give way; and the mlock-failure downgrade's gate is now the tier + K/V + the margin the table must leave beside it, not the margin alone (the rc2 box's table left ~19 GiB "available" - its pages are the shard's file-backed ones, which the reading still counts - over the old 4 GiB gate, and the arena then took what was left, anon-rss 21.99 GB). `ple_auto_test` (CPU only) pins both rounds: a fake 31.25 GiB / 20 GiB-available host with the stock knobs chooses `direct` with the arena's size in the line (a tier small enough keeps `ram`), a 251 GiB host still chooses `ram`, and the sum PLE-in-RAM + tier + K/V + margin stays under available; the release gate's served smoke on the Tesla P40 host and the 4x T4 / RX 9070 XT smokes are left to the release manager.
- **QFN: the session folder's I/O gives way to decode's.** The folder's writer, preloader and reader pool ran at the thread's own I/O priority, so a 2-3 GB session save or a 5 GB conversation pre-read on the same NVMe could hold a decoding slot's PLE row reads in D behind it (the 12-07 gdb captures' finding: slots waiting on `__iomap_dio_rw` while the folder moved gigabytes). They now run at idle block-I/O priority (`SAGUARO_SESSION_IO_PRIO`, default `idle`; `be` the lowest best-effort; `normal` the old behaviour - the card script's A/B arm), and the PLE reader's own reads keep theirs: the session I/O gives way, decode does not. One start line says it. The same tokens; the before/after max all-slot gap measurement is run on the release manager's card.
- **Fixed: the RAM-pressure ladder entered on a single swapped-in page.** The 12-07 11:56:24 incident: one pswpin page on a box with 146 GB available climbed the ladder and stage 3 halved the PLE row cache - decode's reads went to the drive for nothing. Swap-in now counts as pressure only as a rate: 256+ pages per 1 Hz sample (`host_pressure.hpp`'s `kSwapinBarPages`); a lone page is the box breathing. PSI's and MemAvailable's bars are unchanged, and the stage-change line never cites the noise that did not cause it. `host_pressure_test` (CPU only): the boundary the incident turned on.
- **Windows: Inkling 2 Mini can be set up too (source build).** The setup offers it there on the same card rules as Linux (an NVIDIA V100 / Tesla T4 and newer of 8 GB or more, or one AMD RDNA 3 / 4 GPU of 12 GB or more), with the same "written for Windows, not yet built or run on a Windows PC" warning; the build's Windows gate is lifted and the engine's path carries its `.exe` there as every other engine's. Linux identical.
- **Fixed: a batch slot's rewrite of an already-saved conversation is skipped.** An eviction, a slot overwrite or a park-to-disk write no longer rewrites a conversation whose newest saved copy already holds exactly the slot's current state - the same ids, the same steering mode, nothing more (the 17.8 s all-slot stall of 12-07 was a 1.48 GB rewrite of a conversation already on disk at the same length; 419 of 423 elastic-idle saves were of those). One stderr line per skip says why. A saved conversation is never stranded (a held track's file is protected from eviction), the exit save is untouched, and without `--session-dir` nothing changes.
- **Qwen4 and Flash-Next: one startup line names the first chunk's SSD gather wait on a healthy drive.** When the direct-read probe is healthy but a chunk still exposes 50 ms or more of gather - the first chunk's rows are read beside layer 0, so the chunk waits on them - the engine says so with the table's size and the wait's figure, and names the two ways out (`--ple-io ram` keeps the table in RAM, `--ple-io mmap` lets the OS cache hold the pages); it recommends, never forces. The issue #4 PLE lead, answered in the log.
- **QFN: every all-slot gap names its cause in the log (`SAGUARO_STALL_WARN_MS`, default 1500; `0` off), and a turn save's capture can wait for a quiet batch (`SAGUARO_TURN_SAVE_QUIET`, default off).** The batch stall detector wraps the operations that can hold the serve loop (the elastic-idle park, the turn save, an admission's slot grow, a restore moving into a slot, the expert-cache lend/refill, the pipeline drain, the VLEND/VRECLAIM step) and prints `saguaro batch: stall <N> ms: <the step>` when no batch window ran for the bar while slots were decoding - exact and cheap (a couple of clock reads per operation), never changing a token. With the quiet capture on, a finished turn's device-to-host copies run only at a quiet batch - no slot decoding, no group in flight - so the capture never sits between two decode windows; the trade is crash safety under sustained load (a turn whose batch never quiets stays unsaved until it does, the conversation still in its slot's RAM), so it stays off until a card run weighs that. The release gate's stall check (`tools/card_tests/stall_gate.sh`) fails an agent-like run whose worst all-slot gap exceeds 2 s. `stall_watch_test` is CPU-only.
- **Qwen4: the draft floor (`--spec-min-p`) moves 0.7 -> 0.5.** Measured on a 9070 XT (Dec 7 MTP layer, sampled coding prompts, thinking on, 10x700 tok per arm, interleaved twice): 0.7 mean 112.9 tok/s (78% of the drafts kept), 0.5 117.1 (+3.7%, 66-68%), 0.3 117.6 (+4.2%, 56-59%, 50% more drafts offered) - 0.5 takes nearly all the gain with a third fewer wasted drafts. The setup writes 0.5; an existing Qwen4 config whose `--spec-min-p` is exactly the old default (0.7) moves at its next start or `--update` (its old copy kept as `.bak`), a hand-set value stays. Qwen3.8-Flash-Next and CYBER-FROST stay 0.7 (not measured).
- **QFN: the batch admission's handoff can run off the serve thread (`SAGUARO_SLOT_TAKEOVER`, default off).** When a long prompt read finished and moved into a --batch slot, the batch decoded nothing for ~4 s: the whole handoff - the slot's pinned host copies grown in steps, the cards' expert caches giving one by one with a device sync each, the solo -> slot copy - ran on the serve thread between two batch windows, and the pump is the only thing that launches them (the 12-07 log). With the switch on the host copies grow in the background while the read runs, the cards give in parallel (one thread per card), and the copy into the slot rides a worker thread while the windows keep running - the slot joins the batch when its restore lands (`SAGUARO_SLOT_TAKEOVER_BUDGET` take-ins at a time, default 1; `SAGUARO_SLOT_TAKEOVER_QUEUE` caps the queue of saved images, default 4 - past the cap the serial copy runs). The same bytes are pinned, given and copied, only earlier and off the batch thread; the switch stays off until a card run proves the answers exact, and with it off every path is today's.
- **Fixed: a conversation too big for a batch slot's budget goes on in the solo session instead of ending after its first token.** A memory-refused admission (no VRAM left, or the slot budget - `SAGUARO_ELASTIC_SLOTS_MIB` - has no room) used to end the request with its one token and finish length, which the client reads as max tokens (1.3.4 on a 24 GB card at --parallel 2: every conversation over ~130K ended there). The engine now marks those refusals (`BADM <slot> 0 solo`) and the server continues the request in the solo session - which read the prompt, made the first token and streams its K/V from the host - when nothing else decodes; with another slot decoding, the request ends on the 503 that says why (retryable, never the silent 1-token length). The setup also refuses --parallel N on ONE card where the context's K/V outgrows the card's slot budget, with the numbers and the way out (--parallel 1, a shorter --context, or the budget raised).
- **QFN: the session log can reuse a checkpoint state the file already holds (`SAGUARO_CKPT_LIVE_REUSE`, default off).** The newest message-start checkpoint's state IS the previous turn's end state, and the session file already holds those bytes as the previous commit's live state - but the two sit under different keys and chunk hashes are seeded by the key, so the state was written again every turn (~112 MiB/turn of the 1.3-1.6 TiB/day of turn saves measured at the 4x T4 host's churn). With the switch on, save_core compares the bytes against the file's live state and reuses them when identical - exact by construction (the bytes decide), the format unchanged, old files read as before - and the garbage per turn halves, so compaction comes about twice as late.
- **QFN: a growing conversation's K/V takes RAM from the PLE row cache before the expert RAM tier.** When a conversation's host K/V copy could not pin for lack of RAM, the engine's relief asked only the resident expert tier - and when the tier could not give (a driver-held allocation, the tier at its floor), the K/V grow failed while a cache that could still give way went unasked (the P40 log's 'the expert RAM tier gave 0.00 GiB back (9.79 asked)'). The relief now takes from the evictable consumers in order of cheapest to refetch, down to their floors: the PLE row cache first (a pure cache - its dropped rows are re-read from the table on demand, floored at 65536 rows), then the expert tier for the remainder. Ken's 12-07 rule: context wins over caches; a refused request or truncated answer because a cache would not give way is a bug.
- **QFN: the session folder's write policy has four switches (all off by default = today's behaviour).** `SAGUARO_TURN_SAVE_DELAY_S` writes a turn's save D s after the turn ended (a save still queued when the conversation goes on or away is dropped, and the next save re-bases onto the file as a delta - the track's re-base is the correctness core); `SAGUARO_TURN_SAVE_MIN_TOKENS` skips the turn saves of conversations shorter than N tokens; `SAGUARO_WRITE_BUDGET_GIB` caps the local day's landed turn-save writes (the oldest queued goes first); `SAGUARO_EXIT_SAVE=0` ends the engine without writing the current conversation. New `sess_event=turn_dropped` and `ckpt_use` session-event lines (why a save was dropped; which checkpoint kind a restore used) say what a policy did. docs/USING.md gains a 'Disk writes' section with the policy table and the per-workload recommendation (agent workloads: the delay + the reuse switch + a budget cap; a single chat user: the delay + min-tokens + the exit save off; a small PC: evict + a modest budget) - a recommendation; the setup's defaults stay until Ken picks.
- **QFN: the engine logs every checkpoint use and summarises the uses hourly (always on, no switch).** One stderr line per checkpoint use - the kind (ram/disk/slot/borrow/pin/chain), whether the conversation came back whole at its saved end ('(live)') or at a checkpoint (its shallowest or a deeper one), the gap from the conversation's end, the checkpoint's age and its source - plus an hourly summary of what the checkpoints were written as (RAM parks, session-file saves, and their bytes) and used as. The counters ride the serve thread's existing decisions with no behaviour change (logging only); the point is Ken's checkpoint-policy decision: the density default (`SAGUARO_CKPT_SPREAD`, off since 12-02) can now be set from real use instead of guesswork.
- **QFN: the 1.3.5 release gate's stall check - idle gaps are not stalls, a beside read's chunk stays ~1 s, and the detector names the read that held.** The gate failed on the RX 9070 XT host (a ~90K read) and the Tesla P40 host: 3 of the 4 gaps it reported were the workload's pause between one answer's end and the next request's admission - idle time the detector counted as stalls (the Tesla P40 host's 113 s and 56 s, the RX 9070 XT host's 10 s) - and the real gap was one 16K prompt chunk read beside live slots (the RX 9070 XT host's 3.2 s: the slots get a window only between chunks). The detector now restarts its gap at the admission that ends the engine's idle stretch - a gap counts only while a slot has an answer in progress - and restarts the one-line latch with it. A piecewise read beside live slots caps its chunk to ~1 s at the read's own measured rate (`beside_chunk`, a pure header with a CPU test - the GLM precedent `SAGUARO_GLM_PREFILL_BESIDE`'s rule; a solo read keeps the big chunk; the chunk size changes the prompt's numerics, as `--prefill N` does, and the read slows to share). The detector wraps the read itself ('a prompt read', "a prompt read's piece", 'a prompt read beside the slots', and 'prompt chunk beside' for a capped chunk), so the line names the read, not the step that follows it. The gate re-run (RX 9070 XT host SLOTS=4, Tesla P40 host SLOTS=2) and the CUDA/HIP/P40 builds are left to the release manager.
- **Fixed: a batch stalled for ~2.7 s when the expert RAM tier took memory back after a long read (the 1.3.5 release blocker).** The take-back re-pinned its experts on the batch thread; it now runs on the tier's own background thread in steps, and the stall detector names it ("expert re-pin") if it ever holds the batch again.
- **Fixed: Qwen4 with a 1M context on a 4-card layer split could die at start ("device buffers ... do not fit").** The stage caches are now sized with room held for the prompt path, so a card no longer ends below the loan floor; the start says so clearly when a card cannot hold the prompt path at all.
- **Inkling 2 Mini on Pascal (P40): a verify window's rows can share one attention pass (`SAGUARO_IK2_ATTN_ROWS=1`, default off; needs `SAGUARO_IK2_PASCAL_ATTN`).** Each key's K and V are read once for up to 4 rows; off is byte-identical to before, on matched off to the bit on a Tesla P40 (2000 forced tokens).
### Saguaro 1.3.4 (2026-12-06)

- **Fixed: the saved-value total dropped to the running model's alone after an update moved the savings ledger** (1.3.3's move kept every model's tokens but not which model they were, so they priced at nothing - a Mac's $5.90 read $0.00004). The move now keeps it, and ledgers already moved are priced by their entry's model again.
- **The P40 switch sweep runs on a split (issue #4).** `tools/card_tests/p40_sweep.sh` takes a layer-split config of Pascal cards, sets every arm's value explicitly (its "off" arm used to unset a switch that is now on by default, so it measured "on" twice), and has a Qwen4 switch list beside Flash-Next's.
- **Qwen4: a small picture gets at least 64 tokens,** as Qwen4's own image processor gives it (it got as few as 8 before); large pictures are unchanged.
- **Qwen4: tool calls are read by the model's own tokens.** A `<tool_call>` opens and closes only at Qwen4's call tokens, so an answer that explains or quotes the tag stays text instead of being taken for a call (ported from basalt, MIT).
- **GLM and Ling can give RAM back under memory pressure (opt-in: `SAGUARO_GLM_GIVE_BACK=1`, `SAGUARO_LING_GIVE_BACK=1`).** On Linux, when free RAM falls under 4 GB or memory pressure rises, GLM frees whole 1 GB pieces of its RAM tier and Ling whole unpinned layers - those experts are read from the SSD again - and they come back when RAM frees up. Off, nothing changes; the setup does not turn them on yet.
- **Inkling 2: a RAM cap (`SAGUARO_IK2_RAM_GB`, off by default).** The experts no GPU holds stay in RAM up to the cap (the hottest first); the rest are read from the model files when a token picks them. The setup's RAM question sets it on NVIDIA Linux when more than 8 GB of experts sit outside VRAM.
- **"How much RAM can Saguaro use?" on NVIDIA and AMD too.** Where the RAM is small next to the model, the setup asks in plain words and maps the answer to each engine's own setting (Qwen3.8-Flash-Next and Qwen4: the RAM tier; GLM: its RAM tier; Ling: its RAM cap; DeepSeek and ERNIE: how many experts are copied into RAM, the hottest first; MiniMax: a new RAM cap, `SAGUARO_MM3_RAM_GB`; Inkling 2: `SAGUARO_IK2_RAM_GB`); a big-RAM machine is not asked and runs as before. `--ram-budget-gib N` answers it for scripts.
- **GLM: conversation saves are written in the background by default.** A save used to copy a set-aside conversation's state out of the cards and write its file on the serve thread, so every conversation switch made the others wait for the whole save (115-168 ms small, about 0.9 s per GB beyond - straight off a switch's time to first token). Now the state moves for all parts at once through a pinned host image, and one background thread writes the file: renamed when whole, a conversation taken back waits for its write, and the exit flushes what is queued (at most 8 GB, inside the server's 50 s). The same bytes move - a restored conversation answers as before. `SAGUARO_GLM_SLOT_FAST=0` keeps the inline save.
- **Fixed: a Mac never got the model menu** - every Mac set up GLM-5.3-Flash, so `--yes` on a 32 GB Mac took a 96 GB model. A Mac now gets the menu; with 64 GB or less it defaults to Qwen4-35B-A3B, and each row says how it runs beside other apps (Qwen4 about 38 tokens/s in 12 GB; Flash-Next and GLM slow beside other apps - best on a Mac left to them).
- **Mac: Flash-Next and GLM take the RAM budget too.** GLM's expert pool honours `--expert-gb` exactly (it could overshoot: 8.7 GB asked gave 11.6) and gives memory back when macOS reports pressure, as Qwen4's arena does.
- **Mac: "How much RAM can Saguaro use?" (Qwen4).** Where the RAM is small next to the model the setup asks, in plain words with the speed each choice means, and sizes the streamed expert arena from the answer; when macOS reports memory pressure the arena gives room back and takes it again later. M2 Max 32 GB beside a 12 GB app load: 8 GB about 19 tokens/s, 12 GB about 38 (recommended), 16 GB about 46, the whole model about 55, with no swapping. `--ram-budget-gib N` answers the question for scripts.
- **Mac: Inkling 2 Mini to 1M context with elastic K/V.** The K/V grows with the conversation (a short chat at 64K: 3.06 -> 0.91 GB; 1M loads at 0.91 GB instead of failing); the setup offers the sizes whose filled cache fits the Mac (128K on 32 GB, 512K on 64 GB, 1M on 96 GB+) and recommends the largest. A 113K-token needle read answers right, matching CUDA.
- **Mac: two conversations at once by default (Qwen4).** The setup asks how many answer together, 1 to 3 (default 2; a config's own value is kept); each gets its own K/V and state, and drafting runs while one conversation is alone. M2 Max 32 GB: two unrelated conversations 64.5 tokens/s together with the experts resident (56 for one alone), 46.7 streamed (about 35 alone); each answer is the same as it is alone.
- **GLM: a long prompt is read beside the running answers also under `--kv-streaming`, by default (bl1 + bl2):** a prompt that arrives while other conversations decode is read on a thread of its own while they go on (the chats no longer freeze for a 64K read), where before the read was refused whenever any part streamed K/V - the streamed layout's host copy and residency maps followed the bound sequence only, so a read would have written into whichever stream the decode bound mid-read. The read now takes the sequence's own stream into its View at its start, and nothing gives that sequence back under it (the choosers skip its busy context; `seq_release` refuses it). `SAGUARO_GLM_BESIDE_STREAM` is on by default (`0` opts out - the old way, the read stops the others); a streamed read's chunk has its own knob, `SAGUARO_GLM_PREFILL_BESIDE_STREAM` (1024; every chunk also copies the read's host rows into the stage over the PCIe link the decode's resolves use), and the read's start line says the chunk it chose.
- **DeepSeek: an EXL3 pack's expert tail can now give the elastic K/V pool granules (bl21).** A DeepSeek EXL3 pack on two GPUs or more with `SAGUARO_DS4_EXL3_LEND=1` and the expert cache on lends the elastic K/V pool granules of its cache's recent slots, the way an MXFP4 pack's borrowed tail does: the experts under a given granule compute from their RAM copies on the CPU lane (the trellis split - bit for bit what the vector kernels give, the scalar loop on an AVX1 host), and the cache's recent-slot bookkeeping drains the fills before a granule is given, skips a given slot, and restores it when the pool takes the room back. Where the CPU lane has no EXL3 kernels (a non-x86 build) the whole context is still carved at the load, with one line saying why.
- **Saved conversations: the disk decides how much they keep, on every engine.** GLM, DeepSeek/ERNIE, MiniMax, Hy4 and Inkling no longer hold their save folder to a fixed 16 or 64 GB: by default (`auto`) the folder may use its own space plus the disk's free space less 16 GB kept free (`SAGUARO_SESSION_KEEP_FREE_GB`), measured on the disk before each write; room is made before a save by removing the conversations not used longest, never one in use; a number still caps it and `0` writes nothing. QFN and Qwen4 configs get `--session-dir-gib auto` from the setup, and a stray `.tmp` an earlier run left is removed when the folder opens. Ling's restore folder follows the same rule, its default scaled to a snapshot's size (four whole-context snapshots, at least 2 GiB).
- **Every engine keeps its conversations across a restart and a model switch, and says how long its exit save needs.** The setup gives every engine a save folder of its own; at QUIT each engine writes what is not on disk yet (GLM every context whole, MiniMax's busy conversations under `--parallel` too, Ling the answer's end) and first tells the server its estimate from this run's write speed (`INFO exit_save_s=`), so the server waits that long instead of a fixed 50 s and no new file is started past it (`SAGUARO_EXIT_SAVE_S` pins it).
- **A saved conversation's file is read off the serve thread (GLM, DeepSeek, MiniMax, Inkling):** the request that needs it waits for its own read while the other conversations go on, as QFN already did.
- **Saves are written in the background on DeepSeek, Inkling, Hy4 and Ling:** a conversation leaving RAM goes to a writer thread (one shared helper, QFN's rules) instead of making the next request wait for the disk; taking it back while its write is still running uses the copy in RAM, and the exit gives the writer the exit estimate's time. Switches: `SAGUARO_DS4_SLOT_BG`, `SAGUARO_IK2_SLOT_BG`, `SAGUARO_LING_RESTORE_BG` (on; `0` writes on the serve thread as before) and `SAGUARO_HY4_SLOT_BG_GB` (8 GB; larger conversations are still written in line).
- **Inkling under `--parallel` saves and reads back conversations too:** a slot's conversation goes to the save folder before another request overwrites its slot and when the engine ends, and a request that continues a saved conversation further than any slot holds reads it back into its slot instead of reading the prompt again (before, the save folder worked for one conversation at a time only).
- **The web graph follows a long prompt read live on every engine:** GLM, DeepSeek/ERNIE, MiniMax, Hy4, Inkling and Ling print the same in-chunk read beat QFN does (several a second), so their read rate no longer shows as bursts at chunk ends.
- **Equal prompt chunks on every engine:** a long prompt is cut into chunks of equal size by one shared rule (QFN's), so no underfilled last chunk streams every expert for a few tokens (QFN on an RX 9070 XT, 60,006 tokens: the 2,662-token tail had run ~3 s at half power); the chunk count is unchanged (GLM on one GPU too, DeepSeek, MiniMax, Hy4, Inkling, Ling).
- **DeepSeek and Hy4 settings have one name each, `SAGUARO_DS4_*` / `SAGUARO_HY4_*`:** the engines read only those; a config's bare `DS4_*` / `HY4_*` keys are rewritten when it starts and on update, `--env` takes the bare names too, and the server notes a bare name it still sees in the shell. Update the engine and `saguaro.py` together.
- **Upstream fixes:** GLM gives the same answer on every start on a split of 3+ GPUs (the pipelined window's later routes are provisional, `SAGUARO_GLM_WIN_PROV`); a GLM answer stopped, paused or cut at `max_tokens` inside a drafting window keeps only the rows up to its last token; GLM's own second `</think>` after a thinking budget closed it ends the thinking (`SAGUARO_LATE_CLOSE`), and DeepSeek's thinking after an early close goes to the reasoning, not the answer; GLM checkpoints work for prompts with pictures; an engine that stops on its own error is no longer reported as short of RAM; Inkling's drafter on AMD without BLAS gemv, Hy4's drafter keys on AMD, Ling's draft staging and DeepSeek's pool lock are fixed (upstream v1.1.94, #1475, #1306, #1286, #1334, #1392, #1514, #1384, #1398, #1421).
- **Pascal: Qwen4 keeps one copy of its Q8_0 dense weights, 860 MiB more for experts** (a P40: the packed planes alone go to the card and every reader takes them, the answers bit for bit the same). Qwen3.8-Flash-Next keeps both copies for now - its one copy changed the answers on a P40 (`SAGUARO_Q8_ONE_COPY=1` still asks for it, for tests).
- **Pascal: the P40 kernels are on by default.** `SAGUARO_Q8_SM60` / `SAGUARO_MTP_Q8_SM60` turn on by themselves on a Pascal card (the setup wrote them for all-Pascal PCs; a hand-made config now gets them too), and `SAGUARO_NO_LARGEPAGES`, `SAGUARO_MMQ_KQ` and `SAGUARO_YARN_ELASTIC` (for a YaRN config) are the QFN engine's own defaults, not only what the setup writes; `0` turns each off. ERNIE-5.5's calibration no longer starts the model for `--tp` values the engine turns into 1.
- **QFN engine guards:** the engine's log goes through a queue (`SAGUARO_LOG_ASYNC`, on; `0` writes in line as before), so a slow log (a rate-limited journal) never holds a GPU step - under such a journal the oldest lines are dropped, not the step; the step watchdog's decision is one tested rule (`watchdog_test`), and the non-finite output guard's checks are tested on the CPU.
- **DeepSeek on AMD: the conversations' K/V grows on demand (elastic), as on NVIDIA.** The elastic pool now runs on ROCm's virtual memory (2 MiB steps, the backed prefix granted whole), so an RX 9070 XT start no longer carves the whole context up front; `SAGUARO_DS4_ELASTIC_*` as on CUDA.
- **Qwen4: the prompt read can tune its GEMMs to the card (opt-in: `SAGUARO_GEMM_AUTOTUNE=1`).** The first start measures the card's dense-projection variants and keeps the winners in `gemm-autotune.txt` beside the expert profile (re-measured when the card, driver or build changes); on an RX 9070 XT a 38K read took 6.8 s instead of 7.4 s. Other new Qwen4 switches, all off by default: `SAGUARO_GDN_CONV_FUSE`, `SAGUARO_ROUTER_SPLITK`, `SAGUARO_GDNAB_SPLITK`.
- **Qwen4: kept conversations give their VRAM back sooner, and the engine gives way to other programs.** While another conversation decodes and the expert cache is short, an idle conversation's slot parks after 2 s (`SAGUARO_ELASTIC_IDLE_FAST_S`, `0` = the old timer alone); `SAGUARO_VRAM_GIVEWAY=1` makes the expert cache hand chunks back when another process takes the card's memory (a game) and take them back when it leaves.
- **Qwen4 and Qwen3.8: host RAM is planned in one order, and a RAM squeeze is answered in stages (`SAGUARO_RAM_PRESSURE`, on).** The setup and the engine share the order (expert tier, PLE row cache, conversation cache, pinned extras) and cut from the bottom when the machine is short; when the OS reports memory pressure the engine holds its caches' growth, then trims them, then the expert tier, instead of being swapped out. `SAGUARO_REPEATABLE=1` (testing) pins what a greedy answer depends on, so the same prompt gives the same tokens.
- **Qwen4: Q6_K experts run on the CPU lane's AVX/AVX2 rows,** and the DFlash2 / DMTP drafters tap a layer split's stages correctly (`SAGUARO_DMTP_FULL_WINDOW` sets the drafter's full-attention window, 2048).
- **Inkling 2 Mini on a Tesla P40 (Pascal) can now draft, and reads its prompt about 4 % faster.** Drafting is exact on the P40 but gives no speedup there today: its own cost table finds a 2-token window (51.8 ms) dearer than plain tokens (21.8 ms), so it mostly decodes plainly (measured 12-06). The verify window runs on its own kernels, each row the one-token kernel's to the bit (`SAGUARO_IK2_PASCAL_BLOCK=0` = drafting off as before); the prompt's dense projections go through cuBLAS Sgemm (`SAGUARO_IK2_PASCAL_PROMPT=0` = as before).
- **DeepSeek: each GPU's prompt readers sit on that GPU's NUMA node (`SAGUARO_DS4_READER_PIN`, on; `0` = off), and a pipelined decode for many chats (`SAGUARO_DS4_PIPE=1`, off by default; from `SAGUARO_DS4_PIPE_MIN`=4 conversations at once).**
- **GLM: the DFlash2 drafter runs in fewer kernel launches and a CUDA graph (`SAGUARO_GLM_DFLASH_FUSED`, `SAGUARO_GLM_DFLASH_GRAPH`, on, `0` = off); the EXL3 window's combine is fused (`SAGUARO_GLM_WIN_FUSE_COMBINE`, on, same answers); the prompt's CPU lane starts from its own timed row cost (`SAGUARO_GLM_PREFILL_CPU_BASE`, `SAGUARO_GLM_PREFILL_CPU_ROW_MS`); `SAGUARO_GLM_PRESTAGE_PROP=1` (off) scales the prestage buffer down on short chunks.**
- **MiniMax saves its conversations (`SAGUARO_MM3_SLOT_DIR`, off until named), also with the DSpark drafter loaded** (its ring rows ride the file's trailing section).
- **Qwen4: a prompt is tokenized segment by segment with Qwen's own chat encoder** (`serve/qwen4_encoding.py`, Apache 2.0, see LICENSE.qwen4), so tool calls and multi-turn chats get the token ids Qwen's template gives; other models' templates are unchanged.
- **The build picks the GPU architecture of the machine by default (`CMAKE_CUDA_ARCHITECTURES=native`);** with no GPU in the machine configure stops and names `-DCMAKE_CUDA_ARCHITECTURES` / `CUDAARCHS`.
- **The picture reader can be put on a chosen card (`--vision-gpu N` at the setup, `"vision": {"gpu": N}` in the config).** The encoder then sits on that card alone and its ~2 GB comes off that card instead of the model's own; the number is checked against the PC's cards.
- **Inkling 2 drafts by the drafter's own probability (`SAGUARO_IK2_DRAFT_POLICY=prob`, default `by_pos`; `SAGUARO_IK2_DRAFT_CONF`).** A step's window follows how sure the drafter is, with opt-in rests when drafting loses time (`SAGUARO_IK2_DRAFT_REST`, `_TRUST`); `SAGUARO_IK2_PFX_WIN=1` (off) reads a 2 to 96 token prompt through the verify windows.
- **Hy4-Flash: the `--tp 2` kernels are faster.** The RMS norm and the hyper-connection finish run over more of the GPU for a few rows (`SAGUARO_HY4_RMS_SPLIT`, `SAGUARO_HY4_HC_SPLIT`, on; `0` = as before) - same results.

### Saguaro 1.3.3 (2026-12-05)

- **No thinking limit by default.** A model now reasons until it ends its own reasoning; the old default closed it at 32768 tokens and forced the answer, which made for worse answers on hard questions (and long context is the aim). A config still at the old 32768 moves to no limit on the next setup or switch; a budget you set (the settings' Thinking budget field) stays, and GLM Maya-XS keeps its 8192 (it thinks past 32K and never answers without one). A request's tiny `max_tokens` (1024 or fewer, a title) still keeps room for the answer.
- **Fixed: Qwen3.8 / Qwen4 could stall at "finishing the chunk" when several long prompts arrived together on a multi-GPU split** (seen on 4x T4 at start-up bursts, also in 1.2.8; the engine caught it after 60 s and restarted). A prompt read growing its FP16 conversion buffer freed the old one with `cudaFree`, which waits for the whole GPU while a decode window on it waits for the host - a deadlock over the driver's lock. The buffers are now reserved at their largest before any window runs, and an outgrown one is retired and freed at a quiet point; a GPU test (`gemm_grow_beside_spin_test`) checks a read beside a spinning window.
- **The setup writes what mangonel runs by hand (U2):** Qwen3.8-Flash-Next gets 1M context where the elastic K/V makes it free, GLM a real context instead of 32K, and two Inkling card pairs get a config each.
- **A conversation saved as a session log comes back mapped, not read whole (F5):** a 100K-token switch-back under RAM pressure 198.6 s -> 1.4 s (Mac); every platform reads only what it needs beyond the mapped K/V.
- **Mac: Qwen4 to 1M context with elastic K/V (F1).** The K/V grows with the conversation; when memory runs short the streamed expert arena gives way (and takes the room back after), and on a Mac a park bigger than a 16th of the RAM is saved straight to disk from the GPU instead of RAM (a 240K-token conversation: swap 10 GB -> 2-6 GB; back in 3.1 s).
- **Fixed: Inkling 2 Mini crashed at 64K context on a 16 GB AMD card** after its K/V grew (the BLAS workspace and AMD expert rows were not reserved); it now keeps room for them, or fails the request with a message instead of crashing (IK3).
- **Qwen3.8: a batched read stuck at "finishing the chunk" now names the wait it is parked on, and the one wait
  of that path that never had a wake-up got one (the 12-02 23:47 stall, 4x T4, eight conversations):** the
  `SAGUARO_BATCH_READS_DECODE_WINDOWS` gate between a stage's chunks was a poll - 500 us sleeps around a flag
  only the pumping thread could flip, and its parked-stage counter (`br_holds`) had lost both its decrement and
  its reader - while every other wait of the chunk finish (the previous chunk on the next card, the hand-off
  download, the issuer join, the queue's drain, the GPU syncs) was invisible to issue #29's report. The gate is
  now a condition-variable wait that every turn change signals (`strata/program/br_gate.hpp`, CPU-tested by
  `br_gate_test`), `br_holds` counts parked stages for real, a queued urgent read that a batch already sliced
  skips the gate the way `plan_batch` already fast-lists it, and the stall line ends with
  `waiting on <the primitive> for <N> ms`. The card that stalled at 427 MiB free still points at its parked GPU
  waits (#2065/#267) - the named waits are what says so next time.
- **Qwen3.8: decode copies the next layers' likely experts over the idle link (opt-in, off by default):**
  `SAGUARO_QFN_PREFETCH=1` (engine; needs an `--expert-profile` start for the heat part - without one the guesses
  ride on the conversation's own recent picks). While the host plans a window's layer L, the conversation's recent
  picks and the profile's heat name each next layer's experts no cache holds, and the Foresight ring's copy stream
  moves them to VRAM beside the CPU's work - the layer's own plan still decides who computes each expert, so the
  token stream is exact with the switch on and off, and a guess that misses just leaves the CPU lane as before.
  The card test moved it: +3 % solo on the T4 but a 2-chat loss, and neutral on a single RX 9070 XT whose copies
  mostly went to experts no lane was going to compute. So the guesses now fly only while ONE conversation decodes
  (the ring's copies compete with a second chat's expert traffic over the same link), and on a single card they
  read the CPU lane's own plan - the lane's recent misses, not the router's full picks or the corpus heat
  (`SAGUARO_QFN_PF_LANE=0` restores the old rule) - while the hits say what they earned: the engine log's rows
  carry hits and wasted copies per token and how many of the hits landed on CPU-lane experts. Ring
  `SAGUARO_QFN_PF_RING` slots per layer (default 2), guesses `SAGUARO_QFN_PF_AHEAD` layers deep (default 1); the
  INFO line and the engine log's counter rows prove the run used it. The card test (solo / 2 chats / a long read,
  on vs off) is with the manager; Metal ignores the switch.
- **DeepSeek: static expert-parallel decode runs with the live features (`SAGUARO_DS4_EP=1`, default off; on
  mangonel's 4x T4 since 12-03 - decode solo 12 -> 23 tok/s, 2 chats 15.7 -> 26.4, 4 chats 16.9 -> 31, a 32K read
  ~5 % slower):** the parked same-socket partner pool (pr/ds4-ep-static, pr/ds4-batch-1115) rebased onto this engine -
  each paired card keeps a pool of its partner's layers' hottest CPU-lane experts, decode's routing hands those picks
  to the partner (its kernels on a stream of its own) and adds the partial after its own sum, exactly as the prototype
  did - and it now loads with the reader, borrow + lend-shadow/FAT_LENT, elastic take, prefetch, read help and the
  expert cache's swaps on: held experts take no owner slot, no swap-in, no prefetch map and no lane pull, the rest
  work on the owner's own slots, copies and hits untouched. CPU checks of the load's rules (pairs, share, pool):
  `tests/ds4_ep_test.cpp`. EP and its module warm read only their `SAGUARO_` names (`SAGUARO_DS4_EP`, `_EP_SHARE`,
  `_EP_PAIRS`, `_EP_DEBUG`, `SAGUARO_DS4_MODULE_WARM`, `_MODULE_WARM_SKIP`, `_MODULE_WARM_MB`).
- **DeepSeek long reads: hold a chunk group's activations in host RAM (X14, `SAGUARO_DS4_READ_GROUP`, default
  off):** the single-GPU layer-major read (`run_dev_layers` / `lm_begin`) runs layer after layer through every
  chunk at once, so each layer's experts are read from the files once for the run - but it pins every chunk's
  state and a whole layer's cache, which fails when host RAM is short and the read falls back to chunk-major
  (experts streamed once per chunk). `SAGUARO_DS4_READ_GROUP=<chunks>` runs the layer-major read in groups of
  consecutive chunks, one group layer after layer at a time: one expert upload serves the group's chunks, and
  only one group's states are held, trading streamed bytes for host RAM. Default off / a single-group size is the
  all-chunks pass byte-for-byte; the order is a permutation of the same `(chunk, layer)` units, so the answer is
  unchanged for any group size (`tests/ds4_read_group_test.cpp`). The 12-03 card trial changed nothing: 32K reads with `=2` measured
  59.7/60.1 s on 4x T4 against 59.6-60.7 s off - a layout where layer-major, and with it the grouping, cannot
  engage at all - and 26.4/25.3 s on the RX 9070 XT against 25.0-26.6 s off. The first read of a process now
  prints one plain INFO line saying on/off and the first reason why not, with the gate's numbers.
- **The setup can draft with the 4.3 GB drafter (opt-in, for the card test):** `SAGUARO_DS4_DRAFTER=xs2` points any
  Maya quant's setup at the 2-bit DSpark drafter - DeepSeek's drafter with its routed experts in IQ2_XXS, Maya-XS's
  own, pinned in `tools/ds4/download_gguf.json` (`maya / drafters` at the repo's pinned commit) - instead of the
  shared 8 GB one, and the pack's `mtp.*` blocks are built from it. A complete pair beside the quants is taken as it
  is; nothing downloads on its own, and an unknown name stops the setup rather than quietly drafting with the wrong
  file. Unset, every quant keeps what it ships with; the acceptance and speed comparison against the 8 GB drafter
  (`SAGUARO_DS4_DRAFT_COST=1`) is the manager's card test before anything defaults to it.
- **A verify window can stream the experts its tokens share (opt-in, off):** `SAGUARO_DS4_STREAM_SHARED=N`
  (`DS4_STREAM_SHARED`, off by default until the cards measure it) picks a DSpark verify window's PCIe-lane split by
  what the window's tokens have in common instead of by the cost model: the experts `N` or more of its tokens route
  to stream to the GPU (their bytes cross the link once, the device computes them once for all their tokens; most-
  shared first, `DS4_STREAM_SLOTS` at most), and the single-use ones stay on the CPU lane, where a whole matrix
  never crosses the link for one row. `1` is the rule at `N=2`. The engine logs the rule's counters with the
  windows' tokens-per-expert histogram (`DS4_STREAM_SHARED ... verify windows: ...`), so the card test reads the
  sharing off the log; the split's A/B checks, `DS4_STREAM_FORCE` and the slot rules stay as they are, and off the
  switch the split is today's, byte for byte. The rule is `src/ds4/ds4_win_shared.hpp`, checked on the CPU by
  `tests/ds4_win_shared_test.cpp` (token grouping, threshold prefix, cap, histogram).

### Saguaro 1.3.2 (2026-12-05)

- **Saved conversations: `--setup --session-saves on|evict|off` (issue #6).** `on` (default) saves each finished turn; `evict` writes
  only when a conversation leaves memory and at shutdown (far less writing, still fast returns); `off` (or `--session-dir-gib 0`) keeps
  conversations in RAM only - after a restart, or when one is evicted, its whole prompt is read again. A re-setup keeps the mode.
- **The Mac's `--update` and a few tests no longer assume Linux; `tools/quality_score.py` sends the server's own model id; TUNING.md
  describes the compiled Qwen4 engine (T6).**
- **A save written straight from the GPU is read back on the next turn even when RAM is short (F5, Mac).**
- **Qwen4's setup sizes memory for the compiled engine** (the old runtime driver's fit is gone; 1M context everywhere, ~0.5 GiB
  less per card) (T4).
- **A layer split measures its own prompt pipeline (`--prefill-pipe auto`, issue #4):** the chunk size that keeps every
  card of a split reading at once depends on the PC's b/a (a chunk's fixed cost over a token's): ~500 on 2x P40, 1536 /
  6144 on our 4x T4. The setup wrote a measured number only for 4x T4 and `1` elsewhere, so a 2x P40 read an 8K prompt
  in one chunk with the cards taking turns (8K reads 45 % slower than at 500). Now the setup writes `--prefill-pipe auto`
  on every split (4x T4: `auto:1536` / `auto:6144`, its number as the start): each stage times the chunks it reads anyway
  (no extra syncs), the engine fits b and a robustly, logs `prefill-pipe auto: b/a N tokens from M reads`, saves it
  beside the expert profile for the next start and follows drift slowly. An explicit number still fixes it; one card is
  unchanged. Chunk sizes change a prompt's bits as they always have; the value in force moves only when 15 % off.
- **One engine for Qwen3.8-Flash-Next and Qwen4-35B-A3B:** `saguaro-qfn` runs both models on NVIDIA, AMD and the Mac -
  its kernels are compiled for both models' sizes and the one in the GGUF is picked at load. `saguaro-qfn-qwen4` (and
  the Mac's `saguaro-qwen4-metal`) are gone; a start moves an existing Qwen4 config to `saguaro-qfn` and compiles it when
  needed. The same tokens as the two engines before, bit for bit.
  `./saguaro.sh --update` moves such a config the same way before it checks the engine, so it compiles `saguaro-qfn`
  there too (rc1 skipped an install whose configs were all Qwen4: "not one of this version's builds"). After it moves the
  checkout, `--update` now goes on as the new version's own `saguaro.py` (once), so a release's update rules apply to the
  update that brings it. (1.3.1 has no `--update`: move its checkout first - `git fetch --tags && git checkout <tag>` -
  then `./saguaro.sh --update --ref <tag>` runs as the new version.) `--bench`'s `saguaro-bench.json` beside the configs
  is no longer taken for a config (an `--update` after a `--bench` failed on it: "the update hit a bug (KeyError: 'exe')").
- **A request naming another model is never answered by the loaded one (F11):** every answer path (`/v1/chat/completions`,
  `/v1/responses`, `/v1/messages`, the Ollama `/api/chat` and `/api/generate`) checks the request's `"model"`: the loaded
  model's own names - its `/v1/models` id, its config's stem, the model's name, an `"aliases"` one - are answered; another
  installed model switches as `load_by_name` says, or is refused with a 409 naming the loaded model when the server may not
  switch (pinned, under llama-swap which owns the switches, load-by-name off, or not started by saguaro.sh); a name no
  installed model has is answered by the loaded model, supervised or not - Claude Code, OpenAI SDK tools and agents send
  their own names (`claude-...`, `gpt-4o`, `default`; under llama-swap, its own id or alias), so they work with any model
  name - and logs one line per distinct name (`model 'X' is not installed here: answered by <loaded>`); `/models/load` of
  such a name is a 404. Every refusal logs one line naming the caller. The run config's
  `"aliases"` (QFN's #297, here for every engine) are the loaded model's other names, each listed under its own id in
  `/v1/models`; the reply's `"model"` field is always the model that answered.
- **Returning conversations restore together (F10):** several conversations coming back at once are read from the session
  folder by a reader pool, beside each other, instead of one after another.
- **A crash prints a stack trace and the dashboard shows the crash page on every engine (P4).**
- **Pictures on Qwen4:** the picture reader no longer prints a false "unknown pre-tokenizer qwen4" error (I6).
- **More than 8 conversations** where the engine supports it; the setup says the true limit where it does not (P2).
- **`--setup --yes` takes every suitable GPU** (I3); **`--report` includes the engine log `--bench` wrote** (I7); `build.sh`
  works on a fresh clone (I4).
- **A failed model download stops the setup at once** with the reason, instead of going on to a build that cannot load (I2).
- **`tools/release_gate.py`:** the prerelease gate (deploy a tag to every host's beta install with the stock tools, smoke, then release), docs/RELEASE-CHECKS.md (U3).
- **The old Qwen4 runtime engine's leftovers are gone** (its settings, fit code, card scripts and A/B switches); `--calibrate` now runs for Qwen4 like Flash-Next; a stopped prompt read on Qwen4 is kept (the server had treated it as lost) (C6).
- **The live read speed is live (F8):** the web graph, Monitor and /metrics show a prompt read once a second as it happens (it was 0 until the read ended, then a burst up to 1000x the real rate), short reads show, and the peak is simply the highest second seen. On a layer split the engine now reports each card's progress inside its current chunk.
- **One savings ledger per install** (the saved-cost total no longer resets across updates or quants); `--setup --env KEY=` with an empty value removes a key (U2). The release gate's smoke loads the web app headless and fails on console errors (T3).
- **A stable per-turn record:** `GET /metrics/turns` (schema 1: prompt, reused, read, queue, restore, first token, generated, write time, drafts, finish) for every engine, an optional JSONL file (`"turn_log": true`), and `--bench` writes `saguaro-bench.json` with every measured turn and the config it ran. Engine log lines are not an interface; these are.
- **Fixed: after `--setup --parallel N` a QFN-engine config would not start** (the engine was given a flag it does not have).
- **`./saguaro.sh --update` - the stock update path for a supervised install** (llama-swap, systemd): fetch and check
  out a ref (default: the latest release tag; `--ref <tag|branch|commit>`), then rebuild the engines and the picture
  readers of every installed config whose source changed - never starting a server; a failed build leaves the engine
  from before in place and exits non-zero. A supervised start says in one loud line when the engine is stale (it never
  compiles: that would time out the supervisor's health check), the dashboard's About shows the same, and it names the
  channel (release / beta <branch> / commit).  docs/SETUP.md: "Running under llama-swap / systemd".
- **GLM batched rows (X7/X7B, off unless `SAGUARO_GLM_ROWS_ELASTIC=1`):** the batched decode rows back the elastic contexts they
  write, in windows of `SAGUARO_GLM_ROWS_ELASTIC_GROW` (16) positions; the log says once whether the rows path engaged or why it
  is off; with `--kv-streaming` the ring's clock is copied to the cards only when it moved (no change to answers).
- **A saved picture conversation is bound to its picture reader (F4):** on GLM and the Mac's Qwen4 a conversation that holds
  pictures is not continued after the mmproj file changes (it is read again, one log line says why); text-only ones stay reusable.
- **Docs: drafting is not bit-identical to plain greedy (ruling 12-05):** drafting proposes, the verify step decides, and
  the verify window's width shifts the logits, so near-ties can flip with drafting on (measured 12-05: 1 token in 200
  differed with native MTP and 4 in 200 with DeepSeek's MTP, all at near-ties). Stated plainly once in docs/USING.md -
  for repeatable answers turn drafting off and keep the experts in VRAM (`SAGUARO_ELASTIC_SLOTS_GIVE=0`); the pages that
  claimed drafting gives "the same answers" / is "exact" are corrected (SETTINGS, METAL, FEATURES, MODELS, TUNING,
  DGX_SPARK, AMD_SAGUARO, INKLING2, INKLING2-MINI, NEW-MODEL-CHECKLIST, DIVERGENCE).

### Saguaro 1.3.1 (2026-12-05)

1.3.0 was published early, from its third release candidate (rc3), before the fixes below were tested. 1.3.1 is the
release that went through the full checks: update to it.

### Saguaro 1.3.0 (2026-12-05), as tested in 1.3.1

Checked as prerelease v1.3.0-rc7 with the stock install on every test host: 4x Tesla T4 (CUDA 13), RX 9070 XT (HIP) and
Tesla P40 (CUDA 12) served under real agent load - answers, pictures, drafting, saved conversations; Apple M2 Max (Metal)
build and tests on rc7, served under real use on rc5.

The real Qwen4 engine: Qwen4-35B-A3B now runs on QFN's own engine, compiled for Qwen4's sizes (`saguaro-qfn-qwen4`) -
the same engine and serving stack as Qwen3.8-Flash-Next - on NVIDIA (Pascal and newer), AMD and the Mac. It is
the only Qwen4 engine.

- **Faster where it counts (4x Tesla T4, UD-Q4_K_XL, clocks locked):** one chat 92 tok/s with drafting (the earlier
  engine ~82), 4 chats +30 %, 8 chats +64 %, a 64K-token prompt read 2.4x faster (17.6 s vs 41 s), an 8K read 1.5x.
- **Drafting with Qwen4's own MTP block** (`--mtp <the model file>`, the drafter built at load in ~5 s): ~89 % of the
  drafts accepted; drafting never changes the answer.
- **Pictures**, saved conversations (also after a restart) and the elastic context as on Flash-Next.
- **Every offered quant runs natively** on T4, P40/GTX 1080-class (sm_61) cards: GPU expert kernels for all 22 Qwen4
  quants (12 were refused before), IQ1_S/IQ1_M prompt kernels, exact Q8_0 hyper-connection and GDN gate weights,
  BF16 attention for UD-Q8_K_XL, faster CPU rows for the low quants (8 GB cards).
- **Setup:** the compiled config carries Flash-Next's measured T4 tuning (layer split 11,22,33 on 4 cards, prefill
  pipe, pool workers, NUMA), up to 8 conversations where every expert fits.
- **Mac (Metal):** the compiled engine streams experts through an arena when the model does not fit (UD-Q4_K_XL on a
  32 GB Mac), drafting and pictures included.
- **Removed:** the earlier Qwen4 engine (the q36 runtime driver) and with it the Qwen3.6-35B-A3B (qwen35moe) path;
  Qwen4-35B-A3B runs only on the compiled engine.
- Fixed in rc4 (found by production use of rc3): the setup recommends the context the RAM serves (1M) on the compiled
  path, not 64K; up to 32 conversations at once on a layer split; one GPU with --vram-elastic (a Tesla P40) sizes its
  expert cache from the VRAM really free (it lost ~4 GB of experts to a retry).
- Fixed in rc5: two quants of one model each get their own pack folder; on the Mac, beta and production keep
  separate state and drafting stays on at 1M; setup flags --allow and --idle-unload; a stop the server began answers
  waiting requests with a clean 503 (no crash message); new installs keep their data in saguaro-data/.
- Fixed in rc6: the saved-conversation folder holds its size cap on what it really takes on disk (every file in it,
  room made before each write, least recently used first, never a conversation in use), keeps 16 GB of the disk free
  (--session-dir-no-reserve for a dedicated drive), and deletes the removed 1.2.x Qwen4 engine's saves it finds there.
- Fixed in rc7: pictures on one card whose conversations' memory follows use without elastic slots (an RX 9070 XT at
  1M context): the engine now answers the picture reader's VRAM requests there too.
- Also: Qwen4 Q8_0 catalog fix (1.2.18), Mac K-quant fix (1.2.17).

**Data folder**
- **New installs get `saguaro-data/` (lowercase):** the setup downloads to `../saguaro-data/models` beside the project.
  An earlier `../Saguaro-data` or `../Maya-data` folder is used as it is - never renamed, moved or removed - while
  `../saguaro-data` is not there; when more than one exists the setup uses `saguaro-data/` and says which one it is
  (and that the others are not).  A config's `--models-dir`, or its own `models_dir`, still wins.

Known issues (fixed in 1.3.1):
- A 32 GB Mac streaming UD-Q4_K_XL takes a 16.3 GB expert arena and swaps a few GB; it works, the arena size is
  being tuned.

Based on Project Maya v1.1.90.

### Saguaro 1.2.18 (2026-12-04)

Checked as prerelease v1.2.18-rc1, a stock install on every test host: Mac M2 Max (Metal), mangonel 4x T4 (CUDA 13), mortar RX 9070 XT (HIP), Paul's Tesla P40 (CUDA 12) - all PASS.

Hotfix: the setup's Qwen4-35B-A3B Q8_0 download failed (404).

- **Qwen4 Q8_0:** ggml-org re-uploaded it on 2026-12-04 as three shards at a new revision, so the setup's single-file entry
  pointed at a file that no longer exists. The catalog now has the new revision, the three files with their sizes and sha256,
  and which file holds what (the model, the n-gram table); the fit no longer assumes "file 1 is the model, file 2 the table".
  The menu row: 51.0 GB with the drafting file. Every other quant is unchanged.

Based on Project Maya v1.1.90 (as 1.2.17).

### Saguaro 1.2.17 (2026-12-04)

Hotfix: on Macs with M1-M4 chips, Qwen3.8-Flash-Next answered garbage to any prompt of 64 tokens or more.

- **Mac (Metal), M1 to M4:** the prompt path's K-quant gate/up kernel (16-row tiles) was launched with the grid of 64-row tiles,
  so it computed a quarter of the rows - every prompt of 64+ tokens through it went wrong (UD-Q4_K_XL and other K-quant files).
  It gets its own grid now. M2 Max, a 120-token prompt: the 16 greedy tokens now match the window path exactly (they were
  garbage). M5 (its own layout) and every NVIDIA / AMD build are unchanged.

Checked as prerelease v1.2.17-rc1, a stock install on every test host: Mac M2 Max (Metal), mangonel 4x T4 (CUDA 13), mortar RX 9070 XT (HIP), Paul's Tesla P40 (CUDA 12) - all PASS.

Based on Project Maya v1.1.90 (as 1.2.16).

### Saguaro 1.2.16 (2026-12-04)

Qwen4 on several GPUs keeps every conversation writing while a long prompt is read, and reads stop stalling under many chats.

**Qwen4-35B-A3B (several GPUs)**
- **Other conversations keep writing while a prompt is read:** each GPU runs a small decode copy of the model (a "decode twin",
  ~120-160 MiB a card) beside the pipelined read, so the read no longer stops for the chats after every chunk (1.2.14 drained the
  pipeline whenever another chat was writing, so reads went one card at a time under load). 4 T4s, a 64K-token read while 3 chats
  write: the read 49.7 s, the chats keep 51 % of their speed. `SAGUARO_Q36_READ_BESIDE=0` reads as 1.2.14 did.
- **No stalls with many chats:** the decode copies share each GPU at the read's priority (at high priority, 7-8 chats writing
  kept the read's chunk from ever running - reads stopped mid-way for 15-50 s; `SAGUARO_Q36_BESIDE_PRIO=1` for the old way),
  and a read that lets another conversation in no longer waits behind the decode thread.

**Server**
- **The live API prices switch works under llama-swap** (and other supervisors): it applies at once and says where its choice is kept.

Based on Project Maya v1.1.90 (as 1.2.15).

### Saguaro 1.2.15 (2026-12-04)

Hotfix: 1.2.14 did not build with a CUDA 12 toolkit (every Pascal card, e.g. the P40, and anyone on CUDA 12).

- The Qwen engine's split-read hand-off used a loop CUDA 12's compiler rejects ("cannot deduce type of range"); it compiles with CUDA
  12 and 13 again. Nothing else changed.

Based on Project Maya v1.1.90 (as 1.2.14).

### Saguaro 1.2.14 (2026-12-04)

Qwen4 on several GPUs reads long prompts up to 2.6x faster (every card at once), never stops for a saved conversation coming back,
and keeps displaced conversations in RAM; Inkling drafts on the Mac; prices for every model; fixes.

**Qwen4-35B-A3B (several GPUs)**
- **Prompt reads use every card at once:** a read over a layer split runs its chunks through the cards as a pipeline, each card's part
  queued on its own host thread (one thread queueing them all blocked on each card's launch queue, so the cards took turns), with no
  host sync per layer; a split reads 4096-token chunks (`SAGUARO_Q36_CHUNK`, up to 8192; was capped at 1024 with several
  conversations). 4 T4s, a 64K-token prompt: 87.6 -> 34.2 s, bitwise the same result. `SAGUARO_Q36_READ_PIPE=0` reads as before.
- **The read rate shows live** (web page, Monitor, `/metrics`, the log line) while a read runs, a few times a second.
- **A saved conversation coming back never stops the others:** disk restores run beside the decode windows (a 110K-token
  conversation read back in 8 s while 4 chats kept writing; before, everything stopped for 8-36 s).
- **Displaced conversations park in RAM** with a budget from the RAM free after the load (was a fixed share taken once), and come
  back from RAM fast: 110K tokens in 0.44 s (1.2.13: 1.9 s) - pooled pinned memory, copies on several threads.
- **The saved-conversation folder holds its cap and leaves the disk 16 GB free** (Qwen4 and Qwen3.8-Flash-Next): the cap
  (`--session-dir-gib`, 64; `auto`: none set) counts what the folder really takes on disk - every file in it - and is held
  under the folder + the free disk less 16 GB, re-read at each save; the least recently used conversations go before a save
  would cross it, never one a chat still holds. Before, files that were not the engine's own (the old Qwen4 driver's saves,
  now deleted at start) went uncounted: 16 agents filled a 1.9 TB disk to 4 GB free in two hours and every save failed.
  `--session-dir-no-reserve` lets a disk given over to saves fill completely.
- **The engine ends at once after its saves** when the server stops it (it waited out the server's grace and was killed - every
  Qwen4 unload or model switch took up to 20 s longer).
- **The setup gives several conversations at once by default** (8 with 192 GB RAM or more, 4 with 64 GB, 2 below; 1.2.13 wrote 1 -
  issue #2).
- Known: other conversations still write slowly while a long prompt is read beside them (a fairer split comes in the next release).

**Every engine**
- **MMQ row tables padded** (the 1.2.12 Qwen4 fix, audited across engines): Qwen3.8-Flash-Next's prompt path, DeepSeek's and
  Hy4's HIP scratch now pad their expert row tables a whole tile, so no layout can read past them.

**Server**
- **Who switched the model is logged** (Models page, OpenAI load-by-name, Ollama `/api`), and `"pin_model": true` refuses switches by
  request with a 409 naming the loaded model - a client naming another installed model no longer swaps the host's model.
- Token usage: `cached_tokens` never exceeds `prompt_tokens`.
- **Prices for every model the setup offers**, each with its source (`data/api-prices.json`); Qwen4 included.

**Mac**
- **Starting rebuilds a stale Metal engine** (Qwen4, Inkling) when an update changed its source (the web UI's Update left the old one).
- **Inkling 2 Mini drafts on the Mac** (community contribution): the DSpark drafter plus prompt lookup, an exact verify window, a
  controller that picks plain / drafter / lookup by measured cost; M2 Max UD-Q4_K_XL: thinking and edits +10-17 %, long reads +21 %,
  prose and chat within 1 %; a thinking-budget close resumes by going back 1-2 tokens instead of re-reading.

Based on Project Maya v1.1.90 (as 1.2.13).

### Saguaro 1.2.13 (2026-12-04)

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

### Saguaro 1.2.12 (2026-12-04)

Fixes a crash in the Qwen4 engine: a prompt read could stop with "an illegal memory access" on some card layouts (seen with uneven layer splits such as on mixed cards, and possible on one card).

**Qwen4-35B-A3B**
- **No crash reading a prompt on an uneven layout:** llama.cpp's MMQ expert kernel reads one tile (up to 128 entries) of
  the row table past an expert's rows before it checks the count; the engine sized those tables exactly, so when one
  expert received a whole prompt chunk and the table ended at a page boundary, the read faulted (seen on 4 T4s with
  `--split-layers 10,12,11,7` and a 1024-token chunk; the layout and card mix decide where the table lands). The tables
  now carry 4096 spare zero entries (32 KB a card; the answers are unchanged). `SAGUARO_Q36_MMQ_PAD=0` gives the old sizes.
- `SAGUARO_Q36_MTP_TRACE=3` names each MMQ step of a prompt read (for diagnosis).

Based on Project Maya v1.1.90 (as 1.2.11).

### Saguaro 1.2.11 (2026-12-04)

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

### Saguaro 1.2.10 (2026-12-04)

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

### Saguaro 1.2.9 (2026-12-03)

Qwen4 runs on Saguaro: Qwen4-35B-A3B from day one, with pictures and MTP drafting, on one GPU plus RAM - pick it in the setup, with a quant for 8, 12, 16, 24 and 32 GB cards and an 8-bit one.

- **Qwen4 in the QFN engine (qwen4exp at any size):** a geometry table (`engines/qfn/include/strata/core/geometry_table.hpp`)
  picks the path from the file's own dims: Flash-Next's shape (a Qwen4 file of that size too, PLE now optional) stays on the
  compiled Flash-Next engine; Qwen4-35B-A3B, a dense Qwen4 (no experts: llama.cpp's SwiGLU FFN) and any other size inside its
  limits run on the runtime-geometry driver (src/qwen35, Qwen3.6's) with hyper-connections, the QSA indexer and selection,
  and the sigmoid GDN gate, PLE n-gram embeddings (so a Flash-Next-sized Qwen4 whose indexer the compiled kernels do not
  take still runs), several conversations at once (`--batch`), and for a dense Qwen4 a layer split over cards
  (`--split-gpus N`); a shape outside both is refused with its dims. `saguaro-qfn --print-path GGUF` says which path a
  file takes. The compiled engine also takes Qwen4's 256-wide QSA indexer (4 / 8 / 16 heads) and a Qwen4 file's own PLE
  hash constants, so a Flash-Next-sized Qwen4 with PLE runs at Flash-Next's speed; its in-file MTP block builds the
  drafter (tools/mtp_from_gguf.py, `--mtp-hnorm stream`). tools/qwen4/ writes a synthetic Flash-sized Qwen4 and
  cross-checks the two engine paths on it. The runtime driver drafts with Qwen4's MTP block (the file's own blk.40, or
  the drafter's GGUF: `--mtp 3` / `--mtp FILE`, `--spec N` drafts a step): verify windows put back the GDN state, the PLE
  history and n-gram window; a greedy answer is the plain greedy answer and a sampled one takes the same draws. Not on
  the runtime driver yet: pictures.
- **Qwen4-35B-A3B on saguaro-qfn:** unsloth's GGUFs (UD-IQ1_M to UD-Q8_K_XL, UD-Q4_K_XL the default), each the model
  plus its n-gram table kept in RAM; one GPU on the engine's runtime path; Qwen's template (compact thinking, xhigh /
  high / low / off, tool turns) and `qwen4` tokenizer in the server; drafting with the model file's MTP block (ggml-org's
  Q8_0 has none: the drafter's own file is downloaded for it), pictures off for now. The dense 27B and a Flash-sized Qwen4 are listed for their release (`tools/qwen4_dayone.py` converts).
- **New model: Qwen4-35B-A3B** (Qwen, Apache 2.0; 35B, 3B active a token, a 20B n-gram table, a native 1M context) on
  `saguaro-qfn`'s runtime path, one GPU: `--model qwen4-35b-a3b`, or pick it in the setup's model list. Its quant menu
  has one row per card size - UD-IQ1_M (8 GB), UD-IQ2_XXS (12 GB), UD-IQ2_M (16 GB: Tesla T4, RX 9070 XT),
  UD-IQ3_XXS (20 GB), UD-Q4_K_XL (24 GB: Tesla P40), UD-Q6_K (32 GB) from unsloth's GGUFs, and Q8_0 from ggml-org's -
  the default is UD-Q4_K_XL wherever RAM holds what the card does not - one T4 writes 43.6 tokens/s with 70 % of the
  experts in RAM - a smaller row only when RAM is short (`--qwen4-quant`, `q4` / `q8`, for no question). Each unsloth quant's
  n-gram table (its second file) stays in RAM, never VRAM; the experts that do not fit the card are computed on the
  CPU. Qwen's own chat template: thinking levels xhigh / high (default) / low / off, tool calls, `qwen4` tokenizer.
  MTP drafting while a conversation decodes alone. Not in yet: pictures, the BF16 files. Qwen4-27B and a Flash-sized Qwen4 are listed for their release.
  cross-checks the two engine paths on it. Not on the runtime driver yet: Qwen4 MTP drafting.
- **Qwen4-35B-A3B on saguaro-qfn:** unsloth's GGUFs (UD-IQ1_M to UD-Q8_K_XL, UD-Q4_K_XL the default), each the model
  plus its n-gram table kept in RAM; one GPU on the engine's runtime path; Qwen's template (compact thinking, xhigh /
  high / low / off, tool turns) and `qwen4` tokenizer in the server; the MTP drafter downloaded, drafting off for now.
- **Qwen4-35B-A3B reads pictures:** the setup downloads its vision tower (unsloth's `mmproj-F16.gguf`) and writes a
  `"vision"` entry: vision-qfn reads the picture (resident, on a spare NVIDIA card when the PC has one, else on the CPU,
  so the engine's card keeps its VRAM) and the runtime driver puts its rows over the `<|image_pad|>` cells before the
  hyper-connection streams start, with llama.cpp's rules for the rest - the PLE n-gram hash sees `ple.image_token_id`,
  the attention and the QSA indexer's queries and pooled keys rotate at mtmd's interleaved M-RoPE positions
  (sections 11 / 11 / 10), the text after a picture continues at `max(nx, ny)` past it. vision-qfn now stretches a Qwen
  VL picture to its smart_resize size instead of padding it when the config says `"no_pad_resize": true` - Qwen4's
  only (the HF processor's and upstream llama.cpp's rule; the pin pads pictures whose sides are not multiples of 32;
  Qwen3.8-Flash-Next's pictures are read as before) - and opens a
  GGUF whose pre-tokenizer the pin does not know. `tools/qwen4/vision_smoke.py` checks it through the server and
  cross-checks the logits of a picture prompt against llama.cpp master. The dense 27B and a Flash-sized Qwen4 are listed for their release (`tools/qwen4_dayone.py` converts).
- **The release check's one tools command now runs the card tests too:** `python -m unittest discover -s tools`
   skipped `tools/card_tests/` (a folder without an `__init__.py` is not discovered since 3.11), so its 154 tests -
   the four card checks, the page smoke, the DS4 W4A8 switch, the parking tools - passed only module by module.
   The folder gets an `__init__.py`: the command runs 1849 tests, the count now named in `docs/RELEASE-CHECKS.md`.
   CPU-only as before; each module still runs on its own.
- **The dashboard draws its bars again by default:** the braille graphs 1.2.8 made the default are one key away
  (`b`); the plain `top`-style monitor keeps its braille.
- **The release smoke opens the page too, as one line:** every machine's smoke checked the server and the
  engine but never opened the web page, so a page that throws on load shipped unnoticed (1.2.2 is the
  precedent). `python3 tools/card_tests/page_load.py http://127.0.0.1:<port>` opens the chat page in a
  headless browser - playwright when that python can import it, else the machine's chromium - waits for the
  app to settle, and prints ONE PASS/FAIL line naming the console errors, the failed requests for the page's
  own files (chromium's CLI logs a dead request nowhere, so the CLI path asks the server for every static
  file the loaded page references) and whether the main panels drew: the chat box, the model line, the
  Models link. `--key-file <the install's key file>` proves that install's key against `/v1/models` and
  never prints it. A server with no model loaded passes the same way a loaded one does - its idle state
  (the app, or the loading screen while the engine comes up) is no error; a PC with no browser prints SKIP
   and exits 0. `docs/RELEASE-CHECKS.md` carries the line; `tools/card_tests/test_page_load.py` judges
   recorded console and network logs and runs the check against the shipped static page where a browser
   exists.
- **A tester's checklist:** `docs/TESTING.md` is the half hour a new release needs from your machine and exactly
  what to send back - `--report`, a `--bench` per model, a long conversation near the chosen context (Qwen4
  sets its K/V aside up front, so a card can run short there), one picture, your usual client with a tool call
  and thinking on - and what to paste when something fails (the setup's lines, the engine log's last ~20, the
  oomd kill on a low-RAM box). Windows and mixed-card machines have their own parts; a **Test report** issue
  template asks for the same fields. The README's Tested on and the setup guide link the page.

Based on Project Maya v1.1.90 (as 1.2.8).

### Saguaro 1.2.8 (2026-12-02)

Based on Project Maya v1.1.90 and Saguaro 1.2.7.

- **The elastic state works with `--kv-streaming`:** the two used to refuse each other (one stderr line switched
  `glm elastic` off when the streamed caches asked for their own VRAM). Now one reservation carries both: the
  resident window's latent rows are the VRAM ring, address space at the load and memory slot by slot as the
  conversation resolves them (the resolve's clock only ever claims a backed slot), and the context's rows are the
  host copy's granules, pinned as written - what a streamed 1M context holds of VRAM follows the conversation,
  not the window plus the context. The split plan prices the ring out of the context budget like every other
  growing region (CPU-checked sizing in `tests/glm_memory_test.cpp`).
- **Qwen3.8: a long prompt that reuses little of its conversation says why:** when a prompt of 50K+ tokens reuses
  less than half of the conversation it was matched against, the log names the longest common prefix and the first
  differing token ids, so a client that rewrites its history shows itself instead of silently re-reading from 0.
  An opt-in `SAGUARO_CKPT_SPREAD=N` (off by default) keeps checkpoints every N tokens back to the start in the
  slot, parked copies and session files, so a divergence re-reads at most ~N; each point is ~118 MB of RAM and of
  session-file space, so it stays off until the log shows where divergences really land.

- **`./saguaro.sh monitor` shows the dashboard on a PC whose Saguaro runs as a service:** its library (Textual) went
  into Saguaro's .venv only when Saguaro was first started in a terminal, so a service-only PC got the plain "top"
  frames; the monitor now puts it in itself from the bundled wheels (offline, as the setup does).
- **AMD cards show their model name:** the page's GPU line read "AMD Radeon" on consumer cards (the driver fills its
  name file only on server cards); it now asks ROCm's own amd-smi (or rocm-smi) once at start, matched by PCI
  address - "AMD Radeon RX 9070 XT".
- **Ling-3.2-air drafts again by default:** with the growing K/V on several GPUs the drafter's own cache was laid
  out past its card's reservation and the load stopped (`could not back the drafter's context-cache start span`),
  so 1.2.6 shipped Ling with drafting off. The card that holds the drafter now reserves its span with the trunk's
  (address space only - memory still follows the conversation), and `--drafting auto` is the default again: on a
  4x Tesla T4 (Maya-S, 131072 context) the engine measured 25.2 tok/s without drafting and 32.0 with it (+27%) and
  keeps it on.
- **Ling-3.2-air on AMD:** `saguaro-ling` builds for ROCm (HIP) and the setup offers Ling on an RDNA 3 / 3.5 / 4 GPU
  on Linux, as the other engines: on an RX 9070 XT (16 GB, 32K context offered) Maya-S read a 2K prompt at
  ~1800 tokens/s and wrote at 37.5 tokens/s ([LING.md](docs/LING.md)).
- **Ling-3.2-air's growing K/V works on AMD:** the RX 9070 XT logged `ling elastic: kv=off (no CUDA virtual memory
  management)` - the growing K/V was CUDA-only, so an AMD card carved the whole `--ctx` cache at the load. It now
  grows on ROCm's own virtual memory in the shapes this card accepted for Hy4, Inkling 2 and GLM (whole 2 MiB
  granules, one allocation each with its handle kept until the give-back, the access grant over the reservation's
  backed prefix from its base, the expert pool giving way granule by granule, a refused grow naming the HIP call
  and its code): a 1M ceiling costs a fresh chat on an RDNA 3 / 3.5 / 4 GPU the same 4,096-position start span it
  costs on NVIDIA, and the setup's fit reads it that way (`SAGUARO_LING_ELASTIC_KV`; an APU keeps the static
  caches, and a ROCm without `hipMemCreate` / `hipMemMap` says so once at the load). Card runs are owed: an AMD
  elastic start and its `kv=on` line, grows across a long read, the give-back freeing VRAM, a refused grow named.
- **Ling-3.2-air on Pascal, second class (Tesla P40 / GTX 10, sm_61):** the last
  Volta-only instructions in the sources it compiles are guarded for a Pascal pass (the Hy4 attention kernels it
  shares are never launched there, a tensor-parallel wait spins plainly) - and `tools/check_pre75.py` covers it;
  the setup takes compute capability 6.1 again (6.0 stays refused).
- **DeepSeek-V4.1 and ERNIE-5.5-Flash take a real mid-answer pause:** `saguaro-ds4` was the last engine the
  server's fair slices and priority preemptions had to cut with a plain STOP - its READY now says `stop pause
  keepread` (`stop pause multi=<n> keepread` beside `--parallel`, where the server tags the lines: `PAUSE <rid>
  [keep]`), as Hy4, Inkling 2 and Ling do. The cut lands at the next token boundary with the conversation kept
  as a STOP already keeps it here - the read stands at its deepest keep point and says it as its DONE's reused,
  the answer at the token it wrote, the restore points and the slot keep untouched - and where it landed is
  said on stderr. `PAUSE keep` (a slice's first cut) is the set-the-prompt-aside ask the default slot keep
  (`SAGUARO_DS4_SLOT_KEEP`) already is. `SAGUARO_DS4_KEEP_READ=0` drops both the read's keep and the words: no
  word promises a cut that would lose what it read, and reads stay uncut as before.
- **GLM-5.3-Flash on AMD's data-centre cards: an opt-in matrix-core prompt attention** (upstream #1048):
  `SAGUARO_GLM_PREFILL_ATTN=mfma` runs the sparse-attention prompt kernel as an MFMA wave64 twin of `wmma2` on
  CDNA3 / CDNA4 (gfx942 / gfx950) - its contributor measured prompts about +28% at 25K tokens on an MI350P. Off
  by default (the FP32 kernel stays), ignored off CDNA, and not bit-exact against the FP32 kernel (FP16 products,
  F32 sums), so it can change answers when enabled. Our gfx1201 never takes it (inert on RDNA).
- **Fix: the GLM DSA indexer compiles for Pascal (sm_60 / 61) again** (upstream #1431) - the HM 3 histogram's
  `__match_any_sync` needs sm_70, and the engine only has to compile below compute capability 8, not run there.
  Saguaro already carried its own fix (the same histogram by shuffles, 9917010d7) and that one stands, so the
  Tesla P40 build of `saguaro-glm` and `saguaro-ling` is unchanged; nothing moves on any other card.
- **Fix: Hy4-Flash compiles on Windows with an AMD card** (upstream #1368): the vision tower's BF16 packing used
  `std::memcpy` in device code where that toolchain wants `__builtin_memcpy`; the Hy4 engine had not built on
  Windows HIP since v1.1.84. NVIDIA and Linux compiles the same line as before; no answers move.
- **Inkling 2 Mini's CPU lane: the NUMA placement covers every model the lane has rows for** (upstream
  9f83b529e) - it used to place only Inkling 2 Small's experts over the nodes, and now a process kept to part
  of the PC's CPUs (taskset, a container's CPU set) gets no placement at all, since its lane cannot sit on every
  node anyway. On by itself on Linux hosts with two or more CPU-owning nodes; `SAGUARO_IK2_LANE_NUMA=0` turns it
  off. The rows and the answers are the same bits either way. The lane's ISA detect grew the test switches of
  the same change: `SAGUARO_IK2_LANE_ROWS=avx` / `scalar` runs the rows in a form below this CPU's best (the
  same answers, a slower CPU's speed), and a Windows build now works the CPU's level out by `__cpuid`.
- **Intel Arc (preview): the setup half** (upstream ca6337556): `--backend intel` on a discrete Arc card (A-series
  or B-series, 8 GB or more; an integrated Intel GPU is refused in words), picked by itself on a first run whose
  only usable GPU is one, the oneAPI compiler and optional oneMKL checks and apt offer, the engine compiled in
  its own `build-sycl` folder, the Monitor's `--bench` and hardware lines naming the Arc card, and an Inkling 2
  Mini Intel config that writes plain decoding and text only. Opt-in: on a PC with an NVIDIA or AMD card nothing
  changes. **The Arc engine's own SYCL kernel port is not in this build yet** - it rides the two engine files the
  merge held (see `REPORT-u90-merge.md`), so `--backend intel` stops in one plain line before anything is
  checked, built or downloaded (Intel Arc is not supported by this version's engines yet) until that port
  lands; the inert build switches (`MAYA_ENABLE_SYCL`), compat headers and the recognition side stay in, and
  the port takes that refusal out when it lands.
- **The chat page's three.js starter idea is a full Neptune scene spec** (upstream b7e4747cf): both idea lists
  share one text, so the shaders reach the model as written. Idea text only - no engine touched.

### Upstream Project Maya v1.1.89 - v1.1.90 taken in (2026-12-02)

- **Taken**: the GLM MFMA prompt attention (#1048, opt-in `SAGUARO_GLM_PREFILL_ATTN=mfma`, off; its
  `tests/hip/glm_prefill_attention` growth came with it), the Pascal DSA-indexer compile fix (#1431 - dev's own
  shuffles port from 1.2.6 stands as the fix, upstream's per-lane atomic left at dev), the Hy4 Windows-HIP
  compile fix (#1368), the ik2 CPU-lane NUMA placement for every lane format and the taskset/container guard
  (9f83b529e, under our `SAGUARO_IK2_LANE_NUMA`), its `SAGUARO_IK2_LANE_ROWS` test switch and MSVC ISA detect,
  the `IK2_TIER_ORDER` "looped" comment line, the Intel Arc intake's inert half (the `MAYA_ENABLE_SYCL` CMake
  block with `maya_sycl_runtime` / `maya-onemkl`, `include/maya/sycl_compat/`, `tests/sycl_compat_test.cpp`,
  `tools/test_setup_intel.py`, setup.py's Intel detection, the Serve's Arc card naming, README / docs / INTEL_ARC
  lines, and the setup's Arc refusal texts minus the engine build - see Known issues), and `docs/SPEEDS.md`'s
  Arc B580 row.
- **Not taken**: the Inkling 2 engine code as it stands stayed ours in full - upstream v1.1.90's ik2 kernel
  work (`src/ik2/ik2_main.cu` and `src/ik2/ik2_kernels.cu`: the recent-experts staging, the work-buffer
  lending, the Intel host-fetch path and the per-type kernel split of 714c47067) lands only as a whole,
  card-checked re-port on top of this tree's engine (elastic pools, Pascal, lane parity, the serve's keep
  words); taking half of it would build a saguaro-ik2 whose plans and kernels disagree. `tests/ik2_kernels_test.cu`
  stays ours for the same reason; `src/ik2/ik2_kernels.cuh` carries the preview's two hunks (the new ggml type ids,
  the MAYA_USE_SYCL `xe_*` hook declarations under our names) - unused by our .cu until the port, harmless for the
  CUDA and HIP builds. The upstream v1.1.89 / v1.1.90 CHANGELOG and
  README release sections stay out (the intake notes here are the house way), and so do
  `tests/ik2_mail_test.cu` and `tools/test_port_portability.py` (long deleted here).

**Known issues**

- **Intel Arc is a setup-side preview only in 1.2.8**: the setup side is in - the Arc card reads, the plain
  lines and the unsupported-shape refusals are there - but the engine it would compile is this tree's
  `saguaro-ik2`, which does not build for SYCL yet (see Not taken). Until the ik2 kernel re-port lands,
  `--backend intel` therefore refuses before anything is checked, built or downloaded, in one plain line:
  Intel Arc is not supported by this version's engines yet (the SYCL port of Inkling 2 Mini's engine is not in
  this build); the recognition and build side stays in place for the port to take the refusal out.
- **MiniMax-M3.1 saves conversations everywhere the other engines do:** `SAGUARO_MM3_SLOT_DIR` was honoured only
  with KV streaming and one conversation at a time; now the resident layout (no streaming, and every `--parallel`
  conversation) saves and restores the same files - the rows go over the bus chunk by chunk, the background park
  copies them on its own stream, and a conversation saved by one layout continues after a start run with the other
  (the cache layout never changes a file's bytes). Refused with a note instead of silence for `--tp` and a DSpark
  drafter loaded ([DIVERGENCE.md](docs/DIVERGENCE.md) item 6).
- **Ling-3.2-air: `<|role_end|>` no longer prints into the answer:** a 12-02 card run (a 270K-token prompt, past the
  trained length) ended its answer with the text of the model's own turn-end marker. The engine stops on that token -
  but it sends it over the wire first, as every engine does, and the server's stop lists had never learned Ling's
  marker. It joins them now: the id, and the text too (a model past its trained length can spell such a marker out
  of ordinary pieces, the case GLM's `<|user|>` has) - the answer ends at the marker and finishes `stop`, and a `<|`
  that is not the marker still reaches the client.
- **Ling-3.2-air answers several conversations at once (`--parallel`, L9):** the last NVIDIA engine without it.
  `READY ... multi=<n>`; every conversation holds its own span of the elastic context cache - its MLA rows, its
  drafter cache, its recurrent states, its rope level and its CUDA graphs (the drafter's pair is laid out per
  conversation too) - on one GPU, and switching is a pointer swap: no cache row moves, a conversation stands where
  its last piece or token left it. `GEN` carries `rid=<id>` and the request's own lines come back tagged
  (`T/PP/DONE/ERR <rid>`); `STOP <rid>` ends one request and `PAUSE <rid> [keep]` cuts it with the solo keep rule
  (a cut read stands at its deepest prefix-matching restore point, the conversation keeps what it wrote). Prompt
  reads go in pieces (`SAGUARO_LING_READ_PIECE`, 4096) between the other conversations' steps, so a long prompt no
  longer holds every answer. The solo path with `--parallel 1` is the loop that ran before, and its PP lines now
  carry the parity pair `new_read=` / `read_ms=` like every other engine's. The setup and the Models page offer it
  where `tools/ling_fit.py`'s `max_parallel` says the card backs the caches beside its expert pool (24 GB class:
  8 conversations at 32K, 3-4 at the full 262K; an 8 GB card at 131K stays at one); the engine says its line and
  refuses `--parallel` above one without the elastic cache, with `--tp` or over a layer split.
- **DeepSeek-V4.1-Flash and ERNIE-5.5-Flash on Pascal, second class (Tesla P40 / GTX 10, sm_61):** `saguaro-ds4`
  builds for sm_61 too - the audit found every sm_70+ instruction in the kernels it compiles already guarded for a
  Pascal pass (the WMMA expert kernels trap below sm_70, the tensor-core attention and indexer kernels, the PDL
  PTX and the `__nanosleep` waits are per-arch), and none of them is ever launched there: `tc_ok`, `attn_v7` /
  `attn_mma` and the indexer's TC / PDL gates read each card's compute capability, so a Pascal card takes the FP32 /
  DP4A kernels and the vision tower its FP16 GEMMs. `tools/check_pre75.py` now reads saguaro-ds4's sources as the
  build gate and the setup takes compute capability 6.1 for DeepSeek and ERNIE (6.0 stays refused; MiniMax's own
  gate stays at Volta); the plain second-class warning says the engine is not measured on a Pascal card yet.

### Saguaro 1.2.7 (2026-12-02)

Based on Project Maya v1.1.88. 1.2.6 with one fix.

- **Qwen3.8-Flash-Next no longer stalls under several conversations with drafting:** when one conversation's K/V
  grew in host memory while another's step was still waiting to commit its drafted tokens, the waiting step lost
  its commit and the engine logged `verify: a deferred window lost its commit graph`; on a 4x Tesla T4 serving
  four coding agents that came 28 times in 40 minutes and the last one left the engine running on one card at
  0.1-0.3 tokens/s until it was reloaded. The waiting step now prepares its commit again when it finds it gone.
- **MiniMax-M3.1-Flash takes a real mid-answer pause:** `saguaro-mm3` was the last engine the server's fair slices
   and priority preemptions had to cut with a plain STOP - its READY now says `stop pause keepread` (`stop pause
   multi=<n> keepread` beside `--parallel`, where the server tags the lines: `PAUSE <rid> [keep]`), as GLM, Hy4,
   Inkling 2 and Ling do. The cut lands at the next token boundary with the conversation kept as a STOP already
   keeps it here - the read stands with the tokens it read and says how far as its DONE's reused (P124j), the
   answer at the token it wrote, the KV streaming and the saved conversations (`SAGUARO_MM3_SLOT_DIR`) untouched -
   and where it landed is said on stderr. `PAUSE keep` (a slice's first cut) is the set-the-prompt-aside ask the
   slot keep already is. Neither keep has a switch on this engine, so the words always ride together and none of
   them promises a cut that would lose what it read.
- **Inkling 2 Mini: a multi-conversation read keeps its prompt** (the a2 parity audit §4's first Inkling gap): under
  `--parallel` only `PAUSE <rid>` kept a half-read prompt - a plain `STOP <rid>` slot_reset the reader, nothing of its
  prompt stood, and the multi READY said `pause` with no `keepread` on purpose. A stopped reader now keeps the rows
  it wrote at its last finished pass, with a snapshot there - the multi read keep `saguaro-ds4` has
  (`SAGUARO_DS4_KEEP_READ`) - so a resumed read of the same prompt is admitted onto them and reads only the rest, and
  the multi READY says `keepread` with the keep on (`SAGUARO_IK2_KEEP_READ=0` drops both the keep and the word;
  `PAUSE <rid>` keeps either way). The server already cut multi reads by the `pause` word alone; the word now says
  what both cut words do.
- **Inkling 2 Mini: `new_read=` / `read_ms=` on its PP lines** (the a2 parity audit §4's "S" item, the fields QFN
  prints and the page's read-rate rows prefer): behind the positional fields, both the solo and the `--parallel`
  read now say this request's own tokens read from where its read started (the reused base never counts) over the
  time its read has actually run - under `--parallel` the pass clock leaves out the waits between passes and the
  other conversations' steps. serve/server.py's `_pp_read_fields` took these for GLM, DeepSeek and MiniMax; an old
  server reads the positional fields exactly as before.
- **GLM-5.3-Flash's elastic contexts on AMD:** the elastic state and the elastic expert pool (SAGUARO_GLM_ELASTIC,
  src/core/glm_multi.cu) were CUDA's virtual memory only, so the AMD configs wrote `SAGUARO_GLM_ELASTIC=0` and a
  big context was carved whole at the load there - against the house rule that a context not in use costs nothing.
  They now grow on ROCm's virtual memory too, in the shape the RX 9070 XT accepted for Hy4-Flash's K / V in 1.2.6
  (whole 2 MiB granule steps, a reservation taken at alignment 0, the access grant from the reservation's base over
  its whole backed prefix where a grow extends that prefix and the grow's own span where it does not, give-backs
  one allocation an unmap, and a refused grow naming the HIP call and its code), behind a configure check like
  hy4's and ik2's (`SAGUARO_GLM_HIP_VMM`); where a ROCm has no `hipMemCreate` / `hipMemMap` the static carve stays.
  The setup stops writing `SAGUARO_GLM_ELASTIC=0` into AMD configs (`tools/test_maya_hip.py` pins the new env);
  the card runs are owed (an AMD elastic-context start, grows across a long read, the give-back freeing VRAM).
- **Hy4-Flash saves conversations with KV streaming, KV spill and a drafter too:** the folder named by
  `HY4_SLOT_DIR` no longer leaves the interesting layouts unsaved - an indexed layer's rows are written by
  position wherever they stand (VRAM, the pinned rows, or the spill tier plus the drive) and read back into
  whatever layout the new start runs, and the file carries the MTP block's rows and mark with the conversation:
  a restored conversation drafts on from the row the save stopped at, and one saved without a drafter re-derives
  what it lacks at the next draft step from the head ring the file carries. Its PP lines carry the other
  engines' `new_read=` / `read_ms=` pair too, so the server takes Hy4's read rate from the engine's own figures
  instead of inferring it.

### Saguaro 1.2.6 (2026-12-02)

Based on Project Maya v1.1.88.

- **The API price fallback refreshes in one step:** `tools/refresh_prices.py` rewrites the shipped price file and the
  server's built-in prices together, and stops on an odd fetch (an output price under the input price, or a move
  of more than 5x) unless `--force` - 1.2.5's release kept the 2026-11 prices because the 2026-12 fetch had one.
- **Hy4-Flash on AMD: the growing K/V maps whole 2 MiB steps** (the RX 9070 XT reports a 4 KiB minimum, so a grow
  mapped less than a page of the cache), a refused grow names the HIP call and its code, and a grow grants access
  to its reservation's whole backed prefix from the reservation's base - the RX 9070 XT then refused the second
  grow's `hipMemSetAccess` (invalid argument) for a range starting flush against the first allocation, a form no
  AMD card in the fleet has ever accepted. With both fixes the growing K/V is **on by default on AMD again** (1.2.5
  kept it whole at the load): on the RX 9070 XT an 8K and a 40K prompt read with no refused grow, and the start no
  longer reserves the whole context. `HY4_KV_VRAM_ELASTIC=0` pins it whole as before.
- **Inkling 2 Mini: the keep-off solo pause word and the server's read promise now agree** (the G9 review's
  MEDIUM, the a2 parity audit's brief 7): solo `saguaro-ik2` always says `pause` and says `keepread` only where
  its keep is real, but the server read keeps_stopped_read from `pause` alone - so with the keep off
  (`SAGUARO_IK2_KEEP=0`, KV-streaming, KV-Q4, or a drafter without `SAGUARO_IK2_DRAFT_SNAP`) a priority cut
  promised a continued read the engine does not keep: its stopped read rewinds to its latest snapshot. Now the
  solo READY words decide: `keepread` gives the read keep, a `stop pause` line without it does not - such solo
  reads run to their end instead of losing what they read (the next request re-reads, as it always really did) -
  while `pause` still cuts answers, which the engine keeps at the token it wrote; a binary predating both words
  keeps P125l's old name rule. Engine behaviour unchanged; serve/test_priority's word matrix and a never-cut
  keep-off read test pin it.
- **ERNIE-5.5-Flash (new model): Baidu's ERNIE-5.5-Flash-Preview runs on the DeepSeek engine** (`saguaro-ds4`,
  upstream PR #1360): peasantsmith's Maya GGUF quants - Maya-XS IQ1_S (65 GB), Maya-S IQ2_XXS (81 GB), Maya-M IQ3_S
  (127 GB of VRAM + RAM) - set up with `--model ERNIE-5.5-Flash` (the quant asked by this PC's memory), indexed in
  place by `tools/ds4/pack_ernie55.py`, rendered by Baidu's own chat renderer (`serve/ernie55_encoding.py`) with the
  ernie5 pre-tokenizer; its own think blocks, tool calls, kept conversations.  Text only, one request at a time.
  **Contexts to 1M on elastic caches, the house rule like every engine:** the six MLA layers' latent rows and the
  indexer's keys (1408 B a layer a position) and the compressed layers' rows are conversation 0's reservations of the
  `DS4_ELASTIC_CONV` pool now - a `--max-context 1048576` costs a short chat nothing at the load, and a conversation
  takes expert slots as it outgrows the pool (`DS4_ELASTIC_TAKE`) and gives them back when it ends; the setup offers
  256K/512K/1M beside the measured 128K, and says plainly that past the model's trained reach the answer is
  extrapolation (the compressed layers run the pack's YaRN, the MLA layers plain RoPE - [ERNIE55.md §4](docs/ERNIE55.md)).
  Measured on an RTX 5070 12 GB with 128 GB of RAM at 128K: decode 17.3-20.4 tokens/s,
  prompts ~280-350; with an AMD card beside the NVIDIA one reading the most-routed experts (opt-in `DS4_ERNIE_RX`:
  an RX 6700's 10 GB hold 2977 experts, 44% of the profile's picks), decode 20.4-21.5 tokens/s
   ([ERNIE55.md](docs/ERNIE55.md), [MODELS.md](docs/MODELS.md)).
**Known issues**

- Ling-3.2-air: drafting is off by default (`--drafting auto` or `mtp` turns it on by hand): with the growing K/V
  on a multi-GPU split the drafter's cache could fall outside its card's reservation and the load stopped. Ling is
  not offered on AMD yet; the setup says so.

### Saguaro 1.2.5 (2026-12-01)

Based on Project Maya v1.1.88. Nothing here changes what a model answers, except
the items marked as such.

**Reliability (Qwen3.8-Flash-Next)**
- **A prompt read that pauses a second time keeps what it read since the first pause.** Under RAM pressure a paused
  conversation could be dropped as already on disk because the stale session file of its previous pause said so (the
  tokens read since the first pause went unwritten, and the next request read them all again - about 16 s lost on the
  reference rig), and a paused conversation could be written to a session file, which silently records a half-read
  chunk as complete. A paused read is now never dropped and never written while its pause is live - its rows ride
  through RAM pressure through any number of pauses - and a read resumed inside its newest paused chunk runs that
  chunk's layers from the saved layer with its own per-layer state: it no longer freezes there and loses the engine
  (a resumed read froze 60 s, and the request came back with 0 tokens). *(changes answers where the bug hit: a
  restored conversation could continue from a half-read chunk treated as read.)*
- **A conversation read that RAM refuses keeps its file** (it was deleted as "unreadable"), answers the request from
  the plain prompt instead of hanging, and is read back on the next turn with more RAM.
- **A parked conversation whose session file is still being written keeps its RAM until that file is complete** -
  the next request no longer reads straight back from disk the conversation it just dropped.
- **The host K/V race that could end a long conversation is closed:** while a conversation's host K/V pools grew
  and gave memory back under pressure, a host copy or a captured graph could be left pointed at a base that had
  just been remapped - one such GPU fault ended a 181K-token conversation on 11-29. Writers and give-backs now
  gate each other per pool, and a graph whose host bases moved is dropped and recaptured instead of replayed: an
  ordinary grow or trim no longer stops the engine. If a fatal fault does land, the engine restarts leaving a
  dump of its silent 512-entry ring of host-K/V moves in the log (SIGUSR1 prints it on a live engine; a run
  with no fault prints nothing new).

**Reliability (every engine)**
- **A fatal crash prints its stack to the engine's log on GLM-5.3-Flash, DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash,
  Hy4-Flash and Inkling 2 Mini too:** the stack print 1.2.4 shipped on Qwen3.8 is shared now, installed before the
  model loads, so a crash can be found from the log instead of only from the fact that the engine died.
- **Three upstream fixes taken in (#1335, #1256, #1371):** GLM-5.3-Flash no longer restores a cancelled short prompt
  from another conversation as its own start (on servers where cancelled reads are common, clear the GLM slot folder
  after the update - a slot written by an affected build can still hold the leaked state); saguaro-hy4 `--tp` no
  longer hangs at its first use or restart; and a two-card pair without peer access times both link paths at the load
  and takes the shorter (upstream: decode 5-8% faster on an asymmetric pair).

**Request priority**
- **Qwen3.8 prompt reads step aside at the next layer:** a read a normal request catches mid-chunk finishes the layer
  it is on, keeps the chunk's rows, and the next request of the same prompt goes on at the saved layer - nothing read
  again. This covers the pipelined and `--batch` reads too: the engine says `layer_pause=1` and only such reads are
  cut; an engine without the word keeps its between-chunk stop and the 5 s grace (left at 5 until the pause covers
  every lane). `SAGUARO_LAYER_PAUSE=0` is the old behaviour.
- **The engines say keepread themselves, and the server believes the word:** MiniMax-M3.1-Flash (solo and
  `--parallel`) and Hy4-Flash announce `keepread` in READY where a STOPPED prompt read keeps what it read, and solo
  Inkling 2 Mini says it only where its keep really stands. The server follows the word instead of guessing by
  engine: Inkling 2 Mini low reads now pause mid-read and resume without re-reading where the engine keeps, and
  where it does not (keep off, KV streaming or Q4, `--parallel`) the server no longer assumes it.
- **A stopped Qwen3.8 batch read keeps what it read:** a batch-slot prompt read cut by priority keeps its read part -
  the engine says `slot_keepread=1` and `BRA <slot> 0 cancel kept=<n>` - and the next request of the same prompt goes
  on from there instead of reading again; the server cuts a QFN batch read for preemption only on an engine that says
  the word (a card run: a follow-up beside a decoding answer reused 6638 of 6659 tokens).
- **Hy4-Flash answers step aside mid-answer:** a low-priority request pauses a Hy4-Flash answer at its next decode
  check and its prompt read at the next chunk gate, keeping the state - READY now says `stop pause keepread` - and
  the conversation goes on from the token it reached.

**Faster follow-ups**
- **A Qwen3.8 follow-up beside a decoding conversation reuses an idle slot's start:** a follow-up admitted to a fresh
  batch slot while another slot of the same conversation sits idle copies that slot's cached tokens instead of
  reading the prompt again - `210 prompt tokens (191 reused) read in 3 ms ... reused from idle slot 0`, where the same
  follow-up read all 210 again in 138 ms before.

**Small machines (16 GB cards, 96 GB or less of RAM)**
- **The expert RAM tier gives way before a conversation is dropped** (automatic; fixes 1.2.4's known issue): under
  host-RAM pressure the engine first trims its own pinned expert tier - coldest experts first, in steps, down to its
  floor, the PCIe registration also unpinned when the engine is idle - and only then, for the remaining shortfall,
  releases parked conversations; never an unsaved one while there is a session folder (it is written first). When
  the RAM is calm the engine takes the hottest trimmed experts back, rate-limited. The swap check now reads
  movement, not the level: a pagefile full of an old storm's memory no longer talks a resident-RAM engine into
  giving its tier away forever (a card run: a 68 GiB tier given away without the host ever improving). The free-RAM
  floor that counts as pressure is 16 GiB or an eighth of the host's RAM, whichever is less (`SAGUARO_PARK_FREE_MIB`
  sets it): a fixed 16 GiB had a 32 GB host give its whole tier away right after the load (Tesla P40: decode -40 %).
- **The memory-lock limit raises itself:** `./saguaro.sh` raises the soft `memlock` limit to the hard one at start,
  and when even the hard limit is under 8 GiB (the smallest fit tier) it says once what to do about it - the
  `limits.conf` line, or `LimitMEMLOCK=infinity`, now in the documented systemd unit too. The engine's lock-failure
  line names the limit it hit (64 KiB / 8 GiB / unlimited) and how many GiB of experts stayed pageable, instead of
  just "mlock failed (raise ulimit -l)".
- A park, save or restore of a conversation waits only for the GPU work of its own streams (single-card shapes);
  the whole-device wait stays only where the layout needs it.

**Apple Silicon (Qwen3.8-Flash-Next)**
- **Conversations keep on Metal:** the per-turn save, parking, the exit save and the restore on resume or a restart
  use the decode window's own K/V buffers (1.2.4 saved from buffers Metal had already given back - a crash after
  every reply). Measured on an M2 Max / 32 GB with IQ3_S: alternating conversations reuse 35 and 31 tokens from the
  cache, and a restart restores 48 from disk.
- **macOS memory is read for real** (the kernel's free percentage, swap, compressed bytes), so parking and session
  save/restore - 1.2.4 refused them all ("the available RAM cannot be read") - work; swap counts as pressure only
  when the kernel reports warning or critical, since macOS keeps swap files long after.
- **The Metal window's K/V grows with the conversation** instead of allocating the whole context at load: at a 256K
  ceiling on 32 GB, what was 3.7 GB resident before the first token is now backed page by page as cells are written
  - after a short request the Metal buffers are 6.3 GB instead of 9.9 and the process footprint 14 GB instead of 18
  (16 GB after a 21K-token conversation).
- The Monitor's "What fills the GPU" counts the window's real parts on Metal: the `act` residual on a 32 GB Mac is
  ~2.5 GB, not the whole 5.7 GB it showed before.
- **`--batch` / `--parallel` is refused with one warning, not crash-looped:** on Apple Silicon the QFN engine
  now says once that several conversations at once are not in the Mac build yet and answers one at a time,
  instead of claiming batch slots and dying at the first request; the setup no longer writes `--parallel` into a
  Metal config and says that plainly instead.
- **The Qwen context menu on the Mac stops at the trained 262144:** the Metal window's K/V is lazy, so a bigger
  ceiling would cost nothing at the load - but the window has no YaRN to reach past the trained context with:
  it rotates with its own plain cos/sin table and never reads the resolved rope config, so the NVIDIA / AMD
  engines' past-262144 entries (which just add YaRN args) would change no angle there. The menu stays at 262144
  - the recommendation on a 32 GB Mac stays 32768 - until the Metal engine itself grows the table, and
  `docs/METAL.md` says why.

**Pascal (Qwen3.8-Flash-Next)**
- **The bit-exact speed switches have Pascal twins, all off by default:** `SAGUARO_ATTN_V3` (the INT8 decode
  attention), `SAGUARO_ARGMAX_ROWS_SM61` and `SAGUARO_SM61_Q8ROWS1` now take effect on sm_61 cards (the Tesla P40)
  with the same tokens either way, and sm_61 gets its own defaults table - empty until a P40 sweep measures it
  (`SAGUARO_SM61_DEFAULTS=0` turns it off). A Pascal card runs exactly the code it ran before until a measurement
  says otherwise.
- **engines/qfn's build options are `SAGUARO_*` now, and its Pascal / Volta build needs no flag:** every
  `STRATA_*` option, cache variable and derived define of Strata's own project is renamed (`-DSAGUARO_ENABLE_CUDA`,
  `-DSAGUARO_GGML_DIR`, ... - no aliases: an old `-DSTRATA_X` fails the configure naming its `SAGUARO_X`
  replacement, and a build folder whose cache still holds the old names re-configures from scratch on the next
  start), and naming sm_60/61/70 in `CMAKE_CUDA_ARCHITECTURES` builds them outright: upstream's
  `-DSTRATA_EXPERIMENTAL_SM60` gate is gone, the pre-Turing paths follow the arch list. Target and output names
  (`saguaro-qfn`, the `libstrata_kq*` ABI) and the engine version string are unchanged. The runtime sm_60
  defaults off-switch went the same way: the engine reads `SAGUARO_SM60_PERF` and no longer the old
  `STRATA_SM60_PERF` (a hand-set one has no effect - the setup never wrote it).
- **`SAGUARO_GDN_CHUNK` on a card that cannot launch the chunked kernels is ignored, not fatal:** forcing it
  on a Pascal asked the kernel for 66 KB of dynamic shared memory, past the 48 KB per-block ceiling those cards
  offer - the launch refused and the request died at 0 tokens. The engine now asks the card its own ceiling and
  capability first: where the force cannot run it prints one line saying the switch is not available there and
  answers with the default recurrence. Off, or on a card that can run it, nothing changes.

**GLM-5.3-Flash**
- **The 1M context costs nothing until it is used:** the elastic state is on by default now (`SAGUARO_GLM_ELASTIC`
  unset means on) - the pinned latent cache starts empty and grows a granule at a time as a conversation reaches
  past it, and the prompt chunk no longer shrinks with the ceiling, so a 20K read at 1M ran 0.99x the 32K time with
  0 MiB pinned at the load; the setup's context menu reaches 1048576. `SAGUARO_GLM_ELASTIC=0` (what the AMD configs
  write - the elastic path is CUDA-only) is the old whole-context carve.
- **The dense one-token Q4_K GEMVs run in one persistent launch** (#1413): a decode token's dense projections
  (KDA q / k / v, the attention outputs, the shared experts) go as one launch with the rows through a `cp.async`
  ring, each row's sum through `mv`'s butterfly order, CPU-verified identical to `mv`'s kernels here (author:
  decode 39.8 -> 43.9 tok/s on a CMP 170HX, KL 0 - upstream's shipped reduce mixed the rows of every width but
  16384, so that KL cannot have covered them; this port fixes the mixing, and the sm_80+ A/B + KL/top-token
  check stays owed before the claim is ours).
  It takes a card whose block can hold 163,840 bytes of shared memory - sm_80 / sm_90 / sm_100 data-centre parts;
  T4, P40, V100, RTX 30-50 and AMD keep `mv`'s kernels, and `SAGUARO_GLM_DENSE_MV=0` gives them back everywhere.
  NVIDIA only.

**Hy4-Flash**
- **The K/V grows with what a conversation writes** (CUDA): the streamed host rows pin in 32K-position steps (the
  whole context is address space only, GLM's granule arena) and the VRAM rows live in a reservation that doubles as
  cells are written - the load pins 0 MiB of host rows instead of the whole context's, and the INFO line says the
  ceiling a conversation can reach. `HY4_KV_HOST_ELASTIC=0` / `HY4_KV_VRAM_ELASTIC=0` keep the old whole-context pin.
- **Its native 1M context is offered:** the setup menu and the Models page slider reach 1048576, and the fit, the
  plan and the streaming RAM gate charge one elastic step (32K) instead of the whole context - 131072 and 1M need the
  same bytes at the load and place the same experts; picks past 131072 are marked "not tested yet" until card runs
  say otherwise.
- **Conversations show their cache size:** the engine's INFO line gained `kv_bytes_token` (the rows the streaming pin
  ceiling and the spill regions count, every tensor-parallel copy and the drafter's block included), so serve's
  Right-now rows, the conversation table and the Context panel size a Hy4 conversation's cache instead of showing
  nothing.
- **Offered on AMD now:** the setup offers Hy4-Flash for HIP like DeepSeek's and MiniMax's engines, the engine opens
  the GPU you picked (the RX 9070 XT, not the boot card), and its VRAM plan reserves what HIP actually allocates
  after the experts are placed - a card run loaded the model and answered a 20K and a 78K-token read at 445 tok/s
  reading and 17.3 writing.
- **A choice on AMD, not the recommendation:** the setup's description, the Models-page catalog line and the docs
  now say Hy4-Flash ran there (RX 9070 XT, Maya-S IQ2_S: 19.3 tok/s writing, 377 reading an 8K prompt) and it can be picked;
  Qwen3.8-Flash-Next and Inkling 2 Mini stay the AMD recommendation.
- **The elastic K/V works on AMD and on a single GPU too:** the context ceiling no longer takes VRAM or pins host
  RAM at the load - where the driver refuses the host-pointer attribute the rows' pin opens on a registration proof
  instead, the rows and the pooled keys reserve through ROCm's own virtual memory, and a 1M start that used to pin
  8 GB of host RAM now differs from a 131K one by 73 MiB.

**DeepSeek-V4.1-Flash**
- **The caches grow with the conversation, by default** (where a card can lend them: CUDA virtual memory, one-GPU
  GGUF MXFP4 layers): compressed KV and index keys are backed a granule at a time out of a 256 MiB pool a card
  instead of being sized for the ceiling at the load - memory at the load no longer depends on `--max-context` - and
  in a single-conversation run the pool grows between answer rounds too (an answer the pool can no longer grow ends
  at its length, and the stop says so). `DS4_ELASTIC_CONV=0` is the old whole-cache allocation.
- **A displaced conversation is kept by default:** `SAGUARO_DS4_SLOT_KEEP` was opt-in; now every serve run sets a
  conversation aside when another takes the model and brings it back without reading its prompt again, and the setup
  names `<model>/var/slots` for it (an explicit `0` turns it off).
- **Runs on AMD:** on an RX 9070 XT a GSQ-RCO IQ2_XS GGUF at a 64K context reads 160 / 619 / 1097 tok/s at 2K /
  8K / 32K-token prompts (was 118 / 210 / 200) and answers 14-31 tok/s, with no swapping; on AMD Linux the setup
  writes `--ssd-cache auto` into DeepSeek GGUF configs - the experts neither VRAM nor RAM holds are read around
  the page cache (the engine turns it off where every expert fits in RAM). NVIDIA unchanged.
- **Fix: the prompt stream waits the previous staging copy before reusing the ring** (#1382): with the CPU lane
  on, the host-side wait and the ring-reuse wait could queue in the wrong order and a prefill could sit on a
  staging buffer whose copy had not landed; the order is fixed, and the copied bytes are the same.
- **`pack_gguf --engram` takes a single file, and can replace the tables** (#1386): the DeepSeek single-file
  packer's `--engram` now accepts one `.gguf` as well as a folder, and given one against a quant that already
  holds Engram tables it replaces that quant's own embedding tables (shapes checked, emptied shards dropped) -
  Maya-S's trunk with a smaller IQ4_NL Engram GGUF, for instance.
- **The CPU lane's idle spin reads the clock 256x less often** (#1417): the lane's wait loop asked the vDSO clock
  on every spin, which was a third of the lane's samples in a profile; the deadline is now checked every 256th spin,
  a batch still wakes on the first spin that sees it and the answers are untouched.
- **New opt-in `DS4_EXL3_NT`** (#1428): the EXL3 decode kernels can read their weight tiles as nontemporal loads -
  on gfx11 `slc dlc`: L0/L1 hit-evict, L2 stream, no allocation in the Infinity Cache, so weights a decode step
  reads once stop evicting what the card reads again. `1` the expert windows, `2` the dense GEMVs, `3` both,
  `DS4_EXL3_NT<dev>` for one device; **off** by default and the values loaded are the same, so outputs are
  identical - the 9070 XT numbers are owed before any config turns it on. AMD only.

**MiniMax-M3.1-Flash**
- **Elastic by default:** the index keys start at 32768 positions and take more as a conversation grows (where it
  fits: the virtual-memory API, no `SAGUARO_MM3_IC_STREAM`, no `--tp`), and the streamed host K/V is pinned in steps
  as conversations reach it - one 32768-position step, doubling, whole steps back at a trim - so a
  `--max-context 1048576` costs a short chat nothing. `SAGUARO_MM3_ELASTIC=0` / `SAGUARO_MM3_KV_HOST_ELASTIC=0` keep
  the old whole-context carve.
- **MiniMax-M3.1: a conversation set aside to make room for another parks in the background:** the park runs on pooled background
  threads instead of on the serve thread - the pool is sized to the parks (up to 32 GB, under half the free RAM)
  and touched once when the engine opens, the log now says which path every park took, and a park with no room in
  the pool still saves inline as before. A card run parking a 100K-token conversation while another one answered:
  the answering chat's worst pause 14.5 s -> 7.5 s, and the parked conversation came back with 100033 tokens
  reused.
- **Runs on AMD:** Maya-S at a 16K context on an RX 9070 XT reads 69 / 118 tok/s (was 45 / 45) and answers 5.5
  tok/s (was ~4.1), without the system swapping the pinned expert pool: RAM headroom is kept beside the pool, the
  pool is registered rather than allocated, and the experts it leaves to the files are read unbuffered and evicted
  after use. NVIDIA unchanged.

**Inkling 2 Mini**
- **A big ceiling no longer costs every expert:** where the full-attention cache for a 256K ceiling would crowd
  every expert out of VRAM (one card, resident path), the cache is laid out for a start step (32K,
  `SAGUARO_IK2_KV_START`) and the experts keep the freed VRAM; the conversation ceiling announced and enforced is
  that start step until the cache can grow into the ceiling, and the setup says so ("the cache is laid out for 32K
  of the 256K ceiling").
- **The cache grows past that start step:** as a conversation reaches past the 32K step the K/V pools grow toward the
  ceiling in whole VMM units, and where the card is short of room the expert tier gives way first - coldest experts
  demoted to host RAM, their VRAM handed back to the cache - and a trim returns whole chunks (a card run: a 60K
  growth read answered, 299 experts demoted, 1 GiB returned).
- An offload-path start preloads its VRAM expert tier at the load, so the first requests no longer fetch every
  cold expert from the host.
- **Fix: the two-GPU split stops pinning the other card's experts** (#1381): the host pin pass now plans the
  `--gpus 2` split before it pins, so the experts that stay on GPU 1 are never pinned in host RAM beside them -
  the pinned-expert figure at the load drops by GPU 1's share; the same bytes, read from the card that holds
  them, and the same answers.
- **"minimal" effort thinks a little (0.1), not not at all:** Inkling 2's own template has a `minimal` level of its
  own (thinking effort `0.1`); the server read every word without a number as thinking off, so `reasoning_effort:
  "minimal"` rendered as `none` (0.0) and the model answered without thinking. `minimal` now reaches its template as
  its own 0.1. *(changes answers: a request set to `minimal` now thinks before it answers.)*

**Server, Monitor and tools**
- **The server answers only the networks you allow:** the new `"allow"` setting (config key, `--allow`,
  `SAGUARO_ALLOW`) takes addresses or CIDR networks; every other client is closed before a byte is read and logged
  once. Your own PC (loopback) is always let in; behind llama-swap on the same machine, filter at the proxy.
- **Settings > Network** edits that list live - validated exactly as at start-up, applied to new connections at
  once, saved into the run config, and it cannot lock the page out - together with the low-priority idle grace
  (0-3600 s, default 5; the new config key `priority_idle_s`).
- **A key can give its requests a priority:** an `"api_key"` entry may now be an object `{"key": "...",
  "priority": "low", "max_priority": "low", "name": "agents"}` - the level its requests run at when they name none, a
  ceiling they cannot be asked past, and a name the logs and the Monitor call it (never the key). The level a request
  runs at now comes from the body, then the header, then the key, then the run config, then normal, with the key's
  `max_priority` capping the result - hand an agent a low, capped key and it cannot step your own work aside. A plain
  string key is unchanged; the web app's own chats are unaffected unless the browser sends a key that has a priority.
- **The "where the experts live" card fills on every path and tells the true tiers:** the expert stats line now
  prints in the pipelined solo decode loop too (the card stayed empty), RAM is what the resident tier holds *now*
  (its trims and the adaptive tier's exchanges follow), and the SSD figure counts the experts that live in the
  files - `--resident-budget-gib 11` over an 83.6 GB IQ3_S set says 11 GiB in RAM and the rest on the SSD instead
  of "no SSD tier by design".
- `"open_browser": false` in a config (or `SAGUARO_NO_BROWSER=1`) keeps the browser from opening on start.
- **The web Monitor is rebuilt:** a Throughput card whose numbers hold their width, a Now card that keeps one layout
  whether one or many chats run, the Conversations and Requests tables fixed with priority and flags columns, the
  GPUs as one table over a six-tile System strip, Context and Experts cards with legends and the explanations folded
  away, and a per-conversation priority you set from the page (the H/N/L badge is now a three-way control).
- **A conversation's priority takes effect where it stands, and the chat has the control too:** the same H/N/L
  control sits in the chat's header (keyed by the conversation the server names in its own answer stream, so the
  chat shows what the server says), a turn that is still WAITING moves in the queue the moment its row is set - a
  queued turn raised to `high` goes in front of the normals that arrived before it, and pushed to `low` falls back
  behind them - an answer being written keeps its place and takes the new level at its next pause point, and a key
  cannot raise a conversation above its own `max_priority`: the answer carries the level it was allowed with
  `"capped": true` and both controls say why the badge did not move.
- **`./saguaro.sh monitor` (alias `stats`) - the Monitor in your terminal:** the dashboard's Monitor figures - the speeds with their
  history graphs, what is running right now, the conversations, the GPUs, the experts tiers, the context - refreshed
  once a second from the server's own `/health` and `/metrics`, so it never wakes an unloaded model; truecolor / 256 /
  16 / no-colour ladders, braille, block or ASCII graphs, a VT100 mode for plain terminals, keys for the sections, and
  `--once` / `--plain` frames for scripts and logs (`saguaro.py --monitor` / `--stats` and the Windows launcher route to it too; on a
  llama-swap host point it at the engine's own port).
- **The terminal Monitor's Context row keeps its columns when nothing is parked:** the parked slot reads a clean fixed-width
  `0 parked` instead of `- parked ×-`.
- **The console screens wear our desert colours, and `./saguaro.sh monitor` opens the dashboard:** the setup's screens
  (questions, compiling, downloading, the dashboard, the log) took the web app's dark desert tokens - saguaro green,
  the logo's sunset gradient, one palette module with no Maya hex left - and `monitor` now opens Saguaro's own
  dashboard screen attached to a running server (the same boxes, the same one-second `/metrics` poll, and the web
  Monitor's sections: per-chat against engine-total speeds, NOW per request with its priority, the Conversations and
  Requests tables for parallel contexts, the Context card), q quits; the plain frames stay for `--once`, `--plain`,
  `--vt100` and where Textual is not installed. *(docs/MONITOR.md)*
- **The console dashboard's info box names the model:** the card above the boxes led with the quant
  ("Model: UD-Q4_K_XL · 1024K context" - the attached Monitor passed its quant as the label), where the web Monitor's
  header says the model's own name first: it now reads "Qwen3.8 Flash Next · UD-Q4_K_XL · 1M context" -
  `/health`'s `model_name_pretty`, the quant exactly as the server named it, and the context in the web app's words
  (1048576 is "1M", never "1024K"). The setup's own card keeps its config label ("MiniMax M3.1 · Maya-XS"), which
  already says both parts. *(docs/MONITOR.md)*
- **The dashboard's Conversations table spells its priority out:** the column showed the web badge's letter
  ("N", and "–" for an idle row), which is a tooltip on the page and a riddle in a terminal - it now says
  **High / Normal / Low** in a fixed eight-cell column (the dot for a level set on the conversation stays, and so does
  the dash for a row that carries none), and the column is headed PRIORITY. NOW and the Recent requests table keep the
  compact badge the web shows there. *(docs/MONITOR.md)*
- **GLM, DeepSeek and MiniMax now report the request's own read progress:** their prompt-read lines carry
  Qwen3.8's `new_read=` / `read_ms=` - this read's own tokens over its own running time - and the server takes
  those for the conversation's read rate and clock instead of inferring them from the position fields; an engine
  without the fields keeps the old fallback, and Hy4-Flash and Inkling 2 print no such fields, so they are
  unchanged.
- **The end-of-thinking rule needs the end-of-thinking token:** a DeepSeek-shaped prompt on a tokenizer that
  names no `</think>` token was made to close its reasoning only on that token - one the engine could never
  send - so the reasoning never closed and the request came back as the think-stop note with the answer sitting
  unread inside the reasoning. The token-only rule now applies only where the vocabulary has the token; there
  the text `</think>` closes the reasoning again. Packs whose tokenizer names the token (every real one so far)
  behave exactly as before.
- **Opening or reloading the web page no longer wakes an unloaded model behind llama-swap:** the Models page
  listed models through `/v1/models`, a model-routed path llama-swap starts a model for; it now reads
  llama-swap's own model list, and every request the page makes at load or on a timer waits for the model to be
  up.
- **The web page's chat view no longer throws on a late scroll:** a scroll queued while the chat was on screen
  could land after the page had switched to another view and unmounted it, and the handler tripped over its
  gone view (the console error also reddened the page-load release check). The handler is guarded now.
- **A model that fails to load now tells the supervisor why:** the failed-load health page set its
  failure-seen flag before writing its answer, and under a supervisor (llama-swap) the stop that flag wakes tore
  that very answer mid-write - the supervisor saw a cut poll, then a closed port, and never the failure. The
  answer is written first and the flag set after; the failed page answers until it ends.
- **`--bench --compare` works for QFN again:** the other commit's QFN engine now builds with this build's settings
  in the folder that engine actually lives in, and both sides of an A/B start from one engine command - so a
  batch-vs-solo pair can no longer read as a speed difference between the commits (one such pair faked -25.9 %
  decode).
- **The terminal Monitor's columns never shift:** a state word changing (Thinking, 8 cells, to **Tool call**, 9) or a
  number growing moved every column after it, because a column took the width of whatever stood in it and the header
  used other widths still. Every table's column now has one fixed width - the longest value it can ever hold (state
  words, High/Normal/Low, #ID to five digits, context to "10.0M", cache "999.9 GB", took "99:59:59") - pad, and a
  value that could still grow takes a k/M suffix rather than widening; the conversation's words are the one column
  that flexes, and they are filled to their cell, so the header and every row share the same grid at any width and
  the 80-column fold holds. The same fixed fields hold the Throughput card's numbers (the big digits - past 999.9
  with a k suffix, so twelve chats of a fast small model read 1.2k rather than a wrong 999.9 - its DECODE and
  PREFILL lines and the four KPIs: 9.9 -> 100 -> 1,234 never changes a line's length) and the GPUs and Recent
  requests tables' numeric columns; a box too narrow for a table's whole fixed set (Rich counts each cell plus
  the padding beside it) gives up whole columns - Recent requests its API and Prefill, the GPUs table its Load
  bar - rather than show its own numbers as "…", and a duration or counter past its field's top reads the top
  ("99:59:59", "99+"). *(docs/MONITOR.md)*
- **Fix: a GLM tool call that smuggles serialized tool markup through is rejected** (#1412): a call that hides
  `<arg_key>` / `<arg_value>` text inside a parameter its tool's schema does not declare made the client receive a
  broken arguments object; the request now fails with a 400 (an error chunk on a stream) naming the field, and a
  quoted `<arg_key>` inside a declared parameter's value stays ordinary text, as before. OpenAI and web API calls
  under the GLM template, where the schema does not open extra properties; other templates and open schemas
  unchanged.

**Upstream (Project Maya v1.1.88)**
- **GLM-5.3-Flash with part of the model in RAM: about 8% faster decode** (#1347, upstream's `--bench` Maya-S on one
  GPU): when an expert's move to RAM has not landed yet, a missing spare now waits for that demotion instead of
  demoting another resident at every boundary - the VRAM tier no longer churns a slot a refill at a time. On such a
  layout the answers can differ from before (more experts stay in VRAM), and they are the same from run to run;
  where every expert is in VRAM nothing changes. On our 4x Tesla T4 (Maya-L IQ3_S, part of it in RAM) decode
  measured the same within noise (16.2 vs 16.1 tok/s, two loads each). *(Answers change with part of GLM in RAM.)*
- **GLM-5.3-Flash with the DFlash2 drafter (NVIDIA): the other layers keep their CUDA graphs** (#1403). Loading the
  drafter used to switch the graphs off for every layer; now only the layers the drafter captures launch directly.
  The answers are the same with the graphs on or off; `SAGUARO_GLM_KDA_GRAPH=0` switches them off.
- **GLM on Windows with an NVIDIA card: the RAM tier's pinning limit is worked out from Windows' own budget for the
  process** (#1366) - on an RTX 3090 the first refused pin left the device unusable and GLM could not start with the
  automatic RAM tier. We have no Windows PC with an NVIDIA card to run it on; and the tier's cap machinery, which
  our tree had been missing since its GLM branch, lands again with this intake (below).
- **New opt-ins, all off by default.** `SAGUARO_GLM_DFLASH_GPU_STAGE=1` keeps the DFlash2 drafter's trunk-feature
  staging in VRAM instead of RAM - it takes some VRAM, so answers can differ where part of the model is in RAM
  (#1424); `SAGUARO_GLM_WIN_CPU_MERGE=1`, for one-socket PCs with DFlash2, reads a drafting window's repeated CPU-lane
  experts once instead of once a token, with the same answers (#1426); `SAGUARO_GLM_WIN_ALLCPU_MAX_T=<T>` sends the
  RAM-tier experts of short drafting windows to the CPU and can change answers; `SAGUARO_GLM_WIN_STAGGER_MIN_T=<T>`
  sets the smallest drafting window that is staggered (default 2: the behaviour does not move) (#1426).
- **GLM-5.3-Flash on several GPUs: the prompt prestage of a part stays opt-in** (`SAGUARO_GLM_PRESTAGE`, default 0 on
  a split) - upstream shipped prestage-by-default mid-release and reverted it within v1.1.88, so what lands here is
  v1.1.87's behaviour: nothing changes for you.
- **EXL3 packs: the sm_120 (RTX 50) GPU kernels gained their own shared-memory layout and block counts, and
  `SAGUARO_EXL3_WIN_TOK=1` (opt-in) specializes the drafting-window kernels to 2 or 4 tokens on CUDA** (#1423). The
  same per-token arithmetic; nothing moves on the T4s and V100s, which keep the legacy kernels.
- **EXL3 at 4 bpw: a new CPU kernel for CPUs with AVX-512 VNNI and VBMI2, on by default there** - bit for bit the
  same results as the path it replaces; `SAGUARO_EXL3_NO_VBMI2=1` goes back (#1422). Our Xeon hosts have no AVX-512,
  so nothing changes on them.
- **DeepSeek on two GPUs (`--tp 2`, NVIDIA): opt-in `SAGUARO_DS4_PEER_VMM=1`** grants the pair's peer buffers to the
  partner per allocation instead of mapping the whole peer context through its BAR1 - for cards whose BAR1 is smaller
  than the VRAM the engine holds on each (the RTX 4090 D 48 GB case). The same transport and the same sums, so the
  same answers; off by default, and we have no such card to run it on (#1238).
- **Fix: DeepSeek read a whole prompt again after a stopped read** (#1272): a prompt that continues the state now
  takes back a kept conversation when that conversation covers clearly more of the prompt (a 597K-token conversation
  that had to re-read 590K tokens).
- **DeepSeek: a redundant routing-table zeroing at start is skipped**, with the same answers (#1375 - upstream's own
  revert of it at v1.1.86 is itself reverted: it lands now).
- **Fix: Inkling 2 on Windows kept only its first saved list of the most-used experts** - the learned scores file is
  now written at every round (Windows' rename does not replace an existing file), so the experts kept in VRAM follow
  your own use. Linux: the same text only.
- **For testers:** `tools/ci` holds the quick check of a test box - one load, three fixed greedy requests, and the
  answers' token hashes, to compare two builds (`check.sh`, `t1.py`; README inside).

**Upstream (Project Maya v1.1.87)**
- **The dashboard stopped offering an update you already installed** (#1411): the update check now asks git whether
  this folder already holds the release's tag, so a release whose `VERSION` file was left at the one before (upstream
  v1.1.86's) is not offered again after every update - each click used to load the model over.
- **Inkling 2 on several GPUs: a short prompt starts sooner.** A prompt of 9 to 64 tokens now reads its experts
  through every GPU as a longer one already did; on three V100s a 21-token prompt lost about 1.7 s carrying the other
  cards' experts and the host's through GPU 0's link alone. The same bits, and `SAGUARO_IK2_PFX_SHORT=0` gives the
  old single-link path back.
- **Inkling 2 on several GPUs: the Monitor's numbers are true.** VRAM hit, *From RAM* and the decode figure with
  drafting on read 100% and 0 there, because a pick another card took from RAM counted as held; GPU 0's memory line
  is now listed part by part - weights, K/V in VRAM and in RAM, the work buffers, the prompt pass, the drafter by
  name, the verify window - and a card with no CPU lane says so on the *On the CPU* tile.
- **Inkling 2: a Q8_0 drafter keeps its 8 bits on Volta too** (its blocks were expanded to 16 there), so it takes
  less VRAM and more experts fit beside it, with the same answers.
- **Inkling 2's `--drafting auto` measures once again after an update**: its remembered line names the engine build
  that measured it, so a choice made by an older release is not reused for a path this one made faster. The other
  builds' lines stay, so each finds its own again.
- **Fix: a crash at load on builds made with gcc 13** (#1416): the DeepSeek CPU lane's form check walked a small
  list that had gone out of scope; the lists are named arrays now.
- **Fix: a GLM answer that quotes `</think>` keeps the quote in its reasoning** (#1407) where the tokenizer has no
  end-of-thinking token - everywhere else that token closes the reasoning, as 1.2.5 already does.
- **Fix: an Inkling 2 tool result goes back under its tool's name.** The template writes a result's header as
  `<|message_tool|>NAME`; the OpenAI and Anthropic adapters pass a call's `id`, a result's `tool_call_id`
  (Anthropic's `tool_use_id`) and a tool message's `name` to it now, where they kept them for other models only - a
  nameless result was why the turn after a tool call could come back empty (#1395). *(changes answers: the turn
  after a tool call is now prompted with its result's tool name.)*
- **Docs:** running on selected GPUs under ROCm (#1408): `docs/ROCM-DEVICE-ALLOWLIST.md`. Not taken: upstream's
  `DS4_ARENA_THP` row (#1391) - this DeepSeek engine asks the arena for huge pages under `DS4_COPY_THP` already, so
  the row would document a switch that does nothing here.

**Upstream (Project Maya v1.1.85 - v1.1.86)**
- **Taken in** - the full list is in the section below: Inkling 2 Mini's engine work (the split over three to eight
  GPUs, the split's misses over every card's link, the prompt's prefix passes, the drafter borrow, the prompt
  pass sizing from the measured room, the hot expert cache), its Small-sized file set's download and name tables
  (the setup entry is 1.2.6), glm-dsa's one-pass indexer kernels behind the sm_80-and-up gate, DeepSeek's CPU-lane
  job split and CPU order, and the server's thinking-note and streaming tool-call fixes. Not taken: the peer-direct
  signal ring, the session cache and a few opt-in settings - listed in the section below.

**Upstream (Project Maya v1.1.79 - v1.1.84)**
- **Taken in** - the full list is in the section below: faster matrix-vector kernels with the same answers
  (Hy4-Flash decodes about 9% faster on NVIDIA), the Ling-3.2-air engine's files arrive (not yet a model you can pick: its setup and Models-page
  wiring is 1.2.6), GLM's `--prefill auto` retries against the measured expert pool, and a `--tp` pair of identical
  GPUs pairs even when the boot card reports a few MiB less.

**Docs**
- The README is a short front page (448 -> 147 lines): the speed tables, the long usage and troubleshooting walks,
  and the quality/quant-picking guidance moved to `docs/BENCHMARKS.md`, `docs/USING.md`, `docs/TROUBLESHOOTING.md`
  and `docs/MODELS.md`; stale links follow the `AMD_MAYA.md` -> `AMD_SAGUARO.md` rename.
- **`docs/SPEEDS.md` and `docs/BENCHMARKS.md` gained our own `--bench` figures** (clocks locked as served):
  DeepSeek-V4.1 GSQ-RCO IQ2_XS 21.1 tok/s writing / 382 reading and MiniMax-M3.1 Maya-S 7.7 / 191 on 4 x T4, and
  Qwen3.8-Flash-Next UD-Q4_K_XL 25.6 / 721 on 2 x T4 and 20.6 / 725 on one T4; on the RX 9070 XT, DeepSeek-V4.1
  GSQ-RCO IQ2_XS 14.6 / 729 and MiniMax-M3.1 Maya-S 5.0 / 113.

**Known issues**

*Carried from 1.2.4 - fixed in this draft:* a parked conversation dropped before the expert RAM tier gives way (the
tier gives way first now); Apple Silicon "builds but is not ready" for Qwen3.8-Flash-Next (sessions keep on Metal
now, as above - GLM's experimental `maya-metal` Mac build is unchanged); on AMD (HIP) GLM-5.3's latent cache was
pinned whole at load (2.8 GB at 262K) - it starts empty now (0 MiB at 32K and 262K, RX 9070 XT).

- On AMD, Hy4-Flash reserves its K/V for the whole context at the load: the growing K/V (`HY4_KV_VRAM_ELASTIC=1`)
  refused prompts past about 6K tokens on a 16 GB RX 9070 XT, so it is off on AMD by default until that is fixed.

*Still open from 1.2.4:*
- A stop or restart during a long prompt read waits for the current chunk; on slower cards (Pascal) that can pass
  the 15 s grace and the engine is then killed instead of quitting (the conversations are saved first).
- Under `--batch`, a follow-up that arrives while another conversation is answering can be read again in full.
- A low-priority prompt read already in progress finishes its current chunk - on Qwen3.8, its current layer -
  before stepping aside.

*Open in this draft:*
- After a give-away that trimmed deep, the GPU-registered expert prefix is not re-registered until a restart: the
  PCIe share of the tier stays at the trim frontier until the engine is restarted.
- Restoring a parked conversation can intermittently bring back the wrong pooled indexer rows (a restore-side race
  in the elastic K/V pools, pre-existing); the conversation-snapshot test catches it intermittently.
- The fatal-crash stack print is Linux-only, as it was on Qwen3.8; the Mac and Windows engines leave the default
  behaviour.

### Saguaro 1.2.4 (2026-11-28)

Based on Project Maya v1.1.78. Tested in real use for two days on three machines before release: 4 x Tesla T4
(Linux, CUDA), an RX 9070 XT (Linux, ROCm/HIP) and a Tesla P40 + GTX 1080 (Linux, CUDA, Pascal). Update recommended:
it fixes engine crashes under long agent conversations.

**Reliability (Qwen3.8-Flash-Next)**
- **No more engine crashes under long, growing conversations:** fixed a double release of GPU memory chunks when a
  conversation's context grew (the hourly crashes on 16 GB cards), a host-memory trim that unmapped memory the GPU still
  used, a race in the live VRAM map, a batch slot that grew its GPU ring but not its host copy (a later read was then
  refused), and a crash at exit after the experts were released.
- **A refused prompt read fails only its own request:** when a conversation's next read cannot be backed (out of memory),
  that request gets an error and can be retried; the engine keeps running and serving the others. Before, the engine
  exited and restarted (a minute or two of downtime, the conversations in memory lost).
- **A verify step that hangs ends its request, not the engine:** the engine leaves on its own instead of waiting for a
  SIGKILL.
- **A fatal crash prints its stack to the engine's log**, so it can be found.

**Faster follow-ups**
- **Qwen3.8 reuses its last answer:** the web chat sends each answer's reasoning back with the history, so the next
  message continues from the engine's cache instead of reading the whole last answer again (a 14K-token answer: about
  30 s saved before the next reply starts).

**Request priority on every engine**
- `"priority": "low"` requests (agents, background jobs) step aside for normal ones on every engine - mid-answer and,
  on GLM, DeepSeek, MiniMax and Hy4-Flash, mid-prompt-read - and resume without reading again. The idle grace before a
  low request starts or resumes is now 5 s (was 30).

**Small machines (16 GB cards, 96 GB or less of RAM)**
- Memory-pressure rules: the expert RAM tier gives memory back before the system swaps, a conversation that cannot be
  kept in RAM is written to disk instead, and context memory is pinned in steps as a conversation grows (automatic -
  no setting).
- GLM-5.3: its latent cache and small buffers grow as they are written instead of being sized for the full context at
  load (CUDA; see Known issues for AMD).
- The setup recommends the largest Qwen3.8-Flash-Next quant that fits (UD-Q4_K_XL, IQ3_S, Coder IQ1_M) and, on an
  existing install, uses the model folder it already has instead of downloading again.

**Monitor and tools**
- The prompt-read rate on the Monitor is the true rate (tokens read since the read started / its time; peaks over 5 s).
- A bounded shutdown: every wait logged, at most `SAGUARO_SHUTDOWN_S` (15 s) for the server and `--session-dir-exit-s`
  (10 s) for the exit save.
- `saguaro.py --bench` also measures several answers at once. API price comparisons from OpenRouter (off by default:
  nothing leaves the machine unless you turn it on). Turbo is never applied to an API request that did not ask for it.
- Release checks: memory at load must not depend on `--max-context`, a headless page-load check, a task-score runner
  for quant quality.

**Known issues**
- A stop or restart during a long prompt read waits for the current chunk to finish; on slower cards (Pascal) that can
  pass the 15 s grace and the engine is then killed instead of quitting (the conversations are saved first).
- On a host short of RAM, a parked conversation can be dropped (it is written to disk) before the expert RAM tier gives
  way; on AMD (HIP) GLM-5.3's latent cache is still pinned whole at load (2.8 GB at 262K).
- Under `--batch`, a follow-up that arrives while another conversation is answering can be read again in full.
- A low-priority prompt read already in progress finishes its current chunk before stepping aside.
- Apple Silicon (Metal) builds but is not ready: macOS support comes in 1.2.5.

### Saguaro 1.2.3 (2026-11-26)

Based on Project Maya v1.1.78. A fix release: update now if you run Saguaro on Python 3.12 (Ubuntu 24.04's).

- **A stopped answer stops the engine at once on every Python:** on Python 3.12 a Qwen3.8-Flash-Next answer that
  was cut short - its client went away or pressed stop, or (1.2.2) a higher-priority request paused it - was not
  stopped in the engine: it ran on to its token limit, and the next request could receive the end of the previous
  answer as its own. Python 3.13 was not affected. The server now closes the engine's request itself.

### Saguaro 1.2.2 (2026-11-26)

Based on Project Maya v1.1.78.

- **Request priority:** a request can ask for `"priority": "high" | "normal" | "low"` (body field, or the
  `X-Saguaro-Priority` header; a run config's `"priority"` sets the default, otherwise `normal`). High goes first; a normal
  answer steps aside only when a high one is waiting and every place is taken (the last-started normal first). A low request
  runs only while the server is idle: it steps aside, mid-answer or mid-prompt-read, as soon as any normal or high request
  runs or waits, and resumes `SAGUARO_PRIORITY_IDLE_S` (30 s) after the last one ends. A paused request is never dropped or
  timed out: a waiting stream keeps getting keep-alives, and a non-streaming request that waited starts its 200 early and
  sends spaces until its JSON. A request that never waits is answered exactly as before. Behind llama-swap, give an agent its
  own alias with `setParamsByID` (docs/SETTINGS.md).
- **The page is up before the model:** the server answers from its first second; `/health` says `loading` (503) with the
  load's progress, the page shows a loading screen and becomes the app when the model is ready, and a failed load leaves the
  port up with the error and the last config that worked.
- **Config names:** new setups write `saguaro-<model>.json`. Existing `maya-<model>.json` configs are still found and are
  renamed once, with their sidecars and logs, at the next start; a path given by its old name (llama-swap, systemd, a run
  script) keeps working.

### Saguaro 1.2.1 (2026-11-25)

Based on Project Maya v1.1.78.

- **Qwen3.8-Flash-Next (saguaro-qfn):** setup offers 512K and 1M contexts (elastic YaRN) and asks how many answers run at
  once, with one combined cost line; the Settings context slider saves the matching factor. Live Turbo: skip (RAM / SSD,
  only offered where the engine applies it) and drop are per-request, off by default, and the top Turbo button no longer
  turns drop on. The picture reader gets its VRAM back in the low-RAM layout (the loan is its size plus the engine's own
  room). Prompt reading reports its progress about once a second, one figure over all cards. The thinking ends at the
  model's own end token: a quoted `</think>` in it no longer leaks the rest into the answer or loses the tool call.
- **Pascal (Tesla P40 / P100, GTX 10):** the QFN setup's Pascal class, GSQ-RCO quants (IQ3_S, Coder IQ1_M) and measured
  speeds; the setup refuses only what cannot run and says what it scaled down.
- **GLM-5.3-Flash:** the shared CPU lane is left unpinned when it would leave fewer than 4 cores for the GPUs' service
  threads (v1.1.77's pinning cut a 2 x 10-core, 4 x T4 box's decode to less than half; `SAGUARO_GLM_CPU_PIN=1` pins all
  the same). IQ2_XXS / IQ2_S experts to FP16 twice as fast, bit-identical (project-maya PR #1225 by Kanorin-chan).
- **The page:** model names from the server's own fields; the top Turbo button restarts only for what cannot be set live;
  nothing is asked of a model that is off the card behind llama-swap (an open page no longer reloads it); Settings show
  the unloaded state; no engine version strings anywhere; the Monitor's Turbo tags and the read progress fixed.
- **Setup and docs:** one display reserve rule for NVIDIA and AMD; memlock warning; a docs/DIVERGENCE.md register; the
  README's speed tables brought to v1.1.78's and a "Measured on Saguaro" table; an upstream intake is one rename command.
- Project Maya v1.1.76 - v1.1.78 taken in (the Maya Qwen path dropped: QFN runs on saguaro-qfn).
- **Not run on a card in this release:** the Hy4-Flash engine (built and syntax-checked; not run on a card).

### Upstream Project Maya v1.1.88 taken in (2026-12-01)

- **GLM** (`src/core/glm_fast_path.cu`, `glm_memory.hpp`, `glm_window.cu`, `glm_dflash.cu`, reconciled as U88 with our
  elastic, Turbo and NUMA work): the spare's demotion wait (#1347), the per-layer capture gate so DFlash2's non-capture
  layers keep their CUDA graphs (#1403), the Windows pinning budget (#1366: `pin_probe_limit` / `pin_plan_over_budget`)
  - and with them the pin-cap family our tree had been missing since its GLM branch (g6) was reconciled with upstream:
  `pin_cap_room`, `pin_cap_before_pool`, `pin_left_since`, `pin_cap_share`, `apu_shared_margin`, `drain_of`,
  `drain_reads_vram` and the `glmfast::` pre-pool cap measurement (their users came back with the merge; their CPU-only
  checks, which upstream's `tests/glm_memory_test.cpp` covers, pass here again). `SAGUARO_GLM_WIN_CPU_MERGE` /
  `_WIN_ALLCPU_MAX_T` / `_WIN_STAGGER_MIN_T` (#1426) and `SAGUARO_GLM_DFLASH_GPU_STAGE` (#1424) are in, all off by
  default; the stagger's minimum reads our `SAGUARO_GLM_WIN_STAGGER` switch, not upstream's measured-`auto` mode, which
  our branch does not carry. Upstream's `glmknob` request-knob registry is not in our tree, so the graphs gate keeps our
  per-sequence Turbo key instead of `GraphsOff` / `PromoteMin`, and the window's held-route test keeps its no-helper-
  link form.
- **DeepSeek** (`src/ds4/`): the peer-VMM allocator `src/ds4/ds4_peer_vmm.hpp` with `SAGUARO_DS4_PEER_VMM` (#1238), the
  stopped-read conversation take-back (#1272, adapted: this serve has no per-request ablation or `cold=`), and the
  startup zeroing skip (#1375) - `dalloc` takes upstream's `DeviceInit` and keeps our `rd_sync_note`. The `DS4_AR_P2P`
  doc section came back with upstream's AMD (#809) sentence and the `DS4_PEER_AR_PROBE_MS` row, which an earlier
  resolution had dropped while the switches themselves stayed live.
- **EXL3**: the sm_120 kernels and `SAGUARO_EXL3_WIN_TOK` (#1423) and the bit-exact AVX-512 VBMI2 CPU rows with
  `SAGUARO_EXL3_NO_VBMI2` (#1422).
- **Inkling 2**: the Windows hot-scores rewrite fix; a comment's figure out (`ik2_main.cu`, 5 lines).
- **tools/ci**: the T1 quick check (`check.sh`, `t1.py`, `prompt2k.txt`, README), renamed for Saguaro - the configs it
  reads are `saguaro-*.json`, the engine names `saguaro-*` (the old ones still map), results under `~/saguaro-ci`.
- **Not taken**: the GLM expert-helper link window and the multi-window measurement path in the held-route test (this
  tree carries no `glmknob` and no hlink); the `MAYA_DS4_*` doc rows for switches our engine never read
  (`DS4_COPY_ROOM`, `DS4_CPU_SPLIT_COLS`, `DS4_CPU_W16`, `EXL3_AVX2_SHUF` - their code never survived our earlier
  intakes, see the report); upstream's own `## v1.1.88` CHANGELOG section; `VERSION` stays `1.2.5-dev`.

### Upstream Project Maya v1.1.87 taken in (2026-12-01)

- **Inkling 2** (`src/ik2`, reconciled as U87 with our 1.2.5 offload, elastic K/V and `--tp` work): a prompt pass of
  more tokens than a verify window takes the prefix-pass split (`pfx_plan`, `PfxPass` in `forward`), so a short prompt
  on the split reads its experts through every GPU (`SAGUARO_IK2_PFX_SHORT=0` for the old path); the STAT counters fold
  the peers' and the part mode's own RAM fetches into GPU 0's (`off_now`), print every 32 tokens with drafting on as
  well, and take no rate from a reading microseconds after the last; the load measures each device's parts
  (`VramParts`) and the VRAM line gains `kv_ram=` / `act=` / `prompt=` / `drafter=` / `window=`, INFO gains `lane=`;
  an expert pinned late copies its pinned pieces (`pin_edge`); `--drafting auto`'s remembered choice is its engine
  build's (`ik2_draft_key.hpp` + `maya_build_id.h`, its own line read and no other build's); a Q8_0 drafter's matrices
  stay 8 bits on Volta (`q8_tile` on `mma.m8n8k4`, `ik2_draft.cu`); its kernels test covers 5 and 11 tokens
  (`tests/ik2_kernels_test.cu`, a card test).
- **Server, Monitor and the update check** (`serve/`): `Updater.holds()` (#1411), the parser's `quoted_think_end`
  (#1407, wired to our GLM template alone - the `glm_dsa` half of upstream's condition is not a Saguaro template),
  words after an engine's INFO line without an `=` are not engine facts, the Monitor's Decode figure takes its
  milliseconds from the engine's own line while several chats answer, and the totals strip's two speeds say in their
  tooltip that they are a mean over every request (ours is the wall-clock `read_s` / `decode_s` figure, and the strip
  is ours, so upstream's "overall" wording went into the tooltip rather than the text).
- **DeepSeek**: the CPU lane's form check no longer walks a list that went out of scope (#1416,
  `src/ds4/ds4_lane_parity.cpp` - named arrays and `std::span`; the same pattern was grepped for over `src/`,
  `include/`, `tests/` and `engines/`: no other copy, and the ternary-of-`std::vector` form is not the bug). That file
  is built only by Ling's parity target, which this tree does not build; it passes `g++ -fsyntax-only` both with and
  without `-DMAYA_LING_SWIGLU`.
- **Docs**: `docs/ROCM-DEVICE-ALLOWLIST.md` (#1408), with the service unit and the wording renamed for Saguaro.
- **Not taken**: `MAYA_DS4_ARENA_THP` and its `docs/SETTINGS.md` row (#1391) - this engine's arena asks for huge
  pages under `DS4_COPY_THP` / `DS4_COPY_HUGETLB` already, so the row would document a switch that does nothing here;
  `serve/test_glm_dsa_api.py` stays deleted by path (the glm-dsa serve path stays off, as since U84a), so its
  `lane=` note went with it; Inkling 2 Small's setup entry and Models-page fields stay 1.2.6; upstream's own
  `## v1.1.87` CHANGELOG section does not come into our history (our upstream entries stop at v1.1.50; the intake
  sections above are the record). `e2bae9e38` (#1395, tool-call ids and names) was already ours from the PR intake:
  our adapters and our copy of `serve/test_inkling2_frontend.py` stayed, and upstream's duplicated test class - which
  adds only a `glm_dsa` case this tree has no flag for - was dropped.

- **One break found on the way, fixed here**: the HIP `Range` of `src/ik2/ik2_vmm.hpp` for a ROCm without the virtual
  memory API had no `resv.base` - the field the expert-pool give-way has read since the batch 6 - so `saguaro-ik2` did
  not compile there at all; it built wherever `hipMemCreate` exists, which is every card test we run. The tool that
  found it is `tools/hip_syntax_check.py` (gfx1201), where 81 of the 86 compiles are clean and the five that are not
  are files this tree does not build - `src/ling`'s three, whose include path needs a target there is no target for,
  and `glmd_batch.cu` / `glmd_dec.cu`, whose glm-dsa headers were dropped by path in M1; all five fail the same way on
  the commit before this intake.

### Upstream Project Maya v1.1.85 - v1.1.86 taken in (2026-11-30)

- **Inkling 2 Mini's engine** (`src/ik2`, reconciled as U85 with our 1.2.5 offload and lane work): `--gpus N` for
  three to eight GPUs (each card takes the next experts of the profile's order, a token's MoE goes to every card
  at once, the same greedy tokens as one card), the split's misses served over every card's link, the prompt's
  prefix passes (`IK2_PFX`, the layer-major reads for the 594B model), the drafter borrow (`SAGUARO_IK2_BORROW`),
  the prompt pass size from GPU 0's measured room (`T_sup`), per-card VRAM caps (`SAGUARO_IK2_VRAM_GB1..8`), the
  hot expert cache and its calibration file, and the IQ2/IQ1_S-mix kernels for Inkling 2 Small's quant - measured
  answers unchanged on our cards (see the report's test list).
- **Inkling 2 Small**: its files' table (`tools/ik2/download.json`'s "small", 150 GB IQ2_XXS-mix and 129.7 GB
  IQ1_S-mix), its names and file ids (`tools/maya_quants.py`'s IK2_SMALL entries) and its expert-profile file
  (`data/expert-profile-ik2small.bin`) arrive with this intake; its setup entry and fit numbers are 1.2.6 (the
  setup still sets up Mini only), and the Models page shows Mini's one-size layout until then.
- **Not taken** (deferred, in the report): the peer-direct signal ring (`IK2_PEER_DIRECT_SIGNAL` - the mail
  hand-off, code kept only as not-built dead code), the session cache (`IK2_SESSION_CACHE_GB` / `_MIN`), the tier
  order setting (`IK2_TIER_ORDER`) and the offload path's drafting layout it goes with, a few opt-in settings
  (`IK2_ATTN_RDNA`, `IK2_ATTN_S8`, `IK2_BATCH_PREFILL`, `IK2_BLOCK_ROWS`, `IK2_DRAFT_PART`, `IK2_DRAFT_SPLIT`,
  `IK2_PAR_DECODE_PCT`), Inkling-2-Mini's switch to Maya's own Maya-L quant as the setup's file (ours stays
  unsloth's UD-Q4_K_XL and Strata's packs), and upstream's maya.py / Models-catalog layout (our one-server
  `serve/models.py` and `serve/model_pull.py` stay).
- **Server**: the thinking-note rewriter and its streaming tool-call fix (`serve/frontend.py`), the config's
  `inkling_note`, the hidden-think and text-prefill settings (`IK2_HIDDEN_THINK`, `IK2_TEXT_PREFILL`), and the
  no-think serve test (`serve/test_inkling2_nothink.py`).
- **glm-dsa**: the one-pass indexer's kernels (`glm_dsa_indexer.cuh`, `glm_prompt_dsa*.cuh`) arrive behind their
  sm_80-and-up, non-ROCm gate - they never build or run on the Tesla T4s, the V100s or gfx1201, and the path
  stays off for everything else until its Saguaro wiring lands.
- **DeepSeek**: the CPU lane's job split (`SAGUARO_DS4_LANE_JOBS`, #1336) and CPU order
  (`SAGUARO_DS4_CPU_LANE_CPUS`, docs/DS4_CPU_LANE_ORDER.md).
- Upstream's own reverts came in with the merge (Hy4's `attn_combine` and split kernels, DeepSeek's #1375, GLM's
  spare wait and prestage); upstream's multilingual READMEs and its `maya_bench` "facts" stay as we left them.

### Upstream Project Maya v1.1.79 - v1.1.84 taken in (2026-11-28)

- **Faster matrix-vector kernels (#1292 - #1315), the same answers**: Q6_K / Q8_0 GEMVs with 2 rows a warp, the
  aligned-word Q6_K reads and the double-buffered k-steps of the prompt set kernels. The heads-rows kernel stays
  on by default on AMD gfx1100 only (`SAGUARO_IQ_MV_RW`; upstream's Volta default came in nowhere here).
  Saguaro's own multi-activation GEMVs (`DS4_MV_ROWS`,
  `DS4_MV_PACK`) stay what DeepSeek's engine dispatches; the upstream kernels come in beside them.
- **Hy4-Flash**: `HY4_PSTREAM` (a prompt's streamed experts read from pinned RAM) and `HY4_STREAM_PIPE` (two halves in
  flight) stay opt-in, off by default, as upstream left them at v1.1.84; the FP16 picture GEMMs on gfx906 / gfx10 are
  automatic there (`HY4_VISION_FP16=0|1`, `HY4_VISION_F32`), as is Saguaro's `HY4_VISION_F16` on NVIDIA.
- **DeepSeek**: `--tp` pairs identical GPUs even when the boot card reports a few MiB less (#1276); the AVX-without-
  AVX2 CPU rows are Saguaro's own and stay selectable (`DS4_IQ_OWN`); `SAGUARO_PREFILL_FAST_DEQUANT` becomes opt-in
  like upstream's `MAYA_PREFILL_FAST_DEQUANT` (#1225) until its same-answers check has passed on every card family.
- **GLM**: `--prefill auto` retries against the measured expert pool (#1254); a GPU too small for the dense weights
  is said plainly by the setup and the engine (#1169); repeated CUDA setups keep manual Flash tuning (#1125's rule).
- **Server**: nothing new this time - the loop guard tripping past 12 tool calls (#1220) already was ours,
  a POST without `messages` staying a 400 on every API (#1290) stays out against our preload semantics
  (manager to confirm), and the per-conversation prompt-progress line in a parallel read (#1271) is U84b.
- **Ling-3.2-air**: the engine's files (`src/ling`, `maya-ling`) arrive with this intake; its Saguaro wiring (setup,
  Models page, names) is U84b.
- Not taken: Inkling 2 Mini's changes (upstream v1.1.79 - v1.1.84's `src/ik2`, `tools/ik2` and Inkling setup/serve
  pieces) - reconciled separately as U84c against our 1.2.5 elastic work - and glm-dsa's new hunks (the glm-dsa path
  is dropped by path, as with M1).

### Upstream Project Maya v1.1.76 - v1.1.78 taken in (2026-11-24)

- **VRAM reserve (#1026, #1156):** the measured extra kept free on top of a reserve never refuses a model, is capped
  at 1 GiB and says its switch (`SAGUARO_VRAM_LATE_MB=0`: off); a reserve the setup wrote by itself on AMD is the
  default one. A slow DNS no longer delays the server start (no more host-name lookup at bind).
- **GLM-5.3-Flash:** the CPU lane's saved timing belongs to the PC, not the build - an update keeps the answers; the
  lane is pinned over the NUMA nodes on two-socket Linux PCs with 3+ GPUs (`SAGUARO_GLM_CPU_PIN=0`: off); a forced
  token while the DFlash anchor goes out is what row 0 gives (#1137); INT8 latent records 16 values a load and the
  DSA_SCORE2 kernel in the decode window; the shard mappings are dropped after the load (#1182, about 6.4 GB less).
- **DeepSeek:** a turn never ends empty after the thinking, and a call written inside the thinking is read out of it
  (#1206, #1207); a router row with no finite score no longer reads outside its tables (#1114); a pack with no expert
  profile starts from the shipped one and the load says which it read (#1161); the one-a-batch rule has a band at
  1.1 ms so a link near 1 ms does not flip between starts (#1143); the
  TP calibration is not fooled by kept conversations (#1203); a note at start says DS4_STREAM_WIN / DS4_LAND do not
  apply to one AMD GPU (#1120).
- **Hy4-Flash:** weight read-ahead and packed attention-head rows on by default on AMD gfx1100 (same tokens); tensor
  parallel with the CPU lane on AMD (#1168); RDNA warp sums in registers instead of ds_bpermute, same bits (#1164).
- **Inkling 2 Mini:** the drafter keeps its room on a small card, pictures on or off; a layer split cut inside a looped core carries the loop bank across the GPU hop
  (#1107); a fatal error ends the engine at once (#1136).
- **Server:** a stop signal while an engine loads ends the engine too (#1181); the picture folders in the temp
  directory go with the server and stale ones are cleaned at start (#1180); a malformed messages list gets a plain
  400; picture embeddings are preserved while a request is prepared (#915).
- **Setup:** the picture reader compiles only what the models use (fall-back to the full build), each compile step
  shows one line and the compilers' output goes to `build-engine.log` / `build-vision.log`
  (`--full-build-output`: as before); Visual Studio is also found through `vswhere` on the PATH (#1128).
- **Bench and release checks:** `--bench` starts the engine with the server's own environment, `--bench-smoke` is a
  short check, `--bench --compare` primes one start per build and leaves `data/golden` alone; new
  `tools/maya_changed.py` (what a release changed -> what to check), `tools/maya_golden.py` (saved expected answers)
  and `tools/maya_nightly.py` (the unattended nightly check), docs/RELEASE-CHECKS.md.
- Not taken: the full GLM-5.3's fast-path FFN-width fix and its load-time check (#1200) and the glm_dsa tests - our
  GLM is GLM-5.3-Flash only.

### Qwen3.8-Flash-Next: refuse only what cannot run (2026-11-24)

- **The fit policy:** the QFN setup refuses a PC only when a card cannot hold its share of the dense weights, a
  minimum 4K resident K/V window, the activations and the reserve - or when RAM cannot hold dense + buffers +
  system - with the numbers in the refusal line. The old hard cuts (every card under 16 GB, every quant whose
  experts are over VRAM+RAM, every PC under ~96 GB) are now the comfortable, measured level: between it and the
  minimum the model RUNS and streams most of its experts from RAM / the SSD.
- **Slow layouts:** between the minimum and the measured layout the setup scales the layout down itself
  (drafting off, `--kv-resident 4096`, a 32K context - said out with what it turned off), warns why ("most
  experts read from RAM / the SSD: expect slow decode") and asks "This will probably be very slow. Are you
  sure?" - `--yes` skips the question, `--check` only reports, `--drafting on` keeps drafting. A quant whose
  experts are over VRAM+RAM is warned and confirmed the same, not refused.
- **Pascal (MIN_CC 61):** a Tesla P40 / GTX 10 card can be set up for QFN through engines/qfn's experimental
  pre-Turing path (a P40 with 24 GB + 32 GB RAM ran it by hand), which needs a CUDA 12.x toolkit - the setup
  prefers a fitting 12.x and, with only CUDA 13 installed, says plainly that Volta and Pascal need 12.x.
  A chosen list mixing pre-Turing with newer cards is warned about (that build serves only the newer ones).
- **The picker:** a PC gets the layout that can run - two equal tiny cards beside a comfortable card no longer
  refuse it (the group that cannot hold its own split loses to the single card that can), a comfortable card
  beside a sub-minimum display card sets up as before this branch, and the Models page words the measured
  16 GB / 96 GB box as the measured layout, not as a requirement.

### The Maya engine's Qwen path is gone - CYBER-FROST is a saguaro-qfn quant (2026-11-24)

- **Engine:** the `qwen4exp` driver is out of `saguaro-glm` - the session, verifier, drafter, PLE/QSA/KV-streaming
  machinery, their kernels, parities and CMake targets (~26.5K lines). A `saguaro-glm` start without `--glm-pack` now
  says one line: this model runs on saguaro-qfn.
- **Setup and tools:** family "qwen" and its `QWEN_*` steps are out of `saguaro.py` and `tools/maya_quants.py`; the
  model question has one Qwen row. The old ids (`--model cyber-frost`, `cyber-frost-3.8-ps`, ...) resolve to the
  family's `cyber-frost-q5_k_m` quant on `saguaro-qfn`, and `maya_quants.family_of` reads every config the old path
  wrote as "qfn" - the old engine's `maya-cyber-frost[-hip].json` is rewritten once for saguaro-qfn at the next setup
  or start, keeping its context, port, sampling and model files (the setup then builds the pack and drafter it reads).
  `tools/qwen/download.json` and the unreferenced `data/expert-profile-qwen.bin` are gone (the same file is pinned in
  `tools/qfn/download.json`).
- **Server and pages:** the "qwen" engine kind and its settings fields, Monitor tier set and thinking-level page twin
  are out; the QFN ones cover the model and its quant. (The Qwen3.x template's own reasoning efforts stay: QFN's
  template is that template.) A Qwen/QFN chat's saved sampling and thinking choices sit under the QFN page's key
  now: they start from the page's defaults once after this update, and are remembered again from then on.
- **Docs:** `docs/SETTINGS.md`'s CYBER-FROST section folded into the QFN one as the `cyber-frost` quant; the README,
  `docs/MODELS.md` and `docs/AMD_SAGUARO.md` list it there.

### QFN as a first-class engine (2026-11-24)

- **Its own model family:** Qwen3.8-Flash-Next on `saguaro-qfn` is "qfn" now, not CYBER-FROST's "qwen" - the live
  hand-made configs are labelled Qwen3.8-Flash-Next instead of CYBER-FROST's `Q5_K_M`, and `--bench` (plain and
  `--compare`) takes `saguaro-qfn` where it fell through to the GLM binary.
- **NVIDIA:** the setup offers `--model qwen3.8-flash-next` on NVIDIA from the V100 on (the CUDA build gains
  `-DSAGUARO_QFN=ON`) - one card of 16 GB or more, or up to four equal ones taking the 48 layers in turn; four "16 GB"
  sm_75 cards get the live 4x Tesla T4 server's own split with its `--trim-stage-weights --prefill-pipe` and its
  tuning env. The new `tools/qfn_fit.py` answers fits-or-not with a reason and the layout, `--check` prints that layout
  for the model (or the reason it does not fit), a PC whose every card is under 16 GB gets a one-line refusal instead
  of a traceback, and Windows says in one line that the engine is not built there yet.
- **What the setup now writes:** the picture tower (the model's mmproj, 0.9 GB, pinned and sha256-checked) and its
  reader built for these cards (`vision-qfn`, `vision-qfn-hip` on AMD; `--no-vision` leaves both out), the drafting
  question for the Lamina MTP layer (`--drafting off` / `on`), several answers at once (`--parallel`: off by default on
  one 16 GB card, where it measured slower, 2 across several GPUs), and QFN's files in `--import-model`'s table.
- **`--calibrate`, `--speed-calibration`, `--bench`:** the tuning measures the PCIe share, the draft floor and the CPU
  workers through the engine and then the Lamina drafter on against off (`tools/qfn_calibrate.py`, the drafter from the
  config's own `--mtp` folder), the speed calibration measures the drafter alone and says which it kept, and `--bench`
  starts QFN the way its server does and reads the speeds from QFN's own lines.
- **The pages:** QFN's own settings - the context (changed live from Settings > Model), the K/V window kept in VRAM
  (`--kv-resident`), the RAM for the experts (`--resident-budget-gib`; the GLM path's `ram_gb` is refused for it),
  answers at once, drafting, images - and the Turbo button, which turns drafting on, writes one answer at a time and
  puts the model's live Turbo to its smallest drop while it is on. A 401 on the pages now asks for the API key, a
  model's `*.turbo.json` sidecar is not listed as a model, and the Live Turbo row reads like the other settings rows.
- **The Monitor:** QFN prints `mtp=1` when its draft layer is loaded, so the Speculation row is no longer blank, and
  prints its `STAT` line while answering on its own; the new `promo=` fills the Promoted tile.
- **Docs:** `docs/SETTINGS.md` has the QFN section - its environment variables, the Turing (sm_75) tuning switches,
  the engine arguments and the config keys; its install is in [docs/SETUP.md](docs/SETUP.md#what-the-first-run-does),
  its files and measurements in [docs/models/qwen3.8-flash-next.md](docs/models/qwen3.8-flash-next.md) and
  [docs/AMD_SAGUARO.md](docs/AMD_SAGUARO.md#qwen38-flash-next-on-the-saguaro-qfn-engine).

### Upstream Project Maya v1.1.75 taken in (2026-11-23)

- **Inkling 2 Mini drafting on by default where it pays** (upstream #1154's GGUF drafter and one-launch exact window,
  its drafting gate and depth-aware pause, plus our switches): a T4 with the UD-Q4_K_XL expert cache about +8 %
  (a rounding-level verify window - answers may differ from plain decoding at near-ties), a T4 holding every expert
  about +4 % and an RX 9070 XT holding every expert about +11 % (same answers as plain decoding); off on AMD's offload
  path, where it loses. Every default has its `SAGUARO_IK2_*` switch. Table: docs/INKLING2.md.
- **Inkling 2 Mini on AMD cards from 12 GB** (the offload path, Linux) and drafting on Volta; the drafter and the
  picture file come from Project Maya's repo (byte-identical to before; copies already on the disk are kept).
- **GLM-5.3-Flash:** the decode layers' CUDA graphs on by default on NVIDIA (`SAGUARO_GLM_KDA_GRAPH=0`: off), the
  pipelined drafting window by default on three or more V100s.
- **Hy4-Flash:** the shipped expert-use seeds place a first start's experts as later starts do; the Monitor shows the
  Saved line, VRAM hit and where the experts live from the start (#1127).
- **`./saguaro.sh --bench`** follows the speed-test standard (quiet-machine check, warm-up, medians), and
  `--bench --compare <folder|git ref>` compares two builds on the same PC.
- **Inside:** the engine's internal folders, namespace and build options follow upstream's rename (`include/maya`,
  `MAYA_*` build options; `-DSTRATA_*` still accepted with a note). Settings stay `SAGUARO_*`.
- Not taken: GLM "same answers on every start" (needs upstream features our GLM tree does not carry) and GLM tensor
  parallel (opt-in, every expert in VRAM).

### Inkling 2 Mini: the T4 speed back, faster on AMD (2026-11-23)

- **The offload path's VRAM tier is a GPU cache now** (upstream PR #1118, ported): experts a token misses take the
  coldest slots, inside the token's CUDA graph - the same bits as before. One Tesla T4: about 40 tok/s writing (was
  24), prompts read about 840 tok/s (was 700); an RX 9070 XT about 71 tok/s (was 59). `SAGUARO_IK2_OFF_DYNAMIC=0`:
  the fixed tier.
- **Turing reads prompts with the fused attention again** (our one-tile form): two T4s read a 16K prompt at about
  1100 tok/s (was 830), as our earlier port did, and write about 51 tok/s.
- From the same PR, opt-in: INT4 KV with host streaming (`SAGUARO_IK2_KV=q4`), more tail quants (Q5_0, Q4_K, IQ4_NL).
  Its grouped batch prefill runs from sm_80 on NVIDIA only (it read prompts 2.8x slower on a T4).

### Inkling 2 Mini on upstream Project Maya v1.1.74's engine (2026-11-22)

- **`saguaro-ik2` is upstream's v1.1.74 engine** (Volta / Turing kernels, the offload path for 8-16 GB cards, two
  GPUs with the experts split, `--parallel`, KV streaming, AMD) with our names and our additions on top: conversations
  set aside, saved and resumed (`SAGUARO_IK2_SLOT_DIR`), a snapshot at a prompt's last message, AVX-only CPU rows,
  the row check for 256-value types, `SAGUARO_IK2_RESERVE_MB`, a fix for two GPUs under the server.
- **AMD:** a 16 GB RDNA 3 / 4 card runs it - the offload path where the file does not fit (an RX 9070 XT: about 59
  tok/s), every expert resident where it does.
- **One Tesla T4** now runs the offload path: about 24 tok/s writing (was 42 on our own port's cache); two T4s and the
  one-T4 quant write as before. Figures in docs/INKLING2-MINI.md.

### A new user's first run, AMD first (2026-11-22)

- **On AMD the setup recommends a model** - GLM-5.3-Flash in the largest quant that fits the GPUs' VRAM and the RAM
  (a 16 GB RX 9070 XT with 96 GB of RAM: Maya-XS, not Maya-S) - and marks the models with no AMD engine yet (Hy4-Flash,
  Inkling 2 Mini) with the reason; picking one stops before anything is built, saying so. `--check` lists which
  models have an AMD engine, and no longer says "text only" for GLM (it reads pictures there).
  [docs/AMD_SAGUARO.md](docs/AMD_SAGUARO.md#what-runs-on-amd) has the table.
- **No silent defaults:** without a terminal (a script, a pipe that runs out) a question stops the setup instead of
  taking its default; `--yes` takes every default as before.
- **Saguaro's own names:** new downloads go to `../Saguaro-data/models` (an earlier `../Maya-data/models` is used while
  it is the only one), the speed calibrations to `~/.config/saguaro/calibration.json` (the old file is read until the
  first save), bug reports and the update check to [ksanislo/saguaro](https://github.com/ksanislo/saguaro), the setup
  screen's logo and the banner (the git commit and every model).
- The sample configs in `configs/` use paths relative to the Saguaro folder; the unpublished one-T4 Inkling quant's
  config is gone. AMD_RDNA4.md's manual build uses the real CMake options (`STRATA_ENABLE_HIP` ...).

### Inkling 2 Mini: faster layouts, conversations kept (2026-11-22)

- **Faster on Tesla T4s** (interleaved runs, NEXT-ik2.md): one card now reads prompts in chunks of 2048 with one shared
  expert cache (`--chunk 2048`, `SAGUARO_IK2_PIN=0`): about 42 tokens/s writing (was 39), 39 eight thousand tokens deep
  (was 34), prompts at about 640 tokens/s (was 497). Two cards read in chunks of 8192 with every expert still in VRAM:
  about 52 tokens/s writing (was 50) and 1130 reading (was 844).
- **Conversations kept:** up to four conversations are set aside in RAM and come back without their prompt read again
  (an edited message goes back to its snapshot); with `SAGUARO_IK2_SLOT_DIR` they are saved to that folder and read
  back after a restart.
- **The Monitor** shows Inkling's expert-cache hits after each answer (`SAGUARO_IK2_STATS=1`); a picture's encoder runs
  on the config's card with the most free memory.

### Two more engines: Hy4-Flash and Inkling 2 Mini (2026-11-21)

Both are Project Maya v1.1.72's engines, built here for Turing cards (sm_75) and CPUs without AVX2, and set up, listed
and monitored like every other model.

- **Inkling 2 Mini** (`saguaro-ik2`; Thinking Machines, 26 B, Apache 2.0; unsloth's UD-Q4_K_XL, 18.3 GB with its vision
  tower): the model for **one or two 16 GB cards**. `./setup.sh --model inkling-2-mini` downloads it (resumable,
  sha256-checked), writes its tokenizer folder with the model's own chat template and the config for the cards present.
  Measured on Tesla T4s: one card (32K context, about a quarter of the experts streamed from RAM) writes about 40
  tokens/s and reads prompts at about 490; two cards (131K context, every expert in VRAM) about 48 and 840. Tool calls,
  five thinking levels, pictures. One conversation at a time; no saved conversations, drafter or Turbo yet.
  [docs/INKLING2-MINI.md](docs/INKLING2-MINI.md).
- **Hy4-Flash** (`saguaro-hy4`; Tencent, 220 B, Tencent Hy License; Project Maya's GGUF quants Maya-XS to Maya-L with
  one shared 63 GB n-gram table): made for **four cards**. `./setup.sh --model hy4-flash-maya-s` downloads it (117 GB),
  builds its pack and writes the config. Measured with Maya-S on 4x Tesla T4, GPU clocks locked: about 32 tokens/s
  writing, about 590 reading (tensor parallel over the four cards, the experts placed by learned scores, a 131K
  context). Tool calls, thinking on or off. One conversation at a time; no saved conversations, drafter or Turbo yet;
  pictures not measured on Tesla T4s. [docs/HY4-FLASH.md](docs/HY4-FLASH.md).
- **The setup recommends by the cards:** with no model set up yet, one or two cards under 24 GB get Inkling 2 Mini as
  the recommended model, four equal 16 GB cards Hy4-Flash; Hy4 on fewer cards says that Inkling is the model for that
  PC, and refuses with the reason where its non-expert parts do not fit in VRAM.
- **Models page:** both models in the download list with their sizes, what each needs and how it fits this PC's cards;
  a Hy4 config's engine settings write only flags its engine reads (it was given GLM's before, which would have
  stopped the engine at start); an Inkling config can be switched to, shows its size and is deleted with its files.
- **Monitor:** Hy4's experts card shows the experts in VRAM and those the CPU computes, the experts a token took from
  the CPU and the n-gram table's read time; Inkling's says where its experts are (its engine writes no statistics).
- **Turbo:** neither engine has expert skipping, so the Turbo button and the per-chat bolt are hidden for both and
  their requests run exact (Hy4's engine ignored the live Turbo keys silently before).
