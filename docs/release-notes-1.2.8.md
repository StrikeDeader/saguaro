Based on Project Maya v1.1.90. Update recommended: Ling-3.2-air runs on AMD and on Pascal, drafts on again and
costs a fresh chat only the start span at long contexts, on AMD as on NVIDIA; the last two engines take a real
mid-answer pause, MiniMax saves conversations in every layout, the dashboard goes braille and the page names its
AMD cards.

**New and widened model support**
- **Ling-3.2-air on AMD:** `saguaro-ling` builds for ROCm (HIP) and the setup offers Ling on an RDNA 3 / 3.5 / 4
  GPU on Linux, as the other engines do. On an RX 9070 XT (16 GB, 32K context offered) Maya-S read a 2K prompt
  at ~1800 tokens/s and wrote at 37.5 tokens/s ([LING.md](LING.md)).
- **Ling's growing K/V works on AMD, so its long contexts do too:** the growing K/V was CUDA-only, so an AMD
  card carved the whole `--ctx` cache at the load. It now grows on ROCm's own virtual memory: a 1M ceiling costs
  a fresh chat the same 4,096-position start span it costs on NVIDIA (`SAGUARO_LING_ELASTIC_KV`; Known issues).
- **Ling-3.2-air on Pascal, second class (Tesla P40 / GTX 10, sm_61):** the last Volta-only instructions in its
  sources are guarded for a Pascal pass (the Hy4 attention kernels it shares never launch there) under
  `tools/check_pre75.py`, and the setup takes compute capability 6.1 again - 6.0 stays refused. Checked on a Tesla P40: it loads and answers on
  the card's 48 KB shared memory with its 16-cell attention tiles.
- **Ling drafts again by default:** with the growing K/V on several GPUs the drafter's own cache was laid out
  past its card's reservation, stopping the load, so 1.2.6 shipped drafting off. The drafter's card now
  reserves its span with the trunk's (address space only - memory follows the conversation) and `--drafting
  auto` is default again: on a 4x Tesla T4 (Maya-S, 131072) 25.2 tok/s became 32.0 with drafting (+27%).
- **Ling-3.2-air answers several conversations at once:** `--parallel N` on one GPU, each conversation with its own
  context span and drafter cache on the growing reservation (checked on an RX 9070 XT: two answers at once).
- **DeepSeek-V4.1 and ERNIE-5.5-Flash on Pascal 6.1 (Tesla P40 / GTX 10), second class:** the engine builds for sm_61
  and the setup offers them where memory allows (a 24 GB P40 needs a PC with RAM for the rest of the model).
- **Hy4-Flash builds on Windows with an AMD card again:** the vision tower's BF16 packing made a byte copy in
  a form that toolchain's device code refuses; the engine had not built there since v1.1.84. No answers move.

**Every engine closer to the same features**
- **DeepSeek-V4.1, ERNIE-5.5-Flash and MiniMax-M3.1 take a real mid-answer pause:** the last engines the
  server's fair slices and priority changes had to cut with a plain stop. The cut now lands at the next token
  boundary with the conversation kept as the stop keeps it - read at its deepest kept point, answer at the
  token it wrote, the landing said on stderr - as on Hy4, Inkling 2 and Ling (`SAGUARO_DS4_KEEP_READ=0` drops
  the DeepSeek engine's read keep and the word that promises it).
- **MiniMax-M3.1 saves conversations everywhere the other engines do:** `SAGUARO_MM3_SLOT_DIR` was honoured only
  with KV streaming and one conversation at a time; now the resident layout (no streaming, every `--parallel`
  conversation) saves and restores the same files, and a conversation saved under one layout continues under
  the other.
- **Inkling 2 Mini: a multi-conversation read keeps its prompt:** under `--parallel` a stopped read lost its
  prompt and re-read it whole on resume; it now keeps the rows written at its last finished pass, so a resumed
  read of the same prompt reads only the rest (`SAGUARO_IK2_KEEP_READ=0` drops the keep and the `keepread` word
  with it). Its PP lines gained the `new_read=` / `read_ms=` pair the page's read-rate rows prefer.
- **GLM's growing cache lands on AMD:** the elastic context and the elastic expert pool were CUDA's virtual
  memory only, so the AMD configs pinned `SAGUARO_GLM_ELASTIC=0` and a big context was carved whole there. They
  now grow on ROCm's virtual memory too - the shape the RX 9070 XT accepted for Hy4's K/V in 1.2.6 - and the
  setup stopped pinning them off: a context not in use costs nothing on AMD too.
- **Hy4-Flash saves conversations with KV streaming and drafting on:** a conversation another request displaces is
  written and read back after a restart (RX 9070 XT: 3,005 tokens back in 0.0 s), as without streaming.
- **GLM's growing cache works with KV streaming too:** the streamed VRAM ring is backed as the conversation grows, so a
  16 GB AMD card at 262K no longer carves its whole cache at the load.
- **Ling's `<|role_end|>` no longer prints into the answer:** a card run past the trained length ended its
  answer with the text of the model's own turn-end marker - the server's stop lists had never learned Ling's
  marker. It joins them now, the id and the text: the answer ends at the marker and finishes `stop`, and a `<|`
  that is not the marker still reaches the client.

**Speed and diagnostics**
- **Kernels written for a card family are on by default on that family:** the exact Turing (T4 / RTX 20) speed
  switches no longer need the setup's config to turn them on; `=0` turns one off. Same answers either way (checked on
  4x T4). Switches that change numerics stay opt-in.
- **Inkling 2 Mini takes upstream Maya v1.1.89/90's engine work:** kept staging slots, work-buffer lending, the VRAM
  rework, the expert-keep estimate and new read paths, ported onto Saguaro's engine; upstream's new defaults are opt-in.
- **Qwen3.8 says why a long prompt reused little:** a prompt of 50K+ tokens that reuses less than half of its
  conversation logs the common prefix and the first differing tokens. Checkpoint spacing (`SAGUARO_CKPT_SPREAD`) is
  available but off by default.

**Monitor and web page**
- **The dashboard's graphs draw in braille:** where the terminal's output carries UTF-8 the graphs are now
  btop-style braille dots - two samples a character, so every graph holds twice the history at the same width.
  `b` switches braille and block, `--graph braille|block` pins the choice at the start, and an ASCII terminal
  keeps the blocks it always showed (docs/MONITOR.md).
- **AMD cards show their model name:** the page's GPU line read "AMD Radeon" on consumer cards (the driver
  fills its name file only on server cards); it now asks ROCm's own amd-smi (or rocm-smi) once at the start,
  matched by PCI address - "AMD Radeon RX 9070 XT".
- **`./saguaro.sh monitor` shows the dashboard on a service-only PC:** its library (Textual) went into Saguaro's
  .venv only when Saguaro was first started in a terminal, so a service-only PC got the plain "top" frames; the
  monitor now puts the library in itself from the bundled wheels, offline, as the setup does.

**Setup and upgrade notes**
- **Intel Arc is recognised but refused in one plain line:** `--backend intel` stops before anything is checked,
  built or downloaded - Intel Arc is not supported by this version's engines yet (the SYCL port of Inkling 2
  Mini's engine is not in this build). The recognition side is in place - the Arc card is read and named - and
  the port takes the refusal out when it lands (docs/INTEL_ARC.md).
- Update as usual - the page's Settings > About and updates, or `git pull` then `./setup.sh` (Windows:
  `START-SAGUARO.bat`): only what changed recompiles, and the model is not downloaded again.

**Known issues**
- **The AMD growing caches need the ROCm virtual-memory calls:** without `hipMemCreate` / `hipMemMap` the
  engine says so once at the load and carves Ling's and GLM's contexts whole as before; an APU keeps Ling's too.
- **MiniMax's saved conversations are refused, with a note instead of silence, for `--tp` and with a DSpark
  drafter loaded** ([DIVERGENCE.md](DIVERGENCE.md) item 6).
