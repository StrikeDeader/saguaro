# Something went wrong?

Back to the [README](../README.md). The README's fixes, in full.

Run **`./saguaro.sh --report`** (Windows: `START-SAGUARO.bat --report`) right after a slow answer or an error,
and attach the `saguaro-report.txt` it writes to a
[GitHub issue](https://github.com/ksanislo/saguaro/issues). It holds your hardware, your setup and the engine's
speed lines; nothing is sent anywhere by itself. The engine's own log is `saguaro-<model>.log` in the Saguaro folder.

- **The build stops** ("nvcc ... cannot build for these GPUs", "unsupported GNU version", or
  `cuda_profiler_api.h` missing): [SETUP.md](SETUP.md#if-the-build-fails) has
  the fix for each.
- **A qfn build folder from before 1.2.5:** `engines/qfn's build options were renamed SAGUARO_*, re-configuring it
  from scratch ...` - engines/qfn's build options are `-DSAGUARO_*` now and the old `-DSTRATA_*` names have no
  aliases, so a build folder whose cache still holds one cannot be re-used: the setup drops the folder and
  configures it fresh itself, and the next start compiles with the new names. Building engines/qfn by hand, the
  configure stops instead and names every old name with its replacement (`<old name>: use SAGUARO_USE_HIP
  instead (delete the old entry from this cache and pass -DSAGUARO_USE_HIP=...)`, for the old HIP switch): delete that build folder or its
  old cache entries, and pass the new names.
- **Slow, with the SSD busy all the time:** not enough free RAM for the experts. Close programs or add RAM.
- **A prompt read or an answer pauses about half a second to a second, once a minute, and one card sits idle:**
  something on the host is reading PSS or `/proc/<pid>/smaps` of the engine's process - Proxmox's ksmtuned runs
  `ps -C kvm -o pss` every ~61 s, and some monitoring agents do the same - and walking a mapping that large blocks
  the engine's launching thread. Fix: use RSS instead (ksmtuned: `KSM_PS_METRIC=rss` in `/etc/ksmtuned.conf`), or
  stop the tool. Reported on [GitHub #33](https://github.com/ksanislo/saguaro/issues/33).
- **Windows: a "missing DLL" message, or exit 0xC0000135, when Saguaro starts:** the console was opened before CUDA
  / the Build Tools / LLVM were installed, so its PATH does not have them. Close it, open a **new** console, and run
  `START-SAGUARO.bat` again ([WINDOWS.md](WINDOWS.md)).
- **Windows: answers suddenly several times slower:** the card is too full and Windows moves GPU memory to RAM.
  Leave more of it free: `START-SAGUARO.bat --setup --vram-reserve-mib 2048`
  ([the expert pool's size](SETTINGS.md#the-expert-pools-size)).
- **Windows on a Strix Halo / Gorgon Halo: other programs run out of memory, or the setup warns about the page
  file:** set the page file to the size the setup prints ([AMD_SAGUARO.md](AMD_SAGUARO.md)).
- **An RTX 30 / 40 / 50 card: a chat with a longer prompt dies with "unspecified launch failure":** before 1.3.5
  the Qwen4 / Flash-Next engine was built for the wrong GPU architecture, so the card's tensor-core kernels
  trapped. Fixed in 1.3.5 (the engine is built for the card's own architecture; `--update` rebuilds it). On an older build, set
  `SAGUARO_QSA_WARP=1` (the pre-sm_80 kernels) or rebuild with `--cuda-arch <the card's, e.g. 86>`.
- **The download stopped:** run `./saguaro.sh` again; it continues where it stopped.
- **Port 8080 is in use:** Saguaro is already running, or `--port 8081` starts another one. Settings > Port moves
  Saguaro to another port for good (it starts again there).
- **Your other computer cannot reach the page:** `[saguaro] refused a connection from 10.40.1.7: not in "allow"
  (192.168.40.0/22)` - the `"allow"` setting (`--allow`, `SAGUARO_ALLOW`, or Settings > Network) names the client
  networks the server answers, and every client outside them is closed before a byte is read - no page, no error,
  only this line once per address. Add the client's network in Settings > Network (it is validated, saved and
  followed by new connections at once), or empty the list to answer every client the listening address reaches;
  this PC (loopback) is always let in. A wrong entry stops the start with
  `"allow": "..." is not a network like "192.168.40.0/22" or an address`. Behind llama-swap on the same machine
  every client is loopback - filter there instead ([SETTINGS.md](SETTINGS.md)).
- **A key's requests run lower than they asked:** `[saguaro] key 'agents': priority high asked, low allowed` - the
  `"max_priority"` ceiling on that key's `"api_key"` entry caps whatever its requests ask for, so a key you hand to
  an agent cannot step your own work aside. The line is said once per key for the whole run and names the key's own
  `"name"` (a short hash when it has none), never the key. It is the cap working, not an error; what the key may do
  is its entry in the config ([SETTINGS.md](SETTINGS.md)).
- **A warning about `ulimit -l`:** the engine page-locks the experts it keeps in RAM, and the account's
  memory-lock limit says how much it may. `./saguaro.sh` raises the soft limit to the hard one at start; when even
  the hard one is under what the smallest pinned tier needs it says once: "the hard memory-lock limit
  (`ulimit -l`) is 8192 KiB, under the 8 GiB the smallest pinned expert tier needs: the engine's cold experts can
  be swapped out. ...". Beside a plan that pins more RAM, the setup says the same with its own numbers: "this PC's
  memory-lock limit (`ulimit -l`) is 8 GiB, under the 71 GB pinned RAM tier this plan sets: the engine pins at most
  about 8 GiB of it and reads the rest from the SSD, silently (fewer experts close, slow answers). ...". In the
  engine log the same limit shows as `mlock failed (raise ulimit -l): the limit it hit is 8 GiB, 71.00 GiB stay
  pageable`. Raise it: a `"<user> - memlock unlimited"` line in `/etc/security/limits.conf`, then log out and in,
  or `LimitMEMLOCK=infinity` in the unit ([SETUP.md](SETUP.md#running-saguaro-as-a-systemd-service)).
- **`VRAM follows use: OFF` / `VRAM follows use: FELL BACK` on a Qwen3.8 start:** the engine normally keeps a
  conversation's card-side context state in growable pieces and fills them as the conversation grows
  (`VRAM follows use: ENGAGED`). OFF or FELL BACK says this start cannot, and the brackets name what stopped it
  (`--adapt-async is on`, `--peer-device is on`, `--vram-elastic owns the cache's segments`, ...): the state is
  carved whole for `--max-context` at the load instead. The answers are the same either way; turn the named option
  off if you want the grow-with-use behaviour back. Where the whole carve does not fit, the load
  stops: take a smaller context
  ([SETTINGS.md](SETTINGS.md#qwen38-flash-next-saguaro-qfn)).
- **Qwen4 or Qwen3.8-Flash-Next does not load since 1.4.3:** on Linux with NVIDIA or AMD cards Saguaro's model host serves them now.
  Put `"SAGUARO_QFN_HOST": "0"` in the config's `"env"` to start the same config on `saguaro-qfn` as before
  ([SETTINGS.md](SETTINGS.md#qwen-on-the-model-host)).
- **The card is too small for the context you picked:** the engines keep the experts and lay the cache out smaller.
  The Models page and the setup say `the cache is laid out for 32K of the 256K ceiling - chats run to 32K until it
  can grow`, and Inkling 2 says why with `NOTE context: the global layers' K / V is laid out for the first 32768
  positions of the 262144 the ceiling allows (SAGUARO_IK2_KV_START) ...`; MiniMax shortens the whole context and
  says so (`context 65536 positions (asked 262144): what this PC's GPU memory and RAM hold`). A chat that reaches
  past the laid-out part grows the cache, taking room from the coldest experts first; where even that runs out, the
  request on Inkling 2 says so and fails (`the GPU ran out of memory growing the context cache for this request (...; a
  shorter prompt or max_tokens, or a smaller --max-context)`). Qwen3.8 and Qwen4 wait for memory instead and go on when
  there is some. A smaller context, fewer conversations at once, or a bigger card helps.
- **A Mac asked for several conversations at once:** Qwen4-35B-A3B answers up to 3 at once on a Mac. More is refused
  with `the Mac engine runs at most 3 conversations at once`: pass `--parallel 3` or fewer. Every other model on a Mac
  answers one at a time: `--parallel on a Mac: only Qwen4 answers several at once there; this model answers one at a
  time (not kept in the config)`. Nothing is broken, the requests wait their turn ([METAL.md](METAL.md)).
- **An AMD start refuses the GPUs it cannot see:** `no AMD GPU visible (0 devices): Inkling 2 needs one AMD GPU`,
  `--gpus 2: 1 GPU visible` - a ROCm device allow-list (`ROCR_VISIBLE_DEVICES`, or a systemd unit's device policy)
  hides cards and renumbers the ones it leaves, so the number the config names may no longer exist. `./saguaro.sh
  --check` prints the GPU numbers the engine itself sees: name one of those, and prefer UUIDs so the order holds
  under an allow-list ([ROCM-DEVICE-ALLOWLIST.md](ROCM-DEVICE-ALLOWLIST.md)).
- **GLM's start on AMD goes quiet for minutes after the expert profile's line:** the start's two quietest stretches -
  backing the expert pool and pinning the RAM tier - now narrate themselves every 20 s
  (`SAGUARO_GLM_START_HEARTBEAT_S`, default 20, `0` off), saying what runs, its size and how long, so a slow stretch
  is visible instead of silent. On AMD's Linux the RAM tier also pins through the registered path on single-node
  machines now: the allocator's pages count against the kernel's pinned-memory limit (half the RAM by default) and
  swap past it - a 69 GB tier on a 91 GB RX 9070 XT box swapped at 100-400 MB/s and the start never became ready
  ([AMD_SAGUARO.md](AMD_SAGUARO.md)).
- **DeepSeek or Hy4 dies at the first prompt on a `gfx1103` / `gfx1152` card:** those parts are gfx11 / gfx12 but
  outside the engine's exact WMMA list, and before 1.3.6 a hand-built mixed-architecture build (a
  `CMAKE_HIP_ARCHITECTURES` list carrying a WMMA arch beside them) picked the tensor-core kernel by name prefix -
  whose device code is a trap outside the list. Fixed in 1.3.6: the pick is the exact list, such a card runs the
  portable F32 kernel; the pick is silent. Setup never builds for those parts; the Qwen3.8 / Flash-Next and
  Inkling 2 engines refuse such a start when the build's arch list lacks the card's gfx - Inkling 2 with `this
  build has no kernels for ...`, Qwen3.8 with `GPU N (name, arch) is not an architecture this Strata engine was
  compiled for ...` ([AMD_SAGUARO.md](AMD_SAGUARO.md)).
- **A switch the card cannot run is ignored, and the log says so once:** `SAGUARO_GDN_CHUNK is not available on
  sm_61: ignored` - the chunked prompt read that switch forces cannot launch on this card, so the engine runs its
  default recurrence and answers instead of dying on the request. These lines name the switch and say what runs
  in its place; leave such a switch unset for a normal start
  ([SETTINGS.md](SETTINGS.md#qwen38-flash-next-saguaro-qfn)).
