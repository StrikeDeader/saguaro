Based on Project Maya v1.1.88. Update recommended: two new models - Ling-3.2-air on an engine of its own and Baidu's
ERNIE-5.5-Flash on the DeepSeek engine - Hy4-Flash's growing K/V is on by default on AMD again, Inkling 2 Mini builds
on Pascal again, the chat's priority control now moves a waiting turn, and the API prices refresh in one step.

**New models**
- **Ling-3.2-air (inclusionAI): 512 experts a layer of which 8 run a token, on an engine of its own (saguaro-ling).**
  `./setup.sh --model ling-3.2-air-maya-s` takes Project Maya's quants - Maya-S 36.9 GB, Maya-M 46.0 GB, Maya-L
  59.2 GB - read in place (`--gguf`, no pack), about 48 / 56 / 68 GB of VRAM + RAM at the full 262K context; NVIDIA
  (Linux and Windows) from the V100 / RTX 20 / Tesla T4 on. Tool calls, thinking on or off, pictures through its
  0.9 GB vision file; the model's own MTP drafting is off by default for now (`--drafting auto` turns it on by
  hand); one answer at a time. Its context menu reaches the
  trained 262144 and the elastic K/V of docs/LING.md carries a conversation past it (docs/MODELS.md, docs/LING.md).
- **ERNIE-5.5-Flash (Baidu): ERNIE-5.5-Flash-Preview runs on the DeepSeek engine (saguaro-ds4).** `./setup.sh --model
  ERNIE-5.5-Flash` takes the Maya quant this PC's memory asks for - Maya-XS (65 GB), Maya-S (81 GB), Maya-M
  (127 GB of VRAM + RAM) - indexed in place and rendered by Baidu's own chat renderer; its own think blocks, tool
  calls and kept conversations, text only, one request at a time. Contexts to 1M on the elastic caches - a 1M
  max-context costs a short chat nothing at the load - and the setup offers 256K / 512K / 1M beside the measured
  128K, saying plainly that past the model's trained reach the answer is extrapolation. Measured on an RTX 5070
  12 GB with 128 GB of RAM at 128K: 17.3-20.4 tok/s writing, prompts ~280-350; with an AMD card beside the NVIDIA
  one reading the most-routed experts (opt-in `DS4_ERNIE_RX`: an RX 6700's 10 GB hold 2977 experts, 44 % of the
  profile's picks), 20.4-21.5 tok/s writing (docs/ERNIE55.md, docs/MODELS.md).

**AMD**
- **Hy4-Flash's K/V grows with the conversation on AMD by default again** (1.2.5 kept it whole at the load): a grow
  now maps a whole 2 MiB step and grants access to its reservation's whole backed prefix from the reservation's
  base - the shapes this driver accepts. On the RX 9070 XT an 8K and a 40K prompt read with no refused grow, and
  the start no longer reserves the whole context; `HY4_KV_VRAM_ELASTIC=0` pins it whole as before.
- Selected GPUs under ROCm: docs/ROCM-DEVICE-ALLOWLIST.md; speed figures: docs/SPEEDS.md.

**Pascal**
- **Inkling 2 Mini builds for the Tesla P40 / GTX 10 again:** 1.2.5 taught the setup to build Pascal and Volta from
  the arch list, and the P40 build then met a two-card mailbox wait whose spin instruction needs Volta or newer;
  that wait now spins plainly on 6.x cards, and a build-time check keeps such instructions out of the Pascal-tier
  engines' paths except behind guards that exclude those cards.

**Web page**
- **The conversation's priority moves where it stands, and the chat has the control too:** the same H / N / L
  control now sits in the chat's header (keyed by the conversation the server names in its own answer stream), and
  a turn that is still waiting moves in the queue the moment its row is set - raised to `high` a queued turn goes
  in front of the normals that arrived before it, pushed to `low` it falls back behind them - while an answer being
  written keeps its place and takes the new level at its next pause point. A key cannot raise a conversation above
  its own `max_priority`: the answer carries the level it was allowed with `"capped": true` and both controls say
  why the badge did not move.
- **An Inkling 2 Mini prompt read that cannot keep its place is no longer cut:** with the read keep off, a priority
  cut stopped a read that then rewound to its latest snapshot when resumed, so what it read was lost; now such
  reads run to their end instead (the next request re-reads, as it always really did) and answers still step aside
  and go on from the token they wrote. Engine behaviour is unchanged.

**Setup and upgrade notes**
- Update as usual - the page's Settings > About and updates, or `git pull` then `./setup.sh` (Windows:
  `START-SAGUARO.bat`): only what changed recompiles, and the model is not downloaded again.
- **The price table refreshes in one step:** the shipped price file and the server's built-in prices are rewritten
  together (`tools/refresh_prices.py`), and an odd fetch - an output price under the input price, or a move of more
  than 5x - stops the refresh instead of being kept, unless `--force` (1.2.5's release kept the 2026-11 prices
  because the 2026-12 fetch had one).

**Known issues**
- **Ling-3.2-air is not offered on AMD or on Pascal (Tesla P40 / GTX 10) yet:** the engine does not build for
  them yet, and the setup says so in one line and builds nothing there.
- **The Mac is as in 1.2.5:** the parallel-request and YaRN work did not make this release - the Metal menu still
  stops at the trained 262144, and `--batch` / `--parallel` stays a one-line warning there.
- **Ling-3.2-air's drafting is off by default:** with the growing K/V on a several-GPU split, the drafter's cache
  could land outside its card's reservation and the load stopped; `--drafting auto` turns it on by hand where the
  load works (one GPU), and the fix follows.
