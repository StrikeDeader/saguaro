# Saguaro 1.4.0

1.4 replaces the 1.3 line. Its main change is how memory is handled: a conversation that needs more memory waits for
it instead of being refused, and a setup that asks for more than the machine has gets a warning instead of a stop.

To upgrade from any 1.3.x, run `./saguaro.sh --update` and restart Saguaro. Use this command for the first update to 1.4:
`git pull` and the dashboard's Update button do not work from a folder on the branch `main`
([why, and what to do if the update stops](UPGRADING-1.4.md#if-the-first-update-stops)).

## What is new

- **Two new models: NemoChonk Nano and Muse Glimmer 1.5 30B.** [NemoChonk Nano](models/nemochonk.md) is Mistral 5's 95B
  mixture-of-experts model, [Muse Glimmer](models/glimmer.md) is Meta's dense 30B. Both run on NVIDIA and AMD, on a new
  shared engine program, `saguaro-model`. There is no Mac version. They are text only for now and not tuned yet:
  on 4x Tesla T4 NemoChonk Nano writes about 22 tokens/s\* with its MXFP4 file, 8\* with Q2_K and about 1\* with
  unsloth's UD files; Muse Glimmer writes about 1 token/s\*.
  **\* Early speeds, not how it will stay:** this release makes both models work. The performance work comes in the next
  point release, 1.4.1, with Muse Glimmer first.
  The setup offers published files for both, shows the size of each and says whether it fits your PC: pick one in the
  model list, or run `./saguaro.sh --setup --model nemochonk` or `--model glimmer`. The setup shows the licence notice
  before the download.
- **Memory.** When the Qwen engine loads, it works out what your context and your number of parallel answers need on
  each card and in RAM. If the machine is short, it says what is missing and which context fits, and loads anyway.
  While it runs, a conversation that needs more room waits while the expert cache and idle conversations give some
  back. Answers get slower instead of failing. An error for lack of memory is the last resort.
- **A list of settings.** `config/settings.toml` names every user setting with its type, default and range. Your
  options and config keys from 1.3.x work as before; keep using them. The newer settings go into the config's
  `"settings"` block. [SETTINGS-TOML.md](SETTINGS-TOML.md) says which goes where. An API key, address or list of
  allowed clients that is set only in that block stops the start with a message, because it is not read there.
- **Holding your GPUs for other work.** `./saguaro.sh --hold-cards "<reason>"` keeps Saguaro off the cards until you
  run `--release-cards`, or for a time with `--for 2h` or `--until HH:MM`. `--cards 0,1` holds only some. A start
  during a hold stops at once with exit code 75. No hold lasts longer than 24 hours.
  ([How to use it](USING.md#holding-your-gpus-for-other-work))
- **Mac: correct token positions.** Since 1.3.4, reply tokens could get wrong positions with pictures on and several
  chats at once. This is fixed. Drafting now gives the same text on every start, and stays on by default.
- **Mac: more room left on the GPU.** With experts streamed from the SSD, the engine now leaves 3 GB of the GPU's
  memory share free. If the config asks for a larger expert area, the engine makes it smaller and says so in the log:
  on an M2 Max with 32 GB, 14.4 GB becomes 12.79 GB. Measured on that Mac with Qwen4-35B-A3B UD-Q4_K_XL and
  2K-token prompts: two chats at once write 27.6 tokens/s together (1.3.13: 28.1), one chat 25.0 (1.3.13: 24.6).
- **Pictures.** A question with a picture no longer waits until a running text answer has ended. With the Qwen models, a
  chat that holds pictures continues where it left off instead of reading everything again each turn.
- **The Mac engine ends with its server.** When the server was killed or crashed, the engine kept running and held its
  memory. Now it ends too.

## Before you update

1. **Saved conversations are a cache.** A saved conversation belongs to the model, the settings and the engine version
   that wrote it. When one of those changes, the next start can delete it. Saguaro then reads the conversation again
   from its text, which takes longer once. If you want to go back to 1.3.13 with the saves, copy
   `var/models/<model>/sessions` first.
2. **On the Mac all saved conversations start fresh.** The older files can hold the wrong positions, so the first
   start of 1.4.0 deletes them.
3. **Some switches are settings now.** 24 `SAGUARO_*` switches of 1.3.11 to 1.3.13 are keys in the config's `"settings"`
   block. `--update` moves them there, names each one and keeps a copy of the config. If you set them outside the config,
   in your shell or a service file, move them yourself: 18 of them no longer work there.
   [The list](UPGRADING-1.4.md#switches-that-are-settings-now).
4. **Card holds on Linux need one step as root,** so that every user's hold counts. The setup does it when it runs as
   root. Otherwise put the line `d /run/saguaro 1777 root root -` in `/etc/tmpfiles.d/saguaro.conf` and run
   `sudo systemd-tmpfiles --create /etc/tmpfiles.d/saguaro.conf`. Without it, only your own holds and root's count.
5. **llama-swap users:** put `tools/card_hold.py guard` in front of other programs that use the cards. It runs the
   command only when no hold covers its cards, and exits with code 75 otherwise:

       /bin/sh -c "exec python3 /path/to/saguaro/tools/card_hold.py guard --cards 3 -- env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 llama-server ..."

## Going back

```
./saguaro.sh --update --ref v1.3.13
```

Then restart Saguaro. Your configs stay as 1.4 left them; where the update changed one of your switches, the old copy
is beside it (`.bak-<date>-...`). Conversations saved by 1.4 start fresh.

## Known differences

- **The same question can get slightly different words than in 1.3.x,** also at temperature 0. On the Tesla P40 one
  group of calculations now adds its terms in another order, and memory is given back at other moments. On the Mac the
  two fixes above change the text. On the Tesla T4 and the RX 9070 XT we found no cause in the code for a difference.
- **`p40_expert` is on by default on the Tesla P40** (it was off in 1.4.0-rc1). It is faster for Qwen4's Q5_K and Q6_K
  experts and adds the same terms in another order, so a near-tie can pick another word. `"p40_expert": false` in the
  config's `"settings"` block turns it off.
- **No expert is left out unless you ask for it.** Up to 1.4.0-rc1, a config with one conversation at a time could skip
  rarely used experts that were not in VRAM, on NVIDIA cards and the RX 9070 series. That is off now;
  `SAGUARO_ROUTE_TAIL_SKIP=7` in the config's `"env"` turns it back on.
- **AMD: the RAM of a finished long chat stays with the engine.** The next chat uses it again, so it does not keep
  growing: each parallel chat holds at most what its longest conversation needed. Unloading the model (by hand or with
  `idle_unload_s`) gives it back. NVIDIA cards give it back when the chat ends. We plan to fix this in 1.4.1.
- **Turbo is the one mode that trades accuracy for speed.** It is available only when the model's config says so, and
  each chat turns it on for itself.

## Thanks

- **StrikeDeader** wrote the Tesla P40 speed work (#19 to #25) and three fixes for pictures and memory (#35 to #37).
- **Bg983HjPD992** tested release after release on two Tesla P40s and traced faults to their cause, last the settings
  that `--update` moved without the card's own defaults (#34).
- **Maro-Valenday** found the web page that stopped at one damaged chat (#38), the tool names without their server's
  name (#39) and the Windows build error (#40).
- **MrPopyk**, **glook9001** and **jimdawdy-hub** sent speed reports and test runs on Tesla T4s and other Turing cards
  (#2, #5, #6, #18, #27 to #29).

The full upgrade list is in [UPGRADING-1.4.md](UPGRADING-1.4.md). The changelog entry is in
[CHANGELOG.md](../CHANGELOG.md).
