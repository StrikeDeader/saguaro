# Upgrading to 1.4 from 1.3.x

```
./saguaro.sh --update
```

That is the whole upgrade. It fetches the latest release, rebuilds the engines whose source changed and updates your
configs. It does not start a server: restart Saguaro afterwards. (Under a service manager, restart the service.)
If it stops, see [below](#if-the-first-update-stops).

1.4 replaces the 1.3 line. New fixes go into 1.4.

This page says what the update changes, what happens to saved conversations, how to go back, and what each renamed
setting is called now. See also [SETTINGS-TOML.md](SETTINGS-TOML.md) (where your settings go) and
[SETTINGS.md](SETTINGS.md) (every setting).

## If the first update stops

The first update to 1.4 begins with the code of your old version. Two things can be in its way.

**Old files in the folder.** If newer files were once copied into the Saguaro folder by hand, git does not overwrite
them. The update stops with `could not check out v1.4.0: Aborting`. Nothing has been changed. To see which files are
meant, run

```
git checkout v1.4.0
```

Git lists them under "would be overwritten by checkout". Move those files out of the folder, then run
`./saguaro.sh --update` again. From 1.4.0 on, the update moves such files aside by itself.

**A folder on the branch `main`.** A plain `git clone` leaves the folder there. `main` gets a new history with 1.4.0, so
`git pull` fails and the dashboard does not offer the update. `./saguaro.sh --update` works, because it goes to the
release and not to the branch. If you would rather do that step by hand:

```
git fetch --tags
git checkout v1.4.0
./saguaro.sh --update
```

After the update the folder is at the release, and the dashboard's Update button works again.

## Going back to 1.3.13

```
./saguaro.sh --update --ref v1.3.13
```

Restart Saguaro afterwards. Your configs stay as the 1.4 update left them. 1.3.13 does not read the 1.4
`"settings"` block, so the switches the update moved there (`spec_pipe`, `p40_expert`, ...) are off on 1.3.13: put
the kept copy back (or set the old `SAGUARO_*` env names again) to have them there. Where the update kept a copy
(`<config>.bak-<date>-...` beside the config), you can put it back by hand. Saved conversations written by 1.4 are
not kept (next section).

## Saved conversations

Saved conversations are a cache. Each one belongs to the model, the settings and the engine version that wrote it.
When one of those changes, a saved conversation may no longer match. The next start then deletes it, and the log names
each deleted file. Nothing you wrote is lost in your chat client: the next message makes Saguaro read the
conversation again from its text, which takes longer once.

- **After the update** some or all saved conversations can start fresh.
- **On the Mac all of them do.** Mac builds before 1.4.0 could save wrong token positions, so the first start of 1.4.0
  removes those files.
- **Going back to 1.3.13** does the same to the files 1.4 wrote.

To keep the files for a return to the older version, copy the session folder (`var/models/<model>/sessions`) somewhere
else before the update.

## What the update does

`./saguaro.sh --update [--ref TAG|BRANCH|COMMIT]` works on every config in the Saguaro folder, and on those you name
with `--config` or `--configs-dir`.

1. **It moves the code** to the latest release, or to the `--ref` you give. Files left over from an older version that
   would be in the way are moved aside. (The first update from 1.3.x cannot do that yet:
   [see above](#if-the-first-update-stops).)
2. **It updates each config:**
   - The DeepSeek and Hy4 names `DS4_*` and `HY4_*` in the `"env"` block become `SAGUARO_DS4_*` and `SAGUARO_HY4_*`.
   - Qwen4 configs with the old draft floor (`--spec-min-p 0.7`) get 0.5. The old config is kept beside it.
   - A model with Turbo set up gets that written into its config as `settings.turbo`.
   - A switch in `"env"` that is a setting now moves into the `"settings"` block ([the list](#switches-that-are-settings-now)).
     A value already in the block wins. A value the setting does not accept stays in `"env"`, and the update says so.
   - Of the names that [do nothing any more](#switches-that-are-gone), the 13 in the table are removed from `"env"`.
   - An `"env"` switch that only repeats the built-in value is removed. A switch with another value, or one the update
     does not know, stays, and the update names it.
   - Before it moves or removes a switch, the update keeps the old config as `<config>.bak-<date>-pre-live-config`.
3. **It rebuilds the engines** whose source changed. If a build fails, the engine from before stays in place and the
   update says so.
4. **It checks the memory plan** of each Qwen config with the new engine:
   - **It fits:** nothing to do.
   - **The full context does not fit in VRAM and RAM together:** the update prints what is short and which context
     fits, and goes on.
   - **A card cannot hold its own share:** in a terminal you choose. Write the suggested context, keep the config as it
     is, or cancel and stay on the old version. Without a terminal (or with `--yes`) the update stops, puts the old
     version back and exits with an error.
5. **It updates Qwen4's draft layer** in the model file when the file is the older published one. Only those bytes are
   downloaded.

A build folder made with another build tool is made again with Ninja. The old folder is deleted only when everything
in it has been rebuilt.

The names `MAYA_*` and `STRATA_*` in an `"env"` block are renamed to `SAGUARO_*` at the next start through
`./saguaro.sh`. For other names without the `SAGUARO_` prefix, a start prints a line. Rename them with
`python3 tools/migrate_env_names.py --write <config.json>`.

## Command-line options and config keys

All options and config keys of 1.3.x still work. **Keep using them.** The new list of settings
(`config/settings.toml`) has a name for each. In 1.4.0 the new names of these settings have no effect in the config's
`"settings"` block, so do not move them there. A start names the ones it finds there in one line. When `api_key`,
`host`, `allow` or `cors_origins` is set only there, Saguaro does not start, and the update stops before it builds
anything.
[SETTINGS-TOML.md](SETTINGS-TOML.md) says which settings do go into the block.

## Switches that are settings now

`--update` moves these switches from a config's `"env"` block into its `"settings"` block. It does not see switches you
set elsewhere, in your shell or a service file: put those in the block yourself. They are for the Qwen engine. The
defaults are in [SETTINGS.md](SETTINGS.md).

These 18 `SAGUARO_*` switches of 1.3.11 no longer work. A start prints one line that names the ones you still set.

| Old switch (no longer works) | Key in the `"settings"` block |
|---|---|
| `SAGUARO_SPEC_PIPE` | `spec_pipe` |
| `SAGUARO_SPEC_PIPE_ROWS` | `spec_pipe_rows` |
| `SAGUARO_SPEC_PIPE_ROWS_LO` | `spec_pipe_rows_lo` |
| `SAGUARO_SPEC_PIPE_GATE` | `spec_pipe_gate` |
| `SAGUARO_SPEC_PIPE_GATE_LO` | `spec_pipe_gate_lo` |
| `SAGUARO_SPEC_PIPE_ADAPT` | `spec_pipe_adapt` |
| `SAGUARO_SPEC_PIPE_COPY` | `spec_pipe_copy` |
| `SAGUARO_SPEC_PIPE_COPY_ROWS` | `spec_pipe_copy_rows` |
| `SAGUARO_SPEC_PIPE_CHAIN` | `spec_pipe_chain` |
| `SAGUARO_HC_P40` | `hc_p40` (`"auto"` / `"on"` / `"off"`) |
| `SAGUARO_QKV_PACKED` | `qkv_packed` (`"auto"` / `"on"` / `"off"`) |
| `SAGUARO_P40_SHGATE` | `p40_shgate` |
| `SAGUARO_ATTN_P40` | `attn_p40` |
| `SAGUARO_P40_EXPERT` | `p40_expert` |
| `SAGUARO_ROUTER_P40` | `router_p40` (0 off, 8 eight warps, 16 the default) |
| `SAGUARO_ROUTER_P40_DRY` | `router_p40_dry` |
| `SAGUARO_SCORES_P40` | `scores_p40` |
| `SAGUARO_TOPK_P40` | `topk_p40` |

These 6 switches of 1.3.12 and 1.3.13 are settings too, and the old names **still work**. The log names the ones in
use. If both are set, the settings key wins.

| Old switch (still works) | Key in the `"settings"` block |
|---|---|
| `SAGUARO_DIRTY_CAP_MB` | `dirty_cap_mb` |
| `SAGUARO_QSA_BESIDE` | `qsa_beside` |
| `SAGUARO_GDN_P40` | `gdn_p40` |
| `SAGUARO_PREFILL_MMQ_SKIP` | `prefill_mmq_skip` |
| `SAGUARO_SM61_DENSE_MMQ` | `sm61_dense_mmq` |
| `SAGUARO_SM61_DENSE_MMQ_SKIP` | `sm61_dense_mmq_skip` |

Apart from the names in the next section, the other `SAGUARO_*` switches in [SETTINGS.md](SETTINGS.md) work as before,
from the environment or the config's `"env"` block.

## Switches that are gone

These 13 names do nothing any more. A start prints a line for each one it finds. The first four now always use their
earlier default. The other nine had no effect before either.

| Name | What happens now |
|---|---|
| `SAGUARO_GLM_KDA_GRAPH` | GLM-5.3-Flash's decode graphs are on in NVIDIA builds (unless `SAGUARO_GLM_DEFER_CPU` is set) and off in AMD builds |
| `SAGUARO_GLM_CPU_PIN` | the CPU threads are pinned on Linux machines with two or more memory nodes, and left to the system elsewhere |
| `SAGUARO_GLM_MULTI_BOUNDARY` | always 32 |
| `SAGUARO_SM75_Q8G_ROWS` | always 2 |
| `SAGUARO_ALLOWED_HOSTS`, `SAGUARO_DROP_CACHE_ON_EXIT`, `SAGUARO_KEEP_EMPTY_TURNS`, `SAGUARO_NO_PRESET`, `SAGUARO_OFFLINE`, `SAGUARO_OWNER_ATTEST_KEY`, `SAGUARO_REPLICA_START`, `SAGUARO_REPLY_REUSE`, `SAGUARO_TELEMETRY_KEY` | nothing: they were never read |

The engine does not read these names any more either, and a start names them in one line: `SAGUARO_ELASTIC_SLOTS_MIB`
(always 1024 MiB now), `SAGUARO_RAM_PRESSURE` and `SAGUARO_VRAM_GIVEWAY` (memory is now always given back under
pressure unless `memory_mode` is `dedicated`). `SAGUARO_SLOT_TAKEOVER` and its variants do nothing either, without a
message.

`force_config`, from early 1.4.0 betas, is gone too. A config that still has it loads with one warning.

---

Back to the [README](../README.md) and the [1.4.0 changelog entry](../CHANGELOG.md).
