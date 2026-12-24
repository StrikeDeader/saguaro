# settings.toml: the user page

`config/settings.toml` lists the user settings Saguaro knows, each with its type, default and range. This page says
where to put your own values, which settings people change most, and what the memory warnings mean. The full table is
at the end of [SETTINGS.md](SETTINGS.md).

## Where your values go

`config/settings.toml` ships with Saguaro. You do not edit it. Your values go in your model's config,
`saguaro-<model>.json`, in the Saguaro folder. The setup writes that file and the Models page edits it.

There are two places in the config, and in 1.4.0 it matters which one you use:

- **The `"settings"` block** is for the newer settings. `turbo` is read for every model that has Turbo. The others are
  for the Qwen engine (Qwen3.8-Flash-Next and Qwen4): `memory_mode`, `oom_priority`, `ram_cap_mib`, `vram_cap_mib`,
  `full_context_conversations`, `no_peer`, `ignore_machine_profile`, and the engine switches from `spec_pipe` to
  `sm61_dense_mmq_skip` in the table.
- **Everything else** - the context, the port, the GPUs, the API key, the sampling defaults and so on - keeps its
  command-line option or its key at the top level of the config, as in 1.3.x. The table's "Old flag / key" column
  names it. In 1.4.0 these settings have no effect inside the `"settings"` block. A start prints one line that names
  the ones it finds there and says where to set them.

**Saguaro does not start when `api_key`, `host`, `allow` or `cors_origins` is set only in the `"settings"` block.**
These settings decide who can connect, so it says which one it found and where to put it, instead of running without
it. It does start when the same value is also set in the right place. `--update` stops for the same reason, before it
builds anything.

```json
{
  "port": 8080,
  "sampling": {"temperature": 0.7},
  "settings": {"memory_mode": "dedicated"}
}
```

A Qwen config with `no_peer` at the top level gets one line at the start that names its place in the block. Both forms
work.

## Checking a config

```
python3 tools/settings_schema.py <config.json>
```

This checks the `"settings"` block. It prints every unknown key, wrong type and value out of range, and exits 0 when
the block is clean. It also names the settings that have no effect in the block. The Qwen engine makes the same check
when it loads: a wrong key stops the load and is named. With the other engines, a start names the keys it cannot use
in one line and goes on.

## What wins

1. A request's own sampling fields.
2. Your config and the command line.
3. The default.

The settings in `settings.toml` are not read from environment variables. The many `SAGUARO_*` names in
[SETTINGS.md](SETTINGS.md) are older engine switches. They still work, from the environment or the config's `"env"`
block, except the ones listed in [UPGRADING-1.4.md](UPGRADING-1.4.md).

## The settings people change most

Use the form in the second column.

| Setting | Set it with | What it does |
| --- | --- | --- |
| Context | `--context N` at setup | the context length in tokens. A longer request is refused. The setup recommends a value for each model |
| Answers at once | `--parallel N`, `"parallel"` | how many requests are answered at the same time. The most a model takes differs by model |
| GPUs | `--gpu N`, `--gpus 0,1` at setup | the cards the model runs on |
| Address | `--host`, `"host"` | `127.0.0.1` is this PC only. `0.0.0.0` is your network too: set an API key with it |
| Port | `--port`, `"port"` | the dashboard's and the API's port, 8080 by default |
| API key | `--api-key`, `"api_key"` | the key the API and the dashboard ask for |
| Allowed networks | `--allow`, `"allow"` | the networks that may connect, for example `192.168.40.0/22` |
| RAM | `--ram-budget-gib N` | how many GB of RAM the model holds. The rest is read from the SSD |
| Free VRAM | `--vram-reserve-mib N` | the VRAM left free on each card |
| Idle unload | `--idle-unload SECONDS`, `"idle_unload_s"` | unload the model after this time without requests. The next request loads it again. 0 is never |
| Saved conversations | `--session-saves on`, `evict` or `off` | when conversations are written to the disk |
| Drafting | `--drafting measure`, `on` or `off` | whether the drafter runs |
| Thinking level | `"reasoning_effort"` | the level for requests that name none |
| Thinking budget | `"thinking_budget"` | stop a conversation's thinking at this many tokens. 0 is no limit |
| Sampling | `"sampling"` | the defaults for the sampling fields a request leaves out |
| Browser | `"open_browser": false` | a start does not open the browser |
| Turn log | `"turn_log": true` | write each turn as one JSON line beside the engine log |
| Other names | `"aliases"` | more names this model answers to |
| Loop guard | `"loop_guard": false` | turn the loop guard off |

## When the memory is not enough

Asking for more memory than the machine has gives a warning, not a refusal.

- **At setup, at an update and at load, the Qwen engine checks its plan.** When the full context does not fit in VRAM
  and RAM together, it says what is short and which context the machine holds. The load goes on.
- **One case needs your answer:** when a card cannot hold its own share, `--update` shows the shortfall and asks what
  to do ([UPGRADING-1.4.md](UPGRADING-1.4.md#what-the-update-does)).
- **While it runs,** the engine gives memory back in steps and a request waits its turn. Answers get slower. Only when
  nothing is left to give back can a request end with an error, and a client can send it again.
- **A request that is too long** for the context is refused with `context_length_exceeded`.
- **`RAM is tight`** at a start means the experts leave little RAM for the rest of the PC. Close other programs or take
  a smaller quant.

`force_config`, from early 1.4.0 betas, is gone. A config that still has it loads with a warning, and the key does
nothing.
