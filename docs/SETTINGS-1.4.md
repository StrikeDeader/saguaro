# Settings in 1.4: where to set what

What changed about settings in 1.4, for people who tune by hand. Read it beside three other pages:

- [SETTINGS-TOML.md](SETTINGS-TOML.md) - the short page: where your values go and the settings people change most.
- [SETTINGS.md](SETTINGS.md) - the complete reference: every setting and every `SAGUARO_*` switch.
- [TUNING.md](TUNING.md) - which switches to try on your machine, in order.

Back to the [README](../README.md).

## Three layers

| Layer | Where | You edit it? |
| --- | --- | --- |
| Your settings | your model's config, `saguaro-<model>.json` | yes. [SETTINGS-TOML.md](SETTINGS-TOML.md) says which key goes where |
| This machine's measured tuning | `var/tuning/<device>.toml` | no. `--calibrate` writes it |
| Built-in tuning for each kind of card | `tuning/*.toml` | no. It ships with Saguaro |

What you set yourself always wins. The machine's own measurement comes next, and the built-in tuning last. A
request's own sampling fields win over all of them.

## Built-in tuning, and cards we have not measured

The files in `tuning/` (`ds4`, `glimmer`, `glm`, `hy4`, `ik2`, `ling`, `mm3`, `qfn`) group cards into classes. Each
class starts from an older one and changes what is different:

- **NVIDIA:** `nv.c60` (Tesla P100), `nv.c61` (Tesla P40, GTX 10), `nv.c70` (V100), `nv.c75` (T4, RTX 20), `nv.c80`
  (RTX 30, A100), `nv.c89` (RTX 40), `nv.c90a`, `nv.c100a`, `nv.c120` (RTX 50).
- **AMD:** `amd.gcn5`, `amd.cdna`, and `amd.rdna2`, `amd.rdna3`, `amd.rdna35`, `amd.rdna4`.
- **Apple:** `apple7` (M1), `apple8` (M2), `apple9` (M3, M4).
- **CPU:** by its instructions, from `x86.avx1` to `x86.avx512vnni`, and `arm.neon` to `arm.i8mm`.

A card nobody has measured gets the values of its class. In 1.4.0 these files are the reviewed record of the values.
The engines carry the same defaults compiled in.

## This machine's tuning

`./saguaro.sh --calibrate` measures what only your PC can answer: the share of the work sent over PCIe, the number of
CPU threads, the draft floor and so on, depending on the engine. A value is kept only when it is clearly faster. It
goes into the config, and a setup again keeps it.

The measurement is also written to `var/tuning/<device>.toml`. The Qwen engine reads that file when it loads.

- It holds tuning values only, never a setting that changes answers.
- It is ignored, with one line in the log, when it was made for another driver version. Calibrate again then.
- To load without it: `"ignore_machine_profile": true` in the config's `"settings"` block. A `--repeatable` run
  leaves it out too.

To check a file without applying it:

```
python3 tools/calibrate_driver.py check <profile.toml>
```

## Your 1.3.x settings

- **Command-line options and config keys** work as before. Keep using them.
- **`SAGUARO_*` switches** in the environment or the config's `"env"` block work as before, with these exceptions:
  18 are now settings keys and no longer work as switches (a start names the ones you still set), 6 are now settings
  keys and still work as switches, and 13 are gone. `--update` moves the 24 from the config's `"env"` block into its
  `"settings"` block. The lists are in [UPGRADING-1.4.md](UPGRADING-1.4.md).
- **Names without the `SAGUARO_` prefix** are not read. A start names them. To rename them in a config:

  ```
  python3 tools/migrate_env_names.py --write <config.json>
  ```

  The old file is kept beside it as `<file>.bak-<date>-pre-env-names`.
