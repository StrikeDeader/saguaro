# rc2_window - the rc2 card window's runner (PLAN-rc2-window-scripts.md, made faster by PLAN-rc2-window-faster.md)

The scripts for the rc2 card window on mangonel (ref/CARD-WINDOW-2.md), written and dry-run WITHOUT cards.
The manager runs them on the box; nothing here touches a GPU itself.

## The one command

```
python3 tools/card_tests/rc2_window/window.py \
    --nc-config <NemoChonk run config.json> --gl-config <Glimmer run config.json> \
    --build-dir <the ctest build tree> \
    --nc-files <nc1.gguf> ... <nc5.gguf> --gl-files <gl1.gguf> ... <gl6.gguf> \
    --cards 0,1,2,3 --machine quad --out scratch/rc2_window
```

`--machine` (auto: quad for 3+ cards, pair for 2, single for 1) picks the layout arms of that machine -
the manager runs the window once per machine (quad on the 4 x T4 box, pair on one T4 pair, single on a
P40 / 9070 XT box) and each run's results carry its machine.

The summary ends with the table at the end (PLAN-speed-matrix-141's step 4): `## the matrix - <machine>`
names the best measured setup on this run's machine and lists every layout arm with its numbers (tok/s on
one and two chats, ms a step, the reads, busy %, the drafter's acceptance; a NOT-RUN arm carries no
number), then what each switch is worth there (its change % and verdict).

Everything else has a default (the five steps run in order; `--steps 1,3,5` narrows them, `--force`
re-runs what passed, `--summary-only` rebuilds the table without running; the layout step takes
`--matrix-rounds` loads per arm and `--read-sizes` comma-separated read sizes).  The plan asks for short
runs - about a minute per arm after the load: `--chat-tokens` (default 256) is the dial (one chat + two
chats + two reads per load, `--matrix-rounds` loads per arm).  The run refuses to start
unless the cards are held by us (a live `tools/card_hold.py` hold covering `--cards` - this environment's
`SAGUARO_HOLD_TOKEN`, or one the run takes itself; a foreign hold is a refusal) and unless the
llm-gpu-clocks lock takes (`--clocks-cmd`, default `sudo -n llm-gpu-clocks lock`).  Resumable: restart the
same command after a crash or a time limit - a PASSed step is skipped, the rest runs on.  Each step's
result is one JSON line in `<out>/results.jsonl`, its output in `<out>/logs/<step>.log`, one record per
LOAD in `<out>/shared/`, and the summary table (item | off | on | change % | identical? | verdict -
**slower or not identical ships "turn OFF by default"**, and a gain inside the drift of the model's two
default loads ships **"not decided"**) lands in `<out>/summary.md`.

## See the plan before the run (`--plan`)

`--plan` prints every load the run would start - its model, its cards, what it measures and the minutes
it is expected to cost - with the per-step subtotals and the total, and runs nothing (no hold, no guard,
no record).  It is the measure of the job: the window's wall time is model loads, so the load count and
the minutes are what the runner is judged on.

```
python3 tools/card_tests/rc2_window/window.py --plan ...      # + --steps to narrow it
```

The minutes come from the cost model in `loads.py` (`COST`: one load per model, one offered GGUF, one
512-token answer, two chats as 1.5x one) calibrated on ref/REPORT-rc2-window-scripts.md's per-step
minutes for mangonel's 4xT4; `--plan-minutes NAME=MINUTES` overrides any entry on a box with better
numbers, and the run's own seconds per load land in `<out>/shared/*.json` either way.

With the shipped tables on four cards, the switches, layouts and Glimmer steps are 35 loads and about 5.3 h;
files-load adds about 12 minutes a file.

## The steps, their loads and their limits

| # | step | what it measures | loads (shipped tables) | expected | default limit |
|---|------|------------------|------------------------|----------|---------------|
| 1 | device-parity | `glm_model_test` + `nemochonk_model_test` first by name, then the `nemochonk-device`, `glimmer` and `gpu` ctest labels | none | ~30 min | 45 min |
| 2 | files-load | every offered GGUF loads and answers one greedy prompt, the answer kept under `<out>/answers/`; a file not on disk is **"not here yet"**, not a failure, and a later batch loads it; the files that fit a card PAIR load **two at a time**, one lane per card pair | 11 | ~135 min of load, ~75 min of wall | 4 h |
| 3 | switches | `switches.json`'s arms off/on (NEMOCHONK_MMVQ_IL, NEMOCHONK_GDP_FUSED, NEMOCHONK_GDP_ROLLBACK on/snapshot, SAGUARO_GLM_MMVQ, GLM_TP_FUSE): greedy output identical?, tokens/s of 3 answers of 512 tokens a side. The side that IS today's default rides the model's default load; a `"reload": false` entry instead keeps both sides' servers up at once and interleaves the requests between them (two servers, one request stream) | 7 (2 default + 5 sides) | ~76 min | 3 h |
| 4 | layouts | `layouts.json`'s arms of THIS run's machine (`--machine`, auto from `--cards`: quad / pair / single; an arm's `"machine"` names its machine, its `"model"` its config nc/gl): per arm `--matrix-rounds` loads (default 2, arms alternating per round - odd rounds reversed), each load first checks the engine's layout line (PLAN-speed-matrix-141's step 3: the `layout: name=... stages=... head=... ...` note the engine prints at load - NC and GL now emit it, `nc_spec.hpp` / `glm_spec.hpp`'s `placement_report`) against what the arm asked (the config's `layout` and `devices`): a missing, unreadable or mismatching line makes the load NOT-RUN with a reason, never a number; a load that passes measures the arm's chats' decodes (default one and two chats) plus one read per `--read-sizes` (default 2048 and 8192 tokens, a NEW prompt each - a fresh seed, built on the server's own /tokenize, max_tokens 1); per row the engine's done line gives ms a step and the drafter's acceptance, the busy sampler per-card busy at 10 Hz beside each run; kernel launches a step stay null - the engine reports no launch count (the manager's profiler figure is the source) | each arm x `--matrix-rounds` (2), none shared: 20 on four cards | ~3 h | 4 h |
| 5 | glimmer | one verify pass timed at 4 / 8 / 16 rows (`--verify-rows`, the draft width is rows minus `--rows-offset`), drafted vs undrafted greedy identical, the draft acceptance off the engine's own done line, one and two chats | 5 (the drafted and chat arms ride the 16-row verify load) | ~38 min | 1.25 h |

Two more limits sit under those: **`--file-limit`** (40 min) and **`--arm-limit`** (30 min) put every
load on a thread of its own and stop that load's server at the limit, so one hung load costs one load and
the step goes on - what is finished is kept in `<out>/shared/` and a restart reuses it.

## What is shared, and what decides a verdict

- **One load, several measurements.** A load's measures are the union of everything every selected step
  asked of that arm (`loads.py: merge_loads`), so the greedy identity answer, the speed answers and the
  one-chat and two-chat runs of one arm are ONE server.  `--plan` and the runner read the same function,
  and the test pins that the plan's loads are exactly the loads a run starts.
- **The default arm is measured once per model.** The run's default (the config's own settings) is the arm
  of every switch whose real default IS that setting - **read off the code the table cites**
  (`default_arm` / `default_value` / `default_evidence` in `switches.json`, checked against
   the tree by `loads.verify_evidence`; a claim that does not resolve makes the switch unshared and both
   sides load) - and of every Glimmer arm whose overrides change nothing.  The layout arms never share: they
  alternate over loads of their own.
- **A second default load at the END of each model's block** measures the box's drift.  A row that claims
  a speedup the movement between its own two default loads could explain ships **"not decided"**, never
  "faster" (compared as factors, since a percentage of a slower baseline is bounded at 100 %).  A pair
  whose identity answers differ is "not decided" whatever the numbers.  A row that measures slower still
  ships "turn OFF by default" - the safe direction is never softened (neither is a row that answers
  differently).  Note the identity clause's reach with the SHIPPED tables: the default loads measure speed
  only (the switches ask speed, the layouts ask chats), so `identity_same` is None in a real run and the
  clause is pinned at unit level only - give the default arm an identity measure to make it live.
- **Two loads at once, and only where no number is measured.** files-load's files that fit a card pair
  (`--card-mem-gb`, 2 x about 15.5 GiB on mangonel's T4s) split round-robin over the two card pairs
  (cards 0+1 on one socket, 2+3 on the other) and load together, each pinned through the config's own
  `"gpu"` key.  A speed number is measured with the box to itself: no switch, layout or Glimmer load is
  ever beside another.
- **Batches.** The disk has ~135 GB free against ~310 GB of files, so a file that is not on disk is
  recorded "not here yet" and a later batch loads it: a PASSed files-load step is NOT skipped on restart
  while a file is still missing, and the records it has are reused.

## The tables the manager may edit

- `switches.json` - one entry per switch: `model` (nc/gl), `item`, the `off`/`on` arms (`env` and/or `args`
  overrides), `reload` (true: one server per answer - every switch the engines read with `getenv` at load),
  and the default claim: `default_arm` (which arm today's default IS), `default_value` (the value that arm
  sets) and `default_evidence` (`path:marker` in the tree - the function that reads the switch's `getenv`,
  e.g. `models/glimmer/glm_model.cpp:fused_tp_switch`; the env name must appear within 12 lines of any
  mention of the marker, and a `path:line` cite still resolves for the tables' sake).  The
  claim is what lets a side ride the model's default load; an evidence cite that does not resolve to the
  switch makes the switch load both sides.
- `layouts.json` - one entry per layout arm: `name`, `machine` (quad / pair / single - an arm with no
  `machine` runs on every machine), `model` (nc / gl - which config the arm loads), top-level config `keys`
  (e.g. `"layout": "tp-stages"`, `"devices": [0, 1]`), `env`, `args`, and the `chats` list (the chat counts
  each load decodes; default `1` and `2`).  A new layout is one new entry here - the runner reads the
  machine, the model and the overrides from the table.  Each arm's result carries, per load: the chats'
  tok/s with busy % beside them, the reads' tok/s, ms a step and the drafter's acceptance off the engine's
  done line; the arm's summary is the mean over its loads.

## What another host can take (and what it cannot) - PLAN-rc2-window-faster.md item 6

The window's only output is mangonel's defaults (ref/CARD-WINDOW-2.md: the window may only change
NemoChonk/Glimmer defaults, and then only those two models' checks re-run on the other hosts), so a number
measured anywhere else is not evidence about it.  mortar is one RX 9070 XT (16 GB, HIP); Paul's box has
two Tesla P40s (sm_61, 24 GB) of which only GPU 1 is ours.  Listed, not run:

| item | another host? | why |
|---|---|---|
| files-load's **pass/fail and greedy answer** for a file that fits ONE card | yes - mortar (16 GB) or Paul's GPU 1 (24 GB) | the load either works or it does not, and the answer is the file's own; no speed number, so no clocks lock is needed (`--allow-unlocked-clocks`) and the run's records are per file, so a batch can be split across hosts.  The answer is NOT comparable across hosts (see the identity row) and the file's tok/s is not a mangonel number |
| files-load's files that need 2+ cards (the offered GGUFs, ~28 GB a file) | no | neither host has two cards to split one model over; on mangonel they need a card pair, and the two-at-a-time lanes need two pairs |
| the switch A/Bs, the layout arms, the Glimmer verify/acceptance/chats (every speed number) | no | the verdict is mangonel's default: a T4 number measured on a 9070 XT or a P40 says nothing about it, and the drift pair only brackets drift on the box that measured |
| the greedy identity comparisons (drafted == undrafted, off == on) | no | the answers differ at rounding level between backends - the tree's own note on `SAGUARO_WMMA_GEMM`: kernels that accumulate in another k order give "answers [that] differ at rounding level (the KL gate ... before any default move)" (docs/SETTINGS.md).  Identity is a same-host, same-build comparison |
| `GLM_TP_FUSE`, `NEMOCHONK_EP`, the TP2 x 2 layout arms | no | they are TP/EP switches: with one card there is no group to fuse and no partner to split with, so the arm cannot engage at all |
| `SAGUARO_GLM_MMVQ` on Paul's P40 | no | the switch routes by the card's compute capability, and the route a P40 (sm_61) takes is not the one a T4 (sm_75) takes - the A/B would measure a different kernel pair |
| the device-parity ctests | already covered | the per-host release gate runs them on every host while mangonel runs this window (docs/RELEASE-CHECKS.md, ref/CARD-WINDOW-2.md); re-running them inside the window would measure the other hosts' own builds, not mangonel's |

## The test (no card, no GPU)

```
python3 -m unittest tools.card_tests.rc2_window.test_window
```

The fake server and fake ctest (`fakes.py`) walk the whole runner on a card-less box: the full five-step
run and the plan's loads being exactly its loads, a failing step, a timeout (the step's group stopped -
own pids only), a restart in the middle, the guard's two refusals, the summary's verdict rule, the shared
default arm and an unverifiable claim, the shipped table's five default claims checked against the tree,
the `"reload": false` pair, the drift pair end to end and `apply_drift` on its own, the resume per file
and `--force`, the per-file and per-arm limits, and the two card pairs (with the speed numbers never
beside another load), the machine split and the layout-line rule (an engine that says another layout, or stays silent, leaves its
arms NOT-RUN).  The layout step needs an engine build that prints the layout note; an older one leaves every arm
NOT-RUN with the reason in its row.
