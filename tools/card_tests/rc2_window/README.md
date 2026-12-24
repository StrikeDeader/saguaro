# rc2_window - the rc2 card window's runner (PLAN-rc2-window-scripts.md)

The scripts for the rc2 card window on mangonel (ref/CARD-WINDOW-2.md), written and dry-run WITHOUT cards.
The manager runs them on the box; nothing here touches a GPU itself.

## The one command

```
python3 tools/card_tests/rc2_window/window.py \
    --nc-config <NemoChonk run config.json> --gl-config <Glimmer run config.json> \
    --build-dir <the ctest build tree> \
    --nc-files <nc1.gguf> ... <nc5.gguf> --gl-files <gl1.gguf> ... <gl6.gguf> \
    --cards 0,1,2,3 --out scratch/rc2_window
```

Everything else has a default (the five steps run in order; `--steps 1,3,5` narrows them, `--force`
re-runs what passed, `--summary-only` rebuilds the table without running).  The run refuses to start
unless the cards are held by us (a live `tools/card_hold.py` hold covering `--cards` - this environment's
`SAGUARO_HOLD_TOKEN`, or one the run takes itself; a foreign hold is a refusal) and unless the
llm-gpu-clocks lock takes (`--clocks-cmd`, default `sudo -n llm-gpu-clocks lock`).  Resumable: restart the
same command after a crash or a time limit - a PASSed step is skipped, the rest runs on.  Each step's
result is one JSON line in `<out>/results.jsonl`, its output in `<out>/logs/<step>.log`, and the summary
table (item | off | on | change % | identical? | verdict - **slower or not identical ships "turn OFF by
default"**) lands in `<out>/summary.md`.

## The steps and their time limits (defaults; `--limit NAME=SECONDS` / `--limit-all`)

| # | step | what it measures | default limit |
|---|------|------------------|---------------|
| 1 | device-parity | `glm_model_test` + `nemochonk_model_test` first by name, then the `nemochonk-device`, `glimmer` and `gpu` ctest labels | 45 min |
| 2 | files-load | every offered GGUF (5 NemoChonk Nano + 6 Glimmer, paths as arguments) loads and answers one greedy prompt, the answer kept under `<out>/answers/`; a file not on disk is "not here", not a failure | 4 h |
| 3 | switches | `switches.json`'s arms off/on (NEMOCHONK_MMVQ_IL, NEMOCHONK_GDP_FUSED, NEMOCHONK_GDP_ROLLBACK on/snapshot, SAGUARO_GLM_MMVQ, GLM_TP_FUSE): greedy output identical?, tokens/s of 3 answers of 512 tokens a side, sides rotated per round; every switch is read at load, so the sides alternate loads (a `"reload": false` entry instead keeps both sides' servers up at once and interleaves the requests between them - two servers, one request stream, not one session) | 3 h |
| 4 | layouts | `layouts.json`'s NemoChonk arms (today's default, TP2 x 2 stages via `layout: tp-stages`, + `NEMOCHONK_EP`) on the window's cards: one chat and two chats, per-card busy at 10 Hz beside each run | 1.5 h |
| 5 | glimmer | one verify pass timed at 4 / 8 / 16 rows (`--verify-rows`, the draft width is rows minus `--rows-offset`), drafted vs undrafted greedy identical, the draft acceptance off the engine's own done line, one and two chats | 1.25 h |

## The tables the manager may edit

- `switches.json` - one entry per switch: `model` (nc/gl), `item`, the `off`/`on` arms (`env` and/or `args`
  overrides), `reload` (true: one server per answer - every switch the engines read with `getenv` at load).
- `layouts.json` - one entry per layout arm: `name`, top-level config `keys` (e.g. `"layout": "tp-stages"`),
  `env`, `args`, and the `chats` list.

## The test (no card, no GPU)

```
python3 -m unittest tools.card_tests.rc2_window.test_window
```

The fake server and fake ctest (`fakes.py`) walk the whole runner on a card-less box: the full five-step
run, a failing step, a timeout (the step's group stopped - own pids only), a restart in the middle, the
guard's two refusals, and the summary's verdict rule.  9 tests.