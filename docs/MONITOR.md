# The terminal Monitor: `saguaro monitor`

`./saguaro.sh monitor` - alias `stats`; `saguaro.py --monitor`, `START-SAGUARO.bat monitor` - opens **Saguaro's own
dashboard** in the terminal: the same screen the foreground run shows (tools/setup_dash.py, the boxes and big digits
in the dashboard's desert colours), attached to a running server. It polls the server's `GET /metrics` once a second
and draws the web Monitor's sections in the same order and wording:

- **Throughput** - the decode speed big (one answer's own, the engine's total while several chats write - past 999.9
  in the web's shortened words, 1.2k), prefill
  beside it, both over the last minute: chats · peak · all chats; the time per token, the VRAM hit, the drafts kept
  and the request count in fixed slots.
- **Now** - what every running request is doing right now (reading N of M, thinking, writing, a tool call, stepped
  aside), each with its priority badge.
- **Conversations** - one row per conversation, parallel contexts and all: live, parked in RAM or on disk, its
  priority spelled out (**High / Normal / Low**, "–" when the row carries none - a terminal has no tooltip for the web
  badge's H / N / L), its context used, cache, output, tok/s and time; the idle rest folds into "N more idle".
  Every column - and the header - sits in one fixed width, the longest value it can ever hold ("Tool call" keeps
  nine cells so "Thinking" never moves what follows, the cache keeps eight so 9.9 GB and 100 GB do not either); a
  count that could still grow takes a k/M suffix instead of widening, and only the conversation's words flex.
- **Context** and **Experts** - the context in use against the ceiling with the K/V split (VRAM / RAM / parked) and
  where the routed experts live on this engine.
- **GPUs** and **System** - one row a card (load, VRAM, power, temp, PCIe, and an "All" totals row) over the system
  strip; **Recent requests** - the table with each one's priority, reused % and took m:ss, and the totals strip. Its
  numeric columns are fixed too; a box too narrow to hold the whole set of columns gives up whole columns (the GPUs
  table the load bar then the PCIe link, Recent requests the API and Prefill columns) rather than clip its own
  numbers, so which figures show depends on the box, never on a changing value.

The card above the boxes names what runs there the way the web Monitor's header does: the model's own name first, then
its quant exactly as the server named it, then its context in the web app's words ("1M context", never "1024K").

Nothing jumps: every figure sits in a fixed-width slot, "–" in the same slot when it does not apply. The loading box
shows while the attached server still has no numbers. `q` quits, ↑↓ / PgUp PgDn scroll; it fits 100x30 and folds its
rows on 80 columns.

It reads `GET /health` and `GET /metrics` - both answer from the server's bookkeeping - so it **never wakes an
unloaded model**: the GPU stays parked while you watch. Saguaro itself has to be running (the usual `./saguaro.sh`
starts the model and its server); `monitor` is only a viewer, it starts nothing. Textual (MIT, in the venv from the
setup) draws the screen; where Textual is not installed, one line says so and the plain renderer takes over.

```
    ./saguaro.sh monitor                    the usual case: the run config gives the port and the key
    ./saguaro.sh monitor --config saguaro-qwen3.8-flash-next.json
    ./saguaro.sh monitor --url http://127.0.0.1:8080
    ./saguaro.sh monitor --host 192.168.1.20 --port 8080 --key SECRET
    SAGUARO_API_KEY=... ./saguaro.sh monitor    the key from the environment instead
```

On a **llama-swap** host, point it at the engine's own port - `--url http://127.0.0.1:<the engine's port>`. The
swap's port answers for every model and does not have `/metrics`; the engine's does. `--help`
(`monitor --help`) says this too.

## The plain renderer: `--once`, `--plain`, `--vt100`

The old btop-style plain frames (the stdlib-only core in `tools/saguaro_top`) stay for scripts, logs and vintage
terminals, and as the fallback without Textual. Its output is unchanged: one dense screenful of the same figures -
the header pill, the decode and prefill numbers with their history graphs, NOW, the conversations, the GPUs, the
experts and context bars and the system strip. Every live figure sits in a fixed-width slot, "-" where a figure does
not apply, nothing jumps.

```
    ./saguaro.sh monitor --once >> saguaro-monitor.log    one frame and exit (1 when the fetch failed)
    ./saguaro.sh monitor --plain --interval 60            one plain frame a minute into a log: no escape code at all
    ./saguaro.sh monitor --vt100                          a vintage terminal: no Textual, no colour, ASCII, VT100 codes
    python3 -m tools.saguaro_top --once ...               the same view as a library
```

Plain-mode keys: `q` quit, `c` the colour level (truecolor / 256 / 16 / none), `g` the graph mode
(braille / block / ascii), `p` pause the refresh, `?` the keys' help line with the current levels. The levels detect
themselves: `COLORTERM=truecolor` for truecolor, a `*256color*` TERM for 256; `NO_COLOR`, `TERM=dumb`, a vt52-vt320
TERM or not a terminal at all: no colour; braille dots when the output carries UTF-8, ASCII otherwise. The plain
frame needs at least 80 columns and 24 rows; on shorter screens whole sections drop in a fixed order (the system
strip, then Experts and Context, then the Conversations table).

## Options

| option | |
| --- | --- |
| `--config FILE` | the installed run config (`saguaro-<model>.json`): its `"port"` and `"api_key"` drive the connection |
| `--url URL` | the engine's base URL, for everything else |
| `--host H` `--port N` | default `127.0.0.1` and the config's port (else 8080); `--port` beats the config |
| `--key K` | the server's API key; beats the config and `$SAGUARO_API_KEY` |
| `--interval S` | refresh seconds (default 1) |
| `--timeout S` | fetch timeout seconds (plain frames; default 4) |
| `--colors truecolor\|256\|16\|none`, `--graph braille\|block\|ascii` | plain frames: pin what would be detected |
| `--vt100` | vintage: no Textual - no colour, ASCII graphs, VT100 escape codes only |
| `--once` | one plain frame and exit (1 if the fetch failed): for scripts, tests and logs |
| `--plain` | no escape codes at all, one plain frame per interval (for logs) |
