"""tools/saguaro_top/main.py - the run loop (CLI1 step 4; CLI3 the entry points; S10 the dashboard).

    ./saguaro.sh monitor    saguaro.py --monitor    python3 -m tools.saguaro_top
    (`monitor`'s alias is `stats`, the flag `--stats`)
    [--config saguaro-<model>.json | --url http://host:port]
    [--host 127.0.0.1] [--port 8080] [--key K | $SAGUARO_API_KEY]
    [--interval 1] [--colors truecolor|256|16|none]
    [--graph braille|block|ascii] [--vt100] [--once]

By default the Monitor opens Saguaro's own dashboard screen (tools/setup_dash.py's Dashboard, the same look as the
foreground screen) attached to the running server, refreshing once a second; q quits, b cycles its graphs braille /
block (T1; `--graph braille|block` pins them at the start).  The plain renderer in this
package (stdlib only) stays for `--once` and `--plain` (one frame / log lines with no escape code at all) and for
`--vt100` (no Textual), and it is the fallback when Textual is not installed - one line says so, its output is
unchanged.

Every tick: GET /health then GET /metrics on the engine's own port - the server's bookkeeping
answers, the model is never woken.  A failed fetch keeps the last frame and marks it
"disconnected" in the state pill; the loop never crashes on a bad fetch.  Ctrl+C (or SIGTERM)
restores the terminal cleanly.

--config is the installed run config (saguaro-<model>.json): it gives the port and the key.
On a llama-swap host point --url at the engine's own port, not the swap's - /metrics is the
engine's, and the swap answers for every model without it.

Keys (keys.py, plain frames): q quit, c the colour level, g the graph mode, p pause the refresh, ? a help
line pinned to the bottom; the current levels show in it.  --once prints one frame and exits (exit 1 when the
fetch failed - for scripts, tests and logs); --plain pins the colours to none and writes one plain frame per
interval without ever touching the screen driver, so the output holds no escape code at all (for logs).
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

from . import caps, fetch, keys, render, screen, view


def dashboard_app(base: str, key: str, interval: float, graph: str | None = None):
    """The dashboard screen of tools/setup_dash.py as a standalone app (ImportError without Textual).  graph
    (T1): --graph braille|block pins the screen's graphs; anything else (ascii) leaves the screen's own
    detection - a plain terminal never got braille anyway."""
    tools_dir = str(Path(__file__).resolve().parents[1])
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import setup_dash                                    # noqa: PLC0415 - only when Textual is there
    return setup_dash.MonitorApp(base, key, interval, graph=graph)


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="saguaro-monitor",
        description="a terminal Monitor for the Saguaro engine: its dashboard screen attached to a running server "
                    "(-once / --plain / --vt100 use the plain renderer instead; the run config gives the port and "
                    "the key; on a llama-swap host, point --url at the engine's own port, not the swap's)")
    ap.add_argument("--url", help="the engine's base URL (default http://HOST:PORT)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int,
                    help="the engine's port (default: the --config's \"port\", else 8080)")
    ap.add_argument("--key", help="the server's API key; beats --config and $SAGUARO_API_KEY")
    ap.add_argument("--config", help="the run config JSON (saguaro-<model>.json): its \"port\" and "
                                     "\"api_key\" are used for the connection")
    ap.add_argument("--interval", type=float, default=1.0, help="refresh seconds (default 1)")
    ap.add_argument("--timeout", type=float, default=4.0, help="fetch timeout seconds")
    ap.add_argument("--colors", choices=caps.COLOR_LEVELS, help="force a colour level (plain frames)")
    ap.add_argument("--graph", choices=caps.GRAPH_MODES,
                    help="force a graph mode (plain frames; on the dashboard screen braille|block pins its graphs, "
                         "b cycles them live)")
    ap.add_argument("--vt100", action="store_true",
                    help="vintage terminal: no Textual - no colour, ascii graphs, VT100 escape codes only")
    ap.add_argument("--once", action="store_true",
                    help="print one plain frame and exit (for scripts, tests and logs)")
    ap.add_argument("--plain", action="store_true",
                    help="no escape codes at all: one plain frame per interval (for logs)")
    return ap.parse_args(argv)


def plain_run(args: argparse.Namespace, base: str, key: str, c: caps.Caps) -> int:
    """The plain renderer (this package, stdlib only): the frames view.build draws, unchanged since CLI3."""
    state = {"health": None, "metrics": None, "error": None}

    def fetch_tick() -> None:
        try:
            state["health"] = fetch.get_json(base + "/health", key, args.timeout) or state["health"]
            state["metrics"] = fetch.get_json(base + "/metrics", key, args.timeout) or state["metrics"]
            state["error"] = None
        except fetch.FetchError as e:
            state["error"] = str(e)

    def frame(cur: dict, size: tuple[int, int], footer: str | None = None) -> list[str]:
        w, h = size
        rend = render.Renderer(cur["color"], vt100=c.vt100)
        return view.build(state["metrics"], state["health"], rend, cur["graph"],
                          w, h, state["error"], footer=footer)

    if args.once:
        fetch_tick()
        # --plain wins over --colors here too: a single frame with no escape code at all
        cur = {"color": "none" if args.plain else c.color_level, "graph": c.graph}
        sys.stdout.write("\n".join(frame(cur, shutil.get_terminal_size((80, 24)))) + "\n")
        return 1 if state["error"] else 0

    if args.plain:
        # --plain: no escape codes at all - the colours are pinned to none, the screen driver
        # never runs, and every interval appends one frame to the stream (a log)
        cur = {"color": "none", "graph": c.graph}
        try:
            while True:
                started = time.monotonic()
                fetch_tick()
                sys.stdout.write("\n".join(frame(cur, shutil.get_terminal_size((80, 24)))) + "\n")
                sys.stdout.flush()
                nap = args.interval - (time.monotonic() - started)
                if nap > 0:
                    time.sleep(nap)
        except KeyboardInterrupt:
            return 0

    cur = {"color": c.color_level, "graph": c.graph, "paused": False, "help": False}
    scr = screen.Screen(sys.stdout, vt100=c.vt100)
    keyboard = keys.Keys()
    scr.start()
    keyboard.start()
    try:
        while True:
            started = time.monotonic()
            if not cur["paused"]:
                fetch_tick()                              # paused: the frame holds, the port rests
            footer = _status(cur) if cur["paused"] or cur["help"] else None
            scr.draw(frame(cur, scr.size(), footer))
            deadline = started + max(args.interval, 0.05)
            while time.monotonic() < deadline:            # the nap, waking on any keypress
                ch = keyboard.poll(min(0.2, deadline - time.monotonic()))
                if ch is None:
                    continue
                if keys.apply_key(cur, ch):
                    return 0                              # q
                break                                     # c/g/p/?: redraw the change at once
    except KeyboardInterrupt:
        return 0
    finally:
        keyboard.stop()
        scr.stop()
        sys.stdout.write("\n")


def run(args: argparse.Namespace) -> int:
    cfg = fetch.pick_config(args.config)          # the run config gives the port and the key
    port = args.port or (cfg.get("port") if isinstance(cfg.get("port"), int) else None) or 8080
    base = (args.url or f"http://{args.host}:{port}").rstrip("/")
    key = fetch.pick_key(args.key, args.config)
    if args.once or args.plain or args.vt100:
        # the plain renderer stays exactly for these: log lines and vintage terminals (S10)
        c = caps.detect(colors=args.colors, graph=args.graph, vt100=args.vt100)
        return plain_run(args, base, key, c)
    try:
        app = dashboard_app(base, key, args.interval, args.graph)
    except ImportError:
        print("Textual is not installed (./saguaro.sh --setup installs it): the plain Monitor instead")
    else:
        return app.run() or 0
    c = caps.detect(colors=args.colors, graph=args.graph, vt100=args.vt100)
    return plain_run(args, base, key, c)


def _status(cur: dict) -> str:
    """The bottom line while something is off the normal frame: the pause, or the keys' help
    (which doubles as the readout of the levels c and g just changed)."""
    if cur["help"]:
        return (f"q quit  \u00b7  c colours: {cur['color']}  \u00b7  g graph: {cur['graph']}  \u00b7  "
                f"p {'resume' if cur['paused'] else 'pause'}  \u00b7  ? help")
    return "paused - p resumes"


def main(argv=None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
