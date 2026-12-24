"""tools/saguaro_top - Saguaro monitor: a btop-style terminal view of the engine's Monitor figures (CLI1).
(The package folder keeps its internal name; the command is `monitor`, alias `stats`.)

Started by `./saguaro.sh monitor`, `saguaro.py --monitor`, `START-SAGUARO.bat monitor` or
`python3 -m tools.saguaro_top` (CLI3).  It reads the engine server's own port (GET /metrics,
GET /health; the API key from --key, a --config file's "api_key", or SAGUARO_API_KEY - the
installed run config gives the port and the key), so it never wakes an unloaded model: those
endpoints answer from the server's own bookkeeping, the GPU stays parked.  Stdlib only.
Keys while it runs: q quit, c colours, g graph, p pause, ? help; --once and --plain are for
scripts, tests and logs.

    python3 -m tools.saguaro_top --port 8080
    python -m unittest tools.saguaro_top.test_caps tools.saguaro_top.test_render \
                       tools.saguaro_top.test_graphs tools.saguaro_top.test_view \
                       tools.saguaro_top.test_main
"""
