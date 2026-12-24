"""tools/card_tests - the card box's own checks: the four one-run checks and their shared helper
(cardrun.py: pause.py, save_restore.py, end_marker.py, elastic_start.py), the page smoke (page_load.py),
the DS4 W4A8 switch (ds4_w4a8_kl.py), the parking tools (park_beside_stream.py, park_build.py) and the
start/startup scripts their release rows run.

This file exists so the release check's ONE command sees this folder's tests: since 3.11
`python -m unittest discover` skips a folder without an __init__.py (C2).  Each test module still
runs on its own (`python3 tools/card_tests/test_card_checks.py`) - they put this folder on sys.path
themselves - and each is CPU-only: no card, no server, no GPU.  Their scratch output goes under the
install's git-ignored scratch/ folder or the temp dir (TMPDIR), never into the tree.
"""
