"""tools/saguaro_top/caps.py - what this terminal can do (CLI1 step 1).

One detection pass over the environment and isatty, with the owner's overrides on top:

  colour  COLORTERM=truecolor|24bit -> truecolor; TERM with 256color -> 256; a colour-capable TERM
          -> 16; NO_COLOR, TERM=dumb/empty/vt52/vt100/vt220/vt320, or a pipe (not a tty) -> none.
  graph   braille when the output can carry UTF-8, else ascii.
  --colors truecolor|256|16|none and --graph braille|block|ascii win over all of it.
  --vt100 is Ken's vintage-terminal mode: the colours go to none and the graphs to ascii unless
  overridden, and the screen driver then sticks to escape codes a real VT100 understands.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

COLOR_LEVELS = ("truecolor", "256", "16", "none")
GRAPH_MODES = ("braille", "block", "ascii")

# TERMs with no colour of their own: "dumb" and empty are certain; vt52/vt100/vt220/vt320 are DEC
# hardware that never drew colour (Ken's vintage terminal), so they start at none like dumb does.
PLAIN_TERMS = ("", "dumb", "vt52", "vt100", "vt220", "vt320")


@dataclass
class Caps:
    color_level: str           # one of COLOR_LEVELS
    graph: str                 # one of GRAPH_MODES
    vt100: bool                # VT100-only escape codes in the screen driver


def check_color_level(level: str) -> str:
    if level not in COLOR_LEVELS:
        raise ValueError(f"unknown --colors level {level!r}; want one of {'|'.join(COLOR_LEVELS)}")
    return level


def check_graph(mode: str) -> str:
    if mode not in GRAPH_MODES:
        raise ValueError(f"unknown --graph mode {mode!r}; want one of {'|'.join(GRAPH_MODES)}")
    return mode


def utf8_output(encoding: str | None = None) -> bool:
    """Can stdout carry braille and block characters? UTF-8 encoding, or Python's own replacement
    rule: an unknown encoding with LC_ALL/LANG saying UTF-8 (stdout not flushed yet)."""
    enc = (encoding if encoding is not None else getattr(sys.stdout, "encoding", None) or "")
    enc = enc.replace("-", "").replace("_", "").lower()
    if enc.startswith("utf8"):
        return True
    if enc in ("", "utf", "utf8"):
        loc = (os.environ.get("LC_ALL") or os.environ.get("LC_CTYPE") or os.environ.get("LANG") or "")
        return "utf8" in loc.replace("-", "").replace("_", "").lower()   # (en_US.UTF-8, C.utf8)
    return False


def detect_color_level(env: dict, is_tty: bool, override: str | None = None) -> str:
    if override is not None:
        return check_color_level(override)
    if not is_tty:
        return "none"
    if (env.get("NO_COLOR") or "") != "":            # the NO_COLOR standard: any non-empty value
        return "none"
    term = (env.get("TERM") or "").lower()
    if term in PLAIN_TERMS:
        return "none"
    colorterm = (env.get("COLORTERM") or "").lower()
    if colorterm in ("truecolor", "24bit"):
        return "truecolor"
    if "256color" in term:
        return "256"
    return "16"


def detect_graph(is_tty: bool, vt100: bool, override: str | None = None,
                 encoding: str | None = None) -> str:
    if override is not None:
        return check_graph(override)
    if vt100 or not is_tty:
        return "ascii"
    return "braille" if utf8_output(encoding) else "ascii"


def detect(env: dict | None = None, is_tty: bool | None = None, colors: str | None = None,
           graph: str | None = None, vt100: bool = False, encoding: str | None = None) -> Caps:
    """The whole picture: env (default os.environ), is_tty (default stdout's), the overrides from
    the command line, and --vt100.  --colors / --graph still win inside --vt100 mode."""
    env = os.environ if env is None else env
    if is_tty is None:
        try:
            is_tty = sys.stdout.isatty()
        except Exception:
            is_tty = False
    if colors is None and vt100:
        colors = "none"
    color_level = detect_color_level(env, is_tty, colors)
    graph_mode = detect_graph(is_tty, vt100, graph, encoding)
    return Caps(color_level=color_level, graph=graph_mode, vt100=vt100)
