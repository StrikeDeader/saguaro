"""How the setup's screen (setup_tui.py) looks: binsider's layout (github.com/orhun/binsider) in the dashboard's
desert colours (serve/web/tokens.css, its dark :root tokens) - the palette, the logo, the pieces of text the screen
draws, its layout, the Ctrl+C question and the output box.  One palette module: no screen keeps colours of its own.
Nothing here runs a command or waits for the setup.
"""
from __future__ import annotations

import re
import time

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.theme import Theme
from textual.widgets import OptionList, RichLog, Static

STEP_LINE = re.compile(r"=== Step (\d+): (.*) ===$")   # (Bridge.step's line)
# the dashboard's desert dark theme (serve/web/tokens.css :33-60); EDGE: the outer boxes, a step brighter than its
# card lines.  The Maya roles map one to one: BG = --st-bg, SURFACE3 = --st-surface-3, LINE = --st-line,
# EDGE = --st-line-strong, INK / INK_SOFT / MUTED = --st-ink / --st-ink-soft / --st-ink-muted,
# ACCENT = --st-accent (the saguaro green), ACCENT2 = --st-accent-2 (the logo's sunset), ACCENT_TEXT =
# --st-accent-text, INFO_TEXT = --st-info-text, OK / OK_TEXT / WARN / DANGER = --st-ok / --st-ok-text /
# --st-warn / --st-danger.  FAINT (a hint's faintest ink) and TINT (--st-accent-tint) are the desert mixes
# their Maya kinds were.
BG, SURFACE3, LINE, EDGE = "#1c1714", "#3b322b", "#372e27", "#4a3f36"
INK, INK_SOFT, MUTED, FAINT = "#f3ece4", "#d8ccbf", "#ab9b8b", "#5c524a"
ACCENT, ACCENT2, ACCENT_TEXT, INFO_TEXT = "#62bd7c", "#f2643c", "#93d8a7", "#7dd3fc"
OK, OK_TEXT, WARN, DANGER, TINT = "#34d399", "#6ee7b7", "#fbbf24", "#fb7185", "#263024"
THEME = Theme(name="desert", primary=ACCENT, secondary=ACCENT2, accent=ACCENT, foreground=INK, background=BG,
              surface="#26201b", panel="#2f2822", success=OK, warning=WARN, error=DANGER, dark=True)
# the palette's roles under the names the boxes' CSS uses ($maya-* kept as internal names, the way the web's
# tokens.css keeps --maya-side): every screen mixes these into its CSS variables from this one place
SCREEN_VARS = {"maya-edge": EDGE, "maya-line": LINE, "maya-tint": TINT, "maya-muted": MUTED,
               "maya-accent-text": ACCENT_TEXT}
# "maya." in font8x8 (public domain: the IBM PC BIOS font), 2 x 2 of its pixels to a character cell, as binsider's
FONT = {"m": (0x00, 0x00, 0x33, 0x7F, 0x7F, 0x6B, 0x63, 0x00), "a": (0x00, 0x00, 0x1E, 0x30, 0x3E, 0x33, 0x6E, 0x00),
        "y": (0x00, 0x00, 0x33, 0x33, 0x33, 0x3E, 0x30, 0x1F), ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C, 0x00),
        "s": (0x00, 0x00, 0x3E, 0x03, 0x1E, 0x30, 0x1F, 0x00), "g": (0x00, 0x00, 0x6E, 0x33, 0x33, 0x3E, 0x30, 0x1F),
        "u": (0x00, 0x00, 0x33, 0x33, 0x33, 0x33, 0x6E, 0x00), "r": (0x00, 0x00, 0x3B, 0x6E, 0x66, 0x06, 0x0F, 0x00),
        "o": (0x00, 0x00, 0x1E, 0x33, 0x33, 0x33, 0x1E, 0x00)}
QUADRANTS = " ▘▝▀▖▌▞▛▗▚▐▜▄▙▟█"


def big(word: str) -> list:
    """`word` in FONT: its rows of quadrant characters, the blank ones left out, all as wide as the widest."""
    px = [[FONT[c][r] >> b & 1 for c in word for b in range(8)] for r in range(8)]
    rows = ["".join(QUADRANTS[px[r][x] | px[r][x + 1] << 1 | px[r + 1][x] << 2 | px[r + 1][x + 1] << 3]
                    for x in range(0, len(px[0]), 2)) for r in range(0, 8, 2)]
    width = max(len(row.rstrip()) for row in rows)
    return [row[:width] for row in rows if row.strip()]


def mix(a: str, b: str, t: float) -> str:
    """The colour `t` of the way from `a` to `b`."""
    pa, pb = ([int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in (a, b))
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(pa, pb))


# the logo's sunset, the three stops the web page paints its gradient with (#f59e0b -> #f2643c -> #e8508a);
# the middle one is the tokens' own second stop (--st-accent-2)
GRADIENT = ("#f59e0b", ACCENT2, "#e8508a")


def grad_col(t: float) -> str:
    """The gradient's colour `t` of the way along its three stops."""
    a, b, u = ((GRADIENT[0], GRADIENT[1], 2 * t) if t < 0.5 else (GRADIENT[1], GRADIENT[2], 2 * t - 1))
    return mix(a, b, u)


def gradient(s: str, style: str = "") -> Text:
    """`s` in the logo's sunset gradient (amber to sunset to rose), column by column."""
    return Text.assemble(*((ch, f"{style} {grad_col(i / max(1, len(s) - 1))}") for i, ch in enumerate(s)))


def bar(frac: float, width: int = 24) -> Text:
    done = round(min(max(frac, 0.0), 1.0) * width)
    return Text.assemble(("━" * done, ACCENT), ("━" * (width - done), SURFACE3))   # the web meters: accent on the
                                                                                   # surface-3 track


def title(text: str, style: str = f"bold {INK}") -> Text:
    """A box title the way binsider sets it into the border: │text│."""
    return Text.assemble(("│", EDGE), (text, style), ("│", EDGE))


def hints(*keys) -> Text:
    """The keys for the bottom border: [Key→ what it does] ..."""
    t = Text()
    for i, (key, what) in enumerate(keys):
        t.append_text(Text.assemble((" [" if i else "[", FAINT), (key, INFO_TEXT), ("→ ", FAINT), (what, INK),
                                    ("]", FAINT)))
    return t


def splash() -> Text:
    tagline = Text.assemble(("Set up a large model ", INK), ("on your own GPUs.", f"italic {ACCENT_TEXT}"))
    lines = [gradient(row, "bold") for row in big("saguaro.")] + [
        tagline, Text("─" * tagline.cell_len, LINE), Text("https://github.com/ksanislo/saguaro", f"italic {INK_SOFT}")]
    return Text("\n", justify="center").join(lines)


def clock(s: float) -> str:
    s = int(s)
    return f"{s}s" if s < 60 else f"{s // 60}m {s % 60:02d}s" if s < 3600 else f"{s // 3600}h {s % 3600 // 60:02d}m"


def styled(kind: str, text: str) -> Text:
    """A line of the output box from a Bridge entry (the text the plain setup prints), or the server's ("live")."""
    if kind == "step":
        name = STEP_LINE.match(text).group(2)
        return Text(f"── {name[:1].upper() + name[1:]}", f"bold {ACCENT_TEXT}")
    line = text[2:] if text.startswith("  ") else text
    if kind == "ok":                                    # "[ok] ..."
        return Text.assemble(("✓ ", OK), (line[5:], INK))
    if kind == "warn":                                  # "[!]  ..."
        return Text.assemble(("! ", f"bold {WARN}"), (line[5:], WARN))
    if kind == "answer":
        return Text.assemble(("› ", ACCENT_TEXT), (line, ACCENT_TEXT))
    if kind == "out":
        return Text.from_ansi(text, style=MUTED)
    if kind == "live":                                  # Saguaro's server: "ready:", warnings, errors stand out
        return Text.from_ansi(text, style=f"bold {OK}" if text.startswith("ready:") else WARN if "WARNING" in text
                              else DANGER if re.search(r"\berror\b|Traceback", text, re.I) else INK_SOFT)
    if line.startswith("> "):                           # a command as it runs
        return Text(line, f"italic {FAINT}")
    return Text.from_ansi(line, style=DANGER if line.lstrip().startswith("[X]") else INK_SOFT)


def card(rows: list) -> Text:
    """The card's lines: Label: value (binsider's info box)."""
    return Text("\n").join(Text.assemble((f"{k}: ", ACCENT_TEXT), v) for k, v in rows)


class Card(Vertical):
    """The card on the screen: a line each, drawn again only when it changes - a terminal underlines a URL it finds,
    and the dashboard's and the API's, written anew with the spinner's line at every tick, flashed."""
    DEFAULT_CSS = """
    Card { height: auto; }
    Card > Static { height: auto; text-wrap: nowrap; text-overflow: ellipsis; }
    """
    LINES = 6

    def compose(self) -> ComposeResult:
        self.shown: list = [None] * self.LINES
        for _ in range(self.LINES):
            row = Static()
            row.display = False                         # (until it has a line)
            row.auto_links = False                      # (no links: else the mouse over a line draws it again)
            yield row

    def show(self, text: Text) -> None:
        lines = (list(text.split("\n")) + [None] * self.LINES)[:self.LINES]
        for k, (row, line) in enumerate(zip(self.query(Static), lines)):
            if line != self.shown[k]:
                came_or_went = (line is None) != (self.shown[k] is None)
                self.shown[k] = line
                row.display = line is not None
                # (a line replaced by another is one row either way: no new layout - at the spinner's and the clock's
                # pace that was most of an idle screen's CPU)
                row.update(line or "", layout=came_or_went)

    @property
    def plain(self) -> str:
        return "\n".join(line.plain for line in self.shown if line is not None)


def setup_card(app, spin: str) -> Text:
    """The card while the setup runs (setup_tui.SetupApp): its step, what runs now, the progress - or, for a
    start without a setup, what runs before Saguaro does (a compile after an update)."""
    n = app.cur
    name = app.titles.get(n, "Starting" if app.steps else "Starting Saguaro")
    if app.pending is not None:
        stopped = "Saguaro stopped" if app.serving is not None else "The setup stopped"
        now = Text(f"{stopped} (below)", f"bold {DANGER}") if app.pending[2] == "fail" else \
            Text("Waiting for your answer (below)", f"bold {WARN}")
    else:
        now = Text.assemble((spin + " ", ACCENT), (app.doing, INK) if app.doing else (app.last, MUTED))
    if app.bar:
        progress = Text.assemble(bar(app.bar[0]), (f" {app.bar[0] * 100:3.0f}%  ", INK), (app.bar[1], MUTED))
    elif app.steps:
        done = sum(app.state[i] in ("done", "warn") for i in range(1, 9))
        progress = Text.assemble(bar(done / 8), (f"  {done} of 8 steps done", MUTED))
    else:
        progress = Text("–", MUTED)
    return card([("Step", Text(f"{n} of 8 · {name}" if 0 < n < 9 else name, INK)), ("Now", now),
                 ("Progress", progress)])


def ctx_words(n) -> str:
    """A context length in the web app's words (serve/web/lib.js ctxfmt): whole megas say M (1048576 is "1M", never
    "1024K"), whole kilos say K, anything else the kilo count with a decimal."""
    n = int(n)
    if n % 1048576 == 0:
        return f"{n // 1048576}M"
    if n % 1024 == 0:
        return f"{n // 1024}K"
    return f"{n / 1000:,.0f}k" if n >= 10000 else f"{n / 1000:,.1f}k" if n >= 1000 else f"{n:,}"


def serving_card(s: dict, spin: str) -> Text:
    """The card while Saguaro runs on the screen: `s` is what the screen knows of its server (setup_tui, ev_serve).
    Its model line names the model first, as the web Monitor's header does (serve/web/monitor.js): /health's
    model_name_pretty, then the quant exactly as the server named it; the setup's own card has no pretty name and says
    what its config labelled (its label holds both parts), or the model id."""
    took = clock(time.monotonic() - s["since"])
    if s["state"] == "ready":
        status = Text.assemble(("● ", OK), ("Ready", f"bold {OK}"), (f" for {took}", MUTED),
                               (f" · last answer {s['speed']}", MUTED) if s["speed"] else "")
    elif s["state"].startswith("Stopped"):
        status = Text(s["state"], f"bold {DANGER}")
    else:
        status = Text.assemble((spin + " ", ACCENT), (s["state"], INK), (f" · {took}", MUTED))
    pretty, label = s.get("name"), s.get("label")           # (/health's model_name_pretty; the setup's own label)
    model = " · ".join(x for x in (pretty or label or s["model"],
                                   s.get("quant") if pretty or not label else None,   # (the label carries the quant)
                                   s.get("context") and f"{ctx_words(s['context'])} context") if x)
    rows = [("Model", Text(model, INK)), ("Dashboard", Text(s["dashboard"], f"bold {INFO_TEXT}")),
            ("API", Text.assemble((s["api"], INK), (" (OpenAI) · ", MUTED), ("/v1/messages", INK),
                                  (" (Anthropic)", MUTED))), ("Status", status)]
    return card(rows)


# the screen's layout: the top bar (tabs), the main box (logo, card, output, a question), the keys in its border
SETUP_CSS = """
    Screen { background: $background; }
    #top { height: 3; border: solid $maya-edge; border-title-align: center; padding: 0 1; }
    #tabs { width: 1fr; text-wrap: nowrap; text-overflow: ellipsis; }
    #where { width: auto; max-width: 40%; padding-left: 2; color: $maya-muted; text-style: italic; text-wrap: nowrap; }
    .narrow #where { display: none; }
    #main { height: 1fr; border: solid $maya-edge; border-subtitle-align: center; padding: 1 2 0 2; }
    #page { height: 1fr; }
    #splash { width: 100%; height: auto; margin-bottom: 1; text-align: center; }
    .short #splash, .tight.asking #splash, .short.asking #card { display: none; }
    #lower { height: 1fr; align-horizontal: center; }
    #card { width: 76; max-width: 100%; height: auto; border: solid $maya-line; padding: 0 1; margin-bottom: 1; }
    #output { width: 100%; max-width: 120; height: 1fr; min-height: 3; border: solid $maya-line; padding: 0 1;
              border-title-align: center; border-subtitle-align: right; background: $background;
              scrollbar-size-vertical: 1; scrollbar-color: $maya-edge; scrollbar-background: $background; }
    #ask { width: 100%; max-width: 120; height: auto; max-height: 75%; margin-top: 1; border: solid $maya-edge;
           border-title-align: center; padding: 0 1; display: none; overflow-y: auto; scrollbar-size-vertical: 1;
           scrollbar-color: $maya-edge; scrollbar-background: $background; }
    #ask.on { display: block; }
    #ask.fail { border: solid $error; }
    #intro { margin-bottom: 1; }
    #options, #options:focus { height: auto; max-height: 12; border: none; padding: 0; background: $background;
                               background-tint: $background 0%; }
    #options > .option-list--option-highlighted,
    #options:focus > .option-list--option-highlighted { background: $maya-tint; color: $maya-accent-text;
                                                        text-style: bold; }
    #about { margin-top: 1; color: $maya-muted; text-style: italic; }
"""
# Ctrl+C's question, over the screen
STOP_CSS = """
    StopScreen { align: center middle; background: $background 60%; }
    #box { width: 64; height: auto; border: solid $maya-edge; border-title-align: center; border-subtitle-align: center;
           background: $background; padding: 1 2; }
    #box OptionList, #box OptionList:focus { height: auto; margin-top: 1; border: none; padding: 0;
                                             background: $background; background-tint: $background 0%; }
    #box OptionList > .option-list--option-highlighted,
    #box OptionList:focus > .option-list--option-highlighted { background: $maya-tint; color: $maya-accent-text;
                                                               text-style: bold; }
"""


class StopScreen(ModalScreen):
    """Ctrl+C: stop the setup - or Saguaro, once it runs?  (Ctrl+C again: yes.)"""

    CSS = STOP_CSS
    BINDINGS = [Binding("escape", "dismiss(False)", show=False)]

    def __init__(self, me: str, serving: bool):
        super().__init__()
        self.me, self.serving = me, serving

    def compose(self) -> ComposeResult:
        with Vertical(id="box"):
            yield Static(Text(f"The dashboard and the API close, and the model leaves the GPUs. {self.me} starts it "
                              "again." if self.serving else f"Everything finished so far is kept: {self.me} continues "
                              "where it stopped. The command running now ends.", INK_SOFT))
            yield OptionList(*(("Keep running", "Stop Saguaro") if self.serving else ("Keep going", "Stop the setup")))

    def on_mount(self) -> None:
        box = self.query_one("#box")
        box.border_title = title("Stop Saguaro?" if self.serving else "Stop the setup?")
        box.border_subtitle = hints(("Enter", "Choose"), ("Esc", "Back"))

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.dismiss(event.option_index == 1)


class Output(RichLog):
    """The output box: back at its last line when its size changes (a question opens or closes below it).  No links in
    it: the mouse over a line would draw it again (and a terminal that underlines URLs blinks them)."""

    def on_mount(self) -> None:
        self.auto_links = False

    def on_resize(self, event: events.Resize) -> None:
        super().on_resize(event)
        if getattr(self.app, "view", None) is None:
            self.scroll_end(animate=False)
