"""(PLAN-conv-titles step 4c) The grouped Conversations table's page tests: the grouping's pure model
(convGroups / convFoldGroups), the rendered table - a session's rows folded into ONE group row carrying the
session's label, its turn count continuing across compactions, its "compacted N x" mark and its expand toggle,
rows without a session id passing through untouched - the expanded session's earlier conversations with their
turns, context and cache, both themes carrying the same markup (the colours are tokens), and phone width.  The
page's own modules run in Node the way serve.test_dashboard runs them - skipped without it."""

import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from serve.test_dashboard import PAGE_STUBS

ROOT = Path(__file__).resolve().parents[1]

# render a vnode tree to its markup, as serve.test_dashboard does: the components' hooks run inside preact's
# render (the page renders through a cap component below), renderAll only stringifies what they returned
RENDER = """
const esc = (s) => String(s).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll('"', "&quot;");
const renderAll = (v) => { if (v == null || typeof v === "boolean") return "";
  if (Array.isArray(v)) return v.map(renderAll).join("");
  if (typeof v !== "object") return esc(v);
  if (typeof v.type === "function") return renderAll(v.type(v.props));
  const at = Object.entries(v.props).filter(([k, x]) => k !== "children" && !k.startsWith("on") && x != null && x !== false)
    .map(([k, x]) => ` ${k}="${esc(x)}"`).join("");
  return `<${v.type}${at}>${renderAll(v.props.children)}</${v.type}>`; };
const has = (s, ...subs) => subs.map((x) => s.includes(x));
"""

# one session ("s1": two engine conversations, compacted twice, a client title on every row) and one session-less
# conversation, in the server's order (most recently used first); the session record carries the summaries of its
# conversations (oldest first), the turns continuing across the compactions and the last compaction's story
SM = """
const sm = {live: {conversations: [
  {id: 11, api: "openai", words: "and the tests pass now", title: "Fix the llama", session: "s1", turns: 4,
   context_used: 50000, turn: {state: "writing", tok_s: 30.0, generated: 10, max_tokens: 200, elapsed_s: 4}},
  {id: 10, api: "openai", words: "here is the conversation so far", title: "Fix the llama", session: "s1", turns: 3,
   state: "idle", idle_s: 60, context_used: 200000, out_last: 40},
  {id: 9, api: "web", words: "a chat that names no session", turns: 2, state: "idle", idle_s: 10, context_used: 900}],
  conversation_sessions: [
  {session: "s1", label: "Fix the llama", turns: 7, compacted: 2, last_compaction_at: 100.0,
   last_compaction_ctx: 102400,
   convs: [{id: 10, label: "Fix the llama", turns: 3, ctx: 200000, vram: 3221225472, ram: 1073741824,
            compaction: true, at: 90},
           {id: 11, label: "Fix the llama", turns: 4, ctx: 50000, vram: null, ram: null, compaction: false,
            at: 100}]},
  {session: "s2", label: "", turns: 1, compacted: 0, convs: [{id: 8, label: "", turns: 1, ctx: 900, vram: null,
   ram: null, compaction: false, at: 50}]},
 ], chats: []},
 requests: [], requests_kept: 0,
 totals: {since: 1795905112.18, requests: 1, prompt_tokens: 1000, reused: 500, output_tokens: 10,
          prompt_ms: 100, decode_ms: 200, read_s: 1, decode_s: 2},
 loop_guard: {detected: 0, penalised: 0, stopped: 0, tool_repeats: 0, on: true},
 engine: {}, hardware: {gpus: []}, hardware_static: {},
 context: {capacity: {tokens: 8388608, slots: 8, kind: "positional", max_context: 1048576}},
 time: 200.0};
"""


@unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
class ConvTitlesUI(unittest.TestCase):
    def node(self, body):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.mjs"
            p.write_text(PAGE_STUBS + RENDER + SM + body, encoding="utf-8")
            r = subprocess.run(["node", str(p), (ROOT / "serve" / "web").resolve().as_uri()],
                               capture_output=True, encoding="utf-8", timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_conv_groups_folds_a_sessions_rows_into_one_group(self):
        # the grouping's model: a session's conversations collapse into ONE entry at the place of its FIRST row
        # (the server's order: most recently used first), carrying the session's label, its turns across the
        # compactions, its compaction story and the summaries of its conversations; a row whose session has no
        # record (or none at all) passes through untouched, and a session record with no label falls back to the
        # row's own label
        got = self.node("""
const mo = await import(web + "/monitor.js");
const convs = sm.live.conversations.concat([
  {id: 8, api: "web", words: "the other session", turns: 1, state: "idle", idle_s: 5, context_used: 900,
   session: "s2"}]);
const items = mo.convGroups(convs, sm.live.conversation_sessions);
const s1 = items.find((x) => x.kind === "session" && x.session === "s1");
const s2 = items.find((x) => x.kind === "session" && x.session === "s2");
console.log(JSON.stringify({
  kinds: items.map((x) => x.kind),
  s1: s1 && {label: s1.label, turns: s1.turns, compacted: s1.compacted, current: s1.current.id,
             lastAt: s1.last_compaction_at, lastCtx: s1.last_compaction_ctx, convs: s1.convs.map((s) => s.id)},
  s2: s2 && {label: s2.label, turns: s2.turns, compacted: s2.compacted, current: s2.current.id},
  plain: items.filter((x) => x.kind === "conv").map((x) => x.row.id)}));""")
        self.assertEqual(got["kinds"], ["session", "conv", "session"])   # (s1's two rows fold into one)
        self.assertEqual(got["s1"], {"label": "Fix the llama", "turns": 7, "compacted": 2, "current": 11,
                                     "lastAt": 100.0, "lastCtx": 102400, "convs": [10, 11]})
        self.assertEqual(got["s2"]["label"], "the other session")               # (no label: the row's own)
        self.assertEqual(got["plain"], [9])

    def test_conv_fold_groups_puts_the_running_groups_first(self):
        # the fold over the grouped entries: five at most, the running ones first (a group whose CURRENT
        # conversation runs, a plain row that runs), the idle rest behind "Show N more idle"
        got = self.node("""
const mo = await import(web + "/monitor.js");
const mk = (id, run, session) => session
  ? {kind: "session", session, label: "s" + id, turns: 1, compacted: 0, current: {id, turn: run ? 1 : null}, convs: []}
  : {kind: "conv", row: {id, turn: run ? 1 : null}};
const items = [mk(1, false, "a"), mk(2, true, null), mk(3, false, null), mk(4, true, "b"),
               mk(5, false, "c"), mk(6, false, null), mk(7, true, null)];
const {shown, more} = mo.convFoldGroups(items);
console.log(JSON.stringify({shown: shown.map((x) => (x.kind === "session" ? x.current : x.row).id),
                            more: more.map((x) => (x.kind === "session" ? x.current : x.row).id),
                            idleMore: more.filter((x) => !(x.kind === "session" ? x.current : x.row).turn).length}));""")
        self.assertEqual(got["shown"], [2, 4, 7, 1, 3])        # (the three running, then two idle)
        self.assertEqual(got["more"], [5, 6])
        self.assertEqual(got["idleMore"], 2)                    # (… the button's count)

    def test_the_grouped_table_shows_one_row_per_session(self):
        # the rendered table: the session's ONE row - its current conversation's state/context/tok-s, the
        # session's label, the turns continuing across the compactions, the "compacted N x" mark (its tooltip:
        # the last one's time and context) and the expand toggle - while the session-less row passes through
        # untouched and the session's earlier conversation has NO row of its own
        got = self.node("""
const mo = await import(web + "/monitor.js");
const {html, render} = await import(web + "/preact.js");
document.createElementNS = (ns, t) => el;
document.createTextNode = (s) => ({nodeType: 3, nodeValue: s, data: s});
let page = "";
const cap = () => { st.S.conn = "ok"; st.S.metrics = sm; page = renderAll(mo.MonitorPage()); return null; };
render(html`<${cap}/>`, el);
const p = page;
console.log(JSON.stringify({
  group: has(p, '#11</b>Fix the llama', ">compacted 2×</span>", 'class="conv-mark" title="compacted 2× · the last 1m ago, at 100K of context"',
             'class="conv-toggle" aria-expanded="false"', "Show this session's 1 earlier conversation", "<td>7</td>",
             ">50.0k<", ">Writing<"),
  plain: has(p, '#9</b>a chat that names no session'),
  sub: p.includes("1 active · 3 in slots or parked"),
  earlierHasNoRow: !p.includes("#10</b>"),
  collapsed: !p.includes("conv-detail")}));""")
        self.assertEqual(got["group"], [True] * len(got["group"]), [x for x in got["group"] if not x])
        self.assertEqual(got["plain"], [True])
        self.assertTrue(got["sub"])
        self.assertTrue(got["earlierHasNoRow"])
        self.assertTrue(got["collapsed"])

    def test_the_expanded_session_lists_its_earlier_conversations(self):
        # the expanded row: the session's earlier engine conversations (the compaction summary request included),
        # each with its label, its turns, its context and where its cache still sits (VRAM / RAM), the compaction
        # one marked - and the session's CURRENT conversation not listed twice; a session with nothing earlier
        # renders nothing
        got = self.node("""
const mo = await import(web + "/monitor.js");
const {html, render} = await import(web + "/preact.js");
document.createElementNS = (ns, t) => el;
document.createTextNode = (s) => ({nodeType: 3, nodeValue: s, data: s});
const x = mo.convGroups(sm.live.conversations, sm.live.conversation_sessions)
  .find((g) => g.kind === "session" && g.session === "s1");
const detail = renderAll(mo.ConvSessionDetail({x}));
const solo = mo.convGroups([{id: 11, turn: null}], [{session: "s1", label: "Fix the llama", turns: 4, compacted: 0,
  convs: [{id: 11, label: "Fix the llama", turns: 4, ctx: 50000, vram: null, ram: null, compaction: false}]}])[0];
console.log(JSON.stringify({
  detail: has(detail, "Earlier conversations of this session", "#10</b>Fix the llama", ">3 turns<", ">200k ctx<",
              '>3.0</span><span class="u">GB VRAM<', '>1.0</span><span class="u">GB RAM<',
              'class="conv-mark conv-mark--compaction"', ">compaction<"),
  noCurrentTwice: !detail.includes("#11</b>"),
  solo: renderAll(mo.ConvSessionDetail({x: solo}))}));""")
        self.assertEqual(got["detail"], [True] * len(got["detail"]), [x for x in got["detail"] if not x])
        self.assertTrue(got["noCurrentTwice"])
        self.assertEqual(got["solo"], "")

    def test_both_themes_carry_the_same_grouped_table(self):
        # the theme is a CSS affair (tokens.css' per-theme colours over the same markup): the grouped table
        # renders identically under dark and light - nothing in it branches on the theme
        got = self.node("""
const mo = await import(web + "/monitor.js");
const {html, render} = await import(web + "/preact.js");
document.createElementNS = (ns, t) => el;
document.createTextNode = (s) => ({nodeType: 3, nodeValue: s, data: s});
let dark = "", light = "";
const cap = () => { st.S.conn = "ok"; st.S.metrics = sm;
  document.documentElement.dataset.theme = "dark"; dark = renderAll(mo.MonitorPage());
  document.documentElement.dataset.theme = "light"; light = renderAll(mo.MonitorPage()); return null; };
render(html`<${cap}/>`, el);
console.log(JSON.stringify({same: dark === light,
  grouped: has(dark, '#11</b>Fix the llama', ">compacted 2×</span>", 'class="conv-toggle"')}));""")
        self.assertTrue(got["same"])
        self.assertEqual(got["grouped"], [True] * len(got["grouped"]))

    def test_the_grouped_table_renders_on_a_phone_width(self):
        # (max-width: 767px): the page's phone header and the grouped table together - the table scrolls inside
        # its card, nothing of the grouping is lost
        got = self.node("""
globalThis.matchMedia = (q) => ({matches: q === "(max-width: 767px)", addEventListener: noop, addListener: noop});
const mo = await import(web + "/monitor.js");
const {html, render} = await import(web + "/preact.js");
document.createElementNS = (ns, t) => el;
document.createTextNode = (s) => ({nodeType: 3, nodeValue: s, data: s});
let page = "";
const cap = () => { st.S.conn = "ok"; st.S.metrics = sm; page = renderAll(mo.MonitorPage()); return null; };
render(html`<${cap}/>`, el);
console.log(JSON.stringify({phone: has(page, 'class="chat-head chat-head--float"', 'model-btn--phone'),
  grouped: has(page, '#11</b>Fix the llama', ">compacted 2×</span>", 'class="conv-toggle"',
               '#9</b>a chat that names no session')}));""")
        self.assertEqual(got["phone"], [True] * len(got["phone"]))
        self.assertEqual(got["grouped"], [True] * len(got["grouped"]))


class ConvTitleStyles(unittest.TestCase):
    def test_the_group_styles_carry_both_themes(self):
        # the new rules name no colour of their own: every one comes from a token, and every token the rules use
        # is defined per theme in tokens.css (dark and light alike)
        css = (ROOT / "serve" / "web" / "monitor.css").read_text(encoding="utf-8")
        block = css[css.index("/* PLAN-conv-titles step 4"):css.index("/* a finished request's status")]
        for sel in [".conv-extra", ".conv-mark {", ".conv-mark--compaction", ".conv-toggle", ".conv-detail td",
                    ".conv-detail__head", ".conv-detail__list", ".conv-detail__row", ".conv-cache"]:
            self.assertIn(sel, block, sel)
        self.assertIsNone(re.search(r"#[0-9a-fA-F]{3}", block), "a hard-coded colour snuck into the group styles")
        tokens = (ROOT / "serve" / "web" / "tokens.css").read_text(encoding="utf-8")
        for tok in ["--st-warn-tint", "--st-warn-text", "--st-surface-2", "--st-ink-soft", "--st-ink-muted",
                    "--st-ink", "--st-accent"]:
            self.assertGreaterEqual(tokens.count(f"{tok}:"), 2, f"{tok} is not defined per theme")


if __name__ == "__main__":
    unittest.main()