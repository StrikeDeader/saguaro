"""serve/test_conversations.py - the Monitor's Conversations rows: one per conversation, not one per request.  A
turn continues a conversation when its prompt starts with exactly that row's LAST PROMPT (minus the open reply's
generation tail) - the part every later turn re-sends byte-for-byte, as the engine's own prefix reuse keys on; an
opening is no identity.  A resumed turn renews its row (turns 1, 2, 3), two chats sharing a system prompt part at
the second turn, a fork takes its own row (the branch that ran first advanced the last prompt), an unrelated request
gets a row of its own; an idle conversation leaves the list.  Against the mock engine (no GPU, no pack).

    cd serve && python -m unittest -q test_conversations
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (ByteTokenizer, MockEngine, RequestStat, Service, client_identity,  # noqa: E402
                          conv_hist_hash, serve)

ROOT = Path(__file__).resolve().parents[1]
KBT = 12672   # (the QFN Q8's own report: 12 QSA layers x 1056 B a position)


def make_svc(info=None, max_context=32768):
    tok = ByteTokenizer()
    eng = MockEngine(tok, "x", max_context=max_context)
    eng.info = dict(eng.info, **(info or {}))
    return Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))


NODE_STUBS = """
const noop = () => {};
const el = new Proxy({}, {get: (t, k) => (k in t ? t[k] : k === "dataset" || k === "style" ? (t[k] = {})
  : k === "classList" ? (t[k] = {add: noop, remove: noop, toggle: noop}) : noop)});
Object.defineProperty(globalThis, "navigator", {value: {userAgent: "node", platform: "node", maxTouchPoints: 0}, configurable: true, writable: true});
globalThis.matchMedia = () => ({matches: false, addEventListener: noop, addListener: noop});
globalThis.localStorage = {getItem: () => null, setItem: noop, removeItem: noop};
globalThis.document = {documentElement: el, body: el, head: el, addEventListener: noop, querySelector: () => null,
                       createElement: () => el};
globalThis.window = globalThis; globalThis.addEventListener = noop;
globalThis.location = {href: "http://x/", hash: "", search: "", pathname: "/"};
globalThis.fetch = () => new Promise(() => {});
const web = process.argv[2];
"""


class Turns(unittest.TestCase):
    """Three turns of one conversation -> one row with turns=3; interleaved conversations keep their own: a resumed
    prompt starts with the row's last prompt, whatever the engine answered with."""

    def setUp(self):
        self.httpd = None
        self._serve("x")

    def _serve(self, script):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, script, max_context=32768)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, messages, **extra):
        body = json.dumps({"messages": messages, **extra}).encode()
        r = urllib.request.Request(self.base + "/v1/chat/completions", data=body,
                                   headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=30) as resp:
            resp.read()

    def convs(self):
        with urllib.request.urlopen(self.base + "/metrics", timeout=30) as resp:
            return json.loads(resp.read())["live"]

    def test_three_turns_of_one_conversation_are_one_row(self):
        msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "count the stars"}]
        self.post(msgs)
        one = self.convs()["conversations"]
        self.assertEqual(len(one), 1)
        self.assertEqual((one[0]["turns"], one[0]["state"]), (1, "idle"))
        msgs += [{"role": "assistant", "content": "Many."}, {"role": "user", "content": "and the moons"}]
        self.post(msgs)
        msgs += [{"role": "assistant", "content": "A few."}, {"role": "user", "content": "and the planets"}]
        self.post(msgs)
        convs = self.convs()["conversations"]
        self.assertEqual(len(convs), 1, f"a resumed turn must renew its row, not add one: {convs}")
        c = convs[0]
        self.assertEqual((c["turns"], c["state"]), (3, "idle"))
        self.assertEqual((c["api"], c["words"]), ("openai", "count the stars"))
        self.assertGreater(c["tokens_written"], 0)
        self.assertGreaterEqual(c["idle_s"], 0)
        self.assertGreater(c["context_used"], 0)
        self.assertEqual(self.convs()["ended"][-1]["finish"], "stop")     # (the per-request list stays for readers)

    def test_two_interleaved_conversations_keep_their_rows(self):
        a = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "talk about alpha"}]
        b = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "write about zebra"}]
        self.post(a)
        self.post(b)
        self.post(a + [{"role": "assistant", "content": "Alphas."}, {"role": "user", "content": "more"}])
        self.post(b + [{"role": "assistant", "content": "Zebras."}, {"role": "user", "content": "more"}])
        convs = self.convs()["conversations"]
        self.assertEqual(len(convs), 2)
        self.assertEqual([c["words"] for c in convs], ["write about zebra", "talk about alpha"])   # newest first
        self.assertEqual([c["turns"] for c in convs], [2, 2])
        self.assertEqual(len({c["id"] for c in convs}), 2)

    def test_two_chats_with_the_same_opening_part_at_the_second_turn(self):
        # the live bug (11-20): agents share one system prompt - and chats can share a first message too.  Until
        # anything differs there is nothing to tell two chats apart (the engine could not either: its cache is the
        # same); the two rows appear at the SECOND turn, where the two prompts no longer continue one last prompt.
        shared = [{"role": "system", "content": "You are opencode."},
                  {"role": "user", "content": "fix the build"}]
        self.post(shared)
        self.post(shared)                                                   # (the same prompt: nothing says two)
        convs = self.convs()["conversations"]
        self.assertEqual((len(convs), convs[0]["turns"]), (1, 2))
        self.post(shared + [{"role": "assistant", "content": "first answer"},
                            {"role": "user", "content": "run the tests"}])
        self.post(shared + [{"role": "assistant", "content": "second answer"},
                            {"role": "user", "content": "deploy it"}])
        convs = self.convs()["conversations"]
        self.assertEqual(len(convs), 2,
                         f"the second turns part: neither continues the other's last prompt: {convs}")
        self.assertEqual(sorted(c["turns"] for c in convs), [1, 3])         # (one row carries the shared opening)

    def test_a_fork_makes_two_rows(self):
        # the first branch advances the row's last prompt; the second (an edited retry) no longer starts with it
        msgs = [{"role": "user", "content": "one question"}]
        self.post(msgs)
        self.post(msgs + [{"role": "assistant", "content": "x."}, {"role": "user", "content": "left branch"}])
        self.post(msgs + [{"role": "assistant", "content": "x."}, {"role": "user", "content": "right branch"}])
        convs = self.convs()["conversations"]
        self.assertEqual(len(convs), 2, f"a fork continues nothing and takes a row of its own: {convs}")
        self.assertEqual(sorted(c["turns"] for c in convs), [1, 2])

    def test_three_interleaved_agents_are_three_rows(self):
        # live 11-20: three opencode agents (the SAME system prompt) all merged into one row - three rows now
        sysp = {"role": "system", "content": "You are opencode, an interactive CLI tool."}
        msgs = {k: [sysp, {"role": "user", "content": f"agent {k} task"}] for k in "abc"}
        for k in "abc":
            self.post(msgs[k])
        for k, r in zip("abc", ("a1", "b1", "c1")):
            msgs[k] += [{"role": "assistant", "content": r}, {"role": "user", "content": "keep going"}]
        for k in "abc":
            self.post(msgs[k])
        convs = self.convs()["conversations"]
        self.assertEqual(len(convs), 3, f"three agents are three conversations, not one: {convs}")
        self.assertEqual([c["turns"] for c in convs], [2, 2, 2])           # newest first: c, b, a
        self.assertEqual([c["words"] for c in convs], ["agent c task", "agent b task", "agent a task"])

    def test_an_unrelated_request_gets_its_own_row(self):
        self.post([{"role": "user", "content": "hello there"}])
        self.post([{"role": "user", "content": "quite another question entirely"}])
        convs = self.convs()["conversations"]
        self.assertEqual(len(convs), 2)
        self.assertEqual([c["turns"] for c in convs], [1, 1])

    def test_idle_expiry(self):
        self.post([{"role": "user", "content": "remember me"}])
        self.assertEqual(len(self.convs()["conversations"]), 1)
        self.svc.conv_idle_s = -1.0                     # (what 2 h of quiet does to a row)
        self.assertEqual(self.convs()["conversations"], [])

    # PLAN-p6-turbo item 4 (SPEC DET-6, LIFE-I5): the row is tagged with the mode it was made in, and only a row
    # of the same mode is continued - a Turbo chat's prefix is never picked up by an exact one, nor the reverse.
    # The row's id is what the engine's session holds (PLAN-context-panel-held), so the two modes never share
    # the K/V, the prefix or the saved context behind one either.

    def test_a_turbo_turn_is_not_continued_by_an_exact_one(self):
        msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "count the stars"}]
        self.post(msgs, turbo={"drop": 3, "skip": "off"})
        convs = self.convs()["conversations"]
        self.assertEqual((len(convs), convs[0]["mode"], convs[0]["turns"]), (1, "turbo", 1))
        msgs += [{"role": "assistant", "content": "Many."}, {"role": "user", "content": "and the moons"}]
        self.post(msgs)                                       # (the same prompt, exact)
        convs = self.convs()["conversations"]
        self.assertEqual(len(convs), 2, f"an exact turn must not continue a Turbo row: {convs}")
        self.assertEqual(sorted(c["mode"] for c in convs), ["exact", "turbo"])
        self.assertEqual([c["turns"] for c in convs], [1, 1])  # (the Turbo row kept its one turn)

    def test_an_exact_turn_is_not_continued_by_a_turbo_one(self):
        """... and the reverse: the exact cache is never picked up by a Turbo chat."""
        msgs = [{"role": "user", "content": "count the stars"}]
        self.post(msgs)
        self.assertEqual([c["mode"] for c in self.convs()["conversations"]], ["exact"])
        msgs += [{"role": "assistant", "content": "Many."}, {"role": "user", "content": "and the moons"}]
        self.post(msgs, turbo={"drop": 2})
        convs = self.convs()["conversations"]
        self.assertEqual(len(convs), 2, f"a Turbo turn must not continue an exact row: {convs}")
        self.assertEqual(sorted(c["mode"] for c in convs), ["exact", "turbo"])

    def test_turns_of_one_mode_stay_one_row(self):
        """The tag costs nothing where the mode does not change: three Turbo turns are one row."""
        msgs = [{"role": "user", "content": "count the stars"}]
        for i in range(3):
            self.post(msgs, turbo={"drop": 1 + i, "skip": "off" if i else "ssd"})
            msgs += [{"role": "assistant", "content": f"Many {i}."}, {"role": "user", "content": f"and {i}"}]
        convs = self.convs()["conversations"]
        self.assertEqual((len(convs), convs[0]["turns"], convs[0]["mode"]), (1, 3, "turbo"))


class Rows(unittest.TestCase):
    """The row's shape: a running conversation's `turn` carries the fields a request row showed today, the cache
    split is the "Right now" rows', live.chats carries the conversation id - and a turn is a row's continuation:
    the prompt that starts with the row's last prompt joins it, one that only shares an opening does not."""

    def test_a_running_turn_keeps_its_fields_and_the_row_gains_its_totals(self):
        svc = make_svc({"kv_bytes_token": KBT, "kv_resident": 50}, max_context=4096)
        now = time.time()
        st = RequestStat()
        st.id, st.api = 7, "openai"
        st.started, st.at_engine, st.first_token = now - 5.0, True, now - 4.0
        st.phase, st.prompt_tokens, st.max_tokens, st.generated = "answering", 1000, 100, 40
        st.note(now - 4.0, 0)
        st.note(now - 0.5, 40)
        st.write_rate_1s = 11.4                 # (f8: the row's rate is the per-second write sample)
        with svc.status_lock:
            st.conv = svc._conv_open(list(range(400)), "openai", "hello there", st)
            svc.running.add(st)
        live = svc.metrics()["live"]
        (c,) = live["conversations"]
        self.assertEqual(c["state"], "writing")
        self.assertEqual(c["turns"], 1)
        self.assertEqual(c["words"], "hello there")
        for k in ("state", "phase", "prompt_tokens", "generated", "max_tokens", "prompt_read", "prompt_total",
                  "prefill_tok_s", "prefill_shared", "tok_s", "elapsed_s"):
            self.assertIn(k, c["turn"])                 # (what one request's row shows today)
        self.assertEqual(c["turn"]["generated"], 40)
        self.assertGreater(c["turn"]["tok_s"], 0)
        self.assertEqual(c["context_used"], 1040)
        self.assertEqual(c["cache_vram_bytes"], 50 * KBT)     # (the same VRAM / RAM split the chats rows give)
        self.assertEqual(c["cache_ram_bytes"], 990 * KBT)
        self.assertEqual(live["chats"][0]["conv"], c["id"])   # ("Right now" / Context label the chat by it)

    def test_idle_rows_come_after_running_ones(self):
        svc = make_svc()
        now = time.time()
        st = RequestStat()
        st.started, st.first_token = now - 2.0, now - 1.5
        st.prompt_tokens, st.generated = 10, 2
        st.note(now - 1.5, 0)
        st.note(now - 0.1, 2)
        with svc.status_lock:
            past = RequestStat()
            old = svc._conv_open([1, 2, 3], "web", "first", past)
            svc._conv_idle(old, past, [1, 2, 3], 0, 3, 1, reused=0)      # (answered: its key is now [1, 2, 3])
            st.conv = svc._conv_open([9, 8, 7], "openai", "second", st)   # (starts with nothing of it: a new row)
            svc.running.add(st)
        convs = svc.metrics()["live"]["conversations"]
        self.assertEqual([c["state"] for c in convs], ["writing", "idle"])
        self.assertEqual([c["words"] for c in convs], ["second", "first"])
        self.assertEqual(convs[1]["prompt_last"], 3)
        self.assertGreaterEqual(convs[1]["idle_s"], 0)

    def test_an_idle_row_claims_no_cache(self):
        """PLAN-context-panel-idle: the cache claim is for what the engine holds now - a running row carries its
        VRAM / RAM split, an idle row carries context_used alone (its cache is the engine's to say: parked, or
        saved on disk and given back - claiming it was the Context panel's bug, row by row)."""
        svc = make_svc({"kv_bytes_token": KBT, "kv_resident": 50}, max_context=4096)
        now = time.time()
        st = RequestStat()
        st.started, st.first_token = now - 2.0, now - 1.5
        st.prompt_tokens, st.generated = 1000, 40
        st.note(now - 1.5, 0)
        st.note(now - 0.5, 40)
        with svc.status_lock:
            past = RequestStat()
            old = svc._conv_open(list(range(400)), "web", "first", past)
            svc._conv_idle(old, past, list(range(400)), 0, 400, 0, reused=0)   # (answered: ctx 400)
            st.conv = svc._conv_open([9, 8, 7], "openai", "second", st)
            svc.running.add(st)
        convs = svc.metrics()["live"]["conversations"]
        self.assertEqual([c["state"] for c in convs], ["writing", "idle"])
        (running, idle) = convs
        self.assertEqual(running["cache_vram_bytes"], 50 * KBT)     # (the split the "Now" rows give)
        self.assertEqual(running["cache_ram_bytes"], 990 * KBT)
        self.assertEqual(idle["context_used"], 400)
        self.assertNotIn("cache_vram_bytes", idle)
        self.assertNotIn("cache_ram_bytes", idle)

    def test_a_resumed_turn_continues_the_row_it_started(self):
        # turn 2's prompt starts with turn 1's prompt (the answer between them may re-render however it likes):
        svc = make_svc()
        with svc.status_lock:
            s1, s2 = RequestStat(), RequestStat()
            c1 = svc._conv_open([1, 2, 3], "web", "hi", s1, 1)          # (prompt "hi", then the reply's opening)
            svc._conv_idle(c1, s1, [1, 2, 3], 1, 2, 1, reused=0)        # (its key: the prompt without that opening)
            self.assertEqual(c1.cont_len, 2)
            c2 = svc._conv_open([1, 2, 4, 5, 6, 7], "web", "hi", s2, 1)  # (the answer's tokens, a new message, ...)
            self.assertIs(c2, c1)                                       # (continued on the spot, not re-homed)
            self.assertEqual(len(svc.convs), 1)
            self.assertEqual(c1.turns, 2)
            svc._conv_idle(c2, s2, [1, 2, 4, 5, 6, 7], 1, 6, 1, reused=0)
        self.assertEqual(len(svc.convs), 1)
        (c,) = svc.convs.values()
        self.assertEqual((c.id, c.turns, c.cont_len), (c1.id, 2, 5))    # (the key grew to this turn's prompt)
        self.assertEqual(c.cont_hash, conv_hist_hash([1, 2, 4, 5, 6]))

    def test_the_same_opening_with_two_continuations_is_two_rows(self):
        # two prompts sharing their whole opening (the shared system prompt: 60 tokens, then everything else
        # differs): neither continues the other's history - the second takes its own row from its first turn
        svc = make_svc()
        a = [1000] * 60 + list(range(100, 150)) + [7] * 500
        b = [1000] * 60 + list(range(200, 260)) + [8] * 500
        with svc.status_lock:
            sa, sb = RequestStat(), RequestStat()
            ca = svc._conv_open(a, "openai", "one", sa)
            svc._conv_idle(ca, sa, a, 0, len(a), 5, reused=0, read_tok_s=100.0, decode_tok_s=40.0)
            cb = svc._conv_open(b, "openai", "two", sb)
            self.assertIsNot(cb, ca)
            self.assertEqual(len(svc.convs), 2)                         # (an opening is no identity)
            svc._conv_idle(cb, sb, b, 0, len(b), 7, reused=0)
            # a turn of chat a continues a's row (the longest last prompt it starts with) - and only a's
            again = svc._conv_open(a + [9] + [5] * 40, "openai", "one", RequestStat())
            self.assertIs(again, ca)
        self.assertEqual(again.turns, 2)
        self.assertEqual(len(svc.convs), 2)

    def test_a_fork_continues_nothing_and_takes_its_own_row(self):
        # the branch that ran first advanced the row's history; the second branch shares the prompt but not the
        # finished turn: it matches no history and opens its own row
        svc = make_svc()
        shared = [1000] * 60 + list(range(100, 150))
        with svc.status_lock:
            s1, s2 = RequestStat(), RequestStat()
            c1 = svc._conv_open(shared + [7] * 500, "openai", "one", s1)
            svc._conv_idle(c1, s1, shared + [7] * 500, 0, 660, 5, reused=0)   # (a's last prompt now reaches further)
            c2 = svc._conv_open(shared + [8] * 500, "openai", "two", s2)  # (the fork: no longer starts with it)
            self.assertIsNot(c2, c1)
            svc._conv_idle(c2, s2, shared + [8] * 500, 0, 660, 7, reused=0)
        self.assertEqual(len(svc.convs), 2)                             # (both branches keep their own row)

    def test_a_resumed_turn_after_a_tool_call_continues_the_row(self):
        # a tool call's round-trip is no new conversation: the client re-sends the prompt, the answer the model
        # wrote (the call) and the tool's result - the prompt still starts with the recorded history
        svc = make_svc()
        with svc.status_lock:
            s1, s2 = RequestStat(), RequestStat()
            c1 = svc._conv_open([10, 11, 12], "openai", "run it", s1, 1)
            svc._conv_idle(c1, s1, [10, 11, 12], 1, 3, 2, reused=0)      # (its key: [10, 11] - the gen tail left out)
            again = svc._conv_open([10, 11, 12, 77, 78, 90, 91, 92], "openai", "run it", s2, 1)
            # (the client re-sends the written tool call and the tool's result; only a re-render of the prompt
            #  itself could break the continuation - and it does not)
            self.assertIs(again, c1)
            self.assertEqual(again.turns, 2)
            self.assertEqual(again.cont_len, 2)                          # (it has not answered yet: still turn 2)


class ClientMeta(unittest.TestCase):
    """PLAN-conv-titles step 1: what the client sends beside the prompt.  opencode's binary carries its sessionID
    in x-session-affinity / X-Session-Id / x-parent-session-id / prompt_cache_key and the app's name - not a
    session's title - in X-Title.  With SAGUARO_LOG_CLIENT_META=1 those identity fields are logged once per NEW
    conversation (a continuation turn says nothing again); without the switch, nothing is logged at all."""

    # a fake opencode request: the headers and body fields opencode's binary sends (urllib capitalizes the header
    # names on the wire; the server reads them case-insensitively, as the test asserts below)
    HEADERS = {"X-Session-Id": "ses_0198abc", "x-session-affinity": "ses_0198abc",
               "x-parent-session-id": "ses_0197old", "X-Title": "opencode",
               "User-Agent": "opencode/0.8.2", "Content-Type": "application/json"}

    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "x", max_context=32768)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(self.httpd.server_close)

    def logged(self, path, body, headers=None, switch=True):
        """One request; the client-meta lines it logged (empty with the switch off)."""
        old = os.environ.get("SAGUARO_LOG_CLIENT_META")
        if switch:
            os.environ["SAGUARO_LOG_CLIENT_META"] = "1"
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                r = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                           headers=dict(self.HEADERS, **(headers or {})))
                with urllib.request.urlopen(r, timeout=30) as resp:
                    resp.read()
        finally:
            if old is None:
                os.environ.pop("SAGUARO_LOG_CLIENT_META", None)
            else:
                os.environ["SAGUARO_LOG_CLIENT_META"] = old
        return [ln for ln in buf.getvalue().splitlines() if "new conversation from" in ln]

    def test_an_opencode_request_is_logged_once_per_new_conversation(self):
        msgs = [{"role": "system", "content": "You are opencode."}, {"role": "user", "content": "fix the build"}]
        body = {"messages": msgs, "prompt_cache_key": "ses_0198abc", "metadata": {"user_id": "ken"}}
        lines = self.logged("/v1/chat/completions", body)
        self.assertEqual(len(lines), 1, f"one new conversation, one line: {lines}")
        ln = lines[0]
        for field in ("x-session-id=ses_0198abc", "x-session-affinity=ses_0198abc",
                      "x-parent-session-id=ses_0197old", "x-title=opencode", "user-agent=opencode/0.8.2",
                      "prompt_cache_key=ses_0198abc", "metadata.user_id=ken"):
            self.assertIn(field, ln)
        self.assertNotIn("fix the build", ln)                     # (the prompt's text is never in the line)
        # a turn that continues the conversation says nothing again
        again = msgs + [{"role": "assistant", "content": "Fixed."}, {"role": "user", "content": "and the tests"}]
        self.assertEqual(self.logged("/v1/chat/completions", {"messages": again, "prompt_cache_key": "ses_0198abc"}),
                         [])
        # a different conversation is new: its own line
        other = [{"role": "user", "content": "quite another question entirely"}]
        self.assertEqual(len(self.logged("/v1/chat/completions", {"messages": other})), 1)

    def test_the_switch_off_logs_nothing(self):
        body = {"messages": [{"role": "user", "content": "hello there"}], "prompt_cache_key": "ses_x"}
        self.assertEqual(self.logged("/v1/chat/completions", body, switch=False), [])
        other = {"messages": [{"role": "user", "content": "a different question"}], "prompt_cache_key": "ses_x"}
        self.assertEqual(len(self.logged("/v1/chat/completions", other)), 1)   # (and on again: it logs)

    def test_anthropic_metadata_user_id_is_logged(self):
        body = {"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": "hello"}],
                "metadata": {"user_id": "ken"}}
        lines = self.logged("/v1/messages", body)
        self.assertEqual(len(lines), 1)
        self.assertIn("metadata.user_id=ken", lines[0])

    def test_identity_extraction(self):
        """client_identity's shape without a server: the headers as they arrive (case-insensitive), the body's
        prompt_cache_key / user / metadata.*, and None when the request carries none of them."""
        from email.message import Message
        h = Message()
        h["X-Session-Id"] = "ses_1"
        h["x-session-affinity"] = "ses_1"
        h["X-Title"] = "opencode"
        meta = client_identity(h, {"prompt_cache_key": "ses_1", "user": "ken",
                                   "metadata": {"title": "Fix the build", "n": 3, "bad": None}})
        self.assertEqual(meta["x-session-id"], "ses_1")
        self.assertEqual(meta["x-session-affinity"], "ses_1")
        self.assertEqual(meta["x-title"], "opencode")
        self.assertEqual(meta["prompt_cache_key"], "ses_1")
        self.assertEqual(meta["user"], "ken")
        self.assertEqual(meta["metadata.title"], "Fix the build")
        self.assertEqual(meta["metadata.n"], "3")
        self.assertNotIn("metadata.bad", meta)
        self.assertNotIn("x-parent-session-id", meta)             # (not sent: not there)
        self.assertIsNone(client_identity(Message(), {}))          # (nothing: None, never an empty dict)
        self.assertIsNone(client_identity(None, None))


class ConvTitles(unittest.TestCase):
    """PLAN-conv-titles step 2: the label rule.  A client-given title wins (metadata.title - never the X-Title
    header, which opencode fills with the app's name); else the label the client's session id - or its parent's,
    which a compaction's new session names - was seen under, so a session keeps its name across opencode's
    compactions and the summary request ("Here is the conversation so far: ...") carries "(compaction)"; else
    today's first-user-message label."""

    def setUp(self):
        self.svc = make_svc()

    def meta(self, headers=None, **body):
        """The identity fields client_identity would read off a request like this one."""
        from email.message import Message
        h = Message()
        for k, v in (headers or {}).items():
            h[k] = v
        return client_identity(h, body)

    def open_conv(self, words, meta=None, ids=(1, 2, 3)):
        return self.svc._conv_open(list(ids), "openai", words, RequestStat(), 0, meta=meta)

    def test_a_client_title_names_the_row(self):
        m = self.meta({"X-Title": "opencode"}, metadata={"title": "Fix the build"}, prompt_cache_key="ses_A")
        c = self.open_conv("fix the build please", m)
        self.assertEqual(c.title, "Fix the build")            # (the client's title, not the X-Title app name)
        self.assertEqual(c.words, "fix the build please")     # (the first words stay for the readers that want them)
        self.assertEqual(c.session, "ses_A")
        self.assertEqual(self.svc.conv_sessions["ses_A"]["label"], "Fix the build")

    def test_the_x_title_app_name_is_never_a_title(self):
        m = self.meta({"X-Title": "opencode", "X-Session-Id": "ses_A"})
        c = self.open_conv("fix the build", m)
        self.assertEqual(c.title, "")                         # (nothing client-given: the row shows its words)
        self.assertEqual(self.svc.conv_sessions["ses_A"]["label"], "fix the build")

    def test_a_session_keeps_its_label_across_its_conversations(self):
        m = self.meta({"X-Session-Id": "ses_A", "X-Title": "opencode"})
        c1 = self.open_conv("fix the build", m)
        self.assertEqual(c1.title, "")                        # (the session's first conversation: its words)
        c2 = self.open_conv("and now the tests", m, ids=(4, 5, 6))
        self.assertEqual(c2.title, "fix the build")           # (the session was seen: it keeps the label)
        self.assertIsNot(c2, c1)

    def test_a_compaction_child_session_inherits_its_parents_label(self):
        # opencode's compaction: a new session naming its parent asks for the summary ("Here is the conversation
        # so far: ..."); it carries the parent's label marked "(compaction)", and the child session keeps it
        self.open_conv("fix the build", self.meta({"X-Session-Id": "ses_A"}))
        child = self.meta({"X-Session-Id": "ses_B", "x-parent-session-id": "ses_A"})
        c = self.open_conv("Here is the conversation so far: the user asked to fix the build ...", child,
                           ids=(4, 5, 6))
        self.assertEqual(c.title, "fix the build (compaction)")
        self.assertEqual(self.svc.conv_sessions["ses_B"]["label"], "fix the build")   # (unmarked: what follows)
        again = self.meta({"X-Session-Id": "ses_B"})
        c2 = self.open_conv("what did we do so far", again, ids=(7, 8, 9))
        self.assertEqual(c2.title, "fix the build")           # (the continuation: the label, no mark)

    def test_a_title_on_a_later_conversation_refines_the_session(self):
        self.open_conv("fix the build", self.meta({"X-Session-Id": "ses_A"}))
        t = self.meta({"X-Session-Id": "ses_A"}, metadata={"title": "Build fix"})
        c = self.open_conv("more work", t, ids=(4, 5, 6))
        self.assertEqual(c.title, "Build fix")
        self.assertEqual(self.svc.conv_sessions["ses_A"]["label"], "Build fix")

    def test_without_a_session_the_row_is_as_today(self):
        c = self.open_conv("fix the build", None)
        self.assertEqual((c.title, c.session), ("", None))
        self.assertEqual(len(self.svc.conv_sessions), 0)

    def test_a_continued_turn_keeps_its_rows_label_and_session(self):
        m = self.meta({"X-Session-Id": "ses_A"}, metadata={"title": "Fix the build"})
        st = RequestStat()
        c = self.svc._conv_open([1, 2, 3], "openai", "fix the build", st, 0, meta=m)
        self.svc._conv_idle(c, st, [1, 2, 3], 0, 3, 1, reused=0)
        again = self.svc._conv_open([1, 2, 3, 4, 5], "openai", "fix the build", RequestStat(), 0, meta=m)
        self.assertIs(again, c)                               # (the prompt continues the row: no new label)
        self.assertEqual((again.title, again.session, again.turns), ("Fix the build", "ses_A", 2))

    def test_a_row_takes_the_session_of_a_later_turn(self):
        # the first turn came without identity fields; a later one names the session: the row joins it, recorded
        # under the label it already carries
        st = RequestStat()
        c = self.svc._conv_open([1, 2, 3], "openai", "fix the build", st, 0)
        self.svc._conv_idle(c, st, [1, 2, 3], 0, 3, 1, reused=0)
        again = self.svc._conv_open([1, 2, 3, 4], "openai", "fix the build", RequestStat(), 0,
                                    meta=self.meta({"X-Session-Id": "ses_A"}))
        self.assertIs(again, c)
        self.assertEqual(again.session, "ses_A")
        self.assertEqual(self.svc.conv_sessions["ses_A"]["label"], "fix the build")

    def test_metrics_carry_the_label_and_the_session(self):
        m = self.meta({"X-Session-Id": "ses_A"}, metadata={"title": "Fix the build"})
        self.open_conv("fix the build", m)
        (row,) = self.svc.metrics()["live"]["conversations"]
        self.assertEqual((row["title"], row["session"], row["words"]), ("Fix the build", "ses_A", "fix the build"))
        plain = make_svc()
        plain._conv_open([1, 2, 3], "openai", "hello there", RequestStat(), 0)
        (row2,) = plain.metrics()["live"]["conversations"]
        self.assertIsNone(row2["title"])                      # (no client label: the page shows the words)
        self.assertIsNone(row2["session"])


class ConvSidecar(unittest.TestCase):
    """PLAN-conv-titles step 3: the session labels live in a sidecar beside the config (the server's other
    sidecars' spot - the engine's --session-dir folder stays the engine's), so a restart's first turn still
    knows a returning session's name.  The file carries the session ids and labels - never the prompt's text."""

    def meta(self, headers=None, **body):
        from email.message import Message
        h = Message()
        for k, v in (headers or {}).items():
            h[k] = v
        return client_identity(h, body)

    def test_the_labels_survive_a_restart(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "run.conv-sessions.json"
            svc = make_svc()
            svc.conv_sessions_path = str(path)
            c = svc._conv_open([1, 2, 3], "openai", "fix the build", RequestStat(), 0,
                               meta=self.meta({"X-Session-Id": "ses_A"}, metadata={"title": "Fix the build"}))
            self.assertEqual(c.title, "Fix the build")
            data = json.loads(path.read_text(encoding="utf-8"))     # (the sidecar: labels only, never the prompt)
            self.assertEqual(set(data), {"sessions"})
            self.assertEqual(set(data["sessions"]["ses_A"]), {"label", "at"})
            self.assertEqual(data["sessions"]["ses_A"]["label"], "Fix the build")
            # a restart: the labels come back, and a returning session's new conversation keeps its name
            svc2 = make_svc()
            svc2.conv_sessions_path = str(path)
            svc2.conv_sessions_load()
            self.assertEqual(svc2.conv_sessions["ses_A"]["label"], "Fix the build")
            c2 = svc2._conv_open([4, 5, 6], "openai", "more work now", RequestStat(), 0,
                                 meta=self.meta({"X-Session-Id": "ses_A"}))
            self.assertEqual(c2.title, "Fix the build")

    def test_a_session_without_a_title_is_kept_under_its_words(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "run.conv-sessions.json"
            svc = make_svc()
            svc.conv_sessions_path = str(path)
            svc._conv_open([1, 2, 3], "openai", "fix the build", RequestStat(), 0,
                           meta=self.meta({"X-Session-Id": "ses_A"}))
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["sessions"]["ses_A"]["label"],
                             "fix the build")
            svc2 = make_svc()
            svc2.conv_sessions_path = str(path)
            svc2.conv_sessions_load()
            c = svc2._conv_open([4, 5, 6], "openai", "here is the conversation so far: the build ...",
                                RequestStat(), 0, meta=self.meta({"X-Session-Id": "ses_A"}))
            self.assertEqual(c.title, "fix the build (compaction)")   # (the label survives; the mark is new)

    def test_a_bad_sidecar_keeps_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "run.conv-sessions.json"
            svc = make_svc()
            svc.conv_sessions_path = str(path)
            path.write_text("not json {", encoding="utf-8")
            svc.conv_sessions_load()                               # (a broken file: nothing kept, no raise)
            self.assertEqual(len(svc.conv_sessions), 0)
            path.write_text(json.dumps({"sessions": {"ses_A": {"label": 42}, "": {"label": "x"},
                                                     "ses_B": {"label": "Build fix", "at": "soon"}}}),
                            encoding="utf-8")
            svc.conv_sessions_load()
            self.assertEqual(list(svc.conv_sessions), ["ses_B"])   # (the odd records out, the good one in)
            self.assertEqual(svc.conv_sessions["ses_B"]["at"], 0.0)

    def test_without_a_path_nothing_is_written(self):
        svc = make_svc()
        svc._conv_open([1, 2, 3], "openai", "hi", RequestStat(), 0, meta={"x-session-id": "ses_A"})
        self.assertEqual(len(svc.conv_sessions), 1)                # (the registry works without a sidecar ...)
        svc.conv_sessions_load()                                    # (... and nothing is read or written)


class ConvGroups(unittest.TestCase):
    """PLAN-conv-titles step 4: the Monitor's Conversations rows group by the client's session id.  /metrics
    carries the grouping (live.conversation_sessions): one entry per session with a conversation in the table -
    its label, its turn count continuing across compactions, its compaction story (how many, when the last was,
    the context it compacted at) and a summary of each of its engine conversations (the expanded row lists
    them, with their context and where the cache sits).  Rows without a session id stay out of it."""

    def meta(self, sid=None, parent=None, **body):
        from email.message import Message
        h = Message()
        if sid:
            h["X-Session-Id"] = sid
        if parent:
            h["x-parent-session-id"] = parent
        return client_identity(h, body)

    def turn(self, svc, words, meta, ids, out=2):
        """One request's conversation: its row opens, the turn ends (the row's context settles)."""
        st = RequestStat()
        c = svc._conv_open(list(ids), "openai", words, st, 0, meta=meta)
        svc._conv_idle(c, st, list(ids), 0, len(ids), out, reused=0)
        return c

    def groups(self, svc):
        return {g["session"]: g for g in svc.metrics()["live"]["conversation_sessions"]}

    def test_a_sessions_group_carries_its_label_turns_and_compactions(self):
        svc = make_svc()
        a = self.meta(sid="ses_A")
        self.turn(svc, "fix the build", a, [1, 2, 3, 4, 5])
        # opencode compacts: a new engine conversation in the same session asks for the summary
        self.turn(svc, "Here is the conversation so far: the user asked to fix the build ...", a,
                  list(range(100, 150)))
        g = self.groups(svc)["ses_A"]
        self.assertEqual(g["label"], "fix the build")
        self.assertEqual(g["turns"], 2)                       # (the count continues across the compaction)
        self.assertEqual(g["compacted"], 1)
        self.assertEqual(g["last_compaction_ctx"], 50)        # (the context size it compacted at: the prompt)
        self.assertIsNotNone(g["last_compaction_at"])
        self.assertEqual(len(g["convs"]), 2)
        self.assertEqual([s["turns"] for s in g["convs"]], [1, 1])
        self.assertEqual(g["convs"][1]["ctx"], 52)            # (the summary conversation's own context: 50 + 2 out)
        self.assertTrue(g["convs"][1]["compaction"])          # (the summary request is marked ...)
        self.assertEqual(g["convs"][1]["label"], "fix the build (compaction)")
        self.assertFalse(g["convs"][0]["compaction"])

    def test_a_compaction_child_session_groups_under_its_own_id(self):
        svc = make_svc()
        self.turn(svc, "fix the build", self.meta(sid="ses_A"), [1, 2, 3, 4, 5])
        # the compaction names a NEW session and its parent: it inherits the parent's label, marked
        self.turn(svc, "Here is the conversation so far: the build ...", self.meta(sid="ses_B", parent="ses_A"),
                  list(range(100, 150)))
        gs = self.groups(svc)
        self.assertIn("ses_B", gs)
        self.assertEqual(gs["ses_B"]["label"], "fix the build")     # (inherited from the parent)
        self.assertEqual(gs["ses_B"]["compacted"], 1)
        self.assertEqual(gs["ses_B"]["convs"][0]["label"], "fix the build (compaction)")
        self.assertEqual(gs["ses_A"]["compacted"], 0)               # (the parent was not the one compacted)

    def test_rows_without_a_session_stay_out_of_the_grouping(self):
        svc = make_svc()
        self.turn(svc, "fix the build", self.meta(sid="ses_A"), [1, 2, 3, 4, 5])
        plain = self.turn(svc, "a question with no session", None, [200, 201, 202])
        live = svc.metrics()["live"]
        self.assertEqual({g["session"] for g in live["conversation_sessions"]}, {"ses_A"})
        by_id = {c["id"]: c for c in live["conversations"]}
        self.assertIsNone(by_id[plain.id]["session"])               # (the plain row carries no session ...)
        self.assertEqual(by_id[plain.id]["title"], None)            # (... and no label of its own)

    def test_the_cache_split_rides_the_summaries_when_the_engine_reports_it(self):
        """PLAN-conv-titles step 4 + PLAN-context-panel-idle: while the row runs, its cache is what the engine
        holds and the summary rides on it; once the turn ends the row claims no cache (where an idle conversation's
        cache sits is the engine's to say - parked, or saved on disk and given back), and the summary keeps its
        last confirmed figures."""
        svc = make_svc({"kv_bytes_token": KBT, "kv_resident": 1000}, max_context=4096)
        meta = self.meta(sid="ses_A")
        ids = list(range(100, 1020))                      # 920 in, 2 out
        now = time.time()
        st = RequestStat()
        st.started, st.first_token = now - 2.0, now - 1.5
        st.prompt_tokens, st.generated = 920, 2
        st.note(now - 1.5, 0)
        st.note(now - 0.5, 2)
        with svc.status_lock:
            c = svc._conv_open(ids, "openai", "fix the build", st, 0, meta=meta)
            st.conv = c
            svc.running.add(st)
        s = self.groups(svc)["ses_A"]["convs"][0]         # (the running row: the engine holds its cache)
        self.assertEqual(s["ctx"], 922)
        self.assertEqual(s["vram"], 922 * KBT)            # (920 + 2 all inside the 1000 window: VRAM)
        self.assertEqual(s["ram"], 0)
        with svc.status_lock:                             # the turn ends: the row goes idle, claiming no cache
            svc.running.discard(st)
            svc._conv_idle(c, st, ids, 0, 920, 2, reused=0)
        s = self.groups(svc)["ses_A"]["convs"][0]
        self.assertEqual(s["ctx"], 922)
        self.assertEqual(s["vram"], 922 * KBT)            # (... and the summary keeps what was confirmed)
        self.assertEqual(s["ram"], 0)


@unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
class PageLoads(unittest.TestCase):
    """monitor.js (the rewritten Conversations card) parses and imports in Node."""

    def test_monitor_module_loads(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.mjs"
            p.write_text(NODE_STUBS + 'await import(web + "/monitor.js");\n'
                         'process.stdout.write(JSON.stringify({ok: true}) + "\\n");', encoding="utf-8")
            r = subprocess.run(["node", str(p), (ROOT / "serve" / "web").resolve().as_uri()],
                               capture_output=True, encoding="utf-8", timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.assertTrue(json.loads(r.stdout.strip().splitlines()[-1])["ok"])

    def test_conv_label_prefers_the_clients_title(self):
        """PLAN-conv-titles step 3: the page names a conversation by the client's title or its session's label
        when the server carries one (`title`), and by the first user message's words when it does not."""
        body = '''const {convLabel} = await import(web + "/monitor.js");
process.stdout.write(JSON.stringify({
  titled: convLabel({title: "Fix the build", words: "here is the conversation so far"}),
  compaction: convLabel({title: "Fix the build (compaction)", words: "here is the"}),
  plain: convLabel({words: "count the stars"}),
  quoted: convLabel({words: '"quoted start'}),
  none: convLabel({}), missing: convLabel(null)
}));
'''
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.mjs"
            p.write_text(NODE_STUBS + body, encoding="utf-8")
            r = subprocess.run(["node", str(p), (ROOT / "serve" / "web").resolve().as_uri()],
                               capture_output=True, encoding="utf-8", timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        got = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertEqual(got["titled"], "Fix the build")
        self.assertEqual(got["compaction"], "Fix the build (compaction)")
        self.assertEqual(got["plain"], "count the stars")
        self.assertEqual(got["quoted"], "quoted start")
        self.assertEqual((got["none"], got["missing"]), ("", ""))


if __name__ == "__main__":
    unittest.main()
