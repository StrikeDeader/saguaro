"""serve/test_qfn_turn_reuse_stop.py - turn-reuse-stop-142: an answer that ends by itself is remembered.

PLAN-turn-reuse-stop-142 item 1: prove or disprove, on the fake engine behind the real StrataEngine, that
answers ending by a stop token, by max_tokens, by a tool call, or by a client that leaves are remembered by
TurnReuse (serve/qfn_engine.py) - streaming and not.  Item 2: what the loss costs the next turn - the
splice and the fake engine's reused count (LossCounting).

What was true before the fix (the reason this file exists): remember() ran only in generate_batched's BDONE
branch (serve/qfn_engine.py:3100-3115).  The server's _answer breaks out of its token loop on the first stop
id and closes the generator (serve/server.py:8457-8458, 8681); closing runs generate_batched's finally, which
collects the BDONE after an EOS (#1869, _bdone_after_eos) but never called remember().  So every answer that
ended by its own stop token - including every tool-call answer, which ends the same way - was lost, while an
answer the consumer drained to BDONE (max_tokens) was remembered.  CPU only: no GPU, no real engine.
"""
import contextlib
import io
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import serve.qfn_engine as qe  # noqa: E402
from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402
from serve.server import ByteTokenizer, Service, openai_chunks, openai_collect  # noqa: E402

# A batch slot that answers with --seq, then BDONE --fin.  Its BRA reports reused= as the common prefix of
# this prompt with what the previous request held (prompt + all but its last token) - the slot cache's own
# rule - so a spliced next turn shows a large reused figure and an unspliced one only the history's.
FAKE = r'''import queue, sys, threading, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1]) if "--batch" in args else 0
SEQ = [int(x) for x in args[args.index("--seq") + 1].split(",")] if "--seq" in args else [65, 66, 67]
FIN = args[args.index("--fin") + 1] if "--fin" in args else "stop"
lines, quit_ = queue.Queue(), threading.Event()
def reader():
    for l in sys.stdin:
        l = l.strip()
        if l == "QUIT":
            quit_.set()
        elif l:
            lines.put(l)
    lines.put(None)
threading.Thread(target=reader, daemon=True).start()
print(f"INFO engine=0.1.50 batch_slots={slots}", flush=True)
print("READY 262144 stop", flush=True)
active, held = {}, []
def window():
    for b in sorted(active):
        left, produced, prompt = active[b]
        if not left:
            continue
        t = left.pop(0)
        produced += 1
        print(f"BT {b} {t}", flush=True)
        if not left:
            print(f"BDONE {b} {produced} {FIN} 1.0", flush=True)
            del active[b]
            held[:] = prompt + SEQ[:-1] if len(SEQ) > 1 else list(prompt)
        else:
            active[b] = [left, produced, prompt]
        time.sleep(0.002)
while not quit_.is_set():
    try:
        line = lines.get(timeout=0.02)
    except queue.Empty:
        line = ""
    if line and line.startswith("BGEN "):
        f = line.split()
        ids = [int(x) for x in f[-1].split(",")]
        free = [b for b in range(slots) if b not in active]
        slot = free[0] if free else 0
        reused = 0
        for a, b in zip(ids, held):
            if a != b:
                break
            reused += 1
        print(f"BPLACE {slot} new none", flush=True)
        print(f"BQ {slot} 1", flush=True)
        print(f"BRA {slot} 1 prompt={len(ids)} reused={reused} read_ms=5.0 wait_ms=0.0", flush=True)
        active[slot] = [list(SEQ), 0, list(ids)]
        continue
    if not line:
        window()
print("bye", flush=True)
'''

SYS = "You are a coding agent. Answer with the tools you have."
EOS = 248046                       # < |im_end|>: the engine's --eos-ids (serve/qfn_engine.py:723)
THINK_END = 263                    # </think> in RealTok's SPECIALS (256 + 7)
TOOLS = [{"type": "function", "function": {"name": "bash", "description": "run a command",
              "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                             "required": ["command"]}}}]
TOOL_CALL = ([THINK_END] + list(b"<tool_call>\n<function=bash>\n<parameter=command>\nls\n"
                                b"</parameter>\n</function>\n</tool_call>") + [EOS])


class RealTok(ByteTokenizer):
    """ByteTokenizer with the pack's real special ids: < |im_end|> is 248046, not 257, so Service.stop_ids
    and the engine's EOS_IDS name the same tokens (the tests' plain ByteTokenizer does not)."""

    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": EOS}

    def encode(self, text, parse_special=False, plain=()):
        out = super().encode(text, parse_special=parse_special, plain=plain)
        return [EOS if t == 257 else 248044 if t == 258 else t for t in out]

    def decode(self, ids, errors="replace"):
        ids = [257 if t == EOS else 258 if t == 248044 else t for t in ids]
        return super().decode(ids, errors=errors)

    def token_bytes(self, i):
        if i == EOS:
            return b"< |im_end|>"
        if i == 248044:
            return b"< |endoftext|>"
        return self.SPECIALS[i - 256].encode() if i >= 256 else bytes([i])


def start_engine(seq, fin, extra_args=()):
    tmp = tempfile.TemporaryDirectory()
    script = Path(tmp.name) / "fake_strata.py"
    script.write_text(FAKE, encoding="utf-8")
    real = qe.subprocess.Popen
    extra = ["--batch", "2", "--seq", ",".join(str(t) for t in seq), "--fin", fin, *extra_args]
    with mock.patch.object(qe.subprocess, "Popen",
                           lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
        engine = qe.StrataEngine("strata", extra)
    return engine, tmp


def stop_engine(engine, tmp):
    try:
        engine.unload()
    except Exception:
        pass
    tmp.cleanup()


class EngineDirect(unittest.TestCase):
    """generate_batched itself: the consumer that breaks on the stop token and closes (what _answer does)
    against the consumer that drains to BDONE."""

    def _ask(self, seq, fin, consume):
        engine, tmp = start_engine(seq, fin)
        try:
            with engine.slot_cv:
                engine.slot_busy[0] = True
            cancel = threading.Event()
            smp = {"_turn": [{"role": "user", "content": "hello"}], "_gen_tail": 2}
            gen = engine.generate([1, 2, 3, 4], 32000, smp, cancel)
            got = consume(gen, cancel)
            return got, engine
        finally:
            stop_engine(engine, tmp)

    def test_a_stop_token_break_and_close_is_remembered(self):
        def consume(gen, cancel):
            got = []
            for t in gen:
                got.append(t)
                if t == EOS:
                    break          # Service._answer's stop break; the BDONE is still unread
            gen.close()            # ... and its finally: BDONE collected, remember() must follow
            return got
        got, engine = self._ask([65, 66, 67, EOS], "stop", consume)
        self.assertEqual(got, [65, 66, 67, EOS])
        self.assertTrue(engine.turn_reuse.ready())
        self.assertEqual(engine.turn_reuse.ring[-1]["gen"], [65, 66, 67, EOS])

    def test_a_length_answer_drained_to_bdone_is_remembered(self):
        got, engine = self._ask([65, 66, 67, 68], "length", lambda gen, cancel: list(gen))
        self.assertEqual(got, [65, 66, 67, 68])
        self.assertTrue(engine.turn_reuse.ready())
        self.assertEqual(engine.turn_reuse.ring[-1]["gen"], [65, 66, 67, 68])

    def test_a_client_that_leaves_mid_answer_is_not_remembered(self):
        def consume(gen, cancel):
            got = []
            for t in gen:
                got.append(t)
                if len(got) == 2:
                    cancel.set()   # the client-watch thread's word
                    break
            gen.close()
            return got
        got, engine = self._ask([65, 66, 67, 68, 69], "stop", consume)
        time.sleep(0.3)            # let the background BDONE wait run out
        self.assertEqual(got, [65, 66])
        self.assertFalse(engine.turn_reuse.ready())   # a partial answer is not put back (rule unchanged)


class CustomEosTest(unittest.TestCase):
    """glimmer-video-bounds-144 item 4: the driver's EOS check names the engine's own stops.  The answer ended
    by itself is remembered on the stop token alone when no BDONE comes in time; the ids it recognises were the
    engine's default --eos-ids pair, hard-coded - an engine started with its own --eos-ids stops at those, and
    a turn ended by one of them went unremembered (the BDONE branch still remembered it: the fix's reach was
    narrower than "the answer ended by itself")."""

    def test_the_engine_s_own_eos_ids_are_read_from_its_args(self):
        self.assertEqual(qe.StrataEngine("strata", ["--eos-ids", "1,2,3"], lazy=True).eos_ids, {1, 2, 3})
        self.assertEqual(qe.StrataEngine("strata", ["--eos-ids", "4 5"], lazy=True).eos_ids, {4, 5})
        # (no --eos-ids: the engine's defaults, which the driver's own set names; a value the engine would
        #  refuse at its start leaves the driver on its defaults too)
        self.assertEqual(qe.StrataEngine("strata", ["--batch", "2"], lazy=True).eos_ids, qe.EOS_IDS)
        self.assertEqual(qe.StrataEngine("strata", ["--eos-ids", "abc"], lazy=True).eos_ids, qe.EOS_IDS)

    def test_a_custom_eos_stop_is_remembered(self):
        # the fake answers 65, 66, 257 and the driver was started with --eos-ids 257: 257 is a stop for this
        # engine, the consumer breaks on it and closes before the BDONE - the finally must remember the turn
        engine, tmp = start_engine([65, 66, 257], "stop", extra_args=["--eos-ids", "257"])
        try:
            with engine.slot_cv:
                engine.slot_busy[0] = True
            cancel = threading.Event()
            smp = {"_turn": [{"role": "user", "content": "hello"}], "_gen_tail": 2}
            gen = engine.generate([1, 2, 3, 4], 32000, smp, cancel)
            got = []
            for t in gen:
                got.append(t)
                if t == 257:
                    break          # the consumer's stop-token break; the BDONE is still unread
            gen.close()            # ... and its finally: the turn must be remembered on the stop alone
            self.assertEqual(got, [65, 66, 257])
            self.assertTrue(engine.turn_reuse.ready())
            self.assertEqual(engine.turn_reuse.ring[-1]["gen"], [65, 66, 257])
        finally:
            stop_engine(engine, tmp)

    def test_a_stop_outside_the_engine_s_eos_ids_is_not_remembered(self):
        # (the other half: a token no stop - the engine's defaults nor the run's --eos-ids - ends nothing, and
        #  a turn the consumer cut before its BDONE stays unremembered, as before)
        engine, tmp = start_engine([65, 66, 257], "stop")
        try:
            with engine.slot_cv:
                engine.slot_busy[0] = True
            cancel = threading.Event()
            smp = {"_turn": [{"role": "user", "content": "hello"}], "_gen_tail": 2}
            gen = engine.generate([1, 2, 3, 4], 32000, smp, cancel)
            got = []
            for t in gen:
                got.append(t)
                if t == 257:
                    break
            gen.close()
            self.assertEqual(got, [65, 66, 257])
            self.assertFalse(engine.turn_reuse.ready())
        finally:
            stop_engine(engine, tmp)


class ServiceLevel(unittest.TestCase):
    """Through Service.prepare / openai_chunks: streaming (chunks pulled by hand) and not (openai_collect)."""

    def _service(self, seq, fin):
        engine, tmp = start_engine(seq, fin)
        svc = Service(engine, RealTok(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.engine_kind = "qfn"
        svc.fifo.set_capacity(2)
        return engine, tmp, svc

    def _ask(self, svc, body, collect=True, stream_chunks=None):
        msgs, schemas, kw = openai_to_messages(body)
        ids, thinking, max_new = svc.prepare(msgs, schemas, kw, 32000)
        req = {**body, "_turn": kw.get("_turn"), "_gen_tail": kw.get("_gen_tail")}
        chunks = openai_chunks(svc, req, ids, thinking, schemas, max_new, threading.Event())
        if collect:
            return openai_collect(chunks), ids
        return list(chunks)[:stream_chunks], ids

    def _body(self, **extra):
        return {"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": "list the files"}],
                **extra}

    def test_a_stop_token_streaming_is_remembered(self):
        engine, tmp, svc = self._service([65, 66, 67, EOS], "stop")
        try:
            with engine.slot_cv:
                engine.slot_busy[0] = True
            chunks, _ = self._ask(svc, self._body(), collect=False)
            self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
            self.assertTrue(engine.turn_reuse.ready())
            self.assertEqual(engine.turn_reuse.ring[-1]["gen"], [65, 66, 67, EOS])
        finally:
            stop_engine(engine, tmp)

    def test_a_stop_token_collected_is_remembered(self):
        engine, tmp, svc = self._service([65, 66, 67, EOS], "stop")
        try:
            with engine.slot_cv:
                engine.slot_busy[0] = True
            out, _ = self._ask(svc, self._body(), collect=True)
            self.assertEqual(out["choices"][0]["finish_reason"], "stop")
            self.assertTrue(engine.turn_reuse.ready())
            self.assertEqual(engine.turn_reuse.ring[-1]["gen"], [65, 66, 67, EOS])
        finally:
            stop_engine(engine, tmp)

    def test_a_max_tokens_answer_is_remembered(self):
        engine, tmp, svc = self._service([65, 66, 67, 68], "length")
        try:
            with engine.slot_cv:
                engine.slot_busy[0] = True
            out, _ = self._ask(svc, self._body(), collect=True)
            self.assertEqual(out["choices"][0]["finish_reason"], "length")
            self.assertTrue(engine.turn_reuse.ready())
            self.assertEqual(engine.turn_reuse.ring[-1]["gen"], [65, 66, 67, 68])
        finally:
            stop_engine(engine, tmp)

    def test_a_tool_call_ending_is_remembered(self):
        engine, tmp, svc = self._service(TOOL_CALL, "stop")
        try:
            with engine.slot_cv:
                engine.slot_busy[0] = True
            out, _ = self._ask(svc, self._body(tools=TOOLS, max_tokens=32000), collect=True)
            self.assertEqual(out["choices"][0]["finish_reason"], "tool_calls")
            self.assertEqual(out["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "bash")
            self.assertTrue(engine.turn_reuse.ready())
            self.assertEqual(engine.turn_reuse.ring[-1]["gen"], TOOL_CALL)
        finally:
            stop_engine(engine, tmp)

    def test_a_client_that_leaves_mid_answer_is_not_remembered(self):
        engine, tmp, svc = self._service([65, 66, 67, 68, 69], "stop")
        try:
            with engine.slot_cv:
                engine.slot_busy[0] = True
            msgs, schemas, kw = openai_to_messages(self._body())
            ids, thinking, max_new = svc.prepare(msgs, schemas, kw, 32000)
            cancel = threading.Event()
            chunks = openai_chunks(svc, {**self._body(), "_turn": kw.get("_turn"),
                                         "_gen_tail": kw.get("_gen_tail")},
                                   ids, thinking, schemas, max_new, cancel)
            first = next(chunks)                  # the role chunk: the answer has started
            self.assertIsNotNone(first)
            cancel.set()                          # the client went away
            chunks.close()
            time.sleep(0.3)                       # the background BDONE wait runs out
            self.assertFalse(engine.turn_reuse.ready())
        finally:
            stop_engine(engine, tmp)


class LossCounting(unittest.TestCase):
    """Item 2: what an unremembered stop answer costs the next turn.  The client sends the reply back spelled
    its own way ("ABC", no end token); without a record prepare() splices nothing and the next prompt shares
    only the history (len(ids1) - gen_tail tokens) with what the slot holds, so the reply's tokens - and
    everything after them - are read again.  With the record, the engine's own tokens go back in and the
    fake engine's reused count is the held stream: prompt + every generated token but the last."""

    def test_the_next_turn_splices_and_reuses_the_stop_answer(self):
        engine, tmp, svc = ServiceLevel()._service([65, 66, 67, EOS], "stop")
        try:
            with engine.slot_cv:
                engine.slot_busy[0] = True
            body = ServiceLevel()._body()
            msgs, schemas, kw = openai_to_messages(body)
            ids1, thinking, max_new = svc.prepare(msgs, schemas, kw, 32000)
            gen_tail = kw.get("_gen_tail") or 0
            out = openai_collect(openai_chunks(svc, {**body, "_turn": kw.get("_turn"),
                                                     "_gen_tail": gen_tail},
                                               ids1, thinking, schemas, max_new, threading.Event()))
            self.assertEqual(out["choices"][0]["finish_reason"], "stop")
            seq = [65, 66, 67, EOS]
            self.assertTrue(engine.turn_reuse.ready())      # the stop answer was remembered
            self.assertEqual(engine.turn_reuse.ring[-1]["gen"], seq)
            # the next turn, carrying the reply back as "ABC": the splice puts the engine's tokens back in
            msgs2 = msgs + [{"role": "assistant", "content": "ABC"}, {"role": "user", "content": "thanks"}]
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                ids2, _, _ = svc.prepare(msgs2, None, {}, 32000)
            self.assertIn(f"for the {len(seq)} the engine wrote", said.getvalue())
            self.assertEqual(engine.turn_reuse.figures()["hits"], 1)
            self.assertEqual(ids2[:len(ids1) + len(seq)], ids1 + seq)
            # unspliced, the prompt's common prefix with the held stream stops at the end of ids1: the
            # rendered reply (</think> + its own spelling) shares nothing of the engine's reply tokens,
            # so every reply token (and everything after it) would be read again
            rendered = svc.render_ids(msgs2, None, {})
            common = next((i for i, (a, b) in enumerate(zip(rendered, ids1 + seq)) if a != b), len(rendered))
            self.assertEqual(common, len(ids1))
            self.assertGreaterEqual(len(rendered) - common, len(seq))
            # running the spliced prompt reuses the held stream (prompt + all but the last token)
            msgs2b, schemas2, kw2 = openai_to_messages({"messages": msgs2})
            ids2b, thinking2, max_new2 = svc.prepare(msgs2, schemas2, kw2, 32000)
            openai_collect(openai_chunks(svc, {"messages": msgs2, "_turn": kw2.get("_turn"),
                                               "_gen_tail": kw2.get("_gen_tail")},
                                         ids2b, thinking2, schemas2, max_new2, threading.Event()))
            self.assertEqual((engine.last or {}).get("reused"), len(ids1) + len(seq) - 1)
        finally:
            stop_engine(engine, tmp)


if __name__ == "__main__":
    unittest.main()
