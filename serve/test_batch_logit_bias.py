"""batch-logit-bias (Ken 12-19, "support them"): a request's logit_bias in a batch slot.

The server no longer refuses a bias because the engine answers in batch slots (every QFN request is a slot's,
PLAN-p3-delete-solo-session); it still refuses an engine whose INFO lacks logit_bias=1.  A slot takes up to one entry
per vocabulary id (the bias is dense: the count costs nothing) - a 100K-entry standing ban rides the slot line whole;
only a list longer than the vocabulary is refused by its count, never truncated.  The request's bias rides its BGEN line
as the same ` logit_bias=<id>:<bias>,...` key engine_key builds (ids ascending, %.9g, -100 a ban), and the engine's own
refusal of the key (ERR logit_bias: <reason>) reaches the client as that reason, not as a slot wait."""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import logit_bias as bias_api  # noqa: E402
from serve import qfn_engine as QE  # noqa: E402
from serve.test_lone_in_main import FAKE  # noqa: E402

# the lone_in_main fake, noting each BGEN's keys (the tokens between max_new and the ids) and refusing a line whose
# logit_bias names id 999999 the way the engine refuses a bad key (BQ <slot> 0, then ERR logit_bias: <reason>)
NOTE = 'note(f"{f[0]} {where} {keys + \' \' if keys else \'\'}{ids[0]} {len(ids)}")'   # (int-14l: slot-cvec-honour's note carries the keys)
assert NOTE in FAKE
KEYED = FAKE.replace(
    "        if b:\n",
    "        if b and any(k.startswith('logit_bias=') and '999999:' in k for k in f[2:-1]):\n"
    "            note('REFUSED ' + ' '.join(f[2:-1]))\n"
    "            print('BQ -1 0', flush=True)\n"
    "            print('ERR logit_bias: logit_bias ID outside vocabulary, duplicated, or missing \\':\\'', flush=True)\n"
    "            continue\n"
    "        if b:\n", 1).replace(NOTE, NOTE + "; note('KEYS ' + ' '.join(f[2:-1]))", 1)
SAYS = "mtp=1+slot_drafts=0+logit_bias=1"


def engine(info=None, batch=2):
    return types.SimpleNamespace(info={"logit_bias": 1} if info is None else info, batch=batch)


class ValidateRequest(unittest.TestCase):
    def test_a_batch_engine_takes_the_bias(self):
        got = bias_api.validate_request({"logit_bias": {"7": -100, "42": 2.5}}, engine(), None)
        self.assertEqual(got, {7: -100.0, 42: 2.5})

    def test_an_engine_without_biases_is_still_refused(self):
        for batch in (0, 2):
            with self.assertRaises(ValueError) as cm:
                bias_api.validate_request({"logit_bias": {"7": 1}}, engine(info={}, batch=batch), None)
            self.assertIn("does not support token biases", str(cm.exception))

    def test_no_bias_is_fine_anywhere(self):
        self.assertEqual(bias_api.validate_request({}, engine(info={}), None), {})
        self.assertEqual(bias_api.validate_request({"logit_bias": {}}, engine(info={}), None), {})

    def test_the_slot_bound_is_the_vocabulary(self):
        vocab = 5000
        every = {str(i): (-100 if i else 3) for i in range(vocab)}          # one entry per id (not all banned)
        self.assertEqual(len(bias_api.validate_request({"logit_bias": every}, engine(), vocab)), vocab)
        self.assertIsNone(bias_api.slot_bias_error(vocab, vocab))
        why = bias_api.slot_bias_error(vocab + 1, vocab)
        self.assertEqual(why, "logit_bias: 5001 entries for a vocabulary of 5000 - at most one per token id (the request "
                              "is refused, not truncated)")
        with self.assertRaises(ValueError):                                   # an id past the vocabulary: refused
            bias_api.validate_request({"logit_bias": {**every, str(vocab): 1}}, engine(), vocab)
        # the old 1024 cap is gone: a 100K-entry standing ban is taken (the driver passes no vocabulary - the
        # Service's check already held the ids to the tokenizer's)
        big = {str(i): -100 for i in range(100000)}
        self.assertEqual(len(bias_api.validate_request({"logit_bias": big}, engine(), None)), 100000)
        self.assertIsNone(bias_api.slot_bias_error(100000, None))

    def test_the_bound_matches_the_engine(self):
        """The server and the engine count against the vocabulary alike: one entry per id, a longer list refused by its
        count with the same words."""
        hdr = (ROOT / "engines/qfn/include/saguaro_qfn/core/logit_bias.hpp").read_text(encoding="utf-8")
        self.assertIn("if (vocab > 0 && entries > (size_t) vocab) {", hdr)
        self.assertIn('" entries for a vocabulary of "', hdr)
        self.assertIn('" - at most one per token id (the request is refused, not truncated)"', hdr)
        self.assertIn(" entries for a vocabulary of ", bias_api.slot_bias_error(3, 2))
        self.assertIn(" - at most one per token id (the request is refused, not truncated)", bias_api.slot_bias_error(3, 2))
        self.assertNotIn("kSlotLogitBiasMax", hdr)                           # no fixed cap left on either side
        self.assertFalse(hasattr(bias_api, "SLOT_BIAS_MAX"))


class SamplingStage(unittest.TestCase):
    """Live test 1 (12-19): on Metal the bias never reached the sampler - Verifier::last_stage() reads the window
    verifier's le_ -1 ("to the last layer") as "not the last", and set_slot_logit_bias kept nothing there.  Every bias
    site now asks sampling_stage() (saguaro_qfn/core/logit_bias.hpp slot_bias_stage: -1 or the last layer; the CPU test pins
    the rule), and the admission reads the bias back and says whether it landed."""

    def test_the_bias_sites_ask_the_sampling_stage(self):
        src = (ROOT / "engines/qfn/src/core/verify.cpp").read_text(encoding="utf-8")
        for fn in ("bool Verifier::set_logit_bias(", "bool Verifier::set_slot_logit_bias(",
                   "const std::vector<float>& Verifier::slot_logit_bias(", "uint64_t Verifier::slot_bias_rows("):
            body = src[src.index(fn):]
            body = body[:body.index("\n}\n")]
            self.assertIn("sampling_stage()", body, fn)
            self.assertNotIn("last_stage()", body, fn)
            self.assertNotIn("le_ <", body, fn)
        hdr = (ROOT / "engines/qfn/include/saguaro_qfn/core/verify.hpp").read_text(encoding="utf-8")
        self.assertIn("strata::core::slot_bias_stage(le_, g_->n_layers)", hdr)

    def test_the_admission_says_what_it_took(self):
        src = (ROOT / "engines/qfn/src/program/generate.cpp").read_text(encoding="utf-8")
        self.assertIn('"saguaro batch: slot %d takes a logit_bias of %zu entries (%zu bans)\\n"', src)
        self.assertIn("was NOT applied", src)
        self.assertIn("its logit_bias applied to none of its", src)


class Duplicates(unittest.TestCase):
    def test_one_token_named_twice_is_refused(self):
        from serve.server import logit_bias_of
        with self.assertRaises(ValueError) as cm:
            logit_bias_of({"5": -1, "05": -2}, 100)
        self.assertEqual(str(cm.exception), "logit_bias: token 5 is named twice")
        self.assertEqual(logit_bias_of({"5": -1, "6": -2}, 100), {5: -1.0, 6: -2.0})


class CheckRequest(unittest.TestCase):
    """Service.check_request: a list of one entry per vocabulary id is taken (a 400 only past the vocabulary - an id
    outside it - never a fixed cap); ignore_eos' bans merge into the same key."""

    def svc(self):
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, MockEngine, Service
        tok = ByteTokenizer()
        tok.tokens = [b"t"] * 3000     # (a vocabulary the check reads by its length; the byte tokenizer has none)
        return Service(MockEngine(tok, "x", max_context=4096), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))

    def test_every_id_once_is_taken(self):
        svc = self.svc()
        vocab = len(svc.tok.tokens)
        self.assertGreater(vocab, 1024)                                       # (past the old cap)
        req = {"logit_bias": {str(i): (-100 if i != 65 else 1) for i in range(vocab)}}
        svc.check_request(req)
        self.assertEqual(len(req["logit_bias"]), vocab)
        with self.assertRaises(ValueError) as cm:                             # one more can only be outside it
            svc.check_request({"logit_bias": {**{str(i): 1 for i in range(vocab)}, str(vocab): 1}})
        self.assertTrue(str(cm.exception).startswith("logit_bias:"), cm.exception)

    def test_ignore_eos_with_a_long_list(self):
        svc = self.svc()
        vocab = len(svc.tok.tokens)
        req = {"ignore_eos": True, "max_tokens": 8, "logit_bias": {str(i): 1 for i in range(min(vocab, 2000))}}
        svc.check_request(req)
        self.assertTrue(all(req["logit_bias"][t] == -100.0 for t in svc.stop_ids | svc.eos_ids))


class SlotLine(unittest.TestCase):
    """The request's bias on its slot's BGEN line, through the driver's real generate() (validate_request included)."""

    def start(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script, self.log = Path(tmp.name) / "fake.py", Path(tmp.name) / "log"
        script.write_text(KEYED, encoding="utf-8")
        self.log.touch()
        real = QE.subprocess.Popen
        with mock.patch.object(QE.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), "--says", SAYS, "--lag", "0.01",
                                                       *cmd[1:]], **kw)), contextlib.redirect_stdout(io.StringIO()):
            self.eng = QE.StrataEngine("saguaro-qfn", ["--batch", "2", "--log", str(self.log)])
        self.addCleanup(self.eng.unload)
        self.assertEqual(self.eng.info.get("logit_bias"), 1)
        self.assertTrue(self.eng.batch)
        return self.eng

    def run_one(self, eng, sampling, new=4):
        out = []
        with contextlib.redirect_stdout(io.StringIO()):
            for t in eng.generate([1] + [7] * 9, new, sampling, threading.Event()):
                if t is not None:
                    out.append(t)
        return out

    def keys(self):
        return [ln[5:] for ln in self.log.read_text().splitlines() if ln.startswith("KEYS ")]

    def test_the_key_rides_the_slot_line(self):
        eng = self.start()
        self.assertEqual(len(self.run_one(eng, {"temperature": 0, "logit_bias": {42: 2.5, 7: -100.0}})), 4)
        self.assertEqual(len(self.run_one(eng, {"temperature": 0.7, "logit_bias": {9: -99.99999}})), 4)
        self.assertEqual(len(self.run_one(eng, {"temperature": 0.7})), 4)
        k = self.keys()
        self.assertEqual(len(k), 3, k)
        self.assertIn("logit_bias=7:-100,42:2.5", k[0].split())             # ids ascending, -100 the ban
        self.assertIn("logit_bias=9:-99.99999", k[1].split())               # nine digits: not rounded to a ban
        self.assertFalse([x for x in k[2].split() if x.startswith("logit_bias")], k[2])   # none asked: no key
        # the key is engine_key's, byte for byte
        self.assertIn(bias_api.engine_key({42: 2.5, 7: -100.0}).strip(), k[0].split())

    def test_a_100k_ban_rides_the_slot_line_whole(self):
        """A standing ban of 100,000 ids (~1.1 MB of key) goes out on the BGEN line whole, through the driver's real
        generate() and EngineClient.send - no line cap on the way (the engine's stdin reader is an unbounded
        std::string, getline_fd in generate.cpp)."""
        eng = self.start()
        ban = {i: -100.0 for i in range(100000)}
        self.assertEqual(len(self.run_one(eng, {"temperature": 0, "logit_bias": ban})), 4)
        k = self.keys()
        self.assertEqual(len(k), 1)
        sent = [x for x in k[0].split() if x.startswith("logit_bias=")]
        self.assertEqual(len(sent), 1)
        self.assertEqual(" " + sent[0], bias_api.engine_key(ban))
        entries = sent[0][len("logit_bias="):].split(",")
        self.assertEqual(len(entries), 100000)
        self.assertEqual((entries[0], entries[-1]), ("0:-100", "99999:-100"))
        self.assertGreater(len(sent[0]), 1_000_000)

    def test_the_engines_refusal_reaches_the_client(self):
        eng = self.start()
        with self.assertRaises(ValueError) as cm:
            self.run_one(eng, {"logit_bias": {999999: 1.0}})
        self.assertIn("logit_bias", str(cm.exception))
        self.assertIn("outside vocabulary", str(cm.exception))
        self.assertTrue([ln for ln in self.log.read_text().splitlines() if ln.startswith("REFUSED ")])
        self.assertEqual(len(self.run_one(eng, {"logit_bias": {5: 1.0}})), 4)   # the engine serves on


if __name__ == "__main__":
    unittest.main()
