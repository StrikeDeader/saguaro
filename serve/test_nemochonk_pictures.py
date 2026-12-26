"""serve/test_nemochonk_pictures.py - host-pictures-141 step 2, the server's half: NemoChonk's picture facts
(serve/families/nemochonk.py) and the server's prepare() branch that writes the request's IMG1 blob.

    python -m unittest serve.test_nemochonk_pictures

Offline, no GPU, no engine: the template is the pack's own (tools/mistral5/chat_template.jinja, the pin
serve/test_mistral5_encoding.py holds), the tokenizer the small stand-in with the template's marks as single
tokens, the pictures generated here (Pillow).  The family's numbers are checked against the tower's own
arithmetic done here (vit_shared.hpp's target_size, by hand - the C++ side's own test is
nemochonk_vision_seat_test), and the blob against serve/img1.py's readers.
"""
from __future__ import annotations

import base64
import http.client
import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from serve import img1
from serve.families import nemochonk
from serve.frontend import ChatTemplate, openai_to_messages
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "tools" / "mistral5" / "chat_template.jinja"


class PictureTok(ByteTokenizer):
    """ByteTokenizer with the template's picture marker as one token (the pack's tokenizer names it special)."""
    SPECIALS = ByteTokenizer.SPECIALS + ["[IMG]"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": 256 + 1}         # (its <|im_end|>, as the packs' eos is theirs)


def png(width: int, height: int) -> bytes:
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", (width, height), (10, 20, 30)).save(out, format="PNG")
    return out.getvalue()


def data_url(width: int, height: int) -> str:
    return "data:image/png;base64," + base64.b64encode(png(width, height)).decode("ascii")


def data_url_color(width: int, height: int, color) -> str:
    """Another solid picture (host-pictures-141 step 4): the same size, another colour - another picture."""
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", (width, height), color).save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii")


class FactsTest(unittest.TestCase):
    """The family's numbers against the tower's own arithmetic (vit_shared.hpp's target_size, by hand)."""

    def test_cell(self):
        self.assertEqual(nemochonk.PATCH, 14)
        self.assertEqual(nemochonk.MERGE, 2)
        self.assertEqual(nemochonk.tower_cell(), 28)

    def test_target_size(self):
        # inside the cap: each side ceil'd to a multiple of the factor (the tower's own ceils)
        self.assertEqual(nemochonk.target_size(56, 56), (56, 56))
        self.assertEqual(nemochonk.target_size(100, 50), (112, 56))
        # past the cap: the long side at 1540 (aspect kept), the short one ceiled to its multiple
        self.assertEqual(nemochonk.target_size(2000, 1000), (1540, 784))
        self.assertEqual(nemochonk.target_size(3000, 3000), (1540, 1540))

    def test_rows(self):
        self.assertEqual(nemochonk.rows_of(56, 56), 4)
        self.assertEqual(nemochonk.rows_of(100, 50), 8)
        self.assertEqual(nemochonk.rows_of(2000, 1000), 1540)
        # the tower's maximum input: (1540 / 28)^2 - the seat's tokens_per_picture
        self.assertEqual(nemochonk.rows_of(3000, 3000), 3025)
        self.assertEqual(nemochonk.rows_of(3000, 3000), (nemochonk.MAX_SIDE // nemochonk.tower_cell()) ** 2)


class PreprocessorTest(unittest.TestCase):
    def test_a_picture_within_the_cap_passes_through(self):
        pic = nemochonk.NemochonkPreprocessor().prepare(png(56, 56))
        self.assertEqual((pic.width, pic.height), (56, 56))
        self.assertEqual(pic.n, 4)
        self.assertEqual(len(pic.rgb), 56 * 56 * 3)

    def test_a_picture_past_the_cap_is_scaled_to_the_towers_target(self):
        pic = nemochonk.NemochonkPreprocessor().prepare(png(2000, 1000))
        self.assertEqual((pic.width, pic.height), (1540, 784))
        self.assertEqual(pic.n, nemochonk.rows_of(2000, 1000))
        self.assertEqual(len(pic.rgb), 1540 * 784 * 3)

    def test_the_span_is_the_towers_rows(self):
        prep = nemochonk.NemochonkPreprocessor()
        self.assertEqual(prep.placeholder_span(784, 1540), nemochonk.rows_of(1540, 784))


class ExpandIdsTest(unittest.TestCase):
    def svc(self, tok=None):
        return SimpleNamespace(tok=tok or PictureTok())

    def test_the_markers_become_the_pictures_spans(self):
        tok = PictureTok()
        mark = tok.special_tokens["[IMG]"]
        ids = [1, 2, mark, 3, mark, 4]
        pics = [SimpleNamespace(n=4, width=56, height=56), SimpleNamespace(n=2, width=56, height=28)]
        out, starts = nemochonk.expand_ids(self.svc(tok), ids, pics)
        self.assertEqual(out, [1, 2] + [mark] * 4 + [3] + [mark] * 2 + [4])
        self.assertEqual(starts, [2, 7])

    def test_more_markers_than_pictures_is_refused(self):
        tok = PictureTok()
        mark = tok.special_tokens["[IMG]"]
        with self.assertRaises(ValueError):
            nemochonk.expand_ids(self.svc(tok), [1, mark, mark], [SimpleNamespace(n=4, width=1, height=1)])

    def test_a_tokenizer_that_does_not_name_the_marker_is_refused(self):
        with self.assertRaises(ValueError):
            nemochonk.expand_ids(self.svc(ByteTokenizer()), [1, 2], [SimpleNamespace(n=4)])


class PrepareBranchTest(unittest.TestCase):
    """Service.prepare()'s model-host branch: the marker swap, the IMG1 blob and its starts, and the refusals."""

    def service(self, images: bool):
        tok = PictureTok()
        eng = MockEngine(tok, "x", max_context=32768)
        eng.images = images
        return Service(eng, tok, ChatTemplate(PUBLIC)), tok

    def prepare(self, svc, content):
        msgs, tools, kw = openai_to_messages({"messages": [{"role": "user", "content": content}],
                                              "max_tokens": 50}, mistral5=True)
        return svc.prepare(msgs, tools, kw, 50)

    def test_a_picture_request_gets_its_blob_and_its_span(self):
        svc, tok = self.service(images=True)
        self.addCleanup(lambda: getattr(svc.embeddings, "path", None)
                        and Path(svc.embeddings.path).unlink(missing_ok=True))
        mark = tok.special_tokens["[IMG]"]
        ids, _, _ = self.prepare(svc, [{"type": "text", "text": "what?"},
                                       {"type": "image_url", "image_url": {"url": data_url(56, 56)}}])
        # the prompt carries the picture's span: four image tokens where the marker was
        self.assertIn(mark, ids)
        self.assertEqual(ids.count(mark), 4)
        # the blob: one picture, at the span's first position, at the sides the tower will read
        blob = Path(svc.embeddings.path)
        self.assertTrue(blob.is_file())
        heads = img1.read_headers(blob.read_bytes())
        self.assertEqual(len(heads), 1)
        self.assertEqual((heads[0].width, heads[0].height), (56, 56))
        self.assertEqual(heads[0].start, ids.index(mark))
        # and the run's cleanup took it: run()'s finally unlinks the embeddings file
        blob.unlink(missing_ok=True)

    def test_two_pictures_keep_their_order(self):
        svc, tok = self.service(images=True)
        self.addCleanup(lambda: getattr(svc.embeddings, "path", None)
                        and Path(svc.embeddings.path).unlink(missing_ok=True))
        ids, _, _ = self.prepare(svc, [{"type": "image_url", "image_url": {"url": data_url(56, 56)}},
                                       {"type": "image_url", "image_url": {"url": data_url(56, 56)}},
                                       {"type": "text", "text": "and?"}])
        heads = img1.read_headers(Path(svc.embeddings.path).read_bytes())
        self.assertEqual(len(heads), 2)
        self.assertLess(heads[0].start, heads[1].start)
        # each picture's span is its rows (4 at 56 x 56): the second starts where the first's end
        self.assertEqual(heads[1].start - heads[0].start, 4)

    def test_a_server_without_the_tower_refuses_by_name(self):
        svc, _ = self.service(images=False)
        with self.assertRaises(ValueError) as cm:
            self.prepare(svc, [{"type": "image_url", "image_url": {"url": data_url(56, 56)}}])
        self.assertIn("serves no pictures", str(cm.exception))


class PictureKeysTest(unittest.TestCase):
    """(host-pictures-141 step 4) prepare()'s picture keys - the conversation's identity: each picture's
    key is the first 64 bits of the hash of its prepared pixels (the bytes the tower reads, at most 16 hex
    chars - the host's wire takes no more), so the same picture from another source carries the same key
    and a changed picture another (QFN #2228 / #36).  The drivers send them as the request's
    strata_img_keys; the host's store matches a record only while its own keys are a prefix of these."""

    def service(self):
        tok = PictureTok()
        eng = MockEngine(tok, "x", max_context=32768)
        eng.images = True
        return Service(eng, tok, ChatTemplate(PUBLIC))

    def keys_of(self, svc, content):
        msgs, tools, kw = openai_to_messages({"messages": [{"role": "user", "content": content}],
                                              "max_tokens": 50}, mistral5=True)
        svc.prepare(msgs, tools, kw, 50)
        p = getattr(svc.embeddings, "path", None)
        self.addCleanup(lambda p=p: p and Path(p).unlink(missing_ok=True))
        return kw.get("_img_keys")

    def test_each_picture_gets_its_key(self):
        svc = self.service()
        keys = self.keys_of(svc, [{"type": "image_url", "image_url": {"url": data_url(56, 56)}},
                                  {"type": "image_url",
                                   "image_url": {"url": data_url_color(56, 56, (40, 50, 60))}},
                                  {"type": "text", "text": "and?"}])
        self.assertEqual(len(keys), 2)                       # one per picture, in prompt order
        for k in keys:
            self.assertRegex(k, r"^[0-9a-f]{16}$")           # the host's wire: at most 16 hex chars
        self.assertNotEqual(keys[0], keys[1])                # another picture, another key

    def test_the_same_picture_from_another_source_carries_the_same_key(self):
        # two sources that decode to the same picture - the same pixels in another container (a BMP of
        # the picture the PNG carries, both within the cap: they pass through to the same prepared
        # pixels) - carry the same key: the identity survives the client re-sending the picture from
        # whatever source
        from PIL import Image
        out = io.BytesIO()
        Image.new("RGB", (56, 56), (10, 20, 30)).save(out, format="BMP")
        bmp = "data:image/bmp;base64," + base64.b64encode(out.getvalue()).decode("ascii")
        k1 = self.keys_of(self.service(), [{"type": "image_url", "image_url": {"url": data_url(56, 56)}},
                                           {"type": "text", "text": "?"}])
        k2 = self.keys_of(self.service(), [{"type": "image_url", "image_url": {"url": bmp}},
                                           {"type": "text", "text": "?"}])
        self.assertEqual(k1, k2)

    def test_a_changed_picture_carries_another_key(self):
        # the same size, another colour: another picture, another key - the history's picture changed, so
        # the conversation is another one and the host's store takes it as such (it reads anew)
        k1 = self.keys_of(self.service(), [{"type": "image_url", "image_url": {"url": data_url(56, 56)}},
                                           {"type": "text", "text": "?"}])
        k2 = self.keys_of(self.service(), [{"type": "image_url",
                                            "image_url": {"url": data_url_color(56, 56, (99, 8, 7))}},
                                           {"type": "text", "text": "?"}])
        self.assertNotEqual(k1, k2)

    def test_the_sides_are_part_of_the_key(self):
        # one colour, 56 x 112 and 112 x 56: the same bytes, another picture
        k1, k2 = (self.keys_of(self.service(), [{"type": "image_url", "image_url": {"url": data_url(*wh)}},
                                                {"type": "text", "text": "?"}]) for wh in ((56, 112), (112, 56)))
        self.assertNotEqual(k1, k2)


class KeysReachTheEngineTest(unittest.TestCase):
    """Every API hands the pictures' keys to the engine: without them a changed picture goes on from the old one's state."""

    @classmethod
    def setUpClass(cls):
        class Sampled(MockEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                self.last_sampling = dict(sampling or {})
                yield from super().generate(ids, max_new, sampling, cancel, embeddings)

        tok = PictureTok()
        cls.engine = Sampled(tok, "ok", max_context=32768)
        cls.engine.images = True
        svc = Service(cls.engine, tok, ChatTemplate(PUBLIC))
        svc.model_management = True                          # (/api/chat)
        cls.httpd = serve(svc, port=0)
        cls.addClassCleanup(cls.httpd.server_close)
        cls.addClassCleanup(cls.httpd.shutdown)

    def keys(self, path, body):
        self.engine.last_sampling = {}
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=60)
        self.addCleanup(c.close)
        c.request("POST", path, json.dumps({"model": "x", "stream": False, **body}), {"Content-Type": "application/json"})
        r = c.getresponse()
        text = r.read()
        self.assertEqual(r.status, 200, text)
        return self.engine.last_sampling.get("strata_img_keys")

    def check(self, path, body_of):
        a, b = (self.keys(path, body_of(data_url_color(56, 56, rgb))) for rgb in ((1, 2, 3), (4, 5, 6)))
        self.assertEqual(len(a or ()), 1)
        self.assertRegex(a[0], r"^[0-9a-f]{16}$")
        self.assertNotEqual(a, b)

    def test_chat_completions(self):
        self.check("/v1/chat/completions", lambda url: {"max_tokens": 8, "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                         {"type": "text", "text": "?"}]}]})
        self.assertIsNone(self.keys("/v1/chat/completions", {"max_tokens": 8, "messages": [
            {"role": "user", "content": "no picture"}]}))

    def test_responses(self):
        self.check("/v1/responses", lambda url: {"max_output_tokens": 8, "input": [
            {"role": "user", "content": [{"type": "input_image", "image_url": url},
                                         {"type": "input_text", "text": "?"}]}]})

    def test_messages(self):
        self.check("/v1/messages", lambda url: {"max_tokens": 8, "messages": [
            {"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                                      "data": url.split(",", 1)[1]}},
                                         {"type": "text", "text": "?"}]}]})

    def test_ollama_chat(self):
        self.check("/api/chat", lambda url: {"messages": [
            {"role": "user", "content": "?", "images": [url.split(",", 1)[1]]}]})


if __name__ == "__main__":
    unittest.main()