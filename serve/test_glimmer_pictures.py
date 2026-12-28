"""serve/test_glimmer_pictures.py - gl-pictures-141 step 2, the server's half: Glimmer's picture facts
(serve/families/glimmer.py) and the server's prepare() branch that writes the request's IMG1 blob.

    python -m unittest serve.test_glimmer_pictures

Offline, no GPU, no engine, no tower: the template is the pack's own (tools/glimmer/chat_template.jinja, the
pin serve/test_glimmer_encoding.py holds), the tokenizer the small stand-in with the template's marks as
single tokens, the pictures generated here (Pillow).  The family's numbers are checked against the tower's
own arithmetic done here (mtmd's muse_glimmer_grid_size, by hand - the C++ side's own tests are
glm_vision_test and glm_model_test), and the blob against serve/img1.py's readers.
"""
from __future__ import annotations

import base64
import io
import unittest
from pathlib import Path
from types import SimpleNamespace

from serve import img1
from serve.families import glimmer
from serve.frontend import ChatTemplate, openai_to_messages
from serve.server import ByteTokenizer, MockEngine, Service

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "tools" / "glimmer" / "chat_template.jinja"


class PictureTok(ByteTokenizer):
    """ByteTokenizer with the template's picture marker as one token (the pack's tokenizer names it special)."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<|patch|>"]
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
    """The family's numbers against the tower's own arithmetic (mtmd's muse_glimmer_grid_size, by hand)."""

    def test_cell(self):
        self.assertEqual(glimmer.PATCH, 14)
        self.assertEqual(glimmer.MERGE, 2)
        self.assertEqual(glimmer.tower_cell(), 28)
        # the tower's budget: 4,096 tokens of 28 x 28 pixels
        self.assertEqual(glimmer.tower_max_pixels(), 4096 * 28 * 28)

    def test_grid_tokens(self):
        # whole cells under the cap: the picture's own grid (56/28 = 2, 100/28 -> 2 x 4 by the aspect rule)
        self.assertEqual(glimmer.grid_tokens(56, 56), (2, 2))
        self.assertEqual(glimmer.grid_tokens(100, 50), (2, 4))
        # 2000 x 1000 is inside the budget (2,000,000 <= 3,211,264): the aspect rule's grid, 36 x 72
        self.assertEqual(glimmer.grid_tokens(2000, 1000), (36, 72))
        # past the cap: the grid the cap admits, 64 x 64 - the tower's maximum input
        self.assertEqual(glimmer.grid_tokens(3000, 3000), (64, 64))
        self.assertEqual(glimmer.grid_tokens(3000, 3000)[0] * glimmer.grid_tokens(3000, 3000)[1],
                         glimmer.TOKENS_PER_PICTURE)
        # a side the tower cannot read
        self.assertEqual(glimmer.grid_tokens(0, 5), (0, 0))

    def test_the_span_is_the_towers_rows(self):
        prep = glimmer.GlimmerPreprocessor()
        self.assertEqual(prep.placeholder_span(56, 56), 4)
        self.assertEqual(prep.placeholder_span(1000, 2000), 36 * 72)
        self.assertEqual(prep.placeholder_span(1792, 1792), 4096)


class PreprocessorTest(unittest.TestCase):
    def test_a_picture_within_the_budget_passes_through(self):
        pic = glimmer.GlimmerPreprocessor().prepare(png(56, 56))
        self.assertEqual((pic.width, pic.height), (56, 56))
        self.assertEqual(pic.n, 4)
        self.assertEqual(len(pic.rgb), 56 * 56 * 3)

    def test_a_picture_inside_the_budget_but_off_the_grid_passes_through(self):
        # 2000 x 1000: over the tower's cell grid but inside its pixel budget - the tower resizes to its own
        # grid (36 x 72); the server leaves the pixels alone and the span is the tower's grid
        pic = glimmer.GlimmerPreprocessor().prepare(png(2000, 1000))
        self.assertEqual((pic.width, pic.height), (2000, 1000))
        self.assertEqual(pic.n, 36 * 72)
        self.assertEqual(len(pic.rgb), 2000 * 1000 * 3)

    def test_a_picture_over_the_budget_is_scaled_to_the_towers_grid(self):
        pic = glimmer.GlimmerPreprocessor().prepare(png(3000, 3000))
        # the tower's own grid target: 64 x 64 cells of 28 pixels - the sides the tower reads without
        # resizing again, and the span its answer carries
        self.assertEqual((pic.width, pic.height), (1792, 1792))
        self.assertEqual(pic.n, 4096)
        self.assertEqual(len(pic.rgb), 1792 * 1792 * 3)

    def test_a_picture_over_the_side_bound_the_tower_can_read_is_scaled(self):
        # (glimmer-video-bounds-144 item 5: a side over IMG1's 8192 bound is scaled to the tower's own grid
        #  target first, as an over-budget picture is - the tower reads the target without resizing it again,
        #  and IMG1 carries it.  8193 x 150 is inside the pixel budget, so the server used to pass it through
        #  as it is and the blob's bound refused it - though the tower's grid for it, 5 x 292, the target
        #  8176 x 140, is inside the bound: the tower could read it.)
        pic = glimmer.GlimmerPreprocessor().prepare(png(8193, 150))
        self.assertEqual((pic.width, pic.height), (8176, 140))
        self.assertEqual(pic.n, 5 * 292)
        self.assertEqual(len(pic.rgb), 8176 * 140 * 3)
        img1.check([pic])                       # and the blob carries it

    def test_a_picture_the_tower_cannot_carry_is_refused_by_name(self):
        # (the hunt's own example: 9000 x 350 is inside the pixel budget, but the tower's grid for it -
        #  12 x 321, the target 8988 x 336 - has a side over IMG1's bound: no picture the tower could read
        #  comes of it.  Refused by name, naming the sides the request carried - the blob's bound alone
        #  would name the scaled picture the client never sent.)
        with self.assertRaises(ValueError) as cm:
            glimmer.GlimmerPreprocessor().prepare(png(9000, 350))
        self.assertIn("9000 x 350", str(cm.exception))
        self.assertIn("8192", str(cm.exception))


class ExpandIdsTest(unittest.TestCase):
    def svc(self, tok=None):
        return SimpleNamespace(tok=tok or PictureTok())

    def test_the_markers_become_the_pictures_spans(self):
        tok = PictureTok()
        mark = tok.special_tokens["<|patch|>"]
        ids = [1, 2, mark, 3, mark, 4]
        pics = [SimpleNamespace(n=4, width=56, height=56), SimpleNamespace(n=2, width=56, height=28)]
        out, starts = glimmer.expand_ids(self.svc(tok), ids, pics)
        self.assertEqual(out, [1, 2] + [mark] * 4 + [3] + [mark] * 2 + [4])
        self.assertEqual(starts, [2, 7])

    def test_more_markers_than_pictures_is_refused(self):
        tok = PictureTok()
        mark = tok.special_tokens["<|patch|>"]
        with self.assertRaises(ValueError):
            glimmer.expand_ids(self.svc(tok), [1, mark, mark], [SimpleNamespace(n=4, width=1, height=1)])

    def test_a_tokenizer_that_does_not_name_the_marker_is_refused(self):
        with self.assertRaises(ValueError):
            glimmer.expand_ids(self.svc(ByteTokenizer()), [1, 2], [SimpleNamespace(n=4)])


class PrepareBranchTest(unittest.TestCase):
    """Service.prepare()'s model-host branch: the marker swap, the IMG1 blob and its starts, and the refusals."""

    def service(self, images: bool):
        tok = PictureTok()
        eng = MockEngine(tok, "x", max_context=32768)
        eng.images = images
        return Service(eng, tok, ChatTemplate(PUBLIC)), tok

    def prepare(self, svc, content):
        msgs, tools, kw = openai_to_messages({"messages": [{"role": "user", "content": content}],
                                              "max_tokens": 50}, glimmer=True)
        return svc.prepare(msgs, tools, kw, 50)

    def test_a_picture_request_gets_its_blob_and_its_span(self):
        svc, tok = self.service(images=True)
        self.addCleanup(lambda: getattr(svc.embeddings, "path", None)
                        and Path(svc.embeddings.path).unlink(missing_ok=True))
        mark = tok.special_tokens["<|patch|>"]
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
        self.prepare(svc, [{"type": "image_url", "image_url": {"url": data_url(56, 56)}},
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
    and a changed picture another (QFN #2228 / #36)."""

    def service(self):
        tok = PictureTok()
        eng = MockEngine(tok, "x", max_context=32768)
        eng.images = True
        return Service(eng, tok, ChatTemplate(PUBLIC))

    def keys_of(self, svc, content):
        msgs, tools, kw = openai_to_messages({"messages": [{"role": "user", "content": content}],
                                              "max_tokens": 50}, glimmer=True)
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
        # the picture the PNG carries, both within the budget: they pass through to the same prepared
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


if __name__ == "__main__":
    unittest.main()