"""The one preprocessor base and the Qwen4 family's preprocessor (serve/preprocess.py): the family data, the
base's chain, and Qwen4Preprocessor byte-identical to today's Qwen4 path (serve/qfn_engine.py's Vision.normalize)
over the fixture images.

    python -m unittest serve.test_preprocess -v
"""
import io
import unittest

from serve import preprocess as PP

try:
    from PIL import Image
except ImportError:                 # Pillow is optional for the server; the tests need it
    Image = None


def _png(mode, color, size=(37, 23), **kw):
    im = Image.new(mode, size, color)
    buf = io.BytesIO()
    im.save(buf, format="PNG", **kw)
    return buf.getvalue()


def _jpeg(size=(40, 20), color=(200, 30, 30), orientation=None):
    im = Image.new("RGB", size, color)
    exif = Image.Exif()
    if orientation is not None:
        exif[0x0112] = orientation
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()


def _format(fmt, mode="RGB", color=(10, 20, 30), size=(31, 17)):
    im = Image.new(mode, size, color)
    buf = io.BytesIO()
    im.save(buf, format=fmt)
    return buf.getvalue()


def fixtures():
    """The fixture images: every branch of today's Qwen4 path plus the base's decode branches."""
    out = {}
    out["png-rgb"] = _png("RGB", (1, 2, 3))
    out["png-rgba-clear"] = _png("RGBA", (9, 9, 9, 0))            # transparent: white, not black
    out["png-l"] = _png("L", 128)
    out["png-palette-transparency"] = _png("P", 3, colors=4)      # palette with transparency info absent -> P branch
    im = Image.new("P", (5, 5))
    im.info["transparency"] = 0
    buf = io.BytesIO()
    im.save(buf, format="PNG", transparency=0)
    out["png-palette-transparent"] = buf.getvalue()
    out["jpeg-plain"] = _jpeg()                                   # no EXIF tag: passes through
    out["jpeg-exif-1"] = _jpeg(orientation=1)                     # tag 1: passes through
    out["jpeg-exif-6"] = _jpeg(orientation=6)                     # turned: re-encoded upright
    out["jpeg-exif-8"] = _jpeg(orientation=8)
    out["bmp"] = _format("BMP")
    out["gif"] = _format("GIF")
    out["webp"] = _format("WEBP")                                 # not stb-readable: re-encoded to PNG
    out["tiff"] = _format("TIFF")
    out["broken-jpeg"] = b"\xff\xd8\xff" + b"not a jpeg"          # passes through (tag unreadable)
    out["broken-png"] = b"\x89PNG\r\n\x1a\n" + b"not a png"       # passes through (the PNG magic passes as sent)
    return out


@unittest.skipIf(Image is None, "Pillow is not installed")
class Qwen4ByteIdentical(unittest.TestCase):
    """Qwen4Preprocessor.prepare() == today's Qwen4 path (serve/qfn_engine.py's Vision.normalize), byte for byte."""

    def setUp(self):
        from serve.qfn_engine import Vision
        self.today = Vision.normalize
        self.qwen4 = PP.Qwen4Preprocessor()

    def test_the_fixture_images(self):
        for name, data in fixtures().items():
            with self.subTest(fixture=name):
                self.assertEqual(self.qwen4.prepare(data), self.today(data))

    def test_a_refusal_says_the_same(self):
        data = _format("WEBP")[:20]                               # a truncated picture: both refuse with the same words
        with self.assertRaises(ValueError) as got:
            self.qwen4.prepare(data)
        with self.assertRaises(ValueError) as want:
            self.today(data)
        self.assertEqual(str(got.exception), str(want.exception))

    def test_a_turned_jpeg_comes_out_upright_as_a_png(self):
        out = self.qwen4.prepare(fixtures()["jpeg-exif-6"])
        self.assertEqual(out[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(Image.open(io.BytesIO(out)).size, (20, 40))

    def test_transparent_areas_become_white(self):
        # a PNG passes through as it was sent (stb reads its alpha); a format that is re-encoded is flattened
        out = self.qwen4.prepare(_format("WEBP", "RGBA", (9, 9, 9, 0), size=(5, 5)))
        self.assertEqual(out[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(Image.open(io.BytesIO(out)).getpixel((0, 0)), (255, 255, 255))


@unittest.skipIf(Image is None, "Pillow is not installed")
class Qwen4Family(unittest.TestCase):
    def test_the_family_data(self):
        f = PP.Qwen4Preprocessor.family
        self.assertEqual((f.name, f.patch, f.merge, f.factor), ("qwen4", 16, 2, 32))
        self.assertIsNone(f.resample)                     # the tower resizes (today's path: the server does not)
        self.assertEqual(f.padding, "none")               # stretched to the smart_resize size, not padded
        self.assertEqual((f.mean, f.std), ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))

    def test_grid_and_span(self):
        q = PP.Qwen4Preprocessor()
        self.assertEqual(q.grid(640, 480), (20, 15))
        self.assertEqual(q.placeholder_span(640, 480), 300)
        self.assertEqual(q.placeholder_span(32, 32), 1)

    def test_smart_resize_keeps_sides_on_the_factor(self):
        f = PP.Qwen4Preprocessor.family
        for h, w in ((600, 440), (100, 100), (1920, 1080), (33, 77)):
            h2, w2 = PP.smart_resize(h, w, f)
            self.assertEqual((h2 % 32, w2 % 32), (0, 0))
            self.assertGreaterEqual((h2, w2), (32, 32))

    def test_an_extreme_aspect_is_refused(self):
        with self.assertRaises(ValueError):
            PP.smart_resize(20001, 30, PP.Qwen4Preprocessor.family)


class BaseChain(unittest.TestCase):
    """The base's own chain over a family that resizes server-side (the shape mm3/hy4's P7 ports take)."""

    class Demo(PP.Preprocessor):
        family = PP.Family(name="demo", patch=14, merge=2, resample="BICUBIC", padding="none",
                           mean=(0.5, 0.5, 0.5), std=(0.2, 0.2, 0.2),
                           min_pixels=4 * 28 * 28, max_pixels=672 * 672)

    @unittest.skipIf(Image is None, "Pillow is not installed")
    def test_prepare(self):
        data = _png("RGBA", (255, 0, 0, 0), size=(1000, 800))
        pic = self.Demo().prepare(data)
        self.assertIsInstance(pic, PP.Picture)
        h, w = PP.smart_resize(800, 1000, self.Demo.family)
        self.assertEqual((pic.width, pic.height), (w, h))
        self.assertEqual(len(pic.rgb), w * h * 3)
        self.assertEqual(pic.n, self.Demo().placeholder_span(h, w))
        self.assertEqual((h % 28, w % 28), (0, 0))
        self.assertLessEqual(w * h, 672 * 672)
        # the transparent picture is white where it was clear
        self.assertEqual(pic.rgb[:3], b"\xff\xff\xff")

    @unittest.skipIf(Image is None, "Pillow is not installed")
    def test_decode_applies_exif_and_white(self):
        im = PP.Preprocessor.decode(_jpeg(orientation=6))
        self.assertEqual(im.size, (20, 40))
        self.assertEqual(im.mode, "RGB")

    @unittest.skipIf(Image is None, "Pillow is not installed")
    def test_a_picture_it_cannot_read_is_a_value_error(self):
        with self.assertRaises(ValueError):
            PP.Preprocessor.decode(b"\x89PNG\r\n\x1a\n" + b"not a png")


if __name__ == "__main__":
    unittest.main()