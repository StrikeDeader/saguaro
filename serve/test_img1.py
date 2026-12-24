"""IMG1, the one picture ABI (serve/img1.py): the blob's layout, its limits, the SVE1 answer.

    python -m unittest serve.test_img1 -v
"""
import struct
import tempfile
import unittest
from pathlib import Path

from serve import img1


class Pic:
    def __init__(self, w, h, b=None):
        self.width, self.height = w, h
        self.rgb = b if b is not None else b"\x00" * (w * h * 3)


class Blob(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def test_round_trip(self):
        a, b = Pic(2, 3, b"\x01" * 18), Pic(4, 1, b"\x02" * 12)
        path = img1.write(self.dir / "x.img", [a, b], [5, 30])
        data = path.read_bytes()
        self.assertEqual(data[:8], struct.pack("<4si", b"IMG1", 2))
        self.assertEqual(struct.unpack_from("<qii", data, 8), (5, 2, 3))
        self.assertEqual(data[8 + 16:8 + 16 + 18], b"\x01" * 18)
        self.assertEqual([h.start for h in img1.read_headers(data)], [5, 30])
        self.assertEqual([(h.width, h.height) for h in img1.read_headers(data)], [(2, 3), (4, 1)])

    def test_starts_default_to_minus_one(self):
        path = img1.write(self.dir / "y.img", [Pic(1, 1)])
        self.assertEqual(img1.read_headers(path.read_bytes())[0].start, -1)

    def test_one_picture_is_the_record_layout_dsi1_and_mmi1_use(self):
        """IMG1's per-picture record is DSI1's / MMI1's record with a different magic: byte-compatible."""
        pic = Pic(2, 2, b"\xaa" * 12)
        img1_data = img1.write(self.dir / "a.img", [pic], [7]).read_bytes()
        dsi1_data = struct.pack("<4si", b"DSI1", 1) + struct.pack("<qii", 7, 2, 2) + pic.rgb
        mmi1_data = struct.pack("<4si", b"MMI1", 1) + struct.pack("<qii", 7, 2, 2) + pic.rgb
        self.assertEqual(img1_data[4:], dsi1_data[4:])
        self.assertEqual(img1_data[4:], mmi1_data[4:])

    def test_refusals(self):
        with self.assertRaises(ValueError):
            img1.write(self.dir / "n.img", [])
        with self.assertRaises(ValueError):
            img1.write(self.dir / "n.img", [Pic(1, 1)] * (img1.MAX_COUNT + 1))
        with self.assertRaises(ValueError):
            img1.write(self.dir / "n.img", [Pic(img1.MAX_SIDE + 1, 1)])
        with self.assertRaises(ValueError):
            img1.write(self.dir / "n.img", [Pic(2049, 2049)])          # over MAX_PIXELS
        with self.assertRaises(ValueError):
            img1.write(self.dir / "n.img", [Pic(2, 2, b"\x00" * 11)])  # short pixels

    def test_read_refusals(self):
        for bad, why in ((b"", "empty"), (b"IMGX" + b"\x01" * 4, "magic"),
                         (struct.pack("<4si", b"IMG1", 0), "zero count"),
                         (struct.pack("<4si", b"IMG1", img1.MAX_COUNT + 1), "count over"),
                         (struct.pack("<4si", b"IMG1", 1) + struct.pack("<qii", 0, 0, 5), "zero side"),
                         (struct.pack("<4si", b"IMG1", 1), "short record")):
            with self.subTest(why=why), self.assertRaises(ValueError):
                img1.read_headers(bad)
        # a header that claims more pixels than the file holds
        bad = struct.pack("<4si", b"IMG1", 1) + struct.pack("<qii", 0, 4, 4) + b"\x00" * 10
        with self.assertRaises(ValueError):
            img1.read_headers(bad)


class Sve1(unittest.TestCase):
    def test_headers(self):
        rec = struct.pack("<5i", img1.SVE1_MAGIC, 4, 2, 2, 8) + bytes(range(4 * 8 * 4))
        self.assertEqual(img1.sve1_headers(rec + rec), [(4, 2, 2, 8), (4, 2, 2, 8)])

    def test_refusals(self):
        for bad in (b"", struct.pack("<5i", 1, 4, 2, 2, 8), struct.pack("<5i", img1.SVE1_MAGIC, 0, 2, 2, 8),
                    struct.pack("<5i", img1.SVE1_MAGIC, 4, 2, 2, 8)):     # short record
            with self.assertRaises(ValueError):
                img1.sve1_headers(bad)


if __name__ == "__main__":
    unittest.main()