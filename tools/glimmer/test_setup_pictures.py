"""tools/glimmer/test_setup_pictures.py - gl-pictures-141 step 4, the setup's half: the catalog offers the
model's own mmproj with the default pack (the gate lets it through, the download weighs it), and host_config()
names it - with the picture reader's path - in the host's config, or stays text only when the reader is not
there (the host's bind refuses an mmproj without its reader, so the two go in together or neither).

    python3 -m unittest tools.glimmer.test_setup_pictures

CPU only; no GPU, no engine, no card, no download.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tools.glimmer import setup as GL

MMPROJ_NAME = "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
MMPROJ_SIZE = 1664293760
MMPROJ_SHA = "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827"


class CatalogTest(unittest.TestCase):
    def test_the_default_pack_carries_the_mmproj(self):
        roles = [e["role"] for e in GL.pack_files(GL.default_pack_name())]
        self.assertEqual(roles, ["model", "drafter", "mmproj"])
        mm = next(e for e in GL.pack_files(GL.default_pack_name()) if e["role"] == "mmproj")
        self.assertEqual(mm["name"], MMPROJ_NAME)
        self.assertEqual(mm["size"], MMPROJ_SIZE)
        self.assertEqual(mm["sha256"], MMPROJ_SHA)
        self.assertEqual(mm["repo"], "meta-models/Muse-Glimmer-1.5-30B-GGUF")
        self.assertTrue(GL.pinned(mm))          # the gate lets it through
        self.assertIn(mm, GL.downloadable(GL.default_pack_name()))

    def test_the_download_weighs_it(self):
        # the default pack's download: model + drafter + mmproj
        gb = GL.download_gb(GL.default_pack_name())
        total = sum(e["size"] for e in GL.downloadable(GL.default_pack_name())) / 1e9
        self.assertAlmostEqual(gb, total, places=6)
        self.assertGreater(gb, GL.main_gb(GL.default_pack_name()) + GL.drafter_gb(GL.default_pack_name()))

    def test_the_other_packs_stay_text_only(self):
        for p in GL.packs():
            if p == GL.default_pack_name():
                continue
            self.assertNotIn("mmproj", [e["role"] for e in GL.pack_files(p)])

    def test_the_other_repos_mmprojs_stay_held(self):
        held = GL.held()
        self.assertNotIn("meta-models", held)               # its mmproj left the hold (the default pack's)
        self.assertIn("ggml-org", held)                     # BF16 / Q8_0 stay held, the pins on record
        self.assertIn("unsloth", held)
        self.assertTrue(any("mmproj" in f for f in held["ggml-org"]["files"]))

    def test_the_entry_offers_it(self):
        m = GL.entry(GL.default_pack_name())
        self.assertIn(MMPROJ_NAME, m["files"])
        self.assertEqual(m["files"][MMPROJ_NAME], MMPROJ_SIZE)
        self.assertEqual(m["sha256"][MMPROJ_NAME], MMPROJ_SHA)


class HostConfigTest(unittest.TestCase):
    def test_mmproj_and_reader_together(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = GL.host_config(d, "/x/saguaro-model",
                                 files={"model": "m.gguf", "drafter": "d.gguf", "mmproj": "mm.gguf"},
                                 vision_exe="/x/build-vision-glimmer/bin/vision-glimmer")
            self.assertEqual(cfg["mmproj"], str(Path(d) / "mm.gguf"))
            self.assertEqual(cfg["vision_exe"], "/x/build-vision-glimmer/bin/vision-glimmer")

    def test_no_reader_no_mmproj(self):
        # (the host's bind refuses an mmproj without its reader - the two go in together or neither)
        with tempfile.TemporaryDirectory() as d:
            cfg = GL.host_config(d, "/x/saguaro-model",
                                 files={"model": "m.gguf", "mmproj": "mm.gguf"})
            self.assertNotIn("mmproj", cfg)
            self.assertNotIn("vision_exe", cfg)

    def test_no_mmproj_text_only(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = GL.host_config(d, "/x/saguaro-model", files={"model": "m.gguf"})
            self.assertNotIn("mmproj", cfg)
            self.assertNotIn("vision_exe", cfg)

    def test_the_default_files_carry_it(self):
        names = {e["role"]: e["name"] for e in GL.default_pack()}
        self.assertIn("mmproj", names)
        self.assertEqual(names["mmproj"], MMPROJ_NAME)


if __name__ == "__main__":
    unittest.main()