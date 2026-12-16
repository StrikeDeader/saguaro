#!/usr/bin/env python3
"""tools/qwen4/test_vision_smoke_saves.py - q1-rc3-fixes, bug 2: mangonel's 1.3.10-rc3 restart-saves step failed
("NO read-back line") because the picture conversation's turn save was refused by the session folder's cap - the
cap is the disk's free space minus a 16 GB reserve, and the step's work folder sat on a tmpfs /tmp that earlier
gate steps had filled (cap 42.9 GB at rc1, 0.7 GB at rc3).  vision_smoke now names that refusal in its FAIL line.
CPU only.

    cd <repo root> && /opt/llm/saguaro/.venv/bin/python -m unittest tools.qwen4.test_vision_smoke_saves -v
"""
import unittest

from tools.qwen4 import vision_smoke as VS

# the rc3 run's own lines (/tmp/qwen4-vision-niitk76h/server.log on mangonel, 2026-12-16)
RC3 = """\
2026-12-16 06:13:55.064 saguaro serve: session dir: cap 0.7 GB = 16.7 GB free on disk + 0.0 GB in the folder - 16.0 GB kept free (the reserve; 135.2 GB disk) (under --session-dir-gib)
2026-12-16 06:14:13.631 saguaro serve: session dir: turn save (slot1): 43 tokens, 64 MiB written, 0 MiB already in its file, 64 MiB hashed, 0 MiB compared with its file, 67 ms in the background; the capture took the serve thread 61 ms (whole capture)
2026-12-16 06:14:13.640 [saguaro] sessions: could not save a 1,813-token conversation (see the engine log)
2026-12-16 06:14:13.640 saguaro serve: session dir: turn save (slot3) failed: session log: the session folder's cap (617 MiB) would be crossed: 150 MiB to write, 588 MiB in the folder that cannot go now (in use, or not conversation files); the next one is written whole
2026-12-16 06:14:52.940 saguaro serve: session dir: cap 0.6 GB = 16.0 GB free on disk + 0.6 GB in the folder - 16.0 GB kept free (the reserve; 135.2 GB disk) (under --session-dir-gib)
"""
# the rc1 run (passed): the save landed, the conversation came back
RC1 = """\
2026-12-16 01:49:15.765 saguaro serve: session dir: cap 42.9 GB = 58.9 GB free on disk + 0.0 GB in the folder - 16.0 GB kept free (the reserve; 135.2 GB disk) (under --session-dir-gib)
2026-12-16 01:50:22.550 [saguaro] sessions: reading a 1,813-token conversation back from disk (158 MB, 0.1 s)
"""


class SaveTrouble(unittest.TestCase):
    def test_the_rc3_refusal_is_named_with_the_cap(self):
        t = VS.save_trouble(RC3)
        self.assertIn("turn save (slot3) failed: session log: the session folder's cap (617 MiB) would be crossed", t)
        self.assertIn("[session dir: cap 0.6 GB = 16.0 GB free on disk", t)   # (the last cap line)

    def test_a_clean_run_says_nothing(self):
        self.assertEqual(VS.save_trouble(RC1), "")
        self.assertEqual(VS.save_trouble(""), "")


if __name__ == "__main__":
    unittest.main()
