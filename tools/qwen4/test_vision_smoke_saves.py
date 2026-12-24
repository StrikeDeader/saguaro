#!/usr/bin/env python3
"""tools/qwen4/test_vision_smoke_saves.py - q1-rc3-fixes, bug 2: mangonel's 1.3.10-rc3 restart-saves step failed
("NO read-back line") because the picture conversation's turn save was refused by the session folder's cap - the
cap is the disk's free space minus a 16 GB reserve, and the step's work folder sat on a tmpfs /tmp that earlier
gate steps had filled (cap 42.9 GB at rc1, 0.7 GB at rc3).  vision_smoke now names that refusal in its FAIL line.

And planner-metal-lines item 3: the disk step's reuse read (reads_after) printed "?" on 1.4 - the engine's
per-request reuse line changed shape (p5-conv-identity, generate.cpp's conv_place: "saguaro conv: slot N takes
the request: <mode> (hint H), R of P prompt tokens served by the slot's state, tier <tier>") and only the two
older shapes were parsed.  It parses the new line and both old ones now.

CPU only.

    cd <repo root> && /opt/llm/saguaro/.venv/bin/python -m unittest tools.qwen4.test_vision_smoke_saves -v
"""
import pathlib
import tempfile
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


# planner-metal-lines item 3 - the reuse lines reads_after parses.  1.4's own (generate.cpp's conv_place,
# p5-conv-identity): "saguaro conv: slot N takes the request: <mode> (hint H), R of P prompt tokens served by
# the slot's state, tier <tier>" (R of P: served first, the prompt's total second).  The two older shapes an
# older engine's log carries: the solo request's line and the batch slot's admission line.
CONV_LINE = ("2026-12-19 01:01:00.123 saguaro conv: slot 0 takes the request: continue (hint 7), "
             "1500 of 1813 prompt tokens served by the slot's state, tier slot")
CONV_NEW = ("2026-12-19 01:01:01.000 saguaro conv: slot 1 takes the request: new (hint 0), "
            "0 of 512 prompt tokens served by the slot's state, tier none")
CONV_BRANCH = ("2026-12-19 01:01:02.000 saguaro conv: slot 0 takes the request: branch (hint 7), "
               "900 of 1900 prompt tokens served by the slot's state, tier slot, "
               "diverges within the held stream at token 1200")
SOLO_LINE = ("2026-12-16 06:14:52.940 saguaro serve: prompt 1000 tokens = 200 reused + 800 read in 100 ms "
             "(8000.0 tok/s), 50 generated in 500 ms (100.0 tok/s)")
ADMIT_LINE = ("2026-12-16 06:14:52.940 saguaro batch: slot 0 admitted beside the decoding slots: 500 prompt "
              "tokens (100 reused) read in 100 ms after 5 ms queued; the other slots decoded 2 rows during the "
              "read; first token 120 ms after its BGEN")
BACK = "[saguaro] sessions: reading a 1,813-token conversation back from disk (158 MB, 0.1 s)"   # the disk step's anchor


class ReadsAfter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = pathlib.Path(self.tmp.name) / "server.log"

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, *lines):
        self.log.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def reads(self):
        return VS.reads_after(self.log, "conversation back from disk", 0, 0.5)[0]

    def test_the_14_conv_line_parses(self):
        """pin (planner-metal-lines item 3): the disk step's reuse read on 1.4's line - the gate's
        restart-saves step printed "?" because only the older shapes parsed."""
        self.write(BACK, CONV_LINE)
        self.assertEqual(self.reads(), [(1813, 1500, 313)])

    def test_the_new_tier_none_and_branch_shapes(self):
        self.write(BACK, CONV_NEW)
        self.assertEqual(self.reads(), [(512, 0, 512)])
        self.write(BACK, CONV_BRANCH)
        self.assertEqual(self.reads(), [(1900, 900, 1000)])

    def test_the_old_shapes_still_parse(self):
        """The two older lines an older engine's log carries - the shapes the disk step parsed before 1.4."""
        self.write(BACK, SOLO_LINE)
        self.assertEqual(self.reads(), [(1000, 200, 800)])
        self.write(BACK, ADMIT_LINE)
        self.assertEqual(self.reads(), [(500, 100, 400)])

    def test_only_the_lines_after_the_anchor_count(self):
        self.write(CONV_LINE, BACK, CONV_LINE)
        self.assertEqual(self.reads(), [(1813, 1500, 313)])

    def test_no_line_means_no_read(self):
        self.write(BACK)
        self.assertEqual(self.reads(), [])


if __name__ == "__main__":
    unittest.main()
