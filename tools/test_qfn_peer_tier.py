"""tools/test_qfn_peer_tier.py - 1.3.11's peer-tier rule (plan setup-peer-device-mismatch) over families.qfn.

The PeerTier class came with v1.3.11 in tools/test_qfn_fit.py; p11-family-descriptors dissolved that module's fit
model into families/qfn.py and deleted its tests, so int-14f keeps the 1.3.11 tests here, unchanged but for the import.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import families.qfn as F  # noqa: E402


def gpu(i, gb, arch="75", name=None):
    return {"index": i, "name": name or f"GPU {i}", "vram_gb": gb, "arch": arch}


def t4s(n, gb=15.0):
    return [gpu(i, gb, "75", "Tesla T4") for i in range(n)]


class PeerTier(unittest.TestCase):
    """plan setup-peer-device-mismatch (1.3.11): the peer tier's rule - two MISMATCHED cards run the engine's
    --peer-device instead of the layer split (the larger one every layer and the experts that fit on it, the
    smaller an expert-cache tier), equal or near-equal cards keep the split.  Measured on Paul's box (Tesla P40
    24 GB + GTX 1080 8 GB, Qwen4-35B-A3B UD-Q4_K_XL): +39..44 % prompt reads (ref/paul-layer-split-run.log vs
    ref/paul-peer-device-run.log)."""

    P40 = {"index": 0, "name": "Tesla P40", "vram_gb": 24.0, "arch": "61"}
    G1080 = {"index": 1, "name": "GeForce GTX 1080", "vram_gb": 8.0, "arch": "61"}

    def test_the_measured_pair_is_a_pair_either_way_round(self):
        self.assertEqual(F.peer_pair([self.P40, self.G1080]), (self.P40, self.G1080))
        self.assertEqual(F.peer_pair([self.G1080, self.P40]), (self.P40, self.G1080))   # (the larger card first)

    def test_equal_or_near_equal_cards_are_not_a_pair(self):
        self.assertIsNone(F.peer_pair([self.P40, dict(self.P40, index=1)]))              # (2x P40, the issue #4 box)
        self.assertIsNone(F.peer_pair(t4s(2)))                                           # (2x T4)
        self.assertIsNone(F.peer_pair(t4s(4)))                                           # (4x T4, the live box)
        self.assertIsNone(F.peer_pair([gpu(0, 15.0), gpu(1, 24.0)]))                     # (T4 + P40: 62.5 %)

    def test_the_threshold_is_the_smaller_cards_share(self):
        self.assertIsNone(F.peer_pair([gpu(0, 12.0), gpu(1, 20.0)]))                     # (exactly 60 %: not below)
        self.assertIsNotNone(F.peer_pair([gpu(0, 11.9), gpu(1, 20.0)]))                  # (59.5 %: a pair)

    def test_one_three_or_more_cards_or_an_unread_vram_is_not_a_pair(self):
        self.assertIsNone(F.peer_pair([self.P40]))
        self.assertIsNone(F.peer_pair([self.P40, self.G1080, gpu(2, 8.0)]))
        self.assertIsNone(F.peer_pair([self.P40, {"index": 1, "vram_gb": 0}]))           # (unread: no pair)

    def test_the_larger_card_must_hold_its_load_plus_a_real_share(self):
        self.assertTrue(F.peer_holds(6.03, 24.0))                                        # (Paul's box: 18 GB to spare)
        self.assertFalse(F.peer_holds(6.03, 6.5))                                        # (0.5 GB left: under the floor)
        self.assertTrue(F.peer_holds(5.0, 6.0))                                          # (exactly the 1.0 floor)
        self.assertFalse(F.peer_holds(5.0, 5.9))

    def test_split_args_out_drops_the_split_and_the_split_alone(self):
        args = ["--trim-stage-weights", "--prefill-pipe", "auto", "--conversation-cache-mib", "auto",
                "--spec", "3"]
        self.assertEqual(F.split_args_out(args), ["--conversation-cache-mib", "auto", "--spec", "3"])
        self.assertEqual(F.split_args_out(["--prefill-pipe", "auto:500", "--spec", "3"]), ["--spec", "3"])
        self.assertEqual(F.split_args_out(["--spec", "3"]), ["--spec", "3"])             # (a one-card layout: kept)
        self.assertEqual(F.split_args_out([]), [])


if __name__ == "__main__":
    unittest.main()
