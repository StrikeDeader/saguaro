"""tools/test_copies_plan.py - one engine or a copy per card group (tools/copies_plan.py): the rule, no card."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import copies_plan as cp  # noqa: E402

PAIRS, NODES = {(0, 1), (2, 3)}, {0: 0, 1: 0, 2: 1, 3: 1}


class RuleTest(unittest.TestCase):
    def at_least(self, n):
        return lambda group, copies: (len(group) >= n, f"{len(group)} cards")

    def test_linked_cards_stay_together(self):
        self.assertEqual(cp.propose([0, 1, 2, 3], PAIRS, NODES, self.at_least(1))[0], [[0, 1], [2, 3]])
        self.assertEqual(cp.propose([0, 1, 2, 3], {(0, 2), (3, 1)}, {}, self.at_least(1))[0], [[0, 2], [1, 3]])

    def test_a_group_too_small_is_joined(self):
        self.assertEqual(cp.propose([0, 1, 2, 3], PAIRS, NODES, self.at_least(3))[0], [[0, 1, 2, 3]])
        self.assertEqual(cp.propose([0, 1, 2, 3], set(), {0: 0, 1: 1, 2: 0, 3: 1}, self.at_least(2))[0], [[0, 2], [1, 3]])

    def test_one_card_or_all_linked_is_one_engine(self):
        self.assertEqual(cp.propose([0], set(), {}, self.at_least(1))[0], [[0]])
        self.assertEqual(cp.propose([0, 1], {(0, 1)}, {}, self.at_least(1))[0], [[0, 1]])
        self.assertEqual(cp.propose([0, 1], set(), {}, self.at_least(1))[0], [[0], [1]])

    def test_a_part_of_the_model_off_the_cards_is_too_small(self):
        def plan(valid, weights, experts):
            return {"valid": valid, "pools": {"weights_must_bytes": weights}, "experts": {"vram_bytes": experts},
                    "devices": [{"need_bytes": 1, "have_bytes": 2}]}
        whole = plan(True, 1000, 500)
        self.assertTrue(cp.verdict(plan(True, 1010, 500), whole, 4, 10)[0])
        self.assertFalse(cp.verdict(plan(False, 1000, 500), whole, 4, 10)[0])
        self.assertFalse(cp.verdict(plan(True, 850, 500), whole, 4, 10)[0])       # (a CPU slice)
        self.assertFalse(cp.verdict(plan(True, 1000, 200), whole, 4, 10)[0])      # (fewer experts in VRAM)


if __name__ == "__main__":
    unittest.main()
