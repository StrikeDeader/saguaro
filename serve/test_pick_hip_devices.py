"""pick_hip_devices: which HIP devices an automatic start shows the engine (integrated chips and cards it cannot run are hidden)."""
import unittest

from serve.qfn_engine import pick_hip_devices


def dev(i, arch, gb, integrated=False, cannot=None):
    return {"index": i, "name": f"dev{i}", "arch": arch, "vram_gb": gb, "integrated": integrated, "cannot_run": cannot}


class PickHipDevices(unittest.TestCase):
    def test_single_card_unchanged(self):
        self.assertEqual(pick_hip_devices([dev(0, "gfx1201", 15.9)]), (None, None))

    def test_igpu_without_code_behind_the_card_is_hidden(self):   # mortar: 9070 XT + the 9800X3D's Radeon (reports 45.9 GiB)
        self.assertEqual(pick_hip_devices([dev(0, "gfx1201", 15.9), dev(1, "gfx1036", 45.9, True, "no code")]), ([0], None))

    def test_igpu_with_code_behind_the_card_stays_visible(self):   # a laptop / Strix Halo GPU setup compiled for
        self.assertEqual(pick_hip_devices([dev(0, "gfx1201", 15.9), dev(1, "gfx1151", 96.0, True)]), (None, None))

    def test_igpu_first_still_picks_the_card(self):          # #3203: a mini PC's 760M is device 0
        self.assertEqual(pick_hip_devices([dev(0, "gfx1103", 2.0, True), dev(1, "gfx1030", 16.0)]), ([1], None))

    def test_two_cards_and_an_igpu_keep_both_cards(self):
        self.assertEqual(pick_hip_devices([dev(0, "gfx1201", 15.9), dev(1, "gfx1201", 15.9), dev(2, "gfx1036", 45.9, True, "no code")]),
                         ([0, 1], None))

    def test_strix_halo_beside_a_small_card_stays_visible(self):
        self.assertEqual(pick_hip_devices([dev(0, "gfx1201", 15.9), dev(1, "gfx1151", 96.0, True)]), (None, None))

    def test_igpu_only_machine_unchanged(self):
        self.assertEqual(pick_hip_devices([dev(0, "gfx1151", 96.0, True)]), (None, None))

    def test_card_without_code_hidden_beside_one_with_code(self):
        self.assertEqual(pick_hip_devices([dev(0, "gfx1201", 15.9), dev(1, "gfx906", 16.0, False, "no code")]), ([0], None))


if __name__ == "__main__":
    unittest.main()
