"""tools/test_ram_budget.py - the setup's "How much RAM can Saguaro use?" (tools/ram_budget.py, saguaro.py's ram_budget_step)."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ram_budget as RB  # noqa: E402
import saguaro as maya  # noqa: E402


class SmallMenu(unittest.TestCase):
    def test_16gb_gets_an_8gb_line_never_recommended(self):
        self.assertEqual(RB.choices(16, 8, 13.5, 12), [8.0, 12.0, 13.5])
        self.assertEqual(RB.recommended(16, 8, 13.5, 12), 12.0)
        self.assertEqual(RB.menu(16, 8, 13.5, lambda g: "x", {"kind": "arg"}, min_rec=12)["recommended"], 12.0)

    def test_others_unchanged(self):
        self.assertEqual(RB.choices(32, 12, 21.4, 12), RB.choices(32, 12, 21.4))


class BareMinimum(unittest.TestCase):
    def test_bare_line_below_the_smallest(self):
        self.assertEqual(RB.choices(16, 8, 13.5, 12, 6.0), [6.0, 8.0, 12.0, 13.5])
        self.assertEqual(RB.choices(32, 12, 21.4, 12, 6.0), [6.0, 12.0, 16.0, 21.4])
        self.assertEqual(RB.recommended(16, 8, 13.5, 12, 6.0), 12.0)      # (never the recommendation)
        self.assertEqual(RB.choices(32, 12, 21.4, 12, 11.8), RB.choices(32, 12, 21.4, 12))   # (not below: no line)

    def test_apply_writes_the_least_tier(self):
        m = RB.menu(32, 12, 21.4, lambda g: "x", {"kind": "arg", "flag": "--resident-budget-gib", "held": 4.0, "top": None},
                    min_rec=12, bare=6.0)
        cfg = {"args": ["--max-context", "65536"], "installer": {"ram_budget_menu": m}}
        RB.apply_to(cfg, 6.0)
        self.assertEqual(cfg["args"][-2:], ["--resident-budget-gib", "0.01"])
        RB.apply_to(cfg, 16.0)
        self.assertEqual(cfg["args"][-2:], ["--resident-budget-gib", "12"])

    def test_floors_and_the_pc_minimum(self):
        from families import qwen4 as Q4
        self.assertEqual(Q4.engine_floor_gib("ud-q4_k_xl", 65536), 6.0)
        self.assertEqual(Q4.engine_floor_gib("ud-q4_k_xl", 262144), 12.0)
        self.assertEqual(Q4.min_ram_gib("ud-q4_k_xl"), 10.0)
        k = Q4.released()[0]
        self.assertFalse(Q4.fit(k, "ud-iq1_m", [8.0], 8.0, "cuda")["runs"])    # (8 GB PC: under the 10 GB the floor + OS ask)
        self.assertTrue(Q4.fit(k, "ud-iq1_m", [8.0], 10.0, "cuda")["runs"])


class Rule(unittest.TestCase):
    def test_asked(self):
        self.assertTrue(RB.asked(32, 17))           # (a 32 GB laptop, Qwen4 resident: asked)
        self.assertTrue(RB.asked(64, 10))           # (64 GB or less: asked whatever the model)
        self.assertFalse(RB.asked(128, 40))         # (a big box, the model under half its RAM: dedicated, not asked)
        self.assertTrue(RB.asked(128, 80))          # (the model's RAM part over half: asked)
        self.assertFalse(RB.asked(32, 0))           # (nothing in RAM: nothing to ask)

    def test_choices(self):
        self.assertEqual(RB.choices(32, 6.5, 17), [6.5, 8, 12, 17])     # (16 is within 1.5 GB of the top: the top stands for it)
        self.assertEqual(RB.choices(32, 4, 24), [4, 6, 8, 12, 16, 24])
        self.assertEqual(RB.choices(16, 3, 40), [3, 4, 6, 8, 12, 16])   # (never more than the RAM)
        self.assertEqual(RB.choices(32, 20, 20), [20])                  # (floor = top: one line)

    def test_recommended(self):
        self.assertEqual(RB.recommended(32, 6.5, 17), 12)    # (about 40% of the RAM)
        self.assertEqual(RB.recommended(32, 14, 20), 14)     # (the floor where 40% is under it)
        self.assertEqual(RB.recommended(64, 10, 40), 24)

    def test_label(self):
        self.assertEqual(RB.label(12, "about 40 tokens/s", True, False, False), "12 GB - about 40 tokens/s (recommended)")
        self.assertEqual(RB.label(17, "about 55 tokens/s", False, True, False),
                         "17 GB - about 55 tokens/s (fastest, little left for other apps)")
        self.assertEqual(RB.label(6.5, "about 20 tokens/s", False, False, True),
                         "6.5 GB - about 20 tokens/s (leaves the most for your other apps)")


class Menu(unittest.TestCase):
    """The menu the setup keeps in the config and the page applies (RB.menu / RB.apply_to)."""
    def cfg(self, recipe, resident_top=True):
        m = RB.menu(32, 7.9, 19.3, lambda g: f"{g:.0f}", recipe, resident_top)
        return {"args": ["--expert-profile", "/p/prof.bin", "--mtp", "x"], "env": {"SAGUARO_METAL_STREAM": "0"},
                "installer": {"ram_budget_menu": m}}

    def test_menu(self):
        m = RB.menu(32, 7.9, 19.3, lambda g: f"about {g:.0f}", {"kind": "metal_arena", "held": 6.4})
        self.assertEqual(m["choices"], [8, 12, 16, 19.3])
        self.assertEqual(m["recommended"], 12)
        self.assertEqual(m["labels"][1], "12 GB - about 12 (recommended)")

    def test_metal_arena(self):
        c = RB.apply_to(self.cfg({"kind": "metal_arena", "held": 6.4}), 12)
        self.assertEqual(c["env"]["SAGUARO_METAL_STREAM"], "1")
        self.assertEqual(c["env"]["SAGUARO_METAL_ARENA_GB"], f"{5.6 * 2 ** 30 / 1e9:.1f}")
        self.assertEqual(c["env"]["SAGUARO_METAL_EXPERT_PROFILE_SAVE"], "/p/prof.bin")   # (streamed: it learns the routing)
        self.assertEqual(c["installer"]["ram_budget_gib"], 12)
        c = RB.apply_to(c, 19.3)                                                         # (the top: resident again)
        self.assertEqual(c["env"], {"SAGUARO_METAL_STREAM": "0"})
        self.assertNotIn("ram_budget_gib", c["installer"])
        c = RB.apply_to(self.cfg({"kind": "metal_arena", "held": 6.4}, resident_top=False), 19.3)
        self.assertEqual(c["env"]["SAGUARO_METAL_STREAM"], "1")                          # (a model that must stream)
        c = RB.apply_to(self.cfg({"kind": "metal_arena", "held": 6.4, "learn": False}), 12)
        self.assertNotIn("SAGUARO_METAL_EXPERT_PROFILE_SAVE", c["env"])                  # (Flash-Next: its shipped profile)

    def test_arg_env(self):
        c = RB.apply_to(self.cfg({"kind": "arg", "flag": "--resident-budget-gib", "held": 4}), 12)
        self.assertEqual(c["args"][-2:], ["--resident-budget-gib", "8"])
        c = RB.apply_to(c, 19.3)
        self.assertNotIn("--resident-budget-gib", c["args"])
        c = RB.apply_to(self.cfg({"kind": "env", "name": "SAGUARO_GLM_RAM_GB", "held": 2}), 16)
        self.assertEqual(c["env"]["SAGUARO_GLM_RAM_GB"], "14")
        c = RB.apply_to(self.cfg({"kind": "env", "name": "SAGUARO_DS4_COPY_GB", "held": 2, "gb": True}), 16)
        self.assertEqual(c["env"]["SAGUARO_DS4_COPY_GB"], f"{14 * 2 ** 30 / 1e9:.1f}")                 # (DeepSeek: GB)
        c = RB.apply_to(self.cfg({"kind": "arg", "flag": "--expert-gb", "held": 4, "gb": True}), 12)
        self.assertEqual(c["args"][-2:], ["--expert-gb", f"{8 * 2 ** 30 / 1e9:.1f}"])          # (GLM: GB)

    def test_arg_top(self):
        c = RB.apply_to(self.cfg({"kind": "arg", "flag": "--resident-budget-gib", "held": 4, "top": "15"}), 12)
        self.assertEqual(c["args"][-2:], ["--resident-budget-gib", "8"])
        c = RB.apply_to(c, 19.3)                                                  # (the top: QFN's dedicated tier back)
        self.assertEqual(c["args"].count("--resident-budget-gib"), 1)
        self.assertEqual(c["args"][-2:], ["--resident-budget-gib", "15"])

    def test_refused(self):
        with self.assertRaises(ValueError):
            RB.apply_to(self.cfg({"kind": "metal_arena", "held": 6.4}), 10)     # (not on the menu)
        with self.assertRaises(ValueError):
            RB.apply_to({"installer": {}}, 12)                                    # (no menu kept)


class Step(unittest.TestCase):
    class A:
        yes = True
        ram_budget_gib = None

    def test_not_asked(self):
        self.assertIsNone(maya.ram_budget_step(self.A(), 128, 10, 40, lambda g: ""))

    def test_menu_default(self):
        with patch.object(maya, "choose", return_value=2) as ch:
            got = maya.ram_budget_step(self.A(), 32, 6.5, 17, lambda g: f"{g:.0f}")
        self.assertEqual(got, 12)
        self.assertEqual(ch.call_args.args[3], 2)                  # (Enter: the recommended line)
        self.assertIn("(recommended)", ch.call_args.args[2][2][0])

    def test_flag(self):
        a = self.A()
        a.ram_budget_gib = 10
        self.assertEqual(maya.ram_budget_step(a, 128, 6.5, 17, lambda g: ""), 10)   # (the flag answers even unasked)
        a.ram_budget_gib = 2
        with patch.object(maya, "warn") as w:
            self.assertEqual(maya.ram_budget_step(a, 32, 6.5, 17, lambda g: ""), 6.5)   # (raised to the floor, said)
        self.assertIn("6.5 GB to 17 GB", w.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
