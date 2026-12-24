"""tools/test_sim_switch.py - SAGUARO_SIM_RAM_GB / SAGUARO_SIM_VRAM_GB, the test switches for a small machine."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import saguaro as maya  # noqa: E402


class Sim(unittest.TestCase):
    def test_ram(self):
        with patch.object(maya, "_mem_gb_real", return_value=(96.0, 80.0)), patch.dict(os.environ, {"SAGUARO_SIM_RAM_GB": "32"}):
            self.assertEqual(maya.mem_gb(), (32.0, 16.0))
        with patch.object(maya, "_mem_gb_real", return_value=(96.0, 94.0)), patch.dict(os.environ, {"SAGUARO_SIM_RAM_GB": "1"}):
            self.assertEqual(maya.mem_gb(), (1.0, 0.0))
        with patch.object(maya, "_mem_gb_real", return_value=(96.0, 80.0)), patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SAGUARO_SIM_RAM_GB", None)
            self.assertEqual(maya.mem_gb(), (96.0, 80.0))

    def test_vram(self):
        with patch.dict(os.environ, {"SAGUARO_SIM_VRAM_GB": "8"}):
            g = maya._cap_vram([{"vram_gb": 16.0}, {"vram_gb": 6.0}, {"vram_gb": 0}])
        self.assertEqual([x["vram_gb"] for x in g], [8, 6.0, 0])


if __name__ == "__main__":
    unittest.main()
