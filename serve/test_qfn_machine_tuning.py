"""P11 item 4: the machine tuning profile at the QFN engine's load (serve/qfn_engine.py's engine_args ->
machine_tuning_args -> tools/calibrate_driver/profile.py's tuning_args), CPU only, no card, no engine binary:
the profile's values reach the engine's args with their source lines, the config's args and env win over it, a
stale profile (tuning ABI) is ignored with one line, ignore_machine_profile / --repeatable leave the args alone.
The profile folder, the card probe and the driver probe are patched on calibrate_driver.profile.

    python -m unittest serve.test_qfn_machine_tuning
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from serve.qfn_engine import engine_args, machine_tuning_args  # noqa: E402
from calibrate_driver import profile as PF  # noqa: E402

KEY = "nv:10de:1eb8x4"
MAJOR = 580


def _profile(directory, values, quant="m", abi=None):
    rows, _ = PF.rows_for("strata", {"model_name": quant}, {"settings": values, "report": {"tok_s": 78.0}},
                          date="2026-12-17", driver_major=MAJOR)
    dev = {"key": KEY, "name": "Tesla T4", "driver_major": MAJOR, "host_cpu": "c"}
    PF.write_profile(directory, dev, PF.made_by(date="2026-12-17", tuning_abi=abi), rows, say=lambda s: None)


class MachineTuningAtLoad(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)
        self.cfg = {"args": ["--pack", "p"], "model_name": "m"}
        for p in (mock.patch.object(PF, "profile_dir", lambda: self.d),
                  mock.patch.object(PF, "drm_nvidia_cards", lambda *a, **k: [("0x10de", "0x1eb8")] * 4),
                  mock.patch.object(PF, "driver_major", lambda *a, **k: MAJOR),
                  mock.patch.dict("os.environ", {}, clear=False)):
            p.start()
            self.addCleanup(p.stop)
        import os
        os.environ.pop("SAGUARO_PREFILL_PIPE", None)
        os.environ.pop("SAGUARO_REPEATABLE", None)

    def run_args(self, cfg=None, args=None):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out = engine_args({**(cfg or self.cfg), "args": list(args if args is not None else self.cfg["args"])})
        return out, buf.getvalue()

    def test_no_profile_file_leaves_the_args_and_the_log_alone(self):
        out, said = self.run_args()
        self.assertEqual(out, ["--pack", "p", "--batch", "1"])
        self.assertEqual(said, "")

    def test_the_profile_values_reach_the_engine_args_with_their_source(self):
        _profile(self.d, {"--pcie-frac": "0.20", "--spec-min-p": "0.70", "--pool-workers": "3",
                          "--prefill-pipe": "1536"})
        out, said = self.run_args()
        self.assertEqual(out, ["--pack", "p", "--batch", "1", "--pcie-frac", "0.2", "--spec-min-p", "0.7",
                               "--pool-workers", "3", "--prefill-pipe", "1536"])
        self.assertIn("[saguaro] tuning: pcie_frac=0.2 (compiled the engine's own; profile 2026-12-17)", said)
        self.assertIn("[saguaro] tuning: spec_min_p=0.7 (compiled 0.5; profile 2026-12-17)", said)
        self.assertIn("[saguaro] tuning: cpu_workers=3 (compiled the engine's own; profile 2026-12-17)", said)
        self.assertIn("[saguaro] tuning: prefill_pipe=1536 (compiled the engine's own; profile 2026-12-17)", said)

    def test_a_value_the_config_names_is_left_to_the_config(self):
        _profile(self.d, {"--pcie-frac": "0.20", "--spec-min-p": "0.70"})
        out, said = self.run_args(args=["--pack", "p", "--pcie-frac", "0.35"])
        self.assertEqual(out, ["--pack", "p", "--pcie-frac", "0.35", "--batch", "1", "--spec-min-p", "0.7"])
        self.assertIn("pcie_frac=0.35 (config; profile 2026-12-17 not applied)", said)

    def test_a_value_the_environment_names_is_left_to_the_environment(self):
        _profile(self.d, {"--prefill-pipe": "1536"})
        out, said = self.run_args(cfg={**self.cfg, "env": {"SAGUARO_PREFILL_PIPE": "500"}})
        self.assertEqual(out, ["--pack", "p", "--batch", "1"])
        self.assertIn("prefill_pipe=500 (env; profile 2026-12-17 not applied)", said)

    def test_a_stale_profile_is_ignored_with_one_log_line(self):
        _profile(self.d, {"--pcie-frac": "0.20"}, abi="abi-old")
        out, said = self.run_args()
        self.assertEqual(out, ["--pack", "p", "--batch", "1"])
        lines = [x for x in said.splitlines() if x.strip()]
        self.assertEqual(len(lines), 1, lines)
        self.assertIn("tuning ABI 'abi-old'", lines[0])

    def test_the_ignore_switch_runs_the_compiled_row(self):
        _profile(self.d, {"--pcie-frac": "0.20"})
        for cfg in ({**self.cfg, "ignore_machine_profile": True},
                    {**self.cfg, "settings": {"ignore_machine_profile": True}}):
            out, said = self.run_args(cfg=cfg)
            self.assertNotIn("--pcie-frac", out)
            self.assertIn("ignore_machine_profile", said)

    def test_repeatable_mode_is_left_alone(self):
        _profile(self.d, {"--pcie-frac": "0.20"})
        out, said = self.run_args(cfg={**self.cfg, "repeatable": True})
        self.assertIn("--repeatable", out)
        self.assertNotIn("--pcie-frac", out)
        self.assertNotIn("[saguaro] tuning", said)

    def test_another_quant_s_row_is_not_this_config_s(self):
        _profile(self.d, {"--pcie-frac": "0.20"}, quant="UD-Q4_K_XL")
        out, said = self.run_args()
        self.assertEqual(out, ["--pack", "p", "--batch", "1"])
        self.assertEqual(said, "")

    def test_machine_tuning_args_is_the_load_s_entry_point(self):
        _profile(self.d, {"--pcie-frac": "0.20"})
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out = machine_tuning_args(self.cfg, ["--pack", "p"])
        self.assertEqual(out[-2:], ["--pcie-frac", "0.2"])
        self.assertIn("[saguaro] tuning: pcie_frac=0.2", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
