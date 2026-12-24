"""tools/test_machine_profile_load.py - P11 item 4: the machine tuning profile's load half (the reader in
tools/calibrate_driver/profile.py), CPU only, no card, no engine: the schema round trip, a stale profile ignored
with one line (S-16: tuning ABI / driver major; the build stamp alone does not stale it), the precedence
compiled < profile < override, the one device-key rule shared by the writer and the reader, and the round trip
where the calibrate driver writes the file and the load finds it.

    python -m unittest tools.test_machine_profile_load
"""
from __future__ import annotations

import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
from calibrate_driver import profile as PF  # noqa: E402
import calibrate_driver as CDV  # noqa: E402
import calibrate_driver.strata as DM_STRATA  # noqa: E402

KEY = "nv:10de:1eb8x4"
ABI = "abi-test"
MAJOR = 580
DATE = "2026-12-18"


def device(**kw):
    d = {"key": KEY, "name": "Tesla T4", "driver_major": MAJOR, "host_cpu": "Test CPU"}
    d.update(kw)
    return d


def made(**kw):
    m = {"tool": "saguaro calibrate test", "date": DATE, "build_stamp": "stamp-a", "tuning_abi": ABI}
    m.update(kw)
    return m


def row(values, quant="m", gain=0.081):
    return {"family": "qfn", "quant": quant, "values": values,
            "evidence": {"solo": 30.0, "gain": gain, "date": DATE, "build_stamp": "stamp-a", "driver_major": MAJOR}}


class Load(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.addCleanup(self._d.cleanup)
        self.d = Path(self._d.name)
        self.said = []
        self.cfg = {"model_name": "m", "device": {"key": KEY}}

    def write(self, rows, device_=None, made_=None):
        return PF.write_profile(self.d, device_ or device(), made_ or made(), rows, say=self.said.append)

    def load(self, args=("--pack", "p"), cfg=None, environ=None, abi=ABI, major=MAJOR, **kw):
        self.said = []
        return PF.tuning_args("qfn", cfg or self.cfg, list(args), directory=self.d, environ=environ or {},
                              probe=False, tuning_abi=abi, driver_major_cur=major, say=self.said.append, **kw)

    # -- schema round trip
    def test_schema_round_trip(self):
        rows = [row({"pcie_frac": 0.2, "spec_min_p": 0.7, "cpu_workers": 12, "prefill_pipe": 1536})]
        path = self.write(rows)
        self.assertEqual(path, self.d / "nv_10de_1eb8x4.toml")
        data = PF.load_profile(path)
        self.assertEqual(data["schema"], 1)
        self.assertEqual(data["device"], device())
        self.assertEqual(data["made_by"], made())
        self.assertEqual(data["row"], rows)
        self.assertEqual(PF.render(device(), made(), rows), path.read_text(encoding="utf-8"))
        ok, kept, lines = PF.validate_profile(data, tuning_abi=ABI, driver_major_cur=MAJOR)
        self.assertEqual((ok, kept, lines), (True, rows, []))

    # -- stale: one line, nothing applied
    def test_a_stale_tuning_abi_is_ignored_with_one_line(self):
        self.write([row({"pcie_frac": 0.2})], made_=made(tuning_abi="abi-old"))
        self.assertEqual(self.load(), ["--pack", "p"])
        self.assertEqual(len(self.said), 1, self.said)
        self.assertIn("tuning ABI 'abi-old'", self.said[0])

    def test_another_driver_major_is_ignored_with_one_line(self):
        self.write([row({"pcie_frac": 0.2})])
        self.assertEqual(self.load(major=590), ["--pack", "p"])
        self.assertEqual(len(self.said), 1, self.said)
        self.assertIn("driver major 580", self.said[0])

    def test_the_build_stamp_alone_does_not_stale_it(self):
        # (S-16: the build stamp is recorded for bug reports; the tuning ABI decides)
        self.write([row({"pcie_frac": 0.2})], made_=made(build_stamp="another-build"))
        self.assertEqual(self.load(), ["--pack", "p", "--pcie-frac", "0.2"])

    def test_a_lossy_row_is_rejected_and_the_rest_applies(self):
        self.write([row({"pcie_frac": 0.2})])
        path = PF.profile_path(self.d, KEY)
        path.write_text(path.read_text() + '\n[[row]]\nfamily = "qfn"\nquant = "other"\nvalues = { turbo = 1 }\n'
                        'evidence = { date = "x" }\n', encoding="utf-8")
        out = self.load()
        self.assertEqual(out, ["--pack", "p", "--pcie-frac", "0.2"])
        self.assertTrue(any("turbo" in x and "rejected" in x for x in self.said), self.said)

    # -- precedence: compiled < profile < override
    def test_resolve_order(self):
        compiled = PF.compiled_row("qfn")
        self.assertEqual(compiled, {"pcie_frac": None, "spec_min_p": 0.5, "cpu_workers": None, "prefill_pipe": None})
        values, sources = PF.resolve(compiled, {"spec_min_p": 0.7, "pcie_frac": 0.2}, {"pcie_frac": 0.35})
        self.assertEqual(values["pcie_frac"], 0.35)
        self.assertEqual(sources["pcie_frac"], "override")
        self.assertEqual((values["spec_min_p"], sources["spec_min_p"]), (0.7, "profile"))
        self.assertEqual((values["cpu_workers"], sources["cpu_workers"]), (None, "compiled"))

    def test_the_profile_wins_over_the_compiled_row_and_says_so(self):
        self.write([row({"spec_min_p": 0.7, "prefill_pipe": 1536})])
        self.assertEqual(self.load(), ["--pack", "p", "--spec-min-p", "0.7", "--prefill-pipe", "1536"])
        self.assertIn("[saguaro] tuning: spec_min_p=0.7 (compiled 0.5; profile 2026-12-18, +8.1 %)", self.said)
        self.assertIn("[saguaro] tuning: prefill_pipe=1536 (compiled the engine's own; profile 2026-12-18, +8.1 %)",
                      self.said)

    def test_the_config_and_the_env_win_over_the_profile(self):
        self.write([row({"pcie_frac": 0.2, "prefill_pipe": 1536})])
        out = self.load(args=("--pack", "p", "--pcie-frac", "0.35"), environ={"SAGUARO_PREFILL_PIPE": "500"})
        self.assertEqual(out, ["--pack", "p", "--pcie-frac", "0.35"])
        self.assertIn("[saguaro] tuning: pcie_frac=0.35 (config; profile 2026-12-18 not applied)", self.said)
        self.assertIn("[saguaro] tuning: prefill_pipe=500 (env; profile 2026-12-18 not applied)", self.said)

    def test_the_config_env_counts_as_the_env(self):
        self.write([row({"prefill_pipe": 1536})])
        out = self.load(cfg={**self.cfg, "env": {"SAGUARO_PREFILL_PIPE": 300}})
        self.assertEqual(out, ["--pack", "p"])
        self.assertIn("prefill_pipe=300 (env;", self.said[0])

    # -- off switches, no file, another quant
    def test_no_file_is_silent(self):
        self.assertEqual(self.load(), ["--pack", "p"])
        self.assertEqual(self.said, [])

    def test_ignore_machine_profile(self):
        self.write([row({"pcie_frac": 0.2})])
        for cfg in ({**self.cfg, "settings": {"ignore_machine_profile": True}},
                    {**self.cfg, "ignore_machine_profile": True}):
            self.assertEqual(self.load(cfg=cfg), ["--pack", "p"])
            self.assertEqual(len(self.said), 1)
            self.assertIn("ignore_machine_profile", self.said[0])

    def test_repeatable_is_left_alone(self):
        self.write([row({"pcie_frac": 0.2})])
        self.assertEqual(self.load(repeatable=True), ["--pack", "p"])
        self.assertEqual(self.said, [])

    def test_another_quant_or_family_is_not_applied(self):
        self.write([row({"pcie_frac": 0.2}, quant="UD-Q4_K_XL")])
        self.assertEqual(self.load(), ["--pack", "p"])
        self.assertEqual(PF.tuning_args("glm", self.cfg, ["a"], directory=self.d, probe=False, say=self.said.append),
                         ["a"])

    # -- the one device-key rule
    def test_card_set_key(self):
        self.assertEqual(PF.card_set_key([("0x10de", "0x1eb8")]), "nv:10de:1eb8")
        self.assertEqual(PF.card_set_key([("0x10de", "0x1eb8")] * 4), "nv:10de:1eb8x4")
        self.assertEqual(PF.card_set_key([("0x10de", "0x1eb8"), ("0x10de", "0x1b38"), ("0x10de", "0x1eb8")]),
                         "nv:10de:1b38+10de:1eb8x2")
        self.assertEqual(PF.card_set_key([], "m"), "unknown:m")

    def test_machine_key_config_block_then_probe(self):
        self.assertEqual(PF.machine_key({"device": {"key": "nv:10de:1eb8:sm_75"}}, probe=False), "nv:10de:1eb8:sm_75")
        with patch.object(PF, "drm_nvidia_cards", lambda *a, **k: [("0x10de", "0x1eb8")] * 2):
            self.assertEqual(PF.machine_key({"model_name": "m"}), "nv:10de:1eb8x2")
            self.assertEqual(PF.device_block({"model_name": "m"}, driver_major_=MAJOR, host_cpu_="c",
                                             say=lambda s: None)["key"], "nv:10de:1eb8x2")


class DriverWritesLoaderFinds(unittest.TestCase):
    """The round trip the int-14f left-out note asks for: HEAD's driver (run_family, the strata family on a
    recorded result) writes the profile, and the load's reader - with no key handed to either side - finds it."""

    RESULT = {"settings": {"--pcie-frac": "0.20", "--spec-min-p": "0.70", "--pool-workers": "12"},
              "report": {"tok_s": 31.0, "default": {"pcie_frac": None, "spec_min_p": 0.5},
                         "confirm": {"0.2/0.7": [31.0, 31.2], "None/0.5": [29.0, 29.4]}}}

    def test_round_trip(self):
        cfg = {"model_name": "Qwen3.8-Flash-Next-UD-Q4_K_XL", "args": ["--pack", "p"]}
        cards = lambda *a, **k: [("0x10de", "0x1eb8")] * 4
        with tempfile.TemporaryDirectory() as d, patch.object(PF, "drm_nvidia_cards", cards), \
                patch.object(DM_STRATA, "run", lambda c, say=print, start_engine=None, config_path=None: self.RESULT):
            notes = []
            CDV.run_family("strata", cfg, say=lambda *a, **k: None, profile_dir=d, driver_major=MAJOR,
                           date=DATE, note=notes.append)
            path = PF.profile_path(Path(d), "nv:10de:1eb8x4")
            self.assertTrue(path.is_file(), (notes, list(Path(d).iterdir())))
            self.assertFalse(any("the load looks up" in x for x in notes), notes)
            data = tomllib.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["made_by"]["tuning_abi"], PF.current_tuning_abi())
            said = []
            out = PF.tuning_args("qfn", cfg, cfg["args"], directory=d, environ={}, driver_major_cur=MAJOR,
                                 say=said.append)
        self.assertEqual(out, ["--pack", "p", "--pcie-frac", "0.2", "--spec-min-p", "0.7", "--pool-workers", "12"])
        self.assertEqual(len(said), 3, said)
        self.assertTrue(all(x.startswith("[saguaro] tuning: ") and "profile 2026-12-18" in x for x in said), said)

    def test_a_device_flag_the_config_does_not_name_is_said(self):
        with tempfile.TemporaryDirectory() as d, \
                patch.object(PF, "drm_nvidia_cards", lambda *a, **k: [("0x10de", "0x1eb8")]), \
                patch.object(DM_STRATA, "run", lambda c, say=print, start_engine=None, config_path=None: self.RESULT):
            notes = []
            CDV.run_family("strata", {"model_name": "m"}, say=lambda *a, **k: None, profile_dir=d,
                           device="nv:custom", driver_major=MAJOR, date=DATE, note=notes.append)
        self.assertTrue(any("the load looks up nv:10de:1eb8" in x for x in notes), notes)


if __name__ == "__main__":
    unittest.main()
