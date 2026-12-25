"""tools/test_migrate_renamed_env.py - the renamed env switches' migration (D-063, GitHub #34): the 1.3.11's
18 and the 1.3.12/1.3.13's 6 env switches 1.4 turned into settings keys move into a config's "settings"
block at --update, the env entries go, and one line per key reports it; an env name 1.4 deleted with no
setting is dropped and reported; a value already set in the settings block wins.

What the module pins, CPU only:

  * the rename table is DERIVED from config/settings.toml (the plan's rule - never a hand-copied list):
    exactly the 24 converted names (the 18 of docs/UPGRADING-1.4.md's "Gone" table and the 6 of its "Moved,
    still accepted" table), each the name the schema's convention builds ("SAGUARO_" + the key's upper form),
    each dead in serve/env_switches.py (a name the engines still read is no rename and stays out);
  * the deleted-name set: serve/server.py's DELETED_ENV_NAMES, read from the source (no import - the server
    module pulls the chat stack), every name dead and none of them a renamed one;
  * the plan's test: a 1.3.13 P40 config carrying SAGUARO_SPEC_PIPE=1, SAGUARO_P40_EXPERT=1,
    SAGUARO_SM61_DENSE_MMQ=1 and one dead name migrates to the expected settings block and the expected
    fates, the input config untouched, a second run has nothing to do;
  * the conversion per the schema's type ("1"/"0" -> true/false, an integer an int, a decimal a float, a
    choice string's 1.3 forms), the range and the choices checked (an out-of-range or unparseable value
    STAYS in env - the schema's load would refuse an invalid one), the settings block already setting the
    key winning, and a non-table settings block keeping the key;
  * the two shapes the plan's config never carries (REVIEW-RESULT.md's F1/F2): a deleted name listed BEFORE
    a renamed one on a config with no settings block (the drop used to make the rewrite without the block
    the move then crashed on - KeyError 'settings'), and a move after an already / a drop on a config WITH
    a settings block (used to write through a shallow copy into the INPUT config's block) - both now
    migrate, and the input config is untouched on every order;
  * the CLI: the dry run prints and writes nothing, --write rewrites keeping the .bak and verifying,
    idempotent; an unreadable config is reported.

    python3 -m unittest tools.test_migrate_renamed_env -v
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import migrate_renamed_env as MR  # noqa: E402
from serve.env_switches import SWITCHES  # noqa: E402

SCRATCH = ROOT / "scratch" / "test_migrate_renamed_env"

# the 24 converted names, pinned: the 18 of docs/UPGRADING-1.4.md's "Gone: 1.3.11's environment switches"
# table and the 6 of its "Moved: 1.3.12/1.3.13's environment switches" table.  The module DERIVES them
# from config/settings.toml (this pin is the drift guard, not the source - the same pattern the
# env-switch table's and the resolved-settings pins carry).
CONVERTED = {
    "SAGUARO_SPEC_PIPE": "spec_pipe",
    "SAGUARO_SPEC_PIPE_ROWS": "spec_pipe_rows",
    "SAGUARO_SPEC_PIPE_ROWS_LO": "spec_pipe_rows_lo",
    "SAGUARO_SPEC_PIPE_GATE": "spec_pipe_gate",
    "SAGUARO_SPEC_PIPE_GATE_LO": "spec_pipe_gate_lo",
    "SAGUARO_SPEC_PIPE_ADAPT": "spec_pipe_adapt",
    "SAGUARO_SPEC_PIPE_COPY": "spec_pipe_copy",
    "SAGUARO_SPEC_PIPE_COPY_ROWS": "spec_pipe_copy_rows",
    "SAGUARO_SPEC_PIPE_CHAIN": "spec_pipe_chain",
    "SAGUARO_HC_P40": "hc_p40",
    "SAGUARO_QKV_PACKED": "qkv_packed",
    "SAGUARO_P40_SHGATE": "p40_shgate",
    "SAGUARO_ATTN_P40": "attn_p40",
    "SAGUARO_P40_EXPERT": "p40_expert",
    "SAGUARO_ROUTER_P40": "router_p40",
    "SAGUARO_ROUTER_P40_DRY": "router_p40_dry",
    "SAGUARO_SCORES_P40": "scores_p40",
    "SAGUARO_TOPK_P40": "topk_p40",
    "SAGUARO_DIRTY_CAP_MB": "dirty_cap_mb",
    "SAGUARO_QSA_BESIDE": "qsa_beside",
    "SAGUARO_GDN_P40": "gdn_p40",
    "SAGUARO_PREFILL_MMQ_SKIP": "prefill_mmq_skip",
    "SAGUARO_SM61_DENSE_MMQ": "sm61_dense_mmq",
    "SAGUARO_SM61_DENSE_MMQ_SKIP": "sm61_dense_mmq_skip",
}


def run_main(argv) -> tuple:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = MR.main(argv)
    return rc, out.getvalue() + err.getvalue()


class TheRenameTable(unittest.TestCase):
    def setUp(self):
        self.table = MR.rename_table()

    def test_it_is_exactly_the_24_converted_names(self):
        self.assertEqual(self.table, CONVERTED)

    def test_every_name_follows_the_schema_convention(self):
        for name, key in self.table.items():
            self.assertEqual(name, "SAGUARO_" + key.upper(), name)

    def test_every_name_is_dead_in_the_engine_switch_table(self):
        for name in self.table:
            self.assertNotIn(name, SWITCHES, f"{name}: the engines still read it - no rename, it stays out")

    def test_the_pre_ban_allowlisted_names_are_not_in_it(self):
        # (the two pre-ban names that stayed env switches - docs/UPGRADING-1.4.md's note)
        for name in ("SAGUARO_NO_LARGEPAGES", "SAGUARO_DENSE_F32"):
            self.assertNotIn(name, self.table)


class TheDeletedNames(unittest.TestCase):
    def setUp(self):
        self.deleted = MR.deleted_names()

    def test_it_carries_the_14_and_none_renamed(self):
        self.assertEqual(len(self.deleted), 14)
        for name in self.deleted:
            self.assertTrue(name.startswith("SAGUARO_"), name)
            self.assertNotIn(name, MR.rename_table(), name)
            self.assertNotIn(name, SWITCHES, f"{name}: read nowhere, deleted in 1.4")
        self.assertIn("SAGUARO_ALLOWED_HOSTS", self.deleted)
        self.assertIn("SAGUARO_SM75_Q8G_ROWS", self.deleted)
        self.assertIn("SAGUARO_GLM_BESIDE_STREAM", self.deleted)   # (p7-glm-port-1: only "on" remains)


class ThePlanConfig(unittest.TestCase):
    """(the plan's test: a 1.3.13 P40 config - SAGUARO_SPEC_PIPE=1, SAGUARO_P40_EXPERT=1,
    SAGUARO_SM61_DENSE_MMQ=1, one dead name - to the expected settings block and fates.)"""

    def setUp(self):
        self.cfg = {"exe": "build/saguaro-qwen4", "gpu": [0, 1], "model_name": "qwen4",
                    "args": ["--model", "qwen4.gguf"],
                    "env": {"SAGUARO_SPEC_PIPE": "1", "SAGUARO_P40_EXPERT": "1",
                            "SAGUARO_SM61_DENSE_MMQ": "1", "SAGUARO_ALLOWED_HOSTS": "10.0.0.0/8"}}
        self.original = copy.deepcopy(self.cfg)

    def test_the_moves_and_the_drop(self):
        new, changes = MR.migrate(self.cfg)
        self.assertEqual(new["settings"], {"spec_pipe": True, "p40_expert": True, "sm61_dense_mmq": True})
        self.assertEqual(new["env"], {})
        self.assertEqual([(c.action, c.key) for c in changes],
                         [("move", "SAGUARO_SPEC_PIPE"), ("move", "SAGUARO_P40_EXPERT"),
                          ("move", "SAGUARO_SM61_DENSE_MMQ"), ("drop", "SAGUARO_ALLOWED_HOSTS")])
        self.assertEqual([(c.target, c.detail) for c in changes if c.action == "move"],
                         [("spec_pipe", "true"), ("p40_expert", "true"), ("sm61_dense_mmq", "true")])
        self.assertTrue(MR.changed(changes))

    def test_the_input_config_is_untouched(self):
        MR.migrate(self.cfg)
        self.assertEqual(self.cfg, self.original)

    def test_a_second_run_has_nothing_to_do(self):
        new, _ = MR.migrate(self.cfg)
        again, changes = MR.migrate(new)
        self.assertEqual(again, new)
        self.assertFalse(MR.changed(changes))
        self.assertEqual([c for c in changes if c.action != "keep"], [])

    def test_the_settings_block_the_config_already_carries_is_kept_beside(self):
        self.cfg["settings"] = {"spec_pipe_rows": 6}
        new, _ = MR.migrate(self.cfg)
        self.assertEqual(new["settings"], {"spec_pipe_rows": 6, "spec_pipe": True,
                                           "p40_expert": True, "sm61_dense_mmq": True})


class TheDeletedFirstAndTheAliasedSettings(unittest.TestCase):
    """(REVIEW-RESULT.md's F1/F2 - the two shapes the plan's config never carries.  F1: a deleted name
    listed BEFORE a renamed one on a config with no settings block - the drop makes the rewrite first,
    without the block the move then wrote into, and migrate() used to die with KeyError 'settings' (both
    the module and the CLI --write, and so --update on exactly the legacy configs #34 is about).  F2: a
    move after an already / a drop on a config WITH a settings block - the rewrite was a shallow copy, so
    the move wrote through the alias into the INPUT config's block.  Both now migrate, on every order, and
    the input config is untouched on every one.)"""

    def test_a_deleted_name_before_a_renamed_one_on_a_config_with_no_settings_block(self):
        cfg = {"exe": "build/saguaro-qwen4",
               "env": {"SAGUARO_ALLOWED_HOSTS": "10.0.0.0/8", "SAGUARO_SPEC_PIPE": "1"}}
        original = copy.deepcopy(cfg)
        new, changes = MR.migrate(cfg)
        self.assertEqual([(c.action, c.key) for c in changes],
                         [("drop", "SAGUARO_ALLOWED_HOSTS"), ("move", "SAGUARO_SPEC_PIPE")])
        self.assertEqual(new["settings"], {"spec_pipe": True})    # (the move lands: the block the drop
        self.assertEqual(new["env"], {})                          #  made the rewrite without)
        self.assertEqual(cfg, original)                           # (the input untouched)
        again, changes2 = MR.migrate(new)
        self.assertEqual(again, new)
        self.assertFalse(MR.changed(changes2))                    # (and idempotent)

    def test_a_move_after_an_already_or_a_drop_never_touches_the_inputs_settings(self):
        for lead, settings, expect in (
                ({"SAGUARO_SPEC_PIPE": "1"}, {"spec_pipe": False},                # (already first)
                 {"spec_pipe": False, "p40_expert": True}),
                ({"SAGUARO_ALLOWED_HOSTS": "10.0.0.0/8"}, {"spec_pipe_rows": 4},  # (drop first)
                 {"spec_pipe_rows": 4, "p40_expert": True})):
            with self.subTest(lead=sorted(lead)):
                cfg = {"exe": "x", "settings": dict(settings),
                       "env": {**lead, "SAGUARO_P40_EXPERT": "1"}}
                original = copy.deepcopy(cfg)
                new, changes = MR.migrate(cfg)
                self.assertEqual([c.action for c in changes],
                                 ["already", "move"] if "SAGUARO_SPEC_PIPE" in lead else ["drop", "move"])
                self.assertEqual(new["settings"], expect)
                self.assertEqual(cfg, original)                       # (the INPUT's block: not one key gained)
                self.assertIsNot(new["settings"], cfg["settings"])    # (the rewrite carries its own copy)


class TheConversion(unittest.TestCase):
    def _migrate_one(self, name, value, settings=None):
        cfg = {"env": {name: value}}
        if settings is not None:
            cfg["settings"] = settings
        new, changes = MR.migrate(cfg)
        self.assertEqual(len(changes), 1, changes)
        return new, changes[0]

    def test_the_bools(self):
        self.assertEqual(self._migrate_one("SAGUARO_SPEC_PIPE", "1")[1].detail, "true")
        self.assertEqual(self._migrate_one("SAGUARO_SPEC_PIPE", "0")[1].detail, "false")
        self.assertEqual(self._migrate_one("SAGUARO_SPEC_PIPE", "true")[1].detail, "true")
        self.assertEqual(self._migrate_one("SAGUARO_SPEC_PIPE", "false")[1].detail, "false")

    def test_an_unparseable_bool_stays_in_env(self):
        new, ch = self._migrate_one("SAGUARO_SPEC_PIPE", "maybe")
        self.assertEqual((ch.action, new["env"]), ("keep", {"SAGUARO_SPEC_PIPE": "maybe"}))
        self.assertNotIn("settings", new)

    def test_the_integers_and_the_floats(self):
        self.assertEqual(self._migrate_one("SAGUARO_SPEC_PIPE_ROWS", "8")[1].detail, "8")
        self.assertEqual(self._migrate_one("SAGUARO_SPEC_PIPE_GATE", "0.8")[1].detail, "0.8")
        self.assertEqual(self._migrate_one("SAGUARO_ROUTER_P40", "8")[1].detail, "8")

    def test_an_out_of_range_or_unparseable_number_stays_in_env(self):
        new, ch = self._migrate_one("SAGUARO_SPEC_PIPE_ROWS", "99")     # (the schema's max is 8)
        self.assertEqual((ch.action, new["env"]), ("keep", {"SAGUARO_SPEC_PIPE_ROWS": "99"}))
        new, ch = self._migrate_one("SAGUARO_SPEC_PIPE_ROWS", "eight")
        self.assertEqual((ch.action, new["env"]), ("keep", {"SAGUARO_SPEC_PIPE_ROWS": "eight"}))

    def test_the_choice_strings_take_the_1_3_forms(self):
        self.assertEqual(self._migrate_one("SAGUARO_HC_P40", "1")[1].detail, "on")
        self.assertEqual(self._migrate_one("SAGUARO_HC_P40", "0")[1].detail, "auto")
        self.assertEqual(self._migrate_one("SAGUARO_HC_P40", "off")[1].detail, "off")
        self.assertEqual(self._migrate_one("SAGUARO_QKV_PACKED", "on")[1].detail, "on")
        new, ch = self._migrate_one("SAGUARO_HC_P40", "perhaps")
        self.assertEqual((ch.action, new["env"]), ("keep", {"SAGUARO_HC_P40": "perhaps"}))

    def test_the_free_strings_stand_as_they_are(self):
        new, ch = self._migrate_one("SAGUARO_PREFILL_MMQ_SKIP", "q4_k,q6_k")
        self.assertEqual((ch.action, ch.detail, new["settings"]["prefill_mmq_skip"]),
                         ("move", "q4_k,q6_k", "q4_k,q6_k"))

    def test_a_value_the_settings_block_already_sets_loses_and_says_so(self):
        new, ch = self._migrate_one("SAGUARO_SPEC_PIPE", "1", settings={"spec_pipe": False})
        self.assertEqual((ch.action, ch.target, ch.detail), ("already", "spec_pipe", "false"))
        self.assertEqual(new["settings"], {"spec_pipe": False})          # (the settings value wins)
        self.assertEqual(new["env"], {})

    def test_a_non_table_settings_block_keeps_the_key(self):
        new, ch = self._migrate_one("SAGUARO_SPEC_PIPE", "1", settings=5)
        self.assertEqual((ch.action, new["env"]), ("keep", {"SAGUARO_SPEC_PIPE": "1"}))
        self.assertFalse(MR.changed([ch]))

    def test_a_key_of_neither_kind_carries_no_change(self):
        new, changes = MR.migrate({"env": {"SAGUARO_NO_SUCH_SWITCH": "7", "CUDA_VISIBLE_DEVICES": "0"}})
        self.assertEqual((new, changes, MR.changed(changes)),
                 ({"env": {"SAGUARO_NO_SUCH_SWITCH": "7", "CUDA_VISIBLE_DEVICES": "0"}}, [], False))

    def test_a_config_without_an_env_block_has_nothing_to_do(self):
        cfg = {"exe": "x"}
        new, changes = MR.migrate(cfg)
        self.assertEqual((new, changes), (cfg, []))


class TheCli(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=SCRATCH)
        self.cfg_path = Path(self.tmp.name) / "saguaro-qwen4.json"
        self.cfg_path.write_text(json.dumps({"exe": "x", "env": {"SAGUARO_SPEC_PIPE": "1",
                                                                 "SAGUARO_ALLOWED_HOSTS": "10.0.0.0/8"}}, indent=1),
                                 encoding="utf-8")
        self.original = self.cfg_path.read_text(encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_dry_run_prints_and_writes_nothing(self):
        rc, out = run_main([str(self.cfg_path)])
        self.assertEqual(rc, 0)
        self.assertIn("move SAGUARO_SPEC_PIPE=1: settings.spec_pipe = true", out)
        self.assertIn("drop SAGUARO_ALLOWED_HOSTS=10.0.0.0/8", out)
        self.assertIn("2 key(s): 1 moved, 0 already set, 1 dropped, 0 kept", out)
        self.assertEqual(self.cfg_path.read_text(encoding="utf-8"), self.original)

    def test_write_rewrites_keeps_a_bak_and_is_idempotent(self):
        rc, out = run_main(["--write", str(self.cfg_path)])
        self.assertEqual((rc, out.count("written")), (0, 1))
        new = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(new["settings"], {"spec_pipe": True})
        self.assertEqual(new["env"], {})
        baks = sorted(Path(self.tmp.name).glob("saguaro-qwen4.json.bak-*-pre-renamed-env"))
        self.assertEqual(len(baks), 1, baks)
        self.assertEqual(baks[0].read_text(encoding="utf-8"), self.original)
        rc, out = run_main(["--write", str(self.cfg_path)])               # (and again: nothing to do)
        self.assertEqual((rc, out.count("nothing to do")), (0, 1))
        self.assertEqual(len(sorted(Path(self.tmp.name).glob("saguaro-qwen4.json.bak-*"))), 1)

    def test_an_unreadable_config_is_reported(self):
        rc, out = run_main([str(Path(self.tmp.name) / "nope.json")])
        self.assertEqual(rc, 2)
        self.assertIn("cannot read", out)


if __name__ == "__main__":
    unittest.main()