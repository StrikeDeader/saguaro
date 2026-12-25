"""tools/test_migrate_live_config.py - the live-config migration's pins (1.4 P6 item 10;
ref/PLAN-migration.md P6: "Live configs migrated by the stock update; no overrides in production
configs"; ARCH 4's layer 4).

  * the tuning table's loader: every name of every tuning/*.toml [[row]] value, one default each (today's
    42 names of qfn.toml plus GL0.9's 9 kernel-tuning names of glimmer.toml - glimmer's 3 rows are
    card-conditional (`when`) with names of their own, ds4's 3 are empty, and the other five families
    carry no rows), no ambiguous name; the off switches are NOT row values (a config
    carrying SAGUARO_SM75_STACK is unknown to the table);
  * the value comparison: a config's string against the TOML int/float, word for word or as numbers;
  * the rules, one test per fate, over a synthetic defaults dict: a tuning-equal switch drops (the env key
    goes, the rest of the config is untouched), a tuning override stays and is reported, an ambiguous name
    stays, an unknown switch stays and is reported, a SETTINGS_HOME entry moves (the value coerced to its
    JSON shape, the settings block made, the env key out, the original config never touched - migrate is
    pure), a move into a non-table stays and is reported;
  * the Turbo note: kept and reported untouched (item 8's registry is in this tree and writes
    settings.turbo {available, level} with its own migration beside this one - the declaration passes
    through this migration untouched, KNOWN_SETTINGS is the record of the 1.4 key), and a
    keep-only migration does not change the config (changed() False);
  * the real table over the real live config (ref/saguaro-qwen4-35b-a3b-ud-q4_k_xl.json, mangonel's):
    exactly one drop - SAGUARO_MMQ_DIRECT=1, the sm_75 row's own value - and 49 keeps;
  * the five checked-in fixtures (tests/fixtures/live_configs/, the plan's item 3: mangonel's Qwen4 1M
    x16 - the real config verbatim - mortar's HIP Qwen4, mortar's GLM with Turbo on, Paul's 2x512K, the
    Mac's Metal UD-Q4_K_XL): the migration over each input gives exactly the checked-in .migrated.json
    and the checked-in .report.txt, the migrated configs validate against the settings schema, and the
    fates per fixture are the ones its provenance (the folder's README.md) reasons to;
  * the CLI: the dry run prints the fates and the diff and writes nothing; --write rewrites, keeps
    <config>.bak-<date>-pre-live-config identical to the file before, verifies the rewrite, and a second
    run has nothing to do (idempotent).

CPU only, no engine, no GPU: python -m unittest tools.test_migrate_live_config -v
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import migrate_live_config as MC  # noqa: E402

SCRATCH = ROOT / "scratch" / "test_migrate_live_config"
REF_CONFIG = ROOT / "ref" / "saguaro-qwen4-35b-a3b-ud-q4_k_xl.json"


def run_main(argv) -> tuple:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = MC.main(argv)
    return rc, out.getvalue() + err.getvalue()


class TheTuningTable(unittest.TestCase):
    def setUp(self):
        self.defaults = MC.tuning_defaults()

    def test_every_row_value_is_a_name_with_one_default_today(self):
        # (today's state, pinned: qfn.toml's 42 names + glimmer.toml's 9 kernel-tuning names
        #  (GL0.9's tuning pass - PLAN-gl0-9-tuning.md), one value each across all eight family
        #  files - the ambiguity guard below is for the day a family file grows a second value
        #  for a name)
        self.assertEqual(len(self.defaults), 51)
        for name, default in self.defaults.items():
            self.assertIsNotNone(default.value, f"{name}: the rows disagree - ambiguous on purpose?")
            self.assertTrue(default.where, name)
        self.assertEqual(self.defaults["SAGUARO_MMQ_DIRECT"].value, "1")
        self.assertEqual(self.defaults["SAGUARO_TOPK_REG_MIN_BLOCKS"].value, "4096")
        self.assertIn("tuning/qfn.toml sm_75 row", self.defaults["SAGUARO_MMQ_DIRECT"].where[0])
        self.assertEqual(self.defaults["cpu_slice_share"].value, "0.1")
        self.assertIn("tuning/glimmer.toml x86_64 row", self.defaults["cpu_slice_share"].where[0])

    def test_the_six_empty_families_contribute_nothing(self):
        # (ds4/glm/hy4/ik2/ling/mm3's rows are empty as of today - qfn's and glimmer's names are
        #  each alone in their own file)
        for name in self.defaults:
            homes = {w.split()[0] for w in self.defaults[name].where}
            self.assertEqual(len(homes), 1, name)
            self.assertIn(next(iter(homes)), ("tuning/qfn.toml", "tuning/glimmer.toml"), name)

    def test_the_off_switches_are_not_row_values(self):
        # (a row's off_switch turns the table off; it is not a value the table gives - a config carrying
        #  one is unknown to the migration, kept and reported)
        import tomllib
        offs = set()
        for path in sorted((ROOT / "tuning").glob("*.toml")):
            for row in tomllib.loads(path.read_text(encoding="utf-8")).get("row") or []:
                if row.get("off_switch"):
                    offs.add(row["off_switch"])
        self.assertTrue(offs, "the tree carries no off switches?")
        for name in offs:
            self.assertNotIn(name, self.defaults, name)
        self.assertIn("SAGUARO_SM75_STACK", offs)

    def test_an_ambiguous_name_is_reported_not_dropped(self):
        # (the guard's own path: a synthetic table where two rows give one name different values)
        directory = SCRATCH / "ambiguous"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "fake.toml").write_text(
            'schema = 1\nfamily = "fake"\n[[row]]\narch = "a"\n[row.values]\nSAGUARO_FAKE = 1\n'
            '[[row]]\narch = "b"\n[row.values]\nSAGUARO_FAKE = 2\n', encoding="utf-8")
        defaults = MC.tuning_defaults(directory)
        self.assertIsNone(defaults["SAGUARO_FAKE"].value)
        cfg, changes = MC.migrate({"env": {"SAGUARO_FAKE": "1"}}, defaults, frozenset({"a", "b"}))
        self.assertIn("SAGUARO_FAKE", cfg["env"])              # (kept: the rows disagree)
        self.assertEqual([c.action for c in changes], ["keep"])
        self.assertIn("no single default on this config's cards - a, b", changes[0].reason)
        self.assertNotIn("env", {k: v for k, v in MC.migrate({"env": {"SAGUARO_FAKE": "1"}}, defaults,
                                                             frozenset({"a"}))[0].items() if v})   # (a alone: its 1)


class TheComparison(unittest.TestCase):
    def test_word_for_word_and_as_numbers(self):
        self.assertTrue(MC._same("1", 1))
        self.assertTrue(MC._same(" 1 ", "1"))
        self.assertTrue(MC._same("0.3", 0.3))
        self.assertTrue(MC._same("4096", 4096))
        self.assertFalse(MC._same("1", 2))
        self.assertFalse(MC._same("overlap", 1))
        self.assertFalse(MC._same("", 1))


class TheCoercion(unittest.TestCase):
    def test_the_scalars_and_the_strings(self):
        self.assertIs(MC._coerce("true"), True)
        self.assertIs(MC._coerce("False"), False)
        self.assertEqual(MC._coerce("6"), 6)
        self.assertIsInstance(MC._coerce("6"), int)
        self.assertEqual(MC._coerce("0.3"), 0.3)
        self.assertEqual(MC._coerce("overlap"), "overlap")


T4, P40 = frozenset({"sm_75"}), frozenset({"sm_61"})
SYNTH = {"SAGUARO_TUNE_ON": MC.TuningDefault("1", ["tuning/fake.toml sm_75 row"],
                                             (("sm_75", "1", "SAGUARO_FAKE_OFF", "tuning/fake.toml sm_75 row"),)),
         "SAGUARO_TUNE_N": MC.TuningDefault("2", ["tuning/fake.toml sm_75 row"],
                                            (("sm_75", "2", "", "tuning/fake.toml sm_75 row"),)),
         "SAGUARO_AMBIG": MC.TuningDefault(None, ["tuning/fake.toml a row", "tuning/fake.toml b row"])}


class TheRules(unittest.TestCase):
    def test_a_tuning_equal_switch_is_dropped(self):
        cfg = {"exe": "x", "args": ["--max-context", "64"], "env": {"SAGUARO_TUNE_ON": "1",
                                                                     "SAGUARO_OTHER": "1"}}
        new, changes = MC.migrate(cfg, SYNTH, T4)
        self.assertEqual([c.action for c in changes], ["drop", "keep"])
        self.assertEqual(changes[0].key, "SAGUARO_TUNE_ON")
        self.assertIn("the tuning table already gives it", changes[0].reason)
        self.assertIn("tuning/fake.toml sm_75 row: 1", changes[0].reason)
        self.assertEqual(new["env"], {"SAGUARO_OTHER": "1"})
        self.assertEqual(cfg["env"], {"SAGUARO_TUNE_ON": "1", "SAGUARO_OTHER": "1"})   # (pure: the input stands)
        self.assertTrue(MC.changed(changes))

    def test_a_tuning_override_is_kept_and_reported(self):
        cfg, changes = MC.migrate({"env": {"SAGUARO_TUNE_N": "3"}}, SYNTH, T4)
        self.assertEqual([c.action for c in changes], ["keep"])
        self.assertEqual(cfg["env"], {"SAGUARO_TUNE_N": "3"})
        self.assertIn("an override of the tuning default 2", changes[0].reason)
        self.assertFalse(MC.changed(changes))

    def test_an_unknown_switch_is_kept_and_reported(self):
        cfg, changes = MC.migrate({"env": {"SAGUARO_NO_HOME": "1"}}, SYNTH, T4)
        self.assertEqual([c.action for c in changes], ["keep"])
        self.assertEqual(cfg["env"], {"SAGUARO_NO_HOME": "1"})
        self.assertIn("no home yet", changes[0].reason)

    def test_a_settings_home_moves_the_value(self):
        saved = dict(MC.SETTINGS_HOME)
        MC.SETTINGS_HOME.clear()
        MC.SETTINGS_HOME["SAGUARO_TUNE_ON"] = "tuning_like.switch"
        try:
            cfg = {"env": {"SAGUARO_TUNE_ON": "true", "SAGUARO_NO_HOME": "x"}}
            new, changes = MC.migrate(cfg, SYNTH, T4)
            self.assertEqual([c.action for c in changes], ["move", "keep"])
            self.assertEqual(new["settings"], {"tuning_like": {"switch": True}})   # (coerced: "true" is a bool)
            self.assertEqual(new["env"], {"SAGUARO_NO_HOME": "x"})
            self.assertNotIn("settings", cfg)                                       # (pure)
            self.assertTrue(MC.changed(changes))
        finally:
            MC.SETTINGS_HOME.clear()
            MC.SETTINGS_HOME.update(saved)

    def test_two_moved_keys_keep_both_values(self):
        """(p6-live-config-migrate M1: the second moved key rebuilt the settings block from the config's own
        settings again, so the first one's value was lost - and _verify did not see it.  Unreachable while
        SETTINGS_HOME is empty; fixed before it seeds, and _verify now reads every moved key's value back.)"""
        saved = dict(MC.SETTINGS_HOME)
        MC.SETTINGS_HOME.clear()
        MC.SETTINGS_HOME["SAGUARO_TUNE_ON"] = "tuning_like.switch"
        MC.SETTINGS_HOME["SAGUARO_TUNE_LEVEL"] = "tuning_like.level"
        try:
            cfg = {"env": {"SAGUARO_TUNE_ON": "true", "SAGUARO_TUNE_LEVEL": "3"}}
            new, changes = MC.migrate(cfg, SYNTH)
            self.assertEqual([c.action for c in changes], ["move", "move"])
            self.assertEqual(new["settings"], {"tuning_like": {"switch": True, "level": 3}})
            self.assertEqual(new["env"], {})
            self.assertEqual(MC._verify(Path("cfg.json"), cfg, new, changes), [])
            lost = {**new, "settings": {"tuning_like": {"level": 3}}}   # (the first value lost: what the bug did)
            self.assertTrue(any("SAGUARO_TUNE_ON" in p for p in MC._verify(Path("cfg.json"), cfg, lost, changes)))
        finally:
            MC.SETTINGS_HOME.clear()
            MC.SETTINGS_HOME.update(saved)

    def test_a_move_into_a_non_table_is_kept_and_reported(self):
        saved = dict(MC.SETTINGS_HOME)
        MC.SETTINGS_HOME.clear()
        MC.SETTINGS_HOME["SAGUARO_TUNE_ON"] = "broken.switch"
        try:
            cfg = {"settings": {"broken": "a string, not a table"}, "env": {"SAGUARO_TUNE_ON": "1"}}
            new, changes = MC.migrate(cfg, SYNTH, T4)
            self.assertEqual([c.action for c in changes], ["keep"])
            self.assertIn("is not a table", changes[0].reason)
            self.assertEqual(new["env"], {"SAGUARO_TUNE_ON": "1"})
        finally:
            MC.SETTINGS_HOME.clear()
            MC.SETTINGS_HOME.update(saved)

    def test_the_turbo_note_is_kept_and_reported_untouched(self):
        note = {"since": "2026-12-14 10:00:00", "before": {}, "args": [], "env": {}, "parallel": None,
                "applied": {"args": [], "env": {}}}
        cfg = {"env": {"SAGUARO_TUNE_ON": "1"}, "turbo": note}
        new, changes = MC.migrate(cfg, SYNTH, T4)
        self.assertEqual([c.action for c in changes], ["drop", "keep"])
        self.assertEqual(changes[1].key, "turbo")
        self.assertIn("item 8", changes[1].reason)
        self.assertEqual(new["turbo"], note)
        self.assertFalse(MC.changed([changes[1]]))          # (a note alone changes nothing)

    def test_a_migrated_turbo_declaration_passes_through_untouched(self):
        # (P6 item 8 landed: the registry's own migration writes settings.turbo {available, level} beside
        #  this one in --update - KNOWN_SETTINGS is the migration's record of the 1.4 key, a config
        #  carrying the declaration migrates with it untouched, and the note stays as the undo record)
        import settings_schema as SS
        declaration = {"available": True, "level": {"drop": 3, "skip": "off"}}
        note = {"since": "2026-12-14 10:00:00", "before": {}, "args": [], "env": {}, "parallel": None,
                "applied": {"args": [], "env": {}}}
        cfg = {"exe": "x", "env": {"SAGUARO_TUNE_ON": "1"},
               "settings": {"turbo": declaration}, "turbo": note}
        new, changes = MC.migrate(cfg, SYNTH, T4)
        self.assertEqual([c.action for c in changes], ["drop", "keep"])
        self.assertEqual(new["settings"]["turbo"], declaration)           # (the declaration passes through)
        self.assertEqual(new["turbo"], note)                               # (the undo record stands)
        self.assertIn("item 8", changes[1].reason)
        self.assertIn("turbo", MC.KNOWN_SETTINGS)
        self.assertIn("settings.turbo", MC.KNOWN_SETTINGS["turbo"])
        self.assertEqual(SS.validate_config(new, SS.load_schema()), [])    # (the 1.4 form validates)

    def test_a_config_without_an_env_block_has_nothing_to_do(self):
        cfg = {"exe": "x"}
        new, changes = MC.migrate(cfg, SYNTH, T4)
        self.assertEqual(changes, [])
        self.assertIs(new, cfg)
        self.assertFalse(MC.changed(changes))

    def test_a_bare_key_is_classified_under_its_saguaro_twin(self):
        # (the --update path renames the old prefixes before this runs; standalone, the twin's home decides)
        cfg, changes = MC.migrate({"env": {"TUNE_ON": "1"}}, SYNTH, T4)
        self.assertEqual([c.action for c in changes], ["drop"])
        self.assertEqual(changes[0].key, "TUNE_ON")
        self.assertNotIn("TUNE_ON", cfg["env"])

    def test_every_key_of_the_env_gets_a_fate(self):
        env = {"SAGUARO_TUNE_ON": "1", "SAGUARO_TUNE_N": "9", "SAGUARO_AMBIG": "1", "SAGUARO_NO_HOME": "1",
               "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
        cfg, changes = MC.migrate({"env": env}, SYNTH, T4)
        self.assertEqual([c.key for c in changes], list(env))
        self.assertEqual([c.action for c in changes], ["drop", "keep", "keep", "keep", "keep"])

    def test_the_short_reason_is_the_update_lines_few_words(self):
        # (saguaro.py's do_update reports each config's fates in one line per kind, from short_reason())
        cfg, changes = MC.migrate({"env": {"SAGUARO_TUNE_ON": "1", "SAGUARO_TUNE_N": "9",
                                           "SAGUARO_AMBIG": "1", "SAGUARO_NO_HOME": "1"}}, SYNTH, T4)
        short = {c.action + c.key: c.short_reason() for c in changes}
        self.assertEqual(short["dropSAGUARO_TUNE_ON"], "the tuning table already gives it")
        self.assertEqual(short["keepSAGUARO_TUNE_N"], "an override of the tuning default 2")
        self.assertEqual(short["keepSAGUARO_AMBIG"], "no single default on this config's cards")
        self.assertEqual(short["keepSAGUARO_NO_HOME"], "no home yet")
        for c in changes:
            self.assertNotIn("\n", c.short_reason())


class TheConfigsOwnCards(unittest.TestCase):
    """GitHub #34 (Bg983HjPD992): --update took SAGUARO_MMQ_DIRECT=1 out of a 2x P40 config because the sm_75
    row gives it; the sm_61 row does not, so the reads lost 6 % at 8K."""

    def fate(self, env, archs, machine_env=None):
        new, changes = MC.migrate({"env": env}, archs=archs, machine_env=machine_env)
        return new["env"], changes

    def test_a_p40_keeps_what_only_the_t4_row_gives(self):
        env, changes = self.fate({"SAGUARO_MMQ_DIRECT": "1"}, P40)
        self.assertEqual(env, {"SAGUARO_MMQ_DIRECT": "1"})
        self.assertIn("sm_61", changes[0].reason)
        self.assertEqual(self.fate({"SAGUARO_MMQ_DIRECT": "1"}, T4)[0], {})

    def test_each_card_drops_its_own_rows_value(self):
        self.assertEqual(self.fate({"SAGUARO_DENSE_F32": "1"}, P40)[0], {})
        self.assertEqual(self.fate({"SAGUARO_DENSE_F32": "1"}, T4)[0], {"SAGUARO_DENSE_F32": "1"})

    def test_mixed_and_unknown_cards_keep_it(self):
        for archs in (T4 | P40, None, frozenset()):
            with self.subTest(archs):
                self.assertEqual(self.fate({"SAGUARO_MMQ_DIRECT": "1"}, archs)[0], {"SAGUARO_MMQ_DIRECT": "1"})
        self.assertEqual(self.fate({"SAGUARO_SIDE_MIXER": "2"}, T4 | P40)[0], {})        # (both rows give 2)

    def test_a_row_turned_off_gives_nothing(self):
        env = {"SAGUARO_SM75_STACK": "0", "SAGUARO_MMQ_DIRECT": "1"}
        self.assertEqual(self.fate(env, T4)[0], env)

    def test_a_row_off_in_the_machine_env_gives_nothing(self):
        # (the blind review's finding 2: the engine reads the off switch from the process environment -
        #  an operator exporting SAGUARO_SM75_STACK=0 machine-wide turns the row off there too, and
        #  --update keeping the switch the row would give is the value kept, not lost)
        env = {"SAGUARO_MMQ_DIRECT": "1"}
        self.assertEqual(self.fate(env, T4, machine_env={"SAGUARO_SM75_STACK": "0"})[0], env)
        self.assertEqual(self.fate(env, T4, machine_env={"SAGUARO_SM75_STACK": "1"})[0], {})
        self.assertEqual(self.fate(env, T4, machine_env={})[0], {})
        # the config's own env wins over the machine's (child_env: the config's env overrides it): the
        # row is on there, so the switch it gives drops as usual
        self.assertEqual(self.fate({"SAGUARO_SM75_STACK": "1", "SAGUARO_MMQ_DIRECT": "1"}, T4,
                                   machine_env={"SAGUARO_SM75_STACK": "0"})[0],
                         {"SAGUARO_SM75_STACK": "1"})

    def test_the_off_switch_reads_as_the_engine_reads_it(self):
        # (the blind review's finding 3: nv_defaults.cpp's off() takes any value whose first character
        #  is '0' - "00" is off as "0" is; the migration's exact "0" would drop a row the engine
        #  considers off.  A leading space is not off to the engine either - it does not strip)
        env = {"SAGUARO_MMQ_DIRECT": "1"}
        for off in ("0", "00", "0x"):
            with self.subTest(off):
                self.assertEqual(self.fate({"SAGUARO_SM75_STACK": off, **env}, T4)[0],
                                 {"SAGUARO_SM75_STACK": off, "SAGUARO_MMQ_DIRECT": "1"})
        for on in ("1", "10", " 0"):
            with self.subTest(on):
                self.assertEqual(self.fate({"SAGUARO_SM75_STACK": on, **env}, T4)[0],
                                 {"SAGUARO_SM75_STACK": on})   # (the switch itself is not a row value: kept)

    def test_the_cards_of_a_config(self):
        import setup
        from unittest.mock import patch
        nv = [{"index": 0, "arch": "75"}, {"index": 1, "arch": "61"}]
        with patch.object(setup, "gpus", lambda: nv), \
                patch.object(setup, "amd_gpus", lambda *a: [{"index": 0, "arch": "gfx1201"}]):
            for cfg, want in (({"gpu": [1]}, P40), ({"gpu": "0"}, T4), ({"gpu": [0, 1]}, T4 | P40), ({}, T4 | P40),
                              ({"gpu": [3]}, None), ({"gpu": "x"}, None), ({"gpu": [0], "backend": "metal"}, frozenset()),
                              ({"gpu": [0], "backend": "hip"}, frozenset({"gfx1201"})), ({"backend": "sycl"}, None)):
                with self.subTest(cfg):
                    self.assertEqual(MC.config_archs(cfg), want)
        with patch.object(setup, "gpus", lambda: []):
            self.assertIsNone(MC.config_archs({"gpu": [0]}))


class TheRealLiveConfig(unittest.TestCase):
    def test_mangonels_config_drops_exactly_the_sm75_rows_own_value(self):
        if not REF_CONFIG.is_file():   # (ref/ is local, untracked: absent in a fresh worktree - the glm_oracle rule)
            self.skipTest(f"{REF_CONFIG.relative_to(ROOT)} absent")
        cfg = json.loads(REF_CONFIG.read_text(encoding="utf-8"))
        new, changes = MC.migrate(cfg, archs=T4)
        dropped = [c for c in changes if c.action == "drop"]
        self.assertEqual([(c.key, c.value) for c in dropped], [("SAGUARO_MMQ_DIRECT", "1")])
        self.assertEqual(len(changes), len(cfg["env"]))
        self.assertNotIn("SAGUARO_MMQ_DIRECT", new["env"])
        self.assertEqual(len(new["env"]), len(cfg["env"]) - 1)
        for key, value in cfg["env"].items():
            if key != "SAGUARO_MMQ_DIRECT":
                self.assertEqual(new["env"][key], value)
        for section in ("exe", "args", "cwd", "tokenizer", "model_name", "gpu", "sampling"):
            self.assertEqual(new[section], cfg[section])


FIXTURES = ROOT / "tests" / "fixtures" / "live_configs"
# (name: the fates the fixture's provenance - the folder's README.md - reasons to: drops, keeps)
FIXTURE_FATES = {
    "mangonel-qwen4-1m-x16": (1, 49),      # the real config: MMQ_DIRECT=1 is the sm_75 row's own value
    "mortar-qwen4-hip": (0, 9),            # base + GENERIC: no tuning row value among them
    "mortar-glm-turbo": (0, 9),            # the HIP env + Turbo's 3 levers + the note: the note stays as
                                           # the button's undo record; item 8's declaration is written by
                                           # the registry's own migration (KNOWN_SETTINGS records the key)
    "paul-qwen4-2x512k": (0, 11),          # base + GENERIC + PASCAL_ENV: the engine injects the sm_61 row
    "mac-qwen4-metal": (0, 3),             # the Metal keys: no arch-default row for Metal
}
FIXTURE_CARDS = {"mangonel-qwen4-1m-x16": T4, "mortar-qwen4-hip": frozenset({"gfx1201"}),
                 "mortar-glm-turbo": frozenset({"gfx1201"}), "paul-qwen4-2x512k": P40, "mac-qwen4-metal": frozenset()}


class Fixtures(unittest.TestCase):
    """The plan's item 3: each production fixture migrated, with the expected output checked in."""

    def test_every_fixture_migrates_to_its_checked_in_output_and_report(self):
        import settings_schema as SS
        schema = SS.load_schema()
        for name in sorted(FIXTURE_FATES):
            with self.subTest(name):
                cfg = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
                expected = json.loads((FIXTURES / f"{name}.migrated.json").read_text(encoding="utf-8"))
                report = (FIXTURES / f"{name}.report.txt").read_text(encoding="utf-8")
                new, changes = MC.migrate(cfg, archs=FIXTURE_CARDS[name])
                self.assertEqual(new, expected)
                self.assertEqual(MC.render_report(name, changes) + "\n", report)
                self.assertEqual(SS.validate_config(new, schema), [])
                drops = sum(1 for c in changes if c.action == "drop")
                keeps = sum(1 for c in changes if c.action == "keep")
                self.assertEqual((drops, keeps), FIXTURE_FATES[name], name)

    def test_mangonels_fixture_is_the_real_config_and_loses_only_mmq_direct(self):
        if not REF_CONFIG.is_file():   # (ref/ is local, untracked: absent in a fresh worktree - the glm_oracle rule)
            self.skipTest(f"{REF_CONFIG.relative_to(ROOT)} absent")
        cfg = json.loads((FIXTURES / "mangonel-qwen4-1m-x16.json").read_text(encoding="utf-8"))
        ref = json.loads(REF_CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(cfg, ref)                                    # (the copy, verbatim)
        new, changes = MC.migrate(cfg, archs=T4)
        dropped = [c.key for c in changes if c.action == "drop"]
        self.assertEqual(dropped, ["SAGUARO_MMQ_DIRECT"])
        self.assertNotIn("SAGUARO_MMQ_DIRECT", new["env"])
        self.assertEqual(len(new["env"]), len(cfg["env"]) - 1)

    def test_the_glm_turbo_fixture_changes_nothing_and_reports_the_note(self):
        cfg = json.loads((FIXTURES / "mortar-glm-turbo.json").read_text(encoding="utf-8"))
        new, changes = MC.migrate(cfg, archs=FIXTURE_CARDS["mortar-glm-turbo"])
        self.assertEqual(new, cfg)                                    # (nothing dropped or moved)
        self.assertFalse(MC.changed(changes))
        notes = [c for c in changes if c.key == "turbo"]
        self.assertEqual(len(notes), 1)
        self.assertIn("item 8", notes[0].reason)
        self.assertEqual(new["turbo"], cfg["turbo"])                  # (the button's undo record stands)

    def test_the_fixtures_cover_the_plans_four_hosts(self):
        # (the plan's item 3: mangonel's Qwen4 1M x16, mortar's HIP Qwen4 + GLM Turbo, Paul's 2x512K,
        #  the Mac's Metal UD-Q4_K_XL - five files: mortar carries two configs)
        names = sorted(p.stem for p in FIXTURES.glob("*.json") if not p.name.endswith(".migrated.json"))
        self.assertEqual(names, sorted(FIXTURE_FATES))


class TheCli(unittest.TestCase):
    def setUp(self):
        if SCRATCH.exists():
            shutil.rmtree(SCRATCH)
        SCRATCH.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(SCRATCH, ignore_errors=True)

    def _copy(self, name="cfg.json") -> Path:
        if not REF_CONFIG.is_file():   # (ref/ is local, untracked: absent in a fresh worktree - the glm_oracle rule)
            self.skipTest(f"{REF_CONFIG.relative_to(ROOT)} absent")
        dst = SCRATCH / name
        shutil.copy2(REF_CONFIG, dst)
        return dst

    def test_the_dry_run_prints_and_writes_nothing(self):
        path = self._copy()
        before = path.read_bytes()
        rc, out = run_main(["--arch", "sm_75", str(path)])
        self.assertEqual(rc, 0)
        self.assertIn("drop SAGUARO_MMQ_DIRECT=1", out)
        self.assertIn("# 50 key(s): 1 dropped, 0 moved, 49 kept", out)
        self.assertIn("--- before", out)
        self.assertIn("the dry run", out)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(list(SCRATCH.glob("*.bak-*")), [])

    def test_write_rewrites_keeps_a_bak_and_is_idempotent(self):
        path = self._copy()
        before = json.loads(path.read_text(encoding="utf-8"))
        rc, out = run_main(["--write", "--arch", "sm_75", str(path)])
        self.assertEqual(rc, 0)
        self.assertIn("written", out)
        baks = list(SCRATCH.glob("cfg.json.bak-*"))
        self.assertEqual(len(baks), 1)
        self.assertIn("-pre-live-config", baks[0].name)
        self.assertEqual(json.loads(baks[0].read_text(encoding="utf-8")), before)   # (the old copy, whole)
        after = json.loads(path.read_text(encoding="utf-8"))
        self.assertNotIn("SAGUARO_MMQ_DIRECT", after["env"])
        self.assertEqual({k: v for k, v in after.items() if k != "env"},
                         {k: v for k, v in before.items() if k != "env"})
        rc, out = run_main(["--write", "--arch", "sm_75", str(path)])                          # (idempotent)
        self.assertEqual(rc, 0)
        self.assertIn("nothing to do", out)
        self.assertEqual(len(list(SCRATCH.glob("cfg.json.bak-*"))), 1)      # (no second .bak)

    def test_an_unreadable_config_is_reported(self):
        rc, out = run_main([str(SCRATCH / "nope.json")])
        self.assertEqual(rc, 2)
        self.assertIn("cannot read", out)


if __name__ == "__main__":
    unittest.main()