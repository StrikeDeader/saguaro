"""tools/test_turbo_registry.py - the Turbo registry (PLAN-p6-turbo item 1; SPEC DET-6, D-034): every lossy
mode with its config key, its level range and the label shown; availability and level read from the model's
config; nothing lossy without the request's opt-in AND the config's availability; the labels a Turbo reply
carries; the mode a cache entry is tagged with; and the stock update's migration of a model's live Turbo level
into its config (item 2's `turbo: {available: true, level: {...}}`).

CPU only, no engine, no GPU:  python -m unittest tools.test_turbo_registry -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import settings_schema as SS  # noqa: E402
import turbo_registry as TR  # noqa: E402
from serve import turbo_live  # noqa: E402  (the ranges the registry mirrors: the pin below)


def cfg_with(turbo=None, settings=None):
    """A config with `settings` (and inside it a "turbo" table) - the shape migrate_turbo_config writes."""
    out = {"exe": "saguaro-glm", "args": ["--model", "glm.gguf"]}
    if settings is not None:
        out["settings"] = settings
    if turbo is not None:
        out.setdefault("settings", {})["turbo"] = turbo
    return out


MORTAR = {"available": True, "level": {"drop": 3, "skip": "off"}}      # (mortar's GLM Maya-L: drop 3)


class Registry(unittest.TestCase):
    """The list itself: every lossy mode Saguaro knows today, complete enough to guard a request with."""

    def test_every_mode_is_named_and_bounded(self):
        self.assertTrue(TR.MODES)
        names = [m.name for m in TR.MODES]
        self.assertEqual(names, sorted(set(names)), names)              # (one entry per name: no duplicate)
        for m in TR.MODES:
            with self.subTest(m.name):
                self.assertRegex(m.name, r"^[a-z_]+$")
                self.assertTrue(m.bends.strip(), "what it bends")
                self.assertTrue(m.cost.strip(), "what it costs")
                self.assertTrue(m.families, "the families it applies to")
                self.assertTrue(m.config_key.startswith("turbo.level."), m.config_key)
                self.assertEqual(m.config_key, f"turbo.level.{m.name}")
                self.assertTrue(m.wire.startswith("turbo_"), m.wire)
                self.assertIsNotNone(m.choices if m.lo is None else (m.lo, m.hi))

    def test_the_two_todays_modes_are_there(self):
        """Today's lossy modes (PLAN-p6-turbo item 1): the live Turbo drop N (the GLM expert drop) and the
        expert skip - the keys serve/turbo_live.py puts on the engine's line and the page's chat offers."""
        self.assertEqual([m.name for m in TR.MODES], ["drop", "skip"])
        drop, skip = TR.mode("drop"), TR.mode("skip")
        self.assertEqual((drop.wire, drop.lo, drop.hi), ("turbo_drop", 0, turbo_live.DROP_MAX))
        self.assertEqual(skip.choices, turbo_live.SKIP_LEVELS)
        self.assertEqual(skip.default, "off")

    def test_the_ranges_are_the_live_turbo_modules_own(self):
        """The registry and serve/turbo_live.py cannot drift: one reads the other's bounds (the pin)."""
        drop = TR.mode("drop")
        self.assertEqual(drop.hi, turbo_live.DROP_MAX)
        self.assertEqual(tuple(TR.mode("skip").choices), tuple(turbo_live.SKIP_LEVELS))
        # (and the page's own menu: serve/web/turbo-core.js offers drop 1..3 and the three skip words)
        js = (ROOT / "serve/web/turbo-core.js").read_text(encoding="utf-8")
        self.assertIn("export const TURBO_DROPS = [1, 2, 3];", js)
        for word in TR.mode("skip").choices:
            self.assertIn(f'id: "{word}"', js)

    def test_every_config_key_is_a_schema_key(self):
        """Each mode's level lives under a key the settings schema carries (CFG-1: an unknown key stops a
        load), so a config that sets one validates."""
        schema = SS.load_schema()
        for m in TR.MODES:
            with self.subTest(m.name):
                path, _, leaf = m.config_key.rpartition(".")
                entry = schema
                for part in path.split("."):
                    entry = entry[part]["fields"]
                self.assertIn(leaf, entry, m.config_key)
                self.assertEqual(entry[leaf]["rule"], "DET-6")

    def test_a_level_is_clamped_not_refused(self):
        """A level the registry cannot carry reads as the exact one - a bad value never turns a lossy feature
        on by accident (the schema is what refuses it at a start)."""
        drop = TR.mode("drop")
        self.assertEqual(drop.clamp(-1), 0)
        self.assertEqual(drop.clamp(99), 9)
        self.assertEqual(drop.clamp("4"), 4)
        self.assertEqual(drop.clamp(True), 0)
        self.assertEqual(drop.clamp(None), 0)
        self.assertEqual(drop.clamp("x"), 0)
        skip = TR.mode("skip")
        self.assertEqual(skip.clamp("RAM"), "ram")
        self.assertEqual(skip.clamp("disk"), "off")
        self.assertEqual(skip.clamp(3), "off")


class Availability(unittest.TestCase):
    """The model config makes Turbo available and sets its level (DET-6)."""

    def test_nothing_declared_is_not_available(self):
        for cfg in ({}, cfg_with(), {"settings": []}, "not a config", None):
            with self.subTest(cfg=cfg):
                self.assertFalse(TR.available(cfg))
                self.assertFalse(TR.declared(cfg))
                self.assertEqual(TR.level_of(cfg), {"drop": 0, "skip": "off"})

    def test_a_table_without_available_is_declared_but_not_available(self):
        cfg = cfg_with(turbo={"level": {"drop": 3}})
        self.assertTrue(TR.declared(cfg))
        self.assertFalse(TR.available(cfg))
        self.assertEqual(TR.level_of(cfg), {"drop": 3, "skip": "off"})

    def test_available_is_true_only_when_the_config_says_so(self):
        self.assertFalse(TR.available(cfg_with(turbo={"available": False, "level": {"drop": 3}})))
        self.assertFalse(TR.available(cfg_with(turbo={"available": "yes", "level": {"drop": 3}})))
        self.assertTrue(TR.available(cfg_with(turbo=MORTAR)))
        self.assertTrue(TR.declared(cfg_with(turbo={"available": False})))

    def test_the_level_is_read_and_defaulted(self):
        cfg = cfg_with(turbo={"available": True, "level": {"drop": 3}})
        self.assertEqual(TR.level_of(cfg), {"drop": 3, "skip": "off"})
        self.assertEqual(TR.level_of(cfg_with(turbo={"available": True})), {"drop": 0, "skip": "off"})
        self.assertEqual(TR.level_of(cfg_with(turbo={"available": True, "level": {"drop": "x", "skip": "disk"}})),
                         {"drop": 0, "skip": "off"})

    def test_problems_name_what_the_schema_would_refuse(self):
        self.assertEqual(TR.problems(cfg_with(turbo=MORTAR)), [])
        self.assertEqual(TR.problems({}), [])
        self.assertIn("turbo.level.drop: a whole number 0..9", TR.problems(cfg_with(turbo={"level": {"drop": 12}})))
        self.assertIn("turbo.level.skip: one of off, ssd, ram", TR.problems(cfg_with(turbo={"level": {"skip": "disk"}})))
        self.assertTrue(TR.problems(cfg_with(turbo="yes")))
        self.assertTrue(TR.problems(cfg_with(turbo={"level": "yes"})))

    def test_a_migrated_config_validates(self):
        """The migration's output is a config the settings validator accepts (CFG-1)."""
        cfg = cfg_with()
        TR.migrate_turbo_config(cfg, live={"drop": 3})
        self.assertEqual(SS.validate_config(cfg), [])
        self.assertEqual(SS.validate_config(cfg_with(turbo=MORTAR)), [])


class OptIn(unittest.TestCase):
    """Nothing lossy runs unless the request's chat opted in AND the config makes it available (DET-6)."""

    def test_off_is_off(self):
        cfg = cfg_with(turbo=MORTAR)
        for ask in (None, False, {}, {"drop": 0, "skip": "off"}, {"skip": "off"}):
            with self.subTest(ask=ask):
                self.assertIsNone(TR.resolve(cfg, ask))
                self.assertFalse(TR.enabled(cfg, ask))

    def test_no_opt_in_is_exact_even_where_it_is_available(self):
        cfg = cfg_with(turbo=MORTAR)
        self.assertIsNone(TR.resolve(cfg, None))                        # (a request that says nothing)
        self.assertFalse(TR.enabled(cfg, None))

    def test_unavailable_refuses_whatever_is_asked(self):
        """With the config not making it available, a request cannot enable it (ERR-2's half): the level
        comes back exact however loudly it asks."""
        asked = (True, {"drop": 3, "skip": "ram"}, {"drop": 2})
        refused = ({}, cfg_with(turbo={"available": False, "level": {"drop": 3}}),
                   {"settings": {"turbo": {"available": False, "level": {"drop": 3}}}},
                   {"settings": {"turbo": "yes"}})
        for cfg in refused:
            with self.subTest(cfg=cfg):
                for a in asked:
                    self.assertIsNone(TR.resolve(cfg, a), a)
                    self.assertFalse(TR.enabled(cfg, a), a)

    def test_the_config_level_is_the_ceiling(self):
        cfg = cfg_with(turbo=MORTAR)                                    # (drop 3)
        self.assertEqual(TR.resolve(cfg, True), {"drop": 3})              # (`true`: the model's level)
        self.assertEqual(TR.resolve(cfg, {"drop": 1}), {"drop": 1})     # (below the ceiling: as asked)
        self.assertEqual(TR.resolve(cfg, {"drop": 9}), {"drop": 3})     # (above it: the config's)
        self.assertEqual(TR.resolve(cfg, {"drop": 2, "skip": "ram"}), {"drop": 2, "skip": "ram"})
    def test_available_without_a_level_refuses_a_lossy_ask(self):
        """(p6-turbo N1: a config with `"turbo": {"available": true}` and no level read a request's `drop` as
        0 - the missing level was the ceiling - and answered exact, unlabelled.  The ask is refused instead
        (ValueError, the handler's 400); an exact request stays exact, and `skip` is refused the same way.)"""
        cfg = cfg_with(turbo={"available": True})
        for ask in ({"drop": 3}, {"skip": "ram"}, {"drop": 2, "skip": "ssd"}):
            with self.subTest(ask=ask):
                with self.assertRaises(ValueError) as cm:
                    TR.resolve(cfg, ask)
                self.assertIn("no level", str(cm.exception))
        self.assertIsNone(TR.resolve(cfg, {"drop": 0}))                    # (nothing lossy asked: exact)
        self.assertIsNone(TR.resolve(cfg, None))
        with_level = cfg_with(turbo={"available": True, "level": {"drop": 3}})
        self.assertEqual(TR.resolve(with_level, {"drop": 3}), {"drop": 3})  # (a level set: as before)

    def test_a_wrong_shape_is_the_400(self):
        for bad in ("yes", 3, ["drop"]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as cm:
                    TR.opt_in(bad)
                self.assertIn("turbo", str(cm.exception))

    def test_enabled_is_the_opt_in_and_the_availability_together(self):
        on = cfg_with(turbo=MORTAR)
        self.assertTrue(TR.enabled(on, {"drop": 2}))
        self.assertTrue(TR.enabled(on, True))
        self.assertFalse(TR.enabled(on, None))
        self.assertFalse(TR.enabled({}, {"drop": 2}))


class Labels(unittest.TestCase):
    """A lossy answer is never mistaken for an exact one: the label, the features and the fingerprint."""

    def test_the_exact_reply_says_nothing(self):
        for level in (None, {}, {"drop": 0, "skip": "off"}):
            with self.subTest(level=level):
                self.assertEqual(TR.label(level), "")
                self.assertEqual(TR.features(level), [])
                self.assertEqual(TR.mode_of(level), TR.EXACT)
                self.assertEqual(TR.fingerprint(level), "saguaro-exact")
                self.assertIsNone(TR.lossy_header(level))

    def test_the_words_and_the_tokens(self):
        self.assertEqual(TR.label({"drop": 3}), "Turbo · -3 experts")
        self.assertEqual(TR.label({"drop": 3, "skip": "ram"}), "Turbo · -3 experts · VRAM only")
        self.assertEqual(TR.label({"skip": "ssd"}), "Turbo · no SSD")
        self.assertEqual(TR.features({"drop": 3, "skip": "ram"}), ["drop=3", "skip=ram"])
        self.assertEqual(TR.lossy_header({"drop": 3}), "drop=3")
        self.assertEqual(TR.fingerprint({"drop": 3}), "saguaro-turbo:drop=3")
        self.assertEqual(TR.mode_of({"drop": 1}), TR.TURBO)
        self.assertEqual(TR.mode_of({"skip": "ram"}), TR.TURBO)

    def test_every_mode_has_words(self):
        for m in TR.MODES:
            with self.subTest(m.name):
                on_value = 1 if m.lo is not None else m.choices[1]
                self.assertTrue(m.label_of(on_value).strip(), m.name)      # (on: something to say)
                self.assertEqual(m.label_of(m.default), "")                # (off: nothing)
        self.assertEqual(TR.mode("drop").label_of(3), "-3 experts")
        self.assertEqual(TR.mode("skip").label_of("ram"), "VRAM only")


class Caches(unittest.TestCase):
    """Mode-tagged caches (PLAN-p6-turbo item 4's half of the rule, LIFE-I5): a Turbo entry and an exact one
    are never the same entry.  The server's own use of the tag is serve/server.py's conversation row."""

    def test_the_two_modes_are_never_the_same(self):
        self.assertNotEqual(TR.mode_of({"drop": 1}), TR.mode_of(None))
        self.assertEqual(TR.mode_of({"drop": 1}), TR.mode_of({"drop": 2, "skip": "ram"}))
        self.assertEqual(TR.mode_of(None), TR.EXACT)

    def test_the_tag_survives_a_round_trip(self):
        for level in (None, {"drop": 3}, {"skip": "ssd"}, {"drop": 3, "skip": "ram"}):
            with self.subTest(level=level):
                tag = TR.mode_of(level)
                self.assertIn(tag, (TR.EXACT, TR.TURBO))
                self.assertEqual(TR.mode_of(json.loads(json.dumps(level))), tag)


class Migration(unittest.TestCase):
    """The stock update's migration (PLAN-p6-turbo item 2): a model's live Turbo level (today's sidecar)
    becomes the config's `turbo: {available: true, level: {...}}`."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(self._clean)

    def _clean(self):
        import shutil
        shutil.rmtree(self.d, ignore_errors=True)

    def mortar(self, level=None):
        """A config of the shape the stock update meets: a GLM Maya-L config and its live Turbo sidecar."""
        p = self.d / "saguaro-glm-maya-l.json"
        p.write_text(json.dumps({"exe": "saguaro-glm", "args": ["--model", "glm-maya-l.gguf"]}), encoding="utf-8")
        if level is not None:
            TR.sidecar_path(p).write_text(json.dumps(level), encoding="utf-8")
        return p

    def test_the_mortar_case(self):
        """mortar's GLM Maya-L, today's drop 3: the config gains `turbo: {available: true, level: {drop: 3}}`."""
        p = self.mortar({"drop": 3, "skip": "off"})
        cfg = json.loads(p.read_text(encoding="utf-8"))
        self.assertTrue(TR.migrate_turbo_config(cfg, cfg_path=p))
        self.assertEqual(cfg["settings"]["turbo"], {"available": True, "level": {"drop": 3, "skip": "off"}})
        self.assertTrue(TR.available(cfg))
        self.assertEqual(TR.level_of(cfg), {"drop": 3, "skip": "off"})
        self.assertTrue(TR.enabled(cfg, True))
        self.assertEqual(SS.validate_config(cfg), [])

    def test_idempotent(self):
        p = self.mortar({"drop": 3})
        cfg = json.loads(p.read_text(encoding="utf-8"))
        self.assertTrue(TR.migrate_turbo_config(cfg, cfg_path=p))
        once = json.loads(json.dumps(cfg))
        self.assertFalse(TR.migrate_turbo_config(cfg, cfg_path=p))
        self.assertEqual(cfg, once)

    def test_a_model_with_no_live_turbo_is_left_alone(self):
        """Nothing says its config makes Turbo available: no sidecar, or one that says off."""
        for level in (None, {"drop": 0, "skip": "off"}):
            with self.subTest(level=level):
                p = self.mortar(level)
                cfg = json.loads(p.read_text(encoding="utf-8"))
                self.assertFalse(TR.migrate_turbo_config(cfg, cfg_path=p))
                self.assertNotIn("settings", cfg)
                self.assertFalse(TR.available(cfg))

    def test_a_config_that_already_says_is_never_touched(self):
        """`available` false - a hand switched off - stays off, whatever the sidecar says."""
        p = self.mortar({"drop": 3})
        cfg = cfg_with(turbo={"available": False})
        self.assertFalse(TR.migrate_turbo_config(cfg, cfg_path=p))
        self.assertFalse(TR.available(cfg))
        cfg2 = cfg_with(turbo={"available": True, "level": {"drop": 1}})
        self.assertFalse(TR.migrate_turbo_config(cfg2, cfg_path=p))
        self.assertEqual(TR.level_of(cfg2), {"drop": 1, "skip": "off"})

    def test_a_level_without_available_is_filled_in(self):
        """The config's own level parts stay; every part it does not name comes from the model's live Turbo."""
        p = self.mortar({"drop": 3})
        cfg = cfg_with(turbo={"level": {"skip": "ram"}})
        self.assertTrue(TR.migrate_turbo_config(cfg, cfg_path=p))
        self.assertEqual(cfg["settings"]["turbo"], {"available": True, "level": {"drop": 3, "skip": "ram"}})
        self.assertEqual(TR.level_of(cfg), {"drop": 3, "skip": "ram"})

    def test_a_live_level_is_taken_from_the_sidecar_or_handed_in(self):
        p = self.mortar({"drop": 2, "skip": "ram"})
        cfg = json.loads(p.read_text(encoding="utf-8"))
        self.assertTrue(TR.migrate_turbo_config(cfg, cfg_path=p))
        self.assertEqual(cfg["settings"]["turbo"]["level"], {"drop": 2, "skip": "ram"})
        cfg2 = cfg_with()
        self.assertTrue(TR.migrate_turbo_config(cfg2, live={"drop": 1}))
        self.assertEqual(cfg2["settings"]["turbo"]["level"], {"drop": 1, "skip": "off"})
        cfg3 = cfg_with()
        self.assertFalse(TR.migrate_turbo_config(cfg3, live={"drop": 0}))     # (nothing lossy: nothing to migrate)

    def test_the_sidecar_is_read_and_its_bad_shapes_ignored(self):
        p = self.mortar({"drop": 3})
        self.assertEqual(TR.sidecar_level(p), {"drop": 3, "skip": "off"})
        TR.sidecar_path(p).write_text("not json", encoding="utf-8")
        self.assertIsNone(TR.sidecar_level(p))
        TR.sidecar_path(p).write_text(json.dumps({"drop": 0}), encoding="utf-8")
        self.assertIsNone(TR.sidecar_level(p))
        self.assertIsNone(TR.sidecar_level(self.d / "nope.txt"))
        self.assertIsNone(TR.sidecar_path(self.d / "nope.txt"))

    def test_a_broken_sidecar_never_migrates(self):
        p = self.mortar({"drop": 3})
        TR.sidecar_path(p).write_text("{", encoding="utf-8")
        cfg = json.loads(p.read_text(encoding="utf-8"))
        self.assertFalse(TR.migrate_turbo_config(cfg, cfg_path=p))


if __name__ == "__main__":
    unittest.main()