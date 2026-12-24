"""The run config's "repeatable": true (bl33's opt-in testing mode): the engine's --repeatable, "parallel" not passed
on, and the mode's state for the server's /health capabilities.  int-134b: the SAGUARO_REPEATABLE=1 environment switch
is the same entry point (the engine reads it too), and the settings the engine refuses beside the mode that a config
carries anyway (--batch, --adapt-every, an auto --prefill) are kept out of the args serve builds - each said."""
import contextlib
import io
import os
import unittest
from unittest import mock

from serve.qfn_engine import (REPEATABLE_PREFILL, engine_args, parallel_args, repeatable_args, repeatable_env_on,
                              repeatable_on, repeatable_sanitize, StrataEngine)


def setUpModule():
    # engine_args looks the drafting card class up through nvidia-smi; this module is CPU-only (the owner rule), so
    # the lookup is pinned to "other" - every SUGGESTED row picks mtp, so the drafting block stays out of the args
    # exactly as it does for an unmeasured card, and no GPU is queried.
    global _card_class
    _card_class = mock.patch("serve.qfn_engine.drafting_card_class", lambda: "other")
    _card_class.start()


def tearDownModule():
    _card_class.stop()


class RepeatableConfig(unittest.TestCase):
    def setUp(self):
        # the "off by default" tests below assume the switch is not set in this process; make that so however the
        # suite is run (a manual SAGUARO_REPEATABLE=1 in the shell must not turn them into a false failure)
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        self.addCleanup(self._env.stop)
        os.environ.pop("SAGUARO_REPEATABLE", None)

    def test_off_by_default(self):
        self.assertEqual(repeatable_args({}, []), [])
        self.assertEqual(repeatable_args({"repeatable": None}, []), [])
        self.assertEqual(repeatable_args({"repeatable": False}, []), [])
        self.assertEqual(repeatable_args({"repeatable": 1}, []), [])       # only the word true, as the other flags read it
        # PLAN-solo-loop-removal step 3: an ordinary config gains --batch 1 (the one slot answers every request in
        # turn); the repeatable mode itself adds nothing here (the flag comes only from "repeatable"/the env switch)
        self.assertEqual(engine_args({"args": ["--pack", "p"]}), ["--pack", "p", "--batch", "1"])

    def test_true_adds_the_flag_and_says_so(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(repeatable_args({"repeatable": True}, []), ["--repeatable"])
        self.assertIn("repeatable", buf.getvalue())

    def test_the_args_own_flag_wins(self):
        self.assertEqual(repeatable_args({"repeatable": True}, ["--repeatable"]), [])

    def test_parallel_is_not_passed_on_under_repeatable(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(parallel_args({"repeatable": True, "parallel": 4}, []), [])
        self.assertIn("parallel", buf.getvalue())
        self.assertIn("repeatable", buf.getvalue())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(parallel_args({"repeatable": True}, []), [])          # no "parallel": nothing to say
        self.assertEqual(buf.getvalue(), "")

    def test_parallel_still_works_without_repeatable(self):
        self.assertEqual(parallel_args({"parallel": 4}, []), ["--batch", "4"])
        # PLAN-solo-loop-removal step 3: no "parallel" (or 1): the one slot every request answers in turn
        self.assertEqual(parallel_args({}, []), ["--batch", "1"])
        self.assertEqual(parallel_args({"parallel": 1}, []), ["--batch", "1"])

    def test_reaches_the_engine_arguments(self):
        args = engine_args({"args": ["--pack", "p"], "repeatable": True, "parallel": 4})
        self.assertIn("--repeatable", args)
        self.assertNotIn("--batch", args)

    def test_the_engine_carries_the_state_for_health(self):
        self.assertFalse(StrataEngine("x", ["--pack", "p"], lazy=True).repeatable)
        self.assertTrue(StrataEngine("x", ["--pack", "p", "--repeatable"], lazy=True).repeatable)


class RepeatableEnvSwitch(unittest.TestCase):
    """int-134b: SAGUARO_REPEATABLE=1 is the engine's own switch (it reads the same name off its environment), so it
    is a documented way to turn the mode on - serve honours it exactly as it honours the config's "repeatable": true."""

    def setUp(self):
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        self.addCleanup(self._env.stop)
        os.environ.pop("SAGUARO_REPEATABLE", None)

    def test_env_rule_matches_the_engine(self):
        # the engine's repeatable_env (engines/qfn/src/program/repeatable_test.cpp): set and non-zero as atoi reads
        # it, anything else off - serve reads the switch the same way so it knows the mode the engine will run
        self.assertFalse(repeatable_env_on(None))
        self.assertFalse(repeatable_env_on(""))
        self.assertFalse(repeatable_env_on("0"))
        self.assertFalse(repeatable_env_on("00"))
        self.assertFalse(repeatable_env_on("abc"))
        self.assertTrue(repeatable_env_on("1"))
        self.assertTrue(repeatable_env_on("2"))
        self.assertTrue(repeatable_env_on("-1"))
        self.assertTrue(repeatable_env_on("+1"))
        self.assertTrue(repeatable_env_on(" 1"))
        self.assertFalse(repeatable_env_on("１"))    # a fullwidth digit: C's atoi stops at it (off), so \d is ASCII-only here

    def test_off_when_the_switch_is_absent_or_zero(self):
        for value in (None, "", "0", "abc"):
            with self.subTest(value=value):
                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("SAGUARO_REPEATABLE", None)
                    if value is not None:
                        os.environ["SAGUARO_REPEATABLE"] = value
                    self.assertFalse(repeatable_on({}))

    def test_on_when_the_switch_is_set_nonzero(self):
        for value in ("1", "2", "-1"):
            with self.subTest(value=value):
                with mock.patch.dict(os.environ, {"SAGUARO_REPEATABLE": value}):
                    self.assertTrue(repeatable_on({}))

    def test_config_env_wins_over_the_process_env(self):
        # child_env fills the engine's environment from os.environ plus the config's "env", the config's value last -
        # so the config's switch is the one the engine reads, and serve reads it the same way
        with mock.patch.dict(os.environ, {"SAGUARO_REPEATABLE": "0"}):
            self.assertFalse(repeatable_on({}))
            self.assertTrue(repeatable_on({"env": {"SAGUARO_REPEATABLE": "1"}}))

    def test_config_true_with_a_zero_env_switch_still_runs_the_mode(self):
        # the engine reads the env only when the --repeatable flag is absent (generate.cpp), and the flag is what the
        # config's "repeatable": true becomes - so config-true beats SAGUARO_REPEATABLE=0, in serve and in the engine
        with mock.patch.dict(os.environ, {"SAGUARO_REPEATABLE": "0"}):
            self.assertTrue(repeatable_on({"repeatable": True}))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(repeatable_args({"repeatable": True}, []), ["--repeatable"])
            self.assertIn('"repeatable": true', buf.getvalue())

    def test_config_false_with_the_env_switch_on_still_runs_the_mode(self):
        # the engine turns the mode on from its own environment anyway (child_env fills it from os.environ), so
        # config-false + SAGUARO_REPEATABLE=1 runs the mode and serve passes the flag - both entry points agree
        with mock.patch.dict(os.environ, {"SAGUARO_REPEATABLE": "1"}):
            self.assertTrue(repeatable_on({"repeatable": False}))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(repeatable_args({"repeatable": False}, []), ["--repeatable"])
            self.assertIn("SAGUARO_REPEATABLE", buf.getvalue())

    def test_env_switch_adds_the_flag_and_says_so(self):
        with mock.patch.dict(os.environ, {"SAGUARO_REPEATABLE": "1"}):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(repeatable_args({}, []), ["--repeatable"])
            self.assertIn("SAGUARO_REPEATABLE", buf.getvalue())

    def test_parallel_not_passed_on_under_env_switch(self):
        with mock.patch.dict(os.environ, {"SAGUARO_REPEATABLE": "1"}):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(parallel_args({"parallel": 4}, []), [])
            self.assertIn("parallel", buf.getvalue())
            self.assertIn("SAGUARO_REPEATABLE", buf.getvalue())

    def test_engine_args_under_env_switch(self):
        with mock.patch.dict(os.environ, {"SAGUARO_REPEATABLE": "1"}):
            args = engine_args({"args": ["--pack", "p"], "parallel": 4})
        self.assertIn("--repeatable", args)
        self.assertNotIn("--batch", args)


class RepeatableSanitize(unittest.TestCase):
    """int-134b: under the mode the settings the engine refuses beside it - that a config carries anyway (a setup run
    writes --prefill auto, "parallel" writes --batch, a hand config may carry --adapt-every) - are kept out of the args
    serve builds, each said.  The mode never silently overrides."""

    def setUp(self):
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        self.addCleanup(self._env.stop)
        os.environ.pop("SAGUARO_REPEATABLE", None)

    def test_off_without_the_mode(self):
        args = ["--batch", "4", "--adapt-every", "2", "--prefill", "auto"]
        self.assertEqual(repeatable_sanitize({}, list(args)), args)        # no mode: nothing dropped, nothing said

    def test_leaves_an_ordinary_config_alone(self):
        args = ["--pack", "p", "--spec", "3"]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(repeatable_sanitize({"repeatable": True}, list(args)), args)
        self.assertEqual(buf.getvalue(), "")

    def test_batch_and_adapt_every_dropped_and_said(self):
        args = ["--pack", "p", "--batch", "4", "--adapt-every", "0", "--spec", "3"]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out = repeatable_sanitize({"repeatable": True}, args)
        self.assertEqual(out, ["--pack", "p", "--spec", "3"])
        text = buf.getvalue()
        self.assertIn("--batch 4", text)
        self.assertIn("--adapt-every 0", text)

    def test_slots_dropped_too(self):
        # the engine's --slots is its --batch (generate.cpp: "the same as --batch"), refused beside the mode alike
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(repeatable_sanitize({"repeatable": True}, ["--slots", "8"]), [])
        self.assertIn("--slots 8", buf.getvalue())

    def test_batch_zero_kept(self):
        # PLAN-solo-loop-removal step 3: the engine refuses --batch only above 1 (repeatable.hpp: v.batch > 1) and
        # pins batch 1 - the one slot; 0 is no conflict (the engine pins it to the mode's 1), and 1 is the pin itself
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(repeatable_sanitize({"repeatable": True}, ["--batch", "0"]), ["--batch", "0"])
            self.assertEqual(repeatable_sanitize({"repeatable": True}, ["--batch", "1"]), ["--batch", "1"])
        self.assertEqual(buf.getvalue(), "")

    def test_prefill_auto_becomes_fixed_and_said(self):
        for auto in ("auto", "auto:8192"):
            with self.subTest(auto=auto):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    out = repeatable_sanitize({"repeatable": True}, ["--prefill", auto])
                self.assertEqual(out, ["--prefill", REPEATABLE_PREFILL])
                self.assertIn(REPEATABLE_PREFILL, buf.getvalue())

    def test_fixed_prefill_kept(self):
        self.assertEqual(repeatable_sanitize({"repeatable": True}, ["--prefill", "4096"]),
                         ["--prefill", "4096"])

    def test_engine_args_end_to_end_setup_shaped(self):
        # a setup-shaped config: --prefill auto written by setup, "parallel" -> --batch, a hand --adapt-every 0 -
        # under the config key the engine gets --repeatable and none of the settings it would refuse
        cfg = {"args": ["--pack", "p", "--prefill", "auto", "--adapt-every", "0"], "repeatable": True,
               "parallel": 4}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            args = engine_args(cfg)
        self.assertIn("--repeatable", args)
        self.assertNotIn("--batch", args)
        self.assertNotIn("--adapt-every", args)
        self.assertEqual(args[args.index("--prefill") + 1], REPEATABLE_PREFILL)

    def test_engine_args_end_to_end_env_switch(self):
        cfg = {"args": ["--pack", "p", "--prefill", "auto"], "parallel": 4}
        with mock.patch.dict(os.environ, {"SAGUARO_REPEATABLE": "1"}):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                args = engine_args(cfg)
        self.assertIn("--repeatable", args)
        self.assertNotIn("--batch", args)
        self.assertEqual(args[args.index("--prefill") + 1], REPEATABLE_PREFILL)


if __name__ == "__main__":
    unittest.main()