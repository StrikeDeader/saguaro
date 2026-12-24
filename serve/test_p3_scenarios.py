"""serve/test_p3_scenarios.py - PLAN-p3-l1-scenarios step 2: the server-side P3 scenarios on saguaro-fake.

The plan's two server scenarios, each either pinned here or REFERENCED (the plan's own words for CTX-8:
"reference it, don't duplicate"):

  * the unloaded-model wait with the reason (MEM-9's unloaded clause, D-038; SCHED-11): the scenario
    itself is serve/test_unloaded_wait.py's (PLAN-p3-unloaded-wait's test - a request arrives while the
    model is unloaded and a foreign process holds the card, WAITS with heartbeats carrying the reason,
    no load is attempted while the game holds the memory, and the load starts by itself when it frees);
    this file REFERENCES that test through load_tests - it runs as part of this suite, not reimplemented.
    What is new here is the tie the scenario needs across the language boundary: the reason string the
    server's heartbeats carry (serve/server.py's CARD_IN_USE) IS the engine's wait-reason constant
    (runtime/mem's pressure.hpp, kWaitReasonCardInUse - pinned in C++ by runtime/tests/p3_scenarios_test.cpp's
    scenario 9): one string both halves must share, or the heartbeat and the engine's own reason drift.
  * CTX-8's three branches (an update that makes a config invalid: valid -> the update goes on as before;
    invalid + terminal -> show the shortfall and offer the three D-033 choices; invalid + unattended ->
    stop without asking): p3-update-check's tests (tools/test_update_check.py's UpdatePlanCheck) - also
    referenced through load_tests, not duplicated.

The engine's "game" wait reason (the game-pressure scenario's server half, SCHED-11's reason) is tied
here too: the header's kWaitReasonGame is "game", the cause/reason the pause lines carry - and routing a
pause line's reason to the heartbeat is serve/test_line_pause.py's, not repeated here.

CPU only: the referenced tests run against saguaro-fake / a fake install; this file's own test reads the
constants.  No GPU, no engine build.

    python -m unittest serve.test_p3_scenarios -v
"""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path[:0] = [str(ROOT)]

import serve.server as SV  # noqa: E402

PRESSURE_HPP = ROOT / "runtime" / "mem" / "include" / "saguaro" / "mem" / "pressure.hpp"


def _engine_reason(name):
    """The engine's wait-reason constant as written in runtime/mem's pressure.hpp - the C++ half of
    D-038's reason (what the constants DO is runtime/tests/p3_scenarios_test.cpp's scenario 9)."""
    match = re.search(r'%s\s*=\s*"([^"]*)"' % re.escape(name), PRESSURE_HPP.read_text(encoding="utf-8"))
    if match is None:
        raise AssertionError(f"{name} not found in {PRESSURE_HPP}")
    return match.group(1)


class P3ServerScenarios(unittest.TestCase):
    # @rule SCHED-11
    def test_the_wait_reasons_are_the_engine_ones(self):
        # D-038 / SCHED-11: the reason a request's heartbeats carry while the model is unloaded and a
        # foreign process holds the card is ONE string the two halves share - the server's CARD_IN_USE
        # and the engine's kWaitReasonCardInUse.  And the game-pressure wait's reason is the engine's
        # kWaitReasonGame ("game"), the cause/reason the pause lines carry.
        self.assertEqual(SV.CARD_IN_USE, _engine_reason("kWaitReasonCardInUse"),
                         "the server's wait reason is the engine's kWaitReasonCardInUse (D-038)")
        self.assertEqual(_engine_reason("kWaitReasonGame"), "game",
                         'the engine\'s game wait reason is "game" (SCHED-11: the reason the heartbeats carry)')


def load_tests(loader, tests, pattern):
    """The plan's step 2: the server-side scenarios, referenced - not duplicated (the plan's own words
    for CTX-8).  The unloaded-model wait's scenario test and CTX-8's three branch tests run as part of
    this suite, from the modules that own them."""
    tests.addTests(loader.loadTestsFromName(
        "serve.test_unloaded_wait.UnloadedWait."
        "test_a_request_waits_with_the_reason_and_the_load_starts_when_the_memory_frees"))
    for name in ("test_a_valid_config_updates_as_before",
                 "test_an_invalid_config_at_a_terminal_offers_the_three_choices_and_cancel_restores",
                 "test_an_invalid_config_unattended_stops_without_asking"):
        tests.addTests(loader.loadTestsFromName(f"tools.test_update_check.UpdatePlanCheck.{name}"))
    return tests


if __name__ == "__main__":
    unittest.main()