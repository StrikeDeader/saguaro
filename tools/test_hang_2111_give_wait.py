"""tools/test_hang_2111_give_wait.py - hang-2111 follow-up 1: the host K/V give-way picks another victim or
waits while a request that will need host room right after is queued for the conversation.

The production stop (mangonel 12-19 21:10:43-21:11:45, v1.3.12): slot 2's idle 258K conversation gave way
under SAGUARO_ELASTIC_IDLE (15.1 s of host K/V release), and the conversation's own request came back seconds
later and was re-pinned from zero (11 steps at ~69 MiB/s, 41.9 s) - the give-back then the re-pin was pure
waste.  The rule lives in engines/qfn/include/saguaro_qfn/program/host_give_wait.hpp (host_give_pick: a queued
conversation is never the victim; -1 means wait) and is pinned here, from the source:

  * ram_reclaim's victim pick goes through host_give_pick, with `queued` the slot's admission state;
  * eidle_tick's give-back loop re-checks each victim before its give-back runs (a request queued while an
    earlier victim's give-back ran keeps the victim - the give-way waits).

    python -m unittest tools.test_hang_2111_give_wait -v
"""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "engines" / "qfn" / "src" / "program" / "generate.cpp"
HEADER = ROOT / "engines" / "qfn" / "include" / "saguaro_qfn" / "program" / "host_give_wait.hpp"


def _body(text: str, start: str, end: str) -> str:
    i = text.index(start)
    j = text.index(end, i + len(start))
    return text[i:j]


class TheHeaderCarriesTheRule(unittest.TestCase):
    def test_pick_excludes_the_queued(self):
        text = HEADER.read_text(encoding="utf-8")
        body = _body(text, "inline int host_give_pick(", "}  // namespace")
        # a queued conversation is never the victim; the coldest clean holder goes first; -1 means wait
        self.assertIn("c[b].queued", body)
        self.assertIn("c[b].t0 < c[j].t0", body)
        self.assertIn("return j;", body)


class RamReclaimPicksThroughHostGiveWait(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = GEN.read_text(encoding="utf-8")
        cls.pick = _body(cls.gen, "h.pick = [&](bool own, bool unsaved) {", "h.park = [&](int j, bool unsaved)")

    def test_the_pick_is_host_give_picks(self):
        self.assertIn("strata::program::host_give_pick(cc, keep)", self.pick)
        self.assertIn("std::vector<strata::program::HostGiveCand> cc(bs.size())", self.pick)

    def test_queued_is_the_slots_admission_state(self):
        # the same flags the old busy set carried, now the pick's own exclusion
        for flag in ("adm_queued[(size_t) b]", "adm_paused[(size_t) b]", "adm_reading == b",
                     "adm_stop_of[(size_t) b] != nullptr"):
            self.assertIn(flag, self.pick)
        self.assertIn("cc[(size_t) b].queued =", self.pick)
        # the in-use set minus the admission state stays the busy exclusion
        self.assertIn("cc[(size_t) b].busy = sl.active || sl.reading || sl.partial ||", self.pick)


class EidleTickReChecksBeforeGivingBack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = GEN.read_text(encoding="utf-8")
        # the give-back loop: from the due loop's start to the persist_slot call that gives the slot back
        cls.loop = _body(cls.gen, "for (const int b : due) {", '/*ram=*/true, /*light=*/false, /*turn=*/false, /*eidle=*/true, &skip))')

    def test_the_victim_is_re_checked(self):
        # a request queued while an earlier victim's give-back ran keeps this victim (the give-way waits)
        for flag in ("adm_queued[(size_t) b]", "adm_paused[(size_t) b]", "adm_reading == b",
                     "adm_stop_of[(size_t) b] != nullptr"):
            self.assertIn(flag, self.loop)
        self.assertIn("eidle_seen[(size_t) b].since = now;", self.loop)
        self.assertIn("continue;", self.loop)
        # the re-check comes before the give-back starts (persist_slot)
        self.assertLess(self.loop.index("adm_queued[(size_t) b]"), self.loop.index("persist_slot(b,"))

    def test_the_include_is_there(self):
        self.assertIn('#include "saguaro_qfn/program/host_give_wait.hpp"', self.gen)


if __name__ == "__main__":
    unittest.main()