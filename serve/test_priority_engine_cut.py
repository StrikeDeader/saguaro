"""P4 (SAGUARO_PRIORITY_READS): the engine's half of priority reads, host-compiled and run (CPU only, no engine
build; tools/engine_lines.py).  The driver sends the request's queue level as prio=<0|1|2> on its BGEN only with
the switch on; the engine's own read scheduling then cuts a low or normal read for a queued high admission
(adm_find_cut: BRA 0 yield kept=<n>, the driver sends it again and it goes on in its slot) and a high read never
gives way (adm_find_short).  No prio= key - the switch off - leaves both exactly as before.  The end-to-end
scheduling is serve/test_saguaro_fake.py's priority tests (the driver against models/fake's stand-in).

    python -m unittest serve.test_priority_engine_cut -v
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path[:0] = [str(ROOT)]

from tools import engine_lines

GEN = ROOT / "engines/qfn/src/program/generate.cpp"
ADM = ROOT / "engines/qfn/include/saguaro_qfn/serve/admission_parse.hpp"


class PrioParse(unittest.TestCase):
    def test_adm_parse_reads_the_prio_key(self):
        if engine_lines.compiler() is None:
            self.skipTest("a host C++ compiler is needed")
        adm = ADM.read_text(encoding="utf-8")
        end = 'else if (key == "turbo_drop"'
        branch = engine_lines.between(adm, 'else if (key == "prio")', end)[:-len(end)]
        fixture = r'''
#include <cstdio>
#include <cstdlib>
#include <string>
struct AdmReq { int prio = -1; };
int main() {
    const struct { const char* val; int want; } cases[] = {{"0", 0}, {"1", 1}, {"2", 2}, {"3", -1}, {"-1", -1}};
    for (const auto& c : cases) {
        AdmReq r;
        const std::string key = "prio";
        const char* val = c.val;
        if (key == "cvec") {
        }
        BRANCH
        if (r.prio != c.want) { std::printf("FAIL %s -> %d\n", c.val, r.prio); return 1; }
    }
    AdmReq r;   // no prio= key (the switch off): none
    if (r.prio != -1) return 1;
    std::printf("ok\n");
    return 0;
}
'''.replace("BRANCH", branch)
        run = engine_lines.run_fixture(fixture)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.splitlines(), ["ok"], run.stdout)

    def test_adm_decide_books_the_queued_level(self):
        adm = ADM.read_text(encoding="utf-8")
        decide = engine_lines.between(adm, "bool adm_decide(", "bool adm_take(")
        self.assertIn("st.adm_queued_prio[(size_t) r.slot] = r.prio;", decide)


class PrioCut(unittest.TestCase):
    def test_the_cut_and_the_give_way(self):
        """generate.cpp's adm_find_short / adm_find_cut, run over a stand-in queue: `\\x01BGEN <slot> ...` lines
        are admissions decided and queued (adm_decide's mark)."""
        if engine_lines.compiler() is None:
            self.skipTest("a host C++ compiler is needed")
        src = GEN.read_text(encoding="utf-8")
        lambdas = engine_lines.between(src, "auto adm_find_short = [&]", "std::function<bool()> adm_quiet;")
        fixture = r'''
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <vector>
struct BSlot {};
int main() {
    std::vector<BSlot> bs(3);
    std::deque<std::string> in_lines;
    std::vector<char> adm_cancel(3, 0);
    std::vector<int64_t> adm_queued_len(3, 0);
    std::vector<int> adm_queued_prio(3, -1);
    std::string adm_short;
    LAMBDAS
    int fails = 0;
    auto expect = [&](bool got, bool want, const char* what) {
        if (got != want) { std::printf("FAIL %s\n", what); ++fails; }
    };
    // a 3000-token high admission queued into a read with 4000 left: not under half (#656 stays quiet)
    in_lines.push_back("\x01" "BGEN 1 8 prio=2 1,2,3");
    adm_queued_len[1] = 3000;
    adm_queued_prio[1] = 2;
    expect(adm_find_short(4000, 1), false, "#656 quiet for the longer high one");
    expect(adm_find_cut(1), true, "a normal read is cut for a queued high one");
    expect(adm_find_cut(0), true, "a low read is cut for a queued high one");
    expect(adm_find_cut(2), false, "a high read is never cut");
    expect(adm_find_cut(-1), false, "no prio= (the switch off): never cut");
    adm_cancel[1] = 1;
    expect(adm_find_cut(1), false, "a cancelled admission cuts nothing");
    adm_cancel[1] = 0;
    adm_queued_prio[1] = 1;
    expect(adm_find_cut(0), false, "a low read is not cut for a normal one");
    // an undecided line (no mark) is not an admission yet
    in_lines.clear();
    in_lines.push_back("BGEN 8 prio=2 1,2,3");
    expect(adm_find_cut(1), false, "an undecided line cuts nothing");
    // #656: a shorter one goes first - except into a high read
    in_lines.clear();
    in_lines.push_back("\x01" "BGEN 2 8 1,2,3");
    adm_queued_len[2] = 200;
    expect(adm_find_short(4000, 2), false, "a high read never gives way");
    expect(adm_short.empty(), true, "nothing taken out of line for a high read");
    expect(adm_find_short(4000, -1), true, "no prio=: #656 as before");
    expect(adm_short == "BGEN 2 8 1,2,3", true, "the shorter one taken out of line");
    if (fails) return 1;
    std::printf("ok\n");
    return 0;
}
'''.replace("LAMBDAS", lambdas)
        run = engine_lines.run_fixture(fixture)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertEqual(run.stdout.splitlines(), ["ok"], run.stdout)

    def test_a_cut_read_says_yield(self):
        """The cut read's BRA 0 says yield (the driver sends it again); a BSTOP's still says cancel."""
        src = GEN.read_text(encoding="utf-8")
        read = engine_lines.between(src, "auto adm_read = [&](AdmJob& j) -> AdmEnd {", "return AdmEnd::paused;")
        self.assertIn('prio_cut ? "yield" : "cancel"', read)
        self.assertIn("adm_find_cut(j.r.prio)", read)
        self.assertIn("adm_find_short(n - 1 - adm_at.load(), j.r.prio)", read)


if __name__ == "__main__":
    unittest.main()
