"""PLAN-slot-cvec-honour (takeover-dead-code review F1): a request's cvec=0 is honoured again in batch
slots.  The server has always carried the key (sampling_keys' projection_key rides the BGEN/BGENI line -
pinned end to end by test_lone_in_main's EveryRequestIsABgen.test_the_projection_key_rides_the_bgen);
this module pins the engine half on CPU:

- the parse: adm_parse's cvec=0|1 branch, host-compiled and run (tools/engine_lines.py) - a loaded vector
  keeps the request's 0, an engine without one reads every request as on (the state its conversations were
  all read with, as the main path's want_cvec does), and a request with no key keeps the default (on);
- the GEN/GENI refusal branch, host-compiled and run (slot-cvec-honour review nit 2: the parse pin above
  anchors on the BGEN path - BGEN/BGENI's cvec key; this is the other half's refusal, generate.cpp's):
  while a vector-off request runs the flag is that request's alone, so a GEN/GENI line is refused with
  its ERR GEN line and not processed; with no vector-off request the branch does not fire, and a BGEN
  line never matches it;
- the start-up note that said a cvec=0 is ignored is gone, and the reservation's toggle is in the source
  (the flag's off-on behaviour itself needs a loaded vector and a card - listed in the REPORT as owed).

    python -m unittest serve.test_slot_cvec -v
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path[:0] = [str(ROOT)]

from tools import engine_lines


class SlotCvecParse(unittest.TestCase):
    def test_adm_parse_reads_the_cvec_key(self):
        """The engine's own parse, host-compiled and run (CPU only, no engine build): the branch of
        adm_parse's key loop that reads cvec=0|1 into the request's state."""
        if engine_lines.compiler() is None:
            self.skipTest("a host C++ compiler is needed")
        src = (ROOT / "engines/qfn/src/program/generate.cpp").read_text(encoding="utf-8")
        # (int-14l: p4-unit-15 moved adm_parse / adm_decide to saguaro_qfn/serve/admission_parse.hpp)
        adm = (ROOT / "engines/qfn/include/saguaro_qfn/serve/admission_parse.hpp").read_text(encoding="utf-8")
        # (the line's own start: engine_lines.line_with extracts from the anchor on)
        line = engine_lines.line_with(adm, 'else if (key == "cvec") r.cvec')
        fixture = r'''
#include <cstdio>
#include <cstdlib>
#include <string>
namespace strata::kernels {
bool g_loaded = true;
struct Cvec { bool loaded() const { return g_loaded; } };
const Cvec& cvec() { static Cvec c; return c; }
}
struct AdmReq { bool cvec = true; };
int main() {
    const struct { bool loaded; const char* val; bool want; } cases[] = {
        {true, "0", false}, {true, "1", true}, {true, "3", true}, {true, "x", false},
        {false, "0", true}, {false, "1", true}, {false, "x", true},
    };
    // (a value that is not a non-zero number reads as atoi's 0 - off on a loaded vector, as the main
    //  path's req_cvec != 0 reads it; the driver only ever sends 0 or 1)
    for (const auto& c : cases) {
        strata::kernels::g_loaded = c.loaded;
        AdmReq r;
        const std::string key = "cvec";
        const char* val = c.val;
        if (key == "logit_bias") {   // (the chain's first branch; the engine's own line follows it)
        }
        LINE
        if (r.cvec != c.want) { std::printf("FAIL loaded=%d val=%s got=%d\n", (int) c.loaded, c.val, (int) r.cvec); return 1; }
    }
    strata::kernels::g_loaded = true;
    AdmReq r;   // a request with no cvec key: the parse's default (on), untouched
    if (!r.cvec) { std::printf("FAIL default\n"); return 1; }
    std::printf("ok\n");
    return 0;
}
'''.replace("LINE", line)
        run = engine_lines.run_fixture(fixture)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.splitlines(), ["ok"], run.stdout)

    def test_the_gen_refusal_branch(self):
        """The engine's own GEN/GENI refusal branch, host-compiled and run (CPU only, no engine build):
        while a vector-off request runs (cvec_off_b >= 0) a GEN/GENI line is refused with its ERR GEN
        line and not processed - the measurement is not run beside the reserved request.  With no
        vector-off request running the branch does not fire, and a BGEN line never matches it (the BGEN
        half's own refusal is the branch above this one; its cvec key's parse is pinned by
        test_adm_parse_reads_the_cvec_key).  The statements are generate.cpp's own, extracted by the
        branch's unique guard; the fixture's `continue` binds to the case loop exactly as the engine's
        binds to the serve loop's next line read."""
        if engine_lines.compiler() is None:
            self.skipTest("a host C++ compiler is needed")
        src = (ROOT / "engines/qfn/src/program/generate.cpp").read_text(encoding="utf-8")
        guard = 'if (cvec_off_b >= 0 && (line.rfind("GEN ", 0) == 0 || line.rfind("GENI ", 0) == 0)) {'
        self.assertEqual(src.count(guard), 1, "the GEN/GENI refusal branch's guard is not unique")
        stmts = engine_lines.between(src, guard, "                continue;\n            }")
        if "ERR GEN" not in stmts:
            raise AssertionError("the extracted branch lost the ERR GEN line - the anchors drifted")
        fixture = r'''
#include <cstdarg>
#include <cstdio>
#include <string>
namespace strata { namespace platform {
void protocol_printf(const char* fmt, ...) {   // (the protocol fd's writer, stood in for by stdout: the format and its args are the engine's own)
    va_list ap; va_start(ap, fmt); vprintf(fmt, ap); va_end(ap);
} } }
static int cvec_off_b;   // (the engine's reserved slot: -1 while no vector-off request runs)
struct Case { int off; const char* line; };
int main() {
    const Case cases[] = {
        {3, "GEN 1 1,2"},        // (a vector-off request runs: the measurement is refused)
        {3, "GENI 1 f 1,2"},     // (the picture line too)
        {-1, "GEN 1 1,2"},       // (nothing reserved: the branch does not fire)
        {-1, "BGEN 0 8 1,2"},    // (BGEN is not GEN's prefix)
        {3, "BGEN 0 8 1,2"},     // (and not this branch's even while one runs)
    };
    for (int i = 0; i < (int) (sizeof cases / sizeof cases[0]); ++i) {
        cvec_off_b = cases[i].off;
        const std::string line = cases[i].line;
        std::printf("CASE %d\n", i);
        STMTS
        std::printf("PROCESSED %d\n", i);
    }
    return 0;
}
'''.replace("STMTS", stmts)
        run = engine_lines.run_fixture(fixture)
        self.assertEqual(run.returncode, 0, run.stderr)
        err = "ERR GEN: the engine is running a request without its control vector"
        self.assertEqual(
            run.stdout.splitlines(),
            ["CASE 0", err, "CASE 1", err,
             "CASE 2", "PROCESSED 2", "CASE 3", "PROCESSED 3", "CASE 4", "PROCESSED 4"],
            run.stdout)

    def test_the_start_up_note_is_gone_and_the_toggle_is_in(self):
        """The engine no longer says a request's cvec=0 is ignored at start-up (the plan drops the note),
        and the reservation's flag toggle is in the admission's read (the exclusivity itself - the flag off
        for a reserved request's read and decode, every other request refused while it runs - needs a loaded
        vector and a card; the REPORT lists the card checks)."""
        src = (ROOT / "engines/qfn/src/program/generate.cpp").read_text(encoding="utf-8")
        # (int-14l: p4-unit-15 moved adm_parse / adm_decide to saguaro_qfn/serve/admission_parse.hpp)
        adm = (ROOT / "engines/qfn/include/saguaro_qfn/serve/admission_parse.hpp").read_text(encoding="utf-8")
        self.assertNotIn("the control vector stays on for the slots' requests", src)
        self.assertIn("if (b == cvec_off_b) strata::kernels::cvec_set_enabled(false);", src)
        self.assertIn("auto cvec_release = [&](int b) {", src)
        # the reservation: adm_decide takes the engine for a cvec=0 request only while it is quiet
        self.assertIn("direct = st.cvec_off_b < 0 && st.cvec_quiet();", adm)   # (the moved adm_decide reads the state)


if __name__ == "__main__":
    unittest.main()