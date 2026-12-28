"""tools/test_planner_metal_lines.py - planner-metal-lines (Mac 12-19 01:01): the planner's text on Metal and
the gate's turn-3 helper, pinned at their sources.  CPU only.

Item 1 - the planner said "--max-context 262144 is guaranteed at load" while the Metal engine's own check said
"not guaranteed ... holds 205048 or less" (the Mac's own load printed both at once).  One yields: on Metal the
"guaranteed at load" sentence is the engine's load-time check's (metal-ctx-check-1311; metal_ctx_check,
ctx_check.h) - it judges on the window's unified-memory figures, what macOS can give now less the guard's
floor, which do not exist at the plan's point (the window comes up later) and which the plan's static pool
cannot back.  The plan prints its table and flags over-allocation as it always did; the sentence belongs to the
check that runs where its figures are.  One source of truth, called where it runs - the host_grow_room.hpp
pattern (paul-oom-140b6): the arithmetic lives in one pure header and the callers call it.

And the plan's Metal pool takes the arena footprint cap (D-046) as a fourth term: mac_facts.hpp's
footprint_cap - the SAME function window.cpp's kv_room caps the K/V by (called, not duplicated), read with the
window's own inputs (the file-cache floor from vm.vm_page_filecache_min, SAGUARO_METAL_LEAVE_SHARE when set).
The K/V grows into that footprint, so the plan cannot promise past what the engine itself holds under.  The
fixture parser's fifth metal figure is optional (0 = not read, the term does not bind): the fixtures as they
are keep their verdicts.

Item 2 - the load report named the Metal GPU "CUDA0" and its memory "VRAM" ("2 slot sessions on CUDA0
(5.45 GiB each)"): the device names and the memory words come from the backend - Metal: "GPU", "unified
memory"; CUDA/HIP keeps its card index and "VRAM" byte for byte.

    python -m unittest tools.test_planner_metal_lines -v      (from the checkout)
"""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PlannerMetalLinesPins(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # main() and its load half
        cls.src = "".join((ROOT / p).read_text(encoding="utf-8") for p in
                          ("models/qfn/qfn_engine.cpp", "engines/qfn/src/program/load_helpers.cpp",
                           "engines/qfn/src/program/generate.cpp"))
        cls.planner = (ROOT / "runtime/mem/include/saguaro/mem/planner.hpp").read_text(encoding="utf-8")
        cls.cpp_test = (ROOT / "tests/mem_planner_test.cpp").read_text(encoding="utf-8")

    # ---- item 1: the planner's guaranteed line yields on Metal --------------------------------------

    def test_the_planners_guaranteed_line_is_cuda_hip_only(self):
        """pin: the plan block's "guaranteed at load" sentence sits under #if !defined(SAGUARO_GPU_METAL) -
        on Metal the load-time context check (metal-ctx-check-1311) is the one source of that line, and the
        plan prints its table and its over-allocated foot as it always did."""
        self.assertIn("guaranteed_line(r)", self.src)
        block = self.src.split(
            "if (strata::core::load_verdict(r) == strata::core::LoadVerdict::kValid && !r.pin_failed) {")[1]
        # the plan block's FIRST backend guard is the guaranteed line's (the table prints for every backend)
        guarded, rest = block.split("#if !defined(SAGUARO_GPU_METAL)")[1].split("#else")
        self.assertIn("guaranteed_line(r)", guarded)             # (the CUDA/HIP arm keeps the line)
        self.assertIn("#endif", rest)
        # the Metal arm says why: the check below is the source, the plan's pool cannot back the sentence
        self.assertIn("metal_ctx_check", rest.split("#endif")[0])
        self.assertIn("guaranteed at", rest.split("#endif")[0])
        # the plan table and the over-allocated flag are untouched by the guard
        self.assertIn("saguaro::mem::to_string(r)", block)
        self.assertIn('protocol_printf("INFO over_allocated=0\\n");', block)

    def test_the_metal_check_stays_the_loads_guarantee_line(self):
        """pin: the Metal engine's check keeps printing the load's "guaranteed at load" / "not guaranteed"
        lines (the source of truth item 1 points at) - untouched, under SAGUARO_GPU_METAL."""
        self.assertIn("const strata::metal_engine::CtxCheckVerdict gd = strata::metal_engine::metal_ctx_check(cf);",
                      self.src)
        self.assertIn("saguaro generate: WARNING: the configured --max-context %lld is not guaranteed at load: %s - ",
                      self.src)

    # ---- item 1: the arena footprint cap is the planner's Metal input -------------------------------

    def test_the_planner_takes_the_footprint_cap_as_a_metal_term(self):
        """pin (D-046): MetalFacts carries footprint_cap_bytes (0 = not read, the term does not bind), the
        unified capacity is its min beside the pool, the working set and the wired limit, and the fixture
        parser reads the optional fifth metal figure."""
        self.assertIn("uint64_t footprint_cap_bytes = 0;", self.planner)
        self.assertIn("if (m.footprint_cap_bytes) cap = std::min(cap, m.footprint_cap_bytes);", self.planner)
        self.assertIn("if (fields >> fcap) m.footprint_cap_bytes = fcap;", self.planner)
        self.assertIn("the engine's footprint cap", self.planner)   # (the table's line names the term)

    def test_the_probe_calls_the_engines_own_footprint_cap(self):
        """pin: probe_metal_facts fills the cap by CALLING mac_facts.hpp's footprint_cap - the same function
        window.cpp's kv_room caps the K/V by (the planner-metal-lines rule: do not duplicate the arithmetic,
        call it) - with the window's own inputs: the working set, the file-cache floor read from
        vm.vm_page_filecache_min, SAGUARO_METAL_LEAVE_SHARE when set."""
        probe = self.src.split("bool probe_metal_facts(saguaro::mem::MachineFacts& facts) {")[1] \
                        .split("facts.metal = m;")[0]
        self.assertIn("am.working_set = (double) total_b;", probe)
        # the file-cache floor through MU-5's one sampler (mac_memory.hpp), the reader window.cpp calls too
        self.assertIn("am.filecache_min = (double) saguaro::mem::mac_filecache_min_bytes();", probe)
        sampler = (ROOT / "runtime/mem/platform/mac/mac_memory.hpp").read_text(encoding="utf-8") \
            .split("inline uint64_t mac_filecache_min_bytes() {")[1].split("\n}")[0]
        self.assertIn('sysctlbyname("vm.vm_page_filecache_min"', sampler)
        self.assertIn("SAGUARO_METAL_LEAVE_SHARE", probe)
        self.assertIn("m.footprint_cap_bytes = (uint64_t) saguaro::mem::footprint_cap(am);", probe)

    def test_the_cpu_test_pins_the_cap(self):
        """pin: the planner's CPU test carries the cap - it binds, it does not bind when unread, and the
        fixture parser takes the optional figure and its absence."""
        self.assertIn("m.footprint_cap_bytes = 77 * GiB;", self.cpp_test)
        self.assertIn("CHECK(r.unified_capacity == 77 * GiB);", self.cpp_test)
        self.assertIn("CHECK(plan(f, d, c).unified_capacity == 96 * GiB);", self.cpp_test)
        self.assertIn("f4.metal->footprint_cap_bytes == 0", self.cpp_test)
        self.assertIn("f5.metal->footprint_cap_bytes == 26000000000ull", self.cpp_test)

    # ---- item 2: the backend's own words for its device and its memory ------------------------------

    def test_the_backend_naming_helper(self):
        """pin: the helper the load report's lines take their device names and memory words from - Metal:
        "GPU" (no card index) and "unified memory"; CUDA/HIP: "CUDA<index>" and "VRAM", as before."""
        self.assertIn("const char* backend_mem_word() { return \"unified memory\"; }", self.src)
        self.assertIn('std::string backend_device_name(int dev) { (void) dev; return "GPU"; }', self.src)
        self.assertIn('const char* backend_mem_word() { return "VRAM"; }', self.src)
        self.assertIn('std::string backend_device_name(int dev) { return "CUDA" + std::to_string(dev); }', self.src)

    def test_the_load_report_lines_take_their_words_from_the_backend(self):
        """pin: the --batch slot report's lines (the block the Mac's load printed "2 slot sessions on CUDA0
        (5.45 GiB each)" from) name the device and the memory through the helper - no hardcoded CUDA%d /
        CUDA0 / VRAM left in the lines Metal prints (the elastic-mode-2 lines stay CUDA's: Metal runs mode
        0/1 and never prints them)."""
        self.assertIn('"saguaro generate: --batch: %d slot sessions on %s (%.2f GiB each); %.2f GiB free\\n"', self.src)
        self.assertIn("backend_device_name(dev).c_str(),", self.src)
        self.assertIn("does not fit on %s ", self.src)
        self.assertIn("lean slots on %s (sequence state only", self.src)
        self.assertIn("the slot sessions take %.2f GiB of %s on %s that the ", self.src)
        self.assertIn("backend_mem_word(), backend_device_name(0).c_str());", self.src)
        self.assertIn("of %s free for the expert cache\\n", self.src)
        # the block's own lines carry no hardcoded card name or memory word any more
        block = self.src.split("uint64_t slot_bytes0 = 0, slot_budget0 = 0;")[1] \
                        .split("// PLAN-solo-loop-removal step 3:")[0]
        for ln in block.splitlines():
            if "fprintf" in ln or ln.strip().startswith('"'):
                self.assertNotIn("CUDA0", ln)
                self.assertNotIn("of VRAM", ln)

    def test_the_plan_tables_memory_word_comes_from_the_backend(self):
        """pin: the plan table (the report the load prints on every backend) takes the memory word from the
        plan's own unified flag - the Apple table says "unified memory", the card tables keep "VRAM" byte for
        byte; the JSON's keys are the machine-readable form's (P3's --update reads them) and stay."""
        self.assertIn('(r.unified ? "unified memory window " : "VRAM window ")', self.planner)
        self.assertIn('(r.unified ? "unified memory " : "VRAM ")', self.planner)
        self.assertIn('\\"vram_bytes\\"', self.planner)   # (to_json keeps its key)
        # and the CPU test carries both arms
        self.assertIn('CHECK(to_string(r).find("unified memory window") != std::string::npos);', self.cpp_test)
        self.assertIn('CHECK(to_string(r).find("VRAM") == std::string::npos);', self.cpp_test)
        self.assertIn('CHECK(to_string(r).find("VRAM window") != std::string::npos);', self.cpp_test)


if __name__ == "__main__":
    unittest.main()