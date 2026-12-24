"""tools/test_vmm_remap_bench.py - the P2.5 remap-binding micro-benchmark's source contract, CPU only: no
toolkit, no GPU, nothing run.  The tool (tools/bench/vmm_remap_bench.cu) is built and run on the card hosts
(tools/bench/README.md); what this pins here is what a worktree run CAN verify:

  * the HIP build's name contract - every cuda* name the file compiles under MAYA_USE_HIP has a mapping in
    include/saguaro/hip_compat (check_hip_compat.py's own scans, pointed at the file: its folder is outside the
    repo-wide scan's src/include/tests), no void* arithmetic (G12), no inline PTX, no CUDA-only header, no
    clock64() outside a CUDA branch (ROCm has none - the spin is wall_clock64()*10 under MAYA_USE_HIP);
  * the bars are section 20's, untuned, and the defaults are the plan's: the five granule counts, the four
    pointer-table row counts, 200 reps after 20 warm-ups, 1000 flips, the 5 ms / 1.02x / 1 ms / 1.05x /
    63 us / 10-iteration constants;
  * the items exist and hang together: every kernel the source launches has a __global__ definition, the
    verdict is REMAP or POINTER-TABLE with reasons, the CSV writer is there, and the self-test is the
    adopted shape (PLAN-p25-merge): step 1 IS the engine's shared core
    (binding_selftest_map_checksum_unmap, included from binding_selftest_core.hpp), step 2 keeps the
    bench's richer on-card steps around it (captured-graph replay, kernel-side checksum, --selftest-n);
  * the README carries the exact per-host commands (mangonel sm_75 + the sm_61 build, Paul GPU 1,
    mortar gfx1201 through the compat header, Windows later) and its flags match the source's.

    python -m unittest tools.test_vmm_remap_bench -v
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import check_hip_compat as C  # noqa: E402

TOOL = REPO / "tools" / "bench" / "vmm_remap_bench.cu"
README = REPO / "tools" / "bench" / "README.md"


def source() -> str:
    return TOOL.read_text(encoding="utf-8")


def stripped() -> str:
    return C.strip_comments_and_strings(source())


class HipCompat(unittest.TestCase):
    """check_hip_compat's scans over the tool: the AMD build compiles it through include/saguaro/hip_compat."""

    def test_every_cuda_name_the_hip_build_compiles_is_mapped(self):
        have = C.mapped_names(REPO / "include" / "saguaro" / "hip_compat")
        bad = []
        for no, line in C.hip_lines(stripped()):
            for name in C.NAME.findall(line):
                if name not in have:
                    bad.append((no, name, line.strip()))
        self.assertEqual(bad, [], "\n".join(f"{no}: {name} - {line}" for no, name, line in bad))

    def test_no_void_pointer_arithmetic(self):
        # (G12: ROCm's clang errors on arithmetic on a void* where nvcc takes the GNU extension)
        bad = [(no, line.strip()) for no, line in C.hip_lines(stripped()) if C.VOID_ARITH.search(line)]
        self.assertEqual(bad, [])

    def test_no_inline_ptx_in_the_amd_device_pass(self):
        bad = []
        for defs in C.HIP_DEVICE.values():
            for no, line in C.device_lines(stripped(), defs):
                if C.ASM.search(line):
                    bad.append(no)
        self.assertEqual(bad, [])

    def test_no_cuda_only_header_on_a_hip_line(self):
        bad = [(no, m.group(1)) for no, line in C.hip_lines(stripped()) if (m := C.HEADER.search(line))]
        self.assertEqual(bad, [])

    def test_no_clock64_outside_a_cuda_branch(self):
        # (M1: ROCm's HIP has no clock64(); the busy kernel's spin is wall_clock64()*10 - the constant 100 MHz
        # wall clock - under MAYA_USE_HIP, clock64() only in the CUDA branch.  \b keeps wall_clock64 out.)
        bad = [(no, line.strip()) for no, line in C.hip_lines(stripped()) if re.search(r"\bclock64\b", line)]
        self.assertEqual(bad, [], "\n".join(f"{no}: {line}" for no, line in bad))
        self.assertIn("wall_clock64", source(), "the HIP spin tick is missing - the AMD build has no timer")


class BarsAndDefaults(unittest.TestCase):
    """section 20's constants and the plan's defaults, verbatim in the source."""

    def test_the_bars_are_section_20s(self):
        s = source()
        self.assertRegex(s, r"BIND_BAR_MS\s*=\s*5\.0;")
        self.assertRegex(s, r"CONTENTION_RATIO\s*=\s*1\.02;")
        self.assertRegex(s, r"CONTENTION_GAP_MS\s*=\s*1\.0;")
        self.assertRegex(s, r"FIRST_TOUCH_RATIO\s*=\s*1\.05;")
        self.assertRegex(s, r"FLIPS\s*=\s*1000;")
        self.assertRegex(s, r"FALLBACK_BAR_US\s*=\s*63\.0;")
        self.assertRegex(s, r"SELFTEST_ITERS\s*=\s*10;")

    def test_item_1s_granule_counts(self):
        self.assertRegex(source(), r"NS\[\]\s*=\s*\{16,\s*64,\s*280,\s*1024,\s*4096\};")

    def test_the_defaults_are_the_plan_s(self):
        s = source()
        self.assertRegex(s, r"int reps = 200;")
        self.assertRegex(s, r"int warmup = 20;")
        self.assertRegex(s, r"int graph_n = 280;")
        self.assertRegex(s, r"int item2_n = 280;")
        self.assertRegex(s, r"double item2_busy_ms = 50\.0;")
        self.assertRegex(s, r"std::vector<int> rows = \{1, 4, 8, 32\};")
        self.assertRegex(s, r"int selftest_n = 64;")


class Structure(unittest.TestCase):
    """the tool's shape: the items, the kernels, the verdict, the CSV, the self-test."""

    def test_every_launched_kernel_has_a_definition(self):
        s = source()
        defs = set(re.findall(r"__global__\s+void\s+(\w+)\s*\(", s))
        launched = set(re.findall(r"(\w+)\s*<<<", s))
        self.assertTrue(launched, "no kernel launches found - the source changed shape")
        self.assertEqual(launched - defs, set(), "launched but never defined")

    def test_the_items_are_there(self):
        s = source()
        for marker in ("void item1()", "void item2(", "int item3(", "double item4()", "PtrResult item5()",
                       "void item5a()", "static int selftest(", "static void write_csv(", "int main("):
            self.assertIn(marker, s, f"missing: {marker}")

    def test_the_verdict_is_remap_or_pointer_table_with_reasons(self):
        s = source()
        self.assertIn('VERDICT: %s', s)
        self.assertIn('"REMAP"', s)
        self.assertIn('"POINTER-TABLE"', s)
        self.assertIn("reasons:", s)

    def test_the_self_test_adopted_the_shared_core(self):
        # (PLAN-p25-merge: the bench's selftest() calls the engine's shared core for the map/checksum/
        # unmap loop - inheriting its device pin + fail-fast - and keeps the richer on-card steps around
        # it; the old hand-rolled 10-iteration copy of the loop is gone)
        s = source()
        self.assertIn('#include "saguaro/mem/binding_selftest_core.hpp"', s)
        self.assertIn("saguaro::mem::binding_selftest_map_checksum_unmap(", s)
        self.assertRegex(s, r"SELFTEST_ITERS")
        # the richer on-card steps are still there, as step 2 around the core
        for step in ("vmm_map", "cudaGraphLaunch", "vmm_unmap", "--selftest-n"):
            self.assertIn(step, s)
        # and the old fused loop (its per-iteration print) is gone - the core is the only loop
        self.assertNotIn("self-test it=%d/%d OK", s)

    def test_the_cuda_branch_resolves_the_driver_calls_by_name(self):
        # (no libcuda link: the engines' pattern - src/ling/ling_vmm.hpp)
        s = source()
        self.assertIn("cudaGetDriverEntryPointByVersion", s)
        for name in ("cuMemAddressReserve", "cuMemCreate", "cuMemMap", "cuMemUnmap", "cuMemSetAccess",
                     "cuMemGetAllocationGranularity"):
            self.assertIn(f'"{name}"', s)

    def test_the_hip_branch_uses_rocmon_own_vmm_api(self):
        s = source()
        for name in ("hipMemAddressReserve", "hipMemCreate", "hipMemMap", "hipMemUnmap", "hipMemSetAccess",
                     "hipMemGetAllocationGranularity"):
            self.assertIn(name, s)

    def test_the_p99_and_median_helpers_are_the_ninth_percentile_and_the_middle(self):
        s = source()
        self.assertIn("0.99", s)          # p99
        self.assertIn("nth_element", s)   # median / percentile selection


class Readme(unittest.TestCase):
    """the README carries the exact per-host commands, and its flags match the source."""

    def setUp(self):
        self.readme = README.read_text(encoding="utf-8")

    def test_mangonel_builds_sm_75_and_sm_61(self):
        self.assertIn("-arch=sm_75", self.readme)
        self.assertIn("-arch=sm_61", self.readme)
        self.assertIn("CUDA 13 dropped Pascal", self.readme)   # why the sm_61 build needs the 12.x toolkit

    def test_mangonel_runs_both_sockets(self):
        self.assertIn("--device 0 --csv scratch/vmm_remap_mangonel_cuda0.csv", self.readme)
        self.assertIn("--device 2 --csv scratch/vmm_remap_mangonel_cuda2.csv", self.readme)

    def test_paul_runs_gpu_1_only(self):
        self.assertIn("--device 1 --csv scratch/vmm_remap_paul_p40.csv", self.readme)
        self.assertIn("GPU 1 only, idle only", self.readme)

    def test_mortar_builds_through_the_compat_header(self):
        self.assertIn("--offload-arch=gfx1201", self.readme)
        self.assertIn("-DMAYA_USE_HIP=1", self.readme)
        self.assertIn("-Iinclude/saguaro", self.readme)
        self.assertIn("--device 0 --csv scratch/vmm_remap_mortar.csv", self.readme)

    def test_the_builds_carry_the_shared_core(self):
        # (the adoption compiles the engine's VMM layer + the core's includes into the tool: the two
        # include roots and vmm.cpp on every build command; -DSAGUARO_USE_HIP=1 + the hip_compat include
        # root select vmm.cpp's HIP branch and land its <cuda_runtime.h> on the compat layer)
        self.assertIn("engines/qfn/src/core/vmm.cpp", self.readme)
        self.assertIn("-Iengines/qfn/include", self.readme)
        self.assertIn("-Iruntime/mem/include", self.readme)
        self.assertIn("-DSAGUARO_USE_HIP=1", self.readme)
        self.assertIn("-Iinclude/saguaro/hip_compat", self.readme)

    def test_windows_is_later_by_rule(self):
        self.assertIn("pointer tables by rule", self.readme)
        self.assertIn("PERF-7", self.readme)

    def test_the_host_rules_are_carried(self):
        self.assertIn("llm-gpu-clocks lock", self.readme)      # mangonel's clock lock (PERF-6)
        self.assertIn("/tmp/gpu-status", self.readme)          # the CLAIM line
        self.assertIn("40 minutes", self.readme)

    def test_the_source_header_matches_the_readme_commands(self):
        s = source()
        self.assertIn("-arch=sm_75", s)
        self.assertIn("--offload-arch=gfx1201", s)
        self.assertIn("-DMAYA_USE_HIP=1", s)
        self.assertIn("-Iinclude/saguaro", s)
        self.assertIn("engines/qfn/src/core/vmm.cpp", s)   # the adoption's build carries the engine's VMM layer


if __name__ == "__main__":
    unittest.main()