#!/usr/bin/env python3
"""tools/test_ds4_w4a8_switch.py - SAGUARO_DS4_MXFP4_WMMA_FP8 parses the way the port says it does, no GPU.

Upstream #1243's switch selects how the DeepSeek MXFP4 prompt experts multiply on RDNA4, and we ship it OFF
(ref/pr1243-eval.md's verdict, docs/SETTINGS.md's row): the unset switch must keep today's FP16 matrix path, and
mode 2 must reach only a layer whose gate / up AND down are MXFP4.  This PC has neither nvcc nor ROCm's clang, so
the sm_75 build and tools/hip_syntax_check.py cannot run here; what can run is the two host-side halves of the
change, compiled straight out of src/ds4/ds4_gguf.cu the way tools/test_ds4_prompt_skip.py compiles the engine's
predicate, plus the static facts a reviewer would otherwise eyeball.

  fp8_wmma_mode()   - the real function text, compiled host-only against stubbed CUDA calls: every reading of the
                      switch (unset / 0 / 1 / 2 / junk) on a gfx1200, gfx1201, gfx1100, gfx1151 or CUDA-shaped
                      card, the device-cache behaviour, and the count of cudaGetDevice / cudaGetDeviceProperties
                      calls - the off case must make NONE (that is the "nothing is asked of the device that was
                      not asked before" half of the off-is-identical argument);
  the dispatch      - the real set_gate_up / set_down tail, compiled twice, with -DMAYA_USE_HIP and without: which
                      kernel each mode picks on which card, that the FP8 kernels never appear in the CUDA build,
                      that the mode 2 launch is guarded on the OTHER role (paired MXFP4), and that an off arm
                      launches the same kernel with the same argument list the line the PR replaced had;
  the source facts  - the kernel and the switch live inside the MAYA_USE_HIP region (a CUDA build compiles
                      neither), the tests' mirror of the switch is opt-in too, no MAYA_ spelling of the setting
                      survived the rename, and docs/SETTINGS.md's row says the default is off and names the card
                      test that exists.

Run: /opt/llm/saguaro/.venv/bin/python tools/test_ds4_w4a8_switch.py
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / "scratch" / "test_ds4_w4a8_switch"
SRC = ROOT / "src/ds4/ds4_gguf.cu"
TEST_CU = ROOT / "tests/ds4_gguf_test.cu"
DOCS = ROOT / "docs/SETTINGS.md"
SWITCH = "SAGUARO_DS4_MXFP4_WMMA_FP8"

# the line the PR replaced at each dispatch site: the off arm must still launch exactly this, argument list included
OFF_LAUNCH = {"gate": "mx_set_wmma_kernel<true>, grid, kThreads, 0, s, k",       # the gate / up's site
              "down": "mx_set_wmma_kernel<false>, grid, kThreads, 0, s, k"}      # the down's site


def source() -> str:
    return SRC.read_text(encoding="utf-8")


def region(start_marker: str, end_marker: str, where: str | None = None) -> str:
    """The source text from start_marker through the line holding end_marker (inclusive)."""
    text = source() if where is None else where
    i = text.index(start_marker)
    j = text.index(end_marker, i) + len(end_marker)
    return text[i:j]


def line_with(needle: str) -> str:
    """The whole source line holding needle (a one-line function like mx_role, extracted with its closing brace)."""
    return next(ln for ln in source().splitlines() if needle in ln)


def function(name: str) -> str:
    """The whole text of one top-level function of the .cu, brace at column 0 closing it."""
    text = source()
    i = text.index(f"\n{name}(")
    return text[i + 1:text.index("\n}\n", i) + 3]


# ---- the preprocessor nesting, so "inside the MAYA_USE_HIP region" is a fact and not an eyeball ---------------

def condition_stack() -> list[list[tuple[str, bool]]]:
    """Per source line: the #if / #elif / #else conditions enclosing it, each flagged negated for an #else
    branch (so an #else of a "#if !defined(X)" reads as "X is defined")."""
    stack: list[list] = []
    out: list[list] = []
    for line in source().splitlines():
        t = line.strip()
        if t.startswith("#endif"):
            if stack:
                stack.pop()
        elif t.startswith("#ifdef"):
            stack.append(["defined(" + t[6:].strip() + ")", False])
        elif t.startswith("#ifndef"):
            stack.append(["!defined(" + t[7:].strip() + ")", False])
        elif t.startswith("#if"):
            stack.append([t[3:].strip(), False])
        elif t.startswith("#elif"):
            if stack:
                stack[-1] = [t[5:].strip(), False]
        elif t.startswith("#else"):
            if stack:
                stack[-1][1] = not stack[-1][1]
        out.append([list(e) for e in stack])
    return out


def line_of(needle: str) -> int:
    return source().index(needle)


def conditions_at(pos: int) -> list[list]:
    return condition_stack()[source()[:pos].count("\n")]


def hip_only(pos: int) -> bool:
    """True when an enclosing condition only lets this line through a HIP build: a "#if defined(MAYA_USE_HIP)"
    branch, or the #else of a "#if !defined(MAYA_USE_HIP)" (which is how the dispatch sites ask)."""
    def needs(cond: str, neg: bool) -> bool:
        c = cond.replace(" ", "")
        yes = c in ("defined(MAYA_USE_HIP)", "MAYA_USE_HIP")
        no = c in ("!defined(MAYA_USE_HIP)", "!MAYA_USE_HIP")
        return (not neg and yes) or (neg and no)
    return any(needs(c, n) for c, n in conditions_at(pos))


CUDA_FIXTURE = r'''
// (host-only stand-ins for the CUDA surface the extracted code touches, the way
//  tools/test_ds4_prompt_skip.py stands in for the engine)
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
static int g_get_device = 0, g_props = 0;
struct cudaDeviceProp { char gcnArchName[128]; };
constexpr int cudaSuccess = 0;
static int env_is(const char* name) { const char* v = std::getenv(name); return v != nullptr && v[0] == '1'; }
static int cudaGetDevice(int* d) {
    ++g_get_device;
    if (env_is("TEST_GETDEV_FAIL")) return 1;
    const char* n = std::getenv("TEST_DEV");
    *d = n != nullptr ? std::atoi(n) : 0;
    return 0;
}
static int cudaGetDeviceProperties(cudaDeviceProp* p, int) {
    ++g_props;
    if (env_is("TEST_PROPS_FAIL")) return 1;
    const char* a = std::getenv("TEST_ARCH");
    std::snprintf(p->gcnArchName, sizeof(p->gcnArchName), "%s", a != nullptr ? a : "gfx1201");
    return 0;
}
FP8_MODE
int main(int argc, char** argv) {
    const int times = argc > 1 ? std::atoi(argv[1]) : 1;
    int mode = 0;
    for (int i = 0; i < times; ++i) mode = fp8_wmma_mode();
    std::printf("mode=%d\ngetdev=%d\nprops=%d\n", mode, g_get_device, g_props);
    return 0;
}
'''

DISPATCH_FIXTURE = r'''
// (the real dispatch tail of set_gate_up / set_down, compiled twice - with and without MAYA_USE_HIP.  pdl_launch
//  records its argument list instead of launching, so what the test reads back is the kernel and the arguments the
//  shipped line passes: the PR's own parentheses around the template names show up here, they are what keeps the
//  template's commas from splitting the macro's arguments)
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
namespace x3 { struct ExpertLayout { int types[3]; }; }   // (the one field mx_role reads)
struct SetArgs { x3::ExpertLayout lay; int n_exp, max_rows, n_embd, n_ff; };
struct SetK {};
constexpr int kTypeMXFP4 = 4, kTypeIQ2 = 9;
constexpr int BM = 64, BN = 64, kThreads = 256;
using cudaStream_t = void*;
struct dim3 { dim3(unsigned, unsigned, unsigned) {} };
CUDA_STUBS
static std::string g_launch = "none";
static int g_tc_calls = 0, g_checks = 0;
static bool env_is(const char* n, bool dflt) {
    const char* v = std::getenv(n);
    return v != nullptr ? v[0] == '1' : dflt;
}
#define pdl_launch(...) (g_launch = std::string(#__VA_ARGS__))
static void check(const char*) { ++g_checks; }
static int expert_type(const x3::ExpertLayout& lay, int role) { return lay.types[role]; }
MXROLE
static bool tc_ok() { ++g_tc_calls; return !env_is("TEST_NO_TC", false); }
FP8_MODE
static void set_gate_up(const SetArgs& sa, cudaStream_t s) {
    SetK k;
DISPATCH_GATE
    (void) k;
}
static void set_down(const SetArgs& sa, cudaStream_t s) {
    SetK k;
DISPATCH_DOWN
    (void) k;
}
int main() {
    const bool gate = std::string(std::getenv("TEST_WHICH")) == "gate";
    SetArgs a;
    a.lay.types[0] = a.lay.types[1] = env_is("TEST_GU", true) ? kTypeMXFP4 : kTypeIQ2;
    a.lay.types[2] = env_is("TEST_DOWN", true) ? kTypeMXFP4 : kTypeIQ2;
    if (gate) set_gate_up(a, nullptr); else set_down(a, nullptr);
    std::printf("site=%s\nlaunch=%s\ntc_calls=%d\nchecks=%d\n", gate ? "gate" : "down", g_launch.c_str(),
                g_tc_calls, g_checks);
    return 0;
}
'''

CUDA_STUBS = r'''
// (the same CUDA stand-ins as CUDA_FIXTURE: fp8_wmma_mode() is compiled into both fixtures)
static int g_get_device = 0, g_props = 0;
struct cudaDeviceProp { char gcnArchName[128]; };
constexpr int cudaSuccess = 0;
static int stub_fail(const char* n) { const char* v = std::getenv(n); return v != nullptr && v[0] == '1'; }
static int cudaGetDevice(int* d) {
    ++g_get_device;
    if (stub_fail("TEST_GETDEV_FAIL")) return 1;
    const char* n = std::getenv("TEST_DEV");
    *d = n != nullptr ? std::atoi(n) : 0;
    return 0;
}
static int cudaGetDeviceProperties(cudaDeviceProp* p, int) {
    ++g_props;
    if (stub_fail("TEST_PROPS_FAIL")) return 1;
    const char* a = std::getenv("TEST_ARCH");
    std::snprintf(p->gcnArchName, sizeof(p->gcnArchName), "%s", a != nullptr ? a : "gfx1201");
    return 0;
}
'''

GATE_MARK = "    const dim3 grid((unsigned) ((sa.max_rows + BM - 1) / BM), (unsigned) (sa.n_ff / BN), (unsigned) sa.n_exp);"
DOWN_MARK = "    const dim3 grid((unsigned) ((sa.max_rows + BM - 1) / BM), (unsigned) (sa.n_embd / BN), (unsigned) sa.n_exp);"


def build(path: Path, hip: bool) -> Path:
    exe = path.with_suffix("")
    cmd = ["c++", "-std=c++17", "-Wall", "-Wextra", str(path), "-o", str(exe)]
    if hip:
        cmd.insert(1, "-DMAYA_USE_HIP=1")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise AssertionError("the extracted code does not compile:\n" + r.stdout + r.stderr)
    return exe


def run(exe: Path, env: dict, args=()) -> tuple[dict, str]:
    e = dict(os.environ)
    e.pop(SWITCH, None)
    e.update(env)
    r = subprocess.run([str(exe), *args], capture_output=True, text=True, timeout=60, env=e)
    assert r.returncode == 0, r.stdout + r.stderr
    kv = dict(ln.split("=", 1) for ln in r.stdout.splitlines() if "=" in ln)
    return kv, r.stderr


class WmmaMode(unittest.TestCase):
    """The real fp8_wmma_mode() out of the .cu: every reading of the switch, on every card shape."""

    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("c++")
        if compiler is None:
            raise unittest.SkipTest("a host C++ compiler is needed")
        SCRATCH.mkdir(parents=True, exist_ok=True)
        cls.cpp = SCRATCH / "mode.cpp"
        cls.cpp.write_text(CUDA_FIXTURE.replace("FP8_MODE", function("int fp8_wmma_mode")))
        cls.exe = build(cls.cpp, hip=False)

    def check(self, env, mode, getdev, props, stderr_has=None, stderr_empty=False):
        kv, err = run(self.exe, env)
        self.assertEqual(kv["mode"], str(mode), f"{env} -> {kv}")
        self.assertEqual(kv["getdev"], str(getdev), f"{env} -> cudaGetDevice calls {kv}")
        self.assertEqual(kv["props"], str(props), f"{env} -> cudaGetDeviceProperties calls {kv}")
        if stderr_has is not None:
            self.assertIn(stderr_has, err)
        if stderr_empty:
            self.assertEqual(err, "", f"{env} printed {err!r}")

    def test_unset_is_off_and_asks_nothing_of_the_device(self):
        # the whole off-is-identical argument in one line: no mode, no device query, no log line
        self.check({}, mode=0, getdev=0, props=0, stderr_empty=True)
        self.check({SWITCH: "0"}, mode=0, getdev=0, props=0, stderr_empty=True)
        self.check({SWITCH: ""}, mode=0, getdev=0, props=0, stderr_empty=True)

    def test_junk_reads_as_off(self):
        for v in ("3", "9", "on", "true", "mode2", " 2", "00"):
            self.check({SWITCH: v}, mode=0, getdev=0, props=0, stderr_empty=True)

    def test_mode2_on_the_supported_cards(self):
        for arch in ("gfx1201", "gfx1200"):
            self.check({SWITCH: "2", "TEST_ARCH": arch}, mode=2, getdev=1, props=1,
                       stderr_has="E8M0 power-of-two")
            self.assertIn("saguaro ds4:", run(self.exe, {SWITCH: "2", "TEST_ARCH": arch})[1])

    def test_mode1_is_the_amax_path(self):
        self.check({SWITCH: "1", "TEST_ARCH": "gfx1201"}, mode=1, getdev=1, props=1, stderr_has="amax/448")

    def test_other_cards_get_the_fp16_path_whatever_the_value(self):
        for arch in ("gfx1100", "gfx1151", "gfx1030", "gfx908"):
            for v in ("1", "2"):
                self.check({SWITCH: v, "TEST_ARCH": arch}, mode=0, getdev=1, props=1, stderr_empty=True)

    def test_a_device_that_cannot_be_asked_is_off(self):
        self.check({SWITCH: "2", "TEST_GETDEV_FAIL": "1"}, mode=0, getdev=1, props=0, stderr_empty=True)
        self.check({SWITCH: "2", "TEST_PROPS_FAIL": "1"}, mode=0, getdev=1, props=1, stderr_empty=True)
        # the device is asked (it must be, to be rejected), only the properties are not
        self.check({SWITCH: "2", "TEST_DEV": "70"}, mode=0, getdev=1, props=0, stderr_empty=True)
        self.check({SWITCH: "2", "TEST_DEV": "-1"}, mode=0, getdev=1, props=0, stderr_empty=True)

    def test_the_card_is_asked_once_per_process(self):
        kv, err = run(self.exe, {SWITCH: "2", "TEST_ARCH": "gfx1201"}, args=("5",))
        self.assertEqual((kv["mode"], kv["getdev"], kv["props"]), ("2", "5", "1"))
        self.assertEqual(err.count("MXFP4 prefill FP8 WMMA"), 1)


class Dispatch(unittest.TestCase):
    """The real set_gate_up / set_down tail: which kernel each mode picks, in each build."""

    # the parentheses the PR wrote around the template names are part of the line and show up in the recording:
    # they are what keeps a template's commas from splitting the pdl_launch macro's arguments
    FP8 = "(mx_set_fp8_wmma_kernel<%s>), grid, kThreads, 0, s, k"

    @classmethod
    def setUpClass(cls):
        if shutil.which("c++") is None:
            raise unittest.SkipTest("a host C++ compiler is needed")
        SCRATCH.mkdir(parents=True, exist_ok=True)
        body = (DISPATCH_FIXTURE.replace("CUDA_STUBS", CUDA_STUBS)
                .replace("MXROLE", line_with("bool mx_role(const x3::ExpertLayout& lay, bool gu)"))
                .replace("FP8_MODE", function("int fp8_wmma_mode"))
                .replace("DISPATCH_GATE", region(GATE_MARK, 'check("set_gate_up");'))
                .replace("DISPATCH_DOWN", region(DOWN_MARK, 'check("set_down");')))
        cls.hip = SCRATCH / "dispatch_hip.cpp"
        cls.hip.write_text(body)
        cls.cuda = SCRATCH / "dispatch_cuda.cpp"
        cls.cuda.write_text(body)
        cls.exe_hip = build(cls.hip, hip=True)
        cls.exe_cuda = build(cls.cuda, hip=False)

    def launch(self, exe, env, site, gu=True, down=True):
        e = dict(env)
        e["TEST_WHICH"] = site
        e["TEST_GU"] = "1" if gu else "0"
        e["TEST_DOWN"] = "1" if down else "0"
        kv, _ = run(exe, e)
        return kv

    def test_the_hip_dispatch_table(self):
        cases = [
            # env, site, gate/up MXFP4, down MXFP4, the kernel and arguments the shipped line passes
            ({}, "gate", True, True, OFF_LAUNCH["gate"]),
            ({SWITCH: "0"}, "gate", True, True, OFF_LAUNCH["gate"]),
            ({SWITCH: "2"}, "gate", True, True, self.FP8 % "true, true, true"),
            ({SWITCH: "2"}, "gate", True, False, OFF_LAUNCH["gate"]),      # a low-bit down: mode 2 wants both roles
            ({SWITCH: "2"}, "down", True, True, self.FP8 % "false, true, true"),
            ({SWITCH: "2"}, "down", False, True, OFF_LAUNCH["down"]),      # a low-bit gate / up: same, the other way
            ({SWITCH: "1"}, "gate", True, True, self.FP8 % "true, false"),
            ({SWITCH: "1"}, "down", True, True, self.FP8 % "false, false"),
            ({SWITCH: "1"}, "gate", True, False, self.FP8 % "true, false"),   # mode 1 keeps FP16 H: any roles
            ({SWITCH: "2", "TEST_ARCH": "gfx1100"}, "gate", True, True, OFF_LAUNCH["gate"]),
            ({SWITCH: "2", "TEST_ARCH": "gfx908"}, "down", True, True, OFF_LAUNCH["down"]),
        ]
        for env, site, gu, down, want in cases:
            kv = self.launch(self.exe_hip, env, site, gu, down)
            self.assertEqual(kv["launch"], want, f"{env} {site} gu={gu} down={down}")
            self.assertEqual(kv["checks"], "1")

    def test_tc_ok_still_decides_the_f32_path_and_is_asked_once(self):
        for site, want in (("gate", "mx_set_kernel<true>, grid, kThreads, 0, s, k"),
                           ("down", "mx_set_kernel<false>, grid, kThreads, 0, s, k")):
            kv = self.launch(self.exe_hip, {"TEST_NO_TC": "1", SWITCH: "2"}, site)
            self.assertEqual(kv["launch"], want)
            self.assertEqual(kv["tc_calls"], "1")                       # once, at the same point as before the PR

    def test_the_cuda_build_never_launches_the_fp8_kernels(self):
        for site, want in (("gate", "mx_set_tc_kernel<true>, grid, kThreads, 0, s, k"),
                           ("down", "mx_set_tc_kernel<false>, grid, kThreads, 0, s, k")):
            for env in ({}, {SWITCH: "2"}, {SWITCH: "1"}):
                kv = self.launch(self.exe_cuda, env, site)
                self.assertEqual(kv["launch"], want)

    def test_the_cuda_source_text_has_no_fp8_kernel_at_all(self):
        for mark, fn in ((GATE_MARK, "set_gate_up"), (DOWN_MARK, "set_down")):
            cuda_branch = region(mark, 'check("%s");' % fn).split("#if !defined(MAYA_USE_HIP)")[1].split("#else")[0]
            self.assertIn("mx_set_tc_kernel", cuda_branch)
            self.assertNotIn("mx_set_fp8_wmma_kernel", cuda_branch)
            self.assertNotIn("fp8_wmma_mode", cuda_branch)


class SourceFacts(unittest.TestCase):
    def test_the_kernel_and_the_switch_are_hip_only(self):
        for needle in ("__global__ void __launch_bounds__(kThreads) mx_set_fp8_wmma_kernel",
                       "int fp8_wmma_mode() {"):
            self.assertTrue(hip_only(line_of(needle)), needle + " is not inside the MAYA_USE_HIP region")

    def test_the_fp8_launches_are_hip_only(self):
        for needle in ("pdl_launch((mx_set_fp8_wmma_kernel<true, true, true>",
                       "pdl_launch((mx_set_fp8_wmma_kernel<true, false>",
                       "pdl_launch((mx_set_fp8_wmma_kernel<false, true, true>",
                       "pdl_launch((mx_set_fp8_wmma_kernel<false, false>"):
            self.assertTrue(hip_only(line_of(needle)), needle + " is not inside the MAYA_USE_HIP region")

    def test_the_fp8_kernels_are_built_for_gfx12_only_and_trap_elsewhere(self):
        body = region("mx_set_fp8_wmma_kernel(const SetK a) {", "#else")
        self.assertIn("#if defined(__gfx1200__) || defined(__gfx1201__)", body)
        tail = source()[source().index("mx_set_fp8_wmma_kernel(const SetK a) {"):]
        self.assertIn("__builtin_trap();", tail[:tail.index("\n}\n")])

    def test_mode2_is_guarded_on_the_other_role(self):
        gate = region(GATE_MARK, 'check("set_gate_up");')
        down = region(DOWN_MARK, 'check("set_down");')
        self.assertIn("if (fp8 == 2 && mx_role(sa.lay, false))", gate)   # the down, in the gate / up's site
        self.assertIn("if (fp8 == 2 && mx_role(sa.lay, true))", down)    # the gate / up, in the down's site
        # and the roles mean what the comments say: (gu) is the gate / up's type, (!gu) the down's, and each
        # function returns early when ITS OWN role is a low-bit type - so the guard tests the other one
        self.assertIn("bool mx_role(const x3::ExpertLayout& lay, bool gu) "
                      "{ return expert_type(lay, gu ? 0 : 2) == kTypeMXFP4; }", source())
        self.assertIn('if (!mx_role(sa.lay, true)) {   // a low-bit gate / up', source())
        self.assertIn('if (!mx_role(sa.lay, false)) {   // a low-bit down', source())

    def test_the_switch_is_opt_in_in_the_source_and_in_the_test_mirror(self):
        mode = function("int fp8_wmma_mode")
        self.assertIn('std::getenv("SAGUARO_DS4_MXFP4_WMMA_FP8")', mode)
        self.assertIn('if (v != nullptr && std::strcmp(v, "2") == 0) return 2;', mode)   # unset is NOT 2
        self.assertIn('if (mode == 0 || cudaGetDevice(&dev) != cudaSuccess', mode)       # off asks nothing
        t = TEST_CU.read_text(encoding="utf-8")
        self.assertIn('bf16 = use_fp8 != nullptr && std::strcmp(use_fp8, "2") == 0;', t)
        self.assertIn('std::getenv("SAGUARO_DS4_MXFP4_WMMA_FP8")', t)
        self.assertIn('std::getenv("SAGUARO_DS4_NO_LIGHT")', t)
        self.assertIn('std::getenv("SAGUARO_DS4_NO_TC")', t)

    def test_no_maya_spelling_of_the_setting_survived(self):
        for path in (SRC, TEST_CU, DOCS):
            text = path.read_text(encoding="utf-8")
            for name in ("MAYA_DS4_MXFP4_WMMA_FP8", "MAYA_DS4_NO_LIGHT", "MAYA_DS4_NO_TC"):
                self.assertNotIn(name, text, f"{path.name} still carries {name}")
        # the two C++ files carry no MAYA_ name beyond the build macros (a docs page may still spell an upstream
        # alias of a setting it documents, e.g. MAYA_LINK_PICK - that is the rename layer's own business)
        for path in (SRC, TEST_CU):
            for m in re.finditer(r"\bMAYA_[A-Z0-9_]+\b", path.read_text(encoding="utf-8")):
                self.assertIn(m.group(0), ("MAYA_USE_HIP", "MAYA_HAS_WMMA", "MAYA_DS4_IQ_ONLY", "MAYA_BUILD_ID",
                                           "MAYA_RELEASE"), f"{path.name} carries {m.group(0)}")

    def test_the_log_line_carries_our_prefix(self):
        mode = function("int fp8_wmma_mode")
        self.assertIn('"saguaro ds4: GPU%d MXFP4 prefill FP8 WMMA uses %s activation scales\\n"', mode)
        self.assertNotIn('"ds4: GPU', mode)

    def test_the_settings_row_documents_the_off_default_and_names_the_card_test(self):
        row = next(ln for ln in DOCS.read_text(encoding="utf-8").splitlines() if SWITCH in ln and ln.startswith("|"))
        self.assertIn("unset (off", row)
        self.assertIn("upstream #1243", row)
        self.assertIn("tools/card_tests/ds4_w4a8_kl.sh", row)
        self.assertTrue((ROOT / "tools/card_tests/ds4_w4a8_kl.sh").is_file())
        self.assertTrue((ROOT / "tools/card_tests/ds4_w4a8_kl.py").is_file())

    def test_no_config_pins_the_switch_on(self):
        # (was a text scan of configs/*.json + root *.json + saguaro.py's launcher text for the switch name;
        #  P1 item 7: it runs - the real start path over every config in the repo: maya.read_json, the two
        #  renames server_command runs (migrate_env_names, then migrate_engine_env_names, saguaro.py:6855-6856)
        #  and SV.child_env - the engine environment serve/server.py:12726 starts the line-protocol engines
        #  (DeepSeek's among them) with - with the switch scrubbed from the shell's env, no config may put it
        #  in the engine's environment.  The renames are what the text scan could not see: a config carrying
        #  the OLD spelling - DS4_MXFP4_WMMA_FP8 or MAYA_DS4_MXFP4_WMMA_FP8 - lands as
        #  SAGUARO_DS4_MXFP4_WMMA_FP8 on its way to the engine, and the two synthetic pins below show the run
        #  catches both, so the check is not vacuous.  The launcher half needs no text pin: the launcher adds
        #  no env of its own on this path - the renames above are saguaro.py's, the merge is serve's.)
        import io
        import sys
        from contextlib import redirect_stderr, redirect_stdout
        from unittest import mock
        sys.path.insert(0, str(ROOT))
        import saguaro as maya
        from serve import server as SV

        def engine_env_for(cfg: dict) -> dict:
            maya.migrate_env_names(cfg)
            maya.migrate_engine_env_names(cfg)
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                return SV.child_env(cfg)

        shell = {k: v for k, v in os.environ.items() if k != SWITCH}
        with mock.patch.dict(os.environ, shell, clear=True):
            configs = sorted((ROOT / "configs").glob("*.json")) + sorted(ROOT.glob("*.json"))
            self.assertTrue(configs)
            for p in configs:
                with self.subTest(config=str(p.relative_to(ROOT))):
                    self.assertNotIn(SWITCH, engine_env_for(maya.read_json(p)), f"{p} pins the switch on")
            self.assertEqual(engine_env_for({"exe": "bin/x", "env": {"DS4_MXFP4_WMMA_FP8": "2"}}).get(SWITCH), "2")
            self.assertEqual(engine_env_for({"exe": "bin/x", "env": {"MAYA_DS4_MXFP4_WMMA_FP8": "2"}}).get(SWITCH), "2")


if __name__ == "__main__":
    unittest.main()
