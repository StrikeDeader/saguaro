"""tools/test_os_prep.py - the OS preparation checks (D-020, D-021) on fake values: every verdict is a pure
function of the state handed to it, so no ulimit, systemd, sysctl, Windows right or GPU is touched - the cgroup and
systemctl parsers get their fake inputs as text, and saguaro.py's wiring (os_prep_mode, os_prep_check) gets a fake
namespace and a patched os_prep_status.

    python -m unittest tools.test_os_prep -v
"""
import math
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import os_prep as OP  # noqa: E402

GIB_KIB = 2 ** 20                  # 1 GiB in KiB: what `ulimit -l` shows
NEED = 8 * GIB_KIB                 # 8388608: the smallest pinned tier's need (qfn_fit's floor), in KiB


class LinuxMemlockVerdict(unittest.TestCase):
    def v(self, hard=NEED, under_unit=False, unit=None, need=NEED, mode="shared", unit_name=None):
        return OP.linux_memlock_verdict(hard, under_unit, unit, need, mode, unit_name)

    def test_nothing_to_pin_is_ok(self):
        for need in (None, 0):
            r = self.v(hard=8192, need=need)
            self.assertEqual(r["status"], "ok")
            self.assertEqual(r["lines"], [])

    def test_an_unlimited_hard_limit_is_ok(self):
        r = self.v(hard=OP.UNLIMITED)
        self.assertEqual((r["status"], r["lines"]), ("ok", []))

    def test_a_hard_limit_at_or_over_the_need_is_ok(self):
        for hard in (NEED, 64 * GIB_KIB):
            r = self.v(hard=hard)
            self.assertEqual((r["status"], r["lines"]), ("ok", []))

    def test_an_unreadable_limit_says_nothing(self):
        r = self.v(hard=None)
        self.assertEqual((r["status"], r["lines"]), ("ok", []))

    def test_shared_warns_with_the_limits_conf_fix(self):
        r = self.v(hard=8192, mode="shared")
        self.assertEqual(r["status"], "warn")
        line = r["lines"][0]
        self.assertIn("8192 KiB", line)                       # (the limit, as `ulimit -l` shows it)
        self.assertIn("8 GiB", line)                          # (the need, in the plan's unit)
        self.assertIn("/etc/security/limits.conf", line)      # (the exact fix)
        self.assertIn("memlock unlimited", line)
        self.assertIn("log out and in", line)

    def test_dedicated_refuses(self):
        r = self.v(hard=8192, mode="dedicated")
        self.assertEqual(r["status"], "refuse")
        self.assertEqual(len(r["lines"]), 1)

    def test_just_under_the_need_warns(self):
        r = self.v(hard=NEED - 1)
        self.assertEqual(r["status"], "warn")
        self.assertIn(f"{NEED - 1} KiB", r["lines"][0])

    def test_an_odd_need_is_said_in_kib(self):
        r = self.v(hard=100, need=NEED + 512)
        self.assertIn(f"{NEED + 512} KiB", r["lines"][0])

    def test_an_unknown_mode_is_a_bug(self):
        with self.assertRaises(ValueError):
            self.v(mode="dedicated-mode")

    # (under a unit: both limits checked, each with its own fix)
    def test_under_a_unit_the_unit_limit_is_judged_with_the_drop_in_fix(self):
        r = self.v(hard=8192, under_unit=True, unit=8192, mode="dedicated", unit_name="saguaro.service")
        self.assertEqual(r["status"], "refuse")
        self.assertEqual(len(r["lines"]), 1)                  # (the same figure once, not twice)
        line = r["lines"][0]
        self.assertIn("LimitMEMLOCK", line)
        self.assertIn("LimitMEMLOCK=infinity", line)
        self.assertIn("/etc/systemd/system/saguaro.service.d/90-saguaro-memlock.conf", line)
        self.assertIn("daemon-reload", line)
        self.assertNotIn("limits.conf", line)                 # (limits.conf does not govern a unit)

    def test_under_a_unit_an_unreadable_unit_limit_falls_back_to_the_shell_reading(self):
        r = self.v(hard=8192, under_unit=True, unit=None, mode="shared", unit_name="saguaro.service")
        self.assertEqual(r["status"], "warn")
        self.assertEqual(len(r["lines"]), 1)
        self.assertIn("saguaro.service.d", r["lines"][0])

    def test_under_a_unit_without_a_name_the_fix_names_the_placeholder(self):
        r = self.v(hard=8192, under_unit=True, unit=8192, mode="shared")
        self.assertIn("<the unit>.d/90-saguaro-memlock.conf", r["lines"][0])

    def test_under_a_unit_an_unlimited_unit_limit_and_a_short_rlimit_say_the_rlimit(self):
        r = self.v(hard=8192, under_unit=True, unit=OP.UNLIMITED, mode="shared")
        self.assertEqual(r["status"], "warn")
        self.assertEqual(len(r["lines"]), 1)
        self.assertIn("limits.conf", r["lines"][0])           # (the rlimit is the process's own figure: its fix)

    def test_under_a_unit_two_different_short_figures_are_each_said_with_their_fix(self):
        r = self.v(hard=16384, under_unit=True, unit=8192, mode="shared", unit_name="s.service")
        self.assertEqual(len(r["lines"]), 2)
        self.assertIn("LimitMEMLOCK=infinity", r["lines"][0])   # (the unit's, the drop-in)
        self.assertIn("limits.conf", r["lines"][1])             # (the shell's, the limits.conf line)

    def test_under_a_unit_a_generous_unit_limit_says_nothing(self):
        r = self.v(hard=NEED, under_unit=True, unit=OP.UNLIMITED, mode="dedicated")
        self.assertEqual((r["status"], r["lines"]), ("ok", []))


class WindowsLockPages(unittest.TestCase):
    def v(self, granted=False, need=8.0, mode="shared"):
        return OP.windows_lock_pages_verdict(granted, need, mode)

    def test_nothing_to_pin_is_ok(self):
        for need in (None, 0):
            self.assertEqual(self.v(need=need), {"status": "ok", "lines": []})

    def test_a_held_right_is_ok(self):
        self.assertEqual(self.v(granted=True), {"status": "ok", "lines": []})

    def test_an_unreadable_reading_says_nothing(self):
        self.assertEqual(self.v(granted=None), {"status": "ok", "lines": []})

    def test_shared_warns_with_the_right_assignment_fix(self):
        r = self.v(granted=False, mode="shared")
        self.assertEqual(r["status"], "warn")
        line = r["lines"][0]
        self.assertIn("SeLockMemoryPrivilege", line)             # (the privilege's name)
        self.assertIn("Lock pages in memory", line)              # (the right's shown name)
        self.assertIn("secpol.msc", line)                        # (the fix)
        self.assertIn("User Rights Assignment", line)
        self.assertIn("gpedit.msc", line)
        self.assertIn("log off and on", line)

    def test_dedicated_refuses(self):
        self.assertEqual(self.v(granted=False, mode="dedicated")["status"], "refuse")

    def test_an_unknown_mode_is_a_bug(self):
        with self.assertRaises(ValueError):
            self.v(mode="gaming")


class WindowsVsClang(unittest.TestCase):
    VS = r"C:\Program Files\Microsoft Visual Studio\VC\Tools\Llvm\x64\bin\clang-cl.exe"
    LLVM = r"C:\Program Files\LLVM\bin\clang-cl.exe"

    def test_vs_s_clang_component_is_ok_naming_it(self):
        r = OP.windows_vs_clang_verdict(self.VS, None)
        self.assertEqual(r["status"], "ok")
        self.assertIn("clang-cl", r["lines"][0])
        self.assertIn(self.VS, r["lines"][0])
        self.assertIn("Visual Studio", r["lines"][0])

    def test_vs_wins_over_a_standalone_llvm(self):
        self.assertEqual(OP.windows_vs_clang_verdict(self.VS, self.LLVM)["lines"],
                         OP.windows_vs_clang_verdict(self.VS, None)["lines"])

    def test_standalone_llvm_notes_the_component_and_how_to_add_it(self):
        r = OP.windows_vs_clang_verdict(None, self.LLVM)
        self.assertEqual(r["status"], "ok")
        line = r["lines"][0]
        self.assertIn(self.LLVM, line)
        self.assertIn("Individual components", line)             # (where the component is added)
        self.assertIn("Clang compiler for Windows", line)

    def test_neither_warns_with_how_to_add_either(self):
        r = OP.windows_vs_clang_verdict(None, None)
        self.assertEqual(r["status"], "warn")
        line = r["lines"][0]
        self.assertIn("Clang compiler for Windows", line)        # (VS's component)
        self.assertIn("Individual components", line)
        self.assertIn("LLVM", line)                              # (... or standalone LLVM)


class MacWiredLimit(unittest.TestCase):
    def v(self, wired=None, need=8.0, mode="shared"):
        return OP.mac_wired_limit_verdict(wired, need, mode)

    def test_nothing_to_wire_is_ok(self):
        for need in (None, 0):
            self.assertEqual(self.v(wired=16384, need=need), {"status": "ok", "lines": []})

    def test_unset_reports_the_default_and_the_fix(self):
        r = self.v(wired=None)
        self.assertEqual(r["status"], "ok")
        line = r["lines"][0]
        self.assertIn("iogpu.wired_limit_mb", line)
        self.assertIn("not set", line)
        self.assertIn("sudo sysctl iogpu.wired_limit_mb=8192", line)   # (the need, in MiB)

    def test_zero_is_the_default_too_and_passes(self):
        """The beta.8 Mac gate: `sysctl -n iogpu.wired_limit_mb` answers 0 while macOS's default applies, and a stock
        `--setup --model ik2` was refused for "the wired-memory limit ... is 0 MB, under the 8 GB".  0 is the key's
        own "not raised": it reads as unset, so both modes pass with the same line."""
        for mode in ("shared", "dedicated"):
            r = self.v(wired=0, mode=mode)
            self.assertEqual(r, self.v(wired=None, mode=mode), mode)
            self.assertEqual(r["status"], "ok")
            self.assertIn("not set", r["lines"][0])
            self.assertIn("sudo sysctl iogpu.wired_limit_mb=8192", r["lines"][0])

    def test_a_real_small_limit_still_warns_and_refuses(self):
        """(the other half of the same bug: only "not set" passes - a limit that is really there and really under the
        need is still said, and still stops a dedicated start.)"""
        self.assertEqual(self.v(wired=1)["status"], "warn")            # (shared: 1 MB, under the 8 GiB)
        self.assertEqual(self.v(wired=1, mode="dedicated")["status"], "refuse")
        self.assertIn("1 MB", self.v(wired=1)["lines"][0])

    def test_enough_wired_is_ok_reporting_the_reading(self):
        r = self.v(wired=16384)
        self.assertEqual(r["status"], "ok")
        self.assertIn("16384 MB", r["lines"][0])
        self.assertIn("8 GiB", r["lines"][0])      # (the need is GiB - the line names its unit, PLAN-glimmer-mac-fixes-143 step 3)

    def test_exactly_the_need_is_ok(self):
        self.assertEqual(self.v(wired=8192)["status"], "ok")

    def test_shared_warns_under_the_need_with_the_fix(self):
        r = self.v(wired=4096, mode="shared")
        self.assertEqual(r["status"], "warn")
        line = r["lines"][0]
        self.assertIn("4096 MB", line)
        self.assertIn("sudo sysctl iogpu.wired_limit_mb=8192", line)
        self.assertIn("LaunchDaemon", line)                             # (how it sticks past a reboot)

    def test_dedicated_refuses_under_the_need(self):
        self.assertEqual(self.v(wired=4096, mode="dedicated")["status"], "refuse")

    def test_an_odd_need_rounds_up_to_whole_mb(self):
        r = self.v(wired=None, need=7.4)
        self.assertIn(f"sudo sysctl iogpu.wired_limit_mb={int(math.ceil(7.4 * 1024))}", r["lines"][0])

    def test_an_unknown_mode_is_a_bug(self):
        with self.assertRaises(ValueError):
            self.v(mode="studio")


class UnitNameParser(unittest.TestCase):
    def test_v2_and_v1_lines(self):
        self.assertEqual(OP.systemd_unit_name("0::/system.slice/saguaro.service"), "saguaro.service")
        self.assertEqual(OP.systemd_unit_name("12:pids:/system.slice/saguaro.service"), "saguaro.service")
        self.assertEqual(OP.systemd_unit_name("4:name=systemd:/system.slice/sub/svc.service\n0::/user.slice"),
                         "svc.service")

    def test_no_service_is_none(self):
        self.assertIsNone(OP.systemd_unit_name("0::/system.slice"))
        self.assertIsNone(OP.systemd_unit_name("0::/init.scope"))
        self.assertIsNone(OP.systemd_unit_name(""))
        self.assertIsNone(OP.systemd_unit_name("0::/user.slice/user-1000.slice"))


class UnitLimitParser(unittest.TestCase):
    def test_answers(self):
        self.assertEqual(OP.unit_memlock_kib("infinity"), OP.UNLIMITED)
        self.assertEqual(OP.unit_memlock_kib("Infinity"), OP.UNLIMITED)
        self.assertEqual(OP.unit_memlock_kib(str(8 * 2 ** 30)), 8 * GIB_KIB)   # (bytes -> KiB)
        self.assertEqual(OP.unit_memlock_kib(" 4294967296 \n"), 4 * GIB_KIB)

    def test_unparsable_is_none(self):
        self.assertIsNone(OP.unit_memlock_kib(None))
        self.assertIsNone(OP.unit_memlock_kib(""))
        self.assertIsNone(OP.unit_memlock_kib("n/a"))


class Merge(unittest.TestCase):
    def test_worst_status_wins_and_lines_keep_order(self):
        status, lines = OP.merge_verdicts([
            {"status": "ok", "lines": ["a"]},
            {"status": "warn", "lines": ["b"]},
            {"status": "ok", "lines": []},
        ])
        self.assertEqual((status, lines), ("warn", ["a", "b"]))
        status, lines = OP.merge_verdicts([{"status": "warn", "lines": []},
                                           {"status": "refuse", "lines": ["c"]}])
        self.assertEqual((status, lines), ("refuse", ["c"]))

    def test_no_verdicts_is_ok(self):
        self.assertEqual(OP.merge_verdicts([]), ("ok", []))

    def test_refusing_lines_come_last_so_the_headline_is_a_refusal(self):
        """NITS-141 p11-os-prep N3: a refusing verdict before a merely-warning one must not leave the warn line
        last - the setup headlines the merged last line as the failure reason, so the refusing line goes last
        (Windows: the lock-pages right refuses while the clang component only warns)."""
        status, lines = OP.merge_verdicts([
            {"status": "refuse", "lines": ["the lock-pages right"]},
            {"status": "warn", "lines": ["no clang-cl"]},
        ])
        self.assertEqual(status, "refuse")
        self.assertEqual(lines, ["no clang-cl", "the lock-pages right"])   # (warn first, refusal last)
        self.assertEqual(lines[-1], "the lock-pages right")                # (the fail() headline is the refusal)


class Wiring(unittest.TestCase):
    """saguaro.py's os_prep_mode / os_prep_check: the mode's rule, and what the setup and --check do with a
    verdict (the verdicts themselves are faked - the wiring only reads and says them)."""

    @classmethod
    def setUpClass(cls):
        import saguaro as SG
        cls.SG = SG

    def ns(self, **kw):
        return type("A", (), kw)()

    def test_mode_follows_the_ram_budget(self):
        self.assertEqual(self.SG.os_prep_mode(self.ns(ram_budget_gib=None), {}), "dedicated")
        self.assertEqual(self.SG.os_prep_mode(self.ns(), {"installer": {"ram_budget_gib": 16}}), "shared")
        self.assertEqual(self.SG.os_prep_mode(self.ns(ram_budget_gib=12), {}), "shared")
        self.assertEqual(self.SG.os_prep_mode(self.ns(ram_budget_gib=None), {"installer": {}}), "dedicated")

    def test_a_silent_verdict_says_nothing(self):
        with mock.patch.object(OP, "os_prep_status", return_value=("ok", [])), \
             mock.patch.object(self.SG, "warn") as warn, mock.patch.object(self.SG, "fail") as fail:
            self.SG.os_prep_check(self.ns(ram_budget_gib=None), {})
        warn.assert_not_called()
        fail.assert_not_called()

    def test_shared_warns_and_goes_on(self):
        with mock.patch.object(OP, "os_prep_status", return_value=("warn", ["one", "two"])) as status, \
             mock.patch.object(self.SG, "warn") as warn, mock.patch.object(self.SG, "ok") as ok:
            self.SG.os_prep_check(self.ns(ram_budget_gib=8), {})
        status.assert_called_once_with("shared", need_gib=self.SG.OS_PREP_NEED_GIB)
        self.assertEqual(warn.call_count, 2)
        ok.assert_not_called()

    def test_a_pin_that_comes_up_short_warns_and_goes_on(self):
        # (D-041: never a stop - most Linux systems start at an 8 MiB memory-lock limit)
        with mock.patch.object(OP, "os_prep_status", return_value=("refuse", ["the fix"])) as status, \
             mock.patch.object(self.SG, "warn") as warn, mock.patch.object(self.SG, "fail") as fail:
            self.SG.os_prep_check(self.ns(ram_budget_gib=None), {})
        status.assert_called_once_with("dedicated", need_gib=self.SG.OS_PREP_NEED_GIB)
        self.assertEqual(warn.call_args_list[0], mock.call("the fix"))
        self.assertIn("slower", warn.call_args_list[-1][0][0])
        fail.assert_not_called()

    def test_ok_lines_are_said_as_ok(self):
        with mock.patch.object(OP, "os_prep_status", return_value=("ok", ["the reading"])), \
             mock.patch.object(self.SG, "ok") as ok, mock.patch.object(self.SG, "warn") as warn:
            self.SG.os_prep_check(self.ns(ram_budget_gib=None), {})
        ok.assert_called_once_with("the reading")
        warn.assert_not_called()

    def test_a_mac_judges_the_models_real_need(self):
        # (PLAN-glimmer-mac-fixes-143 step 3: the setup's line said "needs 8 GB wired ... iogpu.wired_limit_mb=8192"
        #  for Glimmer, which needs about 18 - on a Mac the verdict judges the model's real need: the plan's
        #  figures at the largest context this Mac's working set offers (32 GB: 0.85 of it, the measured 256K).
        #  Another family keeps the floor - its own figure is not this branch's to guess)
        with mock.patch.object(OP, "os_prep_status", return_value=("ok", [])) as status, \
             mock.patch.object(self.SG.sys, "platform", "darwin"), \
             mock.patch.object(self.SG, "mem_gb", return_value=(32.0, 0.0)):
            self.SG.os_prep_check(self.ns(ram_budget_gib=None), {}, "glimmer")
            self.assertAlmostEqual(status.call_args.kwargs["need_gib"], 17.5, places=1)
            self.SG.os_prep_check(self.ns(ram_budget_gib=None), {}, "ik2")
            self.assertEqual(status.call_args.kwargs["need_gib"], self.SG.OS_PREP_NEED_GIB)
            self.SG.os_prep_check(self.ns(ram_budget_gib=None), {})
            self.assertEqual(status.call_args.kwargs["need_gib"], self.SG.OS_PREP_NEED_GIB)


if __name__ == "__main__":
    sys.exit(unittest.main(verbosity=2))