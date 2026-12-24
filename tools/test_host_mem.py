"""tools/test_host_mem.py - the cgroup room over MemAvailable, on fixture files: the same rules as
include/saguaro/platform/host_ram.hpp (the C++ twin; tests/host_ram_test.cpp) and saguaro.py's mem_gb wired through
them.  No GPU, no container: fixture directories stand in for /proc/meminfo, /proc/self/cgroup and
/sys/fs/cgroup.

    python -m unittest tools.test_host_mem -v
"""
from pathlib import Path
import builtins
import io
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import host_mem as HM  # noqa: E402

GIB = 1 << 30


class Fixture:
    """A temp directory standing in for /proc/meminfo, /proc/self/cgroup and /sys/fs/cgroup.  The cgroup paths
    carry the leading '/' the kernel's /proc/self/cgroup lines do; the root never has a trailing one."""

    def __init__(self, root):
        self.root = Path(root)
        (self.root / "cg").mkdir()
        self.paths = HM.RamProbePaths(meminfo=str(self.root / "meminfo"),
                                      self_cgroup=str(self.root / "self_cgroup"),
                                      cgroup_root=str(self.root / "cg"))

    def write(self, rel, text):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def meminfo(self, total_gib=None, avail_gib=None):
        lines = []
        if total_gib is not None:
            lines.append(f"MemTotal: {total_gib * 1048576} kB")
        if avail_gib is not None:
            lines.append(f"MemAvailable: {avail_gib * 1048576} kB")
        self.write("meminfo", "\n".join(lines) + "\n")

    def self_cgroup(self, *lines):
        self.write("self_cgroup", "".join(line + "\n" for line in lines))

    def v2(self, path, limit_gib, current_gib, file_gib=0, dirty_gib=0, writeback_gib=0):
        d = "cg" + path
        self.write(d + "/memory.max", f"{limit_gib * GIB}\n")
        self.write(d + "/memory.current", f"{current_gib * GIB}\n")
        self.write(d + "/memory.stat",
                   f"anon 0\nfile {file_gib * GIB}\nfile_dirty {dirty_gib * GIB}\nfile_writeback {writeback_gib * GIB}\n")

    def v2_unlimited(self, path):
        self.write("cg" + path + "/memory.max", "max\n")

    def v1(self, path, limit_gib, usage_gib):
        d = "cg/memory" + path
        self.write(d + "/memory.limit_in_bytes", f"{limit_gib * GIB}\n")
        self.write(d + "/memory.usage_in_bytes", f"{usage_gib * GIB}\n")

    def v1_unlimited(self, path):
        d = "cg/memory" + path
        self.write(d + "/memory.limit_in_bytes", f"{1 << 62}\n")   # the kernel's "unlimited"
        self.write(d + "/memory.usage_in_bytes", "0\n")


class MeminfoTests(unittest.TestCase):
    def test_meminfo_keys(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(d)
            self.assertIsNone(HM.meminfo_available_bytes(fx.paths.meminfo), "no file: unknown")
            self.assertIsNone(HM.meminfo_total_bytes(fx.paths.meminfo))
            fx.meminfo(total_gib=64, avail_gib=8)
            self.assertEqual(HM.meminfo_available_bytes(fx.paths.meminfo), 8 * GIB)
            self.assertEqual(HM.meminfo_total_bytes(fx.paths.meminfo), 64 * GIB)
            fx.meminfo(avail_gib=8)                                # no MemTotal line
            self.assertEqual(HM.meminfo_available_bytes(fx.paths.meminfo), 8 * GIB)
            self.assertIsNone(HM.meminfo_total_bytes(fx.paths.meminfo))
            fx.write("meminfo", "MemAvailable: not a number kB\nMemTotal: 67108864 kB\n")
            self.assertIsNone(HM.meminfo_available_bytes(fx.paths.meminfo), "a malformed line is skipped")
            self.assertEqual(HM.meminfo_total_bytes(fx.paths.meminfo), 64 * GIB)


@unittest.skipUnless(sys.platform == "linux", "cgroups are Linux's")
class CgroupRoomTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_no_cgroup_file(self):
        self.assertIsNone(HM.cgroup_headroom_bytes(self.fx.paths), "no /proc/self/cgroup: no terms")

    def test_no_lines(self):
        self.fx.self_cgroup("3:name=systemd:/", "1:pids:/maya")
        self.assertIsNone(HM.cgroup_headroom_bytes(self.fx.paths), "no memory line in either hierarchy: no terms")

    def test_v2_single_limit(self):
        self.fx.self_cgroup("0::/user.slice/maya.service")
        self.fx.v2("/user.slice/maya.service", 20, 10)
        self.assertEqual(HM.cgroup_headroom_bytes(self.fx.paths), 10 * GIB)

    def test_v2_unlimited(self):
        self.fx.self_cgroup("0::/user.slice/maya.service")
        self.fx.v2_unlimited("/user.slice/maya.service")
        self.assertIsNone(HM.cgroup_headroom_bytes(self.fx.paths), "max is no limit")

    def test_v2_tightest_ancestor_wins(self):
        self.fx.self_cgroup("0::/user.slice/maya.service")
        self.fx.v2("/user.slice/maya.service", 20, 10)
        self.fx.v2("/user.slice", 10, 8)
        self.assertEqual(HM.cgroup_headroom_bytes(self.fx.paths), 2 * GIB)

    def test_v2_exhausted_is_a_known_zero(self):
        self.fx.self_cgroup("0::/user.slice/maya")
        self.fx.v2("/user.slice/maya", 10, 12)
        self.assertEqual(HM.cgroup_headroom_bytes(self.fx.paths), 0, "usage over the limit is known zero, not unknown")

    def test_v2_root_group(self):
        # "0::/" - the container's own root group: the limit sits at the mount's top
        self.fx.self_cgroup("0::/")
        self.fx.v2("/", 8, 3)
        self.assertEqual(HM.cgroup_headroom_bytes(self.fx.paths), 5 * GIB)

    def test_v2_file_cache_credit(self):
        self.fx.self_cgroup("0::/g")
        self.fx.v2("/g", 20, 10, file_gib=4)
        self.assertEqual(HM.cgroup_headroom_bytes(self.fx.paths, True), 14 * GIB, "the reclaimable cache counts as free")
        self.assertEqual(HM.cgroup_headroom_bytes(self.fx.paths), 10 * GIB, "bare: memory.max - memory.current")

    def test_v2_credit_clamps(self):
        self.fx.self_cgroup("0::/g")
        self.fx.v2("/g", 20, 8, file_gib=12)                       # file above current: the credit clamps to it
        self.assertEqual(HM.cgroup_headroom_bytes(self.fx.paths, True), 20 * GIB)
        self.fx.v2("/g", 20, 8, file_gib=6, dirty_gib=2, writeback_gib=1)
        self.assertEqual(HM.cgroup_headroom_bytes(self.fx.paths, True), 15 * GIB, "dirty and writeback pages are not free")
        self.fx.v2("/g", 20, 8, file_gib=100, dirty_gib=100)       # the dirty pages eat all the credit, never below zero
        self.assertEqual(HM.cgroup_headroom_bytes(self.fx.paths, True), 12 * GIB)

    def test_v2_no_memory_stat(self):
        self.fx.self_cgroup("0::/g")
        self.fx.write("cg/g/memory.max", f"{20 * GIB}\n")
        self.fx.write("cg/g/memory.current", f"{10 * GIB}\n")
        self.assertEqual(HM.cgroup_headroom_bytes(self.fx.paths, True), 10 * GIB,
                         "a missing memory.stat gives no credit; it does not make the room unknown")

    def test_v1_limit(self):
        self.fx.self_cgroup("3:name=systemd:/", "4:memory:/user.slice/maya")
        self.fx.v1("/user.slice/maya", 20, 10)
        self.assertEqual(HM.cgroup_headroom_bytes(self.fx.paths), 10 * GIB)

    def test_v1_tightest_ancestor(self):
        self.fx.self_cgroup("4:memory:/user.slice/maya")
        self.fx.v1("/user.slice/maya", 20, 10)
        self.fx.v1("/user.slice", 10, 9)
        self.assertEqual(HM.cgroup_headroom_bytes(self.fx.paths), 1 * GIB)

    def test_v1_exhausted(self):
        self.fx.self_cgroup("4:memory:/maya")
        self.fx.v1("/maya", 10, 12)
        self.assertEqual(HM.cgroup_headroom_bytes(self.fx.paths), 0)

    def test_v1_unlimited_sentinel(self):
        self.fx.self_cgroup("4:memory:/maya")
        self.fx.v1_unlimited("/maya")
        self.assertIsNone(HM.cgroup_headroom_bytes(self.fx.paths), "the near-2^62 figure is the kernel's unlimited")

    def test_v2_line_wins_over_v1(self):
        # a hybrid mount: the unified hierarchy is the real one
        self.fx.self_cgroup("0::/user.slice/maya", "4:memory:/user.slice/maya")
        self.fx.v2("/user.slice/maya", 30, 10)
        self.fx.v1("/user.slice/maya", 5, 0)
        self.assertEqual(HM.cgroup_headroom_bytes(self.fx.paths), 20 * GIB, "v2's room, not the tighter v1's")

    def test_escape_refused(self):
        # a ".." in /proc/self/cgroup must not walk out of the mount - even where the target holds a limit
        self.fx.self_cgroup("0::/../evil")
        self.fx.write("evil/memory.max", f"{8 * GIB}\n")
        self.fx.write("evil/memory.current", "0\n")
        self.assertIsNone(HM.cgroup_headroom_bytes(self.fx.paths), "a path trying to leave the mount has no terms")


@unittest.skipUnless(sys.platform == "linux", "cgroups are Linux's")
class CapTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_ram_under_cgroup_limits(self):
        self.assertEqual(HM.ram_under_cgroup_limits(10 * GIB, self.fx.paths), 10 * GIB, "no limit: the host stands")
        self.fx.self_cgroup("0::/g")
        self.fx.v2("/g", 8, 3)
        self.assertEqual(HM.ram_under_cgroup_limits(10 * GIB, self.fx.paths), 5 * GIB, "the room comes down on it")
        self.fx.v2("/g", 100, 1)
        self.assertEqual(HM.ram_under_cgroup_limits(10 * GIB, self.fx.paths), 10 * GIB, "a loose limit leaves it")
        self.fx.v2("/g", 4, 9)
        self.assertEqual(HM.ram_under_cgroup_limits(10 * GIB, self.fx.paths), 0)

    def test_host_ram_available_bytes(self):
        self.fx.meminfo(total_gib=64, avail_gib=8)
        self.assertEqual(HM.host_ram_available_bytes(self.fx.paths), 8 * GIB)
        self.fx.self_cgroup("0::/g")
        self.fx.v2("/g", 4, 1)
        self.assertEqual(HM.host_ram_available_bytes(self.fx.paths), 3 * GIB, "the host figure comes down to the room")
        (self.fx.root / "meminfo").unlink()
        self.assertIsNone(HM.host_ram_available_bytes(self.fx.paths), "unknown stays unknown, under a limit or not")


@unittest.skipUnless(sys.platform == "linux", "the wiring reads /proc/meminfo's shape on Linux")
class SagUaroWiringTests(unittest.TestCase):
    """saguaro.py's _mem_gb_real through the helper: the available figure is the room this process may use, the
    total stays the machine's."""

    def _real(self, fx, arc_gib=0.0):
        import saguaro
        real_open = builtins.open
        headroom = HM.cgroup_headroom_bytes

        def fake_open(path, *args, **kwargs):
            return real_open(fx.paths.meminfo) if path == "/proc/meminfo" else real_open(path, *args, **kwargs)

        with mock.patch.object(HM, "cgroup_headroom_bytes", lambda *a, **k: headroom(fx.paths)), \
                mock.patch.object(saguaro, "zfs_arc_gb", return_value=arc_gib), \
                mock.patch("builtins.open", fake_open):
            return saguaro._mem_gb_real()

    def test_available_is_capped_and_total_is_the_machines(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(d)
            fx.meminfo(total_gib=64, avail_gib=8)
            fx.self_cgroup("0::/g")
            fx.v2("/g", 4, 1)
            total, avail = self._real(fx, arc_gib=2.0)
            self.assertEqual(total, 64.0, "the total stays the machine's")
            self.assertEqual(avail, 3.0, "MemAvailable and the ARC come down to the room (4 - 1)")

    def test_no_limit_keeps_the_host_figure(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(d)
            fx.meminfo(total_gib=64, avail_gib=8)
            total, avail = self._real(fx, arc_gib=14.0)
            self.assertEqual((total, avail), (64.0, 22.0), "a host reads MemAvailable plus the reclaimable ARC")

    def test_no_meminfo_stays_zero(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(d)
            total, avail = self._real(fx)
            self.assertEqual((total, avail), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()