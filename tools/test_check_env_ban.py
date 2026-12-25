"""tools/test_check_env_ban.py - the env ban lint (PLAN-p2a item 3; SPEC CFG-2, CTX-7).

  * the tree passes today: every SAGUARO_* env read the tree carries is in config/env_reads_allow.txt,
    and the allowlist carries no pair the tree no longer has;
  * a new read fails: a new C++ or Python read shape in a tmp tree is reported as new (file, line,
    name) and the CLI exits 1 pointing at config/settings.toml; an old name read from a new file is
    new too - the allowlist holds (file, name) pairs, a read that moves is a read that gets reviewed;
  * a set is no read and a comment is no read: an environ subscript assignment and a whole-line
    comment contribute no sites;
  * the C++ half agrees with tools/gen_env_switch_table.py's name set over the whole tree (one source
    of truth for the shapes and the trees);
  * the lint's own sources contribute no reads (the patterns cannot match their own source);
  * --write round-trips: a tmp tree's reads regenerate an allowlist the tmp tree then passes, and a
    tree carrying none of the real allowlist fails nothing - stale pairs are a warning, not a fail.

The fixtures build their read shapes through the helpers below (the tokens apart), so this file and
the lint stay clean; test_the_lints_own_sources_contribute_no_reads pins that.  CPU only, no engine,
no GPU:  python -m unittest tools.test_check_env_ban -v
"""
from __future__ import annotations

import contextlib
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import check_env_ban as EB  # noqa: E402


def _scratch_root():
    """Temp trees stay under the worktree's git-ignored scratch/ (the house rule), never the system temp."""
    scratch = ROOT / "scratch"
    scratch.mkdir(exist_ok=True)
    return str(scratch)


def _cpp_read(name):
    # saguaro_env(<name>) in a C++ line; the lint prepends SAGUARO_ to the captured name
    return 'auto v = saguaro_env("' + name + '");\n'


def _cpp_getenv_read(name):
    # getenv(<name>) in a C++ line; the name is the full SAGUARO_* name
    return 'char* v = std::getenv("' + name + '");\n'


def _py_get_read(name):
    return 'import os\nos.environ.get("' + name + '")\n'


def _py_bracket_read(name):
    return 'import os\nos.environ["' + name + '"]\n'


def _py_set_read(name):
    # an assignment sets, it is no read
    return 'import os\nos.environ["' + name + '"] = "1"\n'


def _commented_cpp_read(name):
    return '// saguaro_env("' + name + '")\n'


def _commented_py_read(name):
    return '# os.environ.get("' + name + '")\n'


class TreeToday(unittest.TestCase):
    def test_the_tree_passes_today(self):
        new, stale = EB.check()
        self.assertEqual(new, [])
        self.assertEqual(stale, [])

    def test_the_allowlist_file_is_well_formed(self):
        lines = EB.ALLOW_PATH.read_text(encoding="utf-8").splitlines()
        for line in lines[:5]:
            self.assertTrue(line.startswith("#"))
        pairs = []
        for line in lines:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            f, sep, n = line.partition("\t")
            self.assertEqual(sep, "\t", line)
            self.assertTrue(f and not f.startswith(("/", "\\")), f)
            self.assertNotIn("\\", f, f)
            self.assertTrue(n.startswith("SAGUARO_"), n)
            pairs.append((f, n))
        self.assertTrue(pairs)
        self.assertEqual(pairs, sorted(pairs))
        self.assertEqual(len(pairs), len(set(pairs)))

    def test_the_cpp_names_agree_with_the_env_switch_table(self):
        # (the C++ half reuses gen_env_switch_table's trees, shapes and comment rule: one source)
        self.assertEqual({s.name for s in EB._sites_in_cpp(EB.ROOT)}, EB.G.scan(EB.ROOT))

    def test_the_lints_own_sources_contribute_no_reads(self):
        for p in (Path(EB.__file__).resolve(), Path(__file__).resolve()):
            self.assertEqual(EB._sites_in_py_file(p, EB.ROOT), [], str(p))

    def test_the_table_driven_env_mirrors_are_pinned(self):
        # (p11-calib-profile-reland N2 + p11-calib-profile N4: the calibrate driver's LOAD_FIELDS mirror is
        #  read through a variable - env.get(env_name) at tools/calibrate_driver/profile.py:571 - a shape
        #  check_env_ban's literal matching cannot see, so the gate passed rc 0 with a real env read
        #  un-audited.  The pin: every env name the table mirrors must be a name the allowlist already
        #  audits somewhere in the tree (the engine's own read), so a new table-driven name fails here
        #  until it is audited - the mirror cannot outrun the ban.)
        from calibrate_driver import profile
        allowed = {n for _, n in EB.load_allowlist()}
        mirrored = {name for spec in profile.LOAD_FIELDS.values()
                    for (_flag, name) in spec.values() if name}
        self.assertTrue(mirrored, "the pin is vacuous: LOAD_FIELDS mirrors no env name at all - update it")
        self.assertTrue(mirrored <= allowed,
                        f"unaudited table-driven env mirrors (the lint cannot see them; audit the engine's "
                        f"own read or drop the mirror): {sorted(mirrored - allowed)}")


class Detection(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="envban-", dir=_scratch_root()))
        self.addCleanup(shutil.rmtree, self.root, True)

    def _write(self, rel, text):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return p

    def test_a_new_cpp_read_fails(self):
        self._write("src/x.cpp", _cpp_read("BRAND_NEW") + _cpp_getenv_read("SAGUARO_OTHER_NEW"))
        new, _ = EB.check(self.root, EB.ALLOW_PATH)
        self.assertEqual([(s.file, s.line, s.name) for s in new],
                         [("src/x.cpp", 1, "SAGUARO_BRAND_NEW"), ("src/x.cpp", 2, "SAGUARO_OTHER_NEW")])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = EB.main([], root=self.root, allow_path=EB.ALLOW_PATH)
        self.assertEqual(rc, 1)
        self.assertIn("SAGUARO_BRAND_NEW", out.getvalue())
        self.assertIn("settings.toml", out.getvalue())

    def test_a_new_python_read_fails(self):
        self._write("serve/y.py", _py_get_read("SAGUARO_PY_NEW") + _py_bracket_read("SAGUARO_PY_BRACKET"))
        new, _ = EB.check(self.root, EB.ALLOW_PATH)
        self.assertEqual([(s.file, s.name) for s in new],
                         [("serve/y.py", "SAGUARO_PY_NEW"), ("serve/y.py", "SAGUARO_PY_BRACKET")])

    def test_an_old_name_read_from_a_new_file_is_new(self):
        self.assertTrue(any(n == "SAGUARO_LOG_TIME" for _, n in EB.load_allowlist()))
        self._write("src/z.cpp", _cpp_read("LOG_TIME"))
        new, _ = EB.check(self.root, EB.ALLOW_PATH)
        self.assertEqual([(s.file, s.name) for s in new], [("src/z.cpp", "SAGUARO_LOG_TIME")])

    def test_an_assignment_is_no_read(self):
        self._write("serve/w.py", _py_set_read("SAGUARO_SETTER_NOT_A_READ"))
        self.assertEqual(EB.scan(self.root), [])

    def test_a_comment_is_no_read(self):
        self._write("src/c.cpp", _commented_cpp_read("COMMENTED_NOT_A_READ"))
        self._write("serve/c.py", _commented_py_read("COMMENTED_PY_NOT_A_READ"))
        self.assertEqual(EB.scan(self.root), [])


class WriteAndStale(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="envban-", dir=_scratch_root()))
        self.addCleanup(shutil.rmtree, self.root, True)

    def test_write_regenerates_and_the_tree_then_passes(self):
        (self.root / "src").mkdir()
        (self.root / "src" / "x.cpp").write_text(_cpp_read("ROUNDTRIP"), encoding="utf-8")
        allow = self.root / "allow.txt"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(EB.main(["--write"], root=self.root, allow_path=allow), 0)
        self.assertEqual(EB.load_allowlist(allow), {("src/x.cpp", "SAGUARO_ROUNDTRIP")})
        self.assertEqual(EB.check(self.root, allow), ([], []))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(EB.main([], root=self.root, allow_path=allow), 0)

    def test_the_success_path_scans_the_tree_once(self):
        # p2a-settings-toml N3: the old success line re-scanned the whole tree just to print a count; main now
        # scans once and hands the result to check(), so the count comes from that same pass
        (self.root / "src").mkdir()
        (self.root / "src" / "x.cpp").write_text(_cpp_read("ROUNDTRIP"), encoding="utf-8")
        allow = self.root / "allow.txt"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(EB.main(["--write"], root=self.root, allow_path=allow), 0)   # build the allowlist
        real_scan, calls = EB.scan, []

        def counting_scan(*a, **k):
            calls.append(1)
            return real_scan(*a, **k)

        EB.scan = counting_scan
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = EB.main([], root=self.root, allow_path=allow)
        finally:
            EB.scan = real_scan
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 1, f"the tree was scanned {len(calls)} times on a clean pass - should be once")
        self.assertIn("1 reads", out.getvalue())          # the count is right, and comes from that one scan

    def test_stale_pairs_are_reported_not_failed(self):
        # (an empty tree carries none of the real allowlist: every pair is stale - a warning, not a fail)
        new, stale = EB.check(self.root, EB.ALLOW_PATH)
        self.assertEqual(new, [])
        self.assertEqual(stale, sorted(EB.load_allowlist()))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = EB.main([], root=self.root, allow_path=EB.ALLOW_PATH)
        self.assertEqual(rc, 0)
        self.assertIn("stale", out.getvalue())


if __name__ == "__main__":
    unittest.main()