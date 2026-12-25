#!/usr/bin/env python3
"""tools/test_stamp.py - per-object freshness (PLAN-p1-bld5-freshness, SPEC BLD-5 / DECIDED Ken 12-15, S-19,
D-039), CPU only: no card, no engine, no network.  The build is the host C++ compiler on a throwaway project
under the worktree's git-ignored scratch/ - the house _scratch_root rule; nothing reaches /tmp, a port or a
process that is not its own.  What is pinned:

  * the mechanism's units: tu_hash moves with the source, the flags or the compiler and is stable without them;
    normalize_flags keeps the TU's semantics and drops the build plumbing; split_launcher takes both invocation
    shapes CMake uses; parse_dep_file reads a `-MMD` dep file; the sidecar / manifest round-trip and find_manifest's
    candidates; dep_closure runs the compiler's own pass (and returns None - the fallback both sides share - when
    the compiler will not);
  * verify's verdicts on synthetic manifests: fresh; stale when the source moved ("compiled from different source
    or flags") or is gone; the source-alone fallback comparing like the launcher wrote; objects outside the tree
    counted, not refused; a manifest that stamps nothing "unproven", a broken one "unreadable"; and the CLI's exit
    codes (0 fresh - 1 stale, naming the object - 2 unproven/unreadable - 3 no manifest);
  * the stale-object test (plan step 3), end to end: a fake engine built with the launchers on, its wrapper TU
    `#include`ing the model kernel source - the 12-15 shape - with the build system's depfile blind to the
    included file (the test compiler strips the dep-file flags: the dependency edge BLD-5 exists for); the kernel
    source's content changes via a BRANCH SWITCH; the incremental build has nothing to do; `stamp.py verify`
    REFUSES the binary, naming the object and the source; the stale binary still runs the old code; touching the
    wrapper and rebuilding recovers - verify fresh again, the binary now the new code;
  * the link manifest gathers through a static archive (`ar t` + the build dir's object index): the stale object
    here is an archive member, the engines' own shape;
  * --update's glue (step 2) on test_update_cli's fake install: a stamp-current engine whose manifest is stale
    takes the clean rebuild; a legacy engine (no manifest - every pre-BLD-5 binary) builds nothing, the tree
    stamp's answer standing exactly as it always has.

    python3 -m unittest tools.test_stamp -v
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import stamp as ST      # noqa: E402  the one hash, the records, verify
import saguaro as SG    # noqa: E402  (nothing runs on import)
import build_stamp as BS  # noqa: E402  the fake install's current tree stamps
from test_update_cli import FakeInstall  # noqa: E402  (test_nightly's pattern: one suite's harness, reused)

HAVE_GIT = shutil.which("git") is not None
HAVE_CMAKE = shutil.which("cmake") is not None


def _host_cxx() -> str | None:
    for c in ("c++", "g++", "clang++"):
        p = shutil.which(c)
        if p:
            return p
    return None


HAVE_CXX = _host_cxx() is not None


def _scratch_root():
    """Temp files stay under the worktree's git-ignored scratch/ (the run rules), never the system temp."""
    scratch = ROOT / "scratch"
    scratch.mkdir(exist_ok=True)
    return str(scratch)


class ScratchDir(unittest.TestCase):
    """A temp folder under scratch/, removed after the test."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="stamp-test-", dir=_scratch_root()))
        self.addCleanup(shutil.rmtree, self.dir, True)


def sh(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main", *args],
                   cwd=cwd, check=True, capture_output=True)


# ---------------------------------------------------------------- the mechanism's units

class TuHashAndRecords(ScratchDir):
    def test_the_hash_moves_with_the_source_and_is_stable_without_it(self):
        a = ST.tu_hash([("s.cpp", b"int x=1;")], ["-DFOO=1"], "/usr/bin/c++", "GNU")
        self.assertEqual(a, ST.tu_hash([("s.cpp", b"int x=1;")], ["-DFOO=1"], "/usr/bin/c++", "GNU"))
        self.assertNotEqual(a, ST.tu_hash([("s.cpp", b"int x=2;")], ["-DFOO=1"], "/usr/bin/c++", "GNU"))
        self.assertNotEqual(a, ST.tu_hash([("s.cpp", b"int x=1;")], ["-DFOO=2"], "/usr/bin/c++", "GNU"))
        self.assertNotEqual(a, ST.tu_hash([("s.cpp", b"int x=1;")], ["-DFOO=1"], "/usr/bin/clang++", "clang"))
        # paths are not in the hash (a file's content is the file - the record's fields say where the files are):
        # a renamed source with the same content is the same translation unit
        self.assertEqual(a, ST.tu_hash([("renamed.cpp", b"int x=1;")], ["-DFOO=1"], "/usr/bin/c++", "GNU"))
        # the closure, not just the named source: a second file in the list moves the hash
        self.assertNotEqual(a, ST.tu_hash([("s.cpp", b"int x=1;"), ("h.inc", b"1")], ["-DFOO=1"],
                                          "/usr/bin/c++", "GNU"))

    def test_normalize_flags_keeps_the_semantics_and_drops_the_plumbing(self):
        toks = ["-MD", "-MT", "obj.o", "-MF", "obj.o.d", "-o", "obj.o", "-c", "/src/k.cpp",
                "-DFOO=1", "-I/inc", "-std=c++20"]
        self.assertEqual(ST.normalize_flags(toks, ["/src/k.cpp"], "obj.o"),
                         ["-DFOO=1", "-I/inc", "-std=c++20"])
        # the attached forms go too, and "-o" never survives without its value
        self.assertEqual(ST.normalize_flags(["-MFobj.d", "-oobj.o", "-c", "/src/k.cpp"], ["/src/k.cpp"], "obj.o"),
                         [])

    def test_split_launcher_takes_both_invocation_shapes(self):
        # the documented preamble (with the front-end ids of newer CMake) ...
        self.assertEqual(ST.split_launcher(["CXX", "GNU", "12.2", "clang", "15.0", "--",
                                            "/usr/bin/c++", "-c", "x.cpp"]),
                         ("/usr/bin/c++", ["-c", "x.cpp"], "GNU"))
        # ... and the bare form the generator actually uses here
        self.assertEqual(ST.split_launcher(["/usr/bin/c++", "-c", "x.cpp"]), ("/usr/bin/c++", ["-c", "x.cpp"], ""))
        self.assertEqual(ST.split_launcher([]), (None, [], ""))

    def test_find_output_and_find_sources(self):
        self.assertEqual(ST.find_output(["-o", "a.o", "-c", "s.cpp"]), "a.o")
        self.assertEqual(ST.find_output(["-c", "s.cpp", "-o", "a.o"]), "a.o")
        self.assertEqual(ST.find_output(["-oa.o", "-c", "s.cpp"]), "a.o")
        self.assertIsNone(ST.find_output(["-c", "s.cpp"]))
        # (on Windows a token starting with "/" is cl's flag - /I, /D ... - so the source there is named with a
        #  backslash path; the parse under test is the same: a bare token with a source extension)
        k = "/src/k.cpp" if os.name != "nt" else r"\src\k.cpp"
        self.assertEqual(ST.find_sources(["-MD", "-MT", "a.o", "-MF", "a.o.d", "-o", "a.o", "-c", k]), [k])
        self.assertEqual(ST.find_sources(["-include", "pre.h", k]), [k])
        a, b = ("/src/a.cpp", "/src/b.cpp") if os.name != "nt" else (r"\src\a.cpp", r"\src\b.cpp")
        self.assertEqual(ST.find_sources(["-DFOO=1", a, b]), [a, b])

    def test_find_link_output(self):
        self.assertEqual(ST.find_link_output(["-Wl,x", "a.o", "-o", "engine"]), "engine")
        self.assertEqual(ST.find_link_output(["a.o", "-o", "engine", "-lm"]), "engine")

    def test_parse_dep_file_joins_continuations_and_drops_the_target(self):
        text = "obj.o: /src/k.cpp /inc/one.h \\\n  /inc/two.h\n"
        self.assertEqual(ST.parse_dep_file(text, Path("/cwd")),
                         [Path("/src/k.cpp"), Path("/inc/one.h"), Path("/inc/two.h")])
        self.assertEqual(ST.parse_dep_file("obj.o: rel.h", Path("/cwd")), [Path("/cwd/rel.h")])

    def test_sidecar_and_manifest_round_trip(self):
        obj = self.dir / "CMakeFiles" / "t.dir" / "k.cpp.o"
        obj.parent.mkdir(parents=True)
        obj.write_bytes(b"\x7fELF")
        rec = {"format": ST.TU_FORMAT, "object": str(obj), "source": "/src/k.cpp", "sources": ["/src/k.cpp"],
               "flags": ["-DFOO=1"], "compiler": "/usr/bin/c++", "compiler_id": "GNU", "cwd": str(self.dir),
               "tu_hash": "ab" * 32}
        ST.write_sidecar(obj, rec)
        self.assertTrue(ST.sidecar_path(obj).name.endswith(ST.SIDE_SUFFIX))
        self.assertEqual(ST.read_sidecar(obj), rec)
        self.assertIsNone(ST.read_sidecar(self.dir / "nowhere.o"))
        exe = self.dir / "engine"
        man = {"format": ST.MANIFEST_FORMAT, "binary": str(exe), "linker": "/usr/bin/c++",
               "objects": [{"object": str(obj), "state": "stamped"}], "archives": []}
        ST.write_manifest(exe, man)
        self.assertEqual(ST.read_manifest(ST.manifest_path(exe)), man)
        self.assertEqual(ST.find_manifest(exe), ST.manifest_path(exe))
        self.assertIsNone(ST.find_manifest(self.dir / "other"))

    def test_find_manifest_checks_beside_two_levels_up_and_the_search_dirs(self):
        exe = self.dir / "qfn" / "saguaro-qfn"
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b"x")
        (exe.parent / ("saguaro-qfn" + ST.MANIFEST_SUFFIX)).write_text("{}")
        self.assertEqual(ST.find_manifest(exe), exe.parent / ("saguaro-qfn" + ST.MANIFEST_SUFFIX))
        other = self.dir / "elsewhere" / "saguaro-qfn"
        other.parent.mkdir(parents=True)
        other.write_bytes(b"x")
        (self.dir / "build").mkdir()
        (self.dir / "build" / ("saguaro-qfn" + ST.MANIFEST_SUFFIX)).write_text("{}")
        self.assertEqual(ST.find_manifest(other, search_dirs=(self.dir / "build",)),
                         self.dir / "build" / ("saguaro-qfn" + ST.MANIFEST_SUFFIX))

    @unittest.skipUnless(HAVE_CXX, "no host C++ compiler")
    def test_dep_closure_runs_the_compiler_pass_and_fails_open(self):
        src = self.dir / "k.cpp"
        inc = self.dir / "k_body.inc"
        src.write_text('#include "k_body.inc"\nint answer(){return answer();}\n')
        inc.write_text("int answer(){return 42;}\n")
        closure = ST.dep_closure(_host_cxx(), [], [str(src)], cwd=str(self.dir))
        self.assertIsNotNone(closure)
        # (Apple's clang lists its SDK's SDKSettings.json in every dep file, -MMD or not)
        self.assertEqual([Path(p).name for p in closure if Path(p).name != "SDKSettings.json"], ["k.cpp", "k_body.inc"])
        # a compiler that will not preprocess: None - the source-alone fallback, the one verify takes too
        self.assertIsNone(ST.dep_closure("/nonexistent/cc", [], [str(src)], cwd=str(self.dir)))

    @unittest.skipIf(os.name == "nt", "the fake nvcc is a shell script")
    def test_dep_closure_retries_the_dep_options_through_the_host_driver(self):
        # (PLAN-old-compiler-gate item 4: nvcc 12.0 refuses '-MD'/'-MMD' when '-E' is also specified - "nvcc
        # fatal" - so every .cu TU's closure pass fell to the source-alone fallback ("would not preprocess it"
        # in stamp_cc) and the included files, the included .cu BLD-5 exists for, stayed out of the hash.  The
        # fake refuses exactly that and takes the -Xcompiler pass-through, writing the same dep file.)
        src = self.dir / "k.cu"
        inc = self.dir / "k_body.inc"
        src.write_text('#include "k_body.inc"\n')
        inc.write_text("int x;\n")
        calls = self.dir / "calls"
        fake = self.dir / "fake-nvcc"
        fake.write_text(f"""#!/bin/bash
echo "call: $*" >> "{calls}"
all="$*"
case "$all" in
  *-Xcompiler=-MMD*) mode=pass ;;
  *) mode=direct ;;
esac
if [ "$mode" = direct ]; then
  case "$all" in
    *-MMD*) echo "nvcc fatal   : '-MD'/'-MMD' is not supported when '-E' is also specified" >&2
            exit 1 ;;
  esac
fi
out=
if [ "$mode" = pass ]; then
  for a in "$@"; do case "$a" in -Xcompiler=-MF,*) out="${{a#-Xcompiler=-MF,}}";; esac; done
else
  prev=
  for a in "$@"; do [ "$prev" = "-MF" ] && out="$a"; prev="$a"; done
fi
src=
for a in "$@"; do case "$a" in *.cu) src="$a";; esac; done
printf 'obj: %s {inc}\\n' "$src" > "$out"
""".replace("{inc}", str(inc)), encoding="utf-8")
        fake.chmod(fake.stat().st_mode | 0o111)
        closure = ST.dep_closure(str(fake), ["-x", "cu"], [str(src)], cwd=str(self.dir))
        self.assertIsNotNone(closure)
        self.assertEqual([Path(p).name for p in closure], ["k.cu", "k_body.inc"])
        # the direct pass went first and was refused; the pass-through ran second, with the dep options
        logged = calls.read_text().splitlines()
        self.assertEqual(len(logged), 2)
        self.assertIn("-MMD", logged[0])
        self.assertNotIn("-Xcompiler", logged[0])
        self.assertIn("-Xcompiler=-MMD", logged[1])
        self.assertIn("-Xcompiler=-MF,", logged[1])

    @unittest.skipIf(os.name == "nt", "the fake nvcc is a shell script")
    def test_dep_closure_fails_open_when_both_passes_refuse(self):
        src = self.dir / "k.cu"
        src.write_text("int x;\n")
        fake = self.dir / "fake-nvcc"
        fake.write_text("#!/bin/bash\necho 'nvcc fatal: no' >&2\nexit 1\n", encoding="utf-8")
        fake.chmod(fake.stat().st_mode | 0o111)
        self.assertIsNone(ST.dep_closure(str(fake), [], [str(src)], cwd=str(self.dir)))


# ---------------------------------------------------------------- verify's verdicts
# (synthetic manifests: the entries name a compiler that cannot run, so verify and the record both take the
#  source-alone fallback - the two sides agree by construction, and no compiler is needed here)

def _synthetic_record(dir_: Path, name: str, content: bytes) -> dict:
    src = dir_ / name
    src.write_bytes(content)
    obj = dir_ / (name + ".o")
    obj.write_bytes(b"\x7fELF")
    comp = "/nonexistent/cc"
    return {"format": ST.TU_FORMAT, "object": str(obj), "source": str(src), "sources": [str(src)],
            "flags": [], "compiler": comp, "compiler_id": "none", "cwd": str(dir_),
            "tu_hash": ST.tu_hash([(str(src), content)], [], comp, "none")}


def _manifest_with(dir_: Path, records: list, unstamped: int = 0) -> Path:
    exe = dir_ / "engine"
    exe.write_bytes(b"\x7fELF")
    objects = [{"object": r["object"], "state": "stamped", "tu_hash": r["tu_hash"], "source": r["source"],
                "sources": r["sources"], "flags": r["flags"], "compiler": r["compiler"],
                "compiler_id": r["compiler_id"], "cwd": r["cwd"]} for r in records]
    objects += [{"object": str(dir_ / f"u{i}.o"), "state": "unstamped"} for i in range(unstamped)]
    man = {"format": ST.MANIFEST_FORMAT, "binary": str(exe), "linker": "/usr/bin/c++",
           "objects": objects, "archives": []}
    ST.write_manifest(exe, man)
    return ST.manifest_path(exe)


class VerifyVerdicts(ScratchDir):
    def test_fresh_when_the_source_is_the_one_the_record_was_built_from(self):
        mpath = _manifest_with(self.dir, [_synthetic_record(self.dir, "k.cpp", b"int x=1;")])
        verdict, stale, notes = ST.verify_manifest(mpath, self.dir)
        self.assertEqual((verdict, stale), ("fresh", []))

    def test_stale_when_the_source_moved_after_the_compile(self):
        mpath = _manifest_with(self.dir, [_synthetic_record(self.dir, "k.cpp", b"int x=1;")])
        (self.dir / "k.cpp").write_bytes(b"int x=2;")          # (the branch switch: content, not the build)
        verdict, stale, notes = ST.verify_manifest(mpath, self.dir)
        self.assertEqual(verdict, "stale")
        self.assertEqual(len(stale), 1)
        self.assertIn("different source or flags", stale[0]["reason"])
        self.assertTrue(stale[0]["object"].endswith("k.cpp.o"))

    def test_stale_when_the_source_is_gone(self):
        mpath = _manifest_with(self.dir, [_synthetic_record(self.dir, "k.cpp", b"int x=1;")])
        (self.dir / "k.cpp").unlink()
        verdict, stale, _ = ST.verify_manifest(mpath, self.dir)
        self.assertEqual(verdict, "stale")
        self.assertEqual(stale[0]["reason"], "source gone")

    def test_the_source_alone_fallback_compares_like_the_launcher_wrote(self):
        # the record's compiler cannot run: verify takes the source-alone fallback - and so did the launcher when
        # it wrote the record, so an unchanged source still verifies fresh (the two sides cannot drift apart)
        rec = _synthetic_record(self.dir, "k.cpp", b"int x=1;")
        rec["tu_hash"] = ST.tu_hash([(rec["source"], b"int x=1;")], [], rec["compiler"], rec["compiler_id"])
        mpath = _manifest_with(self.dir, [rec])
        self.assertEqual(ST.verify_manifest(mpath, self.dir)[0], "fresh")
        (self.dir / "k.cpp").write_bytes(b"int x=9;")
        self.assertEqual(ST.verify_manifest(mpath, self.dir)[0], "stale")

    def test_objects_outside_the_tree_are_counted_not_refused(self):
        rec = _synthetic_record(self.dir, "k.cpp", b"int x=1;")
        other = self.dir.parent / (self.dir.name + "-outside")
        other.mkdir(exist_ok=True)
        self.addCleanup(shutil.rmtree, other, True)
        rec2 = _synthetic_record(other, "ext.cpp", b"int y=1;")
        rec2["source"], rec2["sources"] = str(other / "ext.cpp"), [str(other / "ext.cpp")]
        mpath = _manifest_with(self.dir, [rec2])
        verdict, stale, notes = ST.verify_manifest(mpath, self.dir)
        self.assertEqual((verdict, stale), ("unproven", []))     # (nothing IN the tree was checked)
        self.assertTrue(any("outside the tree" in n for n in notes), notes)

    def test_unproven_and_unreadable(self):
        mpath = _manifest_with(self.dir, [], unstamped=2)
        verdict, stale, notes = ST.verify_manifest(mpath, self.dir)
        self.assertEqual((verdict, stale), ("unproven", []))
        self.assertTrue(any("carry no stamp" in n for n in notes), notes)
        broken = self.dir / "broken.sagmanifest.json"
        broken.write_text("{not json")
        self.assertEqual(ST.verify_manifest(broken, self.dir)[0], "unreadable")

    def test_the_cli_exit_codes(self):
        good = _manifest_with(self.dir, [_synthetic_record(self.dir, "k.cpp", b"int x=1;")])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = ST.main(["verify", str(self.dir / "engine"), "--root", str(self.dir)])
        self.assertEqual(rc, 0)
        self.assertIn("fresh", out.getvalue())
        (self.dir / "k.cpp").write_bytes(b"int x=2;")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = ST.main(["verify", str(self.dir / "engine"), "--root", str(self.dir), "--manifest", str(good)])
        self.assertEqual(rc, 1)
        self.assertIn("NOT this tree's", out.getvalue())
        self.assertIn("k.cpp.o", out.getvalue())                # (the refusal names the object)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = ST.main(["verify", str(self.dir / "no-such-engine")])
        self.assertEqual(rc, 3)                                  # (no manifest: a pre-BLD-5 binary)


# ---------------------------------------------------------------- the stale-object test (plan step 3)

@unittest.skipUnless(HAVE_GIT and HAVE_CMAKE and HAVE_CXX, "git, cmake and a host C++ compiler are all needed")
@unittest.skipIf(os.name == "nt", "the test compiler is a bash script CMake cannot run on Windows; the "
                 "stale-object verdict it checks end to end is covered by UpdateGlue's synthetic manifests "
                 "and by stamp.py's own verify tests, which run there")
class StaleObjectTest(ScratchDir):
    """The plan's step 3, end to end on a real CMake build: build a fake engine whose wrapper TU #includes the
    model kernel source (the 12-15 shape - kernels_qwen4.cu including <name>.cu), with the launchers on and the
    build system's depfile blind to the included file; change the kernel source's content via a branch switch;
    the incremental build has nothing to do; verify must refuse, naming the object."""

    def setUp(self):
        super().setUp()
        self.proj = self.dir / "proj"
        (self.proj / "src").mkdir(parents=True)
        (self.proj / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.24)\n"
            "project(fake_engine CXX)\n"
            "add_library(kernlib STATIC src/kernels.cpp)\n"          # (the engines' shape: the kernel object
            "add_executable(fake_engine src/main.cpp)\n"             #  links through a static archive)
            "target_link_libraries(fake_engine PRIVATE kernlib)\n")
        (self.proj / "src" / "main.cpp").write_text(
            "int kern_answer();\n"
            "int main(){return kern_answer()==42?0:1;}\n")
        # the 12-15 shape: the wrapper defines the model's geometry and #includes the model's kernel source -
        # the file a branch switch would change, and the one a depfile that missed the include would not rebuild
        (self.proj / "src" / "kernels.cpp").write_text(
            "#define FAKE_KGEO 1\n"
            '#include "kernels_body.cpp"\n'
            "int kern_answer(){return answer();}\n")
        (self.proj / "src" / "kernels_body.cpp").write_text("int answer(){return 42;}\n")
        # the test compiler: every COMPILE loses its dep-file flags (the build system cannot see the #included
        # file - the dependency edge BLD-5 exists for); the launcher's own closure pass carries -E and needs its
        # -MMD, so that one goes through untouched
        self.nodeps = self.dir / "cxx_nodeps.sh"
        self.nodeps.write_text(
            "#!/bin/bash\n"
            f'REAL="{_host_cxx()}"\n' +
            "for a in \"$@\"; do\n"
            "  if [ \"$a\" = \"-E\" ]; then exec \"$REAL\" \"$@\"; fi\n"
            "done\n"
            "args=()\nskip=0\n"
            "for a in \"$@\"; do\n"
            "  if [ $skip = 1 ]; then skip=0; continue; fi\n"
            "  case \"$a\" in\n"
            "    -MMD|-MD|-MP) ;;\n"
            "    -MF|-MT) skip=1 ;;\n"
            "    *) args+=(\"$a\") ;;\n"
            "  esac\n"
            "done\n"
            "exec \"$REAL\" \"${args[@]}\"\n")
        self.nodeps.chmod(0o755)
        sh(self.proj, "init")
        sh(self.proj, "add", "CMakeLists.txt", "src/main.cpp", "src/kernels.cpp", "src/kernels_body.cpp")
        sh(self.proj, "commit", "-m", "fresh")
        # a branch carrying the changed kernel source - the branch switch below lands on it
        sh(self.proj, "checkout", "-q", "-b", "bld5-stale")
        (self.proj / "src" / "kernels_body.cpp").write_text("int answer(){return 43;}\n")
        sh(self.proj, "commit", "-am", "the changed kernel source")
        sh(self.proj, "checkout", "-q", "main")
        self.build = self.dir / "build"
        conf = [shutil.which("cmake"), "-S", str(self.proj), "-B", str(self.build),
                f"-DCMAKE_CXX_COMPILER={self.nodeps}",
                f"-DCMAKE_CXX_COMPILER_LAUNCHER={ROOT / 'tools' / 'stamp_cc.py'}",
                f"-DCMAKE_CXX_LINKER_LAUNCHER={ROOT / 'tools' / 'stamp_link.py'}"]
        if shutil.which("ninja"):
            conf += ["-G", "Ninja"]
        subprocess.run(conf, check=True, capture_output=True, cwd=str(self.dir))
        self.exe = self.build / "fake_engine"
        self.kern_obj = self.build / "CMakeFiles" / "kernlib.dir" / "src" / "kernels.cpp.o"
        self.manifest = ST.manifest_path(self.exe)

    def _build(self):
        subprocess.run([shutil.which("cmake"), "--build", str(self.build)], check=True,
                       capture_output=True, cwd=str(self.dir))

    def _verify(self) -> tuple:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = ST.main(["verify", str(self.exe), "--root", str(self.proj)])
        return rc, out.getvalue()

    def _sidecar(self):
        return json.loads(ST.sidecar_path(self.kern_obj).read_text(encoding="utf-8"))

    def test_the_build_stamps_every_object_and_the_manifest_gathers_them(self):
        self._build()
        self.assertTrue(self.exe.is_file())
        self.assertEqual(subprocess.run([str(self.exe)]).returncode, 0)   # (the fresh build: answer()==42)
        side = self._sidecar()
        self.assertEqual(side["format"], ST.TU_FORMAT)
        self.assertEqual(side["source"], str(self.proj / "src" / "kernels.cpp"))
        # the closure - the compiler's own pass, not the build system's depfile - covers the #included file:
        # the point of the closure over the depfile the 12-15 bug missed
        self.assertIn(str(self.proj / "src" / "kernels_body.cpp"), [str(p) for p in _closure_of(side)])
        man = json.loads(self.manifest.read_text(encoding="utf-8"))
        states = {Path(o["object"]).name: o["state"] for o in man["objects"]}
        self.assertEqual(states.get("kernels.cpp.o"), "stamped")          # (through the archive: matched)
        self.assertEqual(states.get("main.cpp.o"), "stamped")             # (direct)
        self.assertEqual([a["state"] for a in man["archives"]], ["expanded"])
        self.assertEqual(man["archives"][0]["matched"], 1)
        rc, out = self._verify()
        self.assertEqual((rc, "NOT this tree's" in out), (0, False))
        self.assertIn("fresh", out)

    def test_a_branch_switch_without_a_dependency_edge_is_refused_object_by_object(self):
        self._build()
        recorded = self._sidecar()["tu_hash"]
        # the branch switch: the kernel source's content changes; the build system has no edge to it
        sh(self.proj, "checkout", "-q", "bld5-stale")
        self.assertEqual((self.proj / "src" / "kernels_body.cpp").read_text(), "int answer(){return 43;}\n")
        self._build()                                    # (the incremental build: nothing to do ...)
        self.assertEqual(self._sidecar()["tu_hash"], recorded)   # (... the object is untouched ...)
        self.assertEqual(subprocess.run([str(self.exe)]).returncode, 0)   # (... and still runs the old code)
        rc, out = self._verify()
        self.assertEqual(rc, 1)                          # verify REFUSES it ...
        self.assertIn("kernels.cpp.o", out)              # ... naming the object ...
        self.assertIn("kernels.cpp", out)                # ... and its source
        self.assertIn("different source or flags", out)
        # the recovery: the wrapper touched, so the build recompiles it from the new tree - and verifies fresh
        os.utime(self.proj / "src" / "kernels.cpp", None)
        self._build()
        self.assertEqual(subprocess.run([str(self.exe)]).returncode, 1)   # (now the new code: answer()==43)
        rc, out = self._verify()
        self.assertEqual((rc, "NOT this tree's" in out), (0, False))

    def test_a_manifest_beside_an_installed_copy_is_found_two_ways(self):
        self._build()
        installed = self.dir / "install" / "bin"
        installed.mkdir(parents=True)
        shutil.copy2(self.exe, installed / "fake_engine")
        rc, _ = self._verify()
        self.assertEqual(rc, 0)
        # find_manifest's search dirs reach the build's manifest from an install path without one beside it
        found = ST.find_manifest(installed / "fake_engine", search_dirs=(self.build,))
        self.assertEqual(found, self.manifest)


def _closure_of(side: dict) -> list:
    """The closure the record's hash was built over, recomputed the way the launcher built it (the test asserts
    the #included file is IN it - the point of the closure pass over the build system's depfile)."""
    closure = ST.dep_closure(side["compiler"], side["flags"], side["sources"], cwd=side["cwd"])
    return closure if closure is not None else side["sources"]


# ---------------------------------------------------------------- --update's glue (step 2)

class UpdateGlue(unittest.TestCase):
    """do_update on test_update_cli's fake install: the tree stamp's verdict is "current" for both engines (their
    stamp records are the tree's); the object check then tells the two apart - GLM's carries a manifest whose
    object is not the tree's (clean rebuild), DeepSeek's carries none (a pre-BLD-5 engine: nothing to do)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=_scratch_root()))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _current_stamps(self, inst):
        for t in ("maya", "maya-ds4"):
            BS.write_stamp(inst.build / f"{t}.stamp", t, {}, BS.compute_stamp(inst.root, t, {}))

    def test_a_stale_object_engine_takes_the_clean_rebuild(self):
        inst = FakeInstall(self.tmp / "prod")
        # GLM's engine: a manifest whose one object's source does not match what compiled it.  The source sits
        # outside src/ and include/: the update moves untracked files there aside, which would change both stamps
        src = inst.root / "kernsrc" / "kern.cpp"
        src.parent.mkdir(parents=True)
        src.write_bytes(b"int x=1;\n")                     # (write_bytes: write_text would put \r\n on Windows
                                                           #  and the file's bytes would no longer be the hash's)
        self._current_stamps(inst)
        comp = "/nonexistent/cc"
        rec = {"format": ST.TU_FORMAT, "object": str(inst.build / "kern.cpp.o"), "source": str(src),
               "sources": [str(src)], "flags": [], "compiler": comp, "compiler_id": "none", "cwd": str(inst.root),
               "tu_hash": ST.tu_hash([(str(src), b"int x=OLD;\n")], [], comp, "none")}
        man = {"format": ST.MANIFEST_FORMAT, "binary": str(inst.exe["glm"]), "linker": comp,
               "objects": [{"object": rec["object"], "state": "stamped", "tu_hash": rec["tu_hash"],
                            "source": rec["source"], "sources": rec["sources"], "flags": rec["flags"],
                            "compiler": comp, "compiler_id": "none", "cwd": rec["cwd"]}], "archives": []}
        ST.write_manifest(inst.exe["glm"], man)
        built = []
        rc = inst.run_update(built)
        self.assertEqual(rc, 0)
        self.assertEqual(built, ["maya"])                        # (GLM: the stale object's clean rebuild ...)
        self.assertEqual(inst.exe["glm"].read_text(), "engine-maya-after")
        self.assertEqual(inst.exe["ds4"].read_text(), "engine-ds4-before")   # (... DeepSeek, legacy: untouched)

    def test_a_legacy_engine_builds_nothing(self):
        inst = FakeInstall(self.tmp / "prod")
        self._current_stamps(inst)                                # (both stamps current; neither has a manifest:
        built = []                                                #  every pre-BLD-5 engine answers as before)
        rc = inst.run_update(built)
        self.assertEqual((rc, built), (0, []))

    def test_engine_object_stamp_verdict_answers_each_shape(self):
        inst = FakeInstall(self.tmp / "prod")
        cfg = {"exe": str(inst.exe["glm"])}
        with patch.object(SG, "ROOT", inst.root), patch.object(SG, "BUILD", inst.build):
            self.assertEqual(SG.engine_object_stamp_verdict(cfg), ("legacy", None))
            src = inst.root / "k.cpp"
            src.write_bytes(b"int x=1;\n")                 # (write_bytes: see test_a_stale_object_engine - the
                                                           #  record's hash is of the file's exact bytes)
            comp = "/nonexistent/cc"
            rec = {"object": str(inst.build / "k.o"), "source": str(src), "sources": [str(src)], "flags": [],
                   "compiler": comp, "compiler_id": "none", "cwd": str(inst.root),
                   "tu_hash": ST.tu_hash([(str(src), b"int x=1;\n")], [], comp, "none")}
            man = {"format": ST.MANIFEST_FORMAT, "binary": str(inst.exe["glm"]), "linker": comp,
                   "objects": [{"object": rec["object"], "state": "stamped", **{k: rec[k] for k in
                               ("tu_hash", "source", "sources", "flags", "compiler", "compiler_id", "cwd")}}],
                   "archives": []}
            ST.write_manifest(inst.exe["glm"], man)
            self.assertEqual(SG.engine_object_stamp_verdict(cfg), ("fresh", None))
            src.write_text("int x=2;\n")
            v, detail = SG.engine_object_stamp_verdict(cfg)
            self.assertEqual(v, "stale")
            self.assertIn("k.o", detail)
            ST.write_manifest(inst.exe["glm"], {"format": ST.MANIFEST_FORMAT, "binary": "x", "objects": []})
            self.assertEqual(SG.engine_object_stamp_verdict(cfg)[0], "unproven")


if __name__ == "__main__":
    unittest.main()