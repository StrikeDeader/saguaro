#!/usr/bin/env python3
"""tools/test_engine_package.py - the prebuilt engine packages, CPU only (PLAN-migration P11 item 6, D-014/D-015).

The plan's test, one flow and its refusal: a fake stock build dir is packed (tools/package/build_package.py), the
package installed (saguaro.py's install_engine_package) and the engine lookup (saguaro.py's find_installed_engine)
finds it; a tampered package - a file's bytes changed under the manifest's hash - is refused and installs nothing.
Around that flow: the manifest carries what the plan names (the build stamp, the arch list, the toolchain, a sha256
per file), the .zip (Windows) format round-trips as the .tar.zst (Linux) one does, a build dir with no engine in it
is refused, and the installed engine is recorded the way a local build is (build_stamp.read_stamp reads the written
stamp, the build meta carries the archs/targets/entrypoints) so --update and the build-stamp check treat it the same.

Every test runs on a fake build dir under scratch/ (the house rule: the suite writes only under scratch/ and the
temp dir; this module keeps its temp dirs under scratch/ too) - no GPU, no engine binary, no nvidia-smi, no network:
the packager reads a folder and writes an archive, the installer hashes files and copies them.

    /opt/llm/saguaro/.venv/bin/python -m unittest tools.test_engine_package -v
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import saguaro as SG                                              # noqa: E402  the install side under test
from package import build_package as BP                           # noqa: E402  the packager under test

SCRATCH = ROOT / "scratch"
STAMP_VALUE = "0123456789abcdef0123456789abcdef"                  # a 32-hex build stamp, as tools/build_stamp.py keeps


def make_build_dir(root: Path, *, target: str = "saguaro-qfn", subdir: str = "qfn", archs=("75", "86"),
                   toolchain: str = "cuda 12.8", stamp: str | None = STAMP_VALUE, engine: bytes = b"ENGINE-BYTES",
                   with_lib: bool = True, with_device: bool = True, with_meta: bool = True) -> Path:
    """A fake stock build dir in the shape a real one has: the engine (build/qfn/saguaro-qfn), the K-quant library
    and strata-device beside it, the build meta (MAYA-BUILD.json) and the build stamp (<target>.stamp).  subdir ""
    puts the engine at the top (the top project's shape); with_meta/with_lib/with_device/stamp=False leave a part
    out for the refusal tests."""
    b = root / "build"
    engine_dir = b / subdir if subdir else b
    engine_dir.mkdir(parents=True, exist_ok=True)
    exe = engine_dir / target
    exe.write_bytes(engine)
    exe.chmod(0o755)
    if with_lib:
        (engine_dir / "libsaguaro_kq.so").write_bytes(b"KQ-LIB-BYTES")
    if with_device:
        device = engine_dir / ("strata-device" + (".exe" if SG.WIN else ""))
        device.write_bytes(b"DEVICE-BYTES")
        device.chmod(0o755)
    if with_meta:
        (b / "MAYA-BUILD.json").write_text(
            json.dumps({"targets": [target], "archs": list(archs), "lib_dirs": ["/opt/cuda/lib64"]}), encoding="utf-8")
    if stamp is not None:
        (b / f"{target}.stamp").write_text(json.dumps(
            {"format": "saguaro-engine-stamp-v1", "target": target, "stamp": stamp,
             "options": {"backend": "cuda", "toolkit": toolchain, "archs": list(archs)}}), encoding="utf-8")
    return b


class PackageCase(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(dir=str(SCRATCH))
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def pack(self, build_dir, out=None, **kw) -> Path:
        out = Path(out) if out else self.root / "package.tar.zst"
        BP.build_package(build_dir, out, **kw)
        return out

    def tamper(self, package: Path, rel: str, new_bytes: bytes, out=None) -> Path:
        """Re-pack `package` with one payload file's bytes changed under the unchanged manifest: the archive says
        one thing and holds another, which is what a tampered or corrupted package is.  Returns the tampered path."""
        out = Path(out) if out else self.root / "tampered.tar.zst"
        staging = self.root / "tamper-src"
        manifest = BP.unpack_package(package, staging)
        target = staging / rel
        target.write_bytes(new_bytes)
        payload = [(item["path"], staging / item["path"], (staging / item["path"]).stat().st_mode & 0o777)
                   for item in manifest["files"]]
        BP.write_archive(payload, manifest, out)
        return out


class TestPackager(PackageCase):
    @unittest.skipUnless(shutil.which("zstd"), "no zstd program here: a .tar.zst package needs it")
    def test_manifest_carries_the_plans_fields(self):
        b = make_build_dir(self.root)
        manifest = BP.build_package(b, self.root / "p.tar.zst", backend="cuda")
        self.assertEqual(manifest["format"], BP.PACKAGE_FORMAT)
        self.assertEqual(manifest["build_stamp"], STAMP_VALUE)          # the build stamp
        self.assertEqual(manifest["archs"], ["75", "86"])               # the arch list
        self.assertEqual(manifest["toolchain"], "cuda 12.8")            # the toolchain
        self.assertEqual(manifest["backend"], "cuda")
        self.assertEqual(manifest["entrypoints"], {"saguaro-qfn": "qfn/saguaro-qfn"})
        paths = {item["path"] for item in manifest["files"]}
        self.assertEqual(paths, {"qfn/saguaro-qfn", "qfn/libsaguaro_kq.so",
                                 "qfn/strata-device" + (".exe" if SG.WIN else "")})
        for item in manifest["files"]:                                 # a sha256 + size per file
            self.assertEqual(len(item["sha256"]), 64)
            self.assertEqual(item["bytes"], (b / item["path"]).stat().st_size)
            self.assertEqual(item["sha256"], BP.sha256_file(b / item["path"]))

    @unittest.skipUnless(shutil.which("zstd"), "no zstd program here: a .tar.zst package needs it")
    def test_toolchain_and_archs_default_to_the_builds_own_record(self):
        b = make_build_dir(self.root, archs=("80",), toolchain="cuda 13.0")
        manifest = BP.build_package(b, self.root / "p.tar.zst")          # no --backend/--toolchain/--archs
        self.assertEqual(manifest["backend"], "cuda")
        self.assertEqual(manifest["toolchain"], "cuda 13.0")
        self.assertEqual(manifest["archs"], ["80"])

    @unittest.skipUnless(shutil.which("zstd"), "no zstd program here: a .tar.zst package needs it")
    def test_top_project_layout_packages_too(self):
        b = make_build_dir(self.root, target="saguaro-glm", subdir="", with_lib=False, with_device=False)
        manifest = BP.build_package(b, self.root / "p.tar.zst", backend="cuda")
        self.assertEqual(manifest["entrypoints"], {"maya": "saguaro-glm"})   # the program maps to its target
        self.assertEqual({item["path"] for item in manifest["files"]}, {"saguaro-glm"})

    @unittest.skipUnless(shutil.which("zstd"), "no zstd program here: a .tar.zst package needs it")
    def test_device_tool_rides_with_the_engine(self):
        b = make_build_dir(self.root, target="saguaro-glm", subdir="", with_lib=False, with_device=True)
        manifest = BP.build_package(b, self.root / "p.tar.zst", backend="cuda")
        self.assertEqual({item["path"] for item in manifest["files"]},
                         {"saguaro-glm", "strata-device" + (".exe" if SG.WIN else "")})

    def test_build_dir_without_an_engine_is_refused(self):
        b = self.root / "build"
        b.mkdir()
        with self.assertRaises(BP.PackageError):
            BP.build_package(b, self.root / "p.tar.zst")

    def test_zip_and_tar_zst_round_trip(self):
        b = make_build_dir(self.root)
        for name in ("p.tar.zst", "p.zip") if shutil.which("zstd") else ("p.zip",):
            with self.subTest(fmt=name):
                out = self.pack(b, self.root / name)
                staging = self.root / f"unpacked-{name.replace('.', '-')}"
                manifest = BP.unpack_package(out, staging)
                BP.verify_payload(manifest, staging)
                self.assertEqual(manifest["entrypoints"], {"saguaro-qfn": "qfn/saguaro-qfn"})
                self.assertTrue((staging / "qfn" / "saguaro-qfn").is_file())


    def test_check_manifest_normalizes_the_paths_it_checks(self):
        """NITS-141 p11-prebuilt-packages N2: the checked manifest carries the normalised path, so the install (which
        copies item["path"] raw) copies the same file verify_payload checked - a manifest spelling a path with a
        backslash no longer makes the two disagree (the sha256 was checked against one file, install would have copied
        another).  The file entry and the entrypoint are both normalised in place."""
        manifest = {"format": BP.PACKAGE_FORMAT, "version": "1", "platform": "linux-x86_64", "backend": "cuda",
                    "entrypoints": {"t": "sub\\file"},
                    "files": [{"path": "sub\\file", "sha256": "0" * 64, "bytes": 0}]}
        checked = BP._check_manifest(manifest)
        self.assertEqual(checked["files"][0]["path"], "sub/file")        # (normalised in place: verify and install agree)
        self.assertEqual(checked["entrypoints"]["t"], "sub/file")        # (the entrypoint too)
        self.assertEqual(BP._plain_relative(checked["files"][0]["path"]), checked["files"][0]["path"])

    def test_check_manifest_still_rejects_a_path_leaving_the_package(self):
        """The normalisation above does not loosen the check: a "../" path is still a refusal."""
        manifest = {"format": BP.PACKAGE_FORMAT, "version": "1", "platform": "linux-x86_64", "backend": "cuda",
                    "entrypoints": {"t": "../evil"},
                    "files": [{"path": "../evil", "sha256": "0" * 64, "bytes": 0}]}
        with self.assertRaises(BP.PackageError):
            BP._check_manifest(manifest)


class TestInstall(PackageCase):
    @unittest.skipUnless(shutil.which("zstd"), "no zstd program here: a .tar.zst package needs it")
    def test_package_install_lookup_finds_the_engine(self):
        b = make_build_dir(self.root)
        package = self.pack(b)
        engine_dir = self.root / "engine"
        record = SG.install_engine_package(package, engine_dir)
        self.assertEqual(record["targets"], ["saguaro-qfn"])
        self.assertEqual(record["primary"], "saguaro-qfn")
        # the files are there, the engine executable
        engine = engine_dir / "qfn" / "saguaro-qfn"
        self.assertTrue(engine.is_file())
        self.assertEqual(engine.read_bytes(), b"ENGINE-BYTES")
        self.assertTrue((engine_dir / "qfn" / "libsaguaro_kq.so").is_file())
        self.assertTrue((engine_dir / "qfn" / ("strata-device" + (".exe" if SG.WIN else ""))).is_file())
        if not SG.WIN:
            self.assertEqual(engine.stat().st_mode & 0o111, 0o111)
        # the lookup finds it, with and without a target, and not for an engine that is not there
        found = SG.find_installed_engine(engine_dir, "saguaro-qfn")
        self.assertIsNotNone(found)
        self.assertTrue(found.is_file())
        self.assertEqual(found.resolve(), engine.resolve())
        self.assertIsNotNone(SG.find_installed_engine(engine_dir))
        self.assertIsNone(SG.find_installed_engine(engine_dir, "maya"))

    @unittest.skipUnless(shutil.which("zstd"), "no zstd program here: a .tar.zst package needs it")
    def test_installed_is_recorded_the_way_a_local_build_is(self):
        b = make_build_dir(self.root)
        engine_dir = self.root / "engine"
        SG.install_engine_package(self.pack(b), engine_dir)
        import build_stamp as BS
        rec = BS.read_stamp(engine_dir / "saguaro-qfn.stamp")            # --update and the build-stamp check read this
        self.assertIsNotNone(rec)
        self.assertEqual(rec["stamp"], STAMP_VALUE)
        self.assertEqual(rec["target"], "saguaro-qfn")
        self.assertEqual(rec["options"]["toolkit"], "cuda 12.8")
        meta = SG.read_json(engine_dir / "MAYA-BUILD.json")
        self.assertEqual(meta["targets"], ["saguaro-qfn"])
        self.assertEqual(meta["archs"], ["75", "86"])
        self.assertEqual(meta["entrypoints"], {"saguaro-qfn": "qfn/saguaro-qfn"})
        self.assertTrue(meta["prebuilt"])
        self.assertEqual(meta["package"]["build_stamp"], STAMP_VALUE)

    def test_zip_package_installs_and_is_found(self):
        b = make_build_dir(self.root)
        engine_dir = self.root / "engine"
        SG.install_engine_package(self.pack(b, self.root / "p.zip"), engine_dir)
        found = SG.find_installed_engine(engine_dir, "saguaro-qfn")
        self.assertIsNotNone(found)
        self.assertTrue(found.is_file())

    @unittest.skipUnless(shutil.which("zstd"), "no zstd program here: a .tar.zst package needs it")
    def test_tampered_file_is_refused_and_nothing_is_installed(self):
        b = make_build_dir(self.root)
        package = self.pack(b)
        # same length, different bytes: only the hash catches it
        tampered = self.tamper(package, "qfn/saguaro-qfn", b"x" * len(b"ENGINE-BYTES"))
        engine_dir = self.root / "engine"
        with self.assertRaises(SG.EnginePackageError):
            SG.install_engine_package(tampered, engine_dir)
        self.assertFalse(engine_dir.exists())                            # a refusal creates nothing

    @unittest.skipUnless(shutil.which("zstd"), "no zstd program here: a .tar.zst package needs it")
    def test_tampered_size_is_refused(self):
        b = make_build_dir(self.root)
        tampered = self.tamper(self.pack(b), "qfn/libsaguaro_kq.so", b"SHORT")
        engine_dir = self.root / "engine"
        with self.assertRaises(SG.EnginePackageError):
            SG.install_engine_package(tampered, engine_dir)
        self.assertFalse(engine_dir.exists())

    @unittest.skipUnless(shutil.which("zstd"), "no zstd program here: a .tar.zst package needs it")
    def test_tampered_device_tool_is_refused(self):
        b = make_build_dir(self.root)
        tampered = self.tamper(self.pack(b), "qfn/strata-device" + (".exe" if SG.WIN else ""), b"EVIL")
        with self.assertRaises(SG.EnginePackageError):
            SG.install_engine_package(tampered, self.root / "engine")

    @unittest.skipUnless(shutil.which("zstd"), "no zstd program here: a .tar.zst package needs it")
    def test_a_package_with_no_stamp_installs_without_one(self):
        b = make_build_dir(self.root, stamp=None)                        # a build dir whose stamp is gone
        engine_dir = self.root / "engine"
        record = SG.install_engine_package(self.pack(b), engine_dir)
        self.assertIsNone(record["stamp"])
        import build_stamp as BS
        self.assertIsNone(BS.read_stamp(engine_dir / "saguaro-qfn.stamp"))   # no stamp written: --update rebuilds
        self.assertIsNotNone(SG.find_installed_engine(engine_dir, "saguaro-qfn"))

    def test_a_target_the_package_does_not_carry_falls_back_to_the_first(self):
        """NITS-141 p11-prebuilt-packages N1: `primary` was the requested target even when the package carries no
        such engine (the `target or` in the else branch named an engine that is not there); it falls back to the
        package's first entrypoint instead."""
        b = make_build_dir(self.root)
        engine_dir = self.root / "engine"
        record = SG.install_engine_package(self.pack(b, self.root / "p.zip"), engine_dir, target="no-such-engine")
        self.assertEqual(record["primary"], "saguaro-qfn")               # (the package's one entrypoint, not the absent one)

    def test_a_backslash_manifest_path_installs_the_verified_file(self):
        """NITS-141 p11-prebuilt-packages N2, end to end: a crafted package whose manifest spells a path with a
        backslash, beside a literal-backslash decoy member - the sha256 is the verified (slash) file's, but install
        copied the raw path, i.e. the decoy.  The check normalises the path, so install copies the file that was
        checked and the decoy never reaches the engine dir."""
        import hashlib
        import zipfile
        benign, evil = b"BENIGN-ENGINE", b"EVIL-ENGINE"
        pkg = self.root / "crafted.zip"
        manifest = {"format": BP.PACKAGE_FORMAT, "version": "1", "platform": "linux-x86_64", "backend": "cuda",
                    "toolchain": "cuda 12.8", "archs": ["75"], "targets": ["t"],
                    "entrypoints": {"t": "sub\\file"},
                    "files": [{"path": "sub\\file", "mode": 0o644,
                               "sha256": hashlib.sha256(benign).hexdigest(), "bytes": len(benign)}]}
        with zipfile.ZipFile(pkg, "w") as zf:
            zf.writestr(BP.MANIFEST_NAME, json.dumps(manifest))
            zf.writestr("sub/file", benign)                               # (the verified file)
            zf.writestr("sub\\file", evil)                                # (the decoy: a literal-backslash member)
        engine_dir = self.root / "engine"
        SG.install_engine_package(pkg, engine_dir)
        installed = engine_dir / "sub" / "file"
        self.assertTrue(installed.is_file())
        self.assertEqual(installed.read_bytes(), benign)                  # (the file the sha256 was checked against)
        self.assertFalse((engine_dir / "sub\\file").exists())             # (the decoy never reached the engine dir)


class TestEngineExeIn(PackageCase):
    def test_engine_exe_in_names_the_engine_the_backend_builds(self):
        """NITS-141 p11-prebuilt-packages N5: engine_exe_in names the engine the way exe_for_target does - read from
        the exe globals, so a backend that renames an engine (the Mac's GLM engine is maya-metal, not saguaro-glm)
        is named the way the build really puts it down, instead of a stem hardcoded here."""
        d = self.root / "build"
        self.assertEqual(SG.engine_exe_in(d, "maya"), d / SG.EXE.stem)             # (whatever this backend's GLM engine is)
        with mock.patch.object(SG, "EXE", SG.BUILD / "maya-metal"):
            self.assertEqual(SG.engine_exe_in(d, "maya"), d / "maya-metal")        # (the Mac's name, not saguaro-glm)
        self.assertEqual(SG.engine_exe_in(d, "maya-ds4"), d / "saguaro-ds4")
        self.assertEqual(SG.engine_exe_in(d, "saguaro-qfn"), d / "qfn" / "saguaro-qfn")
        self.assertEqual(SG.engine_exe_in(d, "saguaro-model"), d / "saguaro-model")   # (identity: the target is the name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
