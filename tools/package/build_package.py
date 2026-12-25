#!/usr/bin/env python3
"""tools/package/build_package.py - the prebuilt engine packager (PLAN-migration P11 item 6, D-014/D-015).

One finished STOCK BUILD DIR in, one package out per (backend, toolchain, arch set) - the triple that tells the two
CUDA toolchains apart (D-014: the old one for sm_60-70, the current one for sm_75+) and the Windows build apart
(D-015).  A package holds the engines a build dir produced - the engine binaries, the libraries they load beside
themselves (QFN's K-quant MMQ's, the oneMKL shim, saguaro.py's ENGINE_RUNTIMES), and strata-device - plus a
manifest that says what the package is and pins every file:

    {
      "format": "saguaro-engine-package-v1",
      "version": "1.3.10",                 the Saguaro version the package was cut from (the VERSION line)
      "platform": "linux-x86_64",          the OS x arch the engines run on (targets.host_platform's key)
      "backend": "cuda",                   cuda | hip | metal | sycl | cpu
      "toolchain": "cuda 12.8",            the toolkit that compiled them (the stamp options' own toolkit)
      "archs": ["75", "80"],               the arch set, as the build recorded it (CUDA numbers, HIP gfx names)
      "build_stamp": "<32 hex>",           the engine build stamp the build wrote (build/<target>.stamp)
      "stamp_options": {...},              the stamp's options record, so the install rewrites the same stamp
      "targets": ["saguaro-qfn"],          the engine targets in the package
      "entrypoints": {"saguaro-qfn": "qfn/saguaro-qfn"},   target -> the engine's path inside the package
      "lib_dirs": [],                      the toolkit library folders the engines were built against (metadata)
      "created": "2026-12-17 12:00",
      "files": [{"path": "qfn/saguaro-qfn", "sha256": "...", "bytes": 123, "mode": 493}, ...]
    }

The manifest is a member of the archive (engine-package.json); the files list is the payload, every entry hashed.
Packed as .tar.zst on Linux/macOS and .zip on Windows (the extension picks the format; --out overrides).  The
install side (saguaro.py's install_engine_package) unpacks, verifies every file's SHA-256 against the manifest,
unpacks into the engine dir and records it the way a local build is - a tampered or broken package is refused
before anything is copied.

    python3 tools/package/build_package.py scratch/build-t4                 # cuda, the build's own archs/toolchain
    python3 tools/package/build_package.py scratch/build-t4 --backend cuda --archs 75,80 --toolchain "cuda 12.8"
    python3 tools/package/build_package.py build-hip --out scratch/hip.zip  # the format follows the extension

CPU only: no GPU, no engine, no nvidia-smi - it reads a build dir and writes an archive.  .tar.zst needs the
`zstd` program (the plan's format; the release/CI box has it).  Nothing here downloads or uploads anything (step 2).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                       # the checkout's root (tools/package -> root)

PACKAGE_FORMAT = "saguaro-engine-package-v1"
MANIFEST_NAME = "engine-package.json"
TAR_ZST_SUFFIXES = (".tar.zst", ".tzst")
ZIP_SUFFIXES = (".zip",)

#: The engine programs a stock build dir can hold, by file name (the .exe is added on Windows) -> the CMake target
#: the build stamp names them by.  A build dir packages whatever of these it has; the manifest's targets and
#: entrypoints are mapped through here.  (saguaro.py's exe_for_target / tools/build_stamp.py's PROGRAM_TARGETS are
#: the same knowledge on the install side; a build tool stays independent of the 15k-line setup on purpose.)
ENGINE_EXES = {
    "saguaro-glm": "maya",
    "saguaro-ds4": "maya-ds4",
    "saguaro-mm3": "maya-mm3",
    "saguaro-hy4": "maya-hy4",
    "maya-metal": "maya-metal",
    "saguaro-ik2": "saguaro-ik2",
    "saguaro-ling": "saguaro-ling",
    "saguaro-qfn": "saguaro-qfn",
}
#: The diagnostic tool that rides beside an engine (serve/qfn_engine.py probes it as the engine's sibling), and the
#: runtime-loaded libraries an engine dlopens from its own folder (saguaro.py's ENGINE_RUNTIMES, both naming
#: generations).  A package carries them with the engine they belong to.
DEVICE_TOOL = "strata-device"
ENGINE_RUNTIMES = ("libstrata_kq.so", "libstrata_kq_tab.so", "strata_kq.dll", "strata_kq_tab.dll",
                   "libsaguaro_kq.so", "libsaguaro_kq_tab.so", "saguaro_kq.dll", "saguaro_kq_tab.dll",
                   "libmaya-onemkl.so", "maya-onemkl.dll")
#: The build record names a stock build dir can carry (the live build/'s MAYA-BUILD.json, a dev build's
#: QFN-BUILD.json from tools/build.py); the first one present is the build's record.
BUILD_META_NAMES = ("MAYA-BUILD.json", "QFN-BUILD.json")

BACKENDS = ("cuda", "hip", "metal", "sycl", "cpu")


class PackageError(RuntimeError):
    """A package could not be built, read or verified: the manifest is unreadable, a file's hash does not match,
    the archive is malformed, or a path leaves the package.  Nothing was written or installed."""


# ----------------------------------------------------------------------------------------------- hashing + paths

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _plain_relative(path: str) -> str:
    """A package-internal path: relative, plain, staying inside the package (the install side unpacks it, so a
    "../" or an absolute path in a manifest is a refusal, never a write outside the engine dir)."""
    if not isinstance(path, str) or not path or "\0" in path:
        raise PackageError("a file path is empty")
    for flavour in (PurePosixPath(path), PureWindowsPath(path)):
        if flavour.is_absolute() or flavour.drive or flavour.root:
            raise PackageError(f"file path {path!r} is absolute")
        if ".." in flavour.parts:
            raise PackageError(f"file path {path!r} leaves the package")
    return path.replace("\\", "/")


def host_platform() -> str:
    """This machine as an `os-arch` key (strata_control.targets.host_platform's shape): the default platform a
    package is cut for.  Cross-cutting (a Windows package built on Linux) passes --platform."""
    system = {"Darwin": "macos", "Linux": "linux", "Windows": "windows"}.get(platform.system())
    if system is None:
        raise PackageError(f"unsupported operating system: {platform.system()}")
    machine = platform.machine().lower()
    arch = {"arm64": "arm64", "aarch64": "arm64", "x86_64": "x86_64", "amd64": "x86_64"}.get(machine, machine)
    return f"{system}-{arch}"


# ----------------------------------------------------------------------------------------------- the build record

def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def read_build_record(build_dir) -> dict:
    """What a stock build dir says about itself: the build meta (MAYA-BUILD.json / QFN-BUILD.json - archs, targets,
    lib_dirs, the compiler) and, per target, the build stamp record (build/<target>.stamp, tools/build_stamp.py's).
    A part that is not there is empty: a package can be cut from a build dir with no record (the manifest then
    carries what was given on the command line), but a stamp that IS there is carried verbatim so the install
    rewrites the very record --update and the build-stamp check read."""
    build_dir = Path(build_dir)
    meta, meta_name = {}, ""
    for name in BUILD_META_NAMES:
        data = _read_json(build_dir / name)
        if data:
            meta, meta_name = data, name
            break
    targets = [str(t) for t in (meta.get("targets") or []) if str(t).strip()]
    # A build dir's stamps are read by target name (build/<target>.stamp); the meta names them, but a dir whose meta
    # is missing or stale still carries its stamps, so every known target's stamp file is looked for too - a stamp
    # that is there is carried, one that is not is simply absent (a package may then carry no stamp, and the install
    # writes none: --update rebuilds an engine it cannot show to be this tree's, which is the honest answer).
    for target in ENGINE_EXES.values():
        if target not in targets:
            targets.append(target)
    stamps = {}
    for target in targets:
        rec = _read_json(build_dir / f"{target}.stamp")
        if rec.get("stamp"):
            stamps[target] = {"stamp": str(rec["stamp"]), "options": rec.get("options") or {}}
    return {"meta": meta, "meta_name": meta_name, "targets": sorted(set(targets)), "stamps": stamps}


# ----------------------------------------------------------------------------------------------- collecting files

def _exe_suffix() -> str:
    return ".exe" if os.name == "nt" else ""


def _is_engine(name: str) -> bool:
    stem = name[:-4] if name.lower().endswith(".exe") else name
    return stem in ENGINE_EXES


def _is_shared_lib(name: str) -> bool:
    """A shared library file: *.so, a versioned *.so.N, *.dll or *.dylib (the engine's runtime libraries beside
    it).  A name that merely contains ".so" (notes.so.txt) is not one."""
    return name.endswith(".so") or ".so." in name or name.endswith(".dll") or name.endswith(".dylib")


def collect_payload(build_dir) -> list:
    """The files a package of this build dir carries: [(path inside the package, file on disk, mode)], the engine
    binaries a stock build dir holds, strata-device, and the shared libraries beside each engine (the ones it loads
    from its own folder).  Bounded to the build dir's top level and one folder down - where a stock build puts an
    engine (build/saguaro-glm, build/qfn/saguaro-qfn) - so a build dir's CMake artifacts are never swept in.  An
    engine with no strata-device beside it still packages (the device tool is optional); a build dir with no engine
    in it is an error (there would be nothing to install)."""
    build_dir = Path(build_dir)
    if not build_dir.is_dir():
        raise PackageError(f"{build_dir} is not a build dir (no such folder)")
    suffix = _exe_suffix()
    found: list[Path] = []
    for child in sorted(build_dir.iterdir()):
        if child.is_file() and _is_engine(child.name):
            found.append(child)
        elif child.is_dir():
            for grand in sorted(child.iterdir()):
                if grand.is_file() and _is_engine(grand.name):
                    found.append(grand)
    if not found:
        raise PackageError(f"{build_dir} holds no engine program (looked for {', '.join(sorted(ENGINE_EXES))})")
    payload: list[tuple[str, Path, int]] = []
    seen: set[str] = set()

    def add(path: Path, base: Path) -> None:
        rel = _plain_relative(path.relative_to(base).as_posix())
        if rel in seen:
            return
        seen.add(rel)
        payload.append((rel, path, path.stat().st_mode & 0o777))

    for engine in found:
        folder = engine.parent
        add(engine, build_dir)
        device = folder / (DEVICE_TOOL + suffix)
        if device.is_file():
            add(device, build_dir)
        for lib in sorted(folder.iterdir()):
            if lib.is_file() and _is_shared_lib(lib.name):
                add(lib, build_dir)
    return payload


# ----------------------------------------------------------------------------------------------- the manifest

def build_manifest(payload, *, version: str, platform_str: str, backend: str, toolchain: str, archs,
                   record: dict | None = None) -> dict:
    """The package manifest for `payload` (collect_payload's list): every file hashed, the build's own stamp +
    options carried per target so the install rewrites the record --update reads, the (backend, toolchain, arch
    set) triple named.  `record` is read_build_record's output (the build dir's meta + stamps); a package cut
    without one carries the command line's facts and no stamp."""
    record = record or {"meta": {}, "targets": [], "stamps": {}}
    meta = record.get("meta") or {}
    files = []
    for rel, path, mode in payload:
        files.append({"path": rel, "sha256": sha256_file(path), "bytes": path.stat().st_size, "mode": mode})
    files.sort(key=lambda item: item["path"])
    entrypoints = {}
    for rel, path, _mode in payload:
        stem = Path(rel).name[:-4] if Path(rel).name.lower().endswith(".exe") else Path(rel).name
        target = ENGINE_EXES.get(stem)
        if target:
            entrypoints[target] = rel
    targets = sorted(entrypoints) or [str(t) for t in (record.get("targets") or [])]
    stamps = record.get("stamps") or {}
    build_stamp = None
    stamp_options = None
    if stamps:
        first = stamps.get(targets[0]) if targets else next(iter(stamps.values()), None)
        if first:
            build_stamp = first["stamp"]
            stamp_options = first["options"]
    if not build_stamp:
        build_stamp = str(meta.get("build_stamp") or "") or None
    return {
        "format": PACKAGE_FORMAT,
        "version": str(version),
        "platform": str(platform_str),
        "backend": str(backend),
        "toolchain": str(toolchain),
        "archs": [str(a) for a in (archs if archs is not None else meta.get("archs") or [])],
        "build_stamp": build_stamp,
        "stamp_options": stamp_options,
        "targets": targets,
        "entrypoints": entrypoints,
        "lib_dirs": [str(d) for d in (meta.get("lib_dirs") or [])],
        "created": time.strftime("%Y-%m-%d %H:%M"),
        "files": files,
    }


def _check_manifest(manifest: dict) -> dict:
    """The manifest a package carries, checked the way the install side checks it: the format tag, the required
    fields, every file path plain and inside the package, the entrypoints among the files.  Returns it."""
    if not isinstance(manifest, dict):
        raise PackageError("the manifest is not a JSON object")
    if manifest.get("format") != PACKAGE_FORMAT:
        raise PackageError(f"the manifest is not a {PACKAGE_FORMAT} package (format {manifest.get('format')!r})")
    for key in ("version", "platform", "backend", "entrypoints"):
        if not isinstance(manifest.get(key), (str, dict)) or not manifest[key]:
            raise PackageError(f"the manifest has no {key}")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise PackageError("the manifest lists no files")
    paths = set()
    for item in files:
        if not isinstance(item, dict):
            raise PackageError("a file entry is not an object")
        rel = _plain_relative(item.get("path"))
        item["path"] = rel                        # (NITS-141 p11 N2: the path the check passed is the path every consumer
                                                  #  uses - verify_payload re-normalises it, but install copies it raw, so a
                                                  #  manifest spelling a path with a backslash would have install copy a
                                                  #  different file than the one the sha256 was checked against)
        digest = str(item.get("sha256", "")).lower()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise PackageError(f"{rel} has no valid sha256")
        size = item.get("bytes")
        if type(size) is not int or size < 0:
            raise PackageError(f"{rel} has no valid size")
        if rel in paths:
            raise PackageError(f"{rel} is listed twice")
        paths.add(rel)
    entrypoints = manifest["entrypoints"]
    if not isinstance(entrypoints, dict) or not entrypoints:
        raise PackageError("the manifest names no entrypoint")
    for target, rel in list(entrypoints.items()):
        norm = _plain_relative(rel)
        if norm not in paths:
            raise PackageError(f"the entrypoint {target} -> {rel} is not in the file list")
        entrypoints[target] = norm                # (the same: the install maps an entrypoint through the normalised path)
    return manifest


# ----------------------------------------------------------------------------------------------- the archive

def _zstd() -> str:
    tool = shutil.which("zstd")
    if not tool:
        raise PackageError("no `zstd` program on PATH: a .tar.zst package needs it (the release/CI box has it; "
                           "on Windows the package is a .zip and needs nothing)")
    return tool


def _format_of(out_path: Path) -> str:
    name = out_path.name.lower()
    if name.endswith(TAR_ZST_SUFFIXES):
        return "tar.zst"
    if name.endswith(ZIP_SUFFIXES):
        return "zip"
    raise PackageError(f"{out_path.name}: a package is a .tar.zst (Linux/macOS) or a .zip (Windows); the "
                       "extension picks the format")


def write_archive(payload, manifest: dict, out_path) -> None:
    """Write the package: the manifest (engine-package.json) + every payload file, packed by the output path's
    extension (.tar.zst via tar + the `zstd` program, .zip via zipfile).  Written atomically: a temp file beside
    the output, moved into place once the whole archive is written, so a failed pack leaves no half package."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = _format_of(out_path)
    manifest_bytes = json.dumps(manifest, indent=1, sort_keys=False).encode("utf-8")
    tmp = out_path.with_name(out_path.name + ".tmp")
    try:
        if fmt == "zip":
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(MANIFEST_NAME, manifest_bytes)
                for rel, path, _mode in payload:
                    zf.write(path, rel)
        else:
            tar_path = tmp.with_suffix(".tar")
            with tarfile.open(tar_path, "w") as tf:
                info = tarfile.TarInfo(MANIFEST_NAME)
                info.size = len(manifest_bytes)
                info.mtime = int(time.time())
                tf.addfile(info, io.BytesIO(manifest_bytes))
                for rel, path, _mode in payload:
                    tf.add(path, arcname=rel)
            done = subprocess.run([_zstd(), "-q", "-f", "-o", str(tmp), str(tar_path)],
                                  capture_output=True, text=True)
            tar_path.unlink(missing_ok=True)
            if done.returncode != 0:
                raise PackageError(f"zstd failed to pack the archive: {done.stderr.strip()[:200]}")
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)


def unpack_package(archive_path, dest_dir) -> dict:
    """Unpack a package into `dest_dir` and return its manifest (checked: _check_manifest).  The files land at
    their package-internal paths; verify_payload is what checks them against the manifest.  A malformed archive,
    a manifest that does not check out, or a path leaving the folder is a PackageError - nothing is returned."""
    archive_path, dest_dir = Path(archive_path), Path(dest_dir)
    if not archive_path.is_file():
        raise PackageError(f"{archive_path} is not a package (no such file)")
    dest_dir.mkdir(parents=True, exist_ok=True)
    fmt = _format_of(archive_path)
    if fmt == "zip":
        with zipfile.ZipFile(archive_path) as zf:
            names = zf.namelist()
            if MANIFEST_NAME not in names:
                raise PackageError(f"{archive_path.name} holds no {MANIFEST_NAME}")
            for name in names:
                _plain_relative(name)
            zf.extractall(dest_dir)
    else:
        with tempfile.TemporaryDirectory() as t:
            tar_path = Path(t) / "package.tar"
            done = subprocess.run([_zstd(), "-d", "-q", "-f", "-o", str(tar_path), str(archive_path)],
                                  capture_output=True, text=True)
            if done.returncode != 0:
                raise PackageError(f"zstd failed to unpack the archive: {done.stderr.strip()[:200]}")
            with tarfile.open(tar_path) as tf:
                names = tf.getnames()
                if MANIFEST_NAME not in names:
                    raise PackageError(f"{archive_path.name} holds no {MANIFEST_NAME}")
                for member in tf.getmembers():
                    _plain_relative(member.name)
                tf.extractall(dest_dir, filter="data")
    manifest_path = dest_dir / MANIFEST_NAME
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PackageError(f"{MANIFEST_NAME} is not valid JSON ({type(exc).__name__})") from None
    return _check_manifest(manifest)


def verify_payload(manifest: dict, files_dir) -> None:
    """Every file the manifest lists is in `files_dir` with the listed size and SHA-256.  A missing file, a wrong
    size or a wrong hash is a PackageError naming it - the install side refuses the package on it, so a tampered
    or truncated package never reaches the engine dir."""
    files_dir = Path(files_dir)
    for item in manifest["files"]:
        rel = _plain_relative(item["path"])
        target = files_dir / rel
        if not target.is_file():
            raise PackageError(f"{rel} is missing from the package")
        size = target.stat().st_size
        if size != item["bytes"]:
            raise PackageError(f"{rel} is {size} bytes, the manifest says {item['bytes']}")
        actual = sha256_file(target)
        if actual != str(item["sha256"]).lower():
            raise PackageError(f"{rel} does not match its recorded SHA-256 (expected "
                               f"{str(item['sha256'])[:12]}, found {actual[:12]})")


# ----------------------------------------------------------------------------------------------- the packager

def default_out_name(manifest: dict) -> str:
    """The package's file name when --out is not given: the version, platform, backend, toolchain and arch set it
    is for, so the two CUDA toolchains (D-014) and the arch sets do not collide.  s/[^A-Za-z0-9.+-]/-/g keeps the
    name a path on every OS."""
    def slug(value: str) -> str:
        return re.sub(r"[^A-Za-z0-9.+-]", "-", str(value)).strip("-") or "x"
    archs = "+".join(slug(a) for a in manifest["archs"]) or "no-arch"
    ext = ".zip" if manifest["platform"].startswith("windows") else ".tar.zst"
    return (f"saguaro-engine-{slug(manifest['version'])}-{slug(manifest['platform'])}-"
            f"{slug(manifest['backend'])}-{slug(manifest['toolchain'])}-{archs}{ext}")


def build_package(build_dir, out_path=None, *, backend: str | None = None, toolchain: str | None = None,
                  archs=None, version: str | None = None, platform_str: str | None = None) -> dict:
    """Pack one stock build dir into one package and write it to `out_path` (default: default_out_name's, under
    the build dir's parent).  Returns the manifest that was written.  The (backend, toolchain, arch set) default
    to what the build dir's own record says (its meta's archs + the stamp options' toolkit; the backend from the
    folder's name), so a plain `build_package.py scratch/build-t4` packages what the build actually is."""
    build_dir = Path(build_dir)
    record = read_build_record(build_dir)
    meta = record["meta"]
    payload = collect_payload(build_dir)
    backend = backend or _backend_from_dir(build_dir)
    if backend not in BACKENDS:
        raise PackageError(f"--backend {backend!r} is not one of {', '.join(BACKENDS)}")
    toolchain = toolchain or _toolchain_of(record)
    if archs is None:
        archs = meta.get("archs") or []
    version = version or _version_of()
    platform_str = platform_str or host_platform()
    manifest = build_manifest(payload, version=version, platform_str=platform_str, backend=backend,
                              toolchain=toolchain, archs=archs, record=record)
    if not manifest["entrypoints"]:
        raise PackageError("the build dir's engines map to no known target - nothing to package")
    out_path = Path(out_path) if out_path else build_dir.parent / default_out_name(manifest)
    write_archive(payload, manifest, out_path)
    return manifest


def _backend_from_dir(build_dir: Path) -> str:
    name = build_dir.name.lower()
    for backend in ("hip", "metal", "sycl"):
        if backend in name:
            return backend
    return "cuda"


def _toolchain_of(record: dict) -> str:
    stamps = record.get("stamps") or {}
    for rec in stamps.values():
        toolkit = (rec.get("options") or {}).get("toolkit")
        if toolkit:
            return str(toolkit)
    return str((record.get("meta") or {}).get("toolkit") or "unknown")


def _version_of() -> str:
    try:
        return (ROOT / "VERSION").read_text(encoding="utf-8").strip() or "0"
    except OSError:
        return "0"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="tools/package/build_package.py",
        description="pack one finished stock build dir into one prebuilt engine package (the engines + their "
                    "libraries + strata-device, a manifest hashing every file, .tar.zst / .zip)")
    ap.add_argument("build_dir", help="a finished stock build dir (build/, build-hip/, a dev folder: it holds the "
                                      "engine(s), their libraries and their stamp)")
    ap.add_argument("--backend", choices=BACKENDS, help="the engine family (default: from the folder's name, cuda "
                    "unless it says hip/metal/sycl)")
    ap.add_argument("--toolchain", help="the toolkit that compiled them, e.g. 'cuda 12.8' (default: the build's "
                    "own stamp options' toolkit)")
    ap.add_argument("--archs", help="the arch set, comma-separated (default: the build record's archs)")
    ap.add_argument("--version", help="the package version (default: the VERSION file's line)")
    ap.add_argument("--platform", help="the target platform, os-arch (default: this machine's)")
    ap.add_argument("--out", help="the package's file path (default: named after the version/platform/backend/"
                    "toolchain/arch set; the .tar.zst / .zip extension picks the format)")
    a = ap.parse_args(argv)
    archs = [x.strip() for x in a.archs.split(",") if x.strip()] if a.archs else None
    try:
        manifest = build_package(a.build_dir, a.out, backend=a.backend, toolchain=a.toolchain, archs=archs,
                                 version=a.version, platform_str=a.platform)
    except PackageError as exc:
        print(f"build_package: {exc}", file=sys.stderr)
        return 1
    out = Path(a.out) if a.out else Path(a.build_dir).parent / default_out_name(manifest)
    print(f"packed {len(manifest['files'])} file(s), {sum(f['bytes'] for f in manifest['files'])} bytes -> {out}")
    print(f"  backend {manifest['backend']}, toolchain {manifest['toolchain']}, archs {', '.join(manifest['archs']) or '-'}, "
          f"stamp {manifest['build_stamp'] or '(none)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
