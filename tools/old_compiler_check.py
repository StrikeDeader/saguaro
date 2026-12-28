#!/usr/bin/env python3
"""tools/old_compiler_check.py - the old-compiler check (PLAN-old-compiler-gate item 1): the tree built the way an
old PC builds it - Ubuntu 22.04's GCC 11, CUDA 12.0, sm_61 (ref/old.sh + ref/Dockerfile are the hand-made check
that shows why: 1.4.0-rc1 did not compile there, nor with GCC 13 or CUDA 12.0, and nothing noticed before the
install on a PC with GCC 13) - inside a container, so the box itself needs no old toolchain: only docker.

The image is built when missing (ref/Dockerfile's base - nvidia/cuda:12.0.1-devel-ubuntu22.04 - plus cmake and
ninja from pip, the project needing cmake >= 3.24 where Ubuntu 22.04's apt has 3.22, and git for the
FetchContent fallback).  The container then does what ref/old.sh did, from a clean build folder under
scratch/old-compiler-gate/build (removed after, --keep keeps it for inspection; the FetchContent clone of the
pinned llama.cpp is cached under scratch/old-compiler-gate/fetchcontent, so a later run needs no network):

  * the engines: one configure with MAYA_ENABLE_CUDA=ON, the --arch architectures (61 by default - Paul's P40),
    MAYA_BUILD_TESTS=OFF, SAGUARO_QFN=ON, and EVERY engine target built - the list comes from
    tools/build_stamp.py's ENGINE_STAMP_INPUTS, not typed again (a target this configure does not have - maya-metal
    is Apple's alone - is named and skipped, never a silent drop);
  * the CPU tests: a second configure with MAYA_ENABLE_CUDA=OFF, MAYA_BUILD_TESTS=ON, built with -k 0 so every
    test's own break shows, not the first one's.

The llama.cpp checkout the engines take ggml and the MMQ kernel sources from is the tree's own third_party/
llama.cpp when it has one; where it does not (a fresh clone ignores it), CMake's FetchContent fetches the pinned
commit under scratch/old-compiler-gate/fetchcontent and the engines are pointed there - the first run needs the
network, later runs reuse the clone.

Every FAILED target is printed with its first error line (the full logs stay under scratch/old-compiler-gate/
logs/).  Exit 0 all built, 1 a target failed or a configure stopped, 3 no docker (a plain line: the check needs
it and nothing ran).  The container never gets a card: docker run carries no --gpus - the compile needs none,
and the cards serve other work (the manager's rule).

    python3 tools/old_compiler_check.py [-j N] [--arch 61] [--keep] [--skip]

The pure parts (the target list, the failure parsing) are pinned by tools/test_old_compiler_check.py against a
fake docker - no docker is needed to test this tool.  Before a part that needs room, the free space of the
disk it really uses is checked (gate-disk-full-142 item 1): docker's data folder (docker info's
DockerRootDir) for the ~11.4 GB image, and the checkout's filesystem for the container's build folders
(build/, logs/, fetchcontent/ - the tree is mounted at /src, so the build writes there, not into docker's
data folder) - 20 GB each, and with less the step is SKIPPED (exit 4, a clear line with the figures, never
a PASS) instead of filling the disk of a machine that serves; --skip leaves the step out entirely (same
exit).  A part that fails with no space left - the image build, or the container's own compile - is exit 5
("disk full at <path>", gate-disk-full-142 item 2), never a build failure on an old PC.

The image this run builds is removed at its end - also after a failure or an interrupt (Ctrl-C or a service
manager's SIGTERM) - unless it was there before (gate-disk-full-142 item 3: the ~11.4 GB must not linger on
a serving machine's disk); --keep keeps the build folders, not the image.  An interrupt exits 130.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_stamp as BS  # noqa: E402  (the engine target list: ENGINE_STAMP_INPUTS, not typed again)

IMAGE = "saguaro-old-compiler-gate:cuda12.0.1-ubuntu22.04"
IMAGE_MIN_FREE_GB = 20      # the image is ~11.4 GB; 20 GB free in docker's data folder before a build
BUILD_MIN_FREE_GB = 20      # the container's build folders (build/, logs/, fetchcontent/) live on the
                            # checkout's filesystem; a floor - a build that still runs out mid-way is
                            # exit 5 (disk full at <path>), never a build failure on an old PC
EXIT_SKIPPED = 4            # low room (or --skip): shown as skipped, never a PASS
EXIT_DISK_FULL = 5          # the image build itself failed with no space left
OUT = ROOT / "scratch" / "old-compiler-gate"          # the tool's own scratch: image/, build/, logs/, fetchcontent/
DOCKERFILE = """# tools/old_compiler_check.py's image: ref/Dockerfile's base (Ubuntu 22.04, GCC 11, CUDA 12.0)
# plus cmake / ninja from pip (the project needs cmake >= 3.24; Ubuntu 22.04's apt has 3.22) and git (the
# FetchContent fallback clones the pinned llama.cpp when the tree has no third_party/llama.cpp).
FROM nvidia/cuda:12.0.1-devel-ubuntu22.04
RUN apt-get update -qq && apt-get install -y -qq python3 python3-pip git >/dev/null \\
    && rm -rf /var/lib/apt/lists/* \\
    && python3 -m pip install --no-cache-dir -q cmake ninja
"""

ERROR_LINE = re.compile(r"error:|CMake Error|undefined reference", re.IGNORECASE)


def engine_targets() -> list:
    """The engine targets the check builds: tools/build_stamp.py's ENGINE_STAMP_INPUTS keys - the list comes
    from there, not typed again (a target this configure does not have is named and skipped by the run)."""
    return sorted(BS.ENGINE_STAMP_INPUTS)


def first_error_line(text: str) -> str:
    """The first error line of a build log: the first line carrying an error marker (a compiler's "error:", a
    CMake "Error", a linker's "undefined reference"), else the first non-empty line.  Ninja's own "FAILED:"
    marker and the command line under it are not the error - the compiler's line under them is."""
    for ln in text.splitlines():
        if ln.startswith("FAILED:"):
            continue
        if ERROR_LINE.search(ln):
            return ln.strip()
    for ln in text.splitlines():
        if ln.strip() and not ln.startswith("FAILED:"):
            return ln.strip()
    return "(the log is empty)"


def failed_cpu_targets(text: str) -> list:
    """The (target, first error line) pairs of one `ninja -k 0` log: every "FAILED:" block's target - the
    CMakeFiles/<target>.dir in its command line, the command's first word when there is none - with the block's
    first error line.  Order of first appearance, one entry per target."""
    out, cur, lines = [], None, []

    def flush():
        if cur is not None:
            line = first_error_line("\n".join(lines)) if any(ln.strip() for ln in lines) else "(no output)"
            for i, (t, _) in enumerate(out):
                if t == cur:
                    return
            out.append((cur, line))

    for ln in text.splitlines():
        if ln.startswith("FAILED: "):
            flush()
            m = re.search(r"CMakeFiles/([^/]+)\.dir/", ln)
            cur = m.group(1) if m else ln[len("FAILED: "):].split()[0]
            lines = []
        elif cur is not None:
            lines.append(ln)
    flush()
    return out


def docker_state() -> tuple:
    """(ok, detail): is docker there and answering?  The check builds and runs a container for every compile,
    so a missing binary or a daemon that does not answer is "cannot run here", never a verdict on the tree."""
    if shutil.which("docker") is None:
        return False, "no docker on this box"
    p = subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"],
                       capture_output=True, text=True)
    if p.returncode != 0:
        return False, "docker's daemon does not answer"
    return True, p.stdout.strip()


def disk_full_in(text: str) -> bool:
    """A build log's no-space failure (the daemon's / the builder's wording), as opposed to a compile error."""
    low = (text or "").lower()
    return "no space left" in low or "enospc" in low or "disk full" in low


def docker_root_dir(run=None) -> str | None:
    """Docker's data folder (docker info's DockerRootDir), or None when docker does not say it."""
    run = run or subprocess.run
    try:
        p = run(["docker", "info", "--format", "{{.DockerRootDir}}"], capture_output=True, text=True)
    except Exception:   # noqa: BLE001 - no answer is no folder, and no build without a folder to check
        return None
    if p.returncode != 0:
        return None
    root = (p.stdout or "").strip()
    return root or None


def docker_data_room(run=None, usage=None) -> tuple:
    """(ok, root, free_bytes, need_bytes): docker's data folder holds IMAGE_MIN_FREE_GB (20 GB for the
    ~11.4 GB image).  An undeterminable folder is not ok - building blind is what filled a disk."""
    usage = usage or shutil.disk_usage
    need = IMAGE_MIN_FREE_GB * 1024 ** 3
    root = docker_root_dir(run)
    if not root:
        return False, None, None, need
    try:
        free = usage(root).free
    except OSError:
        return False, root, None, need
    return free >= need, root, free, need


def checkout_room(usage=None) -> tuple:
    """(ok, path, free_bytes, need_bytes): the checkout's filesystem holds BUILD_MIN_FREE_GB for the
    container's build folders - the tree is mounted at /src, so build/, logs/ and the FetchContent clone
    are written here, not into docker's data folder (gate-disk-full-142 item 1: the disk the step really
    uses).  An undeterminable figure is not ok - building blind is what filled a disk.  The figure is a
    floor: a build that still runs out mid-way ends as exit 5 (disk full at <path>), never as a compile
    failure on an old PC."""
    usage = usage or shutil.disk_usage
    need = BUILD_MIN_FREE_GB * 1024 ** 3
    path = str(ROOT)
    try:
        free = usage(ROOT).free
    except OSError:
        return False, path, None, need
    return free >= need, path, free, need


def ensure_image(keep_logs, room_check=None) -> tuple:
    """(rc, built): rc 0 the image is there (built now or already was), 1 the build itself failed - the tail
    of its log is printed, EXIT_SKIPPED when docker's data folder is short of the 20 GB a build needs,
    EXIT_DISK_FULL when the build itself fails with no space left.  built is True only when THIS run built
    the image (it was missing before): the caller removes it at its end, also after an error or an interrupt
    (gate-disk-full-142 item 3) - an image that was there before is never removed.  keep_logs is the image's
    build log path; room_check defaults to docker_data_room (tests inject a fake room)."""
    if subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode == 0:
        return 0, False
    room_check = room_check or docker_data_room
    ok, root, free, need = room_check()
    if not ok:
        free_s = f"{free // 1024 ** 3} GiB" if isinstance(free, int) else "an unknown amount"
        print(f"old-compiler-check: SKIPPED - docker's data folder {root or '(undeterminable)'} has {free_s} "
              f"free, {IMAGE_MIN_FREE_GB} GB is needed to build the ~11.4 GB image {IMAGE}; free space there "
              f"or leave the step out with --skip - nothing was built", flush=True)
        return EXIT_SKIPPED, False
    print(f"old-compiler-check: building the image {IMAGE} (Ubuntu 22.04, GCC 11, CUDA 12.0 - once)", flush=True)
    ctx = OUT / "image"
    ctx.mkdir(parents=True, exist_ok=True)
    (ctx / "Dockerfile").write_text(DOCKERFILE, encoding="utf-8")
    keep_logs.parent.mkdir(parents=True, exist_ok=True)
    with open(keep_logs, "w", encoding="utf-8", errors="replace") as fh:
        rc = subprocess.run(["docker", "build", "-t", IMAGE, str(ctx)], stdout=fh,
                            stderr=subprocess.STDOUT, cwd=str(ROOT)).returncode
    if rc != 0:
        text = keep_logs.read_text(encoding="utf-8", errors="replace")
        if disk_full_in(text):
            print(f"old-compiler-check: disk full at {root or 'docker data folder'} - the image build "
                  f"failed with no space left (the tail of the log):")
            for ln in text.splitlines()[-12:]:
                print(f"  {ln}")
            return EXIT_DISK_FULL, False
        print("old-compiler-check: the image build failed (the tail of the log):")
        for ln in text.splitlines()[-12:]:
            print(f"  {ln}")
        return 1, False
    return 0, True


def remove_built_image() -> None:
    """The image THIS run built, out of docker's store (gate-disk-full-142 item 3): the ~11.4 GB must not
    linger on a serving machine's disk.  An image that was there before is never removed - the caller tracks
    which.  A removal that fails is a NOTE with docker's reason: a leftover to clean by hand, never silent."""
    p = subprocess.run(["docker", "rmi", IMAGE], capture_output=True, text=True)
    if p.returncode == 0:
        print(f"old-compiler-check: the image {IMAGE} this run built is removed - it was not there before "
              f"and must not linger on this box's disk", flush=True)
    else:
        why = ((p.stderr or "") + (p.stdout or "")).strip().splitlines()
        print(f"NOTE: the image {IMAGE} this run built could not be removed "
              f"({why[-1] if why else 'docker refused'}): remove it by hand (docker rmi {IMAGE}) to free "
              f"docker's data folder", flush=True)


def _terminate(signum, frame):
    """SIGTERM becomes KeyboardInterrupt, so main's finally removes the image this run built - a service
    manager's stop must not leave the ~11.4 GB behind either (gate-disk-full-142 item 3)."""
    raise KeyboardInterrupt(f"signal {signum}")


def run_script(jobs: int, arch: str, keep: bool) -> Path:
    """The container's build script (scratch/old-compiler-gate/run.sh, run at /src/scratch/... inside the
    container - the tree is mounted at /src).  Two clean build folders under build/: the engines (one configure,
    every stamp target built on its own so a failure is that target's alone) and the CPU tests (one configure,
    one -k 0 ninja so every break shows).  Markers on stdout for the caller; the full output in logs/."""
    targets = " ".join(engine_targets())
    script = f"""#!/bin/bash
# generated by tools/old_compiler_check.py - the old-compiler container's build (PLAN-old-compiler-gate item 1):
# the engines (every build_stamp.py target, one by one) then the CPU tests, from clean folders under build/.
set -u
SRC=/src
OUT=$SRC/scratch/old-compiler-gate
BUILD=$OUT/build
LOGS=$OUT/logs
J={jobs}
ARCH={arch}
rm -rf "$BUILD"
mkdir -p "$BUILD" "$LOGS" "$OUT/fetchcontent"
# the llama.cpp checkout the engines take ggml (and the MMQ kernel sources) from: the tree's own when it has
# one, else where the pinned commit lands when CMake's FetchContent fetches it (the first configure - the
# engines/qfn sub-build reads SAGUARO_QFN_GGML_DIR only after the top build's fetch, so one configure serves).
GGML=$SRC/third_party/llama.cpp
if [ ! -d "$GGML" ]; then
  GGML=$OUT/fetchcontent/maya_llamacpp-src
fi
GGML_OPTS=(-DSAGUARO_QFN_GGML_DIR=$GGML)
if [ -d "$SRC/third_party/llama.cpp" ]; then
  GGML_OPTS+=(-DMAYA_GGML_DIR=$SRC/third_party/llama.cpp)
fi
FC="-DFETCHCONTENT_BASE_DIR=$OUT/fetchcontent"
rc=0
echo "PHASE configure-cuda"
if cmake -S "$SRC" -B "$BUILD/cuda" -G Ninja -DCMAKE_BUILD_TYPE=Release \\
     -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$ARCH -DMAYA_NATIVE_EXPERTS=ON \\
     -DMAYA_BUILD_TESTS=OFF -DSAGUARO_QFN=ON "${{GGML_OPTS[@]}}" $FC > "$LOGS/configure-cuda.log" 2>&1; then
  echo "CONFIGURE cuda rc=0"
  HAVE=$(ninja -C "$BUILD/cuda" -t targets all 2>/dev/null | cut -d: -f1 | sort -u)
  for t in {targets}; do
    if printf '%s\\n' "$HAVE" | grep -qx -- "$t"; then
      echo "PHASE engine $t"
      if ninja -C "$BUILD/cuda" -j "$J" "$t" > "$LOGS/engine-$t.log" 2>&1; then
        echo "ENGINE $t rc=0"
      else
        echo "ENGINE $t rc=1"
        rc=1
      fi
    else
      echo "ENGINE-NOT-IN-BUILD $t"
    fi
  done
else
  echo "CONFIGURE cuda rc=1"
  rc=1
fi
echo "PHASE configure-cpu"
if cmake -S "$SRC" -B "$BUILD/cpu" -G Ninja -DCMAKE_BUILD_TYPE=Release \\
     -DMAYA_ENABLE_CUDA=OFF -DMAYA_BUILD_TESTS=ON "${{GGML_OPTS[@]}}" $FC > "$LOGS/configure-cpu.log" 2>&1; then
  echo "CONFIGURE cpu rc=0"
  echo "PHASE cpu-tests"
  if ninja -C "$BUILD/cpu" -k 0 -j "$J" > "$LOGS/cpu-tests.log" 2>&1; then
    echo "CPU-TESTS rc=0"
  else
    echo "CPU-TESTS rc=1"
    rc=1
  fi
else
  echo "CONFIGURE cpu rc=1"
  rc=1
fi
if [ "{1 if keep else 0}" = 0 ]; then
  rm -rf "$BUILD"
fi
echo "DONE rc=$rc"
exit $rc
"""
    path = OUT / "run.sh"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script, encoding="utf-8")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="the old-compiler check (PLAN-old-compiler-gate item 1): the tree "
                                             "built with Ubuntu 22.04's GCC 11 / CUDA 12.0 / the given arch in a "
                                             "docker container - every engine target (build_stamp.py's list) and "
                                             "the CPU tests")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count(),
                    help=f"the container build's parallelism (default: this box's {os.cpu_count()})")
    ap.add_argument("--arch", default="61", help="the CUDA architectures (default 61 - Paul's P40; the plan's "
                                                 "sm_61, the arch 1.4.0-rc1's CUDA 12.0 build broke on)")
    ap.add_argument("--keep", action="store_true",
                    help="keep the build folders under scratch/old-compiler-gate/build after the run "
                         "(they are removed otherwise; the FetchContent clone under fetchcontent/ stays either "
                         "way).  The image this run built is removed at its end either way - it was not there "
                         "before (gate-disk-full-142 item 3)")
    ap.add_argument("--skip", action="store_true",
                    help="leave the step out: print SKIPPED and exit 4 without docker, building or running "
                         "anything (the release gate's --skip-old-compiler)")
    a = ap.parse_args(argv)
    if a.jobs < 1:
        ap.error("-j must be at least 1")
    if a.skip:
        print("old-compiler-check: SKIPPED - --skip: the old-compiler check was left out; nothing was "
              "built or run", flush=True)
        return EXIT_SKIPPED

    ok, detail = docker_state()
    if not ok:
        print(f"old-compiler-check: NOT RUN - {detail}: the check builds the Ubuntu 22.04 / CUDA 12.0 image and "
              f"compiles inside it with docker, and nothing was run")
        return 3
    OUT.mkdir(parents=True, exist_ok=True)
    # gate-disk-full-142 item 1: the container's build folders are written on the checkout's filesystem
    # (the tree is mounted at /src) - checked before anything is built or run, with the figures.
    ok, path, free, need = checkout_room()
    if not ok:
        free_s = f"{free // 1024 ** 3} GiB" if isinstance(free, int) else "an unknown amount"
        print(f"old-compiler-check: SKIPPED - the checkout's filesystem {path} has {free_s} free, "
              f"{BUILD_MIN_FREE_GB} GB is needed for the container's build folders under {OUT}; free "
              f"space there or leave the step out with --skip - nothing was built", flush=True)
        return EXIT_SKIPPED
    # gate-disk-full-142 item 3: the image this run builds goes at its end - also after a failure or an
    # interrupt - unless it was there before.  SIGTERM becomes KeyboardInterrupt (the service manager's stop)
    # so the finally runs on that too, not only on Ctrl-C; an interrupt exits 130.
    prev_term = signal.signal(signal.SIGTERM, _terminate)
    built = False
    try:
        image_rc, built = ensure_image(OUT / "logs" / "image-build.log")
        if image_rc != 0:
            return image_rc   # (1 build failed, EXIT_SKIPPED low room, EXIT_DISK_FULL no space left)
        return _run_check(a)
    except KeyboardInterrupt:
        print(f"old-compiler-check: interrupted - the logs stay under {OUT / 'logs'}", flush=True)
        return 130
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        if built:
            remove_built_image()


def _run_check(a) -> int:
    """The container's compile and the verdict (main's body once the image is there): run.sh is generated,
    docker run streams its markers, and every failed target is reported with its first error line - a
    no-space failure as "disk full at <path>" (gate-disk-full-142 item 2), never as a build failure on an
    old PC."""
    run_script(a.jobs, a.arch, a.keep)
    # the tree at /src inside the container: no card ever (no --gpus - the compile needs none, and the cards
    # serve other work).  The run's markers stream to the caller and are kept for the verdict below.
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    markers = []
    with open(logs / "docker-run.log", "w", encoding="utf-8", errors="replace") as fh:
        p = subprocess.Popen(["docker", "run", "--rm", "-v", f"{ROOT}:/src", "-w", "/src",
                              "-e", "HOME=/tmp", IMAGE, "bash", "/src/scratch/old-compiler-gate/run.sh"],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             errors="replace", cwd=str(ROOT))
        try:
            with p.stdout:
                for line in p.stdout:
                    print(line, end="")
                    fh.write(line)
                    markers.append(line.rstrip("\n"))
            rc = p.wait()
        except BaseException:
            # an interrupt (Ctrl-C, a service manager's SIGTERM): the docker client is stopped here; the
            # container ends its compile on its own (--rm takes it when it does) and main's finally removes
            # the image this run built (gate-disk-full-142 item 3).
            p.terminate()
            raise
    fails, enospc = report_failures(logs, markers)
    if disk_full_in("\n".join(markers)):
        enospc = enospc or "(the run's own output)"
    if enospc:
        # gate-disk-full-142 item 2: a no-space failure says "disk full at <path>" - never a build failure
        # on an old PC (nor "the cards are held": this step never touches a card).
        print(f"old-compiler-check: disk full at {OUT} - the container's build ran out of space "
              f"({enospc}: no space left on device); this is not a compile failure on an old PC - free "
              f"space on the checkout's filesystem and re-run")
        return EXIT_DISK_FULL
    if rc != 0 and fails == 0:
        # the container died before the script's first verdict marker (an image that will not start, a killed
        # run): the run's own output is above and in logs/docker-run.log
        print("FAILED the run itself: the container's script left no verdict marker - see logs/docker-run.log")
        fails = 1
    if not a.keep:
        shutil.rmtree(OUT / "build", ignore_errors=True)
    if rc == 0 and fails == 0:
        print("old-compiler-check: PASS - every engine target and the CPU tests built (Ubuntu 22.04, GCC 11, "
              f"CUDA 12.0, sm_{a.arch})")
        return 0
    print(f"old-compiler-check: FAIL - {fails} target(s) failed; the logs are under {OUT / 'logs'}")
    return 1


def report_failures(logs: Path, markers: list) -> tuple:
    """Every FAILED target with its first error line (the plan's ask), from the run's own markers and the logs
    the container wrote; the count printed, and the first FAILED target whose error line is a no-space one
    returned beside it (gate-disk-full-142 item 2: such a failure is "disk full at <path>", never a build
    failure on an old PC).  A marker the run did not leave (a docker run that died before the script's first
    echo) is the run's failure, named as such.  Returns (count, log path or None)."""
    n = 0
    enospc = None
    for m in markers:
        if m.startswith("ENGINE ") and m.endswith("rc=1"):
            t = m.split()[1]
            lg = logs / f"engine-{t}.log"
            text = lg.read_text(encoding="utf-8", errors="replace") if lg.is_file() else ""
            line = first_error_line(text) if text else "(no log)"
            print(f"FAILED {t}: {line}")
            if enospc is None and disk_full_in(line):
                enospc = str(lg)
            n += 1
        elif m.startswith("ENGINE-NOT-IN-BUILD "):
            print(f"NOTE {m.split()[1]}: not a target of this configure (maya-metal is Apple's alone) - skipped")
        elif m in ("CONFIGURE cuda rc=1", "CONFIGURE cpu rc=1"):
            name = m.split()[1]
            lg = logs / f"configure-{name}.log"
            text = lg.read_text(encoding="utf-8", errors="replace") if lg.is_file() else ""
            line = first_error_line(text) if text else "(no log)"
            print(f"FAILED configure {name}: {line}")
            if enospc is None and disk_full_in(line):
                enospc = str(lg)
            n += 1
        elif m == "CPU-TESTS rc=1":
            lg = logs / "cpu-tests.log"
            if lg.is_file():
                for t, line in failed_cpu_targets(lg.read_text(encoding="utf-8", errors="replace")):
                    print(f"FAILED cpu-tests {t}: {line}")
                    if enospc is None and disk_full_in(line):
                        enospc = str(lg)
                    n += 1
    return n, enospc


if __name__ == "__main__":
    sys.exit(main())
