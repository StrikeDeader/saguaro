"""tools/os_prep.py - OS preparation for dedicated mode (D-020, P11 item 5) and Visual Studio's clang component
(D-021): what the OS must allow before an install pins RAM, read and judged, with the exact fix for each case.

Dedicated mode pins the plan's RAM tier (QFN's --resident-budget-gib, GLM / DeepSeek's pinned CPU-lane tier); the
pin only works if the OS lets this process page-lock that much:

  * Linux: the memory-lock limit (RLIMIT_MEMLOCK, `ulimit -l`).  Two places set it: the account's
    /etc/security/limits.conf (a login shell) and a systemd unit's LimitMEMLOCK= (the service - the process's own
    rlimit under a unit IS that limit).  saguaro.sh raises the soft limit to the hard one at start and says once
    when even the hard one is too low; this module judges the limit the install actually runs with - the unit's when
    it runs under a unit, the shell's hard limit otherwise - and prints the fix for that context: the limits.conf
    line, or the unit drop-in.
  * Windows: the "Lock pages in memory" right (SeLockMemoryPrivilege) - without it the engine's pin fails however
    much RAM is free; the fix is the user right assignment.  And the clang-cl the engine's C++ is compiled by
    (D-021): Visual Studio's "Clang compiler for Windows" component or a standalone LLVM.
  * macOS: the wired-memory limit (iogpu.wired_limit_mb) - how much memory the GPU driver may wire; Metal's
    unified-memory allocations fail past it.  The fix is a sysctl.

The verdicts are pure functions of the state handed to them (no I/O), so tools/test_os_prep.py tests them with
fake values; the readers below take the real OS's state and feed them.  A verdict is {"status": ..., "lines": ...}:
"ok" (nothing wrong - a Mac's reading is reported as an ok line), "warn" (shared mode: the install starts, the pin
comes up short) or "refuse" (dedicated mode: the start would not keep the pin - D-020: no silent fallback from a
promise the box did not keep; saguaro.py's setup stops there, --check reports without stopping).

Nothing here refuses on its own: the verdict's mode is what decides (the RAM budget's rule - tools/ram_budget.py:
a pick below the top is the shared mode; a big-RAM box, never asked, runs dedicated).
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

UNLIMITED = "unlimited"      # how `ulimit -l` and LimitMEMLOCK spell "no limit" (the reader's figure, not a number)
MIN_PIN_GIB = 8.0            # the smallest pinned RAM tier a plan can lay out: qfn_fit's resident_budget_gib floor
                             # (max(8, RAM - spare) GB) - the same 8 GiB saguaro.sh's raise_memlock judges against


def _kib(gib) -> int | None:
    """A GiB figure in KiB (`ulimit -l`'s unit); None stays None (nothing to pin)."""
    return None if gib is None else int(round(float(gib) * 2 ** 20))


# ------------------------------------------------------------------------------------------------ Linux
def systemd_unit_name(cgroup_text: str) -> str | None:
    """The unit a /proc/self/cgroup names this process runs in ("0::/system.slice/saguaro.service" and the v1
    "12:pids:/system.slice/saguaro.service" both give "saguaro.service"): the last .service in the path, None when
    there is none (a host, a container, a slice without a unit)."""
    for line in cgroup_text.splitlines():
        if ":" not in line:
            continue
        path = line.rsplit(":", 1)[-1].strip("/")
        for part in reversed(path.split("/")):
            if part.endswith(".service"):
                return part
    return None


def unit_memlock_kib(systemctl_value: str | None) -> int | None:
    """A `systemctl show -p LimitMEMLOCK --value` answer in KiB: "infinity" is UNLIMITED, a byte figure is divided
    to KiB; anything else (no answer, unparsable) is None - under a unit the process's own hard rlimit is that
    limit's value, so the verdict falls back to it."""
    if not systemctl_value:
        return None
    v = systemctl_value.strip()
    if v.lower() == "infinity":
        return UNLIMITED
    try:
        return int(v) // 1024
    except ValueError:
        return None


def _shell_memlock_line(hard_kib, need: str) -> str:
    return (f"the memory-lock limit (`ulimit -l`) is {hard_kib} KiB, under the {need} the pinned RAM tier needs: "
            f"the engine pins at most {hard_kib} KiB and reads the rest of the tier from the SSD. Fix: a "
            f'"<user> - memlock unlimited" line in /etc/security/limits.conf, then log out and in')


def linux_memlock_verdict(hard_kib, under_unit, unit_limit_kib, need_kib, mode, unit_name=None):
    """The memory-lock limit judged against what the plan pins (D-020).  `hard_kib`: the shell's hard limit in KiB
    (`ulimit -l`'s figure; UNLIMITED, or None when it could not be read - nothing is said then).  `under_unit`:
    the install runs under a systemd unit.  `unit_limit_kib`: that unit's LimitMEMLOCK in KiB (UNLIMITED, or None
    when it could not be read - under a unit the shell's hard reading IS that limit, so the verdict falls back to
    it).  `need_kib`: the pinned RAM the plan needs in KiB (None or 0: nothing to pin, always ok).  `mode`:
    "dedicated" or "shared".  `unit_name`: the unit's name for the drop-in path, when known.

    Under a unit both limits are checked, each with its own fix: the unit's LimitMEMLOCK (the service's own limit;
    a drop-in /etc/systemd/system/<unit>.d/90-saguaro-memlock.conf with LimitMEMLOCK=infinity) and the shell's
    reading when it is a different figure from the unit's (the account's limits.conf line).  Elsewhere the shell's
    hard limit is the one that counts (saguaro.sh raises the soft to it at start) and its fix is the limits.conf
    line.  A short limit under `mode` "dedicated" refuses (the start would not keep the pin), under "shared" warns;
    unlimited or at-or-above the need: ok with nothing said."""
    if mode not in ("dedicated", "shared"):
        raise ValueError(f"os_prep: unknown mode {mode!r}")
    if not need_kib:
        return {"status": "ok", "lines": []}
    need = f"{need_kib // 2 ** 20} GiB" if need_kib % 2 ** 20 == 0 else f"{need_kib} KiB"
    lines = []

    def short(limit):
        return isinstance(limit, int) and limit < need_kib

    if under_unit:
        unit = unit_limit_kib if unit_limit_kib is not None else hard_kib
        if short(unit):
            lines.append(
                f"the systemd unit's LimitMEMLOCK is {unit} KiB, under the {need} the pinned RAM tier needs: the "
                f"service pins at most {unit} KiB and the rest of the tier is read from the SSD. Fix: a drop-in "
                f"/etc/systemd/system/{unit_name or '<the unit>'}.d/90-saguaro-memlock.conf with a '[Service]' "
                f"section holding 'LimitMEMLOCK=infinity', then sudo systemctl daemon-reload and restart the service")
        if unit_limit_kib is not None and short(hard_kib) and hard_kib != unit_limit_kib:
            # a different figure from the unit's configured value (the rlimit the process actually got): say it too
            lines.append(_shell_memlock_line(hard_kib, need))
    elif short(hard_kib):
        lines.append(_shell_memlock_line(hard_kib, need))
    if not lines:
        return {"status": "ok", "lines": []}
    return {"status": "refuse" if mode == "dedicated" else "warn", "lines": lines}


def linux_memlock_state() -> dict:
    """What this OS says about the memory-lock limit, for linux_memlock_verdict: the process's hard RLIMIT_MEMLOCK
    in KiB (UNLIMITED for unlimited, None when it cannot be read), whether the process runs under a systemd unit
    (systemd sets NOTIFY_SOCKET and INVOCATION_ID for a service), that unit's name from /proc/self/cgroup and its
    LimitMEMLOCK from `systemctl show`, each None when it cannot be read."""
    hard = None
    try:
        import resource
        s, h = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        hard = UNLIMITED if h == resource.RLIM_INFINITY else h // 1024
    except (ImportError, OSError, ValueError):
        pass
    under_unit = bool(os.environ.get("NOTIFY_SOCKET") or os.environ.get("INVOCATION_ID"))
    unit_name = unit_limit = None
    if under_unit:
        try:
            unit_name = systemd_unit_name(Path("/proc/self/cgroup").read_text())
        except OSError:
            unit_name = None
        unit_limit = _systemctl_limit_memlock(unit_name)
    return {"hard_kib": hard, "under_unit": under_unit, "unit_limit_kib": unit_limit, "unit_name": unit_name}


def _systemctl_limit_memlock(unit_name):
    """`systemctl show <unit> -p LimitMEMLOCK --value` through unit_memlock_kib; None when there is no unit, no
    systemctl to run, or an answer it cannot parse."""
    if not unit_name:
        return None
    try:
        p = subprocess.run(["systemctl", "show", unit_name, "-p", "LimitMEMLOCK", "--value"],
                           capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return unit_memlock_kib(p.stdout) if p.returncode == 0 else None


# ------------------------------------------------------------------------------------------------ Windows
def windows_lock_pages_verdict(granted, need_gib, mode):
    """The "Lock pages in memory" right (SeLockMemoryPrivilege) judged against what the plan pins (D-020).
    `granted`: whether this process's token holds the right (True / False; None when it could not be read -
    nothing is said then).  The right is all-or-nothing - without it the engine's pin fails however much RAM is
    free - so `need_gib` only says whether anything is pinned at all (None or 0: nothing to pin, ok).  `mode`:
    "dedicated" or "shared".  Not held: refuse under "dedicated" (the start would not keep the pin), warn under
    "shared", with the fix - the right assigned to the account in secpol.msc / gpedit.msc's User Rights
    Assignment, then log off and on."""
    if mode not in ("dedicated", "shared"):
        raise ValueError(f"os_prep: unknown mode {mode!r}")
    if not need_gib or granted is not False:      # (None: unreadable - nothing is said, as everywhere)
        return {"status": "ok", "lines": []}
    return {"status": "refuse" if mode == "dedicated" else "warn",
            "lines": ["the account does not hold the \"Lock pages in memory\" right (SeLockMemoryPrivilege): the "
                      "engine cannot pin any of the RAM tier, however much is free. Fix: secpol.msc > Local "
                      "Policies > User Rights Assignment > \"Lock pages in memory\" - add the account, then log "
                      "off and on again (gpedit.msc > Computer Configuration > Windows Settings > Security "
                      "Settings > Local Policies > User Rights Assignment on Pro and above)"]}


def windows_lock_pages_state():
    """Whether this process's token holds SeLockMemoryPrivilege: True / False, or None when it could not be read
    (not Windows, no advapi32, an API failure).  A right assigned to the account is in the token's privilege
    list; whether it is enabled there does not matter to the reading - a process can enable a held privilege
    itself."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes
        advapi32 = ctypes.windll.advapi32
        kernel32 = ctypes.windll.kernel32
        token = wintypes.HANDLE()
        if not advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), 0x0008, ctypes.byref(token)):
            return None                       # (TOKEN_QUERY)
        try:
            size = wintypes.DWORD()
            advapi32.GetTokenInformation(token, 3, None, 0, ctypes.byref(size))   # (TokenPrivileges; the size)
            if not size.value:
                return None
            buf = ctypes.create_string_buffer(size.value)
            if not advapi32.GetTokenInformation(token, 3, buf, size.value, ctypes.byref(size)):
                return None
            count = wintypes.DWORD.from_buffer_copy(buf, 0).value
            name = ctypes.create_unicode_buffer(256)
            got = wintypes.DWORD(256)
            for i in range(count):
                luid = ctypes.c_uint64.from_buffer_copy(buf, 4 + i * 12)         # (LUID + Attributes, 12 B each)
                if advapi32.LookupPrivilegeNameW(None, ctypes.byref(luid), name, ctypes.byref(got)) \
                        and name.value == "SeLockMemoryPrivilege":
                    return True
            return False
        finally:
            kernel32.CloseHandle(token)
    except Exception:                        # (a probe that raises is a probe that read nothing)
        return None


VS_CLANG_COMPONENT = "Microsoft.VisualStudio.Component.VC.Llvm.Clang"   # the "Clang compiler for Windows"
#  component's id, for vswhere's -requires


def windows_vs_clang_verdict(vs_clang_cl, llvm_clang_cl):
    """The clang-cl the engine's C++ is compiled by on Windows (D-021: clang-cl for ALL engine C++, MSVC only as
    nvcc's host compiler), and whether it comes from Visual Studio's clang component.  `vs_clang_cl` /
    `llvm_clang_cl`: the two clang-cl.exe found - Visual Studio's VC\\Tools\\Llvm\\x64\\bin (the 'Clang compiler
    for Windows' component) or a standalone LLVM (Program Files\\LLVM\\bin, then PATH) - each None when not
    found.  VS's: ok, naming it.  Only standalone LLVM: ok, noting VS's component is not installed and how to
    add it.  Neither: warn - the engine's C++ cannot compile without one - with how to add either."""
    if vs_clang_cl:
        return {"status": "ok",
                "lines": [f"the C++ compiler for the engine's sources: clang-cl ({vs_clang_cl}, Visual Studio's "
                          f"clang component)"]}
    if llvm_clang_cl:
        return {"status": "ok",
                "lines": [f"the C++ compiler for the engine's sources: clang-cl ({llvm_clang_cl}, standalone "
                          f"LLVM); Visual Studio's clang component is not installed - optional: Visual Studio "
                          f"Installer > Modify > this installation > Individual components > 'Clang compiler "
                          f"for Windows'"]}
    return {"status": "warn",
            "lines": ["no clang-cl found - the engine's C++ needs it (MSVC's cl alone does not compile them). "
                      "Add one: Visual Studio Installer > Modify > this installation > Individual components > "
                      "tick 'Clang compiler for Windows', or install LLVM from "
                      "https://www.llvm.org/download/"]}


def windows_vs_clang_state() -> dict:
    """Visual Studio's clang-cl (the 'Clang compiler for Windows' component, found through vswhere's -requires)
    and standalone LLVM's clang-cl, each None when not found.  vswhere is the Visual Studio Installer's copy,
    the standalone one on PATH when it is missing (setup.find_vcvars' rule)."""
    llvm = _llvm_clang_cl()
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / \
        "Microsoft Visual Studio/Installer/vswhere.exe"
    if not vswhere.is_file():
        found = shutil.which("vswhere.exe")
        if not found:
            return {"vs_clang_cl": None, "llvm_clang_cl": llvm}
        vswhere = Path(found)
    try:
        p = subprocess.run([str(vswhere), "-latest", "-prerelease", "-products", "*", "-requires",
                            VS_CLANG_COMPONENT, "-property", "installationPath"],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return {"vs_clang_cl": None, "llvm_clang_cl": llvm}
    if p.returncode != 0 or not p.stdout.strip():
        return {"vs_clang_cl": None, "llvm_clang_cl": llvm}
    cand = Path(p.stdout.strip()) / "VC" / "Tools" / "Llvm" / "x64" / "bin" / "clang-cl.exe"
    return {"vs_clang_cl": str(cand) if cand.is_file() else None, "llvm_clang_cl": llvm}


def _llvm_clang_cl():
    """A standalone LLVM's clang-cl: its folder under the 64-bit Program Files first (saguaro.py's find_clang_cl's
    rule: ProgramW6432, not ProgramFiles - under a 32-bit Python ProgramFiles names the x86 one), then PATH."""
    pf = os.environ.get("ProgramW6432") or os.environ.get("ProgramFiles", r"C:\Program Files")
    p = Path(pf) / "LLVM" / "bin" / "clang-cl.exe"
    if p.is_file():
        return str(p)
    return shutil.which("clang-cl")


# ------------------------------------------------------------------------------------------------ macOS
def mac_wired_limit_verdict(wired_mb, need_gib, mode):
    """The wired-memory limit (iogpu.wired_limit_mb) reported against what the plan needs (D-020's Mac offer): how
    much memory the GPU driver may wire; Metal's unified-memory allocations fail past it.  `wired_mb`: the sysctl's
    value in MiB, None when unset or unreadable (the driver's default applies; older macOS has no such key).  0 is
    the same as unset - the key's own "not raised", what `sysctl -n` answers while macOS's default applies (the
    beta.8 Mac gate: a stock `--setup --model ik2` was refused for "the wired-memory limit ... is 0 MB") - so it
    reads as None here too.  `need_gib`: the wired memory the plan needs (GiB; None or 0: nothing to wire, ok).
    `mode`: "dedicated" or "shared".

    Set and at-or-above the need: ok, reporting the reading.  Set under it: refuse under "dedicated" (the start
    would not keep the pin), warn under "shared", with the fix - sudo sysctl iogpu.wired_limit_mb=<the need in
    MiB>, at once and resetting at reboot (a LaunchDaemon makes it stick).  Unset (None or 0): ok with an
    informational line - the driver's default applies, and the fix if a map ever fails."""
    if mode not in ("dedicated", "shared"):
        raise ValueError(f"os_prep: unknown mode {mode!r}")
    if not need_gib:
        return {"status": "ok", "lines": []}
    need_mb = int(math.ceil(need_gib * 1024))
    wired_mb = None if not wired_mb else wired_mb      # (0: the key not raised - macOS's default applies)
    if wired_mb is None:
        return {"status": "ok",
                "lines": [f"the wired-memory limit (iogpu.wired_limit_mb) is not set: the driver's default applies. "
                          f"The plan needs {need_gib:g} GiB wired; if a Metal map ever fails, raise it with "
                          f"sudo sysctl iogpu.wired_limit_mb={need_mb}"]}
    if wired_mb < need_mb:
        return {"status": "refuse" if mode == "dedicated" else "warn",
                "lines": [f"the wired-memory limit (iogpu.wired_limit_mb) is {wired_mb} MB, under the "
                          f"{need_gib:g} GiB ({need_mb} MB) the plan's memory needs: Metal's unified-memory "
                          f"allocations fail past it. Fix: sudo sysctl iogpu.wired_limit_mb={need_mb} (at once, "
                          f"resets at reboot; a LaunchDaemon makes it stick)"]}
    return {"status": "ok",
            "lines": [f"the wired-memory limit (iogpu.wired_limit_mb) is {wired_mb} MB, at or above the "
                      f"{need_gib:g} GiB the plan's memory needs"]}


def mac_wired_limit_state():
    """`sysctl -n iogpu.wired_limit_mb` in MiB (the figure the key holds), or None: not macOS, no sysctl, the key
    absent (older macOS, or unset) or an unreadable answer.  0 - the key there but not raised, macOS's default
    applying - is returned as 0; mac_wired_limit_verdict reads it as unset."""
    if sys.platform != "darwin":
        return None
    try:
        p = subprocess.run(["sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if p.returncode != 0:
        return None
    try:
        return int(p.stdout.strip())
    except ValueError:
        return None


# ------------------------------------------------------------------------------------------------ gather
def merge_verdicts(verdicts: list) -> tuple:
    """(status, lines) over several verdicts: the status the worst of them ("refuse" beats "warn" beats "ok").
    The lines keep their verdict order within their severity, with the refusing verdicts' lines LAST: the setup
    headlines the last line (os_prep_check's fail), and a refusal must be that headline even when a later verdict
    only warns - Windows's lock-pages refuses while the clang component merely warns, and the warn must not become
    the failure reason (NITS-141 p11-os-prep N3)."""
    status, lines, refusing = "ok", [], []
    for v in verdicts:
        if v["status"] == "refuse":
            status = "refuse"
            refusing += v["lines"]
        else:
            if v["status"] == "warn" and status != "refuse":
                status = "warn"
            lines += v["lines"]
    return status, lines + refusing


def os_prep_status(mode: str, need_gib=None) -> tuple:
    """The verdicts for this OS, gathered (merge_verdicts): (status, lines), "ok" with no lines when there is
    nothing to say.  `need_gib`: the pinned / wired memory the plan needs (GiB); None or 0: nothing to pin, every
    verdict ok.  Linux: the memory-lock limit.  Windows: the lock-pages right and the VS clang component.  macOS:
    the wired-memory limit."""
    if mode not in ("dedicated", "shared"):
        raise ValueError(f"os_prep: unknown mode {mode!r}")
    need_kib = _kib(need_gib)
    verdicts = []
    if sys.platform.startswith("linux"):
        st = linux_memlock_state()
        verdicts.append(linux_memlock_verdict(st["hard_kib"], st["under_unit"], st["unit_limit_kib"],
                                              need_kib, mode, st["unit_name"]))
    elif sys.platform == "win32":
        verdicts.append(windows_lock_pages_verdict(windows_lock_pages_state(), need_gib, mode))
        verdicts.append(windows_vs_clang_verdict(**windows_vs_clang_state()))
    elif sys.platform == "darwin":
        verdicts.append(mac_wired_limit_verdict(mac_wired_limit_state(), need_gib, mode))
    return merge_verdicts(verdicts)