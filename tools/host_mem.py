"""tools/host_mem.py - saguaro.py's one RAM helper: the free RAM a container or a systemd slice may actually use
(port-cgroup-free-mem, the idea of Basalt PR 1670 / 8a16349bb + f61c39009, our reading).  Every RAM reading the
setup and the dashboard size a machine from takes min(the host figure, the room under the cgroup limits), so a
1.3.5-style start OOM cannot come back as "the box has 128 GB free, the container has an 8 GB limit".  The C++ twin
the engines go through is include/saguaro/platform/host_ram.hpp; the engines/qfn tree's strata::core::host_available_memory
is the reference.

The room is the smallest saturating (limit - usage) over this process's cgroup and each of its ancestors visible
under the mount:
  * cgroup v2: memory.max less memory.current.  `credit_file_cache` adds back the reclaimable file cache -
    memory.stat's `file` counter less its file_dirty and file_writeback pages, never more than memory.current -
    the kernel gives that back at the limit before it kills anything.  A reader that wants the bare
    memory.max - memory.current keeps it False.
  * cgroup v1: <root>/memory/<group>'s memory.limit_in_bytes less memory.usage_in_bytes; a limit at or above
    2^62 is the kernel's "unlimited".  No cache credit on v1.
A v2 line ("0::/path") wins over a v1 line: on a hybrid mount the unified hierarchy is the real one.

None - a host, or a container whose limits are not visible: no cgroup file, no mount, no group directory, "max"
or an unparsable limit at every level.  A limit file that exists but cannot be parsed is skipped, not fatal: the
readers here have always skipped what they cannot read, and one broken file must not turn a reading into an
"unknown RAM".  Not a reservation: other writers can take the room after the sample.
"""
import os
import sys
from dataclasses import dataclass

_UNLIMITED_V1 = 1 << 62          # the kernel's "unlimited": the page-size-rounded near-2^62 figure


@dataclass
class RamProbePaths:
    """The files the reader looks at; the defaults are the real ones (the tests point them at a fixture directory)."""
    meminfo: str = "/proc/meminfo"
    self_cgroup: str = "/proc/self/cgroup"
    cgroup_root: str = "/sys/fs/cgroup"


def _read_text(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def meminfo_key_bytes(path, key):
    """A /proc/meminfo value in bytes (the kernel's lines are always kB); None when the key is absent or
    unreadable.  A malformed line is skipped: the key is unique in meminfo, so there is no other match."""
    text = _read_text(path)
    if text is None:
        return None
    want = key + ":"
    for line in text.splitlines():
        if not line.startswith(want):
            continue
        fields = line[len(want):].split()
        if not fields or not fields[0].isdigit():
            continue
        return int(fields[0]) * 1024
    return None


def meminfo_available_bytes(path="/proc/meminfo"):
    """`MemAvailable:` of a meminfo file, in bytes; None when it cannot be read."""
    return meminfo_key_bytes(path, "MemAvailable")


def meminfo_total_bytes(path="/proc/meminfo"):
    """`MemTotal:` of a meminfo file, in bytes; None when it cannot be read."""
    return meminfo_key_bytes(path, "MemTotal")


def _file_cache_credit(dir_, current):
    """memory.stat's `file`, less its dirty and writeback pages, never more than `current`; 0 without the file
    (a missing or unparsable memory.stat gives no credit; it does not make the room unknown)."""
    text = _read_text(os.path.join(dir_, "memory.stat"))
    file = dirty = writeback = 0
    if text is not None:
        for line in text.splitlines():
            parts = line.split()
            if len(parts) < 2 or not parts[1].isdigit():
                continue
            key, value = parts[0], int(parts[1])
            if key == "file":
                file = value
            elif key == "file_dirty":
                dirty = value
            elif key == "file_writeback":
                writeback = value
    credit = min(file, current)
    credit = 0 if dirty >= credit else credit - dirty
    return 0 if writeback >= credit else credit - writeback


def _read_pure_number(path):
    """A control file's whole number; None when the file is absent or the content is not exactly that number
    ("max" on v2 and the v1 near-2^62 sentinel are the callers' business - "max" simply fails to parse)."""
    text = _read_text(path)
    if text is None:
        return None
    text = text.strip()
    return int(text) if text.isdigit() else None


def _group_room_v2(dir_, credit_file_cache):
    """One group's room on cgroup v2: memory.max less memory.current (the cache credit when asked); None when
    unlimited ("max"), missing or unparsable."""
    limit = _read_pure_number(os.path.join(dir_, "memory.max"))
    current = _read_pure_number(os.path.join(dir_, "memory.current"))
    if limit is None or current is None:
        return None
    usage = current - _file_cache_credit(dir_, current) if credit_file_cache else current
    return limit - usage if limit > usage else 0


def _group_room_v1(dir_):
    """One group's room on cgroup v1: memory.limit_in_bytes less memory.usage_in_bytes; None when unlimited
    (the kernel's near-2^62 figure), missing or unparsable.  No cache credit."""
    limit = _read_pure_number(os.path.join(dir_, "memory.limit_in_bytes"))
    if limit is None or limit >= _UNLIMITED_V1:
        return None
    usage = _read_pure_number(os.path.join(dir_, "memory.usage_in_bytes"))
    if usage is None:
        return None
    return limit - usage if limit > usage else 0


def _walk_rooms(group, root, room):
    """The smallest room of `group` and each of its ancestors up to and including `root` (both inclusive), by
    plain string parents; the caller has normalised and prefix-checked `group` against `root`."""
    best = None
    dir_ = group
    for depth in range(64):
        if depth != 0 and dir_ != root and not dir_.startswith(root + os.sep):
            break                                   # never leave the mount
        r = room(dir_)
        if r is not None and (best is None or r < best):
            best = r
        if dir_ == root:
            break
        parent = os.path.dirname(dir_)
        if not parent or parent == dir_:
            break
        dir_ = parent
    return best


def _group_dir(root, group):
    """The group's directory under the mount, normalised and checked to be the root or under it (a ".." in
    /proc/self/cgroup must not walk out); None when it cannot be resolved.  `group` may carry a leading '/'
    (the v1 lines do) - it is relative to the mount either way."""
    rel = group.lstrip("/")
    dir_ = os.path.normpath(os.path.join(root, rel))
    if dir_ != root and not dir_.startswith(root + os.sep):
        return None
    return dir_


def cgroup_headroom_bytes(paths=None, credit_file_cache=False):
    """The room under the memory limits of this process's cgroup and its ancestors (see the top of the file);
    None when no finite limit is visible.  Linux only: Windows and macOS have no cgroups."""
    if sys.platform != "linux":
        return None
    paths = paths or RamProbePaths()
    text = _read_text(paths.self_cgroup)
    if text is None:
        return None
    v2_group = v1_group = None
    for line in text.splitlines():
        line = line.rstrip("\r")
        if line.startswith("0::/"):
            if v2_group is None:
                v2_group = line[4:]                 # "0::/" alone is the container's root group, and real
        else:
            # v1: "N:controller[,controller]:/path" - the memory controller's own tree
            parts = line.split(":")
            if len(parts) < 3 or "memory" not in parts[1].split(","):
                continue
            if v1_group is None:
                v1_group = ":".join(parts[2:])
    root = os.path.normpath(paths.cgroup_root)
    if v2_group is not None:
        dir_ = _group_dir(root, v2_group)
        if dir_ is None:
            return None
        return _walk_rooms(dir_, root, lambda d: _group_room_v2(d, credit_file_cache))
    if v1_group is not None:
        mroot = os.path.join(root, "memory")
        dir_ = _group_dir(mroot, v1_group)
        if dir_ is None:
            return None
        return _walk_rooms(dir_, mroot, _group_room_v1)
    return None


def ram_under_cgroup_limits(host, paths=None, credit_file_cache=False):
    """What a RAM decision reads: `host` (MemAvailable, plus whatever the caller already credits it, such as ZFS's
    reclaimable ARC) capped by the cgroup room when a limit is visible."""
    room = cgroup_headroom_bytes(paths, credit_file_cache)
    return host if room is None or room >= host else room


def host_ram_available_bytes(paths=None, credit_file_cache=False):
    """The host figure a decision reads: MemAvailable capped by the cgroup room; None when MemAvailable is
    unreadable (the caller's own unknown)."""
    paths = paths or RamProbePaths()
    avail = meminfo_available_bytes(paths.meminfo)
    if avail is None:
        return None
    return ram_under_cgroup_limits(avail, paths, credit_file_cache)