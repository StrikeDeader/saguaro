"""serve/file_cache.py - PLAN-context-panel-held step 2: what of the engine's session folder the OS page cache holds.

A conversation the engine gave its slot back lives in its session file; the OS usually still holds those pages in
RAM (they were written or read minutes ago), so the next turn reads them back from there instead of the drive -
the 2,898 >=1 GB restores of 12-11, 26 of them over a second, the slowest 3.6 s.  mincore(2) over a read-only
mapping of a file says which of its pages are resident right now; summed over the session folder's files, that is
the saved context the OS holds in RAM.  The Monitor shows it as "in RAM (file cache)" - in the PARKED colour,
separately labelled from the engine's own park, and never counted against capacity: the OS can drop any of it at
any moment.

Linux only (mincore(2)): Mac and Windows measure nothing and the panel says nothing.  A filesystem whose cache is
not the kernel's page cache (ZFS's ARC, for one) reads as 0 - the measure cannot see it.  The figure is cached
FILE_CACHE_TTL_S seconds per folder: the Monitor polls /metrics about every second, and the folder moves with the
engine's saves, not with every poll.  Nothing here ever raises: a measure that cannot run reads as None (the panel
says nothing) rather than a figure nobody knows.
"""
from __future__ import annotations

import ctypes
import os
import sys
import time

FILE_CACHE_TTL_S = 5.0                       # (the plan: "cheap, cached a few seconds")
SESSION_EXTS = (".session", ".sessionlog")   # (the engine's session files - session_dir.cpp's own two; the .tmp
                                             #  strays and the old q36 saves are not conversations)
_PROT_READ, _MAP_PRIVATE = 1, 2              # (mmap(2): a read-only private mapping - reading the residency
                                             #  never writes the file and never faults a page in)


def _page_size() -> int:
    try:
        return int(os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return 4096


class _Mincore:
    """libc's mincore(2), set up once: mmap / mincore / munmap with the pointer widths right."""

    def __init__(self):
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                              ctypes.c_int, ctypes.c_long]
        libc.mincore.restype = ctypes.c_int
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        libc.munmap.restype = ctypes.c_int
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self.libc = libc
        self.page = _page_size()
        self.map_failed = ctypes.c_void_p(-1).value


_MC = None


def _mincore() -> _Mincore:
    global _MC
    if _MC is None:
        _MC = _Mincore()
    return _MC


def resident_bytes(path) -> int | None:
    """How many bytes of `path` the OS page cache holds now.  None where the measure cannot run (not Linux, no
    libc, the file cannot be opened or mapped) or says nothing; 0 when it runs and no page is resident."""
    if sys.platform != "linux":
        return None
    try:
        mc = _mincore()
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            if size <= 0:
                return 0
            addr = mc.libc.mmap(None, size, _PROT_READ, _MAP_PRIVATE, fd, 0)
            if addr is None or addr == mc.map_failed:
                return None
            try:
                vec = (ctypes.c_char * ((size + mc.page - 1) // mc.page))()
                if mc.libc.mincore(ctypes.c_void_p(addr), size, vec) != 0:
                    return None
                resident = sum(mc.page for b in vec.raw if b & 1)
            finally:
                mc.libc.munmap(ctypes.c_void_p(addr), size)
            if os.fstat(fd).st_size != size:
                # (the engine's writer moved the file under the measure: the figure is of a file that no longer
                #  exists - say nothing)
                return None
            return resident
        finally:
            os.close(fd)
    except (OSError, ValueError, MemoryError, TypeError, AttributeError):
        return None


class FolderProbe:
    """The session folder's resident bytes, measured at most once every FILE_CACHE_TTL_S seconds per folder.
    The result - a figure or None - is cached alike: a folder that cannot be measured is not rescanned every
    poll either."""

    def __init__(self):
        self._seen: dict = {}                 # folder -> (when, bytes or None)

    def resident_bytes(self, directory) -> int | None:
        """How many bytes of `directory`'s session files the OS page cache holds now.  None when there is no
        folder, the measure cannot run here, or any file of it cannot be measured (a partial figure presented
        as the total would be a claim nobody knows)."""
        if not directory or sys.platform != "linux":
            return None
        key = str(directory)
        now = time.monotonic()
        hit = self._seen.get(key)
        if hit is not None and now - hit[0] < FILE_CACHE_TTL_S:
            return hit[1]
        total, complete = 0, True
        try:
            entries = sorted(os.scandir(key), key=lambda de: de.name)
        except OSError:
            self._seen[key] = (now, None)
            return None
        for de in entries:
            try:
                if os.path.splitext(de.name)[1] not in SESSION_EXTS or not de.is_file(follow_symlinks=False):
                    continue
                n = resident_bytes(de.path)
            except OSError:
                n = None                      # (the file vanished between the listing and the measure: it is
                complete = False              #  gone, but the listing said it was there - say nothing)
            if n is None:
                complete = False
                continue
            total += n
        result = total if complete else None
        self._seen[key] = (now, result)
        return result