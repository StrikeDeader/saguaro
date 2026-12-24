"""tools/test_direct_read.py - Self-contained unit tests for O_DIRECT aligned/unaligned reads
and automatic buffered fallback when O_DIRECT is refused (e.g. tmpfs / EINVAL), without needing
a GPU or a 60 GB model file.
"""
from __future__ import annotations

import errno
import mmap
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
DIRECT_ALIGN = 4096


def direct_span(off: int, length: int) -> tuple[int, int]:
    """Return (aligned_offset, aligned_length) covering [off, off + length)."""
    a0 = off & ~(DIRECT_ALIGN - 1)
    a1 = (off + length + DIRECT_ALIGN - 1) & ~(DIRECT_ALIGN - 1)
    return a0, a1 - a0


class DirectReaderPy:
    """Reference mirror of ling::sys::DirectGgufReader (O_DIRECT with automatic buffered fallback)."""

    def __init__(self, path: Path, want_direct: bool = True):
        self.path = Path(path)
        self.fd_buf = os.open(self.path, os.O_RDONLY)
        self.fd_dir = -1
        self.direct_refused = False
        if want_direct and hasattr(os, "O_DIRECT"):
            try:
                self.fd_dir = os.open(self.path, os.O_RDONLY | os.O_DIRECT)
            except OSError:
                self.fd_dir = -1
                self.direct_refused = True

    @property
    def direct_active(self) -> bool:
        return self.fd_dir >= 0 and not self.direct_refused

    def close(self) -> None:
        if self.fd_dir >= 0:
            os.close(self.fd_dir)
            self.fd_dir = -1
        if self.fd_buf >= 0:
            os.close(self.fd_buf)
            self.fd_buf = -1

    def read_span(self, off: int, length: int) -> bytes:
        if length == 0:
            return b""
        if self.direct_active:
            a0, span = direct_span(off, length)
            try:
                with mmap.mmap(-1, span) as buf:
                    got = os.preadv(self.fd_dir, [buf], a0)
                    if got >= (off - a0) + length:
                        start = off - a0
                        return buf[start : start + length]
            except OSError as exc:
                if exc.errno != errno.EFAULT:
                    self.direct_refused = True
        return os.pread(self.fd_buf, length, off)


HAVE_PREAD = hasattr(os, "pread")
HAVE_PREADV = hasattr(os, "preadv")


class TestDirectRead(unittest.TestCase):
    def setUp(self):
        self.payload = bytes((i * 131 + 17) & 0xFF for i in range(1 << 20))  # 1 MiB

    def test_direct_span_alignment(self):
        self.assertEqual(direct_span(0, 4096), (0, 4096))
        self.assertEqual(direct_span(13, 5000), (0, 8192))
        self.assertEqual(direct_span(4095, 131073), (0, 135168))
        self.assertEqual(direct_span(8192, 1), (8192, 4096))

    @unittest.skipUnless(HAVE_PREAD and HAVE_PREADV, "needs os.pread and os.preadv (not on Windows)")
    def test_direct_and_buffered_exact_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "sample.bin"
            f.write_bytes(self.payload)
            for want_direct in (True, False):
                rdr = DirectReaderPy(f, want_direct=want_direct)
                try:
                    if not want_direct:
                        self.assertFalse(rdr.direct_active)
                    for off, n in ((0, 4096), (13, 5000), (4095, 131073), (500003, 300000), (len(self.payload) - 19, 19)):
                        self.assertEqual(rdr.read_span(off, n), self.payload[off : off + n])
                finally:
                    rdr.close()

    @unittest.skipUnless(HAVE_PREAD, "needs os.pread (not on Windows)")
    def test_einval_refusal_falls_back_to_buffered(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "sample.bin"
            f.write_bytes(self.payload)
            real_open = os.open

            def fake_open(path, flags, *a, **kw):
                if hasattr(os, "O_DIRECT") and (flags & os.O_DIRECT):
                    raise OSError(errno.EINVAL, "Invalid argument")
                return real_open(path, flags, *a, **kw)

            with mock.patch("os.open", side_effect=fake_open):
                rdr = DirectReaderPy(f, want_direct=True)
                try:
                    self.assertFalse(rdr.direct_active)
                    self.assertEqual(rdr.read_span(12345, 77777), self.payload[12345 : 12345 + 77777])
                finally:
                    rdr.close()

    @unittest.skipUnless(HAVE_PREAD and HAVE_PREADV, "needs os.pread and os.preadv (not on Windows)")
    def test_preadv_refusal_falls_back_to_buffered(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "sample.bin"
            f.write_bytes(self.payload)
            real_open = os.open

            def fake_open(path, flags, *a, **kw):
                if hasattr(os, "O_DIRECT") and (flags & os.O_DIRECT):
                    return real_open(path, flags & ~os.O_DIRECT, *a, **kw)
                return real_open(path, flags, *a, **kw)

            with mock.patch("os.open", side_effect=fake_open), mock.patch(
                "os.preadv", side_effect=OSError(errno.EINVAL, "Invalid argument")
            ) as mock_preadv:
                rdr = DirectReaderPy(f, want_direct=True)
                try:
                    if hasattr(os, "O_DIRECT"):
                        self.assertTrue(rdr.direct_active)
                    self.assertEqual(rdr.read_span(4095, 65537), self.payload[4095 : 4095 + 65537])
                    self.assertFalse(rdr.direct_active)
                    calls_after_first = mock_preadv.call_count
                    self.assertEqual(rdr.read_span(500003, 300000), self.payload[500003 : 500003 + 300000])
                    self.assertEqual(mock_preadv.call_count, calls_after_first)
                finally:
                    rdr.close()

    @unittest.skipUnless(sys.platform.startswith("linux") and Path("/dev/shm").is_dir(), "Linux /dev/shm tmpfs check")
    def test_tmpfs_odirect_or_fallback(self):
        f = Path("/dev/shm") / f"maya_ling_odirect_ut_{os.getpid()}.bin"
        spans = ((0, 4096), (13, 5000), (4095, 65537), (500003, 300000), (len(self.payload) - 19, 19))
        try:
            f.write_bytes(self.payload)
            # Linux >= 6.8 supports O_DIRECT on tmpfs while older kernels refuse it with EINVAL;
            # accept either mode and verify exact byte-for-byte reads in both direct and buffered modes.
            rdr_dir = DirectReaderPy(f, want_direct=True)
            try:
                self.assertIsInstance(rdr_dir.direct_active, bool)
                for off, n in spans:
                    self.assertEqual(rdr_dir.read_span(off, n), self.payload[off : off + n])
            finally:
                rdr_dir.close()

            rdr_buf = DirectReaderPy(f, want_direct=False)
            try:
                self.assertFalse(rdr_buf.direct_active)
                for off, n in spans:
                    self.assertEqual(rdr_buf.read_span(off, n), self.payload[off : off + n])
            finally:
                rdr_buf.close()
        finally:
            if f.exists():
                f.unlink()

    @unittest.skipUnless(sys.platform.startswith("linux"), "ling_sys.hpp is Linux's reader (cpu_set_t, sys/sysmacros.h)")
    def test_ling_sys_direct_reader_reads_exact_spans(self):
        # (was a pin over the header's text - the class and method names; P1 item 7: it runs - a fixture TU
        #  against the real src/ling/ling_sys.hpp, host-compiled with the host C++ compiler, CPU only, no GPU:
        #  the real ling::sys::DirectGgufReader over a real file returns the exact spans, and the same exact
        #  bytes when the unbuffered descriptor is refused at open or mid-read - the open_direct /
        #  direct_is_refused / pread_full contract the old names stood in for.)
        compiler = shutil.which("c++") or shutil.which("g++")
        if compiler is None:
            self.skipTest("a host C++ compiler is needed")
        fixture = r"""
#include "ling_sys.hpp"
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static uint8_t want_byte(uint64_t i) { return (uint8_t) ((i * 131u + 17u) & 0xFFu); }

static int check_span(const char* name, const ling::sys::DirectGgufReader& rdr, uint64_t off, size_t n) {
    std::vector<uint8_t> got(n);
    if (!rdr.read_span(off, n, got.data())) {
        std::fprintf(stderr, "%s: read_span(%llu, %zu) failed\n", name, (unsigned long long) off, n);
        return 1;
    }
    for (size_t i = 0; i < n; ++i) {
        if (got[i] != want_byte(off + i)) {
            std::fprintf(stderr, "%s: byte %zu of read_span(%llu, %zu) is wrong\n", name, i,
                         (unsigned long long) off, n);
            return 1;
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::string path = argv[1];
    const uint64_t len = 1ull << 20;
    const uint64_t spans[][2] = {{0, 4096}, {13, 5000}, {4095, 131073}, {500003, 300000}, {len - 19, 19}};
    // (O_DIRECT wanted: the exact bytes whether the filesystem takes the unbuffered descriptor or refuses it)
    {
        ling::sys::DirectGgufReader rdr;
        std::string err;
        if (!rdr.open(path, true, err) || !rdr.is_open()) {
            std::fprintf(stderr, "open failed: %s\n", err.c_str());
            return 1;
        }
        for (const auto& s : spans)
            if (check_span("direct-wanted", rdr, s[0], (size_t) s[1])) return 1;
    }
    // (open-time refusal: the buffered fallback takes over, the same bytes)
    {
        ling::sys::DirectGgufReader rdr;
        std::string err;
        if (!rdr.open_direct_refused_for_test(path, EINVAL, err) || !rdr.is_open()) {
            std::fprintf(stderr, "open_direct_refused_for_test failed: %s\n", err.c_str());
            return 1;
        }
        if (rdr.direct_active()) {
            std::fprintf(stderr, "direct_active() after an open refusal\n");
            return 1;
        }
        for (const auto& s : spans)
            if (check_span("open-refused", rdr, s[0], (size_t) s[1])) return 1;
    }
#if !defined(_WIN32)
    // (read-time refusal: the unbuffered read is refused mid-flight, the buffered path takes over)
    {
        ling::sys::DirectGgufReader rdr;
        std::string err;
        if (!rdr.open(path, true, err) || !rdr.force_direct_read_refusal_for_test()) return 1;
        for (const auto& s : spans)
            if (check_span("read-refused", rdr, s[0], (size_t) s[1])) return 1;
    }
#endif
    std::printf("DirectGgufReader OK\n");
    return 0;
}
"""
        scratch = ROOT / "scratch"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            d = Path(d)
            payload = d / "sample.bin"
            payload.write_bytes(bytes((i * 131 + 17) & 0xFF for i in range(1 << 20)))
            src, exe = d / "direct_gguf_reader.cpp", d / "direct_gguf_reader"
            src.write_text(fixture, encoding="utf-8")
            build = subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                                    "-I", str(ROOT / "src" / "ling"), "-I", str(ROOT / "src" / "ds4"),
                                    "-I", str(ROOT / "include"), str(src), "-o", str(exe)],
                                   capture_output=True, text=True, timeout=120)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            run = subprocess.run([str(exe), str(payload)], capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("DirectGgufReader OK", run.stdout)


if __name__ == "__main__":
    unittest.main()
