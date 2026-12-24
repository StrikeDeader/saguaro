// engines/qfn/include/saguaro_qfn/platform/protocol_out.hpp - the engine's stdout carries protocol lines and nothing else
// (PLAN-p1-stdout-swap, ref/ARCH-saguaro.md section 1's "Protocol fd").
//
// At the start of serve (before any protocol line, before any thread) protocol_init() dups the real stdout fd -
// the pipe the server reads - and points fd 1 at stderr, so a stray printf/puts/cout from this engine or from
// linked code can never corrupt a protocol line: it lands on stderr, the engine log.  Every protocol emission
// then goes through protocol_printf()/protocol_write() below, which write the dup'd fd directly (one write(2)
// per call: a line arrives whole).  On Windows the dup'd fd is set _O_BINARY, so no CRLF translation touches a
// line.  Before init the fd is 1, so a line written outside serve mode (a CLI check, --version) lands where it
// always did.  The lint tools/lint/stdout_lint.py keeps the engine sources to this one writer.
//
// Header only, no dependencies.  protocol_init() is called once, from the serve entry, before any thread starts;
// the writers are plain write(2) calls and need no lock (a line is one call, however many threads emit).
#pragma once

#include <cerrno>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <vector>

#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#else
#include <unistd.h>
#endif

namespace strata::platform {

namespace protocol_detail {

inline int& fd_slot() {
    static int fd = 1;   // (before init: fd 1, stdout - a line outside serve mode lands where it always did)
    return fd;
}

inline bool& done_slot() {
    static bool done = false;
    return done;
}

}   // namespace protocol_detail

/// The fd protocol lines go to: the real stdout's dup once protocol_init() has run, fd 1 before it.
inline int protocol_fd() { return protocol_detail::fd_slot(); }

/// True once protocol_init() has swapped fd 1 onto stderr (false before it, or if the swap failed).
inline bool protocol_swapped() { return protocol_detail::done_slot(); }

/// Take the protocol fd and point fd 1 at stderr - once, from the serve entry, before any protocol line and
/// before any thread.  A failure (dup/dup2 refused) is said on stderr and leaves fd 1 alone: the engine then
/// serves as it always did rather than not serving.
inline void protocol_init() {
    if (protocol_detail::done_slot()) return;
#ifdef _WIN32
    const int proto = _dup(1);
    if (proto < 0) {
        std::fprintf(stderr, "saguaro: cannot dup stdout for the protocol (errno %d) - it stays on fd 1\n", errno);
        return;
    }
    if (_setmode(proto, _O_BINARY) == -1) {
        std::fprintf(stderr, "saguaro: cannot set the protocol fd binary (errno %d) - lines may carry CRLF\n", errno);
        // (the fd is still the real stdout: keep it, a mangled mode is better than no protocol)
    }
    if (_dup2(_fileno(stderr), 1) == -1) {
        std::fprintf(stderr, "saguaro: cannot point fd 1 at stderr (errno %d) - the protocol stays on fd 1\n", errno);
        _close(proto);
        return;
    }
#else
    const int proto = dup(1);
    if (proto < 0) {
        std::fprintf(stderr, "saguaro: cannot dup stdout for the protocol (errno %d) - it stays on fd 1\n", errno);
        return;
    }
    if (dup2(fileno(stderr), 1) == -1) {
        std::fprintf(stderr, "saguaro: cannot point fd 1 at stderr (errno %d) - the protocol stays on fd 1\n", errno);
        close(proto);
        return;
    }
#endif
    protocol_detail::fd_slot() = proto;
    protocol_detail::done_slot() = true;
}

/// Write bytes to the protocol fd - one write, whatever the thread: a line arrives whole.
inline void protocol_write(const char* p, size_t n) {
    const int fd = protocol_fd();
#ifdef _WIN32
    while (n > 0) {
        const int w = _write(fd, p, (unsigned) n);
        if (w <= 0) break;
        p += w;
        n -= (size_t) w;
    }
#else
    while (n > 0) {
        const ssize_t w = write(fd, p, n);
        if (w <= 0) break;
        p += w;
        n -= (size_t) w;
    }
#endif
}

/// One protocol line, printf-style, to the protocol fd (the server reads it whole; a stray printf now goes to
/// stderr).  A line longer than the stack buffer is formatted on the heap rather than truncated.
inline void protocol_printf(const char* fmt, ...) {
    char buf[4096];
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if ((size_t) n < sizeof buf) {
        protocol_write(buf, (size_t) n);
        return;
    }
    std::vector<char> big((size_t) n + 1);
    va_start(ap, fmt);
    std::vsnprintf(big.data(), big.size(), fmt, ap);
    va_end(ap);
    protocol_write(big.data(), (size_t) n);
}

}   // namespace strata::platform