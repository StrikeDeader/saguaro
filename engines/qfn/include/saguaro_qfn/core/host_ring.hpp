// include/saguaro_qfn/core/host_ring.hpp - P125z2 Part 3: the always-on, SILENT ring of host-range events.
//
// What the sticky fault needs after the fact (the manager can only match the amdgpu kernel line's fault
// address to a range if the ranges' history survived): every reserve / pin / unpin / re-registration of a
// host K/V range (old/new host + device pointer, bytes, pool, thread, epoch, a monotonic time), and every
// Part-2 bound-check failure. A fixed 512-slot array with atomic publication - lock-free (a signal handler
// must be able to read it), static storage (no allocation per event), and NO per-token entries: pins, unpins,
// re-registrations and failures only, so serving never fills it and never writes it out.
//
// It prints at exactly two moments: the FATAL sticky-fault exit (device_error.hpp, before _Exit) and SIGUSR1
// (generate.cpp) - the last N events in time order, so the fault's address can be matched to a range
// afterwards. SAGUARO_DEBUG_VA=1 keeps the existing verbose per-event stderr lines (va_debug.hpp) for live
// diagnosis; the ring stays silent either way. A production run with no fault prints nothing new.
//
// No CUDA here: pure atomics - tests/core/host_ring_test.cpp wraps it, checks the order and the bound-fail
// record with no device.
#pragma once

#include <saguaro_qfn/core/host_gate.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#ifndef _WIN32
#include <cerrno>
#include <unistd.h>
#endif

namespace strata::core::host_ring {

enum Op : int32_t {
    kNone = 0,
    kReserve = 1,   // the elastic copy's whole host range reserved (no GPU mapping yet)
    kPin = 2,       // a piece/prefix registered (bytes become GPU-readable)
    kUnpin = 3,     // a registration given back
    kBoundFail = 4, // a launch would have written host rows past `backed`: the write was suppressed
    kRearm = 5,     // `backed` widened after a bound-fail: the epoch bumped so the suppressed graphs recapture
};

inline const char* op_name(int32_t op) {
    switch (op) {
        case kReserve: return "reserve";
        case kPin: return "pin";
        case kUnpin: return "unpin";
        case kBoundFail: return "bound-fail";
        case kRearm: return "rearm";
        default: return "none";
    }
}

struct Event {
    std::atomic<uint64_t> seq{0};   // 0: never written; kWriting: mid-write; i+1: holds event #i, published
    uint64_t t_ns = 0;              // host_clock_ns() at the event
    uint64_t base = 0;              // the host address the registration names
    uint64_t size = 0;              // bytes
    uint64_t dptr = 0;              // the device pointer the kernels use (0 or base: the plain case)
    uint64_t epoch = 0;             // the pool's epoch as of the event
    int32_t dev = -1;
    int32_t pool = -1;              // the elastic pool's index (-1: no pool)
    int32_t op = kNone;
    uint32_t tid = 0;               // a hash of the recording thread's id
    const char* what = "";          // a static string
};

constexpr size_t kCapacity = 512;
inline constexpr uint64_t kWriting = ~0ull;

inline std::atomic<uint64_t>& head() {
    static std::atomic<uint64_t> h{0};
    return h;
}

/// The slots: one static array for the process - recording allocates nothing.
inline Event* slots() {
    static Event s[kCapacity];
    return s;
}

inline uint32_t tid_hash() {
    return (uint32_t) (std::hash<std::thread::id>()(std::this_thread::get_id()) & 0xffffffffu);
}

/// One event (pin/unpin/re-registration/bound failure/reserve - NEVER a token). The publication is the slot's
/// seq, so a reader (the FATAL path, SIGUSR1) can always tell a stable event from a slot being written or one
/// the ring has already wrapped over.
inline void record(int32_t op, int dev, int pool, uint64_t epoch, uint64_t base, uint64_t size, uint64_t dptr,
                   const char* what) {
    const uint64_t i = head().fetch_add(1, std::memory_order_relaxed);
    Event& e = slots()[i % kCapacity];
    e.seq.store(kWriting, std::memory_order_release);
    e.t_ns = host_clock_ns();
    e.base = base;
    e.size = size;
    e.dptr = dptr;
    e.epoch = epoch;
    e.dev = dev;
    e.pool = pool;
    e.op = op;
    e.tid = tid_hash();
    e.what = what != nullptr ? what : "-";
    e.seq.store(i + 1, std::memory_order_release);
}

/// How many events were ever recorded (the ring keeps the last kCapacity).
inline uint64_t count() { return head().load(std::memory_order_relaxed); }

/// One event's line, formatted (pure, unit-testable):
/// "saguaro ring: #<idx> <op> dev <d> pool <p> epoch <e> t=<ns> [<base>, +<size>) [d=[<dptr>,...]] tid <x> <what>"
inline int host_ring_format(char* buf, size_t n, uint64_t idx, const Event& e) {
    if (e.dptr != 0 && e.dptr != e.base)
        return std::snprintf(buf, n,
                             "saguaro ring: #%-6llu %-10s dev %d pool %d epoch %llu t=%llu [%#llx, +%llu) "
                             "d=[%#llx] tid %#x %s\n",
                             (unsigned long long) idx, op_name(e.op), e.dev, e.pool,
                             (unsigned long long) e.epoch, (unsigned long long) e.t_ns,
                             (unsigned long long) e.base, (unsigned long long) e.size,
                             (unsigned long long) e.dptr, e.tid, e.what);
    return std::snprintf(buf, n,
                         "saguaro ring: #%-6llu %-10s dev %d pool %d epoch %llu t=%llu [%#llx, +%llu) "
                         "tid %#x %s\n",
                         (unsigned long long) idx, op_name(e.op), e.dev, e.pool,
                         (unsigned long long) e.epoch, (unsigned long long) e.t_ns,
                         (unsigned long long) e.base, (unsigned long long) e.size, e.tid, e.what);
}

/// A stable read of event `idx` into `out`; false if it was never recorded, is being written, or the ring has
/// already wrapped over it.
inline bool host_ring_event(uint64_t idx, Event* out) {
    const uint64_t h = head().load(std::memory_order_relaxed);
    if (idx >= h) return false;
    Event& e = slots()[idx % kCapacity];
    for (int attempt = 0; attempt < 8; ++attempt) {
        const uint64_t s1 = e.seq.load(std::memory_order_acquire);
        if (s1 != idx + 1) return false;
        if (out != nullptr) {
            out->t_ns = e.t_ns; out->base = e.base; out->size = e.size; out->dptr = e.dptr;
            out->epoch = e.epoch; out->dev = e.dev; out->pool = e.pool; out->op = e.op;
            out->tid = e.tid; out->what = e.what;
        }
        if (e.seq.load(std::memory_order_acquire) == s1) return true;
    }
    return false;
}

/// The last `last_n` events in time order, each line written with a raw write(2) where that is available,
/// fputs on Windows. A slot the ring overwrote mid-read, or that a concurrent writer holds, prints as an
/// explicit gap line rather than being skipped.
///
/// What the SIGUSR1 handler is actually safe here (review #10 nit 10 / #11 nit 10c, stated honestly): NO
/// stdio lock (nothing touches a FILE on POSIX), NO allocation, WHOLE lines - one unbuffered write(2) per
/// formatted line, nothing flushed and nothing torn. It is not async-signal-safe END TO END: the per-line
/// snprintf below is not on the POSIX async-signal-safe list, so a signal landing inside another
/// malloc/snprintf can in principle misbehave the way any libc call in a handler can. write(2) itself is
/// the only guaranteed-safe step, which is why nothing else (no fileno, no fflush) was added around it.
///
/// `out` is deliberately ignored on POSIX: this runs from the SIGUSR1 handler (generate.cpp), where `fileno(out)`
/// would NOT be async-signal-safe and no stdio flush belongs, so every line goes straight to fd 2 (stderr's own
/// descriptor) with a single write(2) - unbuffered, so nothing is left in a FILE to flush and nothing tears a
/// line. The FATAL call site (device_error.hpp) runs in normal context and flushes its own header around this.
inline void dump(FILE* out, int last_n) {
    (void) out;   // fd 2 on POSIX (signal-safe); `out` keeps the call sites honest (Windows uses it via stderr)
    if (last_n < 1) last_n = 1;
    if (last_n > (int) kCapacity) last_n = (int) kCapacity;
    const uint64_t h = head().load(std::memory_order_relaxed);
    const uint64_t first = h > (uint64_t) last_n ? h - (uint64_t) last_n : 0;
    char buf[512];   // P125z2 nit: room for a full formatted line + a long `what` without a mid-line truncate
    for (uint64_t i = first; i < h; ++i) {
        int len = -1;
        Event e;
        if (host_ring_event(i, &e)) len = host_ring_format(buf, sizeof buf, i, e);
        else len = std::snprintf(buf, sizeof buf, "saguaro ring: #%-6llu <event overwritten while reading>\n",
                                 (unsigned long long) i);
        if (len < 0) continue;
        if ((size_t) len >= sizeof buf) len = (int) sizeof buf - 1;
#ifndef _WIN32
        // unbuffered; no fflush (the handler must not touch the FILE lock). Review #12 nit 9: a short write or an
        // EINTR (a small pipe, another signal) resumes the line rather than dropping its tail; any other error
        // ends the dump (the fd is gone - nothing more would get out).
        for (size_t off = 0; off < (size_t) len;) {
            const ssize_t w = ::write(2, buf + off, (size_t) len - off);
            if (w > 0) off += (size_t) w;
            else if (w < 0 && errno == EINTR) continue;
            else return;
        }
#else
        (void) out;
        std::fwrite(buf, 1, (size_t) len, stderr);
#endif
    }
}

}  // namespace strata::core::host_ring
