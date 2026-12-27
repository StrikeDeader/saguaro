#pragma once
// A decode window's graph spins on the GPU until the serving loop answers its doorbells.  A whole-device wait
// (cudaDeviceSynchronize, a free, an unregister) made by another thread meanwhile waits for that window; when the
// loop then needs anything that thread holds (the capture lock, a host pool's gate, the driver's own lock) neither
// moves again and the engine ends 60 s later.  So: the serving thread launches windows through window_begin /
// window_end, every other thread waits for its own work (conversation_detail::narrow_sync) or, where it must have
// the whole device, inside a QuietDevice: no window is in flight there and none starts until it is gone.
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::core {

constexpr int kGuardDevices = 16;
constexpr int64_t kQuietOne = (int64_t) 1 << 32;   // (state: the windows in flight below bit 32, the quiet holds above)

inline std::atomic<int64_t>& window_state(int dev) {
    static std::atomic<int64_t> s[kGuardDevices];
    return s[(unsigned) dev % kGuardDevices];
}
inline int64_t windows_in_flight(int dev) {
    return window_state(dev).load(std::memory_order_seq_cst) & (kQuietOne - 1);
}

/// QuietDevices that wait for a gap on this card, or stand.
inline std::atomic<int>& quiet_wanted(int dev) {
    static std::atomic<int> n[kGuardDevices];
    return n[(unsigned) dev % kGuardDevices];
}

/// The serving thread says so once, before its first window; until then nothing is held back.
inline std::atomic<const void*>& window_server() {
    static std::atomic<const void*> t{nullptr};
    return t;
}
inline const void* this_thread_tag() {
    thread_local char tag;
    return &tag;
}
inline void set_window_server() { window_server().store(this_thread_tag(), std::memory_order_release); }
inline bool off_window_server() {
    const void* p = window_server().load(std::memory_order_acquire);
    return p != nullptr && p != this_thread_tag();
}

inline int& quiet_depth(int dev) {
    thread_local int d[kGuardDevices] = {};
    return d[(unsigned) dev % kGuardDevices];
}

/// Before a window's launch.  Waits while a QuietDevice stands, which is never with a window in flight here, and lets
/// one that waits have its turn first: windows back to back would leave it no gap.
inline void window_begin(int dev) {
    std::atomic<int64_t>& s = window_state(dev);
    int64_t v = s.load(std::memory_order_seq_cst);
    bool turn = false;
    for (;;) {
        const bool held = v >= kQuietOne;
        turn = turn || held;
        if (quiet_depth(dev) == 0 && (held || (v == 0 && !turn && quiet_wanted(dev).load(std::memory_order_seq_cst) > 0))) {
            std::this_thread::yield();
            v = s.load(std::memory_order_seq_cst);
            continue;
        }
        if (s.compare_exchange_weak(v, v + 1, std::memory_order_seq_cst)) return;
    }
}
inline void window_end(int dev) { window_state(dev).fetch_sub(1, std::memory_order_seq_cst); }

/// The model host's rule (off: saguaro-qfn's own way): nothing that waits for the card under the driver's lock is called
/// beside a window.  Such a call from another thread, or from the serving one with a window up, held the lock the next
/// launch needs, and that launch was what the window waited for.
inline std::atomic<bool>& device_gate() {
    static std::atomic<bool> on{false};
    return on;
}
/// The same rule for one thread's scope, in either engine (the drafter's graphs, dropped on a prompt read's thread).
inline int& gate_here() {
    thread_local int depth = 0;
    return depth;
}
struct GateHere {
    GateHere() { ++gate_here(); }
    ~GateHere() { --gate_here(); }
    GateHere(const GateHere&) = delete;
    GateHere& operator=(const GateHere&) = delete;
};
inline bool gate_on() { return device_gate().load(std::memory_order_acquire) || gate_here() > 0; }
/// The blocking call under way, for the watchdog (the newest one: threads share the place).
inline std::atomic<const char*>& blocking_call() {
    static std::atomic<const char*> at{nullptr};
    return at;
}
struct BlockingCall {
    explicit BlockingCall(const char* what) : was_(blocking_call().exchange(what)) {}
    ~BlockingCall() { blocking_call().store(was_); }
    const char* was_;
};
inline std::atomic<int>& reads_up() {
    static std::atomic<int> n{0};
    return n;
}
struct ReadMark {
    ReadMark() { ++reads_up(); }
    ~ReadMark() { --reads_up(); }
};
inline bool beside_windows(int dev) {
    return gate_on() && quiet_depth(dev) == 0 && (off_window_server() || windows_in_flight(dev) > 0);
}

/// Graphs and memory let go beside a window: given back by the serving thread, before the next window of a card that has
/// none up, once no read is under way either (or `kKeptMost` wait).
struct Kept {
    int (*back)(void*) = nullptr;
    void* p = nullptr;
};
constexpr size_t kKeptMost = 512;
struct KeptList {
    std::mutex mu;
    std::vector<Kept> v;
    std::atomic<size_t> n{0};
};
inline KeptList& kept_list(int dev) {
    static KeptList* l = new KeptList[kGuardDevices];   // (never destroyed: a card's last graphs go with the process)
    return l[(unsigned) dev % kGuardDevices];
}
inline void keep_for_later(int dev, int (*back)(void*), void* p) {
    KeptList& l = kept_list(dev);
    std::lock_guard<std::mutex> lk(l.mu);
    l.v.push_back({back, p});
    l.n.store(l.v.size());
}
inline void give_back_kept(int dev) {
    KeptList& l = kept_list(dev);
    const size_t n = l.n.load();
    if (n == 0 || off_window_server() || windows_in_flight(dev) > 0 || (reads_up().load() > 0 && n < kKeptMost)) return;
    std::vector<Kept> v;
    {
        std::lock_guard<std::mutex> lk(l.mu);
        v.swap(l.v);
        l.n.store(0);
    }
    const BlockingCall at("giving back kept graphs and memory");
    for (const Kept& k : v) (void) k.back(k.p);
}

/// One verifier's windows in the count: begun at most once, ended at most once.
class WindowMark {
public:
    void begin(int dev) { if (!on_.exchange(true)) { dev_ = dev; give_back_kept(dev); window_begin(dev); } }
    void end() { if (on_.exchange(false)) window_end(dev_); }
    ~WindowMark() { end(); }
private:
    std::atomic<bool> on_{false};
    int dev_ = 0;
};

/// The whole device for another thread: the next window waits until this one had its turn.  Take it before any lock the
/// serving thread can want, and go on only when ok(): while the serving thread waits for this one, say, there is no gap
/// and a whole-device wait could never end.  Free on the serving thread and before serving starts.
class QuietDevice {
public:
    explicit QuietDevice(int dev, std::chrono::milliseconds limit = std::chrono::seconds(5)) : dev_(dev) {
        if (!off_window_server()) return;
        if (quiet_depth(dev) > 0) { on_ = true; ++quiet_depth(dev); return; }
        quiet_wanted(dev).fetch_add(1, std::memory_order_seq_cst);
        std::atomic<int64_t>& s = window_state(dev);
        const auto t0 = std::chrono::steady_clock::now();
        int64_t v = s.load(std::memory_order_seq_cst);
        while ((v & (kQuietOne - 1)) != 0 || !s.compare_exchange_weak(v, v + kQuietOne, std::memory_order_seq_cst)) {
            if ((v & (kQuietOne - 1)) != 0 && std::chrono::steady_clock::now() - t0 > limit) {
                std::fprintf(stderr, "saguaro: CUDA%d had no moment between two windows for %.1f s: a whole-device wait "
                                     "beside them is refused\n", dev, (double) limit.count() / 1000.0);
                quiet_wanted(dev).fetch_sub(1, std::memory_order_seq_cst);
                ok_ = false;
                return;
            }
            std::this_thread::yield();
            v = s.load(std::memory_order_seq_cst);
        }
        on_ = true;
        ++quiet_depth(dev);
    }
    ~QuietDevice() {
        if (!on_ || --quiet_depth(dev_) > 0) return;
        window_state(dev_).fetch_sub(kQuietOne, std::memory_order_seq_cst);
        quiet_wanted(dev_).fetch_sub(1, std::memory_order_seq_cst);
    }
    bool ok() const { return ok_; }
    QuietDevice(const QuietDevice&) = delete;
    QuietDevice& operator=(const QuietDevice&) = delete;
private:
    int dev_;
    bool on_ = false, ok_ = true;
};

/// SAGUARO_WAIT_GUARD: 1 ends the process at a wait that breaks the rule, 0 says nothing; unset: a debug build ends,
/// a release build names each place once.
inline int wait_guard_mode() {
    static const int m = [] {
        const char* v = std::getenv("SAGUARO_WAIT_GUARD");
        if (v != nullptr && v[0] != '\0') return v[0] == '0' ? 0 : 2;
#if defined(NDEBUG)
        return 1;
#else
        return 2;
#endif
    }();
    return m;
}
inline bool wait_breaks_rule(int dev) {
    return off_window_server() && quiet_depth(dev) == 0 && windows_in_flight(dev) > 0;
}
inline void guard_device_wait(const char* what, const char* file, int line, std::atomic<bool>& said) {
    if (!off_window_server() || wait_guard_mode() == 0) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    if (!wait_breaks_rule(dev)) return;
    const bool stop = wait_guard_mode() == 2;
    if (said.exchange(true) && !stop) return;
    std::fprintf(stderr, "saguaro WAIT GUARD: %s at %s:%d on another thread than the serving one, with a window in flight "
                         "on CUDA%d\n", what, file, line, dev);
    std::fflush(stderr);
    if (stop) std::abort();
}

}  // namespace strata::core

#define SAGUARO_GUARD_WAIT(what)                                                         \
    do {                                                                                 \
        static std::atomic<bool> said_{false};                                           \
        strata::core::guard_device_wait(what, __FILE__, __LINE__, said_);                \
    } while (0)
