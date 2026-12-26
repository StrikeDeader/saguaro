// runtime/experts/src/file_tier.cpp - see saguaro/experts/file_tier.hpp.
#include "saguaro/experts/file_tier.hpp"

#include "saguaro/experts/direct_read.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>

#if defined(_WIN32)
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace saguaro::experts {

namespace {
#if defined(_WIN32)
intptr_t open_file(const std::string& path, bool direct, std::string& why) {
    const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> w((size_t) (wide > 0 ? wide : 1), L'\0');
    if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, w.data(), wide);
    HANDLE h = CreateFileW(w.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           direct ? FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED : FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) return (intptr_t) h;
    why = "error " + std::to_string((unsigned long long) GetLastError());
    return -1;
}
void close_file(intptr_t h) { CloseHandle((HANDLE) h); }
bool file_size(intptr_t h, uint64_t& n) {
    LARGE_INTEGER s;
    if (!GetFileSizeEx((HANDLE) h, &s)) return false;
    n = (uint64_t) s.QuadPart;
    return true;
}
bool read_at(intptr_t h, uint8_t* dst, uint64_t n, uint64_t off, std::string& why) {
    while (n > 0) {
        OVERLAPPED o{};
        o.Offset = (DWORD) off;
        o.OffsetHigh = (DWORD) (off >> 32);
        DWORD got = 0;
        if (!ReadFile((HANDLE) h, dst, (DWORD) std::min<uint64_t>(n, 1u << 30), &got, &o) || got == 0) {
            why = "error " + std::to_string((unsigned long long) GetLastError());
            return false;
        }
        dst += got; off += got; n -= got;
    }
    return true;
}
#else
intptr_t open_file(const std::string& path, bool direct, std::string& why) {
    int flags = O_RDONLY | O_CLOEXEC;
#if defined(__linux__)
    if (direct) flags |= O_DIRECT;
#else
    if (direct) { why = "Linux and Windows only"; return -1; }
#endif
    const int fd = ::open(path.c_str(), flags);
    if (fd < 0) why = std::strerror(errno);
    return fd;
}
void close_file(intptr_t h) { ::close((int) h); }
bool file_size(intptr_t h, uint64_t& n) {
    struct stat st;
    if (::fstat((int) h, &st) != 0) return false;
    n = (uint64_t) st.st_size;
    return true;
}
bool read_at(intptr_t h, uint8_t* dst, uint64_t n, uint64_t off, std::string& why) {   // QFN's pread_full
    [[maybe_unused]] const uint64_t off0 = off, n0 = n;
    while (n > 0) {
        const ssize_t r = ::pread((int) h, dst, (size_t) n, (off_t) off);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            why = r == 0 ? "the file ends too early" : std::strerror(errno);
            return false;
        }
        dst += r; off += (uint64_t) r; n -= (uint64_t) r;
    }
#if defined(__linux__)
    // the cache here is the tier's RAM: a second copy in the page cache would be memory nobody planned
    (void) posix_fadvise((int) h, (off_t) off0, (off_t) n0, POSIX_FADV_DONTNEED);
#endif
    return true;
}
#endif
}  // namespace

bool FileTier::open(const FileOptions& o, std::string& err) {
    close();
    o_ = o;
    note_.clear();
    std::vector<uint64_t> sizes;
    std::string why;
    for (const std::string& f : layout_.files) {
        const intptr_t h = open_file(f, false, why);
        uint64_t n = 0;
        if (h < 0) { err = "cannot open " + f + ": " + why; close(); return false; }
        fd_.push_back(h);
        if (!file_size(h, n)) { err = "cannot size " + f; close(); return false; }
        sizes.push_back(n);
    }
    if (!layout_.check(sizes, err)) { close(); return false; }
    if (o.direct)
        for (const std::string& f : layout_.files) {
            const intptr_t h = open_file(f, true, why);
            if (h < 0) {
                note_ = "cannot open " + f + " past the page cache (" + why + "), read through it";
                for (intptr_t d : direct_) close_file(d);
                direct_.clear();
                break;
            }
            direct_.push_back(h);
        }
    slot_bytes_ = (layout_.max_blob() + kPage - 1) / kPage * kPage;
    const uint64_t n = std::min<uint64_t>(o.cache_bytes / slot_bytes_, (uint64_t) (layout_.n_layers() * layout_.n_expert));
    if (n == 0) { err = "the drive's expert cache is smaller than one expert (" + std::to_string(slot_bytes_) + " bytes)"; close(); return false; }
    base_ = mem_.map(n * slot_bytes_, o.node, mem::Owner::pinned_staging);
    if (base_ == nullptr) { err = "no RAM for the drive's expert cache (" + std::to_string(n * slot_bytes_) + " bytes)"; close(); return false; }
    pinned_ = o.pin && mem_.pin(base_, n * slot_bytes_);
    if (o.pin && !pinned_) note_ += (note_.empty() ? "" : "; ") + std::string("the driver refused to pin the drive's expert cache");
    slot_.assign((size_t) n, Slot{});
    st_ = SourceStats{};
    for (int t = 0; t < std::max(1, o.threads); ++t) threads_.emplace_back([this] { work(); });
    return true;
}

void FileTier::stop() {
    { std::lock_guard<std::mutex> lk(mu_); stop_ = true; }
    landed_.notify_all();
    free_.notify_all();
    queued_.notify_all();
}

bool FileTier::stopped() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stop_;
}

void FileTier::close() {
    stop();
    for (std::thread& t : threads_) t.join();   // a read under way ends first: it writes into the cache
    threads_.clear();
    if (base_ != nullptr) mem_.unmap(base_);
    base_ = nullptr;
    pinned_ = false;
    for (intptr_t h : fd_) close_file(h);
    for (intptr_t h : direct_) close_file(h);
    fd_.clear();
    direct_.clear();
    slot_.clear();
    of_.clear();
    demand_.clear();
    ahead_.clear();
    stop_ = false;
}

bool FileTier::read_plain(int64_t layer, int64_t expert, uint8_t* dst, std::string& err) const {
    const std::vector<ExpertPart>& ps = layout_.layers[(size_t) layer];
    for (size_t i = 0; i < ps.size(); ++i) {
        const uint64_t off = ps[i].offset + (uint64_t) expert * ps[i].stride;
        std::string why;
        if (!read_at(fd_[(size_t) ps[i].file], dst + layout_.part_at(layer, i), ps[i].bytes, off, why)) {
            err = "cannot read expert " + std::to_string(expert) + " of layer " + std::to_string(layer) + " (" +
                  std::to_string(ps[i].bytes) + " bytes at " + std::to_string(off) + " of " +
                  layout_.files[(size_t) ps[i].file] + "): " + why;
            return false;
        }
    }
    return true;
}

bool FileTier::read(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n, std::string& err) {
    if (stopped()) { err = "stopped"; return false; }
    bool ok = false;
    if (!direct_.empty()) {
        thread_local std::vector<DirectRange> r;
        r.clear();
        for (size_t k = 0; k < n; ++k) {
            const std::vector<ExpertPart>& ps = layout_.layers[(size_t) layers[k]];
            for (size_t i = 0; i < ps.size(); ++i)
                r.push_back({ps[i].file, direct_[(size_t) ps[i].file], ps[i].offset + (uint64_t) experts[k] * ps[i].stride,
                             ps[i].bytes, dst[k] + layout_.part_at(layers[k], i)});
        }
        ok = read_ranges(r.data(), r.size());
    }
    // no direct reads, or one failed: each expert on its own, so that the one that cannot be read is named
    for (size_t k = 0; !ok && k < n; ++k)
        if (!read_plain(layers[k], experts[k], dst[k], err)) {
            std::lock_guard<std::mutex> lk(mu_);
            ++st_.failed;
            return false;
        }
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t k = 0; k < n; ++k) st_.read_bytes += layout_.blob_bytes(layers[k]);
    st_.reads += n;
    return true;
}

// The slot that holds or gets `key`; -1: every slot is in use.  The one not used for longest goes (QFN claim_stage).
int32_t FileTier::claim(int64_t key, bool ahead, bool& fill) {
    fill = false;
    const auto it = of_.find(key);
    if (it != of_.end()) {
        Slot& s = slot_[(size_t) it->second];
        if (s.state != State::failed || s.users > 0) return it->second;
        of_.erase(it);   // nobody waits for the failed read any more: read it again
        s.key = -1;
        s.used = 0;
    }
    int32_t v = -1;
    size_t guesses = 0;
    for (size_t i = 0; i < slot_.size(); ++i) {
        const Slot& s = slot_[i];
        guesses += s.ahead;
        if (s.users > 0 || s.state == State::reading) continue;
        if (v < 0 || s.used < slot_[(size_t) v].used) v = (int32_t) i;
    }
    if (v < 0 || (ahead && guesses >= std::max<size_t>(1, slot_.size() / 4))) return -1;   // guesses never fill the cache
    Slot& s = slot_[(size_t) v];
    if (s.key >= 0) of_.erase(s.key);
    s.key = key;
    s.state = State::reading;
    s.started = false;
    s.ahead = ahead;
    s.used = ++tick_;
    s.err.clear();
    of_[key] = v;
    fill = true;
    return v;
}

int32_t FileTier::use(int64_t layer, int64_t expert, std::string& err) {
    const int64_t key = layer * layout_.n_expert + expert;
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(o_.wait_ms);
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        if (stop_) { err = "stopped"; return -1; }
        bool fill = false;
        const int32_t v = claim(key, false, fill);
        if (v >= 0) {
            Slot& s = slot_[(size_t) v];
            ++s.users;
            s.used = ++tick_;
            if (s.ahead) { s.ahead = false; ++st_.ahead_used; }
            if (!fill && s.state == State::ready) ++st_.cache_hits;
            if (s.state == State::reading && !s.started) {   // new, or a guess still in its queue: now it is urgent
                demand_.push_back(v);
                queued_.notify_one();
            }
            return v;
        }
        if (free_.wait_until(lk, until) == std::cv_status::timeout) {
            err = "every slot of the drive's expert cache (" + std::to_string(slot_.size()) + ") stayed in use";
            return -1;
        }
    }
}

void FileTier::unuse(int32_t slot) {
    bool idle = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot < 0 || (size_t) slot >= slot_.size()) return;
        Slot& s = slot_[(size_t) slot];
        idle = s.users > 0 && --s.users == 0;
    }
    if (idle) free_.notify_all();
}

void FileTier::ahead(int64_t layer, int64_t expert) {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_ || slot_.empty()) return;
    bool fill = false;
    const int32_t v = claim(layer * layout_.n_expert + expert, true, fill);
    if (v < 0 || !fill) return;
    ++st_.ahead;
    ahead_.push_back(v);
    queued_.notify_one();
}

FileTier::State FileTier::state(int32_t slot) const {
    std::lock_guard<std::mutex> lk(mu_);
    return slot_[(size_t) slot].state;
}

std::string FileTier::why(int32_t slot) const {
    std::lock_guard<std::mutex> lk(mu_);
    return slot_[(size_t) slot].err;
}

bool FileTier::wait_any(const std::vector<int32_t>& slots) const {
    std::unique_lock<std::mutex> lk(mu_);
    landed_.wait(lk, [&] {
        if (stop_) return true;
        for (int32_t s : slots)
            if (s >= 0 && slot_[(size_t) s].state != State::reading) return true;
        return false;
    });
    return !stop_;
}

void FileTier::work() {
    constexpr size_t kBatch = 16;   // QFN's: a thread's reads go to the drive as one queue
    std::vector<int32_t> mine, l, e;
    std::vector<uint8_t*> dst;
    for (;;) {
        mine.clear(), l.clear(), e.clear(), dst.clear();
        {
            std::unique_lock<std::mutex> lk(mu_);
            queued_.wait(lk, [&] { return stop_ || !demand_.empty() || !ahead_.empty(); });
            if (stop_) return;
            std::deque<int32_t>& q = demand_.empty() ? ahead_ : demand_;   // a guess never goes before a request
            // the queue is shared out, so that one thread does not take what four could read beside each other
            const size_t share = std::max<size_t>(1, q.size() / threads_n());
            while (!q.empty() && mine.size() < std::min(kBatch, share)) {
                const int32_t v = q.front();
                q.pop_front();
                Slot& s = slot_[(size_t) v];
                if (s.state != State::reading || s.started) continue;   // read already, from the other queue
                s.started = true;
                mine.push_back(v);
                l.push_back((int32_t) (s.key / layout_.n_expert));
                e.push_back((int32_t) (s.key % layout_.n_expert));
                dst.push_back(base_ + (uint64_t) v * slot_bytes_);
            }
        }
        if (mine.empty()) continue;
        std::vector<std::string> err(mine.size());
        std::vector<char> ok(mine.size(), 1);
        std::string why;
        if (!read(l.data(), e.data(), dst.data(), mine.size(), why))   // one of them failed: which?
            for (size_t i = 0; i < mine.size(); ++i) ok[i] = read(&l[i], &e[i], &dst[i], 1, err[i]);
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (size_t i = 0; i < mine.size(); ++i) {
                Slot& s = slot_[(size_t) mine[i]];
                s.state = ok[i] ? State::ready : State::failed;
                s.err = err[i];
                if (!ok[i]) s.ahead = false;
            }
        }
        landed_.notify_all();
        free_.notify_all();
    }
}

void FileTier::add_stats(SourceStats& s) const {
    std::lock_guard<std::mutex> lk(mu_);
    s.cache_hits += st_.cache_hits;
    s.reads += st_.reads;
    s.read_bytes += st_.read_bytes;
    s.ahead += st_.ahead;
    s.ahead_used += st_.ahead_used;
    s.failed += st_.failed;
}

}  // namespace saguaro::experts
