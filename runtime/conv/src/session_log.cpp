// runtime/conv/src/session_log.cpp - the growing file's bytes (session_log.hpp has the layout).
#include "saguaro/conv/session_log.hpp"

#include <algorithm>
#include <cstring>

#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace saguaro::conv {

namespace {
constexpr uint64_t kSlotMagic = 0x31544F4C53564353ull;
constexpr uint64_t kMaxRecord = 1ull << 30;

uint64_t get(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}
void put(uint8_t* p, uint64_t v) { std::memcpy(p, &v, 8); }

// (QFN's session_hash64: xxHash64's rounds)
constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full, P3 = 0x165667B19E3779F9ull,
                   P4 = 0x85EBCA77C2B2AE63ull, P5 = 0x27D4EB2F165667C5ull;
uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
uint64_t round1(uint64_t acc, uint64_t v) { return rotl(acc + v * P2, 31) * P1; }
}  // namespace

uint64_t log_hash(const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t l0 = P1 + P2, l1 = P2, l2 = 0, l3 = 0 - P1;
    const size_t all = n;
    for (; n >= 32; p += 32, n -= 32) l0 = round1(l0, get(p)), l1 = round1(l1, get(p + 8)), l2 = round1(l2, get(p + 16)), l3 = round1(l3, get(p + 24));
    uint64_t h = rotl(l0, 1) + rotl(l1, 7) + rotl(l2, 12) + rotl(l3, 18);
    for (const uint64_t l : {l0, l1, l2, l3}) h ^= round1(0, l), h = h * P1 + P4;
    h += all;
    for (; n >= 8; p += 8, n -= 8) h ^= round1(0, get(p)), h = rotl(h, 27) * P1 + P4;
    for (; n; ++p, --n) h ^= *p * P5, h = rotl(h, 11) * P1;
    h ^= h >> 33, h *= P2, h ^= h >> 29, h *= P3, h ^= h >> 32;
    return h;
}

#ifdef _WIN32
bool log_supported() { return false; }
LogFile::~LogFile() = default;
bool LogFile::open(const std::string&, bool, bool) { return false; }
bool LogFile::read(void*, size_t, uint64_t) const { return false; }
bool LogFile::write(const void*, size_t, uint64_t) { return false; }
bool LogFile::cut(uint64_t) { return false; }
bool LogFile::lock() { return false; }
bool LogFile::sync() { return false; }
uint64_t LogFile::size() const { return 0; }
#else
bool log_supported() { return true; }
LogFile::~LogFile() {
    if (fd_ >= 0) ::close(fd_);
}
bool LogFile::open(const std::string& path, bool write, bool create) {
    fd_ = ::open(path.c_str(), (write ? O_RDWR : O_RDONLY) | (create ? O_CREAT | O_TRUNC : 0) | O_CLOEXEC, 0600);
    return fd_ >= 0;
}
bool LogFile::read(void* p, size_t n, uint64_t at) const {
    for (auto* b = static_cast<uint8_t*>(p); n;) {
        const ssize_t k = ::pread(fd_, b, n, (off_t) at);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return false;
        b += k, at += (uint64_t) k, n -= (size_t) k;
    }
    return true;
}
bool LogFile::write(const void* p, size_t n, uint64_t at) {
    for (auto* b = static_cast<const uint8_t*>(p); n;) {
        const ssize_t k = ::pwrite(fd_, b, n, (off_t) at);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return false;
        b += k, at += (uint64_t) k, n -= (size_t) k;
    }
    return true;
}
bool LogFile::cut(uint64_t size) { return ::ftruncate(fd_, (off_t) size) == 0; }
bool LogFile::lock() { return ::flock(fd_, LOCK_EX | LOCK_NB) == 0 || errno != EWOULDBLOCK; }   // (a disk without locks: as before)
bool LogFile::sync() {
#ifdef __APPLE__
    // (fsync alone leaves the order to the drive: a commit pointer could land before the data it names)
    return ::fcntl(fd_, F_BARRIERFSYNC) == 0 || ::fsync(fd_) == 0;
#else
    return ::fdatasync(fd_) == 0;
#endif
}
uint64_t LogFile::size() const {
    struct stat st {};
    return fd_ >= 0 && ::fstat(fd_, &st) == 0 ? (uint64_t) st.st_size : 0;
}
#endif

bool log_begin(LogFile& f) {
    uint8_t h[kLogData] = {};
    std::memcpy(h, kLogMagic, 8);
    put(h + 8, kLogChunk);
    put(h + 56, log_hash(h, 56));
    return f.write(h, sizeof h, 0);
}

bool log_open(const LogFile& f, LogCommit& c, std::string& err, uint64_t before) {
    uint8_t h[kLogData];
    const uint64_t size = f.size();
    if (size < kLogData || !f.read(h, sizeof h, 0) || std::memcmp(h, kLogMagic, 8) != 0 || get(h + 56) != log_hash(h, 56) ||
        get(h + 8) != kLogChunk) {
        err = "is not a saved conversation of this version";
        return false;
    }
    LogCommit s[2];
    int n = 0;
    for (int k = 0; k < 2; ++k) {
        const uint8_t* b = h + 64 + 64 * k;
        if (get(b) != kSlotMagic || get(b + 56) != log_hash(b, 56)) continue;
        LogCommit x{get(b + 8), get(b + 16), get(b + 24), get(b + 32), get(b + 40), get(b + 48), {}};
        if (x.off < kLogData || !x.len || x.len > kMaxRecord || x.off > size || x.len > size - x.off || x.end != x.off + x.len || (before && x.seq >= before))
            continue;
        s[n++] = std::move(x);
    }
    if (n == 2 && s[0].seq < s[1].seq) std::swap(s[0], s[1]);
    for (int k = 0; k < n; ++k) {
        s[k].record.resize((size_t) s[k].len);
        if (!f.read(s[k].record.data(), s[k].record.size(), s[k].off) || log_hash(s[k].record.data(), s[k].record.size()) != s[k].hash) continue;
        c = std::move(s[k]);
        return true;
    }
    err = "has no save that reads";
    return false;
}

bool log_commit(LogFile& f, const LogCommit& c) {
    uint8_t b[64] = {};
    put(b, kSlotMagic), put(b + 8, c.seq), put(b + 16, c.off), put(b + 24, c.len);
    put(b + 32, c.hash), put(b + 40, c.end), put(b + 48, c.named);
    put(b + 56, log_hash(b, 56));
    return f.write(b, sizeof b, c.seq & 1 ? 64 : 128);
}

void log_put_table(std::vector<uint8_t>& out, const std::vector<LogArray>& arrays) {
    auto u64 = [&](uint64_t v) { out.insert(out.end(), reinterpret_cast<const uint8_t*>(&v), reinterpret_cast<const uint8_t*>(&v) + 8); };
    u64(arrays.size());
    for (const LogArray& a : arrays) {
        u64(a.a), u64(a.b), u64(a.size);
        for (const LogChunk& c : a.chunks) u64(c.off), u64(c.hash);
    }
}

bool log_get_table(const LogCommit& c, size_t at, std::vector<LogArray>& arrays) {
    const std::vector<uint8_t>& r = c.record;
    auto left = [&] { return r.size() - at; };
    auto u64 = [&] { return at += 8, get(r.data() + at - 8); };
    if (at > r.size() || left() < 8) return false;
    const uint64_t n = u64();
    if (n > left() / 24) return false;
    arrays.assign((size_t) n, {});
    for (LogArray& a : arrays) {
        if (left() < 24) return false;
        a.a = u64(), a.b = u64(), a.size = u64();
        if (a.size > (1ull << 50) || log_chunks(a.size) > left() / 16) return false;
        a.chunks.resize((size_t) log_chunks(a.size));
        for (size_t i = 0; i < a.chunks.size(); ++i) {
            LogChunk& k = a.chunks[i];
            k.off = u64(), k.hash = u64();
            if (k.off < kLogData || k.off > c.off || log_chunk_len(a.size, i) > c.off - k.off) return false;
        }
    }
    return left() == 0;
}

}  // namespace saguaro::conv
