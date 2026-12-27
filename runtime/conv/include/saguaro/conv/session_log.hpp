// runtime/conv/include/saguaro/conv/session_log.hpp - a conversation's file that grows with it: QFN's session log
// (engines/qfn/src/core/session_log.cpp) for the store's parts.
//
//   header 64 B  magic, chunk size, hash
//   slot A 64 B  \ the two commit pointers, written in turn (seq odd: A, even: B): magic, seq, offset, length and hash of
//   slot B 64 B  / the commit record, the end of the file's data, the bytes the commit names, hash
//   data         chunks and commit records in the order they were written
//
// A commit record: the conversation's tokens and points, then a table of every array (a part's run of cells, a fixed part,
// a checkpoint's) with each chunk's place and hash.  A save writes only chunks the file does not have, then its commit,
// syncs, then points the OTHER slot at it; a reader takes the valid slot with the highest seq.  So a save that stops at
// any byte leaves the last commit and all it names as they were.  Little-endian.  The hashes find damage, nothing more.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace saguaro::conv {

inline constexpr char kLogMagic[8] = {'S', 'G', 'C', 'V', 'L', 'O', 'G', '1'};
inline constexpr uint64_t kLogChunk = 256u << 10;
inline constexpr uint64_t kLogData = 192;   // the first chunk's place

struct LogChunk {
    uint64_t off = 0, hash = 0;
};
struct LogArray {
    uint64_t a = 0, b = 0;   // which one (Store's: kind and part, run or position)
    uint64_t size = 0;
    std::vector<LogChunk> chunks;
};
struct LogCommit {
    uint64_t seq = 0, off = 0, len = 0, hash = 0, end = 0, named = 0;
    std::vector<uint8_t> record;
};

bool log_supported();   // false on Windows: whole files there, as saguaro-qfn's
uint64_t log_hash(const void* p, size_t n);
inline uint64_t log_chunks(uint64_t size) { return (size + kLogChunk - 1) / kLogChunk; }
inline uint64_t log_chunk_len(uint64_t size, uint64_t i) { return size - i * kLogChunk < kLogChunk ? size - i * kLogChunk : kLogChunk; }

// Positioned reads (any thread) and writes.
class LogFile {
public:
    LogFile() = default;
    ~LogFile();
    LogFile(const LogFile&) = delete;
    LogFile& operator=(const LogFile&) = delete;
    bool open(const std::string& path, bool write, bool create = false);
    bool read(void* p, size_t n, uint64_t at) const;
    bool write(const void* p, size_t n, uint64_t at);
    bool cut(uint64_t size);
    bool lock();   // for one writer, until the file closes; false: another engine has it
    bool sync();   // nothing written later reaches the disk before what is written now
    uint64_t size() const;

private:
    int fd_ = -1;
};

bool log_begin(LogFile& f);   // a new file's header, both slots empty
// The newest commit that reads; false with `err`.
// `before`: only a commit older than that seq (0: any).
bool log_open(const LogFile& f, LogCommit& c, std::string& err, uint64_t before = 0);
bool log_commit(LogFile& f, const LogCommit& c);   // the slot of c.seq (the data and the record are synced)

void log_put_table(std::vector<uint8_t>& out, const std::vector<LogArray>& arrays);
// The table at `at` of the record; every chunk within the data before the record.
bool log_get_table(const LogCommit& c, size_t at, std::vector<LogArray>& arrays);

}  // namespace saguaro::conv
