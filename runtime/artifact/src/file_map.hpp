// runtime/artifact/src/file_map.hpp - the read-only whole-file mapping the adapters map with (Source::map).
//
// The pattern is the one the reader GgufSource wraps already uses (engines/qfn's gguf_reader.hpp's GgufFile:
// mmap on POSIX, CreateFileMapping + MapViewOfFile on Windows), so an adapter's map() hands out bytes of the
// same kind the engine's own mapped reads see.  Internal to the artifact library: not part of the interface.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace saguaro::artifact {

class FileMap {
public:
    FileMap() = default;
    FileMap(const FileMap&) = delete;
    FileMap& operator=(const FileMap&) = delete;
    ~FileMap() { close(); }

    bool open(const std::filesystem::path& path, std::string& err) {
        close();
#ifdef _WIN32
        HANDLE h = CreateFileA(path.string().c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            err = "cannot open " + path.string();
            return false;
        }
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(h, &li)) {
            err = "cannot size " + path.string();
            CloseHandle(h);
            return false;
        }
        size_ = (uint64_t) li.QuadPart;
        HANDLE m = CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (m == nullptr) {
            err = "CreateFileMapping failed for " + path.string();
            CloseHandle(h);
            return false;
        }
        LPVOID v = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        if (v == nullptr) {
            err = "MapViewOfFile failed for " + path.string();
            CloseHandle(m);
            CloseHandle(h);
            return false;
        }
        base_ = (const uint8_t*) v;
        file_ = h;
        map_ = m;
        mapped_ = true;
#else
        const int fd = ::open(path.string().c_str(), O_RDONLY);
        if (fd < 0) {
            err = "cannot open " + path.string();
            return false;
        }
        struct stat st {};
        if (fstat(fd, &st) != 0) {
            err = "fstat failed for " + path.string();
            ::close(fd);
            return false;
        }
        size_ = (uint64_t) st.st_size;
        if (size_ == 0) {
            err = path.string() + " is empty, nothing to map";
            ::close(fd);
            return false;
        }
        void* p = mmap(nullptr, (size_t) size_, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            err = "mmap failed for " + path.string();
            ::close(fd);
            return false;
        }
        base_ = (const uint8_t*) p;
        fd_ = fd;
        mapped_ = true;
#endif
        return true;
    }

    const uint8_t* base() const { return base_; }
    uint64_t size() const { return size_; }

private:
    void close() {
#ifdef _WIN32
        if (mapped_) {
            UnmapViewOfFile((LPVOID) base_);
            CloseHandle((HANDLE) map_);
            CloseHandle((HANDLE) file_);
            mapped_ = false;
        }
#else
        if (mapped_) {
            munmap((void*) base_, (size_t) size_);
            ::close(fd_);
            fd_ = -1;
            mapped_ = false;
        }
#endif
        base_ = nullptr;
        size_ = 0;
    }

    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0;
    bool mapped_ = false;
#ifdef _WIN32
    void* file_ = nullptr;
    void* map_ = nullptr;
#else
    int fd_ = -1;
#endif
};

}  // namespace saguaro::artifact