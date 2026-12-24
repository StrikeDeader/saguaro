// runtime/mem/src/part_memory_host.cpp - the host seat of part_memory.hpp: every region host memory.
#include "saguaro/mem/part_memory.hpp"

#include <cstdlib>
#include <cstring>

namespace saguaro::mem {
namespace {

class HostPartMemory final : public PartMemory {
public:
    void* alloc(int, size_t bytes) override { return std::calloc(bytes ? bytes : 1, 1); }
    void release(void* p, int) override { std::free(p); }
    bool copy(void* dst, int, const void* src, int, size_t bytes) override {
        if (bytes) std::memmove(dst, src, bytes);
        return true;
    }
    bool device_backed() const override { return false; }
    void mem_info(int, size_t* f, size_t* t) override { *f = 0, *t = 0; }
    const char* name() const override { return "host"; }
};

}  // namespace

std::unique_ptr<PartMemory> make_host_part_memory() { return std::make_unique<HostPartMemory>(); }

}  // namespace saguaro::mem
