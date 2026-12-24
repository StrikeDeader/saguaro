// src/program/slot_binding_test.cpp - the K/V binding's verdict and its one override (PLAN-p3-conv-owned-kv
// item 2; ref/SPEC-saguaro.md PERF-7, CFG-3, CFG-4; ref/ARCH-saguaro.md 5.5).  Pure host logic and a fake
// range - no GPU, no CUDA, no engine (the conv_chunks_test pattern).  The blocks:
//   1. the verdict table: remap only on CUDA-on-Linux (the probe's verdict, PERF-7); Windows (WDDM), Metal
//      (Q11) and the pending HIP rows are copy, each with its reason;
//   2. the `binding` registration: register_binding() puts name+values+expiry 1.5 into the registry, and the
//      registry's gates apply to it (expired at 1.5, replaced re-registration);
//   3. the choice: an active override wins (CFG-4), else the table - binding=copy moves CUDA-on-Linux to
//      copy, binding=remap moves a copy row to remap;
//   4. the start lines: one line naming the choice, the row it stands on, and the override when it moved it;
//   5. the adapter: VmmWindow forwards map_range's lo/hi and the take()'s handles, unmap's index and the
//      handle back, and n_chunks to the range's chunks() - the shape conv_chunks.hpp names.
#include "slot_binding.hpp"

#include "vmm_window.hpp"

#include "conv_chunks.hpp"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <type_traits>
#include <vector>

using namespace strata::program;
using namespace strata::program::slot_binding;
using strata::core::VmmChunk;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

bool contains(const std::string& s, const std::string& needle) { return s.find(needle) != std::string::npos; }

bool contains(const std::vector<std::string>& v, const std::string& needle) {
    for (const std::string& s : v)
        if (s.find(needle) != std::string::npos) return true;
    return false;
}

// The fake range the adapter is tested against: it records what arrived (the VmmRange it stands in for only
// declares - its methods live in the engine's vmm.cpp, past a CPU test's reach).
class FakeRange {
public:
    explicit FakeRange(int64_t n) : n_(n) {}
    template <class Take>
    bool map_range(int64_t lo, int64_t hi, Take take) {
        lo_ = lo;
        hi_ = hi;
        got_.clear();
        for (int64_t i = lo; i < hi; ++i) got_.push_back(take());
        return true;
    }
    VmmChunk unmap(int64_t i) {
        unmapped_.push_back(i);
        return (VmmChunk) (0x100 + i);
    }
    int64_t chunks() const { return n_; }
    int64_t lo_ = -1, hi_ = -1, n_;
    std::vector<VmmChunk> got_;
    std::vector<int64_t> unmapped_;
};

}  // namespace

int main() {
    // 1. THE VERDICT TABLE (PERF-7): remap only where the probe's verdict says so.
    {
        check(verdict(Backend::kCuda, Os::kLinux) == Mode::kRemap, "CUDA on Linux: remap (the probe's verdict)");
        check(verdict(Backend::kCuda, Os::kWindows) == Mode::kCopy, "CUDA on Windows: copy (WDDM, PERF-7)");
        check(verdict(Backend::kCuda, Os::kOther) == Mode::kCopy, "CUDA off Linux: copy (no measured verdict)");
        check(verdict(Backend::kHip, Os::kLinux) == Mode::kCopy, "HIP on Linux: copy (verdict pending)");
        check(verdict(Backend::kHip, Os::kWindows) == Mode::kCopy, "HIP on Windows: copy (PERF-7)");
        check(verdict(Backend::kMetal, Os::kLinux) == Mode::kCopy, "Metal: copy (Q11)");
        check(verdict(Backend::kMetal, Os::kWindows) == Mode::kCopy, "Metal: copy (Q11)");
        check(contains(verdict_why(Backend::kCuda, Os::kLinux), "PERF-7"), "the remap row carries its reason");
        check(contains(verdict_why(Backend::kCuda, Os::kWindows), "WDDM"), "the Windows row says WDDM");
        check(contains(verdict_why(Backend::kMetal, Os::kLinux), "Metal"), "the Metal row names Metal");
        check(std::string(mode_name(Mode::kRemap)) == "remap" && std::string(mode_name(Mode::kCopy)) == "copy",
              "the mode names");
        check(std::string(backend_name(Backend::kCuda)) == "CUDA" && std::string(backend_name(Backend::kHip)) == "HIP" &&
                  std::string(backend_name(Backend::kMetal)) == "Metal",
              "the backend names");
    }

    // 2. THE `binding` REGISTRATION (CFG-3): name, values, expiry 1.5, a reason - into the one registry.
    {
        register_binding();
        register_binding();   // idempotent: the registry replaces the name's row
        const overrides::Parsed ok = overrides::registry().check("binding=copy", "0.1.49.2", false);
        check(ok.active.size() == 1 && ok.refused.empty(), "the registered binding=copy passes the registry's gates");
        check(contains(ok.active[0].why, "PLAN-p3-conv-owned-kv"), "the registration carries its reason");
        const overrides::Parsed bad = overrides::registry().check("binding=both", "0.1.49.2", false);
        check(bad.active.empty() && contains(bad.refused, "copy|remap"), "the registration lists copy|remap only");
        const overrides::Parsed exp = overrides::registry().check("binding=copy", "1.5", false);
        check(exp.active.empty() && contains(exp.refused, "expired at 1.5"), "the registration expires at 1.5");
    }

    // 3. THE CHOICE (CFG-4: override wins; else the table).
    {
        const overrides::Parsed none;
        check(choice(none, Backend::kCuda, Os::kLinux) == Mode::kRemap, "no override: the table decides");
        const overrides::Parsed copy = overrides::registry().check("binding=copy", "0.1.49.2", false);
        check(choice(copy, Backend::kCuda, Os::kLinux) == Mode::kCopy, "binding=copy moves CUDA-on-Linux to copy (CB1's A/B)");
        check(choice(copy, Backend::kMetal, Os::kLinux) == Mode::kCopy, "binding=copy on a copy row changes nothing");
        const overrides::Parsed remap = overrides::registry().check("binding=remap", "0.1.49.2", false);
        check(choice(remap, Backend::kMetal, Os::kLinux) == Mode::kRemap, "binding=remap moves a copy row to remap");
        const overrides::Parsed prod = overrides::registry().check("binding=copy", "0.1.49.2", true);
        check(choice(prod, Backend::kCuda, Os::kLinux) == Mode::kRemap,
              "a refused override (production) leaves the table's choice");
        const overrides::Parsed exp = overrides::registry().check("binding=copy", "1.6", false);
        check(choice(exp, Backend::kCuda, Os::kLinux) == Mode::kRemap, "an expired override leaves the table's choice");
    }

    // 4. THE START LINES (ARCH 5.5's load line; CFG-3's printed-at-start).
    {
        const overrides::Parsed none;
        std::vector<std::string> lines = start_lines(none, Backend::kCuda, Os::kLinux);
        check(lines.size() == 1, "one load line");
        check(contains(lines[0], "K/V binding: remap") && contains(lines[0], "CUDA"),
              "the line names the choice and the backend");
        check(contains(lines[0], "PERF-7"), "the line carries the row's reason");
        check(contains(lines[0], "the remap arm's bind sites are not wired yet"),
              "the remap line says the bind sites are pending (the arm is closed: REVIEW N1)");
        lines = start_lines(none, Backend::kMetal, Os::kLinux);
        check(contains(lines[0], "K/V binding: copy") && contains(lines[0], "Metal"), "the Metal line names copy");
        check(!contains(lines[0], "not wired yet"), "a copy line needs no pending note");
        const overrides::Parsed copy = overrides::registry().check("binding=copy", "0.1.49.2", false);
        lines = start_lines(copy, Backend::kCuda, Os::kLinux);
        check(lines.size() == 1 && contains(lines[0], "K/V binding: copy"), "the override's line names the moved choice");
        check(contains(lines[0], "SAGUARO_OVERRIDE binding=copy"), "the line names the override");
        check(contains(lines[0], "the verdict for CUDA on Linux is remap"), "and the verdict it moved from");
        const overrides::Parsed remap = overrides::registry().check("binding=remap", "0.1.49.2", false);
        lines = start_lines(remap, Backend::kMetal, Os::kLinux);
        check(contains(lines[0], "K/V binding: remap") && contains(lines[0], "not wired yet"),
              "an override that moves the choice to remap carries the pending note too");
        check(start_lines(none).size() == 1, "the default-argument call (this build's backend/OS) gives one line");
    }

    // 5. THE ADAPTER (vmm_window.hpp): the forwarding conv_chunks.hpp names, against a recording fake.
    {
        static_assert(std::is_base_of<conv_chunks::Window, VmmWindow<FakeRange>>::value,
                      "VmmWindow IS a conv_chunks::Window");
        FakeRange range(8);
        VmmWindow<FakeRange> w(range);
        check(w.n_chunks() == 8, "n_chunks forwards to the range's chunks()");
        const std::vector<VmmChunk> handles = {11, 22, 33};
        size_t i = 0;
        const bool ok = w.map_range(0, 3, [&]() -> VmmChunk { return i < handles.size() ? handles[i++] : (VmmChunk) 0; });
        check(ok, "map_range reports the range's answer");
        check(range.lo_ == 0 && range.hi_ == 3, "map_range forwards lo/hi");
        check(range.got_ == handles, "the take()'s handles reach the range in order (bind's own chunks)");
        check(w.unmap(2) == 0x102 && range.unmapped_.size() == 1 && range.unmapped_[0] == 2,
              "unmap forwards the index and hands the handle back");
    }

    std::printf("slot_binding_test: %d checks OK\n", checks);
    return 0;
}
