// src/kernels/dp4a_tab_test.cpp - the Pascal dp4a tiles' expert table is carried BY VALUE (issue #13), pinned on CPU.
//
// SAGUARO_MMQ_DIRECT hands the prompt path's per-expert weight addresses to mmq::Context::run as a `WeightTab*`,
// and the prompt path's table is a HOST stack local (prefill.cpp's `mmq::WeightTab tgu, td`).  The llama.cpp MMQ
// branch copies those 16 addresses into a by-value kernel argument (moe_mmq.cu's `mmq_x_tab tab{}`); the dp4a tiles
// used to pass the HOST array's address through, and tile_kernel dereferenced tab[e] on the device - Xid 31
// FAULT_PDE read, "prefill copy_i32: an illegal memory access", on the first direct-mode product.
//
// dp4a::Launch now owns the table (`dp4a::Tab tab`, filled by dp4a::set_tab) and tile_kernel takes it by value, so
// the addresses reach the device in the kernel parameter.  This test pins exactly that, with no GPU:
//
//   1. set_tab COPIES: the launch holds the n addresses, entries n .. kTabMax stay as they were, has_tab is set;
//   2. the table outlives the caller: the addresses are read back after the source array's scope has ended (the
//      real shape - a stack local in a lambda body, the launch read later in the same body) and after the source
//      array is overwritten;
//   3. nothing points into the caller: &tab.p[0] lies inside the Launch object, so no member of the launch is a
//      pointer to the caller's array;
//   4. the addressing expression the KERNEL runs (dp4a::expert_base - the same function tile_kernel calls) picks
//      tab.p[e] under the table and w + e * expert_bytes without it;
//   5. the table's shape: kTabMax == mmq::kGatherGroupMax == 16 and sizeof(Tab) == 16 pointers, so the mmq layer's
//      capacity check and the kernel parameter agree.
//
// Nothing here touches a device: the header is host/device by construction and every entry point is STRATA_HD.
#include "saguaro_qfn/kernels/dp4a_mmq.hpp"
#include "saguaro_qfn/prefill/moe_mmq.hpp"   // mmq::WeightTab and kGatherGroupMax: the table the prompt path passes

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace {

namespace dk = strata::kernels::dp4a;
namespace mmq = strata::prefill::mmq;

int checks = 0;

void ok(bool cond, const char* what) {
    ++checks;
    if (!cond) {
        std::fprintf(stderr, "dp4a_tab_test: %s\n", what);
        std::exit(1);
    }
}

// A distinct address per expert, as the prompt path's tgu/td hold distinct blobs (m.grp_gu + c * mmq_gub, the
// gathered ring slots; or the resident blobs' own addresses in direct mode).
constexpr int kExperts = 8;
uintptr_t expert_addr(int e) { return (uintptr_t) 0x7f0000000000ull + (uintptr_t) e * 0x100000ull; }

}  // namespace

int main() {
    // ---- 5. the table's shape, against the mmq layer's own capacity ----
    static_assert(dk::kTabMax == mmq::kGatherGroupMax,
                  "the dp4a tile table and the MMQ pointer table must hold the same number of experts");
    static_assert(dk::kTabMax == 16, "the kernel parameter budget assumes 16 addresses");
    static_assert(sizeof(dk::Tab) == 16 * sizeof(void*), "the table is 16 addresses, by value");
    static_assert(std::is_trivially_copyable<dk::Tab>::value, "a kernel parameter must be trivially copyable");
    ok(dk::kTabMax == mmq::kGatherGroupMax, "kTabMax == kGatherGroupMax");
    ok(sizeof(mmq::WeightTab) == sizeof(dk::Tab), "WeightTab and the tile's Tab are the same 16 addresses");

    // ---- 1. set_tab copies, and only the first n ----
    {
        dk::Launch l;
        ok(!l.has_tab, "a fresh Launch has no table");
        for (int z = 0; z < dk::kTabMax; ++z) ok(l.tab.p[z] == nullptr, "a fresh Launch's table is empty");

        mmq::WeightTab wt{};   // the prompt path's host local: filled here, read later, then out of scope
        for (int z = 0; z < kExperts; ++z) wt.p[z] = (const void*) expert_addr(z);
        dk::set_tab(l, wt.p, kExperts);
        ok(l.has_tab, "set_tab marks the launch as having a table");
        for (int z = 0; z < kExperts; ++z) ok(l.tab.p[z] == wt.p[z], "set_tab copied expert z's address");
        for (int z = kExperts; z < dk::kTabMax; ++z)
            ok(l.tab.p[z] == nullptr, "set_tab left the entries past n alone");

        // a second, smaller group into the same launch: the first n-1 entries are overwritten, the rest are not
        mmq::WeightTab wt2{};
        for (int z = 0; z < 3; ++z) wt2.p[z] = (const void*) (expert_addr(0) + 4096 * (z + 1));
        dk::set_tab(l, wt2.p, 3);
        for (int z = 0; z < 3; ++z) ok(l.tab.p[z] == wt2.p[z], "the smaller group overwrote its own entries");
        for (int z = 3; z < kExperts; ++z) ok(l.tab.p[z] == wt.p[z], "the smaller group left the tail alone");
        ok(l.has_tab, "the launch still has a table");
    }

    // ---- 2 + 3. the table outlives the caller's array, and nothing points into it ----
    {
        dk::Launch l;
        {   // the prompt path's shape: the table is a local of an inner block, the launch outlives it
            const void* src[dk::kTabMax] = {};
            for (int z = 0; z < kExperts; ++z) src[z] = (const void*) expert_addr(z);
            dk::set_tab(l, src, kExperts);
            const char* const lo = (const char*) &l, *const hi = lo + sizeof(l);
            const char* const t0 = (const char*) &l.tab.p[0];
            ok(t0 >= lo && t0 + sizeof(l.tab.p) <= hi,
               "the table lives inside the Launch: no member points into the caller's array");
            ok(&src[0] != &l.tab.p[0], "the launch does not alias the caller's array");
        }   // src is dead here; the launch must not need it
        for (int z = 0; z < kExperts; ++z) ok(l.tab.p[z] == (const void*) expert_addr(z), "the address survived its source");

        // overwriting the caller's array afterwards changes nothing already copied
        mmq::WeightTab wt3{};
        for (int z = 0; z < kExperts; ++z) wt3.p[z] = (const void*) expert_addr(z);
        dk::set_tab(l, wt3.p, kExperts);
        for (int z = 0; z < kExperts; ++z) wt3.p[z] = nullptr;
        for (int z = 0; z < kExperts; ++z) ok(l.tab.p[z] == (const void*) expert_addr(z), "the copy is independent");
    }

    // ---- 4. the addressing the kernel runs: expert_base, the very function tile_kernel calls ----
    {
        dk::Launch l;
        l.w = (const void*) expert_addr(100);
        l.expert_bytes = 0x40000;
        mmq::WeightTab wt{};
        for (int z = 0; z < kExperts; ++z) wt.p[z] = (const void*) expert_addr(z);
        dk::set_tab(l, wt.p, kExperts);

        // the kernel takes the table BY VALUE: a copy of it (what the parameter buffer holds) addresses the same
        dk::Tab param = l.tab;
        for (int e = 0; e < kExperts; ++e) {
            const uint8_t* via_tab = dk::expert_base((const uint8_t*) l.w, param, l.has_tab, e, l.expert_bytes);
            ok(via_tab == (const uint8_t*) expert_addr(e), "expert_base reads the tabled address");
            const uint8_t* gathered = dk::expert_base((const uint8_t*) l.w, param, false, e, l.expert_bytes);
            ok(gathered == (const uint8_t*) l.w + (size_t) e * l.expert_bytes, "without a table it strides from w");
        }
        // and the table is still readable through a copy of the whole launch (run() takes const Launch&)
        const dk::Launch copy = l;
        ok(dk::expert_base((const uint8_t*) copy.w, copy.tab, copy.has_tab, 3, copy.expert_bytes) ==
               (const uint8_t*) expert_addr(3),
           "a copy of the launch addresses the same expert");
    }

    // ---- a full group: all 16 experts, the capacity the mmq layer allows ----
    {
        dk::Launch l;
        mmq::WeightTab wt{};
        for (int z = 0; z < dk::kTabMax; ++z) wt.p[z] = (const void*) expert_addr(z);
        dk::set_tab(l, wt.p, dk::kTabMax);
        ok(l.has_tab, "a full group has a table");
        for (int z = 0; z < dk::kTabMax; ++z)
            ok(l.tab.p[z] == (const void*) expert_addr(z) &&
                   dk::expert_base(nullptr, l.tab, l.has_tab, z, 0) == (const void*) expert_addr(z),
               "every expert of a full group addresses its own blob");
    }

    std::printf("dp4a_tab_test: OK (%d checks: the table copies by value, outlives its source, lives inside the "
                "launch, and expert_base - the kernel's own addressing - reads it)\n", checks);
    return 0;
}