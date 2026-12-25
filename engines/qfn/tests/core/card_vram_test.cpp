// amd-free-vram-141: the card's REAL free VRAM on a Linux AMD card (include/saguaro_qfn/core/card_vram.hpp) - the
// amdgpu driver's mem_info_vram_used / _total, read by the card's PCI address and by no index, and the free figure
// the expert cache is sized from: the SMALLER of the HIP runtime's and the card's own.  A CPU test against a fake
// sysfs folder (the residency_report.hpp / batch_rows.hpp pattern): two cards, a missing file, another program
// using the card's memory.  Header-only, CPU - no GPU, no device call.
#include "saguaro_qfn/core/card_vram.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

namespace fs = std::filesystem;
namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

constexpr uint64_t MIB = 1ull << 20;
constexpr uint64_t GIB = 1ull << 30;

// One fake card's sysfs device folder, <root>/bus/pci/devices/dddd:bb:ss.f, with its two VRAM figures.  A null
// pointer leaves that figure's file out (the missing-file case); the folder itself is always made.
fs::path make_card(const fs::path& root, int domain, int bus, int dev, const uint64_t* total, const uint64_t* used) {
    char bdf[32];
    std::snprintf(bdf, sizeof bdf, "%04x:%02x:%02x.0", domain, bus, dev);
    const fs::path dir = root / "bus" / "pci" / "devices" / bdf;
    fs::create_directories(dir);
    if (total != nullptr) { std::ofstream f(dir / "mem_info_vram_total"); f << *total << "\n"; }
    if (used != nullptr) { std::ofstream f(dir / "mem_info_vram_used"); f << *used << "\n"; }
    return dir;
}
}  // namespace

int main() {
    using strata::core::card_vram::min_free;
    using strata::core::card_vram::read_u64;
    using strata::core::card_vram::sysfs_device_dir;
    using strata::core::card_vram::sysfs_free_bytes;

    const fs::path root = fs::temp_directory_path() / ("saguaro-cardvram-test-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    const std::string sysfs = root.string();

    // ---- two cards, each matched by its PCI address and by no index ---------------------------------
    // mortar's shape: a 16 GiB card at 0000:03:00 with the desktop holding 535 MiB, and a 24 GiB card at a bus
    // whose number (0x43 = 67) no card index would ever name.  Each query must reach ITS OWN folder.
    const uint64_t t16 = 16 * GIB, u535 = 535 * MIB, t24 = 24 * GIB, u1g = 1 * GIB;
    make_card(root, 0x0000, 0x03, 0x00, &t16, &u535);
    make_card(root, 0x0000, 0x43, 0x00, &t24, &u1g);
    const auto free_a = sysfs_free_bytes(sysfs, 0x0000, 0x03, 0x00);
    const auto free_b = sysfs_free_bytes(sysfs, 0x0000, 0x43, 0x00);
    check(free_a && *free_a == t16 - u535, "the card at 03:00.0 reads its own folder (16 GiB - 535 MiB)");
    check(free_b && *free_b == t24 - u1g, "the card at 43:00.0 reads its own folder (24 GiB - 1 GiB), not the first card's");
    check(sysfs_free_bytes(sysfs, 0x0000, 0x43, 0x00) == free_b, "a card is matched by its address whatever the query order");
    check(sysfs_free_bytes(sysfs, 0x0000, 0x03, 0x00) == free_a, "...and so is the other");

    // ---- another program using the card's memory ----------------------------------------------------
    // a 16 GiB card 15 GiB held by another program: the driver's figure leaves 1 GiB, and the sizing takes the
    // smaller of that and the HIP runtime's figure (which does not see the other program and says 8 GiB).
    const uint64_t t16b = 16 * GIB, u15g = 15 * GIB;
    make_card(root, 0x0000, 0x06, 0x00, &t16b, &u15g);
    const auto free_c = sysfs_free_bytes(sysfs, 0x0000, 0x06, 0x00);
    check(free_c && *free_c == 1 * GIB, "a card another program fills reads its real free (1 GiB)");
    check(min_free((size_t) (8 * GIB), free_c) == (size_t) (1 * GIB), "the smaller figure sizes the cache (1 GiB, not the HIP 8)");
    check(min_free((size_t) (512 * MIB), free_c) == (size_t) (512 * MIB), "...and the HIP figure stands when it is the smaller");
    check(min_free((size_t) (8 * GIB), std::nullopt) == (size_t) (8 * GIB), "no sysfs: the HIP figure stands alone");

    // ---- a missing file is unknown, not zero ---------------------------------------------------------
    const uint64_t t8 = 8 * GIB;
    make_card(root, 0x0000, 0x05, 0x00, &t8, nullptr);   // a total but no used
    check(!sysfs_free_bytes(sysfs, 0x0000, 0x05, 0x00), "a card with no mem_info_vram_used is unreadable, not zero");
    check(!sysfs_free_bytes(sysfs, 0x0000, 0x99, 0x00), "a card folder that is not there is unreadable");
    check(!sysfs_free_bytes(sysfs + "/nowhere", 0x0000, 0x03, 0x00), "a sysfs root without the bus/pci tree is unreadable");
    check(min_free((size_t) (6 * GIB), sysfs_free_bytes(sysfs + "/nowhere", 0, 3, 0)) == (size_t) (6 * GIB),
          "a hidden sysfs (a container) leaves the HIP figure to size the cache");

    // ---- a used figure past the total is clamped, never wrapped --------------------------------------
    const uint64_t t1 = 1 * GIB, u2 = 2 * GIB;
    make_card(root, 0x0000, 0x07, 0x00, &t1, &u2);
    const auto free_d = sysfs_free_bytes(sysfs, 0x0000, 0x07, 0x00);
    check(free_d && *free_d == 0, "a used past the total reads as 0 free, not a wrapped huge figure");

    // ---- the folder the figures are read from: present, or "no sysfs" (the caller's one INFO line) --------
    check(fs::is_directory(sysfs_device_dir(sysfs, 0x0000, 0x03, 0x00)),
          "the card's sysfs folder is the one sysfs_free_bytes reads its figures from");
    check(!fs::exists(sysfs_device_dir(sysfs, 0x0000, 0x42, 0x00)),
          "a card whose folder is not there is 'no sysfs', never 'zero free'");

    // ---- read_u64's own edges ------------------------------------------------------------------------
    {
        const fs::path p = root / "num";
        { std::ofstream f(p); f << "12345\n"; }
        const auto v = read_u64(p.string());
        check(v && *v == 12345, "a number with a trailing newline reads");
        { std::ofstream f(p); }   // empty
        check(!read_u64(p.string()), "an empty file is unreadable");
        { std::ofstream f(p); f << "abc\n"; }
        check(!read_u64(p.string()), "a file with no digits is unreadable");
        check(!read_u64((root / "absent").string()), "a missing file is unreadable");
    }

    fs::remove_all(root);
    if (failures != 0) return EXIT_FAILURE;
    std::printf("card_vram_test: ok\n");
    return EXIT_SUCCESS;
}
