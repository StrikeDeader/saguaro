// include/saguaro_qfn/core/card_vram.hpp - amd-free-vram-141 (1.4.1): the card's REAL free VRAM on a Linux AMD
// card, so the expert cache is sized against what is actually free and not against a figure that misses the other
// programs' share of the card.
//
// **WHY.**  On the setups where a desktop compositor and other programs hold VRAM beside the engine, the HIP
// runtime's free figure is the card's size minus THIS process's allocations only: it does not count what the others
// hold.  Measured on mortar (RX 9070 XT, Linux) 12-24: the desktop held 535 MiB, hipMemGetInfo's figure did not
// know, and the expert cache - sized from that figure - left the card with 200 MiB free instead of the 640 MiB the
// reserve planned (ref/NOTES.md).  The amdgpu driver's own figures do count every process: `mem_info_vram_used` and
// `mem_info_vram_total`, in the card's sysfs device folder.  Read BY THE CARD'S PCI ADDRESS (never by an index: the
// DRM card number, the KFD node order and HIP's device ordinal need not agree, and a box can mix cards), the free
// figure is the SMALLER of the two - the HIP runtime's and the driver's - so neither an over-counting HIP figure (a
// desktop's VRAM it does not see) nor an optimistic one enlarges the cache.  This is the one reading the start-up
// sizing takes; the running cache's give-way is a separate matter (the engine's REPORT for this change says so).
//
// **WHAT THIS IS.**  Two file reads and an arithmetic - no GPU, no device call - so a CPU test pins it against a
// fake sysfs folder (the residency_report.hpp / batch_rows.hpp pattern).  The folder is the card's PCI device,
// `/sys/bus/pci/devices/dddd:bb:ss.f`, the same folder `/sys/class/drm/cardN/device` points at and the one
// hy4's gpu_own_free (src/hy4/hy4_lane.cpp) already reads; reached by the PCI address the device properties give,
// so the card is matched by who it is.  No sysfs (Windows, a container that hides /sys): `sysfs_free_bytes` says
// nullopt and the caller keeps the HIP runtime's figure, said in one INFO line.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>

namespace strata::core::card_vram {

/// One sysfs file's contents as a number, or nullopt when the file is missing or holds no digits.  A kernel or a
/// container that hides part of /sys must not be read as zero: a missing figure is "unknown", not "none free".
inline std::optional<uint64_t> read_u64(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return std::nullopt;
    char buf[64] = {};
    const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
    std::fclose(f);
    if (n == 0) return std::nullopt;
    buf[n] = '\0';
    char* end = nullptr;
    const unsigned long long v = std::strtoull(buf, &end, 10);   // (strtoull skips leading whitespace)
    if (end == buf) return std::nullopt;
    return v;
}

/// The card's sysfs device folder, `<sysfs>/bus/pci/devices/dddd:bb:ss.f` - the same folder
/// `/sys/class/drm/cardN/device` points at, matched by the PCI address and by no index.  Whether it EXISTS is the
/// caller's business: a missing folder is "no sysfs here" (the plan's one INFO line), while a folder present without
/// the amdgpu figures below is a card whose driver exports no mem_info_vram_* - not a fault, the caller's own figure
/// stands, said nowhere.
inline std::string sysfs_device_dir(const std::string& sysfs, int domain, int bus, int dev) {
    char dir[192];
    std::snprintf(dir, sizeof dir, "%s/bus/pci/devices/%04x:%02x:%02x.0", sysfs.c_str(), domain, bus, dev);
    return std::string(dir);
}

/// The card's own free VRAM as the amdgpu driver says it: `mem_info_vram_total` - `mem_info_vram_used` (never below
/// zero) from the folder `sysfs_device_dir` names, or nullopt when either figure is missing or unreadable.  `sysfs`
/// names the sysfs root - "/sys" live, a fake folder in a test.
inline std::optional<uint64_t> sysfs_free_bytes(const std::string& sysfs, int domain, int bus, int dev) {
    const std::string dir = sysfs_device_dir(sysfs, domain, bus, dev);
    const auto total = read_u64(dir + "/mem_info_vram_total");
    const auto used = read_u64(dir + "/mem_info_vram_used");
    if (!total || !used) return std::nullopt;
    return *total > *used ? *total - *used : 0ull;
}

/// The free figure the expert cache is sized from: the smaller of the HIP runtime's and the card's own (the plan's
/// "the smaller of both figures").  `card_free` nullopt - no sysfs to read - leaves the HIP figure standing.
inline size_t min_free(size_t hip_free, const std::optional<uint64_t>& card_free) {
    if (!card_free) return hip_free;
    return *card_free < hip_free ? static_cast<size_t>(*card_free) : hip_free;
}

}  // namespace strata::core::card_vram
