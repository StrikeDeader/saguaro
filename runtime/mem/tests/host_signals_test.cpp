// runtime/mem/tests/host_signals_test.cpp - rocm-pressure-swap's host readers on a fake tree (no /proc,
// no card): /proc/vmstat's pswpout and amdgpu's per-card mem_info_gtt_used under /sys/class/drm.
#include "saguaro/mem/host_signals.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#if defined(_WIN32)
#include <process.h>   // _getpid: the unique tree name (the CRT's own)
#define TEST_GETPID() _getpid()
#else
#include <unistd.h>   // the unique tree name's getpid
#define TEST_GETPID() ::getpid()
#endif

using namespace saguaro::mem;
namespace fs = std::filesystem;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
void write(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << text;
}
}  // namespace

int main() {
    {   // the vmstat parser
        const std::string vm = "nr_free_pages 123\npswpin 77\npswpout 4096\npswpout_extra 9\n";
        check(parse_vmstat_counter(vm, "pswpout") == 4096u, "pswpout's value");
        check(parse_vmstat_counter(vm, "pswpin") == 77u, "pswpin's value (a key that prefixes another is not confused)");
        check(!parse_vmstat_counter(vm, "pgmajfault"), "an absent key is unknown");
        check(!parse_vmstat_counter("pswpout x12\n", "pswpout"), "a malformed value is unknown");
        check(!parse_vmstat_counter("pswpout\n", "pswpout"), "a key without a value is unknown");
        check(parse_vmstat_counter("pswpout 5", "pswpout") == 5u, "the last line without a newline");
    }
    {   // p40-g1: the PSI "some total=" parser
        const std::string psi = "some avg10=12.50 avg60=3.10 avg300=0.45 total=13579270682\n"
                                "full avg10=9.00 avg60=0.07 avg300=0.42 total=11535825817\n";
        check(parse_psi_some_total_us(psi) == 13579270682ull, "the some line's total, not the full line's");
        check(parse_psi_some_total_us("some avg10=0.00 avg60=0.00 avg300=0.00 total=7") == 7u, "no newline");
        check(!parse_psi_some_total_us("full avg10=0.00 total=5\n"), "no some line: unknown");
        check(!parse_psi_some_total_us("some avg10=0.00 avg60=0.00 avg300=0.00\n"), "no total: unknown");
        check(!parse_psi_some_total_us("some avg10=0.00 total=12x\n"), "a malformed total: unknown");
        check(!read_psi_some_total_us("/nonexistent/pressure/memory"), "an unreadable file: unknown");
    }
    const fs::path root = fs::temp_directory_path() / ("host_signals_test." + std::to_string(TEST_GETPID()));
    fs::remove_all(root);
    {   // the swap-out reader: pages x the page size
        write(root / "vmstat", "pswpin 10\npswpout 300\n");
        check(read_swap_out_bytes((root / "vmstat").string(), 4096) == 300u * 4096u, "pswpout pages x 4 KiB");
        check(!read_swap_out_bytes((root / "missing").string(), 4096), "an unreadable vmstat is unknown");
        write(root / "vmstat2", "pswpin 10\n");
        check(!read_swap_out_bytes((root / "vmstat2").string(), 4096), "a kernel without pswpout is unknown");
    }
    {   // the GTT reader: per device, connectors skipped, non-amdgpu cards absent
        const fs::path drm = root / "drm";
        write(drm / "card0" / "device" / "mem_info_gtt_used", "1073741824\n");   // the iGPU (desktop): 1 GiB
        write(drm / "card0" / "device" / "mem_info_gtt_total", "49000000000\n");
        write(drm / "card1" / "device" / "mem_info_gtt_used", "536870912\n");    // the RX 9070 XT: 512 MiB
        write(drm / "card1" / "device" / "mem_info_gtt_total", "49000000000\n");
        write(drm / "card1-DP-1" / "status", "connected\n");                      // a connector: skipped
        write(drm / "card2" / "device" / "vendor", "0x10de\n");                   // an NVIDIA card: no GTT file
        write(drm / "renderD128" / "device" / "mem_info_gtt_used", "999\n");      // the render node: not a card
        const auto g = read_amdgpu_gtt(drm.string());
        check(g && g->cards == 2, "two amdgpu cards answer");
        check(g && g->used == (1ull << 30) + (512ull << 20), "GTT used is summed over the cards (the TTM limit is global)");
        check(g && g->total == 2 * 49000000000ull, "GTT totals summed");
        check(!read_amdgpu_gtt((root / "nodrm").string()), "no drm tree: unknown");
        const fs::path nv = root / "nvonly";
        write(nv / "card0" / "device" / "vendor", "0x10de\n");
        check(!read_amdgpu_gtt(nv.string()), "an NVIDIA-only host: unknown, not zero");
        write(drm / "card3" / "device" / "mem_info_gtt_used", "garbage\n");
        const auto g2 = read_amdgpu_gtt(drm.string());
        check(g2 && g2->cards == 2 && g2->used == (1ull << 30) + (512ull << 20), "a malformed card file is skipped");
    }
    {   // the sysfs number parser
        check(parse_sysfs_uint("42\n") == 42u && parse_sysfs_uint("  7 ") == 7u, "sysfs numbers");
        check(!parse_sysfs_uint("") && !parse_sysfs_uint("\n") && !parse_sysfs_uint("-1"), "empty or signed: unknown");
    }
    fs::remove_all(root);
    std::printf("host_signals_test: %d checks passed\n", checks);
    return 0;
}
