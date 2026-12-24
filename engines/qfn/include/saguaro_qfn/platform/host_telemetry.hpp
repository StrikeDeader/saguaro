// include/saguaro_qfn/platform/host_telemetry.hpp - the host-memory telemetry and the disk/IO probes that lived in
// generate.cpp's anonymous namespace (P4 item 1's eighth unit, PLAN-p4-unit-8: the map's M2 remainders, R18 + R19 -
// ram_note / MemSample / mem_sample, the host-memory telemetry, and file_tier_activity / disk_wait_thread_count /
// stage_text / on_rotational_disk / disk_wait_threads / drive_read_gbps / launch_blocking, the disk/IO probes).
//
// Moved from engines/qfn/src/program/generate.cpp; generate.cpp includes this and calls through.  Host only: no
// model, no GPU, no device - the /proc and sysfs reads, the two env reads and the stdio are the whole of it, so the
// unit is a header + namespace with no state struct (the map's section 7: "no captures to carry").  The two env
// reads move with the probes - platform/ owns SAGUARO_SSD_GBPS (drive_read_gbps) and CUDA_LAUNCH_BLOCKING
// (launch_blocking); launch_blocking only getenvs, it makes no CUDA call.  The call sites stay in generate.cpp
// (the serve VRAM beat + the RAM guard, load/verify, telemetry); only the callee's qualification changed.
//
// The moved items were free functions / statics in generate.cpp's anonymous namespace; here they are external
// functions of strata::platform, so the three that were `static` (ram_note, file_tier_activity,
// disk_wait_thread_count) lose the keyword for the external linkage these declarations carry (REPORT-p4-unit-8.md
// lists every rewritten line).  The bodies are the moved ones, verbatim.
#pragma once

#include "saguaro_qfn/core/conversation_memory.hpp"   // strata::core::HostMemoryReading: ram_note's parameter

#include <cstdint>   // uint64_t (file_tier_activity, disk_wait_thread_count)
#include <cstdio>    // std::FILE (disk_wait_threads)
#include <optional>  // std::optional (ram_note's parameter)
#include <string>    // std::string (ram_note, stage_text, on_rotational_disk, drive_read_gbps)

namespace strata::platform {

// what a refusal on the RAM guard says it had: "900 MiB available, source cgroup" (the smallest of MemAvailable, the
// cgroup limits above the engine and --memory-limit-mib; see saguaro_qfn/core/conversation_memory.hpp)
std::string ram_note(const std::optional<strata::core::HostMemoryReading>& mem);

// ---- issue #31: what the watchdog prints before it stops a stalled engine
struct MemSample {
    unsigned long long faults = 0, rss_mib = 0, avail_mib = 0, commit_mib = 0;   // faults: hard (Linux) / all (Windows)
};
MemSample mem_sample();

// the stage the watchdog names: "<where> <detail>", and the prompt chunk a batched read is in (#251)
// #1407: the file tier's activity as the OS counts it (Linux: major page faults and bytes read from storage). The #29
// watchdog treats a growing count as "the step is slow, not stuck": a prompt layer whose experts are re-read from the
// pack (low RAM, mmap experts) can take minutes while the heartbeat stands still. Zero where unavailable.
uint64_t file_tier_activity();

// stall-disk-wait: the engine's threads in state D (uninterruptible sleep, almost always a disk wait) - the
// watchdog's disk-wait signal, the same count disk_wait_threads() prints for the stall report.  Sampled each
// second by the serve watchdog; 0 where /proc is unavailable (Windows, macOS), where the tier's counters stand alone.
uint64_t disk_wait_thread_count();

std::string stage_text();

#if !defined(_WIN32)
// #605: whether `path` is on a rotational disk (1), not (0) or unknown (-1), from sysfs; `dev` is the disk's name
int on_rotational_disk(const std::string& path, std::string& dev);

// #605: the engine's threads in uninterruptible sleep (state D - almost always waiting for the disk), and where
// (wchan): 16 threads in blk_io_schedule is a disk that cannot keep up, not a deadlock in the engine
void disk_wait_threads(std::FILE* f);
#endif

// #2824: what the drive under `path` reads at, GB/s, for the prompt planner (it prices the file set a chunk re-reads).  Linux:
// rotational disk 0.15, NVMe 2.5, other 0.45 (SATA); elsewhere 1.5.  SAGUARO_SSD_GBPS overrides.  `why` says where it came from.
double drive_read_gbps(const std::string& path, std::string& why);

// #1341 #964: CUDA_LAUNCH_BLOCKING=1 in the environment.  A verify window's graph waits on the GPU for flags the host
// raises once cudaGraphLaunch has returned, and a blocking launch returns only when the graph has finished, so the
// first window never ends (the batched prompt path has no such wait and runs).  HIP's own switches are not checked.
bool launch_blocking();

}  // namespace strata::platform
