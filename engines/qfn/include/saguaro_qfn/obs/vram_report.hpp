// include/saguaro_qfn/obs/vram_report.hpp - the load-time VRAM report that lived in generate.cpp's main()
// (P4 split's M3, PLAN-p4-qfn-obs step 2; the map's R90 obs half - "the VRAM report (8636-8647)", section
// 5.B's R90 row and wave 1's M3 row: "the telemetry/stat lines; leaves").  Moved from
// engines/qfn/src/program/generate.cpp; generate.cpp includes this and calls vram_report() where the block
// stood - after mem_mark("the weights, the session and the drafter"), before the expert cache sizes itself
// from the same free figure.
//
// What moved, verbatim: the block's comment (P124e round 5, the load-time VRAM accounting the card asked
// for) and its body - the cudaMemGetInfo query, the "VRAM in use before the expert cache" line and the
// per-name device_notes_taken() loop - with the statements dedented four columns to the free function's
// body (the block sat four deep inside main(); the dedent is the only rewrite, listed in
// REPORT-p4-qfn-obs.md).  The block was main()-local but read no main() state: the card's free memory and
// the process's own device notes are the whole of it, so the move carries no state struct.
//
// NOT a CPU-only header, and the first GPU-coupled one in saguaro_qfn/obs/: the block's first statement is a
// cudaMemGetInfo.  strata_obs's archive stays CPU-only (the function is inline here, no .cpp joins the
// archive - unit 9's CMake note stands), and the only TU that includes this is generate.cpp's, which every
// build that compiles it has the CUDA-compatible runtime on its include path: <cuda_runtime.h> natively on
// CUDA, Saguaro's one shared hip_compat layer on HIP (include/saguaro/hip_compat/cuda_runtime.h maps
// cudaMemGetInfo to hipMemGetInfo), metal_compat's stub on Metal (metal/include/metal_compat/cuda_runtime.h
// - the arm check in REPORT-p4-qfn-obs.md covers it).  strata::core::device_notes_taken's definition rides
// strata_engine (devnotes.cpp), which every one of those builds links.
#pragma once

#include "saguaro_qfn/core/devnotes.hpp"   // strata::core::DeviceNoteRec / device_notes_taken (the accounted names)

#include <cuda_runtime.h>   // cudaMemGetInfo / cudaGetLastError / cudaSuccess (the card's free memory)
#include <cstdint>          // uint64_t (the used bytes)
#include <cstdio>           // std::fprintf / stderr (the two lines)

namespace strata::obs {

/// The load-time VRAM accounting (the map's R90 obs half): every named device allocation since startup, with
/// what the card actually CHARGED for it, before the expert cache sizes itself.  The moved block, verbatim.
inline void vram_report() {
    // P124e (round 5, manager card): the load-time VRAM accounting the card asked for - every named device allocation
    // since startup, with what the card actually CHARGED for it (the free-memory delta: addresses can cost nothing
    // while their backing costs GiB), printed before the expert cache sizes itself from that same free figure.
    size_t nb_free = 0, nb_total = 0;
    if (cudaMemGetInfo(&nb_free, &nb_total) != cudaSuccess) { (void) cudaGetLastError(); nb_total = 0; }
    if (nb_total > 0)
        std::fprintf(stderr, "saguaro generate: VRAM in use before the expert cache: %.2f GiB of %.2f (%.2f GiB free): the allocations, named\n",
                     (double) (nb_total - nb_free) / 1073741824.0, (double) nb_total / 1073741824.0,
                     (double) nb_free / 1073741824.0);
    for (const strata::core::DeviceNoteRec& r : strata::core::device_notes_taken()) {
        const uint64_t used = r.used > 0 ? (uint64_t) r.used : 0;
        if (r.bytes < (64ull << 20) && used < (64ull << 20) && r.bytes == 0) continue;   // the card: >= 64 MiB
        if (r.bytes >= (64ull << 20) || used >= (64ull << 20))
            std::fprintf(stderr, "saguaro generate:   VRAM: %s: %.2f GiB asked, %.2f GiB in use%s (%d allocation%s)\n",
                         r.what.c_str(), (double) r.bytes / 1073741824.0, (double) used / 1073741824.0,
                         (r.used < 0 ? " (the card GAVE back)" : ""), r.n, r.n == 1 ? "" : "s");
    }
}

}  // namespace strata::obs