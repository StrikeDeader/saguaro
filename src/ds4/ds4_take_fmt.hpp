// src/ds4/ds4_take_fmt.hpp - which expert formats the elastic K/V take (DS4_ELASTIC_TAKE) may move out of VRAM
// (PLAN-bl21-ds4-elastic-exl3): a layer's routed experts are either a GGUF's MXFP4 (gg::kFmtMXFP4) or native EXL3
// (x3's trellis layout, any other fmt - the format ds4_model.cu tests with lay.fmt != gg::kFmtMXFP4).  The MXFP4 lane
// has a CPU reader wherever the engine runs - the mapped file or the RAM tier - so an MXFP4 layer always takes.  A
// native EXL3 layer's RAM copy is the trellis split in hh, which only the CPU lane's x86 EXL3 kernels read
// (maya::kernels::cpu::exl3_cpu_available()): where those exist - any x86, the scalar loop on an AVX1 host, bit for
// bit what the vector tiers give - the take is allowed, and where they do not (the portable build, an ARM host) the
// layer keeps the whole context, as it always did.  Pure functions, CPU only, shared by ds4_model.cu and
// tests/ds4_take_fmt_test.cpp (ds4_ep.hpp's shape: no GPU, no CUDA).
#pragma once

namespace maya::ds4 {

// gg::kFmtMXFP4 (src/ds4/ds4_gguf.cuh), mirrored so this header pulls in no CUDA: an expert layer of this format is a
// GGUF's MXFP4; any other format here is native EXL3.  ds4_model.cu static_asserts the two agree.
constexpr int kElFmtMXFP4 = 2;

// Whether a layer of expert format `fmt` may take the elastic granule path: `cpu_exl3` is whether the CPU lane's EXL3
// kernels exist here (exl3_cpu_available()).  MXFP4 always; native EXL3 only with the CPU lane.
inline bool el_take_fmt_ok(int fmt, bool cpu_exl3) { return fmt == kElFmtMXFP4 || cpu_exl3; }

}  // namespace maya::ds4
