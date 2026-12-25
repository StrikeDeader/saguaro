// src/ds4/ds4_elastic_hip.hpp - the elastic pool's HIP port arithmetic, pure - no CUDA, no HIP, no device
// (PLAN-bl22-ds4-elastic-hip).  The two helpers (hy4's G15 allocation step and G16 grant range) now live in
// runtime/mem (saguaro/mem/vmm_step.hpp), beside the Backend VMM family that uses them - MANAGER RULING 12-21
// Q3: "the HIP/CUDA VMM shapes (hy4's G12/G15/G16 rules) feed mem/'s backend, not a second implementation".
// This header forwards them into maya::ds4::elastic so the DS4 elastic pool's existing callers (and
// tests/ds4_elastic_test.cpp, which pins them on CPU) are unchanged; the one implementation is mem/'s.
#pragma once

#include "saguaro/mem/vmm_step.hpp"

namespace maya::ds4::elastic {

using ::saguaro::mem::hip_alloc_step;
using ::saguaro::mem::vram_grant_bytes;

}  // namespace maya::ds4::elastic