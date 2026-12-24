// app/model_host/host_main.hpp - `saguaro-model`, the generic model host (ref/ARCH-saguaro.md 1-3; PLAN-migration
// P4 item 3 / MU-6): any family registered on include/saguaro/model/model.hpp, served over wire 3.
//
//   saguaro-model --pack <gguf> [--family <name>] [--devices 0] [--parallel N] [--max-context N] [--chunk N]
//                 [--draft D] [--cells N] [--session-dir D] [--resident N] [--keep N]
//                 [--describe | --plan | --serve] [--turn-token ID] [--save-delay S]
//
// --family: the registry's name; absent, the pack's general.architecture picks it (kArchFamily below).
// --describe: the family's ModelSpec as JSON on stdout (QFN's --describe: the facts, no load).
// --plan: the memory planner's verdict for that spec on this machine's facts (QFN's --plan: runtime/mem's
//         planner, the same report).
// --serve (the default): the wire 3 session on stdin / stdout (runtime/serve's EngineServer).
// --turn-token: the tokenizer's turn-start id (<|im_start|>; the server passes it): a read keeps its reply-start
//         checkpoint at the prompt's last one (QFN's held_prefix); absent, one token before the prompt's end.
// --save-delay: a conversation idle S seconds is saved to the session dir while the host has nothing else to do
//         (QFN's turn-save delay, default 120; < 0: only at exit). SIGTERM / SIGINT end the session cleanly (the
//         exit save runs).
//
// The composition root (ARCH 0's app layer): the only code that names both the runtime and the families.
#pragma once

#include "saguaro/mem/part_memory.hpp"

#include <cstdint>
#include <memory>

namespace saguaro::app {

using MemoryFactory = std::unique_ptr<mem::PartMemory> (*)();

// The build's seat facts: `rocm` - DMA-pinned host memory is ROCm's (hipHostMalloc, at most TTM's pages_limit:
// the planner's pinned total is checked against it, F11); `ttm_limit_bytes` - that limit, 0: the sysfs probe.
struct HostSeat {
    bool rocm = false;
    uint64_t ttm_limit_bytes = 0;
};

// The program; `memory` builds the part memory the conversations live in (the device seat in a GPU build, the
// host seat in a CPU build or a host-only family's test).
int host_main(int argc, char** argv, MemoryFactory memory, const HostSeat& seat = {});

}  // namespace saguaro::app
