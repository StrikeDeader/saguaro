// app/model_host/host_main.hpp - `saguaro-model`, the generic model host (ref/ARCH-saguaro.md 1-3; PLAN-migration
// P4 item 3 / MU-6): any family registered on include/saguaro/model/model.hpp, served over wire 3.
//
//   saguaro-model --pack <gguf> [--family <name>] [--devices 0] [--parallel N] [--max-context N] [--chunk N]
//                 [--draft D] [--cells N] [--session-dir D] [--resident N] [--keep N]
//                 [--describe | --plan | --serve] [--turn-token ID] [--save-delay S]
//                 [--settings-file <config>] [--json]
//
// --family: the registry's name; absent, the pack's general.architecture picks it (kArchFamily below).
// --settings-file: the config to serve/plan from - the model host's config as serve/model_host.py's host_args()
//         reads it (the host's flags are the config's top-level keys, not an args list); the config's keys are
//         the defaults and explicit argv flags win (QFN's rule).  The reader is the tree's own JSON reader
//         (src/strata_fmt/sf_json.h), the one engines/qfn's --plan reads its config with.  An unopenable or
//         unparseable config: one plain line and rc 2, before any device work (PLAN-model-host-plan-141).
// --describe: the family's ModelSpec as JSON on stdout (QFN's --describe: the facts, no load).
// --plan: the memory planner's verdict for that spec on this machine's facts (QFN's --plan: runtime/mem's
//         planner, the same report): the verdict as JSON on stdout - the format saguaro.py's plan_verdict
//         reads (p3-plan-at-load's --plan --json) - and --plan exits 0: the verdict is the JSON on stdout,
//         not the exit code (the plan never asked for the exit code to be the verdict's; review F1
//         resolution b).  Nothing loads and no kernel runs: the device facts are driver queries (QFN's
//         --plan's own rule).  --json names the machine-readable form (the verdict is JSON either way).
// --serve (the default): the wire 3 session on stdin / stdout (runtime/serve's EngineServer).
// --turn-token: the tokenizer's turn-start id (<|im_start|>; the server passes it): a read keeps its reply-start
//         checkpoint at the prompt's last one (QFN's held_prefix); absent, one token before the prompt's end.
// --save-delay: a conversation idle S seconds is saved to the session dir while the host has nothing else to do
//         (QFN's turn-save delay, default 120; < 0: only at exit). SIGTERM / SIGINT end the session cleanly (the
//         exit save runs).
// --session-gib: the session folder's size limit (0: the disk alone). --session-old DIR: saguaro-qfn's own files there count to
//         it and leave first, and after --session-old-days (7) without use. --save-min-tokens, --save-quiet, --no-exit-save,
//         --write-budget-gib: QFN's SAGUARO_TURN_SAVE_MIN_TOKENS, _QUIET, SAGUARO_EXIT_SAVE=0 and SAGUARO_WRITE_BUDGET_GIB.
// --session-append 0: each save writes the chat's whole file; 1, the default: what is new, onto it (QFN's SAGUARO_SESSION_APPEND).
// --idle-give: a conversation idle S seconds gives its card memory back while nothing runs, its copy stays in RAM
//         (QFN's SAGUARO_ELASTIC_IDLE_S; 0, the default: only when another conversation needs the room).
//
// The composition root (ARCH 0's app layer): the only code that names both the runtime and the families.
#pragma once

#include "saguaro/mem/part_memory.hpp"
#include "saguaro/sample/picker.hpp"

#include <cstdint>
#include <memory>

namespace saguaro::app {

using MemoryFactory = std::unique_ptr<mem::PartMemory> (*)();

// The build's seat facts: `rocm` - DMA-pinned host memory is ROCm's (hipHostMalloc, at most TTM's pages_limit:
// the planner's pinned total is checked against it, F11); `ttm_limit_bytes` - that limit, 0: the sysfs probe.
struct HostSeat {
    bool rocm = false;
    uint64_t ttm_limit_bytes = 0;
    // the GPU build's token picks on the head's card (null: on the host)
    std::unique_ptr<sample::WindowPicker> (*make_picker)(mem::PartMemory& memory, int head_dev) = nullptr;
    // serve: a card's hardware queues opened before any other use of it (null: nothing to do)
    void (*open_queues)(int dev) = nullptr;
};

// The program; `memory` builds the part memory the conversations live in (the device seat in a GPU build, the
// host seat in a CPU build or a host-only family's test).
int host_main(int argc, char** argv, MemoryFactory memory, const HostSeat& seat = {});

// The --devices refusal on a CPU-only build (the host seat): a card was named, the build has no card backend,
// and the model's declared weights are past the test packs' allowance - the refusal, naming the backends
// and how to build one, or "" to serve as before (no --devices, a device seat, or a toy / test pack).
std::string cpu_only_devices_refusal(const std::vector<int>& devices, bool devices_given, uint64_t weights_bytes,
                                     bool device_backed);

}  // namespace saguaro::app
