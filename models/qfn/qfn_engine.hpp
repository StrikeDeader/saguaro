// models/qfn/qfn_engine.hpp - the QFN engine's library load entry (qfn-host-u1a-143, unit 1a; the seat
// models/qfn/qfn_model.hpp's bind() waits for): generate.cpp's main() argv -> settings -> env resolution
// (the old :1868-:3721) moved verbatim into QfnEngine::load() (models/qfn/qfn_engine.cpp), and main()
// keeps the seat - it calls load() and rebinds the locals the rest of it reads to the LoadState.
//
// THE STATE (the plan's rule: the later sub-units' needs go into ONE struct with named members, not
// globals): QfnEngine owns the LoadState - one struct, named members, no globals; 1b-1e add their needs
// (geometry, weights, sessions, expert tiers) here as named members.  1a fills the argv/settings/env
// half; bind()/decode() keep refusing (qfn_model.cpp is untouched until 1e).
#pragma once

#include "saguaro_qfn/config/options.hpp"
#include "saguaro_qfn/kernels/rope_scaling.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// the build stamp's fallback (load()'s first line and the serve hello both print it): the moved span's guard, here
// because both files need it
#ifndef SAGUARO_BUILD_STAMP
#define SAGUARO_BUILD_STAMP "unknown"
#endif

namespace saguaro::model::qfn {

// The solo reply's pinned-ahead cells (SAGUARO_KV_HOST_ELASTIC): the moved span declared it as a main()
// constexpr; the serve loop reads it far past the span, so the constant rides here and main()'s seat
// re-exports it.
inline constexpr int64_t kSoloPinAhead = 32768;

// The load's state: every main()-local the argv/settings/env resolution produces that the rest of main()
// (and 1b-1e's spans) still reads.  Named members, not globals - QfnEngine owns it (the owner, per the
// plan; one line, as the plan asks).
struct LoadState {
    bool args_done = false;                // load_args() ran to its end
    bool loaded = false;                   // load() ran to its end; false with rc 0 = a CLI mode that already answered: exit
    std::optional<strata::config::Options> options;   // the parse loop's Options (main()'s `o`)
    int primary_device = 0;                // SAGUARO_PRIMARY_DEVICE (resolved in the moved span)
    bool pcie_given = false;               // --pcie-frac was given on the command line
    std::vector<int64_t> split_at;         // the layer split's stage starts (--layer-split)
    std::vector<int> split_devs;           // the split's devices (--split-device)
    bool split_auto = false;               // --layer-split auto
    bool split_same = false;               // one GPU, both stages (--split-device 0 with one K)
    bool multi_gpu = false;                // a real second card (cleared by --split-skip-if-fits)
    bool split_own_auto = false;           // #340: the split keeps own prompt buffers by its rule
    bool remote_caches = false;            // the helper-GPU expert caches (--expert-cache-remote)
    int remote_dev[3] = {1, 2, 3};         // the helper devices
    strata::kernels::RopeScaling rope_cfg; // the rope config (the early validation; 1b finishes it)
    bool yarn_rows = false;                // SAGUARO_YARN_ELASTIC: a conversation runs plain RoPE past yarn_thr
    int64_t yarn_thr = 0;                  // the YaRN elastic threshold
    std::string err;                       // the load's error string (1b+ keep using it)
    bool native_pack = false;              // the pack's experts are native (IQ): --native required
    int64_t slot_guard = 0;                // SAGUARO_MMQ_DIRECT: the room each sized expert slot keeps
    bool early_remote = false;             // SAGUARO_EARLY_REMOTE_CONTEXTS=1
    // <next state>
};

class QfnEngine final {
public:
    // The load: main()'s load half in its old order, one private step per sub-unit of
    // docs/design/qfn-host-units/unit-1-one-card-greedy.md.  Returns the process exit code; rc 0 with
    // state().loaded false = a CLI mode (--help, --plan, --version ...) that already answered: the caller exits.
    int load(int argc, char** argv);

    LoadState& state() { return state_; }

private:
    int load_args(int argc, char** argv);   // 1a: arguments, settings, environment
    // <next fn>

    LoadState state_;
};

}  // namespace saguaro::model::qfn