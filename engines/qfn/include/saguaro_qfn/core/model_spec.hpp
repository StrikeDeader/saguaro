// engines/qfn/include/saguaro_qfn/core/model_spec.hpp - ModelSpec: the model's declaration to the shared host
// (ARCH 3: pure - from the artifact + the host facts, no allocation; MU-7's seat is the residency declaration
// below, the first field the shared host reads).
//
// MU-7 (ref/DESIGN-metal-unify.md P4 item 4; ref/PLAN-migration.md P4 item 4): the shared host stops
// allocating for a backend that owns its own residency.  A backend whose weights are mapped (the GGUF is
// mmapped by the backend itself, no device weight copies) and whose residency is its own (its decode window /
// arena owns the session state, the experts and the prompt buffers) declares it here, and the shared QFN host
// code then does no slot carve, no pinned host staging and no expert-cache sizing for that backend - the
// backend's own residency owns those bytes (see saguaro_qfn/core/host_residency.hpp for the branches that honour
// the declaration).
//
// CUDA and HIP never set the flag (their carve, staging and cache are the host's), so their behaviour is
// byte for byte what it was.  The Metal side sets it - where, and what the Mac build must still check, is
// listed in REPORT-mu-7-host-no-carve.md.  MU-6 (models/qfn's Model with CudaStep + MetalStep) grows this
// struct into the full declaration (shapes, state parts, describe()/bind()); until then this is its seat.
#pragma once

namespace strata::core {

struct ModelSpec {
    /// "weights mapped, own residency" (MU-7).  False (the default, and what CUDA/HIP never change): the
    /// shared host owns the session-state carve, the weight-upload pinned staging and the expert cache, as
    /// it always has.  True: the backend maps the weights and owns the residency - the shared host does no
    /// slot carve, no pinned host staging and no expert-cache sizing for it (the carve becomes untouched
    /// address space, the staging and the cache are not allocated, the prompt path takes no loan).
    bool weights_mapped_own_residency = false;
};

}  // namespace strata::core