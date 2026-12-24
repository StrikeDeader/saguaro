// include/saguaro_qfn/model/control_vectors.hpp - the control vector's GGUF loader that lived in generate.cpp's
// main() (P4 item 1's eleventh unit, PLAN-p4-unit-11: the map's M11's leaf, R24 - load_control_vectors).
//
// Moved from engines/qfn/src/program/generate.cpp.  generate.cpp includes this and calls through.  The loader is
// the host's GGUF file reads plus the one strata::kernels::cvec_upload call the moved body carries (the tables'
// upload, as before) - no device read of its own - so the move is behaviour-identical.
//
// The moved function took generate.cpp's file-local Options by reference; the explicit state struct below carries
// the five Options fields its body reads by reference (the map's section 4; the unit-3 GroupPolicy precedent -
// Options is generate.cpp's file-local type), so the references see every later write, as the parameter did.  The
// body's statements, order and arguments are the moved ones; only the o. reads go through the struct (REPORT-
// p4-unit-11.md lists every rewritten line).
#pragma once

#include "saguaro_qfn/core/geometry.hpp"   // strata::core::ModelGeometry: the layer count / dims the loader bounds-checks

#include <cstdint>   // uint64_t (the digest)
#include <string>    // std::string (summary, err, the file paths)
#include <utility>   // std::pair (cvec_files' path + scale)
#include <vector>    // std::vector (cvec_files)

namespace strata::model {

/// The explicit state for the moved control-vector loader: the five Options fields its body reads - the files
/// (each a path + a scale), the layer range, the mode and the single layer.  Built in main() from the same
/// Options fields the const Options& parameter gave; the references see every later write, as it did.
struct CvecState {
    const std::vector<std::pair<std::string, float>>& cvec_files;   ///< Options o.cvec_files: each loaded vector's path + its scale
    const int& cvec_first;   ///< Options o.cvec_first: the first steered layer (llama.cpp's default: 1)
    const int& cvec_last;    ///< Options o.cvec_last: the last steered layer (default: the last layer)
    const int& cvec_mode;    ///< Options o.cvec_mode: 0 = project, 1 = add (llama.cpp's default)
    const int& cvec_single;  ///< Options o.cvec_single: --cvec-dir single:L (project mode): layer L's direction everywhere
};

// --control-vector-scaled: llama.cpp's `common_control_vector_load` (every file's `direction.<l>` times its scale,
// summed; layer 0 has none) and `llama_adapter_cvec::apply` with the projection-mode patch (project: the unit
// direction and its norm as the scale), into the tables `cvec_upload` takes.  `summary` is what INFO reports;
// `digest` identifies the uploaded tables, mode and range exactly (a session file is bound to it).
bool load_control_vectors(const CvecState& st, const strata::core::ModelGeometry& g, std::string& summary,
                          uint64_t& digest, std::string& err);

}  // namespace strata::model