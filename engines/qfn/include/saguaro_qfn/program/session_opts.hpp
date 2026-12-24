// include/saguaro_qfn/program/session_opts.hpp - --session-dir-gib's value (header-only, CPU): "auto" gets its own value,
// and 0 means off - no saves to disk at all (the session folder is not opened, nothing is written at turns,
// evictions or exit).  Pure host code: no CUDA.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace strata::program {

/// --session-dir-gib's "auto": no set size, the disk alone decides (SessionDir's max_bytes 0).  Not 0: 0 is off.
inline constexpr int64_t kSessionDirGibAuto = -1;

/// --session-dir-gib's value: "auto" -> kSessionDirGibAuto; "0" -> 0 (off: conversations live in RAM only);
/// anything else the cap in GiB, clamped to at least 1 (as before: a number below 1 - or not a number - stays 1).
inline int64_t session_dir_gib_parse(const std::string& v) {
    if (v == "auto") return kSessionDirGibAuto;
    if (v == "0") return 0;
    return std::max<int64_t>(1, std::atoll(v.c_str()));
}

} // namespace strata::program