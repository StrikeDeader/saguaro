// include/saguaro_qfn/core/multi_rows.hpp - S3 (d): counting the multi-token CPU-lane jobs, as pure logic so a
// CPU test can pin it (the batch_rows.hpp pattern).
//
// A verify window with 2+ rows (drafting on: the slot's token and its MTP proposal) routes both rows' experts;
// an expert BOTH rows route is one CPU job whose blob is read and unpacked ONCE for all its token rows
// (`s2_expert_*_rows_multi`, MAXT = 8; GLM measured 2 / 4 / 8 tokens at 1.33x / 1.74x / 3.5x one).  The
// engine's counters (ExpertDispatch::multi_groups / multi_rows) ride this count: `rows - groups` is the blob
// reads the 2+-row steps saved, and the INFO line says how often that happens on this card with drafting on.
#pragma once

#include <cstdint>

namespace strata::core {

struct MultiRowCount {
    long long groups = 0;   // jobs with 2+ token rows
    long long rows = 0;     // their total token rows
};

/// Count the multi-token jobs among `njobs` pool jobs (`ExpertJobMulti`, or a test's stand-in) by their token
/// count `nt` (read at run time, before the batch's job slots are reset).  A job with nt < 2 is a plain
/// single-token read: not counted.
template <class Job>
inline MultiRowCount count_multi_jobs(const Job* jobs, int njobs) {
    MultiRowCount c;
    for (int j = 0; j < njobs; ++j)
        if (jobs[j].nt >= 2) {
            ++c.groups;
            c.rows += jobs[j].nt;
        }
    return c;
}

}  // namespace strata::core
