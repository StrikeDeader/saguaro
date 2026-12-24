// include/saguaro/core/glm_win_merge.hpp - S3 (d): counting the GLM CPU lane's MERGED window rows, as pure logic
// so a CPU test can pin it (the mtp_rows.hpp pattern).  The counts ride win_cpu_merged (the merged verify
// window: distinct experts computed once for all the tokens that route them) and the INFO line the driver
// prints beside the "glm stat:" one.
//
// **WHY.** A verify window on 2+ rows (drafting on: the slot's token and its MTP drafts, up to kWinMax tokens)
// routes each row's experts; an expert SEVERAL rows route is computed ONCE with a rows kernel - its blob read
// and unpacked once for all its token rows.  That is the survey's lever (docs/S3-9070-CPU-LANE.md (d): GLM
// measured 2 / 4 / 8 tokens at 1.33x / 1.74x / 3.5x one), but nothing said HOW often a merged read happens on
// this card with drafting on. `rows - groups` is the blob reads the 2+-token steps saved.
//
// **THE MTP LANE.** The draft (NextN) layer was kept off the CPU lane (fast_cpu_lane_setup skipped it), so its
// misses always streamed.  SAGUARO_GLM_MTP_LANE=1 (off by default) lets it take the lane too; the lane's
// draft-layer entries count into FastStats::mtp_lane, so the INFO line can say whether the draft layer's
// lane work is worth what it costs.
#pragma once

#include <cstdint>

namespace maya::core {

struct GlmWinMerge {
    long long groups = 0;   // distinct experts with 2+ token rows
    long long rows = 0;     // their total token rows
    long long saved() const { return rows - groups; }   // the blob reads the 2+-row steps saved
};

/// Count the merged rows over a window layer's distinct experts: `u_n[u]` entries (token rows) each
/// (win_cpu_merged builds exactly this table before splitting the experts into its halves).
inline GlmWinMerge count_win_merge(const int* u_n, int nu) {
    GlmWinMerge c;
    for (int u = 0; u < nu; ++u)
        if (u_n[u] >= 2) {
            ++c.groups;
            c.rows += u_n[u];
        }
    return c;
}

}  // namespace maya::core
