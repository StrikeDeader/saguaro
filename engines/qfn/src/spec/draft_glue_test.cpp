// src/spec/draft_glue_test.cpp - P4 item 1's first unit: the drafting glue moved out of generate.cpp
// (include/saguaro_qfn/spec/draft_glue.hpp - the map's R04 df2_vram_note and R11's chain_tail / extra_sources_*).
// CPU only: no model, no GPU, no device.  The bodies moved verbatim, so the test pins the moved behaviour.
#include "saguaro_qfn/spec/draft_glue.hpp"

#include "saguaro_qfn/core/compiled_geo.hpp"   // geo::kQwen4, the load-time shape flag df2_vram_note reads
#include "saguaro_qfn/spec/draft_source.hpp"   // extra_draft_sources()'s registry

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace strata::spec;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}

/// A recording extra draft source: every reset()/append() the glue forwards lands here.
class RecordingSource final : public DraftSource {
public:
    const char* name() const override { return "recording"; }
    void reset() override { ++resets; }
    void append(const int32_t* tokens, size_t n) override {
        ++appends;
        total += n;
        for (size_t i = 0; i < n; ++i) last.push_back(tokens[i]);
    }
    int propose(const int32_t*, int, int, int, int32_t*, int* match) override {
        *match = 0;
        return 0;
    }
    int resets = 0;
    int appends = 0;
    size_t total = 0;
    std::vector<int32_t> last;
};
}  // namespace

int main() {
    {   // chain_tail: the history's last tokens (at most 64 - n_pending) with the pending drafts after them
        SuffixDrafter sfx(1, 8, 1 << 12);
        const int32_t hist[] = {10, 11, 12, 13, 14, 15, 16, 17};
        sfx.append(hist, sizeof hist / sizeof hist[0]);
        const int32_t pending[] = {90, 91};
        std::vector<int32_t> tail;
        const int n = chain_tail(sfx, pending, 2, tail);
        check(n == 10, "chain_tail returns history tail + pending drafts");
        const int32_t want[] = {10, 11, 12, 13, 14, 15, 16, 17, 90, 91};
        check(tail.size() == 10 && std::memcmp(tail.data(), want, sizeof want) == 0,
              "chain_tail is the whole history then the pending drafts");
    }
    {   // chain_tail: the 64-token cap - the pending drafts are kept, the history gives up the room
        SuffixDrafter sfx(1, 8, 1 << 16);
        std::vector<int32_t> hist(100);
        for (size_t i = 0; i < hist.size(); ++i) hist[i] = (int32_t) (i + 1);
        sfx.append(hist.data(), hist.size());
        const int32_t pending[] = {90, 91, 92, 93};
        std::vector<int32_t> tail;
        const int n = chain_tail(sfx, pending, 4, tail);
        check(n == 64, "chain_tail caps the tail at 64 tokens");
        check(tail.size() == 64 && tail[0] == 41 && tail[59] == 100 && tail[60] == 90 && tail[63] == 93,
              "chain_tail keeps the last 60 history tokens and all four drafts");
    }
    {   // chain_tail: no history, only the pending drafts
        SuffixDrafter sfx(1, 8, 1 << 12);
        const int32_t pending[] = {7};
        std::vector<int32_t> tail;
        const int n = chain_tail(sfx, pending, 1, tail);
        check(n == 1 && tail.size() == 1 && tail[0] == 7, "chain_tail over an empty history is the drafts alone");
    }
    {   // extra_sources_reset / extra_sources_append: every registered source sees them
        auto rec = std::make_unique<RecordingSource>();
        RecordingSource* raw = rec.get();
        extra_draft_sources().push_back(std::move(rec));
        extra_sources_reset();
        check(raw->resets == 1, "extra_sources_reset reaches the registered source");
        const int32_t toks[] = {1, 2, 3};
        extra_sources_append(toks, 3);
        check(raw->appends == 1 && raw->total == 3 && raw->last.size() == 3 && raw->last[2] == 3,
              "extra_sources_append forwards the tokens to the registered source");
    }
    {   // df2_vram_note: the refusal's shape on both shapes (geo::kQwen4 is the load-time flag; restored here)
        const bool saved = strata::geo::kQwen4;
        strata::geo::kQwen4 = false;
        const std::string flash = df2_vram_note("no draft head");
        check(flash.rfind("saguaro generate: --draft dflash2: no draft head. ", 0) == 0,
              "df2_vram_note leads with the drafter's error");
        check(flash.find("1.2 GiB of VRAM") != std::string::npos &&
                  flash.find("--vram-reserve-mib 1900") != std::string::npos &&
                  flash.find("The MTP drafts instead.") != std::string::npos,
              "df2_vram_note's Flash-Next arm carries the VRAM figures and the fallback");
        strata::geo::kQwen4 = true;
        const std::string qwen = df2_vram_note("no draft head");
        check(qwen.find("The Qwen4 DFlash2 drafter is smaller") != std::string::npos &&
                  qwen.find("The MTP drafts instead.") != std::string::npos,
              "df2_vram_note's Qwen4 arm carries the smaller drafter's figures and the fallback");
        strata::geo::kQwen4 = saved;
    }
    if (g_fail == 0) std::printf("draft_glue_test: OK\n");
    return g_fail == 0 ? 0 : 1;
}