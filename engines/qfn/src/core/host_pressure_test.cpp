// src/core/host_pressure_test.cpp - PLAN-bl31 (QEngine survey idea 2, part 2): the staged host-RAM pressure
// response's pure half - the stage decision (include/saguaro_qfn/core/host_pressure.hpp) - and, below, the stage
// ACTIONS that run on a CPU-only cache where the cache class allows (the conversation cache's hold and
// oldest-on-disk drop, the PLE row cache's shrink).  The expert tier's stage-4 relief needs a pinned
// complement (cudaHostAlloc, a device sync): that half is the manager's card test, not this module.
//
// Synthetic samples only: no /proc is read here (the readers take paths, and the decision takes structs).
// CPU only, no model, no GPU.  Run: ./host_pressure_test   (exit 77: no direct reads on this box - the PLE
// arm skips; the decision and cache arms still ran, and still fail the module on any check of their own)
#include "saguaro_qfn/core/host_pressure.hpp"
#include "saguaro_qfn/core/conversation_cache.hpp"
#include "saguaro_qfn/ngram/ple_reader.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace strata::core;
namespace hp = strata::core::host_pressure;
namespace ng = strata::ngram;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
constexpr uint64_t G = 1ull << 30;

hp::PressureSample calm_sample() {
    hp::PressureSample s;
    s.psi_some10 = 0.0;              // the kernel reports, and reports calm
    s.available = 64 * G;            // room to spare
    s.pswpin = 1000;                 // a level that sits there (a past storm's residue, P125y c3)
    s.pswpin_prev = 1000;            // ... and does not rise
    return s;
}
hp::PressureSample psi_sample(double avg10) {
    hp::PressureSample s = calm_sample();
    s.psi_some10 = avg10;
    return s;
}
hp::PressureSample low_ram_sample(uint64_t available) {
    hp::PressureSample s = calm_sample();
    s.available = available;
    return s;
}
hp::PressureSample swapin_sample(uint64_t now, uint64_t prev) {
    hp::PressureSample s = calm_sample();
    s.pswpin = now;
    s.pswpin_prev = prev;
    return s;
}
std::string write_temp(const std::string& name, const std::string& text) {
    const std::filesystem::path p = std::filesystem::temp_directory_path() / name;
    std::ofstream f(p, std::ios::binary);
    f << text;
    f.close();
    return p.string();
}
// A parked image, the shape conversation_cache_test uses: a few tokens and a little running state.
SavedConversation image(std::initializer_list<int32_t> ids) {
    SavedConversation s;
    s.live.ids = ids;
    s.live.gdn.resize(64, 7);
    s.cvec = true;
    return s;
}
// A synthetic PLE table for the shrink arm: ple_reader_test's own shape - a 192-byte header (the real shard's
// data offset, so rows are misaligned the same way) and rows that encode their own index.
constexpr uint64_t PLE_HEADER = 192;
bool write_ple_table(const std::string& path, uint32_t rows, uint32_t rb) {
    std::ofstream f(path, std::ios::binary);
    std::vector<uint8_t> head(PLE_HEADER, 0xAB);
    f.write((const char*) head.data(), (std::streamsize) head.size());
    std::vector<uint8_t> r(rb);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t b = 0; b < rb; ++b) r[b] = (uint8_t) ((i * 2654435761u + b * 97u) >> 7);
        std::memcpy(r.data(), &i, 4);
        f.write((const char*) r.data(), rb);
    }
    return (bool) f;
}
}  // namespace

int main() {
    // ---- the bars: each signal on its own, unknown is not pressure ------------------------------
    {
        check(!hp::pressure_now(calm_sample()), "a calm host with every signal readable is not under pressure");
        check(hp::pressure_now(psi_sample(10.1)), "some avg10 over the bar (10) is pressure");
        check(!hp::pressure_now(psi_sample(10.0)), "the bar itself is not over it (the rule is > 10)");
        check(!hp::pressure_now(psi_sample(9.9)), "stalls under the bar are not pressure on their own");
        check(hp::pressure_now(low_ram_sample(2 * G - 1)), "MemAvailable under 2 GiB is pressure");
        check(!hp::pressure_now(low_ram_sample(2 * G)), "MemAvailable AT the 2 GiB floor is not under it");
        check(!hp::pressure_now(low_ram_sample(3 * G)), "room above the floor is not pressure");
        check(hp::pressure_now(swapin_sample(1000 + hp::kSwapinBarPages, 1000)),
              "pswpin rising by the bar (256 pages per 1 Hz sample) is pressure");
        check(!hp::pressure_now(swapin_sample(1000 + hp::kSwapinBarPages - 1, 1000)),
              "a rise one page under the bar is not pressure");
        check(!hp::pressure_now(swapin_sample(1001, 1000)),
              "a lone swapped-in page is noise, not pressure (PLAN-ple-disk-stalls item 3: the 12-07 incident was +1)");
        check(!hp::pressure_now(swapin_sample(1000, 1000)), "pswpin that only sits there is not (P125y c3)");
        check(!hp::pressure_now(swapin_sample(999, 1000)), "pswpin falling is not pressure");
        {
            hp::PressureSample s;   // every signal unreadable: unknown is not pressure, never zero
            check(!hp::pressure_now(s), "an all-unknown sample is not pressure");
            check(hp::pressure_stage(s, 0, 0.0) == 0 && hp::pressure_stage(s, 2, 0.0) == 2,
                  "an all-unknown sample holds the stage");
        }
        // one hot signal among calm ones is enough
        {
            hp::PressureSample s = calm_sample();
            s.available = 1 * G;
            check(hp::pressure_now(s), "low MemAvailable alone enters, with PSI and swap calm");
        }
        // PLAN-slot-takeover-stall's question, pinned: the 12-07 "RAM pressure stage 1/2" lines on a box
        // with 146 GiB free - which signal can fire there?  MemAvailable cannot (the floor is 2 GiB); it
        // is PSI over the bar or a pswpin that rises over its bar (256 pages between two 1 Hz samples -
        // PLAN-ple-disk-stalls item 3: one page is the box breathing, not pressure).  Session saves'
        // page-cache churn reaches the rule only through PSI (writeback and reclaim stalls count as memory
        // stalls), never through the box's free RAM.
        {
            hp::PressureSample big = calm_sample();
            big.available = 146 * G;
            check(!hp::pressure_now(big), "146 GiB available, PSI calm, swap flat: no pressure");
            check(hp::pressure_stage(big, 0, 0.0) == 0, "the calm big-RAM sample holds stage 0");
            hp::PressureSample big_psi = big;
            big_psi.psi_some10 = 10.5;
            check(hp::pressure_now(big_psi), "146 GiB available but memory stalls over the bar: pressure - the "
                                             "churn's route into the rule");
            check(hp::pressure_stage(big_psi, 0, 0.0) == 1, "and it enters stage 1 like any pressure sample");
            hp::PressureSample big_swap = big;
            big_swap.pswpin = 12345;
            big_swap.pswpin_prev = 12344;
            check(!hp::pressure_now(big_swap), "146 GiB available and ONE swapped-in page since the last "
                                              "sample: no pressure - one page is the box breathing "
                                              "(PLAN-ple-disk-stalls item 3, the bar's own reason)");
            big_swap.pswpin = 12344 + hp::kSwapinBarPages;
            check(hp::pressure_now(big_swap), "146 GiB available and the bar's rise (256 pages a sample) "
                                             "since the last sample: pressure - the rate is the signal, "
                                             "not the level");
        }
    }

    // ---- enter: a pressure sample enters ONE stage (the monitor runs at 1 Hz) -------------------
    {
        const hp::PressureSample hot = psi_sample(25.0);
        check(hp::pressure_stage(hot, 0, 0.0) == 1, "a pressure sample from calm enters stage 1");
        check(hp::pressure_stage(hot, 1, 0.0) == 2, "the next pressure sample enters stage 2");
        check(hp::pressure_stage(hot, 3, 0.0) == 4, "stage 3 enters stage 4");
        check(hp::pressure_stage(hot, 4, 0.0) == 4, "stage 4 holds at the top (the ladder's cap)");
        check(hp::pressure_stage(hot, 9, 0.0) == 4, "a previous stage above the cap is clamped into it first");
        check(hp::pressure_stage(calm_sample(), -2, 0.0) == 0, "a previous stage below 0 is clamped into it first");
    }

    // ---- hold: sustained pressure climbs to 4 and stays there ----------------------------------
    {
        int stage = 0;
        for (int i = 0; i < 10; ++i) stage = hp::pressure_stage(psi_sample(30.0), stage, 0.0);
        check(stage == hp::kMaxStage, "ten pressure samples in a row climb to the top stage and hold");
    }

    // ---- recover one stage per 30 s of calm ----------------------------------------------------
    {
        const hp::PressureSample calm = calm_sample();
        check(hp::pressure_stage(calm, 4, 0.0) == 4, "calm for no time at all holds the stage");
        check(hp::pressure_stage(calm, 4, 29.9) == 4, "calm just under 30 s holds the stage");
        check(hp::pressure_stage(calm, 4, 30.0) == 3, "30 s of calm backs off exactly one stage");
        check(hp::pressure_stage(calm, 3, 30.0) == 2 && hp::pressure_stage(calm, 2, 30.0) == 1,
              "each further 30 s of calm backs off one more");
        check(hp::pressure_stage(calm, 1, 30.0) == 0, "the last stage backs off to calm");
        check(hp::pressure_stage(calm, 0, 30.0) == 0, "calm never goes below 0");
        check(hp::pressure_stage(calm, 0, 10000.0) == 0, "a long calm stays at 0");
        // the caller's contract: the calm clock restarts on every change, so one stage per 30 s holds.
        // Drive it the way the monitor thread does: calm_s is measured from the last change or pressure.
        {
            int stage = 0;
            double calm_s = 0.0;
            const hp::PressureSample hot = psi_sample(30.0);
            for (int t = 0; t < 225; ++t) {   // 100 s of pressure, then 125 s of calm
                calm_s += 1.0;
                const bool pressured = t < 100;
                const int next = hp::pressure_stage(pressured ? hot : calm, stage, calm_s);
                if (next != stage || pressured) calm_s = 0.0;   // (the monitor restarts the clock on a change or a pressure sample)
                stage = next;
            }
            check(stage == 0, "driven as the monitor drives it (100 s of pressure, 125 s of calm): the stage "
                              "climbed to 4 and the calm backed all four off (one per 30 s)");
        }
        {
            int stage = 0;
            double calm_s = 0.0;
            const hp::PressureSample hot = psi_sample(30.0);
            for (int t = 0; t < 200; ++t) {   // 100 s of pressure, then 100 s of calm
                calm_s += 1.0;
                const bool pressured = t < 100;
                const int next = hp::pressure_stage(pressured ? hot : calm, stage, calm_s);
                if (next != stage || pressured) calm_s = 0.0;
                stage = next;
            }
            check(stage == 1, "100 s of pressure then 100 s of calm: four up, three back (the fourth 30 s "
                              "of calm had not come: 100 / 30 = 3 whole stages)");
        }
    }

    // ---- no /proc/pressure (WSL, old kernels): the PSI term drops out --------------------------
    {
        hp::PressureSample no_psi = calm_sample();
        no_psi.psi_some10 = std::nullopt;   // the file is not there: unknown, not zero
        no_psi.pswpin = std::nullopt;       // ... and /proc/vmstat unreadable too: MemAvailable decides alone
        no_psi.pswpin_prev = std::nullopt;
        check(!hp::pressure_now(no_psi), "no PSI and no swap counter: a healthy MemAvailable is calm");
        check(hp::pressure_stage(no_psi, 0, 0.0) == 0, "no PSI: calm holds stage 0");
        hp::PressureSample short_ram = no_psi;
        short_ram.available = 512 * 1024 * 1024;
        check(hp::pressure_now(short_ram), "no PSI: MemAvailable under 2 GiB still enters");
        check(hp::pressure_stage(short_ram, 2, 0.0) == 3, "no PSI: the low-MemAvailable sample climbs the ladder");
        // PSI missing but /proc/vmstat there: the swap-in signal still decides (over the bar)
        hp::PressureSample no_psi_vmstat = no_psi;
        no_psi_vmstat.pswpin = 4999 + hp::kSwapinBarPages;
        no_psi_vmstat.pswpin_prev = 4999;
        check(hp::pressure_now(no_psi_vmstat), "no PSI: a pswpin rise over the bar still enters (the plan's signals are independent)");
    }

    // ---- read_pswpin: the /proc/vmstat reader ---------------------------------------------------
    {
        const std::string p1 = write_temp("host_pressure_test_vmstat_ok",
                                          "nr_free_pages 123\npgpgin 9\npswpin 4096\npswpout 77\n");
        const auto v = hp::read_pswpin(p1);
        check(v && *v == 4096, "read_pswpin takes the pswpin counter among the other lines");
        std::filesystem::remove(p1);
        const std::string p2 = write_temp("host_pressure_test_vmstat_none", "nr_free_pages 123\npswpout 77\n");
        check(!hp::read_pswpin(p2), "a kernel that does not export pswpin reads as unknown, not zero");
        std::filesystem::remove(p2);
        check(!hp::read_pswpin("/proc/pressure/memory/definitely-not-vmstat"), "a missing file reads as unknown");
        const std::string p3 = write_temp("host_pressure_test_vmstat_bad", "pswpin \npswpout 77\n");
        check(!hp::read_pswpin(p3), "a truncated pswpin line reads as unknown");
        std::filesystem::remove(p3);
        const std::string p4 = write_temp("host_pressure_test_vmstat_huge",
                                          "pswpin 99999999999999999999999999\n");
        check(!hp::read_pswpin(p4), "a pswpin that would wrap uint64 reads as unknown");
        std::filesystem::remove(p4);
        const std::string p5 = write_temp("host_pressure_test_vmstat_prefix", "pswpin_fast 5\npswpin 12\n");
        check(hp::read_pswpin(p5) && *hp::read_pswpin(p5) == 12, "a longer key sharing the prefix is not the counter");
        std::filesystem::remove(p5);
    }

    // ---- stage 1's hold on the conversation cache (the cache class allows: it is header-only, CPU) ----
    {
        ConversationCache cache(64 << 20, 4);
        check(cache.enabled() && !cache.hold_growth(), "the cache starts holding nothing");
        check(cache.put(image({1, 2, 3}), 0, 0.0), "a park lands while the hold is off");
        std::vector<ConversationKv> kv1(1);
        cache.retain(std::move(kv1), 100);
        check(cache.retained_tokens() == 100, "a retain lands while the hold is off");
        cache.set_hold_growth(true);
        check(cache.hold_growth(), "the hold is set (the pressure tick's stage 1)");
        check(!cache.put(image({4, 5, 6}), 0, 0.0), "stage 1: a park is refused while the hold stands");
        check(cache.size() == 1 && cache.bytes() > 0, "the refused park did not enter, and the held one stays");
        std::vector<ConversationKv> kv2(1);
        cache.retain(std::move(kv2), 200);
        check(cache.retained_tokens() == 100, "stage 1: a retain is refused while the hold stands (the old one stays)");
        cache.set_hold_growth(false);
        check(!cache.hold_growth(), "the hold lifts with the stage");
        check(cache.put(image({7, 8, 9}), 0, 0.0), "the hold lifted: parks land again");
        std::vector<ConversationKv> kv3(1);
        cache.retain(std::move(kv3), 300);
        check(cache.retained_tokens() == 300, "the hold lifted: retains land again");
    }

    // ---- stage 2's drop: the oldest on-disk park, the kept and the paused never (the cache class allows) ----
    {
        ConversationCache cache(64 << 20, 8);
        check(cache.put(image({1}), 0, 0.0, false), "park 1 (not on disk)");
        check(cache.put(image({2}), 0, 1.0, true), "park 2 (on disk)");
        check(cache.put(image({3}), 0, 2.0, true), "park 3 (on disk, newer)");
        SavedConversation pinned_img = image({4});
        ConversationCheckpoint cp;
        cp.pinned = true;
        cp.ids = {4};
        pinned_img.checkpoints.push_back(cp);
        check(cache.put(std::move(pinned_img), 0, 3.0, true), "park 4 (on disk, holds a pinned shared prefix)");
        // the stage-2 selector's shape, on the cache's own list (entries_of adds the folder's view and the
        // pause on top of it - both existing, tested code; the selection itself is this loop)
        const auto entries = cache.list();   // least recently active first
        check(entries.size() == 4, "all four parks are listed");
        uint64_t victim = 0;
        for (const auto& e : entries)
            if (e.on_disk && !e.keep) { victim = e.serial; break; }
        check(victim == entries[1].serial, "the oldest on-disk, not-kept entry is park 2 (park 1 is not on disk)");
        check(cache.drop(victim), "the victim drops");
        check(cache.size() == 3, "the cache holds three after the drop");
        bool saw_keep = false;
        for (const auto& e : cache.list())
            if (e.keep) saw_keep = true;
        check(saw_keep, "the pinned entry is marked kept");
        uint64_t kept_serial = 0;
        for (const auto& e : cache.list())
            if (e.keep) kept_serial = e.serial;
        check(!cache.drop(kept_serial), "drop refuses the kept (pinned) entry: stage 2 never takes it");
        // and with nothing on disk there is no victim: the serve loop's stage refuses (the sdir == nullptr
        // line) - here the selector simply finds none
        ConversationCache cache2(64 << 20, 4);
        cache2.put(image({9}), 0, 0.0, false);
        bool any = false;
        for (const auto& e : cache2.list())
            if (e.on_disk && !e.keep) any = true;
        check(!any, "a cache with no on-disk entry offers no victim (the stage is refused, nothing dropped)");
    }

    // ---- stage 3's shrink on the PLE row cache (the reader class allows: CPU and a temp file) ----
    {
        const std::string path =
            (std::filesystem::temp_directory_path() / "host_pressure_test_ple.table").string();
        constexpr uint32_t kRows = 20000, kRB = ng::ROW_BYTES;
        check(write_ple_table(path, kRows, kRB), "the synthetic table is written");
        for (bool threaded : {true, false}) {   // the worker-thread arm (the lock discipline) and the caller's arm
            ng::PleReader rd;
            std::string err;
            if (!rd.open(path, PLE_HEADER, kRows, 16, 100000, err, threaded)) {
                // no O_DIRECT here (a container's tmp, some filesystems): the arm skips, as ple_reader's own
                // stress test skips (77) - the decision and cache arms above already ran
                std::fprintf(stderr, "host_pressure_test: no direct reads here (%s); the PLE arm skips\n", err.c_str());
                std::filesystem::remove(path);
                return 77;
            }
            check(rd.cache_capacity() == 100000, "the row cache opens at its bound");
            uint32_t rows16[16];
            for (int i = 0; i < 16; ++i) rows16[i] = (uint32_t) (i * 997);
            std::vector<uint8_t> out((size_t) 16 * kRB);
            std::string err2;
            auto rd_ticket = rd.issue(rows16, 16, out.data());
            check(rd.collect(rd_ticket, err2), "the rows read before the shrink");
            check(rd.cache_size() == 16, "the reads filled the row cache");
            check(rd.shrink_cache(8192), "the shrink to 8192 rows takes");
            check(rd.cache_capacity() == 8192, "the bound is the new one");
            check(rd.cache_size() == 0, "the shrink cleared the cache");
            check(!rd.shrink_cache(8192), "shrinking to the same size is refused");
            check(!rd.shrink_cache(16384), "growing back is refused (the calm's refills are reads, not a grow)");
            // the bytes are the same after the shrink: a row the cache no longer holds is read from the file
            std::vector<uint8_t> out2((size_t) 16 * kRB);
            auto t2 = rd.issue(rows16, 16, out2.data());
            check(rd.collect(t2, err2), "the rows read after the shrink");
            check(out == out2, "the shrink changed no byte: the same rows come back");
            check(rd.cache_size() == 16, "the reads refilled the shrunk cache up to its new bound");
            rd.close();
        }
        std::filesystem::remove(path);
    }

    std::printf("host_pressure_test: %d checks passed\n", checks);
    return 0;
}