// gl-pictures-141 step 1: the family's seat adapter over the external vision program - the lifecycle
// (the lazy start at the first encode, the READY width check, the ENC round trip, QUIT), the answer file
// (one SVE1 record per picture), the refusals (a missing program or mmproj, a width mismatch, a non-IMG1
// blob), a program that dies and is started again (QFN's restart), and the seat's facts (the loan is the
// planner's figure - kVisionLoanEstimate pinned here so the two cannot drift; the cap is the family's).
// (gl-pictures-141 step 5) R1's order's place - where the next encode runs, from the facts at that moment -
// and the program's backend's flip (set_gpu; a program at the other backend is started fresh).
// The program is a fake (tests/fake_vision_reader.cpp): deterministic records, no mtmd, no mmproj, no
// device - the lifecycle is what this test checks (the plan's "CPU tests"; GL1.5's synthetic-tower pattern).
#include "glimmer/vision/glm_tower.hpp"

#include "glimmer/glm_place.hpp"   // kVisionLoanEstimate: the loan the planner counts (the tower's peak is pinned against it)
#include "glimmer/vision/glm_vision.hpp"   // sve1_read, Limits

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace glimmer::vision;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                   \
    do {                                                                \
        ++g_checks;                                                     \
        if (!(c)) {                                                     \
            ++g_fail;                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);   \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
        }                                                               \
    } while (0)

#ifndef FAKE_VISION_READER
#error "FAKE_VISION_READER must name the fake program's path (the CMake target's file)"
#endif

namespace {

// a file under the build directory (the test's working directory), removed at the end
std::vector<std::string> g_paths;

std::string tmp_path(const char* what) {
    static int n = 0;
    const std::string p = std::string("glm_tower_test-") + what + "-" + std::to_string(++n) + ".bin";
    g_paths.push_back(p);
    return p;
}

void write_file(const std::string& path, const void* data, size_t bytes) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    CHECK(f != nullptr, "cannot open %s", path.c_str());
    if (f == nullptr) return;
    if (bytes && std::fwrite(data, 1, bytes, f) != bytes) CHECK(false, "short write to %s", path.c_str());
    std::fclose(f);
}

bool file_exists(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f) {
        std::fclose(f);
        return true;
    }
    return false;
}

// an IMG1 blob of `n` pictures of the same size (serve/img1.py's layout, written by hand here -
// glm_vision_test's pattern)
std::string make_blob(int n, int w, int h, int seed) {
    const std::string path = tmp_path("img1");
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return path;
    const char magic[4] = {'I', 'M', 'G', '1'};
    std::fwrite(magic, 1, 4, f);
    const int32_t count = n;
    std::fwrite(&count, sizeof(count), 1, f);
    std::vector<uint8_t> px(static_cast<size_t>(w) * h * 3);
    for (size_t i = 0; i < px.size(); ++i) px[i] = static_cast<uint8_t>((i * 37 + seed * 11) & 0xFF);
    for (int i = 0; i < n; ++i) {
        const int64_t start = (i == 0) ? 5 : -1;
        std::fwrite(&start, sizeof(start), 1, f);
        const int32_t ww = w, hh = h;
        std::fwrite(&ww, sizeof(ww), 1, f);
        std::fwrite(&hh, sizeof(hh), 1, f);
        std::fwrite(px.data(), 1, px.size(), f);
    }
    std::fclose(f);
    return path;
}

GlimmerTower::Config base_cfg(const std::string& mmproj, uint64_t n_embd = 8) {
    GlimmerTower::Config c;
    c.exe = FAKE_VISION_READER;
    c.mmproj = mmproj;
    c.n_embd = n_embd;
    return c;
}

}  // namespace

int main() {
    const std::string mmproj = tmp_path("mmproj");
    write_file(mmproj, "not a real mmproj - the fake never reads it", 42);

    // ---- the constructor's refusals (nothing is started: Q9) ------------------------------------------------
    {
        bool threw = false;
        try {
            GlimmerTower::Config c = base_cfg(mmproj);
            c.exe.clear();
            GlimmerTower t(c);
        } catch (const std::exception& e) {
            threw = true;
            CHECK(std::string(e.what()).find("--vision-exe") != std::string::npos,
                  "the missing program is named by the host's flag: %s", e.what());
        }
        CHECK(threw, "an empty program path refuses the tower");
    }
    {
        bool threw = false;
        try {
            GlimmerTower::Config c = base_cfg(mmproj);
            c.exe = "/nonexistent/vision-glimmer";
            GlimmerTower t(c);
        } catch (const std::exception& e) {
            threw = true;
            CHECK(std::string(e.what()).find("is not a file") != std::string::npos, "the bad path is named: %s",
                  e.what());
        }
        CHECK(threw, "a program that is not a file refuses the tower");
    }
    {
        bool threw = false;
        try {
            GlimmerTower::Config c = base_cfg("/nonexistent/mmproj.gguf");
            GlimmerTower t(c);
        } catch (const std::exception& e) {
            threw = true;
            CHECK(std::string(e.what()).find("mmproj") != std::string::npos, "the bad mmproj is named: %s",
                  e.what());
        }
        CHECK(threw, "an mmproj that is not a file refuses the tower");
    }

    // ---- the seat's facts --------------------------------------------------------------------------------
    {
        GlimmerTower t(base_cfg(mmproj));
        CHECK(t.peak_bytes() == saguaro::model::glimmer::kVisionLoanEstimate,
              "the tower's loan is the planner's figure (glm_place.hpp's kVisionLoanEstimate)");
        CHECK(t.tokens_per_picture() == Limits::tokens_per_picture && Limits::tokens_per_picture == 4096,
              "the cap is the family's 4,096");
        CHECK(!t.on_gpu(), "the program's backend defaults to the CPU (step 5's place tells it otherwise)");
    }

    // ---- the cold encode: the lazy start, the READY handshake, the ENC round trip, the answer --------------
    {
        GlimmerTower t(base_cfg(mmproj));
        const std::string blob = make_blob(2, 4, 4, 3);
        const std::string out = tmp_path("out");
        std::string err;
        CHECK(t.encode(blob, out, err), "the cold encode runs: %s", err.c_str());
        std::vector<Sve1Record> recs;
        CHECK(sve1_read(out, recs, err), "the answer reads: %s", err.c_str());
        CHECK(recs.size() == 2, "one record per picture (%d)", (int) recs.size());
        if (recs.size() == 2) {
            for (int i = 0; i < 2; ++i) {
                CHECK(recs[i].n_tokens == 4 && recs[i].nx == 2 && recs[i].ny == 2 && recs[i].n_embd == 8,
                      "record %d's shape is the fake's (4 tokens, 2 x 2, width 8)", i);
                bool rows_ok = recs[i].rows.size() == 4 * 8;
                for (size_t ok = rows_ok, t = 0; ok && t < 4; ++t)
                    for (int j = 0; j < 8; ++j)
                        ok = recs[i].rows[t * 8 + j] == (float) (i * 1000 + t * 10 + j);
                CHECK(rows_ok, "record %d's rows are the fake's deterministic fold", i);
            }
        }
        // the same tower encodes again: the program lives between encodes (one start, many encodes)
        const std::string out2 = tmp_path("out2");
        CHECK(t.encode(make_blob(1, 8, 8, 7), out2, err), "the second encode runs on the same program: %s",
              err.c_str());
        std::vector<Sve1Record> recs2;
        CHECK(sve1_read(out2, recs2, err) && recs2.size() == 1, "and answers");
    }

    // ---- the READY width check: the program's width is the model's embedding width --------------------------
    {
        GlimmerTower t(base_cfg(mmproj, 16));   // the fake says 8; the model would be 16
        std::string err;
        CHECK(!t.encode(make_blob(1, 4, 4, 1), tmp_path("out3"), err), "a width mismatch refuses the encode");
        CHECK(err.find("embedding width") != std::string::npos, "and names the widths: %s", err.c_str());
    }

    // ---- a blob that is not IMG1: the program's refusal words reach the caller ------------------------------
    {
        GlimmerTower t(base_cfg(mmproj));
        const std::string bad = tmp_path("bad");
        write_file(bad, "NOPE", 4);
        std::string err;
        CHECK(!t.encode(bad, tmp_path("out4"), err), "a non-IMG1 blob is refused");
        CHECK(err.find("not IMG1") != std::string::npos, "with the program's words: %s", err.c_str());
        // the program lives: the next encode tries again
        CHECK(t.encode(make_blob(1, 4, 4, 2), tmp_path("out5"), err), "and the next encode runs: %s", err.c_str());
    }

    // ---- a program that dies: said so by name, and started again at the next encode (QFN's restart) ---------
    {
        GlimmerTower t(base_cfg(mmproj));
        const std::string die = tmp_path("die");
        write_file(die, "DIE\nnot IMG1 at all", 18);
        std::string err;
        CHECK(!t.encode(die, tmp_path("out6"), err), "the dying program's encode fails");
        CHECK(err.find("ended") != std::string::npos, "and says the program ended: %s", err.c_str());
        CHECK(t.encode(make_blob(1, 4, 4, 5), tmp_path("out7"), err), "the next encode starts a fresh program: %s",
              err.c_str());
    }

    // ---- (gl-pictures-141 step 5) R1's order's place and the backend's flip ---------------------------------
    // The tower answers where the next encode should run from the facts at that moment (the loop's
    // pic_place gathers them), and set_gpu tells the program's backend - a program at the other backend is
    // started fresh at the next encode (Q9's place is per encode; QFN's restart).  The fake ignores --gpu:
    // the flip's observable here is that the encode runs and on_gpu() reports the backend it was told at.
    {
        GlimmerTower t(base_cfg(mmproj));
        using Facts = saguaro::model::vision::PlaceFacts;
        using Plan = saguaro::model::vision::PlacePlan;
        const uint64_t loan = t.peak_bytes();
        CHECK(loan == saguaro::model::glimmer::kVisionLoanEstimate && loan > 0, "the loan is the plan's figure");

        const uint64_t need = loan + 42;   // (and the weights: the mmproj's bytes)
        Facts f;   // the free VRAM covering the loan and the weights: the GPU, nothing parked
        f.loan = loan;
        f.free_vram = need;
        Plan p = t.place(f);
        CHECK(p.gpu && p.park_bytes == 0, "the free VRAM covering the loan: the GPU, nothing parked");

        f.free_vram = need / 2;   // the loan not fitting: the K/V park makes the room, then the encode
        f.parkable = need;
        f.host_ram = need;
        p = t.place(f);
        CHECK(p.gpu && p.park_bytes == need - need / 2,
              "the loan not fitting: the park then the encode (the room is the shortfall)");

        f.parkable = need / 2 - 1;   // the park cannot make the room
        p = t.place(f);
        CHECK(!p.gpu && p.park_bytes == 0, "no room to park: the CPU");

        f.parkable = need;
        f.host_ram = need / 2 - 1;   // the host RAM short of the park's room (the CPU encode's own cost)
        p = t.place(f);
        CHECK(!p.gpu, "the host RAM short of the park's room: the CPU");

        f.free_vram = 0;   // a CPU host (no device): the park's room is the only road to a card
        f.parkable = need;
        f.host_ram = need;
        p = t.place(f);
        CHECK(p.gpu && p.park_bytes == need, "no free VRAM at all: the whole loan is the park's room");

        f.free_vram = loan;   // the loan alone is not enough: the program holds the weights as well
        p = t.place(f);
        CHECK(p.gpu && p.park_bytes == 42, "the weights' room is parked too (%llu)", (unsigned long long) p.park_bytes);

        // the backend's flip: told a card, the encode runs and reports it; told the CPU, the program is
        // started fresh at the other backend and the encode reports that (Q9's per-encode place)
        std::string err;
        t.set_gpu(true);
        CHECK(t.encode(make_blob(1, 4, 4, 9), tmp_path("out-gpu"), err), "the card-told encode runs: %s", err.c_str());
        CHECK(t.on_gpu(), "the encode ran where it was told (a card)");
        f.free_vram = 0;   // a program that runs on the card holds its room already
        p = t.place(f);
        CHECK(p.gpu && p.park_bytes == 0, "the running program's room is not asked for twice");
        t.release();
        p = t.place(f);
        CHECK(p.gpu && p.park_bytes == need, "released: the whole room again");
        t.set_gpu(false);
        CHECK(t.encode(make_blob(1, 4, 4, 10), tmp_path("out-cpu"), err), "the CPU-told encode runs: %s", err.c_str());
        CHECK(!t.on_gpu(), "and the program restarted at the other backend (Q9's per-encode place)");
    }

#if !defined(_WIN32)
    // ---- the program sees one card: the one the host names, by this process's own list ------------------------
    {
        const std::string log = tmp_path("env");
        setenv("FAKE_VISION_ENV", log.c_str(), 1);
        auto sees = [&](const char* cuda, const char* hip, int dev, bool gpu) {
            cuda ? setenv("CUDA_VISIBLE_DEVICES", cuda, 1) : unsetenv("CUDA_VISIBLE_DEVICES");
            hip ? setenv("HIP_VISIBLE_DEVICES", hip, 1) : unsetenv("HIP_VISIBLE_DEVICES");
            GlimmerTower t(base_cfg(mmproj));
            t.set_device(dev);
            t.set_gpu(gpu);
            std::string err;
            CHECK(t.encode(make_blob(1, 4, 4, 13), tmp_path("out-env"), err), "the encode runs: %s", err.c_str());
            char got[64] = {0};
            if (std::FILE* f = std::fopen(log.c_str(), "rb")) {
                if (std::fread(got, 1, sizeof got - 1, f) == 0) got[0] = 0;
                std::fclose(f);
            }
            return std::string(got);
        };
        const struct {
            const char *cuda, *hip;
            int dev;
            bool gpu;
            const char* want;
        } cases[] = {{nullptr, nullptr, 1, true, "1|1"},     {"2,3", nullptr, 1, true, "3|3"},
                     {nullptr, "0,2", 1, true, "1|2"},       {"2,3", "0,1", 0, true, "2|0"},
                     {"GPU-a,GPU-b", nullptr, 0, true, "GPU-a|GPU-a"}, {"2,3", nullptr, -1, true, "2,3|"},
                     {"2,3", nullptr, 1, false, "2,3|"}};    // (on the CPU the program hides every card itself)
        for (const auto& c : cases) {
            const std::string got = sees(c.cuda, c.hip, c.dev, c.gpu);
            CHECK(got == c.want, "card %d of CUDA %s / HIP %s: the program sees %s, not %s", c.dev,
                  c.cuda ? c.cuda : "-", c.hip ? c.hip : "-", got.c_str(), c.want);
        }
        {   // release(): the program ends, and the next encode starts one (each start writes the log)
            GlimmerTower t(base_cfg(mmproj));
            std::string err;
            auto started = [&] {
                std::remove(log.c_str());
                CHECK(t.encode(make_blob(1, 4, 4, 14), tmp_path("out-rel"), err), "the encode runs: %s", err.c_str());
                return file_exists(log);
            };
            CHECK(started(), "the first encode starts the program");
            CHECK(!started(), "the second finds it running");
            t.release();
            CHECK(started(), "after a release it is started again");
        }
        unsetenv("CUDA_VISIBLE_DEVICES");
        unsetenv("HIP_VISIBLE_DEVICES");
        unsetenv("FAKE_VISION_ENV");
    }
#endif

    // ---- a program that ended while idle is started again: the next encode does not fail for it ----------------
    {
        GlimmerTower t(base_cfg(mmproj));
        const std::string blob = make_blob(1, 4, 4, 15);
        write_file(blob + ".bye", "1", 1);
        std::string err;
        CHECK(t.encode(blob, tmp_path("out-bye"), err), "the encode runs: %s", err.c_str());
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        CHECK(t.encode(make_blob(1, 4, 4, 16), tmp_path("out-bye2"), err), "the next one too: %s", err.c_str());
        std::remove((blob + ".bye").c_str());
    }

    // ---- an abandoned encode ends at once, not with the program's answer; the next one runs --------------------
    {
        GlimmerTower t(base_cfg(mmproj));
        const std::string blob = make_blob(1, 4, 4, 17), holdf = blob + ".hold";
        write_file(holdf, "1", 1);
        std::atomic<bool> abandon{false};
        std::string err;
        bool ok = true;
        std::thread enc([&] { ok = t.encode(blob, tmp_path("out-abandon"), err, &abandon); });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
        while (!file_exists(blob + ".held") && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const auto t0 = std::chrono::steady_clock::now();
        abandon = true;
        enc.join();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        CHECK(!ok && s < 4, "the abandoned encode ended after %.1f s", s);
        std::remove(holdf.c_str());
        std::remove((blob + ".held").c_str());
        CHECK(t.encode(make_blob(1, 4, 4, 18), tmp_path("out-abandon2"), err), "the next encode runs: %s", err.c_str());
    }

    // ---- (gl-pictures-141 review F1) set_gpu never waits for an in-flight encode -------------------------------
    // pic_place calls set_gpu on the loop thread at every picture admission, while the encoder thread's
    // encode holds the tower's lock across its readline (the fake holds this one on its .hold file): the
    // store must return without it - a second picture admitted while an encode is in flight must not
    // freeze the host for the rest of that encode (the review's F1; want_gpu_ is atomic, the store is
    // lock-free).  The per-encode semantics hold: the in-flight encode read the flag at its start, and
    // the next encode starts at what the admission set meanwhile.
    {
        GlimmerTower t(base_cfg(mmproj));
        const std::string blob = make_blob(1, 4, 4, 11);
        const std::string holdf = blob + ".hold";
        write_file(holdf, "1", 1);
        const std::string out = tmp_path("out-hold");
        std::string err;
        std::atomic<bool> enc_done{false};
        bool enc_ok = false;
        std::thread enc_thread([&] { enc_ok = t.encode(blob, out, err); enc_done.store(true); });
        // the fake holds the encode (its marker): the tower's lock is across the encode's readline now
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!file_exists(blob + ".held") && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(file_exists(blob + ".held"), "the fake held the encode (the tower's lock across it)");
        const auto t0 = std::chrono::steady_clock::now();
        t.set_gpu(true);   // the loop thread's call at a second picture's admission
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(ms < 500.0, "set_gpu returned in %.1f ms - it must not wait for the in-flight encode", ms);
        CHECK(!enc_done.load(), "the encode is still in flight (the hold still up)");
        std::remove(holdf.c_str());   // release
        enc_thread.join();
        CHECK(enc_ok, "the held encode answered once released: %s", err.c_str());
        CHECK(!t.on_gpu(),
              "the in-flight encode ran where it was told at its start (the mid-encode store does not move it)");
        // the next encode starts at what the admission set meanwhile (Q9's per-encode place)
        CHECK(t.encode(make_blob(1, 4, 4, 12), tmp_path("out-hold2"), err), "the next encode runs: %s", err.c_str());
        CHECK(t.on_gpu(), "and it started fresh at the backend the admission told (a program at the other "
                          "backend is started fresh)");
        std::remove(holdf.c_str());
        std::remove((blob + ".held").c_str());
    }

    for (const std::string& p : g_paths) std::remove(p.c_str());
    std::fprintf(stderr, "%d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}