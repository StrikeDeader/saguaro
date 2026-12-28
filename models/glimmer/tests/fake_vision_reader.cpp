// models/glimmer/tests/fake_vision_reader.cpp - a fake vision program for glm_tower_test (gl-pictures-141
// step 1).  It speaks vision-glimmer's protocol (tools/glimmer/vision/glimmer_vision.cpp) with deterministic
// stand-in embeddings - no mtmd, no mmproj, no device - because what the test checks is the tower's
// lifecycle over the program (the lazy start, the READY width check, the ENC round trip, the refusals, the
// restart), not the encoder.
//
//   fake_vision_reader --mmproj <path> [--max-tokens N] [--threads N]
// Prints "READY 8", then per stdin line:
//   ENC "<blob>" "<out>"  ->  "OK <n_pictures> <total_tokens> 1"  or  "ERR <message>"
//   QUIT
// The answer is one SVE1 record per picture (4 tokens on a 2 x 2 grid, width 8); record i's row t's column
// j is (float)(i * 1000 + t * 10 + j), so the test checks the rows exactly.
// Test hooks: a blob whose content starts with "DIE" ends the program before it answers (a program that
// dies mid-encode); a blob that is not IMG1 is refused with words (the program's ERR line); an ENC whose
// blob carries a "<blob>.hold" file holds the encode until the file goes (the review's F1 regression -
// the tower's lock is across the hold, which is the shape that froze the loop thread).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int32_t kSve1Magic = 0x31455653;   // 'SVE1' (serve/img1.py's SVE1_MAGIC)
constexpr int kN = 4, kNx = 2, kNy = 2, kNEmb = 8;

// the blob's first bytes: "DIE" ends the program, anything else is parsed as IMG1
bool blob_is_die(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char head[4] = {0, 0, 0, 0};
    const size_t n = std::fread(head, 1, 3, f);
    std::fclose(f);
    return n == 3 && std::memcmp(head, "DIE", 3) == 0;
}

// IMG1 (serve/img1.py): "IMG1" + int32 count + per picture int64 start, int32 width, int32 height, rgb.
// The fake counts the pictures and checks the magic; the pixels are its own business only for the count.
bool img1_count(const std::string& path, int& count) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[4] = {0, 0, 0, 0};
    int32_t n = 0;
    const bool ok = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "IMG1", 4) == 0 &&
                    std::fread(&n, sizeof(n), 1, f) == 1 && n >= 1;
    std::fclose(f);
    if (!ok) return false;
    count = n;
    return true;
}

bool write_sve1(const std::string& path, int count) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    for (int i = 0; i < count; ++i) {
        const int32_t head[5] = {kSve1Magic, kN, kNx, kNy, kNEmb};
        if (std::fwrite(head, sizeof(head), 1, f) != 1) {
            std::fclose(f);
            return false;
        }
        std::vector<float> rows(static_cast<size_t>(kN) * kNEmb);
        for (int t = 0; t < kN; ++t)
            for (int j = 0; j < kNEmb; ++j) rows[static_cast<size_t>(t) * kNEmb + j] = (float) (i * 1000 + t * 10 + j);
        if (std::fwrite(rows.data(), sizeof(float), rows.size(), f) != rows.size()) {
            std::fclose(f);
            return false;
        }
    }
    std::fclose(f);
    return true;
}

bool file_exists(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f) {
        std::fclose(f);
        return true;
    }
    return false;
}

// "ENC <blob> <out>": the quoted form first (the tower's), else the last-space rule (a hand call)
bool parse_enc(const std::string& line, std::string& blob, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    std::string a = rest.substr(0, sp), b = rest.substr(sp + 1);
    if (a.size() >= 2 && a.front() == '"' && a.back() == '"') {
        a = a.substr(1, a.size() - 2);
        if (b.size() >= 2 && b.front() == '"' && b.back() == '"') b = b.substr(1, b.size() - 2);
    }
    blob = a;
    out = b;
    return !blob.empty() && !out.empty();
}

}  // namespace

int main(int argc, char** argv) {
    std::string mmproj;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj = next();
        else if (a == "--max-tokens" || a == "--threads") next();
        else if (a == "--model") next();
        else if (a == "--gpu") { /* accepted, ignored */ }
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (mmproj.empty()) {
        std::fprintf(stderr, "usage: fake_vision_reader --mmproj <path>\n");
        return 2;
    }
    if (const char* log = std::getenv("FAKE_VISION_ENV")) {   // (the test's hook: the cards this program sees)
        const char *cuda = std::getenv("CUDA_VISIBLE_DEVICES"), *hip = std::getenv("HIP_VISIBLE_DEVICES");
        if (std::FILE* f = std::fopen(log, "wb")) {
            std::fprintf(f, "%s|%s", cuda ? cuda : "", hip ? hip : "");
            std::fclose(f);
        }
    }
    std::printf("READY %d\n", kNEmb);
    std::fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        std::string blob, out;
        if (!parse_enc(line, blob, out)) {
            std::printf("ERR expected: ENC \"<blob>\" \"<out>\"\n");
            std::fflush(stdout);
            continue;
        }
        // (gl-pictures-141 review F1's regression) the hold: a "<blob>.hold" file's presence holds this
        // encode - the fake says it holds ("<blob>.held"), waits for the file to go (up to 10 s), then
        // answers the ENC as usual.  The tower's encode holds its lock across this wait (glm_tower.cpp's
        // encode takes mu_ and reads the answer with it held), which is the shape F1 froze the loop thread
        // in: the test watches what set_gpu does meanwhile - it must return without the encode ending.
        const std::string hold_file = blob + ".hold";
        if (file_exists(hold_file)) {
            std::FILE* mf = std::fopen((blob + ".held").c_str(), "wb");
            if (mf) {
                std::fputs("1", mf);
                std::fclose(mf);
            }
            for (int i = 0; i < 1000 && file_exists(hold_file); ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            std::remove((blob + ".held").c_str());
        }
        if (blob_is_die(blob)) {
            std::fflush(stdout);
            std::exit(1);   // the test's program that dies mid-encode (stdout closes: the tower sees EOF)
        }
        int count = 0;
        if (!img1_count(blob, count)) {
            std::printf("ERR the picture blob is not IMG1: %s\n", blob.c_str());
            std::fflush(stdout);
            continue;
        }
        if (!write_sve1(out, count)) {
            std::printf("ERR cannot write %s\n", out.c_str());
            std::fflush(stdout);
            continue;
        }
        std::printf("OK %d %d 1\n", count, count * kN);
        std::fflush(stdout);
        if (file_exists(blob + ".bye")) return 0;   // (the test's program that ends while idle)
    }
    return 0;
}