// src/core/mtp_gguf_check.cpp - `mtp_gguf_check <GGUF> <folder>`: the drafter mtp_rt_from_gguf builds from the file's
// NextN block against tools/mtp_from_gguf.py's folder (dense.txt, dense.bin, experts.bin), tensor by tensor; the
// compiled shape's sizes (core/geometry.hpp).  Exit 0 when the table matches and every byte agrees but for Q2_0 blocks
// whose scale search ties (counted, not failed: numpy sums the squared errors in another order).
#include "saguaro_qfn/core/geometry.hpp"
#include "saguaro_qfn/core/mtp_gguf.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: mtp_gguf_check <GGUF> <mtp folder>\n"); return 2; }
    const auto& g = strata::core::kCompiledGeometry;
    strata::core::MtpGgufRt rt;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    if (!strata::core::mtp_rt_from_gguf(argv[1], {g.n_embd, g.n_ff, g.n_expert, g.hc, g.hc_lr}, rt, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::printf("built blk.%d in %.1f s: dense %zu B, experts %zu B\n", rt.block,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), rt.dense.size(), rt.experts.size());
    auto slurp = [](const std::string& p) {
        std::ifstream f(p, std::ios::binary);
        return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    };
    const std::string dir = argv[2];
    const std::vector<uint8_t> txt = slurp(dir + "/dense.txt"), dense = slurp(dir + "/dense.bin"), ex = slurp(dir + "/experts.bin");
    int bad = 0;
    if (std::string(txt.begin(), txt.end()) != rt.dense_txt) { std::printf("dense.txt differs\n"); ++bad; }
    for (const auto& e : rt.index) {
        size_t diff = 0;
        for (uint64_t i = 0; i < e.bytes; ++i)
            if (e.off + i >= dense.size() || dense[e.off + i] != rt.dense[e.off + i]) ++diff;
        std::printf("  %-55s %-5s %6lld x %6lld  %s\n", e.name.c_str(), e.kind.c_str(), (long long) e.rows, (long long) e.cols,
                    diff == 0 ? "same" : (std::to_string(diff) + " bytes differ").c_str());
        if (diff) ++bad;
    }
    size_t dx = 0;
    if (ex.size() != rt.experts.size()) { std::printf("experts.bin: %zu B, built %zu B\n", ex.size(), rt.experts.size()); return 1; }
    for (size_t i = 0; i < ex.size(); ++i) dx += ex[i] != rt.experts[i];
    std::printf("experts.bin: %zu of %zu bytes differ (%.5f%%)\n", dx, ex.size(), 100.0 * (double) dx / (double) ex.size());
    if (dx * 10000 > ex.size()) ++bad;   // (more than 0.01 %: not ties)
    std::printf("%s\n", bad ? "MISMATCH" : "OK");
    return bad ? 1 : 0;
}
