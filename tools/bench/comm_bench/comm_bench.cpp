// tools/bench/comm_bench/comm_bench.cpp - the bench that decides where each engine switches to exec::Comm
// (PLAN-p9-comm-bench; PLAN-migration P9 item 3's "each engine switched only where its G3 is at least
// today's").  For each card pair the box has, times all-reduce / all-gather / send-recv at the engines' real
// message sizes (sizes.hpp - every figure cited to the engine code it is read from) through each
// exec::Comm implementation AND through the engine's current path where it can be called standalone (the raw
// peer copy with each side its own allocation, DS4's host all-reduce via the engine's own ar_host_sum),
// median of 200 with warm-up 20, and prints a table + JSON.  --fake runs the whole flow on the CPU fake
// device (the plan's CPU tests' shape); the card runs are the manager's - exact commands in
// REPORT-p9-comm-bench.md.
//
// Exit codes: 0 measured (or the one-card no-op), 1 the run failed (no device, allocation, a refused verb),
// 2 a command line was wrong.
#include "bench_core.hpp"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

void usage() {
    std::printf(
        "usage: comm_bench [options]\n"
        "  --fake              run the whole flow on the CPU fake device (tests; no GPU)\n"
        "  --fake-cards N      the fake box's card count (default 4; pairs (2k, 2k+1) are the P2P pairs,\n"
        "                      the rest bounce - 1 = the one-card no-op, ARCH 6)\n"
        "  --iters N           the timed iterations (default 200)\n"
        "  --warmup N          the warm-up iterations dropped from the median (default 20)\n"
        "  --ds4-dim N         DS4's hidden (g.dim), read from its GGUF pack at load - the tree carries no\n"
        "                      figure for it, so the DS4 rows are parameterised (default %zu, a placeholder)\n"
        "  --size ID=BYTES     add a size row (repeatable; the pack-derived TP widths the engines read from\n"
        "                      their model files at load - Hy4 / Ling / MM3 / IK2 - go in here)\n"
        "  --json PATH         also write the JSON to PATH\n"
        "  --list-sizes        print the size table (id, bytes, source) and exit\n"
        "  --help              this text\n",
        bench::kDs4DimDefault);
}

const char* need_value(int argc, char** argv, int& i, const char* what) {
    if (i + 1 >= argc) {
        std::fprintf(stderr, "comm_bench: %s needs a value\n", what);
        std::exit(2);
    }
    return argv[++i];
}

long parse_long(const char* s, const char* what) {
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || v <= 0) {
        std::fprintf(stderr, "comm_bench: %s wants a positive integer, got '%s'\n", what, s);
        std::exit(2);
    }
    return v;
}

// The int-valued options (--fake-cards, --iters, --warmup) go through here: a value beyond int range used
// to wrap through the CLI's static_cast<int> and abort on an uncaught std::length_error instead of being
// refused at the command line (O13).
int parse_int(const char* s, const char* what) {
    const long v = parse_long(s, what);
    if (v < INT_MIN || v > INT_MAX) {
        std::fprintf(stderr, "comm_bench: %s wants a value in [%d, %d], got '%s'\n", what, INT_MIN, INT_MAX, s);
        std::exit(2);
    }
    return static_cast<int>(v);
}

int add_size(bench::Options& opts, const char* s) {
    const char* eq = std::strchr(s, '=');
    if (eq == nullptr || eq == s) {
        std::fprintf(stderr, "comm_bench: --size wants ID=BYTES, got '%s'\n", s);
        return 2;
    }
    bench::SizeEntry e;
    e.id = std::string(s, static_cast<size_t>(eq - s));
    e.bytes = static_cast<size_t>(parse_long(eq + 1, "--size BYTES"));
    e.source = "the command line (--size)";
    e.note = "a pack-derived size the manager adds";
    opts.extra.push_back(e);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bench::Options opts;
    bool list_sizes = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--fake") {
            opts.fake = true;
        } else if (a == "--fake-cards") {
            opts.fake_cards = parse_int(need_value(argc, argv, i, "--fake-cards"), "--fake-cards");
        } else if (a == "--iters") {
            opts.iters = parse_int(need_value(argc, argv, i, "--iters"), "--iters");
        } else if (a == "--warmup") {
            opts.warmup = parse_int(need_value(argc, argv, i, "--warmup"), "--warmup");
        } else if (a == "--ds4-dim") {
            opts.ds4_dim = static_cast<size_t>(parse_long(need_value(argc, argv, i, "--ds4-dim"), "--ds4-dim"));
        } else if (a == "--size") {
            if (add_size(opts, need_value(argc, argv, i, "--size")) != 0) return 2;
        } else if (a == "--json") {
            opts.json_out = need_value(argc, argv, i, "--json");
        } else if (a == "--list-sizes") {
            list_sizes = true;
        } else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else {
            std::fprintf(stderr, "comm_bench: unknown argument '%s' (--help)\n", a.c_str());
            return 2;
        }
    }

    if (list_sizes) {
        std::vector<bench::SizeEntry> sizes = bench::default_sizes(opts.ds4_dim);
        for (const bench::SizeEntry& s : opts.extra) sizes.push_back(s);
        std::printf("%-18s %12s  %s\n", "size", "bytes", "source");
        for (const bench::SizeEntry& s : sizes)
            std::printf("%-18s %12zu  %s\n", s.id.c_str(), s.bytes, s.source.c_str());
        return 0;
    }

    std::string err;
    const bench::BenchResult r = bench::run_bench(opts, err);
    if (!err.empty()) {
        std::fprintf(stderr, "comm_bench: %s\n", err.c_str());
        return 1;
    }
    bench::print_table(r, opts);

    if (!opts.json_out.empty()) {
        std::FILE* f = std::fopen(opts.json_out.c_str(), "w");
        if (f == nullptr) {
            std::fprintf(stderr, "comm_bench: cannot write %s\n", opts.json_out.c_str());
            return 1;
        }
        const std::string j = bench::to_json(r, opts);
        std::fwrite(j.data(), 1, j.size(), f);
        std::fclose(f);
        std::printf("json: %s\n", opts.json_out.c_str());
    }
    return 0;
}