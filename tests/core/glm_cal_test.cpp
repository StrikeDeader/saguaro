// glm_cal_test - the CPU lane's calibration file (SAGUARO_GLM_CPU_CAL), saguaro/core/glm_cal.hpp: the values a line
// carries (cal_vals), the parse of those values (cal_parse) and the file's replace-in-place (cal_put), with and
// without the prompt row's " row <ms>" field (upstream #1500 / bl44).  A build before the field reads the first
// numbers and passes over it; a kept line without it parses with row == 0, so fast_cpu_lane_setup re-times only the
// row (its else-if) and never the whole lane.  CPU only: no engine, no GPU, no card.
#include "saguaro/core/glm_cal.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

namespace {
int fails = 0;
void expect(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++fails;
}
// a round trip through "%.4f" keeps a value with at most four decimals; compare tightly
bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

using maya::core::cal_parse;
using maya::core::cal_put;
using maya::core::cal_vals;

std::string read_file(const std::string& path) {
    std::string s;
    if (FILE* cf = std::fopen(path.c_str(), "r")) {
        char buf[4096];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, cf)) > 0) s.append(buf, n);
        std::fclose(cf);
    }
    return s;
}

// the values a line carries, with and without the row field
void test_vals() {
    expect(cal_vals(0.25, 2.1, 1.57, 0.0, 0.0) == "0.2500 2.1000 1.5700",
           "cal_vals: three timings, no ref, no row");
    expect(cal_vals(0.25, 2.1, 1.57, 0.30, 0.0) == "0.2500 2.1000 1.5700 0.3000",
           "cal_vals: four numbers, no row");
    expect(cal_vals(0.25, 2.1, 1.57, 0.0, 0.249) == "0.2500 2.1000 1.5700 row 0.2490",
           "cal_vals: the row field is appended after the numbers");
    expect(cal_vals(0.25, 2.1, 1.57, 0.30, 0.17) == "0.2500 2.1000 1.5700 0.3000 row 0.1700",
           "cal_vals: the row field follows a fourth number");
    expect(cal_vals(0.25, 2.1, 1.57, 0.0, -1.0) == "0.2500 2.1000 1.5700",
           "cal_vals: a non-positive row writes no field");
}

// the parse of a line's values, with and without the row field
void test_parse() {
    double c = 0, p = 0, ps = 0, ref = 0, row = 0;
    int n = cal_parse("0.2500 2.1000 1.5700", c, p, ps, ref, row);
    expect(n == 3 && near(c, 0.25) && near(p, 2.1) && near(ps, 1.57) && near(ref, 0.0) && near(row, 0.0),
           "cal_parse: three numbers, no ref, no row");
    n = cal_parse("0.2500 2.1000 1.5700 0.3000", c, p, ps, ref, row);
    expect(n == 4 && near(ref, 0.30) && near(row, 0.0), "cal_parse: four numbers, no row");
    n = cal_parse("0.2500 2.1000 1.5700 row 0.2490", c, p, ps, ref, row);
    expect(n == 3 && near(row, 0.249) && near(ref, 0.0), "cal_parse: the row field after three numbers");
    n = cal_parse("0.2500 2.1000 1.5700 0.3000 row 0.2490", c, p, ps, ref, row);
    expect(n == 4 && near(ref, 0.30) && near(row, 0.249), "cal_parse: a fourth number and the row field");
    n = cal_parse("0.2500 2.1000 1.5700 row 0.2490 redo node", c, p, ps, ref, row);
    expect(n == 3 && near(row, 0.249), "cal_parse: the row field with the redo and node markers");
    n = cal_parse("0.2500 2.1000 1.5700 row -0.5", c, p, ps, ref, row);
    expect(n == 3 && near(row, 0.0), "cal_parse: a negative row clamps to 0");
    // a line from before the row field: row == 0, the first numbers intact (the engine re-times only the row)
    n = cal_parse("0.3100 1.8000 1.4000", c, p, ps, ref, row);
    expect(n == 3 && near(c, 0.31) && near(p, 1.8) && near(ps, 1.4) && near(row, 0.0),
           "cal_parse: a pre-row line parses with row == 0");
    expect(cal_parse("0.2500 2.1000", c, p, ps, ref, row) < 3, "cal_parse: two numbers are refused");
    expect(cal_parse("not a timing", c, p, ps, ref, row) < 3, "cal_parse: garbage is refused");
}

// the file: a line written with cal_vals reads back through cal_parse, with and without the row field
void test_file() {
    const std::string path = "glm_cal_test.tmp";
    std::filesystem::remove(path);
    cal_put(path, "cal key A", cal_vals(0.25, 2.1, 1.57, 0.30, 0.249));
    std::string contents = read_file(path);
    expect(contents == "cal key A\t0.2500 2.1000 1.5700 0.3000 row 0.2490\n",
           "cal_put: the whole line is the key, a tab, the values with the row field");
    {
        const size_t tab = contents.rfind('\t');
        double c = 0, p = 0, ps = 0, ref = 0, row = 0;
        const int n = cal_parse(contents.c_str() + tab + 1, c, p, ps, ref, row);
        expect(n == 4 && near(c, 0.25) && near(p, 2.1) && near(ps, 1.57) && near(ref, 0.30) && near(row, 0.249),
               "cal file: the written line parses back with its ref and row");
    }
    // a kept line from before the row field: written without the field, read back with row == 0
    std::filesystem::remove(path);
    cal_put(path, "cal old", cal_vals(0.31, 1.8, 1.4, 0.0, 0.0));
    contents = read_file(path);
    expect(contents == "cal old\t0.3100 1.8000 1.4000\n",
           "cal_put: row == 0 writes no row field (the format a build before it reads)");
    {
        const size_t tab = contents.rfind('\t');
        double c = 0, p = 0, ps = 0, ref = 0, row = 0;
        const int n = cal_parse(contents.c_str() + tab + 1, c, p, ps, ref, row);
        expect(n == 3 && near(row, 0.0), "cal file: a pre-row line parses with row == 0 (re-times only the row)");
    }
    // replacing a key keeps the other keys and drops the replaced line; empty vals drops the line
    cal_put(path, "cal other", cal_vals(0.5, 2.0, 1.5, 0.0, 0.0));
    cal_put(path, "cal old", cal_vals(0.40, 2.0, 1.5, 0.0, 0.5));
    contents = read_file(path);
    expect(contents.find("cal other") != std::string::npos, "cal_put: another key survives a replace");
    expect(contents.find("0.3100 1.8000") == std::string::npos,
           "cal_put: the replaced line's old values are gone");
    expect(contents.find("cal old\t0.4000 2.0000 1.5000 row 0.5000") != std::string::npos,
           "cal_put: the replaced line carries the new values and row field");
    cal_put(path, "cal old", "");
    contents = read_file(path);
    expect(contents.find("cal old") == std::string::npos, "cal_put: empty vals drops the line");
    expect(contents.find("cal other") != std::string::npos, "cal_put: dropping one line keeps the other");
    std::filesystem::remove(path);
}
}  // namespace

int main() {
    test_vals();
    test_parse();
    test_file();
    if (fails == 0) std::printf("glm_cal_test: all passed\n");
    return fails == 0 ? 0 : 1;
}