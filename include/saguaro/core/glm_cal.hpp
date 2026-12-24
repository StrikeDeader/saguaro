#pragma once
// include/saguaro/core/glm_cal.hpp - the CPU lane's calibration file (SAGUARO_GLM_CPU_CAL): one line per GPU,
// "key \t c p ps [ref] [row <ms>] [redo] [node]" - the lane's timing (an expert on the CPU, one over PCIe, one in a
// stream of copies), the drift reference, and the prompt row's cost (" row", kept with the timing so a later start
// reads it back instead of planning every prompt at PrefillState::kRowMs0).  The format and its parse live here, out
// of the engine's CUDA translation unit, so the CPU-only test (tests/core/glm_cal_test.cpp) can hold them to the
// file - a build before the row field reads the first numbers and passes over it, and a kept line without it re-times
// only the row (fast_cpu_lane_setup's else-if), never the whole lane.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>

namespace maya::core {

// A calibration line's values: the three timings, the drift reference (0: none) and the prompt row's cost.  The row's
// " row <ms>" field is appended only when row > 0, after the numbers, so a build before it reads the first numbers and
// passes over it (upstream #1500).
inline std::string cal_vals(double c, double p, double ps, double ref, double row) {
    char v[160];
    std::snprintf(v, sizeof v, ref > 0.0 ? "%.4f %.4f %.4f %.4f" : "%.4f %.4f %.4f", c, p, ps, ref);
    if (row > 0.0) std::snprintf(v + std::strlen(v), sizeof v - std::strlen(v), " row %.4f", row);
    return v;
}

// The parse of a calibration line's values (the part after the key's tab): the three timings and the drift reference
// by number, the row's cost by its " row " field.  Returns how many of the leading numbers were read (sscanf's count:
// 3 or 4); the caller refuses a line below 3 or with a non-positive timing.  c/p/ps/ref/row are set, 0 where the line
// has none - so a line from before the row field parses with row == 0 and the engine re-times only the row.
inline int cal_parse(const char* v, double& c, double& p, double& ps, double& ref, double& row) {
    c = p = ps = ref = row = 0.0;
    const int n = std::sscanf(v, "%lf %lf %lf %lf", &c, &p, &ps, &ref);
    if (const char* rw = std::strstr(v, " row ")) row = std::max(0.0, std::atof(rw + 5));
    return n;
}

// The calibration file: replace key's line with vals (empty: drop it).
inline void cal_put(const std::string& file, const std::string& key, const std::string& vals) {
    std::string keep;
    if (FILE* cf = std::fopen(file.c_str(), "r")) {
        char line[2048];
        while (std::fgets(line, sizeof line, cf)) {
            const char* tab = std::strrchr(line, '\t');
            if (tab == nullptr || std::string(line, (size_t) (tab - line)) != key) keep += line;
        }
        std::fclose(cf);
    }
    if (!vals.empty()) keep += key + "\t" + vals + "\n";
    const std::string tmp = file + ".tmp";
    if (FILE* cf = std::fopen(tmp.c_str(), "w")) {
        const bool ok = std::fputs(keep.c_str(), cf) >= 0;
        if (std::fclose(cf) == 0 && ok) {
            std::error_code ec;
            std::filesystem::rename(tmp, file, ec);
        }
    }
}

}  // namespace maya::core