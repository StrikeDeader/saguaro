#!/usr/bin/env python3
"""tools/qfn_host_move_proof.py - unit 1 of docs/design/QFN-ON-HOST.md moved main()'s load half out of
engines/qfn/src/program/generate.cpp into models/qfn/qfn_engine.cpp.  This compares every moved line with the line it
came from (`git show BASE:generate.cpp`), and what stayed in main() with what was there.

A local that outlives its step lives in LoadState, so its declaration line changed; undo() turns such a line back into
the old text.  SEAMS holds, in full, every other difference.  Exit 0 = every line accounted for."""
import difflib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "5b06db11f4"
UNIT1 = "2931056797"
GENERATE = "engines/qfn/src/program/generate.cpp"
# step -> (first, last) line of BASE's generate.cpp
STEPS = {"load_args": (1869, 3721), "load_weights": (3722, 5178),
         "load_sessions": (5179, 6477), "load_tiers": (6478, 7911),
         "load_graphs": (7912, 9132)}
# step -> [(new text, old text)], each exactly once
SEAMS = {
    "load_args": [
        ("    // seam S1 (unit 1a): the state's Options, made here as the local was (its defaults read the environment)\n"
         "    strata::config::Options& o = state_.options.emplace();\n", "    Options o;\n"),
        ("    // seam S3 (qfn-host-u1a-143 unit 1a): kSoloPinAhead is the header's constant (the serve loop reads it)\n",
         "    constexpr int64_t kSoloPinAhead = 32768;   // SAGUARO_KV_HOST_ELASTIC: the solo reply's cells pinned "
         "ahead of it\n"),
        ("    // seam S2 (unit 1a): the pcie_balance lambda stays in main(), whose locals it captures\n",
         "@3680-3687"),                                   # the old lines; they must stand in main() word for word
        # (F2, qfn-u1-fixes-143: built into the host, a flag with no value throws MissingValue and load_args()
        #  gives 2 to its caller instead of ending the process; the standalone next() still exits 2 here)
        ("        auto next = [&](const char* what) -> const char* {\n"
         "            if (i + 1 >= argc) {\n"
         "                std::fprintf(stderr, \"%s needs a value\\n\", what);\n"
         "#if defined(SAGUARO_QFN_HOST_ENGINE)\n"
         "                throw MissingValue{};\n"
         "#else\n"
         "                std::exit(2);\n"
         "#endif\n"
         "            }\n"
         "            return argv[++i];\n"
         "        };\n",
         "        auto next = [&](const char* what) -> const char* {\n"
         "            if (i + 1 >= argc) { std::fprintf(stderr, \"%s needs a value\\n\", what); std::exit(2); }\n"
         "            return argv[++i];\n"
         "        };\n"),
        ("            if (o.draft != \"dflash2\" && o.draft != \"mtp\" && o.draft != \"dmtp\") {\n"
         "                std::fprintf(stderr, \"saguaro generate: --draft takes mtp, dflash2 or dmtp\\n\");\n"
         "#if defined(SAGUARO_QFN_HOST_ENGINE)\n"
         "                return 2;\n"
         "#else\n"
         "                std::exit(2);\n"
         "#endif\n"
         "            }\n",
         "            if (o.draft != \"dflash2\" && o.draft != \"mtp\" && o.draft != \"dmtp\") {\n"
         "                std::fprintf(stderr, \"saguaro generate: --draft takes mtp, dflash2 or dmtp\\n\");\n"
         "                std::exit(2);\n"
         "            }\n"),
    ],
    "load_weights": [
        ("    std::vector<float>& ple_emb_host = state_.ple_emb_host = "
         "std::vector<float>((size_t) strata::kernels::NG_N_EMBD);\n",
         "    std::vector<float> ple_emb_host((size_t) strata::kernels::NG_N_EMBD);\n"),
        ("    std::string& pipe_auto_path = state_.pipe_auto_path;\n"
         "    std::string& pipe_auto_layout = state_.pipe_auto_layout;\n",
         "    std::string pipe_auto_path, pipe_auto_layout;\n"),
        ("    strata::exec::SplitSearchState& split_search_state = "
         "state_.split_search_state.emplace(strata::exec::SplitSearchState{\n",
         "    strata::exec::SplitSearchState split_search_state{\n"),
        ("        .stage_count = (int) stages.size(),\n    });\n    if (const int split_search_rc",
         "        .stage_count = (int) stages.size(),\n    };\n    if (const int split_search_rc"),
    ],
    "load_sessions": [
        ("    // seam: mtp_pass_idle stays in main() (only the serve loop calls it)\n", "@5872-5877"),
        ("    // seam: solo_host_fit_r stays in main() (only the serve loop calls it)\n", "@6386-6390"),
        ("    // seam: solo_backed_cells stays in main() (only the serve loop calls it)\n", "@6391-6398"),
        ("    // seam: solo_host_trim stays in main() (only the serve loop calls it)\n", "@6399-6407"),
        ("    std::vector<float>& logits = state_.logits = std::vector<float>((size_t) n_vocab);\n",
         "    std::vector<float> logits((size_t) n_vocab);\n"),
    ],
    "load_tiers": [
        ("    strata::kernels::cpu::ExpertPool& pool = state_.pool.emplace(o.pool_workers,",
         "    strata::kernels::cpu::ExpertPool pool(o.pool_workers,"),
        ("    state_.host_relief_scope.emplace();   // seam (unit 1d): clears the hook when the engine goes, as "
         "main()'s guard did\n",
         "    struct HostReliefScope {\n        ~HostReliefScope() { strata::core::set_host_relief(nullptr); }\n"
         "    } host_relief_scope;\n"),                # (the struct is qfn_engine.hpp's)
    ],
    "load_graphs": [
        ("    // seam: helper_holds stays in main() (only the serve loop calls it)\n", "@8372-8377"),
        ("    // seam: graphs_stale stays in main() (only the serve loop calls it)\n", "@8561-8585"),
        ("    // seam: put_input stays in main() (only the serve loop calls it)\n", "@8647-8663"),
        ("    // seam: token_graphs_stale stays in main() (only the serve loop calls it)\n", "@9106-9125"),
        ("    state_.scratch_free.p = &loop_scratch;   // seam (unit 1e): the guard lives in the state\n",
         "    struct ScratchFree {\n"
         "        strata::core::SessionLoopScratch* p;\n"
         "        ~ScratchFree() { if (p != nullptr) p->free(); }\n"
         "    } scratch_free{&loop_scratch};\n"),
        ("    state_.tgraph_free.p = &tgraph;   // seam (unit 1e): the guard lives in the state\n",
         "    struct TokenGraphFree {\n"
         "        strata::core::TokenGraph* p;\n"
         "        ~TokenGraphFree() { strata::core::token_graph_free(*p); }\n"
         "    } tgraph_free{&tgraph};\n"),
        ("    int32_t (&hdr)[2] = state_.hdr;\n",
         "    int32_t hdr[2] = {0, 0};\n"),
    ],   # (the two guards are qfn_engine.hpp's, with a null check in TokenGraphFree)
}
# lambdas both halves call: word for word in the load and again in main()
IN_BOTH = {"eslot_dev": (5413, 5413), "solo_host_fit": (6035, 6040), "run_head": (8621, 8626), "res_put": (9020, 9023)}
# generate.cpp's helpers the load needs, moved to load_helpers.cpp: the old line ranges, in the file's order
HELPERS_CPP = "engines/qfn/src/program/load_helpers.cpp"
HELPERS = [(320, 356), (493, 506), (975, 1002), (1186, 1203), (1600, 1863), (597, 956)]
FIRST = "    // ---- moved: "                               # the line before the first moved line
LAST = "    // ---- end of the moved lines"               # the line after the last one


def unit1(path: str) -> str:
    """The file as unit 1 left it: later units move more out of generate.cpp."""
    return subprocess.run(["git", "show", f"{UNIT1}:{path}"], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def undo(line: str) -> str:
    """A state declaration back to the local it was."""
    for new, old in ((r"& (\w+) = state_\.\2\.emplace\(\);", r" \2;"), (r"& (\w+) = state_\.\2\s*=", r" \2 ="),
                     (r"& (\w+) = state_\.\2;", r" \2;")):
        line = re.sub(r"^(    \S.*?)" + new, r"\1" + old, line)
    return line


def norm(line: str) -> str:
    return re.sub(r"\s+", " ", line).replace(" *", "*").replace("* ", "*").rstrip()


def main() -> int:
    old = subprocess.run(["git", "show", f"{BASE}:{GENERATE}"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout.splitlines()
    eng = unit1("models/qfn/qfn_engine.cpp").splitlines()
    gen_text = unit1(GENERATE)
    gen = gen_text.splitlines()
    bad = 0
    for step, (a, b) in STEPS.items():
        s = next(i for i, l in enumerate(eng) if l.startswith(f"int QfnEngine::{step}(")
                 or l.startswith(f"int QfnEngine::{step}_impl("))   # (load_args: the moved span is in load_args_impl)
        first = next(i for i in range(s, len(eng)) if eng[i].startswith(FIRST))
        last = next(i for i in range(first, len(eng)) if eng[i].startswith(LAST))
        text = "\n".join(eng[first + 1:last]) + "\n"
        for new_t, old_t in SEAMS.get(step, []):
            if old_t.startswith("@"):
                x, y = map(int, old_t[1:].split("-"))
                old_t = "\n".join(old[x - 1:y]) + "\n"
                if gen_text.count(old_t) != 1:
                    bad += 1
                    print(f"{step}: old :{x}-:{y} should stand in main() and does not")
            if text.count(new_t) != 1:
                bad += 1
                print(f"{step}: seam not found once: {new_t[:90]!r}")
            text = text.replace(new_t, old_t)
        new, was = text.splitlines(), old[a - 1:b]
        undone = [undo(l) for l in new]
        decls = sum(x != y for x, y in zip(new, undone))
        diff = [l for l in difflib.unified_diff([norm(l) for l in was], [norm(l) for l in undone], "old", "moved",
                                                lineterm="", n=0)]
        for l in diff[:40]:
            print("   ", l)
        bad += bool(diff)
        print(f"{step}: old :{a}-:{b}, {b - a + 1} lines, {decls} of them state declarations, "
              f"{len(SEAMS.get(step, []))} seams: {'DIFFERS' if diff else 'equal'}")
    for name, (x, y) in IN_BOTH.items():
        if gen_text.count("\n".join(old[x - 1:y]) + "\n") != 1:
            bad += 1
            print(f"main(): {name}, old :{x}-:{y}, does not stand there word for word")
    text = unit1(HELPERS_CPP)
    body = text.split("namespace strata::program::load {\n", 1)[1].rsplit("}  // namespace strata::program::load", 1)[0]
    was = [l.rstrip() for x, y in HELPERS for l in old[x - 1:y] if l.strip()]
    same = [l.rstrip() for l in body.splitlines() if l.strip()] == was
    bad += not same
    print(f"load_helpers.cpp: {len(HELPERS)} old ranges, {len(was)} lines: {'equal' if same else 'DIFFERS'}")
    end = max(b for _, b in STEPS.values())
    rest = old[end:]
    same = gen[-len(rest):] == rest
    bad += not same
    print(f"main() after the load: old :{end + 1}-:{len(old)}, {len(rest)} lines: {'equal' if same else 'DIFFERS'}")
    print("FAIL" if bad else "OK")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
