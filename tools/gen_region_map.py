#!/usr/bin/env python3
"""tools/gen_region_map.py - re-anchor the P4 split map's anchors as generate.cpp moves.

PLAN-p4-split-map deliverable 2. docs/dev/P4-SPLIT-MAP.md assigns every region of
engines/qfn/src/program/generate.cpp to one ARCH unit, citing line ranges AT A BASE. As the file
moves (P3 lands, P4 moves code), those ranges drift. This tool re-finds the map's anchors - the
function / lambda / struct names and marker comments - and prints their CURRENT line ranges, so the
map can be re-checked instead of re-derived.

An anchor is matched in its DEFINITION context, not at its call sites:
  * "lam"    -> `auto NAME =` / `const auto NAME =`          (a named lambda in main())
  * "struct" -> `struct|class|enum|union NAME`               (a file-scope type)
  * "func"   -> a col-0 definition `Type NAME(`              (a free helper before main())
  * "lit"    -> a literal substring                          (a marker comment, a global, `int main`)

For each match the brace-balanced extent of its block is computed (a scanner that skips line and
block comments and string/char literals), so the printed range is the anchor's body, not just its
first line. A marker with no following brace reports its own line.

Usage:
  python tools/gen_region_map.py                     # every region in the manifest
  python tools/gen_region_map.py --region R57        # one region (by id)
  python tools/gen_region_map.py --anchor slot_admit_fit
  python tools/gen_region_map.py --file PATH         # a different source file
  python tools/gen_region_map.py --check             # exit 1 if any anchor is missing (CI re-check; the
                                                     #   missing count and exit 1 apply with --json too)
  python tools/gen_region_map.py --json              # machine-readable

The manifest (MANIFEST below) is this tool's copy of the map's region anchors; it mirrors
docs/dev/P4-SPLIT-MAP.md sections 5 and 4.3. If the map's anchors change, change the manifest with
them. CPU only, no engine, no GPU.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILE = ROOT / "engines" / "qfn" / "src" / "program" / "generate.cpp"

# region id -> (anchor, kind). Mirrors docs/dev/P4-SPLIT-MAP.md sections 5 + 4.3.
# One representative (primary) anchor per region; the map lists more anchors per region.
MANIFEST: list[tuple[str, str, str]] = [
    ("R01", "strata::metal_engine", "lit"),   # includes + Metal fwd decls (1-240)
    ("R02", "under_wddm", "func"),
    ("R03", "vram_free_note", "func"),
    ("R04", "df2_vram_note", "func"),
    ("R05", "elastic_slots_mode", "func"),    # the env-switch readers (284-460)
    ("R06", "pin_blobs", "func"),
    ("R07", "metal_vram_parts", "func"),
    ("R08", "BatchStallWatch", "struct"),
    ("R09", "apply_repeatable", "func"),
    ("R10", "usage", "func"),
    ("R11", "chain_tail", "func"),
    ("R12", "Turbo", "struct"),               # the turbo registry (1527-1616)
    ("R13", "parse_i64_list", "func"),
    ("R14", "Drive", "struct"),
    ("R15", "drive_pool", "func"),
    ("R16", "StageServe", "struct"),
    ("R17", "GpuStage", "struct"),            # the biggest shared struct (1954-1977)
    ("R18", "mem_sample", "func"),
    ("R19", "drive_read_gbps", "func"),
    ("R20", "g_req_vram_free_mib", "lit"),    # a file-scope global
    ("R21", "stall_report", "func"),
    ("R22", "CheckpointPool", "struct"),
    ("R23", "StageThreads", "struct"),
    ("R24", "load_control_vectors", "func"),
    ("R25", "probe_pcie_h2d_gbps", "func"),
    ("R26", "device_poisoned", "func"),
    ("R27", "int main(int argc", "lit"),      # main() start (3289)
    ("R28", "pcie_balance", "lam"),
    ("R29", "load_stage_weights", "lam"),
    ("R30", "carve_bytes", "lam"),            # the split search (6073-6700)
    ("R31", "batch_groups_for", "lam"),
    ("R32", "solo_host_fit", "lam"),
    ("R33", "shrink_to", "lam"),              # the expert-cache setup (8648-9700)
    ("R34", "run_head", "lam"),
    ("R35", "plan_lend", "lam"),
    ("R36", "kvg_ensure", "lam"),
    ("R37", "PromptPath::decide_split_ring", "func"),
    ("R38", "PromptPath::init_prompt_paths", "func"),
    ("R39", "ram_upload", "lam"),
    ("R40", "pl_prepare", "lam"),
    ("R41", "session_identity", "lam"),
    ("R42", "spill_from", "lam"),
    ("R43", "rhb_print", "lam"),
    ("R44", "checkpoint_at", "lam"),
    ("R45", "prompt_draft_kv", "lam"),
    ("R46", "adapt_tick", "lam"),
    ("R47", "StdinShared", "struct"),
    ("R48", "vram_line", "lam"),
    ("R49", "vl_add", "lam"),                 # the vision loan (16273-16490)
    ("R50", "vram_command", "lam"),
    ("R51", "BSlot", "struct"),               # the slot runtime state (16611-16665)
    ("R52", "bdone_stats", "lam"),
    ("R53", "slot_mem_note", "lam"),
    ("R54", "give_body", "lam"),              # the give-way (17342-17600)
    ("R55", "slot_fit", "lam"),
    ("R56", "vlen_consume", "lam"),
    ("R57", "slot_admit_fit", "lam"),         # ARCH seam (18451)
    ("R58", "copy_from_slot", "lam"),         # ARCH seam (copy_to_slot gone: p3-delete-solo-session)
    ("R59", "yarn_fit", "lam"),
    ("R60", "stage_verifier", "lam"),
    ("R61", "regroup", "lam"),                # ARCH seam (19482)
    ("R62", "pump", "lam"),                   # ARCH seam (19558)
    ("R63", "decode_turn", "lam"),
    ("R64", "persist_slot", "lam"),           # ARCH seam (19947)
    ("R65", "refill", "lam"),
    ("R66", "lend", "lam"),
    ("R67", "adm_parse", "lam"),
    ("R68", "stage_prefill", "lam"),          # ARCH seam (20945)
    ("R69", "adm_loan", "lam"),
    ("R70", "adm_prepare", "lam"),
    ("R71", "sync_stages", "lam"),
    ("R72", "adm_multi_run", "lam"),
    ("R73", "make_piece", "lam"),
    ("R74", "adm_run", "lam"),
    ("R75", "park_tick", "lam"),              # (int-14f: was ram_pressure_tick - p3-foreign-pressure replaced it)
    ("R76", "solo_draft", "lam"),             # the main serve loop (24593-25385)
    ("R77", "upload_mrope", "lam"),
    ("R78", "read_windows_pl", "lam"),
    ("R79", "give_way", "lam"),
    ("R80", "pin_checkpoint", "lam"),
    ("R81", "snap_slot", "lam"),
    ("R82", "kv_arrays", "lam"),
    ("R83", "to_write", "lam"),
    ("R84", "draft_next", "lam"),             # the teardown (30294-31410)
    # R85-R91: the coverage-gap regions the review's F1 fix added; the map's section 5 places them in range order
    ("R85", "Options", "struct"),             # the Options struct (684-1114, config/ + app/)
    ("R86", "THE STAGES' WEIGHTS, NOW THAT THE SPLIT IS KNOWN", "lit"),   # post-split stage setup (6701-6824)
    ("R87", "CUDA0's session, and the stages' sessions", "lit"),          # the sessions' sizing (6825-7013)
    ("R88", "prefill_head_alias_bound", "lit"),  # logits + head alias + contexts (7801-7844)
    ("R89", "node_of", "lam"),                # the CPU expert pool + arena + tier (7845-8525)
    ("R90", "HostReliefScope", "struct"),     # host relief + slot storage + VRAM report (8526-8647)
    ("R91", "SAGUARO_LOOKAHEAD_K", "lit"),    # router copy + lookahead + hit path (9701-9844)
]


def _definition_pattern(anchor: str, kind: str) -> re.Pattern[str]:
    a = re.escape(anchor)
    if kind == "lam":
        # `auto NAME =` or `const auto NAME =` (the capture list follows on the same line)
        # (or QfnEngine's `std::function<...>& NAME = state_.NAME = `: a lambda that outlives its load step)
        return re.compile(r"\bauto\s+" + a + r"\s*=|^\s*std::function<.*>& " + a + r" = state_\." + a + r" =")
    if kind == "struct":
        return re.compile(r"\b(?:struct|class|enum|union)\s+" + a + r"\b")
    if kind == "func":
        # a col-0 definition: a return type (possibly static/inline/template-ish) then NAME(
        return re.compile(r"^[A-Za-z_][\w:<>,\s\*&\[\]]*?\b" + a + r"\s*\(")
    # "lit": the literal itself
    return re.compile(re.escape(anchor))


def find_definitions(lines: list[str], anchor: str, kind: str) -> list[int]:
    """1-based line numbers where `anchor` is DEFINED (per `kind`), in file order."""
    pat = _definition_pattern(anchor, kind)
    out = []
    for i, line in enumerate(lines):
        if pat.search(line):
            out.append(i + 1)
    return out


def block_end(lines: list[str], start_line: int) -> int | None:
    """The 1-based line of the `}` that closes the first `{` at/after `start_line`.

    A character scanner that skips `//` and block comments and '...'/"..." literals (with backslash
    escapes), so a brace inside a string or comment never counts. Returns None if no balanced brace
    block opens (a bare marker comment). `start_line` is 1-based.
    """
    depth = 0
    started = False
    in_block_comment = False
    quote = ""  # the open string/char delimiter, "" when not in one
    n = len(lines)
    for idx in range(start_line - 1, n):
        line = lines[idx]
        j = 0
        m = len(line)
        while j < m:
            c = line[j]
            nxt = line[j + 1] if j + 1 < m else ""
            if in_block_comment:
                if c == "*" and nxt == "/":
                    in_block_comment = False
                    j += 2
                    continue
                j += 1
                continue
            if quote:
                if c == "\\":
                    j += 2
                    continue
                if c == quote:
                    quote = ""
                j += 1
                continue
            # not in a comment or string
            if c == "/" and nxt == "/":
                break  # rest of the line is a comment
            if c == "/" and nxt == "*":
                in_block_comment = True
                j += 2
                continue
            if c == '"' or c == "'":
                quote = c
                j += 1
                continue
            if c == "{":
                depth += 1
                started = True
            elif c == "}":
                depth -= 1
                if started and depth == 0:
                    return idx + 1
            j += 1
    return None


def anchor_extent(lines: list[str], start_line: int) -> tuple[int, int]:
    """(start, end) 1-based inclusive for an anchor at `start_line`: its block if it opens one,
    else just its own line."""
    end = block_end(lines, start_line)
    if end is None or end < start_line:
        return (start_line, start_line)
    return (start_line, end)


def resolve(lines: list[str], anchor: str, kind: str) -> list[dict]:
    """Every definition of `anchor`, each with its line and brace extent.

    Extent rules, so a match's range is its own body and never a neighbouring block:
      * "lit"    - a marker comment / global / `int main`: the match LINE only. A literal also
        matches use sites (e.g. `strata::metal_engine::set_model_shard(...)`), and brace-matching
        from a use site runs to whatever `}` balances last - meaningless, so no extent.
      * "struct" - a forward declaration (`struct X;`, no `{` on the line) reports its line only;
        the real definition (`struct X {`) gets its brace extent.
      * "lam" / "func" - the brace-balanced body (the lambda's / function's `{ ... }`).
    """
    out = []
    for ln in find_definitions(lines, anchor, kind):
        if kind == "lit":
            out.append({"line": ln, "start": ln, "end": ln})
            continue
        if kind == "struct" and "{" not in lines[ln - 1]:
            out.append({"line": ln, "start": ln, "end": ln})   # forward declaration
            continue
        start, end = anchor_extent(lines, ln)
        out.append({"line": ln, "start": start, "end": end})
    return out


# Regions a P4/P5 unit already moved out of generate.cpp (int-14f): the anchor is looked up in its new home.
MOVED: dict[str, str] = {
    # main()'s load half (docs/design/qfn-host-units/unit-1-one-card-greedy.md)
    "R02": "engines/qfn/src/program/load_helpers.cpp",   # under_wddm
    "R03": "engines/qfn/src/program/load_helpers.cpp",   # vram_free_note
    "R10": "engines/qfn/src/program/load_helpers.cpp",   # usage
    "R15": "engines/qfn/src/program/load_helpers.cpp",   # drive_pool
    "R14": "models/qfn/qfn_engine.hpp",   # Drive
    "R06": "models/qfn/qfn_tier.cpp",     # pin_blobs
    "R37": "models/qfn/qfn_prompt.cpp",   # decide_split_ring
    "R38": "models/qfn/qfn_prompt.cpp",   # init_prompt_paths
    "R17": "models/qfn/qfn_engine.hpp",   # GpuStage
    "R90": "models/qfn/qfn_engine.hpp",   # HostReliefScope
    "R29": "models/qfn/qfn_engine.cpp",   # load_stage_weights
    "R32": "models/qfn/qfn_engine.cpp",   # solo_host_fit
    "R33": "models/qfn/qfn_engine.cpp",   # shrink_to
    "R34": "models/qfn/qfn_engine.cpp",   # run_head
    "R86": "models/qfn/qfn_engine.cpp",   # the stages' weights
    "R87": "models/qfn/qfn_engine.cpp",   # CUDA0's session
    "R89": "models/qfn/qfn_engine.cpp",   # node_of
    "R91": "models/qfn/qfn_engine.cpp",   # SAGUARO_LOOKAHEAD_K
    "R04": "engines/qfn/src/spec/draft_glue.cpp",        # df2_vram_note (P4 spec/ move)
    "R11": "engines/qfn/src/spec/draft_glue.cpp",        # chain_tail
    "R12": "engines/qfn/include/saguaro_qfn/turbo/registry.hpp",   # Turbo (strata::turbo)
    "R30": "engines/qfn/src/exec/split_search.cpp",        # carve_bytes (P4 exec/ move)
    "R31": "engines/qfn/src/sched/group_policy.cpp",     # batch_groups_for (P4 sched/ move)
    "R63": "engines/qfn/src/sched/group_policy.cpp",     # decode_turn (p4-unit-7)
    "R18": "engines/qfn/src/platform/host_telemetry.cpp",   # mem_sample (P4 platform/ move)
    "R19": "engines/qfn/src/platform/host_telemetry.cpp",   # drive_read_gbps (P4 platform/ move)
    "R22": "engines/qfn/src/conv/checkpoint.hpp",   # CheckpointPool (P4 conv/ move)
    "R24": "engines/qfn/src/model/control_vectors.cpp",  # load_control_vectors (P4 model/ move)
    "R35": "engines/qfn/src/mem/chunk_plan.cpp",         # slots_from_bytes (P4 mem/ move)
    "R67": "engines/qfn/include/saguaro_qfn/serve/admission_parse.hpp",   # adm_parse (P4 serve/ move; the unit's functions are header-inline templates - BSlot/PfPart are generate.cpp's main()-local types)
    "R08": "engines/qfn/include/saguaro_qfn/obs/batch_stall.hpp",   # BatchStallWatch (P4 obs/ move; SwapHome stays - device type)
    "R21": "engines/qfn/src/obs/batch_stall.cpp",              # stall_report (P4 obs/ move).  R20 (g_req_vram_free_mib/
                                                               # kVramSafeMib) co-located with stall_report in the same cpp,
                                                               # but its #2065 call sites keep the lit anchor resolving in
                                                               # generate.cpp, so no MOVED entry is needed for R20.
    "R41": "engines/qfn/src/conv/session_identity.cpp",        # session_identity (P4 conv/ move)
    "R16": "engines/qfn/include/saguaro_qfn/exec/stage_serve.hpp",  # StageServe (P4 exec/ move; the type is a template over
                                                               # generate.cpp's file-local Drive - the anchor resolves in
                                                               # the header, strata::exec)
    "R71": "engines/qfn/src/sched/read_run.cpp",           # sync_stages (P4 sched/ move; the map's M10 core - read (with
                                                               # its nested run), deeper and the region's five read-beat
                                                               # statics joined it, the statics as the file's accessors)
    # P4 split's M1 (PLAN-p4-qfn-host-api step 1; the map's config/ leaf): the Options struct + its helpers moved out
    # of generate.cpp's anonymous namespace into saguaro_qfn/config/ (include/saguaro_qfn/config/ + src/config/).  The struct
    # rides the header; the three functions' definitions are in the two .cpp seats.
    "R85": "engines/qfn/include/saguaro_qfn/config/options.hpp",  # Options (M1; the struct's seat)
    "R09": "engines/qfn/src/config/options.cpp",             # apply_repeatable (M1)
    "R13": "engines/qfn/src/config/options.cpp",             # parse_i64_list (M1)
    "R05": "engines/qfn/src/config/env.cpp",                 # elastic_slots_mode + the read-once env helpers (M1; the
                                                               # env reads ride the .cpp - the map's C5)
    # P4 split's M2 (PLAN-p4-qfn-host-api step 2; the map's platform/): R25's probes + the warm-thread globals moved
    # out of generate.cpp's anonymous namespace into saguaro_qfn/platform/ (PcieAuto rides the header).  R86's placement
    # half moved with it, but R86's lit anchor (THE STAGES' WEIGHTS...) sits in the trim half, which stays - so, as
    # R20, no MOVED entry is needed for R86.
    "R25": "engines/qfn/src/platform/pcie_probe.cpp",       # probe_pcie_h2d_gbps (M2; PcieAuto's seat is the header)
}


def run(path: Path, only_region: str | None = None, only_anchor: str | None = None) -> list[dict]:
    lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
    results = []
    for region, anchor, kind in MANIFEST:
        if only_region and region != only_region:
            continue
        if only_anchor and anchor != only_anchor:
            continue
        defs = resolve(lines, anchor, kind)
        moved_to = None
        if not defs and region in MOVED and path == DEFAULT_FILE:
            home = ROOT / MOVED[region]
            if home.exists():
                home_lines = home.read_text(encoding="utf-8", errors="replace").split("\n")
                defs = resolve(home_lines, anchor, kind) or resolve(home_lines, anchor, "func")   # (a moved lambda is a function)
                moved_to = MOVED[region] if defs else None
        results.append({
            "moved_to": moved_to,
            "region": region,
            "anchor": anchor,
            "kind": kind,
            "found": len(defs) > 0,
            "defs": defs,
        })
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--file", default=str(DEFAULT_FILE), help="the source file (default: generate.cpp)")
    ap.add_argument("--region", help="only this region id (e.g. R57)")
    ap.add_argument("--anchor", help="only this anchor name")
    ap.add_argument("--check", action="store_true", help="exit 1 if any anchor is missing")
    ap.add_argument("--json", action="store_true", help="JSON output")
    args = ap.parse_args(argv)

    path = Path(args.file)
    if not path.exists():
        print(f"gen_region_map: no such file: {path}", file=sys.stderr)
        return 2
    results = run(path, args.region, args.anchor)

    missing = sum(1 for r in results if not r["found"])
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            if r["found"]:
                spans = ", ".join(f"{d['start']}-{d['end']}" for d in r["defs"])
                lines_s = ", ".join(str(d["line"]) for d in r["defs"])
                print(f"{r['region']:>4}  {r['anchor']:<24} [{r['kind']:<6}]  def@{lines_s:<12} range {spans}"
                      + (f"  (moved: {r['moved_to']})" if r.get("moved_to") else ""))
            else:
                print(f"{r['region']:>4}  {r['anchor']:<24} [{r['kind']:<6}]  MISSING")
    if args.check and missing:
        print(f"gen_region_map: {missing} anchor(s) missing", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())