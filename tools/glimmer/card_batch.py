"""tools/glimmer/card_batch.py - the GL0.9 card batch's shared machinery (PLAN-gl0-9-tuning.md).

    ./tools/glimmer/card_batch_mortar.py --dry-run   # the plan + the fake-backend dry run
    ./tools/glimmer/card_batch_paul.py  --dry-run

THE BATCH (the plan: "Write the card batch the manager runs afterwards: one short script per host
(mortar ~1 h, Paul ~1 h idle-only, Q11), what each row measures and the pass bar; do NOT run it").
One row per measurement, every row carrying what it measures and its pass bar; the two host scripts
(card_batch_mortar.py, card_batch_paul.py) are the batch's per-host faces.  The batch MEASURES, it
does not decide: a candidate joins tuning/glimmer.toml's row only under the house admission rule -
faster or equal on the card AND its output within the rounding spread (runtime/tuning/qfn.toml's
sm_61 note), the IL tables' 3% rule (mmvq_il_table.hpp) and, where the goldens pin the path, the
manifest's 1e-5 bar (REPORT-gl0-1-fixtures.md's fixtures).  The manager runs the rows on the host;
the script itself never touches a card.

THE FAKE BACKEND (the plan's test: "the card-batch scripts dry-run on the fake backend").  The
dry run's measurement backend is the tree's fake-device contract applied to the batch's
measurements - the same role src/gpu/fake's maya::gpu::fake plays for the device code (glm_fake_host_test's
pattern: a configurable device, timed no-ops, nothing real): no card, no real measurement, a
scripted stand-in figure per row, nothing launched, every result marked fake.  It proves the batch's
mechanics - the row iteration, the budget, the bar grading, the result table - end to end on a
CPU-only box, before the manager takes the batch to mortar or Paul.  The real measurement is the
manager's card-side work; each row names its seam (the ctest modules and mmvq_il_parity exist in
the tree; a row whose bench is owed says so).

THE RESULT TABLE.  run_dry / the manager's real run produce one JSON: per row {row, host, status,
figure, bar, note, fake}.  status: pass / fail / skip (the seam not built) / report (a figure the
batch reports and the manager rules on) - never an abort (D-005's shape: the batch says so once,
the rest runs).
"""
from __future__ import annotations

import json
import pathlib
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]

# The manifest's bar for the goldens-pinned seams (REPORT-gl0-1-fixtures.md) and the q8_1 format's
# own bar (gl0-4's); the IL tables' 3% rule (mmvq_il_table.hpp); the P40's streaming ceiling
# (llama.cpp #35228: 317 GB/s measured, 277.5 = 87.5% reached).
BAR_REL = 1e-5
BAR_Q81_REL = 0.1
BAR_IL_PCT = 3.0
P40_CEILING_GBPS = 317.0
P40_REG_LIMIT = 65536          # registers per SM on sm_61 (#35224: 1024 x 72 > 65,536 refused)

# ---- the rows.  Each: name, host, op (the kernel/op the row tunes), kernel (the source), what it
# measures, the candidates (the tuning row's values they sweep), the seam (what runs it - named
# exactly where the tree has it), the bar (the pass figure + its rule), budget_s, idle_only.

MORTAR_ROWS = (
    dict(name="parity_gfx1201", host="mortar",
         op="the family's kernels on gfx1201 (the standing on-card parity, not a tuning candidate)",
         kernel="models/glimmer/kernels/linear.cu, glm_attn.cu; src/kernels/cuda/glimmer_attn.cu, "
                "glimmer_prefill.cu",
         measures="the goldens-pinned seams' worst rel against the CPU twin on the card (the WMMA "
                  "paths where the device has them)",
         candidates=(),
         seam="the glimmer ctest modules in a GPU build (glimmer_linear_fixture_test, "
              "glm_attn_ref_test, glm_prefill_ref_test, glimmer_prefill_parity) - C1's null-weight "
              "guard fixed first (gl0-4's review finding; the fix landed on gl0-4-shared, whose "
              "REPORT names it)",
         bar=dict(kind="rel", metric="worst_rel", rule=f"<= {BAR_REL} on the goldens-pinned seams; the "
                                              f"q8_1 seam <= {BAR_Q81_REL} (its format bar)"),
         budget_s=600, idle_only=False),
    dict(name="gemv_il_rows_gfx1201", host="mortar",
         op="the v_dot4 GEMV's rows-a-warp (tuning/glimmer.toml gfx1201: gemv_il_rows)",
         kernel="engines/qfn/src/kernels/cuda/native_mmvq.cu (the HIP build; v_dot4 via "
                "include/saguaro/hip_compat)",
         measures="per (type, ncols, n_out class) the rows count (1/2/4) whose time beats "
                  "native_mmvq's by >= 3% on Glimmer's decode/verify shapes (n_in 4096..19968, "
                  "n_out 256..202048, ncols 1..16)",
         candidates=("gemv_il_rows",),
         seam="mmvq_il_parity --bench --emit-table on the card build (the table's own seam; "
              "docs/MMVQ_IL_TABLE.md's rule) - a gfx12 entry it prints is the row's winner",
         bar=dict(kind="identical", metric="delta_pct", rule=f"adopt a cell only where >= "
                                                     f"{BAR_IL_PCT}% faster AND bitwise identical "
                                                     "(every IL entry is); else 0"),
         budget_s=900, idle_only=False),
    dict(name="gemv_rows_per_block_gfx1201", host="mortar",
         op="the Q4_K GEMV ncols=1's rows-per-block and tile (tuning/glimmer.toml gfx1201: "
            "gemv_rows_per_block, gemv_tile)",
         kernel="engines/qfn/src/kernels/cuda/native_mmvq.cu:2936-2945 (the ncols=1 dispatch; the "
                "SmallK gate n_in < 2048 excludes every Glimmer shape)",
         measures="the Q4_K GEMV's decode time at rows_per_block {1, 2, 4, 8} and the tile the "
                  "bench exposes on Glimmer's shapes (llama.cpp #35228's rows_per_block=4 won "
                  "+6.4% on the P40's dp4a path - the v_dot4 path owes its own measurement)",
         candidates=("gemv_rows_per_block", "gemv_tile"),
         seam="the card build's MMVQ bench with the gate widened per candidate (the widening is the "
              "row's own follow-up code change, admitted by this row's figure)",
         bar=dict(kind="identical", metric="delta_pct", rule=f"adopt the best only where >= "
                                                    f"{BAR_IL_PCT}% over rows=1 AND the greedy "
                                                    "output is verbatim identical (#35228's gate)"),
         budget_s=600, idle_only=False),
    dict(name="wmma_chunk_gfx1201", host="mortar",
         op="the WMMA prefill/decode's chunk bound (tuning/glimmer.toml gfx1201: wmma_chunk)",
         kernel="src/kernels/cuda/glimmer_prefill.cu:15-18 (the #35129 per-tile key loop), "
                "glimmer_decode_body.cuh's TC path",
         measures="the WMMA path's bits at chunk/ubatch {64, 128, 256} against the CPU twin (the "
                  "#35129 gfx1201 hazard class: FA falls off past ubatch 64) and the timing at each",
         candidates=("wmma_chunk",),
         seam="the glimmer prefill/decode parity modules in a GPU build at the three chunks "
              "(glimmer_prefill_parity's chunk numbers; the family's golden seams at 1e-5)",
         bar=dict(kind="chunk", metric="worst_rel", rule=f"<= {BAR_REL} at every chunk > 64 (the "
                                                "per-tile loop holds) AND the timing within +2% of "
                                                "chunk=64; lift the bound on a pass"),
         budget_s=900, idle_only=False),
    dict(name="slice_overlap_9800x3d", host="mortar",
         op="the dense CPU slice's FFN share (tuning/glimmer.toml x86_64: cpu_slice_share; Q8)",
         kernel="models/glimmer/kernels/cpu_slice.cpp (the AVX-512 tier on the 9800X3D)",
         measures="the slice's CpuSliceStats (ms, macs) at shares {5, 10, 15, 20, 25}% beside the "
                  "card's ms a step, feeding tools/glimmer/slice_share.py's crossover (the plan's "
                  "figures: ~24 ms card, ~19 ms CPU at 10% -> s* ~= 12.6%); the q8_1 form takes each "
                  "share as a whole 32-row window (slice_share.rows_for_share_q8 - ffn_share_q "
                  "refuses any other)",
         candidates=("cpu_slice_share",),
         seam="the slice bench on the 9800X3D (glimmer_cpu_slice_test's ffn_share path with stats) "
              "+ the card's decode step time - owed: the bench harness (the stats API exists)",
         bar=dict(kind="crossover", metric="crossover_pct", rule="the measured crossover within +/- 2 "
                                                        "points of the model's AND Q8a's 10% hides "
                                                        "(cpu_ms <= card_ms); the winner (Q8a vs "
                                                        "Q8b, G3's same round) replaces the row's "
                                                        "initial"),
         budget_s=600, idle_only=False),
)

PAUL_ROWS = (
    dict(name="reg_check_sm61", host="paul",
         op="the build's register pressure on sm_61 (llama.cpp #35224's lesson)",
         kernel="engines/qfn/src/kernels/cuda/native_mmvq.cu (__launch_bounds__(WARPS*WARP, 1) on "
                "every MMVQ kernel), models/glimmer/kernels/linear.cu (32-thread norm blocks)",
         measures="per kernel the register count x its block threads, and any spill (cuobjdump "
                  "--dump-resource-usage on the card build; #35224: 1024 x 72 = 73,728 > 65,536 "
                  "refused the launch on the P40)",
         candidates=(),
         seam="cuobjdump on the P40 build's objects (a build-side check, no card time)",
         bar=dict(kind="regs", metric="max_regs_x_threads", rule=f"<= {P40_REG_LIMIT} on every kernel "
                                                         "AND no spill (STACK:0 LOCAL:0)"),
         budget_s=300, idle_only=True),
    dict(name="parity_sm61", host="paul",
         op="the family's kernels on sm_61 (the FP32 paths; sm_61 cuts fp16, CFG-5's example)",
         kernel="models/glimmer/kernels/linear.cu, glm_attn.cu; src/kernels/cuda/glimmer_attn.cu, "
                "glimmer_prefill.cu (the portable FP32 warp paths on sm_61)",
         measures="the goldens-pinned seams' worst rel against the CPU twin on the card",
         candidates=(),
         seam="the glimmer ctest modules in a GPU build (the FP32 paths; C1 fixed first)",
         bar=dict(kind="rel", metric="worst_rel", rule=f"<= {BAR_REL} on the goldens-pinned seams; the "
                                              f"q8_1 seam <= {BAR_Q81_REL}"),
         budget_s=600, idle_only=True),
    dict(name="mmvq_rows_pascal", host="paul",
         op="the dp4a MMVQ's rows-per-block (tuning/glimmer.toml sm_61: mmvq_rows_per_block)",
         kernel="engines/qfn/src/kernels/cuda/native_mmvq.cu:2936-2945 (ROWS=1 for every Glimmer "
                "shape; #35228's rows_per_block=4 is the candidate)",
         measures="the Q4_K MMVQ's decode time + effective GB/s at rows_per_block {1, 2, 4, 8} on "
                  "Glimmer's shapes, and the greedy output's hash per candidate",
         candidates=("mmvq_rows_per_block",),
         seam="the card build's MMVQ bench with the gate widened per candidate (#35228 measured "
              "+6.4%, 277.5 GB/s = 87.5% of the ceiling, greedy verbatim - ours owes the run)",
         bar=dict(kind="identical", metric="delta_pct", rule=f"adopt the best only where >= "
                                                    f"{BAR_IL_PCT}% over rows=1 AND the greedy "
                                                    "output verbatim identical; report the "
                                                    "effective GB/s against the ceiling"),
         budget_s=900, idle_only=True),
    dict(name="mmvq_bandwidth_sm61", host="paul",
         op="the Q4_K block header's load shape (tuning/glimmer.toml sm_61: "
            "mmvq_header_coalesce; llama.cpp #35227)",
         kernel="engines/qfn/src/kernels/cuda/native_mmvq.cu:571-604 (q4_q8_dot reads the 16-byte "
                "header's scales[jm]/[jm+2]/[jm+4] + dm as separate loads; #35227's uint4 "
                "coalescing won +5.6% on tg128)",
         measures="the Q4_K MMVQ's effective bandwidth on Glimmer's shapes - if it is already near "
                  "the ceiling the header load is not the bound and the coalescing stays out",
         candidates=("mmvq_header_coalesce",),
         seam="the card build's MMVQ bench's bandwidth figure (the same bench as the rows row)",
         bar=dict(kind="report", metric="gbps", rule=f"report the GB/s and the % of the "
                                            f"{P40_CEILING_GBPS:.0f} GB/s ceiling; adopt the "
                                            "coalescing only below ~87% of the ceiling AND its "
                                            "parity bitwise"),
         budget_s=600, idle_only=True),
    dict(name="attn_fp32_tiles_sm61", host="paul",
         op="the FP32 attention's tiles (tuning/glimmer.toml sm_61: attn_fp32_splits, "
            "attn_fp32_chunk)",
         kernel="include/saguaro/kernels/glimmer_splitk.hpp (the split-K policy), "
                "glimmer_prefill_body.cuh's warp path",
         measures="the decode split-K splits and the prefill warp-path chunk on the P40's FP32 "
                  "paths - time per candidate and the worst rel against the CPU twin (the split "
                  "count changes the reduction order, so the bar is the goldens' bar, not bitwise)",
         candidates=("attn_fp32_splits", "attn_fp32_chunk"),
         seam="the glimmer attention/prefill parity modules in a GPU build at the candidate tiles",
         bar=dict(kind="delta_rel", metric="delta_pct", rule=f"adopt a tile only where >= "
                                                    f"{BAR_IL_PCT}% over the default AND worst_rel "
                                                    f"<= {BAR_REL} against the CPU twin"),
         budget_s=900, idle_only=True),
)

ROWS_BY_HOST = {"mortar": MORTAR_ROWS, "paul": PAUL_ROWS}

# The hosts' protocol lines (the manager's card protocol; the batch prints them with the plan).
PROTOCOL = {
    "mortar": ("mortar (9070 XT, gfx1201 + the 9800X3D): the card batch takes the card only when "
               "the desktop's own model is not mid-answer (D-008: a game wins - pause it, give back "
               "K/V; the weights stay until the idle unload).  ~1 h; the slice row runs on the "
               "9800X3D beside the card's."),
    "paul": ("Paul (Tesla P40, sm_61): IDLE ONLY (Q11) - the card tests run when the box is idle, "
             "never during its work.  ~1 h.  GPU 0 is never touched (issues #14/#15 are that box's "
             "two ports)."),
}


def rows_of(host: str):
    return ROWS_BY_HOST[host]


def budget_s(host: str) -> int:
    return sum(r["budget_s"] for r in rows_of(host))


def render_plan(host: str) -> str:
    """The batch's plan: the protocol, every row with what it measures, its candidates, its seam and
    its pass bar, the budget, and the admission rule the winners join tuning/glimmer.toml's row by."""
    out = [f"# the GL0.9 card batch - {host}", ""]
    out.append(PROTOCOL[host])
    out.append("")
    mins = budget_s(host) // 60
    out.append(f"{len(rows_of(host))} rows, ~{mins} min of card time.  The batch measures, it does "
               f"not decide: a candidate joins tuning/glimmer.toml's row only under the house "
               f"admission rule - faster or equal on the card AND its output within the rounding "
               f"spread - the IL tables' 3% rule and, where the goldens pin the path, the "
               f"manifest's 1e-5 bar.")
    out.append("")
    for r in rows_of(host):
        out.append(f"## {r['name']}" + ("  [idle-only]" if r["idle_only"] else ""))
        out.append(f"   op:       {r['op']}")
        out.append(f"   kernel:   {r['kernel']}")
        out.append(f"   measures: {r['measures']}")
        if r["candidates"]:
            out.append(f"   candidates: {', '.join(r['candidates'])} (tuning/glimmer.toml)")
        out.append(f"   seam:     {r['seam']}")
        out.append(f"   bar:      {r['bar']['metric']}: {r['bar']['rule']}")
        out.append(f"   budget:   {r['budget_s'] // 60} min")
        out.append("")
    out.append("A row whose seam is not built is SKIP, never an abort (D-005's shape); the batch "
               "runs the rest.  Results: one JSON, per row {row, host, status, figure, bar, note, "
               "fake}.")
    return "\n".join(out) + "\n"


def grade(row: dict, figure) -> str:
    """The row's status from its measured figure, per the row's bar kind.  figure: a number or a
    dict per the kind (the compound rows carry their parts).  The bars are the plan's; a figure
    that does not meet its bar is "fail", the batch never hides it."""
    kind = row["bar"]["kind"]
    if kind == "rel":                       # the parity rows: worst rel against the CPU twin
        rel = figure.get("worst_rel", 1.0) if isinstance(figure, dict) else figure
        return "pass" if rel <= BAR_REL else "fail"
    if kind == "chunk":                     # the WMMA chunk row: the rels at chunk > 64 + timing
        return "pass" if (figure.get("worst_rel", 1.0) <= BAR_REL
                          and figure.get("time_delta_pct", 99.0) <= 2.0) else "fail"
    if kind == "identical":                 # the GEMV rows: a speed delta + the identity gate
        return "pass" if (figure.get("delta_pct", 0.0) >= BAR_IL_PCT
                          and figure.get("identical", False)) else "fail"
    if kind == "delta_rel":                 # the attention tiles: a speed delta + the rel bar
        return "pass" if (figure.get("delta_pct", 0.0) >= BAR_IL_PCT
                          and figure.get("worst_rel", 1.0) <= BAR_REL) else "fail"
    if kind == "regs":                      # the register row: the launch limit + no spill
        return "pass" if (figure.get("max_regs_x_threads", P40_REG_LIMIT + 1) <= P40_REG_LIMIT
                          and not figure.get("spill", True)) else "fail"
    if kind == "crossover":                 # the slice row: the model vs the measurement + the hide
        return "pass" if (abs(figure.get("measured_pct", 99.0) - figure.get("model_pct", -99.0))
                          <= 2.0 and figure.get("hides_at_10pct", False)) else "fail"
    if kind == "report":                    # the bandwidth row: a figure the manager rules on
        return "report"
    return "fail"


class FakeBackend:
    """The dry run's measurement backend: the tree's fake-device contract applied to the batch
    (src/gpu/fake's role for the device code, glm_fake_host_test's pattern) - no card, no real
    measurement, a scripted stand-in figure per row, nothing launched.  Every result it gives is
    marked fake; the real figures are the manager's card-side work."""

    # the scripted stand-in figures: every row's pass case, one row (parity_sm61) a fail case so
    # the dry run exercises both sides of the grading.
    figures = {
        "parity_gfx1201": 4.0e-7,
        "gemv_il_rows_gfx1201": dict(delta_pct=4.5, identical=True),
        "gemv_rows_per_block_gfx1201": dict(delta_pct=6.4, identical=True),
        "wmma_chunk_gfx1201": dict(worst_rel=8.0e-7, time_delta_pct=0.4),
        "slice_overlap_9800x3d": dict(measured_pct=12.8, model_pct=12.6, hides_at_10pct=True),
        "reg_check_sm61": dict(max_regs_x_threads=65536, spill=False),
        "parity_sm61": 2.0e-5,            # the fail case: past the 1e-5 bar
        "mmvq_rows_pascal": dict(delta_pct=5.6, identical=True),
        "mmvq_bandwidth_sm61": 277.5,
        "attn_fp32_tiles_sm61": dict(delta_pct=3.5, worst_rel=4.4e-7),
    }

    def measure(self, row: dict):
        return dict(row=row["name"], figure=self.figures[row["name"]], fake=True,
                    note="fake backend - no card, no real measurement (src/gpu/fake's contract)")


def run_dry(host: str, out_path=None):
    """The batch's dry run on the fake backend: every row measured by the stand-in, graded, and the
    result table written (JSON).  Returns the results list.  out_path: where the table goes (the
    caller's; under scratch/ by the scripts' convention)."""
    backend = FakeBackend()
    results = []
    for row in rows_of(host):
        m = backend.measure(row)
        results.append(dict(row=row["name"], host=host, status=grade(row, m["figure"]),
                            figure=m["figure"], bar=row["bar"], note=m["note"], fake=True))
    if out_path is not None:
        out_path = pathlib.Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(dict(host=host, fake=True,
                                            budget_s=budget_s(host),
                                            generated=time.strftime("%Y-%m-%dT%H:%M:%S"),
                                            results=results), indent=1) + "\n", encoding="utf-8")
    return results