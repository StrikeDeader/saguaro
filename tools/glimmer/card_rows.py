"""tools/glimmer/card_rows.py - the GL1.7 card harness rows (ref/PLAN-glimmer.md's GL1.7 row, as
PLAN-gl1-7-harness.md names it): G2 KL vs the CPU reference (both K/V formats, both activation
paths, each offered file), needle at 256K / 1M, G3 PERF-3 rows per host and layout, G4 1M smoke +
pictures (GPU and CPU encode) + video + drafting, GM, and the load-based parity test.  Written,
unit-tested on canned outputs, NOT run (no card): the manager takes the rows to the hosts.

THE ROWS.  One row per measurement, every row carrying what it measures, its seam (the tool that
runs it - named exactly where the tree has it, "owed" where the tree does not yet), its bar and its
budget.  The bars are the plan's and the gate's, called and never copied:

  * G2's KL bar is tools/gate/g2.py's pass_rule (mean KL <= max(1.5 x the same session's
    base-vs-base floor, 1e-3 nats) - SPEC's E1 row, docs/DIVERGENCE.md's bar);
  * G3's tolerance is tools/gate/g3.py's (PERF-1's ~3-5 % read as 5 %);
  * G4/GM/LOAD's step verdicts are tools/gate/g4.py's pass_rule (a step's exit code is its
    verdict; 77 = SKIP, the step does not apply).

The hosts are the plan's: mangonel (4x T4 - TP4, TP2 x 2 stages, one pair TP2, and the ggml-org
Q8_0 option, Q5/Q6), mortar (9070 XT + 9800X3D - Q8's (a) vs (b), the CPU encode default, Q9) and
Paul (the P40, idle-only, Q11).  The Mac is NOT a row here: its Glimmer work is metal-unify's
(Q12, 3-5 h there), not this job's.

THE FAKE BACKEND (the job's test: "unit-tested on canned outputs, not run (no card)").  The dry
run's measurement backend is the tree's fake-device contract applied to the rows - card_batch.py's
pattern (GL0.9): no card, no real measurement, a scripted stand-in figure per row, every result
marked fake.  It proves the rows' mechanics - the row iteration, the budget, the bar grading, the
result table - end to end on a CPU-only box, before the manager takes the rows to a host.  The real
measurement is the manager's card-side work; each row names its seam.

THE RESULT TABLE.  run_dry / the manager's real run produce one JSON: per row {row, host, gate,
status, figure, bar, note, fake}.  status: pass / fail / report (a figure the batch reports and the
manager rules on) - never an abort (D-005's shape: the batch says so once, the rest runs).
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "gate"))
import g2 as G2  # noqa: E402  (the KL bar, called and never copied: g2.pass_rule)
import g3 as G3  # noqa: E402  (PERF-1's tolerance, called and never copied)
import g4 as G4  # noqa: E402  (the step verdict rule, called and never copied: g4.pass_rule)

# ---- the bars, from the gates and the plan (ref/PLAN-glimmer.md section 7's "Gates" + section 3).
BAR_KL_RATIO = G2.BAR_RATIO_DEFAULT     # 1.5 - SPEC's E1 row, docs/DIVERGENCE.md's bar
NAT_FLOOR = G2.NAT_FLOOR                # 1e-3 nats - p100_kl.py's own floor
TOL_PERF = G3.TOLERANCE_DEFAULT         # 0.05 - PERF-1's same-build noise, read as its upper end
SKIP_RC = G4.SKIP_RC                    # 77 - a step that does not apply (g4.py's convention)

# The prompts G2's KL runs at (PLAN-glimmer section 7: "Prompts 2K / 32K / 120K").
KL_PROMPTS = ("2K", "32K", "120K")
# The K/V formats both checked (Q3: INT4 g32 as trained = the default, INT8 the config setting;
# "INT4 stays the default as trained").  Bytes a token, PLAN-glimmer section 3's table.
KV_FORMATS = {
    "int4_g32": ("the trained global K/V format: per token and K/V head, INT4 per 32 on head_dim, "
                 "FP16 scale + FP16 fractional offset (Q3's default); 4,160 B a token across the 13 "
                 "global layers", 4160),
    "int8": ("the INT8 K/V config setting (Q3); 6,760 B a token", 6760),
}
# The activation paths (Q4: q8_1 per 32 - llama.cpp's - first for bring-up parity; then the trained
# per-token symmetric INT8 as the default per arch where G2 holds, GL0.10).
ACT_PATHS = {
    "q8_1": ("llama.cpp's q8_1 per-32 activations - the bring-up base, exact against the G2 base "
             "(Q4 step 1)"),
    "int8_per_token": ("the trained per-token symmetric INT8 activations (Q4 step 2, GL0.10): the "
                       "default per arch where G2 holds; the result per arch goes into the tuning "
                       "tables (tuning/glimmer.toml)"),
}
# The PERF-3 arm list (PLAN-glimmer section 7's G3: "1/2/4 conversations, 8K/32K reads, TTFT under
# load, decode during a 65K read, resume, edits"; ARCH 15.1's G3 row adds "read beside" and "lone
# chat after a neighbour" - the row names both as extensions).
PERF3_ARMS = ("decode 1", "decode 2", "decode 4", "8K read", "32K read", "TTFT under load",
              "decode during a 65K read", "resume", "edit")
PERF3_EXTENSIONS = ("read beside", "lone chat after a neighbour")   # ARCH 15.1's G3 row, beyond the plan's list

# ---- the published files (Q5: Saguaro makes none; every file is a published one, importable as
# published - sha256 + revision, KL per file).  "offered" = what the setup offers today (the GL1.6
# catalog, tools/glimmer/models.json on that branch, is the authority once it lands); the rest are
# importable and KL-checked per file when one is imported.
FILES = {
    "meta_q4_k": dict(
        file="Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        repo="meta-models/Muse-Glimmer-1.5-30B-GGUF", revision="916bf4e6737f",
        offered_on=("mangonel", "mortar", "paul"),
        what=("Meta's INT4 Q4_K - the default on every host (Q5), with its DFlash-2 drafter (Q4_K) "
              "and the mmproj; the G2 base is THIS file on llama.cpp's CPU (FP16 K/V, F32 logits "
              "saved once)"),
    ),
    "ggmlorg_q8_0": dict(
        file="Muse-Glimmer-1.5-30B-Q8_0.gguf",
        repo="ggml-org/Muse-Glimmer-1.5-30B-GGUF", revision="4d7120d7c927",
        offered_on=("mangonel",),
        what=("ggml-org's Q8_0 (29.6 GB) - the high-accuracy option offered on mangonel alone "
              "(Q5), checked against the same Q4_K CPU base"),
    ),
}
IMPORTABLE = ("ggml-org Q4_K_M (19.3 GB) and BF16 (29.6 GB); unsloth UD-IQ2_XXS (10.7 GB) .. "
              "UD-Q6_K_XL (26.3 GB) and Q8_0 - importable as published (sha256 + revision), KL per "
              "file when one is imported (Q5); unsloth's NVFP4 files target Blackwell FP4 tensor "
              "cores - not for our cards, recognised never offered")

# ---- the G2 reference (PLAN-glimmer section 7: "base = llama.cpp on mangonel's CPU, the same Q4_K
# file, FP16 K/V; F32 logits saved once.  Bar = 1.5 x the base-vs-base floor.").  The reference run
# itself is the manager's: ~10-20 tok/s on mangonel's 20 AVX1 cores, so the 2K + 32K + 120K prompts
# take ~3-5 h of CPU - run idle, below the agents, never during a timing test (the plan's own words).
REFERENCE = dict(
    what=("the llama.cpp CPU reference: master pinned at 6e57182938 (re-pin before G2 to the newest "
          "master with no Glimmer fix in the 48 h after it, section 8), the same Meta Q4_K file, "
          "FP16 K/V, F32 logits saved once at the 2K / 32K / 120K prompts"),
    seam=("tools/glimmer/goldens.py's llama_ref path produced the slice goldens (GL0.1, pinned "
          "3cf03257); the real-model reference is the manager's CPU run over the full file - the "
          "dump lands beside the slice goldens, sha256-pinned in its manifest"),
    floor=("the base-vs-base floor is the same session's: the reference arm answered a second time "
           "from a second load (g2.py's ask - 'the only thing a KL means anything against').  "
           "Open question for the manager: the plan says the floor is base-vs-base with base = the "
           "CPU reference, whose logits are saved once; the same-session reading (p100_kl.py's "
           "--floor, a second run of the reference arm) is what the row carries.  Either way the "
           "bar is g2.pass_rule: KL <= max(1.5 x floor, 1e-3 nats)"),
)

# The llama.cpp comparison arm for the K/V formats (section 7: "both checked against the FP16 base
# and against llama.cpp with #35154's q4_1 global / F16 SWA").  #35154 is OPEN - the row names it.
LLAMACPP_KV_ARM = ("llama.cpp with #35154's q4_1 global K/V / F16 SWA (the PR is open - the arm "
                   "exists when it merges; until then the FP16-K/V base is the only comparison)")

# ---- the per-host protocol (the manager's card protocol; the plan prints it with the rows).
PROTOCOL = {
    "mangonel": ("mangonel (4x Tesla T4, sm_75, CUDA 13.x): clock-locked before any measurement "
                 "(PERF-6; the T4s' pin is 1590 MHz, tools/gate/run.py's HOST_CLOCK_PINS).  Q6: the "
                 "Glimmer llama-swap model is exclusive with Qwen4 - the swap's profile moves, the "
                 "other model's conversations do not.  G3 picks TP4 against TP2 x 2 stages (GR11: "
                 "the cross-socket all-reduce is the risk, TP2 x 2 measured beside it in the same "
                 "round).  Clean stamped builds only (PERF-8)."),
    "mortar": ("mortar (RX 9070 XT, gfx1201, HIP + the 9800X3D): measured UNLOCKED, noted per row "
               "(PERF-6's own exception).  D-008: a game wins - pause it, give back K/V, the weights "
               "stay until the idle unload.  CPU encode by default (Q9: the activation loan does not "
               "fit beside even an empty context); the GPU encode is used when the free VRAM at that "
               "moment covers it, and R1's order on a tight card: (1) free VRAM -> GPU encode; "
               "(2) else park idle conversations' K/V to host RAM, then the asking conversation's "
               "own K/V, encode on the GPU, restore; (3) CPU encode only when the host RAM to hold "
               "the parked K/V is not there either.  G3 picks Q8's (a) against (b) - the faster "
               "becomes the default (Q8)."),
    "paul": ("Paul (Tesla P40, sm_61, CUDA 12.x): IDLE ONLY (Q11) - the card tests run when the box "
             "is idle, never during its work.  GPU 0 is never touched (issues #14/#15 are that box's "
             "two ports).  256K default; 1M allowed for ONE conversation, loud on the context bar "
             "(Q11).  The drafter is on (Q4_K + DFlash-2)."),
}
# The Mac is not here: its Glimmer rows are metal-unify's (Q12 - the ring, INT4 K/V, the gate, the
# softcap, ~11-19 h; 3-5 h of card time within metal-unify, not counted in this plan's).

HOSTS = ("mangonel", "mortar", "paul")


def _row(name, gate, hosts, measures, seam, bar, budget_s, *, what=None, notes=(), idle_only=False,
         arms=()):
    if isinstance(notes, str):
        notes = (notes,)
    return dict(name=name, gate=gate, hosts=hosts, what=what or measures, measures=measures,
                seam=seam, bar=bar, budget_s=budget_s, notes=tuple(notes), idle_only=idle_only,
                arms=tuple(arms))


# ================================================================================================= G2
# The KL matrix: every offered file x both K/V formats x both activation paths, at the 2K / 32K /
# 120K prompts, against the saved CPU reference (Q3 + Q4 + Q5 + section 7's G2).  One row per
# (file, K/V format, activation path); the figure carries the KL per prompt length and the bar
# applies at every length.

def _g2_rows(host: str):
    rows = []
    for fname, finfo in FILES.items():
        if host not in finfo["offered_on"]:
            continue
        for kv, _ in KV_FORMATS.items():
            for act, _ in ACT_PATHS.items():
                rows.append(_row(
                    f"g2_kl_{fname}_{kv}_{act}", "G2", (host,),
                    measures=(f"the mean KL (and top-1 agreement) of the {finfo['file']} arm in "
                              f"{KV_FORMATS[kv][0].split(';')[0]} K/V with {ACT_PATHS[act].split(':')[0]} "
                              f"activations against the saved llama.cpp CPU reference (the same "
                              f"{FILES['meta_q4_k']['file']}, FP16 K/V) at the {' / '.join(KL_PROMPTS)} "
                              f"prompts - every length judged, the worst is the row"),
                    seam=("the engine's F32 logits dump for the arm (GL1.1's Model on saguaro-model - owed: "
                          "the host has no logits dump yet) read by "
                          "tools/card_tests/p100_kl.py's compare (the --ref/--test/--floor dump "
                          "shape), judged by tools/gate/g2.py's pass_rule; the reference dump per "
                          "REFERENCE['seam']"),
                    bar=dict(kind="kl", metric="kl_mean",
                             rule=(f"every prompt length's mean KL <= max({BAR_KL_RATIO} x the "
                                   f"same-session base-vs-base floor, {NAT_FLOOR:g} nats) - "
                                   f"g2.py's rule; also checked against {LLAMACPP_KV_ARM}")),
                    budget_s=450,
                    notes=(f"file: {finfo['what']}",
                           f"K/V: {KV_FORMATS[kv][0]}",
                           f"activations: {ACT_PATHS[act][0]}",
                           "the per-arch activation default is chosen HERE (Q4): where this row "
                           "passes the bar, int8_per_token becomes that arch's default and the "
                           "result goes into tuning/glimmer.toml; where it does not, q8_1 stays "
                           "(GR7)",
                           "the INT4 g32 arm stays the default as trained whatever the numbers say "
                           "(Q3) - the INT8 arm is the setting, checked the same way"),
                ))
    return rows


# The needle rows (section 7: "Beyond 128K: needle retrieval at 256K and 1M (Basalt's method), for
# both K/V formats" - llama.cpp's verified retrieval stops at 128K).  Mortar's 1M is out of fit
# (one conversation up to ~360K, section 6 / Q8), so mortar carries 256K only.
def _needle_rows(host: str):
    rows = []
    lengths = {"mangonel": ("256K", "1M"), "mortar": ("256K",), "paul": ("256K", "1M")}[host]
    for length in lengths:
        for kv, _ in KV_FORMATS.items():
            note_1m = (" - ONE conversation, loud on the context bar (Q11)" if (host == "paul" and length == "1M")
                       else "")
            rows.append(_row(
                f"g2_needle_{length.lower()}_{kv}", "G2", (host,),
                measures=(f"needle retrieval at {length} of context, {KV_FORMATS[kv][0].split(';')[0]} "
                          f"K/V (Basalt's method: a code word hidden in a long text at chosen "
                          f"depths, asked through the normal API, thinking off, greedy) - every "
                          f"depth found"),
                seam=("tools/needle_bench.py (--lengths at the row's length - its lengths are "
                      "targets, 2% under so the prompt fits the context - and --depths) against the "
                      "arm's server; the tool's enable_thinking kwarg is Qwen4's chat-template "
                      "spelling - Glimmer's ATEM has no 'off' (Q13: off = low), so the row runs "
                      "with the reasoning at low once GL1.4's server maps it (owed: the tool or the "
                      "server needs the family's mapping)"),
                bar=dict(kind="needle", metric="missed",
                         rule="every depth at the row's length found (a miss fails the row; the "
                              "K/V format is named in the result)"),
                budget_s=900 if length == "1M" else 600,
                notes=(f"the 1M read is long on every host (section 3: ~70 min on mangonel at 4 "
                       f"T4, ESTIMATE) - the row's budget is the read's, the manager's call whether "
                       f"it rides a round{note_1m}",
                       "both K/V formats (Q3): the INT4 g32 default and the INT8 setting, past "
                       "llama.cpp's verified 128K (GR8)"),
            ))
    return rows


# ================================================================================================= G3
# The PERF-3 rows per host and layout (section 7's G3 + Q5/Q6/Q8).  Glimmer is a new family: the
# FIRST rows become the family's floors (D-011) - the row passes when every arm is measured and
# recorded; PERF-1's tolerance (g3.py's, 5 %) applies against the floor from the next release on.
# Published numbers are context only (the plan's own words; section 3's estimates ride in the notes).

_G3_ARMS_NOTE = ("the arm list is PERF-3's (decode 1/2/4, 8K/32K reads, TTFT under load, decode "
                 "during a 65K read, resume, edits); ARCH 15.1's G3 row adds " +
                 " and ".join(PERF3_EXTENSIONS) + " - measured where the tools allow, reported "
                 "where they do not (g3.py's COVERAGE: a number the tool cannot produce is not a "
                 "pass)")


def _g3_rows(host: str):
    rows = []
    if host == "mangonel":
        layouts = (
            ("tp4_q4k", "TP4 over all four T4s, Meta Q4_K (Q6's first candidate)",
             "weights 3.47 GiB a card; ~45 tok/s plain, ~70-90 with DFlash-2 (section 3, ESTIMATE)"),
            ("tp2x2_q4k", "TP2 per pair x 2 stages, Meta Q4_K (Q6's second candidate; GR11's answer)",
             "no cross-socket all-reduce; ~30 solo, ~55-60 with 2+ rows pipelined (ESTIMATE)"),
            ("tp2_pair_q4k", "TP2 on ONE pair, Meta Q4_K (Q6: measured in the same G3 round; the "
             "other pair stays for another model)", "weights 6.95 GiB a card; ~30 / ~55 (ESTIMATE)"),
            ("tp4_q8_0", "TP4, ggml-org Q8_0 (Q5's high-accuracy option, mangonel only)",
             "weights ~7.2 GiB a card (embedding in RAM); ~25-30 tok/s (ESTIMATE)"),
        )
        for name, what, expect in layouts:
            rows.append(_row(
                f"g3_{name}", "G3", ("mangonel",),
                measures=f"the PERF-3 row on the {what.split(',')[0]} layout: " + "; ".join(PERF3_ARMS),
                seam=("tools/maya_bench.py's --compare (the interleaved A/B, round_order alternates) "
                      "driven through tools/maya_golden.py's bench_command, under "
                      "tools/gate/run.py --gate G3; the arms g3.py's COVERAGE marks not-yet are "
                      "reported, not passed"),
                bar=dict(kind="floor", metric="arms",
                         rule=("every PERF-3 arm measured and recorded - the first rows become the "
                               f"family's floors (D-011); from the next release on, no arm slower "
                               f"than the floor beyond {TOL_PERF:.0%} (PERF-1, g3.py's tolerance)")),
                budget_s=2400,
                arms=PERF3_ARMS,
                notes=(what, f"context only, never graded: {expect}", _G3_ARMS_NOTE,
                       "clock-locked (PERF-6, the 1590 MHz pin); clean stamped build (PERF-8)"),
            ))
    elif host == "mortar":
        layouts = (
            ("q8a_cpu10", "Q8 (a): Q4_K with ~10 % of the FFN rows on the 9800X3D, no drafter, "
             "<= 256K (Q8)", "~30-35 tok/s plain (GPU ~24 ms, the CPU share ~19 ms beside it); one "
             "conversation up to ~360K (section 6, ESTIMATE)"),
            ("q8b_cpu25_df2", "Q8 (b): DFlash-2 on, ~25 % of the FFN on the CPU (Q8, measured in "
             "the same G3 round)", "~20 plain (CPU-bound), drafting may win back to ~35; the faster "
             "of (a)/(b) becomes the default (Q8)"),
        )
        for name, what, expect in layouts:
            rows.append(_row(
                f"g3_{name}", "G3", ("mortar",),
                measures=f"the PERF-3 row on the {what.split(':')[0]} layout: " + "; ".join(PERF3_ARMS),
                seam=("tools/maya_bench.py's --compare under tools/gate/run.py --gate G3; the CPU "
                      "slice's own stats (CpuSliceStats) ride the row (GL0.8's seam); the arms "
                      "g3.py's COVERAGE marks not-yet are reported, not passed"),
                bar=dict(kind="floor", metric="arms",
                         rule=("every PERF-3 arm measured and recorded - the first rows become the "
                               f"family's floors (D-011); the faster of (a)/(b) becomes mortar's "
                               f"default (Q8); from the next release on, no arm slower than the "
                               f"floor beyond {TOL_PERF:.0%} (PERF-1)")),
                budget_s=2700,
                arms=PERF3_ARMS,
                notes=(what, f"context only, never graded: {expect}", _G3_ARMS_NOTE,
                       "measured unlocked, noted per row (PERF-6's exception); the CPU slice's "
                       "share-vs-overlap model (GL0.9's slice_share) is context, the measurement "
                       "is the row"),
            ))
    elif host == "paul":
        rows.append(_row(
            "g3_single_df2", "G3", ("paul",),
            measures="the PERF-3 row on the single P40 + DFlash-2 layout: " + "; ".join(PERF3_ARMS),
            seam=("tools/maya_bench.py's --compare under tools/gate/run.py --gate G3; the drafting "
                  "rows ride g4_drafting_paul; the arms g3.py's COVERAGE marks not-yet are reported, "
                  "not passed"),
            bar=dict(kind="floor", metric="arms",
                     rule=("every PERF-3 arm measured and recorded - the first rows become the "
                           f"family's floors (D-011); from the next release on, no arm slower than "
                           f"the floor beyond {TOL_PERF:.0%} (PERF-1)")),
            budget_s=2400,
            arms=PERF3_ARMS,
            notes=("Q4_K + the drafter on the one P40 (13.89 + 1.74 GiB, 0.5 verify): ~17 tok/s "
                   "plain, ~25-30 with DFlash-2 at width ~8 (section 6, ESTIMATE); FP32 attention "
                   "on sm_61",
                   _G3_ARMS_NOTE, "IDLE ONLY (Q11)"),
            idle_only=True,
        ))
    return rows


# ================================================================================================= G4
# The feature rows (the plan's GL1.7: "G4 1M smoke + pictures (GPU and CPU encode) + video +
# drafting").  A step's exit code is its verdict (g4.py's convention); a step that does not apply
# exits SKIP_RC (77) and is recorded SKIP, never a fail.

def _g4_rows(host: str):
    rows = []
    if host in ("mangonel", "paul"):
        one = " - ONE conversation, loud on the context bar (Q11)" if host == "paul" else ""
        rows.append(_row(
            "g4_1m_smoke", "G4", (host,),
            measures=(f"one 1M read + generation on the default layout{one}: the K/V host tier "
                      f"(GL1.3's elastic growth, window + host rows, park/restore of the ring + "
                      f"cells) under load, the answer ending at the model's own end"),
            seam=("the engine's 1M conversation through the server (GL1.1's Model + GL1.3's host "
                  "tier - owed: the engine is not in this tree); the read-beside and park evidence "
                  "from the engine's own log lines (the cardrun shape, tools/card_tests/cardrun.py)"),
            bar=dict(kind="steps", metric="rc",
                     rule="the step's exit code 0, or 77 = SKIP when it does not apply "
                          "(g4.py's rule)"),
            budget_s=3600 if host == "mangonel" else 2700,
            notes=("the 1M read is long (section 3: ~70 min on mangonel, ESTIMATE) - the budget is "
                   "the read's", "global K/V in the trained INT4 g32 (Q3): 4.06 GiB at 1M, the "
                   "host tier's own test (GL1.3)"),
        ))
    rows.append(_row(
        "g4_picture_gpu", "G4", HOSTS,
        measures=("a 4,096-token picture encoded on the GPU (the loan: activations only, ~1.8 GiB "
                  "counted in the guarantee, D-031; the tower weights streamed from RAM per encode, "
                  "Q9 - never resident); R1's order on a tight card: free VRAM -> GPU encode, else "
                  "park K/V -> GPU encode -> restore"),
        seam=("the external vision process (llama.cpp mtmd, pin >= d01252fb5e, D-012/D-031; GL1.5 - "
              "owed) through the server's picture path; the F32 accumulation on T4/P40 (GR5, #35195) "
              "is what this row exercises first"),
        bar=dict(kind="steps", metric="rc",
                 rule="the step's exit code 0, or 77 = SKIP when it does not apply (g4.py's rule); "
                      "the picture's answer carries the picture (IMG1: count, then per picture "
                      "position, w, h, RGB)"),
        budget_s=900,
        notes=("mortar: the loan does not fit beside even an empty context - the GPU encode is used "
               "only when the free VRAM at that moment covers it (Q9/R1)",
               "Paul at a 1M conversation: no room for the loan, the picture encodes on the CPU "
               "(section 6)")),
    )
    if host in ("mortar", "paul"):
        rows.append(_row(
            "g4_picture_cpu", "G4", (host,),
            measures=("the CPU encode fallback (mtmd's CPU backend): the same picture, encoded on "
                      "the host CPU when the loan does not fit - mortar's default (Q9), Paul's at a "
                      "1M conversation (section 6)"),
            seam=("the external vision process on its CPU backend (GL1.5 - owed); the encode time is "
                  "the row's figure (section 6's ESTIMATE: ~15-20 s a 4,096-token picture on the "
                  "9800X3D, ~40-60 s on Paul's Ryzen 5 3600)"),
            bar=dict(kind="steps", metric="rc",
                     rule="the step's exit code 0, or 77 = SKIP when it does not apply (g4.py's "
                          "rule); the encode time is recorded against section 6's estimate (context "
                          "only)"),
            budget_s=1200,
            notes=("R1's order: the CPU encode is step (3) - only when the host RAM to hold the "
                   "parked K/V is not there either; the row proves step (3) works",)),
        )
    if host in ("mangonel", "mortar"):
        rows.append(_row(
            "g4_video", "G4", (host,),
            measures=("a video through the tower (2 fps, up to 600 frames, 256 tokens a frame, "
                      "ffmpeg decode - GL1.5's preprocessor): a long prompt read (section 6: a full "
                      "600-frame video is up to ~150K tokens before compression 4), each batch of "
                      "frames one encode under the same loan rule"),
            seam=("the external vision process's video path (mtmd-helper's frames, GL1.5 - owed) "
                  "through the server; the read's time is the row's figure"),
            bar=dict(kind="steps", metric="rc",
                     rule="the step's exit code 0, or 77 = SKIP when it does not apply (g4.py's "
                          "rule); the answer carries the video's content (IMG1's rule over frames)"),
            budget_s=1800,
            notes=("limited by context, not by the tower (section 6): the row rides the default "
                   "layout's context",)),
        )
    if host in ("mangonel", "mortar", "paul"):
        tp = ("under TP2 / TP4 (mangonel): GL0.7's test pattern - our TP owns both sides, the "
              "llama.cpp #28777 assert class must not repeat (GR6)" if host == "mangonel" else
              "the drafter's own host (mortar (b) / Paul)")
        rows.append(_row(
            "g4_drafting", "G4", (host,),
            measures=("DFlash-2 drafting on/off: greedy draft-on = draft-off where the window is "
                      "exact (GL0.7's parity pattern, DRAFT-1), near-identical text at temperature "
                      "(USING.md's rule), the acceptance rate measured (section 3: ~3-5 accepted at "
                      "temperature 0 ESTIMATE ~2x; at the recommended temperature 1.0 fewer)"),
            seam=("the engine's drafter() (GL0.7's library + GL1.1's Model - owed) through the "
                  "server; the acceptance figure from the engine's own draft telemetry (OBS-3)"),
            bar=dict(kind="steps", metric="rc",
                     rule="the step's exit code 0, or 77 = SKIP when it does not apply (g4.py's "
                          "rule); the acceptance rate is recorded (GR12: the controller turns "
                          "drafting off where it loses)"),
            budget_s=900,
            notes=(tp, "the width per host comes from the spec controller's cost model (ARCH 8); "
                       "the Mac and the P40 are compute-bound at width 16 (section 3)"),
        ))
    return rows


# ================================================================================================= GM
# The memory gate (VER-4, section 7's GM): one conversation to 200K and one to the configured
# max_context, a restore of each from disk, two long at once, an impossible config rejected at
# load; the 1M conversation restored from a saved file prepared once per release per host.  The GS
# checks (run.py's) already refuse an unguaranteed setup, a Turbo config and a dirty build before
# any of this measures.

def _gm_rows(host: str):
    fit = {"mangonel": "the production shape's conversations (Q6: 4 / 18 / 34 at 1M / 256K / 128K, "
                       "section 6)",
           "mortar": "within its one-conversation fit (Q8: one conversation up to ~360K with the "
                     "10 % CPU slice)",
           "paul": "256K default; the 1M conversation is the one-conversation case (Q11)"}[host]
    return [_row(
        "gm_ver4", "GM", (host,),
        measures=("VER-4's steps on the host's production config: one conversation to 200K and one "
                  "to the configured max_context; a restore of each from disk; two long at once; an "
                  "impossible config rejected at load (any refusal, truncation or acceptance of it "
                  "fails); the 1M conversation restored from a saved file prepared once per release "
                  "per host (each phase pays the 1M read once)"),
        seam=("tools/release_gate.py's MODEL_STEPS (long-answer, long-ctx, load, restart-saves) "
              "under tools/gate/run.py --gate GM once P0 item 3 wires them (run.py's PENDING_WHY); "
              "the 1M saved file's builder is owed (tools/qwen4/prepare_long_session.py's pattern)"),
        bar=dict(kind="steps", metric="rc",
                 rule=("every step's exit code 0, or 77 = SKIP (g4.py's rule); the reconcile within "
                       "64 MiB a card and 256 MiB host - the gate FAILS above on Linux (MEM-3's "
                       "Windows approximation is not this host's rule)")),
        budget_s=1800,
        notes=(fit,
               "the gate never tests an unguaranteed setup and never runs a Turbo config, and only "
               "on a clean-built binary whose stamp matches (VER-4; run.py's GS checks enforce)"),
    )]


# ================================================================================================= LOAD
# The load-based parity test (NEW-MODEL-CHECKLIST section 1, section 7's "The load-based parity
# test" + Q17): on mangonel and mortar, clock-locked.  The steps live in tools/glimmer/load_parity.py
# (this job's script); the row is the gate's face of it - what it measures, its seam, its bar.

def _load_rows(host: str):
    if host not in ("mangonel", "mortar"):
        return []
    fit = ("4 conversations at ~30K / 100K / 250K, all decoding" if host == "mangonel" else
           "within mortar's one-conversation fit (Q8): the same shapes at the fit's own counts - "
           "the read arrives under the one decoding conversation, the displaced conversation parks "
           "to RAM and comes back")
    return [
        _row("load_4conv_decode", "LOAD", (host,),
             measures=f"4 conversations decoding beside each other at ~30K / 100K / 250K of context "
                      f"({fit})",
             seam="tools/glimmer/load_parity.py's step table + driver (this job's script; the real "
                  "run is the manager's - the card is the server's and the engine's)",
             bar=dict(kind="steps", metric="rc",
                      rule="every step's exit code 0, or 77 = SKIP (g4.py's rule); no stretch where "
                           "every card and the bus sit at 0 (the checklist's own words)"),
             budget_s=1200,
             notes=("dense reads are slow (section 3): this is where a 28B-active model's long "
                    "reads under agent load show (section 7's words)")),
        _row("load_read_beside", "LOAD", (host,),
             measures="a long prompt read (64K+) arriving while 3 conversations decode (mortar: "
                      "while the fit's own decoding conversations run)",
             seam="tools/glimmer/load_parity.py (the read-beside timing: the decoding conversations "
                  "keep >= 50 % of their solo speed - NEW-MODEL-CHECKLIST section 2's rule)",
              bar=dict(kind="steps", metric="rc",
                       rule="the step's exit code 0, or 77 = SKIP; the decoding conversations' share "
                            "of their solo speed recorded (>= 50 % is the checklist's bar; the "
                            "baseline is the fastest of the concurrent decode rates - a proxy for a "
                            "solo run, so the share reads leniently; tightening is the manager's "
                            "call)"),
             budget_s=1200, notes=()),
        _row("load_picture_beside", "LOAD", (host,),
             measures=("a picture arriving during decode, on BOTH encode paths (GPU and CPU - Q9's "
                       "fallback and R1's K/V-swap order; the other conversations decoding on that "
                       "card pause for the encode, logged)"),
             seam="tools/glimmer/load_parity.py + the vision process (GL1.5 - owed)",
             bar=dict(kind="steps", metric="rc",
                      rule="the step's exit code 0, or 77 = SKIP; both encode paths recorded with "
                           "their times"),
             budget_s=900, notes=()),
        _row("load_displaced_back", "LOAD", (host,),
             measures="a displaced conversation (more conversations than slots) brought back",
             seam="tools/glimmer/load_parity.py (the park path's own evidence lines)",
             bar=dict(kind="steps", metric="rc",
                      rule="the step's exit code 0, or 77 = SKIP (g4.py's rule)"),
             budget_s=600, notes=()),
        _row("load_reload_saved", "LOAD", (host,),
             measures="the engine reloaded with all of them saved (the cold start after a restart "
                      "or a config change)",
             seam="tools/glimmer/load_parity.py (the restart-saves shape, tools/card_tests/"
                  "save_restore.py's evidence lines)",
             bar=dict(kind="steps", metric="rc",
                      rule="the step's exit code 0, or 77 = SKIP; the restore times recorded (RAM / "
                           "disk)"),
             budget_s=900, notes=()),
        _row("load_10min_figures", "LOAD", (host,),
             measures="10 minutes of tokens a minute and per-card busy % (nvidia-smi dmon on "
                      "mangonel; the AMD box's own utilisation read on mortar), under the load above",
             seam="tools/glimmer/load_parity.py's parsers (the dmon CSV and the token counters - "
                  "canned-output-tested here, the real read is the manager's)",
             bar=dict(kind="steps", metric="rc",
                      rule="the figures recorded; no stretch where every card and the bus sit at 0 "
                           "(the checklist's own words) - a stretch fails the row"),
             budget_s=900,
             notes=("clock-locked on mangonel (PERF-6); mortar measured unlocked, noted (PERF-6's "
                    "exception)")),
        _row("load_tta_record", "LOAD", (host,),
             measures=("the time to a correct answer against production Qwen4 (thinking on, 128K "
                       "cap) - RECORDED, never judged (Q17: Glimmer stays an extra model whatever "
                       "the test says; only a dramatically better result goes to Ken); the same "
                       "runs give Q13's later high-vs-xhigh decision for agents"),
             seam="tools/glimmer/load_parity.py's recorder (the fixed prompt set's correct answers "
                  "timed on both models)",
             bar=dict(kind="report", metric="tta_s",
                      rule="reported, never graded (Q17)"),
             budget_s=1800,
              notes=("the comparison is production Qwen4 on QFN (our engine): mechanics (reads, "
                     "restore, beside) and the time-to-correct-answer (the 11-03 rule)",
                     "purpose (Q17): it gates GL1's release on MECHANICS - the model-switch decision "
                     "is separate")),
    ]


# ------------------------------------------------------------------------------------------------ the table
ROWS_BY_HOST = {}
for _host in HOSTS:
    _rows = (_g2_rows(_host) + _needle_rows(_host) + _g3_rows(_host)
             + _g4_rows(_host) + _gm_rows(_host) + _load_rows(_host))
    if _host == "paul":
        # Q11: Paul's card tests are idle-only - every row of his, not only the G3 one.
        for _r in _rows:
            _r["idle_only"] = True
    ROWS_BY_HOST[_host] = _rows

GATES = ("G2", "G3", "G4", "GM", "LOAD")


def rows_of(host: str, gate: str | None = None):
    """The rows a host carries, in table order; `gate` narrows to one gate (None: every gate)."""
    if host not in ROWS_BY_HOST:
        raise ValueError(f"unknown host {host!r} - the rows cover {', '.join(HOSTS)} (the Mac is "
                         f"metal-unify's, Q12)")
    rows = ROWS_BY_HOST[host]
    return [r for r in rows if gate is None or r["gate"] == gate]


def gates_of(host: str):
    return tuple(dict.fromkeys(r["gate"] for r in ROWS_BY_HOST[host]))


def budget_s(host: str, gate: str | None = None) -> int:
    return sum(r["budget_s"] for r in rows_of(host, gate))


def render_plan(host: str, gate: str | None = None) -> str:
    """The rows' plan: the host's protocol, the G2 reference's prereq, every row with what it
    measures, its seam, its bar and its budget, and the admission notes the manager rules by."""
    out = [f"# the GL1.7 card harness rows - {host}"
           + (f" - {gate}" if gate else ""), ""]
    out.append(PROTOCOL[host])
    out.append("")
    out.append("G2's reference (the prereq, not a row): " + REFERENCE["what"] + ".")
    out.append("  seam: " + REFERENCE["seam"])
    out.append("  floor: " + REFERENCE["floor"])
    out.append("")
    rows = rows_of(host, gate)
    mins = budget_s(host, gate) // 60
    out.append(f"{len(rows)} rows across {', '.join(gates_of(host) if gate is None else (gate,))}"
               f", ~{mins} min of card time in the budgets below.  The rows MEASURE, they do not "
               f"decide: G2's per-arch activation default is chosen from the KL rows (Q4), G3's "
               f"layout from the floor rows (Q6/Q8), and the first G3 rows become the family's "
               f"floors (D-011).")
    out.append("")
    for r in rows:
        head = f"## {r['name']}  [{r['gate']}]"
        if r["idle_only"]:
            head += "  [idle-only]"
        out.append(head)
        out.append(f"   host:     {', '.join(r['hosts'])}")
        out.append(f"   measures: {r['measures']}")
        if r["arms"]:
            out.append(f"   arms:     {', '.join(r['arms'])}")
        out.append(f"   seam:     {r['seam']}")
        out.append(f"   bar:      {r['bar']['metric']}: {r['bar']['rule']}")
        out.append(f"   budget:   {r['budget_s'] // 60} min")
        for n in r["notes"]:
            out.append(f"   note:     {n}")
        out.append("")
    out.append("Importable as published (Q5), KL per file when imported: " + IMPORTABLE + ".")
    out.append("")
    out.append("A row whose seam is not built is SKIP (77), never an abort (D-005's shape); the "
               "batch runs the rest.  Results: one JSON, per row {row, host, gate, status, figure, "
               "bar, note, fake}.  The dry run's figures are the fake backend's - scripted "
               "stand-ins, every result marked fake; the real figures are the manager's card-side "
               "work over the seams each row names.")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------------ the grading
def grade(row: dict, figure) -> str:
    """The row's status from its measured figure, per the row's bar kind.  The bars are the gates'
    and the plan's, called and never copied (g2.pass_rule, g3's tolerance, g4.pass_rule); a figure
    that does not meet its bar is "fail", the batch never hides it.  "report" is a figure the batch
    reports and the manager rules on (Q17's time-to-correct-answer)."""
    kind = row["bar"]["kind"]
    if kind == "kl":
        if not isinstance(figure, dict):
            return "fail"
        # every prompt length judged: the figure carries {"per_prompt": {length: {kl_mean,
        # floor_mean}}, ...} or the single-figure shape; the worst length is the row.
        per = figure.get("per_prompt")
        if per:
            ok, _ = True, ""
            for _length, n in per.items():
                if (not isinstance(n, dict)
                        or not isinstance(n.get("kl_mean"), (int, float))
                        or not isinstance(n.get("floor_mean"), (int, float))):
                    return "fail"          # a malformed per-prompt entry is not a pass (the review's F5)
                ok_i, _ = G2.pass_rule(n["kl_mean"], n["floor_mean"], BAR_KL_RATIO)
                ok = ok and ok_i
            return "pass" if ok else "fail"
        if "kl_mean" not in figure or "floor_mean" not in figure:
            return "fail"
        ok, _ = G2.pass_rule(figure["kl_mean"], figure["floor_mean"], BAR_KL_RATIO)
        return "pass" if ok else "fail"
    if kind == "needle":
        return "pass" if isinstance(figure, dict) and not figure.get("missed") else "fail"
    if kind == "floor":
        if not isinstance(figure, dict) or not isinstance(figure.get("arms"), dict):
            return "fail"
        arms = figure["arms"]
        missing = [a for a in row["arms"] if not isinstance(arms.get(a), (int, float))]
        return "pass" if not missing else "fail"
    if kind == "steps":
        steps = figure.get("steps") if isinstance(figure, dict) else None
        if not isinstance(steps, list) or not steps:
            return "fail"
        ok, _ = G4.pass_rule(steps)
        return "pass" if ok else "fail"
    if kind == "report":
        return "report"
    return "fail"


class FakeBackend:
    """The dry run's measurement backend: the tree's fake-device contract applied to the rows
    (card_batch.py's pattern - src/gpu/fake's role for the device code): no card, no real
    measurement, a scripted stand-in figure per row, nothing launched.  Every result it gives is
    marked fake; the real figures are the manager's card-side work."""

    _KL_PASS = dict(kl_mean=8e-4, floor_mean=6e-4)          # bar: max(1.5*6e-4, 1e-3) = 1e-3
    _KL_FAIL = dict(kl_mean=2e-3, floor_mean=6e-4)          # past the bar
    _STEPS_PASS = [{"name": "s", "rc": 0, "rule": "T"}]
    _STEPS_FAIL = [{"name": "s", "rc": 1, "rule": "T"}]

    @staticmethod
    def _arms(arms):
        return {a: 1.0 for a in arms}

    def measure(self, row: dict):
        name, kind = row["name"], row["bar"]["kind"]
        # the fail cases: one row per gate per host's rows so the dry run exercises both sides of
        # the grading (card_batch.py's pattern).
        if name == "g2_kl_meta_q4_k_int8_int8_per_token":
            figure = self._KL_FAIL                      # every host carries this row: the KL fail
        elif kind == "kl":
            figure = self._KL_PASS
        elif name == "g2_needle_1m_int8":
            figure = {"missed": [90]}                   # the fail case
        elif kind == "needle":
            figure = {"missed": []}
        elif kind == "floor":
            figure = {"arms": self._arms(row["arms"])}
            if name == "g3_q8b_cpu25_df2":              # the fail case: an arm unmeasured
                figure["arms"].pop(PERF3_ARMS[-1])
        elif kind == "steps":
            figure = {"steps": self._STEPS_PASS}
            if name == "g4_video":                      # the fail case
                figure = {"steps": self._STEPS_FAIL}
        elif kind == "report":
            figure = {"tta_s": 412.0, "judged": False}  # Q17: recorded, never judged
        else:
            figure = None
        return dict(row=name, figure=figure, fake=True,
                    note="fake backend - no card, no real measurement (card_batch.py's contract)")


def run_dry(host: str, gate: str | None = None, out_path=None):
    """The rows' dry run on the fake backend: every row measured by the stand-in, graded, and the
    result table written (JSON).  Returns the results list.  out_path: where the table goes (the
    caller's; under scratch/ by the scripts' convention)."""
    backend = FakeBackend()
    results = []
    for row in rows_of(host, gate):
        m = backend.measure(row)
        results.append(dict(row=row["name"], host=host, gate=row["gate"],
                            status=grade(row, m["figure"]),
                            figure=m["figure"], bar=row["bar"], note=m["note"], fake=True))
    if out_path is not None:
        out_path = pathlib.Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(dict(host=host, gate=gate, fake=True,
                                            budget_s=budget_s(host, gate),
                                            generated=time.strftime("%Y-%m-%dT%H:%M:%S"),
                                            results=results), indent=1) + "\n", encoding="utf-8")
    return results