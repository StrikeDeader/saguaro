"""tools/ds4/drafter_vram.py - a DSpark drafter's VRAM budget from its dspark.json, on the CPU, without the engine:
what the drafter costs a card when it loads, so the manager can answer "does it push experts off the cards?" before
the arm runs (PLAN-ds4-dspark-1214-cal's item 3, the 4x T4 box with expert-parallel decode).

    python tools/ds4/drafter_vram.py --dspark <model folder>/dspark/dspark.json [--vram-cap N] [--json]

dspark.json is the converted drafter (drafter_pack_gguf.py for 1214's dflash GGUF, drafter_pack.py for DeepSeek's
checkpoint): every tensor by name, dtype, offset, bytes and shape.  The tool splits it the way the engine places it
(ds4_model.cu's drafter: draft_caps, the mtp layers' placement):

  * the routed experts (mtp.N.ffn.experts.*, MXFP4) are the drafter's bulk and are READ FROM THE PACK FILE: VRAM
    keeps at most SAGUARO_DS4_DRAFT_VRAM (--vram-cap N) of each block's experts, the profile's hottest, the rest on
    the CPU lane - 1017's GSQ pack ran the same-class 8 GB drafter at 32;
  * everything else (the blocks' attention and shared experts, the seed fc / main_proj / main_norm, the final norm,
    the confidence head, the markov head's two factors) is dense: it is in VRAM whenever the drafter loads, on the
    lead member unless SAGUARO_DS4_DRAFT_DEV / SAGUARO_DS4_DRAFT_GPU spreads the blocks.

The figures are the drafter's side only - the engine's own log is the measure on the box: the load's "DSpark block
N: M of its 128 experts' slots in VRAM, at most ... (DS4_DRAFT_VRAM)" line, each request's "drafter experts: ... on
the CPU lane" line (DS4_DRAFT_VRAM set) and the per-device "VRAM dev=... drafter=<bytes>" panel figure.  The markov
head's two factors are the one tensor the SAGUARO_DS4_MARKOV_Q8=1 opt-in halves in VRAM (and reads).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

EXPERT = re.compile(r"^mtp\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.weight$")
MARKOV = ".markov_head."


def budget(doc: dict, vram_cap: int | None) -> dict:
    """The drafter's byte budget: {"blocks", "experts_per_block", "expert_bytes" (one expert, w1+w2+w3),
    "expert_total", "expert_per_block", "vram_experts" (with the cap; None without), "cpu_lane", "dense",
    "markov", "fc", "total", "config"} - bytes throughout."""
    tensors = doc.get("tensors") or []
    blocks, per_block = {}, {}
    dense = markov = fc = 0
    for t in tensors:
        name, dt, _off, nb = t[0], t[1], t[2], t[3]
        m = EXPERT.match(name)
        if m:
            b, e = int(m.group(1)), int(m.group(2))
            blocks.setdefault(b, []).append(nb)
            per_block[(b, e)] = per_block.get((b, e), 0) + nb
            continue
        if MARKOV in name:
            markov += nb
        elif name.endswith("main_proj.weight"):
            fc += nb
        dense += nb
    expert_per_block = {b: sum(v) for b, v in blocks.items()}
    n_exp = {b: len(set(k[1] for k in per_block if k[0] == b)) for b in blocks}
    one_expert = sum(sum(v) for v in blocks.values()) // max(1, sum(n_exp.values())) if blocks else 0
    total = dense + sum(expert_per_block.values())
    out = {"blocks": len(blocks), "experts_per_block": max(n_exp.values()) if n_exp else 0,
           "expert_bytes": one_expert, "expert_total": sum(expert_per_block.values()),
           "expert_per_block": expert_per_block, "dense": dense, "markov": markov, "fc": fc, "total": total,
           "config": doc.get("config") or {}}
    if vram_cap is not None and blocks:
        kept = 0
        for b in blocks:
            take = min(vram_cap, n_exp[b])
            ids = sorted(k[1] for k in per_block if k[0] == b)[:take]
            kept += sum(per_block[(b, e)] for e in ids)
        out["vram_experts"] = kept
        out["cpu_lane"] = out["expert_total"] - kept
    return out


def gb(n: float) -> str:
    return "%.1f MB" % (n / 1e6) if n < 1e9 else "%.2f GB" % (n / 1e9)


def report(b: dict, vram_cap: int | None) -> str:
    cfg = b["config"]
    geo = ("geometry: block %s, noise %s, markov rank %s, %s experts top %s, target layers %s"
           % (cfg.get("dspark_block_size", "?"), cfg.get("dspark_noise_token_id", "?"),
              cfg.get("dspark_markov_rank", "?"), cfg.get("dspark_n_routed_experts", "?"),
              cfg.get("dspark_num_experts_per_tok", "?"), cfg.get("dspark_target_layer_ids", "?")))
    lines = ["%d DSpark blocks, %s" % (b["blocks"], geo),
             "routed experts (MXFP4, read from the pack file): %s - %d experts a block, %s each (w1+w2+w3)"
             % (gb(b["expert_total"]), b["experts_per_block"], gb(b["expert_bytes"]))]
    if "vram_experts" in b:
        lines.append("  at --vram-cap %s (SAGUARO_DS4_DRAFT_VRAM): VRAM keeps %s, the CPU lane the rest %s"
                     % (vram_cap, gb(b["vram_experts"]), gb(b["cpu_lane"])))
    lines.append("dense (in VRAM whenever the drafter loads): %s - markov head %s (SAGUARO_DS4_MARKOV_Q8=1 halves"
                 " it), seed fc %s, the blocks' attention / shared experts / norms / confidence head the rest %s"
                 % (gb(b["dense"]), gb(b["markov"]), gb(b["fc"]), gb(b["dense"] - b["markov"] - b["fc"])))
    drafter_vram = b["dense"] + b.get("vram_experts", b["expert_total"])
    lines.append("the drafter's VRAM: %s%s" % (gb(drafter_vram),
                 "" if "vram_experts" in b else " (no cap: every expert as the room goes - pass --vram-cap N for"
                 " SAGUARO_DS4_DRAFT_VRAM's figure)"))
    lines.append("the engine's log is the measure on the box: the load's \"DSpark block N: ... slots in VRAM\" line,"
                 " each request's \"drafter experts: ... on the CPU lane\" line, the per-device \"drafter=\" bytes")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dspark", required=True, help="the drafter's dspark.json (drafter_pack_gguf.py /"
                    " drafter_pack.py's output; 1214's: the model folder's dspark/dspark.json)")
    ap.add_argument("--vram-cap", type=int, default=None, metavar="N",
                    help="SAGUARO_DS4_DRAFT_VRAM's figure: the most VRAM experts each block keeps (0 .. the block's"
                    " experts; 1017's GSQ pack ran 32)")
    ap.add_argument("--json", action="store_true", help="the budget as JSON instead of the report")
    a = ap.parse_args()
    doc = json.loads(Path(a.dspark).read_text(encoding="utf-8"))
    b = budget(doc, a.vram_cap)
    if a.json:
        print(json.dumps(b, indent=1))
    else:
        print(report(b, a.vram_cap))
    return 0


if __name__ == "__main__":
    sys.exit(main())