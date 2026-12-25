"""tools/ds4/drafter_pack_gguf.py - unsloth's dflash GGUF drafter (dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf) into
the pack's dspark.json + dspark.bin (drafter_pack.py's formats), so pack_gguf.py --drafter adds them to the 1214 pack.

The dflash file is the three-block DSpark drafter (mtp.0..2) in llama.cpp's GGUF container: the routed experts MXFP4
stacked a block and a role, the projections Q8_0, the markov and confidence heads BF16, the norms and scales F32.  The
token embedding and the LM head are not in it - the drafter borrows the trunk's, as DeepSeek's checkpoint's is.  The
engine's drafter is the pack's mtp.* tensors (ds4_packinfo.cpp counts mtp.N.attn.wq_a, mtp.N.ffn.experts.E.w{1,2,3} and
mtp.N.markov_head.embed.weight), named the way DeepSeek's checkpoint names them - exactly what drafter_pack.py writes
from the checkpoint - so this converts the GGUF's tensors to those names.

The MXFP4, Q8_0, BF16 and F32 bytes copy as they are (the GGUF already holds the pack's own ggml types, no
requantisation).  The one conversion is the markov head: the engine's tensor-parallel head check wants
mtp.N.markov_head.embed.weight BF16 (ds4_packinfo.cpp:293), so a Q8_0 one is dequantised to BF16 here (Q8_0 -> BF16
rounds; it biases drafts only, the target verifies every draft).

Names: the dflash file's `blk.N.<name>` map the way pack_gguf.py maps the trunk's - its LAYER table (attn_q_a.weight ->
attn.wq_a.weight, ffn_gate_exps.weight -> ffn.experts.w1, stacked, split an expert an entry here) under `mtp.N.` rather
than `layers.N.`, plus the two drafter-only heads (markov_head, confidence_head) the trunk's table has no entry for.
The grouped output projection `attn_output_a.weight` maps to `mtp.N.attn.wo_a.weight` - the name pack_gguf.py's
drafter path splits into the engine's `mtp.N.attn.wo_a.slice.<gi>` entries (a 3-D [groups][o_lora][in] flattened to
2-D first, as the trunk path does); its LAYER spelling `attn.wo_a.slice` is the trunk's post-split name, not one the
drafter's blocks load under.
The file's six top-level tensors (not under `blk.`) map to the heads and the seed the engine's DSpark loader reads
beside the blocks (map_top below), under `mtp.0.` for the seed and `mtp.<last>.` for the last block's own - `last`
the highest block the file's `blk.N.` tensors hold, so a two-block file's output_norm lands at `mtp.1.norm.weight`:

    fc.weight              [15360, 5120]  -> mtp.0.main_proj.weight          (the seed: taps of the three target
    enc.output_norm.weight [5120]         -> mtp.0.main_norm.weight           layers 37..39 through it, ds4_model.cu
                                                                                 :8508-8509, dspark_ref.py:171)
    output_norm.weight     [5120]         -> mtp.<last>.norm.weight           (the drafter's final norm, d_norm,
                                                                                 ds4_model.cu:8456)
    conf_proj.weight       [5376, 1]      -> mtp.<last>.confidence_head.proj.weight
                                                                                 (5376 = 5120 + 256: dim + markov
                                                                                 rank, ds4_model.cu:8493)
    markov_w1.weight       [256, 129280]  -> mtp.<last>.markov_head.embed.weight   (the table the previous token's
    markov_w2.weight       [256, 129280]  -> mtp.<last>.markov_head.head.weight    row indexes, ds4_model.cu:8495-8503)

w1 is the embed and w2 the head by the same convention the repo's other dflash reader follows (src/ik2/ik2_draft.hpp:
"markov_w1[prev]" - w1 is the table indexed by the previous token); both are [vocab, rank] here, so the shapes cannot
tell them apart - a manager run of dspark_ref.py --head against the real file is what would confirm the pair.
A name this does not map is REFUSED and listed, never guessed - run `--list` against the file and add anything
unexpected to map_name() / map_top().

    python tools/ds4/drafter_pack_gguf.py --dflash <dflash.gguf> --out <folder> [--trunk <1214 folder>]
    python tools/ds4/drafter_pack_gguf.py --dflash <dflash.gguf> --list
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import drafter_pack as dp          # noqa: E402  (order, ALIGN, bf16)
import pack_gguf as pg             # noqa: E402  (Gguf, LAYER, TYPES, DSPARK_V41_FLASH, DSPARK_KEYS)

BLOCK = re.compile(r"^blk\.(\d+)\.(.+)$")            # a dflash drafter tensor: its block, then the trunk-style name
# the drafter-only heads the trunk's LAYER table has no entry for (drafter_pack.py's DENSE_KEEP names them)
HEADS = ("markov_head", "confidence_head")


def map_name(rest: str, block: int):
    """The dflash `blk.<block>.<rest>` -> the engine's name under `mtp.<block>.`, or None when unmapped.  (target, kind):
    kind "experts" a role's stacked tensor (split an expert an entry by the caller), "wo_a" the grouped output
    projection (pack_gguf.py's drafter path splits `*.attn.wo_a.weight` into the engine's `attn.wo_a.slice.<gi>`
    entries), "plain" a single tensor."""
    if rest in pg.LAYER:
        mapped = pg.LAYER[rest]
        if mapped.startswith("ffn.experts."):                 # (ffn_gate/up/down_exps: the role's stacked experts)
            return "mtp.%d.ffn.experts.%s" % (block, mapped.rsplit(".", 1)[1]), "experts"
        if mapped == "attn.wo_a.slice":                       # (attn_output_a: the drafter carries the one grouped
            return "mtp.%d.attn.wo_a.weight" % block, "wo_a"  #  tensor; the pack's drafter path splits it)
        return "mtp.%d.%s" % (block, mapped), "plain"
    if rest.split(".")[0] in HEADS:                           # (markov_head.embed.weight, confidence_head.weight, ...)
        return "mtp.%d.%s" % (block, rest), "plain"
    return None


# the file's six top-level tensors (the seed and the last block's heads / final norm) -> the engine's names under
# `mtp.`; the block they hang off is the file's own (the highest blk.N. it holds), so `last` is passed in, not fixed
TOP = {"fc.weight": "mtp.0.main_proj.weight",                  # taps of target layers 37..39 (3 x 5120) through it
       "enc.output_norm.weight": "mtp.0.main_norm.weight",     # (the seed, ds4_model.cu:8508-8509, dspark_ref.py:171)
       "output_norm.weight": "mtp.%d.norm.weight",             # (the drafter's final norm, d_norm, ds4_model.cu:8456)
       "conf_proj.weight": "mtp.%d.confidence_head.proj.weight",       # (5376 = dim + markov rank, ds4_model.cu:8493)
       "markov_w1.weight": "mtp.%d.markov_head.embed.weight",          # (the previous token's table row - the
       "markov_w2.weight": "mtp.%d.markov_head.head.weight"}           #  ik2_draft.hpp's "markov_w1[prev]"}


def map_top(name: str, last: int):
    """A top-level dflash tensor's -> the engine's name, or None when unmapped.  `last` is the last block's index
    (the file's own blk.N. tensors' highest - the engine reads the final norm and the two heads under mtp.<last>.).
    (target, kind) like map_name: these are all "plain"."""
    if last < 0 or name not in TOP:
        return None
    t = TOP[name]
    return (t % last if "%d" in t else t), "plain"


def q8_0_to_bf16(data: bytes, shape) -> bytes:
    """A Q8_0 tensor's bytes -> BF16 (a 32-value block: an fp16 scale then 32 int8 codes), for the markov head the
    engine's TP-head check wants in BF16.  shape is the torch-order shape (the last axis is the 32-wide block's)."""
    n = 1
    for d in shape:
        n *= d
    raw = np.frombuffer(data, np.uint8)
    if raw.size != n // 32 * 34:
        raise SystemExit("the markov head is Q8_0 but its %d bytes do not fit %s" % (raw.size, shape))
    blocks = raw.reshape(-1, 34)
    scale = blocks[:, :2].copy().view("<f2").astype(np.float32).reshape(-1)   # (nblocks,) fp16 scale
    q = blocks[:, 2:].astype(np.int8).astype(np.float32)                       # (nblocks, 32) codes
    v = (scale[:, None] * q).reshape(-1)
    return dp.bf16(v).tobytes()


# a GGUF's <arch>.dspark.<leaf> key -> the pack's name (pack_gguf.DSPARK_KEYS / dspark_fill read these; the trunk
# branch below maps the deepseek41.* keys the same way)
DSPARK_GGUF_KEYS = (("block_size", "dspark_block_size"), ("noise_token_id", "dspark_noise_token_id"),
                    ("markov_rank", "dspark_markov_rank"), ("expert_count", "dspark_n_routed_experts"),
                    ("expert_used_count", "dspark_num_experts_per_tok"), ("target_layers", "dspark_target_layer_ids"))


def geometry(g: pg.Gguf, trunk: pathlib.Path | None) -> dict:
    """dspark.json's "config": the drafter's geometry, the dflash file's own dspark.* metadata when it carries any
    (mapped to the pack's dspark_* names), else the trunk's (deepseek41.dspark.*), else DeepSeek-V4.1-Flash's own -
    1214's trunk is that model's (5120 / 40 / 384), and pack_gguf.py's dspark_fill takes the same fallback at pack
    time."""
    own = {}
    for k, v in g.kv.items():
        if ".dspark." in k:
            leaf = k.split(".dspark.", 1)[1]
            for src, dst in DSPARK_GGUF_KEYS:
                if leaf == src:
                    own[dst] = v
    if own:
        return own
    if trunk is not None:
        cands = sorted(trunk.glob("*.gguf"))
        if not cands:
            raise SystemExit("%s: the trunk folder holds no .gguf file - --trunk wants the folder that holds the "
                             "trunk's shards" % trunk)
        tg = pg.Gguf(cands[0])
        a = tg.kv.get("general.architecture")
        geo = {"dspark_block_size": tg.kv.get("%s.dspark.block_size" % a, 0),
               "dspark_noise_token_id": tg.kv.get("%s.dspark.noise_token_id" % a, 0),
               "dspark_markov_rank": tg.kv.get("%s.dspark.markov_rank" % a, 0),
               "dspark_n_routed_experts": tg.kv.get("%s.dspark.expert_count" % a, 0),
               "dspark_num_experts_per_tok": tg.kv.get("%s.dspark.expert_used_count" % a, 0),
               "dspark_target_layer_ids": list(tg.kv.get("%s.dspark.target_layers" % a, []))}
        if all(geo[k] for k in pg.DSPARK_KEYS):
            return geo
    return dict(pg.DSPARK_V41_FLASH)


def convert(dflash: pathlib.Path, out: pathlib.Path, trunk: pathlib.Path | None = None) -> int:
    g = pg.Gguf(dflash)
    arch = g.kv.get("general.architecture")
    if arch != "dflash":
        raise SystemExit("%s: architecture %r, not dflash - this converts a DSpark drafter GGUF" % (dflash.name, arch))
    cfg = geometry(g, trunk)
    last = max((int(m.group(1)) for name, _, _, _ in g.tensors if (m := BLOCK.match(name))), default=-1)
    tensors, unmapped = {}, []
    with dflash.open("rb") as f:
        for name, typ, dims, off in g.tensors:
            if typ not in pg.TYPES:
                raise SystemExit("%s: %s has ggml type %d, which the pack does not read" % (dflash.name, name, typ))
            tname, per, bpb = pg.TYPES[typ]
            nel = 1
            for d in dims:
                nel *= d
            if dims[0] % per:
                raise SystemExit("%s: %s rows of %d are not whole %s blocks" % (dflash.name, name, dims[0], tname))
            nbytes = nel // per * bpb
            shape = list(reversed(dims))                    # ggml ne0 innermost -> torch order, outermost first
            f.seek(g.data_start + off)
            data = f.read(nbytes)
            m = BLOCK.match(name)
            target, kind = (map_name(m.group(2), int(m.group(1))) if m else map_top(name, last)) or (None, None)
            if target is None:
                unmapped.append(name)
                continue
            if kind == "experts":                           # [n_exp][out][in] stacked -> an entry an expert
                n_exp, part = shape[0], nbytes // shape[0]
                role = target.rsplit(".", 1)[1]
                for e in range(n_exp):
                    tensors["mtp.%d.ffn.experts.%d.%s.weight" % (int(m.group(1)), e, role)] = \
                        (tname, shape[1:], part, data[e * part:(e + 1) * part])
            else:
                if kind == "wo_a" and len(shape) == 3:      # ([groups][o_lora][in] -> [groups * o_lora][in], as the
                    shape = [shape[0] * shape[1], shape[2]]  #  trunk path flattens it; the pack's split takes it from there)
                tensors[target] = (tname, shape, nbytes, data)
    if unmapped:
        raise SystemExit("%s: %d tensors this does not map (refused, not guessed): %s - run --list and add them to "
                         "map_name() / map_top()" % (dflash.name, len(unmapped), ", ".join(unmapped[:12])))
    # the markov head the engine's TP-head check reads: BF16 (dequantise a Q8_0 one)
    for name, (dt, shape, nbytes, data) in list(tensors.items()):
        if ".markov_head." in name and dt == "Q8_0":
            bf = q8_0_to_bf16(data, shape)
            tensors[name] = ("BF16", shape, len(bf), bf)
    entries, off = [], 0
    out.mkdir(parents=True, exist_ok=True)
    with (out / "dspark.bin").open("wb") as f:
        for tname_out, packed in dp.order(tensors):
            dt, shape, nbytes, data = tensors[tname_out]
            f.write(data)
            entries.append([tname_out, dt, off, len(data), shape])
            off += len(data)
            if packed:                                      # (the next expert of the role follows at once)
                continue
            pad = (-off) % dp.ALIGN
            f.write(b"\0" * pad)
            off += pad
    doc = {"from": [dflash.name], "tensors": entries}
    if cfg:
        doc["config"] = cfg
    (out / "dspark.json").write_text(json.dumps(doc), encoding="utf-8")
    print("dspark.bin: %d tensors, %.2f GB from %s -> %s" % (len(entries), off / 1e9, dflash.name, out))
    return 0


def listing(dflash: pathlib.Path) -> int:
    """What the dflash file holds and how map_name() / map_top() read it: every tensor, its type and shape, and the
    mtp.* name it would become (or "UNMAPPED").  The check the real file needs before the conversion is trusted."""
    g = pg.Gguf(dflash)
    print("%s: architecture %r, %d tensors" % (dflash.name, g.kv.get("general.architecture"), len(g.tensors)))
    last = max((int(m.group(1)) for name, _, _, _ in g.tensors if (m := BLOCK.match(name))), default=-1)
    counts = {}
    for name, typ, dims, off in g.tensors:
        tname = pg.TYPES[typ][0] if typ in pg.TYPES else "type %d" % typ
        counts[tname] = counts.get(tname, 0) + 1
        m = BLOCK.match(name)
        target, kind = (map_name(m.group(2), int(m.group(1))) if m else map_top(name, last)) or (None, None)
        print("  %-44s %-6s %-18s -> %s" % (name, tname, dims, ("%s [%s]" % (target, kind)) if target else "UNMAPPED"))
    print("by type: %s" % ", ".join("%s %d" % (k, v) for k, v in sorted(counts.items())))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dflash", required=True, help="the dflash drafter GGUF (dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf)")
    ap.add_argument("--out", help="the folder to write dspark.bin + dspark.json into (default: <dflash>'s folder)")
    ap.add_argument("--trunk", help="the model's folder, for the geometry when the dflash file carries no dspark.* keys")
    ap.add_argument("--list", action="store_true", help="print every tensor and the name it maps to, then stop")
    a = ap.parse_args()
    dflash = pathlib.Path(a.dflash).expanduser().resolve()
    if a.list:
        return listing(dflash)
    out = pathlib.Path(a.out).expanduser().resolve() if a.out else dflash.parent
    trunk = pathlib.Path(a.trunk).expanduser().resolve() if a.trunk else None
    return convert(dflash, out, trunk)


if __name__ == "__main__":
    sys.exit(main())