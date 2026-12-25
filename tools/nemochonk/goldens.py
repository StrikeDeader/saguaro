"""NemoChonk goldens: llama.cpp 3ea58b12 on mangonel's CPU (Ken Q9) against our numpy reference (ref.py).

  python3 tools/nemochonk/goldens.py build --llama <llama.cpp checkout>       CPU-only llama.cpp + llama_ref in scratch/
  python3 tools/nemochonk/goldens.py make  --llama <checkout> [--out DIR]     tiny fixtures -> tests/fixtures/nemochonk
  python3 tools/nemochonk/goldens.py check --out DIR                          regenerate the tiny GGUFs, verify sha256
  python3 tools/nemochonk/goldens.py slice --src A.gguf [B.gguf ...] --out S.gguf [--blocks 7] [--mtp]
  python3 tools/nemochonk/goldens.py run   --llama <checkout> --model S.gguf --out G.ncg [--tokens N] [--ref]

Golden records (NCG1, ncg.py): "tokens"; "llama.<seam>" from llama.cpp's graph (logits, h_nextn, attn_norm-N,
l_out-N as (T, streams, E), indexer_score-N cut to (T, T), indexer_top_k-N / ffn_moe_topk-N ascending, the MoE
weights in that order, kqv_out-N, new_state-N as (heads, v, k), logits_ub1 / logits_ub7 = the same prompt one token
/ seven tokens a ubatch, mtp.* = the MTP head); "ref.<name>" = ref.py's intermediates (ref.mtp.* for the head).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from nemochonk.goldens import main as _main
    sys.exit(_main())

import numpy as np

from . import gguf, geometry, ncg, ref, tiny

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "nemochonk"
LLAMA_COMMIT = "3ea58b123c87a5a9f414fd9cd7476092655e6b8f"
THREADS = 16
# llama seam -> ref name; rel = max|llama - ref| / max|llama| must stay under the layout's bar
BARS = {"f32": 1e-5, "mx": 1e-2}
TINY_FILES = {"tiny-f32.blk.gguf": ("f32", "blk"), "tiny-mx.blk.gguf": ("mx", "blk"),
              "tiny-mx.orig.gguf": ("mx", "orig")}
# the two-file layout's fixtures (nc-mtp-second-file): the main pack without the MTP block and the MTP block's
# own GGUF under either name map; the manifest pins their sha256 under "split_sha256"
SPLIT_FILES = ("tiny-mx.trunk.gguf", "tiny-mx.mtp.blk.gguf", "tiny-mx.mtp.orig.gguf", "tiny-mx.mtp.nextn.gguf")
# the tiny Flash geometry's fixtures (nc-flash-geometry): the 52-block block map at the tiny dimensions, the
# uniform one and the per-block mixed expert types. No llama.cpp goldens (the pin carries none for this
# geometry) - the C++ tests read the files' own geometry and the describe() figures, not a seam.
FLASH_MOE = sorted((set(range(52)) - {0, 1, 50, 51} - {2, 6, 10, 14, 18, 22, 26, 31, 35, 39, 43, 47}) | {52})
FLASH_FILES = {"flash-mx.blk.gguf": {},
               "flash-q2k.blk.gguf": {i: ("MXFP4", "Q2_K") for i in FLASH_MOE}}


def write_split(out: pathlib.Path) -> dict:
    """The two-file layout's tiny fixtures: write_split(out) -> {file: sha256}. The trunk's tensors keep the
    full model's bytes; the MTP files carry the MTP block's tensors alone, no metadata."""
    tiny.write_trunk(out / "tiny-mx.trunk.gguf")
    tiny.write_mtp(out / "tiny-mx.mtp.blk.gguf", "blk")
    tiny.write_mtp(out / "tiny-mx.mtp.orig.gguf", "orig")
    tiny.write_mtp(out / "tiny-mx.mtp.nextn.gguf", "nextn")
    return {fn: tiny.sha256(out / fn) for fn in SPLIT_FILES}


def llama_bin(llama: pathlib.Path) -> pathlib.Path:
    return llama / "build-cpu" / "bin" / "llama_ref"


def build(llama: pathlib.Path) -> pathlib.Path:
    """CPU-only llama.cpp (-DGGML_CUDA=OFF) and the driver, inside the checkout's build-cpu/."""
    b = llama / "build-cpu"
    if not (b / "bin" / "libllama.so").exists():
        subprocess.run(["cmake", "-S", str(llama), "-B", str(b), "-G", "Ninja", "-DGGML_CUDA=OFF", "-DGGML_HIP=OFF",
                        "-DGGML_VULKAN=OFF", "-DGGML_METAL=OFF", "-DLLAMA_CURL=OFF", "-DGGML_NATIVE=ON",
                        "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_SERVER=OFF"],
                       check=True)
        subprocess.run(["ninja", "-C", str(b), "-j", "20", "llama"], check=True)
    exe = llama_bin(llama)
    src = pathlib.Path(__file__).with_name("llama_ref.cpp")
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["g++", "-O2", "-std=c++17", "-I", str(llama / "include"), "-I", str(llama / "ggml" / "include"),
                        str(src), "-o", str(exe), "-L", str(b / "bin"), "-lllama", "-lggml", "-lggml-base",
                        f"-Wl,-rpath,{b / 'bin'}"], check=True)
    return exe


def run_llama(exe, model, toks, out, ubatch=0, mtp=False, dump=True) -> dict:
    cmd = [str(exe), str(model), str(out), "--tokens", ",".join(map(str, toks)), "--threads", str(THREADS)]
    if ubatch:
        cmd += ["--ubatch", str(ubatch)]
    if mtp:
        cmd.append("--mtp")
    if dump:
        cmd.append("--dump")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"llama_ref failed ({r.returncode}):\n{r.stderr[-4000:]}")
    return ncg.read(out)


def canon_llama(raw: dict, geo, T: int, prefix: str = "") -> dict:
    """llama_ref's dumps -> the golden seams (shapes matched to ref.py)."""
    out = {}
    S, E = geo.n_stream, geo.params["dim"]
    for name, a in raw.items():
        if not name.startswith(prefix) or "(" in name:
            continue
        n = name[len(prefix):]
        if n in ("logits", "h_nextn", "result_norm") or n.startswith(("attn_norm-", "kqv_out-")):
            out[n] = a
        elif n.startswith("l_out-"):
            out[n] = a.reshape(T, E, S).transpose(0, 2, 1)
        elif n.startswith("indexer_score-"):
            out[n] = a[:, :T]
        elif n.startswith("indexer_top_k-"):
            out[n] = np.sort(a, axis=1)
        elif n.startswith("ffn_moe_topk-"):
            il = n.split("-")[1]
            order = np.argsort(a, axis=1)
            out[n] = np.take_along_axis(a, order, 1)
            w = raw.get(f"{prefix}ffn_moe_weights_scaled-{il}")
            if w is not None:
                out[f"ffn_moe_weights-{il}"] = np.take_along_axis(w.reshape(a.shape), order, 1)
        elif n.startswith("ffn_moe_probs-"):
            out[n] = a.reshape(T, -1)
        elif n.startswith("new_state-"):
            v = geo.gdp_v
            out[n] = a[:, :v, :]
    return out


PAIRS = [("logits", "logits"), ("h_nextn", "result_norm"), ("attn_norm-{}", "attn_norm-{}"), ("l_out-{}", "l_out-{}"),
         ("indexer_score-{}", "idx_score-{}"), ("indexer_top_k-{}", "idx_topk-{}"), ("kqv_out-{}", "kqv-{}"),
         ("ffn_moe_topk-{}", "moe_ids-{}"), ("ffn_moe_weights-{}", "moe_w-{}"), ("ffn_moe_probs-{}", "moe_probs-{}"),
         ("new_state-{}", "gdp_state-{}")]


def rel(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    fin = np.isfinite(b)
    if not np.array_equal(fin, np.isfinite(a)):
        return float("inf")
    if not fin.any():
        return 0.0
    return float(np.abs(a[fin] - b[fin]).max() / max(np.abs(b[fin]).max(), 1e-30))


def _sets(a, valid=None) -> list:
    return [set(int(v) for v in r if valid is None or 0 <= v < valid[t]) for t, r in enumerate(a)]


def pick_flips(own, llama, s_ref, s_llama, valid=None) -> tuple:
    """Tokens whose top-k set differs, and how many of them are NOT near-ties: a flip is a near-tie when every
    swapped pair is closer in the ref's scores than the two scores' own disagreement on that token (2 x max |ref -
    llama| over the swapped entries) - the input to the pick moved, not the pick's math."""
    flips = bad = 0
    for t, (a, b) in enumerate(zip(_sets(own, valid), _sets(llama, valid))):
        if a == b:
            continue
        flips += 1
        ro, lo = sorted(a - b), sorted(b - a)
        err = 2 * np.abs(s_ref[t, ro + lo].astype(np.float64) - s_llama[t, ro + lo]).max()
        if not np.isfinite(err) or (s_ref[t, ro].min() - s_ref[t, lo].max()) > err:
            bad += 1
    return flips, bad


def compare(L: dict, R: dict, n_blocks: int) -> dict:
    """seam -> rel error. Pick seams: <seam> = 0 when every differing set is a near-tie flip (inf otherwise),
    <seam>.flips = how many tokens flipped; with forced picks (R has *_own) the other seams are on llama's picks."""
    res = {}
    for lk, rk in PAIRS:
        for il in (range(n_blocks) if "{}" in lk else [None]):
            a, b = (lk.format(il), rk.format(il)) if il is not None else (lk, rk)
            if a not in L or b not in R:
                continue
            if a.startswith("ffn_moe_topk"):
                own = R.get(f"moe_ids_own-{il}", R[b])
                sl = L.get(f"ffn_moe_probs-{il}")
                bias = R[f"moe_sel-{il}"] - R[f"moe_probs-{il}"]       # score-space bias: the same on every row
                sl = None if sl is None or np.ptp(bias, axis=0).max() > 1e-6 else sl + bias[0]
                if sl is None:
                    f = bad = sum(x != y for x, y in zip(_sets(own), _sets(L[a])))
                else:
                    f, bad = pick_flips(own, L[a], R[f"moe_sel-{il}"], sl)
                res[a], res[a + ".flips"] = (0.0 if bad == 0 else float("inf")), f
            elif a.startswith("indexer_top_k"):
                # llama picks -inf (future) cells while fewer than top_k keys are valid; ref marks them -1
                own = R.get(f"idx_topk_own-{il}", R[b])
                T = own.shape[0]
                valid = np.arange(1, T + 1)
                sl = L.get(f"indexer_score-{il}")
                if sl is not None and sl.shape == R[f"idx_score-{il}"].shape:
                    f, bad = pick_flips(own, L[a], R[f"idx_score-{il}"], sl, valid)
                else:
                    f = sum(x != y for x, y in zip(_sets(own, valid), _sets(L[a], valid)))
                    bad = f
                res[a], res[a + ".flips"] = (0.0 if bad == 0 else float("inf")), f
            else:
                res[a] = rel(R[b], L[a])
    return res


def router_check(model: ref.Model, L: dict, R: dict, n_blocks: int) -> dict:
    """ref.py's router math on llama.cpp's own probs: the same experts and weights, whatever the input drift."""
    res, m = {}, model.p["moe"]
    for il in range(n_blocks):
        P = L.get(f"ffn_moe_probs-{il}")
        if P is None or f"ffn_moe_topk-{il}" not in L or m["router_bias_space"] == "logit":
            continue
        _, ids = ref.route(None, P, model.w(f"blk.{il}.exp_probs_b.bias"), m)
        same = np.array_equal(ids, L[f"ffn_moe_topk-{il}"])
        res[f"ffn_moe_router-{il}"] = rel(ref.route_weights(P, ids, m), L[f"ffn_moe_weights-{il}"]) if same \
            else float("inf")
    return res


SEAMS = ("attn_norm-", "l_out-", "mixer_out-", "ffn_inp-", "ffn_out-", "shortcut-", "logits", "result_norm", "embd")


def picks_of(L: dict) -> dict:
    """llama.cpp's expert / indexer picks as ref.forward's force argument."""
    f = {}
    for k, v in L.items():
        if k.startswith("ffn_moe_topk-"):
            f["moe_ids-" + k.split("-")[1]] = v
        elif k.startswith("indexer_top_k-"):
            f["idx_topk-" + k.split("-")[1]] = v
    return f


def ref_records(model: ref.Model, toks, with_mtp: bool, h_llama=None, full_blocks=None, L=None, Lm=None) -> dict:
    """ref.py's intermediates; blocks outside full_blocks keep only their seams (None = every block in full).
    With llama.cpp's seams (L / Lm) the ref follows llama.cpp's picks (see ref.Model.forward)."""
    o = model.forward(toks, picks_of(L) if L else None)
    keep = lambda k: full_blocks is None or k.startswith(SEAMS) or int(k.rsplit("-", 1)[1]) in full_blocks
    recs = {f"ref.{k}": v for k, v in o.items() if keep(k)}
    if with_mtp:
        mo = model.mtp(toks, o["result_norm"] if h_llama is None else h_llama, picks_of(Lm) if Lm else None)
        recs.update({f"ref.mtp.{k}": v for k, v in mo.items()})
    return recs


def pick_tokens(model: ref.Model, n: int, tries: int = 64) -> tuple:
    """The prompt whose indexer picks are furthest from a tie (trunk and MTP), so every backend's set agrees."""
    best = None
    for s in range(tries):
        toks = tiny.tokens(n, seed=tiny.SEED + 1 + s)
        o = model.forward(toks)
        mo = model.mtp(toks, o["result_norm"])
        m = min([float(v.min()) for k, v in o.items() if k.startswith("idx_margin")] +
                [float(mo[k].min()) for k in mo if k.startswith("idx_margin")])
        if best is None or m > best[0]:
            best = (m, s, toks)
    return best


def _compare_all(m: ref.Model, L: dict, Lm, R: dict, nb: int) -> dict:
    Rt = {k[4:]: v for k, v in R.items() if not k.startswith("ref.mtp.")}
    res = compare(L, Rt, nb)
    res.update(router_check(m, L, Rt, nb))
    if Lm:
        Rm = {k[8:]: v for k, v in R.items() if k.startswith("ref.mtp.")}
        res.update({f"mtp.{k}": v for k, v in compare(Lm, Rm, nb).items()})
        res.update({f"mtp.{k}": v for k, v in router_check(m, Lm, Rm, nb).items()})
    return res


def _assemble(m: ref.Model, L: dict, Lm: dict, toks, lay: str) -> tuple:
    """llama.cpp's seams + ref.py's intermediates, and the per-seam rel errors."""
    nb = len(m.geo.blocks)
    R = ref_records(m, toks, True, L["h_nextn"], L=L, Lm=Lm)
    res = _compare_all(m, L, Lm, R, nb)
    for ub in (1, 7):
        if f"logits_ub{ub}" in L:
            res[f"logits_ub{ub}"] = rel(L[f"logits_ub{ub}"], L["logits"])
    recs = {"tokens": np.asarray(toks, np.int32)}
    recs.update({f"llama.{k}": v for k, v in L.items()})
    recs.update({f"llama.mtp.{k}": v for k, v in Lm.items()})
    recs.update(R)
    bad = {k: v for k, v in res.items() if v > BARS[lay]}
    return recs, res, bad


def make(llama: pathlib.Path, out: pathlib.Path, n_tokens: int = 40) -> dict:
    """Run llama.cpp on the tiny models; commit its seams (tiny-<layout>.llama.ncg) and the manifest."""
    exe = build(llama)
    out.mkdir(parents=True, exist_ok=True)
    work = ROOT / "scratch" / "nemochonk"
    work.mkdir(parents=True, exist_ok=True)
    files = {}
    for fn, (lay, nm) in TINY_FILES.items():
        tiny.write(work / fn, lay, nm)
        files[fn] = tiny.sha256(work / fn)
    split = write_split(work)
    margin, seed_off, toks = pick_tokens(ref.Model(work / "tiny-f32.blk.gguf"), n_tokens)
    manifest = {"llama_cpp": LLAMA_COMMIT, "weight_seed": tiny.SEED, "token_seed": tiny.SEED + 1 + seed_off,
                "tokens": toks, "min_index_margin": margin, "gguf_sha256": files, "split_sha256": split,
                "bars": BARS, "layouts": {}}
    for lay in ("f32", "mx"):
        model_path = work / f"tiny-{lay}.blk.gguf"
        m = ref.Model(model_path)
        T = len(toks)
        raw = run_llama(exe, model_path, toks, work / f"llama-{lay}.ncg", mtp=True)
        L = canon_llama(raw, m.geo, T)
        Lm = canon_llama(raw, m.geo, T - 1, "mtp.")
        for ub in (1, 7):
            L[f"logits_ub{ub}"] = run_llama(exe, model_path, toks, work / f"llama-{lay}-ub{ub}.ncg", ubatch=ub,
                                            dump=False)["logits"]
        recs, res, bad = _assemble(m, L, Lm, toks, lay)
        if bad:
            raise RuntimeError(f"{lay}: llama.cpp and ref.py disagree past {BARS[lay]}: {bad}")
        ncg.write(out / f"tiny-{lay}.llama.ncg", {k: v for k, v in recs.items() if not k.startswith("ref.")})
        manifest["layouts"][lay] = {"llama": f"tiny-{lay}.llama.ncg", "model": f"tiny-{lay}.blk.gguf",
                                    "golden": f"tiny-{lay}.ncg", "worst_rel": max(res.values()), "rel": res}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def check(out: pathlib.Path, fixtures: pathlib.Path = FIXTURES) -> int:
    """The fixture dir the tests read: the tiny GGUFs (sha256 = the manifest's) and tiny-<layout>.ncg = the
    committed llama.cpp seams + ref.py's intermediates, each seam within the layout's bar."""
    man = json.loads((fixtures / "manifest.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    bad = 0
    for fn, (lay, nm) in TINY_FILES.items():
        tiny.write(out / fn, lay, nm)
        got = tiny.sha256(out / fn)
        if got != man["gguf_sha256"][fn]:
            print(f"{fn}: sha256 {got} != manifest {man['gguf_sha256'][fn]}", file=sys.stderr)
            bad += 1
    tiny.write(out / "tiny-mx-mixed.blk.gguf", "mx-mixed", "blk")
    for fn, types in FLASH_FILES.items():
        tiny.write(out / fn, "mx", "blk", geo=geometry.flash(), expert_types=types or None)
        want = man.get("flash_sha256", {}).get(fn)
        got = tiny.sha256(out / fn)
        if want is None or got != want:
            print(f"{fn}: sha256 {got} != manifest {want}", file=sys.stderr)
            bad += 1
    # PLAN-nc-tp-col-cut's derived fixtures (like mx-mixed's: written, not manifest-pinned - the tests that
    # read them pin greedy identity against the stock tiny's tokens, no goldens of their own):
    #   tiny-mx-kq: the stock tiny with Q6_K on the column-cut tensors whose rows are whole 256-blocks
    #     (the DSA attn_output, the ffn_down - the GDP attn_output's 128 columns are not, and stay BF16);
    #     a TP2 plan's member ranges (64 / 128 columns) are not whole blocks either, so the planner
    #     refuses the pair on them (the fault's card-free stand-in)
    #   tiny-tp-kq: the TP-aligned tiny (geometry.tiny_tp) with the cut tensors across the K-quant types
    #     - attn_q Q4_K, attn_output / ffn_down / output.weight Q6_K, attn_gate IQ4_XS, ffn_up Q5_K -
    #     every member range a whole 256, so the pair runs and answers greedy-identical
    tiny.write(out / "tiny-mx-kq.blk.gguf", "mx", "blk",
               kq={"attn_output.weight": "Q6_K", "ffn_down.weight": "Q6_K"})
    tiny.write(out / "tiny-tp-kq.blk.gguf", "mx", "blk", geo=geometry.tiny_tp(),
               kq={"attn_q.weight": "Q4_K", "attn_output.weight": "Q6_K", "attn_gate.weight": "IQ4_XS",
                   "ffn_up.weight": "Q5_K", "ffn_down.weight": "Q6_K", "output.weight": "Q6_K"})
    for fn, got in write_split(out).items():
        want = man.get("split_sha256", {}).get(fn)
        if want is None or got != want:
            print(f"{fn}: sha256 {got} != manifest {want}", file=sys.stderr)
            bad += 1
    if bad:
        return 1
    for lay, d in man["layouts"].items():
        G = ncg.read(fixtures / d["llama"])
        toks = [int(t) for t in G["tokens"]]
        L = {k[6:]: v for k, v in G.items() if k.startswith("llama.") and not k.startswith("llama.mtp.")}
        Lm = {k[10:]: v for k, v in G.items() if k.startswith("llama.mtp.")}
        recs, res, worse = _assemble(ref.Model(out / d["model"]), L, Lm, toks, lay)
        if worse:
            print(f"{lay}: ref.py vs llama.cpp past {BARS[lay]}: {worse}", file=sys.stderr)
            bad += 1
        ncg.write(out / d["golden"], recs)
        (out / "manifest.json").write_text((fixtures / "manifest.json").read_text())
    return 1 if bad else 0


# ---- real-weight slices
def _open_shards(paths) -> tuple:
    readers = [gguf.Reader(p) for p in paths]
    where = {}
    for r in readers:
        for n in r.tensors:
            where[n] = r
    return readers[0], where


def slice_model(src, out, n_blocks: int = 7, with_mtp: bool = False) -> pathlib.Path:
    """Blocks 0..n_blocks-1 (+ the MTP block renumbered after them) of a llama.cpp-named GGUF, shards allowed,
    tensor bytes copied as they are."""
    head, where = _open_shards(src)
    a = "nemochonk"
    n_all = head.value(f"{a}.block_count")
    n_mtp = head.value(f"{a}.nextn_predict_layers", 0)
    keep = list(range(n_blocks)) + ([n_all - 1] if with_mtp and n_mtp else [])
    w = gguf.Writer(head.value("general.alignment", 32))
    for k, (tn, v) in head.meta.items():
        if k.startswith("split.") or k == "general.alignment":
            continue
        if k == f"{a}.block_count":
            v = len(keep)
        elif k == f"{a}.nextn_predict_layers":
            v = 1 if len(keep) > n_blocks else 0
        elif tn.startswith("array:") and isinstance(v, list) and len(v) == n_all:
            v = [v[i] for i in keep]
        w.add(k, v, tn)
    remap = {old: new for new, old in enumerate(keep)}
    for name, r in where.items():
        t = r.tensors[name]
        if name.startswith("blk."):
            bid, rest = name[4:].split(".", 1)
            if int(bid) not in remap:
                continue
            name = f"blk.{remap[int(bid)]}.{rest}"
        w.add_tensor(name, t.shape, t.type_name, r.loader(t.name))
    return w.write(out)


def run(llama: pathlib.Path, model: pathlib.Path, out: pathlib.Path, n_tokens: int, with_ref: bool,
        seed: int = 1) -> dict:
    exe = build(llama)
    r = gguf.Reader(model)
    V = r.value("nemochonk.vocab_size") or len(r.value("tokenizer.ggml.tokens"))
    mtp = bool(r.value("nemochonk.nextn_predict_layers", 0))
    toks = [int(t) for t in np.random.default_rng(seed).integers(0, V, n_tokens)]
    raw = run_llama(exe, model, toks, out.with_suffix(".llama.ncg"), mtp=mtp)
    m = ref.Model(model) if with_ref else None
    geo = m.geo if m else ref.geometry_from_gguf(r)
    L = canon_llama(raw, geo, n_tokens)
    Lm = canon_llama(raw, geo, n_tokens - 1, "mtp.") if mtp else {}
    del raw
    recs = {"tokens": np.asarray(toks, np.int32)}
    recs.update({f"llama.{k}": v for k, v in L.items()})
    recs.update({f"llama.mtp.{k}": v for k, v in Lm.items()})
    res = {}
    if m:
        R = ref_records(m, toks, mtp, L["h_nextn"], L=L, Lm=Lm)
        recs.update(R)
        res = _compare_all(m, L, Lm, R, len(geo.blocks))
    ncg.write(out, recs)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("build", "make", "run"):
        s = sub.add_parser(c)
        s.add_argument("--llama", type=pathlib.Path, default=ROOT / "scratch" / "llama.cpp-3ea58b12")
    sub.choices["make"].add_argument("--out", type=pathlib.Path, default=FIXTURES)
    s = sub.add_parser("check")
    s.add_argument("--out", type=pathlib.Path, required=True)
    s.add_argument("--fixtures", type=pathlib.Path, default=FIXTURES)
    s = sub.add_parser("slice")
    s.add_argument("--src", type=pathlib.Path, nargs="+", required=True)
    s.add_argument("--out", type=pathlib.Path, required=True)
    s.add_argument("--blocks", type=int, default=7)
    s.add_argument("--mtp", action="store_true")
    s = sub.choices["run"]
    s.add_argument("--model", type=pathlib.Path, required=True)
    s.add_argument("--out", type=pathlib.Path, required=True)
    s.add_argument("--tokens", type=int, default=512)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--ref", action="store_true", help="also run ref.py and report llama.cpp vs ref per seam")
    a = ap.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
    if a.cmd == "build":
        print(build(a.llama))
    elif a.cmd == "make":
        man = make(a.llama, a.out)
        for lay, d in man["layouts"].items():
            print(f"{lay}: worst rel {d['worst_rel']:.3g} (bar {BARS[lay]})")
    elif a.cmd == "check":
        return check(a.out, a.fixtures)
    elif a.cmd == "slice":
        print(slice_model(a.src, a.out, a.blocks, a.mtp))
    elif a.cmd == "run":
        res = run(a.llama, a.model, a.out, a.tokens, a.ref, a.seed)
        for k, v in sorted(res.items()):
            print(f"{k:28s} {v:.3g}")
    return 0
