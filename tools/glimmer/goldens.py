"""Muse Glimmer goldens: llama.cpp 3cf03257 on the CPU against our numpy reference (ref.py).

  python3 tools/glimmer/goldens.py build [--src DIR] [--build DIR]   CPU-only llama.cpp + the driver
  python3 tools/glimmer/goldens.py make  [--out DIR] [--tokens N]    tiny trunk + drafter -> tests/fixtures/glimmer
  python3 tools/glimmer/goldens.py check --out DIR                   regenerate the tiny GGUFs, verify sha256,
                                                                     re-check ref.py against the committed goldens,
                                                                     write the 2-block slice + the full golden
  python3 tools/glimmer/goldens.py slice --src A.gguf [B.gguf ...] --out S.gguf [--blocks N]
  python3 tools/glimmer/goldens.py run --src DIR --build DIR --model S.gguf --out G.gld [--tokens N] [--ref]

Golden records (GLD1, gld.py): "tokens"; "llama.<seam>" from llama.cpp's graph (logits (T, V) from the API,
logits_head / logits_scaled / result_output from the head chain, every cb-named seam as (1, T, ...)); "ref.<name>"
= ref.py's intermediates under the same seam names. The manifest pins the llama.cpp commit, the seeds, the tiny
GGUF sha256s and the per-seam rel errors (rel = max|ref - llama| / max|llama|; bar 1e-5: every tiny weight is
F32, so the only slack is llama.cpp's f32 accumulation order).

The dflash drafter's golden (GL0.7): llama_ref --dflash-golden runs the trunk's prefill with its target layers'
input embeddings extracted (the taps), the drafter's injection + noise block + the selector-lattice walk over the
tiny trunk's tokens (the mask token the caller names - the tiny vocab has no <mask>), and commits the drafter's
result_norm / result_output / lattice seams, the proposals and the round's parameters (tiny-dflash.llama.gld).
ref.py's DFlashModel reproduces them from the trunk's own seams: the f32 seams within the bar, the proposed block
exactly. `run --ref` needs weights gguf.decode can read (F32/F16/BF16/Q8_0/Q4_K/Q6_K/MXFP4/I32) - since GL0.1b a
real Q4_K slice decodes too (gguf.q4_k_decode, bit-equal to llama.cpp's dequantize_row_q4_K), and since
gl0-q4k-dequant a Q4_K_M-style slice that keeps the sensitive tensors at Q6_K decodes too (gguf.q6_k_decode, the
same port of dequantize_row_q6_K).

`real` makes the real slice's goldens (GL0.1b): llama.cpp CPU twice on the slice, the two runs bit-equal, the
golden + the fixed token ids + the manifest written beside them (NVMe, not in git); `check-real` compares
ref.py against those goldens, prints the measured floor per seam, judges REAL_BARS (the manager's 12-20
ruling), rc 1 on any breach. The goldens live at REAL_GOLDENS (read only) with REAL_GOLDENS_FALLBACK as the
fallback; `grade` is the helper later GL0 kernels grade a kernel output against them.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from glimmer.goldens import main as _main
    sys.exit(_main())

import numpy as np

from . import gld, gguf, ref, tiny

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "glimmer"
LLAMA_COMMIT = "3cf03257f219afbe7334045ff7c6a06ac68c627d"
# the pinned clone (git fetch --depth 1 <commit> into scratch/llama-src); build / make / run take --src
LLAMA_SRC = ROOT / "scratch" / "llama-src"
LLAMA_BUILD = ROOT / "scratch" / "llama-build"
BARS = {"f32": 1e-5}
# GL0.1b-bar (the manager's 12-20 ruling): the real slice's check bar is 4.5e-2 per seam. ref.py's measured floor
# on the real Q4_K slice is 2.94e-2 (512) / 3.49e-2 (3072) - inherent to a float64 reference against llama.cpp's
# Q8_K activation-quantised backend, not a defect (REPORT-gl0-1b-real-goldens.md) - so the bar sits above it and
# check-real prints the measured floor per seam.
REAL_BARS = {"real": 4.5e-2}
# GL0.1b-bar: where the real goldens live - the plan's destination under /opt/llm (read only, the manager's copy),
# with this worktree's scratch/ copy as the fallback. check-real defaults to real_goldens_dir().
REAL_GOLDENS = pathlib.Path("/opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/goldens")
REAL_GOLDENS_FALLBACK = ROOT / "scratch" / "glimmer-goldens"
# GL0.1b-bar: the manager's 12-20 ruling's second condition for kernels - a GL0 kernel is never held to a tighter
# bar than the float64 reference itself, so its rel on a seam must be within GRADE_REF_SLACK x ref.py's rel (the
# measured floor) on that seam, as well as within REAL_BARS["real"]. grade() applies it; grade_pass is the rule.
GRADE_REF_SLACK = 1.2
THREADS = 1
# every seam llama.cpp's graph names, in the order the golden lists them; "{}" = per layer, the RoPE seams
# exist only on the local (is_swa) layers
SEAMS = ["embd_norm", "attn_norm-{}", "attn_gate_proj-{}", "Qcur_normed-{}", "Kcur_normed-{}",
         "Qcur_rope-{}", "Kcur_rope-{}", "attn_out-{}", "attn_gate_sig-{}", "attn_gated-{}",
         "attn_o_proj-{}", "attn_post_norm-{}", "ffn_inp-{}", "ffn_norm-{}", "ffn_out-{}",
         "ffn_post_norm-{}", "l_out-{}", "result_norm", "logits_head", "logits_scaled",
         "result_output", "logits"]


def llama_bin(build: pathlib.Path) -> pathlib.Path:
    return build / "bin" / "llama_ref"


def build(src: pathlib.Path, out: pathlib.Path) -> pathlib.Path:
    """CPU-only llama.cpp (no GPU backends) and the driver; out/bin holds the libs and llama_ref."""
    bin_ = out / "bin"
    if not (bin_ / "libllama.so").exists():
        subprocess.run(["cmake", "-S", str(src), "-B", str(out), "-G", "Ninja", "-DGGML_CUDA=OFF", "-DGGML_HIP=OFF",
                        "-DGGML_VULKAN=OFF", "-DGGML_METAL=OFF", "-DLLAMA_CURL=OFF", "-DCMAKE_BUILD_TYPE=Release",
                        "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_SERVER=OFF", "-DGGML_NATIVE=ON"], check=True)
        subprocess.run(["ninja", "-C", str(out), "-j", "20", "llama"], check=True)
    exe = llama_bin(out)
    drv = pathlib.Path(__file__).with_name("llama_ref.cpp")
    if not exe.exists() or exe.stat().st_mtime < drv.stat().st_mtime:
        # src/ on the include path: the driver reaches the dflash API's staging header (src/llama-ext.h)
        subprocess.run(["g++", "-O2", "-std=c++17", "-I", str(src / "include"), "-I", str(src / "ggml" / "include"),
                        "-I", str(src / "src"),
                        str(drv), "-o", str(exe), "-L", str(bin_), "-lllama", "-lggml", "-lggml-base",
                        f"-Wl,-rpath,{bin_}"], check=True)
    return exe


def run_llama(exe, model, toks, out, ubatch=0, threads=THREADS, read: bool = True) -> dict:
    cmd = [str(exe), str(model), str(out), "--tokens", ",".join(map(str, toks)), "--threads", str(threads)]
    if ubatch:
        cmd += ["--ubatch", str(ubatch)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"llama_ref failed ({r.returncode}):\n{r.stderr[-4000:]}")
    return gld.read(out) if read else {}


def check_dflash(exe, target, drafter, threads=THREADS) -> None:
    """The drafter GGUF loads and its context builds against the trunk's (llama-context.cpp's ctx_other)."""
    r = subprocess.run([str(exe), "--check-dflash", str(target), str(drafter), "--threads", str(threads)],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"llama_ref --check-dflash failed ({r.returncode}):\n{r.stderr[-4000:]}")


def run_dflash(exe, target, drafter, toks, out, mask, threads=THREADS) -> dict:
    """The drafter's golden round: the trunk's taps injected, the noise block decoded, the walk run
    (llama_ref --dflash-golden)."""
    cmd = [str(exe), "--dflash-golden", str(target), str(drafter), str(out),
           "--tokens", ",".join(map(str, toks)), "--mask", str(mask), "--threads", str(threads)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"llama_ref --dflash-golden failed ({r.returncode}):\n{r.stderr[-4000:]}")
    return gld.read(out)


def taps_from(trunk_out: dict, target_layers) -> np.ndarray:
    """The taps ref.py feeds the drafter: the trunk's residual stream entering each target layer
    (muse-glimmer.cpp registers t_layer_inp[il] = inpL - layer 0's input is the embedding norm)."""
    return np.concatenate([trunk_out["embd_norm"] if t == 0 else trunk_out[f"l_out-{t - 1}"]
                           for t in target_layers], axis=1)


def compare_dflash(L: dict, R: dict) -> dict:
    """seam -> rel error (ref.py vs llama.cpp) on the drafter's f32 seams."""
    res = {}
    for s in ("result_norm", "result_output", "lattice"):
        name = f"dflash.{s}"
        res[name] = rel(R[s], L[name])
    return res


def canon_llama(raw: dict) -> dict:
    """llama_ref's dump -> the golden seams: drop the (view)/(permuted) records, strip the leading sequence dim."""
    out = {}
    for name, a in raw.items():
        if "(" in name:
            continue
        if a.ndim > 1 and a.shape[0] == 1:
            a = a[0]
        out[name] = a
    return out


def rel(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    fin = np.isfinite(b)
    if not np.array_equal(fin, np.isfinite(a)):
        return float("inf")
    if not fin.any():
        return 0.0
    return float(np.abs(a[fin] - b[fin]).max() / max(np.abs(b[fin]).max(), 1e-30))


def compare(L: dict, R: dict, pattern: list) -> dict:
    """seam -> rel error (max|ref - llama| / max|llama|); a missing seam is inf, the global layers have no RoPE."""
    res = {}
    for s in SEAMS:
        names = [s.format(il) for il in range(len(pattern))] if "{}" in s else [s]
        for name in names:
            if "{}" in s and s.startswith(("Qcur_rope", "Kcur_rope")) \
                    and not pattern[int(name.rsplit("-", 1)[1])]:
                continue      # the NoPE (global) layers have no RoPE seam
            if name not in L or name not in R:
                res[name] = float("inf")
                continue
            a, b = L[name], R[name]
            if a.shape != b.shape:
                b = b.reshape(a.shape)          # the K seams collapse n_head_kv = 1 into head_dim
            res[name] = rel(b, a)
    return res


def make(src: pathlib.Path, build_dir: pathlib.Path, out: pathlib.Path, n_tokens: int = 40) -> dict:
    """llama.cpp twice on the tiny trunk (bit-equal), the drafter's context checked, the seams committed
    (tiny-glimmer.llama.gld) and the manifest written to out."""
    exe = build(src, build_dir)
    out.mkdir(parents=True, exist_ok=True)
    work = ROOT / "scratch" / "glimmer"
    work.mkdir(parents=True, exist_ok=True)
    gg, df = work / "tiny-glimmer.gguf", work / "tiny-dflash.gguf"
    tiny.write_glimmer(gg)
    tiny.write_dflash(df)
    toks = tiny.tokens(n_tokens)
    raw1 = run_llama(exe, gg, toks, work / "llama-tiny-1.gld")
    raw2 = run_llama(exe, gg, toks, work / "llama-tiny-2.gld")
    if set(raw1) != set(raw2) or any(not np.array_equal(raw1[k], raw2[k]) for k in raw1):
        raise RuntimeError("llama.cpp is not bit-reproducible on the tiny trunk")
    check_dflash(exe, gg, df)
    L = canon_llama(raw1)
    m = ref.Model(gg)
    R_trunk = m.forward(toks)
    res = compare(L, R_trunk, m.p["pattern"])
    bad = {k: v for k, v in res.items() if v > BARS["f32"]}
    if bad:
        raise RuntimeError(f"llama.cpp and ref.py disagree past {BARS['f32']}: {bad}")
    recs = {"tokens": np.asarray(toks, np.int32)}
    recs.update({f"llama.{k}": v for k, v in L.items()})
    gld.write(out / "tiny-glimmer.llama.gld", recs)

    # GL0.7: the drafter's golden - the trunk's taps through llama.cpp's injection + noise block +
    # walk (bit-reproducible), and ref.py's DFlashModel against it
    mask = tiny.geometry.DFLASH_PARAMS["vocab_size"] - 1
    raw_df1 = run_dflash(exe, gg, df, toks, work / "llama-dflash-1.gld", mask)
    raw_df2 = run_dflash(exe, gg, df, toks, work / "llama-dflash-2.gld", mask)
    if set(raw_df1) != set(raw_df2) or any(not np.array_equal(raw_df1[k], raw_df2[k]) for k in raw_df1):
        raise RuntimeError("llama.cpp is not bit-reproducible on the tiny drafter")
    L_df = canon_llama(raw_df1)
    taps = taps_from(R_trunk, tiny.geometry.DFLASH_PARAMS["target_layers"])
    mdf = ref.DFlashModel(df, gg)
    R_df = mdf.forward(toks, taps, toks[-1], mask)
    res_df = compare_dflash(L_df, R_df)
    bad_df = {k: v for k, v in res_df.items() if v > BARS["f32"]}
    if bad_df:
        raise RuntimeError(f"llama.cpp and ref.py disagree past {BARS['f32']} on the drafter: {bad_df}")
    if not np.array_equal(R_df["proposals"], L_df["dflash.proposals"]):
        raise RuntimeError("the drafter's proposed block differs:\n"
                           f"ref   {R_df['proposals'].tolist()}\n"
                           f"llama {L_df['dflash.proposals'].tolist()}")
    # the committed golden: the drafter's seams, the walk's proposals and the round's parameters
    commit_df = ("dflash.result_norm", "dflash.result_output", "dflash.lattice", "dflash.proposals",
                 "dflash.mask", "dflash.anchor", "dflash.pos0", "dflash.block_size", "dflash.top_k",
                 "dflash.causal", "dflash.target_layers", "dflash.tokens")
    gld.write(out / "tiny-dflash.llama.gld", {k: L_df[k] for k in commit_df})

    manifest = {"llama_cpp": LLAMA_COMMIT, "weight_seed": tiny.SEED, "token_seed": tiny.SEED + 1,
                "tokens": toks, "gguf_sha256": {gg.name: tiny.sha256(gg), df.name: tiny.sha256(df)},
                "bars": BARS, "dflash": "injection + noise block + walk (llama_ref --dflash-golden)",
                "golden": "tiny-glimmer.llama.gld", "model": gg.name,
                "dflash_golden": "tiny-dflash.llama.gld", "dflash_mask": mask,
                "dflash_rel": res_df, "dflash_worst_rel": max(res_df.values()),
                "rel": res, "worst_rel": max(res.values())}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def check(out: pathlib.Path, fixtures: pathlib.Path = FIXTURES) -> int:
    """The fixture dir the tests read: the tiny GGUFs (sha256 = the manifest's), a 2-block slice of the trunk,
    and tiny-glimmer.full.gld = the committed llama.cpp seams + ref.py's intermediates, each seam within the bar."""
    man = json.loads((fixtures / "manifest.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    bad = 0
    for fn in man["gguf_sha256"]:
        (tiny.write_glimmer if fn.startswith("tiny-glimmer") else tiny.write_dflash)(out / fn)
        got = tiny.sha256(out / fn)
        if got != man["gguf_sha256"][fn]:
            print(f"{fn}: sha256 {got} != manifest {man['gguf_sha256'][fn]}", file=sys.stderr)
            bad += 1
    if bad:
        return 1
    slice_model([out / "tiny-glimmer.gguf"], out / "tiny-glimmer.slice.gguf", n_blocks=2)
    tiny.write_glimmer_wide(out / "tiny-glimmer-wide.gguf")   # GL1.2's placement tests (no golden)
    G = gld.read(fixtures / man["golden"])
    toks = [int(t) for t in G["tokens"]]
    L = {k[6:]: v for k, v in G.items() if k.startswith("llama.")}
    m = ref.Model(out / man["model"])
    R = m.forward(toks)
    worse = {k: v for k, v in compare(L, R, m.p["pattern"]).items() if v > BARS["f32"]}
    if worse:
        print(f"ref.py vs llama.cpp past {BARS['f32']}: {worse}", file=sys.stderr)
        bad += 1
    # the drafter's golden (GL0.7): ref.py's DFlashModel - the taps from the trunk's own seams - against
    # the committed llama.cpp records; the tests read it from the fixture dir too, so it is copied there
    if "dflash_golden" in man:
        (out / man["dflash_golden"]).write_bytes((fixtures / man["dflash_golden"]).read_bytes())
        G_df = gld.read(fixtures / man["dflash_golden"])
        toks_df = [int(t) for t in G_df["dflash.tokens"]]
        taps = taps_from(R, [int(t) for t in G_df["dflash.target_layers"]])
        mdf = ref.DFlashModel(out / "tiny-dflash.gguf", out / man["model"])
        R_df = mdf.forward(toks_df, taps, int(G_df["dflash.anchor"].item()), int(G_df["dflash.mask"].item()))
        L_df = {k: v for k, v in G_df.items() if k.startswith("dflash.")}
        worse_df = {k: v for k, v in compare_dflash(L_df, R_df).items() if v > BARS["f32"]}
        if worse_df:
            print(f"ref.py vs llama.cpp past {BARS['f32']} on the drafter: {worse_df}", file=sys.stderr)
            bad += 1
        if not np.array_equal(R_df["proposals"], G_df["dflash.proposals"]):
            print("the drafter's proposed block differs from the committed golden", file=sys.stderr)
            bad += 1
    recs = {"tokens": G["tokens"]}
    recs.update({f"llama.{k}": v for k, v in L.items()})
    recs.update({f"ref.{k}": v for k, v in R.items()})
    gld.write(out / "tiny-glimmer.full.gld", recs)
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


def slice_model(src, out, n_blocks: int = 5) -> pathlib.Path:
    """Blocks 0..n_blocks-1 (+ the embedding, head and norms) of a llama.cpp-named GGUF, shards allowed,
    tensor bytes copied as they are."""
    head, where = _open_shards(src)
    a = "muse-glimmer"
    n_all = head.value(f"{a}.block_count")
    keep = list(range(n_blocks))
    w = gguf.Writer(head.value("general.alignment", 32))
    for k, (tn, v) in head.meta.items():
        if k.startswith("split.") or k == "general.alignment":
            continue
        if k == f"{a}.block_count":
            v = len(keep)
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


def real_tokens(model, n: int, seed: int) -> list:
    """The fixed token ids of a real-slice golden: n ids drawn from the real tokenizer's vocab (the slice's own
    tokenizer.ggml table), deterministic in the seed - the same pattern as tiny.tokens on the tiny vocab."""
    r = gguf.Reader(model)
    V = r.value("muse-glimmer.vocab_size") or len(r.value("tokenizer.ggml.tokens", []))
    return [int(t) for t in np.random.default_rng(seed).integers(0, V, n)]


def real(src: pathlib.Path, build_dir: pathlib.Path, model: pathlib.Path, goldens_dir: pathlib.Path,
         n_tokens: int, seed: int, threads: int, ubatch: int) -> dict:
    """The real slice's goldens (GL0.1b): llama.cpp CPU over the real 5-layer slice, twice, the two runs
    bit-equal (the two GLD dumps byte-identical); the golden (tokens + every llama.<seam>), the fixed token ids
    and the manifest are written beside them (NVMe, not in git). A 3072-token prompt crosses the 2048 sliding
    window on the local layers, as the plan requires."""
    exe = build(src, build_dir)
    goldens_dir = pathlib.Path(goldens_dir)
    goldens_dir.mkdir(parents=True, exist_ok=True)
    toks = real_tokens(model, n_tokens, seed)
    stem = f"real-{n_tokens}"
    work = ROOT / "scratch" / "glimmer-real"
    work.mkdir(parents=True, exist_ok=True)
    a, b = work / f"{stem}-run1.gld", work / f"{stem}-run2.gld"
    t0 = time.time()
    run_llama(exe, model, toks, a, ubatch=ubatch, threads=threads, read=False)
    run_llama(exe, model, toks, b, ubatch=ubatch, threads=threads, read=False)
    secs = time.time() - t0
    ha, hb = tiny.sha256(a), tiny.sha256(b)
    if ha != hb:
        raise RuntimeError(f"llama.cpp is not bit-reproducible on the real slice: {stem} run1 {ha} != run2 {hb}")
    L = canon_llama(gld.read(a))
    recs = {"tokens": np.asarray(toks, np.int32)}
    recs.update({f"llama.{k}": v for k, v in L.items()})
    dst = gld.write(goldens_dir / f"{stem}.gld", recs)
    tf = goldens_dir / f"tokens-{n_tokens}.txt"
    tf.write_text("".join(f"{t}\n" for t in toks))
    man_path = goldens_dir / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    man.update({"llama_cpp": LLAMA_COMMIT, "slice": str(model), "slice_sha256": tiny.sha256(model),
                "bars": REAL_BARS,
                "two_run": "bit-equal: the two llama_ref GLD dumps are byte-identical (sha256 under runs)"})
    runs = man.setdefault("runs", {})
    runs[stem] = {"tokens_file": tf.name, "token_seed": seed, "tokens": n_tokens, "threads": threads,
                  "ubatch": ubatch or n_tokens, "n_ctx": max(4096, n_tokens), "run_seconds": round(secs, 1),
                  "golden": dst.name, "golden_sha256": tiny.sha256(dst), "golden_bytes": dst.stat().st_size,
                  "two_run_sha256": ha}
    man_path.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    a.unlink()
    b.unlink()
    return runs[stem]


def real_goldens_dir() -> pathlib.Path:
    """The real goldens dir: REAL_GOLDENS when its manifest is there (the plan's destination, read only), else
    REAL_GOLDENS_FALLBACK's (this worktree's scratch/ copy)."""
    for d in (REAL_GOLDENS, REAL_GOLDENS_FALLBACK):
        if (d / "manifest.json").is_file():
            return d
    raise FileNotFoundError(f"no goldens: neither {REAL_GOLDENS} nor {REAL_GOLDENS_FALLBACK} has a manifest.json")


def check_real(model: pathlib.Path, goldens_dir=None, n_tokens: int = 0) -> dict:
    """GL0.1b's check runner: ref.py (with gguf.q4_k_decode) against the real slice's goldens, per seam - the
    per-seam rel is ref.py's measured floor (what any implementation is judged against; check-real prints it). The
    golden's own token ids drive ref.py, so the comparison is on exactly the prompt llama.cpp saw; the slice and
    the golden are sha256-verified against the manifest first, and the tokens file must match the golden's
    tokens record. -> {stem: {seam: rel}} (rel = max|ref - llama| / max|llama|, a missing seam inf); the caller
    judges REAL_BARS. goldens_dir None -> real_goldens_dir(); n_tokens 0 checks every real-* golden the manifest
    lists."""
    goldens_dir = real_goldens_dir() if goldens_dir is None else pathlib.Path(goldens_dir)
    man = json.loads((goldens_dir / "manifest.json").read_text())
    stems = sorted(s for s in man["runs"] if s.startswith("real-"))
    if n_tokens:
        stems = [s for s in stems if s == f"real-{n_tokens}"]
        if not stems:
            raise RuntimeError(f"no real-{n_tokens} golden in {goldens_dir / 'manifest.json'}")
    if tiny.sha256(model) != man["slice_sha256"]:
        raise RuntimeError(f"{model}: sha256 != the manifest's slice_sha256 - not the slice the goldens came from")
    m = ref.Model(model)
    res = {}
    for stem in stems:
        rec = man["runs"][stem]
        gp = goldens_dir / rec["golden"]
        if tiny.sha256(gp) != rec["golden_sha256"]:
            raise RuntimeError(f"{gp}: sha256 != the manifest's - the golden is not the one recorded")
        G = gld.read(gp)
        toks = [int(t) for t in G["tokens"]]
        tf = goldens_dir / rec["tokens_file"]
        if toks != [int(x) for x in tf.read_text().split()]:
            raise RuntimeError(f"{tf}: does not match the golden's tokens record")
        L = {k[len("llama."):]: v for k, v in G.items() if k.startswith("llama.")}
        R = m.forward(toks)
        res[stem] = compare(L, R, m.p["pattern"])
        del G, R
    return res


# ref.py's measured floor per (goldens_dir, stem), computed once per process and reused by grade()
_REAL_FLOORS = {}


def grade_pass(rel: float, ref_rel: float) -> bool:
    """The manager's 12-20 ruling for one seam: PASS iff rel <= REAL_BARS["real"] AND rel <= GRADE_REF_SLACK x
    ref.py's rel on that seam (both inclusive, <=). rel is the kernel's max|kernel - golden| / max|golden|;
    ref_rel is ref.py's own rel on that seam - the measured floor check-real prints. A kernel is never held to a
    tighter bar than the float64 reference itself."""
    return rel <= REAL_BARS["real"] and rel <= GRADE_REF_SLACK * ref_rel


def _ref_floor(goldens_dir: pathlib.Path, man: dict, stem: str, G: dict) -> dict:
    """ref.py's rel on every seam of this stem's golden G - the measured floor grade() judges against - computed
    from the manifest's slice (sha256-verified) and the golden's own tokens, as check-real does. Cached per
    (goldens_dir, stem): a kernel job grading many seams runs ref.py once, not once per seam."""
    key = (str(goldens_dir), stem)
    if key in _REAL_FLOORS:
        return _REAL_FLOORS[key]
    model = pathlib.Path(man["slice"])
    if tiny.sha256(model) != man["slice_sha256"]:
        raise RuntimeError(f"{model}: sha256 != the manifest's slice_sha256 - not the slice the goldens came from")
    toks = [int(t) for t in G["tokens"]]
    L = {k[len("llama."):]: v for k, v in G.items() if k.startswith("llama.")}
    m = ref.Model(model)
    floors = compare(L, m.forward(toks), m.p["pattern"])
    _REAL_FLOORS[key] = floors
    del m
    return floors


def grade(seam: str, kernel_out, goldens_dir=None, stem: str = None, ref_rels: dict = None) -> bool:
    """grade(seam, kernel_out): the bar later GL0 kernels grade against (the manager's 12-20 ruling). PASS iff
    grade_pass(rel(kernel_out, golden[seam]), ref.py's rel on that seam) - rel <= REAL_BARS["real"] (4.5e-2) AND
    rel <= GRADE_REF_SLACK (1.2) x ref.py's rel on that seam. The golden is the stem's llama.<seam> record
    (sha256-verified against the manifest); ref.py's rel is the measured floor check-real prints - pass ref_rels
    (seam -> rel, e.g. from one check-real run) to supply it, else it is computed from the manifest's slice (once
    per stem, cached). goldens_dir defaults to real_goldens_dir(); stem picks the golden when the manifest lists
    more than one real-* run (optional when there is exactly one). Reads only - never writes the goldens dir.
    CPU only."""
    goldens_dir = real_goldens_dir() if goldens_dir is None else pathlib.Path(goldens_dir)
    man = json.loads((goldens_dir / "manifest.json").read_text())
    stems = sorted(s for s in man["runs"] if s.startswith("real-"))
    if not stems:
        raise RuntimeError(f"{goldens_dir / 'manifest.json'}: no real-* runs")
    if stem is None:
        if len(stems) != 1:
            raise RuntimeError(f"stem required: {goldens_dir} lists {', '.join(stems)} - pass stem=...")
        stem = stems[0]
    elif stem not in stems:
        raise RuntimeError(f"{goldens_dir / 'manifest.json'}: no real-* run {stem} (it lists {', '.join(stems)})")
    rec = man["runs"][stem]
    gp = goldens_dir / rec["golden"]
    if tiny.sha256(gp) != rec["golden_sha256"]:
        raise RuntimeError(f"{gp}: sha256 != the manifest's - the golden is not the one recorded")
    G = gld.read(gp)
    if "llama." + seam not in G:
        raise RuntimeError(f"{gp}: the golden has no seam {seam}")
    if ref_rels is None:
        ref_rels = _ref_floor(goldens_dir, man, stem, G)
    if seam not in ref_rels:
        raise RuntimeError(f"{stem}: ref_rels has no entry for {seam}")
    return grade_pass(rel(kernel_out, G["llama." + seam]), ref_rels[seam])


def run(src: pathlib.Path, build_dir: pathlib.Path, model: pathlib.Path, out: pathlib.Path, n_tokens: int,
        with_ref: bool, seed: int = 1) -> dict:
    """One slice (or the tiny trunk) through llama.cpp; with with_ref, ref.py's seams and the per-seam rel
    errors (--ref needs decodable weights: see the module docstring)."""
    exe = build(src, build_dir)
    r = gguf.Reader(model)
    V = r.value("muse-glimmer.vocab_size") or len(r.value("tokenizer.ggml.tokens"))
    toks = [int(t) for t in np.random.default_rng(seed).integers(0, V, n_tokens)]
    L = canon_llama(run_llama(exe, model, toks, out.with_suffix(".llama.gld")))
    del r
    recs = {"tokens": np.asarray(toks, np.int32)}
    recs.update({f"llama.{k}": v for k, v in L.items()})
    res = {}
    if with_ref:
        m = ref.Model(model)
        R = m.forward(toks)
        res = compare(L, R, m.p["pattern"])
        recs.update({f"ref.{k}": v for k, v in R.items()})
    gld.write(out, recs)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("build", "make", "run", "real"):
        s = sub.add_parser(c)
        s.add_argument("--src", type=pathlib.Path, default=LLAMA_SRC)
        s.add_argument("--build", type=pathlib.Path, default=LLAMA_BUILD)
    s = sub.choices["make"]
    s.add_argument("--out", type=pathlib.Path, default=FIXTURES)
    s.add_argument("--tokens", type=int, default=40)
    s = sub.add_parser("check")
    s.add_argument("--out", type=pathlib.Path, required=True)
    s.add_argument("--fixtures", type=pathlib.Path, default=FIXTURES)
    s = sub.add_parser("slice")
    s.add_argument("--src", type=pathlib.Path, nargs="+", required=True)
    s.add_argument("--out", type=pathlib.Path, required=True)
    s.add_argument("--blocks", type=int, default=5)
    s = sub.choices["run"]
    s.add_argument("--model", type=pathlib.Path, required=True)
    s.add_argument("--out", type=pathlib.Path, required=True)
    s.add_argument("--tokens", type=int, default=512)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--ref", action="store_true", help="also run ref.py and report llama.cpp vs ref per seam")
    s = sub.choices["real"]
    s.add_argument("--model", type=pathlib.Path, required=True, help="the real slice GGUF")
    s.add_argument("--goldens", type=pathlib.Path, required=True, help="the goldens dir beside the slice (NVMe)")
    s.add_argument("--tokens", type=int, default=512)
    s.add_argument("--seed", type=int, default=20261219)
    s.add_argument("--threads", type=int, default=16)
    s.add_argument("--ubatch", type=int, default=0)
    s = sub.add_parser("check-real")
    s.add_argument("--model", type=pathlib.Path, required=True, help="the real slice GGUF the goldens came from")
    s.add_argument("--goldens", type=pathlib.Path, default=None,
                   help=f"the goldens dir (manifest.json inside); default: {REAL_GOLDENS}, else "
                        f"{REAL_GOLDENS_FALLBACK}")
    s.add_argument("--tokens", type=int, default=0, help="check only this golden's size; default: every real-* golden")
    a = ap.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
    if a.cmd == "build":
        print(build(a.src, a.build))
    elif a.cmd == "make":
        man = make(a.src, a.build, a.out, a.tokens)
        print(f"worst rel {man['worst_rel']:.3g} (bar {BARS['f32']})")
    elif a.cmd == "check":
        return check(a.out, a.fixtures)
    elif a.cmd == "slice":
        print(slice_model(a.src, a.out, a.blocks))
    elif a.cmd == "run":
        res = run(a.src, a.build, a.model, a.out, a.tokens, a.ref, a.seed)
        for k, v in sorted(res.items()):
            print(f"{k:28s} {v:.3g}")
    elif a.cmd == "real":
        info = real(a.src, a.build, a.model, a.goldens, a.tokens, a.seed, a.threads, a.ubatch)
        print(json.dumps(info, indent=1, sort_keys=True))
    elif a.cmd == "check-real":
        res = check_real(a.model, a.goldens, a.tokens)
        bar = REAL_BARS["real"]
        rc = 0
        for stem in sorted(res):
            seams = res[stem]
            bad = sorted(k for k, v in seams.items() if not v <= bar)
            print(f"{stem}: measured floor per seam (rel = max|ref - llama| / max|llama|), bar {bar:.3g}")
            for k in sorted(seams):
                print(f"{stem} {k:24s} {seams[k]:.3g}")
            worst = max(seams.values(), default=float("inf"))
            print(f"{stem}: {len(seams)} seams, worst floor {worst:.3g}, bar {bar:.3g} - "
                  + ("FAIL: " + ", ".join(bad) if bad else "PASS"))
            rc |= bool(bad)
        return rc
    return 0
