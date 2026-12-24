"""The real-slice parity runner: the gl0-3a C++ attention decode step over a Q4_K slice's goldens,
graded by the manager's ruling (ref/DECISIONS-ken-glimmer.md, "Manager ruling 12-20").

    python3 tools/glimmer/slice_parity.py --slice S.gguf --goldens DIR [--tokens N] [--work DIR]

For every golden the dir's manifest lists (the real-* runs; the tiny fixture's single golden too), the
golden's own token ids drive the comparison:

  * the projections the decode step reads - q / k / v / gate - are the golden's attn_norm seam through
    ref.py's mm(): the Q4_K weights dequantised by gguf.q4_k_decode (bit-equal to llama.cpp
    3cf03257's dequantize_row_q4_K) and the activations through the Q8_K path mm() routes Q4_K weights
    through - the backend's real numeric path (gl0-1b), not slack.  (The tiny model's weights are F32;
    mm() runs them clean, as the backend does.)
  * tools/glimmer/glm_step_driver.cpp runs the family's fused decode step (glm_attn_decode_step - the
    engine's per-step entry) over them token by token (rows = 1, the decode loop's shape: the ring's
    wrap and the global store's host/VRAM tiers behave as on the card, and a rows = T single call would
    corrupt the early rows' ring views once T passes the ring's capacity - the real 3072 golden
    included).  The K/V stores are F32 (the goldens' path; glm_attn_ref_test's format), the local ring
    carries window + 16 slots, the global store splits at T/2 (the tiny test's 20-at-40 rule - both
    spans get read).
  * each layer's attention seams - Qcur/Kcur normed, the local layers' roped, attn_out, the gate's sig
    and gated - are compared to the goldens (rel = max|side - golden| / max|golden|, the goldens'
    rule), and ref.py's own full-forward error on the same seams is computed beside them.
  * grading is the ruling: a seam passes at rel <= 4.5e-2 (ref.py's measured floor x ~1.3) AND
    rel <= 1.2x ref.py's rel on that seam (so a kernel cannot hide behind the loose bar when ref.py is
    accurate there).  Per-layer worst rels print beside ref.py's; rc 1 on any failing seam.

The slice and the goldens are sha256-verified against the manifest first and the tokens file is
cross-checked against the golden's tokens record (check-real's verification, unchanged).  The tiny
fixture's deterministic trunk is regenerated into scratch/ when --slice is not the file the manifest
pins (the fixtures dir holds no GGUF - goldens.py's check writes it the same way).  CPU only: the
driver is the CPU twin, compiled standalone (the llama_ref.cpp pattern).  The real slice and its
goldens live under /opt/llm - the manager runs this on them; the tiny goldens are in tree.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from glimmer.slice_parity import main as _main
    sys.exit(_main())

import numpy as np

from . import gld, goldens, ref, tiny

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORK_DEFAULT = ROOT / "scratch" / "glimmer-parity"

# The manager's ruling (ref/DECISIONS-ken-glimmer.md, 12-20): the GL0 kernels are graded against the
# goldens directly at 4.5e-2 (ref.py's measured real-slice floor x ~1.3) AND must not be worse than
# ref.py's own error on the same seam by more than 1.2x.  A seam with ref.py's rel at 0 is held to 0
# too - the clause is literal, and on these goldens no graded seam sits at 0.
BAR = 4.5e-2
REF_RATIO = 1.2

DRIVER_SRC = pathlib.Path(__file__).with_name("glm_step_driver.cpp")
FAMILY_CPU = ROOT / "models" / "glimmer" / "kernels" / "glm_attn_cpu.cpp"
SHARED_CPU = ROOT / "src" / "kernels" / "cpu" / "glimmer_attn.cpp"

# The attention seams the decode step owns (the decode step's seams end at attn_gated - o_proj and
# everything past it are projections, not the step), per layer; the RoPE seams exist only on the local
# (is_swa) layers, as in the goldens.  The driver's output file suffixes.
SEAM_FILES = {"Qcur_normed": "qnorm", "Kcur_normed": "knorm", "Qcur_rope": "qrope",
              "Kcur_rope": "krope", "attn_out": "attn", "attn_gate_sig": "sig", "attn_gated": "gated"}


def layer_seams(il: int, is_local: bool) -> list:
    out = [f"Qcur_normed-{il}", f"Kcur_normed-{il}"]
    if is_local:
        out += [f"Qcur_rope-{il}", f"Kcur_rope-{il}"]
    out += [f"attn_out-{il}", f"attn_gate_sig-{il}", f"attn_gated-{il}"]
    return out


def build_driver(work: pathlib.Path) -> pathlib.Path:
    """The driver binary, rebuilt when any of its three sources is newer (goldens.py's build's mtime
    rule); the compile is the plan's CPU-only one - the llama_ref.cpp pattern."""
    work.mkdir(parents=True, exist_ok=True)
    exe = work / "glm_step_driver"
    srcs = [DRIVER_SRC, FAMILY_CPU, SHARED_CPU]
    if not exe.exists() or any(s.stat().st_mtime > exe.stat().st_mtime for s in srcs):
        subprocess.run(["g++", "-O2", "-std=c++17", "-I", str(ROOT / "include"), "-I", str(ROOT / "models"),
                        str(DRIVER_SRC), str(FAMILY_CPU), str(SHARED_CPU), "-o", str(exe)], check=True)
    return exe


def rel_seam(side, golden) -> float:
    """goldens.rel(side, golden) - max|side - golden| / max|golden| over golden's finite entries -
    with side's shape normalised to the golden's when the element counts match (the goldens' K seams
    collapse n_head_kv = 1 into head_dim; the driver's seams come back flat)."""
    side = np.asarray(side)
    if side.shape != golden.shape:
        if side.size != golden.size:
            raise RuntimeError(f"seam shape mismatch: {side.shape} vs the golden's {golden.shape}")
        side = side.reshape(golden.shape)
    return goldens.rel(side, golden)


def goldens_list(goldens_dir: pathlib.Path, slice_path: pathlib.Path, tokens: int,
                 work: pathlib.Path) -> list:
    """[(stem, slice_path, golden_path, tokens_file)] - the goldens the dir's manifest lists.

    The real layout (goldens.py's `real`): manifest.json with runs (real-*); the slice and every golden
    are sha256-verified against the manifest and the tokens file is cross-checked against the golden's
    tokens record in the run (check-real's verification, unchanged).  The tiny fixture layout (goldens.py's
    `make`): the single committed golden, its tokens record cross-checked against the manifest's; the
    deterministic tiny trunk is regenerated into work/ when --slice is not the file the manifest pins."""
    goldens_dir = pathlib.Path(goldens_dir)
    man = json.loads((goldens_dir / "manifest.json").read_text())
    if "runs" in man:
        slice_path = pathlib.Path(slice_path)
        if not slice_path.exists():
            raise RuntimeError(f"{slice_path}: no such slice")
        if tiny.sha256(slice_path) != man["slice_sha256"]:
            raise RuntimeError(f"{slice_path}: sha256 != the manifest's slice_sha256 - not the slice the "
                               f"goldens came from")
        stems = sorted(s for s in man["runs"] if s.startswith("real-"))
        if tokens:
            stems = [s for s in stems if s == f"real-{tokens}"]
            if not stems:
                raise RuntimeError(f"no real-{tokens} golden in {goldens_dir / 'manifest.json'}")
        out = []
        for stem in stems:
            rec = man["runs"][stem]
            gp = goldens_dir / rec["golden"]
            if tiny.sha256(gp) != rec["golden_sha256"]:
                raise RuntimeError(f"{gp}: sha256 != the manifest's - the golden is not the one recorded")
            out.append((stem, slice_path, gp, goldens_dir / rec["tokens_file"]))
        return out
    gp = goldens_dir / man["golden"]
    if not gp.exists():
        raise RuntimeError(f"{gp}: no such golden")
    want = man["gguf_sha256"][man["model"]]
    slice_path = pathlib.Path(slice_path)
    if not slice_path.exists() or tiny.sha256(slice_path) != want:
        gen = work / man["model"]
        gen.parent.mkdir(parents=True, exist_ok=True)
        tiny.write_glimmer(gen)
        if tiny.sha256(gen) != want:
            raise RuntimeError(f"{gen}: regenerated sha256 != the manifest's {want}")
        slice_path = gen
    G = gld.read(gp)
    toks = [int(t) for t in G["tokens"]]
    if toks != [int(t) for t in man["tokens"]]:
        raise RuntimeError(f"{gp}: the tokens record != the manifest's tokens")
    return [("tiny", slice_path, gp, None)]


def run_golden(stem: str, gp: pathlib.Path, tokens_file, work: pathlib.Path, exe: pathlib.Path,
               m: "ref.Model") -> bool:
    """One golden: ref.py's full forward for the 1.2x baseline, the golden's attn_norm through mm()
    into the driver, the step's seams graded against the goldens at the ruling.  -> all seams passed."""
    work.mkdir(parents=True, exist_ok=True)
    G = gld.read(gp)
    toks = [int(t) for t in G["tokens"]]
    if tokens_file is not None:
        if toks != [int(x) for x in tokens_file.read_text().split()]:
            raise RuntimeError(f"{tokens_file}: does not match the golden's tokens record")
    L = {k[len("llama."):]: v for k, v in G.items() if k.startswith("llama.")}
    p = m.p
    T = len(toks)
    pat = p["pattern"]
    nh, nhkv, hd = p["heads"], p["kv_heads"], p["head_dim"]
    qdim, kdim = nh * hd, nhkv * hd
    window, split = int(p["window"]), T // 2
    n_loc = sum(1 for x in pat if bool(x))
    print(f"== {stem} ({gp}, T={T}, {p['n_layer']} layers: {n_loc} local + {p['n_layer'] - n_loc} global) ==")
    print(f"   ring window {window} capacity {window + 16}; global split {split}; K/V fmt F32; "
          f"rows = 1 per step (the decode loop's shape)")
    R = m.forward(toks)
    cfg = [f"T={T}", f"n_layer={p['n_layer']}", f"n_heads={nh}", f"n_kv={nhkv}", f"head_dim={hd}",
           f"eps={p['eps']!r}", f"freq_base={p['freq_base_swa']!r}", f"window={window}", f"split={split}",
           "fmt=0", "local=" + ",".join("1" if bool(x) else "0" for x in pat)]
    (work / "config.txt").write_text("\n".join(cfg) + "\n")
    for il in range(p["n_layer"]):
        x = L[f"attn_norm-{il}"]
        if x.shape[0] != T:
            raise RuntimeError(f"{gp}: attn_norm-{il} has T={x.shape[0]}, the golden's tokens have {T}")
        pre = f"blk.{il}."
        for nm, arr in (("q", m.mm(pre + "attn_q.weight", x)), ("k", m.mm(pre + "attn_k.weight", x)),
                        ("v", m.mm(pre + "attn_v.weight", x)), ("gate", m.mm(pre + "attn_gate.weight", x)),
                        ("qnw", m.W[pre + "attn_q_norm.weight"]), ("knw", m.W[pre + "attn_k_norm.weight"])):
            np.ascontiguousarray(arr, np.float32).tofile(work / f"in-{il}-{nm}.f32")
    r = subprocess.run([str(exe), str(work)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"glm_step_driver failed ({r.returncode}):\n{r.stderr[-4000:]}")
    print("   " + r.stdout.strip())
    rows = []
    for il in range(p["n_layer"]):
        for s in layer_seams(il, bool(pat[il])):
            key = s.rsplit("-", 1)[0]
            want = L[s]
            got = np.fromfile(work / f"out-{il}-{SEAM_FILES[key]}.f32", dtype="<f4")
            rel_k = rel_seam(got, want)
            rel_r = rel_seam(R[s], want)
            rows.append((il, s, rel_k, rel_r, rel_k <= BAR and rel_k <= REF_RATIO * rel_r))
    for il in range(p["n_layer"]):
        lrows = [r for r in rows if r[0] == il]
        print(f"   layer {il}:")
        for _, s, rk, rr, ok in lrows:
            print(f"     {s:20s} kernel {rk:.3e}  ref {rr:.3e}  {'PASS' if ok else 'FAIL'}")
        wk = max(r[2] for r in lrows)
        wr = max(r[3] for r in lrows)
        print(f"     layer {il} worst: kernel {wk:.3e} / ref {wr:.3e}")
    bad = [s for _, s, _, _, ok in rows if not ok]
    worst_k = max(r[2] for r in rows)
    worst_r = max(r[3] for r in rows)
    print(f"{stem}: {len(rows)} seams, worst kernel {worst_k:.3e}, worst ref {worst_r:.3e} - bar {BAR:.1e}, "
          f"kernel <= {REF_RATIO}x ref - " + ("FAIL: " + ", ".join(bad) if bad else "PASS"))
    del G, R
    return not bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slice", type=pathlib.Path, required=True,
                    help="the GGUF the goldens came from (the real slice; the tiny trunk is regenerated "
                         "into the work dir when this is not the file the manifest pins)")
    ap.add_argument("--goldens", type=pathlib.Path, required=True,
                    help="the goldens dir (manifest.json inside: goldens.py's `real` layout, or the "
                         "tiny fixture's)")
    ap.add_argument("--tokens", type=int, default=0,
                    help="only this golden's size (the real-* layout); default: every real-* golden")
    ap.add_argument("--work", type=pathlib.Path, default=WORK_DEFAULT,
                    help="the scratch dir for the driver build and the I/O (default: scratch/glimmer-parity)")
    a = ap.parse_args(argv)
    work = pathlib.Path(a.work)
    exe = build_driver(work)
    items = goldens_list(a.goldens, a.slice, a.tokens, work)
    m = ref.Model(items[0][1])   # the weights: loaded once, every golden's forward runs on them
    rc = 0
    for stem, _slice, gp, tokens_file in items:
        rc |= not run_golden(stem, gp, tokens_file, work / stem, exe, m)
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())