#!/usr/bin/env python3
"""tools/qwen4/crosscheck.py - one Qwen4 GGUF through the compiled engine (saguaro-qfn --native with its pack),
greedily, its logits judged against llama.cpp (the referee) teacher-forced on the engine's own picks. The pre-release
correctness check for a Flash-Next-sized Qwen4 (tools/qwen4/make_synthetic.py writes one).

Per prompt (a short one, and one past the QSA budget so the indexer's selection runs) the engine decodes --gen tokens
greedily from random ids; llama.cpp (tools/llm_logits_dump.cpp's dump, CPU) reads the prompt plus those picks, and its
rows at the generated positions are compared with the engine's: KL(llama || engine) and top-1 agreement. Two
implementations round differently and the first rows after a random prompt are the most sensitive ones (64 ids: KL
0.09-0.15 on the first row, the old runtime driver 0.11), so the bars catch a wrong graph (nats of KL), not rounding.

    crosscheck.py --model X.gguf --pack DIR --llama BIN [--qfn BIN] [--gen 16] [--lens 64,3000] [--mtp] [--dry-run]
                  [--repeat] [--cpu-share F] [--pcie-frac F]

Repeatable by default: the compiled engine's two timing-dependent CPU/GPU splits are pinned - the decode's missed
experts read over PCIe vs computed on the CPU (--pcie-frac, default 0.3; unpinned the start-up probe sets it, e.g.
0.31 or 0.32 run to run) and the prompt's CPU share (SAGUARO_PREFILL_CPU_SHARE, default 0.5 here: the CPU rows are
exercised; unpinned `auto` follows measured times).  --repeat runs the compiled engine twice and requires the two
dumps to be bit-identical.

--mtp (a file with its MTP block, make_synthetic.py --mtp): the drafter is built (tools/mtp_from_gguf.py into
<pack>/mtp) and the compiled engine runs again drafting (--spec 3); its greedy picks must equal the plain run's.

--pack DIR is built first when it has no index.txt (engines/qfn/tools/iq_pack.py; set SAGUARO_GGUF_PY to llama.cpp's
gguf-py). Uses one GPU per run (CUDA_VISIBLE_DEVICES as given). Exit 0: every compared row agrees within the bars.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import shlex
import shutil
import subprocess
import sys

import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # (gate_work beside this file)
import gate_work as GW  # noqa: E402  (tools/qwen4/gate_work.py: the work folder on disk, removed when the run ends)

ROOT = pathlib.Path(__file__).resolve().parents[2]
BUILD = ROOT / "build-q4-sm75"
REF_KL_BAR = 0.15      # mean KL(llama || engine) per row: rounding stays under it, a wrong graph is orders of magnitude above
REF_TOP1 = 0.8         # top-1 agreement with llama.cpp at the generated positions


def ids(n: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    return [int(x) for x in rng.integers(1000, 200000, n)]   # ordinary tokens, no specials


def commands(a, toks: list[int], qfn_out: pathlib.Path) -> list:
    t = ",".join(map(str, toks))
    ctx = str(max(4096, len(toks) + a.gen + 64))
    # a native pack runs every token through verify windows: --spec T (no drafter: suffix drafts only) and --prefill
    # CHUNK are required; the greedy picks are the plain greedy decode's, the dump one row per generated token
    qfn = [str(a.qfn), "--native", str(a.model), "--pack", str(a.pack), "--tokens", t, "--max-new", str(a.gen),
           "--max-context", ctx, "--greedy", "--spec", "3", "--prefill", "2048", "--dump-logits", str(qfn_out),
           "--expert-profile", str(run_profile(a)), "--expert-cache", "auto", "--pcie-frac", str(a.pcie_frac),
           "--adapt-every", "100000", "--adapt-async", "0", "--adapt-swaps", "0"]
    return qfn


def run_profile(a) -> pathlib.Path:
    """The profile a compiled run reads: a fresh copy of --expert-profile per run (main makes it), as the engine may
    save over the file it was given; placement pinned (no adaptive swaps) so a repeat sees the same residency."""
    p = getattr(a, "run_profile", None)
    return p if isinstance(p, pathlib.Path) else a.expert_profile


def native_pack(pack: pathlib.Path) -> bool:
    """iq_pack.py's pack (the compiled engine reads it as a native pack: native_experts.txt is its completion marker)."""
    return (pack / "native_experts.txt").exists() or not (pack / "index.txt").exists()


def qfn_args_problem(cmd: list[str], pack_is_native: bool) -> str:
    """The compiled engine's own rule for a native pack (generate.cpp: --native, --spec T >= 2, --prefill CHUNK for a
    prompt of more than one token, no --keep-canonical), checked before a card run; "" when the command passes."""
    if not pack_is_native:
        return ""
    def val(flag):
        return cmd[cmd.index(flag) + 1] if flag in cmd[:-1] else None
    toks = (val("--tokens") or "").split(",")
    if val("--native") is None:
        return "a native pack needs --native SHARD1"
    if not (val("--spec") or "0").isdigit() or int(val("--spec") or 0) < 2:
        return "a native pack needs --spec T (T >= 2)"
    pf = val("--prefill")
    if len(toks) > 1 and (pf is None or (pf != "auto" and not pf.startswith("auto:") and (not pf.isdigit() or int(pf) <= 0))):
        return "a native pack needs --prefill CHUNK"
    if val("--expert-profile") is None or val("--expert-cache") is None:
        return "--spec needs the device residency table: --expert-profile FILE and --expert-cache"
    if "--keep-canonical" in cmd:
        return "a native pack refuses --keep-canonical"
    return ""


def draft_same(plain: np.ndarray, spec: np.ndarray, floor: float = 0.05) -> tuple[bool, str]:
    """Drafting's greedy picks against the plain run's. Verify windows of another size round differently, so a first
    split where the plain run's top two are closer than that rounding (2x the rows' largest |dlogit| before it, at
    least `floor`) is a near-tie, not a drafting error; after a split the texts differ, so only the first counts."""
    pp, sp = np.argmax(plain, axis=1), np.argmax(spec, axis=1)
    d = np.nonzero(pp != sp)[0]
    if len(d) == 0:
        return True, ""
    i = int(d[0])
    top2 = np.sort(plain[i])[-2:]
    gap = float(top2[1] - top2[0])
    noise = max(floor, 2.0 * float(np.abs(plain[:i] - spec[:i]).max()) if i else floor)
    if gap < noise:
        return True, f" up to row {i}, where the plain run's top two are {gap:.4f} apart (a near-tie under {noise:.4f})"
    return False, f" at row {i} (top-two gap {gap:.4f} >= rounding {noise:.4f})"


def load_qfn(path: pathlib.Path) -> np.ndarray:
    raw = np.fromfile(path, dtype="<i4", count=2)
    n_vocab, n_rows = int(raw[0]), int(raw[1])
    return np.fromfile(path, dtype="<f4", offset=8).reshape(n_rows, n_vocab)


def kl_rows(ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    """KL(ref || x) per row."""
    out = []
    for r, y in zip(ref.astype(np.float64), x.astype(np.float64)):
        lr = r - r.max(); lr -= np.log(np.exp(lr).sum())
        ly = y - y.max(); ly -= np.log(np.exp(ly).sum())
        out.append(float(np.sum(np.exp(lr) * (lr - ly))))
    return np.array(out)


def referee(llama_rows: np.ndarray, rows: np.ndarray) -> dict:
    """An engine's greedy rows against llama.cpp's rows at the same positions (teacher-forced on that engine's picks)."""
    n = min(len(llama_rows), len(rows))
    k = kl_rows(llama_rows[:n], rows[:n])
    top1 = float(np.mean(np.argmax(llama_rows[:n], axis=1) == np.argmax(rows[:n], axis=1))) if n else 0.0
    return {"rows": n, "kl_mean": float(k.mean()) if n else 0.0, "kl_first": float(k[0]) if n else 0.0, "top1": top1}


def referee_ok(score: dict) -> bool:
    """The compiled engine is close enough to llama.cpp: a right graph, whatever its rounding."""
    return score["kl_mean"] <= REF_KL_BAR and score["top1"] >= REF_TOP1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=pathlib.Path, required=True)
    ap.add_argument("--pack", type=pathlib.Path, required=True, help="the compiled engine's pack folder (built if empty)")
    ap.add_argument("--qfn", type=pathlib.Path, default=BUILD / "saguaro-qfn")
    ap.add_argument("--gen", type=int, default=16)
    ap.add_argument("--lens", default="64,3000", help="prompt lengths (one past 2051 runs the QSA selection)")
    ap.add_argument("--vocab", type=int, default=248320)
    ap.add_argument("--expert-profile", type=pathlib.Path, default=None,
                    help="an STRP expert profile for the model's layers x experts (default: <work>/expert-profile.bin); "
                         "with random weights any ranking will do, e.g. a copy of Flash-Next's (48 x 512)")
    ap.add_argument("--work", type=pathlib.Path, default=None,
                    help="where the logits go (default: a temp folder, removed when the run ends)")
    ap.add_argument("--keep-work", action="store_true",
                    help="keep the run's work folder for debugging (its path prints); default: the folder is "
                         "removed when the run ends, the saved conversations and logs with it")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    ap.add_argument("--mtp", action="store_true", help="also check drafting from the file's MTP block (compiled engine)")
    ap.add_argument("--llama", type=pathlib.Path, required=True,
                    help="llm_logits_dump (tools/llm_logits_dump.cpp, CPU): the referee")
    ap.add_argument("--repeat", action="store_true", help="run the compiled engine twice: the dumps must be bit-identical")
    ap.add_argument("--cpu-share", default="0.5", help="SAGUARO_PREFILL_CPU_SHARE for the compiled engine (pinned; 'auto' "
                    "follows timing and is not repeatable)")
    ap.add_argument("--pcie-frac", type=float, default=0.3, help="the compiled engine's --pcie-frac (pinned)")
    a = ap.parse_args()
    GW.set_keep(a.keep_work)
    work = a.work or GW.default_work(None, "qwen4-xcheck-")
    GW.register(work)
    work.mkdir(parents=True, exist_ok=True)
    a.expert_profile = a.expert_profile or work / "expert-profile.bin"
    a.run_profile = work / "expert-profile-run.bin"
    fresh = lambda: shutil.copyfile(a.expert_profile, a.run_profile)
    if not a.dry_run and not a.expert_profile.exists():
        sys.exit(f"crosscheck: no expert profile at {a.expert_profile} (the compiled engine's --spec needs one)")
    pack_cmd = [sys.executable, str(ROOT / "engines" / "qfn" / "tools" / "iq_pack.py"), "--gguf", str(a.model),
                "--out", str(a.pack), "--compat-bf16"]
    if not (a.pack / "index.txt").exists():
        print("pack:", shlex.join(pack_cmd))
        if not a.dry_run:
            subprocess.run(pack_cmd, check=True)
    mtp_dir = a.pack / "mtp"
    if a.mtp and not (mtp_dir / "dense.txt").exists():
        mtp_cmd = [sys.executable, str(ROOT / "tools" / "mtp_from_gguf.py"), "--gguf", str(a.model), "--out", str(mtp_dir)]
        print("drafter:", shlex.join(mtp_cmd))
        if not a.dry_run:
            subprocess.run(mtp_cmd, check=True)
    ok = True
    for n in [int(x) for x in a.lens.split(",") if x]:
        toks = ids(n, n)
        qfn_out = work / f"qfn-{n}.bin"
        qfn = commands(a, toks, qfn_out)
        why = qfn_args_problem(qfn, native_pack(a.pack))
        if why:
            print(f"the compiled command would be refused: {why}")
            return 2
        short = lambda c: shlex.join([x if len(x) < 120 else x[:60] + "...(" + str(x.count(",") + 1) + " ids)" for x in c])
        print(f"== prompt {n} tokens\n  compiled: {short(qfn)}")
        if a.dry_run:
            continue
        qenv = dict(os.environ, SAGUARO_PREFILL_CPU_SHARE=a.cpu_share)
        fresh()
        subprocess.run(qfn, check=True, stdout=subprocess.DEVNULL, env=qenv)
        c = load_qfn(qfn_out)[-a.gen:]   # the compiled dump starts at prompt position 0
        # llama.cpp on the prompt + the engine's own picks: its rows at the generated positions
        seq = toks + [int(t) for t in np.argmax(c, axis=1)[:-1]]
        l_out = work / f"llama-{n}.f32"
        subprocess.run([str(a.llama), str(a.model), str(l_out)] + [str(t) for t in seq], check=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lr = np.fromfile(l_out, dtype="<f4").reshape(-1, a.vocab)[n - 1:n - 1 + len(c)]
        sc = referee(lr, c)
        good = referee_ok(sc)
        print(f"  llama.cpp vs compiled: {sc['rows']} rows, KL mean {sc['kl_mean']:.5f} (first row {sc['kl_first']:.5f}), "
              f"top-1 {sc['top1']:.3f} -> {'AGREE' if good else 'DIFFER'} (bars KL <= {REF_KL_BAR}, top-1 >= {REF_TOP1})")
        if a.repeat:
            again = work / f"qfn-{n}-again.bin"
            i = qfn.index("--dump-logits")
            fresh()
            subprocess.run(qfn[:i + 1] + [str(again)] + qfn[i + 2:], check=True, stdout=subprocess.DEVNULL, env=qenv)
            same = qfn_out.read_bytes() == again.read_bytes()
            good = good and same
            print(f"  repeat: the second compiled run's dump is {'bit-identical' if same else 'DIFFERENT'}")
        ok = ok and good
        if a.mtp:   # drafting must not change the greedy text (the verify windows decide every token)
            spec_out = work / f"qfn-mtp-{n}.bin"
            i = qfn.index("--dump-logits")
            spec = qfn[:i + 1] + [str(spec_out)] + qfn[i + 2:] + ["--mtp", str(mtp_dir), "--mtp-hnorm", "stream"]
            print(f"  drafting: {short(spec)}")
            fresh()
            subprocess.run(spec, check=True, stdout=subprocess.DEVNULL, env=qenv)
            s_rows = load_qfn(spec_out)[-a.gen:]
            same, note = draft_same(c, s_rows)
            ok = ok and same
            print(f"  drafting's greedy picks {'equal' if same else 'DIFFER from'} the plain run's{note}")
    if not a.dry_run:
        print("cross-check:", "PASS" if ok else "FAIL", f"(logits in {work})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(GW.run_main(main))   # (the run's work folder removed on every exit path; --keep-work keeps it)
