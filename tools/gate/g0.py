#!/usr/bin/env python3
"""tools/gate/g0.py - the G0 build-identical gate (ARCH 15.1's G0 row, PLAN-migration P1 item 14): the two builds'
`.text/.rodata/.nv_fatbin` sections and kernel list equal - the bench/maya-qfn eq-compare method as a script.

G0 gates the pure-move commits (PLAN-migration P1 item 10's BLD-4: `saguaro_kernel_variants()` replacing the
wrapper .cu files, "Gate G0 after replicating each target's flags exactly"): a move that changed nothing measurable
must produce byte-identical code.  A commit whose FLAGS change is not gated with G0 (PLAN-migration P1 item 3:
G1 + G3 instead) - G0 compares what the link produced, so identical flags on both sides are the premise, checked
by the caller (the section equality below is the measurement, not a proxy for it).

Inputs (--gate G0):
  --g0-base      the base build's engine binary (the side G0 compares against)
  --g0-cand      the candidate build's binary (default: the config's exe - the TEST build under SAGUARO_TEST_EXE)
  --g0-sections  comma-separated ELF sections (default .text,.rodata,.nv_fatbin - ARCH 15.1's list)
  --g0-cmp-json  judge mode: a recorded comparison file instead of running objcopy/cuobjdump (the CPU tests and
                 any re-judgement of a finished run read this; shape below)

The measurement calls objcopy (one section at a time, sha256 of the extracted bytes) and cuobjdump (the kernel
list); neither is copied here.  A missing section records None and fails the rule - a build without .nv_fatbin is
not build-identical to one with it, and a section missing on BOTH sides fails too (objcopy exits 0 with an empty
file for a section that is not there, so an empty extraction records None; p1-gate-fold MEDIUM-1).  A failed
kernel lister records null and fails the rule the same way - two unmeasured sides are not two equal ones.  The
kernel list is `cuobjdump --list-elf`'s output, whitespace-normalised, sorted, compared line for line (the fatbin's
embedded modules' names; on a HIP build the manager points SAGUARO_G0_KERNEL_CMD at the right lister - the seam is
the module's KERNEL_CMD).

The recorded comparison (the --g0-cmp-json shape, and what the result JSON's "measure" carries):
  {"base": {"sections": {".text": "<sha256>|null", ...}, "kernels": ["...", ...]|null},
   "cand": {"sections": {...}, "kernels": [...]}}
(null: the section is not in the binary / the lister failed - both fail the rule, on either side.)

Pass rule (pure, `pass_rule`): every compared section present on both sides with equal sha256, and the two kernel
lists equal.  Any difference fails and names the first one.

    tools/gate/run.py --gate G0 --host mangonel --config <cfg> --g0-base build-base/saguaro-qfn
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

GATE = "G0"
RULE = ("G0 build-identical: .text/.rodata/.nv_fatbin sections byte-equal and kernel list equal between the base "
        "and the candidate build (ARCH 15.1's eq-compare method; pure moves with identical flags)")
DEFAULT_SECTIONS = (".text", ".rodata", ".nv_fatbin")
KERNEL_CMD = ("cuobjdump", "--list-elf")      # SAGUARO_G0_KERNEL_CMD (space-separated) overrides it per box


def add_args(ap):
    g = ap.add_argument_group("G0 (build-identical)")
    g.add_argument("--g0-base", default=None, help="the base build's engine binary")
    g.add_argument("--g0-cand", default=None, help="the candidate's binary (default: the config's exe)")
    g.add_argument("--g0-sections", default=",".join(DEFAULT_SECTIONS), help="comma-separated ELF sections")
    g.add_argument("--g0-cmp-json", default=None, help="judge mode: a recorded comparison file, run nothing")


def sections_of(a) -> tuple:
    return tuple(s.strip() for s in str(getattr(a, "g0_sections", "") or "").split(",") if s.strip())


def inputs(cfg: dict, host: str, *, engine: str, build_dir: Path, out: Path | None, a) -> dict:
    """The gate's inputs, or ValueError with the fix when one is missing (run_gate turns it into a REFUSE)."""
    judge = getattr(a, "g0_cmp_json", None)
    if judge:
        p = Path(judge)
        if not p.is_file():
            raise ValueError(f"--g0-cmp-json {judge} is not a file - record the comparison first, or drop the flag "
                             f"to measure (fix: run G0 once on the card host, keep its result JSON)")
        return {"mode": "judge", "cmp_json": p}
    base = getattr(a, "g0_base", None)
    if not base:
        raise ValueError("G0 needs --g0-base <the base build's engine binary> - the side it compares against "
                         "(fix: name the previous release's or the pre-move commit's binary)")
    cand = getattr(a, "g0_cand", None)
    if not cand:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "card_tests"))
        import cardrun as CR
        cand = CR.test_exe(cfg) or str(cfg.get("exe") or "")
        if not cand:
            raise ValueError("G0 cannot find the candidate binary (the config names no exe and SAGUARO_TEST_EXE "
                             "is unset); fix: pass --g0-cand <the candidate's binary>")
    return {"mode": "run", "base": Path(base), "cand": Path(cand), "sections": sections_of(a)}


def kernel_cmd() -> tuple:
    import os
    v = os.environ.get("SAGUARO_G0_KERNEL_CMD", "").strip()
    return tuple(v.split()) if v else KERNEL_CMD


def section_sha(runner, binary: Path, section: str, tmp: Path) -> str | None:
    """sha256 of one section's bytes, extracted with objcopy; None when the binary has no such section.
    objcopy exits 0 with a 0-byte file for an absent section (measured: binutils 2.44), so a 0-byte
    extraction is absent too - else a section missing on BOTH sides hashes equal (the empty file's sha)
    and the verdict claims byte-equal (int-14a H2 / p1-gate-fold MEDIUM-1)."""
    dest = tmp / f"{binary.name}.{section.strip('.').replace('/', '_')}.bin"
    p = runner(["objcopy", "-O", "binary", f"--only-section={section}", str(binary), str(dest)])
    if p.returncode != 0 or not dest.is_file() or dest.stat().st_size == 0:
        return None
    data = dest.read_bytes()
    if not data:
        return None
    return hashlib.sha256(data).hexdigest()


def kernels(runner, binary: Path) -> list | None:
    """The kernel list: the lister's output, whitespace-normalised, non-empty lines, sorted; None when the
    lister fails (p1-gate-fold MEDIUM-1: a lister failing on BOTH sides used to compare equal as
    "0 kernel entries equal" - an unmeasured side is not a matching one)."""
    p = runner(list(kernel_cmd()) + [str(binary)])
    if p.returncode != 0:
        return None
    return sorted(ln.strip() for ln in (p.stdout or "").splitlines() if ln.strip())


def measure(inp: dict, runner, tmp: Path) -> dict:
    """Run the eq-compare measurement on both binaries: the recorded comparison dict."""
    out = {}
    for side in ("base", "cand"):
        b = Path(inp[side])
        out[side] = {"path": str(b),
                     "sections": {s: section_sha(runner, b, s, tmp) for s in inp["sections"]},
                     "kernels": kernels(runner, b)}
    return out


def load_cmp(path: Path) -> dict:
    import json
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or "base" not in doc or "cand" not in doc:
        raise ValueError(f"{path}: a recorded comparison needs \"base\" and \"cand\" keys")
    return doc


def pass_rule(rec: dict) -> tuple:
    """The pure pass rule on a recorded comparison: every section equal on both sides (present on both), kernel
    lists equal.  -> (ok, detail); the detail names the first difference."""
    for side in ("base", "cand"):
        if side not in rec:
            return False, f"the recorded comparison has no {side!r} side"
    bs, cs = rec["base"].get("sections") or {}, rec["cand"].get("sections") or {}
    for s in sorted(set(bs) | set(cs)):
        b, c = bs.get(s), cs.get(s)
        if b is None or c is None:
            return False, (f"section {s} is missing on the "
                           f"{'base' if b is None else 'candidate'} side - a build without it is not "
                           f"build-identical to one with it")
        if b != c:
            return False, f"section {s} differs (base {b[:12]} vs candidate {c[:12]}) - the move changed code"
    bk, ck = rec["base"].get("kernels"), rec["cand"].get("kernels")
    if bk is None or ck is None:
        return False, (f"the kernel list is missing on the {'base' if bk is None else 'candidate'} side - "
                       f"the lister did not answer, so the kernel lists are not known equal")
    if sorted(bk) != sorted(ck):
        only_b = sorted(set(bk) - set(ck))
        only_c = sorted(set(ck) - set(bk))
        return False, (f"the kernel lists differ (base-only: {only_b[:3]}, candidate-only: {only_c[:3]}) - a "
                       f"kernel appeared, vanished or changed name")
    n = len(bs)
    return True, f"{n} section(s) byte-equal and {len(bk)} kernel entries equal"


def plan(inp: dict, cfg_path=None, python=None, out=None) -> list:
    """The commands a run would issue (the dry-run prints them; nothing runs in a dry-run)."""
    if inp["mode"] != "run":
        return [f"[judge mode: read {inp['cmp_json']}, run nothing]"]
    cmds = []
    for side in ("base", "cand"):
        for s in inp["sections"]:
            cmds.append(["objcopy", "-O", "binary", f"--only-section={s}", str(inp[side]), "<tmp>"])
        cmds.append(list(kernel_cmd()) + [str(inp[side])])
    return cmds


def run(inp: dict, *, runner, out: Path | None = None, cfg_path=None, python=None) -> tuple:
    """Measure (or judge) and apply the rule.  -> (ok, detail, measure): the caller folds detail into the verdict
    line and measure into the result JSON."""
    import tempfile
    if inp["mode"] == "judge":
        rec = load_cmp(inp["cmp_json"])
        return (*pass_rule(rec), rec)
    # the extracted-section temp folder stays inside the workspace (the repo's scratch/ when no --out was given)
    base_tmp = str(out) if out else str(Path(__file__).resolve().parents[2] / "scratch")
    tmp = Path(tempfile.mkdtemp(prefix="gate-g0-", dir=base_tmp))
    try:
        rec = measure(inp, runner, tmp)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    return (*pass_rule(rec), rec)