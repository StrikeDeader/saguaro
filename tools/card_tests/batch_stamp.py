#!/usr/bin/env python3
"""tools/card_tests/batch_stamp.py - a resumable card batch's OWN identity, and the rule that keeps a resume from
resuming somebody else's runs (PLAN-g1-no-stale-resume).

The 12-22 incident: tools/p3_exit.py's G1 check ran tools/card_tests/p40_repeatability.py against
/opt/llm/.cache/saguaro-p3-exit/g1/runs.jsonl, and that file still held arm A's 5 runs from 12-19 - beta.10, built
before the PSI fix 594668d2b.  The batch resumed around them, so only arms B-E ran fresh and beta.16 was judged
FAIL on numbers that were not its own.  A resume that cannot tell whose runs it is looking at is not a resume.

So every runs.jsonl line now carries the batch that wrote it - the tree it ran from, the config it ran with and
the engine build it measured - and a resume only reuses the lines of ITS OWN tree, config and build.  Anything
else (including a line with no stamp at all, written by a batch that did not know its identity) is MOVED ASIDE
under <out>/stale/<time>/ with its run folder, never reused.  The batch then says which it did:

    resumed 5 runs from this tree (tree 3f2a... config 9c1d... build 77ab...)
    fresh: all 5 recorded run(s) are from another tree, config or build and were moved aside to ...

The three figures, and where each comes from (one source each, never recomputed here):
  tree    the checkout's git-tree hash - tools/gate/run.py's tree_stamp, the same number the gate's result JSON
          carries.  Uncomputable (no git) is UNKNOWN, and unknown refuses: no recorded run can be vouched for.
  config  the config file's sha256, first 16 - tools/gate/run.py's config_hash, the gate result's own figure.
  build   the engine build's stamp record (<build>/<target>.stamp, tools/build_stamp.read_stamp), first 12 -
          the number the engine, /health and --update all carry.  No record is UNKNOWN, and unknown matches
          unknown (a batch with no stamp record still resumes on tree + config); a recorded build against an
          unknown one does not.

    python3 tools/card_tests/batch_stamp.py stamp --config CFG [--exe EXE]     # the batch's identity, as JSON
    python3 tools/card_tests/batch_stamp.py split --runs d/runs.jsonl --config CFG [--fresh] [--dry]

Pure reading and moving: no server, no card, no GPU.  `split` with --dry classifies and writes nothing (a
--dry-run prints what a resume WOULD do); without it the stale lines and their run folders are moved and
runs.jsonl is rewritten with the kept lines only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

STAMP_KEYS = ("tree", "config", "build")      # what a batch is: the checkout, the config, the engine build
STALE_DIR = "stale"                           # <out>/stale/<time>/ - what a resume moves aside, never deletes


def tree_stamp(root=None) -> str:
    """The checkout's git-tree hash (`git rev-parse HEAD^{tree}`) - tools/gate/run.py's tree_stamp, same command,
    same number the gate's result JSON records.  "" when it cannot be computed (no git here): UNKNOWN, and a
    batch that cannot name its tree vouches for no recorded run."""
    root = Path(root) if root is not None else ROOT
    try:
        p = subprocess.run(["git", "rev-parse", "HEAD^{tree}"], cwd=str(root),
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    return p.stdout.strip() if p.returncode == 0 else ""


def config_sha(cfg_path) -> str:
    """The config file's fingerprint - tools/gate/run.py's config_hash (sha256, first 16).  "" when unreadable."""
    if not cfg_path:
        return ""
    try:
        return hashlib.sha256(Path(cfg_path).read_bytes()).hexdigest()[:16]
    except OSError:
        return ""


def resolve_exe(cfg: dict) -> str:
    """The engine binary a batch with this config will run: SAGUARO_TEST_EXE's build when it names one
    (cardrun.test_exe's rule - a full path, or a build folder the config's exe basename is looked up in), else
    the config's own.  A tree without cardrun falls back to the config's: the stamp then names the install's
    engine, which is the one a resume would have to match anyway."""
    try:
        import cardrun
        got = cardrun.test_exe(cfg or {})
        if got:
            return str(got)
    except Exception:
        pass
    return str((cfg or {}).get("exe") or "")


def build_id(cfg: dict, exe: str | None = None) -> str:
    """The engine build's stamp record for `exe` (the config's, or the one named - a SAGUARO_TEST_EXE build),
    first 12 hex characters: the number <build>/<target>.stamp carries and the engine prints at its first load
    line (tools/build_stamp.stamp_record_for).  "" when there is no record or the program is not one this
    version stamps: UNKNOWN - which matches UNKNOWN, so a batch whose engine carries no stamp record still
    resumes on tree + config, while a recorded build never resumes onto an unknown one."""
    exe = str(exe or resolve_exe(cfg or {}))
    if not exe:
        return ""
    try:
        import build_stamp as BS
        rec = BS.stamp_record_for(exe)
    except Exception:
        rec = None
    return str((rec or {}).get("stamp") or "")[:12]


def batch_stamp(cfg_path, cfg: dict | None = None, *, exe: str | None = None, root=None) -> dict:
    """The batch's identity: {"tree": ..., "config": ..., "build": ...}.  A figure that cannot be read is "",
    and why_stale reads "" as unknown - never as a match."""
    return {"tree": tree_stamp(root), "config": config_sha(cfg_path), "build": build_id(cfg or {}, exe)}


def stamp_of(line) -> dict:
    """The identity a runs.jsonl line recorded ({} when it recorded none - a batch that did not know itself)."""
    s = (line or {}).get("stamp") if isinstance(line, dict) else None
    return s if isinstance(s, dict) else {}


def same_stamp(a: dict, b: dict) -> bool:
    """Two identities are the same when all three figures agree ("" against "" counts: unknown is unknown)."""
    return all(str((a or {}).get(k) or "") == str((b or {}).get(k) or "") for k in STAMP_KEYS)


def why_stale(line, stamp: dict, *, fresh: bool = False) -> str:
    """Why this runs.jsonl line is NOT this batch's ("" = it is).  A line with no stamp, a line of another
    tree/config/build, and - under --fresh - every line, are all set aside."""
    if fresh:
        return "the batch was asked to start fresh (--fresh): no recorded run is reused"
    got = stamp_of(line)
    if not got:
        return ("the line recorded no identity - it was written by a batch that did not stamp its runs "
                "(this batch is %s)" % stamp_text(stamp))
    cur = stamp or {}
    if not cur.get("tree"):
        return ("this run's tree stamp cannot be computed (a git checkout is needed), so no recorded run can be "
                "vouched for as this tree's")
    diffs = ["%s: the line recorded %s, this batch is %s"
             % (k, got.get(k) or "(none)", cur.get(k) or "(unknown)")
             for k in STAMP_KEYS if str(got.get(k) or "") != str(cur.get(k) or "")]
    return "; ".join(diffs)


def stamp_text(stamp: dict) -> str:
    """The identity as words for the report: "tree 3f2a9c1d2e3f config 9c1d... build 77ab..." ("-" = unknown)."""
    s = stamp or {}
    return " ".join("%s %s" % (k, (str(s.get(k))[:12] if s.get(k) else "-")) for k in STAMP_KEYS)


def _aside_dir(out: Path, tag: str = "") -> Path:
    d = out / STALE_DIR / (time.strftime("%Y%m%d-%H%M%S") + (("-" + tag) if tag else ""))
    n = 1
    while d.exists():
        d = d.with_name(d.name + "-%d" % n)
        n += 1
    return d


def split_runs(path, stamp: dict, *, fresh: bool = False, apply: bool = True, run_dir=None) -> dict:
    """Split a batch's runs.jsonl into the lines of THIS tree/config/build and everything else.

    `run_dir(line)` names a stale line's run folder (p40_repeatability's <out>/arm<A>-run<N>); it is moved into
    the aside folder with the line, so a resume never reuses a folder either.  apply=False classifies and writes
    nothing (--dry-run).  -> the summary dict: total, kept, moved, aside, dirs, reasons."""
    path = Path(path)
    info = {"runs": str(path), "total": 0, "kept": 0, "moved": 0, "aside": None, "dirs": [], "reasons": []}
    if not path.is_file():
        return info
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except ValueError:
            obj = None
        entries.append((s, obj if isinstance(obj, dict) else None))
    info["total"] = len(entries)
    keep, stale = [], []
    for s, obj in entries:
        why = why_stale(obj, stamp, fresh=fresh) if obj is not None else "the line is not JSON - a half-written run"
        (stale if why else keep).append((s, obj, why))
    info["kept"], info["moved"] = len(keep), len(stale)
    info["reasons"] = sorted({w for _s, _o, w in stale})[:4]
    if not stale or not apply:
        return info
    out = path.parent
    aside = _aside_dir(out)
    aside.mkdir(parents=True, exist_ok=True)
    (aside / "runs.jsonl").write_text("".join(s + "\n" for s, _o, _w in stale), encoding="utf-8")
    info["aside"] = str(aside)
    for _s, obj, _w in stale:
        if run_dir is None or obj is None:
            continue
        try:
            d = Path(run_dir(obj))
        except Exception:
            continue
        if not d.is_dir():
            continue
        dest = aside / d.name
        n = 1
        while dest.exists():
            dest = aside / ("%s-%d" % (d.name, n))
            n += 1
        try:
            shutil.move(str(d), str(dest))
            info["dirs"].append(str(dest))
        except OSError:
            pass
    path.write_text("".join(s + "\n" for s, _o, _w in keep), encoding="utf-8")
    return info


def resume_note(info: dict, stamp: dict | None = None) -> str:
    """The line the report prints: "resumed N runs from this tree (...)" or "fresh: ..." - what the batch did
    with what it found, in one sentence.  A --dry-run classified but moved nothing, and says so."""
    who = stamp_text(stamp) if stamp else ""
    total, kept, moved = info.get("total", 0), info.get("kept", 0), info.get("moved", 0)
    aside = info.get("aside")
    where = ("moved aside to %s" % aside) if aside else "would be moved aside (a dry run moves nothing)"
    if not total:
        return "fresh: the batch's runs.jsonl holds no runs yet (%s)" % who
    if kept and not moved:
        return "resumed %d run(s) from this tree (%s)" % (kept, who)
    if kept and moved:
        return ("resumed %d run(s) from this tree; %d from another tree, config or build %s (%s)"
                % (kept, moved, where, who))
    return ("fresh: all %d recorded run(s) are from another tree, config or build and %s (%s)"
            % (moved, where, who))


# ------------------------------------------------------------------------------------------------ the CLI
def _stamp_cmd(a) -> int:
    cfg = {}
    if a.config:
        try:
            cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            print(json.dumps({"error": "cannot read the config %s: %s" % (a.config, e)}))
            return 2
    print(json.dumps(batch_stamp(a.config, cfg, exe=a.exe, root=a.root), indent=1))
    return 0


def _run_dir_factory(runs: Path, fmt: str):
    """run_dir(line) for the CLI's --run-dir template ("arm{arm}-run{run}", a folder under the runs.jsonl's):
    a line's own fields fill it, a field the line has not is empty, and a folder that is not there is skipped."""
    if not fmt:
        return None

    def run_dir(line):
        try:
            name = fmt.format_map(_Default(dict(line or {})))
        except (KeyError, IndexError, ValueError):
            return None
        return runs.parent / name if name else None
    return run_dir


class _Default(dict):
    def __missing__(self, key):
        return ""


def _split_cmd(a) -> int:
    cfg = {}
    if a.config:
        try:
            cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cfg = {}
    stamp = batch_stamp(a.config, cfg, exe=a.exe, root=a.root)
    info = split_runs(a.runs, stamp, fresh=a.fresh, apply=not a.dry,
                      run_dir=_run_dir_factory(Path(a.runs), a.run_dir))
    info["stamp"] = stamp
    info["note"] = resume_note(info, stamp)
    print(json.dumps(info, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("stamp", help="the batch's identity, as JSON")
    st.add_argument("--config", default=None, help="the run config JSON (only read)")
    st.add_argument("--exe", default=None, help="the engine binary the batch will run (default: the config's)")
    st.add_argument("--root", default=None, help="the tree the batch runs from (default: this checkout)")
    st.set_defaults(func=_stamp_cmd)
    sp = sub.add_parser("split", help="split a runs.jsonl into this batch's lines and everything else")
    sp.add_argument("--runs", required=True, help="the batch's runs.jsonl")
    sp.add_argument("--config", default=None, help="the run config JSON (only read)")
    sp.add_argument("--exe", default=None, help="the engine binary the batch will run (default: the config's)")
    sp.add_argument("--root", default=None, help="the tree the batch runs from (default: this checkout)")
    sp.add_argument("--fresh", action="store_true", help="move every recorded run aside, reuse none")
    sp.add_argument("--run-dir", default="", metavar="FMT",
                    help="a stale line's run folder under the runs.jsonl's, as a template of the line's own "
                         "fields (\"arm{arm}-run{run}\"): it is moved into the aside folder with the line "
                         "(default: no folder - the caller that knows the batch's layout passes one)")
    sp.add_argument("--dry", action="store_true", help="classify and print, move nothing")
    sp.set_defaults(func=_split_cmd)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())