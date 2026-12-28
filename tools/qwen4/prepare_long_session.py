#!/usr/bin/env python3
"""tools/qwen4/prepare_long_session.py - the GM step's per-release saved conversation (the plan
p0-gm-per-engine item 2; SPEC VER-4: "the 1M conversation is restored from a saved file prepared once per
release per host, so each phase pays the 1M read once"): grown ONCE, on the host, for the host's production
config - and then restored by every gate run instead of being grown again.

    prepare_long_session.py --config CONFIG.json [--out DIR] [--root CHECKOUT] [--python PY] [--port 8091]
                            [--target TOKENS] [--timeout 3600] [--turn-tokens 8192] [--grow-tokens 48]
                            [--needle-tokens 256] [--seed 11] [--load-timeout 900] [--save-timeout 600]
                            [--work DIR] [--dry-run]

CONFIG.json is a setup-written production config - Qwen4/QFN, DS4 or GLM (the plan p0-gm-per-engine item 1:
the GM gate holds for every production engine, D-036) - the same lifecycle long_ctx_check.py runs (the
install's own server.py on a spare port, the config copied with only its port, log and the engine's saved-
conversation folder moved - served_smoke's rule, never the install's production state).  The conversation:
one grown in agent-style turns to --target tokens (the config's --max-context by default - the plan's 1M),
the reference-number needle planted in the first turn and checked in the last (long_ctx_check's own growth and
verdicts), its turn save waited for in the engine's saved-conversation folder, and the artifact written:

    DIR/session.json   the manifest: format, version, family, config, exe, target, needle, the conversation's
                       history (every turn, exactly as answered), its token count, the seed, the save's line
    DIR/sessions/      the engine's saved-conversation files (QFN's --session-dir, DS4's
                       SAGUARO_DS4_SLOT_DIR, GLM's SAGUARO_GLM_SLOT_DIR - the setup's own keys)

The gate's long-ctx step picks the artifact up by convention - <install>/longctx-session-<engine>/ (the
default --out) - and hands it to long_ctx_check.py --prepared-session: the conversation is seeded into the
run's session folder, restored from the saved file on its needle turn (the ctx-file item), and the 1M read is
paid once per gate run, there.  An artifact grown to another context, for another engine, or by another tree
is refused at that point, with the reason (long_ctx_check.load_prepared) - never silently grown past.

A target the box cannot hold fails HERE, at the first refusal or truncation (the step's verdicts), which is
the point: the artifact only ever exists for a box that holds its configured context.

stdlib only; the GPU is the server's (this is a release-preparation run on the host, once per release - the
gate itself only reads the artifact).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
import time
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"))
import long_ctx_check as LCC   # noqa: E402  (the growth, the verdicts, the server and the config copy - one way)
import maya_quants as MQ        # noqa: E402  (the config's engine family)
import release_gate as RG       # noqa: E402  (the engine's name in the output)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # (gate_work beside this file)
import gate_work as GW  # noqa: E402  (tools/qwen4/gate_work.py: the work folder on disk, removed when the run ends)

MANIFEST_FORMAT = "saguaro-longctx-session"
MANIFEST_VERSION = 1


def build_manifest(cfg: dict, family: str, config_name: str, target: int, hist: list, expected, seed: int,
                   saved) -> dict:
    """The artifact's session.json content (the plan p0-gm-per-engine item 2: the conversation's history and
    its needle travel with the engine's saved-conversation files)."""
    return {"format": MANIFEST_FORMAT, "version": MANIFEST_VERSION, "family": family,
            "engine": RG.longctx_engine_label(family), "config": config_name, "exe": cfg.get("exe"),
            "target": target, "needle": LCC.NEEDLE, "hist": hist, "expected_tokens": expected, "seed": seed,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "save": saved}


def write_artifact(out: pathlib.Path, manifest: dict, sessions_from: pathlib.Path) -> int:
    """The artifact folder: session.json + sessions/ (the engine's saved-conversation files, copied from the
    run's work folder - an existing sessions/ is replaced, so a re-prepare never leaves a stale file).  The
    number of session files written."""
    out.mkdir(parents=True, exist_ok=True)
    old = out / "sessions"
    if old.is_dir():
        shutil.rmtree(old)
    old.mkdir(parents=True, exist_ok=True)
    n = 0
    if sessions_from.is_dir():
        for p in sorted(sessions_from.iterdir()):
            if p.is_file():
                shutil.copy2(p, old / p.name)
                n += 1
    (out / "session.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[2])
    ap.add_argument("--config", type=pathlib.Path, required=True, help="a setup-written production config "
                                                                        "(Qwen4/QFN, DS4 or GLM): its "
                                                                        "--max-context is the target unless "
                                                                        "--target says otherwise")
    ap.add_argument("--out", type=pathlib.Path, default=None,
                    help="the artifact folder (default: <root>/longctx-session-<engine> - the gate's "
                         "long-ctx step's convention)")
    ap.add_argument("--python", default=sys.executable, help="the server's Python (the setup's venv)")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--target", type=int, default=None,
                    help="the conversation's target in tokens (default: the config's --max-context - the plan's "
                         "1M on the hosts that configure it)")
    ap.add_argument("--turn-tokens", type=int, default=8192, help="each growth turn's filler message, ~tokens")
    ap.add_argument("--grow-tokens", type=int, default=48, help="each growth turn's answer cap")
    ap.add_argument("--needle-tokens", type=int, default=256, help="the needle turn's answer cap")
    ap.add_argument("--timeout", type=float, default=3600.0,
                    help="one request's timeout (s: a 1M prompt's prefill is tens of minutes on the slow hosts)")
    ap.add_argument("--load-timeout", type=float, default=900.0)
    ap.add_argument("--save-timeout", type=float, default=600.0,
                    help="seconds the conversation's turn save may take to reach the engine's saved-conversation "
                         "folder (the serve path's write-behind; DS4/GLM write a conversation aside when another "
                         "takes the model or at exit - the first per-engine run measures it)")
    ap.add_argument("--seed", type=int, default=11, help="the filler's seed: same seed, same traffic")
    ap.add_argument("--work", type=pathlib.Path, default=None)
    ap.add_argument("--keep-work", action="store_true",
                    help="keep the run's work folder for debugging (its path prints); default: the folder is "
                         "removed when the run ends, the saved conversations and logs with it")
    ap.add_argument("--dry-run", action="store_true", help="print the plan only; no HTTP, no server")
    a = ap.parse_args()
    GW.set_keep(a.keep_work)
    root = a.root.resolve()
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    family = MQ.family_of(cfg)
    label = RG.longctx_engine_label(family)
    target = a.target if a.target is not None else LCC.configured_context({"args": [], **cfg})
    out = (a.out or root / f"longctx-session-{family}").resolve()
    work = (a.work or GW.default_work(root, "longctx-prepare-")).resolve()
    GW.register(work)
    work.mkdir(parents=True, exist_ok=True)
    cfg, note = LCC.copied_config(cfg, family, work, a.port)
    if note:
        print(note)
    print(f"engine: {family} ({label}): config {a.config}")
    print(f"target: {target} tokens" + ("" if a.target is not None else " (the config's --max-context)"))
    print(f"artifact: {out}   work: {work}")
    if a.dry_run:
        print("the plan (dry run - nothing sent):")
        print(f"  grow     one conversation in agent-style turns of ~{a.turn_tokens}-token tool results to "
              f"{target} tokens; the needle {LCC.NEEDLE!r} planted in the first turn, checked in the last")
        print(f"  save     its turn save waited for in the engine's saved-conversation folder "
              f"(<= {a.save_timeout:.0f} s)")
        print(f"  write    {out / 'session.json'} (the manifest) + {out / 'sessions'} (the saved-conversation "
              f"files) - the gate's long-ctx step reads them with --prepared-session")
        return 0
    if target is None:
        print("FAIL config: the config carries no --max-context and no --target was given: the saved "
              "conversation has no target to grow to")
        return 1
    if target <= 0:
        print(f"FAIL target: {target} is not a context")
        return 1
    if family == "qfn" and "--session-dir" not in (cfg.get("args") or [])[:-1]:
        print("FAIL config: the config has no --session-dir - the conversation cannot be saved, and the "
              "artifact needs its saved-conversation files (the host's production config must carry it)")
        return 1
    cfg_path = work / "longctx-prepare.json"
    cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    server = [a.python, str(root / "serve" / "server.py"), "--config", str(cfg_path), "--port", str(a.port),
              "--host", "127.0.0.1"]
    logs = LCC.Logs(work)
    out_f = open(work / "server.out", "ab")
    srv = LCC.ServerProc(root, server, a.port, a.load_timeout, out_f)
    shim = types.SimpleNamespace(grow_tokens=a.grow_tokens, needle_tokens=a.needle_tokens,
                                 turn_tokens=a.turn_tokens, timeout=a.timeout, seed=a.seed)
    results: list = []
    try:
        srv.start()
        model = None
        t0 = time.time()
        while model is None and time.time() - t0 < 60:
            model = LCC.model_id(a.port)
            if model is None:
                time.sleep(2)
        model = model or "qwen4"
        g = LCC.guaranteed_context(logs.text())
        if g and g != target:
            print(f"NOTE the engine printed a guaranteed context of {g} (the target is {target}): the "
                  f"conversation grows to the target; the gate compares the artifact against the config's "
                  f"--max-context")
        print(f"growing one conversation to {target} tokens (agent-style turns of ~{a.turn_tokens} tokens)...",
              flush=True)
        t1 = time.time()
        ok, hist, why, expected, mark = LCC.grow_and_check(a.port, model, 0, target, shim, logs)
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'} grow: {why} ({time.time() - t1:.0f} s)", flush=True)
        saved = None
        if ok:
            print(f"waiting for the conversation's save to reach the saved-conversation folder "
                  f"(<= {a.save_timeout:.0f} s)...", flush=True)
            saved = LCC.wait_saved(logs, mark, expected, a.save_timeout)
            results.append(saved is not None)
            print(f"{'PASS' if saved is not None else 'FAIL'} save: "
                  + (f"the save landed: {saved[:160]}" if saved is not None else
                     f"the conversation's save had not reached the folder in {a.save_timeout:.0f} s - the "
                     f"artifact would carry nothing to restore (the engine writes a conversation aside when "
                     f"another takes the model or at exit; raise --save-timeout, or check the engine's save "
                     f"path - the first per-engine run measures it)"), flush=True)
            if saved is not None:
                n = write_artifact(out, build_manifest(cfg, family, a.config.name, target, hist, expected,
                                                       a.seed, saved), work / "sessions")
                results.append(n > 0)
                if n > 0:
                    print(f"PASS write: {out} - session.json + {n} session file(s); the gate's long-ctx step "
                          f"reads them with --prepared-session {out}", flush=True)
                else:
                    print("FAIL write: the engine's saved-conversation folder is empty - nothing to restore "
                          "(the save's line matched, but no file is in the folder)", flush=True)
    except Exception as e:   # noqa: BLE001 - the run's own failure is the verdict
        results.append(False)
        print(f"FAIL run: {type(e).__name__}: {e}")
    finally:
        srv.stop()
        out_f.close()
    ok = bool(results) and all(results)
    print(f"prepare-long-session [{family}]: {'PASS' if ok else 'FAIL'} "
          f"({sum(1 for r in results if r)}/{len(results)}; work in {work})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(GW.run_main(main))   # (the run's work folder removed on every exit path; --keep-work keeps it)