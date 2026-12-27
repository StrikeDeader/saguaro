#!/usr/bin/env python3
"""tools/qfn/speed.py - one honest speed sweep of the QFN engine (saguaro-qfn) from a server config: load time, then for each
context depth one fresh prompt (real text from kl-set.json, a distinct first token so no cached prefix is reused) read and
answered greedily - prompt read tok/s, time to the first token, decode tok/s, the decode's expert lookups by tier (GPU
cache hits / RAM / the model files) and the bytes the engine read from the drive per answered token (/proc/<pid>/io),
and the memory split (VRAM in use, the engine's RSS, its RAM-tier and GPU-cache lines from the log).

    tools/qfn/speed.py --config CFG.json --set tools/qfn/kl-set.json --out sweep.json [--depths 1024,8192,32768]
                       [--decode 256] [--repeat 2]
                       [--record F --record-setting KEY --record-value VAL --record-card CLASS ...]
                       (append this sweep's row to data/setting-measurements.json - item 2 of
                        PLAN-settings-quality-page-2; the tok/s figures are the sweep's own medians)
"""
import argparse, json, os, pathlib, re, subprocess, sys, threading, queue, time

IM_START = 248045
ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import settings_schema  # noqa: E402  tools/settings_schema.py: the settings schema - qfn_settings_args, the one
#  --settings-file builder the server and every engine-starting tool share (GitHub #33: a key in a config's
#  "settings" block never reaches the engine unless the run carries the config's path)
import setting_measurements as SM  # noqa: E402  tools/setting_measurements.py: the measurements table's
#  schema and its one writer (--record appends this sweep's row through it)


def engine_cmd(cfg, config_path, extra):
    """The sweep's engine start: the config's own args, then the config's "settings" block as --settings-file
    (the config's absolute path, never the values - the one builder tools/settings_schema.py's
    qfn_settings_args, as the server's start uses), then the run's extra --arg entries.  A bad "settings"
    block raises settings_schema.SettingsError before anything spawns (GitHub #33: without the flag a key
    in the block is OFF in this sweep too)."""
    args = []
    i = 0
    while i < len(cfg["args"]):   # --batch is pinned to 1: --serve without it is refused, and a config's
        if cfg["args"][i] == "--batch":   # own --batch would otherwise sit next to ours
            i += 2
            continue
        if str(cfg["args"][i]).startswith("--batch="):   # (the --batch=N form carries its value in the flag)
            i += 1
            continue
        args.append(cfg["args"][i])
        i += 1
    return [cfg["exe"], "--serve", *args, "--batch", "1",
            *settings_schema.qfn_settings_args(cfg, config_path), *extra]


def vram_used_mib(cfg):
    try:
        if cfg.get("backend") == "hip":
            out = subprocess.run(["rocm-smi", "--showmeminfo", "vram", "--json"], capture_output=True, text=True).stdout
            d = json.loads(out)
            g = d.get(f"card{(cfg.get('gpu') or [0])[0]}") or next(iter(d.values()))
            return int(g["VRAM Total Used Memory (B)"]) / 2**20
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.split()
        return sum(float(x) for i, x in enumerate(out) if i in (cfg.get("gpu") or [0]))
    except Exception:
        return float("nan")


def proc_field(pid, path, key):
    try:
        for l in open(f"/proc/{pid}/{path}"):
            if l.startswith(key):
                return int(l.split()[1])
    except OSError:
        pass
    return 0


def median(xs):
    s = sorted(xs)
    if not s:
        return None
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def record_measurement(a, res):
    """--record: append this sweep's row to data/setting-measurements.json (PLAN-settings-quality-page-2
    item 2) through the ONE writer, tools/setting_measurements.py's append_row.  The figures are the
    sweep's own medians over its runs - the prompt read and the decode, tok/s - never typed in.  A sweep
    measures one box's absolute speed, not a change against another build, so the row's `speed` says so
    and the plan's "speed change %" stays "not measured" until a baseline run names one."""
    why = SM.record_ready(a)
    if why:
        raise SystemExit(why)
    runs = [r for r in res.get("runs") or [] if r.get("decode_tok_s") or r.get("prompt_tok_s")]
    if not runs:
        raise SystemExit(f"--record: {a.out} holds no run with a tok/s figure - nothing was measured")
    dec = median([r["decode_tok_s"] for r in runs if r.get("decode_tok_s")])
    prd = median([r["prompt_tok_s"] for r in runs if r.get("prompt_tok_s")])
    parts = []
    if prd is not None:
        parts.append(f"prompt read {prd:.1f} tok/s")
    if dec is not None:
        parts.append(f"decode {dec:.2f} tok/s")
    depths = sorted({r["depth"] for r in runs if "depth" in r})
    note = (f"the median of {len(runs)} runs" + (f" at depths {', '.join(str(d) for d in depths)}" if depths else "")
            + f" of {a.config}" + (f"; {a.record_note}" if a.record_note else ""))
    row = SM.new_row(a.record_setting, a.record_value, origin="run", date=SM.today(),
                     commit=SM.tree_commit(), speed="; ".join(parts) or SM.NOT_MEASURED,
                     source=f"run: tools/qfn/speed.py --out {a.out}", note=note,
                     **{k: v for k, v in SM.record_options(a).items() if k != "note"})
    written = SM.append_row(row, a.record)
    print(f"recorded: {a.record} - {written['setting']}={written['value']} on {written['card_class']}, "
          f"{written['speed']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--depths", default="1024,4096,8192,16384,32768")
    ap.add_argument("--decode", type=int, default=256)
    ap.add_argument("--repeat", type=int, default=1, help="answers per depth (fresh prompts each)")
    ap.add_argument("--arg", action="append", default=[], help="extra engine argument (repeatable)")
    SM.add_record_args(ap)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    st = json.load(open(a.set))
    text = [t for p in st["prompts"] for t in p["ids"]]
    env = dict(os.environ)
    if cfg.get("gpu"):
        key = "HIP_VISIBLE_DEVICES" if cfg.get("backend") == "hip" else "CUDA_VISIBLE_DEVICES"
        env[key] = ",".join(map(str, cfg["gpu"]))
        if key == "CUDA_VISIBLE_DEVICES":
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env.update({k: str(v) for k, v in (cfg.get("env") or {}).items()})
    try:
        cmd = engine_cmd(cfg, a.config, a.arg)
    except settings_schema.SettingsError as e:   # a bad "settings" block stops the sweep before the engine spawns
        raise SystemExit(f"{a.config}: config_invalid: " + "; ".join(str(p) for p in e.problems)) from e
    out = pathlib.Path(a.out)
    log = open(out.with_suffix(".engine.log"), "w")
    vram0 = vram_used_mib(cfg)
    t0 = time.time()
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, env=env,
                         cwd=cfg.get("cwd"), bufsize=1)
    q = queue.Queue()
    threading.Thread(target=lambda: [q.put((time.time(), l)) for l in p.stdout] + [q.put((time.time(), None))],
                     daemon=True).start()

    def line(timeout=3600):
        try:
            return q.get(timeout=timeout)
        except queue.Empty:
            return time.time(), None

    while True:
        t, l = line()
        if l is None:
            raise SystemExit(f"the engine stopped before READY; see {log.name}")
        if l.startswith("READY"):
            break
    res = {"config": a.config, "cmd": cmd, "load_s": round(time.time() - t0, 1), "vram_before_mib": vram0,
           "runs": []}
    time.sleep(2)
    res["vram_loaded_mib"] = vram_used_mib(cfg)
    res["rss_loaded_mib"] = proc_field(p.pid, "status", "VmRSS:") / 1024
    res["locked_mib"] = proc_field(p.pid, "status", "VmLck:") / 1024
    print(f"READY after {res['load_s']} s; VRAM {res['vram_loaded_mib']:.0f} MiB (before {vram0:.0f}), RSS "
          f"{res['rss_loaded_mib']:.0f} MiB, locked {res['locked_mib']:.0f} MiB", flush=True)

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from serve.qfn_engine import parse_bra_line, parse_bdone_line   # the driver's own line parsers, shared

    def ask(ids, n):
        # BGEN, not GEN: with --batch 1 the engine answers in batch slots - BPLACE / BQ, BRA carrying the
        # prompt read, BT per token, BDONE carrying the decode - and GEN > 1 is refused (the solo loop is gone).
        rb0 = proc_field(p.pid, "io", "read_bytes:")
        ts = time.time()
        p.stdin.write(f"BGEN {n} " + ",".join(map(str, ids)) + "\n")
        p.stdin.flush()
        first, toks, bra, bdone, done, te, malformed_bdone = None, 0, None, None, None, None, None
        while True:
            t, l = line()
            if l is None:
                raise SystemExit(f"the engine stopped; see {log.name}")
            if l.startswith("BT "):
                toks += 1
                first = first or t
            elif l.startswith("BRA "):
                parsed = parse_bra_line(l)
                if parsed is not None and parsed["start"]:
                    bra = parsed
                elif parsed is not None:   # BRA <slot> 0 <reason>: refused - no decode is coming
                    done, te = l.strip(), t
                    break
            elif l.startswith("BDONE "):
                bdone = parse_bdone_line(l)
                if bdone is None:   # a malformed BDONE still ends the ask, but say so in the run record
                    malformed_bdone = l.strip()
                done, te = l.strip(), t
                break
            elif l.startswith(("ERR", "BRE ")):
                done, te = l.strip(), t
                break
            # BPLACE / BQ / BRP / RHB / INFO / STAT and the rest are placement and progress, not the answer
        rb1 = proc_field(p.pid, "io", "read_bytes:")
        generated = bdone["generated"] if bdone and bdone["generated"] is not None else toks
        r = {"prompt": len(ids), "generated": generated, "ttft_s": round((first or te) - ts, 2),
             "wall_s": round(te - ts, 2), "done": done, "disk_read_mb": round((rb1 - rb0) / 1e6, 1)}
        if malformed_bdone is not None:
            r["bdone_malformed"] = malformed_bdone
        if bra is not None:   # the prompt read: fresh tokens over read_ms (wait_ms is queueing, not reading)
            r.update(prompt_ms=bra["read_ms"], read_ms=bra["read_ms"], wait_ms=bra["wait_ms"],
                     prompt_tokens=bra["prompt"], reused=bra["reused"])
            if bra["read_ms"] > 0:
                r["prompt_tok_s"] = round((bra["prompt"] - bra["reused"]) / (bra["read_ms"] / 1e3), 1)
        if bdone is not None:   # BDONE's ms is the decode from seating, after the read; no tier/file fields
            r.update(decode_ms=bdone["decode_ms"], finish=bdone["finish"])
            if "hits" in bdone:
                r.update(hits=bdone["hits"], lookups=bdone["lookups"])
            if "drafts_accepted" in bdone:
                r["drafts"] = (bdone["drafts_accepted"], bdone["drafts_offered"])
            if bdone["decode_ms"] > 0 and generated:
                r["decode_tok_s"] = round(generated / (bdone["decode_ms"] / 1e3), 2)
        return r

    ask([IM_START] + text[:64], 16)   # warm-up (the first launches, the routers' first reads)
    k = 0
    for d in [int(x) for x in a.depths.split(",")]:
        for _ in range(a.repeat):
            k += 1
            off = (k * 7919) % max(1, len(text) - d)
            ids = [IM_START, 1000 + k] + (text[off:] + text)[:d - 2]
            r = ask(ids, a.decode)
            r["depth"] = d
            res["runs"].append(r)
            dpt = r["file_mb"] / max(1, r["generated"]) if "file_mb" in r else float("nan")
            print(f"depth {d:6d}: prompt {r.get('prompt_tok_s')} tok/s (TTFT {r['ttft_s']} s), decode "
                  f"{r.get('decode_tok_s')} tok/s, lookups {r.get('lookups')}: GPU hits {r.get('hits')}, "
                  f"files {r.get('file_mb')} MB ({dpt:.1f} MB/token), "
                  f"drive reads {r['disk_read_mb']} MB, drafts {r.get('drafts')}", flush=True)
            out.write_text(json.dumps(res, indent=1))
    res["vram_end_mib"] = vram_used_mib(cfg)
    res["rss_end_mib"] = proc_field(p.pid, "status", "VmRSS:") / 1024
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    try:
        p.wait(timeout=300)
    except subprocess.TimeoutExpired:
        p.kill()
    log.close()
    res["engine_lines"] = [l.rstrip() for l in open(out.with_suffix(".engine.log"), errors="replace")
                           if re.search(r"expert cache|resident RAM|file tier|RAM budget|VRAM|prompt chunk|GiB", l)][:40]
    out.write_text(json.dumps(res, indent=1))
    if a.record:
        record_measurement(a, res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
