#!/usr/bin/env python3
# tools/qfn/bf16_ref.py - the BF16 model's own next-token distributions on the frozen KL prompt set, produced
# once on the CPU and stored as a tools/qfn/kl.py reference directory, so any engine run is scored against the
# BF16 model and not against the previous kernel (Ken 12-15; the idea is scoria's - its ref/ref_kld.py runs a
# BF16 forward on the CPU and KLDs each candidate's logits against it over fixed text; MIT, (c) 2026 WeiZheng
# Huang, ./ref/scoria-LICENSE).  tools/qfn/kl.py compares two engine runs; this produces the run it compares
# against: one BF16 forward per prompt, the set's scored tail, stored in the engine's own logpos format.
#
# The weights: Qwen/Qwen4-35B-A3B's BF16 safetensors (Qwen, Apache 2.0, ~70 GB,
# https://huggingface.co/Qwen/Qwen4-35B-A3B).  This tool never downloads them - --model names a directory
# that already holds them (config.json plus the safetensors shards, local_files_only); without the files it
# stops and says so.  Runs where they live and the RAM allows: mangonel (251 GiB), CPU only, no GPU needed.
#
# usage: bf16_ref.py --model DIR --out DIR [--set tools/qfn/kl-set-qwen4.json] [--only a,b] [--cap N]
#                    [--dtype bf16|fp32] [--threads N] [--dry-run]
#   --dry-run  prints the plan (prompts, positions, the model check) and touches nothing else
#   --only     a comma list of prompt names (a timing probe of some prompts)
#   --cap      score only the last N tail positions per prompt (a timing probe; meta.json says so, and
#              kl.py compare intersects the positions both sides have, so a capped reference still compares)
#   --dtype    bf16 (default: the reference IS the BF16 model, what a bf16 engine computes) or fp32
#
# output: a kl.py run directory - logpos.tsv (the engine's window_logprobs format, verify.cpp: the position,
# its target, the target's log-probability, the top token and its log-probability, whether they agree, the
# <|im_end|> log-probability, the target's without that mass, then topk `id:logprob` columns), first.<k>
# (the raw float32 full-vocabulary logits after the whole prompt, position n-1 - SAGUARO_DUMP_FIRST_LOGITS'
# meaning), and meta.json carrying "bf16_reference": true - written first (marked "partial": true) and
# re-written after every prompt, finalized at the end, so a crash mid-run leaves a directory whose meta.json
# describes exactly what its logpos.tsv and first.<k> hold.  Score any engine run against it with
#   kl.py compare <this dir> <engine run dir> ...
# which prints mean KL, top-1 agreement, PPL and the first-token KL per run and ranks the runs by closeness
# to BF16 - the question it answers: is kernel A closer to BF16 than kernel B.
#
# The forward: transformers' Qwen4 modeling (the qwen4_moe modules scoria's harness runs) over the frozen
# ids of tools/qfn/kl-set-qwen4.json - one prompt at a time, batch 1, the whole prompt read (the head through
# whatever path, the tail scored here in one teacher-forced pass: positions turn_at..n-2, target ids[p+1],
# the engine's own split).  Positions are the token indices of the prompt, so a run's rows line up by key.
import argparse, json, math, os, pathlib, time


def load_set(path, only=None):
    st = json.loads(pathlib.Path(path).read_text())
    prompts = st["prompts"]
    if only:
        want = set(only.split(","))
        missing = want - {pr["name"] for pr in prompts}
        if missing:
            raise SystemExit(f"{path}: no prompt named {', '.join(sorted(missing))}")
        prompts = [pr for pr in prompts if pr["name"] in want]
    return st, prompts


def model_check(model):
    """The BF16 checkpoint's files: config.json plus the safetensors (an index or bare shards).  None of this
    is downloaded - the directory must already hold them."""
    d = pathlib.Path(model)
    cfg, idx = d / "config.json", d / "model.safetensors.index.json"
    shards = sorted(p for p in d.glob("*.safetensors") if not p.name.endswith(".safetensors.index.json"))
    if not cfg.exists():
        return False, f"{d}: no config.json"
    if not idx.exists() and not shards:
        return False, f"{d}: no safetensors (no model.safetensors.index.json, no *.safetensors)"
    return True, f"{d}: config.json + {len(shards) or 'index'} safetensors file(s)"


SOURCE_NOTE = ("the BF16 weights are Qwen/Qwen4-35B-A3B's safetensors (Qwen, Apache 2.0, ~70 GB, "
               "https://huggingface.co/Qwen/Qwen4-35B-A3B); this tool does not download them - put the "
               "checkpoint in a directory and pass --model DIR")


def logpos_row(pos, tgt, row, extra_id, topk):
    """One logpos.tsv line in the engine's format (verify.cpp's window_logprobs), from the position's raw
    logits: pos, target, the target's log-probability, the top token and its log-probability, whether they
    agree, the extra token's (SAGUARO_LOGPOS_EXTRA, <|im_end|>) log-probability, the target's log-probability
    with the extra's mass taken out, then topk `id:logprob` columns (the K most likely, log-probabilities).
    row: the logits, any float array."""
    import numpy as np
    x = np.asarray(row, dtype=np.float64)
    m = float(x.max())
    e = np.exp(x - m)
    lse = m + math.log(float(e.sum()))
    logp = x - lse
    top = int(x.argmax())
    has_extra = extra_id is not None and 0 <= extra_id < x.shape[0]
    extra = float(logp[extra_id]) if has_extra else float("nan")
    if has_extra and tgt != extra_id:
        sw = float(e.sum() - e[extra_id])
        without = float(row[tgt]) - (m + math.log(sw)) if sw > 0.0 else float("nan")
    else:
        without = float("nan")
    k = min(topk, x.shape[0])
    order = np.argpartition(-x, k - 1)[:k]
    order = order[np.argsort(-x[order], kind="stable")]
    f = [str(pos), str(int(tgt)), "%.9f" % logp[tgt], str(top), "%.9f" % (m - lse), str(int(top == tgt)),
         "%.9f" % extra, "%.9f" % without]
    f += ["%d:%.6f" % (int(i), logp[i]) for i in order]
    return "\t".join(f)


def cmd_ref(a):
    st, prompts = load_set(a.set, a.only)
    topk = st.get("topk", 64)
    extra_id = st.get("im_end")
    ok, why = model_check(a.model) if a.model else (False, "--model not given")
    total_ids = sum(len(pr["ids"]) for pr in prompts)
    total_pos = sum(min(a.cap or pr["scored"], pr["scored"]) for pr in prompts)
    print(f"set: {a.set} ({len(prompts)} prompts, {total_ids} tokens, {total_pos} scored positions, "
          f"topk {topk}, im_end {extra_id})")
    for pr in prompts:
        print(f"  {pr['name']:12s} {len(pr['ids']):6d} tokens, tail at {pr['turn_at']}, "
              f"{min(a.cap or pr['scored'], pr['scored'])} scored")
    print(f"model: {why}" + ("" if ok else f"\n       {SOURCE_NOTE}"))
    if a.dry_run:
        print("dry run: nothing loaded, nothing written")
        return 0 if ok else 1
    if not ok:
        raise SystemExit(f"{why}; {SOURCE_NOTE}")

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(a.threads or os.cpu_count() or 8)
    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    print(f"loading {a.model} ({a.dtype}, {torch.get_num_threads()} threads, CPU) ...", flush=True)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, local_files_only=True)
    model.eval()
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in list(out.glob("first.*")) + [out / "logpos.tsv", out / "meta.json"]:
        f.unlink(missing_ok=True)
    meta = {"bf16_reference": True, "tool": "tools/qfn/bf16_ref.py", "model": os.path.abspath(a.model),
            "set": os.path.abspath(a.set), "dtype": a.dtype, "topk": topk, "cap": a.cap or None,
            "load_s": round(time.time() - t0, 1), "partial": True, "prompts": []}

    def write_meta():   # crash-safe: meta.json exists from the start (marked partial) and always describes
        (out / "meta.json").write_text(json.dumps(meta, indent=1))   # only the prompts logpos.tsv+first.<k> hold
    write_meta()
    logf = open(out / "logpos.tsv", "w")
    nlines = 0
    for k, pr in enumerate(prompts):
        ids = torch.tensor([pr["ids"]], dtype=torch.long)
        n = len(pr["ids"])
        cap = min(a.cap, pr["scored"]) if a.cap else pr["scored"]
        keep = cap + 1   # the tail's scored positions plus the last one (first.<k>'s logits)
        t1 = time.time()
        with torch.no_grad():
            try:
                logits = model(input_ids=ids, logits_to_keep=keep).logits
            except TypeError:   # a transformers without logits_to_keep: the whole prompt's logits (RAM: n x vocab)
                print(f"  {pr['name']}: logits_to_keep unsupported - the full {n} x vocab logits in RAM", flush=True)
                logits = model(input_ids=ids).logits[:, -keep:]
        if logits.shape[1] != keep:   # a modeling class that accepts and silently ignores logits_to_keep
            raise SystemExit(f"{pr['name']}: the model returned {logits.shape[1]} logits rows, not "
                             f"logits_to_keep={keep} - it ignored the kwarg; the positions below would be keyed "
                             f"as the tail's but hold the prompt's head, a silently wrong reference. Stop.")
        rows = logits[0].float().cpu().numpy()
        del logits
        first_line = nlines
        for t in range(cap):
            pos = n - keep + t   # positions n-1-cap .. n-2; the target is the prompt's own next token
            logf.write(logpos_row(pos, pr["ids"][pos + 1], rows[t], extra_id, topk) + "\n")
        nlines += cap
        (out / f"first.{k}").write_bytes(np.asarray(rows[-1], dtype=np.float32).tobytes())
        dt = time.time() - t1
        print(f"{pr['name']:12s} {n:6d} tokens, {cap} scored, {dt:7.1f} s", flush=True)
        meta["prompts"].append({"name": pr["name"], "first_line": first_line, "end_line": nlines,
                                "first": f"first.{k}", "s": round(dt, 1)})
        write_meta()   # after each prompt: a crash leaves meta.json describing exactly what was written
    logf.close()
    meta["total_s"] = round(time.time() - t0, 1)
    meta.pop("partial")
    write_meta()
    print(f"wrote {out}: {nlines} positions, {len(prompts)} first.<k> files, {meta['total_s']} s total")
    print(f"score engine runs with: kl.py compare {out} <run dir> ...")
    return 0


def main():
    ap = argparse.ArgumentParser(description="the BF16 model's next-token distributions on the KL prompt set, "
                                              "stored as a kl.py reference directory (CPU; see the header)")
    ap.add_argument("--model", default=os.environ.get("QFN_BF16_MODEL"),
                    help="a directory holding Qwen4-35B-A3B's BF16 safetensors (config.json + the shards); "
                         "never downloaded - $QFN_BF16_MODEL if unset")
    ap.add_argument("--set", default=str(pathlib.Path(__file__).resolve().parent / "kl-set-qwen4.json"),
                    help="the frozen prompt set (default: kl-set-qwen4.json beside this tool)")
    ap.add_argument("--out", required=True, help="the reference directory to write (a kl.py run directory)")
    ap.add_argument("--only", help="comma list of prompt names (a timing probe of some prompts)")
    ap.add_argument("--cap", type=int, default=0, help="score only the last N tail positions per prompt "
                                                        "(a timing probe; meta.json records it)")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16",
                    help="bf16 (default): the reference is the BF16 model; fp32: a higher-precision reference "
                         "(the KL floor vs any quant then includes the bf16-vs-fp32 gap)")
    ap.add_argument("--threads", type=int, default=0, help="torch threads (default: every core)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the model check; touch nothing")
    a = ap.parse_args()
    if a.cap < 0:
        ap.error("--cap must be >= 0")
    return cmd_ref(a)


if __name__ == "__main__":
    raise SystemExit(main())