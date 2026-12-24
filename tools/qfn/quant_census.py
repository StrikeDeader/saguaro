"""tools/qfn/quant_census.py - every offered QFN-engine GGUF's tensor types, from the file HEADERS only.

    python3 tools/qfn/quant_census.py --out census.json [--cache <dir>]
    python3 tools/qfn/quant_census.py --markdown census.json      (quant x tensor role -> types, docs/REPORT-quants.md)

Reads each offered file's header by HTTP range requests (first 4 MB, doubled until the header parses) from the
pinned revision on Hugging Face: tools/qwen4/models.json (Qwen4: quants, MTP, engram swaps) and tools/qfn/download.json
(Qwen3.8-Flash-Next).  The HF token (HF_TOKEN= in /data/llm/tokens.env or $HF_TOKEN) is sent to huggingface.co only,
never printed.  Output: per file, tensor name -> [type, shape]; --table prints quant x role -> types.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import struct
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engines" / "qfn" / "tools"))
import qfn_gguf_reader as G  # noqa: E402


def token():
    t = os.environ.get("HF_TOKEN")
    p = pathlib.Path("/data/llm/tokens.env")
    if not t and p.is_file():
        for line in p.read_text().splitlines():
            if line.startswith("HF_TOKEN="):
                t = line.split("=", 1)[1].strip().strip('"')
    return t


def offered():
    """(model, quant, repo, revision, path in repo) for every offered file."""
    out = []
    q4 = json.loads((ROOT / "tools/qwen4/models.json").read_text())
    for mk, m in q4["models"].items():
        g = m.get("gguf") or {}
        if not g.get("repo"):
            continue
        for qk, q in (m.get("quants") or {}).items():
            for f in q.get("files") or {}:
                out.append((m["name"], qk, q.get("repo", g["repo"]), q.get("revision", g["revision"]),
                            (q.get("folder") or "") + "/" + f))
        for extra in ("mtp", "engram"):
            e = m.get(extra) or {}
            for f in e.get("files") or {}:
                out.append((m["name"], extra + ":" + f, g["repo"], g["revision"], (e.get("folder") or "") + "/" + f))
    d = json.loads((ROOT / "tools/qfn/download.json").read_text())
    for qk, q in d["quants"].items():
        for f in q.get("files") or {}:
            out.append((d["name"], qk, q.get("repo", d["repo"]), q.get("revision", d["revision"]),
                        (q.get("folder") or "") + "/" + f))
    return [(a, b, c, d_, p.lstrip("/")) for a, b, c, d_, p in out]


def fetch(repo, rev, path, n, tok):
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{path}"
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{n - 1}", "User-Agent": "gguf-census"})
    if tok:
        req.add_unredirected_header("Authorization", "Bearer " + tok)
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def header(repo, rev, path, cache: pathlib.Path, tok):
    f = cache / (repo.replace("/", "__") + "__" + rev[:10] + "__" + path.replace("/", "__") + ".head")
    n = 4 << 20
    while True:
        if not f.is_file() or f.stat().st_size < n:
            data = fetch(repo, rev, path, n, tok)
            f.write_bytes(data)
        try:
            return G.GGUFFile(f)
        except (struct.error, UnicodeDecodeError, KeyError, ValueError):
            if n >= (256 << 20):
                raise
            n *= 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="/tmp/gguf-census")
    a = ap.parse_args()
    cache = pathlib.Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    tok = token()
    res = []
    for model, quant, repo, rev, path in offered():
        try:
            g = header(repo, rev, path, cache, tok)
            res.append({"model": model, "quant": quant, "repo": repo, "file": path,
                        "arch": g.metadata.get("general.architecture"),
                        "tensors": {t.name: [t.type_name, t.shape] for t in g.tensors}})
            print("%-22s %-28s %4d tensors  %s" % (model, quant, len(g.tensors), g.by_type()), flush=True)
        except Exception as e:  # noqa: BLE001
            res.append({"model": model, "quant": quant, "repo": repo, "file": path, "error": str(e)[:200]})
            print("%-22s %-28s ERROR %s" % (model, quant, str(e)[:120]), flush=True)
    pathlib.Path(a.out).write_text(json.dumps(res, indent=0) + "\n")


if __name__ == "__main__" and not (len(sys.argv) > 1 and sys.argv[1] == "--markdown"):
    main()


ROLE_RULES = [
    (r"ffn_gate_exps|ffn_up_exps", "experts gate/up"), (r"ffn_down_exps", "experts down"),
    (r"ffn_gate_inp_shexp", "shared gate (router)"), (r"ffn_gate_inp\.", "router"),
    (r"_shexp", "shared expert"), (r"nextn\.|^mtp\.", "MTP block"),
    (r"attn_qkv_gate|attn_qkv\.|attn_gate\.", "attn qkv(+gate)"), (r"attn_[qkv]\.weight", "attn q/k/v"),
    (r"attn_output", "attn o"), (r"_norm", "norms"), (r"indexer\.", "indexer"),
    (r"ssm_beta_alpha|ssm_alpha|ssm_beta", "ssm beta/alpha"), (r"ssm_out", "ssm out"),
    (r"ssm_conv1d|ssm_a$|ssm_dt", "ssm conv/a/dt"),
    (r"hc_(attn|ffn)_up", "hc up"), (r"hc_(attn|ffn)_(down|inject|down_inject)", "hc down/inject"),
    (r"output_hc_", "output hc"), (r"per_layer_token_embd|engram", "engram/PLE table"), (r"ple_", "PLE proj"),
    (r"^token_embd", "embeddings"), (r"^output\.weight", "output head"),
]


def role_of(name):
    for pat, role in ROLE_RULES:
        if re.search(pat, name):
            return role
    return "other:" + re.sub(r"^blk\.\d+\.", "", name)


TRUNK = {"Qwen4-35B-A3B": 40, "Qwen3.8-Flash-Next": 48}   # blk.N past the trunk: the in-file NextN / MTP block
COLS = ["experts gate/up", "experts down", "shared expert", "attn qkv(+gate)", "attn q/k/v", "attn o", "ssm out",
        "ssm beta/alpha", "hc up", "hc down/inject", "output hc", "indexer", "router", "PLE proj", "embeddings",
        "output head", "engram/PLE table", "MTP block"]


def table(census):
    """{"model quant": {role: Counter(type)}} - norms and 1-D F32 left out; a tensor of a layer past the trunk is
    "MTP block" (the GGUF's own NextN layer)"""
    import collections
    rows = collections.OrderedDict()
    for e in census:
        if "tensors" not in e:
            continue
        key = e["model"] + " " + e["quant"]
        r = rows.setdefault(key, collections.defaultdict(collections.Counter))
        for name, (ty, shape) in e["tensors"].items():
            if "norm" in name or ty == "F32" and len(shape) == 1:
                continue
            m = re.match(r"blk\.(\d+)\.", name)
            role = "MTP block" if m and int(m.group(1)) >= TRUNK.get(e["model"], 1 << 30) else role_of(name)
            r[role][ty] += 1
    return rows


def markdown(census) -> str:
    rows = table(census)
    out = ["| quant | " + " | ".join(COLS) + " |", "|:--|" + ":--|" * len(COLS)]
    for key, r in rows.items():
        cells = [", ".join(t for t, _ in r[c].most_common()) if c in r else "" for c in COLS]
        out.append("| " + key + " | " + " | ".join(cells) + " |")
    return "\n".join(out)


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "--markdown":
    print(markdown(json.loads(pathlib.Path(sys.argv[2]).read_text())))
    sys.exit(0)
