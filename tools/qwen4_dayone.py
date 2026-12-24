#!/usr/bin/env python3
"""tools/qwen4_dayone.py - a Qwen4 model from its Hugging Face repo (or a local folder) to the files and config
Saguaro runs, in one command: download, check, convert with llama.cpp's convert_hf_to_gguf at PR 33626 (pinned in
tools/qwen4/models.json), quantize to the quants the setup offers, then the setup's config.

    python tools/qwen4_dayone.py Qwen/Qwen4-35B-A3B --out /opt/llm/models/Qwen4-35B-A3B --dry-run
    python tools/qwen4_dayone.py /path/to/Qwen4-Next --model next --quants q4_k_m --out ... --setup

--dry-run prints every step's command and checks what it can (the folder's config.json, the tokenizer, the llama.cpp
checkout) without downloading, converting or writing anything.  HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) from the
environment reaches curl on its stdin - never on a command line, never printed.  Pictures are out of scope: llama.cpp
has no Qwen4 vision tower yet, so only the text model is converted (the setup says the model reads text only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))   # (the families/ descriptors at the root)

import data_folders  # noqa: E402  the data folder beside the project: saguaro-data, else Saguaro-data, else Maya-data
from families import qwen4 as F  # noqa: E402  the family descriptor's catalog and memory fit
import strata_tokenizer as ST  # noqa: E402

DEFAULT_LLAMA = ROOT.parent / "llama.cpp-qwen4"   # (a checkout of its own: never the one a live build was made from)
HF = "https://huggingface.co"
WANT = (".safetensors", ".json", ".jinja", ".txt", ".model", ".tiktoken", ".py")   # (weights, configs, tokenizer)
SKIP_DIRS = ("original/",)


def exe(name: str) -> str:
    """A build's program as this OS names it: Windows' CMake build appends .exe (saguaro-qfn.exe,
    llama-quantize.exe); every other OS runs the bare name."""
    return name + ".exe" if sys.platform == "win32" else name


def engine_default() -> str:
    """--engine's default: the QFN engine this tree's build makes (saguaro.py spells its Windows name too)."""
    return str(ROOT / "build" / "qfn" / exe("saguaro-qfn"))


class Plan:
    """The steps, run or (dry-run) printed."""

    def __init__(self, dry: bool):
        self.dry, self.lines = dry, []

    def say(self, text: str):
        print(text, flush=True)
        self.lines.append(text)

    def run(self, cmd: list, stdin: str | None = None, cwd: Path | None = None):
        """One step, run or (dry-run) printed.  stdin goes to the child as UTF-8 bytes, never in text mode:
        Windows would translate its newlines there (curl's --config reads the token's header line off stdin),
        and the bytes are the same on every OS."""
        shown = " ".join(shlex.quote(str(c)) for c in cmd)
        self.say(("  would run: " if self.dry else "  running: ") + shown)
        if not self.dry:
            subprocess.run([str(c) for c in cmd],
                           input=None if stdin is None else stdin.encode("utf-8"), check=True, cwd=cwd)


def token() -> str | None:
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(k, "").strip():
            return os.environ[k].strip()
    return None


def repo_files(repo: str, revision: str = "main") -> list:
    """[(path, size)] of a Hugging Face repo at a revision (the API's siblings)."""
    url = f"{HF}/api/models/{repo}/tree/{urllib.parse.quote(revision)}?recursive=1"
    req = urllib.request.Request(url, headers={"User-Agent": "saguaro-setup"})
    t = token()
    if t:
        req.add_header("Authorization", f"Bearer {t}")
    with urllib.request.urlopen(req, timeout=60) as r:
        items = json.load(r)
    return [(i["path"], int(i.get("size") or 0)) for i in items if i.get("type") == "file"]


def wanted(path: str) -> bool:
    return path.endswith(WANT) and not path.startswith(SKIP_DIRS)


def download(plan: Plan, repo: str, revision: str, dest: Path, files: list | None):
    """Each wanted file with curl (resumed), the token from the environment on curl's stdin as a config line."""
    t = token()
    plan.say(f"  token: {'HF_TOKEN from the environment (not shown)' if t else 'none (a public repo needs none)'}")
    if files is None:
        plan.say(f"  would list {HF}/{repo} at {revision}, then for each weight, config and tokenizer file "
                 "(tokenizer-compat/ too):")
        files = [("<file>", 0)]
    for path, size in files:
        if not wanted(path) and path != "<file>":
            continue
        out = dest / path
        if not plan.dry and out.is_file() and size and out.stat().st_size == size:
            continue
        url = f"{HF}/{repo}/resolve/{urllib.parse.quote(revision)}/{path}"
        cmd = ["curl", "-fL", "--retry", "5", "-C", "-", "--create-dirs", "-o", str(out), "--config", "-", url]
        plan.run(cmd, stdin=f'header = "Authorization: Bearer {t}"\n' if t else "")


def model_key(src: Path | None, repo: str | None, given: str | None) -> str:
    """The catalog model: --model, else the repo id named in the catalog, else config.json's architectures + size."""
    models = F.models()
    if given:
        F.model(given)
        return given
    for k, m in models.items():
        if repo and m.get("repo") and m["repo"].lower() == repo.lower():
            return k
    cfg = read_config(src) if src else {}
    arch = set(cfg.get("architectures") or [])
    text = cfg.get("text_config") or cfg
    cands = [k for k, m in models.items() if arch & set(m["architectures"])]
    for k in cands:
        g = models[k].get("geometry") or {}
        if all(text.get(f) in (None, v) for f, v in g.items() if f in ("hidden_size", "num_hidden_layers")):
            return k
    name = (repo or (src.name if src else "")).lower()
    for k, m in models.items():
        if m["name"].lower() in name:
            return k
    raise SystemExit(f"cannot tell which Qwen4 model this is ({repo or src}): name it with --model "
                     f"({', '.join(models)})")


def read_config(src: Path | None) -> dict:
    try:
        return json.loads((Path(src) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}


def check_source(plan: Plan, src: Path, key: str) -> list:
    """What the folder says against the catalog: architecture, geometry, tokenizer, vision.  Returns the warnings."""
    m, warns = F.model(key), []
    cfg = read_config(src)
    if not cfg:
        plan.say(f"  config.json: not here yet ({src}) - checked after the download")
        return warns
    arch = cfg.get("architectures") or []
    if not set(arch) & set(m["architectures"]):
        warns.append(f"config.json names {arch}, the catalog expects one of {m['architectures']}")
    text = cfg.get("text_config") or cfg
    for f, v in (m.get("geometry") or {}).items():
        if text.get(f) is not None and text.get(f) != v:
            warns.append(f"{f} is {text.get(f)} (the catalog says {v}: update tools/qwen4/models.json)")
    if cfg.get("vision_config"):
        plan.say("  vision tower: present - not converted (llama.cpp has no Qwen4 vision tower yet): text only")
    tj = ST.hf_tokenizer_json(src)
    if tj is None:
        warns.append("no tokenizer.json at the top or in tokenizer-compat/")
    else:
        pre = ST.qwen_pre_of(tj)
        plan.say(f"  tokenizer: {tj.relative_to(src)} (pre-tokenizer {pre}"
                 f"{': tiktoken-encoded, ignore_merges' if pre == 'qwen4' else ''})")
    for w in warns:
        plan.say(f"  [!] {w}")
    return warns


def llama_ok(llama: Path) -> str | None:
    """Why this llama.cpp checkout cannot convert Qwen4 (PR 33626's converter), or None."""
    conv = llama / "conversion" / "qwen4exp.py"
    if not (llama / "convert_hf_to_gguf.py").is_file():
        return f"{llama} is not a llama.cpp checkout (no convert_hf_to_gguf.py)"
    if not conv.is_file() or "Qwen4MoeForCausalLM" not in conv.read_text(encoding="utf-8", errors="replace"):
        return f"{llama} predates llama.cpp PR 33626 (conversion/qwen4exp.py does not register Qwen4MoeForCausalLM)"
    return None


def llama_head(llama: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(llama), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def fetch_commands(llama: Path) -> list:
    pin = F.catalog()["llama_cpp"]
    clone = [] if (llama / ".git").exists() else [["git", "clone", "--filter=blob:none", pin["repo"], str(llama)]]
    return clone + [["git", "-C", str(llama), "fetch", pin["repo"], pin["fetch"]],
            ["git", "-C", str(llama), "checkout", "--detach", pin["commit"]],
            ["cmake", "-S", str(llama), "-B", str(llama / "build-qwen4"), "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF"],
            ["cmake", "--build", str(llama / "build-qwen4"), "--target", "llama-quantize", "-j"]]


def quantize_bin(llama: Path) -> Path:
    name = exe("llama-quantize")
    for b in ("build-qwen4", "build"):
        p = llama / b / "bin" / name
        if p.is_file():
            return p
    return llama / "build-qwen4" / "bin" / name


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", help="a Hugging Face repo id (Qwen/Qwen4-35B-A3B) or a local folder of the model")
    ap.add_argument("--model", help="the catalog's model key (" + ", ".join(F.models()) + "); found when left out")
    ap.add_argument("--quants", help="comma list of the catalog's quant keys (default: every one it offers)")
    ap.add_argument("--revision", default="main", help="the repo revision to download (default main)")
    ap.add_argument("--out", help="the model folder (default: <SAGUARO_MODELS_DIR or ../saguaro-data/models>/<Name>; "
                                  "an earlier ../Saguaro-data or ../Maya-data is used while saguaro-data is not there)")
    ap.add_argument("--llama-cpp", default=str(DEFAULT_LLAMA),
                    help=f"a llama.cpp checkout at PR 33626 (default {DEFAULT_LLAMA}; --prepare-llama makes it)")
    ap.add_argument("--prepare-llama", action="store_true",
                    help="clone / fetch / check out the pinned commit there and build llama-quantize (CPU only)")
    ap.add_argument("--any-llama", action="store_true", help="convert with a checkout other than the pinned commit")
    ap.add_argument("--python", default=sys.executable, help="the Python with llama.cpp's converter requirements")
    ap.add_argument("--engine", default=engine_default(),
                    help="saguaro-qfn, asked each quant's path (--print-path: compiled = with a pack, "
                         "refused = not for this engine)")
    ap.add_argument("--keep-bf16", action="store_true", help="keep the BF16 GGUF the quants are made from")
    ap.add_argument("--setup", action="store_true", help="then run the setup for the first quant (its config)")
    ap.add_argument("--dry-run", action="store_true", help="print the steps, download / convert / write nothing")
    a = ap.parse_args(argv)
    plan = Plan(a.dry_run)
    local = Path(a.source).expanduser()
    repo = None if local.is_dir() else a.source
    key = model_key(local if local.is_dir() else None, repo, a.model)
    m = F.model(key)
    if F.published(key) and not a.dry_run:
        raise SystemExit(f"{m['name']} is published as GGUF ({m['gguf']['repo']}): nothing to convert - "
                         f"./saguaro.sh --setup --model qwen4-{key} downloads it")
    if F.published(key):
        plan.say(f"{m['name']} is published as GGUF ({m['gguf']['repo']}): the setup downloads it; the steps below "
                 "are what a conversion of your own would run")
    quants = [q.strip().lower() for q in a.quants.split(",")] if a.quants else list(m["quants"])
    for q in quants:
        if q not in m["quants"]:
            raise SystemExit(f"{m['name']} has no quant {q!r} in the catalog ({', '.join(m['quants'])})")
    models_dir = Path(os.environ.get("SAGUARO_MODELS_DIR") or data_folders.models_dir(ROOT))
    out = Path(a.out).expanduser() if a.out else models_dir / m["name"]
    src = local if local.is_dir() else out / "hf"
    llama = Path(a.llama_cpp).expanduser()
    plan.say(f"Qwen4 day one: {m['name']} ({m['kind']}, {key}) from {a.source}" + (" - DRY RUN" if a.dry_run else ""))
    plan.say(f"  model folder: {out}; quants: {', '.join(m['quants'][q]['type'] for q in quants)}")

    plan.say("1. llama.cpp (PR 33626's converter)")
    pin = F.catalog()["llama_cpp"]
    why = llama_ok(llama)
    head = llama_head(llama)
    if why or (head and head != pin["commit"] and not a.any_llama):
        plan.say("  [!] " + (why or f"{llama} is at {head[:12]}, the pin is {pin['commit'][:12]}"))
        if a.prepare_llama:
            for c in fetch_commands(llama):
                plan.run(c)
        else:
            plan.say("  to pin it (--prepare-llama runs these; --any-llama uses this checkout as it is):")
            for c in fetch_commands(llama):
                plan.say("    " + " ".join(shlex.quote(str(x)) for x in c))
            if not a.dry_run:
                raise SystemExit("llama.cpp is not at PR 33626: run the commands above first")
    else:
        plan.say(f"  {llama} at {(head or '?')[:12]}: ok")

    plan.say("2. the weights")
    if repo:
        try:
            files = None if a.dry_run else repo_files(repo, a.revision)
        except OSError as e:
            raise SystemExit(f"cannot list {repo} at {a.revision} on Hugging Face: {e} (gated: set HF_TOKEN)")
        download(plan, repo, a.revision, src, files)
    else:
        plan.say(f"  local folder: {src} (used in place)")
    warns = check_source(plan, src, key)
    if not a.dry_run and any("tokenizer" in w for w in warns):
        raise SystemExit("the folder has no tokenizer the converter can read")

    plan.say("3. convert (BF16, the text model)")
    if not a.dry_run and subprocess.run([a.python, "-c", "import torch, safetensors, numpy"],
                                        capture_output=True).returncode != 0:
        raise SystemExit(f"{a.python} cannot import torch / safetensors / numpy (the converter's needs): "
                         f"pip install -r {llama / 'requirements' / 'requirements-convert_hf_to_gguf.txt'}, "
                         "or --python a Python that has them")
    bf16 = out / f"{m['name']}-BF16.gguf"
    plan.run([a.python, llama / "convert_hf_to_gguf.py", src, "--outtype", "bf16", "--outfile", bf16])

    plan.say("4. quantize")
    qbin = quantize_bin(llama)
    made = []
    for q in quants:
        dst = out / F.file_name(key, q)
        plan.run([qbin, bf16, dst, m["quants"][q]["type"], str(os.cpu_count() or 4)])
        made.append((q, dst))
    if not a.keep_bf16:
        plan.say(f"  {'would remove' if a.dry_run else 'removing'} {bf16.name} (--keep-bf16 keeps it)")
        if not a.dry_run:
            bf16.unlink(missing_ok=True)

    plan.say("5. the engine's path (saguaro-qfn --print-path)")
    paths = {}
    engine = Path(a.engine)
    for q, dst in made:
        if a.dry_run or not engine.is_file():
            plan.say(f"  {'would run' if engine.is_file() else 'later (no engine built yet)'}: {engine} "
                     f"--print-path {dst}")
            continue
        info = F.print_path(engine, dst)
        paths[q] = info
        plan.say(f"  {dst.name}: {info.get('path')}" + (f" - {info['reason']}" if info.get("reason") else ""))
        if info.get("path") == "refused":
            raise SystemExit(f"saguaro-qfn refuses {dst.name}: {info.get('reason')}")

    plan.say("6. record")
    rec = {"model": key, "name": m["name"], "source": a.source, "revision": a.revision if repo else None,
           "llama_cpp": head, "quants": {}}
    for q, dst in made:
        if a.dry_run:
            plan.say(f"  would record {dst.name}: size and sha256")
            continue
        rec["quants"][q] = {"file": dst.name, "size": dst.stat().st_size, "sha256": sha256(dst),
                            "engine_path": (paths.get(q) or {}).get("path")}
    if not a.dry_run:
        (out / "qwen4-dayone.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        plan.say(f"  {out / 'qwen4-dayone.json'}")

    plan.say("7. the setup (pack or tokenizer, engine, config; no drafter for Qwen4)")
    setup = [sys.executable, ROOT / "saguaro.py", "--setup", "--model", f"qwen4-{key}-{quants[0]}",
             "--gguf-dir", out, "--yes"]
    if a.setup:
        plan.run(setup)
    else:
        plan.say("  next: " + " ".join(shlex.quote(str(x)) for x in setup))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
