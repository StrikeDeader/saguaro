"""tools/glimmer/setup.py - Muse Glimmer 1.5 30B's setup side (PLAN-glimmer GL1.6; the 12-22 quant menu,
PLAN-nc-gl-quant-menu.md).

The family in the stock setup, written so it only needs the family's registered name (the brief's base note):
the catalog (tools/glimmer/models.json) names the published files, the menu's packs, the per-host fit figures
and the download notice; this module reads them and gates them.  The 12-22 menu (PLAN-nc-gl-quant-menu.md): six
published packs on every PC - the first screen's Meta INT4 Q4_K (the default, Meta's trained recipe), unsloth's
UD-Q5_K_M and ggml-org's Q8_0, and beside them Q4_K_M, UD-Q5_K_XL and UD-Q6_K_XL under "more published files"
(first_screen() / more_packs() below) - each pack the model file + the DFlash-2 drafter - and the default pack
also the model's own mmproj, so it serves pictures and video (gl-pictures-141 step 4: the reader the tower runs
in is compiled by saguaro.py's compile_vision_glimmer, and host_config() names the mmproj and the reader in the
host's config; the other packs stay the model + the drafter, text only).  Files the engine cannot read - the
NVFP4 files (Blackwell-only, their type not in supported()) and the other repos' mmprojs - sit in the catalog's
"held_types": held() below reads them, and neither packs() nor importable() offers them - the pins wait on record.  The verdict is
the runtime's, not a list (REVIEW-RESULT F2): tools/glimmer/supported.py reads it from the tree's own headers
(gguf_reader.hpp's type table + glimmer_linear.hpp's supported() - the loader's gate - cross-checked against
the compiled supported() with a CPU-only probe), and holds both published lists (held_types and
all_quants.json's runs) to it; the IQ2 / Q2_K_XL / Q3_K_XL files nc-gl-quant-types made readable came
out of held_types: the catalog carries them with runs yes and the tree
offers them as files.  The engine is the model host (saguaro-model:
GL1.1's Model on the 1.4 runtime, the family registered in it as NemoChonk is) - host_config() below is the
config it serves; the fit is the host's `--plan` (the family's placement, ENGINE below), the figures here are
the plan's pre-engine ones (ref/PLAN-glimmer.md §§3/6).  The family is registered (families/glimmer.py, the
model question): the setup offers it (saguaro.py set_up_glimmer, entry(pack) the download each pick gets).

The gate (Q5): every file offered for download is a published one, pinned by Hugging Face revision and sha256 -
Saguaro makes no quant of its own, nothing here is re-quantized.  The catalog's pins are the manager's
(ref/hf-pins-20261220.txt - the Hugging Face trees at each repo's pinned revision); pinned() below still holds
any file whose name, exact size or sha256 is missing or malformed (the house's published gate as
tools/hy4/download.json's), so nothing unpinned is ever offered.  The license files come down by name from the
pinned revision (the house's LICENSE handling: nothing to match on).

Q16: the download shows notice()'s two lines and install_licenses() puts the repo's LICENSE (Apache-2.0) and
USAGE_POLICY.md next to the model.  Q17: never_default - Glimmer stays an extra model whatever the tests say.

CPU only; no GPU, no engine, no card, no download.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

CATALOG = Path(__file__).resolve().parent / "models.json"

FAMILY = "glimmer"                                   # the family's registered name (the setup side needs nothing else)
NAME = "Muse-Glimmer-1.5-30B"                        # the model's own name (meta-models/Muse-Glimmer-1.5-30B)
ENGINE = {"target": "saguaro-model", "exe": "saguaro-model", "planner": True}
# (the model host serves the family - "engine": "model-host" in its config, serve/model_host.py; the fit is the
#  host's --plan over the family's placement; the figures below and the catalog's hosts are the plan's
#  pre-engine ones, ref/PLAN-glimmer.md §§3/6)

SHA_RE = re.compile(r"^[0-9a-f]{64}$")

# The model's own figures (ref/PLAN-glimmer.md §3, from the Q4_K GGUF's tensor table): what a decode step reads,
# the drafter beside it, the tower streamed per encode (Q9: never resident), the K/V a conversation holds.
WEIGHTS_GIB = 13.89          # the Q4_K weights on a card, the embedding in host RAM (14.92 GB)
EMBED_GIB = 0.70             # the embedding, kept in host RAM and dequantised per token (0.756 GB)
DRAFTER_GIB = 1.74           # the DFlash-2 drafter, Q4_K (1.87 GB)
MMPROI_GIB = 1.55            # the tower's streamed weights (1.66 GB; Q9) - the default pack's mmproj's own size
                             # (gl-pictures-141 step 4); streamed per encode, never resident
KV_GIB_PER_M = 4.06          # a conversation's global K/V at 1M tokens, INT4 g32 as trained (Q3)
LOCAL_RING_MB = 82           # the 39 local layers' fixed ring a conversation holds (FP16, window 2048 + 16)
CONTEXT_MAX = 1048576        # the trained context (1,048,576)
DRAFT = 15                   # the host's --draft with the drafter: its block less one (dflash.block_size 16)
PACK_ROLES = ("model", "drafter", "mmproj")   # a pack's parts, in order (the mmproj: the default pack's -
                                              # gl-pictures-141 step 4; the other packs stay model + drafter)


def catalog() -> dict:
    """The family's catalog (tools/glimmer/models.json): the published files, the menu's packs, the per-host fit,
    the pins."""
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def hosts() -> dict:
    """{host: profile} - the hosts the per-host fit is judged on (mangonel / mortar 16 GB / Paul P40 / Mac) with
    the plan's section-6 figures for the default pack.  The 12-22 menu offers the same entries on every PC - the
    old per-host \"extra\" lists are gone (PLAN-nc-gl-quant-menu.md: nothing hidden by a host class)."""
    return {k: v for k, v in catalog()["hosts"].items() if not k.startswith("_")}


def _entry(role: str, spec: dict, repo: str | None, revision: str | None, folder: str = "") -> dict:
    """One catalog file as an offer entry: its role, its name, its published size (GB, and the exact bytes when
    pinned), its sha256, and the repo + revision it is fetched from (null until pinned)."""
    return {"role": role, "name": spec.get("name"), "gb": spec.get("gb"), "size": spec.get("size"),
            "sha256": spec.get("sha256"), "repo": repo, "revision": revision, "folder": folder}


def packs() -> dict:
    """The menu's packs (the catalog's, in order: the first screen's three then the rest under \"more published
    files\"), each the model file + the DFlash-2 drafter, every file pinned."""
    return {k: v for k, v in catalog()["packs"].items() if not k.startswith("_")}


def pack(pack_name: str) -> dict:
    """One pack's catalog section; an unknown name is refused."""
    p = packs().get(pack_name)
    if p is None:
        raise KeyError(f"no pack {pack_name!r} in {CATALOG.name} (known: " + ", ".join(packs()) + ")")
    return p


def pack_files(pack_name: str) -> list:
    """One pack's file entries as they are in the catalog (role, name, gb, size, sha256, repo, revision,
    folder)."""
    return list(pack(pack_name)["files"])


def default_pack_name() -> str:
    """The default pack's key (the catalog's \"default_pack\"): Meta's INT4 Q4_K, the Q5 default on every PC."""
    return catalog()["default_pack"]


def default_pack() -> list:
    """The default pack's entries (the Q5 default on every PC): Meta's INT4 Q4_K + its DFlash-2 drafter (Q4_K) +
    the model's own mmproj - the pack the model host serves pictures and video from (gl-pictures-141 step 4)."""
    return [_entry(e["role"], e, e["repo"], e["revision"], e.get("folder", ""))
            for e in pack_files(default_pack_name())]


def first_screen() -> list:
    """The packs the menu's first screen offers, in the menu's order (the catalog's \"first_screen\";
    PLAN-nc-gl-quant-menu.md's first screen).  The rest stay reachable - the menu's last entry, \"more published
    files\" (more_packs())."""
    fs = catalog().get("first_screen")
    return [p for p in (fs or []) if p in packs()] or list(packs())[:3]


def more_packs() -> list:
    """The packs beside the first screen - \"more published files\": every other loadable pack of the menu."""
    fs = set(first_screen())
    return [p for p in packs() if p not in fs]


def held() -> dict:
    """The catalog's \"held_types\" - files the engine cannot read in this release, per repo: {repo-id:
    {"repo", "revision", "files": {path: [size, sha256]}}}.  The NVFP4 files (their type is not in
    glimmer_linear.hpp's supported(); Blackwell FP4 tensor cores only) and the other repos' mmprojs
    (text only - a scope hold; the default pack's own mmproj left the hold in gl-pictures-141 step 4):
    neither offered nor importable; the pins stay on record.  What sits here is the runtime's verdict, not a
    stale list (REVIEW-RESULT F2): tools/glimmer/supported.py derives it from the tree's own headers and its
    test holds this list to it - the IQ2 / Q2_K_XL / Q3_K_XL files nc-gl-quant-types made readable came out."""
    return {k: v for k, v in catalog().get("held_types", {}).items() if not k.startswith("_")}


def others() -> dict:
    """The catalog's \"others\" - the published files importable as published (Q5), per repo:
    {repo-id: {\"repo\", \"revision\", \"license\", \"files\": {path: [size, sha256]}}}.  Only files the engine
    reads are importable (PLAN-nc-gl-quant-menu.md: docs/models/glimmer.md must not call importable files the
    engine refuses) - the verdict is the runtime's (tools/glimmer/supported.py, REVIEW-RESULT F2), and the held
    files sit in held_types().  Saguaro makes none of them and re-quantizes none; --import-model matches a local
    copy by size and sha256 (importable below)."""
    return {k: v for k, v in catalog()["others"].items() if not k.startswith("_")}


def main_gb(pack_name: str) -> float:
    """The pack's main file's size in GB (1e9) - the drafter out: what the menu shows as the pack's size
    (PLAN-nc-gl-quant-menu.md 12-22: \"Sizes = main file\")."""
    return sum(e["size"] for e in pack_files(pack_name)
               if e["role"] == "model" and e.get("size")) / 1e9


def drafter_gb(pack_name: str) -> float:
    """The pack's drafter's size in GB (1e9) - the DFlash-2 file (role \"drafter\"): the menu shows it beside the
    main size (\"show the drafter's size beside it\", PLAN-nc-gl-quant-menu.md 12-22).  0.0 when none."""
    return sum(e["size"] for e in pack_files(pack_name)
               if e["role"] == "drafter" and e.get("size")) / 1e9


def importable() -> list:
    """Every published GGUF file --import-model can match a local copy against (Q5: importable as published,
    never re-quantized): every pack's files and every ggml-org / unsloth \"others\" file - only files the
    engine reads (the verdict is the runtime's, tools/glimmer/supported.py, REVIEW-RESULT F2; the held files -
    NVFP4 and mmproj - are not importable), each {\"name\", \"size\", \"sha256\", \"repo\", \"revision\"}.  The
    gate holds any file not pinned() - an unpinned one is never matched or offered."""
    keys = ("name", "size", "sha256", "repo", "revision")
    out = [{k: e[k] for k in keys} for p in packs().values() for e in p["files"] if pinned(e)]
    for o in others().values():
        for path, (size, sha) in (o.get("files") or {}).items():
            e = _entry("model", {"name": path, "size": size, "sha256": sha}, o.get("repo"), o.get("revision"))
            if pinned(e):
                out.append({k: e[k] for k in keys})
    return out


def license_entries() -> list:
    """The repo's LICENSE (Apache-2.0) and USAGE_POLICY.md, installed next to the model at download (Q16):
    entries of their own (role \"license\") - they come down by name from the pinned revision, the house's
    LICENSE handling (nothing to match on; saguaro.py's QFN MTP LICENSE is the same)."""
    cat = catalog()
    return [_entry("license", {"name": name}, cat["repo"], cat["revision"]) for name in cat["license_files"]]


def offered() -> list:
    """The files the setup offers: every pack's files - the menu is the same on every PC (PLAN-nc-gl-quant-menu.md:
    nothing hidden by a host class; the old per-host \"extra\" offer is gone) - and the license files (Q16).
    The offer is the catalog's data; whether a file may be downloaded is pinned()'s."""
    files = [e for p in packs().values() for e in p["files"]]
    return files + license_entries()


def pinned(entry: dict) -> bool:
    """Whether a catalog file entry is pinned for download: its name, its exact size and its sha256 all there
    (the sha a 64-hex digest).  The gate (Q5): the setup offers and downloads a file only once pinned - the
    house's published gate, as tools/hy4/download.json's - so a file the repo's tree has not pinned yet (name,
    size or sha256 null) is never offered.  The license files are exempt: they come down by name from the
    pinned revision (the house's LICENSE handling)."""
    if entry.get("role") == "license":
        return True
    name, size, sha = entry.get("name"), entry.get("size"), entry.get("sha256")
    return bool(name) and isinstance(size, int) and size > 0 and isinstance(sha, str) and SHA_RE.match(sha) is not None


def unpinned(entries: list) -> list:
    """The entries the gate holds (not pinned()), by role - what the pins must fill before the pack downloads."""
    return [e["role"] for e in entries if not pinned(e)]


def downloadable(pack_name: str) -> list:
    """The files of `pack_name` the gate lets through (pinned())."""
    return [e for e in pack_files(pack_name) if pinned(e)]


def download_gb(pack_name: str) -> float:
    """What `pack_name` weighs in GB (1e9) - the download's size for the free-disk check, as the other models'
    (saguaro.py offer_download: m[\"download_gb\"]).  (0 if the gate holds the whole pack - nothing pinned,
    nothing to weigh.)"""
    return sum(e["size"] for e in downloadable(pack_name) if e.get("size")) / 1e9


def url(entry: dict) -> str:
    """The file's Hugging Face address at its pinned revision (the downloader's; saguaro.py file_url's shape)."""
    folder = (entry.get("folder") or "").strip("/")
    path = f"{folder}/{entry['name']}" if folder else entry["name"]
    return f"https://huggingface.co/{entry['repo']}/resolve/{entry['revision']}/{path}"


def notice() -> str:
    """The two lines the setup shows at download (Q16): the Muse Glimmer Usage Policy applies; not for users
    under 18."""
    return "\n".join(catalog()["notice"])


def license_files() -> list:
    """The files installed next to the model at download (Q16): the repo's LICENSE (Apache-2.0) and
    USAGE_POLICY.md."""
    return list(catalog()["license_files"])


def install_licenses(model_dir, src=None) -> list:
    """The license files next to the model (Q16): each of the repo's LICENSE and USAGE_POLICY.md copied from
    `src` (the folder the download filled - the repo's own layout) into `model_dir`, the model's folder.  A file
    `src` does not have is skipped (the download brings it; the gate's notice says so).  The names installed."""
    d = Path(model_dir)
    d.mkdir(parents=True, exist_ok=True)
    installed = []
    for name in license_files():
        source = Path(src) / name if src else None
        if source is None or not source.is_file():
            continue
        dst = d / name
        if not dst.is_file() or dst.stat().st_size != source.stat().st_size:
            shutil.copyfile(source, dst)
        installed.append(name)
    return installed


def fit(host: str) -> dict:
    """The host's pre-engine fit (ref/PLAN-glimmer.md §6): the cards, the weights a card holds for the default
    pack and the one-line reading.  The menu is the same on every PC (PLAN-nc-gl-quant-menu.md): each entry shows
    its size and whether it fits the PC - too big a warning and a confirm, never a refusal - and the engine's
    --plan --json (GL1.1) is the fit authority once it ships (saguaro.py setup_plan_check asks it where there is
    one)."""
    h = hosts().get(host)
    if h is None:
        raise KeyError(f"no host {host!r} in {CATALOG.name} (known: " + ", ".join(hosts()) + ")")
    return {"host": host, "cards": list(h["cards"]), "ram_gb": h["ram_gb"], "backend": h["backend"],
            "arch": h["arch"], "weights_gib": h["weights_gib"],
            "said": h["said"], "planner": ENGINE["planner"]}


def host_config(model_dir, exe, devices=None, *, parallel: int = 2, max_context: int = CONTEXT_MAX,
                files: dict | None = None, vision_exe: str | None = None) -> dict:
    """The config the model host serves Glimmer from (serve/model_host.py's keys, as a NemoChonk config's): the
    trunk as the pack, the DFlash-2 drafter as its second file (the host's --mtp: the family's drafter is a
    separate GGUF), the tokenizer and chat template read from the pack's own GGUF, the cards (absent: every
    visible one, the family's placement over them), the context and the conversations at once.  The K/V window
    is the host's own (absent: every cell in VRAM while that plan holds, else the window the cards fit).  `files`:
    {role: file name} (default: the default pack's - model + drafter + mmproj).  With a drafter the draft width
    is DRAFT.  `vision_exe`: the picture reader's path (saguaro.py's compile_vision_glimmer) - with an mmproj in
    `files` it is the host's --mmproj + --vision-exe, the config the model host serves pictures and video from
    (gl-pictures-141 step 4); either absent: text only (the host's bind refuses an mmproj without its reader,
    so the two go in together or neither)."""
    names = files or {e["role"]: e["name"] for e in default_pack()}
    d = Path(model_dir)
    cfg = {"engine": "model-host", "exe": str(exe), "family": FAMILY, "model_name": NAME,
           "pack": str(d / names["model"]), "tokenizer": "gguf", "parallel": int(parallel),
           "max_context": int(max_context), "installer": {"family": FAMILY}}
    if names.get("drafter"):            # (the host's --draft defaults to 0: without the width the drafter is idle)
        cfg["mtp_pack"] = str(d / names["drafter"])
        cfg["draft"] = DRAFT
    if names.get("mmproj") and vision_exe:
        # (gl-pictures-141 step 4: the host's --mmproj + --vision-exe - the tower the vision fact is declared
        #  from, and the reader it runs in; Q9: the reader starts at the first encode, nothing is resident at
        #  load.  An mmproj without the reader is not named: the host's bind would refuse it.)
        cfg["mmproj"] = str(d / names["mmproj"])
        cfg["vision_exe"] = str(vision_exe)
    if devices is not None:
        cfg["devices"] = [int(x) for x in (devices if isinstance(devices, (list, tuple)) else [devices])]
    return cfg


def about() -> str:
    """The setup's model row for Muse Glimmer 1.5 30B (the family's line when GL1's engine ships and the family
    is registered; Q17: an extra model, never a host's, agent's or Hermes default).  The 12-22 menu's line: the
    six packs, the default pack reading pictures and video from its own mmproj (gl-pictures-141 step 4).  No
    speed claim: the G3 rows have not measured the family."""
    return (f"Meta's {NAME} - a dense 27.8B text model with a 1.8B vision tower, up to a 1M context - on "
            "Saguaro's model host, saguaro-model: the published GGUFs as offered - the first screen's INT4 Q4_K "
            "(Meta's trained recipe, the default), unsloth's UD-Q5_K_M and ggml-org's Q8_0, and beside them "
            "Q4_K_M, UD-Q5_K_XL and UD-Q6_K_XL under \"more published files\" - each pack the model + its "
            "DFlash-2 drafter, pinned by revision and sha256, never re-quantized; the default pack also carries "
            "the model's own mmproj, so it reads pictures and video (the reader the tower runs in is compiled "
            "by the setup). NVIDIA from Pascal 6.1 on (the Tesla P40 on its FP32 / DP4A "
            "kernels) and AMD, and on a Mac (Apple Silicon, Metal). On an M2 Max with 32 GB, INT4 Q4_K with its "
            "drafter used about 19 GiB of the Mac's memory, also with the 256K chat full, writing code at 44 and prose at 19 tokens/s on "
            "500-660-token prompts (54 on one short code answer) and reading prompts at 109-112 tokens/s. "
            "Tool calls, its ATEM thinking (the default xhigh). "
            "An extra model: never a default (Q17). " + catalog()["license"] + " (LICENSE + USAGE_POLICY.md "
            "next to the model).")


def entry(pack_name: str) -> dict:
    """The download entry the setup's offer_download reads for `pack_name` (the shape saguaro.py's hy4_entry
    builds): repo, revision, the files with their sizes and sha256, each file's source and source folder
    ("source_folders": the file's folder in its repo - the menu packs that draw their DFlash-2 drafter from
    unsloth's dflash/ subfolder, and file_url builds the download URL from it), download_gb, about.  Raises
    ValueError while the pack's pins are unfilled - the gate holds the pack until then (the message names what to
    fill, from where)."""
    files = pack_files(pack_name)
    held_files = [e for e in files if not pinned(e)]
    if held_files:
        repos = sorted({e["repo"] for e in held_files if e.get("repo")})
        raise ValueError(f"{pack_name}: the catalog's pins are not filled - "
                         f"{', '.join(e['role'] for e in held_files)} have no name, size or sha256 yet; fill them "
                         f"from the repo's tree at the pinned revision"
                         f"{(' (' + ', '.join(repos) + ')') if repos else ''} before the pack is offered "
                         f"(Q5: a published file, pinned, never re-quantized)")
    first = next(e for e in files if e["role"] == "model")
    m = {"about": about(), "format": "glimmer-gguf", "repo": first["repo"], "revision": first["revision"],
         "folder": "", "files": {}, "sha256": {}, "sources": {}, "source_folders": {}, "download_gb": 0.0,
         "license": catalog()["license"], "license_files": license_files(), "notice": notice()}
    for e in files:
        m["files"][e["name"]] = e["size"]
        m["sha256"][e["name"]] = e["sha256"]
        m["sources"][e["name"]] = (e["repo"], e["revision"])
        m["source_folders"][e["name"]] = (e.get("folder") or "").strip("/")
    m["download_gb"] = sum(m["files"].values()) / 1e9
    return m


def entry_default() -> dict:
    """The default pack's entry - the Q5 default every PC gets (entry(default_pack_name()): the model, its
    DFlash-2 drafter and the license files).  Raises ValueError while the pack's pins are unfilled - the gate
    holds the pack until then (the message names what to fill, from where)."""
    return entry(default_pack_name())


if __name__ == "__main__":
    import sys
    if "--table" in sys.argv:
        for h in hosts():
            f = fit(h)
            print(f"{h}: {f['weights_gib']} GiB a card on {len(f['cards'])} card(s) ({f['backend']}/{f['arch']})")
            print(f"    {f['said']}")
    else:
        cat = catalog()
        print(cat["repo"], "@" + cat["revision"], "-", cat["license"])
        print(f"default pack: {default_pack_name()}; first screen: {', '.join(first_screen())}")
        for pname in packs():
            print(f"{pname}: {main_gb(pname):.2f} GB main + {drafter_gb(pname):.2f} GB drafter; "
                  f"download {download_gb(pname):.2f} GB; gate holds: {', '.join(unpinned(pack_files(pname))) or 'none'}")
        for h in hosts():
            print(f"{h}: fit on record ({fit(h)['weights_gib']} GiB a card)")
        for repo_id, o in others().items():
            print(f"{repo_id}: {len(o.get('files') or {})} importable files @ {o['revision']}")
        for repo_id, o in held().items():
            print(f"{repo_id}: {len(o.get('files') or {})} held files (types the engine lacks / text only)")
        print(f"importable: {len(importable())} published files (--import-model matches them by size and sha256)")