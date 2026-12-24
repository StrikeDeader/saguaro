"""tools/nemochonk/setup.py - NemoChonk's setup side (PLAN-nc-n1-7-setup.md; ref/PLAN-nemochonk.md row N1.7;
the 12-22 quant menu, PLAN-nc-gl-quant-menu.md).

The family in the stock setup, written so it only needs the family's registered name (the gl1-6 pattern): the
catalog (tools/nemochonk/models.json) names the published files, the per-host offer, the fit figures and the
download notice; this module reads them and gates them.  The family is one, the geometries two - Nano
(NemoChonk-Nano-95B-A7B) and Flash (NemoChonk-Flash-422B-A24B) - so every function takes the model.  The 12-22
menu (PLAN-nc-gl-quant-menu.md): Nano carries the offer - the first screen's packs (the catalog's
"first_screen") plus "more published files" for the rest (first_screen() / more_packs() below) - and Flash is
not offered yet (its catalog section carries "offered": false until a REPORT shows Flash ran on our engine;
offered_models() filters it).  Files whose tensor types the engine does not support on the card sit in the
catalog's "held_types": held() below reads them, and neither packs() nor importable() offers them - the pins
wait on record.  UD-IQ3_XXS left the hold on 12-23 (PLAN-int-14w.md): nc-gl-quant-types merged, Q3_K is in
models/nemochonk/moe/moe_types.hpp's type_supported(), and its six Q3_K tensors are expert tensors - the MoE
path reads them on the card - so it is importable as published (the menu stays as it is).  UD-IQ2_XXS stays
held: its two IQ4_XS tensors are dense, and the card build's dense path (kernels/mm.cu's MmWeight /
nc_ops_gpu.cu) takes F32 / BF16 / Q8_0 only - wiring the GPU dense dispatcher to the MoE library is the
manager's open decision (REPORT-nc-gl-quant-types.md section 5).  No mmproj downloads: the model
host serves no pictures in this release, text only.  The engine is Saguaro's model host (saguaro-model, the
family's Model - models/nemochonk - registered in it, app/model_host/main.cpp); the fit is the host's
`--plan --json` (ENGINE below), the figures here are the published files' own, read from the GGUF headers
(ref/gguf-headers-nemochonk.md).  The family is registered (families/nemochonk.py, the model question): the
setup offers it (saguaro.py set_up_nemochonk, the config host_config() below writes).

The gate (Q2/Q11): every file offered for download is a published one, pinned by Hugging Face revision and
sha256 read from the HF API (the catalog's pins) - Saguaro makes no quant of its own, nothing here is
re-quantized.  pinned() below still holds any file whose name, exact size or sha256 is missing or malformed
(the house's published gate as tools/hy4/download.json's), so nothing unpinned is ever offered.

Per-host defaults are TODO markers until the G3 rows exist (PLAN-nc-n1-7-setup.md: the manager fills them);
default_for() returns the marker, is_default_filled() says when it is filled.

The licence (ref/PLAN-nemochonk.md section 2): notice() is the two lines the setup shows at download (the
Mistral 5 Ecosystem Open-Weight License; condition 2's MaaS / >$1B clause), and install_licenses() puts the
repo's LICENSE.mistral5 (the licence text as published) next to the model.

CPU only; no GPU, no engine, no card, no download.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG = Path(__file__).resolve().parent / "models.json"

FAMILY = "nemochonk"                                   # the family's registered name (the setup side needs nothing else)
LICENSE_FILE = "LICENSE.mistral5"                      # the repo's copy of the licence text, installed next to the model

SHA_RE = re.compile(r"^[0-9a-f]{64}$")
REV_RE = re.compile(r"^[0-9a-f]{40}$")


def catalog() -> dict:
    """The family's catalog (tools/nemochonk/models.json): the published files, the packs, the per-host offer,
    the pins."""
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def models() -> dict:
    """{model: section} - the two geometries (nano / flash)."""
    return {k: v for k, v in catalog()["models"].items() if not k.startswith("_")}


def offered_models() -> dict:
    """The geometries the setup offers (the catalog's "offered" flag, true unless said false).  The 12-22 menu
    (PLAN-nc-gl-quant-menu.md): Flash is not offered until a REPORT shows Flash ran on our engine - its data
    stays pinned in the catalog so it returns as published."""
    return {k: v for k, v in models().items() if v.get("offered", True)}


def held(name: str) -> dict:
    """The model's "held_types" - published files whose tensor types the engine does not support on the card yet
    (Nano's UD-IQ2_XXS: its two IQ4_XS tensors are dense, and the card build's dense path - kernels/mm.cu's
    MmWeight / nc_ops_gpu.cu - takes F32 / BF16 / Q8_0 only; IQ4_XS is in moe_types.hpp's type_supported() since
    nc-gl-quant-types merged and the CPU dense path reads it through moe::dense_mm, but the GPU dense dispatcher
    does not route it yet - the manager's open decision, REPORT-nc-gl-quant-types.md section 5.  UD-IQ3_XXS left
    this hold on 12-23 (PLAN-int-14w.md): its Q3_K tensors are expert tensors the MoE path reads on the card, so
    it is importable as published now; the menu stays as it is): {repo, revision, files: {path: [size, sha256]}}.
    The two Nano mmproj pins joined the hold on
    12-23 (REVIEW-RESULT F2; PLAN-int-14w.md: every mmproj stays held - the model host serves no pictures in
    this release, text only), pins byte-identical.  Neither offered nor importable while held - the engine would
    refuse the files at load; the pins stay on record for their return."""
    h = model(name).get("held_types") or {}
    return {k: v for k, v in h.items() if not k.startswith("_")}


def model(name: str) -> dict:
    """One geometry's catalog section; an unknown name is refused."""
    m = models().get(name)
    if m is None:
        raise KeyError(f"no model {name!r} in {CATALOG.name} (known: " + ", ".join(models()) + ")")
    return m


def packs(name: str) -> dict:
    """The model's downloadable packs (each: the model file(s) + the MTP head - no mmproj: the model host serves
    no pictures in this release, text only), every file pinned."""
    return {k: v for k, v in model(name)["packs"].items() if not k.startswith("_")}


def first_screen(name: str) -> list:
    """The packs the menu's first screen offers for `name`, in the menu's order (the catalog's "first_screen";
    PLAN-nc-gl-quant-menu.md's first screen).  Every other loadable pack stays reachable - the menu's last
    entry, "more published files" (more_packs())."""
    fs = model(name).get("first_screen")
    return [p for p in (fs or []) if p in packs(name)] or list(packs(name))[:3]


def more_packs(name: str) -> list:
    """The packs beside the first screen - "more published files": every other loadable pack of the menu."""
    fs = set(first_screen(name))
    return [p for p in packs(name) if p not in fs]


def pack(name: str, pack_name: str) -> dict:
    p = packs(name).get(pack_name)
    if p is None:
        raise KeyError(f"no pack {pack_name!r} for {name} in {CATALOG.name} (known: " + ", ".join(packs(name)) + ")")
    return p


def default_for(host: str, name: str) -> dict:
    """The host's default pack for `name` - a TODO marker until the G3 rows exist (the manager fills the
    catalog; PLAN-nc-n1-7-setup.md: \"Per-host defaults stay TODO markers until the G3 rows exist\").  The
    marker carries \"pack\": None; is_default_filled() says when a pack is set.  A host a decision already
    names (Paul's ud_iq2_xxs, Q12 revised - held 12-22 by PLAN-nc-gl-quant-menu.md, still held on 12-23: the
    file's two IQ4_XS tensors are dense and the card build's dense path does not read them yet, see held())
    carries it in \"named\", which is not the default's fill."""
    h = hosts(name).get(host)
    if h is None:
        raise KeyError(f"no host {host!r} for {name} in {CATALOG.name} (known: " + ", ".join(hosts(name)) + ")")
    return h["default"]


def is_default_filled(host: str, name: str) -> bool:
    return bool(default_for(host, name).get("pack"))


def hosts(name: str) -> dict:
    """{host: profile} - the hosts the per-host offer is judged on (mangonel / mortar / paul / mac) with the
    plan's section-6 figures and their TODO default markers."""
    return {k: v for k, v in model(name)["hosts"].items() if not k.startswith("_")}


def others(name: str) -> dict:
    """The model's \"others\" - the published files importable as published (Q2/Q11), per repo:
    {repo-key: {\"repo\", \"revision\", \"license\", \"files\": {path: [size, sha256]}}}.  Saguaro makes none of
    them and re-quantizes none; --import-model matches a local copy by size and sha256 (importable below)."""
    return {k: v for k, v in model(name)["others"].items() if not k.startswith("_")}


def pack_files(name: str, pack_name: str) -> list:
    """One pack's file entries as they are in the catalog (role, name, gb, size, sha256, repo, revision,
    folder)."""
    return list(pack(name, pack_name)["files"])


def offered_for(name: str) -> list:
    """The files the setup can offer for `name`: every pack's files (the candidate set - the per-host default
    picks one, TODO until G3) and the license entry.  Whether a file may be downloaded is pinned()'s."""
    files = [e for p in packs(name).values() for e in p["files"]]
    return files + license_entries()


def license_entries() -> list:
    """The repo's LICENSE.mistral5, installed next to the model at download (section 2): an entry of its own
    (role \"license\") - it comes from the repo, not from a download (nothing to match on; the house's LICENSE
    handling, as LICENSE.hy4-flash's)."""
    cat = catalog()
    return [{"role": "license", "name": f, "gb": None, "size": None, "sha256": None,
             "repo": None, "revision": None, "folder": ""} for f in cat["license_files"]]


def pinned(entry: dict) -> bool:
    """Whether a catalog file entry is pinned for download: its name, its exact size and its sha256 all there
    (the sha a 64-hex digest).  The gate (Q2/Q11): the setup offers and downloads a file only once pinned - the
    house's published gate, as tools/hy4/download.json's - so a file the tree has not pinned (name, size or
    sha256 null) is never offered.  The license file is exempt: it comes from the repo (the house's LICENSE
    handling)."""
    if entry.get("role") == "license":
        return True
    name, size, sha = entry.get("name"), entry.get("size"), entry.get("sha256")
    return bool(name) and isinstance(size, int) and size > 0 and isinstance(sha, str) and SHA_RE.match(sha) is not None


def unpinned(entries: list) -> list:
    """The entries the gate holds (not pinned()), by role - what the pins must fill before the pack downloads."""
    return [e["role"] for e in entries if not pinned(e)]


def downloadable(name: str, pack_name: str) -> list:
    """The files of `name`'s pack the gate lets through (pinned(); the license file always)."""
    return [e for e in pack_files(name, pack_name) if pinned(e)]


def download_gb(name: str, pack_name: str) -> float:
    """What `name`'s pack weighs in GB (1e9) - the download's size for the free-disk check, as the other
    models' (saguaro.py offer_download: m[\"download_gb\"])."""
    return sum(e["size"] for e in downloadable(name, pack_name) if e.get("size")) / 1e9


def main_gb(name: str, pack_name: str) -> float:
    """The pack's main file's size in GB (1e9) - the model file(s), the MTP head and the licence out: what the
    menu shows as the pack's size (PLAN-nc-gl-quant-menu.md 12-22: \"Sizes = main file\")."""
    return sum(e["size"] for e in pack_files(name, pack_name)
               if e["role"] == "model" and e.get("size")) / 1e9


def drafter_gb(name: str, pack_name: str) -> float:
    """The pack's drafter's size in GB (1e9) - the MTP head (role \"mtp\"): the menu shows it beside the main
    size (\"show the drafter's size beside it\", PLAN-nc-gl-quant-menu.md 12-22).  0.0 when the pack has none."""
    return sum(e["size"] for e in pack_files(name, pack_name)
               if e["role"] == "mtp" and e.get("size")) / 1e9


def importable(name: str) -> list:
    """Every published GGUF file --import-model can match a local copy against (Q2/Q11: importable as
    published, never re-quantized): the model's every pack file and every \"others\" file, each
    {\"name\", \"size\", \"sha256\", \"repo\", \"revision\"}.  The gate holds any file not pinned()."""
    keys = ("name", "size", "sha256", "repo", "revision")
    out = [{k: e[k] for k in keys} for p in packs(name).values() for e in p["files"] if pinned(e)]
    for o in others(name).values():
        for path, (size, sha) in (o.get("files") or {}).items():
            e = {"name": path, "size": size, "sha256": sha, "repo": o.get("repo"), "revision": o.get("revision")}
            if pinned(e):
                out.append({k: e[k] for k in keys})
    return out


def url(entry: dict) -> str:
    """The file's Hugging Face address at its pinned revision (the downloader's; saguaro.py file_url's shape)."""
    folder = (entry.get("folder") or "").strip("/")
    path = f"{folder}/{entry['name']}" if folder else entry["name"]
    return f"https://huggingface.co/{entry['repo']}/resolve/{entry['revision']}/{path}"


def notice() -> str:
    """The lines the setup shows at download (section 2): the Mistral 5 Ecosystem Open-Weight License applies
    and LICENSE.mistral5 is installed next to the model; condition 2's MaaS / >$1B commercial-licence clause."""
    return "\n".join(catalog()["notice"])


def license_files() -> list:
    """The files installed next to the model at download (section 2): the repo's LICENSE.mistral5."""
    return list(catalog()["license_files"])


def install_licenses(model_dir, src=None) -> list:
    """The licence file next to the model (section 2): the repo's LICENSE.mistral5 (the licence text as
    published, byte-identical to the model repos' LICENSE.md) copied into `model_dir`, the model's folder.
    The names installed."""
    d = Path(model_dir)
    d.mkdir(parents=True, exist_ok=True)
    source = Path(src) if src else ROOT / LICENSE_FILE
    if not source.is_file():
        return []
    dst = d / source.name
    if not dst.is_file() or dst.stat().st_size != source.stat().st_size:
        shutil.copyfile(source, dst)
    return [source.name]


def footprint(name: str, pack_name: str | None = None) -> dict:
    """A pack's (or the model's every pack's) footprint from the GGUF header numbers (ref/gguf-headers-nemochonk.md):
    the weights bytes a decode step's file carries, the experts' share, and the download size.  The engine's
    --plan --json (N1.1) is the fit authority once it ships; these are the published files' own.  A pack whose
    header figures are not on record in the worktree (the menu's UD-Q2_K_XL / UD-Q3_K_XL - the plan's 12-22
    read named their types, not their bytes) carries None for them rather than invented numbers."""
    if pack_name is not None:
        p = pack(name, pack_name)
        w, e = p.get("weights_bytes"), p.get("experts_bytes")
        return {pack_name: {"weights_bytes": w, "experts_bytes": e,
                            "weights_gib": round(w / 2**30, 2) if w else None,
                            "download_gb": round(sum(x["size"] for x in p["files"]) / 1e9, 2)}}
    return {k: v for pname in packs(name) for k, v in footprint(name, pname).items()}


def fit(host: str, name: str) -> dict:
    """The host's pre-engine fit for `name` (ref/PLAN-nemochonk.md section 6): the cards, the RAM, the backend
    and arch, the per-host reading, the packs' footprints and the state a conversation holds.  The default is
    the catalog's TODO marker until the G3 rows exist.  The engine's --plan --json (N1.1) is the fit authority
    once it ships - ENGINE's planner above."""
    h = hosts(name).get(host)
    if h is None:
        raise KeyError(f"no host {host!r} for {name} in {CATALOG.name} (known: " + ", ".join(hosts(name)) + ")")
    state = {k: v for k, v in model(name)["state"].items() if not k.startswith("_")}
    return {"host": host, "model": name, "cards": list(h["cards"]), "ram_gb": h["ram_gb"],
            "backend": h["backend"], "arch": h["arch"], "said": h["said"], "named": h.get("named"),
            "default": default_for(host, name), "packs": footprint(name), "state": state,
            "context_max": model(name)["context_max"], "planner": engine()["planner"]}


def engine() -> dict:
    """The family's engine (the catalog's): Saguaro's model host (saguaro-model), the family's Model registered
    in it (models/nemochonk); its --plan --json is the fit authority once it ships (as Qwen4's and QFN's are)."""
    return dict(catalog()["engine"])


def about(name: str) -> str:
    """The setup's model row for `name` (the family's row when the family is registered; saguaro.py's menu row
    covers the offered geometries).  No speed claim: the G3 rows have not measured the family (Ken Q1)."""
    m = model(name)
    if name == "nano":
        what = ("Mistral's NemoChonk Nano (a 95.2B-total / 6.7B-active MoE: 32 gated-delta mixers, 8 sparse "
                "attention layers, 28 latent MoE layers of 512 experts and a 1-layer MTP head, up to a 1M "
                "context; text only in this release - the model host serves no pictures)")
        offer = ("the published GGUFs as offered - the first screen's small Q2_K file and ggml-org's MXFP4 "
                 "primary, and beside them unsloth's UD-Q2_K_XL, UD-Q3_K_XL and UD-Q8_K_XL under \"more "
                 "published files\" - each pinned by revision and sha256, never re-quantized (Q2/Q11)")
    else:
        what = ("Mistral's NemoChonk Flash (a 422B-total / 24B-active MoE of the same family - 40 gated-delta "
                "mixers, 12 sparse attention layers, 36 latent MoE layers, up to a 1M context; only the "
                "four-card hosts can hold it, the rest only by SSD streaming)")
        offer = ("not offered in this release (PLAN-nc-gl-quant-menu.md: no REPORT shows Flash ran on our "
                 "engine yet; the published files stay pinned and return as published)")
    return (f"{what} on Saguaro's model host, saguaro-model: {offer}.  " + catalog()["license"] + " (" +
            LICENSE_FILE + " next to the model).")


DRAFT = 3                                   # the host's --draft with the MTP head: the draft chain's depth
                                            # (models/nemochonk/mtp/mtp.hpp's depth 3; the model's own
                                            # max_drafts - models/nemochonk/tests/model_test.cpp)


def host_config(model_dir, exe, geometry: str, files: dict, devices=None, *, parallel: int = 2,
                max_context: int | None = None) -> dict:
    """The config the model host serves NemoChonk from (serve/model_host.py's keys, as a Glimmer config's): the
    pack's first model file as the pack (the host reads the shards beside it), the MTP head as its second file
    (the host's --mtp: the family's drafter is the pack's own mtp file - named here, for the packs whose mtp is
    not mtp-<the pack's file name> beside it), the tokenizer and chat template read from the pack's own GGUF,
    the cards (absent: every visible one, the family's placement over them), the context and the conversations
    at once.  `files`: {role: file name} - the pack's (the catalog's; a sharded pack's "model" its first
    shard's).  With the MTP file the draft width is DRAFT.  The config's top-level "family" is the host's
    registered name ("nemochonk"); the installer record's is the server's - "mistral5", maya_quants.family_of's
    name for the family, with the geometry beside it."""
    d = Path(model_dir)
    names = {r: (v[0] if isinstance(v, (list, tuple)) and v else v) for r, v in (files or {}).items()}
    cfg = {"engine": "model-host", "exe": str(exe), "family": FAMILY,
           "model_name": model(geometry)["name"],
           "pack": str(d / names["model"]), "tokenizer": "gguf", "parallel": int(parallel),
           "max_context": int(max_context or model(geometry)["context_max"]),
           "installer": {"family": "mistral5", "nemochonk_geometry": geometry}}
    if names.get("mtp"):            # (the host's --draft defaults to 0: without the width the MTP head is idle)
        cfg["mtp_pack"] = str(d / names["mtp"])
        cfg["draft"] = DRAFT
    if devices is not None:
        cfg["devices"] = [int(x) for x in (devices if isinstance(devices, (list, tuple)) else [devices])]
    return cfg


def entry(name: str, pack_name: str) -> dict:
    """The download entry the setup's offer_download reads for `name`'s pack (the shape saguaro.py's hy4_entry
    builds): repo, revision, the files with their sizes and sha256, each file's source and source folder
    ("source_folders": the file's folder in its repo - the menu's UD-Q8_K_XL pack's two shards live under a
    subfolder, and file_url builds the download URL from it), download_gb, about.  Raises ValueError while the pack's pins are
    unfilled - the gate holds the pack until then (the message names what to fill, from where)."""
    files = pack_files(name, pack_name)
    held = [e for e in files if not pinned(e)]
    if held:
        repos = sorted({e["repo"] for e in held if e.get("repo")})
        raise ValueError(f"{name}/{pack_name}: the catalog's pins are not filled - "
                         f"{', '.join(e['role'] for e in held)} have no name, size or sha256 yet; fill them "
                         f"from the repo's tree at the pinned revision"
                         f"{(' (' + ', '.join(repos) + ')') if repos else ''} before the pack is offered "
                         f"(Q2/Q11: a published file, pinned, never re-quantized)")
    first = next(e for e in files if e["role"] == "model")
    m = {"about": about(name), "format": "nemochonk-gguf", "repo": first["repo"], "revision": first["revision"],
         "folder": "", "files": {}, "sha256": {}, "sources": {}, "source_folders": {}, "download_gb": 0.0,
         "license": catalog()["license"], "license_files": license_files(), "notice": notice()}
    for e in files:
        m["files"][e["name"]] = e["size"]
        m["sha256"][e["name"]] = e["sha256"]
        m["sources"][e["name"]] = (e["repo"], e["revision"])
        m["source_folders"][e["name"]] = (e.get("folder") or "").strip("/")
    m["download_gb"] = sum(m["files"].values()) / 1e9
    return m


if __name__ == "__main__":
    import sys
    if "--table" in sys.argv:
        for mname in models():
            for h in hosts(mname):
                f = fit(h, mname)
                print(f"{mname}/{h}: {len(f['cards'])} card(s) ({f['backend']}/{f['arch']}), {f['ram_gb']} GB RAM; "
                      f"default: {f['default'].get('pack') or 'TODO (G3)'}")
                print(f"    {f['said']}")
    else:
        cat = catalog()
        print(cat["family"], "-", cat["license"])
        for mname in models():
            for pname in packs(mname):
                off = pack_files(mname, pname)
                print(f"{mname}/{pname}: {len(off)} files, {download_gb(mname, pname):.2f} GB; "
                      f"gate holds: {', '.join(unpinned(off)) or 'none'}")
            print(f"  {mname}: defaults " + ", ".join(
                f"{h}={default_for(h, mname).get('pack') or 'TODO (G3)'}" for h in hosts(mname)) +
                f"; importable: {len(importable(mname))} published files "
                f"(--import-model matches them by size and sha256)")