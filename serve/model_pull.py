"""Downloading models from the Models page and the API (/api/pull).  Nothing here downloads or verifies a file
itself: the download is the setup's own (`saguaro.py --setup --model <id> --download-model --yes --plain --no-start`: curl
with resume, sha256 check, the pack, the config), run as a child process whose output is read for its progress line.
One download at a time."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import maya_quants as Q  # noqa: E402  (tools/) the quants the setup offers

from serve import models  # noqa: E402

# the setup's progress line: "12.3 / 96.5 GB (13%) · 40 MB/s · 4 files at once"
PROGRESS = re.compile(r"([\d.]+) / ([\d.]+) GB(?: \((\d+)%\))?(?: · ([\d.]+) MB/s)?")


def _add_to_path(p) -> None:
    """Put `p` at the front of sys.path once (O-C: trees()/_tree_leaf() run per request - a plain insert
    accumulated duplicates over the server's lifetime)."""
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)


def catalog(root: Path, glm_sizes: dict | None = None, cards: list | None = None, ram_gb: float | None = None) -> list:
    """The models the setup can download: [{"id" (the setup's --model id), "family", "name" (as users see it),
    "installed" (a config here runs it), "size_gb" (None when the setup tells it at its start)}].  Hy4-Flash's sizes
    and Inkling 2 Mini also say what they need and how they fit this PC's cards ("needs", "fit", "recommended":
    fit_notes; cards / ram_gb: this PC's, read here when not given)."""
    have = set()
    for p in models.config_paths(root):
        cfg = models.read(p)
        if isinstance(cfg.get("installer"), dict):
            have.add((Q.family_of(cfg), str(Q.config_key(cfg))))
    sizes = glm_sizes if glm_sizes is not None else _glm_sizes()
    out = []
    new = new_engine_sizes() if glm_sizes is None else {}   # (sizes given: a caller that reads no table)
    notes = fit_notes(*((cards, ram_gb or 0.0) if cards is not None else this_pc() if glm_sizes is None else ([], 0.0)))
    ling = None                                           # (saguaro.py, read once below if the table has a ling row)
    for fam, key, _tier, ident in Q.QUANTS:
        if fam == "hy4" and new and (fam, key) not in new:   # (a size the table does not publish: not offered)
            continue
        if fam == "ling":   # (Ling-3.2-air: a size is offered once its files are listed and pinned by
            if ling is None:                              #  tools/ling/download.json's commit - as new_engine_sizes
                _add_to_path(ROOT)                        #  below and the fit notes do; the setup is read once for
                import saguaro as ling                    #  the whole loop, not once a row, and never when the table
                                                        #  has no ling row at all; its engine builds, so its sizes are
                                                        #  offered (U84b's LING_PORT_PENDING gate is gone: L0))
            if not ling.ling_published(key):              # (a size the table does not publish yet: not offered)
                continue
            size = round(ling.ling_entry(key)["download_gb"], 1)
        else:
            size = new.get((fam, key)) if fam == "hy4" else sizes.get(key)
        out.append({"id": ident, "family": fam, "name": Q.shown(fam, key), "installed": (fam, key) in have,
                    "size_gb": size,
                    **(notes.get((fam, key)) or notes.get((fam, None)) or {})})
    pc_cards, pc_ram = (cards, ram_gb or 0.0) if cards is not None else this_pc() if glm_sizes is None else ([], 0.0)
    cf = qfn_quants().get(Q.CYBER_FROST_QUANT) or {}     # (CYBER-FROST on saguaro-qfn, under the id it always had)
    cf_row = {"id": "cyber-frost", "family": "qfn", "name": Q.shown("qfn", Q.CYBER_FROST_QUANT),
              "installed": ("qfn", Q.CYBER_FROST_QUANT) in have,   # (an old install too: family_of/config_key
              "size_gb": cf.get("size_gb"), **qfn_fit(cf, pc_cards, pc_ram)}   # read its config as this quant)
    cf_row["needs"] = ("CYBER-FROST-3.8, Blackfrost-AI's fine-tune of Qwen3.8-Flash-Next, on its own engine "
                       "saguaro-qfn: " + cf_row["needs"])
    out.append(cf_row)
    for key, entry in qfn_quants().items():              # (Qwen3.8-Flash-Next itself on saguaro-qfn: AMD)
        if key == Q.CYBER_FROST_QUANT:
            continue                                     # (listed above as "cyber-frost")
        out.append({"id": Q.qfn_setup_id(key), "family": "qfn", "name": Q.shown("qfn", key),
                    "installed": ("qfn", key) in have, "size_gb": entry["size_gb"], **qfn_fit(entry, pc_cards, pc_ram)})
    for key in Q.IK2_QUANTS:                           # (unsloth's UD-Q4_K_XL, then Strata's packs)
        if key != Q.IK2_QUANT and new and ("ik2", key) not in new:   # (a pack the table does not publish)
            continue
        out.append({"id": Q.ik2_setup_id(key), "family": "ik2", "name": Q.shown("ik2", key),
                    "installed": ("ik2", key) in have, "size_gb": new.get(("ik2", key)),
                    **(notes.get(("ik2", None)) or {}), **(notes.get(("ik2", key)) or {})})
    return out


def new_engine_sizes() -> dict:
    """{(family, key): GB to download} for Hy4-Flash's published sizes (trunk, n-gram table, mmproj) and Inkling 2
    Mini (its GGUF and mmproj), from the setup's own tables."""
    try:
        _add_to_path(ROOT)
        import saguaro as maya                                    # (nothing runs on import)
        out = {("hy4", k): round(maya.hy4_entry(k)["download_gb"], 1) for k in maya.HY4_QUANTS if maya.hy4_published(k)}
        vision = maya.ik2_vision_model()
        for k in Q.IK2_QUANTS:                                    # (each with the pictures' mmproj)
            if maya.ik2_published(k):
                out[("ik2", k)] = round(maya.ik2_entry(k)["download_gb"] + (vision["download_gb"] if vision else 0), 1)
        return out
    except (Exception, SystemExit):  # noqa: BLE001 - a damaged table: the setup says so when the model is picked
        return {}


def qfn_quants() -> dict:
    """{quant: {"size_gb", "needs": {vram_gb, ram_gb}, "measured"}} of Qwen3.8-Flash-Next's files (tools/qfn/download.json);
    {} for a damaged table (the setup says so when the model is picked)."""
    try:
        man = json.loads((ROOT / "tools" / "qfn" / "download.json").read_text(encoding="utf-8"))
        return {k: {"size_gb": round(sum(v[0] for v in q["files"].values()) / 1e9, 1), "needs": q.get("needs") or {},
                    "measured": q.get("measured")} for k, q in man["quants"].items()}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def qfn_fit(entry: dict, cards: list, ram_gb: float) -> dict:
    """What Qwen3.8-Flash-Next on saguaro-qfn needs and whether this PC's first AMD GPU and RAM give it ("needs", "fit")."""
    n = entry.get("needs") or {}
    out = {"needs": "Linux, one AMD RDNA 3 / 4 GPU (measured on an "
                    "RX 9070 XT (gfx1201) with 96 GB of RAM" + ("" if entry.get("measured") else "; this quant not measured yet") + ") - smaller cards "
                    "and less RAM run it too, slowly (only a PC that cannot hold the model at all is refused); on "
                    "NVIDIA it is set up by hand"}
    amd = [g for g in cards if str(g.get("arch", "")).startswith("gfx")]
    if not cards:
        return out
    if not amd:
        out["fit"] = "This PC: the setup offers it on AMD GPUs only"
    elif float(amd[0].get("vram_gb") or 0) < float(n.get("vram_gb") or 0):
        # (v1.2.1-B nit: the measured box, not a requirement - v1.2.1-B made these numbers the slow zone)
        out["fit"] = (f"This PC: its GPU has {float(amd[0].get('vram_gb') or 0):.0f} GB - the layout was measured "
                      "on 16 GB cards; a smaller card runs it too, slowly")
    elif ram_gb < float(n.get("ram_gb") or 0):
        out["fit"] = (f"This PC: {ram_gb:.0f} GB of RAM - the layout was measured on about 96 GB; less RAM runs "
                      "it too, slowly")
    else:
        out["fit"] = "This PC: fits (the GPU holds the most-used experts, RAM the next ones, the SSD the rest)"
    return out


_pc: dict = {}


def this_pc() -> tuple:
    """(this PC's NVIDIA cards as the setup reads them, its RAM in GB); ([], 0.0) where they cannot be read.  Asked
    once a minute."""
    if _pc and time.time() - _pc["at"] < 60:
        return _pc["cards"], _pc["ram"]
    cards, ram = _read_pc()
    _pc.update(at=time.time(), cards=cards, ram=ram)
    return cards, ram


def _read_pc() -> tuple:
    try:
        import setup as SU
        cards = [g for g in SU.gpus() or [] if g.get("vram_gb")]
    except Exception:  # noqa: BLE001 - no NVIDIA tools here
        cards = []
    if not cards:                                  # (AMD: the KFD topology's GPUs, "vendor": "amd")
        try:
            import setup as SU
            cards = [g for g in SU.amd_gpus() or [] if g.get("vram_gb")]
        except Exception:  # noqa: BLE001 - no amdgpu driver here
            cards = []
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30   # (as the setup counts it)
    except (ValueError, OSError, AttributeError):
        ram = 0.0
    return cards, ram


def fit_notes(cards: list, ram_gb: float) -> dict:
    """What Hy4-Flash and Inkling 2 Mini need and how they fit these cards (families/hy4.py, families/ik2.py - the
    setup's own rules, the family descriptors' fit sections): {(family, key or None): {"needs", "fit",
    "recommended"}}.  "fit" is "" where no card was read."""
    _add_to_path(ROOT)            # (the families/ descriptors at the root)
    from families import hy4 as HY4F
    from families import ik2 as IK2F
    out = {("hy4", None): {"needs": "Made for four 16 GB NVIDIA cards (Linux), but its engine builds for AMD (HIP) "
                                    "too; Maya-S takes about 68 GB of VRAM and RAM together. One conversation at a time.",
                           "fit": "", "recommended": False},
           ("ik2", None): {"needs": "Linux: one or two NVIDIA cards with 8 GB or more (V100 / Tesla T4 / RTX 20 and "
                                    "newer; Pascal - a Tesla P40 - on the FP32 kernels of its own), or one AMD RDNA 3 / 4 GPU with 12 GB or more; the experts a card does not "
                                    "hold stay in RAM (the offload path). Made for one or two 16 GB cards. A Mac with Apple Silicon and 32 GB "
                                    "or more runs UD-Q4_K_XL on its GPU (Metal).", "fit": "",
                           "recommended": False}}
    if not cards:
        return out
    amd = any(g.get("vendor") == "amd" for g in cards)
    if amd:                                        # (the setup's AMD choice: one RDNA 3 / 4 GPU of 12 GB or more)
        cards = [g for g in cards if str(g.get("arch") or "").startswith(IK2F.AMD_ARCHS)] or cards
        cards = sorted(cards, key=lambda g: -float(g.get("vram_gb") or 0))[:1]
    vram = sum(float(g.get("vram_gb") or 0) for g in cards)
    small = all(float(g.get("vram_gb") or 0) < 24 for g in cards)
    ik2 = out[("ik2", None)]
    if amd:
        why = IK2F.unsupported("hip", 0, cards, ram_gb)
        lay = None if why else IK2F.amd_layout(cards[0])
    else:
        lay = IK2F.layout(cards)
        why = IK2F.unsupported("cuda", 0, cards, ram_gb)
    if lay is None or why:
        ik2["fit"] = "This PC: " + (why or "no card runs it")
    else:
        ik2["fit"] = f"This PC: {lay['said']}" + (f" - {IK2F.speeds(lay)}" if IK2F.speeds(lay) else "")
        ik2["recommended"] = small and len(cards) <= 2
        try:   # (each file set: how it fits; the one the setup would pick recommended)
            _add_to_path(ROOT)
            import saguaro as maya
            rec = maya.ik2_recommend(cards, amd)
            for k in Q.IK2_QUANTS:
                if not maya.ik2_published(k):
                    continue
                ex = maya.ik2_entry(k)["experts_gib"]
                lk = IK2F.amd_layout(cards[0], ex) if amd else IK2F.layout(cards, experts_gib=ex)
                out[("ik2", k)] = {"recommended": ik2["recommended"] and k == rec}
                if k != Q.IK2_QUANT and lk:   # (UD-Q4_K_XL keeps the general line: its speeds were measured with it)
                    out[("ik2", k)]["fit"] = f"This PC: {lk['said']}"
        except (Exception, SystemExit):  # noqa: BLE001 - the general line stays
            pass
    group = HY4F.equal_group(cards) if len(cards) >= HY4F.T4_GROUP and not amd else []
    hy4 = out[("hy4", None)]
    if amd:
        hy4["fit"] = ("This PC: Hy4-Flash runs on AMD (HIP): measured on an RX 9070 XT, Maya-S IQ2_S - "
                      "17.3 tok/s writing, 445 tok/s reading (the engine's own card split, a 32K context)") + (
            "; Inkling 2 Mini is the model for this PC" if ik2["recommended"] else "")
    elif group and small:
        said = "four equal cards: tensor parallel over them"
        hy4["fit"] = "This PC: " + said + (" (not enough VRAM and RAM for Maya-S)" if vram + ram_gb < 68 else "")
        out[("hy4", "maya-s")] = {**hy4, "fit": f"This PC: {said} - about 32 tok/s writing, 590 tok/s reading a "
                                                "prompt (measured on 4x Tesla T4, GPU clocks locked)",
                                  "recommended": vram + ram_gb >= 68}
    else:
        hy4["fit"] = (f"This PC: {len(cards)} card{'s' if len(cards) != 1 else ''} - it runs with most experts on the "
                      "CPU (not measured)" + ("; Inkling 2 Mini is the model for this PC" if ik2["recommended"] else ""))
    return out


def _glm_sizes() -> dict:
    try:
        _add_to_path(ROOT)
        import saguaro as maya                                    # (the setup's own table; nothing runs on import)
        return {k: m.get("download_gb") for k, m in maya.MODELS.items()}
    except Exception:  # noqa: BLE001 - a size is a nicety
        return {}


def setup_command(model_id: str, cfg: dict | None, quant: str | None = None) -> list:
    """The setup run that downloads `model_id` the way this install was set up (its models folder and backend).
    `quant`: a tree leaf (--quant <leaf>) - the setup's own routing (quant_option): a leaf the family flow packs
    is set as that flow's quant, a published file it does not pack is downloaded with its companions (PLAN
    item 1's --quant form)."""
    inst = (cfg or {}).get("installer") or {}
    cmd = [sys.executable, str(ROOT / "saguaro.py"), "--setup", "--model", model_id, "--download-model", "--yes",
           "--plain", "--no-start"]
    if quant:
        cmd += ["--quant", quant]
    if inst.get("models_dir"):
        cmd += ["--models-dir", str(inst["models_dir"])]
    if (cfg or {}).get("backend") in ("hip", "metal", "intel"):
        cmd += ["--backend", cfg["backend"]]
    return cmd


# The setup's --model name each tree's leaves pull with (maya_quants' resolve takes them; GLM's leaf IS a MODELS
# key, so its tree names no family - the leaf names the model).  NemoChonk's tree is Nano's catalog (its files'
# names carry the geometry); Flash is not offered in this release.
TREE_PULL_MODELS = {
    "glm": None,
    "ds4-1017": "DeepSeek-V4.1-Flash-1017",
    "ds4-1214": "DeepSeek-V4.1-Flash-1214",
    "mm3": "MiniMax-M3.1-Flash",
    "qfn": "Qwen3.8-Flash-Next",
    "qwen4": "qwen4",
    "ik2": "Inkling-2-Mini",
    "glimmer": "Muse-Glimmer-1.5-30B",
    "nemochonk": "nemochonk-nano",
}


def trees(cards: list | None = None, ram_gb: float | None = None, backend: str | None = None) -> list:
    """The file trees of the Models page's download list (REVIEW-RESULT F1's serve half: catalog() returns flat
    flow-quant entries; the tree is the front picks + the maker branches + the catalog-only leaves, with their
    states).  One payload per tree family: {"id" (the tree's model id), "model" (the setup's --model name its
    leaves pull with), "name", "rec" (the recommendation for this PC - the tree's own mark, the flow's rule),
    "front" (the curated picks, the recommendation first) and "branches" (every file of every quant maker)}.
    Each leaf: {"leaf", "shown", "gb", "maker", "kind" ("own" / "alias" / "catalog"), "state", "why", "note",
    "selectable", "pull"} - "pull" is the {"model", "quant"} a selectable leaf takes through /api/pull, None
    for one the engine cannot run here ("not supported yet": listed, never downloadable).  cards / ram_gb:
    this PC's, read here when not given; backend: the config's (the states are per backend)."""
    try:
        _add_to_path(ROOT / "tools")
        import quant_tree as QT
    except ImportError:                                    # (no tree module: the flat rows stand alone)
        return []
    try:
        _add_to_path(ROOT)
        import saguaro as maya                             # (nothing runs on import; tree_rec reads its own rules)
    except Exception:  # noqa: BLE001 - a damaged setup: the table's rec stands
        maya = None
    pc_cards, pc_ram = (cards, ram_gb or 0.0) if cards is not None else this_pc()
    backend = backend or "cuda"
    pc = {"vram_gb": sum(float(g.get("vram_gb") or 0) for g in pc_cards), "ram_gb": pc_ram, "backend": backend}

    def leaf_row(f, pull_model: str | None) -> dict:
        return {"leaf": f.leaf, "shown": f.shown, "gb": f.gb, "maker": f.maker, "kind": f.kind,
                "state": f.state, "why": f.why, "note": f.note, "selectable": f.selectable,
                "pull": {"model": pull_model or f.leaf, "quant": f.leaf} if f.selectable else None}

    out = []
    for model_id in QT.CATALOGS:
        pull_model = TREE_PULL_MODELS.get(model_id, model_id)
        rec = None
        if maya is not None:
            try:
                import types as _types
                rec = maya.tree_rec(_types.SimpleNamespace(backend=backend), model_id, pc, cards=pc_cards)
            except Exception:  # noqa: BLE001 - no cards read, a damaged catalog: the table's rec stands
                rec = None
        tree = QT.build(model_id, pc, backend, rec=rec)
        if tree is None:
            continue
        out.append({"id": model_id, "model": pull_model, "name": tree.name, "rec": tree.rec_leaf,
                    "front": [leaf_row(f, pull_model) for f in tree.front],
                    "branches": [{"maker": b.maker, "files": [leaf_row(f, pull_model) for f in b.files]}
                                 for b in tree.branches]})
    return out


class Pull:
    """One download: its child process, the last progress and the last lines of the setup's output."""

    def __init__(self, model_id: str, command: list, cwd: Path = ROOT):
        self.id = model_id
        self.started = time.time()
        self.state = "starting"                        # starting, downloading, success, error, cancelled
        self.completed = self.total = 0
        self.speed = None
        self.error = None
        self.log: list = []
        self._lock = threading.Lock()
        self.proc = subprocess.Popen(command, cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        threading.Thread(target=self._read, daemon=True).start()

    def _line(self, text: str):
        text = text.strip()
        if not text:
            return
        m = PROGRESS.search(text)
        with self._lock:
            if m:
                self.state = "downloading"
                self.completed, self.total = int(float(m.group(1)) * 1e9), int(float(m.group(2)) * 1e9)
                self.speed = float(m.group(4)) * 1e6 if m.group(4) else None
            else:
                self.log = (self.log + [text])[-40:]

    def _read(self):
        buf = b""
        while True:
            b = self.proc.stdout.read(1)               # (the setup rewrites its progress line with \r)
            if not b:
                break
            if b in (b"\r", b"\n"):
                self._line(buf.decode("utf-8", "replace"))
                buf = b""
            else:
                buf += b
        self._line(buf.decode("utf-8", "replace"))
        rc = self.proc.wait()
        with self._lock:
            if self.state == "cancelled":
                return
            if rc == 0:
                self.state = "success"
            else:
                self.state = "error"
                self.error = next((ln for ln in reversed(self.log) if ln.strip()), f"the setup stopped (code {rc})")

    def cancel(self):
        with self._lock:
            if self.state in ("success", "error", "cancelled"):
                return
            self.state = "cancelled"
        self.proc.terminate()

    def snapshot(self) -> dict:
        with self._lock:
            pct = int(100 * self.completed / self.total) if self.total else None
            return {"model": self.id, "state": self.state, "completed": self.completed, "total": self.total,
                    "percent": pct, "bytes_per_s": self.speed, "error": self.error, "started": self.started,
                    "message": self.log[-1] if self.log else "", "log": list(self.log[-12:])}

    def active(self) -> bool:
        return self.state in ("starting", "downloading")


class Puller:
    """The server's one download slot."""

    def __init__(self, root: Path, command=None):
        self.root = Path(root)
        self.command = command                         # tests: a function (model_id, cfg, quant=None) -> argv
        self.current: Pull | None = None
        self._lock = threading.Lock()

    def start(self, ident: str, cfg: dict | None, quant: str | None = None) -> Pull:
        ident = str(ident or "").strip().lower()
        if quant:
            pull_id, model_arg, quant_arg = self._tree_leaf(ident, str(quant))
        else:
            ident = ident.removesuffix(":latest")
            known = {c["id"] for c in catalog(self.root, {})}
            if ident not in known:
                raise ValueError(f"{ident!r} is not in Saguaro's catalog (GET /api/catalog lists the ids)")
            pull_id, model_arg, quant_arg = ident, ident, None
        with self._lock:
            if self.current is not None and self.current.active():
                raise ValueError(f"{self.current.id} is downloading; wait for it or cancel it")
            self.current = Pull(pull_id, (self.command or setup_command)(model_arg, cfg, quant_arg))
            return self.current

    def _tree_leaf(self, ident: str, quant: str) -> tuple:
        """A tree leaf's pull (REVIEW-RESULT F1's serve half): (the pull's id "<model>:<leaf>", the setup's
        --model name, the resolved leaf).  The family is named by ident (its tree's "model", or - GLM, whose
        leaf IS a MODELS key - by the leaf itself); the leaf must resolve in that family's tree and be
        selectable - a leaf the engine cannot run here is "not supported yet": listed, never downloadable."""
        _add_to_path(ROOT / "tools")
        import quant_tree as QT
        tree = None
        for t in trees():
            model = (t["model"] or "").lower()
            if model and model == ident:
                tree = t
                break
            if not model and ident in {f["leaf"].lower() for f in t["front"]} | \
                    {f["leaf"].lower() for b in t["branches"] for f in b["files"]}:
                tree = t
                break                                            # (GLM: the leaf names the model)
        if tree is None:
            raise ValueError(f"{ident!r} is not a tree family of Saguaro's catalog "
                             "(GET /api/catalog lists the trees and their files)")
        leaf = QT.resolve(tree["id"], quant)
        if leaf is None:
            raise ValueError(f"{quant!r} is not a file of {tree['id']}'s tree")
        row = next((r for r in tree["front"] if r["leaf"] == leaf), None) or \
            next((r for b in tree["branches"] for r in b["files"] if r["leaf"] == leaf), None)
        if row is None or not row["selectable"]:
            raise ValueError(f"{leaf}: {(row or {}).get('why') or (row or {}).get('state') or 'not offered here'}")
        return f"{ident}:{leaf}", ident, leaf

    def snapshot(self) -> dict | None:
        return self.current.snapshot() if self.current is not None else None

    def busy(self) -> bool:
        return self.current is not None and self.current.active()

    def cancel(self) -> bool:
        if self.busy():
            self.current.cancel()
            return True
        return False


def ndjson_events(pull: Pull, poll: float = 1.0):
    """The /api/pull stream for `pull`: {"status": ...} lines, with total / completed while it downloads, then
    "success" (or an {"error": ...} line)."""
    yield {"status": "pulling " + pull.id}
    last = None
    while True:
        s = pull.snapshot()
        if s["state"] == "downloading" and s["total"]:
            ev = {"status": f"downloading {pull.id}", "digest": pull.id, "total": s["total"], "completed": s["completed"]}
        elif s["state"] in ("starting", "downloading"):
            ev = {"status": s["message"] or "preparing"}
        elif s["state"] == "success":
            if s["total"]:                              # (a fast one finishes between two polls: the full bar anyway)
                yield {"status": f"downloading {pull.id}", "digest": pull.id, "total": s["total"], "completed": s["total"]}
            yield {"status": "verifying sha256 digest"}
            yield {"status": "success"}
            return
        else:
            yield {"error": s["error"] or s["state"]}
            return
        if ev != last:
            yield ev
            last = ev
        time.sleep(poll)
