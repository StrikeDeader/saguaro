"""tools/setup_preview.py - `--setup --preview` (PLAN-setup-preview-141): the setup's own screens, asked from the
first question to the last, with every action said instead of done - "would download X (N GB) ...", "would write ...",
"would build ..." - and nothing written outside a temporary folder the preview removes when it ends: no config, no
download, no build, no service, no unload of a running model, no change to an installed model or stamp.

The screens are the setup's own code paths, not copies: choose()/ask()/_menu_screen and the TUI (tools/setup_tui.py)
run as they always do - this module only wraps choose()/ask() to record the answers, and replaces the setup's action
primitives (the downloads, the builds, the pack builders, the config's write location, the start) with versions that
say what the setup would do.  The config the setup would write is really written - into the temporary folder - so the
summary at the end can show it; the folder is removed with the preview.

`--preview-pc NAME` picks pretend hardware instead of this machine's (the PCS table below - the one table, also used
by tools/test_setup_preview.py); `--preview --all-text` prints every model's menu text for the chosen PC without
asking, for reading and for tests.

CPU only: no GPU, no engine, no download, no service.  Nothing here runs a compiler or a model.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import preview_guard  # noqa: E402

# ------------------------------------------------------------------------------------------------ the pretend PCs
# The one table of pretend hardware (--preview-pc NAME; `--preview-pc list` shows it; the tests read it too).
# Each entry: said (the line the preview shows), backend, cards (NVIDIA: {"arch": compute capability, "vram_gb",
# "name"}; AMD: {"arch": the gfx name, "vram_gb", "name"}), ram_gb, and platform ("linux" or "mac" - Windows paths
# are reached by the tests' own fakes, patching maya.WIN as the suite has always done).
def _cuda(index: int, name: str, arch: str, vram: float) -> dict:
    """One pretend NVIDIA card, in the shape S.gpus() returns (nvidia-smi's fields)."""
    return {"index": index, "name": name, "vram_gb": vram, "arch": arch, "driver": "580.82.09",
            "pci": f"0000:0{index + 1}:00.0", "unified_memory": False, "display": False}


def _amd(index: int, name: str, arch: str, vram: float) -> dict:
    """One pretend AMD card, in the shape S.amd_gpus() returns (the KFD topology's fields)."""
    return {"index": index, "name": name, "vram_gb": vram, "arch": arch, "driver": "amdgpu", "vendor": "amd",
            "display": False, "unified_memory": False}


PCS = {
    "1x16gb": {"said": "1x 16 GB (NVIDIA, e.g. an RTX 4060 Ti / V100-class card of 16 GB)",
               "backend": "cuda", "platform": "linux", "ram_gb": 32.0,
               "cards": [_cuda(0, "NVIDIA GeForce RTX 4060 Ti", "86", 16.0)]},
    "1x24gb": {"said": "1x 24 GB (NVIDIA, e.g. an RTX 3090 / 4090)",
               "backend": "cuda", "platform": "linux", "ram_gb": 64.0,
               "cards": [_cuda(0, "NVIDIA GeForce RTX 4090", "89", 24.0)]},
    "2x24gb-p40": {"said": "2x Tesla P40 (24 GB each)",
                   "backend": "cuda", "platform": "linux", "ram_gb": 64.0,
                   "cards": [_cuda(0, "Tesla P40", "61", 24.0), _cuda(1, "Tesla P40", "61", 24.0)]},
    "4x-t4": {"said": "4x Tesla T4 (16 GB each, the measured 4-card layout)",
               "backend": "cuda", "platform": "linux", "ram_gb": 128.0,
               "cards": [_cuda(i, "Tesla T4", "75", 15.8) for i in range(4)]},
    "1x-t40": {"said": "1x Tesla T40 (24 GB, sm_75)",
               "backend": "cuda", "platform": "linux", "ram_gb": 64.0,
               "cards": [_cuda(0, "Tesla T40", "75", 23.6)]},
    "2x-t40": {"said": "2x Tesla T40 (24 GB each)",
               "backend": "cuda", "platform": "linux", "ram_gb": 128.0,
               "cards": [_cuda(i, "Tesla T40", "75", 23.6) for i in range(2)]},
    "4x-t40": {"said": "4x Tesla T40 (24 GB each)",
               "backend": "cuda", "platform": "linux", "ram_gb": 256.0,
               "cards": [_cuda(i, "Tesla T40", "75", 23.6) for i in range(4)]},
    "1x-2080ti-11gb": {"said": "1x RTX 2080 Ti (11 GB, sm_75)",
                       "backend": "cuda", "platform": "linux", "ram_gb": 32.0,
                       "cards": [_cuda(0, "NVIDIA GeForce RTX 2080 Ti", "75", 11.0)]},
    "2x-2080ti-11gb": {"said": "2x RTX 2080 Ti (11 GB each, sm_75)",
                       "backend": "cuda", "platform": "linux", "ram_gb": 64.0,
                       "cards": [_cuda(i, "NVIDIA GeForce RTX 2080 Ti", "75", 11.0) for i in range(2)]},
    "4x-2080ti-11gb": {"said": "4x RTX 2080 Ti (11 GB each, sm_75)",
                       "backend": "cuda", "platform": "linux", "ram_gb": 128.0,
                       "cards": [_cuda(i, "NVIDIA GeForce RTX 2080 Ti", "75", 11.0) for i in range(4)]},
    "1x-2080ti-22gb": {"said": "1x RTX 2080 Ti (22 GB, sm_75)",
                       "backend": "cuda", "platform": "linux", "ram_gb": 32.0,
                       "cards": [_cuda(0, "NVIDIA GeForce RTX 2080 Ti", "75", 22.0)]},
    "4x-2080ti-22gb": {"said": "4x RTX 2080 Ti (22 GB each, sm_75)",
                       "backend": "cuda", "platform": "linux", "ram_gb": 128.0,
                       "cards": [_cuda(i, "NVIDIA GeForce RTX 2080 Ti", "75", 22.0) for i in range(4)]},
    "1x-2080-8gb": {"said": "1x RTX 2080 (8 GB, sm_75)",
                    "backend": "cuda", "platform": "linux", "ram_gb": 32.0,
                    "cards": [_cuda(0, "NVIDIA GeForce RTX 2080", "75", 8.0)]},
    "1x-gtx1660-6gb": {"said": "1x GTX 1660 (6 GB, sm_75, Turing without tensor cores)",
                       "backend": "cuda", "platform": "linux", "ram_gb": 32.0,
                       "cards": [_cuda(0, "NVIDIA GeForce GTX 1660", "75", 6.0)]},
    "9070xt-96gb": {"said": "1x RX 9070 XT (16 GB) + 96 GB RAM (AMD, ROCm 7)",
                    "backend": "hip", "platform": "linux", "ram_gb": 96.0,
                    "cards": [_amd(0, "AMD Radeon RX 9070 XT", "gfx1201", 16.0)]},
    "mac-48gb": {"said": "a Mac with 48 GB (Apple Silicon, unified memory)",
                 "backend": "metal", "platform": "mac", "ram_gb": 48.0, "cards": []},
}


def _maya():
    """The saguaro module this preview patches: `saguaro` when imported (the tests'), `__main__` when the CLI runs
    saguaro.py itself - one module either way, never a second copy of the 17k-line file."""
    m = sys.modules.get("saguaro")
    return m if m is not None else sys.modules["__main__"]


def pc_table_text() -> str:
    """The --preview-pc list line per pretend PC: the name, what it stands for, and the fit the setup would work out."""
    lines = ["the pretend hardware --preview-pc takes (the same table the tests read):"]
    for name, spec in PCS.items():
        cards = ", ".join(f"{c['name']}" for c in spec["cards"]) or "the Mac's one GPU"
        lines.append(f"  {name:14s} {spec['said']}")
        lines.append(f"  {'':14s} backend {spec['backend']}; {cards}; {spec['ram_gb']:g} GB of RAM")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ the GGUF stubs
# A "downloaded" file the preview makes so the setup's own checks (a file whole by its tensor directory, a size
# against the manifest) pass without a byte of the model: a real, minimal GGUF v3 - the header and the KV section
# only, no tensors - padded with zeros to the published size.  gguf_reader reads it; nothing else does (the pack
# builders, the tokenizer exports and the engines are the steps that would read the weights, and those are said,
# not run).
ARCH_BY_HINT = (("GLM-5.3-Flash", "glm5-next"), ("DeepSeek", "deepseek41"), ("ERNIE", "deepseek41"),
                ("Qwen4", "qwen4exp"), ("Qwen3.8", "qwen4exp"), ("Qwen", "qwen4exp"), ("Inkling", "inkling2"),
                ("Hy4", "hy_v4_flash"), ("MiniMax", "minimax_m3"), ("NemoChonk", "mistral5"),
                ("Glimmer", "glimmer"))


def stub_arch(path: Path) -> str:
    for hint, arch in ARCH_BY_HINT:
        if hint.lower() in str(path).lower():
            return arch
    return "llama"


def _gguf_stub_bytes(arch: str, name: str) -> bytes:
    """A minimal whole GGUF v3 - the header and the KV section only, no tensors: the preview's stand-in for a
    downloaded model file, which gguf_reader reads whole (the architecture the flows check for, the file's name).
    Written here by hand: the preview must not need the packages its own step 3 would install (numpy and the rest
    come with the engine's tools; a preview run has them not yet)."""
    import struct

    def kv(key: str, type_id: int, value: bytes) -> bytes:
        kb = key.encode("utf-8")
        return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", type_id) + value

    def s(val: str) -> bytes:
        b = val.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    meta = [("general.architecture", 8, s(arch)), ("general.name", 8, s(name)),
            ("general.file_type", 4, struct.pack("<I", 16))]
    body = bytearray(struct.pack("<I", 0x46554747))       # (the "GGUF" magic)
    body += struct.pack("<I", 3)                          # (GGUF v3, the reader's)
    body += struct.pack("<Q", 0)                          # (no tensors)
    body += struct.pack("<Q", len(meta))
    for key, type_id, value in meta:
        body += kv(key, type_id, value)
    return bytes(body)


def make_stub(path: Path, size: int = 0, arch: str | None = None) -> None:
    """The preview's stand-in for a downloaded file at `path`: a minimal whole GGUF (padded to `size` when the
    published size is known), or an empty file of `size` bytes for anything that is not a GGUF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gguf":
        path.write_bytes(_gguf_stub_bytes(arch or stub_arch(path), path.stem))
    else:
        path.write_bytes(b"")
    if size and size > path.stat().st_size:
        with open(path, "ab") as f:
            f.truncate(size)


# ------------------------------------------------------------------------------------------------ the preview run
class Preview:
    """One --preview run: the temporary folder, the recorded answers and would-do lines, and the patches that keep
    the setup's actions from happening.  start() installs them, stop() takes them out and removes the folder."""

    def __init__(self, a, pc_name: str | None = None):
        self.a = a
        self.pc_name = pc_name
        self.pc = PCS.get(pc_name) if pc_name else None
        self.root = ROOT / "scratch" / f"preview-{os.getpid()}-{time.time_ns()}"
        self.actions: list[tuple[str, str]] = []      # (download / write / build / install / start / ..., the line)
        self.answers: list[tuple[str, str, str | None]] = []   # (the question, the answer taken, the row's note)
        self._old: list = []
        self._env_old: dict = {}
        self.cfg_path: Path | None = None
        self.guard = preview_guard.Guard(self.root)
        self.mirror = None

    # ---- the patches
    def _p(self, obj, name, value) -> None:
        self._old.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def _said(self, name: str, said: bool = True) -> None:
        """A step that ran on the mirror: what it calls done is said as what a setup would do."""
        maya, fn = _maya(), getattr(_maya(), name)

        def run(*args, **kw):
            ok, maya.ok = maya.ok, (lambda text: self.would("do:", text) if said else None)
            try:
                return fn(*args, **kw)
            finally:
                maya.ok = ok
        self._p(maya, name, run)

    def would(self, kind: str, text: str) -> None:
        maya, text = _maya(), self.mirror.shown(text)
        self.actions.append((kind, text))
        maya.say(f"  [preview] would {kind} {text}")

    # ---- the temporary folder
    def start(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.root = self.root.resolve()
        (self.root / "tmp").mkdir()
        self.guard.root = str(self.root)
        self.guard.__enter__()
        self.mirror = preview_guard.Mirror(self.root, _maya().ROOT)
        self._patch_folders()
        self._patch_actions()
        if self.pc is not None:
            self._patch_hardware()
        maya = _maya()
        import setup as S
        self._p(S, "settings_path", lambda: self.root / "settings.toml")
        self._p(maya, "CAL_STORE", self.root / "calibration.json")

    def stop(self) -> None:
        for obj, name, old in reversed(self._old):
            setattr(obj, name, old)
        self._old.clear()
        for k, v in self._env_old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._env_old.clear()
        shutil.rmtree(self.root, ignore_errors=True)
        self.guard.__exit__()

    # ---- the real folders: seen through the mirror, named by their real paths
    def _patch_folders(self) -> None:
        maya, m = _maya(), self.mirror
        import tempfile
        import setup as S
        self._p(tempfile, "tempdir", str(self.root / "tmp"))
        for k in ("TMPDIR", "TEMP", "TMP"):
            self._env_old[k] = os.environ.get(k)
            os.environ[k] = str(self.root / "tmp")
        for key in ("model_dir", "gguf_dir", "vision_dir"):
            if getattr(self.a, key, None):
                self._p(self.a, key, type(getattr(self.a, key))(str(m.folder(getattr(self.a, key)))))
        read, dirs, usage = maya.read_json, maya.config_model_dirs, shutil.disk_usage
        self._p(maya, "read_json", lambda path: m.config(read(path)))
        self._p(maya, "config_model_dirs", lambda models: [m.folder(p) for p in dirs(models)])
        self._p(shutil, "disk_usage", lambda path: usage(existing(m.real(path))))
        self._p(S, "out", preview_guard.reader(S.out))
        self._p(S, "say", lambda msg="", _f=S.say: _f(m.shown(msg)))
        self._p(maya, "say", S.say)
        for name in ("ok", "warn"):
            f = getattr(S, name)
            for mod in (S, maya):
                self._p(mod, name, lambda msg, _f=f: _f(m.shown(msg)))
        fail = S.fail
        for mod in (S, maya):
            self._p(mod, "fail", lambda msg, hint=None, *args, **kw: fail(m.shown(msg), m.shown(hint), *args, **kw))

    # ---- the action primitives: said, not done
    def _patch_actions(self) -> None:
        maya = _maya()
        import setup as S

        def pip_install(packages, what):
            self.would("install", f"the Python packages ({what}) into .venv")

        def get_llama_cpp():
            self.would("download", f"llama.cpp's source at the pinned commit {S.LLAMA_CPP_COMMIT[:10]} "
                                   f"({S.LLAMA_CPP_ZIP}, tens of MB)")
            return ROOT / "third_party" / "llama.cpp"

        def download(url, dst, what=None, headers=None):
            self.would("download", f"{what or Path(dst).name} from {url}")
            make_stub(Path(dst))

        def save_settings(s):
            self.would("write", f"{S.settings_path()}")

        # this install's kept state for a model: a folder of the preview's, holding what the real one holds
        kept_state, linked = maya.install_state, set()

        def install_state(model_dir, old=None):
            name = Path(model_dir).name
            real, mine = maya.ROOT / "var" / "models" / name, self.root / "var" / "models" / name
            if name not in linked and real.is_dir() and self.mirror.links:
                self.mirror.link(str(real), str(mine), skip=("sessions", "slots"))
            elif name not in linked:
                self.would("create", str(real))
            linked.add(name)
            here = maya.ROOT
            maya.ROOT = self.root              # (its rule for a model folder's own var/ applied to the mirror)
            try:
                return kept_state(model_dir, old)
            finally:
                maya.ROOT = here

        self._p(maya, "install_state", install_state)
        for name in ("install_state", "take_learned", "ds4_table_dupes", "ds4_share_step"):
            self._said(name)
        drop = maya.ds4_upgrade_drop

        def ds4_upgrade_drop(old, m, d):
            had = [n for n in old["files"] if (d / n).exists()]
            gone = drop(old, m, d)
            for n in had:
                if n in gone:
                    self.would("delete", f"{d / n} (the earlier version's file)")
            return gone

        self._p(maya, "ds4_upgrade_drop", ds4_upgrade_drop)
        self._said("ds4_upgrade_drop", False)

        self._p(S, "pip_install", pip_install)
        self._p(S, "get_llama_cpp", get_llama_cpp)
        self._p(S, "download", download)
        self._p(S, "save_settings", save_settings)

        def fetch(url, dst, want, what=None):
            self.would("download", f"{what or Path(dst).name} from {url}")
            make_stub(Path(dst))

        def fetch_files(m, shards, missing, urls, what=None):
            want = {s: (m.get("files") or {}).get(maya.hf_name(m, s)) for s in shards}
            total = sum(want.get(s) or 0 for s in missing) / 1e9
            self.would("download", f"{what or 'the model'}: {len(missing)} file(s), {total:.1f} GB, into "
                                   f"{shards[0].parent if missing else '?'}")
            for s in missing:
                make_stub(s, want.get(s) or 0)

        self._p(maya, "fetch", fetch)
        self._p(maya, "fetch_files", fetch_files)

        def offer_download(a, quant, d, shards, m=None):
            m = m or maya.MODELS[quant]
            missing = [s for s in shards if maya.file_incomplete(m, s)]
            say = maya.say
            say(f"  {quant}: {m['about']}.")
            say(f"  Source: https://huggingface.co/{m['repo']}" +
                (f" (folder {m['folder']}/)" if m.get("folder") else ""))
            say(f"  The model is {m['download_gb']:.1f} GB in {len(shards)} file(s); {len(missing)} to download, "
                f"about {m['download_gb']:.0f} GB, into {d}")
            if not a.download_model and maya.ask(f"  Download about {m['download_gb']:.0f} GB now? (preview: the "
                                                 "files are not fetched)", ["y", "n"], "n", a.yes) != "y":
                say()
                say("Nothing was downloaded. (preview: nothing would be downloaded either)")
                return False
            self.would("download", f"{quant}: {m['download_gb']:.1f} GB, {len(missing)} file(s), into {d}")
            for s in missing:
                make_stub(s, (m.get("files") or {}).get(maya.hf_name(m, s)) or 0)
                maya.ok(f"{s.name} downloaded (preview: not really)")
            return True

        self._p(maya, "offer_download", offer_download)
        self._p(maya, "sha256_checked", lambda path, want: True)

        # ---- the builds: said, not run.  The engine's path (and every flow's "was it built" check) reads the
        # build folder's globals, which select_build_backend re-points into the temporary folder below, so the
        # stub the build step leaves there is the preview's own - the install's build/ is never touched.
        def build_step(a, pc, llama, target="maya"):
            maya.step(4, "the engine")
            archs = sorted({str(g.get("arch")) for g in pc.get("gpus") or []} or {"preview"})
            exe = maya.exe_for_target(target)
            exe.parent.mkdir(parents=True, exist_ok=True)
            exe.write_bytes(b"")            # (the stub: the flow's check only asks that the engine is there)
            self.would("build", f"the engine ({target}) for {', '.join(archs)} into {exe.parent}")
            return {"backend": pc.get("backend"), "src": "preview", "archs": [int(x) for x in archs
                    if str(x).isdigit()] or [75], "targets": [target], "llama": str(llama), "lib_dirs": [],
                    "nvcc": None, "host_compiler": None, "rocm": str(pc.get("rocm") or ""), "onemkl": False}

        def compile_with_migration(cfg, meta, backend, src, llama, target, build):
            self.would("build", f"the engine ({target}, {backend})")
            return dict(meta or {}, backend=backend, src=src or "preview", targets=[target])

        def compile_vision(pc, meta, llama, src):
            self.would("build", f"the vision encoder into {maya.VBUILD}")
            return True

        self._p(maya, "build_step", build_step)
        self._p(maya, "compile_with_migration", compile_with_migration)
        self._p(maya, "compile_vision", compile_vision)
        for name in ("compile_engine", "compile_engine_hip", "compile_engine_metal", "compile_engine_metal_qfn",
                     "compile_engine_intel"):
            self._p(maya, name, lambda *args, _k=name, **kw: self.would("build", f"the engine ({_k})") or {})
        self._p(maya, "ik2_metal_build_step",
                lambda a: self.would("build", "the Inkling 2 Mini Metal engine") or ROOT / "build-ik2-metal")

        # ---- the packs: said, not run (the pack is the engine's index of the model files - the engine reads it at
        # a start; the config only names its folder)
        def pack(name, folder="pack", files=None):
            def fn(a, d, *args, **kw):
                p = Path(d) / folder
                self.would("build", f"the pack ({name}) into {p}")
                for fname, text in (files or {}).items():     # (the few pack files a config's writer reads: the
                    if not (p / fname).is_file():              #  pack's own when it is there, else stand-ins)
                        (p / fname).parent.mkdir(parents=True, exist_ok=True)
                        (p / fname).write_text(text, encoding="utf-8")
                return p
            return fn

        self._p(maya, "pack_step", pack("GLM-5.3-Flash"))
        self._p(maya, "exl3_pack_step", pack("GLM-5.3-Flash EXL3"))
        self._p(maya, "ds4_pack_step", pack("DeepSeek", "maya-ds4"))
        self._p(maya, "ernie_pack_step", pack("ERNIE-5.5-Flash", "maya-ds4"))
        self._p(maya, "mm3_pack_step", pack("MiniMax-M3.1-Flash", "maya-mm3",
                                            files={"mm3.txt": "mm3.preview: the pack was not built\n"}))
        self._p(maya, "qfn_pack_step", pack("Qwen3.8-Flash-Next"))

        def qwen4_pack_step(a, d, files, llama, dense, q):
            self.would("build", f"the pack (Qwen4-35B-A3B {q}) into {Path(d) / f'pack-{q}'}")
            return Path(d) / f"pack-{q}"

        self._p(maya, "qwen4_pack_step", qwen4_pack_step)
        self._p(maya, "hy4_pack_step", pack("Hy4-Flash"))

        # ---- the tokenizer exports, the drafters, the shared tables: said, not run
        self._p(maya, "metal_tokenizer_step", lambda a, d, shards, quant: self.would(
            "build", f"the tokenizer export into {Path(d) / 'metal'}") or Path(d) / "metal")
        self._p(maya, "qwen4_tokenizer_step", lambda a, d, files: self.would(
            "build", f"the Qwen4 tokenizer export into {Path(d) / 'tokenizer'}") or Path(d) / "tokenizer")
        self._p(maya, "ik2_tokenizer_step", lambda a, d, gguf: self.would(
            "build", f"the Inkling 2 Mini tokenizer export into {Path(d) / 'tokenizer'}") or Path(d) / "tokenizer")
        self._p(maya, "ling_tokenizer_step", lambda a, d, gguf: self.would(
            "build", f"the Ling tokenizer export into {Path(d) / 'tokenizer'}") or Path(d) / "tokenizer")
        self._p(maya, "drafter_step", lambda models: self.would(
            "download", "the DFlash2 drafter (5.9 GB)") or models / "GLM-5.3-Flash-DFlash2" / maya.DFLASH["file"])
        self._p(maya, "ds4_drafter_step", lambda a, d, quant=None, model=None: self.would(
            "download", "the DSpark drafter") or False)
        self._p(maya, "ds4_1214_drafter_step", lambda a, d: self.would("download", "the DSpark drafter") or False)
        self._p(maya, "qfn_drafter_step", lambda a, pack, files, llama: self.would(
            "build", "the MTP drafting block's pack") or None)
        self._p(maya, "ik2_drafter_step", lambda *args, **kw: self.would(
            "download", "the Inkling 2 Mini drafter") or ("off", None))
        self._p(maya, "mm3_companions_step", lambda a, d, hip: self.would(
            "download", "MiniMax's companion files") or None)
        self._p(maya, "qfn_mtp_step", lambda a, models: self.would("download", "Qwen3.8's MTP block") or None)
        self._p(maya, "glimmer_license_step", lambda a, d: self.would("download", "Glimmer's license file") or [])

        # ---- the tuning and the start: said, not run (a calibration loads the model; a start serves it)
        self._p(maya, "calibrate_config", lambda cfg_path: self.would(
            "measure", f"the CPU lane tuning for this PC ({cfg_path.name})") or None)
        self._p(maya, "prefill_calibration", lambda cfg_path, why="": self.would(
            "measure", f"the MiniMax prefill calibration for this PC ({cfg_path.name})") or False)
        # (the safety net beside the run() patch below: busy_gpus asks nvidia-smi directly - outside both patched
        #  runners - and a preview never reads this machine's cards: no GPU is busy, so no walk is stopped by the
        #  real machine's state and no card's MiB leaks into a pretend PC's output)
        self._p(maya, "busy_gpus", lambda cfg: [])
        self._p(maya, "speed_calibration", lambda *args, **kw: self.would(
            "measure", "the drafter's speed against none") or None)
        self._p(maya, "start", lambda cfg_path, a: self.would(
            "start", f"the dashboard and API on port {(a.port if getattr(a, 'port', None) else 8080)} "
                     f"(./saguaro.sh --config {Path(cfg_path).name})") or 0)
        self._p(maya, "serve_on_screen", lambda cfg_path, a: self.would(
            "start", "the dashboard and API on the setup's screen") or None)

        # ---- the card-hold folder, the one-time config moves: reported, never changed
        self._p(maya, "card_hold_folder_step",
                lambda: self.would("write", "/run/saguaro (the card holds' folder, via tmpfiles.d)"))
        self._p(maya, "migrate_config_names", lambda: self.would(
            "rename", "the configs with old names to the saguaro- names") or [])
        self._p(maya, "migrate_cyber_frost", lambda prev: self.would(
            "rewrite", "the CYBER-FROST config for the QFN engine") or False)

        # ---- the command runner: a safety net - anything the setup runs besides what is said above is said too
        def run(cmd, cwd=None, env=None, check=True, quiet=False, echo=True):
            self.would("run", " ".join(str(c) for c in cmd[:6]) + (" ..." if len(cmd) > 6 else ""))
            return subprocess.CompletedProcess(cmd, 0, "", "")

        self._p(maya, "run", run)
        self._p(S, "run", run)

        # ---- where the setup writes: the temporary folder, never the install (the name the real setup would give
        # the config: the saguaro- family's, as config_names.locate resolves it)
        import config_names as CN
        self._p(CN, "locate", lambda root, stem: self.root / f"{CN.NEW + CN.bare(stem)}.json")

        # the build folders and the engine paths: the preview's own, inside the temporary folder (the real
        # select_build_backend re-points every engine's path at ROOT/build-hip &c. once the backend is known -
        # this is the same re-pointing, at the preview's build folder)
        def select_build_backend(backend):
            b = self.root / {"hip": "build-hip", "metal": "build-metal", "intel": "build-sycl"}.get(backend, "build")
            maya.BUILD = b
            maya.EXE = b / ("maya-metal" if backend == "metal" else "saguaro-glm.exe" if maya.WIN else "saguaro-glm")
            maya.DS4_EXE = b / ("saguaro-ds4.exe" if maya.WIN else "saguaro-ds4")
            maya.MM3_EXE = b / ("saguaro-mm3.exe" if maya.WIN else "saguaro-mm3")
            maya.HY4_EXE = b / ("saguaro-hy4.exe" if maya.WIN else "saguaro-hy4")
            maya.IK2_EXE = b / ("saguaro-ik2.exe" if maya.WIN else "saguaro-ik2")
            maya.LING_EXE = b / "saguaro-ling"
            maya.MODEL_HOST_EXE = b / ("saguaro-model.exe" if maya.WIN else "saguaro-model")
            maya.STAMP = b / "MAYA-BUILD.json"

        self._p(maya, "select_build_backend", select_build_backend)
        self._p(maya, "ik2_metal_exe", lambda: self.root / "build-ik2-metal" / "saguaro-ik2-metal")
        self._p(maya, "QFN_VBUILD", self.root / "build-vision-qfn")
        self._p(maya, "GLIMMER_VBUILD", self.root / "build-vision-glimmer")
        self._p(maya, "GLIMMER_VSTAMP", self.root / "build-vision-glimmer" / "MAYA-BUILD.json")
        self._p(maya, "VBUILD", self.root / "build-vision")
        self._p(maya, "VEXE", self.root / "build-vision" / "bin" / ("vision-glm.exe" if maya.WIN else "vision-glm"))
        self._p(maya, "VSTAMP", self.root / "build-vision" / "MAYA-BUILD.json")

        def compile_vision_qfn(pc, meta, llama, src):
            vexe = maya.qfn_vision_exe(pc.get("backend") == "hip")
            vexe.parent.mkdir(parents=True, exist_ok=True)
            vexe.write_bytes(b"")            # (the stub: the flow only asks that the reader is there)
            self.would("build", f"QFN's picture reader ({vexe.name}) - llama.cpp's image library with this "
                                "PC's GPU kernels (10-20 minutes, once)")
            return True

        self._p(maya, "compile_vision_qfn", compile_vision_qfn)

        def compile_vision_glimmer(pc, meta, llama, src):
            vexe = maya.glimmer_vision_exe()
            vexe.parent.mkdir(parents=True, exist_ok=True)
            vexe.write_bytes(b"")            # (the stub: the flow only asks that the reader is there)
            self.would("build", f"Glimmer's picture reader ({vexe.name}) - llama.cpp's image library with this "
                                "PC's GPU kernels (a few minutes, once)")
            return True

        self._p(maya, "compile_vision_glimmer", compile_vision_glimmer)

        # the build log: a real build's every line goes to a log file in the install folder; the preview's builds
        # are said, so the log is the preview's own (never a file in the install)
        pv = self

        class PreviewBuildLog:
            COUNT = S.BuildLog.COUNT
            PERCENT = S.BuildLog.PERCENT
            TAIL = 30

            def __init__(self, path, what):
                from collections import deque
                self.path, self.what = Path(path), what
                self.tail = deque(maxlen=self.TAIL)
                self.t0 = time.time()
                self.done = self.total = 0
                self.frac = None
                self.shown = 0.0
                self.live = False

            def line(self, text):
                if text.strip():
                    self.tail.append(text)

            def text(self):
                return f"{self.what}: preview - the build was not run"

            def show(self):
                pass

            def run(self, cmd, env=None):
                pv.would("run", " ".join(str(c) for c in list(cmd)[:6]) + (" ..." if len(cmd) > 6 else ""))
                return 0

            def close(self, stopped=None):
                pv.would("build", f"{self.what} (the compilers' output would go to {self.path})")

        self._p(S, "BuildLog", PreviewBuildLog)

        # the engine's own probes (--print-path: the engine's word on the file's path and dims): the preview never
        # runs an engine, so the setup's check reads the preview's word - "compiled", as a real build's would be
        self._p(maya.Q4F, "print_path", lambda exe, gguf, env=None:
                {"path": "compiled", "row": "preview: the engine was not run"})

        # the Windows-only reads of the PC check (the tests' WIN fake: patch.object(maya, "WIN", True) as the suite
        # has always done): this machine is not Windows, so the page file and Visual Studio's vcvars are the
        # preview's - a Windows PC of the pretend kind carries both
        if maya.WIN or S.WIN:
            self._p(S, "page_file_gb", lambda: 32.0)
            self._p(S, "find_vcvars", lambda cuda=True, nvcc=None:
                    Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community"
                         r"\VC\Auxiliary\Build\vcvars64.bat"))
            self._p(S, "cpu_info", lambda: ("Intel(R) Xeon(R) CPU (the Windows PC's own, as its cpuid says)",
                                            True, False))
            self._p(S, "ram_gb", lambda: _maya().mem_gb()[0])
            clang_cl = Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community"
                            r"\VC\Tools\Llvm\x64\bin\clang-cl.exe")
            self._p(maya, "find_clang_cl", lambda: clang_cl)
            self._p(maya, "find_vs_clang_cl", lambda: clang_cl)

        def write_run_script(cfg_path, port):
            script = self.root / (f"run-{Path(cfg_path).stem}" + (".bat" if maya.WIN else ".sh"))
            self.would("write", f"{script} (the start script)")
            script.write_text("#!/bin/sh\n# preview: this script was not written for real\n", encoding="utf-8")
            return script

        self._p(maya, "write_run_script", write_run_script)
        self._p(maya, "models_folder", lambda a, inst: self.root / "models")

        # ---- the setup's own screen library: said, not installed (the screens then run in plain text this time)
        orig_screen = maya.setup_screen

        def setup_screen(a, asks=True):
            if _textual_missing():
                self.would("install", "the setup's screen library (Textual, from third_party/wheels) into .venv - "
                                      "this run's screens are the plain text ones")
                return False
            return orig_screen(a, asks)

        self._p(maya, "setup_screen", setup_screen)

        # ---- the answers: recorded as they are taken (the questions themselves are the setup's own).  choose()
        # asks through ask() for the number: the menu's own record stands, the ask under it is not recorded twice.
        orig_choose, orig_ask = maya.choose, maya.ask
        self._in_choose = False
        shown = self.mirror.shown

        def choose(question, intro, options, default, yes, outro=()):
            question, intro, outro = shown(question), [shown(x) for x in intro], [shown(x) for x in outro]
            options = [tuple(shown(x) for x in row) for row in options]
            self._in_choose = True
            try:
                pick = orig_choose(question, intro, options, default, yes, outro)
            finally:
                self._in_choose = False
            row = options[pick] if 0 <= pick < len(options) else None
            self.answers.append((question, row[0] if row else str(pick), row[1] if row else None))
            return pick

        def ask(question, choices, default, yes):
            question = shown(question)
            got = orig_ask(question, choices, default, yes)
            if not self._in_choose:
                self.answers.append((question, got, None))
            return got

        self._p(maya, "choose", choose)
        self._p(maya, "ask", ask)

    # ---- the pretend hardware
    def _patch_hardware(self) -> None:
        maya = _maya()
        import setup as S
        spec = self.pc
        ram = spec["ram_gb"]
        self._p(maya, "mem_gb", lambda: (ram, max(1.0, ram - 4.0)))
        if spec["backend"] == "cuda":
            cards = [dict(g) for g in spec["cards"]]
            self._p(S, "gpus", lambda: [dict(g) for g in cards])
            # the toolkit search goes with the pretend cards: a Pascal / Volta PC carries the CUDA 12.x its cards
            # need (this machine's 13.x cannot build for them - the real check says so, and the pretend PC would
            # not be stopped by it)
            def find_nvcc(archs, given=None):
                return ("/usr/local/cuda-12.8/bin/nvcc", (12, 8)) if min(archs) < 75 \
                    else ("/usr/local/cuda/bin/nvcc", (13, 1))
            self._p(maya, "find_nvcc", find_nvcc)
        elif spec["backend"] == "hip":
            cards = [dict(g) for g in spec["cards"]]
            self._p(S, "amd_gpus", lambda hipinfo=None: [dict(g) for g in cards])
            rocm = self.root / "rocm"
            (rocm / "bin").mkdir(parents=True, exist_ok=True)
            hipcc = rocm / "bin" / "hipcc"
            hipcc.write_text("#!/bin/sh\necho hipcc version 7.1.0\n", encoding="utf-8")
            hipcc.chmod(0o755)
            (rocm / "llvm" / "bin").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(hipcc, rocm / "llvm" / "bin" / "clang++")
            (rocm / "lib").mkdir(parents=True, exist_ok=True)
            (rocm / "lib" / "libhipblas.so").write_bytes(b"")
            self._env_old["ROCM_PATH"] = os.environ.get("ROCM_PATH")
            os.environ["ROCM_PATH"] = str(rocm)
        elif spec["backend"] == "metal":
            self._p(maya.sys, "platform", "darwin")
            self._p(maya, "apple_silicon", lambda: True)
            self._p(maya, "metal_gpus", lambda: [{"index": 0, "name": "Apple M-series GPU",
                                                  "vram_gb": round(0.85 * ram), "vendor": "apple"}])
            self._p(S, "out", lambda cmd, *args, **kw: _mac_tool_output(cmd))

    # ---- the end: the summary
    def summary(self, cfg_path: Path | None) -> None:
        maya = _maya()
        maya.say()
        maya.say("=" * 72)
        maya.say("Preview summary - nothing was changed: no config, no download, no build, no service,")
        maya.say("no model or stamp touched. Everything below is what the setup would have done.")
        if self.pc is not None:
            maya.say(f"Pretend PC (--preview-pc {self.pc_name}): {self.pc['said']}")
        else:
            maya.say(f"This PC's hardware, as the setup reads it (backend {getattr(self.a, 'backend', '?')})")
        if self.answers:
            maya.say()
            maya.say("What was chosen (the setup's own questions, answered as they were):")
            for question, answer, note in self.answers:
                maya.say(f"  {question}  ->  {answer}" + (f"   ({note})" if note else ""))
        if self.actions:
            maya.say()
            maya.say("What the setup would have done:")
            for kind, text in self.actions:
                maya.say(f"  would {kind} {text}")
        if self.guard.refused:
            maya.say()
            maya.say("Refused (a preview changes nothing outside its own folder):")
            for text in dict.fromkeys(self.guard.refused):
                maya.say(f"  {text}")
        if cfg_path is not None and cfg_path.exists():
            maya.say()
            maya.say(f"The config it would have written ({cfg_path.name}, with the preview's temporary folder "
                     "where a real setup puts its files):")
            text = self.mirror.shown(cfg_path.read_text(encoding="utf-8").replace(
                str(self.root / "var"), "<this folder>/var"))
            text = text.replace(str(self.root / "models"), "<the models folder>")
            text = text.replace(str(self.root / "build-hip"), "build-hip").replace(str(self.root / "build-metal"),
                     "build-metal").replace(str(self.root / "build"), "build")
            text = text.replace(str(self.root), "<this folder>")
            for line in text.splitlines():
                maya.say("  " + line)
        else:
            maya.say()
            maya.say("The setup stopped before a config (the answer above is where it stopped).")
        maya.say("=" * 72)


def existing(path: str) -> str:
    """path, or the nearest folder above it that is there."""
    while not os.path.exists(path) and os.path.dirname(path) != path:
        path = os.path.dirname(path)
    return path


def _textual_missing() -> bool:
    """Whether the setup's screen library would have to be installed this run: the wheel is there and textual is
    missing or at another version than the wheel's - exactly when the setup's own setup_screen would pip-install it
    (the preview says that install instead of running it)."""
    if sys.prefix == sys.base_prefix:                # (outside a venv the setup installs nothing: plain text screens)
        return False
    wheel = max((ROOT / "third_party" / "wheels").glob("textual-*.whl"), default=None) if \
        (ROOT / "third_party" / "wheels").is_dir() else None
    if wheel is None:
        return False
    want = wheel.name.split("-")[1]                  # (the wheel's version, read as setup_screen reads it)
    try:
        from importlib import metadata
        return metadata.version("textual") != want
    except Exception:  # noqa: BLE001 - not installed: the setup would install it
        return True


def _mac_tool_output(cmd) -> str:
    """The fake Mac's answers to the tools check_metal_pc asks (the existing fakes' way: the preview runs the real
    check against pretend tool output)."""
    c = [str(x) for x in cmd]
    if "xcode-select" in c:
        return "/Library/Developer/CommandLineTools\n"
    if "--find" in c:
        return "/usr/bin/clang++\n"
    if "clang++" in c and "--version" in c:
        return "Apple clang version 15.0.0 (clang-1500.0.40.22)\nTarget: arm64-apple-darwin23.0.0\n"
    return ""


# ------------------------------------------------------------------------------------------------ the entry points
def run_preview(a, prev: dict, version: str) -> int:
    """`--setup --preview`: the setup's own screens from the first question to the last (the TUI's when the terminal
    and the library are there, as a real setup's are), every action said instead of done, the summary at the end,
    the temporary folder removed.  `--preview --all-text`: every model's menu text for the PC, without asking."""
    maya = _maya()
    pv = Preview(a, getattr(a, "preview_pc", None))
    if pv.pc is not None:
        a.backend = pv.pc["backend"]        # (the pretend PC's backend: the setup's own routing reads it)
    elif a.backend is None:
        if not prev:
            # (nothing set up yet: the setup's own first-run choice - first_run_backend(): Metal on Apple Silicon,
            #  HIP on an AMD-only PC, Intel on an Arc, else CUDA - the call itself, not a copy of it; the pretend
            #  PCs never reach here: they set a.backend from the table above, and they patch the reads
            #  first_run_backend makes - apple_silicon, metal_gpus, S.gpus, S.amd_gpus, S.out)
            a.backend = maya.first_run_backend()
        else:
            a.backend = prev.get("backend") if prev.get("backend") in ("hip", "metal", "intel") else "cuda"
    try:
        pv.start()
        prev = pv.mirror.config(prev)
        if getattr(a, "all_text", False):
            all_text(a, prev, pv)
            return 0
        if maya.setup_screen(a):
            import setup_tui
            cfg_path, _rc = setup_tui.run(lambda: _preview_set_up_and_serve(a, prev, pv), version,
                                          pv.root / "saguaro-setup.log", maya.ME) or (None, None)
        else:
            cfg_path = maya.set_up(a, prev)
        pv.cfg_path = cfg_path
        pv.summary(cfg_path)
        return 0
    except preview_guard.Refused as e:
        pv.summary(None)
        maya.say(f"  [X]  the preview stopped: {pv.mirror.shown(str(e))}")
        return 1
    finally:
        pv.stop()


def _preview_set_up_and_serve(a, prev: dict, pv: Preview):
    """On the setup's screen: the setup, then the start said instead of run (a preview never serves)."""
    maya = _maya()
    cfg_path = maya.set_up(a, prev)
    if cfg_path is None or a.no_start:
        return cfg_path and (cfg_path, None)
    pv.would("start", f"the dashboard and API on the setup's screen (port {a.port if getattr(a, 'port', None) else 8080})")
    return cfg_path, None


def all_text(a, prev: dict, pv: Preview) -> None:
    """`--preview --all-text`: every model's menu text for the chosen PC, without asking - the setup's own rows and
    recommendation marks, printed for reading and for the tests to pin."""
    maya = _maya()

    menus: list[tuple[str, list, list, int]] = []       # (the question, the intro, the rows, the default index)
    orig_choose = maya.choose

    def capture(question, intro, options, default, yes, outro=()):
        menus.append((question, list(intro), list(options), default))
        return default

    saved = []
    try:
        def _patch(obj, name, value):
            saved.append((obj, name, getattr(obj, name)))
            setattr(obj, name, value)

        _patch(maya, "choose", capture)
        # the model menu itself: the setup's own choose_family, against the PC it would run on
        try:
            maya.choose_family(a, prev)
        except SystemExit:
            pass
        # each family's own files menu, where it has one and the PC can reach it
        backend = getattr(a, "backend", None) or "cuda"
        cards = _cards_for(backend)
        ram = pv.pc["ram_gb"] if pv.pc else maya.mem_gb()[0]
        inst = (prev.get("installer") or {})
        models = pv.root / "models"
        for family, call in _family_menus(a, prev, cards, ram, inst, models):
            try:
                call()
            except SystemExit:
                pass
            except Exception as e:  # noqa: BLE001 - a menu this PC cannot reach: said, not fatal
                print(f"  ({family}: no menu on this PC - {e})", file=sys.stderr)
    finally:
        for obj, name, old in reversed(saved):
            setattr(obj, name, old)

    print()
    print("=" * 72)
    print("Every model's menu text for this PC, without asking (the setup's own rows; the marked one is")
    print("what it recommends).  --setup --preview asks them one at a time, on the setup's screen.")
    print("=" * 72)
    for question, intro, rows, default in menus:
        print()
        for line in intro:
            print("  " + line)
        for i, (label, note, about) in enumerate(rows):
            mark = "  <- recommended" if i == default else ""
            print(f"  {i + 1}) {label}" + (f"   ({note})" if note else "") + mark)
            if about:
                print(f"     {about}")

    # the tree (D-068): every tree family's full menu text for this PC - the front list with the recommendation
    # marked, then one branch per maker (PLAN item 1; item 3's hold point reads this)
    pc = {"vram_gb": sum(g.get("vram_gb", 0) for g in cards), "ram_gb": ram}
    print()
    print("=" * 72)
    print("The tree (D-068): every file of every maker, the way the setup offers it - the front list with the")
    print("recommendation marked (*), then one branch per maker.  --quant names any leaf directly.")
    print("=" * 72)
    for family in ("glm", "deepseek", "minimax", "qfn", "qwen4", "ik2", "glimmer", "nemochonk"):
        ids = ("ds4-1017", "ds4-1214") if family == "deepseek" else (maya.tree_model_id(a, family),)
        for model_id in ids:
            if not model_id:
                continue
            try:
                print()
                print(maya.QT.menu_text(model_id, pc, getattr(a, "backend", None) or "cuda",
                                        rec=maya.tree_rec(a, model_id, pc)))
            except Exception as e:  # noqa: BLE001 - a tree this PC cannot read: said, not fatal
                print(f"  ({model_id}: no tree text on this PC - {e})", file=sys.stderr)


def _cards_for(backend: str) -> list:
    maya = _maya()
    import setup as S
    if backend == "hip":
        return [g for g in S.amd_gpus() if g.get("vram_gb")]
    return [g for g in S.gpus() if g.get("vram_gb")]


def _family_menus(a, prev: dict, cards: list, ram: float, inst: dict, models: Path) -> list:
    """Each family's files/quant menu, as the setup would show it on this PC: (the family's name, a no-argument
    callable that reaches its choose()).  A family the PC cannot run is left out (the model menu says why)."""
    maya = _maya()
    import setup as S
    backend = getattr(a, "backend", None) or "cuda"
    out = []

    def glm():
        maya.choose_model(a, models, inst)

    def deepseek():
        maya.choose_ds4_quant(a, prev)

    def ernie():
        maya.choose_ernie_quant(a, prev)

    def minimax():
        maya.choose_mm3_quant(a, prev)

    def qfn():
        maya.choose_qfn_quant(a, prev, cards, ram)

    def hy4():
        maya.choose_hy4_quant(a, prev)

    def ik2():
        maya.choose_ik2_quant(a, prev, cards, backend == "hip")

    def nemochonk():
        geo = maya.choose_nemochonk_geometry(a, prev)
        maya.choose_nemochonk_pack(a, prev, geo, {"backend": backend, "gpus": cards})

    def glimmer():
        maya.choose_glimmer_pack(a, prev, {"backend": backend, "gpus": cards})

    def qwen4():
        maya.qwen4_choice(a, prev, cards, ram, backend)

    def ling():
        maya.ling_choose_quant(a, {"backend": backend, "gpus": cards}, prev)

    table = {"glm": glm, "deepseek": deepseek, "ernie": ernie, "minimax": minimax, "qfn": qfn, "hy4": hy4,
             "ik2": ik2, "nemochonk": nemochonk, "glimmer": glimmer, "qwen4": qwen4, "ling": ling}
    for family in maya.FAMILIES:
        why = maya.family_unavailable(family, backend)
        if why or family not in table:
            continue
        out.append((family, table[family]))
    return out


def preview_pc_list() -> int:
    """`--preview-pc list`: the pretend hardware table."""
    print(pc_table_text())
    return 0