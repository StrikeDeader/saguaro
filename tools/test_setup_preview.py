"""tools/test_setup_preview.py - `--setup --preview` (PLAN-setup-preview-141): a preview run on a fake install
leaves every file, the port and the services byte for byte as before - the install's tree is compared around every
run - for each pretend PC (--preview-pc, the PCS table in tools/setup_preview.py, the one table the CLI and these
tests read) and each model, and the Windows and Mac paths are walked through the suite's existing fakes (the Mac
inside the preview's own --preview-pc, Windows with patch.object(maya, "WIN", True) as the suite has always done).

A run that reaches its config ends with the summary ("Preview summary - nothing was changed ..."); a run the setup's
own verdicts refuse (no Metal engine for a family, a card below a model's floor) ends with the setup's plain
"[X]" line and SystemExit(1) - both are the preview working; anything else (a traceback, a changed file, a new
listener) fails the test.  The tree compared: the fake install's whole folder (its files, the symlinks to the
read-only trees beside them), the real install's surface (the configs, the run scripts, the logs, the data folder,
the build folders), the user's config folder, the card-hold folder, the listening ports, and `git status` over the
repo - before and after every run.

    python -m unittest tools.test_setup_preview

CPU only: no GPU, no engine, no download, no service, no card - the preview never runs any of them, and the
pretend PCs' hardware reads are the table's, not this machine's (nvidia-smi / hipInfo are never asked).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import saguaro as maya  # noqa: E402
import setup as S  # noqa: E402
import setup_preview as sp  # noqa: E402

# every model the setup offers, as --model takes it ("": the PC's recommended one, asked)
MODELS = ["", "glm-maya-s", "DeepSeek-V4.1-Flash-1017", "MiniMax-M3.1-Flash", "hy4-flash-maya-s",
          "inkling-2-mini", "ling-3.2-air", "ernie", "nemochonk", "glimmer", "cyber-frost", "qwen4-35b-a3b"]

SKIP = {".git", "scratch", ".venv", ".python", "node_modules"}   # (the fake install's symlinks: the read-only trees)


def preview_args(**kw) -> argparse.Namespace:
    """The setup's `a` for a preview run: the fields the flow reads, as main() parses them (the answers --yes and
    --download-model take: the downloads' question yes without asking, the rest at their defaults)."""
    base = dict(gpus=None, gpu=None, backend="cuda", check=False, yes=True, plain=True, download_model=True,
                no_start=True, preview=True, preview_pc=None, all_text=False, models_dir=None, llama_dir=None,
                rebuild=False, repack=False, nvcc=None, host_compiler=None, isa_floor="auto", cuda_arch=None,
                env=[], vram_reserve_mib=None, parallel=None, ram_budget_gib=None, context=None, no_vision=False,
                vision_gpu=None, vision_dir=None, port=None, host=None, api_key=None, allow=None, idle_unload=None,
                session_saves=None, draft=None, qwen4_quant=None, qfn_quant=None, ds4_quant=None, mm3_quant=None,
                hy4_quant=None, ik2_quant=None, model=None, model_dir=None, gguf_dir=None, vision=True,
                calibrate=False, speed_calibration=False, drafting=None, no_speed_calibration=False, config=None,
                config_paths=[], update=False, ref=None, mmap_experts=None, copy=False, import_model=None,
                report=False, bench=False, full_build_output=False)
    base.update(kw)
    return argparse.Namespace(**base)


def fake_install(d: Path) -> Path:
    """A fake install beside the real tree: its own folder with symlinks to the read-only trees the setup reads
    (the manifests, the templates, the profiles) and one config of its own - the install the preview is run against.
    -> the fake install's folder."""
    fake = d / "install"
    fake.mkdir(parents=True)
    for name in sorted(os.listdir(ROOT)):
        if name in SKIP or name.startswith("."):
            continue
        p = ROOT / name
        if p.is_dir() or p.is_file():
            try:
                os.symlink(p, fake / name)
            except OSError:
                pass
    (fake / "saguaro-glm.json").write_text(
        '{"exe": "build/saguaro-glm", "args": ["--glm-pack", "pack", "--max-context", "32768"],'
        ' "backend": "cuda", "port": 8080,'
        ' "installer": {"family": "glm", "quant": "Maya-S24", "models_dir": "models"}}\n', encoding="utf-8")
    return fake


def own_sockets() -> set:
    """The socket inodes this process and its children hold: the rest of the PC (and the suite's other modules)
    opens and closes ports of its own during a run."""
    parent = {}
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            parent[int(proc.name)] = int((proc / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
    ours = {os.getpid()}
    while more := {p for p, up in parent.items() if up in ours and p not in ours}:
        ours |= more
    out = set()
    for proc in (Path("/proc") / str(p) for p in ours):
        try:
            for fd in (proc / "fd").iterdir():
                link = os.readlink(fd)
                if link.startswith("socket:["):
                    out.add(link[8:-1])
        except OSError:
            continue
    return out


def listen_ports() -> set:
    """The ports this test's processes listen on (the preview never starts a server: the set stands before and after
    every run)."""
    ports, own = set(), own_sockets()
    for path in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            lines = Path(path).read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            f = line.split()
            if len(f) > 9 and f[3] == "0A" and f[9] in own:            # (LISTEN)
                ports.add(int(f[1].split(":")[1], 16))
    return ports


def git_status() -> str:
    r = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, timeout=120)
    return r.stdout


def tree_state(fake: Path) -> dict:
    """Everything a preview run could change, as it stands: the fake install's folder (its files' sizes and times,
    the symlinks' targets), the real install's surface, the user's config folder, the card-hold folder, and the
    listening ports."""
    state: dict = {}

    def walk(base: Path, tag: str, follow: bool = False):
        for dirpath, dirnames, filenames in os.walk(base, followlinks=follow):
            for name in sorted(dirnames) + sorted(filenames):
                p = Path(dirpath) / name
                try:
                    if p.is_symlink():
                        state[f"{tag}:{p}"] = ("link", os.readlink(p))
                    elif p.is_dir():
                        state[f"{tag}:{p}"] = ("dir",)
                    else:
                        st = p.stat()
                        state[f"{tag}:{p}"] = ("file", st.st_size, st.st_mtime_ns)
                except OSError as e:
                    state[f"{tag}:{p}"] = ("gone", str(e))

    walk(fake, "fake")
    for p in sorted(ROOT.iterdir()):                   # (the real install's surface: the configs, the run scripts,
        if p.name in ("saguaro-data", "Saguaro-data", "Maya-data") or p.name.startswith(("saguaro-", "maya-",
                                                                                           "run-", "build")) \
                or p.suffix in (".log", ".json", ".sh", ".bat"):
            if p.is_dir():                             #  the data and build folders: their top level stands - the
                try:                                   #  preview's own build folder is the temporary one
                    entries = tuple(sorted(q.name for q in p.iterdir()))
                except OSError:
                    entries = ()
                state[f"real:{p}"] = ("dir", entries)
            else:
                st = p.stat()
                state[f"real:{p}"] = ("file", st.st_size, st.st_mtime_ns)
    walk(Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "saguaro", "user")
    walk(Path("/tmp/saguaro"), "hold")
    state["ports"] = ("set", tuple(sorted(listen_ports())))
    state["git"] = ("str", git_status())
    return state


class PreviewRun(unittest.TestCase):
    """One preview run against a fake install: the tree and the ports stand before and after, and the run ends
    with the summary or with the setup's own refusal - never with a traceback, never with a change."""

    def run_preview(self, fake: Path, a: argparse.Namespace, prev: dict | None = None):
        before = tree_state(fake)
        out = io.StringIO()
        rc = exc = None
        with patch.object(maya, "ROOT", fake), contextlib.redirect_stdout(out):
            try:
                rc = sp.run_preview(a, prev if prev is not None else self.fake_config(fake), "test")
            except SystemExit as e:
                exc = e.code
        after = tree_state(fake)
        text = out.getvalue()
        self.assertEqual(before, after, "a preview run changed the install's tree, the ports or the services")
        self.assertNotIn("Traceback", text, "the preview run raised:\n" + text[-3000:])
        self.assertFalse([p for p in (ROOT / "scratch").glob("preview-*")],
                         "the preview left its temporary folder behind")
        return rc, exc, text

    @staticmethod
    def fake_config(fake: Path) -> dict:
        import json
        return json.loads((fake / "saguaro-glm.json").read_text(encoding="utf-8"))

    def assert_walked_or_refused(self, text: str, exc, model: str, pc: str):
        if exc is not None:
            self.assertEqual(exc, 1, f"{pc} / {model or 'recommended'}: the setup stopped with {exc!r}")
            self.assertIn("[X]", text, f"{pc} / {model}: stopped without saying why")
        else:
            self.assertIn("Preview summary", text, f"{pc} / {model or 'recommended'}: no summary at the end")


class TestPcTable(PreviewRun):
    """The one table: --preview-pc's names are the plan's PCs, and `list` shows them."""

    def test_the_table_holds_the_plans_pcs(self):
        self.assertEqual(sorted(sp.PCS), ["1x16gb", "1x24gb", "2x24gb-p40", "4x-t4", "9070xt-96gb", "mac-48gb"])
        text = sp.pc_table_text()
        for name in sp.PCS:
            self.assertIn(name, text)
        self.assertIn("9070 XT", sp.PCS["9070xt-96gb"]["said"])
        self.assertEqual(sp.PCS["9070xt-96gb"]["ram_gb"], 96.0)
        self.assertEqual(sp.PCS["mac-48gb"]["ram_gb"], 48.0)
        self.assertEqual(sp.PCS["mac-48gb"]["backend"], "metal")
        self.assertEqual(sp.PCS["9070xt-96gb"]["backend"], "hip")

    def test_list_prints_the_table(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = sp.preview_pc_list()
        self.assertEqual(rc, 0)
        self.assertIn("1x16gb", out.getvalue())
        self.assertIn("mac-48gb", out.getvalue())


class TestPretendPcs(PreviewRun):
    """Every pretend PC x every model: the walk reaches its config (or the setup's own refusal), and the fake
    install, the real install's surface, the ports and the services stand byte for byte as before."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fake = fake_install(Path(self.tmp.name).resolve())

    def test_every_pc_every_model(self):
        for pc_name, spec in sp.PCS.items():
            for model in MODELS:
                with self.subTest(pc=pc_name, model=model or "(recommended)"):
                    a = preview_args(preview_pc=pc_name, backend=spec["backend"], model=model or None)
                    if model:
                        why = maya.model_option(a)
                        self.assertIsNone(why, why)
                    rc, exc, text = self.run_preview(self.fake, a)
                    self.assert_walked_or_refused(text, exc, model, pc_name)
                    if exc is None:
                        self.assertIn("would ", text, f"{pc_name} / {model}: the setup would have done nothing")


class TestWindowsPath(PreviewRun):
    """The Windows paths, through the suite's existing fake (patch.object(maya, "WIN", True), setup.WIN with it)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fake = fake_install(Path(self.tmp.name).resolve())

    def test_windows_glm_walks(self):
        a = preview_args(preview_pc="1x16gb", model="glm-maya-s")
        maya.model_option(a)
        before = tree_state(self.fake)
        out = io.StringIO()
        with patch.object(maya, "WIN", True), patch.object(S, "WIN", True), \
                patch.object(maya, "ROOT", self.fake), contextlib.redirect_stdout(out):
            try:
                rc = sp.run_preview(a, self.fake_config(self.fake), "test")
            except SystemExit as e:
                rc = None
                self.fail(f"the Windows preview stopped: {out.getvalue()[-2000:]} (exit {e.code})")
        after = tree_state(self.fake)
        self.assertEqual(before, after, "the Windows preview changed the install's tree or the ports")
        text = out.getvalue()
        self.assertNotIn("Traceback", text)
        self.assertIn("Preview summary", text)
        self.assertFalse([p for p in (ROOT / "scratch").glob("preview-*")])


class TestAllText(PreviewRun):
    """`--preview --all-text`: every model's menu text for the PC, without asking - and nothing written."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fake = fake_install(Path(self.tmp.name).resolve())

    def test_all_text_on_two_pcs(self):
        for pc_name in ("1x16gb", "mac-48gb"):
            with self.subTest(pc=pc_name):
                spec = sp.PCS[pc_name]
                a = preview_args(preview_pc=pc_name, backend=spec["backend"], all_text=True)
                before = tree_state(self.fake)
                out = io.StringIO()
                with patch.object(maya, "ROOT", self.fake), contextlib.redirect_stdout(out):
                    rc = sp.run_preview(a, {}, "test")
                after = tree_state(self.fake)
                self.assertEqual(before, after, "--all-text changed the install's tree or the ports")
                text = out.getvalue()
                self.assertEqual(rc, 0)
                self.assertNotIn("Traceback", text)
                self.assertIn("Which model to set up:", text)
                for shown in ("GLM-5.3-Flash", "DeepSeek-V4.1-Flash-1017", "MiniMax-M3.1-Flash",
                              "Qwen3.8-Flash-Next", "Qwen4", "Hy4-Flash", "Ling-3.2-air", "Inkling 2 Mini",
                              "ERNIE-5.5-Flash", "NemoChonk", "Muse Glimmer"):
                    self.assertIn(shown, text, f"{pc_name}: the model menu lacks {shown}")
                self.assertIn("<- recommended", text, f"{pc_name}: no recommendation marked")


if __name__ == "__main__":
    unittest.main()