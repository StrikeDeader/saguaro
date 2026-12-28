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

PLAN-t40-support-141 item 5 adds to the module: the three Tesla T40 PCs in the table, the clock note's T4 / T40 /
T400 / T4G names, the four Hy4-Flash layouts, and the 4x Tesla T4's Hy4-Flash config pinned byte for byte.  Item 6
(D-069, ref/D-069.md) replaces the clock note's name gate wholesale: the advice goes to every NVIDIA layer split of
two or more cards with the cards' own figures, and the test below pins that instead of the old names.

    python -m unittest tools.test_setup_preview

CPU only: no GPU, no engine, no download, no service, no card - the preview never runs any of them, and the
pretend PCs' hardware reads are the table's, not this machine's (nvidia-smi / hipInfo are never asked).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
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

# The config the 4x Tesla T4 preview writes for Hy4-Flash, as the preview wrote it at the plan's base (87a0a8959b,
# before the T40 changes): PLAN-t40-support-141 item 5, "T4 machines' configs unchanged byte for byte".  The two
# fields a run cannot pin are normalised: the temporary folder's and the fake install's paths ("<tmp>") and the
# write time ("<time>"); "SAGUARO_HY4_Q4X" is the one key that depends on this machine's CPU (no AVX2: the engine's
# 4-bit expert copies off) and is dropped from both sides before the comparison.
T4_HY4_CONFIG = {
    "exe": "<tmp>/build/saguaro-hy4",
    "args": ["--pack", "<tmp>/models/Hy4-Flash-Maya-S/pack", "--max-context", "131072", "--tp", "4", "--chunk",
             "2048", "--reserve-gb", "0.5"],
    "cwd": "<tmp>",
    "tokenizer": "<tmp>/models/Hy4-Flash-Maya-S/pack/tokenizer",
    "model_name": "hy4-flash",
    "gpu": [0, 1, 2, 3],
    "sampling": {"temperature": 0.9, "top_p": 1.0},
    "reasoning_effort": "high",
    "lib_dirs": [],
    "port": 8080,
    "env": {"SAGUARO_HY4_HOT": "1", "SAGUARO_HY4_VISION_F16": "1",
            "SAGUARO_HY4_SLOT_DIR": "<tmp>/var/models/Hy4-Flash-Maya-S/slots"},
    "log": "<tmp>/saguaro-hy4-flash-maya-s.log",
    "installer": {"family": "hy4", "hy4_quant": "maya-s", "quant": "Hy4-Flash-Maya-S", "models_dir": "<tmp>/models",
                  "model_dir": "<tmp>/models/Hy4-Flash-Maya-S", "measured": True, "written": "<time>"},
}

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


NOT_MAC = unittest.skipIf(sys.platform == "darwin", "the setup's check of an NVIDIA PC stops on macOS")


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
        self.assertEqual(sorted(sp.PCS), ["1x-2080-8gb", "1x-2080ti-11gb", "1x-2080ti-22gb", "1x-gtx1660-6gb",
                                          "1x-t40", "1x16gb", "1x24gb", "2x-2080ti-11gb", "2x-t40", "2x24gb-p40",
                                          "4x-2080ti-11gb", "4x-2080ti-22gb", "4x-t4", "4x-t40", "9070xt-96gb",
                                          "mac-48gb"])
        text = sp.pc_table_text()
        for name in sp.PCS:
            self.assertIn(name, text)
        self.assertIn("9070 XT", sp.PCS["9070xt-96gb"]["said"])
        self.assertEqual(sp.PCS["9070xt-96gb"]["ram_gb"], 96.0)
        self.assertEqual(sp.PCS["mac-48gb"]["ram_gb"], 48.0)
        self.assertEqual(sp.PCS["mac-48gb"]["backend"], "metal")
        self.assertEqual(sp.PCS["9070xt-96gb"]["backend"], "hip")

    def test_the_t40_pcs(self):
        """PLAN-t40-support-141 item 5: the three Tesla T40 PCs - "Tesla T40", compute capability 75, 23.6 GB."""
        for name, n in (("1x-t40", 1), ("2x-t40", 2), ("4x-t40", 4)):
            with self.subTest(pc=name):
                spec = sp.PCS[name]
                self.assertEqual(spec["backend"], "cuda")
                self.assertEqual(len(spec["cards"]), n)
                for c in spec["cards"]:
                    self.assertEqual((c["name"], c["arch"], c["vram_gb"]), ("Tesla T40", "75", 23.6))

    def test_the_consumer_pcs(self):
        """PLAN-t40-support-141 item 10: the sm_75 consumer cards, beside the T4 and T40 rows - RTX 2080 Ti 11 GB
        and 22 GB (1x/2x/4x), RTX 2080 8 GB, GTX 1660 6 GB - every one compute capability 75 (the GTX 1660 is
        Turing without tensor cores, item 12a)."""
        ti11 = ("NVIDIA GeForce RTX 2080 Ti", "75", 11.0)
        ti22 = ("NVIDIA GeForce RTX 2080 Ti", "75", 22.0)
        for name, n, card in (("1x-2080ti-11gb", 1, ti11), ("2x-2080ti-11gb", 2, ti11), ("4x-2080ti-11gb", 4, ti11),
                              ("1x-2080ti-22gb", 1, ti22), ("4x-2080ti-22gb", 4, ti22),
                              ("1x-2080-8gb", 1, ("NVIDIA GeForce RTX 2080", "75", 8.0)),
                              ("1x-gtx1660-6gb", 1, ("NVIDIA GeForce GTX 1660", "75", 6.0))):
            with self.subTest(pc=name):
                spec = sp.PCS[name]
                self.assertEqual(spec["backend"], "cuda")
                self.assertEqual(len(spec["cards"]), n)
                for c in spec["cards"]:
                    self.assertEqual((c["name"], c["arch"], c["vram_gb"]), card)

    def test_list_prints_the_table(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = sp.preview_pc_list()
        self.assertEqual(rc, 0)
        self.assertIn("1x16gb", out.getvalue())
        self.assertIn("mac-48gb", out.getvalue())
        self.assertIn("1x-t40", out.getvalue())


class TestMemorySweep(unittest.TestCase):
    """PLAN-t40-support-141 item 10: the rule over a sweep of memory sizes - with more memory the quant, the context
    and the layout never get worse.  6 to 48 GB in 0.5 GB steps, 1 / 2 / 4 equal sm_75 cards, a fixed RAM; the family
    fit functions directly, CPU only (no engine, no card, no download).  The consumer cards of item 10 (RTX 2080 Ti
    11/22 GB, RTX 2080 8 GB, GTX 1660 6 GB) are sm_75, the generation swept here."""

    VRAMS = [round(6.0 + 0.5 * i, 1) for i in range(85)]          # 6.0 .. 48.0
    RAMS = (32.0, 64.0)
    HY4_PLAN = {"chunk": 1024, "reserve_gb": 0.75, "need_gib": {"4096": 8.82, "8192": 9.11, "32768": 9.97}}
    QWEN4_ORDER = ["ud-iq1_m", "ud-iq2_xxs", "ud-iq2_m", "ud-iq3_xxs", "ud-q4_k_xl", "ud-q6_k", "q8_0"]

    @staticmethod
    def _cards(n, v):
        return [{"index": i, "name": "GPU", "arch": "75", "vram_gb": v} for i in range(n)]

    def test_hy4_context_and_fit_never_regress(self):
        import families.hy4 as H
        for n in (1, 2, 4):
            prev_ctx = prev_fits = None
            for v in self.VRAMS:
                lay = H.layout(self._cards(n, v), self.HY4_PLAN, "maya-s")
                if prev_ctx is not None:
                    self.assertGreaterEqual(lay["context"], prev_ctx, f"hy4 {n}x context dropped at {v} GB")
                    self.assertFalse(prev_fits and not lay["fits"], f"hy4 {n}x stopped fitting at {v} GB")
                prev_ctx, prev_fits = lay["context"], lay["fits"]

    def test_qfn_fit_and_context_never_regress(self):
        import families.qfn as Q
        for n in (1, 2, 4):
            for ram in self.RAMS:
                prev = None
                for v in self.VRAMS:
                    p = Q.plan(self._cards(n, v), ram, "ud-q4_k_xl", None)
                    ctx = p["context"] if p["fits"] else None
                    if prev is not None:
                        self.assertFalse(prev[0] and not p["fits"], f"qfn {n}x stopped fitting at {v} GB (RAM {ram})")
                        if prev[1] is not None and ctx is not None:
                            self.assertGreaterEqual(ctx, prev[1], f"qfn {n}x context dropped at {v} GB (RAM {ram})")
                    prev = (p["fits"], ctx)

    def test_qwen4_quant_never_downgrades_and_context_holds(self):
        import families.qwen4 as Q
        rank = {q: i for i, q in enumerate(self.QWEN4_ORDER)}
        for n in (1, 2, 4):
            for ram in self.RAMS:
                prev_rank = prev_ctx = None
                for v in self.VRAMS:
                    cs = [v] * n
                    q = Q.best_quant("35b-a3b", cs, ram)
                    r = rank.get(q, -1)
                    ctx = Q.default_context("35b-a3b", cs, q, ram) if q else None
                    if prev_rank is not None:
                        self.assertGreaterEqual(r, prev_rank, f"qwen4 {n}x quant downgraded at {v} GB (RAM {ram})")
                        # (the context may drop only where the quant was upgraded at the same step - a larger quant
                        #  leaves less room for K/V; it may never drop while the quant holds)
                        if prev_ctx is not None and ctx is not None and ctx < prev_ctx:
                            self.assertGreater(r, prev_rank,
                                               f"qwen4 {n}x context dropped without a quant upgrade at {v} GB (RAM {ram})")
                    prev_rank, prev_ctx = r, ctx


class TestT40Support(PreviewRun):
    """PLAN-t40-support-141: item 5's T40 support (the four Hy4-Flash layouts, the T4 machine's config unchanged
    byte for byte); item 6's name-free clock note; the pins REVIEW-RESULT N4 asks for - item 3's AMD menu note
    and item 4's two-cards-never-worse-than-one Inkling collapse, moved from the coder's scratch probes into
    the module."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fake = fake_install(Path(self.tmp.name).resolve())

    def test_the_amd_note_is_said_only_on_an_amd_menu(self):
        """PLAN-t40-support-141 item 3 (N4): choose_qfn_quant's "not measured on AMD yet" note is said only
        where the cards are AMD - their arch a gfx name (the gate reads the arch, not a name; D-069).  The probe
        this pins: scratch/qfn_note_probe.py.  The note lives on the flat menu (the tree takes the question
        first), so the tree is held off here to pin the flat menu's gate alone."""
        rows: list = []

        def fake_choose(question, intro, options, default, yes, outro=()):
            rows.extend(options)
            return default

        a = argparse.Namespace(qfn_quant=None, yes=True, check=False)
        nv = [{"index": 0, "name": "Tesla T40", "vram_gb": 23.6, "arch": "75"}]
        amd = [{"index": 0, "name": "RX 9070 XT", "vram_gb": 15.9, "arch": "gfx1201"}]
        with patch.object(maya, "choose", fake_choose), patch.object(maya, "tree_choose", return_value=None), \
                patch.object(maya, "qfn_quant_fit", return_value=None):
            with contextlib.redirect_stdout(io.StringIO()):
                maya.choose_qfn_quant(a, {}, nv, 128.0)
            nv_notes = [r[1] for r in rows]
            rows.clear()
            maya.choose_qfn_quant(a, {}, amd, 96.0)
            amd_notes = [r[1] for r in rows]
        self.assertFalse([n for n in nv_notes if n and "not measured on AMD" in n],
                         "the NVIDIA PC's menu still says AMD")
        self.assertTrue([n for n in amd_notes if n and "not measured on AMD" in n],
                        "the AMD PC's menu lost the note")

    def test_the_ik2_two_cards_never_worse_than_one(self):
        """PLAN-t40-support-141 item 4 (N4), the family rule: on 2x T40 the first card holds every expert alone,
        so Inkling's layout collapses to one card - asked for explicitly (want=2, as --gpus 0,1 gives it) or on
        the auto pick - at the same context a 1x T40 gets: two cards are never worse than one.  The probe this
        pins: scratch/ik2_collapse_probe.py."""
        import families.ik2 as IK2F
        t40 = lambda i: {"index": i, "name": "Tesla T40", "arch": "75", "vram_gb": 23.6}  # noqa: E731
        two = IK2F.layout([t40(0), t40(1)], 2, experts_gib=IK2F.EXPERTS_GIB)
        auto = IK2F.layout([t40(0), t40(1)])
        one = IK2F.layout([t40(0)])
        self.assertEqual((len(two["gpus"]), len(auto["gpus"]), len(one["gpus"])), (1, 1, 1))
        self.assertEqual(two["context"], one["context"])
        self.assertEqual(auto["context"], one["context"])

    @NOT_MAC
    def test_the_2x_t40_inkling_walk_finishes_on_one_card(self):
        """PLAN-t40-support-141 item 4 (N4), end to end: the 2x T40 Inkling walk with an explicit --gpus 0,1
        finishes - the setup says the first card holds every expert alone and the second is not used, and the
        walk reaches its config (before item 4 this stopped with the refusal 'the first card chosen holds every
        expert alone - the second is not used': a two-card PC could not finish where a one-card PC finishes)."""
        a = preview_args(preview_pc="2x-t40", backend="cuda", model="inkling-2-mini", gpus="0,1")
        maya.model_option(a)
        out = io.StringIO()
        with patch.object(maya, "ROOT", self.fake), contextlib.redirect_stdout(out):
            rc = sp.run_preview(a, self.fake_config(self.fake), "test")
        text = out.getvalue()
        self.assertEqual(rc, 0, text[-2000:])
        self.assertNotIn("Traceback", text)
        self.assertIn("Preview summary", text)
        self.assertIn("the second is not used", text)

    def test_the_clock_note_is_name_free(self):
        """PLAN-t40-support-141 item 6 (D-069): the clock advice goes to every NVIDIA layer split of two or more
        cards - the same words whatever the cards are called (T4s, T40s, a mixed group, T400s), the clock the
        card's own maximum (clocks.max.sm) and the power limit read from the card or left out; no product name,
        no hardcoded figure.  AMD cards and a single card get no note."""
        def note(arch="75", n=2, names=None):
            names = names or [f"GPU {i}" for i in range(n)]
            cards = [{"index": i, "name": names[i], "vram_gb": 16.0, "arch": arch} for i in range(n)]
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                maya.clock_note(cards)
            return out.getvalue()
        plain = note()
        self.assertEqual(note(names=["Tesla T4", "Tesla T4"]), plain)   # (the name decides nothing)
        self.assertEqual(note(names=["Tesla T40", "Tesla T40"]), plain)
        self.assertEqual(note(names=["Tesla T4", "Tesla T40"]), plain)  # (a mixed group gets it too)
        self.assertEqual(note(names=["Tesla T400", "Tesla T400"]), plain)
        self.assertIn("clocks.max.sm", plain)                 # (the card's own maximum, read from the card)
        self.assertIn("-lgc <max>,<max>", plain)
        self.assertIn("power.limit", plain)                   # (the power limit read from the card or left out)
        self.assertIn("-pl <watts>", plain)
        self.assertNotIn("1590", plain)                       # (no hardcoded T4 figures)
        self.assertNotIn("70 W", plain)
        self.assertEqual(note(arch="gfx1201"), "")            # (AMD: nvidia-smi's clock commands are not its own)
        self.assertEqual(note(n=1), "")                       # (one card: no layer split)

    def test_the_four_layouts(self):
        import families.hy4 as H
        plan = {"chunk": 1024, "reserve_gb": 0.75, "need_gib": {"4096": 8.82, "8192": 9.11, "32768": 9.97}}
        card = lambda i, gib=15.0, arch="75", name="Tesla T4": {  # noqa: E731
            "index": i, "name": name, "arch": arch, "vram_gb": float(gib)}
        t4s = H.layout([card(i) for i in range(4)], plan, "maya-s")
        self.assertEqual((t4s["context"], t4s["measured"], t4s["args"]),
                         (131072, True, ["--tp", "4", "--chunk", "2048", "--reserve-gb", "0.5"]))
        t40s = H.layout([card(i, 23.6, "75", "Tesla T40") for i in range(4)], plan, "maya-s")
        self.assertEqual((t40s["context"], t40s["measured"], t40s["args"]),
                         (131072, False, ["--tp", "4", "--chunk", "2048", "--reserve-gb", "0.5"]))
        amd = H.layout([{"index": i, "name": "RX 9070 XT", "vram_gb": 15.9, "arch": "gfx1201"} for i in range(4)],
                       plan, "maya-s")
        self.assertEqual((amd["context"], amd["measured"], amd["args"]), (32768, False, []))
        # (item 7: another generation's four equal cards take the four-card layout at any size - the old
        #  under-22-GB upper bound gave this 3090's 24 GB 32K where a V100's 16 GB got 131K; "measured" stays
        #  the T4s' own (item 2), and an sm_75 group under 14 GB (a 2080 Ti's 11) takes the plain layout)
        other = H.layout([card(i, 24.0, "86", "RTX 3090") for i in range(4)], plan, "maya-s")
        self.assertEqual((other["context"], other["measured"], other["args"]),
                         (131072, False, ["--tp", "4", "--chunk", "2048", "--reserve-gb", "0.5"]))
        volta = H.layout([card(i, 16.0, "70", "Tesla V100") for i in range(4)], plan, "maya-s")
        self.assertEqual((volta["context"], volta["measured"], volta["args"]),
                         (131072, False, ["--tp", "4", "--chunk", "2048", "--reserve-gb", "0.5"]))
        small = H.layout([card(i, 11.0, "75", "RTX 2080 Ti") for i in range(4)], plan, "maya-s")
        self.assertEqual((small["context"], small["measured"], small["args"]), (32768, False, []))
        # (item 11a: the 21.5-vs-22.0 GB cliff is gone - four equal sm_75 cards at 21.5 and at 22.0 GB both take the
        #  four-card layout at 131072.  The old "< 22" upper bound gave 22.0 GB the plain 32K where 21.5 GB got 128K -
        #  more memory, worse context (REVIEW-RESULT item 11a; resolved by item 7's removal of the bound).)
        for gib in (21.5, 22.0):
            edge = H.layout([card(i, gib, "75", "RTX 2080 Ti") for i in range(4)], plan, "maya-s")
            self.assertEqual((edge["context"], edge["measured"], edge["args"]),
                             (131072, False, ["--tp", "4", "--chunk", "2048", "--reserve-gb", "0.5"]), gib)

    @NOT_MAC
    def test_the_4x_t4_hy4_config_is_unchanged(self):
        """The T4 machine's Hy4-Flash config, byte for byte as the plan's base wrote it (T4_HY4_CONFIG above)."""
        saved: dict = {}
        real_stop = sp.Preview.stop

        def stop(self):
            if self.cfg_path is not None and self.cfg_path.exists():
                saved["cfg"] = self.cfg_path.read_text(encoding="utf-8")
                saved["root"] = str(self.root)
            real_stop(self)

        a = preview_args(preview_pc="4x-t4", backend="cuda", model="hy4-flash-maya-s")
        maya.model_option(a)
        out = io.StringIO()
        with patch.object(sp.Preview, "stop", stop), patch.object(maya, "ROOT", self.fake), \
                contextlib.redirect_stdout(out):
            rc = sp.run_preview(a, self.fake_config(self.fake), "test")
        self.assertEqual(rc, 0)
        self.assertFalse([p for p in (ROOT / "scratch").glob("preview-*")])
        text = saved["cfg"].replace(saved["root"], "<tmp>").replace(str(self.fake), "<tmp>")
        text = re.sub(r'"written": "[^"]*"', '"written": "<time>"', text)
        cfg = json.loads(text)
        cfg["env"].pop("SAGUARO_HY4_Q4X", None)            # (the one key this machine's CPU decides)
        self.assertEqual(cfg, T4_HY4_CONFIG)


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


def model_state(d: Path) -> dict:
    """Every name under d with its size, times, links and sha256 (a file over 1 MB: of its first and last MB).  Not its
    blocks: ZFS reports a new file's only seconds later, with nothing written meanwhile."""
    out = {}
    for p in sorted(d.rglob("*")):
        st = p.lstat()
        what = [st.st_mode, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_nlink]
        if p.is_file():
            with open(p, "rb") as f:
                h = hashlib.sha256(f.read(1 << 20))
                f.seek(max(0, st.st_size - (1 << 20)))
                h.update(f.read(1 << 20))
            what.append(h.hexdigest())
        elif not p.is_symlink():
            what[1:4] = what[2:4]
        out[str(p.relative_to(d))] = what
    return out


def sparse(p: Path, size: int, head: bytes = b"GGUF real") -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        f.write(head[:size])
        f.truncate(size)


class TestRealModelFolders(PreviewRun):
    """A preview over folders that hold real models, "yes" to every question: nothing there changes."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = Path(self.tmp.name).resolve()
        self.fake, self.models = fake_install(d), d / "models"
        self.models.mkdir()

    def walk(self, a, prev=None, newer=0):
        choose = maya.choose
        before = model_state(self.models)
        guards = []

        class Guard(sp.preview_guard.Guard):
            def __init__(g, root):
                super().__init__(root)
                guards.append(g)
        with patch.object(sp.preview_guard, "Guard", Guard), \
                patch.object(maya, "ask", lambda q, choices, default, yes: "y" if "y" in choices else default), \
                patch.object(maya, "choose", lambda q, i, o, default, yes, outro=(): newer if q.startswith("A newer")
                             else choose(q, i, o, default, yes, outro)):
            rc, exc, text = self.run_preview(self.fake, a, prev)
        self.assertEqual(before, model_state(self.models), "a preview changed a real model folder\n" + text[-3000:])
        self.assertEqual(guards[0].refused, [], text[-3000:])
        self.assertNotIn(str(guards[0].root) + "/disk", text)
        return rc, exc, text

    def deepseek(self):
        """(quant, its model, the earlier layout an upgrade replaces)"""
        for quant in maya.DS4_QUANTS:
            if quant in maya.DS4_EXL3:
                continue
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    m = maya.ds4_gguf_model(quant)
            except SystemExit:                         # (not published yet)
                continue
            for e in m["earlier"]:
                if e.get("upgrade"):
                    return quant, m, e
        self.fail("no DeepSeek quant with an upgrade")

    @NOT_MAC
    def test_deepseek_upgrade_keeps_the_old_files(self):
        quant, m, old = self.deepseek()
        d = self.models / "DeepSeek" / quant
        for n, size in old["files"].items():
            sparse(d / n, size)
        (d / "maya-ds4").mkdir()
        (d / "maya-ds4" / "ds4.txt").write_text("num_hidden_layers 1\n")
        args = dict(preview_pc="4x-t4", backend="cuda", model=maya.DS4, ds4_quant=quant)
        a = preview_args(model_dir=str(d), **args)
        maya.model_option(a)
        _rc, exc, text = self.walk(a)
        self.assertIsNone(exc, text[-3000:])
        self.assertIn(f"would delete {d}", text, text[-6000:])
        # the same folder named by the config before
        a = preview_args(**args)
        maya.model_option(a)
        prev = {"backend": "cuda", "args": ["--pack", str(d / "maya-ds4")], "installer": {
            "family": "deepseek", "quant": maya.DS4, "ds4_quant": quant, "models_dir": str(self.models),
            "model_dir": str(d)}}
        _rc, exc, text = self.walk(a, prev)
        self.assertIn(f"would delete {d}", text, text[-6000:])

    @NOT_MAC
    def test_deepseek_partial_download(self):
        quant, m, _old = self.deepseek()
        d = self.models / "DeepSeek" / quant
        names = list(m["files"])
        sparse(d / names[0], 1000)
        sparse(d / names[1], m["files"][names[1]])
        a = preview_args(preview_pc="4x-t4", backend="cuda", model=maya.DS4, ds4_quant=quant, model_dir=str(d))
        maya.model_option(a)
        _rc, exc, text = self.walk(a)
        self.assertIsNone(exc, text[-3000:])
        self.assertIn("would download", text)

    @NOT_MAC
    def test_minimax_pack(self):
        d = self.models / "mm3"
        quant = maya.recommended_mm3_quant() if hasattr(maya, "recommended_mm3_quant") else \
            next(q for q in maya.MM3_QUANTS if q != "exl3")
        for n, size in maya.mm3_gguf_entry(quant)["files"].items():
            sparse(d / n, size)
        (d / "maya-mm3").mkdir()
        (d / "maya-mm3" / "mm3.txt").write_text("mm3.real 1\n")
        a = preview_args(preview_pc="4x-t4", backend="cuda", model="MiniMax-M3.1-Flash", mm3_quant=quant, model_dir=str(d))
        maya.model_option(a)
        _rc, exc, text = self.walk(a)
        self.assertIsNone(exc, text[-3000:])
        shutil.rmtree(d / "maya-mm3")
        self.walk(a)

    @NOT_MAC
    def test_the_shipped_profile_goes_to_the_previews_folder(self):
        """A fresh install has no var/: the shipped expert ranking is copied into the preview's own, not refused."""
        got = []
        real = shutil.copyfile

        def copy(src, dst, **kw):
            if Path(dst).name == "expert-profile.bin":
                got.append(Path(dst))
            return real(src, dst, **kw)
        a = preview_args(preview_pc="4x-t4", backend="cuda", model="qwen3.8-flash-next")
        maya.model_option(a)
        with patch.object(maya.shutil, "copyfile", copy):
            _rc, exc, text = self.walk(a)
        self.assertIsNone(exc, text[-3000:])
        self.assertEqual(len(got), 1, text[-3000:])
        self.assertFalse(got[0].exists() or got[0].is_relative_to(self.models))

    def test_every_model_over_its_own_folder(self):
        """Each model with --model-dir / --gguf-dir on a folder with odd real files in it, and a config naming it."""
        for model in [m for m in MODELS if m]:
            for key in ("model_dir", "gguf_dir"):
                with self.subTest(model=model, key=key):
                    d = self.models / model / key
                    sparse(d / "part-00001-of-00002.gguf", 1000)
                    for n in ("pack/index.txt", "tokenizer/tokenizer.json", "var/sessions/a.bin", "metal/x.txt",
                              "pack-ud-q4_k_xl/index.txt", "maya-ds4/ds4.txt", "maya-mm3/mm3.txt"):
                        sparse(d / n, 40, b"real")
                    a = preview_args(preview_pc="4x-t4", backend="cuda", model=model, **{key: str(d)})
                    maya.model_option(a)
                    prev = {"backend": "cuda", "args": ["--session-dir", str(d / "var" / "sessions")], "env": {},
                            "installer": {"models_dir": str(self.models), "model_dir": str(d), "gguf_dir": str(d)}}
                    self.walk(a, prev)


class TestGuard(unittest.TestCase):
    """Every way to change a file outside the preview's folder is refused, and named; inside it works."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = Path(self.tmp.name).resolve()
        self.root, self.out = d / "root", d / "out"
        for p in (self.root, self.out / "sub", self.out / "tree" / "in"):
            p.mkdir(parents=True)
        self.f = self.out / "f"
        self.f.write_text("real")
        (self.out / "tree" / "in" / "g").write_text("real")

    def test_each_call_is_refused_outside(self):
        f, o, mine = self.f, self.out, self.root / "mine"
        mine.write_text("mine")
        link = self.root / "link"
        link.symlink_to(f)
        fd = os.open(self.out, os.O_RDONLY)
        self.addCleanup(os.close, fd)
        calls = {
            "open w": lambda: open(f, "w"), "open a": lambda: open(f, "a"), "open r+": lambda: open(f, "r+"),
            "open x": lambda: open(o / "new", "x"), "os.open": lambda: os.open(f, os.O_WRONLY),
            "os.open create": lambda: os.open(o / "new", os.O_CREAT), "Path.open": lambda: f.open("wb"),
            "write_text": lambda: f.write_text("x"), "write_bytes": lambda: f.write_bytes(b"x"),
            "mkdir": lambda: (o / "new").mkdir(), "makedirs": lambda: os.makedirs(o / "a" / "b"),
            "touch": lambda: f.touch(), "touch new": lambda: (o / "new").touch(), "utime": lambda: os.utime(f),
            "unlink": lambda: f.unlink(), "os.remove": lambda: os.remove(f), "dir_fd": lambda: os.unlink("f", dir_fd=fd),
            "rmdir": lambda: (o / "sub").rmdir(), "rename": lambda: f.rename(o / "g"),
            "rename in": lambda: os.rename(f, self.root / "g"), "rename out": lambda: os.rename(mine, o / "g"),
            "replace": lambda: os.replace(mine, f), "symlink": lambda: (o / "l").symlink_to(mine),
            "hard link": lambda: os.link(mine, o / "l"),
            "hard link in": lambda: os.link(f, self.root / "l", follow_symlinks=False),
            "truncate": lambda: os.truncate(f, 0), "truncate link": lambda: os.truncate(link, 0),
            "chmod": lambda: f.chmod(0o600), "chmod link": lambda: link.chmod(0o600), "mkfifo": lambda: os.mkfifo(o / "p"),
            "copyfile": lambda: shutil.copyfile(mine, f), "copy": lambda: shutil.copy(mine, o / "new"),
            "copy2": lambda: shutil.copy2(mine, o / "new"), "copytree": lambda: shutil.copytree(self.root, o / "new"),
            "move out": lambda: shutil.move(mine, o / "new"), "move in": lambda: shutil.move(f, self.root / "g"),
            "rmtree": lambda: shutil.rmtree(o / "tree", ignore_errors=True), "tempfile": lambda: tempfile.mkstemp(dir=o),
            "run": lambda: subprocess.run(["touch", str(o / "new")]), "system": lambda: os.system(f"touch {o / 'new'}"),
            "Popen": lambda: subprocess.Popen([sys.executable, "-c", "pass"]),
            "sysctl set": lambda: subprocess.run(["sysctl", "-n", "vm.none=1"]),
            "spawn": lambda: os.posix_spawn("/bin/true", ["true"], {}),
        }
        before = model_state(self.out)
        for name, call in calls.items():
            with self.subTest(name), sp.preview_guard.Guard(self.root) as g:
                with self.assertRaises(PermissionError) as e:
                    call()
                self.assertIn("refused in a preview", str(e.exception))
                self.assertTrue(g.refused)
                self.assertTrue(name in ("run", "system", "Popen", "spawn", "sysctl set") or str(self.out) in g.refused[0], g.refused)
            self.assertEqual(before, model_state(self.out), name)
        self.assertEqual(mine.read_text(), "mine")
        f.write_text("after")                                  # (a preview over: nothing is refused any more)

    def test_a_sysctl_value_is_read(self):
        with sp.preview_guard.Guard(self.root) as g:
            try:
                subprocess.run(["sysctl", "-n", "kern.ostype"], capture_output=True)
            except FileNotFoundError:
                pass                                           # (no sysctl here: it was not refused)
        self.assertEqual(g.refused, [])

    def test_the_mirror_takes_the_writes(self):
        self.root = self.root.resolve()
        before = model_state(self.out)
        with sp.preview_guard.Guard(self.root) as g:
            m = sp.preview_guard.Mirror(self.root, self.root / "install")
            d = m.folder(self.out)
            self.assertEqual((d / "f").read_text(), "real")
            with open(d / "f", "a") as f:
                f.write(" and more")
            self.assertEqual((d / "f").read_text(), "real and more")
            (d / "tree" / "in" / "g").write_text("mine")
            (d / "sub").rmdir()
            shutil.rmtree(d / "tree")
            os.link(d / "f", d / "h")
            self.assertEqual(m.shown(f"in {d / 'f'}"), f"in {self.f}")
            self.assertEqual(g.refused, [])
            shutil.rmtree(d)
        self.assertEqual(before, model_state(self.out))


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


class TestQwen4LadderOrder(unittest.TestCase):
    """PLAN-t40-support-141 item 11b: the quant ladder's order is sensible.  With more memory a card is never offered
    a SMALLER quant, and where a quant must spill to SSD the fallback serves the most context, not the largest quant -
    before the fix a 6 GB card (32 GB RAM) was offered the larger UD-Q4_K_XL at 32K while an 8 GB card one step up got
    the smaller UD-IQ3_XXS at 16x the context (REVIEW-RESULT item 11b)."""

    ORDER = ["ud-iq1_m", "ud-iq2_xxs", "ud-iq2_m", "ud-iq3_xxs", "ud-q4_k_xl", "ud-q6_k", "q8_0"]

    def test_the_low_card_is_not_offered_a_larger_worse_quant(self):
        from families import qwen4 as Q
        # (the bug's exact case: (6 GB, 32 RAM) offered ud-q4_k_xl at 32K where ud-iq3_xxs served 262K)
        for v in (6.0, 7.0, 7.5, 8.0):
            self.assertEqual(Q.best_quant("35b-a3b", [v], 32.0), "ud-iq3_xxs", v)
        # (the larger quant once RAM holds it - the existing pins, unchanged)
        self.assertEqual(Q.best_quant("35b-a3b", [15.0], 32.0), "ud-q4_k_xl")
        self.assertEqual(Q.best_quant("35b-a3b", [16.0], 32.0), "ud-q4_k_xl")

    def test_the_quant_never_downgrades_as_memory_grows(self):
        from families import qwen4 as Q
        rank = {q: i for i, q in enumerate(self.ORDER)}
        prev, prev_v = -1, None
        for i in range(85):
            v = round(6.0 + 0.5 * i, 1)
            r = rank.get(Q.best_quant("35b-a3b", [v], 32.0), -1)
            self.assertGreaterEqual(r, prev, f"the quant downgraded at {v} GB (was {prev}, now {r})")
            prev, prev_v = r, v


if __name__ == "__main__":
    unittest.main()