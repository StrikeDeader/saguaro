"""tools/test_setup_qwen4.py - the Qwen4 family in the setup: the catalog (tools/qwen4/models.json) and its memory fit
(tools/qwen4_fit.py), the names and ids (maya_quants), the model question's row, the config it writes (QFN's engine,
the model in the installer record), and tools/qwen4_dayone.py's dry run (nothing written, the token never shown).

    python -m unittest tools.test_setup_qwen4 -v
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import saguaro as maya  # noqa: E402
import maya_quants as Q  # noqa: E402
from families import qwen4 as F  # noqa: E402
try:
    import qwen4_dayone as D  # noqa: E402
except ModuleNotFoundError as _e:      # (regex, via strata_tokenizer: without it this module fails to import)
    D, _dayone_missing = None, _e.name
else:
    _dayone_missing = ""


# (a test that leaves ROOT as the checkout keeps the model state it writes in a scratch folder, not <checkout>/var)
_real_state, _scratch = maya.install_state, tempfile.mkdtemp()


def _scratch_state(model_dir, old=None):
    if maya.ROOT == ROOT:
        return Path(_scratch) / Path(model_dir).name
    return _real_state(model_dir, old)


maya.install_state = _scratch_state


def released(*keys):
    """The catalog with these models released (repo kept, or a stand-in for the placeholder)."""
    cat = F.catalog()
    for k in keys:
        cat["models"][k]["released"] = True
        cat["models"][k]["repo"] = cat["models"][k]["repo"] or f"Qwen/{cat['models'][k]['name']}"
    return mock.patch.object(F, "catalog", lambda: cat)


def args(**kw):
    base = dict(model=maya.QWEN4, qwen4_key=None, model_dir=None, models_dir=None, gguf_dir=None, draft=None,
                backend="cuda", yes=True, check=False, port=None, host=None, api_key=None, env=[], context=None,
                gpus=None, gpu=None, nvcc=None, repack=False, parallel=None, drafting=None, vram_reserve_mib=None,
                qwen4_quant=None)
    base.update(kw)
    return SimpleNamespace(**base)


@contextlib.contextmanager
def next_model():
    """The catalog with a synthetic unreleased dense model ("next", the old 27b's shape): the compiled engine is built
    for Qwen4-35B-A3B's sizes alone and the catalog names no other, so the day-one, "not released" and dense-fit paths
    need one - both catalog readers patched (qwen4_fit's and maya_quants's)."""
    cat = F.catalog()
    cat["models"]["next"] = {
        "name": "Qwen4-Next", "repo": "Qwen/Qwen4-Next", "released": False, "kind": "dense",
        "architectures": ["Qwen4ForConditionalGeneration", "Qwen4ForCausalLM"],
        "params_b": 27, "active_b": 27,
        "geometry": {"intermediate_size": 12288, "full_attention_interval": 4, "num_hidden_layers": 64},
        "quants": {"q4_k_m": {"type": "Q4_K_M", "bpw": 4.9}, "q6_k": {"type": "Q6_K", "bpw": 6.6},
                   "q8_0": {"type": "Q8_0", "bpw": 8.5}},
        "default_quant": "q4_k_m"}
    with mock.patch.object(F, "catalog", lambda: cat), mock.patch.object(Q, "qwen4_catalog", lambda: cat):
        yield cat


class Catalog(unittest.TestCase):
    def test_entries(self):
        cat = F.catalog()
        self.assertEqual(set(cat["models"]), {"35b-a3b"})          # (the compiled engine's sizes alone)
        for k, m in cat["models"].items():
            self.assertIn(m["default_quant"], m["quants"], k)
            self.assertIn(m["kind"], ("moe", "dense"), k)
            self.assertTrue(m["name"].startswith("Qwen4"), k)
            for q, e in m["quants"].items():
                self.assertEqual(q, e["type"].lower(), k)
                if F.published(k):   # (the model, then its n-gram table - or "roles" saying what each file holds)
                    r = F.roles(k, q)
                    self.assertEqual(set(r), set(e["files"]), q)
                    self.assertIn("model", " ".join(r.values()), q)
                    self.assertEqual(bool(e.get("engram_bytes")), "model+table" in r.values(), q)
                    if not e.get("roles"):
                        self.assertEqual(len(e["files"]), 2, q)
                    self.assertTrue(all(len(v[1]) == 64 for v in e["files"].values()), q)
                else:
                    self.assertGreater(e["bpw"], 1)
            self.assertFalse(m["released"] and not m["repo"], f"{k}: released needs a repo")
            self.assertNotIn("path", m, k)                           # (the compiled engine is the only path)
        self.assertEqual(len(cat["llama_cpp"]["commit"]), 40)
        self.assertEqual(cat["contexts"][-1], 1048576)                # (its native 1M)

    def test_released(self):
        self.assertEqual(F.released(), ["35b-a3b"])
        with next_model(), released("next"):
            self.assertEqual(F.released(), ["35b-a3b", "next"])

    def test_the_real_35b(self):
        """Qwen/Qwen4-35B-A3B as released: unsloth's GGUFs pinned, UD-Q4_K_XL the default, every quant's n-gram table
        its second file, the drafter and the picture tower files of their own, both off for now."""
        m = F.model("35b-a3b")
        self.assertEqual((m["repo"], m["gguf"]["repo"]), ("Qwen/Qwen4-35B-A3B", "unsloth/Qwen4-35B-A3B-GGUF"))
        self.assertEqual(m["default_quant"], "ud-q4_k_xl")
        self.assertEqual(F.files("35b-a3b", "ud-q4_k_xl")[0][:2],
                         ("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 24719106144))
        self.assertEqual(F.files("35b-a3b", "ud-q4_k_xl")[1][1], 11520258240)
        self.assertEqual(F.files("35b-a3b", "ud-q6_k_xl")[1][1], 21760487616)   # (its Q8_0 table)
        self.assertEqual(F.offered("35b-a3b"), ["ud-iq1_m", "ud-iq2_xxs", "ud-iq2_m", "ud-iq3_xxs", "ud-q4_k_xl",
                                                "ud-q6_k", "q8_0"])
        q8 = m["quants"]["q8_0"]   # (ggml-org's re-upload of 12-04: a header shard, the table + weights, the rest)
        self.assertEqual((q8["repo"], list(q8["files"])), ("ggml-org/Qwen4-35B-A3B-GGUF",
                         [f"Qwen4-35B-A3B-Q8_0-0000{i}-of-00003.gguf" for i in (1, 2, 3)]))
        self.assertEqual([v[0] for v in q8["files"].values()], [10948032, 42619392576, 6373625248])
        self.assertEqual(list(F.roles("35b-a3b", "q8_0").values()), ["header", "model+table", "model"])
        self.assertEqual((m["geometry"]["num_experts"], m["geometry"]["num_experts_per_tok"]), (256, 8))
        self.assertTrue(m["drafting"] and m["pictures"])           # (the runtime driver drafts and reads pictures)
        self.assertIn("mtp-Qwen4-35B-A3B-Q8_0.gguf", m["mtp"]["files"])
        self.assertIn("mmproj-F16.gguf", m["mmproj"]["files"])

    def test_architectures_match_the_converter(self):
        """Every architecture the catalog names is one llama.cpp PR 33626 registers for the qwen4exp converter."""
        pr = {"Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration", "Qwen4MoeForCausalLM",
              "Qwen4MoeForConditionalGeneration", "Qwen4ForCausalLM", "Qwen4ForConditionalGeneration"}
        for m in F.models().values():
            self.assertLessEqual(set(m["architectures"]), pr, m["name"])


class Fit(unittest.TestCase):
    def test_moe_one_card_or_split(self):
        f = F.fit("35b-a3b", "ud-q4_k_xl", [15.0], 64)
        self.assertTrue(f["runs"])
        self.assertEqual(f["where"], "ram")
        self.assertIn("computed on the CPU", f["why"])
        self.assertIn("n-gram table in RAM", f["why"])
        self.assertEqual(F.fit("35b-a3b", "ud-q4_k_xl", [15.0] * 2, 128)["where"], "vram")  # (--split-gpus 2)
        self.assertEqual(F.fit("35b-a3b", "ud-iq1_m", [15.0], 64)["where"], "vram")         # (whole on a T4 at 64K)

    def test_engram_table_is_ram_not_vram(self):
        """The n-gram table never costs VRAM; short of RAM it is read from the SSD on demand (still runs)."""
        a, b = F.fit("35b-a3b", "ud-q4_k_xl", [24.0], 96), F.fit("35b-a3b", "ud-q6_k_xl", [24.0], 96)
        self.assertEqual(a["per_card_gib"], F.fit("35b-a3b", "ud-q4_k_xl", [24.0], 96)["per_card_gib"])
        self.assertAlmostEqual(b["engram_gib"], 21760487616 / F.GIB, places=1)
        small = F.fit("35b-a3b", "ud-q4_k_xl", [24.0], 32)
        self.assertTrue(small["runs"])
        self.assertIn("read from the SSD on demand", small["why"])

    def test_dense_splits_vram_only(self):
        """A dense model: all of it in VRAM, split across cards (--split-gpus) - RAM does not help it.  (Synthetic:
        the compiled engine is built for Qwen4-35B-A3B's sizes alone; the catalog names no dense model.)"""
        with next_model():
            self.assertFalse(F.fit("next", "q4_k_m", [15.0], 251)["runs"])
            self.assertTrue(F.fit("next", "q4_k_m", [15.0] * 2, 64)["runs"])
            self.assertTrue(F.fit("next", "q6_k", [24.0], 32)["runs"])       # (a Tesla P40)
            self.assertFalse(F.fit("next", "q8_0", [15.0] * 2, 64)["runs"])
            self.assertEqual(F.max_cards("next"), F.MAX_GROUP)
        self.assertEqual(F.max_cards("35b-a3b"), F.MAX_GROUP)          # (the compiled MoE splits too)

    def test_print_path(self):
        with tempfile.TemporaryDirectory() as t:
            exe = Path(t) / "saguaro-qfn-qwen4"
            exe.write_text("#!/bin/sh\necho 'loading'\n"
                           "echo '{\"path\": \"compiled\", \"row\": \"qwen4-35b-a3b\", \"dims\": {\"n_expert\": 256}}'\n")
            exe.chmod(0o755)
            got = F.print_path(exe, "x.gguf")
            self.assertEqual((got["path"], got["row"]), ("compiled", "qwen4-35b-a3b"))
            exe.write_text("#!/bin/sh\necho '{\"path\": \"refused\", \"reason\": \"dims\"}'\nexit 1\n")
            self.assertEqual(F.print_path(exe, "x.gguf")["path"], "refused")
            self.assertIsNone(F.print_path(Path(t) / "none", "x.gguf")["path"])

    def test_peer_group(self):
        cards = [{"index": i} for i in range(4)]
        self.assertEqual([g["index"] for g in F.peer_group(cards, lambda g: g["index"] // 2)], [0, 1])
        self.assertEqual(len(F.peer_group(cards, lambda g: None)), 4)

    def test_mac(self):
        # (the Metal fit with --no-kv-grow: the working set is min(0.85, 0.78) of the RAM; the dense weights, the
        # whole context's q8_0 K/V and 3 GiB on the GPU, then the experts layer by layer, the rest on the CPU; the RAM
        # holds it all but the n-gram table's cold rows)
        ws = 0.85 * 32
        self.assertAlmostEqual(F.metal_kv_gib("35b-a3b", 262144), 3.32, places=2)   # (measured: 2720 + 680 MiB)
        fixed = lambda q, c, w=ws, r=32: F.fit("35b-a3b", q, [w], r, "metal", ctx=c, grow=False)
        self.assertEqual(fixed("ud-iq3_xxs", 262144)["where"], "vram")
        self.assertEqual(fixed("ud-q4_k_xl", 131072)["where"], "ram")
        self.assertEqual(fixed("ud-q4_k_xl", 262144)["where"], "ssd")
        self.assertEqual(fixed("ud-q4_k_xl", 262144, 0.85 * 64, 64)["where"], "vram")
        for g in (False, True):
            f = F.fit("35b-a3b", "ud-q4_k_xl", [0.85 * 8], 8, "metal", ctx=262144, grow=g)
            self.assertFalse(f["runs"])
            self.assertIn("GPU's share", f["why"])

    def test_mac_grow(self):
        # (the engine's default: the K/V made by steps of 32K, 64K, ... as a conversation grows, each step placing the
        # experts anew; judged where a conversation starts - UD-Q4_K_XL keeps every expert on the GPU at the first step
        # on a 32 GB M2 Max (the engine, from the GGUF's exact sizes: up to 32K), and a full 256K conversation moves some
        # to the CPU; the fit counts the file's MTP block too, so it says 32K)
        ws = 0.85 * 32
        self.assertEqual(F.metal_steps(262144), [32768, 65536, 131072, 262144])
        self.assertEqual(F.metal_steps(100000), [32768, 65536, 100000])
        self.assertEqual(F.metal_steps(32768), [32768])
        self.assertAlmostEqual(F.metal_compute_gib(262144), 1.16, places=2)
        self.assertEqual(F.metal_compute_gib(32768), 0.52)
        q4 = F.fit("35b-a3b", "ud-q4_k_xl", [ws], 32, "metal", ctx=262144)
        self.assertEqual((q4["where"], q4["first_ctx"], q4["spill_gib"]), ("vram", 32768, 0.0))
        self.assertGreater(q4["full_spill_gib"], 2.0)
        self.assertIn("up to 32K tokens of a conversation", q4["why"])
        iq3 = F.fit("35b-a3b", "ud-iq3_xxs", [ws], 32, "metal", ctx=262144)   # (no step moves an expert: 256K at once)
        self.assertEqual((iq3["where"], iq3["first_ctx"], iq3["full_spill_gib"], iq3["tail_gib"]), ("vram", 262144, 0.0, 0.0))
        self.assertNotIn("grows", iq3["why"])
        pics = F.fit("35b-a3b", "ud-q4_k_xl", [ws], 32, "metal", ctx=262144, vision=True)
        self.assertEqual(pics["where"], "ram")
        self.assertGreater(pics["tail_gib"], 1.0)
        self.assertIn("macOS pages", pics["why"])
        small = F.fit("35b-a3b", "ud-q4_k_xl", [ws], 32, "metal", ctx=32768)
        self.assertEqual((small["first_ctx"], small["full_spill_gib"]), (32768, 0.0))
        # (the default context: a full conversation's last step must fit the RAM - UD-Q4_K_XL's 256K step swapped hard
        # on the M2 Max 32 GB, 202 tok/s read and 20 tok/s written at 200K; its 128K step read 110K at 475 and wrote 32)
        self.assertGreater(q4["tail_gib"], 0.0)
        self.assertEqual(q4["pages_past"], 131072)
        self.assertIn("past 128K macOS pages", q4["why"])
        self.assertEqual(F.metal_context("35b-a3b", "ud-q4_k_xl", ws, 32), 131072)
        self.assertEqual(F.metal_context("35b-a3b", "ud-q4_k_xl", ws, 32, grow=False), 131072)
        self.assertEqual(F.fit("35b-a3b", "ud-q4_k_xl", [ws], 32, "metal", ctx=131072)["tail_gib"], 0.0)
        self.assertEqual(F.metal_context("35b-a3b", "ud-iq3_xxs", ws, 32), 262144)

    def test_mac_vision(self):
        # (pictures: vision-qfn's METAL_VISION_GIB beside the engine; UD-IQ3_XXS at 256K q8_0 keeps every expert in the
        # 25 GiB working set of a 32 GB M2 Max, with ~0.9 GiB to spare; UD-Q4_K_XL's default context halves to 64K)
        ws = 0.85 * 32
        self.assertEqual(F.METAL_VISION_GIB, 1.2)
        for w in (ws, 0.78 * 32):
            f, g = (F.fit("35b-a3b", "ud-iq3_xxs", [w], 32, "metal", ctx=262144, vision=v) for v in (False, True))
            self.assertEqual((f["where"], g["where"]), ("vram", "vram"))
            self.assertAlmostEqual(g["per_card_gib"] - f["per_card_gib"], 1.2, places=1)
        self.assertEqual(F.fit("35b-a3b", "ud-iq3_xxs", [24.0], 32, "metal", ctx=262144, vision=True, grow=False)["where"], "ram")
        self.assertEqual(F.fit("35b-a3b", "ud-iq3_xxs", [24.0], 32, "metal", ctx=262144, vision=True)["where"], "vram")
        self.assertEqual(F.metal_context("35b-a3b", "ud-iq3_xxs", ws, 32, vision=True), 262144)
        self.assertEqual(F.metal_context("35b-a3b", "ud-q4_k_xl", ws, 32, vision=True, grow=False), 65536)
        self.assertEqual(F.metal_context("35b-a3b", "ud-q4_k_xl", ws, 32, grow=False), 131072)
        self.assertEqual(F.metal_context("35b-a3b", "ud-q4_k_xl", ws, 32, vision=True), 131072)

    def test_ssd_and_too_little_ram(self):
        self.assertEqual(F.fit("35b-a3b", "q8_0", [16.0], 32)["where"], "ssd")
        self.assertFalse(F.fit("35b-a3b", "ud-q4_k_xl", [16.0], 4)["runs"])

    def test_real_file_size_wins(self):
        with tempfile.NamedTemporaryFile() as t:
            t.truncate(1 << 30)
            self.assertAlmostEqual(F.weights_gib("35b-a3b", "ud-q4_k_xl", Path(t.name)), 1.0)

    def test_best_quant(self):
        self.assertEqual(F.best_quant("35b-a3b", [24.0], 96), "ud-q4_k_xl")   # (the default: larger only by choice)
        self.assertEqual(F.best_quant("35b-a3b", [15.0], 16), "ud-iq3_xxs")   # (16 GB of RAM: the quality floor, never under IQ3_XXS)

    def test_layer_split(self):
        self.assertIsNone(F.layer_split("35b-a3b", [{"vram_gb": 15}]))
        self.assertEqual(F.layer_split("35b-a3b", [{"vram_gb": 15}] * 4), "11,22,33")   # (the head on the last card)
        self.assertEqual(F.layer_split("35b-a3b", [{"vram_gb": 15}] * 2), "22")
        # (the first later card starts at layer 2 or later: layers 0-1, the PLE layer, stay on the first card)
        self.assertEqual(F.layer_split("35b-a3b", [{"vram_gb": 1}, {"vram_gb": 100}]), "2")

    def test_table(self):
        t = F.table()
        for h in F.HARDWARE:
            self.assertIn(h, t.splitlines()[0])
        self.assertIn("Qwen4-35B-A3B Q8_0", t)


class QualityFloor(unittest.TestCase):
    def test_never_recommends_under_iq3_xxs_where_it_runs(self):
        for card, ram in ((8.0, 16), (8.0, 12), (8.0, 10), (6.0, 16), (6.0, 12), (8.0, 32), (12.0, 16)):
            self.assertEqual(F.best_quant("35b-a3b", [card], ram), "ud-iq3_xxs", (card, ram))

    def test_above_the_floor_the_page_cache_decides(self):
        self.assertEqual(F.best_quant("35b-a3b", [16.0], 32), "ud-q4_k_xl")   # (9.4 GiB of SSD share fits the spare cache)
        self.assertEqual(F.best_quant("35b-a3b", [16.0], 16), "ud-iq3_xxs")   # (it would not)
        self.assertEqual(F.best_quant("35b-a3b", [24.0], 64), "ud-q4_k_xl")

    def test_menu_notes(self):
        self.assertIn("weakest", F.quality_note("35b-a3b", "ud-iq1_m"))
        self.assertIn("weaker", F.quality_note("35b-a3b", "ud-iq2_m"))
        self.assertEqual(F.quality_note("35b-a3b", "ud-iq3_xxs"), "")


class Ladder(unittest.TestCase):
    """The quant menu: one row per card size, each picked by the fit (model file + K/V at the default context +
    buffers + reserve on one card; the n-gram table in RAM), and the default per card."""
    CARDS = {8: 7.6, 12: 11.6, 16: 15.6, 20: 19.6, 24: 23.6, 32: 31.6}   # (what a card of that size reports, GB)

    def test_the_ladder_keeps_the_larger_quant_where_it_costs_nothing(self):
        """16 GB of RAM holds no row's context: the smallest row only where the larger one would spill off the cards."""
        for cards, ram, want in (([6.0], 16, "ud-iq3_xxs"), ([16.0], 16, "ud-iq3_xxs"), ([24.0], 16, "ud-iq3_xxs"),
                                 ([48.0], 16, "ud-q4_k_xl"), ([16.0, 16.0], 16, "ud-q4_k_xl"),
                                 ([48.0, 48.0], 16, "ud-q4_k_xl"), ([8.0], 32, "ud-iq3_xxs"), ([48.0], 32, "ud-q4_k_xl")):
            self.assertEqual(F.ladder_default("35b-a3b", cards, ram), want, (cards, ram))

    def test_each_tier_pick_fits_its_card(self):
        for q in F.offered("35b-a3b"):
            card = F.ladder_card("35b-a3b", q)
            if card is None:
                continue
            f = F.fit("35b-a3b", q, [self.CARDS[card]], 96)
            self.assertTrue(f["runs"] and f["where"] in ("vram", "ram"), (q, f))
            if card >= 16:                                            # (smaller cards: part of it in RAM)
                self.assertLessEqual(f["spill_gib"], 0.25 * f["weights_gib"], (q, f))   # (most of it on the card)
            bigger = F.offered("35b-a3b")[F.offered("35b-a3b").index(q) + 1]
            if F.ladder_card("35b-a3b", bigger):                       # (the next row is too big for this card)
                self.assertTrue(F.fit("35b-a3b", bigger, [self.CARDS[card]], 96)["spill_gib"] > 0, (q, bigger))

    def test_nearly_whole_on_the_card_where_the_ladder_says(self):
        """At the catalog's 64K the resident K/V window (0.3 GiB) beside it: at most about a GB of experts on the CPU."""
        for q, card in (("ud-iq3_xxs", 20), ("ud-q6_k", 32)):
            self.assertLessEqual(F.fit("35b-a3b", q, [self.CARDS[card]], 96)["spill_gib"], 1.5, q)

    def test_default_is_q4_where_ram_holds_the_rest(self):
        """UD-Q4_K_XL wherever RAM holds its CPU-side experts + its n-gram table + 8 GB (measured: one T4 with 70 % of
        the experts in pinned RAM writes 43.6 tok/s); smaller only when RAM is short - then the largest RAM + VRAM
        hold."""
        for card in self.CARDS.values():
            self.assertEqual(F.best_quant("35b-a3b", [card], 96), "ud-q4_k_xl", card)
        self.assertEqual(F.best_quant("35b-a3b", [15.0], 64), "ud-q4_k_xl")        # (a Tesla T4)
        self.assertEqual(F.best_quant("35b-a3b", [15.0], 48), "ud-q4_k_xl")        # (at 256K: 21 + 10.7 + 8 GiB)
        self.assertEqual(F.best_quant("35b-a3b", [24.0], 32), "ud-q4_k_xl")        # (a Tesla P40)
        self.assertEqual(F.best_quant("35b-a3b", [15.0], 32), "ud-q4_k_xl")        # (RAM short of 1M's pinned K/V:
                                                                                     #  the default still holds at 256K)
        self.assertEqual(F.best_quant("35b-a3b", [7.6], 16), "ud-iq3_xxs")         # (nothing holds: not the smallest, the quality floor)
        self.assertEqual(F.best_quant("35b-a3b", [15.0], 16), "ud-iq3_xxs")        # (the quality floor: not the IQ2 that fits whole)
        self.assertEqual(F.best_quant("35b-a3b", [0.85 * 32], 32, "metal"), "ud-iq3_xxs")   # (a 32 GB M2 Max: all on the GPU)
        self.assertEqual(F.best_quant("35b-a3b", [0.85 * 64], 64, "metal"), "ud-q4_k_xl")
        self.assertEqual(F.metal_context("35b-a3b", "ud-iq3_xxs", 0.85 * 32, 32), 262144)
        self.assertEqual(F.metal_context("35b-a3b", "ud-q4_k_xl", 0.85 * 32, 32), 131072)
        q = F.best_quant("35b-a3b", [15.0], 32)
        f = F.fit("35b-a3b", q, [15.0], 32, ctx=F.default_context("35b-a3b", [15.0], quant=q))
        self.assertGreaterEqual(32, f["spill_gib"] + F.engram_gib("35b-a3b", q) + F.RAM_HEADROOM_GIB)

    def test_q8_0_three_shards_table_inside(self):
        """ggml-org's Q8_0: shard 1 a header (11 MB), shard 2 the IQ4_NL n-gram table (11520258048 B) and weights, shard
        3 the rest - the weights are every byte but the table, wherever it sits (not "shard 1 = model")."""
        f = F.fit("35b-a3b", "q8_0", [23.6], 96)
        self.assertAlmostEqual(F.engram_gib("35b-a3b", "q8_0"), 11520258048 / F.GIB, places=6)
        self.assertAlmostEqual(F.weights_gib("35b-a3b", "q8_0"), (10948032 + 42619392576 + 6373625248 - 11520258048) / F.GIB,
                               places=6)
        self.assertEqual(f["where"], "ram")
        self.assertEqual(F.file_name("35b-a3b", "q8_0"), "Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf")
        self.assertGreater(F.quant_bytes("35b-a3b", "q8_0"), F.quant_bytes("35b-a3b", "ud-q6_k_xl"))   # (still the top row)

    def test_roles(self):
        """unsloth's pair without "roles": the model, then the table; a bad "roles" is refused, not guessed."""
        self.assertEqual(list(F.roles("35b-a3b", "ud-q4_k_xl").values()), ["model", "table"])
        self.assertAlmostEqual(F.engram_gib("35b-a3b", "ud-q4_k_xl"), 11520258240 / F.GIB, places=6)
        self.assertEqual(F.quant_bytes("35b-a3b", "ud-q4_k_xl"), 24719106144)
        cat = F.catalog()
        q8 = cat["models"]["35b-a3b"]["quants"]["q8_0"]
        q8["roles"] = dict(q8["roles"], **{"Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf": "weights"})
        with mock.patch.object(F, "catalog", lambda: cat), self.assertRaises(ValueError):
            F.roles("35b-a3b", "q8_0")

    def test_aliases(self):
        for name, q in (("q4", "ud-q4_k_xl"), ("Q8", "q8_0"), ("UD-IQ2_M", "ud-iq2_m"), ("ud-q6_k", "ud-q6_k"),
                        ("Q8_0", "q8_0"), ("q9", None)):
            self.assertEqual(F.resolve_quant("35b-a3b", name), q, name)
        self.assertEqual(Q.resolve("qwen4-35b-a3b-q8"), ("qwen4", "35b-a3b-q8_0"))

    def test_menu_rows(self):
        # (REVIEW-RESULT F1: the quant question is the tree where the tree's catalog covers the model - the
        #  curated picks, the flow's own rec (Q4F.best_quant) marked.  The flat menu's rows - the ladder's one
        #  per card size with the download GB and the KLD - stand on the path the tree does not cover: a GGUF
        #  of the user's own; both surfaces pin the same answer.)
        seen = {}

        def choose(title, intro, rows, default, yes):
            seen[title] = (rows, default)
            return default
        with mock.patch.object(maya, "choose", choose):
            got = maya.qwen4_choice(args(qwen4_key=None), {}, [{"vram_gb": 15.6}], 96, "cuda")
        self.assertEqual(got, ("35b-a3b", "ud-q4_k_xl"))
        self.assertIn("Which Qwen4-35B-A3B file?", seen)               # (the tree's question)
        rows, default = seen["Which Qwen4-35B-A3B file?"]
        self.assertEqual(rows[default][1], "recommended for this PC")  # (the tree's mark - the flow's rec)
        seen = {}
        with mock.patch.object(maya, "choose", choose):
            got = maya.qwen4_choice(args(qwen4_key=None, gguf_dir="/x"), {}, [{"vram_gb": 15.6}], 96, "cuda")
        rows, default = seen["Which quant?"]
        self.assertEqual(len(rows), 7)
        self.assertEqual(got, ("35b-a3b", "ud-q4_k_xl"))
        self.assertEqual(rows[default][1], "recommended")
        labels = [r[0] for r in rows]
        self.assertEqual(labels[4], "UD-Q4_K_XL - 36.2 GB download, for 24 GB cards (~5.7 bits a weight)")   # (its own MTP block)
        self.assertEqual(labels[6], "Q8_0 - 51.0 GB download, the most accurate, experts beside the card in RAM "
                                    "(KLD 0.036 (94.0 % same top token, ggml-org's README))")
        self.assertIn("for 8 GB cards", labels[0])
        self.assertEqual(rows[0][1], "all of it on this card")                    # (UD-IQ1_M on 16 GB)

    def test_flag(self):
        self.assertEqual(maya.qwen4_choice(args(qwen4_quant="q8"), {}, [], 0, "cuda"), ("35b-a3b", "q8_0"))
        self.assertEqual(maya.choose_family(args(model=None, qwen4_quant="q4"), {}), "qwen4")
        with mock.patch.object(maya, "fail", side_effect=SystemExit) as f, self.assertRaises(SystemExit):
            maya.qwen4_choice(args(qwen4_quant="q9"), {}, [], 0, "cuda")
        self.assertIn("--qwen4-quant q9", f.call_args[0][0])

    def test_q8_downloads_from_ggml_org(self):
        ent = maya.qwen4_entry("35b-a3b", "quant", "q8_0")
        self.assertEqual((ent["repo"], ent["folder"], ent["revision"]),
                         ("ggml-org/Qwen4-35B-A3B-GGUF", "", "06c1bf24df22f0045948928730f4ac8169a81f30"))
        self.assertEqual(list(ent["files"]), [f"Qwen4-35B-A3B-Q8_0-0000{i}-of-00003.gguf" for i in (1, 2, 3)])
        self.assertAlmostEqual(ent["download_gb"], (10948032 + 42619392576 + 6373625248) / 1e9, places=6)
        self.assertIn("ggml-org/Qwen4-35B-A3B-GGUF/resolve/06c1bf24df22f0045948928730f4ac8169a81f30/"
                      "Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf", maya.file_url(ent, "Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf"))
        self.assertIn("unsloth/Qwen4-35B-A3B-GGUF/resolve/400b9113d44de8dfb8541a690aebbeaf8f597d3b/UD-Q4_K_XL/",
                      maya.file_url(maya.qwen4_entry("35b-a3b", "quant", "ud-q4_k_xl"),
                                    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"))


class MacParallel(unittest.TestCase):
    """Answers at once on a Mac (mac-batch2): asked 1-3, default 2 or the earlier config's value; above 3 refused."""
    def run_(self, par, old, answer=None):
        a = SimpleNamespace(parallel=par, yes=True)
        asked = []
        def ask(q, opts, dflt, yes):
            asked.append((q, opts, dflt))
            return answer or dflt
        with mock.patch.object(maya, "ask", side_effect=ask), mock.patch.object(maya, "ok"), \
                contextlib.redirect_stdout(io.StringIO()):
            return maya.parallel_qwen4_mac(a, old), asked

    def test_default_two(self):
        n, asked = self.run_(None, {})
        self.assertEqual(n, 2)
        self.assertEqual(asked[0][1], ["1", "2", "3"])
        self.assertEqual(asked[0][2], "2")

    def test_keeps_earlier_value(self):
        self.assertEqual(self.run_(None, {"parallel": 1})[0], 1)          # (a chosen 1 is kept)
        self.assertEqual(self.run_(None, {"parallel": 6})[1][0][2], "2")   # (out of the Mac's range: the default)

    def test_flag_not_asked(self):
        n, asked = self.run_(3, {})
        self.assertEqual((n, asked), (3, []))

    def test_above_cap_refused(self):
        with mock.patch.object(maya, "fail", side_effect=SystemExit), self.assertRaises(SystemExit):
            self.run_(4, {})


class Bench(unittest.TestCase):
    """./saguaro.sh --bench on a Qwen4 config: its prompt in Qwen4's own form (thinking off), the engine command the
    server would start (the compiled engine's args), its name line."""
    CFG = {"exe": "/s/build/qfn/saguaro-qfn", "model_name": "Qwen4-35B-A3B-UD-Q4_K_XL", "gpu": [0],
           "args": ["--native", "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "--max-context", "65536"],
           "installer": {"family": "qfn", "engine": "saguaro-qfn", "qwen4_model": "35b-a3b",
                         "qwen4_quant": "ud-q4_k_xl", "quant": "UD-Q4_K_XL", "qwen4_path": "compiled"}}

    def test_prompt(self):
        with tempfile.TemporaryDirectory() as t:
            try:
                fmt = maya.bench_chat(maya.setup_family(self.CFG), Path(t))
            except ModuleNotFoundError as e:               # (jinja2, via serve.frontend inside bench_chat)
                self.skipTest(f"{e.name} is not installed (./saguaro.sh --setup installs it into .venv)")
        self.assertEqual(fmt("hi"), "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                                    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>")

    def test_command_and_name(self):
        cmd, _ = maya.bench_start_command(self.CFG)
        self.assertEqual(cmd[:3], ["/s/build/qfn/saguaro-qfn", "--serve", "--native"])
        self.assertNotIn("--pack", cmd)
        self.assertEqual(maya.bench_model_name(self.CFG), "Qwen4-35B-A3B-UD-Q4_K_XL UD-Q4_K_XL")


    def test_report_takes_its_speed_lines(self):
        lines = ["saguaro serve: session 0: prompt 9000 tokens = 2000 reused + 7000 read in 3500 ms (2000.0 tok/s), "
                 "120 generated in 2400 ms (50.0 tok/s) (stop)",
                 "saguaro serve: session dir: 3 files"]
        self.assertEqual(maya.speed_lines(lines), [lines[0]])

    def test_calibrate_routes_to_qfns_own(self):
        # the compiled engine is QFN's: --calibrate runs QFN's hardware tuning and its drafter's on/off check, and
        # --speed-calibration the drafter check - as for a Flash-Next config (the runtime path's skip is gone)
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "saguaro-qwen4.json"
            p.write_text(json.dumps(self.CFG), encoding="utf-8")
            with mock.patch.object(maya, "qfn_calibrate_config", return_value=True) as qfn, \
                 mock.patch.object(maya, "qfn_draft_calibration", return_value=True) as draft:
                self.assertTrue(maya.calibrate_config(p))
                self.assertTrue(maya.speed_calibration(p))
        self.assertTrue(qfn.called)
        self.assertTrue(draft.called)


class Context(unittest.TestCase):
    """The compiled engine's K/V (--kv int8) sits pinned in RAM as a conversation fills - the newest KV_RESIDENT cells
    of each layer on the cards (--kv-resident): the default context is the largest of the catalog's the quant runs at
    (its weights, that window and the buffers on the smallest card) and a full conversation's pinned K/V fits in the
    RAM the experts on the CPU leave."""

    def test_kv_bytes(self):
        self.assertEqual(F.kv_layers("35b-a3b"), 10)                          # (40 layers, every 4th full attention)
        self.assertAlmostEqual(F.kv_gib("35b-a3b", 32768), 0.32, places=2)    # (the resident window)
        self.assertAlmostEqual(F.kv_pinned_gib("35b-a3b", 262144), 2.58, places=2)
        self.assertAlmostEqual(F.kv_pinned_gib("35b-a3b", 1048576), 10.31, places=2)
        self.assertAlmostEqual(F.kv_pinned_gib("35b-a3b", 262144, 8), 8 * 2.58, places=1)

    def test_default_per_card(self):
        for vram in (7.6, 11.6, 15.0, 23.6, 47.6):
            self.assertEqual(F.default_context("35b-a3b", [vram], quant="ud-q4_k_xl", ram_gb=128), 1048576, vram)
        self.assertEqual(F.default_context("35b-a3b", [15.0], quant="ud-q4_k_xl", ram_gb=32), 524288)   # (RAM short)
        self.assertEqual(F.default_context("35b-a3b", [15.0], quant="ud-q4_k_xl", ram_gb=16), 32768)    # (no room)

    def test_the_setup_never_recommends_a_context_its_last_step_refuses(self):
        """(8, 10 and 12 GB cards with 64 GB of RAM: 1M was recommended, then "does not reach 1M" at step 9 - after the
        download and the build.  The recommended context goes through write_config_qwen4 itself.)"""
        q, seen = "ud-q4_k_xl", {}
        for vram in (8.0, 10.0, 12.0, 16.0, 24.0):
            for ram in (32, 64, 128):
                a = args()
                rec = F.default_context("35b-a3b", [vram], quant=q, ram_gb=ram,
                                        slot_holds=maya.qwen4_slot_holds(a, {}, "35b-a3b", "cuda", 1))
                seen[vram, ram] = rec
                with tempfile.TemporaryDirectory() as t:
                    t = Path(t)
                    d = t / "models" / "Q"
                    g, pack = d / F.file_name("35b-a3b", q), d / "pack"
                    (pack / "tokenizer").mkdir(parents=True)
                    g.write_bytes(b"")
                    pc = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": vram, "arch": "86", "name": "RTX"}]}
                    with mock.patch.object(maya, "ROOT", t), mock.patch.object(maya, "mem_gb", return_value=(ram, ram)), \
                            mock.patch.object(maya, "write_run_script", lambda p, port: p), \
                            contextlib.redirect_stdout(io.StringIO()):
                        cfg = maya.write_config_qwen4(a, pc, {}, "35b-a3b", q, [g], pack, rec, t / "models", d, {},
                                                      drafter=g)
                    self.assertIn(str(rec), json.loads(cfg.read_text())["args"], (vram, ram))
        # (8 GB: 262144, not 524288 - the give-way room excludes the card's 1 GiB slot budget the engine makes
        #  the expert cache after, qwen4_give_room_mib: 512K of K/V is 1 GiB too long for what the card backs)
        self.assertEqual([seen[v, 64] for v in (8.0, 10.0, 12.0, 16.0, 24.0)],
                         [262144, 524288, 524288] + [1048576] * 2)

    def test_the_slot_check_is_asked_only_where_the_writer_asks_it(self):
        for backend, cards in (("hip", 1), ("metal", 1), ("cuda", 2)):
            self.assertIsNone(maya.qwen4_slot_holds(args(), {}, "35b-a3b", backend, cards), (backend, cards))
        big = {"env": {"SAGUARO_ELASTIC_SLOTS_MIB": "16384"}}              # (a budget set by hand holds 1M)
        self.assertEqual(F.default_context("35b-a3b", [8.0], quant="ud-q4_k_xl", ram_gb=64,
                                           slot_holds=maya.qwen4_slot_holds(args(), big, "35b-a3b", "cuda", 1)), 1048576)

    def test_the_give_way_room_excludes_the_slot_budget(self):
        """The engine makes the expert cache at load AFTER the card's slot budget (SAGUARO_ELASTIC_SLOTS_MIB),
        so the setup's slot check prices the room minus that budget (qwen4_give_room_mib, as write_config_qfn
        prices its own room): the check adds the budget back, and a context is not counted against room twice -
        nor does one 1 GiB of K/V too long pass (paul-kv-giveway-164k nit 4)."""
        fitted = {"expert_room_gib": 6.5}
        self.assertEqual(maya.qwen4_give_room_mib(fitted, {}), int(6.5 * 1024) - 1024)
        self.assertEqual(maya.qwen4_give_room_mib(fitted, {"SAGUARO_ELASTIC_SLOTS_MIB": "4096"}),
                         int(6.5 * 1024) - 4096)
        self.assertEqual(maya.qwen4_give_room_mib({"expert_room_gib": 0.5}, {}), 0)   # (never negative)


class Names(unittest.TestCase):
    CFG = {"exe": "/b/qfn/saguaro-qfn", "model_name": "Qwen4-35B-A3B-UD-Q4_K_XL",
           "installer": {"family": "qfn", "engine": "saguaro-qfn", "qwen4_model": "35b-a3b",
                         "qwen4_quant": "ud-q4_k_xl"}}

    def test_config(self):
        self.assertEqual(Q.family_of(self.CFG), "qfn")              # (QFN's engine, its settings and pages)
        self.assertEqual(maya.setup_family(self.CFG), "qwen4")      # (the setup's model choice)
        self.assertEqual(Q.config_key(self.CFG), "35b-a3b-ud-q4_k_xl")
        self.assertEqual(Q.config_label(self.CFG), "Qwen4-35B-A3B · UD-Q4_K_XL")
        self.assertEqual(Q.display_names(self.CFG), ("Qwen4 35B A3B", "UD-Q4_K_XL"))
        self.assertEqual(Q.model_defaults(self.CFG), ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "high"))

    def test_hand_made_config(self):
        self.assertEqual(Q.display_names({"model_name": "Qwen4-35B-A3B-Q6_K"}), ("Qwen4 35B A3B", "Q6_K"))

    def test_ids(self):
        for name, want in (("qwen4", ("qwen4", None)), ("qwen4-35b-a3b", ("qwen4", "35b-a3b-ud-q4_k_xl")),
                           ("Qwen4-35B-A3B-UD-Q8_K_XL", ("qwen4", "35b-a3b-ud-q8_k_xl")),
                           ("qwen4-35b-a3b-ud-q6_k", ("qwen4", "35b-a3b-ud-q6_k")),
                           ("qwen4-35b-a3b-q9", None), ("qwen4-27b", None), ("qwen4-flash", None)):
            self.assertEqual(Q.resolve(name), want, name)
        self.assertEqual(Q.resolve("qwen3.8-flash-next"), ("qfn", "ud-q4_k_xl"))   # (QFN's untouched)
        self.assertEqual(Q.config_stem("qwen4", "35b-a3b-ud-q6_k"), "maya-qwen4-35b-a3b-ud-q6_k")
        self.assertEqual(Q.qwen4_setup_id("35b-a3b"), "qwen4-35b-a3b")
        self.assertEqual(Q.qwen4_setup_id("35b-a3b", "q8_0"), "qwen4-35b-a3b-q8_0")

    def test_model_option(self):
        a = args(model="qwen4-35b-a3b-ud-iq2_xxs")
        self.assertIsNone(maya.model_option(a))
        self.assertEqual((a.model, a.qwen4_key), (maya.QWEN4, "35b-a3b-ud-iq2_xxs"))
        self.assertEqual(maya.choose_family(a, {}), "qwen4")


class Setup(unittest.TestCase):
    def test_family(self):
        self.assertIn("qwen4", maya.FAMILIES)
        self.assertEqual(maya.FAMILIES.index("qwen4"), maya.FAMILIES.index("qfn") + 1)
        self.assertEqual(maya.family_target("qwen4"), maya.QFN_TARGET)
        self.assertIn("qwen4", maya.PARALLEL_FAMILIES)
        self.assertIsNone(maya.family_unavailable("qwen4", "metal"))   # (saguaro-qfn)
        # the streamed arena the setup writes is one the engine takes as it is (3 GB of the GPU's working set stays free)
        for ws in (26.8e9 / 2 ** 30, 0.85 * 32):   # (what Metal reports there; what the setup reads)
            for pics in (True, False):
                self.assertAlmostEqual(maya.qwen4_compiled_metal_arena_gib(ws, 32, pics) * 2 ** 30 / 1e9, 12.8, places=1)
        self.assertIsNotNone(maya.family_unavailable("hy4", "metal"))
        self.assertIsNone(maya.family_unavailable("qwen4", "cuda"))
        self.assertIn("pictures", maya.qwen4_about())

    def test_not_released_is_refused(self):
        with mock.patch.object(maya.Q4F, "released", return_value=[]), \
                mock.patch.object(maya, "fail", side_effect=SystemExit) as f, self.assertRaises(SystemExit):
            maya.qwen4_choice(args(), {}, [{"vram_gb": 15}], 64, "cuda")
        self.assertIn("no Qwen4 model is released yet", f.call_args[0][0])
        with next_model(), mock.patch.object(maya, "fail", side_effect=SystemExit) as f, \
                self.assertRaises(SystemExit):
            maya.qwen4_choice(args(qwen4_key="next-q4_k_m"), {}, [{"vram_gb": 15}], 64, "cuda")
        self.assertIn("not released yet", f.call_args[0][0])

    def test_own_gguf_needs_no_release(self):
        with next_model():
            self.assertEqual(maya.qwen4_choice(args(qwen4_key="next-q6_k", gguf_dir="/x"), {}, [], 0, "cuda"),
                             ("next", "q6_k"))

    def test_choice_asks_released_models_and_fitting_quant(self):
        seen = []

        def choose(title, intro, rows, default, yes):
            seen.append((title, rows, default))
            return default
        with next_model(), released("next"), mock.patch.object(maya, "choose", choose):
            got = maya.qwen4_choice(args(), {}, [{"vram_gb": 15}], 64, "cuda")
        self.assertEqual(got, ("35b-a3b", "ud-q4_k_xl"))                # (RAM holds the rest: the default)
        self.assertEqual([r[0] for r in seen[0][1]], ["Qwen4-35B-A3B", "Qwen4-Next"])
        # (the quant question is the tree where the catalog covers the model - REVIEW-RESULT F1: the curated
        #  picks, the flow's own rec marked; the flat menu's per-row fit words stand on the path the tree does
        #  not cover, pinned in Ladder.test_menu_rows)
        self.assertEqual(seen[1][0], "Which Qwen4-35B-A3B file?")
        self.assertEqual(seen[1][1][seen[1][2]][1], "recommended for this PC")

    def write(self, model, quant, n_cards, gpus=None, out=None, pictures=False, backend="cuda", drafter=False, dmtp=False, **kw):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            name = F.model(model)["name"]
            d = t / "models" / name
            gguf = d / F.file_name(model, quant)
            pack = d / "pack"
            (pack / "tokenizer").mkdir(parents=True)
            gguf.write_bytes(b"")
            pc = {"backend": backend, "gpus": gpus or [{"index": i, "vram_gb": 15.0, "arch": "75", "name": "Tesla T4"}
                                                       for i in range(n_cards)]}
            with mock.patch.object(maya, "ROOT", t), mock.patch.object(maya, "write_run_script", lambda p, port: p), \
                    contextlib.redirect_stdout(out if out is not None else io.StringIO()):
                mmproj = d / "mmproj-F16.gguf" if pictures else None
                vexe = t / "build-vision-qfn" / "bin" / "vision-qfn" if pictures else None
                out = maya.write_config_qwen4(args(**kw), pc, {}, model, quant, [gguf], pack, 65536, t / "models",
                                              d, {}, mmproj=mmproj, vexe=vexe, drafter=gguf if drafter else None,
                                              dmtp=d / "DMTP" if dmtp else None)
            return out, json.loads(out.read_text(encoding="utf-8")), gguf

    RTX = [{"index": 0, "vram_gb": 11.0, "arch": "75", "name": "NVIDIA GeForce RTX 2080 Ti"},
           {"index": 1, "vram_gb": 12.0, "arch": "86", "name": "NVIDIA GeForce RTX 3080 Ti"}]
    T4_P40 = [{"index": 0, "vram_gb": 15.0, "arch": "75", "name": "Tesla T4"},
              {"index": 1, "vram_gb": 24.0, "arch": "61", "name": "Tesla P40"}]
    P40S = [{"index": 0, "vram_gb": 24.0, "arch": "61", "name": "Tesla P40"},
            {"index": 1, "vram_gb": 24.0, "arch": "61", "name": "Tesla P40"}]   # (the issue #4 box)

    def test_two_p40s_picker_feeds_the_split(self):
        """issue #4 end to end at the config: the picker (choose_qwen4_gpus) hands both Tesla P40s to the compiled
        config writer, which splits the layers across them (layer_split, the head's work leaving the first card
        more of them) with the split's pipelined reads and the split + Pascal tuning keys - the layout --gpus 0,1
        gave, now the --yes / interactive default's own."""
        cards = maya.choose_gpus(args(yes=True), self.P40S, maya.QF.MIN_CC, "qwen4")
        self.assertEqual([g["index"] for g in cards], [0, 1])
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 2, gpus=cards)
        a, env = cfg["args"], cfg["env"]
        self.assertEqual(cfg["installer"]["qwen4_path"], "compiled")
        self.assertTrue(cfg["exe"].endswith(maya.QFN_TARGET + (".exe" if os.name == "nt" else "")))
        self.assertEqual(cfg["gpu"], [0, 1])
        self.assertEqual(cfg["layer_split"], "22")                      # (2 x 24 GB: layers 0-21 on GPU 0)
        self.assertEqual(cfg["layer_split"], F.layer_split("35b-a3b", cards))
        self.assertIn("--trim-stage-weights", a)
        self.assertEqual(a[a.index("--prefill-pipe") + 1], "auto:" + maya.RESIDENT_PREFILL_PIPE)   # (every expert in VRAM: the seed)
        for k, v in {**maya.QF.SPLIT_ENV, **maya.QF.PASCAL_ENV}.items():
            self.assertEqual(env.get(k), v, k)

    def test_the_p40_box_config_carries_p40_expert_true(self):
        """D-063 / GitHub #34: p40_expert is on by default again (off cost a P40 14-22 % of decode), and the setup
        writes the setting into a P40 host's config - true, so the switch's answer is the config's own rather than
        a later schema's.  A non-Pascal box's config carries no key: the switch is inert off sm_61 by the kernels'
        own sm_61 and shape guards, so there the schema's default stands and nothing is written."""
        cards = maya.choose_gpus(args(yes=True), self.P40S, maya.QF.MIN_CC, "qwen4")
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 2, gpus=cards)
        self.assertIs(cfg["settings"]["p40_expert"], True)
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1)   # (the default card: a Tesla T4)
        self.assertNotIn("p40_expert", cfg.get("settings") or {})

    def test_the_ram_answer_is_the_tier(self):
        """shared-mode-134 S1: a RAM answer under all of it pins the experts outside VRAM in a --resident-budget-gib
        tier (its menu kept for the web page); none written when not asked."""
        menu = {"recipe": {"kind": "arg", "flag": "--resident-budget-gib", "held": 4.0, "top": None}}
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1, qwen4_rb=(8, menu, 12.0))
        a = cfg["args"]
        self.assertEqual(a[a.index("--resident-budget-gib") + 1], "8")
        self.assertEqual(cfg["installer"]["ram_budget_gib"], 12.0)
        self.assertEqual(cfg["installer"]["ram_budget_menu"], menu)
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1)
        self.assertNotIn("--resident-budget-gib", cfg["args"])
        self.assertNotIn("ram_budget_menu", cfg["installer"])

    def test_the_ram_question_skips_a_small_spill(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(maya.qfn_ram_question(args(yes=True), 32.0, 5.0, None, "Qwen4", {}), (None, None, None))
            tier, menu, budget = maya.qfn_ram_question(args(yes=True), 32.0, 20.0, None, "Qwen4", {})
        self.assertEqual(budget, 12.0)                                  # (the largest step under 40% of 32 GB)
        self.assertEqual(tier, 8)
        self.assertIsNone(menu["recipe"]["top"])                       # (all of it: the page cache, no flag)

    def test_the_ram_answer_is_written_on_pauls_box(self):
        """plan qfn-ram-tier-overcommit part 2: the 1.3.6-rc1 gate's Paul box - 31 GB of RAM, a P40, Qwen4-35B-A3B
        UD-Q4_K_XL.  set_up_qwen4 asked the RAM question with the fit's SPILL (1.43 GiB on that big card), under
        qfn_ram_question's 8 GiB floor, so the question was skipped: `--setup --yes --ram-budget-gib 12` wrote no
        --resident-budget-gib and no installer.ram_budget_gib, and the engine loaded the 19.92 GiB expert arena
        until the kernel OOM-killed it.  The question's claim is the expert set (qwen4_expert_gib - what the stock
        shape's one arena loads), so the question is asked, the answer written, and a later update keeps it."""
        m, q = "35b-a3b", "ud-q4_k_xl"
        experts = maya.qwen4_expert_gib(m, q)
        spill = F.fit(m, q, [24.0], 31.0, "cuda", ctx=65536).get("spill_gib") or 0.0
        self.assertLess(spill, maya.QFN_RAM_TIER_FLOOR_GIB)          # (the bug: the fit's spill is under the floor...)
        self.assertGreater(experts, maya.QFN_RAM_TIER_FLOOR_GIB)     # (...the expert set is over it: the question is asked)
        with contextlib.redirect_stdout(io.StringIO()):
            # the bug, for contrast: the spill the old code passed skips the question even with the flag
            self.assertEqual(maya.qfn_ram_question(args(yes=True, ram_budget_gib=12), 31.0, spill, None,
                                                   "Qwen4", {}, bare=F.engine_floor_gib(q)), (None, None, None))
            tier, menu, budget = maya.qfn_ram_question(args(yes=True, ram_budget_gib=12), 31.0, experts, None,
                                                       "Qwen4", {}, bare=F.engine_floor_gib(q))
        self.assertEqual((tier, budget), (8, 12.0))                  # (4 GiB held + the 8 GiB tier: --ram-budget-gib 12)
        self.assertIsNotNone(menu)
        # a later update keeps the answer the config already carries (--yes / Enter takes it)
        with contextlib.redirect_stdout(io.StringIO()):
            tier2, _, budget2 = maya.qfn_ram_question(args(yes=True), 31.0, experts, None, "Qwen4",
                                                      {"installer": {"ram_budget_gib": 12}},
                                                      bare=F.engine_floor_gib(q))
        self.assertEqual((tier2, budget2), (8, 12.0))
        # and the config carries the tier and the answer
        _, cfg, _ = self.write(m, q, 1, qwen4_rb=(tier, menu, budget))
        self.assertEqual(cfg["args"][cfg["args"].index("--resident-budget-gib") + 1], "8")
        self.assertEqual(cfg["installer"]["ram_budget_gib"], 12.0)

    def test_parallel_default_from_ram(self):
        """issue #2: a 2x T4 split with 252 GB of RAM and no --parallel got one answer at a time; now 8."""
        with mock.patch.object(maya, "mem_gb", return_value=(252.0, 240.0)):
            _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 2)
        self.assertEqual(cfg["parallel"], 8)

    def test_named_gpu_wins(self):
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1, gpus=self.RTX[:1], gpu=0)
        self.assertEqual(cfg["gpu"], [0])

    def test_the_reserve_follows_the_card_size(self):
        """reserve-small-card (12-09, an RTX 3070 8 GB with the desktop on it): the Qwen4 config's
        --vram-reserve-mib scales down on cards of 12 GB or less - the engine's own small-card floor (300); 3072
        left an 8 GB card's expert pool nothing and serve's verify, which needs the profile-filled VRAM expert
        tier, ended the start.  The measured hosts keep today's values (the default T4 card -> 3072, a T4 + P40
        mix -> 3072), and --vram-reserve-mib still wins above the rule."""
        def reserve(gpus, **kw):
            _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1, gpus=gpus, **kw)
            a = cfg["args"]
            return a[a.index("--vram-reserve-mib") + 1]
        r3070 = [{"index": 0, "vram_gb": 8.0, "arch": "86", "display": True,
                  "name": "NVIDIA GeForce RTX 3070"}]
        self.assertEqual(reserve(r3070), "1536")
        self.assertEqual(reserve(r3070, vram_reserve_mib=1234), "1234")       # (asked for: above the rule)
        self.assertEqual(reserve([{"index": i, "vram_gb": 15.0, "arch": "75", "name": "Tesla T4"}
                                  for i in range(1)]), "3072")                # (the measured T4 host, unchanged)
        self.assertEqual(reserve(self.T4_P40), "3072")                        # (mixed: the 3072)
        self.assertEqual(reserve(self.RTX), "1536")                            # (11 + 12 GB: every card small)

    def test_card_rank_ties(self):
        a = {"index": 0, "vram_gb": 12.0, "arch": "86", "bandwidth_gbs": 900}
        b = {"index": 1, "vram_gb": 12.0, "arch": "86", "bandwidth_gbs": 912}
        c = {"index": 2, "vram_gb": 12.0, "arch": "89"}
        self.assertEqual(F.best_cards([a, b])[0]["index"], 1)           # (bandwidth breaks the tie)
        self.assertEqual(F.best_cards([a, b, c])[0]["index"], 2)        # (compute capability before bandwidth)

    def test_mtp_q8_0_needs_the_file(self):
        """ggml-org's Q8_0 has no MTP block: the drafter's own GGUF is downloaded."""
        self.assertTrue(maya.qwen4_mtp_separate("35b-a3b", "q8_0"))
        self.assertFalse(maya.qwen4_mtp_separate("35b-a3b", "ud-q4_k_xl"))

    def test_pictures_off(self):
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1)
        self.assertNotIn("vision", cfg)
        self.assertNotIn("--vision", cfg["args"])

    def test_pictures_compiled(self):
        """Pictures as Qwen3.8-Flash-Next's - the elastic reader lent room by the batch slots (several cards,
        parallel 2), by --vram-elastic on one NVIDIA card at parallel 1, and off on one AMD card at parallel 1."""
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 4, pictures=True)
        self.assertTrue(cfg["vision"]["elastic"] and cfg["vision"]["gpu"])
        self.assertIn("--vision", cfg["args"])
        self.assertNotIn("vram_elastic", cfg)
        self.assertTrue(cfg["vision"]["no_pad_resize"])                  # (every Qwen4: --no-pad-resize)
        self.assertEqual(cfg["vision"]["min_tokens"], 64)               # (Qwen4's processor minimum)
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1, pictures=True)
        self.assertTrue(cfg.get("vram_elastic"))
        self.assertGreater(cfg["vision"]["elastic_mib"], maya.QFN_VISION["elastic_mib"])
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1, pictures=True,
                               backend="hip")
        self.assertNotIn("vision", cfg)
        self.assertNotIn("--vision", cfg["args"])

    def test_vision_step(self):
        with mock.patch.object(maya, "qfn_vision_reader", lambda *x: Path("/r/vision-qfn")), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(maya.qwen4_vision_step(args(), {}, {}, Path("."), Path("m.gguf")), Path("/r/vision-qfn"))
            self.assertIsNone(maya.qwen4_vision_step(args(no_vision=True), {}, {}, Path("."), Path("m.gguf")))
            self.assertIsNone(maya.qwen4_vision_step(args(), {}, {}, Path("."), None))

    def test_write_config_compiled(self):
        """Qwen4-35B-A3B on QFN's compiled engine: its pack, the layer split, the tuning keys, two answers at once on
        32 GB of RAM."""
        with mock.patch.object(maya, "mem_gb", return_value=(32.0, 30.0)):
            _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 4)
        self.assertIn("--pack", cfg["args"])
        self.assertIn("--expert-cache", cfg["args"])
        self.assertEqual(cfg["layer_split"], "11,22,33")
        self.assertEqual(cfg["parallel"], 2)
        self.assertEqual(cfg["env"].get("SAGUARO_SM75_PERF"), "1")
        self.assertNotIn("--mtp", cfg["args"])
        self.assertNotIn("--vision", cfg["args"])
        self.assertEqual(cfg["installer"]["qwen4_path"], "compiled")

    def test_compiled_wanted_is_opt_in(self):
        """Qwen4-35B-A3B takes the compiled engine on every saguaro-qfn card (T4, P40, AMD) and a Mac; a model the
        engine was not built for (the synthetic catalog's) stops the setup - the compiled path is the only one."""
        t4 = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 15.0, "arch": "75"}]}
        mac = {"backend": "metal", "gpus": [{"index": 0, "name": "Apple M2 Max", "vram_gb": 27.2}]}
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(maya.qwen4_compiled_wanted(t4, "35b-a3b"))
            self.assertTrue(maya.qwen4_compiled_wanted({"backend": "hip", "gpus": [{"index": 0, "arch": "gfx1201"}]},
                                                       "35b-a3b"))
            self.assertTrue(maya.qwen4_compiled_wanted({"backend": "cuda", "gpus": self.T4_P40}, "35b-a3b"))
            self.assertTrue(maya.qwen4_compiled_wanted(mac, "35b-a3b"))
            with next_model():
                self.assertFalse(maya.qwen4_compiled_wanted(t4, "next"))
                self.assertFalse(maya.qwen4_compiled_wanted(mac, "next"))

    def test_two_installs_share_no_state(self):
        """Production and its beta on one --models-dir: each install's own state (<install>/var/models/<model>).  The
        install whose config used the model folder's var/ takes it over by a move (a note stays); another starts empty."""
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            t = Path(t)
            d = t / "models" / "Qwen4-35B-A3B"
            (d / "var" / "sessions").mkdir(parents=True)
            (d / "var" / "sessions" / "old.bin").write_text("prod")
            prod_cfg = {"args": ["--session-dir", str(d / "var" / "sessions")]}
            with mock.patch.object(maya, "ROOT", t / "beta"):                    # (new: no config before)
                beta = _real_state(d, {})
            self.assertEqual(list(beta.iterdir()), [])                           # (empty, nothing copied)
            with mock.patch.object(maya, "ROOT", t / "prod"):                    # (the owner: moved)
                prod = _real_state(d, prod_cfg)
            self.assertEqual((prod / "sessions" / "old.bin").read_text(), "prod")
            self.assertEqual([f.name for f in (d / "var").iterdir()], [maya.STATE_MOVED])
            (beta / "new.bin").write_text("beta")
            self.assertFalse((prod / "new.bin").exists())
            with mock.patch.object(maya, "ROOT", t / "other"):                   # (a second owner: empty, said)
                other = _real_state(d, prod_cfg)
            self.assertEqual(list(other.iterdir()), [])
            with mock.patch.object(maya, "ROOT", t / "prod"):                    # (again: the same folder)
                self.assertEqual(_real_state(d, prod_cfg), prod)

    def test_pack_profile_goes_to_its_owner(self):
        """saguaro-ds4's learned <pack>/expert-profile.bin: moved into the state of the install whose config used that
        pack; a new install gets its own path (seeded later), and a profile named by hand is left alone."""
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            t = Path(t)
            d = t / "models" / "DS"
            pack = d / "maya-ds4"
            pack.mkdir(parents=True)
            (pack / "expert-profile.bin").write_text("learned")
            with mock.patch.object(maya, "ROOT", t / "beta"):
                a = ["--pack", str(pack)]
                maya.ds4_state_profile(d, pack, {}, a)
            self.assertFalse(Path(a[-1]).exists())
            self.assertTrue((pack / "expert-profile.bin").is_file())             # (not the new install's)
            with mock.patch.object(maya, "ROOT", t / "prod"):
                a = ["--pack", str(pack)]
                maya.ds4_state_profile(d, pack, {"args": ["--pack", str(pack)]}, a)
            self.assertEqual(Path(a[-1]).read_text(), "learned")
            self.assertFalse((pack / "expert-profile.bin").exists())
            a = ["--pack", str(pack), "--expert-profile", "none"]
            maya.ds4_state_profile(d, pack, {}, a)
            self.assertEqual(a[-1], "none")

    def test_compiled_profile(self):
        """Path B: a layer split needs --expert-profile - the pack's own shape (shipped, else a fill-only ranking)."""
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            pack, var = Path(t) / "pack", Path(t) / "var"
            pack.mkdir(); var.mkdir()
            rows = "".join(f"blk.{i}.attn_norm.weight 0 0 0 0 0 0 0 2048\n" for i in range(41))
            (pack / "index.txt").write_text(rows + "blk.0.ffn_gate_inp.weight 0 0 0 0 0 0 0 256\n")
            with mock.patch.object(maya, "QWEN4_PROFILE", Path(t) / "none.bin"):
                got = maya.qwen4_compiled_profile(pack, var)
            self.assertEqual(maya.qfn_profile_shape(got), (41, 256))
            self.assertEqual(maya.qwen4_compiled_profile(pack, var), got)        # (kept: the engine's learned one)

    def test_compiled_profile_shipped_overwrites_other_shape(self):
        """A profile of another shape left in var/ (an earlier setup of another quant of the model): the shipped
        QWEN4_PROFILE of this pack's shape takes its place."""
        import struct
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            t = Path(t)
            pack, var = t / "pack", t / "var"
            pack.mkdir(); var.mkdir()
            rows = "".join(f"blk.{i}.attn_norm.weight 0 0 0 0 0 0 0 2048\n" for i in range(41))
            (pack / "index.txt").write_text(rows + "blk.0.ffn_gate_inp.weight 0 0 0 0 0 0 0 256\n")
            profile = var / "expert-profile.bin"
            stale = struct.pack("<4sIII", b"STRP", 1, 48, 512) + b"another quant's ranking"
            profile.write_bytes(stale)
            shipped = t / "shipped.bin"
            shipped.write_bytes(struct.pack("<4sIII", b"STRP", 1, 41, 256) + b"the shipped ranking")
            with mock.patch.object(maya, "QWEN4_PROFILE", shipped):
                self.assertEqual(maya.qwen4_compiled_profile(pack, var), profile)
            self.assertEqual(profile.read_bytes(), shipped.read_bytes())         # (the stale one, overwritten)
            self.assertEqual(maya.qfn_profile_shape(profile), (41, 256))

    def test_compiled_engine_and_target(self):
        """One engine: Qwen4 builds and runs saguaro-qfn, the target and binary Qwen3.8-Flash-Next has."""
        self.assertEqual(maya.family_target("qwen4"), maya.family_target("qfn"))
        self.assertEqual(maya.exe_for_target(maya.family_target("qwen4")), maya.qfn_exe())
        self.assertFalse(hasattr(maya, "QFN_QWEN4_TARGET") or hasattr(maya, "qfn_qwen4_exe"))

    def test_write_config_compiled_qwen4(self):
        """Path B: Qwen4-35B-A3B on saguaro-qfn - QFN's compiled flags (pack + --native, expert cache, prompt
        path, int8 K/V), the Qwen4 sampling and arch, no drafter even with its file, no pictures."""
        _, cfg, gguf = self.write("35b-a3b", "ud-q4_k_xl", 1)
        a = cfg["args"]
        self.assertEqual(Path(cfg["exe"]), maya.qfn_exe())
        self.assertEqual(a[a.index("--native") + 1], str(gguf))
        self.assertTrue(a[a.index("--pack") + 1].endswith("pack"))
        for flag in ("--expert-cache", "--prefill", "--kv-resident", "--session-dir", "--conversation-cache-mib"):
            self.assertIn(flag, a)
        self.assertEqual(a[a.index("--kv") + 1], "int8")
        self.assertEqual(a[a.index("--spec") + 1], "3")                 # (a native pack needs --spec T >= 2)
        self.assertEqual(a[a.index("--spec-min-p") + 1], "0.5")         # (the measured draft floor: +3.7% over 0.7)
        self.assertNotIn("--prefill-pipe", a)                            # (one card: no split)
        _, cfg4, _ = self.write("35b-a3b", "ud-q4_k_xl", 4)
        if cfg4.get("layer_split"):
            self.assertEqual(cfg4["args"][cfg4["args"].index("--prefill-pipe") + 1], "auto:1536")   # (4 T4: the measured pipe seeds auto)
            self.assertEqual(cfg4["parallel"], 8 if maya.mem_gb()[0] >= 192 else cfg4["parallel"])
            e4, a4 = cfg4["env"], cfg4["args"]
            # (the measured pb1 arm: QF's T4 / split / quant keys, --prompt-cache 64, the multi-socket pool + NUMA keys)
            for k, v in (("SAGUARO_BF16_TC_SKIP", "none"), ("SAGUARO_SELECT_SM75", "1"), ("SAGUARO_GDN_KEYHEAD", "1"),
                         ("SAGUARO_ARGMAX_ROWS_SM70", "1"), ("SAGUARO_PARALLEL_LOAD_REGISTER", "overlap"),
                         ("SAGUARO_STAGE_SERVE", "1"), ("SAGUARO_BATCH_READS", "1"), ("SAGUARO_MMQ_KQ", "1")):
                self.assertEqual(e4[k], v, k)
            self.assertEqual(a4[a4.index("--prompt-cache") + 1], "64")
            cpu = maya.qfn_cpu_info()
            if maya.QF.multi_socket(cpu):
                self.assertEqual(a4[a4.index("--pool-workers") + 1], str(maya.QF.pool_workers(cpu)))
                self.assertEqual((e4["SAGUARO_NUMA_PLACE"], e4["SAGUARO_NUMA_POOL"]), ("1", "0"))
            self.assertNotIn("SAGUARO_PREFILL_CPU_SHARE", e4)                                 # (a test-only key)
        self.assertNotIn("--mtp", a)
        self.assertNotIn("--vision", a)
        self.assertEqual(cfg["arch"], "qwen4exp")
        self.assertEqual(cfg["installer"]["qwen4_path"], "compiled")
        self.assertNotIn("qwen4_engine", cfg["installer"])
        self.assertEqual(cfg["installer"]["qwen4_model"], "35b-a3b")
        self.assertEqual((cfg["sampling"], cfg["reasoning_effort"]),
                         Q.model_defaults({"installer": {"family": "qfn", "qwen4_model": "35b-a3b",
                                                         "qwen4_quant": "ud-q4_k_xl"}}))
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 4)
        self.assertEqual(cfg["layer_split"], "11,22,33")                 # (the head's work on the last card)

    def test_write_config_compiled_drafter(self):
        """Path B drafts as Qwen3.8-Flash-Next: QFN's MTP drafter, built at load from Qwen4's blk.40 (--mtp <GGUF>), with
        --spec 3 --spec-min-p 0.5, on one card, on the layer split and on AMD; no drafter: no --mtp."""
        for n, be in ((1, "cuda"), (4, "cuda"), (1, "hip")):
            _, cfg, gguf = self.write("35b-a3b", "ud-q4_k_xl", n, backend=be, drafter=True)
            a = cfg["args"]
            self.assertEqual(a[a.index("--mtp") + 1], str(gguf))
            self.assertEqual(a[a.index("--spec") + 1: a.index("--spec") + 4], ["3", "--spec-min-p", "0.5"])
            self.assertEqual(cfg["installer"]["drafter"], str(gguf))

    def test_spec_min_p_config_is_moved(self):
        """The draft floor 0.7 -> 0.5 at the start's migration: a Qwen4 config whose --spec-min-p is exactly the old
        setup default (0.7) moves to 0.5, its old copy kept beside it as .bak; a hand-set value (0.6), no flag at all,
        Qwen3.8-Flash-Next's and CYBER-FROST's configs (0.7, not measured) are left alone; once moved, nothing more
        to do."""
        inst = {"family": "qfn", "qwen4_model": "35b-a3b", "qwen4_quant": "ud-q4_k_xl"}
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "saguaro-qwen4-35b-a3b-ud-q4_k_xl.json"
            cfg = {"args": ["--spec", "3", "--spec-min-p", "0.7"], "installer": inst}
            p.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
            self.assertTrue(maya.migrate_qwen4_spec_min_p(cfg, p))
            self.assertEqual(cfg["args"][cfg["args"].index("--spec-min-p") + 1], "0.5")
            baks = [f for f in Path(t).iterdir() if f.name != p.name]
            self.assertEqual(len(baks), 1)                                # (the old copy, kept beside it)
            self.assertIn("-pre-spec-min-p", baks[0].name)
            self.assertIn("0.7", baks[0].read_text(encoding="utf-8"))
            self.assertFalse(maya.migrate_qwen4_spec_min_p(cfg, p))       # (idempotent)
            hand = {"args": ["--spec-min-p", "0.6"], "installer": inst}
            self.assertFalse(maya.migrate_qwen4_spec_min_p(hand))
            self.assertEqual(hand["args"][1], "0.6")
            bare = {"args": ["--spec", "3"], "installer": inst}
            self.assertFalse(maya.migrate_qwen4_spec_min_p(bare))
            flash = {"args": ["--spec", "3", "--spec-min-p", "0.7"],
                     "installer": {"family": "qfn", "qwen_quant": "ud-q4_k_xl"}}
            self.assertFalse(maya.migrate_qwen4_spec_min_p(flash))
            self.assertEqual(flash["args"][3], "0.7")
            cyber = {"args": ["--spec-min-p", "0.7"], "installer": {"family": "qfn", "qwen_quant": "q5_k_m"}}
            self.assertFalse(maya.migrate_qwen4_spec_min_p(cyber))
            self.assertEqual(cyber["args"][1], "0.7")

    def test_session_saves(self):
        """--session-saves on|evict|off (issue #6) in the compiled config: evict as SAGUARO_TURN_SAVE=0 in the env,
        off as --session-dir-gib 0 in the args beside --session-dir, and neither of them without the flag."""
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1, session_saves="evict")
        self.assertEqual(cfg["env"]["SAGUARO_TURN_SAVE"], "0")
        self.assertEqual(cfg["args"][cfg["args"].index("--session-dir-gib") + 1], "auto")   # (the cap only: saves on)
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1, session_saves="off")
        a = cfg["args"]
        self.assertIn("--session-dir", a)                                 # (the folder stays named; the engine does not open it)
        self.assertEqual(a[a.index("--session-dir-gib") + 1], "0")
        self.assertEqual(a.count("--session-dir-gib"), 1)   # (no auto beside it: flag_value reads the first)
        self.assertNotIn("SAGUARO_TURN_SAVE", cfg["env"])
        _, cfg, _ = self.write("35b-a3b", "ud-q4_k_xl", 1)
        self.assertNotIn("SAGUARO_TURN_SAVE", cfg["env"])
        self.assertEqual(cfg["args"][cfg["args"].index("--session-dir-gib") + 1], "auto")   # (the cap only: saves on)

    def test_write_config_dmtp(self):
        """--draft dmtp: one card writes --spec 8 --draft dmtp --draft-model <model>/DMTP beside --mtp; a layer split
        drafts with DMTP too (bl36: every stage captures the taps its layers produce and they are gathered to the
        drafter's card, the last stage's), writing the same --draft dmtp --spec 8 - the engine falls back to the MTP's
        own window (--spec 3) at start where a stage cannot reach the drafter's card peer to peer."""
        for be in ("cuda", "hip"):
            _, cfg, gguf = self.write("35b-a3b", "ud-q4_k_xl", 1, backend=be, drafter=True, dmtp=True)
            a = cfg["args"]
            self.assertEqual(a[a.index("--spec") + 1], "8")
            self.assertEqual(a[a.index("--draft") + 1: a.index("--draft") + 4], ["dmtp", "--draft-model", str(gguf.parent / "DMTP")])
            self.assertEqual(a[a.index("--mtp") + 1], str(gguf))
            self.assertEqual(cfg["installer"]["dmtp"], str(gguf.parent / "DMTP"))
        _, cfg, gguf = self.write("35b-a3b", "ud-q4_k_xl", 4, drafter=True, dmtp=True)
        a = cfg["args"]
        self.assertEqual(cfg["layer_split"], "11,22,33")               # (the 4-T4 split the tap gather is for)
        self.assertEqual(a[a.index("--spec") + 1], "8")
        self.assertEqual(a[a.index("--draft") + 1: a.index("--draft") + 4], ["dmtp", "--draft-model", str(gguf.parent / "DMTP")])
        self.assertEqual(a[a.index("--mtp") + 1], str(gguf))
        self.assertEqual(cfg["installer"]["dmtp"], str(gguf.parent / "DMTP"))

    def test_compiled_engine_path(self):
        with mock.patch.object(maya.Q4F, "print_path", return_value={"path": "runtime"}) as pp, \
                mock.patch.object(maya, "fail", side_effect=SystemExit) as f, self.assertRaises(SystemExit):
            maya.qwen4_engine_path("35b-a3b", [Path("x.gguf")])
        self.assertEqual(pp.call_args[0][0], maya.qfn_exe())
        self.assertIn("saguaro-qfn" + (".exe" if os.name == "nt" else "") + " does not run x.gguf",
                      f.call_args[0][0])
        with mock.patch.object(maya.Q4F, "print_path", return_value={"path": "compiled", "row": "qwen4-35b-a3b"}), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(maya.qwen4_engine_path("35b-a3b", [Path("x.gguf")])["path"], "compiled")

    def test_published_files_in_place_and_entry(self):
        ent = maya.qwen4_entry("35b-a3b", "quant", "ud-iq2_xxs")
        self.assertEqual((ent["repo"], ent["folder"]), ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ2_XXS"))
        self.assertEqual(list(ent["files"]), ["Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
                                              "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"])
        self.assertEqual(len(ent["sha256"]["Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"]), 64)
        self.assertEqual(maya.qwen4_entry("35b-a3b", "mtp")["folder"], "MTP")
        with tempfile.TemporaryDirectory() as t:
            top = Path(t)                                              # (--gguf-dir: the repo's top folder)
            q = top / "UD-IQ2_XXS"
            q.mkdir()
            for n, size in ent["files"].items():
                with open(q / n, "wb") as f:
                    f.truncate(size)                                   # (sparse: the published size)
            with contextlib.redirect_stdout(io.StringIO()):
                got = maya.qwen4_files_step(args(gguf_dir=str(top)), top / "model", "35b-a3b", "ud-iq2_xxs")
            self.assertEqual([f.name for f in got], list(ent["files"]))
            (q / list(ent["files"])[1]).unlink()
            with mock.patch.object(maya, "fail", side_effect=SystemExit) as f, self.assertRaises(SystemExit), \
                    contextlib.redirect_stdout(io.StringIO()):
                maya.qwen4_files_step(args(gguf_dir=str(q)), top / "model", "35b-a3b", "ud-iq2_xxs")
            self.assertIn("does not hold all of", f.call_args[0][0])

    def test_engine_path_from_the_file(self):
        with mock.patch.object(maya.Q4F, "print_path", return_value={"path": "refused", "reason": "dims"}), \
                mock.patch.object(maya, "fail", side_effect=SystemExit) as f, self.assertRaises(SystemExit):
            maya.qwen4_engine_path("35b-a3b", [Path("x.gguf")])
        self.assertIn("does not run x.gguf on its compiled path: dims", f.call_args[0][0])

    def test_pack_gets_the_template(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            pack = d / "pack-q4_k_m"
            (pack / "tokenizer").mkdir(parents=True)
            for f in ("index.txt", "dense.bin", "tokenizer/vocab.json"):
                (pack / f).write_text("x")
            with mock.patch.object(maya, "read_json", return_value={"tools": maya.S.source_hash(maya.QFN_PACK_TOOLS)}), \
                    mock.patch.object(maya, "pack_stale", return_value=None), \
                    contextlib.redirect_stdout(io.StringIO()):
                maya.qwen4_pack_step(args(), d, [d / "x.gguf"], d, dense=True, q="Q4_K_M")
            self.assertEqual((pack / "tokenizer" / "chat_template.jinja").read_text(encoding="utf-8"),
                             maya.QWEN4_TEMPLATE.read_text(encoding="utf-8"))

    def test_the_vram_reserve_is_announced(self):
        """(setup-single-gpu-keep NIT-1: every other family prints "VRAM kept free ..." when it writes the
        config - a setup again works the reserve out anew, and the monitor may have moved to another GPU since.
        Qwen4's writer changed the config's reserve without a line.)"""
        out = io.StringIO()
        self.write("35b-a3b", "ud-q4_k_xl", 1, out=out)
        self.assertIn("VRAM kept free on each GPU:", out.getvalue())

    def test_the_named_reserve_is_announced(self):
        out = io.StringIO()
        self.write("35b-a3b", "ud-q4_k_xl", 1, out=out, vram_reserve_mib=700)
        said = out.getvalue()
        self.assertIn("VRAM kept free on each GPU: 700 MiB (--vram-reserve-mib)", said)


class Qwen4Gpus(unittest.TestCase):
    """issue #4: Qwen4's cards are picked by Qwen4's own fit, not QFN's.  QFN's best_gpus takes one big card (20 GB
    or more) alone - "no split over the bus" - which left a 2x Tesla P40 box on GPU 0 under --yes while --gpus 0,1
    split it.  The compiled engine splits its layers across every card it is given (measured on 4x
    Tesla T4: more cards never lost), so choose_qwen4_gpus takes every suitable card up to the split's reach
    (QF.MAX_GROUP), best first, and offers the best card alone as the other choice.  --yes takes the recommended
    one - the same the interactive default shows."""

    P40 = [{"index": i, "name": "Tesla P40", "vram_gb": 24.0, "arch": "61"} for i in range(2)]
    T4 = [{"index": i, "name": "Tesla T4", "vram_gb": 15.0, "arch": "75"} for i in range(4)]
    T4_6 = [{"index": i, "name": "Tesla T4", "vram_gb": 15.0, "arch": "75"} for i in range(6)]
    MIXED = P40 + [{"index": 2, "name": "GeForce RTX 3060", "vram_gb": 12.0, "arch": "86"}]

    def pick(self, found, **kw):
        with mock.patch.object(maya, "mem_gb", return_value=(200.0, 190.0)):
            return [g["index"] for g in maya.choose_gpus(args(**kw), found, maya.QF.MIN_CC, "qwen4")]

    def test_two_p40s_split(self):
        """The issue's own box: --yes takes both Tesla P40s (QFN's one-big-card rule would have left GPU 0 alone)."""
        self.assertEqual(self.pick(self.P40), [0, 1])

    def test_four_t4s_all_together(self):
        self.assertEqual(self.pick(self.T4), [0, 1, 2, 3])

    def test_more_cards_than_the_split_caps_at_max_group(self):
        """Six cards: the split's reach is QF.MAX_GROUP (4), the best four by card_rank (ties keep the PC's order)."""
        self.assertEqual(self.pick(self.T4_6), [0, 1, 2, 3])
        self.assertEqual(maya.QF.MAX_GROUP, 4)

    def test_mixed_cards_take_every_suitable_one_best_first(self):
        """Mixed cards: the picker proposes all of them, best first (Q4F.card_rank: VRAM, then compute capability);
        the compiled config splits the layers across them by each card's VRAM (Q4F.layer_split)."""
        self.assertEqual(self.pick(self.MIXED), [0, 1, 2])

    def test_one_card_asks_nothing(self):
        self.assertEqual(self.pick(self.P40[:1]), [0])

    def test_yes_takes_the_recommended_default(self):
        """--yes and the interactive default agree: the first option is the whole set, marked recommended, and is
        the default - so the answer without a question (--yes) is the one a default keypress shows."""
        seen = []

        def fake_choose(question, intro, options, default, yes, outro=()):
            seen.append({"options": options, "default": default})
            return default
        with mock.patch.object(maya, "choose", fake_choose), \
                mock.patch.object(maya, "mem_gb", return_value=(200.0, 190.0)):
            got = maya.choose_gpus(args(yes=False), self.P40, maya.QF.MIN_CC, "qwen4")
        self.assertEqual([g["index"] for g in got], [0, 1])
        self.assertEqual(seen[0]["default"], 0)
        self.assertEqual(seen[0]["options"][0][1], "recommended")          # (the whole set, first)
        self.assertIn("GPU 0", seen[0]["options"][0][0])
        self.assertIn("GPU 1", seen[0]["options"][0][0])
        self.assertEqual(seen[0]["options"][1][1], None)                   # (the best card alone: not recommended)

    def test_named_gpus_still_win(self):
        """--gpus / --gpu name the cards themselves, past the picker (as before)."""
        self.assertEqual(self.pick(self.P40, gpus="1,0"), [1, 0])
        self.assertEqual(self.pick(self.P40, gpu=1), [1])
        with self.assertRaises(SystemExit):                                # (past the split's reach)
            self.pick(self.T4_6, gpus="0,1,2,3,4")

    def test_the_rerun_keeps_the_install_gpu_set(self):
        """plan qfn-ram-tier-overcommit part 3: a --yes re-run keeps the install's own GPU set - any size - unless
        --gpu/--gpus names cards.  The 1.3.6-rc1 gate's Paul box: a 2x Tesla P40 install on GPU 1 alone was
        re-picked to both cards ("gpu": [1] -> [1, 0], + layer_split + parallel) because the keep only fired for
        a multi-card config.  1.3.11 hotfix: a single card is kept as a.gpu (an int) - the HIP check reads a lone
        card through a.gpu, its --gpus branch is the split's - and several as a.gpus."""
        a = args(yes=True)                                   # (the single-card install: the bug's own shape)
        maya.keep_config_gpus(a, {"gpu": [1]})
        self.assertEqual(a.gpu, 1)
        self.assertIsNone(a.gpus)
        with mock.patch.object(maya, "mem_gb", return_value=(200.0, 190.0)):
            got = [g["index"] for g in maya.choose_gpus(a, self.P40, maya.QF.MIN_CC, "qwen4")]
        self.assertEqual(got, [1])                           # (the install's card, not the picker's [0, 1])
        # "gpu" edited by hand: read as the server reads it (a plain number used to end the setup in a TypeError)
        for given, want in ((1, (1, None)), ("1", (1, None)), (0, (0, None)), ("0,2", (None, "0,2")), ("12", (12, None)),
                            (None, (None, None)), ("", (None, None)), ([], (None, None)), (["x"], (None, None))):
            a = args(yes=True)
            with contextlib.redirect_stdout(io.StringIO()):
                maya.keep_config_gpus(a, {"gpu": given})
            self.assertEqual((a.gpu, a.gpus), want, repr(given))
        # the multi-card install: kept as a.gpus (as before)
        a = args(yes=True)
        maya.keep_config_gpus(a, {"gpu": [0, 1]})
        self.assertEqual(a.gpus, "0,1")
        self.assertIsNone(a.gpu)
        # --gpu / --gpus named: the user's choice wins, the config's set is not kept over it
        a = args(yes=True, gpu=2)
        maya.keep_config_gpus(a, {"gpu": [1]})
        self.assertEqual(a.gpu, 2)
        self.assertIsNone(a.gpus)
        a = args(yes=True, gpus="0,1")
        maya.keep_config_gpus(a, {"gpu": [1]})
        self.assertEqual(a.gpus, "0,1")
        # no prior GPU set: nothing to keep
        a = args(yes=True)
        maya.keep_config_gpus(a, {})
        self.assertIsNone(a.gpus)
        self.assertIsNone(a.gpu)

    def test_gpu_zero_counts_as_given_on_the_cuda_paths_too(self):
        """1.3.11 hotfix: --gpu 0 is given (0 is not None) - the config's set is not kept over it, and the CUDA
        picker reads a.gpu 0 as a named card (not the picker's); a kept single card flows through as a.gpu too."""
        a = args(gpu=0)
        maya.keep_config_gpus(a, {"gpu": [1]})
        self.assertEqual((a.gpu, a.gpus), (0, None))
        self.assertEqual(self.pick(self.P40, gpu=0), [0])
        a = args()
        maya.keep_config_gpus(a, {"gpu": [0]})
        self.assertEqual((a.gpu, a.gpus), (0, None))
        with mock.patch.object(maya, "mem_gb", return_value=(200.0, 190.0)):
            self.assertEqual([g["index"] for g in maya.choose_gpus(a, self.P40, maya.QF.MIN_CC, "qwen4")], [0])


class PackPerQuant(unittest.TestCase):
    """Two quants of Qwen4-35B-A3B in one model folder (UD-IQ3_XXS and UD-Q4_K_XL): each its own pack-<quant>, the
    shared pack of an earlier setup moved only into the quant it indexes, and a start refuses a pack of another quant."""

    QUANTS = ("UD-IQ3_XXS", "UD-Q4_K_XL")

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name) / "Qwen4-35B-A3B"
        self.files = {}
        for q in self.QUANTS:
            (self.d / q).mkdir(parents=True)
            fs = [self.d / q / f"Qwen4-35B-A3B-{q}-0000{i}-of-00002.gguf" for i in (1, 2)]
            for f in fs:
                f.write_bytes(q.encode())
            self.files[q] = fs
        self.built = []

    def iq_pack(self, cmd, env=None):
        """engines/qfn/tools/iq_pack.py's files, its native_experts.txt naming the GGUF it indexed."""
        gguf, out = Path(cmd[cmd.index("--gguf") + 1]), Path(cmd[cmd.index("--out") + 1])
        (out / "tokenizer").mkdir(parents=True, exist_ok=True)
        for f in ("index.txt", "dense.bin", "tokenizer/vocab.json", "tokenizer/chat_template.jinja"):
            (out / f).write_text("x")
        (out / "native_experts.txt").write_text(f"# strata native experts v3: layer ... (n_expert 256, total 1; "
                                                f"absolute offsets in {gguf.name}, or in the named shard beside it)\n")
        self.built.append(gguf.name)

    def pack(self, q):
        with mock.patch.object(maya, "run", side_effect=self.iq_pack), contextlib.redirect_stdout(io.StringIO()):
            return maya.qwen4_pack_step(args(), self.d, self.files[q], self.d, False, q)

    def test_two_quants_side_by_side(self):
        p3, p4 = self.pack("UD-IQ3_XXS"), self.pack("UD-Q4_K_XL")
        self.assertEqual((p3, p4), (self.d / "pack-ud-iq3_xxs", self.d / "pack-ud-q4_k_xl"))
        self.assertTrue(maya.pack_indexes(p3, self.files["UD-IQ3_XXS"]))
        self.assertTrue(maya.pack_indexes(p4, self.files["UD-Q4_K_XL"]))
        self.assertFalse((self.d / "pack").exists())
        self.assertEqual((self.pack("UD-IQ3_XXS"), self.pack("UD-Q4_K_XL")), (p3, p4))   # (again: both kept, none rebuilt)
        self.assertEqual(len(self.built), 2)

    def test_migration_moves_the_matching_pack_only(self):
        self.iq_pack(["--gguf", str(self.files["UD-IQ3_XXS"][0]), "--out", str(self.d / "pack")])
        maya.stamp_pack(self.d / "pack", self.files["UD-IQ3_XXS"])
        rec = maya.read_json(self.d / "pack" / maya.PACK_SOURCES)
        rec["tools"] = maya.S.source_hash(maya.QFN_PACK_TOOLS)
        (self.d / "pack" / maya.PACK_SOURCES).write_text(json.dumps(rec), encoding="utf-8")
        self.built.clear()
        (self.d / "var").mkdir()
        p4 = self.pack("UD-Q4_K_XL")                  # (the other quant: the old pack stays where it is)
        self.assertTrue(maya.pack_indexes(self.d / "pack", self.files["UD-IQ3_XXS"]))
        self.assertEqual(self.built, [self.files["UD-Q4_K_XL"][0].name])
        p3 = self.pack("UD-IQ3_XXS")                  # (its own quant: renamed, not rebuilt)
        self.assertEqual(self.built, [self.files["UD-Q4_K_XL"][0].name])
        self.assertFalse((self.d / "pack").exists())
        self.assertEqual(p3, self.d / "pack-ud-iq3_xxs")
        self.assertTrue(maya.pack_indexes(p3, self.files["UD-IQ3_XXS"]))
        self.assertTrue(maya.pack_indexes(p4, self.files["UD-Q4_K_XL"]))
        self.assertEqual(sorted(e.name for e in self.d.iterdir()),
                         ["UD-IQ3_XXS", "UD-Q4_K_XL", "pack-ud-iq3_xxs", "pack-ud-q4_k_xl", "var"])

    def test_no_migration_over_an_existing_quant_pack(self):
        self.iq_pack(["--gguf", str(self.files["UD-IQ3_XXS"][0]), "--out", str(self.d / "pack")])
        maya.stamp_pack(self.d / "pack", self.files["UD-IQ3_XXS"])
        (self.d / "pack-ud-iq3_xxs").mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(maya.qwen4_pack_dir(self.d, self.files["UD-IQ3_XXS"], "UD-IQ3_XXS"),
                             self.d / "pack-ud-iq3_xxs")
        self.assertTrue((self.d / "pack" / "native_experts.txt").is_file())   # (left as it is)

    def start(self, pack, gguf, backend="cuda"):
        """server_command's file checks for a compiled Qwen4 config: True when they pass (stopped right after)."""
        root = self.d.parent
        exe = root / "saguaro-qfn"                    # (one engine for both models, every backend)
        exe.touch()
        cfg = {"exe": str(exe), "tokenizer": str(pack / "tokenizer"), "gpu": [0], "model_name": "Qwen4-35B-A3B",
               "backend": backend,
               "installer": {"family": "qfn", "qwen4_key": "35b-a3b"},
               "args": ["--pack", str(pack), "--native", str(gguf), "--max-context", "65536"]}
        path = root / "saguaro-qwen4-35b-a3b.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        a = SimpleNamespace(parallel=None, port=None, host=None, api_key=None, gpus=None, gpu=None, yes=True)

        class Passed(Exception):
            pass
        with mock.patch.object(maya, "rename_programs"), mock.patch.object(maya, "select_build_backend"), \
                mock.patch.object(maya, "add_profile", side_effect=Passed), \
                mock.patch.object(maya, "fail", side_effect=lambda what, how="": (_ for _ in ()).throw(SystemExit(what))), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                maya.server_command(path, a)
            except Passed:
                return True
        return False

    def test_a_start_of_each_quant(self):
        p3, p4 = self.pack("UD-IQ3_XXS"), self.pack("UD-Q4_K_XL")
        self.assertTrue(self.start(p3, self.files["UD-IQ3_XXS"][0]))
        self.assertTrue(self.start(p4, self.files["UD-Q4_K_XL"][0]))
        with self.assertRaises(SystemExit) as e:         # (UD-Q4_K_XL's config on UD-IQ3_XXS's pack: refused, not loaded)
            self.start(p3, self.files["UD-Q4_K_XL"][0])
        self.assertIn("indexes Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", str(e.exception))
        with self.assertRaises(SystemExit) as e:         # (the Mac's saguaro-qfn config too)
            self.start(p3, self.files["UD-Q4_K_XL"][0], backend="metal")
        self.assertIn("indexes Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", str(e.exception))
        self.assertTrue(self.start(p4, self.files["UD-Q4_K_XL"][0], backend="metal"))
        self.files["UD-Q4_K_XL"][1].write_bytes(b"changed")   # (its own files checked now, beside --native)
        with self.assertRaises(SystemExit) as e:
            self.start(p4, self.files["UD-Q4_K_XL"][0])
        self.assertIn("changed after the pack was built", str(e.exception))


class Metal(unittest.TestCase):
    """set_up_qwen4_mac: saguaro-qfn's Mac config, its picture reader, and the start's handling of old configs."""

    def test_start_rebuilds_a_stale_engine(self):
        """A start after an update (About > Updates, a git pull): refresh_engine compiles saguaro-ik2-metal again
        through its own build step when its stamp no longer matches the source, and leaves it alone when it does."""
        cfg = {"exe": str(maya.ik2_metal_exe()), "backend": "metal"}
        for current, built in ((False, 1), (True, 0)):
            with mock.patch.object(maya, "ik2_metal_current", return_value=current), \
                    mock.patch.object(maya, "ik2_metal_build_step") as build, mock.patch.object(maya, "read_json") as rj, \
                    contextlib.redirect_stdout(io.StringIO()):
                maya.refresh_engine(cfg)
            self.assertEqual(build.call_count, built, current)
            rj.assert_not_called()                     # (the shared stamp is not what decides here)

    def test_start_rebuilds_the_reader(self):
        """saguaro-qfn with pictures: a start compiles QFN's vision-qfn (build-vision-qfn, its own stamp) for Metal
        when it is missing or stale - qfn_vision_reader decides - and stops when it does not compile; a config without
        pictures never touches it; a missing --mtp GGUF stops the start."""
        pics = {"exe": str(maya.qfn_exe()), "backend": "metal", "args": ["--vision"],
                "vision": {"exe": str(maya.qfn_vision_exe(False))}}
        meta = {"backend": "metal", "src": "now", "targets": [maya.QFN_TARGET], "llama": "/llama"}
        for cfg, calls in ((pics, 1), ({**pics, "vision": None}, 0)):
            with mock.patch.object(maya, "qfn_vision_reader", return_value=Path("/v")) as reader, \
                    mock.patch.object(maya, "read_json", return_value=meta), \
                    mock.patch.object(maya.S, "source_hash", return_value="now"), \
                    mock.patch.object(maya, "engine_stamp_verdict", return_value=("current", maya.QFN_TARGET, None)), \
                    mock.patch.object(maya, "compile_engine_metal") as engine, contextlib.redirect_stdout(io.StringIO()):
                maya.refresh_engine(cfg)
            self.assertEqual(reader.call_count, calls)
            engine.assert_not_called()                 # (the engine's own stamp is current)
            if calls:
                self.assertEqual(reader.call_args.args[1], {"backend": "metal"})
                self.assertEqual(reader.call_args.args[3], Path("/llama"))
                self.assertFalse(reader.call_args.args[0].rebuild)
        with mock.patch.object(maya, "qfn_vision_reader", return_value=None), mock.patch.object(maya, "read_json", return_value=meta), \
                mock.patch.object(maya, "fail", side_effect=SystemExit) as f, self.assertRaises(SystemExit):
            maya.refresh_metal_inputs(pics)
        self.assertIn("picture reader", f.call_args.args[0])
        mtp = ["--mtp", "/nonexistent/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"]
        with mock.patch.object(maya, "fail", side_effect=SystemExit) as f, self.assertRaises(SystemExit):
            maya.refresh_metal_inputs({**pics, "vision": None, "args": mtp})
        self.assertIn("drafter", f.call_args.args[0])

    def test_old_reader_path_is_moved(self):
        """A config written for the earlier Mac engine's build (build-metal/qwen4/vision-qfn): its vision entry names
        QFN's reader in build-vision-qfn after the start's migration; other readers stay as they are."""
        old = {"vision": {"exe": "/i/build-metal/qwen4/vision-qfn", "gpu": True}, "vision_off": None}
        self.assertTrue(maya.migrate_qwen4_mac_vision(old))
        self.assertEqual(old["vision"]["exe"], str(maya.qfn_vision_exe(False)))
        self.assertFalse(maya.migrate_qwen4_mac_vision(old))
        for exe in ("/i/build-vision-qfn/bin/vision-qfn", "/i/build-metal/qfn/vision-glm"):
            self.assertFalse(maya.migrate_qwen4_mac_vision({"vision": {"exe": exe}}))

    def test_retired_engine_config_is_set_up_again(self):
        """A config that runs saguaro-qwen4-metal (production's before 1.3.0): a start runs the setup on it unattended
        (its port kept); when that leaves it on the old engine the start stops with the repair line."""
        old = {"exe": "/i/build-metal/qwen4/" + maya.RETIRED_QWEN4_MAC, "backend": "metal", "arch": "qwen4exp",
               "port": 8080, "installer": {"family": "qfn", "engine": maya.RETIRED_QWEN4_MAC, "qwen4_quant": "ud-iq3_xxs"}}
        self.assertTrue(maya.qwen4_mac_retired(old))
        self.assertTrue(maya.qwen4_mac_retired({"installer": {"engine": maya.RETIRED_QWEN4_MAC}}))
        self.assertFalse(maya.qwen4_mac_retired({"exe": str(maya.qfn_exe())}))
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "saguaro-qwen4-35b-a3b-ud-iq3_xxs-metal.json"
            p.write_text(json.dumps(old))
            new = {**old, "exe": str(maya.qfn_exe()), "installer": {"family": "qfn", "engine": "saguaro-qfn"}}
            runs = []

            def setup(cmd, **kw):
                runs.append(cmd)
                p.write_text(json.dumps(new))
                return mock.Mock(returncode=0)
            with mock.patch.object(maya.subprocess, "run", side_effect=setup), \
                    mock.patch.object(maya, "check_parallel"), mock.patch.object(maya, "rename_programs"), \
                    mock.patch.object(maya, "select_build_backend", side_effect=SystemExit), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                maya.server_command(p, args())
            self.assertEqual(len(runs), 1)
            self.assertIn("--setup", runs[0])
            self.assertEqual(runs[0][runs[0].index("--config") + 1], str(p))
            self.assertEqual(runs[0][runs[0].index("--port") + 1], "8080")
            self.assertEqual(runs[0][runs[0].index("--qwen4-quant") + 1], "ud-iq3_xxs")
            p.write_text(json.dumps(old))
            with mock.patch.object(maya.subprocess, "run", return_value=mock.Mock(returncode=1)), \
                    mock.patch.object(maya, "check_parallel"), mock.patch.object(maya, "rename_programs"), \
                    mock.patch.object(maya, "fail", side_effect=SystemExit) as f, \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                maya.server_command(p, args())
            self.assertIn(maya.RETIRED_QWEN4_MAC, f.call_args.args[0])
            self.assertIn("--setup", f.call_args.args[1])

    def compiled_cfg(self, t: Path, quant: str, context: int, env: dict | None = None, mmproj: Path | None = None,
                     ram: float = 32.0, cli_env: list | None = None, asked: bool = False, prev: dict | None = None,
                     **kw) -> tuple:
        """set_up_qwen4_mac: the engine build, pack, --print-path and the picture reader's build mocked.
        `env` sets the process environment; `cli_env` is the setup's own --env (a KEY=VALUE list); `asked`: the RAM
        question asked (else a dedicated box, as before it); `prev`: the config the setup starts from."""
        shard1 = t / f"Qwen4-35B-A3B-{quant.upper()}-00001-of-00002.gguf"
        shard2 = t / f"Qwen4-35B-A3B-{quant.upper()}-00002-of-00002.gguf"
        pc = {"backend": "metal", "gpus": [{"index": 0, "name": "Apple M2 Max", "vram_gb": 0.85 * ram}]}
        exe = t / "qfn" / "saguaro-qfn"
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_text("")
        vexe = t / "vision-qfn"
        with mock.patch.dict(os.environ, env or {}), \
                mock.patch.object(maya, "mem_gb", return_value=(ram, ram - 2)), \
                mock.patch.object(maya, "tools_step", return_value=t), \
                mock.patch.object(maya, "build_step", return_value={}) as build, \
                mock.patch.object(maya, "qfn_exe", return_value=exe), \
                mock.patch.object(maya, "qfn_vision_reader", side_effect=lambda *a: vexe if vexe.exists() else None) as mbuild, \
                mock.patch.object(maya, "qwen4_download", return_value=[mmproj] if mmproj else None), \
                mock.patch.object(maya, "qwen4_files_step", return_value=[shard1, shard2]), \
                mock.patch.object(maya, "qwen4_tokenizer_step", return_value=t / "qwen4"), \
                mock.patch.object(maya, "qwen4_engine_path", return_value={"path": "compiled"}) as path, \
                mock.patch.object(maya, "qwen4_pack_step", return_value=t / "pack") as pack, \
                mock.patch.object(maya.CN, "locate", side_effect=lambda root, stem: t / f"{stem}.json"), \
                mock.patch.object(maya, "write_run_script", return_value=t / "run.sh"), \
                mock.patch.object(maya.RB, "asked", return_value=asked), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            p = maya.set_up_qwen4_mac(args(backend="metal", models_dir=str(t), qwen4_quant=quant, context=context,
                                           env=cli_env or [], **kw),
                                      prev or {}, pc)
        self.calls = (build.call_args_list, path.call_args_list, pack.call_args_list)
        self.reader_builds = mbuild.call_args_list
        return json.loads(Path(p).read_text()), out.getvalue(), shard1, shard2

    def test_ram_budget(self):
        """Shared-machine mode (1.3.4): a 32 GB Mac is asked "How much RAM can Saguaro use?"; Enter (--yes) on a fresh
        setup takes the recommended 12 GB - the experts streamed into an arena of what is left beside the dense part;
        --ram-budget-gib answers it; an earlier config without an answer stays as it was (all of it, resident)."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            cfg, out, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 262144, asked=True)
            self.assertEqual(cfg["env"]["SAGUARO_METAL_STREAM"], "1")
            self.assertEqual(cfg["installer"]["ram_budget_gib"], 12)
            held = maya.QWEN4_COMPILED_METAL_DENSE_GIB + maya.QWEN4_COMPILED_METAL_FIXED_GIB
            self.assertAlmostEqual(float(cfg["env"]["SAGUARO_METAL_ARENA_GB"]), (12 - held) * 2 ** 30 / 1e9, delta=0.06)
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            cfg, _, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 262144, ram_budget_gib=16)
            self.assertEqual(cfg["installer"]["ram_budget_gib"], 16)   # (the flag answers even where it is not asked)
            self.assertAlmostEqual(float(cfg["env"]["SAGUARO_METAL_ARENA_GB"]), (16 - held) * 2 ** 30 / 1e9, delta=0.06)
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            cfg, _, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 262144)
            cfg2, _, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 262144, asked=True)   # (an update of that install)
            self.assertEqual(cfg2["env"]["SAGUARO_METAL_STREAM"], "0")
            self.assertNotIn("ram_budget_gib", cfg2["installer"])

    def test_compiled_path_config(self):
        """Qwen4-35B-A3B on a Mac: saguaro-qfn (built as QFN_TARGET), QFN's pack of shard 1
        and its Metal arguments (the PLE shard, an expert profile for the --spec window, every expert resident), drafting
        with shard 1's MTP block by default (--mtp <shard 1>, one draft in --spec 2's window; D-056 reversed 12-22), no
        pictures; the installer record names the path and the engine."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            cfg, out, s1, s2 = self.compiled_cfg(t, "ud-iq3_xxs", 262144)
            builds, paths, packs = self.calls
            a = cfg["args"]
            self.assertEqual(Path(cfg["exe"]).name, "saguaro-qfn")
            self.assertEqual(builds[0].args[3], maya.QFN_TARGET)
            self.assertEqual(paths[0].kwargs["exe"].name, "saguaro-qfn")
            self.assertEqual(packs[0].args[2], [s1, s2])
            self.assertEqual(a[a.index("--pack") + 1], str(t / "pack"))
            self.assertEqual(a[a.index("--native") + 1], str(s1))
            self.assertEqual(a[a.index("--ple-gguf") + 1], str(s2))
            self.assertEqual(a[a.index("--spec") + 1], "2")
            self.assertEqual(a[a.index("--max-context") + 1], "262144")
            prof = Path(a[a.index("--expert-profile") + 1])
            self.assertEqual(prof.read_bytes()[:4], b"STRP")
            import struct
            self.assertEqual(struct.unpack("<5I", prof.read_bytes()[4:24])[:3], (1, 40, 256))
            self.assertEqual(a[a.index("--mtp") + 1], str(s1))
            self.assertIn("drafting: one MTP draft a step", out)
            for flag in ("--vision", "--kv", "--mtp-max-t"):
                self.assertNotIn(flag, a)
            self.assertEqual(cfg["env"]["SAGUARO_METAL_STREAM"], "0")
            self.assertEqual((cfg["arch"], cfg["backend"]), ("qwen4exp", "metal"))
            self.assertEqual(cfg["installer"]["qwen4_path"], "compiled")
            self.assertNotIn("qwen4_engine", cfg["installer"])
            self.assertEqual(paths[0].kwargs.get("exe"), t / "qfn" / "saguaro-qfn")
            self.assertTrue(cfg["tokenizer"].endswith(str(Path("pack") / "tokenizer")))
            self.assertNotIn("vision", cfg)
            self.assertIn("QFN's compiled engine for Qwen4", out)

    def test_compiled_path_pictures(self):
        """The mmproj here and QFN's vision-qfn built for Metal (step 8): the config gets --vision and a resident GPU
        "vision" entry; no mmproj, no reader or --no-vision: text only.  UD-Q4_K_XL
        (its 24.7 GB shard 1 bigger than one Metal buffer on 32 GB) streams its experts, pictures on or off."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            mm = t / "Qwen4-35B-A3B" / "mmproj-F16.gguf"
            (t / "vision-qfn").write_text("")
            cfg, out, s1, _ = self.compiled_cfg(t, "ud-iq3_xxs", 131072, mmproj=mm)
            builds = self.reader_builds
            none, out2, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 131072)
            off, out3, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 131072, mmproj=mm, no_vision=True)
            off_builds = self.reader_builds
            q4, out5, _, _ = self.compiled_cfg(t, "ud-q4_k_xl", 32768, mmproj=mm)
            q4t, _, _, _ = self.compiled_cfg(t, "ud-q4_k_xl", 32768, mmproj=mm, no_vision=True)
            (t / "vision-qfn").unlink()
            nobuild, out4, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 131072, mmproj=mm)
        self.assertEqual(Path(cfg["exe"]).name, "saguaro-qfn")
        self.assertEqual(cfg["args"][-1], "--vision")
        self.assertEqual(cfg["args"][-3:-1], ["--mtp", str(s1)])     # (IQ3_XXS at 128K drafts with pictures on)
        self.assertNotIn("--beside-gib", cfg["args"])
        self.assertEqual(cfg["vision"], {"exe": str(t / "vision-qfn"), "mmproj": str(mm), "model": str(s1), "gpu": True,
                                         "max_tokens": 1024, "no_pad_resize": True, "min_tokens": 64})
        self.assertEqual(cfg["installer"]["mmproj"], str(mm))
        self.assertEqual(builds[0].args[1]["backend"], "metal")
        self.assertIn("pictures: ON - vision-qfn", out)
        for c, o in ((none, out2), (off, out3), (nobuild, out4)):
            self.assertEqual(Path(c["exe"]).name, "saguaro-qfn")
            self.assertNotIn("--vision", c["args"])
            self.assertNotIn("vision", c)
        self.assertIn("mmproj-F16.gguf) is not here", out2)
        self.assertEqual(off_builds, [])                              # (--no-vision: no reader built)
        self.assertIn("pictures: off (--no-vision)", out3)
        for c in (q4, q4t):
            self.assertEqual(Path(c["exe"]).name, "saguaro-qfn")
            self.assertEqual(c["env"]["SAGUARO_METAL_STREAM"], "1")
        self.assertEqual(q4["args"][-1], "--vision")
        self.assertNotIn("--vision", q4t["args"])
        self.assertEqual(q4["env"]["SAGUARO_METAL_ARENA_GB"], q4t["env"]["SAGUARO_METAL_ARENA_GB"])   # (the GPU's room binds both)
        self.assertIn("experts: streamed from the SSD", out5)

    def test_compiled_path_pictures_memory(self):
        """32 GB, UD-IQ3_XXS: saguaro-qfn holds ~19.3 GiB from its start at any context (its K/V starts at 32K
        cells and grows with the conversation), so the reader's 1.2 fits the 24.96 GiB working set: 1M with pictures,
        resident and drafted, is recommended; --no-vision recommends 1M too."""
        self.assertAlmostEqual(maya.qwen4_compiled_metal_gib("35b-a3b", "ud-iq3_xxs"), 19.3, places=1)
        self.assertAlmostEqual(maya.qwen4_compiled_metal_kv_gib(1048576), 13.9, places=1)
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            mm = t / "Qwen4-35B-A3B" / "mmproj-F16.gguf"
            (t / "vision-qfn").write_text("")
            rec, out, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", None, mmproj=mm)
            text, _, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", None, mmproj=mm, no_vision=True)
        ctx = lambda c: c["args"][c["args"].index("--max-context") + 1]
        self.assertEqual(Path(rec["exe"]).name, "saguaro-qfn")
        self.assertEqual((ctx(rec), rec["args"][-1]), ("1048576", "--vision"))
        self.assertIn("vision", rec)
        self.assertIn("--mtp", rec["args"])
        self.assertEqual(rec["env"]["SAGUARO_METAL_STREAM"], "0")
        self.assertNotIn("pictures: off", out)
        self.assertIn("1M (recommended) - the int8 K/V grows with each conversation", out)
        self.assertEqual(ctx(text), "1048576")

    def test_compiled_path_drafting_off(self):
        """--drafting off on a new setup, or a quant whose file has no MTP block (its own drafter file, even when
        --drafting on asks): the compiled Mac config writes no --mtp."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            cfg, out, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 262144, drafting="off")
            with mock.patch.object(maya, "qwen4_mtp_separate", return_value=True):
                cfg2, _, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 262144)
                cfg3, _, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 262144, drafting="on")
        self.assertEqual(Path(cfg["exe"]).name, "saguaro-qfn")
        for c in (cfg, cfg2, cfg3):
            self.assertNotIn("--mtp", c["args"])
        self.assertIn("drafting: off", out)

    def test_compiled_path_drafting_off_drops_an_old_mtp(self):
        """--drafting off over a config that drafted drops its --mtp (saved conversations are a cache: the drafter's
        memory is not kept to protect them); the default after that drafts again."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            on, _, s1, _ = self.compiled_cfg(t, "ud-iq3_xxs", 262144)
            off, out, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 262144, drafting="off")
            back, _, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 262144)
        self.assertEqual(on["args"][on["args"].index("--mtp") + 1], str(s1))
        self.assertNotIn("--mtp", off["args"])
        self.assertNotIn("--mtp-max-t", off["args"])
        self.assertIn("drafting: off", out)
        self.assertEqual(back["args"][back["args"].index("--mtp") + 1], str(s1))

    def test_compiled_path_drafting_measure_drafts(self):
        """--drafting measure on a Mac drafts (the Mac does not measure MTP drafting) and says so in one line."""
        with tempfile.TemporaryDirectory() as t:
            cfg, out, s1, _ = self.compiled_cfg(Path(t), "ud-iq3_xxs", 262144, drafting="measure")
        self.assertEqual(cfg["args"][cfg["args"].index("--mtp") + 1], str(s1))
        self.assertIn("--drafting measure: the Mac does not measure MTP drafting - it drafts", out)

    def test_compiled_path_no_speed_calibration_drafts_as_drafting_on(self):
        """--no-speed-calibration is "the same as --drafting on" (its help) on a Mac too."""
        with tempfile.TemporaryDirectory() as t:
            cfg, _, s1, _ = self.compiled_cfg(Path(t), "ud-iq3_xxs", 262144, no_speed_calibration=True)
        self.assertEqual(cfg["args"][cfg["args"].index("--mtp") + 1], str(s1))

    def test_compiled_path_drafting_on(self):
        """--drafting on (as the default): the compiled Mac config writes --mtp <shard 1> - resident (UD-IQ3_XXS) and
        streamed (UD-Q4_K_XL, the MTP block's experts staying in memory) - and the setup line names the draft."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            cfg, out, s1, _ = self.compiled_cfg(t, "ud-iq3_xxs", 262144, drafting="on")
            st, outs, st1, _ = self.compiled_cfg(t, "ud-q4_k_xl", 131072, drafting="on")
        self.assertEqual(Path(cfg["exe"]).name, "saguaro-qfn")
        self.assertEqual(cfg["args"][cfg["args"].index("--mtp") + 1], str(s1))
        self.assertEqual(st["args"][st["args"].index("--mtp") + 1], str(st1))
        self.assertEqual(st["env"]["SAGUARO_METAL_STREAM"], "1")
        for o in (out, outs):
            self.assertIn("drafting: one MTP draft a step", o)

    def test_compiled_path_streams(self):
        """Experts that do not all fit (UD-Q4_K_XL on 32 GB, its shard 1 bigger than one Metal buffer): saguaro-qfn
        streams them from the SSD (SAGUARO_METAL_STREAM=1) into an arena of Metal's share, held to the RAM macOS's keep
        and the spare leave, less what it holds beside it - the same at every context; it learns the routing into its
        expert profile and drafts with shard 1's MTP block; a setup again writes the engine's choice, keeps an arena set
        by hand; an arena under QWEN4_COMPILED_METAL_ARENA_MIN_GIB: the pictures go off when that leaves the room
        (32 GB, UD-Q4_K_XL beside a big reader), else the setup stops (16 GB)."""
        ram_room = 32 - 7.0 - maya.QWEN4_COMPILED_METAL_RAM_SPARE_GIB
        arena = min(min(0.78 * 32 - 1.0, ram_room) - 3.1 - 3.3 - 1.2, 0.78 * 32 - 10.25 - 2.8)   # (the GPU's room binds, pictures or not)
        self.assertAlmostEqual(maya.qwen4_compiled_metal_arena_gib(0.85 * 32, 32, True), arena, places=3)
        self.assertAlmostEqual(maya.qwen4_compiled_metal_arena_gib(0.85 * 32, 32, False), arena, places=3)
        st = maya.qwen4_compiled_metal_streams
        self.assertTrue(st("35b-a3b", "ud-q4_k_xl", 0.85 * 32, 32))
        self.assertFalse(st("35b-a3b", "ud-iq3_xxs", 0.85 * 32, 32))
        self.assertTrue(st("35b-a3b", "ud-iq3_xxs", 0.85 * 24, 24))
        self.assertFalse(st("35b-a3b", "ud-q4_k_xl", 0.85 * 48, 48))
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            cfg, out, s1, _ = self.compiled_cfg(t, "ud-q4_k_xl", 131072, drafting="on")
            a = cfg["args"]
            prof = a[a.index("--expert-profile") + 1]
            self.assertEqual(Path(cfg["exe"]).name, "saguaro-qfn")
            self.assertEqual(cfg["env"]["SAGUARO_METAL_STREAM"], "1")
            self.assertEqual(cfg["env"]["SAGUARO_METAL_ARENA_GB"], f"{arena * 2 ** 30 / 1e9:.1f}")
            self.assertEqual(cfg["env"]["SAGUARO_METAL_EXPERT_PROFILE_SAVE"], prof)
            self.assertEqual(a[a.index("--mtp") + 1], str(s1))
            self.assertEqual(cfg["installer"]["qwen4_path"], "compiled")
            self.assertIn("experts: streamed from the SSD", out)
            cfgp = Path(t / f"{maya.Q.config_stem('qwen4', '35b-a3b-ud-q4_k_xl')}-metal.json")
            self.assertEqual(cfg["installer"]["arena_gb"], cfg["env"]["SAGUARO_METAL_ARENA_GB"])
            q32, _, _, _ = self.compiled_cfg(t, "ud-q4_k_xl", 32768)   # (the same arena at every context)
            self.assertEqual(q32["env"]["SAGUARO_METAL_ARENA_GB"], cfg["env"]["SAGUARO_METAL_ARENA_GB"])
            cfgp.write_text(json.dumps({**q32, "env": {**q32["env"], "SAGUARO_METAL_ARENA_GB": "9.0",
                                                       "SAGUARO_METAL_STREAM": "0"}}))
            again, _, _, _ = self.compiled_cfg(t, "ud-q4_k_xl", 131072)
            self.assertEqual((again["env"]["SAGUARO_METAL_STREAM"], again["env"]["SAGUARO_METAL_ARENA_GB"]), ("1", "9.0"))
            res, _, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 262144)   # (resident again: no arena, no profile save)
            self.assertEqual(res["env"]["SAGUARO_METAL_STREAM"], "0")
            self.assertNotIn("SAGUARO_METAL_ARENA_GB", res["env"])
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            with mock.patch.object(maya, "fail", side_effect=SystemExit) as f, self.assertRaises(SystemExit):
                self.compiled_cfg(t, "ud-q4_k_xl", 1048576, ram=16.0)
            self.assertIn("at least 4 GiB", f.call_args.args[0])
            self.assertIn("smaller quant", f.call_args.args[1])
            mm = t / "Qwen4-35B-A3B" / "mmproj-F16.gguf"
            (t / "vision-qfn").write_text("")
            with mock.patch.object(maya.Q4F, "METAL_VISION_GIB", 13.0):   # (a reader that eats the arena's room)
                tight, out3, _, _ = self.compiled_cfg(t, "ud-q4_k_xl", 1048576, mmproj=mm)
            self.assertEqual(tight["env"]["SAGUARO_METAL_STREAM"], "1")
            self.assertNotIn("--vision", tight["args"])
            self.assertIn("pictures: off - streaming the experts", out3)

    def test_compiled_path_env_drop(self):
        """U2's `--env KEY=` on the compiled Mac path (the review's MEDIUM 1 - the sweep's fourth metal-family
        writer): the sentinel never reaches the written config.  The arena key the setup's own layer carries, a key
        the config before keeps and a key that exists nowhere all drop cleanly (a plain dict unpack used to put
        parse_env's ENV_DROP into the env and json.dumps raised); with no --env the merge is the old dict merge."""
        stem = maya.Q.config_stem("qwen4", "35b-a3b-ud-q4_k_xl")
        old = json.dumps({"exe": "old", "env": {"SAGUARO_HAND_SET": "7", "SAGUARO_OLD_KEY": "yes"}})
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / f"{stem}-metal.json").write_text(old, encoding="utf-8")
            cfg, out, _, _ = self.compiled_cfg(t, "ud-q4_k_xl", 131072,
                                               cli_env=["SAGUARO_METAL_ARENA_GB=", "SAGUARO_HAND_SET=",
                                                        "SAGUARO_NOWHERE="])
            self.assertNotIn("SAGUARO_METAL_ARENA_GB", cfg["env"])      # (the arena key dropped: no sentinel, no crash)
            self.assertNotIn("SAGUARO_HAND_SET", cfg["env"])            # (a key the config before kept: dropped)
            self.assertEqual(cfg["env"]["SAGUARO_OLD_KEY"], "yes")      # (the keys beside them: kept)
            self.assertEqual(cfg["env"]["SAGUARO_METAL_STREAM"], "1")
            self.assertIn("SAGUARO_METAL_EXPERT_PROFILE_SAVE", cfg["env"])
            for v in cfg["env"].values():
                self.assertIsNot(v, maya.ENV_DROP)
            self.assertIn("experts: streamed from the SSD", out)
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / f"{stem}-metal.json").write_text(old, encoding="utf-8")
            cfg, _, _, _ = self.compiled_cfg(t, "ud-q4_k_xl", 131072)
            self.assertEqual(cfg["env"]["SAGUARO_HAND_SET"], "7")       # (no --env: the config before's env merges as before)
            self.assertEqual(cfg["env"]["SAGUARO_OLD_KEY"], "yes")
            self.assertIn("SAGUARO_METAL_ARENA_GB", cfg["env"])

    def test_compiled_path_drafts_at_1m(self):
        """--context 1048576 keeps --mtp as 256K does (every expert on the GPU, resident or in its arena), by default
        and with --drafting on; UD-IQ3_XXS stays resident at 1M (its K/V grows with the conversation), UD-Q4_K_XL
        streams at both."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            for q, ctx in (("ud-iq3_xxs", 262144), ("ud-iq3_xxs", 1048576), ("ud-q4_k_xl", 1048576)):
                cfg, out, s1, _ = self.compiled_cfg(t, q, ctx, no_vision=True, drafting="on")
                a = cfg["args"]
                self.assertEqual(Path(cfg["exe"]).name, "saguaro-qfn", (q, ctx))
                self.assertEqual(a[a.index("--mtp") + 1], str(s1), (q, ctx))
                self.assertIn("drafting: one MTP draft a step", out)
                self.assertEqual(cfg["env"]["SAGUARO_METAL_STREAM"], "0" if q == "ud-iq3_xxs" else "1")
                dflt, _, _, _ = self.compiled_cfg(t, q, ctx, no_vision=True)   # (the default drafts at any context)
                self.assertEqual(dflt["args"][dflt["args"].index("--mtp") + 1], str(s1), (q, ctx))
                self.assertNotIn("--mtp-max-t", dflt["args"], (q, ctx))
            self.assertGreaterEqual(float(cfg["env"]["SAGUARO_METAL_ARENA_GB"]), maya.QWEN4_COMPILED_METAL_ARENA_MIN_GIB)

    def test_compiled_path_state_is_the_installs(self):
        """Two installs on one models folder (production and its beta): Qwen4's sessions and expert profile
        go in each install's var/models/Qwen4-35B-A3B; the install whose config named <model>/var takes it over by a
        rename, the other starts empty - they never share a path."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            d, prod, beta = t / "Qwen4-35B-A3B", t / "prod", t / "beta"
            (d / "var" / "sessions").mkdir(parents=True)
            (d / "var" / "sessions" / "chat.bin").write_text("kept")
            (d / "var" / "expert-profile-qfn-qwen4.bin").write_text("learned")
            stem = maya.Q.config_stem("qwen4", "35b-a3b-ud-iq3_xxs")
            (t / f"{stem}-metal.json").write_text(json.dumps({"args": ["--session-dir", str(d / "var" / "sessions")]}))
            with mock.patch.object(maya, "ROOT", prod):
                mine, _, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 262144, no_vision=True)
            (t / f"{stem}-metal.json").unlink()        # (the beta: no config of its own before)
            with mock.patch.object(maya, "ROOT", beta):
                other, out, _, _ = self.compiled_cfg(t, "ud-iq3_xxs", 262144, no_vision=True)
            own = prod / "var" / "models" / "Qwen4-35B-A3B"
            new = beta / "var" / "models" / "Qwen4-35B-A3B"
            for cfg, var in ((mine, own), (other, new)):
                a = cfg["args"]
                self.assertEqual(a[a.index("--session-dir") + 1], str(var / "sessions"))
                self.assertEqual(a[a.index("--expert-profile") + 1], str(var / "expert-profile-qfn-qwen4.bin"))
                self.assertFalse(any(str(d / "var") in str(x) for x in a + list(cfg["env"].values())))
            self.assertEqual((own / "sessions" / "chat.bin").read_text(), "kept")             # (taken over by rename)
            self.assertEqual((own / "expert-profile-qfn-qwen4.bin").read_text(), "learned")
            self.assertEqual((new / "expert-profile-qfn-qwen4.bin").read_bytes()[:4], b"STRP")  # (the beta: its own)
            self.assertEqual(list((new / "sessions").iterdir()), [])
            self.assertEqual([f.name for f in (d / "var").iterdir()], [maya.STATE_MOVED])
            sib = {"args": ["--session-dir", str(d / "var" / "sessions"), "--native", str(t / "x.gguf")],
                   "env": {"SAGUARO_METAL_EXPERT_PROFILE_SAVE": str(d / "var" / "expert-profile-qfn-qwen4.bin")}}
            with mock.patch.object(maya, "ROOT", prod):  # (UD-Q4_K_XL's config of the same install, written before)
                self.assertEqual(maya.follow_moved_state(sib), own)
            self.assertEqual(sib["args"], ["--session-dir", str(own / "sessions"), "--native", str(t / "x.gguf")])
            self.assertEqual(sib["env"]["SAGUARO_METAL_EXPERT_PROFILE_SAVE"], str(own / "expert-profile-qfn-qwen4.bin"))
            with mock.patch.object(maya, "ROOT", t / "third"):   # (an install with no state of its own: left alone)
                self.assertIsNone(maya.follow_moved_state({"args": ["--session-dir", str(d / "var" / "sessions")]}))

    def test_compiled_metal_build(self):
        """compile_engine_metal for QFN_TARGET: engines/qfn/metal into build-metal/qfn with no geometry switch (the
        one saguaro-qfn reads Qwen3.8-Flash-Next's or Qwen4-35B-A3B's sizes from the GGUF)."""
        got = []
        with tempfile.TemporaryDirectory() as t:
            with mock.patch.object(maya, "pick_cmake", return_value="cmake"), \
                    mock.patch.object(maya, "cached_generator", return_value=None), \
                    mock.patch.object(maya, "venv_tool", side_effect=lambda n: "/venv/ninja" if n == "ninja" else None), \
                    mock.patch.object(maya.shutil, "which", return_value=None), \
                    mock.patch.object(maya, "metal_cpp_step", return_value=Path("/m")), \
                    mock.patch.object(maya, "cmake_steps", side_effect=lambda conf, build, env, x: got.append((conf, build)) or 0), \
                    mock.patch.object(maya, "STAMP", Path(t) / "stamp.json"), \
                    mock.patch.object(maya, "read_json", return_value={}), \
                    contextlib.redirect_stdout(io.StringIO()):
                meta = maya.compile_engine_metal(Path("/llama"), "src", target=maya.QFN_TARGET)
        (conf, _), = got
        self.assertFalse([c for c in conf if "GEO" in c])
        self.assertEqual(conf[conf.index("-B") + 1], str(maya.BUILD / "qfn"))
        self.assertEqual(meta["targets"], [maya.QFN_TARGET])

    def test_engine_config_is_moved(self):
        """A 1.3.x config of Qwen4 on <build>/qfn-qwen4/saguaro-qfn-qwen4 (every backend): <build>/qfn/saguaro-qfn after
        the start's migration, the unread qwen4_engine key dropped; once moved, nothing more to do."""
        for build, be in (("build-metal", "metal"), ("build", "cuda"), ("build-hip", "hip")):
            old = {"exe": f"/i/{build}/qfn-qwen4/saguaro-qfn-qwen4", "backend": be,
                   "installer": {"qwen4_engine": "saguaro-qfn-qwen4", "qwen4_quant": "ud-iq3_xxs"}}
            self.assertTrue(maya.migrate_qwen4_engine(old))
            # (the migration rewrites the path through Path: as the platform renders it)
            self.assertEqual(old["exe"], str(Path(f"/i/{build}/qfn/saguaro-qfn")))
            self.assertNotIn("qwen4_engine", old["installer"])
            self.assertFalse(maya.migrate_qwen4_engine(old))
        self.assertFalse(maya.migrate_qwen4_engine({"exe": "/i/build/qfn/saguaro-qfn", "backend": "cuda"}))


@unittest.skipIf(D is None, f"{_dayone_missing} is not installed (./saguaro.sh --setup installs it into .venv)")
class DayOne(unittest.TestCase):
    def run_dry(self, argv, env=None):
        out = io.StringIO()
        with mock.patch.dict(os.environ, env or {}), contextlib.redirect_stdout(out):
            self.assertEqual(D.main(argv + ["--dry-run"]), 0)
        return out.getvalue()

    def test_local_folder(self):
        with tempfile.TemporaryDirectory() as t, next_model():
            src, out = Path(t) / "src", Path(t) / "out"
            (src / "tokenizer-compat").mkdir(parents=True)
            (src / "config.json").write_text(json.dumps({
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "text_config": {"hidden_size": 2048, "num_hidden_layers": 40, "num_experts": 512},
                "vision_config": {"depth": 27}}))
            (src / "tokenizer-compat" / "tokenizer.json").write_text(json.dumps({"model": {"ignore_merges": True}}))
            text = self.run_dry([str(src), "--out", str(out), "--model", "next", "--quants", "q4_k_m"])
            pub = self.run_dry([str(src), "--out", str(out)])
            self.assertFalse(out.exists())                             # (a dry run writes nothing)
        self.assertIn("Qwen4-35B-A3B (moe, 35b-a3b)", pub)              # (found from config.json)
        self.assertIn("is published as GGUF (unsloth/Qwen4-35B-A3B-GGUF)", pub)
        self.assertIn("tokenizer-compat/tokenizer.json (pre-tokenizer qwen4", pub)
        self.assertIn("vision tower: present - not converted", pub)
        self.assertIn("num_experts is 512 (the catalog says 256", pub)
        self.assertIn("Qwen4-Next (dense, next)", text)
        self.assertIn("convert_hf_to_gguf.py", text)
        self.assertIn("--outtype bf16", text)
        self.assertIn("Qwen4-Next-Q4_K_M.gguf Q4_K_M", text)
        self.assertIn("--model qwen4-next-q4_k_m", text)

    def test_published_model_is_not_converted(self):
        with self.assertRaises(SystemExit) as e, contextlib.redirect_stdout(io.StringIO()):
            D.main(["Qwen/Qwen4-35B-A3B", "--any-llama"])
        self.assertIn("nothing to convert", str(e.exception))

    def test_repo_token_never_shown(self):
        with next_model():
            text = self.run_dry(["Qwen/Qwen4-Next"], {"HF_TOKEN": "hf_secret_value"})
        self.assertNotIn("hf_secret_value", text)
        self.assertIn("HF_TOKEN from the environment (not shown)", text)
        self.assertIn("Qwen4-Next (dense, next)", text)
        self.assertIn("--config -", text)                              # (curl reads the header from its stdin)

    def test_curl_gets_the_token_on_stdin(self):
        plan = D.Plan(dry=False)
        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_secret_value"}), \
                mock.patch.object(D.subprocess, "run") as run, contextlib.redirect_stdout(io.StringIO()) as out:
            D.download(plan, "Qwen/Qwen4-Next", "main", Path("/tmp/x"), [("config.json", 5), ("README.md", 1)])
        cmd, kw = run.call_args[0][0], run.call_args[1]
        self.assertEqual(run.call_count, 1)                            # (README.md is not wanted)
        self.assertNotIn("hf_secret_value", " ".join(cmd) + out.getvalue())
        self.assertIsInstance(kw["input"], bytes)                      # (Plan.run's stdin goes as bytes: no OS translates it)
        self.assertIn(b"hf_secret_value", kw["input"])

    def test_llama_check(self):
        with tempfile.TemporaryDirectory() as t:
            llama = Path(t)
            self.assertIn("not a llama.cpp checkout", D.llama_ok(llama))
            (llama / "convert_hf_to_gguf.py").write_text("")
            (llama / "conversion").mkdir()
            (llama / "conversion" / "qwen4exp.py").write_text('@ModelBase.register("Qwen4ExpForCausalLM")')
            self.assertIn("predates llama.cpp PR 33626", D.llama_ok(llama))
            (llama / "conversion" / "qwen4exp.py").write_text('"Qwen4MoeForCausalLM", "Qwen4ForCausalLM"')
            self.assertIsNone(D.llama_ok(llama))

    def test_model_by_repo_or_name(self):
        self.assertEqual(D.model_key(None, "Qwen/Qwen4-35B-A3B", None), "35b-a3b")
        with next_model():
            self.assertEqual(D.model_key(None, "someone/Qwen4-Next-Instruct", None), "next")
        with self.assertRaises(SystemExit):
            D.model_key(None, "someone/other", None)


class ImportCatalogQwen4(unittest.TestCase):
    def test_import_finds_qwen4_files_and_places_the_shared_ngram_shard_with_its_quant(self):
        import importlib.util
        import maya_import as MI
        spec = importlib.util.spec_from_file_location("sg_import", str(ROOT / "saguaro.py"))
        sg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sg)
        cat = sg.import_catalog(Path("/models"))
        by = {}
        for e in cat:
            by.setdefault(e["sha"][0], []).append(e)
        q = F.model("35b-a3b")["quants"]["ud-q4_k_xl"]["files"]
        found = [(Path(f"/in/{n}"), Path(f"/in/{n}"), v[0], by[v[1]]) for n, v in q.items()]
        mtp = F.model("35b-a3b")["mtp"]["files"]
        found += [(Path(f"/in/{n}"), Path(f"/in/{n}"), v[0], by[v[1]]) for n, v in mtp.items()]
        placed, shared = MI.choose(found)
        self.assertEqual(shared, [])
        rels = sorted(e["rel"] for _, _, _, hits in placed for e in hits)
        self.assertEqual(rels, ["Qwen4-35B-A3B/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"] +
                         [f"Qwen4-35B-A3B/UD-Q4_K_XL/{n}" for n in sorted(q)])
        self.assertFalse(any("//" in e["rel"] for e in cat))


class DefaultParallel(unittest.TestCase):
    """Conversations at once when the setup is not told: by where the experts sit and the RAM (issue #2: a 2x T4
    split was written with one answer at a time)."""

    def test_rule(self):
        self.assertEqual(F.default_parallel("vram", 252, False), 8)
        self.assertEqual(F.default_parallel("vram", 128, False), 4)
        self.assertEqual(F.default_parallel("vram", 32, False), 2)
        self.assertEqual(F.default_parallel("ram", 252, False), 2)      # (experts partly outside VRAM)
        self.assertEqual(F.default_parallel("vram", 252, True), 1)      # (a dense split)


class StreamExperts(unittest.TestCase):
    """engines/qfn/metal/tools/stream_experts.py reads the trunk's layers and experts from the GGUF: 48 x 512 for
    Flash-Next, 40 x 256 for Qwen4-35B-A3B (its NextN block, blk.40, left out) - here on tiny GGUFs."""

    @staticmethod
    def gguf(path: Path, n_layers: int, n_expert: int, nextn: int) -> None:
        import struct
        def s(x): return struct.pack("<Q", len(x)) + x.encode()
        kv = s("general.alignment") + struct.pack("<II", 4, 32)
        kv += s("test.nextn_predict_layers") + struct.pack("<II", 4, nextn)
        tens, off = b"", 0
        for l in range(n_layers + nextn):
            for k in ("gate", "up", "down"):
                tens += s(f"blk.{l}.ffn_{k}_exps.weight") + struct.pack("<I3QIQ", 3, 4, 2, n_expert, 0, off)
                off += 4 * 2 * n_expert * 4
        head = b"GGUF" + struct.pack("<IQQ", 3, 3 * (n_layers + nextn), 2) + kv + tens
        head += b"\0" * ((-len(head)) % 32)
        path.write_bytes(head + bytes(range(256)) * (off // 256 + 1))

    def test_shape(self):
        sys.path.insert(0, str(ROOT / "engines" / "qfn" / "metal" / "tools"))
        import stream_experts as X
        import metal_repack as R
        with tempfile.TemporaryDirectory() as t:
            for nl, ne, nextn in ((40, 256, 1), (48, 512, 0)):
                p = Path(t) / f"m{nl}.gguf"
                self.gguf(p, nl, ne, nextn)
                rd = R.Reader(p)
                self.assertEqual(X.shape(rd), (nl, ne))
                rd.f.close()
                rd, lay, offs, at, data0 = X.plan(p)
                rd.f.close()
                self.assertEqual(len(lay), nl)
                self.assertEqual(lay[0][3], 4 * 2 * 4)        # (one expert's gate slice: 4 x 2 F32)


class PeerTier(unittest.TestCase):
    """plan setup-peer-device-mismatch (1.3.11): two MISMATCHED NVIDIA cards run the engine's --peer-device instead
    of the layer split - the larger card every layer and the experts that fit on it, the smaller an expert-cache
    tier (generate.cpp refuses --peer-device beside --layer-split, and needs --expert-profile and the expert cache
    beside it).  Measured on Paul's box (Tesla P40 24 GB + GTX 1080 8 GB, this model, UD-Q4_K_XL): 6K/24K/45K
    prompt reads 768/752/719 -> 1071/1084/1019 tok/s (+39..44 %), ref/paul-layer-split-run.log vs
    ref/paul-peer-device-run.log.  Where the rule does not fire - a dense model, equal or near-equal cards, three
    or more, AMD/Metal, no expert profile, a larger card that cannot hold its load, the config's "no_peer" - the
    config stays the layer split's, byte for byte."""

    P40_1080 = [{"index": 0, "name": "GeForce GTX 1080", "vram_gb": 8.0, "arch": "61"},
                {"index": 1, "name": "Tesla P40", "vram_gb": 24.0, "arch": "61"}]   # (Paul's box, small card first:
                                                                                    #  the config orders them itself)
    P40S = [{"index": 0, "name": "Tesla P40", "vram_gb": 24.0, "arch": "61"},
            {"index": 1, "name": "Tesla P40", "vram_gb": 24.0, "arch": "61"}]

    def write(self, gpus, backend="cuda", old=None, index=True, **kw):
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            t = Path(t)
            d = t / "models" / F.model("35b-a3b")["name"]
            gguf = d / F.file_name("35b-a3b", "ud-q4_k_xl")
            pack = d / "pack"
            (pack / "tokenizer").mkdir(parents=True)
            gguf.write_bytes(b"")
            if index:      # (the pack's index: the model's own 40 x 256 shape - the peer tier's --expert-profile)
                rows = ["# strata pack index v3 -- generated by tools/iq_pack.py (native experts) from x.gguf",
                        "# align 64 pool 0 tensors 40"]
                rows += [f"blk.{l}.ffn_gate_inp.weight 0 4 0 12 0 12 4096 256 0 0 1 " + "0 " * 7
                         for l in range(40)]
                (pack / "index.txt").write_text("\n".join(rows) + "\n")
            pc = {"backend": backend, "gpus": gpus}
            with mock.patch.object(maya, "ROOT", t), \
                    mock.patch.object(maya, "QWEN4_PROFILE", t / "none.bin"), \
                    mock.patch.object(maya, "write_run_script", lambda p, port: p):
                out = maya.write_config_qwen4(args(**kw), pc, {}, "35b-a3b", "ud-q4_k_xl", [gguf], pack, 65536,
                                              t / "models", d, old or {})
            return json.loads(out.read_text(encoding="utf-8"))

    def test_the_measured_pair_runs_the_peer_tier(self):
        cfg = self.write(self.P40_1080)
        a, env = cfg["args"], cfg["env"]
        self.assertEqual(cfg["gpu"], [1, 0])                    # (the larger card first: the engine stages it as
                                                                 #  the primary, the peer 1 - as the hand configs)
        self.assertEqual(cfg["gpu_order"], "as_given")
        self.assertNotIn("layer_split", cfg)                    # (generate.cpp refuses --peer-device beside it)
        self.assertEqual(a[a.index("--peer-device") + 1], "1")
        self.assertIn("--expert-profile", a)                    # (generate.cpp: --peer-device needs it ...)
        self.assertIn("--expert-cache", a)                      # (... and the expert cache)
        self.assertNotIn("--trim-stage-weights", a)             # (the split's own args and env are out: a peer
        self.assertNotIn("--prefill-pipe", a)                   #  layout is the whole model on one card + the peer)
        for k in maya.QF.SPLIT_ENV:
            self.assertNotIn(k, env, k)
        self.assertEqual(env["SAGUARO_Q8_SM60"], "1")           # (still the Pascal tuning: both cards are 6.1)
        self.assertEqual(env["SAGUARO_NO_LARGEPAGES"], "1")

    def test_two_p40s_keep_the_layer_split(self):
        """The equal-card path, byte for byte as before (plan step 2): the issue #4 box keeps its split."""
        cfg = self.write(self.P40S)
        a, env = cfg["args"], cfg["env"]
        self.assertEqual(cfg["layer_split"], "22")
        self.assertNotIn("--peer-device", a)
        self.assertNotIn("gpu_order", cfg)
        self.assertIn("--trim-stage-weights", a)
        for k in maya.QF.SPLIT_ENV:
            self.assertEqual(env.get(k), maya.QF.SPLIT_ENV[k], k)

    def test_a_t4_beside_a_p40_is_not_mismatched(self):
        """15/24 = 62.5 % - at or above the 60 % threshold the cards are not mismatched: the split stays."""
        cfg = self.write([{"index": 0, "name": "Tesla T4", "vram_gb": 15.0, "arch": "75"},
                          {"index": 1, "name": "Tesla P40", "vram_gb": 24.0, "arch": "61"}])
        self.assertTrue(cfg.get("layer_split"))
        self.assertNotIn("--peer-device", cfg["args"])
        self.assertNotIn("gpu_order", cfg)

    def test_three_cards_keep_the_split(self):
        """The peer tier takes one peer: three or more cards keep the layer split (plan rule 3)."""
        cfg = self.write([{"index": 0, "name": "Tesla P40", "vram_gb": 24.0, "arch": "61"},
                          {"index": 1, "name": "GeForce RTX 3060", "vram_gb": 12.0, "arch": "86"},
                          {"index": 2, "name": "GeForce GTX 1080", "vram_gb": 8.0, "arch": "61"}])
        self.assertTrue(cfg.get("layer_split"))
        self.assertNotIn("--peer-device", cfg["args"])
        self.assertNotIn("gpu_order", cfg)

    def test_a_large_card_too_small_for_its_load_keeps_the_split(self):
        """The larger card must hold everything that is not an expert plus a real expert share (the family's own
        fit prices it: 3.7 GB here).  4.5 GB leaves 0.8 - under the 1.0 floor: the split stays.  (The box itself
        is under the split's own minimum - the writer has no fit check; the rule is what is tested.)"""
        cfg = self.write([{"index": 0, "name": "GeForce GTX 1050 Ti", "vram_gb": 2.0, "arch": "61"},
                          {"index": 1, "name": "GeForce GTX 1650", "vram_gb": 4.5, "arch": "75"}])
        self.assertTrue(cfg.get("layer_split"))
        self.assertNotIn("--peer-device", cfg["args"])
        self.assertNotIn("gpu_order", cfg)

    def test_an_amd_pair_keeps_the_split(self):
        """The engine's HIP peer decode is validated on gfx1151 alone and the setup refuses more than one AMD GPU
        - the writer's gate keeps a HIP pair on the split regardless (plan step 3: "check, and say")."""
        cfg = self.write([{"index": 0, "name": "RX 6600", "vram_gb": 8.0, "arch": "gfx1032"},
                          {"index": 1, "name": "RX 7900 XT", "vram_gb": 24.0, "arch": "gfx1100"}], backend="hip")
        self.assertEqual(cfg.get("backend"), "hip")
        self.assertTrue(cfg.get("layer_split"))
        self.assertNotIn("--peer-device", cfg["args"])
        self.assertNotIn("gpu_order", cfg)

    def test_no_peer_forces_the_split_back(self):
        """The config key that lets a user force the layer split back (SETTINGS.md names it): kept across a
        setup again, and the peer tier stays out while it stands."""
        old = {"installer": {"family": "qfn", "qwen4_model": "35b-a3b", "qwen4_quant": "ud-q4_k_xl"},
               "no_peer": True}
        cfg = self.write(self.P40_1080, old=old)
        self.assertTrue(cfg.get("layer_split"))
        self.assertNotIn("--peer-device", cfg["args"])
        self.assertNotIn("gpu_order", cfg)
        self.assertTrue(cfg["no_peer"])                         # (kept for the setup again)

    def test_no_profile_keeps_the_split(self):
        """generate.cpp needs --expert-profile beside --peer-device: with no pack index and no profile of the
        model's shape there is none to write, and the split stays."""
        cfg = self.write(self.P40_1080, index=False)
        self.assertTrue(cfg.get("layer_split"))
        self.assertNotIn("--peer-device", cfg["args"])
        self.assertNotIn("--expert-profile", cfg["args"])


if __name__ == "__main__":
    unittest.main()
