"""tools/test_drafter_pack_gguf.py - the dflash GGUF drafter converter (tools/ds4/drafter_pack_gguf.py): a synthetic
dflash GGUF converted, the dspark.json / dspark.bin it writes checked (names, dtypes, the experts an entry each, the
markov head BF16, the geometry), and the pack's own drafter reader (pack_gguf.drafter_experts / dspark_fill) taking the
result.  No GPU, no network, no real 300 GB model - the dflash file itself was outside the worktree, so the synthetic
one stands in for it: the real file's six top-level tensors are covered by name and shape (REAL_TOP below, from the
manager's --list in ref/dflash-list.txt), the markov_w1 / markov_w2 pair's embed / head order the one thing a
synthetic file cannot settle (dspark_ref.py --head on the real file is).

    python -m unittest tools.test_drafter_pack_gguf -v
"""
from __future__ import annotations

import json
import pathlib
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent / "ds4")]
import drafter_pack_gguf as conv   # noqa: E402
import pack_gguf as pg             # noqa: E402

ALIGN = 32
GGML = {"F32": 0, "BF16": 30, "MXFP4": 39, "Q8_0": 8}
PER_BPB = {0: (1, 4), 30: (1, 2), 39: (32, 17), 8: (32, 34)}


def _s(b: bytes) -> bytes:
    return struct.pack("<Q", len(b)) + b


def _tensor_bytes(name, dims, ggml_type):
    per, bpb = PER_BPB[ggml_type]
    nel = 1
    for d in dims:
        nel *= d
    return nel // per * bpb


def write_dflash(path: pathlib.Path, tensors, extra_kv=(), arch="dflash") -> pathlib.Path:
    """A minimal GGUF v3: tensors is [(name, ggml_type, dims, data)] (dims ggml-order, ne0 first); extra_kv is
    [(name, gguf_type, value)] more metadata (gguf_type 4 a uint32, 9 an array of uint32s).  The converter copies
    bytes, so the data is filler of the right length - what matters is the type, the dims and the name.  arch: the
    general.architecture value (a synthetic trunk file's is the model's - "deepseek41" for 1214's)."""
    body = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1 + len(extra_kv)))
    body += _s(b"general.architecture") + struct.pack("<I", 8) + _s(arch.encode())
    for name, typ, value in extra_kv:
        body += _s(name.encode()) + struct.pack("<I", typ)
        if typ == 4:
            body += struct.pack("<I", value)
        else:                                              # (an array: the element type, the count, the values)
            body += struct.pack("<IQ", 4, len(value))
            body += struct.pack("<%dI" % len(value), *value)
    dir_start = len(body)
    sizes = []
    for name, typ, dims, _ in tensors:
        sizes.append(_tensor_bytes(name, dims, typ))
        body += _s(name.encode()) + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims)
        body += struct.pack("<IQ", typ, 0)
    body += b"\0" * ((-len(body)) % ALIGN)
    blobs = bytearray()
    for (_, _, _, data), n in zip(tensors, sizes):
        blobs += data
        blobs += b"\0" * ((-len(blobs)) % ALIGN)
    pos, off = dir_start, 0                                   # patch each tensor's offset (relative to the data)
    for (name, _, dims, _), n in zip(tensors, sizes):
        nl = struct.unpack("<Q", bytes(body[pos:pos + 8]))[0]
        pos += 8 + nl
        nd = struct.unpack("<I", bytes(body[pos:pos + 4]))[0]
        pos += 4 + 8 * nd
        struct.pack_into("<Q", body, pos + 4, off)
        off = (off + n + ALIGN - 1) // ALIGN * ALIGN
        pos += 12
    body += blobs
    path.write_bytes(bytes(body))
    return path


def synthetic_dflash(tensors=None):
    """Two blocks; each an attn_q_a (F32, the engine's block counter), a grouped attn_output_a (F32, 2-D here), a
    stacked ffn_gate_exps (MXFP4, 2 experts) and a markov_head.embed (BF16) - the shapes a 1214 dflash file's blocks
    have, small."""
    if tensors is not None:
        return tensors
    out = []
    for b in (0, 1):
        out.append(("blk.%d.attn_q_a.weight" % b, GGML["F32"], [4, 8], bytes(range(128))))
        out.append(("blk.%d.attn_output_a.weight" % b, GGML["F32"], [8, 8], bytes(256)))
        out.append(("blk.%d.ffn_gate_exps.weight" % b, GGML["MXFP4"], [32, 32, 2], bytes(1088)))
        out.append(("blk.%d.markov_head.embed.weight" % b, GGML["BF16"], [8, 16], bytes(256)))
    return out


# the real file's six top-level tensors (not under blk.), by name and ggml dims, from the manager's --list
# (ref/dflash-list.txt): the seed (fc over the three target layers' taps + its norm) and the last block's final norm,
# confidence projection and the markov head's two factors.  Shapes as the real file's: fc [15360, 5120] = the three
# target layers x 5120, conf_proj [5376, 1] = 5120 + markov rank 256, markov_w1 / w2 [256, 129280] = rank x vocab.
REAL_TOP = [("fc.weight", GGML["Q8_0"], [15360, 5120]),
            ("enc.output_norm.weight", GGML["F32"], [5120]),
            ("conf_proj.weight", GGML["F32"], [5376, 1]),
            ("markov_w1.weight", GGML["BF16"], [256, 129280]),
            ("markov_w2.weight", GGML["BF16"], [256, 129280]),
            ("output_norm.weight", GGML["F32"], [5120])]


class DrafterPackGguf(unittest.TestCase):
    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp())
        # the synthetic GGUF (the heavy test's stands in for the real ~216 MB file) must not stay under
        # TMPDIR: remove the whole tree when the test is done (nits-g4-141 C11)
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)

    def convert(self, tensors=None, **kw):
        dflash = write_dflash(self.dir / "dflash.gguf", synthetic_dflash(tensors))
        out = self.dir / "dspark"
        conv.convert(dflash, out, **kw)
        return out, json.loads((out / "dspark.json").read_text())

    def test_names_map_and_experts_split(self):
        """The dflash blk.N.* map under mtp.N.* the way pack_gguf maps the trunk's (attn_q_a -> attn.wq_a), and each
        stacked ffn_gate_exps becomes an entry an expert."""
        out, info = self.convert()
        names = [t[0] for t in info["tensors"]]
        self.assertIn("mtp.0.attn.wq_a.weight", names)
        self.assertIn("mtp.1.attn.wq_a.weight", names)
        self.assertEqual(sorted(n for n in names if n.startswith("mtp.0.ffn.experts.")),
                         ["mtp.0.ffn.experts.0.w1.weight", "mtp.0.ffn.experts.1.w1.weight"])
        self.assertIn("mtp.0.markov_head.embed.weight", names)
        dt = {t[0]: t[1] for t in info["tensors"]}
        self.assertEqual(dt["mtp.0.attn.wq_a.weight"], "F32")
        self.assertEqual(dt["mtp.0.ffn.experts.0.w1.weight"], "MXFP4")
        self.assertEqual(dt["mtp.0.markov_head.embed.weight"], "BF16")
        # the two attn_q_a are the engine's block counter: mtp.0 and mtp.1, so two blocks
        blocks = 0
        while ("mtp.%d.attn.wq_a.weight" % blocks) in names:
            blocks += 1
        self.assertEqual(blocks, 2)

    def test_the_grouped_output_projection_maps_to_the_packs_split_name(self):
        """attn_output_a -> mtp.N.attn.wo_a.weight - the one name pack_gguf.py's drafter path splits into the engine's
        mtp.N.attn.wo_a.slice.<gi>.weight entries (its LAYER spelling attn.wo_a.slice is the trunk's post-split name;
        writing it unsplitted left the drafter unable to load).  A 3-D [groups][o_lora][in] is flattened to 2-D first,
        as pack_gguf.py's trunk path does."""
        out, info = self.convert()
        entries = {t[0]: t for t in info["tensors"]}
        self.assertIn("mtp.0.attn.wo_a.weight", entries)          # (the default synthetic block's is 2-D)
        self.assertEqual(entries["mtp.0.attn.wo_a.weight"][4], [8, 8])
        # a 3-D one: ggml dims [in, o_lora, groups] = [8, 4, 2] -> torch [2, 4, 8] -> flattened [8, 8]
        tensors = [("blk.0.attn_output_a.weight", GGML["F32"], [8, 4, 2], bytes(256))]
        _, info3 = self.convert(tensors)
        e = {t[0]: t for t in info3["tensors"]}["mtp.0.attn.wo_a.weight"]
        self.assertEqual(e[4], [8, 8])
        self.assertEqual(e[3], 256)

    def test_geometry_falls_back_to_v41_flash(self):
        """No trunk given and the dflash file carries no dspark.* keys: DeepSeek-V4.1-Flash's own geometry - 1214's
        trunk is that model's (5120 / 40 / 384), the same values pack_gguf.py's dspark_fill would take."""
        _, info = self.convert()
        self.assertEqual(info["config"], pg.DSPARK_V41_FLASH)

    # 1214's trunk GGUF carries the drafter's geometry (download_gguf.json's 1214 / "drafter": block_size 5,
    # expert_count 128, expert_used_count 3, markov_rank 256, target_layers 37,38,39) - the plan's drafting arm's
    # numbers; a synthetic trunk file standing in for it, the deepseek41.* spelling geometry()'s trunk path reads.
    TRUNK_1214 = [("deepseek41.dspark.block_size", 4, 5), ("deepseek41.dspark.noise_token_id", 4, 128799),
                  ("deepseek41.dspark.markov_rank", 4, 256), ("deepseek41.dspark.expert_count", 4, 128),
                  ("deepseek41.dspark.expert_used_count", 4, 3),
                  ("deepseek41.dspark.target_layers", 9, [37, 38, 39])]

    def write_trunk(self, extra_kv):
        trunk = self.dir / "trunk"
        trunk.mkdir(exist_ok=True)
        write_dflash(trunk / "trunk-00001-of-00006.gguf", [], extra_kv=extra_kv, arch="deepseek41")
        return trunk

    def test_geometry_takes_the_trunks_dspark_keys(self):
        """A dflash file carrying no dspark.* keys, converted with --trunk: the trunk's deepseek41.dspark.* keys are
        the geometry - 1214's own (the manifest's drafter note), not the V4.1-Flash fallback's copy of it."""
        trunk = self.write_trunk(self.TRUNK_1214)
        dflash = write_dflash(self.dir / "plain.gguf", synthetic_dflash())
        out = self.dir / "dspark-trunk"
        conv.convert(dflash, out, trunk)
        info = json.loads((out / "dspark.json").read_text())
        self.assertEqual(info["config"], {"dspark_block_size": 5, "dspark_noise_token_id": 128799,
                                          "dspark_markov_rank": 256, "dspark_n_routed_experts": 128,
                                          "dspark_num_experts_per_tok": 3, "dspark_target_layer_ids": [37, 38, 39]})

    def test_geometry_prefers_the_files_own_keys_over_the_trunks(self):
        """A dflash file carrying its own dspark.* keys: they win over a --trunk's - the file is the drafter's own
        record, the trunk only its model's."""
        trunk = self.write_trunk(self.TRUNK_1214)
        extra = [("dflash.dspark.block_size", 4, 7), ("dflash.dspark.noise_token_id", 4, 1000),
                 ("dflash.dspark.markov_rank", 4, 64), ("dflash.dspark.expert_count", 4, 32),
                 ("dflash.dspark.expert_used_count", 4, 2), ("dflash.dspark.target_layers", 9, [1, 2, 3])]
        dflash = write_dflash(self.dir / "own2.gguf", synthetic_dflash(), extra_kv=extra)
        out = self.dir / "dspark-own2"
        conv.convert(dflash, out, trunk)
        info = json.loads((out / "dspark.json").read_text())
        self.assertEqual(info["config"], {"dspark_block_size": 7, "dspark_noise_token_id": 1000,
                                          "dspark_markov_rank": 64, "dspark_n_routed_experts": 32,
                                          "dspark_num_experts_per_tok": 2, "dspark_target_layer_ids": [1, 2, 3]})

    def test_geometry_a_trunk_leaving_a_key_out_falls_back(self):
        """A trunk whose dspark.* keys are incomplete (all six must be there): the V4.1-Flash fallback's values, as
        without a trunk - 1214's numbers either way (its trunk IS that model's)."""
        trunk = self.write_trunk([("deepseek41.dspark.block_size", 4, 5)])   # (only the block size)
        dflash = write_dflash(self.dir / "plain2.gguf", synthetic_dflash())
        out = self.dir / "dspark-trunk2"
        conv.convert(dflash, out, trunk)
        info = json.loads((out / "dspark.json").read_text())
        self.assertEqual(info["config"], pg.DSPARK_V41_FLASH)

    def test_geometry_a_trunk_folder_with_no_gguf_is_refused_with_words(self):
        """An empty --trunk folder: the worded refusal, not a bare IndexError (NIT-3 - the step-1 fix turned the old
        TypeError into that, still unworded)."""
        trunk = self.dir / "empty-trunk"
        trunk.mkdir()
        dflash = write_dflash(self.dir / "plain3.gguf", synthetic_dflash())
        with self.assertRaises(SystemExit) as cm:
            conv.convert(dflash, self.dir / "dspark-trunk3", trunk)
        self.assertIn("holds no .gguf", str(cm.exception))

    def test_bin_is_drafter_packs_layout(self):
        """dspark.bin: the plain tensors sorted, then each role's experts back to back, 256-byte alignment between
        groups; every entry's offset and bytes within the file."""
        out, info = self.convert()
        size = (out / "dspark.bin").stat().st_size
        entries = {t[0]: t for t in info["tensors"]}
        # the two w1 experts of block 0 are contiguous (no padding between them), each 544 bytes
        e0, e1 = entries["mtp.0.ffn.experts.0.w1.weight"], entries["mtp.0.ffn.experts.1.w1.weight"]
        self.assertEqual(e1[2], e0[2] + e0[3], "a role's experts sit back to back")
        self.assertEqual(e0[3], 544)
        for t in info["tensors"]:
            self.assertGreaterEqual(t[2], 0)
            self.assertLessEqual(t[2] + t[3], size)
        self.assertGreaterEqual(size, sum(t[3] for t in info["tensors"]))

    def test_the_packs_drafter_reader_accepts_it(self):
        """pack_gguf's own drafter path reads the result: drafter_experts counts the first block's experts, and
        dspark_fill takes the geometry from the .json when a trunk leaves the keys out (ISTA's GSQ-RCO)."""
        _, info = self.convert()
        self.assertEqual(pg.drafter_experts(info), 2)
        geo = {k: 0 for k in pg.DSPARK_KEYS}
        fill, src = pg.dspark_fill(geo, info, 130000)
        self.assertIsNotNone(fill, "the pack would leave the drafter out of the pack")
        self.assertEqual(fill["dspark_block_size"], 5)

    def test_the_files_own_dspark_keys_map_to_the_packs_names(self):
        """A dflash file carrying its own dspark.* metadata: the keys map to the pack's dspark_* names - the ones
        DSPARK_KEYS / dspark_fill read (dflash.dspark.block_size is dspark_block_size, not dspark.block_size) - in
        the file's own geometry, not the V4.1-Flash fallback's."""
        extra = [("dflash.dspark.block_size", 4, 7), ("dflash.dspark.noise_token_id", 4, 1000),
                 ("dflash.dspark.markov_rank", 4, 64), ("dflash.dspark.expert_count", 4, 32),
                 ("dflash.dspark.expert_used_count", 4, 2), ("dflash.dspark.target_layers", 9, [1, 2, 3])]
        tensors = [("blk.0.attn_q_a.weight", GGML["F32"], [4, 8], bytes(range(128)))]
        dflash = write_dflash(self.dir / "own.gguf", tensors, extra_kv=extra)
        out = self.dir / "dspark-own"
        conv.convert(dflash, out)
        info = json.loads((out / "dspark.json").read_text())
        self.assertEqual(info["config"], {"dspark_block_size": 7, "dspark_noise_token_id": 1000,
                                          "dspark_markov_rank": 64, "dspark_n_routed_experts": 32,
                                          "dspark_num_experts_per_tok": 2, "dspark_target_layer_ids": [1, 2, 3]})

    def test_an_unmapped_tensor_is_refused(self):
        """A name map_name() / map_top() does not know is refused and listed, never guessed - a spelling this does not
        cover must stop the conversion, not land in the pack under a wrong name."""
        bad = [("blk.0.some_unknown_thing.weight", GGML["F32"], [4, 4], bytes(64)),
               ("some_top_unknown.weight", GGML["F32"], [4, 4], bytes(64))]
        dflash = write_dflash(self.dir / "bad.gguf", bad)
        with self.assertRaises(SystemExit) as cm:
            conv.convert(dflash, self.dir / "out")
        self.assertIn("some_unknown_thing", str(cm.exception))
        self.assertIn("some_top_unknown", str(cm.exception))
        self.assertIn("map_name() / map_top()", str(cm.exception))   # the advice names both maps (NITS-141 ds4-1214-dflash-map N1)

    def test_a_q8_0_markov_head_is_dequantised_to_bf16(self):
        """The engine's TP-head check wants the markov embed BF16; a Q8_0 one is dequantised here (the Q8_0 file's is
        already BF16, a BF16 variant's is bit-exact - but a Q8_0 head must not reach the engine as Q8_0)."""
        # a Q8_0 markov head [8, 16]: nel 128 -> 4 blocks of 34 bytes; a scale of 1.0 (fp16 0x3C00) and codes 0..
        head = bytearray()
        for _ in range(4):
            head += struct.pack("<e", 1.0) + bytes(32)
        tensors = [("blk.0.attn_q_a.weight", GGML["F32"], [4, 8], bytes(range(128))),
                   ("blk.0.markov_head.embed.weight", GGML["Q8_0"], [32, 4], bytes(head))]
        out, info = self.convert(tensors)
        dt = {t[0]: t[1] for t in info["tensors"]}
        self.assertEqual(dt["mtp.0.markov_head.embed.weight"], "BF16")
        markov = [t for t in info["tensors"] if t[0] == "mtp.0.markov_head.embed.weight"][0]
        self.assertEqual(markov[3], 128 * 2, "vocab x rank x 2 bytes of BF16")

    def test_the_real_file_six_top_level_tensors_map(self):
        """The real file's six top-level tensors (REAL_TOP, from the manager's --list in ref/dflash-list.txt) map to
        the names the engine's DSpark loader reads beside the blocks (ds4_model.cu:8456, :8493, :8495-8503,
        :8508-8509): fc / enc.output_norm the seed under mtp.0., output_norm / conf_proj / markov_w1 / markov_w2
        under mtp.<last>. - here last is 2, the file's three blocks.  A file with no blk.N. tensor leaves the top-level
        ones unmapped (last = -1) and so is refused."""
        tensors = [("blk.%d.attn_q_a.weight" % b, GGML["F32"], [4, 8], bytes(range(128))) for b in range(3)]
        for name, typ, dims in REAL_TOP:
            tensors.append((name, typ, dims, bytes(_tensor_bytes(name, dims, typ))))
        _, info = self.convert(tensors)
        dt = {t[0]: t[1] for t in info["tensors"]}
        self.assertEqual(dt["mtp.0.main_proj.weight"], "Q8_0")
        self.assertEqual(dt["mtp.0.main_norm.weight"], "F32")
        self.assertEqual(dt["mtp.2.norm.weight"], "F32")
        self.assertEqual(dt["mtp.2.confidence_head.proj.weight"], "F32")
        self.assertEqual(dt["mtp.2.markov_head.embed.weight"], "BF16")
        self.assertEqual(dt["mtp.2.markov_head.head.weight"], "BF16")
        # torch order (ggml's ne0 innermost, reversed): fc [5120, 15360] = dim x the three target layers' taps,
        # conf_proj [1, 5376] = 1 x (dim + markov rank), the markov factors [129280, 256] = vocab x rank
        sh = {t[0]: t[4] for t in info["tensors"]}
        self.assertEqual(sh["mtp.0.main_proj.weight"], [5120, 15360])
        self.assertEqual(sh["mtp.2.confidence_head.proj.weight"], [1, 5376])
        self.assertEqual(sh["mtp.2.markov_head.embed.weight"], [129280, 256])
        self.assertEqual(sh["mtp.2.markov_head.head.weight"], [129280, 256])

    def test_the_last_block_index_is_the_file_s_own(self):
        """<last> is the file's own highest blk.N. (map_top takes it from convert / listing, not a fixed 3): a
        two-block file's final norm, confidence projection and markov factors land under mtp.1.; the seed is always
        block 0's; with no block in the file (last = -1) nothing top-level maps."""
        self.assertEqual(conv.map_top("output_norm.weight", 1)[0], "mtp.1.norm.weight")
        self.assertEqual(conv.map_top("conf_proj.weight", 1)[0], "mtp.1.confidence_head.proj.weight")
        self.assertEqual(conv.map_top("markov_w1.weight", 1)[0], "mtp.1.markov_head.embed.weight")
        self.assertEqual(conv.map_top("markov_w2.weight", 1)[0], "mtp.1.markov_head.head.weight")
        self.assertEqual(conv.map_top("fc.weight", 1)[0], "mtp.0.main_proj.weight")
        self.assertEqual(conv.map_top("enc.output_norm.weight", 1)[0], "mtp.0.main_norm.weight")
        self.assertIsNone(conv.map_top("fc.weight", -1))
        self.assertIsNone(conv.map_top("something_else.weight", 2))


if __name__ == "__main__":
    unittest.main()