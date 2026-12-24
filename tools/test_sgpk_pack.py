"""SGPK round trip: a small fixture GGUF through tools/strata/sgpk_pack.py's writer and back through the current
reader - tools/strata/strata_pack.py's Pack (p8-artifact-source's artifact::Source is not in this tree yet) - with
every tensor byte-compared against the source; and the .strata path the reader already had, unchanged, because S-21
says existing packs load as they are and no format check may fail on them (PLAN-migration P8 item 4).

A pack written today loads unchanged: the fixture pack below is written and read in one breath, trunk tensors and
expert parts alike bit for bit, the S5 checksum catching a flipped byte, the S6 identity stable across rebuilds and
sensitive to the model.  The reader's zstd-program fallback is bypassed on purpose in one test: SGPK manifests are
raw-block frames and must read without the zstd program, exactly like the writer needs no decoder to write them.

    python -m unittest tools.test_sgpk_pack

CPU only: no GPU, no engine, no network, no zstd program (the raw-frame path is what is exercised); the fixture and
the packs live under scratch/ (the repo's temp folder, gitignored - test_layering.py's pattern), so a run writes
nothing outside the checkout.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / "scratch"


def make_tmp(prefix: str) -> Path:
    """A temp dir under scratch/ (the repo's temp folder, gitignored; the system temp dir when scratch/ cannot be
    made - test_layering.py's pattern)."""
    try:
        SCRATCH.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=prefix, dir=SCRATCH))
    except OSError:
        return Path(tempfile.mkdtemp(prefix=prefix))


def _load(name: str, rel: str):
    """Load a tools module by path under a name of its own: the v1.x reader shares the file name with the old
    tools/strata_pack.py builder, and in one suite run both would answer to `import strata_pack`."""
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


G = _load("sgpk_test_gguf_reader", "tools/gguf_reader.py")
SG = _load("sgpk_test_writer", "tools/strata/sgpk_pack.py")
SP = _load("sgpk_test_reader", "tools/strata/strata_pack.py")

# the fixture: four trunk tensors over three formats an existing decoder reads directly (F32, F16, BF16) and one it
# does not (Q8_0 -> GGUF_RAW), plus one layer of two experts (gate/up/down, F32, first dim = the expert count)
KV = {"general.architecture": "sgpkfix", "general.name": "SGPK Fixture"}
TENSORS = [
    ("token_embd.weight", 0, [4, 6]),             # F32
    ("blk.0.attn_q.weight", 1, [4, 4]),           # F16
    ("blk.0.attn_norm.weight", 30, [4]),          # BF16
    ("output.weight", 8, [32, 16]),               # Q8_0: 512 elements = 16 blocks of 34 B
    ("blk.0.ffn_gate_exps.weight", 0, [2, 3, 4]),  # [E=2][F=3][C=4]
    ("blk.0.ffn_up_exps.weight", 0, [2, 3, 4]),
    ("blk.0.ffn_down_exps.weight", 0, [2, 4, 3]),
]


def write_gguf(path: Path, tensors=TENSORS, kv=KV) -> Path:
    """A GGUF v3 file: kv {key: string}, tensors [(name, ggml type id, dims)], each tensor's data a byte pattern of
    its index (so a swapped slice cannot pass), 32-byte aligned - test_hy4_pack_gguf's helper, sized for packs."""
    def s(x: str) -> bytes:
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, v in kv.items():
        head += s(k) + struct.pack("<I", 8) + s(v)
    off, infos, datas = 0, b"", []
    for i, (name, typ, dims) in enumerate(tensors):
        block_elems, block_bytes = G.BLOCK_GEOMETRY[G.GGML_TYPES[typ]]
        n = 1
        for d in dims:
            n *= d
        nb = n // block_elems * block_bytes
        infos += s(name) + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims) \
            + struct.pack("<IQ", typ, off)
        datas.append(bytes([(i * 37 + j * 11) % 251 for j in range(nb)]))
        off += (nb + 31) // 32 * 32
    head += infos
    head += b"\0" * ((32 - len(head) % 32) % 32)
    with path.open("wb") as f:
        f.write(head)
        for d in datas:
            f.write(d + b"\0" * ((32 - len(d) % 32) % 32))
    return path


def source_slices(gguf: Path):
    """({name: raw bytes}, {name: TensorInfo}, data_start) of the fixture as the GGUF holds it."""
    g = G.GGUFFile(gguf)
    data = gguf.read_bytes()
    raw = {t.name: data[g.data_start + t.offset: g.data_start + t.offset + t.expected_bytes()] for t in g.tensors}
    return raw, {t.name: t for t in g.tensors}, g.data_start


def close_pack(r):
    """The reader keeps its file and mapping open until closed, as it always has; the tests close what they own."""
    r.mm.close()
    r.fh.close()


def write_strata_pack(path: Path, manifest: dict) -> Path:
    """A minimal .strata v1 pack - the container existing packs already use - for the S-21 checks: same header,
    six sections, an S0 manifest (a raw-block zstd frame, which the reader decodes without the zstd program)."""
    frame = SG.zstd_raw_frame(json.dumps(manifest).encode())
    hdr = bytearray(SP.PAGE)
    hdr[:8] = SP.MAGIC
    struct.pack_into("<H", hdr, 14, SP.NSEC)
    struct.pack_into(SP.SEC_FMT, hdr, 0x10, SP.PAGE, len(frame), b"", 0, 0, 0)
    with path.open("wb") as f:
        f.write(bytes(hdr))
        f.write(frame)
        f.write(b"\0" * ((-len(frame)) % SP.PAGE))
    return path


class SgpkRoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = make_tmp("sgpk-pack-")
        cls.gguf = write_gguf(cls.d / "fix.gguf")
        cls.pack = cls.d / "fix.sgpk"
        cls.rc = SG.build(cls.gguf, cls.pack)
        cls.raw, cls.by_name, cls.data_start = source_slices(cls.gguf)
        cls.reader = SP.Pack(str(cls.pack))

    @classmethod
    def tearDownClass(cls):
        close_pack(cls.reader)
        shutil.rmtree(cls.d, ignore_errors=True)

    def test_build_succeeded(self):
        self.assertEqual(self.rc, 0)
        self.assertTrue(self.pack.exists())

    def test_trunk_tensors_byte_identical(self):
        """The plan's round trip, trunk side: every tensor reads back from the written pack what the GGUF held."""
        r = self.reader
        self.assertTrue(r.sgpk)
        self.assertEqual(len(r.trunk), 4)
        for name, t in r.trunk.items():
            got = bytes(r.tensor_bytes(t))
            self.assertEqual(got, self.raw[name], name)
            ent = t
            src = self.by_name[name]
            self.assertEqual(ent["gguf_type"], src.type_id, name)
            self.assertEqual(list(ent["shape"]), list(src.shape), name)
            self.assertEqual(ent["elements"], src.elements, name)
            self.assertEqual(ent["source_offset"], src.offset, name)
            self.assertEqual(ent["bytes"], len(self.raw[name]), name)
            want_fmt = src.type_name if src.type_name in ("F32", "F16", "BF16") else "GGUF_RAW"
            self.assertEqual(ent["format"], want_fmt, name)

    def test_expert_parts_byte_identical(self):
        """The plan's round trip, expert side: every body's gate/up/down reads back what the GGUF's expert slab held,
        on its 4 KiB boundary, with zero padding between the parts."""
        r = self.reader
        self.assertEqual(len(r.experts), 2)
        self.assertEqual(r.manifest["num_experts_per_layer"], 2)
        for e_rank in range(2):
            ent, body = r.expert(0, e_rank)
            self.assertEqual((ent[1], ent[2]), (SP.GGUF_RAW, SP.GGUF_RAW))   # gu/dn codes: raw GGUF tensors
            slab = len(self.raw["blk.0.ffn_gate_exps.weight"]) // 2
            up_off, dn_off = ent[8], ent[7]
            self.assertEqual(len(body), dn_off + slab)
            self.assertEqual(up_off % SG.ALIGN, 0)
            self.assertEqual(dn_off % SG.ALIGN, 0)
            for role, part in (("gate", body[0: slab]),
                               ("up", body[up_off: up_off + slab]),
                               ("down", body[dn_off: dn_off + slab])):
                name = "blk.0.ffn_%s_exps.weight" % role
                self.assertEqual(bytes(part), self.raw[name][e_rank * slab: (e_rank + 1) * slab],
                                 "layer 0 expert %d %s" % (e_rank, role))
            self.assertEqual(bytes(body[slab: up_off]), b"\0" * (up_off - slab))
            self.assertEqual(bytes(body[up_off + slab: dn_off]), b"\0" * (dn_off - up_off - slab))

    def test_alignment(self):
        """ARCH section 11: expert bodies on a 4 KiB boundary for O_DIRECT - in the section and in the file; the
        trunk planes on the 64 B boundary strata v1.x uses; every non-empty section page-aligned."""
        r = self.reader
        for i, s in enumerate(r.sections):
            if s[1]:
                self.assertEqual(s[0] % SP.PAGE, 0, "section %d" % i)
        self.assertEqual(r.sections[4][0] % SP.PAGE, 0)          # S4 itself, so a body is O_DIRECT-ready in the file
        for ent in r.manifest["trunk_tensors"]:
            self.assertEqual(ent["offset"] % SG.ALIGN, 0, ent["name"])
        for ent in r.experts:
            self.assertEqual(ent[5] % SG.EXPERT_ALIGN, 0)
            self.assertEqual((r.sections[4][0] + ent[5]) % SG.EXPERT_ALIGN, 0)

    def test_checksum_catches_a_flipped_byte(self):
        r = self.reader
        s1 = r.sections[1][0] + 5
        bad = self.d / "bad.sgpk"
        bad.write_bytes(self.pack.read_bytes())
        with bad.open("r+b") as f:
            f.seek(s1)
            b = f.read(1)
            f.seek(s1)
            f.write(bytes([b[0] ^ 0xFF]))
        with self.assertRaises(ValueError) as cm:
            SP.Pack(str(bad))
        self.assertIn("self-check", str(cm.exception))
        with self.assertRaises(ValueError):
            SG.parse(str(bad))
        self.assertEqual(SG.verify(self.gguf, bad), 1)           # verify fails the pack, it does not crash on it

    def test_identity_stable_and_model_sensitive(self):
        r = self.reader
        ident = r.identity
        self.assertIsNotNone(ident)
        self.assertEqual(ident["identity"], r.manifest["identity"])
        self.assertEqual(len(ident["identity"]), 64)
        self.assertRegex(ident["identity"], "^[0-9a-f]{64}$")
        self.assertEqual(ident["architecture"], "sgpkfix")
        again = self.d / "fix2.sgpk"
        SG.build(self.gguf, again)
        r2 = SP.Pack(str(again))
        self.assertEqual(r2.identity["identity"], ident["identity"])   # same model, same identity
        close_pack(r2)
        other = write_gguf(self.d / "other.gguf", tensors=TENSORS + [("blk.0.attn_k.weight", 0, [4, 4])])
        other_pack = self.d / "other.sgpk"
        SG.build(other, other_pack)
        r3 = SP.Pack(str(other_pack))
        self.assertNotEqual(r3.identity["identity"], ident["identity"])
        close_pack(r3)

    def test_verify_and_info_pass(self):
        self.assertEqual(SG.verify(self.gguf, self.pack), 0)
        self.assertEqual(SG.verify(self.gguf, self.pack, limit=2), 0)
        self.assertEqual(SG.info(self.pack), 0)

    def test_verify_handles_noncontiguous_expert_layers(self):
        """The manifest records the source's real expert-layer ids, which need not be contiguous (blk.0, blk.2,
        ...): verify maps the directory's bodies through the manifest's layers list, so a pack this tool just
        built does not fail itself (int-p8a review N3 - the old idx // per mapping looked for blk.1 and failed)."""
        tensors = [("token_embd.weight", 0, [4, 6])]
        for layer in (0, 2):
            for role, dims in (("gate", [2, 3, 4]), ("up", [2, 3, 4]), ("down", [2, 4, 3])):
                tensors.append(("blk.%d.ffn_%s_exps.weight" % (layer, role), 0, dims))
        gguf = write_gguf(self.d / "sparse.gguf", tensors=tensors)
        pack = self.d / "sparse.sgpk"
        self.assertEqual(SG.build(gguf, pack), 0)
        self.assertEqual(SG.verify(gguf, pack), 0)

    def test_reader_needs_no_zstd_program(self):
        """SGPK manifests are raw-block frames: the reader must parse them with the zstd program unavailable, just
        as the writer needed no decoder to write them.  (A .strata pack's compressed manifest still falls through
        to the program - the fallback stays, only the SGPK path stops depending on it.)"""
        real = SP.subprocess.run

        def no_zstd(*a, **k):
            raise OSError("no zstd program here")

        SP.subprocess.run = no_zstd
        try:
            r = SP.Pack(str(self.pack))
            self.assertEqual(len(r.trunk), 4)
            self.assertEqual(r.manifest["format"], "sgpk")
            close_pack(r)
        finally:
            SP.subprocess.run = real


class ExistingPacksLoadUnchanged(unittest.TestCase):
    """S-21: existing packs load as they are - the reader's .strata path takes exactly what it always took, and no
    new check can fail a pack written before SGPK existed."""

    def setUp(self):
        self.d = make_tmp("sgpk-strata-")

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_a_strata_pack_reads_as_before(self):
        p = write_strata_pack(self.d / "old.strata", {"trunk_tensors": [], "dspark_tensors": [],
                                                      "num_experts_per_layer": 0})
        r = SP.Pack(str(p))
        self.assertFalse(r.sgpk)
        self.assertIsNone(r.identity)
        self.assertEqual(r.trunk, {})
        self.assertEqual(r.experts, [])
        self.assertEqual(r.sections[5][:2], (0, 0))    # S5 untouched: Strata's own contents are its own
        close_pack(r)

    def test_strata_still_insists_on_six_sections(self):
        p = write_strata_pack(self.d / "old.strata", {"trunk_tensors": [], "dspark_tensors": [],
                                                      "num_experts_per_layer": 0})
        raw = bytearray(p.read_bytes())
        struct.pack_into("<H", raw, 14, 7)
        bad = self.d / "seven.strata"
        bad.write_bytes(bytes(raw))
        with self.assertRaises(ValueError):
            SP.Pack(str(bad))

    def test_sgpk_insists_on_its_own_shape(self):
        gguf = write_gguf(self.d / "fix.gguf")
        pack = self.d / "fix.sgpk"
        SG.build(gguf, pack)
        raw = bytearray(pack.read_bytes())
        struct.pack_into("<H", raw, 14, 6)
        bad = self.d / "six.sgpk"
        bad.write_bytes(bytes(raw))
        with self.assertRaises(ValueError) as cm:
            SP.Pack(str(bad))
        self.assertIn("SGPK v1 carries 7", str(cm.exception))

    def test_a_non_pack_is_still_a_non_pack(self):
        junk = self.d / "junk.sgpk"
        junk.write_bytes(b"this is not a pack" * 400)
        with self.assertRaises(ValueError):
            SP.Pack(str(junk))


class RawFrames(unittest.TestCase):
    """The writer's zstd frames: pure Python, decodable by any zstd decoder - the round trip's foundation."""

    def test_raw_frame_round_trip(self):
        for data in (b"", b"x", b"hello sgpk " * 10, bytes(range(256)) * 400):     # empty, tiny, one block, several
            frame = SG.zstd_raw_frame(data)
            self.assertEqual(SP.zstd_raw_decode(frame), data, "len %d" % len(data))
            self.assertEqual(SG.zstd_raw_decode(frame), data)

    def test_compressed_frames_are_not_raw(self):
        """A genuinely compressed frame (the zstd program's) must be refused by the raw decoder, so the reader's
        fallback to the program stays the path .strata manifests take."""
        if not shutil.which("zstd"):
            self.skipTest("no zstd program")
        comp = subprocess.run(["zstd", "-q", "-c", "--ultra", "-9"], input=b"sgpk " * 10000,
                              capture_output=True, check=True).stdout
        with self.assertRaises(ValueError):
            SP.zstd_raw_decode(comp)

    @unittest.skipUnless(shutil.which("zstd"), "no zstd program")
    def test_the_zstd_program_reads_what_the_writer_writes(self):
        data = json.dumps({"format": "sgpk", "identity": "0" * 64}).encode()
        out = subprocess.run(["zstd", "-dc"], input=SG.zstd_raw_frame(data), capture_output=True, check=True).stdout
        self.assertEqual(json.loads(out)["format"], "sgpk")


if __name__ == "__main__":
    unittest.main()