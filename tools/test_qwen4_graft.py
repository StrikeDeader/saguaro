"""tools/test_qwen4_graft.py - the MTP graft of an existing Qwen4-35B-A3B install (--update's model step):
the blk.40 byte range's parser, the ranged patch (old file patched, current file left alone, a file that matches
neither release refused, offline keeping it), the standalone MTP drafter file's whole re-download, the records the
graft refreshes (.maya-verified.json, the caches' sources.json), the table against tools/qwen4/models.json, and
--update's dispatch over a config's files.  CPU only, no real downloads: every fetch is a mock over bytes.

    python -m unittest tools.test_qwen4_graft -v
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import qwen4_graft as QG  # noqa: E402

SHARD = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
SHARD2 = "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
MTPFILE = "mtp-Qwen4-35B-A3B-Q8_0.gguf"


def build_gguf(mtp_bytes: bytes, align: int = 32, tail_tensors: bool = True) -> bytes:
    """A tiny GGUF in the layout mtp_range walks (name, ndim, extents, type, offset; data aligned after the table):
    blk.0.w, blk.40.a, blk.40.b, then output.weight and token_embd.weight (tail_tensors - the real files' order).
    The two blk.40 tensors together hold mtp_bytes; everything else is 0x01."""
    tens = [("blk.0.w", 64), ("blk.40.a", 64), ("blk.40.b", 64)]
    if tail_tensors:
        tens += [("output.weight", 64), ("token_embd.weight", 64)]
    key = b"general.alignment"
    head = struct.pack("<IIQQ", 0x46554747, 3, len(tens), 1)
    head += struct.pack("<Q", len(key)) + key + struct.pack("<I", 4) + struct.pack("<I", align)
    infos, at = b"", 0
    for name, sz in tens:
        nb = name.encode()
        infos += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", 1) + struct.pack("<Q", sz) \
                 + struct.pack("<I", 2) + struct.pack("<Q", at)
        at += sz
    data_start = len(head) + len(infos)
    data_start += (-data_start) % align
    data, rest = bytearray(), mtp_bytes
    for name, sz in tens:
        if name.startswith("blk.40."):
            data += rest[:sz]
            rest = rest[sz:]
        else:
            data += b"\x01" * sz
    total = data_start + len(data)
    total += (-total) % align
    body = b"\0" * (data_start - len(head) - len(infos)) + bytes(data) + b"\0" * (total - data_start - len(data))
    return head + infos + body


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch_from(blob: bytes, log=None):
    """A mock fetch: the bytes of `blob` at the asked range (a Range request answered like Hugging Face's)."""
    def fetch(url, start, end, out):
        if log is not None:
            log.append((url, start, end))
        out.write(blob[start:end])
    return fetch


class RangeParse(unittest.TestCase):
    def test_ranges(self):
        b = build_gguf(b"\x02" * 128)
        hend, lo, hi = QG.mtp_range(b, len(b))
        self.assertEqual(hi - lo, 128)                       # the two blk.40 tensors
        self.assertEqual(b[lo:hi], b"\x02" * 128)
        self.assertLess(hend, lo)

    def test_mtp_last_tensor(self):
        """hi is None when the block ends the file (graft_mtp.py's case: the range then runs to the file's end)."""
        b = build_gguf(b"\x02" * 128, tail_tensors=False)
        hend, lo, hi = QG.mtp_range(b, len(b))
        self.assertIsNone(hi)

    def test_not_a_gguf(self):
        with self.assertRaises(ValueError):
            QG.mtp_range(b"NOPE" + b"\0" * 100, 104)

    def test_no_mtp_block(self):
        """A file whose tensors are all blk.0-39 (an old layout): ValueError, not a wrong range."""
        head = struct.pack("<IIQQ", 0x46554747, 3, 1, 0)
        nb = b"blk.0.w"
        head += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", 1) + struct.pack("<Q", 8) \
                + struct.pack("<I", 2) + struct.pack("<Q", 0)
        with self.assertRaises(ValueError):
            QG.mtp_range(head + b"\0" * 64, len(head) + 64)


class SessionKept(unittest.TestCase):
    def test_inside(self):
        self.assertTrue(QG.session_kept(10 << 20, 1 << 20, 9 << 20))

    def test_touches_head(self):
        self.assertFalse(QG.session_kept(10 << 20, 0, 1 << 20))

    def test_touches_tail(self):
        self.assertFalse(QG.session_kept(10 << 20, 1 << 20, 10 << 20))


class GraftFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.old = build_gguf(b"\x02" * 128)
        self.new = build_gguf(b"\x03" * 128)
        self.f = self.d / SHARD
        self.f.write_bytes(self.old)
        self.log = []

    def tearDown(self):
        self.tmp.cleanup()

    def test_old_file_patched(self):
        hend, lo, hi = QG.mtp_range(self.old, len(self.old))
        res = QG.graft_file(self.f, "UD-Q4_K_XL/" + SHARD, sha(self.old), sha(self.new),
                            fetch=fetch_from(self.new, self.log))
        self.assertEqual(res["action"], "patched")
        self.assertEqual(res["written"], hi - lo)
        self.assertFalse(res["kept"])        # (the synthetic file is smaller than the fingerprint's sampled ends)
        self.assertEqual(self.f.read_bytes(), self.new)          # byte-for-byte the current release
        self.assertEqual([(c[1], c[2]) for c in self.log], [(0, hend), (lo, hi)])   # the header, then the range
        self.assertEqual(list(self.d.glob("*.graft-tmp")), [])   # no temp left

    def test_already_current(self):
        self.f.write_bytes(self.new)
        res = QG.graft_file(self.f, "UD-Q4_K_XL/" + SHARD, sha(self.old), sha(self.new),
                            fetch=fetch_from(self.new, self.log))
        self.assertEqual(res["action"], "already")
        self.assertEqual(self.f.read_bytes(), self.new)
        self.assertEqual(list(self.d.glob("*.graft-tmp")), [])

    def test_neither_release(self):
        """A valid GGUF of neither release (hand-made, another source): refused, the file untouched."""
        odd = build_gguf(b"\x09" * 128)
        self.f.write_bytes(odd)
        with self.assertRaises(QG.GraftRefused) as c:
            QG.graft_file(self.f, "UD-Q4_K_XL/" + SHARD, sha(self.old), sha(self.new),
                          fetch=fetch_from(self.new, self.log))
        self.assertEqual(c.exception.local_sha, sha(odd))
        self.assertEqual(self.f.read_bytes(), odd)
        self.assertEqual(list(self.d.glob("*.graft-tmp")), [])

    def test_header_differs(self):
        """The download's header is not the file's: refused before anything is written."""
        wrong = bytearray(self.new)
        wrong[100:104] = b"XXXX"
        with self.assertRaises(QG.GraftRefused) as c:
            QG.graft_file(self.f, "UD-Q4_K_XL/" + SHARD, sha(self.old), sha(self.new),
                          fetch=fetch_from(bytes(wrong), self.log))
        self.assertIn("header differs", str(c.exception))
        self.assertEqual(self.f.read_bytes(), self.old)

    def test_download_not_the_published_range(self):
        """The range's bytes are not the current release's MTP block: hn fails, the file untouched."""
        wrong = bytearray(self.new)
        lo, hi = QG.mtp_range(self.old, len(self.old))[1:]
        wrong[lo:hi] = b"\x07" * (hi - lo)
        with self.assertRaises(QG.GraftRefused) as c:
            QG.graft_file(self.f, "UD-Q4_K_XL/" + SHARD, sha(self.old), sha(self.new),
                          fetch=fetch_from(bytes(wrong), self.log))
        self.assertIn("sha256 check failed", str(c.exception))
        self.assertEqual(self.f.read_bytes(), self.old)

    def test_offline(self):
        def down(url, start, end, out):
            raise urllib.error.URLError("network unreachable")
        with self.assertRaises(urllib.error.URLError):
            QG.graft_file(self.f, "UD-Q4_K_XL/" + SHARD, sha(self.old), sha(self.new), fetch=down)
        self.assertEqual(self.f.read_bytes(), self.old)
        self.assertEqual(list(self.d.glob("*.graft-tmp")), [])

    def test_short_file(self):
        """A truncated file: the table will not walk it (or the file comes up short) - refused, untouched."""
        self.f.write_bytes(self.old[:100])
        with self.assertRaises(QG.GraftRefused):
            QG.graft_file(self.f, "UD-Q4_K_XL/" + SHARD, sha(self.old), sha(self.new),
                          fetch=fetch_from(self.new, self.log))
        self.assertEqual(self.f.read_bytes(), self.old[:100])
        self.assertEqual(list(self.d.glob("*.graft-tmp")), [])


class RefreshMtpFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.f = self.d / MTPFILE
        self.old, self.new = b"MTP-OLD" * 1000, b"MTP-NEW" * 1000
        self.f.write_bytes(self.old)

    def tearDown(self):
        self.tmp.cleanup()

    def test_old_file_redownloaded(self):
        res = QG.refresh_mtp_file(self.f, "MTP/" + MTPFILE, sha(self.old), sha(self.new),
                                  fetch=fetch_from(self.new))
        self.assertEqual(res["action"], "refreshed")
        self.assertFalse(res["kept"])                         # the conversations made with the old file are dropped
        self.assertEqual(self.f.read_bytes(), self.new)
        self.assertEqual(list(self.d.glob("*.graft-tmp")), [])

    def test_already_current(self):
        self.f.write_bytes(self.new)
        res = QG.refresh_mtp_file(self.f, "MTP/" + MTPFILE, sha(self.old), sha(self.new),
                                  fetch=fetch_from(self.new))
        self.assertEqual(res["action"], "already")
        self.assertEqual(self.f.read_bytes(), self.new)

    def test_neither_release(self):
        self.f.write_bytes(b"hand-made")
        with self.assertRaises(QG.GraftRefused) as c:
            QG.refresh_mtp_file(self.f, "MTP/" + MTPFILE, sha(self.old), sha(self.new),
                                fetch=fetch_from(self.new))
        self.assertEqual(c.exception.local_sha, sha(b"hand-made"))
        self.assertEqual(self.f.read_bytes(), b"hand-made")

    def test_download_wrong_sha_keeps_the_old(self):
        with self.assertRaises(QG.GraftRefused):
            QG.refresh_mtp_file(self.f, "MTP/" + MTPFILE, sha(self.old), sha(self.new),
                                fetch=fetch_from(b"partial-download"))
        self.assertEqual(self.f.read_bytes(), self.old)       # the file from before is kept, never half-written
        self.assertEqual(list(self.d.glob("*.graft-tmp")), [])

    def test_offline(self):
        def down(url, start, end, out):
            raise urllib.error.URLError("network unreachable")
        with self.assertRaises(urllib.error.URLError):
            QG.refresh_mtp_file(self.f, "MTP/" + MTPFILE, sha(self.old), sha(self.new), fetch=down)
        self.assertEqual(self.f.read_bytes(), self.old)


class ModelFile(unittest.TestCase):
    """graft_model_file: the classification and dispatch a config's files go through, on a table of its own.  The
    files sit in a model folder / quant folder / pack layout, so refresh_stamps' folder walk stays inside the
    temp tree."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.model = self.d / "Qwen4-35B-A3B"
        self.qdir = self.model / "UD-Q4_K_XL"
        self.qdir.mkdir(parents=True)
        self.old = build_gguf(b"\x02" * 128)
        self.new = build_gguf(b"\x03" * 128)
        self.ent = {"path": "UD-Q4_K_XL/" + SHARD, "old": sha(self.old), "new": sha(self.new),
                    "size": len(self.old)}
        patcher = patch.dict(QG.GRAFTS, {SHARD: self.ent})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.f = self.qdir / SHARD
        self.f.write_bytes(self.old)
        self.said = []
        self.say = self.said.append

    def tearDown(self):
        self.tmp.cleanup()

    def test_patch_then_record_and_stamps(self):
        pack = self.model / "pack-ud-q4_k_xl"                   # (a pack beside the quant folder, as the setup writes)
        pack.mkdir()
        (pack / "sources.json").write_text(json.dumps({"files": [
            {"name": SHARD, "size": len(self.old), "mtime_ns": 1}, {"name": SHARD2, "size": 7, "mtime_ns": 2}]}))
        res = QG.graft_model_file(self.f, fetch=fetch_from(self.new), say=self.say)
        self.assertEqual(res["action"], "patched")
        self.assertEqual(self.f.read_bytes(), self.new)
        book = json.loads((self.qdir / QG.VERIFIED).read_text())
        st = self.f.stat()
        self.assertEqual(book[SHARD], {"size": st.st_size, "mtime_ns": st.st_mtime_ns,
                                       "ino": st.st_ino, "ctime_ns": st.st_ctime_ns,
                                       "sha256": sha(self.new)})
        rec = json.loads((pack / "sources.json").read_text())
        self.assertEqual(rec["files"][0]["mtime_ns"], st.st_mtime_ns)   # the record refreshed, the file's own right
        self.assertEqual(rec["files"][1], {"name": SHARD2, "size": 7, "mtime_ns": 2})   # the other file untouched
        self.assertTrue(any("updated MTP block" in s for s in self.said))

    def test_fast_path_without_a_read(self):
        """The record says this very file is the current one - its sha AND its full stamp (size, mtime,
        inode, change time; setup-api-small-141 item 3): nothing is fetched, nothing read."""
        self.f.write_bytes(self.new)
        st = self.f.stat()
        (self.qdir / QG.VERIFIED).write_text(json.dumps({SHARD: {"size": st.st_size, "mtime_ns": st.st_mtime_ns,
                                                                 "ino": st.st_ino, "ctime_ns": st.st_ctime_ns,
                                                                 "sha256": sha(self.new)}}))
        def no_fetch(url, start, end, out):
            raise AssertionError("the fast path must not fetch")
        res = QG.graft_model_file(self.f, fetch=no_fetch, say=self.say)
        self.assertEqual(res["action"], "already")
        self.assertTrue(res["fast"])

    def test_an_older_record_is_checked_again_not_trusted(self):
        """(setup-api-small-141 item 3: a record written by an older tool - size and mtime and the sha,
        no inode, no change time - is never trusted as the fast path: the file is hashed and classified
        by its own bytes.  Here the file holds the previous release's bytes at the current size under a
        record that says the current sha - the older rule (size + mtime + sha) would call it current
        without reading; the recheck grafts it.)"""
        self.f.write_bytes(self.old)
        st = self.f.stat()
        (self.qdir / QG.VERIFIED).write_text(json.dumps({SHARD: {"size": st.st_size, "mtime_ns": st.st_mtime_ns,
                                                                 "sha256": sha(self.new)}}))
        res = QG.graft_model_file(self.f, fetch=fetch_from(self.new), say=self.say)
        self.assertNotIn("fast", res)                    # (no fast path: the record is not trusted)
        self.assertEqual(res["action"], "patched")       # (hashed: the previous release's bytes -> grafted)
        self.assertEqual(self.f.read_bytes(), self.new)

    def test_an_older_record_of_the_current_file_needs_no_download(self):
        self.f.write_bytes(self.new)
        st = self.f.stat()
        (self.qdir / QG.VERIFIED).write_text(json.dumps({SHARD: {"size": st.st_size, "mtime_ns": st.st_mtime_ns,
                                                                 "sha256": sha(self.new)}}))

        def no_fetch(url, start, end, out):
            raise AssertionError("the current file must not fetch")
        res = QG.graft_model_file(self.f, fetch=no_fetch, say=self.say)
        self.assertEqual((res["action"], res["written"]), ("already", 0))
        self.assertIn("checking the file", self.said[0])
        self.assertTrue(QG.graft_model_file(self.f, fetch=no_fetch, say=self.say)["fast"])   # (its record is whole now)

    def test_unknown_file_left_alone(self):
        """A shard 2 (unchanged since the release before) or another source's file: nothing to do, nothing said."""
        other = self.qdir / SHARD2
        other.write_bytes(b"y" * 10)
        self.assertIsNone(QG.graft_model_file(other, fetch=fetch_from(self.new), say=self.say))
        self.assertEqual(self.said, [])

    def test_missing_file(self):
        self.f.unlink()
        res = QG.graft_model_file(self.f, fetch=fetch_from(self.new), say=self.say)
        self.assertEqual(res["action"], "missing")
        self.assertTrue(any("not on this PC" in s for s in self.said))

    def test_refused_says_the_re_download(self):
        odd = build_gguf(b"\x09" * 128)
        self.f.write_bytes(odd)
        res = QG.graft_model_file(self.f, fetch=fetch_from(self.new), say=self.say)
        self.assertEqual(res["action"], "refused")
        self.assertTrue(any("--download-model" in s for s in self.said))
        self.assertEqual(self.f.read_bytes(), odd)

    def test_offline_keeps_the_file(self):
        def down(url, start, end, out):
            raise urllib.error.URLError("network unreachable")
        res = QG.graft_model_file(self.f, fetch=down, say=self.say)
        self.assertEqual(res["action"], "kept")
        self.assertEqual(self.f.read_bytes(), self.old)
        self.assertTrue(any("kept as it is" in s for s in self.said))

    def test_mtp_entry_refreshes_whole(self):
        mtp = self.model / "MTP" / MTPFILE
        mtp.parent.mkdir()
        mtp.write_bytes(b"MTP-OLD" * 100)
        ent = {"path": "MTP/" + MTPFILE, "old": sha(b"MTP-OLD" * 100), "new": sha(b"MTP-NEW" * 100),
               "size": len(b"MTP-OLD" * 100), "mtp": True}
        with patch.dict(QG.GRAFTS, {MTPFILE: ent}):
            res = QG.graft_model_file(mtp, fetch=fetch_from(b"MTP-NEW" * 100), say=self.say)
        self.assertEqual(res["action"], "refreshed")
        self.assertEqual(mtp.read_bytes(), b"MTP-NEW" * 100)
        self.assertTrue(any("saved conversations" in s for s in self.said))   # (and it says they are dropped)


class Catalog(unittest.TestCase):
    """The table against tools/qwen4/models.json (the two must not drift): the current revision, the changed
    files' new sha256 and size, and the standalone MTP file's."""

    def setUp(self):
        self.cat = json.loads((ROOT / "tools" / "qwen4" / "models.json").read_text(encoding="utf-8"))
        self.m = self.cat["models"]["35b-a3b"]

    def test_revision(self):
        self.assertEqual(self.m["gguf"]["revision"], QG.NEW_REVISION)

    def test_entries_match_the_catalog(self):
        published = {}
        for spec in self.m["quants"].values():
            if spec.get("repo") and spec["repo"] != self.m["gguf"]["repo"]:
                continue                          # ggml-org's Q8_0: another repo, not grafted
            for n, v in spec["files"].items():
                published[n] = tuple(v)
        for n, v in self.m["mtp"]["files"].items():
            published[n] = tuple(v)
        for name, ent in QG.GRAFTS.items():
            self.assertIn(name, published, f"{name} is not a file the catalog offers")
            size, new = published[name]
            self.assertEqual(ent["new"], new, f"{name}: the table's new sha256 is not the catalog's")
            self.assertEqual(ent["size"], size, f"{name}: the table's size is not the catalog's")
            self.assertNotEqual(ent["old"], ent["new"], f"{name}: old and new are the same")
        self.assertEqual(QG.GRAFTS[MTPFILE]["path"], "MTP/" + MTPFILE)
        self.assertTrue(QG.GRAFTS[MTPFILE]["mtp"])

    def test_the_previous_release_is_the_one_grafted(self):
        """The table's old sha256s are the previous release's (revision 85a51187): the default quant's shard 1 is
        the one the 1.3.4 catalog pinned (c70ce391...), and every entry's old sha is that release's file."""
        self.assertEqual(QG.OLD_REVISION, "85a51187d937d87d799be9a10fa30732ee31432c")
        self.assertEqual(QG.GRAFTS[SHARD]["old"],
                         "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8")
        self.assertEqual(QG.GRAFTS[SHARD]["new"],
                         "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6")


class UpdateStep(unittest.TestCase):
    """saguaro.py's graft_qwen4_models: a Qwen4 config's --native shard set and --mtp file are the files checked
    (each once); another family's config names none."""

    def setUp(self):
        import saguaro as SG
        self.SG = SG
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.calls = []
        patcher = patch.object(QG, "graft_model_file",
                               lambda path, fetch=None, say=print: self.calls.append(Path(path).name))
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def _config(self, name, args):
        p = self.d / name
        p.write_text(json.dumps({"installer": {"family": "qfn", "engine": "saguaro-qfn",
                                               "qwen4_model": "35b-a3b", "qwen4_quant": "ud-q4_k_xl"},
                                 "args": args}))
        return p

    def test_qwen4_config_files(self):
        s1 = self.d / "UD-Q4_K_XL" / SHARD
        s2 = self.d / "UD-Q4_K_XL" / SHARD2
        mtp = self.d / "MTP" / MTPFILE
        cfg = self._config("saguaro-qwen4-35b-a3b-ud-q4_k_xl.json",
                           ["--pack", str(self.d / "pack"), "--native", str(s1), "--mtp", str(s1)])
        self.SG.graft_qwen4_models([cfg])
        self.assertEqual(self.calls, [SHARD, SHARD2])          # the shard set; --mtp is shard 1, once
        # a config whose --mtp is the standalone file names it too
        self.calls.clear()
        cfg2 = self._config("saguaro-qwen4-35b-a3b-q8_0.json",
                            ["--pack", str(self.d / "pack"), "--native", str(s1), "--mtp", str(mtp)])
        self.SG.graft_qwen4_models([cfg2])
        self.assertEqual(sorted(self.calls), sorted([SHARD, SHARD2, MTPFILE]))

    def test_other_family(self):
        p = self.d / "saguaro-glm.json"
        p.write_text(json.dumps({"model_name": "glm", "args": ["--glm-pack", "x"]}))
        self.SG.graft_qwen4_models([p])
        self.assertEqual(self.calls, [])

    def test_two_configs_one_file(self):
        s1 = self.d / "UD-Q4_K_XL" / SHARD
        a = self._config("saguaro-qwen4-35b-a3b-ud-q4_k_xl.json", ["--native", str(s1)])
        b = self._config("copy.json", ["--native", str(s1)])
        self.SG.graft_qwen4_models([a, b])
        self.assertEqual(self.calls, [SHARD, SHARD2])        # each file of the set once, not once per config


if __name__ == "__main__":
    unittest.main()