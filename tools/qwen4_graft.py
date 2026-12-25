"""tools/qwen4_graft.py - the MTP block graft for existing Qwen4-35B-A3B installs (--update's model step).

Unsloth re-uploaded unsloth/Qwen4-35B-A3B-GGUF on 2026-12-07 with an updated MTP (multi-token prediction) draft
layer built into every quant's shard 1 (the blk.40 block): the same sizes, new bytes in the MTP block only, and
the standalone MTP/ drafter files re-built.  An install that downloaded a quant before that holds the previous
release's files (revision 85a51187d937d87d799be9a10fa30732ee31432c); re-downloading a quant is 10-40 GB for the
~0.5-1.7 GB of changed bytes, so --update ports Unsloth's own MTP/graft_mtp.py from that repository (Apache-2.0,
credited in NOTICE.md): it downloads ONLY the blk.40 byte range of the current shard 1, checks that the file on
disk is byte-for-byte the previous release and that the result is byte-for-byte the current one (both sha256), and
patches the file in place - a temp file beside it holds the downloaded bytes, the file itself is written only after
both sha256 checks pass, and read back after.  A file already at the current sha256 is left alone; one that matches
neither release (hand-made, another quant source) is left alone with the re-download command; offline or any failure
keeps the current file and says so - a half-written file is never left behind.

The graft keeps saved conversations: the engine binds a session file to a fingerprint of every model file's size
and its first and last MiB (engines/qfn's session_model_fingerprint, conversation_file.cpp), and the MTP range sits
inside the file, past both sampled ends - session_kept() says so per file, and --update says it when it is not.
The standalone MTP drafter file (ggml-org's Q8_0 quant, the one quant whose model file carries no block) is
re-downloaded whole instead: that one DOES drop the saved conversations made with the old file, and --update says
so.  What the graft changes is bytes inside the file, never its layout or size, so the caches derived from it stay
right - only their size+time records (.maya-verified.json, the packs' and the tokenizer folder's sources.json) go
stale, and graft_model_file() refreshes those (refresh_stamps).

CPU only: no engine, no GPU, no download in the tests (the fetch is injectable - mock HTTP ranges).

    python -m unittest tools.test_qwen4_graft -v
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import urllib.error
import urllib.request
from pathlib import Path

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
OLD_REVISION = "85a51187d937d87d799be9a10fa30732ee31432c"   # the release before the 2026-12-07 re-upload
NEW_REVISION = "400b9113d44de8dfb8541a690aebbeaf8f597d3b"   # the re-upload (tools/qwen4/models.json pins it)
CHUNK = 64 << 20
SESSION_SAMPLE = 1 << 20        # the engine's session fingerprint samples each model file's size + first/last MiB
VERIFIED = ".maya-verified.json"   # the same record saguaro.py keeps: a file whose sha256 matched, by size, time,
                                   #  inode, change time and the sha (stamp below - setup-api-small-141 item 3)

# The files the 2026-12-07 re-upload changed, by name on disk: their repo path, the sha256 of the previous release's
# version ("old"), of the current one ("new"), and their (unchanged) size.  "mtp": the standalone drafter file, which
# is re-downloaded whole instead of grafted (its whole body is the MTP block; graft_mtp.py's blk.40 range does not
# exist in it).  Generated from the Hugging Face tree at both revisions; tools/test_qwen4_graft.py checks it against
# tools/qwen4/models.json.
GRAFTS = {
    "mtp-Qwen4-35B-A3B-Q8_0.gguf":
        {"path": 'MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf', "old": '397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89', "new": '09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6',
         "size": 2006805984, "mtp": True},
    "Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf":
        {"path": 'UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf', "old": '0e9808d380980e82a8bee74e3c5df7d009b0c2534d9649f277a6cb22d1e3a7bf', "new": '0853d8fb30bf39283ae641ace1a882db3525618c7a3e08c0dd56c9d4655810fe',
         "size": 10825818208},
    "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf":
        {"path": 'UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf', "old": '83f6df72874c45d9340bb44a4de493a20484422035cb1c9b25cbf36d807a9a96', "new": '4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee',
         "size": 9752076384},
    "Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf":
        {"path": 'UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf', "old": '01099c649b59bf60a5560403b198c0b95267fa631393d108e8ad2580b130be38', "new": '8d1e8959bfc6d8311ddb67caf71b3334fccff0d74550abccf89b92babd1327cd',
         "size": 15092736096},
    "Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf":
        {"path": 'UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf', "old": '532ceb5d5b32f90d3a75abc52d574440c1eef7bc4b8c32449e26bd33865157fc', "new": 'b3564a9210e118b22a3062d741ab28a8e1038f6a94ae9b8e0ae3217cb368f8c4',
         "size": 14020075616},
    "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf":
        {"path": 'UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf', "old": 'cce1a248ac223b741c02c8acb73d50686ce45b9fd2f6ee803a97900217272569', "new": '790e2aa968be66f52fd0a0c0d34d41f7f4c1695e63bdb6e72212027076a2b155',
         "size": 12954108000},
    "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf":
        {"path": 'UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf', "old": '514843cfeff9b3d621db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295', "new": 'a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b',
         "size": 11876524128},
    "Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf":
        {"path": 'UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf', "old": '63ad2e3c3a7c34cc35d68f94e57a9de3b809831f869510fc2a31663874f21f74', "new": 'f90fbe8b2910dab37fb5302320f68282c760370834011f3b914f07641f02380b',
         "size": 18288935008},
    "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf":
        {"path": 'UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf', "old": '5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb', "new": 'baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30',
         "size": 17214963808},
    "Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf":
        {"path": 'UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf', "old": '0a424f33976fab7bd827b2234482eb53e1b330bda3fc8a9c2d0fdb0c8c67c71b', "new": '4bf992f33edca0846495fd2ca4cf2ebd1bebca039447bebeb0d990d816b6d119',
         "size": 21581766752},
    "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf":
        {"path": 'UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf', "old": '513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c', "new": '9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832',
         "size": 20516282464},
    "Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf":
        {"path": 'UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf', "old": '3f2281d1735242bfc7d44d28f151e54a3b3d963c2796b320a2621eca7ef0f75a', "new": 'f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406',
         "size": 16161538144},
    "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf":
        {"path": 'UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf', "old": '3ecae346a732f093669d01389afa4f2c3a2cf5cc0642a4fc58e4cc2733050967', "new": '8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810',
         "size": 19360743520},
    "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf":
        {"path": 'UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf', "old": 'e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76', "new": 'd37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433',
         "size": 23664328800},
    "Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf":
        {"path": 'UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf', "old": '2c7ff82385a3c49321cc38c45f9f69b637d896237ee9d8111c3dbe7b6c5e79df', "new": 'abc32169ddeeec56f2a246a9372d2456ffe03073b5ef0fd901a9f38fe77f3080',
         "size": 22655508576},
    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf":
        {"path": 'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf', "old": 'c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8', "new": 'df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6',
         "size": 24719106144},
    "Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf":
        {"path": 'UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf', "old": '413a0f1842e227860408ab126e40f484a9651b46710dc0d08f4383e8c5112d6e', "new": 'c771c1adb2327a9948a272853e727b2e416a2e8f05b1f2dd4dfc73a9cb05db5d',
         "size": 27017822816},
    "Qwen4-35B-A3B-UD-Q5_K_S-00001-of-00002.gguf":
        {"path": 'UD-Q5_K_S/Qwen4-35B-A3B-UD-Q5_K_S-00001-of-00002.gguf', "old": '391a4f7bd7ed026dd346092b8f7270d653ac6356c347c3179540bc75be68288f', "new": 'e65c5fe755ffb60147fd533a185d310a0a25d09237537dd8081a0d8595401f46',
         "size": 25898205792},
    "Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf":
        {"path": 'UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf', "old": '763bd7a23d043d632ed6b98554fd29d9dfd9d2e89634c6bb805ddf1a3a4c954a', "new": '22db74d363c3e30d1c5d6aee2a73cecbf845cb4d072119bafe2b942cd26639a3',
         "size": 27838636640},
    "Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf":
        {"path": 'UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf', "old": '51a62faf719e54096d462a20aa7cb8061213bc5a875c6ba59697461ad3cf52f4', "new": '7a514ffeccea084e8e3713aac9b63f0df1d14c39b2aa806b845ae2645d4d550a',
         "size": 29186981984},
    "Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf":
        {"path": 'UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf', "old": '078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d', "new": '106ea147064cf7844dd3c078c294542cdf71280bb71cd9fed33a3cfebbf41f33',
         "size": 30450999392},
    "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf":
        {"path": 'UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf', "old": 'fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7', "new": '30782cc438e6bf541166a1794252426276413fcb038ad1acd742ebc543011ee8',
         "size": 40530169952},
}


class GraftRefused(Exception):
    """The file is not one the graft may touch (a header that differs, a sha256 that matches neither release, a
    download that is not the published one): the file on disk is left exactly as it was.  local_sha: the file's own
    sha256 when the check got that far."""

    def __init__(self, reason: str, local_sha: str | None = None):
        super().__init__(reason)
        self.local_sha = local_sha


def mtp_range(head: bytes, size: int):
    """(header_end, lo, hi) from a GGUF's first bytes: where the blk.40 (MTP) block's tensor data sits in the file.
    graft_mtp.py's header parser, ported: the key/values and the tensor table are walked by their types, the tensor
    data starts aligned after them, and the block runs from its first tensor's offset to the tensor after its last
    (None when the block ends the file - hi is then the file's end).  ValueError when the bytes are no GGUF or hold
    no blk.40 tensor."""
    FIX = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip(p, t):
        if t in FIX:
            return p + FIX[t]
        if t == 8:                                    # a string: its length, then its bytes
            return p + 8 + struct.unpack_from("<Q", head, p)[0]
        et, n = struct.unpack_from("<IQ", head, p)
        p += 12
        if et in FIX:
            return p + n * FIX[et]
        for _ in range(n):
            p = skip(p, et)
        return p

    if len(head) < 24 or head[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    _, nt, nkv = struct.unpack_from("<IQQ", head, 4)
    p, align, offs = 24, 32, []
    for _ in range(nkv):
        kl = struct.unpack_from("<Q", head, p)[0]
        t = struct.unpack_from("<I", head, p + 8 + kl)[0]
        p += 12 + kl
        p = skip(p, t)
    for _ in range(nt):
        nl = struct.unpack_from("<Q", head, p)[0]
        name = head[p + 8:p + 8 + nl]
        p += 8 + nl
        nd = struct.unpack_from("<I", head, p)[0]
        p += 8 + 8 * nd
        offs.append((struct.unpack_from("<Q", head, p)[0], name.startswith(b"blk.40.")))
        p += 8
    mtp = [i for i, (_, m) in enumerate(offs) if m]
    if not mtp:
        raise ValueError("the file holds no blk.40 (MTP) block")
    offs.sort()
    data = p + (-p) % align
    lo = data + offs[mtp[0]][0]
    hi = data + offs[mtp[-1] + 1][0] if mtp[-1] + 1 < len(offs) else None
    return p, lo, hi


def session_kept(size: int, lo: int, hi: int) -> bool:
    """Whether patching [lo, hi) keeps a saved conversation: the engine's fingerprint of a model file is its size
    plus its first and last SESSION_SAMPLE bytes (conversation_file.cpp's session_model_fingerprint), and the graft
    changes nothing outside [lo, hi) - the file's size never changes (the re-upload kept every size)."""
    return lo >= SESSION_SAMPLE and hi <= size - SESSION_SAMPLE


def graft_url(repo_path: str) -> str:
    """A file's URL at the current revision (saguaro.py's hf_url shape)."""
    return f"https://huggingface.co/{REPO}/resolve/{NEW_REVISION}/{repo_path}"


def http_fetch(url: str, start: int, end: int, out) -> None:
    """url's bytes [start, end) into the open file `out` (a Range request; Hugging Face answers 206).  Any HTTP or
    network error raises (the caller keeps the file from before and says so)."""
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}",
                                               "User-Agent": "saguaro/qwen4-graft"})
    with urllib.request.urlopen(req, timeout=60) as r:
        if getattr(r, "status", 200) != 206:
            raise GraftRefused(f"{url.rsplit('/', 1)[-1]}: the server answered without the byte range - the file "
                               "from before is kept")
        while True:
            b = r.read(CHUNK)
            if not b:
                break
            out.write(b)


def read_verified(path: Path) -> dict:
    try:
        return json.loads((path.parent / VERIFIED).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def stamp(st) -> dict:
    """The identity a VERIFIED record keys a file on - the same rule saguaro.py's verified_stamp keeps
    (size and modification time, plus the inode and the change time wherever the system reports them):
    a same-size replacement the mtime does not advance past is caught by the inode or the change time
    (ref/NITS-141.md's serious A item, setup-api-small-141 item 3)."""
    s = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    ino = getattr(st, "st_ino", None)
    ctime_ns = getattr(st, "st_ctime_ns", None)
    if ino is not None:
        s["ino"] = ino
    if ctime_ns is not None:
        s["ctime_ns"] = ctime_ns
    return s


def matches(rec: dict, st) -> bool:
    """Whether a VERIFIED record matches the file as it is now: every field the current stat carries is
    in the record and equal - an older record without the inode / change time never matches (check
    again, never trusted)."""
    return all(k in rec and rec[k] == v for k, v in stamp(st).items())


def write_verified(path: Path, sha: str) -> None:
    """The file's sha256 matched: remember it as saguaro.py's sha256_checked does (its size, modification
    time, inode and change time - stamp() - and the sha it matched, the graft's fast path reads it back),
    so the file is not read again."""
    st = path.stat()
    book = read_verified(path)
    book[path.name] = {**stamp(st), "sha256": sha}
    try:
        (path.parent / VERIFIED).write_text(json.dumps(book, indent=1), encoding="utf-8")
    except OSError:
        pass


def refresh_stamps(path: Path) -> list:
    """The size+time records of the caches derived from this file (a pack's and the tokenizer folder's
    sources.json, saguaro.py's stamp_pack): the graft changes bytes inside the file, never its layout or size, so
    what the caches hold stays right - only the record of the file's time goes stale (pack_stale would call the pack
    rebuilt-for-nothing).  Update the record of every sources.json beside the file that names it; the folders
    updated."""
    st = path.stat()
    cands = [path.parent, path.parent.parent]
    try:
        cands += sorted(d for d in path.parent.parent.iterdir() if d.is_dir())
    except OSError:
        pass
    done, seen = [], set()
    for d in cands:
        if d in seen:
            continue
        seen.add(d)
        sp = d / "sources.json"
        try:
            rec = json.loads(sp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        files = rec.get("files")
        if not isinstance(files, list):
            continue
        hit = False
        for e in files:
            if isinstance(e, dict) and e.get("name") == path.name:
                e["size"], e["mtime_ns"] = st.st_size, st.st_mtime_ns
                hit = True
        if hit:
            try:
                sp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
                done.append(d)
            except OSError:
                pass
    return done


def graft_file(path: Path, repo_path: str, old_sha: str, new_sha: str, fetch=http_fetch) -> dict:
    """graft_mtp.py's loop for one model shard, ported: the blk.40 byte range of the current shard is downloaded
    into a temp file beside it, the file on disk is checked to be the previous release and the result to be the
    current one (sha256, exactly as graft_mtp.py checks), the range is patched in place (fsync), and read back.
    The file is written only after both sha256 checks pass; anything else raises GraftRefused and leaves it as it
    was.  {"action": "patched"|"already", "written", "sha", "kept", "range"}."""
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as f:
        head = f.read(CHUNK)
    try:
        header_end, lo, hi = mtp_range(head, size)
    except (ValueError, struct.error) as e:      # (a short or hand-made file: the table will not walk)
        raise GraftRefused(f"{path.name}: not the GGUF this graft expects ({e})") from e
    hi = hi if hi is not None else size
    if not (0 <= lo < hi <= size):
        raise GraftRefused(f"{path.name}: the blk.40 range [{lo}, {hi}) is not inside the file - it is not the "
                           "release this graft expects; re-download it")
    tmp = path.with_name(path.name + ".graft-tmp")
    tmp.unlink(missing_ok=True)
    url = graft_url(repo_path)
    try:
        with open(tmp, "wb") as t:                      # the current file's header, then the MTP bytes only
            fetch(url, 0, header_end, t)
        with open(tmp, "rb") as t:
            if t.read(header_end) != head[:header_end]:
                raise GraftRefused(f"{path.name}: the file's header differs from the published one - it is not the "
                                   "release this graft expects; re-download it")
        with open(tmp, "wb") as t:                      # ("wb" truncates: the temp holds the MTP bytes only,
            fetch(url, lo, hi, t)                       #  as graft_mtp.py's does)
        # one pass over both: ho the file's own sha256, hn the sha256 of the file the patch would make, hm the
        # MTP bytes' (the read-back check's) - graft_mtp.py's three hashes
        ho, hn, hm = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
        with open(tmp, "rb") as t, open(path, "rb") as f:
            for a, b, mtp in ((0, lo, 0), (lo, hi, 1), (hi, size, 0)):
                while a < b:
                    c = f.read(min(CHUNK, b - a))
                    if len(c) != min(CHUNK, b - a):
                        raise GraftRefused(f"{path.name}: the file is short of its {size:,} bytes - it is not the "
                                           "release this graft expects; re-download it", local_sha=None)
                    ho.update(c)
                    d = t.read(len(c)) if mtp else c
                    if len(d) != len(c):
                        raise GraftRefused(f"{path.name}: the download ended early; the file from before is kept")
                    hn.update(d)
                    if mtp:
                        hm.update(d)
                    a += len(c)
        if ho.hexdigest() == new_sha:
            return {"action": "already", "written": 0, "sha": new_sha, "kept": True, "range": (lo, hi)}
        if ho.hexdigest() != old_sha or hn.hexdigest() != new_sha:
            raise GraftRefused(f"{path.name}: sha256 check failed, file not modified", local_sha=ho.hexdigest())
        with open(tmp, "rb") as t, open(path, "r+b") as f:
            f.seek(lo)
            shutil.copyfileobj(t, f, CHUNK)
            f.flush()
            os.fsync(f.fileno())
        h = hashlib.sha256()                            # the read-back: the file's own bytes over the range
        with open(path, "rb") as f:
            f.seek(lo)
            while f.tell() < hi:
                h.update(f.read(min(CHUNK, hi - f.tell())))
        if h.digest() != hm.digest():
            raise GraftRefused(f"{path.name}: read-back check failed - the file holds neither release; re-download it",
                               local_sha=ho.hexdigest())
        return {"action": "patched", "written": hi - lo, "sha": new_sha,
                "kept": session_kept(size, lo, hi), "range": (lo, hi)}
    finally:
        tmp.unlink(missing_ok=True)


def refresh_mtp_file(path: Path, repo_path: str, old_sha: str, new_sha: str, fetch=http_fetch) -> dict:
    """The standalone MTP drafter file's whole body is the MTP block, so there is no range to graft: the current
    file is downloaded whole into a temp file beside it, checked against its published sha256, and moved over the
    old one in one step (the old file is kept until the new one is whole - never half-written).  The file's own
    sha256 classifies it first: current -> nothing, previous -> refresh, neither -> GraftRefused."""
    path = Path(path)
    size = path.stat().st_size
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    local = h.hexdigest()
    if local == new_sha:
        return {"action": "already", "written": 0, "sha": new_sha, "kept": True}
    if local != old_sha:
        raise GraftRefused(f"{path.name}: sha256 check failed, file not modified", local_sha=local)
    tmp = path.with_name(path.name + ".graft-tmp")
    tmp.unlink(missing_ok=True)
    try:
        with open(tmp, "wb") as t:
            fetch(graft_url(repo_path), 0, size, t)
        h = hashlib.sha256()
        with open(tmp, "rb") as t:
            for b in iter(lambda: t.read(CHUNK), b""):
                h.update(b)
        if h.hexdigest() != new_sha:
            raise GraftRefused(f"{path.name}: the download's sha256 is not the published one; the file from before "
                               "is kept")
        os.replace(tmp, path)
        return {"action": "refreshed", "written": size, "sha": new_sha, "kept": False, "old_sha": old_sha}
    finally:
        tmp.unlink(missing_ok=True)


def graft_model_file(path, fetch=http_fetch, say=print):
    """One GGUF an installed Qwen4 config names: the file's sha256 says which it is - the previous release's (the
    graft / the re-download), the current one (nothing), or neither (left as it is, with the re-download command).
    The records the graft stales (.maya-verified.json, the caches' sources.json) are refreshed after a patch.
    {"action": ...} or None for a file the table does not know (a shard 2 - unchanged since the release before -
    or another source's: nothing to do)."""
    path = Path(path)
    name = path.name
    ent = GRAFTS.get(name)
    if ent is None:
        return None
    new_sha, old_sha = ent["new"], ent["old"]
    if not path.is_file():
        say(f"  {name}: not on this PC - nothing to graft (the setup downloads it where it is missing)")
        return {"action": "missing"}
    st = path.stat()
    rec = read_verified(path).get(name) or {}            # (the fast path: this very file is already the current one)
    # (the record's sha AND the file's full stamp: an older record without the inode / change time, or a
    #  file replaced under it at equal size and mtime, is checked again - hashed and classified by its
    #  own bytes - never trusted; setup-api-small-141 item 3)
    if rec.get("sha256") == new_sha and matches(rec, st):
        return {"action": "already", "written": 0, "sha": new_sha, "kept": True, "fast": True}
    if rec.get("sha256") == new_sha and rec.get("size") == st.st_size:   # (it was the current one: its own bytes say
        h = hashlib.sha256()                                             #  whether it still is, nothing is downloaded)
        try:
            say(f"  {name}: checking the file ({st.st_size / 1e9:.1f} GB) ...")
            with open(path, "rb") as f:
                while c := f.read(CHUNK):
                    h.update(c)
        except OSError as e:
            say(f"  {name}: kept as it is ({e})")
            return {"action": "kept", "error": str(e)}
        if h.hexdigest() == new_sha:
            write_verified(path, new_sha)
            say(f"  {name}: already the current file")
            return {"action": "already", "written": 0, "sha": new_sha, "kept": True}
    try:
        res = (refresh_mtp_file(path, ent["path"], old_sha, new_sha, fetch=fetch) if ent.get("mtp")
               else graft_file(path, ent["path"], old_sha, new_sha, fetch=fetch))
    except GraftRefused as e:
        say(f"  {name}: {e}")
        say(f"    it is left as it is; delete it and run ./saguaro.sh --setup --download-model to download the "
            "published file again")
        return {"action": "refused", "error": str(e), "local_sha": e.local_sha}
    except (OSError, urllib.error.URLError, ValueError) as e:   # (offline, a proxy, a stalled connection: the file
        say(f"  {name}: kept as it is ({e})")                       #  from before stays - nothing was written)
        return {"action": "kept", "error": str(e)}
    write_verified(path, res["sha"])
    refresh_stamps(path)
    if res["action"] == "patched":
        say(f"  {name}: the updated MTP block is in ({res['written'] / 1e9:.2f} GB written, sha256 {res['sha'][:12]}"
            f"...)" + ("" if res["kept"] else
                       "; the saved conversations made with this file are dropped (the engine binds them to the "
                       "file's first and last MiB, which changed)"))
    elif res["action"] == "refreshed":
        say(f"  {name}: the MTP drafter file is the current one ({res['written'] / 1e9:.2f} GB); the saved "
            "conversations made with the old file are dropped (the engine binds them to the file)")
    else:
        say(f"  {name}: already the current file")
    return res