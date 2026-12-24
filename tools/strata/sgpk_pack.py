"""SGPK v1 - the container for NEW packs: the writer setup uses when it builds a pack (PLAN-migration P8 item 4).

S-21 (ref/ARCH-saguaro.md section 11, "no forced repack"): every existing pack keeps loading through its own reader -
nothing here repacks, rewrites or re-checks a pack that already exists.  A pack this tool writes is NEW, and new packs
from setup are SGPK: Strata's v1.x layout generalised - the same 4 KiB header and the same 64 B section entries as
.strata (read by tools/strata/strata_pack.py and by src/strata_fmt/strata_pack.cpp) - plus what ARCH section 11 asks
of it: a model identity section (S6), a 4 KiB alignment of every expert body for O_DIRECT (S4), and a checksum (S5).

THE ONE RULE (tools/strata_pack.py's, kept): a pack is only valid if every tensor reads back from the written file
BIT FOR BIT what the source GGUF held.  `verify` is that test and it is not optional - it re-reads the written pack
from disk and compares it against the source shard.  A pack that has not passed `verify` does not exist.

WHAT IS STORED.  Tensor data exactly as the GGUF holds it, byte for byte: `format` is the ggml type name when an
existing decoder reads those bytes directly (F32, F16, BF16), else GGUF_RAW with the type id recorded.  The writer
moves data; it does not re-quantise - canonicalising into Strata's S_K planes is the converter's job
(tools/strata_pack.py) and a family that wants it runs that first.  That keeps the round trip exact and the writer
model-independent, which is the point of the container.

WHY RAW-BLOCK ZSTD FRAMES.  S0 is a zstd frame like .strata's (the C++ reader decompresses it with libzstd), but
the writer emits single-pass RAW blocks in pure Python: no libzstd, no zstd program, byte-identical rebuilds, and
every zstd decoder - libzstd, the zstd CLI, tools/strata/strata_pack.py - reads the result.  A manifest is
kilobytes; compression would buy nothing and would couple the writer to a library this tree does not ship.

LAYOUT (every non-empty section starts on a 4 KiB boundary; the header fills the first page):

    magic "SGPK" + u32 LE version 1 | flags u32 | profile u16 | nsec u16 = 7 | 7 x 64 B section entries (SEC_FMT, .strata's)
    S0  manifest   - zstd frame of JSON: the tensor index, the model identity, the expert layout, the source record
    S1  trunk      - every non-expert tensor's raw bytes, each plane on a 64 B boundary (strata v1.x's ALIGN)
    S2  engram     - empty: a new pack has no seed cache
    S3  directory  - .strata's 32 B expert entries (EXP_FMT); gu/dn code GGUF_RAW (20); aux[0] = the up part's
                     offset inside the body, so gate | up | down are found without a side table
    S4  bodies     - gate | up | down raw bytes per (layer, expert), parts 64 B aligned inside the body, every body
                     on a 4 KiB boundary inside S4 - and S4 itself 4 KiB aligned in the file, so a body is
                     O_DIRECT-ready on the file too (ARCH section 11)
    S5  self-check - SHA-256 of everything before it (header + S0..S4), the pack's checksum
    S6  identity   - plain JSON: the identity hash, the architecture, the source record.  PERS-2: the identity a
                     save records comes from the Manifest, so every container agrees; it hashes the model's
                     descriptor (architecture + sorted name/type/shape of every tensor), not its file layout.

Usage (the tools/strata_pack.py shape):

    python tools/strata/sgpk_pack.py build  --gguf MODEL.gguf --out MODEL.sgpk [--skip-hash]
    python tools/strata/sgpk_pack.py verify --gguf MODEL.gguf --out MODEL.sgpk [--limit N]
    python tools/strata/sgpk_pack.py info   --out MODEL.sgpk

CPU only: no GPU, no engine, no network.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import pathlib
import re
import struct
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import gguf_reader as G  # noqa: E402

MAGIC = b"SGPK\x00\x00\x00\x01"   # "SGPK" + u32 LE version 1: 8 bytes, the width .strata's magic fills
STRATA_MAGIC = b"STRATA\x00\x01"   # (never written here; `info`/`verify` name it so a mix-up is not a mystery)
PAGE = 4096
ALIGN = 64                          # every trunk plane and every expert part (strata v1.x's ALIGN)
EXPERT_ALIGN = 4096                 # every expert body, for O_DIRECT (ARCH section 11)
NSEC = 7                            # S0..S6; S7/S8 are the optional drafter/vision sections ARCH names, not written yet
GGUF_RAW = 20                       # the codec id tools/strata/strata_pack.py already knows for raw GGUF tensors
SEC_FMT = "<QQ32sIIQ"               # the .strata 64 B section entry, field for field
EXP_FMT = "<HBBHHQIIII"             # the .strata 32 B expert directory entry, field for field
DIRECT_FORMATS = ("F32", "F16", "BF16")   # ggml types whose stored bytes an existing decoder reads directly
EXP_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
U16_MAX = 0xFFFF
U32_MAX = 0xFFFFFFFF


# ---- the zstd frame: raw blocks only, pure Python (the module docstring's WHY)

def zstd_raw_frame(data: bytes, chunk: int = 1 << 16) -> bytes:
    """A valid zstd frame holding `data` in RAW blocks: magic, an empty frame header descriptor, a 2**17 window,
    then 3-byte block headers (bit 0 = last block, bits 1-2 = type 0 = raw, bits 3-23 = size) and the bytes."""
    out = bytearray(b"\x28\xb5\x2f\xfd")
    out += bytes(1)          # frame header descriptor: no content size, not single-segment, no checksum, no dict id
    out += bytes([0x38])     # window descriptor: exponent 7 -> a 2**17 window; a chunk stays under it
    n, off = len(data), 0
    while True:
        take = min(chunk, max(n - off, 0))
        hdr = (1 if off + take >= n else 0) | (take << 3)
        out += struct.pack("<I", hdr)[:3]
        out += data[off:off + take]
        off += take
        if off >= n:
            return bytes(out)


def zstd_raw_decode(buf: bytes) -> bytes:
    """The inverse of zstd_raw_frame for raw-block frames; ValueError on anything else (a compressed frame is not
    this tool's output - the caller falls back to a real zstd decoder)."""
    if len(buf) < 6 or buf[:4] != b"\x28\xb5\x2f\xfd":
        raise ValueError("not a zstd frame")
    fhd = buf[4]
    flag, single = (fhd >> 6) & 3, (fhd >> 5) & 1
    pos = 5
    pos += 0 if flag == 0 else {1: 2, 2: 4, 3: 8}[flag]
    pos += 1 if single else 0        # a single-segment frame swaps the window descriptor for a 1-byte content size
    if not single:
        pos += 1
    out = bytearray()
    while pos + 3 <= len(buf):
        v = buf[pos] | buf[pos + 1] << 8 | buf[pos + 2] << 16
        pos += 3
        if (v >> 1) & 3:
            raise ValueError("zstd frame holds a compressed block, not raw")
        size, last = v >> 3, v & 1
        out += buf[pos:pos + size]
        pos += size
        if last:
            return bytes(out)
    raise ValueError("truncated zstd frame")


# ---- identity and hashes

def identity(arch: str, tensors) -> str:
    """SHA-256 of the canonical model descriptor: architecture + every tensor's name, type id and shape, sorted by
    name.  Offsets and file layout are NOT in it - the same model in two different shards hashes the same."""
    desc = {"architecture": arch,
            "tensors": [{"name": t.name, "type": t.type_id, "shape": list(t.shape)}
                        for t in sorted(tensors, key=lambda t: t.name)]}
    return hashlib.sha256(json.dumps(desc, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sha256_file(path: pathlib.Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---- the source model: trunk vs experts

def classify(g):
    """(trunk tensors, {layer: {role: tensor}}, expert count).  Expert tensors are
    blk.<l>.ffn_{gate,up,down}_exps.weight; every layer must carry all three and every expert tensor must agree on
    its first dimension - the per-layer expert count.  A model with no expert tensors gets ({}, None)."""
    trunk, layers = [], {}
    for t in g.tensors:
        m = EXP_RE.match(t.name)
        if not m:
            trunk.append(t)
            continue
        layers.setdefault(int(m.group(1)), {})[m.group(2)] = t
    if not layers:
        return trunk, {}, 0
    counts = {t.shape[0] for d in layers.values() for t in d.values()}
    if len(counts) != 1:
        raise ValueError("expert tensors disagree on the expert count: %s" % sorted(counts))
    for l, d in sorted(layers.items()):
        if set(d) != {"gate", "up", "down"}:
            raise ValueError("layer %d carries %s; a body needs gate, up and down" % (l, sorted(d)))
    return trunk, layers, counts.pop()


def slab_bytes(t, n_exp: int, what: str) -> int:
    n = t.expected_bytes()
    if n is None or n % n_exp:
        raise ValueError("%s: cannot size a %s tensor (%d elements) into %d experts - refusing to build"
                         % (t.name, t.type_name, t.elements, n_exp))
    return n // n_exp


def align(x: int, a: int) -> int:
    return (x + a - 1) // a * a


# ---- build

def build(gguf, out, skip_hash: bool = False) -> int:
    """Write the SGPK pack of `gguf` to `out`.  Returns 0, or raises ValueError on a source that cannot be packed
    exactly (an unsizable tensor, experts that disagree) - a pack is never written from a guess."""
    gguf, out = pathlib.Path(gguf), pathlib.Path(out)
    g = G.GGUFFile(gguf)
    trunk, layers, n_exp = classify(g)
    arch = str(g.metadata.get("general.architecture", ""))
    ident = identity(arch, g.tensors)
    src_sha = None if skip_hash else sha256_file(gguf)
    print("source %s: %d tensors (%d trunk, %d experts over %d layers), data at %d"
          % (gguf.name, len(g.tensors), len(trunk), n_exp * len(layers), len(layers), g.data_start))

    # S1: the trunk planes, each on a 64 B boundary
    planes = []
    pos = 0
    for t in trunk:
        n = t.expected_bytes()
        if n is None:
            raise ValueError("%s: cannot size a %s tensor - refusing to build" % (t.name, t.type_name))
        planes.append((t, pos, n))
        pos = align(pos + n, ALIGN)
    s1_len = pos

    # S4: the bodies, each on a 4 KiB boundary; parts 64 B aligned inside it.  (layer, e, body_off, body_bytes,
    # up_off, dn_off, slab_gate, slab_up, slab_down)
    bodies = []
    pos = 0
    if n_exp:
        slot = (len(layers) - 1) * n_exp + n_exp - 1 <= U16_MAX
        if not slot:
            print("note: more than %d experts - directory ids are per-layer ranks, not global slots" % U16_MAX)
        for l in sorted(layers):
            d = layers[l]
            sg = slab_bytes(d["gate"], n_exp, "gate")
            su = slab_bytes(d["up"], n_exp, "up")
            sd = slab_bytes(d["down"], n_exp, "down")
            for e in range(n_exp):
                up_off = align(sg, ALIGN)
                dn_off = align(up_off + su, ALIGN)
                body_bytes = dn_off + sd
                if body_bytes > U32_MAX or dn_off > U32_MAX:
                    raise ValueError("layer %d expert %d: a body over 4 GiB does not fit the directory entry" % (l, e))
                bodies.append((l, e, pos, body_bytes, up_off, dn_off, sg, su, sd))
                pos = align(pos + body_bytes, EXPERT_ALIGN)
    s3_len, s4_len = len(bodies) * 32, pos
    slot_mode = not n_exp or (len(layers) - 1) * n_exp + n_exp - 1 <= U16_MAX

    man = {
        "format": "sgpk", "format_version": 1,
        "align": ALIGN, "expert_align": EXPERT_ALIGN,
        "architecture": arch, "identity": ident,
        "num_experts_per_layer": n_exp, "n_expert_layers": len(layers),
        "trunk_tensors": [{"name": t.name,
                           "format": t.type_name if t.type_name in DIRECT_FORMATS else "GGUF_RAW",
                           "gguf_type": t.type_id, "shape": list(t.shape),
                           "offset": off, "bytes": n, "elements": t.elements, "source_offset": t.offset}
                          for (t, off, n) in planes],
        "dspark_tensors": [],
        "experts": ({"per_layer": n_exp, "layers": sorted(layers), "parts": ["gate", "up", "down"],
                     "gguf_type": layers[sorted(layers)[0]]["gate"].type_id,
                     "part_align": ALIGN, "body_align": EXPERT_ALIGN,
                     "expert_id": "slot" if slot_mode else "rank",
                     "name": {"gate": "blk.{l}.ffn_gate_exps.weight", "up": "blk.{l}.ffn_up_exps.weight",
                              "down": "blk.{l}.ffn_down_exps.weight"}} if n_exp else {}),
        "source": {"shard1": str(gguf), "shard1_bytes": gguf.stat().st_size, "shard1_sha256": src_sha},
    }
    s0 = zstd_raw_frame(json.dumps(man, separators=(",", ":")).encode())
    ident_json = json.dumps({"format": "sgpk-identity", "version": 1, "identity": ident, "architecture": arch,
                             "family": arch, "source_sha256": src_sha, "n_tensors": len(g.tensors),
                             "total_elements": sum(t.elements for t in g.tensors)},
                            separators=(",", ":")).encode()

    # the section table: offsets and lengths, every non-empty section on a page
    lens = [len(s0), s1_len, 0, s3_len, s4_len, 32, len(ident_json)]
    offs, pos = [], PAGE
    for ln in lens:
        if ln:
            offs.append(pos)
            pos = align(pos + ln, PAGE)
        else:
            offs.append(0)

    hdr = bytearray(PAGE)
    hdr[0:8] = MAGIC
    struct.pack_into("<I", hdr, 8, 0)     # flags
    struct.pack_into("<H", hdr, 12, 0)    # profile
    struct.pack_into("<H", hdr, 14, NSEC)
    for i in range(NSEC):
        hdr[0x10 + 64 * i: 0x10 + 64 * i + 64] = struct.pack(SEC_FMT, offs[i], lens[i], b"", 0, 0, 0)

    out.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    zeros = lambda n: b"\0" * n                            # noqa: E731
    with out.open("wb") as fh, gguf.open("rb") as src:
        mm = mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ)

        def put(b: bytes):
            fh.write(b)
            h.update(b)

        def put_aligned(b: bytes, a: int):
            put(b)
            if b:
                put(zeros((-len(b)) % a))

        put(bytes(hdr))
        put_aligned(s0, PAGE)
        ds = g.data_start
        for (t, off, n) in planes:
            put_aligned(mm[ds + t.offset: ds + t.offset + n], ALIGN)
        if s1_len:
            put(zeros((-s1_len) % PAGE))
        # S2 is empty: nothing to write
        dir_bytes = b"".join(struct.pack(EXP_FMT,
                                         (l * n_exp + e) if slot_mode else e,
                                         GGUF_RAW, GGUF_RAW, 0, 0, body_off, body_bytes, dn_off, up_off, 0)
                             for (l, e, body_off, body_bytes, up_off, dn_off, sg, su, sd) in bodies)
        put_aligned(dir_bytes, PAGE)
        for (l, e, body_off, body_bytes, up_off, dn_off, sg, su, sd) in bodies:
            d = layers[l]
            put_aligned(mm[ds + d["gate"].offset + e * sg: ds + d["gate"].offset + (e + 1) * sg], ALIGN)
            put_aligned(mm[ds + d["up"].offset + e * su: ds + d["up"].offset + (e + 1) * su], ALIGN)
            put(mm[ds + d["down"].offset + e * sd: ds + d["down"].offset + (e + 1) * sd])   # no pad after the last part: the body ends with it
            put(zeros((align(body_off + body_bytes, EXPERT_ALIGN) - body_off - body_bytes)))
        put(h.digest())                 # S5: the checksum covers the header and S0..S4 - everything before it
        put(zeros((-32) % PAGE))        # S5's page padding (the section itself is the 32 digest bytes)
        put(ident_json)
        mm.close()

    print("S1 trunk: %d planes, %.2f MiB | S4 experts: %d bodies, %.2f MiB, %d B aligned"
          % (len(planes), s1_len / 2**20, len(bodies), s4_len / 2**20, EXPERT_ALIGN))
    print("%s: %d bytes, identity %s" % (out, out.stat().st_size, ident[:16]))
    return 0


# ---- the pack, read back (independent of tools/strata/strata_pack.py: verify must not share code with what it checks)

def parse(path):
    """(manifest, identity dict, section table, mmap, file handle) of an SGPK pack, with the header, section table
    and S5 checksum checked.  The caller closes the mmap and the handle (the mapping needs the handle on Windows,
    so the handle outlives the parse).  Raises ValueError on anything that is not a well-formed SGPK pack."""
    path = pathlib.Path(path)
    fh = path.open("rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        if mm.size() < PAGE:
            raise ValueError("%s: shorter than one page" % path)
        if mm[:8] != MAGIC:
            raise ValueError("%s: not an SGPK pack (magic %r)" % (path, bytes(mm[:8])))
        nsec = struct.unpack_from("<H", mm, 14)[0]
        if not 7 <= nsec <= 9:
            raise ValueError("%s: %d sections (SGPK v1 carries 7: S0..S6)" % (path, nsec))
        secs = [struct.unpack_from(SEC_FMT, mm, 0x10 + 64 * i) for i in range(nsec)]
        for i, s in enumerate(secs):
            if s[1] and (s[0] % PAGE or s[0] + s[1] > mm.size()):
                raise ValueError("%s: section %d out of place (a cut download?)" % (path, i))
        if secs[5][1] != 32:
            raise ValueError("%s: S5 is %d bytes, a SHA-256 is 32" % (path, secs[5][1]))
        want = hashlib.sha256(mm[:secs[5][0]]).digest()
        if bytes(mm[secs[5][0]: secs[5][0] + 32]) != want:
            raise ValueError("%s: S5 self-check mismatch - the pack changed after it was written" % path)
        man = json.loads(zstd_raw_decode(bytes(mm[secs[0][0]: secs[0][0] + secs[0][1]])))
        ident = json.loads(bytes(mm[secs[6][0]: secs[6][0] + secs[6][1]])) if nsec > 6 and secs[6][1] else None
        return man, ident, secs, mm, fh
    except BaseException:
        mm.close()
        fh.close()
        raise


def _dir_entries(secs, mm):
    n = secs[3][1] // 32
    return [struct.unpack_from(EXP_FMT, mm, secs[3][0] + 32 * i) for i in range(n)]


def verify(gguf, out, limit: int | None = None) -> int:
    """THE ONE RULE over a written pack: re-read it from disk and compare every tensor and expert part against the
    source shard, bit for bit; check the S5 checksum, the identity and (unless --skip-hash wrote none) the source
    hash the manifest recorded.  Returns 0 on PASS, 1 on any bad check."""
    gguf, out = pathlib.Path(gguf), pathlib.Path(out)
    try:
        man, ident, secs, mm, pfh = parse(out)
    except ValueError as e:
        print(e)
        print("sgpk_pack verify FAIL")
        return 1
    bad = 0
    if man.get("format") != "sgpk":
        print("%s: manifest format %r, not sgpk" % (out, man.get("format")))
        return 1
    want = (man.get("source") or {}).get("shard1_sha256")
    if want and limit is None:
        got = sha256_file(gguf)
        if got != want:
            print("%s: sha256 %s, but the pack was built from %s" % (gguf.name, got, want))
            print("sgpk_pack verify FAIL")
            return 1
    g = G.GGUFFile(gguf)
    arch = str(g.metadata.get("general.architecture", ""))
    ident_want = identity(arch, g.tensors)
    if man.get("identity") != ident_want or (ident or {}).get("identity") != ident_want:
        print("%s: identity mismatch - manifest %s, S6 %s, source %s"
              % (out, man.get("identity"), (ident or {}).get("identity"), ident_want))
        bad += 1

    # trunk: every tensor's pack bytes against the source slice, and the index entry against the GGUF header
    by_name = {t.name: t for t in g.tensors}
    s1 = secs[1][0]
    n_t = n_b = 0
    with gguf.open("rb") as sfh:
        smm = mmap.mmap(sfh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for i, ent in enumerate(man.get("trunk_tensors", [])):
                if limit is not None and i >= limit:
                    break
                t = by_name.get(ent["name"])
                if t is None:
                    print("  %s: not in the source" % ent["name"])
                    bad += 1
                    continue
                n = t.expected_bytes()
                got = bytes(mm[s1 + ent["offset"]: s1 + ent["offset"] + ent["bytes"]])
                src = bytes(smm[g.data_start + t.offset: g.data_start + t.offset + n]) if n else b""
                n_t += 1
                n_b += len(got)
                problems = []
                if n is None or len(got) != n or got != src:
                    problems.append("bytes")
                if ent.get("gguf_type") != t.type_id or list(ent.get("shape", [])) != list(t.shape) \
                        or ent.get("elements") != t.elements or ent.get("source_offset") != t.offset:
                    problems.append("index")
                if problems:
                    print("  %-40s *** MISMATCH (%s) ***" % (ent["name"], ", ".join(problems)))
                    bad += 1
                elif i < 3 or i % 200 == 0:
                    print("  %-40s bit-exact  (%d elements, %s)" % (ent["name"], t.elements, ent["format"]))

            # experts: every body's gate/up/down parts against the source slabs, and the directory's alignment
            entries = _dir_entries(secs, mm)
            per = man.get("num_experts_per_layer", 0)
            man_layers = (man.get("experts") or {}).get("layers") or []
            n_e = n_eb = 0
            if entries:
                s4 = secs[4][0]
                for idx, ent in enumerate(entries):
                    if per:
                        l = man_layers[idx // per] if idx // per < len(man_layers) else idx // per
                        e = idx % per
                    else:
                        l, e = 0, idx
                    if ent[5] % EXPERT_ALIGN:
                        print("  layer %d expert %d: body off %d is not %d B aligned" % (l, e, ent[5], EXPERT_ALIGN))
                        bad += 1
                    if ent[8] % ALIGN or ent[7] % ALIGN:
                        print("  layer %d expert %d: a part is not %d B aligned" % (l, e, ALIGN))
                        bad += 1
                    body = bytes(mm[s4 + ent[5]: s4 + ent[5] + ent[6]])
                    slabs, ok = {}, True
                    for role in ("gate", "up", "down"):
                        t = by_name.get("blk.%d.ffn_%s_exps.weight" % (l, role))
                        n = t.expected_bytes() if t else None
                        slab = n // per if n and per else 0
                        if not slab:
                            print("  layer %d expert %d %s: not in the source" % (l, e, role))
                            bad += 1
                            ok = False
                        slabs[role] = slab
                    if not ok:
                        continue
                    n_e += 3
                    n_eb += sum(slabs.values())
                    # gate | pad | up | pad | down: the parts against their source slabs, the pads against zero
                    got = {"gate": body[0: slabs["gate"]],
                           "up": body[ent[8]: ent[8] + slabs["up"]],
                           "down": body[ent[7]: ent[7] + slabs["down"]]}
                    pads = (body[slabs["gate"]: ent[8]], body[ent[8] + slabs["up"]: ent[7]])
                    for role in ("gate", "up", "down"):
                        slab = slabs[role]
                        t = by_name["blk.%d.ffn_%s_exps.weight" % (l, role)]
                        src = bytes(smm[g.data_start + t.offset + e * slab: g.data_start + t.offset + (e + 1) * slab])
                        if got[role] != src:
                            print("  layer %d expert %d %s *** MISMATCH ***" % (l, e, role))
                            bad += 1
                    if any(p.strip(b"\0") for p in pads):
                        print("  layer %d expert %d: part padding is not zero" % (l, e))
                        bad += 1
        finally:
            smm.close()
            mm.close()
            pfh.close()
    print()
    print("trunk: %d tensors, %d bytes | experts: %d parts, %d bytes | %d bad" % (n_t, n_b, n_e, n_eb, bad))
    print("sgpk_pack verify " + ("PASS" if bad == 0 else "FAIL"))
    return 0 if bad == 0 else 1


def info(out) -> int:
    man, ident, secs, mm, pfh = parse(out)
    print("sgpk v%d  arch=%s  identity=%s" % (man.get("format_version", 0), man.get("architecture"),
                                              (ident or man).get("identity", "?")[:16]))
    names = ["manifest", "trunk", "engram", "directory", "bodies", "self-check", "identity"]
    for i, s in enumerate(secs):
        print("  S%d %-10s %12d B @ %d" % (i, names[i] if i < len(names) else "?", s[1], s[0]))
    forms = {}
    for e in man.get("trunk_tensors", []):
        forms[e["format"]] = forms.get(e["format"], 0) + 1
    print("  trunk: %d tensors by format %s" % (len(man.get("trunk_tensors", [])),
                                                ", ".join("%s=%d" % kv for kv in sorted(forms.items()))))
    ex = man.get("experts") or {}
    if ex:
        print("  experts: %d per layer over %d layers, %s" % (ex.get("per_layer", 0), len(ex.get("layers", [])),
                                                              ex.get("expert_id", "?")))
    src = man.get("source") or {}
    print("  source: %s%s" % (src.get("shard1", "?"), "" if src.get("shard1_sha256") else " (unhashed)"))
    mm.close()
    pfh.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--gguf", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--skip-hash", action="store_true", help="do not hash the source shard (setup's own step does)")
    v = sub.add_parser("verify")
    v.add_argument("--gguf", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--limit", type=int, default=None, help="check only the first N trunk tensors")
    n = sub.add_parser("info")
    n.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "build":
        return build(pathlib.Path(args.gguf), pathlib.Path(args.out), args.skip_hash)
    if args.cmd == "verify":
        return verify(pathlib.Path(args.gguf), pathlib.Path(args.out), args.limit)
    return info(pathlib.Path(args.out))


if __name__ == "__main__":
    raise SystemExit(main())