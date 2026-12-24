"""serve/img1.py - IMG1: the one picture ABI (P8 item 2, ref/ARCH-saguaro.md 9, D-012/D-026/D-031).

IMG1 is the blob the server hands a picture to a vision tower - external (vision-glm, vision-qfn; llama.cpp mtmd) or
in-engine (ds4, mm3, hy4, ling) - and the answer the tower gives back.  One format for every tower, so the server's
picture half (serve/preprocess.py: the Pillow decode + re-encode step the server owns, the family's resize policy and
the tokens-per-picture rule) never knows which tower reads it, and every tower's P7 port switches to it without a
new contract.

The blob (little-endian, the same layout the DSI1 and MMI1 GENI files use today, one magic instead of three):

    int32   magic          b"IMG1"
    int32   count          the pictures, 1 .. MAX_COUNT
    per picture, in prompt order:
      int64   start        the position of the picture's first image token in the prompt's ids
                           (-1: the tower does not place embeddings itself - an external reader that returns
                           an SVE1 file and the token count instead)
      int32   width        the picture's width in pixels, 1 .. MAX_SIDE
      int32   height       the picture's height in pixels, 1 .. MAX_SIDE
      bytes   rgb          height x width x 3, 8-bit RGB, row-major, top row first (RGB888)

Pixel format.  uint8 RGB888, opaque (the server flattens transparent areas onto white and applies the EXIF
orientation - the picture as viewers see it - before it writes, serve/preprocess.py), never palettised, never with
an alpha channel: one format every decoder reads the same way.  The server owns the Pillow decode + re-encode
step (decided 12-14, auth-first-class): whatever a request carries (data: URL, http(s) URL, local file; any format
Pillow reads) becomes RGB888 here - the tower never sees a JPEG, a GIF or a phone's EXIF tag.

Size limits (a picture must not kill a conversation or itself, D-026): a picture is at most MAX_PIXELS pixels
(the largest tower maximum in the tree - Hy4's 2048 x 2048) and a blob at most MAX_COUNT pictures, so the worst
case is known at load and the vision loan (D-031) is planned against it.  Pictures are scaled server-side to the
tower's maximum input before encoding, so a blob never exceeds these even for an unbounded request.

What the engine gives back:
  - an in-engine tower encodes the blob's pixels itself: the picture's rows replace the token span that starts at
    `start` (the family's placeholder_span() says how many tokens the span carries, serve/preprocess.py);
  - an external tower (through 1.4, D-012) reads the blob and returns, per picture, an SVE1 embeddings file
    (int32 {magic 0x31455653, n_tokens, nx, ny, n_embd} then n_tokens x n_embd float32 rows) and the picture's
    token count - the server splices the rows into the prompt at `start` and caches by the source's hash.

Today's formats, which each tower's P7 port replaces with IMG1 (its own step, not this one): vision-qfn and
vision-glm take a normalised image file over an `ENC <image> <out>` line (stb-readable formats pass through,
anything else re-encoded to PNG - serve/qfn_engine.py and serve/server.py's Vision.normalize); ds4 takes a GENI
file of DSI1 blobs; mm3, hy4 and ling take MMI1 blobs (ling also a factor-32 P6 PPM).  DSI1 and MMI1 stay valid
until their engines' ports land; IMG1 is their union, byte-compatible per picture.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

MAGIC = b"IMG1"
SVE1_MAGIC = 0x31455653                      # the SVE1 embeddings file's int32 magic (serve/server.py's video reader)

MAX_COUNT = 4096                             # a blob's pictures (today's MMI1 readers' own ceiling: src/mm3, src/ling)
MAX_SIDE = 8192                              # one side's pixels (a sanity bound far above any tower's maximum)
MAX_PIXELS = 4194304                         # one picture's pixels: Hy4's max, the largest tower maximum in the tree
HEADER = 8                                   # magic + count
RECORD = 16                                  # start + width + height

MAX_BLOB = HEADER + MAX_COUNT * (RECORD + MAX_PIXELS * 3)   # the largest blob IMG1 accepts


def check(pictures) -> None:
    """A blob's pictures fit IMG1's limits (ValueError otherwise - a 400's wording, as the readers' refusals)."""
    if not 1 <= len(pictures) <= MAX_COUNT:
        raise ValueError(f"a request carries {len(pictures)} pictures: IMG1 reads 1 .. {MAX_COUNT}")
    for p in pictures:
        if not (1 <= p.width <= MAX_SIDE and 1 <= p.height <= MAX_SIDE):
            raise ValueError(f"a picture is {p.width} x {p.height}: IMG1 reads sides of 1 .. {MAX_SIDE}")
        if p.width * p.height > MAX_PIXELS:
            raise ValueError(f"a picture is {p.width} x {p.height} = {p.width * p.height} pixels: "
                             f"IMG1 reads at most {MAX_PIXELS}")
        if len(p.rgb) != p.width * p.height * 3:
            raise ValueError(f"a picture's pixels are {len(p.rgb)} bytes: expected "
                             f"{p.width * p.height * 3} (RGB888, row-major)")


def write(path: Path, pictures, starts: list[int] | None = None) -> Path:
    """-> the written IMG1 file: the pictures' pixels, each at its position's span (starts None: every start -1)."""
    starts = starts if starts is not None else [-1] * len(pictures)
    check(pictures)
    with open(path, "wb") as f:
        f.write(struct.pack("<4si", MAGIC, len(pictures)))
        for pic, start in zip(pictures, starts):
            f.write(struct.pack("<qii", start, pic.width, pic.height))
            f.write(pic.rgb)
    return path


@dataclass(frozen=True)
class Header:
    start: int
    width: int
    height: int


def read_headers(data: bytes) -> list[Header]:
    """A blob's picture headers (the pixels skipped): raises ValueError on anything IMG1 is not."""
    if len(data) < HEADER:
        raise ValueError("not an IMG1 picture file (short header)")
    magic, count = struct.unpack_from("<4si", data, 0)
    if magic != MAGIC:
        raise ValueError("not an IMG1 picture file (magic)")
    if not 1 <= count <= MAX_COUNT:
        raise ValueError(f"an IMG1 file claims {count} pictures: IMG1 reads 1 .. {MAX_COUNT}")
    out, off = [], HEADER
    for _ in range(count):
        if len(data) < off + RECORD:
            raise ValueError("not an IMG1 picture file (short record)")
        start, w, h = struct.unpack_from("<qii", data, off)
        off += RECORD
        if not (1 <= w <= MAX_SIDE and 1 <= h <= MAX_SIDE):
            raise ValueError(f"an IMG1 picture is {w} x {h}: IMG1 reads sides of 1 .. {MAX_SIDE}")
        if w * h > MAX_PIXELS or len(data) < off + w * h * 3:
            raise ValueError("not an IMG1 picture file (pixels)")
        out.append(Header(start, w, h))
        off += w * h * 3
    return out


def sve1_headers(data: bytes) -> list[tuple[int, int, int, int]]:
    """An SVE1 embeddings file's record headers -> [(n_tokens, nx, ny, n_embd), ...] (the tower's answer)."""
    out, off = [], 0
    if not data:
        raise ValueError("not an SVE1 embeddings file (empty)")
    while len(data) - off >= 20:
        magic, n, nx, ny, n_embd = struct.unpack_from("<5i", data, off)
        if magic != SVE1_MAGIC or n <= 0 or n_embd <= 0:
            raise ValueError("not an SVE1 embeddings file")
        if len(data) - off - 20 < n * n_embd * 4:
            raise ValueError("not an SVE1 embeddings file (short record)")
        out.append((n, nx, ny, n_embd))
        off += 20 + n * n_embd * 4
    if off != len(data):
        raise ValueError("not an SVE1 embeddings file (trailing bytes)")
    return out