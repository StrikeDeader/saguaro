"""serve/families/nemochonk.py - NemoChonk's picture facts (host-pictures-141 step 2).

The family's tower is IN the model host (models/nemochonk/model/nc_vision.hpp's NcTower, the Pixtral
encoder of models/nemochonk/vision behind the runtime's vision::Tower seat): a picture request is the wire's
bgeni with the IMG1 blob's path, the host encodes it and splices the rows into the read.  The server's part
is the policy around it - and these are the family's numbers, the same ones models/nemochonk/vision/pixtral.hpp
carries in C++ (Geo's defaults) and vit_shared.hpp's target_size(), one place each.

The split of work, and why:
  * the server decodes (serve/preprocess.py's base: whatever a request carries becomes pixels the tower reads
    the same way) and writes the IMG1 blob (serve/img1.py) with each picture's `start` - the position of the
    first image token of its span in the prompt's ids;
  * the template's [IMG] marker (serve/mistral5_encoding.py's IMAGE_MARK) becomes the picture's image tokens
    - one per row the tower's answer will carry, so the span and the rows match exactly (expand_ids());
  * the tower owns the resize and the normalisation (the family's rule: one op order, every backend - the
    area average of vit_shared.hpp).  A picture passes through as decoded unless the tower cannot read it as
    it is (a side past its cap, or over IMG1's pixel bound): then the server scales it to the tower's target
    first, with Pillow's box average - the closest the server has to the tower's area average.  The loan the
    planner counts is the tower's maximum input either way (the seat's contract).

Q9 (ref/DECISIONS-ken-glimmer.md): nothing of the tower is resident and nothing is reserved at load; the
activations alone are a loan, counted while an encode runs (D-031), and a text answer keeps running beside
one (the host's picture step - host-pictures-141 step 1).

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import math

from serve import img1
from serve.preprocess import Family, Picture, Preprocessor

# The tower's facts (models/nemochonk/vision/pixtral.hpp's Geo defaults; the published mmproj's own geometry):
# the Pixtral processor - patch 14, merge 2 (the factor 28), the cap 1540 (= 55 * 28), the processor's
# normalisation constants (the tower applies them inside itself; the data is here as ARCH 9 asks).
PATCH = 14
MERGE = 2
MAX_SIDE = 1540
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)

IMAGE_MARK = "[IMG]"   # the template's media placeholder (serve/mistral5_encoding.py's IMAGE_MARK)


def tower_cell() -> int:
    """The pixel side of one image token on the tower's grid: patch x merge (the 28)."""
    return PATCH * MERGE


def _round_half_even(x: float) -> int:
    """vit_shared.hpp's round_half_even: the nearest int, halves to the even one."""
    f = math.floor(x)
    if x - f < 0.5:
        return f
    if x - f > 0.5:
        return f + 1
    return f if f % 2 == 0 else f + 1


def target_size(width: int, height: int) -> tuple[int, int]:
    """vit_shared.hpp's target_size: the long side capped at MAX_SIDE (aspect kept, round-half-even), then
    each side ceil'd to a multiple of the factor.  (0, 0) for sides the tower cannot read."""
    factor = PATCH * MERGE
    if width <= 0 or height <= 0 or MAX_SIDE < factor:
        return 0, 0
    w, h = width, height
    ratio = max(h / MAX_SIDE, w / MAX_SIDE)
    if ratio > 1.0:
        w = max(1, _round_half_even(w / ratio))
        h = max(1, _round_half_even(h / ratio))
    ncols = (w - 1) // factor + 1
    nrows = (h - 1) // factor + 1
    cap_mult = (MAX_SIDE // factor) * factor   # the largest multiple of factor the cap admits
    return min(ncols * factor, cap_mult), min(nrows * factor, cap_mult)


def rows_of(width: int, height: int) -> int:
    """The image tokens a picture of these sides carries after the tower's resize: (h / factor) * (w / factor)
    - Pixtral's rule, no newline row (unlike the Hy4 / Qwen towers')."""
    tw, th = target_size(width, height)
    if tw <= 0 or th <= 0:
        return 0
    factor = PATCH * MERGE
    return (th // factor) * (tw // factor)


class NemochonkPreprocessor(Preprocessor):
    """The NemoChonk family (the Pixtral tower): the server's step is the decode, and the resize only for a
    picture the tower cannot read as it is (see the module's note).  `prepare` returns the Picture whose
    `n` is what the tower's answer will carry - the span and the rows match by construction."""

    family = Family(name="nemochonk", patch=PATCH, merge=MERGE, resample=None, padding="none",
                    mean=MEAN, std=STD)

    def placeholder_span(self, height: int, width: int) -> int:
        """The tokens the picture's span carries: the tower's rows after its resize (the base's grid() would
        truncate sides that are not multiples of the factor - the tower ceils them)."""
        return rows_of(width, height)

    def prepare(self, data: bytes) -> Picture:
        im = self.decode(data)
        w, h = im.width, im.height
        if max(w, h) > MAX_SIDE or w * h > img1.MAX_PIXELS:
            # the tower cannot read it as it is: scale to the tower's target first (Pillow's box average -
            # the closest the server has to the tower's area average); the tower then takes the picture at
            # the target's sides without resizing it again
            tw, th = target_size(w, h)
            if tw <= 0 or th <= 0:
                raise ValueError(f"a picture of {w} x {h} has no target the tower reads")
            try:
                from PIL import Image
            except ImportError:
                raise ValueError("a picture over the tower's maximum needs Pillow "
                                 "(python -m pip install pillow); the rest work without it") from None
            im = im.resize((tw, th), Image.BOX)
        try:
            import numpy as np
        except ImportError:
            raise ValueError("pictures need Pillow and numpy (python -m pip install pillow numpy)") from None
        a = np.ascontiguousarray(np.asarray(im, dtype=np.uint8))
        assert a.shape == (im.height, im.width, 3), a.shape
        return Picture(a.tobytes(), im.width, im.height, self.placeholder_span(im.height, im.width))


def expand_ids(svc, ids: list[int], pics: list[Picture],
               vframes: list[list[Picture]] = ()) -> tuple[list[int], list[int]]:
    """The template's [IMG] markers -> each picture's image tokens.  -> (ids, starts): the prompt with every
    marker's single token replaced by the picture's span, and each picture's `start` - the position of the
    first image token of its span (IMG1's record; the host splices the tower's rows there).

    (`vframes` keeps the two families' calls uniform - the shared step calls it one way: NemoChonk's model
    host reads pictures, not videos, and serve/server.py's branch refuses a video before it gets here, so it
    is always empty.)

    The marker is the vocabulary's image token: the template writes [IMG] and the pack's tokenizer names it
    special (encode(parse_special=True) answers one token).  A tokenizer that does not name it cannot place
    the rows, and the request is refused by name (never silently dropped - CTX-8).  Markers the prompt does
    not carry, or more markers than pictures: the legacy path's wording ("the prompt and its images do not
    match")."""
    mark_ids = svc.tok.encode(IMAGE_MARK, parse_special=True)
    if len(mark_ids) != 1:
        raise ValueError("the pack's tokenizer does not name the template's picture marker (" + IMAGE_MARK +
                         ") as one token, so the pictures' rows cannot be placed")
    mark = mark_ids[0]
    out: list[int] = []
    starts: list[int] = []
    k = 0
    for t in ids:
        if t == mark:
            if k >= len(pics):
                # (a marker the request carries no picture for: the mm3 expand's rule - refused, never sent
                #  as an unplaced image token)
                raise ValueError("the prompt and its images do not match")
            n = pics[k].n
            if n <= 0:
                raise ValueError(f"a picture carries no image tokens ({pics[k].width} x {pics[k].height})")
            starts.append(len(out))
            out.extend([mark] * n)
            k += 1
        else:
            out.append(t)
    if k != len(pics):
        raise ValueError("the prompt and its images do not match")
    return out, starts


def prepare_pictures(svc, images: list) -> list[Picture]:
    """The request's picture sources (a data: URL, an http(s) URL or a local path - serve/frontend.py's
    _image_source) -> the prepared pictures (serve/preprocess.py's base over the family's facts).  The
    sources load through the server's own loader (serve/server.py's Vision.load: the body limit, the network
    paths' refusal); a source that cannot be read is a ValueError (the 400's wording, as the readers'
    refusals)."""
    from serve.server import Vision   # (lazy: serve/server.py imports this module)
    prep = NemochonkPreprocessor()
    pics = []
    for src in images:
        try:
            data = Vision.load(src)
        except ValueError:
            raise
        except Exception as e:   # noqa: BLE001 - whatever the loader raises for a source it cannot read
            raise ValueError(f"the picture could not be read ({e})") from None
        pics.append(prep.prepare(data))
    return pics