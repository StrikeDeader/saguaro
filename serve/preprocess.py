"""serve/preprocess.py - one preprocessor base (P8 item 2, ref/ARCH-saguaro.md 9).

One Python preprocessor base for every family's pictures: the server's Pillow decode + re-encode step (decided
12-14, auth-first-class - whatever a request carries becomes pixels the tower reads the same way), the family's
resize policy and the tower's normalisation constants as data (`Family`), and the per-family `grid()` /
`placeholder_span()` that say what a picture costs the prompt.  The Qwen4 family's preprocessor is the first
subclass (`Qwen4Preprocessor`), byte-identical to today's Qwen4 path (serve/qfn_engine.py's Vision.normalize
over the same bytes - test_preprocess.py pins it over the fixture images); the other families' preprocessing
(serve/mm3_vision.py, serve/ds4_vision.py, serve/hy4_vision.py) becomes subclasses in their own P7 ports, where
they also switch to the IMG1 blob (serve/img1.py).

The base's picture steps, in order:
  decode()    a picture's bytes (any format Pillow reads) -> a PIL RGB image as viewers see it (the EXIF
              orientation applied, transparent areas white);
  resize()    the family's policy: the processor's smart_resize (sides a multiple of patch x merge, the pixels
              within the family's bounds) with the family's resample - `resample: None` leaves the picture at
              its size and the tower resizes it (today's Qwen4 path: vision-qfn stretches, no padding);
  grid()      the picture's patch grid at the family's factor;
  placeholder_span()  the tokens the picture's span carries in the prompt;
  encode_png()/prepare()  the server's re-encode step and the whole chain as a Picture of RGB888 pixels.
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class Family:
    """One model family's picture facts, as data (ARCH 9): the resize policy and the tower's normalisation
    constants.  The towers apply mean/std inside themselves today; the data is here so every family's numbers
    are in one place and the P7 ports read them rather than re-deriving them."""

    name: str
    patch: int                              # the tower's patch side, in pixels
    merge: int                              # the merger's merge factor per side
    resample: str | None                    # Pillow's resample name for the server's resize; None: the tower's
    padding: str                            # "none" (stretch to the resized size) | "gray" | "white"
    mean: tuple[float, float, float]        # the tower's normalisation mean (0-1 scale)
    std: tuple[float, float, float]         # the tower's normalisation std (0-1 scale)
    min_pixels: int | None = None           # the processor's smallest picture
    max_pixels: int | None = None           # the processor's largest picture (the tower's maximum input)

    @property
    def factor(self) -> int:
        """The resized sides' multiple: patch x merge."""
        return self.patch * self.merge


@dataclass
class Picture:
    """A prepared picture: its RGB888 pixels (height x width x 3, row-major) and the tokens its span carries."""

    rgb: bytes
    width: int
    height: int
    n: int              # its image tokens


def smart_resize(height: int, width: int, f: Family) -> tuple[int, int]:
    """The HF processors' smart_resize: (height, width), multiples of the family's factor, the pixels within its
    bounds (the same rule serve/mm3_vision.py applies for mm3/hy4; max_ratio 200 as there)."""
    factor = f.factor
    if max(height, width) / max(1, min(height, width)) > 200:
        raise ValueError("the image's aspect ratio is more than 200:1")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if f.max_pixels is not None and h_bar * w_bar > f.max_pixels:
        beta = math.sqrt((height * width) / f.max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif f.min_pixels is not None and h_bar * w_bar < f.min_pixels:
        beta = math.sqrt(f.min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


class Preprocessor:
    """One preprocessor base: the steps above over one family's data.  A subclass pins `family` and, where its
    tower reads a picture file rather than pixels (the external mtmd readers through 1.4), overrides `prepare`
    with the tower's own contract - Qwen4Preprocessor does (today's bytes to vision-qfn)."""

    family: ClassVar[Family]

    @staticmethod
    def decode(data: bytes):
        """A picture's bytes (any format Pillow reads) -> a PIL RGB image as viewers see it: the EXIF orientation
        applied (the picture as viewers see it, #1229), transparent areas white, not black."""
        try:
            from PIL import Image, ImageOps
        except ImportError:
            raise ValueError("pictures need Pillow and numpy (python -m pip install pillow numpy)") from None
        try:
            with Image.open(io.BytesIO(data)) as src:
                src.load()
                im = ImageOps.exif_transpose(src)
                if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                    im = im.convert("RGBA")
                    bg = Image.new("RGB", im.size, (255, 255, 255))
                    bg.paste(im, mask=im.split()[-1])
                    im = bg
                else:
                    im = im.convert("RGB")
        except Exception as e:  # noqa: BLE001 - whatever Pillow raises for a file it cannot read
            raise ValueError(f"the image could not be read ({e})") from None
        return im

    def resize(self, im):
        """The family's resize policy: smart_resize to the family's factor and bounds with its resample;
        `resample: None` leaves the picture at its size (the tower resizes it)."""
        f = self.family
        if f.resample is None:
            return im
        try:
            from PIL import Image
        except ImportError:
            raise ValueError("pictures need Pillow and numpy (python -m pip install pillow numpy)") from None
        h, w = smart_resize(im.height, im.width, f)
        return im.resize((w, h), getattr(Image, f.resample)) if (w, h) != im.size else im

    def grid(self, height: int, width: int) -> tuple[int, int]:
        """The picture's patch grid at the family's factor: (rows, cols) of merged patches."""
        f = self.family.factor
        return height // f, width // f

    def placeholder_span(self, height: int, width: int) -> int:
        """The tokens the picture's span carries in the prompt: one image token per merged patch (the families
        whose template writes a row separator - hy4's newline, ds4's per-row layout - override this)."""
        rows, cols = self.grid(height, width)
        return rows * cols

    @staticmethod
    def encode_png(im) -> bytes:
        """The server's re-encode step: the decoded picture as a PNG (the one format every reader takes)."""
        out = io.BytesIO()
        im.save(out, format="PNG")
        return out.getvalue()

    def prepare(self, data: bytes) -> Picture:
        """A picture's bytes (any format Pillow reads) -> its RGB888 pixels for an IMG1 blob and its span."""
        try:
            import numpy as np
        except ImportError:
            raise ValueError("pictures need Pillow and numpy (python -m pip install pillow numpy)") from None
        im = self.resize(self.decode(data))
        a = np.ascontiguousarray(np.asarray(im, dtype=np.uint8))
        assert a.shape == (im.height, im.width, 3), a.shape
        return Picture(a.tobytes(), im.width, im.height, self.placeholder_span(im.height, im.width))


class Qwen4Preprocessor(Preprocessor):
    """The Qwen4 family (the qwen3vl_merger tower, vision-qfn): pictures stretched to the smart_resize size, not
    padded (its config's "no_pad_resize", engines/qfn/tools/vision/CMakeLists.txt); the tower's minimum is
    image_min_tokens 64 (its processor's, #767) and its maximum the config's max_tokens (GPU 1024, CPU 300 by
    serve/qfn_engine.py's default).  The normalisation constants are the Qwen-VL family's processor's (image_mean
    and image_std 0.5), applied inside the tower (mtmd) today - the server never touches pixel values on this
    path.

    `prepare` is today's Qwen4 path, byte-identical: the formats vision-qfn's decoder (stb_image) reads pass
    through (a JPEG only when its EXIF Orientation is missing, 1 or unreadable, #1229), anything else is decoded,
    turned upright, flattened onto white and re-encoded to PNG - the bytes serve/qfn_engine.py's Vision.normalize
    returns for the same input (test_preprocess.py pins it).  The P7 port switches the tower to IMG1 pixels; the
    family's grid() / placeholder_span() above are what the port computes the spans with."""

    # The pixel bounds are left to the tower (its image_min_tokens 64 and the config's max_tokens), as today:
    # the tree states those as token counts, not pixels, and the P7 port converts them once it owns the resize.
    family = Family(name="qwen4", patch=16, merge=2, resample=None, padding="none",
                    mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))

    @staticmethod
    def _exif_rotated(data: bytes) -> bool:
        """A JPEG whose EXIF Orientation says it is stored turned (phones do this for portrait photos): the decoder
        (stb_image) ignores the tag.  False without Pillow, or when the tag is missing, 1 or unreadable (#1229)."""
        try:
            from PIL import Image
            with Image.open(io.BytesIO(data)) as im:
                return im.getexif().get(0x0112, 1) not in (None, 0, 1)
        except Exception:  # noqa: BLE001 - any failure leaves the image as it was sent
            return False

    def prepare(self, data: bytes) -> bytes:
        """-> the picture's bytes for the tower: today's Qwen4 output shape (a file vision-qfn reads), not pixels."""
        jpeg = data[:3] == b"\xff\xd8\xff"
        if (jpeg and not self._exif_rotated(data)) or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or \
                data[:6] in (b"GIF87a", b"GIF89a"):
            return data
        try:
            from PIL import Image
        except ImportError:
            raise ValueError("this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and "
                             "GIF work without it") from None
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
            from PIL import ImageOps
            im = ImageOps.exif_transpose(im)             # the camera's orientation tag, applied (#1229)
        except Exception as e:
            kind = data[8:12].decode("latin-1") if data[4:8] == b"ftyp" else data[:8].hex()   # HEIC: ftyp heic/mif1
            raise ValueError(f"the image could not be read ({e}; {len(data)} bytes, starts {kind!r})") from None
        if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))   # transparent areas become white, not black
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        return self.encode_png(im)