"""serve/vision_scale.py - the one picture-scaling helper every family's preprocessor shares (P3 item 10, the
server half of MEM-13).

Before an encode the server scales every picture down to the tower's maximum input, so the encoder's worst-case VRAM
loan is a measured peak stored in configs/vision-memory.json and known at load (SPEC MEM-13, D-026, D-031).  This
module is that single helper: it never enlarges a picture, keeps its aspect ratio, and can snap the scaled sides to
the tower's patch grid.  The Qwen4/QFN tower goes first (the elastic VLEND encoder in serve/server.py's Vision); the
helper is the one the other families' preprocessors call, so the sizing rule lives in one place (review minor 11).

The tower's maximum input itself comes from `tower_max_pixels`: the config's explicit pixel budget when it names one,
else the image-token cap on the tower's patch grid.  A picture already inside that budget passes through untouched,
so calling this is always safe - it is a bound, never a forced resize.
"""
from __future__ import annotations

import io

# The Qwen4/QFN tower's patch grid: 14 x 14 patches merged 2 x 2, so one image token carries 28 x 28 pixels.  The
# engines report their own patch/merge (INFO vision_patch / vision_merge); these are the tower's defaults.
TOWER_PATCH = 14
TOWER_MERGE = 2


def tower_cell(patch: int = TOWER_PATCH, merge: int = TOWER_MERGE) -> int:
    """The pixel side of one image token on a tower's grid: patch * merge (the Qwen4/QFN tower's 28)."""
    return patch * merge


def tower_max_pixels(max_tokens: int | None = None, patch: int = TOWER_PATCH, merge: int = TOWER_MERGE,
                     explicit: int | None = None) -> int | None:
    """The tower's maximum input as a pixel budget.  The config's explicit budget ("max_pixels") wins; else the
    image-token cap on the tower's patch grid - max_tokens tokens of (patch * merge) ^ 2 pixels each.  None when
    neither is known: the tower then sizes the picture itself and there is nothing for the server to bound here."""
    if explicit is not None and int(explicit) > 0:
        return int(explicit)
    if max_tokens is not None and int(max_tokens) > 0:
        cell = tower_cell(patch, merge)
        return int(max_tokens) * cell * cell
    return None


def scaled_size(width: int, height: int, max_pixels: int, grid: int | None = None) -> tuple[int, int]:
    """The aspect-preserving pixel size that fits inside `max_pixels`, downscale only (a picture already inside the
    budget comes back unchanged), snapped to `grid`'s multiples when a grid is given.  -> (w, h)."""
    if width <= 0 or height <= 0 or max_pixels <= 0:
        return width, height
    if width * height <= max_pixels:
        return width, height
    beta = (max_pixels / float(width * height)) ** 0.5
    w, h = width * beta, height * beta
    if grid and grid > 1:
        w = max(grid, round(w / grid) * grid)
        h = max(grid, round(h / grid) * grid)
        # snapping can round a side up past the budget: walk the longer side down a grid cell until it fits
        while w * h > max_pixels and (w > grid or h > grid):
            if w >= h:
                w = max(grid, w - grid)
            else:
                h = max(grid, h - grid)
        if w * h > max_pixels:
            # the grid cell alone is over the budget (an absurdly small one): no snapped size fits - keep the
            # budget exact and give up the grid snap (the bound is the point, the snap is a convenience)
            w, h = width * beta, height * beta
    return int(w), int(h)


def scale_to_tower(data: bytes, max_pixels: int | None, grid: int | None = None) -> tuple[bytes, int, int]:
    """Scale picture bytes down to the tower's maximum input (`max_pixels`), aspect kept, never enlarged.
    -> (bytes, width, height).  A picture already inside the budget, an unreadable one, or a box without Pillow all
    pass the bytes through untouched, so a preprocessor can always call this; the width/height are the picture's real
    dimensions after scaling (0, 0 when they could not be read).  A scaled picture is re-encoded PNG (the encoder's
    decoder reads it; transparency was already flattened to white by Vision.normalize before this runs)."""
    if not max_pixels or int(max_pixels) <= 0:
        return data, 0, 0
    try:
        from PIL import Image
    except ImportError:
        return data, 0, 0
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception:
        return data, 0, 0
    w, h = im.size
    tw, th = scaled_size(w, h, int(max_pixels), grid)
    if (tw, th) == (w, h):
        return data, w, h                      # inside the budget: the original bytes, untouched
    try:
        out = im.convert("RGB").resize((tw, th), Image.LANCZOS)
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return buf.getvalue(), tw, th
    except Exception:
        return data, w, h
