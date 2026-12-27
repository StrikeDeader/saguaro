"""serve/families/qwen4.py - Qwen4's piece of serve/families/, out of serve/server.py
(PLAN-p11-server-split-c; ref/ARCH-16-server-split.md's serve/families/ line: templates, tokens, tool parsing).

Qwen4-35B-A3B's prompt tokenized segment by segment as Qwen's own encoder defines the training format
(serve/qwen4_encoding.py): the one method that is Qwen4's alone.  serve/server.py's Service._qwen4_ids is
the thin delegator; render_ids (serve/families/__init__.py) reaches it through the Service, so a test's
patch of Service._qwen4_ids still holds.  Move-only, no behaviour changed.

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import math
from dataclasses import replace

from serve.preprocess import Picture, Preprocessor, Qwen4Preprocessor, smart_resize


def qwen4_ids(svc, messages, tools, kwargs, suffix):
    """Qwen4-35B-A3B's prompt tokenized segment by segment, as Qwen's encoder defines the training format: a
    data segment never parses a control token and BPE never merges across it.  None: the encoder refused (the
    jinja path serves the request)."""
    try:
        segs = svc.template.qwen4_segments(messages, tools, **kwargs)
    except Exception as e:
        print(f"[qwen4] segment encoder refused ({type(e).__name__}: {e}); jinja render for this request", flush=True)
        return None
    ids = []
    for s in segs:
        ids += svc.tok.encode(s.text, parse_special=True, plain=() if s.allow_special else [(0, len(s.text))])
    return ids + (svc.tok.encode(suffix, parse_special=True) if suffix else [])


# ---- pictures on the model host (the shared step in Service.prompt: prepare, expand, IMG1) ----

IMAGE_MARK, IMAGE_START = "<|image_pad|>", "<|vision_start|>"


class QfnPictures(Preprocessor):
    """The picture as vision-qfn's mtmd resizes it - smart_resize to 32-pixel cells, Pillow's bicubic, stretched
    (Qwen4) or padded with black (no "no_pad_resize" in the config) - done here, so the tokens a picture takes are
    known before the reader runs; the reader finds the picture at its size and leaves it."""

    def __init__(self, max_tokens: int = 1024, min_tokens: int = 0, no_pad: bool = True):
        cell = Qwen4Preprocessor.family.factor ** 2
        self.no_pad = no_pad
        self.family = replace(Qwen4Preprocessor.family, resample="BICUBIC",
                              min_pixels=(min_tokens or (64 if no_pad else 8)) * cell,
                              max_pixels=(max_tokens or 4096) * cell)

    def resize(self, im):
        if self.no_pad:
            return super().resize(im)
        from PIL import Image
        h, w = smart_resize(im.height, im.width, self.family)
        if (w, h) == im.size:
            return im
        scale = min(w / im.width, h / im.height)
        nw, nh = min(w, math.ceil(im.width * scale)), min(h, math.ceil(im.height * scale))
        out = Image.new("RGB", (w, h))
        out.paste(im.resize((nw, nh), Image.BICUBIC), ((w - nw) // 2, (h - nh) // 2))
        return out


def prepare_pictures(svc, images: list) -> list[Picture]:
    """The request's picture sources -> the prepared pictures (glimmer.prepare_pictures' contract)."""
    from serve.server import Vision   # (lazy: serve/server.py imports this module)
    limits = getattr(svc.engine, "picture_limits", None) or {}
    prep = QfnPictures(**limits)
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


def expand_ids(svc, ids: list[int], pics: list[Picture], vframes: list = ()) -> tuple[list[int], list[int]]:
    """One <|image_pad|> a picture -> one a token, and each picture's first position.  Only the markers the template
    writes (right after <|vision_start|>) are pictures: the same text inside a message stays plain text (#150)."""
    pad = svc.tok.encode(IMAGE_MARK, parse_special=True)[0]
    start = svc.tok.encode(IMAGE_START, parse_special=True)[0]
    literal = svc.tok.encode(IMAGE_MARK, parse_special=False)
    out, starts = [], []
    for j, t in enumerate(ids):
        if t == pad and j > 0 and ids[j - 1] == start and len(starts) < len(pics):
            starts.append(len(out))
            out += [pad] * pics[len(starts) - 1].n
        elif t == pad:
            out += literal
        else:
            out.append(t)
    if len(starts) != len(pics):
        raise ValueError("the prompt and its images do not match")
    return out, starts
