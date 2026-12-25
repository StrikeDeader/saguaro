"""serve/families/glimmer.py - Muse Glimmer's piece of serve/families/, beside serve/glimmer_encoding.py.

The ATEM format itself lives in serve/glimmer_encoding.py: Meta's chat template ported to Python (the pinned
jinja at tools/glimmer/chat_template.jinja renders identically - checked by serve/test_glimmer_encoding.py),
the streaming answer parser (AtemRewriter), and the family's own numbers - the stops (the GGUF's 200001 /
200008), the generation_config's sampling (temperature 1.0, top_p 0.95, top_k 64), the reasoning efforts
(Q13: the default xhigh, "thinking off" low, llama.cpp #35191) and answer_reserve 32K.  What is Glimmer's
alone on the server's side is gathered here, as serve/families/qwen4.py is Qwen4's: the required call's
opening, the parser's flag, the stops and the sampling the server's branches reach through.  The prompt goes
the ordinary way (render_ids -> ChatTemplate.render's glimmer branch); the engine is GL1.1's, not this job's.

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import math

from serve import glimmer_encoding as G
from serve.preprocess import Family, Picture, Preprocessor

FAMILY = "glimmer"
NAME = "Muse-Glimmer-1.5-30B"        # the model's own name (meta-models/Muse-Glimmer-1.5-30B)
TEMPLATE = "tools/glimmer/chat_template.jinja"   # pinned: Meta's, rev 4bc2b4050e6e (the GGUF rev 916bf4e6737f carries it)
SPECIALS = {"bos": G.BOS_ID, "eos": G.EOS_ID, "eom": G.EOM_ID, "eot": G.EOT_ID,
            "start": G.START_ID, "message": G.MESSAGE_ID, "image": G.IMAGE_ID, "video": G.VIDEO_ID,
            "mask": G.MASK_ID}


def force_prefill(name: str = "") -> str:
    """A required tool call's opening: the message header to the tool - the model writes the
    <atem:function_calls> block after it.  With no name (any tool) the header ends at "to=" and the model
    names the tool itself."""
    return G.force_prefill(name)


def parser_kwargs() -> dict:
    """OutputParser's kwargs for a Glimmer answer (its ATEM stream goes through AtemRewriter)."""
    return {"glimmer": True}


def stops() -> tuple:
    """The marker texts that end a turn server-side: the GGUF's stops, EOS (200001) and the end of turn
    (200008).  <|eom|> (200007) ends a message inside a turn, never the turn, so it is not among them."""
    return G.STOP_TOKENS


def sampling() -> dict:
    """The generation_config.json's sampling (meta-models/Muse-Glimmer-1.5-30B rev 4bc2b4050e6e)."""
    return dict(G.SAMPLING)


def effort_for(level) -> str:
    """A client's reasoning level -> the template's reasoning_effort (Q13); see serve.glimmer_encoding.effort_for."""
    return G.effort_for(level)


# ---- GL1.5: the pictures and the video (ref/PLAN-glimmer.md's GL1.5 row; DECISIONS Q9 a+c, Q10) ---------------
#
# The tower is EXTERNAL (D-012): llama.cpp's mtmd at the pin setup.py names, which carries
# PROJECTOR_TYPE_MUSE_GLIMMER and its own preprocessor.  The server's part is the policy around it, and
# these are the family's numbers - the same ones models/glimmer/vision/glm_vision.hpp carries in C++
# (Limits), one place each.  Q9: nothing of the tower is resident and nothing is reserved at load; the
# activations alone are a loan, counted while an encode runs (D-031), and the place an encode runs at is
# chosen per encode from the free VRAM at that moment.

PATCH = 14                          # the tower's patch side, pixels
MERGE = 2                           # the pixel-shuffle downsample after the ViT
TOKENS_PER_PICTURE = 4096           # mtmd: set_limit_image_tokens(1, 4096) - what a picture's span carries
VIDEO_FPS = 2.0                     # the plan's video rule (mtmd-helper's default is 4.0)
VIDEO_MAX_FRAMES = 600              # the plan's video rule: past it the tail is dropped, not refused
VIDEO_TOKENS_PER_FRAME = 256        # the plan's video rule: a frame's span, a sixteenth of a picture's


def tower_cell() -> int:
    """The pixel side of one image token on the tower's grid: patch x merge (the 28)."""
    return PATCH * MERGE


def tower_max_pixels() -> int:
    """The tower's maximum input as a pixel budget: 4,096 tokens of 28 x 28 pixels.  This is what
    serve/vision_scale.py's tower_max_pixels() computes from TOKENS_PER_PICTURE and the tower's cell, and
    what the server scales every picture down to before an encode, so the encoder's worst case is known."""
    return TOKENS_PER_PICTURE * tower_cell() * tower_cell()


def video_frames(seconds: float) -> int:
    """A video's frames at the family's fps, at most VIDEO_MAX_FRAMES (mtmd-helper reads duration x fps,
    rounded).  A video longer than video_max_seconds() is read to its 600th frame; the rest is dropped."""
    if not seconds or seconds <= 0:
        return 0
    return min(VIDEO_MAX_FRAMES, int(seconds * VIDEO_FPS + 0.5))


def video_tokens(seconds: float) -> int:
    """What a video's frames carry in the prompt: the frames x the frame's span."""
    return video_frames(seconds) * VIDEO_TOKENS_PER_FRAME


def video_max_seconds() -> float:
    """The longest video read whole: the frame cap at the family's fps (300 s)."""
    return VIDEO_MAX_FRAMES / VIDEO_FPS


# ---- gl-pictures-141 step 2: the pictures' prepare and the marker swap (the model host's picture step) ---------
#
# The tower is EXTERNAL (the vision-glimmer program, step 1's GlimmerTower over it): the server's part is the
# policy around it - decode, bound the pixels, swap the template's marker for the picture's span, and write
# the IMG1 blob with each picture's start (serve/server.py's model-host branch).  The split of work is
# serve/families/nemochonk.py's, and why: the tower owns the resize (mtmd's LANCZOS stretch to its own grid -
# one op order, the server and the card's encode agree on pixels), so a picture passes through as decoded
# unless it is over the tower's pixel budget; then the server scales it to the tower's own grid target first,
# with Pillow's LANCZOS - the closest the server has - and the tower takes it without resizing it again.  The
# span is the tower's grid under the cap (grid_tokens), so the span and the tower's records match by
# construction.

IMAGE_MARK = G.IMAGE_MARK   # the template's picture placeholder ("<|patch|>", G.IMAGE_ID 200092 - the vision path swaps it)


def grid_tokens(width: int, height: int, max_tokens: int = TOKENS_PER_PICTURE) -> tuple[int, int]:
    """The tower's grid for a picture of these sides: (rows, cols) of tower_cell()-sized cells - a port of
    models/glimmer/vision/glm_vision.cpp's grid_for(), which is mtmd's muse_glimmer_grid_size at the pin
    (tools/mtmd/mtmd-image.cpp): aspect-preserving, the sides whole cells, the product at most max_tokens, the
    candidate closest to the picture's aspect ratio winning (more cells on a tie).  This is the one grid rule:
    the tower resizes to this grid and its answer carries exactly this many tokens, so a picture's span and
    the tower's records match by construction (the C++ side's own test is glm_vision_test)."""
    cell = PATCH * MERGE
    if width <= 0 or height <= 0 or max_tokens <= 0:
        return 0, 0
    i_nph = height / cell
    i_npw = width / cell
    ratio = i_npw / i_nph if i_nph > 0.0 else 1.0
    if i_nph * i_npw > max_tokens:
        i_nph = math.sqrt(max_tokens / ratio)
        i_npw = i_nph * ratio
    hs = (math.floor(i_nph), math.ceil(i_nph))
    ws = (math.floor(i_npw), math.ceil(i_npw))
    target_ar = height / width
    best_nph = -1
    best_npw = -1
    best_d = 0.0
    for nph in hs:
        for npw in ws:
            if nph < 1 or npw < 1 or nph * npw > max_tokens:
                continue
            d = abs(nph / npw - target_ar)
            n_tokens = nph * npw
            best_n_tokens = best_nph * best_npw
            if best_nph < 0 or d < best_d or (d == best_d and n_tokens > best_n_tokens):
                best_nph = nph
                best_npw = npw
                best_d = d
    if best_nph < 0:   # no candidate fit under the cap: round and clamp (mtmd's fallback; lround - halves
        best_nph = max(1, math.floor(i_nph + 0.5))   # away from zero, as the C++'s std::lround)
        best_npw = max(1, math.floor(i_npw + 0.5))
    return best_nph, best_npw


class GlimmerPreprocessor(Preprocessor):
    """The Glimmer family (the mtmd muse-glimmer tower, read by the external vision-glimmer program): the
    server's step is the decode, and the scale only for a picture over the tower's pixel budget (the note
    above).  `prepare` returns the Picture whose `n` is what the tower's answer will carry - the span and the
    rows match by construction (grid_tokens is the tower's own grid rule)."""

    # The tower's normalisation constants live in the mmproj's own metadata (the pin's clip.cpp reads its
    # image_mean/image_std arrays); the tower applies them inside itself and the server never touches pixel
    # values on this path, so the data is here as ARCH 9 asks with the Qwen4 row's stand-in until the
    # published mmproj's metadata is read (step 4's download names them).
    family = Family(name="glimmer", patch=PATCH, merge=MERGE, resample=None, padding="none",
                    mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))

    def placeholder_span(self, height: int, width: int) -> int:
        """The tokens the picture's span carries: the tower's grid under its cap (grid_tokens - the tower's
        own rule, so the span and the tower's records match by construction)."""
        rows, cols = grid_tokens(width, height)
        return rows * cols

    def prepare(self, data: bytes) -> Picture:
        im = self.decode(data)
        w, h = im.width, im.height
        if w * h > tower_max_pixels():
            # the picture is over the tower's pixel budget: scale to the tower's own grid target first
            # (Pillow's LANCZOS - mtmd's resize algorithm, the closest the server has; a stretch, no
            # padding).  The target's sides are whole cells under the cap, so the tower's grid for the
            # scaled picture is this grid: it takes the picture without resizing it again.
            rows, cols = grid_tokens(w, h)
            try:
                from PIL import Image
            except ImportError:
                raise ValueError("a picture over the tower's maximum needs Pillow "
                                 "(python -m pip install pillow); the rest work without it") from None
            im = im.resize((cols * PATCH * MERGE, rows * PATCH * MERGE), Image.LANCZOS)
        try:
            import numpy as np
        except ImportError:
            raise ValueError("pictures need Pillow and numpy (python -m pip install pillow numpy)") from None
        a = np.ascontiguousarray(np.asarray(im, dtype=np.uint8))
        assert a.shape == (im.height, im.width, 3), a.shape
        return Picture(a.tobytes(), im.width, im.height, self.placeholder_span(im.height, im.width))


def expand_ids(svc, ids: list[int], pics: list[Picture]) -> tuple[list[int], list[int]]:
    """The template's <|patch|> markers -> each picture's image tokens.  -> (ids, starts): the prompt with
    every marker's single token replaced by the picture's span, and each picture's `start` - the position of
    the first image token of its span (IMG1's record; the host splices the tower's rows there).

    The marker is the vocabulary's image token: the template writes <|patch|> and the pack's tokenizer names
    it special (encode(parse_special=True) answers one token).  A tokenizer that does not name it cannot
    place the rows, and the request is refused by name (never silently dropped - CTX-8).  Markers the prompt
    does not carry, or more markers than pictures: the legacy path's wording ("the prompt and its images do
    not match")."""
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
    prep = GlimmerPreprocessor()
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
