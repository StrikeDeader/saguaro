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

from serve import glimmer_encoding as G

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
