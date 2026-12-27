"""serve/test_glimmer_video.py - gl-pictures-141 step 3, the server's half: Glimmer's video rule
(serve/families/glimmer.py) and the server's prepare() branch that turns a video's frames into pictures in
the request's IMG1 blob.

    python -m unittest serve.test_glimmer_video

Offline, no GPU, no engine, no tower: the template is the pack's own (tools/glimmer/chat_template.jinja, the
pin serve/test_glimmer_encoding.py holds), the tokenizer the small stand-in with the template's marks as
single tokens.  The frames are real: the tests make a small video with ffmpeg and read it back (the family's
rule - 2 fps, at most 600 frames, every frame a picture of 256 tokens on the tower's 16 x 16 grid); the cap
and the refusals are pinned over a mocked ffmpeg (a 600-frame video is too heavy to decode in a test).
"""
from __future__ import annotations

import base64
import io
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import img1
from serve.families import glimmer
from serve.frontend import ChatTemplate, openai_to_messages
from serve.server import ByteTokenizer, MockEngine, Service

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "tools" / "glimmer" / "chat_template.jinja"
MISTRAL5 = ROOT / "tools" / "mistral5" / "chat_template.jinja"
FRAME_BYTES = glimmer.video_frame_side() * glimmer.video_frame_side() * 3


class MediaTok(ByteTokenizer):
    """ByteTokenizer with the template's picture and video markers as one token each (the pack's tokenizer
    names them special)."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<|patch|>", "<|video|>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": 256 + 1}         # (its <|im_end|>, as the packs' eos is theirs)


class PatchTok(ByteTokenizer):
    """The picture marker only - the video marker's refusal needs a tokenizer that names one and not the
    other."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<|patch|>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": 256 + 1}


def make_video(seconds: int = 2, size: str = "640x480") -> bytes:
    """A small solid-colour MP4 (the tests' video): ffmpeg makes it, or the test skips."""
    if not shutil.which("ffmpeg"):
        raise unittest.SkipTest("ffmpeg is not on this PC")
    fd, path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            f"color=c=red:s={size}:d={seconds}", "-r", "10", "-f", "mp4", "-y", path],
                           capture_output=True, timeout=60)
        if r.returncode != 0:
            raise unittest.SkipTest("ffmpeg could not make a test video")
        with open(path, "rb") as f:
            return f.read()
    finally:
        os.unlink(path)


def data_url_video(data: bytes) -> str:
    return "data:video/mp4;base64," + base64.b64encode(data).decode("ascii")


def frame(n: int = glimmer.VIDEO_TOKENS_PER_FRAME) -> SimpleNamespace:
    return SimpleNamespace(n=n, width=glimmer.video_frame_side(), height=glimmer.video_frame_side(),
                           rgb=b"\x00" * (n * 4))


class FactsTest(unittest.TestCase):
    """The family's video rule: 2 fps, at most 600 frames, 256 tokens a frame on the tower's grid."""

    def test_the_rule(self):
        self.assertEqual(glimmer.VIDEO_FPS, 2.0)
        self.assertEqual(glimmer.VIDEO_MAX_FRAMES, 600)
        self.assertEqual(glimmer.VIDEO_TOKENS_PER_FRAME, 256)
        self.assertEqual(glimmer.video_max_seconds(), 300.0)

    def test_the_frames_a_video_carries(self):
        self.assertEqual(glimmer.video_frames(0), 0)
        self.assertEqual(glimmer.video_frames(2.0), 4)
        self.assertEqual(glimmer.video_frames(10), 20)
        self.assertEqual(glimmer.video_frames(299), 598)
        # past the cap the tail is dropped, not refused
        self.assertEqual(glimmer.video_frames(300.1), 600)
        self.assertEqual(glimmer.video_frames(1000), 600)
        self.assertEqual(glimmer.video_tokens(2.0), 4 * 256)

    def test_the_frame_is_the_towers_grid(self):
        # a frame's 256 tokens are the 16 x 16 grid at the tower's cell: 448 x 448 pixels, and the tower's
        # own grid rule answers (16, 16) for it - the tower takes the frame without resizing it again
        self.assertEqual(glimmer.video_frame_side(), 448)
        self.assertEqual(glimmer.grid_tokens(448, 448), (16, 16))
        self.assertEqual(glimmer.GlimmerPreprocessor().placeholder_span(448, 448),
                         glimmer.VIDEO_TOKENS_PER_FRAME)


class PrepareVideosTest(unittest.TestCase):
    def svc(self):
        return SimpleNamespace()

    def test_a_videos_frames_come_back_as_pictures(self):
        video = make_video(2)          # 2 s at 2 fps: 4 frames (video_frames' own arithmetic)
        vids = glimmer.prepare_videos(self.svc(), [data_url_video(video)])
        self.assertEqual(len(vids), 1)
        self.assertEqual(len(vids[0]), glimmer.video_frames(2.0))
        for f in vids[0]:
            self.assertEqual((f.width, f.height), (448, 448))
            self.assertEqual(f.n, glimmer.VIDEO_TOKENS_PER_FRAME)
            self.assertEqual(len(f.rgb), FRAME_BYTES)

    def test_the_command_carries_the_families_rule(self):
        # the cap and the resize are ffmpeg's: fps=2, scale to the tower's grid with its LANCZOS, at most
        # 600 frames out, raw RGB24 - pinned over a mocked ffmpeg (a 600-frame video is too heavy to decode)
        video = make_video(2)
        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            return SimpleNamespace(returncode=0, stdout=b"\x00" * (FRAME_BYTES * 3), stderr=b"")

        with mock.patch("subprocess.run", side_effect=fake_run):
            vids = glimmer.prepare_videos(self.svc(), [data_url_video(video)])
        self.assertEqual(len(vids), 1)
        self.assertEqual(len(vids[0]), 3)              # the mocked stdout's three frames
        cmd = calls[0]
        vf = cmd[cmd.index("-vf") + 1]
        self.assertIn("fps=2", vf)
        self.assertIn("scale=448:448:flags=lanczos", vf)
        self.assertEqual(cmd[cmd.index("-frames:v") + 1], "600")
        self.assertIn("rawvideo", cmd)
        self.assertIn("rgb24", cmd)

    def test_no_ffmpeg_is_the_clear_error(self):
        with mock.patch("shutil.which", return_value=None):
            with self.assertRaises(ValueError) as cm:
                glimmer.prepare_videos(self.svc(), ["data:video/mp4;base64,AAAA"])
        self.assertIn("videos need ffmpeg and ffprobe on this PC", str(cm.exception))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg and ffprobe")
    def test_a_format_saguaro_does_not_read_is_refused(self):
        with self.assertRaises(ValueError) as cm:
            glimmer.prepare_videos(self.svc(), ["data:video/mp4;base64," +
                                                base64.b64encode(b"NOT A VIDEO AT ALL").decode()])
        self.assertIn("format is not one Saguaro reads", str(cm.exception))

    def test_a_video_ffmpeg_cannot_decode_is_named(self):
        video = make_video(2)
        with mock.patch("subprocess.run", return_value=SimpleNamespace(
                returncode=1, stdout=b"", stderr=b"Error: bogus input")):
            with self.assertRaises(ValueError) as cm:
                glimmer.prepare_videos(self.svc(), [data_url_video(video)])
        self.assertIn("the video could not be read: Error: bogus input", str(cm.exception))

    def test_a_video_with_no_frames_is_refused(self):
        video = make_video(2)
        with mock.patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=b"", stderr=b"")):
            with self.assertRaises(ValueError) as cm:
                glimmer.prepare_videos(self.svc(), [data_url_video(video)])
        self.assertIn("the video carries no frames", str(cm.exception))


class ExpandIdsVideoTest(unittest.TestCase):
    def svc(self, tok=None):
        return SimpleNamespace(tok=tok or MediaTok())

    def test_the_video_marker_becomes_its_frames_spans(self):
        tok = MediaTok()
        vmark = tok.special_tokens["<|video|>"]
        ids = [1, vmark, 2]
        out, starts = glimmer.expand_ids(self.svc(tok), ids, [], [[frame(), frame()]])
        self.assertEqual(out, [1] + [vmark] * (2 * 256) + [2])
        # the blob's pictures are the frames: the second starts where the first's end
        self.assertEqual(starts, [1, 1 + 256])

    def test_pictures_and_videos_interleave_by_the_prompt(self):
        tok = MediaTok()
        mark = tok.special_tokens["<|patch|>"]
        vmark = tok.special_tokens["<|video|>"]
        ids = [mark, vmark, 3]
        pic = SimpleNamespace(n=4, width=56, height=56)
        out, starts = glimmer.expand_ids(self.svc(tok), ids, [pic], [[frame(), frame()]])
        self.assertEqual(out, [mark] * 4 + [vmark] * (2 * 256) + [3])
        # the blob's order is the server's (the picture, then the frames); the starts carry the prompt:
        # the picture at 0, the frames at 4 and 4 + 256
        self.assertEqual(starts, [0, 4, 4 + 256])

    def test_more_video_markers_than_videos_is_refused(self):
        tok = MediaTok()
        vmark = tok.special_tokens["<|video|>"]
        with self.assertRaises(ValueError) as cm:
            glimmer.expand_ids(self.svc(tok), [vmark, vmark], [], [[frame()]])
        self.assertIn("the prompt and its videos do not match", str(cm.exception))

    def test_a_tokenizer_that_does_not_name_the_video_marker_is_refused(self):
        with self.assertRaises(ValueError) as cm:
            glimmer.expand_ids(self.svc(PatchTok()), [1, 2], [], [[frame()]])
        self.assertIn("<|video|>", str(cm.exception))

    def test_a_video_with_no_frames_is_refused(self):
        tok = MediaTok()
        vmark = tok.special_tokens["<|video|>"]
        with self.assertRaises(ValueError):
            glimmer.expand_ids(self.svc(tok), [vmark], [], [[]])


class PrepareBranchVideoTest(unittest.TestCase):
    """Service.prepare()'s model-host branch, with a video: the frames' blob, their starts and spans."""

    def service(self, glimmer_family=True, images=True):
        tok = MediaTok()
        eng = MockEngine(tok, "x", max_context=32768)
        eng.images = images
        template = ChatTemplate(PUBLIC if glimmer_family else MISTRAL5)
        return Service(eng, tok, template), tok

    def prepare(self, svc, content, glimmer_family=True):
        msgs, tools, kw = openai_to_messages({"messages": [{"role": "user", "content": content}],
                                              "max_tokens": 50},
                                             glimmer=glimmer_family, mistral5=not glimmer_family)
        return svc.prepare(msgs, tools, kw, 50)

    def test_a_video_request_gets_its_frames_blob(self):
        svc, tok = self.service()
        self.addCleanup(lambda: getattr(svc.embeddings, "path", None)
                        and Path(svc.embeddings.path).unlink(missing_ok=True))
        vmark = tok.special_tokens["<|video|>"]
        ids, _, _ = self.prepare(svc, [{"type": "video_url", "video_url": {"url": data_url_video(make_video(2))}},
                                       {"type": "text", "text": "what?"}])
        # the prompt carries the video's span: four frames' 256 tokens where the marker was
        self.assertEqual(ids.count(vmark), 4 * 256)
        # the blob: one picture per frame, at the tower's grid, each at its frame's first position
        blob = Path(svc.embeddings.path)
        self.assertTrue(blob.is_file())
        heads = img1.read_headers(blob.read_bytes())
        self.assertEqual(len(heads), 4)
        for h in heads:
            self.assertEqual((h.width, h.height), (448, 448))
        self.assertEqual(heads[0].start, ids.index(vmark))
        self.assertEqual(heads[1].start - heads[0].start, 256)
        # and the run's cleanup took it: run()'s finally unlinks the embeddings file
        blob.unlink(missing_ok=True)

    def test_a_video_and_a_picture_keep_their_spans_apart(self):
        svc, tok = self.service()
        self.addCleanup(lambda: getattr(svc.embeddings, "path", None)
                        and Path(svc.embeddings.path).unlink(missing_ok=True))
        mark = tok.special_tokens["<|patch|>"]
        from PIL import Image
        out = io.BytesIO()
        Image.new("RGB", (56, 56), (10, 20, 30)).save(out, format="PNG")
        pic_url = "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii")
        ids, _, _ = self.prepare(svc, [{"type": "image_url", "image_url": {"url": pic_url}},
                                       {"type": "video_url", "video_url": {"url": data_url_video(make_video(2))}},
                                       {"type": "text", "text": "and?"}])
        self.assertEqual(ids.count(mark), 4)                    # the picture's own span
        self.assertEqual(ids.count(tok.special_tokens["<|video|>"]), 4 * 256)
        heads = img1.read_headers(Path(svc.embeddings.path).read_bytes())
        self.assertEqual(len(heads), 5)                         # the picture, then the four frames
        self.assertEqual((heads[0].width, heads[0].height), (56, 56))
        self.assertEqual(heads[0].start, ids.index(mark))
        self.assertEqual(heads[1].start, ids.index(tok.special_tokens["<|video|>"]))

    def test_a_server_that_is_not_glimmer_refuses_videos(self):
        # (NemoChonk's template does not render a video part at all: the request is refused in the
        # template's own words before the branch - the branch's "reads pictures, not videos" stands for a
        # template that renders a video its family has no policy for.  Either way: refused, and no blob is
        # written.)
        svc, _ = self.service(glimmer_family=False)
        with self.assertRaises(Exception):
            self.prepare(svc, [{"type": "video_url", "video_url": {"url": data_url_video(make_video(2))}}],
                         glimmer_family=False)
        self.assertFalse(getattr(svc.embeddings, "path", None))


if __name__ == "__main__":
    unittest.main()