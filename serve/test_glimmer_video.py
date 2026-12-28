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
import threading
import time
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


class VideoTok(ByteTokenizer):
    """The video marker only - a third-party pack that names <|video|> but not <|patch|>: a video-only
    request needs no picture marker, and must not be refused by it (glimmer-video-bounds-144 item 2)."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<|video|>"]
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


class FakeProc:
    """A stand-in for the ffmpeg process (serve/families/glimmer.py's _run_ffmpeg Popen): communicates()
    answers at once with the given figures."""

    def __init__(self, cmd, returncode=0, out=b"", err=b""):
        self.cmd, self.returncode, self.killed = cmd, returncode, False
        self._out, self._err = out, err

    def communicate(self, timeout=None):
        return self._out, self._err

    def kill(self):
        self.killed = True
        self.returncode = -9


class BlockingProc:
    """A stand-in for the ffmpeg process that runs until the test lets it end (go) or kills it: every
    communicate(timeout=...) waits a little and raises TimeoutExpired, as a long decode does."""

    def __init__(self, cmd, **kw):
        self.cmd, self.returncode, self.killed, self.go = cmd, None, False, threading.Event()

    def communicate(self, timeout=None):
        if timeout is None:
            return b"", b""                    # (the caller killed it: the pipes are done)
        if not self.go.wait(0.05):
            raise subprocess.TimeoutExpired(cmd=self.cmd, timeout=timeout)
        self.returncode = 0
        return b"\x00" * FRAME_BYTES, b""      # (one frame)

    def kill(self):
        self.killed = True
        self.returncode = -9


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

        def fake_popen(cmd, **kw):
            calls.append(cmd)
            return FakeProc(cmd, out=b"\x00" * (FRAME_BYTES * 3))

        with mock.patch("subprocess.Popen", side_effect=fake_popen):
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
        with mock.patch("subprocess.Popen", side_effect=lambda cmd, **kw: FakeProc(
                cmd, returncode=1, err=b"Error: bogus input")):
            with self.assertRaises(ValueError) as cm:
                glimmer.prepare_videos(self.svc(), [data_url_video(video)])
        self.assertIn("the video could not be read: Error: bogus input", str(cm.exception))

    def test_a_video_with_no_frames_is_refused(self):
        video = make_video(2)
        with mock.patch("subprocess.Popen", side_effect=lambda cmd, **kw: FakeProc(cmd, out=b"")):
            with self.assertRaises(ValueError) as cm:
                glimmer.prepare_videos(self.svc(), [data_url_video(video)])
        self.assertIn("the video carries no frames", str(cm.exception))


class BoundsTest(unittest.TestCase):
    """glimmer-video-bounds-144 item 1: the video step's bounds.  A cancel (the client gone) stops the work -
    ffmpeg is killed where it runs and the temporary file is removed; a source over the media limit is refused
    before it is read whole (a local path had no limit: one was read into RAM and written to disk whatever
    its size); and VIDEO_PREP_AT_ONCE videos are extracted at a time, so the temporary disk concurrent
    videos hold is bounded - two videos at once cannot fill it."""

    def svc(self):
        return SimpleNamespace()

    def test_a_cancel_mid_decode_kills_ffmpeg_and_removes_the_file(self):
        video = data_url_video(make_video(2))
        procs = []

        def make(cmd, **kw):
            p = BlockingProc(cmd)
            procs.append(p)
            return p

        cancel = threading.Event()
        box = {}

        def work():
            try:
                glimmer.prepare_videos(self.svc(), [video], cancel)
                box["ok"] = True
            except ValueError as e:
                box["err"] = e

        with mock.patch("subprocess.Popen", side_effect=make):
            t = threading.Thread(target=work)
            t.start()
            deadline = time.monotonic() + 10
            while not procs and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual(len(procs), 1)
            tmp = procs[0].cmd[procs[0].cmd.index("-i") + 1]
            self.assertTrue(Path(tmp).is_file())       # the file ffmpeg reads is there while it runs
            cancel.set()
            t.join(10)
            self.assertFalse(t.is_alive())
            self.assertIn("video preparation was cancelled", str(box.get("err")))
            self.assertTrue(procs[0].killed)           # ffmpeg was stopped, not left to run on
            self.assertFalse(Path(tmp).exists())       # ... and its file removed with the request

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg is not on this PC")
    def test_a_cancel_before_the_first_video_starts_nothing(self):
        cancel = threading.Event()
        cancel.set()
        started = []
        with mock.patch("subprocess.Popen", side_effect=lambda cmd, **kw: started.append(cmd)):
            with self.assertRaises(ValueError) as cm:
                glimmer.prepare_videos(self.svc(), ["data:video/mp4;base64,AAAA"], cancel)
        self.assertIn("video preparation was cancelled", str(cm.exception))
        self.assertEqual(started, [])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg is not on this PC")
    def test_a_local_video_over_the_limit_is_refused_before_it_is_read(self):
        from serve.server import Vision
        fd, path = tempfile.mkstemp(suffix=".mp4")
        with os.fdopen(fd, "wb") as f:
            f.write(b"NOT A VIDEO AT ALL")
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        with mock.patch("serve.server.body_limit", return_value=8):
            with mock.patch.object(Vision, "load",
                                   side_effect=ValueError("a refused video must not be read")) as ld:
                with self.assertRaises(ValueError) as cm:
                    glimmer.prepare_videos(self.svc(), [path])
        self.assertIn("the video is larger than", str(cm.exception))
        self.assertIn("SAGUARO_MAX_BODY_MIB", str(cm.exception))
        ld.assert_not_called()                         # refused before the whole read, not after

    def test_a_local_video_under_the_limit_works(self):
        # (the default refuses nothing that works today at a normal size: a local file under the media
        # limit is read and decoded as before - the whole path, real ffmpeg included)
        fd, path = tempfile.mkstemp(suffix=".mp4")
        with os.fdopen(fd, "wb") as f:
            f.write(make_video(2))
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        vids = glimmer.prepare_videos(self.svc(), [path])
        self.assertEqual(len(vids), 1)
        self.assertEqual(len(vids[0]), glimmer.video_frames(2.0))

    def test_two_videos_at_a_time_bound_the_temp_files(self):
        video = data_url_video(make_video(2))
        procs = []

        def make(cmd, **kw):
            p = BlockingProc(cmd)
            procs.append(p)
            return p

        boxes = [{} for _ in range(3)]
        cancels = [threading.Event() for _ in range(3)]
        threads = [threading.Thread(target=lambda i=i: self._ask(video, i, cancels, boxes))
                   for i in range(3)]
        tmpdir = Path(tempfile.gettempdir())
        with mock.patch("subprocess.Popen", side_effect=make):
            threads[0].start()
            threads[1].start()
            deadline = time.monotonic() + 10
            while len(procs) < 2 and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual(len(procs), 2)            # two run, each with its own temp file
            self.assertEqual(len(list(tmpdir.glob("saguaro-glimmer-video-*"))), 2)
            threads[2].start()                         # the third waits for a slot
            time.sleep(0.4)
            self.assertEqual(len(procs), 2)            # ... and starts no ffmpeg of its own
            cancels[2].set()                           # its client leaving ends the wait
            threads[2].join(10)
            self.assertFalse(threads[2].is_alive())
            self.assertIn("video preparation was cancelled", str(boxes[2].get("err")))
            for p in procs:
                p.go.set()
            for i in (0, 1):
                threads[i].join(10)
                self.assertFalse(threads[i].is_alive())
            self.assertTrue(boxes[0].get("ok") and boxes[1].get("ok"))
        self.assertEqual(len(procs), 2)                # the waiting one never reached ffmpeg
        self.assertEqual(list(tmpdir.glob("saguaro-glimmer-video-*")), [])   # and none is left behind

    def _ask(self, video, i, cancels, boxes):
        try:
            glimmer.prepare_videos(self.svc(), [video], cancels[i])
            boxes[i]["ok"] = True
        except ValueError as e:
            boxes[i]["err"] = e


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

    def test_a_video_only_request_needs_no_picture_marker(self):
        # (glimmer-video-bounds-144 item 2: the image marker is required only when a picture is prepared -
        #  the template writes <|patch|> only for image parts and user text's are escaped, so a video-only
        #  request carries none, and a pack that names <|video|> but not <|patch|> serves it instead of
        #  being refused a request it could answer)
        tok = VideoTok()
        vmark = tok.special_tokens["<|video|>"]
        out, starts = glimmer.expand_ids(self.svc(tok), [1, vmark, 2], [], [[frame(), frame()]])
        self.assertEqual(out, [1] + [vmark] * (2 * 256) + [2])
        self.assertEqual(starts, [1, 1 + 256])


class PrepareBranchVideoTest(unittest.TestCase):
    """Service.prepare()'s model-host branch, with a video: the frames' blob, their starts and spans."""

    def service(self, glimmer_family=True, images=True):
        tok = MediaTok()
        eng = MockEngine(tok, "x", max_context=32768)
        eng.images = images
        template = ChatTemplate(PUBLIC if glimmer_family else MISTRAL5)
        return Service(eng, tok, template), tok

    def prepare(self, svc, content, glimmer_family=True, cancel=None):
        msgs, tools, kw = openai_to_messages({"messages": [{"role": "user", "content": content}],
                                              "max_tokens": 50},
                                             glimmer=glimmer_family, mistral5=not glimmer_family)
        return svc.prepare(msgs, tools, kw, 50, cancel=cancel)

    def test_prepare_passes_its_cancel_to_the_video_step(self):
        # (glimmer-video-bounds-144 item 1: the cancel reaches prepare_videos - a client that leaves during
        #  the decode stops it instead of paying it.  The video step is mocked: one frame of the right shape
        #  for the blob, so the branch runs to its write.)
        svc, tok = self.service()
        self.addCleanup(lambda: getattr(svc.embeddings, "path", None)
                        and Path(svc.embeddings.path).unlink(missing_ok=True))
        cancel = threading.Event()
        one_frame = SimpleNamespace(n=glimmer.VIDEO_TOKENS_PER_FRAME,
                                    width=glimmer.video_frame_side(), height=glimmer.video_frame_side(),
                                    rgb=b"\x00" * (glimmer.video_frame_side() ** 2 * 3))
        with mock.patch.object(glimmer, "prepare_videos", return_value=[[one_frame]]) as pv:
            self.prepare(svc, [{"type": "video_url", "video_url": {"url": data_url_video(make_video(2))}},
                               {"type": "text", "text": "what?"}], cancel=cancel)
        self.assertTrue(pv.called)
        self.assertIs(pv.call_args[0][2], cancel)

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