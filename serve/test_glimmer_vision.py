"""serve/test_glimmer_vision.py - GL1.5's picture and video policy on the server's side (serve/families/glimmer.py):
the tower's cell and its maximum input as a pixel budget (the number the server scales every picture down to
before an encode, so the encoder's worst case is known at load - Q9 / D-031), and the video's frames and tokens at
the plan's 2 fps, 600 frames and 256 tokens a frame.

    python -m unittest serve.test_glimmer_vision

Offline, no GPU, no engine: the numbers are the family's, checked against serve/vision_scale.py's own rule and
against the C++ side's Limits (models/glimmer/vision/glm_vision.hpp) by arithmetic done here.
"""
from __future__ import annotations

import unittest

from serve import vision_scale
from serve.families import glimmer as family


class TowerTest(unittest.TestCase):
    def test_cell(self):
        # 14 x 14 patches merged 2 x 2: one image token carries 28 x 28 pixels
        self.assertEqual(family.PATCH, 14)
        self.assertEqual(family.MERGE, 2)
        self.assertEqual(family.tower_cell(), 28)
        self.assertEqual(family.tower_cell(), vision_scale.tower_cell(family.PATCH, family.MERGE))

    def test_max_pixels(self):
        # the token cap on the tower's grid, the same figure serve/vision_scale.py computes from it
        self.assertEqual(family.TOKENS_PER_PICTURE, 4096)
        self.assertEqual(family.tower_max_pixels(), 4096 * 28 * 28)
        self.assertEqual(family.tower_max_pixels(),
                         vision_scale.tower_max_pixels(max_tokens=family.TOKENS_PER_PICTURE,
                                                       patch=family.PATCH, merge=family.MERGE))

    def test_scaling_to_the_budget(self):
        # a picture above the budget comes back inside it, on the grid, aspect kept; one inside is untouched
        big = vision_scale.scaled_size(4000, 3000, family.tower_max_pixels(), grid=family.tower_cell())
        self.assertLessEqual(big[0] * big[1], family.tower_max_pixels())
        self.assertEqual(big[0] % family.tower_cell(), 0)
        self.assertEqual(big[1] % family.tower_cell(), 0)
        self.assertAlmostEqual(big[0] / big[1], 4000 / 3000, delta=0.05)
        small = vision_scale.scaled_size(56, 56, family.tower_max_pixels(), grid=family.tower_cell())
        self.assertEqual(small, (56, 56))


class VideoTest(unittest.TestCase):
    def test_frames(self):
        self.assertEqual(family.video_frames(10.0), 20)        # 2 fps
        self.assertEqual(family.video_frames(300.0), 600)      # exactly the cap
        self.assertEqual(family.video_frames(300.1), 600)      # capped, not refused
        self.assertEqual(family.video_frames(1000.0), 600)
        self.assertEqual(family.video_frames(0.0), 0)
        self.assertEqual(family.video_frames(-5.0), 0)
        self.assertEqual(family.video_frames(0.25), 1)         # duration x fps, rounded

    def test_tokens(self):
        self.assertEqual(family.VIDEO_TOKENS_PER_FRAME, 256)
        self.assertEqual(family.video_tokens(10.0), 20 * 256)
        self.assertEqual(family.video_tokens(300.0), 600 * 256)
        self.assertEqual(family.video_tokens(0.0), 0)

    def test_a_frame_is_a_sixteenth_of_a_picture(self):
        self.assertEqual(family.TOKENS_PER_PICTURE // family.VIDEO_TOKENS_PER_FRAME, 16)
        # a frame's grid: 256 tokens on the tower's cell is 16 x 16
        self.assertEqual(family.VIDEO_TOKENS_PER_FRAME, 16 * 16)

    def test_max_seconds(self):
        self.assertEqual(family.video_max_seconds(), 300.0)
        self.assertEqual(family.video_frames(family.video_max_seconds()), family.VIDEO_MAX_FRAMES)


if __name__ == "__main__":
    unittest.main()
