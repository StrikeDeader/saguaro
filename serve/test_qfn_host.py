"""serve/test_qfn_host.py - a saguaro-qfn config over the model host (serve/qfn_host.py) and its pictures.  CPU only."""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import model_host, qfn_host  # noqa: E402
from serve.families import qwen4  # noqa: E402

ARGS = ["--pack", "/m/pack", "--native", "/m/q-00001-of-00002.gguf", "--expert-cache", "auto", "--spec", "3", "--spec-min-p", "0.5",
        "--mtp", "/m/q-00001-of-00002.gguf", "--trim-stage-weights", "--prefill", "auto", "--max-context", "1048576", "--kv", "int8",
        "--kv-resident", "32768", "--session-dir", "/v/sessions", "--conversation-cache-mib", "auto", "--prompt-cache", "64",
        "--expert-profile", "/v/p.bin", "--vision", "--layer-split", "11,22,33", "--batch", "16"]


def config(**more):
    return {"exe": "/i/build/qfn/saguaro-qfn", "host_exe": "/i/build/saguaro-model", "args": ARGS, "gpu": [0, 1, 2, 3], "layer_split": "11,22,33",
            "parallel": 16, "model_name": "Q", "env": {"SAGUARO_BATCH_READS_DECODE_SHARE": "0.3", "SAGUARO_SLOT_ADMIT": "1"},
            "vision": {"exe": "/i/vision-qfn", "mmproj": "/m/mmproj.gguf", "gpu": True, "max_tokens": 1024, "no_pad_resize": True}, **more}


class QfnHost(unittest.TestCase):
    def convert(self, cfg, args=ARGS):
        with tempfile.TemporaryDirectory() as d:
            out = qfn_host.to_host(cfg, args, d)
            return out, json.loads(Path(out["env"][qfn_host.FILE]).read_text())

    def test_the_production_shape(self):
        out, load = self.convert(config())
        line = model_host.host_args(out)
        for flag, value in (("--family", "qfn"), ("--devices", "0,1,2,3"), ("--layout", "11,22,33"), ("--parallel", "16"),
                            ("--max-context", "1048576"), ("--kv-window", "32768"), ("--draft", "4"), ("--decode-share", "0.3"),
                            ("--session-dir", "/v/sessions/host"), ("--mmproj", "/m/mmproj.gguf"), ("--vision-exe", "/i/vision-qfn")):
            self.assertEqual(line[line.index(flag) + 1], value, flag)
        self.assertNotIn("--session-dir", load["args"])
        self.assertNotIn("--layer-split", load["args"])
        self.assertIn("--mtp", load["args"])
        self.assertEqual(load["vision"]["no_pad"], 1)
        self.assertEqual(out["env"]["SAGUARO_SLOT_ADMIT"], "1")            # (the kernels read some of them too)
        self.assertEqual(out["env"][qfn_host.EXPERTS], "1")
        self.assertTrue(model_host.is_model_host(out))

    def test_the_drafts_copied_from_the_text(self):
        for more, draft in (([], 4), (["--suffix-draft", "0"], 2), (["--suffix-draft", "5"], 4), (["--mtp-max-t", "3"], 2)):
            out, load = self.convert(config(), ARGS + more)
            self.assertEqual(out["draft"], draft, more)
            self.assertEqual("--suffix-draft" in load["args"], "--suffix-draft" in more)

    def test_what_it_cannot_do_is_named(self):
        with self.assertRaisesRegex(ValueError, "--peer-device"):
            self.convert(config(), ARGS + ["--peer-device", "1"])
        with self.assertRaisesRegex(ValueError, "SAGUARO_REPEATABLE"):
            self.convert(config(env={"SAGUARO_REPEATABLE": "1"}))

    def test_the_switch(self):
        self.assertFalse(qfn_host.wanted(config()))
        self.assertTrue(qfn_host.wanted(config(env={qfn_host.SWITCH: "1"})))


class Tok:
    ids = {qwen4.IMAGE_MARK: 9, qwen4.IMAGE_START: 8}

    def encode(self, text, parse_special=False):
        return [self.ids[text]] if parse_special else [1, 2]


class Pictures(unittest.TestCase):
    def test_the_size_is_the_reader_s(self):
        from PIL import Image
        for size, no_pad in (((4000, 3000), True), ((30, 20), True), ((640, 480), False)):
            f = io.BytesIO()
            Image.new("RGB", size, (200, 10, 10)).save(f, "PNG")
            p = qwen4.QfnPictures(max_tokens=1024, no_pad=no_pad).prepare(f.getvalue())
            self.assertEqual((p.width % 32, p.height % 32), (0, 0))
            self.assertEqual(p.n, p.width * p.height // 1024)
            self.assertLessEqual(p.n, 1024)
            self.assertGreaterEqual(p.n, 64 if no_pad else 8)
            self.assertEqual(len(p.rgb), p.width * p.height * 3)

    def test_only_the_template_s_marks_are_pictures(self):
        svc = SimpleNamespace(tok=Tok())
        pics = [SimpleNamespace(n=3), SimpleNamespace(n=2)]
        ids, starts = qwen4.expand_ids(svc, [5, 8, 9, 6, 9, 8, 9, 7], pics)
        self.assertEqual(ids, [5, 8, 9, 9, 9, 6, 1, 2, 8, 9, 9, 7])
        self.assertEqual(starts, [2, 9])
        with self.assertRaises(ValueError):
            qwen4.expand_ids(svc, [5, 6], pics)


if __name__ == "__main__":
    unittest.main()
