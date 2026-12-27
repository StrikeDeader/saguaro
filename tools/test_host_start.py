"""./saguaro.sh starts what the setup writes for a model on the model host (Muse Glimmer, NemoChonk): 1.4.1 looked for
the pack in the old engines' "args" and stopped with "the pack is missing (None)".  No GPU needed."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import saguaro as maya
from tools.glimmer import setup as GL


def setup_args(**kw):
    base = dict(model=None, nc_geometry=None, mm3_quant=None, model_dir=None, models_dir=None, backend="cuda", yes=True,
                port=None, host=None, api_key=None, env=[], parallel=None, context=None, download_model=False,
                no_vision=False, gpus=None, gpu=None, llama_dir=None)
    base.update(kw)
    return SimpleNamespace(**base)


class HostStartTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.exe = self.root / "saguaro-model"
        self.exe.touch()
        self.said, self.failed = [], []

        def fail(why, *rest):
            self.failed.append(why)
            raise SystemExit(1)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for name, kw in (("ROOT", {"new": self.root}), ("MODEL_HOST_EXE", {"new": self.exe}), ("ok", {}),
                         ("refresh_engine", {"return_value": None}), ("select_build_backend", {}),
                         ("write_run_script", {"side_effect": lambda p, port: p.with_name("run.sh")}),
                         ("say", {"side_effect": lambda m="": self.said.append(m)}), ("fail", {"side_effect": fail})):
            p = patch.object(maya, name, **kw)
            p.start()
            self.addCleanup(p.stop)

    def written(self, which, cards=(0, 1), backend="cuda"):
        """The config the setup writes, its files on disk."""
        d = self.root / which
        d.mkdir(exist_ok=True)
        shards = [d / f"m-{i:05d}-of-00002.gguf" for i in (1, 2)]
        for f in (*shards, d / "draft.gguf"):
            f.touch()
        pc = {"backend": backend, "gpus": [{"index": n, "vram_gb": 16.0} for n in cards]}
        a = setup_args(backend=backend)
        if which == "glimmer":
            files = {"model": shards[0], "drafter": d / "draft.gguf"}
            return maya.write_config_glimmer(a, pc, {"lib_dirs": []}, d, GL.default_pack_name(), files, 262144, 2,
                                             self.root, {})
        files = {"model": shards[0], "model_files": shards, "mmproj": d / "mm.gguf", "mtp": d / "draft.gguf"}
        return maya.write_config_nemochonk(a, pc, {"lib_dirs": []}, d, "nano", "mxfp4", files, 262144, 2, self.root, {})

    def start(self, path, **kw):
        return maya.server_command(path, setup_args(**kw))

    def test_the_setups_config_starts(self):
        for which in ("glimmer", "nemochonk"):
            with self.subTest(model=which):
                path = self.written(which)
                cmd, _, info = self.start(path)
                self.assertEqual(self.failed, [])
                self.assertEqual(cmd[cmd.index("--config") + 1], str(path))
                self.assertEqual(info["context"], 262144)
                self.assertFalse([m for m in self.said if "expert tier" in m], "GLM's loading text")

    def test_a_missing_file_is_named(self):
        for n, which in enumerate(("glimmer", "nemochonk")):
            path = self.written(which)
            for name in ("m-00001-of-00002.gguf", "m-00002-of-00002.gguf", "draft.gguf"):
                with self.subTest(model=which, file=name):
                    f = self.root / which / name
                    f.unlink()
                    self.failed.clear()
                    with self.assertRaises(SystemExit):
                        self.start(path)
                    self.assertIn(name, self.failed[0])
                    f.touch()

    def test_parallel_is_kept_as_the_hosts_key(self):
        for which in ("glimmer", "nemochonk"):
            with self.subTest(model=which):
                path = self.written(which)
                self.start(path, parallel=3)
                cfg = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(cfg["parallel"], 3)
                self.assertNotIn("args", cfg)

    def test_another_card_than_the_first(self):
        """The engine sees only the "gpu" cards, numbered from 0; 1.4.1's setup wrote the machine's numbers."""
        from serve import model_host
        for which in ("glimmer", "nemochonk"):
            for cards in ([1], [2, 3], [0, 2], [0, 1]):
                with self.subTest(model=which, cards=cards):
                    cfg = json.loads(self.written(which, cards).read_text(encoding="utf-8"))
                    self.assertEqual((cfg["gpu"], cfg["devices"]), (cards, list(range(len(cards)))))
                    for c in (cfg, {**cfg, "devices": cards}):
                        args = model_host.host_args(c)
                        self.assertEqual(args[args.index("--devices") + 1], ",".join(map(str, range(len(cards)))))
        self.assertEqual(model_host.seen_devices({"gpu": [1, 0], "devices": [1, 0]}), [1, 0])
        self.assertEqual(model_host.seen_devices({"gpu": [4, 5], "devices": [1]}), [1])


if __name__ == "__main__":
    unittest.main()
