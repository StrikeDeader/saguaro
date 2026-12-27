"""The web app, the updater and the tools on the configs the setup writes for the model host (Muse Glimmer, NemoChonk):
their context, answers at once and cards are keys of the config, not engine arguments.  No GPU needed."""
import contextlib
import io
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from tools import test_host_start as HS
import saguaro as maya
from serve import admin, host_copies, model_host, models

# (these start stub engines: a hold on this machine's cards is not theirs - tools/card_hold.py)
os.environ["SAGUARO_HOLD_DIR"] = os.path.join(tempfile.gettempdir(), f"no-holds-{os.getpid()}")

BOTH = ("glimmer", "nemochonk")
DRAFTER = {"glimmer": ("dflash2", 15), "nemochonk": ("mtp", 3)}


def gguf(path: Path, arch: str, context: int):
    """A GGUF header alone: its architecture and trained context."""
    def text(s):
        return struct.pack("<Q", len(s)) + s.encode()
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + text("general.architecture") + struct.pack("<I", 8) +
                     text(arch) + text(f"{arch}.context_length") + struct.pack("<II", 4, context))


class Base(HS.HostStartTests):
    """The start tests' own setup and writer (their tests are not run again here)."""
    def read(self, path):
        return json.loads(path.read_text(encoding="utf-8"))

    def stale(self, which, cards=(1,)):
        """As 1.4.1's setup wrote it: the machine's card numbers in "devices" too."""
        path = self.written(which, cards)
        cfg = self.read(path)
        cfg["devices"] = list(cards)
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return path

    def svc(self, **kw):
        return SimpleNamespace(models_root=lambda: self.root, _model_path=lambda n: self.root / n, _is_running=lambda p: False,
                               _restart_busy=lambda: None, _restart_into=lambda p, why: self.restarted.append((p.name, why)),
                               restarted=None, **kw)


for _name in [n for n in dir(HS.HostStartTests) if n.startswith("test_")]:
    setattr(Base, _name, None)


class ModelsPage(Base):
    def test_both_are_listed_as_good_and_named(self):
        for which in BOTH:
            with self.subTest(model=which):
                path = self.written(which, (2, 3))
                gguf(self.root / which / "m-00001-of-00002.gguf", "m", 1048576)
                gguf(self.root / which / "draft.gguf", "d", 4096)       # (the drafter's is not the model's)
                m = models.describe(path, None)
                self.assertEqual((m["ok"], m["missing"]), (True, None))
                self.assertEqual(m["folder"], str(self.root / which))
                self.assertGreater(m["size"], 0)
                s = m["settings"]
                self.assertEqual((s["context"], s["parallel"], s["gpus"], s["draft"]),
                                 (262144, 2, [2, 3], DRAFTER[which][0]))
                self.assertEqual((m["context_range"]["max"], m["context_range"]["trained"]), (1048576, 1048576))
                self.assertIn(1048576, m["contexts"])
                self.assertEqual(m["command"]["args"], model_host.host_args(self.read(path))[1:])

    def test_a_missing_file_is_said(self):
        for which in BOTH:
            path = self.written(which)
            for name in ("m-00002-of-00002.gguf", "draft.gguf"):
                with self.subTest(model=which, file=name):
                    f = self.root / which / name
                    f.unlink()
                    self.assertIn(name, models.describe(path, None)["missing"])
                    f.touch()

    def test_switch(self):
        for which in BOTH:
            with self.subTest(model=which), patch("serve.driver.settings_gate"), patch("serve.driver.hold_gate"), \
                    patch.dict(os.environ, SAGUARO_RESTART_ON_UPDATE="1"):
                self.restarted = []
                path = self.written(which)
                out = admin.switch_model(self.svc(), path.name)
                self.assertEqual((out["to"], out["restarts"]), (path.name, True))
                self.assertEqual(self.restarted, [(path.name, "switch")])

    def test_settings_go_into_the_hosts_keys(self):
        for which in BOTH:
            with self.subTest(model=which):
                path = self.written(which, (0, 1))
                out = models.save(path, {**models.shown_settings(self.read(path)), "context": 131072, "parallel": 4,
                                         "gpus": [3], "draft": "none"})
                cfg = self.read(path)
                self.assertTrue(out["changed"])
                self.assertNotIn("args", cfg)
                self.assertEqual([cfg[k] for k in ("max_context", "parallel", "gpu", "devices", "draft")],
                                 [131072, 4, [3], [0], 0])
                m = models.describe(path, None)
                self.assertTrue(models.save(path, {**m["setup"]})["changed"])           # (Reset)
                cfg = self.read(path)
                self.assertEqual([cfg[k] for k in ("max_context", "parallel", "gpu", "devices", "draft")],
                                 [262144, 2, [0, 1], [0, 1], DRAFTER[which][1]])

    def test_only_the_context_changed_is_a_restart(self):
        for which in BOTH:
            path = self.written(which)
            self.assertTrue(models.save(path, {"context": 65536})["changed"])

    def test_what_1_4_2_left_in_the_config(self):
        """Its page wrote an "args" the host never read, and kept GLM's settings as what the setup wrote."""
        for which in BOTH:
            with self.subTest(model=which):
                path = self.written(which)
                cfg = self.read(path)
                cfg["args"] = ["--max-context", "131072"]
                cfg["installer"]["as_set_up"] = {"context": 32768, "expert_cache": None, "draft": "mtp", "gpus": [0, 1]}
                path.write_text(json.dumps(cfg), encoding="utf-8")
                m = models.describe(path, None)
                self.assertEqual((m["settings"]["context"], m["setup"]["context"]), (262144, 262144))
                models.save(path, {"context": 65536})
                cfg = self.read(path)
                self.assertNotIn("args", cfg)
                self.assertEqual(cfg["installer"]["as_set_up"]["context"], 262144)

    def test_refused_settings(self):
        for which in BOTH:
            cfg = self.read(self.written(which))
            for bad in ({"parallel": 0}, {"draft": "dspark"}, {"images": True}, {"gpus": []}, {"expert_cache": 4}):
                with self.subTest(model=which, settings=bad), self.assertRaises(ValueError):
                    models.apply(cfg, bad)
            with self.assertRaises(ValueError):
                models.apply({**cfg, "copies": [[0], [1]]}, {"gpus": [0]})

    def test_no_turbo(self):
        for which in BOTH:
            path = self.written(which)
            self.assertIs(models.turbo_info(self.read(path)).get("supported"), False)
            with self.assertRaisesRegex(ValueError, "Glimmer" if which == "glimmer" else "NemoChonk"):
                models.turbo_enable(path)
            self.assertNotIn("args", self.read(path))

    def test_delete_takes_its_files_and_no_other_models(self):
        for which in BOTH:
            with self.subTest(model=which):
                path = self.written(which)
                plan = models.delete_plan(self.root, path)
                self.assertTrue(plan["ok"], plan["why"])
                # (delete_plan resolves its paths - on a Mac /var and /private/var are one folder under two names -
                #  so the comparison resolves both sides: the real paths, not the spellings)
                self.assertEqual([(str(Path(i["path"]).resolve()), i["what"]) for i in plan["items"]],
                                 [(str((self.root / which).resolve()), "folder")])
                other = self.root / f"saguaro-other-{which}.json"          # (a second config on the same files)
                cfg = self.read(path)
                other.write_text(json.dumps({**cfg, "installer": {}}), encoding="utf-8")
                self.assertEqual(models.delete_plan(self.root, path)["items"], [])
                other.unlink()
                cfg["installer"]["models_dir"] = str(self.root / "elsewhere")      # (files of the user's own)
                path.write_text(json.dumps(cfg), encoding="utf-8")
                plan = models.delete_plan(self.root, path)
                self.assertEqual((plan["items"], len(plan["kept"])), ([], 1))


class ContextSlider(Base):
    def engine(self, cfg):
        """The host's driver without its process: what each start would run."""
        starts = self.starts = []

        class Engine(model_host.ModelHostEngine):
            def _start(self):
                starts.append(self.args[self.args.index("--max-context") + 1])
                self.max_context, self.proc = int(starts[-1]), SimpleNamespace(poll=lambda: None)

            def alive(self):
                return self.proc is not None

            def close(self):
                self.proc = None
        return Engine

    def slide(self, path, engine, n):
        svc = SimpleNamespace(engine=engine, config_path=str(path), restart_engine=lambda: engine.restart())
        admin._restart_with(svc, n)
        admin._save_context(svc, n)

    def test_it_starts_the_engine_again_with_it(self):
        for which in BOTH:
            with self.subTest(model=which):
                path = self.written(which)
                e = self.engine(None)(self.read(path))
                self.slide(path, e, 131072)
                self.assertEqual((self.starts, e.max_context), (["262144", "131072"], 131072))
                cfg = self.read(path)
                self.assertEqual(cfg["max_context"], 131072)
                self.assertNotIn("args", cfg)
                self.assertEqual(cfg["installer"]["as_set_up"]["context"], 262144)
                self.assertEqual(self.start(path)[2]["context"], 131072)

    def test_with_copies(self):
        path = self.written("glimmer")
        make = self.engine(None)
        with contextlib.redirect_stdout(io.StringIO()):
            e = host_copies.HostCopies({**self.read(path), "copies": [[0], [1]]}, gpus=[0, 1], make=self.quiet(make))
            self.slide(path, e, 65536)
        self.assertEqual(sorted(self.starts), ["262144", "262144", "65536", "65536"])

    @staticmethod
    def quiet(make):
        class Copy(make):
            info, multi = {}, 1

            def exit_code(self):
                return None
        return Copy


class Cards(Base):
    def test_a_start_on_other_cards(self):
        """--gpu over a config of 1.4.1's: the engine gets the card asked for, as it numbers it."""
        out = self.root / "ran.json"
        self.exe.write_text(textwrap.dedent(f"""\
            #!{sys.executable}
            import json, os, sys
            if "--serve" in sys.argv:
                json.dump([sys.argv, os.environ.get("CUDA_VISIBLE_DEVICES")], open({str(out)!r}, "w"))
            sys.exit(3)
            """))
        self.exe.chmod(0o755)
        for which, cards, gpu, want in (("glimmer", (1,), "0", "0"), ("nemochonk", (1,), "0", "0"),
                                        ("glimmer", (2, 3), "0,1", "0,1"), ("nemochonk", (0, 1), "3", "0"),
                                        ("glimmer", (2, 3), None, "0,1")):
            with self.subTest(model=which, cards=cards, gpu=gpu):
                path = self.stale(which, cards)
                cfg = {**self.read(path), "tokenizer": "bytes"}
                path.write_text(json.dumps(cfg), encoding="utf-8")
                out.unlink(missing_ok=True)
                with socket.socket() as s:
                    s.bind(("127.0.0.1", 0))
                    port = s.getsockname()[1]
                r = subprocess.run([sys.executable, str(ROOT / "serve" / "server.py"), "--config", str(path), "--port",
                                    str(port), "--exit-on-fail", *(["--gpu", gpu] if gpu else [])],
                                   capture_output=True, text=True, timeout=120)
                self.assertTrue(out.exists(), r.stdout + r.stderr)
                argv, visible = json.loads(out.read_text())
                self.assertEqual((argv[argv.index("--devices") + 1], visible), (want, gpu or ",".join(map(str, cards))))

    def test_devices_as_the_engine_numbers_them(self):
        for gpu, devs, want in ((1, [1], [0]), (1, 1, [0]), ("2,3", [2, 3], [0, 1]), ([2, 3], [3], [1]), ([0, 2], [0, 2], [0, 1]),
                                ([1, 0], [1, 0], [1, 0]), ([4, 5], [1], [1]), ([4], [7], [7]), (None, [1], [1]),
                                ([1], None, None)):
            with self.subTest(gpu=gpu, devices=devs):
                self.assertEqual(model_host.seen_devices({"gpu": gpu, "devices": devs}), want)

    def test_what_belongs_to_the_cards_follows_them(self):
        import config_values as CV
        four = {"engine": "model-host", "gpu": [0, 1, 2, 3], "devices": [0, 1, 2, 3], "numa": [0, 0, 1, 1],
                "p2p": [[0, 1], [2, 3]], "copies": [[0, 1], [2, 3]]}
        c = dict(four)
        self.assertEqual(CV.set_gpus(c, "0,1,2,3"), [])
        self.assertEqual({**c, "gpu": four["gpu"]}, four)
        self.assertEqual(CV.set_gpus(c, [2, 3]), ["copies"])
        self.assertEqual((c["devices"], c["numa"], c["p2p"]), ([0, 1], [1, 1], [[0, 1]]))
        self.assertEqual(CV.set_gpus(c, [0, 3]), ["numa", "p2p"])       # (card 0's are not known any more)
        self.assertNotIn("numa", c)
        old = {"exe": "saguaro-qfn", "gpu": 1, "args": []}
        CV.set_gpus(old, "0,1")
        self.assertEqual(old, {"exe": "saguaro-qfn", "gpu": "0,1", "args": []})

    def test_copies_of_a_config_from_1_4_1(self):
        for which in BOTH:
            cfg = {**self.read(self.stale(which, (0, 2))), "copies": [[0], [1]]}
            got = host_copies.copy_configs(cfg, [0, 2])
            self.assertEqual([(c["gpu"], c["devices"]) for c in got], [([0], [0]), ([2], [0])])


FAKE_PLAN = """\
#!{python}
import json, os, sys
a = sys.argv
cfg = json.load(open(a[a.index("--settings-file") + 1]))
devs = [int(x) for x in a[a.index("--devices") + 1].split(",")] if "--devices" in a else cfg["devices"]
seen = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
if max(devs) >= len(seen):
    print(json.dumps({{"valid": False, "devices": []}}))
else:
    print(json.dumps({{"valid": True, "cards": [int(seen[d]) for d in devs]}}))
"""


class Update(Base):
    def test_the_plan_check_asks_for_the_cards_the_start_uses(self):
        self.exe.write_text(FAKE_PLAN.format(python=sys.executable))
        self.exe.chmod(0o755)
        for which in BOTH:
            for cards in ((1,), (2, 3), (0, 1)):
                with self.subTest(model=which, cards=cards):
                    for write in (self.stale, self.written):
                        verdict, why = maya.plan_verdict(self.exe, write(which, cards))
                        self.assertEqual((verdict, why), ({"valid": True, "cards": list(cards)}, ""))

    def test_the_real_plan(self):
        """The same with the model host itself (its CPU build with pretend cards)."""
        exe, packs = os.environ.get("MODEL_HOST_TEST_FAKE"), {"nemochonk": os.environ.get("MODEL_HOST_TEST_FAKE_PACK"),
                                                              "glimmer": os.environ.get("MODEL_HOST_TEST_GLM_PACK")}
        if not exe or not all(packs.values()):
            self.skipTest("MODEL_HOST_TEST_FAKE, MODEL_HOST_TEST_FAKE_PACK and MODEL_HOST_TEST_GLM_PACK are not set")
        for which in BOTH:
            path = self.stale(which)
            cfg = {**self.read(path), "pack": packs[which], "max_context": 256, "draft": 0}
            cfg.pop("mtp_pack")
            path.write_text(json.dumps(cfg), encoding="utf-8")
            with self.subTest(model=which), patch.dict(os.environ, MODEL_HOST_TEST_FAKE_CARDS="1",
                                                       MODEL_HOST_TEST_FAKE_MIB="4096"):
                verdict, why = maya.plan_verdict(Path(exe), path)
                self.assertIsNotNone(verdict, why)
                self.assertTrue(verdict["valid"], verdict)

    def test_the_suggested_context_is_written_where_the_host_reads_it(self):
        for which in BOTH:
            with self.subTest(model=which), patch.object(maya, "ask", return_value="1"):
                path = self.written(which)
                got = maya.offer_invalid_plan(path, {"valid": False, "suggestions": {"max_context": 65536}})
                cfg = self.read(path)
                self.assertEqual((got, cfg["max_context"]), ("write", 65536))
                self.assertNotIn("args", cfg)
                self.assertEqual(maya.config_context_parallel(path), (65536, 2))


class CommandLine(Base):
    def main(self, *argv):
        out = io.StringIO()
        with patch.object(sys, "argv", ["saguaro.py", *argv]), patch.object(maya, "start", return_value=0) as start, \
                patch.object(maya, "migrate_config_names", return_value=[]), \
                patch.object(maya, "settings_refusal", return_value=None), contextlib.redirect_stdout(out):
            code = maya.main()
        return code, start, out.getvalue()

    def test_a_start_with_the_hosts_answers_at_once(self):
        for which in BOTH:
            with self.subTest(model=which):
                code, start, _ = self.main("--config", str(self.written(which)), "--parallel", "12", "--yes")
                self.assertEqual((code, self.failed, start.call_count), (0, [], 1))

    def test_vram_reserve_leaves_the_config_as_it_is(self):
        for which in BOTH:
            path = self.written(which)
            before = self.read(path)
            self.main("--config", str(path), "--vram-reserve-mib", "900", "--yes")
            self.assertEqual(self.read(path), before)

    def test_no_measurement_that_belongs_to_another_engine(self):
        for which in BOTH:
            path = self.written(which)
            with self.subTest(model=which), patch.object(maya, "busy_gpus", side_effect=AssertionError("measured")), \
                    patch.object(maya, "warn") as warn:
                self.assertFalse(maya.calibrate_config(path))
                self.assertFalse(maya.speed_calibration(path))
                self.assertEqual(warn.call_count, 0)
            self.failed.clear()
            with self.assertRaises(SystemExit):
                maya.bench(path, "x")
            self.assertIn("--bench does not measure", self.failed[0])

    def test_the_family_of_a_config_without_the_setups_record(self):
        for which, fam in (("glimmer", "glimmer"), ("nemochonk", "mistral5")):
            cfg = self.read(self.written(which))
            cfg.pop("installer")
            self.assertEqual(maya.config_family(cfg), fam)


class Tools(Base):
    def test_mem_vs_ctx_and_the_card_tests_copies(self):
        import mem_vs_ctx
        sys.path.insert(0, str(ROOT / "tools" / "card_tests"))
        import cardrun
        for which in BOTH:
            with self.subTest(model=which):
                cfg = {**self.read(self.written(which)), "session_dir": "/live/sessions"}
                run = mem_vs_ctx.run_config(cfg, self.root / "run", 32768)
                self.assertEqual((run["max_context"], run["session_dir"]), (32768, str(self.root / "run" / "sessions")))
                self.assertNotIn("args", run)
                run = cardrun.test_config(cfg, self.root / "run", 9001)
                self.assertEqual(run["session_dir"], str((self.root / "run").resolve() / "sessions"))
                cardrun.raise_context(run, 1048576)
                self.assertEqual(run["max_context"], 1048576)
                self.assertNotIn("args", run)

    def test_the_gates_derived_config(self):
        import release_gate
        for which in BOTH:
            path = self.written(which)
            with self.subTest(model=which), patch.object(release_gate, "overalloc_advice", return_value={"total": 200000}):
                out = release_gate.derive_longctx_config(path, None, self.root / "out.json")
                cfg = self.read(Path(out))
                self.assertEqual(cfg["max_context"], 100000)
                self.assertNotIn("args", cfg)

    def test_the_long_context_check(self):
        sys.path.insert(0, str(ROOT / "tools" / "qwen4"))
        import long_ctx_check as LCC
        for which in BOTH:
            path = self.written(which)
            with self.subTest(model=which):
                cfg, note = LCC.copied_config(self.read(path), maya.config_family(self.read(path)), self.root / "w", 9001)
                self.assertEqual((cfg["session_dir"], note), (str(self.root / "w" / "sessions"), None))
                self.assertEqual(LCC.configured_context(cfg), 262144)
                for tool in ("long_ctx_check.py", "prepare_long_session.py"):
                    r = subprocess.run([sys.executable, str(ROOT / "tools" / "qwen4" / tool), "--config", str(path), "--work",
                                        str(self.root / f"work-{which}-{tool}"), "--root", str(ROOT), "--dry-run"],
                                       capture_output=True, text=True, timeout=60)
                    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_ram_growth_reads_the_hosts_context(self):
        import ram_growth
        for which in BOTH:
            path = self.written(which)
            a = SimpleNamespace(config=str(path), port=1, wait_s=1, answers=1, seed=0, timeout=1)
            with self.subTest(model=which), patch.object(ram_growth, "wait_model", return_value=True), \
                    patch.object(ram_growth.sys, "platform", "linux"), \
                    patch.object(ram_growth, "run_load", return_value=["stop here"]) as load, \
                    contextlib.redirect_stdout(io.StringIO()):
                ram_growth.run(a)
                self.assertEqual(load.call_args[0][2:4], (2, 262144))

    def test_the_copies_proposal_uses_the_engines_numbers(self):
        import copies_plan
        path = self.stale("glimmer", (2, 3))
        with patch.object(copies_plan, "host_fits", return_value=lambda g, n: (True, "")) as fits, \
                patch.object(maya, "p2p_pairs", return_value={}) as p2p, \
                patch.object(sys, "argv", ["copies_plan.py", "--config", str(path)]), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            copies_plan.main()
        self.assertEqual(fits.call_args[0][1], [0, 1])
        self.assertEqual(p2p.call_args[0][0], [2, 3])
        self.assertEqual(json.loads(out.getvalue().splitlines()[-1])["copies"], [[0], [1]])


if __name__ == "__main__":
    unittest.main()
