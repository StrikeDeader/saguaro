"""GitHub #38: a damaged record in the browser's chat database must not stop the page's start.  The page's own modules
in Node, as serve.test_dashboard runs them, over an IndexedDB that returns the rows given."""

import json
import shutil
import urllib.request
import unittest
from pathlib import Path

from serve import server, test_dashboard
from serve.test_qwen4_frontend import service

DB = """
let rows = [], fails = false;
globalThis.indexedDB = {open: () => { const r = {}; queueMicrotask(() => {
  if (fails) { r.error = new Error("no database"); return r.onerror(); }
  r.result = {transaction: () => { const t = {objectStore: () => new Proxy({}, {get: (_, k) => () =>
    ({result: k === "getAll" ? rows : undefined})})}; queueMicrotask(() => t.oncomplete()); return t; }};
  r.onsuccess(); }); return r; }};
const ch = await import(web + "/chats.js"), S = st.S;
const load = async (r) => { rows = r; S.toasts = []; await ch.loadChats();
  return {ids: S.chats.map((c) => c.id), current: Array.isArray(S.current.messages),
          said: JSON.stringify(S.toasts || []).includes("could not be read")}; };
const chat = (id, updated) => ({id, updated, messages: [{role: "user", content: "hi " + id}]});
"""


@unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
class DamagedChats(unittest.TestCase):
    node = test_dashboard.PageLogic.node

    def test_damaged_records_are_skipped(self):
        got = self.node(DB + """
console.log(JSON.stringify([await load([chat("a", 1), null, chat("b", 2)]), await load([chat("a", 1)]),
  await load([null, 7, "x", {id: "c"}, {messages: []}, {id: "d", updated: 3, messages: [null, {role: "user", content: "q"}]}]),
  await load([null])]));""")
        self.assertEqual(got[0], {"ids": ["b", "a"], "current": True, "said": True})
        self.assertEqual(got[1], {"ids": ["a"], "current": True, "said": False})
        self.assertEqual(got[2]["ids"], ["d"])
        self.assertEqual(got[3], {"ids": [], "current": True, "said": True})

    def test_no_database(self):
        self.assertEqual(self.node(DB + "fails = true; console.log(JSON.stringify(await load([])));"),
                         {"ids": [], "current": True, "said": False})

    def test_boot_goes_on_without_the_chats(self):
        text = (Path(__file__).resolve().parent / "web" / "app.js").read_text(encoding="utf-8")
        self.assertRegex(text, r"loadChats\(\)\.catch\(")   # (before /health is applied and the tools load)


class Qwen4Level(unittest.TestCase):
    def test_health_names_the_level_the_model_runs_at(self):
        svc, _, _ = service("x")
        httpd = server.serve(svc, port=0)
        try:
            for given, shown in (("xhigh", "xhigh"), ("max", "xhigh"), ("high", "high"), ("medium", "high"), ("low", "low")):
                svc.default_effort = given
                with urllib.request.urlopen(f"http://127.0.0.1:{httpd.server_address[1]}/health", timeout=30) as r:
                    self.assertEqual(json.loads(r.read())["defaults"]["reasoning_effort"], shown, given)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
