#!/usr/bin/env python3
"""tools/card_tests/rc2_window/plan_before_after.py - the window's expected minutes BEFORE (the
rc2-window-scripts executor: one load per measurement) and AFTER (this tree's: one load several
measurements, the default arm shared), on the same cost model.  The "before" column is the load list the
pre-change steps.py started, counted from its own loops; the "after" column is loads.py's plan for the
shipped tables and 11 offered files.  The probe files it needs (tiny stand-ins for the offered GGUFs and
the two run configs) are written under scratch/planprobe/ - gitignored, never committed.

    python3 tools/card_tests/rc2_window/plan_before_after.py   # prints both plans and the totals
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "card_tests"))
sys.path.insert(0, str(ROOT / "tools" / "card_tests" / "rc2_window"))
import loads as L  # noqa: E402

PROBE = ROOT / "scratch" / "planprobe"
NC_FILES = [f"nc{i}.gguf" for i in range(1, 6)]
GL_FILES = [f"gl{i}.gguf" for i in range(1, 7)]


def old_loads(a, cost) -> list:
    """The load list the pre-change steps.py started, one load per measurement (steps.py at 14d5ff2e13):
    files-load one per offered file; switches one per side per round; layouts one per arm per chat count;
    glimmer one per verify row, plus the two identity loads and the two chat loads."""
    out = []
    for model, paths in (("nc", NC_FILES), ("gl", GL_FILES)):
        for f in paths:
            out.append((f"files/{model}/{Path(f).stem}", cost["load_file_min"]
                        + a.answer_tokens / 512 * cost["answer_min_512"]))
    for sw in json.loads((ROOT / "tools/card_tests/rc2_window/switches.json").read_text()):
        for _ in range(a.measure_rounds):
            for side in ("off", "on"):
                out.append((f"switches/{sw['item']}/{side}",
                            (cost["load_nc_min"] if sw["model"] == "nc" else cost["load_gl_min"])
                            + a.measure_tokens / 512 * cost["answer_min_512"]))
    for arm in json.loads((ROOT / "tools/card_tests/rc2_window/layouts.json").read_text()):
        for n in arm.get("chats") or [1]:
            out.append((f"layouts/{arm['name']}/chats{n}",
                        cost["load_nc_min"] + a.chat_tokens / 512 * cost["answer_min_512"]
                        * (cost["two_chat"] if n >= 2 else 1.0)))
    for rows in (4, 8, 16):
        out.append((f"glimmer/verify{rows}", cost["load_gl_min"] + a.verify_tokens / 512 * cost["answer_min_512"]))
    for what in ("undrafted", "drafted", "chats1"):
        out.append((f"glimmer/{what}", cost["load_gl_min"] + a.verify_tokens / 512 * cost["answer_min_512"]))
    out.append(("glimmer/chats2", cost["load_gl_min"] + a.chat_tokens / 512 * cost["answer_min_512"]
                * cost["two_chat"]))
    return out


def args_for() -> argparse.Namespace:
    ns = argparse.Namespace(
        nc_config=str(PROBE / "nc.json"), gl_config=str(PROBE / "gl.json"),
        nc_files=[str(PROBE / f) for f in NC_FILES],
        gl_files=[str(PROBE / f) for f in GL_FILES],
        cards="0,1,2,3", steps="1,2,3,4,5",
        switches=str(ROOT / "tools/card_tests/rc2_window/switches.json"),
        layouts=str(ROOT / "tools/card_tests/rc2_window/layouts.json"),
        model_flag="--model", answer_tokens=64, measure_tokens=512, measure_rounds=3, chat_tokens=256,
        verify_tokens=256, verify_rows="4,8,16", rows_offset=1, draft_width=15, plan_minutes=[],
        card_mem_gb=15.5, pair_fit_gb=None)
    PROBE.mkdir(parents=True, exist_ok=True)
    for name in ("nc.json", "gl.json"):                # the two run configs, as tiny stand-ins
        (PROBE / name).write_text(json.dumps({"exe": "saguaro-model-fake",
                                              "args": ["--serve", "--model", "p.gguf"]}))
    for f in NC_FILES + GL_FILES:                      # 28 GB a file, as the offered GGUFs are
        (PROBE / f).write_bytes(b"\0" * 1024)
    return ns


def main() -> int:
    a = args_for()
    cost = L.cost_of(a)
    before = old_loads(a, cost)
    after = L.plan_for(a)
    print(f"{'BEFORE (one load per measurement)':<44} {len(before):3d} loads  "
          f"{sum(m for _, m in before) / 60:5.2f} h  (+ the device-parity ctests)")
    print(f"{'AFTER (one load, several measurements)':<44} {len(after):3d} loads  "
          f"{sum(L.load_min(l, cost) for l in after) / 60:5.2f} h  (+ the device-parity ctests)")
    print()
    print(L.render_plan(a, after, cost))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())