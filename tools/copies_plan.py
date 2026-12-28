#!/usr/bin/env python3
"""tools/copies_plan.py - one engine over all cards, or a copy per card group ("copies", serve/host_copies.py)?

A proposal with its numbers, nothing more: setup does not call it and no default follows it yet.

The rule: the smallest card groups in which one chat is still as fast as on all cards - the cards that read each
other's memory directly (a split over such a link gains; over the host bridge it does not: Glimmer writes a lone chat
at ~42 tok/s on two linked cards and on four) - as long as the host's own planner (--plan) says every group holds the
model and the whole K/V of CHATS conversations of TOKENS each, with as much of the model on its cards as one engine over
all of them has there (a group that would compute a part on the CPU, or keep fewer experts in VRAM, is too small).  A group too small is joined with its neighbour (the same
socket first).  One group left: one engine, as today.  Then several chats share nothing but the host's RAM: 4 chats
75 -> 142 tok/s and 8 chats 104 -> 157 on 4 cards (bench/gl-speed1/twin1).

    python tools/copies_plan.py --config saguaro-<model>.json [--chats 4] [--tokens 32768]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_values as CV  # noqa: E402

CHATS, TOKENS = 4, 32768        # a group's floor: what a copy must hold at once in its cards' memory


def linked(cards: list, links: set) -> list:
    """The cards in groups that are joined by direct links (`links`: {(a, b)}), in the order given."""
    out = []
    for c in cards:
        near = [g for g in out if any((a, c) in links or (c, a) in links for a in g)]
        out = [g for g in out if g not in near] + [sorted((x for g in near for x in g), key=cards.index) + [c]]
    return sorted(out, key=lambda g: cards.index(g[0]))


def joined(groups: list, node: dict) -> list:
    """Neighbours two by two, a socket's own first."""
    left = sorted(groups, key=lambda g: node.get(g[0], 0))
    return [left[i] + (left[i + 1] if i + 1 < len(left) else []) for i in range(0, len(left), 2)]


def propose(cards: list, links: set, node: dict, fits) -> tuple:
    """(the groups, why): `fits(group, copies)` -> (bool, a line with its numbers)."""
    groups, said = linked(cards, links), []
    while len(groups) > 1:
        got = [fits(g, len(groups)) for g in groups]
        said += [f"{len(groups)} copies, cards {g}: {line}" for g, (_, line) in zip(groups, got)]
        if all(ok for ok, _ in got):
            return groups, said
        groups = joined(groups, node)
    return groups, said + ["one engine over all cards"]


def on_cards(p: dict) -> int:
    """The model's bytes a plan has in VRAM: what must be there, and the experts that fit."""
    return p["pools"]["weights_must_bytes"] + p["experts"]["vram_bytes"]


def verdict(p: dict, whole: dict, chats: int, tokens: int) -> tuple:
    """A group's plan against the one over all cards."""
    need = " + ".join(f"{d['need_bytes'] / 2**30:.1f}" for d in p["devices"])
    have = " + ".join(f"{d['have_bytes'] / 2**30:.1f}" for d in p["devices"])
    a, b = on_cards(p), on_cards(whole)
    less = a < 0.98 * b                     # (tensor-parallel members keep a little twice: never exactly equal)
    return bool(p["valid"]) and not less, (
        f"{'holds' if p['valid'] else 'does not hold'} {chats} chats of {tokens} tokens (needs {need} of {have} GiB)"
        + (f", but only {a / 2**30:.1f} of the model's {b / 2**30:.1f} GiB on its cards" if less else ""))


def host_fits(cfg: dict, cards: list, chats: int, tokens: int, env: dict):
    """The model host's --plan for a group (a device build: it reads the cards' memory and allocates nothing)."""
    from serve.model_host import host_args

    def plan(group, copies):
        c = {k: v for k, v in cfg.items() if k not in ("copies", "session_dir", "p2p", "numa")}
        c.update(devices=group, parallel=chats, max_context=tokens, copy_count=copies)
        r = subprocess.run([a for a in host_args(c) if a != "--serve"] + ["--plan"], capture_output=True, text=True, env=env)
        try:
            return json.loads(r.stdout.strip().splitlines()[-1]), ""
        except (ValueError, IndexError):
            return None, " ".join((r.stderr.strip().splitlines() or ["the host said nothing"])[-1].split())
    whole, why = plan(cards, 1)
    if whole is None:
        raise SystemExit(f"no plan for all cards: {why}")

    def fits(group, copies):
        p, err = plan(group, copies)
        return verdict(p, whole, chats, tokens) if p else (False, err)
    return fits


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--chats", type=int, default=CHATS)
    ap.add_argument("--tokens", type=int, default=TOKENS)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    import saguaro
    gpus = CV.gpu_list(cfg)
    cards = CV.seen_devices(cfg) or list(range(max(1, len(gpus))))      # (as the engine numbers them)
    real = {d: gpus[d] if max(cards) < len(gpus) else d for d in cards}
    env = dict(os.environ)
    if gpus:
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)))
    if cfg.get("lib_dirs"):
        env["LD_LIBRARY_PATH"] = os.pathsep.join([*map(str, cfg["lib_dirs"]), env.get("LD_LIBRARY_PATH", "")])
    if cfg.get("p2p") is not None:
        links = {tuple(p) for p in cfg["p2p"]}
    else:
        ok = saguaro.p2p_pairs(list(real.values()))
        links = {(x, y) for x in cards for y in cards if ok.get(f"{real[x]}-{real[y]}") == "OK"}
    node = dict(zip(cards, cfg.get("numa") or []))
    groups, said = propose(cards, links, node, host_fits(cfg, cards, a.chats, a.tokens, env))
    print("\n".join(said))
    print(json.dumps({"copies": groups if len(groups) > 1 else None}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
