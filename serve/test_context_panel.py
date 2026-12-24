"""serve/test_context_panel.py - the Monitor's Context panel as the ENGINE's context (PLAN-context-panel): every chat
in a slot of its positions, split VRAM / RAM / PARKED / FREE, against the binding capacity (positional
max_context x slots, or the engine's live K/V budgets over kv_bytes_token) - all against fake engines that print the
VRAM lines with the new fields.  PLAN-context-panel-idle: only what the engine holds now counts (an idle row is
parked or on disk, never in Used), the parked positions are the engine's own parked_tok= figure, and used + parked
never exceed the engine's reported kv + kv_ram.  PLAN-context-panel-held: an idle row the engine still holds (its
turn ended, its slot not given back) counts like an active row, and the released rows say where their context sits
now.  No GPU, no pack.

    python -m unittest serve.test_context_panel -v
"""
from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import gpu_map  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Conversation, Service, StrataEngine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KBT = 12672        # a position's K/V bytes, QFN Q8's own figure (12 QSA layers x 1056 B)
CTX = 1048576      # 1M positions a slot
GIB = 1 << 30      # (the host-RAM figures: the engine's headroom and its pinned K/V are counted in GiB)


def vram_line(dev=0, kv_room=9_000_000_000_000, kv_ram_room=0, parked=0, kv=8_000_000_000,
              kv_ram=0, parked_tok=None, parked_n=None, park_budget=None):
    """A `VRAM dev=...` line as the four engines re-print them with the K/V budget fields appended (PLAN-context-panel);
    kv_ram the streamed host copies and parked_tok the parked conversations' positions (PLAN-context-panel-idle -
    QFN reports it, the other engines do not: absent then, and the panel claims no positions)."""
    extra = "".join(f" {k}={v}" for k, v in (("parked_tok", parked_tok), ("parked_n", parked_n),
                                             ("park_budget", park_budget)) if v is not None)
    return (f"VRAM dev={dev} pci=0000:0{dev + 1}:00.0 total=25296896000 free=751828992 weights=6678575104 "
            f"kv={kv} kv_ram={kv_ram} act=107374182 drafter=0 window=0 pool=15536793108 tail=0 borrow=0 vision=0 "
            f"slots=1231 ctx={CTX} layers=0-45 kv_room={kv_room} kv_ram_room={kv_ram_room} parked={parked}{extra}")


class FakeEngine:
    """An engine as the server sees it: its INFO facts, its VRAM lines, its chat slots."""

    def __init__(self, max_context=CTX, info=None, vram=None, multi=0, batch=0, session_dir=None):
        self.max_context = max_context
        self.info = info if info is not None else {"kv_bytes_token": KBT, "kv_resident": 0}
        self.vram = vram if vram is not None else [gpu_map.parse(vram_line())]
        self.multi, self.batch = multi, batch
        self.session_dir = session_dir            # (PLAN-context-panel-held: the engine's session folder, None: none)
        self.proc = SimpleNamespace(pid=4242)
        self.progress = None
        self.stat = None


class HoldingEngine(FakeEngine):
    """PLAN-context-panel-held: an engine that says which conversations it still holds (QFN's driver: its slots'
    held conversations, given back on the engine's BIDLE).  `holds`: the conversation ids it holds now."""

    def __init__(self, holds=(), **kw):
        super().__init__(**kw)
        self.holds = set(holds)

    def holds_conversation(self, conv_id):
        return conv_id in self.holds


class NamingEngine(HoldingEngine):
    """PLAN-context-panel-held: an engine that also names a released conversation's session file - the hook the
    per-row page-cache measure keys on.  `files`: conversation id -> path."""

    def __init__(self, files=None, **kw):
        super().__init__(**kw)
        self.files = files or {}

    def conversation_session_file(self, conv_id):
        return self.files.get(conv_id)


def service(engine):
    tok = ByteTokenizer()
    return Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))


class Lines(unittest.TestCase):
    """The VRAM line's new fields reach the server: parse, and the split parts of a card merged."""

    def test_parse_carries_the_budget_fields(self):
        r = gpu_map.parse(vram_line(kv_room=40 * KBT, kv_ram_room=9 * KBT, parked=3 * KBT))
        self.assertEqual((r["kv_room"], r["kv_ram_room"], r["parked"]), (40 * KBT, 9 * KBT, 3 * KBT))

    def test_merge_adds_kv_room_and_keeps_the_engine_wide_figure(self):
        a = {"dev": 0, "kv_room": 10, "kv_ram_room": 5, "parked": 100, "free": 9}
        b = {"dev": 0, "kv_room": 20, "kv_ram_room": 7, "parked": 100, "free": 7}
        (m,) = gpu_map.merge([a, b])
        self.assertEqual(m["kv_room"], 30)               # (two split parts of one card add up)
        self.assertEqual(m["kv_ram_room"], 7)            # (the engine's own figure: the biggest part's, never a sum)
        self.assertEqual(m["parked"], 100)

    def test_a_re_printed_line_moves_the_panel(self):
        """PLAN-vram-live: the engine re-prints a card's line when a park happened; the panel follows it."""
        eng = FakeEngine(vram=[])
        svc = service(eng)
        self.assertIsNone(svc._engine_context([]))
        StrataEngine._vram_line(eng, vram_line(parked=0))
        self.assertEqual(svc._engine_context([])["parked"]["bytes"], 0)
        StrataEngine._vram_line(eng, vram_line(parked=10 * KBT, parked_tok=9))
        self.assertEqual(svc._engine_context([])["parked"], {"bytes": 10 * KBT, "tokens": 9})


class Capacity(unittest.TestCase):
    """The bar's end: the BINDING limit, labelled with which one it is."""

    def test_positions_bind(self):
        """8 slots x 1M positions with budgets that hold far more: the positions are the limit."""
        eng = FakeEngine(multi=8, vram=[gpu_map.parse(vram_line(kv_room=1000 * CTX * KBT))])
        c = service(eng)._engine_context([])
        self.assertEqual(c["capacity"]["tokens"], 8 * CTX)
        self.assertEqual(c["capacity"]["kind"], "positional")
        self.assertEqual(c["capacity"]["slots"], 8)

    def test_batch_slots_count_as_slots(self):
        """QFN --batch 8: the batch slots are the engine's chat slots (it says batch_slots=, not READY multi=)."""
        eng = FakeEngine(batch=8, vram=[gpu_map.parse(vram_line(kv_room=1000 * CTX * KBT))])
        self.assertEqual(service(eng)._engine_context([])["capacity"]["slots"], 8)

    def test_memory_binds_vram_only(self):
        """An engine without RAM streaming (kv_ram_room=0): the memory limit is the VRAM budget alone."""
        eng = FakeEngine(multi=8, vram=[gpu_map.parse(vram_line(kv_room=500_000 * KBT, kv_ram_room=0))])
        c = service(eng)._engine_context([])
        self.assertEqual(c["capacity"]["kind"], "memory")
        self.assertEqual(c["capacity"]["which"], "VRAM")
        self.assertEqual(c["capacity"]["tokens"], 500_000)

    def test_memory_binds_with_the_ram_budget(self):
        """Streaming engines: (VRAM K/V budget + RAM K/V budget available) / kv_bytes_token."""
        eng = FakeEngine(multi=8, vram=[gpu_map.parse(vram_line(kv_room=200_000 * KBT, kv_ram_room=300_000 * KBT))])
        c = service(eng)._engine_context([])
        self.assertEqual(c["capacity"]["kind"], "memory")
        self.assertEqual(c["capacity"]["which"], "VRAM+RAM")
        self.assertEqual(c["capacity"]["tokens"], 500_000)

    def test_memory_binds_on_ram_alone(self):
        eng = FakeEngine(multi=8, vram=[gpu_map.parse(vram_line(kv_room=0, kv_ram_room=300_000 * KBT))])
        c = service(eng)._engine_context([])
        self.assertEqual((c["capacity"]["kind"], c["capacity"]["which"]), ("memory", "RAM"))

    def test_split_parts_add_up_to_one_budget(self):
        a = vram_line(dev=0, kv_room=200_000 * KBT)
        b = vram_line(dev=1, kv_room=300_000 * KBT)
        eng = FakeEngine(multi=2, vram=[gpu_map.parse(a), gpu_map.parse(b)])
        c = service(eng)._engine_context([])
        self.assertEqual(c["capacity"]["tokens"], 500_000)
        self.assertEqual(c["capacity"]["kv_room"], 500_000 * KBT)

    def test_no_budget_lines_no_claim(self):
        """An engine printing no VRAM lines: no aggregate - the page keeps its per-request headline."""
        self.assertIsNone(service(FakeEngine(vram=[]))._engine_context([]))


class Used(unittest.TestCase):
    """The bar's start: every chat in a slot, its positions split into VRAM, RAM and what the engine parked."""

    def conv(self, used):
        return {"context_used": used}

    def test_chats_sum_and_split_on_the_window(self):
        """Two chats in a slot: each one's positions inside the VRAM window are VRAM, the rest streamed RAM."""
        eng = FakeEngine(max_context=32768, multi=2,
                         info={"kv_bytes_token": KBT, "kv_resident": 4096},
                         vram=[gpu_map.parse(vram_line(kv_room=500_000 * KBT))])
        c = service(eng)._engine_context([self.conv(6000), self.conv(2000)])
        self.assertEqual(c["used"]["tokens"], 8000)
        self.assertEqual(c["used"]["vram_tokens"], 4096 + 2000)     # (the first chat's positions past the window...)
        self.assertEqual(c["used"]["ram_tokens"], 1904)             # (...are the engine's RAM segment)
        self.assertEqual(c["used"]["vram_bytes"], 6096 * KBT)
        self.assertEqual(c["used"]["ram_bytes"], 1904 * KBT)

    def test_no_streaming_means_vram_alone(self):
        eng = FakeEngine(max_context=32768, multi=2, info={"kv_bytes_token": KBT, "kv_resident": 32768},
                         vram=[gpu_map.parse(vram_line(kv_room=500_000 * KBT))])
        c = service(eng)._engine_context([self.conv(6000)])
        self.assertEqual((c["used"]["vram_tokens"], c["used"]["ram_tokens"]), (6000, 0))

    def test_parked_sits_outside_the_slots(self):
        """Conversations the engine parked in RAM: its own bytes and positions (PLAN-context-panel-idle: never the
        bytes over kv_bytes_token), and FREE counts them off the capacity."""
        eng = FakeEngine(multi=8, info={"kv_bytes_token": KBT, "kv_resident": 0},
                         vram=[gpu_map.parse(vram_line(kv_room=1000 * CTX * KBT, parked=10_000 * KBT,
                                                       parked_tok=9_500))])
        c = service(eng)._engine_context([self.conv(5000)])
        self.assertEqual(c["parked"], {"bytes": 10_000 * KBT, "tokens": 9_500})
        self.assertEqual(c["free"], 8 * CTX - 5000 - 9_500)

    def test_parked_without_a_bytes_per_position_says_only_bytes(self):
        eng = FakeEngine(multi=8, info={"kv_bytes_token": None, "kv_resident": 0},
                         vram=[gpu_map.parse(vram_line(kv_room=0, parked=1 << 30))])
        c = service(eng)._engine_context([self.conv(5000)])
        self.assertEqual(c["parked"], {"bytes": 1 << 30})
        self.assertEqual(c["free"], 8 * CTX - 5000)                 # (no per-position figure: no positions claimed)

    def test_metrics_carries_the_context_section(self):
        eng = FakeEngine(multi=8, vram=[gpu_map.parse(vram_line(parked=KBT, parked_tok=1))])
        svc = service(eng)
        m = svc.metrics()
        json.dumps(m)
        self.assertEqual(m["context"]["capacity"]["kind"], "positional")
        self.assertEqual(m["context"]["parked"], {"bytes": KBT, "tokens": 1})
        eng.vram = []
        self.assertIsNone(service(eng).metrics()["context"])


class IdleRows(unittest.TestCase):
    """PLAN-context-panel-idle: the panel counts what the engine holds NOW.  A conversation the engine parked or
    saved on disk is not in Used (mortar 12-10: 3.73M positions shown where the engine held 690K live and one
    park), the parked positions are the engine's own figure - never the bytes over kv_bytes_token - and used +
    parked never exceed what the engine reports it holds."""

    def live(self, used):
        return {"state": "writing", "context_used": used}

    def idle(self, used):
        return {"state": "idle", "context_used": used}

    def test_the_mortar_case(self):
        """The exact case (mortar, QFN, 1 GPU, 2 slots, 1M): one running conversation and idle rows the engine
        does not hold - Used is the running one's 690K (the old sum claimed 3,729,760), and the park is the
        engine's own bytes and positions."""
        eng = FakeEngine(multi=2, info={"kv_bytes_token": KBT, "kv_resident": 0},
                         vram=[gpu_map.parse(vram_line(kv_room=1000 * CTX * KBT, kv_ram=9_500_000_000,
                                                       parked=10_658_239_596, parked_tok=758_306, parked_n=1))])
        rows = [self.live(690_000), self.idle(738_000), self.idle(758_000), self.idle(758_000),
                self.idle(784_000), self.idle(1_760)]
        c = service(eng)._engine_context(rows)
        self.assertEqual(c["used"]["tokens"], 690_000)
        self.assertEqual(c["parked"], {"bytes": 10_658_239_596, "tokens": 758_306, "conversations": 1})
        self.assertEqual(c["free"], 2 * CTX - 690_000 - 758_306)

    def test_two_slots_busy(self):
        """2 slots busy: both running conversations count, split at the VRAM window; an idle row beside them
        does not."""
        eng = FakeEngine(multi=2, info={"kv_bytes_token": KBT, "kv_resident": 4096},
                         vram=[gpu_map.parse(vram_line(kv_room=500_000 * KBT))])
        rows = [self.live(6000), {"state": "reading", "context_used": 2000}, self.idle(700_000)]
        c = service(eng)._engine_context(rows)
        self.assertEqual(c["used"]["tokens"], 8000)
        self.assertEqual((c["used"]["vram_tokens"], c["used"]["ram_tokens"]), (4096 + 2000, 1904))

    def test_parked_only(self):
        """Parked only: nothing runs - Used is 0, the park is the engine's own figures, FREE counts them off."""
        eng = FakeEngine(multi=2, info={"kv_bytes_token": KBT, "kv_resident": 0},
                         vram=[gpu_map.parse(vram_line(kv_room=1000 * CTX * KBT, parked=10_658_239_596,
                                                       parked_tok=758_306, parked_n=1))])
        c = service(eng)._engine_context([self.idle(758_306)])
        self.assertEqual(c["used"]["tokens"], 0)
        self.assertEqual(c["parked"], {"bytes": 10_658_239_596, "tokens": 758_306, "conversations": 1})
        self.assertEqual(c["free"], 2 * CTX - 758_306)

    def test_nothing_loaded(self):
        """Nothing loaded: no rows at all, and idle rows alone - both read Used 0 and the whole capacity free."""
        eng = FakeEngine(multi=2, vram=[gpu_map.parse(vram_line(kv_room=1000 * CTX * KBT))])
        svc = service(eng)
        for rows in ([], [self.idle(500_000)]):
            c = svc._engine_context(rows)
            self.assertEqual(c["used"]["tokens"], 0)
            self.assertEqual(c["free"], 2 * CTX)
            self.assertEqual(c["parked"], {"bytes": 0})

    def test_an_engine_without_ram_streaming(self):
        """An engine without RAM streaming (kv_ram_room=0, the whole context resident): Used is VRAM alone, the
        idle rows are out of it either way, and an engine that reports no parked positions claims none."""
        eng = FakeEngine(multi=2, info={"kv_bytes_token": KBT, "kv_resident": CTX},
                         vram=[gpu_map.parse(vram_line(kv_room=500_000 * KBT, kv_ram_room=0, parked=3 * KBT))])
        c = service(eng)._engine_context([self.live(6000), self.idle(9000)])
        self.assertEqual(c["used"]["tokens"], 6000)
        self.assertEqual((c["used"]["vram_tokens"], c["used"]["ram_tokens"]), (6000, 0))
        self.assertEqual(c["parked"], {"bytes": 3 * KBT})

    def test_an_engine_without_parked_tokens_claims_none(self):
        """The ADDENDUM: the parked positions are the engine's figure.  An engine that does not report parked_tok=
        shows the bytes alone - the bytes over kv_bytes_token is never the claim (it showed 1,009,302 positions
        where the engine parked 758,306), and FREE counts nothing off."""
        eng = FakeEngine(multi=2, vram=[gpu_map.parse(vram_line(kv_room=1000 * CTX * KBT,
                                                                parked=10_658_239_596))])
        c = service(eng)._engine_context([])
        self.assertEqual(c["parked"], {"bytes": 10_658_239_596})
        self.assertEqual(c["free"], 2 * CTX)

    def test_used_never_exceeds_what_the_engine_holds(self):
        """The plan's rule: used + parked may never exceed what the engine reports - its lines' kv + kv_ram.  A
        row the engine has let go is trimmed to them, so the panel never prints more than the engine says."""
        eng = FakeEngine(multi=2, info={"kv_bytes_token": KBT, "kv_resident": 0},
                         vram=[gpu_map.parse(vram_line(kv=1_000_000_000))])
        c = service(eng)._engine_context([self.live(200_000)])
        self.assertEqual(c["used"]["tokens"], 78_914)             # (1 GB / 12672 B a position, floored)
        self.assertLessEqual(c["used"]["vram_bytes"], 1_000_000_000)


class HeldIdle(unittest.TestCase):
    """PLAN-context-panel-held: a conversation still in its slot after its turn (idle, not yet released - the
    engine's BIDLE is what releases it) counts as held: in Used, split VRAM / RAM like an active row, its row's
    Cache column filled.  Only released rows are not held, and the 1.3.6 guard keeps: used + parked never exceed
    the engine's kv + kv_ram."""

    def held_idle(self, used):
        return {"state": "idle", "held": True, "context_used": used}

    def released_idle(self, used):
        return {"state": "idle", "held": False, "context_used": used}

    def streaming(self, **kw):
        return FakeEngine(max_context=32768, multi=2,
                          info={"kv_bytes_token": KBT, "kv_resident": 4096},
                          vram=[gpu_map.parse(vram_line(kv_room=500_000 * KBT))], **kw)

    def test_idle_in_slot_counts_and_splits(self):
        """The plan's example: a 176,507-token conversation idle 260 s, its turn ended but the engine still holds
        it - in Used, split at the VRAM window like an active row."""
        rows = [{"state": "writing", "held": True, "context_used": 6000}, self.held_idle(2000)]
        c = service(self.streaming())._engine_context(rows)
        self.assertEqual(c["used"]["tokens"], 8000)
        self.assertEqual((c["used"]["vram_tokens"], c["used"]["ram_tokens"]), (4096 + 2000, 1904))

    def test_a_released_idle_row_is_not_held(self):
        """The engine gave the slot back: the row is out of Used, however big its context."""
        rows = [self.released_idle(176_507), self.held_idle(2000)]
        c = service(self.streaming())._engine_context(rows)
        self.assertEqual(c["used"]["tokens"], 2000)

    def test_rows_without_the_figure_keep_the_136_reading(self):
        """An engine that reports no hold figure (every engine but QFN today): an idle row reads as 1.3.6 did -
        not held, out of Used."""
        c = service(self.streaming())._engine_context([{"state": "idle", "context_used": 176_507}])
        self.assertEqual(c["used"]["tokens"], 0)

    def test_the_guard_still_trims_the_held_idle_rows(self):
        """The 1.3.6 guard keeps with the idle rows counted: used may never claim past the engine's kv + kv_ram."""
        eng = FakeEngine(multi=2, info={"kv_bytes_token": KBT, "kv_resident": 0},
                         vram=[gpu_map.parse(vram_line(kv=1_000_000_000))])
        c = service(eng)._engine_context([self.held_idle(200_000)])
        self.assertEqual(c["used"]["tokens"], 78_914)             # (1 GB / 12672 B a position, floored)
        self.assertLessEqual(c["used"]["vram_bytes"], 1_000_000_000)

    def conv_row(self, engine, cid=7, ctx=2000):
        svc = service(engine)
        c = Conversation(cid, "openai", "hi there")
        c.ctx, c.last_active = ctx, time.time()
        svc.convs[c.key] = c
        return svc, svc._convs_list(time.time())[0]

    def test_the_convs_list_claims_the_held_idle_row(self):
        """The row's Cache column: an idle row the engine still holds carries its VRAM / RAM split, the same the
        "Now" rows give."""
        eng = HoldingEngine(holds={7}, max_context=32768, multi=2,
                            info={"kv_bytes_token": KBT, "kv_resident": 4096},
                            vram=[gpu_map.parse(vram_line(kv_room=500_000 * KBT))])
        _, row = self.conv_row(eng)
        self.assertEqual(row["state"], "idle")
        self.assertIs(row["held"], True)
        self.assertEqual(row["cache_vram_bytes"], 2000 * KBT)     # (2000 positions inside the 4096 window)
        self.assertEqual(row["cache_ram_bytes"], 0)

    def test_the_convs_list_reads_a_released_row_as_136(self):
        """The engine let the row go: no cache claim (its session summary keeps the last confirmed figures)."""
        eng = HoldingEngine(holds=(), max_context=32768, multi=2,
                            info={"kv_bytes_token": KBT, "kv_resident": 4096},
                            vram=[gpu_map.parse(vram_line(kv_room=500_000 * KBT))])
        _, row = self.conv_row(eng)
        self.assertIs(row["held"], False)
        self.assertNotIn("cache_vram_bytes", row)
        self.assertNotIn("cache_ram_bytes", row)

    def test_an_engine_without_the_figure_reads_the_idle_row_as_136(self):
        eng = FakeEngine(max_context=32768, multi=2,
                         info={"kv_bytes_token": KBT, "kv_resident": 4096},
                         vram=[gpu_map.parse(vram_line(kv_room=500_000 * KBT))])
        _, row = self.conv_row(eng)
        self.assertIsNone(row["held"])
        self.assertNotIn("cache_vram_bytes", row)
        self.assertNotIn("cache_ram_bytes", row)


class FileCacheRows(unittest.TestCase):
    """PLAN-context-panel-held step 2: a released conversation whose session file is in the OS page cache shows as
    "in RAM (file cache)" - in the PARKED colour, with its size, separately labelled from the engine's own park -
    and is never counted against capacity (the OS can drop it).  A released row the measure says nothing about
    reads "on disk"."""

    def streaming(self, **kw):
        return FakeEngine(multi=2, info={"kv_bytes_token": KBT, "kv_resident": 0},
                          vram=[gpu_map.parse(vram_line(kv_room=1000 * CTX * KBT))], **kw)

    def conv_row(self, engine, cid=7, ctx=2000):
        svc = service(engine)
        c = Conversation(cid, "openai", "hi there")
        c.ctx, c.last_active = ctx, time.time()
        svc.convs[c.key] = c
        return svc, svc._convs_list(time.time())[0]

    def test_the_row_names_the_cached_file(self):
        """The released row the engine names a session file for, and the OS holds: state "file_cache" + its
        resident bytes (the row's Cache column), and out of Used."""
        from unittest import mock
        path = str(ROOT / "scratch/a.session")
        eng = NamingEngine(holds=(), files={7: path}, multi=2,
                           info={"kv_bytes_token": KBT, "kv_resident": 0},
                           vram=[gpu_map.parse(vram_line(kv_room=1000 * CTX * KBT))])
        with mock.patch("serve.file_cache.resident_bytes", return_value=3 * KBT) as res:
            _, row = self.conv_row(eng)
        res.assert_called_once_with(path)
        self.assertEqual(row["state"], "file_cache")
        self.assertIs(row["held"], False)
        self.assertEqual(row["cache_file_bytes"], 3 * KBT)
        self.assertNotIn("cache_vram_bytes", row)

    def test_the_row_reads_on_disk_without_the_file(self):
        """The engine naming no session file for it (every engine today: the driver does not name them yet): the
        row reads "on disk" - the data is on disk whether the OS also caches it or not."""
        eng = NamingEngine(holds=(), files={}, multi=2,
                           info={"kv_bytes_token": KBT, "kv_resident": 0},
                           vram=[gpu_map.parse(vram_line(kv_room=1000 * CTX * KBT))])
        _, row = self.conv_row(eng)
        self.assertEqual(row["state"], "on_disk")
        self.assertNotIn("cache_file_bytes", row)

    def test_the_panel_shows_the_folder_and_free_is_untouched(self):
        """The Context panel's file-cache tier: the session folder's resident bytes - and FREE untouched by them,
        the OS holding the files counting off no capacity."""
        import tempfile
        from unittest import mock
        scratch = ROOT / "scratch"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            (Path(d) / "a.session").write_bytes(b"x" * 100)
            eng = self.streaming(session_dir=d)
            with mock.patch("serve.file_cache.resident_bytes", return_value=5 * KBT):
                c = service(eng)._engine_context([{"state": "on_disk", "held": False, "context_used": 2000}])
        self.assertEqual(c["file_cache"], {"bytes": 5 * KBT})
        self.assertEqual(c["used"]["tokens"], 0)
        self.assertEqual(c["free"], 2 * CTX)               # (the OS holds it; the capacity does not)

    def test_no_session_folder_no_tier(self):
        """An engine that keeps no session folder: nothing is measured, the panel says nothing about it."""
        c = service(self.streaming())._engine_context([])
        self.assertNotIn("file_cache", c)

    def test_a_row_without_the_figure_keeps_the_136_reading(self):
        """A released row built without the held figure (the legacy reading): out of Used either way."""
        eng = self.streaming()
        c = service(eng)._engine_context([{"state": "file_cache", "context_used": 2000,
                                           "cache_file_bytes": 3 * KBT}])
        self.assertEqual(c["used"]["tokens"], 0)
        self.assertEqual(c["free"], 2 * CTX)


class FileCacheModule(unittest.TestCase):
    """serve/file_cache.py itself: the folder probe measures the session files only (the .tmp strays and the old
    q36 saves are not conversations), caches the figure a few seconds, and the primitive never raises."""

    def setUp(self):
        self.scratch = ROOT / "scratch"
        self.scratch.mkdir(exist_ok=True)

    def test_the_probe_measures_the_session_files_only_and_caches(self):
        import tempfile
        from unittest import mock
        from serve import file_cache
        with tempfile.TemporaryDirectory(dir=self.scratch) as d:
            for name in ("a.session", "b.sessionlog", "c.tmp", "d.q36log"):
                (Path(d) / name).write_bytes(b"x" * 10)
            (Path(d) / "sub").mkdir()
            probe = file_cache.FolderProbe()
            with mock.patch.object(file_cache, "resident_bytes", return_value=100) as res:
                self.assertEqual(probe.resident_bytes(d), 200)     # (the two session files; the rest not conversations)
                self.assertEqual(sorted(Path(c.args[0]).name for c in res.call_args_list),
                                 ["a.session", "b.sessionlog"])
                self.assertEqual(probe.resident_bytes(d), 200)     # (cached a few seconds: no new measure)
                self.assertEqual(res.call_count, 2)

    def test_the_primitive_returns_a_figure_or_nothing(self):
        import tempfile
        from serve import file_cache
        with tempfile.TemporaryDirectory(dir=self.scratch) as d:
            p = Path(d) / "a.session"
            p.write_bytes(b"x" * 8192)
            r = file_cache.resident_bytes(str(p))
            if sys.platform == "linux":
                self.assertIsInstance(r, int)                    # (0 on a filesystem whose cache mincore cannot
                self.assertGreaterEqual(r, 0)                    #  see - ZFS's ARC - and the file's size at most)
                self.assertLessEqual(r, p.stat().st_size)
            else:
                self.assertIsNone(r)                             # (Mac/Windows: omitted)
            self.assertIsNone(file_cache.resident_bytes(str(Path(d) / "gone.session")))


class Unbacked(unittest.TestCase):
    """PLAN-ctx-bar-unbacked + UPDATE 1: the part of the configured context the host cannot BACK now - the engine's
    pinned K/V for every session at --max-context (its HMEM line's `whole`) less the K/V host copies it already
    holds (the same line's `pinned`), against the RAM it may give (MemAvailable under the cgroup limits less the
    4 GiB headroom PLUS the expert RAM tier that can give way - its KMEM line's per-card `givable`), read live on
    every /metrics refresh.  The width math - fits, short, nothing to back, a room under the headroom, the held
    copies, the give-way tier - UPDATE 1's three behavioural cases (free RAM -> the red shrinks or goes; growth
    elsewhere -> it comes back; our own conversation growing -> in-use moves, the red stays) - and the figures
    /metrics and /metrics/prometheus carry.  Fake engines only, no GPU, no pack."""

    def engine(self, whole=None, pinned=None, givable=0):
        """An engine whose HMEM line says `whole` (None: an engine that reports no whole-context figure - no elastic
        slots, or every engine but QFN) and holds `pinned` of K/V host copies (None: a quarter of `whole`), with
        `givable` bytes its expert RAM tier can still give (the KMEM line's per-card figure; 0: none)."""
        info = {"kv_bytes_token": KBT, "kv_resident": 0}
        if whole is not None:
            info["context_ram"] = {"pinned": whole // 4 if pinned is None else pinned,
                                   "whole": whole, "slots": [whole // 4, whole // 4]}
        if givable:
            info["slot_memory"] = [{"device": 0, "total": 8 * GIB, "free": 4 * GIB, "givable": givable}]
        return FakeEngine(multi=2, info=info, vram=[gpu_map.parse(vram_line(kv_room=1000 * CTX * KBT))])

    def unbacked(self, whole, avail, **kw):
        from unittest import mock
        with mock.patch("serve.server.ram_available_bytes", return_value=avail):
            return service(self.engine(whole, **kw))._context_unbacked()

    def test_everything_fits_is_no_red(self):
        """Paul's 2 x 512K on a box with the room: 17 GiB of pinned K/V (4.25 of them held as host copies) against
        21 GiB available (a 17 GiB room) - nothing unbacked, the segment hidden."""
        u = self.unbacked(17 * GIB, 21 * GIB)
        self.assertEqual(u, {"bytes": 0, "need": 17 * GIB, "room": 17 * GIB})

    def test_short_is_the_part_over_the_room(self):
        """The same pair on Paul's own box: 17.02 GiB of pinned K/V against 14.82 GiB of room - the 2.2 GiB over is
        what the host cannot back (the load check's numbers, live; the engine holds no copies yet, so nothing comes
        off - the held subtraction is tested on its own below)."""
        u = self.unbacked(int(17.02 * GIB), int(18.82 * GIB), pinned=0)
        self.assertEqual(u["room"], int(18.82 * GIB) - 4 * GIB)
        self.assertEqual(u["need"], int(17.02 * GIB))
        self.assertEqual(u["bytes"], int(17.02 * GIB) - (int(18.82 * GIB) - 4 * GIB))
        self.assertLess(u["bytes"], u["need"])              # (a part of it, never the whole)

    def test_a_room_under_the_headroom_leaves_the_whole_need_unbacked(self):
        """Less free RAM than the 4 GiB headroom: the room is 0 and the whole configured context is unbacked -
        clamped to `need`, never past it (the engine holds no copies yet)."""
        u = self.unbacked(9 * GIB, 2 * GIB, pinned=0)
        self.assertEqual(u, {"bytes": 9 * GIB, "need": 9 * GIB, "room": 0})

    def test_the_held_copies_come_off_the_need(self):
        """UPDATE 1: the K/V host copies the engine already holds are our own use - they come off the need, so a box
        whose RAM already backs part of the configured context does not show that part as unbacked (the same figures
        with nothing held would show 6 GiB)."""
        u = self.unbacked(20 * GIB, 18 * GIB, pinned=5 * GIB)     # (need 20, held 5, room 14)
        self.assertEqual(u, {"bytes": 1 * GIB, "need": 20 * GIB, "room": 14 * GIB})

    def test_the_give_way_tier_adds_to_the_room(self):
        """UPDATE 1: the part of the expert RAM tier that can give way to a growing conversation (the KMEM line's
        per-card givable) counts as room - here 3 GiB of it turn 9 GiB over into 6 GiB."""
        u = self.unbacked(20 * GIB, 15 * GIB, pinned=0, givable=3 * GIB)
        self.assertEqual(u, {"bytes": 6 * GIB, "need": 20 * GIB, "room": 14 * GIB})   # (11 free + 3 given way)

    def test_another_program_frees_ram_and_the_red_shrinks(self):
        """UPDATE 1 case 1: the count follows the box - another program frees RAM, and on the NEXT refresh (same
        service, the figure read live, never cached) the red is smaller or gone."""
        from unittest import mock
        svc = service(self.engine(20 * GIB, pinned=0))
        with mock.patch("serve.server.ram_available_bytes", return_value=18 * GIB):
            tight = svc._context_unbacked()
        with mock.patch("serve.server.ram_available_bytes", return_value=24 * GIB):
            loose = svc._context_unbacked()
        self.assertEqual(tight["bytes"], 6 * GIB)            # (need 20 against a 14 GiB room)
        self.assertEqual(loose["bytes"], 0)                  # (the freed 20 GiB room holds it all: the tail gone)

    def test_something_else_grows_again_and_the_red_comes_back(self):
        """UPDATE 1 case 2: the freed RAM is taken again - on the next refresh the red comes back, the same figure
        it had before the freeing."""
        from unittest import mock
        svc = service(self.engine(20 * GIB, pinned=0))
        with mock.patch("serve.server.ram_available_bytes", return_value=24 * GIB):
            self.assertEqual(svc._context_unbacked()["bytes"], 0)
        with mock.patch("serve.server.ram_available_bytes", return_value=18 * GIB):
            self.assertEqual(svc._context_unbacked(), {"bytes": 6 * GIB, "need": 20 * GIB, "room": 14 * GIB})

    def test_our_own_conversation_growing_moves_the_in_use_without_growing_the_red(self):
        """UPDATE 1 case 3: our own conversation growing holds more K/V host copies (the need is the whole-context
        figure either way) and moves the panel's in-use right - WITHOUT growing the red."""
        from unittest import mock
        svc = service(self.engine(20 * GIB, pinned=0))
        with mock.patch("serve.server.ram_available_bytes", return_value=18 * GIB):
            small = svc._engine_context([{"context_used": 1000}])
            big = svc._engine_context([{"context_used": 9000}])
        self.assertLess(small["used"]["tokens"], big["used"]["tokens"])       # (in-use moves right)
        self.assertEqual(small["unbacked"], {"bytes": 6 * GIB, "need": 20 * GIB, "room": 14 * GIB})
        self.assertEqual(small["unbacked"], big["unbacked"])                  # (the red stays)

    def test_no_whole_context_figure_claims_nothing(self):
        """An engine with no HMEM line (no elastic slots; every engine but QFN): no figure, no segment."""
        self.assertIsNone(self.unbacked(None, 64 * GIB))
        from unittest import mock
        with mock.patch("serve.server.ram_available_bytes", return_value=64 * GIB):
            self.assertIsNone(service(self.engine(0))._context_unbacked())

    def test_no_ram_reading_claims_nothing(self):
        from unittest import mock
        with mock.patch("serve.server.ram_available_bytes", return_value=None):
            self.assertIsNone(service(self.engine(9 * GIB))._context_unbacked())

    def test_the_panel_and_the_metrics_carry_it(self):
        """The Context panel's section, /metrics' context, and the Prometheus gauges - and its absence when there is
        nothing to say (an engine without the figure, or a box whose RAM cannot be read)."""
        from unittest import mock
        with mock.patch("serve.server.ram_available_bytes", return_value=18 * GIB):
            svc = service(self.engine(20 * GIB, pinned=0))
            self.assertEqual(svc._engine_context([])["unbacked"],
                             {"bytes": 6 * GIB, "need": 20 * GIB, "room": 14 * GIB})
            m = svc.metrics()
            json.dumps(m)
            self.assertEqual(m["context"]["unbacked"]["bytes"], 6 * GIB)
            text = svc.prometheus()
        self.assertIn("# TYPE saguaro_context_unbacked_bytes gauge", text)
        self.assertIn(f"saguaro_context_unbacked_bytes {6 * GIB}", text)
        self.assertIn(f"saguaro_context_unbacked_need_bytes {20 * GIB}", text)
        self.assertIn(f"saguaro_context_unbacked_room_bytes {14 * GIB}", text)
        with mock.patch("serve.server.ram_available_bytes", return_value=64 * GIB):
            quiet = service(self.engine(None)).prometheus()
        self.assertNotIn("saguaro_context_unbacked", quiet)
        self.assertNotIn("unbacked", service(self.engine(None))._engine_context([]))


if __name__ == "__main__":
    unittest.main()
