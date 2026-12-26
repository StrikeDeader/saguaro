#!/usr/bin/env python3
"""tools/test_spec_pipe_rollback.py - the spec-pipe rollback state (positions, counts), off-card.

Issue #17's SAGUARO_SPEC_PIPE commits a window whole before its verdict (Verifier::spec_commit) so the next,
guess window can start on the other card, and takes it back (Verifier::spec_rollback) when the verdict
rejects the guess.  The author's own bug (fixed in the patch, and the reason this test exists): h_commitb_
holds each row's block position (t, h, w) when per-slot positions are on (cb_ = 2 + max_t * 4, not 2 +
max_t); commit_deferred rewrites the kept count and the position cells but NOT those block positions; the
window ahead stages its own there; after a rollback the commit of the real prefix rotated the completed
block across the start of the window at the DROPPED window's position, and the pooled indexer key on the
first card was then wrong (below 2,048 tokens every block is selected anyway, so short prompts never showed
it).  The fix saves the block-position region in spec_commit (spec_thw_) and puts it back in spec_rollback.

What runs here (CPU only, no card, no engine - the sources are read and the bookkeeping modelled):

  * the rollback state, positions and counts: a model of stage 0's Verifier over one conversation - the
    h_commitb_ record (verify.cpp's stage_batch and commit_deferred rewrites), the dwin_ / dsave_used_ /
    arena_holds_ bookkeeping, spec_thw_ / spec_ple_, ple_prev - runs the accept and the rollback scenarios
    and asserts the invariants: after a rollback the block-position region is exactly what the real window
    staged, the kept counts and position cells are the real prefix's, ple_prev matches, the save buffer is
    freed exactly once and the window's entry gone, and the recurrent-state stand-in ends where a run that
    never started a window ahead ends (the CPU-side analogue of the author's state fingerprints: the
    recurrence, indexer tail, pooled keys, K/V cells and n-gram history he compared are device-resident -
    the card check's half, tools/card_tests/spec_pipe_exact.py);
  * the pre-fix behaviour as a control (no save, no restore): the region invariant FAILS there, which shows
    the test can tell the fix from the bug (spec_prob_test.cpp's two wrong-rule controls' shape) - and with
    per-slot positions off (cb_ = 2 + max_t, the region empty) the bug is invisible, as the issue says;
  * the shipped source's shape: the save and restore address expressions match (c + 2 + max_t_ on both
    sides), spec_commit's whole-window commit (keep[slot] = w.S), spec_rollback's spec_accept(dependent)
    first, cb_'s formula, stage_batch's region write, commit_deferred's rewrite that leaves the region
    alone (the bug's mechanism, pinned so its absence is a fact and not an oversight), generate.cpp's
    sp_ok ? 1 : 0 commit gate, its sp_ok condition, and the spec_* declarations on the Verifier and the
    MtpDrafter.  If the code drifts from the model, this file fails.

Run: python3 tools/test_spec_pipe_rollback.py
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERIFY_CPP = ROOT / "engines" / "qfn" / "src" / "core" / "verify.cpp"
VERIFY_HPP = ROOT / "engines" / "qfn" / "include" / "saguaro_qfn" / "core" / "verify.hpp"
MTP_HPP = ROOT / "engines" / "qfn" / "include" / "saguaro_qfn" / "core" / "mtp.hpp"
GEN_CPP = ROOT / "engines" / "qfn" / "src" / "program" / "generate.cpp"
LOAD_CPP = ROOT / "models" / "qfn" / "qfn_engine.cpp"   # main()'s load half

MAX_T = 8   # strata::kernels::kVerifyMaxT (verify_kernels.hpp:22); st_ms[2][9] and the model's rows follow it


def cb_of(slot_rope: bool) -> int:
    """verify.cpp: cb_ = 2 + (int64_t) max_t_ * (strata::kernels::slot_rope_enabled() ? 4 : 1)."""
    return 2 + MAX_T * (4 if slot_rope else 1)


def stage_batch(rec: list, run: int, pos: list, pthw: list, slot_rope: bool) -> None:
    """verify.cpp's stage_batch, one slot's run of `run` rows: c[0] = run, c[1] = run - 1, c[2 + j] = the
    row's position (-1 past the run), and - with per-slot positions on - the rows' (t, h, w) block positions
    at c + 2 + max_t + 3 * j (the memcpy of pthw).  The region past the run's rows is left as it was."""
    cb = cb_of(slot_rope)
    assert len(rec) == cb
    assert run <= MAX_T and len(pos) == run
    rec[0] = run
    rec[1] = run - 1
    for j in range(MAX_T):
        rec[2 + j] = pos[j] if j < run else -1
    if cb > 2 + MAX_T:
        for j in range(run):
            rec[2 + MAX_T + 3 * j: 2 + MAX_T + 3 * j + 3] = pthw[j]


class Verifier0:
    """Stage 0's Verifier, the bookkeeping the rollback rests on, for one conversation on one slot:
    dwin_, dsave_used_, arena_holds_, spec_thw_ / spec_ple_, the slot's h_commitb_ record and ple_prev,
    and a recurrent-state stand-in (the device's gdn/indexer state is the card check's half)."""

    def __init__(self, slot_rope: bool = True, n_save: int = 2):
        self.slot_rope = slot_rope
        self.cb = cb_of(slot_rope)
        self.rec = [0] * self.cb
        self.ple = [-1, -1]
        self.dwin: dict = {}
        self.dsave_used = [False] * n_save
        self.arena_holds = -1
        self.spec_thw: list = []
        self.spec_ple = [-1, -1]
        self.state = "S0"          # the recurrence stand-in: S0 -> (a whole commit) S1 -> ...
        self.commits: list = []    # (hbase, keep) of every commit_deferred, in order

    # -- the window's staging (batch_launch_rows with defer: stage_batch + the dwin_ entry) ----------
    def stage(self, hbase: int, rows: list, toks: list, pos: list, pthw: list) -> None:
        stage_batch(self.rec, len(rows), pos, pthw, self.slot_rope)
        self.dwin[hbase] = {"S": len(rows), "rows": list(rows), "tok": list(toks), "pos": list(pos), "save": -1}
        self.arena_holds = hbase

    def _free_save(self) -> int:
        for i, used in enumerate(self.dsave_used):
            if not used:
                return i
        raise AssertionError("verify: spec_commit: no free save buffer")

    # -- the spec pipe's four moves (verify.cpp's spec_commit / spec_mark / spec_accept / spec_rollback) --
    def spec_commit(self, hbase: int, slot: int) -> None:
        w = self.dwin[hbase]
        if not (self.arena_holds == hbase and w["save"] < 0):
            raise AssertionError("verify: spec_commit: not the live window")
        # spec_thw_.assign(c + 2 + max_t_, c + cb_): the block-position region aside
        self.spec_thw = list(self.rec[2 + MAX_T: self.cb])
        self.spec_ple = list(self.ple)
        b = self._free_save()
        # (deferred_copy into dsave_[b]: the commit inputs are kept aside - the device copy is the card's half)
        keep = [1] * (max(w["rows"]) + 1)
        keep[slot] = w["S"]                      # the window commits whole before its verdict
        self.commit_deferred(hbase, keep, slot)
        self.dsave_used[b] = True
        self.dwin[hbase] = dict(w, save=b)

    def spec_mark(self, slot: int) -> None:
        # spec_mark: a window of one row keeps itself; the PLE history copy aside (the device copy is the card's half)
        self.spec_ple = list(self.ple)

    def spec_accept(self, hbase: int) -> None:
        it = self.dwin.get(hbase)
        if it is None:
            return
        if it["save"] >= 0:
            self.dsave_used[it["save"]] = False
        if self.arena_holds == hbase:
            self.arena_holds = -1
        del self.dwin[hbase]

    def spec_rollback(self, hbase: int, dependent: int, lone_slot: int) -> None:
        self.spec_accept(dependent)              # dropped: none of its rows is kept
        if lone_slot >= 0:
            return                               # (the indexer tail / PLE history restores are device copies)
        w = self.dwin.get(hbase)
        if w is None or w["save"] < 0:
            raise AssertionError("verify: spec_rollback: nothing kept aside")
        # (the recurrence / indexer-tail restores are device copies; the host half the model carries:)
        self.ple = list(self.spec_ple)
        self.state = "S0"                        # the saved state goes back (spec_gdn_ / spec_tail_)
        # the commit's indexer appends rotate a completed block at the position staged here, not at the
        # dropped window's
        if self.spec_thw:
            self.rec[2 + MAX_T: self.cb] = list(self.spec_thw)

    # -- the deferred commit (verify.cpp's commit_deferred, one slot's run) --------------------------
    def commit_deferred(self, hbase: int, keep: list, slot: int) -> None:
        w = self.dwin.get(hbase)
        if w is None:
            return
        if self.arena_holds != hbase:
            if w["save"] < 0:
                raise AssertionError("verify: a deferred window's commit inputs were lost")
            # (deferred_copy back from dsave_[w.save]: the inputs come back for the commit)
        self.arena_holds = -1
        run = w["S"]
        n = keep[slot]
        if not (1 <= n <= run):
            raise AssertionError("verify: accepted prefix is outside its slot group")
        self.rec[0] = n
        self.rec[1] = n - 1
        for j in range(MAX_T):
            self.rec[2 + j] = w["pos"][j] if j < n else -1
        # the block-position region at c + 2 + max_t is NOT rewritten here - the bug's mechanism
        for u in range(n):
            self.ple[0] = self.ple[1]
            self.ple[1] = w["tok"][u]
        self.state = "S1" if n == run else "S2"  # a whole commit vs a partial one: the stand-in tells them
        if w["save"] >= 0:
            self.dsave_used[w["save"]] = False   # (a later save into it is queued behind the restore)
        del self.dwin[hbase]
        self.commits.append((hbase, n))


# -- the scenarios ------------------------------------------------------------------------------------

S = 4          # the real window's rows
NG = 3         # the guess window's rows
P0 = 2100      # past 2,048: where the author's bug showed (below it every block is selected anyway)
REAL_KEEP = 2  # the verdict keeps 2 of the real window's 4 rows


def _pthw(base: int, n: int) -> list:
    # decoded cells are text, so t = h = w for the row itself (verify.cpp's stage_batch comment)
    return [[base + j] * 3 for j in range(n)]


def rollback_run(v: Verifier0, save_restore: bool = True) -> dict:
    """The issue's flow, one conversation, the verdict REJECTING the guess (keep < S):
    W staged -> spec_commit (region + ple aside, whole commit, save buffer) -> N staged over it ->
    verdict !sp_ok -> spec_rollback (accept N, ple + region back) -> the real prefix commits.
    save_restore=False drops the spec_thw save/restore: the pre-fix behaviour (the control)."""
    slot, hW, hN = 0, 100, 200
    w_rows = [slot] * S
    w_pos = [P0 + j for j in range(S)]
    w_tok = [500 + j for j in range(S)]
    v.stage(hW, w_rows, w_tok, w_pos, _pthw(P0, S))
    if save_restore:
        v.spec_commit(hW, slot)
    else:
        # the pre-fix shape: the whole commit happens, but nothing is kept aside
        w = v.dwin[hW]
        b = v._free_save()
        keep = [1] * (slot + 1)
        keep[slot] = S
        v.commit_deferred(hW, keep, slot)
        v.dwin[hW] = dict(w, save=b)             # (spec_commit re-creates the entry it erased with save=b)
        v.dsave_used[b] = True
        v.spec_thw = []
        v.spec_ple = list(v.ple)
    n_rows = [slot] * NG
    n_pos = [P0 + S + j for j in range(NG)]
    n_tok = [600 + j for j in range(NG)]
    v.stage(hN, n_rows, n_tok, n_pos, _pthw(P0 + S + 1000, NG))   # the guesses' own block positions
    # the verdict: keep < S, so sp_ok is false (keep[b] == L.S fails) -> the rollback
    v.spec_rollback(hW, hN, -1)
    keep = [1] * (slot + 1)
    keep[slot] = REAL_KEEP
    v.commit_deferred(hW, keep, slot)            # the real prefix commits (the verdict path's k = 0 leg)
    return {"rec": list(v.rec), "ple": list(v.ple), "state": v.state,
            "dsave_used": list(v.dsave_used), "dwin": dict(v.dwin),
            "arena_holds": v.arena_holds, "commits": list(v.commits)}


def reference_run(slot_rope: bool = True) -> dict:
    """The same conversation on a build that NEVER starts a window ahead: W staged -> verdict -> the real
    prefix commits.  The rollback run must end where this one ends (the author's fingerprint comparison,
    at the level the CPU can reach)."""
    v = Verifier0(slot_rope=slot_rope)
    slot, hW = 0, 100
    v.stage(hW, [slot] * S, [500 + j for j in range(S)], [P0 + j for j in range(S)], _pthw(P0, S))
    keep = [1] * (slot + 1)
    keep[slot] = REAL_KEEP
    v.commit_deferred(hW, keep, slot)
    return {"rec": list(v.rec), "ple": list(v.ple), "state": v.state,
            "dsave_used": list(v.dsave_used), "dwin": dict(v.dwin),
            "arena_holds": v.arena_holds, "commits": list(v.commits)}


def accept_run(v: Verifier0) -> dict:
    """The verdict ACCEPTING the guess (keep == S and the bonus equals the guess's first token):
    spec_accept frees W's save; the guess window N keeps its own deferred commit (its verdict commits the
    kept prefix).  The end state must equal the reference of the same two windows committed in order."""
    slot, hW, hN = 0, 100, 200
    v.stage(hW, [slot] * S, [500 + j for j in range(S)], [P0 + j for j in range(S)], _pthw(P0, S))
    v.spec_commit(hW, slot)
    v.stage(hN, [slot] * NG, [600 + j for j in range(NG)], [P0 + S + j for j in range(NG)],
            _pthw(P0 + S, NG))
    v.spec_accept(hW)                            # sp_ok: W's whole commit stands, its save goes back
    keep = [1] * (slot + 1)
    keep[slot] = 1                               # N's verdict keeps one row of its three
    v.commit_deferred(hN, keep, slot)
    return {"rec": list(v.rec), "ple": list(v.ple), "state": v.state,
            "dsave_used": list(v.dsave_used), "dwin": dict(v.dwin),
            "arena_holds": v.arena_holds, "commits": list(v.commits)}


def reference_accept() -> dict:
    """The accept flow's reference: the two windows committed whole-then-partial, no spec machinery."""
    v = Verifier0()
    slot = 0
    v.stage(100, [slot] * S, [500 + j for j in range(S)], [P0 + j for j in range(S)], _pthw(P0, S))
    keep = [1] * (slot + 1)
    keep[slot] = S
    v.commit_deferred(100, keep, slot)
    v.stage(200, [slot] * NG, [600 + j for j in range(NG)], [P0 + S + j for j in range(NG)],
            _pthw(P0 + S, NG))
    keep2 = [1] * (slot + 1)
    keep2[slot] = 1
    v.commit_deferred(200, keep2, slot)
    return {"rec": list(v.rec), "ple": list(v.ple), "state": v.state,
            "dsave_used": list(v.dsave_used), "dwin": dict(v.dwin),
            "arena_holds": v.arena_holds, "commits": list(v.commits)}


def region_of(rec: list, slot_rope: bool = True) -> list:
    return rec[2 + MAX_T: cb_of(slot_rope)]


def flat(pthw: list, n: int) -> list:
    """_pthw's rows flattened the way stage_batch's memcpy writes them into the record."""
    out = []
    for row in pthw[:n]:
        out.extend(row)
    return out


class RollbackState(unittest.TestCase):
    def test_rollback_restores_the_block_positions(self):
        """The fix: after a rejected guess the block-position region is exactly what the real window
        staged - not the dropped window's guesses (the author's bug: the pooled indexer key came out
        wrong on the first card)."""
        v = Verifier0()
        got = rollback_run(v)
        want = reference_run()
        self.assertEqual(got["rec"], want["rec"],
                         "the h_commitb_ record after rollback + real commit differs from the never-speculative run")
        self.assertEqual(region_of(got["rec"]), flat(_pthw(P0, S), S) + [0] * (3 * MAX_T - 3 * S),
                         "the region is not the real window's (t, h, w) rows")
        self.assertEqual(got["ple"], want["ple"], "ple_prev differs from the reference")
        self.assertEqual(got["state"], want["state"], "the recurrent-state stand-in differs from the reference")

    def test_rollback_keeps_the_real_prefix_counts(self):
        """The kept counts and position cells after the rollback are the real prefix's: c[0] = REAL_KEEP,
        c[1] = REAL_KEEP - 1, c[2 + j] = the real window's positions up to REAL_KEEP and -1 past it."""
        v = Verifier0()
        got = rollback_run(v)
        self.assertEqual(got["rec"][0], REAL_KEEP)
        self.assertEqual(got["rec"][1], REAL_KEEP - 1)
        for j in range(MAX_T):
            want = P0 + j if j < REAL_KEEP else -1
            self.assertEqual(got["rec"][2 + j], want, f"position cell {j}")

    def test_rollback_commits_whole_then_real(self):
        """The commit order: spec_commit's whole-window commit, then the verdict path's real-prefix
        commit - two commits of the same window, the second with the real keep."""
        v = Verifier0()
        got = rollback_run(v)
        self.assertEqual(got["commits"], [(100, S), (100, REAL_KEEP)])

    def test_save_buffer_lifecycle(self):
        """The save buffer is taken by spec_commit, freed exactly once by the real commit (verify.cpp's
        commit_deferred tail), the window's dwin_ entry gone, arena_holds_ clear - and the next
        spec_commit can take the same buffer again."""
        v = Verifier0()
        got = rollback_run(v)
        self.assertEqual(got["dsave_used"], [False, False], "a save buffer leaked")
        self.assertEqual(got["dwin"], {}, "a dwin_ entry outlived its window")
        self.assertEqual(got["arena_holds"], -1)
        v.stage(300, [0] * S, [700 + j for j in range(S)], [P0 + 100 + j for j in range(S)],
                 _pthw(P0 + 100, S))
        v.spec_commit(300, 0)                    # the same buffer, reused
        self.assertEqual(v.dsave_used, [True, False])

    def test_accept_path_matches_the_reference(self):
        """The accepted guess: W's whole commit stands, its save buffer freed by spec_accept, N's own
        deferred commit lands the kept prefix - the end record equals the never-speculative two-window
        reference."""
        v = Verifier0()
        got = accept_run(v)
        want = reference_accept()
        self.assertEqual(got["rec"], want["rec"])
        self.assertEqual(got["ple"], want["ple"])
        self.assertEqual(got["dsave_used"], [False, False])
        self.assertEqual(got["commits"], [(100, S), (200, 1)])

    def test_control_without_save_restore_differs(self):
        """The control (spec_prob_test.cpp's wrong-rule shape): the pre-fix behaviour - the whole commit
        without the region aside/restore - ends with the DROPPED window's block positions in the record,
        so the region invariant fails.  The test can tell the fix from the bug."""
        v = Verifier0()
        got = rollback_run(v, save_restore=False)
        want = reference_run()
        self.assertNotEqual(got["rec"], want["rec"],
                            "the control did not diverge - the test cannot tell the bug from the fix")
        self.assertEqual(region_of(got["rec"])[: 3 * NG], flat(_pthw(P0 + S + 1000, NG), NG),
                         "the control's region is not the dropped window's guesses - the bug is not modelled")

    def test_without_slot_rope_the_bug_is_invisible(self):
        """Per-slot positions off (cb_ = 2 + max_t): the region is empty, the save/restore is a no-op and
        the pre-fix behaviour ends where the reference does - the issue's 'short prompts never showed it'
        axis (no block positions to corrupt at all)."""
        v = Verifier0(slot_rope=False)
        self.assertEqual(v.cb, 2 + MAX_T)
        got = rollback_run(v, save_restore=False)
        want = reference_run(slot_rope=False)
        self.assertEqual(got["rec"], want["rec"])
        self.assertEqual(region_of(got["rec"], slot_rope=False), [])


class ShippedSourceShape(unittest.TestCase):
    """The model above is only worth what it pins: the shipped code's shape, name by name."""

    @classmethod
    def setUpClass(cls):
        cls.vcpp = VERIFY_CPP.read_text(encoding="utf-8")
        cls.vhpp = VERIFY_HPP.read_text(encoding="utf-8")
        cls.mhpp = MTP_HPP.read_text(encoding="utf-8")
        cls.gcpp = LOAD_CPP.read_text(encoding="utf-8") + GEN_CPP.read_text(encoding="utf-8")

    def test_save_and_restore_addresses_match(self):
        """spec_commit saves the region at c + 2 + max_t_ .. c + cb_; spec_rollback puts it back at
        h_commitb_ + slot * cb_ + 2 + max_t_ - the same address the save read (the fix's symmetry)."""
        self.assertIn("spec_thw_.assign(c + 2 + max_t_, c + cb_)", self.vcpp)
        self.assertIn("std::copy(spec_thw_.begin(), spec_thw_.end(), "
                      "h_commitb_ + (size_t) slot * (size_t) cb_ + 2 + max_t_)", self.vcpp)

    def test_spec_commit_commits_the_window_whole(self):
        self.assertIn("keep[(size_t) slot] = w.S;", self.vcpp)
        self.assertIn("if (!commit_deferred(hbase, keep.data(), err)) return false;", self.vcpp)

    def test_rollback_accepts_the_dependent_first(self):
        body = self.vcpp[self.vcpp.index("bool Verifier::spec_rollback"):]
        body = body[:body.index("bool Verifier::", 10)] if "bool Verifier::" in body[10:] else body
        self.assertIn("spec_accept(dependent);", body[:600])

    def test_cb_formula_and_stage_region_write(self):
        self.assertIn("cb_ = 2 + (int64_t) max_t_ * (strata::kernels::slot_rope_enabled() ? 4 : 1);", self.vcpp)
        self.assertIn("std::memcpy(c + 2 + max_t_ + 3 * j, pthw + (first + j) * 3, 3 * sizeof(int32_t));",
                      self.vcpp)

    def test_commit_deferred_leaves_the_region_alone(self):
        """The bug's mechanism, pinned: commit_deferred rewrites the count and the position cells from
        the window's own positions and never touches c + 2 + max_t_ - which is exactly why spec_commit
        must keep the region aside."""
        body = self.vcpp[self.vcpp.index("bool Verifier::commit_deferred"):]
        body = body[:body.index("Verifier::batch_serve")]
        self.assertIn("c[0] = n;", body)
        self.assertIn("c[2 + j] = j < n ? (int32_t) w.pos[first + j] : -1;", body)
        self.assertNotIn("2 + max_t_", body)

    def test_generate_gates_the_verdict_commit_on_sp_ok(self):
        self.assertIn("for (int k = sp_ok ? 1 : 0; k < n_pipe; ++k)", self.gcpp)
        self.assertIn("sp_ok = !nf && !bs[(size_t) b].stop && keep[(size_t) b] == L.S && "
                      "outb[L.S - 1] == N.lay.tok[0];", self.gcpp)
        self.assertIn("ver.spec_accept(G.hbase);", self.gcpp)
        self.assertIn("ver.spec_rollback(G.hbase, N.hbase, L.drafts ? -1 : b, err)", self.gcpp)
        self.assertIn("L.drafts ? ver.spec_commit(W.hbase, err) : ver.spec_mark(b, err)", self.gcpp)

    def test_the_spec_declarations_exist(self):
        for name in ("spec_commit", "spec_live", "spec_mark", "spec_accept", "spec_rollback", "set_spec_pipe"):
            self.assertRegex(self.vhpp, rf"\b{name}\s*\(")
        for name in ("draft_live", "draft_have", "draft_prob", "draft_cancel"):
            self.assertRegex(self.mhpp, rf"\b{name}\s*\(")

    def test_the_startup_line_and_the_summary_exist(self):
        # settings-1311-env-to-toml: the lines name the setting now (the SAGUARO_SPEC_PIPE env read is gone)
        self.assertIn("spec_pipe: ACTIVE", self.gcpp)
        self.assertIn("spec_pipe is on but not taken", self.gcpp)
        self.assertIn("spec_pipe: %lld windows started ahead", self.gcpp)


class CardCheckShape(unittest.TestCase):
    """The manager's card check (tools/card_tests/spec_pipe_exact.py) reads the engine's own lines; its two
    regexes are pinned here against the shapes generate.cpp writes, so a reword fails off-card instead of
    as a silent no-match on the card (test_p40_sweep_summary.py's EngineFormatTest's shape)."""

    def test_the_engine_writes_the_lines_the_tool_reads(self):
        gen = LOAD_CPP.read_text(encoding="utf-8") + GEN_CPP.read_text(encoding="utf-8")
        self.assertIn('saguaro generate: spec_pipe: ACTIVE - ', gen)
        self.assertIn('saguaro generate: spec_pipe is on but not taken - %s\\n', gen)
        self.assertIn('"saguaro batch: spec_pipe: %lld windows started ahead (%lld from copied text), "\n'
                      '                                         "%lld kept (%.0f%%)\\n"', gen)

    def test_the_tool_regexes_match_the_shapes(self):
        sys.path.insert(0, str(ROOT / "tools" / "card_tests"))
        import spec_pipe_exact as tool                     # noqa: PLC0415 (the path the tool itself sets)
        active = tool.START_RE.search(
            "saguaro generate: spec_pipe: ACTIVE - a conversation alone on the two-card layer split: ...")
        self.assertIsNotNone(active)
        self.assertIsNone(active.group(1))                 # ACTIVE, not a refusal
        refused = tool.START_RE.search(
            "saguaro generate: spec_pipe is on but not taken - the split has more than two groups "
            "(the patch handles two cards today)")
        self.assertIsNotNone(refused)
        self.assertIn("more than two groups", refused.group(1))
        summary = tool.SUMMARY_RE.search(
            "saguaro batch: spec_pipe: 354 windows started ahead (41 from copied text), 233 kept (66%)")
        self.assertIsNotNone(summary)
        self.assertEqual([int(g) for g in summary.groups()], [354, 41, 233, 66])

    def test_the_tool_calls_its_own_max_context_of(self):
        """The review's blind spot, pinned: the tool's call site once carried a copy-pasted `cardrun.`
        prefix for a function cardrun.py does not define (AttributeError on every run, invisible here
        because run_arm never executes off-card).  The tool must call its OWN max_context_of."""
        src = (ROOT / "tools" / "card_tests" / "spec_pipe_exact.py").read_text(encoding="utf-8")
        self.assertNotIn("cardrun.max_context_of", src)
        self.assertIn("mc = max_context_of(", src)
        sys.path.insert(0, str(ROOT / "tools" / "card_tests"))
        import spec_pipe_exact as tool                     # noqa: PLC0415
        self.assertTrue(callable(tool.max_context_of))

    def test_the_tool_compiles_and_arms_are_off_on(self):
        import py_compile                                    # noqa: PLC0415
        py_compile.compile(str(ROOT / "tools" / "card_tests" / "spec_pipe_exact.py"), doraise=True)
        sys.path.insert(0, str(ROOT / "tools" / "card_tests"))
        import spec_pipe_exact as tool                     # noqa: PLC0415
        # settings-1311-env-to-toml: the arms are settings-block overrides now (the env switch is gone)
        off_settings, off_env = tool.arm_overrides("off", [])
        on_settings, on_env = tool.arm_overrides("on", [])
        self.assertEqual(off_settings, {"spec_pipe": False})
        self.assertEqual(on_settings["spec_pipe"], True)
        self.assertEqual(on_settings["spec_pipe_adapt"], 0.8)
        self.assertNotIn("spec_pipe_adapt", off_settings)
        self.assertEqual(off_env, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)