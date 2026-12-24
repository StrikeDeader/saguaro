"""port-cuda-batch-penalties-14 (the 1.3.12 cuda-batch-penalties fix, on 1.4): CUDA/HIP batch slots ignored the
repetition/presence/frequency penalties - Verifier::sample_rows forced penalty_last_n = 0 for every batch row - and
serve sends every request to a batch slot, so on NVIDIA and AMD cards the penalties did nothing and the loop guard's
escalation (serve/loop_guard.py's LOOP_PENALTY over PENALTY_MIN_N, on the resumed request) was a no-op there.  The fix
gives each slot's row the window the Mac fix gave Metal's batch slots: the slot's tokens (set_slot_history) then the
window's rows up to t (penalty_rows' rule), capped at 4096 - the same window the solo sample_tokens counts, on every
backend, after the slot's logit_bias and before the temperature (the order the base's sample_rows already uses for
the bias).

The CPU test (engines/qfn/tests/core/host_sampler_test.cpp, the batch slot window fixture) pins the window against
the plain definition, the kernels' mirror and the solo decode at the same position; these source pins hold the
batch path to handing that window to the sampler, and the request path to carrying the loop guard's values into
it:
  * verify.cpp's sample_rows builds the slot's window (penalty_rows over set_slot_history's ids + the window's
    rows, capped at 4096) and passes it as sample_tokens' history - the old path's unconditional
    penalty_last_n = 0 with a nullptr history is refused; a greedy request without penalties still keeps the
    graph's pick (the row decision asks slot_row_redraw with the window); the window buffer is freed with the
    verifier;
  * generate.cpp's batch launch hands every stage the slot's tokens on every backend (the hook is no longer
    inside #if defined(SAGUARO_GPU_METAL));
  * verify.hpp's set_slot_history serves every backend (its declaration is out of the Metal guard) and no doc
    still claims CUDA's batch rows take no penalties;
  * the loop guard's escalation path: the request's penalty_last_n / penalty_repeat / penalty_freq /
    penalty_present keys build the admission request's sampling (r.sp), which the admission hands to the slot
    (set_slot_sampling) - the values the guard raises on a resumed request reach the slot's sampler.

    python -m unittest serve.test_batch_slot_penalties -v
"""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fn_body(src: str, signature: str) -> str:
    """One function's text: from `signature` to the line that closes it at column 0 ("}")."""
    i = src.index(signature)
    j = src.index("\n}\n", i)
    return src[i:j]


class BatchSlotPenalties(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.verify = (ROOT / "engines/qfn/src/core/verify.cpp").read_text(encoding="utf-8")
        cls.hpp = (ROOT / "engines/qfn/include/saguaro_qfn/core/verify.hpp").read_text(encoding="utf-8")
        cls.gen = (ROOT / "engines/qfn/src/program/generate.cpp").read_text(encoding="utf-8")
        # (int-14l: p4-unit-15 moved the admission parse to saguaro_qfn/serve/admission_parse.hpp)
        cls.adm = (ROOT / "engines/qfn/include/saguaro_qfn/serve/admission_parse.hpp").read_text(encoding="utf-8")

    def test_sample_rows_counts_the_slots_own_window(self):
        """pin: the batch path no longer passes penalty_last_n = 0 - each row counts the slot's window, capped at
        4096, and hands it to sample_tokens as its history."""
        body = fn_body(self.verify, "bool Verifier::sample_rows(int S, std::string& err) {")
        self.assertIn("constexpr int kPenaltyWindowCap = 4096;", body)   # the solo window's cap
        self.assertIn("const int h = std::min(sp.penalty_last_n, kPenaltyWindowCap);", body)
        self.assertIn("strata::kernels::penalty_rows(hs.first, hs.second, last_tokens_ + first, n_win, h, all.data());",
                      body)                                              # the slot's tokens + the window's rows
        self.assertIn("pen ? b_hist_d_ : nullptr, pen ? h : 0, sp, m_out_ + t, cs_", body)   # the window is the history
        self.assertIn("sp.counter = (uint64_t) last_pos_b_[t];", body)   # the solo window's draw, unchanged
        # the old batch path: penalty_last_n forced to 0 and no history, for every row
        self.assertNotIn("n_vocab_, nullptr, 0, sp,", body)
        # a greedy request without penalties keeps the graph's pick (byte-identical, as before); a penalised one is
        # drawn again, the base's row decision asked with the window
        self.assertIn("if (!strata::kernels::host_sampler::slot_row_redraw(sp, pen, biased)) continue;", body)
        # the window buffer leaves with the verifier (D-054: no leak, no use after free; MEM-1: the route pairs the
        # allocation)
        self.assertIn("if (b_hist_d_) strata::mem_route::routed_cudaFree(b_hist_d_);", self.verify)

    def test_the_launch_hands_the_slots_tokens_on_every_backend(self):
        """pin: generate.cpp's batch launch passes each row's slot tokens (set_slot_history) outside the Metal
        guard - CUDA/HIP reads them in sample_rows, Metal inside the launch."""
        self.assertIn("stage_verifier(k).set_slot_history(G.lay.rows[t], hsl.ids.data(), (int64_t) hsl.ids.size());",
                      self.gen)
        self.assertNotIn("CUDA's batch rows take no penalties", self.gen)   # the old claim is gone

    def test_set_slot_history_serves_every_backend(self):
        """pin: verify.hpp's set_slot_history is no longer Metal-only, and no doc still claims CUDA's batch rows
        take no penalties."""
        self.assertIn("void set_slot_history(int slot, const int32_t* ids, int64_t n) {", self.hpp)
        self.assertIn("CUDA/HIP reads it in sample_rows", self.hpp)
        self.assertNotIn("On CUDA a batch slot's penalties are not applied", self.hpp)
        self.assertNotIn("penalties are not applied in CUDA batch windows", self.hpp)
        # the Metal member block (metal_ / metal_sample / metal_sample_rows) stays Metal-only - the slot history
        # is not part of it
        i = self.hpp.index("#if defined(SAGUARO_GPU_METAL)\n    void* metal_")
        j = self.hpp.index("#endif", i)
        self.assertNotIn("set_slot_history", self.hpp[i:j])

    def test_the_loop_guards_values_reach_the_slots_sampler(self):
        """pin: the request's penalty keys build the admission request's sampling (r.sp) and the admission hands it
        to the slot (set_slot_sampling) - the loop guard's escalation on a resumed request (repetition_penalty +
        penalty_last_n keys) reaches the batch slot's sampler through this path."""
        self.assertIn('else if (key == "penalty_last_n") last_n = std::atoi(val);', self.adm)
        self.assertIn('else if (key == "penalty_repeat") rep = fv;', self.adm)
        self.assertIn('else if (key == "penalty_freq") freq = fv;', self.adm)
        self.assertIn('else if (key == "penalty_present") pres = fv;', self.adm)
        self.assertIn("r.sp.penalty_last_n = std::max(last_n, 0);", self.adm)
        self.assertIn("r.sp.penalty_repeat = rep;", self.adm)
        self.assertIn("r.sp.penalty_freq = freq;", self.adm)
        self.assertIn("r.sp.penalty_present = pres;", self.adm)
        self.assertIn("ver.set_slot_sampling(b, j.r.sp);", self.gen)   # the request's own sampling, row by row


if __name__ == "__main__":
    unittest.main()