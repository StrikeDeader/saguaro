"""tools/glimmer/slice_share.py - the dense CPU slice's share-vs-overlap model (job GL0.9, Q8).

    python3 -m unittest tools.glimmer.test_slice_share   (the model's pins; CPU only)

THE QUESTION THE MODEL ANSWERS (ref/PLAN-glimmer.md section 6's mortar rows, Q8).  A 16 GB card holds
Muse Glimmer 1.5 30B's Q4_K weights with ~1.5 GiB left, so the host computes a share of each layer's
SwiGLU FFN beside the card's (models/glimmer/kernels/cpu_slice.hpp): the share is [j0, j1) of the
n_ff dimension - the gate/up rows j0..j1 and the down's matching columns - and the runtime joins the
two partial down projections at the reduction point (y = y_card + y_cpu).  The share is a planner
knob with two opposing effects:

  * the CPU's work grows with the share - linearly: the share's MACs are
    3 * share * n_ff * n_embd a token a layer (gate + up over the share's rows, the partial down over
    the share's columns), so the CPU's ms per step is macs / (measured macs per ms);
  * the card's work shrinks with it - second order (the card computes 1 - share of the FFN), and the
    step only improves while the CPU's time HIDES under the card's: the CPU is a TP member computing
    concurrently, so a step costs max(card_ms, cpu_ms(share)) - the overlap.

The model is that relation, first order: card_ms is a MEASURED input (the mortar card batch measures
the card's ms a step beside the slice - the card's own FFN shrink with the share is inside that
figure at the evaluated share), cpu_ms(share) = share_macs / macs_per_ms with macs_per_ms measured
from CpuSliceStats (cpu_slice.hpp's {ms, macs}, the planner's input).  The crossover share s* is
where cpu_ms = card_ms: below it the CPU hides and the step is the card's; above it the step is the
CPU's and grows with the share.  The planner then takes the largest share its memory budget allows
(Q8a's ~10% keeps mortar's one 256K conversation; Q8b's ~25% carries the drafter) and reads whether
it hides - Q8's "the faster is the default" is measured in the same G3 round, this model is what the
round's figures are checked against.

THE PLAN'S OWN FIGURES (ref/PLAN-glimmer.md:291-292, the model's initial calibration - the card
batch replaces them with mortar's measurements):

  * mortar (a): Q4_K, ~10% of the FFN on the 9800X3D, no drafter - "GPU ~24 ms, the CPU share
    ~19 ms beside it", ~30-35 tok/s plain.  19 ms at 10% puts the crossover at 24/19 * 10% ~= 12.6%:
    Q8a's 10% HIDES with margin (the step is the card's ~24 ms).
  * mortar (b): DFlash-2 on, ~25% of the FFN on the CPU - "~20 plain (CPU-bound)".  25% is past the
    crossover: cpu_ms(25%) ~= 19 * 2.5 = 47.5 ms -> ~21 tok/s, the plan's ~20 CPU-bound figure.

THE ARITHMETIC is gl0-8's: one ffn_share call's stats are the share's wall time and MACs, and the
share's work is linear in the share, so one measured point calibrates the whole line (the model
refuses a non-positive measurement rather than guessing).
"""
from __future__ import annotations

# Muse Glimmer 1.5 30B's FFN geometry (ref/PLAN-glimmer.md section 3: SwiGLU 6656 -> 19,968).
N_EMBD = 6656
N_FF = 19968

# The plan's initial calibration (ref/PLAN-glimmer.md:291-292); the mortar card batch's measured
# figures replace them (slice_share_row in the batch feeds this module's functions).
MORTAR_CARD_MS = 24.0        # the card's ms a step beside the slice, mortar (a)'s figure
MORTAR_CPU_MS_AT_10PCT = 19.0  # the CPU share's ms at a 10% share, mortar (a)'s figure


def ffn_macs(share: float, n_embd: int = N_EMBD, n_ff: int = N_FF) -> int:
    """The MACs one token's FFN share does a layer: gate + up over the share's rows (2 * share *
    n_ff * n_embd) and the partial down over the share's columns (share * n_ff * n_embd).  The join
    at down's reduction is the runtime's, not the slice's - it adds no MACs here."""
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"share {share} is not in [0, 1]")
    return int(round(3 * share * n_ff * n_embd))


def macs_per_ms_from_stats(ms: float, macs: int) -> float:
    """The CPU's throughput from one ffn_share call's CpuSliceStats (cpu_slice.hpp's {ms, macs})."""
    if ms <= 0.0 or macs <= 0:
        raise ValueError(f"a share's stats must be positive to calibrate the line (ms={ms}, macs={macs})")
    return macs / ms


def cpu_ms(share: float, macs_per_ms: float, n_embd: int = N_EMBD, n_ff: int = N_FF) -> float:
    """The CPU's ms a step's share costs at a measured throughput - the share's work is linear."""
    if macs_per_ms <= 0.0:
        raise ValueError(f"macs_per_ms must be positive, got {macs_per_ms}")
    return ffn_macs(share, n_embd, n_ff) / macs_per_ms


def step_ms(card_ms: float, cpu_ms: float) -> float:
    """One step's wall time with the CPU computing beside the card: the overlap is a max - while the
    CPU's time fits under the card's it hides; past the crossover the step is the CPU's."""
    if card_ms < 0.0 or cpu_ms < 0.0:
        raise ValueError("times must not be negative")
    return max(card_ms, cpu_ms)


def max_hiding_share(card_ms: float, macs_per_ms: float, n_embd: int = N_EMBD, n_ff: int = N_FF) -> float:
    """The largest share whose CPU time still hides under the card's: cpu_ms(s) = card_ms.  At or
    below it the step is the card's; above it, every extra point of share is CPU time on the step."""
    if card_ms < 0.0:
        raise ValueError(f"card_ms must not be negative, got {card_ms}")
    return card_ms * macs_per_ms / ffn_macs(1.0, n_embd, n_ff)


def rows_for_share(share: float, n_ff: int = N_FF) -> int:
    """The share's row count over n_ff (rounded; a positive share is at least one row, share 1 the
    whole FFN, share 0 none).  The window [j0, j1) of that many rows is the planner's pick - any
    contiguous window works, the join is exact for every one (cpu_slice.hpp's note)."""
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"share {share} is not in [0, 1]")
    rows = int(round(share * n_ff))
    if 0.0 < share < 1.0 and rows == 0:
        rows = 1
    return rows


def rows_for_share_q8(share: float, n_ff: int = N_FF) -> int:
    """rows_for_share rounded to a multiple of 32 rows: the q8_1 form (ffn_share_q) quantises act
    in 32-value blocks, so its window must be a multiple of 32 - cpu_slice.cpp's ffn_share_q refuses
    any other (NITS-141 gl0-9-tuning M1: rows_for_share's round(share * n_ff) is generally not one,
    10% of 19968 is 1997).  Rounding moves the share by at most 16/n_ff of a point (0.08 at
    Glimmer's 19968 rows); a positive share stays at least one 32-row block.  The wiring that feeds
    ffn_share_q (GL1.2's planner, the mortar slice_overlap bench) takes its rows from here."""
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"share {share} is not in [0, 1]")
    rows = rows_for_share(share, n_ff)
    if rows == 0:
        return 0
    return max(32, int(round(rows / 32)) * 32)


def evaluate(card_ms: float, macs_per_ms: float, shares, n_embd: int = N_EMBD, n_ff: int = N_FF) -> list:
    """The batch's table: per candidate share, the CPU's ms, the step's ms and whether the CPU hides
    (the plan's Q8 figures are read off this).  shares: an iterable of fractions in [0, 1]."""
    out = []
    for s in shares:
        c = cpu_ms(s, macs_per_ms, n_embd, n_ff)
        out.append(dict(share=s, cpu_ms=c, step_ms=step_ms(card_ms, c), hides=c <= card_ms))
    return out


def mortar_initial_calibration() -> dict:
    """The plan's own figures as throughput + crossover (ref/PLAN-glimmer.md:291-292) - what the
    tuning row's cpu_slice_share = 0.10 initial rests on, until the mortar batch measures it."""
    macs_per_ms = macs_per_ms_from_stats(MORTAR_CPU_MS_AT_10PCT, ffn_macs(0.10))
    return dict(card_ms=MORTAR_CARD_MS, macs_per_ms=macs_per_ms,
                max_hiding_share=max_hiding_share(MORTAR_CARD_MS, macs_per_ms))