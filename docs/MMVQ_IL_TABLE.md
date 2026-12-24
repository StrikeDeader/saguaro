# MMVQ IL tables - the interleaved decode kernels' rows-a-warp map

The QFN engine's interleaved (IL) decode kernels (native_mmvq.cu's IL family) load each weight block once and dp4a it
against every column of a multi-row window.  Which shapes take them, and how many rows a warp, is a per-card measured
fact: a table cell `(type, ncols, n_out class) -> rows a warp` (0/1/2/4; 0 = native_mmvq's own kernels).  Every cell
is bitwise the same output as native_mmvq (mmvq_il_parity pins it on the card, q8il_rows_test the Q8_0 body on the
CPU), so a table is only speed - a wrong cell costs time, never tokens.

## Where the tables live

- `engines/qfn/include/saguaro_qfn/kernels/mmvq_il_table.hpp` - pure header (no CUDA): the tables, the lookup
  (`rows_for`), the per-card switches, and `arch_allowed` (whether a card takes the IL kernels at all).  Moved out of
  native_mmvq.cu by arch-nv-gating step 4 so the map can be printed and pinned without a card.
- `engines/qfn/src/kernels/cuda/native_mmvq.cu` - the launch side: `native_mmvq_il_rows_for` delegates to
  `il_table::rows_for`, `il_arch_ok` asks `il_table::arch_allowed`, and `il_cc` refines a 12.0 card with 80+ SMs
  (RTX PRO 5000 / 6000, RTX 5080 / 5090) to the key 1201, its own table's.
- `engines/qfn/src/kernels/arch_kernel_map_test.cpp` - the test: prints the kernel per (architecture, quant type,
  path) for 6.0, 6.1, 7.0, 7.5, 8.6, 8.9, 12.0 (and 1201) and pins the invariants below.  No card, no GPU.

## The tables and their measurements

| table | card it was measured on | rule |
|---|---|---|
| `kIlRowsShared` | RTX 3060 + RTX 5070 together (the fork tuned its own on an RTX 3090) | per cell the rows count (1/2/4) whose worse card still takes >= 3% off native_mmvq, else 0; unmeasured classes take a neighbour's value |
| `kIlRows_86` | RTX A4000 (143-dense, the engine's real shapes - the output projections have 6144 inputs) | worst measured shape under 0.97 of native_mmvq's time; the four older rows are the shared table's, Q3_K is new |
| `kIlRows_120` | RTX PRO 5000 Blackwell, 110 SMs (147-verify) | the 3% rule; only 12.0 cards with 80+ SMs (cc 1201) take it - the shared table was measured on an RTX 5070 (48 SMs) and stays that card's |
| `kIlRows_70` | V100-SXM2-32GB (two runs, mean; PR 1401) | the 3% rule |
| `kIlRows_60` | Tesla P100-PCIE-16GB (three runs, identical) | the 3% rule; Pascal has no dp4a (strata_dp4a: four vmad), so the kernels are compute-bound and more rows a warp win 15-35% on the large shapes |
| `kIlRows_61` | Tesla P40 (three runs: a cell is non-zero only where every run picked a rows count >= 3% under, ties to the twice-won count) | the 3% rule; the Q8_0 row is a design default, not card-measured (see below) |
| `kIlRows_75` | RTX 2080 Ti 22 GB (SM 1650 MHz) | the 3% rule; no one-column table - the engine's dedicated single-column kernels sum in another order and the gain was 0.5% |
| `kIlRows_75_qwen4` | Tesla T4, Qwen4-35B-A3B's head (248320 x 2048) | opus-pathb-perf micro/il_bench; every rows count bitwise the same |
| `kIlRows58_120` / `kIlRows58_61` | sm_120 measured (147-verify); sm_61's is Q8_0-only, a design default | 5-8 columns (a verify window of 5+ rows) |
| `kIl1Rows_61` / `kIl1Rows_86` / `kIl1Rows_75` | Tesla P40 / RTX A4000 / Tesla T4 (Qwen4-35B-A3B's Q6_K head only) | one column (the plain q8_1 blocks, no interleaved copy); Turing's applies only under `strata::geo::kQwen4` |

sm_89 (Ada) has no table of its own - nobody measured it (we have no such card) - so it takes the shared table, which
sits between the measured sm_86 and sm_120.

## The launch gates (`arch_allowed`)

sm_80 and newer always take the IL kernels.  Below 8.0 each card family has its switch, all ON by default:

- sm_70 (Volta): `SAGUARO_SM70_TABLE` (=0 keeps native_mmvq's kernels; PR 1401's author measured them on a V100-SXM2;
  the card confirmation rides the manager's V100 list).
- sm_75 (Turing): follows the sm_75 series - `SAGUARO_SM75_IL` =0/1 forces off/on, unset follows `SAGUARO_SM75_PERF`
  (on by default since K1).
- sm_60 (Pascal GP100): `SAGUARO_SM60_TABLE` (=0 keeps native_mmvq's kernels).
- sm_61 (Pascal GP102): `SAGUARO_SM61_TABLE` (=0 keeps native_mmvq's kernels).

Q8_0 is the exception: its sm_61 row ships default OFF (`SAGUARO_SM61_Q8IL=1` opts in) for 1.3.6 - the
p40-nonfinite-136 blocker made the P40's logits non-finite with the kernel on; the arithmetic itself is the per-row
kernel's own (q8il_rows_test pins the batched walk bit for bit), so the cause is this card's execution of the batched
kernel, not the math.  No other card has a Q8_0 row.

## Retuning a table

On the card: `mmvq_il_parity --bench --emit-table` prints the measured block in the source form of these tables
(2-4 columns, then 5-8, then one column).  Paste it into mmvq_il_table.hpp as `constexpr IlRows kIlRows_<cc>[]` and
add `{<cc>, kIlRows_<cc>, sizeof(kIlRows_<cc>) / sizeof(IlRows)}` to `kIlArch` (and the 5-8 / one-column blocks to
`kIl58Arch` / `kIl1Arch`).  Without a rebuild, `SAGUARO_MMVQ_IL_ROWS` overrides single rows (below).

## Environment overrides (no rebuild)

- `SAGUARO_MMVQ_IL_ROWS="type:ncols:r0,r1,r2,r3,r4;..."` - overrides single rows for every card (type = ggml type
  23/12/13/14/11/8, ncols 1-4, r* = rows a warp 0/1/2/4 for the five n_out classes: 512 / 2560 / 6144 / 10240 /
  12288+).
- `SAGUARO_MMVQ_IL_T1=0` - the one-column path off.
- `SAGUARO_MMVQ_IL_Q3K=0` - Q3_K keeps native_mmvq's kernels.
- `SAGUARO_MMVQ_IL_WIDE=0` - the 5-8 column path off.
- `SAGUARO_MMVQ_IL_120=0` - a big 12.0 card (1201) gets the shared table again.
- `native_mmvq_il_tune(rows)` (tests, benchmarks) - every `native_mmvq_il` call takes `rows` a warp, 0 = the table.

## Tests

- `arch_kernel_map_test` (CPU, no card): prints the map per architecture and pins the invariants - the tables differ
  where they were measured to (Volta vs Ampere at Q6_K 2560x10240), sm_89 takes the shared table, Q3_K's sm_86 row
  has no shared-table counterpart, 1201 takes kIlRows_120 where 120 takes the shared one, Q8_0 is off by default
  everywhere and 2 rows a warp from n_out 2048 up under `SAGUARO_SM61_Q8IL=1` on sm_61 only, the per-card switches
  move `arch_allowed` and nothing else, and `SAGUARO_MMVQ_IL_ROWS` overrides every card.
- On the card: `mmvq_il_parity` (the bitwise gate for every cell, T 1-8) and, for the Q8_0 rows, its Q8_0 cases.

The architecture-gating audit these tables feed - every `__CUDA_ARCH__` guard and compute-capability gate in the QFN
engine and src/ds4 - is docs/ARCH-NV-GATING.md.