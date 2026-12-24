# Testing Saguaro on a Tesla P100

The setup accepts a Tesla P100 (compute capability 6.0, GP100) for Qwen3.8-Flash-Next and Qwen4 and warns loudly:
**no P100 has run these models for us yet.** The sm_60 kernels below were checked for correctness on a Tesla P40
(sm_61 runs sm_60 code), where FP16 runs at 1/64 rate, so neither their speed nor their real-card behaviour is
measured. If you own a P100, the steps here take about 30 minutes and tell us whether it works and how fast.

## What is different on a P100

GP100 runs FP16 at twice its FP32 rate (packed `half2` FMA), has no tensor cores and no `dp4a` (the P40's int8 dot).
On a card of compute capability 6.0 the engine turns on, by default:

| Setting | What it does | Off |
|---|---|---|
| `SAGUARO_HGEMM_SM60` | the prompt read's FP16 GEMMs (dense projections and routed experts) as cuBLAS FP16-compute GEMMs: FP16 sums over K chunks of 512, each chunk added in FP32, an overflowed chunk recomputed in FP32. The engine logs `prefill gemm: FP16 GEMMs on HFMA2` | `=0` |
| `SAGUARO_SELECT_SM60` | the sparse-attention block scores (the indexer's selection on long prompts) on a tiled `half2` kernel, rows scaled by powers of two, FP32 between 16-product FP16 sums. The engine logs `qsa select: HFMA2 scorer` | `=0` |
| (with `SAGUARO_HGEMM_SM60` on, every card a P100) | the routed experts' prompt products take the FP16 route instead of MMQ. The engine logs `prefill: the routed experts' prompt products take the FP16 route` | `SAGUARO_PREFILL_MMQ=1` |

`dp4a` everywhere else goes through the bit-exact VMAD form (`engines/qfn/include/saguaro_qfn/kernels/dp4a.hpp`), as on every
pre-sm_61 build. Neither FP16 path gives the FP32 path's exact bits, so the KL check below is the one that counts.

Put any of the `=0` switches in your config's `env` block to fall back if something looks wrong, and tell us which one.

## 1. Build

A P100 needs a CUDA **12.x** toolkit (CUDA 13 dropped sm_60). The setup picks the arch from your card; by hand:

    cmake -S engines/qfn -B build-p100 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=60
    cmake --build build-p100 -j --target strata gemm_h16_parity qsa_select_bench     # (target `strata` builds saguaro-qfn)

## 2. Kernel checks (no model, a minute)

    build-p100/gemm_h16_parity --bench
    QSA_BENCH_FAST_BAR=1e-3 build-p100/qsa_select_bench --parity
    build-p100/qsa_select_bench --bench

`gemm_h16_parity` must end `OK` (every shape: no non-finite output, error against FP64 within 4x the FP32 call's plus
4e-3). Its `BENCH` lines are the number we most want: the HFMA2 route against the FP32-accumulate call, per shape. On
a P100 we expect roughly 1.5-2x; below 1.0x means the switch should default off on your card.

`qsa_select_bench --parity` prints the selections against FP64; `--bench` the scorer's time with and without the
HFMA2 kernel (`SAGUARO_SELECT_SM60=0` for the other arm).

## 3. KL against the FP32 path (one model, ~15 minutes)

Stop the server first (one engine per card). Take the model file and pack folder from your `saguaro-<model>.json`
and run the engine's generate mode three times on the same prompt - the FP32 reference twice (its own run-to-run
spread is the floor) and the default once. `--max-new 1 --logits-stride 64` dumps every 64th row of the prompt read
itself, so the rows compare the prompt path the switches change:

    TOK=$(python3 -c "import random; r=random.Random(7); print(','.join(str(r.randrange(1000,200000)) for _ in range(8192)))")
    run() { build-p100/saguaro-qfn --native MODEL.gguf --pack PACK_DIR --tokens "$TOK" --max-new 1 \
              --logits-stride 64 --max-context 16384 --greedy --spec 3 --prefill 2048 --dump-logits "$1" 2>&1 | tail -3; }
    SAGUARO_HGEMM_SM60=0 SAGUARO_SELECT_SM60=0 run off.bin
    SAGUARO_HGEMM_SM60=0 SAGUARO_SELECT_SM60=0 run off2.bin
    run on.bin
    python3 tools/card_tests/p100_kl.py --ref off.bin --test on.bin --floor off2.bin

8192 tokens passes the selection budget, so the HFMA2 scorer runs too. PASS: the mean KL within 1.5x the floor's (or
below 1e-3 nats). Each run also prints its prompt-read time: the `on` run's against the `off` runs' is the speed-up.

## 4. Real use

Start the server as the setup made it and use it for a while: a long prompt (50K+ tokens) and a long answer. Watch the
log for the three lines above and for any `illegal memory access`, NaN or garbage text.

## What to send back (a GitHub issue)

- `nvidia-smi -q | head -40` (card, driver, clocks, ECC) and `nvcc --version`
- the full output of step 2 (`gemm_h16_parity --bench`, both `qsa_select_bench` runs)
- step 3's `p100_kl.py` lines and the three runs' prompt-read times
- from step 4: prompt-read and answer tokens/s from the server log, and anything that went wrong

Until a P100 report like this comes in, the P100 has no row in the README's tested-on table.
