# tools/bench - the card benches

Card-side measurement tools.  Nothing here runs on a worktree agent box: each tool builds on a card
host and runs there, in its own window, under that host's rules (ref/CARD-TESTS.md).  This README
carries the exact build and run command per host for each tool.

## vmm_remap_bench - the P2.5 remap-binding micro-benchmark (CB0)

`vmm_remap_bench.cu` answers ref/ARCH-saguaro.md section 20 (risk R3): is remapping a conversation's
physical chunks into a row's fixed VA window (5.5) cheap and safe enough on each backend and OS?  It
prints the items 1-5a figures, the pass/fail verdict per backend (REMAP or POINTER-TABLE, with the
reasons), and writes the raw CSV that `REPORT-vmm-remap.md` (P2.5's exit) is built from.  The `--selftest`
(ARCH 5.5) is the engine's load-time self-test, adopted onto the shared core (P2.5, PLAN-p25-merge): its
step 1 IS `binding_selftest_map_checksum_unmap()` (runtime/mem/include/saguaro/mem/binding_selftest_core.hpp -
the same code the engine's load probe runs, device pin and fail-fast inherited), step 2 keeps the bench's
richer on-card step around it (captured-graph replay across a remap, kernel-side checksum, the
`--selftest-n` window).  The builds therefore compile the engine's VMM layer
(engines/qfn/src/core/vmm.cpp) into the tool.  CUDA and HIP from one source (include/saguaro/hip_compat).
About 40 minutes of card time per host; one host per window, in parallel where the hosts allow.

### Build (per host, from a checkout of the branch; `mkdir -p scratch` first - the outputs land there)

| host | command |
| --- | --- |
| mangonel (T4, sm_75, CUDA 13.x) | `nvcc -O3 -std=c++20 -arch=sm_75 -pthread -Iengines/qfn/include -Iruntime/mem/include -o scratch/vmm_remap_bench_t4 tools/bench/vmm_remap_bench.cu engines/qfn/src/core/vmm.cpp` |
| mangonel (the sm_61 binary, CUDA 12.x toolkit) | `<cuda-12.x>/bin/nvcc -O3 -std=c++20 -arch=sm_61 -pthread -Iengines/qfn/include -Iruntime/mem/include -o scratch/vmm_remap_bench_p40 tools/bench/vmm_remap_bench.cu engines/qfn/src/core/vmm.cpp` - CUDA 13 dropped Pascal, so the sm_61 build needs mangonel's 12.x toolkit (or Paul's own, copied over) |
| mortar (RX 9070 XT, gfx1201, ROCm) | `hipcc -O3 -std=c++20 --offload-arch=gfx1201 -DMAYA_USE_HIP=1 -DSAGUARO_USE_HIP=1 -Iinclude/saguaro -Iinclude/saguaro/hip_compat -Iengines/qfn/include -Iruntime/mem/include -pthread -o scratch/vmm_remap_bench_mortar tools/bench/vmm_remap_bench.cu engines/qfn/src/core/vmm.cpp` - needs a ROCm that ships hipMemCreate / hipMemMap (the engines' own configure check asks the same); `-DSAGUARO_USE_HIP=1` selects vmm.cpp's HIP branch, `-Iinclude/saguaro/hip_compat` lands its and the shared core's `<cuda_runtime.h>` includes on the compat layer |
| Windows | later: one CUDA run when a card is available (the 12-09 tester's machine or the CI Windows runner with a GPU); until then Windows uses pointer tables by rule (PERF-7, Q11) |

Build for the card the binary runs on only - the tool queries VMM support at run time and prints the
granularity it finds, so a binary built for the wrong arch still reports honestly, but build clean.

### Before each run (the host rules, ref/CARD-TESTS.md)

- **mangonel**: CLAIM line in /tmp/gpu-status; clocks locked (`llm-gpu-clocks lock`, PERF-6 - section
  20 locks 1590); never stop, restart or reconfigure llama-swap: unload the local model
  (`POST /api/models/unload/<model>`, own key) so the card is idle for the measurement.
- **Paul**: GPU 1 only, idle only (idle-check first, stop on his requests); never unload his API or
  stop his server - if GPU 1 is not idle, the run waits.
- **mortar**: CLAIM in mortar's /tmp/gpu-status; `POST /models/unload` on :8080 only if a model is
  loaded; own build dir and own paths; not clock-locked (the row in the report says so per run); when
  done, stop the bench, do not reload :8080, remove the CLAIM.

### Run (per host)

```sh
# mangonel - both sockets, one run each, clocks locked (section 20's two-card ask)
./scratch/vmm_remap_bench_t4 --device 0 --csv scratch/vmm_remap_mangonel_cuda0.csv
./scratch/vmm_remap_bench_t4 --device 2 --csv scratch/vmm_remap_mangonel_cuda2.csv

# mangonel, the sm_61 binary (Paul's verdict comes from this build, run on Paul's GPU 1 below)

# Paul - GPU 1 only
./scratch/vmm_remap_bench_p40 --device 1 --csv scratch/vmm_remap_paul_p40.csv

# mortar - HIP
./scratch/vmm_remap_bench_mortar --device 0 --csv scratch/vmm_remap_mortar.csv
```

The defaults are section 20's own: 200 repetitions after 20 warm-ups, window granules
{16, 64, 280, 1024, 4096}, 1000 graph alternations, pointer-table rows {1, 4, 8, 32}.  Every knob is
an option (`--help` lists them); the bars are constants in the source and are not options.

On a T4, add section 20's item 6 (the per-kernel estimate from the pointer-table numbers): pass
`--step-kernels K` with K the attention-kernel count per decode step from the engine's step profile
and `--step-rows R` the rows a step binds (4 by default).  The real T4 decode-step A/B with the
pointer-table variant is the engine's job (P3 item 6); the tool's figure is the cross-check.

The load-time self-test, adopted onto the engine's shared core (P2.5): `./vmm_remap_bench --selftest` -
step 1 runs the engine's `binding_selftest_map_checksum_unmap()` (the 10-iteration
map/checksum/unmap core, device pin + fail-fast inherited), step 2 the bench's richer on-card step
(captured-graph replay across a remap, kernel-side checksum); exit 0 passes, 1 fails; `--selftest-n N`
sets step 2's window in granules (default 64).

### Reading the output

- The header line: device, VMM support, the granule the driver reports (min / recommended / the one
  the bench binds in - HIP floors at the engines' proven 2 MiB step).
- Items 1-5a print one line each; `== pass bar (ARCH 20) ==` grades them: (a) bind/unbind 280
  granules <= 5 ms p99, (b) no blocking in item 2 and 5a passes (decode-like kernels within 1.02x
  their solo median, no timeline gap over 1 ms), (c) 1000/1000 bitwise, (d) first replay <= 1.05x
  steady; the fallback bar (pointer table <= 0.5 % of a T4 decode step at 1 and 4 rows, ~63 us; over
  it goes to Ken, D-025) is printed too.
- `VERDICT: REMAP` or `VERDICT: POINTER-TABLE` (with the reasons when it is not REMAP).  A card
  without VMM gets POINTER-TABLE by rule, items 1-4 skipped, item 5 still measured.
- The CSV (`--csv PATH`) is the raw record: one row per figure (`item,label,stat,value,note`), the
  header comment carries the device and driver.  `REPORT-vmm-remap.md` collects one table per card
  for items 1-5a, the verdict per backend and OS, and the raw CSVs (P2.5's exit; CB0 says which
  hosts then need p3-pointer-table).

Item 1's large-N rows skip with a note when N x granule would pass 3/4 of the free VRAM - run on an
idle card (the host rules above) and they should not skip; a skip in the report means the card was
not idle, not a finding.