# tools/ci - the shared quick check of a test box (T1), and the compile-only build matrix (D-014)

Two scripts, no hand-written build chains: `check.sh`, the T1 quick check below, and `build_matrix.sh`, the
two-toolchain CUDA build matrix at the end. Nobody writes wait loops, lock files or build chains by hand.

    check.sh --tree DIR --config FILE.json --gpus 0[,1,2] [--env K=V]... [--arg "--name value"]... [--drop --name]...
             [--ctx 16384] [--label TEXT] [--lock NAME]... [--target NAME]... [--no-build] [--build-only]
             [--timeout SECONDS] [--keep-learned]

What a run does:
1. **Build** - `ninja` in `DIR/build`, only what changed (the config's engine; `--target` names others, e.g. a test).
   A first build of a tree is configured with the box's options in `$SAGUARO_CI/cmake.args`. One build a tree at a time.
2. **Lanes** - `flock` on `$SAGUARO_CI/locks/gpuN` for every GPU asked (and on any `--lock NAME`, e.g. `--lock ram` for
   a model that fills the RAM). A busy lane is waited for; the kernel frees a lane when the script ends, however it
   ends. Three single-GPU checks run side by side; a 3-GPU check waits for all three.
3. **T1** (`t1.py`) - the model loaded once at a small context (`--ctx`, 16384 by default), three fixed greedy
   requests (a short question, a ~2K-token text to summarise, a code request), then:
   - the hash of the answers' token ids (`ids`) - equal hash = same answers;
   - the hash of the input tokens (`input`) - two runs asked the same thing when it is equal;
   - the engine's own figures of each request (DONE line: prompt tokens/s, decode tokens/s, drafts accepted) and its
     log's speed and layout lines;
   - one line appended to `$SAGUARO_CI/results.tsv`; the engine log, the config used and the token ids in `$SAGUARO_CI/logs`.

T1 answers "same tokens as the last release?" and "did the speed line move?" in a few minutes. It is never a
publishable speed: that is `./saguaro.sh --bench` (T2), run only when a T1 speed moves more than 3%, a default hot path
changed, or a number will be published.

The config is any `saguaro-<model>.json` a setup wrote. The same file serves every build: paths under its own `cwd` are
moved to `--tree`. `--gpus`, `--ctx`, `--env`, `--arg` and `--drop` change one run only, e.g.

    check.sh --tree trees/v1187 --config cfg/glm-s.json --gpus 0                        # the last release, 1 GPU + RAM
    check.sh --tree trees/batch --config cfg/glm-s.json --gpus 0,1,2                    # the batch on a split
    check.sh --tree trees/batch --config cfg/glm-s.json --gpus 1 --env SAGUARO_GLM_DFLASH_GPU_STAGE=1 --label glm-1424
    check.sh --tree trees/batch --config cfg/ds-xs.json --gpus 0,1 --arg "--tp 2" --lock ram

The expert profile a start reads and rewrites (GLM, DeepSeek) is each run's own copy of the build's shipped one, so
two runs begin alike and lanes never share it (`--keep-learned`: the config's own file).

What a start measures once and keeps decides where experts run - and so the answers of a layout with a RAM tier.
T1 therefore gives every build the box's one copy of GLM's CPU-lane timing (`$SAGUARO_CI/learned/glm-cpu-cal.txt`, kept
from the first run that measured it) and sets a GLM pack folder's learned files aside (`vram-late.txt`, `slots/`).
Without that, two builds of the same source answer differently on one GPU + RAM. Compare a one-GPU run only with a
run on the same card number (GPU 0 and GPU 1 answer differently), and run GLM lanes one at a time (`--lock cpu`):
they share the pack folder and the CPU lane. DFlash2 drafting on a split is not steady between two runs of one build
on V100s: its hash proves nothing there.

Layout of `$SAGUARO_CI` (default `~/saguaro-ci`): `check.sh t1.py prompt2k.txt` (copies of this folder), `cmake.args`,
`python` (a link to a venv with the server's packages), `repo` (a clone fed by bundles) with its worktrees in
`trees/`, `cfg/` (the configs), `locks/`, `logs/`, `results.tsv`.

A new tree on a box that cannot reach the remote: bundle on the other PC, `git -C repo fetch <bundle>
"refs/heads/*:refs/heads/bx/*"`, then `git -C repo worktree add --detach ../trees/NAME bx/BRANCH`. A tree that only
moves to another commit (`git -C trees/NAME checkout --detach <commit>`) rebuilds only what changed.

## build_matrix.sh - the two-toolchain build matrix (D-014), compile-only

D-014's "both in CI", the compile half: nothing here runs on a GPU - no ctest, no engine, no nvidia-smi; the card
runs (12.x on the P40, 13.x on the T4) stay the manager's.

    build_matrix.sh [--tree DIR] [--out DIR] [--only old|new] [--dry] [--jobs N]
                    [--old-nvcc PATH] [--new-nvcc PATH] [--archs-old LIST] [--archs-new LIST]
                    [--llama-dir DIR] [--host-compiler CC] [--no-qfn]

One leg per supported toolkit, as D-014 splits them. The **old** leg - the newest CUDA 12.x found, probed as the
setup probes (PATH, `$CUDA_PATH`, `/usr/local/cuda*`, `/opt/cuda*`) - configures and builds the engines for the
pre-Turing tier, `--archs-old`'s default `60;61;70` (the P40's 61, the experimental 60, the V100's 70: CUDA 13
dropped sm_70 and older). The **new** leg - the newest CUDA 13.x - builds `--archs-new`'s default
`75;80;86;89;90;120` (T4, A100, RTX 30, RTX 40, H100, RTX 50). Each leg is a real `cmake` configure of the tree
(`MAYA_ENABLE_CUDA=ON`, saguaro-qfn's sub-build - engines/qfn, add_subdirectory since P1.3 - when a llama.cpp
checkout is at `--llama-dir`, else `TREE/third_party/llama.cpp`; without one, `-DMAYA_NATIVE_EXPERTS=OFF` and no
saguaro-qfn in a real build) plus
a build of every engine target the arch list can produce - `maya` (saguaro-glm), `maya-ds4`, `maya-hy4`,
`saguaro-ik2`, `saguaro-ling` (61+), `maya-mm3` (70+), `saguaro-qfn`. Between configure and build,
`tools/check_qfn_dlcm.py` reads the leg's own command database (issue #30): the old leg's Pascal configure must
carry `-Xptxas -dlcm=ca` on the Maya engines' targets and none of it on saguaro-qfn; the new leg's carries it
nowhere (`<leg>-dlcm.log`; a SKIP - no CUDA, no ninja - is named, not failed). `--dry` keeps the configure real
and makes the build a `-n` dry run - nothing compiles. Build dirs and logs under `--out` (default
`TREE/scratch/build-matrix`: `<leg>/`, `<leg>-configure.log`, `<leg>-dlcm.log`, `<leg>-build.log`). A leg whose
toolkit is not installed is skipped with a warning (`--only` naming it fails); a CUDA 13 toolkit with a
pre-Turing `--archs-new` is refused up front, as the setup refuses it (`cuda_arch_refusal`). Exit: 0 every leg
that could run built, 3 a leg failed, 64 usage.

Every CUDA target embeds PTX for its newest arch (the CMakeLists' `<max>-virtual` append, the unknown-card
path), so a card newer than the list JIT-compiles that PTX instead of failing with no image for it - the leg's
`-gencode` lines carry `arch=compute_<max>,code=compute_<max>` beside the SASS.
