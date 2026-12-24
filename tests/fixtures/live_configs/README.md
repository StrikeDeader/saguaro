# tests/fixtures/live_configs - the live-config migration's fixtures (1.4 P6 item 10)

The four production hosts' configs the plan names (PLAN-p6-live-config-migrate.md item 3: "copies of our
real configs - mangonel's Qwen4 1M x16, mortar's HIP Qwen4 + GLM Turbo, Paul's 2x512K, the Mac's Metal
UD-Q4_K_XL - each migrated, with the expected output checked in"), each in its 1.3.x form, with the
migration's expected output and report beside it:

  * `<name>.json`          - the config as 1.3.x leaves it (the input);
  * `<name>.migrated.json` - what `tools/migrate_live_config.py`'s `migrate()` gives (the expected output);
  * `<name>.report.txt`    - every key's fate, the report the dry run prints (the plan's "kept AND
                             reported"; the REPORT the run writes names every key moved/dropped/kept per
                             fixture from these).

`tools/test_migrate_live_config.py`'s Fixtures class runs the migration over each input and pins all
three files.  CPU only - no config here is ever run; the `/opt/llm/...` paths inside are the configs' own
text (the fixtures are copies, never executed).

## Provenance, fixture by fixture

The live configs live on the hosts (`/opt/llm/saguaro/saguaro-*.json`), outside this worktree; the plan's
run rules keep everything in-tree, so the fixtures are built the way `tests/fixtures/mem_planner/`'s were
(commit `d83d217d29`: "every figure cited to its in-tree source").  Only mangonel's is a true copy.

  * **mangonel-qwen4-1m-x16** - the REAL live config, verbatim: `ref/saguaro-qwen4-35b-a3b-ud-q4_k_xl.json`
    (the manager's read-only copy; identical to the mem_planner commit `76989e423e`'s
    `mangonel-config.json` bar `SAGUARO_GDN_KEYHEAD`, which the ref copy carries).  4x Tesla T4 (sm_75),
    CUDA, `--max-context 1048576`, `parallel` 16 - the plan's "Qwen4 1M x16".  The migration drops exactly
    one key: `SAGUARO_MMQ_DIRECT=1`, the sm_75 row's own value (`tuning/qfn.toml`; the engine injects the
    same `setenv(..., 0)` from `engines/qfn/src/core/nv_defaults.cpp:36-55`); the other 49 keys are kept
    and reported (the T4 box's env has run the table through its config since 0.1.45 - `nv_defaults.cpp:38`
    - and `tools/qfn_fit.py`'s T4_ENV gate still writes `SAGUARO_MMQ_DIRECT` today).

  * **mortar-qwen4-hip** - RECONSTRUCTION of mortar's Qwen4 config (the plan's "mortar's HIP Qwen4"):
    one RX 9070 XT (gfx1201), 2 conversations x 1048576, `parallel` 2 (`tests/fixtures/mem_planner/
    mortar.txt`'s figures; commit `76989e423e`: "mortar's 512 MiB reserve since 12-16" = the headless
    rule of `saguaro.py`'s `gpu_reserve_mib`).  The env is what `saguaro.py`'s Qwen4 compiled setup writes
    on this layout (`saguaro.py:12516`'s base `{SAGUARO_NO_LARGEPAGES, SAGUARO_MMQ_KQ}` +
    `tools/qfn_fit.py`'s `layout_env` -> `GENERIC_ENV` alone: no split on one card, no T4 keys, no Pascal
    keys, one socket); the args are the same writer's (`qwen4_args` in `scratch/build_fixtures.py`'s
    header cites them).  The gfx12 speed table the engine injects itself (`arch_defaults.cpp:14-47`, the
    `tuning/qfn.toml` gfx1200/gfx1201 row) is NOT in the config's env - the box never ran it through the
    config the way mangonel ran the sm_75 table - so all 9 keys are kept and reported, none dropped.

  * **mortar-glm-turbo** - RECONSTRUCTION of mortar's GLM-5.3-Flash Maya-L config with Turbo on (the
    plan's "+ GLM Turbo"; `docs/AMD_SAGUARO.md:10`: Maya-L loads and answers on the RX 9070 XT; D-034:
    "mortar GLM Maya-L").  The 1.3.x Turbo is the page button's record: `serve/models.py`'s `turbo_enable`
    note (`since`/`before`/`args`/`env`/`parallel`/`applied`) around the config's env + `TURBO_ENV["glm"]`
    (`SAGUARO_GLM_MISS_SKIP_W=0.16`, `SAGUARO_GLM_MISS_SKIP_FROM=23`, `SAGUARO_GLM_RESIDENT_TOPK=4`,
    `serve/models.py:1290`); the base env is `saguaro.py`'s `write_config` HIP branch (the reserve, the
    16 GB headroom, the single-card `SAGUARO_GLM_SPLIT=0`, the gfx1201 hipBLASLt tables under
    `tools/hip/`).  The config name the setup writes is `saguaro-l-hip.json` (`glm_config_stem` +
    `BACKEND_SUFFIX`, via `config_names.locate`).  The migration changes NOTHING here and reports all 9
    keys: no GLM tuning row exists yet (`tuning/glm.toml`'s rows are empty as of today), the Turbo levers
    have no home in the tuning table (P6 item 8's registry landed in this tree and scopes the button's
    engine settings out - they are the model's start, not a per-request level - so the levers stay
    homeless and kept), and the note itself is the live button's undo record - item 8's 1.4 declaration
    (`settings.turbo {available, level}`, D-034) is written by the registry's own migration
    (`migrate_turbo_config`) beside this one, and rewriting the note here would break `turbo_disable`.  The `since` timestamp and
    the pack folder's name are the fixture's own (the live note's exact text is not in the tree).

  * **paul-qwen4-2x512k** - RECONSTRUCTION of Paul's Qwen4 config (the plan's "Paul's 2x512K"): Tesla
    P40 (sm_61), CUDA 12 (`docs/RELEASE-CHECKS.md`: "Paul's box | Tesla P40 (sm_61, CUDA 12 ...)"), 2
    conversations x 524288, `parallel` 2 (`tests/fixtures/mem_planner/paul.txt`), the file name
    `saguaro-qwen4-35b-a3b-ud-q4_k_xl.json` (`release_gate.py`'s `P40_CFG`).  The env: the setup's base +
    `GENERIC_ENV` + `PASCAL_ENV` (`tools/qfn_fit.py`: the two Q8 keys, "belt-and-braces - kept, because
    test_setup_qfn pins the generated config"); the args from the same Qwen4 writer, the 1024 MiB Pascal
    reserve (`gpu_reserve_mib`: "1024 on those when every card is Pascal sm_6x - the 2026-11-23 P40
    batch").  None of the 11 keys is a tuning row value (the sm_61 row's six names - PATTN_SM60,
    DENSE_F32, KQ_SPLIT, EXPERT_V2K, SM75_Q8ROWS1, SM61_EXPERT_GRP - are what the ENGINE injects for
    sm_61, `nv_defaults.cpp:69-107`), so all 11 are kept and reported, none dropped.

  * **mac-qwen4-metal** - RECONSTRUCTION of the Mac's Qwen4 config (the plan's "the Mac's Metal
    UD-Q4_K_XL"): M2 Max 32 GB, QFN's Metal engine `build-metal/qfn/saguaro-qfn` (`docs/METAL.md`:
    "Qwen4-35B-A3B runs on the Mac on QFN's Metal engine"), 2 conversations x 1048576 - the recommendation
    (`tests/fixtures/mem_planner/mac.txt`: "2 conversations x 1048576 context (the recommendation),
    parallel 2").  The env is `saguaro.py`'s Metal writer (`set_up_qwen4_compiled_metal`, `saguaro.py:12963`:
    `SAGUARO_METAL_STREAM=1` - UD-Q4_K_XL streams on 32 GB, `docs/METAL.md:29-31` - the 14.4 GB arena
    `mac.txt`/`METAL.md` measure, the profile save); the args the same writer's (`saguaro.py:12941`:
    `--spec 2`, `--expert-cache 64`, `--mmap-experts`, `--mtp` for the drafting the setup measures).  All
    3 keys are unknown to the tuning table (Metal has no arch-default row) - kept and reported.  The
    drafting-on and text-only (no vision block) readings are the fixture's assumptions, disclosed.

## Rebuilding

`scratch/build_fixtures.py` (untracked, the house pattern) rebuilds all five from these sources and
rewrites the three files per fixture; the committed outputs are what `tools/test_migrate_live_config.py`
pins.  When `tuning/*.toml` grows a row (P6 items 3/6) or a family's rows fill in, the fixtures' expected
outputs change with it - the test fails by design, and the diff is the review.