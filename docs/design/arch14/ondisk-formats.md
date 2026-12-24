# arch14-ondisk-formats - every on-disk format the engines and the server write or read today

INVENTORY ONLY for the 1.4 architecture rework (Ken 12-06: binaries + one shared core/platform layer + nothing
machine-specific at build time). Every row is `file:line` in this checkout (saguaro/dev @ ec20e9978), what it
does, which engines it touches, and a suggested 1.4 handling. No code was changed.

`ref/` (glm.py, ling.py, load.py, upstream-llama.cpp/) holds the parity reference forward passes and the GGUF
loader - it writes nothing the engines read; not inventoried. Engine discovery and version strings are
handshake.md's subject; this doc covers what lands on the disk: packs and indexes, expert profiles, session and
slot files, calibration and tuning caches, the server's state and configs.

Engines: **QFN** `saguaro-qfn` (engines/qfn), line engines `saguaro-glm` / `saguaro-ds4` / `saguaro-mm3` /
`saguaro-hy4` / `saguaro-ik2` / `saguaro-ling` (src/), the Python server (serve/), setup and the launcher
(saguaro.py, setup.py), and the packing tools (tools/).

The headline finding: **three families of formats with three levels of discipline.** (a) Engine state files -
sessions, slots, restore points - all carry a magic, a version or an identity string bound to the engine version
and the model's geometry, and all *refuse* a mismatch: a new engine or a changed layout invalidates them by
design. (b) Pack and profile formats - some versioned (GGUF v3, `.strata` v1/v1.1, strata-pack v1, native_experts
v3/v4, STRP v1, LNGP v1, LRP2 v2, DSE1/HYE1/MMI1/HOT1 magics), some **plain text with no version at all**
(index.txt, ds4.txt, tensors.txt, mm3.txt, hy4.txt), and three expert-profile formats that are **raw binary with
no magic and no version** (DS4, MM3, IK2 - validated only by file size). (c) Server JSON state - some carry a
schema field (turn records `schema: 1`, tune history `schema_version: 1`, presets `"strata.preset/1"`, operator
profiles `schema_version: 1`, engine-component schema 1/2), some carry nothing (savings ledger, notes, sidecars,
settings, vision-memory, catalogs). Migrations that already exist: the savings ledger's `migrate()` (keeps
`*.migrated`), IK2's dual-read of the old `~/.maya/` calib path, the config name family's dual-read
(`tools/config_names.py`), the env rename migration (`tools/saguaro/migrate_configs.py`), the DS4 slot folder
move, the build-stamp target renames, and IK2's lt-picks copy into `var/`.

## 1. Packs and indexes

| file:line | what | engines | suggested 1.4 handling |
|---|---|---|---|
| tools/gguf_reader.py:17,90; tools/gguf_writer.py:1,86 | GGUF v3 (`GGUF_MAGIC` = "GGUF", version 3) - the standard container every GGUF model and the quantized output uses; the writer is minimal and includes Q2_0 | all | Keep - GGUF's own versioning is the model; 1.4's rule is only "never write a non-GGUF tensor file" |
| tools/exl3_pack.py:550 | the exl3 pack's `maya-exl3.gguf` is a hand-written minimal GGUF header (`<IIQQ` magic, 3, n_tensors, len(metadata)) | glm | Fine while the header stays a real GGUF; a 1.4 packer should emit it through gguf_writer, not a struct.pack |
| tools/strata_pack.py:42,215 | strata-pack v1: `manifest.json` carries `"format": "strata-pack", "format_version": 1`, plus `experts.bin`, `dense.bin`, `embd.bin` | qfn | Versioned manifest is the model to copy; keep `format_version` checked on read |
| tools/pack_layer.py:4-16 | one expert blob is exactly 1,382,400 B (Q2_0 gate_up/down codes + FP16 scales) - a fixed layout constant, no header | qfn | The size *is* the version; 1.4 should name it in the manifest so a layout change is a version bump, not a silent misread |
| src/strata_fmt/strata_pack.hpp:3-4,50 | `.strata` container v1: 4 KiB header (magic `STRATA\x00\x01`, flags, profile, 6x64 B section entries), S0 zstd JSON manifest, S3 carries a **v1.1 flag** (u16 VRAM load order); `sniff()` | ik2, hy4 (SQ packs) | Additive flag versioning - keep; 1.4 should declare the flag bits in one place (the manifest, not the header) |
| tools/strata/strata_pack.py:16 | the Python view of the same magic (`MAGIC = b"STRATA\x00\x01"`) | tooling | One definition, two languages today - 1.4's shared layer should own it |
| src/ik2/ik2_main.cu:173-182 | ik2 reads a `.strata` model through `strata_fmt::Pack::sniff` (seen as the GGUF) | ik2 | Keep; the sniff is the pack's only version gate |
| tools/iq_pack.py:280,447 | `native_experts.txt` index: first line `# strata pack index v3` (v4 when straddling shards) - the version lives in a **comment line** | qfn | A comment is not a field; 1.4 should parse a version key, not a `#` line |
| engines/qfn/src/core/native_dense.cpp:588 | QFN reads the pack's `index.txt` (fixed-size text records, ~150 KB for 1,079 tensors) | qfn | No version field at all - see §8 |
| engines/qfn/src/core/expert_source.cpp:1456-1458,1700-1701 | `experts.bin` (the native expert arena); a native pack without it maps every file `native_experts.txt` names; "CS-T" reads the GGUF shards in place | qfn | Keep; the three source modes should be one declared pack kind in 1.4 |
| engines/qfn/src/core/expert_source.cpp:5899,5907 | the shared expert-arena cache key hashes `manifest.json`, `index.txt`, `native_experts.txt` ("strata-shared-expert-arena-pack-v1") | qfn | Cache invalidation by content hash - good; keep, but the hashed set should be declared in the manifest |
| tools/ds4/pack.py:6-10,72,196,215 | DS4 pack `<model>/maya-ds4/`: `ds4.txt` (geometry, `key value` lines), `tensors.txt` (`file i name` / `t name dtype file offset bytes dims`), `engram.bin` (magic `DSE1`: int32 vocab, layers, max_ngram, n_heads, head_dim, ...) | ds4 | Text indexes with no version - see §8; `DSE1` is magic-only, fine while frozen |
| src/ds4/ds4_model.cu:514-538 | the engine reads `engram.bin` (not found / unreadable are typed errors) | ds4 | Keep |
| tools/ds4/pack_gguf.py:7-9 | the GGUF variant writes the **same** `ds4.txt`/`tensors.txt` layout, with `format gguf` as a key in ds4.txt and the checkpoint's tensor names | ds4 | `format` as a data key is the right idea; make it a required versioned field |
| tools/ds4/drafter_pack.py:5,10,87-88 | `dspark.bin` + `dspark.json` (every tensor listed: name, ...; the drafter's geometry in the json's "config") | ds4 | JSON sidecar is unversioned - add a schema key |
| tools/ds4/vision_pack.py:7,9-10 | `vision.bin` + `vision.json` (tensors copied 256-byte aligned + three marker rows; json lists every tensor) | ds4 | Same |
| tools/ds4/pack_ernie55.py:15,219 | `ernie55.bin` - tensors in the engine's layout (hyper-connection mixers) | ds4 | Same |
| tools/mm3/pack.py:6,10,13,111 | MM3 pack `maya-mm3/`: `mm3.txt` (`key value`), `tensors.txt` (`file i path` lines), `tokenizer/` (strata_tokenizer's layout + chat template) | mm3 | Same as DS4's text-index gap |
| tools/hy4/pack_gguf.py:8,11,15,19-20 | HY4 pack `saguaro-hy4/`: `hy4.txt` (`key value` from the GGUF's hy_v4_flash.* keys), `tensors.txt`, `engram.bin` (magic **`HYE1`** - a *different* engram magic than DS4's `DSE1`), `tokenizer/` | hy4 | Two engram formats with two magics and no shared definition - 1.4 should converge them or declare both |
| src/hy4/hy4_pack.hpp:7,197-198 | the engine reads HY4's `engram.bin` (`HYE1`: int32 vocab, modules, ngram, heads_per_ngram, head_dim, pad, table_rows; token_map[vocab]) | hy4 | Keep |
| saguaro.py:826 | `HY4_PACK_FILES` - the files a HY4 pack must contain (hy4.txt, tensors.txt, engram.bin, tokenizer/vocab.json, tokenizer/chat_template.jinja) | hy4, setup | The file list is a declared manifest in all but name; 1.4 should make it one |
| src/hy4/hy4_main.cpp:1950-1951 | `hy4.txt` keys `n_mtp`, `dfly_layers` read as option bits | hy4 | Keys are positional-by-name, unversioned - same gap as the other text indexes |
| tools/strata_tokenizer.py:298-303,534-568 | the tokenizer dir: `vocab.json`, `token_type.json` (optional), `chat_template.jinja` | all | JSON/jinja, unversioned; stable in practice - declare a schema key if it ever changes |
| saguaro.py:4733,4736-4740 | `sources.json` (`PACK_SOURCES`) - the pack's model files' sizes and times when it was built; `pack_stale` counts a model file written after the pack's index | all | This *is* the pack's invalidation mechanism - keep; 1.4 should fold it into the pack manifest |
| tools/maya_quant/quantize.py:1,5-6 | quantization writes an ordinary glm5next GGUF in the reference's tensor order (llama.cpp loads it; iq_pack packs it) | glm | Keep |
| tools/maya_quant/recipes/*.json | quant recipes (maya-s/m/l, s24, s-v1) - build inputs, not engine state | glm | Catalog data; move with the catalogs (§6) |

## 2. Expert profiles and learned state

| file:line | what | engines | suggested 1.4 handling |
|---|---|---|---|
| tools/make_profile.py:44 | `STRP` v1: magic `STRP`, version u32, then nl, ne, slots, n, n u16 ranked pairs | qfn, glm | Versioned - the model for the raw formats below |
| engines/qfn/src/core/expert_cache.cpp:89-101,173-209 | QFN reads STRP (version checked: "is a version %u profile but this engine reads version 1") and writes it (`--expert-profile-save`) | qfn | Keep |
| src/core/expert_cache.cpp:32-34,144; src/core/glm_fast_path.cu:4983 | the GLM side reads/writes the same STRP; `save_expert_profile` merges this run's routes + the usage file + the starting profile | glm | Keep |
| data/expert-profile-glm.bin (106,008 B), data/expert-profile-qfn.bin (196,632 B) | shipped STRP profiles (saguaro.py:939, 788) | glm, qfn | Shipped data - a 1.4 rename must ship both names for one release |
| saguaro.py:789 | `QWEN4_PROFILE` = data/expert-profile-qwen4.bin - **referenced but not in the repo** (generated or dead?) | qfn | See §9 |
| src/ds4/ds4_model.cu:27166; src/ds4/ds4_main.cpp:2531,3967 | DS4 `save_profile`: **raw uint32 [layer][expert] counts, no magic, no version** - written to `<pack>/expert-profile.bin` | ds4 | Add a header (magic+ver+nl+ne) or declare the size-only contract; renaming the file without a version field lets an old binary read a new file as counts |
| data/expert-profile-ds4.bin (61,440 B = 15,360 u32); tools/ds4/profile.py:1-3,10; tools/refresh_ds4_profile.py:1,74 | the shipped DS4 profile + its tools (`--profile-run/--profile-out RUN.bin`; refresh writes a "DS4 raw little-endian uint32 counts" proof record beside it) | ds4 | Same |
| src/mm3/mm3_model.hpp:41,247-248; data/expert-profile-mm3.bin (30,720 B) | MM3 profile: **uint32 [layers][experts], no magic** (`save_profile`; saguaro.py:748) | mm3 | Same |
| src/ik2/ik2_main.cu:414-415; data/expert-profile-ik2mini.bin (24,584 B), ik2small (147,464 B) | IK2 counts: **int32 n_layer, int32 E, then uint64 counts** - `SAGUARO_IK2_POP_OUT` writes, `SAGUARO_IK2_WARM` reads (saguaro.py:843, 12997) | ik2 | Same; the header is two int32s that *look* like dimensions but are not a version |
| src/ik2/ik2_main.cu:11157,11206,11220-11230 | IK2 hot file: magic `IK2HOT1` + int32 n_layer/E + float scores; `SAGUARO_IK2_HOT_FILE`, default `ik2-expert-hot.bin` beside the model's first file | ik2 | Magic-only, dimension-checked - fine while frozen |
| src/hy4/hy4_model.cu:8321-8322,8334,8515 | HY4 hot file: magic `HY4HOT1` + int32 n_layer/n_expert + float scores; `SAGUARO_HY4_HOT_FILE`, default `<pack>/expert-hot.bin` | hy4 | Same |
| data/hy4-expert-hot-Hy4-Flash-Maya-S.bin; data/hy4-hot-seed/*.bin (+README.txt) | shipped HY4 hot seeds (S/M/L/XS) | hy4 | Shipped data - rename = ship both names |
| src/ling/ling_sys.hpp:527-575; data/expert-profile-ling32.bin (83,984 B) | LING profile: magic `LNGP` + ver u32 + nl + ne + uint32 counts (`--profile`, saguaro.py:860, 13564) | ling | Versioned - keep |
| src/core/glm_fast_path.cu:4758-4762 | GLM usage file (`SAGUARO_GLM_USAGE`, opt-in): `expert_usage.txt`, "layer e:count" lines - **text, unversioned** | glm | Tooling input; declare a header line if it outlives 1.4 |
| tools/glm_expert_prior.py:1-11 | writes `<pack>/expert_prior.txt` ("layer e0 e1 ... e287") and `expert_counts.txt` from traces/usage | glm, tooling | Same |
| tools/glm_tier_replay.py:10-23 | replays a run's usage file to plan tiers | glm, tooling | Same |
| saguaro.py:5340-5343,5432-5435,5666 | the **learned** profile (`<pack>/expert-profile.bin`) is this install's: setup moves a shared copy in (`take_learned`) and re-wires a hand-set `--expert-profile` | glm, ds4 | Learned state in the pack folder is repack-fragile; 1.4 should keep learned profiles in install state (var/models/<name>) only - see §5 |

## 3. Session and slot files (conversation state)

All six engines keep conversations on disk so a returning chat is not re-read. All write under temporary names
first, all are capped (session_cap.hpp folder caps, LRU eviction, disk floors), all bind an **identity string**
to the file that names the engine version and the model's geometry - a mismatch means "foreign, damaged or not
mine" and the file is ignored, never migrated.

| file:line | what | engines | suggested 1.4 handling |
|---|---|---|---|
| engines/qfn/src/core/conversation_file.cpp:47-52 | QFN session file: magic `STRSESS\x01` + trailer `STRSESEND\x01`, v1 (`kVersion=1`) / v2 (`kVersionSplit=2`), 64 B header + 16 B trailer, little-endian IEEE-754 asserted | qfn | Versioned - keep; the two versions are one format family, declare both in 1.4 |
| engines/qfn/src/core/session_log.cpp:1,63,398,441 | QFN session log: format **v3** (`kVersion = 3`), 64 B header + A/B commit slots; a wrong version is refused ("unsupported version") | qfn | Keep - the only place a version *number* is checked on read |
| engines/qfn/include/saguaro_qfn/core/session_log.hpp:20 | `kSessionLogExt = ".sessionlog"` (vs `.session` for v1/v2) | qfn | Extension carries the version - keep, but declare the ext->version map once |
| engines/qfn/include/saguaro_qfn/core/conversation_file.hpp:27-37,74,86-111 | `SessionFileIdentity` (model + config fingerprints); "a file is bound to one engine version"; `session_model_fingerprint` = role, size, first+last MiB of every input | qfn | Identity-by-sampling is sound; 1.4 should make the binding a declared handshake field, not a file-internal string |
| engines/qfn/src/core/conversation_file.cpp:960; src/program/generate.cpp:11637-11674 | the identity's config digest includes `engine` (the engine version) and every resolved input (CLI, pack files, MTP) | qfn | Every engine bump drops all sessions **by design** - keep the behaviour, declare it |
| engines/qfn/src/core/session_dir.cpp:70,156-161 | the session dir is a folder, one file per conversation (`.session`), stale `.<name>.<hex>.tmp` files reclaimed at scan | qfn | Keep |
| serve/qfn_engine.py:245-253 | the server sweeps session dirs' stale `*.tmp` (a /proc scan for open files) | qfn | Keep; belongs to the platform layer's state folder in 1.4 |
| saguaro.py:10563,10619,11253 | setup points QFN at `<install>/var/sessions` (`--session-dir`) | qfn | Path convention - setup14 covers the absolute-path problem |
| src/core/glm_fast_path.cu:9914,10258,10354 | GLM slot: magic `MAYALST2` (v2), background writer (`slot_save_bg`) | glm | Magic-only (the "2" is in the magic) - keep |
| src/program/generate.cpp:1463-1466 | GLM slot identity: `maya-session-3 fmt= kv8= geo= mtp=` (or `maya-session-2 engine=MAYA_VERSION` with `SAGUARO_GLM_SLOT_ID_ENGINE=1`) | glm | Hand-rolled identity string - one of six; converge in 1.4 |
| src/program/generate.cpp:1498,1508-1560 | GLM slot `.meta`: magic `GMAYESS1` + identity + bytes + token count + picture hash | glm | Keep |
| src/program/generate.cpp:1400,1446,1575 | `SAGUARO_GLM_SLOT_DIR` (default `<pack>/slots`, **emptied at start** unless `SAGUARO_GLM_SLOT_KEEP=1`); RAM-only slots optional | glm | The setup keeps slots across runs by pointing the dir at install state (saguaro.py:5482) |
| src/ds4/ds4_model.cu:12128; src/ds4/ds4_main.cpp:1030 | DS4 slot: `DS4SLOT2` (.bin) + `DS4META3` (.meta) | ds4 | Magic-only versions - keep |
| src/ds4/ds4_main.cpp:975,1182,1611,1631 | slot naming `slot-<stamp>-<seq>.bin` + `.meta`; folder scan skips a `.bin` without its `.meta` | ds4 | Keep |
| src/ds4/ds4_model.cu:12566-12568 | DS4 identity: `maya-ds4-session-3 fmt= rows=...` (or `-2 engine=`) | ds4 | Same convergence as GLM |
| saguaro.py:8739-8747 | `SAGUARO_DS4_SLOT_DIR`; a config naming the old shared `<model>/var/slots` has the env popped so install state wins - **an existing migration** | ds4 | Keep until the last old config is gone |
| src/mm3/mm3_meta.hpp:22; src/mm3/mm3_state_gate.hpp:73 | MM3 slot `.meta`: magic `MM3STAT1`; the streamed-drafter section: magic `MM3DSPK1` (40 B header) | mm3 | Keep |
| src/mm3/mm3_model.cu:5008 | MM3 state id: `mm3-state-1 layers= kv= ix= kf= vf= rot=` | mm3 | Same convergence |
| src/mm3/mm3_main.cpp:539-559 | MM3 slot folder scan/cleanup (.bin + .meta + .tmp) | mm3 | Keep |
| saguaro.py:9655 | `SAGUARO_MM3_SLOT_DIR` via kept_conversations | mm3 | Keep |
| src/hy4/hy4_conv.hpp:27-31 | HY4 conv file: magic `HY4CONV2`; **conv1 (the 1.2.6 file) is not read - deleted as stale** | hy4 | The one place an old format was dropped without migration - acceptable for session state, note the precedent |
| src/hy4/hy4_main.cpp:768-780,810 | HY4: `conv-<hash>.bin` + `.meta` (magic `HY4STAT1`); pictures' conversations are not saved; KV streaming/drafter layouts read either's file | hy4 | Keep |
| src/hy4/hy4_model.cu:12143 | HY4 identity: `maya-hy4-session-1 engine= layers= ...` + pack file sizes | hy4 | Same convergence |
| saguaro.py:12397 | `SAGUARO_HY4_SLOT_DIR` via kept_conversations | hy4 | Keep |
| src/ik2/ik2_convs.hpp:43,100-175 | IK2 conv file: magic `IK2CONV1` **at both ends**, identity + tokens + snapshots + KV rows; `conv-<hash>.ik2c` | ik2 | Keep |
| src/ik2/ik2_main.cu:14797-14808 | IK2 slot identity built from the model's files | ik2 | Same convergence |
| saguaro.py:13012 | `SAGUARO_IK2_SLOT_DIR` via kept_conversations | ik2 | Keep |
| src/ling/ling_restore.hpp:26-27,176-180,355-375,474-478 | LING restore points: magic `LRP2`, `kRestoreFormatVersion = 2`, engine tag `"maya-ling-v2"`, 56 B fixed header (gguf_fp, ctx, kv_q8, rope_delta, nt/np/nk/nm, len_model/quant/eng); `<snaphash>.lingrp`, written via `.tmp`; version mismatch refused | ling | The most complete format of the six (magic + version + engine tag + geometry) - **the template 1.4 should copy for all session files** |
| src/ling/ling_main.cu:1080,2724,2837 | `--restore-dir` (empty = memory only) | ling | Keep |
| serve/mm3_vision.py:9,179; src/mm3/mm3_main.cpp:120-135; src/hy4/hy4_main.cpp:517-531 | the GENI pictures file: magic `MMI1`, int32 count, per picture int64 start + w/h + pixels - an engine *input*, written by the server's vision drivers | mm3, hy4 | Magic-only, no version; fine while the layout is frozen, add a version byte if it changes |

## 4. Calibration and tuning caches

| file:line | what | engines | suggested 1.4 handling |
|---|---|---|---|
| setup.py:1010-1011 | `settings.json` (~/.config/strata/settings.json, or %APPDATA%/Strata/) | setup | User config dir - keep; schema unversioned |
| setup.py:1033-1034,1062,1074-1076 | the calibration cache: `settings["calibration"][hardware_key]`, keyed by GPU+CPU+RAM+model+ctx+images - **invalidation is the key** | setup | Keep the keyed-cache idea; 1.4 should version the value shape |
| src/ik2/ik2_main.cu:6982-7001 | IK2 lane calibration: `~/.saguaro/ik2-offload-calib.txt` (+`.keep`), `SAGUARO_IK2_CALIB`, **dual-read fallback to the old `~/.maya/` path - an existing migration** | ik2 | Keep until the old path is gone; then one name |
| src/ling/ling_sys.hpp:635-674; src/ling/ling_main.cu:2836 | LING keyed per-PC calibration store (`key<TAB>k=v` lines), `--cal-file` | ling | Text KV, unversioned; the key carries the PC identity - same idea as IK2's |
| serve/server.py:3405,11934 | `vision-memory.json` beside the config - the vision tower's footprint cache, keyed by config fingerprint | mm3, hy4, glm | JSON, unversioned; keyed-cache invalidation - keep |
| engines/qfn/include/saguaro_qfn/prefill/gemm_autotune.hpp:13,79,252 | the GEMM autotune table: magic line `STRATA_GEMM_AUTOTUNE_V1 <gpu> <driver> <build>`, kept **beside the expert profile** (`beside_profile`) | qfn | Fingerprinted magic - keep; the "beside the profile" location should become a declared cache dir |
| engines/qfn/src/program/generate.cpp:5409-5412 | `SAGUARO_GEMM_AUTOTUNE=1` turns it on (off on Metal) | qfn | Keep |
| engines/qfn/src/prefill/gemm.cu:430-445,487 | the engine package's own `tuning/` folder beside the exe (for starts not through the launcher) | qfn | Path convention - 1.4's platform layer should own cache dirs |
| engines/qfn/strata_control/hipblaslt_tuning.py:39 | hipBLASLt tuning tables: `<arch>-hipblaslt-<version>.txt`, QFN magic `STRATA_HIPBLASLT_TUNING_V1` (the GLM side still says `MAYA_HIPBLASLT_TUNING_V1` - legacy-names §7.4) | qfn, glm | **Two magics for one format** - unify with a dual-read window |
| tools/hip/*.txt | shipped per-arch tables (gfx1100/gfx1151, `-glm-` and plain variants, per hipBLASLt version) | qfn, glm | Shipped data - the filename *is* the version key |
| engines/qfn/src/prefill/gemm.cu:667,714 | rocBLAS tables `<arch>-rocblas-<tag>.txt` | qfn | Same |
| src/ds4/ds4_lt.hpp:18 | DS4's measured hipBLASLt picks: `lt-picks.txt` (pack's, or `SAGUARO_DS4_LT_STORE`), each line a GPU kind + hipBLASLt version + kernel | ds4 | Text, version-by-line-content - keep |
| src/ik2/ik2_main.cu:11872-11876 | IK2's picks: `SAGUARO_IK2_LT_STORE` or the **legacy `lt-picks.txt` beside the GGUF** | ik2 | Legacy path still read - dual-read exists |
| serve/server.py:3553-3560 | the server copies an old beside-the-GGUF lt-picks.txt into `var/<gguf>-lt-picks.txt` - **an existing migration** | ik2 | Keep until the last old model folder is gone |
| engines/qfn/strata_control/tune_history.py:37,194 | tune history `history.jsonl`, `schema_version: 1` per line | qfn | Versioned JSONL - keep; additive-only rule |
| engines/qfn/strata_control/presets.py:34,45,81,203-208 | presets `~/.config/strata/presets/*.json`, `schema: "strata.preset/1"`, `active.json` index, trial history | qfn | Versioned - keep |
| engines/qfn/strata_control/profiles.py:26,44-45,121-123,150-166 | operator profiles `~/.config/strata/profiles/*.json`, `schema_version: 1`, `OVERRIDE_KEYS`, revisions (`.history/<name>/<rev>.json`) | qfn | Versioned - keep |
| engines/qfn/strata_control/engine_component.py:16-18,56,275 | component packages: `engine-component.json` schema 2 (schema 1 still loads) + optional `BUILD.json` | component path | The manifest pattern - handshake.md §7 says generalize it; on-disk side noted here |

## 5. Server state, configs and notes

| file:line | what | engines | suggested 1.4 handling |
|---|---|---|---|
| serve/savings.py:48-59,63-70 | the savings ledger: the install's ONE state file `var/state/token-savings.json` (shared by every config), `SAGUARO_SAVINGS_PATH` override ("off" = no file) | all | User data - **keep the path and name**; it is the one file a rename would lose |
| serve/savings.py:531-536,547 | `migrate()`: old ledgers (beside the running config, configs/, the install root) folded into the one file, each kept as `*.migrated`; the old price cache moves beside the new file - **an existing migration** | all | The migration pattern 1.4 should copy for every state file it moves |
| serve/savings.py:134,154-170 | the price cache `openrouter-prices.json` beside the ledger; price files are `{"as_of", "prices"}` (validated), refreshed by tools/refresh_prices.py | all | Unversioned JSON with a semantic `as_of` - keep |
| data/api-prices.json | the shipped price baseline | all | Catalog data (§6) |
| serve/turn_record.py:16,50,122-133 | turn records: JSONL, `schema: 1`, `<engine log stem>-turns.jsonl` beside the log (or `saguaro-turns.jsonl`) | all | Versioned - keep; additive-only |
| serve/models.py:50-53 | the notes: `.saguaro-switch.json`, `.saguaro-delete.json`, `.saguaro-last-good.json`; a pre-rename server's `.maya-*` notes are still read (config_names.note_paths) | all | Dual-read exists - retire the old names one release later |
| tools/config_names.py:1-2,24-25,31,83-85 | the config name family: setup writes `saguaro-<model>.json`; `maya-<model>.json` is **still found, never written**; `NOT_CONFIGS` excludes bench configs | all | The rename migration is done and working; 1.4 keeps dual-read until no old config exists |
| tools/saguaro/migrate_configs.py:2-10,28,44-54 | env-key migration: `MAYA_`/`STRATA_` -> `SAGUARO_` at any depth in a config's "env" (MAYA_ wins a clash) | all | Existing migration - run once, then the old names are dead |
| serve/models.py:1202-1211,1220-1230,1622 | every config save keeps the previous settings beside it (`<config>.prev`); removal cleans the sidecars | all | Keep; `.prev` is the only rollback |
| serve/server.py:12178,12187 | sidecars `<config>.shared-settings.json`, `<config>.turbo.json` | all | Unversioned JSON - declare schemas if they outlive 1.4 |
| saguaro.py:129,132,803 | `MAYA-BUILD.json` build stamps (build/, the vision build, QFN's vision build): what the engine was compiled from and for | all | Machine-specific fields (nvcc paths, GPU ids) - handshake.md §7 shrinks this stamp |
| saguaro.py:1354-1381 | stamp/config **target renames**: folders and stamps from earlier program names are rewritten in place at start - **an existing migration** | all | Keep until the last old build folder is gone |
| saguaro.py:10295 | `MOVED.txt` - the note left in a model folder's old var/ when an install took its state over | all | Keep; it is the human-readable half of the state migration |
| saguaro.py:10298-10333 | `kept_conversations` + `install_state`: this install's state per model is `<install>/var/models/<name>` (sessions, kept slots, **the learned expert profile**) | all | The state layout 1.4 should standardize on - packs keep no learned state |
| engines/qfn/src/program/generate.cpp:2108; src/program/generate.cpp:588 | Windows stall dumps `strata-stall-<pid>.dmp` / `maya-stall-<pid>.dmp` (legacy-names §7.6) | qfn, line engines | Diagnostic artifacts; no migration, but the two names should converge |
| tools/maya_bench.py:45-46 | bench coordination: `~/.saguaro/locks`, `~/.saguaro/hot` (note files, text) | tooling | Keep; tooling-local |
| tools/maya_import.py:20 | `.maya-verified.json` - the import record (sha256-matched files, by size and time) | tooling | Keep; the name is the old family - rename with the dual-read window |
| (absence) | `serve/response_store.py`, `serve/engine_stats.py` (in-memory), `serve/telemetry.py` (reads sysfs, stdout only), the web UI's localStorage (legacy-names §7.8) | - | Nothing on disk - not inventoried |

## 6. Shipped data, catalogs and test fixtures

| file:line | what | engines | suggested 1.4 handling |
|---|---|---|---|
| data/expert-profile-{ds4,glm,ik2mini,ik2small,ling32,mm3,qfn}.bin | the shipped starting profiles (§2 sizes) | ds4, glm, ik2, ling, mm3, qfn | Shipped data - a rename ships both names for one release |
| data/hy4-expert-hot-Hy4-Flash-Maya-S.bin; data/hy4-hot-seed/*.bin | shipped HY4 hot files/seeds | hy4 | Same |
| data/exl3-exllamav3/*.bin | EXL3 packer-state **test fixtures** (tools/exl3_exllamav3_fixture.py) - not read by any engine | glm | Test data; free to move |
| data/glm5-synth.gguf; data/glm5-synth-dumps12/ | the synthetic GLM model + its golden dumps (tests) | glm, tooling | Test data |
| tools/qfn/download.json; tools/qwen4/models.json; tools/ik2/download.json; tools/ling/download.json; tools/mm3/download{,_gguf}.json; tools/ds4/download{,_3.5bpw,_gguf,_ernie55}.json; tools/hy4/download.json | the download/model catalogs (what setup offers per engine) | all | Catalog JSON, unversioned; 1.4's model registry should version these |
| tools/maya_quant/recipes/*.json | quant recipes (§1) | glm | Build inputs |
| tools/goldens/; serve/testdata/; serve/fixtures/; tools/saguaro/fixtures/ (stream-good.sse etc.); bench/results/, bench/hy4/results-*.jsonl | golden files, fixtures, bench results | tooling | Test data; free to move |

## 7. Invalidation and existing migrations

What drops a file, and what already migrates it:

| file:line | invalidation / migration | engines | suggested 1.4 handling |
|---|---|---|---|
| conversation_file.hpp:74; conversation_file.cpp:960 | QFN sessions bind the **engine version** in the config digest: every engine bump drops every session, by design | qfn | Keep the behaviour; declare it in the handshake so the server can say "sessions reset" instead of letting files vanish |
| session_log.cpp:441 | session log v3: a wrong version number is refused on read | qfn | The only numeric version check in the repo's state files - keep |
| generate.cpp:1466; ds4_model.cu:12568; mm3_model.cu:5008; hy4_model.cu:12143 | the line engines' identity strings carry fmt/kv8/geo/mtp/rows/layers: a geometry or flag change invalidates | glm, ds4, mm3, hy4 | Six hand-rolled schemes -> one declared identity schema in 1.4 |
| hy4_conv.hpp:27-31 | HY4 conv1 (1.2.6) is **not read** - dropped, not migrated | hy4 | Precedent: session state may be dropped across a major; packs and user data may not |
| ling_restore.hpp:474-478 | LING: version != 2 or engine tag mismatch -> refused | ling | Keep - the strictest gate of the six |
| ik2_convs.hpp:43,100-175; ik2_main.cu:14797 | IK2 conv identity from the model's files; magic at both ends catches truncation | ik2 | Keep |
| savings.py:531-536 | **existing migration**: old ledger locations folded into var/state/token-savings.json, kept as *.migrated | all | The pattern to copy |
| ik2_main.cu:6990,7001 | **existing migration**: calib dual-read ~/.saguaro/ then ~/.maya/ | ik2 | Keep one release, then drop the old path |
| config_names.py:24-25,83-85 | **existing migration**: config + note name family dual-read (saguaro- over maya-) | all | Keep until no old config exists |
| migrate_configs.py:28,44-54 | **existing migration**: MAYA_/STRATA_ env keys renamed to SAGUARO_ in configs | all | Run once at setup; old names dead after |
| saguaro.py:8741-8742 | **existing migration**: DS4's shared var/slots folder yields to install state | ds4 | Keep |
| saguaro.py:1354-1381 | **existing migration**: build stamps + config paths renamed for old program names | all | Keep |
| server.py:3553-3560 | **existing migration**: IK2 lt-picks copied from beside-the-GGUF into var/ | ik2 | Keep |
| saguaro.py:5432-5435 | **existing migration**: a shared learned profile is taken into install state (`take_learned`) | glm, ds4 | Keep; then packs hold no learned state |
| expert_cache.cpp:89-101 (qfn), :32-34 (glm) | STRP: a version != 1 profile is refused | qfn, glm | Keep |
| strata_pack.py:42,215; strata_pack.hpp:3-4 | strata-pack `format_version` + `.strata` v1.1 flag: additive versioning, checked on read | qfn, ik2, hy4 | Keep - the pack-side model |
| iq_pack.py:280,447 | native_experts.txt: version in a comment line (v3/v4) - **not parsed as a version** | qfn | Make it a parsed field |
| (absence) | index.txt, ds4.txt, tensors.txt, mm3.txt, hy4.txt, tokenizer files, dspark/vision json: **no version field anywhere** | all | See §8 |
| expert_cache (DS4/MM3/IK2 profiles) | raw counts: **no magic, no version** - a wrong-sized file is the only rejection | ds4, mm3, ik2 | See §8 |

## 8. Verdict - what needs a version + a migration before 1.4 ships binaries or changes names

1. **The three raw expert-profile formats are the real risk.** DS4 (`uint32[layer][expert]`,
   ds4_model.cu:27166), MM3 (same shape, mm3_model.hpp:41) and IK2 (`int32 n_layer, int32 E, uint64 counts`,
   ik2_main.cu:414-415) have **no magic and no version** - only the file size distinguishes them from garbage.
   1.4 must either add a small header (magic + ver + nl + ne, like STRP/LNGP) *with a migration that reads the
   old size-only shape*, or declare the size-only contract frozen and refuse to rename these files. Renaming
   `expert-profile.bin` without a version field lets an old binary read a new file as counts (or vice versa) with
   no error - the worst failure mode in the repo.
2. **Session/slot files need one identity schema, not six.** Every engine already refuses a mismatched identity
   (which is correct - state is disposable), but the schemes are hand-rolled strings (`maya-session-3 fmt=...`,
   `maya-ds4-session-3 fmt= rows=...`, `mm3-state-1 layers=...`, `maya-hy4-session-1 engine=...`, the IK2 conv
   ident, LING's binary header). 1.4 should declare one identity record (engine version, model fingerprint,
   geometry) - LING's LRP2 header (ling_restore.hpp:176-180) is the template. A *name* change of the session
   folders is a path migration (setup14's subject), not a format one.
3. **Pack text indexes have no version.** `index.txt`, `ds4.txt`, `tensors.txt`, `mm3.txt`, `hy4.txt` and the
   tokenizer files carry no version field; `native_experts.txt` hides its version in a comment line
   (iq_pack.py:280). Before 1.4 changes any pack layout or name, each needs a parsed version key (the strata-pack
   manifest's `format_version` is the model). The binary containers are already fine: GGUF v3, `.strata` v1/v1.1
   (flag-versioned), strata-pack v1, DSE1/HYE1/MMI1/HOT1 magics.
4. **User-data files keep their names.** `var/state/token-savings.json` (with its existing `migrate()`),
   `settings.json`, the operator profiles/presets dirs and the run configs are user data: 1.4 moves them only
   with a savings-style migration that keeps the old file (`*.migrated`). The config name family's dual-read
   (config_names.py) and the env rename (migrate_configs.py) are the precedents - retire the old names one
   release after the last old install is gone, never before.
5. **Tuning-table magics must unify with a dual-read.** `STRATA_HIPBLASLT_TUNING_V1` (QFN) vs
   `MAYA_HIPBLASLT_TUNING_V1` (GLM) are one format with two magics (hipblaslt_tuning.py:39; legacy-names §7.4);
   the gemm autotune table's `STRATA_GEMM_AUTOTUNE_V1` and the rocBLAS/lt-picks text formats should follow one
   naming rule. Filename-embedded versions (`<arch>-hipblaslt-<ver>.txt`) are good - keep.
6. **JSON state without a schema field gets one.** The savings ledger, the notes (`.saguaro-switch.json` etc.),
   the sidecars (`.shared-settings.json`, `.turbo.json`), `vision-memory.json`, `settings.json` and the catalogs
   have no schema key; turn records, tune history, presets, profiles and engine-component already do. 1.4's rule:
   every JSON file the server writes declares a schema, additive-only.
7. **Magic-only formats are fine while frozen.** MMI1, DSE1, HYE1, IK2HOT1, HY4HOT1, MAYALST2, DS4SLOT2,
   DS4META3, MM3STAT1, MM3DSPK1, HY4STAT1, GMAYESS1, IK2CONV1, STRSESS: the version lives in the magic's digit.
   That works until a layout changes - then it is a new magic plus a reader for the old one (HY4's conv1->conv2
   shows the repo's precedent: drop, don't migrate, for session state only).
8. **Learned state belongs to the install, not the pack.** `<pack>/expert-profile.bin` (the learned profile) is
   already moved into `<install>/var/models/<name>` by setup (saguaro.py:5432-5435, 10333); 1.4 should make
   install state the only home, so a repack or a model-folder rename never loses what the PC learned.

## 9. Open questions

- `data/expert-profile-qwen4.bin` is referenced (saguaro.py:789) but not in the repo - generated at setup, or a
  dead reference? (If generated, by what?)
- The two engram formats (`DSE1` for DS4, `HYE1` for HY4) differ in field order and meaning - converge in 1.4,
  or declare both forever?
- Should the six session identity schemes become one declared record exchanged in the handshake (handshake.md
  §7.1), or stay file-internal?
- `.strata` (the container) and strata-pack (the manifest + bins) are two pack formats for two engine families -
  does 1.4 converge them, or keep two declared containers?
- The GLM slot folder is "emptied at start" unless `SAGUARO_GLM_SLOT_KEEP=1` (generate.cpp:1400,1446) while the
  setup points it at install state to keep slots across runs (saguaro.py:5482) - which engines actually set KEEP
  on a stock install? (Worth one grep before 1.4 changes the folder layout.)