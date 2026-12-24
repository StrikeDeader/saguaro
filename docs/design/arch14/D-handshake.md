# arch14 D-handshake — 1.4 phase 1 design: engine/server version handshake + on-disk format versions

DESIGN ONLY (Ken said yes to the 1.4 rework; implementation waits for the plan). Base: `saguaro/dev` @
`ec20e9978`. Merges the two inventories — `docs/design/arch14/handshake.md` on `saguaro/q1-arch14-handshake`
and `docs/design/arch14/ondisk-formats.md` on `saguaro/q1-arch14-ondisk-formats` — into one design for
PLAN-DRAFT items 1.5 (the version handshake) and 3.1 (format versions + migration hooks), so the two land as
one declared contract instead of two half-migrations. Every `file:line` citation is against the base checkout
unless it names another branch's doc. `ref/` (glm.py, ling.py, load.py, upstream-llama.cpp/) holds parity
reference code and the GGUF loader; per both inventories nothing there touches discovery, versioning or the
wire protocol, and it is not designed around here.

## 0. The problem in one paragraph

There is no version handshake between server and engine binary today. The server identifies the binary by its
*file name* (`serve/server.py:27-40`), reads a version from two passive sources (`BUILD.json` beside the exe,
the `INFO engine=` line), adapts to old/new binaries through hand-written per-feature fallbacks keyed on READY
words, INFO keys and (once) a byte-grep of the exe (`serve/qfn_engine.py:3682-3704`), and enforces no minimum
or maximum version anywhere on the serve path. On disk, three expert-profile formats are raw binary with no
magic and no version (`src/ds4/ds4_model.cu:27166`, `src/mm3/mm3_model.hpp:41`, `src/ik2/ik2_main.cu:414-415`),
the pack text indexes carry no version at all, and six engines hand-roll six session-identity schemes. The
design below replaces all of that with: (A) one declared handshake exchanged before any model loads, and (B) a
version field + migration hook for every format that 1.4 touches, on one release-window rule.

---

# Part A — the version handshake

## A.1 Transport: two stages, both cheap, both pre-GPU

**Stage 1 — `--handshake` (argv, pre-spawn).** Every engine binary grows a `--handshake` flag that prints one
JSON line to stdout and exits **before any GPU is touched** — the same safety class as today's `--version`
(`engines/qfn/src/program/generate.cpp:3091-3095`, which already exists, is cheap, and has no Python caller;
`--families` at `:3097-3100` folds in as a field, not a separate call). The server runs it once per config at
start (and on every re-spawn), parses the reply, and applies the decision matrix (A.3) **before** spawning the
real `--serve` process. Because it is a plain argv call, it is testable with a stub binary on any CI lane, with
no cards (T1 below).

**Stage 2 — the pipe declares too (post-spawn).** The engine's first pipe lines stay `READY`/`INFO` (old
servers keep working — A.8), but `READY` gains an explicit handshake echo (`READY <ctx> hs=1 [words...]`) and
the INFO key set becomes the declared one from stage 1. The server cross-checks: anything the pipe claims that
the handshake did not declare is a loud error (engine bug or tamper), not a silent feature. This retires the
`_VlenLines` divert hack (`serve/server.py:11422-11447`) and ik2's first-400-lines re-parsing
(`serve/server.py:1872-1898`) by making the channel layout declared: side-channel lines (`VLENT`,
`VRECLAIMED`, `VRAM dev=`, `ERR VLEND:`) are named in the handshake as a channel group the pump routes, not
guessed by prefix.

One handshake, one schema, both stages; the manifest (A.4) is stage 1's offline twin for installs that ship
one.

## A.2 The declaration (what the JSON line carries)

Schema `saguaro-handshake/1` (JSON, one line, additive-only — new fields optional, never renamed or removed
inside a major):

| field | meaning | today's source it replaces |
|---|---|---|
| `handshake` | schema version (1) | — |
| `engine` | program name (`saguaro-qfn`, `saguaro-glm`, …) | exe-name sniffing (`serve/server.py:27-40`) |
| `version` | the binary's own `STRATA_VERSION`/`MAYA_VERSION` value | BUILD.json beside exe + `INFO engine=` override (`serve/qfn_engine.py:940-943,1070-1073`) |
| `protocol` | per-protocol version ints: `{"line": 1, "batch": 1, "enc": 1, "measure": 1}` — only the ones this binary speaks | nothing (protocols are unversioned today) |
| `min_protocol` / `max_protocol` | the server's protocol versions this binary accepts, same shape | nothing — no bound exists |
| `min_server` / `max_server` | server version bounds (semver strings; the server's own version is `saguaro_version.py:13-27`) | nothing |
| `capabilities` | the words/keys the binary honours: `stop`, `pause`, `keepread`, `multi=<n>`, `tail_role_token`, `vision_lend`, `vram_elastic`, `slot_admit`, `slot_keep`, `slot_keepread`, … | READY-word inference + name/kind fallbacks (`serve/server.py:1813-1837,1872-1898`), INFO-key behaviour (`serve/qfn_engine.py:1091-1123`), the `--tail-role-token` byte-grep (`serve/qfn_engine.py:3682-3704`) |
| `info_keys` | the exact INFO key set the binary may print | unknown keys stored silently (`serve/qfn_engine.py:1091-1123`) |
| `argv` | the flags the binary knows (`--serve`, `--expert-profile`, `--tail-role-token`, `--session-dir`, …) | exit-2-on-unknown-argv (`generate.cpp:3165-3180`) — the server may now send only declared flags |
| `families` | the GGUF archs this build runs (today `--families`, `generate.cpp:3097-3100`) | setup guessing |
| `env` | the `SAGUARO_*` vars the binary reads, with one-line semantics | mirrored semantics across the boundary (`SAGUARO_REPEATABLE` read the C-atoi way by both sides, `serve/qfn_engine.py:3838-3859`; env-as-restart-state `SAGUARO_RESERVE_RESTARTED`, `serve/server.py:1858-1864`) |
| `channels` | the side-channel line groups the pump must route (`vlen`, `vram-periodic`, …) | the `_VlenLines` divert |
| `profiles` | the on-disk format versions this binary reads/writes (Part B's tie-in: `{"expert_profile": 2, "session": 2, "pack_index": 1, "tuning": 2}`) | nothing — this is how the server says "sessions reset" instead of letting files vanish |

Rule: **the binary's own reply is the only authoritative version source.** BUILD.json and MAYA-BUILD.json
become advisory (A.4); a stale manifest beside a locally built binary can no longer lie, because the reply
overrides it exactly the way `INFO engine=` does today (`serve/qfn_engine.py:1070-1073`) — but now there is
nothing to override.

## A.3 The server's decision matrix (refuse or adapt, by declaration)

Evaluated at config load, before spawn, in this order; every refusal is typed and plain-language (the
`EngineMissing`/exit-5 family, `engines/qfn/strata_control/engine_component.py:1-37`):

| condition | action |
|---|---|
| `--handshake` missing/failed (old binary, no flag) | **legacy mode**: run today's fallbacks, print one note ("engine does not speak the handshake; running in legacy mode until <release>"); keep until the release window closes (A.8) |
| reply unparseable / schema ≠ 1 | refuse: typed error naming the binary path |
| `version` < manifest `min_runtime` | refuse (component path's rule, generalized: `engine_component.py:33-34,430-434`) |
| requested protocol version outside `[min_protocol, max_protocol]` | refuse: "engine speaks line/batch v…, server needs v…" |
| server version outside `[min_server, max_server]` | refuse with the declared bounds |
| config feature needs a capability the binary lacks | **declared degrade**: apply the feature's declared minimum (e.g. `effort_position: end` needs `tail_role_token`; below it, downgrade **with the note the byte-grep prints today**, `serve/qfn_engine.py:3698-3701`) — unless the config marks the feature required, then refuse |
| binary declares capabilities/keys the server does not know | ignore, log at debug (forward compatibility) |
| server would send an argv flag the binary did not declare | never send it; the config feature that needs it degrades or refuses per the row above |
| pipe says something the handshake did not declare (stage 2) | refuse at start: engine bug, loud |
| engine prints an env var the config sets that the binary does not declare in `env` | note at start ("SAGUARO_X is set but saguaro-glm does not read it") — the honest replacement for today's "not read any more" notes (`serve/server.py:3571-3627`) |

The graceful-degradation timer for old engines that do not self-exit after a fatal ERR
(`serve/qfn_engine.py:61-68`, P124s) stays as the legacy-mode behaviour; a handshaking engine that dies is
refused at start instead, with the reason.

## A.4 The manifest: generalize `engine_component.py`, retire the stamps

The component path is the closest thing to a real handshake in the repo (schema 1/2 manifest, SHA-256
verification at every start, typed `min_runtime`/`min_driver` refusals, never downloads —
`engines/qfn/strata_control/engine_component.py:1-37,950-975`). 1.4 generalizes its manifest schema to
**every** engine install, serve path included:

- One manifest (`engine-component.json` schema 3, or a new `saguaro-engine/1` schema that subsumes it) beside
  each engine binary/artifact folder: `schema_version`, `id`, `version`, `protocol` bounds, `min_runtime`,
  `min_driver`, `entrypoint`, `files[]` with sha256 (optional for local builds — integrity check degrades to
  size-check, declared), `signature` (the S6 hook stays).
- The server reads the manifest at start; `--handshake`'s reply is checked **against** it (version and bounds
  must agree; a mismatch is a typed refusal — this is what catches a stale BUILD.json-style lie in reverse).
  Missing manifest = declared minimum behaviour (legacy mode note), never silent `None`
  (`serve/qfn_engine.py:940-943`'s today-behaviour dies).
- `serve/` finally calls into `strata_control/engine_component.py`'s check path (today it imports only the
  arch probes and note strings — handshake.md §2); the package itself moves out of `engines/qfn/`'s tree into
  the shared layer (the driver's `sys.path` append at `serve/qfn_engine.py:8-10` disappears).
- `MAYA-BUILD.json` shrinks to `{src, version, targets}`; the machine-specific fields (nvcc path, GPU ids,
  lib dirs — `saguaro.py:3195-3201` and friends) move to the runtime-detected platform layer (PLAN-DRAFT 5.1).
  `serve/update.py:71-97`'s source-hash staleness note stays, as a dev-channel nicety, explicitly separate
  from the version handshake.

## A.5 Protocol versions + one schema for the wire

Each protocol gets an integer version, declared in the handshake and checked in A.3:

- **line** (GEN/DONE, `serve/server.py:2513-2529,2647,2781,2945-2967`),
  **batch** (BGEN/BDONE + the slot-line vocabulary `BT/BRP/BRA/BRE/BQ/BADM/YIELDED`,
  `serve/qfn_engine.py:702-703,1264,1835-1843,2468-2497`),
  **ENC** (`vision-glm`/`vision-qfn`, `serve/server.py:3079-3156`),
  **measure** (`--mmproj --measure`'s `MEM` line, `serve/server.py:3447-3490`).

One schema definition per protocol, in one place, consumed by both sides:

- `schemas/line.json`, `schemas/batch.json`, `schemas/enc.json`, `schemas/measure.json` — JSON Schema for the
  line grammars: the GEN/BGEN sampling-key set (`temperature= top_p= top_k= min_p= penalty_*= seed=
  pcie_frac= spec_min_p= pipe= aux_cpus= ckpt= cont= img_keys= pin= cvec=` + turbo/logit-bias keys, duplicated
  today between `serve/qfn_engine.py:1678-1753` and the engines with no shared definition), the DONE/BDONE
  field order, the PP/RDONE/RHB optional fields (`new_read=`, `read_ms=` — today "missing field = older
  engine", `serve/qfn_engine.py:931,1804-1810`), and the slot-line vocabulary.
- Python side validates with `jsonschema` (already in the vendored `PY_PACKAGES` set, PLAN-DRAFT 4.2); the C++
  side keeps a hand-written mirror table **plus a CPU-only test that parses the same JSON files and diffs the
  key sets** — the drift gate, runnable on every lane, no cards.
- Versioning rule: **additive-only within a major.** New optional fields need no version bump (the pump already
  tolerates unknown lines, `serve/server.py:1978-1996`); changed/removed/renamed fields or new positional
  meanings bump the major, and `max_protocol`/`min_protocol` make the mismatch a declared refusal instead of a
  silent misparse (today's worst case: a newer binary changing DONE fields breaks silently — handshake.md §6).
- The schema files double as the documentation; `docs/PROTOCOL.md` is generated from them, not hand-written.

## A.6 The environment channel, declared

- One `child_env` implementation in the shared layer (today's two near-duplicates: `serve/server.py:3571-3627`
  and `serve/qfn_engine.py:4281-4310`), with the strict-offline policy applied last (the QFN driver's rule).
- The binary declares the `SAGUARO_*` vars it reads (A.2 `env`); the server echoes unknown-var notes (A.3).
- The mirrored-semantics cases die with the handshake: `SAGUARO_REPEATABLE`'s duplicated C-atoi rule
  (`serve/qfn_engine.py:3838-3897`) becomes one declared validation the engine performs and the server
  pre-checks from the declaration; `SAGUARO_RESERVE_RESTARTED` as a restart-control channel
  (`serve/server.py:1858-1864`) becomes a negotiated `reserve` field in the handshake (the engine's
  `INFO reserve_short=` answer moves into the declaration).
- Deployment budgets (`SAGUARO_FATAL_EXIT_S`, `SAGUARO_SHUTDOWN_S`, `serve/qfn_engine.py:69-80`) stay
  server-side knobs, documented in the shared layer, not part of the declaration.

## A.7 Path/name conventions retired

| today | 1.4 |
|---|---|
| driver chosen by exe-name suffix (`serve/server.py:27-40`) + the `saguaro-qfn-qwen4`→`saguaro-qfn` start migration (`serve/server.py:34`, `saguaro.py:6408`) | config field `protocol: batch\|line`, **verified against the handshake reply**; the name migration retires with stable artifact names (PLAN-DRAFT 3.3) |
| QFN resolves `cfg["exe"]` against `cfg["cwd"]` (`serve/server.py:11410`), line driver passes it unresolved (`serve/server.py:11951`) | one path-resolution rule for every driver at config load; fail fast with the resolved path |
| `strata-device` sibling-file probe + text scraping (`serve/qfn_engine.py:4237-4265`) | the platform layer owns the probe with a declared protocol; the drafter choice becomes a declared capability, not a re-probe per start (`serve/qfn_engine.py:3771-3776`) |
| `strata-sycl.sh` launcher indirection + `SAGUARO_SYCL_BIN` (`serve/qfn_engine.py:3669-3680`) | launchers and binaries are distinct artifacts; the platform layer resolves "the real binary" once |
| line driver spawns with raw `Popen` + atexit tracking (`serve/server.py:1771-1773,11162-11213`), QFN via `lifeline.popen` (`serve/lifeline.py:235-256`) | both drivers spawn through the lifeline (PDEATHSIG / anchor thread / Windows job object) |
| `end_leftover_engines(exe)` matching by exe name (`serve/qfn_engine.py:193-205`) | process lifecycle in the platform layer, matched by the manifest's `build_id`, not the file name |
| backend-specific build-folder arithmetic in the launcher (`saguaro.py:930-933,1404-1416`) | binaries are artifacts of the build; the config JSON (`saguaro.py:10685,11348`) stays the one meeting point, with the version field (PLAN-DRAFT 5.2) |

## A.8 Rollout: old ↔ new interoperate for exactly one release window

The handshake is **additive on both sides**, so the rollout never breaks mid-window (the C122 one-release
precedent, PLAN-DRAFT phase 1 risks):

| server | engine | behaviour |
|---|---|---|
| old | old | today, unchanged |
| old | new | new engine keeps printing `READY`/`INFO` exactly as today (stage 2 is additive); the old server never calls `--handshake`, so nothing changes for it |
| new | new | full declaration; fallbacks retired per the matrix |
| new | old | engine has no `--handshake` flag (unknown argv exits 2, `generate.cpp:3165-3180` pattern) → server detects it, runs **legacy mode** (today's fallbacks + the P124s timer), prints the note; per-feature degradation stays hand-written until the window closes |

**Window rule (the 1.1/OQ-8 decision this design commits to):** the legacy mode and every dual-read in Part B
live for **exactly one release** after the new name/magic lands, then are deleted in the next release — the
C122 precedent, not "keep forever". The registry (B.7) lists each migration with its retirement condition, and
the deletion is a named work item, not a hope.

---

# Part B — on-disk format versions + migration hooks

## B.0 The rules (one sentence each)

1. Every format 1.4 touches carries a **parsed** version field — a comment line, a filename or a file size is
   not a version.
2. Versioning is **additive-only within a major**; a layout change is a new magic/version plus a reader for the
   old one for one window (HY4's conv1→conv2, `src/hy4/hy4_conv.hpp:27-31`, is the repo's precedent for
   session state: drop, don't migrate — packs and user data may not be dropped).
3. Migrations follow the house pattern: **read old, write new, keep one window**; moved files keep the old
   copy as `*.migrated` (`serve/savings.py:531-536` is the working example).
4. Learned state lives in install state (`var/models/<name>`, `saguaro.py:10298-10333`) only, never in the
   pack — a repack or folder rename never loses what the PC learned.
5. The handshake's `profiles` field (A.2) is how the server learns what an engine reads/writes, so "sessions
   reset" and "profile migrated" are **said**, not observed by vanished files.

## B.1 Expert profiles — the real risk, fixed first

The three raw formats (DS4 `uint32[layer][expert]`, `src/ds4/ds4_model.cu:27166`; MM3 same shape,
`src/mm3/mm3_model.hpp:41,247-248`; IK2 `int32 n_layer, int32 E, uint64 counts`, `src/ik2/ik2_main.cu:414-415`)
have no magic and no version; only file size distinguishes them from garbage. Renaming `expert-profile.bin`
without a version field lets an old binary read a new file as counts with no error — the worst failure mode in
the repo (ondisk-formats §8.1).

**Design: one header, per-engine counts, size-only legacy read.**

- New 16-byte header, the STRP/LNGP shape (`tools/make_profile.py:44`; `src/ling/ling_sys.hpp:527-575`):
  magic `EXPF` (4 ASCII bytes — cannot collide with a plausible dimension pair), `u32 ver = 1`, `u32 nl`,
  `u32 ne`, `u32 flags` (bit 0: counts are `u64` — the IK2 case; bits 1–31 reserved). Counts follow, per the
  flag. STRP (qfn/glm) and LNGP (ling) keep their own magics and version checks — they are already versioned
  and shipped; `EXPF` is for the three raw formats only, and the handshake's `profiles.expert_profile` names
  the family version each engine reads.
- **Reader:** magic present → new format, version checked (refusal message names both versions, the
  `expert_cache.cpp:89-101` pattern). Magic absent → **legacy size-only read**, accepted for one window with a
  note; the next save rewrites with the header (read-old-write-new). Legacy detection is per engine, so the
  DS4/MM3 `nl*ne*4` and IK2 `8+ne*8` shapes never compete.
- **Writer:** always the header. Shipped `data/expert-profile-{ds4,mm3,ik2mini,ik2small}.bin` are regenerated
  with the header by their tools (`tools/ds4/profile.py`, `tools/refresh_ds4_profile.py`, the IK2 pop-out
  path) in the same release; the old size-only files stay readable by the legacy reader for the window.
- **Ordering constraint (hard):** this header + legacy reader ships **before** any rename or layout change
  touches `expert-profile.bin` (PLAN-DRAFT phase 3 risks). The file *name* is frozen by this design — the
  rename is Phase 3's problem, and only after the version field exists.
- IK2's hot files (`IK2HOT1`, `src/ik2/ik2_main.cu:11157`) and HY4's (`HY4HOT1`, `src/hy4/hy4_model.cu:8321`)
  are magic-only and dimension-checked: fine while frozen (B.0 rule 2); a layout change is a new magic plus a
  window reader.

## B.2 Pack text indexes — a parsed version key, not a comment

`index.txt` (qfn, `engines/qfn/src/core/native_dense.cpp:588`), `ds4.txt`/`tensors.txt` (ds4,
`tools/ds4/pack.py:6-10`), `mm3.txt`/`tensors.txt` (`tools/mm3/pack.py:6,10`), `hy4.txt`/`tensors.txt`
(`tools/hy4/pack_gguf.py:8-20`) and the tokenizer files carry no version; `native_experts.txt` hides its
version in a comment line (`# strata pack index v3`/v4, `tools/iq_pack.py:280,447`).

**Design:**

- `key value` indexes (`ds4.txt`, `mm3.txt`, `hy4.txt`) gain a required key `format_version 1` (the
  `format gguf` key idea at `tools/ds4/pack_gguf.py:7-9` becomes a required versioned field, not a variant
  marker). Reader: key present → checked; key absent → version 0 = legacy, accepted with a note for one
  window, refused after.
- Fixed-record / line indexes (`index.txt`, `tensors.txt`, `native_experts.txt`) gain a **parsed first line**:
  `# saguaro-pack-index <v>` (native_experts' existing `# strata pack index v3` line is parsed as the version
  field — the comment stays for humans, the parse is the gate). Same legacy rule: unparseable first line =
  version 0, one window, then refuse.
- The packer tools (`tools/iq_pack.py`, `tools/ds4/pack*.py`, `tools/mm3/pack.py`, `tools/hy4/pack_gguf.py`,
  `tools/strata_pack.py`) all emit the version key in the same release; the strata-pack manifest's
  `format_version` (`tools/strata_pack.py:42,215`) and the `.strata` v1/v1.1 flag versioning
  (`src/strata_fmt/strata_pack.hpp:3-4,50`) are already the model — keep, and declare the flag bits in the
  manifest, not the header (ondisk-formats §1).
- The shared expert-arena cache key (`engines/qfn/src/core/expert_source.cpp:5899,5907`, content-hashed over
  manifest+indexes) stays — content hashing is good — but the hashed set is declared in the manifest.
- `sources.json`/`pack_stale` (`saguaro.py:4733,4736-4740`) stays as the pack's invalidation mechanism and
  folds into the pack manifest in Phase 3.

## B.3 Session/slot identity — one schema, six engines, LRP2 as the template

All six engines already refuse a mismatched identity (correct — session state is disposable), but the schemes
are six hand-rolled strings: `maya-session-3 fmt= kv8= geo= mtp=` (`src/program/generate.cpp:1463-1466`),
`maya-ds4-session-3 fmt= rows=` (`src/ds4/ds4_model.cu:12566`), `mm3-state-1 layers= kv= ix= kf= vf= rot=`
(`src/mm3/mm3_model.cu:5008`), `maya-hy4-session-1 engine= layers=` (`src/hy4/hy4_model.cu:12143`), the IK2
conv identity (`src/ik2/ik2_main.cu:14797-14808`), and LING's binary `LRP2` header (magic + ver + engine tag +
geometry, `src/ling/ling_restore.hpp:26-27,176-180` — the most complete of the six, and the template).

**Design:**

- One declared identity record, defined once as a header-only struct in the shared layer (the `aux_cpus.hpp`
  rule — engines cannot link each other): engine version, model fingerprint (QFN's sampling identity,
  `engines/qfn/include/saguaro_qfn/core/conversation_file.hpp:27-37,74,86-111`, is the sound model), geometry.
  Each engine keeps its own file magic (`STRSESS`, `MAYALST2`, `DS4SLOT2`/`DS4META3`, `MM3STAT1`,
  `HY4CONV2`/`HY4STAT1`, `IK2CONV1`, `LRP2` — magic-only versions are fine while frozen, B.0 rule 2) but the
  identity **payload** becomes the one record.
- **Migration hook:** identity dual-read for one window — old identity strings accepted, new record written;
  after the window the old strings are refused. Because sessions are disposable, the hook's fallback is the
  existing refuse-and-ignore behaviour plus a `NOTE` line, and the handshake's `profiles.session` field lets
  the server print "sessions reset by this engine" instead of letting files vanish silently (the QFN
  engine-version-bound digest, `engines/qfn/src/core/conversation_file.cpp:960`, keeps its behaviour, declared).
- QFN's session log v3 (`engines/qfn/src/core/session_log.cpp:398,441` — the only numeric version check on
  read in the repo's state files) and the `.session`/`.sessionlog` extension→version map
  (`engines/qfn/include/saguaro_qfn/core/session_log.hpp:20`) stay; the map is declared once.
- The GENI pictures file (`MMI1`, `serve/mm3_vision.py:9,179`; `src/mm3/mm3_main.cpp:120-135`;
  `src/hy4/hy4_main.cpp:517-531`) is engine *input* written by the server's vision drivers: magic-only, fine
  while frozen; add a version byte if the layout ever changes (B.0 rule 2).

## B.4 Tuning/caches — one format, one magic, dual-read

`STRATA_HIPBLASLT_TUNING_V1` (qfn, `engines/qfn/strata_control/hipblaslt_tuning.py:39`) and
`MAYA_HIPBLASLT_TUNING_V1` (glm side) are one format with two magics. **Design:** new magic
`SAGUARO_HIPBLASLT_TUNING_V1`; the reader dual-reads both old magics for one window (ondisk-formats §8.5),
the writer emits the new one; the filename-embedded versions (`<arch>-hipblaslt-<ver>.txt`, shipped tables in
`tools/hip/*.txt`) stay — the filename *is* the version key there. `STRATA_GEMM_AUTOTUNE_V1`
(`engines/qfn/include/saguaro_qfn/prefill/gemm_autotune.hpp:13,79,252`), the rocBLAS tables
(`engines/qfn/src/prefill/gemm.cu:667,714`) and the lt-picks text formats follow the same naming rule; the
"beside the expert profile" / "beside the GGUF" locations become declared cache dirs owned by the platform
layer (`engines/qfn/src/prefill/gemm.cu:430-445`; the existing beside-the-GGUF copy migration,
`serve/server.py:3553-3560`, stays until the last old model folder is gone).

## B.5 Server JSON state — every file declares a schema

Rule (ondisk-formats §8.6): every JSON file the server writes declares a schema, additive-only. Already
versioned (keep): turn records `schema: 1` (`serve/turn_record.py:16,50`), tune history `schema_version: 1`
(`engines/qfn/strata_control/tune_history.py:37,194`), presets `"strata.preset/1"`
(`engines/qfn/strata_control/presets.py:34`), operator profiles `schema_version: 1`
(`engines/qfn/strata_control/profiles.py:26`), engine-component schema 1/2. **Gains a schema key in 1.4:**
the savings ledger (`serve/savings.py:48-59` — path and name frozen, it is the one file a rename would lose),
the price cache (`{"as_of","prices"}` validated shape formalized), the notes sidecars
(`.saguaro-switch.json` etc., `serve/models.py:50-53` — the `.maya-*` dual-read stays, `tools/config_names.py`),
`<config>.shared-settings.json` / `<config>.turbo.json` (`serve/server.py:12178,12187`),
`vision-memory.json` (`serve/server.py:3405,11934`), `settings.json` (`setup.py:1010-1011` — the calibration
keyed-cache idea stays, the value shape gets a version), the download/model catalogs
(`tools/*/download*.json`, `tools/qwen4/models.json`), and the pack sidecars `dspark.json`/`vision.json`
(`tools/ds4/drafter_pack.py:5,10`, `tools/ds4/vision_pack.py:7,9-10`).

## B.6 The migration-hook mechanism + registry

One mechanism, not six habits:

- **Pattern:** `read_old → write_new → keep one window → delete` (the savings ledger's `migrate()` keeping
  `*.migrated`, `serve/savings.py:531-536,547`, is the house example; `tools/config_names.py`'s note_paths
  dual-read is the working name-family example).
- **Registry:** `docs/design/arch14/MIGRATIONS.md` (landed with the first implementation step) lists every
  migration: what, where, its window (always "one release", A.8), its retirement condition, and the work item
  that deletes it. Existing migrations — IK2 calib dual-read (`src/ik2/ik2_main.cu:6982-7001`), the config
  name family, the env rename (`tools/saguaro/migrate_configs.py:28,44-54`), the DS4 slot folder
  (`saguaro.py:8739-8747`), the build-stamp target renames (`saguaro.py:1354-1381`), the lt-picks copy,
  `take_learned` (`saguaro.py:5432-5435`) — are registered as-is and kept until the last old install is gone.
- **User data keeps its names:** `var/state/token-savings.json`, `settings.json`, the profiles/presets dirs
  and the run configs move only with a savings-style migration that keeps the old file.
- **Shipped data:** a rename ships both names for one release (the STRP profiles, the HY4 hot seeds,
  `data/hy4-hot-seed/*.bin`) — registered in the same table.

---

## C. Implementation plan (order + rough agent-hours)

Maps to PLAN-DRAFT 1.5 (68–102 h) + 3.1's format half (20–30 h); the two land together because B.1's header
is what makes A.2's `profiles` field meaningful.

| step | item | source rows | h | depends |
|---|---|---|---|---|
| C1 | Handshake schema `saguaro-handshake/1` (A.2) + `--handshake` on every engine binary (qfn first — it already has the pre-GPU `--version`/`--families` pattern; then the six line engines, the two vision encoders, `strata-device`) | handshake §7.1 | 15–25 | 1.1 (stable names) |
| C2 | Server decision matrix (A.3) + legacy mode + the window note; unify the two `child_env` (A.6) | handshake §2/§5/§7 | 10–15 | C1 |
| C3 | Manifest generalization (A.4): schema 3, serve/ calls the component check path, `strata_control` moves to the shared layer, MAYA-BUILD.json shrinks | handshake §7.2; build-flags §5 | 15–20 | C1 |
| C4 | Protocol schemas + versions (A.5): four `schemas/*.json`, the C++↔JSON drift test, `_VlenLines`/ik2-head retirements | handshake §4/§7.3 | 20–30 | C1 |
| C5 | Path/name convention retirements (A.7): config `protocol` field, one exe-resolution rule, lifeline spawn for the line driver, probe/drafter declaration | handshake §1/§7.5 | 8–12 | C2, C3 |
| C6 | Expert-profile header + legacy reader + shipped-data regeneration (B.1) — **before any rename of `expert-profile.bin`** | ondisk §8.1 | 8–12 | none (can start now) |
| C7 | Pack index version keys (B.2) + tuning-magic unification (B.4) + JSON schema keys (B.5) | ondisk §8.2–8.6 | 12–18 | C1 (the `profiles` field) |
| C8 | Session identity schema + dual-read (B.3) + the migrations registry (B.6) | ondisk §8.2 | 10–15 | C6, C7 |

## D. Tests

**CPU-only, runnable on any lane (this design's verification net; none run here — design only):**

1. Handshake stub tests: fake engine binaries (Python stubs printing canned `--handshake` replies) driven
   through the server's decision matrix — every A.3 row, including legacy mode, refuse-on-bounds, declared
   degrade, unknown-capability ignore. Lives in the serve/ suite (95 files today).
2. Schema drift gate: a CPU test that parses `schemas/*.json` and diffs the key sets against the C++ mirror
   table and the Python driver tables (A.5) — fails on any undeclared drift.
3. Profile round-trips (B.1): synthetic tiny profiles — new header read/write, legacy size-only read for
   DS4/MM3/IK2 shapes, wrong-version refusal messages, flags-bit u64 path.
4. Index version parsing (B.2): versioned/legacy/unparseable first lines and `format_version` keys for each
   index family.
5. Tuning dual-read (B.4): a table with each of the three magics loads; the writer emits the new one.
6. JSON schema validation (B.5): every server-written JSON fixture validates against its declared schema.
7. Identity dual-read (B.3): old identity strings accepted in-window, refused after; the refuse-and-NOTE path.

**GPU tests — the manager's (listed in the REPORT, never run here):**

- The handshake end-to-end on a card box: every engine binary started through `serve/`, old server ↔ new
  engine and new server ↔ old engine both degrading as declared (PLAN-DRAFT phase 1's card list).
- Session/slot restore across the upgrade on a card box (a conversation written by the current release,
  resumed by the 1.4 build, and the reverse where the format allows).
- Pack reading on cards after C7: a `.strata` pack, a native-expert pack, DS4/HY4 `engram.bin`, the shipped
  expert profiles (old size-only and new header) — each engine loads its real pack and produces the expected
  output.
- The tuning-table dual-read on a card box with an existing `tools/hip/*.txt` table (old magic).
- The legacy-mode note path on a real old binary next to a new server.

## E. Open questions (carried; for Ken / the implementation plan)

1. `data/expert-profile-qwen4.bin` is referenced (`saguaro.py:789`) but not in the repo — generated at setup,
   or dead? (ondisk-formats §9; C6 must know whether to regenerate it.)
2. The two engram formats (`DSE1` vs `HYE1`) differ in field order and meaning — converge in 1.4, or declare
   both forever? (ondisk-formats §9; B.3 does not block on it.)
3. Should the session identity record be exchanged in the handshake (A.2 `profiles`) as well as written to
   files, or stay file-internal? (This design says: declared in the handshake, written to files — but the
   dual-read window makes it reversible.)
4. `.strata` (container) and strata-pack (manifest+bins) are two pack formats for two engine families —
   converge or keep two declared containers? (ondisk-formats §9; B.2 versions both either way.)
5. Which engines actually set `SAGUARO_GLM_SLOT_KEEP=1` on a stock install (the GLM slot folder is emptied at
   start otherwise, `src/program/generate.cpp:1400,1446`)? One grep before 1.4 changes the folder layout.
   (ondisk-formats §9.)
6. The exact `min_server`/`max_server` bounds policy: does the server refuse on a *newer* server
   (max_server) or only warn? This design says refuse (declared bounds are the point), but it is a behaviour
   change users will notice on mixed installs.
7. Does `--handshake` need a `--handshake=json` vs text mode for shells/humans? This design says JSON only
   (one mode, one parser); `--version` stays human-readable as it is.