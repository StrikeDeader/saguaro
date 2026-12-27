# NEW-FAMILY.md — what a new family needs from the shared host

ports-look-143, base saguaro/q1-merge-142c. Read from the two families that work on `saguaro-model`
(models/glimmer, models/nemochonk) and from the host itself (app/model_host, runtime/sched, runtime/conv,
runtime/mem). Review and docs only; every statement below is checked against the code that is here and
cited file:line. ref/ARCH-saguaro.md is the interface's charter but is not in this worktree (ref/ holds
RULES.md only); where the headers cite it, the code is cited instead.

## 1. The seat

A family is a library under `models/<family>/` registering two functions on the registry of
include/saguaro/model/model.hpp:587 (`register_family(name, describe, factory)`), through an explicit
`register_<family>()` call in `models/<family>/register.cpp` — never a static registrar: a static object
in an archive member nothing references is never linked (models/glimmer/register.cpp:49-51,
models/nemochonk/model/register.cpp:1-9). `describe` returns the `ModelSpec` (model.hpp:298-314): info,
caps, must weights, expert groups, state parts, the scratch function, vision, determinism class,
answer_reserve, placement. `factory` builds the `Model` (model.hpp:458-531). `app/model_host`
(`saguaro-model`) is the composition root — the only code that names both the runtime and the families
(host_main.hpp:29) — and links every family library (CMakeLists.txt:3770). A pack's
`general.architecture` picks the family (host_main.cpp:75-76, 347-363) or `--family` names it.

## 2. Files a family has, and why

| File / folder (both families unless named) | Why |
|---|---|
| `register.cpp` | the registry entry: describe + factory + `register_<family>()` (glimmer/register.cpp, nemochonk/model/register.cpp) |
| `CMakeLists.txt` | the family's targets and tests; the root adds it with `add_subdirectory` (CMakeLists.txt:3717,3719) |
| `loader/gguf_loader.hpp` | the pack's reader — header-only, CPU-only, no runtime dependency (glimmer/loader/gguf_loader.hpp:2) |
| `loader/describe_main.cpp` | the family's one CLI, `<family>_describe` (glimmer/CMakeLists.txt:11-12, nemochonk/CMakeLists.txt:9-10); nemochonk also ships `model/run_main.cpp` = `nemochonk_model_run` (nemochonk/CMakeLists.txt:137-138) |
| `<family>_spec.hpp` | describe()'s bridge: the loader's numbers onto the runtime's ModelSpec — pure, total (glimmer/glm_spec.hpp:1-13, nemochonk/model/nc_spec.hpp:1-8,366-368) |
| `<family>_place.hpp` | the placement: the family's stages over the host's device set (glimmer/glm_place.hpp, nemochonk/model/nc_place.hpp) |
| `kernels/` | one API per component, one implementation per build: CPU twin + CUDA/HIP single source (glimmer adds Metal) — the nemochonk_kernels pattern (nemochonk/CMakeLists.txt:24-49, glimmer/CMakeLists.txt:19-41) |
| the Model's own files | bind/prefill/decode, the state's layout and views, the memory seat, the experts, the graphs, the vision handoff (glimmer/glm_model.cpp + glm_mem.{cu,_cpu.cpp}; nemochonk/model/nc_model.cpp + nc_dev/nc_state/nc_experts/nc_graph/nc_vision/nc_ops_*) |
| the drafter's library | the model-provided head, its own target and tests (glimmer/kernels/dflash2.*, nemochonk/mtp/) |
| `moe/` (MoE only) | the expert library: buffer plan, CPU lane, GPU kernels (nemochonk/moe/) |
| `vision/` | the `vision::Tower` seat's adapter: glimmer drives an external program (vision/glm_tower.cpp, cfg.vision_exe); nemochonk's encoder is in the host (vision/pixtral.cpp, nc_vision.cpp) |
| `ref/fixture.hpp` | the reference the golden tests read; the fixtures' dir macro comes from the family's ref target (glimmer/CMakeLists.txt:4-7, nemochonk/CMakeLists.txt:2-5) |
| `tests/` | the family's ctest programs (section 6) |

## 3. Every method of model.hpp: when the host calls it, on which thread, what it must never do

Threads (host_loop.hpp:17-19): the io-in thread calls submit/cancel/send_out/take_in/quit (a locked
queue + cv); everything else — the Model, the Store, the rows — runs on the thread that calls run(),
the sched thread (host_main.cpp:1073's es.serve). One more thread exists while a picture request runs:
the loop's encoder thread (host_loop.cpp:1100,1106-1138). The family may run threads of its own
(glimmer's read workers, glm_model.cpp:2554; nemochonk's CPU-lane pool, moe/moe_lane_pool.hpp).

| Method | When | Thread | Must never |
|---|---|---|---|
| `describe(cfg)` :571 | host_main.cpp:830 before the handshake (so the announcement carries the pictures fact, :834); :779 in --describe/--plan; re-called with other configs by hold_units/fit_plan (:597,610,664) | main, before any device work | throw or fail — total: a pack that will not declare lands the empty spec, bind() names the error (glimmer/register.cpp:13-14,42-44; nc_spec.hpp:366-368); allocate; touch a device (model.hpp:4-5,296-297) |
| `factory(cfg)` :572 | host_main.cpp:937, once, after the plan is checked | main | return null unnamed — the host fatals (:938-941) |
| `bind(in)` :474 | host_main.cpp:944, once, before the loop; `in.plan` is the planner's verdict (may be null) | main | allocate outside what the placement booked (model.hpp:467-469); hold conversation state (:218-219) |
| `set_stop_flag` :522 | HostLoop ctor, host_loop.cpp:167, before the first call; set once by quit() (:272) | main | block on it; piece-working prefill checks it between pieces and returns Status::stopped + done (model.hpp:519-521; nc_model.cpp:2615-2616) |
| `drafter()` :511 | HostLoop ctor, host_loop.cpp:171 (only when --draft > 0); owned by the model, valid after bind | main | — ; `propose()` runs per step group, host_loop.cpp:1460, sched thread; the drafter's parts ride the SeqView (DRAFT-3, model.hpp:340-347) |
| `tower()` :512 | HostLoop ctor, host_loop.cpp:177 | main | — ; `peak_bytes()` at run()'s start (:295) and per picture (:1233), `place()`/`set_gpu()` at admission (pic_place, :1255,1257,1296,1305) on the sched thread; `encode()` on the encoder thread (:1123). peak_bytes never 0 for a family that takes pictures (model.hpp:410-414); the place is reported, not planned — nothing reserved at load (model.hpp:388-393) |
| `lanes()` :497 | HostLoop ctor (:185) and every turn (:343) | sched | — |
| `reserve(shape)` :499 | HostLoop ctor, once, the largest shape (:188) | main | — ; a failure ends the load (:189-190) |
| `warm(shapes)` :502 | HostLoop ctor, after reserve (:192) | main | take more than a few seconds (model.hpp:500-501) |
| `read_chunk()` :518 | host_main.cpp:1018, after bind; 0 → the host's 512 (:1025) | main | — |
| `prefill(row, chunk, ctx)` :478 | read_one, host_loop.cpp:858 — one chunk per call | sched | allocate logits (the window is the runtime's, model.hpp:328-334); write cells below `pos` the runtime relies on (:257-260); ignore the stop flag when it works in pieces |
| `reads_beside` :488, `read_begin` :489, `read_landed` :490, `read_finish` :491 | read_rows: read_begin once (:854), read_landed polled at least a few times a second (:367), read_finish (:369); defaults fall back to prefill | sched (the family's own threads do the work) | more than one read under way; `row`/`chunk`/`ctx` outlive read_finish — they are the caller's until then (model.hpp:485-487) |
| `decode(step, out)` :483 | the default step when begin() is not overridden (:504) | sched | return with logits incomplete — a family launching on its own non-blocking stream synchronizes it before returning (model.hpp:480-482) |
| `begin/landed/finish(lane)` :504-508 | begin_group (:1516), decode_turn polls landed (:1349), finish_group (:1532) | sched | leave anything under way after a failed begin (:503); steps must land in the order they began (:494-496) |
| `quiet()` :516 | run()'s idle path, host_loop.cpp:309-313, after the host's on_quiet (take_back) | sched | do it on a step's path — a cache settles here, off it (model.hpp:514-515) |
| `give_way/take_back(dev, bytes)` :529-530 | via the CardBudget (host_plan.hpp:429-507) wired at host_main.cpp:992-999: make_room/shortfall callbacks; take_back at quiet (:1030-1033) | sched; give_way may be asked with steps under way (model.hpp:527) | hand back bytes a step under way uses |

State: the runtime allocates every declared StatePart and hands it back as `SeqView::kv` (PartView,
model.hpp:216-244); the model reads and writes it only through those views and holds no conversation
state of its own (:218-219). A per-cell region is `blocks` position-major runs the Store grows,
windows and saves by (:101-104, 234-239) — save/restore is the Store's, the family never sees it.

## 4. The order of a session

1. **start** — settings-file seeds the defaults, argv wins (host_main.cpp:708-728); the family is
   found (:733-739); the ModelConfig is built (:741-772: the mtp-<pack> probe — skipped for glimmer,
   :744-752; mmproj :755; vision_exe :759; topology :771).
2. **describe + plan** — describe() before the handshake (:830-839); invisible-card and CPU-only
   refusals (:848-862); fit_plan (:869 → :642-677): the K/V window (resolve_window :542-582), the
   per-card plan, host-held units (hold_units :586-617, load_units :621-638), the wide-read fallback;
   the placement and the cards' lines are checked before any load (:891-923); the cache slots and
   stream widths are sized (:925-936). --describe/--plan stop here (nothing loads, host_main.hpp:15-21).
3. **bind** — factory (:937); bind (:944); the Store is set up and saved conversations are restored
   (:951-1003 — bytes only, the family is not asked); HostConfig (:1004-1037: decode_share from
   reads_beside :1013, the draft width from the drafter :1017, read_chunk :1018); the HostLoop ctor
   (:1038) runs set_stop_flag, drafter(), tower(), lanes(), reserve(), warm() and allocates the logits
   window (host_loop.cpp:164-210); loop.ready() (:1039).
4. **serve** — es.info / es.ready / es.serve(loop) (:1051-1073); run() on the sched thread.
5. **read** — per turn: drain, Store service, admit, open, read_rows → read_one → read_begin/prefill
   (host_loop.cpp:326-356, 854, 858). A picture request's encode runs on the encoder thread; its place
   is chosen at admission (pic_place :1227-1313).
6. **step** — decode_turn → start_groups → begin_group (drafter propose :1460, m_.begin :1516) →
   finish_group (m_.finish :1532) → the picks → the tokens out (:1333-1345).
7. **save** — save_due() each turn (:333): an idle conversation goes to the session dir while the loop
   has nothing else to do; the Store's io thread writes the files. The exit save runs at the end
   (host_main.cpp:1078-1083).
8. **give-way** — a card short of room for a growth asks the family for bytes (make_room/shortfall →
   give_way, host_main.cpp:988-998); at a quiet point the free budget is taken back (take_back,
   :1030-1033 → host_loop.cpp:311).
9. **stop** — quit() (the signal watcher, host_main.cpp:1047-1050, or the server) sets the stop flag
   and quit_ (host_loop.cpp:271-278); the rows end as cancelled, run() returns, the Store saves all,
   the loop's destructor joins the encoder thread and releases the window (:223-234).

## 5. Where a family is named outside its folder (checklist)

- CMakeLists.txt:3717,3719 add_subdirectory; :3770 saguaro-model links nemochonk_model + glimmer_model;
  :3802-3811 glm_read_device_test/glm_read_beside_test; :3861-3868 host_place_test links both;
  :3875-3884 glm_draft_loop_test; :3886-3898 saguaro-model-fake compiles nemochonk's sources;
  :3905-3913 host_fake_cards_py names the three fake-card test classes. tools/build_stamp.py:57 —
  the saguaro-model stamp hashes app/, models/nemochonk, models/glimmer, models/qfn.
- app/model_host: main.cpp:20-22 the registration calls (register_nemochonk, register_glimmer — a new
  family registers here); host_main.cpp:75-76 kArchFamily ("nemochonk"→nemochonk, "muse-glimmer"→
  glimmer); :744-752 the mtp-<pack> probe skips glimmer; tests/fake_main.cpp:24-25 the fake engine's
  registrations. Elsewhere outside models/ only comments cite the families (img1.hpp:5, store.hpp:40),
  except runtime/experts/src/residency.cpp:498-499 — the runtime reads nemochonk's expert-profile file.
- families/: glimmer.py:21,26,59 and nemochonk.py:26,31,73 — the setup descriptors (FAMILY, ENGINE =
  saguaro-model, the catalog path); checked by tools/test_family_descriptors.py:67,75-76,89-91,108-109.
- serve/: model_host.py:47,50-86 (the "model-host" engine, host_args' keys: family, mtp_pack, mmproj,
  vision_exe, ...); server.py:91 imports serve.families' glimmer + nemochonk; families/glimmer.py and
  families/nemochonk.py (the server's pieces; nemochonk's server name is "mistral5",
  serve/families/mistral5.py + serve/mistral5_encoding.py; glimmer's is serve/glimmer_encoding.py);
  test_model_host.py:1014,1438,1495 the fake-card classes.
- saguaro.py:437-448 glimmer_vision_exe; :517,522 the SHOWN names; :534 FAMILIES; :2241-2242 min_cc;
  :2791-2794 a config's family (mistral5 → nemochonk); :2923-2924 the menu rows; :5980-5981 the setup
  imports; :9777-9780 set_up routing; :17096-17105 the config paths; :17205/:17260 set_up_nemochonk /
  set_up_glimmer.
- tools/: glimmer/ — models.json (the catalog), setup.py:283 host_config(), goldens.py (the fixtures),
  test_loader.py, vision/ (the vision-glimmer program), chat_template.jinja, generation_config.json;
  nemochonk/ — models.json, setup.py:328 host_config(), goldens.py, test_loader.py, names.py;
  maya_quants.py:28,31,72-73 (the config's family names, the sampling defaults);
  config_names.py:120 locate (the config file names).
- configs/: the configs/ folder holds the legacy engines' configs only; the model host's configs are
  `saguaro-nemochonk-<geometry>.json` / `saguaro-muse-glimmer-1.5-30b.json` at the repo root
  (saguaro.py:17096-17105), written by the setup's write_config_*.
- docs/: models/glimmer.md, models/nemochonk.md (the user pages), MODELS.md:48-49 (the table rows),
  design/DESIGN-glimmer-shared.md (the shared-kernel rule); tools/test_models_doc.py checks the pages.

## 6. The tests a family must have

From both CMakeLists — a family without these does not integrate:

1. Fixtures: `tools/<family>/goldens.py check` as a ctest FIXTURES_SETUP (glimmer_fixtures,
   nemochonk_fixtures) + `<family>_ref_test` over ref/fixture.hpp (glimmer/CMakeLists.txt:421-428,
   nemochonk/CMakeLists.txt:307-314).
2. Loader: `<family>_loader_test` (C++) + `<family>_loader_py` driving `<family>_describe`
   (glimmer/CMakeLists.txt:433-440, nemochonk/CMakeLists.txt:317-324).
3. Kernel tests: the CPU backend compiled into every build, synthetic + fixture-parity (e.g.
   glimmer/CMakeLists.txt:196-228,446-450; nemochonk/CMakeLists.txt:180-208,326-341).
4. Declaration: the spec's numbers against the tiny pack (glimmer_spec_test,
   glimmer/CMakeLists.txt:488-492; nemochonk's flash_geometry_test, nemochonk/CMakeLists.txt:424-428).
5. Placement: pure, no device (glimmer_place_test, nemochonk_place_test —
   glimmer/CMakeLists.txt:185-188, nemochonk/CMakeLists.txt:437-446).
6. Model end to end on the tiny goldens (glimmer_model_test, nemochonk_model_test) + gpu::fake
   multi-card runs (glimmer_layout_test / glimmer_kv_tier_test, glimmer/CMakeLists.txt:510-523;
   nemochonk_model_place_fake_test and its arms, nemochonk/CMakeLists.txt:450-511).
7. Drafter: library parity + a HostLoop draft-loop test over the family (glimmer_dflash2_test,
   glm_draft_loop_test — CMakeLists.txt:3875-3884; nemochonk_mtp_parity_test / mtp_chain_test,
   nemochonk/CMakeLists.txt:386-394).
8. Vision, when there is a tower (glm_vision_test + glm_tower_test, glimmer/CMakeLists.txt:377-393;
   nemochonk_vision_test + nemochonk_vision_seat_test, nemochonk/CMakeLists.txt:173-176,529-540).
9. Host-level: host_place_test (the placement reports through the host, CMakeLists.txt:3861-3868) and
   serve/test_model_host.py's fake-card classes (:1014,1438,1495).
10. Device tests labelled `<family>-device` with SKIP_RETURN_CODE 77 — built on a GPU build, run on
    the manager's cards, never in the CPU ctest (glimmer/CMakeLists.txt:249-288;
    nemochonk/CMakeLists.txt:576-611).

## 7. What the two families do differently (listed, no reason given)

1. Glimmer overrides reads_beside/read_begin/read_landed/read_finish — a read runs on the family's own
   worker threads (glm_model.cpp:2601,2719-2834); nemochonk leaves all four at the defaults.
2. Nemochonk overrides quiet() — the expert refill settles there (nc_model.cpp:2965-2975); glimmer
   keeps the default no-op.
3. Nemochonk checks set_stop_flag between its prefill passes, Glimmer between the walks of its plain read; Glimmer's
   wide read ends with its call (at most 4,096 tokens; the host stops between calls).
4. Glimmer overrides reserve()/warm() (glm_model.hpp:66-67); nemochonk keeps the defaults and reserves
   its kernel scratch inside bind instead (nc_model.hpp:192,289).
5. The drafter: glimmer's DFlash-2 is a separate GGUF with its own name rule (dflash-* beside the pack,
   glimmer/loader/gguf_loader.hpp:558,565; the host's generic mtp- probe skips it, host_main.cpp:744-752);
   nemochonk's MTP head is in the pack or in mtp-<pack> (the generic probe).
6. Vision: glimmer's tower drives an external program (cfg.vision_exe, glimmer/vision/glm_tower.cpp);
   nemochonk's tower is in the host (nc_vision.cpp, vision/pixtral.cpp) and reads cfg.mmproj by name.
7. Glimmer is dense: no ExpertGroup, no expert cache, no CPU lane; nemochonk is MoE: expert groups,
   cache slots, stream stages, the CPU lane, give_way handing expert chunks back (nc_model.cpp:2987).
8. State parts: glimmer declares kv_global (per cell, both tiers) + kv_local (fixed ring) + drafter_kv
   (fixed) (glm_spec.hpp:16-25); nemochonk declares one part per block — kv.<b> (both tiers),
   index_keys.<b> + index_scales.<b> (VRAM), gdp.<b> (both tiers), gdp_window.<b> (VRAM), mtp_h,
   nc_meta (host) (nc_spec.hpp:20-23).
9. lanes(): glimmer reports its bound placement's (glm_model.cpp:2851); nemochonk reports 1 unless it
   is in step mode on a device with a HostBounce handoff between stages (nc_step.inc:485-490).
10. nemochonk ships a second executable, nemochonk_model_run (nemochonk/CMakeLists.txt:137-138);
    glimmer ships none beside <family>_describe.
11. Glimmer has a Metal backend (glimmer/CMakeLists.txt:21-22,31-32,69-70); nemochonk has CPU, CUDA
    and HIP only.