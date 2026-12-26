# all-quants-port-142 - menu texts

Every text shown to the user in the all-quants setup menu (the D-068 file tree, PLAN-all-quants-setup-141
item 1), exactly as the ported code shows it, with its place. The owner reads this before the texts ship.

How to read it: Part 1 gives the templates - the question, intro, row and refusal lines the code composes
at run time, with `file:line` places in the ported tree. Part 2 is the rendered appendix: `QT.menu_text`
for each of the nine catalogs (DeepSeek's two versions) on the four PCs the original report's appendix
used. The front-list notes and the branches' file names, sizes and scores come from the catalogs
(`tools/quant_tree.py`'s `TABLES` and the per-model catalog data); the fit word, the state and the `*`
mark are computed per PC. The appendix is generated with no explicit recommendation (`rec=None`): at
setup time `*` follows `tree_rec` (`saguaro.py:6488`) - the family flow's own rule - so a front list
whose table rec is "flow" (GLM) carries no `*` here, and the other families' `*` is the table's pick,
not the flow's. Regenerate with `QT.menu_text(model_id, pc, "cuda")`.

Scope: the tree surface only - the text menu and the TUI, which render the same `choose()` calls
(`saguaro.py:6592` `choose_quant_tree`, `saguaro.py:6826` `tree_choose`). The families' pre-existing
flat menus (shown when a family has no tree, a GGUF of the user's own, or a model the catalog does not
cover) are unchanged by this port and are not listed. The Models web page reads the same tree
(`tools/quant_tree.py:547`); its row construction is the same `File.row` / `front_rows` / `branch_rows`.

## Part 1 - the templates

### The front list (`saguaro.py:6592` `choose_quant_tree`, rows `tools/quant_tree.py:807` `front_rows`)

- Question: `Which {tree.name} file?` (e.g. "Which GLM-5.3-Flash file?")
- Intro: "The setup's picks and every file of every quant maker.  * is the recommendation for this PC;
  a file the engine cannot run here says so and is not offered."
- Curated pick row: the file's shown name, plus ` *` when it is the recommendation; the note
  "recommended for this PC" when recommended; the about is the pick's one plain reason (the catalog's
  note), with the file's state and why appended as ` - {state} ({why})` when the state is not already
  in it.
- Maker branch row: `{maker} ({n} file[s])` with the about "all of its files, smallest to largest".
- All-front refusal under `--yes` (`saguaro.py:6628`): "{tree.name}'s front list is listed but not
  offered on this PC" / "open a maker's branch, or set up on a PC that runs one of them".  (The code at
  :6628 prefixes "every file of" - "every file of {tree.name}'s front list is listed but not offered on
  this PC"; the quote stays word for word, Ken's to approve - the discrepancy is disclosed, not changed
  (REPORT-all-quants-fix-142.md, step 3).)

### A maker's branch (`saguaro.py:6635`, rows `tools/quant_tree.py:827` `branch_rows`)

- Question: `{maker}'s files` (e.g. "unsloth's files").
- Intro: "Smallest to largest.  A file the engine cannot run here is listed, not hidden, and not offered."
- File row: shown name, plus ` *` when recommended, plus `  [not supported yet]` when the state is
  "not supported yet"; the size is `{gb:.1f} GB`; the about is `File.row` (`tools/quant_tree.py:524`):
  score, fit word and state joined with ` - `, then the why appended for "not supported yet" /
  "slow path only", else the file's note.
- Fit words (`tools/quant_tree.py:469` `fit_word`): "all on the cards" / "part in RAM" / "does not fit"
  (empty when the PC is unknown).
- States (`tools/quant_tree.py:484` `state_of`): "" (runs) / "slow path only" / "not supported yet" /
  "unknown"; the why line for the slow path, when the catalog gives none, is "the fast path refuses it;
  the engine's reference path (SAGUARO_GLM_SLOW=1) may take it - not verified on hardware"; for
  "unknown": "this backend's gate was not read in the catalog's run".
- Last row: `back` with the about "the front list again".

### Offer warnings (`saguaro.py:6569` `tree_offerable`)

- Not offered: "{shown} is listed but not offered: {state}" plus ` ({why})` when there is a why.
- Too large (never a refusal): "{shown} ({gb:.0f} GB) is bigger than this PC's memory ({budget:.0f} GB
  of VRAM + RAM): it reads from the SSD on every token - slower, but it runs", then the question
  "Install it anyway? (y/n)".

### The gate refusal (`saguaro.py:6826` `tree_choose`, decision point A)

A pick the family's own gate refuses is said and re-asked once, then the setup ends:

- Warning: "{leaf} is not taken on this PC: {why}"
- End: the gate's `why` as the failure, with "run {ME} --setup again and pick a file this PC runs, or
  set up another model: {ME} --setup".

### Family gates (the `why`, `saguaro.py`)

| Family | Place | Refusal text |
|---|---|---|
| GLM (`choose_model`) | `saguaro.py:3002` | "an EXL3 quant runs on NVIDIA GPUs only" (Metal) |
| DeepSeek (`choose_ds4_quant`) | `saguaro.py:10789` | "the EXL3 quants need NVIDIA from compute capability 6.1 on (or AMD); this PC's NVIDIA cards are older - a GGUF quant runs on them" |
| MiniMax (`choose_mm3_quant`) | `saguaro.py:12286` | "{shown} is not published yet" (gguf-xs / gguf-s before publication) |
| QFN (`choose_qfn_quant`) | `saguaro.py:12853` | the flow's own fit line from `qfn_quant_fit` (`saguaro.py:12777`): "{shown} cannot run on this GPU: its {v:.0f} GB cannot hold the {need:.1f} GB a card of this layout must: its share of the dense weights and a minimum resident K/V, {ACTIVATIONS_GIB} GB of activations and {RESERVE_GIB:.1f} GB kept free" / "{shown} cannot run with {ram:.0f} GB of RAM: at least about {rmin:.0f} GB - the dense weights, the engine's buffers and the system; the experts stream from the GPU's VRAM, the RAM tier and the SSD" |
| Qwen4 (`qwen4_choice`) | `saguaro.py:14328` | `Q4F.fit`'s own "why" via `qwen4_fit_why` (`saguaro.py:14265`) |
| Inkling 2 (`choose_ik2_quant`) | `saguaro.py:16100` | "{shown} is not published yet" (flow leaves not published) |
| Glimmer (`choose_glimmer_pack`) | `saguaro.py:17586` | "{leaf} is not pinned yet - {GL.CATALOG.name}'s gate holds it" (flow leaves not yet pinned) |
| NemoChonk (`choose_nemochonk_pack`) | `saguaro.py:17525` | "{leaf} is not a pinned pack of NemoChonk {name}" (flow leaves not offered) |

DeepSeek's flow-table leaves (unsloth's MXFP8-table quants packed with Saguaro's Q6_K tables) are
offered through (`offered=`, `saguaro.py:10788`); the row still says what the catalog says.

### Pack menus carrying the tree as "all files" (manager decision 3)

Glimmer (`saguaro.py:17571`) and NemoChonk (`saguaro.py:17510`) keep their pack menu as the authority;
one extra row, `all files`, about "every file of every quant maker - the setup's recommendation for
this PC first", opens the tree above. Backing out of the tree returns to the pack menu.

### A catalog file the setup does not yet pack (`saguaro.py:6766` `tree_leaf_take`, `saguaro.py:6813` `tree_route`)

- Download lines: "{n} file(s), about {total:.0f} GB, into {d} ({free:.0f} GB free there)"; "Source:
  https://huggingface.co/{repo} at {revision[:12]}; the files' own license applies.  Resumable: running
  the setup again continues an interrupted download."; per file "{path} downloaded" / "{path} already there".
- Not enough space: "not enough free space in {d}: about {total:.0f} GB are needed ({total:.0f} GB of
  files + the pack)" / "free some space, or put the model on another drive: {ME} --setup --models-dir ...".
- After download: "{leaf} is in {d}", then "The files are downloaded and checked, but the family's pack
  / config wiring for this published file is an open item (REPORT-all-quants-setup-141.md): the
  engine's config for it is not written yet.  A file the setup packs end to end is one of the tree's
  recommended picks (the * leaf)."
- Under `--preview` / `--check` (said, never done): "{said}: would download {leaf}'s {n} file(s), about
  {total:.0f} GB with the companions the pick carries, into the models folder - nothing is fetched,
  written or checked here"; "the family's pack / config wiring for a published file like this is an open
  item (REPORT-all-quants-setup-141.md)".
- `--quant` errors (`saguaro.py:6721` `quant_option`): "--quant {leaf}: --model must name a model with
  a file tree - glm, deepseek, minimax, qfn, qwen4, ik2, glimmer, nemochonk (Hy4, Ling and ERNIE have
  no tree; --model-dir / --gguf-dir name a file of your own)" / "--quant {leaf}: not a file of
  {model_id}'s tree - one of {first 14 leaves} ..., or a name of your own with --model-dir / --gguf-dir".

## Part 2 - the rendered appendix (the four PCs)

### GLM-5.3-Flash (`glm`)

#### 16 GB - 1x 16 GB card, 32 GB RAM
```
== GLM-5.3-Flash (glm) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - Maya-S v2 (IQ2_XXS)
      the setup's measured default: 96.5 GB holds most of the model in memory, the MTP drafting block comes with it
  - UD-IQ2_XXS
      runs on any NVIDIA or AMD GPU; 102 GB, a step closer to the original than IQ2_XXS-class quants of ours
  - UD-Q2_K_XL
      109 GB: the K-build's measured quality, the same reach as the default
  - UD-IQ4_XS
      157 GB: near the original's quality band, for a PC with 160 GB+ of VRAM + RAM
  - unsloth (12 files): all of its files, smallest to largest
  - Maya (6 files): all of its files, smallest to largest
  - turboderp (3 files): all of its files, smallest to largest

branch unsloth (12 files, smallest to largest):
  - UD-IQ1_S  93.1 GB  - does not fit
  - UD-IQ1_M  97.6 GB  - does not fit
  - UD-IQ2_XXS  101.8 GB  - does not fit
  - UD-Q2_K_XL  108.7 GB  - does not fit
  - UD-IQ3_XXS  120.4 GB  - does not fit
  - UD-Q3_K_XL  147.5 GB  - does not fit
  - UD-IQ4_XS  156.8 GB  - does not fit
  - UD-Q4_K_XL  199.7 GB  - does not fit
  - UD-Q5_K_XL  240.3 GB  - does not fit
  - UD-Q6_K_XL  291.8 GB  - does not fit
  - Q8_0  341.0 GB  - does not fit
  - BF16  641.6 GB  - does not fit - slow path only - experts down BF16

branch Maya (6 files, smallest to largest):
  - Maya-XS (IQ1_S)  73.4 GB  - does not fit
  - Maya-S24  94.7 GB  - does not fit
  - Maya-S v2 (IQ2_XXS)  96.5 GB  - does not fit
  - Maya-M  116.0 GB  - does not fit
  - Maya-M-Derisked  116.0 GB  - does not fit
  - Maya-L  156.3 GB  - does not fit

branch turboderp (3 files, smallest to largest):
  - EXL3 3.05 bpw  125.3 GB  - does not fit
  - EXL3 4.05 bpw  165.2 GB  - does not fit
  - EXL3 self-calibrated 4.10 bpw  167.8 GB  - does not fit
```

#### 24 GB - 1x 24 GB card, 64 GB RAM
```
== GLM-5.3-Flash (glm) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - Maya-S v2 (IQ2_XXS)
      the setup's measured default: 96.5 GB holds most of the model in memory, the MTP drafting block comes with it
  - UD-IQ2_XXS
      runs on any NVIDIA or AMD GPU; 102 GB, a step closer to the original than IQ2_XXS-class quants of ours
  - UD-Q2_K_XL
      109 GB: the K-build's measured quality, the same reach as the default
  - UD-IQ4_XS
      157 GB: near the original's quality band, for a PC with 160 GB+ of VRAM + RAM
  - unsloth (12 files): all of its files, smallest to largest
  - Maya (6 files): all of its files, smallest to largest
  - turboderp (3 files): all of its files, smallest to largest

branch unsloth (12 files, smallest to largest):
  - UD-IQ1_S  93.1 GB  - part in RAM
  - UD-IQ1_M  97.6 GB  - does not fit
  - UD-IQ2_XXS  101.8 GB  - does not fit
  - UD-Q2_K_XL  108.7 GB  - does not fit
  - UD-IQ3_XXS  120.4 GB  - does not fit
  - UD-Q3_K_XL  147.5 GB  - does not fit
  - UD-IQ4_XS  156.8 GB  - does not fit
  - UD-Q4_K_XL  199.7 GB  - does not fit
  - UD-Q5_K_XL  240.3 GB  - does not fit
  - UD-Q6_K_XL  291.8 GB  - does not fit
  - Q8_0  341.0 GB  - does not fit
  - BF16  641.6 GB  - does not fit - slow path only - experts down BF16

branch Maya (6 files, smallest to largest):
  - Maya-XS (IQ1_S)  73.4 GB  - part in RAM
  - Maya-S24  94.7 GB  - does not fit
  - Maya-S v2 (IQ2_XXS)  96.5 GB  - does not fit
  - Maya-M  116.0 GB  - does not fit
  - Maya-M-Derisked  116.0 GB  - does not fit
  - Maya-L  156.3 GB  - does not fit

branch turboderp (3 files, smallest to largest):
  - EXL3 3.05 bpw  125.3 GB  - does not fit
  - EXL3 4.05 bpw  165.2 GB  - does not fit
  - EXL3 self-calibrated 4.10 bpw  167.8 GB  - does not fit
```

#### 2x 24 GB - 2x Tesla P40 (24 GB each), 64 GB RAM
```
== GLM-5.3-Flash (glm) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - Maya-S v2 (IQ2_XXS)
      the setup's measured default: 96.5 GB holds most of the model in memory, the MTP drafting block comes with it
  - UD-IQ2_XXS
      runs on any NVIDIA or AMD GPU; 102 GB, a step closer to the original than IQ2_XXS-class quants of ours
  - UD-Q2_K_XL
      109 GB: the K-build's measured quality, the same reach as the default
  - UD-IQ4_XS
      157 GB: near the original's quality band, for a PC with 160 GB+ of VRAM + RAM
  - unsloth (12 files): all of its files, smallest to largest
  - Maya (6 files): all of its files, smallest to largest
  - turboderp (3 files): all of its files, smallest to largest

branch unsloth (12 files, smallest to largest):
  - UD-IQ1_S  93.1 GB  - part in RAM
  - UD-IQ1_M  97.6 GB  - part in RAM
  - UD-IQ2_XXS  101.8 GB  - part in RAM
  - UD-Q2_K_XL  108.7 GB  - part in RAM
  - UD-IQ3_XXS  120.4 GB  - does not fit
  - UD-Q3_K_XL  147.5 GB  - does not fit
  - UD-IQ4_XS  156.8 GB  - does not fit
  - UD-Q4_K_XL  199.7 GB  - does not fit
  - UD-Q5_K_XL  240.3 GB  - does not fit
  - UD-Q6_K_XL  291.8 GB  - does not fit
  - Q8_0  341.0 GB  - does not fit
  - BF16  641.6 GB  - does not fit - slow path only - experts down BF16

branch Maya (6 files, smallest to largest):
  - Maya-XS (IQ1_S)  73.4 GB  - part in RAM
  - Maya-S24  94.7 GB  - part in RAM
  - Maya-S v2 (IQ2_XXS)  96.5 GB  - part in RAM
  - Maya-M  116.0 GB  - part in RAM
  - Maya-M-Derisked  116.0 GB  - part in RAM
  - Maya-L  156.3 GB  - does not fit

branch turboderp (3 files, smallest to largest):
  - EXL3 3.05 bpw  125.3 GB  - does not fit
  - EXL3 4.05 bpw  165.2 GB  - does not fit
  - EXL3 self-calibrated 4.10 bpw  167.8 GB  - does not fit
```

#### 4x T4 - 4x Tesla T4 (16 GB each), 128 GB RAM
```
== GLM-5.3-Flash (glm) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - Maya-S v2 (IQ2_XXS)
      the setup's measured default: 96.5 GB holds most of the model in memory, the MTP drafting block comes with it
  - UD-IQ2_XXS
      runs on any NVIDIA or AMD GPU; 102 GB, a step closer to the original than IQ2_XXS-class quants of ours
  - UD-Q2_K_XL
      109 GB: the K-build's measured quality, the same reach as the default
  - UD-IQ4_XS
      157 GB: near the original's quality band, for a PC with 160 GB+ of VRAM + RAM
  - unsloth (12 files): all of its files, smallest to largest
  - Maya (6 files): all of its files, smallest to largest
  - turboderp (3 files): all of its files, smallest to largest

branch unsloth (12 files, smallest to largest):
  - UD-IQ1_S  93.1 GB  - part in RAM
  - UD-IQ1_M  97.6 GB  - part in RAM
  - UD-IQ2_XXS  101.8 GB  - part in RAM
  - UD-Q2_K_XL  108.7 GB  - part in RAM
  - UD-IQ3_XXS  120.4 GB  - part in RAM
  - UD-Q3_K_XL  147.5 GB  - part in RAM
  - UD-IQ4_XS  156.8 GB  - part in RAM
  - UD-Q4_K_XL  199.7 GB  - part in RAM
  - UD-Q5_K_XL  240.3 GB  - does not fit
  - UD-Q6_K_XL  291.8 GB  - does not fit
  - Q8_0  341.0 GB  - does not fit
  - BF16  641.6 GB  - does not fit - slow path only - experts down BF16

branch Maya (6 files, smallest to largest):
  - Maya-XS (IQ1_S)  73.4 GB  - part in RAM
  - Maya-S24  94.7 GB  - part in RAM
  - Maya-S v2 (IQ2_XXS)  96.5 GB  - part in RAM
  - Maya-M  116.0 GB  - part in RAM
  - Maya-M-Derisked  116.0 GB  - part in RAM
  - Maya-L  156.3 GB  - part in RAM

branch turboderp (3 files, smallest to largest):
  - EXL3 3.05 bpw  125.3 GB  - part in RAM
  - EXL3 4.05 bpw  165.2 GB  - part in RAM
  - EXL3 self-calibrated 4.10 bpw  167.8 GB  - part in RAM
```

### DeepSeek V4 - 1.0 (`ds4-1017`)

#### 16 GB - 1x 16 GB card, 32 GB RAM
```
== DeepSeek-V4.1-Flash-1017 (ds4-1017) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - UD-Q8_K_XL *  [recommended for this PC]
      the setup's measured default: unsloth's GGUF at Q8, KLD 0.047 against the original - not supported yet (table MXFP8)
  - IQ2_XXS
      the publisher's own score: 100.0% of base (93.54), 138 GB - a 2-card PC holds it whole
  - IQ1_M
      121 GB: the publisher's 98.7% of base at the smallest size the engine runs
  - UD-Q2_K_XL
      335 GB: unsloth's K-build, the most quality per card of its builds here
  - unsloth (9 files): all of its files, smallest to largest
  - ISTA-DASLab (4 files): all of its files, smallest to largest
  - Maya (3 files): all of its files, smallest to largest
  - orcarouter (2 files): all of its files, smallest to largest
  - LibertAIDAI (1 file): all of its files, smallest to largest

branch unsloth (9 files, smallest to largest):
  - UD-IQ1_S  233.0 GB  - does not fit
  - UD-IQ1_M  250.4 GB  - does not fit
  - UD-IQ2_XXS  300.5 GB  - does not fit
  - UD-Q2_K_XL  334.8 GB  - does not fit
  - UD-IQ3_XXS  394.7 GB  - does not fit
  - UD-IQ3_S  423.6 GB  - does not fit
  - UD-Q3_K_XL  [not supported yet]  485.1 GB  - does not fit - not supported yet - table MXFP8
  - UD-Q4_K_XL  [not supported yet]  500.7 GB  - does not fit - not supported yet - table MXFP8
  - UD-Q8_K_XL  [not supported yet]  508.4 GB  - does not fit - not supported yet - table MXFP8

branch ISTA-DASLab (4 files, smallest to largest):
  - IQ2_XXS  72.1 GB  - SWE-bench Verified 77.00 (94.8% of base 81.20); LCB v6 88.57 (98.7%) - does not fit
  - IQ1_M  120.7 GB  - 98.7% of base (task avg 92.32 of 93.54) - does not fit
  - IQ2_XXS  138.2 GB  - 100.0% (93.54) - does not fit
  - IQ2_XS  155.2 GB  - 99.8% (93.37) - does not fit

branch Maya (3 files, smallest to largest):
  - Maya-M  - the larger Maya GGUF quant: experts in 3.4 bits, closer to the original
  - Maya-S  - the Maya GGUF quant: experts in 2-3 bits, the most of it in memory
  - Maya-XS  - the smallest GGUF quant: experts in ~1.6 bits, the whole model in a 128 GB PC's memory

branch orcarouter (2 files, smallest to largest):
  - Abliterated 128G  - orcarouter's model with its refusals removed: experts ~1.6 bits; a gated repo - your Hugging Face token
  - Abliterated 256G  - orcarouter's model with its refusals removed: experts 2.5-4.25 bits by layer; a gated repo - your Hugging Face token

branch LibertAIDAI (1 files, smallest to largest):
  - EXL3  - LibertAIDAI's quant, with the DSpark drafter and the vision tower
```

#### 24 GB - 1x 24 GB card, 64 GB RAM
```
== DeepSeek-V4.1-Flash-1017 (ds4-1017) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - UD-Q8_K_XL *  [recommended for this PC]
      the setup's measured default: unsloth's GGUF at Q8, KLD 0.047 against the original - not supported yet (table MXFP8)
  - IQ2_XXS
      the publisher's own score: 100.0% of base (93.54), 138 GB - a 2-card PC holds it whole
  - IQ1_M
      121 GB: the publisher's 98.7% of base at the smallest size the engine runs
  - UD-Q2_K_XL
      335 GB: unsloth's K-build, the most quality per card of its builds here
  - unsloth (9 files): all of its files, smallest to largest
  - ISTA-DASLab (4 files): all of its files, smallest to largest
  - Maya (3 files): all of its files, smallest to largest
  - orcarouter (2 files): all of its files, smallest to largest
  - LibertAIDAI (1 file): all of its files, smallest to largest

branch unsloth (9 files, smallest to largest):
  - UD-IQ1_S  233.0 GB  - does not fit
  - UD-IQ1_M  250.4 GB  - does not fit
  - UD-IQ2_XXS  300.5 GB  - does not fit
  - UD-Q2_K_XL  334.8 GB  - does not fit
  - UD-IQ3_XXS  394.7 GB  - does not fit
  - UD-IQ3_S  423.6 GB  - does not fit
  - UD-Q3_K_XL  [not supported yet]  485.1 GB  - does not fit - not supported yet - table MXFP8
  - UD-Q4_K_XL  [not supported yet]  500.7 GB  - does not fit - not supported yet - table MXFP8
  - UD-Q8_K_XL  [not supported yet]  508.4 GB  - does not fit - not supported yet - table MXFP8

branch ISTA-DASLab (4 files, smallest to largest):
  - IQ2_XXS  72.1 GB  - SWE-bench Verified 77.00 (94.8% of base 81.20); LCB v6 88.57 (98.7%) - part in RAM
  - IQ1_M  120.7 GB  - 98.7% of base (task avg 92.32 of 93.54) - does not fit
  - IQ2_XXS  138.2 GB  - 100.0% (93.54) - does not fit
  - IQ2_XS  155.2 GB  - 99.8% (93.37) - does not fit

branch Maya (3 files, smallest to largest):
  - Maya-M  - the larger Maya GGUF quant: experts in 3.4 bits, closer to the original
  - Maya-S  - the Maya GGUF quant: experts in 2-3 bits, the most of it in memory
  - Maya-XS  - the smallest GGUF quant: experts in ~1.6 bits, the whole model in a 128 GB PC's memory

branch orcarouter (2 files, smallest to largest):
  - Abliterated 128G  - orcarouter's model with its refusals removed: experts ~1.6 bits; a gated repo - your Hugging Face token
  - Abliterated 256G  - orcarouter's model with its refusals removed: experts 2.5-4.25 bits by layer; a gated repo - your Hugging Face token

branch LibertAIDAI (1 files, smallest to largest):
  - EXL3  - LibertAIDAI's quant, with the DSpark drafter and the vision tower
```

#### 2x 24 GB - 2x Tesla P40 (24 GB each), 64 GB RAM
```
== DeepSeek-V4.1-Flash-1017 (ds4-1017) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - UD-Q8_K_XL *  [recommended for this PC]
      the setup's measured default: unsloth's GGUF at Q8, KLD 0.047 against the original - not supported yet (table MXFP8)
  - IQ2_XXS
      the publisher's own score: 100.0% of base (93.54), 138 GB - a 2-card PC holds it whole
  - IQ1_M
      121 GB: the publisher's 98.7% of base at the smallest size the engine runs
  - UD-Q2_K_XL
      335 GB: unsloth's K-build, the most quality per card of its builds here
  - unsloth (9 files): all of its files, smallest to largest
  - ISTA-DASLab (4 files): all of its files, smallest to largest
  - Maya (3 files): all of its files, smallest to largest
  - orcarouter (2 files): all of its files, smallest to largest
  - LibertAIDAI (1 file): all of its files, smallest to largest

branch unsloth (9 files, smallest to largest):
  - UD-IQ1_S  233.0 GB  - does not fit
  - UD-IQ1_M  250.4 GB  - does not fit
  - UD-IQ2_XXS  300.5 GB  - does not fit
  - UD-Q2_K_XL  334.8 GB  - does not fit
  - UD-IQ3_XXS  394.7 GB  - does not fit
  - UD-IQ3_S  423.6 GB  - does not fit
  - UD-Q3_K_XL  [not supported yet]  485.1 GB  - does not fit - not supported yet - table MXFP8
  - UD-Q4_K_XL  [not supported yet]  500.7 GB  - does not fit - not supported yet - table MXFP8
  - UD-Q8_K_XL  [not supported yet]  508.4 GB  - does not fit - not supported yet - table MXFP8

branch ISTA-DASLab (4 files, smallest to largest):
  - IQ2_XXS  72.1 GB  - SWE-bench Verified 77.00 (94.8% of base 81.20); LCB v6 88.57 (98.7%) - part in RAM
  - IQ1_M  120.7 GB  - 98.7% of base (task avg 92.32 of 93.54) - does not fit
  - IQ2_XXS  138.2 GB  - 100.0% (93.54) - does not fit
  - IQ2_XS  155.2 GB  - 99.8% (93.37) - does not fit

branch Maya (3 files, smallest to largest):
  - Maya-M  - the larger Maya GGUF quant: experts in 3.4 bits, closer to the original
  - Maya-S  - the Maya GGUF quant: experts in 2-3 bits, the most of it in memory
  - Maya-XS  - the smallest GGUF quant: experts in ~1.6 bits, the whole model in a 128 GB PC's memory

branch orcarouter (2 files, smallest to largest):
  - Abliterated 128G  - orcarouter's model with its refusals removed: experts ~1.6 bits; a gated repo - your Hugging Face token
  - Abliterated 256G  - orcarouter's model with its refusals removed: experts 2.5-4.25 bits by layer; a gated repo - your Hugging Face token

branch LibertAIDAI (1 files, smallest to largest):
  - EXL3  - LibertAIDAI's quant, with the DSpark drafter and the vision tower
```

#### 4x T4 - 4x Tesla T4 (16 GB each), 128 GB RAM
```
== DeepSeek-V4.1-Flash-1017 (ds4-1017) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - UD-Q8_K_XL *  [recommended for this PC]
      the setup's measured default: unsloth's GGUF at Q8, KLD 0.047 against the original - not supported yet (table MXFP8)
  - IQ2_XXS
      the publisher's own score: 100.0% of base (93.54), 138 GB - a 2-card PC holds it whole
  - IQ1_M
      121 GB: the publisher's 98.7% of base at the smallest size the engine runs
  - UD-Q2_K_XL
      335 GB: unsloth's K-build, the most quality per card of its builds here
  - unsloth (9 files): all of its files, smallest to largest
  - ISTA-DASLab (4 files): all of its files, smallest to largest
  - Maya (3 files): all of its files, smallest to largest
  - orcarouter (2 files): all of its files, smallest to largest
  - LibertAIDAI (1 file): all of its files, smallest to largest

branch unsloth (9 files, smallest to largest):
  - UD-IQ1_S  233.0 GB  - does not fit
  - UD-IQ1_M  250.4 GB  - does not fit
  - UD-IQ2_XXS  300.5 GB  - does not fit
  - UD-Q2_K_XL  334.8 GB  - does not fit
  - UD-IQ3_XXS  394.7 GB  - does not fit
  - UD-IQ3_S  423.6 GB  - does not fit
  - UD-Q3_K_XL  [not supported yet]  485.1 GB  - does not fit - not supported yet - table MXFP8
  - UD-Q4_K_XL  [not supported yet]  500.7 GB  - does not fit - not supported yet - table MXFP8
  - UD-Q8_K_XL  [not supported yet]  508.4 GB  - does not fit - not supported yet - table MXFP8

branch ISTA-DASLab (4 files, smallest to largest):
  - IQ2_XXS  72.1 GB  - SWE-bench Verified 77.00 (94.8% of base 81.20); LCB v6 88.57 (98.7%) - part in RAM
  - IQ1_M  120.7 GB  - 98.7% of base (task avg 92.32 of 93.54) - part in RAM
  - IQ2_XXS  138.2 GB  - 100.0% (93.54) - part in RAM
  - IQ2_XS  155.2 GB  - 99.8% (93.37) - part in RAM

branch Maya (3 files, smallest to largest):
  - Maya-M  - the larger Maya GGUF quant: experts in 3.4 bits, closer to the original
  - Maya-S  - the Maya GGUF quant: experts in 2-3 bits, the most of it in memory
  - Maya-XS  - the smallest GGUF quant: experts in ~1.6 bits, the whole model in a 128 GB PC's memory

branch orcarouter (2 files, smallest to largest):
  - Abliterated 128G  - orcarouter's model with its refusals removed: experts ~1.6 bits; a gated repo - your Hugging Face token
  - Abliterated 256G  - orcarouter's model with its refusals removed: experts 2.5-4.25 bits by layer; a gated repo - your Hugging Face token

branch LibertAIDAI (1 files, smallest to largest):
  - EXL3  - LibertAIDAI's quant, with the DSpark drafter and the vision tower
```

### DeepSeek V4 - 1.2 (`ds4-1214`)

#### 16 GB - 1x 16 GB card, 32 GB RAM
```
== DeepSeek-V4.1-Flash-1214 (ds4-1214) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - UD-IQ2_XXS *  [recommended for this PC]
      the setup's measured default for 1214: unsloth's UD-IQ2_XXS, the one quant its own manifest section pins
  - IQ2_XXS
      the publisher's own score: 99.7% of base (93.52), 139 GB - a 2-card PC holds it whole
  - IQ1_M
      121 GB: the publisher's 100.2% of base at the smallest size the engine runs
  - UD-Q2_K_XL
      335 GB: unsloth's K-build, the most quality per card of its builds here
  - unsloth (11 files): all of its files, smallest to largest
  - ISTA-DASLab (3 files): all of its files, smallest to largest
  - Maya (3 files): all of its files, smallest to largest
  - orcarouter (2 files): all of its files, smallest to largest
  - LibertAIDAI (1 file): all of its files, smallest to largest

branch unsloth (11 files, smallest to largest):
  - UD-IQ1_S  233.0 GB  - does not fit
  - UD-IQ1_M  250.4 GB  - does not fit
  - UD-IQ2_XXS  300.5 GB  - does not fit
  - UD-Q2_K_XL  334.8 GB  - does not fit
  - UD-IQ3_XXS  394.7 GB  - does not fit
  - UD-IQ3_S  423.6 GB  - does not fit
  - UD-Q3_K_XL  [not supported yet]  491.2 GB  - does not fit - not supported yet - table Q8_0
  - UD-Q4_K_XL  [not supported yet]  506.9 GB  - does not fit - not supported yet - table Q8_0
  - UD-Q8_K_XL  [not supported yet]  508.4 GB  - does not fit - not supported yet - table MXFP8
  - Q8_0  [not supported yet]  514.5 GB  - does not fit - not supported yet - table Q8_0
  - BF16  [not supported yet]  698.9 GB  - does not fit - not supported yet - table BF16

branch ISTA-DASLab (3 files, smallest to largest):
  - IQ1_S  [not supported yet]  103.8 GB  - 98.9% of base (task avg 92.81 of 93.83) - does not fit - not supported yet - experts down Q1_0
  - IQ1_M  121.0 GB  - 100.2% (94.00) - does not fit
  - IQ2_XXS  138.8 GB  - 99.7% (93.52) - does not fit

branch Maya (3 files, smallest to largest):
  - Maya-M  - the larger Maya GGUF quant: experts in 3.4 bits, closer to the original
  - Maya-S  - the Maya GGUF quant: experts in 2-3 bits, the most of it in memory
  - Maya-XS  - the smallest GGUF quant: experts in ~1.6 bits, the whole model in a 128 GB PC's memory

branch orcarouter (2 files, smallest to largest):
  - Abliterated 128G  - orcarouter's model with its refusals removed: experts ~1.6 bits; a gated repo - your Hugging Face token
  - Abliterated 256G  - orcarouter's model with its refusals removed: experts 2.5-4.25 bits by layer; a gated repo - your Hugging Face token

branch LibertAIDAI (1 files, smallest to largest):
  - EXL3  - LibertAIDAI's quant, with the DSpark drafter and the vision tower
```

#### 24 GB - 1x 24 GB card, 64 GB RAM
```
== DeepSeek-V4.1-Flash-1214 (ds4-1214) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - UD-IQ2_XXS *  [recommended for this PC]
      the setup's measured default for 1214: unsloth's UD-IQ2_XXS, the one quant its own manifest section pins
  - IQ2_XXS
      the publisher's own score: 99.7% of base (93.52), 139 GB - a 2-card PC holds it whole
  - IQ1_M
      121 GB: the publisher's 100.2% of base at the smallest size the engine runs
  - UD-Q2_K_XL
      335 GB: unsloth's K-build, the most quality per card of its builds here
  - unsloth (11 files): all of its files, smallest to largest
  - ISTA-DASLab (3 files): all of its files, smallest to largest
  - Maya (3 files): all of its files, smallest to largest
  - orcarouter (2 files): all of its files, smallest to largest
  - LibertAIDAI (1 file): all of its files, smallest to largest

branch unsloth (11 files, smallest to largest):
  - UD-IQ1_S  233.0 GB  - does not fit
  - UD-IQ1_M  250.4 GB  - does not fit
  - UD-IQ2_XXS  300.5 GB  - does not fit
  - UD-Q2_K_XL  334.8 GB  - does not fit
  - UD-IQ3_XXS  394.7 GB  - does not fit
  - UD-IQ3_S  423.6 GB  - does not fit
  - UD-Q3_K_XL  [not supported yet]  491.2 GB  - does not fit - not supported yet - table Q8_0
  - UD-Q4_K_XL  [not supported yet]  506.9 GB  - does not fit - not supported yet - table Q8_0
  - UD-Q8_K_XL  [not supported yet]  508.4 GB  - does not fit - not supported yet - table MXFP8
  - Q8_0  [not supported yet]  514.5 GB  - does not fit - not supported yet - table Q8_0
  - BF16  [not supported yet]  698.9 GB  - does not fit - not supported yet - table BF16

branch ISTA-DASLab (3 files, smallest to largest):
  - IQ1_S  [not supported yet]  103.8 GB  - 98.9% of base (task avg 92.81 of 93.83) - does not fit - not supported yet - experts down Q1_0
  - IQ1_M  121.0 GB  - 100.2% (94.00) - does not fit
  - IQ2_XXS  138.8 GB  - 99.7% (93.52) - does not fit

branch Maya (3 files, smallest to largest):
  - Maya-M  - the larger Maya GGUF quant: experts in 3.4 bits, closer to the original
  - Maya-S  - the Maya GGUF quant: experts in 2-3 bits, the most of it in memory
  - Maya-XS  - the smallest GGUF quant: experts in ~1.6 bits, the whole model in a 128 GB PC's memory

branch orcarouter (2 files, smallest to largest):
  - Abliterated 128G  - orcarouter's model with its refusals removed: experts ~1.6 bits; a gated repo - your Hugging Face token
  - Abliterated 256G  - orcarouter's model with its refusals removed: experts 2.5-4.25 bits by layer; a gated repo - your Hugging Face token

branch LibertAIDAI (1 files, smallest to largest):
  - EXL3  - LibertAIDAI's quant, with the DSpark drafter and the vision tower
```

#### 2x 24 GB - 2x Tesla P40 (24 GB each), 64 GB RAM
```
== DeepSeek-V4.1-Flash-1214 (ds4-1214) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - UD-IQ2_XXS *  [recommended for this PC]
      the setup's measured default for 1214: unsloth's UD-IQ2_XXS, the one quant its own manifest section pins
  - IQ2_XXS
      the publisher's own score: 99.7% of base (93.52), 139 GB - a 2-card PC holds it whole
  - IQ1_M
      121 GB: the publisher's 100.2% of base at the smallest size the engine runs
  - UD-Q2_K_XL
      335 GB: unsloth's K-build, the most quality per card of its builds here
  - unsloth (11 files): all of its files, smallest to largest
  - ISTA-DASLab (3 files): all of its files, smallest to largest
  - Maya (3 files): all of its files, smallest to largest
  - orcarouter (2 files): all of its files, smallest to largest
  - LibertAIDAI (1 file): all of its files, smallest to largest

branch unsloth (11 files, smallest to largest):
  - UD-IQ1_S  233.0 GB  - does not fit
  - UD-IQ1_M  250.4 GB  - does not fit
  - UD-IQ2_XXS  300.5 GB  - does not fit
  - UD-Q2_K_XL  334.8 GB  - does not fit
  - UD-IQ3_XXS  394.7 GB  - does not fit
  - UD-IQ3_S  423.6 GB  - does not fit
  - UD-Q3_K_XL  [not supported yet]  491.2 GB  - does not fit - not supported yet - table Q8_0
  - UD-Q4_K_XL  [not supported yet]  506.9 GB  - does not fit - not supported yet - table Q8_0
  - UD-Q8_K_XL  [not supported yet]  508.4 GB  - does not fit - not supported yet - table MXFP8
  - Q8_0  [not supported yet]  514.5 GB  - does not fit - not supported yet - table Q8_0
  - BF16  [not supported yet]  698.9 GB  - does not fit - not supported yet - table BF16

branch ISTA-DASLab (3 files, smallest to largest):
  - IQ1_S  [not supported yet]  103.8 GB  - 98.9% of base (task avg 92.81 of 93.83) - part in RAM - not supported yet - experts down Q1_0
  - IQ1_M  121.0 GB  - 100.2% (94.00) - does not fit
  - IQ2_XXS  138.8 GB  - 99.7% (93.52) - does not fit

branch Maya (3 files, smallest to largest):
  - Maya-M  - the larger Maya GGUF quant: experts in 3.4 bits, closer to the original
  - Maya-S  - the Maya GGUF quant: experts in 2-3 bits, the most of it in memory
  - Maya-XS  - the smallest GGUF quant: experts in ~1.6 bits, the whole model in a 128 GB PC's memory

branch orcarouter (2 files, smallest to largest):
  - Abliterated 128G  - orcarouter's model with its refusals removed: experts ~1.6 bits; a gated repo - your Hugging Face token
  - Abliterated 256G  - orcarouter's model with its refusals removed: experts 2.5-4.25 bits by layer; a gated repo - your Hugging Face token

branch LibertAIDAI (1 files, smallest to largest):
  - EXL3  - LibertAIDAI's quant, with the DSpark drafter and the vision tower
```

#### 4x T4 - 4x Tesla T4 (16 GB each), 128 GB RAM
```
== DeepSeek-V4.1-Flash-1214 (ds4-1214) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - UD-IQ2_XXS *  [recommended for this PC]
      the setup's measured default for 1214: unsloth's UD-IQ2_XXS, the one quant its own manifest section pins
  - IQ2_XXS
      the publisher's own score: 99.7% of base (93.52), 139 GB - a 2-card PC holds it whole
  - IQ1_M
      121 GB: the publisher's 100.2% of base at the smallest size the engine runs
  - UD-Q2_K_XL
      335 GB: unsloth's K-build, the most quality per card of its builds here
  - unsloth (11 files): all of its files, smallest to largest
  - ISTA-DASLab (3 files): all of its files, smallest to largest
  - Maya (3 files): all of its files, smallest to largest
  - orcarouter (2 files): all of its files, smallest to largest
  - LibertAIDAI (1 file): all of its files, smallest to largest

branch unsloth (11 files, smallest to largest):
  - UD-IQ1_S  233.0 GB  - does not fit
  - UD-IQ1_M  250.4 GB  - does not fit
  - UD-IQ2_XXS  300.5 GB  - does not fit
  - UD-Q2_K_XL  334.8 GB  - does not fit
  - UD-IQ3_XXS  394.7 GB  - does not fit
  - UD-IQ3_S  423.6 GB  - does not fit
  - UD-Q3_K_XL  [not supported yet]  491.2 GB  - does not fit - not supported yet - table Q8_0
  - UD-Q4_K_XL  [not supported yet]  506.9 GB  - does not fit - not supported yet - table Q8_0
  - UD-Q8_K_XL  [not supported yet]  508.4 GB  - does not fit - not supported yet - table MXFP8
  - Q8_0  [not supported yet]  514.5 GB  - does not fit - not supported yet - table Q8_0
  - BF16  [not supported yet]  698.9 GB  - does not fit - not supported yet - table BF16

branch ISTA-DASLab (3 files, smallest to largest):
  - IQ1_S  [not supported yet]  103.8 GB  - 98.9% of base (task avg 92.81 of 93.83) - part in RAM - not supported yet - experts down Q1_0
  - IQ1_M  121.0 GB  - 100.2% (94.00) - part in RAM
  - IQ2_XXS  138.8 GB  - 99.7% (93.52) - part in RAM

branch Maya (3 files, smallest to largest):
  - Maya-M  - the larger Maya GGUF quant: experts in 3.4 bits, closer to the original
  - Maya-S  - the Maya GGUF quant: experts in 2-3 bits, the most of it in memory
  - Maya-XS  - the smallest GGUF quant: experts in ~1.6 bits, the whole model in a 128 GB PC's memory

branch orcarouter (2 files, smallest to largest):
  - Abliterated 128G  - orcarouter's model with its refusals removed: experts ~1.6 bits; a gated repo - your Hugging Face token
  - Abliterated 256G  - orcarouter's model with its refusals removed: experts 2.5-4.25 bits by layer; a gated repo - your Hugging Face token

branch LibertAIDAI (1 files, smallest to largest):
  - EXL3  - LibertAIDAI's quant, with the DSpark drafter and the vision tower
```

### MiniMax M3 (`mm3`)

#### 16 GB - 1x 16 GB card, 32 GB RAM
```
== MiniMax-M3.1-Flash (mm3) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - EXL3 (Mia-AiLab) *  [recommended for this PC]
      the setup's measured default: Mia-AiLab's quant with the vision tower and DSpark drafting
  - UD-IQ2_XXS
      135 GB: runs on any NVIDIA or AMD GPU, the smallest runnable file in the catalog
  - UD-Q2_K_XL
      144 GB: unsloth's K-build, a step closer to the original
  - UD-IQ3_XXS
      160 GB: the catalog's best quality that runs everywhere
  - unsloth (8 files): all of its files, smallest to largest
  - Mia-AiLab (1 file): all of its files, smallest to largest
  - Maya (2 files): all of its files, smallest to largest

branch unsloth (8 files, smallest to largest):
  - UD-IQ1_M  129.4 GB  - does not fit
  - UD-IQ2_XXS  134.9 GB  - does not fit
  - UD-Q2_K_XL  143.9 GB  - does not fit
  - UD-IQ3_XXS  160.1 GB  - does not fit
  - UD-IQ3_S  [not supported yet]  175.4 GB  - does not fit - not supported yet - experts down NVFP4
  - UD-Q3_K_XL  [not supported yet]  193.9 GB  - does not fit - not supported yet - experts down NVFP4
  - UD-Q4_K_XL  [not supported yet]  249.4 GB  - does not fit - not supported yet - experts down NVFP4
  - UD-Q8_K_XL  [not supported yet]  259.1 GB  - does not fit - not supported yet - experts down NVFP4

branch Mia-AiLab (1 files, smallest to largest):
  - EXL3 (Mia-AiLab)  - the quant the setup measures with: pictures and DSpark drafting

branch Maya (2 files, smallest to largest):
  - GGUF S  - the Maya GGUF quant: experts in ~2.1 bits (offered once published)
  - GGUF XS  - the Maya GGUF quant: experts in ~1.6 bits, the whole model in a 128 GB PC's memory (offered once published)
```

#### 24 GB - 1x 24 GB card, 64 GB RAM
```
== MiniMax-M3.1-Flash (mm3) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - EXL3 (Mia-AiLab) *  [recommended for this PC]
      the setup's measured default: Mia-AiLab's quant with the vision tower and DSpark drafting
  - UD-IQ2_XXS
      135 GB: runs on any NVIDIA or AMD GPU, the smallest runnable file in the catalog
  - UD-Q2_K_XL
      144 GB: unsloth's K-build, a step closer to the original
  - UD-IQ3_XXS
      160 GB: the catalog's best quality that runs everywhere
  - unsloth (8 files): all of its files, smallest to largest
  - Mia-AiLab (1 file): all of its files, smallest to largest
  - Maya (2 files): all of its files, smallest to largest

branch unsloth (8 files, smallest to largest):
  - UD-IQ1_M  129.4 GB  - does not fit
  - UD-IQ2_XXS  134.9 GB  - does not fit
  - UD-Q2_K_XL  143.9 GB  - does not fit
  - UD-IQ3_XXS  160.1 GB  - does not fit
  - UD-IQ3_S  [not supported yet]  175.4 GB  - does not fit - not supported yet - experts down NVFP4
  - UD-Q3_K_XL  [not supported yet]  193.9 GB  - does not fit - not supported yet - experts down NVFP4
  - UD-Q4_K_XL  [not supported yet]  249.4 GB  - does not fit - not supported yet - experts down NVFP4
  - UD-Q8_K_XL  [not supported yet]  259.1 GB  - does not fit - not supported yet - experts down NVFP4

branch Mia-AiLab (1 files, smallest to largest):
  - EXL3 (Mia-AiLab)  - the quant the setup measures with: pictures and DSpark drafting

branch Maya (2 files, smallest to largest):
  - GGUF S  - the Maya GGUF quant: experts in ~2.1 bits (offered once published)
  - GGUF XS  - the Maya GGUF quant: experts in ~1.6 bits, the whole model in a 128 GB PC's memory (offered once published)
```

#### 2x 24 GB - 2x Tesla P40 (24 GB each), 64 GB RAM
```
== MiniMax-M3.1-Flash (mm3) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - EXL3 (Mia-AiLab) *  [recommended for this PC]
      the setup's measured default: Mia-AiLab's quant with the vision tower and DSpark drafting
  - UD-IQ2_XXS
      135 GB: runs on any NVIDIA or AMD GPU, the smallest runnable file in the catalog
  - UD-Q2_K_XL
      144 GB: unsloth's K-build, a step closer to the original
  - UD-IQ3_XXS
      160 GB: the catalog's best quality that runs everywhere
  - unsloth (8 files): all of its files, smallest to largest
  - Mia-AiLab (1 file): all of its files, smallest to largest
  - Maya (2 files): all of its files, smallest to largest

branch unsloth (8 files, smallest to largest):
  - UD-IQ1_M  129.4 GB  - does not fit
  - UD-IQ2_XXS  134.9 GB  - does not fit
  - UD-Q2_K_XL  143.9 GB  - does not fit
  - UD-IQ3_XXS  160.1 GB  - does not fit
  - UD-IQ3_S  [not supported yet]  175.4 GB  - does not fit - not supported yet - experts down NVFP4
  - UD-Q3_K_XL  [not supported yet]  193.9 GB  - does not fit - not supported yet - experts down NVFP4
  - UD-Q4_K_XL  [not supported yet]  249.4 GB  - does not fit - not supported yet - experts down NVFP4
  - UD-Q8_K_XL  [not supported yet]  259.1 GB  - does not fit - not supported yet - experts down NVFP4

branch Mia-AiLab (1 files, smallest to largest):
  - EXL3 (Mia-AiLab)  - the quant the setup measures with: pictures and DSpark drafting

branch Maya (2 files, smallest to largest):
  - GGUF S  - the Maya GGUF quant: experts in ~2.1 bits (offered once published)
  - GGUF XS  - the Maya GGUF quant: experts in ~1.6 bits, the whole model in a 128 GB PC's memory (offered once published)
```

#### 4x T4 - 4x Tesla T4 (16 GB each), 128 GB RAM
```
== MiniMax-M3.1-Flash (mm3) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - EXL3 (Mia-AiLab) *  [recommended for this PC]
      the setup's measured default: Mia-AiLab's quant with the vision tower and DSpark drafting
  - UD-IQ2_XXS
      135 GB: runs on any NVIDIA or AMD GPU, the smallest runnable file in the catalog
  - UD-Q2_K_XL
      144 GB: unsloth's K-build, a step closer to the original
  - UD-IQ3_XXS
      160 GB: the catalog's best quality that runs everywhere
  - unsloth (8 files): all of its files, smallest to largest
  - Mia-AiLab (1 file): all of its files, smallest to largest
  - Maya (2 files): all of its files, smallest to largest

branch unsloth (8 files, smallest to largest):
  - UD-IQ1_M  129.4 GB  - part in RAM
  - UD-IQ2_XXS  134.9 GB  - part in RAM
  - UD-Q2_K_XL  143.9 GB  - part in RAM
  - UD-IQ3_XXS  160.1 GB  - part in RAM
  - UD-IQ3_S  [not supported yet]  175.4 GB  - part in RAM - not supported yet - experts down NVFP4
  - UD-Q3_K_XL  [not supported yet]  193.9 GB  - part in RAM - not supported yet - experts down NVFP4
  - UD-Q4_K_XL  [not supported yet]  249.4 GB  - does not fit - not supported yet - experts down NVFP4
  - UD-Q8_K_XL  [not supported yet]  259.1 GB  - does not fit - not supported yet - experts down NVFP4

branch Mia-AiLab (1 files, smallest to largest):
  - EXL3 (Mia-AiLab)  - the quant the setup measures with: pictures and DSpark drafting

branch Maya (2 files, smallest to largest):
  - GGUF S  - the Maya GGUF quant: experts in ~2.1 bits (offered once published)
  - GGUF XS  - the Maya GGUF quant: experts in ~1.6 bits, the whole model in a 128 GB PC's memory (offered once published)
```

### Qwen3.8-Flash-Next (`qfn`)

#### 16 GB - 1x 16 GB card, 32 GB RAM
```
== Qwen3.8-Flash-Next (qfn) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - UD-Q4_K_XL *  [recommended for this PC]
      the setup's measured default on every PC; 111 GB
  - IQ3_S
      the publisher's own score: task avg 93.26 against the base's 93.12, 84 GB - the most quality per GB in the catalog
  - UD-Q4_K_XL
      111 GB: unsloth's K-build at the catalog's pinned revision, the closest runnable file to the original here
  - UD-IQ3_XXS
      84 GB, runs on NVIDIA, AMD and the Mac alike
  - unsloth (13 files): all of its files, smallest to largest
  - ISTA-DASLab (5 files): all of its files, smallest to largest
  - Maya (1 file): all of its files, smallest to largest
  - Blackfrost-AI (1 file): all of its files, smallest to largest

branch unsloth (13 files, smallest to largest):
  - UD-IQ1_S  66.4 GB  - does not fit
  - UD-IQ1_M  68.0 GB  - does not fit
  - UD-Q2_0  70.5 GB  - does not fit
  - UD-IQ2_XS  75.8 GB  - does not fit
  - UD-Q2_K_XL  79.6 GB  - does not fit
  - UD-IQ3_XXS  83.6 GB  - does not fit
  - UD-Q3_K_XL  89.5 GB  - does not fit
  - UD-IQ4_XS  93.7 GB  - does not fit
  - UD-Q4_K_XL  111.3 GB  - does not fit
  - UD-Q5_K_XL  [not supported yet]  158.3 GB  - does not fit - not supported yet - experts gate/up Q6_K
  - UD-Q6_K_XL  [not supported yet]  169.2 GB  - does not fit - not supported yet - experts gate/up Q6_K
  - Q8_0  188.2 GB  - does not fit
  - BF16  [not supported yet]  354.0 GB  - does not fit - not supported yet - experts down BF16

branch ISTA-DASLab (5 files, smallest to largest):
  - IQ1_M  58.4 GB  - SWE-bench Verified 79.20 (95.7% of base 82.80); LCB v6 87.43 (100.0%) - does not fit
  - Q2_0  66.4 GB  - 101.4% of base (ZS avg 78.00 of 76.94) - does not fit
  - IQ2_XS  68.0 GB  - 100.3% (77.16) - does not fit
  - IQ3_XXS  75.8 GB  - 100.4% (77.23) - does not fit
  - IQ3_S  83.6 GB  - task avg 93.26 against the base's 93.12 - does not fit

branch Maya (1 files, smallest to largest):
  - UD-Q4_K_XL  111.3 GB  - does not fit

branch Blackfrost-AI (1 files, smallest to largest):
  - CYBER-FROST-3.8-PS  112.5 GB  - does not fit
```

#### 24 GB - 1x 24 GB card, 64 GB RAM
```
== Qwen3.8-Flash-Next (qfn) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - UD-Q4_K_XL *  [recommended for this PC]
      the setup's measured default on every PC; 111 GB
  - IQ3_S
      the publisher's own score: task avg 93.26 against the base's 93.12, 84 GB - the most quality per GB in the catalog
  - UD-Q4_K_XL
      111 GB: unsloth's K-build at the catalog's pinned revision, the closest runnable file to the original here
  - UD-IQ3_XXS
      84 GB, runs on NVIDIA, AMD and the Mac alike
  - unsloth (13 files): all of its files, smallest to largest
  - ISTA-DASLab (5 files): all of its files, smallest to largest
  - Maya (1 file): all of its files, smallest to largest
  - Blackfrost-AI (1 file): all of its files, smallest to largest

branch unsloth (13 files, smallest to largest):
  - UD-IQ1_S  66.4 GB  - part in RAM
  - UD-IQ1_M  68.0 GB  - part in RAM
  - UD-Q2_0  70.5 GB  - part in RAM
  - UD-IQ2_XS  75.8 GB  - part in RAM
  - UD-Q2_K_XL  79.6 GB  - part in RAM
  - UD-IQ3_XXS  83.6 GB  - part in RAM
  - UD-Q3_K_XL  89.5 GB  - part in RAM
  - UD-IQ4_XS  93.7 GB  - part in RAM
  - UD-Q4_K_XL  111.3 GB  - does not fit
  - UD-Q5_K_XL  [not supported yet]  158.3 GB  - does not fit - not supported yet - experts gate/up Q6_K
  - UD-Q6_K_XL  [not supported yet]  169.2 GB  - does not fit - not supported yet - experts gate/up Q6_K
  - Q8_0  188.2 GB  - does not fit
  - BF16  [not supported yet]  354.0 GB  - does not fit - not supported yet - experts down BF16

branch ISTA-DASLab (5 files, smallest to largest):
  - IQ1_M  58.4 GB  - SWE-bench Verified 79.20 (95.7% of base 82.80); LCB v6 87.43 (100.0%) - part in RAM
  - Q2_0  66.4 GB  - 101.4% of base (ZS avg 78.00 of 76.94) - part in RAM
  - IQ2_XS  68.0 GB  - 100.3% (77.16) - part in RAM
  - IQ3_XXS  75.8 GB  - 100.4% (77.23) - part in RAM
  - IQ3_S  83.6 GB  - task avg 93.26 against the base's 93.12 - part in RAM

branch Maya (1 files, smallest to largest):
  - UD-Q4_K_XL  111.3 GB  - does not fit

branch Blackfrost-AI (1 files, smallest to largest):
  - CYBER-FROST-3.8-PS  112.5 GB  - does not fit
```

#### 2x 24 GB - 2x Tesla P40 (24 GB each), 64 GB RAM
```
== Qwen3.8-Flash-Next (qfn) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - UD-Q4_K_XL *  [recommended for this PC]
      the setup's measured default on every PC; 111 GB
  - IQ3_S
      the publisher's own score: task avg 93.26 against the base's 93.12, 84 GB - the most quality per GB in the catalog
  - UD-Q4_K_XL
      111 GB: unsloth's K-build at the catalog's pinned revision, the closest runnable file to the original here
  - UD-IQ3_XXS
      84 GB, runs on NVIDIA, AMD and the Mac alike
  - unsloth (13 files): all of its files, smallest to largest
  - ISTA-DASLab (5 files): all of its files, smallest to largest
  - Maya (1 file): all of its files, smallest to largest
  - Blackfrost-AI (1 file): all of its files, smallest to largest

branch unsloth (13 files, smallest to largest):
  - UD-IQ1_S  66.4 GB  - part in RAM
  - UD-IQ1_M  68.0 GB  - part in RAM
  - UD-Q2_0  70.5 GB  - part in RAM
  - UD-IQ2_XS  75.8 GB  - part in RAM
  - UD-Q2_K_XL  79.6 GB  - part in RAM
  - UD-IQ3_XXS  83.6 GB  - part in RAM
  - UD-Q3_K_XL  89.5 GB  - part in RAM
  - UD-IQ4_XS  93.7 GB  - part in RAM
  - UD-Q4_K_XL  111.3 GB  - part in RAM
  - UD-Q5_K_XL  [not supported yet]  158.3 GB  - does not fit - not supported yet - experts gate/up Q6_K
  - UD-Q6_K_XL  [not supported yet]  169.2 GB  - does not fit - not supported yet - experts gate/up Q6_K
  - Q8_0  188.2 GB  - does not fit
  - BF16  [not supported yet]  354.0 GB  - does not fit - not supported yet - experts down BF16

branch ISTA-DASLab (5 files, smallest to largest):
  - IQ1_M  58.4 GB  - SWE-bench Verified 79.20 (95.7% of base 82.80); LCB v6 87.43 (100.0%) - part in RAM
  - Q2_0  66.4 GB  - 101.4% of base (ZS avg 78.00 of 76.94) - part in RAM
  - IQ2_XS  68.0 GB  - 100.3% (77.16) - part in RAM
  - IQ3_XXS  75.8 GB  - 100.4% (77.23) - part in RAM
  - IQ3_S  83.6 GB  - task avg 93.26 against the base's 93.12 - part in RAM

branch Maya (1 files, smallest to largest):
  - UD-Q4_K_XL  111.3 GB  - part in RAM

branch Blackfrost-AI (1 files, smallest to largest):
  - CYBER-FROST-3.8-PS  112.5 GB  - part in RAM
```

#### 4x T4 - 4x Tesla T4 (16 GB each), 128 GB RAM
```
== Qwen3.8-Flash-Next (qfn) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - UD-Q4_K_XL *  [recommended for this PC]
      the setup's measured default on every PC; 111 GB
  - IQ3_S
      the publisher's own score: task avg 93.26 against the base's 93.12, 84 GB - the most quality per GB in the catalog
  - UD-Q4_K_XL
      111 GB: unsloth's K-build at the catalog's pinned revision, the closest runnable file to the original here
  - UD-IQ3_XXS
      84 GB, runs on NVIDIA, AMD and the Mac alike
  - unsloth (13 files): all of its files, smallest to largest
  - ISTA-DASLab (5 files): all of its files, smallest to largest
  - Maya (1 file): all of its files, smallest to largest
  - Blackfrost-AI (1 file): all of its files, smallest to largest

branch unsloth (13 files, smallest to largest):
  - UD-IQ1_S  66.4 GB  - all on the cards
  - UD-IQ1_M  68.0 GB  - all on the cards
  - UD-Q2_0  70.5 GB  - part in RAM
  - UD-IQ2_XS  75.8 GB  - part in RAM
  - UD-Q2_K_XL  79.6 GB  - part in RAM
  - UD-IQ3_XXS  83.6 GB  - part in RAM
  - UD-Q3_K_XL  89.5 GB  - part in RAM
  - UD-IQ4_XS  93.7 GB  - part in RAM
  - UD-Q4_K_XL  111.3 GB  - part in RAM
  - UD-Q5_K_XL  [not supported yet]  158.3 GB  - part in RAM - not supported yet - experts gate/up Q6_K
  - UD-Q6_K_XL  [not supported yet]  169.2 GB  - part in RAM - not supported yet - experts gate/up Q6_K
  - Q8_0  188.2 GB  - part in RAM
  - BF16  [not supported yet]  354.0 GB  - does not fit - not supported yet - experts down BF16

branch ISTA-DASLab (5 files, smallest to largest):
  - IQ1_M  58.4 GB  - SWE-bench Verified 79.20 (95.7% of base 82.80); LCB v6 87.43 (100.0%) - all on the cards
  - Q2_0  66.4 GB  - 101.4% of base (ZS avg 78.00 of 76.94) - all on the cards
  - IQ2_XS  68.0 GB  - 100.3% (77.16) - all on the cards
  - IQ3_XXS  75.8 GB  - 100.4% (77.23) - part in RAM
  - IQ3_S  83.6 GB  - task avg 93.26 against the base's 93.12 - part in RAM

branch Maya (1 files, smallest to largest):
  - UD-Q4_K_XL  111.3 GB  - part in RAM

branch Blackfrost-AI (1 files, smallest to largest):
  - CYBER-FROST-3.8-PS  112.5 GB  - part in RAM
```

### Qwen4 (`qwen4`)

#### 16 GB - 1x 16 GB card, 32 GB RAM
```
== Qwen4-35B-A3B (qwen4) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - UD-IQ3_XXS *  [recommended for this PC]
      the setup's measured default: 29 GB, the whole model in a 32 GB PC
  - IQ3_XXS
      the publisher's own score: 100.2% of base, 15.5 GB - the best score per GB in the catalog
  - UD-Q4_K_XL
      36 GB: unsloth's K-build, closer to the original
  - Q8_0
      60 GB: the closest runnable file to the original here
  - unsloth (23 files): all of its files, smallest to largest
  - ISTA-DASLab (8 files): all of its files, smallest to largest
  - ggml-org (1 file): all of its files, smallest to largest

branch unsloth (23 files, smallest to largest):
  - UD-IQ1_S  21.3 GB  - part in RAM
  - UD-IQ1_M  22.4 GB  - part in RAM
  - UD-IQ2_XXS  23.4 GB  - part in RAM
  - UD-IQ2_XS  24.5 GB  - part in RAM
  - UD-IQ2_S  25.5 GB  - part in RAM
  - UD-IQ2_M  26.6 GB  - part in RAM
  - UD-Q2_K_XL  27.7 GB  - part in RAM
  - UD-IQ3_XXS  28.7 GB  - part in RAM
  - UD-IQ3_S  29.8 GB  - part in RAM
  - UD-Q3_K_XL  30.9 GB  - part in RAM
  - UD-IQ4_XS  32.0 GB  - part in RAM
  - UD-IQ4_NL  33.1 GB  - part in RAM
  - UD-Q4_K_S  34.2 GB  - part in RAM
  - UD-Q4_K_M  35.2 GB  - part in RAM
  - UD-Q4_K_XL  36.2 GB  - part in RAM
  - UD-Q5_K_S  41.3 GB  - part in RAM
  - UD-Q5_K_M  42.4 GB  - part in RAM
  - UD-Q5_K_XL  43.2 GB  - part in RAM
  - UD-Q6_K  51.0 GB  - part in RAM
  - UD-Q6_K_XL  52.2 GB  - does not fit
  - Q8_0  60.0 GB  - does not fit
  - UD-Q8_K_XL  [not supported yet]  62.3 GB  - does not fit - not supported yet - experts down BF16
  - BF16  [not supported yet]  112.8 GB  - does not fit - not supported yet - experts down BF16

branch ISTA-DASLab (8 files, smallest to largest):
  - IQ2_S  13.4 GB  - 95.3% of base (task avg 72.31 of 75.91, 5 benchmarks) - all on the cards
  - Q2_K_XL  [not supported yet]  14.5 GB  - 96.0% (72.88) - all on the cards - not supported yet - experts down IQ1_S
  - Q3_K_XXS  [not supported yet]  14.5 GB  - 96.9% (76.97 of 79.44, 4 benchmarks) - all on the cards - not supported yet - experts down Q2_K
  - IQ3_XXS  15.5 GB  - 100.2% (76.08) - all on the cards
  - IQ3_S  16.6 GB  - 98.4% (74.67) - all on the cards
  - Q3_K  [not supported yet]  16.6 GB  - 99.8% (79.26) - all on the cards - not supported yet - experts down Q2_K
  - Q3_K_XL  [not supported yet]  18.8 GB  - 99.6% (79.16) - part in RAM - not supported yet - experts down Q3_K
  - Q4_K_S  [not supported yet]  20.9 GB  - 100.6% (79.91) - part in RAM - not supported yet - experts gate/up Q2_K

branch ggml-org (1 files, smallest to largest):
  - Q8_0 (ggml-org)  49.0 GB  - part in RAM
```

#### 24 GB - 1x 24 GB card, 64 GB RAM
```
== Qwen4-35B-A3B (qwen4) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - UD-IQ3_XXS *  [recommended for this PC]
      the setup's measured default: 29 GB, the whole model in a 32 GB PC
  - IQ3_XXS
      the publisher's own score: 100.2% of base, 15.5 GB - the best score per GB in the catalog
  - UD-Q4_K_XL
      36 GB: unsloth's K-build, closer to the original
  - Q8_0
      60 GB: the closest runnable file to the original here
  - unsloth (23 files): all of its files, smallest to largest
  - ISTA-DASLab (8 files): all of its files, smallest to largest
  - ggml-org (1 file): all of its files, smallest to largest

branch unsloth (23 files, smallest to largest):
  - UD-IQ1_S  21.3 GB  - all on the cards
  - UD-IQ1_M  22.4 GB  - all on the cards
  - UD-IQ2_XXS  23.4 GB  - all on the cards
  - UD-IQ2_XS  24.5 GB  - all on the cards
  - UD-IQ2_S  25.5 GB  - all on the cards
  - UD-IQ2_M  26.6 GB  - part in RAM
  - UD-Q2_K_XL  27.7 GB  - part in RAM
  - UD-IQ3_XXS  28.7 GB  - part in RAM
  - UD-IQ3_S  29.8 GB  - part in RAM
  - UD-Q3_K_XL  30.9 GB  - part in RAM
  - UD-IQ4_XS  32.0 GB  - part in RAM
  - UD-IQ4_NL  33.1 GB  - part in RAM
  - UD-Q4_K_S  34.2 GB  - part in RAM
  - UD-Q4_K_M  35.2 GB  - part in RAM
  - UD-Q4_K_XL  36.2 GB  - part in RAM
  - UD-Q5_K_S  41.3 GB  - part in RAM
  - UD-Q5_K_M  42.4 GB  - part in RAM
  - UD-Q5_K_XL  43.2 GB  - part in RAM
  - UD-Q6_K  51.0 GB  - part in RAM
  - UD-Q6_K_XL  52.2 GB  - part in RAM
  - Q8_0  60.0 GB  - part in RAM
  - UD-Q8_K_XL  [not supported yet]  62.3 GB  - part in RAM - not supported yet - experts down BF16
  - BF16  [not supported yet]  112.8 GB  - does not fit - not supported yet - experts down BF16

branch ISTA-DASLab (8 files, smallest to largest):
  - IQ2_S  13.4 GB  - 95.3% of base (task avg 72.31 of 75.91, 5 benchmarks) - all on the cards
  - Q2_K_XL  [not supported yet]  14.5 GB  - 96.0% (72.88) - all on the cards - not supported yet - experts down IQ1_S
  - Q3_K_XXS  [not supported yet]  14.5 GB  - 96.9% (76.97 of 79.44, 4 benchmarks) - all on the cards - not supported yet - experts down Q2_K
  - IQ3_XXS  15.5 GB  - 100.2% (76.08) - all on the cards
  - IQ3_S  16.6 GB  - 98.4% (74.67) - all on the cards
  - Q3_K  [not supported yet]  16.6 GB  - 99.8% (79.26) - all on the cards - not supported yet - experts down Q2_K
  - Q3_K_XL  [not supported yet]  18.8 GB  - 99.6% (79.16) - all on the cards - not supported yet - experts down Q3_K
  - Q4_K_S  [not supported yet]  20.9 GB  - 100.6% (79.91) - all on the cards - not supported yet - experts gate/up Q2_K

branch ggml-org (1 files, smallest to largest):
  - Q8_0 (ggml-org)  49.0 GB  - part in RAM
```

#### 2x 24 GB - 2x Tesla P40 (24 GB each), 64 GB RAM
```
== Qwen4-35B-A3B (qwen4) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - UD-IQ3_XXS *  [recommended for this PC]
      the setup's measured default: 29 GB, the whole model in a 32 GB PC
  - IQ3_XXS
      the publisher's own score: 100.2% of base, 15.5 GB - the best score per GB in the catalog
  - UD-Q4_K_XL
      36 GB: unsloth's K-build, closer to the original
  - Q8_0
      60 GB: the closest runnable file to the original here
  - unsloth (23 files): all of its files, smallest to largest
  - ISTA-DASLab (8 files): all of its files, smallest to largest
  - ggml-org (1 file): all of its files, smallest to largest

branch unsloth (23 files, smallest to largest):
  - UD-IQ1_S  21.3 GB  - all on the cards
  - UD-IQ1_M  22.4 GB  - all on the cards
  - UD-IQ2_XXS  23.4 GB  - all on the cards
  - UD-IQ2_XS  24.5 GB  - all on the cards
  - UD-IQ2_S  25.5 GB  - all on the cards
  - UD-IQ2_M  26.6 GB  - all on the cards
  - UD-Q2_K_XL  27.7 GB  - all on the cards
  - UD-IQ3_XXS  28.7 GB  - all on the cards
  - UD-IQ3_S  29.8 GB  - all on the cards
  - UD-Q3_K_XL  30.9 GB  - all on the cards
  - UD-IQ4_XS  32.0 GB  - all on the cards
  - UD-IQ4_NL  33.1 GB  - all on the cards
  - UD-Q4_K_S  34.2 GB  - all on the cards
  - UD-Q4_K_M  35.2 GB  - all on the cards
  - UD-Q4_K_XL  36.2 GB  - all on the cards
  - UD-Q5_K_S  41.3 GB  - all on the cards
  - UD-Q5_K_M  42.4 GB  - all on the cards
  - UD-Q5_K_XL  43.2 GB  - all on the cards
  - UD-Q6_K  51.0 GB  - all on the cards
  - UD-Q6_K_XL  52.2 GB  - part in RAM
  - Q8_0  60.0 GB  - part in RAM
  - UD-Q8_K_XL  [not supported yet]  62.3 GB  - part in RAM - not supported yet - experts down BF16
  - BF16  [not supported yet]  112.8 GB  - part in RAM - not supported yet - experts down BF16

branch ISTA-DASLab (8 files, smallest to largest):
  - IQ2_S  13.4 GB  - 95.3% of base (task avg 72.31 of 75.91, 5 benchmarks) - all on the cards
  - Q2_K_XL  [not supported yet]  14.5 GB  - 96.0% (72.88) - all on the cards - not supported yet - experts down IQ1_S
  - Q3_K_XXS  [not supported yet]  14.5 GB  - 96.9% (76.97 of 79.44, 4 benchmarks) - all on the cards - not supported yet - experts down Q2_K
  - IQ3_XXS  15.5 GB  - 100.2% (76.08) - all on the cards
  - IQ3_S  16.6 GB  - 98.4% (74.67) - all on the cards
  - Q3_K  [not supported yet]  16.6 GB  - 99.8% (79.26) - all on the cards - not supported yet - experts down Q2_K
  - Q3_K_XL  [not supported yet]  18.8 GB  - 99.6% (79.16) - all on the cards - not supported yet - experts down Q3_K
  - Q4_K_S  [not supported yet]  20.9 GB  - 100.6% (79.91) - all on the cards - not supported yet - experts gate/up Q2_K

branch ggml-org (1 files, smallest to largest):
  - Q8_0 (ggml-org)  49.0 GB  - all on the cards
```

#### 4x T4 - 4x Tesla T4 (16 GB each), 128 GB RAM
```
== Qwen4-35B-A3B (qwen4) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - UD-IQ3_XXS *  [recommended for this PC]
      the setup's measured default: 29 GB, the whole model in a 32 GB PC
  - IQ3_XXS
      the publisher's own score: 100.2% of base, 15.5 GB - the best score per GB in the catalog
  - UD-Q4_K_XL
      36 GB: unsloth's K-build, closer to the original
  - Q8_0
      60 GB: the closest runnable file to the original here
  - unsloth (23 files): all of its files, smallest to largest
  - ISTA-DASLab (8 files): all of its files, smallest to largest
  - ggml-org (1 file): all of its files, smallest to largest

branch unsloth (23 files, smallest to largest):
  - UD-IQ1_S  21.3 GB  - all on the cards
  - UD-IQ1_M  22.4 GB  - all on the cards
  - UD-IQ2_XXS  23.4 GB  - all on the cards
  - UD-IQ2_XS  24.5 GB  - all on the cards
  - UD-IQ2_S  25.5 GB  - all on the cards
  - UD-IQ2_M  26.6 GB  - all on the cards
  - UD-Q2_K_XL  27.7 GB  - all on the cards
  - UD-IQ3_XXS  28.7 GB  - all on the cards
  - UD-IQ3_S  29.8 GB  - all on the cards
  - UD-Q3_K_XL  30.9 GB  - all on the cards
  - UD-IQ4_XS  32.0 GB  - all on the cards
  - UD-IQ4_NL  33.1 GB  - all on the cards
  - UD-Q4_K_S  34.2 GB  - all on the cards
  - UD-Q4_K_M  35.2 GB  - all on the cards
  - UD-Q4_K_XL  36.2 GB  - all on the cards
  - UD-Q5_K_S  41.3 GB  - all on the cards
  - UD-Q5_K_M  42.4 GB  - all on the cards
  - UD-Q5_K_XL  43.2 GB  - all on the cards
  - UD-Q6_K  51.0 GB  - all on the cards
  - UD-Q6_K_XL  52.2 GB  - all on the cards
  - Q8_0  60.0 GB  - all on the cards
  - UD-Q8_K_XL  [not supported yet]  62.3 GB  - all on the cards - not supported yet - experts down BF16
  - BF16  [not supported yet]  112.8 GB  - part in RAM - not supported yet - experts down BF16

branch ISTA-DASLab (8 files, smallest to largest):
  - IQ2_S  13.4 GB  - 95.3% of base (task avg 72.31 of 75.91, 5 benchmarks) - all on the cards
  - Q2_K_XL  [not supported yet]  14.5 GB  - 96.0% (72.88) - all on the cards - not supported yet - experts down IQ1_S
  - Q3_K_XXS  [not supported yet]  14.5 GB  - 96.9% (76.97 of 79.44, 4 benchmarks) - all on the cards - not supported yet - experts down Q2_K
  - IQ3_XXS  15.5 GB  - 100.2% (76.08) - all on the cards
  - IQ3_S  16.6 GB  - 98.4% (74.67) - all on the cards
  - Q3_K  [not supported yet]  16.6 GB  - 99.8% (79.26) - all on the cards - not supported yet - experts down Q2_K
  - Q3_K_XL  [not supported yet]  18.8 GB  - 99.6% (79.16) - all on the cards - not supported yet - experts down Q3_K
  - Q4_K_S  [not supported yet]  20.9 GB  - 100.6% (79.91) - all on the cards - not supported yet - experts gate/up Q2_K

branch ggml-org (1 files, smallest to largest):
  - Q8_0 (ggml-org)  49.0 GB  - all on the cards
```

### Inkling 2 (`ik2`)

#### 16 GB - 1x 16 GB card, 32 GB RAM
```
== Inkling-2-Mini (ik2) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - UD-Q4_K_XL *  [recommended for this PC]
      the setup's measured default: 18 GB, measured on the 4x T4 layout
  - IQ3_S
      the publisher's own score: 99.2% of base, 11 GB
  - UD-IQ3_XXS
      12 GB: unsloth's measured KLD 0.0269, 94.7% same top token
  - UD-Q4_K_XL
      18 GB: unsloth's measured KLD 0.0107, 98.0% same top token
  - unsloth (10 files): all of its files, smallest to largest
  - ISTA-DASLab (4 files): all of its files, smallest to largest
  - Maya (1 file): all of its files, smallest to largest
  - Strata (3 files): all of its files, smallest to largest

branch unsloth (10 files, smallest to largest):
  - UD-IQ1_S  7.8 GB  - mean KLD 0.0911 vs UD-Q8_K_XL, 89.4% same top token - all on the cards
  - UD-IQ1_M  8.0 GB  - 0.0867, 90.2% - all on the cards
  - UD-IQ2_XXS  8.5 GB  - 0.0726, 90.6% - all on the cards
  - UD-Q2_K_XL  9.1 GB  - 0.0595, 91.6% - all on the cards
  - UD-IQ3_XXS  11.7 GB  - 0.0269, 94.7% - all on the cards
  - UD-Q3_K_XL  13.6 GB  - 0.0174, 96.3% - all on the cards
  - UD-IQ4_XS  15.7 GB  - 0.0109, 97.7% - all on the cards
  - UD-Q4_K_M  16.6 GB  - 0.0108, 97.9% - all on the cards
  - UD-Q4_K_XL  17.6 GB  - 0.0107, 98.0% - part in RAM
  - UD-Q8_K_XL  22.9 GB  - the reference - part in RAM

branch ISTA-DASLab (4 files, smallest to largest):
  - IQ2_S  9.0 GB  - 94.3% of base (task avg 83.52 of 88.61) - all on the cards
  - Q2_K_XL  9.8 GB  - 98.0% (86.83) - all on the cards
  - IQ3_XXS  10.6 GB  - 97.7% (86.59) - all on the cards
  - IQ3_S  11.4 GB  - 99.2% (87.86) - all on the cards

branch Maya (1 files, smallest to largest):
  - UD-Q4_K_XL  17.6 GB  - part in RAM

branch Strata (3 files, smallest to largest):
  - Strata SQ 1.0  - Strata's pack, the setup's own pin
  - Strata SQ 1.5  - Strata's pack, the setup's own pin
  - Strata SQ 2.0  - Strata's pack, the setup's own pin
```

#### 24 GB - 1x 24 GB card, 64 GB RAM
```
== Inkling-2-Mini (ik2) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - UD-Q4_K_XL *  [recommended for this PC]
      the setup's measured default: 18 GB, measured on the 4x T4 layout
  - IQ3_S
      the publisher's own score: 99.2% of base, 11 GB
  - UD-IQ3_XXS
      12 GB: unsloth's measured KLD 0.0269, 94.7% same top token
  - UD-Q4_K_XL
      18 GB: unsloth's measured KLD 0.0107, 98.0% same top token
  - unsloth (10 files): all of its files, smallest to largest
  - ISTA-DASLab (4 files): all of its files, smallest to largest
  - Maya (1 file): all of its files, smallest to largest
  - Strata (3 files): all of its files, smallest to largest

branch unsloth (10 files, smallest to largest):
  - UD-IQ1_S  7.8 GB  - mean KLD 0.0911 vs UD-Q8_K_XL, 89.4% same top token - all on the cards
  - UD-IQ1_M  8.0 GB  - 0.0867, 90.2% - all on the cards
  - UD-IQ2_XXS  8.5 GB  - 0.0726, 90.6% - all on the cards
  - UD-Q2_K_XL  9.1 GB  - 0.0595, 91.6% - all on the cards
  - UD-IQ3_XXS  11.7 GB  - 0.0269, 94.7% - all on the cards
  - UD-Q3_K_XL  13.6 GB  - 0.0174, 96.3% - all on the cards
  - UD-IQ4_XS  15.7 GB  - 0.0109, 97.7% - all on the cards
  - UD-Q4_K_M  16.6 GB  - 0.0108, 97.9% - all on the cards
  - UD-Q4_K_XL  17.6 GB  - 0.0107, 98.0% - all on the cards
  - UD-Q8_K_XL  22.9 GB  - the reference - all on the cards

branch ISTA-DASLab (4 files, smallest to largest):
  - IQ2_S  9.0 GB  - 94.3% of base (task avg 83.52 of 88.61) - all on the cards
  - Q2_K_XL  9.8 GB  - 98.0% (86.83) - all on the cards
  - IQ3_XXS  10.6 GB  - 97.7% (86.59) - all on the cards
  - IQ3_S  11.4 GB  - 99.2% (87.86) - all on the cards

branch Maya (1 files, smallest to largest):
  - UD-Q4_K_XL  17.6 GB  - all on the cards

branch Strata (3 files, smallest to largest):
  - Strata SQ 1.0  - Strata's pack, the setup's own pin
  - Strata SQ 1.5  - Strata's pack, the setup's own pin
  - Strata SQ 2.0  - Strata's pack, the setup's own pin
```

#### 2x 24 GB - 2x Tesla P40 (24 GB each), 64 GB RAM
```
== Inkling-2-Mini (ik2) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - UD-Q4_K_XL *  [recommended for this PC]
      the setup's measured default: 18 GB, measured on the 4x T4 layout
  - IQ3_S
      the publisher's own score: 99.2% of base, 11 GB
  - UD-IQ3_XXS
      12 GB: unsloth's measured KLD 0.0269, 94.7% same top token
  - UD-Q4_K_XL
      18 GB: unsloth's measured KLD 0.0107, 98.0% same top token
  - unsloth (10 files): all of its files, smallest to largest
  - ISTA-DASLab (4 files): all of its files, smallest to largest
  - Maya (1 file): all of its files, smallest to largest
  - Strata (3 files): all of its files, smallest to largest

branch unsloth (10 files, smallest to largest):
  - UD-IQ1_S  7.8 GB  - mean KLD 0.0911 vs UD-Q8_K_XL, 89.4% same top token - all on the cards
  - UD-IQ1_M  8.0 GB  - 0.0867, 90.2% - all on the cards
  - UD-IQ2_XXS  8.5 GB  - 0.0726, 90.6% - all on the cards
  - UD-Q2_K_XL  9.1 GB  - 0.0595, 91.6% - all on the cards
  - UD-IQ3_XXS  11.7 GB  - 0.0269, 94.7% - all on the cards
  - UD-Q3_K_XL  13.6 GB  - 0.0174, 96.3% - all on the cards
  - UD-IQ4_XS  15.7 GB  - 0.0109, 97.7% - all on the cards
  - UD-Q4_K_M  16.6 GB  - 0.0108, 97.9% - all on the cards
  - UD-Q4_K_XL  17.6 GB  - 0.0107, 98.0% - all on the cards
  - UD-Q8_K_XL  22.9 GB  - the reference - all on the cards

branch ISTA-DASLab (4 files, smallest to largest):
  - IQ2_S  9.0 GB  - 94.3% of base (task avg 83.52 of 88.61) - all on the cards
  - Q2_K_XL  9.8 GB  - 98.0% (86.83) - all on the cards
  - IQ3_XXS  10.6 GB  - 97.7% (86.59) - all on the cards
  - IQ3_S  11.4 GB  - 99.2% (87.86) - all on the cards

branch Maya (1 files, smallest to largest):
  - UD-Q4_K_XL  17.6 GB  - all on the cards

branch Strata (3 files, smallest to largest):
  - Strata SQ 1.0  - Strata's pack, the setup's own pin
  - Strata SQ 1.5  - Strata's pack, the setup's own pin
  - Strata SQ 2.0  - Strata's pack, the setup's own pin
```

#### 4x T4 - 4x Tesla T4 (16 GB each), 128 GB RAM
```
== Inkling-2-Mini (ik2) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - UD-Q4_K_XL *  [recommended for this PC]
      the setup's measured default: 18 GB, measured on the 4x T4 layout
  - IQ3_S
      the publisher's own score: 99.2% of base, 11 GB
  - UD-IQ3_XXS
      12 GB: unsloth's measured KLD 0.0269, 94.7% same top token
  - UD-Q4_K_XL
      18 GB: unsloth's measured KLD 0.0107, 98.0% same top token
  - unsloth (10 files): all of its files, smallest to largest
  - ISTA-DASLab (4 files): all of its files, smallest to largest
  - Maya (1 file): all of its files, smallest to largest
  - Strata (3 files): all of its files, smallest to largest

branch unsloth (10 files, smallest to largest):
  - UD-IQ1_S  7.8 GB  - mean KLD 0.0911 vs UD-Q8_K_XL, 89.4% same top token - all on the cards
  - UD-IQ1_M  8.0 GB  - 0.0867, 90.2% - all on the cards
  - UD-IQ2_XXS  8.5 GB  - 0.0726, 90.6% - all on the cards
  - UD-Q2_K_XL  9.1 GB  - 0.0595, 91.6% - all on the cards
  - UD-IQ3_XXS  11.7 GB  - 0.0269, 94.7% - all on the cards
  - UD-Q3_K_XL  13.6 GB  - 0.0174, 96.3% - all on the cards
  - UD-IQ4_XS  15.7 GB  - 0.0109, 97.7% - all on the cards
  - UD-Q4_K_M  16.6 GB  - 0.0108, 97.9% - all on the cards
  - UD-Q4_K_XL  17.6 GB  - 0.0107, 98.0% - all on the cards
  - UD-Q8_K_XL  22.9 GB  - the reference - all on the cards

branch ISTA-DASLab (4 files, smallest to largest):
  - IQ2_S  9.0 GB  - 94.3% of base (task avg 83.52 of 88.61) - all on the cards
  - Q2_K_XL  9.8 GB  - 98.0% (86.83) - all on the cards
  - IQ3_XXS  10.6 GB  - 97.7% (86.59) - all on the cards
  - IQ3_S  11.4 GB  - 99.2% (87.86) - all on the cards

branch Maya (1 files, smallest to largest):
  - UD-Q4_K_XL  17.6 GB  - all on the cards

branch Strata (3 files, smallest to largest):
  - Strata SQ 1.0  - Strata's pack, the setup's own pin
  - Strata SQ 1.5  - Strata's pack, the setup's own pin
  - Strata SQ 2.0  - Strata's pack, the setup's own pin
```

### Muse Glimmer 1.5 30B (`glimmer`)

#### 16 GB - 1x 16 GB card, 32 GB RAM
```
== Muse-Glimmer-1.5-30B (glimmer) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - INT4 Q4_K (Meta) *  [recommended for this PC]
      the setup's default: Meta's trained INT4 recipe, 12 GB with the DFlash-2 drafter
  - Q8_0 (ggml-org)
      30 GB: ggml-org's Q8_0, the closest runnable file to the original here
  - UD-IQ4_XS
      16 GB: unsloth's build, a step below Q4_K in size
  - UD-Q5_K_XL
      22 GB: unsloth's K-build, closer to the original
  - unsloth (16 files): all of its files, smallest to largest
  - ISTA-DASLab (4 files): all of its files, smallest to largest
  - Meta (1 file): all of its files, smallest to largest
  - ggml-org (2 files): all of its files, smallest to largest

branch unsloth (16 files, smallest to largest):
  - UD-IQ2_XXS  10.7 GB  - all on the cards
  - UD-IQ2_XS  11.5 GB  - all on the cards
  - UD-IQ2_M  12.2 GB  - all on the cards
  - UD-Q2_K_XL  12.4 GB  - all on the cards
  - UD-IQ3_XXS  13.1 GB  - all on the cards
  - UD-IQ3_M  13.3 GB  - all on the cards
  - UD-Q3_K_XL  14.1 GB  - all on the cards
  - UD-IQ4_XS  15.7 GB  - all on the cards
  - UD-Q4_K_XL  15.7 GB  - all on the cards
  - NVFP4  [not supported yet]  16.4 GB  - all on the cards - not supported yet - attention NVFP4
  - UD-Q5_K_M  19.2 GB  - part in RAM
  - UD-Q5_K_L  19.8 GB  - part in RAM
  - UD-Q5_K_XL  21.8 GB  - part in RAM
  - UD-Q6_K_XL  26.2 GB  - part in RAM
  - Q8_0  29.6 GB  - part in RAM
  - BF16  55.7 GB  - does not fit

branch ISTA-DASLab (4 files, smallest to largest):
  - IQ2_XS  [not supported yet]  11.0 GB  - 95.9% of base (task avg 90.09 of 93.93) - all on the cards - not supported yet - attention IQ1_M
  - IQ2_S  [not supported yet]  11.8 GB  - 98.1% (92.15) - all on the cards - not supported yet - attention IQ1_M
  - IQ3_XXS  [not supported yet]  12.6 GB  - 99.7% (93.66) - all on the cards - not supported yet - attention IQ1_M
  - IQ3_S  [not supported yet]  13.4 GB  - 98.8% (92.80) - all on the cards - not supported yet - attention IQ1_M

branch Meta (1 files, smallest to largest):
  - INT4 Q4_K (Meta)  15.7 GB  - all on the cards

branch ggml-org (2 files, smallest to largest):
  - Q4_K_M (ggml-org)  19.2 GB  - part in RAM
  - Q8_0 (ggml-org)  29.6 GB  - part in RAM
```

#### 24 GB - 1x 24 GB card, 64 GB RAM
```
== Muse-Glimmer-1.5-30B (glimmer) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - INT4 Q4_K (Meta) *  [recommended for this PC]
      the setup's default: Meta's trained INT4 recipe, 12 GB with the DFlash-2 drafter
  - Q8_0 (ggml-org)
      30 GB: ggml-org's Q8_0, the closest runnable file to the original here
  - UD-IQ4_XS
      16 GB: unsloth's build, a step below Q4_K in size
  - UD-Q5_K_XL
      22 GB: unsloth's K-build, closer to the original
  - unsloth (16 files): all of its files, smallest to largest
  - ISTA-DASLab (4 files): all of its files, smallest to largest
  - Meta (1 file): all of its files, smallest to largest
  - ggml-org (2 files): all of its files, smallest to largest

branch unsloth (16 files, smallest to largest):
  - UD-IQ2_XXS  10.7 GB  - all on the cards
  - UD-IQ2_XS  11.5 GB  - all on the cards
  - UD-IQ2_M  12.2 GB  - all on the cards
  - UD-Q2_K_XL  12.4 GB  - all on the cards
  - UD-IQ3_XXS  13.1 GB  - all on the cards
  - UD-IQ3_M  13.3 GB  - all on the cards
  - UD-Q3_K_XL  14.1 GB  - all on the cards
  - UD-IQ4_XS  15.7 GB  - all on the cards
  - UD-Q4_K_XL  15.7 GB  - all on the cards
  - NVFP4  [not supported yet]  16.4 GB  - all on the cards - not supported yet - attention NVFP4
  - UD-Q5_K_M  19.2 GB  - all on the cards
  - UD-Q5_K_L  19.8 GB  - all on the cards
  - UD-Q5_K_XL  21.8 GB  - all on the cards
  - UD-Q6_K_XL  26.2 GB  - part in RAM
  - Q8_0  29.6 GB  - part in RAM
  - BF16  55.7 GB  - part in RAM

branch ISTA-DASLab (4 files, smallest to largest):
  - IQ2_XS  [not supported yet]  11.0 GB  - 95.9% of base (task avg 90.09 of 93.93) - all on the cards - not supported yet - attention IQ1_M
  - IQ2_S  [not supported yet]  11.8 GB  - 98.1% (92.15) - all on the cards - not supported yet - attention IQ1_M
  - IQ3_XXS  [not supported yet]  12.6 GB  - 99.7% (93.66) - all on the cards - not supported yet - attention IQ1_M
  - IQ3_S  [not supported yet]  13.4 GB  - 98.8% (92.80) - all on the cards - not supported yet - attention IQ1_M

branch Meta (1 files, smallest to largest):
  - INT4 Q4_K (Meta)  15.7 GB  - all on the cards

branch ggml-org (2 files, smallest to largest):
  - Q4_K_M (ggml-org)  19.2 GB  - all on the cards
  - Q8_0 (ggml-org)  29.6 GB  - part in RAM
```

#### 2x 24 GB - 2x Tesla P40 (24 GB each), 64 GB RAM
```
== Muse-Glimmer-1.5-30B (glimmer) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - INT4 Q4_K (Meta) *  [recommended for this PC]
      the setup's default: Meta's trained INT4 recipe, 12 GB with the DFlash-2 drafter
  - Q8_0 (ggml-org)
      30 GB: ggml-org's Q8_0, the closest runnable file to the original here
  - UD-IQ4_XS
      16 GB: unsloth's build, a step below Q4_K in size
  - UD-Q5_K_XL
      22 GB: unsloth's K-build, closer to the original
  - unsloth (16 files): all of its files, smallest to largest
  - ISTA-DASLab (4 files): all of its files, smallest to largest
  - Meta (1 file): all of its files, smallest to largest
  - ggml-org (2 files): all of its files, smallest to largest

branch unsloth (16 files, smallest to largest):
  - UD-IQ2_XXS  10.7 GB  - all on the cards
  - UD-IQ2_XS  11.5 GB  - all on the cards
  - UD-IQ2_M  12.2 GB  - all on the cards
  - UD-Q2_K_XL  12.4 GB  - all on the cards
  - UD-IQ3_XXS  13.1 GB  - all on the cards
  - UD-IQ3_M  13.3 GB  - all on the cards
  - UD-Q3_K_XL  14.1 GB  - all on the cards
  - UD-IQ4_XS  15.7 GB  - all on the cards
  - UD-Q4_K_XL  15.7 GB  - all on the cards
  - NVFP4  [not supported yet]  16.4 GB  - all on the cards - not supported yet - attention NVFP4
  - UD-Q5_K_M  19.2 GB  - all on the cards
  - UD-Q5_K_L  19.8 GB  - all on the cards
  - UD-Q5_K_XL  21.8 GB  - all on the cards
  - UD-Q6_K_XL  26.2 GB  - all on the cards
  - Q8_0  29.6 GB  - all on the cards
  - BF16  55.7 GB  - part in RAM

branch ISTA-DASLab (4 files, smallest to largest):
  - IQ2_XS  [not supported yet]  11.0 GB  - 95.9% of base (task avg 90.09 of 93.93) - all on the cards - not supported yet - attention IQ1_M
  - IQ2_S  [not supported yet]  11.8 GB  - 98.1% (92.15) - all on the cards - not supported yet - attention IQ1_M
  - IQ3_XXS  [not supported yet]  12.6 GB  - 99.7% (93.66) - all on the cards - not supported yet - attention IQ1_M
  - IQ3_S  [not supported yet]  13.4 GB  - 98.8% (92.80) - all on the cards - not supported yet - attention IQ1_M

branch Meta (1 files, smallest to largest):
  - INT4 Q4_K (Meta)  15.7 GB  - all on the cards

branch ggml-org (2 files, smallest to largest):
  - Q4_K_M (ggml-org)  19.2 GB  - all on the cards
  - Q8_0 (ggml-org)  29.6 GB  - all on the cards
```

#### 4x T4 - 4x Tesla T4 (16 GB each), 128 GB RAM
```
== Muse-Glimmer-1.5-30B (glimmer) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - INT4 Q4_K (Meta) *  [recommended for this PC]
      the setup's default: Meta's trained INT4 recipe, 12 GB with the DFlash-2 drafter
  - Q8_0 (ggml-org)
      30 GB: ggml-org's Q8_0, the closest runnable file to the original here
  - UD-IQ4_XS
      16 GB: unsloth's build, a step below Q4_K in size
  - UD-Q5_K_XL
      22 GB: unsloth's K-build, closer to the original
  - unsloth (16 files): all of its files, smallest to largest
  - ISTA-DASLab (4 files): all of its files, smallest to largest
  - Meta (1 file): all of its files, smallest to largest
  - ggml-org (2 files): all of its files, smallest to largest

branch unsloth (16 files, smallest to largest):
  - UD-IQ2_XXS  10.7 GB  - all on the cards
  - UD-IQ2_XS  11.5 GB  - all on the cards
  - UD-IQ2_M  12.2 GB  - all on the cards
  - UD-Q2_K_XL  12.4 GB  - all on the cards
  - UD-IQ3_XXS  13.1 GB  - all on the cards
  - UD-IQ3_M  13.3 GB  - all on the cards
  - UD-Q3_K_XL  14.1 GB  - all on the cards
  - UD-IQ4_XS  15.7 GB  - all on the cards
  - UD-Q4_K_XL  15.7 GB  - all on the cards
  - NVFP4  [not supported yet]  16.4 GB  - all on the cards - not supported yet - attention NVFP4
  - UD-Q5_K_M  19.2 GB  - all on the cards
  - UD-Q5_K_L  19.8 GB  - all on the cards
  - UD-Q5_K_XL  21.8 GB  - all on the cards
  - UD-Q6_K_XL  26.2 GB  - all on the cards
  - Q8_0  29.6 GB  - all on the cards
  - BF16  55.7 GB  - all on the cards

branch ISTA-DASLab (4 files, smallest to largest):
  - IQ2_XS  [not supported yet]  11.0 GB  - 95.9% of base (task avg 90.09 of 93.93) - all on the cards - not supported yet - attention IQ1_M
  - IQ2_S  [not supported yet]  11.8 GB  - 98.1% (92.15) - all on the cards - not supported yet - attention IQ1_M
  - IQ3_XXS  [not supported yet]  12.6 GB  - 99.7% (93.66) - all on the cards - not supported yet - attention IQ1_M
  - IQ3_S  [not supported yet]  13.4 GB  - 98.8% (92.80) - all on the cards - not supported yet - attention IQ1_M

branch Meta (1 files, smallest to largest):
  - INT4 Q4_K (Meta)  15.7 GB  - all on the cards

branch ggml-org (2 files, smallest to largest):
  - Q4_K_M (ggml-org)  19.2 GB  - all on the cards
  - Q8_0 (ggml-org)  29.6 GB  - all on the cards
```

### NemoChonk (`nemochonk`)

#### 16 GB - 1x 16 GB card, 32 GB RAM
```
== NemoChonk-Nano-95B-A7B-Preview (nemochonk) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - Q2_K + MXFP4 (ggml-org) *  [recommended for this PC]
      the setup's default: Q2_K with the MXFP4 table, 27 GB with the MTP head
  - UD-Q3_K_XL
      50 GB: unsloth's K-build, the closest runnable file to the original here
  - UD-Q2_K_XL
      38 GB: unsloth's K-build, a step below
  - IQ3_S
      the publisher's own score: 99.9% of base, 40 GB
  - unsloth (6 files): all of its files, smallest to largest
  - ISTA-DASLab (5 files): all of its files, smallest to largest
  - ggml-org (2 files): all of its files, smallest to largest

branch unsloth (6 files, smallest to largest):
  - UD-IQ2_XXS  26.8 GB  - part in RAM
  - UD-Q2_K_XL  38.3 GB  - part in RAM
  - UD-IQ3_XXS  41.4 GB  - part in RAM
  - UD-Q3_K_XL  49.9 GB  - part in RAM
  - UD-Q4_K_XL  53.4 GB  - does not fit
  - UD-Q8_K_XL  58.0 GB  - does not fit

branch ISTA-DASLab (5 files, smallest to largest):
  - IQ2_XXS  [not supported yet]  28.1 GB  - 95.8% (82.29) - part in RAM - not supported yet - attention IQ1_M
  - IQ2_XS  [not supported yet]  31.1 GB  - 95.0% (81.62) - part in RAM - not supported yet - attention IQ1_M
  - IQ2_S  [not supported yet]  34.0 GB  - 98.7% (84.77) - part in RAM - not supported yet - attention IQ1_M
  - IQ3_XXS  37.0 GB  - 99.8% (85.69) - part in RAM
  - IQ3_S  40.0 GB  - 99.9% of base (task avg 85.76 of 85.88) - part in RAM

branch ggml-org (2 files, smallest to largest):
  - Q2_K + MXFP4 (ggml-org)  44.2 GB  - part in RAM
  - MXFP4 (ggml-org)  53.4 GB  - does not fit
```

#### 24 GB - 1x 24 GB card, 64 GB RAM
```
== NemoChonk-Nano-95B-A7B-Preview (nemochonk) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - Q2_K + MXFP4 (ggml-org) *  [recommended for this PC]
      the setup's default: Q2_K with the MXFP4 table, 27 GB with the MTP head
  - UD-Q3_K_XL
      50 GB: unsloth's K-build, the closest runnable file to the original here
  - UD-Q2_K_XL
      38 GB: unsloth's K-build, a step below
  - IQ3_S
      the publisher's own score: 99.9% of base, 40 GB
  - unsloth (6 files): all of its files, smallest to largest
  - ISTA-DASLab (5 files): all of its files, smallest to largest
  - ggml-org (2 files): all of its files, smallest to largest

branch unsloth (6 files, smallest to largest):
  - UD-IQ2_XXS  26.8 GB  - part in RAM
  - UD-Q2_K_XL  38.3 GB  - part in RAM
  - UD-IQ3_XXS  41.4 GB  - part in RAM
  - UD-Q3_K_XL  49.9 GB  - part in RAM
  - UD-Q4_K_XL  53.4 GB  - part in RAM
  - UD-Q8_K_XL  58.0 GB  - part in RAM

branch ISTA-DASLab (5 files, smallest to largest):
  - IQ2_XXS  [not supported yet]  28.1 GB  - 95.8% (82.29) - part in RAM - not supported yet - attention IQ1_M
  - IQ2_XS  [not supported yet]  31.1 GB  - 95.0% (81.62) - part in RAM - not supported yet - attention IQ1_M
  - IQ2_S  [not supported yet]  34.0 GB  - 98.7% (84.77) - part in RAM - not supported yet - attention IQ1_M
  - IQ3_XXS  37.0 GB  - 99.8% (85.69) - part in RAM
  - IQ3_S  40.0 GB  - 99.9% of base (task avg 85.76 of 85.88) - part in RAM

branch ggml-org (2 files, smallest to largest):
  - Q2_K + MXFP4 (ggml-org)  44.2 GB  - part in RAM
  - MXFP4 (ggml-org)  53.4 GB  - part in RAM
```

#### 2x 24 GB - 2x Tesla P40 (24 GB each), 64 GB RAM
```
== NemoChonk-Nano-95B-A7B-Preview (nemochonk) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - Q2_K + MXFP4 (ggml-org) *  [recommended for this PC]
      the setup's default: Q2_K with the MXFP4 table, 27 GB with the MTP head
  - UD-Q3_K_XL
      50 GB: unsloth's K-build, the closest runnable file to the original here
  - UD-Q2_K_XL
      38 GB: unsloth's K-build, a step below
  - IQ3_S
      the publisher's own score: 99.9% of base, 40 GB
  - unsloth (6 files): all of its files, smallest to largest
  - ISTA-DASLab (5 files): all of its files, smallest to largest
  - ggml-org (2 files): all of its files, smallest to largest

branch unsloth (6 files, smallest to largest):
  - UD-IQ2_XXS  26.8 GB  - all on the cards
  - UD-Q2_K_XL  38.3 GB  - all on the cards
  - UD-IQ3_XXS  41.4 GB  - all on the cards
  - UD-Q3_K_XL  49.9 GB  - all on the cards
  - UD-Q4_K_XL  53.4 GB  - part in RAM
  - UD-Q8_K_XL  58.0 GB  - part in RAM

branch ISTA-DASLab (5 files, smallest to largest):
  - IQ2_XXS  [not supported yet]  28.1 GB  - 95.8% (82.29) - all on the cards - not supported yet - attention IQ1_M
  - IQ2_XS  [not supported yet]  31.1 GB  - 95.0% (81.62) - all on the cards - not supported yet - attention IQ1_M
  - IQ2_S  [not supported yet]  34.0 GB  - 98.7% (84.77) - all on the cards - not supported yet - attention IQ1_M
  - IQ3_XXS  37.0 GB  - 99.8% (85.69) - all on the cards
  - IQ3_S  40.0 GB  - 99.9% of base (task avg 85.76 of 85.88) - all on the cards

branch ggml-org (2 files, smallest to largest):
  - Q2_K + MXFP4 (ggml-org)  44.2 GB  - all on the cards
  - MXFP4 (ggml-org)  53.4 GB  - part in RAM
```

#### 4x T4 - 4x Tesla T4 (16 GB each), 128 GB RAM
```
== NemoChonk-Nano-95B-A7B-Preview (nemochonk) - the tree ==

front list (the curated picks; * = the recommendation for this PC):
  - Q2_K + MXFP4 (ggml-org) *  [recommended for this PC]
      the setup's default: Q2_K with the MXFP4 table, 27 GB with the MTP head
  - UD-Q3_K_XL
      50 GB: unsloth's K-build, the closest runnable file to the original here
  - UD-Q2_K_XL
      38 GB: unsloth's K-build, a step below
  - IQ3_S
      the publisher's own score: 99.9% of base, 40 GB
  - unsloth (6 files): all of its files, smallest to largest
  - ISTA-DASLab (5 files): all of its files, smallest to largest
  - ggml-org (2 files): all of its files, smallest to largest

branch unsloth (6 files, smallest to largest):
  - UD-IQ2_XXS  26.8 GB  - all on the cards
  - UD-Q2_K_XL  38.3 GB  - all on the cards
  - UD-IQ3_XXS  41.4 GB  - all on the cards
  - UD-Q3_K_XL  49.9 GB  - all on the cards
  - UD-Q4_K_XL  53.4 GB  - all on the cards
  - UD-Q8_K_XL  58.0 GB  - all on the cards

branch ISTA-DASLab (5 files, smallest to largest):
  - IQ2_XXS  [not supported yet]  28.1 GB  - 95.8% (82.29) - all on the cards - not supported yet - attention IQ1_M
  - IQ2_XS  [not supported yet]  31.1 GB  - 95.0% (81.62) - all on the cards - not supported yet - attention IQ1_M
  - IQ2_S  [not supported yet]  34.0 GB  - 98.7% (84.77) - all on the cards - not supported yet - attention IQ1_M
  - IQ3_XXS  37.0 GB  - 99.8% (85.69) - all on the cards
  - IQ3_S  40.0 GB  - 99.9% of base (task avg 85.76 of 85.88) - all on the cards

branch ggml-org (2 files, smallest to largest):
  - Q2_K + MXFP4 (ggml-org)  44.2 GB  - all on the cards
  - MXFP4 (ggml-org)  53.4 GB  - all on the cards
```
