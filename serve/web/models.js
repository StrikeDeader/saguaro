// serve/web/models.js - the Models page: the models set up on this machine (the run configs the setup wrote, GET
// /api/models), the running one marked; switching to another (POST /api/models/switch: Saguaro starts again with it) and
// each one's engine settings, edited in its card (POST /api/models/settings - a dry run first for the command they make);
// and deleting one (POST /api/models/delete: off the list, and with its downloaded files if asked; the running one after a
// switch to another); and the files in the models folders no model uses (POST /api/models/leftovers deletes one).
import {html, useEffect, useRef, useState} from "./preact.js";
import {api, ctxfmt, esc, fmt, isPhone, modelLabel, relTime} from "./lib.js";
import {S, confirmDialog, copyText, emit, toast} from "./state.js";
import {newChat} from "./chats.js";
import {setSide, showView} from "./sidebar.js";
import {ctxHint, ctxStopsIn, ctxYarn, kvBytesToken, loadCtxInfo, loadSwapModels, unloaded} from "./server.js";
import {CtxSlider, Icon, ModelLogo, Seg, Switch, trapTab} from "./ui.js";

// the page's own state (beside S: nothing else reads it but the model menu's count)
export const MS = {data: null, err: null, add: false, details: {}, edit: null, draft: null, tab: 0, preview: null,
                   check: "", saving: false, restart: null, del: null, gone: null, cat: null, catErr: null, loadBusy: null};

export async function loadModels() {
  if (unloaded()) {                    // (P125n: off the card behind llama-swap api/models is an upstream request -
    MS.err = "Unloaded - the supervisor (llama-swap) starts the models; nothing to read until one is on the card.";
    emit();                            //  a supervisor /health names is shown the supervisor's own list anyway
    return null;                       //  (SupervisedModels); this is the gate closed without the name)
  }
  try {
    MS.data = await api("api/models");
    MS.err = null;
    saidDeleted(MS.data.deleted);
  } catch (e) {
    MS.err = e.status === 401 ? "API key needed: paste it under Settings › Connect your tools." : e.message;
  }
  emit();
  return MS.data;
}

// the model that was running, deleted by the server after the switch (said once a start, not on every visit)
function saidDeleted(x) {
  if (!x || !x.time) return;
  try {
    if (sessionStorage.getItem("maya.deleted") === String(x.time)) return;
    sessionStorage.setItem("maya.deleted", String(x.time));
  } catch (e) { /* (no storage: said again on the next visit) */ }
  if (x.error) toast("error", `${x.file} was not deleted`, x.error, 12000);
  else MS.gone = {name: x.model ? modelLabel(x, {compact: true}) : x.deleted, files: x.files, freed: x.freed,
                  folder: null, users: x.drafter_users || []};
}

const MONO = "ui-monospace, 'SF Mono', Menlo, Consolas, monospace";
const titleOf = (m) => modelLabel(m, {compact: true});
const DRAFTS = {mtp: "MTP", dflash2: "DFlash2", dspark: "DSpark", dfly2: "DFly2", auto: "auto", none: "off"};
const size = (b) => (b >= 1e8 ? `${fmt(b / 1e9, b < 1e10 ? 1 : 0)} GB` : null);
const setUpOn = (w) => {
  const d = w ? new Date(String(w).replace(" ", "T")) : null;
  return d && !Number.isNaN(d.getTime()) ? `set up ${d.toLocaleDateString([], {month: "short", day: "numeric"})}` : null;
};
export const backendLabel = (b) => (b === "hip" ? "HIP" : b === "metal" ? "Metal" : "CUDA");
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
// a GPU as the Monitor names it: "RTX 5060 Ti", not "NVIDIA GeForce RTX 5060 Ti"
const shortGpu = (n) => (n || "").replace(/^NVIDIA /, "").replace(/^GeForce /, "").replace(/^AMD /, "").replace(/^Radeon /, "");
// DeepSeek's --tp choices: 1, 2, the calibration's 4, 8 and 16 up to the GPUs picked, all of them as one group, and the
// config's own (serve/models.py takes 1 up to the GPUs picked, 2 on one GPU)
const tpChoices = (n, ...own) => [...new Set([1, 2, ...[4, 8, 16].filter((t) => t <= n), Math.max(1, n), ...own.map(Number)])]
  .filter((t) => t >= 1).sort((a, b) => a - b);

// ------------------------------------------------------------------ Saguaro starting again (a switch, or new settings)
async function watchRestart(r) {
  MS.restart = r;
  S.switching = {label: r.name};               // (P125m: the bar stands on the app while Saguaro starts again; the
  emit();                                      //  reload below is what "returns to normal" once the model is up)
  let down = false;
  for (let i = 0; i < 450; i++) {                      // (15 minutes: a big model's first load can take a while)
    await new Promise((ok) => setTimeout(ok, 2000));
    let h = null;
    try {
      const res = await fetch("health", {cache: "no-store"});
      h = res.ok ? await res.json() : null;
    } catch (e) { h = null; }
    if (!h) { down = true; continue; }
    if (down && h.status === "ok") {                   // back: the page starts over with the model that runs now
      toast("success", r.why === "switch" ? `${r.name} is running` : "Saguaro is back", "Reloading the page…", 3000);
      setTimeout(() => location.reload(), 900);
      return;
    }
  }
  MS.restart = null;
  S.switching = null;                          // (not back: the bar gives its place to "server not reachable")
  emit();
  toast("error", "Saguaro is not back yet", "The terminal it runs in shows why. This page reconnects when it is.", 30000);
}

async function switchTo(m) {
  const run = (MS.data.models || []).find((x) => x.running);
  const restarts = MS.data.restarts;
  const ok = await confirmDialog(`Switch to ${titleOf(m)}?`,
    (restarts
      ? `<p>Saguaro stops <b>${esc(run ? titleOf(run) : "the model running now")}</b> and loads <b>${esc(titleOf(m))}</b> from ` +
        `<code>${esc(m.file)}</code>. That takes a few minutes.</p><ul>` +
        `<li>Your chats stay here. The chat settings start at ${esc(titleOf(m))}'s own standard parameters and thinking ` +
        "level: a model's are not another's.</li>" +
        `<li>Apps using the API get a “try again” until it is back; the API id is under Settings › Model.</li>` +
        (S.anyBusy ? "<li>The answer being written finishes first.</li>" : "") + "</ul>"
      : `<p><b>${esc(titleOf(m))}</b> becomes the model Saguaro starts next. This server was not started by saguaro.sh or ` +
        "START-SAGUARO.bat, so it cannot start again by itself: stop it and start Saguaro again.</p>"),
    restarts ? "Switch model" : "Start it next");
  if (!ok) return;
  try {
    const out = await api("api/models/switch", {method: "POST", body: {file: m.file}});
    if (!out.restarts) {
      toast("success", "Saved as the next model", `${titleOf(m)} starts the next time Saguaro starts (./saguaro.sh or START-SAGUARO.bat).`, 8000);
      loadModels();
      return;
    }
  } catch (e) {
    toast("error", "The model did not change", e.message, 8000);
    return;
  }
  watchRestart({why: "switch", file: m.file, name: titleOf(m)});
}

// Unload: the engine ends and the GPU has its memory back (POST /models/unload); Load starts it again (/models/load, a
// few minutes).  Any request to the API loads it too.
async function loadOrUnload(op) {
  MS.loadBusy = op === "load" ? "load" : null;
  emit();
  try {
    await api(`models/${op}`, {method: "POST", body: {}});
  } catch (e) {
    toast("error", op === "load" ? "The model did not load" : "The model did not unload", e.message, 8000);
  }
  MS.loadBusy = null;
  await loadModels();
}

// ------------------------------------------------------------------ the engine settings (one card's, as a draft)
function openEditor(m) {
  if (MS.edit === m.file) { closeEditor(); return; }
  MS.edit = m.file;
  MS.draft = JSON.parse(JSON.stringify(m.settings));
  MS.tab = 0;
  MS.preview = m.command;
  MS.check = "";
  if (m.running) loadCtxInfo();                     // (the running engine's own measurement: the Context size's line)
  emit();
}
function closeEditor() {
  MS.edit = MS.draft = MS.preview = null;
  MS.check = "";
  emit();
}

// the draft as the server takes it: "" -> the default (null), a number typed -> a number
const NUMS = ["context", "parallel", "reserve_mib", "expert_cache", "prefill", "kv_resident", "ram_gib", "tp",
              "prefill_chunk", "cpu_threads"];
const DECS = ["reserve_gb", "cache_gb", "dspark_conf"];   // (a decimal: 0.7, 1.5)
function toSend(d) {
  const out = {...d};
  for (const k of [...NUMS, ...DECS]) {
    if (!(k in out)) continue;
    const v = out[k];
    out[k] = v === "" || v == null ? null : (DECS.includes(k) ? decimal : whole)(v) ? Number(v) : v;
  }
  out.env = Object.fromEntries((d.envRows || Object.entries(d.env || {})).filter(([k]) => String(k).trim()));
  delete out.envRows;
  return out;
}

let checkTimer = null;
function setDraft(patch) {
  Object.assign(MS.draft, patch);
  emit();
  clearTimeout(checkTimer);
  const file = MS.edit;
  checkTimer = setTimeout(async () => {               // the server checks them and says the command they make
    try {
      const out = await api("api/models/settings", {method: "POST", body: {file, settings: toSend(MS.draft), dry_run: true}});
      if (MS.edit !== file) return;
      MS.preview = out.command;
      MS.check = "";
    } catch (e) {
      if (MS.edit !== file) return;
      MS.check = e.message;
    }
    emit();
  }, 300);
}

async function saveSettings(m) {
  if (MS.saving) return;
  // the running model's, where Saguaro starts again by itself: the reload is said and confirmed first, as a switch is
  if (m.running && MS.data.restarts) {
    const ok = await confirmDialog(`Restart ${titleOf(m)} with these engine settings?`,
      `<p>Saguaro saves them into <code>${esc(m.file)}</code> and loads the model again with them. That takes a few minutes.</p>` +
      "<ul><li>Your chats stay here; the next answer reads the chat again.</li>" +
      "<li>Apps using the API get a “try again” until it is back.</li>" +
      (S.anyBusy ? "<li>The answer being written finishes first.</li>" : "") + "</ul>", "Save and restart");
    if (!ok) return;
  }
  MS.saving = true;
  emit();
  try {
    const out = await api("api/models/settings", {method: "POST", body: {file: m.file, settings: toSend(MS.draft)}});
    closeEditor();
    if (out.restarts) { watchRestart({why: "settings", file: m.file, name: titleOf(m)}); return; }
    toast("success", "Engine settings saved", m.running
      ? `Saved into ${m.file}. They apply from Saguaro's next start (./saguaro.sh or START-SAGUARO.bat starts it again by itself).`
      : `Saved into ${m.file}. ${titleOf(m)} starts with them when you switch to it.`, 8000);
    loadModels();
  } catch (e) {
    MS.check = e.message;
    toast("error", "Not saved", e.message, 8000);
  } finally {
    MS.saving = false;
    emit();
  }
}

const whole = (v) => v === "" || v == null || /^\s*\d+\s*$/.test(String(v));
const decimal = (v) => v === "" || v == null || /^\s*(\d+\.?\d*|\.\d+)\s*$/.test(String(v));

function Row({label, flag, hint, changed, children, below, warn}) {
  return html`<div class="mdl-field">
    <div class="mdl-field__top">
      <span class="mdl-field__text"><span class="mdl-field__name"><span>${label}</span>${flag ? html`<code>${flag}</code>` : null}
        ${changed ? html`<i class="mdl-dot" role="img" aria-label="changed" title="Changed, not saved yet"></i>` : null}</span>
        ${hint ? html`<span class="mdl-field__hint">${hint}</span>` : null}</span>
      ${children ? html`<span class="mdl-field__ctl">${children}</span>` : null}
    </div>
    ${below}
    ${warn ? html`<div class="mdl-warn">${warn}</div>` : null}
  </div>`;
}
const Num = ({label, value, ph, unit, on}) => html`<span class="mdl-num">
  <input class=${`input input--num${whole(value) ? "" : " is-bad"}`} inputmode="numeric" aria-label=${label} value=${value ?? ""}
    placeholder=${ph} onInput=${(e) => on(e.target.value)}/>${unit ? html`<span>${unit}</span>` : null}</span>`;
const Dec = ({label, value, ph, unit, on}) => html`<span class="mdl-num">
  <input class=${`input input--num${decimal(value) ? "" : " is-bad"}`} inputmode="decimal" aria-label=${label} value=${value ?? ""}
    placeholder=${ph} onInput=${(e) => on(e.target.value.replace(",", "."))}/>${unit ? html`<span>${unit}</span>` : null}</span>`;
// a drafter's confidence floor (DeepSeek's and MiniMax's --dspark-conf), shown while it drafts
const draftConf = (d, ch, dflt) => (d.draft === "dspark" ? html`<${Row} label="Draft confidence" flag="--dspark-conf" changed=${ch("dspark_conf")}
  hint=${`A draft is checked only while the drafter's confidence in it is at least this, from 0 to 1. Lower checks more drafts. Empty: the engine's ${dflt}.`}
  warn=${decimal(d.dspark_conf) && !(+d.dspark_conf > 1) ? null : "A number from 0 to 1, or empty."}>
  <${Dec} label="Draft confidence" value=${d.dspark_conf} ph=${String(dflt)} on=${(v) => setDraft({dspark_conf: v})}/><//>` : null);
function Stepper({label, value, min, max, on}) {
  const v = Number(value) || min;
  return html`<span class="mdl-step" role="group" aria-label=${label}>
    <button type="button" aria-label="Fewer" disabled=${v <= min} onClick=${() => on(v - 1)}><${Icon} name="minus" sm/></button>
    <b aria-live="polite">${v}</b>
    <button type="button" aria-label="More" disabled=${v >= max} onClick=${() => on(v + 1)}><${Icon} name="plus" sm/></button></span>`;
}
// a choice of "auto" and a number of one's own (the expert cache, the prompt chunk)
function AutoOr({label, k, d, dflt, unit, subLabel}) {
  const set = d[k] != null && d[k] !== "";
  return {ctl: html`<${Seg} label=${label} value=${set ? "set" : "auto"} options=${[{id: "auto", label: "Auto"}, {id: "set", label: "Set"}]}
      onChange=${(v) => setDraft({[k]: v === "auto" ? null : String(dflt)})}/>`,
    below: set ? html`<div class="mdl-sub"><span>${subLabel}</span><${Num} label=${subLabel} value=${d[k]} ph=${String(dflt)} unit=${unit}
      on=${(v) => setDraft({[k]: v})}/></div>` : null};
}

// the Context size: Settings > Model's slider (ui.js' CtxSlider) over this model's own range (up to the context it was
// trained for: GET /api/models' context_range), with the same line under it (server.js' ctxHint). `cost`: the cache's
// bytes per token as the draft sets it (ctxHint's win / whole / ram / vram); `keys`: the settings that change it - while
// none does, the running model's line is the engine's own measurement, as in Settings
function contextRow(m, d, ch, cost, keys = [], extra = null) {
  const s = m.settings, r = m.context_range || {min: 4096, max: 262144, tested: 262144};
  const n = Number(d.context), now = Number(s.context), stops = ctxStopsIn(r, now, n);
  const yarn = ctxYarn(n, r);   // (QFN's elastic YaRN: past the trained context the slider says what extends it)
  const warn = [n !== now && n > r.tested ? `Beyond ${ctxfmt(r.tested)} is untested on this engine.` : null, extra].filter(Boolean).join(" ");
  return html`<${Row} label="Context size" flag="--max-context" changed=${ch("context")} warn=${warn || null}
    below=${html`<${CtxSlider} id=${`mdl-ctx-${m.file}`} label="" value=${n} now=${now} stops=${stops}
      hint=${ctxHint(n, {live: m.running && !ch(...keys), now, ...cost}) + (yarn ? ` · ${yarn}.` : "")}
      onChange=${(v) => setDraft({context: v})}/>`}/>`;
}

// the running engine's K/V bytes of one position (its INFO's kv_bytes_token); 0 when this is not the running model
// or the draft changes a setting that sizes the cache (its KV format): the slider then shows no size, never a guessed one
function engineKvBytes(m, ch, ...keys) {
  return m.running && !ch(...keys) ? kvBytesToken() : 0;
}

export function fieldsOf(m, d) {
  const s = m.settings, ch = (...ks) => ks.some((k) => !same(d[k], s[k])), glm = m.family === "glm";
  const per = Math.max(1, Number(d.parallel) || 1);   // (several answers at once: a cache each)
  const kvb = engineKvBytes(m, ch);                   // (GLM's format comes from the run config, not this draft)
  const context = contextRow(m, d, ch, !glm || !kvb ? {} : d.kv_streaming
    ? {win: Number(d.kv_resident) || 32768, whole: true, ram: kvb * per} : {vram: kvb * per},
    ["kv_streaming", "kv_resident", "parallel"]);
  const images = html`<${Row} label="Images" flag=${glm ? "vision" : "--vision"} changed=${ch("images")}
    hint=${m.choices.images ? "Reads images in chats. Off leaves its memory to the experts."
      : glm && m.backend === "hip" ? "The setup does not build GLM's image encoder for AMD GPUs (HIP) yet: this model reads text only."
      : glm ? "This model was set up without its image encoder: the setup adds it." : "This pack has no vision tower."}>
    <${Switch} label="Images" on=${d.images} disabled=${!m.choices.images && !d.images} onChange=${(v) => setDraft({images: v})}/><//>`;
  const gpus = html`<${Row} label="GPUs" flag="gpu" changed=${ch("gpus")} hint=${m.family === "ik2" ? "One or two GPUs: on two, the first holds the dense weights, the cache and the experts it has room for, the second the next experts (--gpus 2); one card that cannot hold every expert keeps the rest in RAM." : "The engine splits the model across the GPUs picked. At least one."}
    below=${html`<div class="mdl-gpus">${(MS.data.gpus || []).map((g) => {
      const on = d.gpus.includes(g.index);
      return html`<button type="button" role="checkbox" aria-checked=${String(on)} class="mdl-gpu"
        onClick=${() => { if (on && d.gpus.length === 1) return; if (!on && m.family === "ik2" && d.gpus.length >= 2) return; setDraft({gpus: on ? d.gpus.filter((x) => x !== g.index) : [...d.gpus, g.index].sort((a, b) => a - b)}); }}>
        <span class="mdl-gpu__box">${on ? html`<${Icon} name="check" sm/>` : null}</span>
        <span><b>GPU ${g.index}</b><span>${[shortGpu(g.name), g.vram_gb ? `${fmt(g.vram_gb)} GB` : null].filter(Boolean).join(" · ") || "on this PC"}</span></span></button>`;
    })}</div>`}/>`;
  const reserve = html`<${Row} label="VRAM kept free" flag=${glm ? "--vram-reserve-mib" : "--reserve-mib"} changed=${ch("reserve_mib")}
    hint=${glm ? "For the driver, the desktop and other programs. Empty: 700 MiB." : "Per GPU, for the driver, the desktop and other programs. Empty: the engine's own."}
    warn=${whole(d.reserve_mib) ? null : "A whole number of MiB, or empty for the default."}>
    <${Num} label="VRAM kept free" value=${d.reserve_mib} ph=${glm ? "700" : "default"} unit="MiB / GPU" on=${(v) => setDraft({reserve_mib: v})}/><//>`;
  if (m.host) return hostFields(m, d, ch, gpus);
  if (m.family === "ik2") return ik2Fields(m, d, ch, gpus);
  if (m.family === "hy4") return hy4Fields(m, d, s, ch, images, gpus);
  if (m.family === "minimax") return mm3Fields(m, d, s, ch, images, gpus);
  if (m.family === "qfn") return qfnFields(m, d, s, ch, gpus);   // (QFN's own field set: serve/models.py's QFN_KEYS)
  if (glm) {
    const ec = AutoOr({label: "Expert cache", k: "expert_cache", d, dflt: 1200, unit: "experts", subLabel: "Experts in the first GPU's pool"});
    const pf = AutoOr({label: "Prompt chunk", k: "prefill", d, dflt: 8192, unit: "tokens", subLabel: "Tokens a prompt is read in at a time"});
    const dflash = m.choices.draft.includes("dflash2");
    return [
      {label: "Model", rows: [context,
        html`<${Row} label="Answers at once" flag="--parallel" changed=${ch("parallel")}
          hint="Up to 8. Each extra conversation keeps its own context in VRAM, which the expert cache gives up.">
          <${Stepper} label="Answers at once" value=${d.parallel} min=${1} max=${8} on=${(v) => setDraft({parallel: v})}/><//>`,
        html`<${Row} label="Drafting" flag="--dflash" changed=${ch("draft")}
          hint=${dflash ? "MTP is built into the model. DFlash2 is a separate drafter, often faster for one answer at a time."
            : "MTP is built into the model. DFlash2 needs its drafter: the setup's --draft dflash2 downloads it (0.7 GB)."}
          warn=${d.draft === "dflash2" && d.parallel > 1 ? `DFlash2 drafts for one answer at a time: with ${d.parallel} at once the engine drafts with MTP.` : null}>
          <${Seg} label="Drafting" value=${d.draft} options=${[{id: "mtp", label: "MTP"}, ...(dflash ? [{id: "dflash2", label: "DFlash2"}] : [])]}
            onChange=${(v) => setDraft({draft: v})}/><//>`,
        images]},
      {label: "GPUs and memory", rows: [gpus, reserve,
        html`<${Row} label="Expert cache" flag="--expert-cache" changed=${ch("expert_cache")}
          hint="Auto takes the VRAM left free, less the reserve. A number caps the first GPU's pool at that many experts."
          below=${ec.below} warn=${whole(d.expert_cache) ? null : "A whole number, or Auto."}>${ec.ctl}<//>`]},
      {label: "Prompts and cache", rows: [
        html`<${Row} label="Prompt chunk" flag="--prefill" changed=${ch("prefill")}
          hint="Auto takes the largest chunk the expert pool can lend, up to 8,192 tokens."
          below=${pf.below} warn=${whole(d.prefill) ? null : "A whole number, or Auto."}>${pf.ctl}<//>`,
        html`<${Row} label="KV streaming" flag="--kv-streaming" changed=${ch("kv_streaming", "kv_resident")}
          hint="The attention cache lives in RAM, 12 KB a token, with a window of it in VRAM. Off: all of it in VRAM."
          below=${d.kv_streaming ? html`<div class="mdl-sub"><span>Positions each layer keeps in VRAM (--kv-resident)</span>
            <${Num} label="Positions each layer keeps in VRAM" value=${d.kv_resident} ph="32768" unit="tokens" on=${(v) => setDraft({kv_resident: v})}/></div>` : null}
          warn=${whole(d.kv_resident) ? null : "A whole number, or empty for 32,768."}>
          <${Switch} label="KV streaming" on=${d.kv_streaming} onChange=${(v) => setDraft({kv_streaming: v})}/><//>`]},
    ];
  }
  const dspark = m.choices.draft.includes("dspark");
  return [
    {label: "Model", rows: [context,
      html`<${Row} label="Answers at once" flag="--parallel" changed=${ch("parallel")}
        hint="Up to 8. Each extra conversation keeps its own context's caches in VRAM, which the experts give up. An answer written alone still drafts; several at once are decoded together."
        warn=${d.parallel > 1 && d.context * d.parallel > 1048576 ? `${d.parallel} conversations of ${ctxfmt(d.context)} each: a smaller context leaves the experts more VRAM.` : null}>
        <${Stepper} label="Answers at once" value=${d.parallel} min=${1} max=${8} on=${(v) => setDraft({parallel: v})}/><//>`,
      html`<${Row} label="Drafting" flag="--dspark" changed=${ch("draft")}
        hint=${dspark ? "DSpark drafts a few tokens at a time for the model to check. The speed calibration picks the faster on this PC."
          : "This pack has no DSpark drafter."}>
        <${Seg} label="Drafting" value=${d.draft} options=${[...(dspark ? [{id: "dspark", label: "DSpark"}] : []), {id: "none", label: "Off"}]}
          onChange=${(v) => setDraft({draft: v})}/><//>`,
      images]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} label="Tensor parallel" flag="--tp" changed=${ch("tp")}
        hint="How many GPUs share each layer: equal GPUs, in groups of this size. On one GPU, 1. The calibration (--calibrate) picks the faster on this PC."
        warn=${Number(d.tp) === 2 && d.gpus.length < 2 ? "With one GPU picked, 2 runs its layers alone and reads prompts slower: use 1."
          : Number(d.tp) > Math.max(2, d.gpus.length) ? `A group of ${d.tp} needs at least ${d.tp} GPUs picked.` : null}>
        <${Seg} label="Tensor parallel" value=${Number(d.tp)} options=${tpChoices(d.gpus.length, s.tp, d.tp).map((n) => ({id: n, label: String(n)}))}
          onChange=${(v) => setDraft({tp: v})}/><//>`,
      reserve,
      html`<${Row} label="Experts VRAM does not hold" flag="--mmap-experts" changed=${ch("mmap")}
        hint="Auto copies them into RAM when it holds them, else reads them from the SSD in place.">
        <${Seg} label="Experts VRAM does not hold" value=${d.mmap} options=${[{id: "auto", label: "Auto"}, {id: "on", label: "From the files"}, {id: "off", label: "In RAM"}]}
          onChange=${(v) => setDraft({mmap: v})}/><//>`]},
    {label: "Speed", rows: [
      html`<${Row} label="Prompt chunk" flag="--prefill-chunk" changed=${ch("prefill_chunk")} hint="Empty: the engine picks."
        warn=${whole(d.prefill_chunk) ? null : "A whole number, or empty."}>
        <${Num} label="Prompt chunk" value=${d.prefill_chunk} ph="auto" unit="tokens" on=${(v) => setDraft({prefill_chunk: v})}/><//>`,
      html`<${Row} label="CPU threads" flag="--cpu-threads" changed=${ch("cpu_threads")} hint="Set by the calibration (--calibrate) on this PC. Empty: the engine picks."
        warn=${whole(d.cpu_threads) ? null : "A whole number, or empty."}>
        <${Num} label="CPU threads" value=${d.cpu_threads} ph="auto" unit="threads" on=${(v) => setDraft({cpu_threads: v})}/><//>`,
      html`<${Row} label="Prompt lookup" flag="--suffix-draft" changed=${ch("prompt_lookup")}
        hint="Where the answer repeats earlier text (code edits, quotes), the words that followed it there are checked as drafts: the same answer, often much faster. Off: --suffix-draft 0.">
        <${Switch} label="Prompt lookup" on=${d.prompt_lookup} onChange=${(v) => setDraft({prompt_lookup: v})}/><//>`,
      draftConf(d, ch, 0.5)].filter(Boolean)},
  ];
}

// The model host's (saguaro-model: Muse Glimmer, NemoChonk): serve/models.py's HOST_KEYS
function hostFields(m, d, ch, gpus) {
  const drafter = m.choices.draft.find((x) => x !== "none"), kvb = engineKvBytes(m, ch);
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, !kvb ? {} : {vram: kvb}, ["parallel"]),
      html`<${Row} label="Answers at once" flag="--parallel" changed=${ch("parallel")}
        hint="The engine decodes that many conversations together; more wait their turn. Each extra one takes its share of the memory for contexts.">
        <${Stepper} label="Answers at once" value=${d.parallel} min=${1} max=${m.choices.max_parallel} on=${(v) => setDraft({parallel: v})}/><//>`,
      html`<${Row} label="Drafting" flag="--draft" changed=${ch("draft")}
        hint=${drafter ? `${DRAFTS[drafter]} drafts a few tokens at a time for the model to check: the same answer, faster.`
          : "This model was set up without its drafter: the setup adds it."}>
        <${Seg} label="Drafting" value=${d.draft} options=${m.choices.draft.map((x) => ({id: x, label: x === "none" ? "Off" : DRAFTS[x]}))}
          onChange=${(v) => setDraft({draft: v})}/><//>`]},
    {label: "GPUs and memory", rows: [gpus]},
  ];
}

// Inkling 2's (saguaro-ik2: it stops at a flag it does not know, so only its own are offered). Drafting where it runs
// (m.choices.draft: "none" alone on Pascal, two GPUs, AMD's offload path, a streamed cache, no room, --tp); answers at once on one GPU that
// holds every expert (elsewhere the engine answers one at a time and says so)
const IK2_KV = [{id: "f16", label: "FP16"}, {id: "fp8", label: "FP8"}];

// Hy4-Flash's (saguaro-hy4: it stops at a flag it does not know, so only its own are offered; one answer at a time).
// Its latent cache a context token, on each GPU of a tensor-parallel group: 13 layers keep every position - 16.6 KB in
// F16 rows, 9.6 KB in 8-bit rows (what --kv auto takes under tensor parallel with a CPU lane)
const HY4_KV_BYTES = 16640, HY4_KV_SMALL_BYTES = 9568;
const HY4_KV = [{id: "auto", label: "Auto"}, {id: "q8", label: "8-bit"}, {id: "f16", label: "F16"}];
export function hy4TpOptions(s, d) {
  const ids = [...new Set(["auto", 0].concat([s.tp, d.tp].filter((t) => t !== "auto" && t != null && t !== "").map(Number))
    .concat(d.gpus.length >= 2 ? [d.gpus.length] : []))];
  return ids.map((t) => ({id: t, label: t === "auto" ? "Auto" : t ? String(t) : "Off"}));
}
function hy4Fields(m, d, s, ch, images, gpus) {
  const mtp = m.choices.draft.includes("mtp"), dfly = m.choices.draft.includes("dfly2");
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, {vram: d.kv === "f16" ? HY4_KV_BYTES : HY4_KV_SMALL_BYTES}, ["kv"]),
      html`<${Row} label="Drafting" flag=${d.draft === "auto" ? "--drafting auto" : d.draft === "dfly2" ? "--dfly2" : d.draft === "mtp" ? "--mtp" : ""} changed=${ch("draft")}
        hint=${mtp || dfly ? "A drafter proposes a few tokens for the model to check: the same answers. On four Tesla T4s the MTP block measured no faster and reads prompts slower; Auto measures once on this PC."
          : "The setup packs no drafter for Hy4-Flash: on four Tesla T4s none was faster than decoding token by token."}>
        <${Seg} label="Drafting" value=${d.draft} options=${[...(mtp || dfly ? [{id: "auto", label: "Auto"}] : []), ...(mtp ? [{id: "mtp", label: "MTP"}] : []), ...(dfly ? [{id: "dfly2", label: "DFly2"}] : []), {id: "none", label: "Off"}]}
          onChange=${(v) => setDraft({draft: v})}/><//>`,
      images,
      html`<${Row} label="Answers at once" hint="Hy4-Flash answers one request at a time for now, and keeps no saved conversations yet."/>`]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} label="Tensor parallel" flag="--tp" changed=${ch("tp")}
        hint="A group of equal GPUs shares every layer's work: 4 is what four Tesla T4s were measured with. Auto: the engine's own choice. Off splits the layers across the GPUs instead."
        warn=${typeof d.tp === "number" && d.tp > d.gpus.length ? `A group of ${d.tp} needs at least ${d.tp} GPUs picked.` : null}>
        <${Seg} label="Tensor parallel" value=${d.tp} options=${hy4TpOptions(s, d)} onChange=${(v) => setDraft({tp: v})}/><//>`,
      html`<${Row} label="VRAM kept free" flag="--reserve-gb" changed=${ch("reserve_gb")} hint="Per GPU, for the driver and other programs. Empty: the engine's own (0.75 GB); four Tesla T4s run with 0.5."
        warn=${decimal(d.reserve_gb) ? null : "A number of GB, or empty for the default."}>
        <${Num} label="VRAM kept free" value=${d.reserve_gb} ph="default" unit="GB / GPU" on=${(v) => setDraft({reserve_gb: v})}/><//>`]},
    {label: "Prompts and cache", rows: [
      html`<${Row} label="Prompt chunk" flag="--chunk" changed=${ch("prefill_chunk")} hint="The prompt tokens one pass reads at most: a larger chunk reads faster and leaves less VRAM to the experts. Empty: the engine picks."
        warn=${whole(d.prefill_chunk) ? null : "A whole number, or empty."}>
        <${Num} label="Prompt chunk" value=${d.prefill_chunk} ph="auto" unit="tokens" on=${(v) => setDraft({prefill_chunk: v})}/><//>`,
      html`<${Row} label="KV cache" flag="--kv" changed=${ch("kv")}
        hint="The latent cache's rows. Auto: F16 where they fit, 8-bit under tensor parallel with experts on the CPU (it changes some tokens, as any change of rounding does on this quant).">
        <${Seg} label="KV cache" value=${d.kv} options=${HY4_KV} onChange=${(v) => setDraft({kv: v})}/><//>`]},
    {label: "Speed", rows: [
      html`<${Row} label="CPU threads" flag="--cpu-threads" changed=${ch("cpu_threads")} hint="The threads that compute the experts VRAM does not hold. Empty: the engine picks."
        warn=${whole(d.cpu_threads) ? null : "A whole number, or empty."}>
        <${Num} label="CPU threads" value=${d.cpu_threads} ph="auto" unit="threads" on=${(v) => setDraft({cpu_threads: v})}/><//>`]},
  ];
}

// MiniMax's (maya-mm3: it stops at a flag it does not know, so only its own are offered).  The KV cache formats to
// pick from; their bytes of a position come from the engine's INFO (engineKvBytes), never from a table here
const MM3_KV = [{id: "bf16", label: "BF16"}, {id: "int8", label: "INT8"}, {id: "fp8", label: "FP8"}, {id: "fp4", label: "FP4"}];
function mm3Fields(m, d, s, ch, images, gpus) {
  const dspark = m.choices.draft.includes("dspark"), win = Number(d.kv_resident) || 32768;
  const kv = MM3_KV.find((f) => f.id === d.kv_cache);
  const kvb = engineKvBytes(m, ch, "kv_cache");       // (0: the engine does not say, or the draft picks another format)
  const tps = [...new Set([0, 1, 2, 4].filter((t) => t <= Math.max(1, d.gpus.length)).concat([Number(s.tp), Number(d.tp)]))].sort((a, b) => a - b);
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, !kvb ? {} : d.parallel > 1 ? {vram: d.parallel * kvb} : d.kv_streaming ? {win, ram: kvb} : {vram: kvb},
        ["kv_cache", "kv_streaming", "kv_resident", "parallel"],
        d.parallel > 1 ? `${d.parallel} answers at once: each keeps a whole cache of this size in VRAM. The engine shortens a context that does not fit.` : null),
      html`<${Row} label="Answers at once" flag="--parallel" changed=${ch("parallel")}
        hint="Up to 8. Each extra conversation keeps its own context's cache in VRAM, which the experts give up. With more than one the answers are decoded together: no KV streaming and no DSpark."
        warn=${d.parallel > 1 && d.context * d.parallel > 1048576 ? `${d.parallel} conversations of ${ctxfmt(d.context)} each: a smaller context leaves the experts more VRAM.` : null}>
        <${Stepper} label="Answers at once" value=${d.parallel} min=${1} max=${8} on=${(v) => setDraft({parallel: v})}/><//>`,
      html`<${Row} label="Drafting" flag="--dspark" changed=${ch("draft")}
        hint=${dspark ? "DSpark drafts a few tokens at a time for the model to check: the same answer. The speed calibration picks the faster on this PC."
          : "This pack has no DSpark drafter."}
        warn=${d.draft === "dspark" && d.parallel > 1 ? `DSpark drafts for one answer at a time: with ${d.parallel} at once the engine decodes without it.` : null}>
        <${Seg} label="Drafting" value=${d.draft} options=${[...(dspark ? [{id: "dspark", label: "DSpark"}] : []), {id: "none", label: "Off"}]}
          onChange=${(v) => setDraft({draft: v})}/><//>`,
      images]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} label="Tensor parallel" flag="--tp" changed=${ch("tp")}
        hint="Off splits the layers across the GPUs. 1, 2 or 4: each layer's work shared by a group of that many GPUs; the setup picks 4 or 2 when the GPUs make whole groups."
        warn=${Number(d.tp) > d.gpus.length ? `A group of ${d.tp} needs at least ${d.tp} GPUs picked.` : null}>
        <${Seg} label="Tensor parallel" value=${Number(d.tp)} options=${tps.map((n) => ({id: n, label: n ? String(n) : "Off"}))}
          onChange=${(v) => setDraft({tp: v})}/><//>`,
      html`<${Row} label="VRAM kept free" flag="--reserve-gb" changed=${ch("reserve_gb")}
        hint="Per GPU, beyond the engine's plan: for the driver, the desktop and other programs. Empty: 1 GB, 0.3 GB with tensor parallel."
        warn=${decimal(d.reserve_gb) ? null : "A number of GB, or empty for the default."}>
        <${Dec} label="VRAM kept free" value=${d.reserve_gb} ph="default" unit="GB / GPU" on=${(v) => setDraft({reserve_gb: v})}/><//>`,
      Number(d.tp) > 0 ? html`<${Row} label="Expert cache" flag="--cache-gb" changed=${ch("cache_gb")}
        hint="With tensor parallel: each GPU's expert cache, at least this. Where memory is tight the engine makes it larger. Empty: 1.5 GB."
        warn=${decimal(d.cache_gb) ? null : "A number of GB, or empty for the default."}>
        <${Dec} label="Expert cache" value=${d.cache_gb} ph="1.5" unit="GB / GPU" on=${(v) => setDraft({cache_gb: v})}/><//>` : null].filter(Boolean)},
    {label: "Prompts and cache", rows: [
      html`<${Row} label="KV cache" flag="--kv-cache" changed=${ch("kv_cache")}
        hint="The attention cache's format: BF16 is the model's own, INT8 the engine's default, FP8 and FP4 smaller.">
        <${Seg} label="KV cache" value=${d.kv_cache} options=${(kv ? MM3_KV : [...MM3_KV, {id: d.kv_cache, label: d.kv_cache}]).map((f) => ({id: f.id, label: f.label}))}
          onChange=${(v) => setDraft({kv_cache: v})}/><//>`,
      html`<${Row} label="KV streaming" flag="--kv-streaming" changed=${ch("kv_streaming", "kv_resident")}
        hint=${d.parallel > 1 ? "Off while several answers are written at once (each conversation's whole cache is in VRAM); the choice below returns with one."
          : "The attention cache lives in pinned RAM, with each layer's newest positions in VRAM. Off: all of it in VRAM."}
        below=${d.kv_streaming ? html`<div class="mdl-sub"><span>Positions each layer keeps in VRAM (--kv-resident)</span>
          <${Num} label="Positions each layer keeps in VRAM" value=${d.kv_resident} ph="32768" unit="tokens" on=${(v) => setDraft({kv_resident: v})}/></div>` : null}
        warn=${whole(d.kv_resident) ? null : "A whole number, or empty for 32,768."}>
        <${Switch} label="KV streaming" on=${d.kv_streaming} onChange=${(v) => setDraft({kv_streaming: v})}/><//>`]},
    {label: "Speed", rows: [
      html`<${Row} label="CPU threads" flag="--cpu-threads" changed=${ch("cpu_threads")} hint="The CPU lane's threads, which compute the experts VRAM does not hold. Empty: the engine picks."
        warn=${whole(d.cpu_threads) ? null : "A whole number, or empty."}>
        <${Num} label="CPU threads" value=${d.cpu_threads} ph="auto" unit="threads" on=${(v) => setDraft({cpu_threads: v})}/><//>`,
      html`<${Row} label="Prompt chunk" flag="--chunk" changed=${ch("prefill_chunk")}
        hint="The prompt tokens one pass reads at most. Empty: the size this PC's prompt calibration picked."
        warn=${whole(d.prefill_chunk) ? null : "A whole number, or empty."}>
        <${Num} label="Prompt chunk" value=${d.prefill_chunk} ph="auto" unit="tokens" on=${(v) => setDraft({prefill_chunk: v})}/><//>`,
      draftConf(d, ch, 0.7)].filter(Boolean)},
  ];
}

// QFN's (saguaro-qfn, its own engine and family): the experts' RAM tier is the engine's --resident-budget-gib
// (the CYBER-FROST path's SAGUARO_EXPERT_RAM_GB does nothing here), the K/V window in VRAM is --kv-resident, and
// several answers at once are the config's own "parallel" key (its driver turns that into the engine's --batch)
// The KV cache formats to pick from; their bytes of a position come from the engine's INFO (engineKvBytes), not a table here
const QFN_KV = [{id: "fp16", label: "FP16"}, {id: "int8", label: "INT8"}, {id: "k8v4", label: "K8 V4"}, {id: "q4_0", label: "Q4_0"}];
function qfnFields(m, d, s, ch, gpus) {
  const mtp = m.choices.draft.includes("mtp");
  const kv = QFN_KV.find((f) => f.id === d.kv) || QFN_KV[0];
  const kvb = engineKvBytes(m, ch, "kv");
  const win = Number(d.kv_resident) || 0;   // (the engine keeps this many positions of every layer's K/V in VRAM)
  const ec = AutoOr({label: "Expert cache", k: "expert_cache", d, dflt: 8000, unit: "experts", subLabel: "Experts in the GPU's pool"});
  const pf = AutoOr({label: "Prompt chunk", k: "prefill", d, dflt: 4096, unit: "tokens", subLabel: "Tokens a prompt is read in at a time"});
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, !kvb ? {} : win ? {win, whole: true, ram: kvb} : {vram: kvb}, ["kv", "kv_resident"]),
      html`<${Row} label="Answers at once" flag="parallel" changed=${ch("parallel")}
        hint=${`Up to ${m.choices.max_parallel}${m.backend === "metal" ? " with this model on a Mac" : ""}.` + " The engine decodes that many conversations together in its batch slots; more wait their turn. Each extra conversation takes its share of the K/V room."}>
        <${Stepper} label="Answers at once" value=${d.parallel} min=${1} max=${m.choices.max_parallel} on=${(v) => setDraft({parallel: v})}/><//>`,
      html`<${Row} label="Drafting" flag="--mtp-max-t" changed=${ch("draft")}
        hint=${mtp ? "The Lamina MTP layer drafts a few tokens for the model to check: the same answer. Off keeps it loaded with its drafts off."
          : m.backend === "metal" ? "The setup drafts with the model file's MTP block on a Mac unless --drafting off asked; running the setup again adds it."
          : "This setup did not download the MTP draft layer: the setup adds it."}>
        <${Seg} label="Drafting" value=${d.draft} options=${[...(mtp ? [{id: "mtp", label: "MTP"}] : []), {id: "none", label: "Off"}]}
          onChange=${(v) => setDraft({draft: v})}/><//>`,
      html`<${Row} label="Images" flag="--vision" changed=${ch("images")}
        hint=${m.choices.images ? "Reads images in chats: the encoder starts when a picture arrives. Off leaves its memory to the experts."
          : "This model runs text only: its image encoder (vision-qfn with the model's mmproj file) is not set up here."}>
        <${Switch} label="Images" on=${d.images} disabled=${!m.choices.images && !d.images} onChange=${(v) => setDraft({images: v})}/><//>`]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} label="VRAM kept free" flag="--vram-reserve-mib" changed=${ch("reserve_mib")}
        hint="For the driver, the desktop and other programs. Empty: 700 MiB."
        warn=${whole(d.reserve_mib) ? null : "A whole number of MiB, or empty for the default."}>
        <${Num} label="VRAM kept free" value=${d.reserve_mib} ph="700" unit="MiB" on=${(v) => setDraft({reserve_mib: v})}/><//>`,
      html`<${Row} label="K/V kept in VRAM" flag="--kv-resident" changed=${ch("kv_resident")}
        hint="The positions of every layer's attention cache the engine keeps in VRAM; the rest lives in RAM. A smaller window leaves the freed VRAM to the experts. Empty: as many as fit."
        warn=${whole(d.kv_resident) ? null : "A whole number of positions, or empty."}>
        <${Num} label="K/V kept in VRAM" value=${d.kv_resident} ph="32768" unit="tokens" on=${(v) => setDraft({kv_resident: v})}/><//>`,
      html`<${Row} label="RAM for the experts" flag="--resident-budget-gib" changed=${ch("ram_gib")}
        hint="The experts the GPU does not hold are copied into RAM, the most-used first, as far as this; the rest are read from the SSD. Empty: as much as fits beside the rest of the PC."
        warn=${whole(d.ram_gib) ? null : "A whole number of GiB, or empty."}>
        <${Num} label="RAM for the experts" value=${d.ram_gib} ph="auto" unit="GiB" on=${(v) => setDraft({ram_gib: v})}/><//>`]},
    {label: "Prompts and cache", rows: [
      html`<${Row} label="Expert cache" flag="--expert-cache" changed=${ch("expert_cache")}
        hint="Auto takes the VRAM left free, less the reserve. A number caps the GPU's pool at that many experts."
        below=${ec.below} warn=${whole(d.expert_cache) ? null : "A whole number, or Auto."}>${ec.ctl}<//>`,
      html`<${Row} label="Prompt chunk" flag="--prefill" changed=${ch("prefill")}
        hint="Auto takes the largest chunk the expert pool can lend."
        below=${pf.below} warn=${whole(d.prefill) ? null : "A whole number, or Auto."}>${pf.ctl}<//>`,
      html`<${Row} label="KV cache" flag="--kv" changed=${ch("kv")}
        hint="The attention cache's format: INT8 the setup's, FP16 exact, K8 V4 and Q4_0 smaller - more VRAM for experts at long contexts.">
        <${Seg} label="KV cache" value=${kv.id} options=${QFN_KV.map((f) => ({id: f.id, label: f.label}))}
          onChange=${(v) => setDraft({kv: v})}/><//>`]},
  ];
}


// Our field set for Inkling 2 (the shared GPU row above: one or two GPUs with --gpus, the Prompt chunk,
// the CPU threads, SAGUARO_IK2_KV); its cache's bytes a position come from the running engine's INFO, never a
// table here.  Upstream's Small-aware variant (m.ik2_size/ik2_verdict/ik2_max_gpus, its own one-GPU picker)
// comes back with the deferred Inkling-2-Small setup entry, 1.2.6 (serve/models.py has no such fields).
function ik2Fields(m, d, ch, gpus) {
  const kvb = engineKvBytes(m, ch, "kv");
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, !kvb ? {} : {vram: kvb}, ["kv"]),
      html`<${Row} label="Images" flag="vision" changed=${ch("images")}
        hint=${m.choices.images ? "Reads images in chats: the image encoder starts when a picture arrives, no VRAM kept for it. Off reads text only."
          : "This model was set up without its image encoder."}>
        <${Switch} label="Images" on=${d.images} disabled=${!m.choices.images && !d.images} onChange=${(v) => setDraft({images: v})}/><//>`,
      html`<${Row} label="Drafting" flag=${"--drafting " + ({auto: "auto", dspark: "on"}[d.draft] || "off")} changed=${ch("draft")}
        hint=${m.choices.draft.length < 2 ? "Not on this GPU or layout: Pascal cards, two GPUs, an AMD card that keeps experts in RAM, a cache partly in RAM and tensor parallel decode without drafting."
          : "The prompt lookup" + (m.choices.draft.includes("dspark") ? " and the model's own drafter (DSpark)" : "") + " draft tokens the model checks: faster where drafts are kept (on a Tesla T4 with experts in RAM the window rounds slightly differently, so an answer may differ at a near-tie). Auto measures once on this PC which is fastest."}>
        <${Seg} label="Drafting" value=${d.draft} options=${[...(m.choices.draft.includes("auto") ? [{id: "auto", label: "Auto"}] : []), ...(m.choices.draft.includes("dspark") ? [{id: "dspark", label: "DSpark"}] : []), {id: "none", label: "Off"}]}
          onChange=${(v) => setDraft({draft: v})}/><//>`,
      html`<${Row} label="Answers at once" flag="--parallel" changed=${ch("parallel")}
        hint="Several chats answered together, each with its own cache (the context shared out between them): more tokens a second in all. Only where one GPU holds every expert; elsewhere one at a time. Drafting is off while it is above 1.">
        <${Stepper} label="Answers at once" value=${d.parallel} min=${1} max=${8} on=${(v) => setDraft({parallel: v})}/><//>`]},
    {label: "GPUs and memory", rows: [gpus]},
    {label: "Prompts and cache", rows: [
      html`<${Row} label="Prompt chunk" flag="--chunk" changed=${ch("prefill_chunk")} hint="The prompt tokens one pass reads at most. Empty: the engine picks."
        warn=${whole(d.prefill_chunk) ? null : "A whole number, or empty."}>
        <${Num} label="Prompt chunk" value=${d.prefill_chunk} ph="auto" unit="tokens" on=${(v) => setDraft({prefill_chunk: v})}/><//>`,
      html`<${Row} label="KV cache" flag="SAGUARO_IK2_KV" changed=${ch("kv")}
        hint="The attention cache's format: FP16 is the engine's own, FP8 half the bytes (it changes some tokens).">
        <${Seg} label="KV cache" value=${d.kv} options=${IK2_KV.map((f) => ({id: f.id, label: f.label}))}
          onChange=${(v) => setDraft({kv: v})}/><//>`]},
    {label: "Speed", rows: [
      html`<${Row} label="CPU threads" flag="--threads" changed=${ch("cpu_threads")} hint="Empty: the engine picks."
        warn=${whole(d.cpu_threads) ? null : "A whole number, or empty."}>
        <${Num} label="CPU threads" value=${d.cpu_threads} ph="auto" unit="threads" on=${(v) => setDraft({cpu_threads: v})}/><//>`]},
  ];
}

// Ling-3.2-air's field set (its own LING_KEYS, tools/ling_fit.py's figures, its On/Off drafting) is not here:
// the Ling wiring stays deferred with the 1.2.6 list (REPORT-u85-merge.md), and fieldsOf has no ling
// dispatch - upstream's lingFields/lingFitNote/lingDraftOptions came in with the merge as dead code and went
// out with it; 1.2.6 brings the three back beside the dispatch that calls them.

// the command as "--flag value" pairs, one a line; the pairs the saved command does not have are the changes
function pairs(args) {
  const out = [];
  for (let i = 0; i < args.length; i += 1) {
    const a = String(args[i]), v = args[i + 1];
    if (v != null && a.startsWith("--") && !String(v).startsWith("--")) { out.push([a, String(v)]); i += 1; } else out.push([a, null]);
  }
  return out;
}
function Command({c, saved}) {
  if (!c) return null;
  const was = new Set(pairs(saved ? saved.args : []).map((p) => p.join(" ")));
  const envWas = (saved && saved.env) || {};       // (a variable is new when the saved command has it otherwise)
  const segs = [];
  for (const [k, v] of Object.entries(c.env || {})) segs.push({t: `${k}=${v} \\\n`, cls: saved && envWas[k] !== v ? "is-new" : "c-env"});
  segs.push({t: c.exe, cls: "c-exe"});
  for (const [a, v] of pairs(c.args)) {
    const isNew = saved && !was.has([a, v].join(" "));
    segs.push({t: " \\\n  ", cls: ""}, {t: a, cls: isNew ? "is-new" : "c-flag"});
    if (v != null) segs.push({t: ` ${v}`, cls: isNew ? "is-new" : ""});
  }
  return html`<pre class="mdl-cmd">${segs.map((x) => html`<span class=${x.cls}>${x.t}</span>`)}</pre>`;
}

// RAM for Saguaro (1.3.4): the menu the setup kept in the config (tools/ram_budget.py), its lines as the setup said
// them; the server applies a pick with the menu's recipe, at the model's next load
const gbOf = (c) => `${Math.abs(c - Math.round(c)) < 0.05 ? Math.round(c) : c.toFixed(1)} GB`;
function ramRow(m, d, s) {
  const rb = m.ram_budget, cur = Number(d.ram_budget);
  const i = rb.choices.findIndex((c) => Math.abs(c - cur) < 0.05);
  return html`<${Row} label="RAM for Saguaro" changed=${Math.abs(cur - Number(s.ram_budget)) > 0.05}
    hint=${`How much of this computer's ${gbOf(rb.ram_gib)} of memory the model may use; the rest stays free for your other apps, and what does not fit is read from the SSD. Applies when the model loads next.`}
    below=${i >= 0 ? html`<div class="mdl-field__hint">${rb.labels[i]}</div>` : null}>
    <${Seg} label="RAM for Saguaro" value=${i >= 0 ? rb.choices[i] : null} options=${rb.choices.map((c) => ({id: c, label: gbOf(c)}))}
      onChange=${(v) => setDraft({ram_budget: v})}/><//>`;
}

function Editor({m}) {
  const d = MS.draft, s = m.settings;
  const ref = useRef(null);
  useEffect(() => { const el = ref.current; if (el && el.scrollIntoView) el.scrollIntoView({block: "nearest", behavior: "smooth"}); }, []);
  if (!d) return null;
  const rows = d.envRows || Object.entries(d.env || {});
  const setEnv = (r) => setDraft({envRows: r});
  const tabs = [...fieldsOf(m, d), {label: "Advanced", adv: true}];
  if (m.ram_budget && !tabs[0].adv) tabs[0] = {...tabs[0], rows: [ramRow(m, d, s), ...tabs[0].rows]};
  const tab = Math.min(MS.tab, tabs.length - 1);
  const sent = toSend(d);
  const keys = Object.keys(s);
  const changed = keys.filter((k) => !same(sent[k], s[k]));
  const envChanged = !same(sent.env, s.env);
  const bad = Object.entries(d).some(([k, v]) => (NUMS.includes(k) && !whole(v)) || (DECS.includes(k) && !decimal(v)));
  const canSave = changed.length > 0 && !bad && !MS.check && !MS.saving && !MS.restart;
  const restarts = m.running && MS.data.restarts;
  const tabDot = (t) => (t.adv ? envChanged : t.rows.some((r) => r && r.props && r.props.changed));
  const tabWarn = (t) => !t.adv && t.rows.some((r) => r && r.props && r.props.warn);
  const keysOf = (e) => {
    if (!["ArrowRight", "ArrowLeft"].includes(e.key)) return;
    e.preventDefault();
    MS.tab = (tab + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
    emit();
    setTimeout(() => { const b = e.currentTarget && e.currentTarget.querySelector('[aria-selected="true"]'); if (b) b.focus(); }, 0);
  };
  const id = `mdl-${m.file.replace(/[^a-z0-9]/gi, "-")}`;
  return html`<div class="mdl-edit" ref=${ref} role="region" aria-label=${`Engine settings for ${titleOf(m)}`}>
    <div class="mdl-edit__head"><h3>Engine settings</h3><code>${m.file}</code></div>
    <div class="mdl-tabs" role="tablist" aria-label="Engine settings" onKeyDown=${keysOf}>
      ${tabs.map((t, i) => html`<button type="button" role="tab" id=${`${id}-t${i}`} aria-controls=${`${id}-p`} aria-selected=${String(i === tab)}
        tabIndex=${i === tab ? 0 : -1} onClick=${() => { MS.tab = i; emit(); }}>${t.label}
        ${tabWarn(t) ? html`<i class="mdl-dot mdl-dot--warn" role="img" aria-label="needs a look"></i>`
          : tabDot(t) ? html`<i class="mdl-dot" role="img" aria-label="changed"></i>` : null}</button>`)}
    </div>
    <div class="mdl-panel" role="tabpanel" id=${`${id}-p`} aria-labelledby=${`${id}-t${tab}`}>
      ${tabs[tab].adv ? html`
        <${Row} label="Environment" flag="env" changed=${envChanged} hint=${html`Variables the engine starts with, as the setup's <code>--env KEY=VALUE</code> writes them.`}
          below=${html`<div class="mdl-env">${rows.map(([k, v], i) => html`<div class="mdl-env__row" key=${i}>
              <input class="input mdl-mono" aria-label="Variable name" placeholder="NAME" value=${k}
                onInput=${(e) => setEnv(rows.map((r, j) => (j === i ? [e.target.value.trim(), r[1]] : r)))}/>
              <span aria-hidden="true">=</span>
              <input class="input mdl-mono" aria-label=${`Value of ${k || "the variable"}`} placeholder="value" value=${v}
                onInput=${(e) => setEnv(rows.map((r, j) => (j === i ? [r[0], e.target.value] : r)))}/>
              <button type="button" class="icon-btn icon-btn--sm" aria-label=${`Remove ${k || "this variable"}`}
                onClick=${() => setEnv(rows.filter((_, j) => j !== i))}><${Icon} name="close" sm/></button></div>`)}
            <button type="button" class="btn btn--ghost btn--sm mdl-link" onClick=${() => setEnv([...rows, ["", ""]])}><${Icon} name="plus" sm/>Add a variable</button></div>`}/>
        <div class="mdl-field mdl-field--last"><span class="mdl-field__text"><span class="mdl-field__name"><span>The engine's command</span></span>
          <span class="mdl-field__hint">What Saguaro runs from this config, changes in purple. A setup run again keeps these settings.</span></span>
          <${Command} c=${MS.preview} saved=${m.command}/></div>`
      : tabs[tab].rows}
    </div>
    ${MS.check ? html`<div class="mdl-warn mdl-warn--err" role="alert">${MS.check}</div>` : null}
    ${changed.length ? html`<p class="mdl-note">${restarts
      ? `Saguaro starts again with these settings after the answer being written; the model loads again (a few minutes). The settings before stay in ${m.file}.prev.`
      : m.running ? `Saved into ${m.file}; they apply from Saguaro's next start (this server was not started by saguaro.sh or START-SAGUARO.bat).`
      : `Saved into ${m.file}; ${titleOf(m)} starts with them when you switch to it.`}</p>` : null}
    <div class="mdl-edit__foot">
      <span class=${`mdl-count${changed.length ? " is-on" : ""}`}>${changed.length ? `${changed.length} change${changed.length === 1 ? "" : "s"}` : "No changes"}</span>
      <button type="button" class="btn btn--ghost btn--sm mdl-link" onClick=${() => { MS.draft = JSON.parse(JSON.stringify(m.setup)); setDraft({}); }}
        disabled=${same(toSend(d), toSend(m.setup))}><${Icon} name="undo" sm/>Reset to the setup's values</button>
      <span class="mdl-grow"></span>
      <button type="button" class="btn btn--secondary" onClick=${closeEditor}>Cancel</button>
      <button type="button" class="btn btn--primary" disabled=${!canSave} onClick=${() => saveSettings(m)}>
        ${MS.saving ? "Saving…" : restarts ? "Save and restart" : "Save"}</button>
    </div>
  </div>`;
}

// ------------------------------------------------------------------ deleting a model (POST /api/models/delete)
// MS.del: the dialog ({m, plan: what its files are (a dry run), files: the box ticked, then: the model to switch to
// when m is the one running, busy, err, from: the button}); MS.gone: what was deleted, said at the top of the page
const bytes = (b) => (b >= 1e9 ? `${fmt(b / 1e9, b < 1e10 ? 1 : 0)} GB` : b >= 1e6 ? `${fmt(b / 1e6)} MB`
  : b >= 1e3 ? `${fmt(b / 1e3)} KB` : `${fmt(b || 0)} bytes`);
const nameOf = (file) => { const x = MS.data && MS.data.models.find((m) => m.file === file); return x ? titleOf(x) : file; };
const and = (xs) => (xs.length > 1 ? `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}` : xs[0] || "");
// the models the running one can be switched to before it is deleted (the most recently used first)
const startable = () => (MS.data ? MS.data.models.filter((x) => !x.running && x.ok) : []);

async function askDelete(m) {
  const d = {m, plan: null, files: false, then: m.running ? (startable()[0] || {}).file || null : null, busy: false,
             err: null, from: document.activeElement};
  MS.del = d;
  emit();
  try {
    d.plan = await api("api/models/delete", {method: "POST", body: {file: m.file, files: true, dry_run: true}});
  } catch (e) {
    d.plan = {ok: false, why: e.message, items: []};
  }
  if (MS.del === d) emit();
}

function closeDelete() {
  const d = MS.del;
  if (!d || d.busy) return;
  MS.del = null;
  emit();
  if (d.from && d.from.focus && document.contains(d.from)) d.from.focus();
}

async function deleteModel() {
  const d = MS.del;
  if (!d || d.busy || !d.plan) return;
  d.busy = true;
  d.err = null;
  emit();
  try {
    const out = await api("api/models/delete", {method: "POST", body: {file: d.m.file, files: d.files, then: d.then}});
    if (out.deleting) {                              // (the running one: Saguaro switches, the next start deletes it)
      MS.del = null;
      watchRestart({why: "switch", file: out.to, name: nameOf(out.to)});
      return;
    }
    MS.gone = {name: titleOf(d.m), files: d.files, freed: out.freed, folder: d.m.folder,
               users: (out.drafter_users || []).map(nameOf)};
    MS.del = null;
    if (MS.edit === d.m.file) closeEditor();
    delete MS.details[d.m.file];
    await loadModels();
    const h = document.querySelector(".mdl__page h1");
    if (h) { h.tabIndex = -1; h.focus(); }         // (its card is gone: the keyboard goes to the page's top)
  } catch (e) {
    d.busy = false;
    d.err = `It was not deleted: ${e.message}`;
    emit();
  }
}

// its files, said: "Its 3 GGUF files, the pack Saguaro built from them, its image encoder and its DFlash2 drafter (0.7 GB)."
function filesSaid(p) {
  const parts = [];
  if (p.gguf) parts.push(p.gguf === 1 ? "its GGUF file" : `its ${p.gguf} GGUF files`);
  if (p.pack) parts.push(p.gguf ? "the pack Saguaro built from them" : "the pack Saguaro built");
  if (p.vision) parts.push("its image encoder");
  if (p.drafter != null) parts.push(`its DFlash2 drafter (${bytes(p.drafter)})`);
  const s = and(parts);
  return s ? `${s[0].toUpperCase()}${s.slice(1)}.` : "";
}

function DeleteDialog() {
  const box = useRef(null);
  useEffect(() => {   // (it destroys something: the keyboard starts on Cancel, so a stray Enter does not confirm it)
    setTimeout(() => { const b = box.current && box.current.querySelector(".dialog__actions .btn--secondary"); if (b) b.focus(); }, 0);
  }, []);
  const d = MS.del;
  if (!d) return null;
  const m = d.m, p = d.plan;
  const can = !!(p && p.ok && p.items.length);
  const files = can && d.files;
  const users = (p && p.drafter_users || []).map(nameOf);
  const to = m.running ? startable() : [];
  const keys = (e) => {
    if (e.key === "Tab") trapTab(e, box.current);
    else if (e.key === "Escape") { e.stopPropagation(); closeDelete(); }
  };
  return html`<div class="dialog-scrim" onPointerDown=${(e) => { if (e.target === e.currentTarget) closeDelete(); }}>
    <div ref=${box} class="dialog mdl-del" role="dialog" aria-modal="true" aria-labelledby="mdl-del-title" onKeyDown=${keys}>
      <div class="dialog__head"><h2 id="mdl-del-title">Delete ${titleOf(m)}?</h2>
        <button type="button" class="icon-btn dialog__close" aria-label="Close" onClick=${closeDelete}><${Icon} name="close"/></button></div>
      <div class="dialog__body">
        <p>Saguaro takes it off this list: its config <code>${m.file}</code>${m.script ? html` and its start script <code>${m.script}</code>` : null}. Your chats stay.</p>
        ${m.running ? html`<div class="mdl-del__to" role="radiogroup" aria-labelledby="mdl-del-to">
          <p id="mdl-del-to">It is running now. Saguaro switches to another model first (a few minutes), then deletes it:</p>
          ${to.map((x) => html`<button type="button" role="radio" aria-checked=${String(d.then === x.file)} key=${x.file} disabled=${d.busy}
            class=${`mdl-del__box mdl-del__box--radio${d.then === x.file ? " is-on" : ""}`} onClick=${() => { d.then = x.file; emit(); }}>
            <span class="mdl-del__check" aria-hidden="true"></span>
            <span class="mdl-del__text"><span class="mdl-del__top"><b>${titleOf(x)}</b></span><code>${x.file}</code></span></button>`)}</div>` : null}
        ${!p ? html`<p class="mdl-del__note" role="status">Looking at its files…</p>`
          : can ? html`<button type="button" role="checkbox" aria-checked=${String(files)} class=${`mdl-del__box${files ? " is-on" : ""}`}
              disabled=${d.busy} onClick=${() => { d.files = !d.files; emit(); }}>
              <span class="mdl-del__check" aria-hidden="true">${files ? html`<${Icon} name="check" sm/>` : null}</span>
              <span class="mdl-del__text">
                <span class="mdl-del__top"><b>Also delete its downloaded files</b><b class="mdl-del__size">${bytes(p.bytes)}</b></span>
                <code>${p.folder}</code>
                <span>${filesSaid(p)}${users.length ? "" : " No other model uses them."}</span></span></button>`
          : html`<p class="mdl-del__note">${p.ok ? "Its files are not on this PC any more." : `Its files stay: ${p.why}.`}</p>`}
        ${can ? (p.kept || []).map((k) => html`<p class="mdl-del__note">${k}</p>`) : null}
        ${can && users.length ? html`<p class="mdl-del__note">${and(users)} ${users.length > 1 ? "draft" : "drafts"} with the same DFlash2
          drafter: with its files deleted, ${users.length > 1 ? "they draft" : "it drafts"} with MTP until the setup downloads it again.</p>` : null}
        ${files ? html`<div class="mdl-warn">This cannot be undone. To use this model again, the setup ${p.gguf
          ? `downloads its ${bytes(p.bytes)} again` : "builds its pack again"}.</div>` : null}
        ${d.err ? html`<div class="mdl-warn mdl-warn--err" role="alert">${d.err}</div>` : null}
      </div>
      <div class="dialog__actions">
        <button type="button" class="btn btn--secondary" disabled=${d.busy} onClick=${closeDelete}>Cancel</button>
        <button type="button" class="btn btn--danger" disabled=${d.busy || !p || (m.running && !d.then)} onClick=${deleteModel}>
          ${d.busy ? (m.running ? "Switching…" : "Deleting…") : `${m.running ? "Switch, then delete " : "Delete "}${files ? `it and ${bytes(p.bytes)}` : "it from the list"}`}</button>
      </div>
    </div></div>`;
}

// ------------------------------------------------------------------ downloading (GET /api/catalog, POST /api/pull)
// MS.cat: {models: what the setup can download, pull: the download running (or the last one)}.  The download is the
// setup's own (curl with resume, the sha256 check, the pack, the config), run by the server: it goes on if the page closes.
const pulling = (p) => !!p && (p.state === "starting" || p.state === "downloading");
let pullTimer = null;

export async function loadCatalog() {
  try { MS.cat = await api("api/catalog"); MS.catErr = null; } catch (e) { MS.catErr = e.message; }
  emit();
  watchPull();
}

function watchPull() {
  if (pullTimer || !pulling(MS.cat && MS.cat.pull)) return;
  pullTimer = setTimeout(async () => {
    pullTimer = null;
    try {
      const was = MS.cat.pull, out = await api("api/pull/status");
      MS.cat.pull = out.pull;
      if (was && out.pull && was.state !== out.pull.state && out.pull.state === "success") {
        toast("success", "Download finished", `${out.pull.model} is on this PC and in the list.`, 8000);
        await loadModels();
        loadCatalog();
        return;
      }
      if (out.pull && out.pull.state === "error") toast("error", "The download stopped", out.pull.error || "", 10000);
    } catch (e) { /* the server is busy or restarting: asked again */ }
    emit();
    watchPull();
  }, 2000);
}

async function startPull(c, leaf) {
  // a flat row pulls by its id; a tree leaf pulls by its spec (the setup's --model name + --quant <leaf>, the
  // setup's own routing) - the pull's id is "<lowercased model>:<leaf>" (the server lowercases the family name
  // before building it), what the progress below matches on
  const body = leaf && c.quant ? {model: c.model, quant: leaf, detach: true} : {model: c.id, detach: true};
  try {
    const out = await api("api/pull", {method: "POST", body});
    MS.cat.pull = out.pull;
  } catch (e) {
    toast("error", "The download did not start", e.message, 8000);
  }
  emit();
  watchPull();
}

async function cancelPull() {
  if (!(await confirmDialog("Cancel the download?", "<p>What is downloaded stays; the next download continues from it.</p>", "Cancel the download"))) return;
  try { await api("api/pull/cancel", {method: "POST", body: {}}); } catch (e) { toast("error", "Not cancelled", e.message, 6000); }
  loadCatalog();
}

// what a download needs and how it fits this PC's cards (GET /api/catalog's "needs" / "fit": Hy4-Flash, Inkling 2 Mini)
export const dlNotes = (c) => [c.needs, c.fit].filter(Boolean);
// a card's line for a model that runs on a set number of cards and does not do everything yet (describe()'s "needs")
export function needsLine(m) {
  const n = m.needs;
  if (!n) return "";
  const cards = n.cards ? `Set up for ${n.cards} GPU${n.cards === 1 ? "" : "s"}${n.measured === true ? " (a layout measured on Tesla T4s)" : n.measured === false ? " (a layout not measured yet)" : ""}` : "";
  return [cards, (n.limits || []).join(", ")].filter(Boolean).join(" · ");
}
function Download() {
  const C = MS.cat, p = C && C.pull, busy = pulling(p);
  const bar = (name, mine) => {
    if (!mine) return null;
    const pct = p.percent != null ? p.percent : null;
    return html`<div class="mdl-dl__bar" role=${busy ? "progressbar" : "alert"} aria-valuemin="0" aria-valuemax="100" aria-valuenow=${pct == null ? undefined : pct}
        aria-label=${`Downloading ${name}`}><i style=${`width:${pct == null ? 4 : pct}%`}></i></div>
      <span class="mdl-dl__txt">${p.state === "error" ? `It stopped: ${p.error}`
        : p.total ? `${bytes(p.completed)} of ${bytes(p.total)}${pct != null ? ` (${pct}%)` : ""}${p.bytes_per_s ? ` · ${fmt(p.bytes_per_s / 1e6, 0)} MB/s` : ""}`
        : p.message || "The setup is starting…"}</span>`;
  };
  const row = (c) => {
    const mine = p && p.model === c.id && (busy || p.state === "error");
    return html`<div class="mdl-dl" key=${c.id}>
      <span class="mdl-dl__name"><b>${c.name}${c.recommended && !c.installed ? html` <span class="pill pill--accent">Recommended for this PC</span>` : null}</b>
        <span>${c.size_gb ? `about ${fmt(c.size_gb, 0)} GB` : "size shown when it starts"}</span>
        ${dlNotes(c).map((t) => html`<span>${t}</span>`)}</span>
      ${c.installed ? html`<span class="pill pill--accent">Installed</span>`
        : mine && busy ? html`<button type="button" class="btn btn--ghost btn--sm" onClick=${cancelPull}>Cancel</button>`
        : html`<button type="button" class="btn btn--secondary btn--sm" disabled=${busy} onClick=${() => startPull(c)}><${Icon} name="download" sm/>Download</button>`}
      ${bar(c.name, mine)}
    </div>`;
  };
  // the file trees (GET /api/catalog's "trees"): every file the catalog publishes for each model - the setup's
  // picks first (the * is the recommendation for this PC), then every file of every quant maker.  A leaf the
  // engine cannot run here ("not supported yet") is listed, not offered; a leaf the setup does not pack as a
  // pack downloads with its companions and the setup says plainly its pack / config wiring is an open item.
  const leafKey = (f) => `${String(f.pull.model).toLowerCase()}:${f.leaf}`;
  const leafRow = (f, t) => {
    const mine = p && f.pull && p.model === leafKey(f) && (busy || p.state === "error");
    const state = f.state ? ` - ${f.state}${f.why ? ` (${f.why})` : ""}` : (f.note ? ` - ${f.note}` : "");
    return html`<div class="mdl-dl" key=${f.leaf}>
      <span class="mdl-dl__name"><b>${f.shown}${f.leaf === t.rec ? " *" : ""}</b>
        <span>${f.gb ? `about ${fmt(f.gb, 0)} GB` : "size shown when it starts"}${state}</span></span>
      ${mine && busy ? html`<button type="button" class="btn btn--ghost btn--sm" onClick=${cancelPull}>Cancel</button>`
        : f.pull ? html`<button type="button" class="btn btn--secondary btn--sm" disabled=${busy} onClick=${() => startPull(f.pull, f.leaf)}><${Icon} name="download" sm/>Download</button>`
        : html`<span class="pill">not offered here</span>`}
      ${bar(f.shown, mine)}
    </div>`;
  };
  const tree = (t) => html`<div class="mdl-tree" key=${t.id}>
    <b>${t.name} - every file</b>
    <span>The catalog's files for ${t.name}: the setup's picks first${t.rec ? " (* the recommendation for this PC)" : ""}, then every file of every quant maker, under its own maker.</span>
    ${t.front.map((f) => leafRow(f, t))}
    ${t.branches.map((b) => html`<details class="mdl-tree__branch" key=${b.maker}><summary>${b.maker} (${b.files.length} file${b.files.length === 1 ? "" : "s"})</summary>
      ${b.files.map((f) => leafRow(f, t))}</details>`)}
  </div>`;
  return html`<section class="card mdl-add" aria-label="Download a model">
    <b>Download a model</b>
    <span>The setup's own download: it resumes where it stopped, checks every file's sha256, then builds the pack and writes the model's config, which appears in the list.</span>
    ${MS.catErr ? html`<div class="mdl-warn mdl-warn--err" role="alert">${MS.catErr}</div>`
      : !C ? html`<span role="status">Reading the catalog…</span>`
      : html`${C.models.map(row)}${(C.trees || []).map(tree)}`}
  </section>`;
}

// ------------------------------------------------------------------ files no model uses (POST /api/models/leftovers)
async function deleteLeftover(x) {
  const what = [x.pack ? "a pack Saguaro built" : null, x.hub ? "a download from Hugging Face" : null].filter(Boolean);
  const ok = await confirmDialog(`Delete ${x.name}?`,
    `<p>Saguaro deletes ${x.folder ? "this folder and everything in it" : "this file"}: <b>${esc(bytes(x.bytes))}</b> at ` +
    `<code>${esc(x.path)}</code>.</p><p>${what.length ? `It holds ${esc(and(what))}. ` : "Saguaro's setup may not have made it. "}` +
    "No model on this list runs from it. This cannot be undone.</p>", `Delete ${bytes(x.bytes)}`, true);
  if (!ok) return;
  try {
    const out = await api("api/models/leftovers", {method: "POST", body: {path: x.path}});
    toast("success", `${x.name} is deleted`, `${bytes(out.freed)} freed on the disk.`, 6000);
  } catch (e) {
    toast("error", `${x.name} was not deleted`, e.message, 10000);
  }
  loadModels();
}

function Leftovers({L}) {
  if (!L || !L.items || !L.items.length) return null;
  return html`<section class="card mdl-left" aria-labelledby="mdl-left-title">
    <div class="mdl-left__head"><b id="mdl-left-title">Files no model uses</b><b class="mdl-del__size">${bytes(L.bytes)}</b></div>
    <span class="mdl-left__sub">In ${and(L.folders)}, and no model on this list runs from them: a model deleted by hand, or set up
      again somewhere else. Saguaro may not have downloaded all of them, so look before you delete.</span>
    <ul class="mdl-left__list">${L.items.map((x) => html`<li key=${x.path}>
      <span class="mdl-left__text"><span class="mdl-left__name"><${Icon} name=${x.folder ? "folder" : "disk"} sm/><b>${x.name}</b>
        ${x.pack ? html`<span class="mdl-badge">Saguaro pack</span>` : null}${x.hub ? html`<span class="mdl-badge">Hugging Face</span>` : null}</span>
        <code>${x.path}</code><span>${bytes(x.bytes)} · changed ${relTime(x.modified * 1000)}</span></span>
      <button type="button" class="btn btn--ghost btn--sm" aria-label=${`Delete ${x.name}`} disabled=${!!MS.restart}
        onClick=${() => deleteLeftover(x)}><${Icon} name="trash" sm/>Delete</button></li>`)}</ul>
  </section>`;
}

// ------------------------------------------------------------------ a model's card
function Card({m}) {
  const s = m.settings, open = !!MS.details[m.file], editing = MS.edit === m.file, r = MS.restart, l = modelLabel(m);
  const stopping = m.running && r && r.why === "switch", restarting = m.running && r && r.why === "settings";
  const loading = r && r.why === "switch" && r.file === m.file;
  const chips = [["Context", ctxfmt(s.context)], ...(s.draft ? [["Draft", DRAFTS[s.draft] || s.draft]] : []), ["GPUs", s.gpus.join(", ") || "–"],
                 ["Images", s.images ? "on" : "off"], ...(s.parallel > 1 ? [["At once", String(s.parallel)]] : [])];
  const about = [backendLabel(m.backend), size(m.size), setUpOn(m.written)].filter(Boolean).join(" · ");
  const facts = [["Config", m.path, true], ["Start script", m.script ? `./${m.script}` : "–", !!m.script], ["Model folder", m.folder || "–", true],
                 ["Port", m.port ? String(m.port) : "8080"]];   // (the API id: Settings › Model only, with its copy button)
  return html`<section class=${`card mdl-card${m.running ? " is-running" : ""}${loading ? " is-loading" : ""}`} aria-label=${titleOf(m)}>
    <div class="mdl-card__head">
      <${ModelLogo} model=${m.model} size=${44}/>
      <span class="mdl-card__name"><span><b>${l.name}</b></span>
        <span class="mdl-card__about">${l.quant ? html`<span class="mdl-badge">${l.quant}</span>` : null}${about ? ` ${about}` : ""}</span></span>
      ${m.running ? html`<span class=${`pill pill--${stopping ? "warn" : restarting || MS.loadBusy ? "info" : MS.data.loaded ? "accent" : "warn"}`} role="status">
          <i class=${`status__dot${stopping || restarting || MS.loadBusy ? " is-pulse" : ""}`}></i>${stopping ? "Stopping…" : restarting ? "Restarting…"
            : MS.loadBusy ? "Loading…" : MS.data.loaded ? "Running" : "Unloaded"}</span>`
        : loading ? html`<span class="pill pill--info" role="status"><i class="status__dot is-pulse"></i>Loading…</span>`
        : !m.ok ? html`<span class="pill pill--warn" title=${m.missing || ""}>${m.missing && m.missing.startsWith("its model files") ? "Files missing" : "Incomplete"}</span>`
        : html`<button type="button" class="btn btn--secondary btn--sm" disabled=${!!r} onClick=${() => switchTo(m)}><${Icon} name="swap" sm/>Switch to this</button>`}
    </div>
    <div class="mdl-chips">${chips.map(([k, v]) => html`<span class="mdl-chip"><span>${k}</span><b>${v}</b></span>`)}</div>
    ${needsLine(m) ? html`<div class="mdl-card__about">${needsLine(m)}</div>` : null}
    ${m.missing && !m.running ? html`<div class="mdl-warn">It can't start: ${m.missing}. Run the setup again to repair it (<code>./saguaro.sh --setup</code>).</div>` : null}
    <div class="mdl-card__foot">
      <span class="mdl-card__file"><code>${m.file}</code><span>·</span><span>${m.running ? "running now" : m.used ? `last used ${relTime(m.used * 1000)}` : ""}</span></span>
      <span class="mdl-card__acts">
        ${m.running ? html`<button type="button" class="btn btn--ghost btn--sm" onClick=${() => showView("monitor")}><${Icon} name="activity" sm/>Monitor</button>` : null}
        ${m.running && MS.data.can_unload && !r ? html`<button type="button" class="btn btn--ghost btn--sm" disabled=${!!MS.loadBusy}
          onClick=${() => loadOrUnload(MS.data.loaded ? "unload" : "load")}><${Icon} name=${MS.data.loaded ? "stop" : "refresh"} sm/>${MS.data.loaded ? "Unload" : "Load"}</button>` : null}
        <button type="button" class=${`btn btn--ghost btn--sm${editing ? " is-on" : ""}`} aria-expanded=${String(editing)} disabled=${!m.ok}
          onClick=${() => openEditor(m)}><${Icon} name="sliders" sm/>Engine settings</button>
        <button type="button" class="btn btn--ghost btn--sm" aria-expanded=${String(open)} onClick=${() => { MS.details[m.file] = !open; emit(); }}>
          Details<${Icon} name="chevron" sm cls=${`chev${open ? "" : " is-closed"}`}/></button>
        ${m.running && !(MS.data.restarts && startable().length) ? null : html`<button type="button" class="btn btn--ghost btn--sm" aria-haspopup="dialog"
          aria-label=${`Delete ${titleOf(m)}`} disabled=${!!r} onClick=${() => askDelete(m)}><${Icon} name="trash" sm/>Delete</button>`}
      </span>
    </div>
    ${open ? html`<dl class="mdl-facts">${facts.map(([k, v, mono]) => html`<dt>${k}</dt><dd style=${mono ? `font-family:${MONO}` : ""}>${v}</dd>`)}</dl>` : null}
    ${editing ? html`<${Editor} m=${m} key=${m.file}/>` : null}
  </section>`;
}

// ------------------------------------------------------------------ the page
// under a supervisor (llama-swap): its model list, read from llama-swap's own GET <root>running (it loads nothing).
// Opening another model's page loads it there - the click, not this page, is what starts the model; listing never wakes
// one.  (W1: this used to fetch <root>v1/models, a /v1/* path a proxy routes to a model - which woke an unloaded model
// when the page opened or reloaded on this view, and showed an error when the supervisor refused it.)
function SupervisedModels() {
  const [box, setBox] = useState(undefined);            // (undefined: not asked yet; null: no gate or a blip; else a list)
  const [err, setErr] = useState(null);
  const sup = S.health.supervisor;
  useEffect(() => {
    loadSwapModels().then((r) => {
      if (r && r.error) { setErr(r.error); setBox(null); return; }
      setBox(r || null);
    });
  }, []);
  const models = box && box.models, root = (box && box.root) || location.pathname.replace(/\/upstream\/[^/]+\/.*$/, "/");
  const here = box && box.id;
  const run = (m) => m.state === "ready" ? "running" : m.state === "off" ? "not running" : "loading";
  return html`<section class="card" aria-label="Models">
    <div class="card__head"><span class="card__title">Models (${sup})</span>
      <span class="card__sub">${sup} starts, stops and switches the models; one runs at a time on the GPUs</span></div>
    <p class="set-note">Opening another model's page loads it there (${sup} unloads this one first, a minute or two). Apps
      pick a model by its id - nothing to switch here.</p>
    ${err ? html`<p class="set-note">The model list did not load (${err}).</p>`
      : box === undefined ? html`<p class="set-note">Loading…</p>`
      : !models ? html`<p class="set-note">Model not loaded - it starts when you send a message. ${sup} lists its models
          once one is on the card; open a model's page or send a message to start one.</p>`
      : html`<div class="table-wrap"><table class="table"><tbody>${models.map((m) => html`<tr>
          <td class="l"><${ModelLogo} model=${m.model} size=${24}/> <b>${m.model}</b>${m.model === here ? html` <span class="pill pill--ok">this page</span>` : null}</td>
          <td>${m.model === here ? run(m) : html`<a href=${`${root}upstream/${encodeURIComponent(m.model)}/`}>open</a>`}</td></tr>`)}</tbody></table></div>`}
  </section>`;
}

export function ModelsPage() {
  useEffect(() => { if (!S.health.supervisor) loadModels(); }, []);
  const phone = isPhone(), D = MS.data, r = MS.restart;
  const cmds = [["Linux and macOS", "./saguaro.sh --setup"], ["Windows", "START-SAGUARO.bat --setup"]];
  return html`<main class="mon mdl">
    ${phone ? html`<header class="chat-head chat-head--float">
        <button type="button" class="glass-btn" aria-label="Chats" onClick=${() => { S.drawer = true; emit(); }}><${Icon} name="menu"/></button>
        <span class="model-btn model-btn--phone">Models</span>
        <button type="button" class="glass-btn" aria-label="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button></header>`
      : !S.sideOpen ? html`<header class="chat-head"><div class="chat-head__left">
        <button type="button" class="icon-btn" aria-label="Open the sidebar" title="Open the sidebar" onClick=${() => setSide(true)}><${Icon} name="panel-left"/></button>
        <button type="button" class="icon-btn" aria-label="New chat" title="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button></div></header>` : null}
    <div class="mon__scroll"><div class="mon__page mdl__page">
      ${S.health.supervisor ? html`<div class="mon__head"><div><h1>Models</h1></div></div><${SupervisedModels}/>` : html`
      <div class="mon__head">
        <div><h1>Models</h1><p>The models set up on this machine. Saguaro runs one at a time.</p></div>
        <div class="mon__acts"><button type="button" class=${`btn btn--secondary btn--sm${MS.add ? " is-on" : ""}`} aria-expanded=${String(MS.add)}
          onClick=${() => { MS.add = !MS.add; emit(); if (MS.add) loadCatalog(); }}><${Icon} name="plus" sm/>Add a model</button></div>
      </div>
      ${MS.add || pulling(D && D.pull) ? html`<${Download}/>` : null}
      ${MS.add ? html`<section class="card mdl-add" aria-label="Run the setup yourself">
        <b>Or run the setup yourself</b>
        <span>It asks which model and quant, shows the download's size first, then builds the model's pack and writes its config, which appears here.</span>
        ${cmds.map(([os, c]) => html`<div class="mdl-add__cmd"><span class="mdl-add__os">${os}</span><code>${c}</code>
          <button type="button" class="icon-btn icon-btn--sm" aria-label=${`Copy ${c}`} onClick=${() => copyText(c)}><${Icon} name="copy" sm/></button></div>`)}
      </section>` : null}
      ${r ? html`<div class="callout callout--info" role="status"><${Icon} name="info" sm/><span>
          <b>${r.why === "switch" ? `Switching to ${r.name}.` : `Restarting ${r.name} with the new engine settings.`}</b>
          ${" "}Saguaro finishes the answer it is writing, then loads the model (a few minutes). This page reloads when it is back.</span></div>` : null}
      ${MS.gone ? html`<div class="callout callout--ok" role="status"><${Icon} name="check" sm/><span>
          <b>${MS.gone.name} is deleted.</b>${" "}${MS.gone.files ? `${bytes(MS.gone.freed)} freed on the disk.`
            : MS.gone.folder ? `Its files stay in ${MS.gone.folder}.` : ""}${MS.gone.users.length
            ? ` ${and(MS.gone.users)} ${MS.gone.users.length > 1 ? "draft" : "drafts"} with MTP now.` : ""}</span>
          <button type="button" class="icon-btn icon-btn--sm" aria-label="Dismiss" onClick=${() => { MS.gone = null; emit(); }}><${Icon} name="close" sm/></button></div>` : null}
      ${MS.err && !D ? html`<div class="card mon__wait">${MS.err}</div>`
        : !D ? html`<div class="card mon__wait">Reading the models…</div>`
        : !D.models.length ? html`<div class="card mon__wait">No model is set up in this folder yet. The setup writes one: <code>./saguaro.sh --setup</code> (Windows: <code>START-SAGUARO.bat --setup</code>)</div>`
        : D.models.map((m) => html`<${Card} m=${m} key=${m.file}/>`)}
      ${D ? html`<${Leftovers} L=${D.leftovers}/>` : null}
      ${D && D.models.length ? html`<p class="mdl-foot"><${Icon} name="info" sm/><span>${D.restarts
        ? "Switching, or saving the running model's engine settings, starts Saguaro again through its start script, as a port change does. Each model keeps its own chat settings."
        : "This server was not started by saguaro.sh or START-SAGUARO.bat, so it cannot start again by itself: a switch or new settings apply from Saguaro's next start."}</span></p>` : null}`}
    </div></div>
    ${MS.del ? html`<${DeleteDialog} key=${MS.del.m.file}/>` : null}
  </main>`;
}
