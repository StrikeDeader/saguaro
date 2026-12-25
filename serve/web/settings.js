// serve/web/settings.js - the Settings dialog: General, Model (the context size and the port: each a restart), Network
// (the client networks the server answers, the low-priority idle grace), Savings
// (the API prices the sidebar's Saved counts with), Chat defaults (sampling, thinking, shared with other apps), Instructions, Tools (MCP), Connect your tools, Data, About and
// updates.  A change applies at once; the two that restart the model ask first.
import {html, useEffect, useRef, useState} from "./preact.js";
import {MOD, api, ctxfmt, fmt, gb, isPhone, modelLabel, store} from "./lib.js";
import {DEFAULTS, LEVELS, P, PENALTIES, PRESETS, S, confirmDialog, copyText, emit, presetOf, resetPrefs, savePrefs, schemeChoice, setScheme, setTheme,
        themeChoice, thinkTitles, toast} from "./state.js";
import {usd} from "./sidebar.js";
import {allowError, confirmContext, confirmPort, ctxEstimate, ctxHint, ctxStops, ctxYarn, fetchReport, idleError, loadCtxInfo, loadMcp, loadNetInfo, loadPortInfo, loadShared,
        budgetError, loadThinkBudget, saveAllow, saveIdleGrace, saveThinkBudget, loadTime, loadUpdate, saveShared, startUpdate, syncShared,
        unloaded, whenHealth} from "./server.js";
import {chatInstructions, clearBrowser, estimateTokens, updateCtxMeter} from "./chats.js";
import {codeBlock, onCodeClick} from "./md.js";
import {TurboButton, TurboLive, loadTurboLive} from "./turbo.js";
import {Quality} from "./quality.js";
import {CtxSlider, Icon, Kbd, ModelLogo, Seg, Switch, trapTab} from "./ui.js";

const SECTIONS = [
  {id: "general", label: "General", icon: "settings"},
  {id: "model", label: "Model", icon: "cpu"},
  {id: "quality", label: "Speed and accuracy", icon: "gauge"},
  {id: "network", label: "Network", icon: "globe"},
  {id: "savings", label: "Savings", icon: "dollar"},
  {id: "chat", label: "Chat defaults", icon: "gauge"},
  {id: "instr", label: "Instructions", icon: "edit"},
  {id: "tools", label: "Tools", icon: "tool"},
  {id: "connect", label: "Connect your tools", icon: "link"},
  {id: "data", label: "Data", icon: "disk"},
  {id: "about", label: "About and updates", icon: "info"},
];

const Row = ({label, sub, children, htmlFor, cls = ""}) => html`<div class=${`set-row ${cls}`}>
  <span class="set-row__text">${htmlFor ? html`<label for=${htmlFor}>${label}</label>` : html`<span class="set-row__label">${label}</span>`}
    ${sub ? html`<span class="set-row__sub">${sub}</span>` : null}</span>
  <span class="set-row__ctl">${children}</span></div>`;

// behind llama-swap, with the model off the card (unloaded()), every request under /upstream/ loads it - so the rows
// whose figures live on the server say what stands in for them until the model is back on its own
const UNLOADED = "unloaded - the next message loads it";

// the engines by their INFO engine_kind
const ENGINES = {"glm-fast": "GLM fast path", ds4: "DeepSeek-V4.1 (maya-ds4)", mm3: "MiniMax-M3.1 (maya-mm3)",
                 ik2: "Inkling 2 (saguaro-ik2)", hy4: "Hy4-Flash (saguaro-hy4)", qfn: "saguaro-qfn"};

// ------------------------------------------------------------------ General
function General() {
  const keys = [["Send", "Enter"], ["New line", "Shift Enter"], ["New chat", `${MOD} Shift O`], ["Search chats", `${MOD} K`],
                ["Stop the answer", "Esc"], ["Settings", `${MOD} ,`], ["Show or hide the sidebar", `${MOD} Shift S`]];
  return html`<h3>General</h3>
    <${Row} label="Theme" sub="System follows your computer's light or dark setting.">
      <${Seg} label="Theme" value=${themeChoice()} onChange=${setTheme}
        options=${[{id: "system", label: "System"}, {id: "dark", label: "Dark"}, {id: "light", label: "Light"}]}/><//>
    <${Row} label="Colours" sub="Default: desert - sand and adobe with saguaro green, a sunset orange beside it. Violet: the earlier violet-tinted surfaces and glow.">
      <${Seg} label="Colours" value=${schemeChoice()} onChange=${setScheme}
        options=${[{id: "default", label: "Default"}, {id: "violet", label: "Violet"}]}/><//>
    <${Row} label="Show thinking as it's written" sub="It folds away into “Thought for …” once the answer starts.">
      <${Switch} label="Show thinking as it's written" on=${P.show} onChange=${(v) => savePrefs({show: v})}/><//>
    ${isPhone() ? null   /* (a phone: Enter is a new line and there are no shortcuts to list) */
      : html`<div class="set-block"><span class="set-row__label">Keyboard shortcuts</span>
      <div class="keys">${keys.map(([w, k]) => html`<span class="keys__row"><span>${w}</span><${Kbd} k=${k}/></span>`)}</div></div>`}`;
}

// RAM for Saguaro (1.3.4): the running model's menu, as the setup kept it in its config (the Models page's Engine
// settings show the same row); a pick is saved into the config and applies when the model loads next
const gbOf = (c) => `${Math.abs(c - Math.round(c)) < 0.05 ? Math.round(c) : c.toFixed(1)} GB`;
function RamBudget() {
  const [m, setM] = useState(null), [pick, setPick] = useState(null), [msg, setMsg] = useState(""), [busy, setBusy] = useState(false);
  useEffect(() => {
    api("api/models").then((d) => setM(((d && d.models) || []).find((x) => x.running && x.ram_budget) || false)).catch(() => setM(false));
  }, []);
  if (!m) return null;
  const rb = m.ram_budget, cur = Number(m.settings.ram_budget), v = pick != null ? pick : cur;
  const i = rb.choices.findIndex((c) => Math.abs(c - v) < 0.05);
  const save = async () => {
    setBusy(true);
    try {
      const out = await api("api/models/settings", {method: "POST", body: {file: m.file, settings: {ram_budget: v}}});
      setMsg(out.restarts ? "Saved: Saguaro loads the model again with it after the answer being written."
        : "Saved: it applies when the model loads next (its next start).");
      setM({...m, settings: {...m.settings, ram_budget: v}});
      setPick(null);
    } catch (e) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  };
  return html`<${Row} label="RAM for Saguaro" sub=${`How much of this computer's ${gbOf(rb.ram_gib)} of memory the model may use; the rest stays free for your other apps, and what does not fit is read from the SSD.`}>
      <${Seg} label="RAM for Saguaro" value=${i >= 0 ? rb.choices[i] : null} options=${rb.choices.map((c) => ({id: c, label: gbOf(c)}))}
        onChange=${(x) => { setPick(x); setMsg(""); }}/><//>
    ${i >= 0 ? html`<p class="set-note">${rb.labels[i]}</p>` : null}
    ${Math.abs(v - cur) > 0.05 ? html`<div class="callout callout--warn"><span>Applies when the model loads next: saving it loads the model again (${loadTime()}) where Saguaro's start script runs it.</span>
      <button type="button" class="btn btn--primary btn--sm" disabled=${busy} onClick=${save}>${busy ? "Saving…" : `Use ${gbOf(v)}`}</button></div>`
      : msg ? html`<p class="set-note">${msg}</p>` : null}`;
}

// ------------------------------------------------------------------ Model: the context size and the port
function Model() {
  const c = S.ctxInfo, stops = ctxStops(), h = S.health, eng = (S.metrics && S.metrics.engine) || {};
  const [ctx, setCtx] = useState(null), [port, setPort] = useState("");
  useEffect(() => { if (S.portInfo) setPort(String(S.portInfo.port)); }, [S.portInfo && S.portInfo.port]);
  const v = ctx != null && stops[ctx] ? stops[ctx] : c && c.context;
  const changed = c && v !== c.context && !S.reload;
  const e = c ? ctxEstimate(v) : null;
  // (the same line as the Models page's slider: the engine's measurement; a streamed cache: the engine's own bytes a token in RAM)
  const glmWin = eng.engine_kind === "glm-fast" && c && +c.kv_resident > 0 ? +c.kv_resident : 0;
  const est = (S.reload ? `Reloading with a ${ctxfmt(S.reload.to)} context…`
    : ctxHint(v, {live: true, now: c && c.context, win: glmWin, whole: true, ram: glmWin ? +c.kv_bytes_token || 0 : 0}))
    + (ctxYarn(v, c) ? ` · ${ctxYarn(v, c)}.` : "");   // (past the trained context: the elastic YaRN extension)
  const warns = [];
  if (c && changed) {
    const tested = c.tested || 262144;   // (the largest context run end to end on this engine)
    if (v > tested) warns.push(`Beyond ${ctxfmt(tested)} is untested on this engine.`);
    if (e && e.vram && e.gb > e.vram * 0.6) warns.push("That leaves little GPU memory for experts: answers get much slower, and it may not start (the current size then comes back).");
    // (8 GB kept for the system: the pinned cache comes out of the RAM the experts not in VRAM use)
    if (e && e.ram && e.free != null && e.delta > e.free - 8) warns.push("That takes more RAM than is free now: fewer experts stay in RAM (answers slower), and it may not start (the current size then comes back).");
    warns.push(`Reloading takes ${loadTime()}; your chats stay, and other apps are asked to try again meanwhile.`);
  }
  const pi = S.portInfo, pv = /^\d+$/.test(port.trim()) ? +port.trim() : null;
  const portChanged = pi && pv != null && pv !== pi.port;
  const reload = async () => {
    const tokens = S.ctx.tokens != null ? S.ctx.tokens : estimateTokens(S.current.messages);
    if (await confirmContext(v, tokens)) setCtx(null);
  };
  return html`<h3>Model</h3>
    <div class="model-card"><${ModelLogo} model=${h.model} size=${36}/>
      <span><b>${modelLabel(h, {compact: true})}</b>${h.model ? html`<span>API id: ${h.model}
        <button type="button" class="btn btn--ghost btn--sm" onClick=${() => copyText(h.model)}><${Icon} name="copy" sm/>Copy</button></span>` : null}</span></div>
    ${h.supervisor ? html`<p class="set-note">This server runs under ${h.supervisor}: it starts, stops and switches the models,
      and their context sizes, ports and engine settings are its configuration. Pick another model by its id in your app.</p>`
    : c ? html`<div class="set-block">
      <${CtxSlider} id="set-ctx" value=${v} now=${c.context} stops=${stops} disabled=${!!S.reload} hint=${est}
        onChange=${(n) => setCtx(stops.indexOf(n))}/>
      ${changed ? html`<div class="callout callout--warn"><span>${warns.join(" ")}</span>
        <button type="button" class="btn btn--primary btn--sm" onClick=${reload}>Reload with ${ctxfmt(v)}</button></div>` : null}
    </div>` : html`<p class="set-note">${S.conn === "key"
      ? "API key needed: paste it under Settings › Connect your tools."
      : unloaded() ? UNLOADED
      : "This server does not say its context range, so it can't be changed from here."}</p>`}
    ${!h.supervisor && pi && pi.port && pi.saved ? html`
      <${Row} label="Port" htmlFor="set-port" sub="Where this page and the API listen. A new port starts Saguaro again there, and this page follows.">
        <input id="set-port" class="input input--num" inputmode="numeric" value=${port} onInput=${(ev) => setPort(ev.target.value)}/><//>
      ${portChanged ? html`<div class="callout callout--warn">
        <span>${pv < 1024 || pv > 65535 ? "Use a number from 1024 to 65535."
          : pi.restarts ? `Saguaro starts again on port ${pv} (${loadTime()}). Apps that use the API need the new address too.`
                        : `Saved for the next start: this server was not started by Saguaro's start script, so it stays on ${pi.port} until then.`}</span>
        ${pv >= 1024 && pv <= 65535 ? html`<button type="button" class="btn btn--primary btn--sm" onClick=${() => confirmPort(pv)}>Move to ${pv}</button>` : null}
      </div>` : null}` : null}
    ${!h.supervisor ? html`<${RamBudget}/>` : null}`;
}

// ------------------------------------------------------------------ Network: the allow list and the low-priority idle grace
// ("allow" and SAGUARO_PRIORITY_IDLE_S, serve/server.py).  Both are followed at once - the server checks every
// connection as it arrives, and the queue re-reads the grace on each grant check - so nothing here needs a restart.
export function Network() {   // (exported for serve/test_dashboard.py: it walks the section, as the Tools rows are)
  const n = S.netInfo;
  const [allow, setAllow] = useState(null), [idle, setIdle] = useState(null);
  useEffect(() => { setAllow(null); setIdle(null); }, [n && JSON.stringify(n)]);
  if (S.health.supervisor) return html`<h3>Network</h3>
    <p class="set-note">This server runs under ${S.health.supervisor}: which networks it answers and how its queue
      favours the low-priority requests are its configuration, not this page's. Behind a proxy on this PC every
      client arrives as this PC - filter there.</p>`;
  if (!n) return html`<h3>Network</h3>
    <p class="set-note">${unloaded() ? UNLOADED : "Reading the server's network settings…"}</p>`;
  if (!n.saved) return html`<h3>Network</h3>
    <div class="set-block"><span class="set-row__label">Answer only these networks</span>
      <span class="set-row__sub">${n.allow.length ? n.allow.join(", ") : "Every client the listening address reaches"}.
        Nothing to save here: this server runs without a config - start it with --allow or SAGUARO_ALLOW to set it.</span></div>
    <div class="set-block"><span class="set-row__label">Low-priority idle grace</span>
      <span class="set-row__sub">${n.idle_s} s. Nothing to save here: start the server with SAGUARO_PRIORITY_IDLE_S to change it.</span></div>`;
  const cur = n.allow.join(", "), text = allow != null ? allow : cur;
  const aChanged = text.trim() !== cur, aBad = aChanged ? allowError(text) : "";
  const iCur = String(n.idle_s), iText = idle != null ? idle : iCur, iChanged = iText.trim() !== iCur;
  const iBad = iChanged ? idleError(iText) : "";
  return html`<h3>Network</h3>
    <div class="set-block">
      <label class="field"><span class="field__label">Answer only these networks</span>
        <span class="set-row__sub">The client networks the server answers, e.g. "192.168.40.0/22" or "10.0.0.5" - several
          separated by commas, a bare address is one host. Anyone else is closed before a byte is read. This PC is always
          answered, so this cannot lock you out, and new connections follow a change right away - no restart; the list is
          saved in the run config. Empty: every client the listening address reaches.</span>
        <span class="set-row__ctl"><input id="set-allow" class="input input--key" value=${text} placeholder="everyone" spellcheck="false"
          aria-label="The networks the server answers" aria-invalid=${aChanged && aBad ? "true" : "false"}
          onInput=${(e) => setAllow(e.target.value)}
          onKeyDown=${(e) => { if (e.key === "Enter" && aChanged && !aBad) saveAllow(text); }}/>
        ${aChanged && !aBad ? html`<button type="button" class="btn btn--primary btn--sm" onClick=${() => saveAllow(text)}>Save</button>` : null}</span></label>
      ${aChanged && aBad ? html`<span class="set-row__sub" role="alert">${aBad}</span>` : null}</div>
    <div class="set-block">
      <label class="field"><span class="field__label">Low-priority idle grace</span>
        <span class="set-row__sub">Seconds the model stays reserved for ordinary requests after an answer ends: a
          low-priority request starts, or resumes after a pause, only past that idle time (0 = no grace). It applies at
          once and is saved in the run config; the default is 5 s.</span>
        <span class="set-row__ctl"><input id="set-idle" class="input input--num" inputmode="decimal" value=${iText}
          aria-label="Low-priority idle grace in seconds" aria-invalid=${iChanged && iBad ? "true" : "false"}
          onInput=${(e) => setIdle(e.target.value)}
          onKeyDown=${(e) => { if (e.key === "Enter" && iChanged && !iBad) saveIdleGrace(iText); }}/>
        ${iChanged && !iBad ? html`<button type="button" class="btn btn--primary btn--sm" onClick=${() => saveIdleGrace(iText)}>Save</button>` : null}</span></label>
      ${iChanged && iBad ? html`<span class="set-row__sub" role="alert">${iBad}</span>` : null}</div>`;
}

// ------------------------------------------------------------------ Thinking budget (the model's run config; applies at once)
function ThinkBudget() {
  const tb = S.thinkBudget, [text, setText] = useState("");
  useEffect(() => { if (tb) setText(String(tb.budget)); }, [tb && tb.budget]);
  if (!tb || !tb.supported) return null;
  const bad = budgetError(text), changed = text.trim() !== String(tb.budget);
  return html`<div class="set-block">
    <label class="field"><span class="field__label">Thinking budget</span>
      <span class="set-row__sub">Tokens, 0 = no limit. Thinking stops at this many tokens and the answer starts.${tb.saved ? "" : " Not saved: this server runs without a config."}</span>
      <span class="set-row__ctl"><input id="set-think-budget" class="input input--num" inputmode="numeric" value=${text}
        aria-invalid=${changed && bad ? "true" : "false"} aria-label="Thinking budget in tokens"
        onInput=${(e) => setText(e.target.value.replace(/\D/g, ""))}
        onKeyDown=${(e) => { if (e.key === "Enter" && changed && !bad) saveThinkBudget(text); }}/>
      ${changed ? html`<button type="button" class="btn btn--primary btn--sm" disabled=${!!bad} onClick=${() => saveThinkBudget(text)}>Save</button>` : null}</span></label>
    ${changed && bad ? html`<span class="set-row__sub" role="alert">${bad}</span>` : null}</div>`;
}

// ------------------------------------------------------------------ Chat defaults (sampling)
function ChatDefaults() {
  const t = +P.temperature, greedy = t === 0, preset = presetOf(P);
  const titles = thinkTitles();
  const set = (patch) => { savePrefs(patch); syncShared(); };
  // the running model's recommended values (its run config: the model card's) say so
  const isDefault = (k) => !greedy && Math.abs(+P[k] - (+DEFAULTS[k] || 0)) < 1e-9;
  const sliders = [
    {k: "temperature", label: "Temperature", hint: "0 always picks the likeliest word", min: 0, max: 1.5, step: 0.05,
     shown: greedy ? "0 · exact" : t.toFixed(2)},
    {k: "top_p", label: "Top-p", hint: "keeps the likeliest words", min: 0.05, max: 1, step: 0.05, shown: (+P.top_p).toFixed(2), off: greedy},
    {k: "top_k", label: "Top-k", hint: "0 is off", min: 0, max: 64, step: 1, shown: +P.top_k > 0 ? String(P.top_k) : "off", off: greedy},
    {k: "min_p", label: "Min-p", hint: "drops far less likely words", min: 0, max: 0.5, step: 0.01,
     shown: +P.min_p > 0 ? (+P.min_p).toFixed(2) : "off", off: greedy},
  ];
  const share = async (on) => {
    try {
      await saveShared(on);
      toast("success", on ? "Shared with other apps" : "Not shared any more",
            on ? "API clients use these settings from their next request." : "Other apps use their own settings again.");
    } catch (e) { toast("error", "Not saved for other apps", e.message, 6000); }
  };
  const names = {reasoning_effort: "thinking", temperature: "temperature", top_p: "top-p", top_k: "top-k", min_p: "min-p", seed: "seed", max_tokens: "max tokens",
                 repetition_penalty: "repetition penalty", frequency_penalty: "frequency penalty", presence_penalty: "presence penalty"};
  const sharedNow = S.shared.on && S.shared.now && Object.keys(S.shared.now).length
    ? "API clients get now: " + Object.entries(S.shared.now).map(([k, v]) => `${names[k] || k} ${v}`).join(", ")
    : "API clients get them for anything they don't set themselves.";
  useEffect(() => { loadTurboLive(); return unloaded() ? whenHealth(loadTurboLive) : undefined; }, []);
  return html`<div class="set-head"><h3>Chat defaults</h3><${TurboButton}/></div>
    <${TurboLive}/>
    <p class="set-intro">How ${modelLabel(S.health).name} writes new answers. Each model keeps its own.</p>
    <${Row} label="Presets"><${Seg} label="Presets" value=${preset} onChange=${(id) => set(PRESETS[id])}
      options=${[{id: "precise", label: "Precise", title: "Temperature 0: the same question gives the same answer"},
                 {id: "balanced", label: "Balanced", title: "Temperature 0.6, top-p 0.95, top-k 20"},
                 {id: "creative", label: "Creative", title: "Temperature 1.0, top-p 0.95, min-p 0.05"}]}/><//>
    <${Row} label="Thinking" sub="The level a new chat starts with. A chat changes its own with the speedometer in the message box.">
      <${Seg} label="Thinking" value=${P.thinking} cls=${LEVELS.length > 4 ? "seg--many" : ""} onChange=${(id) => {
        set({thinking: id});
        if (S.current && !S.current.messages.length) S.current.thinking = id;   // (the new chat on screen starts there too)
      }}
        options=${LEVELS.map((l) => ({id: l.id, label: l.name, title: titles[l.id]}))}/><//>
    ${sliders.map((r) => html`<div class="set-slider">
      <label for=${`set-${r.k}`}><span>${r.label}</span><span class="set-row__sub">${r.hint}${isDefault(r.k) ? " · the model's default" : ""}</span></label>
      <input id=${`set-${r.k}`} type="range" class="range" min=${r.min} max=${r.max} step=${r.step} value=${P[r.k]} disabled=${r.off}
        onInput=${(e) => set({[r.k]: +e.target.value})}/>
      <b class="num">${r.shown}</b></div>`)}
    <div class="set-pair">
      <label class="field"><span class="field__label">Max tokens</span>
        <input class="input" inputmode="numeric" placeholder="Until done" value=${P.max}
          onInput=${(e) => set({max: e.target.value.replace(/\D/g, "")})}/></label>
      <label class="field"><span class="field__label">Seed</span>
        <input class="input" inputmode="numeric" placeholder="Random" value=${P.seed}
          onInput=${(e) => set({seed: e.target.value.replace(/\D/g, "")})}/></label>
    </div>
    <${ThinkBudget}/>
    <p class="set-row__sub">Penalties: none by default (no model has any as a standard). Set one to discourage repeats.</p>
    <div class="set-pair set-pair--3">
      ${[["repetition_penalty", "Repetition", "1.0 off, e.g. 1.1"], ["frequency_penalty", "Frequency", "0 off, e.g. 0.3"],
         ["presence_penalty", "Presence", "0 off, e.g. 0.3"]].map(([k, label, ph]) => html`<label class="field"><span class="field__label">${label}</span>
        <input class="input" inputmode="decimal" placeholder=${ph} value=${P[k]} aria-label=${`${label} penalty`}
          onInput=${(e) => set({[k]: e.target.value.replace(/[^\d.]/g, "")})}/></label>`)}
    </div>
    <${Row} label="Use these for other apps too" sub=${sharedNow}>
      <${Switch} label="Use these for other apps too" on=${S.shared.on} onChange=${share}/><//>
    <div class="set-foot"><button type="button" class="btn btn--secondary btn--sm" onClick=${() => {
      resetPrefs(["thinking", "temperature", "top_p", "top_k", "min_p", "max", "seed", ...PENALTIES]);   // (the model's own again)
      syncShared();
      toast("success", "Back to the defaults", "The model's recommended settings.");
    }}>Reset to the defaults</button></div>`;
}

// ------------------------------------------------------------------ Instructions
function Instructions() {
  const c = S.current;
  return html`<h3>Instructions</h3>
    <label for="set-instr" class="set-row__text"><span class="set-row__label">For new chats</span>
      <span class="set-row__sub">The model reads them before your first message. A chat can change its own from its ⋯ menu.</span></label>
    <textarea id="set-instr" class="input input--area" rows="8" placeholder="e.g. Answer briefly. Write code in TypeScript."
      value=${P.sys_default ? P.system : ""} onInput=${(e) => {
        savePrefs({system: e.target.value, sys_default: true});
        if (S.current && !S.current.messages.length) { S.current.system = e.target.value; updateCtxMeter(); }   // (the new chat on screen)
      }}></textarea>
    ${c && c.messages.length ? html`<div class="set-row">
      <span class="set-row__text"><span class="set-row__label">This chat</span>
        <span class="set-row__sub">${c.system && c.system.trim() ? `“${c.system.trim().slice(0, 90)}${c.system.trim().length > 90 ? "…" : ""}”` : "No instructions of its own."}</span></span>
      <span class="set-row__ctl"><button type="button" class="btn btn--secondary btn--sm" onClick=${() => chatInstructions(c)}>Edit</button></span></div>` : null}`;
}

// ------------------------------------------------------------------ Tools (MCP)
const MCP_STATE = {ready: ["ok", "Connected"], starting: ["info", "Starting"], failed: ["danger", "Failed"],
                   stopped: ["warn", "Stopped"], idle: ["muted", "Waiting"]};
export function Tools() {   // (exported for the dashboard's page tests, as the Turbo rows are)
  const servers = S.mcp.servers || [];
  const ready = servers.filter((s) => s.status === "ready" || s.status === "stopped");
  return html`<h3>Tools</h3>
    <${Row} label="Let the model use MCP tools" sub="They run on this machine with your rights, when the model decides to call them. Only this page's chat uses them.">
      <${Switch} label="Let the model use MCP tools" on=${P.mcp !== false} onChange=${(v) => savePrefs({mcp: v})}/><//>
    ${servers.length ? html`<div class="set-block">
      <span class="set-caption">Servers in the run config · ${fmt(S.mcp.tools)} tools · ${ready.length} of ${servers.length} connected</span>
      ${servers.map((s) => {
        const [tone, label] = MCP_STATE[s.status] || ["muted", s.status];
        const info = s.info && s.info.name ? ` · ${s.info.name}${s.info.version ? ` ${s.info.version}` : ""}` : "";
        return html`<div class="mcp">
          <div class="mcp__head"><span class=${`badge badge--${tone}`}><i class="badge__dot"></i>${label}</span>
            <b>${s.name}</b><span class="muted">${s.transport} · ${fmt(s.tools.length)} tools${info}</span></div>
          ${s.error ? html`<div class="msg-error">${s.error}</div>` : null}
          ${s.tools.length ? html`<div class="mcp__tools">${s.tools.map((t) => html`<span class="tag" title=${t.description || ""}>${t.tool}</span>`)}</div>` : null}
        </div>`;
      })}</div>`
    : html`<p class="set-note">${unloaded() ? UNLOADED
        : `No MCP servers are set up. Add them to the run config (“mcpServers”, as Claude Desktop writes them)
        or start Saguaro with --mcp-config, and their tools appear here.`}</p>`}`;
}

// ------------------------------------------------------------------ Connect your tools
function Connect() {
  const base = location.origin, model = S.health.model, key = !!S.health.api_key;
  const [tab, setTab] = useState("claude");
  const [apikey, setKey] = useState(store.get("apikey", ""));
  const auth = key ? "<your API key>" : "maya";
  const examples = {
    claude: ["Claude Code", `ANTHROPIC_BASE_URL=${base} ANTHROPIC_AUTH_TOKEN=${auth} claude`],
    openai: ["OpenAI apps and SDKs", `OPENAI_BASE_URL=${base}/v1\nOPENAI_API_KEY=${key ? "<your API key>" : "any-text"}\nmodel: ${model}`],
    curl: ["A first request", `curl ${base}/v1/chat/completions -H "Content-Type: application/json" ${key ? '-H "Authorization: Bearer <your API key>" ' : ""}\\\n  -d '{"model": "${model}", "messages": [{"role": "user", "content": "Hello!"}]}'`],
  };
  const addrs = [["OpenAI base URL", `${base}/v1`], ["Anthropic base URL", base], ["Model name", model]];
  return html`<h3>Connect your tools</h3>
    <p class="set-intro">Any OpenAI- or Anthropic-compatible app or coding agent works with these.</p>
    ${addrs.map(([k, v]) => html`<div class="addr"><span>${k}</span><code>${v}</code>
      <button type="button" class="icon-btn icon-btn--sm" aria-label=${`Copy the ${k}`} title="Copy" onClick=${() => copyText(v)}><${Icon} name="copy" sm/></button></div>`)}
    <${Row} label="API key" htmlFor="set-key" sub=${key ? "This server needs one. It is kept in this browser only." : "Only if the server was started with one. Kept in this browser only."}>
      <input id="set-key" class="input input--key" type="password" autocomplete="off" placeholder="Not needed" value=${apikey}
        onInput=${(e) => { setKey(e.target.value); store.set("apikey", e.target.value.trim()); }}
        onChange=${() => toast("success", "API key saved", "Kept in this browser only.")}/><//>
    <div class="set-block">
      <div class="tabs" role="tablist" aria-label="Examples">${Object.entries(examples).map(([id, [label]]) => html`
        <button type="button" role="tab" aria-selected=${String(tab === id)} class="tabs__tab" onClick=${() => setTab(id)}>${label}</button>`)}</div>
      <div onClick=${onCodeClick} dangerouslySetInnerHTML=${{__html: codeBlock("bash", examples[tab][1])}}></div>
    </div>`;
}

// ------------------------------------------------------------------ Data
function Data() {
  const n = S.chats.length;
  return html`<h3>Data</h3>
    <p class="set-intro">Chats, images and attached files are kept in this browser only (${fmt(n)} chat${n === 1 ? "" : "s"} now). The server keeps none of them.</p>
    <${Row} label="Clear chats and settings" sub="Every chat and folder, these settings and the API key in this browser. The model, its files and the server's own settings are not touched.">
      <button type="button" class="btn btn--danger" onClick=${clearBrowser}>Clear</button><//>`;
}

// ------------------------------------------------------------------ Savings: the API prices the sidebar's Saved counts with
// (serve/savings.py: OpenRouter's own list fetched once a day when the switch below is on, else the shipped table
// of data/api-prices.json, else the built-ins - and over all of them the ones set here; the file keeps tokens,
// so a change counts every total again)
const PRICE_FIELDS = [["input", "Input"], ["cached", "Cached input"], ["output", "Output"]];
const PRICES_FROM = {openrouter: "OpenRouter's prices", "built-in": "Saguaro's built-in prices"};
const priceMonth = (a) => (/^\d{4}-\d{2}$/.test(a || "") ? new Date(`${a}-01T00:00:00`).toLocaleDateString([], {month: "short", year: "numeric"}) : "");
const pricesNote = (s) => (s.from === "openrouter" ? `Prices: OpenRouter, ${s.date}.`
  : `Prices: built-in prices${s.release ? `, Saguaro ${s.release}` : ""}${s.as_of ? ` (the shipped table as of ${priceMonth(s.as_of)})` : ""}.`);
const priceShow = (k, v) => (v == null ? "" : k !== "peak" && Number.isInteger(Math.round(v * 1e6) / 1e4) ? v.toFixed(2) : String(v));   // ($0.50)
const priceText = (x) => Object.fromEntries(["input", "cached", "output", "peak"].map((k) => [k, priceShow(k, x[k])]));
const priceNum = (v) => (/^\s*(\d+\.?\d*|\.\d+)\s*$/.test(v) ? Number(v) : NaN);
function PriceCard({p, src, onSaved}) {
  const [d, setD] = useState(priceText(p));
  useEffect(() => setD(priceText(p)), [JSON.stringify(p)]);
  const def = p.default, peak = !!(def && def.peak);
  const from = (src && PRICES_FROM[src.from]) || "Saguaro's built-in prices";
  const keys = PRICE_FIELDS.map(([k]) => k).concat(peak ? ["peak"] : []);
  const bad = keys.filter((k) => Number.isNaN(priceNum(d[k])) || (k === "peak" && (priceNum(d[k]) < 1 || priceNum(d[k]) > 10)));
  const now = priceText(p), dirty = keys.some((k) => d[k].trim() !== now[k]);
  const save = async (price) => {
    try {
      onSaved(await api("api/savings/prices", {method: "POST", body: {model: p.model, price}}));
      toast("success", "Prices saved", `${modelLabel(p, {compact: true})}: every total is counted again with them.`);
    } catch (e) { toast("error", "Not saved", e.message, 6000); }
  };
  const id = `price-${p.model.replace(/[^a-z0-9]/gi, "-")}`;
  return html`<section class="price" aria-label=${`${modelLabel(p, {compact: true})}'s prices`}>
    <div class="price__head"><${ModelLogo} model=${p.model} size=${32}/>
      <span><b>${modelLabel(p, {compact: true})}</b><span>${p.custom ? `Your prices (not ${def ? def.api : "any API"}'s)`
        : def ? `${def.api}'s prices: ${from}${src && src.as_of ? ` (as of ${priceMonth(src.as_of)})` : ""}`
        : "No API price yet: give it one to count what it saves"}</span></span>
      ${p.running ? html`<span class="pill pill--accent">Running</span>` : null}</div>
    <div class="price__grid">
      ${PRICE_FIELDS.map(([k, label]) => html`<label class="field" for=${`${id}-${k}`}><span class="field__label">${label}</span>
        <span class="price__in"><span aria-hidden="true">$</span><input id=${`${id}-${k}`} class=${`input input--num${bad.includes(k) && d[k] !== "" ? " is-bad" : ""}`}
          inputmode="decimal" value=${d[k]} placeholder=${def ? priceShow(k, def[k]) : "0.00"} onInput=${(e) => setD({...d, [k]: e.target.value})}/></span></label>`)}
      ${peak ? html`<label class="field" for=${`${id}-peak`}><span class="field__label">Peak hours</span>
        <span class="price__in"><span aria-hidden="true">×</span><input id=${`${id}-peak`} class=${`input input--num${bad.includes("peak") && d.peak !== "" ? " is-bad" : ""}`}
          inputmode="decimal" value=${d.peak} placeholder=${String(def.peak)} onInput=${(e) => setD({...d, peak: e.target.value})}/></span></label>` : null}
    </div>
    <div class="price__foot">
      <span>Dollars per 1M tokens${peak ? ". DeepSeek's peak hours, weekdays 01–04 and 06–10 UTC, cost this many times as much" : ""}.</span>
      ${p.custom && def ? html`<button type="button" class="btn btn--ghost btn--sm" onClick=${() => save(null)}>Use ${from}</button>` : null}
      ${dirty ? html`<button type="button" class="btn btn--secondary btn--sm" onClick=${() => setD(now)}>Cancel</button>` : null}
      <button type="button" class="btn btn--primary btn--sm" disabled=${!dirty || bad.length > 0}
        onClick=${() => save(Object.fromEntries(keys.map((k) => [k, priceNum(d[k])])))}>Save</button>
    </div>
  </section>`;
}
function Savings() {
  const [r, setR] = useState(null), [err, setErr] = useState("");
  const ask = () => { if (unloaded()) return; api("api/savings").then(setR).catch((e) => setErr(e.message)); };   // (off the card it would load the model)
  useEffect(() => { ask(); return unloaded() ? whenHealth(ask) : undefined; }, []);
  const setLive = async (on) => {
    try {
      setR(await api("api/savings/live", {method: "POST", body: {live: !!on}}));
      toast("success", on ? "Live prices on" : "Live prices off",
            on ? "Saguaro reads OpenRouter's public model list once a day; the request carries nothing about you."
               : "The built-in prices count; nothing leaves this box for prices.");
    } catch (e) { toast("error", "Not saved", e.message, 6000); }
  };
  const reset = async () => {
    if (!await confirmDialog("Start over from $0?", "<p>Every model's count of tokens and what they would have cost goes back to zero. The prices stay. This cannot be undone.</p>", "Start over", true)) return;
    try { setR(await api("api/savings/reset", {method: "POST", body: {}})); toast("success", "Started over", "Saguaro counts from $0 again."); }
    catch (e) { toast("error", "Not reset", e.message, 6000); }
  };
  const since = r && r.since ? new Date(r.since * 1000).toLocaleDateString([], {month: "short", day: "numeric"}) : "";
  // (F7: under a supervisor the run configs are its own, so the switch's choice is kept in this server's own savings
  //  file - the page says so where it shows the switch)
  const liveSub = "Sends no data about you: Saguaro reads openrouter.ai's public model list (no key) on a background thread, at most once a day, so the Saved line keeps up with what the APIs themselves charge. Off by default - with it off the built-in prices count and nothing leaves this box for prices."
    + (S.health.supervisor ? ` This server runs under ${S.health.supervisor}, which owns the run configs: the switch is kept in this server's own savings file and survives restarts.` : "");
  return html`<h3>Savings</h3>
    <p class="set-intro">The sidebar's Saved line: what each model's own API would have charged for the same tokens. Change a price when the API's changes, or give one to a model without it. Saguaro keeps the tokens, so every total is counted again with the new prices.</p>
    ${r && r.prices_source ? html`<p class="set-note">${pricesNote(r.prices_source)}</p>` : null}
    ${r && r.prices_source ? html`<${Row} label="Update API prices once a day from OpenRouter" sub=${liveSub}>
      <${Switch} on=${!!r.live} onChange=${setLive} label="Update API prices once a day from OpenRouter"/><//>` : null}
    ${err ? html`<p class="set-note">${err}</p>` : !r ? html`<p class="set-note">${unloaded() ? UNLOADED : "Reading the prices…"}</p>`
      : !(r.price_list || []).length ? html`<p class="set-note">Nothing is counted on this server: it runs without a model config.</p>`
      : html`<div class="prices">${r.price_list.map((p) => html`<${PriceCard} key=${p.model} p=${p} src=${r.prices_source} onSaved=${setR}/>`)}</div>
        <${Row} label="Start over from $0" sub=${`Every model's count of tokens: ${usd(r.usd)} saved${since ? ` since ${since}` : ""}. The prices stay.`}>
          <button type="button" class="btn btn--danger" onClick=${reset}>Start over</button><//>`}`;
}

// ------------------------------------------------------------------ About and updates
function UpdateCard() {
  const u = S.update, w = S.updateWatch;
  if (!w && (!u || !u.enabled)) return null;
  const latest = (u && u.latest) || {}, state = u && u.state;
  const when = u && u.checked ? new Date(u.checked * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"}) : "";
  const notes = latest.url ? html`<a class="btn btn--secondary btn--sm" href=${latest.url} target="_blank" rel="noopener">What's new</a>` : null;
  const again = (label) => html`<button type="button" class="btn btn--secondary btn--sm" onClick=${() => loadUpdate(true)}>${label}</button>`;
  let tone = "", icon = "info", title, text = "", how = "", acts = null;
  if (w || (state && state.state === "updating")) {
    const to = w ? w.to : state.to;
    tone = "accent"; icon = "download";
    title = `Updating to v${to}…`;
    text = w && w.down ? "Saguaro is starting again: it compiles what changed in the engine and loads the model (a few minutes; the terminal shows the progress). This page reloads when it is back."
                       : "Saguaro finishes the answer it is writing, then downloads the update.";
  } else if (state && state.state === "failed") {
    tone = "danger"; icon = "error";
    title = "The update did not happen";
    text = state.error || "";
    acts = html`${notes}${u.can_update ? html`<button type="button" class="btn btn--primary btn--sm" onClick=${startUpdate}>Try again</button>` : null}`;
  } else if (u.newer) {
    tone = "accent"; icon = "download";
    title = `Saguaro v${latest.version} is out`;
    text = latest.summary || "";
    if (!u.can_update) how = `Update by hand: ${u.by_hand}. This page can't, because ${u.blocker}.`;
    acts = html`${notes}${u.can_update ? html`<button type="button" class="btn btn--primary btn--sm" onClick=${startUpdate}>Update to v${latest.version}</button>` : null}`;
  } else if (u.error) {
    icon = "warning";
    title = "Couldn't check for updates";
    text = `${u.error}. Saguaro ${u.current_label || `v${u.current || "?"}`} is running.`;
    acts = again("Try again");
  } else if (u.no_releases) {
    icon = "info";
    title = "No releases yet";
    text = `No Saguaro releases have been published yet; ${u.current_label || `v${u.current || "?"}`} is the newest code you pulled.`;
    acts = again("Check again");
  } else if (u.latest) {
    tone = "ok"; icon = "check";
    title = "Up to date";
    text = `${u.current_label || `v${u.current}`} is the latest release. Checked on GitHub${when ? ` at ${when}` : ""}.`;
    acts = again("Check again");
  } else {
    title = "Checking for updates…";
  }
  return html`<div class=${`update${tone ? ` update--${tone}` : ""}`} aria-live="polite"><${Icon} name=${icon}/>
    <span class="update__text"><b>${title}</b>${text ? html`<span>${text}</span>` : null}${how ? html`<span class="update__how">${how}</span>` : null}</span>
    ${acts ? html`<span class="update__acts">${acts}</span>` : null}</div>`;
}
// "Tesla V100 + Tesla V100" (the server's list) -> "2 × Tesla V100"; mixed cards stay listed
function gpuNames(name, count) {
  const parts = String(name).split(" + ");
  if (parts.length > 1) {   // (each model once, with its count: "NVIDIA GeForce RTX 3090 + 8 × NVIDIA GeForce RTX 5060 Ti")
    const n = new Map();
    for (const p of parts) n.set(p, (n.get(p) || 0) + 1);
    return [...n].map(([p, k]) => (k > 1 ? `${k} × ${p}` : p)).join(" + ");
  }
  return count > 1 ? `${count} × ${name}` : name;
}
function facts() {
  const m = S.metrics || {}, eng = m.engine || {}, hw = m.hardware || {}, st = m.hardware_static || {}, storage = m.storage;
  // (1.2.1 item 11: only Saguaro's release fields - never an engine-blob field; eng.maya_version, the old metrics'
  //  name for this one, goes with them and an older server's health.version says the same thing)
  const ver = eng.saguaro_version || S.health.version;
  const kvPerTok = eng.kv_gb && eng.kv_ctx ? (eng.kv_gb * 1073741824) / eng.kv_ctx : null;
  let kv;
  if (eng.engine_kind === "glm-fast") {
    const k = eng.kv === "int8" ? "8-bit (INT8)" : "16-bit";
    kv = eng.kv_resident   // KV streaming (--kv-resident): the cache's VRAM is its window, not a cost per token
      ? `${k} attention cache, streamed: ${fmt(eng.kv_resident)} positions per layer in VRAM, the rest in RAM`
      : `${k} attention cache, in VRAM${kvPerTok ? ` (about ${fmt(kvPerTok / 1024)} KB a token, ${fmt(eng.kv_gb, 1)} GB at this size)` : ""}`;
  } else if (eng.engine_kind === "ik2") {   // (its INFO: kv=fp8|f16 - the full layers' cache, all in VRAM)
    kv = `${eng.kv === "fp8" ? "8-bit (FP8)" : "16-bit"}, all in VRAM (the layers without a window; the others keep 1,024 positions)`;
  } else {
    const k = (eng.engine_kind === "mm3"   // (MiniMax's: maya-mm3's KV formats)
      ? {bf16: "16-bit (BF16)", int8: "8-bit (INT8)", fp8: "8-bit (FP8)", fp4: "4-bit (FP4)", nvfp4: "4-bit (NVFP4)",
         mxfp4: "4-bit (MXFP4)", q4: "4-bit"}
      : {int8: "8-bit", q4_0: "4-bit (Hadamard-rotated)", fp16: "16-bit", bf16: "16-bit", f32: "32-bit",
         fp4: "4-bit FP4 as DeepSeek stores it (the recent-token window FP8)"})[eng.kv] || eng.kv;
    // (DeepSeek's engine says a window as long as its context: all of it in VRAM)
    const win = +eng.kv_resident > 0 && +eng.kv_resident < (eng.max_context || Infinity) ? +eng.kv_resident : 0;
    kv = k ? `${k}${win ? `, streamed: ${fmt(win)} positions per layer in VRAM, the rest in RAM` : ", all in VRAM"}` : null;
  }
  const gpus = hw.gpus || [];
  const link = (g) => `Gen${g.pcie_gen_max || g.pcie_gen || "?"}${g.pcie_width ? ` x${g.pcie_width}` : ""}`;
  const pcie = gpus.length > 1 ? (gpus.every((g) => link(g) === link(gpus[0])) ? `${link(gpus[0])} on all ${gpus.length} GPUs`
                                  : gpus.map((g) => `GPU ${g.index}: ${link(g)}`).join(" · "))
             : (hw.gpu_pcie_gen_max || hw.gpu_pcie_gen) ? `Gen${hw.gpu_pcie_gen_max || hw.gpu_pcie_gen}${hw.gpu_pcie_width ? ` x${hw.gpu_pcie_width}` : ""}` : null;
  return [
    ["Version", ver ? `Saguaro v${ver}` : null],
    ["Model", eng.model || S.health.model],
    ["Engine", eng.engine_kind ? (ENGINES[eng.engine_kind] || eng.engine_kind) : null],
    ["Context", eng.max_context ? `${fmt(eng.max_context)} tokens` : null],
    ["Trained for", eng.trained_context ? `up to ${fmt(eng.trained_context)} tokens` : null],
    ["KV cache", kv],
    // (saguaro-hy4: the experts in VRAM, the others computed on the CPU from RAM - none read from the SSD)
    ["Experts", eng.experts && eng.engine_kind === "hy4"
                ? `${fmt(eng.experts)} routed; ${+eng.vram_slots >= +eng.experts ? "all of them in VRAM"
                    : `${fmt(+eng.vram_slots || 0)} in VRAM, the others computed on the CPU from RAM`}`
                : eng.engine_kind === "ik2" ? (eng.path === "resident" || (!eng.path && +eng.gpus > 1) ? (+eng.gpus > 1 ? "all in VRAM, split across the GPUs" : "all in VRAM")
                    : "the most picked in VRAM, the rest in pinned RAM (fetched by the GPU or computed on the CPU)")
                : eng.experts ? `${fmt(eng.experts)} routed; room for ${fmt(eng.expert_slots || 0)} in VRAM` +
                 `${eng.ram_slots ? ` and ${fmt(eng.ram_slots)} in RAM` : ""}` +
                 `${+eng.expert_slots + (+eng.ram_slots || 0) >= +eng.experts ? "" : ", the rest read from the SSD"}` : null],
    ["Speculation", eng.engine_kind === "ik2" ? "off: the setup installs no drafter for Inkling 2"
                  : eng.engine_kind === "hy4" && !+eng.dspark && !+eng.mtp && !+eng.dfly2 ? "off: no drafter is packed (none was faster on Tesla T4s)"
                  : eng.engine_kind === "hy4" && +eng.dfly2 ? "DFly2: the model's small drafter proposes a few tokens, the full model checks them"
                  : eng.dspark != null && !(eng.engine_kind === "hy4" && +eng.mtp)
                  ? (+eng.dspark ? "DSpark: its drafter proposes a few tokens at a time, the full model checks them" +
                                  (m.tiers && m.tiers.now && m.tiers.now.drafts != null ? ` (${fmt(100 * m.tiers.now.drafts)}% of them kept in the last answer)` : "")
                                : "off (the config's --dspark, or no DSpark drafter in this pack)")
                  : eng.mtp == null ? null : +eng.mtp ? "MTP: the model's draft block proposes the next token, the full model checks it"
                  : "off (one GPU, or no draft block in this model file)"],
    ["Images", eng.images != null ? (eng.images ? "On" : "Off") : (S.health.images ? "On" : "Off")],
    ["GPU", st.gpu_name ? `${gpuNames(st.gpu_name, gpus.length)}${hw.gpu_mem_total ? ` · ${gb(hw.gpu_mem_total, 0)} GB` : ""}` : "not readable (NVML)"],
    ["PCIe", pcie],
    ["CPU", st.cpu_name ? `${st.cpu_name}${st.threads ? `, ${st.threads} threads` : ""}` : null],
    ["RAM", hw.ram_total ? `${gb(hw.ram_total, 0)} GB` : null],
    ["Model folder", storage ? `${storage.path} · ${gb(storage.free, 0)} GB free of ${gb(storage.total, 0)} GB` : null],
  ].filter((r) => r[1] != null && r[1] !== "");
}
export function About() {   // (exported for serve/test_dashboard.py: it walks the section, as the Tools rows are)
  const [log, setLog] = useState(null);
  const copy = async () => {
    try { await copyText(await fetchReport(), true); toast("success", "Report copied", "Paste it into a GitHub issue - read it first."); }
    catch (e) { toast("error", "No report", e.message, 5000); }
  };
  const show = async () => {
    if (log != null) { setLog(null); return; }
    try { setLog(await fetchReport()); } catch (e) { toast("error", "No report", e.message, 5000); }
  };
  return html`<h3>About and updates</h3>
    ${S.health && S.health.engine_stale ? html`<div class="update update--danger" aria-live="polite"><${Icon} name="warning"/>
      <span class="update__text"><b>The engine is stale</b><span>${S.health.engine_stale}</span></span></div>` : null}
    ${S.update && S.update.channel && S.update.channel.channel ? html`<p class="set-note">Channel:
      ${S.update.channel.channel === "release" ? `release ${S.update.channel.version || S.update.channel.ref}`
        : S.update.channel.channel === "beta" ? `beta ${S.update.channel.branch} - updates stay within it`
        : `commit ${S.update.channel.ref}`}</p>` : null}
    ${S.health.supervisor ? null : html`<${UpdateCard}/>`}
    <dl class="facts">${facts().map(([k, v]) => html`<dt>${k}</dt><dd>${v}</dd>`)}</dl>
    <div class="set-row set-row--top">
      <span class="set-row__text"><span class="set-row__label">Troubleshooting</span>
        <span class="set-row__sub">A report for a GitHub issue: the versions, this PC, the engine's settings and the telling lines of its log, never the API key. Read it before you share it.</span></span>
      <span class="set-row__ctl set-row__ctl--two"><button type="button" class="btn btn--secondary btn--sm" onClick=${show}>${log != null ? "Hide" : "Show engine log"}</button>
        <button type="button" class="btn btn--primary btn--sm" onClick=${copy}><${Icon} name="report" sm/>Copy report</button></span></div>
    ${log != null ? html`<pre class="report">${log}</pre>` : null}`;
}

// ------------------------------------------------------------------ the dialog
const BODIES = {general: General, model: Model, quality: Quality, network: Network, savings: Savings, chat: ChatDefaults, instr: Instructions, tools: Tools, connect: Connect, data: Data, about: About};

// the dialog's seven asks of the server.  Behind llama-swap each one is an upstream request that loads the model, so every
// loader refuses while the gate is closed (server.js) - opening Settings over an unloaded model then asks nothing, and
// the rows say "unloaded - the next message loads it"; the browser's own settings show all along.
export function loadSettingsRows() {
  loadShared(); loadMcp(); loadCtxInfo(); loadPortInfo(); loadNetInfo(); loadThinkBudget(); loadUpdate();
}

export function SettingsDialog() {
  const box = useRef(null), body = useRef(null);
  const sec = BODIES[S.settings] ? S.settings : "general";
  useEffect(() => {
    loadSettingsRows();                          // (each guarded: while unloaded the gate asked /running, nothing else)
    const later = unloaded() ? whenHealth(loadSettingsRows) : null;   // (the gate opens while the dialog stands open:
                                                                     //  its rows load as the model's facts do)
    const ret = document.activeElement;
    setTimeout(() => { const b = box.current && box.current.querySelector(".set-nav [aria-current=page]"); if (b) b.focus(); }, 0);
    return () => { if (later) later(); if (ret && ret.focus && document.contains(ret)) ret.focus(); };
  }, []);
  useEffect(() => { if (body.current) body.current.scrollTop = 0; }, [sec]);
  const close = () => { S.settings = null; emit(); };
  const keys = (e) => {
    if (e.key === "Tab") trapTab(e, box.current);
    else if (e.key === "Escape" && !e.defaultPrevented) { e.stopPropagation(); close(); }
  };
  const Body = BODIES[sec];
  const newer = S.update && S.update.newer && !S.updateWatch;
  return html`<div class="dialog-scrim" onPointerDown=${(e) => { if (e.target === e.currentTarget) close(); }}>
    <div ref=${box} class="dialog settings" role="dialog" aria-modal="true" aria-labelledby="settings-title" onKeyDown=${keys}>
      <div class="dialog__head"><h2 id="settings-title">Settings</h2>
        <button type="button" class="icon-btn" aria-label="Close" onClick=${close}><${Icon} name="close"/></button></div>
      <div class="settings__main">
        <nav class="set-nav" aria-label="Settings sections">${SECTIONS.map((s) => html`
          <button type="button" class="nav-item" aria-current=${s.id === sec ? "page" : undefined}
            onClick=${() => { S.settings = s.id; emit(); }}><${Icon} name=${s.icon}/><span>${s.label}</span>
            ${s.id === "about" && newer ? html`<i class="nav-item__dot" title="A new version is available"></i>` : null}</button>`)}</nav>
        <div class="set-body" ref=${body}><${Body}/></div>
      </div>
    </div></div>`;
}
