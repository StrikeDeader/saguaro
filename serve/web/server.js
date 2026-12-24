// serve/web/server.js - what the page asks the server: its health (the model, its defaults), the live metrics every
// second, the MCP servers, the context size and port (each a restart), the network (the allow list and the low-
// priority idle grace, both followed at once), the update, the shared settings and the report.
import {api, ctxfmt, esc, fmt, headers, modelLabel} from "./lib.js";
import {DEFAULTS, P, PENALTIES, S, THINKING, confirmDialog, emit, loadPrefs, modelId, newModelCheck, setFamily, toast} from "./state.js";

// ------------------------------------------------------------------ health: the model and its recommended settings
// whenHealth's subscribers: the meter (app.js) and, while the Settings dialog stands open over a closed gate, its rows.
// A subscription returns its own removal.
const healthHooks = [];
export const whenHealth = (f) => { healthHooks.push(f);
                                   return () => { const i = healthHooks.indexOf(f); if (i >= 0) healthHooks.splice(i, 1); }; };
export async function loadHealth() {
  // (a hidden tab asks nothing - but it remembers: seen again, it makes this health up, or a gate closed behind
  //  llama-swap would never learn to open again and the model's facts would never load; a closed gate stays closed)
  if (document.hidden) { healthWait = true; return; }
  if (unloaded()) return;                      // (behind llama-swap /health would load the model: poll re-arms it)
  try {
    return await applyHealth(await (await fetch("health")).json());
  } catch (e) {
    if (document.hidden) healthWait = true;                      // (a hidden tab stops the retries; seen again, it resumes)
    else setTimeout(loadHealth, 2000);
  }
}
// what a read /health does to the page: the model and its facts, the recommended settings, the reload/update
// watchers.  (watchStarting hands the day's first 200 straight in, so a page load still asks /health exactly once)
export async function applyHealth(h) {
  S.health = h;
  healthSeen = true;
  // the server's recommended settings for this model (its run config) replace the built-in defaults, and are what the
  // chat uses until its user picks settings of their own
  const d = h.defaults || {};
  setFamily(h.model);                            // (its thinking levels: MiniMax's are not GLM's)
  if (THINKING.includes(d.reasoning_effort)) DEFAULTS.thinking = d.reasoning_effort;   // (the run config's level)
  if (d.temperature !== undefined) DEFAULTS.temperature = d.temperature;
  if (d.top_p !== undefined) DEFAULTS.top_p = d.top_p;
  if (d.temperature !== undefined || d.top_k !== undefined) DEFAULTS.top_k = d.top_k !== undefined ? d.top_k : 0;
  if (d.temperature !== undefined || d.min_p !== undefined) DEFAULTS.min_p = d.min_p !== undefined ? d.min_p : 0;
  const was = P.thinking;                        // (the level the empty chat on screen took from the defaults)
  const switched = newModelCheck();              // another model than last time: its own standard parameters
  loadPrefs();                                   // each model keeps its own (DeepSeek's, MiniMax's are not GLM's)
  // ... made before the model was known: it starts at this model's default, as a change in Settings moves it
  if (S.current && !S.current.messages.length && (S.current.thinking === was || switched)) {
    S.current.thinking = P.thinking;
    S.current.thinkingFor = modelId();
  }
  if (switched) toast("info", `${modelLabel(h, {compact: true})}: its own settings`, "A new model starts at its standard " +
                      "parameters and thinking level; change them in Settings › Chat defaults.", 6000);
  emit();
  for (const f of healthHooks.slice()) f();
  if (h.status === "reloading") watchReload();
  if (h.status === "updating" && !S.updateWatch) loadUpdate().then((u) => u && u.state && watchUpdate(u.state.to));
}
let healthWait = false;                       // (a health retry stopped by the tab being hidden)
let healthSeen = false;                       // (/health has answered once: until then poll has no real S.health to compare)

// ------------------------------------------------------------------ starting: the page up before the model loads (#20)
// The server answers on the port from the first second and its /health says {"status": "loading"} - "failed" with
// the error when the load died - until the real service takes the port over.  Until then web/starting.js' screen
// stands on the page and asks /health once a second; the first 200 boots the app, with that health (one /health a
// page load, as ever).  Today's rules hold on the asking: a hidden tab asks nothing (seen again, it picks the
// watch up), and behind llama-swap only its /running is asked while the model is off the card - /health would load it.
let starting = false, startTimer = null, startTick = null;

export async function startingHealth() {
  // null: keep waiting exactly as shown (nothing answering, or an answer that is not the starting service);
  // {ready: h}: the real service answers 200 and the app can boot; else the starting body, loading or failed.
  try {
    const r = await fetch("health", {cache: "no-store"});
    if (r.ok) { try { return {ready: await r.json()}; } catch (e) { return null; } }
    const h = await r.json().catch(() => null);
    return h && (h.status === "loading" || h.status === "failed") ? h : null;
  } catch (e) { return null; }
}

export function watchStarting(onState, onReady) {
  starting = true;
  const step = (ms) => { clearTimeout(startTimer); startTimer = setTimeout(tick, ms); };
  async function tick() {
    if (!starting) return;
    if (document.hidden) return;           // (asks nothing in the dark)
    const swap = swapAt();                                       // (the gate first: /health there would load the model)
    if (swap) {
      const at = await swapState(swap);                          // ("ready", "loading", "off"; null: no gate)
      if (at === "loading") { step(2000); return; }              // (llama-swap is starting it: the screen waits)
      if (at === "off") {                                        // another model has the card: the normal page in its quiet
        starting = false;                                        // unloaded state (it asks nothing of the model until then)
        swapReady = false; S.metrics = null; S.conn = "unloaded";
        onReady(null);
        return;
      }
    }
    const h = await startingHealth();
    if (!starting) return;
    if (h && h.ready !== undefined) { starting = false; clearTimeout(startTimer); onReady(h.ready); return; }
    if (h) onState(h);
    step(1000);
  }
  startTick = tick;
  tick();
}

// ------------------------------------------------------------------ switching models without blanking the app (P125m)
// A switch ends the process and Saguaro starts again with the other model; the port never stops answering (issue #20).
// A page that already shows the app keeps it: the chats stay readable, sending waits, and a bar says "loading
// <model> NN%".  web/models.js sets S.switching at once when this page asked for the switch (watchRestart reloads
// the page when the new model is up); a switch asked over the API - POST /models/load - is noticed when a poll
// fails and /health answers with the starting service.  The watch reloads on the first 200 after the gap: every
// label, default and API id follows the model that runs now, which is how "the app returns to normal".
export function switchingView(sw) {
  sw = sw || {};                                   // (S.switching is null before a switch: a default {} is not)
  const failed = sw.status === "failed";
  const pct = sw.pct == null || failed ? null : Math.max(0, Math.min(100, Math.round(+sw.pct || 0)));
  const name = sw.label || (sw.model ? modelLabel(sw, {compact: true}) : "") || "the next model";
  return {
    failed, name, pct,
    step: failed ? (sw.error || "the model did not start") : (sw.step || sw.line || ""),
    text: failed ? `${name} did not start` : `loading ${name}${pct != null ? ` ${pct}%` : ""}`,
  };
}

let switchOn = false;
export async function watchSwitch() {              // /health of the starting service, once a second, until it is back
  if (switchOn) return;
  switchOn = true;
  for (;;) {
    await new Promise((ok) => setTimeout(ok, 1000));
    if (document.hidden) continue;                 // (asks nothing in the dark, as the polls; seen again, it goes on)
    const h = await startingHealth();              // (null: the gap between the two starts, or a blip: wait on)
    if (h && h.ready !== undefined) { location.reload(); return; }   // (the new model is up: the app returns to normal)
    if (h) { S.switching = h; emit(); }
  }
}

export async function probeSwitch() {
  // a booted page whose server stopped answering: a switch when the starting service answers /health, anything
  // else keeps today's "server not reachable" (a stopped server stays a stopped server)
  const h = await startingHealth();
  if (!h || h.ready !== undefined) return false;
  S.switching = h;
  emit();
  watchSwitch();
  return true;
}

// ------------------------------------------------------------------ the live metrics (the Monitor, the status, the meter)
let fails = 0, keyWarned = false, mcpTick = 0, timer = null, polling = false;
export const reqAll = {on: false};       // the request table: the last 12, or every one the server keeps

// the engine the metrics name is not the model the page shows: the server started with another config (a switch),
// and it may not even have gone visibly down - re-read /health and every label follows, the chats staying (item 10:
// a Q4 used to keep answering under the old Q8's name)
export function identityChanged(h, eng) {
  if (!eng || (eng.model == null && eng.model_label == null)) return false;   // (an engine that names nothing)
  if (eng.model !== h.model || (eng.model_label || "") !== (h.model_label || "")) return true;
  // the two name fields too, in symmetry with modelId(): a name-only change is a new identity - while an old
  // /metrics that has no such keys says nothing, and never fakes a change (nor an endless re-read)
  for (const k of ["model_name_pretty", "model_quant"])
    if (eng[k] !== undefined && (eng[k] || "") !== (h[k] || "")) return true;
  return false;
}

// behind llama-swap (the page at /upstream/<id>/), EVERY request under that path LOADS the model - and evicts another
// one from the card - so one open Monitor tab's per-second /metrics keeps reloading it.  llama-swap's own GET
// <root>running (the origin two levels up: it loads nothing) says which model is ready; while ours is not, the page
// asks only that - every 5 s - and the Monitor shows a quiet unloaded state with a Load button for the one deliberate
// request.  The gate trusts /running's ANSWER, not /health's supervisor name: P125n's card test woke an unloaded model
// because llama-swap started us through a wrapper script (its parent-process detection missed), /health said no
// supervisor, and the page took that for "no gate here" - polling /metrics under /upstream/ every second, which is
// exactly the request llama-swap loads on.  A path under /upstream/ gates on the probe; a probe that does not answer
// with llama-swap's {"running": [...]} shape (an older llama-swap without /running, a key refusing it, another proxy
// under that path) is no gate: poll as today.  And in every setup a hidden tab asks nothing at all: visible again, the
// polls pick up where they stopped.
const swapAt = () => { const m = (location.pathname || "").match(/^(.*\/)upstream\/([^/]+)/);
                       return m && {root: m[1], id: decodeURIComponent(m[2])}; };
let swapReady = null;                    // (true ready, false swapped out (the gate), null: no gate - not behind
                                         //  llama-swap, or its /running does not answer (404, a key refused): poll as today)
let swapWaking = false;                  // (the Load button was clicked: one /health is in flight to start the model)
export const unloaded = () => swapReady === false;
export const waking = () => swapWaking;
export const stopPoll = () => clearTimeout(timer);

// llama-swap's {"running": [{model, state}]}: loads nothing itself.  "ready", "loading" (listed, not ready), "off" (not
// listed), null = no gate (an older llama-swap without /running (404), a key that refuses it (401, 403), or an answer
// that is not its shape - another proxy under /upstream/: poll as today)
async function swapState(swap) {
  try {
    const r = await fetch(`${swap.root}running`, {headers: headers()});
    if (r.status === 404 || r.status === 401 || r.status === 403) return null;
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const j = await r.json();
    if (!j || !Array.isArray(j.running)) return null;    // (P125n: only llama-swap's own shape gates the page)
    const x = j.running.find((m) => m.model === swap.id);
    return !x ? "off" : x.state === "ready" ? "ready" : "loading";
  } catch (e) { return undefined; }      // (a blip)
}
async function swapRunning(swap, was) {
  const at = await swapState(swap);
  return at === undefined ? was : at === null ? null : at === "ready";   // (a blip is not "no gate": one opening the
}                                                                        //  closed gate would load the model back)

// W1: the Models page's model list, read the way the gate already reads llama-swap - from its own GET <root>running,
// which loads nothing.  The page used to fetch <root>v1/models, a /v1/* path; where the proxy routes every /v1/* to a
// model (llama-swap starts one for it), that open-or-reload of the Models page woke an unloaded model and, when it
// refused, showed an error instead.  /running gives the models llama-swap holds; "open" is a click, and that click is
// the deliberate request that starts the model the user asked for.  null: no gate here (not behind llama-swap, or its
// /running does not answer with the llama-swap shape) - the Models page shows the unloaded sentence, never a /v1/* ask.
export async function loadSwapModels() {
  const swap = swapAt();
  if (!swap) return null;                                   // (not behind llama-swap: the Models page lists its own)
  try {
    const r = await fetch(`${swap.root}running`, {headers: headers()});
    if (r.status === 404 || r.status === 401 || r.status === 403) return null;
    if (!r.ok) return {models: null, root: swap.root, id: swap.id, error: `HTTP ${r.status}`};
    const j = await r.json();
    if (!j || !Array.isArray(j.running)) return null;       // (not llama-swap's shape: no gate - never a model ask)
    return {models: j.running.map((m) => ({model: m.model, state: m.state})).sort((a, b) => String(a.model).localeCompare(String(b.model))),
            root: swap.root, id: swap.id};
  } catch (e) { return null; }                              // (a blip: the page keeps its last list, asks no model)
}

// the unloaded Monitor's Load button: ONE deliberate request under /upstream/ - llama-swap starts the model for it and
// holds the request until it answers.  Until /running says ready the page stays in its quiet state; the polls never
// load the model by themselves.
export async function loadNow() {
  if (swapReady !== false || swapWaking) return;
  swapWaking = true;
  emit();
  try {
    const r = await fetch("health", {headers: headers(), cache: "no-store"});
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
  } catch (e) { swapWaking = false; emit(); throw e; }
}

export async function poll() {
  clearTimeout(timer);
  if (document.hidden || polling) return;                       // (hidden: nothing asked; one poll at a time)
  if (S.switching) {                                            // (a switch: the starting service answers nothing
    timer = setTimeout(poll, 3000);                             //  but /health; watchSwitch asks it, quietly)
    return;
  }
  polling = true;
  try {
    const swap = swapAt();
    const was = swapReady;
    swapReady = swap ? await swapRunning(swap, was) : null;    // (P125n: the path and the probe answer decide, never
    if (swapReady !== false) swapWaking = false;               //  /health's supervisor name, which can be missing)
    if (swapReady === false) {
      if (was !== false) { S.metrics = null; S.conn = "unloaded"; emit(); }   // (the Monitor's quiet unloaded state)
      timer = setTimeout(poll, 5000);                           // (/running alone, until the model is back on the card)
      return;
    }
    const back = was === false && swapReady === true;
    if (back) loadHealth();                                    // (swapped back in: its model's facts once more)
    const conn = S.conn;                                       // (back from down or key: whatever answers now is read anew)
    try {
      const r = await fetch(reqAll.on ? "metrics?requests=all" : "metrics", {headers: headers()});
      if (r.status === 401) {
        S.conn = "key";
        if (!keyWarned) { keyWarned = true; toast("warn", "API key needed", "This server needs a key: add it in Settings › Connect your tools.", 6000); }
      } else if (r.ok) {
        S.metrics = await r.json();
        S.conn = "ok";
        fails = 0;
        const rl = S.metrics.reload;
        if (rl && (rl.state === "waiting" || rl.state === "running")) watchReload();
        if (!back && (conn === "down" || conn === "key" ||
                      (healthSeen && identityChanged(S.health, S.metrics && S.metrics.engine)))) loadHealth();
        // (the first poll from "connecting" asks nothing: its S.health is still state.js' placeholder, so the identity
        //  term waits for healthSeen, and app.js' own loadHealth is already on its way beside this poll)
      } else {
        throw new Error(`HTTP ${r.status}`);
      }
    } catch (e) {
      if (++fails >= 3) {
        S.conn = "down";
        probeSwitch();                             // (a switch keeps the port answering /health: P125m - the app
      }                                            //  stays on screen with the bar instead of waiting on "down")
    }
    emit();
    if ((S.view === "monitor" || S.settings === "tools") && ++mcpTick % 10 === 0) loadMcp();   // (they change rarely: every 10 s)
    timer = setTimeout(poll, 1000);
  } finally { polling = false; }
}
document.addEventListener("visibilitychange", async () => {
  if (document.hidden) { clearTimeout(timer); return; }           // (hidden: every poll stops, in every setup)
  if (starting) { if (startTick) startTick(); return; }   // (the starting watch resumes; nothing else runs yet)
  const swap = swapAt();                                          // (the gate first: /health or /metrics would load the model)
  if (swap) swapReady = await swapRunning(swap, swapReady);       // (P125n: as in poll, the probe answer decides, not the supervisor name)
  if (swapReady !== false) swapWaking = false;
  if (healthWait) { healthWait = false; loadHealth(); }           // (seen again: it picks up at once, and makes up
  if (mcpWait) { mcpWait = false; loadMcp(); }                    //  any health or mcp retry the dark swallowed)
  poll();
});

// ------------------------------------------------------------------ Monitor figures that are computed (unit-tested)
// The Speculation card: which drafters the engine runs with (the server's engine.speculation, empty: none) and how many of
// the tokens they drafted the model kept - live while an answer is written (the engine's STAT draft_acc / draft_off, the
// drafts since the request began), else the last answer's (its DONE line).  Three states, never a made-up 0%:
//   off      no drafter is configured, or the running request asked for none (spec=1)  -> "off", "off"
//   waiting  drafting is on, nothing drafted yet                                       -> the mode, "-"
//   kept     drafting is on and drafts were offered                                    -> the mode, "62% (124 of 200)"
// ui-drafts-kept2: QFN's STAT draft_acc / draft_off are the DELTAS since its previous line (about once a second) and a
// batch second without drafts reads 0 / 0, so the tile flashed a % then returned to "-" (and after the answer, a last
// request whose BDONE offered 0 was a "-" too).  The driver's running totals (draft_acc_run / draft_off_run: the sum of
// the deltas, with the window draft_run_since) are preferred while writing - a 0 second never blanks it - and an idle
// tile whose last answer offered nothing falls back to them as well.
export function speculationView(m, now = Date.now() / 1000) {
  const eng = (m && m.engine) || {}, live = (m && m.live) || {}, tn = m && m.tiers && m.tiers.now, last = ((m && m.requests) || [])[0];
  const modes = Array.isArray(eng.speculation) ? eng.speculation : null;
  if (modes == null) return {state: "none", name: null, text: ""};                  // (a server that does not say)
  const running = live.state === "generating";
  const reqOff = running ? !!live.spec_off : !!(last && last.spec_off);
  const off = modes.length === 0 || (running && !!live.spec_off);
  if (off) return {state: "off", name: "off", text: "off", pct: null};
  // the figures: this answer's while it is written (a reading from before it began is the last answer's: not this one's),
  // else the last answer's
  let acc = null, offered = null, pct = null;
  const since = running && live.elapsed_s != null ? now - live.elapsed_s - 1 : null;
  if (running) {
    if (tn && tn.time && (since == null || tn.time >= since) && now - tn.time <= 30) {
      // (ui-drafts-kept2: the driver's running totals first - the engine's draft_acc / draft_off are the deltas of
      //  one ~1 s window, and a batch second without drafts reads 0 / 0, which used to blank the tile)
      if (tn.draft_off_run != null) { offered = +tn.draft_off_run; acc = +tn.draft_acc_run || 0; }
      else if (tn.draft_off != null) { offered = +tn.draft_off; acc = +tn.draft_acc || 0; }
      else if (tn.drafts != null) pct = 100 * tn.drafts;                              // (an engine that gives the share only)
    }
  } else if (last && !reqOff && last.drafts_offered != null) {
    offered = +last.drafts_offered; acc = +last.drafts_accepted || 0;
    if (!(offered > 0) && tn && tn.draft_off_run != null && +tn.draft_off_run > 0) {
      offered = +tn.draft_off_run; acc = +tn.draft_acc_run || 0;                      // (the last answer offered nothing: the running totals still speak)
    }
  }
  const name = modes.join(" + ");
  if (reqOff && !running) return {state: "off", name, text: "off", pct: null};      // (the last answer asked for no drafting)
  if (offered != null && offered > 0) pct = 100 * acc / offered;
  if (pct == null) return {state: "waiting", name, text: "\u2014", pct: null};
  const text = offered != null && offered > 0 ? `${fmt(pct, 0)}% (${fmt(acc)} of ${fmt(offered)})` : `${fmt(pct, 0)}%`;
  return {state: "kept", name, text, pct, accepted: acc, offered,
          short: `${fmt(pct, 0)}%`, detail: offered != null && offered > 0 ? `${fmt(acc)} of ${fmt(offered)} drafted` : ""};
}

// "Where the experts live": the experts in VRAM, in RAM and on the SSD only, each with its bytes (the engine's
// vram_gb / ram_gb / disk_gb; a count alone when an engine reports no bytes)
export function tierShares(n, eng = {}) {
  if (eng.engine_kind === "hy4") {   // (saguaro-hy4's INFO: its routed experts and those in VRAM; the others in RAM, for the CPU)
    const total = Math.max(1, +eng.experts || 0), vu = Math.min(total, +eng.vram_slots || 0);
    return {vu, ru: total - vu, total, disk: 0, vramGb: null, ramGb: null, diskGb: null};
  }
  const ds4 = eng.engine_kind === "ds4";
  const vu = n.vram_used || 0, ru = n.ram_used || 0;
  const total = (ds4 ? vu + (n.cpu_n != null ? n.cpu_n : +eng.cpu_experts || 0) : eng.experts) || Math.max(1, vu + ru);
  const disk = Math.max(0, total - vu - ru);
  const gbOf = (x) => (typeof x === "number" && Number.isFinite(x) ? x : null);
  return {vu, ru, total, disk, vramGb: gbOf(n.vram_gb), ramGb: gbOf(n.ram_gb), diskGb: gbOf(n.disk_gb)};
}

// ------------------------------------------------------------------ MCP servers (GET /mcp)
// Tools from the MCP servers in the run config: the chat offers them to the model (opt-in per request, "strata_mcp":
// true, which only this page sends); Settings lists the servers and what they offer.
let mcpRetry = null, mcpWait = false;      // (a loadMcp a hidden tab dropped: parked, made up when the tab is seen)
export async function loadMcp() {
  if (document.hidden) { mcpWait = true; return; }   // (asks nothing in the dark; seen again, it picks the chain up)
  if (unloaded()) return;                            // (behind llama-swap /mcp would load the model)
  try {
    const r = await fetch("mcp", {headers: headers()});
    if (!r.ok) return;
    S.mcp = await r.json();
  } catch (e) { return; /* an older server: no MCP */ }
  emit();
  clearTimeout(mcpRetry);                          // right after the start, servers may still be starting (npx downloads)
  if ((S.mcp.servers || []).some((s) => s.status === "starting")) mcpRetry = setTimeout(loadMcp, 3000);
}
export const mcpOn = () => P.mcp !== false && S.mcp.tools > 0;

// ------------------------------------------------------------------ the context size (a reload of the model)
// the running engine's own K/V bytes of one position (its INFO's kv_bytes_token, every layer at its dtype);
// 0: this engine does not say - a size is then never shown, and never guessed from a constant
export function kvBytesToken() {
  const b = +(((S.metrics && S.metrics.engine) || {}).kv_bytes_token);
  return Number.isFinite(b) && b > 0 ? b : 0;
}
export const CTX_STOPS = [4096, 8192, 16384, 32768, 49152, 65536, 98304, 131072, 196608, 262144, 393216, 524288, 786432, 1048576];
export async function loadCtxInfo() {
  if (unloaded()) return S.ctxInfo;              // (behind llama-swap api/context would load the model)
  try {
    const r = await fetch("api/context", {headers: headers()});
    if (r.status === 401) S.conn = "key";              // (a server with an API key: the pages say so, not "no context range")
    S.ctxInfo = r.ok ? await r.json() : null;
  } catch (e) { S.ctxInfo = null; }
  emit();
  return S.ctxInfo;
}
// the Context size slider's stops (Settings > Model and the Models page's Engine settings): CTX_STOPS within a model's
// range ({min, max}: GET /api/context, or /api/models' context_range), and the sizes given (the one now, a draft's)
export function ctxStopsIn(r, ...sizes) {
  if (!r) return [];
  const own = sizes.map(Number).filter((n) => n > 0);
  return [...new Set([...CTX_STOPS.filter((v) => v >= r.min && v <= r.max), ...own])].sort((a, b) => a - b);
}
export const ctxStops = () => (S.ctxInfo ? ctxStopsIn(S.ctxInfo, S.ctxInfo.context) : []);
// a range that says where the trained reach ends (QFN's elastic YaRN: context_range's yarn_above): past it the
// slider's sizes are the YaRN extension, and the line under the slider says "YaRN, extended" with the cost
export const ctxYarn = (n, r) => (r && +r.yarn_above > 0 && +n > +r.yarn_above) ? "YaRN, extended" : "";
// what a context size costs here: the engine's own measurement of the current size, scaled
export function ctxEstimate(n) {
  const c = S.ctxInfo;
  // a streamed cache - KV streaming - keeps a fixed window in VRAM and every position in pinned RAM (maya-mm3): its RAM
  // scales (the engine's own count at this size, kv_ram_gb), against the RAM free now
  if (c && c.kv_resident && c.kv_ram_gb && c.context) {
    const est = (c.kv_ram_gb / c.context) * n;
    return {ram: true, gb: est, delta: est - c.kv_ram_gb, free: c.ram_free_gb != null ? +c.ram_free_gb : null};
  }
  // (... without its RAM count, scaling its fixed VRAM window by the context would mislead)
  if (!c || !c.kv_gb || !c.kv_ctx || c.kv_resident) return null;
  const perTok = c.kv_gb / c.kv_ctx;
  const est = perTok * n, now = perTok * c.context;
  const expertGb = c.vram_gb && c.vram_slots ? +c.vram_gb / c.vram_slots : null;
  return {gb: est, delta: est - now, experts: expertGb ? Math.round((est - now) / expertGb) : null, vram: +c.vram_gb || null};
}
// the Context size slider's line under it (Settings > Model and the Models page alike): what n tokens of context cost.
// `live`: the running engine's own measurement scaled (ctxEstimate); else from the cache's bytes per token - `ram`: a
// streamed cache, every position in pinned RAM and `win` of them in VRAM (`whole`: a context up to `win` is not streamed,
// GLM's), `vram`: a cache wholly in VRAM.  `now`: the size it has now (the change in GB is shown against it).
export function ctxHint(n, {live = false, now = null, win = 0, whole = false, ram = 0, vram = 0} = {}) {
  const e = live ? ctxEstimate(n) : null, same = now == null || n === now;
  const more = (d) => (same || !d ? "." : ` · ${fmt(Math.abs(d), 1)} GB ${d > 0 ? "more" : "less"} than now.`);
  const W = ctxfmt(win || (S.ctxInfo && S.ctxInfo.kv_resident) || 0);
  if (e && e.ram) return `≈ ${fmt(e.gb, 1)} GB of RAM for the context (kept pinned; ${W} positions of it also in VRAM)` + more(e.delta);
  if (e) return `≈ ${fmt(e.gb, 1)} GB of GPU memory for the context` + (same ? "." : e.experts
    ? ` · about ${fmt(Math.abs(e.experts))} ${e.experts > 0 ? "fewer" : "more"} experts held in VRAM than now${e.experts > 0 ? " (answers a little slower)" : ""}.` : ".");
  const gb = (bytes, k) => (bytes * k) / 2 ** 30;
  if (ram && win) {
    if (whole && n <= win) return `Up to ${W} the whole cache stays in VRAM.`;
    return `≈ ${fmt(gb(ram, n), 1)} GB of RAM for the context (kept pinned; ${W} positions of it also in VRAM)` +
      (now != null && whole && now <= win ? "." : more(gb(ram, n - (now || 0))));
  }
  if (vram) return `≈ ${fmt(gb(vram, n), 1)} GB of GPU memory for the context, taken from the experts` + more(gb(vram, n - (now || 0)));
  return "How much text the model holds at once: the chat, files and tool output. More context takes GPU memory from the experts, so answers get a little slower.";
}
// how long loading the model takes here: as long as its last load (GET /api/context's load_s), else the usual 1-3 minutes
export function loadTime() {
  const s = S.ctxInfo && +S.ctxInfo.load_s;
  if (!(s > 0)) return "about 1–3 minutes";
  const m = Math.round(s / 60);
  return `about ${m <= 1 ? "a minute" : `${m} minutes`}, as its last load took`;
}
export async function confirmContext(n, chatTokens) {
  const c = S.ctxInfo, e = ctxEstimate(n);
  const parts = [`<p>The engine restarts with a <b>${esc(ctxfmt(n))}</b>-token context (now ${esc(ctxfmt(c.context))}). ` +
                 `That takes ${esc(loadTime())}.</p>`,
                 "<ul><li>Your chats stay here; the next answer reads the chat again.</li>" +
                 "<li>Requests from other apps get a “try again” until the model is back.</li>" +
                 "<li>If the new size does not fit, the current one comes back by itself.</li>" +
                 (S.anyBusy ? "<li>The answer being written finishes first.</li>" : "") + "</ul>"];
  if (e && e.ram) parts.push(`<p class="muted">Its cost here: about ${esc(fmt(e.gb, 1))} GB of RAM, kept pinned for the context.</p>`);
  else if (e) parts.push(`<p class="muted">Its cost here: about ${esc(fmt(e.gb, 1))} GB of GPU memory` +
                    (e.experts ? `, ${esc(fmt(Math.abs(e.experts)))} ${e.experts > 0 ? "fewer" : "more"} experts in VRAM than now.` : ".") + "</p>");
  if (chatTokens > n) parts.push(`<p class="warn-text">The open chat holds about ${esc(fmt(chatTokens))} tokens: more than the new size, so it will not fit. Start a new chat after the reload, or keep a larger context.</p>`);
  const ok = await confirmDialog(`Reload the model with a ${ctxfmt(n)} context?`, parts.join(""), `Reload with ${ctxfmt(n)}`);
  if (!ok) return false;
  try {
    await api("api/context", {method: "POST", body: {max_context: n}});
  } catch (err) {
    toast("error", "The context did not change", err.message, 6000);
    return false;
  }
  watchReload(n);
  return true;
}
// a reload in progress: the message box waits, the status says so, and the page follows it to the end
export async function watchReload(to) {
  if (S.reload) return;
  S.reload = {to: to || (S.ctxInfo && S.ctxInfo.reload && S.ctxInfo.reload.to) || null};
  S.hint = `Reloading the model${S.reload.to ? ` with a ${ctxfmt(S.reload.to)} context` : ""}…`;
  emit();
  for (;;) {
    await new Promise((ok) => setTimeout(ok, 2000));
    const info = await loadCtxInfo();
    const rl = info && info.reload;
    if (!info) continue;                           // the server is busy restarting: ask again
    if (!S.reload.to && rl) S.reload.to = rl.to;
    if (rl && (rl.state === "waiting" || rl.state === "running")) { emit(); continue; }
    S.reload = null;
    S.hint = "";
    await loadHealth();
    if (rl && rl.state === "failed") toast("error", "The context did not change", rl.error || "the engine did not start with it", 9000);
    else toast("success", "Model reloaded", `It runs with a ${ctxfmt(info.context)} context now.`, 5000);
    emit();
    return;
  }
}

// ------------------------------------------------------------------ the thinking budget (applies at once, no restart)
export async function loadThinkBudget() {
  if (unloaded()) return S.thinkBudget;          // (behind llama-swap it would load the model)
  try { S.thinkBudget = await api("api/thinking-budget"); } catch (e) { S.thinkBudget = null; }
  emit();
  return S.thinkBudget;
}
export const budgetError = (text) => {
  const t = String(text).trim();
  if (!/^\d+$/.test(t)) return "Use a whole number of tokens.";
  const n = +t;
  return n === 0 || (n >= 256 && n <= 262144) ? "" : "Use 0 (no limit) or 256 to 262144 tokens.";
};
export async function saveThinkBudget(text) {
  const bad = budgetError(text);
  if (bad) { toast("error", "The thinking budget did not change", bad, 6000); return false; }
  try {
    S.thinkBudget = await api("api/thinking-budget", {method: "POST", body: {budget: +String(text).trim()}});
    emit();
    toast("success", "Thinking budget saved", +text ? `Thinking stops at ${fmt(+text)} tokens, from the next answer.` : "Thinking has no limit, from the next answer.", 5000);
    return true;
  } catch (e) {
    toast("error", "The thinking budget did not change", e.message, 6000);
    return false;
  }
}

// ------------------------------------------------------------------ the port (Saguaro starts again on it)
export async function loadPortInfo() {
  if (unloaded()) return S.portInfo;             // (behind llama-swap api/port would load the model)
  try {
    const r = await fetch("api/port", {headers: headers()});
    S.portInfo = r.ok ? await r.json() : null;
  } catch (e) { S.portInfo = null; }
  emit();
  return S.portInfo;
}
export async function confirmPort(n) {
  const now = S.portInfo.port, url = `${location.protocol}//${location.hostname}:${n}${location.pathname}`;
  if (n < 1024 || n > 65535) { toast("error", "The port did not change", "Use a number from 1024 to 65535.", 6000); return false; }
  const ok = await confirmDialog(`Move Saguaro to port ${n}?`,
    `<p>Saguaro listens on port <b>${esc(String(now))}</b> now. ` + (S.portInfo.restarts
      ? `Saving starts it again on the new port: the model loads again, ${esc(loadTime())}.</p>` +
        "<ul><li>This page moves to <b>" + esc(url) + "</b> when Saguaro is back.</li>" +
        "<li>Apps that use the API need the new port.</li>" + (S.anyBusy ? "<li>The answer being written finishes first.</li>" : "") + "</ul>"
      : "The new port is saved and applies from the next start.</p>"), `Use port ${n}`);
  if (!ok) return false;
  try {
    const out = await api("api/port", {method: "POST", body: {port: n}});
    if (!out.restarts) { toast("success", "Port saved", `Saguaro uses port ${n} from its next start.`, 6000); loadPortInfo(); return true; }
  } catch (err) {
    toast("error", "The port did not change", err.message, 6000);
    return false;
  }
  S.hint = `Moving Saguaro to port ${n}…`;
  emit();
  toast("info", "Starting again", `Saguaro moves to port ${n}; this page follows when it is back.`, 8000);
  // the new address answers once Saguaro is back (no-cors: another port is another origin; an answer at all is enough)
  for (let i = 0; i < 300; i++) {
    await new Promise((res) => setTimeout(res, 2000));
    try {
      await fetch(`${location.protocol}//${location.hostname}:${n}/health`, {mode: "no-cors", cache: "no-store"});
      location.href = url;
      return true;
    } catch (e) { /* not up yet */ }
  }
  S.hint = "";
  emit();
  toast("error", "Saguaro is not back yet", `Open ${url} when it is.`, 30000);
  return true;
}

// ------------------------------------------------------------------ Network: the allow list and the low-priority idle grace
export async function loadNetInfo() {
  if (unloaded()) return S.netInfo;              // (behind llama-swap api/network would load the model)
  try { S.netInfo = await api("api/network"); } catch (e) { S.netInfo = null; }
  emit();
  return S.netInfo;
}
// the allow list as the page holds it: words separated by commas and spaces, [] = every client
export const allowList = (text) => String(text || "").split(/[,\s]+/).filter(Boolean);
// the entry check parse_allow does, told in the page's own words: an address, or one with /a prefix length
// (IPv6 by its shape; parse_allow still has the last word when the list is saved)
export const allowError = (text) => {
  const pfxOk = (pfx, max) => pfx == null || /^\d{1,3}$/.test(pfx) && +pfx <= max;
  const bad = allowList(text).find((t) => {
    const [addr, pfx] = t.split("/");
    if (addr.includes(":")) {
      const [ip, scope] = addr.split("%");   // (a scoped address, as parse_allow takes it in)
      return !/^[0-9a-fA-F:.]+$/.test(ip) || (scope != null && !/^[a-zA-Z0-9._-]+$/.test(scope)) || !pfxOk(pfx, 128);
    }
    const oct = addr.split(".");
    return oct.length !== 4 || !oct.every((x) => /^\d{1,3}$/.test(x) && +x <= 255 && String(+x) === x)
      || !pfxOk(pfx, 32);
  });
  return bad ? `${bad} is not a network like "192.168.40.0/22" or an address.` : "";
};
export const idleError = (text) => (/^\d+(\.\d+)?$/.test(String(text).trim()) && +text <= 3600
  ? "" : "Use a number of seconds from 0 (no grace) to 3600.");
const postNetwork = async (body, fail) => {
  try {
    S.netInfo = await api("api/network", {method: "POST", body});
    emit();
    return true;
  } catch (e) { toast("error", fail, e.message, 6000); return false; }
};
export async function saveAllow(text) {
  const bad = allowError(text);
  if (bad) { toast("error", "The allow list did not change", bad, 6000); return false; }
  if (!await postNetwork({allow: allowList(text)}, "The allow list did not change")) return false;
  toast("success", "Allow list saved", allowList(text).length
    ? "New connections from those networks (and from this PC) are answered; others are closed. The list is in the run config."
    : "Every client the listening address reaches is answered again. The run config says so.", 6000);
  return true;
}
export async function saveIdleGrace(text) {
  const bad = idleError(text);
  if (bad) { toast("error", "The idle grace did not change", bad, 6000); return false; }
  if (!await postNetwork({priority_idle_s: +String(text).trim()}, "The idle grace did not change")) return false;
  toast("success", "Idle grace saved", +text
    ? `Low requests wait ${String(text).trim()} s after an answer before they start again.`
    : "Low requests start as soon as the model is idle.", 6000);
  return true;
}

// ------------------------------------------------------------------ "Use these for other apps too" (GET/POST /settings)
export async function loadShared() {
  if (unloaded()) return;                        // (behind llama-swap settings would load the model; the switch
                                                 //  just keeps showing this browser's own settings)
  try {
    const r = await fetch("settings", {headers: headers()});
    if (r.ok) { const j = await r.json(); S.shared = {on: !!j.shared, now: j.defaults || null}; emit(); }
  } catch (e) { /* an older server: the switch just stays off */ }
}
export function sharedDefaults(s) {
  const d = {reasoning_effort: s.thinking, temperature: +s.temperature};
  // (top-k and min-p even when off: 0 - an app's request then gets no cut, not the run config's)
  if (+s.temperature > 0) Object.assign(d, {top_p: +s.top_p, top_k: Math.max(0, +s.top_k || 0), min_p: Math.max(0, +s.min_p || 0)});
  for (const k of PENALTIES) if (s[k] !== "" && s[k] != null && Number.isFinite(+s[k])) d[k] = +s[k];   // (only those set)
  if (s.seed) d.seed = +s.seed;
  if (s.max) d.max_tokens = +s.max;
  return d;
}
export async function saveShared(on) {
  const j = await api("settings", {method: "POST", body: {defaults: on ? sharedDefaults(P) : null}});
  S.shared = {on: !!j.shared, now: j.defaults || null};
  emit();
}
let sharedTimer = null;
// the chat settings changed: the server's copy follows (when they are shared)
export function syncShared() {
  if (!S.shared.on) return;
  clearTimeout(sharedTimer);
  sharedTimer = setTimeout(() => saveShared(true).catch((e) => toast("error", "Not saved for other apps", e.message, 6000)), 600);
}

// ------------------------------------------------------------------ updates
// the server asks GitHub for the latest release (at most every six hours) and says whether this folder can update itself
// (a git checkout without local changes, started by saguaro.sh / START-SAGUARO.bat); else the steps by hand
export async function loadUpdate(force = false) {
  if (unloaded()) return S.update;               // (behind llama-swap api/update would load the model)
  try {
    const r = await fetch(force ? "api/update?force=1" : "api/update", {headers: headers()});
    S.update = r.ok ? await r.json() : null;
  } catch (e) { S.update = null; }
  emit();
  return S.update;
}
export async function startUpdate() {
  const v = S.update && S.update.latest && S.update.latest.version;
  if (!v) return;
  const ok = await confirmDialog(`Update Saguaro to v${v}?`,
    "<p>Only Saguaro's code is updated: <b>the model is not downloaded again</b>, and its files, your settings and the " +
    "chats in this browser stay.</p><p>Saguaro finishes the answer it is writing, downloads the new code (git), compiles " +
    "only the engine files that changed (usually a few minutes; the terminal shows the progress) and loads the model " +
    "again. Apps using the API are asked to try again meanwhile.</p>", `Update to v${v}`);
  if (!ok) return;
  try {
    await api("api/update", {method: "POST", body: {}});
  } catch (e) {
    toast("error", "The update did not start", e.message, 9000);
    loadUpdate();
    return;
  }
  watchUpdate(v);
}
// until the server answers with the new version (then the page reloads for its new files), or says it failed
export async function watchUpdate(to) {
  if (S.updateWatch) return;
  S.updateWatch = {to, down: false};
  emit();
  for (;;) {
    await new Promise((ok) => setTimeout(ok, 3000));
    let h = null;
    try {
      const r = await fetch("health", {cache: "no-store"});
      h = r.ok ? await r.json() : null;
    } catch (e) { h = null; }
    if (!h) {                                      // stopped: compiling, or loading the model
      if (!S.updateWatch.down) { S.updateWatch.down = true; emit(); }
      continue;
    }
    if (h.version === to) {
      toast("success", `Updated to v${to}`, "Reloading the page…", 4000);
      setTimeout(() => location.reload(), 1200);
      return;
    }
    if (h.status === "updating") continue;
    const restarted = S.updateWatch.down;
    S.updateWatch = null;
    await loadUpdate();
    if (!restarted) toast("error", "The update did not happen", (S.update && S.update.state && S.update.state.error) || "", 9000);
    else toast("warn", "Saguaro started again on the same version", "The update's files did not arrive; the terminal shows why.", 9000);
    return;
  }
}

// ------------------------------------------------------------------ the troubleshooting report (GET /api/report)
// (1.2.1 item 11: the report names Saguaro's release version, not the engine's own - the INFO version=/engine=
//  pairs the server sends on for other clients and the saved conversations' keying (QFN's frozen Strata string,
//  stale ones elsewhere) come out of the text the page shows and copies.  engine_kind=, the engine's name, stays.)
const ENGINE_VERSION_FIELDS = /\b(?:engine|version)=\d\S* ?/g;   // (a version, never a name: engine=hy4 stays)
export async function fetchReport() {
  const r = await fetch("api/report", {headers: headers()});
  if (!r.ok) throw new Error(r.status === 401 ? "this server needs its API key (Settings › Connect your tools)" : `HTTP ${r.status}`);
  return (await r.text()).replace(ENGINE_VERSION_FIELDS, "");
}
