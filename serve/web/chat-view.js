// serve/web/chat-view.js - the chat: its header (the model menu, the context meter, the chat's ⋯ menu), the messages
// (an answer is painted in place while it streams), the message box with its thinking speedometer, and a new chat's
// greeting: the model that answers it and ideas to start from.
import {Component, html, useEffect, useLayoutEffect, useRef, useState} from "./preact.js";
import {SPRITE, api, coarse, ctxfmt, esc, fmt, isPhone, modelLabel, timeStr, tokfmt} from "./lib.js";
import {LEVELS, P, PRESET_NAMES, S, copyText, emit, presetOf, savePrefs, thinkPill, thinkTitles, toast} from "./state.js";
import {mcpOn, switchingView} from "./server.js";
import {prioCapped, priorityTag} from "./monitor.js";
import {addFiles, cancelEdit, chatView, ctxMeter, editMessage, focusInput, newChat, painters, regenerate,
        removeAttachment, scrollDown, send, setChatTurbo, setThinking, stopAnswer, thinkingOf, turboOf, updateCtxMeter} from "./chats.js";
import {markdown, onCodeClick, patchHtml, streamingMarkdown} from "./md.js";
import {ChatMenuItems, openSettings, setSide, showView, status, usd} from "./sidebar.js";
import {MS, loadModels} from "./models.js";
import {CODING_IDEAS, THREE_SCENE_PROMPT, TURBO_DROPS, TURBO_DROP_HINT, TURBO_SKIPS, turboBadge, turboChoose, turboMark, turboToggle} from "./turbo-core.js";
import {Gauge, Icon, Menu, MenuLabel, MenuItem, MenuSep, ModelLogo, useDismiss} from "./ui.js";

// ------------------------------------------------------------------ the header
function MeterRing({c}) {
  const pct = Math.max(c.pct, 1.5);
  return html`<svg class="meter__ring" viewBox="0 0 20 20" aria-hidden="true"><circle class="meter__track" cx="10" cy="10" r="8"/>
    <circle class="meter__fill" cx="10" cy="10" r="8" pathLength="100" stroke-dasharray=${`${pct.toFixed(1)} 100`}/></svg>`;
}
function Meter() {
  const c = ctxMeter();
  if (!c) return null;
  return html`<span class=${`meter${c.level ? ` meter--${c.level}` : ""}`} title=${c.title} role="img" aria-label=${c.title}>
    <${MeterRing} c=${c}/>${c.approx ? "≈" : ""}${tokfmt(c.tokens)} / ${ctxfmt(c.max)}</span>`;
}
// the chat's queue priority (W3, Ken 11-26: "the web UI can change the priority of a waiting or running
// conversation ... on the Monitor's request row / the chat"): the Monitor's Conversations control, on the chat
// itself.  It is keyed by the conversation id the server sends with the answer (`strata_conv`, kept on the chat by
// chats.js) and reads its level from /metrics' row of that id, so what it shows is what the SERVER says - never
// what was last clicked - and the next poll confirms it.  A chat the server has no row for yet (nothing sent, or
// an answer that never reached the queue) has nothing to control, so nothing is shown up here.  The badge and its
// H / N / L choices are keyboard reachable: the button and the three choices are buttons, and the choices open on
// :focus-within (css), so Tab + Enter does the whole thing.
export function chatPrio(chat, metrics) {     // the pure half, for serve/test_dashboard.py: which row is this chat's
  const id = chat && chat.conv != null ? chat.conv : null;
  const row = id == null ? null
    : ((((metrics || {}).live || {}).conversations) || []).find((c) => c.id === id) || null;
  return {id: id, p: row && row.priority != null ? row.priority : null, set: !!(row && row.priority_set),
          gone: id != null && row === null};
}
const PRIO_LEVELS = ["high", "normal", "low"];
const PRIO_GONE = "That conversation is no longer in the server's memory - the next turn starts a new one.";
const RUN_NOTE = "an answer being written takes it at its next pause point, and from its next turn where the "
               + "engine cannot pause";
let prioOpen = false;                 // (the header's one control: open or not, as the Monitor's rows keep theirs)

// The choice's POST, apart from the markup so serve/test_dashboard.py can drive it with a fake fetch.  The server's
// answer is the truth: it goes straight into the /metrics row the control reads, and the next poll confirms it.
// Two answers are worth saying out loud: `capped` (g9's rule - the caller's key has a ceiling under the level that
// was clicked, so the row got the level it was allowed) and a 404 (the conversation left the server's cache: its
// next turn starts a new one, and there is nothing here to set until then).
export function setChatPrio(chat, lvl) {
  const id = chat && chat.conv;
  const row = ((((S.metrics || {}).live || {}).conversations) || []).find((c) => c.id === id);
  return api(`api/conversations/${id}/priority`, {method: "POST", body: {priority: lvl}})
    .then((j) => {
      if (row) { row.priority = j.priority; row.priority_set = j.priority_set; }
      if (j.capped) prioCapped(j, "this chat");       // (monitor.js' one wording for both controls)
      emit();
      return j;
    })
    .catch((e) => {
      toast("error", "The priority did not change", e.status === 404 ? PRIO_GONE : e.message, 5000);
      throw e;
    });
}

export function ChatPrio() {
  const c = S.current;
  const {id, p, set, gone} = chatPrio(c, S.metrics);
  if (id == null) { prioOpen = false; return null; }   // (the server has no conversation row for this chat yet)
  const x = priorityTag(p), running = !!S.busy;
  const tip = `${x ? x[2] : "no priority of its own yet"}${
    set ? " - this chat's own level, set here" : " - the level its requests ask for · click to set this chat's own"}${
    running ? ` · ${RUN_NOTE}` : ""}${gone ? " · this conversation has left the server's memory: the next turn "
                                           + "starts a new one" : ""}`;
  const pick = (lvl) => { prioOpen = false; setChatPrio(c, lvl).catch(() => {}); emit(); };
  return html`<span class=${`pctl pctl--chat${prioOpen ? " is-open" : ""}`}>
    <button type="button" class="pctl__b" aria-haspopup="true" aria-expanded=${String(prioOpen)}
      aria-label=${`This chat's queue priority: ${p || "none"}`} title=${tip}
      onClick=${() => { prioOpen = !prioOpen; emit(); }}>${x ? html`<span class=${`prio prio--${x[0]}`}>${x[1]}</span>`
        : html`<span class="muted">–</span>`}${set ? html`<i class="prio__set"
        title="set here: this chat's own priority, kept while the server holds the conversation"></i>` : null}</button>
    <span class="pctl__opts" role="group" aria-label="set this chat's queue priority">
      ${PRIO_LEVELS.map((lvl) => html`<button type="button" aria-pressed=${String(lvl === p)}
        class=${`prio prio--${lvl}${lvl === p ? " is-on" : ""}`}
        title=${priorityTag(lvl)[2] + (running ? ` · ${RUN_NOTE}` : "")}
        onClick=${() => pick(lvl)}>${priorityTag(lvl)[1]}</button`)}</span></span>`;
}

export function ModelMenu({open, close, anchor}) {   // (exported for serve/test_dashboard.py: it walks the header's card)
  const h = S.health, preset = presetOf(P), c = ctxMeter();
  useEffect(() => { if (open && !MS.data) loadModels(); }, [open]);   // (the Models row says how many are set up)
  const go = (s) => () => { close(); openSettings(s); };
  // (1.2.1 item 11: no version beside the model in this card: an older server's health.version field carries
  //  its engine's own string; About is the one place Saguaro's release version is shown)
  return html`<${Menu} open=${open} onClose=${close} anchor=${anchor} label="Model" align="left" cls="model-menu" width=${340}>
    <div class="model-menu__card"><${ModelLogo} model=${h.model} size=${36}/>
      <span><b>${modelLabel(h, {compact: true})}</b><span>on this machine</span></span></div>
    <${MenuSep}/>
    ${c && isPhone() ? html`<div class="model-menu__meter"><${MeterRing} c=${c}/><span>${c.why}: ${c.approx ? "≈" : ""}${fmt(c.tokens)} of ${fmt(c.max)} tokens</span></div>` : null}
    <button type="button" role="menuitem" class="menu__item" onClick=${go("model")}><span class="menu__label">Context size</span>
      <span class="menu__sub">${h.max_context ? ctxfmt(h.max_context) : "–"}</span><${Icon} name="chevron" sm cls="chev is-closed"/></button>
    <button type="button" role="menuitem" class="menu__item" onClick=${go("chat")}><span class="menu__label">Sampling</span>
      <span class="menu__sub">${preset ? PRESET_NAMES[preset] : "Custom"}</span><${Icon} name="chevron" sm cls="chev is-closed"/></button>
    <${MenuSep}/>
    <button type="button" role="menuitem" class="menu__item" onClick=${() => { close(); showView("models"); }}>
      <span class="menu__label">Models</span><span class="menu__sub">${MS.data ? `${MS.data.models.length} set up` : "Switch, settings"}</span>
      <${Icon} name="chevron" sm cls="chev is-closed"/></button>
  <//>`;
}

// (empty: a new chat - its model card says which model answers, so no model button or context meter up here)
function Header({empty}) {
  const [model, setModel] = useState(false), [opts, setOpts] = useState(false);
  const mBtn = useRef(null), oBtn = useRef(null);
  const name = modelLabel(S.health, {compact: true});   // ("Qwen3.8 Flash Next (Q8_0)": the one label, the quant as named)
  if (isPhone()) {
    return html`<header class="chat-head chat-head--float">
      <button type="button" class="glass-btn" aria-label="Chats" onClick=${() => { S.drawer = true; emit(); }}><${Icon} name="menu"/></button>
      ${empty ? html`<span></span>` : html`<button type="button" ref=${mBtn} class="model-btn model-btn--phone" aria-haspopup="menu" aria-expanded=${String(model)}
        onClick=${() => setModel(!model)}>${name}<${Icon} name="chevron" sm/></button>`}
      ${empty ? null : html`<${ChatPrio}/>`}
      <button type="button" class="glass-btn" aria-label="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button>
      ${empty ? null : html`<${ModelMenu} open=${model} close=${() => setModel(false)} anchor=${mBtn}/>`}
    </header>`;
  }
  return html`<header class="chat-head">
    <div class="chat-head__left">
      ${S.sideOpen ? null : html`
        <button type="button" class="icon-btn" aria-label="Open the sidebar" title="Open the sidebar" onClick=${() => setSide(true)}><${Icon} name="panel-left"/></button>
        <button type="button" class="icon-btn" aria-label="New chat" title="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button>`}
      ${empty ? null : html`<span class="anchor">
        <button type="button" ref=${mBtn} class=${`model-btn${model ? " is-open" : ""}`} aria-haspopup="menu" aria-expanded=${String(model)}
          title=${name} onClick=${() => setModel(!model)}>${name}<${Icon} name="chevron" sm/></button>
        <${ModelMenu} open=${model} close=${() => setModel(false)} anchor=${mBtn}/>
      </span>`}
    </div>
    <div class="chat-head__right">
      ${empty ? null : html`<${ChatPrio}/>`}
      ${empty ? null : html`<${Meter}/>`}
      <span class="anchor">
        <button type="button" ref=${oBtn} class="icon-btn" aria-label="Chat options" title="Chat options" aria-haspopup="menu"
          aria-expanded=${String(opts)} onClick=${() => setOpts(!opts)}><${Icon} name="ellipsis"/></button>
        <${Menu} open=${opts} onClose=${() => setOpts(false)} anchor=${oBtn} label="Chat options" width=${250}>
          <${ChatMenuItems} c=${S.current} close=${() => { setOpts(false); if (oBtn.current) oBtn.current.focus(); }}/>
        <//>
      </span>
    </div>
  </header>`;
}

// ------------------------------------------------------------------ messages
function UserMsg({m, i}) {
  const [copied, setCopied] = useState(false);
  const copy = () => { copyText(m.text, true); setCopied(true); setTimeout(() => setCopied(false), 1500); };
  return html`<div class="you" data-id=${m.id}>
    ${(m.files || []).length || (m.images || []).length ? html`<div class="you__files">
      ${(m.files || []).map((f) => html`<span class="chip"><${Icon} name="attach" sm/>${f.name}</span>`)}
      ${(m.images || []).map((im) => im.url ? html`<img src=${im.url} alt=${im.name || "picture"}/>`
                                            : html`<span class="chip"><${Icon} name="image" sm/>${im.name || "picture"}</span>`)}</div>` : null}
    ${m.text ? html`<div class="you__bubble">${m.text}</div>` : null}
    <div class="you__actions"><span class="you__time">${m.time ? timeStr(m.time) : ""}</span>
      <button type="button" class="icon-btn icon-btn--sm" aria-label="Edit and send again" title="Edit" onClick=${() => editMessage(i)}><${Icon} name="edit" sm/></button>
      <button type="button" class="icon-btn icon-btn--sm" aria-label="Copy" title="Copy" onClick=${copy}><${Icon} name=${copied ? "check" : "copy"} sm/></button>
    </div></div>`;
}

// One MCP tool call in the answer: a compact block (name, state, a one-line preview) that opens to the arguments and the
// result as the model read it.  Its body is built only while open: a result can be 20,000 characters.
const TOOL_STATE = {writing: ["badge--info", "Writing"], running: ["badge--accent", "Running"], done: ["", "Done"],
                    error: ["badge--danger", "Error"], skipped: ["badge--warn", "Not run"]};
const ico = (name) => `<svg class="st-icon st-icon--sm" aria-hidden="true"><use href="${SPRITE}#i-${name}"/></svg>`;
function toolHtml(t, k) {
  const [cls, label] = TOOL_STATE[t.state] || ["", t.state];
  const args = t.arguments == null ? "" : JSON.stringify(t.arguments, null, 2);
  const preview = t.result != null ? t.result : args.replace(/\s+/g, " ");
  let body = "";
  if (t.open) {
    body = `<div class="tool__label">Arguments</div><pre class="tool__pre">${esc(args || "(being written)")}</pre>`;
    if (t.result != null) {
      body += `<div class="tool__label">${t.ok ? "Result" : "Error"}${t.chars ? ` · ${fmt(t.chars)} characters` : ""}` +
              `${t.truncated ? ", cut for the model" : ""}</div><pre class="tool__pre">${esc(t.result)}</pre>`;
    }
  }
  return `<details class="tool" data-tool="${k}" data-state="${esc(t.state)}"${t.open ? " open" : ""}>` +
    `<summary>${ico("tool")}<span class="tool__name" title="${esc(t.name || "")}">${esc(t.tool || t.name || "tool")}</span>` +
    (t.server ? `<span class="tool__server">${esc(t.server)}</span>` : "") +
    `<span class="tool__preview">${esc(preview.slice(0, 200))}</span>` +
    `<span class="badge ${cls}">${esc(label)}</span>${t.ms != null && t.state !== "skipped" ? `<span class="tool__ms">${fmt(t.ms / 1000, 1)} s</span>` : ""}` +
    `${ico("chevron")}</summary><div class="tool__body">${body}</div></details>`;
}
// the answer's text with the tool blocks where the model called them
function answerHtml(m, streaming) {
  if (!m.tools || !m.tools.length) return streaming ? streamingMarkdown(m) : markdown(m.text || "");
  let out = "", pos = 0;
  m.tools.forEach((t, k) => {
    const at = Math.min(Math.max(t.at || 0, pos), m.text.length);
    if (at > pos) out += markdown(m.text.slice(pos, at));
    pos = at;
    out += toolHtml(t, k);
  });
  return out + markdown(m.text.slice(pos));
}

// An answer: painted in place (it repaints up to every frame while it streams), not re-rendered by the page
class Answer extends Component {
  constructor() {
    super();
    this.sig = "";
    this.paint = () => this.update(this.props, true);
    this.onToggle = () => {
      const d = this.det;
      if (d._auto) { d._auto = false; return; }          // our own open/close, not the reader's
      d.dataset.touched = "1";
      const body = d.querySelector(".think__body");
      if (d.open && body.dataset.pending) { body.textContent = this.props.m.reasoning; delete body.dataset.pending; }
    };
    // the answer's numbers (tokens, speed, the prompt read): behind the info button, a tap or a click shows them
    this.info = (open) => {
      const pop = this.pop, btn = this.infoBtn;
      if (!pop || open === !pop.hidden) return;
      pop.hidden = !open;
      btn.setAttribute("aria-expanded", String(open));
      btn.classList.toggle("is-on", open);
      const thread = this.base && this.base.closest(".thread");
      if (thread) thread.classList.toggle("has-pop", open);   // (room under the last answer for it, while open)
      if (open) {
        // (the last answer's would open under the message box: the chat scrolls it into sight above the box)
        const sc = chatView.el, dock = document.querySelector(".chat__dock");
        const over = sc && dock ? pop.getBoundingClientRect().bottom + 12 - dock.getBoundingClientRect().top : 0;
        if (over > 0) sc.scrollBy({top: over, behavior: "smooth"});
        this.away = (e) => { if (!pop.contains(e.target) && !btn.contains(e.target)) this.info(false); };
        this.esc = (e) => { if (e.key === "Escape") { e.stopPropagation(); this.info(false); btn.focus(); } };
        setTimeout(() => document.addEventListener("pointerdown", this.away, true), 0);
        document.addEventListener("keydown", this.esc, true);
      } else {
        document.removeEventListener("pointerdown", this.away, true);
        document.removeEventListener("keydown", this.esc, true);
      }
    };
    this.copy = () => {
      copyText(this.props.m.text, true);
      const use = this.base.querySelector("[data-a=copy] use");
      use.setAttribute("href", `${SPRITE}#i-check`);
      setTimeout(() => use.setAttribute("href", `${SPRITE}#i-copy`), 1500);
    };
  }
  componentDidMount() { painters.set(this.props.m, this.paint); this.update(this.props, true); }
  componentWillUnmount() { this.info(false); if (painters.get(this.props.m) === this.paint) painters.delete(this.props.m); }
  shouldComponentUpdate(np) {
    if (np.m !== this.props.m) return true;
    this.update(np, false);
    return false;
  }
  componentDidUpdate(pp) {
    if (pp.m === this.props.m) return;
    if (painters.get(pp.m) === this.paint) painters.delete(pp.m);
    painters.set(this.props.m, this.paint);
    this.update(this.props, true);
  }
  update({m, last}, force) {
    if (!this.base) return;
    const streaming = !!S.busy && S.busy.msg === m;
    const sig = [m.text.length, (m.reasoning || "").length, (m.tools || []).map((t) => `${t.state}${t.open ? 1 : 0}${t.result != null ? 1 : 0}`).join(),
                 m.error, m.meta, m.stopped, streaming, last, !!S.busy, P.show, turboMark(m)].join("|");
    if (!force && sig === this.sig) return;
    this.sig = sig;
    const det = this.det;
    if (m.reasoning) {
      det.hidden = false;
      const thinkingNow = streaming && !m.text;
      det.querySelector(".think__title").textContent = thinkingNow ? "Thinking…" :
        m.thinkSecs != null ? `Thought for ${fmt(m.thinkSecs, 1)} s` : "Thoughts";
      det.classList.toggle("is-live", thinkingNow);
      const body = det.querySelector(".think__body");
      if (det.open || thinkingNow) body.textContent = m.reasoning;
      else body.dataset.pending = "1";
      // open while it streams (if wanted), closed once the answer starts - unless the reader toggled it themselves
      if (thinkingNow && P.show && !det.dataset.touched && !det.open) { det._auto = true; det.open = true; }
      if (!thinkingNow && det.open && !det.dataset.touched) { det._auto = true; det.open = false; }
    } else {
      det.hidden = true;
    }
    const body = this.body;
    if (m.error) {
      body.innerHTML = `<div class="msg-error"></div>`;
      body.firstChild.textContent = m.error;
    } else if (!m.text && streaming && !(m.tools && m.tools.length)) {
      body.innerHTML = m.reasoning ? "" : `<p class="answer__wait"><span class="dot-pulse"></span></p>`;
    } else {
      patchHtml(body, answerHtml(m, streaming));
    }
    body.classList.toggle("is-streaming", streaming && !!m.text);
    const acts = this.acts;
    // (PLAN-p6-turbo item 3: an answer made in Turbo carries its label - the level and what was bent - so a
    //  lossy answer is never mistaken for an exact one; an exact one carries nothing)
    const mark = acts.querySelector(".answer__turbo");
    const label = turboMark(m);
    mark.hidden = !label;
    if (mark.textContent !== label) mark.textContent = label;
    // (a stop stays in sight; the numbers go behind the info button, a line each)
    acts.querySelector(".answer__meta").textContent = !streaming && m.stopped ? "Stopped" : "";
    const lines = streaming ? [] : (m.meta || "").split(" · ").filter(Boolean).map((t) => t[0].toUpperCase() + t.slice(1));
    this.infoBtn.hidden = !lines.length;
    if (!lines.length) this.info(false);
    if (this.pop.dataset.text !== lines.join("\n")) {
      this.pop.dataset.text = lines.join("\n");
      this.pop.replaceChildren(...lines.map((t) => { const d = document.createElement("div"); d.textContent = t; return d; }));
    }
    acts.querySelector("[data-a=copy]").hidden = streaming || !m.text;
    acts.querySelector("[data-a=regen]").hidden = streaming || !!S.busy || !last;   // the last answer only, when nothing runs
    acts.hidden = streaming;
  }
  render() {
    return html`<article class="answer" data-id=${this.props.m.id}>
      <details class="think" hidden ref=${(e) => { this.det = e; }} onToggle=${this.onToggle}>
        <summary><span class="think__title"></span><${Icon} name="chevron" sm cls="chev"/></summary>
        <div class="think__body"></div></details>
      <div class="answer__body prose" ref=${(e) => { this.body = e; }}></div>
      <div class="answer__actions" ref=${(e) => { this.acts = e; }}>
        <button type="button" class="icon-btn icon-btn--sm" data-a="copy" aria-label="Copy the answer" title="Copy" onClick=${this.copy}><${Icon} name="copy" sm/></button>
        <button type="button" class="icon-btn icon-btn--sm" data-a="regen" aria-label="Write this answer again" title="Regenerate" onClick=${regenerate}><${Icon} name="refresh" sm/></button>
        <span class="anchor">
          <button type="button" class="icon-btn icon-btn--sm" data-a="info" ref=${(e) => { this.infoBtn = e; }} hidden aria-label="About this answer"
            title="Tokens and speed" aria-haspopup="dialog" aria-expanded="false" onClick=${() => this.info(this.pop.hidden)}><${Icon} name="info" sm/></button>
          <div class="answer__pop" role="dialog" aria-label="About this answer" hidden ref=${(e) => { this.pop = e; }}></div></span>
        <span class="answer__meta"></span>
        <span class="answer__turbo" hidden aria-label="This answer was made in Turbo"></span></div>
    </article>`;
  }
}

function Thread() {
  const ms = S.current.messages;
  // a tool block: its open state lives in the message (the answer is rebuilt while it streams), so the click sets it
  const click = (e) => {
    onCodeClick(e);
    const sum = e.target.closest(".tool > summary");
    if (!sum) return;
    e.preventDefault();
    const id = sum.closest(".answer").dataset.id, m = ms.find((x) => x.id === id);
    const t = m && m.tools && m.tools[+sum.parentElement.dataset.tool];
    if (!t) return;
    t.open = !t.open;
    const f = painters.get(m);
    if (f) f();
  };
  return html`<div class="thread" onClick=${click}>
    ${ms.map((m, i) => m.role === "user" ? html`<${UserMsg} key=${m.id} m=${m} i=${i}/>`
                                          : html`<${Answer} key=${m.id} m=${m} last=${i === ms.length - 1} busy=${!!S.busy}/>`)}
  </div>`;
}

// ------------------------------------------------------------------ the message box
let measureCtx = null;
function textWidth(t, el) {
  measureCtx = measureCtx || document.createElement("canvas").getContext("2d");
  const cs = getComputedStyle(el);
  measureCtx.font = `${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
  return measureCtx.measureText(t).width;
}

// the thinking level: a thick bar hovering over the chat by the message box (above it; below it on a new chat's centred
// one), one segment a level - the model's own: GLM's Off, Low, High and Max - and a pill on the one set (that one
// only: a fill up to it read as every level before it chosen too).  A tap, a click or a drag along it sets another (one
// slider: the arrow keys, Home and End too).  On a phone it spans the message box.
function ThinkingBar({bar, below}) {
  const level = thinkingOf(), pill = thinkPill(level), n = pill.n, li = pill.i;
  const titles = thinkTitles();
  const track = useRef(null), dragging = useRef(false);
  const set = (i) => { const l = LEVELS[Math.min(n - 1, Math.max(0, i))]; if (l.id !== thinkingOf()) setThinking(l.id); };
  const from = (x) => { const r = track.current.getBoundingClientRect(); return Math.floor(((x - r.left) / r.width) * n); };
  const down = (e) => { dragging.current = true; e.currentTarget.setPointerCapture(e.pointerId); set(from(e.clientX)); };
  const move = (e) => { if (dragging.current) set(from(e.clientX)); };
  const up = () => { dragging.current = false; };
  const keys = (e) => {
    const to = {ArrowRight: li + 1, ArrowUp: li + 1, ArrowLeft: li - 1, ArrowDown: li - 1, Home: 0, End: n - 1}[e.key];
    if (to == null) return;
    e.preventDefault();
    set(to);
  };
  const cls = `think-bar${isPhone() ? "" : " think-bar--pop"}${below && !isPhone() ? " think-bar--below" : ""}${n > 5 ? " think-bar--many" : ""}`;
  return html`<div ref=${bar} class=${cls} style=${`--n:${n}`}>
    <div ref=${track} class="think-bar__track" role="slider" tabIndex="0" aria-label="Thinking level, for this chat" aria-valuemin="0"
      aria-valuemax=${n - 1} aria-valuenow=${li} aria-valuetext=${`${LEVELS[li].name}: ${LEVELS[li].desc}`}
      style=${`--at:${pill.at}%;--w:${pill.width}%`}
      onPointerDown=${down} onPointerMove=${move} onPointerUp=${up} onPointerCancel=${up} onKeyDown=${keys}>
      <span class="think-bar__fill"></span>
      ${LEVELS.map((l, i) => html`<span class=${`think-bar__seg${i === li ? " is-sel" : ""}`}
        title=${titles[l.id]}>${l.name}</span>`)}
    </div>
  </div>`;
}
function ThinkingPopover({open, close, anchor, below}) {
  const ref = useRef(null);
  useDismiss(open, close, ref, anchor);
  useEffect(() => { if (open && ref.current) { const b = ref.current.querySelector('[role="slider"]'); if (b) b.focus({preventScroll: true}); } }, [open]);
  return open ? html`<${ThinkingBar} bar=${ref} below=${below}/>` : null;
}

function PlusMenu({open, close, anchor, pickFiles}) {
  const servers = (S.mcp.servers || []).length;
  return html`<${Menu} open=${open} onClose=${close} anchor=${anchor} label="Add" align="left" width=${270} cls="plus-menu">
    <${MenuItem} icon="attach" label="Select file" onClick=${() => { close(); pickFiles(); }}/>
    ${servers ? html`<${MenuSep}/>
      <button type="button" role="menuitemcheckbox" aria-checked=${String(P.mcp !== false)} class="menu__item"
        onClick=${() => savePrefs({mcp: P.mcp === false})}>
        <${Icon} name="tool" sm/><span class="menu__label">MCP tools<span class="menu__hint">${S.mcp.tools ? `${fmt(S.mcp.tools)} tools the model may call` : "no server connected yet"}</span></span>
        <span class="switch switch--sm" aria-hidden="true" data-on=${String(P.mcp !== false)}><span class="switch__knob"></span></span></button>` : null}
  <//>`;
}

// this chat's live Turbo (PLAN-turbo-live): a flame beside the thinking speedometer - the toggle and the options
// (drop 1/2/3 experts, skip off/SSD/RAM), changeable mid-conversation; the request carries it every turn, so a
// choice applies from the next turn.  No chat setting = the model's live Turbo (the control panel's) or exact.
export function TurboMenu({open, close, anchor}) {   // (exported for serve/test_dashboard.py: it walks the rendered menu)
  const c = S.current, tb = turboOf(c);
  const pick = (key, value) => { setChatTurbo(turboChoose(c, key, value)); close(); };
  return html`<${Menu} open=${open} onClose=${close} anchor=${anchor} label="Turbo, for this chat" align="left" width=${290} cls="turbo-menu">
    <button type="button" role="menuitemcheckbox" aria-checked=${String(!!tb)} class="menu__item"
      onClick=${() => { setChatTurbo(turboToggle(c)); close(); }}>
      <${Icon} name="bolt" sm/><span class="menu__label">Turbo<span class="menu__hint">lossy speed, this chat only; every other chat stays exact</span></span>
      <span class="switch switch--sm" aria-hidden="true" data-on=${String(!!tb)}><span class="switch__knob"></span></span></button>
    ${tb ? html`<${MenuSep}/>
      <${MenuLabel}>Drop experts<//>
      ${TURBO_DROPS.map((d) => html`<${MenuItem} label=${`drop ${d} of the 10`} sub=${TURBO_DROP_HINT} checked=${tb.drop === d}
        onClick=${() => pick("drop", d)}/>`)}
      ${S.turboSkip === false ? null : html`<${MenuLabel}>Skip slow experts<//>
      ${TURBO_SKIPS.map((s) => html`<${MenuItem} label=${`skip: ${s.name}`} checked=${(tb.skip || "off") === s.id}
        sub=${s.warn ? html`<span>${s.hint} <span class="warn-text">${s.warn}</span></span>` : s.hint}
        onClick=${() => pick("skip", s.id)}/>`)}`}` : null}
  <//>`;
}
export function TurboChip({menu, setMenu, btn}) {   // (exported for serve/test_dashboard.py: it walks the chip)
  if (S.turboLive === undefined) return null;   // (no live Turbo in this engine - Inkling 2, Hy4-Flash - or an older server)
  if (S.turboAvail === false) return null;      // (PLAN-p6-turbo: this model's config does not make Turbo available - no bolt)
  const tb = turboOf(S.current), badge = turboBadge(tb);
  return html`<span class="anchor">
    <button type="button" ref=${btn} class=${`think-chip turbo-chip${tb ? " is-on" : ""}${menu ? " is-open" : ""}`}
      aria-haspopup="menu" aria-expanded=${String(menu)} aria-pressed=${tb ? "true" : "false"}
      aria-label=${tb ? `Turbo on for this chat: ${badge}. Change it` : "Turbo, for this chat"}
      title=${tb ? `Turbo (this chat): ${badge} - trades quality for speed, from the next turn`
                 : "Turbo, for this chat: lossy speed options (drop experts, skip slow ones); off keeps every answer exact"}
      onClick=${() => setMenu(!menu)}><${Icon} name="bolt" sm/><span>${tb ? badge : "Turbo"}</span></button>
    <${TurboMenu} open=${menu} close=${() => setMenu(false)} anchor=${btn}/>
  </span>`;
}

function Composer({center}) {
  const ta = useRef(null), box = useRef(null), file = useRef(null), plusBtn = useRef(null), thinkBtn = useRef(null), turboBtn = useRef(null);
  const [tall, setTall] = useState(false), [plus, setPlus] = useState(false), [think, setThink] = useState(false), [turbo, setTurbo] = useState(false);
  const compactW = useRef(0);
  const text = S.draft;
  const mine = S.busy && S.busy.chat === S.current;
  const canSend = (text.trim() || S.attachments.length) && !S.busy && !S.reload && !S.switching;
  const sw = S.switching ? switchingView(S.switching) : null;   // (P125m: the switch bar; sending waits with it)
  useLayoutEffect(() => {
    const t = ta.current;
    if (!t) return;
    if (!tall) compactW.current = t.clientWidth - 8;
    const need = S.attachments.length > 0 || text.includes("\n") || (!!text && textWidth(text, t) > compactW.current);
    if (need !== tall) { setTall(need); return; }
    t.style.height = "auto";
    t.style.height = `${Math.min(t.scrollHeight, Math.round(innerHeight * 0.4))}px`;
  }, [text, S.attachments.length, tall]);   // (not on every repaint: the chat below must not jump while it streams)
  const keydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing && !coarse()) { e.preventDefault(); send(); }
  };
  const paste = (e) => {
    if (!S.health.images) return;
    const files = [...((e.clipboardData || {}).files || [])].filter((f) => f.type.startsWith("image/"));
    if (files.length) { e.preventDefault(); addFiles(files); }
  };
  const level = thinkingOf(), lv = LEVELS.find((l) => l.id === level) || LEVELS[2];
  return html`<div class="composer-wrap">
    ${S.editIndex != null ? html`<div class="edit-bar"><${Icon} name="edit" sm/><span>Editing a message: sending it replaces the answers after it.</span>
      <button type="button" class="btn btn--secondary btn--sm" onClick=${() => cancelEdit()}>Cancel</button></div>` : null}
    ${sw ? html`<div class=${`switchbar${sw.failed ? " switchbar--failed" : ""}`} role="status">
      ${sw.failed ? null : html`<span class="switchbar__spin" aria-hidden="true"></span>`}
      <span class="switchbar__text">${sw.text}${sw.step ? html` · <code>${sw.step}</code>` : null}</span>
      ${sw.pct != null ? html`<span class="switchbar__bar" aria-hidden="true"><i style=${`width:${sw.pct}%`}></i></span>` : null}
    </div>` : null}
    <form ref=${box} class=${`composer${tall ? " is-tall" : ""}`} onSubmit=${(e) => { e.preventDefault(); send(); }}>
      ${S.attachments.length ? html`<div class="composer__files">${S.attachments.map((a, i) => html`
        <span class="chip chip--file">${a.kind === "image" && a.url ? html`<img src=${a.url} alt=""/>` : html`<${Icon} name=${a.kind === "file" ? "attach" : "image"} sm/>`}
          <span class="chip__name">${a.name}</span>
          <button type="button" class="chip__x" aria-label=${`Remove ${a.name}`} onClick=${() => removeAttachment(i)}><${Icon} name="close" sm/></button></span>`)}</div>` : null}
      <span class="anchor composer__plus">
        <button type="button" ref=${plusBtn} class="icon-btn icon-btn--round" aria-label="Add files, images and tools" title="Add files, images and tools"
          aria-haspopup="menu" aria-expanded=${String(plus)} onClick=${() => setPlus(!plus)}><${Icon} name="plus"/></button>
        <${PlusMenu} open=${plus} close=${() => setPlus(false)} anchor=${plusBtn} pickFiles=${() => file.current.click()}/>
      </span>
      <input type="file" ref=${file} multiple hidden onChange=${(e) => { addFiles(e.target.files); e.target.value = ""; focusInput(); }}/>
      <textarea id="composer-input" ref=${ta} class="composer__input" rows="1" placeholder="Ask anything" aria-label="Ask anything"
        value=${text} onInput=${(e) => { S.draft = e.target.value; emit(); updateCtxMeter(); }} onKeyDown=${keydown} onPaste=${paste}></textarea>
      <div class="composer__tools">
        <span class="anchor">
          <button type="button" ref=${thinkBtn} class=${`think-chip${think ? " is-open" : ""}`} aria-haspopup="dialog" aria-expanded=${String(think)}
            aria-label=${`Thinking: ${lv.name}. Change it`} title="How long the model thinks" onClick=${() => setThink(!think)}>
            <${Gauge} level=${level}/><span>${lv.name}</span></button>
        </span>
        <${TurboChip} menu=${turbo} setMenu=${setTurbo} btn=${turboBtn}/>
        ${mine ? html`<button type="button" class="send send--stop" aria-label="Stop the answer (Esc)" title="Stop (Esc)" onClick=${stopAnswer}>
                   <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="7" y="7" width="10" height="10" rx="2" fill="currentColor"/></svg></button>`
               : html`<button type="submit" class="send" aria-label="Send" title="Send (Enter)" disabled=${!canSend}><${Icon} name="arrow-up"/></button>`}
      </div>
      <${ThinkingPopover} open=${think} close=${() => setThink(false)} anchor=${thinkBtn} below=${center}/>
    </form>
    ${center ? null : html`<p class="composer-note">${note()}</p>`}
  </div>`;
}
function note() {
  if (S.switching) return switchingView(S.switching).failed ? "The new model did not start - the page it failed with " +
                                                            "says why: reload this one to see it."
                 : "The chats stay; send again once it is up.";
  if (S.hint) return S.hint;
  if (S.busy && S.busy.chat !== S.current) return "An answer is being written in another chat.";
  return S.health.mcp_tools && mcpOn() ? "Runs on this machine. Nothing leaves it, unless an MCP tool you turned on reaches the web."
                                       : "Runs on this machine. Nothing leaves it.";
}

// ------------------------------------------------------------------ a new chat: the model, the box, ideas
// the model that answers here: ready or busy, its context, the last answer's speed, images, what it saved - and the Models
// page, to switch to another
function ModelCard({phone}) {
  const h = S.health || {}, m = S.metrics, st = status(true);
  const ready = S.conn === "ok" && st.text === "Idle";
  const last = m && (m.requests || [])[0], sv = m && m.savings;
  const name = modelLabel(h, {compact: true}) || "The model", state = ready ? "Ready" : st.text;
  const pill = html`<span class=${`pill pill--${ready ? "ok" : st.tone}`}><i class="status__dot"></i>${state}</span>`;
  if (phone) {   // (the whole card a button: the name, then its state and the facts on one line, short)
    // (the speed and what it saved; the context size when there is neither yet - a narrow line has room for two)
    let facts = [last && last.decode_tok_s ? `${fmt(last.decode_tok_s, last.decode_tok_s < 10 ? 1 : 0)} tok/s` : null,
                 sv && sv.priced ? `${usd(sv.usd)} saved` : null].filter(Boolean);
    if (!facts.length && h.max_context) facts = [`${ctxfmt(h.max_context)} context`];
    return html`<button type="button" class="model-card model-card--phone" onClick=${() => showView("models")}
        aria-label=${`${name}, ${state}${facts.length ? `, ${facts.join(", ")}` : ""}. Switch model`}>
      <${ModelLogo} model=${h.model} size=${40}/>
      <span class="model-card__text"><span class="model-card__name"><b>${name}</b></span>
        <span class="model-card__line num"><span class="model-card__state" data-tone=${ready ? "ok" : st.tone}><i></i>${state}</span>${
          facts.length ? ` · ${facts.join(" · ")}` : ""}</span></span>
      <${Icon} name="chevron-right" sm/></button>`;
  }
  const facts = [h.max_context ? ["Context", ctxfmt(h.max_context)] : null,
                 last && last.decode_tok_s ? ["Last answer", `${fmt(last.decode_tok_s, 1)} tok/s`] : null,
                 h.model ? ["Images", h.images ? "on" : "off"] : null,
                 sv && sv.priced ? ["Saved", usd(sv.usd)] : null].filter(Boolean);
  return html`<section class="model-card" aria-label="The model">
    <${ModelLogo} model=${h.model} size=${44}/>
    <div class="model-card__text">
      <div class="model-card__name" role="status"><b title=${name}>${name}</b>${pill}</div>
      ${facts.length ? html`<div class="model-card__facts num">${facts.map(([k, v]) => html`<span>${k}<b>${v}</b></span>`)}</div>` : null}
    </div>
    <button type="button" class="btn btn--secondary btn--sm" onClick=${() => showView("models")}><${Icon} name="swap" sm/>Switch model</button>
  </section>`;
}

// ideas to start from
const IDEAS = [
  {icon: "box", label: "A three.js scene in one HTML file",
   q: THREE_SCENE_PROMPT},
  {icon: "code", label: "Explain and improve some code",
   q: "Explain step by step what this code does, then suggest two improvements:\n\n```\n\n```"},
  {icon: "tool", label: "Plan and write a small tool",
   q: "Plan a small Python command-line tool that renames photos by the date they were taken. List the steps, then write it."},
  {icon: "thinking", label: "Explain a topic clearly",
   q: "Summarize the key ideas of mixture-of-experts language models for a curious engineer, in five short paragraphs."},
];
const useIdea = (q) => { S.draft = q; emit(); updateCtxMeter(); focusInput(); };

// a new chat: what are we building, the model that answers it, the box, and ideas to start from
function Greeting({phone}) {
  return html`<div class=${`greeting${phone ? " greeting--phone" : ""}`}>
    <h1>What are we building today?</h1>
    <${ModelCard} phone=${phone}/>
    ${phone ? null : html`<${Composer} center/>`}
    <div class="ideas" role="list" aria-label="Ideas to start with">
      ${(S.turbo && S.turbo.on ? CODING_IDEAS : IDEAS).map((it) => html`<div role="listitem"><button type="button" class="idea" onClick=${() => useIdea(it.q)}>
        <${Icon} name=${it.icon}/><span>${it.label}</span></button></div>`)}
    </div>
  </div>`;
}

// ------------------------------------------------------------------ the page
export function ChatPage() {
  const scroller = useRef(null);
  const [jump, setJump] = useState(false), [drop, setDrop] = useState(false);
  const empty = !S.current.messages.length && S.editIndex == null;
  const phone = isPhone();
  useEffect(() => {
    const s = scroller.current;
    chatView.el = s;
    // (the arrow: whenever the chat does not follow and the end is out of sight)
    chatView.onJump = () => setJump(!!s && S.current.messages.length > 0
      && s.scrollHeight - s.scrollTop - s.clientHeight > (chatView.follow && !chatView.held ? 120 : 8));
    return () => { if (chatView.el === s) chatView.el = null; };
  });
  useEffect(() => { scrollDown(true); }, [S.current]);
  // the chat follows a streaming answer down until its reader takes over - a wheel or a swipe up, or a finger (or the
  // mouse button) held on it - and again once they are back at the end or press the arrow.  (Only the reader's own
  // input stops it: a smooth scroll's first small steps used to count as "still at the end" and pulled it back down.)
  useEffect(() => {
    const s = scroller.current, gap = () => s.scrollHeight - s.scrollTop - s.clientHeight;
    const jump = () => { if (chatView.onJump) chatView.onJump(); };
    let downAt = 0, downTop = 0;
    const hold = () => { chatView.held = true; downAt = performance.now(); downTop = s.scrollTop; jump(); };
    const release = () => {
      if (!chatView.held) return;
      chatView.held = false;
      const tap = performance.now() - downAt < 350 && Math.abs(s.scrollTop - downTop) < 4;   // (a tap on a button)
      if (gap() < 8 || (tap && chatView.follow)) scrollDown(true);
      else { chatView.follow = false; jump(); }
    };
    const wheel = (e) => { if (e.deltaY < 0) { chatView.follow = false; jump(); } };
    const opts = {passive: true}, ends = ["touchend", "touchcancel", "mouseup"];
    s.addEventListener("wheel", wheel, opts);
    s.addEventListener("touchstart", hold, opts);
    s.addEventListener("mousedown", hold, opts);
    for (const t of ends) addEventListener(t, release, opts);
    return () => {
      s.removeEventListener("wheel", wheel, opts);
      s.removeEventListener("touchstart", hold, opts);
      s.removeEventListener("mousedown", hold, opts);
      for (const t of ends) removeEventListener(t, release, opts);
      chatView.held = false;
    };
  }, []);
  const onScroll = () => {
    // (a scroll queued while the chat was on screen can be delivered after the view switched away and the unmount
    // nulled the ref - the W2 gate caught this throwing on a #monitor boot; the same guard as chats.js:356)
    const s = scroller.current;
    if (!s) return;
    const gap = s.scrollHeight - s.scrollTop - s.clientHeight;
    if (s.scrollTop < chatView.lastTop - 2 && gap >= 8) chatView.follow = false;             // moved up: keys, scrollbar
    else if (s.scrollTop > chatView.lastTop && gap < 8 && !chatView.held) chatView.follow = true;   // back down at the end
    chatView.lastTop = s.scrollTop;
    chatView.onJump();
  };
  const files = (e) => [...((e.dataTransfer || {}).types || [])].includes("Files");
  return html`<main class=${`chat${empty ? " chat--empty" : ""}`}
    onDragOver=${(e) => { if (!files(e)) return; e.preventDefault(); setDrop(true); }}
    onDragLeave=${(e) => { if (e.target === e.currentTarget || !e.currentTarget.contains(e.relatedTarget)) setDrop(false); }}
    onDrop=${(e) => { setDrop(false); if (!e.dataTransfer || !e.dataTransfer.files.length) return; e.preventDefault(); addFiles(e.dataTransfer.files); focusInput(); }}>
    <${Header} empty=${empty}/>
    <div class="chat__scroll" ref=${scroller} onScroll=${onScroll}>
      ${empty ? html`<${Greeting} phone=${phone}/>` : html`<${Thread}/>`}
    </div>
    ${jump && !empty ? html`<button type="button" class="jump" onClick=${() => scrollDown(true)} aria-label="Scroll to the latest">
      <${Icon} name="arrow-down" sm/></button>` : null}
    ${empty && !phone ? html`<p class="composer-note composer-note--foot">${note()}</p>` : html`<div class="chat__dock"><${Composer}/></div>`}
    ${drop ? html`<div class="drop" aria-hidden="true"><${Icon} name="attach" lg/><span>Drop files${S.health.images ? " or images" : ""} to attach them</span></div>` : null}
  </main>`;
}
