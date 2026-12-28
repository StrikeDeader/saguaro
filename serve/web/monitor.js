// serve/web/monitor.js - the Monitor: the model's speed and what it is doing now, where its experts live, what fills each
// GPU, the hardware, and the recent requests - all from the server's /metrics (every second) and the engine's STAT lines.
import {html, useState, Fragment} from "./preact.js";
import {GIB, agoShort, api, clock, compact, ctxfmt, fmt, gb, isPhone, kfmt, mbps, modelLabel, store} from "./lib.js";
import {S, copyText, emit, toast} from "./state.js";
import {turboBadge} from "./turbo-core.js";
import {fetchReport, loadNow, reqAll, speculationView, tierShares, waking} from "./server.js";
import {newChat} from "./chats.js";
import {setSide, status} from "./sidebar.js";
import {Icon} from "./ui.js";

// PLAN-conv-titles: the name a conversation is shown by - the client's title or its session's label (`title`,
// which opencode's compactions keep across the session and the summary request carries marked "(compaction)"),
// else the first user message's first words (`words`, as before).  Pure: a page-logic test can run it.
export const convLabel = (c) => ((c && (c.title || c.words)) || "").replace(/^"/, "");

// ------------------------------------------------------------------ a sparkline (nothing drawn when idle: all zeros)
function sparkPath(values, max) {
  const v = (values || []).map((x) => (x == null ? 0 : x));
  if (v.length < 2 || v.every((x) => x === 0)) return null;
  const top = Math.max(max || 0, ...v, 1e-9);
  const d = v.map((x, i) => `${i ? "L" : "M"}${((i / (v.length - 1)) * 100).toFixed(2)},${(30 - (x / top) * 26).toFixed(2)}`).join("");
  return {line: d, area: `${d}L100,32L0,32Z`};
}
const Spark = ({values, max, tone = "", cls = ""}) => {
  const p = sparkPath(values, max);
  return html`<svg class=${`spark ${cls}`} data-tone=${tone} viewBox="0 0 100 32" preserveAspectRatio="none" aria-hidden="true">
    ${p ? html`<path class="spark__area" d=${p.area}/><path class="spark__line" d=${p.line} vector-effect="non-scaling-stroke"/>` : null}</svg>`;
};
// the state badge of a live row (Monitor redesign 3): always the same 84px slot (css .badge.st), so the word
// inside - Thinking, Writing, Reading, Queued, Idle, Paused - never moves the row's columns
const StateBadge = ({tone, text, title}) => html`<span class=${`badge badge--${tone} st`} title=${title}><i class="badge__dot"></i><span class="badge__t">${text}</span></span>`;
// a chat that stepped aside for a request above it (R122) reads "Paused" where its own state would stand
// (ADDENDUM 2; the idle rule's own seconds are the server's setting, so the tooltip leaves N out)
const PAUSED_TIP = "paused for a normal request · resumes after the model goes idle";
const pausedBadge = (c) => (c.paused_for_priority ? ["warn", "Paused", PAUSED_TIP] : null);
// the priority badge (ADDENDUM 1): H / N / L in one narrow fixed slot - the letter never moves the column.
// Requests carry the level they answered at; a Conversations row carries the conversation's OWN level when one
// is set here, its running turn's otherwise (task f1) - and the badge there is a 3-way control (PrioCell below).
const PRIO = {high: ["high", "H", "high priority: it steps longer answers aside and runs first"],
              normal: ["normal", "N", "normal priority"],
              low: ["low", "L", "low priority: it waits its turn behind the others"]};
export const priorityTag = (p) => PRIO[p] || null;
// W3, g9's rule said out loud: the caller's key has a ceiling under the level that was clicked, so the server set
// the level it was allowed and the answer says `capped`. One wording for both controls (the Monitor's row and the
// chat header's), because both would otherwise let the badge quietly disagree with the click.
export function prioCapped(j, who) {
  toast("warn", "The key's ceiling",
        `This API key may not raise a conversation above ${j.priority}, so ${who} is ${j.priority}.`, 6000);
}
const PrioBadge = ({p, via}) => { const x = priorityTag(p);   // (via: the request's key, by its NAME - never the key)
  const tip = x ? (via ? `${x[2]} · via key "${via}"` : x[2]) : null;
  return x ? html`<span class=${`prio prio--${x[0]}`} title=${tip}>${x[1]}</span>` : html`<span class="muted">–</span>`; };
// the Conversations row's control (task f1, ADDENDUM 4): the badge, and on hover/focus/tap the H / N / L
// choices beside it - setting one POSTs the conversation's own priority, which beats what the conversation's
// requests ask for, sticks while it is in a slot or parked (the dot says "set here"), moves a request that is
// still waiting in the queue at once, and an answer running now takes it at its next pause point (from its next
// turn where the engine cannot pause).  W3: the answer may come back `capped` - the key's ceiling is lower than
// what was clicked - and the row then shows the level it was allowed, with a toast that says why.  The server's
// answer is the truth: the row shows it at once and the next /metrics tick confirms it; a failed set says so in a
// toast and the row keeps what the server says.
// Pure model of a row's cell, for the page-logic test.
export function convPrio(c) {
  return {p: c && c.priority != null ? c.priority : null, set: !!(c && c.priority_set)};
}
let prioOpen = null;                  // (one control open at a time, like a menu: the id of its row)
export function PrioCell({c}) {       // (exported: a page-logic test can render the control itself)
  const open = prioOpen === c.id;
  const {p, set} = convPrio(c);
  const x = priorityTag(p);
  const toggle = () => { prioOpen = open ? null : c.id; emit(); };
  const pick = (lvl) => {
    prioOpen = null;
    // (round-1 finding 2) the pick ALWAYS posts: the shown letter can be the running turn's OWN level, and
    // picking that same letter is the pin - the override takes it now, the dot appears, and it sticks when
    // the turn ends instead of reverting to whatever the next request asks for
    api(`api/conversations/${c.id}/priority`, {method: "POST", body: {priority: lvl}})
      .then((j) => {                          // the row shows the server's answer now (the next tick confirms
        const rows = ((S.metrics || {}).live || {}).conversations || [];   //  it: the same level, and the dot)
        const me = rows.find((y) => y.id === c.id);
        if (me) { me.priority = j.priority; me.priority_set = j.priority_set; }
        if (j.capped) prioCapped(j, `#${c.id}`);      // (W3) the key's ceiling held it to j.priority
        emit();
      })
      .catch((e) => toast("error", "The priority did not change", e.message, 4000));
    emit();
  };
  return html`<span class=${`pctl${open ? " is-open" : ""}`}>
    <button type="button" class="pctl__b" aria-haspopup="true" aria-expanded=${String(open)}
      aria-label=${`Conversation #${c.id}: priority`}
      title=${`${x ? x[2] : "no priority of its own yet"}${set ? " - set here: the conversation's own level"
        : " - hover or tap to set the conversation's own"} · click to set`}
      onClick=${toggle}>${x ? html`<span class=${`prio prio--${x[0]}`}>${x[1]}</span>`
        : html`<span class="muted">–</span>`}${set ? html`<i class="prio__set"
        title="set here: the conversation's own priority, kept while it is in the cache"></i>` : null}</button>
    <span class="pctl__opts" role="group" aria-label="set the priority of this conversation">
      ${["high", "normal", "low"].map((lvl) => html`<button type="button" aria-pressed=${String(lvl === p)}
        class=${`prio prio--${lvl}${lvl === p ? " is-on" : ""}`} title=${PRIO[lvl][2]}
        onClick=${() => pick(lvl)}>${PRIO[lvl][1]}</button>`)}</span></span>`;
}
// the flags column (ADDENDUM 3): up to three small icons with tooltips - Turbo, images, tool calls (with their
// count), a loop guard that tripped, drafting off, a thinking level - from whatever of those fields the row
// carries; the column keeps its width whatever is set.  Pure: a page-logic test can run it.
export function flagList(x) {
  if (!x) return [];
  const out = [];
  const tb = turboBadge(x.turbo);
  if (tb) out.push({icon: "bolt", cls: "is-warn", tip: `Turbo (this request): ${tb}`});
  if (x.images) out.push({icon: "image", tip: `the prompt carried ${fmt(+x.images || 1)} image${+x.images === 1 ? "" : "s"}`});
  const tools = +((x.tool_calls != null ? x.tool_calls : x.tools) || 0);
  if (tools > 0) out.push({icon: "tool", n: fmt(tools), tip: `${fmt(tools)} tool call${tools === 1 ? "" : "s"}`});
  if (x.loop_guard) {
    const what = Array.isArray(x.loop_guard) ? x.loop_guard.join(" · ") : String(x.loop_guard);
    out.push({icon: "warning", cls: "is-warn", tip: `Loop guard: ${what}`});
  }
  if (x.spec_off) out.push({icon: "layers", tip: "drafting off: every token from a full model step"});
  if (typeof x.thinking === "string" && x.thinking !== "none") out.push({icon: "thinking", tip: `thinking: ${x.thinking}`});
  return out.slice(0, 3);   // (up to three, whatever is set)
}
const FlagsCell = ({x}) => { const f = flagList(x);
  return f.length ? html`<span class="flags">${f.map((y) => html`<span class=${`flag${y.cls ? ` ${y.cls}` : ""}`}
    title=${y.tip}><${Icon} name=${y.icon}/>${y.n ? html`<b>${y.n}</b>` : null}</span>`)}</span>` : html`<span class="muted">–</span>`; };
// the Turbo a request ran with (PLAN-turbo-live): its options are a flags-column icon with the tooltip
// (the TurboBadge pill this replaces came and went with the answer and moved the status cell; flagList
// carries the same text now)

// ------------------------------------------------------------------ problems worth a line at the top
function Banners({m}) {
  const out = [];
  // (The over-allocation notice line was removed in 1.3.11 (Ken 12-17): its room figure takes MemAvailable, so the
  //  engine's own caches that give way count as used and it fired on configs that fit. The Context bar's red tail
  //  stays. The notice comes back once the engine reports its fixed RAM floor.)
  const rl = m.reload;
  if (rl && (rl.state === "waiting" || rl.state === "running")) {
    out.push(["info", `Reloading the model with a ${ctxfmt(rl.to)} context${rl.state === "waiting" ? ", after the answer being written" : ""}. Requests wait until it is back.`]);
  } else if (rl && rl.state === "failed" && rl.ended && Date.now() / 1000 - rl.ended < 600) {
    out.push(["danger", `The context change did not work: ${rl.error || "the engine did not start"}. It runs with ${ctxfmt(rl.context)} again.`]);
  }
  const eng = m.engine || {};
  if (eng.gpu_commit_capped_gb > 0) {   // (DeepSeek on a Windows APU: the page file kept experts off the GPU)
    out.push(["warn", `${fmt(eng.gpu_commit_capped_gb)} GB of experts stay off the GPU: Windows' page file is too small to hold them there. A page file of ${fmt(eng.pagefile_hint_gb)} GB keeps them on the GPU (System > About > Advanced system settings > Performance > Advanced > Virtual memory), then restart Saguaro.`]);
  }
  const gpus = (m.hardware || {}).gpus || [{index: null, temp: (m.hardware || {}).gpu_temp}];
  for (const g of gpus) {
    if (g.temp != null && g.temp >= 87) out.push(["warn", `${g.index == null || gpus.length === 1 ? "The GPU" : `GPU ${g.index}`} is at ${fmt(g.temp)} °C: it may slow itself down to cool off.`]);
  }
  // the GPU card's restart advice (memory the expert pool could have at the next start) lives here (PROPOSAL
  // change 5: notes and advice go to the tooltip or Banners - this is the slot for it), not under the rows;
  // the Experts card's threshold advice too (change 7)
  const adv = gpuAdvice(m.engine || {}, m.gpu_map);
  if (adv) out.push(["info", adv]);
  if (hasExpertTiers(m.tiers, eng)) {   // (never experts advice on a page whose Experts card shows no tiers)
    const ta = tierAdvice(m.tiers.now, eng);
    if (ta) out.push(["info", ta]);
  }
  // the memory-pressure line (ADDENDUM 7): the machine under the free-RAM floor the engine parks against BY THE
  // ENGINE'S OWN RULE (W2), and the parked conversations over their budget
  for (const [k, t] of memoryPressure(m)) out.push([k, t]);
  if (!out.length) return null;
  return html`<div class="banners">${out.map(([k, t]) => html`<div class=${`callout callout--${k}`} role=${k === "danger" ? "alert" : "status"}>
    <${Icon} name=${k === "info" ? "info" : k === "danger" ? "error" : "warning"} sm/><span>${t}</span></div>`)}</div>`;
}

// ------------------------------------------------------------------ the speed, and what is happening now
// The fixed Throughput card (PLAN-m1-monitor-numbers 2): the labels never change ("Decode · tok/s" - the unit sits in
// the label, so the big figure needs nothing after it), and under each number one fixed-height sub-line of one
// template: Decode "{n} chats · peak {x} · all chats {y}" / "last {z} · peak {x} · all chats {y}", Prefill
// "{n} chats · peak {x}" / "last {z} · peak {x}". A value that does not apply is a "–" in its own slot; nothing here
// ever wraps, grows or changes its wording with the state. The state wording lives in the header pill and the Now
// card; a mostly-cached read's stage and done/new sit on its row there (the U5 read heartbeat).
function Throughput({m}) {
  const live = m.live || {}, h = m.history || {}, last = (m.requests || [])[0], eng = m.engine || {}, tn = m.tiers && m.tiers.now;
  const gen = live.state === "generating";
  const many = live.active > 1;                  // several answers at once (--parallel): their total, the graph's newest point
  const speed = many ? (h.tok_s || []).at(-1) : gen ? live.tok_s : last ? last.decode_tok_s : null;
  // prefill: live is the engine's TOTAL over the prompt tokens read now (not the reused prefix), every chat reading;
  // a read mostly staging its K/V from RAM has no rate yet: the slot shows "–" (U5 read heartbeat, live.read_states)
  const readingN = live.reading_n || 0;
  const rstates = live.read_states || [];
  const rReused = rstates.reduce((s, r) => s + (r.reused || 0), 0);
  const rNew = rstates.reduce((s, r) => s + (r.new || 0), 0);
  const rStaging = rstates.some((r) => r.stage === "stage");
  const mostlyCached = rstates.length > 0 && rReused > rNew;
  const prefill = readingN ? (mostlyCached && (rStaging || !live.prefill_tok_s) ? null : (live.prefill_tok_s || 0)) : null;
  const fresh = tn && tn.time && Date.now() / 1000 - tn.time <= 30;
  // (the time a token takes at the Decode figure beside it - one answer: its own rate's; several at once, the engine's
  //  step time: their total rate is not one answer's pace)
  const ms = many && tn && tn.ms_tok ? tn.ms_tok : speed ? 1000 / speed : null;
  const hit = fresh && tn.vram_hit != null ? 100 * tn.vram_hit : last && last.hit_rate != null ? 100 * last.hit_rate : null;
  const a = sparkPath(h.tok_s), b = sparkPath(h.prefill_tok_s);
  // (the drafters on, and the share of their drafts the model kept: live from the engine's STAT lines, else the last answer's)
  const spec = speculationView(m);
  // PLAN-f8: the highest ONE ANSWER's / ONE READ's speed since Saguaro started (the server's peak_decode /
  // peak_prefill: the highest per-second sample seen - the tokens actually finished in a second, no gating), with
  // the separate engine-total peaks (peak_decode_engine / peak_prefill_engine: the summed rate over several chats
  // at once) in the tooltip as what they are - a reference, not a second headline.  Ken (11-26): the old figures
  // added several chats up (94.7 tok/s over two answers of ~64) and counted a restored prefix as read
  // (171,860 tok/s for tokens the engine never read).
  const peak = m.totals && m.totals.peak_decode, ppeak = m.totals && m.totals.peak_prefill;
  const epeak = m.totals && m.totals.peak_decode_engine, eppeak = m.totals && m.totals.peak_prefill_engine;
  const at = (p) => (p ? new Date(p.time * 1000).toLocaleString([], new Date(p.time * 1000).toDateString() === new Date().toDateString()
    ? {hour: "2-digit", minute: "2-digit"} : {weekday: "short", hour: "2-digit", minute: "2-digit"}) : "");
  const dTitle = (peak ? `The fastest single answer's decode since Saguaro started: ${fmt(peak.tok_s, 1)} tok/s at ${at(peak)} - the tokens it actually emitted in that second.`
    : "The fastest single answer's decode since Saguaro started: one answer's own speed, per second.")
    + (epeak && epeak.tok_s > 0 ? ` All chats decoding at once peaked at ${fmt(epeak.tok_s, 1)} tok/s (a sum, not one answer's speed).` : "");
  const pTitle = "Prompt tokens read per second (the prefill), counting only the tokens read - not the ones reused from the conversation cache. "
    + (ppeak ? `The fastest single prompt read since Saguaro started: ${fmt(ppeak.tok_s, 1)} tok/s at ${at(ppeak)} - the tokens that read actually finished in that second, never a reused / restored one.`
             : "The fastest single prompt read since Saguaro started: the tokens actually read, per second.")
    + (eppeak && eppeak.tok_s > 0 ? ` All reads at once peaked at ${fmt(eppeak.tok_s, 1)} tok/s (a sum, not one read's speed).` : "");
  const writing = gen || many;
  const dSub = writing ? `${fmt(live.writing != null ? live.writing : live.active || 0)} chats` : `last ${speed == null ? "–" : fmt(speed, 1)}`;
  const pSub = readingN ? `${fmt(readingN)} chat${readingN === 1 ? "" : "s"}` : `last ${last && last.prefill_tok_s != null ? fmt(last.prefill_tok_s) : "–"}`;
  const dn = spec.state === "none" || !spec.name || spec.name === "off" ? "" : drafterName(spec.name);
  const specVal = spec.state === "kept" ? fmt(spec.pct, 0) : spec.state === "off" ? "off" : "–";
  // (ui-drafts-kept2: the label is short - "Drafts kept · MTP" was clipped at the KPI width - and the whole
  //  explanation lives in the tooltip: which path drafts, and why a dash can mean nothing drafted yet)
  const specTip = spec.state === "off" ? "No drafter is running for this answer: every token comes from a full model step"
    : `Drafting: a small drafter proposes tokens and the full model checks them. Shown: the drafts the model kept of those offered, live while an answer is written, else the last answer's - or, when that answer offered none, the engine's totals since it started. A dash: nothing drafted yet - MTP drafts on its own for a single chat, but in a batch only while a piped MTP group runs (a few chats at once) or a lookup window fires, so most seconds draft nothing and the figure keeps the running share.${spec.state === "kept" && spec.detail ? ` This answer: ${spec.detail}.` : ""}`;
  return html`<section class="card card--wide" aria-label="Throughput">
    <div class="speeds">
      <div class="speed" title=${dTitle}><span class="lbl"><i class="key key--line"></i>Decode · tok/s</span>
        <span class="hval hval--big"><span class="slot">${speed == null ? "–" : fmt(speed, 1)}</span></span>
        <span class="hsub">${dSub} · peak <b>${peak ? fmt(peak.tok_s, 1) : "–"}</b> · all chats <b>${epeak && epeak.tok_s > 0 ? fmt(epeak.tok_s, 1) : "–"}</b></span></div>
      <div class="speed" title=${pTitle}><span class="lbl"><i class="key key--dash"></i>Prefill · tok/s</span>
        <span class="hval hval--mid"><span class="slot">${prefill == null ? "–" : fmt(prefill)}</span></span>
        <span class="hsub">${pSub} · peak <b>${ppeak ? fmt(ppeak.tok_s) : "–"}</b></span></div>
    </div>
    <div class=${`chart-wrap${a || b ? "" : " is-empty"}`}>
      <div class="chart"><svg class="spark spark--hero" viewBox="0 0 100 32" preserveAspectRatio="none" aria-hidden="true">
        ${a ? html`<path class="spark__area" d=${a.area}/><path class="spark__line" d=${a.line} vector-effect="non-scaling-stroke"/>` : null}
        ${b ? html`<path class="spark__line spark__line--dash" d=${b.line} vector-effect="non-scaling-stroke"/>` : null}</svg>
        <span class="chart__empty">No activity in the last minute</span></div>
      <div class="chart__ax"><span>60 s ago</span><span>now</span></div>
    </div>
    <div class="kpis">
      <div class="kpi" title="Milliseconds per decoded token, from the engine's STAT line while an answer is written"><span class="lbl">Time / token</span>
        <span class="kval"><span class="slot">${ms == null ? "–" : fmt(ms, 1)}</span><span class="u">ms</span></span></div>
      <div class="kpi" title="Share of the routed experts already in VRAM while the answer is written, live from the engine's STAT line, else the last answer's"><span class="lbl">VRAM hit</span>
        <span class="kval"><span class="slot">${hit == null ? "–" : fmt(hit, 1)}</span><span class="u">%</span></span></div>
      <div class="kpi" title=${specTip}><span class="lbl">Kept${dn ? ` · ${dn}` : ""}</span>
        <span class="kval"><span class="slot">${specVal}</span>${spec.state === "kept" ? html`<span class="u">%</span>` : null}</span></div>
      <div class="kpi" title="Requests this server has answered since it started"><span class="lbl">Requests</span>
        <span class="kval"><span class="slot">${m.totals && m.totals.requests != null ? fmt(m.totals.requests) : "–"}</span></span></div>
    </div>
  </section>`;
}

// The Speculation note's drafter: the model drafter alone ("DSpark + Lookup" -> "DSpark"), the lookup only when it drafts alone
function drafterName(name) {
  const parts = String(name || "").split(" + ").filter((p) => p && p !== "Lookup");
  return parts.length ? parts.join(" + ") : name || "";
}

const CHAT_STATES = {queued: ["muted", "Queued"], reading: ["info", "Reading"], thinking: ["accent", "Thinking"],
                     writing: ["accent", "Writing"], tool: ["warn", "Tool call"]};

// the Now rows from /metrics' live.chats, pure (a page-logic test can run it): oldest start first (a stable
// order - it shifts only when a chat starts or ends, never on a tick), one row for every chat queued or with
// the engine whether there are 0, 1 or N of them, and the state counts the counter strip shows (the card
// renders live's own, whose Queued also counts the requests stepped aside for a priority above them)
export function chatsModel(m) {
  const chats = ((m && m.live) || {}).chats || [];
  const rows = [...chats].sort((a, b) => (b.elapsed_s || 0) - (a.elapsed_s || 0));
  const n = {writing: 0, reading: 0, queued: 0};
  for (const c of rows) n[c.state === "queued" ? "queued" : c.state === "reading" ? "reading" : "writing"]++;
  return {rows, n};
}

// The Now card (PLAN-m2-monitor-now): ONE layout for 0, 1 or N chats. A three-cell counter strip - Writing /
// Reading / Queued, a zero muted, Queued counting the requests stepped aside for a priority too (live.queued
// counts those) - and below it a list of fixed-height rows that SCROLL INSIDE the card: .nlist flexes to the box
// the Throughput card sets (.mon__top stretches both to one height, contain:size keeps the list off the card's
// size), so the top row of the page never changes height, more chats scroll instead of growing it, and the
// "+N more" fold and the kv list are gone. A row, in fixed grid tracks: state badge (84px, a stepped-aside one
// reads "Paused"), #conv plus its first words (ellipsised) and tok/s; then the progress meter, generated / max
// compact and the elapsed clock. A value that does not apply is a "–" in its own slot - nothing is inserted or
// removed as the state changes. The U5 read heartbeat lives here: a mostly-cached read shows "staging · done /
// new" in the meta slot, and its per-request figures (the Throughput card once shows the engine's total alone).
function Now({m}) {
  const live = m.live || {}, last = (m.requests || [])[0], cap = (m.context || {}).capacity || {};
  const model = chatsModel(m);
  const convs = Object.fromEntries((live.conversations || []).map((c) => [c.id, c]));
  const cnt = {writing: live.writing != null ? live.writing : model.n.writing,
               reading: live.reading_n != null ? live.reading_n : model.n.reading,
               queued: live.queued != null ? live.queued : model.n.queued};
  const row = (c) => {
    // the conversation id when the server gives one: a resumed turn keeps its chat's label across turns
    const who = c.conv != null ? `#${c.conv}` : (API_NAMES[c.label] || c.label || `chat ${c.id != null ? c.id : ""}`).trim();
    const conv = convs[c.conv];
    const words = convLabel(conv);
    const [tone, text, btitle] = pausedBadge(c) || CHAT_STATES[c.state] || ["muted", c.state];
    const reading = c.state === "reading";
    let pct = null, rate = null, meta, metaDim = "";
    if (reading) {
      if (c.prompt_total) pct = Math.min(100, (100 * (c.prompt_read || 0)) / c.prompt_total);
      rate = c.prefill_tok_s ? fmt(c.prefill_tok_s) : null;
      if (c.read_new != null) {   // U5 read heartbeat: the stage and done/new of the new tokens, every second
        meta = `${c.read_stage === "stage" ? "staging · " : ""}${compact(c.read_done || 0)}`;
        metaDim = ` / ${compact(c.read_new)}`;
      } else if (c.prompt_total) { meta = compact(c.prompt_read || 0); metaDim = ` / ${compact(c.prompt_total)}`; }
      else meta = compact(c.prompt_tokens);
    } else if (c.state === "queued") {
      meta = c.prompt_tokens ? compact(c.prompt_tokens) : "–";
      if (c.prompt_tokens) metaDim = " in line";
    } else {
      pct = c.max_tokens ? Math.min(100, (100 * (c.generated || 0)) / c.max_tokens) : null;
      rate = c.tok_s ? fmt(c.tok_s, 1) : null;
      meta = compact(c.generated || 0);
      if (c.max_tokens) metaDim = ` / ${compact(c.max_tokens)}`;
    }
    if (c.paused_for_priority) rate = null;    // (a stepped-aside answer decodes nothing: the slot holds "–")
    // the tags a fixed row has no column for (until the priority/flags columns come): what they said, in the tooltip
    const tip = [`${who}${words ? ` ${words}` : ""}`,
                 c.priority && c.priority !== "normal" ? `${c.priority} priority` : null,
                 c.key ? `key "${c.key}"` : null,
                 turboBadge(c.turbo) ? `Turbo ${turboBadge(c.turbo)}` : null].filter(Boolean).join(" · ");
    return html`<div class="nrow">
      <${StateBadge} tone=${tone} text=${text} title=${btitle}/>
      <span class="nrow__who" title=${tip}>${c.conv != null ? html`<b>#${c.conv}</b> ` : ""}${words || API_NAMES[c.label] || c.label || ""}</span>
      <span class="slot w5">${rate != null ? rate : "–"}</span>
      <span class="nrow__bar"><span class=${`nmeter${reading ? " nmeter--info" : ""}`} role="progressbar"
        aria-valuenow=${pct == null ? null : Math.round(pct)} aria-valuemin="0" aria-valuemax="100"
        aria-label=${`${who}${words ? ` ${words}` : ""}: ${text}`}><i style=${`width:${pct || 0}%`}></i></span></span>
      <span class="nrow__meta"><span class="slot w6">${meta}</span>${metaDim ? html`<span class="muted">${metaDim}</span>` : null}</span>
      <span class="slot w5 muted">${clock(c.elapsed_s)}</span></div>`;
  };
  return html`<section class="card nowc" aria-label="Now">
    <div class="card__head"><span class="card__title">Now</span><span class="card__sub">${cap.slots ? `${fmt(cap.slots)} slots` : ""}</span></div>
    <div class="counters">${[["Writing", cnt.writing], ["Reading", cnt.reading], ["Queued", cnt.queued]].map(
      ([k, v]) => html`<div class=${`counter${v ? "" : " is-zero"}`}><span class="lbl">${k}</span><b>${fmt(v)}</b></div>`)}</div>
    <div class="nlist">${S.reload ? html`<div class="nempty"><span>Reloading the model</span>
        <span>a ${ctxfmt(S.reload.to)} context - requests wait until it is back</span></div>`
      : model.rows.length ? model.rows.map(row)
      : html`<div class="nempty"><span>Nothing running</span>${last ? html`<span>last answer <b>${fmt(last.output_tokens)}</b>
          tokens · <b>${fmt(last.decode_tok_s, 1)}</b> tok/s · <b>${clock(last.duration_s)}</b></span>`
          : html`<span>no request yet</span>`}</div>`}</div>
  </section>`;
}

// what QFN reports beside the Context bar (PLAN-t6b-stats-ui, a table since PROPOSAL change 6): the RAM its HMEM
// line pinned for the K/V host copies, the context memory its KMEM line budgets on the cards, and each place's last
// turn save on disk (the engine's sess_event=turn_saved) - from the /metrics fields the driver passes through
// (m.engine.context_ram, m.engine.slot_memory, m.context.turn_saves).  ROWS, not sentences (the card lays them out
// as a two-line <dl> and a fixed-layout save table; the wording lives in the markup and tooltips).
// Pure: a page-logic test can run it.
export function contextFacts(eng = {}, C = {}, now = Date.now() / 1000) {
  const out = {pinned: null, budget: null, saves: []};
  const cr = eng.context_ram;
  if (cr && +cr.pinned > 0) out.pinned = {pinned: +cr.pinned, whole: +cr.whole > +cr.pinned ? +cr.whole : 0};
  const sm = eng.slot_memory;
  if (Array.isArray(sm) && sm.length) {
    const lim = sm.reduce((a, c) => a + (+c.total || 0) + (+c.givable || 0), 0);
    const used = sm.reduce((a, c) => a + Math.max(0, (+c.total || 0) - (+c.free || 0)), 0);
    if (lim > 0) out.budget = {used, lim};
  }
  const ts = C.turn_saves;
  if (ts && Object.keys(ts).length) {
    out.saves = Object.entries(ts)
      .map(([place, s]) => ({place, tokens: +s.tokens || 0, bytes: +s.bytes || 0, ms: +s.ms || 0,
                             at: +s.at || 0, age: s.at ? Math.max(0, now - (+s.at || 0)) : null}))
      .sort((a, b) => (b.at || 0) - (a.at || 0));
  }
  return out;
}

// ------------------------------------------------------------------ the context: the ENGINE's context, aggregate in use over what it can hold
// The Context card (PROPOSAL change 6): a headline (used / capacity, compact, the share on the right), ONE 12px
// segmented bar (every chat in a slot split into In VRAM | Streamed in RAM | Parked in RAM, and FREE to the
// capacity - the BINDING limit, named in the sub; and PLAN-ctx-bar-unbacked's red tail at its right edge - the
// part of the configured context the host cannot back now, no legend cell of its own), and a fixed four-column
// legend grid: swatch and label, the tokens, the GB, and the parked conversations' count. Nothing comes or goes
// with the state - a zero shows as a zero and a "–" GB. The explanations that used to be sentences beside the bar
// are the legend cells' tooltips, and QFN's K/V facts (RAM pinned for the host copies, the context memory budgeted
// on the cards, each place's last turn save) sit in a closed disclosure: a two-line <dl> and a fixed-layout table
// of the saves. Without m.context (an engine printing no VRAM lines) the same shape follows the newest request, the
// VRAM window a marker on the bar.
const pct1 = (p) => (p > 0 && p < 0.1 ? "< 0.1" : fmt(p, 1));   // (one precision for context percentages, PROPOSAL 2.3)
const ctxHead = (used, capTok, pctv) => html`<div class="big"><span class="big__n">${compact(used)}<span class="u">/ ${compact(capTok)} tokens</span></span>
  <span class="big__p">${pct1(pctv)}%</span></div>`;
const ctxCell = (s) => html`<div class="lcell" key=${s.k} title=${s.tip}><span class="lbl"><i class=${`sw c-${s.k}`}></i>${s.label}</span>
  <b class="num">${s.n == null ? "–" : compact(s.n)}</b>
  <span class="dim">${[s.b ? `${gb(s.b, 1)} GB` : (s.k === "free" ? "\u00A0" : "–"),
                       s.k === "parked" && s.chats ? `${fmt(s.chats)} chat${s.chats === 1 ? "" : "s"}` : ""].filter(Boolean).join(" · ")}</span></div>`;
const ctxFactsBlock = (f) => {
  if (!f || (!f.pinned && !f.budget && !f.saves.length)) return null;
  return html`<details><summary>K/V memory and turn saves</summary>
    ${f.pinned || f.budget ? html`<dl class="dl">
      ${f.pinned ? html`<dt>RAM pinned for the K/V host copies</dt>
        <dd><span class="slot">${gb(f.pinned.pinned)}</span> GB${f.pinned.whole ? html`<span class="dim"> of ${gb(f.pinned.whole)} if every slot were full</span>` : null}</dd>` : null}
      ${f.budget ? html`<dt>Context memory budgeted on the cards</dt>
        <dd><span class="slot">${fmt(f.budget.used / GIB, 2)}</span><span class="dim"> of ${fmt(f.budget.lim / GIB, 1)} GB</span></dd>` : null}</dl>` : null}
    ${f.saves.length ? html`<div class="twrap"><table class="t t-saves num">
      <colgroup><col/><col style="width:70px"/><col style="width:80px"/><col style="width:66px"/><col style="width:84px"/></colgroup>
      <thead><tr><th class="l" title="Where the engine saved it: the solo session, or a batch slot">Last save</th>
        <th title="Positions its place held when it was saved">Tokens</th>
        <th title="What its K/V weighed on disk">Size</th>
        <th title="How long that save took">Took</th><th title="When it was saved">When</th></tr></thead>
      <tbody>${f.saves.map((s) => html`<tr key=${s.place}><td class="l">${s.place}</td><td>${compact(s.tokens)}</td>
        <td><span class="slot">${fmt(s.bytes / GIB, 2)}</span><span class="u">GB</span></td>
        <td>${fmt(s.ms / 1000, 1)}<span class="u">s</span></td>
        <td class="dim">${s.age == null ? "–" : `${agoShort(s.age)} ago`}</td></tr>`)}</tbody></table></div>` : null}
  </details>`;
}
function ContextCard({m}) {
  const live = m.live || {}, last = (m.requests || [])[0], eng = m.engine || {};
  const max = eng.max_context || 0;
  if (!max) return null;
  // what a chat's cache costs, live from its size: the engine's own bytes per token (QFN Q8: 12672 = 12 QSA
  // layers x 1056 B); without that report no size is claimed (the load-time kv_ram_bytes is a snapshot, not live)
  const kbt = +eng.kv_bytes_token || 0;
  const facts = ctxFactsBlock(contextFacts(eng, m.context || {}));   // (QFN's HMEM/KMEM lines and the turn saves)
  const C = m.context;
  if (C && C.capacity) {   // ---------------- the engine's own bar: what every chat in a slot holds, of what it can hold
    const cap = C.capacity, cu = C.used || {}, pk = C.parked || {}, free = C.free || 0;
    const capTok = cap.tokens || 1, pctv = (100 * (cu.tokens || 0)) / capTok;
    const limit = cap.kind === "memory" ? `limit memory (${cap.which})`
                : `limit ${fmt(cap.slots)} × ${ctxfmt(cap.max_context)} positions`;
    // PLAN-context-panel-held: the saved conversations' session files in the OS page cache - the OS holds them in
    // RAM (a restore reads them from there).  In the PARKED colour, its own cell beside Parked in RAM, and its
    // bytes over the capacity's own bytes for the bar's width; NOT a bar segment and counted off nothing: the
    // OS can drop them at any moment, so the bar and the FREE figure stay the engine's own accounting
    const fc = C.file_cache;
    const fcCell = fc ? {k: "filecache", label: "in RAM (file cache)", n: null, b: fc.bytes,
      tip: "Conversations the engine gave its slot back to, whose session files the OS still holds in RAM: their next turn reads them back from there, not the drive. Not counted against the capacity - the OS can drop them at any moment."} : null;
    const segs = [
      {k: "vram", label: "In VRAM", n: cu.vram_tokens || 0, b: cu.vram_bytes,
       tip: "Positions every chat in a slot holds inside its VRAM window."},
      {k: "ram", label: "Streamed in RAM", n: cu.ram_tokens || 0, b: cu.ram_bytes,
       tip: "Positions past each chat's VRAM window, streamed in from the pinned RAM copies."},
      {k: "parked", label: "Parked in RAM", n: pk.tokens, b: pk.bytes, chats: pk.conversations,
       tip: "Conversations the engine parked in RAM outside its slots; a conversation saved on disk is not counted here."},
      ...(fcCell ? [fcCell] : []),
      {k: "free", label: "Free", n: free, b: 0,
       tip: cap.kind === "memory" ? `Positions still to fill under the engine's memory budget (${cap.which}).`
         : `Positions still to fill: ${fmt(cap.slots)} chats of ${ctxfmt(cap.max_context)} each.`}];
    // the bar's widths: positions where they are known, the file-cache cell's bytes over the capacity's own bytes
    // (the OS holds files, not positions), else a stand-in so a parked tier shows at all
    const capBytes = kbt ? capTok * kbt : 0;
    const w = (s) => (s.n != null ? s.n
      : s.k === "filecache" ? (s.b && capBytes ? Math.min(capTok, Math.max(1, Math.round((s.b / capBytes) * capTok))) : 0)
      : (pk.bytes && s.n == null ? Math.max(1, Math.round((cu.tokens || 0) / 40)) : 0));
    const aria = `${fmt(cu.tokens || 0)} of ${fmt(cap.tokens)} tokens in use on the engine`
      + segs.filter((s) => s.k !== "free" && s.n).map((s) => `, ${s.label.toLowerCase()} ${fmt(s.n)}${s.b ? ` (${gb(s.b, 1)} GB)` : ""}`).join("")
      + (free ? `, free ${fmt(free)}` : "");
    // PLAN-ctx-bar-unbacked + UPDATE 1: the part of the configured context the host cannot back now (the server's
    // `unbacked`: its whole-context K/V less the host copies it already holds, against the RAM it may give - the
    // 4 GiB headroom kept, the give-way-able expert tier counted) is the bar's RED tail -
    // anchored at the RIGHT edge and growing leftwards, NOT appended after the in-use segments: in-use grows from
    // the left, the red fills the unusable tail from the right, and where the two meet the in-use is drawn on top
    // (a conversation that reaches into the red is still shown as in use - that is the risky state).  Its width is
    // the unbacked bytes over the bar's own bytes; no legend cell and no text row (Ken: the monitor stays clean) -
    // the colour and the hover title are all it gets.  Not rendered at all when the server says nothing or
    // everything fits (width 0), on Metal and on CUDA/HIP alike where the numbers exist.
    const ub = C.unbacked || {};
    const ubTok = ub.bytes > 0 && capBytes ? Math.min(capTok, ub.bytes / kbt) : 0;
    return html`<section class="card" aria-label="Context">
      <div class="card__head"><span class="card__title">Context</span><span class="card__sub">${limit}</span></div>
      ${ctxHead(cu.tokens || 0, cap.tokens || 0, pctv)}
      <div class=${ubTok > 0 ? "sbar sbar--tail" : "sbar"} role="img" aria-label=${aria}>
        ${ubTok > 0 ? html`<i class="c-unbacked" style=${`width:${(100 * ubTok) / capTok}%`} title=${
          "not backed by free RAM: a conversation that grows into this may swap"}></i>` : null}
        ${segs.filter((s) => s.k !== "filecache").map((s) => html`<i class=${`c-${s.k}`} style=${`width:${(100 * w(s)) / capTok}%`}></i>`)}
      </div>
      <div class="lgrid">${segs.map(ctxCell)}</div>
      ${facts}</section>`;
  }
  const running = live.state === "reading" || live.state === "generating";
  let prompt = 0, reused = null, written = 0, what = "";
  if (running) {
    prompt = live.prompt_tokens || 0; reused = live.prompt_reused; written = live.generated || 0;
    what = live.active > 1 ? `the newest of ${fmt(live.active)} answers being written` : "the request being answered";
  } else if (last) {
    prompt = last.prompt_tokens || 0; reused = last.reused; written = last.output_tokens || 0; what = "the last request";
  }
  const r = reused == null ? null : Math.min(reused, prompt);
  const used = Math.min(max, prompt + written), free = Math.max(0, max - used), pct = (100 * used) / max;
  const win = +eng.kv_resident || 0, showWin = win > 0 && win < max;
  const segs = [...(r == null ? [] : [{k: "reused", label: "Reused from the cache", n: r,
                                       tip: "Prompt positions the conversation cache already held: not read again."}]),
                {k: "fresh", label: r == null ? "Prompt" : "Read new", n: prompt - (r || 0),
                 tip: "New prompt positions the engine read for it."},
                {k: "written", label: "Written", n: written, tip: "Answer positions written on top of the prompt."},
                {k: "free", label: "Free", n: free, b: 0, tip: `Of the model's ${ctxfmt(max)} context: a chat longer than this is refused.`}];
  for (const s of segs) s.b = kbt && s.k !== "free" ? s.n * kbt : 0;
  const aria = `${fmt(used)} of ${fmt(max)} tokens in use` + segs.map((s) => `, ${s.label.toLowerCase()} ${fmt(s.n || 0)}`).join("");
  return html`<section class="card" aria-label="Context">
    <div class="card__head"><span class="card__title">Context</span><span class="card__sub">${what || ""}</span></div>
    ${ctxHead(used, max, pct)}
    <div class=${`ctx__track${showWin ? " ctx__track--win" : ""}`}>
      ${showWin ? html`<span class="ctx__win" style=${`left:${(100 * win) / max}%`} title=${
        "KV streaming's VRAM window: a chat keeps this many positions' K/V in GPU memory and the rest in RAM"}><span>VRAM window · ${ctxfmt(win)}</span></span>` : null}
      <div class="sbar" role="img" aria-label=${aria}>
        ${segs.map((s) => html`<i class=${`c-${s.k}`} style=${`width:${(100 * (s.n || 0)) / max}%`}></i>`)}</div></div>
    <div class="lgrid">${segs.map(ctxCell)}</div>
    ${facts}</section>`;
}

// ------------------------------------------------------------------ where the experts live (the engine's STAT lines)
// GLM's engine: where each routed expert came from while the model writes; DeepSeek's (maya-ds4): the experts the CPU lane
// computed, what the storage read, the cache's moves and the n-gram memory (Engram) a token; MiniMax's (maya-mm3): the
// experts its CPU lane computed from the pinned pool
const TIER_SETS = {
  glm: [
    {key: "ram_fetch", label: "From RAM", unit: "/tok", digits: 2, tone: "info", sub: "experts pulled over PCIe from RAM"},
    {key: "disk", label: "From SSD", unit: "/tok", digits: 2, tone: "warn", sub: "experts read from the SSD"},
    {key: "promo", label: "Promoted", unit: "/tok", digits: 2, sub: "experts moved into VRAM"},
  ],
  ds4: [
    {key: "ram_fetch", label: "From RAM", unit: "/tok", digits: 2, tone: "info", sub: "experts the CPU computed from RAM"},
    {key: "disk", label: "From SSD", unit: "/tok", digits: 2, tone: "warn", sub: "experts read from the SSD"},
    {key: "promo", label: "Promoted", unit: "/tok", digits: 2, sub: "experts moved into VRAM"},
    {key: "engram_ms", label: "N-gram memory", unit: " ms/tok", digits: 2, sub: "n-gram lookups"},
  ],
  mm3: [
    {key: "ram_fetch", label: "From RAM", unit: "/tok", digits: 2, tone: "info", sub: "experts the CPU computed from pinned RAM"},
    {key: "disk", label: "From SSD", unit: "/tok", digits: 2, tone: "warn", sub: "experts read from the SSD"},
    {key: "promo", label: "Promoted", unit: "/tok", digits: 2, sub: "experts copied into the VRAM cache"},
  ],
  // Hy4-Flash (saguaro-hy4): the experts its CPU lane computed from RAM and its n-gram table's read time a token
  hy4: [
    {key: "cpu", label: "On the CPU", unit: "/tok", digits: 2, tone: "info", sub: "experts the CPU computed from RAM"},
    {key: "engram_ms", label: "N-gram memory", unit: " ms/tok", digits: 2, sub: "the n-gram table's read time"},
  ],
  // Inkling 2 (saguaro-ik2): every expert in VRAM (the resident path), or a tier of them with the rest in pinned RAM -
  // fetched over PCIe by the GPU or computed by the CPU lane (the offload path)
  ik2: [
    {key: "ram_fetch", label: "From RAM", unit: "/tok", digits: 2, tone: "info", sub: "experts the GPUs copied from pinned RAM"},
    {key: "cpu", label: "On the CPU", unit: "/tok", digits: 2, sub: "experts the CPU lane computed from RAM"},
  ],
  // Qwen3.8-Flash-Next (saguaro-qfn, INFO engine_kind=qfn): the CPU computes the experts VRAM does not hold, from
  // RAM or read from the model file; the drafts' windows count too
  qfn: [
    {key: "promo", label: "Promoted", unit: "/tok", digits: 2, sub: "completed expert moves into VRAM per generated token"},
    {key: "ram_fetch", label: "From RAM", unit: "/tok", digits: 1, tone: "info", sub: "experts the CPU computed from RAM"},
    {key: "disk", label: "From SSD", unit: "/tok", digits: 2, tone: "warn", sub: "experts read from the model file"},
  ],
};
export const tierSet = (eng) => TIER_SETS[["ds4", "mm3", "qfn", "hy4", "ik2"].includes(eng && eng.engine_kind) ? eng.engine_kind : "glm"];
// Inkling 2 before its first STAT (the engine's INFO path=: resident / offload / cache): where its experts are
export function ik2Experts(eng) {
  const n = +eng.gpus || 1;
  if (eng.path === "resident") return n > 1 ? `Every expert is in VRAM, split across ${n} GPUs.` : "Every expert is in VRAM on its one GPU.";
  if (eng.path === "offload") return "The experts tokens pick most are in VRAM; the GPU fetches the others from pinned RAM as they are routed, or the CPU computes them there.";
  if (n === 1 && +eng.experts > 0 && +eng.expert_slots >= +eng.experts) return "Every expert is in VRAM on its one GPU.";
  return n > 1 ? `Every expert is in VRAM, split across ${n} GPUs.`
    : "On one 16 GB card part of the experts are streamed from RAM as they are routed; a second card (or a 24 GB one) holds them all.";
}
// whether the Experts card has tier readings to report: no STAT says no, and an Inkling 2 STAT carrying only its
// drafting figures has no expert tiers (the card's own null rule, and the Banners gate on tierAdvice, so advice
// never prints for a card that is not on the page). Pure: Banners, Tiers and a page-logic test can all run it.
export const hasExpertTiers = (t, eng) => !!(t && t.now) &&
  !(eng && eng.engine_kind === "ik2" && t.now.vram_used == null && t.now.ram_used == null);
// the Experts card's threshold advice (PROPOSAL change 7: it left the card for the Banners, where advice belongs;
// it fires only on a live reading, never on a stale one). Pure: Banners and a page-logic test can both run it.
export function tierAdvice(n = {}, eng = {}, now = Date.now() / 1000) {
  const ds4 = eng.engine_kind === "ds4", mm3 = eng.engine_kind === "mm3";
  const qfn = eng.engine_kind === "qfn", hy4 = eng.engine_kind === "hy4";
  const stale = n.time != null && now - n.time > 30;   // a reading from the last answer, not live
  const helper = ds4 && ((n.helper_held || 0) > 0 || (n.helper || 0) > 0 || +eng.helper_allocated_bytes > 0);
  if (ds4) {
    if (stale) return "";
    if (n.disk_mb != null && n.disk_mb >= 500) return "Much of every token is read from the SSD: more RAM keeps more of the model's experts cached, and answers get faster.";
    if (n.vram_hit != null && n.vram_hit < 0.5)
      return helper && !n.helper_dead ? "Most selections miss the primary cache; the helper handles some before CPU fallback."
                   : "Most experts run on the CPU: more VRAM (or a second GPU) keeps more of them on the card.";
    return "";
  }
  if (!stale && n.disk != null && n.disk >= 3)
    return "Many experts are read from the SSD for every token: more RAM, a smaller model or a shorter context makes answers faster.";
  if (!stale && (mm3 || qfn || hy4))   // (MiniMax, QFN, Hy4-Flash: the CPU computes the experts VRAM does not hold)
    return n.vram_hit != null && n.vram_hit < 0.5 ? "Most experts run on the CPU: more VRAM (or a second GPU) keeps more of them on the card." : "";
  if (!stale && n.vram_hit != null && n.vram_hit < 0.85 && (n.ram_fetch || 0) >= 4)
    return "Most misses come from RAM over PCIe: more VRAM (or a second GPU) keeps more experts on the card.";
  return "";
}
// The Experts card (PROPOSAL change 7): a headline (the share of the routed experts in VRAM, and what the CPU
// computes for the engines with a CPU lane), ONE segmented bar, a fixed three-column legend grid (count and GB -
// on QFN the RAM cell reads current / full when the tier shrank, ADDENDUM 6), and the engine's per-token readings
// as mini tiles without sub text: the sentence each tile used to print is its tooltip, and a zero dims its
// sparkline. The advice is the Banners' (tierAdvice); nothing here appears or disappears with the readings.
const ecell = (c) => html`<div class="lcell" key=${c.k} title=${c.tip}><span class="lbl"><i class=${`sw ${c.k}`}></i>${c.label}</span>
  <b class="num">${fmt(c.n)}</b><span class="dim">${c.gb == null ? "\u2013" : `${c.gb} GB`}</span></div>`;
function Tiers({t, eng, now = Date.now() / 1000}) {
  if (eng && eng.engine_kind === "ik2" && !(t && t.now)) {   // (its card before its first STAT, in words only)
    return html`<section class="card" aria-label="Experts">
      <div class="card__head"><span class="card__title">Experts</span>
        <span class="card__sub">${eng.kv ? `KV cache ${String(eng.kv).toUpperCase()}` : ""}</span></div>
      <p class="card__note">${ik2Experts(eng)} Expert counts appear once the model writes.</p>
    </section>`;
  }
  const hy4 = !!(eng && eng.engine_kind === "hy4");
  // (Hy4-Flash: where its experts live is its start's placement (INFO experts / vram_slots) - shown from the start, before
  //  an answer's readings; the others' from their STAT lines)
  if (!(t && t.now) && !(hy4 && +eng.experts > 0)) return null;
  // (STAT lines with no expert tiers - an engine's drafting figures alone: nothing to show here; the null `t` the
  //  hy4 page above is allowed to carry is the card shown from the start, not a tier line to reject)
  if (t && t.now && !hasExpertTiers(t, eng)) return null;
  const ds4 = !!(eng && eng.engine_kind === "ds4");
  const set = tierSet(eng);
  const n = (t && t.now) || {}, h = (t && t.history) || {};
  const helper = ds4 && ((n.helper_held || 0) > 0 || (n.helper || 0) > 0 || +eng.helper_allocated_bytes > 0);
  const helperHeld = n.helper_held != null ? n.helper_held : +eng.helper_slots || 0;
  const age = n.time ? Math.max(0, now - n.time) : null;
  const stale = age != null && age > 30;               // a reading from the last answer, not live
  // VRAM, RAM and the rest on the SSD - DeepSeek's (maya-ds4) the same keys: its RAM the copies or the read-ahead
  const {vu, ru, total, disk, vramGb, ramGb, diskGb} = tierShares(n, eng || {});
  const pc = (x) => (100 * x) / total;
  // ADDENDUM 6: the RAM tier's CURRENT size (its STAT ram_gb) against the FULL size its INFO line claimed, and
  // what the engine said it gave back to keep RAM free (tiers.ram_gaveback_gb, from its log lines). The contrast
  // is only for QFN, the engine whose INFO ram_gb IS the tier and whose STAT is the same tier after a give-back
  // (generate.cpp): Inkling 2's INFO figure is its whole pinned expert set and its STAT's that minus the VRAM
  // expert cache (serve/server.py) - two different quantities, and the 10 GiB between them is no give-back to
  // report; no other engine reports an INFO ram_gb at all, and the gate is safer than a gave > 0 gate because
  // QFN's other relief route shrinks tiers with no line to sum
  const ramPair = !!(eng && eng.engine_kind === "qfn");
  const ramCur = n.ram_gb != null ? +n.ram_gb : null, ramFull = +eng.ram_gb || 0;
  const gave = +(t && t.ram_gaveback_gb) || 0;
  const ramDim = ramPair && ramCur != null && ramFull > 0 && Math.abs(ramCur - ramFull) > 0.05
               ? `${fmt(ramCur, 1)} / ${fmt(ramFull, 1)}`
               : ramGb == null ? null : fmt(ramGb, 1);
  // the RAM cell's tooltip: the full size it shows "current / full" against, and what the engine gave back - the
  // latter named whenever the log said so, not only while the cell still shows "current / full" (a tier re-
  // extended to its full size keeps its history), at the two decimals /metrics rounds the sum to, and in one
  // unit throughout: GiB, as the engine's give-back line and ADDENDUM 6 spell it (both figures are binary)
  const ramTips = [(ramDim != null && ramDim.includes("/")) ? `Full size ${fmt(ramFull, 1)} GiB at the start` : "",
                   gave > 0 ? `${fmt(gave, 2)} GiB given back to keep RAM free` : ""].filter(Boolean);
  const cells = [
    {k: "e-vram", label: helper ? "Primary VRAM" : "VRAM", n: vu, gb: vramGb == null ? null : fmt(vramGb, 1),
     tip: "Routed experts the cards hold."},
    {k: "e-ram", label: ds4 ? "RAM" : "Pinned RAM", n: ru, gb: ramDim,
     tip: (ds4 ? "The experts' RAM copies the CPU lane computes from."
               : "The experts' copies in pinned RAM: the CPU lane computes them there, or the cards fetch them over PCIe.")
       + (ramTips.length ? ` ${ramTips.join("; ")}.` : "")},
    {k: "e-ssd", label: "SSD only", n: disk, gb: diskGb == null ? null : fmt(diskGb, 1),
     tip: "Experts only the model file holds, read as they are routed."}];
  const cpuLane = ["ds4", "mm3", "qfn", "hy4", "ik2"].includes(eng && eng.engine_kind);
  const helperNote = !helper ? null : (n.helper_dead ? "Helper unavailable; its selections fall back to the CPU."
    : `Helper GPU: ${fmt(helperHeld)} profiled cached experts${n.helper == null ? "" : ` · ${fmt(n.helper, 2)} selections / evaluated token`}.`)
    + " The helper pool is separate; CPU backing remains available for fallback.";
  return html`<section class=${`card${stale ? " is-stale" : ""}`} aria-label=${helper ? "Primary cache and RAM backing" : "Experts"}>
    <div class="card__head"><span class="card__title">${helper ? "Primary cache and RAM backing" : "Experts"}</span>
      <span class="card__sub">${fmt(total)} routed · ${age == null ? "no answer yet" : stale ? "last answer" : "live"}</span></div>
    <div class="big"><span class="big__n">${fmt(pc(vu), 1)}%<span class="u">in VRAM</span></span>
      ${cpuLane ? html`<span class="big__p dim">${vu >= total ? "All on the GPU" : "CPU computes the rest"}</span>` : null}</div>
    <div class="sbar" role="img" aria-label=${hy4 ? `Where the experts live: ${fmt(pc(vu), 0)}% in VRAM, ${fmt(pc(ru), 0)}% in RAM, computed on the CPU`
      : `Where the experts live: ${fmt(pc(vu), 0)}% in VRAM, ${fmt(pc(ru), 0)}% in ${ds4 ? "RAM" : "pinned RAM"}, ${fmt(pc(disk), 0)}% on the SSD only`}>
      <i class="e-vram" style=${`width:${pc(vu)}%`}></i><i class="e-ram" style=${`width:${pc(ru)}%`}></i>
      <i class="e-ssd" style=${`width:${pc(disk)}%`}></i></div>
    <div class="lgrid lgrid--3">${cells.map(ecell)}</div>
    <div class=${`mtiles${set.length === 4 ? " mtiles--4" : ""}`}>
      ${set.map((x) => {
        const v = n[x.key];
        let tip = x.sub;
        if ((x.key === "disk" || x.key === "ram_fetch") && v == null && ds4) tip = "not measured on this system";
        else {
          if (x.unit === "/tok" && !x.sub.includes("per generated token")) tip += ", per generated token";
          if (x.key === "engram_ms" && eng && eng.engram_lookups) tip += `: ${fmt(+eng.engram_lookups)} lookups a token`;
          if (x.key === "engram_ms" && n.eg_lookup_rows > 0)   // (its host cache, #522: the share found in RAM)
            tip += `. Its RAM cache: ${fmt(n.eg_cache_rows || 0)} of ${fmt(n.eg_cache_cap || 0)} rows held; ` +
                   `${fmt(n.eg_lookup_rows)} lookups since the start, ${fmt(n.eg_lookup_hits || 0)} found in RAM, ` +
                   `${fmt(n.eg_lookup_reads || 0)} read from the SSD`;
          tip = tip.charAt(0).toUpperCase() + tip.slice(1);
        }
        // (Inkling 2's mode A - lane parity off: drafting, the split - has no CPU lane: every expert runs on a GPU)
        if (x.key === "cpu" && eng && eng.engine_kind === "ik2" && eng.lane === 0)
          tip = "no CPU lane in this mode: every expert runs on a GPU";
        return html`<div class=${`mtile${v != null && v === 0 ? " is-zero" : ""}`} key=${x.key} title=${tip}>
          <span class="lbl">${x.label}</span>
          <b><span class="slot w4">${v == null ? "\u2013" : fmt(v, x.digits)}</span><span class="u">${x.unit.trim()}</span></b>
          <${Spark} values=${(h[x.key] || []).map((y) => (y == null ? 0 : y))} tone=${x.tone || ""}/></div>`;
      })}
    </div>
    ${helperNote ? html`<p class="card__note">${helperNote}</p>` : null}
  </section>`;
}

// ------------------------------------------------------------------ what fills the GPUs (/metrics gpu_map)
// One table-like grid (PROPOSAL change 5): a single header row of uppercase labels, and rows carrying nothing but
// numbers - GPU id over its layers | the memory bar | used GB | load | power | temperature | PCIe in - with fixed
// tracks (css .gtab), so no live value moves a column. A totals row ("All") carries what the System cards' GPU tiles
// used to. The card model is said once in the sub ("4 × Tesla T4 · PCIe Gen3 x16"), because all cards usually are the
// same: a row shows its own name only when the cards differ. The split's age and the pool-lending note live in
// tooltips (the note on the hatched segment), the restart advice in a Banner; opening a row still shows gpuDetail,
// where the descriptive sentences belong. A reading the card does not have - Apple's unified memory without PCIe,
// power or temperature; AMD or Pascal cards read from other sources, and any of them missing one (ADDENDUM 8) - is a
// "–" in the same fixed slot: the row keeps its geometry.  No VRAM lines: NVML's memory, from five GPUs
const GPU_PARTS = [
  {key: "weights", label: "Model weights"}, {key: "kv", label: "KV cache"}, {key: "act", label: "Activations"},
  {key: "prompt", label: "Prompt buffers"}, {key: "tp", label: "Tensor parallel"},
  {key: "drafter", label: "Drafter"}, {key: "pool", label: "Expert pool"}, {key: "helper", label: "Helper experts"},
  {key: "vision", label: "Vision encoder"},
  {key: "rest", label: "CUDA and the rest"}, {key: "other", label: "Other programs"},
];
const GPU_PLAIN_FROM = 5;
const gpuKey = (g) => String(g.index != null ? g.index : `d${g.dev}`);
const gpuLabel = (g) => `GPU ${g.index ?? g.dev}`;
const gpuName = (g) => (g.name || "").replace(/^NVIDIA /, "").replace(/^GeForce /, "").replace(/^AMD /, "").replace(/^Radeon /, "");
// how fresh the engine's split of this card is (PLAN-vram-live): an engine re-prints its VRAM lines when a card's
// split moves, so the age says a stale split - "as measured at the start" only ever stays on a card that cannot move
const gpuAge = (g) => (g.split_age == null ? "" : g.split_age < 90 ? `split as of ${Math.max(1, Math.round(g.split_age))} s ago`
  : `split as of ${Math.round(g.split_age / 60)} min ago`);
const gpuGb = (b) => `${gb(b, b < GIB ? 2 : 1)} GB`;
const gpuList = (gs) => gs.length === 1 ? gpuLabel(gs[0])
  : `GPUs ${gs.slice(0, -1).map((g) => g.index ?? g.dev).join(", ")} and ${gs[gs.length - 1].index ?? gs[gs.length - 1].dev}`;
// the layers a GPU holds, in the row's narrow slot the way the table shows it ("L 0–10", "L 3")
const dsparkEngine = (eng) => eng.engine_kind === "ds4" || eng.engine_kind === "mm3";
function gpuLayers(g) {
  if (!g.layers) return "";
  const [a, last] = g.layers;                       // (every engine reports first-last inclusive)
  return a < 0 || last < a ? "" : last > a ? `L ${a}–${last}` : `L ${a}`;
}
// the cards as the table's sub and the header's model line name them: one clean model said N times
// ("4 × Tesla T4"), every model once when the cards differ ("Apple M4 + RX 9070 XT"), "" when nothing says one.
// Pure: a page-logic test can run it.
export function gpuModelsLine(m) {
  const map = (m && m.gpu_map) || [];
  let names = map.map((g) => gpuName(g)).filter(Boolean);
  if (!names.length) names = String(((m || {}).hardware_static || {}).gpu_name || "").split(" + ")
    .map((s) => gpuName({name: s})).filter(Boolean);
  if (!names.length) return "";
  const uniq = [...new Set(names)];
  return uniq.length === 1 ? (names.length > 1 ? `${names.length} × ${uniq[0]}` : uniq[0]) : names.join(" + ");
}
// the PCIe link, said once when every card has one ("PCIe Gen3 x16"; every card's own stays in its cell's
// tooltip); cards without a PCIe at all - Apple's unified memory - leave the segment out (ADDENDUM 8)
function gpuLinkLine(m, reads) {
  const rs = (reads && reads.length ? reads : ((m || {}).hardware || {}).gpus) || [];
  const links = rs.map((g) => (g.pcie_gen_max || g.pcie_gen)
    ? `Gen${g.pcie_gen_max || g.pcie_gen}${g.pcie_width ? ` x${g.pcie_width}` : ""}` : null);
  if (!rs.length || links.some((l) => l == null)) return "";
  return `PCIe ${[...new Set(links)].join(" + ")}`;
}
// the memory the expert pool could have at the next start (the advice the GPU card's note used to print):
// another program's hold, or a card's free memory, worth N more experts after a restart. "" when the pool is
// already complete, there is no engine split to grow, or nothing is held back.  Pure: a page-logic test can run it.
export function gpuAdvice(eng = {}, map) {
  if (!map || !map.length) return "";
  if (eng.expert_slots && eng.experts && eng.expert_slots >= eng.experts) return "";
  const one = map.length === 1;
  const more = (g, b) => (g.slots && (g.parts || {}).pool ? Math.max(0, Math.floor(b / (g.parts.pool / g.slots))) : 0);
  const where = (gs) => (one ? "this GPU" : gpuList(gs));
  const pools = (gs) => (one ? "the expert pool" : gs.length > 1 ? "their expert pools" : "its expert pool");
  // A dedicated helper (or drafter-only device) has no primary pool to grow on restart.
  const hasPrimaryPool = (g) => g.slots > 0 && (g.parts || {}).pool > 0;
  const others = map.filter((g) => hasPrimaryPool(g) && (g.parts.other || 0) >= 0.5 * GIB);
  if (others.length) {
    const b = others.reduce((a, g) => a + g.parts.other, 0), n = others.reduce((a, g) => a + more(g, g.parts.other), 0);
    return `Other programs hold ${gb(b)} GB on ${where(others)}: with them closed, a restart gives ${pools(others)} about ${fmt(n)} more experts.`;
  }
  const frees = map.filter((g) => hasPrimaryPool(g) && !g.vision_lent && (g.free || 0) >= 2 * GIB);
  if (frees.length) {
    const b = frees.reduce((a, g) => a + g.free, 0), n = frees.reduce((a, g) => a + more(g, g.free - GIB), 0);
    return `${gb(b)} GB of ${where(frees)} are free: a restart gives ${pools(frees)} about ${fmt(n)} more experts.`;
  }
  return "";
}
// memory pressure worth a line at the top (ADDENDUM 7), judged by the ENGINE's own rule (W2, PLAN-w2-ram-alert):
// free RAM under the floor this engine keeps free for parking conversations (engine.park_free_mib) and the
// conversations parked in RAM over their budget. The raw comparison cried wolf on every resident-RAM box: the
// engine's rule (park_policy.hpp's pressure_need) credits back its own pinned RAM - the expert tier and the live
// K/V pool (engine.park_pinned_mib) - a resident engine is meant to hold most of the host, and the parks cannot
// change that; and the credit stops at the hard floor or while the swap moves (severe / swap_high), which the
// engine reports as what it credits right now (engine.park_credit_mib: the share, or 0). The page has no swap
// reading of its own, so the engine's figure is the honest source for the no-credit case (mortar 12-02: 91 GB
// host, 81 GB used - 80 GB of it this engine's own - 10.5 GB free under the 11.5 GB floor: the engine parked
// nothing and the page blamed the other programs forever). An engine that does not report its own share (the
// other engines, older builds) gets no low-RAM line: without a share the page cannot tell the engine's RAM from
// strangers', and silence beats a wrong accusation. Both lines still need a parkable engine: the engine prints
// its park floor on every serve whatever --conversation-cache-mib is, and with 0 nothing can park - budget_bytes
// is its live budget, 0 then, so the low-RAM line keeps the same gate as the parked one. When the line does
// fire it says what is using RAM: "close other programs" only when the other programs' share is big enough to
// lift the reading back over the floor. Pure: a page-logic test can run it.
export function memoryPressure(m = {}) {
  const out = [], hw = m.hardware || {}, eng = m.engine || {}, pk = ((m.context || {}).parked) || {};
  const budget = +pk.budget_bytes > 0;
  const total = +hw.ram_total || 0, used = +hw.ram_used || 0, floor = (+eng.park_free_mib || 0) * (1 << 20);
  const pinned = eng.park_pinned_mib == null ? null : (+eng.park_pinned_mib || 0) * (1 << 20);
  const credit = (+eng.park_credit_mib || 0) * (1 << 20);
  if (budget && total && floor && pinned != null) {
    const free = Math.max(0, total - used), short = floor - free - credit;
    if (short > 0) {   // under the floor even with what the engine credits: its own rule would park against this
      const other = Math.max(0, used - pinned);
      out.push(["warn", other >= short
        ? `RAM is nearly full: ${gb(free)} GB free, under the ${gb(floor)} GB this engine keeps free for parking `
          + `conversations: other programs hold ${gb(other)} GB of the ${gb(used)} GB in use (the engine's own `
          + `${gb(pinned)} GB). Close other programs: as RAM runs short the engine parks more chats and streams `
          + `more K/V, and answers slow down.`
        : `RAM is nearly full: ${gb(free)} GB free, under the ${gb(floor)} GB this engine keeps free for parking `
          + `conversations. This engine's own resident model and cache hold ${gb(pinned)} GB of the ${gb(used)} GB `
          + `in use; other programs only ${gb(other)} GB, and closing them cannot lift RAM back over the floor. `
          + `As RAM runs short the engine parks more chats and streams more K/V.`]);
    }
  }
  if (budget && +pk.bytes > +pk.budget_bytes)
    out.push(["warn", `The conversations parked in RAM are over their budget: ${gb(+pk.bytes)} of ${gb(+pk.budget_bytes)} GB. `
      + "When RAM runs short, the parked conversations are what the engine drops first."]);
  return out;
}
// the KV cache streams from RAM only beyond its VRAM window (DeepSeek's engine: a window as long as the context)
const kvWindow = (eng, ctx) => (+eng.kv_resident > 0 && +eng.kv_resident < ctx ? +eng.kv_resident : 0);
function gpuSegs(g, eng) {
  const p = g.parts || {}, draft = eng.dflash ? "DFlash2" : +eng.mtp ? "MTP" : dsparkEngine(eng) ? "DSpark" : "";
  return GPU_PARTS.filter((d) => (p[d.key] || 0) > 0 || d.key === "pool" || d.key === "kv")
    .map((d) => ({key: d.key, bytes: p[d.key] || 0, label: d.key === "drafter" && draft ? `Drafter (${draft})` : d.label}))
    .concat([{key: "free", label: "Free", bytes: g.free || 0}]);
}
// the temperature colour - the only value in the table that carries a status colour (PROPOSAL 2.7)
const heat = (t) => (t >= 87 ? "is-hot" : t >= 80 ? "is-warm" : "");
function gpuDetail(g, segs, m) {
  const eng = m.engine || {}, live = m.live || {}, last = (m.requests || [])[0];
  const ctx = g.ctx || eng.max_context || 0;
  const inUse = live.state !== "idle" ? (live.prompt_tokens || 0) + (live.generated || 0)
              : last ? (last.prompt_tokens || 0) + (last.output_tokens || 0) : 0;
  const sub = {
    weights: "attention, shared experts and the other dense tensors",
    kv: (kvWindow(eng, ctx) ? `${ctxfmt(kvWindow(eng, ctx))} of ${ctxfmt(ctx)} positions here, the rest in RAM` : `${ctxfmt(ctx)} positions`) +
        (inUse ? ` · ${kfmt(inUse)} in use` : "") + (g.kv_ram ? ` · ${gb(g.kv_ram)} GB pinned in RAM` : ""),
    act: "one token's working buffers",
    prompt: "a long prompt's chunks: their working buffers and the ring the CPU lane's experts stream through",
    tp: g.tp_n > 1 ? `the copies a group of ${g.tp_n} GPUs needs: the tensors each of them holds whole, and its layers' KV cache` : "",
    drafter: [g.drafter ? `weights ${gb(g.drafter, 2)} GB` : "", g.window ? `verify window ${gb(g.window, 2)} GB` : ""].filter(Boolean).join(" · "),
    pool: [g.slots ? `${fmt(g.slots)} expert slots` : "", g.borrow ? `prompts borrow up to ${gb(g.borrow)} GB of it` : ""].filter(Boolean).join(" · "),
    helper: "separate helper expert pool; CPU backing available for fallback",
    vision: g.vision_lent ? "the pool's tail, while it encodes" : g.vision_own ? "the vision tower, in the engine's process" : "its own process",
    rest: "the driver's reserve and context, conversation snapshots and small buffers",
    other: "processes that are not Saguaro's",
    free: (g.free || 0) < 1.5 * GIB ? "kept free for the driver and the sampler" : "unused",
    used: "",
  };
  return html`<div class="gpulegend">${segs.map((s) => html`<div class="gpulegend__item" data-k=${s.key}>
    <i class=${`sw${s.key === "free" ? " sw--free" : ""}`} style=${`--gm-c:var(--gm-${s.key})`}></i><span>${s.label}</span>
    <b class="num">${gpuGb(s.bytes)}</b><span class="gpulegend__sub">${sub[s.key] || ""}</span></div>`)}</div>`;
}
function GpuMap({m}) {
  const [open, setOpen] = useState(store.get("gpu-open", null));   // the row opened (several GPUs), remembered here
  const [focus, setFocus] = useState(null);                        // the legend part a pointer is over (bars dim round it)
  let map = m.gpu_map;
  const hw = m.hardware || {}, reads = hw.gpus || [];
  const plain = !map || !map.length;   // (no VRAM lines: NVML's memory in use, from five GPUs)
  if (plain && reads.length >= GPU_PLAIN_FROM) {
    const names = ((m.hardware_static || {}).gpu_name || "").split(" + ");
    map = reads.map((r, i) => ({index: r.index, name: names.length === reads.length ? names[i] : "", total: r.mem_total || 0,
                                free: Math.max(0, (r.mem_total || 0) - (r.mem_used || 0)), parts: {used: r.mem_used || 0}}));
  }
  if (!map || !map.length) return null;
  const eng = m.engine || {}, live = m.live || {}, one = map.length === 1, fold = !one && !plain;
  const byIndex = Object.fromEntries(reads.map((r) => [String(r.index), r]));
  const differ = new Set(map.map((g) => gpuName(g))).size > 1;     // (the row carries its name only when the cards differ)
  const rows = map.map((g) => ({g, key: gpuKey(g), read: byIndex[String(g.index)],
                                segs: plain ? [{key: "used", label: "In use", bytes: g.parts.used}, {key: "free", label: "Free", bytes: g.free}] : gpuSegs(g, eng)}));
  const isOpen = (r) => !plain && (one || r.key === open);
  const sum = (f) => map.reduce((a, g) => a + (f(g) || 0), 0);
  const total = sum((g) => g.total), used = sum((g) => g.total - (g.free || 0));
  const reading = live.state === "reading";
  // the key: each part's GB over all the GPUs
  const tot = {}, label = {};
  for (const r of rows) for (const s of r.segs) { tot[s.key] = (tot[s.key] || 0) + s.bytes; label[s.key] = s.label; }
  // the "All" row: what the System cards' GPU tiles used to carry - the server's own aggregates (its gpu_* readings
  // are the total, the mean of the loads, the hottest temperature), else the same over the per-card readings
  const agg = (k, how) => {
    const v = reads.map((r) => r[k]).filter((x) => x != null);
    if (!v.length) return null;
    return how === "avg" ? v.reduce((a, b) => a + b, 0) / v.length
         : how === "max" ? Math.max(...v) : v.reduce((a, b) => a + b, 0);
  };
  const all = {
    util: hw.gpu_util != null ? hw.gpu_util : agg("util", "avg"),
    power: hw.gpu_power != null ? hw.gpu_power : agg("power", "sum"),
    plim: hw.gpu_power_limit != null ? hw.gpu_power_limit : agg("power_limit", "sum"),
    temp: hw.gpu_temp != null ? hw.gpu_temp : agg("temp", "max"),
    rx: hw.gpu_pcie_rx_mb != null ? hw.gpu_pcie_rx_mb : agg("pcie_rx_mb", "sum"),
  };
  const pick = (k) => { const v = open === k ? null : k; setOpen(v); store.set("gpu-open", v); };
  // a metered cell (Load, Power): the number and unit over a 44px mini meter, which says what the old
  // "load"/"W" words said; a reading the card does not have is a "–" with the meter empty, same slot (ADDENDUM 8)
  const metered = (v, unit, frac, title) => html`<span class="r"><span class="cellm" title=${title}>
    <span>${v == null ? "–" : v}</span>${v == null ? null : html`<span class="u">${unit}</span>`}
    <span class="mini"><i style=${`width:${Math.max(0, Math.min(100, (frac || 0) * 100))}%`}></i></span></span></span>`;
  const cell = (v, unit, title) => html`<span class="r" title=${title}>${v == null ? html`<span class="muted">–</span>` : html`<span>${v}</span><span class="u">${unit}</span>`}</span>`;
  return html`<section class="card gpumap" aria-label=${one ? "What fills the GPU" : "GPUs"}>
    <div class="card__head"><span class="card__title">${one ? "What fills the GPU" : "GPUs"}</span>
      <span class="card__sub">${[gpuModelsLine(m), gpuLinkLine(m, reads),
                                 map.some((g) => g.measured === "start") ? "as measured at the start" : ""].filter(Boolean).join(" · ")}</span></div>
    ${one || plain ? null : html`<div class="legend legend--sm" onPointerLeave=${() => setFocus(null)}>
      ${GPU_PARTS.map((d) => d.key).concat(["free"]).filter((k) => tot[k] > 0).map((k) => html`
        <span class="legend__item" onPointerOver=${() => setFocus(k === "free" ? null : k)}>
          <i class=${`sw${k === "free" ? " sw--free" : ""}`} style=${`--gm-c:var(--gm-${k})`}></i>${label[k]} <b class="num">${gpuGb(tot[k])}</b></span>`)}</div>`}
    <div class="gtab" data-focus=${focus || undefined} onPointerLeave=${() => setFocus(null)}>
      <div class="ghead">${["GPU", "Memory", "Used GB", "Load", "Power", "Temp", "PCIe in"].map((x) => html`<span class="lbl">${x}</span>`)}</div>
      ${rows.map((r) => {
        const g = r.g, rd = r.read || {}, p = g.parts || {}, o = isOpen(r);
        // what this card is doing right now: a prompt borrows the pool's tail; the vision encoder borrows the pool itself
        const lentB = reading && !g.vision_lent && g.borrow > 0 && p.pool > 0 ? Math.min(g.borrow, p.pool) : 0;
        const lent = lentB && p.pool ? Math.min(100, (100 * lentB) / p.pool) : 0;
        const segTitle = (s) => s.key === "pool" && g.vision_lent
          ? `The vision encoder has ${gb(p.vision || g.lendable)} GB of it while it encodes`
          : s.key === "pool" && lentB ? `Reading a prompt: the pool lends it up to ${gb(lentB)} GB (hatched)`
          : `${s.label} · ${gpuGb(s.bytes)}`;
        const id2 = [differ ? gpuName(g) : "", gpuLayers(g)].filter(Boolean).join(" · ");
        const rtitle = [gpuAge(g) || (g.measured === "start" ? "split as measured at the start" : ""),
                        fold ? "open to see what fills it" : ""].filter(Boolean).join(" · ");
        const cells = html`
          <span class="grow__id"><b>${gpuLabel(g)}</b><span class="dim">${id2}</span></span>
          <span class="gbar" role="img" aria-label=${`${gpuLabel(g)}: ` + r.segs.map((s) => `${s.label} ${gpuGb(s.bytes)}`).join(", ") + (gpuAge(g) ? `, ${gpuAge(g)}` : "")}>
            ${r.segs.map((s) => html`<i data-k=${s.key} style=${`--gm-c:var(--gm-${s.key});width:${(100 * s.bytes) / (g.total || 1)}%`} title=${segTitle(s)}>
              ${s.key === "pool" ? html`<i class="gbar__lent" style=${`width:${lent}%`}></i>` : null}</i>`)}</span>
          <span class="r"><b>${gb(Math.max(0, g.total - (g.free || 0)))}</b><span class="dim"> / ${gb(g.total, 0)}</span></span>
          ${metered(rd.util == null ? null : fmt(rd.util), "%", rd.util / 100,
                    "The share of time a GPU kernel is running: 100% while an answer is written; the power says how hard it really works")}
          ${metered(rd.power == null ? null : fmt(rd.power), "W", rd.power_limit != null ? rd.power / rd.power_limit : null,
                    rd.power_limit != null ? `${fmt(rd.power)} W of a ${fmt(rd.power_limit)} W limit` : null)}
          <span class="r">${rd.temp == null ? html`<span class="muted">–</span>` : html`<span class=${heat(rd.temp)}>${fmt(rd.temp)}<span class="u">°C</span></span>`}</span>
          ${cell(rd.pcie_rx_mb == null ? null : mbps(rd.pcie_rx_mb), "MB/s",
                 rd.pcie_gen_max || rd.pcie_gen ? `PCIe Gen${rd.pcie_gen_max || rd.pcie_gen}${rd.pcie_width ? ` x${rd.pcie_width}` : ""}` : null)}`;
        return html`<div class="gpurow" key=${r.key}>
          ${fold ? html`<button type="button" class="grow" aria-expanded=${String(o)} title=${rtitle} onClick=${() => pick(r.key)}>${cells}</button>`
                 : html`<div class="grow" title=${rtitle}>${cells}</div>`}
          ${o ? html`<div class="gpurow__detail">${gpuDetail(g, r.segs, m)}</div>` : null}</div>`;
      })}
      ${one ? null : html`<div class="grow grow--tot">
        <span class="grow__id"><b>All</b><span class="dim"></span></span>
        <span class="gbar" style="visibility:hidden"></span>
        <span class="r"><b>${gb(used)}</b><span class="dim"> / ${gb(total, 0)}</span></span>
        ${cell(all.util == null ? null : fmt(all.util), "%", "the mean of the cards")}
        ${cell(all.power == null ? null : fmt(all.power), all.plim != null ? ` / ${fmt(all.plim)} W` : "W", "all cards together")}
        <span class="r" title="hottest card">${all.temp == null ? html`<span class="muted">–</span>` : html`<span class=${heat(all.temp)}>${fmt(all.temp)}<span class="u">°C</span></span>`}</span>
        ${cell(all.rx == null ? null : mbps(all.rx), "MB/s", "to the GPUs, all cards together")}</div>`}
    </div>
  </section>`;
}

// ------------------------------------------------------------------ the machine: the six-tile System strip
// (PROPOSAL change 8) GPU load, GPU power, PCIe to the GPUs, CPU, RAM, disk read - a label, a value with its unit
// and a 24px sparkline, in six fixed tiles (6 across, 3 below 1020px, 2 on a phone), so no live value moves the
// strip. VRAM and GPU temperature are gone: the GPU table shows both per card and in its totals row. The sub
// lines the old hardware cards carried ("mean of 4 cards", cores and threads, "pinned for experts", the write
// rate) became the tile's tooltip; one unit and one precision a tile (M1's slots and mbps, GB at 1 decimal),
// and a reading the server does not send is a "–" in the slot.
// the CPU's name as a tooltip says it: no "(R)", no "(C)", no "@ 2.20GHz", no vendor in front of the brand
const cpuName = (name) => String(name || "").replace(/\((?:R|C)\)/gi, "").replace(/ ?\bCPU\b/i, "")
  .replace(/^\s*(intel|amd)\s+/i, "").replace(/\s*@.*$/, "").replace(/\s+/g, " ").trim();
const SYSTEM = [
  {key: "load", label: "GPU load", series: "gpu_util", max: 100,
   tip: "NVIDIA's counter: the share of time any GPU kernel is running. While Saguaro answers it reads 100% - between bursts of work the GPU waits (inside a kernel) for experts from RAM and the CPU. Power shows how hard it really works."},
  {key: "power", label: "GPU power", series: "gpu_power"},
  {key: "pcie", label: "PCIe to GPUs", series: "gpu_pcie_rx_mb", tone: "info"},
  {key: "cpu", label: "CPU", series: "cpu", max: 100},
  {key: "ram", label: "RAM", series: "ram_used", tone: "info"},
  {key: "disk", label: "Disk read", series: "disk_read_mb", tone: "info"},
];
function System({m}) {
  const hw = m.hardware || {}, st = m.hardware_static || {}, eng = m.engine || {}, h = m.history || {};
  const gpus = hw.gpus || [], multi = gpus.length > 1;
  const cards = multi ? `${fmt(gpus.length)} cards` : gpuModelsLine(m) || "the card";
  const gen = hw.gpu_pcie_gen_max || hw.gpu_pcie_gen;
  const link = gpuLinkLine(m, gpus);
  const v = {
    load: [hw.gpu_util == null ? null : fmt(hw.gpu_util), "%",
           [multi ? `mean of ${cards}` : cards, SYSTEM[0].tip].filter(Boolean).join(" · ")],
    power: [hw.gpu_power == null ? null : fmt(hw.gpu_power),
            hw.gpu_power_limit != null ? ` / ${fmt(hw.gpu_power_limit)} W` : "W",
            multi ? `all ${cards}` : cards],
    pcie: [hw.gpu_pcie_rx_mb == null ? null : mbps(hw.gpu_pcie_rx_mb), "MB/s",
           [link ? (multi ? `${link} on every card` : link) : "",
            gen && hw.gpu_pcie_gen && hw.gpu_pcie_gen < gen ? `waiting at Gen${hw.gpu_pcie_gen} between requests` : ""].filter(Boolean).join(" · ")],
    cpu: [hw.cpu == null ? null : fmt(hw.cpu), "%",
          [cpuName(st.cpu_name), st.cores ? `${fmt(st.cores)} cores` : "", st.threads ? `${fmt(st.threads)} threads` : ""].filter(Boolean).join(" · ")],
    ram: [hw.ram_used == null ? null : gb(hw.ram_used), hw.ram_total != null ? ` / ${gb(hw.ram_total, 0)} GB` : "GB",
          eng.ram_gb ? `${fmt(+eng.ram_gb, 1)} GB pinned for experts` : ""],
    disk: [hw.disk_read_mb == null ? null : mbps(hw.disk_read_mb), "MB/s",
           hw.disk_read_mb == null ? (st.psutil ? "" : "needs psutil (setup installs it)")
             : hw.disk_write_mb == null ? "" : `write ${fmt(hw.disk_write_mb, 1)} MB/s`],
  };
  const maxFor = {power: hw.gpu_power_limit, ram: hw.ram_total};
  return html`<h2 class="mon__h2">System</h2>
    <div class="sys">${SYSTEM.map((x) => {
      const [val, unit, tip] = v[x.key];
      return html`<div class="sys__tile" key=${x.key} title=${tip || null}><span class="lbl">${x.label}</span>
        <span class="tval"><span class="slot">${val == null ? "–" : val}</span>${unit ? html`<span class="u">${unit}</span>` : null}</span>
        <${Spark} values=${h[x.series]} max=${maxFor[x.key] || x.max} tone=${x.tone || ""}/></div>`;
    })}</div>`;
}
// the header's static model line (PROPOSAL change 8): "{model} · {quant} · {GPUs} · Saguaro {version}" - the
// old subtitle ("The model, its experts and this machine, live.") said nothing a live page needed. Every part
// is what the server reports; a part it does not report is left out, and while there are no metrics yet the
// line just keeps its height (the header has no other live text: the state is the pill, the figures the cards).
// Pure: a page-logic test can run it.
export function monitorModelLine(m) {
  const eng = (m || {}).engine || {};
  const {name, quant} = modelLabel(eng);
  const parts = [];
  if (quant) parts.push(quant);
  const gpus = gpuModelsLine(m);
  if (gpus) parts.push(gpus);
  if (eng.saguaro_version) parts.push(`Saguaro ${eng.saguaro_version}`);
  return {name: name || "", parts};
}

// ------------------------------------------------------------------ recent requests
const API_NAMES = {web: "Chat", openai: "OpenAI", anthropic: "Anthropic"};
const FINISH = {stop: ["ok", "Done"], length: ["ok", "Max tokens"], cancel: ["warn", "Stopped"], disconnect: ["warn", "Closed"], error: ["danger", "Error"]};
// the card's footer strip (PROPOSAL change 4): fixed label/value pairs replacing the one long sentence -
// "Since Sat 15:31 MST · Read 798k at 241 tok/s · Reused 115M · Written 441k at 51.0 tok/s · Loop guard 1
// repeated tool call"; the loop guard's full story (what it did about each loop) lives in that item's tooltip.
// Each item is {parts: [[text, bold], ...], title}; empty without a server history.  Pure: a page-logic test can run it.
export function totalsStrip(t, lg = {}) {
  if (!t || !t.requests) return [];
  const since = new Date(t.since * 1000).toLocaleString([], {weekday: "short", hour: "2-digit", minute: "2-digit"});
  const read = t.prompt_tokens - t.reused;
  // the wall seconds during which at least one prompt was read / one answer written (read_s, decode_s): under
  // overlap the summed prompt_ms / decode_ms would add the same wall second once per chat (an older server: ms only)
  const readS = t.read_s != null ? t.read_s : t.prompt_ms / 1000, writeS = t.decode_s != null ? t.decode_s : t.decode_ms / 1000;
  const out = [{parts: [["Since ", 0], [since, 1]]},
               {parts: [["Read ", 0], [compact(read), 1]]
                .concat(readS > 0 && read > 0 ? [[" at ", 0], [fmt(read / readS), 1], [" tok/s", 0]] : []),
                title: "every request's tokens over all their time: a mean over the requests since the start, " +
                       "not one answer's pace (Throughput shows that)"},
               {parts: [["Reused ", 0], [compact(t.reused), 1]]},
               {parts: [["Written ", 0], [compact(t.output_tokens), 1]]
                .concat(writeS > 0 && t.output_tokens > 0 ? [[" at ", 0], [fmt(t.output_tokens / writeS, 1), 1], [" tok/s", 0]] : []),
                title: "every request's tokens over all their time: a mean over the requests since the start, " +
                       "not one answer's pace (Throughput shows that)"}];
  // the loop guard: the loops it saw and what it did about them (/metrics' loop_guard_* counters, here only; the
  // request rows say where), or that it is off
  const did = [[lg.penalised, "cut with a short penalty"], [lg.thinking_closed, "closed the thinking"],
               [lg.stopped, "ended the answer"]].filter(([n]) => n > 0).map(([n, s]) => `${fmt(n)} ${s}`);
  // (and across turns: a tool call made again and again with the same result, a note after it)
  const tools = [lg.tool_repeats ? `${fmt(lg.tool_repeats)} repeated tool call${lg.tool_repeats === 1 ? "" : "s"} noted` : "",
                 lg.tool_blocked ? `${fmt(lg.tool_blocked)} blocked` : "",
                 lg.kept_going ? `${fmt(lg.kept_going)} kept going` : "",
                 lg.collapsed ? `${fmt(lg.collapsed)} prompt${lg.collapsed === 1 ? "" : "s"} without the repeats` : ""]
    .filter(Boolean).join(", ");
  const detail = [did.length ? `what it did: ${did.join(", ")}` : "", tools].filter(Boolean).join(" · ");
  if (lg.detected) out.push({parts: [["Loop guard ", 0], [fmt(lg.detected), 1], [lg.detected === 1 ? " loop seen" : " loops seen", 0]],
                             title: detail || "it watched every answer and cut nothing"});
  else if (lg.tool_repeats) out.push({parts: [["Loop guard ", 0], [fmt(lg.tool_repeats), 1], [" repeated tool call", 0]], title: detail || null});
  else if (tools) out.push({parts: [["Loop guard ", 0], [tools, 1]], title: detail || null});
  else if (lg.on === false) out.push({parts: [["Loop guard ", 0], ["off", 1]], title: "no answer is watched for repeated text"});
  return out;
}
const TotalsStrip = ({items}) => items.length ? html`<div class="foot">${items.map((it) => html`<span title=${it.title}>
  ${it.parts.map(([s, b]) => (b ? html`<b>${s}</b>` : s))}</span>`)}</div>` : null;
// the fixed Requests table (PROPOSAL change 4 + ADDENDUM 1/3): Prio | Time | Status | API | Prompt | Reused |
// Prefill | Output | Decode | VRAM hit | Took | Flags.  Status is a dot plus a word with no pill for a finished
// answer (the pill stays for the states that are not "Done"), API has its muted column, Reused is the share of
// the prompt the cache held (shorter and more telling than the count), Took is m:ss; the old Loop guard and
// Turbo badges moved into the fixed flags column.
function Requests({m}) {
  const requests = m.requests || [], kept = m.requests_kept == null ? requests.length : m.requests_kept;
  const rows = requests.slice(0, reqAll.on ? requests.length : 12);
  return html`<section class="card" aria-label="Recent requests">
    <div class="card__head"><span class="card__title">Recent requests</span>
      ${kept > 12 ? html`<button type="button" class="btn btn--secondary btn--sm" onClick=${() => { reqAll.on = !reqAll.on; emit(); }}>
        ${reqAll.on ? "Show fewer" : `Show all ${fmt(kept)}`}</button>` : null}</div>
    <div class=${`twrap${reqAll.on ? " is-all" : ""}`}><table class="t t-req num">
      <colgroup><col style="width:28px"/><col style="width:88px"/><col style="width:96px"/><col style="width:76px"/><col/>
        <col style="width:76px"/><col style="width:76px"/><col style="width:70px"/><col style="width:70px"/><col style="width:76px"/><col style="width:64px"/><col style="width:56px"/></colgroup>
      <thead><tr><th title="The queue level it answered at: H high, N normal, L low">P</th><th class="l">Time</th><th class="l">Status</th>
        <th class="l">API</th><th title="Prompt tokens the request sent">Prompt</th>
        <th title="Share of the prompt the conversation cache already held">Reused</th>
        <th title="New prompt tokens read per second (the reused ones not counted)">Prefill</th><th>Output</th>
        <th title="Answer tokens written per second">Decode</th>
        <th title="While writing the answer: the share of the routed experts that were already in VRAM">VRAM hit</th>
        <th title="Wall time from the request arriving to its last token">Took</th><th class="l">Flags</th></tr></thead>
      <tbody>${rows.length ? rows.map((r) => {
        const [tone, text] = FINISH[r.finish] || ["muted", r.finish || "–"];
        const t = new Date(r.time * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"});
        const pre = r.prefill_tok_s != null ? r.prefill_tok_s
          : r.prompt_ms > 0 && r.prompt_tokens > (r.reused || 0) ? (r.prompt_tokens - (r.reused || 0)) / (r.prompt_ms / 1000) : null;
        return html`<tr key=${`${r.time}-${r.api || ""}-${r.output_tokens}`}>
          <td><${PrioBadge} p=${r.priority} via=${r.key}/></td>
          <td class="l">${t}</td>
          <td class="l">${r.finish === "stop" ? html`<span class="dot d-ok"></span>${text}`
            : r.finish == null ? html`<span class="dot d-muted"></span>${text}`
            : html`<span class=${`badge badge--${tone}`}>${text}</span>`}</td>
          <td class="l muted">${API_NAMES[r.api] || r.api || "–"}</td>
          <td>${fmt(r.prompt_tokens)}</td>
          <td>${r.reused != null && r.prompt_tokens ? html`<span class="slot">${fmt((100 * r.reused) / r.prompt_tokens, 1)}</span><span class="u">%</span>` : "–"}</td>
          <td title="New prompt tokens read per second: its own wall time from the engine taking it to its first token (other chats reading at the same time slow it, and that shows here)">${fmt(pre)}</td>
          <td>${fmt(r.output_tokens)}</td>
          <td class="strong">${fmt(r.decode_tok_s, 1)}</td>
          <td>${r.hit_rate == null ? "–" : html`<span class="slot">${fmt(100 * r.hit_rate, 1)}</span><span class="u">%</span>`}</td>
          <td>${clock(r.duration_s)}</td>
          <td class="l"><${FlagsCell} x=${r}/></td></tr>`;
      }) : html`<tr><td colspan="12" class="l muted">No requests yet</td></tr>`}</tbody>
    </table></div>
    <${TotalsStrip} items=${totalsStrip(m.totals, m.loop_guard || {})}/>
  </section>`;
}

// ------------------------------------------------------------------ the conversations: one fixed table, one row per
// conversation (as Strata's UI did: a resumed turn renews its row, it is no new row).  Fixed columns from a
// <colgroup> (PROPOSAL change 4) with the priority badge (ADDENDUM 1) and the flags column (ADDENDUM 3):
// Prio | State | Conversation | Turns | Context | Cache | Output | tok/s | Time | Flags.  The meta line the old
// rows carried under the name became the Turns, Context and Cache columns; an idle row's age sits in the Time
// column ("47m"); a conversation written out to disk is an "On disk" row (ADDENDUM 5), visible, not gone, and one
// the engine gave its slot back to whose session file the OS page cache still holds is an "in RAM (file cache)"
// row (PLAN-context-panel-held) - its next turn reads it back from RAM, not the drive.
// At most 5 rows show at once, active first, the rest behind "Show N more idle"; the order is the server's
// (active first, then by last turn), so it shifts only when a turn ends, never on a tick.
const CONV_STATES = {waiting: ["muted", "Waiting"], queued: ["muted", "Queued"], reading: ["info", "Reading"],
                     thinking: ["accent", "Thinking"], tool: ["warn", "Tool call"], writing: ["accent", "Writing"]};
// the row's state badge: the turn's own state, a stepped-aside turn "Paused" (ADDENDUM 2), an idle row "Idle",
// a conversation the engine gave its slot back to whose session file the OS page cache still holds "in RAM
// (file cache)" (PLAN-context-panel-held), and an "On disk" conversation (ADDENDUM 5, from its state value) -
// always in the fixed 84px slot.
// Pure: a page-logic test can run it.
export function convState(c) {
  const t = c && c.turn;
  if (t) return t.paused_for_priority ? ["warn", "Paused", PAUSED_TIP] : (CONV_STATES[t.state] || ["muted", t.state || "–"]);
  if (c.state === "file_cache")
    return ["warn", "in RAM (file cache)",
      "the engine gave its slot back; its session file is in the OS page cache - the OS holds it in RAM, and the next turn reads it back from there instead of the drive"];
  return c.state === "on_disk"
    ? ["warn", "On disk", "written out to disk: dropped from RAM under pressure, its next turn reads it back"]
    : ["muted", "Idle", null];
}
// five rows at most, active first, then by last turn (the server's order); the rest wait behind the fold.
// Pure: a page-logic test can run it.
export function convFold(convs) {
  const all = convs || [];
  const run = all.filter((c) => c.turn), idle = all.filter((c) => !c.turn);
  const shown = run.concat(idle.slice(0, Math.max(0, 5 - run.length)));
  return {shown, more: shown.length < all.length ? all.slice(shown.length) : []};
}
// PLAN-conv-titles step 4: the Conversations rows grouped by the client's session id - one entry per session
// (its CURRENT engine conversation, the turn count continuing across compactions, and its compaction story),
// the session's earlier conversations kept in `convs` for the expanded row; rows without a session id pass
// through untouched, in the server's order.  Pure: a page-logic test can run it.
export function convGroups(convs, sessions) {
  const byId = {};
  for (const s of sessions || []) byId[s.session] = s;
  const seen = {}, out = [];
  for (const c of convs || []) {
    const sid = c.session;
    if (sid && byId[sid]) {
      if (seen[sid]) continue;                 // (the session's earlier rows live in the group's `convs`)
      seen[sid] = true;
      const s = byId[sid];
      out.push({kind: "session", session: sid, label: s.label || convLabel(c), current: c,
                turns: s.turns != null ? s.turns : c.turns, compacted: s.compacted || 0,
                last_compaction_at: s.last_compaction_at, last_compaction_ctx: s.last_compaction_ctx,
                convs: s.convs || []});
    } else {
      out.push({kind: "conv", row: c});
    }
  }
  return out;
}
// the fold over the grouped entries: five at most, the active ones (a group whose current conversation is
// running, a plain row that is running) first, the rest behind "Show N more".  Pure: a page-logic test can run it.
// (the rest are the fold's OWN leftovers - slicing the original list would duplicate a running entry that sits
// behind an idle one and drop an idle one the fold never showed)
export function convFoldGroups(items) {
  const all = items || [];
  const live = (x) => (x.kind === "session" ? x.current : x.row);
  const run = all.filter((x) => live(x).turn), idle = all.filter((x) => !live(x).turn);
  const shown = run.concat(idle.slice(0, Math.max(0, 5 - run.length)));
  const rest = idle.slice(shown.length - run.length);
  return {shown, more: rest};
}
// where a conversation's cache still sits, as the session's summary last saw it (VRAM / RAM)
function convCacheWhere(s) {
  const v = s.vram || 0, r = s.ram || 0;
  if (!v && !r) return html`<span class="muted">–</span>`;
  return html`<span class="conv-cache">${[
    v ? html`<span class="slot">${gb(v)}</span><span class="u">GB VRAM</span>` : null,
    r ? html`<span class="slot">${gb(r)}</span><span class="u">GB RAM</span>` : null]}</span>`;
}
// the expanded session row: its earlier engine conversations (the compaction summary request included), each with
// its turns, its context and where its cache still sits
export function ConvSessionDetail({x}) {
  const earlier = (x.convs || []).filter((s) => s.id !== x.current.id);
  if (!earlier.length) return null;
  return html`<tr class="conv-detail" key=${"d" + x.session}><td colspan="10">
    <div class="conv-detail__head">Earlier conversations of this session</div>
    <div class="conv-detail__list">${earlier.map((s) => html`<div class="conv-detail__row" key=${s.id}>
      <span class="ell"><b class="cid">#${s.id}</b>${s.label}</span>
      <span class="muted">${fmt(s.turns)} turn${s.turns === 1 ? "" : "s"}</span>
      <span>${s.ctx != null ? `${compact(s.ctx)} ctx` : "–"}</span>
      ${convCacheWhere(s)}
      ${s.compaction ? html`<span class="conv-mark conv-mark--compaction">compaction</span>` : null}</div>`)}</div>
  </td></tr>`;
}
function Conversations({m}) {
  const [show, setShow] = useState(false);
  const [open, setOpen] = useState({});          // (PLAN-conv-titles step 4: which session rows are expanded)
  const convs = (m.live || {}).conversations || [];
  if (!convs.length) return null;
  const items = convGroups(convs, (m.live || {}).conversation_sessions);
  const {shown, more} = convFoldGroups(items);
  const nRun = convs.filter((c) => c.turn).length;
  const now = m.time || Date.now() / 1000;
  // one conversation's row: `label` is what the Conversation cell names it by and `turns` the turn count it
  // shows (a session group shows its label and the session's turns across compactions); `extra` is what sits
  // beside the label (a group's compaction mark and its expand toggle).  A plain row passes null/its own.
  const convRow = (c, label, turns, extra) => {
    const t = c.turn;
    const [tone, text, btitle] = convState(c);
    // (PLAN-context-panel-held: a released row whose session file the OS page cache holds carries its resident
    //  bytes as cache_file_bytes - the row's size where its context sits now)
    const cache = (c.cache_vram_bytes || 0) + (c.cache_ram_bytes || 0) + (c.cache_file_bytes || 0);
    const pct = t && t.max_tokens ? Math.min(100, (100 * (t.generated || 0)) / t.max_tokens) : null;
    const speed = !t ? (c.decode_tok_s != null ? fmt(c.decode_tok_s, 1) : null)
      : t.state === "reading" ? (t.prefill_tok_s != null ? fmt(t.prefill_tok_s) : null)
      : t.paused_for_priority ? null : t.tok_s != null ? fmt(t.tok_s, 1) : null;
    return html`<tr class=${t ? "" : "is-idle"} key=${c.id}>
      <td><${PrioCell} c=${c}/></td>
      <td class="l"><${StateBadge} tone=${tone} text=${text} title=${btitle}/></td>
      <td class="l"><span class="ell"><b class="cid">#${c.id}</b>${label}</span>${extra || null}</td>
      <td>${fmt(turns)}</td>
      <td>${c.context_used != null ? compact(c.context_used) : "–"}</td>
      <td>${cache ? html`<span class="slot">${gb(cache)}</span><span class="u">GB</span>` : "–"}</td>
      <td>${t ? html`<span class="cprog"><span class="nmeter" aria-hidden="true"><i style=${`width:${pct || 0}%`}></i></span><span
          class="slot w5">${compact(t.generated || 0)}</span></span>`
        : c.out_last != null ? html`<span class="muted">${fmt(c.out_last)} out</span>` : "–"}</td>
      <td class="strong" title=${!t ? `Idle: its last turn read ${c.read_tok_s == null ? "–" : `${fmt(c.read_tok_s)} tok/s`} and wrote ${c.decode_tok_s == null ? "–" : `${fmt(c.decode_tok_s, 1)} tok/s`}; ${fmt(c.tokens_read)} read, ${fmt(c.tokens_written)} written all told`
        : null}>${speed != null ? speed : "–"}</td>
      <td>${t ? (t.elapsed_s == null ? "–" : clock(t.elapsed_s))
        : c.idle_s != null ? html`<span class="muted">${agoShort(c.idle_s)}</span>` : "–"}</td>
      <td class="l"><${FlagsCell} x=${t || c}/></td></tr>`;
  };
  const row = (c) => convRow(c, convLabel(c) || API_NAMES[c.api] || c.api || "", c.turns, null);
  // a session group's row: its current conversation's state/context/cache/tok-s, the session's label and its
  // turn count continuing across compactions, and beside the label the "compacted N x" mark and the toggle
  const groupExtra = (x) => {
    const earlier = x.convs.filter((s) => s.id !== x.current.id);
    const mark = x.compacted ? html`<span class="conv-mark" title=${`compacted ${fmt(x.compacted)}× · the last ${x.last_compaction_at ? agoShort(now - x.last_compaction_at) : "a while"} ago${x.last_compaction_ctx != null ? `, at ${ctxfmt(x.last_compaction_ctx)} of context` : ""}`}>compacted ${fmt(x.compacted)}×</span>` : null;
    const toggle = earlier.length ? html`<button type="button" class="conv-toggle" aria-expanded=${String(!!open[x.session])}
        aria-label=${`Show this session's ${fmt(earlier.length)} earlier conversation${earlier.length === 1 ? "" : "s"}`}
        onClick=${() => setOpen({...open, [x.session]: !open[x.session]})}><${Icon} name="chevron" sm
        cls=${open[x.session] ? "chev" : "chev is-closed"}/></button>` : null;
    return mark || toggle ? html`<span class="conv-extra">${mark}${toggle}</span>` : null;
  };
  const groupRow = (x) => convRow(x.current, x.label, x.turns, groupExtra(x));
  const entry = (x) => x.kind === "session"
    ? html`<${Fragment} key=${"s" + x.session}>${groupRow(x)}${open[x.session] ? html`<${ConvSessionDetail} x=${x}/>` : null}<//>`
    : row(x.row);
  return html`<section class=${`card${show && more.length ? " show-more" : ""}`} aria-label="Conversations">
    <div class="card__head"><span class="card__title">Conversations</span>
      <span class="card__sub">${`${nRun ? `${fmt(nRun)} active` : "none active"} · ${fmt(convs.length)} in slots or parked`}</span></div>
    <div class="twrap"><table class="t t-conv num">
      <colgroup><col style="width:28px"/><col style="width:100px"/><col/><col style="width:64px"/><col style="width:84px"/>
        <col style="width:76px"/><col style="width:120px"/><col style="width:76px"/><col style="width:76px"/><col style="width:56px"/></colgroup>
      <thead><tr><th title="The conversation's queue level: H high, N normal, L low; the dot means it was set here. Hover or tap the badge for the control: the conversation's own level beats what its requests ask, sticks while it is in a slot or parked, moves a request that is still waiting in the queue at once, and an answer running now takes it at its next pause point - or from its next turn where the engine cannot pause. A key may not raise a conversation above its own ceiling">P</th>
        <th class="l">State</th><th class="l">Conversation</th><th title="Turns this conversation has had">Turns</th>
        <th title="Positions its context holds now">Context</th>
        <th title="What its K/V cache costs: in VRAM and streamed in RAM">Cache</th><th>Output</th>
        <th title="This conversation's own tokens per second (prompt tokens while it reads) - the engine's total is Decode above; an idle row shows its last turn's">tok/s</th>
        <th title="Running: time in this turn. Idle: time since its last turn">Time</th><th class="l">Flags</th></tr></thead>
      <tbody>${shown.map(entry)}</tbody>
      ${more.length ? html`<tbody class="more-rows">${more.map(entry)}</tbody>` : null}
    </table></div>
    ${more.length ? html`<button type="button" class="btn btn--secondary btn--sm more" aria-expanded=${String(show)}
      onClick=${() => setShow(!show)}>${show ? "Show fewer" : `Show ${fmt(more.filter((x) => !(x.kind === "session" ? x.current : x.row).turn).length)} more idle`}</button>` : null}
  </section>`;
}

// several engines of the model behind this server ("copies" in its config): one row each (/metrics' copies)
function Copies({rows}) {
  if (!rows || !rows.length) return null;
  const tone = {ready: "ok", starting: "info", down: "warn", unloaded: "muted"};
  return html`<section class="card">
    <div class="card__head"><span class="card__title">Copies of the model</span>
      <span class="card__sub">${`${rows.filter((r) => r.state === "ready").length} of ${rows.length} running`}</span></div>
    <div class="twrap"><table class="t num">
      <thead><tr><th class="l">Copy</th><th class="l">State</th><th>Chats</th><th title="Requests given to this copy, waiting for a row">Waiting</th><th title="Prompt tokens waiting to be read">To read</th>
        <th title="Prompt tokens per second, lately">Read tok/s</th><th title="Conversations it holds in VRAM, RAM or on disk">Held</th>
        <th title="Conversations taken over from another copy">Moved in</th>
        <th title="The engine's memory ledger, all owners and devices, in MiB">Memory</th><th>Over-allocated</th></tr></thead>
      <tbody>${rows.map((r) => html`<tr key=${r.copy}><td class="l">${`GPU ${r.gpus.join(", ")}`}</td>
        <td class="l" title=${r.error || ""}><span class=${`pill pill--${tone[r.state] || "muted"}`}>${r.state}</span></td>
        <td>${`${fmt(r.chats)} of ${fmt(r.parallel)}`}</td><td>${fmt(r.waiting)}</td><td>${fmt(r.unread_tokens)}</td>
        <td>${r.read_tok_s == null ? "–" : fmt(Math.round(r.read_tok_s))}</td><td>${fmt(r.held)}</td><td>${fmt(r.moved_in)}</td>
        <td>${r.mem ? `${fmt(Math.round(Object.values(r.mem).reduce((a, per) => a + Object.values(per).reduce((x, y) => x + y, 0), 0) / 1048576))} MiB` : "–"}</td>
        <td>${r.over_allocated ? "yes" : "–"}</td></tr>`)}</tbody>
    </table></div></section>`;
}

// the header pill (Monitor redesign 3): a state word and a count only, in a fixed-width slot (css .mon__acts
// .pill) - "Writing · 2 chats" / "Reading · 1 chat" / "Paused" / "Queued · 3" / "Idle" - the dot pulsing only
// while the engine works; the connection states keep sidebar.js's status wording. The wording never changes the
// header's geometry, and the state's own figures live in the Throughput and Now cards, once each.
function monitorPill(m) {
  const live = (m || {}).live || {};
  if (m && S.conn === "ok" && !S.reload && !S.switching && !S.updateWatch) {
    const chats = (n) => `${fmt(n || 1)} chat${(n || 1) === 1 ? "" : "s"}`;   // (a state this second old: never "0 chats")
    if (live.reading_n > 0 || live.state === "reading") return {tone: "info", text: `Reading · ${chats(live.reading_n)}`};
    if (live.state === "generating") {
      if (live.paused_for_priority && !live.writing) return {tone: "warn", text: "Paused"};
      return {tone: "accent", text: `Writing · ${chats(live.writing || live.active)}`};
    }
    if (live.paused_for_priority) return {tone: "warn", text: "Paused"};   // (an answer sat out: its turn is not up)
    if (live.queued > 0) return {tone: "warn", text: `Queued · ${fmt(live.queued)}`};
    if (live.state === "idle") return {tone: "muted", text: "Idle"};
  }
  return status(true);
}

// ------------------------------------------------------------------ the page
export function MonitorPage() {
  const m = S.metrics;
  const st = monitorPill(m), phone = isPhone();
  const copy = async () => {
    try { await copyText(await fetchReport(), true); toast("success", "Report copied", "Paste it into a GitHub issue - read it first."); }
    catch (e) { toast("error", "No report", e.message, 5000); }
  };
  // the header's static model line: what runs here, said once, and never rewritten by a tick
  const ml = monitorModelLine(m);
  return html`<main class="mon">
    ${phone ? html`<header class="chat-head chat-head--float">
        <button type="button" class="glass-btn" aria-label="Chats" onClick=${() => { S.drawer = true; emit(); }}><${Icon} name="menu"/></button>
        <span class="model-btn model-btn--phone">Monitor</span>
        <button type="button" class="glass-btn" aria-label="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button></header>`
      : !S.sideOpen ? html`<header class="chat-head"><div class="chat-head__left">
        <button type="button" class="icon-btn" aria-label="Open the sidebar" title="Open the sidebar" onClick=${() => setSide(true)}><${Icon} name="panel-left"/></button>
        <button type="button" class="icon-btn" aria-label="New chat" title="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button></div></header>` : null}
    <div class="mon__scroll"><div class="mon__page">
      <div class="mon__head">
        <div><h1>Monitor</h1><p class="mon__model">${ml.name ? html`<b>${ml.name}</b>` : null}${ml.parts.length ? `${ml.name ? " · " : ""}${ml.parts.join(" · ")}` : ""}</p></div>
        <div class="mon__acts"><span class=${`pill pill--${st.tone}`} role="status"><i class="status__dot"></i>${st.text}</span>
          <button type="button" class="btn btn--secondary btn--sm" onClick=${copy}><${Icon} name="report" sm/>Copy report</button></div>
      </div>
      ${m ? html`
        <${Banners} m=${m}/>
        <div class="mon__top"><${Throughput} m=${m}/><${Now} m=${m}/></div>
        <${Copies} rows=${m.copies}/>
        <${Conversations} m=${m}/>
        <div class="row2"><${ContextCard} m=${m}/><${Tiers} t=${m.tiers} eng=${m.engine || {}}/></div>
        <${GpuMap} m=${m}/>
        <${System} m=${m}/>
        <${Requests} m=${m}/>`
      : html`<div class="card mon__wait">${S.conn === "down" ? "The server is not reachable. It may be starting, or stopped."
                                        : S.conn === "key" ? "This server needs its API key: add it in Settings › Connect your tools."
                                        : S.conn === "unloaded" ? (waking()   // (P125n: nothing is polled off the card; the Load button is the one
                                            ? "Loading the model - a minute or two; the figures come back by themselves."
                                            : html`<span>Unloaded - this page asks nothing of it. The next message loads it, or load it here on purpose:</span>
                                                <button type="button" class="btn btn--secondary btn--sm" onClick=${() =>
                                                  loadNow().catch((e) => toast("error", "The model did not start", e.message, 6000))}><${Icon} name="refresh" sm/>Load it now</button>`)
                                        : "Waiting for the first reading…"}</div>`}
    </div></div>
  </main>`;
}
