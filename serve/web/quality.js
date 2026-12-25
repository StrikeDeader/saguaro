// serve/web/quality.js - the Settings > "Speed and accuracy" section (PLAN-settings-quality-page-1 item 3;
// PLAN-settings-quality-page-2 item 4: the numbers come from data/setting-measurements.json, the table the
// measuring tools write, read by serve/quality.py through GET api/quality and gated by
// tools/quality_check.py) - each setting's sentence, default, this server's value and where to set it,
// the measurements for this server's card class first, "not measured on your card" when this server's
// class has none.  Read-only: changing a value from the page is part 3 - the rows say where to set it.
// Turbo's options stand apart, marked as lossy (turbo.available is the mode's gate, not a shortcut, and
// carries no badge).
import {html, useEffect, useState} from "./preact.js";
import {api} from "./lib.js";
import {unloaded} from "./server.js";

// the measurements for this server's card class first, the rest in the table's order (both stable; a
// table with no card class for this server keeps the table's order)
export const measuredFirst = (measured, card) => {
  const list = measured || [];
  if (!card) return list;
  return list.filter((m) => m.card_class === card).concat(list.filter((m) => m.card_class !== card));
};

// a value in the page's words: booleans and numbers as written, strings quoted (an empty one reads as ""),
// a list comma-separated (the page never changes a value - it only shows it)
export const fmtValue = (v) => {
  if (v === null || v === undefined) return "not set";
  if (typeof v === "boolean" || typeof v === "number") return String(v);
  if (typeof v === "string") return `"${v}"`;
  if (Array.isArray(v)) return v.map(fmtValue).join(", ");
  return JSON.stringify(v);
};

// one measured figure, or the marker when the run recorded none (the page never fills a gap in)
const fig = (m, field) => (m[field] && m[field] !== "not measured" ? m[field] : null);

const UNLOADED = "unloaded - the next message loads it";   // (settings.js's own note for the same state)

function Measured({rows, card}) {
  if (!rows.length) return html`<p class="set-note">not measured</p>`;
  const here = card ? rows.filter((m) => m.card_class === card) : [];
  return html`<div>
    ${card && !here.length
      ? html`<p class="set-note">not measured on your card (${card}) - what is measured elsewhere:</p>`
      : null}
    <ul class="qual-measured">${rows.map((m) => html`
      <li key=${m.card_class + " " + m.model + " " + m.value}
        class=${m.card_class === card ? "qual-measured__row qual-measured__row--here" : "qual-measured__row"}>
        <span class="qual-measured__head">${m.label || m.card_class}${m.card_class === card ? " (this server)" : ""} · ${m.model}${fig(m, "quant") ? ` ${fig(m, "quant")}` : ""} · ${m.value}</span>
        ${fig(m, "speed") ? `speed: ${fig(m, "speed")}${fig(m, "workload") ? ` (${fig(m, "workload")})` : ""} · ` : ""}KL: ${fig(m, "kl") || "not measured"} · floor: ${fig(m, "kl_floor") || "not measured"} · top-1: ${fig(m, "top1") || "not measured"} · ${m.date || "date not recorded"} · ${m.who || "who ran it not recorded"}
        <span class="qual-measured__src">source: ${m.source}${m.note ? ` — ${m.note}` : ""}</span>
      </li>`)}</ul>
  </div>`;
}

function QualityRow({s, card, lossy}) {
  return html`<div class="set-block">
    <div class="set-row set-row--top">
      <span class="set-row__text">
        <span class="set-row__label">${s.key}${lossy
          ? html` <span class="badge badge--warn" title="Turbo drops or skips work on purpose: its answers lose accuracy for speed">lossy</span>`
          : null}</span>
        <span class="set-row__sub">${s.doc}</span>
      </span>
      <span class="set-row__ctl">this server: <b>${fmtValue(s.value)}</b>${s.set ? "" : " (default)"}</span>
    </div>
    <p class="set-note">Default ${fmtValue(s.default)}.  Set it ${s.where}.</p>
    <${Measured} rows=${measuredFirst(s.measured, card)} card=${card}/>
  </div>`;
}

export function Quality() {
  const [q, setQ] = useState(null);
  useEffect(() => {
    if (unloaded()) { setQ(false); return; }        // (behind llama-swap api/quality would load the model)
    api("api/quality").then(setQ).catch(() => setQ(false));
  }, []);
  if (q === false) return html`<h3>Speed and accuracy</h3><p class="set-note">${UNLOADED}</p>`;
  if (!q) return html`<h3>Speed and accuracy</h3><p class="set-note">Reading the table…</p>`;
  const settings = q.settings || [];
  const rounding = settings.filter((s) => s.kind === "rounding");
  const turbo = settings.filter((s) => s.kind === "turbo");
  return html`<h3>Speed and accuracy</h3>
    <p class="set-note">The switches that trade rounding-level output for speed, and Turbo's options: what
      each does, its default, this server's value, and what it measured.  The numbers are the ones the
      measuring tools recorded - nothing here is a guess, and a setting nothing measured says so.
      Changing a value from this page is not wired up yet - each row says where to set it.</p>
    ${q.table_error
      ? html`<div class="callout callout--warn"><span>The table did not load: ${q.table_error}</span></div>`
      : null}
    ${q.measurements_error
      ? html`<div class="callout callout--warn"><span>The measurements did not load: ${q.measurements_error}</span></div>`
      : null}
    <p class="set-note">${q.card_class
      ? `This server's card class: ${q.card_class} - its measurements first.`
      : "This server's card class: not known - every measurement is listed."}</p>
    ${rounding.map((s) => html`<${QualityRow} key=${s.key} s=${s} card=${q.card_class}/>`)}
    <h4 class="qual-turbo-h">Turbo (lossy)</h4>
    <p class="set-note">Turbo is the one mode that trades accuracy for speed: its options drop or skip
      work on purpose.  Every Turbo reply says its level, and its caches are kept apart from exact chats.</p>
    ${turbo.map((s) => html`<${QualityRow} key=${s.key} s=${s} card=${q.card_class}
      lossy=${s.key !== "turbo.available"}/>`)}
  `;
}