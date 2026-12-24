// serve/web/lib.js - small helpers every part of the page uses: formatting, this browser's storage (localStorage for
// settings, IndexedDB for the chats), the server's address and key, the clipboard and file downloads.

export const SPRITE = "web/sprite.svg";

export const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
export const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? "–"
  : Number(n).toLocaleString(undefined, {maximumFractionDigits: d, minimumFractionDigits: d}));
export const kfmt = (n) => (n == null ? "–" : n >= 1000 ? `${fmt(n / 1000, n >= 10000 ? 0 : 1)}k` : fmt(n));
// a context size: 32768 -> "32K", 1048576 -> "1M" (powers of two), else like kfmt
export const ctxfmt = (n) => (n && n % 1048576 === 0 ? `${fmt(n / 1048576)}M` : n && n % 1024 === 0 ? `${fmt(n / 1024)}K` : kfmt(n));
// a token count as the context meter shows it (128K = 131,072)
export const tokfmt = (n) => (n == null ? "–" : n < 1000 ? fmt(n) : `${fmt(n / 1024, n < 10240 ? 1 : 0)}K`);
export const GIB = 1073741824;
export const gb = (b, d = 1) => (b == null ? "–" : fmt(b / GIB, d));   // memory: binary GB, as Windows shows it
export const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
// an age in seconds as people say it: "12 s", "4 min", "1 h 25 min"
export function ago(s) {
  if (s < 90) return `${fmt(s)} s`;
  if (s < 5400) return `${fmt(Math.round(s / 60))} min`;
  return `${fmt(Math.floor(s / 3600))} h ${fmt(Math.round((s % 3600) / 60))} min`;
}
export const timeStr = (t) => new Date(t).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"});
export const rate = (mb) => (mb == null ? "–" : mb >= 1000 ? `${fmt(mb / 1024, 1)} GB/s` : `${fmt(mb, mb < 10 ? 1 : 0)} MB/s`);

// ---- stable-width formatters (the Monitor's fixed slots, PLAN-m1-monitor-numbers): one unit and one precision per
// helper, so a value never changes the width of the string. The old ones above stay for the other pages.
// a large count at three significant digits ("334k", "1.62M"); tables keep the exact numbers in fixed columns
export const compact = (n) => (n == null || Number.isNaN(+n) ? "–"
  : Math.abs(n) >= 1e6 ? `${fmt(n / 1e6, Math.abs(n) >= 1e8 ? 0 : Math.abs(n) >= 1e7 ? 1 : 2)}M`
  : Math.abs(n) >= 1e3 ? `${fmt(n / 1e3, Math.abs(n) >= 1e5 ? 0 : Math.abs(n) >= 1e4 ? 1 : 2)}k` : fmt(n));
// a duration the clock way: 66 -> "1:06", 5125 -> "1:25:25"
export const clock = (s) => (s == null || Number.isNaN(+s) ? "–" : (() => {
  const t = Math.max(0, Math.round(s)), h = Math.floor(t / 3600);
  const m = String(Math.floor(t / 60) % 60).padStart(h ? 2 : 1, "0"), sec = String(t % 60).padStart(2, "0");
  return h ? `${h}:${m}:${sec}` : `${m}:${sec}`;
})());
// an age at its shortest, one shape a magnitude ("42s", "47m", "1h 34m")
export const agoShort = (s) => (s == null || Number.isNaN(+s) ? "–"
  : s < 60 ? `${fmt(Math.floor(s))}s` : s < 3600 ? `${fmt(Math.floor(s / 60))}m`
    : `${fmt(Math.floor(s / 3600))}h ${fmt(Math.floor(s / 60) % 60)}m`);
// a transfer rate's number, always MB/s with 0 decimals and thousands separators (the unit sits in the slot's .u)
export const mbps = (mb) => (mb == null || Number.isNaN(+mb) ? "–" : fmt(+mb));

// settings in localStorage ("maya.<key>", JSON); the names of releases before Saguaro ("strata.<key>") are still read
export const store = {
  get(k, d) {
    try {
      let v = localStorage.getItem("maya." + k);
      if (v === null) v = localStorage.getItem("strata." + k);
      return v === null ? d : JSON.parse(v);
    } catch (e) { return d; }
  },
  set(k, v) { try { localStorage.setItem("maya." + k, JSON.stringify(v)); } catch (e) { /* private mode: in memory only */ } },
};

// the chats' store (IndexedDB: no 5 MB cap, pictures and attached files kept, so a reopened chat sends exactly what it
// sent before)
export const db = (() => {
  let opening = null;
  const open = () => opening || (opening = new Promise((ok, bad) => {
    try {
      const r = indexedDB.open("maya", 1);
      r.onupgradeneeded = () => r.result.createObjectStore("chats", {keyPath: "id"});
      r.onsuccess = () => ok(r.result);
      r.onerror = () => bad(r.error);
    } catch (e) { bad(e); }
  }));
  const run = async (mode, fn) => {
    const d = await open();
    return new Promise((ok, bad) => {
      const t = d.transaction("chats", mode);
      const req = fn(t.objectStore("chats"));
      t.oncomplete = () => ok(req ? req.result : undefined);
      t.onerror = () => bad(t.error);
      t.onabort = () => bad(t.error);
    });
  };
  return {
    all: () => run("readonly", (s) => s.getAll()),
    put: (c) => run("readwrite", (s) => s.put(c)),
    del: (id) => run("readwrite", (s) => s.delete(id)),
    clear: () => run("readwrite", (s) => s.clear()),
  };
})();

// the server: relative addresses (the page also works behind a proxy under a path), and the API key when it has one
export function headers(json = false) {
  const h = {};
  const key = store.get("apikey", "");
  if (key) h.Authorization = "Bearer " + key;
  if (json) h["Content-Type"] = "application/json";
  return h;
}
// a JSON request; an error carries the server's own message
export async function api(path, {method = "GET", body, signal} = {}) {
  const r = await fetch(path, {method, headers: headers(body !== undefined), signal,
                               body: body === undefined ? undefined : JSON.stringify(body)});
  if (!r.ok) {
    let msg = `HTTP ${r.status}`;
    try { const e = (await r.json()).error; msg = (e && e.message) || (typeof e === "string" && e) || msg; } catch (e) { /* not json */ }
    if (r.status === 401) msg = "This server needs its API key: add it in Settings › Connect your tools.";
    const err = new Error(msg);
    err.status = r.status;
    throw err;
  }
  return r.json();
}

export async function writeClipboard(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (e) {                                   // http on another host: no async clipboard
    const ta = document.createElement("textarea");
    ta.value = text; document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove();
  }
}

export function download(name, text, type = "text/plain") {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], {type}));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

// a chat's age in the sidebar's groups
export function dayGroup(t, now = new Date()) {
  const d = new Date(t);
  const start = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  if (t >= start) return "Today";
  if (t >= start - 86400000) return "Yesterday";
  if (t >= start - 7 * 86400000) return "Previous 7 days";
  if (t >= start - 30 * 86400000) return "Previous 30 days";
  return d.getFullYear() === now.getFullYear() ? d.toLocaleDateString([], {month: "long"})
                                               : d.toLocaleDateString([], {month: "long", year: "numeric"});
}
export function relTime(t) {
  const d = new Date(t), now = new Date();
  if (d.toDateString() === now.toDateString()) return timeStr(t);
  const y = new Date(now); y.setDate(now.getDate() - 1);
  if (d.toDateString() === y.toDateString()) return "Yesterday";
  return d.toLocaleDateString([], {month: "short", day: "numeric"});
}

// the model family's logo (web/logo-*.svg: lobe-icons' marks, MIT) and its name as people write it:
// "glm-5.3-flash" -> "GLM 5.3 Flash", "deepseek-v4.1-flash" -> "DeepSeek V4.1 Flash", "qwen3.8-flash-next" -> "Qwen3.8 Flash Next"
// (CYBER-FROST-3.8-PS, a Qwen3.8-Flash-Next fine-tune: Qwen's mark, its own name as its card writes it)
const MODEL_LOGOS = [[/glm/i, "glm", true], [/deepseek/i, "deepseek"], [/minimax/i, "minimax"],
                     [/qwen|qfn|cyber-frost/i, "qwen"], [/hy4/i, "hy4"]];   // (Qwen's mark: CYBER-FROST and QFN too)
export function modelLogo(name) {
  const m = MODEL_LOGOS.find(([re]) => re.test(name || ""));
  return m ? {src: `web/logo-${m[1]}.svg`, mono: !!m[2]} : null;
}
const NAME_WORDS = {glm: "GLM", deepseek: "DeepSeek", minimax: "MiniMax", qwen: "Qwen", hy4: "Hy4", inkling: "Inkling",
                    ernie: "ERNIE"};
// short: the form for a tight place (the chat header's button) - "Qwen-3.8-Flash-Next" for the CYBER-FROST fine-tune, whose full
// name is "Qwen-3.8-Flash-Next (CYBER-FROST)" (its id, "cyber-frost-3.8-ps", is what the API reports and stays)
export function modelName(id, short) {
  const cf = String(id || "").match(/^cyber-frost-([\d.]+)/i);
  if (cf) return `Qwen-${cf[1]}-Flash-Next${short ? "" : " (CYBER-FROST)"}`;
  return String(id || "").split(/[-_\s]+/).filter(Boolean).map((w) => {
    const lw = w.toLowerCase(), m = lw.match(/^([a-z]+)(\d.*)$/);
    if (NAME_WORDS[lw]) return NAME_WORDS[lw];
    if (m && NAME_WORDS[m[1]]) return NAME_WORDS[m[1]] + m[2];   // (a brand with its version: qwen3.8)
    if (/^[a-z]\d/.test(lw)) return lw.toUpperCase();             // (a version: v4.1, m3.1)
    if (/^\d+(\.\d+)?b$/.test(lw)) return lw.toUpperCase();      // (a size: 35b, 27b)
    return lw.charAt(0).toUpperCase() + lw.slice(1);
  }).join(" ");
}

// the one model label, everywhere a model is named (sidebar, chat header, Settings, Models, Savings): compact for
// the tight places - "Qwen3.8 Flash Next (Q8_0)" - or the {name, quant} pair where the quant gets a line of its own
// (the Models list).  The quant exactly as the server named it, never prettified ("Q8_0", "UD-Q4_K_XL", "Maya-L")
// and never split from the model id; a page row (the Models list, the Saved rows) carries model + quant; a server
// without the new fields: today's text (its model_label, else the model id as modelName words it).
export function modelLabel(h = {}, {compact = false} = {}) {
  const pretty = h.model_name_pretty || "";
  const name = pretty || h.model_label || modelName(h.model || "");
  const quant = pretty ? h.model_quant || "" : h.quant || "";
  return compact ? (quant ? `${name} (${quant})` : name) : {name, quant};
}

// the platform's modifier key, as the shortcuts are shown
export const MOD = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent) ? "⌘" : "Ctrl";
export const isPhone = () => matchMedia("(max-width: 767px)").matches;
export const coarse = () => matchMedia("(pointer: coarse)").matches;
