// Render the real tier component with minimal browser globals; checks semantic output, not browser layout.
import assert from 'node:assert/strict';
import {writeFileSync} from 'node:fs';
import {pathToFileURL, fileURLToPath} from 'node:url';
const root=process.argv[2] || fileURLToPath(new URL('..',import.meta.url)), out=process.argv[3];
globalThis.document={addEventListener:()=>{},hidden:false};
globalThis.matchMedia=()=>({matches:false,addEventListener:()=>{}});
globalThis.localStorage={getItem:()=>null,setItem:()=>{}};
globalThis.navigator={platform:"",userAgent:"node"};
const {S}=await import(pathToFileURL(root+'/serve/web/state.js'));
const {MonitorPage}=await import(pathToFileURL(root+'/serve/web/monitor.js'));
function find(v,name) {
 if(Array.isArray(v))return v.flatMap(x=>find(x,name));
 if(!v||typeof v!=='object')return [];
 if(typeof v.type==='function'&&v.type.name===name)return [v];
 return find(v.props?.children,name);
}
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('"','&quot;');
function render(v) {
 if(v==null||typeof v==='boolean')return '';
 if(Array.isArray(v))return v.map(render).join('');
 if(typeof v!=='object')return esc(v);
 if(typeof v.type==='function')return render(v.type(v.props));
 const attrs=Object.entries(v.props).filter(([k,val])=>k!=='children'&&!k.startsWith('on')&&val!=null&&val!==false).map(([k,val])=>` ${k}="${esc(val)}"`).join('');
 return `<${v.type}${attrs}>${render(v.props.children)}</${v.type}>`;
}
const now={time:Date.now()/1000,vram_used:8000,ram_used:16000,cpu_n:16000,vram_gb:42,ram_gb:110,vram_hit:.4,helper_held:1200,helper:32.5};
let outputs={};
for(const mode of ['helper','failed','plain']) {
 const n={...now};if(mode==='failed')n.helper_dead=1;
 if(mode==='plain'){delete n.helper_held;delete n.helper;}
 S.metrics={engine:{engine_kind:'ds4',cpu_experts:16000},tiers:{now:n}};
 const [tier]=find(MonitorPage(),'Tiers');assert(tier);
 const html=render(tier);outputs[mode]=html;
 assert(html.includes('e-vram" style="width:33.333333333333336%') && html.includes('e-ram" style="width:66.66666666666667%')
     && html.includes('e-ssd" style="width:0%'));                      // the one bar, widths as per-cent
 assert(!html.includes('38.333333333333336%'));                        // Helper copies must not be added to primary residency.
 assert(html.includes('24,000 routed · live') && html.includes('33.3%<span class="u">in VRAM</span>'));
 assert(html.includes(mode==='plain'?'>Experts<':'Primary cache and RAM backing'));
 if(mode==='plain')assert(!html.includes('Helper GPU:'));
 else {
  assert(html.includes('Primary VRAM'));
  assert(html.includes('CPU backing remains available for fallback'));
  assert(html.includes(mode==='failed'?'Helper unavailable':'1,200 profiled cached experts'));
 }
 assert(!html.includes('the helper handles some'));                    // the advice left the card (change 7)…
 const [ban]=find(MonitorPage(),'Banners');
 assert(render(ban).includes(mode==='helper'?'the helper handles some':'Most experts run on the CPU')); // …and lands on a Banner
}
if(out)writeFileSync(out,JSON.stringify(outputs,null,2)+'\n');
console.log('PASS: actual Preact tier output, helper/failed/plain states; counts unchanged.');
