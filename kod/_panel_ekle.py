import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
p = _os.path.join(_KOK, r"canli.html")
s = open(p, encoding="utf-8").read()
if 'id="panel"' in s:
    print("zaten var"); raise SystemExit

PANEL_HTML = '''
<section id="panel">
  <div class="grp">
    <div class="ttl">Ortamı yönet <span class="sub" id="toolhint">Bir araç seç, sonra dünyada bir yere tıkla</span></div>
    <div class="row">
      <button class="tool" data-tool="seker"><i style="background:#ff9628"></i>Şeker (kokulu)</button>
      <button class="tool" data-tool="aci"><i style="background:#be6eff"></i>Acı</button>
      <button class="tool" data-tool="su"><i style="background:#3c8cff"></i>Su</button>
      <button class="tool" data-tool="sil">✕ Sil</button>
      <button id="temizle" type="button">Hepsini kaldır</button>
    </div>
  </div>
  <div class="grp">
    <div class="ttl">Rüzgâr <span class="sub" id="windinfo"></span></div>
    <div class="row">
      <button id="windbtn" type="button">Rüzgârı aç</button>
      <span class="dirs" id="dirs"></span>
      <label class="sub">Güç <input type="range" id="windpow" min="0.1" max="1" step="0.1" value="0.6"></label>
    </div>
  </div>
  <div class="grp">
    <div class="ttl">Ev <span class="sub">Kapısı sağ tarafta. İçeri giren sinek rüzgâr hissetmez.</span></div>
    <div class="row"><button id="evbtn" type="button">Evi kaldır</button><span class="sub" id="evinfo"></span></div>
  </div>
</section>
'''
s = s.replace("</footer>", "</footer>" + PANEL_HTML, 1)

CSS = '''
#panel{display:grid;grid-template-columns:1.3fr 1.2fr 1fr;gap:16px;padding:10px 18px 14px;border-top:1px solid var(--line);background:var(--panel)}
#panel .ttl{font-weight:600;font-size:14px;margin-bottom:6px}
#panel .row{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
#panel button{background:#1b2333;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 11px;font-size:13px;cursor:pointer}
#panel button:hover{border-color:var(--accent)}
#panel button.on{background:var(--accent);color:#06121c;border-color:var(--accent);font-weight:600}
#panel button i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:baseline}
#panel .dirs button{padding:4px 8px;min-width:32px}
#world.placing{cursor:crosshair}
@media (max-width:900px){#panel{grid-template-columns:1fr}}
'''
s = s.replace("@media (max-width:900px){main", CSS + "@media (max-width:900px){main", 1)

JS = r'''
/* ---------- ortam paneli ---------- */
let tool=null, env=null, camInfo=null, envSent=0;
const DIRS=[[0,"→"],[45,"↗"],[90,"↑"],[135,"↖"],[180,"←"],[225,"↙"],[270,"↓"],[315,"↘"]];
$("dirs").innerHTML=DIRS.map(([d,a])=>`<button type="button" data-dir="${d}" title="Rüzgâr ${a} yönüne esiyor">${a}</button>`).join("");
function sendEnv(){ envSent=Date.now(); post("kontrol",{ortam:env}).catch(()=>{}); drawEnvUI(); }
function drawEnvUI(){
  if(!env) return;
  const w=env.ruzgar||{acik:false,yon:180,guc:0.6};
  $("windbtn").textContent=w.acik?"Rüzgârı kapat":"Rüzgârı aç"; $("windbtn").className=w.acik?"on":"";
  document.querySelectorAll("#dirs button").forEach(b=>b.className=(+b.dataset.dir===Math.round(w.yon))?"on":"");
  $("windpow").value=w.guc;
  $("evbtn").textContent=env.ev?"Evi kaldır":"Ev koy"; $("evbtn").className=env.ev?"":"on";
  document.querySelectorAll(".tool").forEach(b=>b.className="tool"+(b.dataset.tool===tool?" on":""));
  $("world").className = tool ? "placing" : "";
  const n=t=>(env.items||[]).filter(i=>i.t===t).length;
  $("toolhint").textContent = tool ? (tool==="sil"?"Silmek için öğenin üstüne tıkla":"Koymak için dünyada bir yere tıkla (her türden en fazla 6)") : `Şeker ${n("seker")} · Acı ${n("aci")} · Su ${n("su")}`;
}
document.querySelectorAll(".tool").forEach(b=>b.addEventListener("click",()=>{ tool = tool===b.dataset.tool ? null : b.dataset.tool; drawEnvUI(); }));
$("temizle").addEventListener("click",()=>{ if(!env) return; env.items=[]; sendEnv(); });
$("windbtn").addEventListener("click",()=>{ if(!env) return; env.ruzgar=Object.assign({yon:180,guc:0.6},env.ruzgar||{}); env.ruzgar.acik=!env.ruzgar.acik; sendEnv(); });
document.querySelectorAll("#dirs button").forEach(b=>b.addEventListener("click",()=>{ if(!env) return; env.ruzgar=Object.assign({acik:true,guc:0.6},env.ruzgar||{}); env.ruzgar.yon=+b.dataset.dir; sendEnv(); }));
$("windpow").addEventListener("change",e=>{ if(!env) return; env.ruzgar=Object.assign({acik:true,yon:180},env.ruzgar||{}); env.ruzgar.guc=+e.target.value; sendEnv(); });
$("evbtn").addEventListener("click",()=>{ if(!env) return; env.ev=!env.ev; sendEnv(); });
$("world").addEventListener("click",e=>{
  if(!tool||!env||!camInfo) return;
  const img=$("world"), r=img.getBoundingClientRect(), nw=img.naturalWidth||camInfo.W, nh=img.naturalHeight||camInfo.H;
  const sc=Math.min(r.width/nw, r.height/nh), ox=(r.width-nw*sc)/2, oy=(r.height-nh*sc)/2;
  const px=(e.clientX-r.left-ox)/sc*(camInfo.W/nw), py=(e.clientY-r.top-oy)/sc*(camInfo.H/nh);
  if(px<0||py<0||px>camInfo.W||py>camInfo.H) return;
  const x=+(camInfo.x+(px-camInfo.W/2)/camInfo.pxmm).toFixed(2), y=+(camInfo.y-(py-camInfo.H/2)/camInfo.pxmm).toFixed(2);
  env.items=env.items||[];
  if(tool==="sil"){
    let bi=-1,bd=4; env.items.forEach((it,i)=>{const d=(it.x-x)**2+(it.y-y)**2; if(d<bd){bd=d;bi=i;}});
    if(bi>=0) env.items.splice(bi,1); else return;
  } else {
    if(env.items.filter(i=>i.t===tool).length>=6){ $("toolhint").textContent="Bu türden en fazla 6 tane olabilir"; return; }
    env.items.push({t:tool,x,y});
  }
  sendEnv();
});
function syncEnv(st){
  if(st.cam) camInfo=st.cam;
  if(st.ortam && Date.now()-envSent>5000){ env=JSON.parse(JSON.stringify(st.ortam)); drawEnvUI(); }
  const w=st.ruzgar_his||[0,0];
  $("windinfo").textContent = (env&&env.ruzgar&&env.ruzgar.acik) ? (st.evde?"· sinek evde, rüzgâr hissetmiyor":`· sinek hissediyor: sol anten ${w[0]} Hz, sağ anten ${w[1]} Hz`) : "";
  $("evinfo").textContent = st.evde ? "Sinek şu an evin içinde" : "";
}
'''
s = s.replace("async function poll(){", JS + "\nasync function poll(){", 1)
s = s.replace("      const st=await r.json();\n", "      const st=await r.json();\n      syncEnv(st);\n", 1)
open(p, "w", encoding="utf-8").write(s)
print("ok", s.count("syncEnv(st)"), 'id="panel"' in s)
