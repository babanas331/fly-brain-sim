import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
p = _os.path.join(_KOK, r"canli.html")
s = open(p, encoding="utf-8").read()
a = s.index("let lastT=-1, lastSeen=0")
b = s.index("let lt=performance.now();")
new = r'''let lastT=-1, recOn=false, pending=false, lastChangeT=null, lastChange=Date.now(), runState="?";
async function post(url, body){ return fetch(url,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body||{})}); }
$("rec").addEventListener("click", async ()=>{
  const want=!recOn, rb=$("rec"); pending=true; rb.disabled=true;
  rb.textContent = want ? "Kayıt başlatılıyor…" : "Kayıt durduruluyor…";
  try{ await post("kontrol",{kayit:want}); }catch(e){ rb.textContent="Sunucuya ulaşılamadı"; }
  setTimeout(()=>{pending=false;}, 4000);
});
$("run").addEventListener("click", async ()=>{
  const b=$("run"); pending=true; b.disabled=true;
  if(runState==="calisiyor" || runState==="basliyor"){
    if(recOn) $("rectxt").textContent="Kayıt kapatılıp dünya durduruluyor…";
    b.textContent="Durduruluyor…";
    try{ await post("kontrol",{dur:true}); }catch(e){ b.textContent="Sunucuya ulaşılamadı"; }
  } else {
    b.textContent="Başlatılıyor…";
    try{ await post("baslat"); }catch(e){ b.textContent="Sunucuya ulaşılamadı"; }
  }
  setTimeout(()=>{pending=false;}, 4000);
});
function setRun(state){
  runState=state;
  const live=$("live"), lt=$("livetxt"), b=$("run"), rb=$("rec");
  const txt={calisiyor:"canlı", basliyor:"beyin kuruluyor…", durdu:"dünya durdu"}[state];
  live.className = state==="calisiyor" ? "on" : ""; lt.textContent = txt;
  if(!pending){
    b.disabled=false;
    b.textContent = state==="durdu" ? "▶ Dünyayı başlat" : "■ Dünyayı durdur";
    b.className = state==="durdu" ? "go" : "";
    rb.disabled = state!=="calisiyor";
    rb.className = recOn ? "on" : ""; rb.textContent = recOn ? "■ Kaydı durdur" : "● Kaydı başlat";
  }
}
async function poll(){
  try{
    const r=await fetch("canli/durum.json?"+Date.now(),{cache:"no-store"});
    if(r.ok){
      const st=await r.json();
      if(st.t!==lastT){
        lastT=st.t; S=st;
        (st.fired||[]).forEach(i=>flash[i]=1);
        if(!st.starting) $("world").src="canli/dunya.jpg?"+Date.now();
        $("status").textContent=st.status; $("status").className=st.mode==="dur"?"idle":"";
        $("meta").textContent=`Sinek zamanı: ${Number(st.t).toFixed(2)} sn · şu an ateşleyen nöron: ${(st.nfired||0).toLocaleString("tr")} · hesaplama süresi: ${st.elapsed} sn`;
        BARS.forEach(([k])=>{const v=(st.R||{})[k]||0;$("b_"+k).style.width=Math.min(100,v/60*100)+"%";$("v_"+k).textContent=v.toFixed(1)+" Hz";});
        dirty=true;
      }
      recOn=!!st.kayit;
      $("rectxt").textContent = recOn ? ("Kaydediliyor: "+st.kayit_dosya) : (st.kayit_dosya ? ("Son kayıt: "+st.kayit_dosya) : "");
      if(st.t!==lastChangeT || st.starting){ lastChangeT=st.t; lastChange=Date.now(); }
      const stale = Date.now()-lastChange > 20000;
      setRun(st.starting ? "basliyor" : (st.done || stale) ? "durdu" : "calisiyor");
    }
  }catch(e){ $("live").className=""; $("livetxt").textContent="sunucuya ulaşılamıyor"; }
  setTimeout(poll,350);
}
'''
s = s[:a] + new + s[b:]
s = s.replace('<button id="rec" type="button">● Kaydı başlat</button>',
              '<button id="rec" type="button">● Kaydı başlat</button>\n  <button id="run" type="button">■ Dünyayı durdur</button>')
s = s.replace("#rec{background", "#rec,#run{background").replace("#rec:hover{", "#rec:hover,#run:hover{").replace(
    "#rec:disabled{", "#rec:disabled,#run:disabled{")
s = s.replace("#rec.on{", "#run.go{background:#1f6f4a;border-color:#3ddc97;color:#fff;font-weight:600}\n#rec.on{")
open(p, "w", encoding="utf-8").write(s)
print("ok", s.count('id="run"'), "go{" in s)
