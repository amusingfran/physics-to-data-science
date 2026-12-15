(()=>{const K="p2ds-done",T="p2ds-theme",root=document.documentElement;
const get=k=>{try{return JSON.parse(localStorage.getItem(k))}catch{return null}},set=(k,v)=>{try{localStorage.setItem(k,JSON.stringify(v))}catch{}};
const done=new Set(get(K)||[]);
const btn=document.querySelector("#theme");if(btn)btn.onclick=()=>{const t=root.dataset.theme==="dark"?"light":"dark";root.dataset.theme=t;set(T,t);label()};
const label=()=>{if(btn)btn.textContent=root.dataset.theme==="dark"?"Light mode":"Dark mode"};label();
const paint=()=>{document.querySelectorAll("[data-slug]").forEach(b=>{b.checked=done.has(b.dataset.slug);b.closest(".item")?.classList.toggle("is-done",b.checked)});
 const n=document.querySelector("#next");if(n){const all=[...document.querySelectorAll(".lane.ch .item")],i=all.find(x=>!x.classList.contains("is-done"));
  if(i){const a=i.querySelector("a");n.href=a.href;n.textContent=(done.size?"Continue with ":"Start with ")+a.textContent}else{n.href="interviews.html";n.textContent="Practise interviews"}
  document.querySelector("#count").textContent=all.filter(x=>x.classList.contains("is-done")).length+" of "+all.length+" chapters done"}};
document.addEventListener("change",e=>{const s=e.target.dataset?.slug;if(s){e.target.checked?done.add(s):done.delete(s);set(K,[...done]);paint()}});paint();
const ex=document.querySelector("#export");if(ex)ex.onclick=()=>{const b=new Blob([JSON.stringify({done:[...done],cards:get("p2ds-cards")||{}})],{type:"application/json"}),a=document.createElement("a");a.href=URL.createObjectURL(b);a.download="course-progress.json";a.click();URL.revokeObjectURL(a.href)};
const im=document.querySelector("#import");if(im)im.onchange=async()=>{const m=document.querySelector("#import-msg");try{const d=JSON.parse(await im.files[0].text());if(!Array.isArray(d.done))throw 0;set(K,d.done);set("p2ds-cards",d.cards||{});m.textContent="Progress loaded: "+d.done.length+" items done."}catch{m.textContent="That file is not a course progress file. Choose the course-progress.json you saved."}};
// Cards: Leitner boxes, at most 12 a day
const box=document.querySelector("#cards");if(box){const all=JSON.parse(document.querySelector("#card-data").textContent),st=get("p2ds-cards")||{},gap=[0,1,3,7,16,35],day=Math.floor((Date.now()-new Date().getTimezoneOffset()*6e4)/864e5);
 const order=(a,b)=>(st[a.id]?st[a.id].d:1e9)-(st[b.id]?st[b.id].d:1e9);
 let q=all.filter(c=>!st[c.id]||st[c.id].d<=day).sort(order).slice(0,12),n=q.length;const $=s=>box.querySelector(s);
 const show=()=>{if(!q.length){$(".q").textContent=n?"Done for today.":"Nothing due today.";$(".a").innerHTML="Come back tomorrow.";$(".a").hidden=false;$("#flip").hidden=true;$("#rate").hidden=true;$("#left").textContent="";return}
  $(".q").innerHTML=q[0].q;$(".a").innerHTML=q[0].a;$(".a").hidden=true;$("#flip").hidden=false;$("#rate").hidden=true;$("#left").textContent=q.length+" left today"};
 $("#flip").onclick=()=>{$(".a").hidden=false;$("#flip").hidden=true;$("#rate").hidden=false};
 const rate=ok=>{const c=q.shift(),b=ok?Math.min((st[c.id]?.b||0)+1,5):0;st[c.id]={b,d:day+gap[b]};if(!ok)q.push(c);set("p2ds-cards",st);show()};
 $("#no").onclick=()=>rate(false);$("#yes").onclick=()=>rate(true);show()}
})();
