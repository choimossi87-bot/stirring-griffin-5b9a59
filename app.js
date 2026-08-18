import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
env.allowLocalModels=false;
const $=id=>document.getElementById(id);
const input=$('cameraInput'),preview=$('preview'),wrap=$('previewWrap'),status=$('status'),qualityBox=$('quality'),result=$('result'),scanBeam=$('scanBeam');
const candidates=[['Pikachu','피카츄'],['Eevee','이브이'],['Charizard','리자몽'],['Bulbasaur','이상해씨'],['Squirtle','꼬부기'],['Charmander','파이리'],['Jigglypuff','푸린'],['Psyduck','고라파덕'],['Snorlax','잠만보'],['Meowth','나옹'],['Gengar','팬텀'],['Mew','뮤'],['Mewtwo','뮤츠'],['Lucario','루카리오'],['Greninja','개굴닌자'],['Sylveon','님피아']];
const negatives=[['ordinary teddy bear','일반 곰인형'],['toy car','장난감 자동차'],['human person','사람'],['household object','생활용품'],['food','음식'],['random non-Pokemon cartoon character','다른 캐릭터']];
let classifier=null,currentData=null,mainMap=null,detailMap=null;
let dex=JSON.parse(localStorage.getItem('gotchaDexV4_1')||'null');
if(!dex){dex=JSON.parse(localStorage.getItem('gotchaDexV4')||localStorage.getItem('gotchaDexV3')||'[]');localStorage.setItem('gotchaDexV4_1',JSON.stringify(dex))}
function save(){localStorage.setItem('gotchaDexV4_1',JSON.stringify(dex));renderDex();refreshMap()}
function renderDex(){ $('caughtCount').textContent=dex.length;const g=$('dexGrid');g.innerHTML='';if(!dex.length){g.innerHTML='<div style="grid-column:1/-1;text-align:center;color:#71839a;padding:30px">아직 발견한 포켓몬이 없어요.<br><b>첫 번째 포켓몬을 찾아보세요!</b></div>';return}[...dex].reverse().forEach(x=>{const d=document.createElement('div');d.className='dexCard';d.innerHTML=`<img src="${x.image}" alt="${x.ko}"><div class="dexMeta"><b>${x.ko}</b><span>${new Date(x.date).toLocaleDateString('ko-KR')} · ${x.count}회 발견${x.location?' · 📍':''}</span></div>`;d.onclick=()=>openDetail(x);g.appendChild(d)})} renderDex();
document.querySelectorAll('.tab').forEach(btn=>btn.onclick=()=>{document.querySelectorAll('.tab').forEach(b=>b.classList.remove('active'));btn.classList.add('active');['hunt','dex','map'].forEach(t=>$(t+'Tab').classList.toggle('hidden',t!==btn.dataset.tab));if(btn.dataset.tab==='map')setTimeout(refreshMap,80)});
const switchTab=n=>document.querySelector(`.tab[data-tab="${n}"]`).click();
$('cameraBtn').onclick=()=>input.click();$('resetBtn').onclick=reset;$('gotchaClose').onclick=()=>{$('gotcha').close();switchTab('dex')};$('detailClose').onclick=()=>{$('detailDialog').close();if(detailMap){detailMap.remove();detailMap=null}};$('clearDex').onclick=()=>{if(confirm('도감을 모두 초기화할까요?')){dex=[];save()}};
input.onchange=async e=>{const file=e.target.files?.[0];if(!file)return;currentData=await dataURL(file);preview.src=currentData;wrap.classList.remove('empty');$('resetBtn').disabled=false;result.classList.add('hidden');qualityBox.classList.add('hidden');const q=await imageQuality(currentData);showQuality(q);if(!q.pass){showFail('사진을 다시 찍어주세요',q.reason,'📷');return}await recognize(currentData)};
function dataURL(file){return new Promise((r,j)=>{const f=new FileReader();f.onload=()=>r(f.result);f.onerror=j;f.readAsDataURL(file)})}
async function compressForDex(src){
  const img=new Image();img.src=src;await img.decode();
  const maxSide=900;
  let w=img.width,h=img.height;
  const scale=Math.min(1,maxSide/Math.max(w,h));
  w=Math.round(w*scale);h=Math.round(h*scale);
  const c=document.createElement('canvas');c.width=w;c.height=h;
  const ctx=c.getContext('2d');
  ctx.drawImage(img,0,0,w,h);
  return c.toDataURL('image/jpeg',0.72);
}

async function imageQuality(src){const img=new Image();img.src=src;await img.decode();const c=document.createElement('canvas'),ctx=c.getContext('2d',{willReadFrequently:true});const W=160,H=Math.max(100,Math.round(160*img.height/img.width));c.width=W;c.height=H;ctx.drawImage(img,0,0,W,H);const p=ctx.getImageData(0,0,W,H).data;let lum=[],sum=0;for(let i=0;i<p.length;i+=4){const y=.2126*p[i]+.7152*p[i+1]+.0722*p[i+2];lum.push(y);sum+=y}const mean=sum/lum.length;let edge=0,n=0;for(let y=1;y<H-1;y++)for(let x=1;x<W-1;x++){const i=y*W+x;edge+=Math.abs(lum[i]-lum[i-1])+Math.abs(lum[i]-lum[i-W]);n+=2}edge/=n;if(mean<35)return{pass:false,reason:'너무 어두워요.'};if(mean>235)return{pass:false,reason:'사진이 너무 밝아요.'};if(edge<8)return{pass:false,reason:'사진이 많이 흐려요.'};return{pass:true,reason:'밝기와 선명도가 좋아요.'}}
function showQuality(q){qualityBox.classList.remove('hidden','good','warn');qualityBox.classList.add(q.pass?'good':'warn');qualityBox.innerHTML=`<b>${q.pass?'✓ 스캔 준비 완료':'⚠ 사진 품질 확인 필요'}</b><br>${q.reason}`}
async function recognize(src){status.classList.remove('hidden');scanBeam.classList.remove('hidden');$('statusTitle').textContent=classifier?'포켓몬을 비교하고 있어요…':'포켓몬 스캐너를 준비하고 있어요…';$('statusText').textContent=classifier?'얼굴·색·실루엣 특징을 비교 중이에요.':'첫 실행은 AI 모델 준비 때문에 조금 느릴 수 있어요.';try{if(!classifier)classifier=await pipeline('zero-shot-image-classification','Xenova/clip-vit-base-patch32',{dtype:'q8'});const labels=[...candidates.map(([en])=>`a photo of ${en}, the Pokemon character, as a plush toy, figure, card or drawing`),...negatives.map(([en])=>`a photo of ${en}`)];const out=await classifier(src,labels);status.classList.add('hidden');scanBeam.classList.add('hidden');interpret(out)}catch(e){console.error(e);status.classList.add('hidden');scanBeam.classList.add('hidden');showFail('AI를 불러오지 못했어요','인터넷 연결을 확인해주세요.','⚠️')}}
function interpret(out){const ranked=out.slice().sort((a,b)=>b.score-a.score),top=ranked[0],second=ranked[1],bestPokemon=ranked.find(x=>x.label.includes('the Pokemon character')),bestNegative=ranked.find(x=>!x.label.includes('the Pokemon character'));const pIndex=candidates.findIndex(([en])=>bestPokemon.label.includes(`of ${en},`));const [en,ko]=candidates[pIndex]||['Unknown','알 수 없음'];const topScore=bestPokemon.score,negativeScore=bestNegative.score,gap=top.score-(second?.score||0),margin=topScore-negativeScore;const topIsPokemon=top.label.includes('the Pokemon character');if(!topIsPokemon||margin<.015){showFail('포켓몬으로 확신하기 어려워요','다른 물체일 가능성이 높아요. 전체 모습이 보이게 다시 찍어주세요.','❓',`포켓몬 후보 ${(topScore*100).toFixed(0)}% · 일반 물체 ${(negativeScore*100).toFixed(0)}%`);return}const autoRule=topScore>=.34&&negativeScore<=.24&&gap>=.03&&margin>=.09;const confirmRule=topScore>=.22&&negativeScore<=.35&&margin>=.04;if(autoRule)showSuccess(ko,en,topScore,negativeScore,true);else if(confirmRule)showSuccess(ko,en,topScore,negativeScore,false);else showFail(`${ko} 같지만 애매해요`,'조금 더 가까이에서 얼굴과 몸이 함께 보이게 다시 찍어주세요.','👀',`포켓몬 후보 ${(topScore*100).toFixed(0)}% · 일반 물체 ${(negativeScore*100).toFixed(0)}%`)}
function showSuccess(ko,en,score,negativeScore,auto){result.classList.remove('hidden');$('resultIcon').textContent=auto?'✨':'👀';$('resultTitle').textContent=auto?`${ko} 발견!`:`${ko} 같아요!`;$('resultText').textContent=auto?'포획 준비 완료! 포획볼을 던져보세요.':'조금 애매해요. 맞는 포켓몬인지 확인해주세요.';$('confidence').textContent=`포켓몬 후보 ${(score*100).toFixed(0)}% · 일반 물체 ${(negativeScore*100).toFixed(0)}%`;const a=$('resultActions');a.innerHTML='';addBtn(auto?'⚪ GOTCHA!':`${ko} 맞아!`,()=>capture(ko,en),'captureBtn');if(!auto)addBtn('다시 찍기',reset,'secondary');setTimeout(()=>result.scrollIntoView({behavior:'smooth',block:'center'}),120)}
function showFail(title,text,icon,conf=''){status.classList.add('hidden');scanBeam.classList.add('hidden');result.classList.remove('hidden');$('resultIcon').textContent=icon;$('resultTitle').textContent=title;$('resultText').textContent=text;$('confidence').textContent=conf;const a=$('resultActions');a.innerHTML='';addBtn('다시 찾아보기',reset,'captureBtn');setTimeout(()=>result.scrollIntoView({behavior:'smooth',block:'center'}),120)}
function addBtn(t,fn,c){const b=document.createElement('button');b.textContent=t;b.className=c;b.onclick=fn;$('resultActions').appendChild(b)}
async function capture(ko,en){
  $('gotchaName').textContent=`${ko}를 잡았어요!`;
  $('gotchaLocationText').textContent='도감에 저장하고 있어요…';
  $('gotcha').showModal();

  // 먼저 사진을 도감용 크기로 압축해서 즉시 저장한다.
  // 아이폰 원본 사진을 그대로 LocalStorage에 넣으면 용량 제한에 걸릴 수 있다.
  let dexImage=currentData;
  try{
    dexImage=await compressForDex(currentData);
  }catch(e){
    console.warn('image compression failed',e);
  }

  const now=new Date().toISOString();
  const f=dex.find(x=>x.en===en);
  if(f){
    f.count++;
    f.date=now;
    f.image=dexImage;
  }else{
    dex.push({ko,en,count:1,date:now,image:dexImage,location:null});
  }

  try{
    save();
    $('gotchaLocationText').textContent='✓ 도감에 저장했어요! 발견 위치를 확인하는 중…';
  }catch(e){
    console.error('dex save failed',e);
    $('gotchaLocationText').textContent='저장 공간이 부족해요. 도감 초기화 후 다시 시도해주세요.';
    return;
  }

  // 위치는 저장 이후에 처리한다. 위치 권한/지연 때문에 도감 등록이 막히지 않게 한다.
  const loc=await getLocation();
  if(loc){
    const entryLoc={lat:loc.coords.latitude,lng:loc.coords.longitude,accuracy:Math.round(loc.coords.accuracy)};
    const saved=dex.find(x=>x.en===en);
    if(saved){
      saved.location=entryLoc;
      try{ save(); }catch(e){ console.warn('location save failed',e); }
    }
    $('gotchaLocationText').textContent=`✓ 도감 저장 완료 · 📍 위치도 저장했어요 (약 ${entryLoc.accuracy}m)`;
  }else{
    $('gotchaLocationText').textContent='✓ 도감 저장 완료 · 위치 권한 없이 저장했어요.';
  }
}
function getLocation(){return new Promise(res=>{if(!navigator.geolocation)return res(null);navigator.geolocation.getCurrentPosition(res,()=>res(null),{enableHighAccuracy:true,timeout:8000,maximumAge:0})})}
function refreshMap(){const el=$('map');if(!el||el.offsetParent===null)return;if(mainMap){mainMap.remove();mainMap=null}mainMap=L.map('map').setView([36.5,127.8],6.2);L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}).addTo(mainMap);const located=dex.filter(x=>x.location);located.forEach(x=>L.marker([x.location.lat,x.location.lng]).addTo(mainMap).bindPopup(`<b>${x.ko}</b><br>${new Date(x.date).toLocaleDateString('ko-KR')}`));if(located.length){const group=L.featureGroup(located.map(x=>L.marker([x.location.lat,x.location.lng])));mainMap.fitBounds(group.getBounds().pad(.25),{maxZoom:15})}}
function openDetail(x){$('detailImage').src=x.image;$('detailName').textContent=x.ko;$('detailMeta').textContent=`${new Date(x.date).toLocaleString('ko-KR')} · ${x.count}회 발견${x.location?` · 위치 정확도 약 ${x.location.accuracy}m`:''}`;$('detailDialog').showModal();if(x.location)setTimeout(()=>{if(detailMap)detailMap.remove();detailMap=L.map('detailMap').setView([x.location.lat,x.location.lng],15);L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}).addTo(detailMap);L.marker([x.location.lat,x.location.lng]).addTo(detailMap).bindPopup(x.ko).openPopup()},80);else $('detailMap').innerHTML=''}
function reset(){input.value='';currentData=null;preview.src='';wrap.classList.add('empty');result.classList.add('hidden');qualityBox.classList.add('hidden');status.classList.add('hidden');scanBeam.classList.add('hidden');$('resetBtn').disabled=true}
if('serviceWorker'in navigator)window.addEventListener('load',()=>navigator.serviceWorker.register('./sw.js'));