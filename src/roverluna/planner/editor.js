let fleet=[], selected=0, survey=null, running=false, siteIndex=0;
let timer, lastTime, pending=0;
const historyRuns=[];
const schema='roverluna.surface.v1';
const timeText=n=>[Math.floor(n/60),n%60].map(t=>String(t).padStart(2,'0')).join(':');

function notify(message) {
  clearTimeout(timer);
  $('notice').textContent=message;
  timer=setTimeout(()=>$('notice').textContent='',3500);
}

function locationAt(i) {
  const site=sites[siteIndex].site;
  if (site.terrain!=='lola') return null;
  const rad=Math.PI/180, r=2*site.radius_m;
  const d=r*Math.tan((90+site.latitude)*rad/2);
  const x=d*Math.sin(site.longitude*rad)+X(i)/2-32;
  const y=d*Math.cos(site.longitude*rad)+Y(i)/2-32;
  return {latitude:2*Math.atan(Math.hypot(x,y)/r)/rad-90,longitude:Math.atan2(x,y)/rad};
}

function openSite(index, bases) {
  const data=sites[index], meta=data.site;
  siteIndex=index;
  $('command').textContent='roverluna study "roverluna-'+meta.name+'.json"';
  $('site').value=index;
  setTerrain(data);
  const real=meta.terrain==='lola';
  $('source').textContent=real?'Moon  /  NASA LOLA':'Moon  /  Synthetic';
  $('coords').textContent=real?Math.abs(meta.latitude).toFixed(4)+'° S  '+Math.abs(meta.longitude).toFixed(4)+'° '+(meta.longitude<0?'W':'E')+'  ·  64 × 64 m':'Seed '+meta.seed+'  ·  64 × 64 m';
  $('provenance').textContent=meta.name+' · Seed '+meta.seed+' · Difficulty '+meta.difficulty+'. '+(real?'5 m LOLA elevation with generated craters, rocks and finer relief. Coordinates are approximate.':'All elevations and obstacles are generated.');
  fleet=bases || [];
  if(!bases) {
    for(const [x,y] of [[21,26],[43,38]]) {
      const i=nearest(park,fleet,x,y);
      if(i>=0) fleet.push({i,count:3});
    }
  }
  selected=0;
  zoom=1;panX=panY=0;
  reset();
  renderTerrain();
}

function place(hit) {
  if (!hit) return notify('Click inside the terrain.');
  const [x,y]=hit;
  const index=fleet.findIndex(b=>Math.hypot(X(b.i)/2-x,Y(b.i)/2-y)<2);
  if(index>=0 && selected<fleet.length) {selected=index; return panel();}
  const i=nearest(park,fleet.filter((_,k)=>k!==selected),x,y,1);
  if(i<0) return notify('Choose smoother ground, 4 m from edges and 6 m from other carriers.');
  fleet[selected]={i,count:fleet[selected]?.count ?? 3};
  panel();
  draw();
}

function panel() {
  $('outcomes').replaceChildren();
  const adding=selected===fleet.length;
  $('site').disabled=!!survey;
  $('duration').disabled=!!survey;
  $('add').disabled=!!survey || fleet.length===4;
  $('add').textContent=adding?'Cancel':'＋ Carrier';
  $('go').disabled=adding;
  $('help').textContent=survey?'Shared map · '+survey.scouts.length+' roverlings':adding?'Click the surface to place a new carrier.':'Select a carrier, then click the map to move it.';
  $('fleet').replaceChildren();
  fleet.forEach(({i,count},k)=>{
    const card=document.createElement('div');
    card.className='card'+(!survey && k===selected?' selected':'');
    card.style.setProperty('--team',colors[k]);
    card.innerHTML='<div class="row"><button class="name"><span class="dot"></span>Carrier 0'+(k+1)+'</button></div>'+
      '<div class="position">X '+(X(i)/2).toFixed(1)+' m　Y '+(Y(i)/2).toFixed(1)+' m</div>';
    const name=card.querySelector('.name');
    name.onclick=()=>{
      if (survey) {
        panX=32-X(i)/2;panY=(Y(i)/2-32)*squash;
        renderTerrain();
      } else {selected=k;panel();}
    };
    if(survey) {
      const data=document.createElement('div');
      data.id='team'+k;
      data.className='stat';
      card.append(data);
    } else {
      if(fleet.length>1) {
        const remove=document.createElement('button');
        remove.className='delete';remove.textContent='×';
        remove.setAttribute('aria-label','Remove carrier '+(k+1));
        remove.onclick=()=>{fleet.splice(k,1);selected=0;panel();draw();};
        card.firstChild.append(remove);
      }
      const row=document.createElement('div');
      row.className='row count';
      row.innerHTML='Roverlings<div class="spacer"></div>';
      for(let n=1;n<=4;n++) {
        const btn=document.createElement('button');
        btn.textContent=n;
        btn.setAttribute('aria-label','Carrier '+(k+1)+', '+n+' roverlings');
        btn.setAttribute('aria-pressed',n===count);
        if(n===count) btn.className='chosen';
        btn.onclick=()=>{selected=k;fleet[k].count=n;panel();};
        row.append(btn);
      }
      card.append(row);
    }
    $('fleet').append(card);
  });
  stats();
}

function stats() {
  const t=survey?.time ?? 0, area=survey?.area ?? 0;
  const done=t===+$('duration').value;
  $('state').textContent=running?'● Surveying':done?'Complete':survey?'Paused':'Ready';
  $('go').textContent=running?'Ⅱ  Pause':done?'New survey':survey?'▶  Resume':'▶  Deploy';
  $('progress').max=+$('duration').value;
  $('progress').value=t;
  $('clock').textContent=timeText(t)+' / '+timeText(+$('duration').value);
  $('area').textContent=+area.toFixed(2)+' m²';
  $('percent').textContent=+(area/40.96).toFixed(1)+'%';
  let total=0;
  if(survey) fleet.forEach((b,k)=>{
    const scouts=survey.scouts.filter(s=>s.team===k);
    const meters=scouts.reduce((a,s)=>a+s.meters,0);
    total+=meters;
    $('team'+k).textContent=scouts.filter(s=>s.track.length).length+'/'+b.count+' deployed  ·  '+meters+' m traveled';
  });
  $('travel').textContent=total+' m';
  const notes=survey?.observations ?? [];
  $('journal').hidden=!notes.length;
  $('noteCount').textContent='Observations · '+notes.length;
  if(!notes.length) $('notes').replaceChildren();
  for(const note of notes.slice($('notes').childElementCount)) {
    const item=document.createElement('p');
    item.textContent=timeText(note.time_s)+' · '+note.team+'.'+note.scout+' · '+note.label+
      ' · '+note.slope_deg+'° at ('+note.x_m+', '+note.y_m+') m';
    item.style.color=colors[note.team-1];
    $('notes').prepend(item);
  }
}

function reset() {
  survey=null;running=false;pending=0;selected=0;
  panel();draw();
}

let importedOptions=null;
function studyOptions() {
  if(importedOptions) return importedOptions;
  const mode=$('strategy').value;
  const choices=mode==='compare'?['shared','resilient']:[mode];
  const return_home=$('return').checked;
  return {trials:+$('trials').value,requirements:{recovered_pct:+$('target').value,
    reserve_pct:+$('reserve').value,max_losses:0,return_home},
    designs:choices.map(strategy=>({name:strategy[0].toUpperCase()+strategy.slice(1),strategy,
      radio_m:+$('radio').value,recall_s:return_home?+$('duration').value/3:0}))};
}

function restoreStudy(options) {
  const req=options?.requirements, first=options?.designs?.[0];
  importedOptions=null;
  $('trials').value=options?.trials??3;
  $('target').value=req?.recovered_pct??10;
  $('reserve').value=req?.reserve_pct??15;
  $('return').checked=req?.return_home===true;
  $('radio').value=first?.radio_m??60;
  $('strategy').value=options?.designs?.length>1?'compare':first?.strategy??'shared';
  if(!$('strategy').value) $('strategy').value='shared';
  if(options && JSON.stringify(options)!==JSON.stringify(studyOptions())) {
    const {plan,schema,...original}=options;
    importedOptions=original;
  }
  $('imported').hidden=!importedOptions;
  $('simple').hidden=!!importedOptions;
  $('advanced').textContent=importedOptions?JSON.stringify(importedOptions,null,2):'';
}

function openResults(data,restorePlan=true) {
  if(!data.study?.plan || !Array.isArray(data.comparison)) throw Error('Choose results from an exported planner deployment.');
  if(restorePlan) restore({...data.study.plan,study:data.study});
  $('study').open=true;
  $('outcomes').replaceChildren();
  const title=document.createElement('strong');
  title.textContent='Recorded results · medians';
  $('outcomes').append(title);
  for(const row of data.comparison){
    const line=document.createElement('div');
    line.textContent=row.name+' · '+row.successes+'/'+row.trials+' passed\n'+
      row.median.recovered_pct.toFixed(1)+'% recovered · '+row.median.reserve_pct.toFixed(1)+'% reserve\n'+
      row.any_loss_pct.toFixed(1)+'% of trials lost a scout';
    $('outcomes').append(line);
  }
  $('outcomes').scrollIntoView({block:'nearest'});
}

function planData() {
  const carriers=fleet.map(b=>({x_m:X(b.i)/2,y_m:Y(b.i)/2,count:b.count,approx_deg:locationAt(b.i)}));
  const plan={schema,study:studyOptions(),site:sites[siteIndex].site,carriers,duration_s:+$('duration').value};
  if (survey) plan.preview={model:'shared-grid-v1',elapsed_s:survey.time,scanned_m2:survey.area,observations:survey.observations,
    scouts:survey.scouts.map(s=>({carrier:s.team+1,release_s:s.release,distance_m:s.meters,track_1hz_m:s.track.map(xy)}))};
  return plan;
}

function restore(plan) {
  const index=sites.findIndex(({site})=>plan.site && Object.keys(site).every(k=>JSON.stringify(site[k])===JSON.stringify(plan.site[k])) &&
    Object.keys(plan.site).length===Object.keys(site).length);
  if(index<0) throw Error('Different terrain. Open the original planner or regenerate its seed and difficulty.');
  if(plan.schema!==schema || !Array.isArray(plan.carriers) || !plan.carriers.length || plan.carriers.length>4 ||
     ![60,180,360,600].includes(plan.duration_s)) throw Error('Invalid survey plan.');
  const mask=bytes(sites[index].park), bases=[];
  for (const {x_m:x,y_m:y,count} of plan.carriers) {
    if (![x,y].every(v=>Number.isFinite(v) && v>=0 && v<64 && Number.isInteger(v*2)) ||
        ![1,2,3,4].includes(count) || nearest(mask,bases,x,y,0)<0) throw Error('Invalid carrier placement.');
    bases.push({i:cell(x,y),count});
  }
  $('duration').value=plan.duration_s;
  restoreStudy(plan.study);
  openSite(index,bases);
}

function finish() {
  running=false;
  const plan=planData();
  historyRuns.push(plan);
  const button=document.createElement('button');
  button.textContent='#'+historyRuns.length+'  '+plan.site.terrain+'  ·  '+survey.scouts.length+' scouts  ·  '+survey.time+'s  ·  '+survey.area+' m²';
  button.title='Restore this starting layout';
  button.onclick=()=>restore(plan);
  $('runs').prepend(button);
  $('history').hidden=false;
  $('history').open=true;
}

function animate(now) {
  if (running) {
    pending+=Math.min(250,now-lastTime)*parseInt($('speed').value)/1000;
    if(pending>=1) {
      while(pending>=1 && running) {
        survey.tick(); pending--;
        if(survey.time===+$('duration').value) finish();
      }
      stats(); draw();
    }
  }
  lastTime=now;
  requestAnimationFrame(animate);
}

$('go').onclick=()=>{
  if(survey?.time===+$('duration').value) return reset();
  if(!survey) {
    try {survey=new Survey(drive,fleet,(x,y)=>heights[5*y*640+5*x]/unit);}
    catch(error) {return notify(error.message);}
  }
  running=!running;
  lastTime=performance.now();
  panel();
};
$('reset').onclick=reset;
$('add').onclick=()=>{selected=selected===fleet.length?0:fleet.length;panel();};
$('duration').onchange=()=>{$('outcomes').replaceChildren();stats()};
$('study').oninput=()=>$('outcomes').replaceChildren();
$('history').hidden=true;
$('simplify').onclick=()=>{
  importedOptions=null;
  $('imported').hidden=true;$('simple').hidden=false;
  $('outcomes').replaceChildren();
};
function validOptions(){
  if(importedOptions) return true;
  for(const input of document.querySelectorAll('#study input[type=number]')){
    if(!input.value || !input.checkValidity()){
      $('study').open=true;input.focus();notify('Check the physics study inputs.');return false;
    }
  }
  return true;
}
const runner=document.querySelector('meta[name=runner]');
if(runner){
  const button=$('evaluate'), result=$('evaluation');
  button.hidden=false;
  button.onclick=async()=>{
    if(!validOptions()) return;
    const plan=planData();delete plan.preview;
    button.disabled=true;
    result.textContent='Running physics locally. Follow trial progress in the terminal.';
    try{
      const response=await fetch('/study',{method:'POST',headers:{'X-Runner':runner.content,'Content-Type':'application/json'},body:JSON.stringify(plan)});
      const paths=await response.json();
      if(!response.ok)throw Error(paths);
      const data=await (await fetch(paths.results)).json();
      const current=planData();delete current.preview;
      if(JSON.stringify(plan)===JSON.stringify(current))openResults(data,false);
      const link=document.createElement('a');
      link.href=paths.report;link.target='_blank';link.rel='noopener';
      link.textContent='Open last comparison and replays ↗';
      result.replaceChildren(link);
    }catch(e){result.textContent='Physics run failed. '+e.message}
    finally{button.disabled=false}
  };
}
$('save').onclick=()=>{
  if(!validOptions())return;
  const blob=new Blob([JSON.stringify(planData(),null,2)],{type:'application/json'});
  const a=document.createElement('a');
  a.href=URL.createObjectURL(blob);
  a.download='roverluna-'+sites[siteIndex].site.name+'.json';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
$('load').onclick=()=>$('file').click();
$('file').onchange=async()=>{
  try {
    const file=$('file').files[0];
    if(!file) return;
    if(file.size>50000000) throw Error('File is too large. Open the study index instead.');
    const data=JSON.parse(await file.text());
    if(data.schema==='roverluna.results.v1') openResults(data);
    else restore(data);
    notify('Deployment restored.');
  } catch(e) {notify(e.message);}
  $('file').value='';
};
sites.forEach(({site},i)=>$('site').add(new Option(site.terrain==='lola'?'South pole · 01':'Lunar highlands',i)));
$('site').onchange=()=>openSite(+$('site').value);
openSite(0);
new ResizeObserver(renderTerrain).observe($('map'));
requestAnimationFrame(animate);
