const $ = id => document.getElementById(id);
const colors = ['#c4ff96','#79d5ff','#ffb87e','#d3acff'];
const bytes = data => Uint8Array.from(atob(data), c=>c.charCodeAt(0));
const clamp = (x,a,b) => Math.min(b,Math.max(a,x));
const mapCanvas=$('terrain'), overlay=$('overlay'), pen=overlay.getContext('2d');
let zoom=1, panX=0, panY=0, flat=false, slopes=false, scale, squash, lift, cx, cy, picks;
let unit, heights, grade, shade, drive, park;

function setTerrain(data) {
  unit=data.unit;
  heights=new Int16Array(bytes(data.heights).buffer);
  [grade,shade,drive,park]=[data.grade,data.shade,data.drive,data.park].map(bytes);
}

function project(x,y,z=0) {
  const h=heights[clamp(Math.round(y*10),0,639)*640+clamp(Math.round(x*10),0,639)]/unit;
  return [cx+(x-32)*scale,cy-((y-32)*squash+(h+z)*lift)*scale];
}

// Orthographic height field. Paint back to front, retaining the visible sample
// behind each pixel so clicks on steep faces use the same geometry as the view.
function renderTerrain() {
  const width=mapCanvas.clientWidth, height=mapCanvas.clientHeight;
  if (!width || !height) return;
  mapCanvas.width=overlay.width=width;
  mapCanvas.height=overlay.height=height;
  squash=flat?1:0.68;
  lift=Math.sqrt(1-squash*squash);
  scale=zoom*Math.min(width/67,height/(64*squash+8));
  cx=width/2+panX*scale;
  cy=height/2+panY*scale;
  const ctx=mapCanvas.getContext('2d'), image=ctx.createImageData(width,height);
  const pixels=image.data;
  picks=new Int32Array(width*height).fill(-1);
  for (let x=0;x<width;x++) {
    const ix=Math.round(320+10*(x-cx)/scale);
    if (ix<0 || ix>=640) continue;
    let prev;
    for (let y=639;y>=0;y--) {
      const i=y*640+ix;
      const screen=Math.round(cy-scale*((y/10-32)*squash+heights[i]/unit*lift));
      if (prev===undefined) prev=screen-1;
      const v=shade[i], t=Math.min(2,grade[i]/15);
      let r=v*.99,g=v,b=v*1.04;
      if (slopes) {
        const f=.47+v/350;
        r=(71+173*Math.min(1,t))*f;
        g=(189+7*t-106*Math.max(0,t-1))*f;
        b=(160-71*Math.min(1,t)-24*Math.max(0,t-1))*f;
      }
      for (let row=Math.max(0,prev+1); row<=screen && row<height; row++) {
        const index=row*width+x, j=index*4;
        pixels[j]=r; pixels[j+1]=g; pixels[j+2]=b; pixels[j+3]=255;
        picks[index]=i;
      }
      prev=screen;
    }
  }
  ctx.putImageData(image,0,0);
  const length=scale>40?2:scale>20?5:10;
  $('ruler').style.width=length*scale+'px';
  $('ruler').innerHTML='<span>'+length+' m</span>';
  $('tilt').textContent=flat?'3D':'2D';
  draw();
}

function pick(e) {
  const rect=overlay.getBoundingClientRect();
  const j=picks[Math.floor(e.clientY-rect.top)*overlay.width+Math.floor(e.clientX-rect.left)];
  return j>=0 ? [j%640/10,Math.floor(j/640)/10,grade[j]] : null;
}

function stroke(points,color,width=1) {
  pen.beginPath();
  for(const p of points) pen.lineTo(...p);
  pen.strokeStyle=color;
  pen.lineWidth=width;
  pen.stroke();
}

function rover(base,k) {
  const [x,y]=xy(base.i), [u,v]=project(x,y), color=colors[k];
  const size=Math.max(11,scale);
  pen.save();
  pen.translate(u,v);
  pen.scale(size,size);
  pen.strokeStyle=color;
  pen.lineWidth=1.6/size;
  pen.beginPath();
  pen.ellipse(0,0,2.45,2.45*squash,0,0,Math.PI*2);
  pen.fillStyle=color+'24';
  pen.fill();
  pen.stroke();
  // Six wheels, chassis, paired solar arrays and instrument mast.
  pen.fillStyle='#0007';
  pen.fillRect(-1,-.8,3.5,2);
  for(const side of [-1,1]) for (const x of [-1.2,0,1.2]) {
    pen.fillStyle='#121416';
    pen.fillRect(x-.38,side*squash-.32,.76,.64);
    pen.fillStyle='#55575a';
    pen.fillRect(x-.29,side*squash-.21,.58,.1);
  }
  pen.fillStyle='#5b6367';
  pen.fillRect(-1.52,-.8*squash-.35*lift,3.04,1.6*squash+.35*lift);
  pen.translate(0,-.65*lift);
  pen.fillStyle='#ebeeec';
  pen.fillRect(-1.53,-.82*squash,3.06,1.64*squash);
  pen.fillStyle='#203548';
  for(let a=0;a<5;a++) for(let b=0;b<2;b++) pen.fillRect(-1.43+.44*a,(-.72+.75*b)*squash,.39,.68*squash);
  pen.fillStyle=color;
  pen.fillRect(.82,-.75*squash,.33,1.5*squash);
  pen.fillStyle='#191f21';
  pen.fillRect(1,-lift,.13,lift);
  pen.fillRect(.77,-lift-.25,.65,.35);
  pen.fillStyle='#fafaff';
  pen.fillRect(.77,-lift-.32,.65,.12);
  pen.restore();
  const labelY=v-2.45*size*squash-20;
  stroke([[u,labelY],[u,v-size*squash*2.45]],color);
  pen.fillStyle='#101416';
  pen.beginPath();
  pen.roundRect(u-22,labelY-12,44,23,5);
  pen.fill();
  pen.fillStyle=color;
  pen.font='bold 12px monospace';
  pen.textAlign='center';
  pen.fillText('C–0'+(k+1),u,labelY+4);
}

function drawNotes() {
  const occupied=[];
  for(const base of fleet) {
    const [x,y]=project(...xy(base.i)), radius=Math.max(22,scale*2);
    occupied.push([x-radius,y-2.45*Math.max(11,scale)*squash-33,x+radius,y+radius]);
  }
  for(const s of survey.scouts) {
    const [x,y]=project(...xy(s.i)), r=Math.max(6,scale*.26+2);
    occupied.push([x-r,y-r,x+r,y+r]);
  }
  const active=survey.scouts.filter(s=>s.note && survey.time-s.note.time_s<12);
  bubbles(pen,occupied,active.sort((a,b)=>b.note.time_s-a.note.time_s).map(s=>{
    const [x,y]=project(...xy(s.i));
    return {x,y,text:s.note.label,color:colors[s.team],offset:Math.max(8,scale*.26+2)};
  }));
}

function draw() {
  pen.clearRect(0,0,overlay.width,overlay.height);
  if (survey) {
    const d=scale*.5;
    for (let i=0;i<cells;i++) {
      if(!survey.owner[i]) continue;
      const [x,y]=project(...xy(i));
      pen.fillStyle=colors[survey.owner[i]-1]+'44';
      pen.fillRect(x-d/2,y-d*squash/2,d+.4,d*squash+.5);
    }
    for(const s of survey.scouts) {
      if(!s.track.length) continue;
      const trail=s.track.map(i=>project(...xy(i)));
      stroke(trail,'#080e1355',4);
      stroke(trail,colors[s.team],2);
      const [u,v]=trail.at(-1);
      pen.fillStyle=colors[s.team];
      pen.strokeStyle='#111619';
      pen.lineWidth=2;
      pen.beginPath();
      pen.arc(u,v,Math.max(4,scale*.26),0,2*Math.PI);
      pen.fill(); pen.stroke();
    }
  }
  fleet.forEach(rover);
  if (survey) drawNotes();
}

let drag=null;
overlay.onpointerdown=e=>{
  overlay.setPointerCapture(e.pointerId);
  drag={x:e.clientX,y:e.clientY,panX,panY,moved:false};
};
overlay.onpointermove=e=>{
  if(drag) {
    const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
    if(Math.hypot(dx,dy)>4 || drag.moved) {
      drag.moved=true;
      panX=clamp(drag.panX+dx/scale,-32,32);
      panY=clamp(drag.panY+dy/scale,-32*squash,32*squash);
      renderTerrain();
    }
  }
  const hit=pick(e);
  $('cursor').textContent=hit?'X '+hit[0].toFixed(1)+'  Y '+hit[1].toFixed(1)+' m  ·  '+hit[2]+'°':'64 × 64 m';
};
overlay.onpointercancel=()=>drag=null;
overlay.onpointerup=e=>{
  if(drag && !drag.moved && !survey) place(pick(e));
  drag=null;
};
function magnify(factor) {
  zoom=clamp(zoom*factor,.65,5);
  renderTerrain();
}
overlay.onwheel=e=>{e.preventDefault();magnify(Math.exp(-e.deltaY*.0015));};
$('plus').onclick=()=>magnify(1.35);
$('minus').onclick=()=>magnify(1/1.35);
$('home').onclick=()=>{zoom=1;panX=panY=0;flat=false;renderTerrain();};
$('tilt').onclick=()=>{flat=!flat;renderTerrain();};
for (const id of ['plain','slope']) $(id).onclick=()=>{
  slopes=id==='slope';
  $('key').hidden=!slopes;
  $('plain').classList.toggle('active',!slopes);
  $('slope').classList.toggle('active',slopes);
  renderTerrain();
};
