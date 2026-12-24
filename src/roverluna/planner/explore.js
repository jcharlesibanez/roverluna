// Deterministic surface screening model. One tick is one second and one grid edge is 0.5 m.
const G = 128, cells = G * G, X = i => i % G, Y = i => Math.floor(i / G);
const distance = (i,j) => Math.hypot(X(i)-X(j), Y(i)-Y(j));
const inside = (x,y) => x >= 0 && x < G && y >= 0 && y < G;
const cell = (x,y) => Math.round(y*2)*G + Math.round(x*2);
const xy = i => [X(i)/2,Y(i)/2];

function nearest(mask, fleet, x, y, limit = Infinity) {
  let best = -1;
  for (let i=0; i<cells; i++) {
    if (!mask[i]) continue;
    const d = Math.hypot(X(i)/2-x, Y(i)/2-y);
    if (d <= limit && fleet.every(b => distance(i,b.i)>=12)) {
      best=i;
      limit=d;
    }
  }
  return best;
}

class Survey {
  constructor(drive, fleet, elevation=null) {
    this.time=0;
    this.elevation=elevation;
    this.observations=[];
    this.drive=drive.slice();
    this.owner=new Uint8Array(cells);
    this.area=0;
    this.scouts=[];
    this.parent=new Int32Array(cells);
    this.queue=new Int32Array(cells);
    for (const base of fleet) {
      for (let i=0; i<cells; i++) if (distance(i,base.i)<3) this.drive[i]=0;
    }
    fleet.forEach(({i,count},team) => {
      for (let k=0; k<count; k++) {
        const angle=2*Math.PI*k/count + Math.PI/4;
        let start=-1, best=Infinity;
        for (let j=0; j<cells; j++) {
          if (!this.drive[j] || distance(i,j)>5 || this.scouts.some(s=>s.i===j)) continue;
          const d=Math.hypot(X(j)-X(i)-3*Math.cos(angle), Y(j)-Y(i)-3*Math.sin(angle));
          if (d<best) { best=d; start=j; }
        }
        if (start<0) throw Error('No clear deployment path. Move carrier '+(team+1)+'.');
        this.scouts.push({team, scout:k+1, base:i, i:start, release:1+k*5, path:[], track:[], meters:0});
      }
    });
  }

  scan(s) {
    for (let y=Y(s.i)-5; y<=Y(s.i)+5; y++) {
      for (let x=X(s.i)-5; x<=X(s.i)+5; x++) {
        const j=y*G+x;
        if (inside(x,y) && !this.owner[j] && distance(j,s.i)<=5) {
          this.owner[j]=s.team+1;
          this.area+=0.25;
        }
      }
    }
    if (this.elevation) this.observe(s);
  }

  // Use only heights inside this scan. Opposing samples cancel the local slope
  // when looking for a depression. The preview has no underground layer.
  observe(s) {
    const x=X(s.i), y=Y(s.i);
    if(!inside(x-4,y-4) || !inside(x+4,y+4)) return;
    const h=(dx,dy)=>this.elevation(x+dx,y+dy);
    const gx=(h(4,0)-h(-4,0))/4, gy=(h(0,4)-h(0,-4))/4;
    const slope=Math.atan(Math.hypot(gx,gy))*180/Math.PI;
    const rim=[[4,0],[3,3],[0,4],[-3,3],[-4,0],[-3,-3],[0,-4],[3,-3]]
      .map(([a,b])=>h(a,b)-h(0,0)-(gx*a+gy*b)/2);
    const relief=Math.sqrt(rim.reduce((sum,v)=>sum+v*v,0)/rim.length);
    const label=rim.filter(v=>v>.13).length>=6?'Possible crater':
      relief>=.12?'Rough ground':slope>=15?'Steep slope':slope>=8?'Hillside':
      slope<=3 && relief<.05?'Level ground':null;
    const previous=s.previous;
    s.previous=label;
    if(!label || label!==previous || this.time-(s.note?.time_s ?? -100)<12) return;
    const [u,v]=xy(s.i);
    if(this.observations.some(o=>o.label===label && Math.hypot(o.x_m-u,o.y_m-v)<8)) return;
    s.note={time_s:this.time,team:s.team+1,scout:s.scout,x_m:u,y_m:v,label,
      slope_deg:+slope.toFixed(1),roughness_m:+relief.toFixed(3)};
    this.observations.push(s.note);
  }

  // Breadth-first search through observed ground. Prefer goals away from other assignments.
  route(s) {
    const goals=this.scouts.filter(o=>o!==s && o.track.length).map(o=>o.path[0] ?? o.i);
    const p=this.parent, q=this.queue;
    p.fill(-1);
    p[s.i]=s.i;
    q[0]=s.i;
    let head=0, tail=1, goal=-1, best=Infinity, depth=0;
    while (head<tail && depth<best) {
      const end=tail;
      while (head<end) {
        const i=q[head++];
        let frontier=false;
        for (const j of [i+1,i-1,i+G,i-G]) {
          // The blocked margin prevents wrapping around a row.
          if (!this.owner[j]) { frontier=true; continue; }
          if (p[j]===-1 && this.drive[j]) { q[tail++]=j; p[j]=i; }
        }
        if (!frontier || i===s.i) continue;
        // Resolve equal-length routes by continuing away from the deployment bay,
        // then favoring ground with more unobserved neighbors.
        const heading=Math.atan2(Y(s.i)-Y(s.base),X(s.i)-X(s.base));
        const bearing=Math.atan2(Y(i)-Y(s.i),X(i)-X(s.i));
        let cost=depth+0.45*(1-Math.cos(bearing-heading));
        for (const delta of [2,-2,2*G,-2*G]) if (this.owner[i+delta]) cost+=0.2;
        for (const g of goals) cost+=Math.max(0,14-distance(i,g));
        if (cost<best) { best=cost; goal=i; }
      }
      depth++;
    }
    for (let i=goal; i!==-1 && i!==s.i; i=p[i]) s.path.push(i);
  }

  tick() {
    this.time++;
    for (const s of this.scouts) {
      if (this.time<s.release) continue;
      if (s.track.length) {
        if (!s.path.length) this.route(s);
        if (s.path.length) { s.i=s.path.pop(); s.meters+=0.5; }
      }
      this.scan(s);
      s.track.push(s.i);
    }
  }
}
