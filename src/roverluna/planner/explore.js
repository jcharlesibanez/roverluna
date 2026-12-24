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
  constructor(drive, fleet) {
    this.time=0;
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
        this.scouts.push({team, base:i, i:start, release:1+k*5, path:[], track:[], meters:0});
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
