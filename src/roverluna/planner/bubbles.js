// A callout follows the observing scout. Reserve markers and newer notes first.
function bubbles(pen, occupied, notes) {
  const overlay=pen.canvas;
  const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
  pen.save();
  pen.font='bold 13px system-ui';
  pen.textAlign='center';
  pen.textBaseline='middle';
  for(const {x,y,text,color,offset} of notes) {
    if(x<0 || x>=overlay.width || y<0 || y>=overlay.height) continue;
    const w=Math.ceil(pen.measureText(text).width)+22;
    for(const [side,shift] of [[-1,.5],[1,.5],[-1,.1],[-1,.9],[1,.1],[1,.9]]) {
      const left=clamp(x-w*shift,4,overlay.width-w-4), right=left+w;
      const cy=y+side*(offset+25), top=cy-15, bottom=cy+15;
      if(top<2 || bottom>overlay.height-2) continue;
      if(occupied.some(([l,t,r,b])=>left<r && right>l && top<b && bottom>t)) continue;
      occupied.push([left-3,top-3,right+3,bottom+3]);
      pen.fillStyle=color;
      pen.beginPath();
      pen.roundRect(left,top,w,30,9);
      pen.fill();
      const tip=clamp(x,left+13,right-13);
      pen.beginPath();
      pen.moveTo(tip-6,cy-side*14);
      pen.lineTo(x,y+side*offset);
      pen.lineTo(tip+6,cy-side*14);
      pen.fill();
      pen.fillStyle='#101416';
      pen.fillText(text,left+w/2,cy);
      break;
    }
  }
  pen.restore();
}
