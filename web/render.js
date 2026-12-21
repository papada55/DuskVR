// Perspective rasterization. Both actors share one per-pixel depth buffer.
const coats=[
 [0,0xe96632,0x434359,0x252437,0xffca9e,0xffeeaa,0x442943],
 [0,0x159dba,0x283655,0x17233b,0xf6c6a5,0xb4ffff,0x103958]
]
class View{
 constructor(canvas,make){
  const w=this.w=canvas.width,h=this.h=canvas.height
  this.c=canvas.getContext('2d')
  this.sky=make(w,h);this.backdrop()
  this.buffer=make(w,h);this.ctx=this.buffer.getContext('2d')
  this.frame=this.ctx.createImageData(w,h);this.rgb=new Uint32Array(this.frame.data.buffer)
  this.depth=new Float32Array(w*h);this.proj=new Float32Array(V.length)
  this.npc=new Avatar();this.player=new Avatar();this.angle=.83;this.showRig=false
 }
 backdrop(){
  const c=this.sky.getContext('2d'),w=this.w,h=this.h
  c.save();c.scale(w/1200,h/680)
  let seed=70,rand=()=>((seed=seed*16807%2147483647)/2147483647)
  const grad=c.createLinearGradient(0,0,0,370)
  ;['#65649c','#c18ba3','#fdac87','#ffdb9f','#ffd597'].forEach((v,i)=>grad.addColorStop(i/4,v))
  c.fillStyle=grad;c.fillRect(0,0,1200,680)
  let halo=c.createRadialGradient(336,144,35,336,144,270)
  halo.addColorStop(0,'#fff7ad96');halo.addColorStop(1,'#ffb37700')
  c.fillStyle=halo;c.fillRect(0,0,1200,450)
  c.fillStyle='#fff5cd';c.beginPath();c.arc(336,144,49,0,Math.PI*2);c.fill()
  for(let i=0;i<45;i++){
   c.fillStyle='rgba(255,219,185,'+rand()*.28+')'
   c.beginPath();c.ellipse(rand()*1300,rand()*150+25,rand()*136,rand()*3,-.026,0,Math.PI*2);c.fill()
  }
  for(let i=0;i<8;i++){
   let x=475+rand()*148,y=70+rand()*52,s=3+rand()*5
   c.lineWidth=1.5;c.strokeStyle='#534564';c.beginPath();c.moveTo(x-s,y-1);c.quadraticCurveTo(x-3,y-2,x,y+2);c.quadraticCurveTo(x+3,y-3,x+s,y-4);c.stroke()
  }
  for(let k=0;k<4;k++){
   c.fillStyle=['#d68f8d','#a7778d','#775f80','#494965'][k]
   c.beginPath();c.moveTo(0,330)
   for(let i=0;i<=1200;i+=3){
    let y=203+35*k-98*Math.pow(Math.abs(i-492)/710,1.7)+Math.sin(.014*i+k*2.35)*27+Math.sin(.032*i+4*k)*8+Math.sin(.084*i)*4+rand()*5
    c.lineTo(i,Math.min(329,y))
    if(k>1&&rand()>.48)c.lineTo(i+1,y-rand()*(k-1)*8)
   }
   c.lineTo(1200,330);c.fill()
  }
  let sea=c.createLinearGradient(0,330,0,490)
  sea.addColorStop(0,'#eea994');sea.addColorStop(.18,'#a88295');sea.addColorStop(1,'#484665')
  c.fillStyle=sea;c.fillRect(0,330,1200,350)
  for(let i=0;i<560;i++){
   let y=330+rand()*120,x=rand()*1200
   c.fillStyle=Math.abs(x-330)<90*rand()?'#ffdf9cbb':'#ffdeb52a'
   c.fillRect(x,y,rand()*37,rand()*2)
  }
  c.restore()
 }
 project(x,y,z){
  const u=x*this.ca-z*this.sa,q=x*this.sa+z*this.ca,d=q*this.cp+(y-.92)*this.sp
  const sc=this.focal/Math.max(.01,this.zoom-d)
  return [this.w*.5+(u-this.cu)*sc,this.h*.52-((y-.92)*this.cp-(q-this.cq)*this.sp)*sc,d,sc]
 }
 actor(a,x,z,yaw,theme){
  const p=this.proj,v=a.vertices,cs=Math.cos(yaw-this.angle),sn=Math.sin(yaw-this.angle)
  const ox=x*this.ca-z*this.sa,oz=x*this.sa+z*this.ca,w=this.w,h=this.h
  for(let i=0;i<v.length;i+=3){
   const u=ox+cs*v[i]+sn*v[i+2],q=oz-sn*v[i]+cs*v[i+2],y=v[i+1]-.92
   const d=q*this.cp+y*this.sp,s=this.focal/(this.zoom-d)
   p[i]=w*.5+(u-this.cu)*s;p[i+1]=h*.52-(y*this.cp-(q-this.cq)*this.sp)*s;p[i+2]=d
  }
  const depth=this.depth,rgb=this.rgb,pal=coats[theme]
  const lx=-.73*cs-.34*sn,ly=.594,lz=-.73*sn+.34*cs
  for(let k=0;k<F.length;k+=3){
   let i=F[k]*3,j=F[k+1]*3,l=F[k+2]*3,x0=p[i],y0=p[i+1],x1=p[j],y1=p[j+1],x2=p[l],y2=p[l+1]
   let xlo=Math.max(0,Math.ceil(Math.min(x0,x1,x2))),xhi=Math.min(w-1,Math.floor(Math.max(x0,x1,x2)))
   let ylo=Math.max(0,Math.ceil(Math.min(y0,y1,y2))),yhi=Math.min(h-1,Math.floor(Math.max(y0,y1,y2)))
   if(xlo>xhi||ylo>yhi)continue
   let ax=x1-x0,ay=y1-y0,bx=x2-x0,by=y2-y0,det=ax*by-bx*ay
   if(Math.abs(det)<1e-7)continue
   let ux=v[j]-v[i],uy=v[j+1]-v[i+1],uz=v[j+2]-v[i+2],vx=v[l]-v[i],vy=v[l+1]-v[i+1],vz=v[l+2]-v[i+2]
   let nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx
   let inv=(det<0?1:-1)/Math.sqrt(nx*nx+ny*ny+nz*nz+1e-30)
   let L=(nx*lx+ny*ly+nz*lz)*inv,rim=Math.pow(1-clamp((-sn*nx+cs*nz)*inv),4)
   let s=.64+.51*Math.max(0,L)+ny*inv*.12
   let mat=M[F[k+1]]===M[F[k+2]]?M[F[k+1]]:M[F[k]],col=pal[mat]
   let r=Math.min(255,(col>>16)*s+rim*70+9)|0,g=Math.min(255,((col>>8)&255)*s+rim*42+5)|0,b=Math.min(255,(col&255)*s+rim*37+15)|0
   let color=0xff000000|(b<<16)|(g<<8)|r,d=p[i],dz1=p[j]-d,dz2=p[l]-d
   by/=det;ay/=det;bx/=det;ax/=det
   for(let py=ylo;py<=yhi;py++){
    let u=(xlo-x0)*by-(py-y0)*bx,vv=(py-y0)*ax-(xlo-x0)*ay
    for(let px=xlo,at=py*w+px;px<=xhi;px++,at++,u+=by,vv-=ay){
     if(u<-.00005||vv<-.00005||u+vv>1.00005)continue
     let z=d+dz1*u+dz2*vv
     if(z>depth[at]){rgb[at]=color;depth[at]=z}
    }
   }
  }
  if(this.showRig){
   a.screen=[]
   for(let i=0;i<N;i++){
    let [xx,y,zz]=a.joints.subarray(i*3,i*3+3),u=ox+cs*xx+sn*zz,q=oz-sn*xx+cs*zz
    a.screen.push(this.project(u*this.ca+q*this.sa,y,-u*this.sa+q*this.ca))
   }
  }
 }
 floor(g){
  const c=this.c,w=this.w,h=this.h
  const point=(u,y,q)=>this.project(u*this.ca+q*this.sa,y,-u*this.sa+q*this.ca)
  const line=(a,b,col,l=1)=>{c.strokeStyle=col;c.lineWidth=l;c.beginPath();c.moveTo(...a.slice(0,2));c.lineTo(...b.slice(0,2));c.stroke()}
  const edge=this.cq-5.6
  const front=point(0,0,edge)[1],top=point(0,.55,edge)[1]
  let stone=c.createLinearGradient(0,front,0,h)
  stone.addColorStop(0,'#9e7e85');stone.addColorStop(.42,'#585775');stone.addColorStop(1,'#282e4c')
  c.fillStyle=stone;c.fillRect(0,front,w,h)
  c.save();c.beginPath();c.rect(0,front,w,h);c.clip()
  const cellX=Math.round((g.x+g.npcX)/2),cellZ=Math.round((g.z+g.npcZ)/2)
  for(let i=-13;i<=13;i++){
   for(let axis=0;axis<2;axis++){
    let last=null
    for(let j=-12;j<=12;j++){
     const x=cellX+(axis?i:j),z=cellZ+(axis?j:i),q=x*this.sa+z*this.ca,p=this.project(x,0,z)
     if(q>=this.cq+5.6){last=null;continue}
     if(last)line(last,p,'#27204255',1.6)
     last=p
    }
   }
  }
  const gloss=c.createLinearGradient(0,0,w,0)
  gloss.addColorStop(.05,'#ffb87c00');gloss.addColorStop(.26,'#ffb87c45');gloss.addColorStop(.5,'#ffb87c00')
  c.fillStyle=gloss;c.fillRect(0,front,w,h);c.restore()
  // Distant parapet and lit stone lanterns, in camera-relative coordinates.
  const shift=(this.cu*.22*point(0,0,edge)[3])%(w*.136)
  for(let i=-6;i<=6;i++){
   let x=w*.5+i*w*.136-shift
   line([x,front],[x,top-4],'#44344d',9)
  }
  for(let y of [top,front-9,front])line([0,y],[w,y],'#403447',y===top?7:4)
  line([0,top-4],[w,top-4],'#f7ac7e',2)
  for(let x of [w*.057,w*.943]){
   let s=w/1200,y=front
   c.save();c.translate(x,y);c.scale(s,s);c.fillStyle='#302a43'
   for(let [a,b] of [[52,9],[31,16],[18,74],[42,8],[30,41],[52,6],[28,6],[13,5],[5,9]]){
    c.fillRect(-a/2,-b,a,b);c.translate(0,-b)
   }
   c.fillStyle='#ffdf94';c.fillRect(-11,46,22,32)
   let glow=c.createRadialGradient(0,60,0,0,60,76)
   glow.addColorStop(0,'#ffce6faa');glow.addColorStop(1,'#ff803000')
   c.fillStyle=glow;c.fillRect(-80,-20,160,160);c.restore()
  }
  // Keep a faint marker at the original spot while the character steps aside.
  if(g.passing){
   const [a,b,,sc]=this.project(g.homeX,0,g.homeZ)
   c.save();c.globalAlpha=.7*Math.abs(g.laneX)/SIDE
   c.translate(a,b);c.scale(sc,sc*(this.sp+.92*sc/this.focal))
   c.setLineDash([.09,.065]);c.lineWidth=2/sc;c.strokeStyle='#ffd19d'
   c.beginPath();c.arc(0,0,.454,0,7);c.stroke();c.restore()
  }
  for(let [x,z,color] of [[g.npcX,g.npcZ,'#ffc78c'],[g.x,g.z,'#77ecff']]){
   let [a,b,,sc]=this.project(x,0,z)
   c.save();c.translate(a,b);c.scale(sc,sc*(this.sp+.92*sc/this.focal))
   for(let k=0;k<7;k++){
    c.fillStyle='#17132d24';c.beginPath();c.ellipse(.04,.01,.28+.032*k,.13+.023*k,-.12,0,7);c.fill()
   }
   c.strokeStyle=color;c.lineWidth=2/sc;c.beginPath();c.arc(0,0,.454,0,7);c.stroke()
   c.restore()
  }
 }
 draw(g){
  const c=this.c,w=this.w,h=this.h
  const dt=clamp(g.t-(this.lastDraw??g.t),0,.25)
  this.lastDraw=g.t
  if(g.following&&!this.manualView)this.angle=turn(this.angle,g.heading+1.50,4.5,dt)
  const elevation=.17+.18*Math.abs(g.laneX)/SIDE
  this.ca=Math.cos(this.angle);this.sa=Math.sin(this.angle);this.cp=Math.cos(elevation);this.sp=Math.sin(elevation)
  this.cu=((g.x+g.npcX)*this.ca-(g.z+g.npcZ)*this.sa)*.5;this.cq=((g.x+g.npcX)*this.sa+(g.z+g.npcZ)*this.ca)*.5
  this.zoom=5.3+.84*g.dist+this.cq*this.cp;this.focal=1.135*w
  c.drawImage(this.sky,0,0);this.floor(g)
  this.depth.fill(-Infinity);this.rgb.fill(0)
  this.npc.updateNPC(g)
  this.player.update(g.t,g.guest,g.phase,g.walk,0,0)
  this.actor(this.npc,g.npcX,g.npcZ,0,0);this.actor(this.player,g.x,g.z,g.yaw,1)
  this.ctx.putImageData(this.frame,0,0);c.drawImage(this.buffer,0,0)
  if(this.showRig)for(let a of [this.npc,this.player]){
   c.lineWidth=1.6;c.strokeStyle='#93fff8';c.fillStyle='#fff5bb'
   for(let i=1;i<N;i++){
    let [x,y]=a.screen[i],[u,v]=a.screen[DATA.parents[i]]
    c.beginPath();c.moveTo(x,y);c.lineTo(u,v);c.stroke()
    c.beginPath();c.arc(x,y,i<15||i>=67?3:1.4,0,7);c.fill()
   }
  }
  for(let [x,z,label,color] of [[g.npcX,g.npcZ,'NPC','#ffd495'],[g.x,g.z,'YOU','#9cf4ff']]){
   if(label==='YOU'&&g.guest?.event==='rally')continue
   let [a,b]=this.project(x,1.91,z)
   c.fillStyle='#1a1836cc';c.beginPath();c.roundRect(a-31,b-22,62,25,12);c.fill()
   c.fillStyle=color;c.font='bold 15px sans-serif';c.textAlign='center';c.fillText(label,a,b-4)
   c.beginPath();c.moveTo(a-5,b+7);c.lineTo(a+5,b+7);c.lineTo(a,b+12);c.fill()
  }
 }
}
