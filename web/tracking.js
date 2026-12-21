// Space fixed at the player's initial forward yaw. Coordinates in metres, Y up, -Z forward.
// Timestamp in seconds. No controller buttons or action labels enter the classifier.
class Tracker {
 constructor(){this.reset()}
 reset(){
  this.base=null;this.reacquiring=false;this.prev=null;this.lock=false;this.hold={};this.samples=[]
  this.note='面朝角色，双手自然放低，保持一秒';this.neutral=0;this.stopped=false
 }
 clear(note){
  this.prev=null;this.reacquiring=true;this.samples.length=0;this.hold={};this.neutral=0;this.lock=true
  this.note=note;return null
 }
 feed(p){
  if(!p||!Number.isFinite(p.t)||![p.head,p.left,p.right,p.forward].every(v=>v&&v.length===3&&v.every(Number.isFinite)))
   return this.clear('追踪缺失，请让头显和双手进入追踪范围')
  const {head:h,forward:f,t}=p,dt=this.prev?t-this.prev.t:0
  if(this.prev&&(dt<=0||dt>.16))return this.clear('追踪中断，请重新放低双手')
  if(h[1]<.64||h[1]>2.35||-f[2]<.58||Math.abs(Math.hypot(...f)-1)>.06)
   return this.clear('请面朝角色，检查地面高度')
  if(this.prev){
   for(let k of ['head','left','right']){
    const d=Math.hypot(...p[k].map((x,i)=>x-this.prev[k][i]))
    if(d>.085+dt*(k==='head'?2.8:6))return this.clear('位姿跳变，请重新放低双手')
   }
  }
  this.prev=p
  const local=v=>[v[0]-h[0],v[1]-h[1],h[2]-v[2]]
  const a=local(p.left),b=local(p.right)
  if(Math.max(Math.hypot(...a),Math.hypot(...b))>1.36)return this.clear('手部位姿超出范围')
  const rest=a[0]<b[0]&&[a,b].every(v=>v[1]<-.32&&v[2]<.39&&Math.abs(v[0])<.51)
  const hold=(name,test,duration)=>{
   this.hold[name]=test?(this.hold[name]??t):null
   return test&&t-this.hold[name]>=duration
  }
  if(!this.base){
   this.note='面朝角色，双手自然放低，保持一秒'
   if(!rest||Math.abs(f[1])>.28){this.samples=[];return null}
   this.samples.push(p)
   const first=this.samples[0]
   if(Math.hypot(...first.head.map((x,k)=>x-h[k]))>.075){this.samples=[];return null}
   if(t-first.t>=.9){
    const avg=i=>this.samples.reduce((n,q)=>n+q.head[i],0)/this.samples.length
    this.base=[avg(0),avg(1),avg(2)];this.samples=[];this.reacquiring=false;this.lock=false;this.note='已校准，可以开始互动'
   }
   return null
  }
  const [x0,y0,z0]=this.base,drop=y0-h[1],lean=z0-h[2]
  const crossed=a[0]>.045&&b[0]<-.045&&Math.min(a[1],b[1])>-.48&&Math.max(a[1],b[1])<.08
  if(hold('crossed',crossed,.26)&&!this.stopped){
   this.stopped=true;this.lock=true;this.hold={};this.samples=[];this.note='双手交叉，互动已暂停';return 'halt'
  }
  if(this.lock){
   this.note=this.stopped?'已暂停，放低双手恢复':'请放低双手，恢复直立'
   if(hold('reset',rest&&Math.abs(drop)<.095&&Math.abs(f[1])<.28,.42)){
    const resume=this.stopped
    this.base[0]=h[0];this.base[2]=h[2]
    this.reacquiring=false;this.lock=false;this.hold={};this.samples=[];this.stopped=false;this.note='可以继续互动'
    if(resume)return 'resume'
   }
   return null
  }
  this.note='正在观察双手和头部'
  this.samples.push({t,a,b,head:h})
  while(t-this.samples[0].t>1.18)this.samples.shift()
  const fire=name=>{this.lock=true;this.samples=[];this.hold={};this.note='识别到'+captions[name];return name}
  if(crossed)return null
  if(hold('bow',drop>.095&&lean>.105&&f[1]<-.32&&rest&&Math.abs(h[0]-x0)<.45,.21))return fire('bow')
  if(drop>.105||f[1]<-.36){this.hold.welcome=this.hold.hand=null;this.samples=[];return null}
  if(hold('approach',lean>.34&&Math.abs(h[0]-x0)<.4&&Math.abs(drop)<.065&&Math.abs(f[1])<.21&&rest,.20))return fire('approach')
  if(hold('welcome',a[0]<-.48&&b[0]>.48&&Math.min(a[1],b[1])>-.46&&Math.max(a[1],b[1])<.19&&Math.abs(a[1]-b[1])<.30,.29))return fire('welcome')
  // A raised hand must move side to side, with at least two changes of direction.
  for(let key of ['a','b']){
   const xs=[]
   for(let i=this.samples.length-1;i>=0;i--){
    const v=this.samples[i][key]
    if(v[1]<-.17||v[2]<.015)break
    xs.push(v[0])
   }
   if(xs.length<4||Math.max(...xs)-Math.min(...xs)<.19)continue
   let dir=0,extreme=xs[0],turns=0
   for(let x of xs){
    let delta=x-extreme
    if(dir*delta>0)extreme=x
    else if(Math.abs(delta)>.112){if(dir)turns++;dir=Math.sign(delta);extreme=x}
   }
   if(turns>=2)return fire('wave')
  }
  const right=b[2]>.47&&b[1]>-.54&&b[1]<-.2&&Math.abs(b[0])<.4&&a[1]<-.32&&a[2]<.37
  if(hold('hand',right,.32))return fire('hand')
  return null
 }
}
// Deterministic input fixture for browsers without a headset. Values enter through Tracker.feed.
function replayPose(kind,t){
 const s=t-1.45,k=smooth(s/.42)*smooth((2.12-s)/.42)
 const head=[0,1.6,0],left=[-.23,.97,-.17],right=[.23,.97,-.17]
 let pitch=0
 if(kind==='pass'){
  const z=-4.3*smooth(s/3.5)
  for(const v of [head,left,right])v[2]+=z
 }
 if(kind==='approach'){head[2]-=.4*k;left[2]-=.4*k;right[2]-=.4*k}
 if(kind==='wave'){right[0]+=(.12+.17*Math.sin(11*s))*k;right[1]+=.69*k;right[2]-=.18*k}
 if(kind==='welcome'){left[0]-=.48*k;right[0]+=.48*k;left[1]+=.39*k;right[1]+=.39*k}
 if(kind==='bow'){head[1]-=.16*k;head[2]-=.27*k;pitch=.62*k}
 if(kind==='hand'){right[2]-=.42*k;right[1]+=.24*k}
 if(kind==='halt'){left[0]+=.38*k;right[0]-=.38*k;left[1]+=.35*k;right[1]+=.44*k;left[2]-=.16*k;right[2]-=.16*k}
 return {t,head,left,right,forward:[0,-Math.sin(pitch),-Math.cos(pitch)]}
}
function trackedReply(game,event,tr,p){
 if(tr&&(!tr.prev||tr.hold.crossed!=null)&&game.inflight)invalidate(game,'追踪中断或示停，已撤销')

 if(!event)return
 if(event==='halt'||event==='resume'){
  if(game.stop!==(event==='halt'))game.action('halt')
 }else if(!game.passing&&!game.stop&&!game.act&&game.t>=game.cool)game.reply(event,poseFeatures(tr,p))
}
function atRest(game){
 game.reset();game.armed=false;game.z=game.dist=2.2;game.notice=true;game.tip='请先校准'
}

// The headset and desktop replay share one observation path, including loss of tracking.
function updateTracked(g,tr,p,dt){
 const event=tr.feed(p)
 const ok=!!tr.prev&&!tr.reacquiring&&tr.hold.crossed==null
 if(!ok&&(g.pipe||g.act&&g.act.cancelled==null))invalidate(g,'追踪中断或示停，已撤销')
 const track={ready:ok&&!!tr.base&&!tr.stopped,x:tr.prev?p.head[0]:g.x,z:tr.prev?2.2+p.head[2]:g.z}
 g.advance(dt,{track})
 trackedReply(g,event,tr,p)
 g.commit(ok)
 return event
}
