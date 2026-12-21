/* World-space encounter. X right, Y up, Z from the NPC's home toward the player. Metres. */
const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),smooth=x=>(x=clamp(x),x*x*(3-2*x)),lerp=(a,b,f)=>a+(b-a)*f
function damp(a,b,k,dt){return lerp(a,b,1-Math.exp(-dt*k))}
function turn(a,b,k,dt){return a+Math.atan2(Math.sin(b-a),Math.cos(b-a))*(1-Math.exp(-k*dt))}
const playerClips={wave:'p12',bow:'p1',welcome:'p6',hand:'p20'}
const captions={approach:'迎面走近',wave:'挥手',bow:'鞠躬',welcome:'张开双臂',hand:'伸手邀握',rally:'向我集合'}
function begin(id,event,t,duration=3.55){return {id,event,t,duration}}

// Yield to an oncoming path, independently of the latency or choice of the social model.
// The conversational approach stops before the through-walk threshold.
const SIDE=1.10,TURN=.96
function passage(g,dt,tracked){
 // Evaluate the lane in the NPC's last stationary frame. Lock that frame
 // until the two side steps finish, even if the player changes direction.
 const c=Math.cos(g.heading),s=Math.sin(g.heading),dx=g.x-g.homeX,dz=g.z-g.homeZ
 const x=dx*c-dz*s,z=dx*s+dz*c,vx=g.vx*c-g.vz*s,vz=g.vx*s+g.vz*c
 let pass=g.passing
 if(!pass){
  const time=z/Math.max(.01,-vz),crossX=x+vx*time
  // Stable heading first; the usual approach stops at ~2.2 m. A headset starts
  // at 2.2 m, so a short lean, bow or the existing 40 cm gesture is insufficient.
  const closing=z>0&&z<3.4&&vz<-.25&&-vz>.72*Math.hypot(vx,vz)
  const conflict=closing&&Math.abs(crossX)<.94&&Math.abs(x)<1.48
  g.oncoming=conflict?g.oncoming+dt:0
  if(g.oncoming<.14||z>(tracked?1.64:2.12))return
  const side=crossX>.055||(Math.abs(crossX)<=.055&&x>.10)?-1:1
  pass=g.passing={target:side*SIDE,clear:0,start:g.t,minGap:Infinity}
  g.sideStep={from:0,to:pass.target,u:0,duration:clamp(time*.88,.84,1.25)}
  g.lastPass=null;g.armed=false;g.pending=null;g.approachTime=0;g.oncoming=0
  // A compatible open-lane gesture can finish its lead-in. Other requests
  // must not raise the arms into the path or commit late as the visitor passes.
  if(g.inflight||g.act&&g.act.id!==22)invalidate(g)
 }
 const away=Math.max(0,Math.min(x,x-pass.target),Math.min(-x,pass.target-x))
 const outside=z< -1.28||z>2.55||away>1.48
 const reentry=(z<0&&vz>.20&&z> -2.35)||(z>=0&&vz<-.20&&z<3.15)
 const safe=outside&&!reentry
 if(!g.sideStep){
  pass.clear=safe?pass.clear+dt:0
  if(pass.clear>.4)g.sideStep={from:pass.target,to:0,u:0,duration:1.25}
 }
 const step=g.sideStep
 if(!step)return
 if(!step.to&&!safe){
  // A visitor turned back. Retrace the exact same pose and foot contacts.
  step.from=0;step.to=pass.target;step.u=1-step.u;pass.clear=0
 }
 step.u=clamp(step.u+dt/step.duration)
 g.laneX=lerp(step.from,step.to,smooth(step.u));g.npcYaw=-g.laneX*TURN/SIDE
 g.npcX=g.homeX+c*g.laneX;g.npcZ=g.homeZ-s*g.laneX
 if(step.u===1){
  g.sideStep=null
  if(!step.to){
   g.lastPass={...pass,end:g.t}
   g.passing=null;g.laneX=g.npcYaw=0
   g.tip='已回到原位 · 可按 R 复位或再次走近'
  }
 }
}
// Continuous pursuit in the open game scene. The command latches, not the
// destination. Use measured displacement for gait phase and a dead band at rest.
const FOLLOW_GAP=1.55,MAX_FOLLOW_SPEED=1.95
function signedAngle(a){return Math.atan2(Math.sin(a),Math.cos(a))}
function pursue(g,dt){
 const dx=g.x-g.npcX,dz=g.z-g.npcZ,r=Math.hypot(dx,dz),error=r-FOLLOW_GAP
 const aim=r>.25?signedAngle(Math.atan2(dx,dz)-g.heading):0
 g.heading+=clamp(aim,-3.4*dt,3.4*dt)
 if(error>.15)g.chasing=true
 if(error<.012)g.chasing=false
 const speed=g.chasing?Math.min(MAX_FOLLOW_SPEED,3.6*error)*smooth(Math.cos(aim)):0
 // Brake before reaching the requested gap, including after sudden stops.
 g.followSpeed=clamp(g.followSpeed+clamp(speed-g.followSpeed,-5*dt,3.8*dt),0,Math.max(0,error/dt))
 const ds=g.followSpeed*dt
 if(ds>0){
  g.npcX+=ds*dx/r;g.npcZ+=ds*dz/r
  g.homeX=g.npcX;g.homeZ=g.npcZ
  g.travel+=ds;g.npcPhase=(g.npcPhase+ds/1.076)%1
 }
 g.npcWalk=damp(g.npcWalk,clamp(g.followSpeed/.55),13,dt)
 g.tip=g.chasing?'跟随已开启 · 移动或转弯试试':'正在等你 · 继续移动就会跟上'
}
class Encounter{
 constructor(){this.reset()}
 reset(){
  invalidate(this)
  Object.assign(this,{t:0,x:0,z:5.55,vx:0,vz:0,yaw:Math.PI,look:0,attention:0,phase:0,walk:0,dist:5.55,
   npcX:0,npcZ:0,heading:0,homeX:0,homeZ:0,laneX:0,npcYaw:0,
   npcWalk:0,npcPhase:0,following:false,chasing:false,followSpeed:0,travel:0,signalSource:null,roaming:false,followEnd:null,
   sideStep:null,passing:null,lastPass:null,oncoming:0,trackingPaused:false,
   approachTime:0,armed:true,far:0,stop:false,notice:false,auto:false,act:null,guest:null,pending:null,history:[],cool:0,tip:'向前走近，看看对方的反应'})
 }
 get signaling(){return !!this.signalSource}
 get forwardGap(){return (this.x-this.npcX)*Math.sin(this.heading)+(this.z-this.npcZ)*Math.cos(this.heading)}
 get facing(){return this.dist>0&&this.forwardGap/this.dist>.53}
 get near(){return this.facing&&this.dist>=1.23-1e-6&&this.dist<=3.6}
 get passState(){return this.trackingPaused?'等待追踪':!this.sideStep?'等候通过':this.sideStep.to?'侧身让行':'正在回位'}
 get state(){
  if(this.stop)return '暂停互动'
  if(this.passing)return this.passState
  if(this.signaling)return '发出集合手势'
  if(this.following){
   if(this.trackingPaused)return '等待追踪'
   if(!this.chasing)return '跟随待命'
   return this.dist>2.3?'正在靠拢':'持续跟随'
  }
  if(this.inflight)return '千问推理中'
  if(this.failure)return '未执行'
  if(this.act)return '正在回应'
  if(this.pending)return '观察手势'
  if(!this.notice)return '等待相遇'
  return this.armed||!this.history.length||this.roaming?'注意到你':'已打招呼'
 }
 signal(){
  if(this.following||this.signaling){this.cancelFollow('已停止跟随 · 按 5 再次集合');return}
  if(this.stop||this.passing)return
  invalidate(this)
  this.auto=false;this.armed=false;this.pending=null;this.signalSource={actor:new Avatar(),samples:[]}
  this.guest=begin(null,'rally',this.t,2.15)
  this.tip='向我集合 · 右手在头旁画一圈'
 }
 cancelFollow(note){
  if(!this.following&&!this.signaling)return
  this.followEnd=this.t;this.following=this.chasing=false;this.signalSource=null
  this.npcWalk=this.followSpeed=this.oncoming=this.approachTime=0
  if(this.guest?.event==='rally')this.guest=null
  this.armed=false;this.lastPass=null
  this.tip=note||'已停止跟随'
 }
 action(event){
  if(event==='halt'){
   this.cancelFollow()
   invalidate(this)
   this.stop=!this.stop;this.auto=false;this.pending=null;this.guest=null
   this.armed=false;this.approachTime=this.oncoming=0;this.vx=this.vz=0
   this.tip=this.stop?'已示停 · 再按空格恢复互动':'已恢复 · 可以主动做手势'
   return
  }
  if(this.following)return
  if(event==='rally'){
   if(this.stop||this.passing||this.trackingPaused)return
   invalidate(this)
   this.pending=null;this.auto=false;this.lastPass=null;this.armed=false
   this.roaming=this.following=true;this.signalSource=null
   this.travel=this.approachTime=this.oncoming=this.far=0
   this.chasing=this.dist>FOLLOW_GAP+.012
   this.tip='收到集合手势 · 开始跟随'
   return
  }
  if(this.signaling||!(event in playerClips)||this.stop||this.passing)return
  if(!this.near){this.tip='请先走到角色正面 3.6 米内';return}
  if(this.inflight||this.act||this.guest||this.pending||this.t<this.cool){this.tip='等当前动作结束后再试';return}
  this.auto=false;this.guest=begin(playerClips[event],event,this.t,2.65)
  this.pending={event,at:this.t+.68};this.tip='玩家 · '+captions[event]
 }
 reply(event,pose){requestAction(this,event,pose)}
 commit(tracked=true){commitLive(this,tracked)}
 advance(dt,input={}){
  if(!(dt>0&&Number.isFinite(dt)))return
  for(let left=Math.min(dt,.25);left>1e-7;left-=1/60)this.step(Math.min(left,1/60),input,left)
 }
 step(dt,input,left){
  this.t+=dt
  const tr=input.track
  let x,z
  this.trackingPaused=!!tr&&!tr.ready
  if(tr){
   // Tracked coordinates are observations, never projected onto the desktop collider.
   x=lerp(this.x,tr.x,dt/left);z=lerp(this.z,tr.z,dt/left)
   this.vx=tr.ready?damp(this.vx,(x-this.x)/dt,12,dt):0
   this.vz=tr.ready?damp(this.vz,(z-this.z)/dt,12,dt):0
  }else{
   let dx=input.x||0,dz=input.z||0
   if(dx||dz)this.auto=false
   if(this.auto){dz=this.z>(this.auto==='pass'?-2:2.32)?-1:0;if(!dz)this.auto=false}
   if(this.guest||this.stop)dx=dz=0
   const speed=1.44/Math.max(1,Math.hypot(dx,dz))
   this.vx=damp(this.vx,speed*dx,12,dt);this.vz=damp(this.vz,speed*dz,12,dt)
   x=this.x+dt*this.vx;z=this.z+dt*this.vz
   if(!this.roaming){x=clamp(x,-3.8,3.8);z=clamp(z,-2.5,6.2)}
  }
  const oldX=this.x,oldZ=this.z
  this.x=x;this.z=z
  if(this.signaling){
   if(sampleSignal(this))this.action('rally')
   else if(this.t-this.guest.t>=this.guest.duration)this.cancelFollow('未识别到完整画圈，请重试')
  }
  if(!this.stop&&!this.trackingPaused&&!this.guest)passage(this,dt,!!tr)
  else this.oncoming=0
  if(this.following){
   if(!this.stop&&!this.passing&&!this.trackingPaused)pursue(this,dt)
   else this.followSpeed=this.npcWalk=0
  }
  if(!tr&&!this.stop){
   const dx=x-this.npcX,dz=z-this.npcZ,r=Math.hypot(dx,dz),radius=this.passing ? .80 : 1.23
   if(r<radius){
    x=this.npcX+(r?dx/r:0)*radius;z=this.npcZ+(r?dz/r:1)*radius
   }
  }
  const vx=(x-oldX)/dt,vz=(z-oldZ)/dt,v=Math.hypot(vx,vz),rx=x-this.npcX,rz=z-this.npcZ
  this.dist=Math.hypot(rx,rz);this.x=x;this.z=z
  this.walk=damp(this.walk,clamp(v/1.4),13,dt);this.phase=(this.phase+dt*v/1.076)%1
  const bearing=Math.atan2(rx,rz)
  if(this.guest||v<.1)this.yaw=turn(this.yaw,bearing+Math.PI,8,dt)
  else this.yaw=turn(this.yaw,Math.atan2(vx,vz),17,dt)
  this.notice=!this.stop&&this.facing&&(this.following||this.dist<(this.notice?5.1:4.65))
  this.look=turn(this.look,this.notice?clamp(signedAngle(bearing-this.heading-this.npcYaw),-.87,.87):0,6,dt)
  this.attention=damp(this.attention,+this.notice,6,dt)
  const closing=-(vx*rx+vz*rz)/Math.max(.001,this.dist),miss=Math.abs(vx*rz-vz*rx)/Math.max(.001,v)
  const eligible=!this.following&&!this.signaling&&!tr&&!this.passing&&this.facing&&this.dist<3.4&&closing>.48&&closing>.78*v&&miss<1.18&&Math.cos(this.yaw-bearing-Math.PI)>.74
  this.approachTime=eligible?this.approachTime+dt:0
  this.far=this.dist>4.4&&!this.stop&&!this.following&&!this.signaling?this.far+dt:0
  if(this.far>.46&&!this.act&&!this.pending&&!this.passing){this.armed=true;this.tip='向前走近，看看对方的反应'}
  if(this.guest&&this.t-this.guest.t>this.guest.duration)this.guest=null
  if(this.act){
   if((this.dist>4.3||!this.facing||(this.passing&&this.forwardGap<1.50))&&this.act.cancelled==null)invalidate(this)
   if(this.t-this.act.t>=this.act.duration||this.t-this.act.cancelled>.32){
    this.act=null;this.cool=this.t+.3
    if(!this.stop&&!this.following&&!this.signaling)this.tip='可继续做手势，或退到 4.4 米外再走近'
   }
  }
  if(this.passing){
   this.passing.minGap=Math.min(this.passing.minGap,this.dist)
   if(!this.stop)this.tip=this.trackingPaused?'恢复追踪后继续让行':this.sideStep?.to===0?'通道已清空，正在回位':'已侧身让行 · 可继续向前走'
  }
  if(this.pending&&this.t>=this.pending.at){this.reply(this.pending.event);this.pending=null}
  if(this.armed&&this.approachTime>=.23&&!this.pending&&!this.guest&&!this.stop)this.reply('approach')
 }
}
