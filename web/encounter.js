/* World-space encounter. X right, Y up, Z from NPC toward the player. Units are metres. */
const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),smooth=x=>(x=clamp(x),x*x*(3-2*x)),lerp=(a,b,f)=>a+(b-a)*f
function damp(a,b,k,dt){return lerp(a,b,1-Math.exp(-dt*k))}
function turn(a,b,k,dt){return a+Math.atan2(Math.sin(b-a),Math.cos(b-a))*(1-Math.exp(-k*dt))}
const playerClips={wave:'p12',bow:'p1',welcome:'p6',hand:'p20'}
const captions={approach:'迎面走近',wave:'挥手',bow:'鞠躬',welcome:'张开双臂',hand:'伸手邀握'}
function begin(id,event,t,duration=3.55){return {id,event,t,duration}}
class Encounter{
 constructor(){this.reset()}
 reset(){
  invalidate(this)
  Object.assign(this,{t:0,x:0,z:5.55,vx:0,vz:0,yaw:Math.PI,look:0,attention:0,phase:0,walk:0,dist:5.55,
   approachTime:0,armed:true,far:0,stop:false,notice:false,auto:false,act:null,guest:null,pending:null,history:[],cool:0,tip:'向前走近，看看对方的反应'})
 }
 get facing(){return this.dist>0&&this.z/this.dist>.53}
 get near(){return this.facing&&this.dist<=3.6}
 get state(){return this.stop?'暂停互动':this.inflight?'千问推理中':this.failure?'未执行':this.act?'正在回应':this.pending?'观察手势':this.notice?this.armed?'注意到你':'已打招呼':'等待相遇'}
 action(event){
  if(event==='halt'){
   invalidate(this)
   this.stop=!this.stop;this.auto=false;this.pending=null;this.guest=null
   if(this.act)this.act.cancelled=this.t
   this.armed=false;this.approachTime=0
   this.tip=this.stop?'已示停 · 再按空格恢复互动':'已恢复 · 可以主动做手势'
   return
  }
  if(!(event in playerClips)||this.stop)return
  if(!this.near){this.tip='请先走到角色正面 3.6 米内';return}
  if(this.inflight||this.act||this.guest||this.pending||this.t<this.cool){this.tip='等当前动作结束后再试';return}
  this.auto=false;this.guest=begin(playerClips[event],event,this.t,2.65)
  this.pending={event,at:this.t+.68};this.tip='玩家 · '+captions[event]
 }
 reply(event,pose){requestAction(this,event,pose)}
 commit(tracked=true){commitLive(this,tracked)}
 advance(dt,input={}){
  if(!(dt>0&&Number.isFinite(dt)))return
  for(let left=Math.min(dt,.25);left>1e-7;left-=1/60)this.step(Math.min(left,1/60),input)
 }
 step(dt,input){
  this.t+=dt
  let dx=input.x||0,dz=input.z||0
  if(dx||dz)this.auto=false
  if(this.auto){dz=this.z>2.32?-1:0;if(!dz)this.auto=false}
  if(this.guest||this.stop)dx=dz=0
  const speed=1.44/Math.max(1,Math.hypot(dx,dz))
  this.vx=damp(this.vx,speed*dx,12,dt);this.vz=damp(this.vz,speed*dz,12,dt)
  let x=clamp(this.x+dt*this.vx,-3.8,3.8),z=clamp(this.z+dt*this.vz,-2.5,6.2),r=Math.hypot(x,z)
  if(r<1.23){x*=1.23/(r||1);z*=1.23/(r||1)}
  let vx=(x-this.x)/dt,vz=(z-this.z)/dt,v=Math.hypot(vx,vz)
  this.dist=Math.hypot(x,z);this.x=x;this.z=z
  this.walk=damp(this.walk,clamp(v/1.4),13,dt);this.phase=(this.phase+dt*v/1.076)%1
  const bearing=Math.atan2(x,z)
  if(this.guest||v<.1)this.yaw=turn(this.yaw,bearing+Math.PI,8,dt)
  else this.yaw=turn(this.yaw,Math.atan2(vx,vz),17,dt)
  this.notice=!this.stop&&this.facing&&this.dist<(this.notice?5.1:4.65)
  this.look=turn(this.look,this.notice?clamp(bearing,-.87,.87):0,6,dt)
  this.attention=damp(this.attention,+this.notice,6,dt)
  const closing=-(vx*x+vz*z)/this.dist,miss=Math.abs(vx*z-vz*x)/Math.max(.001,v)
  const eligible=this.facing&&this.dist<3.4&&closing>.48&&closing>.78*v&&miss<1.18&&Math.cos(this.yaw-bearing-Math.PI)>.74
  this.approachTime=eligible?this.approachTime+dt:0
  this.far=this.dist>4.4&&!this.stop?this.far+dt:0
  if(this.far>.46&&!this.act&&!this.pending){this.armed=true;this.tip='向前走近，看看对方的反应'}
  if(this.guest&&this.t-this.guest.t>this.guest.duration)this.guest=null
  if(this.act){
   if((this.dist>4.3||!this.facing)&&this.act.cancelled==null)this.act.cancelled=this.t
   if(this.t-this.act.t>=this.act.duration||this.t-this.act.cancelled>.32){
    this.act=null;this.cool=this.t+.3
    if(!this.stop)this.tip='可继续做手势，或退到 4.4 米外再走近'
   }
  }
  if(this.pending&&this.t>=this.pending.at){this.reply(this.pending.event);this.pending=null}
  if(this.armed&&this.approachTime>=.23&&!this.pending&&!this.guest&&!this.stop)this.reply('approach')
 }
}
