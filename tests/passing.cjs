'use strict'
// node tests/passing.cjs path/to/sanitized-page.html
// Exercise the shipped movement and tracking code without a server or GPU.
const fs=require('node:fs'), assert=require('node:assert/strict')
const page=fs.readFileSync(process.argv[2],'utf8')
const start=page.indexOf('const SOMA_TOKEN=""'), end=page.indexOf('const $=id=>',start)
assert(start>=0 && end>start,'Expected a page with its session key removed')
const {Encounter,Tracker,atRest,replayPose,updateTracked,LIVE}=new Function(
 'fetch','CanvasRenderingContext2D',"'use strict';\n"+page.slice(start,end)+
 '\nreturn {Encounter,Tracker,atRest,replayPose,updateTracked,LIVE}'
)(()=>assert.fail('Unexpected network request'),function(){})
assert.equal(LIVE,false)

const forward={z:-1}, back={z:1}, rows=[]
let routes=0
function route(name,hz,offset=0){
 routes++
 const g=new Encounter(), dt=1/hz
 g.x=offset
 g.dist=Math.hypot(g.x,g.z)
 let prevX=0, prevYaw=0, active=false
 const result={name,hz,offset,starts:0,minGap:Infinity,peakShift:0,peakYaw:0}
 function check(label,condition){
  assert(condition,`${name} at ${hz} Hz, offset ${offset}, t=${g.t.toFixed(3)}: ${label} (x=${g.x}, z=${g.z}, npcX=${g.npcX}, yaw=${g.npcYaw})`)
 }
 function sample(){
  const {x,z,npcX,npcYaw,dist}=g
  check('non-finite state',[x,z,npcX,npcYaw,dist].every(Number.isFinite))
  check('discontinuous lateral motion',Math.abs(npcX-prevX)<3.5*dt)
  check('discontinuous turn',Math.abs(npcYaw-prevYaw)<4*dt)
  prevX=npcX;prevYaw=npcYaw
  if(!active&&g.passing)result.starts++
  active=!!g.passing
  // Measure the two actor centers, not the distance to the NPC's initial position.
  const gap=Math.hypot(x-npcX,z)
  result.minGap=Math.min(result.minGap,gap)
  if(Math.abs(npcX)>Math.abs(result.peakShift))result.peakShift=npcX
  result.peakYaw=Math.max(result.peakYaw,Math.abs(npcYaw))
  check('center gap below 0.70 m',gap>=.70)
  check('unexpected inference',!g.inflight&&!g.pipe&&!g.act)
  if(Math.abs(npcX)>.95)check('turned away from the lane',npcX*npcYaw<0)
 }
 function advance(seconds,input={},until=()=>false){
  for(let i=0;i<Math.ceil(hz*seconds);i++){
   g.advance(dt,input)
   g.commit()
   sample()
   if(until())return true
  }
  return false
 }
 function settled(){
  check('did not return to neutral',!g.passing&&!g.sideStep&&Math.abs(g.npcX)<1e-5&&Math.abs(g.npcYaw)<1e-5)
 }
 function finish(expected){
  settled()
  check('unexpected number of crossings',result.starts===Number(expected))
  if(expected){
   check('insufficient lateral space',Math.abs(Math.abs(result.peakShift)-1.10)<.02)
   check('did not turn sideways',result.peakYaw>.65)
   if(offset)check('stepped into player path',offset*result.peakShift<0)
  }else check('spurious movement',result.peakShift===0&&result.peakYaw===0)
  rows.push(result)
 }
 return {g,dt,sample,check,advance,settled,finish}
}

for(const hz of [24,60,72,120]){
 for(const offset of [0,-.4,.4,-1.55,1.55]){
  const {g,advance,check,finish}=route('walk',hz,offset)
  advance(7,forward)
  advance(2)
  check('player blocked or deflected',g.z<-1.8&&Math.abs(g.x-offset)<.10)
  finish(Math.abs(offset)<1)
 }
 for(const pass of [false,true]){
  const {g,advance,check,finish}=route(pass?'auto-pass':'auto-greet',hz)
  g.auto=pass?'pass':true
  advance(10)
  check('auto movement did not stop at its destination',!g.auto&&(pass?g.z<-1.8:Math.abs(g.z-2.20)<.12))
  finish(pass)
 }
}

{
 const {g,advance,check,finish}=route('wait-in-lane',60)
 check('could not reach the open lane',advance(6,forward,()=>g.z<.22))
 advance(4)
 check('returned while player still occupying the lane',!!g.passing&&Math.abs(g.npcX)>1.07)
 advance(5,forward)
 finish(true)
}
{
 const {g,advance,check,finish}=route('withdraw',60)
 check('no sidestep',advance(6,forward,()=>Math.abs(g.npcX)>1.05))
 check('target already passed',g.z>0)
 advance(6,back)
 check('player did not retreat',g.z>4.4)
 finish(true)
}
{
 const {g,advance,check,finish}=route('pause',60)
 check('no sidestep',advance(6,forward,()=>Math.abs(g.npcX)>.25))
 const x=g.npcX,yaw=g.npcYaw
 g.action('halt')
 advance(1.5,forward)
 check('moved during stop',g.stop&&g.npcX===x&&g.npcYaw===yaw)
 g.action('halt')
 advance(6,forward)
 finish(true)
}
{
 const {g,advance,check,settled}=route('reset',60)
 check('no sidestep',advance(6,forward,()=>Math.abs(g.npcX)>.25))
 g.reset()
 settled()
 check('stale path after reset',!g.auto&&!g.stop&&g.x===0&&g.z>4.4)
}

for(const kind of ['pass','approach','bow','wave','welcome','hand','halt','idle','lost','recover']){
 const hz=72, {g,dt,sample,check,finish}=route('xr-'+kind,hz)
 atRest(g)
 const tr=new Tracker()
 let missing=null
 const interrupted=kind==='lost'||kind==='recover'
 for(let frame=1;frame<=10*hz;frame++){
  const t=frame*dt
  if(interrupted&&!missing&&Math.abs(g.npcX)>.25)missing={x:g.npcX,yaw:g.npcYaw,t}
  const elapsed=missing?t-missing.t:0
  // The participant stands still with both hands down throughout re-acquisition.
  const p=replayPose(interrupted?'pass':kind,t-Math.min(elapsed,1.5))
  p.t=t
  const dropped=missing&&(kind==='lost'||elapsed<.75)
  if(dropped)p.left=null
  updateTracked(g,tr,p,dt)
  sample()
  if(dropped)check('accepted partial tracking',!tr.prev)
  if(missing&&(dropped||elapsed<1.14))
   check('moved before tracking was stable',g.npcX===missing.x&&g.npcYaw===missing.yaw)
 }
 check('tracking did not calibrate',!!tr.base)
 if(interrupted)check('tracking loss case did not reach mid-step',!!missing)
 if(kind!=='lost'){
  const pass=kind==='pass'||kind==='recover'
  if(pass)check('tracked player never passed',g.z<-.9)
  finish(pass)
 }
}
const yields=rows.filter(r=>r.starts)
console.log(JSON.stringify({routes,network:false,desktopHz:[24,60,72,120],trackedHz:72,
 completedYields:yields.length,minCenterGapM:Math.min(...yields.map(r=>r.minGap)),
 peakShiftM:Math.max(...yields.map(r=>Math.abs(r.peakShift))),
 peakYawDeg:Math.max(...yields.map(r=>r.peakYaw))*180/Math.PI}))
