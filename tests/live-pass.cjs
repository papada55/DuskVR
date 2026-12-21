'use strict'
// Exercise a desktop walk-through and simulated headset on the real local service.
// node tests/live-pass.cjs sanitized-page.html (provided by tests/check.py --xr)
const fs=require('node:fs'),assert=require('node:assert/strict')
const {setTimeout:wait}=require('node:timers/promises')
const page=fs.readFileSync(process.argv[2],'utf8')
const body=page.slice(page.indexOf('const SOMA_TOKEN=""'),page.indexOf('const $=id=>'))
const base='http://127.0.0.1:8877'
let requests
function local(route,opt){
 assert.equal(route,'/infer')
 assert.equal(JSON.parse(opt.body).event,'approach')
 requests++
 return fetch(base+route,{...opt,headers:{...opt.headers,Origin:base}})
}
assert(process.env.SOMA_TOKEN)
const {Encounter,Tracker,Avatar,replayPose,updateTracked,atRest}=new Function('fetch','CanvasRenderingContext2D','key',
 body.replace('const SOMA_TOKEN=""','const SOMA_TOKEN=key')+';return {Encounter,Tracker,Avatar,replayPose,updateTracked,atRest}')(local,function(){},process.env.SOMA_TOKEN)
async function run(xr){
 const g=new Encounter(),npc=new Avatar(),tr=new Tracker()
 if(xr)atRest(g)
 else g.auto='pass'
 requests=0
 const start=performance.now()
 let elapsed=0,peak=0,min=Infinity,passed=false,visible=false
 const trace=[],delivery={}
 while(elapsed<7.6){
  const t=(performance.now()-start)/1000,dt=t-elapsed
  elapsed=t
  if(xr)updateTracked(g,tr,replayPose('pass',t),dt)
  else {g.advance(dt);g.commit()}
  npc.updateNPC(g)
  assert(npc.vertices.every(Number.isFinite))
  if(g.pipe)delivery.sent??=g.t
  if(g.act){
   delivery.began??=g.t
   if(g.act.count>8)visible=true
   delivery.frames=g.act.count
   if(g.act.cancelled!=null)delivery.cancelled??=g.act.cancelled
  }
  if(g.history[0]?.stats)delivery.receipt??=g.t
  if(g.passing&&g.z<0)passed=true
  peak=Math.max(peak,Math.abs(g.npcX))
  min=Math.min(min,Math.hypot(g.x-g.npcX,g.z))
  assert(!g.failure,g.failure)
  if(!xr&&process.argv[3]){
   const {t,x,z,dist,yaw,look,attention,phase,walk,npcX,npcYaw,sideStep,passing,act}=g
   trace.push(JSON.stringify({t,x,z,dist,yaw,look,attention,phase,walk,npcX,npcYaw,sideStep,passing,
    act:act&&{id:act.id,t:act.t,duration:act.duration,cancelled:act.cancelled,count:act.count}}))
   if(act&&act.count===299&&!fs.existsSync(process.argv[3]+'.bin'))
    fs.writeFileSync(process.argv[3]+'.bin',Buffer.from(act.frames.buffer),{flag:'wx'})
  }
  if(g.lastPass&&g.z< -1.9)break
  await wait(Math.max(1,1000/(xr?72:60)-(performance.now()-start-t*1000)))
 }
 assert(passed&&g.lastPass&&!g.passing&&!g.act&&!g.inflight&&!g.pipe&&g.npcX===0&&g.npcYaw===0)
 assert(peak>=1.099&&min>.70)
 // The short headset approach may cross the spatial threshold before the
 // tracker emits its social event. A path must not require any model response.
 if(xr)assert(requests<=1)
 else assert.equal(requests,1)
 if(!xr){
  assert(visible&&g.history.length===1&&g.history[0].stats?.returned,JSON.stringify({visible,delivery,history:g.history}))
  if(process.argv[3])fs.writeFileSync(process.argv[3],trace.join('\n')+'\n',{flag:'wx'})
 }
 console.log(JSON.stringify({via:xr?'simulated headset':'desktop',requests,decision:g.history[0]?.id??null,
  peak,min,delivery,begin:g.lastPass.start,settled:g.lastPass.end,samples:trace.length}))
}
run(false).then(()=>run(true)).catch(err=>{console.error(err);process.exitCode=1})
