'use strict'
// Real-time replay. The fixture labels never enter WebXR or the model request.
// Usage: SOMA_TOKEN=... node sim.cjs http://127.0.0.1:PORT RUN_DIR
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {setTimeout:sleep}=require('node:timers/promises')
const base=new URL(process.argv[2]),dir=path.resolve(process.argv[3])
assert.equal(base.hostname,'127.0.0.1');assert.equal(base.protocol,'http:')
assert(process.env.SOMA_TOKEN,'Missing SOMA_TOKEN')
const read=name=>fs.readFileSync(path.join(__dirname,name),'utf8')
const code=fs.readFileSync(process.argv[4],'utf8').split('<script>')[1]
const source=code.slice(code.indexOf('const SOMA_TOKEN='),code.indexOf('const $=id=>'))
  .replace('const SOMA_TOKEN=""','const SOMA_TOKEN=sessionKey')
let current
function request(route,init={}){
 const url=new URL(route,base)
 assert.equal(url.origin,base.origin)
 const headers=new Headers(init.headers);headers.set('Origin',base.origin)
 const req={sentMs:current.now()}
 current.row.http.push(req)
 return fetch(url,{...init,headers}).then(r=>{req.status=r.status;return r})
}
const {DATA,readHands,direction,xyz,Tracker,Encounter,Avatar,updateTracked,replayPose,atRest}=
 new Function('sessionKey','fetch','CanvasRenderingContext2D',"'use strict';\n"+source+
 '\nreturn {DATA,readHands,direction,xyz,Tracker,Encounter,Avatar,updateTracked,replayPose,atRest}')(process.env.SOMA_TOKEN,request,function(){})
const scenarios=[
 ['approach','grip'],['wave','wrist'],['bow','grip'],['welcome','wrist'],['hand','grip'],
 ['wave','grip',1.25],['halt','wrist'],['neutral','grip'],['rally','grip'],['rally','wrist']
]
const hz=72,period=1000/hz,keys=[6,14,42]
const xyzObj=([x,y,z])=>({x,y,z})
const separation=(a,b,i=0)=>Math.hypot(a[i]-b[i],a[i+1]-b[i+1],a[i+2]-b[i+2])
function syntheticXR(mode){
 // Keep source identities constant between frames, as they would be in one session.
 const ref={},inputSources=['left','right'].map(side=>{
  const handle={side}
  return {handedness:side,...(mode==='grip'?{gripSpace:handle}:{hand:new Map([['wrist',handle]])})}
 })
 return function readFrame(raw){
  const pitch=Math.asin(raw.forward[1])/2,yaw=Math.atan2(-raw.forward[0],-raw.forward[2])/2
  const sx=Math.sin(pitch),cx=Math.cos(pitch),sy=Math.sin(yaw),cy=Math.cos(yaw)
  const get=(handle,space)=>{
   assert.equal(space,ref)
   return {emulatedPosition:false,transform:{position:xyzObj(raw[handle.side])}}
  }
  const frame={
   session:{inputSources},
   getViewerPose:()=>({emulatedPosition:false,transform:{position:xyzObj(raw.head),
    orientation:{x:sx*cy,y:sy*cx,z:-sy*sx,w:cy*cx}}}),
   [mode==='grip'?'getPose':'getJointPose']:get
  }
  const pose=frame.getViewerPose(ref)
  const p=readHands(frame,ref)
  p.forward=direction(pose.transform.orientation);p.head=xyz(pose.transform.position);p.t=raw.t
  return p
 }
}
const report={
 simulatedXR:true,realHeadset:false,rendering:'SOMA77 CPU FK + skinning, no display',targetHz:hz,
 timestamps:'ms from start of each independent trial, monotonic wall clock',
 onset:'prescribed start of input movement at t=1.45 s. input10mmMs is the measured first 1 cm input change',
 visible:'first sampled head or wrist displacement >= 10 mm relative to simultaneous idle pose, excludes display latency',
 cases:[]
}
const summary=path.join(dir,'sim.json'),frames=path.join(dir,'sim_frames.jsonl')
fs.mkdirSync(dir,{recursive:true})
for(const file of [summary,frames])fs.writeFileSync(file,'',{flag:'wx'})
const save=()=>fs.writeFileSync(summary,JSON.stringify(report,null,2)+'\n')
async function trial(caseId,[event,mode,amplitude=1]){
 const rally=event==='rally',responds=!rally&&!['halt','neutral'].includes(event)
 const row={caseId,event,mode,amplitude,onsetMs:event==='neutral'?null:1450,events:[],http:[],
  crossingsMs:{},id:null,requestId:null,modelMs:null,roundtripMs:null,visibleMs:null,committedMs:null,
  detectedMs:null,onsetToVisibleMs:null,frames:0,longestGapMs:0,skippedTicks:0}
 report.cases.push(row)
 const g=new Encounter(DATA.events),tr=new Tracker(),avatar=new Avatar(),idle=new Avatar(),readFrame=syntheticXR(mode)
 atRest(g)
 const ref=replayPose(event,0),trace=[],start=performance.now(),now=()=>performance.now()-start
 current={row,now}
 let next=0,last=0
 try{
  for(;;){
   const delay=next-now()
   if(delay>0)await sleep(Math.ceil(delay))
   const stamp=now(),t=stamp/1000,dt=t-last
   row.longestGapMs=Math.max(row.longestGapMs,dt*1000)
   last=t;next+=period
   while(next<=stamp){next+=period;row.skippedTicks++}
   // The fixture is used only for generating raw head and hand positions.
   const raw=replayPose(event,t)
   if(amplitude!==1)raw.right[0]=.23+amplitude*(raw.right[0]-.23)
   const p=readFrame(raw)
   assert(separation(p.forward,raw.forward)<1e-6)
   const moved=Math.max(...['head','left','right'].map(k=>separation(p[k],ref[k])))
   if(moved>=.01)row.input10mmMs??=stamp
   const observed=updateTracked(g,tr,p,dt)
   if(tr.base)row.calibratedMs??=now()
   if(!tr.prev&&g.act&&g.act.cancelled==null)g.act.cancelled=g.t
   if(observed){
    const at=now()
    row.events.push({event:observed,ms:at});row.detectedMs??=at
    row.atDetection??={head:p.head,left:p.left,right:p.right,forward:p.forward}
   }
   if(g.act&&row.committedMs===null){
    row.committedMs=now()
    const h=g.history.at(-1)
    for(const key of ['id','requestId','modelMs','roundtripMs'])row[key]=h[key]
    row.commandEvent=h.event;row.label=DATA.labels[h.id]
   }
   avatar.updateNPC(g)
   const ready=now()
   if(rally){
    assert(avatar.vertices.every(Number.isFinite))
    if(!row.detectedMs)assert(!g.following&&g.npcZ===0)
    else{
     assert(g.following&&!g.stop&&!g.passing)
     if(g.travel>=.01)row.recognitionToTravel10mmMs??=ready-row.detectedMs
    }
   }
   let delta=0
   if(g.act){
    idle.updateNPC({...g,act:null})
    const motion=keys.map(k=>separation(avatar.joints,idle.joints,3*k))
    delta=Math.max(...motion)
    assert(Number.isFinite(delta))
    for(const mm of [5,10,20])if(delta*1000>=mm)row.crossingsMs[mm]??=ready
    if(delta>=.01&&row.visibleMs===null){
     row.visibleMs=ready;row.visibleJoint=DATA.names[keys[motion.indexOf(delta)]]
     row.deltaMm=motion.map(d=>d*1000);row.onsetToVisibleMs=ready-row.onsetMs
     row.detectedToVisibleMs=ready-row.detectedMs
     row.commitToVisibleMs=ready-row.committedMs
    }
   }
   trace.push(JSON.stringify({caseId,t,gameT:g.t,head:p.head,left:p.left,right:p.right,forward:p.forward,
    event:observed,act:g.act?.id,npcX:g.npcX,npcZ:g.npcZ,following:g.following,look:g.look,attention:g.attention,delta,stop:g.stop,readyMs:ready}))
   row.frames++
   if(g.failure){row.failure=String(g.failure);break}
   if(!responds&&t>=(rally?12:4.25))break
   if(responds&&row.visibleMs!==null&&!g.act&&!g.inflight){
    row.finishedMs=ready
    break
   }
   if(responds&&t>12)break
  }
  if(rally){
   assert(g.npcX>1.9&&g.npcZ>3.9&&Math.abs(g.dist-1.55)<.06&&!g.chasing)
   assert(row.recognitionToTravel10mmMs>0&&g.travel>4)
   Object.assign(row,{gapM:g.dist,npcTravelM:g.travel})
  }
  const expected=responds||rally?[event]:event==='halt'?['halt','resume']:[]
  assert(row.calibratedMs!=null,'calibration missing')
  assert.deepEqual(row.events.map(e=>e.event),expected)
  assert.equal(row.http.length,Number(responds),'request count')
  assert.equal(g.history.length,Number(responds),'response count')
  if(responds){
   assert.equal(row.http[0].status,200)
   assert(g.history[0].stats?.complete&&g.history[0].stats.returned)
   row.stats=g.history[0].stats;assert(!row.failure)
   assert.equal(row.commandEvent,event)
   assert(row.finishedMs!=null&&row.visibleMs!==null&&row.requestId!=null&&Number.isFinite(row.modelMs)&&Number.isFinite(row.roundtripMs))
  }
  row.ok=true
 }catch(e){row.ok=false;row.failure??=e.message}
 finally{
  row.measuredHz=(row.frames-1)/last
  fs.appendFileSync(frames,trace.join('\n')+'\n');save()
  console.log(JSON.stringify(row))
 }
}
;(async()=>{
 for(const [i,scenario] of scenarios.entries())await trial(i+1,scenario)
 const ids=report.cases.map(r=>r.requestId).filter(x=>x!=null)
 report.uniqueRequestCount=new Set(ids).size
 report.ok=report.cases.every(r=>r.ok)&&report.uniqueRequestCount===6
 save()
 if(!report.ok)process.exitCode=1
})().catch(e=>{report.error=e.message;save();console.error(e);process.exitCode=1})
