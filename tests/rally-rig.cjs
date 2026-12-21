'use strict'
// node tests/rally-rig.cjs page.html — CPU only, using the installed skin.
const fs=require('node:fs'),assert=require('node:assert/strict')
const page=fs.readFileSync(process.argv[2],'utf8')
const source=page.slice(page.indexOf('const SOMA_TOKEN='),page.indexOf('const $=id=>'))
const {Avatar,Tracker}=new Function('CanvasRenderingContext2D',source+';return {Avatar,Tracker}')(function(){})
const joint=(actor,i)=>actor.joints.subarray(3*i,3*i+3)
const dist=(p,q)=>Math.hypot(...p.map((x,i)=>x-q[i]))
const player=new Avatar(),npc=new Avatar(),reference=new Avatar()
const gesture={event:'rally',t:1.45,duration:2.15}
let wristError=0,peakSpeed=0
for(const walk of [0,1]){
 const tracker=new Tracker(),events=[]
 let prior
 // Use FK from the rendered avatar as the *only* source of tracked positions.
 // A half turn puts its +Z heading into WebXR's -Z convention.
 const point=i=>{const [x,y,z]=joint(player,i);return [-x,y,-z]}
 for(let i=0;i<=270;i++){
  const t=i/60,s=t-gesture.t,phase=(1.55*t)%1
  player.update(t,s>=0&&s<=gesture.duration?gesture:null,phase,walk,0,0)
  const head=point(6),left=point(14),right=point(42)
  const event=tracker.feed({t,head,left,right,forward:[0,0,-1]})
  if(event)events.push(event)
  if(prior)peakSpeed=Math.max(peakSpeed,dist(right,prior)*60)
  prior=right
  if(s>=.42&&s<=1.73){
   const a=2*Math.PI*(s-.42)/1.31
   const target=[head[0]+.18+.16*Math.cos(a),head[1]+.16+.16*Math.sin(a),head[2]-.2]
   wristError=Math.max(wristError,dist(right,target))
   assert(left[1]<head[1]-.55,'opposite hand must remain relaxed')
  }
 }
 assert.deepEqual(events,['rally'])
}
assert(wristError<.06,'wrist deviates from the headset gesture')
assert(peakSpeed<6,'wrist discontinuity')

let minHeight=Infinity,maxHeight=-Infinity,slip=0,rotationError=0
const heading=1.17,c=Math.cos(heading),s=Math.sin(heading)
const g={look:.33,attention:1,npcYaw:0,heading,laneX:0}
for(const walk of [0,.5,1]){
 const planted={}
 for(let i=0;i<=120;i++){
  const phase=i/120,x=-2+s*phase*1.076,z=1+c*phase*1.076
  const state={...g,t:phase,npcWalk:walk,npcPhase:phase,npcX:x,npcZ:z}
  npc.updateNPC(state)
  reference.updateNPC({...state,npcX:0,npcZ:0,heading:0})
  for(const field of ['joints','vertices']){
   const a=npc[field],b=reference[field]
   for(let j=0;j<a.length;j+=3){
    rotationError=Math.max(rotationError,Math.abs(a[j]-c*b[j]-s*b[j+2]),
      Math.abs(a[j+1]-b[j+1]),Math.abs(a[j+2]-c*b[j+2]+s*b[j]))
   }
  }
  let floor=Infinity
  for(let j=1;j<npc.vertices.length;j+=3)floor=Math.min(floor,npc.vertices[j])
  minHeight=Math.min(minHeight,floor);maxHeight=Math.max(maxHeight,floor)
  if(!walk){
   reference.updateNPC({...state,npcPhase:0})
   assert(dist(reference.joints,npc.joints)<1e-7,'residual gait at rest')
  }
  if(walk!==1)continue
  for(const k of phase<.5?[69,71]:[74,76]){
   const [a,b,d]=joint(npc,k),world=[a+x,b,d+z]
   planted[k]??=world
   slip=Math.max(slip,dist(world,planted[k]))
  }
  if(i===0||i===60){
   const delta=joint(reference,42)[2]-joint(reference,14)[2]
   assert((i===0?delta:-delta)>.3,'missing arm counter-swing')
  }
 }
}
assert(rotationError<1e-6,'mesh or joints misaligned in world space')
assert(minHeight>=0&&maxHeight<.001,'floor contact')
assert(slip<1e-6,'support foot drift at full stride')
console.log(JSON.stringify({wristError,peakSpeed,minHeight,maxHeight,slip,rotationError}))
