'use strict'
// node tests/footwork.cjs page.html [action22.bin]
// Exercise the installed page's skin data and JS on the CPU.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const page=fs.readFileSync(process.argv[2],'utf8')
const data=JSON.parse(page.split('const DATA=')[1].split('\n')[0])
const source=page.slice(page.indexOf('const SOMA_TOKEN='),page.indexOf('const $=id=>'))
const {Avatar,smooth}=new Function('CanvasRenderingContext2D',source+';return {Avatar,smooth}')(function(){})
const npc=new Avatar(),other=new Avatar()
let act=null
if(process.argv[3]){
 const b=fs.readFileSync(process.argv[3])
 assert.equal(b.length,299*73*4)
 act={id:22,t:0,duration:299/50,frames:new Float32Array(b.buffer,b.byteOffset,b.length/4),count:299}
}
const dist=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i]))
const joint=(a,k)=>a.joints.subarray(k*3,k*3+3)
const samples=300
let minHeight=Infinity,maxHeight=-Infinity,minKnee=Infinity,slip=0,reversal=0,upper=0
for(const side of [-1,1]){
 const planted=[null,null],swings=[0,0]
 const end=side*1.10
 for(let i=0;i<=samples;i++){
  const u=i/samples,x=end*smooth(u)
  const g={t:1.25*u,act,look:.2,attention:1,npcX:x,npcYaw:-.96*x/1.10,sideStep:{from:0,to:end,u}}
  npc.updateNPC(g)
  assert(npc.joints.every(Number.isFinite))
  other.updateNPC({...g,sideStep:{from:end,to:0,u:1-u}})
  reversal=Math.max(reversal,dist(npc.joints,other.joints))
  if(i===0||i===samples){
   other.updateNPC({...g,sideStep:null})
   assert(dist(npc.joints,other.joints)<1e-7,'pose discontinuity at rest')
  }
  if(act){
   other.updateNPC({...g,act:null})
   for(const j of [14,42])upper=Math.max(upper,dist(joint(npc,j),joint(other,j)))
  }
  minKnee=Math.min(minKnee,dist(joint(npc,68),joint(npc,73)))
  let floor=Infinity
  for(let k=1;k<npc.vertices.length;k+=3)floor=Math.min(floor,npc.vertices[k])
  minHeight=Math.min(minHeight,floor);maxHeight=Math.max(maxHeight,floor)
  for(let k=0;k<2;k++){
   const ankle=k===0?69:74
   const points=[...joint(npc,ankle),...joint(npc,ankle+2)]
   points[0]+=x;points[3]+=x
   if(points[1]-data.bind[ankle][1]>.002651){
    if(planted[k])swings[k]++
    planted[k]=null
   }else if(!planted[k])planted[k]=points
   else slip=Math.max(slip,dist(planted[k],points))
  }
  assert(planted.some(Boolean),'neither foot supports the body')
 }
 assert.deepEqual(swings,[2,2])
}
assert(minHeight>=0&&maxHeight<.001,'floor contact')
assert(minKnee>.18,'knee separation')
assert(slip<1e-6,'foot drift')
assert(reversal<1e-6,'reversed path does not match')
if(act)assert(upper>.03,'missing upper-body animation')
console.log(JSON.stringify({samplesPerSide:samples+1,minHeight,maxHeight,minKnee,slip,reversal,upper}))
