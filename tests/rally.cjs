'use strict'
// node tests/rally.cjs path/to/sanitized-page.html
// Three tracked positions and a gaze vector only. No headset, server, or GPU.
const fs=require('node:fs'),assert=require('node:assert/strict')
const page=fs.readFileSync(process.argv[2],'utf8')
const start=page.indexOf('const SOMA_TOKEN=""'),end=page.indexOf('const $=id=>',start)
assert(start>=0&&end>start,'Expected a page with its session key removed')
const {Encounter,Tracker,atRest,replayPose,updateTracked,LIVE}=new Function(
 'fetch','CanvasRenderingContext2D',"'use strict';\n"+page.slice(start,end)+
 '\nreturn {Encounter,Tracker,atRest,replayPose,updateTracked,LIVE}'
)(()=>assert.fail('Unexpected network request'),function(){})
assert.equal(LIVE,false)

const rates=[24,60,72,120],triggers=[]
let positives=0,negatives=0,controls=0
const ease=x=>x<0?0:x>1?1:x*x*(3-2*x)
function turnPose(p,yaw){
 const c=Math.cos(yaw),s=Math.sin(yaw)
 for(const v of [p.head,p.left,p.right,p.forward]){
  const [x,,z]=v
  v[0]=c*x-s*z;v[2]=s*x+c*z
 }
 return p
}
// An independent trajectory: elliptical, off-centre, measured with a little
// jitter. Vary direction, starting phase and how far the hand actually travels.
function loop(t,phase,direction,fraction=1){
 const p=replayPose('idle',t),raised=ease((t-1.35)/.52)*ease((3.8-t)/.5)
 const u=Math.max(0,Math.min(fraction,(t-1.87)/1.31)),a=phase+direction*2*Math.PI*u
 p.right[0]+=(.03+.175*Math.cos(a)+.003*Math.sin(51*t))*raised
 p.right[1]+=(.81+.155*Math.sin(a)+.003*Math.sin(39*t))*raised
 p.right[2]-=(.10+.02*Math.cos(a))*raised
 return turnPose(p,.45*Math.sin(t))
}
function detect(hz,pose){
 const tr=new Tracker(),seen=[]
 for(let i=0;i<=5*hz;i++){
  const event=tr.feed(pose(i/hz))
  if(event)seen.push(event)
  assert(tr.prev,tr.note+' at '+i/hz)
 }
 return seen
}
for(const hz of rates){
 for(const sign of [-1,1])for(let i=0;i<8;i++){
  const phase=i*Math.PI/4
  const label='rate='+hz+' direction='+sign+' phase='+i
  assert.deepEqual(detect(hz,t=>loop(t,phase,sign)),['rally'],label)
  assert.deepEqual(detect(hz,t=>loop(t,phase,sign,.75)),[],label+' incomplete arc')
  positives++;negatives++
 }
 for(const kind of ['wave','welcome','hand','bow','approach','halt','idle']){
  const expected=kind==='halt'?['halt','resume']:kind==='idle'?[]:[kind]
  assert.deepEqual(detect(hz,t=>replayPose(kind,t)),expected,kind)
  controls++
 }
}
for(const kind of ['held','small','low','left-up','wrong-plane','reversed']){
 const events=detect(72,t=>{
  const p=loop(t,0,1,kind==='held'?0:kind==='reversed'?Math.max(0,1-(t-1.87)/1.31):1)
  const k=ease((t-1.35)/.52)*ease((3.8-t)/.5)
  if(kind==='small')p.right[1]=.97+.81*k+(p.right[1]-.97-.81*k)*.40
  if(kind==='low')p.right[1]-=.2*k
  if(kind==='left-up')p.left[1]+=.46*k
  if(kind==='wrong-plane')p.right[2]+=.19*k*Math.sin(5*t)
  return p
 })
 assert(!events.includes('rally'),kind);negatives++
}

// A brief crossing, then spreading the hands without returning to rest.
assert.deepEqual(detect(72,t=>{
 const p=replayPose('idle',t),cross=ease((t-1.45)/.42),open=ease((t-1.82)/.5)
 p.left[0]+=.38*cross-.86*open;p.right[0]-=.38*cross-.86*open
 p.left[1]+=.38*cross;p.right[1]+=.38*cross
 return p
}),[])
negatives++

function route(hz){
 const g=new Encounter(),tr=new Tracker(),events=[],actions=[]
 atRest(g)
 const action=g.action.bind(g)
 g.action=name=>{actions.push(name);action(name)}
 g.reply=()=>assert.fail('Unexpected social reply')
 let frame=0
 function play(seconds,pose){
  for(let i=0;i<Math.round(hz*seconds);i++){
   const t=++frame/hz,p=pose(t,i/hz)
   if(p)p.t=t
   const e=updateTracked(g,tr,p,1/hz)
   if(e)events.push([e,t])
   assert(!g.inflight&&!g.act&&!g.pipe)
  }
 }
 return {g,tr,events,actions,play}
}
for(const hz of rates){
 const {g,tr,events,actions,play}=route(hz)
 play(12,t=>{
  assert(!tr.reacquiring,tr.note)
  if(t<3)assert(!g.following)
  if(t>3.3)assert(g.following,'did not keep following at '+t)
  if(t>8)assert(Math.cos(g.yaw)>.99,'headset heading was not applied')
  return replayPose('rally',t)
 })
 assert.deepEqual(events.map(e=>e[0]),['rally'])
 assert.deepEqual(actions,['rally'])
 assert(g.following&&g.npcX>1&&g.npcZ>3&&Math.abs(g.dist-1.55)<.1)
 triggers.push({hz,at:events[0][1],gap:g.dist})
}
{
 const {g,tr,events,actions,play}=route(72)
 play(4,t=>replayPose('rally',Math.min(3.6,t)))
 for(const kind of ['wave','welcome','rally'])play(4,(_,t)=>replayPose(kind,Math.min(t,3.6)))
 assert.deepEqual(actions,['rally'])
 play(3,(_,t)=>turnPose(replayPose('halt',t),Math.PI*ease(t/1.25)))
 assert(g.stop&&!g.following&&tr.stopped,'missed crossed hands after a 180 degree turn')
 play(1,(_,t)=>turnPose(replayPose('halt',3+t),Math.PI))
 assert(!g.stop&&!g.following&&!tr.stopped&&!tr.reacquiring,'resume must not restart following')
 assert.deepEqual(events.map(e=>e[0]),['rally','halt','resume'])
 play(3.6,(_,t)=>turnPose(replayPose('rally',t),Math.PI))
 assert(g.following,'could not issue a new gesture after turning away and pausing')
}
const faults=[
 ()=>null,p=>({...p,left:null}),p=>({...p,right:[NaN,0,0]}),
 p=>({...p,head:[1,1.60,0]}),p=>({...p,forward:[0,1,0]}),
 p=>({...p,t:p.t+.2}),p=>({...p,t:p.t-.02}),p=>({...p,right:Array(3)})
]
for(const fault of faults){
 const {g,tr,actions,play}=route(72)
 play(8,t=>replayPose('rally',t))
 assert(g.following)
 const before=[g.npcX,g.npcZ]
 updateTracked(g,tr,fault(replayPose('rally',tr.prev.t+1/72)),1/72)
 assert(!g.following&&!tr.prev&&tr.reacquiring,'did not stop on bad input')
 // Remain facing away from the initial bearing throughout recovery.
 const anchor=replayPose('rally',8).head
 const here=p=>{
  turnPose(p,Math.PI)
  for(const v of [p.head,p.left,p.right]){v[0]+=anchor[0];v[2]+=anchor[2]}
  return p
 }
 play(.3,t=>here(replayPose('idle',t)))
 assert(tr.reacquiring,'rearmed too early')
 play(1,t=>here(replayPose('idle',t)))
 assert(!g.following&&!tr.reacquiring)
 assert.deepEqual([g.npcX,g.npcZ],before)
 play(3.6,(_,t)=>here(replayPose('rally',t)))
 assert.deepEqual(actions,['rally','rally'])
 tr.reset();atRest(g)
 play(1.2,t=>here(replayPose('idle',t)))
 assert(!tr.base&&!g.following,'reset skipped initial calibration')
}
console.log(JSON.stringify({network:false,realHeadset:false,positives,negatives,controls,interruptions:faults.length,triggers}))
