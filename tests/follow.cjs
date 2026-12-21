'use strict'
// node tests/follow.cjs path/to/sanitized-page.html
// Enable the real request guards with an inert key. No network or model is used.
const fs=require('node:fs'), assert=require('node:assert/strict')
const page=fs.readFileSync(process.argv[2],'utf8')
const start=page.indexOf('const SOMA_TOKEN=""'), end=page.indexOf('const $=id=>',start)
assert(start>=0&&end>start,'Expected a page with its session key removed')
const code=page.slice(start,end).replace('const SOMA_TOKEN=""','const SOMA_TOKEN="inert"')
let requests=0
const {Encounter,startExample,LIVE}=new Function('fetch','CanvasRenderingContext2D',
 "'use strict';\n"+code+'\nreturn {Encounter,startExample,LIVE}'
)(()=>{requests++;throw Error('Unexpected request')},function(){})
assert.equal(LIVE,true)

const rates=[24,60,72,120],settled=[],crossings=[],right={x:1},away={z:1}
let routes=0,peakSpeed=0,minGap=Infinity
function route(name,hz){
 routes++
 const g=new Encounter(),dt=1/hz
 let passes=0,closest=Infinity
 function check(ok,msg){
  if(!ok)assert.fail(name+' at '+hz+' Hz, t='+g.t.toFixed(3)+' s, gap='+g.dist.toFixed(3)+' m: '+msg)
 }
 function drive(seconds,input={},following=true){
  for(let i=0;i<Math.round(seconds*hz);i++){
   const x=g.npcX,z=g.npcZ,passing=!!g.passing
   g.advance(dt,input)
   g.commit()
   check(g.following===following,'unexpected change in follow mode')
   check(!g.pipe&&!g.inflight&&!g.pending&&!g.act&&!requests,'unexpected social action')
   const gap=Math.hypot(g.x-g.npcX,g.z-g.npcZ),speed=Math.hypot(g.npcX-x,g.npcZ-z)*hz
   check(Math.abs(gap-g.dist)<1e-6,'distance does not match both world positions')
   check(gap>=.78,'player and follower got too close')
   if(!passing&&g.passing)passes++
   if(!passing&&!g.passing){
    check(speed<=1.95+1e-6,'exceeded pursuit speed limit')
    peakSpeed=Math.max(peakSpeed,speed)
   }else check(speed<3,'discontinuous sidestep')
   closest=Math.min(closest,gap)
   minGap=Math.min(minGap,gap)
  }
 }
 function hold(seconds,following,input={}){
  const x=g.npcX,z=g.npcZ
  drive(seconds,input,following)
  check(Math.hypot(g.npcX-x,g.npcZ-z)<.001,'drifted from hold position')
 }
 function settle(){
  drive(5)
  check(!g.passing&&Math.abs(g.dist-1.55)<.06,'did not settle at the target gap')
  hold(1,true)
  settled.push(g.dist)
 }
 return {g,check,drive,hold,settle,get passes(){return passes},get closest(){return closest}}
}

for(const hz of rates){
 {
  const {g,check,drive}=route('press 5, cancel before recognition, then signal',hz)
  g.signal()
  drive(.9,{},false)
  check(g.signaling&&g.npcZ===0,'triggered before closure')
  g.signal()
  drive(2,{},false)
  check(!g.guest&&!g.signaling,'cancel left a gesture in progress')
  g.signal()
  drive(1.5,{},false)
  for(let i=0;i<hz&&!g.following;i++)g.advance(1/hz)
  check(g.following&&!g.signaling&&g.t<4.9,'did not detect the animated wrist loop')
  drive(4)
  check(Math.abs(g.dist-1.55)<.06,'did not approach following keyboard signal')
  g.signal()
  drive(2,away,false)
  check(g.dist>4,'keyboard did not release follow mode')
 }
 {
  const {g,check,hold,drive}=route('desktop signal and cancellation',hz)
  hold(3,false,right)
  hold(2,false,away)
  check(g.npcX===0&&g.npcZ===0,'followed without a signal')
  g.signal()
  hold(1,false)
  g.signal()
  hold(3,false)
  check(!g.signaling&&!g.guest,'cancelled signal remained active')
  g.signal()
  for(let frame=0;frame<3*hz&&!g.following;frame++)g.advance(1/hz)
  check(g.following,'desktop signal never completed')
  drive(1)
  g.signal()
  hold(2,false)
 }
 {
  const r=route('approach, wait and resume',hz),{g,check,drive,hold,settle}=r
  g.action('rally')
  drive(1)
  check(g.npcZ>.7&&Math.abs(g.npcX)<.001,'did not close in on a stationary player')
  g.action('rally')
  settle()
  g.action('wave')
  g.reply('wave')
  startExample(g,'preview',22)
  hold(65,true)
  drive(5,away)
  check(g.z>12&&g.npcZ>9.5&&g.dist<2.5,'did not resume when the player left')
  drive(6,right)
  check(g.x>8&&g.npcX>5.5&&g.dist<2.5,'missed the first turn')
  drive(6,{x:1,z:-1})
  check(g.npcZ<9&&g.npcX>12&&g.dist<2.5,'missed the diagonal turn')
  settle()
  check(!r.passes&&r.closest>1.45,'unexpected yield or overshoot')
 }
 {
  const {g,check,drive,hold}=route('cancel and reissue',hz)
  g.action('rally')
  drive(6,right)
  const x=g.x
  g.cancelFollow('已取消')
  hold(2,false,right)
  check(g.x>x+2.6,'cancel also stopped or clamped the player')
  g.action('rally')
  const gap=g.dist
  drive(2)
  check(g.dist<gap-1.5,'new signal did not restart pursuit')
  g.reset()
  check(!g.following&&!g.passing&&g.npcX===0&&g.npcZ===0&&g.z===5.55,'reset left stale motion')
  hold(2,false)
 }
 {
  const {g,check,drive,hold}=route('pause and resume interaction',hz)
  const controller=new AbortController()
  g.pipe=g.inflight={controller}
  g.action('rally')
  check(controller.signal.aborted&&!g.pipe&&!g.inflight,'old response still active')
  drive(1,away)
  g.action('halt')
  g.action('rally')
  hold(2,false,right)
  check(g.stop,'rally overrode stop')
  g.action('halt')
  hold(3,false,away)
  check(!g.stop&&!g.following,'resume silently restarted pursuit')
 }
 {
  // Walk back through the follower after it has moved and turned away from +Z.
  const r=route('rotated crossing and reacquisition',hz),{g,check,drive,settle}=r
  g.action('rally')
  settle()
  drive(8,right)
  settle()
  const anchor=g.npcX
  drive(4,{x:-1})
  check(r.passes===1&&g.x<anchor-3,'follower did not yield at the new position')
  const gap=g.dist
  settle()
  check(r.passes===1&&g.dist<gap-.5&&g.npcX<anchor-1,'follower did not reacquire after yielding')
  crossings.push(r.closest)
 }
}
console.log(JSON.stringify({routes,rates,requests,peakSpeedMps:peakSpeed,minCenterGapM:minGap,
 settledGapM:[Math.min(...settled),Math.max(...settled)],crossings:crossings.length,
 minCrossingGapM:Math.min(...crossings)}))
