'use strict'
// Drive the bundled stream reader with actual captured simulation frames.
// This suite covers transport and rendering only; the headset test uses live requests.
const fs=require('node:fs'),assert=require('node:assert/strict'),path=require('node:path')
const code=fs.readFileSync(process.argv[2],'utf8').split('<script>')[1]
const source=code.slice(code.indexOf('const SOMA_TOKEN='),code.indexOf('const $=id=>'))
 .replace('const SOMA_TOKEN=""','const SOMA_TOKEN="local-test"')
const turn=()=>new Promise(setImmediate)
let produce
const fetch=(route,opts)=>new Promise(resolve=>produce=(n,invalid=false)=>{
 const payload=JSON.parse(opts.body)
 const bytes=fs.readFileSync(path.join(process.argv[3],'action'+String(n).padStart(2,'0')+'.bin'))
 const messages=[{type:'start',id:n,mode:'preview',event:'preview',requestId:1,modelMs:0}]
 for(let off=0;off<299;off+=4)messages.push({type:'frames',first:off,data:bytes.subarray(off*292,(off+4)*292).toString('base64')})
 messages.push({type:'end',stats:{complete:true,returned:true,frames:299,standing_frames:76,action:n,step_ms:3,control_ms:2,terminal_ms:600}})
 if(invalid)messages[4].first=55
 assert.equal(route,'/preview')
 assert.equal(payload.id,n)
 const data=Buffer.from(messages.map(x=>JSON.stringify(x)+'\n').join(''))
 const stream=new ReadableStream({start(c){
  for(let pos=0;pos<data.length;pos+=4093)c.enqueue(data.subarray(pos,pos+4093))
  c.close()
 }})
 resolve(new Response(stream,{status:200}))
})
const {DATA,Avatar,Encounter,startExample}=new Function('fetch','CanvasRenderingContext2D',source+';return {DATA,Avatar,Encounter,startExample}')(fetch,function(){})
async function run(){
 const keys=Object.keys(DATA.labels).map(Number);assert.equal(keys.length,30)
 assert(!keys.some(k=>DATA.clips[k]));assert.equal(DATA.names.length,77)
 const a=new Avatar(),idle=new Avatar()
 let metrics=[]
 for(const k of keys){
  const g=new Encounter()
  startExample(g,'preview',k);produce(k);await turn()
  g.commit()
  assert.equal(g.act?.id,k);assert.equal(g.act.count,299)
  let motion=0
  for(let j=0;j<360;j++){
   g.advance(1/60);g.commit()
   if(j%4!==0)continue
   a.update(g.t,g.act,0,0,g.look,g.attention)
   idle.update(g.t,null,0,0,g.look,g.attention)
   assert(a.vertices.every(Number.isFinite)&&a.joints.every(Number.isFinite))
   for(const i of [6,14,42])motion=Math.max(motion,Math.hypot(...a.joints.slice(3*i,3*i+3).map((v,axis)=>v-idle.joints[i*3+axis])))
  }
  assert(motion>.01);assert(!g.act&&!g.failure)
  metrics.push({id:k,max_head_or_wrist_m:motion})
 }
 for(const name of ['stop','reset','bad','expired','tracking','far']){
  const g=new Encounter()
  startExample(g,'preview',6)
  if(name==='reset')g.reset()
  if(name==='stop')g.action('halt')
  if(name==='expired')g.inflight.start-=1050
  if(name==='far')g.dist=g.z=5
  produce(6,name==='bad');await turn()
  g.commit(name!=='tracking')
  assert(!g.act&&!g.inflight&&!g.pipe&&!g.history.length,name)
 }
 const g=new Encounter()
 startExample(g,'preview',6);produce(6);await turn();g.commit()
 assert(g.act);g.action('halt');g.advance(.2);g.advance(.2)
 assert(!g.act&&g.stop)
 fs.writeFileSync(path.join(process.argv[3],'skin.json'),JSON.stringify(metrics,null,2))
 console.log('Verified 30 animated skins and 7 cancellation paths')
}
run().catch(e=>{console.error(e);process.exitCode=1})
