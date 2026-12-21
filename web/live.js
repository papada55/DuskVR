// Input actions are classified locally. NPC poses must arrive from this request.
Object.assign(captions,DATA.scenes,{preview:'手动试演'})
const validClips=Object.keys(DATA.labels).map(Number),ttlMs=1000
function poseFeatures(tr,p){
 if(!tr?.base||!p?.left||!p?.right)return null
 const [,y]=p.head,left=localHand(p,p.left),right=localHand(p,p.right)
 return [tr.base[1]-y,-localHand(p,tr.base)[2],-p.forward[1],right[0]-left[0],
         left[1],right[1],left[2],right[2]].map(n=>Math.round(n*100))
}
function invalidate(g,why=''){
 const q=g.pipe
 g.pipe=null;g.inflight=null
 if(q){clearTimeout(q.timer);q.controller.abort()}
 if(g.act&&g.act.cancelled==null)g.act.cancelled=g.t
 g.failure=why
 if(why)g.tip=why
}
function startExample(g,event,manualId){
 if(g.following||g.signaling||g.stop||g.passing||g.pipe||g.act||g.guest||g.pending||g.t<g.cool)return
 atRest(g)
 requestAction(g,event,null,manualId)
}
function requestAction(g,event,pose,manual=0){
 if(!LIVE||g.following||g.signaling||event==='rally'||g.passing||!Object.prototype.hasOwnProperty.call(captions,event)||g.pipe||g.stop||g.act||!g.near||g.t<g.cool)return
 if(manual?!validClips.includes(manual)||event!=='preview':event==='preview')return
 g.failure='';g.armed=false
 g.tip=manual?'正在生成 · '+DATA.labels[manual]:captions[event]+' · 千问正在判断'
 const q=g.pipe=g.inflight={controller:new AbortController(),start:performance.now(),event,manual,
    count:0,frames:new Float32Array(stride*299),last:performance.now()}
 q.timer=setTimeout(()=>{if(q===g.inflight)invalidate(g,'首帧超时，本次未执行')},ttlMs)
 receive(g,q,manual?{id:manual}:{event,distance:Math.round(g.dist*100),pose:pose||null})
}
async function receive(g,q,body){
 let why='连接中断或动作数据不完整，已停止'
 try{
  const resp=await fetch(q.manual?'/preview':'/infer',{method:'POST',cache:'no-store',
   headers:{'Content-Type':'application/json','X-Soma-Key':SOMA_TOKEN},signal:q.controller.signal,body:JSON.stringify(body)})
  if(resp.status===429)why='上一条请求正在结束，请稍后重试'
  if(!resp.ok||!resp.body)throw Error()
  const read=resp.body.getReader(),decoder=new TextDecoder()
  let buffer=''
  while(g.pipe===q){
   const {done,value}=await read.read()
   if(g.pipe!==q)return
   if(done){if(!q.end||buffer)throw Error();break}
   buffer+=decoder.decode(value,{stream:true})
   let n
   while((n=buffer.indexOf('\n'))>=0){
    const msg=JSON.parse(buffer.slice(0,n));buffer=buffer.slice(n+1)
    if(q.end)throw Error()
    if(msg.type==='error'){why=msg.message||why;throw Error()}
    if(!q.result){
     if(msg.type!=='start'||msg.event!==q.event||msg.mode!==(q.manual?'preview':'qwen')||
       !validClips.includes(msg.id)||(q.manual&&msg.id!==q.manual)||!Number.isFinite(msg.modelMs)||
       msg.modelMs<0||msg.modelMs>=ttlMs||!Number.isInteger(msg.requestId))throw Error()
     q.result=msg
    }else if(msg.type==='frames'){
     const x=unpack(msg.data,Float32Array),length=x.length/stride
     if(msg.first!==q.count||!Number.isInteger(length)||length<1||length>4||q.count+length>299||!x.every(Number.isFinite))throw Error()
     for(let i=0;i<x.length;i+=stride){
      for(let k=i;k<i+stride-1;k+=4)if(Math.abs(Math.hypot(x[k],x[k+1],x[k+2],x[k+3])-1)>.001)throw Error()
      if(Math.abs(x[i+stride-1])>.3)throw Error()
     }
     q.frames.set(x,q.count*stride);q.count+=length;q.last=performance.now()
     if(!q.received&&q.count>=8)q.received=q.last
     if(q.act)q.act.count=q.count
    }else if(msg.type==='end'){
     const m=msg.stats
     if(q.count!==299||!m.complete||!m.returned||m.frames!==299||m.standing_frames!==76||m.action!==q.result.id||m.step_ms>25||m.control_ms>20||m.terminal_ms>=6100)throw Error()
     q.end=m
    }else throw Error()
   }
   if(buffer.length>16384)throw Error()
  }
  if(g.pipe===q){q.done=true;if(q.act){q.record.stats=q.end;g.pipe=null}}
 }catch(e){if(g.pipe===q)invalidate(g,why)}
}
function commitLive(g,tracked){
 const q=g.pipe,now=performance.now()
 if(g.act&&g.act.frames&&g.act.cancelled==null){
  if(!tracked||g.stop||!g.facing||g.dist>4.3||now-g.act.born>6100){
   invalidate(g,'互动已撤销');return
  }
  if(q&&q.count<299&&((g.t-g.act.t)*50>q.count-1||now-q.last>500)){
   invalidate(g,'动作流未能跟上播放，已停止');return
  }
 }
 if(!q)return
 if(q.act){
  if(!tracked||g.act!==q.act||g.act.cancelled!=null||g.stop)invalidate(g)
  return
 }
 if(!tracked||g.following||g.signaling||g.passing||!g.near||g.stop||g.act||g.t<g.cool){invalidate(g,'已撤销本次回应');return}
 if(now-q.start>=ttlMs){invalidate(g,'首帧超时，本次未执行');return}
 if(!q.received)return
 const {id,event,requestId,modelMs,mode}=q.result
 clearTimeout(q.timer);g.inflight=null
 q.act=g.act=Object.assign(begin(id,event,g.t,299/50),{frames:q.frames,count:q.count,born:now})
 q.record={event,id,mode,at:g.t,distance:g.dist,requestId,modelMs,roundtripMs:q.received-q.start,applyMs:now-q.start}
 g.history.push(q.record)
 if(q.done){q.record.stats=q.end;g.pipe=null}
 g.tip=captions[event]+' → '+DATA.labels[id]+(q.manual?'':' · '+Math.round(modelMs)+' ms')
}
