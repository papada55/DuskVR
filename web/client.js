const $=id=>document.getElementById(id),game=new Encounter()
const view=new View($('world'),(w,h)=>{let c=document.createElement('canvas');c.width=w;c.height=h;return c})
const setText=(id,text)=>{if($(id).textContent!==text)$(id).textContent=text}
const held=new Set(),touches=new Map(),keymap={ArrowUp:'KeyW',ArrowLeft:'KeyA',ArrowDown:'KeyS',ArrowRight:'KeyD'}
const gestures=[...document.querySelectorAll('[data-act]')],dirs=[...document.querySelectorAll('[data-key]')]
let replay=null,inVR=false,xrReady=false,last=0,drag=null,leaving=false,closed=false
const available=()=>LIVE&&!closed&&!leaving&&!inVR
const numberTag=i=>String(i).padStart(2,'0')
function choices(id,records){
 Object.keys(records).forEach((key,i)=>{
  const option=document.createElement('option')
  option.value=key
  option.textContent=numberTag(id==='motion'?key:i+1)+'　'+records[key]
  $(id).appendChild(option)
 })
}
choices('motion',DATA.labels)
choices('scene',DATA.scenes)
function describeScene(){
 const select=$('scene'),label=DATA.scenes[select.value]||''
 const c=view.c
 c.save();c.font='14px system-ui, sans-serif'
 const clipped=c.measureText(label).width+78>select.clientWidth
 c.restore()
 setText('situation',clipped?label:'')
 $('situation').hidden=!clipped
 select.title=label
}
$('scene').onchange=describeScene
window.addEventListener('resize',describeScene)
describeScene()
$('launch').hidden=!!LIVE
function clearKeys(){held.clear();touches.clear()}
function reset(){replay=null;game.reset();clearKeys();view.angle=.83;view.manualView=false;last=0}
function halt(){replay=null;clearKeys();game.action('halt')}
function showStage(){
 const canvas=$('world')
 if(canvas.getBoundingClientRect().bottom<canvas.clientHeight*.65)canvas.scrollIntoView({block:'center'})
}
function canStart(){
 return available()&&!game.following&&!game.signaling&&!game.stop&&!game.passing&&!game.act&&!game.inflight&&!game.guest&&!game.pending&&!game.auto&&!replay&&game.t>=game.cool
}
function runExample(manual){
 if(!canStart())return
 replay=null;clearKeys()
 startExample(game,manual?'preview':$('scene').value,manual?Number($('motion').value):0)
 showStage()
}
function rally(){
 if(!available()||game.stop)return
 if(game.following||game.signaling){replay=null;game.signal();return}
 if(replay||game.passing)return
 game.signal()
 if(!view.manualView)view.angle=game.heading+2.14
 showStage()
}
$('rally').onclick=rally
$('preview').onclick=()=>runExample(true)
$('ask').onclick=()=>runExample(false)
$('pass').onclick=()=>{if(available()&&!game.stop){reset();game.auto='pass';view.angle=1.12;showStage()}}
$('go').onclick=()=>{if(available()&&!game.stop){reset();game.auto=true}}
$('reset').onclick=reset
$('halt').onclick=()=>{if(available())halt()}
$('bones').onclick=()=>{
 view.showRig=!view.showRig
 $('bones').setAttribute('aria-pressed',String(view.showRig))
 setText('bones',view.showRig?'隐藏骨架':'显示骨架')
}
for(let b of gestures)b.onclick=()=>{if(available())game.action(b.dataset.act)}
for(let b of dirs){
 b.onpointerdown=e=>{
  if(!available()||game.stop)return
  e.preventDefault();b.setPointerCapture(e.pointerId);touches.set(e.pointerId,b.dataset.key)
 }
 b.onpointerup=b.onlostpointercapture=b.onpointercancel=e=>touches.delete(e.pointerId)
}
$('world').onpointerdown=e=>{
 $('world').focus({preventScroll:true})
 $('world').setPointerCapture(e.pointerId);drag=[e.clientX,view.angle,e.pointerId]
}
$('world').onpointermove=e=>{
 if(drag&&e.pointerId===drag[2]){
  view.manualView=true;view.angle=drag[1]+(e.clientX-drag[0])*5/$('world').clientWidth
 }
}
$('world').onlostpointercapture=()=>drag=null
window.addEventListener('keydown',e=>{
 if(!available()||e.ctrlKey||e.altKey||e.metaKey||e.isComposing||e.defaultPrevented)return
 const target=e.target
 if(target&&(target.isContentEditable||/^(SELECT|OPTION|INPUT|TEXTAREA)$/.test(target.tagName)))return
 let k=keymap[e.code]||e.code
 if(['KeyW','KeyA','KeyS','KeyD'].includes(k)){if(!game.stop)held.add(k)}
 else if(k==='Space'){if(!e.repeat)halt()}
 else if(k==='Digit5'){if(!e.repeat)rally()}
 else if(k==='KeyR'){if(!e.repeat)reset()}
 else if(/^Digit[1-4]$/.test(k)){if(!e.repeat)gestures[+k[5]-1].click()}
 else return
 e.preventDefault()
})
window.addEventListener('keyup',e=>held.delete(keymap[e.code]||e.code))
for(const id of ['kind','scene','motion'])$(id).onfocus=clearKeys
function loseFocus(){
 clearKeys()
 if(game.following||game.signaling||replay?.kind==='rally'){
  replay=null;game.cancelFollow('窗口失焦 · 已停止跟随');game.guest=null
 }
}
window.addEventListener('blur',loseFocus)
document.addEventListener('visibilitychange',()=>{
 clearKeys();last=0
 if(document.hidden&&LIVE){loseFocus();invalidate(game);replay=null;game.pending=null;game.auto=false}
})
const statusVR=text=>setText('xrstatus',text)
async function probe(){
 if(!LIVE)return statusVR('连接本机推理服务后可进入 VR。')
 if(!window.isSecureContext)return statusVR('请在头显通过 localhost 或可信 HTTPS 打开。')
 if(!navigator.xr)return statusVR('当前浏览器未提供 WebXR。可在下方模拟头显与双手。')
 try{
  if(!await navigator.xr.isSessionSupported('immersive-vr'))return statusVR('当前设备不支持沉浸式 VR，可在下方模拟位姿。')
  if(closed||leaving)return
  xrReady=true;statusVR('进入后平视前方，双手放低一秒校准。')
 }catch(e){statusVR('WebXR 检查失败 · '+e.message)}
}
probe()
$('enter').onclick=async()=>{
 if(!available()||!xrReady)return
 reset();inVR=true;$('enter').disabled=true
 statusVR('正在请求头显和双手位姿…')
 const finish=()=>{last=0;inVR=false;clearKeys()}
 try{
  await enterXR(statusVR,finish)
  if(inVR)statusVR('VR 已启动，退出后可以再次进入。')
 }catch(e){finish();statusVR('未进入 VR · '+e.message)}
}
$('replay').onclick=()=>{
 if(!canStart())return
 clearKeys();atRest(game)
 replay={kind:$('kind').value,tr:new Tracker(),seen:''}
 view.manualView=false;view.angle=replay.kind==='rally'?2.14:1.12
 showStage()
}
function drawReplay(dt){
 let p,event
 for(let remain=Math.min(dt,.25);remain>1e-7;remain-=1/60){
  const sub=Math.min(1/60,remain)
  p=replayPose(replay.kind,game.t+sub)
  if(replay.kind==='rally'&&game.t<1.45&&p.t>=1.45)game.guest=begin(null,'rally',1.45,2.15)
  event=updateTracked(game,replay.tr,p,sub)
  if(game.passing)replay.seen='迎面走过'
  if(event){
   replay.seen=captions[event]||({halt:'双手交叉',resume:'已恢复'})[event]
   if(event in playerClips)game.guest=begin(playerClips[event],event,game.t,2.65)
  }
 }
 p=p||replayPose(replay.kind,game.t)
 view.draw(game)
 const c=view.c
 c.save()
 c.fillStyle='#151529dc';c.beginPath();c.roundRect(902,22,278,228,16);c.fill()
 c.font='22px sans-serif';c.textAlign='center';c.fillStyle='#fcdeb6';c.fillText('模拟位姿 · 头 / 左 / 右',1041,59)
 for(const [k,color] of [['head','#ffe890'],['left','#72eae8'],['right','#ff936a']]){
  const [x,y,z]=localHand(p,p[k])
  c.fillStyle=color;c.beginPath();c.arc(1041+x*126,126-y*120,clamp(10+12*z,6,18),0,Math.PI*2);c.fill()
 }
 c.font='17px sans-serif';c.fillStyle='#f5f2ed';c.fillText(replay.seen?'已识别 · '+replay.seen:'圆点越大，位置越靠前',1041,232)
 c.restore()
 if(!game.following&&!game.passing&&!game.act&&!game.inflight&&!game.failure)game.tip=replay.tr.note
 if(game.t>(replay.kind==='rally'?12:6.2)&&!game.passing&&!game.act&&!game.inflight){
  if(!game.failure&&!game.following)game.tip='模拟完成 · '+(replay.seen||'未触发动作')
  replay=null
 }
}
$('quit').onclick=async()=>{
 if(!available()||!window.confirm('确定退出本机推理服务？本次互动会结束。再次使用时请运行 Start-DuskVR。'))return
 leaving=true;reset();$('quit').disabled=true
 const ctrl=new AbortController(),timer=setTimeout(()=>ctrl.abort(),10000)
 try{
  const r=await fetch('/quit',{method:'POST',headers:{'X-Soma-Key':SOMA_TOKEN,'Content-Type':'application/json'},body:'{}',signal:ctrl.signal,cache:'no-store'})
  if(!r.ok)throw Error('HTTP '+r.status)
  closed=true;xrReady=false
  statusVR('本次互动已结束。')
  $('launch').hidden=false;setText('launch','已发送退出请求。再次使用时，请重新运行 Start-DuskVR。')
 }catch(e){game.failure='未能确认退出，请检查启动器。'+e.message}
 finally{clearTimeout(timer);leaving=false}
}
function readout(){
 const rec=game.history[game.history.length-1]
 const manual=rec&&rec.mode==='preview'
 const duringPreview=game.inflight&&(game.inflight.mode==='preview'||game.inflight.event==='preview')
 let source='互动记录',speed='',text='走近迎宾员，或选择一个情境开始体验。'
 if(!LIVE||closed||leaving){
  source=leaving?'正在退出':closed?'互动已结束':'尚未连接'
  text=leaving?'正在通知本机推理服务…':'请运行 Start-DuskVR，使用启动器打开的页面。'
 }else if(game.failure&&!game.passing){source='未执行';text=game.failure}
 else if(game.stop){source='暂停互动';text='按空格恢复互动，或按 R 复位。'}
 else if(game.signaling){source='集合指令';text='玩家举起右手画圈 · 按 5 可以取消'}
 else if(game.following&&!game.passing){
  source=replay?'三点追踪 · 已识别集合':'向我集合'
  text=game.chasing?'迎宾员正在跟随你的实时位置':'已靠拢 · 等你继续移动'
  speed='已跟随 '+game.travel.toFixed(1)+' m　·　目标间距 1.55 m'
 }
 else if(game.passing||game.lastPass&&!game.inflight&&!game.act&&(!rec||rec.at<game.lastPass.end)){
  const p=game.passing||game.lastPass
  source='路径判断'
  text=game.passing?'迎面直行　→　'+game.passState:'侧身让行完成 · 已回到原位'
  speed=(game.passing?'横移 ':'最大横移 ')+Math.abs(game.passing?game.laneX:p.target).toFixed(2)+' m　·　最小中心间距 '+p.minGap.toFixed(2)+' m'
 }
 else if(game.inflight){
  source=duringPreview?'手动试演':'千问决策'
  text=duringPreview?'正在生成指定动作…':'正在请求回应并等待首批动作帧…'
 }else if(game.roaming&&!game.act&&!game.pending&&(!rec||rec.at<=game.followEnd)){
  source='集合指令';text='已停止跟随 · 可以重新集合，或在近处做社交手势'
 }else if(rec){
  const label=DATA.labels[rec.id],event=DATA.scenes[rec.event]||captions[rec.event]||rec.event
  source=manual?'手动试演':'千问决策'
  text=manual?numberTag(rec.id)+'　'+label:event+'　→　'+label
  const stats=[]
  if(!manual&&Number.isFinite(rec.modelMs))stats.push('千问 '+Math.round(rec.modelMs)+' ms')
  if(Number.isFinite(rec.roundtripMs))stats.push('收到首批帧 '+Math.round(rec.roundtripMs)+' ms')
  speed=stats.join('　·　')
 }else if(replay){source='三点追踪模拟';text=replay.tr.note}
 setText('result',text);setText('source',source);setText('speed',speed)
 const ready=available()
 const state=!ready?source:duringPreview?'正在生成':manual&&game.act&&!game.stop&&!game.signaling&&!game.following?'正在试演':game.state
 setText('state',state);setText('distance',game.dist.toFixed(2)+' m')
 const tip=game.auto&&!game.passing&&!game.inflight&&!game.failure&&!game.act?'蓝衣玩家正走向迎宾员':game.tip
 setText('hint',!ready?source:game.passing?game.tip:game.failure|| (duringPreview?'正在生成指定动作…':manual&&game.act&&!game.stop&&!game.signaling&&!game.following?'手动试演 · '+DATA.labels[rec.id]:tip))
 const latched=game.following||game.signaling
 setText('rallyText',game.signaling?'取消集合':game.following?'停止跟随':'向我集合')
 setText('rallyHelp',latched?'用 WASD 带它移动，按 5 解除跟随，空格示停。':'按 5 集合，用 WASD 移动。停下时迎宾员会等你，再按 5 解除跟随。')
 $('rally').setAttribute('aria-pressed',String(latched))
 $('rally').disabled=!ready||game.stop||(!latched&&!!(game.passing||replay))
 setText('pass',game.passing||game.lastPass?'▶ 再走一次':'▶ 迎面走过')
 setText('halt',game.stop?'恢复 · 空格':'示停 · 空格')
 $('halt').setAttribute('aria-pressed',String(game.stop))
 $('halt').disabled=$('reset').disabled=$('quit').disabled=!ready
 $('pass').disabled=$('go').disabled=!ready||game.stop
 $('enter').disabled=!ready||!xrReady||game.stop||!!game.inflight
 $('dot').classList.toggle('active',game.notice&&ready)
 for(const id of ['ask','preview','replay'])$(id).disabled=!canStart()
 for(const id of ['motion','scene','kind'])$(id).disabled=!ready
 for(const b of dirs)b.disabled=!ready||game.stop
 for(const b of gestures){
  b.classList.toggle('live',!!game.guest&&game.guest.event===b.dataset.act)
  b.disabled=!!(!ready||latched||game.passing||game.inflight||replay||game.stop||game.guest||game.pending||game.act||game.t<game.cool)
 }
}
function tick(now){
 if(inVR){requestAnimationFrame(tick);return}
 const keys=new Set([...held,...touches.values()])
 const dt=last?(now-last)/1000:0;last=now
 if(keys.size&&replay){
  invalidate(game)
  if(replay.kind==='rally'&&!game.following)game.guest=null
  replay=null;game.vx=game.vz=0
 }
 if(replay)drawReplay(dt)
 else{
  if(available()){
   game.advance(dt,{x:keys.has('KeyD')-keys.has('KeyA'),z:keys.has('KeyS')-keys.has('KeyW')})
   game.commit()
  }
  view.draw(game)
 }
 for(const b of dirs)b.classList.toggle('live',keys.has(b.dataset.key))
 readout()
 requestAnimationFrame(tick)
}
tick(0)
