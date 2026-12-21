// Local WebXR adapter. Anchor once at the initial horizontal gaze. Never attach the NPC to a moving headset.
function direction({x,y,z,w}){return [-2*(x*z+w*y),2*(w*x-y*z),2*(x*x+y*y)-1]}
function xyz({x,y,z}){return [x,y,z]}
function readHands(frame,space){
 const pos={},source={}
 for(const input of frame.session.inputSources){
  const side=input.handedness
  if(side!=='left'&&side!=='right')continue
  const wrist=input.hand?.get('wrist')
  let p=null
  if(wrist&&frame.getJointPose)p=frame.getJointPose(wrist,space)
  if(!p&&input.gripSpace)p=frame.getPose(input.gripSpace,space)
  if(!p||p.emulatedPosition)continue
  pos[side]=xyz(p.transform.position);source[side]=input
 }
 return {...pos,source}
}
const vsCode=`
attribute vec3 aPosition;
attribute vec3 aColor;
uniform mat4 eye;
uniform mat4 proj;
uniform vec3 offset;
varying vec3 color;
void main(){
 color=aColor;
 gl_Position=proj*eye*vec4(aPosition+offset,1.);
 gl_PointSize=14.;
}`
const fsCode=`
precision mediump float;
varying vec3 color;
uniform sampler2D board;
uniform bool useBoard;
void main(){
 if(useBoard)gl_FragColor=texture2D(board,color.xy);
 else gl_FragColor=vec4(color,1.);
}`
function stageGL(gl){
 const program=gl.createProgram()
 for(const [type,code] of [[gl.VERTEX_SHADER,vsCode],[gl.FRAGMENT_SHADER,fsCode]]){
  const shader=gl.createShader(type);gl.shaderSource(shader,code);gl.compileShader(shader)
  if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader))
  gl.attachShader(program,shader)
 }
 gl.linkProgram(program)
 if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program))
 gl.useProgram(program);gl.enable(gl.DEPTH_TEST)
 const attr=n=>gl.getAttribLocation(program,n),uni=n=>gl.getUniformLocation(program,n)
 const xyz=attr('aPosition'),rgb=attr('aColor'),eye=uni('eye'),proj=uni('proj'),off=uni('offset'),board=uni('useBoard')
 gl.enableVertexAttribArray(xyz);gl.enableVertexAttribArray(rgb)
 const buf=(data,target=gl.ARRAY_BUFFER)=>{
  let a=gl.createBuffer();gl.bindBuffer(target,a);gl.bufferData(target,data,gl.STATIC_DRAW);return a
 }
 const bind=(id,b)=>{gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.vertexAttribPointer(id,3,gl.FLOAT,false,0,0)}
 const update=(b,v)=>{gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,v,gl.DYNAMIC_DRAW)}
 const npc=new Avatar(),mesh=buf(V),colors=new Float32Array(V.length),normals=new Float32Array(V.length),cloth=buf(colors)
 buf(F,gl.ELEMENT_ARRAY_BUFFER)
 const geo=[],shades=[]
 function tri(a,b,c,col){geo.push(...a,...b,...c);shades.push(...col,...col,...col)}
 function tile(x,z,w,d,y,col){
  let a=[x,y,z],b=[x+w,y,z],c=[x+w,y,z+d],e=[x,y,z+d]
  tri(a,b,c,col);tri(a,c,e,col)
 }
 tile(-14,-14,28,28,-.012,[.14,.15,.24])
 for(let i=-10;i<11;i++){
  tile(i,-10,.01,20,-.009,[.26,.27,.37]);tile(-10,i,20,.01,-.009,[.26,.27,.37])
 }
 const groundCount=geo.length/3
 const ring=(i,r)=>[Math.cos(i*Math.PI/32)*r,-.005,Math.sin(i*Math.PI/32)*r-2.2]
 for(let i=0;i<64;i++){
  let a=ring(i,.52),b=ring(i,.54),c=ring(i+1,.54),d=ring(i+1,.52)
  tri(a,b,c,[1,.68,.39]);tri(a,c,d,[1,.68,.39])
 }
 const floor=buf(new Float32Array(geo)),shade=buf(new Float32Array(shades))
 const placard=new Float32Array(12),panel=buf(placard)
 const uv=buf(new Float32Array([0,0,0,1,0,0,0,1,0,1,1,0]))
 const points=buf(new Float32Array(6)),dots=buf(new Float32Array([.2,.95,1,.2,.95,1]))
 const texture=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,texture)
 for(let param of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,param,gl.CLAMP_TO_EDGE)
 gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR)
 const msg=document.createElement('canvas');msg.width=1024;msg.height=192
 const c=msg.getContext('2d')
 let last=''
 function light(v){
  normals.fill(0)
  for(let i=0;i<F.length;i+=3){
   const a=F[i]*3,b=F[i+1]*3,d=F[i+2]*3
   const x=v[b]-v[a],y=v[b+1]-v[a+1],z=v[b+2]-v[a+2],l=v[d]-v[a],m=v[d+1]-v[a+1],n=v[d+2]-v[a+2]
   const nx=y*n-z*m,ny=z*l-x*n,nz=x*m-y*l
   for(let j=i;j<i+3;j++){let k=F[j]*3;normals[k]+=nx;normals[k+1]+=ny;normals[k+2]+=nz}
  }
  for(let i=0;i<v.length;i+=3){
   let x=normals[i],y=normals[i+1],z=normals[i+2],color=coats[0][M[i/3]]
   let l=.66+.52*Math.max(0,(-.44*x+.61*y+.64*z)/Math.sqrt(x*x+y*y+z*z+1e-20))
   colors[i]=(color>>16)*l/255;colors[i+1]=((color>>8)&255)*l/255;colors[i+2]=(color&255)*l/255+.045
  }
 }
 return (layer,pose,g,p,note)=>{
  gl.bindFramebuffer(gl.FRAMEBUFFER,layer.framebuffer)
  gl.clearColor(.39,.37,.54,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT)
  npc.updateNPC(g);light(npc.vertices)
  update(mesh,npc.vertices);update(cloth,colors)
  const arr=[p.left,p.right].filter(Boolean).flat()
  if(arr.length)update(points,new Float32Array(arr))
  // Keep the text facing the headset even when the player doubles back.
  const yaw=Math.atan2(g.x-g.npcX,g.z-g.npcZ),cx=Math.cos(yaw),sx=Math.sin(yaw)
  for(let i=0;i<4;i++){
   const x=i%2 ? .96 : -.96
   placard.set([x*cx-.1*sx,i<2?2.29:1.93,-x*sx-.1*cx-2.2],3*i)
  }
  update(panel,placard)
  const sub=g.stop?'互动暂停':g.passing?g.tip:g.following?'双手交叉停止跟随':(g.inflight||g.act||g.failure)?g.tip:'左手放低，右手在头旁画圈集合  ·  交叉示停'
  if(last!==note+sub){
   c.fillStyle='#17182d';c.fillRect(0,0,1024,192);c.textAlign='center'
   c.font='bold 46px sans-serif';c.fillStyle='#ffdbab';c.fillText(note,512,78,990)
   c.font='35px sans-serif';c.fillStyle='#bdedef';c.fillText(sub,512,146,990)
   gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,msg);last=note+sub
  }
  for(const view of pose.views){
   let vp=layer.getViewport(view)
   gl.viewport(vp.x,vp.y,vp.width,vp.height)
   gl.uniformMatrix4fv(eye,false,view.transform.inverse.matrix);gl.uniformMatrix4fv(proj,false,view.projectionMatrix)
   gl.uniform3f(off,Math.round(p.head[0]),0,Math.round(p.head[2]));gl.uniform1i(board,0)
   bind(xyz,floor);bind(rgb,shade);gl.drawArrays(gl.TRIANGLES,0,groundCount)
   gl.uniform3f(off,g.npcX,0,g.npcZ);gl.drawArrays(gl.TRIANGLES,groundCount,geo.length/3-groundCount)
   gl.uniform3f(off,0,0,0)
   if(arr.length){bind(xyz,points);bind(rgb,dots);gl.drawArrays(gl.POINTS,0,arr.length/3)}
   gl.uniform3f(off,g.npcX,0,g.npcZ);gl.uniform1i(board,1);bind(xyz,panel);bind(rgb,uv);gl.drawArrays(gl.TRIANGLE_STRIP,0,4)
   gl.uniform1i(board,0);gl.uniform3f(off,g.npcX,0,g.npcZ-2.2);bind(xyz,mesh);bind(rgb,cloth)
   gl.drawElements(gl.TRIANGLES,F.length,gl.UNSIGNED_SHORT,0)
  }
 }
}
async function enterXR(status,onExit){
 const session=await navigator.xr.requestSession('immersive-vr',{requiredFeatures:['local-floor'],optionalFeatures:['hand-tracking']})
 let gl,ended=false
 let cleanup=()=>{}
 session.addEventListener('end',()=>{ended=true;cleanup();gl?.getExtension('WEBGL_lose_context')?.loseContext();onExit()},{once:true})
 try{
  gl=document.createElement('canvas').getContext('webgl',{xrCompatible:true,alpha:false,antialias:true})
  if(!gl)throw Error('无法创建 WebGL')
  if(gl.makeXRCompatible)await gl.makeXRCompatible()
  const layer=new XRWebGLLayer(session,gl)
  session.updateRenderState({baseLayer:layer,depthNear:.05,depthFar:35})
  const floor=await session.requestReferenceSpace('local-floor'),render=stageGL(gl)
  const tr=new Tracker(),g=new Encounter()
  cleanup=()=>invalidate(g)
  let space=null,last=0,inputs={}
  function restart(){space=null;last=0;inputs={};tr.reset();atRest(g)}
  restart();floor.addEventListener('reset',restart);session.addEventListener('visibilitychange',restart)
  function frame(ms,f){
   if(ended)return
   try{
    session.requestAnimationFrame(frame)
    if(session.visibilityState&&session.visibilityState!=='visible')return
    if(!space){
     const v=f.getViewerPose(floor)
     if(!v||v.emulatedPosition)return
     const d=direction(v.transform.orientation),angle=Math.atan2(-d[0],-d[2]),{x,z}=v.transform.position
     space=floor.getOffsetReferenceSpace(new XRRigidTransform({x,y:0,z},{x:0,y:Math.sin(angle/2),z:0,w:Math.cos(angle/2)}))
    }
    const pose=f.getViewerPose(space)
    const t=ms/1000,dt=last?t-last:0;last=t
    if(!pose||pose.emulatedPosition){updateTracked(g,tr,null,dt);return}
    const p=readHands(f,space)
    p.head=xyz(pose.transform.position);p.forward=direction(pose.transform.orientation);p.t=t
    if(['left','right'].some(k=>inputs[k]&&p.source[k]&&inputs[k]!==p.source[k])){
     tr.clear('追踪设备切换，请重新放低双手')
     g.cancelFollow('追踪设备切换，已停止跟随')
     invalidate(g)
    }
    Object.assign(inputs,p.source)
    updateTracked(g,tr,p,dt)
    const note=!tr.prev||g.stop?tr.note:g.passing?g.passState:g.following?g.state+' · '+g.dist.toFixed(1)+' m':tr.note
    render(layer,pose,g,p,note)
   }catch(e){status('VR 运行中断 · '+e.message);session.end().catch(()=>{})}
  }
  session.requestAnimationFrame(frame)
 }catch(e){await session.end().catch(()=>{});throw e}
}
