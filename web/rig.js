const unpack=(s,Type)=>new Type(Uint8Array.from(atob(s),x=>x.charCodeAt(0)).buffer)
const V=unpack(DATA.vertices,Float32Array),F=unpack(DATA.faces,Uint16Array),M=unpack(DATA.materials,Uint8Array),
 BI=unpack(DATA.indices,Uint8Array),BW=unpack(DATA.weights,Uint16Array),N=DATA.names.length,B=DATA.bind,Rep=DATA.rep, stride=DATA.mobile.length*4+1
const clips=Object.fromEntries(Object.entries(DATA.clips).map(([k,v])=>[k,unpack(v,Float32Array)]))
// Joints sharing a rotation relative to bind pose also share their skin matrix.
const slot=new Uint32Array(M.length+1),idx=[],weights=[]
for(let i=0;i<M.length;i++){
 let w={}
 for(let k=i*8;k<i*8+8;k++)if(BW[k]){const bone=Rep[BI[k]];w[bone]=(w[bone]||0)+BW[k]}
 for(let j in w){idx.push(Number(j)*12);weights.push(w[j]/65535)}
 slot[i+1]=idx.length
}
const J=new Uint16Array(idx),W=new Float32Array(weights)
function mixQ(a,l,b,r,u,out,k){
 let dot=0;for(let i=0;i<4;i++)dot+=a[l+i]*b[r+i]
 let v=dot<0?-u:u,n=0
 for(let i=0;i<4;i++){let z=out[k+i]=a[l+i]*(1-u)+b[r+i]*v;n+=z*z}
 n=1/Math.sqrt(n)
 for(let i=0;i<4;i++)out[k+i]*=n
}
function sample(id,t,out){
 const x=typeof id==='object'?id.frames:clips[id],end=typeof id==='object'?id.count-1:x.length/stride-1
 const p=Math.min(end,clamp(t)*(x.length/stride-1)),a=Math.floor(p)*stride,b=Math.min(a+stride,end*stride),u=p%1
 for(let i=0;i<stride-1;i+=4)mixQ(x,a+i,x,b+i,u,out,i)
 out[stride-1]=lerp(x[a+stride-1],x[b+stride-1],u)
}
function mulAxis(q,i,axis,angle){
 const a=Math.cos(angle/2),b=Math.sin(angle/2),j=i+axis,k=i+(axis+1)%3,h=i+(axis+2)%3
 let t=q[j],v=q[k];q[j]=a*t+b*q[i+3];q[i+3]=a*q[i+3]-b*t;q[k]=a*v-b*q[h];q[h]=a*q[h]+b*v
}
// SOMA77 uses world rotations relative to the bind pose. Solve each leg to a
// planted world-space ankle while the renderer translates the character root.
const legDiff=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]]
const legDot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
function legYaw([x,y,z],angle){
 const c=Math.cos(angle),s=Math.sin(angle)
 return [c*x+s*z,y,c*z-s*x]
}
function kneePole(a,d){
 const along=legDot(a,d)/legDot(d,d)
 return a.map((x,i)=>x-along*d[i])
}
const legs=[67,72].map(hip=>{
 const thigh=legDiff(B[hip+1],B[hip]),shin=legDiff(B[hip+2],B[hip+1])
 return {slot:4*Rep[hip],hip:legDiff(B[hip],B[0]),foot:legDiff(B[hip+2],B[0]),
   thigh,shin,pole:kneePole(thigh,legDiff(B[hip+2],B[hip]))}
})
function aimLeg(q,k,bind,target,yaw){
 // Apply the minimal swing in the foot's heading frame, preserving axial twist.
 const [x,y,z]=bind,[a,b,c]=legYaw(target,-yaw)
 q[k]=y*c-z*b;q[k+1]=z*a-x*c;q[k+2]=x*b-y*a
 q[k+3]=Math.sqrt(legDot(bind,bind)*legDot(target,target))+x*a+y*b+z*c
 const n=Math.hypot(q[k],q[k+1],q[k+2],q[k+3])
 for(let i=k;i<k+4;i++)q[i]/=n
 mulAxis(q,k,1,yaw)
}
function lateralPose(q,g,blend){
 // The lowest sole vertex is 2.63 mm below Y=0 in the source skin.
 q[stride-1]+=.00265
 if(!g.sideStep&&!g.npcX)return
 // Sample a single path backwards for the return. An interrupted return can
 // reverse at 1-u without changing either foot's current contact or pose.
 const step=g.sideStep,end=step?(step.to||step.from):g.npcX
 const u=step?clamp(step.to?step.u:1-step.u):1,side=Math.sign(end)
 const progress=smooth(u),sway=Math.sin(2*Math.PI*u)
 const dip=.012*progress+.018*Math.sin(Math.PI*u)**2+(.068-.018*progress)*sway*sway
 q[stride-1]-=dip
 for(let k=0;k<12;k++){
  if(k)mulAxis(q,4*k,2,-.045*side*sway*(1-blend))
  mulAxis(q,k*4,1,g.npcYaw)
 }
 for(const leg of legs){
  const {slot:k,hip,foot,thigh,shin,pole}=leg
  // Four alternating swings. Keep a fixed ankle and toe angle throughout
  // each support period, including while the torso is still turning.
  const leading=hip[0]*side>0
  const a=leading?clamp((u-.03)/.26):clamp((u-.29)/.21)
  const b=leading?clamp((u-.50)/.21):clamp((u-.71)/.26)
  const middle=leading ? .455 : .545
  const anchor=middle*smooth(a)+(1-middle)*smooth(b)
  const lift=.064*(Math.sin(Math.PI*a)**2+Math.sin(Math.PI*b)**2)
  const yaw=-.72*side*anchor
  const d=legDiff(legYaw(foot,yaw),legYaw(hip,g.npcYaw))
  d[0]+=anchor*end-g.npcX;d[1]+=lift+dip
  // Two-bone IK with a bend plane derived from the neutral knee position.
  const aa=legDot(thigh,thigh),bb=legDot(shin,shin),dd=legDot(d,d)
  const fraction=(aa-bb+dd)/(2*dd)
  const axis=kneePole(legYaw(pole,yaw),d)
  const height=Math.sqrt(Math.max(0,aa-dd*fraction*fraction)/legDot(axis,axis))
  const knee=d.map((x,i)=>x*fraction+axis[i]*height)
  aimLeg(q,k,thigh,knee,yaw)
  aimLeg(q,k+4,shin,legDiff(d,knee),yaw)
  q[k+8]=q[k+10]=0;q[k+9]=Math.sin(yaw/2);q[k+11]=Math.cos(yaw/2)
 }
}
class Avatar{
 constructor(){
  this.pose=new Float64Array(stride);this.tmp=new Float64Array(stride);this.skin=new Float64Array(12*DATA.mobile.length)
  this.joints=new Float64Array(N*3);this.vertices=new Float32Array(V.length)
 }
 updateNPC(g){this.update(g.t,g.act,0,0,g.look,g.attention,g)}
 update(t,act,phase,walk,look,attention,npc=null){
  const q=this.pose,m=this.skin,p=this.joints,o=this.vertices
  q.set(clips.idle)
  const layer=(id,at,w)=>{
   sample(id,at,this.tmp)
   for(let i=0;i<stride-1;i+=4)mixQ(q,i,this.tmp,i,w,q,i)
   q[stride-1]=lerp(q[stride-1],this.tmp[stride-1],w)
  }
  if(walk>.001)layer('walk',phase,walk)
  let blend=0
  if(act){
   let s=(t-(act.renderT??act.t))/act.duration
   blend=smooth(s/(act.frames?.052:.17))*smooth((1-s)/(act.frames?.072:.21))*(act.cancelled==null?1:smooth(1-(t-act.cancelled)/.32))
   layer(act.frames?act:act.id,act.frames?Math.min(1,s*299/298):s,blend)
  }
  for(let k=1;k<=11;k++){
   let turn=k<3?.12*k:k===3?.35:k===4?.6:k===5?1:.35
   mulAxis(q,4*k,1,turn*look)
   let breath=.012*Math.sin(t*2.25)*(1-blend)
   mulAxis(q,4*k,0,(k===5?-.08*attention:0)+breath)
  }
  if(npc)lateralPose(q,npc,blend)
  for(let i=0;i<N;i++){
   let b=B[i],pi=DATA.parents[i],k=Rep[i],l=i*3
   if(pi<0){p[0]=b[0];p[1]=b[1]+q[stride-1];p[2]=b[2]}
   else{
    let g=Rep[pi]*12,x=b[0],y=b[1],z=b[2]
    for(let j=0;j<3;j++,g+=4)p[l+j]=m[g]*x+m[g+1]*y+m[g+2]*z+m[g+3]
   }
   if(DATA.mobile[k]!==i)continue
   let h=k*4,x=q[h],y=q[h+1],z=q[h+2],w=q[h+3],r=k*12
   m[r]=1-2*(y*y+z*z);m[r+1]=2*(x*y-z*w);m[r+2]=2*(x*z+y*w)
   m[r+4]=2*(x*y+z*w);m[r+5]=1-2*(x*x+z*z);m[r+6]=2*(y*z-x*w)
   m[r+8]=2*(x*z-y*w);m[r+9]=2*(y*z+x*w);m[r+10]=1-2*(x*x+y*y)
   for(let j=0;j<3;j++,r+=4)m[r+3]=p[l+j]-m[r]*b[0]-m[r+1]*b[1]-m[r+2]*b[2]
  }
  for(let i=0,l=0;i<M.length;i++,l+=3){
   let x=V[l],y=V[l+1],z=V[l+2],a=0,b=0,c=0
   for(let k=slot[i];k<slot[i+1];k++){
    let r=J[k],w=W[k]
    a+=w*(m[r]*x+m[r+1]*y+m[r+2]*z+m[r+3])
    b+=w*(m[r+4]*x+m[r+5]*y+m[r+6]*z+m[r+7])
    c+=w*(m[r+8]*x+m[r+9]*y+m[r+10]*z+m[r+11])
   }
   o[l]=a;o[l+1]=b;o[l+2]=c
  }
 }
}
