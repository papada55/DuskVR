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
// SOMA77 uses world rotations relative to the bind pose. Both the arm and
// the legs use two-bone IK, with the bend direction set by a pole vector.
const boneDiff=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]]
const boneDot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
function boneYaw([x,y,z],angle){
 const c=Math.cos(angle),s=Math.sin(angle)
 return [c*x+s*z,y,c*z-s*x]
}
function bendPole(a,d){
 const along=boneDot(a,d)/boneDot(d,d)
 return a.map((x,i)=>x-along*d[i])
}
const legs=[67,72].map(hip=>{
 const thigh=boneDiff(B[hip+1],B[hip]),shin=boneDiff(B[hip+2],B[hip+1])
 return {slot:4*Rep[hip],hip:boneDiff(B[hip],B[0]),foot:boneDiff(B[hip+2],B[0]),
   thigh,shin,pole:bendPole(thigh,boneDiff(B[hip+2],B[hip]))}
})
function aimBone(q,k,bind,target,yaw){
 // Apply the minimal swing in the chosen heading frame, preserving axial twist.
 const [x,y,z]=bind,[a,b,c]=boneYaw(target,-yaw)
 q[k]=y*c-z*b;q[k+1]=z*a-x*c;q[k+2]=x*b-y*a
 q[k+3]=Math.sqrt(boneDot(bind,bind)*boneDot(target,target))+x*a+y*b+z*c
 const n=Math.hypot(q[k],q[k+1],q[k+2],q[k+3])
 for(let i=k;i<k+4;i++)q[i]/=n
 mulAxis(q,k,1,yaw)
}
function solveLimb(q,k,upper,lower,d,pole,yaw,twist=yaw){
 const aa=boneDot(upper,upper),bb=boneDot(lower,lower),dd=boneDot(d,d)
 const fraction=(aa-bb+dd)/(2*dd),axis=bendPole(pole,d)
 const height=Math.sqrt(Math.max(0,aa-dd*fraction*fraction)/boneDot(axis,axis))
 const joint=d.map((x,i)=>x*fraction+axis[i]*height),end=boneDiff(d,joint)
 aimBone(q,k,upper,joint,yaw)
 aimBone(q,k+4,lower,end,twist)
 return end
}
const rightArm=boneDiff(B[41],B[40]),forearm=boneDiff(B[42],B[41]),palm=boneDiff(B[53],B[42])
function rallyPose(q,tmp,s){
 // Match the headset replay. The right arm is on -X for an avatar facing +Z.
 // Keep the wrist inside the reach sphere and the elbow outside the head.
 const weight=smooth(s/.42)*smooth((2.15-s)/.42)
 const a=2*Math.PI*clamp((s-.42)/1.31),k=4*Rep[40]
 const wrist=[-.018-.16*Math.cos(a),.346+.16*Math.sin(a),.22]
 const end=solveLimb(tmp,k,rightArm,forearm,wrist,[-1,-.25,.2],.9,1.25)
 aimBone(tmp,k+8,palm,[.8*end[0],end[1],.8*end[2]],1.25)
 for(let i=4*Rep[12];i<k;i+=4)mixQ(q,i,clips.idle,i,weight,q,i)
 for(let i=k;i<=k+8;i+=4)mixQ(q,i,tmp,i,weight,q,i)
}
function followPose(q,phase,walk){
 // Retain the walk clip's counter-swing and torso. Each foot stays on the
 // ground for half a cycle, moving back by the same distance the NPC travels.
 const dip=walk*(.008+.036*Math.cos(2*Math.PI*phase)**2)
 q[stride-1]=-dip
 for(const {slot:k,hip,foot,thigh,shin,pole} of legs){
  const u=(phase+(hip[0]<0 ? .5 : 0))%1,swing=clamp(2*u-1)
  const lift=Math.sin(Math.PI*swing)**2
  const d=boneDiff(foot,hip)
  d[1]+=dip+.085*walk*lift
  d[2]=lerp(d[2],1.076*(.25-u+smooth(swing)),walk)
  solveLimb(q,k,thigh,shin,d,pole,0)
  // Fade the toe pitch with the lift so the sole cannot roll through the floor.
  mixQ(clips.idle,k+8,q,k+8,lift,q,k+8)
 }
}
function lateralPose(q,g,blend){
 // The lowest sole vertex is 2.63 mm below Y=0 in the source skin.
 q[stride-1]+=.00265
 const laneX=g.laneX??g.npcX
 if(!g.sideStep&&!laneX)return
 // Sample a single path backwards for the return. An interrupted return can
 // reverse at 1-u without changing either foot's current contact or pose.
 const step=g.sideStep,end=step?(step.to||step.from):laneX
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
  const d=boneDiff(boneYaw(foot,yaw),boneYaw(hip,g.npcYaw))
  d[0]+=anchor*end-laneX;d[1]+=lift+dip
  solveLimb(q,k,thigh,shin,d,boneYaw(pole,yaw),yaw)
  q[k+8]=q[k+10]=0;q[k+9]=Math.sin(yaw/2);q[k+11]=Math.cos(yaw/2)
 }
}
class Avatar{
 constructor(){
  this.pose=new Float64Array(stride);this.tmp=new Float64Array(stride);this.skin=new Float64Array(12*DATA.mobile.length)
  this.joints=new Float64Array(N*3);this.vertices=new Float32Array(V.length)
 }
 updateNPC(g){this.update(g.t,g.act,g.npcPhase||0,g.npcWalk||0,g.look,g.attention,g)}
 update(t,act,phase,walk,look=0,attention=0,npc=null,jointsOnly=false){
  const q=this.pose,m=this.skin,p=this.joints,o=this.vertices
  q.set(clips.idle)
  const layer=(id,at,w)=>{
   sample(id,at,this.tmp)
   for(let i=0;i<stride-1;i+=4)mixQ(q,i,this.tmp,i,w,q,i)
   q[stride-1]=lerp(q[stride-1],this.tmp[stride-1],w)
  }
  if(walk>.001){
   layer('walk',phase,walk)
   if(npc)followPose(q,phase,walk)
  }
  let blend=0
  if(act?.event==='rally'){
   rallyPose(q,this.tmp,(t-act.t)*2.15/(act.duration??2.15))
  }else if(act){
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
  const heading=npc?.heading||0
  if(heading)for(let k=0;k<stride-1;k+=4)mulAxis(q,k,1,heading)
  for(let i=0;i<N;i++){
   let b=B[i],pi=DATA.parents[i],k=Rep[i],l=i*3
   if(pi<0){p.set(heading?boneYaw(b,heading):b);p[1]+=q[stride-1]}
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
  if(jointsOnly)return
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

// The desktop button animates the player. Test the resulting wrist path with
// the same loop detector as WebXR, independently of screen refresh rate.
function sampleSignal(g){
 const {actor,samples}=g.signalSource
 actor.update(g.t,g.guest,g.phase,g.walk,0,0,null,true)
 const p=actor.joints
 function wrist(j){return [p[18]-p[j*3],p[j*3+1]-p[19],p[j*3+2]-p[20]]}
 samples.push({t:g.t,a:wrist(14),b:wrist(42)})
 return rallyLoop(samples)
}
