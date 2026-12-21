"""Prepare the SOMA77 skin at startup from its pinned upstream NPZ."""
import json,hashlib,base64
import numpy as np

def b64(x,dtype):
    return base64.b64encode(np.asarray(x,dtype=dtype).tobytes()).decode('ascii')

def build(skin):
    s=np.load(skin,allow_pickle=False)
    names=s['rig_joint_names'].tolist()
    par=np.r_[-1,s['rig_joint_connections'][:,0]]
    assert len(names)==len(par)==77 and np.array_equal(s['rig_joint_connections'][:,1],np.arange(1,77)) and all(i>p for i,p in enumerate(par))
    b=s['bind_rig_transform'][:,:3,3].astype(float)
    v=s['bind_vertices'];faces=s['faces'];inds=s['lbs_indices'];w=s['lbs_weights']
    assert np.allclose(w.sum(axis=-1),1)
    # Binding-space rotations. The local rest angles are contained in the bind vertices and offsets.
    mobile=[0,1,2,3,4,6,12,13,14,40,41,42,67,68,69,72,73,74]
    rep=[]
    for j in range(77):rep.append(mobile.index(j) if j in mobile else rep[par[j]])
    ix=np.arange(len(v));major=inds[ix,w.argmax(axis=1)]
    x,y,z=v.T
    materials=np.full(len(v),1)
    materials[y<1.012]=2
    materials[(y<.135)|(major>=69)&(major<=71)|(major>=74)]=3
    materials[(y>1.506)|np.isin(major,[6,7,8,9,10])]=4
    materials[(y>1.47)&(y<1.55)]=3
    materials[(y>1.695)|((y>1.57)&(z<-.018))]=3
    materials[(major>=14)&(major<39)|(major>=42)&(major<67)]=3
    materials[(y>1.005)&(y<1.055)]=3
    materials[(abs(x)<.014)&(y>1.05)&(y<1.49)&(z>0)]=3
    materials[(y>1.35+.23*abs(x))&(y<1.39+.23*abs(x))&(abs(x)<.18)]=5
    materials[(y>1.19)&(y<1.24)&(abs(x)>.19)]=5
    materials[(y>1.585)&(y<1.645)&(z>.019)]=6
    materials[(y>.145)&(y<.18)]=5
    weights=np.rint(w*65535).astype(int);weights[ix,w.argmax(1)]+=65535-weights.sum(1)
    return dict(names=names,parents=par.tolist(),mobile=mobile,rep=rep,bind=b.tolist(),vertices=b64(v,"<f4"),faces=b64(faces,"<u2"),indices=b64(inds,"u1"),weights=b64(weights,"<u2"),materials=b64(materials,"u1"))

def page(root):
    from runtime_motion import LABELS
    web=root/'web'
    app=root/'app'
    for item in json.loads((app/'lock.json').read_text())['graphics']:
        path=app/'scene'/item['filename']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
            raise RuntimeError('角色资产校验失败 '+item['filename'])
    data=build(app/'scene/skin_standard.npz')
    data.update(clips=json.loads((web/'player.json').read_text()),labels=LABELS,scenes=json.loads((app/'scenes.json').read_text()))
    code=['const SOMA_TOKEN="",LIVE=!!SOMA_TOKEN','const DATA='+json.dumps(data,ensure_ascii=False,separators=(',',':'))]
    for name in ('compat','encounter','rig','render','tracking','vr','live','client'):
        code.append((web/(name+'.js')).read_text(encoding='utf8'))
    return (web/'layout.html').read_text(encoding='utf8').replace('/*BUILD*/','\n;\n'.join(code)).encode()
