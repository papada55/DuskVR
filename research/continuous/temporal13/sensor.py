"""Within-clip motion measurements for a fixed view of a centered standing figure.

Only the 16 history RGB frames enter this function. No learned parameters,
camera metadata, paired examples, wrist coordinates, names or exemplar lookup.
"""
from itertools import combinations
import cv2
import numpy as np

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
LK = dict(winSize=(19,19), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, 0.025))


def _anchor(gray):
    """Robust two-band expansion estimate with a forward-backward error test.

    Bands lie within the standing actor region. The top median also compensates
    for lateral body sway. Motion is relative to the first frame of this clip.
    """
    h,w=gray[0].shape
    ref=gray[0]
    bands=[]
    for lo,hi in ((.14,.42),(.68,.94)):
        mask=np.zeros_like(ref)
        mask[round(h*lo):round(h*hi),round(w*.43):round(w*.57)]=255
        points=cv2.goodFeaturesToTrack(ref,64,.008,3.5,mask=mask,blockSize=5)
        if points is None or len(points)<4:
            return None
        bands.append(points)
    p=np.concatenate(bands,axis=0)
    limits=[slice(0,len(bands[0])),slice(len(bands[0]),None)]
    anchors=[dict(dx=0.,dy=0.,scale=1.,support=[len(b) for b in bands])]
    for frame in gray[1:]:
        to,ok,_=cv2.calcOpticalFlowPyrLK(ref,frame,p,None,**LK)
        back,rev,_=cv2.calcOpticalFlowPyrLK(frame,ref,to,None,**LK)
        valid=(ok[:,0]!=0)&(rev[:,0]!=0)&(np.linalg.norm((p-back)[:,0],axis=1)<=1.5)
        support=[int(valid[ix].sum()) for ix in limits]
        if min(support)<4:
            anchors.append(None)
            continue
        dx,dy,ys=[],[],[]
        for ix in limits:
            v=valid[ix]
            x,y=np.median((to[ix]-p[ix])[v,0,:],axis=0)
            dx.append(float(x));dy.append(float(y))
            ys.append(float(np.median(p[ix][v,0,1])))
        spread=ys[1]-ys[0]
        scale=1+(dy[1]-dy[0])/spread
        if not .6<scale<1.5 or not all(np.isfinite(dx+dy)):
            anchors.append(None)
            continue
        anchors.append(dict(dx=dx[0],dy=dy[0]+(scale-1)*(.26*h-ys[0]),
                            scale=scale,support=support))
    return anchors


def _sweep(track):
    """Strongest alternating three-leg excursion, in fractions of image height.

    No predefined reversal times. Never connect samples across missing support.
    Monotone motion and single out-and-back movements have no three-leg score.
    A measurement is unknown when no run contains four supported frames.
    """
    best=None
    run=[]
    for point in track+[None]:
        if point is not None:
            run.append(point)
            continue
        if len(run)>=4:
            best=max(0.,best or 0.)
            for a,b,c,d in combinations(run,4):
                i,j,k=b-a,c-b,d-c
                if i*j<0 and j*k<0:
                    best=max(best,min(abs(i),abs(j),abs(k)))
        run=[]
    return best


def _lateral(change,anchor,sign):
    h,w=change.shape
    cx=.5*w+anchor['dx']
    cy=.26*h+anchor['dy']
    length=anchor['scale']*h
    # Soft background subtraction. No skin, clothing or scene color template.
    start=max(0,round(cy-.2*length));end=min(h,round(cy+.074*length))
    x=sign*(np.arange(w)-cx)
    weight=change[start:end].sum(0,dtype=np.float64)
    weight[(x<.068*length)|(x>.385*length)]=0
    accum=np.cumsum(weight[::sign])
    if accum[-1]<.00045*length**2:
        return None
    i=int(np.searchsorted(accum,.72*accum[-1]))
    return float(x[::sign][i]/length)


def observe(rgb):
    if not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or rgb.shape!=(16,384,384,3):
        raise ValueError('Expected a 16-frame 384-by-384 RGB history')
    gray=[cv2.cvtColor(r,cv2.COLOR_RGB2GRAY) for r in rgb]
    tr=_anchor(gray)
    if tr is None:tr=[None]*16
    scales=[e['scale']-1 if e is not None else None for e in tr]
    tail=[s for s in scales[-3:] if s is not None]
    # Signed change of apparent body size. It is not a metric depth estimate.
    out=dict(scale_change=float(np.median(tail)) if len(tail)>=2 else None,anchors=tr)
    raw=dict(dx=0.,dy=0.,scale=1.)
    basis=[]
    for frame in rgb:
        delta=cv2.absdiff(frame,rgb[0])
        high=cv2.max(cv2.max(delta[:,:,0],delta[:,:,1]),delta[:,:,2])
        mass=np.clip((cv2.medianBlur(high,3).astype(np.float32)-14)/64,0.,1.)
        basis.append(mass)
    for name,sign in (('left',-1),('right',1)):
        corrected=[_lateral(delta,a,sign) if a is not None else None
                   for delta,a in zip(basis,tr)]
        screen=[_lateral(delta,raw,sign) for delta in basis]
        out[name]=dict(sweep=_sweep(corrected),raw_sweep=_sweep(screen),
                       relative=corrected,screen=screen)
    return out
