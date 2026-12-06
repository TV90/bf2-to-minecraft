"""Independently validate the hollow terrain against the frozen, pre-export surface."""
from collections import Counter
import numpy as np
from scipy.ndimage import minimum_filter
from fieldchecks import AIR,reader

def inspect(world,start,h,top,names,objects):
    if h.shape!=top.shape or len(h)%16 or start%16:raise ValueError('Unaligned terrain')
    chunk,_=reader(world,strict=True)
    x,y,z=objects[:,:3].astype('i4').T
    z-=start;x-=start
    ground=np.minimum(h-5,minimum_filter(h,3))
    np.minimum.at(ground,(z,x),y)
    lower=minimum_filter(ground,5)-2
    exposed=minimum_filter(h,3)
    materials={'air':0,'bedrock':1}
    def code(k):
        k=k.partition('[')[0]
        return 0 if k in AIR else materials.setdefault(k,len(materials))
    expected=np.array([code(k) for k in names],dtype='i2')[top]
    at_grade=y==h[z,x]
    expected[z[at_grade],x[at_grade]]=-1
    interiors={}
    for x0,y0,z0 in objects[objects[:,3]==0,:3].tolist():
        interiors.setdefault((x0//16,z0//16,y0//16),[]).append((y0%16,z0%16,x0%16))
    transitions=Counter()
    bad=Counter()
    examples={}
    def record(k,mask):
        if not mask.any():return
        bad[k]+=int(mask.sum())
        if k not in examples:
            v,r,c=np.argwhere(mask)[0]
            examples[k]=[int(start+xx+c),int(sy*16+v),int(start+zz+r)]
    Y=np.arange(16,dtype='i2')[:,None,None]
    for zz in range(0,len(h),16):
        for xx in range(0,len(h),16):
            s=np.s_[zz:zz+16,xx:xx+16]
            col=chunk((start+xx)//16,(start+zz)//16)
            lo,base,g,ref,edge=lower[s],ground[s],h[s],expected[s],exposed[s]
            for sy in sorted(set(col)|set(range(int(lo.min())//16,int(g.max())//16+1))):
                if sy*16>g.max():continue
                if sy in col:
                    (pal,indices),_=col[sy]
                    lut=np.array([code(k) for k in pal],dtype='i2')
                    v=lut[indices].reshape(16,16,16) if indices is not None else lut[0]
                else:v=0
                yy=Y+sy*16
                record('belowVoid',(yy<lo)&(v!=0))
                record('missingBedrock',(yy>=lo)&(yy<base)&(v!=1))
                record('exposedBedrock',(yy>=edge)&(v==1))
                altered=(yy==g)&(ref>=0)&(v!=ref)
                if altered.any():
                    reverse={i:k for k,i in materials.items()}
                    for i,r,c in np.argwhere(altered):
                        actual=int(v[i,r,c] if np.ndim(v) else v)
                        transitions[reverse[ref[r,c]]+' -> '+reverse[actual]]+=1
                record('surfaceChanged',altered)
                cavity=(yy>=base)&(yy<=g)&(v==0)
                for pt in interiors.get(((start+xx)//16,(start+zz)//16,sy),()):
                    if not cavity[pt] and sy*16+pt[0]<=g[pt[1],pt[2]]:
                        bad['blockedRoom']+=1
                    cavity[pt]=False
                record('unexpectedCavity',cavity)
    return dict(columns=h.size,terrainColumns=int((expected>=0).sum()),chunks=(len(h)//16)**2,
                flatThickness=6,voidCells=int((lower.astype('i8')+64).sum()),
                minimumBedrock=int((ground-lower).min()),deepest=int(lower.min()),
                deviations=dict(bad),materialChanges=dict(transitions),samples=examples)
