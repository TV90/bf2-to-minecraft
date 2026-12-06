"""Find unobstructed, ground-level review angles from blocks actually installed in the save."""
import math
from functools import lru_cache
import numpy as np
from fieldchecks import reader

AIR={'air','cave_air','void_air','grass','tall_grass','fern','large_fern','dandelion','poppy'}

def refine(world,plan):
    _,state=reader(world)
    cameras={s['name']:s.copy() for s in plan['cameras']};scored={}
    objects=plan['objects']
    @lru_cache(30000)
    def surface(x,z,y):
        for h in range(min(y+11,319),max(y-20,-65),-1):
            block=state(x,h,z)
            if block in AIR:continue
            if block.endswith(('_leaves','_log')):return None
            return None if block in {'water','lava'} else h
        return None
    def visit(name,target,radius,angles,height,spread=1,bonus=0):
        if name not in cameras:return
        tx,ty,tz=target
        for deg in angles:
            angle=math.radians(deg);dx,dz=math.cos(angle),math.sin(angle);ex,ez=tx+dx*radius,tz+dz*radius
            ground=surface(math.floor(ex),math.floor(ez),math.floor(ty))
            if ground is None or abs(ground-(ty-2))>10:continue
            ey=max(ground+height,ty+height*.25)
            if any(state(math.floor(ex+sx),math.floor(ey+sy),math.floor(ez+sz)) not in AIR for sx,sy,sz in ((0,0,0),(.35,0,0),(-.35,0,0),(0,0,.35),(0,0,-.35),(0,1,0))):continue
            visible=0
            for shift,up in ((0,0),(-spread,0),(spread,0),(0,1.2),(0,-.9)):
                gx=tx+dz*shift;gz=tz-dx*shift;gy=ty+up
                for frac in np.linspace(.04,.88,max(10,round(radius))):
                    if state(math.floor(ex+(gx-ex)*frac),math.floor(ey+(gy-ey)*frac),math.floor(ez+(gz-ez)*frac)) not in AIR:break
                else:visible+=1
            score=visible*10+bonus-.07*abs(ey-ty-height*.5)
            if score>scored.get(name,-1):
                scored[name]=score
                cameras[name]=dict(name=name,eye=[round(ex,2),round(ey,2),round(ez,2)],look=[round(float(v),2) for v in target])
    for r in objects:
        k=r['name'];x0,y0,z0,x1,y1,z1=r['bounds']
        if 'entry' in r and k in ('ch_house_01','ch_farm_03_v4'):
            ex,y,ez=r['entry'];dx,dz=r['normal'];angle=math.degrees(math.atan2(dz,dx))
            label='08-courtyard' if k=='ch_house_01' else '09-farmyard'
            pos=(ex+.5,y+1.9,ez+.5)
            visit(label,pos,10.5 if label.startswith('08') else 13.5,[angle+a for a in (35,-35,26,-26,46,-46)],4.3,2)
        if k in ('wirefence_24m','wirefence_12m','wirefence_6m') and r.get('groundSamples'):
            feet=np.array(r['groundSamples']);xz=feet[:,[0,2]];spread=np.ptp(feet[:,1]);center=xz.mean(0)
            x,y,z=feet[np.argmin(np.linalg.norm(xz-center,axis=1))]
            vx,vz=xz[np.argmax(np.linalg.norm(xz-xz[0],axis=1))]-xz[0]
            if vx==vz==0:continue
            a=math.degrees(math.atan2(vz,vx))
            # Prefer slopes and a slightly oblique view showing both the mesh and several feet.
            visit('11-hillside-fence',(x+.5,y+1.35,z+.5),8.2,[a+d for d in (62,-62,119,-119,85,-85)],3,1.7,min(float(spread),4)*.25)
        if k in ('train_engine','marketstand_1'):
            name='03-rail' if k=='train_engine' else '12-market'
            axis=0 if x1-x0>=z1-z0 else 90;cx=(x0+x1+1)/2;cz=(z0+z1+1)/2
            radius=max(8.2,.78*max(x1-x0+1,z1-z0+1))
            for delta in (62,118,-62,-118,84,-84):
                theta=math.radians(axis+delta)
                near=.5*(min(x1-x0,z1-z0)+1)
                pos=(cx+math.cos(theta)*near,y0+.37*(y1-y0+1),cz+math.sin(theta)*near)
                visit(name,pos,radius,[axis+delta],4 if k=='train_engine' else 2.8,1.4)
    if '13-green-woodland' in cameras:
        sx,sy,sz=plan['spawn'];patch=[]
        for x in range(sx-80,sx+81,7):
            for z in range(sz-80,sz+81,7):
                for y in range(sy+33,sy-25,-2):
                    cell=state(x,y,z)
                    if cell in AIR:continue
                    if cell.endswith('_leaves'):patch.append((x,y,z))
                    break
        for x,y,z in patch[::max(1,len(patch)//24)]:
            visit('13-green-woodland',(x+.5,y-3,z+.5),21,range(0,360,35),4.3,2.5)
    return list(cameras.values())
