"""Site-specific pine, oak and understorey shapes using vanilla Minecraft blocks."""
from functools import lru_cache
import math
import numpy as np
from blocks import sid
IDS={key:sid(state) for key,state in {
    'oak_leaves':'oak_leaves[persistent=true,distance=1,waterlogged=false]',
    'spruce_leaves':'spruce_leaves[persistent=true,distance=1,waterlogged=false]',
    **{wood+suffix:wood+'[axis='+axis+']' for wood in ('spruce_log','oak_log') for suffix,axis in (('','y'),('_x','x'),('_z','z'))}
}.items()}


@lru_cache(maxsize=None)
def structure(species,height,variant):
    rng=np.random.default_rng(4109+17*height+variant+{'black':1000,'red':2000,'oak':3000,'bush':4000}[species])
    blocks={}
    wood='oak_log' if species in ('oak','bush') else 'spruce_log'
    leaf=IDS['oak_leaves' if species in ('oak','bush') else 'spruce_leaves']
    def log(x,y,z,axis=''):
        blocks[(x,y,z)]=IDS[wood+axis]
    def pad(x,y,z,r):
        for dx in range(-r,r+1):
            for dz in range(-r,r+1):
                norm=dx*dx+dz*dz
                if norm<=r*r+.6 and (norm<r*r-.5 or rng.random()>.18):
                    blocks.setdefault((x+dx,y,z+dz),leaf)
        blocks.setdefault((x,y,z),leaf)
    def arm(x,y,z,tx,tz):
        # Step by face-adjacent logs before laying needles over the branch tips.
        while (x,z)!=(tx,tz):
            if abs(tx-x)>abs(tz-z):
                x+=1 if tx>x else -1;log(x,y,z,'_x')
            else:
                z+=1 if tz>z else -1;log(x,y,z,'_z')
    if species=='bush':
        log(0,1,0);pad(0,2,0,1)
        if height==3:
            pad(1,2,0,1);pad(0,3,0,1)
        else:pad(0,1,0,1)
    elif species=='oak':
        for y in range(1,height-1):log(0,y,0)
        for k in range(5):
            a=(k+.18*rng.random())*math.tau/5+variant*.7
            rad=1 if height<7 else 2 if k%3 else 3
            dx,dz=round(rad*math.cos(a)),round(rad*math.sin(a))
            y=max(3,height-4+k%2);arm(0,y,0,dx,dz)
            log(dx,y+1,dz)
            pad(dx,y+1,dz,2);pad(dx,y+2,dz,2);pad(dx,y+3,dz,1)
        pad(0,height-1,0,2);pad(0,height,0,2);pad(0,height+1,0,1)
    else:
        # Coastal pines have a shorter, more asymmetric crown. Inland pines grow taller.
        wind=variant%3-1 if species=='black' else 0
        def center(y):return wind if y>=int(height*.57) else 0
        for y in range(1,height):
            cx=center(y)
            if cx!=center(y-1):log(center(y-1),y,0,'_x')
            log(cx,y,0)
        first=max(4,round(height*(.37 if species=='black' else .32)))
        tiers=max(3,min(6,(height-first)//3+1))
        for i,yy in enumerate(np.linspace(first,height-2,tiers)):
            y=round(yy);cx=center(y)
            f=i/(tiers-1)
            radius=max(1,round((2.5+height*.105)*(1-f*.80)))
            count=5 if i==0 else 4
            for k in range(count):
                a=(k+.14*rng.random())*math.tau/count+.73*i+variant*.86
                r=radius*(.79+.32*rng.random())
                dx,dz=round(r*math.cos(a)),round(r*math.sin(a))
                ex=cx+dx;ez=dz
                tx=cx+round(dx*.68);tz=round(dz*.68)
                arm(cx,y,0,tx,tz)
                pad(tx,y,tz,1)
                pad(ex,y,ez,1 if f>.64 or height<12 else 2)
                if i%2==0 or k%2==0:pad(ex,y+1,ez,1)
                if height>=14 and i<2 and k%2==0:pad(ex,y-1,ez,1)
            pad(cx,y,0,1 if f<.84 else 0)
        cx=center(height-1);pad(cx,height-1,0,1);pad(cx,height,0,1);pad(cx,height+1,0,0)
    items=np.asarray([(*coord,b) for coord,b in blocks.items()],dtype=np.int16)
    return items.T
