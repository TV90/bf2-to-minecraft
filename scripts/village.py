"""Build walkable village shells from each BF2 roof footprint and native furnishings at 1.4 scale."""
from functools import lru_cache
import re
import numpy as np
from scipy import ndimage as ndi
from blocks import sid,names
import geometry as geo

DIR=((0,-1,'north'),(1,0,'east'),(0,1,'south'),(-1,0,'west'))
SMALL={'lrg_trash_dumpster','marketstand_1','parkbench','parkbench1','chair01_dest','cafechair_dest','cart_dest','bus_stop','ch_phone_booth','ch_gas_pumps','flower_pot','cone_dest','sign_yieldright_dest','sign_streetcrossing_dest','roadmarker_dest'}
def house(k):return k.startswith(('ch_house_','ch_farm_')) and not k.endswith('_signs')
def slab(mat,top=False):return mat+'_slab[type='+('top' if top else 'bottom')+',waterlogged=false]'
def stair(mat,d):return mat+'_stairs[facing='+d+',half=bottom,shape=straight,waterlogged=false]'
def pane(horizontal):
    return 'gray_stained_glass_pane[east='+str(horizontal).lower()+',north='+str(not horizontal).lower()+',south='+str(not horizontal).lower()+',waterlogged=false,west='+str(horizontal).lower()+']'
def groups(values):
    indices=np.flatnonzero(values)
    return np.split(indices,np.flatnonzero(np.diff(indices)>1)+1) if len(indices) else []
def outside_facades(mask):
    for dx,dz,face in DIR:
        adjacent=np.roll(mask,(-dz,-dx),(0,1))
        boundary=mask&~adjacent
        for line in range(mask.shape[0] if dz else mask.shape[1]):
            for run in groups(boundary[line,:] if dz else boundary[:,line]):
                points=[(int(p),line) if dz else (line,int(p)) for p in run]
                yield dx,dz,face,points
def largest(mask):
    labels,n=ndi.label(mask)
    if not n:raise ValueError('Empty building footprint')
    count=np.bincount(labels.ravel());count[0]=0
    return labels==count.argmax()
def fit_plaque(blocks,floor,target,long_x):
    # A continuous, wall-mounted timber shop fascia. Search only solid exposed wall faces;
    # open windows, entrances and roof overhangs must never be used as mounting points.
    occupied={tuple(map(int,row[:3])):names[int(row[3])].split('[')[0] for row in blocks}
    choices=[]
    for y in (floor+4,floor+3,floor+5):
        for dx,dz,face in DIR:
            tangent=(-dz,dx)
            panels=set()
            for (x,h,z),mat in occupied.items():
                if h!=y or mat not in ('white_terracotta','terracotta','dark_oak_planks','stripped_dark_oak_log','smooth_stone'):continue
                if (x+dx,y,z+dz) not in occupied and (x+dx*2,y,z+dz*2) not in occupied:
                    panels.add((x+dx,z+dz))
            for x,z in panels:
                if (x-tangent[0],z-tangent[1]) in panels:continue
                line=[];p=(x,z)
                while p in panels:
                    line.append(p);p=(p[0]+tangent[0],p[1]+tangent[1])
                for width in range(min(5,len(line)),1,-1):
                    for j in range(len(line)-width+1):
                        strip=line[j:j+width];dist=np.linalg.norm(np.mean(strip,axis=0)-target)
                        score=dist+3*(bool(dz)!=long_x)+(5-width)*1.5+abs(y-floor-4)
                        choices.append((score,y,face,strip))
    if not choices:return []
    _,y,face,strip=min(choices,key=lambda v:v[0])
    return [(x,y,z,sid(('dark_oak' if j in (0,len(strip)-1) else 'crimson')+'_trapdoor[facing='+face+',half=top,open=true,powered=false,waterlogged=false]')) for j,(x,z) in enumerate(strip)]

class Form:
    def __init__(self):self.cells={}
    def put(self,x,y,z,state):
        p=(int(x),int(y),int(z))
        if state=='air':self.cells.pop(p,None)
        else:self.cells[p]=sid(state)
    def box(self,x,y,z,X,Y,Z,state):
        for ix in range(int(x),int(X)+1):
            for iz in range(int(z),int(Z)+1):
                for iy in range(int(y),int(Y)+1):self.put(ix,iy,iz,state)
    def block(self,axis,a,b,h,wall):
        self.put(int(a) if axis else int(b),h,int(b) if axis else int(a),wall)
    def finish(self,offset,meta):
        xyz=np.array(list(self.cells),int);lo=xyz.min(0);hi=xyz.max(0);w,h,l=hi-lo+1;v=np.zeros((h,l,w),'u2')
        x,y,z=(xyz-lo).T;v[y,z,x]=np.fromiter(self.cells.values(),'u2')
        palette,idx=np.unique(v,return_inverse=True)
        return idx.reshape(v.shape),[names[i] for i in palette],{'low':(lo+offset).tolist(),'anchor':[0,0,0],'yaw':0},meta
@lru_cache(None)
def design(k):
    if k in SMALL:return small(k)
    low,v=geo.voxel(k,{},(np.diag([1.4,1.4,-1.4]),np.zeros(3)))
    # Project upper shells, join gaps caused by transparent roof materials, and retain L-shaped additions.
    v=np.pad(v,((0,0),(3,3),(3,3)));low=low-[3,0,3]
    h,l,w=v.shape;built=v!=0
    roof=largest(ndi.binary_fill_holes(ndi.binary_closing(built[max(2,h//2):].any(0),iterations=1)))
    walls=largest(ndi.binary_fill_holes(ndi.binary_erosion(roof,structure=np.ones((3,3),bool))))
    if walls.sum()<26:walls=largest(ndi.binary_fill_holes(roof))
    zz,xx=np.nonzero(walls);bottom=max(0,min(h-5,int(np.percentile(np.argmax(built[:,zz,xx],axis=0),23))))
    # Reconstruct real roof pitch and annex height from the highest occupied sample, without texture speckle.
    top=np.where(built.any(0),h-1-np.argmax(built[::-1],axis=0),0)
    near=ndi.distance_transform_edt(~(top>0),return_distances=False,return_indices=True)
    top=ndi.median_filter(top[tuple(near)],size=3)
    modern='modern' in k;farm=k.startswith('ch_farm')
    roof_h=np.maximum(top-bottom,5 if not modern else 7)
    roofmat='stone_brick' if farm else 'deepslate_tile'
    # Remove isolated roof spikes from the source raster. A run of adjacent pitched tiles
    # rises one block per step; genuine taller sections retain their ridge above the run.
    cap=np.where(roof,roof_h,320)
    while True:
        smooth=np.minimum(cap,ndi.minimum_filter(cap,footprint=np.array([[0,1,0],[1,1,1],[0,1,0]]),mode='constant',cval=320)+1)
        if np.array_equal(cap[roof],smooth[roof]):break
        cap[roof]=smooth[roof]
    roof_h[roof]=cap[roof]
    wallmat='white_terracotta' if not farm else 'terracotta'
    foundation='stone_bricks';wood='stripped_dark_oak_log[axis=y]';f=Form()
    axis_long_x=(xx.max()-xx.min())>=(zz.max()-zz.min())
    facade=list(outside_facades(walls));options=[]
    for dx,dz,face,run in facade:
        if len(run)<5:continue
        for j in range(1,len(run)-2):
            x,z=run[j];X,Z=run[j+1]
            if not all(walls[z-i*dz,x-i*dx] and walls[Z-i*dz,X-i*dx] for i in (1,2)):continue
            # Prefer a real source opening in the lower wall, away from corners.
            occlusion=built[bottom+1:bottom+4,[z,Z],[x,X]].sum()
            score=min(len(run),14)*.65-occlusion*1.7+min(j,len(run)-2-j)*.36
            options.append((score,dx,dz,face,run[j:j+2]))
    if not options:raise ValueError(('No walkable facade',k))
    _,dx,dz,front,doors=max(options,key=lambda e:e[0]);D=set(doors)
    exterior=walls&~ndi.binary_erosion(walls,np.ones((3,3),bool))
    for z,x in zip(zz,xx):f.put(x,0,z,'spruce_planks' if not farm else 'packed_mud')
    for ox,oz,face,run in facade:
        for j,(x,z) in enumerate(run):
            tip=int(roof_h[z,x]);post=(j in (0,len(run)-1))
            f.put(x,0,z,foundation)
            for y in range(1,tip):
                val=foundation if y==1 else wallmat
                if post and not modern and y>=2:val=wood
                if y==tip-1:val='dark_oak_planks' if not modern else 'smooth_stone'
                f.put(x,y,z,val)
            # Three-light or two-light windows set into the wall, with projecting stone sills.
            if len(run)>=5 and 0<j<len(run)-1 and (j-1)%6 in (1,2,3) and (x,z) not in D:
                for y in ([2,3,7,8] if modern and tip>=11 else [2,3]):
                    if y<tip-1:f.put(x,y,z,pane(bool(oz)))
                f.put(x+ox,1,z+oz,slab('polished_andesite',True))
    for z,x in zip(*np.nonzero(roof)):
        y=int(roof_h[z,x])
        f.put(x,y-1,z,'polished_andesite' if modern else 'spruce_planks')
        if modern:f.put(x,y,z,slab('smooth_stone'))
        else:
            neighbours=[(int(roof_h[z+vz,x+vx])-y,d) for vx,vz,d in DIR if roof[z+vz,x+vx]]
            inc,face=max(neighbours,default=(0,'north'))
            if inc>0:f.put(x,y,z,stair(roofmat,face))
            else:f.put(x,y,z,slab(roofmat))
    # Tie posts and beams across the ceiling; maintain clear headroom beneath them.
    interior=walls&~exterior
    if interior.any():
        for z,x in zip(*np.nonzero(interior)):
            if (z if not axis_long_x else x)%6==0 and roof_h[z,x]>5:
                f.put(x,int(roof_h[z,x])-2,z,'stripped_spruce_log[axis='+('x' if not axis_long_x else 'z')+']')
    for x,z in doors:
        for y in (1,2,3):f.put(x,y,z,'air')
        for i in (1,2):f.put(x+dx*i,0,z+dz*i,'polished_andesite')
        f.put(x,4,z,'stripped_dark_oak_log[axis='+('x' if dz else 'z')+']')
    # Covered entrance, timber end posts and a lantern beside the passage.
    lateral=(1,0) if dz else (0,1);lx,lz=lateral
    x,z=doors[0]
    for u in range(-1,3):
        for i in (1,2):f.put(x+lx*u+dx*i,4,z+lz*u+dz*i,slab('stone_brick' if farm else 'polished_deepslate',True))
    for u in (-1,2):
        px=x+lx*u+2*dx;pz=z+lz*u+2*dz
        for y in range(1,5):f.put(px,y,pz,'spruce_fence' if y<4 else 'spruce_planks')
    f.put(x-lx+dx,3,z-lz+dz,'lantern[hanging=true,waterlogged=false]')
    # Keep a direct route from the threshold to the room center. Furnish the back and sides.
    inside=np.argwhere(interior)
    axis_distance=ndi.distance_transform_edt(walls)
    iz,ix=np.unravel_index(axis_distance.argmax(),walls.shape)
    busy=set()
    for off in (0,1):
        px,pz=doors[off]
        for i in range(0,4):busy.add((px-dx*i,pz-dz*i))
    for fdir in (1,-1):
        arrangement=sorted(((int(x),int(z)) for z,x in inside if (x,z) not in busy and axis_distance[z,x]<=2.25),key=lambda p:((p[0]-doors[0][0])**2+(p[1]-doors[0][1])**2,fdir*p[0]),reverse=True)
        if not arrangement:continue
        px,pz=arrangement[0]
        if fdir==1:
            f.put(px,1,pz,'bricks');f.put(px,2,pz,'smoker[facing=north,lit=false]')
            for vdir,zdir,_ in DIR:
                if (px+vdir,pz+zdir) in arrangement:
                    f.put(px+vdir,1,pz+zdir,'crafting_table');break
        else:f.put(px,1,pz,'bookshelf')
        busy.update((px+ax,pz+az) for ax in range(-3,4) for az in range(-3,4))
    # A half-room upstairs in modern houses, reached by an eight-block-long straight stairwell.
    upstairs=False
    if modern and roof_h[iz,ix]>=9:
        inward=np.argwhere(interior)
        for az,ax in inward:
            for vx,vz,d in DIR:
                route=[(int(ax+i*vx),int(az+i*vz)) for i in range(7)]
                if not all(0<=p[1]<l and 0<=p[0]<w and interior[p[1],p[0]] and p not in busy and roof_h[p[1],p[0]]>=9 for p in route):continue
                for pz,px in inward:
                    if abs(px-ax)+abs(pz-az)>3 and (px,pz) not in route:f.put(px,5,pz,'spruce_planks')
                for i,(px,pz) in enumerate(route[:5]):f.put(px,i+1,pz,stair('spruce',d))
                for px,pz in route[5:]:f.put(px,5,pz,'spruce_planks')
                upstairs=True;break
            if upstairs:break
    if (ix,int(roof_h[iz,ix])-2,iz) not in f.cells:
        f.put(ix,int(roof_h[iz,ix])-2,iz,'chain[axis=y,waterlogged=false]')
    f.put(ix,int(roof_h[iz,ix])-3,iz,'lantern[hanging=true,waterlogged=false]')
    mid=np.array([ix,0,iz])+low+[0,bottom,0]
    thresholds=[(np.array([x,0,z])+low+[0,bottom,0]).tolist() for x,z in doors]
    meta={'inside':mid.tolist(),'doors':thresholds,'normal':[dx,dz],'upstairs':upstairs}
    return f.finish(low+[0,bottom,0],meta)


def small(k):
    f=Form();a=np.vstack([v[:,:3] for v,_,_,_ in geo.template(k)])
    base=np.array([round((a[:,0].min()+a[:,0].max())*.7),int(np.floor(a[:,1].min()*1.4)),round(-(a[:,2].min()+a[:,2].max())*.7)])
    if k=='lrg_trash_dumpster':
        span=np.ptp(a[:,[0,2]],axis=0)
        rx,rz=np.maximum(1,np.rint(span*.7-.48).astype(int))
        for x in range(-rx,rx+1):
            for z in range(-rz,rz+1):
                f.put(x,0,z,'polished_blackstone' if abs(x)==rx and abs(z)==rz else 'gray_concrete')
                if abs(x)==rx or abs(z)==rz:
                    f.put(x,1,z,'green_terracotta');f.put(x,2,z,'waxed_oxidized_cut_copper_slab[type=bottom,waterlogged=false]')
                elif z>=0:f.put(x,2,z,'dark_oak_trapdoor[facing=north,half=bottom,open=false,powered=false,waterlogged=false]')
    elif k=='marketstand_1':
        for x in (-2,2):
            for z in (-3,3):
                f.box(x,0,z,x,3,z,'stripped_spruce_log[axis=y]')
        for x in range(-2,3):
            for z in range(-3,4):f.put(x,4+(x==0),z,'red_terracotta' if (z+3)//2%2 else 'white_terracotta')
        f.box(-2,1,-2,-2,1,2,'spruce_planks')
        f.put(-2,2,-1,'melon');f.put(-2,2,1,'pumpkin');f.put(2,1,2,'composter[level=2]')
    elif k in ('parkbench','parkbench1','chair01_dest','cafechair_dest'):
        half=1 if k.startswith('parkbench') else 0
        for x in range(-half,half+1):
            f.put(x,0,0,stair('spruce' if 'cafe' not in k else 'dark_oak','north'))
        if half:
            for x in (-half,half):f.put(x,1,0,'spruce_trapdoor[facing=north,half=bottom,open=true,powered=false,waterlogged=false]')
    elif k=='bus_stop':
        f.box(-1,0,-3,1,0,3,'smooth_stone')
        for z in (-3,3):f.box(1,1,z,1,4,z,'polished_andesite')
        f.box(1,2,-2,1,3,2,pane(False));f.box(-1,5,-3,1,5,3,slab('stone_brick'))
        f.box(0,1,-1,0,1,1,stair('spruce','east'));f.put(1,3,2,'cartography_table')
    elif k=='ch_phone_booth':
        f.box(-1,0,-1,0,0,0,'stone_bricks')
        f.box(-1,1,-1,-1,3,-1,'red_terracotta');f.box(0,1,-1,0,3,-1,pane(True));f.box(-1,1,0,-1,3,0,pane(False))
        f.box(-1,4,-1,0,4,0,slab('cut_sandstone'));f.put(-1,2,0,'chiseled_polished_blackstone')
    elif k=='cart_dest':
        f.box(-1,1,-1,1,1,0,'spruce_planks')
        for x in (-1,1):f.put(x,0,0,'polished_blackstone');f.put(x,1,1,'spruce_fence')
        f.put(0,2,-1,'composter[level=1]')
    elif k=='ch_gas_pumps':
        length=max(3,round((a[:,2].max()-a[:,2].min())*.7));f.box(-1,0,-length,1,0,length,'polished_andesite')
        for z in (-length+2,0,length-2):
            f.put(0,1,z,'red_concrete');f.put(0,2,z,'white_concrete');f.put(0,3,z,'observer[facing=east,powered=false]')
            f.put(1,2,z,'stone_button[face=wall,facing=east,powered=false]')
    elif k=='flower_pot':
        f.box(-1,0,0,1,0,0,'bricks');f.put(-1,1,0,'potted_fern');f.put(1,1,0,'potted_poppy')
    elif k=='cone_dest':
        f.put(0,0,0,slab('red_sandstone'));f.put(0,1,0,'red_sandstone_wall[east=none,north=none,south=none,up=true,waterlogged=false,west=none]')
    else:
        f.put(0,0,0,'polished_andesite');f.box(0,1,0,0,2,0,'andesite_wall[east=none,north=none,south=none,up=true,waterlogged=false,west=none]')
        f.put(0,3,0,'white_concrete' if k=='roadmarker_dest' else 'yellow_terracotta' if 'street' in k else 'red_terracotta')
    return f.finish(base,{})
