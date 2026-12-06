"""Sample source terrain at Minecraft block centers and rasterize compiled roads and textured pads."""
import math,struct,re
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image
from bfdata import mesh,readroad
from blocks import sid, ids as recipes

def road_kind(name):
    if name=='pedestriancrossing' or '_arrow_' in name:return 'marking'
    if 'path' in name or 'trail' in name:return 'path'
    if name.startswith('tarmac_'):return 'asphalt'
    if 'dirt' in name or 'gravel' in name or name.startswith('stoneroad') or name=='oss_road_xpack2':return 'dirt'
    if 'parking' in name:return 'parking'
    return 'asphalt'
def road_width(row, measured):
    con=BF/'objects/roads/splines'/(row['name']+'.con')
    if con.is_file():
        match=re.search(r'(?im)^\s*RoadTemplate\.SetWidth\s+([0-9.]+)',con.read_text('latin1'))
        if match:return float(match.group(1))*SCALE
    return measured*SCALE

def ground_y(altitude):
    raw=SEA+SCALE*(np.asarray(altitude)-layout['sea'])
    hi=np.maximum(raw-155,0);lo=np.maximum(-25-raw,0)
    return raw-hi+hi/(1+peak_k*hi)+lo-lo/(1+.03*lo)
def rgb_dds(path):
    data = path.read_bytes()
    try:
        return np.asarray(Image.open(path).convert("RGB"))
    except (OSError, ValueError):
        h, w = struct.unpack_from("<II", data, 12)
        bits, *masks = struct.unpack_from("<4I", data, 88)
        assert bits == 16 and all(masks)
        px = np.frombuffer(data, "<u2", h*w, 128).reshape(h,w).astype("u4")
        channels = []
        for mask in masks:
            shift = (mask & -mask).bit_length()-1
            channels.append(((px & mask) >> shift) * 255 // (mask >> shift))
        return np.stack(channels,-1).astype("u1")

def get_centerline(row):
    ctr,data,_=readroad((BF/row["mesh"]).read_bytes())
    raw_u,raw_v=data[:,5],data[:,6]
    ends=[]
    for edge in (raw_u.min(),raw_u.max()):
        edge_v=data[np.isclose(raw_u,edge,atol=1e-5)]
        vals,ind=np.unique(edge_v[:,6],return_index=True)
        ends.append((vals,edge_v[ind][:,[0,2]]+ctr[[0,2]]))
    ts=np.unique(np.r_[ends[0][0],ends[1][0]])
    sides=[np.stack([np.interp(ts,vs,points[:,j]) for j in range(2)],axis=1) for vs,points in ends]
    native=(sides[0]+sides[1])*.5
    xy=native*np.array([SCALE,-SCALE])+N/2
    chain=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    ticks=np.linspace(0.,chain[-1],max(2,math.ceil(chain[-1]/2)+1))
    return np.stack([np.interp(ticks,chain,xy[:,j]) for j in range(2)],axis=1),ticks,float(np.median(np.linalg.norm(sides[0]-sides[1],axis=1)))

def pave_road(row,tag):
    kind=road_kind(row['name'])
    pts,chain,measured=get_centerline(row)
    width=road_width(row,measured);half=width/2
    lo=np.maximum(0,np.floor(pts.min(0)-half-2).astype(int))
    hi=np.minimum(N,np.ceil(pts.max(0)+half+2).astype(int))
    x0,z0=lo; x1,z1=hi
    near=np.full((z1-z0,x1-x0),np.inf,np.float32); along=np.zeros_like(near)
    for i,(a,b) in enumerate(zip(pts,pts[1:])):
        dr=b-a
        ln=np.linalg.norm(dr)
        if ln<1e-6:continue
        xmin,zmin=np.maximum(lo,np.floor(np.minimum(a,b)-half-1).astype(int))
        xmax,zmax=np.minimum(hi,np.ceil(np.maximum(a,b)+half+1).astype(int))
        zz,xx=np.ogrid[zmin:zmax,xmin:xmax]
        dx=xx+.5-a[0];dz=zz+.5-a[1]
        t=(dr[0]*dx+dr[1]*dz)/(ln*ln)
        tc=np.clip(t,0,1)
        dist2=(dx-dr[0]*tc)**2+(dz-dr[1]*tc)**2
        window=np.s_[zmin-z0:zmax-z0,xmin-x0:xmax-x0]
        closer=(dist2<near[window])&(dist2<=half*half)
        if i==0:closer &= t>=0
        if i==len(pts)-2:closer &= t<=1
        near[window][closer]=dist2[closer]
        along[window][closer]=chain[i]+tc[closer]*ln
    sl=np.s_[z0:z1,x0:x1]; active=np.isfinite(near)
    distance=np.sqrt(near)
    surface=blocks[sl]
    if kind in ("dirt","path"):
        surface[active]=recipes["coarse_dirt"]
        ruts=active&(np.abs(distance-1.55)<.62)
        if kind=="dirt":surface[ruts]=recipes["packed_mud"]
        surface[active & (distance>half-.75) & (mid[sl]>.56)]=recipes["gravel"]
        surface[active & (distance<.55) & (broad[sl]>.64)]=recipes["grass_block"]
    elif kind=="parking":
        surface[active]=recipes["andesite"]
    else:
        surface[active]=recipes["gray_concrete"]
        surface[active & (distance>half-.70)]=recipes["deepslate"]
        if kind=="asphalt":
            surface[active & (distance<.45) & (along%16<8)]=recipes["yellow_terracotta"]
    cover[sl][active]=tag
    for fraction in (.18,.32,.47,.63,.78):
        i=min(len(pts)-2,max(0,int(fraction*(len(pts)-1))))
        tangent=pts[i+1]-pts[i];tangent/=np.linalg.norm(tangent)
        sample_sections.append(dict(tag=tag,pt=(pts[i]+START).tolist(),normal=[-tangent[1],tangent[0]],expected=width))
    surfaces.append(dict(name=row["name"],tag=tag,kind=kind,width=width,columns=int(active.sum()),length=round(chain[-1],1),center=(pts[len(pts)//2]+START).round().astype(int).tolist()))

def pave_model(row,tag):
    is_junction='intersection' in row['name']
    fname=layout["prefabs"][row["name"]][0]["mesh"]
    attrs,idx,groups=mesh((BF/fname).read_bytes(),fname)
    origin=np.array(row["pos"])[[0,2]]
    yaw=np.radians(row["rot"][0]); c,s=np.cos(yaw),np.sin(yaw)
    pos=attrs[0][:,[0,2]]@np.array([[c,-s],[s,c]])+origin
    pos=pos*np.array([SCALE,-SCALE])+N/2
    flat=float(ground_y(row["pos"][1]))
    for m in groups[0][0]:
        img=rgb_dds(BF/layout["materials"][m["maps"][0]]); ih,iw=img.shape[:2]
        faces=(idx[m["ist"]:m["ist"]+m["ic"]].astype(int)+m["vs"]).reshape(-1,3)
        for f in faces:
            xy=pos[f]; uv=attrs[5][f].astype(float)
            x0,z0=np.maximum(0,np.floor(xy.min(0)).astype(int))
            x1,z1=np.minimum(N,np.ceil(xy.max(0)).astype(int))
            if x0>=x1 or z0>=z1:continue
            e1,e2=xy[1]-xy[0],xy[2]-xy[0];det=e1[0]*e2[1]-e1[1]*e2[0]
            if abs(det)<1.e-8:continue
            zz,xx=np.ogrid[z0:z1,x0:x1]
            dx=xx+.5-xy[0,0]; dz=zz+.5-xy[0,1]
            v=(dx*e2[1]-dz*e2[0])/det; q=(dz*e1[0]-dx*e1[1])/det
            inside=(v>=-1e-7)&(q>=-1e-7)&(v+q<=1+1e-7)
            if not inside.any():continue
            tx=(uv[0,0]+v*(uv[1,0]-uv[0,0])+q*(uv[2,0]-uv[0,0]))*iw
            ty=(uv[0,1]+v*(uv[1,1]-uv[0,1])+q*(uv[2,1]-uv[0,1]))*ih
            color=img[np.floor(ty[inside]).astype(int)%ih,np.floor(tx[inside]).astype(int)%iw].astype(int)
            shade=color.mean(1)
            mat=np.where(shade>209,recipes["white_concrete"],np.where(shade<124,recipes["andesite"],recipes["smooth_stone"])).astype("u1")
            amber=(color[:,0]>163)&(color[:,0]>color[:,2]+62)&(color[:,1]>color[:,2]+25)
            if is_junction:
                mat[:]=recipes["gray_concrete"]
                mat[shade>207]=recipes["white_concrete"]
            mat[amber]=recipes["yellow_terracotta"]
            window=np.s_[z0:z1,x0:x1]
            blocks[window][inside]=mat
            heights[window][inside]=round(flat)
            cover[window][inside]=tag
    count=int((cover==tag).sum())
    assert count, row
    surfaces.append(dict(name=row["name"],tag=tag,columns=count,y=round(flat),
                         x=float(origin[0]*SCALE+CENTER),z=float(-origin[1]*SCALE+CENTER),yaw=row["rot"][0]))


def prepare(ref,data,scale,sea):
    global layout,BF,SCALE,SEA,N,START,CENTER,peak_k,blocks,heights,cover,mid,broad,surfaces,sample_sections
    layout=data;BF=ref/'BF2';SCALE=scale;SEA=sea
    tile=next(t for t in data['terrain'] if t['dx']==t['dz']==0)
    n=tile['n'];spacing,vertical,zspacing=tile['scale']
    if n!=tile['nz'] or spacing!=zspacing:raise ValueError('Rectangular tiles need separate X/Z grid sizing')
    N=16*int((n-1)*spacing*scale/16)
    if N<32 or N>8192:raise ValueError('This single-tile exporter supports 32 to 8192 blocks per side')
    START=-16*(N//32);CENTER=START+N/2
    raw=np.fromfile(BF/tile['src'],'<u2' if tile['bits']==16 else 'u1').reshape(n,n)[::-1].astype('f4')*vertical
    raw_peak=sea+scale*(float(raw.max())-data['sea'])
    excess=max(0,raw_peak-155)
    peak_k=max(.003,1/130-1/excess) if excess else .003
    basis=(np.arange(N,dtype='f4')+.5-N/2)/(scale*spacing)+(n-1)/2
    x,z=np.meshgrid(basis,basis);alt=cv2.remap(raw,x,z,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    heights=ground_y(alt).astype('f4');wet=alt<data['sea']
    heights[wet]=np.minimum(heights[wet],sea-.55);heights[~wet]=np.maximum(heights[~wet],sea)
    rng=np.random.default_rng(7429)
    def field(spacing):
        cells=math.ceil(N/spacing)+1
        return cv2.resize(rng.random((cells,cells),dtype='f4'),(N,N),interpolation=cv2.INTER_CUBIC)
    mid=field(9);broad=field(57)
    lvl=BF/'levels'/data['level']
    for name in ('grass_block','coarse_dirt','gravel','packed_mud','deepslate','tuff','sand','clay','dirt','water[level=0]','bedrock','smooth_basalt','stone','polished_blackstone_slab[type=bottom,waterlogged=false]','polished_deepslate_slab[type=bottom,waterlogged=false]'):sid(name)
    def terrain_id(name):
        for typ,state in [('rock','stone'),('grass','grass_block'),('gravel','gravel'),('tarmac','gray_concrete'),('asphalt','gray_concrete'),('mud','packed_mud'),('dirt','coarse_dirt'),('sand','sand'),('beach','sand'),('earth','coarse_dirt')]:
            if typ in name.rsplit('/',1)[-1]:return sid(state)
        return sid('grass_block')
    maps=list((lvl/'detailmaps').glob('*.dds'));rx=re.compile(r'tx(\d+)x(\d+)_(\d+)',re.I)
    tiles=[(p,tuple(map(int,rx.fullmatch(p.stem).groups()))) for p in maps if rx.fullmatch(p.stem)]
    number=round((n-1)/128) if not tiles else 1+max(max(i,j) for _,(i,j,_) in tiles)
    patch=128;weight=np.zeros((number*patch,number*patch,len(data['layers'])),np.uint8)
    for p,(i,j,layer) in tiles:
        ch0=3*(layer-1);amount=min(3,len(data['layers'])-ch0)
        if amount<=0:continue
        weight[(number-1-j)*patch:(number-j)*patch,i*patch:(i+1)*patch,ch0:ch0+amount]=cv2.resize(rgb_dds(p),(patch,patch))[::-1,:,:amount]
    strength=np.zeros((N,N),np.uint8);blocks=np.full((N,N),sid('grass_block'),np.uint16)
    tx=x*(number*patch/(n-1))-.5;tz=z*(number*patch/(n-1))-.5
    for i,name in enumerate(data['layers']):
        value=cv2.remap(weight[:,:,i],tx,tz,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        use=value>strength;blocks[use]=terrain_id(name);strength[use]=value[use]
    del weight,x,z,tx,tz
    dz,dx=np.gradient(heights);slope=np.hypot(dx,dz)
    rock=(slope>.89)|(blocks==sid('stone'))
    blocks[rock]=sid('stone');blocks[rock&(mid+.3*broad>.75)]=sid('andesite');blocks[rock&(broad<.30)&(mid<.73)]=sid('tuff')
    shore=(abs(heights-sea)<3)&(slope<.6);blocks[shore]=sid('sand')
    blocks[wet]=sid('gravel');blocks[wet&(mid>.47)]=sid('clay');blocks[wet&(heights>sea-7)&(broad>.31)]=sid('sand')
    cover=np.zeros((N,N),np.uint16);surfaces=[];sample_sections=[]
    order={'path':0,'dirt':1,'parking':2,'asphalt':3,'marking':4}
    for i,row in sorted(enumerate(data['roads'],1),key=lambda p:order[road_kind(p[1]['name'])]):
        if road_kind(row['name'])=='marking':
            pts,chain,width=get_centerline(row)
            surfaces.append(dict(name=row['name'],tag=i,kind='marking',width=road_width(row,width),columns=0,length=float(chain[-1]),center=(pts[len(pts)//2]+START).round().astype(int).tolist()))
            continue
        pave_road(row,i)
    paved=np.isin(cover,[r['tag'] for r in surfaces if r['kind']=='asphalt'])
    # The striping follows the same grade as the adjoining asphalt. A half step stays unpainted.
    global road_paint
    road_paint=paved&(blocks==sid('yellow_terracotta'))
    if np.any(paved):
        distance=cv2.distanceTransform((~paved).astype('u1'),cv2.DIST_L2,5)
        shoulder=(distance>0)&(distance<=2.1)&(cover==0)&~wet
        blocks[shoulder]=np.where(distance[shoulder]<1.4,sid('smooth_basalt'),sid('tuff'))
        mask=paved.astype('f4');weight=cv2.GaussianBlur(mask,(0,0),2)
        height=cv2.GaussianBlur(mask*heights,(0,0),2)/np.maximum(weight,1e-6)
        half=np.rint(2*height).astype('i2');edges=blocks==sid('deepslate')
        lower=paved&((half%2)==1)
        blocks[lower]=sid('polished_blackstone_slab[type=bottom,waterlogged=false]')
        blocks[lower&edges]=sid('polished_deepslate_slab[type=bottom,waterlogged=false]')
        heights[paved]=np.ceil(half[paved]/2)
    pads=[(i,r) for i,r in enumerate(data['st']) if (r['name'].startswith('concreteblock_') or 'intersection' in r['name']) and data['prefabs'][r['name']]]
    for i,row in sorted(pads,key=lambda p:'airstrip' in p[1]['name']):pave_model(row,len(data['roads'])+1+i)
    asphalt=np.isin(cover,[r['tag'] for r in surfaces if r.get('kind')=='asphalt'])
    junction=np.isin(cover,[r['tag'] for r in surfaces if 'intersection' in r['name']])
    inside=cv2.distanceTransform((asphalt|junction).astype('u1'),cv2.DIST_L2,5)>2.1
    road_paint &= asphalt & inside
    blocks[(asphalt|junction)&~inside&(blocks==sid('yellow_terracotta'))]=sid('gray_concrete')
    if any(s.get('kind')=='marking' for s in surfaces):
        decals(blocks,asphalt|junction,np.isin(blocks,[sid('polished_blackstone_slab[type=bottom,waterlogged=false]'),sid('polished_deepslate_slab[type=bottom,waterlogged=false]')]))
    return np.rint(heights).astype('i2'),blocks,cover,wet,{i for i,_ in pads}

def decals(top,paved,lower):
    # Zebra bars and turn symbols follow compiled decal coordinates and never grow a new road.
    for s in surfaces:
        if s.get('kind')!='marking':continue
        q,_,_=get_centerline(layout['roads'][s['tag']-1])
        c=(q[0]+q[-1])/2;dx,dz=(q[-1]-q[0])/max(1.,np.linalg.norm(q[-1]-q[0]))
        iz,ix=np.mgrid[round(c[1])-14:round(c[1])+15,round(c[0])-14:round(c[0])+15]
        u=(ix+.5-c[0])*dx+(iz+.5-c[1])*dz;v=(iz+.5-c[1])*dx-(ix+.5-c[0])*dz
        if 'arrow' in s['name']:
            if 'left' in s['name']:v=-v
            use=((u>=-3)&(u<=1)&(abs(v)<.58))|((abs(u-1)<.6)&(v>=0)&(v<2))|((v>=1)&(v<=3)&(abs(u-1)<=3.1-v))
        else:use=(abs(u)<s['length']/2)&(abs(v)<2.6)&(np.rint(u).astype(int)%2==0)
        valid=(iz>=0)&(ix>=0)&(iz<len(top))&(ix<len(top))
        iz,ix,use=iz[valid],ix[valid],use[valid]
        use &= paved[iz,ix]&~lower[iz,ix]
        top[iz[use],ix[use]]=sid('white_concrete');s['columns']=int(use.sum())
