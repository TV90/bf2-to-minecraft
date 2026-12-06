"""Java 1.20.1 Anvil. Store each chunk once and leave the unbuilt overworld void."""
from functools import lru_cache
from pathlib import Path
from struct import pack
import io,math,time,zlib
import nbtlib as n
import numpy as np
from scipy import ndimage as ndi
from blocks import names,sid

def word(s):
    data=s.encode('utf8');return pack('>H',len(data))+data
def tag(kind,name,data):return bytes([kind])+word(name)+data
def integer(k,i):return tag(3,k,pack('>i',i))
def string(k,s):return tag(8,k,word(s))
def compound(k,items):return tag(10,k,items+b'\0')
def listing(k,kind,items):return tag(9,k,bytes([kind])+pack('>i',len(items))+b''.join(items))
def long_array(k,values,bits):
    per=64//bits;v=np.zeros(math.ceil(values.size/per)*per,'u8');v[:values.size]=values.ravel()
    encoded=np.bitwise_or.reduce(v.reshape(-1,per)<<(np.arange(per,dtype='u8')*bits),axis=1).astype('>u8')
    return tag(12,k,pack('>i',encoded.size)+encoded.tobytes())
@lru_cache(None)
def block_state(i):
    name,_,props=names[i].partition('[');data=string('Name','minecraft:'+name)
    if props:data+=compound('Properties',b''.join(string(*p.split('=')) for p in props[:-1].split(',')))
    return data+b'\0'
@lru_cache(None)
def single(i):return compound('block_states',listing('palette',10,[block_state(i)]))
@lru_cache(None)
def biome(s):return compound('biomes',listing('palette',8,[word(s)]))
EMPTY_LISTS=b''.join(listing(k,10,[]) for k in ('block_entities','block_ticks','fluid_ticks'))
EMPTY_STRUCT=compound('structures',compound('starts',b'')+compound('References',b''))
YY=np.arange(16,dtype='i2')[:,None,None]
def terrain_shell(start,h,arrays):
    """Keep six surface layers. Seal slopes and the underside of buried construction globally."""
    bottom=h-5
    # A wall, cellar or excavation may descend below the normal shell. Carry its footprint
    # down through the basement and seal against void on the bottom and all four sides.
    base=h.copy()
    buried=[]
    for p in arrays:
        if not len(p):continue
        x,y,z=p[:,:3].T
        x=x-start;z=z-start
        below=y<h[z,x]
        if below.any():
            xx,zz,yy=x[below],z[below],y[below]
            np.minimum.at(base,(zz,xx),yy)
            buried.append((zz,xx,yy))
    bottom=np.minimum(bottom,base)
    # Erosion spans chunk boundaries. On a steep face keep all visible stone intact.
    bottom=np.minimum(bottom,ndi.minimum_filter(h,size=3))
    lower=ndi.minimum_filter(bottom,size=5)-2
    if lower.min() < -64:raise ValueError('Too little build height for two bedrock layers')
    lining=[]
    if buried:
        surface=ndi.minimum_filter(h,size=3)
        # Local volumes overlap across region boundaries. Include enclosed rooms in each
        # footprint so that only their exterior receives a lining.
        for zz,xx,yy in buried:
            x0,z0,y0=int(xx.min())-2,int(zz.min())-2,int(yy.min())-2
            vol=np.zeros((int(yy.max())-y0+3,int(zz.max())-z0+3,int(xx.max())-x0+3),bool)
            vol[yy-y0,zz-z0,xx-x0]=True
            for j in np.unique(yy-y0):vol[j]=ndi.binary_fill_holes(vol[j])
            shell=ndi.maximum_filter(vol,size=5,mode='constant')&~vol
            c,a,b=np.nonzero(shell)
            a+=z0;b+=x0;c+=y0
            good=(a>=0)&(b>=0)&(a<len(h))&(b<len(h))
            a,b,c=a[good],b[good],c[good]
            keep=(c<surface[a,b])&(c>=bottom[a,b])
            if keep.any():lining.append(np.column_stack((b[keep]+start,c[keep],a[keep]+start)))
    if lining:
        coords=np.vstack(lining).astype('i2')
        lining=np.column_stack((coords,np.full(len(coords),sid('bedrock'),'i2')))
    else:lining=np.empty((0,4),'i2')
    return bottom,lower,lining

def chunk(cx,cz,h,top,water,plants,objects,sea,biomename):
    stone=sid('stone');bedrock=sid('bedrock');dirt=sid('dirt');water_id=sid('water[level=0]')
    special=objects[(objects[:,1]>=-64)&(objects[:,1]<=319)] if len(objects) else objects
    solid_top=h.astype('i2').copy();motion=np.maximum(h,np.where(water,sea,-64));visible=np.maximum(motion,np.where(plants>0,h+1,-64))
    noleaves=motion.copy()
    if len(special):
        xx=special[:,0]%16;yy=special[:,1];zz=special[:,2]%16;ids=special[:,3]
        np.maximum.at(visible,(zz,xx),yy)
        s=SOLID[ids];np.maximum.at(solid_top,(zz[s],xx[s]),yy[s]);np.maximum.at(motion,(zz[s],xx[s]),yy[s])
        good=s&~LEAF[ids];np.maximum.at(noleaves,(zz[good],xx[good]),yy[good])
    z=cz*16-FIRST;x=cx*16-FIRST
    region=np.s_[z:z+16,x:x+16]
    floor,lower=FLOOR[region],LOWER[region]
    low=int(lower.min());upper=int(visible.max());sections=[]
    cover_soil=np.where(SOIL[top],dirt,stone)
    for sy in range(-4,20):
        y0=sy*16
        if y0>upper:continue
        if y0+15<low:
            continue
        else:
            y=y0+YY;delta=y-h
            v=np.where(delta<0,np.where(delta>=-3,cover_soil,stone),np.where(delta==0,top,np.where(water&(y<=sea),water_id,0))).astype('u2')
            v=np.where(y<lower,0,np.where(y<floor,bedrock,v)).astype('u2')
            v=np.where((delta==1)&(plants>0),plants,v)
            if len(special):
                use=(yy>=y0)&(yy<y0+16)
                # Later objects intentionally win at shared surfaces, before height-map reduction.
                v[yy[use]-y0,zz[use],xx[use]]=ids[use]
            palette,idx=np.unique(v,return_inverse=True)
            if len(palette)==1:state=single(int(palette[0]))
            else:
                bits=max(4,(len(palette)-1).bit_length())
                state=compound('block_states',listing('palette',10,[block_state(int(i)) for i in palette])+long_array('data',idx,bits))
        sections.append(tag(1,'Y',pack('b',sy))+biome(biomename)+state+b'\0')
    maps=compound('Heightmaps',b''.join(long_array(name,a+65,9) for name,a in [('WORLD_SURFACE',visible),('OCEAN_FLOOR',solid_top),('MOTION_BLOCKING',motion),('MOTION_BLOCKING_NO_LEAVES',noleaves)]))
    data=integer('DataVersion',3465)+integer('xPos',cx)+integer('yPos',-4)+integer('zPos',cz)+string('Status','minecraft:full')
    data+=tag(4,'LastUpdate',pack('>q',0))+tag(4,'InhabitedTime',pack('>q',0))+listing('sections',10,sections)+maps+EMPTY_LISTS+EMPTY_STRUCT
    payload=zlib.compress(compound('',data),3)
    return pack('>I',len(payload)+1)+b'\x02'+payload
def regions(world,start,h,top,wet,plants,arrays,sea,style):
    from biomes import key
    global SOLID,LEAF,SOIL,FIRST,FLOOR,LOWER
    FIRST=start
    FLOOR,LOWER,lining=terrain_shell(start,h,arrays)
    # Later geometry, including explicit rooms marked as air, owns every interior cell.
    arrays=[lining,*arrays]
    for k in ['stone','bedrock','dirt','water[level=0]']:sid(k)
    SOLID=np.array([k.partition('[')[0] not in ('air','grass','fern','poppy','dandelion','torch','redstone_torch') for k in names])
    LEAF=np.array(['_leaves' in k for k in names])
    SOIL=np.array([k in ('grass_block','coarse_dirt','packed_mud','moss_block','dirt') for k in names])
    folder=world/'region';folder.mkdir()
    nside=len(h)//16;first=start//16;end=first+nside
    points=np.concatenate(arrays) if arrays else np.empty((0,4),'i2')
    idx=(points[:,2].astype('i4')//16-first)*nside+(points[:,0].astype('i4')//16-first)
    order=np.argsort(idx,kind='stable');points=points[order];count=np.bincount(idx,minlength=nside*nside)
    ends=np.r_[0,np.cumsum(count)]
    now=pack('>I',int(time.time()));written=0
    for rz in range(first//32,(end-1)//32+1):
        for rx in range(first//32,(end-1)//32+1):
            heads=bytearray(4096);timestamps=bytearray(4096);buf=io.BytesIO();sector=2
            for cz in range(max(first,rz*32),min(end,(rz+1)*32)):
                for cx in range(max(first,rx*32),min(end,(rx+1)*32)):
                    i=(cz-first)*nside+cx-first;x=(cx-first)*16;z=(cz-first)*16;sl=np.s_[z:z+16,x:x+16]
                    extras=points[ends[i]:ends[i+1]]
                    bio='river' if wet[sl].sum()>128 else 'forest' if len(extras) and np.any(LEAF[extras[:,3]]) else 'plains'
                    raw=chunk(cx,cz,h[sl],top[sl],wet[sl],plants[sl],extras,sea,key(bio,style))
                    sectors=(len(raw)+4095)//4096
                    if sectors>=256:raise ValueError(('Oversized chunk',cx,cz))
                    j=4*((cz%32)*32+cx%32);heads[j:j+4]=pack('>I',(sector<<8)+sectors);timestamps[j:j+4]=now
                    buf.write(raw);buf.write(bytes(sectors*4096-len(raw)));sector+=sectors;written+=1
            (folder/f'r.{rx}.{rz}.mca').write_bytes(heads+timestamps+buf.getvalue())
        print('Region row',rz,'chunks',written,flush=True)
    return written
def level(world,name,spawn,pack_id):
    C=n.Compound;B=n.Byte;S=n.String;I=n.Int;L=n.Long;ls=n.List
    dims=C()
    flat=C({'type':S('minecraft:flat'),'settings':C({'layers':ls[C]([C({'height':I(1),'block':S('minecraft:air')})]),'biome':S('minecraft:the_void'),'lakes':B(0),'features':B(0),'structure_overrides':ls[S]()})})
    dims['minecraft:overworld']=C({'type':S('minecraft:overworld'),'generator':flat})
    for dim,preset,source in [('the_nether','nether','multi_noise'),('the_end','end','the_end')]:
        noise=C({'type':S('minecraft:'+source)})
        if source=='multi_noise':noise['preset']=S('minecraft:nether')
        dims['minecraft:'+dim]=C({'type':S('minecraft:'+dim),'generator':C({'type':S('minecraft:noise'),'settings':S('minecraft:'+preset),'biome_source':noise})})
    data=C({'LevelName':S(name),'version':I(19133),'DataVersion':I(3465),'Version':C({'Id':I(3465),'Name':S('1.20.1'),'Snapshot':B(0),'Series':S('main')}),'initialized':B(1),'allowCommands':B(1),'confirmedExperimentalSettings':B(1),'LastPlayed':L(int(time.time()*1000)),'DayTime':L(6500),'Time':L(0),'GameType':I(1),'Difficulty':B(1),'hardcore':B(0),'GameRules':C({'spawnRadius':S('0')}),'DataPacks':C({'Enabled':ls[S]([S('vanilla')]),'Disabled':ls[S]()}),'WorldGenSettings':C({'seed':L(51405881),'generate_features':B(0),'bonus_chest':B(0),'dimensions':dims})})
    if pack_id:data['DataPacks']['Enabled'].append(S(pack_id))
    for a,v in zip('XYZ',spawn):data['Spawn'+a]=I(v)
    n.File({'Data':data},gzipped=True).save(world/'level.dat')
