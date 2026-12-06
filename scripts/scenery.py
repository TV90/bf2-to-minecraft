"""Place reused native builds and voxelize other source meshes in the source instance transform."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json,math
import numpy as np
from scipy import ndimage
import nbtlib as n
from blocks import sid,names
from bfdata import transform
import geometry as geo
import terrain as t
import village
import fences
from urban import aligned
from groves import structure

LIB=Path(__file__).resolve().parent.parent/'assets'/'structures'
anchor_file=LIB/'anchors.json'
anchors=json.loads(anchor_file.read_text('utf8')) if anchor_file.is_file() else {}
DIRECTIONS=('north','east','south','west')
def block_facing(state,turn):
    base,sep,tail=state.removeprefix('minecraft:').partition('[')
    if not sep:return base
    props={}
    for kv in tail[:-1].split(','):
        k,v=kv.split('=')
        if k in DIRECTIONS:k=DIRECTIONS[(DIRECTIONS.index(k)+turn)%4]
        if k=='facing' and v in DIRECTIONS:v=DIRECTIONS[(DIRECTIONS.index(v)+turn)%4]
        if k=='axis' and v in ('x','z') and turn%2:v='z' if v=='x' else 'x'
        props[k]=v
    return base+'['+','.join(f'{k}={v}' for k,v in sorted(props.items()))+']'
@lru_cache(108)
def schematic(name):
    root=n.load(LIB/(name+'.schem'));dims=tuple(int(root[k]) for k in ('Height','Length','Width'))
    data=np.asarray(root['BlockData'],dtype='i1').view('u1')
    if np.any(data>=128):
        at=np.r_[0,np.flatnonzero(data[:-1]<128)+1];wide=data[at]>=128
        ids=(data[at]&127).astype('u2');ids[wide]+=data[at[wide]+1].astype('u2')<<7
    else:ids=data
    lookup=sorted(root['Palette'],key=root['Palette'].get)
    return ids.reshape(dims),lookup
def native(row,origin,yaw):
    k=row['name']
    if village.house(k) or k in village.SMALL:old,palette,a,_=village.design(k)
    else:a=anchors[k];old,palette=schematic(k)
    angle=math.radians(yaw-a['yaw']);c,s=math.cos(angle),math.sin(angle)
    rotation=np.array([[c,-s],[s,c]])
    ratio=t.SCALE/1.4
    low=np.array(a['low']);anchor=np.array(a['anchor']);h,l,w=old.shape
    offset=low[[0,2]]-anchor[[0,2]]
    corners=(np.array([[0,0],[w,0],[0,l],[w,l]])+offset)@rotation.T*ratio+origin[[0,2]]
    x,z=np.floor(corners.min(0)).astype(int);X,Z=np.ceil(corners.max(0)).astype(int)
    zz,xx=np.mgrid[z:Z,x:X];inputs=(np.stack((xx+.5-origin[0],zz+.5-origin[2]),axis=-1)@rotation)/ratio-offset
    ix,iz=np.floor(inputs).astype('i4').transpose(2,0,1);ok=(ix>=0)&(ix<w)&(iz>=0)&(iz<l)
    y=math.floor(origin[1]+ratio*(low[1]-anchor[1]));Y=math.ceil(origin[1]+ratio*(low[1]+h-anchor[1]))
    iy=np.floor((np.arange(y,Y)+.5-origin[1])/ratio+anchor[1]-low[1]).astype(int)
    turn=round(math.degrees(angle)/90)%4
    lookup=np.array([sid(block_facing(v,turn)) for v in palette],'u2')
    result=lookup[old[np.clip(iy[:,None,None],0,h-1),np.clip(iz,0,l-1),np.clip(ix,0,w-1)]]
    result[:,~ok]=0;result[(iy<0)|(iy>=h)]=0
    # With a non-cardinal rotation, inverse nearest sampling can miss a one-block column
    # completely. Splat only source columns with no inverse sample, and only into empty cells.
    represented=np.zeros((l,w),bool);represented[iz[ok],ix[ok]]=True
    missing_z,missing_x=np.nonzero(~represented & np.any(old!=0,axis=0))
    if len(missing_x):
        target=(np.stack((missing_x+.5,missing_z+.5),axis=-1)+offset)@rotation.T*ratio+origin[[0,2]]
        tx,tz=(np.floor(target).astype(int)-[x,z]).T
        for j,oy in enumerate(iy):
            if 0<=oy<h:
                fill=lookup[old[oy,missing_z,missing_x]]
                use=(result[j,tz,tx]==0)&(fill!=0)
                result[j,tz[use],tx[use]]=fill[use]
    if village.house(k):
        # Nearest-neighbour rotation can leave a detached voxel at a roof edge. Keep components
        # that actually meet the building base; the roof, fixtures and beams belong to that shell.
        labels,_=ndimage.label(result!=0);base_ids=labels[np.nonzero(result)[0].min()]
        keep=np.isin(labels,np.unique(base_ids[base_ids!=0]));detached=(result!=0)&~keep
        if detached.sum()>.08*np.count_nonzero(result):raise ValueError(('Unsupported house assembly',k))
        result[detached]=0
    return np.array([x,y,z]),result
def matrix(row):
    return np.asarray(row['matrix']) if 'matrix' in row else transform(row['pos'],row['rot'])
def skypos(row):
    mat=matrix(row);x,y,z=mat[:3,3]
    return np.diag([t.SCALE,t.SCALE,-t.SCALE])@mat[:3,:3],np.array([t.CENTER+t.SCALE*x,float(t.ground_y(y))+.5,t.CENTER-t.SCALE*z])
def structure_volume(row):
    name=row['name']
    rot,orig=skypos(row);m=matrix(row)
    angled_fence=name.startswith('fence_corrugated_3x12m_corner_')
    if name.startswith('wirefence'):
        low,v=fences.wire(name,rot,orig);mode='authored'
    elif village.house(name) or name in village.SMALL:
        yaw=math.degrees(math.atan2(m[0,2],m[2,2]));low,v=native(row,orig,yaw);mode='village'
    elif name in anchors and not angled_fence and not row.get("disable_children") and not(name.startswith(('train_rail','pipeline_60','pipeline_30')) or abs(m[1,1]-1)>.06):
        yaw=math.degrees(math.atan2(m[0,2],m[2,2]));low,v=native(row,orig,yaw);mode='authored'
    else:
        low,v=geo.voxel(name,row);mode='mesh'
    if name.startswith('fence_corrugated'):
        y,z,x=np.nonzero(v)
        if mode=='mesh':
            # Alternate galvanized sheets and restrained vertical ribs, including the broken variants.
            along=x if np.ptp(x)>=np.ptp(z) else z
            v[y,z,x]=np.where(along%8==0,sid('polished_basalt[axis=y]'),sid('light_gray_concrete'))
            if '_pole_' in name:v[y,z,x]=sid('polished_andesite')
        else:
            for item in np.unique(v[y,z,x]):
                material=names[int(item)]
                if material.startswith('spruce_trapdoor'):v[v==item]=sid(material.replace('spruce_trapdoor','iron_trapdoor'))
                elif material.startswith(('spruce','stripped_')):v[v==item]=sid('polished_basalt[axis=y]')
    if name.startswith(('ch_stnwalls','ch_wall_')):
        y,z,x=np.nonzero(v);top=np.full(v.shape[1:],-1);base=np.full(v.shape[1:],v.shape[0])
        np.maximum.at(top,(z,x),y);np.minimum.at(base,(z,x),y)
        if name.startswith('ch_stnwalls'):
            fill=np.where((y-base[z,x])%5==0,sid('andesite'),sid('stone_bricks'))
        else:
            fill=np.where(y==base[z,x],sid('stone_bricks'),sid('white_terracotta'))
        v[y,z,x]=np.where(y==top[z,x],sid('polished_andesite'),fill)
    return low,v,mode
def instances(ref,layout,H,cover,wet,pads,vegetation=None):
    import cv2
    geo.configure(ref,layout,skypos);village.design.cache_clear()
    passages={};objects=[];details=[];occupied=(cover!=0).astype('u1');modes=Counter();rng=np.random.default_rng(6890)
    def add(x,y,z,b):
        valid=(x>=t.START)&(x<t.START+t.N)&(z>=t.START)&(z<t.START+t.N)&(y>=-63)&(y<=319)
        if not np.any(valid):return 0
        coords=np.column_stack((x[valid],y[valid],z[valid],b[valid])).astype('i2')
        objects.append(coords);return len(coords)
    for i,row in sorted(enumerate(layout['st']),key=lambda pair:not village.house(pair[1]['name'])):
        name=row['name']
        if i in pads: modes['surface']+=1;continue
        if row.get('growth') or name.startswith('nc_'):modes['vegetation']+=1;continue
        if not layout['prefabs'][name]:modes['nonvisual']+=1;continue
        align='matrix' not in row and (village.house(name) or name.startswith(('house_','hotel_','mosque','office_','lrgfactory','lrgstrg','midfactory','cement_factory')))
        if align:
            yaw=row['rot'][0]
            row=aligned(row)
        low,v,mode=structure_volume(row)
        dy,dz,dx=np.nonzero(v)
        if not len(dx):raise ValueError(('Empty visible template',name))
        xx=dx+low[0];zz=dz+low[2];yy=dy+low[1];code=v[dy,dz,dx]
        meta={'sourceYaw':yaw,'angle':row['rot'][0]} if align else {}
        if village.house(name):
            # Make the floor a real level pad; tie thresholds and foundation to this instance's terrain.
            _,_,_,info=village.design(name);rot,origin=skypos(row);m=matrix(row)
            angle=math.atan2(m[0,2],m[2,2]);cs,ss=math.cos(angle),math.sin(angle);rotation=np.array([[cs,-ss],[ss,cs]])
            def point(local):
                local=np.asarray(local);xp,zp=np.floor((local[[0,2]]+.5)@rotation.T*t.SCALE/1.4+origin[[0,2]]).astype(int)
                return [int(xp),int(zp)]
            occupied_floor=v.any(0);fz,fx=np.nonzero(occupied_floor);wx=fx+low[0];wz=fz+low[2]
            inside=(wx>=t.START)&(wx<t.START+t.N)&(wz>=t.START)&(wz<t.START+t.N)
            wx=wx[inside];wz=wz[inside]
            src_floor=int(yy.min());floor=int(np.rint(np.median(H[wz-t.START,wx-t.START])))
            yy=yy+floor-src_floor
            # Solid masonry footings reach the earth on downhill sides. Remove hillside intrusion under the footprint.
            base_cells=(yy==floor);bx=xx[base_cells];bz=zz[base_cells]
            base_heights=H[bz-t.START,bx-t.START].copy()
            H[wz-t.START,wx-t.START]=np.minimum(H[wz-t.START,wx-t.START],floor-1)
            for depth in range(1,int(max(0,floor-base_heights.min()))):
                missing=(floor-depth)>base_heights
                xx=np.r_[xx,bx[missing]];zz=np.r_[zz,bz[missing]];yy=np.r_[yy,np.full(missing.sum(),floor-depth)];code=np.r_[code,np.full(missing.sum(),sid('stone_bricks'))]
            ins=point(info['inside']);doors=[point(d) for d in info['doors']];normal=tuple(np.rint(rotation@info['normal']).astype(int))
            if all(normal):normal=(normal[0],0) if abs((rotation@info['normal'])[0])>=abs((rotation@info['normal'])[1]) else (0,normal[1])
            if len(set(map(tuple,doors)))==1:doors[1]=[doors[0][0]-normal[1],doors[0][1]+normal[0]]
            passage=[(px+normal[0]*j,pz+normal[1]*j) for px,pz in doors for j in range(-1,5)]
            passages[i+1]=(floor,passage)
            entrance=[doors[0][0],floor+1,doors[0][1]]
            inner=[ins[0],floor+1,ins[1]]
            for distance in range(3,7):
                for px,pz in doors:
                    ix=px+normal[0]*distance-t.START;iz=pz+normal[1]*distance-t.START
                    if 0<=ix<t.N and 0<=iz<t.N and not cover[iz,ix]:
                        H[iz,ix]=np.clip(H[iz,ix],floor-(distance-2),floor+(distance-2))
            meta.update(floor=floor,inside=inner,entry=entrance,normal=list(map(int,normal)),upstairs=info['upstairs'])
        elif name.endswith('_signs') and village.house(name[:-6]):
            # The signage is a separate BF2 object. Fit it to the visible wall of its rebuilt parent.
            target=np.array([(xx.min()+xx.max())/2,(zz.min()+zz.max())/2])
            houses=[(d,p) for d,p in zip(details,objects) if d['name']==name[:-6]]
            if houses:
                parent,blocks=min(houses,key=lambda h:np.linalg.norm(target-np.mean(np.asarray(h[0]['bounds']).reshape(2,3)[:,[0,2]],axis=0)))
                plaques=village.fit_plaque(blocks,parent['floor'],target,np.ptp(xx)>=np.ptp(zz))
                if plaques:
                    xx,yy,zz,code=np.asarray(plaques).T
                    meta={'mountedOn':parent['id'],'mountedBlocks':[[int(x),int(y),int(z),names[b]] for x,y,z,b in plaques]}
        elif name.startswith(('wirefence','fence_corrugated','ch_stnwalls','ch_wall_','brickwall','brick_pillar','stonefence_','wallhigh','wallend')):
            # The BF2 instance usually has a flat pivot even on a slope. Fit its local base per X/Z column,
            # preserving deliberate openings, while leaving the entire visible fence above the ground.
            height,width=v.shape[1:];foot=np.full((height,width),32767,'i2')
            np.minimum.at(foot,(dz,dx),dy)
            nearby=ndimage.minimum_filter(foot,size=7,mode='nearest')
            col_base=foot[dz,dx];opening=col_base-nearby[dz,dx]
            clearance=np.where(opening>=3,opening,0)
            actual_ground=H[zz-t.START,xx-t.START]
            if name.startswith('ch_stnwalls'):
                # A retaining wall spans the difference between two banks. Its top follows the
                # source coping or stair profile; raising its entire buried face creates a second cliff.
                roof=np.full(foot.shape,-1,'i2');np.maximum.at(roof,(dz,dx),dy)
                fz,fx=np.nonzero(roof>=0);gx=low[0]+fx;gz=low[2]+fz
                ground=H[gz-t.START,gx-t.START];cap=np.maximum(ground+1,low[1]+roof[fz,fx])
                levels=np.arange(int((cap-ground).max()))
                cols,layer=np.nonzero(levels[None,:]<(cap-ground)[:,None])
                xx=gx[cols];zz=gz[cols];yy=ground[cols]+1+layer;actual_ground=ground[cols]
                code=np.where(yy==cap[cols],sid('polished_andesite'),np.where((cap[cols]-yy)%5==0,sid('andesite'),sid('stone_bricks')))
            else:
                yy=actual_ground+1+dy-col_base+clearance
            footpoints=np.column_stack((xx,yy,zz))[yy==actual_ground+1]
            sample=footpoints[np.linspace(0,len(footpoints)-1,min(7,len(footpoints))).astype(int)].astype(int).tolist()
            meta={'groundedColumns':int(np.count_nonzero(foot<32767)),'minClearance':int(np.min(yy-actual_ground)),'groundSamples':sample,'footings':footpoints.astype(int).tolist()}
        elif name in village.SMALL or name.startswith(('lamppost','floodlight')):
            ground=H[zz-t.START,xx-t.START]
            # Movable furniture explicitly placed on another structure keeps its source elevation.
            shift=int(np.median(ground))+1-int(yy.min())
            if shift>=-3 or name.startswith(('lamppost','floodlight','roadmarker','sign_')):yy=yy+shift
            meta={'groundOffset':int(shift)}
        count=add(xx,yy,zz,code)
        mask=(xx>=t.START)&(xx<t.START+t.N)&(zz>=t.START)&(zz<t.START+t.N)
        occupied[zz[mask]-t.START,xx[mask]-t.START]=1
        modes[mode if count else 'outside']+=1
        if count:
            bounds=[int(xx.min()),int(yy.min()),int(zz.min()),int(xx.max()),int(yy.max()),int(zz.max())]
            details.append(dict(id=i+1,name=name,mode=mode,children=not row.get("disable_children",False),blocks=count,bounds=bounds,**meta))
    # Reserve native door passages after all objects have been placed: a neighbouring courtyard wall
    # or a diagonally rotated sill can otherwise refill an opening that is clear in the blueprint.
    if passages:
        reserved=np.full(H.shape,-128,'i2')
        for floor,passage in passages.values():
            for x,z in passage:
                ix=x-t.START;iz=z-t.START
                if 0<=ix<t.N and 0<=iz<t.N:
                    reserved[iz,ix]=floor;H[iz,ix]=floor-1;occupied[iz,ix]=1
        for j,(obj,points) in enumerate(zip(details,objects)):
            floors=reserved[points[:,2]-t.START,points[:,0]-t.START]
            ob=points[:,1];fence='groundedColumns' in obj
            blocked=(floors!=-128)&(ob>=floors)&((ob<=floors+2) | fence)
            points=points[~blocked]
            if obj['id'] in passages:
                floor,passage=passages[obj['id']]
                extra=[[x,floor,z,sid('polished_andesite')] for x,z in passage if t.START<=x<t.START+t.N and t.START<=z<t.START+t.N]
                points=np.concatenate((points,np.asarray(extra,'i2')))
            if fence:
                for key in ('footings','groundSamples'):
                    obj[key]=[p for p in obj[key] if reserved[p[2]-t.START,p[0]-t.START]==-128]
            objects[j]=points;obj['blocks']=len(points)
    # Reconnect native iron bars after ground fitting, including edges shared by two pieces.
    barriers=[pts for row,pts in zip(details,objects) if 'footings' in row]
    neighbours={tuple(map(int,p[:3])) for pts in barriers for p in pts}
    bar_states=np.array([sid(geo.bar(i)) for i in range(16)])
    for pts in barriers:
        for idx in np.flatnonzero([names[b].startswith('iron_bars') for b in pts[:,3]]):
            x,y,z=map(int,pts[idx,:3])
            mask=sum(1<<bit for bit,(dx,dz) in enumerate(((0,-1),(1,0),(0,1),(-1,0))) if (x+dx,y,z+dz) in neighbours)
            pts[idx,3]=bar_states[mask]
    # Reserve the extension of each runway, aligned to its actual long axis, in addition to its painted deck.
    for i in pads:
        row=layout['st'][i]
        if 'airstrip' not in row['name']:continue
        rot,origin=skypos(row);verts=geo.template(row['name'])[0][0][:,:3]
        lo=verts.min(0);hi=verts.max(0)
        long=0 if hi[0]-lo[0]>hi[2]-lo[2] else 2
        lo[long]-=90;hi[long]+=90;lo[2-long]-=6;hi[2-long]+=6
        poly=np.array([[x,0,z] for x,z in [(lo[0],lo[2]),(hi[0],lo[2]),(hi[0],hi[2]),(lo[0],hi[2])]])
        cv2.fillConvexPoly(occupied,np.rint((poly@rot.T+origin)[:,[0,2]]-t.START).astype('i4'),1)
    clear=cv2.distanceTransform((1-occupied),cv2.DIST_L2,5)
    if vegetation is not None:
        trees=vegetation(layout,H,wet,clear,add)
        return objects,details,dict(modes),trees,clear
    trees=Counter();seen=set()
    for row in layout['vg']+[r for r in layout['st'] if r.get('growth') or r['name'].startswith('nc_')]:
        k=row['name'];m=matrix(row);center=skypos(row)[1];x0,z0=np.floor(center[[0,2]]).astype(int)
        if (k,x0,z0) in seen:continue
        seen.add((k,x0,z0))
        count=3 if 'cluster' in k else 1
        for j in range(count):
            x=x0+(int(rng.integers(-6,7)) if j else 0);z=z0+(int(rng.integers(-6,7)) if j else 0)
            ix=x-t.START;iz=z-t.START
            if not(0<=ix<t.N and 0<=iz<t.N) or wet[iz,ix] or clear[iz,ix]<6:continue
            y=H[iz,ix];v=int(rng.integers(4))
            if 'stump' in k or 'fern' in k:
                b='fern' if 'fern' in k else 'spruce_log[axis=y]'
                add(np.array([x]),np.array([y+1]),np.array([z]),np.array([sid(b)]));trees['understorey']+=1;continue
            species='bush' if 'bush' in k else 'oak' if 'oak' in k or 'birch' in k else 'red'
            h=int(rng.integers(2,4) if species=='bush' else rng.integers(7,12) if species=='oak' else rng.integers(12,20))
            dx,dy,dz,b=structure(species,h,v)
            if 'birch' in k:
                b=np.array([sid(names[x].replace('oak_','birch_')) for x in b])
            add(x+dx,y+dy,z+dz,b);trees['trees' if species!='bush' else 'shrubs']+=1
    return objects,details,dict(modes),dict(trees),clear
