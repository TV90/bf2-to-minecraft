"""Habitable interiors inside the measured world-space skins, including oblique facades."""
import numpy as np, cv2
from scipy import ndimage as ndi
from blocks import sid
from village import stair,slab
import terrain as t
import math

industry=('lrgfactory','lrgstrg','cement_factory','midfactory')

def coords(row,pts):
    from scenery import skypos
    rot,origin=skypos(row)
    return ((pts+.5-origin)@np.linalg.inv(rot).T)*[1.4,1.4,-1.4]

def aligned(row):
    angle=row['rot'][0]
    if not -180<=angle<=180:angle=(angle+180)%360-180
    regular=round(angle/45)*45
    if abs(angle-regular)<=2.6:yaw=regular
    else:
        # One rational lattice direction per wing; e.g. 2:1, 3:1, 4:3.
        pairs=[(abs(math.degrees(math.atan2(z,x))-angle),abs(x)+abs(z),math.degrees(math.atan2(z,x))) for x in range(-12,13) for z in range(-12,13) if (x or z) and math.gcd(abs(x),abs(z))==1]
        candidates=[e for e in pairs if e[0]<1.15]
        yaw=min(candidates,key=lambda e:e[1])[2] if candidates else angle
    return {**row,'rot':[yaw,0.,0.]}

# Occupied storeys read from floor/roof sections. Upper stages stop at the main cornice.
storeys={'hotel_jala':8,'house_double_01':4,'house_double_02':3,'house_double_03':3,'house_double_04':2,
'house_high_01':4,'house_high_02':4,'house_high_02_v2':4,'house_high_03':4,'house_high_04':6,
'house_high_05':5,'house_high_06':4,'house_medium_02':2,'house_medium_03':2,'house_medium_04':2,
'house_medium_05':3,'office_01':2,'office_02':2,'office_03':2,
'house_detached_01':2,'house_detached_02':2,'house_detached_03':2,'barrackdbl_02':2}
risers={'hotel_jala':[6,5,6,5,6,5,6],'house_high_04':[6,5,6,5,6],'house_high_05':[6]*4,
'house_high_06':[5]*3,'house_double_01':[5,5,5],'house_high_01':[5,5,5],'house_high_03':[5]*3,
'house_high_02':[6]*3,'house_high_02_v2':[6]*3,'house_double_02':[5,5],
'house_double_03':[5,5],'house_medium_05':[6,6],'barrackdbl_02':[4]}
directions=[(1,0),(-1,0),(0,1),(0,-1)]
def main(mask):
    group,n=ndi.label(mask)
    if not n:return mask
    return group==1+np.bincount(group.ravel())[1:].argmax()
def filled(mask,d=2):
    return ndi.binary_fill_holes(ndi.binary_closing(np.pad(mask,d+1),iterations=d))[d+1:-d-1,d+1:-d-1]
def select_door(foot,free,ground,f,dist,obstacle,v,k):
    # Score flat two-wide thresholds along a real exterior wall, preferring unblocked pavement.
    scores=[]
    for dx,dz in directions:
        def shift(q,b,c=0):return np.roll(q,(-b*dz-c*dx,-b*dx+c*dz),(0,1))
        m=foot&~shift(foot,1)&shift(free,-2)&shift(free,-3)
        z,x=np.nonzero(m)
        if not len(z):continue
        score=np.minimum(dist[z,x],55)*.31+abs(z-z.mean())*.025+abs(x-x.mean())*.025
        for j in (0,1):
            score+=(~shift(foot,0,j)[z,x])*8
            score+=shift(foot,2,j)[z,x]*30
            for a in (1,2,3,4):
                score+=np.abs(shift(ground,a,j)[z,x]-f)*2
                score+=shift(obstacle,a,j)[z,x]*(150 if a<4 else 35)
            for a in (5,6):
                score+=shift(obstacle,a,j)[z,x]*8
            score+=shift(v,0,j)[z,x]*2
        if k=='mosque':score+=abs(x-(foot.shape[1]-1)*.5)*8+(dz!=1)*500
        i=np.argmin(score)
        scores.append((float(score[i]),int(x[i]),int(z[i]),dx,dz))
    if scores:return min(scores)
def flight(core,span,ex,ez,nx,nz,compact=False):
    # Two parallel flights share flat, two-deep turning landings at opposite ends.
    scores=[]
    for transpose in (False,True):
        w,d=span+4,4 if compact else 7
        ok=(core.T if transpose else core).copy()
        zone=cv2.erode(ok.astype('u1'),np.ones((d,w),'u1'),anchor=(0,0),borderType=cv2.BORDER_CONSTANT,borderValue=0)
        z,x=np.nonzero(zone)
        if not len(z):continue
        x0,z0,dx,dz=(z,x,0,1) if transpose else (x,z,1,0)
        cx=x0+dx*(w-1)/2+dz*3;cz=z0+dz*(w-1)/2+dx*3
        score=np.hypot(cx-(ex-3*nx),cz-(ez-3*nz))-.35*np.abs((cx-ex)*nx+(cz-ez)*nz)
        best=score.argmax()
        scores.append((score[best],int(x0[best]),int(z0[best]),dx,dz))
    return max(scores) if scores else None

def municipal(row,r,p,h,street,obstacles,envelope):
    k=r['name'];factory=k.startswith(industry);sacred=k=='mosque'
    ox,oy,oz=p[:,:3].min(0).astype(int)-[7,4,7]
    nx0,ny0,nz0=p[:,:3].max(0).astype(int)-[ox,oy,oz]+[8,3,8]
    v=np.zeros((ny0,nz0,nx0),'u2')
    x,y,z,b=p.T;v[y-oy,z-oz,x-ox]=b
    rect=np.s_[oz-t.START:oz-t.START+nz0,ox-t.START:ox-t.START+nx0]
    ground=h[rect];occ=v>0
    med=int(np.median(ground[occ.any(0)]))
    f=max(3,med-oy)
    if k in ('barrackdbl_02','barracksngl_01','basebarracks','lrgstrgopen02','midfactorybuilding'):f+=1
    if k=='house_small_ruin':
        original=occ.any(0)
        patch=filled(original)&~occ[f+1:f+3].any(0)
        v[f,patch]=sid('sandstone')
        r['program']='open ruin'
        return as_points(v,ox,oy,oz)
    solid=occ[f+1:f+5].sum(0)
    height=np.where(occ.any(0),ny0-1-np.argmax(occ[::-1],axis=0),0)
    # Preserve passages through wings. Surfaces at waist height distinguish arcades from enclosed bays.
    wall=solid>=2
    plan=filled(wall)
    roof=(height>=f+4)
    extra_floor=filled(roof,1)&ndi.binary_dilation(plan,iterations=1)
    if (plan&~wall).sum()<30:plan|=filled(roof,1)
    if factory:
        plan=ndi.binary_opening(filled(roof,2),iterations=3)
    elif sacred:
        plan=filled(occ[f].copy()|occ[f+1],2)
        if plan.sum()<650:plan=filled(roof,3)
    elif k.startswith(('office','gas_station','service_station')):plan|=ndi.binary_opening(extra_floor)
    if not plan.any():plan=roof
    foot=main(plan)
    if foot.sum()<55:foot=main(filled(roof,3))
    inner=ndi.binary_erosion(foot)
    middle=ndi.binary_erosion(inner)
    n=storeys.get(k,1)
    rises=risers.get(k,[5]*(n-1))
    offsets=np.cumsum([0]+rises).tolist()
    f0=oy+f
    obstacle=obstacles[rect]-(occ[f+1:f+4].any(0)).astype('i2')>0
    chosen=select_door(foot,inner,ground,f0,street[rect],obstacle,solid,k)
    if chosen is None:
        foot=main(filled(roof,3));inner=ndi.binary_erosion(foot);middle=ndi.binary_erosion(inner)
        chosen=select_door(foot,inner,ground,f0,street[rect],obstacle,solid,k)
    if not chosen:raise ValueError(('no threshold',r['id'],k))
    score,ex,ez,nx,nz=chosen
    r.update(floor=f0,normal=[nx,nz],entry=[ex+ox,f0+1,ez+oz],inside=[ex+ox-3*nx,f0+1,ez+oz-3*nz])
    zz,xx=np.indices(foot.shape)
    elev=height-f
    hall=(k.startswith(('office','hotel')) or factory)
    # Preserve the side facing the street and the original cornice, rather than reskinning a bounding box.
    palette=['smooth_sandstone','white_terracotta','smooth_quartz','cut_sandstone','light_gray_concrete']
    facade=palette[(sum(map(ord,k))+r['id']//4)%len(palette)]
    accent='cyan_terracotta' if hall else 'terracotta' if r['id']%2 else 'stripped_dark_oak_log[axis=y]'
    if k=='hotel_jala':facade='white_concrete';accent='cyan_terracotta'
    if not factory and not sacred:
        y,z,x=np.nonzero(v);a,b,c=np.floor(coords(row,np.column_stack((x+ox,y+oy,z+oz)))).astype(int).T
        rel=y-f;band=np.array(offsets)[np.clip(np.searchsorted(offsets,rel,'right')-1,0,n-1)]
        dy=rel-band
        # Distinct windows with plaster piers, inset stone string courses and retained balcony outlines.
        along=np.where((np.abs(a)>=np.percentile(abs(a),77)),c,a)
        mask=(dy>=2)&(dy<=3)&(along%5<3)&(y<height[z,x])&(rel>0)
        glass=np.isin(v[y,z,x],[sid('light_gray_stained_glass'),sid('gray_stained_glass')])
        v[y,z,x]=sid(facade)
        v[y[dy==0],z[dy==0],x[dy==0]]=sid('polished_andesite' if hall else 'cut_sandstone')
        v[y[rel<=0],z[rel<=0],x[rel<=0]]=sid('stone_bricks')
        v[y[mask|glass],z[mask|glass],x[mask|glass]]=sid('cyan_stained_glass' if hall else 'gray_stained_glass')
        bands=(y==height[z,x])&(rel>=3)
        v[y[bands],z[bands],x[bands]]=sid('smooth_stone' if hall else 'cut_sandstone')
    # Leave the original roof open where the original was open. Multi-storey flats use the common core.
    floors=[foot]
    for off in offsets[1:]:
        shell=main(filled(foot&(elev>=off+4),1)&foot)
        floors.append(shell)
    stairs=None
    if n>1:
        safe=ndi.binary_erosion(floors[-1])&inner
        stairs=flight(safe,max(rises),ex,ez,nx,nz)
        if not stairs:
            stairs=flight(floors[-1]&inner,max(rises),ex,ez,nx,nz)
        if not stairs and n==2:stairs=flight(floors[-1]&inner,max(rises),ex,ez,nx,nz,True)
        if not stairs:raise ValueError(('stair footprint',r['id'],k,int(safe.sum())))
    ground[foot]=np.minimum(f0,ground[foot])
    envelope[rect][foot]=np.maximum(envelope[rect][foot],height[foot]+oy)
    room_type='hall' if sacred else 'workshop' if factory else 'hotel' if 'hotel' in k else 'office' if hall else 'flat'
    r.update(program=room_type,storeys=n,route=[],stairRuns=[],furnishings=0)
    protected=np.zeros_like(foot)
    if stairs:
        _,sx,sz,dx,dz=stairs
        def uv(u,w):return (sz+dz*u+dx*w,sx+dx*u+dz*w)
        for u in range(max(rises)+4):
            for w in range(7):protected[uv(u,w)]=True
    # Threshold and immediate interior landing are kept free of furnishings on all levels.
    along=(xx-ex)*nx+(zz-ez)*nz;across=(zz-ez)*nx-(xx-ex)*nz
    lobby=(along>=-6)&(along<=4)&(across>=-1)&(across<=2)
    protected|=lobby
    path=np.zeros_like(foot)
    if stairs:
        cz,cx=uv(0,2)
        cv2.line(path.view('u1'),(ex-3*nx,ez-3*nz),(cx,cz),1,3)
        protected|=path
    for j,(off,floormask) in enumerate(zip(offsets,floors)):
        base=f+off
        interior=ndi.binary_erosion(floormask)
        deep=ndi.binary_erosion(interior)
        szs,xxs=np.nonzero(interior)
        if not len(szs):raise ValueError(('empty',k))
        run=xxs.ptp() if hasattr(xxs,'ptp') else np.ptp(xxs)
        xlong=run>=np.ptp(szs)
        u,w=(xx,zz) if xlong else (zz,xx)
        turn=np.deg2rad(r['angle']-round(r['angle']/90)*90)
        if abs(turn)>.001:
            a=np.rint(np.cos(turn)*xx+np.sin(turn)*zz).astype(int)
            b=np.rint(np.cos(turn)*zz-np.sin(turn)*xx).astype(int)
            u,w=(a,b) if xlong else (b,a)
        wc=int(np.median(w[interior]));uc=int(np.median(u[interior]))
        rise=rises[j] if j<n-1 else min(6,int(np.median(height[interior]))-base)
        ceiling=base+max(4,rise)
        # Original nave partitions, factory trusses and open sides remain. Flats get functional cores.
        if not (sacred or factory):
            for sy in range(base+1,min(ceiling,ny0-1)):
                use=interior&(height>sy)
                v[sy,use]=0
            if j+1<n:v[ceiling,floors[j+1]]=sid('smooth_stone')
        tile='polished_andesite' if factory else 'smooth_sandstone' if sacred else 'smooth_stone' if hall else 'birch_planks'
        v[base,floormask]=sid(tile)
        if factory:
            v[base,interior&(abs(w-wc)==4)]=sid('yellow_terracotta')
        elif sacred:
            prayer=interior&(zz<ez-6)&(abs(xx-ex)<15)
            # Open a recessed break in the central screen to connect the forecourt with the nave.
            portal=(abs(xx-ex)<=1)&(zz>=ez-11)&(zz<=ez)
            v[f+1:f+5,portal]=0
            v[f,portal]=sid('cut_sandstone')
            r['destination']=[ex+ox,f0+1,ez+oz-20]
            v[base,prayer]=sid('cyan_wool')
            v[base,prayer&((zz%4==0)|(abs(xx-ex)%7==0))]=sid('yellow_terracotta')
            v[base,prayer&(zz%4==1)]=sid('warped_planks')
            # Main hall has an open central aisle, arcaded side bays and high clerestory lamps.
            for i in [-12,-7,7,12]:
                for b in [14,22,30]:
                    iz,ix=ez-b,ex+i
                    if iz<1 or not deep[iz,ix]:continue
                    roof_ids=np.flatnonzero(occ[f+6:,iz,ix])
                    if not len(roof_ids):continue
                    end=f+6+int(roof_ids[0])
                    v[f+1:end,iz,ix]=sid('quartz_pillar[axis=y]')
                    v[f+1,iz,ix]=sid('chiseled_sandstone')
                    v[end-2:end,iz,ix]=sid('cut_sandstone')
                    v[end-3,iz,ix]=sid('sea_lantern')
                    v[f+3,iz,ix]=sid('ochre_froglight[axis=y]')
            # Pendant clusters hang from the existing ceiling, clear of the central aisle.
            for dz in (17,25,33):
                iz=ez-dz
                for dx in (-3,3):
                    ix=ex+dx
                    roof=np.flatnonzero(v[f+5:,iz,ix])
                    if not len(roof) or roof[0]<2:continue
                    v[f+6:f+5+roof[0],iz,ix]=sid('chain[axis=y,waterlogged=false]')
                    v[f+5,iz,ix]=sid('waxed_cut_copper')
                    v[f+4,iz,ix]=sid('ochre_froglight[axis=y]')
                    for i,j0 in ((1,0),(-1,0),(0,1),(0,-1)):
                        v[f+5,iz+i,ix+j0]=sid('cut_sandstone')
            v[base,prayer&(abs(xx-ex)==4)&((zz-ez+1)%8==0)]=sid('sea_lantern')
        else:
            corridor=abs(w-wc)<=1
            v[base,interior&corridor]=sid('blue_terracotta' if hall else 'stripped_spruce_log[axis=y]')
            v[base,interior&(abs(w-wc)==2)]=sid('cut_sandstone')
            # Each room has a doorway at the aisle. Keep end access around the stairwell.
            wide=(w[interior].max()-w[interior].min())>11
            bays=(u-uc+4)%9
            allowed=interior&~protected
            part=allowed&(bays==0)&(abs(w-wc)>2)&wide
            side=allowed&(abs(w-wc)==3)&(bays>=2)&(bays<=7)&wide
            full=part|side
            for sy in range(base+1,min(ceiling,ny0-1)):
                v[sy,full&(height>sy)]=sid('white_terracotta' if sy!=base+1 else 'spruce_planks')
                if sy==base+2:v[sy,side&(bays>=4)&(bays<=6)&(height>sy)]=sid('light_blue_stained_glass')
            available=allowed&~full&~corridor&(height>=base+4)&(v[base+1]==0)
            for wz in (-1,1):
                for us in range(int(u[interior].min()+1),int(u[interior].max()),9):
                    sites=available&(u>=us)&(u<us+7)&((w-wc)*wz>=(4 if wide else 2))
                    zs,xs=np.nonzero(sites)
                    if not len(zs):continue
                    i=np.argmax(5*wz*(w[zs,xs]-wc)-np.abs(u[zs,xs]-us-2))
                    iz,ix=int(zs[i]),int(xs[i])
                    def put(a,b,dy,mat):
                        zz1,xx1=(iz+b*wz,ix+a) if xlong else (iz+a,ix+b*wz)
                        if 0<=zz1<nz0 and 0<=xx1<nx0 and available[zz1,xx1] and v[base+dy,zz1,xx1]==0:
                            v[base+dy,zz1,xx1]=sid(mat);r['furnishings']+=1
                    face=('south' if wz>0 else 'north') if xlong else ('east' if wz>0 else 'west')
                    if hall and (j==0 or 'office' in k):
                        for a in [-1,0,1]:put(a,0,1,'smooth_quartz' if a==0 else 'dark_oak_planks')
                        put(0,0,2,'black_concrete');put(0,-2,1,stair('spruce',dict(south='north',north='south',east='west',west='east')[face]))
                    elif (us+j+r['id'])%3==0 or 'hotel' in k:
                        put(0,0,1,'white_wool');put(0,-1,1,'cyan_wool' if j%2 else 'red_wool')
                        put(1,0,1,'dark_oak_planks');put(1,0,2,'shroomlight')
                    else:
                        for a in (-1,0,1):put(a,0,1,stair('spruce',face))
                        put(0,-2,1,slab('dark_oak'))
                    put(2,0,1,'bookshelf');put(2,0,2,'bookshelf')
            if not r['furnishings']:
                iz,ix=np.nonzero(available)
                for a in range(min(3,len(ix))):v[base+1,iz[a],ix[a]]=sid('bookshelf');r['furnishings']+=1
        if factory:
            # Low loading stacks and shelf ends, leaving the central crane aisle clear.
            for du in range(-24,25,11):
                for dw in (-10,10):
                    stack=deep&~protected&(abs(u-uc-du)<3)&(abs(w-wc-dw)<2)&(v[base+1]==0)
                    v[base+1,stack]=sid('stripped_spruce_log[axis=y]')
                    v[base+2,stack&(u%4!=0)]=sid('spruce_planks');r['furnishings']+=int(stack.sum())
        if not (sacred or factory):
            # Interior sconces stay visible when the storey above replaces the ceiling tile.
            inset=deep&~protected&side&(bays==3)&(v[base+2]==sid('white_terracotta'))
            v[base+2,inset]=sid('ochre_froglight[axis=y]')
            trim=deep&~protected&(abs(w-wc)==2)&((u-uc)%9==0)&(v[base+1]==0)
            v[base,trim]=sid('ochre_froglight[axis=y]')
        if factory:
            v[base,deep&~protected&(abs(w-wc)==4)&((u-uc)%8==0)&(v[base+1]==0)]=sid('sea_lantern')
        if not sacred:
            # Illuminate real roof or ceiling blocks only. No suspended light panels.
            for sy in range(base+4,min(base+(15 if factory else 8),ny0)):
                lamp=deep&(u%7==3)&(w%7==3)&(v[sy-1]==0)&(v[sy]!=0)
                v[sy,lamp]=sid('sea_lantern')
    if stairs:
        for j,rise in enumerate(rises):
            base=f+offsets[j];sgn=1 if j%2==0 else -1
            start=2 if sgn==1 else 1+rise
            angle=('east' if sgn==1 else 'west') if dx else ('south' if sgn==1 else 'north')
            lane=1 if j%2==0 else 4
            steps=[]
            for step in range(rise):
                u=start+sgn*step
                for b in (lane,lane+1):
                    iz,ix=uv(u,b)
                    v[base+step+1:base+step+5,iz,ix]=0
                    if step>0:v[base+step,iz,ix]=sid('smooth_sandstone')
                    v[base+step+1,iz,ix]=sid(stair('smooth_sandstone',angle))
                    if b==lane:steps.append([ix+ox,oy+base+step+1,iz+oz,angle])
                iz,ix=uv(u,3)
                v[base+1:base+rise,iz,ix]=sid('cut_sandstone')
                if step==rise//2:v[base+2,iz,ix]=sid('sea_lantern')
            iz,ix=uv(start+sgn*rise,lane)
            v[base+rise,iz,ix]=sid('polished_andesite')
            v[base+rise+1:base+rise+4,iz,ix]=0
            # A full-width gallery around the stair opening connects both lanes on the return.
            r['stairRuns'].append(steps)
            r['route'].append([ix+ox,oy+base+rise+1,iz+oz])
    # Recessed doorway, stone threshold and lintel, with a two- to five-wide landing.
    width=5 if sacred or factory else 3 if hall else 2
    first=-(width-1)//2+int(width==2)
    port=(along>=-4)&(along<=3)&(across>=first)&(across<first+width)
    v[f,port]=sid('polished_andesite' if hall else 'cut_sandstone')
    v[f+1:f+(5 if factory or sacred else 4),port]=0
    ground[port]=np.minimum(ground[port],f0)
    if not (factory or sacred):
        posts=(along==0)&((across==first-1)|(across==first+width))&~protected
        v[f+1:f+4,posts]=sid(accent)
        lintel=(along==0)&(across>=first-1)&(across<=first+width)
        v[f+4,lintel]=sid(accent)
        v[f+4,ez,ex]=sid('sea_lantern')
    r['passage']=[[int(x+ox),int(z+oz)] for z,x in zip(*np.nonzero(port))]
    r['doorScore']=round(float(score),1)
    r['outside']=[int(ex+ox+3*nx),int(f0+1),int(ez+oz+3*nz)]
    return as_points(v,ox,oy,oz)

def as_points(v,x0,y0,z0):
    y,z,x=np.nonzero(v)
    return np.column_stack((x+x0,y+y0,z+z0,v[y,z,x])).astype('i2')
