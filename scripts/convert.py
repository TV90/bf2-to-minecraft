"""One pass from the extracted layout into one independent single-player save."""
from pathlib import Path
from collections import Counter
import json,math,tempfile,shutil
import numpy as np
import cv2
from PIL import Image
import terrain as t
from blocks import sid,names
from scenery import instances
from anvil import regions,level

def build(ref,world,name,scale,sea,biome,game_jar):
    if world.exists():raise FileExistsError(f'Choose a new save directory: {world}')
    data=json.loads((ref/'layout.json').read_text('utf8'))
    h,top,cover,wet,pads=t.prepare(ref,data,scale,sea)
    print('Terrain',t.N,'surface',int(h.min()),int(h.max()),'roads',len(data['roads']),'pads',len(pads),flush=True)
    objects,details,modes,trees,clear=instances(ref,data,h,cover,wet,pads)
    print('Placed objects',modes,'foliage',trees,flush=True)
    rng=np.random.default_rng(7657)
    plants=np.zeros_like(top)
    sites=(top==sid('grass_block'))&~wet&(clear>=2.5)
    dice=rng.random(h.shape,dtype='f4')
    plants[sites&(dice<.056)]=sid('grass');plants[sites&(dice<.012)&(t.broad>.49)]=sid('fern')
    plants[sites&(dice<.0015)&(t.broad<.4)]=sid('dandelion')
    # An unobstructed point near the first characteristic industrial structure, or the nearest central clearing.
    preferred=next((r for r in details if r['name'].startswith('oil_pump_static')),None)
    if preferred:
        b=preferred['bounds'];x=(b[0]+b[3])//2;z=b[2]-10
    else:x=z=round(t.CENTER)
    z0=max(0,z-t.START-48);z1=min(t.N,z-t.START+49);x0=max(0,x-t.START-48);x1=min(t.N,x-t.START+49)
    yy,xx=np.nonzero((clear[z0:z1,x0:x1]>=3)&~wet[z0:z1,x0:x1])
    if not len(xx):yy,xx=np.nonzero((clear>=3)&~wet);z0=x0=0
    if not len(xx):raise ValueError('No dry spawn with headroom')
    ix0=xx+x0;iz0=yy+z0;i=np.argmin((ix0+t.START-x)**2+(iz0+t.START-z)**2);ix=int(ix0[i]);iz=int(iz0[i])
    spawn=[ix+t.START,int(h[iz,ix])+1,iz+t.START];plants[iz,ix]=0
    # Record actual emitted blocks at varied elevations, including at the map's edge and near roads.
    proof=[]
    for row,points in zip(details,objects[:len(details)]):
        order=points[:,1].argsort(kind='stable')
        sample=points[order[np.linspace(.2*len(order),.97*len(order),9).astype(int).clip(0,len(order)-1)]]
        row['samples']=[[int(x),int(y),int(z),names[b]] for x,y,z,b in sample]
    for zz in np.linspace(0,t.N-1,13,dtype=int):
        for xx in np.linspace(0,t.N-1,13,dtype=int):
            if clear[zz,xx]>1:
                proof.append([int(xx+t.START),int(h[zz,xx]),int(zz+t.START),names[top[zz,xx]]])
    source_height_samples=len(proof)
    for surface in t.surfaces:
        tag=surface['tag'];coords=np.column_stack(np.nonzero(cover==tag))
        if len(coords):
            for z,x in coords[np.linspace(0,len(coords)-1,min(12,len(coords))).astype(int)]:
                proof.append([int(x+t.START),int(h[z,x]),int(z+t.START),names[top[z,x]]])
    # The shot list uses actual source instances. Names are semantic roles in the survey, not coordinates.
    cameras=[]
    def camera(label,row,side,height):
        if not row:return
        b=row['bounds'];cx=(b[0]+b[3])/2;cz=(b[2]+b[5])/2
        tx=cx+side[0];tz=cz+side[1];ix=int(np.clip(tx-t.START,0,t.N-1));iz=int(np.clip(tz-t.START,0,t.N-1))
        cy=max(b[1]+2,min((b[1]+b[4])/2,h[int(np.clip(cz-t.START,0,t.N-1)),int(np.clip(cx-t.START,0,t.N-1))]+17))
        ey=max(float(h[iz,ix])+height,cy+height*.52)
        cameras.append(dict(name=label,eye=[round(tx,1),round(float(ey),1),round(tz,1)],look=[round(cx,1),round(float(cy),1),round(cz,1)]))
    for label,keys,side,height in [('01-industry',('oil_pump_static_01','lrgfactorybuilding'),(-28,-28),13),('02-tanks',('oilscistern','silo_','coolingtower'),(-100,-84),56),('03-rail',('train_engine','train_rail'),(-28,24),13),('04-bridge',('woodsteel_bridge_segment','lrg_stonebridge'),(25,-31),17),('05-village',('pagoda_','ch_house_'),(26,-28),16),('06-factory',('lrgfactorybuilding','lrgstrgbuilding'),(85,-91),48)]:
        chosen=next((r for k in keys for r in details if r['name'].startswith(k)),None)
        camera(label,chosen,side,height)
    runway=next((s for s in t.surfaces if 'airstrip' in s['name']),None)
    if runway:
        x,z=runway['x'],runway['z'];a=math.radians(runway['yaw']);v=np.array([math.sin(a),-math.cos(a)]);p=np.array([x,z]);e=p-v*107+np.array([-v[1],v[0]])*27
        cameras.append(dict(name='07-airstrip',eye=[float(e[0]),float(runway['y']+27),float(e[1])],look=[x,float(runway['y']),z]))
    for label,match in [('08-courtyard',lambda r:r['name']=='ch_house_01'),('09-farmyard',lambda r:r['name']=='ch_farm_03_v4')]:
        row=next((r for r in details if match(r) and 'entry' in r),None)
        if row:
            x,y,z=row['entry'];dx,dz=row['normal'];sx,sz=-dz,dx
            cameras.append(dict(name=label,eye=[x+dx*14+sx*5,y+4,z+dz*14+sz*5],look=[x-dx*2,y+2,z-dz*2]))
            if label=='08-courtyard':
                ix,iy,iz=row['inside'];cameras.append(dict(name='10-house-interior',eye=[x-dx*1.8+.5,y+1.4,z-dz*1.8+.5],look=[ix+.5,iy+1.0,iz+.5]))
    fences=[r for r in details if r['name'].startswith('wirefence') and 'groundedColumns' in r]
    if fences:
        fence=max(fences,key=lambda r:r['bounds'][4]-r['bounds'][1]);camera('11-hillside-fence',fence,(-10,-15),6)
    for label,match in [('12-market',lambda r:r['name']=='marketstand_1'),('13-green-woodland',lambda r:r['name']=='ch_farm_01_v3')]:
        camera(label,next((r for r in details if match(r)),None),(-13,-13) if label=='12-market' else (29,31),7 if label=='12-market' else 20)
    if not cameras:cameras=[dict(name='01-spawn',eye=[spawn[0]-20,spawn[1]+20,spawn[2]-20],look=spawn)]
    world.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=world.parent,prefix='bf2-stage-') as tmp:
        stage=Path(tmp)/'world';stage.mkdir()
        # Place dedicated posts after fence panels: both meet in the same edge voxel at this scale.
        solid_objects=objects[:len(details)]
        posts=[i for i,r in enumerate(details) if r['name'].startswith('fence_corrugated_pole_')]
        order=[i for i in range(len(details)) if i not in posts]+posts
        from biomes import datapack
        pack_id=datapack(stage,game_jar) if biome=='deep-green' else None
        total=regions(stage,t.START,h,top,wet,plants,[solid_objects[i] for i in order]+objects[len(details):],sea,biome)
        level(stage,name,spawn,pack_id)
        checks=stage/'bf2';checks.mkdir()
        report=dict(biome=biome,source=data['level'],name=name,scale=scale,width=t.N,start=t.START,sea=sea,sourceSea=data['sea'],groundRange=[int(h.min()),int(h.max())],sourceSpan=(data['terrain'][0]['n']-1)*data['terrain'][0]['scale'][0],peakCompression=t.peak_k,spawn=spawn,chunks=total,static=len(data['st']),modes=modes,vegetation=trees,roads=len(data['roads']),surfaces=t.surfaces,crossSections=t.sample_sections,sourceHeightSamples=source_height_samples,samples=proof,cameras=cameras,objects=details)
        center=next(v for v in data['terrain'] if v['dx']==v['dz']==0)
        report['sourceSpan']=(center['n']-1)*center['scale'][0]
        (checks/'layout.json').write_text(json.dumps(report,ensure_ascii=False,separators=(',',':')),'utf8')
        display(top,h,wet,cover,details,objects,stage,checks)
        stage.rename(world)
    print('Created',world,total,'chunks. Spawn',spawn,flush=True)
def display(top,h,wet,cover,details,objects,stage,checks):
    colors={'grass_block':(104,128,70),'dirt':(127,101,69),'coarse_dirt':(145,118,79),'packed_mud':(121,97,69),'sand':(212,197,149),'gray_concrete':(78,79,82),'smooth_stone':(166,166,161),'white_concrete':(226,222,211),'yellow_terracotta':(213,166,66),'deepslate':(77,80,84),'tuff':(117,123,111),'gravel':(140,135,126)}
    colors.update({k:(73,73,77) for k in names if 'blackstone_slab' in k})
    rgb=np.array([colors.get(k,(145,145,137)) for k in names],'u1')[top]
    dz,dx=np.gradient(h.astype('f4'));light=np.clip(1-.24*dx-.33*dz,.61,1.22)
    rgb=np.uint8(np.minimum(255,rgb*light[:,:,None]));rgb[wet]=(69,116,153)
    for i,p in enumerate(objects):
        if not len(p):continue
        x=p[:,0]-t.START;z=p[:,2]-t.START
        if i<len(details):rgb[z,x]=[126,124,122]
        else:rgb[z,x]=[50,92,55]
    image=Image.fromarray(rgb);image.thumbnail((1200,1200),Image.Resampling.LANCZOS);image.save(checks/'overview.png')
    image.resize((64,64),Image.Resampling.LANCZOS).save(stage/'icon.png')
