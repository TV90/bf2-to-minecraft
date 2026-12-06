"""Rasterize authored BF2 mesh and UVs into Minecraft blocks in world orientation."""
import ctypes as ct
import os
import sys
from PIL import Image
from scipy import ndimage as ndi
from pathlib import Path
from functools import lru_cache
import numpy as np
from bfdata import mesh
from blocks import names,ids,bar
HERE=Path(__file__).resolve().parent
def configure(ref, layout_data, transform_to_world):
    global SRC, layout, skypos
    SRC=ref/'BF2'; layout=layout_data; skypos=transform_to_world
    texture.cache_clear(); geom.cache_clear(); template.cache_clear()


T=256
white=np.full((T,T,4),255,'u1')

@lru_cache(260)
def texture(raw):
    f=layout['materials'].get(raw)
    if not f:return white
    return np.ascontiguousarray(Image.open(SRC/f).convert('RGBA').resize((T,T),Image.Resampling.BOX),dtype='u1')
@lru_cache(1)
def rasterizer():
    suffix = '.dll' if os.name == 'nt' else '.dylib' if sys.platform == 'darwin' else '.so'
    library = HERE / ('raster' + suffix)
    try:
        paint = ct.CDLL(str(library)).paint
    except OSError as error:
        raise RuntimeError(f'Build {library.name} from scripts/raster.cpp using the README commands') from error
    ptr, integer = ct.c_void_p, ct.c_int
    paint.argtypes = [ptr,ptr,integer,integer,integer,integer,ptr,ptr,ptr,ptr,
                      integer,integer,integer,integer,ptr,ptr]
    paint.restype = None
    return paint
def pointer(a):return ct.c_void_p(a.ctypes.data)
# These RGB thresholds correspond to source texels. Their output blocks are deliberately
# lighter, less rusty materials than the original BF2 diffuse map.
@lru_cache(4)
def colors(family):
    points=[(20,22,22,'gray_concrete'),(48,50,48,'cyan_terracotta'),(76,77,72,'polished_andesite'),(102,103,98,'stone'),(124,125,119,'light_gray_concrete'),(150,150,143,'smooth_stone'),(179,178,168,'smooth_stone'),(206,205,196,'white_terracotta'),(234,233,227,'white_concrete'),
            (77,70,56,'light_gray_terracotta'),(110,99,70,'cut_sandstone'),(151,135,95,'sandstone'),(172,156,115,'cut_sandstone'),(133,83,53,'bricks'),(96,47,36,'red_terracotta'),(128,58,45,'red_terracotta'),(164,44,33,'red_concrete'),(173,125,44,'yellow_terracotta'),(188,153,46,'yellow_concrete'),(68,85,55,'green_terracotta'),(47,73,43,'green_concrete'),(62,80,83,'cyan_terracotta'),(63,83,119,'blue_terracotta'),(53,67,127,'blue_concrete'),(121,148,153,'light_gray_stained_glass')]
    if family=='tower':
        points=[(20,22,22,'polished_andesite'),(57,55,49,'andesite'),(82,81,73,'light_gray_concrete'),(106,105,91,'smooth_stone'),(132,129,109,'smooth_stone'),(160,153,126,'white_terracotta'),(191,186,162,'white_concrete'),(221,219,201,'white_concrete')]
    if family=='wood':
        points=[(36,31,24,'dark_oak_planks'),(80,66,47,'spruce_planks'),(123,103,72,'oak_planks'),(185,159,105,'oak_planks')]
    xyz=np.indices((32,32,32)).reshape(3,-1).T.astype('f4')*8+4
    p=np.array([r[:3] for r in points],'f4');nearest=((xyz[:,None]-p)**2).sum(-1).argmin(axis=1)
    side=[r[3] for r in points]; roof=dict(stone='polished_andesite',gray_concrete='polished_deepslate',cyan_terracotta='gray_concrete',light_gray_stained_glass='polished_andesite')
    top=[roof.get(k,k) for k in side] if family=='industry' else side
    return np.ascontiguousarray(np.array([[ids[v] for v in li] for li in (side,top)],'u1')[:,nearest])
@lru_cache(180)
def geom(path):return mesh((SRC/path).read_bytes(),path)
@lru_cache(160)
def template(name,children=True):
    result=[]
    for part in layout['prefabs'][name]:
        if not children and part['name']!=name:continue
        path=part['mesh'];attrs,idx,groups=geom(path);p=attrs[0].copy()
        if part.get('parts') and 2 in attrs:
            for k,m in part['parts'].items():
                active=attrs[2][:,0]==int(k);mx=np.asarray(m);p[active]=p[active]@mx[:3,:3].T+mx[:3,3]
        mx=np.array(part['matrix']);p=p@mx[:3,:3].T+mx[:3,3]
        for m in groups[0][0]:
            if not m['ic']:continue
            sl=slice(m['vs'],m['vs']+m['vc']);f=np.ascontiguousarray(idx[m['ist']:m['ist']+m['ic']].reshape(-1,3),'i4')
            v=np.zeros((m['vc'],9),'f4');v[:,:3]=p[sl]
            for j in range(3):
                uv=attrs.get(5+256*j)
                if uv is not None:v[:,3+2*j:5+2*j]=uv[sl,:2]
            result.append((v,f,m,part['name']))
    return result

def material(m,name,part):
    maps=m['maps'];tech=m['tech'].lower()
    hasdetail=m['fx'].lower()=='staticmesh.fx' and 'basedetail' in tech and len(maps)>1 and 'specularlut' not in maps[1]
    active=maps[1] if hasdetail else (maps[0] if maps else '')
    alpha=(2 if hasdetail else 1) if m['alpha'] in (1,2) or 'alphatest' in tech or 'alphablend' in tech else 0
    fam='tower' if 'coolingtower' in name else 'wood' if any(t in name for t in ('plankstack','woodencrate','pallet','cabledrum')) else 'industry'
    fixed=0;mode=0
    if ('wirefence' in name and 'alpha' in active) or ('alpha' in active and name.startswith(('mi_guard','chimney','silo','mi_plane_stair'))):
        fixed=ids[bar(0)];mode=6
    if name.startswith('ladder_') or part.startswith('ladder_'):fixed=ids[bar(0)];mode=8
    if 'glass' in active or 'window' in active:fixed=ids['light_gray_stained_glass'];mode=8
    if 'light' in active and ('floodlight' in name or 'lamppost' in name):fixed=ids['sea_lantern']
    return (texture(maps[0]) if maps else white,texture(active) if hasdetail else white,texture(maps[2]) if hasdetail and 'dirt' in tech and len(maps)>2 else white,colors(fam),alpha,fixed,mode)
def connect_bars(vol):
    bit=vol==ids[bar(0)]
    if not bit.any():return
    full=vol!=0;mask=np.zeros(vol.shape,'u1')
    mask[:,1:,:]|=full[:,:-1,:].astype('u1')
    mask[:,:,:-1]|=full[:,:,1:].astype('u1')<<1
    mask[:,:-1,:]|=full[:,1:,:].astype('u1')<<2
    mask[:,:,1:]|=full[:,:,:-1].astype('u1')<<3
    vol[bit]=ids[bar(0)]+mask[bit]
def voxel(name,row,pose=None):
    paint=rasterizer()
    rot,origin=skypos(row) if pose is None else pose; geometry=template(name,not row.get("disable_children",False))
    vv=[]
    for v,f,m,part in geometry:
        a=v.copy();a[:,:3]=v[:,:3]@rot.T+origin;vv.append(a)
    lower=np.floor(np.min([v[:,:3].min(0) for v in vv],axis=0)).astype(int)
    upper=np.floor(np.max([v[:,:3].max(0) for v in vv],axis=0)).astype(int)
    nx,ny,nz=upper-lower+1;vol=np.zeros((ny,nz,nx),'u1');weights=np.zeros_like(vol)
    for v,(_,f,m,part) in zip(vv,geometry):
        v[:,:3]-=lower;base,detail,dirt,lut,alpha,fixed,mode=material(m,name,part)
        paint(pointer(v),pointer(f),len(f),nx,ny,nz,pointer(base),pointer(detail),pointer(dirt),pointer(lut),T,alpha,fixed,mode,pointer(vol),pointer(weights))
    if not vol.any():
        # Some BF2 wreck materials store reflectance rather than opacity in their diffuse alpha.
        for v,(_,f,m,part) in zip(vv,geometry):
            base,detail,dirt,lut,_,fixed,mode=material(m,name,part)
            paint(pointer(v),pointer(f),len(f),nx,ny,nz,pointer(base),pointer(detail),pointer(dirt),pointer(lut),T,0,fixed,mode,pointer(vol),pointer(weights))
    # Crop bounds to actual nontransparent geometry, keeping exact world placement.
    where=np.nonzero(vol)
    if not len(where[0]):return lower,vol
    slices=tuple(slice(k.min(),k.max()+1) for k in where)
    lower+=np.array([slices[2].start,slices[0].start,slices[1].start])
    return lower,np.ascontiguousarray(vol[slices])
