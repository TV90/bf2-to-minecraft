"""Mount the local mod archive set and resolve what the chosen level actually references."""
from bfdata import *
from collections import Counter
import csv,json,shutil
from pathlib import Path
def extract(mod, level, out):
    out.mkdir(exist_ok=True,parents=True)
    raw=out/'BF2'
    manifest=out/'layout.json'
    if manifest.exists() and json.loads(manifest.read_text('utf8'))['level']!=level.lower():
        raise ValueError('Reference directory belongs to another level')
    A=Archives(mod,level,raw); R=Registry(A); LEVEL=A.level
    for p in A.files:
        if p.startswith(LEVEL): A.save(p)
    for p in (A.folder/'Info').glob('*'):
        if p.is_file():
            dst=raw/LEVEL/'info'/p.name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    st=placements(A.read(LEVEL+'staticobjects.con'))
    vg=placements(A.read(LEVEL+'overgrowth/overgrowthcollision.con')) if LEVEL+'overgrowth/overgrowthcollision.con' in A.files else []
    roads=placements(A.read(LEVEL+'compiledroads.con')) if LEVEL+'compiledroads.con' in A.files else []
    def save_if_found(p):
        if p and p in A.files:A.save(p)
    fx_kinds={'sound','effectbundle','particlesystem','projectile','emitter','pointlight','triggable','spring','triggereffect','targetobject'}
    missing=set();meshset=set();sources=set();prefabs={};matpaths={};flat_materials=[]
    def gather_template(n, m, parents, active_piece, active_matrix, pieces):
        if n in parents:return
        obj=R.objs.get(n,{})
        for p in R.source.get(n,()):
            sources.add(p)
        if R.kind.get(n) in fx_kinds:return
        geo=obj.get('geo')
        path=R.meshpath(geo) if geo else None
        if geo and not path:missing.add((n,geo))
        if path:
            meshset.add(path)
            active_piece={'mesh':path,'name':n,'matrix':m.tolist(),'parts':{}}
            pieces.append(active_piece);active_matrix=m
        if active_piece is not None and active_piece['mesh'].endswith('.bundledmesh') and 'part' in obj:
            active_piece['parts'][str(int(obj['part']))]=(np.linalg.inv(active_matrix)@m).round(9).tolist()
        col=obj.get('col')
        if col:
            colp=A.resolve(path or next(iter(R.source.get(n,[])),''),'meshes/'+col+'.collisionmesh')
            save_if_found(colp)
        for child in obj.get('children',[]):
            gather_template(child['name'],m@transform(child['pos'],child['rot']),parents|{n},active_piece,active_matrix,pieces)

    for n in sorted({x['name'] for x in st+vg}):
        pieces=[];gather_template(n,np.eye(4),set(),None,np.eye(4),pieces);prefabs[n]=pieces
    for path in sources:A.save(path)
    for p in sorted(meshset):
        A.save(p)
        for ext in ('.occ','.collisionmesh'): save_if_found(p.rsplit('.',1)[0]+ext)
        attrs,indices,groups=mesh(A.read(p),p)
        for group in groups:
            for lod in group:
                for mat in lod:
                    for tex in mat['maps']:
                        if tex not in matpaths:
                            q=A.resolve(p,tex.removeprefix('content/'),('','.dds','.tga'))
                            matpaths[tex]=q;save_if_found(q)
    for rr in roads:
        roadcon='objects/roads/splines/'+rr['name']+'.con';save_if_found(roadcon)
        if roadcon in A.files:
            for tex in re.findall(r'(?im)^RoadTemplateTexture.SetTextureFile\s+"([^"]+)',A.read(roadcon).decode('latin1')):
                save_if_found(A.resolve(roadcon,tex,('','.dds')))
        readroad(A.read(rr['mesh']))
    config=A.read(LEVEL+'heightdata.con').decode('latin1')
    reg=r'(?is)heightmapcluster.addHeightmap\s+Heightmap\s+(-?\d+)\s+(-?\d+).*?heightmap.setSize\s+(\d+)\s+(\d+).*?heightmap.setScale\s+(\S+).*?heightmap.setBitResolution\s+(\d+).*?heightmap.loadHeightData\s+(\S+)'
    tiles=[dict(dx=int(x),dz=int(z),n=int(nx),nz=int(nz),scale=num3(scale),bits=int(bits),src=key(src)) for x,z,nx,nz,scale,bits,src in re.findall(reg,config)]
    assert sum(t['dx']==t['dz']==0 for t in tiles)==1
    sea=float(re.search(r'(?im)^heightmapcluster.setSeaWaterLevel\s+(\S+)',config).group(1))
    data=A.read(LEVEL+'terraindata.raw');off=57
    for _ in range(4):off=data.index(b'\n',off)+1
    off+=56; count=struct.unpack_from('<I',data,off)[0];off+=4;layer=[]
    for _ in range(count):
        end=data.index(b'\n',off);name=key(data[off:end].decode());off=end+19;layer.append(name)
        for ext in ('.dds','_side.dds','_normal.dds'):save_if_found(name+ext)
    layout=dict(level=level.lower(),sea=sea,terrain=tiles,layers=layer,st=st,vg=vg,roads=roads,prefabs=prefabs,materials=matpaths)
    manifest.write_text(json.dumps(layout,separators=(',',':')),'utf8')
    with (out/'sources.csv').open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.writer(file);writer.writerow(['path','archive','member','bytes','CRC32'])
        for p in sorted(A.saved):
            arc,i=A.files[p];writer.writerow([p,arc,i.filename,i.file_size,format(i.CRC,'08x')])
    report=dict(level=level,sea=sea,terrainTiles=len(tiles),layers=layer,static=len(st),overgrowth=len(vg),roads=dict(Counter(r['name'] for r in roads)),meshes=len(meshset),sourceFiles=len(A.saved),withoutGeometry=dict(Counter(r['name'] for r in st if not prefabs[r['name']])),unresolvedGeometry=sorted(missing),unresolvedMaterial=[k for k,v in matpaths.items() if not v])
    (out/'extraction.json').write_text(json.dumps(report,indent=2),'utf8')
    for z in A.sources.values():z.close()
    print(json.dumps(report),flush=True)
