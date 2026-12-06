"""Export one native Sponge v2 blueprint per placed structure/child variant in the source level."""
import json,io,gzip,os,tempfile
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import nbtlib as n
import terrain as t
import geometry
from blocks import names
from scenery import structure_volume,skypos

def encode(volume):
    used,idx=np.unique(volume,return_inverse=True);idx=idx.ravel();size=1+(idx>=128).astype(int);offset=np.cumsum(size)-size
    data=np.empty(int(size.sum()),'u1');data[offset]=((idx&127)|((idx>=128)*128)).astype('u1')
    wide=idx>=128;data[offset[wide]+1]=(idx[wide]>>7).astype('u1')
    h,l,w=volume.shape
    value=n.File({'Version':n.Int(2),'DataVersion':n.Int(3465),'Width':n.Short(w),'Length':n.Short(l),'Height':n.Short(h),'Offset':n.IntArray([0,0,0]),'PaletteMax':n.Int(len(used)),'Palette':n.Compound({'minecraft:'+names[int(k)]:n.Int(i) for i,k in enumerate(used)}),'BlockData':n.ByteArray(data.view('i1')),'BlockEntities':n.List[n.Compound](),'Entities':n.List[n.Compound]()},root_name='Schematic')
    buf=io.BytesIO();value.write(buf);encoded=gzip.compress(buf.getvalue(),mtime=0)
    check=n.File.parse(io.BytesIO(gzip.decompress(encoded)));assert int(check['Width'])*int(check['Length'])*int(check['Height'])==len(idx)
    return encoded
def export(ref,world,out):
    layout=json.loads((ref/'layout.json').read_text('utf8'));plan=json.loads((world/'bf2/layout.json').read_text('utf8'))
    if layout['level']!=plan['source']:raise ValueError('Save and source do not match')
    t.layout=layout;t.SCALE=plan['scale'];t.SEA=plan['sea'];t.CENTER=plan['start']+plan['width']/2;t.peak_k=plan['peakCompression']
    geometry.configure(ref,layout,skypos)
    placed={}
    for obj in plan['objects']:
        row=layout['st'][obj['id']-1];name=row['name']+('-no-children' if row.get('disable_children') else '')
        placed.setdefault(name,[]).append(obj)
    out.parent.mkdir(exist_ok=True,parents=True);index={}
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        temp=Path(folder)/'blueprints.zip'
        with ZipFile(temp,'w',compression=ZIP_DEFLATED) as z:
            for name,group in sorted(placed.items()):
                obj=group[0];row=layout['st'][obj['id']-1];low,vol,mode=structure_volume(row)
                if 'mountedBlocks' in obj:
                    from blocks import sid
                    points=obj['mountedBlocks'];xyz=np.array([p[:3] for p in points]);low=xyz.min(0);w,h,l=xyz.max(0)-low+1
                    vol=np.zeros((h,l,w),'u2');x,y,pos_z=(xyz-low).T;vol[y,pos_z,x]=[sid(p[3]) for p in points]
                z.writestr(name+'.schem',encode(vol))
                index[name]=dict(count=len(group),firstInstance=obj['id'],firstBlockOrigin=low.astype(int).tolist(),sourcePosition=row['pos'],sourceRotation=row['rot'],sizeXYZ=[vol.shape[2],vol.shape[0],vol.shape[1]],mode=mode)

            z.writestr('index.json',json.dumps(index,indent=1))
        with ZipFile(temp) as z:
            if z.testzip() is not None or len(z.namelist())!=len(index)+1:raise ValueError('Bad blueprint archive')
        os.replace(temp,out)
    print('Verified native schematics',len(index),'instances',sum(len(v) for v in placed.values()),out,flush=True)
