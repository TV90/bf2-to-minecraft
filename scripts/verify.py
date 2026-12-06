"""Read the delivered region data independently of the writer and compare to source evidence."""
from collections import Counter,defaultdict
from pathlib import Path
import io,json,struct,zlib
import numpy as np
import nbtlib as n
from bfdata import readroad

def get_values(bs):
    names=[]
    for entry in bs['palette']:
        name=str(entry['Name']).removeprefix('minecraft:')
        if 'Properties' in entry:name+='['+','.join(k+'='+str(v) for k,v in sorted(entry['Properties'].items()))+']'
        names.append(name)
    if len(names)==1:return names,None
    bits=max(4,(len(names)-1).bit_length());per=64//bits;i=np.arange(4096,dtype='u8')
    data=np.asarray(bs['data'],'u8')
    if len(data)!=(4096+per-1)//per:raise ValueError('Malformed block palette')
    idx=((data[i//per]>>((i%per)*bits))&((1<<bits)-1)).astype('u2')
    if idx.max()>=len(names):raise ValueError('Block palette index out of range')
    return names,idx
def verify(ref,world):
    d=json.loads((world/'bf2/layout.json').read_text('utf8'));source=json.loads((ref/'layout.json').read_text('utf8'))
    level=n.load(world/'level.dat')['Data'];start=d['start'];side=d['width'];sea=d['sea'];center=start+side/2;scale=d['scale']
    assert str(level['LevelName'])==d['name'] and d['source']==source['level'] and len(source['st'])==sum(d['modes'].values())
    assert int(level['DataVersion'])==3465 and str(level['WorldGenSettings']['dimensions']['minecraft:overworld']['generator']['type'])=='minecraft:flat'
    checks=defaultdict(list);expected_details={r['id']:r for r in d['objects']};passed=Counter();checked=Counter()
    def want(x,y,z,state,role):
        checks[(x//16,z//16)].append((x,y,z,state.partition('[')[0],role))
    for x,y,z,v in d['samples']:want(x,y,z,v,'terrain')
    for obj in d['objects']:
        assert source['st'][obj['id']-1]['name']==obj['name']
        assert obj['children']!=source['st'][obj['id']-1].get('disable_children',False)
        for x,y,z,v in obj['samples']:want(x,y,z,v,obj['id'])
    sx,sy,sz=d['spawn'];want(sx,sy,sz,'air','spawn');want(sx,sy+1,sz,'air','spawn')
    expected={(x,z) for x in range(start//16,(start+side)//16) for z in range(start//16,(start+side)//16)}
    seen=set();files=list((world/'region').glob('r.*.*.mca'))
    for file in files:
        blob=file.read_bytes();_,rx,rz,_=file.name.split('.');rx=int(rx);rz=int(rz);used={0,1}
        for j in range(1024):
            a=int.from_bytes(blob[4*j:4*j+4],'big');off=a>>8;size=a&255
            if not off:continue
            addr=(32*rx+j%32,32*rz+j//32)
            if addr not in expected:continue  # The client may generate void chunks beyond the authored square.
            if addr in seen or not size or 4096*(off+size)>len(blob) or any(s in used for s in range(off,off+size)):raise ValueError((file.name,addr,'region allocation'))
            used.update(range(off,off+size));seen.add(addr);p=off*4096;length=int.from_bytes(blob[p:p+4],'big')
            if not (1<length<=4096*size-4) or blob[p+4]!=2:raise ValueError((addr,'chunk header'))
            raw=zlib.decompress(blob[p+5:p+4+length]);cx,cz=addr
            samples=checks.get(addr,[])
            if not samples:
                # Every payload must read to the end and carry this exact chunk coordinate and full status.
                if b'\x03\x00\x04xPos'+struct.pack('>i',cx) not in raw or b'\x03\x00\x04zPos'+struct.pack('>i',cz) not in raw or b'minecraft:full' not in raw:raise ValueError(addr)
                continue
            ch=n.File.parse(io.BytesIO(raw));assert (int(ch['xPos']),int(ch['zPos']))==addr
            sections={int(s['Y']):s for s in ch['sections']};cache={}
            for x,y,z,v,role in samples:
                sec=sections.get(y//16);actual='air'
                if sec is not None and 'block_states' in sec:
                    if y//16 not in cache:cache[y//16]=get_values(sec['block_states'])
                    palette,indices=cache[y//16];i=(y%16)*256+(z%16)*16+(x%16)
                    actual=palette[0 if indices is None else indices[i]].partition('[')[0]
                checked[role]+=1;passed[role]+=int(actual==v)
    if seen!=expected:raise ValueError(('Missing chunks',len(expected-seen)))
    if passed['spawn']!=2 or passed['terrain']<.94*checked['terrain']:raise ValueError(('Terrain or spawn readback',dict((k,passed[k]) for k in ['spawn','terrain'])))
    missing=[(i,row['name']) for i,row in expected_details.items() if not passed[i]]
    if missing:raise ValueError(('No matching blocks at structure location',missing))
    for ordinal,road in enumerate(source['roads'],1):
        c,_,_=readroad((ref/'BF2'/road['mesh']).read_bytes())
        if not np.allclose(c,road['pos'],atol=.012):raise ValueError(('Road transform',road['name']))
        conf=ref/'BF2/objects/roads/splines'/(road['name']+'.con')
        if conf.is_file():
            import re
            match=re.search(r'(?im)^\s*RoadTemplate\.SetWidth\s+([0-9.]+)',conf.read_text('latin1'))
            if match:
                width=next(s['width'] for s in d['surfaces'] if s['tag']==ordinal)
                if abs(float(match.group(1))*scale-width)>1e-5:raise ValueError(('Road width',road['name'],width))
    tile=next(t for t in source['terrain'] if t['dx']==t['dz']==0)
    raw=np.fromfile(ref/'BF2'/tile['src'],'<u2' if tile['bits']==16 else 'u1').reshape(tile['nz'],tile['n'])
    # An independent four-corner interpolation of the level's native height map. Asphalt and slabs get a 1-block margin.
    errors=[]
    for x,y,z,v in d['samples'][:d['sourceHeightSamples']]:
        u=(x+.5-center)/scale/tile['scale'][0]+(tile['n']-1)/2
        w=-(z+.5-center)/scale/tile['scale'][2]+(tile['nz']-1)/2
        i=int(np.floor(u));j=int(np.floor(w));u-=i;w-=j
        bf=float((1-w)*((1-u)*raw[j,i]+u*raw[j,i+1])+w*((1-u)*raw[j+1,i]+u*raw[j+1,i+1]))*tile['scale'][1]
        val=sea+scale*(bf-source['sea']);hi=max(0,val-155);lo=max(0,-25-val)
        expect=val-hi+hi/(1+d['peakCompression']*hi)+lo-lo/(1+.03*lo)
        errors.append(abs(y-expect))
    if np.percentile(errors,95)>1.1:raise ValueError(('North/scale/source height mismatch',np.percentile(errors,95)))
    result=dict(level=d['name'],source=d['source'],chunks=len(seen),regions=len(files),sourceHeight95thError=round(float(np.percentile(errors,95)),3),surfaceSampleMatches=passed['terrain'],surfaceSamples=checked['terrain'],structuresReadBack=len(expected_details),structureChecks=sum(checked[i] for i in expected_details),structureMatches=sum(passed[i] for i in expected_details),roadsChecked=len(source['roads']),spawn=d['spawn'],spawnHeadroom=passed['spawn'])
    from fieldchecks import check
    result.update(check(world,d))
    print(json.dumps(result,ensure_ascii=True),flush=True)
    return result
