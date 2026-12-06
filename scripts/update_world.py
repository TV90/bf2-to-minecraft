"""Update a previously generated world from its old and new authored versions, preserving later edits."""
import argparse,io,json,os,shutil,tempfile,sys,zlib
from pathlib import Path
from contextlib import contextmanager
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor'))
import nbtlib as n
import numpy as np
from anvil import block_state,long_array
from blocks import sid
from verify import get_values

def item(blob,j):
    i=4*j;o=int.from_bytes(blob[i:i+3],'big')*4096
    if not o:return None
    l=int.from_bytes(blob[o:o+4],'big');return blob[o:o+l+4]
def decode(data):return n.File.parse(io.BytesIO(zlib.decompress(data[5:])))
def encode(ch):
    buf=io.BytesIO();ch.write(buf);raw=zlib.compress(buf.getvalue(),3)
    return (len(raw)+1).to_bytes(4,'big')+b'\x02'+raw
def values(sec):
    if sec is None or 'block_states' not in sec:return np.zeros(4096,'u2')
    names,idx=get_values(sec['block_states'])
    # Vanilla writes implicit default properties explicitly when it saves a loaded chunk.
    defaults={'grass_block':'grass_block[snowy=false]','deepslate':'deepslate[axis=y]',
              'podzol':'podzol[snowy=false]','water':'water[level=0]',
              'spruce_fence':'spruce_fence[east=false,north=false,south=false,waterlogged=false,west=false]'}
    codes=np.array([sid(defaults.get(name,name)) for name in names],'u2')
    return np.full(4096,codes[0],'u2') if idx is None else codes[idx]
def bs(blocks):
    unique,idx=np.unique(blocks,return_inverse=True)
    state=n.Compound({'palette':n.List[n.Compound]([n.Compound.parse(io.BytesIO(block_state(int(v)))) for v in unique])})
    if len(unique)>1:
        raw=long_array('v',idx,max(4,(len(unique)-1).bit_length()))
        state['data']=n.LongArray.parse(io.BytesIO(raw[4:]))
    return state
def merged(old,new,live):
    o=decode(old);q=decode(new);g=decode(live)
    before={int(s['Y']):s for s in o['sections']};after={int(s['Y']):s for s in q['sections']};current={int(s['Y']):s for s in g['sections']}
    protected=0;changed=False;biome=next(s['biomes'] for s in q['sections'] if 'biomes' in s)
    for y in sorted(before.keys()|after.keys()|current.keys()):
        a=before.get(y);b=after.get(y);c=current.get(y)
        orig=values(a);dest=values(b);actual=values(c)
        diff=orig!=actual;protected+=np.count_nonzero(diff&(actual!=dest));use=(dest!=orig)&~diff
        if c is None:
            if b is None:continue
            if diff.any() and not use.any():continue
            c=n.Compound({'Y':n.Byte(y)});current[y]=c
        c['biomes']=b['biomes'] if b is not None else biome
        if use.any() or 'block_states' not in c:
            c['block_states']=b['block_states'] if b is not None and not diff.any() else bs(np.where(use,dest,actual))
            changed|=bool(use.any())
    if changed:
        g.pop('isLightOn',None)
        for c in current.values():c.pop('SkyLight',None);c.pop('BlockLight',None)
        if protected:g.pop('Heightmaps',None)
        else:g['Heightmaps']=q['Heightmaps']
    g['sections']=n.List[n.Compound](current[y] for y in sorted(current))
    return encode(g),int(protected)
@contextmanager
def closed_world(world):
    path=world/'session.lock'
    with path.open('a+b') as f:
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as ex:raise RuntimeError('The selected world is open') from ex
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f,fcntl.LOCK_UN)
def update(base,new,world):
    dirs=[p.resolve() for p in (base,new,world)]
    if len(set(dirs))!=3:raise ValueError('Need separate reference, revision and installed world')
    plans=[json.loads((p/'bf2/layout.json').read_text('utf8')) for p in dirs]
    for k in ('source','start','width','scale'):
        if len({p[k] for p in plans})!=1:raise ValueError('Mismatched map '+k)
    if not (world/'region').is_dir():raise ValueError('Missing installed regions')
    with closed_world(world):
        packs=new/'datapacks'
        for f in packs.glob('*') if packs.is_dir() else ():
            if f.is_file():
                target=world/'datapacks'/f.name;target.parent.mkdir(exist_ok=True);tmp=target.with_suffix('.new');shutil.copyfile(f,tmp);os.replace(tmp,target)
        path=world/'level.dat';live=n.load(path);fresh=n.load(new/'level.dat')['Data']['DataPacks']['Enabled'];enabled=live['Data']['DataPacks']['Enabled']
        for pack in fresh:
            if pack not in enabled:enabled.append(pack)
        tmp=world/'level.dat.bf2tmp';live.save(tmp);os.replace(tmp,path)
        edited=preserved=0
        for f in sorted((new/'region').glob('r.*.*.mca')):
            target=world/'region'/f.name;original=(base/'region'/f.name).read_bytes();source=f.read_bytes();current=target.read_bytes()
            if current==source:continue
            if current==original:result=source
            else:
                header=bytearray(current[:8192]);buf=io.BytesIO();buf.write(bytes(8192))
                for j in range(1024):
                    o=item(original,j);q=item(source,j);g=item(current,j);r=g
                    if o and q and g and q!=g:
                        if g==o:r=q
                        elif o!=q:r,found=merged(o,q,g);preserved+=found
                    elif q and not o and not g:r=q
                    if r is None:continue
                    pos=buf.tell()//4096;sectors=(len(r)+4095)//4096
                    header[4*j:4*j+4]=(pos*256+sectors).to_bytes(4,'big');buf.write(r);buf.write(bytes(4096*sectors-len(r)))
                buf.seek(0);buf.write(header);result=buf.getvalue()
            tmp=target.with_suffix('.bf2tmp');tmp.write_bytes(result);os.replace(tmp,target);edited+=1
        for rel in ('bf2/layout.json','bf2/overview.png','icon.png'):
            dest=world/rel;tmp=dest.with_suffix('.bf2tmp');shutil.copyfile(new/rel,tmp);os.replace(tmp,dest)
    print('Updated regions',edited,'preserved differing block states',preserved,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('base','new','world'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();update(a.base,a.new,a.world)
