from pathlib import Path, PurePosixPath
from collections import defaultdict
from zipfile import ZipFile
import posixpath
import re
import struct
import numpy as np

def key(path):
    return posixpath.normpath(path.strip('"').replace("\\", "/")).lower().lstrip("/")
def lines(data):
    for line in data.decode("latin1").replace("\r", "\n").splitlines():
        line=line.strip()
        if line:
            yield line
def num3(value):
    v = [float(a) for a in value.strip('"').split("/")]
    return (v + [0.0]*3)[:3]
def transform(pos, rot):
    yaw,pitch,roll = np.radians(rot)
    cy,cp,cr = np.cos([yaw,pitch,roll]); sy,sp,sr = np.sin([yaw,pitch,roll])
    ry=np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    rx=np.array([[1,0,0],[0,cp,-sp],[0,sp,cp]])
    rz=np.array([[cr,-sr,0],[sr,cr,0],[0,0,1]])
    m=np.eye(4);m[:3,:3]=ry@rx@rz;m[:3,3]=pos
    return m
class Archives:
    def __init__(self, mod, level, destination):
        self.files = {}
        self.sources = {}
        self.destination = destination
        folder = next((d for d in (mod/'Levels').iterdir() if d.is_dir() and d.name.lower()==level.lower()), None)
        if folder is None:
            raise ValueError(f'Unknown level {level} in {mod}')
        self.level = 'levels/'+folder.name.lower()+'/'
        self.folder = folder
        archives = [(p, mount) for p in sorted(mod.glob('*.zip')) for mount in ['common' if p.stem.lower().startswith('common_') else 'objects'] if p.stem.lower().split('_')[0] in ('common','objects','booster')]
        archives.extend((folder/f, self.level.rstrip('/')) for f in ('server.zip','client.zip'))
        for path, mount in archives:
            name=str(path.relative_to(mod)); z=ZipFile(path)
            self.sources[name]=z
            for item in z.infolist():
                if not item.is_dir():
                    self.files[key(mount+'/'+item.filename)] = (name,item)
        self.byname=defaultdict(list)
        for path in self.files:
            self.byname[posixpath.basename(path)].append(path)
        self.saved=set()
    def read(self,p):
        arc,info=self.files[p]
        return self.sources[arc].read(info)
    def save(self,p):
        if p not in self.saved:
            if p not in self.files:return False
            root = self.destination.resolve()
            dst = (root / p).resolve()
            if root not in dst.parents:
                raise ValueError(f'Archive member escapes the reference directory: {p}')
            dst.parent.mkdir(exist_ok=True,parents=True)
            dst.write_bytes(self.read(p));self.saved.add(p)
        return True
    def resolve(self,where,path,extensions=('',)):
        path=key(path)
        stems=[path, posixpath.normpath(posixpath.join(posixpath.dirname(where),path))]
        for stem in stems:
            for ext in extensions:
                if stem+ext in self.files:return stem+ext
        for ext in extensions:
            li=self.byname[posixpath.basename(path)+ext]
            if len(li)==1:return li[0]
        return None

class Reader:
    def __init__(self,data):
        self.data=data; self.off=0
    def take(self,n):
        if n<0 or n>len(self.data)-self.off:raise ValueError((self.off,n,len(self.data)))
        i=self.off;self.off+=n;return i
    def unpack(self,fmt):
        return struct.unpack_from('<'+fmt,self.data,self.take(struct.calcsize('<'+fmt)))
    def u32(self):return self.unpack('I')[0]
    def string(self):
        n=self.u32(); off=self.take(n)
        return self.data[off:off+n].decode('latin1').rstrip('\x00')
def mesh(data,path):
    r=Reader(data);_,ver,_,_,_=r.unpack('5I');r.take(1)
    sk=path.endswith('.skinnedmesh');sta=path.endswith('.staticmesh')
    lods=[r.u32() for _ in range(r.u32())]
    desc=[r.unpack('4H') for _ in range(r.u32())]
    word,stride,nv=r.unpack('3I')
    start=r.take(stride*nv)
    attrs={}
    for flag,offset,fmt,usage in desc:
        if flag!=0:continue
        if fmt in (0,1,2,3):
            n=fmt+1;dt='<f4'
        elif fmt in (4,5,8):
            n=4;dt='u1'
        elif fmt in (6,7,9,10,11,12):
            n=2 if fmt in (6,9,11) else 4;dt='<i2' if fmt not in (11,12) else '<u2'
        else:
            continue
        attrs[usage]=np.ndarray((nv,n),dtype=dt,buffer=data,offset=start+offset,strides=(stride,np.dtype(dt).itemsize)) if nv else np.empty((0,n))
    ni=r.u32(); idx=np.frombuffer(data,'<u2',ni,r.take(2*ni))
    if not sk:r.take(4)
    for nlod in lods:
        for _ in range(nlod):
            r.take(24)
            if ver<=6:r.take(12)
            count=r.u32()
            if sk:
                for _ in range(count):r.take(r.u32()*68)
            elif sta:r.take(count*64)
    geoms=[]
    for g,nlod in enumerate(lods):
        geoms.append([])
        for l in range(nlod):
            mats=[];geoms[-1].append(mats)
            for _ in range(r.u32()):
                alpha=0 if sk else r.u32()
                fx=r.string();tech=r.string();maps=[key(r.string()) for _ in range(r.u32())]
                vs,ist,ic,vc=r.unpack('4I');r.take(8)
                if ver==11 and not sk:r.take(24)
                if ic and (ist+ic>ni or vs+vc>nv or ic%3 or idx[ist:ist+ic].max()>=vc):
                    raise ValueError((path,g,l,vs,ist,ic,vc,nv,ni))
                mats.append(dict(alpha=alpha,fx=fx,tech=tech,maps=maps,vs=vs,ist=ist,ic=ic,vc=vc))
    if r.off!=len(data):raise ValueError((path,r.off,len(data)))
    return attrs,idx,geoms

class Registry:
    def __init__(self,lib):
        self.objs={};self.geo={};self.source=defaultdict(set);self.kind={}; self.meshby=defaultdict(list)
        for p in sorted(lib.files):
            if p.endswith(('.staticmesh','.bundledmesh','.skinnedmesh')):self.meshby[PurePosixPath(p).stem].append(p)
        files=sorted((p for p in lib.files if p.startswith(('objects/','common/',lib.level+'objects/')) and p.endswith(('.con','.tweak'))),key=lambda p:(p.startswith(lib.level),p.endswith('.tweak'),p))
        for path in files:
            nm=None;child=None;block={};comment=False
            for line in lines(lib.read(path)):
                a=line.split(None,1);k=a[0].lower();v=a[1] if len(a)>1 else ''
                if k=='beginrem':comment=True
                if k=='endrem':comment=False;continue
                if comment or k=='rem':continue
                args=v.replace('"','').split()
                if k=='geometrytemplate.create' and len(args)>1:
                    geo=args[1].lower();ext='.'+args[0].lower(); rel=posixpath.dirname(path)+'/meshes/'+geo+ext
                    if rel in lib.files:self.geo[geo]=rel
                if k in ('objecttemplate.create','objecttemplate.activesafe','objecttemplate.active') and args:
                    nm=args[-1].lower(); child=None;self.source[nm].add(path)
                    if k!='objecttemplate.active' and len(args)>=2:self.kind[nm]=args[0].lower()
                    if nm not in self.objs:self.objs[nm]={}
                elif nm and k in ('objecttemplate.geometry','objecttemplate.geometrypart','objecttemplate.collisionmesh','objecttemplate.setcollisionmesh') and args:
                    field={'objecttemplate.geometry':'geo','objecttemplate.geometrypart':'part'}.get(k,'col')
                    self.objs[nm][field]=args[0].lower()
                elif nm and k=='objecttemplate.addtemplate' and args:
                    child={'name':args[0].lower(),'pos':[0,0,0],'rot':[0,0,0]};block.setdefault(nm,[]).append(child)
                elif nm and child is not None and k in ('objecttemplate.setposition','objecttemplate.setrotation') and args:
                    child['pos' if k.endswith('position') else 'rot']=num3(args[0])
            for name,children in block.items():
                # Base geometry children are usually in .con, effects and extra pieces in .tweak.
                self.objs[name].setdefault('children',[]).extend(children)
    def meshpath(self,geo):
        if geo in self.geo:return self.geo[geo]
        li=self.meshby.get(geo,[])
        return li[0] if len(li)==1 else None

def placements(data):
    rows=[]
    for line in lines(data):
        a=line.split(None,1)
        if len(a)!=2:continue
        k,v=a[0].lower(),a[1]
        if k=='object.create':rows.append(dict(name=v.strip().lower(),pos=[0,0,0],rot=[0,0,0]))
        elif rows:
            row=rows[-1]
            if k=='object.absoluteposition':row['pos']=num3(v)
            elif k=='object.rotation':row['rot']=num3(v)
            elif k=='object.absolutetransformation':
                mat=np.array([float(x) for group in re.findall(r'\[([^\]]+)\]',v) for x in group.split('/')]).reshape(4,4).T
                row['matrix']=mat.tolist();row['pos']=mat[:3,3].tolist()
            elif k=='object.disablechildren':row['disable_children']=v.strip()=='1'
            elif k=='object.layer':row['layer']=int(v)
            elif k=='object.isovergrowth':row['growth']=True
            elif k=='object.geometry.loadmesh':row['mesh']=key(v)
    return rows
def readroad(data):
    major,minor=struct.unpack_from('<HH',data)
    if (major,minor)!=(4,1):raise ValueError(('road version',major,minor))
    center=struct.unpack_from('<3f',data,4)
    n=struct.unpack_from('<I',data,48)[0]
    verts=np.frombuffer(data,'<f4',n*8,52).reshape(-1,8)
    ip=52+n*32;ni=struct.unpack_from('<I',data,ip)[0]
    faces=np.frombuffer(data,'<u2',ni,ip+4).reshape(-1,3)
    assert faces.max()<n
    return np.asarray(center),verts,faces
