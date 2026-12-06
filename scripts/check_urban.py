"""Fast regression cases using a four-chunk temporary Java save. No game data is required."""
import sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor'))
import numpy as np
import anvil,terrain as t,fieldchecks as fc,urban
from blocks import names,sid
from shellcheck import inspect

def basement(world):
    # The cliff and the cellar both cross a chunk boundary.
    h=np.full((32,32),64,'i2');h[:6,16:]=80
    top=np.full(h.shape,sid('grass_block'),'u2')
    room=np.array([(x,y,z,sid('stone_bricks') if abs(x)==3 or abs(z)==3 or y in (52,58) else 0)
                   for z in range(-3,4) for x in range(-3,4) for y in range(52,59)],'i2')
    assert anvil.regions(world,-16,h,top,np.zeros_like(h,bool),np.zeros_like(top),[room],32,'native')==4
    _,at=fc.reader(world,strict=True)
    assert [at(12,y,10) for y in range(56,65)]==['air','bedrock','bedrock']+['stone']*2+['dirt']*3+['grass_block']
    for i in (1,2):
        for y in range(52,59):
            for j in range(-3,4):
                for side in (-1,1):
                    assert at((3+i)*side,y,j)==at(j,y,(3+i)*side)=='bedrock'
        assert at(0,52-i,0)==at(0,58+i,0)=='bedrock'
    assert at(0,50,0)=='bedrock' and at(0,49,0)=='air'
    assert all(at(0,y,0)=='air' for y in range(53,58))
    assert all(at(0,y,-14)=='stone' for y in range(65,77))
    assert at(-1,64,-14)==at(0,80,-14)=='grass_block'
    report=inspect(world,-16,h,top,names,room)
    assert not report['deviations'],report
    print('Four chunks, steep face, open void, double bedrock and cellar passed.')

def walk():
    blocks={(x,64,0):'stone' for x in range(-4,0)}
    steps=[[0,65,0,'east'],[1,66,0,'east']]
    for x,y,z,d in steps:blocks[x,y,z]='stone_stairs[facing=east,half=bottom,shape=straight,waterlogged=false]'
    blocks[2,66,0]=blocks[3,66,0]='stone'
    def state(x,y,z,properties=False):
        k=blocks.get((x,y,z),'air')
        return k if properties else k.partition('[')[0]
    r=dict(box=[[-4,64,0],[3,70,0]],outside=[-4,65,0],entry=[-3,65,0],inside=[-2,65,0],stairRuns=[steps],destination=[3,67,0])
    assert fc.walk_route(state,r)[0]
    for pos,material,reason in [((-3,66,0),'stone','threshold'),((0,65,0),'stone_stairs[facing=west,half=bottom]','tread'),((1,68,0),'stone','headroom'),((2,66,0),'air','landing')]:
        old=blocks.get(pos,'air');blocks[pos]=material
        assert fc.walk_route(state,r)[2]==reason
        blocks[pos]=old
    print('Walk, thresholds, stairs, headroom and landing passed.')

def grid():
    for a,b in [(1.7,0),(44,45),(-45,-45),(92,90),(136,135),(225,-135),(271,-90),(27,26.565051)]:
        raw=dict(rot=[a,.5,0]);r=urban.aligned(raw)
        assert abs(r['rot'][0]-b)<.00001 and raw['rot'][0]==a
    # A decal partially outside a tile must never wrap onto the opposite edge.
    t.surfaces=[dict(kind='marking',name='pedestriancrossing',tag=1,length=10)]
    t.layout={'roads':[{}]}
    t.get_centerline=lambda row:(np.array([[-4.,4.],[6.,4.]]),0,0)
    top=np.full((32,32),sid('stone'),'u2')
    asphalt=np.zeros_like(top,bool);asphalt[:10,:9]=True
    lower=np.zeros_like(top,bool);lower[:,2:4]=True
    t.decals(top,asphalt,lower)
    paint=top==sid('white_concrete')
    assert paint.any() and not (paint&(~asphalt|lower)).any()
    print('Cardinal and oblique alignment, clipped paint and half-slabs passed.')

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:basement(Path(d))
    walk()
    grid()
