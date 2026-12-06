"""Check planned clearances, roads and structural joints in a Java Edition save."""
import argparse
from collections import deque,Counter
from functools import lru_cache
import gzip,io,json,sys,zlib
from itertools import product
from pathlib import Path
from zipfile import ZipFile

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'vendor'))

import nbtlib as n
from verify import get_values


AIR = {'air', 'cave_air', 'void_air'}


def reader(world, *, strict=False):
    @lru_cache(6)
    def region(rx,rz):return (world/'region'/f'r.{rx}.{rz}.mca').read_bytes()
    @lru_cache(160)
    def chunk(cx,cz):
        data = region(cx // 32, cz // 32)
        index = 4 * (cx % 32 + 32 * (cz % 32))
        offset = int.from_bytes(data[index:index + 3], 'big') * 4096
        if not offset:
            if strict:
                raise ValueError(f'Missing chunk ({cx}, {cz})')
            return {}
        length = int.from_bytes(data[offset:offset + 4], 'big')
        if offset < 8192 or length < 1 or offset + 4 + length > len(data):
            raise ValueError(f'Invalid region entry for chunk ({cx}, {cz})')
        codec = data[offset + 4]
        payload = data[offset + 5:offset + 4 + length]
        if codec & 128:
            payload = (world / 'region' / f'c.{cx}.{cz}.mcc').read_bytes()
            codec &= 127
        if codec == 1:
            payload = gzip.decompress(payload)
        elif codec == 2:
            payload = zlib.decompress(payload)
        elif codec != 3:
            raise ValueError(f'Unsupported chunk compression {codec} at ({cx}, {cz})')
        tags = n.File.parse(io.BytesIO(payload))
        if strict and (int(tags['xPos']), int(tags['zPos'])) != (cx, cz):
            raise ValueError(f'Unexpected coordinates in chunk ({cx}, {cz})')
        return {int(s['Y']):(get_values(s['block_states']),list(s.get('biomes',{}).get('palette',()))) for s in tags['sections'] if 'block_states' in s}
    def state(x,y,z,*,properties=False):
        entry=chunk(x//16,z//16).get(y//16)
        if entry is None:return 'air'
        (pal,idx),_=entry
        block = pal[0 if idx is None else idx[256*(y%16)+16*(z%16)+x%16]]
        return block if properties else block.partition('[')[0]
    return chunk,state

def check(world,plan):
    chunk,state=reader(world)
    empty={'air','cave_air','void_air','grass','fern','dandelion','poppy','torch','wall_torch'}
    def clear(x,y,z):return state(x,y,z) in empty and state(x,y+1,z) in empty and state(x,y-1,z) not in empty|{'water'}
    house_count=fence_count=footings=0;failures=[]
    mounted=0
    for obj in plan['objects']:
        for x,y,z,block in obj.get('mountedBlocks',[]):
            direction=block.split('facing=')[1].split(',')[0]
            dx,dz={'east':(1,0),'west':(-1,0),'south':(0,1),'north':(0,-1)}[direction]
            if state(x,y,z)!=block.split('[')[0] or state(x-dx,y,z-dz) in empty|{'water'}:failures.append(('sign',obj['id'],[x,y,z]))
            mounted+=1
        if 'groundSamples' in obj:
            fence_count+=1
            for x,y,z in obj.get('footings',obj['groundSamples']):
                footings+=1
                if state(x,y,z) in empty or state(x,y-1,z) in empty|{'water'}:failures.append(('fence',obj['id'],[x,y,z],state(x,y-1,z)))
        if 'inside' not in obj:continue
        house_count+=1;ix,y,iz=obj['inside'];ex,_,ez=obj['entry'];dx,dz=obj['normal']
        start=[(x,z) for x in range(ix-1,ix+2) for z in range(iz-1,iz+2) if clear(x,y,z)]
        x0,_,z0,x1,_,z1=obj['bounds'];queue=deque(start);seen=set(start)
        goals={(ex+dx*2-dz*j,ez+dz*2+dx*j) for j in (-1,0,1)}
        while queue and not seen.intersection(goals):
            x,z=queue.popleft()
            for vx,vz in ((1,0),(-1,0),(0,1),(0,-1)):
                p=(x+vx,z+vz)
                if p not in seen and x0-1<=p[0]<=x1+1 and z0-1<=p[1]<=z1+1 and clear(p[0],y,p[1]):
                    seen.add(p);queue.append(p)
        if not seen.intersection(goals):failures.append(('house',obj['id'],obj['name'],obj['entry']))
    if failures:raise ValueError(('Field check',failures[:30],len(failures)))
    if plan['biome']=='deep-green':
        with ZipFile(world/'datapacks/bf2-deep-green.zip') as pack:
            definitions={k:json.loads(pack.read('data/bf2_green/worldgen/biome/'+k+'.json'))['effects'] for k in ('meadow','woodland','riverbank')}
        sx,sy,sz=plan['spawn'];_,pal=chunk(sx//16,sz//16)[sy//16]
        if not any(str(v).startswith('bf2_green:') for v in pal):raise ValueError('No deep-green biome at spawn')
    return dict(walkableHouses=house_count,groundedFenceInstances=fence_count,footingsReadBack=footings,mountedSignBlocks=mounted)


def position(values):
    if len(values) != 3 or any(type(value) is not int for value in values):
        raise ValueError('Expected integer [x, y, z] coordinates')
    if not -64 <= values[1] <= 319:
        raise ValueError(f'Y is outside the Java 1.20.1 overworld: {values}')
    return tuple(values)


def box_ranges(box):
    low, high = map(position, box)
    if any(lo > hi for lo, hi in zip(low, high)):
        raise ValueError('Box must use ordered minimum and maximum corners')
    return [range(lo, hi + 1) for lo, hi in zip(low, high)]


def block_name(state):
    if not isinstance(state, str) or not state:
        raise ValueError('Expected a block state string')
    return state.partition('[')[0].removeprefix('minecraft:')


def matches(actual, expected):
    if block_name(actual) != block_name(expected):
        return False
    needed = expected.partition('[')[2].rstrip(']')
    actual_properties = actual.partition('[')[2].rstrip(']')
    return not needed or set(needed.split(',')) <= set(actual_properties.split(','))


def support_check(world, cells):
    """Check [(x,y,z,bare_ground_y)] together across templates, chunk boundaries and rotations."""
    _, state = reader(world, strict=True)
    void = AIR | {'water', 'lava', 'grass', 'tall_grass', 'fern', 'snow', 'vine', 'dead_bush'}
    sides = ('west', 'east', 'north', 'south')
    steps = ((-1,0,0), (1,0,0), (0,0,-1), (0,0,1), (0,-1,0), (0,1,0))

    @lru_cache(None)
    def faces(s):
        name = block_name(s)
        if name in void or name.endswith('_leaves'):
            return 0
        if name.endswith('_slab'):
            return 31 if 'type=bottom' in s else 47 if 'type=top' in s else 63
        if name == 'iron_bars' or name.endswith(('_wall', '_fence', '_pane')):
            return 48 | sum(1 << i for i,k in enumerate(sides)
                            if any(k+'='+v in s for v in ('true', 'low', 'tall')))
        return 63

    pending, connected, missing = {}, deque(), []
    for x,y,z,ground in sorted(cells, key=lambda c: (c[0]//16, c[2]//16)):
        xyz = (x,y,z)
        mask = faces(state(x,y,z,properties=True))
        if not mask:
            missing.append(xyz)
        elif y <= ground+1 and y > -64 and mask & 16 and faces(state(x,y-1,z,properties=True)) & 32:
            connected.append((xyz,mask))
        else:
            pending[xyz] = mask
    if not (pending or connected or missing):
        raise ValueError('Empty structure plan')
    count = len(pending) + len(connected) + len(missing)
    while connected:
        (x,y,z), mask = connected.popleft()
        for i,(dx,dy,dz) in enumerate(steps):
            other = (x+dx,y+dy,z+dz)
            if mask & (1 << i) and pending.get(other,0) & (1 << (i^1)):
                connected.append((other,pending.pop(other)))
    return dict(checked=count, missing=len(missing), unsupported=len(pending),
                examples=(missing[:12] + list(pending)[:24]))


def walk_route(state, row):
    """Feet coordinates in order. Walk each level, then climb the specified, oriented stairs."""
    bounds=box_ranges(row['box'])
    directions={'east':(1,0),'west':(-1,0),'north':(0,-1),'south':(0,1)}
    space=AIR | {'grass','fern','torch','wall_torch','dead_bush'}
    @lru_cache(None)
    def walk(x,y,z):
        if not all(v in b for v,b in zip((x,y,z),bounds)):return False
        if state(x,y,z) not in space or state(x,y+1,z) not in space:return False
        floor=state(x,y-1,z,properties=True)
        return (block_name(floor) not in space | {'lava','water','iron_bars','vine','ladder'}
                and not block_name(floor).endswith(('_wall','_pane','_fence','_leaves','_stairs'))
                and not ('_slab[' in floor and 'type=bottom' in floor))
    def go(start,goal):
        if start[1]!=goal[1] or not walk(*start) or not walk(*goal):return False
        queue=deque([start]);seen={start}
        while queue:
            x,y,z=queue.popleft()
            if (x,y,z)==goal:return True
            for dx,dz in directions.values():
                q=(x+dx,y,z+dz)
                if q not in seen and walk(*q):queue.append(q);seen.add(q)
        return False
    here=position(row['outside'])
    for goal in (position(row['entry']),position(row['inside'])):
        if not go(here,goal):return False,goal,'threshold'
        here=goal
    for run in row.get('stairRuns',[]):
        if not run:raise ValueError('Empty staircase')
        for i,step in enumerate(run):
            x,y,z=position(step[:3]);face=step[3];dx,dz=directions[face]
            approach=(x-dx,y,z-dz)
            if (i==0 and not go(here,approach)) or (i>0 and here!=approach):
                return False,approach,'approach'
            block=state(x,y,z,properties=True)
            if not block_name(block).endswith('_stairs') or ('facing='+face) not in block or 'half=bottom' not in block:
                return False,(x,y,z),'tread'
            if state(x,y+1,z) not in space or state(x,y+2,z) not in space:
                return False,(x,y,z),'headroom'
            here=x,y+1,z
        here=x+dx,y+1,z+dz
        if not walk(*here):return False,here,'landing'
    if 'destination' in row and not go(here,position(row['destination'])):
        return False,row['destination'],'room'
    return True,here,'reachable'

def audit(world, plan):
    if not isinstance(plan, dict) or set(plan) - {'roadSurfaces', 'clearances', 'contacts', 'railways','walkRoutes'}:
        raise ValueError('Unknown audit plan groups')
    _, state = reader(world, strict=True)
    checked = Counter()
    failures = Counter()
    samples = []

    def result(kind, label, location, actual, expected, ok):
        checked[kind] += 1
        if not ok:
            failures[kind] += 1
            if len(samples) < 40:
                samples.append(dict(kind=kind, id=label, pos=location, actual=actual, expected=expected))

    def inspect(kind, label, row):
        x, y, z, expected = row
        where = position((x, y, z))
        actual = state(*where, properties=True)
        result(kind, label, where, actual, expected, matches(actual, expected))
        return where

    for route in plan.get('walkRoutes', []):
        valid,where,reason=walk_route(state,route)
        result('walkRoute',route['id'],where,reason,'reachable',valid)
    for road in plan.get('roadSurfaces', []):
        label = road['id']
        volume = box_ranges(road['box'])
        paint = {block_name(value) for value in road.get('markings', [])}
        if not road['blocks']:
            raise ValueError(f'No planned surface for {label}')
        line_positions = set()
        for row in road['blocks']:
            where = inspect('surface', label, row)
            if not all(value in axis for value, axis in zip(where, volume)):
                raise ValueError(f'Planned block {where} outside {label} box')
            if block_name(row[-1]) in paint:
                line_positions.add(where)
        if paint:
            for where in product(*volume):
                actual = state(*where)
                result('markingVolume', label, where, actual, 'markings within plan',
                       actual not in paint or where in line_positions)

        # Compare the two road samples at the same cross section, accounting for the slab half.
        for pair in road.get('crossfall', []):
            left, right = map(position, pair)
            tops = []
            for x, y, z in (left, right):
                block = state(x, y, z, properties=True)
                lower = block_name(block).endswith('_slab') and 'type=bottom' in block
                tops.append(2 * y + (1 if lower else 2))
            result('crossfall', label, pair, tops, 'flush', tops[0] == tops[1])

    native_rails = {'rail', 'powered_rail', 'detector_rail', 'activator_rail'}
    for rail in plan.get('railways', []):
        left, right = rail['heads']
        if not left or not right:
            raise ValueError('Both steel heads need planned blocks')
        for line in (left, right):
            last = None
            for row in line:
                here = inspect('railHead', rail['id'], row)
                if block_name(row[3]) in native_rails | AIR | {'water', 'lava'}:
                    raise ValueError('Use structural blocks for scenic tracks')
                if last is not None and sum(abs(a-b) for a,b in zip(here,last)) != 1:
                    raise ValueError(f'Disconnected track plan at {last} to {here}')
                x,y,z = here
                below = state(x,y-1,z)
                result('railSupport', rail['id'], here, below, 'supported',
                       below not in native_rails | AIR | {'water', 'lava'})
                last = here
        for where in product(*box_ranges(rail['box'])):
            actual = state(*where)
            result('scenicRail', rail['id'], where, actual, 'no minecart rail', actual not in native_rails)

    for passage in plan.get('clearances', []):
        allowed = passage.get('allow', sorted(AIR))
        if not isinstance(allowed, list) or not allowed:
            raise ValueError('Clearance allow must be a nonempty block list')
        for where in product(*box_ranges(passage['box'])):
            actual = state(*where, properties=True)
            result('clearance', passage['id'], where, actual, allowed,
                   any(matches(actual, rule) for rule in allowed))

    for joint in plan.get('contacts', []):
        chain = joint['blocks']
        if len(chain) < 2:
            raise ValueError(f'Contact {joint["id"]} needs at least two planned blocks')
        previous = None
        for row in chain:
            where = inspect('contact', joint['id'], row)
            if block_name(row[-1]) in AIR | {'water', 'lava'}:
                raise ValueError(f'Contact {joint["id"]} must use structural blocks')
            if previous is not None and sum(abs(a - b) for a, b in zip(previous, where)) != 1:
                raise ValueError(f'Contact {joint["id"]} has nonadjacent plan cells: {previous}, {where}')
            previous = where

    if not checked:
        raise ValueError('No planned checks')
    return dict(passed=not failures, checked=checked, failures=failures, samples=samples)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--world', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    try:
        report = audit(args.world, json.loads(args.plan.read_text(encoding='utf-8-sig')))
    except (OSError, EOFError, KeyError, TypeError, ValueError, zlib.error) as exc:
        parser.exit(2, f'Audit could not run: {exc}\n')
    print(json.dumps(report, indent=2))
    sys.exit(0 if report['passed'] else 1)
