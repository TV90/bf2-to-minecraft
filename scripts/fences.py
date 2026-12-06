"""Native wire mesh, supports and breached panels fitted to the actual BF2 fence run."""
import numpy as np
import terrain as t
import geometry
from blocks import bar,sid

def wire(name,rot,origin):
    vertices=np.vstack([v[:,:3] for v,_,_,_ in geometry.template(name)])
    lo=vertices.min(0);hi=vertices.max(0);mid=(lo+hi)/2
    if name in ('wirefence_l','wirefence_l2'):
        # At the elbow, the edge at the corner spans both arms in the other axis.
        def edge(i,j):
            return max((lo[i]+.2,hi[i]-.2),key=lambda a:np.ptp(vertices[np.abs(vertices[:,i]-a)<1,j]))
        corner_x=edge(0,2);corner_z=edge(2,0)
        dx=hi[0] if abs(corner_x-lo[0])<1 else lo[0]
        dz=hi[2] if abs(corner_z-lo[2])<1 else lo[2]
        path=[(dx,corner_z),(corner_x,corner_z),(corner_x,dz)]
    elif name.endswith('_end'):
        path=[(mid[0],mid[2])]
    elif hi[0]-lo[0]>=hi[2]-lo[2]:
        path=[(lo[0],mid[2]),(hi[0],mid[2])]
    else:path=[(mid[0],lo[2]),(mid[0],hi[2])]
    grade=int(np.floor(origin[1]+lo[1]*t.SCALE))
    ring=sid('polished_andesite_slab[type=bottom,waterlogged=false]')
    plinth=sid('polished_andesite');post=sid('andesite_wall[east=none,north=none,south=none,up=true,waterlogged=false,west=none]')
    wire_id=sid(bar(0));height=max(3,round((hi[1]-lo[1])*.68*t.SCALE));cells={}
    def world(x,z):
        point=rot@np.array([x,0,z])+origin
        return tuple(np.floor(point[[0,2]]).astype(int))
    def upright(x,z):
        cells[x,0,z]=plinth
        for h in range(1,height+1):cells[x,h,z]=post
        cells[x,height+1,z]=ring
    if len(path)==1:upright(*world(*path[0]))
    for a,b in zip(path,path[1:]):
        a,b=np.array(a),np.array(b);length=float(np.linalg.norm(b-a));segments=max(1,round(length/5))
        previous=None
        for phase in np.linspace(0,1,max(2,int(length*t.SCALE*8))):
            local=a+(b-a)*phase;x,z=world(*local);positions=[(x,z)]
            if previous and x!=previous[0] and z!=previous[1]:positions.append((x,previous[1]))
            previous=(x,z)
            for xx,zz in positions:
                for h in range(height):
                    if name.endswith('_hole') and -3.3<local[0]<-.6 and h<max(2,height-1):continue
                    cells.setdefault((xx,h,zz),wire_id)
        for phase in np.linspace(0,1,segments+1):upright(*world(*(a+(b-a)*phase)))
    pts=np.array(list(cells));low=pts.min(0);w,h,l=pts.max(0)-low+1
    v=np.zeros((h,l,w),'u2');x,y,z=(pts-low).T;v[y,z,x]=list(cells.values())
    geometry.connect_bars(v);low[1]+=grade
    return low,v
