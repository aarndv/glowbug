'''Versioned map definitions and JSON persistence.'''
from __future__ import annotations
from dataclasses import dataclass
from heapq import heappop, heappush
import json, math, os, tempfile
from pathlib import Path
from typing import Any
from .geometry import Circle, Course, Polygon, Rect, Shape, Vec2, shape_clearance

CANVAS_WIDTH=900
CANVAS_HEIGHT=650
AGENT_RADIUS=12.0
MAX_OBSTACLES=256
MAX_WAYPOINTS=128
MAX_FILE_BYTES=2*1024*1024

@dataclass(frozen=True)
class MapDefinition:
    name: str
    course: Course
    start: Vec2
    waypoints: tuple[Vec2,...]
    # Optional per-obstacle fill colors; empty preserves the legacy appearance.
    obstacle_colors: tuple[tuple[int, int, int] | None, ...] = ()

def default_map()->MapDefinition:
    return MapDefinition('Default course', Course(900,650,Rect(30,30,840,590),(
        ('Barrier 1',Rect(200,70,60,430)),('Barrier 2',Rect(430,130,60,490)),('Barrier 3',Rect(650,70,60,430)))),
        (80.0,550.0),((300.,550.),(300.,70.),(520.,70.),(520.,550.),(760.,550.),(820.,550.)))

def _number(v:Any,where:str)->float:
    if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v): raise ValueError(f'{where} must be a finite number')
    return float(v)
def _point(v:Any,where:str)->Vec2:
    if not isinstance(v,(list,tuple)) or len(v)!=2: raise ValueError(f'{where} must be a 2D point')
    return (_number(v[0],where),_number(v[1],where))
def _on_canvas(p): return 0<=p[0]<=900 and 0<=p[1]<=650
def _inside(p,r): return r.left<=p[0]<=r.right and r.top<=p[1]<=r.bottom

def validate_map(d:MapDefinition)->MapDefinition:
    if not isinstance(d,MapDefinition): raise ValueError('expected a MapDefinition')
    if not isinstance(d.name,str) or not d.name.strip() or len(d.name)>100: raise ValueError('map name must contain 1 to 100 characters')
    c=d.course
    if not isinstance(c,Course) or c.width!=900 or c.height!=650: raise ValueError('canvas must be 900 by 650')
    b=c.bounds
    if not isinstance(b,Rect) or not all(math.isfinite(v) for v in (b.x,b.y,b.width,b.height)) or b.width<=0 or b.height<=0 or b.x<0 or b.y<0 or b.right>900 or b.bottom>650: raise ValueError('bounds must be finite and inside the canvas')
    if len(c.obstacles)>MAX_OBSTACLES: raise ValueError('too many obstacles')
    if d.obstacle_colors and len(d.obstacle_colors)!=len(c.obstacles): raise ValueError('obstacle colors must match obstacle count')
    if any(color is not None and (not isinstance(color,tuple) or len(color)!=3 or any(isinstance(v,bool) or not isinstance(v,int) or not 0<=v<=255 for v in color)) for color in d.obstacle_colors): raise ValueError('obstacle colors must be RGB triples')
    for name,s in c.obstacles:
        if not isinstance(name,str) or not name.strip() or len(name)>100: raise ValueError('obstacle name must contain 1 to 100 characters')
        if isinstance(s,Rect):
            if not all(math.isfinite(v) for v in (s.x,s.y,s.width,s.height)) or s.width<=0 or s.height<=0: raise ValueError('rectangle dimensions must be positive and finite')
            pts=((s.left,s.top),(s.right,s.top),(s.right,s.bottom),(s.left,s.bottom))
        elif isinstance(s,Circle):
            if not all(math.isfinite(v) for v in (s.cx,s.cy,s.radius)) or s.radius<=0: raise ValueError('circle must be finite with positive radius')
            pts=((s.cx-s.radius,s.cy-s.radius),(s.cx+s.radius,s.cy+s.radius))
        elif isinstance(s,Polygon):
            pts=s.vertices
            if len(pts)<3 or len(pts)>64 or any(not all(math.isfinite(v) for v in p) for p in pts): raise ValueError('polygon must have 3 to 64 finite vertices')
            if abs(sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(pts,pts[1:]+pts[:1])))<1e-6: raise ValueError('polygon area must be nonzero')
        else: raise ValueError('unsupported obstacle shape')
        if any(x<0 or y<0 or x>900 or y>650 for x,y in pts): raise ValueError('obstacles must be inside the canvas')
    start=_point(d.start,'start')
    if not _on_canvas(start) or not _inside(start,b): raise ValueError('start must be inside bounds and canvas')
    if not d.waypoints: raise ValueError('place at least one goal waypoint')
    if len(d.waypoints)>MAX_WAYPOINTS: raise ValueError('too many waypoints')
    wps=tuple(_point(p,'waypoint') for p in d.waypoints)
    for p in (start,*wps):
        if not _on_canvas(p) or not _inside(p,b): raise ValueError('start and waypoints must be inside bounds and canvas')
        if not (b.left + AGENT_RADIUS <= p[0] <= b.right - AGENT_RADIUS and b.top + AGENT_RADIUS <= p[1] <= b.bottom - AGENT_RADIUS):
            raise ValueError('start and waypoints need 12 pixels of boundary clearance')
        if any(shape_clearance(p,s)<AGENT_RADIUS for _,s in c.obstacles): raise ValueError('start and waypoints need 12 pixels of obstacle clearance')
    return d

def _diamond(v): return abs(v[0][0]+v[2][0]-v[1][0]-v[3][0])<1e-6 and abs(v[0][1]+v[2][1]-v[1][1]-v[3][1])<1e-6

def map_to_dict(d:MapDefinition)->dict[str,Any]:
    validate_map(d); obstacles=[]
    for index,(name,s) in enumerate(d.course.obstacles):
        if isinstance(s,Rect): item={'type':'rectangle','x':s.x,'y':s.y,'width':s.width,'height':s.height}
        elif isinstance(s,Circle): item={'type':'circle','cx':s.cx,'cy':s.cy,'radius':s.radius}
        else:
            kind='triangle' if len(s.vertices)==3 else ('diamond' if len(s.vertices)==4 and _diamond(s.vertices) else 'polygon')
            item={'type':kind,'vertices':[list(p) for p in s.vertices]}
        item['name']=name
        if index < len(d.obstacle_colors) and d.obstacle_colors[index] is not None:
            item['fill']=list(d.obstacle_colors[index])
        obstacles.append(item)
    c=d.course
    return {'version':1,'name':d.name,'canvas':{'width':c.width,'height':c.height},'bounds':{'x':c.bounds.x,'y':c.bounds.y,'width':c.bounds.width,'height':c.bounds.height},'start':list(d.start),'waypoints':[list(p) for p in d.waypoints],'obstacles':obstacles}

def _keys(obj,allowed,where):
    extra=set(obj)-allowed; missing=allowed-set(obj)
    if extra: raise ValueError(f'unknown {where} fields: {", ".join(sorted(extra))}')
    if missing: raise ValueError(f'missing {where} fields: {", ".join(sorted(missing))}')

def map_from_dict(data:Any)->MapDefinition:
    if not isinstance(data,dict): raise ValueError('map JSON must be an object')
    _keys(data,{'version','name','canvas','bounds','start','waypoints','obstacles'},'map')
    if isinstance(data['version'],bool) or data['version']!=1: raise ValueError('unsupported map version')
    if not isinstance(data['name'],str): raise ValueError('name must be a string')
    ca=data['canvas']
    if not isinstance(ca,dict) or set(ca)!={'width','height'} or ca['width']!=900 or ca['height']!=650: raise ValueError('canvas must be 900 by 650')
    rawb=data['bounds']
    if not isinstance(rawb,dict): raise ValueError('bounds must be an object')
    _keys(rawb,{'x','y','width','height'},'bounds')
    b=Rect(*(_number(rawb[k],k) for k in ('x','y','width','height')))
    raw=data['obstacles']
    if not isinstance(raw,list) or len(raw)>MAX_OBSTACLES: raise ValueError('obstacles must be an array of at most 256 items')
    obs=[]; colors=[]
    for i,o in enumerate(raw):
        if not isinstance(o,dict) or not isinstance(o.get('type'),str): raise ValueError(f'obstacle {i} must have a type')
        t=o['type']
        fill=o.get('fill')
        common={'type','name'} | ({'fill'} if 'fill' in o else set())
        if t=='rectangle':
            _keys(o,common|{'x','y','width','height'},f'obstacle {i}'); s=Rect(*(_number(o[k],k) for k in ('x','y','width','height')))
        elif t=='circle':
            _keys(o,common|{'cx','cy','radius'},f'obstacle {i}'); s=Circle(*(_number(o[k],k) for k in ('cx','cy','radius')))
        elif t in ('triangle','diamond','polygon'):
            _keys(o,common|{'vertices'},f'obstacle {i}')
            if not isinstance(o['vertices'],list): raise ValueError('vertices must be an array')
            s=Polygon(tuple(_point(p,'vertex') for p in o['vertices']))
            if t=='triangle' and len(s.vertices)!=3 or t=='diamond' and len(s.vertices)!=4: raise ValueError(f'invalid {t} vertex count')
        else: raise ValueError(f'unsupported shape type: {t}')
        obs.append((o['name'],s))
        if fill is not None and (not isinstance(fill,list) or len(fill)!=3 or any(isinstance(v,bool) or not isinstance(v,int) or not 0<=v<=255 for v in fill)):
            raise ValueError(f'obstacle {i} fill must be an RGB color')
        colors.append(tuple(fill) if fill is not None else None)
    if not isinstance(data['waypoints'],list): raise ValueError('waypoints must be an array')
    d=MapDefinition(data['name'],Course(900,650,b,tuple(obs)),_point(data['start'],'start'),tuple(_point(p,'waypoint') for p in data['waypoints']),tuple(colors) if any(c is not None for c in colors) else ())
    return validate_map(d)

def auto_route(d: MapDefinition, spacing: float = 10.0) -> tuple[Vec2, ...]:
    """Find a medial, clearance-safe route; shortcuts are accepted only if swept-clear."""
    if not d.waypoints: raise ValueError('Place a goal before generating a route.')
    if not math.isfinite(spacing) or spacing<=0: raise ValueError('Route grid spacing must be a positive finite number.')
    start, goal = d.start, d.waypoints[-1]
    if math.hypot(goal[0]-start[0],goal[1]-start[1])<1e-6: raise ValueError('Move the goal away from the start before generating a route.')
    course=d.course; bounds=course.bounds; radius=AGENT_RADIUS
    for label,p in (('start',start),('goal',goal)):
        if not (bounds.left+radius<=p[0]<=bounds.right-radius and bounds.top+radius<=p[1]<=bounds.bottom-radius) or any(shape_clearance(p,s)<radius for _,s in course.obstacles):
            raise ValueError(f'The {label} needs 12 pixels of obstacle and boundary clearance.')
    # Regular nodes make the search bounded and stable; the clearance penalty
    # favors the middle of corridors while exact segment checks preserve safety.
    xs=[]; x=bounds.left+radius
    while x<=bounds.right-radius+1e-8: xs.append(x); x+=spacing
    ys=[]; y=bounds.top+radius
    while y<=bounds.bottom-radius+1e-8: ys.append(y); y+=spacing
    if not xs or not ys: raise ValueError('No traversable space for an agent-sized route.')
    nodes={(ix,iy):(x,y) for iy,y in enumerate(ys) for ix,x in enumerate(xs)
           if all(shape_clearance((x,y),s)>=radius for _,s in course.obstacles)}
    if not nodes: raise ValueError('No traversable space for an agent-sized route.')
    def nearest_visible(p):
        ordered=sorted(nodes,key=lambda n:(nodes[n][0]-p[0])**2+(nodes[n][1]-p[1])**2)
        return next((n for n in ordered if course.segment_is_clear(p,nodes[n],radius)),None)
    source,target=nearest_visible(start),nearest_visible(goal)
    if source is None or target is None:
        raise ValueError('Could not connect route endpoints to a safe corridor.')
    # Include walls as well as obstacles so passages are preferred by their true centerline.
    clearances={n:min(p[0]-bounds.left-radius,bounds.right-radius-p[0],p[1]-bounds.top-radius,bounds.bottom-radius-p[1],*(shape_clearance(p,s)-radius for _,s in course.obstacles)) for n,p in nodes.items()}
    queue=[(0.0,source)]; costs={source:0.0}; prev={}
    while queue:
        cost,node=heappop(queue)
        if cost!=costs.get(node): continue
        if node==target: break
        p=nodes[node]
        for ox,oy in ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,-1),(-1,1),(1,1)):
            nxt=(node[0]+ox,node[1]+oy)
            if nxt not in nodes or not course.segment_is_clear(p,nodes[nxt],radius): continue
            q=nodes[nxt]; dist=math.hypot(q[0]-p[0],q[1]-p[1])
            gap=max(0.5,min(clearances[node],clearances[nxt]))
            step=dist*(1.0+600.0/((gap+12.0)**2))
            new=cost+step
            if new<costs.get(nxt,float('inf')):
                costs[nxt]=new; prev[nxt]=node; heappush(queue,(new,nxt))
    if target not in costs: raise ValueError('No safe route connects start to goal; the course may be disconnected.')
    path=[nodes[target]]; node=target
    while node!=source: node=prev[node]; path.append(nodes[node])
    path.reverse(); path=[start,*path,goal]
    # Round grid corners locally. Each replacement is kept only when both swept
    # segments remain clear, so smoothing cannot jump across a bend or wall.
    rounded=[path[0]]
    for index,p in enumerate(path[1:-1],1):
        before,after=path[index-1],path[index+1]
        cut=0.28
        entry=(p[0]+(before[0]-p[0])*cut,p[1]+(before[1]-p[1])*cut)
        exit=(p[0]+(after[0]-p[0])*cut,p[1]+(after[1]-p[1])*cut)
        if (course.segment_is_clear(rounded[-1],entry,radius)
                and course.segment_is_clear(entry,exit,radius)):
            rounded.extend((entry,exit))
        else: rounded.append(p)
    rounded.append(goal)
    # Resample by arc length and reduce spacing when needed to stay within the file limit.
    def resample(step):
        result=[]; distance_to_next=step
        for a,b in zip(rounded,rounded[1:]):
            length=math.hypot(b[0]-a[0],b[1]-a[1])
            if length<1e-8: continue
            used=0.0
            while used+distance_to_next<=length+1e-8:
                used+=distance_to_next; fraction=min(1.0,used/length)
                result.append((a[0]+(b[0]-a[0])*fraction,a[1]+(b[1]-a[1])*fraction))
                distance_to_next=step
            distance_to_next-=length-used
        result.append(goal)
        return result
    step=36.0; sampled=[]
    while step>=1.0:
        candidate=resample(step)
        # Removing near-identical samples avoids a zero-length start waypoint.
        candidate=[p for i,p in enumerate(candidate) if i==0 or math.hypot(p[0]-candidate[i-1][0],p[1]-candidate[i-1][1])>1e-5]
        if candidate and math.hypot(candidate[0][0]-start[0],candidate[0][1]-start[1])<1e-5: candidate.pop(0)
        if len(candidate)<=MAX_WAYPOINTS and candidate and all(course.segment_is_clear(a,b,radius) for a,b in zip((start,*candidate[:-1]),candidate)):
            sampled=candidate; break
        # Shorter chords follow rounded bends more closely; retry only while the
        # resulting route can still fit in the serialized waypoint budget.
        if len(candidate)>MAX_WAYPOINTS: break
        step*=0.75
    if not sampled: raise ValueError('Route smoothing could not produce a safe route within the waypoint limit.')
    return tuple(sampled)

def save_map(d:MapDefinition,path:str|Path)->None:
    payload=json.dumps(map_to_dict(d),indent=2,allow_nan=False)+'\n'; dest=Path(path); dest.parent.mkdir(parents=True,exist_ok=True); temp=None
    try:
        with tempfile.NamedTemporaryFile('w',encoding='utf-8',dir=dest.parent,delete=False) as f: temp=f.name; f.write(payload); f.flush(); os.fsync(f.fileno())
        os.replace(temp,dest)
    finally:
        if temp and os.path.exists(temp): os.unlink(temp)
def load_map(path:str|Path)->MapDefinition:
    p=Path(path)
    if p.stat().st_size>MAX_FILE_BYTES: raise ValueError('map file exceeds 2 MB')
    with p.open(encoding='utf-8') as f: data=json.load(f,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f'invalid number {x}')))
    return map_from_dict(data)
