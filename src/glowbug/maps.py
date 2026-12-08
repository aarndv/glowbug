'''Versioned map definitions and JSON persistence.'''
from __future__ import annotations
from dataclasses import dataclass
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
    for name,s in d.course.obstacles:
        if isinstance(s,Rect): item={'type':'rectangle','x':s.x,'y':s.y,'width':s.width,'height':s.height}
        elif isinstance(s,Circle): item={'type':'circle','cx':s.cx,'cy':s.cy,'radius':s.radius}
        else:
            kind='triangle' if len(s.vertices)==3 else ('diamond' if len(s.vertices)==4 and _diamond(s.vertices) else 'polygon')
            item={'type':kind,'vertices':[list(p) for p in s.vertices]}
        item['name']=name; obstacles.append(item)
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
    obs=[]
    for i,o in enumerate(raw):
        if not isinstance(o,dict) or not isinstance(o.get('type'),str): raise ValueError(f'obstacle {i} must have a type')
        t=o['type']
        if t=='rectangle':
            _keys(o,{'type','name','x','y','width','height'},f'obstacle {i}'); s=Rect(*(_number(o[k],k) for k in ('x','y','width','height')))
        elif t=='circle':
            _keys(o,{'type','name','cx','cy','radius'},f'obstacle {i}'); s=Circle(*(_number(o[k],k) for k in ('cx','cy','radius')))
        elif t in ('triangle','diamond','polygon'):
            _keys(o,{'type','name','vertices'},f'obstacle {i}')
            if not isinstance(o['vertices'],list): raise ValueError('vertices must be an array')
            s=Polygon(tuple(_point(p,'vertex') for p in o['vertices']))
            if t=='triangle' and len(s.vertices)!=3 or t=='diamond' and len(s.vertices)!=4: raise ValueError(f'invalid {t} vertex count')
        else: raise ValueError(f'unsupported shape type: {t}')
        obs.append((o['name'],s))
    if not isinstance(data['waypoints'],list): raise ValueError('waypoints must be an array')
    d=MapDefinition(data['name'],Course(900,650,b,tuple(obs)),_point(data['start'],'start'),tuple(_point(p,'waypoint') for p in data['waypoints']))
    return validate_map(d)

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
