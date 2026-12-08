"""Small, renderer-independent geometry helpers used by the simulation."""
from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, sin, sqrt
from typing import TypeAlias

Vec2: TypeAlias = tuple[float, float]

@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    width: float
    height: float
    @property
    def left(self) -> float: return self.x
    @property
    def right(self) -> float: return self.x + self.width
    @property
    def top(self) -> float: return self.y
    @property
    def bottom(self) -> float: return self.y + self.height
    def expanded(self, amount: float) -> Rect:
        return Rect(self.x-amount, self.y-amount, self.width+2*amount, self.height+2*amount)

@dataclass(frozen=True)
class Circle:
    cx: float
    cy: float
    radius: float

@dataclass(frozen=True)
class Polygon:
    vertices: tuple[Vec2, ...]

Shape: TypeAlias = Rect | Circle | Polygon

def shape_vertices(shape: Shape) -> tuple[Vec2, ...]:
    if isinstance(shape, Rect):
        return ((shape.left,shape.top),(shape.right,shape.top),(shape.right,shape.bottom),(shape.left,shape.bottom))
    if isinstance(shape, Polygon): return shape.vertices
    raise TypeError("circles do not have polygon vertices")

def _point_segment(p: Vec2, a: Vec2, b: Vec2) -> float:
    dx,dy=b[0]-a[0],b[1]-a[1]; d=dx*dx+dy*dy
    t=0.0 if d==0 else max(0.0,min(1.0,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/d))
    return hypot(p[0]-a[0]-t*dx,p[1]-a[1]-t*dy)

def _inside_polygon(p: Vec2, vs: tuple[Vec2,...]) -> bool:
    inside=False
    for a,b in zip(vs,vs[1:]+vs[:1]):
        if (a[1]>p[1]) != (b[1]>p[1]) and p[0] < (b[0]-a[0])*(p[1]-a[1])/(b[1]-a[1])+a[0]: inside=not inside
    return inside

def shape_clearance(point: Vec2, shape: Shape) -> float:
    """Signed distance to shape boundary (negative inside, zero on boundary)."""
    if isinstance(shape,Circle): return hypot(point[0]-shape.cx,point[1]-shape.cy)-shape.radius
    if isinstance(shape, Rect):
        # Exact signed distance for an axis-aligned box; avoid building and
        # traversing four edges for the common fuel-clearance query.
        dx=max(shape.left-point[0], 0.0, point[0]-shape.right)
        dy=max(shape.top-point[1], 0.0, point[1]-shape.bottom)
        if dx or dy: return hypot(dx,dy)
        return -min(point[0]-shape.left, shape.right-point[0], point[1]-shape.top, shape.bottom-point[1])
    vs=shape_vertices(shape)
    distance=min(_point_segment(point,a,b) for a,b in zip(vs,vs[1:]+vs[:1]))
    return -distance if _inside_polygon(point,vs) else distance

@dataclass(frozen=True)
class RayResult:
    end: Vec2
    distance: float | None
    hit_label: str | None
    @property
    def hit(self) -> bool: return self.distance is not None

@dataclass(frozen=True)
class Course:
    width: int
    height: int
    bounds: Rect
    obstacles: tuple[tuple[str, Shape], ...]
    def raycast(self, origin: Vec2, angle: float, max_distance: float) -> RayResult:
        direction=(cos(angle),sin(angle)); best=_distance_to_bounds_exit(origin,direction,self.bounds); label="course boundary"
        for name,shape in self.obstacles:
            d=_ray_shape_distance(origin,direction,shape)
            if d is not None and d < best: best,label=d,name
        if best <= max_distance: return RayResult((origin[0]+direction[0]*best,origin[1]+direction[1]*best),best,label)
        return RayResult((origin[0]+direction[0]*max_distance,origin[1]+direction[1]*max_distance),None,None)
    def segment_is_clear(self,start:Vec2,end:Vec2,radius:float)->bool:
        if not _inside_bounds_with_radius(end,radius,self.bounds) or not _inside_bounds_with_radius(start,radius,self.bounds): return False
        for _,shape in self.obstacles:
            if _segment_shape_distance(start,end,shape) <= radius: return False
        return True

def _inside_bounds_with_radius(p:Vec2,r:float,b:Rect)->bool:
    return b.left+r<=p[0]<=b.right-r and b.top+r<=p[1]<=b.bottom-r
def _distance_to_bounds_exit(o:Vec2,d:Vec2,b:Rect)->float:
    vals=[]
    for c,v,lo,hi in ((o[0],d[0],b.left,b.right),(o[1],d[1],b.top,b.bottom)):
        if v>1e-9: vals.append((hi-c)/v)
        elif v< -1e-9: vals.append((lo-c)/v)
    return min((x for x in vals if x>=0),default=float('inf'))
def _ray_shape_distance(o:Vec2,d:Vec2,s:Shape)->float|None:
    if isinstance(s,Circle):
        ox,oy=o[0]-s.cx,o[1]-s.cy; b=2*(ox*d[0]+oy*d[1]); c=ox*ox+oy*oy-s.radius*s.radius; disc=b*b-4*c
        if disc<0:return None
        roots=((-b-sqrt(disc))/2,(-b+sqrt(disc))/2); return min((x for x in roots if x>=0),default=None)
    if isinstance(s, Rect):
        # Slab intersection is equivalent to checking each rectangle edge,
        # including rays that start inside (which hit on their way out).
        near, far = float("-inf"), float("inf")
        for origin, direction, lo, hi in ((o[0], d[0], s.left, s.right), (o[1], d[1], s.top, s.bottom)):
            if abs(direction) < 1e-10:
                if origin < lo or origin > hi: return None
                continue
            first, last = (lo-origin)/direction, (hi-origin)/direction
            if first > last: first, last = last, first
            near, far = max(near, first), min(far, last)
            if near > far: return None
        return near if near >= 0 else far if far >= 0 else None
    vs=shape_vertices(s); hits=[]
    for a,b in zip(vs,vs[1:]+vs[:1]):
        ex,ey=b[0]-a[0],b[1]-a[1]; den=d[0]*ey-d[1]*ex
        if abs(den)<1e-10: continue
        ax,ay=a[0]-o[0],a[1]-o[1]; t=(ax*ey-ay*ex)/den; u=(ax*d[1]-ay*d[0])/den
        if t>=0 and 0<=u<=1:hits.append(t)
    return min(hits,default=None)
def _segments_intersect(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool:
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def on_segment(p, q, r):
        return (min(p[0], q[0]) - 1e-9 <= r[0] <= max(p[0], q[0]) + 1e-9
                and min(p[1], q[1]) - 1e-9 <= r[1] <= max(p[1], q[1]) + 1e-9)

    x, y, z, w = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    if x * y < 0 and z * w < 0:
        return True
    return ((abs(x) <= 1e-9 and on_segment(a, b, c))
            or (abs(y) <= 1e-9 and on_segment(a, b, d))
            or (abs(z) <= 1e-9 and on_segment(c, d, a))
            or (abs(w) <= 1e-9 and on_segment(c, d, b)))

def _segment_shape_distance(a:Vec2,b:Vec2,s:Shape)->float:
    if isinstance(s,Circle): return max(0.0,_point_segment((s.cx,s.cy),a,b)-s.radius)
    vs=shape_vertices(s)
    if _inside_polygon(a,vs) or _inside_polygon(b,vs): return 0.0
    best=float('inf')
    for c,d in zip(vs,vs[1:]+vs[:1]):
        if _segments_intersect(a,b,c,d): return 0.0
        best=min(best,_point_segment(a,c,d),_point_segment(b,c,d),_point_segment(c,a,b),_point_segment(d,a,b))
    return best
def distance_between(a:Vec2,b:Vec2)->float:return hypot(b[0]-a[0],b[1]-a[1])
