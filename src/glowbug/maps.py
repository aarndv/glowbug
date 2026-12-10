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
MAX_FOOD_NODES=64
MAX_FILE_BYTES=2*1024*1024

@dataclass(frozen=True)
class FoodNode:
    x: float
    y: float
    radius: float = 16.0
    energy: float = 35.0
    respawn_steps: int = 0

@dataclass(frozen=True)
class MapDefinition:
    name: str
    course: Course
    start: Vec2
    waypoints: tuple[Vec2,...]
    # Optional per-obstacle fill colors; empty preserves the legacy appearance.
    obstacle_colors: tuple[tuple[int, int, int] | None, ...] = ()
    food_nodes: tuple[FoodNode, ...] = ()

def default_map()->MapDefinition:
    return MapDefinition('Default course', Course(900,650,Rect(30,30,840,590),(
        ('Barrier 1',Rect(200,70,60,430)),('Barrier 2',Rect(430,130,60,490)),('Barrier 3',Rect(650,70,60,430)))),
        (80.0,550.0),((300.,550.),(300.,70.),(520.,70.),(520.,550.),(760.,550.),(820.,550.)),
        food_nodes=(
            FoodNode(345.0, 320.0, 16.0, 35.0),
            FoodNode(460.0, 78.0, 16.0, 35.0),
            FoodNode(570.0, 360.0, 16.0, 35.0),
            FoodNode(680.0, 560.0, 16.0, 35.0),
        ))


def pinball_gauntlet_map()->MapDefinition:
    obstacles=(
        ('Top Wedge',Polygon(((150.,30.),(265.,30.),(150.,145.)))),
        ('Bottom Wedge',Polygon(((150.,620.),(265.,620.),(150.,505.)))),
        ('Bumper 1',Circle(240.,325.,42.)),
        ('Bumper 2',Circle(355.,190.,44.)),
        ('Bumper 3',Circle(355.,460.,44.)),
        ('Center Diamond',Polygon(((450.,255.),(512.,325.),(450.,395.),(388.,325.)))),
        ('Bumper 4',Circle(545.,190.,44.)),
        ('Bumper 5',Circle(545.,460.,44.)),
        ('Bumper 6',Circle(660.,325.,42.)),
        ('Exit North',Polygon(((635.,30.),(750.,30.),(750.,145.)))),
        ('Exit South',Polygon(((635.,620.),(750.,620.),(750.,505.)))),
    )
    colors=(
        (78,85,98),(78,85,98),
        (178,99,80),(77,132,158),(77,132,158),
        (172,139,73),
        (77,132,158),(77,132,158),(178,99,80),
        (78,85,98),(78,85,98),
    )
    return MapDefinition(
        'Pinball Gauntlet',
        Course(900,650,Rect(30,30,840,590),obstacles),
        (85.0,325.0),
        ((165.,235.),(295.,275.),(450.,115.),(605.,275.),(735.,235.),(815.,325.)),
        colors,
        food_nodes=(
            FoodNode(280.0, 190.0, 16.0, 32.0),
            FoodNode(280.0, 460.0, 16.0, 32.0),
            FoodNode(450.0, 110.0, 16.0, 40.0),
            FoodNode(450.0, 540.0, 16.0, 40.0),
            FoodNode(620.0, 190.0, 16.0, 32.0),
            FoodNode(620.0, 460.0, 16.0, 32.0),
        ),
    )


def twin_spiral_map()->MapDefinition:
    obstacles=(
        ('Outer West',Rect(145,130,38,490)),
        ('Outer North',Rect(183,130,535,38)),
        ('Outer East',Rect(680,168,38,355)),
        ('Inner South',Rect(275,485,405,38)),
        ('Inner West',Rect(275,255,38,230)),
        ('Inner North',Rect(313,255,255,38)),
    )
    colors=(
        (77,132,158),(77,132,158),(77,132,158),
        (104,145,112),(104,145,112),(104,145,112),
    )
    return MapDefinition(
        'Twin Spiral',
        Course(900,650,Rect(30,30,840,590),obstacles),
        (85.0,565.0),
        ((85.,80.),(785.,80.),(785.,565.),(228.,565.),(228.,212.),(622.,212.),(622.,385.),(450.,385.)),
        colors,
        food_nodes=(
            FoodNode(85.0, 310.0, 16.0, 35.0),
            FoodNode(450.0, 80.0, 16.0, 35.0),
            FoodNode(785.0, 320.0, 16.0, 35.0),
            FoodNode(450.0, 565.0, 16.0, 35.0),
            FoodNode(228.0, 350.0, 15.0, 35.0),
            FoodNode(480.0, 212.0, 15.0, 35.0),
        ),
    )


def canyon_split_map()->MapDefinition:
    obstacles=(
        ('Central Ridge',Rect(220,285,460,80)),
        ('North Tooth 1',Polygon(((310.,30.),(390.,30.),(350.,175.)))),
        ('North Tooth 2',Polygon(((435.,285.),(515.,285.),(475.,140.)))),
        ('North Tooth 3',Polygon(((555.,30.),(635.,30.),(595.,175.)))),
        ('South Pillar 1',Circle(330.,485.,45.)),
        ('South Pillar 2',Circle(465.,545.,40.)),
        ('South Pillar 3',Circle(595.,470.,45.)),
    )
    colors=(
        (78,85,98),
        (178,99,80),(178,99,80),(178,99,80),
        (104,145,112),(104,145,112),(104,145,112),
    )
    return MapDefinition(
        'Canyon Split',
        Course(900,650,Rect(30,30,840,590),obstacles),
        (80.0,325.0),
        ((170.,160.),(275.,220.),(350.,235.),(475.,85.),(595.,235.),(730.,175.),(820.,325.)),
        colors,
        food_nodes=(
            FoodNode(350.0, 230.0, 16.0, 35.0),
            FoodNode(475.0, 85.0, 16.0, 38.0),
            FoodNode(595.0, 230.0, 16.0, 35.0),
            FoodNode(395.0, 435.0, 16.0, 35.0),
            FoodNode(535.0, 425.0, 16.0, 35.0),
        ),
    )


def diamond_vault_map()->MapDefinition:
    obstacles=(
        ('West Chevron',Polygon(((185.,165.),(235.,165.),(165.,325.),(235.,485.),(185.,485.),(115.,325.)))),
        ('East Chevron',Polygon(((715.,165.),(665.,165.),(735.,325.),(665.,485.),(715.,485.),(785.,325.)))),
        ('North Bar',Polygon(((305.,115.),(595.,115.),(545.,165.),(355.,165.)))),
        ('South Bar',Polygon(((355.,485.),(545.,485.),(595.,535.),(305.,535.)))),
        ('Vault NW',Polygon(((325.,225.),(415.,225.),(325.,295.)))),
        ('Vault NE',Polygon(((575.,225.),(485.,225.),(575.,295.)))),
        ('Vault SW',Polygon(((325.,425.),(415.,425.),(325.,355.)))),
        ('Vault SE',Polygon(((575.,425.),(485.,425.),(575.,355.)))),
    )
    colors=(
        (132,116,157),(132,116,157),
        (77,132,158),(77,132,158),
        (172,139,73),(172,139,73),(172,139,73),(172,139,73),
    )
    return MapDefinition(
        'Diamond Vault',
        Course(900,650,Rect(30,30,840,590),obstacles),
        (85.0,555.0),
        ((245.,570.),(265.,325.),(450.,325.)),
        colors,
        food_nodes=(
            FoodNode(265.0, 325.0, 16.0, 35.0),
            FoodNode(450.0, 80.0, 16.0, 35.0),
            FoodNode(635.0, 325.0, 16.0, 35.0),
        ),
    )


def _hex_poly(cx: float, cy: float, r: float) -> Polygon:
    return Polygon(tuple((cx + r * math.cos(math.pi / 3 * k), cy + r * math.sin(math.pi / 3 * k)) for k in range(6)))


def honeycomb_hive_map()->MapDefinition:
    obstacles=(
        ('Cell 1',_hex_poly(235.,170.,56.)),
        ('Cell 2',_hex_poly(235.,325.,56.)),
        ('Cell 3',_hex_poly(235.,480.,56.)),
        ('Cell 4',_hex_poly(385.,248.,56.)),
        ('Cell 5',_hex_poly(385.,402.,56.)),
        ('Cell 6',_hex_poly(535.,170.,56.)),
        ('Cell 7',_hex_poly(535.,325.,56.)),
        ('Cell 8',_hex_poly(535.,480.,56.)),
        ('Cell 9',_hex_poly(685.,248.,56.)),
        ('Cell 10',_hex_poly(685.,402.,56.)),
    )
    colors=(
        (172,139,73),(172,139,73),(172,139,73),
        (178,99,80),(178,99,80),
        (172,139,73),(172,139,73),(172,139,73),
        (178,99,80),(178,99,80),
    )
    return MapDefinition(
        'Honeycomb Hive',
        Course(900,650,Rect(30,30,840,590),obstacles),
        (85.0,325.0),
        ((155.,248.),(310.,248.),(310.,325.),(460.,325.),(460.,248.),(610.,248.),(770.,325.),(815.,325.)),
        colors,
        food_nodes=(
            FoodNode(310.0, 248.0, 15.0, 32.0),
            FoodNode(310.0, 402.0, 15.0, 32.0),
            FoodNode(460.0, 325.0, 15.0, 36.0),
            FoodNode(610.0, 248.0, 15.0, 32.0),
            FoodNode(610.0, 402.0, 15.0, 32.0),
        ),
    )


def hourglass_choke_map()->MapDefinition:
    obstacles=(
        ('North Funnel',Polygon(((220.,30.),(680.,30.),(500.,230.),(400.,230.)))),
        ('South Funnel',Polygon(((220.,620.),(680.,620.),(500.,420.),(400.,420.)))),
        ('Throat Core',Circle(450.,325.,34.)),
        ('West Guard N',Circle(205.,205.,36.)),
        ('West Guard S',Circle(205.,445.,36.)),
        ('East Guard N',Circle(695.,205.,36.)),
        ('East Guard S',Circle(695.,445.,36.)),
    )
    colors=(
        (77,132,158),(77,132,158),
        (172,139,73),
        (132,116,157),(132,116,157),
        (132,116,157),(132,116,157),
    )
    return MapDefinition(
        'Hourglass Choke',
        Course(900,650,Rect(30,30,840,590),obstacles),
        (85.0,325.0),
        ((280.,325.),(450.,265.),(620.,325.),(815.,325.)),
        colors,
        food_nodes=(
            FoodNode(280.0, 325.0, 16.0, 35.0),
            FoodNode(450.0, 260.0, 15.0, 35.0),
            FoodNode(450.0, 390.0, 15.0, 35.0),
            FoodNode(620.0, 325.0, 16.0, 35.0),
        ),
    )


def asteroid_belt_map()->MapDefinition:
    obstacles=(
        ('Rock 1',Polygon(((185.,135.),(240.,110.),(275.,155.),(245.,205.),(190.,190.)))),
        ('Rock 2',Circle(225.,465.,48.)),
        ('Rock 3',Polygon(((330.,260.),(395.,235.),(430.,285.),(400.,345.),(335.,330.)))),
        ('Rock 4',Circle(410.,525.,38.)),
        ('Rock 5',Polygon(((485.,115.),(555.,95.),(595.,150.),(555.,200.),(495.,180.)))),
        ('Rock 6',Circle(560.,365.,52.)),
        ('Rock 7',Polygon(((665.,195.),(725.,175.),(755.,230.),(720.,285.),(665.,265.)))),
        ('Rock 8',Circle(695.,495.,44.)),
    )
    colors=(
        (78,85,98),(104,145,112),(178,99,80),(77,132,158),
        (132,116,157),(172,139,73),(78,85,98),(104,145,112),
    )
    return MapDefinition(
        'Asteroid Belt',
        Course(900,650,Rect(30,30,840,590),obstacles),
        (80.0,550.0),
        ((150.,340.),(290.,400.),(465.,430.),(465.,255.),(620.,275.),(815.,100.)),
        colors,
        food_nodes=(
            FoodNode(150.0, 340.0, 16.0, 35.0),
            FoodNode(300.0, 395.0, 16.0, 35.0),
            FoodNode(465.0, 255.0, 16.0, 38.0),
            FoodNode(620.0, 275.0, 16.0, 35.0),
        ),
    )


def switchback_fortress_map()->MapDefinition:
    obstacles=(
        ('Tier 1 Wall',Rect(30,175,670,34)),
        ('Tier 2 Wall',Rect(200,320,670,34)),
        ('Tier 3 Wall',Rect(30,465,670,34)),
        ('Guard 1',Circle(785.,192.,26.)),
        ('Guard 2',Circle(115.,337.,26.)),
        ('Guard 3',Circle(785.,482.,26.)),
    )
    colors=(
        (78,85,98),(78,85,98),(78,85,98),
        (178,99,80),(178,99,80),(178,99,80),
    )
    return MapDefinition(
        'Switchback Fortress',
        Course(900,650,Rect(30,30,840,590),obstacles),
        (85.0,565.0),
        ((730.,565.),(730.,410.),(170.,410.),(170.,265.),(730.,265.),(730.,105.),(85.,105.)),
        colors,
        food_nodes=(
            FoodNode(450.0, 560.0, 16.0, 35.0),
            FoodNode(725.0, 415.0, 16.0, 35.0),
            FoodNode(450.0, 410.0, 16.0, 35.0),
            FoodNode(175.0, 265.0, 16.0, 35.0),
            FoodNode(450.0, 265.0, 16.0, 35.0),
            FoodNode(450.0, 105.0, 16.0, 35.0),
        ),
    )


def clockwork_garden_map() -> MapDefinition:
    """Broken concentric rings with an off-axis entrance to the inner garden."""
    obstacles = (
        ('Outer West', Rect(220, 155, 30, 340)),
        ('Outer North', Rect(250, 125, 400, 30)),
        ('Outer East', Rect(650, 155, 30, 340)),
        ('Outer South West', Rect(250, 495, 105, 30)),
        ('Outer South East', Rect(465, 495, 185, 30)),
        ('Inner North', Rect(340, 235, 220, 28)),
        ('Inner South', Rect(340, 387, 220, 28)),
        ('Inner East', Rect(532, 263, 28, 124)),
        ('Escapement', Circle(450., 325., 30.)),
        ('West Topiary', Circle(125., 205., 40.)),
        ('East Topiary', Circle(775., 445., 40.)),
    )
    return MapDefinition(
        'Clockwork Garden', Course(900, 650, Rect(30, 30, 840, 590), obstacles),
        (85., 565.),
        ((410., 565.), (410., 455.), (295., 455.), (295., 325.), (365., 325.)),
        ((172,139,73),) * 5 + ((104,145,112),) * 3 + ((178,99,80),) + ((104,145,112),) * 2,
        food_nodes=(FoodNode(250., 565.), FoodNode(410., 455.),
                    FoodNode(295., 325.), FoodNode(605., 325.), FoodNode(450., 195.)),
    )


def shipwreck_cove_map() -> MapDefinition:
    """A split hull makes a sheltered channel between two rocky shorelines."""
    obstacles = (
        ('Port Hull', Polygon(((205., 240.), (300., 175.), (610., 175.), (710., 240.), (610., 275.), (300., 275.)))),
        ('Starboard Hull', Polygon(((205., 410.), (300., 375.), (610., 375.), (710., 410.), (610., 475.), (300., 475.)))),
        ('Broken Mast', Circle(445., 325., 20.)),
        ('North Reef', Polygon(((80., 80.), (205., 65.), (245., 125.), (170., 145.)))),
        ('North Shoal', Circle(760., 120., 45.)),
        ('South Reef', Polygon(((100., 495.), (190., 525.), (225., 595.), (90., 595.)))),
        ('South Shoal', Circle(750., 545., 40.)),
    )
    return MapDefinition(
        'Shipwreck Cove', Course(900, 650, Rect(30, 30, 840, 590), obstacles),
        (85., 325.),
        ((260., 325.), (365., 290.), (445., 290.), (525., 290.), (650., 325.), (815., 325.)),
        ((143,104,76),) * 2 + ((172,139,73),) + ((77,132,158),) * 4,
        food_nodes=(FoodNode(280., 325.), FoodNode(445., 80., 18., 45.),
                    FoodNode(590., 325.), FoodNode(445., 550., 18., 45.)),
    )


def crystal_grotto_map() -> MapDefinition:
    """Alternating faceted crystals leave a slalom through the cave."""
    obstacles = (
        ('Amethyst Fang', Polygon(((180., 30.), (270., 30.), (285., 145.), (225., 350.), (170., 145.)))),
        ('Jade Fang', Polygon(((320., 620.), (410., 620.), (425., 505.), (365., 300.), (310., 505.)))),
        ('Ice Fang', Polygon(((460., 30.), (550., 30.), (565., 145.), (505., 350.), (450., 145.)))),
        ('Amber Fang', Polygon(((600., 620.), (690., 620.), (705., 505.), (645., 300.), (590., 505.)))),
        ('Entrance Shard', Polygon(((95., 445.), (130., 480.), (95., 530.), (70., 480.)))),
        ('Exit Shard', Polygon(((790., 130.), (825., 175.), (790., 220.), (755., 175.)))),
    )
    return MapDefinition(
        'Crystal Grotto', Course(900, 650, Rect(30, 30, 840, 590), obstacles),
        (85., 325.),
        ((225., 400.), (295., 325.), (365., 250.), (435., 325.),
         (505., 400.), (575., 325.), (645., 250.), (815., 325.)),
        ((132,116,157), (104,145,112), (77,152,174), (172,139,73), (132,116,157), (77,152,174)),
        food_nodes=(FoodNode(225., 400.), FoodNode(365., 250.),
                    FoodNode(505., 400.), FoodNode(645., 250.)),
    )


def tidal_delta_map() -> MapDefinition:
    """Braided river islands offer a short central passage and wider side channels."""
    obstacles = (
        ('Headwater Island', Polygon(((195., 325.), (290., 240.), (360., 285.), (335., 365.), (260., 400.)))),
        ('Upper Sandbank', Polygon(((370., 180.), (535., 115.), (650., 175.), (565., 235.), (445., 230.)))),
        ('Lower Sandbank', Polygon(((370., 470.), (445., 420.), (565., 415.), (650., 475.), (535., 535.)))),
        ('River Heart', Polygon(((440., 325.), (510., 275.), (595., 325.), (510., 375.)))),
        ('Estuary North', Circle(725., 265., 38.)),
        ('Estuary South', Circle(725., 385., 38.)),
    )
    return MapDefinition(
        'Tidal Delta', Course(900, 650, Rect(30, 30, 840, 590), obstacles),
        (85., 325.),
        ((160., 195.), (295., 170.), (355., 240.), (395., 280.),
         (445., 255.), (615., 260.), (660., 325.), (815., 325.)),
        ((104,145,112), (172,156,103), (172,156,103), (104,145,112), (77,132,158), (77,132,158)),
        food_nodes=(FoodNode(295., 170.), FoodNode(395., 280.),
                    FoodNode(510., 255.), FoodNode(510., 395.), FoodNode(665., 325.)),
    )


def lantern_market_map() -> MapDefinition:
    """Staggered stalls turn a broad promenade into a sequence of small plazas."""
    obstacles = (
        ('Tea House', Rect(175, 100, 130, 140)),
        ('Silk House', Rect(175, 390, 130, 160)),
        ('Spice Stall', Rect(375, 220, 130, 210)),
        ('Pottery Stall', Rect(575, 100, 130, 140)),
        ('Noodle House', Rect(575, 390, 130, 160)),
        ('West Lantern', Circle(125., 315., 22.)),
        ('Plaza Lantern North', Circle(440., 115., 22.)),
        ('Plaza Lantern South', Circle(440., 535., 22.)),
        ('East Lantern', Circle(775., 315., 22.)),
    )
    return MapDefinition(
        'Lantern Market', Course(900, 650, Rect(30, 30, 840, 590), obstacles),
        (85., 565.),
        ((340., 565.), (340., 315.), (340., 175.), (540., 175.),
         (540., 315.), (740., 350.), (815., 440.)),
        ((178,99,80), (172,139,73), (104,145,112), (132,116,157), (77,132,158)) + ((196,149,73),) * 4,
        food_nodes=(FoodNode(240., 315.), FoodNode(340., 175.),
                    FoodNode(540., 315.), FoodNode(440., 475.), FoodNode(655., 315.)),
    )


def dragons_spine_map() -> MapDefinition:
    """A fossil's ribs create alternating pockets above and below its spine."""
    obstacles = (
        ('Tail', Polygon(((150., 325.), (245., 290.), (245., 360.)))),
        ('Vertebra West', Circle(300., 325., 38.)),
        ('Vertebra Heart', Circle(450., 325., 38.)),
        ('Vertebra East', Circle(600., 325., 38.)),
        ('Skull', Polygon(((715., 265.), (785., 290.), (810., 325.), (785., 360.), (715., 385.), (680., 325.)))),
        ('Rib West North', Polygon(((275., 295.), (240., 180.), (285., 110.), (275., 190.), (310., 295.)))),
        ('Rib Heart South', Polygon(((425., 355.), (390., 470.), (435., 540.), (425., 460.), (460., 355.)))),
        ('Rib East North', Polygon(((575., 295.), (540., 180.), (585., 110.), (575., 190.), (610., 295.)))),
    )
    return MapDefinition(
        "Dragon's Spine", Course(900, 650, Rect(30, 30, 840, 590), obstacles),
        (85., 325.),
        ((160., 430.), (350., 430.), (375., 325.), (375., 225.),
         (495., 225.), (515., 325.), (520., 430.), (730., 465.), (825., 430.)),
        ((174,158,118),) * 5 + ((132,116,94),) * 3,
        food_nodes=(FoodNode(220., 430.), FoodNode(375., 225.),
                    FoodNode(520., 430.), FoodNode(675., 200., 18., 45.), FoodNode(730., 465.)),
    )


def builtin_maps()->tuple[MapDefinition,...]:
    return (
        default_map(),
        pinball_gauntlet_map(),
        twin_spiral_map(),
        canyon_split_map(),
        diamond_vault_map(),
        honeycomb_hive_map(),
        hourglass_choke_map(),
        asteroid_belt_map(),
        switchback_fortress_map(),
        clockwork_garden_map(),
        shipwreck_cove_map(),
        crystal_grotto_map(),
        tidal_delta_map(),
        lantern_market_map(),
        dragons_spine_map(),
    )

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
    if len(d.food_nodes) > MAX_FOOD_NODES:
        raise ValueError(f'too many food nodes (max {MAX_FOOD_NODES})')
    for idx, node in enumerate(d.food_nodes):
        if not isinstance(node, FoodNode):
            raise ValueError(f'food node {idx} must be a FoodNode')
        nx = _number(node.x, f'food node {idx} x')
        ny = _number(node.y, f'food node {idx} y')
        nr = _number(node.radius, f'food node {idx} radius')
        ne = _number(node.energy, f'food node {idx} energy')
        if isinstance(node.respawn_steps, bool) or not isinstance(node.respawn_steps, int) or node.respawn_steps < 0:
            raise ValueError(f'food node {idx} respawn_steps must be a nonnegative integer')
        if nr <= 0 or nr > 120:
            raise ValueError(f'food node {idx} radius must be positive and at most 120')
        if ne <= 0 or ne > 1000:
            raise ValueError(f'food node {idx} energy must be positive and at most 1000')
        if not _on_canvas((nx, ny)) or not _inside((nx, ny), b):
            raise ValueError(f'food node {idx} must be inside bounds and canvas')
        if any(shape_clearance((nx, ny), s) < 0.0 for _, s in c.obstacles):
            raise ValueError(f'food node {idx} cannot be placed inside an obstacle')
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
    payload: dict[str, Any] = {'version':1,'name':d.name,'canvas':{'width':c.width,'height':c.height},'bounds':{'x':c.bounds.x,'y':c.bounds.y,'width':c.bounds.width,'height':c.bounds.height},'start':list(d.start),'waypoints':[list(p) for p in d.waypoints],'obstacles':obstacles}
    if d.food_nodes:
        payload['food_nodes'] = [
            {'x': f.x, 'y': f.y, 'radius': f.radius, 'energy': f.energy, 'respawn_steps': f.respawn_steps}
            for f in d.food_nodes
        ]
    return payload

def _keys(obj,allowed,where):
    extra=set(obj)-allowed; missing=allowed-set(obj)
    if extra: raise ValueError(f'unknown {where} fields: {", ".join(sorted(extra))}')
    if missing: raise ValueError(f'missing {where} fields: {", ".join(sorted(missing))}')

def map_from_dict(data:Any)->MapDefinition:
    if not isinstance(data,dict): raise ValueError('map JSON must be an object')
    allowed_top = {'version','name','canvas','bounds','start','waypoints','obstacles'} | ({'food_nodes'} if 'food_nodes' in data else set())
    _keys(data,allowed_top,'map')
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
    raw_food = data.get('food_nodes', [])
    if not isinstance(raw_food, list) or len(raw_food) > MAX_FOOD_NODES:
        raise ValueError(f'food_nodes must be an array of at most {MAX_FOOD_NODES} items')
    food_nodes: list[FoodNode] = []
    for i, item in enumerate(raw_food):
        if not isinstance(item, dict):
            raise ValueError(f'food node {i} must be an object')
        extra = set(item) - {'x', 'y', 'radius', 'energy', 'respawn_steps'}
        missing = {'x', 'y'} - set(item)
        if extra or missing:
            raise ValueError(f'food node {i} has invalid fields')
        respawn = item.get('respawn_steps', 0)
        if isinstance(respawn, bool) or not isinstance(respawn, int) or respawn < 0:
            raise ValueError(f'food node {i} respawn_steps must be a nonnegative integer')
        food_nodes.append(FoodNode(
            x=_number(item['x'], f'food node {i} x'),
            y=_number(item['y'], f'food node {i} y'),
            radius=_number(item.get('radius', 16.0), f'food node {i} radius'),
            energy=_number(item.get('energy', 35.0), f'food node {i} energy'),
            respawn_steps=respawn,
        ))
    d=MapDefinition(data['name'],Course(900,650,b,tuple(obs)),_point(data['start'],'start'),tuple(_point(p,'waypoint') for p in data['waypoints']),tuple(colors) if any(c is not None for c in colors) else (),tuple(food_nodes))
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


_GEO_CACHE: dict[int, tuple[MapDefinition, tuple]] = {}


def geodesic_field(d: MapDefinition, cell_size: float = 20.0) -> tuple[list[float], int, int, float, float]:
    """Compute shortest obstacle-free distance-to-goal on a 2D grid (cached per map)."""
    key = id(d)
    cached = _GEO_CACHE.get(key)
    if cached is not None and cached[0] == d:
        return cached[1]
    bounds = d.course.bounds
    cols = max(1, int(math.ceil(bounds.width / cell_size)) + 1)
    rows = max(1, int(math.ceil(bounds.height / cell_size)) + 1)
    total = cols * rows
    inf = 1e9
    dist = [inf] * total
    if not d.waypoints:
        payload = (dist, cols, rows, cell_size, 0.0)
        _GEO_CACHE[key] = (d, payload)
        return payload

    obstacles = d.course.obstacles
    walkable = [False] * total
    for r in range(rows):
        py = bounds.top + (r + 0.5) * cell_size
        if py < bounds.top + AGENT_RADIUS or py > bounds.bottom - AGENT_RADIUS:
            continue
        base = r * cols
        for c in range(cols):
            px = bounds.left + (c + 0.5) * cell_size
            if px < bounds.left + AGENT_RADIUS or px > bounds.right - AGENT_RADIUS:
                continue
            if all(shape_clearance((px, py), shape) >= AGENT_RADIUS for _, shape in obstacles):
                walkable[base + c] = True

    goal = d.waypoints[-1]
    gc = max(0, min(cols - 1, int((goal[0] - bounds.left) // cell_size)))
    gr = max(0, min(rows - 1, int((goal[1] - bounds.top) // cell_size)))
    g_idx = gr * cols + gc
    walkable[g_idx] = True
    dist[g_idx] = 0.0
    heap = [(0.0, gr, gc)]
    # Seed adjacent cells within goal platform radius so the field starts smoothly at the pad.
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            nr, nc = gr + dr, gc + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                n_idx = nr * cols + nc
                if walkable[n_idx]:
                    px = bounds.left + (nc + 0.5) * cell_size
                    py = bounds.top + (nr + 0.5) * cell_size
                    dd = math.hypot(px - goal[0], py - goal[1])
                    if dd <= 28.0 and dd < dist[n_idx]:
                        dist[n_idx] = dd
                        heappush(heap, (dd, nr, nc))

    diag = cell_size * 1.4142135623730951
    neighbors = ((-1, 0, cell_size), (1, 0, cell_size), (0, -1, cell_size), (0, 1, cell_size),
                 (-1, -1, diag), (-1, 1, diag), (1, -1, diag), (1, 1, diag))
    while heap:
        cur_d, r, c = heappop(heap)
        idx = r * cols + c
        if cur_d > dist[idx]:
            continue
        for dr, dc, step_d in neighbors:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                n_idx = nr * cols + nc
                if not walkable[n_idx]:
                    continue
                nd = cur_d + step_d
                if nd < dist[n_idx]:
                    dist[n_idx] = nd
                    heappush(heap, (nd, nr, nc))

    start_dist = _sample_geodesic_bilinear(dist, cols, rows, cell_size, bounds, d.start)
    if start_dist >= inf * 0.5:
        sc = max(0, min(cols - 1, int((d.start[0] - bounds.left) // cell_size)))
        sr = max(0, min(rows - 1, int((d.start[1] - bounds.top) // cell_size)))
        best = inf
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = sr + dr, sc + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    best = min(best, dist[nr * cols + nc])
        start_dist = best if best < inf * 0.5 else math.hypot(goal[0] - d.start[0], goal[1] - d.start[1])

    payload = (dist, cols, rows, cell_size, float(start_dist))
    if len(_GEO_CACHE) > 8:
        _GEO_CACHE.clear()
    _GEO_CACHE[key] = (d, payload)
    return payload


def _sample_geodesic_bilinear(
    dist: list[float], cols: int, rows: int, cell_size: float, bounds: Rect, point: Vec2
) -> float:
    """Bilinearly interpolate finite geodesic distances from the 4 surrounding cell centers."""
    gx = (point[0] - bounds.left) / cell_size - 0.5
    gy = (point[1] - bounds.top) / cell_size - 0.5
    c0 = max(0, min(cols - 1, int(math.floor(gx))))
    r0 = max(0, min(rows - 1, int(math.floor(gy))))
    c1 = min(cols - 1, c0 + 1)
    r1 = min(rows - 1, r0 + 1)
    fx = max(0.0, min(1.0, gx - c0))
    fy = max(0.0, min(1.0, gy - r0))
    samples = (
        (dist[r0 * cols + c0], (1.0 - fx) * (1.0 - fy)),
        (dist[r0 * cols + c1], fx * (1.0 - fy)),
        (dist[r1 * cols + c0], (1.0 - fx) * fy),
        (dist[r1 * cols + c1], fx * fy),
    )
    weighted = 0.0
    total_w = 0.0
    for val, w in samples:
        if val < 1e8 and w > 0.0:
            weighted += val * w
            total_w += w
    if total_w > 1e-12:
        return weighted / total_w
    # Fallback to nearest finite cell among the 4 corners.
    finite = [val for val, _ in samples if val < 1e8]
    return min(finite) if finite else 1e9


def geodesic_distance_at(d: MapDefinition, point: Vec2) -> float:
    """Return smooth bilinearly interpolated obstacle-free distance to goal at point."""
    dist, cols, rows, cell_size, _ = geodesic_field(d)
    return _sample_geodesic_bilinear(dist, cols, rows, cell_size, d.course.bounds, point)


def geodesic_progress(d: MapDefinition, point: Vec2) -> float:
    """Return smooth normalized [0, 1] corridor progress toward the goal at point."""
    dist, cols, rows, cell_size, start_dist = geodesic_field(d)
    if start_dist <= 1e-6:
        return 0.0
    val = _sample_geodesic_bilinear(dist, cols, rows, cell_size, d.course.bounds, point)
    if val >= 1e8:
        return 0.0
    return max(0.0, min(1.0, 1.0 - val / start_dist))


def goal_progress_at(d: MapDefinition, x: float, y: float) -> float:
    """Convenience wrapper returning bilinearly interpolated goal progress at (x, y)."""
    return geodesic_progress(d, (x, y))
