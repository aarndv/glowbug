import tempfile
import unittest
from pathlib import Path

from glowbug.geometry import Circle, Course, Polygon, Rect, shape_clearance
from glowbug.maps import MapDefinition, default_map, load_map, map_from_dict, map_to_dict, save_map


class MapsTests(unittest.TestCase):
    def test_roundtrip_every_shape(self):
        d=default_map()
        shapes=(Rect(100,100,40,30),Circle(250,120,20),Polygon(((320,100),(350,150),(290,150))),Polygon(((420,120),(450,150),(420,180),(390,150))))
        c=Course(900,650,d.course.bounds,tuple((f'Shape {i}',s) for i,s in enumerate(shapes)))
        d=MapDefinition('Shapes',c,d.start,d.waypoints)
        raw=map_to_dict(d)
        self.assertEqual([x['type'] for x in raw['obstacles']],['rectangle','circle','triangle','diamond'])
        self.assertEqual(map_from_dict(raw),d)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'map.json'; save_map(d,path); self.assertEqual(load_map(path),d)

    def test_clearance_raycast_and_swept_collision(self):
        shape=Circle(100,100,20)
        self.assertAlmostEqual(shape_clearance((100,100),shape),-20)
        c=Course(900,650,Rect(0,0,900,650),(('circle',shape),('box',Rect(200,90,20,40)),('poly',Polygon(((300,90),(330,120),(300,150))))) )
        self.assertFalse(c.segment_is_clear((50,100),(150,100),12))
        self.assertFalse(c.segment_is_clear((180,100),(240,100),12))
        self.assertFalse(c.segment_is_clear((280,120),(340,120),12))
        self.assertTrue(c.segment_is_clear((50,50),(150,50),12))
        ray=c.raycast((50,100),0,200)
        self.assertEqual(ray.hit_label,'circle'); self.assertAlmostEqual(ray.distance,30)
