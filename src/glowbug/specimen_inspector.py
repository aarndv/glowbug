"""Full-screen, read-only inspector for one evolved episode."""
from __future__ import annotations

from bisect import bisect_right
from math import cos, pi, sin

import pygame

from .geometry import Circle, Polygon, Rect
from .families import family_color
from .simulation import Outcome
from .training import EpisodeResult
from .goal import GOAL_LABEL, sensed_ray
from .goal_drawing import draw_goal_platform


BG = (20, 20, 21)
PANEL = (27, 27, 29)
CARD = (37, 37, 40)
INK = (237, 237, 237)
MUTED = (160, 160, 164)
AMBER = (255, 195, 84)
GREEN = (124, 191, 141)
RED = (215, 111, 98)


class SpecimenInspector:
    """Inspect and replay an EpisodeResult without constructing a live Episode."""

    def __init__(self, result: EpisodeResult, step: float = 0.0, selection_status: str = "Not selected yet") -> None:
        self.result = result
        self.elapsed = max(0.0, min(float(step), float(result.steps)))
        self.selection_status = str(selection_status)
        self.paused = True
        self.speed = 1.0
        self.zoom = 1.0
        self.detail_scroll = 0
        self._buttons = {}
        self._dragging = False
        self._drag_y = 0
        self._viewport = pygame.Rect(0, 0, 0, 0)
        self._detail_rect = pygame.Rect(0, 0, 0, 0)
        self._close_rect = pygame.Rect(0, 0, 0, 0)
        self._zoom_in_rect = pygame.Rect(0, 0, 0, 0)
        self._zoom_out_rect = pygame.Rect(0, 0, 0, 0)

    def update(self, elapsed: float) -> None:
        if not self.paused and self.result.steps > 0:
            self.elapsed = min(float(self.result.steps), self.elapsed + max(0.0, elapsed) * 60.0 * self.speed)
            if self.elapsed >= self.result.steps:
                self.paused = True

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return True
            if event.key == pygame.K_SPACE:
                self.paused = not self.paused
            elif event.key == pygame.K_RIGHT:
                self.elapsed = min(float(self.result.steps), self.elapsed + 1.0)
                self.paused = True
            elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                self.zoom = min(4.0, self.zoom * 1.2)
            elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                self.zoom = max(.5, self.zoom / 1.2)
            elif event.key == pygame.K_LEFTBRACKET:
                self.speed = max(.125, self.speed / 2)
            elif event.key == pygame.K_RIGHTBRACKET:
                self.speed = min(64.0, self.speed * 2)
        elif event.type == pygame.MOUSEWHEEL:
            position = pygame.mouse.get_pos()
            if self._detail_rect.collidepoint(position):
                self.detail_scroll = max(0, self.detail_scroll - event.y * 40)
            elif self._viewport.collidepoint(position):
                self.zoom = max(.5, min(4.0, self.zoom * (1.12 ** event.y)))
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                target = next((key for key, rect in self._buttons.items() if rect.collidepoint(event.pos)), None)
                if target == "play":
                    if self.elapsed >= self.result.steps:
                        self.elapsed = 0.0
                    self.paused = not self.paused
                elif target == "restart":
                    self.elapsed = 0.0
                    self.paused = True
                elif target == "step":
                    self.elapsed = min(float(self.result.steps), self.elapsed + 1.0)
                    self.paused = True
                elif target == "slower":
                    self.speed = max(.125, self.speed / 2)
                elif target == "faster":
                    self.speed = min(64.0, self.speed * 2)
                if target is not None:
                    return False
                if self._close_rect.collidepoint(event.pos):
                    return True
                if self._zoom_in_rect.collidepoint(event.pos):
                    self.zoom = min(4.0, self.zoom * 1.2)
                elif self._zoom_out_rect.collidepoint(event.pos):
                    self.zoom = max(.5, self.zoom / 1.2)
                elif self._detail_rect.collidepoint(event.pos):
                    self._dragging, self._drag_y = True, event.pos[1]
                elif self._viewport.collidepoint(event.pos):
                    self._dragging, self._drag_y = True, event.pos[1]
            elif event.button == 4:
                if self._viewport.collidepoint(event.pos): self.zoom = min(4.0, self.zoom * 1.12)
                elif self._detail_rect.collidepoint(event.pos): self.detail_scroll = max(0, self.detail_scroll - 36)
            elif event.button == 5:
                if self._viewport.collidepoint(event.pos): self.zoom = max(.5, self.zoom / 1.12)
                elif self._detail_rect.collidepoint(event.pos): self.detail_scroll += 36
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self._dragging = False
        elif event.type == pygame.MOUSEMOTION and self._dragging:
            delta = event.pos[1] - self._drag_y
            self._drag_y = event.pos[1]
            if self._detail_rect.collidepoint(event.pos): self.detail_scroll = max(0, self.detail_scroll - delta)
        return False

    def draw(self, surface: pygame.Surface, fonts: dict, mouse: tuple) -> None:
        scrim = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        scrim.fill((0, 0, 0, 160))
        surface.blit(scrim, (0, 0))
        w, h = surface.get_size()
        if w < 1120 or h < 720:
            rect = pygame.Rect(10, 10, max(1, w-20), max(1, h-20))
        else:
            rect = pygame.Rect(24, 24, w-48, h-48)
        pygame.draw.rect(surface, BG, rect, border_radius=12)
        pygame.draw.rect(surface, (67, 72, 75), rect, 1, border_radius=12)
        title_font = self._font(fonts, "title", "large", "header")
        body_font = self._font(fonts, "regular", "body", "small")
        small_font = self._font(fonts, "small", "regular", "body")
        pad = 22
        header_h = 64
        title = self.result.codename
        family_name = getattr(self.result, "family_name", "")
        is_baseline = (self.result.baseline_action_seed is not None) or not family_name
        identity_color = MUTED if is_baseline else family_color(family_name)
        pygame.draw.rect(surface, identity_color, pygame.Rect(rect.x + 8, rect.y + 12, 5, header_h - 22), border_radius=2)
        pygame.draw.rect(surface, identity_color, pygame.Rect(rect.x + pad, rect.y + 15, 12, 24), border_radius=3)
        self._text(surface, title_font, title, INK, (rect.x+pad+20, rect.y+15), rect.width-190)
        self._close_rect = pygame.Rect(rect.right-pad-38, rect.y+14, 38, 34)
        pygame.draw.rect(surface, CARD, self._close_rect, border_radius=7)
        self._text(surface, body_font, "×", INK, self._close_rect.center, center=True)
        content_top = rect.y + header_h
        content_bottom = rect.bottom - 58
        content_h = max(100, content_bottom-content_top)
        left_w = int((rect.width-3*pad)*.62)
        left = pygame.Rect(rect.x+pad, content_top, left_w, content_h)
        right = pygame.Rect(left.right+pad, content_top, rect.right-pad-(left.right+pad), content_h)
        self._viewport = pygame.Rect(left.x, left.y, left.width, max(120, left.height-54))
        self._detail_rect = right.copy()
        pygame.draw.rect(surface, PANEL, left, border_radius=9)
        pygame.draw.rect(surface, PANEL, right, border_radius=9)
        self._draw_course(surface, self._viewport, small_font)
        self._zoom_out_rect = pygame.Rect(left.x+10, left.bottom-43, 34, 32)
        self._zoom_in_rect = pygame.Rect(left.x+50, left.bottom-43, 34, 32)
        for r, label in ((self._zoom_out_rect, "−"), (self._zoom_in_rect, "+")):
            pygame.draw.rect(surface, CARD, r, border_radius=6); self._text(surface, body_font, label, INK, r.center, center=True)
        self._buttons = {}
        for key, label, offset, width in (
            ("play", "Play" if self.paused else "Pause", 96, 64),
            ("restart", "Restart", 168, 64), ("step", "Step", 240, 56),
            ("slower", "<", 304, 32), ("faster", ">", 416, 32),
        ):
            button = pygame.Rect(left.x + offset, left.bottom - 43, width, 32)
            self._buttons[key] = button
            pygame.draw.rect(surface, CARD, button, border_radius=6)
            self._text(surface, body_font, label, INK, button.center, center=True)
        self._text(surface, small_font, f"{self.speed:g}x", MUTED, (left.x + 350, left.bottom - 35), 60)
        self._draw_details(surface, right, body_font, small_font)
        pygame.draw.line(surface, (58, 63, 66), (rect.x+pad, content_bottom+13), (rect.right-pad, content_bottom+13), 1)
        footer = "Space: pause/play   ·   →: step   ·   [ / ]: speed   ·   Wheel: zoom / scroll details"
        self._text(surface, small_font, footer, MUTED, (rect.x+pad, rect.bottom-35), rect.width*.65)
        self._text(surface, small_font, "Speed: [ / ]", MUTED, (rect.right-pad-120, rect.bottom-35), 120)

    def _draw_course(self, surface, viewport, font):
        result = self.result
        identity_color = MUTED if result.baseline_action_seed is not None else family_color(result.family_name)
        definition = result.map_definition
        course = definition.course
        surface.set_clip(viewport)
        pygame.draw.rect(surface, (35, 35, 37), viewport, border_radius=9)
        pos, _, _ = self._state()
        diameter = 2 * (result.sensor_config.ray_length + 30)
        scale = min((viewport.width - 48) / diameter, (viewport.height - 64) / diameter) * self.zoom
        ox = viewport.centerx - pos[0] * scale
        oy = viewport.centery - pos[1] * scale
        def p(point): return int(ox+point[0]*scale), int(oy+point[1]*scale)
        b=course.bounds
        pygame.draw.rect(surface, (29, 29, 31), pygame.Rect(p((b.x,b.y)),(max(1,int(b.width*scale)),max(1,int(b.height*scale)))))
        pygame.draw.rect(surface, (78, 78, 82), pygame.Rect(p((b.x,b.y)),(max(1,int(b.width*scale)),max(1,int(b.height*scale)))), 2)
        if result.goal_platform_enabled:
            draw_goal_platform(surface, p(definition.waypoints[-1]), scale)
        for name,shape in course.obstacles:
            color=(96,105,104)
            if isinstance(shape,Rect): pygame.draw.rect(surface,color,pygame.Rect(p((shape.x,shape.y)),(max(1,int(shape.width*scale)),max(1,int(shape.height*scale)))))
            elif isinstance(shape,Circle): pygame.draw.circle(surface,color,p((shape.cx,shape.cy)),max(1,int(shape.radius*scale)))
            elif isinstance(shape,Polygon): pygame.draw.polygon(surface,color,[p(v) for v in shape.vertices])
            if scale > .5: self._text(surface,font,name,(193,195,184),p(self._shape_center(shape)))
        for point in definition.waypoints:
            pygame.draw.circle(surface, AMBER, p(point), max(3,int(4*scale)))
        path = result.path
        if len(path)>1: pygame.draw.lines(surface,identity_color,False,[p(point) for point in path],max(1,int(2*scale)))
        current = self._state()
        pos, heading, fuel = current
        rays=[]
        for rel in result.genome.ray_angles:
            hit=sensed_ray(course,pos,heading+rel,result.sensor_config.ray_length,definition.waypoints[-1] if result.goal_platform_enabled else None)
            rays.append(hit)
            pygame.draw.line(surface,(115,194,145) if hit.hit_label==GOAL_LABEL else (203,157,77) if hit.hit else (113,124,119),p(pos),p(hit.end),1)
            if hit.hit: pygame.draw.circle(surface,(115,194,145) if hit.hit_label==GOAL_LABEL else (239,191,100),p(hit.end),2)
        center=p(pos); radius=max(7,int(12*scale))
        pygame.draw.circle(surface,identity_color,center,radius)
        pygame.draw.circle(surface,(44,48,47),center,radius,2)
        tip=p((pos[0]+cos(heading)*18,pos[1]+sin(heading)*18))
        pygame.draw.line(surface,(44,48,47),center,tip,max(2,int(2*scale)))
        surface.set_clip(None)
        self._text(surface,font,f"Position {pos[0]:.1f}, {pos[1]:.1f}   Heading {heading*180/pi:.1f}°   Fuel {fuel:.2f}",MUTED,(viewport.x+10,viewport.bottom-22),viewport.width-20)

    def _state(self):
        r=self.result
        if not r.path: return (r.map_definition.start,0.0,r.fuel_config.start_amount)
        index=max(0,bisect_right(r.path_steps,self.elapsed)-1)
        index=min(index,len(r.path)-1)
        position=r.path[index]; heading=r.path_headings[min(index,len(r.path_headings)-1)]; fuel=r.path_fuel[min(index,len(r.path_fuel)-1)]
        if index+1<len(r.path) and index+1<len(r.path_steps):
            a,b=r.path_steps[index],r.path_steps[index+1]
            t=max(0,min(1,(self.elapsed-a)/(b-a))) if b>a else 0
            nxt=r.path[index+1]; position=(position[0]+(nxt[0]-position[0])*t,position[1]+(nxt[1]-position[1])*t)
            heading=r.path_headings[index]+(r.path_headings[index+1]-r.path_headings[index])*t
            fuel=r.path_fuel[index]+(r.path_fuel[index+1]-r.path_fuel[index])*t
        return position,heading,fuel

    def _draw_details(self,surface,rect,body,small):
        r=self.result
        family_name=getattr(r,"family_name","")
        is_baseline=(r.baseline_action_seed is not None) or not family_name
        rows=[("Identity",None),("Name",r.codename),("Family",family_name if not is_baseline else "Baseline / unassigned"),("Generation / candidate",f"{r.generation} / {r.candidate}"),("Seed",str(r.seed)),("Map",r.map_definition.name),("Selection",self.selection_status),
              ("Current state",None),("Step",f"{self.elapsed:.2f} / {r.steps}"),("Position",f"{self._state()[0][0]:.2f}, {self._state()[0][1]:.2f}"),("Heading",f"{self._state()[1]*180/pi:.2f}°"),("Fuel",f"{self._state()[2]:.3f} / {r.fuel_config.capacity:g}"),("Sensor readings",self._sensor_summary()),
              ("Final result",None),("Outcome",self._outcome_label()),("Episode duration",f"{r.steps} / {r.step_limit} steps · {r.steps/60:.2f}s of {r.step_limit/60:.2f}s limit"),("Fitness",f"{r.fitness:.4f}"),("Progress score",str(r.progress_score)),("Steps",str(r.steps)),("Fuel remaining at end",f"{r.fuel_remaining:.4f}"),("Episode fuel consumed",f"{r.fuel_consumed:.4f}"),("Episode fuel recharged",f"{r.fuel_recharged:.4f}"),("Episode detector cost",f"{r.detector_fuel_consumed:.4f}"),
              ("Configuration",None),("Fuel config",f"start {r.fuel_config.start_amount:g}; capacity {r.fuel_config.capacity:g}; movement {r.fuel_config.movement_cost:g}; recharge ×{r.fuel_config.recharge_multiplier:g}; range {r.fuel_config.charge_range:g}; border walls {'on' if r.fuel_config.recharge_at_walls else 'off'}"),("Sensor config",f"length {r.sensor_config.ray_length:g}; allowed rays {r.sensor_config.min_rays}–{r.sensor_config.max_rays}; cost/ray/s {r.sensor_config.fuel_per_ray_second:g}"),("Parent codes",", ".join(r.parent_codes) or "None"),
              ("Ray readings · current heading",None)]
        for i,angle in enumerate(r.genome.ray_angles):
            hit=sensed_ray(r.map_definition.course,self._state()[0],self._state()[1]+angle,r.sensor_config.ray_length,r.map_definition.waypoints[-1] if r.goal_platform_enabled else None)
            rows.append((f"Ray {i+1} · {angle*180/pi:.1f}° rel",f"{hit.hit_label or 'no hit'} · {hit.distance:.2f}px" if hit.hit else f"no hit · {r.sensor_config.ray_length:.2f}px"))
        rows.extend([("Policy weights",None)])
        backend=getattr(r,"evaluation_backend",None)
        fitness_version=getattr(r,"fitness_version",None)
        if backend is not None: rows.append(("Evaluation backend",str(backend)))
        if fitness_version is not None: rows.append(("Fitness version",str(fitness_version)))
        if r.goal_platform_enabled:
            fitness_row = next(i for i, row in enumerate(rows) if row[0] == "Fitness")
            rows.insert(fitness_row + 1, ("Best body coverage on goal", f"{r.peak_goal_overlap:.1%}"))
        rows.extend((f"w{i}",f"{v:.6f}") for i,v in enumerate(r.genome.weights))
        surface.set_clip(rect.inflate(-12,-12))
        y=rect.y+12-self.detail_scroll
        for label,value in rows:
            if value is None:
                self._text(surface, small, label, AMBER, (rect.x + 13, y), rect.width - 26)
                y += 26
            else:
                label_lines = self._wrapped(label, small, int(rect.width * .40))
                value_lines = self._wrapped(str(value), body, int(rect.width * .51))
                height = max(len(label_lines) * (small.get_height() + 2), len(value_lines) * (body.get_height() + 2)) + 8
                if y + height >= rect.y and y < rect.bottom:
                    for index, text in enumerate(label_lines):
                        self._text(surface, small, text, MUTED, (rect.x + 13, y + index * (small.get_height() + 2)))
                    for index, text in enumerate(value_lines):
                        self._text(surface, body, text, INK, (rect.x + rect.width * .45, y + index * (body.get_height() + 2)))
                y += height
        surface.set_clip(None)
        max_scroll = max(0, y + self.detail_scroll - rect.bottom + 8)
        self.detail_scroll = min(max_scroll, self.detail_scroll)
        if max_scroll:
            track = pygame.Rect(rect.right - 6, rect.y + 8, 3, rect.height - 16)
            height = max(24, round(track.height * rect.height / (rect.height + max_scroll)))
            top = track.y + round((track.height - height) * self.detail_scroll / max_scroll)
            pygame.draw.rect(surface, MUTED, (track.x, top, track.width, height), border_radius=2)

    @staticmethod
    def _wrapped(text, font, width):
        lines, current = [], ""
        for character in str(text):
            if character == "\n" or (current and font.size(current + character)[0] > width):
                lines.append(current)
                current = "" if character == "\n" else character
            else:
                current += character
        if current or not lines:
            lines.append(current)
        return lines

    def _sensor_summary(self):
        pos,heading,_=self._state(); parts=[]
        for i,a in enumerate(self.result.genome.ray_angles):
            hit=sensed_ray(self.result.map_definition.course,pos,heading+a,self.result.sensor_config.ray_length,self.result.map_definition.waypoints[-1] if self.result.goal_platform_enabled else None)
            parts.append(f"{i+1}: {hit.distance:.1f}px" if hit.hit else f"{i+1}: clear")
        return ", ".join(parts)

    def _outcome_label(self):
        if self.result.outcome is Outcome.TIMEOUT:
            return f"Timeout · episode step limit reached ({self.result.step_limit} steps)"
        return self.result.outcome.value

    @staticmethod
    def _shape_center(shape):
        if isinstance(shape,Rect): return shape.x+shape.width/2,shape.y+shape.height/2
        if isinstance(shape,Circle): return shape.cx,shape.cy
        return (sum(p[0] for p in shape.vertices)/len(shape.vertices),sum(p[1] for p in shape.vertices)/len(shape.vertices))

    @staticmethod
    def _font(fonts,*keys):
        for key in keys:
            if key in fonts: return fonts[key]
        return pygame.font.Font(None,20)

    @staticmethod
    def _text(surface,font,text,color,pos,max_width=None,center=False,wrap=False):
        text=str(text)
        if center:
            img=font.render(text,True,color); surface.blit(img,img.get_rect(center=pos)); return
        if max_width is None: max_width=surface.get_width()-pos[0]
        words=text.split()
        lines=[]; line=""
        for word in words:
            candidate=(line+" "+word).strip()
            if font.size(candidate)[0] <= max_width: line=candidate
            elif wrap and line: lines.append(line); line=word
            else:
                line=candidate
                while font.size(line)[0]>max_width and line:
                    line=line[:-1]
                if line and not wrap: line=line[:-1]+"…"; break
        if line: lines.append(line)
        for index,line in enumerate(lines):
            surface.blit(font.render(line,True,color),(int(pos[0]),int(pos[1]+index*(font.get_height()+2))))

