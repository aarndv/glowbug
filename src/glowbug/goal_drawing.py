"""Shared visual for the passable goal platform."""
import pygame

from .goal import PLATFORM_RADIUS


def draw_goal_platform(surface, center, scale):
    radius = max(3, round(PLATFORM_RADIUS * scale))
    pygame.draw.circle(surface, (35, 68, 47), center, radius)
    pygame.draw.circle(surface, (115, 194, 145), center, radius, max(1, round(scale * 2)))
    pygame.draw.circle(surface, (62, 113, 79), center, max(1, round((PLATFORM_RADIUS - 12) * scale)), 1)
