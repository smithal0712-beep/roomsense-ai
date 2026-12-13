"""Which floor squares each sensor can see: coverage[i, j] = sensor i sees square j."""
import numpy as np

from .geometry import line_of_sight


def coverage_matrix(points, cells, radius, walls=None):
    """cover[i, j] is True if a sensor at point i can sense cell j."""
    dist = np.linalg.norm(points[:, None, :] - cells[None, :, :], axis=2)
    cover = dist <= radius
    if walls is not None and len(walls):
        cover &= line_of_sight(points, cells, walls)
    return cover


def build_cover(floor, walls, spots, sensor_range=4.0, half_angle=60,
                ceiling=2.4, person_height=1.0):
    """cover[i, j] = True if sensor spot i can see floor square j.

    Wall sensors look sideways in a cone (fx, fy = direction).
    Ceiling sensors (kind = "ceiling") look straight down and see a circle on the floor.
    """
    points = np.array([[s["x"], s["y"]] for s in spots], dtype=float)
    vec = floor[None, :, :] - points[:, None, :]
    dist = np.linalg.norm(vec, axis=2)
    cover = np.zeros((len(spots), len(floor)), dtype=bool)
    for i, s in enumerate(spots):
        if s.get("kind") == "ceiling":
            drop = max(ceiling - person_height, 0.1)          # ceiling down to a person's chest
            radius = min(drop * np.tan(np.radians(half_angle)),
                         np.sqrt(max(sensor_range ** 2 - drop ** 2, 0)))
            cover[i] = dist[i] <= radius
        else:
            f = np.array([s["fx"], s["fy"]], dtype=float)
            f = f / max(np.linalg.norm(f), 1e-9)
            cos_angle = (vec[i] @ f) / np.maximum(dist[i], 1e-9)
            cover[i] = (dist[i] <= sensor_range) & (cos_angle >= np.cos(np.radians(half_angle)))
    wall_array = np.array([[w["x1"], w["y1"], w["x2"], w["y2"]] for w in walls], dtype=float)
    if len(wall_array):
        cover &= line_of_sight(points, floor, wall_array)      # walls go up to the ceiling
    return cover
