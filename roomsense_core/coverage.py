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


def build_cover_3d(floor, walls, spots, sensor_range=4.0, half_angle=60, ceiling=2.4,
                   person_height=1.0, sensor_z=1.2, areas=()):
    """Height-aware version of build_cover: cover[i, j] = sensor i can see a person on square j.

    - A wall sensor sits sensor_z metres up and looks sideways: the person must be inside its
      cone (half_angle left/right of where it faces, and half_angle up/down).
    - A ceiling sensor sits at the ceiling and looks down: the person must be within
      half_angle of straight down.
    - Distance is measured in 3D (sensor to the person's chest), up to sensor_range.
    - Walls go floor to ceiling and always block. Furniture (areas) blocks only if the line
      of sight passes below its top; low things like a kitchen counter can be seen over.
    """
    from .geometry import furniture_blocks
    xy = np.array([[s["x"], s["y"]] for s in spots], dtype=float)
    z = np.array([ceiling if s.get("kind") == "ceiling" else sensor_z for s in spots], dtype=float)
    vec = floor[None, :, :] - xy[:, None, :]                     # (sensors, cells, 2)
    flat = np.linalg.norm(vec, axis=2)                           # floor distance
    dz = person_height - z[:, None]                              # person minus sensor height
    dist3d = np.sqrt(flat ** 2 + dz ** 2)
    half = np.radians(half_angle)
    cover = np.zeros((len(spots), len(floor)), dtype=bool)
    for i, s in enumerate(spots):
        if s.get("kind") == "ceiling":
            # angle away from straight down must be within half_angle
            cover[i] = np.arctan2(flat[i], np.maximum(-dz[i], 1e-9)) <= half + 1e-9
        else:
            f = np.array([s["fx"], s["fy"]], dtype=float)
            f = f / max(np.linalg.norm(f), 1e-9)
            cos_side = (vec[i] @ f) / np.maximum(flat[i], 1e-9)
            up_down = np.abs(np.arctan2(dz[i], np.maximum(flat[i], 1e-9)))
            cover[i] = (cos_side >= np.cos(half) - 1e-9) & (up_down <= half + 1e-9)
    cover &= dist3d <= sensor_range
    wall_array = np.array([[w["x1"], w["y1"], w["x2"], w["y2"]] for w in walls], dtype=float)
    if len(wall_array):
        cover &= line_of_sight(xy, floor, wall_array)
    if len(areas):
        sensors_xyz = np.column_stack([xy, z])
        cover &= ~furniture_blocks(sensors_xyz, floor, person_height, list(areas), ceiling)
    return cover
