"""Golden tests for RoomSense AI's core: coverage, walls and NSGA-II.

Run from the project folder with:   python -m pytest
If any test fails after a change, the change broke something that used to work.
"""
from itertools import combinations

import numpy as np
import pytest

from optimizer import line_of_sight, non_dominated_sort
from room_model import make_floor, build_cover, optimize
from blueprint_agent import auto_candidates


# ---------- My real room (same numbers as the Room Planner page) ----------
W, H = 6.05, 3.59
AREAS = [
    {"name": "Bath + toilet",   "x1": 0.00, "y1": 0.00, "x2": 2.68, "y2": 1.20, "height": 2.4},
    {"name": "Wardrobe",        "x1": 2.68, "y1": 0.00, "x2": 5.12, "y2": 0.83, "height": 2.0},
    {"name": "Kitchen counter", "x1": 0.00, "y1": 3.21, "x2": 1.66, "y2": 3.59, "height": 0.85},
]
WALLS = [
    {"label": "Bath front",     "x1": 0.00, "y1": 1.20, "x2": 2.68, "y2": 1.20},
    {"label": "Bath side",      "x1": 2.68, "y1": 0.00, "x2": 2.68, "y2": 1.20},
    {"label": "Wardrobe front", "x1": 2.68, "y1": 0.83, "x2": 5.12, "y2": 0.83},
    {"label": "Wardrobe side",  "x1": 5.12, "y1": 0.00, "x2": 5.12, "y2": 0.83},
    {"label": "Sliding door",   "x1": 2.68, "y1": 1.20, "x2": 2.68, "y2": 3.59},
]
SPOTS = [
    {"name": "A",  "x": 2.78, "y": 2.00, "fx": 1,  "fy": 0},
    {"name": "B",  "x": 2.78, "y": 3.45, "fx": 1,  "fy": -1},
    {"name": "C",  "x": 4.20, "y": 3.49, "fx": 0,  "fy": -1},
    {"name": "D",  "x": 5.60, "y": 0.10, "fx": 0,  "fy": 1},
    {"name": "K1", "x": 0.10, "y": 2.40, "fx": 1,  "fy": 0},
    {"name": "K2", "x": 2.58, "y": 2.00, "fx": -1, "fy": 0},
    {"name": "K3", "x": 1.90, "y": 3.10, "fx": 0,  "fy": -1},
]


@pytest.fixture(scope="module")
def my_room():
    floor = make_floor(W, H, AREAS, cell=0.5)
    cover = build_cover(floor, WALLS, SPOTS, sensor_range=4.0, half_angle=60)
    return floor, cover


def brute_force_best(cover, k):
    """Best coverage (%) using exactly k sensors, by trying every combination."""
    return max(cover[list(c)].any(axis=0).mean() * 100
               for c in combinations(range(len(cover)), k))


def test_my_room_known_result(my_room):
    """The result I showed my professor: 4 sensors cover 98.4% of 61 floor squares."""
    floor, cover = my_room
    results = optimize(cover, generations=100)
    four = next(r for r in results if r["radars"] == 4)
    assert len(floor) == 61
    assert round(four["coverage"], 1) == 98.4


def test_nsga2_matches_brute_force(my_room):
    """For every sensor count NSGA-II reports, nobody can do better (checked by brute force)."""
    _, cover = my_room
    for r in optimize(cover, generations=100):
        assert r["coverage"] == pytest.approx(brute_force_best(cover, r["radars"]))


def test_wall_blocks_view():
    """A wall between the sensor and the square hides it; no wall, it's visible."""
    sensor = np.array([[0.0, 0.0]])
    square = np.array([[2.0, 0.0]])
    wall = np.array([[1.0, -1.0, 1.0, 1.0]])          # vertical wall at x = 1
    assert not line_of_sight(sensor, square, wall)[0, 0]
    far_wall = np.array([[5.0, -1.0, 5.0, 1.0]])      # wall behind the square
    assert line_of_sight(sensor, square, far_wall)[0, 0]


def test_ceiling_sensor_sees_its_circle():
    """Ceiling 2.4 m, person 1.0 m, half angle 60 deg -> radius = 1.4 * tan(60) = 2.42 m."""
    floor = np.array([[3.0, 3.0], [3.0 + 2.3, 3.0], [3.0 + 2.6, 3.0]])
    spot = [{"name": "C1", "x": 3.0, "y": 3.0, "fx": 0, "fy": 0, "kind": "ceiling"}]
    cover = build_cover(floor, [], spot, sensor_range=4.0, half_angle=60, ceiling=2.4)
    assert cover[0].tolist() == [True, True, False]


def test_wall_sensor_only_sees_in_front():
    """A wall sensor facing right sees a square in front of it, not one behind it."""
    floor = np.array([[3.0, 2.0], [0.5, 2.0]])
    spot = [{"name": "S1", "x": 1.0, "y": 2.0, "fx": 1, "fy": 0}]
    cover = build_cover(floor, [], spot, sensor_range=4.0, half_angle=60)
    assert cover[0].tolist() == [True, False]


def test_non_dominated_sort():
    """(1 sensor, 50%) and (2 sensors, 90%) are both best; (2 sensors, 40%) is beaten."""
    F = np.array([[1, -0.5], [2, -0.9], [2, -0.4]])
    fronts = non_dominated_sort(F)
    assert sorted(fronts[0].tolist()) == [0, 1]
    assert fronts[1].tolist() == [2]


def test_auto_spots_avoid_furniture():
    """Automatic sensor spots are inside the room and never inside a wardrobe or bathroom."""
    spots = auto_candidates(W, H, AREAS, WALLS, use_ceiling=True)
    assert spots
    for s in spots:
        assert 0 <= s["x"] <= W and 0 <= s["y"] <= H
        assert not any(a["x1"] <= s["x"] <= a["x2"] and a["y1"] <= s["y"] <= a["y2"]
                       for a in AREAS)
