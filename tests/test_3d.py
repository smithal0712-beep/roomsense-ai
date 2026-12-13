"""Phase 2c/2d: mounting height, person height and furniture heights in the coverage model."""
import numpy as np

from roomsense_core.geometry import make_floor, furniture_blocks
from roomsense_core.coverage import build_cover, build_cover_3d
from roomsense_core.nsga2 import optimize
from tests.test_core import W, H, AREAS, WALLS, SPOTS

COUNTER = [{"name": "Counter", "x1": 1.0, "y1": -1.0, "x2": 1.5, "y2": 1.0, "height": 0.85}]
SHELF = [{"name": "Shelf", "x1": 1.0, "y1": -1.0, "x2": 1.5, "y2": 1.0, "height": 1.8}]
SQUARE = np.array([[3.0, 0.0]])          # a person 3 m in front of the sensor, behind the box


def test_line_passes_over_low_counter():
    """Sensor at 1.2 m, person's chest at 1.0 m: the line stays above a 0.85 m counter."""
    assert not furniture_blocks([[0.0, 0.0, 1.2]], SQUARE, 1.0, COUNTER)[0, 0]


def test_low_sensor_is_blocked_by_counter():
    """Sensor at 0.5 m: the line starts below the counter's top, so the counter hides the person."""
    assert furniture_blocks([[0.0, 0.0, 0.5]], SQUARE, 1.0, COUNTER)[0, 0]


def test_tall_shelf_blocks():
    assert furniture_blocks([[0.0, 0.0, 1.2]], SQUARE, 1.0, SHELF)[0, 0]


def test_furniture_beside_the_line_does_not_block():
    beside = [{"name": "Side", "x1": 1.0, "y1": 2.0, "x2": 1.5, "y2": 3.0, "height": 2.0}]
    assert not furniture_blocks([[0.0, 0.0, 1.2]], SQUARE, 1.0, beside)[0, 0]


def test_area_without_height_is_treated_as_full_height():
    no_height = [{"name": "?", "x1": 1.0, "y1": -1.0, "x2": 1.5, "y2": 1.0, "height": None}]
    assert furniture_blocks([[0.0, 0.0, 2.3]], SQUARE, 1.0, no_height, ceiling=2.4)[0, 0]


def test_3d_and_2d_agree_on_my_room():
    """In my room all tall furniture already has walls drawn in front of it and the counter is
    low, so the new model gives the same answer: 4 sensors = 98.4%."""
    floor = make_floor(W, H, AREAS, cell=0.5)
    cover = build_cover_3d(floor, WALLS, SPOTS, 4.0, 60, 2.4, 1.0, 1.2, AREAS)
    four = next(r for r in optimize(cover, generations=100) if r["radars"] == 4)
    assert round(four["coverage"], 1) == 98.4


def test_free_standing_shelf_only_matters_in_3d():
    """A 1.8 m shelf in the middle of the bedroom, not drawn as a wall: 2D ignores it, 3D doesn't."""
    shelf = [{"name": "Shelf", "x1": 3.8, "y1": 1.6, "x2": 4.2, "y2": 2.8, "height": 1.8}]
    areas = AREAS + shelf
    floor = make_floor(W, H, areas, cell=0.5)
    old = build_cover(floor, WALLS, SPOTS, 4.0, 60)
    new = build_cover_3d(floor, WALLS, SPOTS, 4.0, 60, 2.4, 1.0, 1.2, areas)
    assert new.sum() < old.sum()                     # the shelf hides some squares
    assert not (new & ~old).any()                    # and never adds any


def test_ceiling_sensor_matches_old_circle():
    """Without furniture, a ceiling sensor sees the same circle as the old model."""
    floor = make_floor(W, H, [], cell=0.5)
    spot = [{"name": "C1", "x": 3.0, "y": 1.75, "fx": 0, "fy": 0, "kind": "ceiling"}]
    old = build_cover(floor, [], spot, 4.0, 60, ceiling=2.4, person_height=1.0)
    new = build_cover_3d(floor, [], spot, 4.0, 60, ceiling=2.4, person_height=1.0)
    assert (old == new).all()
