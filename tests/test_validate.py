"""Phase 2a/2b: no silent guesses, sensible numbers, and the scale check."""
import pytest

from blueprint_agent import _clean_room
from roomsense_core.validate import check_room, scale_room
from tests.test_core import W, H, AREAS, WALLS


def test_my_room_has_no_problems():
    assert check_room(W, H, AREAS, WALLS) == []


def test_finds_upside_down_and_outside_things():
    areas = [{"name": "Bed", "x1": 3, "y1": 1, "x2": 2, "y2": 2, "height": 0.5}]       # x1 > x2
    walls = [{"label": "Ghost", "x1": 1, "y1": 1, "x2": 9, "y2": 1},                    # leaves room
             {"label": "Dot", "x1": 2, "y1": 2, "x2": 2, "y2": 2}]                      # no length
    problems = " ".join(check_room(6, 4, areas, walls))
    assert "Bed" in problems and "smaller" in problems
    assert "Ghost" in problems and "outside" in problems
    assert "Dot" in problems and "no length" in problems


def test_missing_size_is_flagged_not_hidden():
    room = _clean_room({"areas": [], "walls": []})
    assert room["width_m"] == 5 and room["depth_m"] == 4           # page still works...
    assert len(room["warnings"]) == 2                              # ...but the user is told
    assert all("placeholder" in w for w in room["warnings"])


def test_real_size_gives_no_warning():
    room = _clean_room({"width_m": 6.05, "depth_m": 3.59})
    assert room["warnings"] == []


def test_scale_room_multiplies_lengths_not_heights():
    room = {"width_m": 3.0, "depth_m": 2.0,
            "areas": [{"name": "Bed", "x1": 1, "y1": 0, "x2": 2, "y2": 1, "height": 0.5}],
            "walls": [{"label": "W", "x1": 0, "y1": 1, "x2": 1.5, "y2": 1}],
            "outlets": [{"x": 1, "y": 2}], "assumptions": [],
            "warnings": ["The AI couldn't read the room's width. 5 m is only a placeholder: ..."]}
    new = scale_room(room, 2.0)
    assert (new["width_m"], new["depth_m"]) == (6.0, 4.0)
    assert new["areas"][0]["x2"] == 4.0 and new["areas"][0]["height"] == 0.5
    assert new["walls"][0]["x2"] == 3.0
    assert new["outlets"][0] == {"x": 2.0, "y": 4.0}
    assert new["warnings"] == []                                   # the size is now measured
    assert room["width_m"] == 3.0                                  # original untouched


def test_scale_room_refuses_bad_factor():
    with pytest.raises(ValueError):
        scale_room({"width_m": 3}, 0)
