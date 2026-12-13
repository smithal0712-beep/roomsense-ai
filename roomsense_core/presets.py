"""Demo floor plans used by the Sensor Placement page (office and care-home layouts)."""
import numpy as np

FLOOR_PLANS = ["Open floor", "Office: 4 rooms + corridor", "Care home: 6 rooms + corridor"]


def _even(v):
    return int(2 * round(v / 2))


def corridor_rows(plan, height):
    """The corridor runs between these two y values (None for an open floor)."""
    if plan == "Open floor":
        return None
    c1 = _even(height * 0.45)
    return c1, c1 + 2


def make_walls(plan, width, height):
    """Walls as line segments (x1, y1, x2, y2). Each room gets a 2 m door to the corridor."""
    if plan == "Open floor":
        return np.zeros((0, 4))
    per_side = 2 if plan.startswith("Office") else 3
    c1, c2 = corridor_rows(plan, height)
    xs = [0] + [_even(width * i / per_side) for i in range(1, per_side)] + [width]
    doors = [(_even((xs[i] + xs[i + 1]) / 2) - 1, _even((xs[i] + xs[i + 1]) / 2) + 1)
             for i in range(per_side)]

    walls = []
    for y in (c1, c2):                      # the two corridor walls, with door gaps
        x = 0
        for g0, g1 in doors:
            walls.append((x, y, g0, y))
            x = g1
        walls.append((x, y, width, y))
    for x in xs[1:-1]:                      # walls between rooms
        walls.append((x, 0, x, c1))
        walls.append((x, c2, x, height))
    return np.array(walls, dtype=float)
