"""Checking and fixing a room plan before it goes to the optimizer.

check_room()  lists problems in the numbers (things outside the room, upside-down boxes...)
scale_room()  makes the plan real: multiply every length by one factor from a tape measurement
"""
import copy
import math

TOL = 0.05   # metres of slack, so 6.051 on a 6.05 m room is not flagged


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def check_room(W, H, areas, walls, tol=TOL):
    """Return a list of plain-English problems (empty list = looks fine)."""
    problems = []
    if not (_num(W) and _num(H)) or W <= 0 or H <= 0:
        return ["The room's width and depth must both be more than 0 m."]

    def outside(xs, ys):
        return (min(xs) < -tol or max(xs) > W + tol or min(ys) < -tol or max(ys) > H + tol)

    furniture_m2 = 0.0
    for a in areas:
        name = a.get("name") or "An area"
        x1, y1, x2, y2 = (_num(a.get(k)) for k in ("x1", "y1", "x2", "y2"))
        if None in (x1, y1, x2, y2):
            problems.append(f"Area '{name}' is missing a number.")
            continue
        if x1 >= x2 or y1 >= y2:
            problems.append(f"Area '{name}': x1 must be smaller than x2, and y1 smaller than y2.")
        if outside([x1, x2], [y1, y2]):
            problems.append(f"Area '{name}' goes outside the room ({W:g} m × {H:g} m).")
        h = _num(a.get("height"))
        if h is not None and h <= 0:
            problems.append(f"Area '{name}' has a height of {h:g} m; it should be more than 0.")
        cx1, cx2 = max(min(x1, x2), 0), min(max(x1, x2), W)
        cy1, cy2 = max(min(y1, y2), 0), min(max(y1, y2), H)
        furniture_m2 += max(cx2 - cx1, 0) * max(cy2 - cy1, 0)

    if furniture_m2 > 0.9 * W * H:
        problems.append("Furniture and closed rooms cover almost the whole floor. "
                        "Check that the areas are right.")

    for w in walls:
        label = w.get("label") or "A wall"
        x1, y1, x2, y2 = (_num(w.get(k)) for k in ("x1", "y1", "x2", "y2"))
        if None in (x1, y1, x2, y2):
            problems.append(f"Wall '{label}' is missing a number.")
            continue
        if math.hypot(x2 - x1, y2 - y1) < tol:
            problems.append(f"Wall '{label}' has almost no length (both ends are the same point).")
        if outside([x1, x2], [y1, y2]):
            problems.append(f"Wall '{label}' goes outside the room ({W:g} m × {H:g} m).")
    return problems


def scale_room(room, factor):
    """Multiply every floor length (x, y, width, depth) by `factor`. Heights stay the same,
    because a floor plan only shows the floor. Returns a new room; the old one is untouched."""
    factor = _num(factor)
    if not factor or factor <= 0:
        raise ValueError("The scale factor must be more than 0.")
    new = copy.deepcopy(room)
    for key in ("width_m", "depth_m"):
        if _num(new.get(key)) is not None:
            new[key] = round(float(new[key]) * factor, 3)
    for key in ("areas", "walls", "doors", "windows"):
        for item in new.get(key, []):
            for c in ("x1", "y1", "x2", "y2"):
                if _num(item.get(c)) is not None:
                    item[c] = round(float(item[c]) * factor, 3)
    for outlet in new.get("outlets", []):
        for c in ("x", "y"):
            if _num(outlet.get(c)) is not None:
                outlet[c] = round(float(outlet[c]) * factor, 3)
    new.setdefault("assumptions", []).append(
        f"All floor lengths were scaled by {factor:.3f} to match a real tape measurement.")
    new["warnings"] = [w for w in new.get("warnings", []) if "placeholder" not in w]
    return new
