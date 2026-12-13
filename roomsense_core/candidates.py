"""Where sensors could go: automatic spots on walls and ceiling, a grid, and the simple-grid baseline."""
import numpy as np


def make_candidates(width, height, step=2):
    """Spots where a sensor could be installed (every `step` metres)."""
    ys, xs = np.mgrid[1:height:step, 1:width:step]
    return np.column_stack([xs.ravel(), ys.ravel()]).astype(float)


def simple_grid(width, height, radius):
    """The usual rule of thumb: a regular grid of sensors, ignoring walls."""
    spacing = radius * np.sqrt(2)
    nx, ny = int(np.ceil(width / spacing)), int(np.ceil(height / spacing))
    xs = (np.arange(nx) + 0.5) * width / nx
    ys = (np.arange(ny) + 0.5) * height / ny
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack([gx.ravel(), gy.ravel()])


def auto_candidates(W, H, areas, walls, step=0.5, inset=0.1,
                    sides=("top", "bottom", "left", "right"), inner_walls=None,
                    use_ceiling=False, ceiling_step=1.0):
    """Possible sensor spots.

    Wall spots: every `step` m along the allowed outer walls (sides) and inner walls,
    facing into the room. Ceiling spots: a grid every `ceiling_step` m, looking down.
    inner_walls = list of wall labels that may hold a sensor (None = all).
    """
    raw = []
    for x in np.arange(step / 2, W, step):
        if "top" in sides:
            raw.append((x, inset, 0, 1, "wall"))
        if "bottom" in sides:
            raw.append((x, H - inset, 0, -1, "wall"))
    for y in np.arange(step / 2, H, step):
        if "left" in sides:
            raw.append((inset, y, 1, 0, "wall"))
        if "right" in sides:
            raw.append((W - inset, y, -1, 0, "wall"))
    for w in walls:
        if inner_walls is not None and w.get("label") not in inner_walls:
            continue
        dx, dy = w["x2"] - w["x1"], w["y2"] - w["y1"]
        length = float(np.hypot(dx, dy))
        if length < 1e-6:
            continue
        nx, ny = -dy / length, dx / length          # the wall's two sides
        for t in np.arange(step / 2, length, step):
            px, py = w["x1"] + dx * t / length, w["y1"] + dy * t / length
            raw += [(px + nx * inset, py + ny * inset, nx, ny, "wall"),
                    (px - nx * inset, py - ny * inset, -nx, -ny, "wall")]
    if use_ceiling:
        for x in np.arange(ceiling_step / 2, W, ceiling_step):
            for y in np.arange(ceiling_step / 2, H, ceiling_step):
                raw.append((x, y, 0, 0, "ceiling"))

    spots = []
    for (x, y, fx, fy, kind) in raw:
        inside_room = 0 <= x <= W and 0 <= y <= H
        inside_area = any(a["x1"] <= x <= a["x2"] and a["y1"] <= y <= a["y2"] for a in areas)
        if inside_room and not inside_area:
            prefix = "C" if kind == "ceiling" else "S"
            count = sum(1 for s in spots if s["kind"] == kind) + 1
            spots.append({"name": f"{prefix}{count}", "x": round(float(x), 2),
                          "y": round(float(y), 2), "fx": float(fx), "fy": float(fy),
                          "kind": kind})
    return spots
