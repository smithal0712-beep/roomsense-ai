"""Floor squares, walls and line of sight (2D, top view, metres)."""
import numpy as np


def make_cells(width, height):
    """Centre point of every 1 m x 1 m cell on the floor."""
    ys, xs = np.mgrid[0:height, 0:width]
    return np.column_stack([xs.ravel(), ys.ravel()]) + 0.5


def make_floor(W, H, areas, cell=0.5):
    """Centre of every floor square that is NOT under furniture or a closed room."""
    xs = np.arange(cell / 2, W, cell)
    ys = np.arange(cell / 2, H, cell)
    gx, gy = np.meshgrid(xs, ys)
    cells = np.column_stack([gx.ravel(), gy.ravel()])
    keep = [not any(a["x1"] <= x <= a["x2"] and a["y1"] <= y <= a["y2"] for a in areas)
            for x, y in cells]
    return cells[np.array(keep, dtype=bool)]


def _cross(o, p, q):
    """2D cross product of (p - o) and (q - o); works on whole arrays at once."""
    return (p[..., 0] - o[..., 0]) * (q[..., 1] - o[..., 1]) - (p[..., 1] - o[..., 1]) * (q[..., 0] - o[..., 0])


def line_of_sight(points, cells, walls):
    """visible[i, j] is True if no wall crosses the straight line from point i to cell j."""
    visible = np.ones((len(points), len(cells)), dtype=bool)
    A = points[:, None, :]
    B = cells[None, :, :]
    for x1, y1, x2, y2 in walls:
        P = np.array([x1, y1])
        Q = np.array([x2, y2])
        d1, d2 = _cross(P, Q, A), _cross(P, Q, B)
        d3, d4 = _cross(A, B, P), _cross(A, B, Q)
        visible &= ~((d1 * d2 < 0) & (d3 * d4 < 0))
    return visible


def furniture_blocks(sensors_xyz, cells_xy, target_z, areas, ceiling=2.4):
    """blocked[i, j] is True if furniture hides square j from sensor i.

    Each area is a box from the floor up to its height. The view is a straight line from the
    sensor (x, y, z) to a person standing on square j, looked at `target_z` metres up.
    Along a straight line the height changes evenly, so the line is lowest where it enters or
    leaves the box: if it is below the box's height there, the box is in the way.
    An area with no height is treated as full height (floor to ceiling), the safe choice.
    """
    S = np.asarray(sensors_xyz, dtype=float)[:, None, :]          # (sensors, 1, 3)
    T = np.asarray(cells_xy, dtype=float)[None, :, :]             # (1, cells, 2)
    d = T - S[..., :2]                                            # xy direction
    blocked = np.zeros((S.shape[0], T.shape[1]), dtype=bool)
    for a in areas:
        h = a.get("height")
        try:
            h = float(h)
        except (TypeError, ValueError):
            h = ceiling
        if not h > 0:
            continue
        t0 = np.zeros(blocked.shape)
        t1 = np.ones(blocked.shape)
        for axis, lo, hi in ((0, min(a["x1"], a["x2"]), max(a["x1"], a["x2"])),
                             (1, min(a["y1"], a["y2"]), max(a["y1"], a["y2"]))):
            s = np.broadcast_to(S[..., axis], blocked.shape)
            v = np.broadcast_to(d[..., axis], blocked.shape)
            with np.errstate(divide="ignore", invalid="ignore"):
                ta = (lo - s) / v
                tb = (hi - s) / v
            flat = np.abs(v) < 1e-12                               # line parallel to this side
            enter = np.where(flat, np.where((s > lo) & (s < hi), -np.inf, np.inf),
                             np.minimum(ta, tb))
            leave = np.where(flat, np.where((s > lo) & (s < hi), np.inf, -np.inf),
                             np.maximum(ta, tb))
            t0 = np.maximum(t0, enter)
            t1 = np.minimum(t1, leave)
        crosses = t1 - t0 > 1e-9                                   # really goes through the box
        z_s = np.broadcast_to(S[..., 2], blocked.shape)
        z_at = lambda t: z_s + t * (target_z - z_s)
        lowest = np.minimum(z_at(np.clip(t0, 0, 1)), z_at(np.clip(t1, 0, 1)))
        blocked |= crosses & (lowest < h)
    return blocked
