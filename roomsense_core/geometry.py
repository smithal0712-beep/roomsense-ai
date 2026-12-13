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
