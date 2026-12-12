"""NSGA-II sensor placement for RoomSense AI.

Goal: choose which candidate spots get a sensor, so that
  objective 1 = number of sensors  -> as FEW as possible
  objective 2 = floor coverage     -> as HIGH as possible
A sensor covers a cell only if the cell is within range AND no wall blocks the view.
"""
import numpy as np

FLOOR_PLANS = ["Open floor", "Office: 4 rooms + corridor", "Care home: 6 rooms + corridor"]


# ---------- 1. The floor, walls and sensors ----------
def make_cells(width, height):
    """Centre point of every 1 m x 1 m cell on the floor."""
    ys, xs = np.mgrid[0:height, 0:width]
    return np.column_stack([xs.ravel(), ys.ravel()]) + 0.5


def make_candidates(width, height, step=2):
    """Spots where a sensor could be installed (every `step` metres)."""
    ys, xs = np.mgrid[1:height:step, 1:width:step]
    return np.column_stack([xs.ravel(), ys.ravel()]).astype(float)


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


def coverage_matrix(points, cells, radius, walls=None):
    """cover[i, j] is True if a sensor at point i can sense cell j."""
    dist = np.linalg.norm(points[:, None, :] - cells[None, :, :], axis=2)
    cover = dist <= radius
    if walls is not None and len(walls):
        cover &= line_of_sight(points, cells, walls)
    return cover


def simple_grid(width, height, radius):
    """The usual rule of thumb: a regular grid of sensors, ignoring walls."""
    spacing = radius * np.sqrt(2)
    nx, ny = int(np.ceil(width / spacing)), int(np.ceil(height / spacing))
    xs = (np.arange(nx) + 0.5) * width / nx
    ys = (np.arange(ny) + 0.5) * height / ny
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack([gx.ravel(), gy.ravel()])


def evaluate(pop, cover):
    """Score each layout. Both objectives are written so that LOWER is better."""
    n_sensors = pop.sum(axis=1)
    covered = (pop.astype(int) @ cover.astype(int)) > 0
    coverage = covered.mean(axis=1)
    return np.column_stack([n_sensors, -coverage])


# ---------- 2. NSGA-II building blocks ----------
def non_dominated_sort(F):
    """Split solutions into fronts: front 0 = nobody beats them."""
    le = np.all(F[:, None, :] <= F[None, :, :], axis=2)
    lt = np.any(F[:, None, :] < F[None, :, :], axis=2)
    dominates = le & lt
    count = dominates.sum(axis=0)
    remaining = np.ones(len(F), dtype=bool)
    fronts = []
    while remaining.any():
        front = np.where(remaining & (count == 0))[0]
        fronts.append(front)
        remaining[front] = False
        count = count - dominates[front].sum(axis=0)
    return fronts


def crowding_distance(F):
    """Bigger = more alone on the front = keeps the results spread out."""
    n = len(F)
    dist = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for m in range(F.shape[1]):
        order = np.argsort(F[:, m])
        fmin, fmax = F[order[0], m], F[order[-1], m]
        dist[order[0]] = dist[order[-1]] = np.inf
        if fmax > fmin:
            dist[order[1:-1]] += (F[order[2:], m] - F[order[:-2], m]) / (fmax - fmin)
    return dist


def rank_and_crowd(F):
    rank = np.zeros(len(F), dtype=int)
    crowd = np.zeros(len(F))
    for r, front in enumerate(non_dominated_sort(F)):
        rank[front] = r
        crowd[front] = crowding_distance(F[front])
    return rank, crowd


# ---------- 3. The NSGA-II loop ----------
def nsga2(cover, pop_size=80, generations=150, start_density=0.15, seed=0):
    rng = np.random.default_rng(seed)
    n = cover.shape[0]
    pop = rng.random((pop_size, n)) < start_density
    F = evaluate(pop, cover)

    for _ in range(generations):
        rank, crowd = rank_and_crowd(F)
        a = rng.integers(pop_size, size=pop_size)
        b = rng.integers(pop_size, size=pop_size)
        a_wins = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] > crowd[b]))
        parents = np.where(a_wins, a, b)

        p1, p2 = pop[parents[0::2]], pop[parents[1::2]]
        mask = rng.random(p1.shape) < 0.5
        children = np.vstack([np.where(mask, p1, p2), np.where(mask, p2, p1)])
        children = children ^ (rng.random(children.shape) < 1.0 / n)

        all_pop = np.vstack([pop, children])
        all_F = np.vstack([F, evaluate(children, cover)])
        chosen = []
        for front in non_dominated_sort(all_F):
            if len(chosen) + len(front) <= pop_size:
                chosen.extend(front)
            else:
                cd = crowding_distance(all_F[front])
                chosen.extend(front[np.argsort(-cd)[: pop_size - len(chosen)]])
                break
        pop, F = all_pop[chosen], all_F[chosen]

    best = non_dominated_sort(F)[0]
    layouts, scores = pop[best], F[best]
    _, unique = np.unique(scores, axis=0, return_index=True)
    layouts, scores = layouts[unique], scores[unique]
    order = np.argsort(scores[:, 0])
    return layouts[order], scores[order]


# Quick test: office floor with walls, NSGA-II vs simple grid
if __name__ == "__main__":
    W, H, RADIUS = 20, 12, 4
    plan = "Office: 4 rooms + corridor"
    walls = make_walls(plan, W, H)
    cells = make_cells(W, H)
    candidates = make_candidates(W, H)
    cover = coverage_matrix(candidates, cells, RADIUS, walls)
    print(f"{plan}: {W} x {H} m, {len(walls)} wall pieces, sensor range {RADIUS} m\n")

    layouts, scores = nsga2(cover)
    for f in scores:
        print(f"NSGA-II: {int(f[0]):>2} sensors  ->  {-f[1] * 100:5.1f}% covered")

    grid = simple_grid(W, H, RADIUS)
    grid_cov = coverage_matrix(grid, cells, RADIUS, walls).any(axis=0).mean() * 100
    print(f"\nSimple grid: {len(grid)} sensors  ->  {grid_cov:5.1f}% covered (walls block it)")