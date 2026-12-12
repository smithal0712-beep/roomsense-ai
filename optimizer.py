"""NSGA-II sensor placement for RoomSense AI.

Goal: choose which candidate spots get a sensor, so that
  objective 1 = number of sensors  -> as FEW as possible
  objective 2 = floor coverage     -> as HIGH as possible
NSGA-II finds the best trade-offs between the two (the Pareto front).
"""
import numpy as np


# ---------- 1. The floor and the sensors ----------
def make_cells(width, height):
    """Centre point of every 1 m x 1 m cell on the floor."""
    ys, xs = np.mgrid[0:height, 0:width]
    return np.column_stack([xs.ravel(), ys.ravel()]) + 0.5


def make_candidates(width, height, step=2):
    """Spots where a sensor could be installed (every `step` metres)."""
    ys, xs = np.mgrid[1:height:step, 1:width:step]
    return np.column_stack([xs.ravel(), ys.ravel()]).astype(float)


def coverage_matrix(candidates, cells, radius):
    """cover[i, j] is True if a sensor at candidate i can sense cell j."""
    dist = np.linalg.norm(candidates[:, None, :] - cells[None, :, :], axis=2)
    return dist <= radius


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
    dominates = le & lt                      # dominates[i, j]: i beats j
    count = dominates.sum(axis=0)            # how many solutions beat j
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
def nsga2(cover, pop_size=60, generations=80, start_density=0.15, seed=0):
    rng = np.random.default_rng(seed)
    n = cover.shape[0]
    pop = rng.random((pop_size, n)) < start_density   # random starting layouts
    F = evaluate(pop, cover)

    for _ in range(generations):
        # Pick parents with binary tournaments (better rank, then more spread)
        rank, crowd = rank_and_crowd(F)
        a = rng.integers(pop_size, size=pop_size)
        b = rng.integers(pop_size, size=pop_size)
        a_wins = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] > crowd[b]))
        parents = np.where(a_wins, a, b)

        # Uniform crossover + bit-flip mutation
        p1, p2 = pop[parents[0::2]], pop[parents[1::2]]
        mask = rng.random(p1.shape) < 0.5
        children = np.vstack([np.where(mask, p1, p2), np.where(mask, p2, p1)])
        children = children ^ (rng.random(children.shape) < 1.0 / n)

        # Keep the best pop_size from parents + children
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

    # Return the final Pareto front, no duplicates, sorted by sensor count
    best = non_dominated_sort(F)[0]
    layouts, scores = pop[best], F[best]
    _, unique = np.unique(scores, axis=0, return_index=True)
    layouts, scores = layouts[unique], scores[unique]
    order = np.argsort(scores[:, 0])
    return layouts[order], scores[order]


# Quick test: run this file to see the trade-offs
if __name__ == "__main__":
    W, H, RADIUS = 20, 12, 4
    cells = make_cells(W, H)
    candidates = make_candidates(W, H)
    cover = coverage_matrix(candidates, cells, RADIUS)
    print(f"Floor {W} x {H} m, {len(candidates)} possible sensor spots, sensor range {RADIUS} m\n")

    layouts, scores = nsga2(cover)
    for f in scores:
        print(f"{int(f[0]):>2} sensors  ->  {-f[1] * 100:5.1f}% of the floor covered")