"""NSGA-II for sensor placement: fewest sensors, most floor covered."""
import numpy as np


def evaluate(pop, cover):
    """Score each layout. Both objectives are written so that LOWER is better."""
    n_sensors = pop.sum(axis=1)
    covered = (pop.astype(int) @ cover.astype(int)) > 0
    coverage = covered.mean(axis=1)
    return np.column_stack([n_sensors, -coverage])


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


def optimize(cover, generations=100, pop_size=40):
    """Returns the Pareto front: one row per layout, sorted by number of radars."""
    layouts, scores = nsga2(cover, pop_size=pop_size, generations=generations)
    results = []
    for layout, f in zip(layouts, scores):
        if f[0] == 0:
            continue
        results.append({"radars": int(f[0]), "coverage": float(-f[1] * 100),
                        "chosen": np.where(layout)[0].tolist()})
    return results
