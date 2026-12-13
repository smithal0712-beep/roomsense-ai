"""NSGA-II sensor placement for RoomSense AI.

The code now lives in the roomsense_core package. This file only re-exports it, so
every page, myroom.py and old scripts that do `from optimizer import ...` keep working.
"""
from roomsense_core.geometry import make_cells, _cross, line_of_sight
from roomsense_core.presets import FLOOR_PLANS, _even, corridor_rows, make_walls
from roomsense_core.coverage import coverage_matrix
from roomsense_core.candidates import make_candidates, simple_grid
from roomsense_core.nsga2 import (evaluate, non_dominated_sort, crowding_distance,
                                  rank_and_crowd, nsga2)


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