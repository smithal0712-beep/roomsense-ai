"""roomsense_core: the research engine of RoomSense AI.

No Streamlit, no AI, no drawing: just the maths of sensor placement, so it can be
tested, reused by any app (Streamlit today, an API later) and described in a paper.

  geometry    floor squares, walls, line of sight
  coverage    which squares each sensor can see (wall cone, ceiling circle)
  candidates  where sensors could go
  nsga2       NSGA-II: fewest sensors, most coverage
  presets     demo office and care-home floor plans
"""
from .geometry import make_cells, make_floor, line_of_sight
from .coverage import coverage_matrix, build_cover
from .candidates import make_candidates, simple_grid, auto_candidates
from .nsga2 import evaluate, non_dominated_sort, crowding_distance, rank_and_crowd, nsga2, optimize
from .presets import FLOOR_PLANS, corridor_rows, make_walls

__all__ = ["make_cells", "make_floor", "line_of_sight", "coverage_matrix", "build_cover",
           "make_candidates", "simple_grid", "auto_candidates", "evaluate",
           "non_dominated_sort", "crowding_distance", "rank_and_crowd", "nsga2", "optimize",
           "FLOOR_PLANS", "corridor_rows", "make_walls"]
