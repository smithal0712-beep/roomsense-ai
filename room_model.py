"""RoomSense AI: the room engine.

Turns a room description (size, furniture, walls, possible radar spots) into
  1. which floor squares each radar can see   -> build_cover()
  2. the best radar layouts with NSGA-II      -> optimize()
  3. a 2D map and a 3D "sun rays" view        -> plot_2d(), plot_3d()
"""
import numpy as np
import plotly.graph_objects as go
from optimizer import line_of_sight, nsga2

RAY_COLORS = ["gold", "orange", "tomato", "hotpink", "violet", "deepskyblue"]


# ---------- 1. Floor squares ----------
def make_floor(W, H, areas, cell=0.5):
    """Centre of every floor square that is NOT under furniture or a closed room."""
    xs = np.arange(cell / 2, W, cell)
    ys = np.arange(cell / 2, H, cell)
    gx, gy = np.meshgrid(xs, ys)
    cells = np.column_stack([gx.ravel(), gy.ravel()])
    keep = [not any(a["x1"] <= x <= a["x2"] and a["y1"] <= y <= a["y2"] for a in areas)
            for x, y in cells]
    return cells[np.array(keep, dtype=bool)]


# ---------- 2. What can each radar see? ----------
def build_cover(floor, walls, spots, sensor_range=4.0, half_angle=60,
                ceiling=2.4, person_height=1.0):
    """cover[i, j] = True if sensor spot i can see floor square j.

    Wall sensors look sideways in a cone (fx, fy = direction).
    Ceiling sensors (kind = "ceiling") look straight down and see a circle on the floor.
    """
    points = np.array([[s["x"], s["y"]] for s in spots], dtype=float)
    vec = floor[None, :, :] - points[:, None, :]
    dist = np.linalg.norm(vec, axis=2)
    cover = np.zeros((len(spots), len(floor)), dtype=bool)
    for i, s in enumerate(spots):
        if s.get("kind") == "ceiling":
            drop = max(ceiling - person_height, 0.1)          # ceiling down to a person's chest
            radius = min(drop * np.tan(np.radians(half_angle)),
                         np.sqrt(max(sensor_range ** 2 - drop ** 2, 0)))
            cover[i] = dist[i] <= radius
        else:
            f = np.array([s["fx"], s["fy"]], dtype=float)
            f = f / max(np.linalg.norm(f), 1e-9)
            cos_angle = (vec[i] @ f) / np.maximum(dist[i], 1e-9)
            cover[i] = (dist[i] <= sensor_range) & (cos_angle >= np.cos(np.radians(half_angle)))
    wall_array = np.array([[w["x1"], w["y1"], w["x2"], w["y2"]] for w in walls], dtype=float)
    if len(wall_array):
        cover &= line_of_sight(points, floor, wall_array)      # walls go up to the ceiling
    return cover


# ---------- 3. NSGA-II ----------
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


# ---------- 4. 2D map ----------
def plot_2d(W, H, areas, walls, spots, floor, cover, chosen):
    seen = cover[chosen].any(axis=0) if len(chosen) else np.zeros(len(floor), dtype=bool)
    fig = go.Figure()
    fig.add_shape(type="rect", x0=0, y0=0, x1=W, y1=H, line=dict(color="black", width=4))
    for a in areas:
        fig.add_shape(type="rect", x0=a["x1"], y0=a["y1"], x1=a["x2"], y1=a["y2"],
                      fillcolor="lightgray", line=dict(color="gray"))
        fig.add_annotation(x=(a["x1"] + a["x2"]) / 2, y=(a["y1"] + a["y2"]) / 2,
                           text=a["name"], showarrow=False)
    for w in walls:
        fig.add_shape(type="line", x0=w["x1"], y0=w["y1"], x1=w["x2"], y1=w["y2"],
                      line=dict(color="red", width=3))
    fig.add_trace(go.Scatter(x=floor[seen, 0], y=floor[seen, 1], mode="markers",
                             marker=dict(size=9, color="green"), name="Seen"))
    fig.add_trace(go.Scatter(x=floor[~seen, 0], y=floor[~seen, 1], mode="markers",
                             marker=dict(size=9, color="red", symbol="x"), name="Blind spot"))
    for i, s in enumerate(spots):
        picked = i in chosen
        on_ceiling = s.get("kind") == "ceiling"
        fig.add_trace(go.Scatter(x=[s["x"]], y=[s["y"]], mode="markers+text",
                                 text=[s["name"] if picked or len(spots) <= 12 else ""],
                                 textposition="top center", showlegend=False,
                                 marker=dict(size=18 if picked else 9,
                                             symbol="circle-dot" if on_ceiling else "star",
                                             color=("teal" if on_ceiling else "purple") if picked
                                             else "lightgray")))
    fig.update_layout(height=520, legend=dict(orientation="h"),
                      xaxis=dict(title="metres", range=[-0.2, W + 0.2]),
                      yaxis=dict(title="metres", range=[H + 0.2, -0.2], scaleanchor="x"))
    return fig


# ---------- 5. 3D "sun rays" ----------
def _cast_ray(sx, sy, sz, dx, dy, dz, all_walls, sensor_range, ceiling):
    t = sensor_range
    if dz < 0:
        t = min(t, sz / -dz)
    if dz > 0:
        t = min(t, (ceiling - sz) / dz)
    for (x1, y1, x2, y2) in all_walls:
        ex, ey = x2 - x1, y2 - y1
        den = dx * ey - dy * ex
        if abs(den) < 1e-12:
            continue
        tw = ((x1 - sx) * ey - (y1 - sy) * ex) / den
        u = ((x1 - sx) * dy - (y1 - sy) * dx) / den
        if tw > 1e-6 and 0 <= u <= 1:
            t = min(t, tw)
    return sx + t * dx, sy + t * dy, sz + t * dz


def _box(x1, y1, x2, y2, z1, z2, color, opacity):
    return go.Mesh3d(x=[x1, x1, x2, x2, x1, x1, x2, x2], y=[y1, y2, y2, y1, y1, y2, y2, y1],
                     z=[z1, z1, z1, z1, z2, z2, z2, z2],
                     i=[7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2], j=[3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3],
                     k=[0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6],
                     color=color, opacity=opacity, hoverinfo="skip", showlegend=False)


def _wall_box(x1, y1, x2, y2, height, color, opacity):
    t = 0.03
    if abs(x1 - x2) < 1e-9:
        return _box(x1 - t, min(y1, y2), x1 + t, max(y1, y2), 0, height, color, opacity)
    return _box(min(x1, x2), y1 - t, max(x1, x2), y1 + t, 0, height, color, opacity)


def plot_3d(W, H, areas, walls, spots, chosen, sensor_range=4.0, half_angle=60,
            ceiling=2.4, sensor_z=1.2):
    fig = go.Figure()
    for seg in [(0, 0, W, 0), (0, H, W, H), (0, 0, 0, H), (W, 0, W, H)]:
        fig.add_trace(_wall_box(*seg, ceiling, "gray", 0.1))
    for w in walls:
        fig.add_trace(_wall_box(w["x1"], w["y1"], w["x2"], w["y2"], ceiling, "red", 0.3))
    for a in areas:
        fig.add_trace(_box(a["x1"], a["y1"], a["x2"], a["y2"], 0, a.get("height", 2.0),
                           "lightblue", 0.4))

    all_walls = [(w["x1"], w["y1"], w["x2"], w["y2"]) for w in walls]
    all_walls += [(0, 0, W, 0), (W, 0, W, H), (0, H, W, H), (0, 0, 0, H)]
    for n, i in enumerate(chosen):
        s = spots[i]
        color = RAY_COLORS[n % len(RAY_COLORS)]
        on_ceiling = s.get("kind") == "ceiling"
        sz = ceiling - 0.02 if on_ceiling else sensor_z
        if on_ceiling:      # look down: every direction around, tilted down
            dirs = [(np.cos(t) * np.cos(a), np.cos(t) * np.sin(a), np.sin(t))
                    for a in np.radians(np.arange(0, 360, 20))
                    for t in np.radians(np.linspace(-90, -90 + half_angle, 5))]
        else:               # look sideways in a cone
            aim = np.arctan2(s["fy"], s["fx"])
            dirs = [(np.cos(t) * np.cos(aim + a), np.cos(t) * np.sin(aim + a), np.sin(t))
                    for a in np.radians(np.arange(-half_angle, half_angle + 1, 7.5))
                    for t in np.radians([-50, -35, -20, -8, 5, 15])]
        rx, ry, rz = [], [], []
        for dx, dy, dz in dirs:
            ex, ey, ez = _cast_ray(s["x"], s["y"], sz, dx, dy, dz,
                                   all_walls, sensor_range, ceiling)
            rx += [s["x"], ex, None]
            ry += [s["y"], ey, None]
            rz += [sz, ez, None]
        fig.add_trace(go.Scatter3d(x=rx, y=ry, z=rz, mode="lines", opacity=0.45,
                                   line=dict(color=color, width=2), name=f"Rays {s['name']}"))
        fig.add_trace(go.Scatter3d(x=[s["x"]], y=[s["y"]], z=[sz], mode="markers+text",
                                   text=[f"{'Ceiling' if on_ceiling else 'Wall'} {s['name']}"],
                                   textposition="top center",
                                   marker=dict(size=9, color=color, line=dict(color="black", width=1)),
                                   name=f"Radar {s['name']}"))
    fig.update_layout(height=620, margin=dict(l=0, r=0, t=30, b=0),
                      scene=dict(aspectmode="data", xaxis_title="x (m)", yaxis_title="y (m)",
                                 zaxis_title="height (m)", yaxis=dict(autorange="reversed"),
                                 zaxis=dict(range=[0, ceiling + 0.2])))
    return fig
