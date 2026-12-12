import numpy as np
import plotly.graph_objects as go
from itertools import combinations
from optimizer import line_of_sight, nsga2

# ---------- 1. Room size in metres (from my drawing) ----------
W = 2.68 + 3.37     # total width: left part + right part
H = 3.59            # total depth: top to bottom
CELL = 0.5          # each floor square is 0.5 m x 0.5 m
BATH_DEPTH = 1.2    # depth of bath + toilet block (guess, measure later)
WALL_H = 2.4        # ceiling height (metres)
SENSOR_Z = 1.2      # radar mounted at 1.2 m height

# ---------- 2. Things in the room: (x_left, y_top, x_right, y_bottom) ----------
areas = {
    "Bath + toilet":   (0.00, 0.00, 2.68, BATH_DEPTH),
    "Wardrobe":        (2.68, 0.00, 2.68 + 2.44, 0.83),
    "Kitchen counter": (0.00, H - 0.38, 1.66, H),
}

# ---------- 3. Floor squares ----------
xs = np.arange(CELL / 2, W, CELL)
ys = np.arange(CELL / 2, H, CELL)
gx, gy = np.meshgrid(xs, ys)
cells = np.column_stack([gx.ravel(), gy.ravel()])


def is_blocked(x, y):
    for (x1, y1, x2, y2) in areas.values():
        if x1 <= x <= x2 and y1 <= y <= y2:
            return True
    return False


floor = np.array([c for c in cells if not is_blocked(c[0], c[1])])
print(f"Room: {W:.2f} m x {H:.2f} m")
print(f"{len(floor)} squares of real floor")

# ---------- 3b. Walls that block the radar: (x_start, y_start, x_end, y_end) ----------
walls = np.array([
    (0.00, BATH_DEPTH, 2.68, BATH_DEPTH),   # bath + toilet front wall
    (2.68, 0.00, 2.68, BATH_DEPTH),         # wall between bath and wardrobe
    (2.68, 0.83, 5.12, 0.83),               # wardrobe front
    (5.12, 0.00, 5.12, 0.83),               # wardrobe side
    (2.68, BATH_DEPTH, 2.68, H),            # sliding door (closed)
])

# ---------- 3c. Possible radar spots: (x, y, facing_x, facing_y, name) ----------
spots = [
    (2.78, 2.00,  1,  0, "A: under inside window"),
    (2.78, 3.45,  1, -1, "B: bedroom corner by door"),
    (4.20, 3.49,  0, -1, "C: bedroom bottom wall"),
    (5.60, 0.10,  0,  1, "D: corner next to wardrobe"),
    (0.10, 2.40,  1,  0, "K1: kitchen left wall"),
    (2.58, 2.00, -1,  0, "K2: kitchen side of door"),
    (1.90, 3.10,  0, -1, "K3: kitchen by counter"),
]

# ---------- 4. Which floor squares can each radar see? ----------
RANGE = 4.0        # metres the radar can see (check the LD2410C datasheet)
HALF_ANGLE = 60    # degrees to each side of where it points

points = np.array([[s[0], s[1]] for s in spots])
facing = np.array([[s[2], s[3]] for s in spots], dtype=float)
facing = facing / np.linalg.norm(facing, axis=1, keepdims=True)

vec = floor[None, :, :] - points[:, None, :]
dist = np.linalg.norm(vec, axis=2)
cos_angle = (vec * facing[:, None, :]).sum(axis=2) / np.maximum(dist, 1e-9)
in_cone = (dist <= RANGE) & (cos_angle >= np.cos(np.radians(HALF_ANGLE)))
cover = in_cone & line_of_sight(points, floor, walls)

print("\nEach spot on its own:")
for i, s in enumerate(spots):
    print(f"  {s[4]:<28} sees {cover[i].sum():>2} of {len(floor)} squares")

# ---------- 5. NSGA-II picks the best combinations ----------
layouts, scores = nsga2(cover, pop_size=40, generations=100)
print("\nNSGA-II best trade-offs:")
for layout, f in zip(layouts, scores):
    names = [spots[i][4].split(":")[0] for i in np.where(layout)[0]]
    print(f"  {int(f[0])} radar(s) {names} -> {-f[1] * 100:.1f}% covered")

# ---------- 6. Check: try EVERY combination (possible here, only 7 spots) ----------
print("\nBrute-force check:")
for k in range(1, len(spots) + 1):
    best = max(combinations(range(len(spots)), k),
               key=lambda c: cover[list(c)].any(axis=0).sum())
    cov = cover[list(best)].any(axis=0).mean() * 100
    print(f"  {k} radar(s) {[spots[i][4].split(':')[0] for i in best]} -> {cov:.1f}%")

# ---------- 7. The chosen layout: fewest radars with the most coverage ----------
max_cov = (-scores[:, 1]).max()
chosen_layout = layouts[np.argmax(-scores[:, 1] >= max_cov - 1e-9)]
chosen = np.where(chosen_layout)[0]
seen = cover[chosen].any(axis=0)
print(f"\nChosen: {[spots[i][4] for i in chosen]}")
print(f"Covers {seen.sum()} of {len(floor)} squares ({seen.mean() * 100:.1f}%)")

# ---------- 8. 2D map with the result ----------
fig = go.Figure()
fig.add_shape(type="rect", x0=0, y0=0, x1=W, y1=H, line=dict(color="black", width=4))

colors = {"Bath + toilet": "lightblue", "Wardrobe": "lightgray", "Kitchen counter": "wheat"}
for name, (x1, y1, x2, y2) in areas.items():
    fig.add_shape(type="rect", x0=x1, y0=y1, x1=x2, y1=y2,
                  fillcolor=colors[name], line=dict(color="gray"))
    fig.add_annotation(x=(x1 + x2) / 2, y=(y1 + y2) / 2, text=name, showarrow=False)

fig.add_shape(type="line", x0=W, y0=0, x1=W, y1=H, line=dict(color="deepskyblue", width=8))
fig.add_shape(type="line", x0=0, y0=BATH_DEPTH, x1=0, y1=BATH_DEPTH + 0.8,
              line=dict(color="orange", width=8))
fig.add_annotation(x=0, y=BATH_DEPTH + 0.4, text="Entrance", showarrow=False, xshift=35)

for (x1, y1, x2, y2) in walls:
    fig.add_shape(type="line", x0=x1, y0=y1, x1=x2, y1=y2, line=dict(color="red", width=3))

fig.add_trace(go.Scatter(x=floor[seen, 0], y=floor[seen, 1], mode="markers",
                         marker=dict(size=9, color="green"), name="Seen by a radar"))
fig.add_trace(go.Scatter(x=floor[~seen, 0], y=floor[~seen, 1], mode="markers",
                         marker=dict(size=9, color="red", symbol="x"), name="Blind spot"))

for i, (x, y, dx, dy, name) in enumerate(spots):
    picked = i in chosen
    fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers+text", text=[name.split(":")[0]],
                             textposition="top center", showlegend=False,
                             marker=dict(size=18 if picked else 11, symbol="star",
                                         color="purple" if picked else "lightgray")))
    fig.add_shape(type="line", x0=x, y0=y, x1=x + 0.4 * dx, y1=y + 0.4 * dy,
                  line=dict(color="purple" if picked else "lightgray", width=3))

fig.update_layout(title="My room: where NSGA-II puts the radars", width=900, height=600,
                  xaxis=dict(title="metres", range=[-0.2, W + 0.2]),
                  yaxis=dict(title="metres", range=[H + 0.2, -0.2], scaleanchor="x"))
fig.show()

# ---------- 9. 3D "sun rays" view ----------
RAY_COLORS = ["gold", "orange", "tomato", "hotpink"]

# Every wall that can stop a ray: inner walls + the 4 outer walls
all_walls = [tuple(w) for w in walls] + [(0, 0, W, 0), (W, 0, W, H), (0, H, W, H), (0, 0, 0, H)]


def cast_ray(sx, sy, sz, dx, dy, dz):
    """Follow a ray until it hits the floor, ceiling, a wall, or max range."""
    t = RANGE
    if dz < 0:
        t = min(t, sz / -dz)                 # hits the floor
    if dz > 0:
        t = min(t, (WALL_H - sz) / dz)       # hits the ceiling
    for (x1, y1, x2, y2) in all_walls:       # hits a wall?
        ex, ey = x2 - x1, y2 - y1
        den = dx * ey - dy * ex
        if abs(den) < 1e-12:
            continue                         # ray is parallel to this wall
        tw = ((x1 - sx) * ey - (y1 - sy) * ex) / den
        u = ((x1 - sx) * dy - (y1 - sy) * dx) / den
        if tw > 1e-6 and 0 <= u <= 1:
            t = min(t, tw)
    return sx + t * dx, sy + t * dy, sz + t * dz


def box(x1, y1, x2, y2, z1, z2, color, opacity=0.4):
    return go.Mesh3d(
        x=[x1, x1, x2, x2, x1, x1, x2, x2], y=[y1, y2, y2, y1, y1, y2, y2, y1],
        z=[z1, z1, z1, z1, z2, z2, z2, z2],
        i=[7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2], j=[3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3],
        k=[0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6],
        color=color, opacity=opacity, hoverinfo="skip", showlegend=False)


def wall_box(x1, y1, x2, y2, color, opacity):
    t = 0.03
    if x1 == x2:
        return box(x1 - t, min(y1, y2), x1 + t, max(y1, y2), 0, WALL_H, color, opacity)
    return box(min(x1, x2), y1 - t, max(x1, x2), y1 + t, 0, WALL_H, color, opacity)


fig3 = go.Figure()

# Room: see-through outer walls, blue balcony slider, red inner walls, furniture
for seg in [(0, 0, W, 0), (0, H, W, H), (0, 0, 0, H)]:
    fig3.add_trace(wall_box(*seg, "gray", 0.1))
fig3.add_trace(wall_box(W, 0, W, H, "deepskyblue", 0.2))
for seg in walls:
    fig3.add_trace(wall_box(*seg, "red", 0.3))
fig3.add_trace(box(*areas["Bath + toilet"], 0, WALL_H, "lightblue", 0.4))
fig3.add_trace(box(*areas["Wardrobe"], 0, 2.0, "lightgray", 0.6))
fig3.add_trace(box(*areas["Kitchen counter"], 0, 0.85, "wheat", 0.8))

# Each chosen radar = a "sun" shooting rays
for n, i in enumerate(chosen):
    sx, sy, fx, fy, name = spots[i]
    color = RAY_COLORS[n % len(RAY_COLORS)]
    aim = np.arctan2(fy, fx)                                  # direction the radar faces
    rx, ry, rz, hx, hy, hz = [], [], [], [], [], []
    for side in np.radians(np.arange(-60, 61, 7.5)):          # left <-> right
        for tilt in np.radians([-50, -35, -20, -8, 5, 15]):   # down <-> up
            dx = np.cos(tilt) * np.cos(aim + side)
            dy = np.cos(tilt) * np.sin(aim + side)
            dz = np.sin(tilt)
            ex, ey, ez = cast_ray(sx, sy, SENSOR_Z, dx, dy, dz)
            rx += [sx, ex, None]
            ry += [sy, ey, None]
            rz += [SENSOR_Z, ez, None]
            hx.append(ex)
            hy.append(ey)
            hz.append(ez)
    label = name.split(":")[0]
    fig3.add_trace(go.Scatter3d(x=rx, y=ry, z=rz, mode="lines", opacity=0.45,
                                line=dict(color=color, width=2), name=f"Rays from {label}"))
    fig3.add_trace(go.Scatter3d(x=hx, y=hy, z=hz, mode="markers", showlegend=False,
                                marker=dict(size=2, color=color)))
    fig3.add_trace(go.Scatter3d(x=[sx], y=[sy], z=[SENSOR_Z], mode="markers+text",
                                text=[f"Radar {label}"], textposition="top center",
                                marker=dict(size=10, color=color, symbol="circle",
                                            line=dict(color="black", width=1)),
                                name=f"Radar {label}"))

fig3.update_layout(title="My room in 3D: radar rays (each radar = a sun)", width=1000, height=700,
                   scene=dict(aspectmode="data",
                              xaxis_title="x (m)", yaxis_title="y (m)", zaxis_title="height (m)",
                              yaxis=dict(autorange="reversed"),
                              zaxis=dict(range=[0, WALL_H + 0.2])))
fig3.show()
