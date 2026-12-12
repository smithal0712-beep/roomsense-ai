import numpy as np
import streamlit as st
import plotly.graph_objects as go
from optimizer import (FLOOR_PLANS, make_cells, make_candidates, make_walls, corridor_rows,
                       coverage_matrix, simple_grid, nsga2)

st.set_page_config(page_title="Sensor Placement · RoomSense AI", page_icon="📍", layout="wide")
st.title("📍 Sensor Placement Optimizer")
st.caption("NSGA-II finds layouts that cover the most floor with the fewest sensors. Walls block a sensor's view.")

# ---------- Settings (left sidebar) ----------
with st.sidebar:
    st.header("Floor settings")
    plan = st.selectbox("Floor plan", FLOOR_PLANS, index=1)
    W = st.slider("Floor width (m)", 10, 40, 20)
    H = st.slider("Floor depth (m)", 8, 30, 12)
    R = st.slider("Sensor range (m)", 2, 8, 4)
    no_corridor = st.checkbox("No sensors in the corridor", value=False, disabled=(plan == "Open floor"))
    cost = st.number_input("Cost per sensor (₹)", min_value=500, max_value=50000, value=3000, step=500)
    gens = st.slider("Generations", 20, 300, 150, step=10)
    run = st.button("▶ Run NSGA-II", type="primary")

# ---------- Run the optimizer ----------
if run:
    with st.spinner("Evolving sensor layouts..."):
        walls = make_walls(plan, W, H)
        cells = make_cells(W, H)
        cand = make_candidates(W, H)
        if no_corridor and plan != "Open floor":
            c1, c2 = corridor_rows(plan, H)
            cand = cand[~((cand[:, 1] > c1) & (cand[:, 1] < c2))]
        cover = coverage_matrix(cand, cells, R, walls)
        layouts, scores = nsga2(cover, generations=gens)
        grid = simple_grid(W, H, R)
        grid_cov = coverage_matrix(grid, cells, R, walls).any(axis=0).mean() * 100
    st.session_state.placement = dict(W=W, H=H, R=R, plan=plan, walls=walls, cand=cand, cover=cover,
                                      layouts=layouts, scores=scores, grid=grid, grid_cov=grid_cov)

if "placement" not in st.session_state:
    st.info("Choose a floor plan on the left, then click **▶ Run NSGA-II**.")
    st.stop()

p = st.session_state.placement
n_sensors = p["scores"][:, 0].astype(int)
coverage = -p["scores"][:, 1] * 100
n_grid = len(p["grid"])

# ---------- 1. Pareto front vs simple grid ----------
st.subheader(f"1. The trade-off · {p['plan']}")
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=n_sensors, y=coverage, mode="lines+markers", name="NSGA-II layouts",
    marker=dict(size=10, color="#2BB5A0"),
    hovertemplate="%{x} sensors<br>%{y:.1f}% covered<extra></extra>",
))
fig.add_trace(go.Scatter(
    x=[n_grid], y=[p["grid_cov"]], mode="markers", name="Simple grid",
    marker=dict(size=16, color="#E8A33D", symbol="x"),
    hovertemplate="Simple grid<br>%{x} sensors<br>%{y:.1f}% covered<extra></extra>",
))
fig.update_layout(xaxis_title="Number of sensors", yaxis_title="Floor covered (%)", height=380,
                  legend=dict(orientation="h"))
st.plotly_chart(fig, key="pareto")

# The headline comparison
options = list(range(len(n_sensors)))
match = next((i for i in options if coverage[i] >= p["grid_cov"] - 1e-9), None)
if match is not None and n_sensors[match] < n_grid:
    saved = n_grid - n_sensors[match]
    st.success(f"NSGA-II reaches {coverage[match]:.1f}% coverage with **{n_sensors[match]} sensors**. "
               f"The simple grid needs **{n_grid} sensors** for {p['grid_cov']:.1f}%. "
               f"That's **{saved} fewer sensors ({saved / n_grid * 100:.0f}% cheaper)**.")
elif match is None:
    st.warning(f"The simple grid covers {p['grid_cov']:.1f}% and NSGA-II didn't reach it. Try more generations.")
else:
    st.info("On this floor the simple grid is already as good as NSGA-II.")

# ---------- 2. Pick a layout ----------
st.subheader("2. Pick a layout")
default = next((i for i in options if coverage[i] >= 99.9), len(options) - 1)
choice = st.select_slider(
    "Move the slider to compare layouts",
    options=options, value=default,
    format_func=lambda i: f"{n_sensors[i]} sensors · {coverage[i]:.1f}%",
)

layout = p["layouts"][choice]
chosen = p["cand"][layout]
covered = (layout.astype(int) @ p["cover"].astype(int)) > 0
grid_map = covered.reshape(p["H"], p["W"]).astype(int)
k = int(n_sensors[choice])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Sensors", k)
c2.metric("Floor covered", f"{coverage[choice]:.1f}%")
c3.metric("Hardware cost", f"₹{k * cost:,}")
c4.metric("Simple grid", f"{n_grid} sensors · {p['grid_cov']:.0f}%")

# ---------- 3. Floor map ----------
st.subheader("3. Where to put the sensors")
show_grid = st.checkbox("Show the simple grid for comparison")
fig2 = go.Figure()
fig2.add_trace(go.Heatmap(
    z=grid_map, x=np.arange(p["W"]) + 0.5, y=np.arange(p["H"]) + 0.5,
    colorscale=[[0, "#5c2b2b"], [1, "#1f5f55"]], zmin=0, zmax=1,
    showscale=False, hoverinfo="skip",
))
for x1, y1, x2, y2 in p["walls"]:
    fig2.add_shape(type="line", x0=x1, y0=y1, x1=x2, y1=y2, line=dict(color="#F6F7F4", width=6))
fig2.add_trace(go.Scatter(x=p["cand"][:, 0], y=p["cand"][:, 1], mode="markers",
                          marker=dict(size=6, color="#999999"), name="Possible spot"))
for x, y in chosen:
    fig2.add_shape(type="circle", x0=x - p["R"], y0=y - p["R"], x1=x + p["R"], y1=y + p["R"],
                   line=dict(color="#4FD1B8", dash="dot"))
fig2.add_trace(go.Scatter(x=chosen[:, 0], y=chosen[:, 1], mode="markers",
                          marker=dict(size=16, color="#2BB5A0", line=dict(width=2, color="white")),
                          name="NSGA-II sensor"))
if show_grid:
    fig2.add_trace(go.Scatter(x=p["grid"][:, 0], y=p["grid"][:, 1], mode="markers",
                              marker=dict(size=14, color="#E8A33D", symbol="x"), name="Simple grid sensor"))
fig2.update_layout(
    height=560, legend=dict(orientation="h"),
    xaxis=dict(range=[0, p["W"]], title="metres", constrain="domain"),
    yaxis=dict(range=[0, p["H"]], title="metres", scaleanchor="x"),
)
st.plotly_chart(fig2, key="floor")
st.caption("Green = covered · Red = blind spot · White lines = walls (gaps are doors) · "
           "Dotted circles = sensor range, but walls still block the view.")