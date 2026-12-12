import numpy as np
import streamlit as st
import plotly.graph_objects as go
from optimizer import make_cells, make_candidates, coverage_matrix, nsga2

st.set_page_config(page_title="Sensor Placement · RoomSense AI", page_icon="📍", layout="wide")
st.title("📍 Sensor Placement Optimizer")
st.caption("NSGA-II finds layouts that cover the most floor with the fewest sensors.")

# ---------- Settings (left sidebar) ----------
with st.sidebar:
    st.header("Floor settings")
    W = st.slider("Floor width (m)", 10, 40, 20)
    H = st.slider("Floor depth (m)", 8, 30, 12)
    R = st.slider("Sensor range (m)", 2, 8, 4)
    cost = st.number_input("Cost per sensor (₹)", min_value=500, max_value=50000, value=3000, step=500)
    gens = st.slider("Generations", 20, 200, 80, step=10)
    run = st.button("▶ Run NSGA-II", type="primary")

# ---------- Run the optimizer ----------
if run:
    with st.spinner("Evolving sensor layouts..."):
        cells = make_cells(W, H)
        cand = make_candidates(W, H)
        cover = coverage_matrix(cand, cells, R)
        layouts, scores = nsga2(cover, generations=gens)
    st.session_state.placement = dict(W=W, H=H, R=R, cand=cand, cover=cover, layouts=layouts, scores=scores)

if "placement" not in st.session_state:
    st.info("Set the floor size on the left, then click **▶ Run NSGA-II**.")
    st.stop()

p = st.session_state.placement
n_sensors = p["scores"][:, 0].astype(int)
coverage = -p["scores"][:, 1] * 100

# ---------- 1. Pareto front ----------
st.subheader("1. The trade-off (Pareto front)")
fig = go.Figure(go.Scatter(
    x=n_sensors, y=coverage, mode="lines+markers", marker=dict(size=10, color="#2BB5A0"),
    hovertemplate="%{x} sensors<br>%{y:.1f}% covered<extra></extra>",
))
fig.update_layout(xaxis_title="Number of sensors", yaxis_title="Floor covered (%)", height=380)
st.plotly_chart(fig, key="pareto")
st.caption("Every point is a best-possible layout: you can't get more coverage without adding a sensor.")

# ---------- 2. Pick a layout ----------
st.subheader("2. Pick a layout")
options = list(range(len(n_sensors)))
default = next((i for i in options if coverage[i] >= 99.9), len(options) - 1)
choice = st.select_slider(
    "Move the slider to compare layouts",
    options=options, value=default,
    format_func=lambda i: f"{n_sensors[i]} sensors · {coverage[i]:.1f}%",
)

layout = p["layouts"][choice]
chosen = p["cand"][layout]
covered = (layout.astype(int) @ p["cover"].astype(int)) > 0
grid = covered.reshape(p["H"], p["W"]).astype(int)
k = int(n_sensors[choice])

# Simple rule-of-thumb grid, for comparison
spacing = p["R"] * np.sqrt(2)
simple = int(np.ceil(p["W"] / spacing) * np.ceil(p["H"] / spacing))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Sensors", k)
c2.metric("Floor covered", f"{coverage[choice]:.1f}%")
c3.metric("Hardware cost", f"₹{k * cost:,}")
c4.metric("Simple grid would use", f"{simple} sensors",
          delta=f"{simple - k} saved" if simple > k else None)

# ---------- 3. Floor map ----------
st.subheader("3. Where to put the sensors")
fig2 = go.Figure()
fig2.add_trace(go.Heatmap(
    z=grid, x=np.arange(p["W"]) + 0.5, y=np.arange(p["H"]) + 0.5,
    colorscale=[[0, "#5c2b2b"], [1, "#1f5f55"]], zmin=0, zmax=1,
    showscale=False, hoverinfo="skip",
))
fig2.add_trace(go.Scatter(x=p["cand"][:, 0], y=p["cand"][:, 1], mode="markers",
                          marker=dict(size=6, color="#999999"), name="Possible spot"))
fig2.add_trace(go.Scatter(x=chosen[:, 0], y=chosen[:, 1], mode="markers",
                          marker=dict(size=16, color="#2BB5A0", line=dict(width=2, color="white")),
                          name="Sensor"))
for x, y in chosen:
    fig2.add_shape(type="circle", x0=x - p["R"], y0=y - p["R"], x1=x + p["R"], y1=y + p["R"],
                   line=dict(color="#4FD1B8", dash="dot"))
fig2.update_layout(
    height=520, legend=dict(orientation="h"),
    xaxis=dict(range=[0, p["W"]], title="metres", constrain="domain"),
    yaxis=dict(range=[0, p["H"]], title="metres", scaleanchor="x"),
)
st.plotly_chart(fig2, key="floor")
st.caption("Green = covered · Red = blind spot · Dotted circles = each sensor's range. "
           "Simple model: sensing range is a circle and walls are ignored.")