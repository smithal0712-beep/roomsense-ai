import pandas as pd
import streamlit as st
from room_model import make_floor, build_cover, optimize, plot_2d, plot_3d
from roomsense_core.coverage import build_cover_3d

st.set_page_config(page_title="Room Planner · RoomSense AI", page_icon="🏠", layout="wide")
st.title("🏠 Room Planner")
st.caption("Describe a room, run NSGA-II, and get the best radar positions as a 2D map and a 3D view.")

# ---------- Room settings ----------
with st.sidebar:
    st.header("Room")
    W = st.number_input("Width (m)", 1.0, 50.0, 6.05, step=0.05)
    H = st.number_input("Depth (m)", 1.0, 50.0, 3.59, step=0.05)
    cell = st.select_slider("Floor square size (m)", [0.25, 0.5, 1.0], value=0.5)
    st.header("Radar")
    sensor_range = st.slider("Range (m)", 1.0, 8.0, 4.0, step=0.5)
    half_angle = st.slider("Half angle (°)", 15, 90, 60, step=5)
    sensor_z = st.slider("Mounting height (m)", 0.3, 2.4, 1.2, step=0.1,
                         help="Used by the 3D model and the 3D view. The 2D model ignores it.")
    ceiling = st.slider("Ceiling height (m)", 2.0, 4.0, 2.4, step=0.1)
    gens = st.slider("Generations", 20, 300, 100, step=10)
    st.header("Coverage model")
    model = st.radio("How to calculate what a sensor sees",
                     ["3D: heights count (new)", "2D: walls only (old)"], index=0,
                     help="3D uses the mounting height, the person's height and furniture heights. "
                          "2D is the original model, kept for comparison.")
    person_h = st.slider("Person height to detect (m)", 0.3, 1.8, 1.0, step=0.1,
                         help="1.0 = standing (chest), 0.7 = sitting, 0.5 = lying in bed.")

# ---------- Room description tables (example: Smithal's apartment) ----------
default_areas = pd.DataFrame([
    {"name": "Bath + toilet",   "x1": 0.00, "y1": 0.00, "x2": 2.68, "y2": 1.20, "height": 2.4},
    {"name": "Wardrobe",        "x1": 2.68, "y1": 0.00, "x2": 5.12, "y2": 0.83, "height": 2.0},
    {"name": "Kitchen counter", "x1": 0.00, "y1": 3.21, "x2": 1.66, "y2": 3.59, "height": 0.85},
])
default_walls = pd.DataFrame([
    {"label": "Bath front",   "x1": 0.00, "y1": 1.20, "x2": 2.68, "y2": 1.20},
    {"label": "Bath side",    "x1": 2.68, "y1": 0.00, "x2": 2.68, "y2": 1.20},
    {"label": "Wardrobe front", "x1": 2.68, "y1": 0.83, "x2": 5.12, "y2": 0.83},
    {"label": "Wardrobe side", "x1": 5.12, "y1": 0.00, "x2": 5.12, "y2": 0.83},
    {"label": "Sliding door", "x1": 2.68, "y1": 1.20, "x2": 2.68, "y2": 3.59},
])
default_spots = pd.DataFrame([
    {"name": "A",  "x": 2.78, "y": 2.00, "fx": 1,  "fy": 0},
    {"name": "B",  "x": 2.78, "y": 3.45, "fx": 1,  "fy": -1},
    {"name": "C",  "x": 4.20, "y": 3.49, "fx": 0,  "fy": -1},
    {"name": "D",  "x": 5.60, "y": 0.10, "fx": 0,  "fy": 1},
    {"name": "K1", "x": 0.10, "y": 2.40, "fx": 1,  "fy": 0},
    {"name": "K2", "x": 2.58, "y": 2.00, "fx": -1, "fy": 0},
    {"name": "K3", "x": 1.90, "y": 3.10, "fx": 0,  "fy": -1},
])

st.subheader("1. Describe the room")
st.caption("Metres from the top-left corner: x goes right, y goes down. Edit any cell, or add and delete rows.")
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Furniture and closed rooms** (not floor)")
    st.caption("3D model: furniture blocks the view only if the line from sensor to person passes "
               "below its top. 2D model: furniture doesn't block (draw tall furniture as walls).")
    areas_df = st.data_editor(default_areas, num_rows="dynamic", key="areas")
    st.markdown("**Walls that block the radar**")
    walls_df = st.data_editor(default_walls, num_rows="dynamic", key="walls")
with c2:
    st.markdown("**Possible radar spots** (fx, fy = direction it faces)")
    spots_df = st.data_editor(default_spots, num_rows="dynamic", key="spots")
    st.caption("Direction examples: right = (1, 0) · left = (-1, 0) · down = (0, 1) · up = (0, -1)")

# ---------- Run ----------
if st.button("▶ Run NSGA-II", type="primary"):
    areas = areas_df.dropna().to_dict("records")
    walls = walls_df.dropna().to_dict("records")
    spots = spots_df.dropna().to_dict("records")
    if not spots:
        st.error("Add at least one possible radar spot.")
        st.stop()
    with st.spinner("Finding the best radar positions..."):
        floor = make_floor(W, H, areas, cell)
        if model.startswith("3D"):
            cover = build_cover_3d(floor, walls, spots, sensor_range, half_angle, ceiling,
                                   person_h, sensor_z, areas)
        else:
            cover = build_cover(floor, walls, spots, sensor_range, half_angle, ceiling, person_h)
        results = optimize(cover, generations=gens)
    st.session_state.planner = dict(W=W, H=H, areas=areas, walls=walls, spots=spots, floor=floor,
                                    cover=cover, results=results, sensor_range=sensor_range,
                                    half_angle=half_angle, ceiling=ceiling, sensor_z=sensor_z)

if "planner" not in st.session_state:
    st.info("Check the tables above, then click **▶ Run NSGA-II**.")
    st.stop()

p = st.session_state.planner
if not p["results"]:
    st.warning("No radar can see any floor. Check the spots and their directions.")
    st.stop()

# ---------- 2. Results ----------
st.subheader("2. Best trade-offs (Pareto front)")
table = pd.DataFrame([{"Radars": r["radars"], "Floor covered (%)": round(r["coverage"], 1),
                       "Spots": ", ".join(p["spots"][i]["name"] for i in r["chosen"])}
                      for r in p["results"]])
st.dataframe(table, hide_index=True)

options = list(range(len(p["results"])))
choice = st.select_slider("Pick a layout", options=options, value=len(options) - 1,
                          format_func=lambda i: f"{p['results'][i]['radars']} radar(s) · "
                                                f"{p['results'][i]['coverage']:.1f}%")
chosen = p["results"][choice]["chosen"]

m1, m2, m3 = st.columns(3)
m1.metric("Radars", p["results"][choice]["radars"])
m2.metric("Floor covered", f"{p['results'][choice]['coverage']:.1f}%")
m3.metric("Floor squares", len(p["floor"]))

# ---------- 3. Pictures ----------
st.subheader("3. Where to put the radars")
tab2d, tab3d = st.tabs(["2D map", "3D view (illustration)"])
fig2d = plot_2d(p["W"], p["H"], p["areas"], p["walls"], p["spots"], p["floor"], p["cover"], chosen)
fig3d = plot_3d(p["W"], p["H"], p["areas"], p["walls"], p["spots"], chosen,
                p["sensor_range"], p["half_angle"], p["ceiling"], p["sensor_z"])
with tab2d:
    st.plotly_chart(fig2d, key="plan2d")
    st.download_button("Download 2D map (HTML)", fig2d.to_html(), "room_map_2d.html", "text/html")
with tab3d:
    st.plotly_chart(fig3d, key="plan3d")
    st.download_button("Download 3D view (HTML)", fig3d.to_html(), "room_rays_3d.html", "text/html")
st.caption("Predicted coverage from a model (cone-shaped view, walls block it; in 3D, furniture heights too). It is a prediction, so check it with a walk test.")
