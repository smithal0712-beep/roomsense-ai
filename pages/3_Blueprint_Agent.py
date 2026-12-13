import os

import pandas as pd
import streamlit as st

from blueprint_agent import (make_agent, read_blueprint, update_room, auto_candidates,
                             explain_layout)
from room_model import make_floor, build_cover, optimize, plot_2d, plot_3d
from roomsense_core.coverage import build_cover_3d
from roomsense_core.validate import check_room, scale_room

st.set_page_config(page_title="Blueprint Agent · RoomSense AI", page_icon="🤖", layout="wide")
st.title("🤖 Blueprint Agent")
st.caption("Upload a floor plan. The AI agent reads it, you check it, NSGA-II finds the fewest "
           "sensors, and the agent explains the result.")


# ---------- The AI connection (keys come from secrets, never from the code) ----------
def secret(name):
    try:
        return st.secrets.get(name) or os.environ.get(name)
    except Exception:
        return os.environ.get(name)


try:
    client = make_agent(gemini_key=secret("GEMINI_API_KEY"), claude_key=secret("ANTHROPIC_API_KEY"))
except Exception as e:
    st.error(f"Couldn't connect to the AI: {e}")
    client = None

if client is None:
    st.warning("No API key found. Add GEMINI_API_KEY (free) or ANTHROPIC_API_KEY to "
               ".streamlit/secrets.toml on your laptop, or to the app's Secrets on Streamlit Cloud.")
else:
    st.caption(f"AI brain: {client['provider'].title()}")

with st.sidebar:
    st.header("Sensor")
    sensor_range = st.slider("Range (m)", 1.0, 8.0, 4.0, step=0.5)
    half_angle = st.slider("Half angle (°)", 15, 90, 60, step=5)
    sensor_z = st.slider("Mounting height (m)", 0.3, 2.4, 1.2, step=0.1,
                         help="Used by the 3D model and the 3D view. The 2D model ignores it.")
    ceiling = st.slider("Ceiling height (m)", 2.0, 4.0, 2.4, step=0.1)
    st.header("Where can sensors go?")
    st.caption("Top = the wall at the top of the map (y = 0), seen from above.")
    side_names = {"top": "Top wall", "bottom": "Bottom wall", "left": "Left wall", "right": "Right wall"}
    sides = [k for k, label in side_names.items() if st.checkbox(label, value=True, key=f"side_{k}")]
    use_ceiling = st.checkbox("Ceiling (looking down)", value=True)
    ceiling_step = st.slider("Ceiling grid spacing (m)", 0.5, 2.0, 1.0, step=0.25)
    st.header("Optimizer")
    target = st.slider("Coverage goal (%)", 50, 100, 95)
    gens = st.slider("Generations", 50, 300, 150, step=10)
    st.header("Coverage model")
    model = st.radio("How to calculate what a sensor sees",
                     ["3D: heights count (new)", "2D: walls only (old)"], index=0,
                     help="3D uses the mounting height, the person's height and furniture heights. "
                          "2D is the original model, kept for comparison.")
    person_h = st.slider("Person height to detect (m)", 0.3, 1.8, 1.0, step=0.1,
                         help="1.0 = standing (chest), 0.7 = sitting, 0.5 = lying in bed.")

# ---------- Step 1: upload and let the agent read it ----------
st.subheader("1. Upload the floor plan")
upload = st.file_uploader("Photo or image of the floor plan", type=["png", "jpg", "jpeg", "webp"])
notes = st.text_area("Anything the picture doesn't show (optional)",
                     placeholder="The sliding door between kitchen and bedroom is usually closed.")
if upload is not None:
    st.image(upload, width=420)

if st.button("🤖 Analyze blueprint", disabled=upload is None or client is None):
    media = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
             "webp": "image/webp"}[upload.name.rsplit(".", 1)[-1].lower()]
    with st.spinner("The agent is reading your floor plan..."):
        try:
            st.session_state.room = read_blueprint(client, upload.getvalue(), media, notes)
            st.session_state.image = (upload.getvalue(), media)
            st.session_state.chat = []
            st.session_state.room_version = st.session_state.get("room_version", 0) + 1
            st.session_state.pop("plan", None)
        except Exception as e:
            st.error(f"The agent couldn't read it: {e}")

if "room" not in st.session_state:
    st.stop()
room = st.session_state.room

# ---------- Step 2: what the agent found ----------
st.subheader("2. What the agent found")
for w in room.get("warnings", []):
    st.warning(w)
c1, c2 = st.columns(2)
with c1:
    st.markdown("**👍 Pros for sensor placement**")
    for p in room.get("pros", []):
        st.markdown(f"- {p}")
    st.markdown("**👎 Cons and challenges**")
    for c in room.get("cons", []):
        st.markdown(f"- {c}")
with c2:
    st.markdown("**❓ Please confirm**")
    for q in room.get("questions", []):
        st.markdown(f"- {q}")
    st.markdown("**📝 Numbers the agent guessed**")
    for a in room.get("assumptions", []):
        st.markdown(f"- {a}")

# ---------- Chat with the agent ----------
st.markdown("**💬 Talk to the agent**: correct it, add things, or ask questions")
for role, text in st.session_state.get("chat", []):
    with st.chat_message(role):
        st.markdown(text)
user_msg = st.chat_input("e.g. There's a sliding door between the kitchen and bedroom at x = 2.68 m")
if user_msg:
    if client is None:
        st.error("Add an API key to chat with the agent.")
    else:
        st.session_state.setdefault("chat", []).append(("user", user_msg))
        with st.spinner("The agent is updating the room..."):
            try:
                img, media = st.session_state.get("image", (None, None))
                new_room, reply = update_room(client, img, media, room, user_msg)
                st.session_state.room = new_room
                st.session_state.room_version = st.session_state.get("room_version", 0) + 1
                st.session_state.pop("plan", None)
            except Exception as e:
                reply = f"Sorry, I couldn't update the room: {e}"
        st.session_state.chat.append(("assistant", reply))
        st.rerun()

# ---------- Step 3: you check and fix the numbers ----------
st.subheader("3. Check the numbers (fix anything wrong)")
st.caption("Metres from the top-left corner: x goes right, y goes down.")
k1, k2 = st.columns(2)
W = k1.number_input("Width (m)", 0.5, 100.0, float(room["width_m"]), step=0.05,
                    key=f"ag_w_{st.session_state.get('room_version', 0)}")
H = k2.number_input("Depth (m)", 0.5, 100.0, float(room["depth_m"]), step=0.05,
                    key=f"ag_h_{st.session_state.get('room_version', 0)}")
area_cols = ["name", "x1", "y1", "x2", "y2", "height"]
wall_cols = ["label", "x1", "y1", "x2", "y2"]
st.markdown("**Furniture and closed rooms** (not floor)")
st.caption("3D model: furniture blocks the view only if the line from sensor to person passes "
           "below its top. 2D model: furniture doesn't block (draw tall furniture as walls).")
areas_df = st.data_editor(pd.DataFrame(room.get("areas", []), columns=area_cols),
                          num_rows="dynamic", key=f"ag_areas_{st.session_state.get('room_version', 0)}")
st.markdown("**Walls that block the sensor** (type in the empty bottom row to add one)")
walls_df = st.data_editor(pd.DataFrame(room.get("walls", []), columns=wall_cols),
                          num_rows="dynamic", key=f"ag_walls_{st.session_state.get('room_version', 0)}")

# ---------- Are the numbers sensible? ----------
problems = check_room(W, H, areas_df.dropna().to_dict("records"), walls_df.dropna().to_dict("records"))
for problem in problems:
    st.warning(problem)
if not problems:
    st.success("The numbers look consistent (nothing outside the room, no upside-down boxes).")

# ---------- Scale check: one tape measurement makes the whole plan real ----------
with st.expander("📏 Scale check: make the sizes real"):
    st.caption("The AI guesses sizes from the picture. Measure ONE length in the real room "
               "(the full width is easiest) and the whole plan is scaled to match. "
               "Heights stay the same.")
    real_w = st.number_input("Real width, measured with a tape (m)", 0.5, 100.0, float(W),
                             step=0.01, key=f"ag_real_w_{st.session_state.get('room_version', 0)}")
    factor = real_w / W
    st.caption(f"Every floor length will be multiplied by **{factor:.3f}**.")
    if st.button("Scale the plan", disabled=abs(factor - 1) < 1e-6):
        current = {**room, "width_m": W, "depth_m": H,
                   "areas": areas_df.dropna().to_dict("records"),
                   "walls": walls_df.dropna().to_dict("records")}
        st.session_state.room = scale_room(current, factor)
        st.session_state.room_version = st.session_state.get("room_version", 0) + 1
        st.session_state.pop("plan", None)
        st.rerun()

# ---------- Step 4: automatic sensor spots + NSGA-II ----------
st.subheader("4. Place sensors and optimize")
labels = [str(l) for l in walls_df["label"].dropna().tolist()]
default_inner = [l for l in labels if not any(w in l.lower() for w in ["door", "slid", "window", "glass"])]
inner_ok = st.multiselect("Inner walls that can hold a sensor (doors and glass are left out)",
                          labels, default=default_inner)
if st.button("📍 Place sensors and run NSGA-II", type="primary"):
    areas = areas_df.dropna().to_dict("records")
    walls = walls_df.dropna().to_dict("records")
    spots = auto_candidates(W, H, areas, walls, sides=sides, inner_walls=inner_ok,
                            use_ceiling=use_ceiling, ceiling_step=ceiling_step)
    if not spots:
        st.error("No allowed places for sensors. Tick at least one wall or the ceiling.")
        st.stop()
    with st.spinner(f"Trying combinations of {len(spots)} possible spots..."):
        floor = make_floor(W, H, areas)
        if model.startswith("3D"):
            cover = build_cover_3d(floor, walls, spots, sensor_range, half_angle, ceiling,
                                   person_h, sensor_z, areas)
        else:
            cover = build_cover(floor, walls, spots, sensor_range, half_angle, ceiling, person_h)
        results = optimize(cover, generations=gens, pop_size=80)
    if not results:
        st.error("No sensor spot can see any floor. Check the numbers above.")
        st.stop()
    best = next((r for r in results if r["coverage"] >= target), results[-1])
    summary = {"possible_spots": len(spots), "chosen_sensors": best["radars"],
               "coverage_percent": round(best["coverage"], 1), "floor_squares": len(floor), "coverage_model": model, "person_height_m": person_h,
               "chosen_positions": [{"x": spots[i]["x"], "y": spots[i]["y"], "mount": spots[i]["kind"]}
                                    for i in best["chosen"]],
               "pareto": [{"sensors": r["radars"], "coverage": round(r["coverage"], 1)} for r in results]}
    explanation = ""
    if client is not None:
        with st.spinner("The agent is explaining the result..."):
            try:
                explanation = explain_layout(client, {"width_m": W, "depth_m": H, "areas": areas,
                                                      "walls": walls}, summary)
            except Exception as e:
                explanation = f"(The agent couldn't write an explanation: {e})"
    st.session_state.plan = dict(W=W, H=H, areas=areas, walls=walls, spots=spots, floor=floor,
                                 cover=cover, results=results, best=best, explanation=explanation)

if "plan" not in st.session_state:
    st.stop()
p = st.session_state.plan

m1, m2, m3, m4 = st.columns(4)
m1.metric("Possible spots tried", len(p["spots"]))
m2.metric("Sensors needed", p["best"]["radars"])
m3.metric("Floor covered", f"{p['best']['coverage']:.1f}%")
n_ceiling = sum(1 for i in p["best"]["chosen"] if p["spots"][i].get("kind") == "ceiling")
m4.metric("Wall / ceiling", f"{p['best']['radars'] - n_ceiling} / {n_ceiling}")

st.markdown("**All best trade-offs (Pareto front)**")
st.dataframe(pd.DataFrame([{"Sensors": r["radars"], "Floor covered (%)": round(r["coverage"], 1)}
                           for r in p["results"]]), hide_index=True)

tab2d, tab3d = st.tabs(["2D map", "3D view (illustration)"])
fig2d = plot_2d(p["W"], p["H"], p["areas"], p["walls"], p["spots"], p["floor"], p["cover"],
                p["best"]["chosen"])
fig3d = plot_3d(p["W"], p["H"], p["areas"], p["walls"], p["spots"], p["best"]["chosen"],
                sensor_range, half_angle, ceiling, sensor_z)
with tab2d:
    st.plotly_chart(fig2d, key="ag2d")
    st.download_button("Download 2D map (HTML)", fig2d.to_html(), "blueprint_map_2d.html", "text/html")
with tab3d:
    st.plotly_chart(fig3d, key="ag3d")
    st.download_button("Download 3D view (HTML)", fig3d.to_html(), "blueprint_rays_3d.html", "text/html")

if p["explanation"]:
    st.subheader("5. The agent's explanation")
    st.markdown(p["explanation"])
st.caption("The AI reads pictures well but not perfectly. Always check step 3, and confirm the "
           "result with a walk test.")
