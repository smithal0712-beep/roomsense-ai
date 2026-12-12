import streamlit as st
import pandas as pd
import plotly.express as px
from sensor import ROOMS, read_room, read_machine
from agent import check_room, check_machine

st.set_page_config(page_title="RoomSense AI", page_icon="🏢", layout="wide")
st.title("🏢 RoomSense AI")
st.caption("One AI agent for safety, energy and machine health · Simulated sensors · Updates every 3 seconds")

LEVEL_ICON = {"High": "🔴", "Medium": "🟠", "Low": "🟡"}
MODULE_ICON = {"Safety": "🛡️", "Energy": "⚡", "Machine health": "⚙️"}

if "history" not in st.session_state:
    st.session_state.history = []


@st.fragment(run_every="3s")
def live_dashboard():
    # 1. Read all sensors
    rooms = [read_room(name) for name in ROOMS]
    machine = read_machine()

    # 2. Let the agent check everything
    room_alerts = {r["room"]: check_room(r) for r in rooms}
    machine_alerts = check_machine(machine)
    all_alerts = [a for alerts in room_alerts.values() for a in alerts] + machine_alerts

    # 3. Remember readings for the trend chart (last 30 updates)
    for r in rooms:
        st.session_state.history.append({"time": r["time"], "room": r["room"], "temperature_c": r["temperature_c"]})
    st.session_state.history = st.session_state.history[-90:]

    # ---------- Summary row ----------
    wasted = sum(r["power_w"] for r in rooms if r["lights_on"] and not r["person_present"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rooms monitored", len(rooms))
    c2.metric("Active alerts", len(all_alerts))
    c3.metric("Safety alerts", sum(a["module"] == "Safety" for a in all_alerts))
    c4.metric("Power wasted right now", f"{wasted} W")

    # ---------- Room cards ----------
    st.subheader("Rooms")
    cols = st.columns(len(rooms) + 1)
    for col, r in zip(cols, rooms):
        with col.container(border=True):
            st.markdown(f"**{r['room']}**")
            st.metric("Temperature", f"{r['temperature_c']} °C")
            st.metric("CO₂", f"{r['co2_ppm']} ppm")
            st.metric("Power", f"{r['power_w']} W")
            st.write(f"👤 Person: {'Yes' if r['person_present'] else 'No'}")
            st.write(f"💡 Lights: {'On' if r['lights_on'] else 'Off'}")
            if r["body_warmth_c"] is not None:
                st.write(f"🌡️ Body warmth: {r['body_warmth_c']} °C")
            if room_alerts[r["room"]]:
                st.error(f"{len(room_alerts[r['room']])} alert(s)")
            else:
                st.success("All normal")

    # Machine card
    with cols[-1].container(border=True):
        st.markdown(f"**⚙️ {machine['machine']}**")
        st.metric("Vibration", f"{machine['vibration_g']} g")
        st.metric("Current", f"{machine['current_a']} A")
        if machine_alerts:
            st.error("Needs attention")
        else:
            st.success("Running normally")

    # ---------- What the agent says ----------
    st.subheader("🤖 What the AI agent says")
    if not all_alerts:
        st.success("Everything is normal right now.")
    for a in all_alerts:
        with st.container(border=True):
            st.markdown(f"{LEVEL_ICON[a['level']]} {MODULE_ICON[a['module']]} **{a['module']} · {a['level']}**: {a['message']}")
            st.caption(f"Why: {a['why']}")
            st.write("➡️ " + " · ".join(a["actions"]))

    # ---------- Trend chart ----------
    st.subheader("📈 Temperature trend")
    df = pd.DataFrame(st.session_state.history)
    fig = px.line(df, x="time", y="temperature_c", color="room", labels={"temperature_c": "°C", "time": "Time"})
    st.plotly_chart(fig, key="trend")


live_dashboard()

st.divider()
st.caption("Body warmth is a wellness reading, not a medical measurement. No cameras are used.")