import os
import time

import pandas as pd
import streamlit as st

import building_tools
from building_tools import Building, TOOLS
from blueprint_agent import GEMINI_MODEL, GEMINI_BACKUPS

st.set_page_config(page_title="Ask the Agent · RoomSense AI", page_icon="💬", layout="wide")
st.title("💬 Ask the Agent")
st.caption("Chat with an AI agent that uses tools to read the sensors, check rules, look at "
           "history and take actions. Sensors are simulated for now.")

SYSTEM = """You are the RoomSense AI building agent. You help staff keep rooms safe and
save electricity.

Rules:
- You cannot see the building yourself. ALWAYS call tools to get facts before answering,
  and never invent numbers. Mention which readings you used.
- For questions about the whole building, call building_overview ONCE instead of many
  separate calls. Use list_rooms if you're unsure of a name. Use get_history for trends.
- Actions (turn_off_lights, send_alert) change things. Only do them when the user asks or
  clearly agrees. If an action would help, suggest it and ask first.
- Body warmth is a wellness reading, not a medical measurement. Never diagnose.
- Keep answers short and clear, for a non-expert."""


def secret(name):
    try:
        return st.secrets.get(name) or os.environ.get(name)
    except Exception:
        return os.environ.get(name)


# ---------- State: the building, the chat, the messages ----------
if "building" not in st.session_state:
    st.session_state.building = Building()
if "messages" not in st.session_state:
    st.session_state.messages = []
building = st.session_state.building
building_tools.use(building)          # the agent's tools now work on THIS user's building


FAST_MODELS = {"Fastest (Gemini 3.5 Flash-Lite)": "gemini-3.5-flash-lite",
               "Balanced (Gemini 3.6 Flash)": "gemini-3.6-flash",
               "Smartest (Gemini 3.8 Flash)": "gemini-3.8-flash"}
with st.sidebar:
    st.header("Agent speed")
    choice = st.radio("Model", list(FAST_MODELS), index=0)
    if st.session_state.get("model_choice") not in (None, choice):
        st.session_state.pop("chat", None)          # switching model starts a fresh chat
    st.session_state.model_choice = choice
MAIN_MODEL = FAST_MODELS[choice]


def new_chat(model, history=None):
    from google import genai
    from google.genai import types
    if "genai_client" not in st.session_state:
        st.session_state.genai_client = genai.Client(api_key=secret("GEMINI_API_KEY"))
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM, tools=TOOLS,
        thinking_config=types.ThinkingConfig(
            thinking_level="minimal" if "lite" in model else "low"),     # faster answers
        automatic_function_calling=types.AutomaticFunctionCallingConfig(maximum_remote_calls=10))
    return st.session_state.genai_client.chats.create(model=model, config=config, history=history)


def ask(message):
    """Send a message; if Gemini is busy, wait and retry, then switch to a backup model."""
    last_error = None
    models = [MAIN_MODEL] + [m for m in [GEMINI_MODEL] + GEMINI_BACKUPS if m != MAIN_MODEL]
    for n, model in enumerate(models):
        if n > 0:   # move the conversation to a backup model
            st.session_state.chat = new_chat(model, st.session_state.chat.get_history())
        for wait in [0, 2]:
            time.sleep(wait)
            try:
                return st.session_state.chat.send_message(message).text
            except Exception as e:
                last_error = e
                if not any(w in str(e) for w in ["503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED",
                                                 "overloaded", "high demand"]):
                    raise
    raise RuntimeError(f"All Gemini models are busy. Try again in a few minutes. ({last_error})")


has_key = bool(secret("GEMINI_API_KEY")) or "chat" in st.session_state
if not has_key:
    st.warning("No GEMINI_API_KEY found. Add it to .streamlit/secrets.toml (laptop) "
               "or the app's Secrets (Streamlit Cloud).")
elif "chat" not in st.session_state:
    st.session_state.chat = new_chat(MAIN_MODEL)

# ---------- The building right now ----------
with st.expander("🏢 The building right now (what the agent's tools can see)", expanded=False):
    rows = []
    for name, readings in building.history.items():
        r = readings[-1]
        rows.append({"Name": name, "Time": r["time"],
                     "Temp °C": r.get("temperature_c"), "CO₂ ppm": r.get("co2_ppm"),
                     "Person": r.get("person_present"), "Lights": r.get("lights_on"),
                     "Power W": r.get("power_w"), "Vibration g": r.get("vibration_g")})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    c1, c2 = st.columns(2)
    if c1.button("🔄 New sensor readings"):
        building.new_readings()
        st.rerun()
    if c2.button("🗑️ Start a new conversation"):
        st.session_state.messages = []
        st.session_state.pop("chat", None)
        st.rerun()
    if building.alerts:
        st.markdown("**Alerts sent by the agent**")
        for a in building.alerts:
            st.markdown(f"- 🔔 **{a['room']}**: {a['message']}")

st.caption("Try: *Which rooms are wasting electricity?* · *Why is Classroom 6 using so much "
           "power?* · *Is Pump 2 OK? Show its trend.* · *Turn off the lights in the empty rooms.*")

# ---------- The conversation ----------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["text"])
        if msg.get("tools"):
            with st.expander(f"🛠️ Tools used ({len(msg['tools'])})"):
                for t in msg["tools"]:
                    st.markdown(f"**{t['tool']}** `{t['inputs']}`")
                    st.json(t["result"], expanded=False)

question = st.chat_input("Ask about the building…", disabled=not has_key)
if question:
    st.session_state.messages.append({"role": "user", "text": question})
    start = len(building.log)
    began = time.time()
    with st.spinner("The agent is checking the sensors…"):
        try:
            answer = ask(question)
        except Exception as e:
            answer = f"Sorry, something went wrong: {e}"
    used = building.log[start:]
    answer = (answer or "(no answer)") + (f"\n\n*⏱️ {time.time() - began:.1f} s · "
                                          f"{len(used)} tool call(s)*")
    st.session_state.messages.append({"role": "assistant", "text": answer, "tools": used})
    st.rerun()
