"""RoomSense AI: the tools the AI agent can use.

The agent (an LLM) can't see the building by itself. Instead it calls these Python
functions ("tools") to read sensors, check rules, look at history and take actions.
Today they use the simulated sensors in sensor.py. When real ESP32 sensors arrive,
only Building.new_readings() changes: the tools and the agent stay the same.
"""
import functools
from contextvars import ContextVar

from sensor import ROOMS, read_room as sim_read_room, read_machine as sim_read_machine
from agent import check_room as rule_check_room, check_machine as rule_check_machine

MACHINES = ["Pump 2"]

# Each user's session gets its own Building. A plain global would be shared by everyone
# using the live app at the same time; a ContextVar keeps one value per session (thread).
_current_building = ContextVar("current_building", default=None)


def use(building):
    """Call this before the agent runs, so the tools work on THIS user's building."""
    _current_building.set(building)


def _building():
    building = _current_building.get()
    if building is None:
        raise RuntimeError("No building selected: call building_tools.use(building) first.")
    return building


class Building:
    """The building's state: latest readings, history, alerts and a log of tool calls."""

    def __init__(self, history_length=8):
        self.history = {name: [] for name in ROOMS + MACHINES}
        self.alerts = []
        self.log = []
        for _ in range(history_length):
            self.new_readings()

    def new_readings(self):
        for name in ROOMS:
            self.history[name].append(sim_read_room(name))
            self.history[name] = self.history[name][-20:]
        for name in MACHINES:
            self.history[name].append(sim_read_machine(name))
            self.history[name] = self.history[name][-20:]

    def latest(self, name):
        return self.history[name][-1]

    def find(self, name):
        """Match a name loosely: 'classroom 6' finds 'Classroom 6'."""
        wanted = name.lower().replace("room", "").strip()
        for real in self.history:
            if name.lower() == real.lower() or wanted and wanted in real.lower():
                return real
        return None


def _logged(func):
    """Record every tool call (name, inputs, result) so the page can show it."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)
        building = _current_building.get()
        if building is not None:
            building.log.append({"tool": func.__name__, "inputs": kwargs or list(args),
                                 "result": result})
        return result
    return wrapper


# ---------------- The tools ----------------
@_logged
def list_rooms() -> dict:
    """List every room and machine in the building that has sensors."""
    return {"rooms": ROOMS, "machines": MACHINES}


@_logged
def building_overview() -> dict:
    """Check every room and machine at once: latest key readings plus any safety, energy or
    machine alerts. Use this first for questions about the whole building."""
    overview = []
    for name in _building().history:
        data = _building().latest(name)
        alerts = rule_check_machine(data) if name in MACHINES else rule_check_room(data)
        keys = ["temperature_c", "co2_ppm", "person_present", "lights_on", "power_w",
                "vibration_g", "current_a"]
        overview.append({"name": name, **{k: data[k] for k in keys if k in data},
                         "alerts": [a["message"] for a in alerts]})
    return {"rooms_and_machines": overview}


@_logged
def read_room(room_name: str) -> dict:
    """Read the latest sensor values for one room: temperature, humidity, CO2, dust (pm25),
    whether a person is present, whether the lights are on, power use in watts and the
    person's body warmth (a wellness reading, not medical)."""
    real = _building().find(room_name)
    if real is None or real in MACHINES:
        return {"error": f"No room called '{room_name}'. Use list_rooms to see the names."}
    return _building().latest(real)


@_logged
def read_machine(machine_name: str) -> dict:
    """Read the latest vibration (g) and electric current (A) of a machine such as a pump."""
    real = _building().find(machine_name)
    if real not in MACHINES:
        return {"error": f"No machine called '{machine_name}'. Use list_rooms to see the names."}
    return _building().latest(real)


@_logged
def check_room(room_name: str) -> dict:
    """Run the safety and energy rules on a room's latest readings and return any alerts,
    each with a reason (why) and suggested actions."""
    real = _building().find(room_name)
    if real is None:
        return {"error": f"No room or machine called '{room_name}'."}
    data = _building().latest(real)
    alerts = rule_check_machine(data) if real in MACHINES else rule_check_room(data)
    return {"room": real, "alerts": alerts, "all_normal": not alerts}


@_logged
def get_history(room_name: str, metric: str) -> dict:
    """Get the recent values of one metric for a room or machine, oldest first.
    metric is one of: temperature_c, humidity_pct, co2_ppm, pm25, person_present,
    lights_on, power_w, body_warmth_c, vibration_g, current_a."""
    real = _building().find(room_name)
    if real is None:
        return {"error": f"No room or machine called '{room_name}'."}
    values = [r.get(metric) for r in _building().history[real]]
    if all(v is None for v in values):
        return {"error": f"'{real}' has no metric called '{metric}'."}
    times = [r["time"] for r in _building().history[real]]
    return {"room": real, "metric": metric, "times": times, "values": values}


@_logged
def turn_off_lights(room_name: str) -> dict:
    """Turn off the lights and fans in a room (simulated smart plug). Only use this when the
    user asks for it or has agreed to it."""
    real = _building().find(room_name)
    if real is None or real in MACHINES:
        return {"error": f"No room called '{room_name}'."}
    reading = dict(_building().latest(real))
    before = reading["power_w"]
    reading["lights_on"] = False
    reading["power_w"] = 30
    _building().history[real].append(reading)
    return {"room": real, "done": True, "power_before_w": before, "power_after_w": 30,
            "note": "Simulated action: no real device was switched."}


@_logged
def send_alert(room_name: str, message: str) -> dict:
    """Send an alert to the staff about a room (simulated, shown on this page)."""
    _building().alerts.append({"room": room_name, "message": message})
    return {"sent": True, "room": room_name, "message": message,
            "note": "Simulated: shown on this page, not sent to a phone."}


TOOLS = [building_overview, list_rooms, read_room, read_machine, check_room, get_history,
         turn_off_lights, send_alert]
