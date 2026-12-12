from sensor import ROOMS, read_room, read_machine


def check_room(r):
    """Look at one room's readings and return a list of alerts."""
    alerts = []
    name = r["room"]

    # ---------- SAFETY MODULE ----------
    if r["temperature_c"] >= 30:
        actions = ["Turn on the AC"]
        if r["person_present"]:
            actions.append("Alert the caretaker")
        alerts.append({
            "module": "Safety",
            "level": "High",
            "message": f"{name} is too hot: {r['temperature_c']}°C.",
            "why": "Comfortable rooms stay around 22–27°C. Above 30°C there is a heat risk.",
            "actions": actions,
        })

    if r["co2_ppm"] >= 1000:
        alerts.append({
            "module": "Safety",
            "level": "Medium",
            "message": f"Air in {name} is stale: CO₂ is {r['co2_ppm']} ppm.",
            "why": "Fresh indoor air is usually under 1000 ppm. High CO₂ makes people tired.",
            "actions": ["Open a window or turn on ventilation"],
        })

    if r["body_warmth_c"] is not None and r["body_warmth_c"] >= 37.5:
        alerts.append({
            "module": "Safety",
            "level": "High",
            "message": f"The person in {name} feels warmer than usual: {r['body_warmth_c']}°C.",
            "why": "This is a wellness reading, not a medical measurement.",
            "actions": ["Suggest water and rest", "Ask staff to confirm with a thermometer"],
        })

    # ---------- ENERGY MODULE ----------
    if r["lights_on"] and not r["person_present"]:
        alerts.append({
            "module": "Energy",
            "level": "Medium" if r["power_w"] >= 500 else "Low",
            "message": f"{name} is empty but the lights are on, using {r['power_w']} W.",
            "why": "No person was detected, so this electricity is wasted.",
            "actions": ["Turn off the lights and fans"],
        })

    return alerts


def check_machine(m):
    """Look at one machine's readings and return a list of alerts."""
    alerts = []
    # ---------- MACHINE HEALTH MODULE ----------
    if m["vibration_g"] > 0.8 or m["current_a"] > 5.5:
        alerts.append({
            "module": "Machine health",
            "level": "High",
            "message": f"{m['machine']} is vibrating {m['vibration_g']} g and drawing {m['current_a']} A.",
            "why": "Its normal is about 0.2–0.5 g and 4–5 A. Extra shaking and power often come before a breakdown.",
            "actions": ["Alert the maintenance team", "Schedule an inspection"],
        })
    return alerts


# Quick test: run this file to see what the agent thinks
if __name__ == "__main__":
    for room in ROOMS:
        r = read_room(room)
        alerts = check_room(r)
        if not alerts:
            print(f"✅ {room}: all normal")
        for a in alerts:
            print(f"⚠️ [{a['module']} · {a['level']}] {a['message']}")
            print(f"   Why: {a['why']}")
            print(f"   Do:  {', '.join(a['actions'])}")

    m = read_machine()
    alerts = check_machine(m)
    if not alerts:
        print(f"✅ {m['machine']}: running normally")
    for a in alerts:
        print(f"⚠️ [{a['module']} · {a['level']}] {a['message']}")
        print(f"   Why: {a['why']}")
        print(f"   Do:  {', '.join(a['actions'])}")