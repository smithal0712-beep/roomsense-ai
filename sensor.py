import random
from datetime import datetime

ROOMS = ["Room 4 (Care home)", "Classroom 6", "Office 2"]


def read_room(name):
    """Pretend to read all the sensors in one room."""
    data = {
        "room": name,
        "time": datetime.now().strftime("%H:%M:%S"),
        "temperature_c": round(random.uniform(22, 27), 1),
        "humidity_pct": random.randint(40, 60),
        "co2_ppm": random.randint(450, 900),
        "pm25": random.randint(5, 25),
        "person_present": random.random() < 0.6,
        "lights_on": random.random() < 0.7,
    }
    data["power_w"] = random.randint(150, 400) if data["lights_on"] else random.randint(20, 60)
    data["body_warmth_c"] = round(random.uniform(36.1, 36.9), 1) if data["person_present"] else None

    # Sometimes create a problem, so the AI agent has something to find
    chance = random.random()
    if chance < 0.15:  # Safety problem: room too hot, stale air
        data["temperature_c"] = round(random.uniform(30, 33), 1)
        data["co2_ppm"] = random.randint(1200, 1600)
        if data["person_present"]:
            data["body_warmth_c"] = round(random.uniform(37.6, 38.1), 1)
    elif chance < 0.30:  # Energy problem: empty room, lights on
        data["person_present"] = False
        data["body_warmth_c"] = None
        data["lights_on"] = True
        data["power_w"] = random.randint(600, 900)

    return data


def read_machine(name="Pump 2"):
    """Pretend to read the vibration and current sensors on a machine."""
    data = {
        "machine": name,
        "time": datetime.now().strftime("%H:%M:%S"),
        "vibration_g": round(random.uniform(0.2, 0.5), 2),
        "current_a": round(random.uniform(4.0, 5.0), 2),
    }
    if random.random() < 0.15:  # Machine problem: shaking and pulling extra power
        data["vibration_g"] = round(random.uniform(0.9, 1.4), 2)
        data["current_a"] = round(random.uniform(6.0, 7.0), 2)
    return data


# Quick test: run this file to see one round of fake readings
if __name__ == "__main__":
    for room in ROOMS:
        print(read_room(room))
    print(read_machine())