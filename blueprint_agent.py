"""RoomSense AI: the blueprint agent.

1. read_blueprint()   -> Claude looks at a floor-plan picture and returns the room as numbers,
                         plus pros, cons, questions and assumptions.
2. auto_candidates()  -> puts possible sensor spots along every wall automatically.
3. explain_layout()   -> the AI explains the final NSGA-II layout in plain words.

Works with Google Gemini (free tier) or Claude: make_agent() picks whichever key you set.
"""
import base64
import json
import time

import numpy as np

CLAUDE_MODEL = "claude-sonnet-5-5"
GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_BACKUPS = ["gemini-3.6-flash", "gemini-3.5-flash-lite"]   # used if the main one is busy

SYSTEM = """You are a building-sensor planning assistant. You read floor plans (photos of hand
sketches or printed plans) and turn them into numbers for a sensor-placement optimizer.

Coordinates: metres, origin (0, 0) at the TOP-LEFT corner of the drawing as it appears,
x grows to the right, y grows downward. Convert cm to m (268 cm = 2.68).

- areas: places a person cannot stand (bathrooms, toilets, wardrobes, counters, beds only if
  the user says so) as rectangles x1, y1 (top-left) to x2, y2 (bottom-right), with a height in m.
- walls: line segments INSIDE the room that block a radar sensor's view (inner walls, closed
  sliding doors, sides of tall furniture). Do not list the outer walls.
- doors, windows: line segments on walls. outlets: power socket positions if visible.
- pros and cons: from the point of view of placing presence/air-quality sensors in this room.
- questions: anything unclear that the user should confirm.
- assumptions: every number you had to guess. Never pretend a guessed number was written.
Always answer by calling the report_room tool."""

JSON_FORMAT = """Answer with ONE JSON object only, no other text, with these keys:
{"width_m": number, "depth_m": number,
 "areas": [{"name": str, "x1": num, "y1": num, "x2": num, "y2": num, "height": num}],
 "walls": [{"label": str, "x1": num, "y1": num, "x2": num, "y2": num}],
 "doors": [same as walls], "windows": [same as walls],
 "outlets": [{"x": num, "y": num, "note": str}],
 "pros": [str], "cons": [str], "questions": [str], "assumptions": [str]}"""


def _gemini(agent, contents, config=None):
    """Call Gemini. If the model is busy (503/429), wait and retry, then try the backup models."""
    last_error = None
    for model in [GEMINI_MODEL] + GEMINI_BACKUPS:
        for wait in [0, 3, 8]:
            time.sleep(wait)
            try:
                if config is None:
                    return agent["client"].models.generate_content(model=model, contents=contents)
                return agent["client"].models.generate_content(model=model, contents=contents,
                                                               config=config)
            except Exception as e:
                last_error = e
                busy = any(w in str(e) for w in ["503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED",
                                                 "overloaded", "high demand"])
                if not busy:
                    raise
    raise RuntimeError("All Gemini models are busy right now. Please try again in a few minutes. "
                       f"(Last error: {last_error})")


def make_agent(gemini_key=None, claude_key=None):
    """Connect to Gemini if there is a Gemini key, otherwise Claude. None if no key."""
    if gemini_key:
        from google import genai
        return {"provider": "gemini", "client": genai.Client(api_key=gemini_key)}
    if claude_key:
        import anthropic
        return {"provider": "claude", "client": anthropic.Anthropic(api_key=claude_key)}
    return None


def _clean_room(data):
    """Make sure every key exists, so the page never crashes on a missing list."""
    for key in ["areas", "walls", "doors", "windows", "outlets", "pros", "cons",
                "questions", "assumptions"]:
        data.setdefault(key, [])
    data["width_m"] = float(data.get("width_m") or 5)
    data["depth_m"] = float(data.get("depth_m") or 4)
    return data

SEGMENT = {"type": "object", "properties": {
    "label": {"type": "string"}, "x1": {"type": "number"}, "y1": {"type": "number"},
    "x2": {"type": "number"}, "y2": {"type": "number"}},
    "required": ["label", "x1", "y1", "x2", "y2"]}

ROOM_TOOL = {
    "name": "report_room",
    "description": "Report the room layout read from the floor plan.",
    "input_schema": {
        "type": "object",
        "properties": {
            "width_m": {"type": "number"},
            "depth_m": {"type": "number"},
            "areas": {"type": "array", "items": {"type": "object", "properties": {
                "name": {"type": "string"}, "x1": {"type": "number"}, "y1": {"type": "number"},
                "x2": {"type": "number"}, "y2": {"type": "number"}, "height": {"type": "number"}},
                "required": ["name", "x1", "y1", "x2", "y2", "height"]}},
            "walls": {"type": "array", "items": SEGMENT},
            "doors": {"type": "array", "items": SEGMENT},
            "windows": {"type": "array", "items": SEGMENT},
            "outlets": {"type": "array", "items": {"type": "object", "properties": {
                "x": {"type": "number"}, "y": {"type": "number"}, "note": {"type": "string"}},
                "required": ["x", "y"]}},
            "pros": {"type": "array", "items": {"type": "string"}},
            "cons": {"type": "array", "items": {"type": "string"}},
            "questions": {"type": "array", "items": {"type": "string"}},
            "assumptions": {"type": "array", "items": {"type": "string"}},
            "reply": {"type": "string"},
        },
        "required": ["width_m", "depth_m", "areas", "walls", "pros", "cons",
                     "questions", "assumptions"],
    },
}


def read_blueprint(agent, image_bytes, media_type, notes=""):
    """Send the picture to the AI and get the room back as a dictionary."""
    text = "Read this floor plan and report the room."
    if notes.strip():
        text += "\nExtra notes from the user: " + notes.strip()

    if agent["provider"] == "gemini":
        from google.genai import types
        response = _gemini(
            agent,
            [types.Part.from_bytes(data=image_bytes, mime_type=media_type),
             text + "\n\n" + JSON_FORMAT],
            types.GenerateContentConfig(system_instruction=SYSTEM,
                                        response_mime_type="application/json"),
        )
        raw = response.text.strip()
        raw = raw[raw.find("{"): raw.rfind("}") + 1]
        return _clean_room(json.loads(raw))

    image_block = {"type": "image", "source": {
        "type": "base64", "media_type": media_type,
        "data": base64.standard_b64encode(image_bytes).decode("utf-8")}}
    message = agent["client"].messages.create(
        model=CLAUDE_MODEL, max_tokens=4000, system=SYSTEM,
        tools=[ROOM_TOOL], tool_choice={"type": "tool", "name": "report_room"},
        messages=[{"role": "user", "content": [image_block, {"type": "text", "text": text}]}],
    )
    for block in message.content:
        if block.type == "tool_use":
            return _clean_room(dict(block.input))
    raise ValueError("The AI did not return a room description.")


def update_room(agent, image_bytes, media_type, room, message):
    """Chat: the user corrects or adds something, the AI returns the updated room + a reply."""
    current = {k: v for k, v in room.items() if k != "reply"}
    text = (
        "Here is the room as you read it before:\n" + json.dumps(current) + "\n\n"
        "The user says: " + message + "\n\n"
        "Update the room to follow the user's message (they know their room better than the "
        "picture does). Keep everything else the same. Update pros, cons, questions and "
        "assumptions if needed. Put a short, friendly answer to the user in 'reply': say what "
        "you changed, or answer their question."
    )
    if agent["provider"] == "gemini":
        from google.genai import types
        parts = [text + "\n\n" + JSON_FORMAT.replace(
            '"assumptions": [str]}', '"assumptions": [str], "reply": str}')]
        if image_bytes:
            parts.insert(0, types.Part.from_bytes(data=image_bytes, mime_type=media_type))
        response = _gemini(agent, parts,
                           types.GenerateContentConfig(system_instruction=SYSTEM,
                                                       response_mime_type="application/json"))
        raw = response.text.strip()
        raw = raw[raw.find("{"): raw.rfind("}") + 1]
        new = _clean_room(json.loads(raw))
    else:
        content = [{"type": "text", "text": text}]
        if image_bytes:
            content.insert(0, {"type": "image", "source": {
                "type": "base64", "media_type": media_type,
                "data": base64.standard_b64encode(image_bytes).decode("utf-8")}})
        msg = agent["client"].messages.create(
            model=CLAUDE_MODEL, max_tokens=4000, system=SYSTEM,
            tools=[ROOM_TOOL], tool_choice={"type": "tool", "name": "report_room"},
            messages=[{"role": "user", "content": content}])
        new = next((_clean_room(dict(b.input)) for b in msg.content if b.type == "tool_use"), None)
        if new is None:
            raise ValueError("The AI did not return an updated room.")
    reply = new.pop("reply", "") or "Updated the room."
    return new, reply


def auto_candidates(W, H, areas, walls, step=0.5, inset=0.1,
                    sides=("top", "bottom", "left", "right"), inner_walls=None,
                    use_ceiling=False, ceiling_step=1.0):
    """Possible sensor spots.

    Wall spots: every `step` m along the allowed outer walls (sides) and inner walls,
    facing into the room. Ceiling spots: a grid every `ceiling_step` m, looking down.
    inner_walls = list of wall labels that may hold a sensor (None = all).
    """
    raw = []
    for x in np.arange(step / 2, W, step):
        if "top" in sides:
            raw.append((x, inset, 0, 1, "wall"))
        if "bottom" in sides:
            raw.append((x, H - inset, 0, -1, "wall"))
    for y in np.arange(step / 2, H, step):
        if "left" in sides:
            raw.append((inset, y, 1, 0, "wall"))
        if "right" in sides:
            raw.append((W - inset, y, -1, 0, "wall"))
    for w in walls:
        if inner_walls is not None and w.get("label") not in inner_walls:
            continue
        dx, dy = w["x2"] - w["x1"], w["y2"] - w["y1"]
        length = float(np.hypot(dx, dy))
        if length < 1e-6:
            continue
        nx, ny = -dy / length, dx / length          # the wall's two sides
        for t in np.arange(step / 2, length, step):
            px, py = w["x1"] + dx * t / length, w["y1"] + dy * t / length
            raw += [(px + nx * inset, py + ny * inset, nx, ny, "wall"),
                    (px - nx * inset, py - ny * inset, -nx, -ny, "wall")]
    if use_ceiling:
        for x in np.arange(ceiling_step / 2, W, ceiling_step):
            for y in np.arange(ceiling_step / 2, H, ceiling_step):
                raw.append((x, y, 0, 0, "ceiling"))

    spots = []
    for (x, y, fx, fy, kind) in raw:
        inside_room = 0 <= x <= W and 0 <= y <= H
        inside_area = any(a["x1"] <= x <= a["x2"] and a["y1"] <= y <= a["y2"] for a in areas)
        if inside_room and not inside_area:
            prefix = "C" if kind == "ceiling" else "S"
            count = sum(1 for s in spots if s["kind"] == kind) + 1
            spots.append({"name": f"{prefix}{count}", "x": round(float(x), 2),
                          "y": round(float(y), 2), "fx": float(fx), "fy": float(fy),
                          "kind": kind})
    return spots


def explain_layout(agent, room, summary):
    """Ask the AI to explain the final layout in plain words."""
    prompt = (
        "A sensor-placement optimizer (NSGA-II) chose radar positions for this room.\n"
        f"Room: {json.dumps(room)}\n"
        f"Result: {json.dumps(summary)}\n\n"
        "In plain English for a non-expert, in under 200 words: why these positions work, "
        "the main trade-off between fewer sensors and more coverage, where the blind spots "
        "are and whether they matter, and 2 practical tips for installing the sensors. "
        "Do not invent numbers that are not in the result."
    )
    if agent["provider"] == "gemini":
        response = _gemini(agent, prompt)
        return response.text
    message = agent["client"].messages.create(model=CLAUDE_MODEL, max_tokens=800,
                                              messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in message.content if b.type == "text")
