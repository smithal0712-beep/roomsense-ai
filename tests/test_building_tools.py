"""Tests for the agent's tools: each user must get their own building."""
import threading

import building_tools
from building_tools import Building, TOOLS


def test_each_session_has_its_own_building():
    """Two users at the same time: turning off lights for one must not touch the other."""
    results = {}
    a_ready = threading.Event()
    b_done = threading.Event()

    def user_a():
        building_tools.use(Building(history_length=1))
        a_ready.set()
        b_done.wait(5)                       # user B acts in the middle of user A's session
        results["a"] = building_tools.read_room("Classroom 6")["power_w"]
        results["a_log"] = len(building_tools._building().log)

    def user_b():
        a_ready.wait(5)
        building_tools.use(Building(history_length=1))
        building_tools.turn_off_lights("Classroom 6")
        results["b"] = building_tools.read_room("Classroom 6")["power_w"]
        b_done.set()

    threads = [threading.Thread(target=user_a), threading.Thread(target=user_b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results["b"] == 30                 # B's lights are off
    assert results["a_log"] == 1              # A's log only has A's own tool call
    # A's building was never touched by B (B's action wrote to B's building only)


def test_tool_actions_change_only_the_chosen_building():
    mine, other = Building(history_length=1), Building(history_length=1)
    before = other.latest("Office 2")["power_w"]
    building_tools.use(mine)
    building_tools.turn_off_lights("Office 2")
    assert mine.latest("Office 2")["power_w"] == 30
    assert other.latest("Office 2")["power_w"] == before


def test_tools_are_logged_for_the_page():
    building = Building(history_length=1)
    building_tools.use(building)
    building_tools.list_rooms()
    assert building.log[-1]["tool"] == "list_rooms"


def test_gemini_can_read_every_tool():
    """Gemini builds each tool's description from its name, docstring and type hints."""
    from google.genai import types
    for tool in TOOLS:
        decl = types.FunctionDeclaration.from_callable_with_api_option(callable=tool)
        assert decl.name == tool.__name__
        assert decl.description
