"""The engine is its own package, and the old file names still point to the same code."""
import subprocess
import sys


def test_core_needs_no_streamlit_or_ai():
    """roomsense_core must load on its own: no Streamlit, no Plotly, no Gemini, no Claude."""
    code = ("import sys, roomsense_core; "
            "bad = [m for m in ('streamlit', 'plotly', 'google.genai', 'anthropic') if m in sys.modules]; "
            "print(bad); sys.exit(1 if bad else 0)")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, f"roomsense_core imported: {result.stdout} {result.stderr}"


def test_old_imports_still_work():
    """Pages and myroom.py use the old names; they must be the very same functions."""
    import optimizer
    import room_model
    import blueprint_agent
    import roomsense_core as core
    assert optimizer.nsga2 is core.nsga2
    assert optimizer.line_of_sight is core.line_of_sight
    assert optimizer.coverage_matrix is core.coverage_matrix
    assert room_model.build_cover is core.build_cover
    assert room_model.optimize is core.optimize
    assert blueprint_agent.auto_candidates is core.auto_candidates
