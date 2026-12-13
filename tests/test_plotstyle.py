from analysis import plotstyle as ps


def test_tint_endpoints_and_phase_colors():
    assert ps.tint("#2a78d6", 0) == "#2a78d6"
    assert ps.tint("#2a78d6", 1) == "#ffffff"
    full, tail = ps.phase_colors("SparseSpec")
    assert full == ps.ARM["SparseSpec"] and tail != full


def test_arm_colors_follow_a_convention():
    # A's figures (rq3_speedup.py, train_curves.py) use these; every shared figure must match.
    assert ps.ARM["vLLM"] == "#2a78d6" and ps.ARM["SparseSpec"] == "#eb6834"
