"""A standing or lopsided robot must not read as symmetric."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from diagnose_foot_asymmetry import summarize_gait  # noqa: E402


def _alternating():
    left = np.tile(np.r_[np.full(20, 30.0), np.zeros(20)], 10)
    return left, 30.0 - left


def test_alternating_walk_is_symmetric():
    left, right = _alternating()
    r = summarize_gait(left, right, np.full(400, 0.15), 0.15, fell=False)
    assert r["verdict"] == "walking, symmetric"
    assert r["load_imbalance"] == 0.0
    assert r["ground_left"] == r["ground_right"] == 0.5


def test_standing_robot_is_not_called_symmetric():
    r = summarize_gait(np.full(400, 15.0), np.full(400, 15.0), np.zeros(400), 0.15, fell=False)
    assert r["verdict"] == "not walking: symmetry not judged"


def test_one_leg_doing_the_work_is_lopsided():
    r = summarize_gait(np.full(400, 6.0), np.full(400, 24.0), np.full(400, 0.15), 0.15, fell=False)
    assert r["verdict"] == "walking, lopsided"
    assert abs(r["load_imbalance"] - 0.6) < 1e-9


def test_uneven_ground_time_is_lopsided_even_with_equal_loads():
    left = np.full(400, 15.0)
    right = np.tile([30.0, 0.0], 200)
    r = summarize_gait(left, right, np.full(400, 0.15), 0.15, fell=False)
    assert r["verdict"] == "walking, lopsided"


def test_walking_backward_on_command_counts_as_walking():
    left, right = _alternating()
    assert summarize_gait(left, right, np.full(400, -0.15), -0.15, fell=False)["verdict"] == "walking, symmetric"
    assert summarize_gait(left, right, np.full(400, 0.15), -0.15, fell=False)["verdict"].startswith("not walking")


def test_fallen_robot_is_not_judged():
    left, right = _alternating()
    assert summarize_gait(left, right, np.full(400, 0.15), 0.15, fell=True)["verdict"].startswith("fell")
