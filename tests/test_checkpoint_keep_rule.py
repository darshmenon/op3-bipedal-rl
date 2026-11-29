import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from checkpoint_keep_rule import summarize, failures

CMDS = [(0.15, 0.0), (-0.15, 0.0), (0.15, 0.2)]


def runs(**change):
    out = []
    for x, yaw in CMDS:
        for _ in range(5):
            r = dict(cmd_x=x, cmd_yaw=yaw, seconds=19.0, fell=False, speed_mps=x, net_distance_m=abs(x) * 19,
                     heading_change_deg=float(np.degrees(yaw * 19)), load_imbalance=0.05, ground_left=0.4, ground_right=0.4)
            r.update(change)
            out.append(r)
    return out


OLD = summarize(runs(load_imbalance=0.6, ground_left=0.18, ground_right=0.75))


def reasons(**change):
    return " | ".join(failures(summarize(runs(**change)), OLD))


def test_good_walk_is_kept():
    assert reasons() == ""


def test_circling_robot_is_rejected_despite_speed_and_balance():
    why = reasons(net_distance_m=0.3, heading_change_deg=1200.0)
    assert "travels" in why and "heading error" in why


def test_opposite_spins_do_not_cancel():
    rs = runs()
    for k, r in enumerate(rs):
        r["heading_change_deg"] += 300.0 if k % 2 else -300.0
    assert "heading error" in " ".join(failures(summarize(rs), OLD))


def test_standing_robot_is_rejected():
    assert "travels" in reasons(speed_mps=0.0, net_distance_m=0.0)


def test_lopsided_robot_is_rejected():
    why = reasons(load_imbalance=0.58, ground_left=0.18, ground_right=0.75)
    assert "even" in why and "imbalance" in why


def test_more_falls_is_rejected():
    assert "falls" in reasons(fell=True)


def test_ignoring_a_turn_command_is_rejected():
    rs = runs()
    for r in rs:
        r["heading_change_deg"] = 0.0
    assert any("yaw=+0.20: heading error" in w for w in failures(summarize(rs), OLD))


def test_overshooting_speed_is_rejected():
    assert "speed error" in reasons(speed_mps=0.22) or "speed error" in reasons(speed_mps=-0.22)


def test_a_bad_old_checkpoint_does_not_loosen_the_heading_limit():
    old = summarize(runs(heading_change_deg=500.0, load_imbalance=0.6))
    assert any("heading error" in w for w in failures(summarize(runs(heading_change_deg=200.0)), old))
