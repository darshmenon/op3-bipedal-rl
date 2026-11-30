"""Score the classical walking controller (op3_rl/walking_teacher.py), or a policy copied from it, in MuJoCo
(simulation). Every run starts standing in the teacher's stance.

Usage: eval_walking_teacher.py [--seeds 1000] [--set x_gain=1.5 --set balance_sign=0] [--policy CHECKPOINT]
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from checkpoint_keep_rule import summarize  # noqa: E402
from diagnose_foot_asymmetry import summarize_gait  # noqa: E402
from op3_rl.mujoco_env import OP3MujocoVecEnv  # noqa: E402
from op3_rl.walking_teacher import TeacherPolicy, WalkParams  # noqa: E402

COMMANDS = [(0.1, 0.0), (0.15, 0.0), (0.2, 0.0), (-0.1, 0.0), (-0.15, 0.0), (0.15, 0.2), (0.15, -0.2)]
STEPS, WARMUP = 1000, 50


def load_policy(path):
    """A 74-input checkpoint (rsl_rl "model_state_dict") -> function from observations to mean actions."""
    from op3_rl.walking_distill import make_network
    net = make_network()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"])
    net.eval()
    return lambda obs: net.act_inference(obs)


def rollout(params: WalkParams, cmd_x: float, cmd_yaw: float, seed: int, steps: int = STEPS, student=None,
            push_interval_s: float | None = None) -> dict:
    np.random.seed(seed)
    env = OP3MujocoVecEnv(num_envs=1, device="cpu", lin_vel_x_range=(cmd_x, cmd_x), ang_vel_z_range=(cmd_yaw, cmd_yaw),
                          gait_clock=True, gait_freq_hz=1.0 / params.period, push_interval_s=push_interval_s)
    env.reset()
    policy = TeacherPolicy(env, params)
    obs = policy.reset_to_stance()
    d = env.datas[0]
    left, right, speed, xy, yaw = [], [], [], [], []
    fell, survived = False, steps
    for step in range(steps):
        with torch.inference_mode():
            action = torch.from_numpy(policy.actions()).float() if student is None else student(obs)
        obs, _, done, extras = env.step(action)
        if done[0]:
            fell, survived = not bool(extras["time_outs"][0]), step + 1
            break
        a, b = (env._foot_contact_force(d, i) for i in env._feet_body_ids)
        left.append(a); right.append(b)
        speed.append(env._quat_rotate_inverse(d.qpos[3:7], d.qvel[0:3])[0]); xy.append(d.qpos[:2].copy())
        w, x, y, z = d.qpos[3:7]
        yaw.append(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    if not left:
        left, right, speed = [0.0], [0.0], [0.0]
    k = WARMUP if len(left) > WARMUP + 1 else 0
    r = summarize_gait(left[k:], right[k:], speed[k:], cmd_x, fell, xy=xy[k:], yaw=yaw[k:], dt=env.dt)
    r.setdefault("net_distance_m", 0.0)
    r.setdefault("heading_change_deg", 0.0)
    r.update(cmd_x=cmd_x, cmd_yaw=cmd_yaw, fell=fell, seconds=env.dt * (len(left[k:]) - 1), survived_s=survived * env.dt)
    return r


def verdict(s: dict) -> list[str]:
    """Reasons the teacher fails the bar written before the first run (empty = pass)."""
    why = []
    falls = sum(v["falls"] for v in s.values())
    if falls:
        why.append(f"{falls} falls")
    for (x, w), v in s.items():
        if w == 0 and v["travel"] < 0.5:
            why.append(f"x={x:+.2f}: travels {v['travel']:.2f} of commanded")
        limit = 45 if w == 0 else 90
        if v["heading_err"] > limit:
            why.append(f"x={x:+.2f} yaw={w:+.2f}: heading error {v['heading_err']:.0f} deg > {limit}")
    even, n = sum(v["even"] for v in s.values()), sum(v["n"] for v in s.values())
    if even < 17 / 21 * n:
        why.append(f"only {even}/{n} runs even")
    return why


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123])
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="override a WalkParams field")
    ap.add_argument("--pushes", action="store_true", help="random 10-30 N, 0.1 s pushes on the torso about every 4 s")
    ap.add_argument("--policy", help="score this checkpoint instead of the controller")
    args = ap.parse_args()
    torch.set_num_threads(1)
    over = {}
    for item in args.set:
        name, sep, value = item.partition("=")
        try:
            if not sep:
                raise ValueError
            over[name] = float(value)
        except ValueError:
            ap.error(f"--set expects NAME=NUMBER, got {item!r}")
    unknown = set(over) - {f.name for f in fields(WalkParams)}
    if unknown:
        ap.error(f"unknown parameter(s): {sorted(unknown)}")
    params = WalkParams(**over)
    if args.policy and not Path(args.policy).is_file():
        ap.error(f"policy checkpoint not found: {args.policy}")
    student = load_policy(args.policy) if args.policy else None
    runs = [rollout(params, x, w, s, student=student, push_interval_s=4.0 if args.pushes else None) for x, w in COMMANDS for s in args.seeds]
    summary = summarize(runs)
    who = ("with pushes: " if args.pushes else "") + args.policy if args.policy else f"teacher, parameters: {over or 'ROBOTIS defaults'}"
    print(f"{who}; seeds {args.seeds}")
    print("| x | yaw | falls | upright s | speed m/s | travel | heading err | imbalance | even |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (x, w), v in summary.items():
        rs = [r for r in runs if (r["cmd_x"], r["cmd_yaw"]) == (x, w)]
        travel = "-" if v["travel"] is None else f"{v['travel']:.2f}"
        print(f"| {x:+.2f} | {w:+.2f} | {v['falls']}/{v['n']} | {np.mean([r['survived_s'] for r in rs]):.1f} | "
              f"{np.mean([r['speed_mps'] for r in rs]):+.3f} | {travel} | {v['heading_err']:.0f} | {v['imbalance']:.3f} | {v['even']}/{v['n']} |")
    why = verdict(summary)
    print("PASS" if not why else "FAIL: " + "; ".join(why))
    return 0 if not why else 1


if __name__ == "__main__":
    sys.exit(main())
