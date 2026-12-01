"""One report for a walking policy (or the classical controller): the pass bar without and with pushes, plus how smooth
the leg joint motion is. Simulation only. Exit code 0 when the no-push bar passes.

Usage: gait_report.py [--policy CHECKPOINT] [--seeds 7 42 123] [--no_pushes] [--csv_dir DIR]

--csv_dir also writes the recorded leg joint trajectories (t, 12 joints) as CSV, which `trajlens analyze` can read.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import eval_walking_teacher as ev  # noqa: E402
from checkpoint_keep_rule import summarize  # noqa: E402
from op3_rl import mujoco_env as me  # noqa: E402
from op3_rl.walking_teacher import TeacherPolicy, WalkParams  # noqa: E402


def smoothness(t: np.ndarray, q: np.ndarray) -> dict:
    """Peak speed, acceleration and jerk over all joints for samples q (steps, joints) at times t."""
    v = np.gradient(q, t, axis=0)
    a = np.gradient(v, t, axis=0)
    j = np.gradient(a, t, axis=0)
    return {"max_speed": float(np.abs(v).max()), "max_acc": float(np.abs(a).max()), "max_jerk": float(np.abs(j).max()),
            "rms_jerk": float(np.sqrt((j ** 2).mean()))}


def record_legs(student, cmd_x: float = 0.15, seed: int = 7, steps: int = 500):
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = me.OP3MujocoVecEnv(num_envs=1, device="cpu", lin_vel_x_range=(cmd_x, cmd_x), ang_vel_z_range=(0.0, 0.0),
                             gait_clock=True, gait_freq_hz=1.0 / 0.6)
    env.reset()
    teacher = TeacherPolicy(env, WalkParams(x_gain=0.8, ramp_s=0.0))
    obs = teacher.reset_to_stance(0)
    data = env.datas[0]
    adr = [env.model.joint(n).qposadr[0] for n in me._LEG_JOINTS]
    rows = []
    for k in range(steps):
        action = torch.from_numpy(teacher.actions()).float() if student is None else student(obs)
        obs, _, done, _ = env.step(action)
        if done[0]:
            break
        rows.append([(k + 1) * env.dt] + [data.qpos[i] for i in adr])
    return np.array(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", help="checkpoint to report on; default is the classical controller")
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123])
    ap.add_argument("--no_pushes", action="store_true", help="skip the pushed runs")
    ap.add_argument("--csv_dir", help="write the recorded leg joint trajectory here")
    args = ap.parse_args()
    if args.policy and not Path(args.policy).is_file():
        ap.error(f"policy checkpoint not found: {args.policy}")
    torch.set_num_threads(1)
    params = WalkParams(x_gain=0.8, ramp_s=0.0) if args.policy else WalkParams()
    student = ev.load_policy(args.policy) if args.policy else None
    print(f"# Gait report: {args.policy or 'classical controller'} (simulation), seeds {args.seeds}\n")
    code = 0
    for push in ([None] if args.no_pushes else [None, 4.0]):
        runs = [ev.rollout(params, x, w, s, student=student, push_interval_s=push) for x, w in ev.COMMANDS for s in args.seeds]
        summary = summarize(runs)
        falls = sum(v["falls"] for v in summary.values())
        total = sum(v["n"] for v in summary.values())
        even = sum(v["even"] for v in summary.values())
        why = ev.verdict(summary)
        label = "with pushes (10-30 N, about every 4 s)" if push else "no pushes"
        print(f"## {label}: falls {falls}/{total}, even {even}/{total}, bar {'PASS' if not why else 'FAIL'}")
        for item in why:
            print(f"- {item}")
        print()
        if push is None and why:
            code = 1
    traj = record_legs(student)
    stats = smoothness(traj[:, 0], traj[:, 1:])
    print("## Leg joint smoothness (10 s straight walk, command 0.15, seed 7)")
    print(f"max speed {stats['max_speed']:.2f} rad/s, max acceleration {stats['max_acc']:.1f} rad/s^2, "
          f"max jerk {stats['max_jerk']:.0f} rad/s^3, rms jerk {stats['rms_jerk']:.0f} rad/s^3")
    if args.csv_dir:
        out = Path(args.csv_dir)
        out.mkdir(parents=True, exist_ok=True)
        name = Path(args.policy).stem if args.policy else "teacher"
        np.savetxt(out / f"{name}.csv", traj, delimiter=",", header="t," + ",".join(me._LEG_JOINTS), comments="")
        print(f"trajectory written to {out / (name + '.csv')}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
