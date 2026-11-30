"""Watch the classical walking controller, or a policy copied from it, in the MuJoCo viewer (simulation).

Usage: view_walking_teacher.py [--vx 0.15] [--wz 0.0] [--policy CHECKPOINT] [--seconds 120]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco.viewer
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import eval_walking_teacher as ev  # noqa: E402
from op3_rl.mujoco_env import OP3MujocoVecEnv  # noqa: E402
from op3_rl.walking_teacher import TeacherPolicy, WalkParams  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vx", type=float, default=0.15, help="forward command (m/s)")
    ap.add_argument("--wz", type=float, default=0.0, help="turn command (rad/s)")
    ap.add_argument("--policy", help="show this checkpoint instead of the controller")
    ap.add_argument("--seconds", type=float, default=120.0)
    args = ap.parse_args()
    torch.set_num_threads(1)
    params = WalkParams(x_gain=0.8, ramp_s=0.0)
    env = OP3MujocoVecEnv(num_envs=1, device="cpu", lin_vel_x_range=(args.vx, args.vx), ang_vel_z_range=(args.wz, args.wz),
                          gait_clock=True, gait_freq_hz=1.0 / params.period)
    env.reset()
    teacher = TeacherPolicy(env, params)
    student = ev.load_policy(args.policy) if args.policy else None
    obs = teacher.reset_to_stance()
    d = env.datas[0]
    with mujoco.viewer.launch_passive(env.model, d) as viewer:
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 1.4, -15, 120
        end = time.time() + args.seconds
        while viewer.is_running() and time.time() < end:
            start = time.time()
            with viewer.lock(), torch.inference_mode():
                action = torch.from_numpy(teacher.actions()).float() if student is None else student(obs)
                obs, _, done, _ = env.step(action)
                if done[0]:                     # fell or 20 s episode over: stand up again
                    obs = teacher.reset_to_stance()
                viewer.cam.lookat[:] = d.qpos[0], d.qpos[1], 0.2
            viewer.sync()
            time.sleep(max(0.0, env.dt - (time.time() - start)))


if __name__ == "__main__":
    main()
