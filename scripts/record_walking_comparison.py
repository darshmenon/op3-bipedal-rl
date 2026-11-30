"""Record one policy, or several side by side, walking to an MP4, off screen (simulation). Needs ffmpeg.

Each panel is `LABEL=SOURCE`, SOURCE being "teacher" or a checkpoint file. Every segment starts from standing: the
teacher and 74-input policies from the teacher's stance, 72-input PPO checkpoints from the environment's own reset.

Usage: record_walking_comparison.py --out walk.mp4 "Classical=teacher" "Old PPO=checkpoints/op3_walk_mujoco_best.pt"
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from op3_rl.mujoco_env import OP3MujocoVecEnv  # noqa: E402
from op3_rl.walking_teacher import TeacherPolicy, WalkParams  # noqa: E402

SEGMENTS = [("forward 0.15 m/s", 0.15, 0.0), ("backward 0.15 m/s", -0.15, 0.0), ("turning 0.2 rad/s", 0.15, 0.2)]
WIDTH, HEIGHT, FPS = 480, 360, 50


def make_panel(source: str, vx: float, wz: float, seed: int):
    """-> (env, function that advances one control step and returns True when the robot fell)."""
    from rsl_rl.modules import ActorCritic
    np.random.seed(seed)
    sd = None if source == "teacher" else torch.load(source, map_location="cpu", weights_only=False)["model_state_dict"]
    inputs = 74 if sd is None else sd["actor.0.weight"].shape[1]
    params = WalkParams(x_gain=0.8, ramp_s=0.0)
    env = OP3MujocoVecEnv(num_envs=1, device="cpu", lin_vel_x_range=(vx, vx), ang_vel_z_range=(wz, wz),
                          gait_clock=inputs == 74, gait_freq_hz=1.0 / params.period if inputs == 74 else 1.25)
    obs, _ = env.reset()
    teacher = TeacherPolicy(env, params) if inputs == 74 else None
    if teacher:
        obs = teacher.reset_to_stance()
    net = None
    if sd is not None:
        with contextlib.redirect_stdout(io.StringIO()):
            net = ActorCritic(obs, {"policy": ["policy"], "critic": ["policy"]}, 20, actor_obs_normalization=True,
                              critic_obs_normalization=True, actor_hidden_dims=[128] * 3,
                              critic_hidden_dims=[128] * 3, activation="elu")
        net.load_state_dict(sd)
        net.eval()
    state = {"obs": obs}

    def step() -> bool:
        with torch.inference_mode():
            action = torch.from_numpy(teacher.actions()).float() if net is None else net.act_inference(state["obs"])
            state["obs"], _, done, extras = env.step(action)
        return bool(done[0]) and not bool(extras["time_outs"][0])

    return env, step


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("panels", nargs="+", metavar="LABEL=SOURCE")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=8.0, help="length of each segment")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no_labels", action="store_true", help="leave the text bar off the video")
    args = ap.parse_args()
    torch.set_num_threads(1)
    panels = [p.split("=", 1) for p in args.panels]
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    size = f"{WIDTH * len(panels)}x{HEIGHT}"
    video = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size,
                              "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                              args.out], stdin=subprocess.PIPE)
    renderer = None
    for title, vx, wz in SEGMENTS:
        runs = [make_panel(source, vx, wz, args.seed) for _, source in panels]
        if renderer is None:
            renderer = mujoco.Renderer(runs[0][0].model, height=HEIGHT, width=WIDTH)
        fallen = [None] * len(runs)     # last frame of a robot that fell, kept on screen
        for _ in range(int(args.seconds * FPS)):
            images = []
            for k, (env, step) in enumerate(runs):
                if fallen[k] is None:
                    fell = step()
                    d = env.datas[0]
                    cam = mujoco.MjvCamera()
                    cam.lookat[:] = d.qpos[0], d.qpos[1], 0.18
                    cam.distance, cam.azimuth, cam.elevation = 1.1, 120, -15
                    renderer.update_scene(d, camera=cam)
                    img = Image.fromarray(renderer.render())
                    if not args.no_labels:
                        draw = ImageDraw.Draw(img)
                        draw.rectangle([(0, 0), (WIDTH, 44)], fill=(0, 0, 0))
                        draw.text((8, 3), panels[k][0] + ("  (fell)" if fell else ""), fill=(255, 255, 255), font=font)
                        draw.text((8, 23), title, fill=(200, 200, 200), font=font)
                    images.append(np.asarray(img))
                    if fell:            # the env has already reset: freeze this frame
                        fallen[k] = images[-1]
                else:
                    images.append(fallen[k])
            video.stdin.write(np.concatenate(images, axis=1).tobytes())
        print("recorded", title, flush=True)
    video.stdin.close()
    if video.wait():
        sys.exit("ffmpeg failed")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
