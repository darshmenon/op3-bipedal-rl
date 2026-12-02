"""Classical open-loop-plus-gyro walking controller for OP3, usable as an imitation-learning teacher (simulation).

Python port of the trajectory generator, leg inverse kinematics and gyro balance feedback of ROBOTIS'
`op3_walking_module` and `op3_kinematics_dynamics` (Copyright 2017 ROBOTIS CO., LTD., Apache License 2.0,
https://github.com/ROBOTIS-GIT/ROBOTIS-OP3). Changes from the original: runs at the environment's control step instead
of 8 ms, takes the gait time from the caller (no state machine), maps a velocity command to step amplitudes with a
gain, and ramps in from a standing stance.

The environment's own default pose tilts the feet about 17 deg against the torso and topples at zero action, so the
robot is placed in the teacher's stance (`TeacherPolicy.reset_to_stance`) before walking.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import mujoco
import numpy as np

THIGH_M, CALF_M, ANKLE_M = 0.11015, 0.11, 0.0305
HIP_PITCH_X_M = 0.0001
LEG_M = THIGH_M + CALF_M + ANKLE_M
# joint axis signs (sum of the axis vector), order: hip yaw, hip roll, hip pitch, knee, ankle pitch, ankle roll
LEFT_DIR = np.array([-1.0, -1.0, 1.0, 1.0, -1.0, 1.0])
RIGHT_DIR = np.array([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0])


@dataclass
class WalkParams:
    """Defaults are ROBOTIS' config/param.yaml (m, s, rad)."""
    x_offset: float = -0.02
    y_offset: float = 0.015
    z_offset: float = 0.035
    hip_pitch_offset: float = math.radians(7.0)
    period: float = 0.6
    dsp_ratio: float = 0.2
    step_fb_ratio: float = 0.28
    foot_height: float = 0.06
    y_swap: float = 0.028
    z_swap: float = 0.006
    pelvis_offset: float = math.radians(0.5)
    arm_swing_gain: float = 0.2
    balance_hip_roll: float = 0.35
    balance_knee: float = 0.3
    balance_ankle_roll: float = 0.7
    balance_ankle_pitch: float = 0.9
    # additions for use in simulation
    balance_sign: float = 1.0          # 0 turns gyro feedback off
    tilt_gain: float = 0.0             # >0 adds torso tilt angle (rad x gain) to the gyro rate before balance feedback; 0 = off
    x_gain: float = 1.0                # multiplies the open-loop step length derived from the commanded speed
    yaw_gain: float = 1.0
    ramp_s: float = 0.6                # blend from the standing stance into the gait


def _rot(axis: int, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    r = np.eye(3)
    r[i, i] = r[j, j] = c
    r[i, j], r[j, i] = -s, s
    return r


def leg_ik(x: float, y: float, z: float, roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0) -> np.ndarray:
    """Sole pose relative to the hip -> six leg angles before the per-leg axis signs. ValueError if out of reach."""
    r06 = _rot(2, yaw) @ _rot(1, pitch) @ _rot(0, roll)
    p06 = np.array([x, y, z]) + ANKLE_M * r06[:, 2]
    q = np.zeros(6)
    p60 = -r06.T @ p06
    q[5] = math.atan2(p60[1], p60[2])
    r05 = r06 @ _rot(0, -q[5])
    q[0] = math.atan2(-r05[0, 1], r05[1, 1])
    p36 = p06 - _rot(2, q[0]) @ np.array([HIP_PITCH_X_M, 0.0, 0.0])
    reach = float(np.linalg.norm(p36))
    cos_knee = (THIGH_M ** 2 + CALF_M ** 2 - reach ** 2) / (2 * THIGH_M * CALF_M)
    if not -1.0 <= cos_knee <= 1.0:
        raise ValueError(f"foot target out of reach ({reach:.3f} m)")
    q[3] = math.pi - math.acos(cos_knee)
    alpha = math.asin(THIGH_M * math.sin(math.pi - q[3]) / reach)
    p63 = -r06.T @ p36
    q[4] = -math.atan2(p63[0], math.copysign(math.hypot(p63[1], p63[2]), p63[2])) - alpha
    r13 = _rot(2, -q[0]) @ r05 @ _rot(1, -(q[4] + q[3]))
    q[1] = math.atan2(r13[2, 1], r13[1, 1])
    q[2] = math.atan2(r13[0, 2], r13[0, 0])
    return q


def _wsin(t: float, period: float, shift: float, mag: float, mag_shift: float = 0.0) -> float:
    return mag * math.sin(2 * math.pi / period * t - shift) + mag_shift


class WalkingTeacher:
    """Joint targets as a function of gait time, command and gyro. Stateless apart from the parameters."""

    def __init__(self, params: WalkParams | None = None):
        self.p = params or WalkParams()

    def amplitudes(self, vx: float, wz: float) -> tuple[float, float]:
        """Step amplitudes for a velocity command: x covers 4 A per period, yaw 2 angle per period."""
        return self.p.x_gain * vx * self.p.period / 4.0, self.p.yaw_gain * wz * self.p.period / 2.0

    def leg_angles(self, t: float, x_amp: float, angle_amp: float) -> tuple[np.ndarray, np.ndarray]:
        """(left, right) leg joint angles at gait time t in [0, period). The left foot swings first."""
        p = self.p
        T = p.period
        t = t % T
        ssp = 1.0 - p.dsp_ratio
        move_T, z_T = T * ssp, T * ssp / 2
        l0, l1 = (1 - ssp) * T / 4, (1 + ssp) * T / 4
        r0, r1 = (3 - ssp) * T / 4, (3 + ssp) * T / 4
        a_amp = angle_amp / 2
        z_amp = p.foot_height / 2
        half = math.pi / 2

        swap = (_wsin(t, T / 2, math.pi, x_amp * p.step_fb_ratio),
                _wsin(t, T, 0.0, p.y_swap),
                _wsin(t, T / 2, 1.5 * math.pi, p.z_swap, p.z_swap))

        # x and yaw of the two feet are mirror images; their time is held outside the swing windows
        if t <= l0:
            tm, base, extra = l0, l0, 0.0
        elif t <= l1:
            tm, base, extra = t, l0, 0.0
        elif t <= r0:
            tm, base, extra = l1, l0, 0.0
        elif t <= r1:
            tm, base, extra = t, r0, math.pi
        else:
            tm, base, extra = r1, r0, math.pi
        shift = half + 2 * math.pi / move_T * base + extra
        lx = _wsin(tm, move_T, shift, x_amp)
        lyaw = _wsin(tm, move_T, shift, a_amp, abs(a_amp))
        rx, ryaw = -lx, _wsin(tm, move_T, shift, -a_amp, -abs(a_amp))

        def lift(start: float, end: float) -> float:
            tz = min(max(t, start), end)
            return _wsin(tz, z_T, half + 2 * math.pi / z_T * start, z_amp, z_amp / 2)

        lz, rz = lift(l0, l1), lift(r0, r1)

        swing = p.pelvis_offset * 0.35
        pel_l = pel_r = 0.0
        if l0 < t <= l1:
            s = half + 2 * math.pi / z_T * l0
            pel_l = _wsin(t, z_T, s, swing / 2, swing / 2)
            pel_r = _wsin(t, z_T, s, -p.pelvis_offset / 2, -p.pelvis_offset / 2)
        elif r0 < t <= r1:
            s = half + 2 * math.pi / z_T * r0
            pel_l = _wsin(t, z_T, s, p.pelvis_offset / 2, p.pelvis_offset / 2)
            pel_r = _wsin(t, z_T, s, -swing / 2, -swing / 2)

        legs = []
        for side, x, z, yaw, pel, sign in ((+1, lx, lz, lyaw, pel_l, LEFT_DIR), (-1, rx, rz, ryaw, pel_r, RIGHT_DIR)):
            q = leg_ik(swap[0] + x + p.x_offset, swap[1] + side * p.y_offset / 2,
                       swap[2] + z + p.z_offset - LEG_M, 0.0, 0.0, yaw) * sign
            q[1] += sign[1] * pel
            q[2] -= sign[2] * p.hip_pitch_offset
            legs.append(q)
        return legs[0], legs[1]

    def balance(self, gyro_x: float, gyro_y: float) -> tuple[np.ndarray, np.ndarray]:
        """(left, right) corrections from the body roll and pitch rates (rad/s)."""
        p = self.p
        err_roll, err_pitch = -gyro_x * p.balance_sign, -gyro_y * p.balance_sign
        out = []
        for sign in (LEFT_DIR, RIGHT_DIR):
            b = np.zeros(6)
            b[1] = sign[1] * 0.05 * err_roll * p.balance_hip_roll
            b[3] = -sign[3] * 0.05 * err_pitch * p.balance_knee
            b[4] = -sign[4] * 0.05 * err_pitch * p.balance_ankle_pitch
            b[5] = -sign[5] * 0.05 * err_roll * p.balance_ankle_roll
            out.append(b)
        return out[0], out[1]

    def targets(self, t: float, vx: float, wz: float, gyro_x: float = 0.0, gyro_y: float = 0.0) -> np.ndarray:
        """20 joint targets in the environment's joint order (legs L, R, then arms L, R, then head)."""
        x_amp, angle_amp = self.amplitudes(vx, wz)
        left, right = self.leg_angles(t, x_amp, angle_amp)
        bl, br = self.balance(gyro_x, gyro_y)
        q = np.zeros(20)
        q[0:6], q[6:12] = left + bl, right + br
        swing = _wsin(t % self.p.period, self.p.period, 1.5 * math.pi, x_amp * self.p.arm_swing_gain * 1000)
        # shoulder pitch: rest -5 / +5 deg (the two joint axes are opposite), both swinging by the same joint angle
        q[12] = math.radians(-5.0 + swing)
        q[15] = math.radians(5.0 + swing)
        return q


    def stance(self) -> np.ndarray:
        """Joint targets for standing still: no steps, no sway, both feet flat."""
        still = replace(self.p, y_swap=0.0, z_swap=0.0, foot_height=0.0, pelvis_offset=0.0, balance_sign=0.0)
        return WalkingTeacher(still).targets(0.0, 0.0, 0.0)


class TeacherPolicy:
    """Drives OP3MujocoVecEnv (built with gait_clock=True, gait_freq_hz=1/period): env state -> actions.

    The left foot swings while the clock's sine is negative, matching the environment's clock reward.
    """

    def __init__(self, env, params: WalkParams | None = None):
        from op3_rl.mujoco_env import _ACTION_SCALE
        self.env, self.teacher, self.scale = env, WalkingTeacher(params), _ACTION_SCALE
        if not env.gait_clock or abs(env.gait_freq_hz * self.teacher.p.period - 1.0) > 1e-6:
            raise ValueError("the environment needs gait_clock=True and gait_freq_hz = 1 / period")
        self._gyro = np.zeros((env.num_envs, 2))
        self._stance = self.teacher.stance()

    def reset_to_stance(self, i: int = 0):
        """`place_in_stance`, then return the new observations."""
        self.place_in_stance(i)
        return self.env.get_observations()

    def place_in_stance(self, i: int = 0) -> None:
        """Place env i standing in the teacher's stance with the feet just above the floor, at the start of a gait
        period."""
        env, m, d = self.env, self.env.model, self.env.datas[i]
        noise = np.random.uniform(-env.reset_noise_scale, env.reset_noise_scale, size=len(self._stance))
        d.qpos[env._joint_qpos_adr] = self._stance + noise
        d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        d.qvel[:] = 0.0
        d.ctrl[env._actuator_ids] = self._stance
        mujoco.mj_forward(m, d)
        corners = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        lowest = min((d.geom_xpos[g] + (corners * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min()
                     for g in range(m.ngeom) if m.geom_bodyid[g] in env._feet_body_ids and m.geom_contype[g])
        d.qpos[2] -= lowest - 0.001
        mujoco.mj_forward(m, d)
        env._phase[i] = 0.5          # gait time 0: both feet down
        self._gyro[i] = 0.0

    def actions(self) -> np.ndarray:
        env, T = self.env, self.teacher.p.period
        out = np.zeros((env.num_envs, 20))
        for i in range(env.num_envs):
            step = int(env.episode_length_buf[i])
            rate = env.datas[i].qvel[3:5]
            self._gyro[i] = rate if step == 0 else 0.4 * rate + 0.6 * self._gyro[i]   # ROBOTIS' low-pass
            vx, _, wz = env.commands[i].tolist()
            t = ((env._phase[i] + 0.5) % 1.0) * T
            feedback = self._gyro[i]
            if self.teacher.p.tilt_gain:
                down = self.env._quat_rotate_inverse(env.datas[i].qpos[3:7], np.array([0.0, 0.0, -1.0]))
                feedback = feedback + self.teacher.p.tilt_gain * np.array([-down[1], down[0]])   # roll, pitch angle
            q = self.teacher.targets(t, vx, wz, *feedback)
            blend = min(1.0, step * env.dt / self.teacher.p.ramp_s) if self.teacher.p.ramp_s else 1.0
            target = self._stance + blend * (q - self._stance)
            out[i] = (target - env._default_pos) / self.scale
        return out
