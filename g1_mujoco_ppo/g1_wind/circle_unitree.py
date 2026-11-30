"""Run Unitree's pretrained G1 walking policy (unitree_rl_gym) in MuJoCo, walking a circle,
optionally in a ramping side wind with per-part drag drawn as arrows.

Standalone version of unitree_rl_gym/deploy/deploy_mujoco/deploy_mujoco.py that does not
need Isaac Gym / legged_gym installed. The policy controls the 12 leg joints.

By default the 29-DoF G1 is used with its waist and arm joints locked rigidly at a chosen
pose (the policy was trained with a rigid upper body). The torso, head, arms and hands stay
separate bodies, so every part of the robot gets its own shape-based drag.

    python -m g1_wind.circle_unitree                          # 0.5 m/s, 0.5 rad/s -> 1 m radius circle
    python -m g1_wind.circle_unitree --speed 0.6 --turn -0.3  # bigger circle, clockwise
    python -m g1_wind.circle_unitree --wind --arms out        # side wind ramps up until it falls
    python -m g1_wind.circle_unitree --model 12dof            # Unitree's original legs-only model
"""
import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch
import yaml

from g1_wind.wind import WindRamp, beaufort, enable_shape_drag

ROOT = Path(__file__).resolve().parent.parent / "unitree_rl_gym"
CONFIG = ROOT / "deploy" / "deploy_mujoco" / "configs" / "g1.yaml"
G1_DIR = ROOT / "resources" / "robots" / "g1_description"

# Waist (yaw, roll, pitch) + per arm (shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw).
# Right arm mirrors the left (roll and yaw signs flipped).
ARM_POSES = {
    "bent": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],     # same pose as the 12-DoF model's fixed arms
    "down": [0.2, 0.2, 0.0, 1.28, 0.0, 0.0, 0.0],    # relaxed at the sides
    "out":  [0.0, 1.5, 0.0, 1.28, 0.0, 0.0, 0.0],    # held out sideways
    "up":   [-2.8, 0.2, 0.0, 1.28, 0.0, 0.0, 0.0],   # raised overhead
}
ARM_JOINTS = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
MIRROR = [1, -1, -1, 1, -1, 1, -1]
# Leg joint properties used by Unitree's 12-DoF training model (missing from the 29-DoF file).
LEG_JOINT_DEFAULTS = dict(damping=0.001, armature=0.01, frictionloss=0.1)
# Leg motor torque limits (N m), applied as joint actuator-force limits (MuJoCo clamps the applied
# torque; the PD controller's requested torque is not clamped). Unitree's files disagree on hip roll:
#   'training'  = g1_12dof.xml (the model the policy was trained on) = g1_29dof_rev_1_0.xml: hip roll 139
#   'g1_29dof'  = g1_29dof.xml (older hardware revision): hip roll 88
TORQUE_LIMITS = {
    "training": dict(hip_pitch=88, hip_roll=139, hip_yaw=88, knee=139, ankle_pitch=50, ankle_roll=50),
    "g1_29dof": dict(hip_pitch=88, hip_roll=88, hip_yaw=88, knee=139, ankle_pitch=50, ankle_roll=50),
}
LEG_NAMES = [f"{s}_{j}" for s in ("left", "right")
             for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]


def upper_pose(arms):
    """Joint name -> angle for the waist and both arms."""
    pose = {"waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.0}
    for name, l, s in zip(ARM_JOINTS, ARM_POSES[arms], MIRROR):
        pose[f"left_{name}_joint"] = l
        pose[f"right_{name}_joint"] = l * s
    return pose


def lock_joint(spec, joint, angle):
    """Remove a hinge joint, baking `angle` into its body's pose (rotation about the joint anchor)."""
    body = joint.parent
    q_body = np.array(body.quat, dtype=float)
    q_rot = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q_rot, np.array(joint.axis, dtype=float), angle)
    p = np.array(joint.pos, dtype=float)
    rp = np.zeros(3)
    mujoco.mju_rotVecQuat(rp, p, q_rot)
    shift = np.zeros(3)
    mujoco.mju_rotVecQuat(shift, p - rp, q_body)
    q_new = np.zeros(4)
    mujoco.mju_mulQuat(q_new, q_body, q_rot)
    body.pos = np.array(body.pos) + shift
    body.quat = q_new
    spec.delete(joint)


def build_model(model_name, arms="down", waist_pitch=0.0, torque="training"):
    """Compile the chosen G1 with shape-based (ellipsoid) drag on every part.

    29dof: waist and arm joints are locked rigidly at the chosen pose, matching the rigid
    upper body Unitree's leg policy was trained with, while keeping every link a separate
    body so its drag depends on where it actually is.
    torque: a TORQUE_LIMITS key; the leg joints' actuator-force limits are set to it."""
    # Both files already contain a floor and a light.
    xml = "scene.xml" if model_name == "12dof" else "g1_29dof.xml"
    spec = mujoco.MjSpec.from_file(str(G1_DIR / xml))
    if model_name == "29dof":
        pose = upper_pose(arms)
        pose["waist_pitch_joint"] = waist_pitch      # rad; > 0 leans the torso forward
        for act in list(spec.actuators):
            if act.target in pose:
                spec.delete(act)
        for j in list(spec.joints):
            if j.name in pose:
                lock_joint(spec, j, pose[j.name])
            elif j.type == mujoco.mjtJoint.mjJNT_HINGE:
                for k, v in LEG_JOINT_DEFAULTS.items():
                    cur = getattr(j, k)
                    if np.ndim(cur):            # some fields are arrays (e.g. damping); set the linear term
                        cur = np.array(cur, dtype=float)
                        cur[:] = 0.0
                        cur[0] = v
                        v = cur
                    setattr(j, k, v)
    lim = TORQUE_LIMITS[torque]
    for j in spec.joints:
        n = j.name.replace("_joint", "")
        if n in LEG_NAMES:
            t = float(lim[n.split("_", 1)[1]])
            j.actfrcrange = [-t, t]
            j.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
    enable_shape_drag(spec)
    return spec.compile()


def gravity_orientation(q):
    qw, qx, qy, qz = q
    return np.array([2 * (-qz * qx + qw * qy),
                     -2 * (qz * qy + qw * qx),
                     1 - 2 * (qw * qw + qz * qz)])


class UnitreeG1:
    """Unitree's pretrained G1 leg policy. step() advances one physics step (2 ms)."""

    def __init__(self, speed, turn, model="29dof", arms="down", waist_pitch=0.0, torque="training"):
        cfg = yaml.safe_load(CONFIG.read_text())
        self.cfg = cfg
        self.dt, self.decim = cfg["simulation_dt"], cfg["control_decimation"]
        self.kps, self.kds = np.array(cfg["kps"]), np.array(cfg["kds"])
        self.default = np.array(cfg["default_angles"], dtype=np.float32)
        self.n_act = cfg["num_actions"]  # 12 leg joints, first in both models
        self.cmd = np.array([speed, 0.0, turn], dtype=np.float32) * np.array(cfg["cmd_scale"], dtype=np.float32)
        self.m = build_model(model, arms, waist_pitch, torque)
        self.d = mujoco.MjData(self.m)
        self.m.opt.timestep = self.dt
        assert self.m.nu == self.n_act, "expected only the 12 leg actuators"
        self.leg_dofs = np.array([self.m.jnt_dofadr[self.m.actuator_trnid[i, 0]] for i in range(self.n_act)])
        self.torque_limit = np.array([self.m.jnt_actfrcrange[self.m.actuator_trnid[i, 0], 1] for i in range(self.n_act)])
        self.policy = torch.jit.load(str(cfg["policy_path"]).replace("{LEGGED_GYM_ROOT_DIR}", str(ROOT)))
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[2] = 0.793
        mujoco.mj_forward(self.m, self.d)
        self.action = np.zeros(self.n_act, dtype=np.float32)
        self.target = self.default.copy()
        self.obs = np.zeros(self.cfg["num_obs"], dtype=np.float32)
        self.counter = 0

    def fallen(self):
        return self.d.qpos[2] < 0.5

    def applied_torque(self):
        """Leg torques actually applied (after the joint actuator-force limits)."""
        return self.d.qfrc_actuator[self.leg_dofs]

    def requested_torque(self):
        """Leg torques the PD controller asked for (before the limits)."""
        return self.d.actuator_force[:self.n_act]

    def step(self):
        cfg, n, d = self.cfg, self.n_act, self.d
        q, dq = d.qpos[7:7 + n], d.qvel[6:6 + n]
        d.ctrl[:] = (self.target - q) * self.kps - dq * self.kds
        mujoco.mj_step(self.m, d)
        self.counter += 1
        if self.counter % self.decim == 0:
            phase = (self.counter * self.dt) % 0.8 / 0.8
            o = self.obs
            o[:3] = d.qvel[3:6] * cfg["ang_vel_scale"]
            o[3:6] = gravity_orientation(d.qpos[3:7])
            o[6:9] = self.cmd
            o[9:9 + n] = (d.qpos[7:7 + n] - self.default) * cfg["dof_pos_scale"]
            o[9 + n:9 + 2 * n] = d.qvel[6:6 + n] * cfg["dof_vel_scale"]
            o[9 + 2 * n:9 + 3 * n] = self.action
            o[9 + 3 * n:9 + 3 * n + 2] = [np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)]
            with torch.no_grad():
                self.action = self.policy(torch.from_numpy(o).unsqueeze(0)).numpy().squeeze()
            self.target = self.action * cfg["action_scale"] + self.default


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--speed", type=float, default=0.5, help="forward speed (m/s)")
    p.add_argument("--turn", type=float, default=0.5, help="yaw rate (rad/s), >0 = counter-clockwise")
    p.add_argument("--model", choices=["29dof", "12dof"], default="29dof")
    p.add_argument("--arms", choices=list(ARM_POSES), default="down", help="arm pose (29dof only)")
    p.add_argument("--wind", action="store_true", help="ramp up a constant-direction wind until it falls")
    p.add_argument("--wind-dir", type=float, default=90.0, help="direction wind blows toward (deg from +x)")
    p.add_argument("--wind-rate", type=float, default=0.5, help="wind increase (m/s per second)")
    args = p.parse_args()

    g1 = UnitreeG1(args.speed, args.turn, args.model, args.arms)
    wind = WindRamp(g1.m, args.wind_dir, args.wind_rate) if args.wind else None
    pelvis = g1.m.body("pelvis").id
    records, peak = [], 0.0
    if args.turn:
        print(f"Walking a circle of radius {abs(args.speed / args.turn):.2f} m")
    if wind:
        print(f"Drag is computed on {len(wind.parts)} parts")

    with mujoco.viewer.launch_passive(g1.m, g1.d) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = pelvis
        viewer.cam.distance, viewer.cam.elevation = 4.0, -30
        while viewer.is_running():
            t0 = time.time()
            for _ in range(g1.decim):          # one control step per frame (20 ms)
                if wind:
                    wind.update(g1.d.time)
                g1.step()
            if wind:
                forces = wind.part_forces(g1.d)
                wind.draw(viewer, g1.d, pelvis, forces)
                drag = float(forces.sum(0) @ wind.dir)   # current-state total (= MuJoCo's, re-evaluated)
                peak = max(peak, drag)
                groups = wind.group_totals(forces)
                lines = [f"wind  {wind.speed:5.1f} m/s  ({beaufort(wind.speed)})",
                         f"drag  {drag:5.1f} N total"]
                lines += [f"   {k:10s} {v:5.1f} N" for k, v in sorted(groups.items())]
                lines += ["blue = wind, orange = drag per part, red = total", ""]
                lines += [f"fell at {s:.1f} m/s, {f:.0f} N" for s, f in records[-5:]]
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                  "\n".join(lines), None))
                if g1.fallen():
                    records.append((wind.speed, peak))
                    print(f"Fell at wind {wind.speed:.1f} m/s ({beaufort(wind.speed)}), peak drag {peak:.0f} N")
                    g1.reset()
                    wind.reset()
                    peak = 0.0
            viewer.sync()
            time.sleep(max(0.0, g1.dt * g1.decim - (time.time() - t0)))


if __name__ == "__main__":
    main()
