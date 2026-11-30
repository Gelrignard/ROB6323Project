"""Gymnasium RL environment for the Unitree G1 humanoid (29 DoF) in MuJoCo.

Task: follow a velocity command (forward speed + turning rate) while staying
upright, optionally while being pushed by random wind gusts on the torso.
Forward speed v with turning rate w traces a circle of radius v / w.

Action:  29 values in [-1, 1] -> joint position targets = default pose + ACTION_SCALE * a
         (the model uses MuJoCo position actuators, i.e. built-in PD control).
Obs:     projected gravity, base lin/ang velocity (body frame), joint pos offsets,
         joint velocities, previous action, [speed cmd, turn cmd] (98 dims total).
"""
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

SCENE_XML = Path(__file__).resolve().parent.parent / "menagerie" / "unitree_g1" / "scene.xml"

ACTION_SCALE = 0.25      # rad offset per unit action
FRAME_SKIP = 10          # 0.002 s physics step * 10 = 50 Hz control
MAX_STEPS = 1000         # 20 s episodes
MIN_HEIGHT, MAX_HEIGHT = 0.5, 1.2
SPEED_RANGE = (0.0, 0.8)   # m/s, sampled per episode when randomize_commands=True
TURN_RANGE = (-0.8, 0.8)   # rad/s


class G1WalkEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, target_speed=0.5, target_turn=0.0, wind_max=0.0,
                 randomize_commands=False, render_mode=None, xml_path=SCENE_XML):
        """
        target_speed:       commanded forward velocity (m/s).
        target_turn:        commanded yaw rate (rad/s); >0 turns left. Circle radius = speed / turn.
        wind_max:           max horizontal wind force on the torso in newtons (0 disables wind).
        randomize_commands: sample a new (speed, turn) command each episode (use for training).
        """
        # Shape-based (ellipsoid) drag on every part; only active when air density > 0 (wind).
        from g1_wind.wind import enable_shape_drag
        self.model = enable_shape_drag(mujoco.MjSpec.from_file(str(xml_path))).compile()
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self._renderer = None

        self.target_speed = target_speed
        self.target_turn = target_turn
        self.wind_max = wind_max
        self.randomize_commands = randomize_commands

        key = self.model.key("stand").id
        self.init_qpos = self.model.key_qpos[key].copy()
        self.default_ctrl = self.model.key_ctrl[key].copy()
        self.nu = self.model.nu
        self.torso_id = self.model.body("torso_link").id
        self.foot_ids = [self.model.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
        self.floor_id = self.model.geom("floor").id
        self.ctrl_low, self.ctrl_high = self.model.actuator_ctrlrange.T

        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.nu,), dtype=np.float32)
        obs_dim = 3 + 3 + 3 + self.nu + self.nu + self.nu + 2
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

        self.last_action = np.zeros(self.nu)
        self.feet_air_time = np.zeros(2)
        self.wind = np.zeros(3)
        self.steps = 0

    # ------------------------------------------------------------------ helpers
    def _base_rot(self):
        R = np.empty(9)
        mujoco.mju_quat2Mat(R, self.data.qpos[3:7])
        return R.reshape(3, 3)  # body -> world

    def _feet_contact(self):
        contact = np.zeros(2, dtype=bool)
        for c in self.data.contact[: self.data.ncon]:
            if self.floor_id not in (c.geom1, c.geom2):
                continue
            other = c.geom2 if c.geom1 == self.floor_id else c.geom1
            body = self.model.geom_bodyid[other]
            for i, fid in enumerate(self.foot_ids):
                if body == fid:
                    contact[i] = True
        return contact

    def _get_obs(self):
        R = self._base_rot()
        proj_gravity = R.T @ np.array([0.0, 0.0, -1.0])
        lin_vel = R.T @ self.data.qvel[0:3]   # freejoint linear vel is in world frame
        ang_vel = self.data.qvel[3:6]         # freejoint angular vel is in body frame
        joint_pos = self.data.qpos[7:] - self.init_qpos[7:]
        joint_vel = self.data.qvel[6:] * 0.05
        return np.concatenate([
            proj_gravity, lin_vel, ang_vel * 0.25, joint_pos, joint_vel,
            self.last_action, [self.target_speed, self.target_turn],
        ]).astype(np.float32)

    def _update_wind(self):
        if self.wind_max <= 0:
            return
        # Slowly varying wind with occasional gusts.
        self.wind[:2] += self.np_random.normal(0, 0.05 * self.wind_max, 2)
        if self.np_random.random() < 0.01:
            self.wind[:2] += self.np_random.normal(0, 0.5 * self.wind_max, 2)
        norm = np.linalg.norm(self.wind[:2])
        if norm > self.wind_max:
            self.wind[:2] *= self.wind_max / norm
        self.data.xfrc_applied[self.torso_id, :3] = self.wind

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        qpos = self.init_qpos.copy()
        qpos[7:] += self.np_random.uniform(-0.05, 0.05, self.nu)
        self.data.qpos[:] = qpos
        self.data.qvel[:] = self.np_random.uniform(-0.05, 0.05, self.model.nv)
        self.data.ctrl[:] = self.default_ctrl
        mujoco.mj_forward(self.model, self.data)

        if self.randomize_commands:
            self.target_speed = self.np_random.uniform(*SPEED_RANGE)
            self.target_turn = self.np_random.uniform(*TURN_RANGE)
            if self.np_random.random() < 0.1:   # sometimes practise standing still
                self.target_speed = self.target_turn = 0.0

        self.last_action[:] = 0
        self.feet_air_time[:] = 0
        self.steps = 0
        self.wind[:] = 0
        if self.wind_max > 0:
            angle = self.np_random.uniform(0, 2 * np.pi)
            mag = self.np_random.uniform(0, self.wind_max)
            self.wind[:2] = mag * np.array([np.cos(angle), np.sin(angle)])
        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        ctrl = self.default_ctrl + ACTION_SCALE * action
        self.data.ctrl[:] = np.clip(ctrl, self.ctrl_low, self.ctrl_high)
        self._update_wind()
        mujoco.mj_step(self.model, self.data, nstep=FRAME_SKIP)
        self.steps += 1
        dt = self.model.opt.timestep * FRAME_SKIP

        R = self._base_rot()
        lin_vel = R.T @ self.data.qvel[0:3]
        ang_vel = self.data.qvel[3:6]
        height = self.data.qpos[2]
        upright = R[2, 2]  # z-axis of body · world z

        # Feet air time: reward taking proper steps instead of shuffling/vibrating.
        contact = self._feet_contact()
        first_contact = (self.feet_air_time > 0) & contact
        self.feet_air_time += dt
        moving = abs(self.target_speed) + abs(self.target_turn) > 0.1
        r_air = np.sum((self.feet_air_time - 0.3) * first_contact) if moving else 0.0
        self.feet_air_time[contact] = 0.0

        r_track_lin = np.exp(-((lin_vel[0] - self.target_speed) ** 2 + lin_vel[1] ** 2) / 0.25)
        r_track_yaw = np.exp(-((ang_vel[2] - self.target_turn) ** 2) / 0.25)
        r_vertical = -0.5 * lin_vel[2] ** 2 - 0.05 * np.sum(ang_vel[:2] ** 2)
        r_upright = 0.5 * upright
        r_action_rate = -0.01 * np.sum((action - self.last_action) ** 2)
        r_torque = -1e-5 * np.sum(self.data.actuator_force ** 2)
        reward = (1.0 + 1.5 * r_track_lin + 1.0 * r_track_yaw + 1.0 * r_air + r_vertical
                  + r_upright + r_action_rate + r_torque)

        self.last_action = action.copy()
        terminated = bool(height < MIN_HEIGHT or height > MAX_HEIGHT or upright < 0.5)
        if terminated:
            reward -= 10.0
        truncated = self.steps >= MAX_STEPS
        info = {"forward_vel": lin_vel[0], "yaw_rate": ang_vel[2], "height": height,
                "wind": self.wind[:2].copy()}
        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = self.model.body("pelvis").id
        cam.distance, cam.elevation, cam.azimuth = 3.0, -15, 140
        self._renderer.update_scene(self.data, cam)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


gym.register(id="G1Walk-v0", entry_point=G1WalkEnv)
