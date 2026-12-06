"""G1 walks to a goal 10-30 m away in strong, gusty wind (MuJoCo Playground / MJX).

Built on Playground's G1 joystick environment (same model, sensors, gait clock and reward helpers).

Task      reach a goal (x, y) 10-30 m from the start (random bearing) to within 0.3 m without falling.
Actions   12 leg joints + waist roll + waist pitch (position targets about the default pose, scale 0.5);
          waist yaw and arms are held at the baseline's arms-down pose.
Wind      rl/wind_mjx.py: the baseline's shielded, calibrated per-part ellipsoid drag applied per body
          every physics step; uniform or log profile; Dryden gusts; drag coefficient randomised.
Actor     ("state")  last 50 control steps of [gyro, gravity, 14 joint angles, 14 joint velocities,
          previous action] (noisy), gait clock, goal relative to the robot (direction, distance).
Critic    ("privileged_state")  actor input + true velocities, height, joint torques, foot contacts,
          foot velocities, wind vector, mean wind, gust / profile flags, drag force, XCoM margin, tilt.
Curriculum (per environment, kept across episodes) mean wind U(0, level), level starts at 5 m/s and
          rises 2.5 m/s when the windy-episode success rate (EMA) exceeds 80%; Dryden gusts in half of
          the windy episodes once level >= gust_level; 20% calm episodes throughout; wind directions
          oversampled from the side and rear, most from the left.
"""
from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import gait
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.g1 import joystick as g1_joystick
from mujoco_playground._src.locomotion.g1 import randomize as g1_randomize

import wind_mjx

PRESERVE = "AutoResetWrapper_preserve_info"
CTRL_JOINTS = [f"{s}_{j}_joint" for s in ("left", "right") for j in
               ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")] + \
              ["waist_roll_joint", "waist_pitch_joint"]
ARMS_DOWN = {"left_shoulder_pitch_joint": 0.2, "right_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": 0.2,
             "right_shoulder_roll_joint": -0.2, "left_elbow_joint": 1.28, "right_elbow_joint": 1.28,
             "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.0}
HIST = 50


def default_config() -> config_dict.ConfigDict:
    c = g1_joystick.default_config()
    c.episode_length = 2000                       # 40 s (v5; was 60 s: too few episodes per env for the curriculum)
    c.push_config.enable = False                  # the wind is the disturbance
    c.task = config_dict.create(goal_min=10.0, goal_max=30.0, goal_radius=0.3, max_speed=0.8,
                                cmd_speed=0.6, yaw_gain=1.5, max_yaw=1.0,   # goal -> velocity command
                                stand_prob=0.15,      # v5: episodes where the goal is the start (hold position)
                                near=1.0)             # v5: within this distance, no minimum forward command
    c.wind = config_dict.create(
        start_level=5.0, level_step=2.5, max_level=30.0, promote=0.8, demote=0.3, ema=0.3,
        promote_on="survival",                   # v5: curriculum on not falling (was goal success: never > 80%)
        segment_steps=500,                       # v7: one curriculum trial per 10 s of windy walking (0 = per episode)
        calm_prob=0.2, gust_level=12.5, gust_prob=0.5, log_prob=0.5, cd_range=[0.7, 1.3],
        fixed_level=0.0,                          # > 0: no curriculum, level fixed (evaluation)
        dir_mix=[0.35, 0.25, 0.15, 0.25],         # uniform, left (+90 +-35), right (-90 +-35), rear (180 +-45)
    )
    c.joystick_compat = True                      # actor input / 29 outputs as Playground's G1 joystick (warm start)
    c.latency_prob = 0.5                          # share of episodes with one control step (20 ms) action delay
    c.lean_per_ms = 0.015                         # allowed torso tilt per m/s of wind (rad)
    c.max_lean = 0.4
    c.xcom_term = -0.8                            # terminate when the XCoM margin drops below (m)
    c.fall_height = 0.45
    c.reward_config.scales = config_dict.create(
        tracking_lin_vel=1.5, tracking_ang_vel=0.75, progress=0.5, reached=2500.0, heading=0.5, upright=-5.0, ang_vel_xy=-0.15, lin_vel_z=-0.5,
        xcom=2.0, feet_air_time=2.0, feet_phase=0.5, feet_slip=-0.5, action_rate=-0.02, torques=-1e-5,
        joint_deviation_hip=-0.15, pose=-0.05, dof_pos_limits=-1.0, collision=-0.1, termination=-100.0,
        stand_still=1.0, feet_short=-0.5,        # v5: hold still in stand episodes; penalise < 60 ms contacts
    )
    c.reward_config.max_foot_height = 0.12
    return c


class G1WindGoal(g1_joystick.Joystick):
    def __init__(self, task: str = "flat_terrain", config: config_dict.ConfigDict = default_config(),
                 config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None):
        super().__init__(task=task, config=config, config_overrides=config_overrides)
        m = self._mj_model
        q = np.array(m.keyframe("knees_bent").qpos)
        for name, v in ARMS_DOWN.items():
            q[m.joint(name).qposadr] = v
        self._init_q = jp.array(q)
        self._default_pose = jp.array(q[7:])
        self._ctrl_idx = jp.array([m.joint(n).qposadr - 7 for n in CTRL_JOINTS]).ravel()
        self._compat = bool(config.joystick_compat)
        self._kf_default = jp.array(np.array(m.keyframe("knees_bent").qpos)[7:])   # Playground's obs reference
        self._nact = m.nu if self._compat else len(CTRL_JOINTS)
        self._frame_dim = 3 + 3 + 3 + 2 * len(CTRL_JOINTS) + self._nact
        self._drag = wind_mjx.DragModel([m.body(b).name for b in range(m.nbody)])
        self._pelvis = m.body("pelvis").id
        self._foot_half = 0.09                     # half foot length along the foot (m)
        self._foot_rad = 0.035                     # half foot width (m)

    @property
    def action_size(self) -> int:
        return self._nact

    # ------------------------------------------------------------------ sampling
    def _sample_episode(self, rng, yaw0):
        cw = self._config.wind
        ks = jax.random.split(rng, 12)
        goal_bearing = yaw0 + jax.random.uniform(ks[0], minval=-jp.pi, maxval=jp.pi)
        goal_dist = jax.random.uniform(ks[1], minval=self._config.task.goal_min, maxval=self._config.task.goal_max)
        goal = goal_dist * jp.array([jp.cos(goal_bearing), jp.sin(goal_bearing)])
        mix = jp.cumsum(jp.array(cw.dir_mix))
        u = jax.random.uniform(ks[2])
        rel = jp.select([u < mix[0], u < mix[1], u < mix[2]],
                        [jax.random.uniform(ks[3], minval=-jp.pi, maxval=jp.pi),
                         jp.pi / 2 + jax.random.uniform(ks[4], minval=-0.61, maxval=0.61),
                         -jp.pi / 2 + jax.random.uniform(ks[5], minval=-0.61, maxval=0.61)],
                        jp.pi + jax.random.uniform(ks[6], minval=-0.79, maxval=0.79))
        wind_from = goal_bearing + rel                       # world direction the wind comes from
        direction = -jp.array([jp.cos(wind_from), jp.sin(wind_from), 0.0])
        stand = jax.random.uniform(jax.random.fold_in(rng, 99)) < self._config.task.stand_prob
        goal = jp.where(stand, jp.zeros(2), goal)
        # round 3 option: standing episodes get wind from the left (+90 +- 35 deg) with gusts on
        left = stand & self._config.task.get("stand_left_gusts", False)
        rel = jp.where(left, jp.pi / 2 + jax.random.uniform(jax.random.fold_in(rng, 98), minval=-0.61, maxval=0.61), rel)
        wind_from = goal_bearing + rel
        direction = -jp.array([jp.cos(wind_from), jp.sin(wind_from), 0.0])
        return dict(goal=goal, wind_dir=direction, wind_rel=rel, stand=stand,
                    wind_u=jax.random.uniform(ks[7]),
                    calm=(jax.random.uniform(ks[8]) < cw.calm_prob) & ~left,
                    gust_u=jp.where(left, 0.0, jax.random.uniform(ks[9])),
                    log_profile=jax.random.uniform(ks[10]) < cw.log_prob,
                    cd_scale=jax.random.uniform(ks[11], minval=cw.cd_range[0], maxval=cw.cd_range[1]))

    def _wind_params(self, info):
        cw = self._config.wind
        level = jp.where(cw.fixed_level > 0, cw.fixed_level, info[PRESERVE]["level"])
        mean = jp.where(info["calm"], 0.0, info["wind_u"] * level)
        gusts = (~info["calm"]) & (level >= cw.gust_level) & (info["gust_u"] < cw.gust_prob)
        return level, mean, gusts

    # ------------------------------------------------------------------ reset
    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, k1, k2, k3, k4, k5 = jax.random.split(rng, 6)
        yaw = jax.random.uniform(k1, minval=-jp.pi, maxval=jp.pi)
        qpos = self._init_q
        qpos = qpos.at[3:7].set(jp.array([jp.cos(yaw / 2), 0.0, 0.0, jp.sin(yaw / 2)]))
        qpos = qpos.at[7:].add(jax.random.uniform(k2, (qpos.shape[0] - 7,), minval=-0.05, maxval=0.05))
        qvel = jp.zeros(self.mjx_model.nv)
        data = mjx_env.make_data(self.mj_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:], impl=self.mjx_model.impl.value,
                                 nconmax=self._config.nconmax, njmax=self._config.njmax)
        data = mjx.forward(self.mjx_model, data)
        gait_freq = jax.random.uniform(k3, minval=1.25, maxval=1.5)
        ep = self._sample_episode(k4, yaw)
        info = {
            "rng": rng, "step": 0,
            "last_act": jp.zeros(self._nact), "last_last_act": jp.zeros(self._nact),
            "motor_targets": qpos[7:], "feet_air_time": jp.zeros(2), "last_contact": jp.zeros(2, dtype=bool),
            "swing_peak": jp.zeros(2), "phase_dt": 2 * jp.pi * self.dt * gait_freq, "phase": jp.array([0.0, jp.pi]),
            "command": jp.ones(3),                         # unused by this task; keeps parent helpers happy
            "home": qpos[0:2], "prev_dist": jp.linalg.norm(ep["goal"]),
            "latency": jax.random.uniform(k5) < self._config.latency_prob,
            "gust_state": jp.zeros(3), "wind_vel": jp.zeros(3), "drag_force": jp.zeros(3),
            "td_count": 0.0, "xcom": jp.array(0.0), "stance_steps": jp.zeros(2), "short_count": 0.0, "seg": 0,
            "hist": jp.zeros((HIST, self._frame_dim)),
            PRESERVE: {"level": jp.array(self._config.wind.start_level), "ema": jp.array(0.5)},
            **ep,
        }
        contact = self._feet_contact(data)
        frame, info = self._frame(data, info)
        info["hist"] = jp.tile(frame, (HIST, 1))
        info["first_frame"] = frame            # the auto-reset returns to this state; history restarts from it
        info["yaw0"] = yaw
        info["first_phase_dt"] = info["phase_dt"]
        obs = self._get_obs(data, info, contact)
        metrics = {f"reward/{k}": jp.zeros(()) for k in self._config.reward_config.scales.keys()}
        for k in ("success", "fall", "timeout", "td_rate", "level", "wind_mean", "dist_left", "gusts", "calm",
                  "td_rate_clean", "chatter", "stand", "stand_ok", "goal_success"):
            metrics[k] = jp.zeros(())
        return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    # ------------------------------------------------------------------ step
    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        info = state.info
        level, mean, gusts = self._wind_params(info)
        applied = jp.where(info["latency"], info["last_act"], action)
        a_ctrl = applied[self._ctrl_idx] if self._compat else applied     # compat: arm / waist-yaw outputs unused
        targets = self._default_pose.at[self._ctrl_idx].add(a_ctrl * self._config.action_scale)
        info["rng"], key = jax.random.split(info["rng"])
        keys = jax.random.split(key, self.n_substeps)

        def substep(carry, k):
            data, gs = carry
            gs, guv = wind_mjx.dryden_step(gs, mean, self.sim_dt, k)
            wv = wind_mjx.wind_velocity(mean, info["wind_dir"], jp.array(guv), gusts)
            xf = self._drag.xfrc(data.xpos, data.xmat, data.xipos, data.cvel, data.subtree_com, wv,
                                 info["log_profile"], data.qpos[3:7], info["cd_scale"])
            data = data.replace(xfrc_applied=xf, ctrl=targets)
            data = mjx.step(self.mjx_model, data)
            return (data, gs), (wv, xf[:, :3].sum(0))

        (data, gstate), (wv, fdrag) = jax.lax.scan(substep, (state.data, info["gust_state"]), keys)
        info["gust_state"], info["wind_vel"], info["drag_force"] = gstate, wv[-1], fdrag[-1]
        info["motor_targets"] = targets

        contact = self._feet_contact(data)
        contact_filt = contact | info["last_contact"]
        first_contact = (info["feet_air_time"] > 0.0) * contact_filt
        info["feet_air_time"] += self.dt
        info["swing_peak"] = jp.maximum(info["swing_peak"], data.site_xpos[self._feet_site_id][..., -1])
        info["td_count"] += jp.sum(first_contact)
        liftoff = info["last_contact"] & ~contact
        short = liftoff & (info["stance_steps"] < 3)            # contact shorter than 60 ms (chatter)
        info["short_count"] += jp.sum(short)
        info["stance_steps"] = jp.where(contact, info["stance_steps"] + 1, 0.0)

        pos = data.qpos[0:2] - info["home"]
        dist = jp.linalg.norm(info["goal"] - pos)
        info["xcom"] = self._xcom_margin(data, contact)
        fell = self._get_termination(data) | (info["xcom"] < self._config.xcom_term)
        reached = (dist < self._config.task.goal_radius) & ~fell & ~info["stand"]
        steps = info.get("steps", jp.zeros(()))
        at_end = steps + 1 >= self._config.episode_length
        stand_ok = info["stand"] & at_end & ~fell               # held position for the whole episode
        success = reached | stand_ok
        timeout = at_end & ~fell & ~reached
        done = fell | reached

        rewards = self._rewards(data, applied, action, info, fell, reached, dist, first_contact, contact, mean)
        rewards["feet_short"] = jp.sum(short).astype(float)
        rewards = {k: v * self._config.reward_config.scales[k] for k, v in rewards.items()}
        reward = sum(rewards.values()) * self.dt
        info["prev_dist"] = dist

        # curriculum (per environment, over windy episodes)
        p = info[PRESERVE]
        ended = done | timeout
        if self._config.wind.segment_steps > 0:
            # v7: a trial = 10 s of windy walking survived (score 1) or a fall (score 0). Per-episode trials gave each
            # of 4096 envs only ~18 trials in 150M steps, far too few for the curriculum to move.
            seg = info["seg"] + 1
            seg_ok = (seg >= self._config.wind.segment_steps) & ~fell
            windy_end = (fell | seg_ok) & ~info["calm"]
            score = (~fell).astype(float)
            info["seg"] = jp.where(fell | seg_ok | ended, 0, seg)
        else:
            windy_end = ended & ~info["calm"]
            score = jp.where(self._config.wind.promote_on == "survival", (~fell).astype(float), success.astype(float))
        ema =jp.where(windy_end, (1 - self._config.wind.ema) * p["ema"] + self._config.wind.ema * score, p["ema"])
        up = windy_end & (ema > self._config.wind.promote)
        down = windy_end & (ema < self._config.wind.demote) & (p["level"] > self._config.wind.start_level)
        new_level = jp.clip(p["level"] + self._config.wind.level_step * (up.astype(float) - down.astype(float)),
                            self._config.wind.start_level, self._config.wind.max_level)
        ema = jp.where(up | down, 0.5, ema)
        info[PRESERVE] = {"level": new_level, "ema": ema}

        ep_time = (steps + 1) * self.dt
        for k, v in rewards.items():
            state.metrics[f"reward/{k}"] = v
        f = ended.astype(float)
        state.metrics.update(success=success.astype(float), fall=fell.astype(float), timeout=timeout.astype(float),
                             td_rate=f * info["td_count"] / ep_time, level=f * level, wind_mean=f * mean,
                             dist_left=f * dist, gusts=f * gusts, calm=f * info["calm"],
                             td_rate_clean=f * (info["td_count"] - info["short_count"]) / ep_time,
                             chatter=f * info["short_count"] / jp.maximum(info["td_count"], 1.0),
                             stand=f * info["stand"], stand_ok=stand_ok.astype(float),
                             goal_success=reached.astype(float))

        # gait clock, action history
        phase_tp1 = info["phase"] + info["phase_dt"]
        info["phase"] = jp.fmod(phase_tp1 + jp.pi, 2 * jp.pi) - jp.pi
        info["last_last_act"] = info["last_act"]
        info["last_act"] = action
        info["feet_air_time"] *= ~contact
        info["last_contact"] = contact
        info["swing_peak"] *= ~contact
        info["step"] += 1
        frame, info = self._frame(data, info)
        info["hist"] = jp.concatenate([info["hist"][1:], frame[None]], 0)
        obs = self._get_obs(data, info, contact)
        info = self._new_episode_where(info, ended)
        return state.replace(data=data, obs=obs, reward=reward, done=done.astype(reward.dtype), info=info)

    def _new_episode_where(self, info, ended):
        """Start a new episode in info where it ended. The auto-reset wrapper (default mode) resets only data
        and obs to the cached first state and keeps info, so goal, wind, latency, counters and history are
        re-initialised here; the curriculum level and the episode metrics carry over."""
        info["rng"], k1, k2 = jax.random.split(info["rng"], 3)
        ep = self._sample_episode(k1, info["yaw0"])
        w = lambda new, old: jp.where(ended, new, old)  # noqa: E731
        for k, v in ep.items():
            info[k] = w(v, info[k])
        info["latency"] = w(jax.random.uniform(k2) < self._config.latency_prob, info["latency"])
        info["prev_dist"] = w(jp.linalg.norm(ep["goal"]), info["prev_dist"])
        info["hist"] = w(jp.tile(info["first_frame"], (HIST, 1)), info["hist"])
        info["phase"] = w(jp.array([0.0, jp.pi]), info["phase"])
        for k in ("last_act", "last_last_act", "feet_air_time", "swing_peak", "gust_state", "wind_vel", "drag_force"):
            info[k] = w(jp.zeros_like(info[k]), info[k])
        info["last_contact"] = w(jp.zeros_like(info["last_contact"]), info["last_contact"])
        info["td_count"] = w(0.0, info["td_count"])
        info["short_count"] = w(0.0, info["short_count"])
        info["stance_steps"] = w(jp.zeros(2), info["stance_steps"])
        info["xcom"] = w(0.0, info["xcom"])
        return info

    # ------------------------------------------------------------------ pieces
    def _feet_contact(self, data):
        return jp.array([data.sensordata[self._mj_model.sensor_adr[s]] > 0 for s in self._feet_floor_found_sensor])

    def _get_termination(self, data):
        low = data.qpos[2] < self._config.fall_height
        tipped = self.get_gravity(data, "torso")[-1] < 0.5          # torso tilted more than 60 deg
        return super()._get_termination(data) | low | tipped

    def _noise(self, info, x, scale):
        info["rng"], k = jax.random.split(info["rng"])
        return x + (2 * jax.random.uniform(k, x.shape) - 1) * self._config.noise_config.level * scale

    def _frame(self, data, info):
        sc = self._config.noise_config.scales
        gyro = self._noise(info, self.get_gyro(data, "pelvis"), sc.gyro)
        grav = self._noise(info, data.site_xmat[self._pelvis_imu_site_id].T @ jp.array([0, 0, -1.0]), sc.gravity)
        q = self._noise(info, data.qpos[7:][self._ctrl_idx] - self._default_pose[self._ctrl_idx], sc.joint_pos)
        qd = self._noise(info, data.qvel[6:][self._ctrl_idx], sc.joint_vel)
        lv = self._noise(info, self.get_local_linvel(data, "pelvis"), sc.linvel)   # velocity estimate
        return jp.concatenate([lv, gyro, grav, q, qd, info["last_act"]]), info

    def _heading(self, data):
        w, x, y, z = data.qpos[3:7]
        return jp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def _to_heading(self, data, v):
        yaw = self._heading(data)
        c, s = jp.cos(yaw), jp.sin(yaw)
        return jp.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])

    def _goal_obs(self, data, info):
        rel = self._to_heading(data, info["goal"] - (data.qpos[0:2] - info["home"]))
        d = jp.linalg.norm(rel)
        return jp.concatenate([rel / jp.maximum(d, 1.0), jp.array([jp.minimum(d, 10.0) / 10.0])])

    def _goal_cmd(self, data, info):
        """Velocity command toward the goal: forward speed (slower when the goal is to the side / behind or
        close), no sideways command, yaw rate proportional to the bearing."""
        t = self._config.task
        rel = self._to_heading(data, info["goal"] - (data.qpos[0:2] - info["home"]))
        d = jp.linalg.norm(rel)
        b = jp.arctan2(rel[1], rel[0])
        # always walk (at least half speed) while turning toward the goal: a zero forward command when the
        # goal is to the side let a policy that never turns earn full tracking reward by standing (run v2)
        vx = t.cmd_speed * jp.clip(d, 0.0, 1.0) * (0.5 + 0.5 * jp.maximum(jp.cos(b), 0.0))
        # v5: near the goal, no minimum forward speed (turn in place instead of circling it)
        vx = jp.where(d < t.near, t.cmd_speed * jp.clip(d, 0.0, 1.0) * jp.maximum(jp.cos(b), 0.0), vx)
        cmd = jp.array([vx, 0.0, jp.clip(t.yaw_gain * b, -t.max_yaw, t.max_yaw)])
        return jp.where(info["stand"], jp.zeros(3), cmd)               # v5: hold position

    def _get_obs(self, data, info, contact):
        phase = jp.concatenate([jp.cos(info["phase"]), jp.sin(info["phase"])])
        full = jp.concatenate([info["hist"].ravel(), phase, self._goal_obs(data, info), self._goal_cmd(data, info)])
        if self._compat:
            sc = self._config.noise_config.scales
            state = jp.concatenate([      # exactly Playground's G1 joystick "state" (103), goal -> command
                self._noise(info, self.get_local_linvel(data, "pelvis"), sc.linvel),
                self._noise(info, self.get_gyro(data, "pelvis"), sc.gyro),
                self._noise(info, data.site_xmat[self._pelvis_imu_site_id].T @ jp.array([0, 0, -1.0]), sc.gravity),
                self._goal_cmd(data, info),
                self._noise(info, data.qpos[7:], sc.joint_pos) - self._kf_default,
                self._noise(info, data.qvel[6:], sc.joint_vel),
                info["last_act"], phase])
        else:
            state = full
        level, mean, gusts = self._wind_params(info)
        wv = info["wind_vel"]
        tilt = jp.arccos(jp.clip(self.get_gravity(data, "torso")[-1], -1.0, 1.0))
        priv = jp.concatenate([
            full, self.get_local_linvel(data, "pelvis"), self.get_global_angvel(data, "pelvis"),
            jp.array([data.qpos[2]]), data.actuator_force / 100.0, contact.astype(float),
            data.sensordata[self._foot_linvel_sensor_adr].ravel(), info["feet_air_time"],
            self._to_heading(data, wv), jp.array([wv[2], mean / 10.0, gusts, info["log_profile"], info["cd_scale"]]),
            self._to_heading(data, info["drag_force"]) / 100.0, jp.array([info["drag_force"][2] / 100.0]),
            jp.array([info["xcom"], tilt, level / 30.0]),
        ])
        return {"state": state, "privileged_state": priv}

    def _xcom_margin(self, data, contact):
        """Signed distance (m) from the extrapolated centre of mass to the support region: the convex hull of
        the feet in contact (each foot a segment of half length 0.09 m, radius 0.035 m); both feet when airborne."""
        m = self.mjx_model.body_mass
        r = self._pelvis
        v = data.cvel[:, 3:] + jp.cross(data.cvel[:, :3], data.xipos - data.subtree_com[r])
        com, vcom = data.subtree_com[r], (m[:, None] * v).sum(0) / m.sum()
        xcom = com[:2] + vcom[:2] / jp.sqrt(9.81 / jp.maximum(com[2], 0.05))
        p = data.site_xpos[self._feet_site_id][:, :2]
        ax = data.site_xmat[self._feet_site_id][:, :2, 0]
        ax = ax / jp.maximum(jp.linalg.norm(ax, axis=1, keepdims=True), 1e-6)
        heel, toe = p - self._foot_half * ax, p + self._foot_half * ax
        use = jp.where(jp.any(contact), contact, jp.array([True, True]))
        # polygon: left heel, left toe, right toe, right heel (a foot not in contact collapses onto the other)
        lh = jp.where(use[0], heel[0], heel[1])
        lt = jp.where(use[0], toe[0], toe[1])
        rt = jp.where(use[1], toe[1], toe[0])
        rh = jp.where(use[1], heel[1], heel[0])
        poly = jp.stack([lh, lt, rt, rh])
        a, b = poly, jp.roll(poly, -1, axis=0)
        e = b - a
        t = jp.clip(jp.sum((xcom - a) * e, 1) / jp.maximum(jp.sum(e * e, 1), 1e-9), 0.0, 1.0)
        dist = jp.min(jp.linalg.norm(xcom - (a + t[:, None] * e), axis=1))
        cr = e[:, 0] * (xcom - a)[:, 1] - e[:, 1] * (xcom - a)[:, 0]
        inside = jp.all(cr >= -1e-9) | jp.all(cr <= 1e-9)
        return jp.where(inside, dist, -dist) + self._foot_rad

    def _rewards(self, data, applied, action, info, fell, success, dist, first_contact, contact, mean):
        vprog = (info["prev_dist"] - dist) / self.dt
        progress = jp.clip(vprog, -self._config.task.max_speed, self._config.task.max_speed)
        rel = self._to_heading(data, info["goal"] - (data.qpos[0:2] - info["home"]))
        bearing = jp.arctan2(rel[1], rel[0])
        heading = jp.exp(-jp.square(bearing) / 0.25) * (dist > 0.5)
        up = self.get_gravity(data, "torso")[-1]
        tilt = jp.arccos(jp.clip(up, -1.0, 1.0))
        allowed = jp.clip(self._config.lean_per_ms * jp.linalg.norm(info["wind_vel"][:2]), 0.0, self._config.max_lean)
        feet_vel = data.sensordata[self._foot_linvel_sensor_adr]
        slip = jp.sum(jp.sum(jp.square(feet_vel[..., :2]), -1) * contact)
        slip_all = jp.sum(jp.square(feet_vel))
        # v5: in stand episodes with a safe XCoM margin, gait rewards off and stand-still reward on; when pushed
        # (XCoM margin < 0) the gait rewards come back so the policy may step
        gait_on = jp.where(info["stand"] & (info["xcom"] >= 0.0), 0.0, 1.0)
        qpos = data.qpos[7:]
        tau = data.actuator_force[self._ctrl_idx]
        cmd = self._goal_cmd(data, info)
        lv = self.get_local_linvel(data, "pelvis")
        sig = self._config.reward_config.tracking_sigma
        return {
            "tracking_lin_vel": jp.exp(-jp.sum(jp.square(cmd[:2] - lv[:2])) / sig),
            "tracking_ang_vel": jp.exp(-jp.square(cmd[2] - self.get_gyro(data, "pelvis")[2]) / sig),
            "progress": progress,
            "reached": success.astype(float),
            "heading": heading,
            "upright": jp.square(jp.maximum(tilt - allowed, 0.0)),
            "ang_vel_xy": self._cost_ang_vel_xy(self.get_global_angvel(data, "torso")),
            "lin_vel_z": jp.square(self.get_global_linvel(data, "pelvis")[2]),
            "xcom": jp.clip(info["xcom"], -0.5, 0.1),
            "feet_air_time": gait_on * self._reward_feet_air_time(info["feet_air_time"], first_contact,
                                                                  info["command"]),
            "feet_phase": gait_on * self._reward_feet_phase(data, info["phase"],
                                                            self._config.reward_config.max_foot_height,
                                                            info["command"]),
            "stand_still": (1.0 - gait_on) * jp.all(contact) * jp.exp(-slip_all / 0.02),
            "feet_slip": slip,
            "action_rate": jp.sum(jp.square(action - info["last_act"])),
            "torques": jp.sum(jp.square(tau)),
            "joint_deviation_hip": jp.sum(jp.abs(qpos[self._hip_indices] - self._default_pose[self._hip_indices])),
            "pose": jp.sum(jp.square(qpos - self._default_pose)),
            "dof_pos_limits": self._cost_joint_pos_limits(qpos),
            "collision": self._cost_collision(data).astype(float),
            "termination": fell.astype(float),
        }


def domain_randomize_requested(model: mjx.Model, rng: jax.Array):
    """Only the randomisation in the project plan (v6): floor/foot friction U(0.4, 1.0), link masses x U(0.9, 1.1),
    torso mass +- 1 kg, motor strength (kp) x U(0.85, 1.15). Drag coefficient (+-30%), sensor noise and latency are
    randomised inside the environment. Playground's extra joint friction-loss (x0.5-2), armature and default-pose
    jitter are left out: they doubled the fall rate of the warm-started walker (rl/dr_check.py, 2026-12-03)."""
    @jax.vmap
    def rand(k):
        k1, k2, k3, k4 = jax.random.split(k, 4)
        friction = jax.random.uniform(k1, minval=0.4, maxval=1.0)
        pair_friction = model.pair_friction.at[0:2, 0:2].set(friction)
        body_mass = model.body_mass * jax.random.uniform(k2, (model.nbody,), minval=0.9, maxval=1.1)
        body_mass = body_mass.at[g1_randomize.TORSO_BODY_ID].add(jax.random.uniform(k3, minval=-1.0, maxval=1.0))
        s = jax.random.uniform(k4, (model.nu,), minval=0.85, maxval=1.15)
        gain = model.actuator_gainprm.at[:, 0].multiply(s)
        bias = model.actuator_biasprm.at[:, 1].multiply(s)
        return pair_friction, body_mass, gain, bias

    pair_friction, body_mass, gain, bias = rand(rng)
    in_axes = jax.tree_util.tree_map(lambda x: None, model)
    in_axes = in_axes.tree_replace({"pair_friction": 0, "body_mass": 0, "actuator_gainprm": 0, "actuator_biasprm": 0})
    model = model.tree_replace({"pair_friction": pair_friction, "body_mass": body_mass, "actuator_gainprm": gain,
                                "actuator_biasprm": bias})
    return model, in_axes


def domain_randomize(model: mjx.Model, rng: jax.Array):
    """Playground's G1 randomisation (floor friction 0.4-1.0, joint friction, armature, link masses +-10%,
    torso mass +-1 kg, default-pose jitter) plus motor strength: every actuator's kp x U(0.85, 1.15)."""
    model, in_axes = g1_randomize.domain_randomize(model, rng)
    keys = jax.vmap(lambda k: jax.random.fold_in(k, 17))(rng)
    s = jax.vmap(lambda k: jax.random.uniform(k, (model.nu,), minval=0.85, maxval=1.15))(keys)
    gain = jp.broadcast_to(model.actuator_gainprm, (s.shape[0],) + model.actuator_gainprm.shape)
    bias = jp.broadcast_to(model.actuator_biasprm, (s.shape[0],) + model.actuator_biasprm.shape)
    gain = gain.at[:, :, 0].multiply(s)
    bias = bias.at[:, :, 1].multiply(s)
    in_axes = in_axes.tree_replace({"actuator_gainprm": 0, "actuator_biasprm": 0})
    model = model.tree_replace({"actuator_gainprm": gain, "actuator_biasprm": bias})
    return model, in_axes
