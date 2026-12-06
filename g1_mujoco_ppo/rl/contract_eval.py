"""Evaluate a wind-goal PPO checkpoint with the benchmark contract (docs/benchmark_contract.md), in MJX.

    python rl/contract_eval.py <checkpoint_dir> --out <new_dir> [--seeds 5] [--max-time 900]

Cases: task {walk: constant command --walk-speed (default 0.6 m/s) straight, stand: zero command} x condition {steady, Dryden gusts} x
wind-from {0, 90, 180, -90} deg relative to the initial heading x seeds. UNASSISTED: the command is constant (no
heading, path or goal re-targeting); the policy sees only its normal inputs.
Wind: uniform (no height profile), nominal drag (cd_scale 1), no latency, nominal model (no domain randomisation).
Schedule: 2 s calm, then levels of 0.5 m/s, 1 s linear ramp, hold 8 s (steady) or 20 s (gusts), until the fall.
Fall (contract): pelvis height < 0.45 m or pelvis up-axis . world-up < 0.5. The training-only terminations
(XCoM, self-contact) are disabled, so the robot runs until a real fall.
Outputs (in --out, a new folder):
  results.csv        one row per run: fall speed (level target), time, last survived level, F/mg and overturning
                     moment (about the ground under the CoM, perpendicular to the wind) averaged over the last
                     survived hold, touchdowns/s
  summary.csv        mean +- SD over seeds per case
  falls/*.npz        the last 10 s before each fall in experiments/failure_analysis log format (with leg contacts)
  videos/*.mp4       last 20 s of walk/steady seed 0 for each direction
"""
import argparse
import csv
import json
from collections import deque
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
from brax.training import networks as brax_networks
from brax.training.agents.ppo import checkpoint as ppo_ckpt

import g1_wind_goal as wg
import wind_mjx

brax_networks.KERNEL_INITIALIZER.setdefault(None, None)
LEGS = [f"{s}_{j}_joint" for s in ("left", "right") for j in
        ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
DIRS = [0, 90, 180, -90]


class EvalEnv(wg.G1WindGoal):
    def _goal_cmd(self, data, info):
        return info.get("cmd_fixed", jp.zeros(3))      # absent only inside reset (overwritten right after)

    def _get_termination(self, data):          # only numerical failure; the evaluator decides falls
        return jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()


def mean_wind(t, hold):
    u = t - 2.0
    if u < 0:
        return 0.0, 0
    k = int(u // (1.0 + hold)) + 1
    tau = u - (k - 1) * (1.0 + hold)
    return 0.5 * ((k - 1) + min(tau, 1.0)), k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--max-time", type=float, default=900.0)
    ap.add_argument("--tasks", nargs="+", default=["walk", "stand"])
    ap.add_argument("--walk-speed", type=float, default=0.6,
                    help="constant forward command (m/s). The contract asks for 0.5; the wind-goal policy only walks "
                         "stably at its training command 0.6 (falls within 3 s at 0.3 or 0.5 m/s in calm air)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "falls").mkdir()
    (out / "videos").mkdir()

    cfg = wg.default_config()
    cfg.wind.fixed_level = 1.0               # mean wind = info["wind_u"]
    cfg.wind.gust_level = 0.0
    cfg.wind.gust_prob = 0.5                 # gusts on where gust_u < 0.5
    cfg.latency_prob = 0.0
    cfg.task.stand_prob = 0.0
    env = EvalEnv(config=cfg)
    m = env.mj_model
    policy = ppo_ckpt.load_policy(Path(a.ckpt).resolve(), deterministic=True)

    cases = [(task, cond, d, s) for task in a.tasks for cond in ("steady", "gusts") for d in DIRS
             for s in range(a.seeds)]
    n = len(cases)
    keys = jp.stack([jax.random.PRNGKey(1000 + s) for _, _, _, s in cases])
    st = jax.jit(jax.vmap(env.reset))(keys)
    yaw0 = np.asarray(st.info["yaw0"])
    wdir = np.zeros((n, 3))
    for i, (_, _, d, _) in enumerate(cases):
        frm = yaw0[i] + np.radians(d)
        wdir[i] = -np.array([np.cos(frm), np.sin(frm), 0.0])
    fixed = dict(wind_dir=jp.array(wdir), calm=jp.zeros(n, bool), cd_scale=jp.ones(n), log_profile=jp.zeros(n, bool),
                 latency=jp.zeros(n, bool), stand=jp.zeros(n, bool),
                 gust_u=jp.array([0.0 if c == "gusts" else 1.0 for _, c, _, _ in cases]),
                 cmd_fixed=jp.array([[a.walk_speed, 0, 0] if t == "walk" else [0, 0, 0] for t, _, _, _ in cases], float),
                 goal=jp.array(1000.0 * np.stack([np.cos(yaw0), np.sin(yaw0)], 1)))
    st.info.update(fixed)
    st.info["wind_u"] = jp.zeros(n)

    pelvis = m.body("pelvis").id
    # actuator driving each leg joint
    leg_act = jp.array([[k for k in range(m.nu) if m.actuator_trnid[k, 0] == m.joint(j).id][0] for j in LEGS])
    tau_lim = np.array([m.jnt_actfrcrange[m.joint(j).id, 1] for j in LEGS])
    sens = lambda nm: m.sensor_adr[m.sensor(nm).id]  # noqa: E731
    ff = [sens("left_foot_force"), sens("right_foot_force")]
    legc = jp.array([sens(x) for x in ("right_foot_left_foot_found", "left_foot_right_shin_found",
                                       "right_foot_left_shin_found")])
    floor = [sens("left_foot_floor_found"), sens("right_foot_floor_found")]
    mass = float(m.body_subtreemass[pelvis])

    def observe(s):
        d = s.data
        up = d.xmat[pelvis][2, 2]
        bm = env.mjx_model.body_mass
        v = d.cvel[:, 3:] + jp.cross(d.cvel[:, :3], d.xipos - d.subtree_com[pelvis])
        cv = (bm[:, None] * v).sum(0) / bm.sum()
        wv = s.info["wind_vel"]
        F, T, p = env._drag.part_wrenches(d.xpos, d.xmat, d.cvel, d.subtree_com, wv, False, d.qpos[3:7], 1.0)
        com = d.subtree_com[pelvis]
        g0 = jp.array([com[0], com[1], 0.0])
        sp = jp.linalg.norm(wv[:2])
        wd = jp.where(sp > 1e-6, wv / jp.maximum(sp, 1e-6), jp.array([1.0, 0, 0]))
        axis = jp.cross(jp.array([0, 0, 1.0]), wd)
        mom = (jp.cross(p - g0, F).sum(0) + T.sum(0)) @ axis
        fz = jp.array([d.sensordata[ff[0] + 2], d.sensordata[ff[1] + 2]])
        return dict(pelvis_z=d.qpos[2], up=up, com=com, com_vel=cv, foot_pos=d.site_xpos[env._feet_site_id],
                    foot_force=jp.abs(fz), tau=d.actuator_force[leg_act], leg_contact=jp.any(d.sensordata[legc] > 0),
                    wind=wv, drag=F.sum(0), moment=mom, qpos=d.qpos,
                    contact=jp.array([d.sensordata[floor[0]] > 0, d.sensordata[floor[1]] > 0]),
                    yaw=jp.arctan2(2 * (d.qpos[3] * d.qpos[6] + d.qpos[4] * d.qpos[5]),
                                   1 - 2 * (d.qpos[5] ** 2 + d.qpos[6] ** 2)))

    @jax.jit
    def step(s, k):
        act = jax.vmap(lambda o, kk: policy(o, kk)[0])(s.obs, jax.random.split(k, n))
        s = jax.vmap(env.step)(s, act)
        s.info.update(fixed)
        return s, jax.vmap(observe)(s)

    holds = np.array([20.0 if c == "gusts" else 8.0 for _, c, _, _ in cases])
    alive = np.ones(n, bool)
    fall_t = np.full(n, np.nan)
    fall_lvl = np.full(n, np.nan)
    lvl_sum = {}                      # (i, level) -> [F/mg sum, moment sum, count]
    td = np.zeros(n)
    prev_c = np.zeros((n, 2), bool)
    ring = [deque(maxlen=500) for _ in range(n)]
    vid_ids = [i for i, (t_, c, d, s) in enumerate(cases) if t_ == "walk" and c == "steady" and s == 0]
    vring = {i: deque(maxlen=1000) for i in vid_ids}
    key = jax.random.PRNGKey(5)
    dt = env.dt
    t = 0.0
    while alive.any() and t < a.max_time:
        means, lv = zip(*[mean_wind(t, h) for h in holds])
        st.info["wind_u"] = jp.array(means)
        key, k = jax.random.split(key)
        st, ob = step(st, k)
        t += dt
        ob = jax.tree.map(np.asarray, ob)
        lv = np.array(lv)
        in_hold = np.array([mean_wind(t, h)[0] == 0.5 * mean_wind(t, h)[1] for h in holds])
        c = ob["contact"]
        td += ((c & ~prev_c).sum(1)) * alive
        prev_c = c
        for i in np.flatnonzero(alive):
            ring[i].append({k_: ob[k_][i] for k_ in ("pelvis_z", "up", "com", "com_vel", "foot_pos", "foot_force",
                                                      "tau", "leg_contact", "wind", "yaw")} | {"t": t})
            if i in vring:
                vring[i].append(ob["qpos"][i])
            if in_hold[i] and lv[i] > 0:
                acc = lvl_sum.setdefault((i, lv[i]), [0.0, 0.0, 0])
                acc[0] += np.linalg.norm(ob["drag"][i][:2]) / (mass * 9.81)
                acc[1] += ob["moment"][i]
                acc[2] += 1
        fallen = alive & ((ob["pelvis_z"] < 0.45) | (ob["up"] < 0.5))
        for i in np.flatnonzero(fallen):
            fall_t[i], fall_lvl[i] = t, 0.5 * lv[i]
        alive &= ~fallen
        if int(t / dt) % 500 == 0:
            print(f"t {t:6.1f} s  alive {alive.sum()}/{n}  mean wind levels {sorted(set(np.round(means, 1)))[:4]}",
                  flush=True)

    rows = []
    for i, (task, cond, d, s) in enumerate(cases):
        fl = fall_lvl[i]
        last = (fl / 0.5 - 1) if np.isfinite(fl) else max(k_ for (j, k_) in lvl_sum if j == i)
        acc = lvl_sum.get((i, int(last)), [np.nan, np.nan, 1])
        rows.append(dict(task=task, condition=cond, wind_from_deg=d, seed=s, fell=bool(np.isfinite(fall_t[i])),
                         fall_speed=fl, fall_time_s=fall_t[i], last_survived_level=0.5 * last,
                         F_over_mg_last=acc[0] / acc[2], moment_Nm_last=acc[1] / acc[2],
                         touchdowns_per_s=td[i] / (fall_t[i] if np.isfinite(fall_t[i]) else t)))
        # failure-analysis log (common format)
        R = list(ring[i])
        if R:
            g = lambda k_: np.array([r[k_] for r in R])  # noqa: E731
            np.savez_compressed(
                out / "falls" / f"{task}_{cond}_a{d:+d}_s{s}.npz", t=g("t"), com=g("com"), com_vel=g("com_vel"),
                foot_pos=g("foot_pos"), foot_force=g("foot_force"), tau=g("tau"), tau_limit=tau_lim,
                joint_names=np.array([j.replace("_joint", "") for j in LEGS]), wind=g("wind"), mass=np.array(mass),
                pelvis_z=g("pelvis_z"), tilt_deg=np.degrees(np.arccos(np.clip(g("up"), -1, 1))),
                leg_contact=g("leg_contact"), foot_yaw=np.stack([g("yaw"), g("yaw")], 1),
                fall_time=np.array(fall_t[i]), fell=np.array(np.isfinite(fall_t[i])),
                controller=np.array("PPO (MJX, Playground G1)"), drag_model=np.array("shielded"),
                case=np.array(f"{task}_{cond}_a{d:+d}"), seed=np.array(str(s)))
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = []
    for task in a.tasks:
        for cond in ("steady", "gusts"):
            for d in DIRS:
                r = [x for x in rows if x["task"] == task and x["condition"] == cond and x["wind_from_deg"] == d]
                fs = np.array([x["fall_speed"] for x in r], float)
                summ.append(dict(task=task, condition=cond, wind_from_deg=d, runs=len(r),
                                 fell=int(np.isfinite(fs).sum()), fall_speed_mean=np.nanmean(fs) if np.isfinite(fs).any() else np.nan,
                                 fall_speed_sd=np.nanstd(fs, ddof=1) if np.isfinite(fs).sum() > 1 else np.nan,
                                 F_over_mg_last=np.nanmean([x["F_over_mg_last"] for x in r]),
                                 moment_Nm_last=np.nanmean([x["moment_Nm_last"] for x in r]),
                                 touchdowns_per_s=np.nanmean([x["touchdowns_per_s"] for x in r])))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    for x in summ:
        print(f"{x['task']:5s} {x['condition']:6s} from {x['wind_from_deg']:+4d}: fell {x['fell']}/{x['runs']} at "
              f"{x['fall_speed_mean']:.1f} +- {x['fall_speed_sd']:.1f} m/s, F/mg {x['F_over_mg_last']:.2f}, "
              f"M {x['moment_Nm_last']:.0f} N m, td {x['touchdowns_per_s']:.2f}/s")
    (out / "meta.json").write_text(json.dumps(dict(checkpoint=str(a.ckpt), seeds=a.seeds, max_time=a.max_time,
                                                   walk_speed=a.walk_speed,
                                                   assisted=False, drag="shielded (JAX port)", mass_kg=mass)))
    # videos
    import mediapy as media
    import ffmpeg_setup  # noqa: F401
    import mujoco
    r_ = mujoco.Renderer(m, 360, 640)
    dd = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation = 3.5, -15
    for i in vid_ids:
        frames = []
        for q in list(vring[i])[::2]:
            dd.qpos[:] = q
            mujoco.mj_forward(m, dd)
            cam.lookat[:] = [q[0], q[1], 0.6]
            cam.azimuth = np.degrees(yaw0[i]) + 180 - 35
            r_.update_scene(dd, cam)
            frames.append(r_.render())
        task, cond, d, s = cases[i]
        media.write_video(out / "videos" / f"{task}_{cond}_from{d:+d}_s{s}.mp4", frames, fps=25)
    print("->", out)


if __name__ == "__main__":
    main()
