"""SAC-style fixed-wind test of a wind-goal PPO checkpoint (MJX, shielded drag).

    python rl/sac_style_eval.py <checkpoint_dir> --out <new_dir>

Reproduces the teammate's SAC evaluation protocol in this environment:
  - 20 s episodes at a fixed mean wind (applied from t = 0), uniform with height; speeds quoted at 1 m and as the
    SAC 10 m reference speed U10 = u / 0.72 (power law, exponent 0.14).
  - walk: goal straight ahead of the start (along the start heading = "+x"); the policy gets only its normal goal
    input, which it turns into its own command (0.6 m/s toward the goal). No helper controllers.
  - 4 wind directions (from 0, 90, 180, -90 deg relative to the start heading) x {steady, Dryden gusts
    (sigma = 0.196 x mean; SAC uses OU/sinusoidal gusts at 15%)} x 4 replicas x 5 seeds = 160 runs per speed.
    Seed = initial state; replica = noise / gust random stream.
  - survived = no fall (pelvis < 0.45 m or pelvis up-axis . z < 0.5) in 20 s.
  - strict pass (SAC definition): survived, forward distance 8-12 m, mean forward speed >= 0.4 m/s, planar velocity
    RMSE vs (0.5, 0) m/s <= 0.25, final lateral error <= 0.5 m, mean heading error <= 10 deg, mean pelvis height
    >= 0.65 m.
  - stand: zero command (goal = start), speeds 0 / 7 / 14 m/s; pass = survived and final drift <= 0.5 m.
Outputs: runs.csv (one row per run), table_walk.csv / table_stand.csv (per speed and direction), summary.md.
"""
import argparse
import csv
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
from brax.training import networks as brax_networks
from brax.training.agents.ppo import checkpoint as ppo_ckpt

import g1_wind_goal as wg

brax_networks.KERNEL_INITIALIZER.setdefault(None, None)
DIRS = [0, 90, 180, -90]
WALK_SPEEDS = [0, 7, 14, 20, 23, 25, 26, 28, 30]
STAND_SPEEDS = [0, 7, 14]


class Env(wg.G1WindGoal):
    def _get_termination(self, data):                 # the evaluator decides falls
        return jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--walk-speeds", type=float, nargs="+", default=WALK_SPEEDS)
    ap.add_argument("--stand-speeds", type=float, nargs="*", default=STAND_SPEEDS)
    ap.add_argument("--goal-dist", type=float, default=100.0,
                    help="walk goal distance straight ahead (m). 100: pure straight walking; 10: the SAC target "
                         "(strict window 8-12 m). The reach radius is set to 0, so the episode never resets.")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    cfg = wg.default_config()
    cfg.wind.fixed_level = 1.0
    cfg.wind.gust_level = 0.0
    cfg.wind.gust_prob = 0.5
    cfg.latency_prob = 0.0
    cfg.xcom_term = -100.0
    cfg.task.goal_radius = 0.0
    env = Env(config=cfg)
    m = env.mj_model
    pelvis = m.body("pelvis").id
    policy = ppo_ckpt.load_policy(Path(a.ckpt).resolve(), deterministic=True)
    cases = [(d, c, rep, seed) for d in DIRS for c in ("steady", "gusts") for rep in range(4) for seed in range(5)]
    n = len(cases)
    reset = jax.jit(jax.vmap(env.reset))

    @jax.jit
    def step(s, k, fixed):
        act = jax.vmap(lambda o, kk: policy(o, kk)[0])(s.obs, jax.random.split(k, n))
        s = jax.vmap(env.step)(s, act)
        s.info.update(fixed)
        return s

    rows = []
    T = int(a.seconds / env.dt)
    for task, speeds in (("walk", a.walk_speeds), ("stand", a.stand_speeds)):
        for u in speeds:
            s = reset(jp.stack([jax.random.PRNGKey(2000 + seed) for _, _, _, seed in cases]))
            s.info["rng"] = jp.stack([jax.random.fold_in(jax.random.PRNGKey(7000 + seed), rep)
                                      for _, _, rep, seed in cases])
            yaw0 = np.asarray(s.info["yaw0"])
            home = np.asarray(s.data.qpos[:, :2])
            wdir = np.stack([-np.array([np.cos(y + np.radians(d)), np.sin(y + np.radians(d)), 0.0])
                             for y, (d, _, _, _) in zip(yaw0, cases)])
            stand = task == "stand"
            fixed = dict(wind_dir=jp.array(wdir), calm=jp.zeros(n, bool), cd_scale=jp.ones(n),
                         log_profile=jp.zeros(n, bool), latency=jp.zeros(n, bool), stand=jp.full(n, stand),
                         gust_u=jp.array([0.0 if c == "gusts" else 1.0 for _, c, _, _ in cases]),
                         wind_u=jp.full(n, float(u)),
                         goal=jp.array(np.zeros((n, 2)) if stand else a.goal_dist * np.stack([np.cos(yaw0), np.sin(yaw0)], 1)))
            s.info.update(fixed)
            fwd_u = np.stack([np.cos(yaw0), np.sin(yaw0)], 1)
            lat_u = np.stack([-np.sin(yaw0), np.cos(yaw0)], 1)
            alive = np.ones(n, bool)
            sq_err, head_err, height = np.zeros(n), np.zeros(n), np.zeros(n)
            key = jax.random.PRNGKey(int(u * 10) + (0 if stand else 1))
            for i in range(T):
                key, k = jax.random.split(key)
                s = step(s, k, fixed)
                q = np.asarray(s.data.qpos[:, :7])
                v = np.asarray(s.data.qvel[:, :2])
                up = np.asarray(s.data.xmat[:, pelvis, 2, 2])
                alive &= ~((q[:, 2] < 0.45) | (up < 0.5))
                vf, vl = (v * fwd_u).sum(1), (v * lat_u).sum(1)
                tv = 0.0 if stand else 0.5
                sq_err += (vf - tv) ** 2 + vl ** 2
                yaw = np.arctan2(2 * (q[:, 3] * q[:, 6] + q[:, 4] * q[:, 5]), 1 - 2 * (q[:, 5] ** 2 + q[:, 6] ** 2))
                head_err += np.abs(np.degrees(wrap(yaw - yaw0)))
                height += q[:, 2]
            disp = q[:, :2] - home
            dist, lat = (disp * fwd_u).sum(1), (disp * lat_u).sum(1)
            rmse = np.sqrt(sq_err / T)
            mh, mhe = height / T, head_err / T
            for j, (d, c, rep, seed) in enumerate(cases):
                if stand:
                    strict = bool(alive[j] and np.hypot(dist[j], lat[j]) <= 0.5)
                else:
                    strict = bool(alive[j] and 8 <= dist[j] <= 12 and dist[j] / a.seconds >= 0.4 and rmse[j] <= 0.25
                                  and abs(lat[j]) <= 0.5 and mhe[j] <= 10 and mh[j] >= 0.65)
                rows.append(dict(task=task, speed_1m=u, speed_10m_ref=round(u / 0.72, 1), wind_from_deg=d,
                                 condition=c, replica=rep, seed=seed, survived=bool(alive[j]), strict=strict,
                                 forward_m=round(float(dist[j]), 2), lateral_m=round(float(lat[j]), 2),
                                 vel_rmse=round(float(rmse[j]), 3), heading_err_deg=round(float(mhe[j]), 1),
                                 mean_pelvis_z=round(float(mh[j]), 3)))
            sel = [r for r in rows if r["task"] == task and r["speed_1m"] == u]
            print(f"{task:5s} {u:4.0f} m/s (U10 {u / 0.72:4.1f}): strict {sum(r['strict'] for r in sel):3d}/{n} "
                  f"survived {sum(r['survived'] for r in sel):3d}/{n} | " +
                  " ".join(f"{d:+d}:{sum(r['strict'] for r in sel if r['wind_from_deg'] == d)}/"
                           f"{sum(r['survived'] for r in sel if r['wind_from_deg'] == d)}" for d in DIRS), flush=True)
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["# SAC-style fixed-wind test", "",
             f"Checkpoint: `{a.ckpt}`. Walk goal {a.goal_dist:g} m straight ahead. {n} runs per speed (4 directions x steady/gusts x 4 replicas x 5 seeds), "
             f"{a.seconds:.0f} s each. Speeds at 1 m; U10 = u / 0.72.", ""]
    for task in ("walk", "stand"):
        tab = []
        for u in sorted({r["speed_1m"] for r in rows if r["task"] == task}):
            sel = [r for r in rows if r["task"] == task and r["speed_1m"] == u]
            row = dict(speed_1m=u, speed_10m_ref=round(u / 0.72, 1), strict=sum(r["strict"] for r in sel),
                       survived=sum(r["survived"] for r in sel), runs=len(sel))
            for d in DIRS:
                for c in ("steady", "gusts"):
                    ss = [r for r in sel if r["wind_from_deg"] == d and r["condition"] == c]
                    row[f"from{d:+d}_{c}_strict"] = sum(r["strict"] for r in ss)
                    row[f"from{d:+d}_{c}_survived"] = sum(r["survived"] for r in ss)
            tab.append(row)
        with open(out / f"table_{task}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(tab[0]))
            w.writeheader()
            w.writerows(tab)
        lines += [f"## {task}", "", "| Speed at 1 m | U10 ref | Strict | Survived | " +
                  " | ".join(f"from {d:+d} (strict/surv)" for d in DIRS) + " |",
                  "|---|---|---|---|" + "---|" * len(DIRS)]
        for row in tab:
            per = " | ".join(f"{row[f'from{d:+d}_steady_strict'] + row[f'from{d:+d}_gusts_strict']}/"
                             f"{row[f'from{d:+d}_steady_survived'] + row[f'from{d:+d}_gusts_survived']}" for d in DIRS)
            lines.append(f"| {row['speed_1m']:g} | {row['speed_10m_ref']:g} | {row['strict']}/{row['runs']} | "
                         f"{row['survived']}/{row['runs']} | {per} |")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines))
    print("->", out)


if __name__ == "__main__":
    main()
