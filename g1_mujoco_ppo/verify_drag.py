"""Check the MJX drag port (g1_wind/wind_mjx.py) against the CPU baseline drag (wind_field.WindField).

Check 1 (implementation): JAX drag on the baseline model's own kinematics (exported) vs MuJoCo's C
    ellipsoid model. Should agree to rounding.
Check 2 (model): JAX drag on Playground's G1 (G1JoystickFlatTerrain), posed like the baseline (same
    free joint and leg angles, arms down, waist 0), vs the CPU baseline. Target: within 5%.
Also checks the Dryden gust statistics (sigma / mean and time scale) against the CPU model's.

    python verify_drag.py       # -> runs_rl_results/drag_verification.json, media/drag_verification.png
"""
import json
from pathlib import Path

import jax
import jax.numpy as jp
import matplotlib
import mujoco
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from g1_wind.wind_mjx import SIGMA_RATIO, L_U, DragModel, dryden_step  # noqa: E402

HERE = Path(__file__).resolve().parent
ARMS_DOWN = {"left_shoulder_pitch_joint": 0.2, "right_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": 0.2,
             "right_shoulder_roll_joint": -0.2, "left_elbow_joint": 1.28, "right_elbow_joint": 1.28}


def totals(xfrc, xipos, origin):
    F = xfrc[:, :3].sum(0)
    M = (jp.cross(xipos - origin, xfrc[:, :3]) + xfrc[:, 3:]).sum(0)
    return np.asarray(F), np.asarray(M)


def main():
    R = np.load(HERE / "g1_wind" / "drag_reference.npz")
    n = len(R["force"])
    base_names = list(R["body_names"])
    dm_base = DragModel(base_names)
    f = jax.jit(dm_base.xfrc)

    # ---- check 1: same kinematics
    c1 = []
    for i in range(n):
        xmat = R["xmat"][i].reshape(-1, 3, 3)
        x = f(jp.array(R["xpos"][i]), jp.array(xmat), jp.array(R["xipos"][i]), jp.array(R["cvel"][i]),
              jp.array(R["subtree_com"][i]), jp.array(R["wind"][i]), R["profile"][i] == "log",
              jp.array(R["qpos"][i][3:7]))
        F, M = totals(x, jp.array(R["xipos"][i]), jp.array(R["xpos"][i][1]))
        c1.append((F, M))
    F1 = np.array([a for a, _ in c1])
    M1 = np.array([b for _, b in c1])
    err_f1 = np.linalg.norm(F1 - R["force"], axis=1) / np.maximum(np.linalg.norm(R["force"], axis=1), 1e-9)
    err_m1 = np.linalg.norm(M1 - R["moment"], axis=1) / np.maximum(np.linalg.norm(R["moment"], axis=1), 1e-9)

    # ---- check 2: Playground G1
    from mujoco_playground import registry
    env = registry.load("G1JoystickFlatTerrain")
    m = env.mj_model
    d = mujoco.MjData(m)
    pg_names = [m.body(b).name for b in range(m.nbody)]
    dm_pg = DragModel(pg_names)
    g = jax.jit(dm_pg.xfrc)
    base_q = {nm: (a, dv) for nm, a, dv in zip(R["qpos_names"], R["qpos_adr"], R["dof_adr"])}
    c2 = []
    for i in range(n):
        d.qpos[:] = 0
        d.qvel[:] = 0
        for j in range(m.njnt):
            nm = m.joint(j).name
            qa, da = m.jnt_qposadr[j], m.jnt_dofadr[j]
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                bq, bd = base_q[R["qpos_names"][0]] if nm not in base_q else base_q[nm]
                d.qpos[qa:qa + 7] = R["qpos"][i][bq:bq + 7]
                d.qvel[da:da + 6] = R["qvel"][i][bd:bd + 6]
            elif nm in base_q:
                bq, bd = base_q[nm]
                d.qpos[qa] = R["qpos"][i][bq]
                d.qvel[da] = R["qvel"][i][bd]
            else:
                d.qpos[qa] = ARMS_DOWN.get(nm, 0.0)
        mujoco.mj_forward(m, d)
        x = g(jp.array(d.xpos), jp.array(d.xmat.reshape(-1, 3, 3)), jp.array(d.xipos), jp.array(d.cvel),
              jp.array(d.subtree_com), jp.array(R["wind"][i]), R["profile"][i] == "log", jp.array(d.qpos[3:7]))
        c2.append(totals(x, jp.array(d.xipos), jp.array(d.xpos[1])))
    F2 = np.array([a for a, _ in c2])
    M2 = np.array([b for _, b in c2])
    err_f2 = np.linalg.norm(F2 - R["force"], axis=1) / np.maximum(np.linalg.norm(R["force"], axis=1), 1e-9)
    err_m2 = np.linalg.norm(M2 - R["moment"], axis=1) / np.maximum(np.linalg.norm(R["moment"], axis=1), 1e-9)

    # ---- Dryden statistics
    key = jax.random.PRNGKey(0)
    stats = {}
    for mean in (5.0, 15.0, 30.0):
        def body(c, k):
            s, gv = dryden_step(c, mean, 0.002, k)
            return s, jp.array(gv)
        _, out = jax.lax.scan(body, jp.zeros(3), jax.random.split(key, 600_000))     # 20 min
        out = np.asarray(out)
        u = out[:, 0]
        ac = [np.corrcoef(u[:-k], u[k:])[0, 1] for k in range(1, 20000, 50)]
        lag = (np.argmax(np.array(ac) < np.exp(-1)) * 50 + 1) * 0.002
        stats[str(mean)] = dict(sigma_u_over_mean=float(u.std() / mean), sigma_v_over_mean=float(out[:, 1].std() / mean),
                                target=float(SIGMA_RATIO), u_time_scale_s=float(lag), target_time_scale_s=float(L_U / mean))

    # overturning moment about the ground point under the pelvis (what tips the robot)
    up = np.zeros((n, 3))
    up[:, 2] = R["xpos"][:, 1, 2]
    Mg_ref = R["moment"] + np.cross(up, R["force"])
    Mg2 = M2 + np.cross(up, F2)
    err_g2 = np.linalg.norm(Mg2 - Mg_ref, axis=1) / np.maximum(np.linalg.norm(Mg_ref, axis=1), 1e-9)
    worst = int(np.argmax(np.where(R["speed"] >= 3, err_m2, 0)))
    print("worst pelvis-moment case:", R["profile"][worst], R["angle"][worst], R["speed"][worst], "pose", worst // 48,
          "CPU", np.round(R["moment"][worst], 3), "MJX", np.round(M2[worst], 3), "force", np.round(R["force"][worst], 2))
    sel = R["speed"] >= 3
    res = dict(n_cases=int(n),
               check1_force_rel_err_max=float(err_f1.max()), check1_moment_rel_err_max=float(err_m1.max()),
               check2_force_rel_err_median=float(np.median(err_f2[sel])), check2_force_rel_err_max=float(err_f2[sel].max()),
               check2_moment_rel_err_median=float(np.median(err_m2[sel])),
               check2_moment_rel_err_max=float(err_m2[sel].max()),
               check2_ground_moment_rel_err_median=float(np.median(err_g2[sel])),
               check2_ground_moment_rel_err_max=float(err_g2[sel].max()), dryden=stats)
    # standing cases table (pose 0)
    rows = []
    for i in range(n):
        if i >= n // 4:          # first pose only (4 poses x 48 cases)
            break
        rows.append(dict(profile=str(R["profile"][i]), angle=int(R["angle"][i]), speed=float(R["speed"][i]),
                         cpu_force=float(np.linalg.norm(R["force"][i])), mjx_force=float(np.linalg.norm(F2[i])),
                         force_err_pct=float(100 * err_f2[i]), cpu_moment=float(np.linalg.norm(R["moment"][i])),
                         mjx_moment=float(np.linalg.norm(M2[i])), moment_err_pct=float(100 * err_m2[i]),
                         cpu_ground_moment=float(np.linalg.norm(Mg_ref[i])), mjx_ground_moment=float(np.linalg.norm(Mg2[i])),
                         ground_moment_err_pct=float(100 * err_g2[i])))
    res["standing"] = rows
    (HERE / "runs_rl_results" / "drag_verification.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "standing"}, indent=1))
    for r in rows:
        if r["profile"] == "uniform":
            print(f"{r['angle']:5d} deg {r['speed']:5.1f} m/s  CPU {r['cpu_force']:8.2f} N  MJX {r['mjx_force']:8.2f} N "
                  f"({r['force_err_pct']:.2f}%)  moment {r['cpu_moment']:7.2f} / {r['mjx_moment']:7.2f} N m "
                  f"({r['moment_err_pct']:.2f}%)  ground {r['cpu_ground_moment']:7.2f} / {r['mjx_ground_moment']:7.2f} "
                  f"({r['ground_moment_err_pct']:.2f}%)")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for a_, (cpu, mjx, lab) in zip(ax, ((R["force"], F2, "Force (N)"), (Mg_ref, Mg2, "Overturning moment about the ground (N m)"))):
        cn, mn = np.linalg.norm(cpu, axis=1), np.linalg.norm(mjx, axis=1)
        for prof, col in (("uniform", "#2a78d6"), ("log", "#eb6834")):
            k = R["profile"] == prof
            a_.scatter(cn[k], mn[k], s=14, color=col, label=prof)
        lim = max(cn.max(), mn.max()) * 1.05
        a_.plot([0, lim], [0, lim], "k--", lw=0.8)
        a_.plot([0, lim], [0, 1.05 * lim], ":", color="grey", lw=0.8)
        a_.plot([0, lim], [0, 0.95 * lim], ":", color="grey", lw=0.8)
        a_.set_xscale("log")
        a_.set_yscale("log")
        a_.set_xlabel(f"CPU baseline: {lab}")
        a_.set_ylabel(f"MJX port on Playground G1: {lab}")
        a_.legend()
    fig.suptitle("Drag port check: 4 poses x 6 wind angles x 4 speeds x 2 profiles (dotted: +-5%)")
    fig.savefig(HERE / "media" / "drag_verification.png", dpi=120)


if __name__ == "__main__":
    main()
