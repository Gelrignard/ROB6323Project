from pathlib import Path

import numpy as np

E = Path.home() / "Humanoidinwind/runs_rl/contract_eval/v7_090M_20261203-164514/falls"
for name in ("stand_gusts_a+90_s4", "stand_gusts_a+90_s2", "stand_gusts_a+90_s3", "stand_gusts_a+0_s0"):
    z = np.load(E / f"{name}.npz")
    t = z["t"]
    tf = float(z["fall_time"])
    fp = z["foot_pos"]
    sep = np.linalg.norm(fp[:, 0, :2] - fp[:, 1, :2], axis=1)
    yaw = z["foot_yaw"][:, 0]
    ff = z["foot_force"]
    lift = fp[:, :, 2] - fp[:, :, 2].min(0)
    print(f"== {name}: fall at {tf:.1f} s")
    for dt_ in (-8, -4, -2, -1, -0.5, -0.25, 0):
        i = min(len(t) - 1, np.searchsorted(t, tf + dt_))
        w = z["wind"][i]
        rel = np.degrees(np.arctan2(-w[1], -w[0]) - yaw[i]) % 360 if np.hypot(*w[:2]) > 0.1 else np.nan
        print(f"  t{dt_:+5.2f}: wind {np.hypot(*w[:2]):5.1f} m/s from {rel:5.0f} deg (robot frame) | feet sep "
              f"{sep[i]:.3f} m | forces {ff[i].round(0)} | foot lift {lift[i].round(3)} | tilt {z['tilt_deg'][i]:5.1f} | "
              f"com_vel {np.round(z['com_vel'][i][:2], 2)}")
    print(f"  yaw change over last 8 s: {np.degrees(yaw[-1] - yaw[0]):.0f} deg; steps (touchdowns) in last 8 s: "
          f"{int(sum(np.sum(np.diff((ff[:, f] > 1).astype(int)) == 1) for f in range(2)))}")
