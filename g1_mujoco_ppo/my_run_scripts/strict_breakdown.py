import sys

import pandas as pd

d = pd.read_csv(sys.argv[1])
w = d[(d.task == "walk") & d.survived]
crit = {"dist 8-12": (w.forward_m >= 8) & (w.forward_m <= 12), "speed>=0.4": w.forward_m / 20 >= 0.4,
        "rmse<=0.25": w.vel_rmse <= 0.25, "|lat|<=0.5": w.lateral_m.abs() <= 0.5,
        "heading<=10": w.heading_err_deg <= 10, "pelvis>=0.65": w.mean_pelvis_z >= 0.65}
rows = []
for u, g in w.groupby("speed_1m"):
    idx = g.index
    rows.append({"speed": u, "n_surv": len(g), **{k: int(v[idx].sum()) for k, v in crit.items()}})
print(pd.DataFrame(rows).to_string(index=False))
print(w.groupby("speed_1m")[["forward_m", "lateral_m", "vel_rmse", "heading_err_deg", "mean_pelvis_z"]]
      .median().round(2).to_string())
print(w[w.speed_1m == 7].groupby("wind_from_deg")[["forward_m", "lateral_m", "vel_rmse", "heading_err_deg"]]
      .median().round(2).to_string())
