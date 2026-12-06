import sys

import numpy as np

sys.path.insert(0, ".")
from experiments.failure_analysis.analyze import xcom_margin  # noqa: E402
from experiments.failure_analysis.log_format import load  # noqa: E402

f = sys.argv[1]
log = load(f"outputs/experiments/failure_analysis/baseline_logs/{f}.npz")
raw = np.load(f"/mnt/c/Users/Owner/Humanoidinwind/runs/suite_v4/hf/{f}.npz")
t = log["t"]
idx, m = xcom_margin(log, 1)
tf = t[-1]
for tt in np.arange(tf - 4, tf + 0.01, 0.25):
    i = np.searchsorted(t, tt)
    j = np.searchsorted(raw["t"], tt)
    fd = np.linalg.norm(log["foot_pos"][i, 0, :2] - log["foot_pos"][i, 1, :2])
    print(f"t-{tf - tt:4.2f} mine {m[i]:+.3f} log {raw['xcom_margin'][j]:+.3f} comz {log['com'][i, 2]:.3f} "
          f"F {log['foot_force'][i].round(0)} footdist {fd:.3f} feet_z {log['foot_pos'][i, :, 2].round(3)}")
