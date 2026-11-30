"""Figure: whole-robot drag coefficient on the silhouette vs wind angle, raw and corrected (shield.py)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from wind_circle_experiment import INK2, _style  # noqa: E402

_style(plt)
z = np.load(ROOT / "runs" / "shield" / "down_w+0.npz")
a = np.r_[z["angles"], 360.0]
a = np.where(a > 180, a - 360, a)
order = np.argsort(a)
raw = np.r_[z["cd_raw"], z["cd_raw"][0]][order]
fin = np.r_[z["cd_shielded"] * z["scale"], (z["cd_shielded"] * z["scale"])[0]][order]
a = a[order]
fig, ax = plt.subplots(figsize=(9, 3.8), constrained_layout=True)
ax.axhspan(1.0, 1.3, color="#b7d3f6", lw=0, label="textbook range, blunt human-sized body (1.0-1.3)")
ax.plot(a, raw, color="#eb6834", marker="o", ms=4, label="raw model: every part gets full drag")
ax.plot(a, fin, color="#2a78d6", marker="o", ms=4, label="corrected: shielding + calibration (mean 1.15)")
ax.set_xticks([-180, -90, 0, 90, 180])
ax.set_xticklabels(["-180\ntail", "-90\nfrom right", "0\nhead", "90\nfrom left", "180\ntail"])
ax.set_xlabel("Wind comes from (deg, relative to the robot's heading)")
ax.set_ylabel("Drag coefficient on silhouette")
ax.set_ylim(0.8, 3.7)
ax.axhline(1.15, color=INK2, lw=0.8, ls="--")
ax.legend(loc="upper center", fontsize=8.5, ncol=1)
ax.set_title("Whole-robot drag coefficient (standing, arms down)", loc="left")
out = Path(__file__).resolve().parent / "figures" / "drag_cd.png"
fig.savefig(out, dpi=130)
print(out)
