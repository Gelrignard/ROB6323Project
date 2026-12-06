import sys

import numpy as np

z = np.load(sys.argv[1])
print("t", z["t"][:3], z["t"][-3:], "fall_time", z["fall_time"])
print("pelvis", np.round(z["pelvis_z"][:80:4], 3))
print("tilt", np.round(z["tilt_deg"][:80:4], 1))
print("com z", np.round(z["com"][:80:8, 2], 3))
print("foot z", np.round(z["foot_pos"][:40:8, :, 2], 3))
