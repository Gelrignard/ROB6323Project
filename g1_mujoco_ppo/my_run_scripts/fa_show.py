import sys
import pandas as pd

d = pd.read_csv(sys.argv[1])
cols = [c for c in ["log", "cause", "lead_s", "min_foot_dist", "max_sat_share", "max_sat_joint", "slide_s", "peak_slip",
                    "min_xcom_margin", "wind_speed_at_onset", "trip_source"] if c in d]
pd.set_option("display.width", 250)
print(d[cols].round(3).to_string())
