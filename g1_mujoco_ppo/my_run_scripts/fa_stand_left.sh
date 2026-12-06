cd ~/rob6323project
source ~/repo_venv/bin/activate
E=~/Humanoidinwind/runs_rl/contract_eval/v7_090M_20261203-164514
grep -E "^stand,gusts,90|^task" $E/results.csv
python - <<'EOF'
import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
from experiments.failure_analysis.analyze import analyze
from experiments.failure_analysis.log_format import load
E = Path.home() / "Humanoidinwind/runs_rl/contract_eval/v7_090M_20261203-164514/falls"
for f in sorted(E.glob("stand_*_s?.npz")):
    lg = load(f)
    r = analyze(lg, f.stem)
    t = lg["t"]; tf = r["fall_time"]
    w = np.searchsorted(t, r["onset_time"])
    cf = lg["foot_force"][max(0, w - 50):w]
    print(f"{f.stem:24s} {r['cause']:13s} fall {tf:6.1f}s wind@onset {r['wind_speed_at_onset']:5.1f} "
          f"lead {r['lead_s']:.2f} minXCoM {r['min_xcom_margin']:+.2f} slide {r['slide_s']:.2f} "
          f"peak_slip {r['peak_slip']:.2f} legc {r['flag_trip']} single-support-share(1s pre) "
          f"{np.mean((cf > 1).sum(1) == 1):.2f}")
EOF
