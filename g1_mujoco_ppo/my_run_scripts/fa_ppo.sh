cd ~/rob6323project
source ~/repo_venv/bin/activate
E=~/Humanoidinwind/runs_rl/contract_eval/v7_090M_20261203-164514
python -m experiments.failure_analysis.analyze $E/falls --output outputs/experiments/failure_analysis/ppo_v7_falls.csv > /dev/null
python - <<'EOF'
import pandas as pd
d = pd.read_csv('outputs/experiments/failure_analysis/ppo_v7_falls.csv')
d['task'] = d.log.str.split('_').str[0]
d['cond'] = d.log.str.split('_').str[1]
d['dir'] = d.log.str.extract(r'_a([+-]\d+)_')[0]
print(pd.crosstab([d.task, d.cond], d.cause))
print(pd.crosstab(d.dir, d.cause))
print(d.groupby('task')[['lead_s', 'max_sat_share', 'min_xcom_margin']].median().round(3))
print(d[d.cause == 'torque_saturation'].max_sat_joint.value_counts())
print("flags:", {c: int(d[c].sum()) for c in d if c.startswith('flag_')})
EOF
