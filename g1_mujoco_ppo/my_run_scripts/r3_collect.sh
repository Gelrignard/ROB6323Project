set -u
R3=/mnt/c/Users/Owner/Humanoidinwind/round3_results
mkdir -p $R3/earlier $R3/presentation
REPO=~/rob6323project
cp $REPO/STATUS.md $REPO/TEAM_SUMMARY.md $REPO/docs/benchmark_contract.md $REPO/docs/drag_crosscheck.md $R3/earlier/
mkdir -p $R3/earlier/drag_crosscheck $R3/earlier/dial_mpc_shielded $R3/earlier/failure_analysis
cp $REPO/outputs/experiments/drag_crosscheck/* $R3/earlier/drag_crosscheck/
# DIAL-MPC: summaries + logs (not the bulky trajectories)
for d in $REPO/outputs/experiments/dial_mpc_shielded/seed7/*/; do
  n=$(basename $d); mkdir -p $R3/earlier/dial_mpc_shielded/$n
  find $d -maxdepth 2 -name "summary.json" -exec cp {} $R3/earlier/dial_mpc_shielded/$n/ \;
done
cp $REPO/outputs/experiments/dial_mpc_shielded/seed7/*.log $R3/earlier/dial_mpc_shielded/
cp $REPO/outputs/experiments/failure_analysis/*.csv $R3/earlier/failure_analysis/
cp $REPO/experiments/failure_analysis/README.md $R3/earlier/failure_analysis/
find $R3/earlier -type f | sed "s#$R3/##" | sort
echo "--- v8?"; ls -d ~/Humanoidinwind/runs_rl/wind/*v8* 2>/dev/null || echo "no stage2_v8 run"
pgrep -af train_wind | grep -v pgrep || echo "no training running"
