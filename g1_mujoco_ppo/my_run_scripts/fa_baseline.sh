cd ~/rob6323project
source ~/repo_venv/bin/activate
SRC=/mnt/c/Users/Owner/Humanoidinwind/runs/suite_v4/hf
OUT=outputs/experiments/failure_analysis/baseline_logs
for c in uniform dryden; do for a in +0 +90 +180 -90; do
  python -m experiments.failure_analysis.adapters baseline $SRC $OUT --pattern "walk_${c}_a${a}_w+0_s?.npz" > /dev/null
done; done
ls $OUT | wc -l
python -m experiments.failure_analysis.analyze $OUT --output outputs/experiments/failure_analysis/baseline_falls.csv | tail -45
