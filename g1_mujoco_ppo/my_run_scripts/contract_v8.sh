source ~/rl/bin/activate
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_MEM_FRACTION=0.6
rsync -a /mnt/c/Users/Owner/Humanoidinwind/rl/ ~/Humanoidinwind/rl/
cd ~/Humanoidinwind/rl
CK=~/Humanoidinwind/runs_rl/wind/20261204-200248-stage3_v8_standleft/checkpoints/000070123520
OUT=~/Humanoidinwind/runs_rl/contract_eval/v8_070M_$(date +%Y%m%d-%H%M%S)
python contract_eval.py $CK --out $OUT --seeds 5 --max-time 900 2>&1 | grep -v -E "warp|overflow|asarray|it/s|dot_search|RuntimeWarning|nanmean|^\s*F_|^\s*moment"
mkdir -p /mnt/c/Users/Owner/Humanoidinwind/round3_results/contract_eval_v8_standleft
cp $OUT/*.csv $OUT/meta.json /mnt/c/Users/Owner/Humanoidinwind/round3_results/contract_eval_v8_standleft/
echo "OUT=$OUT"
