source ~/rl/bin/activate
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_MEM_FRACTION=0.6
rsync -a /mnt/c/Users/Owner/Humanoidinwind/rl/ ~/Humanoidinwind/rl/
cd ~/Humanoidinwind/rl
R=$(ls -d ~/Humanoidinwind/runs_rl/wind/*-stage2_v7_segcurr | tail -n 1)
CK=$R/checkpoints/000090112000
OUT=~/Humanoidinwind/runs_rl/contract_eval/v7_090M_$(date +%Y%m%d-%H%M%S)
python contract_eval.py $CK --out $OUT --seeds 5 --max-time 900 2>&1 | grep -v -E "warp|overflow|asarray|it/s|dot_search"
echo "OUT=$OUT"
