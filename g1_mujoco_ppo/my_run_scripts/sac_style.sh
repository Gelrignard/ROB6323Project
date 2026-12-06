source ~/rl/bin/activate
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_MEM_FRACTION=0.5
rsync -a /mnt/c/Users/Owner/Humanoidinwind/rl/ ~/Humanoidinwind/rl/
cd ~/Humanoidinwind/rl
CK=~/Humanoidinwind/runs_rl/wind/20261203-153246-stage2_v7_segcurr/checkpoints/000090112000
GD=${1:-100}
OUT=~/Humanoidinwind/runs_rl/sac_style/v7_090M_goal${GD}m_$(date +%Y%m%d-%H%M%S)
python sac_style_eval.py $CK --out $OUT --goal-dist $GD --stand-speeds 2>&1 | grep -v -E "warp|overflow|asarray|dot_search"
D=/mnt/c/Users/Owner/Humanoidinwind/round3_results/sac_style_goal${GD}m
mkdir -p $D && cp $OUT/* $D/
echo "OUT=$OUT"
