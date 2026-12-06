source ~/rl/bin/activate
export MUJOCO_GL=egl
rsync -a /mnt/c/Users/Owner/Humanoidinwind/rl/ ~/Humanoidinwind/rl/
cd ~/Humanoidinwind/rl
CK=~/Humanoidinwind/runs_rl/wind/20261203-153246-stage2_v7_segcurr/checkpoints/000090112000
OUT=/mnt/c/Users/Owner/Humanoidinwind/runs_rl_videos/gait_inspect_v7_090M
python gait_inspect.py $CK --out $OUT 2>&1 | grep -v -E "warp|overflow|asarray|it/s|dot_search"
