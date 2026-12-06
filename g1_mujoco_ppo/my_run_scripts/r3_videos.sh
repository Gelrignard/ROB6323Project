source ~/rl/bin/activate
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_MEM_FRACTION=0.15
rsync -a /mnt/c/Users/Owner/Humanoidinwind/rl/ ~/Humanoidinwind/rl/
cd ~/Humanoidinwind/rl
CK=~/Humanoidinwind/runs_rl/wind/20261203-153246-stage2_v7_segcurr/checkpoints/000090112000
python r3_videos.py $CK --out /mnt/c/Users/Owner/Humanoidinwind/round3_results/presentation/videos 2>&1 | grep -v -E "warp|overflow|asarray|dot_search|it/s"
