source ~/rl/bin/activate
export JAX_PLATFORMS=cpu MUJOCO_GL=egl
rsync -a /mnt/c/Users/Owner/Humanoidinwind/rl/ ~/Humanoidinwind/rl/
cd ~/Humanoidinwind/rl
R=$(ls -d ~/Humanoidinwind/runs_rl/wind/*-stage2_v7_segcurr | tail -1)
CK=$R/checkpoints/$(ls $R/checkpoints | grep -v json | tail -1)
OUT=~/Humanoidinwind/runs_rl/contract_eval/_test_$(date +%H%M%S)
python contract_eval.py $CK --out $OUT --seeds 1 --tasks walk --max-time 8 2>&1 | grep -v -E "warp|overflow|asarray|it/s"
ls -R $OUT | head -30
