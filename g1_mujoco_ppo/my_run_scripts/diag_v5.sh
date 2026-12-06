source ~/rl/bin/activate
export JAX_PLATFORMS=cpu MUJOCO_GL=egl
rsync -a /mnt/c/Users/Owner/Humanoidinwind/rl/ ~/Humanoidinwind/rl/
cd ~/Humanoidinwind/rl
R=$(ls -d ~/Humanoidinwind/runs_rl/wind/*-stage2_v5_curriculum | tail -1)
CK=$R/checkpoints/$(ls $R/checkpoints | grep -v json | tail -1)
echo $CK
python diagnose.py $CK --level 3 --episodes 32 --steps 1500 --stochastic --no-video 2>&1 | grep -v -E "warp|overflow|asarray"
python diagnose.py $CK --level 3 --episodes 32 --steps 1500 --no-video 2>&1 | grep -v -E "warp|overflow|asarray"
