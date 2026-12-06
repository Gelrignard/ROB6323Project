source ~/rl/bin/activate
export JAX_PLATFORMS=cpu
rsync -a /mnt/c/Users/Owner/Humanoidinwind/rl/ ~/Humanoidinwind/rl/
cd ~/Humanoidinwind/rl
R=$(ls -d ~/Humanoidinwind/runs_rl/wind/*-stage2_v5_curriculum | tail -1)
CK=$R/checkpoints/$(ls $R/checkpoints | grep -v json | tail -1)
echo $CK
python dr_check.py $CK --envs 64 --seconds 40 "$@" 2>&1 | grep -v -E "warp|overflow|asarray"
