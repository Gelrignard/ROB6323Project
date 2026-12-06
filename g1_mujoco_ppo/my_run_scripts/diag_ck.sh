# usage: diag_ck.sh <run-suffix> <checkpoint> [diagnose args...]   (CPU)
source ~/rl/bin/activate
export JAX_PLATFORMS=cpu MUJOCO_GL=egl
rsync -a /mnt/c/Users/Owner/Humanoidinwind/rl/ ~/Humanoidinwind/rl/
cd ~/Humanoidinwind/rl
R=$(ls -d ~/Humanoidinwind/runs_rl/wind/*-$1 | tail -n 1)
CK=$R/checkpoints/$2
shift 2
python diagnose.py $CK "$@" 2>&1 | grep -v -E "warp|overflow|asarray"
