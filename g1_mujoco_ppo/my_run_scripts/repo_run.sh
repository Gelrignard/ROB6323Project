# usage: repo_run.sh <command...>   (runs inside ~/rob6323project with the repo venv, CPU only)
cd ~/rob6323project
export JAX_PLATFORMS=cpu MUJOCO_GL=egl
source ~/repo_venv/bin/activate
"$@"
