set -e
source ~/rl/bin/activate
pip install -q uv
deactivate
~/rl/bin/uv venv -p 3.12 ~/repo_venv 2>&1 | tail -2
VIRTUAL_ENV=~/repo_venv ~/rl/bin/uv pip install -q -r ~/rob6323project/requirements.txt pytest pandas 2>&1 | tail -3
~/repo_venv/bin/python -c "import mujoco, numpy, sys; print(sys.version.split()[0], mujoco.__version__, numpy.__version__)"
free -g | head -2
