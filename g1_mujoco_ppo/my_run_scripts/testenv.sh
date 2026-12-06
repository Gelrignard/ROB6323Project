source ~/rl/bin/activate
rsync -a /mnt/c/Users/Owner/Humanoidinwind/rl/ ~/Humanoidinwind/rl/
cd ~/Humanoidinwind/rl
python test_env.py 2>&1 | grep -v -E "warp|dot_search_space|^\s*$"
