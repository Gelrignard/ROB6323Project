for p in $(pgrep -f "test_env.py"); do [ "$p" != "$$" ] && kill $p 2>/dev/null; done
source ~/rl/bin/activate
export JAX_PLATFORMS=cpu
rsync -a /mnt/c/Users/Owner/Humanoidinwind/rl/ ~/Humanoidinwind/rl/
cd ~/Humanoidinwind/rl
python test_env.py 2>&1 | grep -E "obs sizes|level  10|Error|error|Trace" | head -4
