source ~/rl/bin/activate
export JAX_PLATFORMS=cpu
rsync -a /mnt/c/Users/Owner/Humanoidinwind/rl/ ~/Humanoidinwind/rl/
cd ~/Humanoidinwind/rl
python - <<'EOF' 2>&1 | grep -v -E "warp|overflow|asarray"
import jax, jax.numpy as jp, numpy as np
import g1_wind_goal as wg
c = wg.default_config(); c.task.stand_prob = 1.0; c.task.stand_left_gusts = True; c.wind.start_level = 12.5
env = wg.G1WindGoal(config=c)
s = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), 8))
print("stand", np.asarray(s.info["stand"]), "calm", np.asarray(s.info["calm"]), "gust_u", np.asarray(s.info["gust_u"]))
print("wind rel deg", np.round(np.degrees(np.asarray(s.info["wind_rel"])), 0), "level", np.asarray(s.info[wg.PRESERVE]["level"]))
s = jax.jit(jax.vmap(env.step))(s, jp.zeros((8, env.action_size)))
print("step ok, gusts active:", np.asarray(jax.vmap(env._wind_params)(s.info)[2]))
EOF
