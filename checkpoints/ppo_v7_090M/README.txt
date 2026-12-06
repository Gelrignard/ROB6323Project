PPO v7 policy, 90,112,000 training steps (brax / orbax checkpoint).

Load it with any script in rl/, for example:
    python rl/play.py checkpoints/ppo_v7_090M --level 15 --out out/play15

ppo_network_config.json   network sizes, read by the loader
training_config.json      environment and PPO settings of the training run (for reference)
