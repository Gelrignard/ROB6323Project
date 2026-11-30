# G1 wind training: results so far (stopped 2026-11-21)

Task: walk to a goal 10-30 m away (within 0.3 m) in wind. GPU training in WSL (MuJoCo Playground / MJX, brax PPO);
wind = the baseline's shielded, calibrated per-part drag ported to JAX (g1_wind/wind_mjx.py; matches the CPU model
within 1.1% force / 1.4% overturning moment, media/drag_verification.png).

## Runs (folders here; checkpoints/ inside each; eval_summary.csv = every evaluation)

| Run | Setup | Steps | Eval (fixed 15 m/s) | Outcome |
|---|---|---|---|---|
| stage0_100M | Playground G1 joystick, no wind | 100M | - | clean gait: 2.7 touchdowns/s, no falls (gait check) |
| stage1_200M | from scratch; progress reward; actor = 50-step history + goal | 100M (stopped) | 0% success, 98% falls, 6 s | learned to step in place, never walked toward the goal |
| stage1_v2_track | + goal-derived velocity command, tracking reward, velocity estimate | 40M (stopped) | 0% success, 94% falls, 13 s | stood still (zero forward command when the goal was to the side) |
| stage1_v3_walkcmd | + always walk while turning; warm start from v2 | 20M (stopped) | 0% success, 67% falls, 27 s | balanced longer, stepping rate kept falling |
| **stage1_v4_warm** | **actor warm-started from stage0 (goal fed as its walking command), critic fresh with wind/drag/history** | **20M (stopped)** | **16% success, 82% falls, 18 s, 13 m left of ~19** | **walks to goals in light-moderate wind** |

## Best policy: stage1_v4_warm, checkpoint 000020070400 (deterministic, 8 episodes x 40 s per wind speed)

| Mean wind (m/s) | Reached goal | Fell | Still walking at 40 s | Touchdowns/s (>= 60 ms) | Short (< 60 ms) phases |
|---|---|---|---|---|---|
| 0 | 3/8 | 0/8 | 5/8 (most within ~0.3-4 m) | 2.5-2.9 | 10-32% |
| 10 | 1/8 | 0/8 | 7/8 (closed 10-20 m) | 2.6-3.2 | 14-39% |
| 15 | 0/8 | 5/8 (after 2.7, 21-37 s) | 3/8 | 2.7-3.3 | 13-39% |

Videos (goal = red pole, start = green disc, wind = blue arrow): media/ (wind 0, 10 and 15 m/s)
Per-episode numbers (play_000020070400_wind{0,10,15}.json) are with the run data, not in this folder.

## Not done yet / caveats
- Training was stopped at 20M steps of the warm-started run; the wind curriculum never left its first level
  (0-5 m/s), so gusts and hurricane-level winds were not trained.
- Foot chatter: 15-39% of contact/air phases are shorter than 60 ms (the gait is ~2.5-3 steps/s but feet tap).
- Near the goal the robot often circles within ~0.3-0.5 m instead of stopping inside 0.3 m.
- The v4 actor has no 50-step history (it reuses the stage-0 network's inputs); the critic has it.
- Not yet evaluated in the CPU baseline suite (step 13): the trained robot is Playground's G1 (arms held down,
  waist roll/pitch actuated), so the CPU suite needs a matching robot setup first.
