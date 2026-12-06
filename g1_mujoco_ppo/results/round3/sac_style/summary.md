# SAC-style fixed-wind test

Checkpoint: `<project>/runs_rl/wind/20261203-153246-stage2_v7_segcurr/checkpoints/000090112000`. 160 runs per speed (4 directions x steady/gusts x 4 replicas x 5 seeds), 20 s each. Speeds at 1 m; U10 = u / 0.72.

## walk

| Speed at 1 m | U10 ref | Strict | Survived | from +0 (strict/surv) | from +90 (strict/surv) | from +180 (strict/surv) | from -90 (strict/surv) |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 91/160 | 160/160 | 22/40 | 24/40 | 22/40 | 23/40 |
| 7 | 9.7 | 49/160 | 160/160 | 16/40 | 0/40 | 0/40 | 33/40 |
| 14 | 19.4 | 0/160 | 157/160 | 0/37 | 0/40 | 0/40 | 0/40 |
| 20 | 27.8 | 0/160 | 82/160 | 0/10 | 0/26 | 0/24 | 0/22 |
| 23 | 31.9 | 0/160 | 28/160 | 0/9 | 0/11 | 0/4 | 0/4 |
| 25 | 34.7 | 0/160 | 0/160 | 0/0 | 0/0 | 0/0 | 0/0 |
| 26 | 36.1 | 0/160 | 0/160 | 0/0 | 0/0 | 0/0 | 0/0 |
| 28 | 38.9 | 0/160 | 0/160 | 0/0 | 0/0 | 0/0 | 0/0 |
| 30 | 41.7 | 0/160 | 0/160 | 0/0 | 0/0 | 0/0 | 0/0 |

## stand

| Speed at 1 m | U10 ref | Strict | Survived | from +0 (strict/surv) | from +90 (strict/surv) | from +180 (strict/surv) | from -90 (strict/surv) |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 160/160 | 160/160 | 40/40 | 40/40 | 40/40 | 40/40 |
| 7 | 9.7 | 121/160 | 160/160 | 3/40 | 40/40 | 38/40 | 40/40 |
| 14 | 19.4 | 17/160 | 156/160 | 0/39 | 12/38 | 0/40 | 5/39 |
