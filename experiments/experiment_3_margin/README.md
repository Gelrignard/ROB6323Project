# Experiment 3 — nominal capture-point margin

From the project root, run the processor on the sweep recordings.

```powershell
python -m experiments.experiment_3_margin.process --data <recording-directory> --output <result-directory>
```

The processor scores passed episodes during the inclusive 2–7 s window. Each row of the shared `frames.csv` needs `time_s` and one of the following sets of inputs.

| Input | Columns and units |
| --- | --- |
| Nominal margin measured by the simulator | `signed_margin_m` in metres. Leave a cell blank for a frame with no loaded foot contact. |
| Raw geometry | `com_x_m`, `com_y_m`, `com_z_m` in metres, `com_vx_mps`, `com_vy_mps` in m/s, and `loaded_contacts_xy_m` as a JSON array of world-frame floor-contact points, e.g. `[[0.05,0.1],[-0.05,0.1]]`. Use `[]` for no loaded contact. |

Use whole-body CoM position and velocity. The height is above the flat floor. Include foot–floor contacts with individual normal force greater than 1 N. The nominal capture point is `com_xy + com_vxy * sqrt(com_z_m / 9.81)`. Measure its Euclidean distance to the edge of the convex hull of those points, with positive distances inside and negative distances outside. A point or segment has zero margin on the support and negative margin elsewhere. Wind enters through the observed motion and contact changes. A precomputed `signed_margin_m` column takes precedence when supplied.

Submit frames at the simulator's regular native sampling interval across the full measurement window. Recorded timestamps must span both 2 s and 7 s and include at least two frames inside the inclusive window. Samples can fall slightly before and after the boundaries. A frame with no loaded contacts counts toward time coverage.

The output `frames.csv` records the source, frame status and nominal margin of each submitted in-window frame for passed trials. The output `episodes.csv` contains the maximum, arithmetic mean and linearly interpolated 95th percentile over valid margins. Frame counts show how many samples contributed. No contact produces a blank frame margin. A malformed measurement, missing inputs, or incomplete time coverage leaves the episode statistics blank, with a reason in `metric_reason`.

The output `by_speed.csv` contains one row per method and wind speed. Each statistic is the arithmetic mean of that statistic across scored repeats, weighting each repeat equally. Counts distinguish passed episodes with unavailable margins, scored passes, physical failures, and execution errors. A speed with no trials is `untested`. Multiple outcome types at one speed are marked `mixed`, and their individual counts remain visible.
