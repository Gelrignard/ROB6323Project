import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mpc.tests.rising_side_wind import DIALController, G1PhysicsEnv, main, run, stages
from mpc.trials import OUTPUT_ROOT


class RisingSideWindTests(unittest.TestCase):
    def test_extended_hold_changes_only_last_stage(self):
        regular = list(stages(10, .02))
        extended = list(stages(10, .02, 6.5))
        self.assertEqual(extended[:-1], regular[:-1])
        self.assertEqual(extended[-1], (10, 325))
        with self.assertRaises(ValueError):
            list(stages(10, .02, 1.31))

    def test_odd_wind_cap_appends_the_requested_exact_speed(self):
        previous = list(stages(14, .02))
        self.assertEqual(list(stages(15, .02, 6.5)), previous + [(15, 325)])

    def test_cli_targets_against_starting_line_and_measured_pelvis(self):
        def step(env, command):
            env.data.qpos[:2] += [.01, .05]
            env.data.time += env.control_dt

        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=OUTPUT_ROOT) as tmp:
            for options, fixed, lookahead in (([], True, 10.),
                                               (["--straight-line", "--lookahead-m", "2"], True, 2.),
                                               (["--follow-pelvis", "--lookahead-m", "5"], False, 5.)):
                output = Path(tmp) / str(lookahead)
                first_y = []

                def act(controller, obs):
                    if not first_y:
                        first_y.append(obs.qpos[1])
                    expected_y = first_y[0] if fixed else obs.qpos[1]
                    np.testing.assert_allclose(controller.reference.goal_xy, [obs.qpos[0] + lookahead, expected_y])
                    return np.zeros(controller.model.nu)

                args = ["--cap-mps", "0", "--output", str(output), *options]
                with (self.subTest(options=options), patch.object(DIALController, "act", act),
                      patch.object(G1PhysicsEnv, "step_joint_targets", step), contextlib.redirect_stdout(io.StringIO())):
                    self.assertEqual(main(args), 0)
                summary = json.loads((output / "summary.json").read_text())
                self.assertEqual(summary["controller_config"]["goal_offset"], [lookahead, 0.])
                self.assertEqual(summary["fixed_line_y_world_m"], first_y[0] if fixed else None)
                self.assertEqual(summary["rolling_target_offset_world_xy_m"], None if fixed else [lookahead, 0.])
                with np.load(output / "trajectory.npz") as log:
                    world_xy = log["qpos"][:-1, :2]
                    np.testing.assert_array_equal(summary["task_origin_world_xy_m"], world_xy[0])
                    np.testing.assert_array_equal(log["rolling_target_xy_m"][:, 0], world_xy[:, 0] + lookahead)
                    expected_y = np.full(len(world_xy), first_y[0]) if fixed else world_xy[:, 1]
                    np.testing.assert_array_equal(log["rolling_target_xy_m"][:, 1], expected_y)

    def test_fall_on_last_interval_uses_applied_wind_and_target_tracks_drift(self):
        # Inject a fall at the end of the 2 m/s stage (the instant when 4 m/s
        # would start). Lateral displacement makes a fixed target detectable.
        applied = []

        def step(env, command):
            applied.append(env.wind_field(env.data.qpos[:3], env.data.time))
            env.data.qpos[:2] += [.001, .002]
            env.data.time += env.control_dt

        def act(controller, observation):
            np.testing.assert_array_equal(controller.reference.goal_xy, observation.qpos[:2] + [2., 0.])
            return np.zeros(controller.model.nu)

        def failure(env):
            return "pelvis_height_or_tilt_limit" if len(applied) == 165 else None

        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=OUTPUT_ROOT) as tmp:
            with (patch.object(DIALController, "act", act), patch.object(G1PhysicsEnv, "step_joint_targets", step),
                  patch.object(G1PhysicsEnv, "failure_reason", failure), contextlib.redirect_stdout(io.StringIO())):
                self.assertEqual(run(7, 4, Path(tmp), lookahead_m=2., straight_line=False), 0)
            summary = json.loads((Path(tmp) / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["outcome"], "fall")
            self.assertEqual(summary["fall_wind_speed_mps"], 2)
            self.assertEqual(summary["last_full_stage_upright_mps"], 0)
            self.assertAlmostEqual(summary["elapsed_s"], 3.30)
            np.testing.assert_array_equal(np.array(applied)[:, 1], np.repeat([0., 2.], [100, 65]))
            with np.load(Path(tmp) / "trajectory.npz") as log:
                np.testing.assert_array_equal(log["ambient_wind_mps"], applied)
                np.testing.assert_array_equal(log["rolling_target_xy_m"], log["qpos"][:-1, :2] + [2., 0.])
