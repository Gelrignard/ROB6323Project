import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mpc.tests.side_wind import main, score_trial
from mpc.trials import OUTPUT_ROOT


def summary(speed, *, entry=50., failure=None):
    return dict(wind_field=dict(kind="uniform", velocity_mps=[0., speed, 0.], scale=1.), wind_scale=1.,
                drag_model="surface", mujoco_warning_counts=[0], failure_reason=failure,
                first_upright_goal_entry_s=entry, completed_requested_duration=failure is None,
                elapsed_simulation_s=65. if failure is None else 58.,
                minimum_upright_goal_distance_m=.05 if entry is not None else .5,
                terminal_goal_distance_m=.07 if entry is not None else .5, max_drag_force_N=2.)


class SideWindWalkingTests(unittest.TestCase):
    def test_goal_entry_and_survival_both_required(self):
        self.assertTrue(score_trial(summary(4.), 4.)["passed"])
        self.assertFalse(score_trial(summary(4., failure="pelvis_height_or_tilt_limit"), 4.)["passed"])
        self.assertFalse(score_trial(summary(4., entry=None), 4.)["passed"])
        with self.assertRaises(ValueError):
            score_trial(summary(4., failure="integration_or_controller_error"), 4.)
        wrong_direction = summary(4.)
        wrong_direction["wind_field"]["velocity_mps"] = [4., 0., 0.]
        with self.assertRaises(ValueError):
            score_trial(wrong_direction, 4.)

    def test_reports_highest_observed_pass_on_nonmonotonic_grid(self):
        def record(scenario, scale, seed, settings, folder, *, side_wind_mps):
            self.assertEqual((scenario, scale, seed, settings["duration"]), ("side_wind", 1., 7, 65.))
            self.assertEqual(settings["goal_offset"], [10., 0.])
            self.assertEqual(folder.parent.name, f"speed_{side_wind_mps:g}_mps")
            failure = None if side_wind_mps in (0., 3.) else "left_test_region"
            return folder / scenario, summary(side_wind_mps, failure=failure)

        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=OUTPUT_ROOT) as tmp:
            with patch("mpc.tests.side_wind.run_trial", side_effect=record), contextlib.redirect_stdout(io.StringIO()):
                main(["--speeds", "4", "2", "0", "3", "--output", tmp])
            path = Path(tmp) / "reports/seed_7/speeds_0_2_3_4.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual([r["passed"] for r in report["trials"]], [True, False, True, False])
            self.assertEqual(report["highest_tested_passing_speed_mps"], 3.)
            self.assertEqual(report["next_tested_failure_above_mps"], 4.)
