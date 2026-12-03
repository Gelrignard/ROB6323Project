import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.dial_mpc.common import OUTPUT_ROOT, add_trial_arguments, run_trial, trial_settings
from experiments.dial_mpc.max_wind import (
    UNIT_PEAK_MPS, effective_controller, indexed_recordings, main, requested_controller,
    score_recording, summarize,
)
from mpc.controller import DIALController
from sim_env.g1_physics import G1PhysicsEnv


class WindSweepTests(unittest.TestCase):
    def test_summary_bounds_and_incomplete_trials(self):
        cases = [
            (["pass", "fail", "fail"], "pass_and_failure_bracket_on_tested_grid", 0., .5),
            (["pass", "fail", "pass"], "passing_level_above_failing_level", 1., None),
            (["fail", "fail", "fail"], "no_tested_level_passed", None, None),
            (["pass", "pass", "pass"], "highest_tested_level_passed", 1., None),
            (["pass", "incomplete", "fail"], "incomplete_grid", 0., 1.),
        ]
        scales = [0., .5, 1.]
        for statuses, interpretation, best, next_failure in cases:
            with self.subTest(statuses=statuses):
                rows = [dict(status=s, wind_scale=w, seed=7) for w, s in zip(scales, statuses)]
                r = summarize(rows, scales, [7], 1.)
                self.assertEqual(r["interpretation"], interpretation)
                self.assertEqual(r["highest_tested_passing_scale"], best)
                self.assertEqual(r["next_higher_tested_failing_scale"], next_failure)
                self.assertEqual(r["grid_complete"], "incomplete" not in statuses)
                self.assertEqual(r["levels"][1]["incomplete_trials"], statuses[1] == "incomplete")

    def test_success_fraction_is_over_all_requested_seeds(self):
        rows = [dict(status=s, wind_scale=1., seed=i) for i, s in enumerate(["pass", "pass", "fail"])]
        self.assertEqual(summarize(rows, [1.], [0, 1, 2], .6)["levels"][0]["status"], "pass")
        self.assertEqual(summarize(rows, [1.], [0, 1, 2], 1.)["levels"][0]["status"], "fail")
        r = summarize(rows[:2], [1.], [0, 1, 2], .6)
        self.assertIsNone(r["levels"][0]["success_rate"])
        self.assertIsNone(r["highest_tested_passing_scale"])

    def test_normalization_matches_live_g1_defaults(self):
        cfg = {"goal_offset": [10., 0.], "weights": {"residual": .32}}
        default = effective_controller(cfg)
        controller = DIALController(G1PhysicsEnv(drag_model="none"), cfg)
        self.addCleanup(controller.close)
        gait = controller.reference.config
        ref_keys = ("duration", "speed", "step_duration", "walk_start", "double_support_fraction",
                    "swing_height", "com_lowering")
        fields = {**{key: getattr(gait, key) for key in ref_keys}, **controller.dial_config.to_dict(),
                  "goal_offset": cfg["goal_offset"], "goal_radius": controller.reference.goal_radius,
                  "max_turn_per_step": controller.reference.max_turn_per_step,
                  "active_actuators": controller.active.tolist(), "action_scale": controller.action_scale,
                  "weights": controller.weights, "wind_prediction": controller.wind_prediction,
                  "threads": controller.nthread}
        default["threads"] = max(1, min(os.cpu_count() or 1, default["threads"]))
        self.assertEqual(default, fields)

    def test_scores_physics_ticks_and_marks_missing_seed_incomplete(self):
        parser = argparse.ArgumentParser()
        add_trial_arguments(parser)
        args = ["--duration", ".02", "--goal-offset", "0", "0", "--surface-patches", "64"]
        settings = trial_settings(parser.parse_args(args))
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=OUTPUT_ROOT) as temp:
            root = Path(temp)
            folder, summary = run_trial("tornado", .25, 7, settings, root / "trial")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                indexed_recordings([folder, folder], [.25], [7])
            report = root / "report"
            code = main([*args, "--peak-speeds-mps", str(.25 * UNIT_PEAK_MPS), "--seeds", "7", "8",
                         "--runs", str(folder), "--output", str(report)])
            self.assertEqual(code, 1)
            with (report / "trials.csv").open(newline="") as stream:
                passed, missing = csv.DictReader(stream)
            self.assertEqual((passed["status"], missing["status"]), ("pass", "incomplete"))
            self.assertEqual(passed["first_upright_goal_entry_s"], "0.0")
            self.assertGreater(float(passed["max_ambient_speed_at_com_mps"]), 0.)
            self.assertLess(float(passed["max_ambient_speed_at_com_mps"]), float(passed["field_peak_mps"]))
            self.assertGreater(float(passed["peak_aerodynamic_force_n"]), 0.)
            level = json.loads((report / "summary.json").read_text())["levels"][0]
            self.assertEqual((level["passed_trials"], level["failed_trials"], level["incomplete_trials"]), (1, 0, 1))
            controller = requested_controller(settings)
            with self.assertRaisesRegex(ValueError, "integration_or_controller_error"):
                score_recording(folder, {**summary, "failure_reason": "integration_or_controller_error: failed solve"},
                                settings, controller, .25, 7)
            alternate = {**summary["controller_metadata"], "reference_mode": "velocity"}
            with self.assertRaisesRegex(ValueError, "different controller"):
                score_recording(folder, {**summary, "controller_metadata": alternate}, settings, controller, .25, 7)
