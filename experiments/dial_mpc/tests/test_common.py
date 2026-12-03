import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.dial_mpc.common import OUTPUT_ROOT, REPO, add_trial_arguments, output_dir, run_trial, trial_settings


class TrialRecordingTests(unittest.TestCase):
    def test_generated_data_must_be_below_repo_outputs(self):
        self.assertEqual(output_dir("outputs/example"), REPO / "outputs" / "example")
        for destination in ("mpc/results", "experiments", "outputs/../mpc", "outputs"):
            with self.subTest(destination=destination), self.assertRaises(ValueError):
                output_dir(destination)

    def test_only_a_completed_matching_trial_is_reused(self):
        parser = argparse.ArgumentParser()
        add_trial_arguments(parser)
        settings = trial_settings(parser.parse_args(["--duration", "1"]))
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=OUTPUT_ROOT) as tmp:
            def record(args, scenario):
                case = Path(args.output) / scenario
                case.mkdir()
                (case / "summary.json").write_text(json.dumps({"seed": args.seed}))
                for name in ("trajectory.npz", "model.mjb", "planner.json"):
                    (case / name).touch()

            with patch("experiments.dial_mpc.common.run_case", side_effect=record) as run:
                first = run_trial("calm", 0., 7, settings, tmp)
                self.assertEqual(first, run_trial("calm", 0., 7, settings, tmp))
                self.assertEqual(run.call_count, 1)
                with self.assertRaises(FileExistsError):
                    run_trial("calm", 0., 8, settings, tmp)
                (first[0] / "trajectory.npz").unlink()
                with self.assertRaises(FileExistsError):
                    run_trial("calm", 0., 7, settings, tmp)
