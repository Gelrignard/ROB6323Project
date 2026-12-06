"""Cross-method handling of repetitions, sparse recordings, and physical failures."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.experiment_1_resilience.process import process as resilience
from experiments.experiment_2_velocity.process import process as velocity
from experiments.wind_sweep.protocol import load_episodes


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class RecordingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "recordings"
        self.data.mkdir()

    def record(self, method, wind, repeat, status, elapsed, frames=None):
        folder = self.data / method / str(wind) / repeat
        folder.mkdir(parents=True)
        item = dict(method=method, wind_mps=wind, episode=repeat, status=status, elapsed_s=elapsed)
        (folder / "episode.json").write_text(json.dumps(item), encoding="utf-8")
        if frames is not None:
            with (folder / "frames.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("time_s", "x_m"))
                writer.writerows(frames)
        return folder

    def test_limits_and_velocity_share_the_same_pass_rule(self):
        # Both endpoints need interpolation. x increases one metre per second.
        self.record("ppo", 9, "1", "passed", 10, [(1.8, 3), (2.3, 3.5), (6.8, 8), (7.3, 8.5)])
        self.record("ppo", 9, "2", "failed", 9.4, [(2, 0), (7, 30)])
        self.record("ppo", 12, "1", "error", 0.3)
        self.record("ppo", 15, "1", "failed", 1.4)
        self.record("sac", 35, "a", "passed", 10)
        limits = {r["method"]: r for r in resilience(self.data, self.root / "limits")}
        self.assertEqual(limits["ppo"]["highest_observed_pass_mps"], 9)
        self.assertEqual(limits["ppo"]["lowest_tested_failure_above_mps"], 15)
        self.assertEqual(limits["ppo"]["attempts_at_highest"], 2)
        self.assertIsNone(limits["sac"]["lowest_tested_failure_above_mps"])
        self.assertIsNone(limits["dial_mpc"]["highest_observed_pass_mps"])
        velocity(self.data, self.root / "velocity")
        rows = csv_rows(self.root / "velocity" / "levels.csv")
        self.assertEqual(len(rows), 40)
        levels = {(r["method"], float(r["wind_mps"])): r for r in rows}
        self.assertAlmostEqual(float(levels["ppo", 9]["mean_forward_velocity_mps"]), 1)
        self.assertEqual(levels["ppo", 9]["n_failed"], "1")
        self.assertEqual(levels["ppo", 12]["n_error"], "1")
        self.assertEqual(levels["ppo", 15]["mean_forward_velocity_mps"], "")
        self.assertEqual(levels["current_mpc", 15]["n_recorded"], "0")
        self.assertEqual(levels["sac", 35]["n_unscored_passed"], "1")
        self.assertTrue((self.root / "velocity" / "forward_velocity_vs_wind.png").is_file())

    def test_reports_do_not_count_a_parallel_writers_staging_directory(self):
        folder = self.record("ppo", 3, "1", "passed", 10)
        source = (folder / "episode.json").read_bytes()
        staging = self.data / ".run-in-progress"
        staging.mkdir()
        (staging / "episode.json").write_bytes(source)
        self.assertEqual(len(load_episodes(self.data)), 1)
        (self.data / "episode.json").write_bytes(source)
        with self.assertRaisesRegex(ValueError, "Duplicate trial"):
            load_episodes(self.data)

    def test_early_end_cannot_be_labeled_a_pass(self):
        self.record("ppo", 0, "test", "passed", 8)
        with self.assertRaisesRegex(ValueError, "10 s"):
            load_episodes(self.data)


if __name__ == "__main__":
    unittest.main()
