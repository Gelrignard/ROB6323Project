import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.dial_mpc.common import OUTPUT_ROOT
from experiments.dial_mpc.stability import main, signed_margin
from mpc.run import run_episode
from sim_env.g1_physics import G1PhysicsEnv


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


class StabilityTests(unittest.TestCase):
    def test_signed_euclidean_distance_including_degenerate_support(self):
        square = [(1, 1), (0, 1), (.5, .5), (1, 0), (0, 0), (0, 0)]
        for contacts, xcom, distance, vertices in [
            (square, (.5, .5), .5, 4), (square, (0, .5), 0., 4),
            (square, (2, 2), -np.sqrt(2), 4),
            ([(2, 0), (0, 0), (1, 0)], (1, .5), -.5, 2),
            ([(0, 0), (1, 0)], (2, 1), -np.sqrt(2), 2),
            ([(0, 0), (0, 0)], (3, 4), -5., 1),
        ]:
            with self.subTest(contacts=contacts, xcom=xcom):
                actual, size = signed_margin(contacts, xcom)
                self.assertAlmostEqual(actual, distance)
                self.assertEqual(size, vertices)
        distance, size = signed_margin([], (0, 0))
        self.assertTrue(np.isnan(distance))
        self.assertEqual(size, 0)

    def test_recording_goal_and_finite_frame_statistics(self):
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=OUTPUT_ROOT) as tmp:
            case = Path(tmp) / "case"
            report = Path(tmp) / "results"
            env = G1PhysicsEnv(drag_model="none", record_wind_history=True)
            controller = SimpleNamespace(name="standing test", command_speed=0.,
                                         act=lambda observation: env.profile.home_ctrl.copy())
            run_episode(env, controller, duration=.2, output=case, scenario="calm", seed=7,
                        goal_offset=(.3, .4), goal_radius=.1)
            main(["--runs", str(case), "--output", str(report)])
            frames = read_rows(report / "frames.csv")
            episode, = read_rows(report / "episodes.csv")
            self.assertAlmostEqual(float(frames[0]["goal_distance_m"]), .5)
            self.assertEqual(float(episode["standard_goal_offset_y_m"]), .4)
            self.assertEqual(int(episode["total_frames"]), len(frames))
            self.assertEqual(float(episode["max_absolute_qpos_replay_error"]), 0.)
            self.assertEqual(float(episode["max_absolute_qvel_replay_error"]), 0.)
            valid = []
            for frame in frames:
                margin = float(frame["signed_margin_m"])
                if int(frame["loaded_contacts"]):
                    self.assertTrue(np.isfinite(margin))
                    valid.append(margin)
                else:
                    self.assertTrue(np.isnan(margin))
            self.assertGreater(len(valid), 0)
            self.assertEqual(int(episode["valid_frames"]), len(valid))
            self.assertEqual(int(episode["empty_frames"]), len(frames) - len(valid))
            self.assertAlmostEqual(float(episode["mean_margin_m"]), np.mean(valid))
            self.assertAlmostEqual(float(episode["max_margin_m"]), max(valid))
            self.assertAlmostEqual(float(episode["p95_margin_m"]), np.percentile(valid, 95))

            metadata = json.loads((case / "summary.json").read_text())
            del metadata["goal_offset_xy_m"], metadata["goal_radius_m"]
            (case / "summary.json").write_text(json.dumps(metadata))
            main(["--runs", str(case), "--output", str(report)])
            self.assertTrue(all(row["goal_distance_m"] == "" for row in read_rows(report / "frames.csv")))
            self.assertEqual(read_rows(report / "episodes.csv")[0]["standard_goal_offset_x_m"], "")
