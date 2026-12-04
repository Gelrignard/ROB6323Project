import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from mpc.trials import OUTPUT_ROOT
from mpc.tests.force_audit import read_loads, replay_estimates, score


class ForceAuditTests(unittest.TestCase):
    def test_estimate_is_available_only_after_the_held_action(self):
        calls = []

        class Observer:
            def reset(self):
                self.estimate = SimpleNamespace(center_N=np.zeros(2), radius_N=15.)

            def update(self, previous, target, current):
                calls.append((previous.time, target.copy(), current.time))
                return SimpleNamespace(center_N=current.qvel[:2] + target[:2], radius_N=2.)

        times = np.array([0., .02, .04])
        states = np.array([[0., 0.], [1., 1.], [2., 2.]])
        targets = np.array([[-100., -100.], [10., 20.], [20., 40.]])
        centers, radii = replay_estimates(Observer(), times, states, states, targets)
        np.testing.assert_array_equal(centers, [[0., 0.], [11., 21.], [22., 42.]])
        np.testing.assert_array_equal(radii, [15., 2., 2.])
        for i, (start, command, end) in enumerate(calls):
            self.assertEqual((start, end), (times[i], times[i+1]))
            np.testing.assert_array_equal(command, targets[i+1])

    def test_reference_is_the_mean_of_physics_samples_in_the_executed_interval(self):
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=OUTPUT_ROOT) as tmp:
            folder = Path(tmp)
            forces = np.array([[1., 2., 100.], [3., 4., 25.], [8., 9., 0.], [6., 7., 0.]])
            times = np.array([0., .02, .04])
            np.savez(folder / "trajectory.npz", wind_force_N=forces, wind_sample_time_s=[0., .01, .02, .03])
            np.testing.assert_array_equal(read_loads(folder, times, .01, 2), [[2., 3.], [7., 8.]])
            with self.assertRaises(AssertionError):
                read_loads(folder, times + .01, .01, 2)

    def test_vector_rmse_bias_and_direction_have_distinct_denominators(self):
        estimate = np.array([[0., 2.], [0., 0.], [3., 0.]])
        truth = np.array([[2., 0.], [2., 0.], [0., 0.]])
        result = score(estimate, truth, min_force=1.)
        np.testing.assert_allclose(result["mean_vector_error_xy_N"], [-1/3, 2/3])
        self.assertAlmostEqual(result["vector_rmse_N"], np.sqrt(7.))
        self.assertAlmostEqual(result["zero_prediction_vector_rmse_N"], np.sqrt(8/3))
        self.assertEqual(result["angle_scored_intervals"], 1)
        self.assertEqual(result["measured_force_above_angle_threshold"], 2)
        self.assertAlmostEqual(result["mean_angle_error_deg"], 90.)
        no_wind = score(estimate, np.zeros_like(estimate), min_force=1.)
        self.assertIsNone(no_wind["mean_angle_error_deg"])
        self.assertEqual(no_wind["vector_rmse_N"], no_wind["estimate_rms_N"])
        json.dumps(no_wind, allow_nan=False)
