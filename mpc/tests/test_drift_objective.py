"""Regression checks for goal-directed walking with unrestricted lateral drift."""

import unittest
from unittest.mock import patch

import numpy as np

from mpc.controller import DIALController
from mpc.observation import RobotObservation
from sim_env.g1_physics import G1PhysicsEnv


class DriftObjectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = G1PhysicsEnv(drag_model="none")
        cls.ctrl = DIALController(cls.env, dict(objective="drift_tolerant_walking", goal_offset=[0., 2.],
                                                wind_prediction="feedback_force", samples=2, iterations=1,
                                                init_iterations=1, horizon_steps=4, knot_intervals=2, threads=1))
        cls.addClassCleanup(cls.ctrl.close)
        cls.env.reset(qpos=cls.ctrl.initial_qpos, base_xy=cls.ctrl.initial_qpos[:2])

    def fixture(self):
        ctrl = self.ctrl
        horizon = ctrl.dial_config.horizon_steps
        rows = 6  # One action under six force hypotheses.
        ref = {"com": np.tile([0., 0., .70], (horizon, 1)), "com_velocity": np.zeros((horizon, 3)),
               "feet": np.tile([[0., .1, 0.], [0., -.1, .04]], (horizon, 1, 1)),
               "yaw": np.full(horizon, np.pi/2), "stance": np.tile([True, False], (horizon, 1))}
        ctrl._cost_reference = ref
        ctrl._joint_reference = np.zeros((horizon, ctrl.model.nu))
        end = np.zeros((rows, horizon, 1 + ctrl.model.nq + ctrl.model.nv))
        end[..., 3:5] = [.70, 1.]
        sensors = np.zeros((rows, horizon * ctrl.substeps, ctrl.model.nsensordata))
        fields = ctrl.sensor_slices
        sensors[..., fields["com"]] = [0., 0., .70]
        sensors[..., fields["left_foot_pos"]] = ref["feet"][0, 0]
        sensors[..., fields["right_foot_pos"]] = ref["feet"][0, 1]
        sensors[..., fields["torso_quat"]] = [np.sqrt(.5), 0., 0., np.sqrt(.5)]
        candidates = np.zeros((1, horizon + 1, len(ctrl.active)))
        return candidates, end, sensors

    def test_forward_progress_allows_drift_and_moderate_speed(self):
        candidates, end, sensors = self.fixture()
        fields = self.ctrl.sensor_slices
        # Desired heading points along +Y. A common shift in X can be large.
        sensors[1:, :, fields["com_vel"]] = [0., .07, 0.]
        for name in ("com", "left_foot_pos", "right_foot_pos"):
            sensors[2, :, fields[name]] += [1.7, 0., 0.]
        sensors[2, :, fields["com_vel"]] += [1.3, 0., 0.]
        sensors[3, :, fields["com_vel"]] = [0., .18, 0.]
        sensors[4, :, fields["com_vel"]] = [0., -.07, 0.]
        cost = self.ctrl._tracking_cost(candidates, end, sensors)
        np.testing.assert_allclose(cost[[1, 2, 3]], 0., atol=1.e-12)
        self.assertGreater(cost[0], cost[1])
        self.assertGreater(cost[4], cost[0])
        self.ctrl._cost_reference["stance"][:] = True
        self.assertAlmostEqual(self.ctrl._tracking_cost(candidates, end, sensors)[0], 0.)

    def test_recovery_swing_is_cheaper_than_displacing_a_planted_foot(self):
        candidates, end, sensors = self.fixture()
        for row, name in ((1, "right_foot_pos"), (2, "left_foot_pos")):
            sensors[row, :, self.ctrl.sensor_slices[name]] += [.15, 0., 0.]
        cost = self.ctrl._tracking_cost(candidates, end, sensors)
        self.assertGreater(cost[1], cost[0])
        self.assertGreater(cost[2], cost[1])

    def test_velocity_capture_cost_uses_both_feet_in_reference_lateral_axis(self):
        candidates, end, sensors = self.fixture()
        ctrl = self.ctrl
        fields = ctrl.sensor_slices
        # +Y is forward. Spread the two soles in X and examine a positive
        # and a negative lateral impulse at a single predicted instant.
        sensors[..., fields["left_foot_pos"]] += [-.12, 0., 0.]
        sensors[..., fields["right_foot_pos"]] += [.12, 0., 0.]
        tick = ctrl.substeps
        sensors[1, tick, fields["com_vel"]] = [.5, 0., 0.]  # within width plus slack
        sensors[2, tick, fields["com_vel"]] = [1.2, 0., 0.]
        sensors[3, tick, fields["com_vel"]] = [-1.2, 0., 0.]
        sensors[4, tick, fields["com_vel"]] = [0., 1.2, 0.]  # forward has zero projection
        sensors[5, tick, fields["com_vel"]] = [1.2, 0., 0.]
        for name in ("left_foot_pos", "right_foot_pos", "com"):
            sensors[5, :, fields[name]] += [8., -3., 0.]
        self.assertEqual(ctrl.weights["lateral_capture"], 0.)
        base = ctrl._tracking_cost(candidates, end, sensors)
        with patch.dict(ctrl.weights, lateral_capture=250.):
            change = ctrl._tracking_cost(candidates, end, sensors) - base
            self.assertEqual(ctrl.metadata()["lateral_capture"]["weight_per_m2"], 250.)
        allowed = .12 + ctrl.reference.profile.sole_half_width + .02
        expected = 250. * (1.2 * np.sqrt(.70 / -ctrl.model.opt.gravity[2]) - allowed)**2
        np.testing.assert_allclose(change, [0., 0., expected, expected, 0., expected], atol=1.e-12)

    def test_only_specific_force_row_with_terminal_pelvis_failure_gets_full_penalty(self):
        candidates, end, sensors = self.fixture()
        # Leave CoM/torso sensor streams identical: risk is scored from the pelvis.
        end[1, -1, 3] = .55
        end[2, -1, 3] = .44
        for row, tilt_deg in ((3, 42.), (4, 61.)):
            half = np.deg2rad(tilt_deg)/2
            end[row, -1, 4:8] = [np.cos(half), np.sin(half), 0., 0.]
        cost = self.ctrl._tracking_cost(candidates, end, sensors)
        self.assertGreater(cost[1], cost[0])
        self.assertGreater(cost[3], cost[0])
        self.assertGreaterEqual(cost[2] - cost[0], 1.e4)
        self.assertGreaterEqual(cost[4] - cost[0], 1.e4)
        self.assertEqual(cost[5], cost[0])

    def test_native_rollouts_and_metadata_use_requested_objective(self):
        ctrl = self.ctrl
        ctrl.reset(seed=7)
        action = ctrl.act(RobotObservation.from_data(self.env.data))
        self.assertTrue(np.isfinite(action).all())
        self.assertEqual(ctrl.metadata()["objective"], "drift_tolerant_walking")
        self.assertEqual(ctrl.last_plan_info["wind_hypothesis_count"], 6)


if __name__ == "__main__":
    unittest.main()
