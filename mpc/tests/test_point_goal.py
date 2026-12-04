"""Direct point-goal scoring, proposal independence, and matched load hypotheses."""

import unittest
from unittest.mock import patch

import numpy as np

from mpc.controller import DIALController
from mpc.observation import RobotObservation
from mpc.point_goal import PointGoalWork
from mpc.reference import G1WalkingReference
from sim_env.g1_model import load_g1_model
from sim_env.g1_physics import G1PhysicsEnv


class PointGoalTests(unittest.TestCase):
    def test_distance_and_absolute_power_are_scored_at_the_archive_rates(self):
        model = load_g1_model(actuator_power_sensors=True)
        objective = PointGoalWork(model, [.5, 0.], work_weight=.30)
        objective.set_origin(np.array([1., 5., .75]))
        # Endpoint locations: still at the start, then at the goal. Both are upright.
        states = np.zeros((1, 2, 8))
        states[0, :, 1:4] = [[1., 5., .75], [1.5, 5., .75]]
        states[0, :, 4] = 1.
        sensors = np.zeros((1, 20, model.nsensordata))
        # Negative mechanical power on the last actuator for 1 of 20 physics ticks.
        sensors[0, 7, objective.force_slice.stop - 1] = -30.
        sensors[0, 7, objective.speed_slice.stop - 1] = 2.
        self.assertAlmostEqual(objective.cost(states, sensors)[0], .5 + .30 * (60 / 20) / 75)
        states[0, -1, 2] += .5
        self.assertAlmostEqual(objective.cost(states, sensors)[0], 1. + 3. + .30 * (60 / 20) / 75)
        states[0, -1, 3] -= .4
        states[0, -1, 4:6] = np.sqrt(.5)
        expected_posture = (.65 * 4**2 + .40 / (1 - np.cos(np.deg2rad(15.))) + 100) / 2
        self.assertAlmostEqual(objective.cost(states, sensors)[0], 4. + .30 * (60 / 20) / 75 + expected_posture)

    def test_feedback_changes_only_the_rollout_loads_and_anchors_to_observed_start(self):
        env = G1PhysicsEnv(drag_model="none")
        config = dict(objective="point_goal_work", work_weight=.01, duration=4., goal_offset=[.5, 0.],
                      samples=2, horizon_steps=4, knot_intervals=2, iterations=1, init_iterations=1, threads=1)
        calm = DIALController(env, config)
        self.addCleanup(calm.close)
        observer = DIALController(env, dict(config, wind_prediction="feedback_force"))
        self.addCleanup(observer.close)
        np.testing.assert_array_equal(calm.initial_qpos, observer.initial_qpos)
        np.testing.assert_array_equal(calm.reference.joint_targets, observer.reference.joint_targets)
        start = calm.initial_qpos.copy()
        start[:2] += [.17, -.04]
        obs = RobotObservation(0., start, np.zeros(env.model.nv))
        for controller, scenarios in ((calm, 1), (observer, 6)):
            with self.subTest(scenarios=scenarios):
                self.assertIsInstance(controller.reference, G1WalkingReference)
                self.assertFalse(controller.goal_steering)
                with patch.object(controller, "_tracking_cost", side_effect=AssertionError("unexpected tracking cost")):
                    action = controller.act(obs)
                    self.assertTrue(np.isfinite(action).all())
                info = controller.last_plan_info
                meta = controller.metadata()
                self.assertEqual(meta["objective"], "point_goal_work")
                self.assertEqual(meta["reference_mode"], "straight_gait_proposal")
                self.assertNotIn("desired_heading_rad", info)
                np.testing.assert_array_equal(info["goal_xy_m"], start[:2] + [.5, 0])
                self.assertEqual(info["optimization_horizon_rollouts"], 3 * scenarios)
                self.assertEqual(info["selected_plan_diagnostic_rollouts"], scenarios)
                self.assertEqual(len(info["selected_costs_by_wind"]), scenarios)
                self.assertIsNone(info["selected_candidate_index"])
                self.assertEqual(meta["external_load_access"], "none")
