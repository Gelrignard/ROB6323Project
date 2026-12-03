"""Controller inputs, quaternion tracking, and diagnostics in goal-steering mode."""

import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from mpc.controller import DIALController
from mpc.observation import RobotObservation
from sim_env.g1_physics import G1PhysicsEnv


class SteeringControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = G1PhysicsEnv(drag_model="none")

    def make_controller(self, **overrides):
        env = self.env
        config = dict(goal_offset=[0.4, 0.3], samples=2, horizon_steps=4,
                      knot_intervals=2, iterations=1, init_iterations=1, threads=1)
        config.update(overrides)
        with patch("mpc.reference.GoalSteeringReference") as constructor:
            reference = constructor.return_value
            reference.initial_qpos = env.profile.home_qpos.copy()
            reference.goal_xy = np.array([1.4, 5.3])

            def batch(times):
                n = len(times)
                return {"joint_targets": np.tile(env.profile.home_ctrl, (n, 1)),
                        "com": np.tile([1., 5., .70], (n, 1)),
                        "com_velocity": np.zeros((n, 3)),
                        "feet": np.tile(env.profile.sole_positions, (n, 1, 1)),
                        "stance": np.ones((n, 2), dtype=bool),
                        "yaw": np.linspace(0.3, 0.4, n)}

            reference.batch.side_effect = batch
            controller = DIALController(env, config)
        self.addCleanup(controller.close)
        return controller

    def test_measured_pose_updates_reference_before_the_rollout(self):
        controller = self.make_controller()
        # A different state from the connected plant is supplied to the controller.
        model = self.env.model
        state = mujoco.MjData(model)
        state.qpos[:] = self.env.profile.home_qpos
        state.qpos[:2] = [1.10, 5.05]
        yaw = 0.67
        state.qpos[3:7] = [np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]
        mujoco.mj_forward(model, state)
        action = controller.act(RobotObservation.from_data(state))
        self.assertTrue(np.isfinite(action).all())
        reference = controller.reference
        self.assertEqual([call[0] for call in reference.mock_calls], ["reset", "update", "batch"])
        time, observed_xy, observed_yaw, feet_xy = reference.update.call_args.args
        self.assertEqual(time, state.time)
        np.testing.assert_allclose(observed_xy, state.qpos[:2])
        self.assertAlmostEqual(observed_yaw, yaw)
        np.testing.assert_allclose(feet_xy, state.site_xpos[list(self.env.profile.sole_site_ids), :2])
        info = controller.last_plan_info
        self.assertAlmostEqual(info["goal_distance_m"], np.linalg.norm(reference.goal_xy - observed_xy))
        self.assertAlmostEqual(info["measured_heading_rad"], yaw)
        self.assertAlmostEqual(info["desired_heading_rad"], .3)
        self.assertAlmostEqual(info["horizon_end_desired_heading_rad"], .4)
        np.testing.assert_allclose(info["planned_com_xy_m"], np.tile([1., 5.], (4, 1)))
        self.assertEqual(controller.metadata()["goal_xy_m"], reference.goal_xy.tolist())
        self.assertEqual(controller.metadata()["goal_radius_m"], .10)
        self.assertEqual(controller.metadata()["max_turn_per_step_rad"], .12)
        controller.reset(seed=7)
        self.assertEqual(reference.reset.call_count, 2)
        self.assertEqual(controller.last_plan_info, {})

    def test_orientation_tracks_yaw_with_quaternion_sign_invariance(self):
        controller = self.make_controller()
        controller.act(RobotObservation.from_data(self.env.data))
        controller.weights = dict.fromkeys(controller.weights, 0.)
        controller.weights["orientation"] = 1.
        n = controller.dial_config.horizon_steps
        ticks = n * controller.substeps
        sensors = np.zeros((1, ticks, controller.model.nsensordata))
        sensors[..., controller.sensor_slices["com"]] = [1., 5., .70]
        states = np.zeros((1, ticks, len(controller._initial_state)))
        states[0, :, 0] = np.arange(ticks) * controller.physics_dt
        candidates = np.zeros((1, n + 1, len(controller.active)))
        heading = 1.2
        roll = .24
        # Rz(heading) Rx(roll), written in scalar-first MuJoCo order.
        cw, sw = np.cos(heading / 2), np.sin(heading / 2)
        cr, sr = np.cos(roll / 2), np.sin(roll / 2)
        quaternion = np.array([cw * cr, cw * sr, sw * sr, sw * cr])
        with patch.object(controller, "rollout") as rollout:
            rollout.rollout.return_value = states, sensors
            for sign in (1., -1.):
                sensors[..., controller.sensor_slices["torso_quat"]] = sign * quaternion
                controller._cost_reference["yaw"] = np.full(n, heading)
                self.assertAlmostEqual(controller._rollout_cost(candidates)[0], sr**2)
                controller._cost_reference["yaw"] = np.zeros(n)
                self.assertAlmostEqual(controller._rollout_cost(candidates)[0], 1 - quaternion[0]**2)

    def test_invalid_steering_parameters_are_rejected(self):
        for kwargs in (dict(goal_offset=[1.]), dict(goal_offset=[np.nan, 1.]),
                       dict(goal_radius=0.), dict(max_turn_per_step=np.inf)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.make_controller(**kwargs)


if __name__ == "__main__":
    unittest.main()
